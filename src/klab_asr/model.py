"""Fast batched GPU inference for KLab-ASR (FastConformer-CTC).

What makes it fast (none of it changes the transcripts):

- length-sorted dynamic batching: utterances are sorted by length and grouped so that a
  batch holds at most ``batch_seconds`` of *padded* audio, which removes most padding
- no NeMo ``transcribe()`` machinery (dataloader, manifests, per-call setup): our own
  log-mel frontend (matches NeMo to ~2e-5) -> encoder -> CTC argmax, all on the GPU
- weights cast once to bf16; PyTorch SDPA attention
- optional ``torch.compile`` of every Conformer block (fuses the elementwise ops)
- only int token ids leave the GPU; text is detokenized after the batches are queued
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
from torch import nn

from . import REPO_ID, SAMPLE_RATE, nemo_path
from .batching import collate, length_batches
from .ctc import CTCDecoder
from .frontend import LogMelFrontend

DTYPES = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}


def load_nemo(model: str | Path = REPO_ID, device: str = "cpu"):
    from nemo.collections.asr.models import ASRModel

    return ASRModel.restore_from(nemo_path(model), map_location=device).eval()


def load_audio(path: str | Path) -> np.ndarray:
    """Read an audio file as 16 kHz mono float32 (stereo is averaged, others resampled)."""
    import soundfile as sf

    audio, sr = sf.read(str(path), dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    if sr != SAMPLE_RATE:
        import torchaudio.functional as F

        audio = F.resample(torch.from_numpy(audio), sr, SAMPLE_RATE).numpy()
    return np.ascontiguousarray(audio)


class EncoderCTC(nn.Module):
    """log-mel features -> greedy CTC token ids (argmax on device)."""

    def __init__(self, encoder: nn.Module, ctc_head: nn.Module):
        super().__init__()
        self.encoder = encoder
        self.head = ctc_head

    def forward(self, feats: torch.Tensor, feat_lens: torch.Tensor):
        enc, enc_lens = self.encoder(audio_signal=feats, length=feat_lens)
        logits = self.head(enc)  # [B, V, T]
        return logits.argmax(1).to(torch.int32), enc_lens


class KLabASR:
    """Batched transcription on one GPU.

    >>> asr = KLabASR.from_pretrained()               # TUT-SLP-lab/KLab-ASR-v1.0, bf16 on cuda
    >>> asr.transcribe(["a.wav", "b.flac"])           # paths or 16 kHz float32 arrays
    """

    def __init__(
        self,
        nemo_model,
        device: str = "cuda",
        dtype: str = "bf16",
        batch_seconds: float = 200.0,
        max_batch: int = 512,
        compile: bool = False,
    ):
        self.device = torch.device(device)
        self.dtype = DTYPES[dtype]
        self.max_batch = max_batch
        self.max_samples = int(batch_seconds * SAMPLE_RATE)

        f = nemo_model.preprocessor.featurizer
        self.frontend = LogMelFrontend(f.fb.squeeze(0).cpu().numpy(), f.window.cpu().numpy())
        self.frontend.to(self.device)
        self.decoder = CTCDecoder(nemo_model.tokenizer.tokenizer)
        enc = nemo_model.encoder
        enc.set_max_audio_length(6000)  # positional table for 60 s, no resize at run time
        self.model = EncoderCTC(enc, nemo_model.decoder.decoder_layers[0]).eval()
        self.model.to(self.device, self.dtype)
        if compile:
            # Compiling the whole encoder trips a dynamo guard bug on NeMo's forward;
            # per-block compile fuses the elementwise ops and gives identical outputs.
            for layer in self.model.encoder.layers:
                layer.forward = torch.compile(layer.forward, dynamic=True)

    @classmethod
    def from_pretrained(cls, model: str | Path = REPO_ID, **kwargs) -> KLabASR:
        """``model``: a Hugging Face repo id or a local ``.nemo`` file."""
        return cls(load_nemo(model, "cpu"), **kwargs)

    @torch.inference_mode()
    def transcribe(self, audios: Sequence[np.ndarray | str | Path]) -> list[str]:
        """Transcribe utterances (each up to ~60 s); returns texts in input order."""
        arrs = [a if isinstance(a, np.ndarray) else load_audio(a) for a in audios]
        out = [""] * len(arrs)
        pending = []
        for idx in length_batches([len(a) for a in arrs], self.max_batch, self.max_samples):
            x, lens = collate(arrs, idx)
            x = x.to(self.device, non_blocking=True)
            lens = lens.to(self.device, non_blocking=True)
            feats, flens = self.frontend(x, lens)
            ids, olens = self.model(feats.to(self.dtype), flens)
            # queue async copies and keep the GPU busy; detokenize once at the end
            pending.append(
                (idx, ids.to("cpu", non_blocking=True), olens.to("cpu", non_blocking=True))
            )
        self.synchronize()
        for idx, ids, olens in pending:
            for i, t in zip(idx, self.decoder.decode_ids(ids.numpy(), olens.numpy()), strict=True):
                out[i] = t
        return out

    def synchronize(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.synchronize()
