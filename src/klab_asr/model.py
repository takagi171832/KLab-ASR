"""Fast batched GPU inference for KLab-ASR (FastConformer-CTC).

What makes it fast (none of it changes the transcripts):

- length-sorted dynamic batching: utterances are sorted by length and grouped so that a
  batch holds at most ``batch_seconds`` of *padded* audio, which removes most padding
- no NeMo ``transcribe()`` machinery (dataloader, manifests, per-call setup): our own
  log-mel frontend (matches NeMo to ~2e-5) -> encoder -> CTC argmax, all on the GPU
- weights cast once to bf16; page-locked batches copied on a side stream
- leaner, equivalent module forwards (``subsampling``, ``stem_triton``, ``attention``,
  ``convmodule``): fused Triton stem for the 8x conv subsampling, one QKV GEMM and
  FlexAttention with the relative-position term read in ``score_mod``, channels-last
  convolution module
- time lengths rounded up to 16-frame buckets so ``torch.compile`` (whole encoder, or per
  Conformer block) sees a bounded set of shapes
- only int token ids leave the GPU; text is detokenized after the batches are queued
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
from torch import nn

from . import REPO_ID, SAMPLE_RATE, nemo_path
from .attention import patch_rel_pos_attention
from .batching import collate, length_batches
from .convmodule import patch_conv_modules
from .ctc import CTCDecoder
from .frontend import LogMelFrontend
from .subsampling import FastDwStriding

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
    """log-mel features -> greedy CTC token ids (argmax on device).

    Inference-only re-statement of NeMo's ``ConformerEncoder.forward_internal`` (no cache,
    no stochastic depth, no interctc capture), so the whole encoder can be compiled as one
    graph; NeMo's own forward trips a dynamo guard bug when compiled.
    """

    def __init__(self, encoder: nn.Module, ctc_head: nn.Module):
        super().__init__()
        self.encoder = encoder
        self.head = ctc_head

    def forward(self, feats: torch.Tensor, feat_lens: torch.Tensor):
        enc = self.encoder
        x, length = enc.pre_encode(x=feats.transpose(1, 2), lengths=feat_lens)
        length = length.to(torch.int64)
        x, pos_emb = enc.pos_enc(x=x, cache_len=0)
        pad_mask, att_mask = enc._create_masks(
            att_context_size=enc.att_context_size,
            padding_length=length,
            max_audio_length=x.size(1),
            offset=None,
            device=x.device,
        )
        for layer in enc.layers:
            x = layer(x=x, att_mask=att_mask, pos_emb=pos_emb, pad_mask=pad_mask)
        if enc.out_proj is not None:
            x = enc.out_proj(x)
        logits = self.head(x.transpose(1, 2))  # [B, V, T]
        return logits.argmax(1).to(torch.int32), length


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
        compile: bool | str = False,
        bucket_frames: int = 16,
        compile_frontend: bool = False,
    ):
        self.device = torch.device(device)
        self.dtype = DTYPES[dtype]
        self.max_batch = max_batch
        self.max_samples = int(batch_seconds * SAMPLE_RATE)
        # Round the feature length up to a multiple of ``bucket_frames`` (16 frames = 0.16 s,
        # 2 encoder frames). Padded frames are masked, so the transcripts do not change, and
        # the compiled blocks see a small fixed set of time lengths instead of recompiling.
        self.bucket_frames = bucket_frames
        self._copy_stream = torch.cuda.Stream(self.device) if self.device.type == "cuda" else None
        self._prep = self._features

        f = nemo_model.preprocessor.featurizer
        self.frontend = LogMelFrontend(f.fb.squeeze(0).cpu().numpy(), f.window.cpu().numpy())
        self.frontend.to(self.device)
        self.decoder = CTCDecoder(nemo_model.tokenizer.tokenizer)
        enc = nemo_model.encoder
        enc.set_max_audio_length(6000)  # positional table for 60 s, no resize at run time
        if FastDwStriding.supports(enc.pre_encode):
            enc.pre_encode = FastDwStriding(enc.pre_encode)
        patch_rel_pos_attention(enc, flex=compile)  # FlexAttention needs torch.compile
        patch_conv_modules(enc)
        self.model = EncoderCTC(enc, nemo_model.decoder.decoder_layers[0]).eval()
        self.model.to(self.device, self.dtype)
        if compile:
            # Compiling the whole encoder trips a dynamo guard bug on NeMo's forward;
            # per-block compile fuses the elementwise ops and gives identical outputs.
            import torch._dynamo as dynamo

            # one graph per time bucket up to 60 s
            n_buckets = 6000 // max(bucket_frames, 1) + 16
            dynamo.config.recompile_limit = max(dynamo.config.recompile_limit, n_buckets)
            dynamo.config.accumulated_recompile_limit = max(
                dynamo.config.accumulated_recompile_limit, 8192
            )
            if compile_frontend:
                self._prep = torch.compile(self._features, dynamic=True)
            if compile == "encoder":
                self.model.forward = torch.compile(self.model.forward, dynamic=True)
            else:
                enc.pre_encode.forward = torch.compile(enc.pre_encode.forward, dynamic=True)
                for layer in self.model.encoder.layers:
                    layer.forward = torch.compile(layer.forward, dynamic=True)

    @classmethod
    def from_pretrained(cls, model: str | Path = REPO_ID, **kwargs) -> KLabASR:
        """``model``: a Hugging Face repo id or a local ``.nemo`` file."""
        return cls(load_nemo(model, "cpu"), **kwargs)

    def _features(self, x: torch.Tensor, lens: torch.Tensor):
        """[B, T] waveform batch -> bf16 log-mel features padded to the time bucket."""
        feats, flens = self.frontend(x, lens)
        if self.bucket_frames > 1:
            rem = feats.shape[-1] % self.bucket_frames
            if rem:
                feats = torch.nn.functional.pad(feats, (0, self.bucket_frames - rem))
        return feats.to(self.dtype), flens

    @torch.inference_mode()
    def transcribe(self, audios: Sequence[np.ndarray | str | Path]) -> list[str]:
        """Transcribe utterances (each up to ~60 s); returns texts in input order."""
        arrs = [a if isinstance(a, np.ndarray) else load_audio(a) for a in audios]
        out = [""] * len(arrs)
        pending = []
        cuda = self.device.type == "cuda"
        main = torch.cuda.current_stream(self.device) if cuda else None
        for idx in length_batches([len(a) for a in arrs], self.max_batch, self.max_samples):
            x, lens = collate(arrs, idx, pin=cuda)
            if cuda:
                # H2D on a side stream overlaps with the compute already queued on the main one
                with torch.cuda.stream(self._copy_stream):
                    x = x.to(self.device, non_blocking=True)
                    lens = lens.to(self.device, non_blocking=True)
                main.wait_stream(self._copy_stream)
                x.record_stream(main)
                lens.record_stream(main)
            else:
                x, lens = x.to(self.device), lens.to(self.device)
            feats, flens = self._prep(x, lens)
            ids, olens = self.model(feats, flens)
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
