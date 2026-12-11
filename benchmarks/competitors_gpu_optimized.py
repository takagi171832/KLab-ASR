"""Re-measure comparison models on GPU with the same optimizations as this repo's engine.

Run it in an environment for the comparison models, separate from this project's (Haas needs
NeMo 2.7 + ``haas_asr`` from https://github.com/third-intelligence/Haas-ASR, Granite needs
transformers>=5.16, plus ``jacer``), e.g. a ``uv sync``-ed Haas-ASR checkout:

  /path/to/Haas-ASR/.venv/bin/python benchmarks/competitors_gpu_optimized.py \\
      --backend nemo --model third-intelligence/Haas-ja-v1.0 --batch-seconds 400

Protocol (identical to ``asr-bench --order bench``): audio preloaded, each subset fed in the
benchmark's file order in chunks of 512; inside a chunk the utterances are length-sorted into
sub-batches whose padded audio is at most ``--batch-seconds``; RTFx = audio s / wall s;
median of ``--repeat`` timed passes after a full warm-up pass.

Optimizations applied to the comparison models:
  * length-sorted sub-batching (the main win: removes most of the padding)
  * NeMo models: bypass ``transcribe()`` (dataloader, per-call setup) and call
    preprocessor -> encoder -> ``decoding.rnnt_decoder_predictions_tensor`` directly, on the
    model's own greedy-batch (CUDA-graph) decoder; bf16 weights as in ``haas_asr.load_model``
  * ``--compile``: torch.compile per FastConformer block, as for fastconformer-ctc_ja
  * ``--fast``: the encoder optimizations of ``klab_asr`` on top (fused Triton stem for the
    8x subsampling, FlexAttention with the relative-position term in ``score_mod``,
    channels-last convolution module with BatchNorm folded in, 16-frame time buckets,
    whole-encoder torch.compile, pinned host batches); decoding is unchanged
  * other backends (Granite TurboCTC): the original backend call on the sorted sub-batches
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
SUBSETS = ("jsut", "jvnv", "fleurs")


def sub_batches(lengths: list[int], max_samples: int) -> list[list[int]]:
    order = sorted(range(len(lengths)), key=lambda i: -lengths[i])
    out, cur = [], []
    for i in order:
        if cur and lengths[cur[0]] * (len(cur) + 1) > max_samples:
            out.append(cur)
            cur = []
        cur.append(i)
    if cur:
        out.append(cur)
    return out


class NemoDirect:
    def __init__(self, model_id: str, compile: bool):
        import haas_asr  # registers Haas' KDA prediction network; casts to bf16

        self.model = haas_asr.load_model(model_id)
        if compile:
            for layer in self.model.encoder.layers:
                layer.forward = torch.compile(layer.forward, dynamic=True)

    @torch.inference_mode()
    def transcribe(self, audios: list[np.ndarray]) -> list[str]:
        lens = [len(a) for a in audios]
        x = torch.zeros(len(audios), max(lens), dtype=torch.float32, pin_memory=True)
        for j, a in enumerate(audios):
            x[j, : len(a)] = torch.from_numpy(a)
        x = x.cuda(non_blocking=True)
        n = torch.tensor(lens, device="cuda")
        m = self.model
        feats, flen = m.preprocessor(input_signal=x, length=n)
        enc, elen = m.encoder(audio_signal=feats, length=flen)
        hyps = m.decoding.rnnt_decoder_predictions_tensor(encoder_output=enc, encoded_lengths=elen)
        if isinstance(hyps, tuple):
            hyps = hyps[0]
        return [h.text.strip() for h in hyps]


class NemoFast(NemoDirect):
    """NemoDirect with the ``klab_asr`` encoder (see ``klab_asr.model``), compiled whole."""

    def __init__(self, model_id: str, bucket_frames: int = 16):
        import sys

        import haas_asr

        sys.path.insert(0, str(ROOT / "src"))
        import torch._dynamo as dynamo

        from klab_asr.attention import patch_rel_pos_attention
        from klab_asr.convmodule import patch_conv_modules
        from klab_asr.subsampling import FastDwStriding

        self.model = haas_asr.load_model(model_id)
        self.bucket = bucket_frames
        enc = self.model.encoder
        enc.set_max_audio_length(6000)
        dt = next(enc.parameters()).dtype
        if FastDwStriding.supports(enc.pre_encode):
            enc.pre_encode = FastDwStriding(enc.pre_encode).to("cuda", dt)
        n_att = patch_rel_pos_attention(enc, flex=True)
        n_conv = patch_conv_modules(enc)
        print(f"patched: {n_att} attention, {n_conv} conv modules", flush=True)
        dynamo.config.recompile_limit = max(dynamo.config.recompile_limit, 512)
        dynamo.config.accumulated_recompile_limit = 8192
        self._enc = torch.compile(self._encode, dynamic=True)

    def _encode(self, feats: torch.Tensor, feat_lens: torch.Tensor):
        # NeMo's ConformerEncoder.forward_internal without cache / stochastic depth
        enc = self.model.encoder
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
        return x.transpose(1, 2), length

    @torch.inference_mode()
    def transcribe(self, audios: list[np.ndarray]) -> list[str]:
        lens = [len(a) for a in audios]
        x = torch.empty(len(audios), max(lens), dtype=torch.float32, pin_memory=True)
        xn = x.numpy()
        for j, a in enumerate(audios):
            xn[j, : len(a)] = a
            xn[j, len(a) :] = 0.0
        x = x.cuda(non_blocking=True)
        n = torch.tensor(lens).cuda(non_blocking=True)
        m = self.model
        feats, flen = m.preprocessor(input_signal=x, length=n)
        rem = feats.shape[-1] % self.bucket
        if rem:
            feats = torch.nn.functional.pad(feats, (0, self.bucket - rem))
        enc, elen = self._enc(feats.to(next(m.encoder.parameters()).dtype), flen)
        hyps = m.decoding.rnnt_decoder_predictions_tensor(encoder_output=enc, encoded_lengths=elen)
        if isinstance(hyps, tuple):
            hyps = hyps[0]
        return [h.text.strip() for h in hyps]


class GraniteCTC:
    """Granite-Speech 5.0 TurboCTC (transformers>=5.16), bf16, as in the stock measurement."""

    def __init__(self, model_id: str):
        from transformers import AutoModelForCTC, AutoProcessor

        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModelForCTC.from_pretrained(model_id, dtype=torch.bfloat16)
        self.model = self.model.to("cuda").eval()

    @torch.inference_mode()
    def transcribe(self, audios: list[np.ndarray]) -> list[str]:
        inputs = self.processor(audios, sampling_rate=16000, device="cuda", return_tensors="pt")
        inputs = inputs.to("cuda", dtype=torch.bfloat16)
        out = self.model.generate(**inputs)
        return [t.strip() for t in self.processor.batch_decode(out, skip_special_tokens=True)]


class GraniteFast(GraniteCTC):
    """GraniteCTC with the parts of the ``klab_asr`` recipe that carry over to its architecture
    (block attention with Shaw positions, subsampling inside the blocks): features padded to
    ``bucket_frames`` time buckets (padding is masked, transcripts unchanged) and the whole
    forward compiled once with dynamic shapes."""

    def __init__(self, model_id: str, bucket_frames: int = 16):
        import torch._dynamo as dynamo

        super().__init__(model_id)
        self.bucket = bucket_frames
        dynamo.config.recompile_limit = max(dynamo.config.recompile_limit, 512)
        dynamo.config.accumulated_recompile_limit = 8192
        self._fwd = torch.compile(self._logits, dynamic=True)

    def _logits(self, feats: torch.Tensor, mask: torch.Tensor):
        enc = self.model.encoder(input_features=feats, attention_mask=mask)
        ids = self.model.ctc_head(enc.last_hidden_state).argmax(-1)
        omask = self.model._get_output_attention_mask(mask, target_length=ids.shape[1])
        return ids.masked_fill(~omask.bool(), self.model.config.pad_token_id)

    @torch.inference_mode()
    def transcribe(self, audios: list[np.ndarray]) -> list[str]:
        inputs = self.processor(audios, sampling_rate=16000, device="cuda", return_tensors="pt")
        feats = inputs["input_features"].to("cuda", torch.bfloat16)
        mask = inputs["attention_mask"].to("cuda")
        rem = feats.shape[1] % self.bucket
        if rem:
            feats = torch.nn.functional.pad(feats, (0, 0, 0, self.bucket - rem))
            mask = torch.nn.functional.pad(mask, (0, self.bucket - rem))
        out = self._fwd(feats, mask)
        return [t.strip() for t in self.processor.batch_decode(out, skip_special_tokens=True)]


def load_subset(bench: Path, subset: str) -> tuple[list[dict], list[np.ndarray]]:
    import soundfile as sf

    with open(bench / f"{subset}.jsonl", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    audios = []
    for r in rows:
        x, sr = sf.read(bench / r["audio"], dtype="float32")
        assert sr == 16000, r["audio"]
        audios.append(np.ascontiguousarray(x))
    return rows, audios


def run(eng, audios: list[np.ndarray], chunk: int, max_samples: int) -> list[str]:
    hyps: list[str] = []
    for c in range(0, len(audios), chunk):
        part = audios[c : c + chunk]
        out = [""] * len(part)
        for idx in sub_batches([len(a) for a in part], max_samples):
            for i, t in zip(idx, eng.transcribe([part[i] for i in idx]), strict=True):
                out[i] = t
        hyps += out
    return hyps


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--backend", required=True, choices=["nemo", "granite"])
    ap.add_argument("--model", required=True)
    ap.add_argument("--batch-seconds", type=float, default=200)
    ap.add_argument("--chunk", type=int, default=512)
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--fast", action="store_true", help="klab_asr encoder optimizations")
    ap.add_argument("--bucket-frames", type=int, default=None, help="--fast time bucket")
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--bench", type=Path, default=ROOT / "data" / "asr-ja-bench-v1.1")
    ap.add_argument(
        "--out",
        type=Path,
        default=ROOT / "results" / "competitors_gpu_optimized",
    )
    a = ap.parse_args()

    import jacer

    data = {s: load_subset(a.bench, s) for s in SUBSETS}
    t0 = time.perf_counter()
    if a.backend == "granite":
        eng = GraniteFast(a.model, a.bucket_frames or 16) if a.fast else GraniteCTC(a.model)
    elif a.fast:
        eng = NemoFast(a.model, a.bucket_frames or 16)
    else:
        eng = NemoDirect(a.model, a.compile)
    load_s = time.perf_counter() - t0
    ms = int(a.batch_seconds * 16000)

    run(eng, data["jsut"][1], a.chunk, ms)  # full warm-up pass (compile, CUDA graphs)
    torch.cuda.synchronize()
    results = {}
    for s in SUBSETS:
        rows, audios = data[s]
        times = []
        for _ in range(a.repeat):
            torch.cuda.synchronize()
            t = time.perf_counter()
            hyps = run(eng, audios, a.chunk, ms)
            torch.cuda.synchronize()
            times.append(time.perf_counter() - t)
        el = statistics.median(times)
        audio_s = sum(len(x) for x in audios) / 16000
        cer = jacer.cer([r["text"] for r in rows], hyps, jacer.METRICS)
        results[s] = {
            "samples": len(rows),
            "audio_s": audio_s,
            "elapsed_s": el,
            "elapsed_runs": times,
            "rtfx": audio_s / el,
            **cer,
        }
        print(
            f"{s:7s} RTFx {audio_s / el:8.1f}  CER strict {cer['cer_strict'] * 100:5.2f}",
            flush=True,
        )
    tot_a = sum(r["audio_s"] for r in results.values())
    tot_t = sum(r["elapsed_s"] for r in results.values())
    tag = f"bs{a.batch_seconds:g}" + ("-fast" if a.fast else "-compile" if a.compile else "")
    if a.fast and a.bucket_frames:
        tag += f"-k{a.bucket_frames}"
    summary = {
        "name": a.model,
        "backend": a.backend,
        "optimized": True,
        "variant": tag,
        "gpu": torch.cuda.get_device_name(),
        "dtype": "bfloat16",
        "load_s": load_s,
        "rtfx": tot_a / tot_t,
        "audio_h": tot_a / 3600,
        "elapsed_s": tot_t,
        "peak_mem_gb": torch.cuda.max_memory_allocated() / 2**30,
        "weighted": {
            m: sum(r[m] * r["audio_s"] for r in results.values()) / tot_a for m in jacer.METRICS
        },
        "subsets": results,
        "torch": torch.__version__,
    }
    print(
        f"TOTAL RTFx {summary['rtfx']:.1f}  CER strict "
        f"{summary['weighted']['cer_strict'] * 100:.2f}  ({tag})",
        flush=True,
    )
    d = a.out / tag
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{a.model.replace('/', '__')}.summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=1)
    )


if __name__ == "__main__":
    main()
