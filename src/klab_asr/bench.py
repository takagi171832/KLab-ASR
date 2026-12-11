"""GPU throughput benchmark on asr-ja-bench v1.1 (Haas-ja-v1.0 model-card protocol).

Audio is preloaded in RAM; per subset the utterances are fed in the benchmark's file order in
chunks of ``--batch-size`` (512); RTFx = audio seconds / wall seconds, model load excluded,
after a warm-up pass, median of ``--repeat`` timed passes. CER is jacer v1.2
(strict / flex / kana).

  klab-asr-bench --engine klab --batch-seconds 200 --compile   # this repository
  klab-asr-bench --engine nemo                                  # stock NeMo transcribe()
"""

from __future__ import annotations

import argparse
import json
import statistics
import time

import torch

from . import REPO_ID, RESULTS
from .data import METRICS, Utterance, available_subsets, load_subset, score


def build_engine(a: argparse.Namespace):
    if a.engine == "nemo":
        from .nemo_baseline import NemoBaseline

        return NemoBaseline(a.model, dtype=a.dtype, batch_size=a.batch_size)
    from .model import KLabASR

    return KLabASR.from_pretrained(
        a.model,
        dtype=a.dtype,
        batch_seconds=a.batch_seconds,
        max_batch=a.batch_size,
        compile=a.compile,
        bucket_frames=a.bucket_frames,
    )


def run(eng, utts: list[Utterance], bs: int) -> list[str]:
    audios = [u.audio for u in utts]
    hyps: list[str] = []
    for i in range(0, len(audios), bs):
        hyps += eng.transcribe(audios[i : i + bs])
    return hyps


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--engine", choices=["klab", "nemo"], default="klab")
    p.add_argument("--model", default=REPO_ID, help="HF repo id or local .nemo")
    p.add_argument("--dtype", default="bf16", choices=["bf16", "fp16", "fp32"])
    p.add_argument("--batch-size", type=int, default=512, help="utterances per call")
    p.add_argument("--batch-seconds", type=float, default=200, help="padded audio per sub-batch")
    p.add_argument(
        "--compile",
        nargs="?",
        const="encoder",
        choices=["encoder", "layers"],
        help="torch.compile the whole encoder (default) or each Conformer block",
    )
    p.add_argument("--bucket-frames", type=int, default=16, help="time bucket (feature frames)")
    p.add_argument("--subsets", nargs="*", default=None)
    p.add_argument("--limit", type=int, default=None, help="utterances per subset (debug)")
    p.add_argument("--repeat", type=int, default=3)
    p.add_argument("--warmup", type=int, default=2, help="warm-up passes over the first subset")
    p.add_argument("--tag", default=None, help="result file name")
    a = p.parse_args(argv)

    subsets = a.subsets or available_subsets()
    data = {s: load_subset(s, a.limit) for s in subsets}
    t0 = time.perf_counter()
    eng = build_engine(a)
    load_s = time.perf_counter() - t0
    name = a.tag or (
        f"{a.engine}-{a.dtype}-bs{a.batch_size}"
        + (f"-b{a.batch_seconds:g}" if a.engine == "klab" else "")
        + (f"-compile-{a.compile}" if a.compile and a.engine == "klab" else "")
    )
    print(f"[{name}] loaded in {load_s:.1f}s; subsets={subsets}", flush=True)

    res: dict = {
        "name": name,
        "model": a.model,
        "gpu": torch.cuda.get_device_name(),
        "args": vars(a),
        "load_s": load_s,
        "subsets": {},
    }
    torch.cuda.reset_peak_memory_stats()
    for _ in range(a.warmup):
        run(eng, data[subsets[0]], a.batch_size)
    eng.synchronize()
    for s in subsets:
        utts = data[s]
        audio_s = sum(u.duration for u in utts)
        times = []
        for _ in range(a.repeat):
            eng.synchronize()
            t = time.perf_counter()
            hyps = run(eng, utts, a.batch_size)
            eng.synchronize()
            times.append(time.perf_counter() - t)
        el = statistics.median(times)
        cer = score([u.ref for u in utts], hyps)
        res["subsets"][s] = {
            "samples": len(utts),
            "audio_s": audio_s,
            "elapsed_s": el,
            "elapsed_runs": times,
            "rtfx": audio_s / el,
            **cer,
        }
        print(
            f"{s:10s} {len(utts):5d} utt {audio_s / 3600:5.2f} h {el:7.2f} s "
            f"RTFx {audio_s / el:8.1f}  CER strict {cer['cer_strict'] * 100:5.2f}",
            flush=True,
        )
        _save_hyps(name, s, utts, hyps)
    r = res["subsets"]
    tot_a = sum(v["audio_s"] for v in r.values())
    res["audio_h"] = tot_a / 3600
    res["elapsed_s"] = sum(v["elapsed_s"] for v in r.values())
    res["rtfx"] = tot_a / res["elapsed_s"]
    res["weighted"] = {m: sum(v[m] * v["audio_s"] for v in r.values()) / tot_a for m in METRICS}
    res["peak_mem_gb"] = torch.cuda.max_memory_allocated() / 2**30
    cers = " ".join(f"{m[4:]} {v * 100:.2f}" for m, v in res["weighted"].items())
    print(f"TOTAL RTFx {res['rtfx']:.1f}  CER {cers}", flush=True)
    out = RESULTS / "throughput"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{name}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))


def _save_hyps(name: str, subset: str, utts: list[Utterance], hyps: list[str]) -> None:
    d = RESULTS / "hyps" / name
    d.mkdir(parents=True, exist_ok=True)
    with open(d / f"{subset}.jsonl", "w", encoding="utf-8") as f:
        for u, h in zip(utts, hyps, strict=True):
            f.write(json.dumps({"id": u.uid, "ref": u.ref, "hyp": h}, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
