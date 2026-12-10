"""asr-ja-bench v1.1 loader and jacer scoring.

The benchmark directory is the output of asr-ja-bench's ``rebuild.py`` (``<subset>.jsonl`` +
``audio/``). Set ``ASR_JA_BENCH`` or link it to ``data/asr-ja-bench-v1.1``.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf

from . import DATA, SAMPLE_RATE

SUBSETS = ("jsut", "jvnv", "fleurs", "speech-bsd")
METRICS = ("cer_strict", "cer_flex", "cer_kana")


@dataclass
class Utterance:
    uid: str
    audio: np.ndarray  # float32, mono, 16 kHz
    ref: str

    @property
    def duration(self) -> float:
        return len(self.audio) / SAMPLE_RATE


def bench_dir() -> Path:
    return Path(os.environ.get("ASR_JA_BENCH", DATA / "asr-ja-bench-v1.1"))


def available_subsets() -> list[str]:
    d = bench_dir()
    return [s for s in SUBSETS if (d / f"{s}.jsonl").is_file()]


def load_subset(subset: str, limit: int | None = None) -> list[Utterance]:
    """Load one subset into memory, in the benchmark's file order."""
    d = bench_dir()
    utts = []
    with open(d / f"{subset}.jsonl", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            audio, sr = sf.read(d / r["audio"], dtype="float32", always_2d=False)
            assert sr == SAMPLE_RATE, (r["audio"], sr)
            if audio.ndim > 1:
                audio = audio.mean(axis=1)
            utts.append(Utterance(r["id"], np.ascontiguousarray(audio), r["text"]))
            if limit and len(utts) >= limit:
                break
    return utts


def score(refs: list[str], hyps: list[str]) -> dict[str, float]:
    """jacer v1.2 CER (fractions) for strict / flex / kana, as in the Haas evaluation."""
    import jacer

    return {k: float(v) for k, v in jacer.cer(refs, hyps, jacer.METRICS).items()}
