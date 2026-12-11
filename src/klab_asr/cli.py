"""Transcribe audio files: ``klab-asr a.wav b.flac ...`` (one line per file: path<TAB>text)."""

from __future__ import annotations

import argparse

from . import REPO_ID


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("audio", nargs="+", help="audio files (any rate; each up to ~60 s)")
    p.add_argument("--model", default=REPO_ID, help="HF repo id or local .nemo")
    p.add_argument("--device", default="cuda")
    p.add_argument("--dtype", default="bf16", choices=["bf16", "fp16", "fp32"])
    p.add_argument("--batch-seconds", type=float, default=200)
    p.add_argument(
        "--compile",
        nargs="?",
        const="encoder",
        choices=["encoder", "layers"],
        help="faster for large jobs; slow start",
    )
    a = p.parse_args(argv)

    from .model import KLabASR

    asr = KLabASR.from_pretrained(
        a.model, device=a.device, dtype=a.dtype, batch_seconds=a.batch_seconds, compile=a.compile
    )
    for path, text in zip(a.audio, asr.transcribe(a.audio), strict=True):
        print(f"{path}\t{text}")


if __name__ == "__main__":
    main()
