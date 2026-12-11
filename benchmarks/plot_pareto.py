"""Accuracy-vs-speed Pareto plot (GPU RTFx x CER strict).

Speed comes from benchmark JSONs (``subsets.<s>.{audio_s, elapsed_s}``; both this repo's
``results/throughput/*.json`` and ``rtfx_bench.py`` / ``competitors_gpu_optimized.py``
``*.summary.json``), summed over ``--subsets``. CER is the published 5-subset asr-ja-bench
v1.1 strict CER from ``--cer-table`` (or, without it, the measured CER over ``--subsets``).

Each model is plotted at its fastest run (stock or with this repo's optimizations). Writes the
overview, a zoom on the fast models (``*_zoom.png``) and a markdown table.

  uv run python benchmarks/plot_pareto.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]

OURS_ID = "TUT-SLP-lab/KLab-ASR-v1.0"
SHORT = {
    OURS_ID: "KLab-ASR v1.0",
    "third-intelligence/Haas-ja-v1.0": "Haas-ja-v1.0",
    "nvidia/parakeet-tdt_ctc-0.6b-ja": "Parakeet TDT-CTC 0.6B ja",
    "ibm-granite/granite-speech-5.0-470m-turboctc": "Granite-Speech 5.0 TurboCTC",
    "kotoba-tech/kotoba-whisper-v2.0": "Kotoba-Whisper v2.0",
    "kotoba-tech/kotoba-whisper-bilingual-v1.0": "Kotoba-Whisper bilingual",
    "CohereLabs/cohere-transcribe-03-2026": "Cohere Transcribe",
    "Qwen/Qwen3-ASR-0.6B": "Qwen3-ASR 0.6B",
    "Qwen/Qwen3-ASR-1.7B": "Qwen3-ASR 1.7B",
    "openai/whisper-large-v3": "Whisper large-v3",
}
OVER_NUDGE = {
    "Parakeet TDT-CTC 0.6B ja": (-6, 8),
    "Granite-Speech 5.0 TurboCTC": (6, 8),
    "Haas-ja-v1.0": (-8, -6),
    "KLab-ASR v1.0": (8, -8),
}
ZOOM_NUDGE = {
    "Granite-Speech 5.0 TurboCTC": (-10, 6),
    "Parakeet TDT-CTC 0.6B ja": (10, -8),
    "Haas-ja-v1.0": (10, 6),
    "KLab-ASR v1.0": (-10, -8),
}
BLUE, GRAY, INK, INK2 = "#257de0", "#8a8a8a", "#191919", "#666666"


def speed_and_cer(path: Path, subsets: list[str]) -> tuple[str, float, float]:
    d = json.loads(path.read_text())
    s = d["subsets"]
    missing = [k for k in subsets if k not in s]
    if missing:
        raise SystemExit(f"{path}: missing subsets {missing}")
    a = sum(s[k]["audio_s"] for k in subsets)
    speed = a / sum(s[k]["elapsed_s"] for k in subsets)
    cer = 100 * sum(s[k]["cer_strict"] * s[k]["audio_s"] for k in subsets) / a
    return d.get("name", ""), speed, cer


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--subsets", nargs="+", default=["jsut", "jvnv", "fleurs"])
    res = ROOT / "results"
    ap.add_argument("--stock", type=Path, nargs="*", default=[res / "competitors_stock"])
    ap.add_argument("--optimized", type=Path, nargs="*", default=[res / "competitors_optimized"])
    ap.add_argument("--ours-stock", type=Path, default=res / "throughput/nemo-bf16-bs512.json")
    ap.add_argument("--ours", type=Path, default=res / "throughput/klab06-b200-k16-encoder.json")
    ap.add_argument("--cer-table", type=Path, default=ROOT / "benchmarks/published_cer_5set.json")
    ap.add_argument("--cer-label", default=None)
    ap.add_argument("--title", default="Japanese ASR on GPU (RTX 6000 Ada)")
    ap.add_argument(
        "--note",
        default="RTFx: measured on this GPU (JSUT+JVNV+FLEURS, batches of 512, same optimizations "
        "for the fast models). CER strict: published asr-ja-bench v1.1 5-subset weighted mean.",
    )
    ap.add_argument("--out", type=Path, default=res / "pareto_gpu.png")
    ap.add_argument("--zoom-min", type=float, default=1000, help="zoomed plot: min RTFx")
    ap.add_argument("--table-out", type=Path, default=res / "pareto_gpu.md")
    a = ap.parse_args()
    table = json.loads(a.cer_table.read_text()) if a.cer_table else None

    runs: dict[str, dict[str, tuple[float, float]]] = {}  # model -> {stock|opt: (speed, cer)}

    def add(path: Path, kind: str, model: str | None = None) -> None:
        name, sp, c = speed_and_cer(path, a.subsets)
        model = model or name
        if table is not None:
            if model not in table:
                print("no published CER, skipped:", model)
                return
            c = table[model]
        prev = runs.setdefault(model, {}).get(kind)
        if prev is None or sp > prev[0]:  # keep the fastest variant
            runs[model][kind] = (sp, c)

    for d in a.stock:
        for f in sorted(d.expanduser().glob("*.summary.json")):
            add(f, "stock")
    for d in a.optimized:
        for f in sorted(d.expanduser().rglob("*.summary.json")):
            add(f, "opt")
    if a.ours_stock:
        add(a.ours_stock, "stock", OURS_ID)
    if a.ours:
        add(a.ours, "opt", OURS_ID)

    best = {m: max(v.values()) for m, v in runs.items()}
    front, lo = [], float("inf")
    for m, (sp, c) in sorted(best.items(), key=lambda kv: -kv[1][0]):
        if c < lo:
            front.append((sp, c, m))
            lo = c
    front.sort()

    for zoom in (False, True):
        out = a.out if not zoom else a.out.with_name(a.out.stem + "_zoom" + a.out.suffix)
        draw(best, front, zoom, a, out)

    on = {m for *_, m in front}
    lines = [
        "| model | RTFx stock | RTFx optimized | CER strict % | Pareto |",
        "|---|---:|---:|---:|:---:|",
    ]
    for m, v in sorted(runs.items(), key=lambda kv: -max(kv[1].values())[0]):
        st = f"{v['stock'][0]:,.0f}" if "stock" in v else "-"
        op = f"**{v['opt'][0]:,.0f}**" if "opt" in v else "-"
        c = max(v.values())[1]
        lines.append(f"| {SHORT.get(m, m)} | {st} | {op} | {c:.2f} | {'✓' if m in on else ''} |")
    md = "\n".join(lines)
    print(md)
    if a.table_out:
        a.table_out.write_text(md + "\n")
    print("wrote", a.out)


def draw(best: dict, front: list, zoom: bool, a: argparse.Namespace, out: Path) -> None:
    """One point per model (its fastest run). zoom: only RTFx >= --zoom-min, linear axis."""
    pts = {m: v for m, v in best.items() if not zoom or v[0] >= a.zoom_min}
    fr = [p for p in front if p[2] in pts]
    fig, ax = plt.subplots(figsize=(8, 5) if zoom else (8, 5.2), dpi=160)
    if not zoom:
        ax.set_xscale("log")
    if len(fr) > 1:
        ax.plot(
            [p[0] for p in fr],
            [p[1] for p in fr],
            ls="--",
            lw=1.3,
            color=INK2,
            zorder=1,
            label="Pareto frontier",
        )
    for m, (x, y) in pts.items():
        ours = m == OURS_ID
        ax.scatter(
            x,
            y,
            s=110 if ours else 60,
            color=BLUE if ours else GRAY,
            edgecolor="white",
            lw=1.5,
            zorder=3,
        )
        label = SHORT.get(m, m)
        if zoom:
            label += f"\nRTFx {x:,.0f} / CER {y:.2f}%"
        nudge = ZOOM_NUDGE if zoom else OVER_NUDGE
        dx, dy = nudge.get(SHORT.get(m, m), (8, 4) if not zoom else (10, 4))
        ax.annotate(
            label,
            (x, y),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=9 if zoom else 8,
            color=INK if ours else INK2,
            fontweight="bold" if ours else "normal",
            ha="right" if dx < 0 else "left",
            va="bottom" if dy >= 0 else "top",
        )
    ax.set_xlabel("RTFx  (faster →)" + ("" if zoom else ", log scale"), color=INK2)
    ax.set_ylabel("CER strict %  (lower is better)", color=INK2)
    ttl = a.title + (" — fast models" if zoom else "")
    ax.set_title(ttl, color=INK, fontsize=11, loc="left")
    if a.note:
        fig.text(0.01, 0.01, a.note, fontsize=7, color=INK2, wrap=True)
    ax.grid(True, color="#e6e6e6", lw=0.8)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    xs = [v[0] for v in pts.values()]
    ys = [v[1] for v in pts.values()]
    if zoom:
        ax.set_xlim(min(xs) * 0.85, max(xs) * 1.12)
        ax.set_ylim(min(ys) - 0.25, max(ys) + 0.35)
    else:
        ax.set_xlim(min(xs) / 1.4, max(xs) * 2.5)
        ax.set_ylim(min(ys) - 0.5, max(ys) + 0.5)
    if len(fr) > 1:
        ax.legend(frameon=False, fontsize=8, loc="upper right")
    fig.tight_layout(rect=(0, 0.05 if a.note else 0, 1, 1))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    print("wrote", out)


if __name__ == "__main__":
    main()
