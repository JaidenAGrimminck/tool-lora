"""Serving comparison: D2L adapter vs. full catalog in context, across catalog sizes.

Shows the core D2L serving claim: the model-visible prompt is query-only, so TTFT
(and KV-cache) stay flat as the catalog grows, while the in-context baseline pays
rising prefill. Both must be measured on the same GPU.

Inputs:
  --d2l         serving_summary.csv from tool_selection.eval_serving
  --incontext   summary.json from tool_selection.setup1_prompt_catalog (setup 1)

    python -m tool_selection.plot_serving_comparison \
        --d2l tool_selection/results/serving/<ts>_checkpoint-5000/serving_summary.csv \
        --incontext tool_selection/results/setup_1_prompt_catalog/<ts>_candidate_constrained/summary.json \
        --out tool_selection/results/serving/serving_comparison.png
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# House style (report_setup1.py).
TEXT_PRIMARY = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
GRID = "#e4e3df"
SURFACE = "#fcfcfb"
D2L_COLOR = "#2a78d6"
INCTX_COLOR = "#eb6834"


def _size(name: str) -> int:
    m = re.search(r"_(\d+)_tools", name)
    return int(m.group(1)) if m else 0


def read_d2l(csv_path: Path) -> dict[int, dict[str, float]]:
    by_size: dict[int, list[dict[str, float]]] = defaultdict(list)
    with csv_path.open() as f:
        for row in csv.DictReader(f):
            size = int(row["num_tools"])
            by_size[size].append({k: _f(row.get(k)) for k in
                                  ("ttft_p50_ms", "tpot_p50_ms", "peak_gpu_gib_p50", "accuracy")})
    return {s: _avg(rows) for s, rows in by_size.items()}


def read_incontext(json_path: Path) -> dict[int, dict[str, float]]:
    s = json.load(json_path.open())
    pf = s.get("per_file", s)
    by_size: dict[int, list[dict[str, float]]] = defaultdict(list)
    for name, d in pf.items():
        size = _size(name)
        by_size[size].append({
            "ttft_p50_ms": _p50(d.get("ttft_seconds")) * 1000,
            "tpot_p50_ms": _p50(d.get("tpot_seconds")) * 1000,
            "peak_gpu_gib_p50": (d.get("peak_gpu_memory_bytes_max") or 0) / 2**30,
            "accuracy": d.get("accuracy") if isinstance(d.get("accuracy"), (int, float)) else 0.0,
        })
    return {s: _avg(rows) for s, rows in by_size.items()}


def _f(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return 0.0


def _p50(v):
    return (v.get("p50") or 0.0) if isinstance(v, dict) else (v or 0.0)


def _avg(rows):
    keys = rows[0].keys()
    return {k: sum(r[k] for r in rows) / len(rows) for k in keys}


def plot(d2l, inctx, out: Path) -> None:
    plt.rcParams.update({"font.size": 10, "figure.facecolor": SURFACE})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.4))
    sizes = sorted(set(d2l) & set(inctx))

    # Panel 1: TTFT vs catalog size.
    ax1.plot(sizes, [inctx[s]["ttft_p50_ms"] for s in sizes], color=INCTX_COLOR, marker="s",
             linewidth=2, markersize=7, markeredgecolor=SURFACE, markeredgewidth=1.5,
             label="Full catalog in context")
    ax1.plot(sizes, [d2l[s]["ttft_p50_ms"] for s in sizes], color=D2L_COLOR, marker="o",
             linewidth=2, markersize=7, markeredgecolor=SURFACE, markeredgewidth=1.5,
             label="D2L adapter (query-only)")
    ax1.set_title("TTFT stays flat with D2L; in-context grows", loc="left",
                  fontsize=12, color=TEXT_PRIMARY, pad=10)
    ax1.set_ylabel("Median TTFT (ms)", color=TEXT_SECONDARY)

    # Panel 2: peak GPU memory vs catalog size.
    ax2.plot(sizes, [inctx[s]["peak_gpu_gib_p50"] for s in sizes], color=INCTX_COLOR, marker="s",
             linewidth=2, markersize=7, markeredgecolor=SURFACE, markeredgewidth=1.5,
             label="Full catalog in context")
    ax2.plot(sizes, [d2l[s]["peak_gpu_gib_p50"] for s in sizes], color=D2L_COLOR, marker="o",
             linewidth=2, markersize=7, markeredgecolor=SURFACE, markeredgewidth=1.5,
             label="D2L adapter")
    ax2.set_title("Peak GPU memory", loc="left", fontsize=12, color=TEXT_PRIMARY, pad=10)
    ax2.set_ylabel("Peak GPU memory (GiB)", color=TEXT_SECONDARY)

    for ax in (ax1, ax2):
        ax.set_xlabel("Tools in catalog", color=TEXT_SECONDARY)
        ax.set_xticks(sizes)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(GRID)
        ax.tick_params(colors=TEXT_SECONDARY, length=0)
        ax.legend(frameon=False, labelcolor=TEXT_PRIMARY)

    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"wrote {out}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--d2l", type=Path, required=True)
    p.add_argument("--incontext", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("tool_selection/results/serving/serving_comparison.png"))
    args = p.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    plot(read_d2l(args.d2l), read_incontext(args.incontext), args.out)


if __name__ == "__main__":
    main()
