"""Plot capability-retention sweep results in the project's house style.

Reads a sweep.csv produced by eval_retention.py (columns: step, checkpoint,
dataset, base_accuracy, adapted_accuracy, retention_delta) and draws, per
dataset, the D2L-adapted MCQ accuracy across training steps against the base
Gemma reference line.

    python -m tool_selection.plot_retention \
        --sweep-dir tool_selection/results/retention/<timestamp>_sweep
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# House style (matches report_setup1.py / report_setup2.py).
TEXT_PRIMARY = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
GRID = "#e4e3df"
SURFACE = "#fcfcfb"
PALETTE = ["#2a78d6", "#eb6834", "#2e9e6b", "#8a54c9"]  # blue, orange, green, purple

DATASET_LABELS = {
    "arc_challenge": "ARC-Challenge",
    "mmlu": "MMLU",
    "hellaswag": "HellaSwag",
}


def read_sweep(csv_path: Path):
    base: dict[str, float] = {}
    adapted: dict[str, dict[int, float]] = defaultdict(dict)
    with csv_path.open() as f:
        for row in csv.DictReader(f):
            ds = row["dataset"]
            step = int(row["step"])
            if step == -1:  # BASE reference row
                base[ds] = float(row["base_accuracy"])
            else:
                adapted[ds][step] = float(row["adapted_accuracy"])
    return base, adapted


def make_plot(base, adapted, output: Path) -> None:
    plt.rcParams.update({"font.size": 10, "figure.facecolor": SURFACE})
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    ax.set_facecolor(SURFACE)

    datasets = sorted(adapted, key=lambda d: list(DATASET_LABELS).index(d) if d in DATASET_LABELS else 99)
    for i, ds in enumerate(datasets):
        color = PALETTE[i % len(PALETTE)]
        label = DATASET_LABELS.get(ds, ds)
        steps = sorted(adapted[ds])
        ys = [100 * adapted[ds][s] for s in steps]
        ax.plot(steps, ys, color=color, linewidth=2, marker="o", markersize=7,
                markeredgecolor=SURFACE, markeredgewidth=1.5, label=f"D2L adapted · {label}")
        if ds in base:
            b = 100 * base[ds]
            ax.axhline(b, color=color, linewidth=1.4, linestyle="--", alpha=0.7)
            ax.annotate(f"base Gemma {b:.1f}%", xy=(steps[-1], b), xytext=(0, 4),
                        textcoords="offset points", ha="right", va="bottom",
                        fontsize=9, color=color)

    ax.set_title("Capability retention — D2L adapter vs. base Gemma",
                 loc="left", fontsize=12, color=TEXT_PRIMARY, pad=10)
    ax.set_xlabel("Training step", color=TEXT_SECONDARY)
    ax.set_ylabel("MCQ accuracy (%)", color=TEXT_SECONDARY)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_SECONDARY, length=0)
    ax.legend(frameon=False, labelcolor=TEXT_PRIMARY)
    fig.tight_layout()
    fig.savefig(output, dpi=200)
    plt.close(fig)
    print(f"wrote {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--sweep-dir", type=Path, help="dir containing sweep.csv")
    parser.add_argument("--csv", type=Path, help="path to sweep.csv (overrides --sweep-dir)")
    parser.add_argument("--output", type=Path, help="output PNG (default: <dir>/retention.png)")
    args = parser.parse_args()

    csv_path = args.csv or (args.sweep_dir / "sweep.csv" if args.sweep_dir else None)
    if csv_path is None or not csv_path.is_file():
        parser.error("provide --csv or --sweep-dir pointing at a sweep.csv")
    output = args.output or (csv_path.parent / "retention.png")

    base, adapted = read_sweep(csv_path)
    make_plot(base, adapted, output)


if __name__ == "__main__":
    main()
