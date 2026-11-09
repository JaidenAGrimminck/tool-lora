"""Generate the setup (2) official-eval table and accuracy graph."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from tool_selection.report_setup1 import FAMILIES, collect

TEXT = "#0b0b0b"
SECONDARY = "#52514e"
GRID = "#e4e3df"
SURFACE = "#fcfcfb"


def wilson_interval(correct: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (math.nan, math.nan)
    p = correct / n
    denominator = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denominator
    half = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denominator
    return centre - half, centre + half


def make_accuracy_graph(series: dict[str, list[dict]], output: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 4.6), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    for family, points in series.items():
        style = FAMILIES[family]
        x = [point["tools"] for point in points]
        y = [100 * point["accuracy"] for point in points]
        intervals = [wilson_interval(point["correct"], point["examples"]) for point in points]
        lower = [value - 100 * interval[0] for value, interval in zip(y, intervals)]
        upper = [100 * interval[1] - value for value, interval in zip(y, intervals)]
        ax.errorbar(
            x,
            y,
            yerr=[lower, upper],
            color=style["color"],
            marker=style["marker"],
            linewidth=2,
            capsize=4,
            label=style["label"],
        )
    ax.set_title("Setup 2 — pretrained D2L tool selection", loc="left", color=TEXT)
    ax.set_xlabel("Tools in catalog", color=SECONDARY)
    ax.set_ylabel("Accuracy (%) · error bars = 95% CI", color=SECONDARY)
    ax.set_xticks([4, 8, 16, 24])
    ax.set_ylim(0, 100)
    ax.grid(axis="y", color=GRID)
    ax.set_axisbelow(True)
    ax.legend(frameon=False)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(output, dpi=200)
    plt.close(fig)


def make_markdown(summary: dict, series: dict[str, list[dict]], source: str) -> str:
    by_size: dict[int, dict[str, dict]] = {}
    for family, points in series.items():
        for point in points:
            by_size.setdefault(point["tools"], {})[family] = point

    def accuracy_cells(point: dict | None) -> tuple[str, str]:
        if point is None:
            return "—", "—"
        low, high = wilson_interval(point["correct"], point["examples"])
        return (
            f"**{100 * point['accuracy']:.1f}%** ({point['correct']}/{point['examples']})",
            f"{100 * low:.1f}–{100 * high:.1f}",
        )

    lines = [
        "# Setup 2 results — pretrained `gemma_demo` D2L adapter",
        "",
        f"- Base model: `{summary.get('base_model')}`",
        f"- Released checkpoint revision: `{summary.get('checkpoint_hf_revision')}`",
        f"- Selection: `{summary.get('selection_mode')}`, greedy decoding",
        f"- GPU: {summary.get('gpu')}",
        "- Data: official CS5470 evaluation set, 200 records per file",
        "- Catalog schemas are internalized by D2L and are absent from the model query",
        f"- Source: `{source}`",
        "",
        "## Accuracy",
        "",
        "| Tools | Random anonymous | 95% CI | Hard named | 95% CI |",
        "|---:|---:|---:|---:|---:|",
    ]
    for size in sorted(by_size):
        random_value, random_ci = accuracy_cells(by_size[size].get("random_anonymous"))
        named_value, named_ci = accuracy_cells(by_size[size].get("hard_named"))
        lines.append(f"| {size} | {random_value} | {random_ci} | {named_value} | {named_ci} |")

    totals: dict[str, tuple[int, int]] = {}
    for family, points in series.items():
        totals[family] = (
            sum(point["correct"] for point in points),
            sum(point["examples"] for point in points),
        )
    overall_correct = sum(correct for correct, _ in totals.values())
    overall_examples = sum(examples for _, examples in totals.values())
    pooled = " | ".join(
        f"{FAMILIES[family]['label']}: **{100 * correct / examples:.1f}%** "
        f"({correct}/{examples})"
        for family, (correct, examples) in totals.items()
    )
    lines.extend(
        [
            "",
            f"Pooled: {pooled} | Overall: **{100 * overall_correct / overall_examples:.1f}%** "
            f"({overall_correct}/{overall_examples}).",
            "",
            "## Single-request adapter cost",
            "",
            "| File | Internalize p50 | Generate p50 | Peak GPU memory | Valid |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for family in ("random_anonymous", "hard_named"):
        for point in series.get(family, []):
            lines.append(
                f"| `{point['file']}` "
                f"| {1000 * point['internalize_seconds']['p50']:.0f} ms "
                f"| {1000 * point['generate_seconds']['p50']:.0f} ms "
                f"| {point['peak_gpu_memory_bytes_max'] / 2**30:.2f} GiB "
                f"| {100 * point['valid_selection_rate']:.0f}% |"
            )
    lines.extend(
        [
            "",
            "Internalization is measured once per catalog in this evaluator. A serving system can "
            "reuse the resulting adapter across multiple queries, so amortized measurements should "
            "be reported separately.",
            "",
            "## Graph",
            "",
            "![Accuracy by catalog size](accuracy_vs_tools.png)",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()

    summary = json.loads(args.summary.read_text(encoding="utf-8"))
    series = collect(summary)
    output = args.out_dir or args.summary.parent / "report"
    output.mkdir(parents=True, exist_ok=True)
    make_accuracy_graph(series, output / "accuracy_vs_tools.png")
    (output / "RESULTS.md").write_text(
        make_markdown(summary, series, str(args.summary)), encoding="utf-8"
    )
    print(f"Wrote report to {output}")


if __name__ == "__main__":
    main()
