"""Tables and graphs for a setup (1) prompt-catalog run.

Reads the run's summary.json and writes, into <run_dir>/report/ by default:
  RESULTS.md                    accuracy and cost tables
  accuracy_vs_tools.png         accuracy per catalog size, one line per eval family
  prompt_tokens_vs_tools.png    prompt length per catalog size
  ttft_vs_tools.png             median time to first token per catalog size
  peak_memory_vs_tools.png      peak GPU memory per catalog size
  setup1_overview.png           the four graphs as small multiples

Example:
    python -m tool_selection.report_setup1 \
        tool_selection/results/setup_1_prompt_catalog/<run>/summary.json
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Validated categorical slots 1-2 (light mode) from the dataviz reference palette.
FAMILIES = {
    "random_anonymous": {"label": "Random anonymous", "color": "#2a78d6", "marker": "o"},
    "hard_named": {"label": "Hard named", "color": "#eb6834", "marker": "s"},
}
TEXT_PRIMARY = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
GRID = "#e4e3df"
SURFACE = "#fcfcfb"
FILE_RE = re.compile(r"^(random_anonymous|hard_named)_(\d+)_tools\.jsonl$")


def wilson_interval(correct: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (math.nan, math.nan)
    p = correct / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return (centre - half, centre + half)


def collect(summary: dict) -> dict[str, list[dict]]:
    """Group per-file summaries by family, sorted by catalog size."""
    series: dict[str, list[dict]] = {family: [] for family in FAMILIES}
    for name, stats in summary["per_file"].items():
        match = FILE_RE.match(name)
        if not match:
            continue
        family, size = match.group(1), int(match.group(2))
        series[family].append({"file": name, "tools": size, **stats})
    for points in series.values():
        points.sort(key=lambda p: p["tools"])
    return {family: points for family, points in series.items() if points}


def _style(ax, title: str, ylabel: str, sizes: list[int]) -> None:
    ax.set_facecolor(SURFACE)
    ax.set_title(title, loc="left", fontsize=12, color=TEXT_PRIMARY, pad=10)
    ax.set_xlabel("Tools in catalog", color=TEXT_SECONDARY)
    ax.set_ylabel(ylabel, color=TEXT_SECONDARY)
    ax.set_xticks(sizes)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_SECONDARY, length=0)


def _line(ax, points, key_fn, family, label_fmt, band=None):
    """Draw one series; return its end label (text, x, y) for _place_end_labels."""
    style = FAMILIES[family]
    xs = [p["tools"] for p in points]
    ys = [key_fn(p) for p in points]
    if band is not None:
        lo, hi = zip(*(band(p) for p in points))
        ax.fill_between(xs, lo, hi, color=style["color"], alpha=0.12, linewidth=0)
    ax.plot(
        xs, ys, color=style["color"], linewidth=2, marker=style["marker"],
        markersize=7, markeredgecolor=SURFACE, markeredgewidth=1.5,
        label=style["label"],
    )
    return (f"{style['label']}  {label_fmt(ys[-1])}", xs[-1], ys[-1])


def _place_end_labels(ax, labels, min_gap_frac: float = 0.07) -> None:
    """Direct-label line ends, nudging labels apart when the lines converge."""
    low, high = ax.get_ylim()
    gap = (high - low) * min_gap_frac
    placed = sorted(labels, key=lambda item: item[2])
    targets = [y for _, _, y in placed]
    for i in range(1, len(targets)):
        if targets[i] - targets[i - 1] < gap:
            shift = (gap - (targets[i] - targets[i - 1])) / 2
            targets[i - 1] -= shift
            targets[i] += shift
    for (text, x, _), target in zip(placed, targets):
        ax.annotate(
            text, xy=(x, target), xytext=(10, 0), textcoords="offset points",
            va="center", fontsize=9, color=TEXT_PRIMARY,
        )


def plot_accuracy(ax, series, sizes):
    labels = [
        _line(
            ax, points, lambda p: 100 * p["accuracy"], family, lambda v: f"{v:.1f}%",
            band=lambda p: tuple(100 * v for v in wilson_interval(p["correct"], p["examples"])),
        )
        for family, points in series.items()
    ]
    _style(ax, "Tool-selection accuracy", "Accuracy (%)  · band = 95% CI", sizes)
    ax.set_ylim(50, 100)
    _place_end_labels(ax, labels)


def plot_tokens(ax, series, sizes):
    labels = [
        _line(ax, points, lambda p: p["prompt_tokens"]["mean"], family, lambda v: f"{v:,.0f}")
        for family, points in series.items()
    ]
    _style(ax, "Prompt length (catalog in context)", "Mean prompt tokens", sizes)
    ax.set_ylim(0, None)
    _place_end_labels(ax, labels)


def plot_ttft(ax, series, sizes):
    labels = [
        _line(ax, points, lambda p: 1000 * p["ttft_seconds"]["p50"], family, lambda v: f"{v:.0f} ms")
        for family, points in series.items()
    ]
    _style(ax, "Time to first token", "Median TTFT (ms)", sizes)
    ax.set_ylim(0, None)
    _place_end_labels(ax, labels)


def plot_memory(ax, series, sizes):
    labels = [
        _line(ax, points, lambda p: p["peak_gpu_memory_bytes_max"] / 2**30, family, lambda v: f"{v:.2f} GiB")
        for family, points in series.items()
    ]
    _style(ax, "Peak GPU memory (single request)", "Peak allocated (GiB)", sizes)
    ax.set_ylim(0, None)
    _place_end_labels(ax, labels)


PANELS = {
    "accuracy_vs_tools.png": plot_accuracy,
    "prompt_tokens_vs_tools.png": plot_tokens,
    "ttft_vs_tools.png": plot_ttft,
    "peak_memory_vs_tools.png": plot_memory,
}


def _finish(fig, ax_list, subtitle: str) -> None:
    handles, labels = ax_list[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", frameon=False, ncol=2,
               labelcolor=TEXT_PRIMARY)
    fig.text(0.01, 0.005, subtitle, fontsize=8, color=TEXT_SECONDARY)
    for ax in ax_list:
        ax.margins(x=0.08)
        right = max(ax.get_xticks())
        ax.set_xlim(None, right + (right - min(ax.get_xticks())) * 0.45)


def make_figures(series, out_dir: Path, subtitle: str) -> None:
    sizes = sorted({p["tools"] for points in series.values() for p in points})
    plt.rcParams.update({"font.size": 10, "figure.facecolor": SURFACE})
    for filename, plot in PANELS.items():
        fig, ax = plt.subplots(figsize=(6.4, 4.2))
        plot(ax, series, sizes)
        _finish(fig, [ax], subtitle)
        fig.tight_layout(rect=(0, 0.03, 1, 0.93))
        fig.savefig(out_dir / filename, dpi=200)
        plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.4))
    for ax, plot in zip(axes.flat, PANELS.values()):
        plot(ax, series, sizes)
    _finish(fig, list(axes.flat), subtitle)
    fig.suptitle("Setup 1 — Gemma 2-2B with the full tool catalog in the prompt",
                 x=0.01, ha="left", fontsize=14, color=TEXT_PRIMARY)
    fig.tight_layout(rect=(0, 0.03, 1, 0.94))
    fig.savefig(out_dir / "setup1_overview.png", dpi=200)
    plt.close(fig)


def _ms(seconds: float | None, digits: int) -> str:
    return "—" if seconds is None else f"{1000 * seconds:.{digits}f} ms"


def make_markdown(summary, series, out_dir: Path, source: str) -> str:
    lines = [
        "# Setup 1 results — Gemma 2-2B, full tool catalog in the prompt",
        "",
        f"- Model: `{summary.get('model')}` (no hypernetwork, no adapter)",
        f"- Selection: `{summary.get('selection_mode')}`, greedy decoding",
        f"- Prompt version: `{summary.get('prompt_version')}`",
        f"- GPU: {summary.get('gpu')}",
        "- Data: official CS5470 evaluation set, 200 records per file",
        f"- Source: `{source}`",
        "",
        "## Accuracy",
        "",
        "| Tools | Random anonymous | 95% CI | Hard named | 95% CI |",
        "|---:|---:|---:|---:|---:|",
    ]
    by_size: dict[int, dict[str, dict]] = {}
    for family, points in series.items():
        for p in points:
            by_size.setdefault(p["tools"], {})[family] = p

    def acc_cells(p):
        if p is None:
            return "—", "—"
        lo, hi = wilson_interval(p["correct"], p["examples"])
        return (
            f"**{100 * p['accuracy']:.1f}%** ({p['correct']}/{p['examples']})",
            f"{100 * lo:.1f}–{100 * hi:.1f}",
        )

    for size in sorted(by_size):
        ra, ra_ci = acc_cells(by_size[size].get("random_anonymous"))
        hn, hn_ci = acc_cells(by_size[size].get("hard_named"))
        lines.append(f"| {size} | {ra} | {ra_ci} | {hn} | {hn_ci} |")

    totals = {}
    for family, points in series.items():
        c = sum(p["correct"] for p in points)
        n = sum(p["examples"] for p in points)
        totals[family] = (c, n)
    all_c = sum(c for c, _ in totals.values())
    all_n = sum(n for _, n in totals.values())
    avg = " | ".join(
        f"{FAMILIES[f]['label']}: **{100 * c / n:.1f}%** ({c}/{n})"
        for f, (c, n) in totals.items()
    )
    lines += [
        "",
        f"Pooled: {avg} | Overall: **{100 * all_c / all_n:.1f}%** ({all_c}/{all_n}).",
        "",
        "## Cost of carrying the catalog in context",
        "",
        "| File | Prompt tokens (mean) | TTFT p50 | TTFT p95 | TPOT p50 | Peak GPU mem | KV cache (mean) | Valid |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for family, points in series.items():
        for p in points:
            tpot = (p.get("tpot_seconds") or {}).get("p50")
            kv = (p.get("kv_cache_bytes_theoretical") or {}).get("mean")
            lines.append(
                f"| `{p['file']}` | {p['prompt_tokens']['mean']:,.0f} "
                f"| {_ms(p['ttft_seconds'].get('p50'), 0)} "
                f"| {_ms(p['ttft_seconds'].get('p95'), 0)} "
                f"| {_ms(tpot, 1)} "
                f"| {p['peak_gpu_memory_bytes_max'] / 2**30:.2f} GiB "
                f"| {'—' if kv is None else f'{kv / 2**20:.0f} MiB'} "
                f"| {100 * p['valid_selection_rate']:.0f}% |"
            )
    lines += [
        "",
        "Timing is single-request Hugging Face `generate` on one GPU; TTFT includes "
        "prefill of the full prompt. Peak memory is `torch.cuda.max_memory_allocated` "
        "and is dominated by the ~5 GiB of model weights. KV cache is the theoretical "
        "per-request footprint. Batched serving costs are measured separately (vLLM).",
        "",
        "## Graphs",
        "",
        "![Overview](setup1_overview.png)",
        "",
    ]
    text = "\n".join(lines)
    (out_dir / "RESULTS.md").write_text(text, encoding="utf-8")
    return text


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("summary", type=Path)
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()

    summary = json.loads(args.summary.read_text(encoding="utf-8"))
    series = collect(summary)
    out_dir = args.out_dir or args.summary.parent / "report"
    out_dir.mkdir(parents=True, exist_ok=True)
    total = sum(p["examples"] for points in series.values() for p in points)
    subtitle = (
        f"{summary.get('model')} · {summary.get('selection_mode')} · "
        f"{total} examples · {summary.get('gpu')}"
    )
    make_figures(series, out_dir, subtitle)
    make_markdown(summary, series, out_dir, str(args.summary))
    print(f"Wrote report to {out_dir}")


if __name__ == "__main__":
    main()
