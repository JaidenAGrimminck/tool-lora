from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np


def wilson_interval(successes: int, total: int, z: float = 1.95996398454):
    proportion = successes / total
    denominator = 1 + z * z / total
    center = (proportion + z * z / (2 * total)) / denominator
    margin = (
        z
        * math.sqrt(
            proportion * (1 - proportion) / total + z * z / (4 * total * total)
        )
        / denominator
    )
    return center - margin, center + margin


def load_run(path: Path) -> dict[str, Any]:
    summary = json.loads((path / "summary.json").read_text())
    config = json.loads((path / "config.json").read_text())
    predictions = [
        json.loads(line)
        for line in (path / "predictions.jsonl").read_text().splitlines()
        if line.strip()
    ]
    return {"path": path, "summary": summary, "config": config, "rows": predictions}


def discover_runs(root: Path, canonical: Path) -> list[dict[str, Any]]:
    runs = []
    for path in root.iterdir():
        if not path.is_dir() or not (path / "summary.json").is_file():
            continue
        run = load_run(path)
        summary = run["summary"]
        if (
            summary.get("examples") == 200
            and summary.get("selection_mode") == "candidate_constrained"
            and summary.get("dataset_sha256")
            == "5294fb87a2cd542e2abf728aa6b911bc52b439da1632f2e6ef2b0fcc10a1319c"
        ):
            runs.append(run)
    runs.sort(key=lambda run: run["summary"]["created_at_utc"])
    canonical_resolved = canonical.resolve()
    if not any(run["path"].resolve() == canonical_resolved for run in runs):
        raise ValueError("canonical run is not present in the discovered full runs")
    return runs


def run_label(run: dict[str, Any], canonical: Path, replay_index: int) -> str:
    if run["path"].resolve() == canonical.resolve():
        return "Canonical"
    order_seed = run["summary"].get("catalog_order_seed")
    if order_seed is None:
        return f"Exact replay {replay_index}"
    return f"Order seed {order_seed}"


def analyze(runs_root: Path, canonical_path: Path, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    runs = discover_runs(runs_root, canonical_path)
    canonical = next(
        run for run in runs if run["path"].resolve() == canonical_path.resolve()
    )

    replay_count = 0
    labels = []
    for run in runs:
        if run["path"].resolve() != canonical_path.resolve() and run["summary"].get(
            "catalog_order_seed"
        ) is None:
            replay_count += 1
            labels.append(run_label(run, canonical_path, replay_count))
        else:
            labels.append(run_label(run, canonical_path, replay_count))

    canonical_correct = np.array(
        [bool(row["correct"]) for row in canonical["rows"]], dtype=float
    )
    rng = np.random.default_rng(5470)
    bootstrap = rng.choice(
        canonical_correct, size=(10_000, len(canonical_correct)), replace=True
    ).mean(axis=1)
    bootstrap_ci = np.quantile(bootstrap, [0.025, 0.975]).tolist()
    wilson_ci = wilson_interval(
        int(canonical_correct.sum()), len(canonical_correct)
    )

    canonical_predictions = {
        row["id"]: tuple(row["predicted_tools"]) for row in canonical["rows"]
    }
    run_summaries = []
    for label, run in zip(labels, runs):
        disagreements = sum(
            tuple(row["predicted_tools"]) != canonical_predictions[row["id"]]
            for row in run["rows"]
        )
        run_summaries.append(
            {
                "label": label,
                "result_dir": run["path"].name,
                "catalog_order_seed": run["summary"].get("catalog_order_seed"),
                "correct": run["summary"]["correct"],
                "accuracy": run["summary"]["tool_selection_accuracy"],
                "prediction_disagreements_vs_canonical": disagreements,
            }
        )

    by_size: dict[int, list[bool]] = defaultdict(list)
    for row in canonical["rows"]:
        by_size[int(row["catalog_tools"])].append(bool(row["correct"]))
    size_summary = {}
    for size, values in sorted(by_size.items()):
        correct = sum(values)
        interval = wilson_interval(correct, len(values))
        size_summary[str(size)] = {
            "examples": len(values),
            "correct": correct,
            "accuracy": correct / len(values),
            "wilson_95_ci": list(interval),
        }

    permutation_accuracies = [
        item["accuracy"]
        for item in run_summaries
        if item["catalog_order_seed"] is not None
    ]
    exact_replays = [
        item
        for item in run_summaries
        if item["label"].startswith("Exact replay")
    ]
    analysis = {
        "canonical": {
            "examples": 200,
            "correct": int(canonical_correct.sum()),
            "accuracy": float(canonical_correct.mean()),
            "bootstrap_resamples": 10_000,
            "bootstrap_95_ci": bootstrap_ci,
            "wilson_95_ci": list(wilson_ci),
        },
        "exact_replay": {
            "runs": len(exact_replays),
            "all_predictions_identical": all(
                item["prediction_disagreements_vs_canonical"] == 0
                for item in exact_replays
            ),
        },
        "catalog_order_sensitivity": {
            "runs": len(permutation_accuracies),
            "mean_accuracy": float(np.mean(permutation_accuracies))
            if permutation_accuracies
            else None,
            "sample_std_accuracy": float(np.std(permutation_accuracies, ddof=1))
            if len(permutation_accuracies) > 1
            else None,
            "min_accuracy": min(permutation_accuracies, default=None),
            "max_accuracy": max(permutation_accuracies, default=None),
        },
        "accuracy_by_catalog_size": size_summary,
        "runs": run_summaries,
    }
    (output_dir / "analysis.json").write_text(
        json.dumps(analysis, indent=2, sort_keys=True) + "\n"
    )

    plt.style.use("seaborn-v0_8-whitegrid")
    blue = "#2563EB"
    orange = "#EA580C"

    accuracies = [item["accuracy"] * 100 for item in run_summaries]
    fig, ax = plt.subplots(figsize=(9.2, 4.8))
    x = np.arange(len(accuracies))
    colors = [blue if item["catalog_order_seed"] is None else orange for item in run_summaries]
    ax.scatter(x, accuracies, s=75, color=colors, zorder=3)
    ax.axhline(canonical_correct.mean() * 100, color=blue, linewidth=1.5)
    ax.axhspan(wilson_ci[0] * 100, wilson_ci[1] * 100, color=blue, alpha=0.12)
    ax.set_xticks(x, labels, rotation=25, ha="right")
    ax.set_ylabel("Tool-selection accuracy (%)")
    ax.set_title("Pretrained D2L baseline: reproducibility and catalog-order robustness")
    ax.set_ylim(max(0, min(accuracies + [wilson_ci[0] * 100]) - 5), 100)
    ax.text(
        0.01,
        0.03,
        f"Shaded band: canonical Wilson 95% CI ({wilson_ci[0]*100:.1f}–{wilson_ci[1]*100:.1f}%)",
        transform=ax.transAxes,
        fontsize=9,
    )
    fig.tight_layout()
    fig.savefig(output_dir / "accuracy_robustness.png", dpi=200)
    plt.close(fig)

    sizes = sorted(by_size)
    size_acc = [np.mean(by_size[size]) * 100 for size in sizes]
    size_ci = [wilson_interval(sum(by_size[size]), len(by_size[size])) for size in sizes]
    lower = [acc - low * 100 for acc, (low, _) in zip(size_acc, size_ci)]
    upper = [high * 100 - acc for acc, (_, high) in zip(size_acc, size_ci)]
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    bars = ax.bar([str(size) for size in sizes], size_acc, color=blue, alpha=0.88)
    ax.errorbar(
        np.arange(len(sizes)),
        size_acc,
        yerr=[lower, upper],
        fmt="none",
        ecolor="#111827",
        capsize=5,
    )
    for bar, size, accuracy in zip(bars, sizes, size_acc):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 1.2,
            f"{sum(by_size[size])}/{len(by_size[size])}\n{accuracy:.1f}%",
            ha="center",
            fontsize=9,
        )
    ax.set_xlabel("Candidate tools in original BFCL catalog")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Canonical accuracy by catalog size (Wilson 95% CI)")
    ax.set_ylim(0, 105)
    fig.tight_layout()
    fig.savefig(output_dir / "accuracy_by_catalog_size.png", dpi=200)
    plt.close(fig)

    internalize = [row["internalize_seconds"] for row in canonical["rows"]]
    generate = [row["generate_seconds"] for row in canonical["rows"]]
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    box = ax.boxplot(
        [internalize, generate],
        tick_labels=["Generate adapter", "Select tool"],
        patch_artist=True,
        showfliers=True,
    )
    for patch, color in zip(box["boxes"], [blue, orange]):
        patch.set_facecolor(color)
        patch.set_alpha(0.8)
    ax.set_ylabel("Seconds per example")
    ax.set_title("Canonical per-example latency distributions")
    fig.tight_layout()
    fig.savefig(output_dir / "latency_distributions.png", dpi=200)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-root", type=Path, required=True)
    parser.add_argument("--canonical", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    analyze(args.runs_root, args.canonical, args.output_dir)


if __name__ == "__main__":
    main()
