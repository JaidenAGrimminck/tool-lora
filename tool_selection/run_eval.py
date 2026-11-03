from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import random
import statistics
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from tool_selection.backends import create_backend
from tool_selection.prompts import (
    CATALOG_FORMAT_VERSION,
    QUERY_TEMPLATE_VERSION,
    render_catalog,
    render_query,
)
from tool_selection.schema import load_jsonl, write_jsonl
from tool_selection.scoring import extract_tool_names, score_selection


def _percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = (len(ordered) - 1) * p
    lower = int(index)
    upper = min(lower + 1, len(ordered) - 1)
    weight = index - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def _git_commit(root: Path) -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _resolved_path(root: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def run(
    config_path: Path,
    limit_override: int | None = None,
    catalog_order_seed_override: int | None = None,
    backend_override=None,
) -> Path:
    root = Path(__file__).resolve().parents[1]
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if catalog_order_seed_override is not None:
        config["catalog_order_seed"] = catalog_order_seed_override
    if config.get("experiment_id") != "setup_2_pretrained_gemma_demo":
        raise ValueError("this baseline runner is frozen to proposal setup (2)")

    dataset_path = _resolved_path(root, config["dataset_path"])
    dataset_sha256 = _sha256(dataset_path)
    expected_sha256 = config.get("dataset_sha256")
    if expected_sha256 is not None and dataset_sha256 != expected_sha256:
        raise ValueError(
            f"dataset hash mismatch: expected {expected_sha256}, got {dataset_sha256}"
        )
    examples = load_jsonl(dataset_path)
    limit = limit_override if limit_override is not None else config.get("limit")
    if limit is not None:
        examples = examples[: int(limit)]

    seed = int(config["seed"])
    random.seed(seed)
    backend = backend_override if backend_override is not None else create_backend(config)

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    config_hash = hashlib.sha256(
        json.dumps(config, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()[:12]
    run_dir = _resolved_path(root, config["output_dir"]) / f"{timestamp}_{config_hash}"
    run_dir.mkdir(parents=True, exist_ok=False)

    rows: list[dict[str, Any]] = []
    for index, example in enumerate(examples):
        tools = list(example.tools)
        catalog_order_seed = config.get("catalog_order_seed")
        if catalog_order_seed is not None:
            example_seed = int.from_bytes(
                hashlib.sha256(
                    f"{catalog_order_seed}:{example.example_id}".encode()
                ).digest()[:8],
                "big",
            )
            random.Random(example_seed).shuffle(tools)
        catalog = render_catalog(tools)
        query = render_query(example.query)
        prediction = backend.predict(catalog, query, tools)
        candidate_names = [tool["name"] for tool in tools]
        predicted_names = extract_tool_names(prediction.raw_output, candidate_names)
        correct = score_selection(predicted_names, example.expected_tools)
        row = {
            "index": index,
            "id": example.example_id,
            "query": example.query,
            "candidate_tool_names": candidate_names,
            "expected_tools": list(example.expected_tools),
            "predicted_tools": predicted_names,
            "raw_output": prediction.raw_output,
            "correct": correct,
            "catalog_characters": len(catalog),
            "catalog_tools": len(example.tools),
            "catalog_order_seed": catalog_order_seed,
            "internalize_seconds": prediction.internalize_seconds,
            "generate_seconds": prediction.generate_seconds,
            "peak_gpu_memory_bytes": prediction.peak_gpu_memory_bytes,
            "prompt_tokens": prediction.prompt_tokens,
            "output_tokens": prediction.output_tokens,
            "metadata": example.metadata,
        }
        rows.append(row)
        print(
            f"[{index + 1}/{len(examples)}] {example.example_id} "
            f"expected={list(example.expected_tools)} predicted={predicted_names} "
            f"correct={correct}",
            flush=True,
        )

    internalize_times = [float(row["internalize_seconds"]) for row in rows]
    generate_times = [float(row["generate_seconds"]) for row in rows]
    valid_predictions = [row for row in rows if row["predicted_tools"]]
    correct_count = sum(bool(row["correct"]) for row in rows)
    peak_memory_values = [
        int(row["peak_gpu_memory_bytes"])
        for row in rows
        if row["peak_gpu_memory_bytes"] is not None
    ]
    summary = {
        "schema_version": 1,
        "experiment_id": config["experiment_id"],
        "backend": config["backend"],
        "selection_mode": config.get("selection_mode", "free_form"),
        "dataset": config["dataset"],
        "dataset_path": str(dataset_path),
        "dataset_sha256": dataset_sha256,
        "examples": len(rows),
        "correct": correct_count,
        "tool_selection_accuracy": correct_count / len(rows),
        "valid_selection_rate": len(valid_predictions) / len(rows),
        "internalize_seconds": {
            "mean": statistics.fmean(internalize_times),
            "p50": _percentile(internalize_times, 0.50),
            "p95": _percentile(internalize_times, 0.95),
        },
        "generate_seconds": {
            "mean": statistics.fmean(generate_times),
            "p50": _percentile(generate_times, 0.50),
            "p95": _percentile(generate_times, 0.95),
        },
        "peak_gpu_memory_bytes_max": max(peak_memory_values, default=None),
        "catalog_format_version": CATALOG_FORMAT_VERSION,
        "query_template_version": QUERY_TEMPLATE_VERSION,
        "seed": seed,
        "catalog_order_seed": config.get("catalog_order_seed"),
        "config_hash": config_hash,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    manifest = {
        "command": " ".join([sys.executable, "-m", "tool_selection.run_eval", "--config", str(config_path)]),
        "resolved_config": config,
        "git_commit": _git_commit(root),
        "python": sys.version,
        "platform": platform.platform(),
        "environment": {
            key: os.environ.get(key)
            for key in ("CUDA_VISIBLE_DEVICES", "HF_HOME", "SLURM_JOB_ID", "SLURM_JOB_NODELIST")
            if os.environ.get(key) is not None
        },
    }

    write_jsonl(run_dir / "predictions.jsonl", rows)
    (run_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (run_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (run_dir / "config.json").write_text(
        json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return run_dir


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--catalog-order-seed", type=int, default=None)
    args = parser.parse_args()
    run(args.config, args.limit, args.catalog_order_seed)
    # DeepSpeed leaves background resources alive on this single-process inference
    # path. Artifacts are fully closed above; force a clean batch-step exit so a
    # multi-run robustness job can advance to its next configuration.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()

