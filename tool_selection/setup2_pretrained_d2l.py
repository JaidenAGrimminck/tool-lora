"""Proposal setup (2): official eight-file eval with pretrained gemma_demo D2L.

The complete ordered catalog is internalized by the released Doc-to-LoRA
hypernetwork. The model-visible query contains only the shared selection instruction
and the user request. Accuracy is reported separately for every official eval file.

Example:
    python -m tool_selection.setup2_pretrained_d2l \
        --data-dir /global/cfs/cdirs/m4999/studentdata/tool-lora --limit 5
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import statistics
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from tool_selection.backends import D2LBackend
from tool_selection.jamal_data import EVAL_FILES, EvalRecord, load_checksums, load_eval_file
from tool_selection.scoring import extract_tool_names
from tool_selection.setup1_prompt_catalog import INSTRUCTION

EXPERIMENT_ID = "setup_2_pretrained_gemma_demo_official"
CATALOG_VERSION = "jamal_catalog_json_lines_v1"
QUERY_VERSION = "shared_selection_instruction_v1"
CHECKPOINT_HF_REPO = "SakanaAI/doc-to-lora"
CHECKPOINT_HF_REVISION = "7514da3cf18439265aef805f2a00170199e44456"
DEFAULT_CHECKPOINT = Path("trained_d2l/gemma_demo/checkpoint-80000/pytorch_model.bin")


def render_internalized_catalog(record: EvalRecord) -> str:
    """Render the same ordered definitions setup 1 places in its prompt."""
    lines = "\n".join(json.dumps(tool, ensure_ascii=False) for tool in record.tools)
    return (
        "You can use the following tools. Each line is one tool definition in JSON.\n\n"
        f"{lines}"
    )


def render_adapter_query(record: EvalRecord) -> str:
    """Model-visible text: shared instruction and request, but no catalog schemas."""
    return f"{INSTRUCTION}\n\nUser request: {record.query}"


def backend_tools(record: EvalRecord) -> list[dict[str, Any]]:
    """Flatten OpenAI wrappers for the shared D2L candidate-name constraint."""
    return [dict(tool["function"]) for tool in record.tools]


def _percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = (len(ordered) - 1) * p
    lower = int(index)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (index - lower)


def _stats(values: list[float | int]) -> dict[str, float | None]:
    numeric = [float(value) for value in values]
    return {
        "mean": statistics.fmean(numeric) if numeric else None,
        "p50": _percentile(numeric, 0.50),
        "p95": _percentile(numeric, 0.95),
        "max": max(numeric) if numeric else None,
    }


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    correct = sum(bool(row["correct"]) for row in rows)
    return {
        "examples": n,
        "correct": correct,
        "accuracy": correct / n if n else None,
        "valid_selection_rate": sum(bool(row["valid"]) for row in rows) / n if n else None,
        "catalog_characters": _stats([row["catalog_characters"] for row in rows]),
        "query_prompt_tokens": _stats([row["prompt_tokens"] for row in rows]),
        "internalize_seconds": _stats([row["internalize_seconds"] for row in rows]),
        "generate_seconds": _stats([row["generate_seconds"] for row in rows]),
        "peak_gpu_memory_bytes_max": max(
            (row["peak_gpu_memory_bytes"] for row in rows if row["peak_gpu_memory_bytes"] is not None),
            default=None,
        ),
    }


def _git(root: Path, *args: str) -> str | None:
    try:
        return subprocess.check_output(
            ["git", *args], cwd=root, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--files", nargs="+", default=list(EVAL_FILES), choices=EVAL_FILES)
    parser.add_argument("--limit", type=int, default=None, help="first N records per file")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--seed", type=int, default=5470)
    parser.add_argument(
        "--selection-mode",
        default="candidate_constrained",
        choices=["candidate_constrained"],
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("tool_selection/results") / EXPERIMENT_ID
    )
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    datasets = {name: load_eval_file(args.data_dir, name) for name in args.files}
    if args.limit is not None:
        datasets = {name: records[: args.limit] for name, records in datasets.items()}

    config = {
        "backend": "d2l_gemma_demo",
        "checkpoint_path": str(args.checkpoint),
        "selection_mode": args.selection_mode,
        "seed": args.seed,
        "use_flash_attn": True,
        "max_new_tokens": 32,
    }
    runner = D2LBackend(config)
    torch = runner.torch
    import transformers

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    suffix = f"_limit{args.limit}" if args.limit is not None else ""
    run_dir = args.output_dir / f"{timestamp}_{args.selection_mode}{suffix}"
    run_dir.mkdir(parents=True, exist_ok=False)

    checksums = load_checksums()
    manifest = {
        "experiment_id": EXPERIMENT_ID,
        "catalog_version": CATALOG_VERSION,
        "query_version": QUERY_VERSION,
        "args": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "command": " ".join(sys.argv),
        "git_commit": _git(root, "rev-parse", "HEAD"),
        "git_dirty": bool(_git(root, "status", "--porcelain")),
        "data_sha256": {name: checksums[name] for name in args.files},
        "checkpoint_hf_repo": CHECKPOINT_HF_REPO,
        "checkpoint_hf_revision": CHECKPOINT_HF_REVISION,
        "checkpoint_path": str(args.checkpoint),
        "checkpoint_size_bytes": args.checkpoint.stat().st_size,
        "python": sys.version,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "gpu": torch.cuda.get_device_name(0),
        "gpu_total_memory_bytes": torch.cuda.get_device_properties(0).total_memory,
        "platform": platform.platform(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "example_internalized_catalog": render_internalized_catalog(next(iter(datasets.values()))[0]),
        "example_model_query": render_adapter_query(next(iter(datasets.values()))[0]),
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    per_file: dict[str, Any] = {}
    for name, records in datasets.items():
        rows: list[dict[str, Any]] = []
        output_path = run_dir / f"predictions_{Path(name).stem}.jsonl"
        with output_path.open("w", encoding="utf-8") as output:
            for index, record in enumerate(records):
                catalog = render_internalized_catalog(record)
                prediction = runner.predict(catalog, render_adapter_query(record), backend_tools(record))
                predicted_names = extract_tool_names(prediction.raw_output, record.tool_names)
                predicted = predicted_names[0] if len(predicted_names) == 1 else None
                row = {
                    "id": record.record_id,
                    "file": record.file,
                    "index": record.index,
                    "query": record.query,
                    "num_tools": len(record.tools),
                    "candidate_tool_names": record.tool_names,
                    "correct_tool": record.correct_tool,
                    "predicted_tool": predicted,
                    "raw_output": prediction.raw_output,
                    "valid": predicted is not None,
                    "correct": predicted == record.correct_tool,
                    "catalog_characters": len(catalog),
                    "internalize_seconds": prediction.internalize_seconds,
                    "generate_seconds": prediction.generate_seconds,
                    "peak_gpu_memory_bytes": prediction.peak_gpu_memory_bytes,
                    "prompt_tokens": prediction.prompt_tokens,
                    "output_tokens": prediction.output_tokens,
                }
                rows.append(row)
                output.write(json.dumps(row, ensure_ascii=False) + "\n")
                output.flush()
                print(
                    f"[{name} {index + 1}/{len(records)}] expected={record.correct_tool} "
                    f"predicted={predicted} correct={row['correct']}",
                    flush=True,
                )
        per_file[name] = summarize(rows)

    summary = {
        "experiment_id": EXPERIMENT_ID,
        "catalog_version": CATALOG_VERSION,
        "query_version": QUERY_VERSION,
        "selection_mode": args.selection_mode,
        "base_model": runner.model.base_model.name_or_path,
        "checkpoint_hf_repo": CHECKPOINT_HF_REPO,
        "checkpoint_hf_revision": CHECKPOINT_HF_REVISION,
        "gpu": manifest["gpu"],
        "per_file": per_file,
        "finished_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    print(f"\nResults: {run_dir}")
    print(f"{'file':<36}{'correct':>10}{'accuracy':>10}{'valid':>10}")
    for name, result in per_file.items():
        print(
            f"{name:<36}{result['correct']:>5}/{result['examples']:<4}"
            f"{result['accuracy']:>10.3f}{result['valid_selection_rate']:>10.3f}"
        )


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
