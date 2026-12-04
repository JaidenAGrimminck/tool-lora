"""Score the official tool-selection files with CLEF-Flash's choice interface.

One forward pass per example. The original query is the state. Every catalog tool
is one choice. Ground truth is used only after the model returns.

Run from the repository root with the separate CLEF environment, not `.venv`:

    PYTHONPATH=$PWD $PSCRATCH/venvs/clef/bin/python -m tool_selection.eval_decision_model \
        --data-dir "$PSCRATCH/tool-lora-data/eval" --limit 2 --repeat-first 2
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import platform
import shlex
import sys
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, Sequence

from tool_selection.decision_models.records import (
    CONTAMINATION_NOTE,
    MAX_LENGTH,
    MEMORY_NOTE,
    MODEL_ID,
    REVISION,
    SEED,
    TIMING_KIND,
    TIMING_NOTE,
    TOOL_DETAILS,
    VENDOR_SHA256,
)
from tool_selection.jamal_data import EVAL_FILES, EvalRecord, load_checksums, load_eval_file
from tool_selection.setup1_prompt_catalog import _git, _stats

OFFICIAL_EXAMPLE_COUNT = 1600
RESULT_FIELDS = (
    "id",
    "file",
    "index",
    "query",
    "num_tools",
    "correct_tool",
    "predicted_tool",
    "option_label",
    "valid",
    "correct",
    "tool_detail",
    "input_tokens",
    "preprocess_seconds",
    "decision_seconds",
    "end_to_end_seconds",
    "ttft_seconds",
    "tpot_seconds",
    "timing_kind",
    "output_tokens",
    "peak_gpu_memory_bytes",
    "probabilities",
)
_PACKAGE_NAMES = ("torch", "transformers", "safetensors", "huggingface_hub", "pillow")


def score_choice(
    predicted: str | None, correct: str, candidates: Sequence[str]
) -> tuple[bool, bool]:
    valid = predicted is not None and predicted in candidates
    return valid, valid and predicted == correct


def decisions_agree(
    left_label: str,
    right_label: str,
    left_probabilities: Sequence[dict[str, Any]],
    right_probabilities: Sequence[dict[str, Any]],
) -> bool:
    if left_label != right_label or len(left_probabilities) != len(right_probabilities):
        return False
    for left, right in zip(left_probabilities, right_probabilities):
        if left["label"] != right["label"] or left["tool"] != right["tool"]:
            return False
        a, b = float(left["probability"]), float(right["probability"])
        if not (math.isfinite(a) and math.isfinite(b)) or abs(a - b) > 1e-5:
            return False
    return True


def select_records(
    datasets: dict[str, list[EvalRecord]], limit: int | None
) -> dict[str, list[EvalRecord]]:
    """``limit`` is the first N records of each file, after the file is loaded."""
    if limit is None:
        return datasets
    return {name: records[:limit] for name, records in datasets.items()}


def resolve_files(requested: Sequence[str]) -> list[str]:
    if not requested:
        raise SystemExit("select at least one evaluation file")
    unknown = sorted(set(requested) - set(EVAL_FILES))
    if unknown:
        raise SystemExit(f"unknown evaluation files: {unknown}")
    chosen = set(requested)
    return [name for name in EVAL_FILES if name in chosen]


def build_result_row(
    record: EvalRecord,
    *,
    tool_detail: str,
    predicted_tool: str | None,
    option_label: str | None,
    probabilities: Sequence[dict[str, Any]],
    input_tokens: int,
    preprocess_seconds: float,
    decision_seconds: float,
    peak_gpu_memory_bytes: int | None,
) -> dict[str, Any]:
    valid, correct = score_choice(predicted_tool, record.correct_tool, record.tool_names)
    return {
        "id": record.record_id,
        "file": record.file,
        "index": record.index,
        "query": record.query,
        "num_tools": len(record.tools),
        "correct_tool": record.correct_tool,
        "predicted_tool": predicted_tool,
        "option_label": option_label,
        "valid": valid,
        "correct": correct,
        "tool_detail": tool_detail,
        "input_tokens": input_tokens,
        "preprocess_seconds": preprocess_seconds,
        "decision_seconds": decision_seconds,
        "end_to_end_seconds": preprocess_seconds + decision_seconds,
        "ttft_seconds": None,
        "tpot_seconds": None,
        "timing_kind": TIMING_KIND,
        "output_tokens": 0,
        "peak_gpu_memory_bytes": peak_gpu_memory_bytes,
        "probabilities": [dict(item) for item in probabilities],
    }


def condition_of(file_name: str) -> str:
    name = Path(file_name).name
    if name.startswith("random_anonymous"):
        return "random_anonymous"
    if name.startswith("hard_named"):
        return "hard_named"
    raise ValueError(f"no condition for {file_name}")


def aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    count = len(rows)
    correct = sum(bool(row["correct"]) for row in rows)
    elapsed = sum(float(row["end_to_end_seconds"]) for row in rows)
    peaks = [row["peak_gpu_memory_bytes"] for row in rows if row["peak_gpu_memory_bytes"] is not None]
    return {
        "examples": count,
        "correct": correct,
        "accuracy": correct / count if count else None,
        "valid_selection_rate": (
            sum(bool(row["valid"]) for row in rows) / count if count else None
        ),
        "input_tokens": _stats([row["input_tokens"] for row in rows]),
        "preprocess_seconds": _stats([row["preprocess_seconds"] for row in rows]),
        "decision_seconds": _stats([row["decision_seconds"] for row in rows]),
        "end_to_end_seconds": _stats([row["end_to_end_seconds"] for row in rows]),
        "ttft_seconds": None,
        "tpot_seconds": None,
        "timing_kind": TIMING_KIND,
        "decisions_per_second": count / elapsed if elapsed else None,
        "peak_gpu_memory_bytes_max": max(peaks) if peaks else None,
    }


def validate_complete(
    rows_by_file: dict[str, list[dict[str, Any]]], expected_counts: dict[str, int]
) -> None:
    if set(rows_by_file) != set(expected_counts):
        raise RuntimeError(
            "files do not match the selection: "
            f"got {sorted(rows_by_file)} expected {sorted(expected_counts)}"
        )
    for name, expected in expected_counts.items():
        actual = len(rows_by_file[name])
        if actual != expected:
            raise RuntimeError(f"{name}: wrote {actual} of {expected} records; refusing summary")


def assert_official_count(
    rows_by_file: dict[str, list[dict[str, Any]]],
    files: Sequence[str],
    limit: int | None,
) -> None:
    if limit is not None or tuple(files) != tuple(EVAL_FILES):
        return
    total = sum(len(rows) for rows in rows_by_file.values())
    if total != OFFICIAL_EXAMPLE_COUNT:
        raise RuntimeError(
            f"expected {OFFICIAL_EXAMPLE_COUNT} predictions, wrote {total}; refusing summary"
        )


def build_summary(
    rows_by_file: dict[str, list[dict[str, Any]]], meta: dict[str, Any]
) -> dict[str, Any]:
    all_rows = [row for rows in rows_by_file.values() for row in rows]
    by_condition: dict[str, list[dict[str, Any]]] = {}
    by_size: dict[str, list[dict[str, Any]]] = {}
    for row in all_rows:
        by_condition.setdefault(condition_of(row["file"]), []).append(row)
        by_size.setdefault(str(row["num_tools"]), []).append(row)
    return {
        **meta,
        "timing_note": TIMING_NOTE,
        "memory_note": MEMORY_NOTE,
        "contamination_note": CONTAMINATION_NOTE,
        "examples_expected": len(all_rows),
        "examples_completed": len(all_rows),
        "overall": aggregate(all_rows),
        "per_file": {name: aggregate(rows) for name, rows in rows_by_file.items()},
        "by_condition": {key: aggregate(rows) for key, rows in by_condition.items()},
        "by_catalog_size": {key: aggregate(rows) for key, rows in by_size.items()},
        "finished_at_utc": datetime.now(timezone.utc).isoformat(),
    }


def installed_packages() -> dict[str, str | None]:
    found: dict[str, str | None] = {}
    for name in _PACKAGE_NAMES:
        try:
            found[name] = version(name)
        except PackageNotFoundError:
            found[name] = None
    return found


def run_dir_name(started: datetime, detail: str, limit: int | None) -> str:
    stamp = started.astimezone(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    name = f"{stamp}_clef-flash_{detail}"
    if limit is not None:
        name += f"_limit{limit}"
    return name


def build_manifest(
    *,
    experiment_id: str,
    revision: str | None,
    requested_revision: str,
    model_path: str,
    tool_detail: str,
    max_length: int,
    seed: int,
    parameter_count: int,
    dtype: str,
    attn_implementation: str,
    linear_attention_kernel: str,
    capability: str,
    load_seconds: float,
    args: dict[str, Any],
    command: str,
    data_sha256: dict[str, str],
    python_version: str,
    packages: dict[str, str | None],
    gpu: str,
    gpu_total_memory_bytes: int,
    example_request: dict[str, Any],
    started_at_utc: str,
) -> dict[str, Any]:
    root = Path(__file__).resolve().parents[1]
    return {
        "experiment_id": experiment_id,
        "model_id": MODEL_ID,
        "revision": revision,
        "requested_revision": requested_revision,
        "model_source": "hub_snapshot" if revision else "local_unverified",
        "license": "apache-2.0",
        "base_model": "Qwen/Qwen3.5-9B",
        "base_model_license": "apache-2.0",
        "model_path": model_path,
        "vendored_joint_schema_sha256": VENDOR_SHA256,
        "tool_detail": tool_detail,
        "max_length": max_length,
        "selection": "native_choice_argmax",
        "tie_break": "earliest_catalog_index",
        "seed": seed,
        "dtype": dtype,
        "parameter_count": parameter_count,
        "attn_implementation": attn_implementation,
        "linear_attention_kernel": linear_attention_kernel,
        "compute_capability": capability,
        "timing_kind": TIMING_KIND,
        "timing_note": TIMING_NOTE,
        "memory_note": MEMORY_NOTE,
        "contamination_note": CONTAMINATION_NOTE,
        "load_seconds": load_seconds,
        "args": args,
        "command": command,
        "git_commit": _git(root, "rev-parse", "HEAD"),
        "git_dirty": bool(_git(root, "status", "--porcelain")),
        "data_sha256": data_sha256,
        "python": python_version,
        "packages": packages,
        "gpu": gpu,
        "gpu_total_memory_bytes": gpu_total_memory_bytes,
        "platform": platform.platform(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "slurm_array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID"),
        "example_request": example_request,
        "started_at_utc": started_at_utc,
    }


def _csv_cell(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "1" if value else "0"
    if isinstance(value, (list, dict)):
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    return value


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=RESULT_FIELDS, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: _csv_cell(row[key]) for key in RESULT_FIELDS})


def write_results(
    run_dir: Path,
    rows_by_file: dict[str, list[dict[str, Any]]],
    expected_counts: dict[str, int],
    files: Sequence[str],
    limit: int | None,
    manifest: dict[str, Any],
    summary_meta: dict[str, Any],
) -> None:
    """Write outputs only when every selected record is present."""
    validate_complete(rows_by_file, expected_counts)
    assert_official_count(rows_by_file, files, limit)
    run_dir.mkdir(parents=True, exist_ok=True)
    combined: list[dict[str, Any]] = []
    for name, rows in rows_by_file.items():
        stem = Path(name).stem
        _write_jsonl(run_dir / f"predictions_{stem}.jsonl", rows)
        _write_csv(run_dir / "by_condition" / f"predictions_{stem}.csv", rows)
        combined.extend(rows)
    _write_csv(run_dir / "predictions_combined.csv", combined)
    summary = build_summary(rows_by_file, summary_meta)
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def _row_from_decision(record: EvalRecord, detail: str, decision: Any) -> dict[str, Any]:
    return build_result_row(
        record,
        tool_detail=detail,
        predicted_tool=decision.predicted_tool,
        option_label=decision.label,
        probabilities=decision.probabilities,
        input_tokens=decision.input_tokens,
        preprocess_seconds=decision.preprocess_seconds,
        decision_seconds=decision.decision_seconds,
        peak_gpu_memory_bytes=decision.peak_gpu_memory_bytes,
    )


def run_evaluation(args: argparse.Namespace) -> Path:
    from tool_selection.decision_models.clef import ClefRunner
    from tool_selection.decision_models.records import build_choice_record

    files = resolve_files(args.files)
    datasets = {name: load_eval_file(args.data_dir, name) for name in files}
    selected = select_records(datasets, args.limit)
    if any(not records for records in selected.values()):
        raise SystemExit("a selected file has no records after --limit")
    started = datetime.now(timezone.utc)
    runner = ClefRunner(args.model_path, args.revision, args.seed, args.max_length)
    rows_by_file: dict[str, list[dict[str, Any]]] = {}
    repeat_remaining = args.repeat_first
    first_request = None
    for name in files:
        rows: list[dict[str, Any]] = []
        for record in selected[name]:
            if first_request is None:
                first_request = build_choice_record(record, args.tool_detail).request
            decision = runner.evaluate(record, args.tool_detail)
            if repeat_remaining > 1:
                for _ in range(repeat_remaining - 1):
                    again = runner.evaluate(record, args.tool_detail)
                    if not decisions_agree(
                        decision.label,
                        again.label,
                        decision.probabilities,
                        again.probabilities,
                    ):
                        raise RuntimeError(
                            "repeat of the first record disagreed: "
                            f"{decision.label}/{decision.predicted_tool} vs "
                            f"{again.label}/{again.predicted_tool}"
                        )
                repeat_remaining = 1
            rows.append(_row_from_decision(record, args.tool_detail, decision))
        rows_by_file[name] = rows
        correct = sum(bool(row["correct"]) for row in rows)
        print(f"{name}: {correct}/{len(rows)} correct", flush=True)
    if first_request is None:
        raise RuntimeError("no evaluation records")
    manifest_args = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    }
    manifest_args["files"] = files
    manifest = build_manifest(
        experiment_id=args.experiment_id,
        revision=runner.revision,
        requested_revision=args.revision,
        model_path=runner.model_path,
        tool_detail=args.tool_detail,
        max_length=args.max_length,
        seed=args.seed,
        parameter_count=runner.parameter_count,
        dtype=runner.dtype,
        attn_implementation="sdpa",
        linear_attention_kernel=runner.kernel,
        capability=runner.capability,
        load_seconds=runner.load_seconds,
        args=manifest_args,
        command=shlex.join(sys.argv),
        data_sha256={name: load_checksums()[name] for name in files},
        python_version=sys.version,
        packages=installed_packages(),
        gpu=runner.gpu_name,
        gpu_total_memory_bytes=runner.gpu_total_memory_bytes,
        example_request=first_request,
        started_at_utc=started.isoformat(),
    )
    run_dir = args.output_root / args.experiment_id / run_dir_name(
        started, args.tool_detail, args.limit
    )
    write_results(
        run_dir,
        rows_by_file,
        {name: len(records) for name, records in selected.items()},
        files,
        args.limit,
        manifest,
        {
            "experiment_id": args.experiment_id,
            "model_id": MODEL_ID,
            "revision": manifest["revision"],
            "requested_revision": manifest["requested_revision"],
            "model_source": manifest["model_source"],
            "model_path": manifest["model_path"],
            "tool_detail": args.tool_detail,
            "seed": args.seed,
            "dtype": runner.dtype,
            "parameter_count": runner.parameter_count,
            "load_seconds": runner.load_seconds,
            "timing_kind": TIMING_KIND,
        },
    )
    print(run_dir, flush=True)
    return run_dir


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--experiment-id", default="clef_flash")
    parser.add_argument("--output-root", type=Path, default=Path("tool_selection/results"))
    parser.add_argument("--tool-detail", choices=TOOL_DETAILS, default="full")
    parser.add_argument("--limit", type=int, default=None, help="first N records per file")
    parser.add_argument("--files", nargs="*", default=list(EVAL_FILES))
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--model-path", type=Path, default=None)
    parser.add_argument("--revision", default=REVISION)
    parser.add_argument("--max-length", type=int, default=MAX_LENGTH)
    parser.add_argument(
        "--repeat-first",
        type=int,
        default=1,
        help="forward the first record this many times; extra passes must match",
    )
    args = parser.parse_args(argv)
    if args.limit is not None and args.limit < 1:
        raise SystemExit("--limit must be a positive integer")
    if args.repeat_first < 1:
        raise SystemExit("--repeat-first must be a positive integer")
    if args.max_length < 1:
        raise SystemExit("--max-length must be a positive integer")
    return args


def main(argv: list[str] | None = None) -> None:
    run_evaluation(parse_args(argv))


if __name__ == "__main__":
    main()
