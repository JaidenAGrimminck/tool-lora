"""Compare an independent query-only adapter run with D2L partial context or reuse.

Run manifests and coverage must agree before comparing IDs and output.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

from tool_selection.adapter_prompts import ADAPTER_PROMPT_VERSION
from tool_selection.jamal_data import EVAL_FILES


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def compare_rows(filename: str, reference: list[dict], candidate: list[dict]) -> list[str]:
    if not reference or not candidate:
        return [f"{filename}: both prediction files must be nonempty"]
    for rows in (reference, candidate):
        for row in rows:
            if (not isinstance(row, dict) or not isinstance(row.get("id"), str)
                or not row["id"] or not isinstance(row.get("raw_output"), str)
                or "predicted_tool" not in row
                or (row["predicted_tool"] is not None and not isinstance(row["predicted_tool"], str))):
                return [f"{filename}: invalid prediction row (id, raw_output, predicted_tool required)"]
    errors: list[str] = []
    ref_ids = [row["id"] for row in reference]
    cand_ids = [row["id"] for row in candidate]
    if len(ref_ids) != len(set(ref_ids)):
        errors.append(f"{filename}: duplicate ids in the reference")
    if len(cand_ids) != len(set(cand_ids)):
        errors.append(f"{filename}: duplicate ids in the candidate")
    if ref_ids != cand_ids:
        missing = sorted(set(ref_ids) - set(cand_ids))
        extra = sorted(set(cand_ids) - set(ref_ids))
        if missing or extra:
            errors.append(
                f"{filename}: record ids differ (missing {missing}, extra {extra})"
            )
        else:
            errors.append(f"{filename}: record id order differs")
    candidate_by_id = {row["id"]: row for row in candidate}
    for row in reference:
        other = candidate_by_id.get(row["id"])
        if other is None:
            continue
        if other.get("predicted_tool") != row.get("predicted_tool") or other.get(
            "raw_output"
        ) != row.get("raw_output"):
            errors.append(
                f"{row['id']}: predicted {other.get('predicted_tool')!r} "
                f"!= {row.get('predicted_tool')!r} or raw_output differs"
            )
    return errors


def load_run(path: Path) -> tuple[dict, dict[str, list[dict]]]:
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    summary = json.loads((path / "summary.json").read_text(encoding="utf-8"))
    counts = manifest["expected_counts"]
    checksums = manifest["data_sha256"]
    stats = summary["per_file"]
    if not all(isinstance(item, dict) for item in (counts, checksums, stats)):
        raise ValueError(f"{path}: malformed file metadata")
    if not counts or not set(counts) <= set(EVAL_FILES) or set(counts) != set(checksums) or set(counts) != set(stats):
        raise ValueError(f"{path}: selected files differ or are empty")
    for digest in (manifest["checkpoint_sha256"], *checksums.values()):
        if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError(f"{path}: missing or invalid SHA-256")
    if type(manifest["seed"]) is not int or manifest["attn_implementation"] not in ("eager", "flash_attention_2"):
        raise ValueError(f"{path}: invalid seed or attention setting")
    expected = {f"predictions_{Path(name).stem}.jsonl" for name in counts}
    if expected != {item.name for item in path.glob("predictions_*.jsonl")}:
        raise ValueError(f"{path}: prediction file set does not match the manifest")
    rows_by_file = {}
    for name, count in counts.items():
        rows = load_jsonl(path / f"predictions_{Path(name).stem}.jsonl")
        if type(count) is not int or count < 1 or len(rows) != count or stats[name]["examples"] != count:
            raise ValueError(f"{path}: {name} prediction count differs from the manifest")
        rows_by_file[name] = rows
    return manifest, rows_by_file


def compare_runs(reference: Path, candidate: Path) -> list[str]:
    try:
        ref, ref_rows = load_run(reference)
        cand, cand_rows = load_run(candidate)
        if (ref["evaluation_prompt_version"] != ADAPTER_PROMPT_VERSION
            or ref["prompt_mode"] != "query_only" or ref["execution_mode"] != "sequential_independent"):
            raise ValueError("reference must be an independent query-only adapter run")
        if cand.get("execution_mode") == "sequential_reuse":
            if cand["evaluation_prompt_version"] != ADAPTER_PROMPT_VERSION or cand["prompt_mode"] != "query_only":
                raise ValueError("reuse candidate must use the query-only adapter prompt")
        elif cand["model_mode"] != "d2l" or cand["context_mode"] != "query_only":
            raise ValueError("candidate must use D2L query-only mode")
        for key in ("checkpoint_sha256", "base_model", "data_sha256", "expected_counts", "seed",
                    "attn_implementation", "selection_mode"):
            if ref[key] is None or ref[key] != cand[key]:
                raise ValueError(f"run manifests differ on {key}")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return [f"cannot compare runs: {exc}"]
    return [error for name in ref_rows
            for error in compare_rows(name, ref_rows[name], cand_rows[name])]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    args = parser.parse_args(argv)
    errors = compare_runs(args.reference, args.candidate)
    if errors:
        for error in errors:
            print(error)
        return 1
    print("predictions agree")
    return 0


if __name__ == "__main__":
    sys.exit(main())
