"""Progress-aware accuracy + serving eval for one checkpoint, with live ETA.

Reuses the tested AdapterRunner from eval_adapter (no changes to that file) and
loops records itself so it can print elapsed / rate / ETA as it goes — so you can
gauge total runtime within the first minute instead of waiting blind.

For each record it records accuracy plus the serving metrics the project cares
about (TTFT, TPOT, one-time adapter-generation cost, peak GPU memory, theoretical
KV-cache), then reports per-file medians grouped by catalog size.

Run from the repo root on a GPU node:
    python -u -m tool_selection.eval_serving \
        --checkpoint train_outputs/runs/<run>/checkpoint-5000/pytorch_model.bin \
        --data-dir $PSCRATCH/tool-lora-data/eval

NOTE: use `python -u` (unbuffered) so progress streams live to the SLURM .out.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from tool_selection.eval_adapter import AdapterRunner
from tool_selection.jamal_data import EVAL_FILES, load_eval_file


def fmt(seconds: float) -> str:
    seconds = int(seconds)
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h:d}:{m:02d}:{s:02d}" if h else f"{m:d}:{s:02d}"


def median(values: list[float]) -> float | None:
    clean = [v for v in values if v is not None]
    return statistics.median(clean) if clean else None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--files", nargs="+", default=list(EVAL_FILES), choices=EVAL_FILES)
    parser.add_argument("--limit", type=int, default=None, help="first N records per file (smoke test)")
    parser.add_argument("--seed", type=int, default=5470)
    parser.add_argument("--no-flash-attn", action="store_true")
    parser.add_argument("--reuse-adapter", action="store_true",
                        help="reuse the adapter across identical catalogs within a file (cache hits)")
    parser.add_argument("--progress-every", type=int, default=10, help="print an ETA line every N records")
    parser.add_argument("--tag", default=None)
    parser.add_argument("--output-root", type=Path, default=Path("tool_selection/results/serving"))
    args = parser.parse_args()

    datasets = {name: load_eval_file(args.data_dir, name) for name in args.files}
    if args.limit is not None:
        datasets = {name: recs[: args.limit] for name, recs in datasets.items()}
    total = sum(len(recs) for recs in datasets.values())
    print(f"Loaded {total} records across {len(datasets)} files. Loading model...", flush=True)

    tag = args.tag or args.checkpoint.parent.name
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = args.output_root / f"{timestamp}_{tag}"
    run_dir.mkdir(parents=True, exist_ok=False)

    load_started = time.perf_counter()
    runner = AdapterRunner(args.checkpoint, args.seed, not args.no_flash_attn)
    print(f"Model loaded in {fmt(time.perf_counter() - load_started)}. Starting eval.\n", flush=True)

    all_rows: list[dict[str, Any]] = []
    per_file: dict[str, dict[str, Any]] = {}
    done = 0
    eval_started = time.perf_counter()

    for name, records in datasets.items():
        if args.reuse_adapter:
            rows = runner.predict_file(records, reuse=True)
            done += len(rows)
            elapsed = time.perf_counter() - eval_started
            rate = done / elapsed if elapsed else 0.0
            eta = (total - done) / rate if rate else 0.0
            print(f"[{done}/{total}] finished {name} | {rate:.2f} rec/s "
                  f"| elapsed {fmt(elapsed)} | ETA {fmt(eta)}", flush=True)
        else:
            rows = []
            for rec in records:
                row = runner.predict(rec)
                rows.append(row)
                done += 1
                if done % args.progress_every == 0 or done == total:
                    elapsed = time.perf_counter() - eval_started
                    rate = done / elapsed if elapsed else 0.0
                    eta = (total - done) / rate if rate else 0.0
                    print(f"[{done}/{total}] {name} | {rate:.2f} rec/s "
                          f"| elapsed {fmt(elapsed)} | ETA {fmt(eta)}", flush=True)
        all_rows.extend(rows)

        correct = sum(r["correct"] for r in rows)
        per_file[name] = {
            "num_tools": rows[0]["num_tools"] if rows else None,
            "n": len(rows),
            "accuracy": correct / len(rows) if rows else None,
            "valid_rate": sum(r["valid"] for r in rows) / len(rows) if rows else None,
            "ttft_p50_ms": _ms(median([r["ttft_seconds"] for r in rows])),
            "tpot_p50_ms": _ms(median([r["tpot_seconds"] for r in rows])),
            "internalize_p50_ms": _ms(median([r["internalize_seconds"] for r in rows])),
            "total_p50_ms": _ms(median([r["total_seconds"] for r in rows])),
            "peak_gpu_gib_p50": _gib(median([r["peak_gpu_memory_bytes"] for r in rows])),
            "kv_theoretical_mib_p50": _mib(median([r["kv_cache_bytes_theoretical"] for r in rows])),
        }

    # Write per-record JSONL + per-file serving summary CSV.
    with (run_dir / "predictions.jsonl").open("w") as f:
        for row in all_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    with (run_dir / "serving_summary.csv").open("w", newline="") as f:
        w = csv.writer(f)
        cols = ["file", "num_tools", "n", "accuracy", "valid_rate", "ttft_p50_ms", "tpot_p50_ms",
                "internalize_p50_ms", "total_p50_ms", "peak_gpu_gib_p50", "kv_theoretical_mib_p50"]
        w.writerow(cols)
        for name, s in per_file.items():
            w.writerow([name] + [s[c] for c in cols[1:]])

    summary = {
        "checkpoint": str(args.checkpoint),
        "base_model": runner.base_model_name,
        "reuse_adapter": args.reuse_adapter,
        "records": total,
        "eval_seconds": time.perf_counter() - eval_started,
        "per_file": per_file,
        "gpu": runner.torch.cuda.get_device_name(0),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "finished_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    print(f"\nDone in {fmt(summary['eval_seconds'])}.")
    print(f"{'file':<30}{'tools':>6}{'acc':>8}{'ttft_ms':>9}{'tpot_ms':>9}{'adaptgen_ms':>12}{'peakGiB':>9}")
    for name, s in per_file.items():
        print(f"{name:<30}{s['num_tools'] or 0:>6}{(s['accuracy'] or 0):>8.3f}"
              f"{(s['ttft_p50_ms'] or 0):>9.1f}{(s['tpot_p50_ms'] or 0):>9.1f}"
              f"{(s['internalize_p50_ms'] or 0):>12.1f}{(s['peak_gpu_gib_p50'] or 0):>9.2f}")
    print(f"\nResults: {run_dir}")


def _ms(v: float | None) -> float | None:
    return round(v * 1000, 2) if v is not None else None


def _gib(v: float | None) -> float | None:
    return round(v / 2**30, 3) if v is not None else None


def _mib(v: float | None) -> float | None:
    return round(v / 2**20, 2) if v is not None else None


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
