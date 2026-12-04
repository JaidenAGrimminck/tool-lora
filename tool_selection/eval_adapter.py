"""Evaluate a D2L hypernetwork checkpoint on the official evaluation set.

Used for proposal setups (2)-(4): the released gemma_demo checkpoint (setup 2) and
any checkpoint saved by continued training (setups 3 and 4). For each question:

  1. the hypernetwork internalizes the ordered tool catalog (render_adapter_context)
     and produces a LoRA adapter for Gemma;
  2. the adapted Gemma sees the query (and optionally the historical names list),
     wrapped in the repo chat template;
  3. greedy decoding, constrained to the catalog names, picks one tool.

Accuracy is reported per file. Timing separates the one-time adapter generation
(internalize) from answering (TTFT / TPOT), matching setup 1's measurements.

Run from the repository root (D2L loads chat_templates/ by relative path):
    python -m tool_selection.eval_adapter \
        --checkpoint trained_d2l/gemma_demo/checkpoint-80000/pytorch_model.bin \
        --experiment-id setup_2_pretrained_gemma_demo \
        --data-dir $PSCRATCH/tool-lora-data/eval --limit 5
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from tool_selection.adapter_prompts import (
    ADAPTER_PROMPT_VERSIONS,
    render_adapter_context,
    render_adapter_prompt,
)
from tool_selection.jamal_data import EVAL_FILES, EvalRecord, load_checksums, load_eval_file, sha256_file
from tool_selection.setup1_prompt_catalog import (
    _git,
    _stats,
    allowed_next_tokens,
    kv_cache_bytes,
    parse_free_form,
    summarize,
)


CSV_FIELDS = (
    "file",
    "index",
    "query",
    "num_tools",
    "correct_tool",
    "predicted_tool",
    "correct",
    "raw_output",
    "valid",
    "prompt_tokens",
    "output_tokens",
    "ttft_seconds",
    "tpot_seconds",
    "internalize_seconds",
    "total_seconds",
    "peak_gpu_memory_bytes",
    "kv_cache_bytes_theoretical",
)


def export_to_csv(results: list[dict[str, Any]], csv_path: Path) -> None:
    """Export detailed results to CSV for manual analysis."""
    if not results:
        return

    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for result in results:
            row = {k: result.get(k) for k in CSV_FIELDS}
            writer.writerow(row)


def internalize_for_inference(model: Any, context: str) -> None:
    import torch

    with torch.inference_mode():
        model.internalize(context)


def restore_single_lora_hook(model: Any) -> None:
    # generate() wrapped the forward hooks with the previous request's adapter.
    adapter = model.generated_loras
    if not adapter:
        raise RuntimeError("missing generated adapter")
    model.reset()
    model.patch_lora_forward()
    model.generated_loras = adapter


class AdapterRunner:
    def __init__(self, checkpoint: Path, seed: int, use_flash_attn: bool, prompt_mode: str = "query_only"):
        import torch
        from transformers import LogitsProcessor

        from ctx_to_lora.model_loading import get_tokenizer
        from ctx_to_lora.modeling.hypernet import ModulatedPretrainedModel

        if not torch.cuda.is_available():
            raise RuntimeError("adapter evaluation must run on a GPU node")
        if not checkpoint.is_file():
            raise FileNotFoundError(f"missing checkpoint: {checkpoint}")
        self.torch = torch
        self.seed = seed
        self.prompt_mode = prompt_mode
        state_dict = torch.load(checkpoint, weights_only=False, map_location="cpu")
        self.model = ModulatedPretrainedModel.from_state_dict(
            state_dict, train=False, use_sequence_packing=False, use_flash_attn=use_flash_attn
        )
        self.model.eval()
        self.model.reset()
        self.base_model_name = self.model.base_model.name_or_path
        # Same tokenizer + chat template the training pipeline uses.
        self.tokenizer = get_tokenizer(self.base_model_name)
        self.stop_id = self.tokenizer.convert_tokens_to_ids("<end_of_turn>")
        self.eos_ids = [self.tokenizer.eos_token_id, self.stop_id]
        self.config = self.model.base_model.config

        runner = self

        class TimedConstraint(LogitsProcessor):
            def __init__(self, prompt_len: int, candidate_ids: list[list[int]]):
                self.prompt_len = prompt_len
                self.candidate_ids = candidate_ids
                self.timestamps: list[float] = []

            def __call__(self, input_ids, scores):
                runner.torch.cuda.synchronize()
                self.timestamps.append(time.perf_counter())
                generated = input_ids[0, self.prompt_len :].tolist()
                allowed = allowed_next_tokens(self.candidate_ids, generated, runner.stop_id)
                mask = runner.torch.full_like(scores, float("-inf"))
                mask[:, allowed] = 0
                return scores + mask

        self.TimedConstraint = TimedConstraint

    def predict(self, record: EvalRecord) -> dict[str, Any]:
        try:
            return self._predict(record, render_adapter_context(record.tools), reuse=False)
        finally:
            self.model.reset()

    def predict_file(self, records: list[EvalRecord], *, reuse: bool) -> list[dict[str, Any]]:
        if not reuse:
            return [self.predict(record) for record in records]
        groups: dict[str, list[int]] = {}
        for index, record in enumerate(records):
            groups.setdefault(render_adapter_context(record.tools), []).append(index)
        rows: dict[int, dict[str, Any]] = {}
        for context, indices in groups.items():
            try:
                for offset, index in enumerate(indices):
                    rows[index] = self._predict(records[index], context, reuse=offset > 0)
            finally:
                self.model.reset()
        return [rows[index] for index in range(len(records))]

    def _predict(self, record: EvalRecord, context: str, *, reuse: bool) -> dict[str, Any]:
        torch = self.torch
        from transformers import LogitsProcessorList

        torch.manual_seed(self.seed)
        torch.cuda.manual_seed_all(self.seed)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

        internalize_seconds = 0.0
        if reuse:
            restore_single_lora_hook(self.model)
        else:
            self.model.reset()
            torch.cuda.synchronize()
            started = time.perf_counter()
            internalize_for_inference(self.model, context)
            torch.cuda.synchronize()
            internalize_seconds = time.perf_counter() - started
            if not self.model.generated_loras:
                raise RuntimeError(f"{record.record_id}: missing generated adapter")

        names = record.tool_names
        chat = [
            {"role": "system", "content": ""},
            {"role": "user", "content": render_adapter_prompt(names, record.query, self.prompt_mode)},
        ]
        input_ids = self.tokenizer.apply_chat_template(
            chat, add_generation_prompt=True, add_special_tokens=False, return_tensors="pt"
        ).to(self.model.device)
        prompt_tokens = int(input_ids.shape[-1])

        # 3. constrained greedy choice among the catalog names
        candidate_ids = [self.tokenizer.encode(n, add_special_tokens=False) for n in names]
        processor = self.TimedConstraint(prompt_tokens, candidate_ids)
        torch.cuda.synchronize()
        started = time.perf_counter()
        with torch.inference_mode():
            outputs = self.model.generate(
                input_ids=input_ids,
                attention_mask=torch.ones_like(input_ids),
                max_new_tokens=max(map(len, candidate_ids)) + 1,
                do_sample=False,
                logits_processor=LogitsProcessorList([processor]),
                eos_token_id=self.eos_ids,
                pad_token_id=self.tokenizer.pad_token_id,
            )
        torch.cuda.synchronize()
        finished = time.perf_counter()

        generated_ids = outputs[0, prompt_tokens:]
        output_tokens = int(generated_ids.shape[-1])
        raw_output = self.tokenizer.decode(generated_ids, skip_special_tokens=True)
        stamps = processor.timestamps
        predicted = parse_free_form(raw_output, names)
        return {
            "id": record.record_id,
            "file": record.file,
            "index": record.index,
            "query": record.query,
            "num_tools": len(names),
            "correct_tool": record.correct_tool,
            "predicted_tool": predicted,
            "raw_output": raw_output,
            "valid": predicted is not None,
            "correct": predicted == record.correct_tool,
            "context_characters": len(context),
            "catalog_fingerprint": hashlib.sha256(context.encode("utf-8")).hexdigest(),
            "adapter_reused": reuse,
            "prompt_tokens": prompt_tokens,
            "output_tokens": output_tokens,
            "internalize_seconds": internalize_seconds,
            "ttft_seconds": stamps[0] - started if stamps else None,
            "tpot_seconds": (stamps[-1] - stamps[0]) / (len(stamps) - 1) if len(stamps) > 1 else None,
            "total_seconds": finished - started,
            "peak_gpu_memory_bytes": int(torch.cuda.max_memory_allocated()),
            "kv_cache_bytes_theoretical": kv_cache_bytes(self.config, prompt_tokens + output_tokens),
        }


def main(argv: list[str] | None = None, *, legacy_csv: bool = False) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--experiment-id", required=True,
                        help="e.g. setup_2_pretrained_gemma_demo, setup_4_reduced_training")
    parser.add_argument("--tag", default=None,
                        help="label for this checkpoint, e.g. step500 (default: parent dir name)")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--files", nargs="+", default=list(EVAL_FILES), choices=EVAL_FILES)
    parser.add_argument("--limit", type=int, default=None, help="first N records per file")
    parser.add_argument("--seed", type=int, default=5470)
    parser.add_argument("--no-flash-attn", action="store_true")
    parser.add_argument("--output-root", type=Path, default=Path("tool_selection/results"))
    parser.add_argument("--prompt-mode", choices=ADAPTER_PROMPT_VERSIONS, default="query_only")
    parser.add_argument("--training-prompt-version", help="known training prompt version for this checkpoint")
    parser.add_argument("--reuse-adapter", action="store_true", default=legacy_csv,
                        help="reuse adapters for identical full catalogs within each file")
    parser.add_argument("--batch-size", type=int, choices=[1], help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.batch_size is not None:
        print("--batch-size is deprecated; generation is sequential", file=sys.stderr)
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")

    datasets = {name: load_eval_file(args.data_dir, name) for name in args.files}
    if args.limit is not None:
        datasets = {name: recs[: args.limit] for name, recs in datasets.items()}

    if any(not records for records in datasets.values()):
        parser.error("every selected file must have at least one record")
    checkpoint_sha256 = sha256_file(args.checkpoint)
    runner = AdapterRunner(args.checkpoint, args.seed, not args.no_flash_attn, args.prompt_mode)
    torch = runner.torch
    import transformers

    tag = args.tag or args.checkpoint.parent.name
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    suffix = f"_limit{args.limit}" if args.limit is not None else ""
    run_dir = args.output_root / args.experiment_id / f"{timestamp}_{tag}{suffix}"
    run_dir.mkdir(parents=True, exist_ok=False)

    root = Path(__file__).resolve().parents[1]
    checksums = load_checksums()
    first = next(iter(datasets.values()))[0]
    prompt_version = ADAPTER_PROMPT_VERSIONS[args.prompt_mode]
    run_metadata = {
        "prompt_version": prompt_version,
        "evaluation_prompt_version": prompt_version,
        "training_prompt_version": args.training_prompt_version,
        "prompt_mode": args.prompt_mode,
        "batch_size": 1,
        "execution_mode": "sequential_reuse" if args.reuse_adapter else "sequential_independent",
    }
    manifest = {
        **run_metadata,
        "experiment_id": args.experiment_id,
        "checkpoint": str(args.checkpoint),
        "checkpoint_sha256": checkpoint_sha256,
        "expected_counts": {name: len(records) for name, records in datasets.items()},
        "seed": args.seed,
        "attn_implementation": runner.config._attn_implementation,
        "checkpoint_tag": tag,
        "base_model": runner.base_model_name,
        "selection_mode": "candidate_constrained",
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "command": " ".join(sys.argv),
        "git_commit": _git(root, "rev-parse", "HEAD"),
        "git_dirty": bool(_git(root, "status", "--porcelain")),
        "data_sha256": {name: checksums[name] for name in args.files},
        "python": sys.version,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "gpu": torch.cuda.get_device_name(0),
        "gpu_total_memory_bytes": torch.cuda.get_device_properties(0).total_memory,
        "platform": platform.platform(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "example_prompt": render_adapter_prompt(first.tool_names, first.query, args.prompt_mode),
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    per_file: dict[str, Any] = {}
    all_rows = []
    for name, records in datasets.items():
        predictions = runner.predict_file(records, reuse=True) if args.reuse_adapter else map(runner.predict, records)
        rows = []
        stem = Path(name).stem
        with (run_dir / f"predictions_{stem}.jsonl").open("w", encoding="utf-8") as out:
            for index, row in enumerate(predictions, 1):
                rows.append(row)
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
                out.flush()
                if index == 1 or index % 10 == 0:
                    print(f"[{name} {index}/{len(records)}] predicted={row['predicted_tool']}", flush=True)
        if legacy_csv:
            export_to_csv(rows, run_dir / f"results_analysis_{stem}.csv")
            all_rows.extend(rows)
        stats = summarize(rows)
        stats["internalize_seconds"] = _stats([r["internalize_seconds"] for r in rows])
        stats["adapter_hits"] = sum(row["adapter_reused"] for row in rows)
        stats["adapter_builds"] = len(rows) - stats["adapter_hits"]
        per_file[name] = stats
        print(f"[{name}] {len(rows)} records, {stats['adapter_hits']} adapter hits", flush=True)
    if legacy_csv:
        export_to_csv(all_rows, run_dir / "results_analysis.csv")

    counts = {key: sum(stats[key] for stats in per_file.values())
              for key in ("adapter_hits", "adapter_builds")}
    manifest.update(counts)
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    summary = {
        **run_metadata,
        **counts,
        "experiment_id": args.experiment_id,
        "checkpoint_tag": tag,
        "selection_mode": "candidate_constrained",
        "model": runner.base_model_name,
        "gpu": manifest["gpu"],
        "per_file": per_file,
        "finished_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    print(f"\nResults: {run_dir}")
    print(f"{'file':<36}{'acc':>8}{'tokens':>8}{'intern_p50':>12}{'ttft_p50':>10}{'peakGiB':>9}")
    for name, s in per_file.items():
        print(f"{name:<36}{s['accuracy']:>8.3f}{s['prompt_tokens']['mean']:>8.0f}"
              f"{s['internalize_seconds']['p50']:>12.3f}{s['ttft_seconds']['p50']:>10.3f}"
              f"{s['peak_gpu_memory_bytes_max'] / 2**30:>9.2f}")


if __name__ == "__main__":
    main()
    # DeepSpeed (imported by transformers) hangs interpreter shutdown; see setup 1.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
