"""Proposal setup (1): frozen Gemma with the full tool catalog in the prompt.

No hypernetwork and no adapter. The ordered catalog from the official evaluation
files is placed in the user turn, followed by the query. Accuracy is reported
separately for each evaluation file, as the evaluation README requires.

Example:
    python -m tool_selection.setup1_prompt_catalog \
        --data-dir $PSCRATCH/tool-lora-data/eval --limit 5
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from tool_selection.jamal_data import EVAL_FILES, EvalRecord, load_checksums, load_eval_file

EXPERIMENT_ID = "setup_1_prompt_catalog"
PROMPT_VERSION = "setup1_prompt_catalog_v1"

# Shared instruction text. Adapter setups (2)-(4) should reuse INSTRUCTION verbatim
# and only change how the catalog is delivered.
INSTRUCTION = (
    "Select the single tool that best handles the user request. "
    "Reply with only its exact tool name and no other text."
)


def render_catalog(tools: tuple[dict[str, Any], ...] | list[dict[str, Any]]) -> str:
    """One complete tool definition per line, in the supplied order, unmodified."""
    return "\n".join(json.dumps(tool, ensure_ascii=False) for tool in tools)


def render_prompt(record: EvalRecord) -> str:
    return (
        "You can use the following tools. Each line is one tool definition in JSON.\n\n"
        f"{render_catalog(record.tools)}\n\n"
        f"{INSTRUCTION}\n\n"
        f"User request: {record.query}"
    )


def parse_free_form(raw_output: str, candidates: list[str]) -> str | None:
    """Return the single catalog name in the output; None if missing or ambiguous."""
    direct = raw_output.strip().strip("`\"' \t\r\n")
    if direct in candidates:
        return direct
    found = [
        name
        for name in candidates
        if re.search(
            rf"(?<![A-Za-z0-9_.-]){re.escape(name)}(?![A-Za-z0-9_.-])", raw_output
        )
    ]
    return found[0] if len(found) == 1 else None


def allowed_next_tokens(
    candidate_ids: list[list[int]], generated: list[int], stop_id: int
) -> list[int]:
    """Tokens that keep `generated` a prefix of some candidate name (or end it)."""
    allowed: set[int] = set()
    for ids in candidate_ids:
        if generated == ids[: len(generated)]:
            allowed.add(ids[len(generated)] if len(generated) < len(ids) else stop_id)
    return sorted(allowed or {stop_id})


def kv_cache_bytes(config: Any, seq_len: int, bytes_per_value: int = 2) -> int:
    """Theoretical KV-cache size for one sequence (keys + values, all layers).

    Gemma 2 alternates sliding-window (even layers) and global attention, so
    sliding layers hold at most `sliding_window` positions. This is the logical
    footprint of the request, not the size of HF's preallocated cache buffer.
    """
    layers = config.num_hidden_layers
    per_position = 2 * config.num_key_value_heads * config.head_dim * bytes_per_value
    window = getattr(config, "sliding_window", None)
    positions = 0
    for layer in range(layers):
        is_sliding = window is not None and layer % 2 == 0
        positions += min(seq_len, window) if is_sliding else seq_len
    return positions * per_position


def _percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = (len(ordered) - 1) * p
    lower = int(index)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (index - lower)


def _stats(values: list[float]) -> dict[str, float | None]:
    return {
        "mean": statistics.fmean(values) if values else None,
        "p50": _percentile(values, 0.50),
        "p95": _percentile(values, 0.95),
        "max": max(values) if values else None,
    }


def _git(root: Path, *args: str) -> str | None:
    try:
        return subprocess.check_output(
            ["git", *args], cwd=root, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


class PromptCatalogRunner:
    def __init__(self, model_name: str, attn_implementation: str, seed: int):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessor

        if not torch.cuda.is_available():
            raise RuntimeError("setup 1 must run on a GPU node (CUDA not available)")
        self.torch = torch
        self.seed = seed
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.bfloat16,
            attn_implementation=attn_implementation,
        ).to("cuda")
        self.model.eval()
        self.max_positions = self.model.config.max_position_embeddings
        self.stop_id = self.tokenizer.convert_tokens_to_ids("<end_of_turn>")
        self.eos_ids = [self.tokenizer.eos_token_id, self.stop_id]

        runner = self

        class TimedConstraint(LogitsProcessor):
            """Records when each token's logits are ready; optionally constrains."""

            def __init__(self, prompt_len: int, candidate_ids: list[list[int]] | None):
                self.prompt_len = prompt_len
                self.candidate_ids = candidate_ids
                self.timestamps: list[float] = []

            def __call__(self, input_ids, scores):
                runner.torch.cuda.synchronize()
                self.timestamps.append(time.perf_counter())
                if self.candidate_ids is None:
                    return scores
                generated = input_ids[0, self.prompt_len :].tolist()
                allowed = allowed_next_tokens(self.candidate_ids, generated, runner.stop_id)
                mask = runner.torch.full_like(scores, float("-inf"))
                mask[:, allowed] = 0
                return scores + mask

        self.TimedConstraint = TimedConstraint

    def predict(self, record: EvalRecord, selection_mode: str, max_new_tokens: int):
        torch = self.torch
        from transformers import LogitsProcessorList

        torch.manual_seed(self.seed)
        torch.cuda.manual_seed_all(self.seed)
        chat = [{"role": "user", "content": render_prompt(record)}]
        input_ids = self.tokenizer.apply_chat_template(
            chat, add_generation_prompt=True, return_tensors="pt"
        ).to("cuda")
        prompt_tokens = int(input_ids.shape[-1])
        if prompt_tokens + max_new_tokens > self.max_positions:
            raise ValueError(
                f"{record.record_id}: prompt has {prompt_tokens} tokens, exceeding the "
                f"model limit of {self.max_positions}; refusing to truncate the catalog"
            )

        candidates = record.tool_names
        candidate_ids = None
        if selection_mode == "candidate_constrained":
            candidate_ids = [
                self.tokenizer.encode(name, add_special_tokens=False) for name in candidates
            ]
            max_new_tokens = max(map(len, candidate_ids)) + 1
        processor = self.TimedConstraint(prompt_tokens, candidate_ids)

        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        started = time.perf_counter()
        with torch.inference_mode():
            outputs = self.model.generate(
                input_ids=input_ids,
                attention_mask=torch.ones_like(input_ids),
                max_new_tokens=max_new_tokens,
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
        ttft = stamps[0] - started if stamps else None
        tpot = (stamps[-1] - stamps[0]) / (len(stamps) - 1) if len(stamps) > 1 else None

        predicted = parse_free_form(raw_output, candidates)
        return {
            "id": record.record_id,
            "file": record.file,
            "index": record.index,
            "query": record.query,
            "num_tools": len(candidates),
            "correct_tool": record.correct_tool,
            "predicted_tool": predicted,
            "raw_output": raw_output,
            "valid": predicted is not None,
            "correct": predicted == record.correct_tool,
            "prompt_tokens": prompt_tokens,
            "output_tokens": output_tokens,
            "ttft_seconds": ttft,
            "tpot_seconds": tpot,
            "total_seconds": finished - started,
            "peak_gpu_memory_bytes": int(torch.cuda.max_memory_allocated()),
            "kv_cache_bytes_theoretical": kv_cache_bytes(
                self.model.config, prompt_tokens + output_tokens
            ),
        }


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    correct = sum(row["correct"] for row in rows)
    return {
        "examples": n,
        "correct": correct,
        "accuracy": correct / n if n else None,
        "valid_selection_rate": sum(row["valid"] for row in rows) / n if n else None,
        "prompt_tokens": _stats([row["prompt_tokens"] for row in rows]),
        "ttft_seconds": _stats([row["ttft_seconds"] for row in rows if row["ttft_seconds"] is not None]),
        "tpot_seconds": _stats([row["tpot_seconds"] for row in rows if row["tpot_seconds"] is not None]),
        "total_seconds": _stats([row["total_seconds"] for row in rows]),
        "peak_gpu_memory_bytes_max": max((row["peak_gpu_memory_bytes"] for row in rows), default=None),
        "kv_cache_bytes_theoretical": _stats([row["kv_cache_bytes_theoretical"] for row in rows]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--files", nargs="+", default=list(EVAL_FILES), choices=EVAL_FILES)
    parser.add_argument("--limit", type=int, default=None, help="first N records per file")
    parser.add_argument("--model", default="google/gemma-2-2b-it")
    parser.add_argument(
        "--selection-mode",
        default="candidate_constrained",
        choices=["candidate_constrained", "free_form"],
    )
    parser.add_argument("--max-new-tokens", type=int, default=32)
    # Gemma 2 relies on attention-logit soft-capping, which only the eager path applies.
    parser.add_argument("--attn-implementation", default="eager")
    parser.add_argument("--seed", type=int, default=5470)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("tool_selection/results") / EXPERIMENT_ID
    )
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    # Load and verify every file before spending time loading the model.
    datasets = {name: load_eval_file(args.data_dir, name) for name in args.files}
    if args.limit is not None:
        datasets = {name: recs[: args.limit] for name, recs in datasets.items()}

    runner = PromptCatalogRunner(args.model, args.attn_implementation, args.seed)
    torch = runner.torch
    import transformers

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    suffix = f"_limit{args.limit}" if args.limit is not None else ""
    run_dir = args.output_dir / f"{timestamp}_{args.selection_mode}{suffix}"
    run_dir.mkdir(parents=True, exist_ok=False)

    checksums = load_checksums()
    manifest = {
        "experiment_id": EXPERIMENT_ID,
        "prompt_version": PROMPT_VERSION,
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
        "example_prompt": render_prompt(next(iter(datasets.values()))[0]),
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    per_file: dict[str, Any] = {}
    for name, records in datasets.items():
        rows = []
        with (run_dir / f"predictions_{Path(name).stem}.jsonl").open("w") as out:
            for i, record in enumerate(records):
                row = runner.predict(record, args.selection_mode, args.max_new_tokens)
                rows.append(row)
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
                out.flush()
                print(
                    f"[{name} {i + 1}/{len(records)}] expected={row['correct_tool']} "
                    f"predicted={row['predicted_tool']} correct={row['correct']} "
                    f"prompt_tokens={row['prompt_tokens']}",
                    flush=True,
                )
        per_file[name] = summarize(rows)

    summary = {
        "experiment_id": EXPERIMENT_ID,
        "prompt_version": PROMPT_VERSION,
        "selection_mode": args.selection_mode,
        "model": args.model,
        "gpu": manifest["gpu"],
        "per_file": per_file,
        "finished_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    print(f"\nResults: {run_dir}")
    print(f"{'file':<36}{'acc':>8}{'valid':>8}{'tokens':>9}{'ttft_p50':>10}{'peakGiB':>9}")
    for name, s in per_file.items():
        print(
            f"{name:<36}{s['accuracy']:>8.3f}{s['valid_selection_rate']:>8.3f}"
            f"{s['prompt_tokens']['mean']:>9.0f}{s['ttft_seconds']['p50']:>10.3f}"
            f"{s['peak_gpu_memory_bytes_max'] / 2**30:>9.2f}"
        )


if __name__ == "__main__":
    main()
    # Importing transformers pulls in DeepSpeed, which leaves background threads
    # alive and hangs interpreter shutdown. All results are written and closed
    # above, so force a clean exit (same workaround as tool_selection/run_eval.py).
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
