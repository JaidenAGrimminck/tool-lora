"""Capability-retention test for the D2L hypernetwork (QLoRA-style).

QLoRA evaluates whether task fine-tuning damages a model's general knowledge
using 100 multiple-choice questions each from MMLU, ARC-Challenge, and HellaSwag.
We do the paired analog for the context-to-LoRA setup:

  * BASE    - model.reset(): adapter disabled, plain Gemma (the reference).
  * ADAPTED - model.internalize(catalog): the hypernetwork-generated tool-selection
              LoRA is active, exactly as in tool-selection eval.

The SAME questions are scored under both conditions. Retention is the adapted
accuracy relative to base; a small drop means the generated adapter preserves
general capability.

Each question is scored by candidate-constrained greedy decoding of a single
answer letter (A/B/C/D), reusing the proven path from eval_adapter_batched.py.

PERLMUTTER: compute nodes have no internet. Prefetch the datasets on a LOGIN node
first (see --download), then run the GPU job with HF_DATASETS_OFFLINE=1.

Prefetch (login node):
    python -m tool_selection.eval_retention --download

Evaluate (GPU node):
    python -m tool_selection.eval_retention \
        --checkpoint trained_d2l/gemma_demo/checkpoint-80000/pytorch_model.bin \
        --data-dir $PSCRATCH/tool-lora-data/eval \
        --catalog-file hard_named_24_tools.jsonl --n 100
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from tool_selection.adapter_prompts import ADAPTER_PROMPT_VERSION, render_adapter_context
from tool_selection.jamal_data import EVAL_FILES, load_eval_file

LETTERS = ["A", "B", "C", "D"]

# HF dataset coordinates. validation split for HellaSwag (test labels are hidden).
DATASETS = {
    "mmlu": ("cais/mmlu", "all", "test"),
    "arc_challenge": ("allenai/ai2_arc", "ARC-Challenge", "test"),
    "hellaswag": ("Rowan/hellaswag", None, "validation"),
}


# --------------------------------------------------------------------------- #
# Dataset loading -> a common MCQ shape: {"question", "options", "answer_idx"}
# --------------------------------------------------------------------------- #
def _normalize(name: str, row: dict[str, Any]) -> dict[str, Any] | None:
    if name == "mmlu":
        opts = row["choices"]
        if len(opts) != 4:
            return None
        return {"question": row["question"], "options": opts, "answer_idx": int(row["answer"])}
    if name == "arc_challenge":
        texts = row["choices"]["text"]
        labels = row["choices"]["label"]
        if len(texts) != 4:
            return None  # a few ARC items have 3 or 5 choices; skip for a clean A-D test
        key = row["answerKey"]
        if key not in labels:
            return None
        return {"question": row["question"], "options": texts, "answer_idx": labels.index(key)}
    if name == "hellaswag":
        opts = row["endings"]
        if len(opts) != 4 or row["label"] == "":
            return None
        ctx = f"{row['activity_label']}: {row['ctx']}".strip()
        return {"question": ctx, "options": opts, "answer_idx": int(row["label"])}
    raise ValueError(name)


def load_mcq(name: str, n: int, seed: int) -> list[dict[str, Any]]:
    from datasets import load_dataset

    repo, config, split = DATASETS[name]
    ds = load_dataset(repo, config, split=split)
    rows = [_normalize(name, r) for r in ds]
    rows = [r for r in rows if r is not None]
    rng = random.Random(seed)
    rng.shuffle(rows)
    return rows[:n]


def download_all(names: list[str]) -> None:
    """Prefetch the selected datasets into the HF cache (run on a login node)."""
    from datasets import load_dataset

    for name in names:
        repo, config, split = DATASETS[name]
        print(f"downloading {name}: {repo} {config or ''} [{split}]", flush=True)
        load_dataset(repo, config, split=split)
    print("done; cached in", os.environ.get("HF_HOME", "~/.cache/huggingface"))


def render_mcq_prompt(item: dict[str, Any]) -> str:
    lines = [
        "Answer the following multiple-choice question. "
        "Respond with only the single letter of the correct option.",
        "",
        item["question"],
        "",
    ]
    for letter, opt in zip(LETTERS, item["options"]):
        lines.append(f"{letter}. {opt}")
    lines.append("")
    lines.append("Answer:")
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Model runner (mirrors AdapterRunner in eval_adapter_batched.py)
# --------------------------------------------------------------------------- #
class RetentionRunner:
    def __init__(self, checkpoint: Path, seed: int, use_flash_attn: bool):
        import torch
        from transformers import LogitsProcessor

        from ctx_to_lora.model_loading import get_tokenizer
        from ctx_to_lora.modeling.hypernet import ModulatedPretrainedModel

        if not torch.cuda.is_available():
            raise RuntimeError("retention evaluation must run on a GPU node")
        if not checkpoint.is_file():
            raise FileNotFoundError(f"missing checkpoint: {checkpoint}")
        self.torch = torch
        self.seed = seed
        state_dict = torch.load(checkpoint, weights_only=False, map_location="cpu")
        self.model = ModulatedPretrainedModel.from_state_dict(
            state_dict, train=False, use_sequence_packing=False, use_flash_attn=use_flash_attn
        )
        self.model.eval()
        self.model.reset()
        self.base_model_name = self.model.base_model.name_or_path
        self.tokenizer = get_tokenizer(self.base_model_name)
        self.stop_id = self.tokenizer.convert_tokens_to_ids("<end_of_turn>")
        self.eos_ids = [self.tokenizer.eos_token_id, self.stop_id]
        # first-token id of each answer letter
        self.letter_ids = [self.tokenizer.encode(ll, add_special_tokens=False)[0] for ll in LETTERS]

        runner = self

        class LetterConstraint(LogitsProcessor):
            def __call__(self, input_ids, scores):
                mask = runner.torch.full_like(scores, float("-inf"))
                mask[:, runner.letter_ids] = 0
                return scores + mask

        self.constraint = LetterConstraint()

    def internalize(self, catalog_tools) -> float:
        self.model.reset()
        self.torch.cuda.synchronize()
        t0 = time.perf_counter()
        self.model.internalize(render_adapter_context(catalog_tools))
        self.torch.cuda.synchronize()
        return time.perf_counter() - t0

    def reset(self) -> None:
        self.model.reset()

    def answer(self, item: dict[str, Any]) -> dict[str, Any]:
        """One constrained greedy letter. Adapter state is whatever was last set."""
        from transformers import LogitsProcessorList

        torch = self.torch
        chat = [
            {"role": "system", "content": ""},
            {"role": "user", "content": render_mcq_prompt(item)},
        ]
        input_ids = self.tokenizer.apply_chat_template(
            chat, add_generation_prompt=True, add_special_tokens=False, return_tensors="pt"
        ).to(self.model.device)
        prompt_tokens = int(input_ids.shape[-1])

        with torch.inference_mode():
            outputs = self.model.generate(
                input_ids=input_ids,
                attention_mask=torch.ones_like(input_ids),
                max_new_tokens=1,
                do_sample=False,
                logits_processor=LogitsProcessorList([self.constraint]),
                eos_token_id=self.eos_ids,
                pad_token_id=self.tokenizer.pad_token_id,
            )
        gen_id = int(outputs[0, prompt_tokens])
        predicted_idx = self.letter_ids.index(gen_id) if gen_id in self.letter_ids else -1
        return {
            "question": item["question"][:200],
            "answer_idx": item["answer_idx"],
            "predicted_idx": predicted_idx,
            "correct": predicted_idx == item["answer_idx"],
        }


def run_condition(runner: RetentionRunner, items_by_ds: dict[str, list]) -> dict[str, Any]:
    out = {}
    for ds_name, items in items_by_ds.items():
        rows = [runner.answer(it) for it in items]
        correct = sum(r["correct"] for r in rows)
        out[ds_name] = {"n": len(rows), "correct": correct, "accuracy": correct / len(rows), "rows": rows}
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--download", action="store_true",
                        help="prefetch datasets into the HF cache (run on a login node) and exit")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--data-dir", type=Path, help="dir with the tool-selection eval JSONL files")
    parser.add_argument("--catalog-file", default="hard_named_24_tools.jsonl", choices=EVAL_FILES,
                        help="which eval file's first catalog to internalize for the ADAPTED condition")
    parser.add_argument("--n", type=int, default=100, help="questions per dataset")
    parser.add_argument("--datasets", nargs="+", default=list(DATASETS), choices=list(DATASETS))
    parser.add_argument("--seed", type=int, default=5470)
    parser.add_argument("--no-flash-attn", action="store_true")
    parser.add_argument("--output-root", type=Path, default=Path("tool_selection/results/retention"))
    args = parser.parse_args()

    if args.download:
        download_all(args.datasets)
        return

    if args.checkpoint is None or args.data_dir is None:
        parser.error("--checkpoint and --data-dir are required for evaluation")

    # Sample the MCQ sets once; identical questions used for base and adapted.
    items_by_ds = {name: load_mcq(name, args.n, args.seed) for name in args.datasets}
    for name, items in items_by_ds.items():
        print(f"{name}: {len(items)} questions", flush=True)

    # Catalog to internalize for the ADAPTED condition.
    catalog_tools = load_eval_file(args.data_dir, args.catalog_file)[0].tools

    runner = RetentionRunner(args.checkpoint, args.seed, not args.no_flash_attn)
    torch = runner.torch
    import transformers

    # BASE condition (adapter disabled).
    runner.reset()
    print("\n=== BASE (adapter disabled) ===", flush=True)
    base = run_condition(runner, items_by_ds)
    for n, s in base.items():
        print(f"  {n:<16} {s['correct']}/{s['n']} = {s['accuracy']:.3f}", flush=True)

    # ADAPTED condition (hypernetwork LoRA active).
    intern_s = runner.internalize(catalog_tools)
    print(f"\n=== ADAPTED (internalized {args.catalog_file}, {intern_s:.3f}s) ===", flush=True)
    adapted = run_condition(runner, items_by_ds)
    for n, s in adapted.items():
        print(f"  {n:<16} {s['correct']}/{s['n']} = {s['accuracy']:.3f}", flush=True)

    # Report.
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = args.output_root / timestamp
    run_dir.mkdir(parents=True, exist_ok=True)

    per_dataset = {}
    for name in args.datasets:
        b, a = base[name]["accuracy"], adapted[name]["accuracy"]
        per_dataset[name] = {
            "n": base[name]["n"],
            "base_accuracy": b,
            "adapted_accuracy": a,
            "retention_delta": a - b,
            "retention_ratio": (a / b) if b > 0 else None,
        }
    base_overall = sum(base[n]["correct"] for n in args.datasets) / sum(base[n]["n"] for n in args.datasets)
    adapted_overall = sum(adapted[n]["correct"] for n in args.datasets) / sum(base[n]["n"] for n in args.datasets)

    summary = {
        "checkpoint": str(args.checkpoint),
        "base_model": runner.base_model_name,
        "prompt_version": ADAPTER_PROMPT_VERSION,
        "internalized_catalog": args.catalog_file,
        "internalize_seconds": intern_s,
        "n_per_dataset": args.n,
        "seed": args.seed,
        "per_dataset": per_dataset,
        "overall": {
            "base_accuracy": base_overall,
            "adapted_accuracy": adapted_overall,
            "retention_delta": adapted_overall - base_overall,
        },
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "platform": platform.platform(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "command": " ".join(sys.argv),
        "finished_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    # Per-question CSV (both conditions).
    with (run_dir / "per_question.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "condition", "question", "answer_idx", "predicted_idx", "correct"])
        for cond_name, cond in (("base", base), ("adapted", adapted)):
            for ds_name in args.datasets:
                for r in cond[ds_name]["rows"]:
                    w.writerow([ds_name, cond_name, r["question"], r["answer_idx"],
                                r["predicted_idx"], r["correct"]])

    print(f"\n{'dataset':<16}{'base':>8}{'adapted':>10}{'delta':>8}")
    for name, s in per_dataset.items():
        print(f"{name:<16}{s['base_accuracy']:>8.3f}{s['adapted_accuracy']:>10.3f}{s['retention_delta']:>+8.3f}")
    print(f"{'OVERALL':<16}{base_overall:>8.3f}{adapted_overall:>10.3f}{adapted_overall - base_overall:>+8.3f}")
    print(f"\nResults: {run_dir}")


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
