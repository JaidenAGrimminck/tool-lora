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
import glob as globmod
import json
import os
import platform
import random
import re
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
        user_prompt = render_mcq_prompt(item)
        chat = [
            {"role": "system", "content": ""},
            {"role": "user", "content": user_prompt},
        ]
        input_ids = self.tokenizer.apply_chat_template(
            chat, add_generation_prompt=True, add_special_tokens=False, return_tensors="pt"
        ).to(self.model.device)
        prompt_tokens = int(input_ids.shape[-1])
        # Exact text the model saw, including chat-template and special tokens.
        full_prompt = self.tokenizer.decode(input_ids[0], skip_special_tokens=False)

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
        answer_idx = item["answer_idx"]
        return {
            "question": item["question"],
            "options": item["options"],
            "answer_idx": answer_idx,
            "answer_letter": LETTERS[answer_idx],
            "predicted_idx": predicted_idx,
            "predicted_letter": LETTERS[predicted_idx] if predicted_idx >= 0 else None,
            "correct": predicted_idx == answer_idx,
            "user_prompt": user_prompt,
            "full_prompt": full_prompt,
            "prompt_tokens": prompt_tokens,
        }


def run_condition(runner: RetentionRunner, items_by_ds: dict[str, list],
                  label: str = "", progress_every: int = 25) -> dict[str, Any]:
    out = {}
    total = sum(len(v) for v in items_by_ds.values())
    done = 0
    started = time.perf_counter()
    for ds_name, items in items_by_ds.items():
        rows = []
        for it in items:
            rows.append(runner.answer(it))
            done += 1
            if done % progress_every == 0 or done == total:
                elapsed = time.perf_counter() - started
                rate = done / elapsed if elapsed else 0.0
                eta = (total - done) / rate if rate else 0.0
                h, rem = divmod(int(eta), 3600)
                m, s = divmod(rem, 60)
                print(f"  [{label} {done}/{total}] {ds_name} | {rate:.2f} q/s "
                      f"| ETA {h:d}:{m:02d}:{s:02d}", flush=True)
        correct = sum(r["correct"] for r in rows)
        out[ds_name] = {"n": len(rows), "correct": correct, "accuracy": correct / len(rows), "rows": rows}
    return out


def checkpoint_step(path: Path) -> int:
    """Extract the training step from a .../checkpoint-<N>/... path (-1 if absent)."""
    m = re.search(r"checkpoint-(\d+)", str(path))
    return int(m.group(1)) if m else -1


def resolve_checkpoints(args) -> list[Path]:
    """Checkpoint list from --checkpoint-glob (sorted by step) or a single --checkpoint."""
    if args.checkpoint_glob:
        paths = [Path(p) for p in globmod.glob(args.checkpoint_glob)]
        return sorted(paths, key=checkpoint_step)
    if args.checkpoint:
        return [args.checkpoint]
    return []


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--download", action="store_true",
                        help="prefetch datasets into the HF cache (run on a login node) and exit")
    parser.add_argument("--checkpoint", type=Path,
                        help="single checkpoint .bin to evaluate")
    parser.add_argument("--checkpoint-glob", type=str,
                        help="glob matching many checkpoints to sweep, e.g. "
                             "'train_outputs/runs/<run>/checkpoint-*/pytorch_model.bin'")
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

    checkpoints = resolve_checkpoints(args)
    if not checkpoints or args.data_dir is None:
        parser.error("provide --data-dir and one of --checkpoint / --checkpoint-glob")
    print(f"{len(checkpoints)} checkpoint(s) to evaluate:", flush=True)
    for ckpt in checkpoints:
        print(f"  step {checkpoint_step(ckpt):>8}  {ckpt}", flush=True)

    # Sample the MCQ sets once; identical questions used for base and every checkpoint.
    items_by_ds = {name: load_mcq(name, args.n, args.seed) for name in args.datasets}
    for name, items in items_by_ds.items():
        print(f"{name}: {len(items)} questions", flush=True)

    # Catalog to internalize for the ADAPTED condition.
    catalog_tools = load_eval_file(args.data_dir, args.catalog_file)[0].tools

    def overall(cond):
        return sum(cond[n]["correct"] for n in args.datasets) / sum(cond[n]["n"] for n in args.datasets)

    runner = None
    base = None
    base_overall = None
    per_checkpoint = []
    import transformers

    for i, ckpt in enumerate(checkpoints):
        step = checkpoint_step(ckpt)
        # Fresh model per checkpoint (each has different hypernet weights).
        if runner is not None:
            del runner.model
            runner.torch.cuda.empty_cache()
        runner = RetentionRunner(ckpt, args.seed, not args.no_flash_attn)
        torch = runner.torch

        # BASE is the frozen Gemma - identical across checkpoints, so measure it once.
        if base is None:
            runner.reset()
            print("\n=== BASE (adapter disabled, measured once) ===", flush=True)
            base = run_condition(runner, items_by_ds)
            base_overall = overall(base)
            for n, s in base.items():
                print(f"  {n:<16} {s['correct']}/{s['n']} = {s['accuracy']:.3f}", flush=True)

        intern_s = runner.internalize(catalog_tools)
        print(f"\n=== ADAPTED step {step} (internalized {args.catalog_file}, {intern_s:.3f}s) ===", flush=True)
        adapted = run_condition(runner, items_by_ds)
        for n, s in adapted.items():
            delta = s["accuracy"] - base[n]["accuracy"]
            print(f"  {n:<16} {s['correct']}/{s['n']} = {s['accuracy']:.3f}  (delta {delta:+.3f})", flush=True)

        per_dataset = {
            name: {
                "n": base[name]["n"],
                "base_accuracy": base[name]["accuracy"],
                "adapted_accuracy": adapted[name]["accuracy"],
                "retention_delta": adapted[name]["accuracy"] - base[name]["accuracy"],
            }
            for name in args.datasets
        }
        per_checkpoint.append({
            "checkpoint": str(ckpt),
            "step": step,
            "internalize_seconds": intern_s,
            "per_dataset": per_dataset,
            "adapted_overall": overall(adapted),
            "retention_delta_overall": overall(adapted) - base_overall,
            "_adapted_rows": adapted,  # kept for the per-question JSONL; stripped from JSON
        })

    # Report.
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = args.output_root / f"{timestamp}_sweep"
    run_dir.mkdir(parents=True, exist_ok=True)

    summary = {
        "base_model": runner.base_model_name,
        "prompt_version": ADAPTER_PROMPT_VERSION,
        "internalized_catalog": args.catalog_file,
        "n_per_dataset": args.n,
        "seed": args.seed,
        "datasets": args.datasets,
        "base": {
            "per_dataset": {n: base[n]["accuracy"] for n in args.datasets},
            "overall": base_overall,
        },
        "checkpoints": [
            {k: v for k, v in c.items() if k != "_adapted_rows"} for c in per_checkpoint
        ],
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "platform": platform.platform(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "command": " ".join(sys.argv),
        "finished_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    # Sweep CSV: one row per checkpoint x dataset, plus base as step=-1.
    with (run_dir / "sweep.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["step", "checkpoint", "dataset", "base_accuracy",
                    "adapted_accuracy", "retention_delta"])
        for name in args.datasets:
            w.writerow([-1, "BASE", name, base[name]["accuracy"], base[name]["accuracy"], 0.0])
        for c in per_checkpoint:
            for name in args.datasets:
                d = c["per_dataset"][name]
                w.writerow([c["step"], c["checkpoint"], name,
                            d["base_accuracy"], d["adapted_accuracy"], d["retention_delta"]])

    # Per-question records: one JSON object per question, for the BASE condition
    # and every checkpoint's ADAPTED condition. Each record carries the full
    # prompt fed to the model (chat-templated + special tokens), the rendered
    # user prompt, the model's prediction, and the ground-truth answer.
    with (run_dir / "per_question.jsonl").open("w") as f:
        def _emit(condition: str, step: int, checkpoint: str, cond_result: dict) -> None:
            for ds_name in args.datasets:
                for q_index, r in enumerate(cond_result[ds_name]["rows"]):
                    rec = {
                        "condition": condition,
                        "step": step,
                        "checkpoint": checkpoint,
                        "dataset": ds_name,
                        "q_index": q_index,
                        **r,
                    }
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")

        _emit("base", -1, "BASE", base)
        for c in per_checkpoint:
            _emit("adapted", c["step"], c["checkpoint"], c["_adapted_rows"])

    # Final table.
    print(f"\n{'step':>8}{'overall_adapted':>18}{'delta_vs_base':>16}")
    print(f"{'BASE':>8}{base_overall:>18.3f}{0.0:>16.3f}")
    for c in per_checkpoint:
        print(f"{c['step']:>8}{c['adapted_overall']:>18.3f}{c['retention_delta_overall']:>+16.3f}")
    print(f"\nBase overall: {base_overall:.3f}  (reference)")
    print(f"Results: {run_dir}")
    print(f"Per-question records: {run_dir / 'per_question.jsonl'}")


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
