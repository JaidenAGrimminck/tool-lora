"""Partial-context tool selection: plain Gemma or D2L, with a smaller explicit catalog.

D2L always internalizes the complete original catalog (``render_adapter_context``).
The explicit user turn is the only thing that changes across context modes. Plain
mode loads Gemma with no hypernetwork and no generated adapter.

The decoding setup matches ``tool_selection.eval_adapter``: empty system turn, repo
chat template, greedy candidate-constrained decoding, seed 5470. Run from the
repository root so ``get_tokenizer`` finds ``chat_templates/``.

    python -m tool_selection.eval_partial_context \
        --checkpoint trained_d2l/gemma_demo/checkpoint-80000/pytorch_model.bin \
        --experiment-id partial_context_smoke \
        --model-mode d2l --context-mode query_only \
        --data-dir "$PSCRATCH/tool-lora-data/eval" --limit 2
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from tool_selection.adapter_prompts import render_adapter_context
from tool_selection.eval_adapter import internalize_for_inference
from tool_selection.jamal_data import EVAL_FILES, EvalRecord, load_checksums, load_eval_file, sha256_file
from tool_selection.partial_context_prompts import (
    CONTEXT_MODES,
    GROUP1_NOTE,
    MEMORY_NOTE,
    MODEL_MODES,
    PROMPT_VERSION,
    apply_eval_chat_template,
    count_text_tokens,
    explicit_catalog_block,
    prompt_reduction,
    render_user_content,
    resolve_budget,
    run_dir_name,
)
from tool_selection.setup1_prompt_catalog import (
    _git,
    _stats,
    allowed_next_tokens,
    kv_cache_bytes,
    parse_free_form,
    render_prompt,
)

RESULT_FIELDS = (
    "id",
    "file",
    "index",
    "query",
    "num_tools",
    "correct_tool",
    "predicted_tool",
    "raw_output",
    "valid",
    "correct",
    "model_mode",
    "context_mode",
    "description_token_budget",
    "prompt_tokens",
    "explicit_catalog_tokens",
    "full_catalog_block_tokens",
    "full_catalog_prompt_tokens",
    "prompt_tokens_saved",
    "prompt_reduction_fraction",
    "internalize_seconds",
    "internalized",
    "ttft_seconds",
    "tpot_seconds",
    "total_seconds",
    "output_tokens",
    "workflow_peak_gpu_memory_bytes",
    "generation_peak_gpu_memory_bytes",
    "hypernetwork_resident",
    "kv_cache_bytes_theoretical",
    "context_characters",
)


def seed_example(torch_module: Any, seed: int) -> None:
    """Match AdapterRunner: reseed torch, and do not enable deterministic algorithms."""
    torch_module.manual_seed(seed)
    torch_module.cuda.manual_seed_all(seed)


def constrained_generate_kwargs(
    tokenizer: Any,
    candidate_ids: list[list[int]],
    eos_ids: list[int],
    logits_processor: Any,
) -> dict[str, Any]:
    return {
        "max_new_tokens": max(len(ids) for ids in candidate_ids) + 1,
        "do_sample": False,
        "logits_processor": logits_processor,
        "eos_token_id": eos_ids,
        "pad_token_id": tokenizer.pad_token_id,
    }


def select_records(
    datasets: dict[str, list[EvalRecord]], limit: int | None
) -> dict[str, list[EvalRecord]]:
    """``limit`` is the first N records of each file, after the file is loaded."""
    if limit is None:
        return datasets
    return {name: records[:limit] for name, records in datasets.items()}


def internalize_catalog(model: Any, record: EvalRecord, model_mode: str) -> str | None:
    """Internalize the original catalog in D2L mode. Plain mode does not."""
    if model_mode == "plain":
        if getattr(model, "generated_loras", None):
            raise RuntimeError("plain mode started with a generated adapter")
        return None
    if model_mode != "d2l":
        raise ValueError(f"unknown model mode: {model_mode}")
    context = render_adapter_context(record.tools)
    model.reset()
    internalize_for_inference(model, context)
    if not getattr(model, "generated_loras", None):
        raise RuntimeError("D2L internalization did not produce an adapter")
    return context


def clear_generated_adapter(model: Any, model_mode: str) -> None:
    if model_mode != "d2l":
        return
    model.reset()
    if getattr(model, "generated_loras", None) is not None:
        raise RuntimeError("D2L adapter was still attached after reset")


def load_plain_gemma(base_model_name: str, use_flash_attn: bool, loader: Any = None):
    """Base Gemma only. ``peft_config=None`` so no LoRA wrapper is constructed."""
    if loader is None:
        from ctx_to_lora.model_loading import get_model

        loader = get_model
    model = loader(
        base_model_name,
        train=False,
        requires_grad=False,
        use_flash_attn=use_flash_attn,
        peft_config=None,
    )
    model.eval()
    return model


def load_d2l_gemma(state_dict: dict, use_flash_attn: bool, from_state_dict: Any = None):
    if from_state_dict is None:
        from ctx_to_lora.modeling.hypernet import ModulatedPretrainedModel

        from_state_dict = ModulatedPretrainedModel.from_state_dict
    model = from_state_dict(
        state_dict,
        train=False,
        use_sequence_packing=False,
        use_flash_attn=use_flash_attn,
    )
    model.eval()
    model.reset()
    return model


def build_model(
    model_mode: str,
    state_dict: dict,
    use_flash_attn: bool,
    plain_loader: Any = None,
    d2l_loader: Any = None,
):
    plain_loader = plain_loader or load_plain_gemma
    d2l_loader = d2l_loader or load_d2l_gemma
    if model_mode == "plain":
        name = state_dict["base_model_name_or_path"]
        return plain_loader(name, use_flash_attn), name
    if model_mode == "d2l":
        model = d2l_loader(state_dict, use_flash_attn)
        return model, model.base_model.name_or_path
    raise ValueError(f"unknown model mode: {model_mode}")


def build_result_row(
    record: EvalRecord,
    raw_output: str,
    *,
    model_mode: str,
    context_mode: str,
    description_token_budget: int | None,
    prompt_tokens: int,
    explicit_catalog_tokens: int,
    full_catalog_block_tokens: int,
    full_catalog_prompt_tokens: int,
    internalize_seconds: float,
    internalized: bool,
    ttft_seconds: float | None,
    tpot_seconds: float | None,
    total_seconds: float,
    output_tokens: int,
    workflow_peak_gpu_memory_bytes: int,
    generation_peak_gpu_memory_bytes: int,
    hypernetwork_resident: bool,
    kv_cache_bytes_theoretical: int,
) -> dict[str, Any]:
    names = record.tool_names
    predicted = parse_free_form(raw_output, names)
    saved, fraction = prompt_reduction(prompt_tokens, full_catalog_prompt_tokens)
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
        "model_mode": model_mode,
        "context_mode": context_mode,
        "description_token_budget": description_token_budget,
        "prompt_tokens": prompt_tokens,
        "explicit_catalog_tokens": explicit_catalog_tokens,
        "full_catalog_block_tokens": full_catalog_block_tokens,
        "full_catalog_prompt_tokens": full_catalog_prompt_tokens,
        "prompt_tokens_saved": saved,
        "prompt_reduction_fraction": fraction,
        "internalize_seconds": internalize_seconds,
        "internalized": internalized,
        "ttft_seconds": ttft_seconds,
        "tpot_seconds": tpot_seconds,
        "total_seconds": total_seconds,
        "output_tokens": output_tokens,
        "workflow_peak_gpu_memory_bytes": workflow_peak_gpu_memory_bytes,
        "generation_peak_gpu_memory_bytes": generation_peak_gpu_memory_bytes,
        "hypernetwork_resident": hypernetwork_resident,
        "kv_cache_bytes_theoretical": kv_cache_bytes_theoretical,
        "context_characters": len(render_adapter_context(record.tools)),
    }


def _present(rows: list[dict[str, Any]], key: str) -> list[Any]:
    return [row[key] for row in rows if row[key] is not None]


def aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    count = len(rows)
    correct = sum(bool(row["correct"]) for row in rows)
    return {
        "examples": count,
        "correct": correct,
        "accuracy": correct / count if count else None,
        "valid_selection_rate": sum(bool(row["valid"]) for row in rows) / count if count else None,
        "prompt_tokens": _stats([row["prompt_tokens"] for row in rows]),
        "explicit_catalog_tokens": _stats([row["explicit_catalog_tokens"] for row in rows]),
        "full_catalog_block_tokens": _stats([row["full_catalog_block_tokens"] for row in rows]),
        "full_catalog_prompt_tokens": _stats([row["full_catalog_prompt_tokens"] for row in rows]),
        "prompt_tokens_saved": _stats([row["prompt_tokens_saved"] for row in rows]),
        "prompt_reduction_fraction": _stats(_present(rows, "prompt_reduction_fraction")),
        "internalize_seconds": _stats([row["internalize_seconds"] for row in rows]),
        "ttft_seconds": _stats(_present(rows, "ttft_seconds")),
        "tpot_seconds": _stats(_present(rows, "tpot_seconds")),
        "total_seconds": _stats([row["total_seconds"] for row in rows]),
        "workflow_peak_gpu_memory_bytes_max": max(
            (row["workflow_peak_gpu_memory_bytes"] for row in rows), default=None
        ),
        "generation_peak_gpu_memory_bytes_max": max(
            (row["generation_peak_gpu_memory_bytes"] for row in rows), default=None
        ),
        "kv_cache_bytes_theoretical": _stats([row["kv_cache_bytes_theoretical"] for row in rows]),
    }


def condition_of(file_name: str) -> str:
    name = Path(file_name).name
    if name.startswith("random_anonymous"):
        return "random_anonymous"
    if name.startswith("hard_named"):
        return "hard_named"
    raise ValueError(f"no condition for {file_name}")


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
            raise RuntimeError(
                f"{name}: wrote {actual} of {expected} records; refusing summary"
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
        "memory_note": MEMORY_NOTE,
        "group1_comparison_note": GROUP1_NOTE,
        "examples_expected": len(all_rows),
        "examples_completed": len(all_rows),
        "overall": aggregate(all_rows),
        "per_file": {name: aggregate(rows) for name, rows in rows_by_file.items()},
        "by_condition": {key: aggregate(rows) for key, rows in by_condition.items()},
        "by_catalog_size": {key: aggregate(rows) for key, rows in by_size.items()},
        "finished_at_utc": datetime.now(timezone.utc).isoformat(),
    }


def build_manifest(
    *,
    experiment_id: str,
    checkpoint: str,
    base_model: str,
    model_mode: str,
    context_mode: str,
    description_token_budget: int | None,
    seed: int,
    use_flash_attn: bool,
    args: dict[str, Any],
    command: str,
    data_sha256: dict[str, str],
    python_version: str,
    torch_version: str,
    transformers_version: str,
    gpu: str | None,
    gpu_total_memory_bytes: int | None,
    example_prompt: str,
    example_internalized_catalog: str | None,
    started_at_utc: str,
) -> dict[str, Any]:
    root = Path(__file__).resolve().parents[1]
    resident = model_mode == "d2l"
    return {
        "experiment_id": experiment_id,
        "checkpoint": checkpoint,
        "base_model": base_model,
        "model_mode": model_mode,
        "context_mode": context_mode,
        "description_token_budget": description_token_budget,
        "hypernetwork_loaded": resident,
        "adapter_generated": resident,
        "hypernetwork_resident": resident,
        "prompt_version": PROMPT_VERSION,
        "selection_mode": "candidate_constrained",
        "seed": seed,
        "chat_template": {
            "messages": [{"role": "system", "content": ""}, {"role": "user"}],
            "add_generation_prompt": True,
            "add_special_tokens": False,
            "source": f"chat_templates/{base_model}.jinja via get_tokenizer",
        },
        "attn_implementation": "flash_attention_2" if use_flash_attn else "eager",
        "group1_comparison_note": GROUP1_NOTE,
        "memory_note": MEMORY_NOTE,
        "args": args,
        "command": command,
        "git_commit": _git(root, "rev-parse", "HEAD"),
        "git_dirty": bool(_git(root, "status", "--porcelain")),
        "data_sha256": data_sha256,
        "python": python_version,
        "torch": torch_version,
        "transformers": transformers_version,
        "gpu": gpu,
        "gpu_total_memory_bytes": gpu_total_memory_bytes,
        "platform": platform.platform(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "slurm_array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID"),
        "example_prompt": example_prompt,
        "example_internalized_catalog": example_internalized_catalog,
        "started_at_utc": started_at_utc,
    }


def _csv_cell(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "1" if value else "0"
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
    manifest: dict[str, Any],
    summary_meta: dict[str, Any],
) -> None:
    """Write outputs only when every selected record is present."""
    validate_complete(rows_by_file, expected_counts)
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


class PartialContextRunner:
    """One loaded model. D2L keeps the hypernetwork resident for the whole run."""

    def __init__(
        self,
        checkpoint: Path,
        model_mode: str,
        context_mode: str,
        budget: int | None,
        seed: int,
        use_flash_attn: bool,
    ):
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("partial-context evaluation must run on a GPU node")
        if not checkpoint.is_file():
            raise FileNotFoundError(f"missing checkpoint: {checkpoint}")
        self.torch = torch
        self.model_mode = model_mode
        self.context_mode = context_mode
        self.budget = budget
        self.seed = seed
        self.use_flash_attn = use_flash_attn
        self.hypernetwork_resident = model_mode == "d2l"
        state_dict = torch.load(checkpoint, weights_only=False, map_location="cpu")
        if model_mode == "plain":
            # Drop the hypernetwork weights before Gemma is loaded. Plain mode
            # never calls from_state_dict.
            plain_name = state_dict["base_model_name_or_path"]
            del state_dict
            self.model, self.base_model_name = build_model(
                "plain", {"base_model_name_or_path": plain_name}, use_flash_attn
            )
        else:
            self.model, self.base_model_name = build_model(
                "d2l", state_dict, use_flash_attn
            )
            del state_dict
        from ctx_to_lora.model_loading import get_tokenizer

        self.tokenizer = get_tokenizer(self.base_model_name)
        self.stop_id = self.tokenizer.convert_tokens_to_ids("<end_of_turn>")
        self.eos_ids = [self.tokenizer.eos_token_id, self.stop_id]
        if model_mode == "d2l":
            self.config = self.model.base_model.config
            self.device = self.model.device
        else:
            self.config = self.model.config
            self.device = self.model.device

        runner = self
        from transformers import LogitsProcessor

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

    def _prompt_token_count(self, user_content: str) -> int:
        input_ids = apply_eval_chat_template(self.tokenizer, user_content)
        return int(input_ids.shape[-1])

    def predict(self, record: EvalRecord) -> dict[str, Any]:
        torch = self.torch
        from transformers import LogitsProcessorList

        seed_example(torch, self.seed)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

        torch.cuda.synchronize()
        started = time.perf_counter()
        internalize_catalog(self.model, record, self.model_mode)
        torch.cuda.synchronize()
        internalize_seconds = 0.0 if self.model_mode == "plain" else time.perf_counter() - started
        internalize_peak = int(torch.cuda.max_memory_allocated())

        user_content = render_user_content(
            record, self.context_mode, self.tokenizer, self.budget
        )
        block = explicit_catalog_block(
            record.tools, self.context_mode, self.tokenizer, self.budget
        )
        full_block = explicit_catalog_block(record.tools, "full_catalog")
        explicit_catalog_tokens = count_text_tokens(self.tokenizer, block)
        full_catalog_block_tokens = count_text_tokens(self.tokenizer, full_block)
        full_catalog_prompt_tokens = self._prompt_token_count(render_prompt(record))
        input_ids = apply_eval_chat_template(self.tokenizer, user_content).to(self.device)
        prompt_tokens = int(input_ids.shape[-1])
        names = record.tool_names
        candidate_ids = [self.tokenizer.encode(name, add_special_tokens=False) for name in names]
        generate_kwargs = constrained_generate_kwargs(
            self.tokenizer, candidate_ids, self.eos_ids, None
        )
        limit = getattr(self.config, "max_position_embeddings", None)
        if limit is not None and prompt_tokens + generate_kwargs["max_new_tokens"] > limit:
            raise RuntimeError(
                f"{record.record_id}: prompt has {prompt_tokens} tokens, exceeding "
                f"max_position_embeddings {limit}; refusing to truncate the catalog"
            )

        torch.cuda.reset_peak_memory_stats()
        processor = self.TimedConstraint(prompt_tokens, candidate_ids)
        generate_kwargs["logits_processor"] = LogitsProcessorList([processor])
        torch.cuda.synchronize()
        started = time.perf_counter()
        with torch.inference_mode():
            outputs = self.model.generate(
                input_ids=input_ids,
                attention_mask=torch.ones_like(input_ids),
                **generate_kwargs,
            )
        torch.cuda.synchronize()
        total_seconds = time.perf_counter() - started
        generation_peak = int(torch.cuda.max_memory_allocated())
        clear_generated_adapter(self.model, self.model_mode)

        generated_ids = outputs[0, prompt_tokens:]
        output_tokens = int(generated_ids.shape[-1])
        raw_output = self.tokenizer.decode(generated_ids, skip_special_tokens=True)
        stamps = processor.timestamps
        ttft = stamps[0] - started if stamps else None
        tpot = (stamps[-1] - stamps[0]) / (len(stamps) - 1) if len(stamps) > 1 else None
        return build_result_row(
            record,
            raw_output,
            model_mode=self.model_mode,
            context_mode=self.context_mode,
            description_token_budget=self.budget,
            prompt_tokens=prompt_tokens,
            explicit_catalog_tokens=explicit_catalog_tokens,
            full_catalog_block_tokens=full_catalog_block_tokens,
            full_catalog_prompt_tokens=full_catalog_prompt_tokens,
            internalize_seconds=internalize_seconds,
            internalized=self.model_mode == "d2l",
            ttft_seconds=ttft,
            tpot_seconds=tpot,
            total_seconds=total_seconds,
            output_tokens=output_tokens,
            workflow_peak_gpu_memory_bytes=max(internalize_peak, generation_peak),
            generation_peak_gpu_memory_bytes=generation_peak,
            hypernetwork_resident=self.hypernetwork_resident,
            kv_cache_bytes_theoretical=kv_cache_bytes(
                self.config, prompt_tokens + output_tokens
            ),
        )


def _json_ready(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    return value


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--experiment-id", required=True)
    parser.add_argument("--model-mode", required=True, choices=MODEL_MODES)
    parser.add_argument("--context-mode", required=True, choices=CONTEXT_MODES)
    parser.add_argument(
        "--description-token-budget",
        type=int,
        default=None,
        help="replaces 16 or 32 for names_desc_16 and names_desc_32",
    )
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--files", nargs="+", default=list(EVAL_FILES), choices=EVAL_FILES)
    parser.add_argument("--limit", type=int, default=None, help="first N records per file")
    parser.add_argument("--seed", type=int, default=5470)
    parser.add_argument("--no-flash-attn", action="store_true")
    parser.add_argument("--output-root", type=Path, default=Path("tool_selection/results"))
    args = parser.parse_args(argv)
    if args.limit is not None and args.limit < 1:
        raise SystemExit("--limit must be a positive integer")
    try:
        budget = resolve_budget(args.context_mode, args.description_token_budget)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc

    datasets = select_records(
        {name: load_eval_file(args.data_dir, name) for name in args.files},
        args.limit,
    )
    if any(len(records) == 0 for records in datasets.values()):
        raise SystemExit("a selected file has no records after --limit")

    started_at = datetime.now(timezone.utc)
    use_flash_attn = not args.no_flash_attn
    checkpoint_sha256 = sha256_file(args.checkpoint)
    runner = PartialContextRunner(
        args.checkpoint,
        args.model_mode,
        args.context_mode,
        budget,
        args.seed,
        use_flash_attn,
    )
    import transformers

    first = next(iter(datasets.values()))[0]
    example_prompt = render_user_content(first, args.context_mode, runner.tokenizer, budget)
    manifest = build_manifest(
        experiment_id=args.experiment_id,
        checkpoint=str(args.checkpoint),
        base_model=runner.base_model_name,
        model_mode=args.model_mode,
        context_mode=args.context_mode,
        description_token_budget=budget,
        seed=args.seed,
        use_flash_attn=use_flash_attn,
        args={key: _json_ready(value) for key, value in vars(args).items()},
        command=" ".join(sys.argv if argv is None else argv),
        data_sha256={name: load_checksums()[name] for name in args.files},
        python_version=sys.version,
        torch_version=runner.torch.__version__,
        transformers_version=transformers.__version__,
        gpu=runner.torch.cuda.get_device_name(0),
        gpu_total_memory_bytes=runner.torch.cuda.get_device_properties(0).total_memory,
        example_prompt=example_prompt,
        example_internalized_catalog=(
            render_adapter_context(first.tools) if args.model_mode == "d2l" else None
        ),
        started_at_utc=started_at.isoformat(),
    )
    manifest["checkpoint_sha256"] = checkpoint_sha256
    manifest["expected_counts"] = {name: len(records) for name, records in datasets.items()}
    manifest["attn_implementation"] = runner.config._attn_implementation
    summary_meta = {
        "experiment_id": args.experiment_id,
        "model_mode": args.model_mode,
        "context_mode": args.context_mode,
        "description_token_budget": budget,
        "checkpoint": str(args.checkpoint),
        "base_model": runner.base_model_name,
        "prompt_version": PROMPT_VERSION,
        "selection_mode": "candidate_constrained",
        "seed": args.seed,
    }
    run_dir = args.output_root / args.experiment_id / run_dir_name(
        args.model_mode,
        args.context_mode,
        budget,
        args.limit,
        started_at.strftime("%Y%m%dT%H%M%SZ"),
    )
    run_dir.mkdir(parents=True, exist_ok=False)
    rows_by_file: dict[str, list[dict[str, Any]]] = {}
    for name, records in datasets.items():
        rows = []
        jsonl_path = run_dir / f"predictions_{Path(name).stem}.jsonl"
        with jsonl_path.open("w", encoding="utf-8") as out:
            for index, record in enumerate(records):
                row = runner.predict(record)
                rows.append(row)
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
                out.flush()
                print(
                    f"[{name} {index + 1}/{len(records)}] expected={row['correct_tool']} "
                    f"predicted={row['predicted_tool']} correct={row['correct']}",
                    flush=True,
                )
        rows_by_file[name] = rows
    write_results(
        run_dir,
        rows_by_file,
        {name: len(records) for name, records in datasets.items()},
        manifest,
        summary_meta,
    )
    print(f"\nResults: {run_dir}")
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    print(f"{'file':<36}{'acc':>8}{'tokens':>8}{'intern_p50':>12}{'ttft_p50':>10}{'peakGiB':>9}")
    for name, stats in summary["per_file"].items():
        print(
            f"{name:<36}{stats['accuracy']:>8.3f}{stats['prompt_tokens']['mean']:>8.0f}"
            f"{stats['internalize_seconds']['p50']:>12.3f}"
            f"{stats['ttft_seconds']['p50'] or 0:>10.3f}"
            f"{stats['workflow_peak_gpu_memory_bytes_max'] / 2**30:>9.2f}"
        )


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
