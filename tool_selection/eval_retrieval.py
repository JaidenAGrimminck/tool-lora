"""Retrieval baselines for official tool selection.

BM25 and bge-small rank each example's own catalog. Direct selection takes rank 1
and does not load Gemma. ``--selector gemma`` reranks the retrieved subset with
setup 1's prompt, Hub chat template, eager attention, and candidate-constrained
greedy decoding. ``--selector d2l`` internalizes the full catalog and still
decodes only the retrieved names.

    python -m tool_selection.eval_retrieval \
        --retriever bm25 --selector direct --k 1 \
        --data-dir "$PSCRATCH/tool-lora-data/eval" \
        --experiment-id retrieval_bm25_direct_smoke --limit 2
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import resource
import sys
import time
import traceback
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from tool_selection.adapter_prompts import render_adapter_context
from tool_selection.jamal_data import EVAL_FILES, EvalRecord, load_checksums, load_eval_file, tool_name
from tool_selection.eval_adapter import internalize_for_inference
from tool_selection.retrievers import (
    CACHE_STATUSES,
    BM25_B,
    BM25_K1,
    DOCUMENT_VERSION,
    EMBEDDING_MODEL,
    EMBEDDING_OVERFLOW,
    POOLING,
    QUERY_PREFIX,
    RECALL_KS,
    TOKEN_PATTERN,
    BGEEmbedder,
    CatalogRetriever,
    rank_indices,
    recall_at_ks,
    tool_document,
    top_indices,
)
from tool_selection.setup1_prompt_catalog import (
    _git,
    _stats,
    allowed_next_tokens,
    kv_cache_bytes,
    parse_free_form,
    render_prompt,
)

COMPARISON_NOTE = (
    "selector=gemma matches setup 1: one user turn, the Hub chat template, eager "
    "attention, and candidate-constrained greedy decoding over the retrieved names. "
    "selector=d2l uses the adapter chat wrap and internalizes the full catalog, but "
    "the prompt and the decoder only see the retrieved subset. That run is not the "
    "89.0625% full-catalog Gemma result. Direct runs load no Gemma model; their "
    "latency is CPU latency and their GPU fields are null."
)
MEMORY_NOTE = (
    "peak_rss_bytes is the process high-water mark. peak_gpu_memory_bytes is null "
    "when no GPU model ran. For Gemma it is the generation window, including resident "
    "weights. For D2L it includes the resident hypernetwork, internalization, and "
    "generation. End-to-end wall time includes catalog cache access or construction, "
    "ranking and any reranking; cache costs are measured in the current run."
)

RESULT_FIELDS = (
    "id",
    "file",
    "index",
    "query",
    "num_tools",
    "correct_tool",
    "retriever",
    "selector",
    "k",
    "catalog_sha256",
    "catalog_cache_hit",
    "catalog_cache_status",
    "cache_read_seconds",
    "catalog_cache_bytes",
    "index_seconds",
    "query_retrieval_seconds",
    "internalize_seconds",
    "gemma_seconds",
    "ttft_seconds",
    "tpot_seconds",
    "end_to_end_seconds",
    "end_to_end_warm_seconds",
    "end_to_end_cold_seconds",
    "retrieved_k",
    "retrieved_names_rank_order",
    "retrieved_names",
    "recall_at_1",
    "recall_at_2",
    "recall_at_4",
    "recall_at_8",
    "retrieval_hit",
    "direct_top1",
    "predicted_tool",
    "raw_output",
    "valid",
    "correct",
    "prompt_tokens",
    "output_tokens",
    "peak_gpu_memory_bytes",
    "kv_cache_bytes_theoretical",
    "peak_rss_bytes",
    "retrieval_device",
)


def package_version(name: str) -> str | None:
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def cpu_model() -> str:
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        for line in cpuinfo.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or platform.machine()


def peak_rss_bytes() -> int:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return int(rss)
    return int(rss) * 1024


def render_subset_prompt(tools: tuple[dict[str, Any], ...] | list[dict[str, Any]], query: str) -> str:
    """Setup 1's prompt for this subset. The view has no gold label."""
    return render_prompt(SimpleNamespace(tools=tuple(tools), query=query))


def gemma_messages(prompt: str) -> list[dict[str, str]]:
    return [{"role": "user", "content": prompt}]


def d2l_messages(prompt: str) -> list[dict[str, str]]:
    return [{"role": "system", "content": ""}, {"role": "user", "content": prompt}]


def retrieval_inputs(record: Any, prompt_indices: list[int], selector: str) -> dict[str, Any]:
    """Prompt tools follow catalog order. D2L context stays the full catalog."""
    if selector not in {"gemma", "d2l"}:
        raise ValueError(f"selector {selector} does not build a prompt")
    ordered = sorted(prompt_indices)
    subset = tuple(record.tools[index] for index in ordered)
    prompt = render_subset_prompt(subset, record.query)
    names = [tool_name(tool) for tool in subset]
    if selector == "d2l":
        messages = d2l_messages(prompt)
        context = render_adapter_context(record.tools)
    else:
        messages = gemma_messages(prompt)
        context = None
    return {
        "subset_tools": subset,
        "prompt": prompt,
        "context": context,
        "messages": messages,
        "candidate_names": names,
    }


def finalize_prediction(predicted: str | None, gold: str, retrieved_names: list[str]) -> bool:
    if predicted is not None and predicted == gold and gold not in retrieved_names:
        raise RuntimeError(f"predicted the gold tool {gold!r} which was not retrieved")
    return predicted == gold


def select_records(
    datasets: dict[str, list[EvalRecord]], limit: int | None
) -> dict[str, list[EvalRecord]]:
    """``limit`` is the first N records of each file, after the file is loaded."""
    if limit is None:
        return datasets
    if limit < 1:
        raise ValueError("limit must be a positive integer")
    return {name: records[:limit] for name, records in datasets.items()}


def evaluate_record(
    record: EvalRecord,
    retriever: CatalogRetriever,
    selector: str,
    k: int,
    reranker: Any,
    retrieval_device: str,
) -> dict[str, Any]:
    started = time.perf_counter()
    scored = retriever.score(record.tools, record.query)
    names = record.tool_names
    ranked_names = [names[index] for index in rank_indices(scored.scores)]
    rank_subset, prompt_subset = top_indices(scored.scores, k if selector != "direct" else 1)
    retrieved_rank = [names[index] for index in rank_subset]
    retrieved_prompt = [names[index] for index in prompt_subset]
    flags = recall_at_ks(ranked_names, record.correct_tool)
    direct_top1 = ranked_names[0]
    generation = None
    if selector == "direct":
        predicted: str | None = direct_top1
        raw_output = direct_top1
    else:
        if reranker is None:
            raise RuntimeError("reranking was requested without a model")
        prepared = retrieval_inputs(record, prompt_subset, selector)
        if prepared["candidate_names"] != retrieved_prompt:
            raise RuntimeError("decoder candidates drifted from the retrieved subset")
        generation = reranker.generate(prepared)
        raw_output = generation["raw_output"]
        predicted = parse_free_form(raw_output, prepared["candidate_names"])
    correct = finalize_prediction(predicted, record.correct_tool, retrieved_prompt)
    gemma_seconds = None if generation is None else generation["gemma_seconds"]
    internalize_seconds = None if generation is None else generation["internalize_seconds"]
    elapsed = time.perf_counter() - started
    row = {
        "id": record.record_id,
        "file": record.file,
        "index": record.index,
        "query": record.query,
        "num_tools": len(names),
        "correct_tool": record.correct_tool,
        "retriever": retriever.kind,
        "selector": selector,
        "k": 1 if selector == "direct" else k,
        "catalog_sha256": scored.catalog_sha256,
        "catalog_cache_hit": scored.cache_hit,
        "catalog_cache_status": scored.cache_status,
        "cache_read_seconds": scored.cache_read_seconds,
        "catalog_cache_bytes": scored.cache_bytes,
        "index_seconds": scored.index_seconds,
        "query_retrieval_seconds": scored.query_seconds,
        "internalize_seconds": internalize_seconds,
        "gemma_seconds": gemma_seconds,
        "ttft_seconds": None if generation is None else generation["ttft_seconds"],
        "tpot_seconds": None if generation is None else generation["tpot_seconds"],
        "end_to_end_seconds": elapsed,
        "end_to_end_warm_seconds": elapsed if scored.cache_hit else None,
        "end_to_end_cold_seconds": elapsed if not scored.cache_hit else None,
        "retrieved_k": len(retrieved_prompt),
        "retrieved_names_rank_order": retrieved_rank,
        "retrieved_names": retrieved_prompt,
        "retrieval_hit": record.correct_tool in retrieved_prompt,
        "direct_top1": direct_top1,
        "predicted_tool": predicted,
        "raw_output": raw_output,
        "valid": predicted is not None,
        "correct": correct,
        "prompt_tokens": None if generation is None else generation["prompt_tokens"],
        "output_tokens": None if generation is None else generation["output_tokens"],
        "peak_gpu_memory_bytes": None if generation is None else generation["peak_gpu_memory_bytes"],
        "kv_cache_bytes_theoretical": None
        if generation is None
        else generation["kv_cache_bytes_theoretical"],
        "peak_rss_bytes": peak_rss_bytes(),
        "retrieval_device": retrieval_device,
    }
    row.update(flags)
    if set(row) != set(RESULT_FIELDS):
        raise RuntimeError("result row fields drifted from the CSV schema")
    return row


def _present_stats(values: list[Any]) -> dict[str, float | None]:
    return _stats([value for value in values if value is not None])


def _max_present(values: list[Any]) -> float | None:
    present = [value for value in values if value is not None]
    return max(present) if present else None


def aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    count = len(rows)
    for row in rows:
        if row["correct"] and not row["retrieval_hit"]:
            raise RuntimeError(f"{row['id']}: correct prediction on a retrieval miss")
        if row["correct"] and row["correct_tool"] not in row["retrieved_names"]:
            raise RuntimeError(f"{row['id']}: correct prediction outside the retrieved tools")
        if (row["direct_top1"] == row["correct_tool"]) != bool(row["recall_at_1"]):
            raise RuntimeError(f"{row['id']}: direct top-1 and recall@1 disagree")
    recall_values = {
        f"recall_at_{k}": (
            sum(bool(row[f"recall_at_{k}"]) for row in rows) / count if count else None
        )
        for k in RECALL_KS
    }
    if count:
        ordered = [recall_values[f"recall_at_{k}"] for k in RECALL_KS]
        for earlier, later in zip(ordered, ordered[1:]):
            if earlier > later + 1e-12:
                raise RuntimeError("recall@k decreased as k increased")
    correct = sum(bool(row["correct"]) for row in rows)
    accuracy = correct / count if count else None
    hits = [row for row in rows if row["retrieval_hit"]]
    decision_recall = len(hits) / count if count else None
    if accuracy is not None and decision_recall is not None and accuracy > decision_recall + 1e-12:
        raise RuntimeError("end-to-end accuracy exceeded retrieval recall at k")
    direct_correct = sum(row["direct_top1"] == row["correct_tool"] for row in rows)
    catalogs: dict[str, float] = {}
    cache_bytes: dict[str, int] = {}
    for row in rows:
        if row["index_seconds"] is not None:
            catalogs.setdefault(row["catalog_sha256"], row["index_seconds"])
        cache_bytes.setdefault(row["catalog_sha256"], row["catalog_cache_bytes"])
    per_catalog = list(catalogs.values())
    by_status = {status: [row["end_to_end_seconds"] for row in rows
                          if row["catalog_cache_status"] == status] for status in CACHE_STATUSES}
    return {
        "examples": count,
        "correct": correct,
        "accuracy": accuracy,
        "valid_selection_rate": sum(bool(row["valid"]) for row in rows) / count if count else None,
        "direct_top1_correct": direct_correct,
        "direct_top1_accuracy": direct_correct / count if count else None,
        **recall_values,
        "retrieval_hits": len(hits),
        "decision_recall": decision_recall,
        "accuracy_given_retrieval": (
            sum(bool(row["correct"]) for row in hits) / len(hits) if hits else None
        ),
        "index_catalogs": len(catalogs),
        "index_seconds_sum_unique": sum(per_catalog) if per_catalog else 0.0,
        "index_seconds_per_catalog": _stats(per_catalog),
        "cache_bytes": sum(cache_bytes.values()) if cache_bytes else 0,
        "catalogs_seen": len(cache_bytes),
        "index_seconds": _present_stats([row["index_seconds"] for row in rows]),
        "cache_read_seconds": _present_stats([row["cache_read_seconds"] for row in rows]),
        "query_retrieval_seconds": _stats([row["query_retrieval_seconds"] for row in rows]),
        "gemma_seconds": _present_stats([row["gemma_seconds"] for row in rows]),
        "internalize_seconds": _present_stats([row["internalize_seconds"] for row in rows]),
        "end_to_end_seconds": _stats([row["end_to_end_seconds"] for row in rows]),
        "end_to_end_warm_seconds": _present_stats([row["end_to_end_warm_seconds"] for row in rows]),
        "end_to_end_cold_seconds": _present_stats([row["end_to_end_cold_seconds"] for row in rows]),
        "end_to_end_by_cache_status": {status: {"examples": len(values), **_stats(values)}
                                       for status, values in by_status.items()},
        "prompt_tokens": _present_stats([row["prompt_tokens"] for row in rows]),
        "ttft_seconds": _present_stats([row["ttft_seconds"] for row in rows]),
        "tpot_seconds": _present_stats([row["tpot_seconds"] for row in rows]),
        "peak_gpu_memory_bytes_max": _max_present([row["peak_gpu_memory_bytes"] for row in rows]),
        "peak_rss_bytes_max": _max_present([row["peak_rss_bytes"] for row in rows]),
        "kv_cache_bytes_theoretical": _present_stats(
            [row["kv_cache_bytes_theoretical"] for row in rows]
        ),
    }


def condition_of(file_name: str) -> str:
    name = Path(file_name).name
    if name.startswith("random_anonymous"):
        return "random_anonymous"
    if name.startswith("hard_named"):
        return "hard_named"
    raise ValueError(f"no condition for {file_name}")


def validate_complete(
    rows_by_file: dict[str, list[dict[str, Any]]], expected_ids: dict[str, list[str]]
) -> None:
    if set(rows_by_file) != set(expected_ids):
        raise RuntimeError(
            "files do not match the selection: "
            f"got {sorted(rows_by_file)} expected {sorted(expected_ids)}"
        )
    for name, expected in expected_ids.items():
        got = [row["id"] for row in rows_by_file[name]]
        if got != expected:
            raise RuntimeError(f"{name}: record ids {got} != {expected}; refusing summary")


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
        "schema_version": 2,
        "comparison_note": COMPARISON_NOTE,
        "memory_note": MEMORY_NOTE,
        "examples_expected": len(all_rows),
        "examples_completed": len(all_rows),
        "overall": aggregate(all_rows),
        "per_file": {name: aggregate(rows) for name, rows in rows_by_file.items()},
        "by_condition": {key: aggregate(rows) for key, rows in by_condition.items()},
        "by_catalog_size": {key: aggregate(rows) for key, rows in by_size.items()},
        "finished_at_utc": datetime.now(timezone.utc).isoformat(),
    }


def _csv_cell(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "1" if value else "0"
    if isinstance(value, (list, dict)):
        return json.dumps(value, ensure_ascii=False)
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
    expected_ids: dict[str, list[str]],
    manifest: dict[str, Any],
    summary_meta: dict[str, Any],
) -> dict[str, Any]:
    """Write outputs only when every selected record is present and the metrics hold."""
    validate_complete(rows_by_file, expected_ids)
    summary = build_summary(rows_by_file, summary_meta)
    run_dir.mkdir(parents=True, exist_ok=True)
    combined: list[dict[str, Any]] = []
    for name, rows in rows_by_file.items():
        stem = Path(name).stem
        _write_jsonl(run_dir / f"predictions_{stem}.jsonl", rows)
        _write_csv(run_dir / "by_condition" / f"predictions_{stem}.csv", rows)
        combined.extend(rows)
    _write_csv(run_dir / "predictions_combined.csv", combined)
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return summary


def run_dir_name(retriever: str, selector: str, k: int, limit: int | None, timestamp: str) -> str:
    suffix = f"_limit{limit}" if limit is not None else ""
    return f"{timestamp}_{retriever}_{selector}_k{k}{suffix}"


def build_manifest(
    *,
    experiment_id: str,
    retriever: str,
    selector: str,
    k: int,
    seed: int,
    retrieval_device: str,
    embedding_model: str | None,
    embedding_revision: str | None,
    base_model: str | None,
    checkpoint: str | None,
    attn_implementation: str | None,
    selection_mode: str,
    args: dict[str, Any],
    command: str,
    data_sha256: dict[str, str],
    gpu: str | None,
    gpu_total_memory_bytes: int | None,
    example_prompt: str | None,
    example_internalized_catalog: str | None,
    example_tool_document: str | None,
    started_at_utc: str,
    embedding_window_tokens: int | None = None,
) -> dict[str, Any]:
    root = Path(__file__).resolve().parents[1]
    return {
        "experiment_id": experiment_id,
        "schema_version": 2,
        "retriever": retriever,
        "selector": selector,
        "k": k,
        "selection_mode": selection_mode,
        "seed": seed,
        "retrieval_device": retrieval_device,
        "embedding_model": embedding_model,
        "embedding_revision": embedding_revision,
        "embedding_pooling": POOLING if retriever == "embedding" else None,
        "embedding_overflow_policy": EMBEDDING_OVERFLOW if retriever == "embedding" else None,
        "embedding_window_tokens": embedding_window_tokens,
        "embedding_query_prefix": QUERY_PREFIX if retriever == "embedding" else None,
        "bm25_k1": BM25_K1 if retriever == "bm25" else None,
        "bm25_b": BM25_B if retriever == "bm25" else None,
        "bm25_tokenizer": TOKEN_PATTERN.pattern if retriever == "bm25" else None,
        "document_version": DOCUMENT_VERSION,
        "base_model": base_model,
        "checkpoint": checkpoint,
        "attn_implementation": attn_implementation,
        "comparison_note": COMPARISON_NOTE,
        "memory_note": MEMORY_NOTE,
        "args": args,
        "command": command,
        "git_commit": _git(root, "rev-parse", "HEAD"),
        "git_dirty": bool(_git(root, "status", "--porcelain")),
        "data_sha256": data_sha256,
        "python": sys.version,
        "torch": package_version("torch"),
        "torch_loaded": "torch" in sys.modules,
        "transformers": package_version("transformers"),
        "cpu_model": cpu_model(),
        "cpu_count": os.cpu_count(),
        "gpu": gpu,
        "gpu_total_memory_bytes": gpu_total_memory_bytes,
        "platform": platform.platform(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "slurm_array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID"),
        "example_tool_document": example_tool_document,
        "example_prompt": example_prompt,
        "example_internalized_catalog": example_internalized_catalog,
        "started_at_utc": started_at_utc,
    }


def constrained_generate(
    model: Any,
    tokenizer: Any,
    torch_module: Any,
    input_ids: Any,
    candidate_names: list[str],
    stop_id: int,
    eos_ids: list[int],
    seed: int,
    config: Any,
    *,
    reseed: bool,
    reset_memory: bool,
) -> dict[str, Any]:
    from transformers import LogitsProcessor, LogitsProcessorList

    class TimedConstraint(LogitsProcessor):
        def __init__(self, prompt_len: int, candidate_ids: list[list[int]]):
            self.prompt_len = prompt_len
            self.candidate_ids = candidate_ids
            self.timestamps: list[float] = []

        def __call__(self, input_ids: Any, scores: Any) -> Any:
            torch_module.cuda.synchronize()
            self.timestamps.append(time.perf_counter())
            generated = input_ids[0, self.prompt_len :].tolist()
            allowed = allowed_next_tokens(self.candidate_ids, generated, stop_id)
            mask = torch_module.full_like(scores, float("-inf"))
            mask[:, allowed] = 0
            return scores + mask

    if reseed:
        torch_module.manual_seed(seed)
        torch_module.cuda.manual_seed_all(seed)
    prompt_tokens = int(input_ids.shape[-1])
    candidate_ids = [
        tokenizer.encode(name, add_special_tokens=False) for name in candidate_names
    ]
    if any(not token_ids for token_ids in candidate_ids):
        raise RuntimeError("a retrieved tool name encoded to zero tokens")
    max_new_tokens = max(len(token_ids) for token_ids in candidate_ids) + 1
    limit = getattr(config, "max_position_embeddings", None)
    if limit is not None and prompt_tokens + max_new_tokens > limit:
        raise RuntimeError(
            f"prompt has {prompt_tokens} tokens, exceeding max_position_embeddings "
            f"{limit}; refusing to truncate the catalog"
        )
    if reset_memory:
        torch_module.cuda.empty_cache()
        torch_module.cuda.reset_peak_memory_stats()
    processor = TimedConstraint(prompt_tokens, candidate_ids)
    torch_module.cuda.synchronize()
    started = time.perf_counter()
    with torch_module.inference_mode():
        outputs = model.generate(
            input_ids=input_ids,
            attention_mask=torch_module.ones_like(input_ids),
            max_new_tokens=max_new_tokens,
            do_sample=False,
            logits_processor=LogitsProcessorList([processor]),
            eos_token_id=eos_ids,
            pad_token_id=tokenizer.pad_token_id,
        )
    torch_module.cuda.synchronize()
    finished = time.perf_counter()
    generated_ids = outputs[0, prompt_tokens:]
    output_tokens = int(generated_ids.shape[-1])
    stamps = processor.timestamps
    return {
        "raw_output": tokenizer.decode(generated_ids, skip_special_tokens=True),
        "prompt_tokens": prompt_tokens,
        "output_tokens": output_tokens,
        "gemma_seconds": finished - started,
        "ttft_seconds": stamps[0] - started if stamps else None,
        "tpot_seconds": (stamps[-1] - stamps[0]) / (len(stamps) - 1) if len(stamps) > 1 else None,
        "peak_gpu_memory_bytes": int(torch_module.cuda.max_memory_allocated()),
        "kv_cache_bytes_theoretical": kv_cache_bytes(config, prompt_tokens + output_tokens),
    }


class GemmaReranker:
    """Setup 1's Gemma path, restricted to the retrieved tools."""

    def __init__(self, model_name: str, attn_implementation: str, seed: int):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if not torch.cuda.is_available():
            raise RuntimeError("Gemma reranking must run on a GPU")
        self.torch = torch
        self.seed = seed
        self.model_name = model_name
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.bfloat16,
            attn_implementation=attn_implementation,
        ).to("cuda")
        self.model.eval()
        self.config = self.model.config
        self.stop_id = self.tokenizer.convert_tokens_to_ids("<end_of_turn>")
        self.eos_ids = [self.tokenizer.eos_token_id, self.stop_id]

    def generate(self, prepared: dict[str, Any]) -> dict[str, Any]:
        if prepared["context"] is not None:
            raise RuntimeError("plain Gemma reranking does not internalize a catalog")
        messages = prepared["messages"]
        if len(messages) != 1 or messages[0]["role"] != "user":
            raise RuntimeError("plain Gemma reranking uses one user turn")
        input_ids = self.tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, return_tensors="pt"
        ).to("cuda")
        generated = constrained_generate(
            self.model,
            self.tokenizer,
            self.torch,
            input_ids,
            prepared["candidate_names"],
            self.stop_id,
            self.eos_ids,
            self.seed,
            self.config,
            reseed=True,
            reset_memory=True,
        )
        generated["internalize_seconds"] = 0.0
        return generated


class D2LReranker:
    """Full-catalog internalization with a retrieved prompt and retrieved names."""

    def __init__(self, checkpoint: Path, seed: int, use_flash_attn: bool):
        import torch

        from ctx_to_lora.model_loading import get_tokenizer
        from ctx_to_lora.modeling.hypernet import ModulatedPretrainedModel

        if not torch.cuda.is_available():
            raise RuntimeError("D2L reranking must run on a GPU")
        if not checkpoint.is_file():
            raise FileNotFoundError(f"missing checkpoint: {checkpoint}")
        self.torch = torch
        self.seed = seed
        state_dict = torch.load(checkpoint, weights_only=False, map_location="cpu")
        self.model = ModulatedPretrainedModel.from_state_dict(
            state_dict,
            train=False,
            use_sequence_packing=False,
            use_flash_attn=use_flash_attn,
        )
        self.model.eval()
        self.model.reset()
        self.base_model_name = self.model.base_model.name_or_path
        self.config = self.model.base_model.config
        self.tokenizer = get_tokenizer(self.base_model_name)
        self.stop_id = self.tokenizer.convert_tokens_to_ids("<end_of_turn>")
        self.eos_ids = [self.tokenizer.eos_token_id, self.stop_id]

    def generate(self, prepared: dict[str, Any]) -> dict[str, Any]:
        torch = self.torch
        context = prepared["context"]
        if not context:
            raise RuntimeError("D2L reranking requires the full-catalog context")
        messages = prepared["messages"]
        if (
            len(messages) != 2
            or messages[0] != {"role": "system", "content": ""}
            or messages[1]["role"] != "user"
        ):
            raise RuntimeError("D2L reranking uses the adapter chat wrap")
        torch.manual_seed(self.seed)
        torch.cuda.manual_seed_all(self.seed)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        self.model.reset()
        torch.cuda.synchronize()
        started = time.perf_counter()
        internalize_for_inference(self.model, context)
        if not self.model.generated_loras:
            raise RuntimeError("D2L internalization did not produce an adapter")
        torch.cuda.synchronize()
        internalize_seconds = time.perf_counter() - started
        input_ids = self.tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            add_special_tokens=False,
            return_tensors="pt",
        ).to(self.model.device)
        generated = constrained_generate(
            self.model,
            self.tokenizer,
            torch,
            input_ids,
            prepared["candidate_names"],
            self.stop_id,
            self.eos_ids,
            self.seed,
            self.config,
            reseed=False,
            reset_memory=False,
        )
        self.model.reset()
        generated["internalize_seconds"] = internalize_seconds
        return generated


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--retriever", choices=("bm25", "embedding"), default="bm25")
    parser.add_argument("--selector", choices=("direct", "gemma", "d2l"), default="direct")
    parser.add_argument("--k", type=int, default=1)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--files", nargs="+", default=list(EVAL_FILES), choices=EVAL_FILES)
    parser.add_argument("--limit", type=int, default=None, help="first N records per file")
    parser.add_argument("--seed", type=int, default=5470)
    parser.add_argument("--experiment-id", required=True)
    parser.add_argument("--output-root", type=Path, default=Path("tool_selection/results"))
    parser.add_argument(
        "--cache-dir", type=Path, default=Path("tool_selection/results/retrieval_cache")
    )
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--embedding-model", default=EMBEDDING_MODEL)
    parser.add_argument("--embedding-revision", default=None)
    parser.add_argument("--model", default="google/gemma-2-2b-it")
    parser.add_argument("--attn-implementation", default="eager")
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--no-flash-attn", action="store_true")
    return parser


def validate_args(args: argparse.Namespace) -> None:
    if args.k < 1:
        raise SystemExit("--k must be a positive integer")
    if args.limit is not None and args.limit < 1:
        raise SystemExit("--limit must be a positive integer")
    if args.selector == "direct" and args.k != 1:
        raise SystemExit("direct selection is top-1; pass --k 1. Recall at 2, 4, and 8 is still recorded.")
    if args.selector == "d2l" and args.checkpoint is None:
        raise SystemExit("--checkpoint is required for --selector d2l")
    if args.selector != "d2l" and args.checkpoint is not None:
        raise SystemExit("--checkpoint is only used with --selector d2l")
    if args.selector != "d2l" and args.no_flash_attn:
        raise SystemExit("--no-flash-attn applies only to --selector d2l")
    if args.retriever == "bm25" and args.device != "cpu":
        raise SystemExit("BM25 retrieval runs on CPU; do not pass --device cuda")


def _json_ready(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    return value


def _example_prompt(record: EvalRecord, row: dict[str, Any], selector: str) -> tuple[str | None, str | None]:
    if selector == "direct":
        return None, None
    by_name = {tool_name(tool): index for index, tool in enumerate(record.tools)}
    indexes = [by_name[name] for name in row["retrieved_names"]]
    prepared = retrieval_inputs(record, indexes, selector)
    return prepared["prompt"], prepared["context"]


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    validate_args(args)
    datasets = select_records(
        {name: load_eval_file(args.data_dir, name) for name in args.files},
        args.limit,
    )
    if any(len(records) == 0 for records in datasets.values()):
        raise SystemExit("a selected file has no records after --limit")

    embedder = None
    if args.retriever == "embedding":
        embedder = BGEEmbedder(args.embedding_model, args.device, args.embedding_revision)
    retriever = CatalogRetriever(args.retriever, args.cache_dir, embedder)
    reranker = None
    gpu = None
    gpu_bytes = None
    base_model = None
    if args.selector == "gemma":
        reranker = GemmaReranker(args.model, args.attn_implementation, args.seed)
        gpu = reranker.torch.cuda.get_device_name(0)
        gpu_bytes = reranker.torch.cuda.get_device_properties(0).total_memory
        base_model = args.model
    elif args.selector == "d2l":
        reranker = D2LReranker(args.checkpoint, args.seed, not args.no_flash_attn)
        gpu = reranker.torch.cuda.get_device_name(0)
        gpu_bytes = reranker.torch.cuda.get_device_properties(0).total_memory
        base_model = reranker.base_model_name

    started_at = datetime.now(timezone.utc)
    timestamp = started_at.strftime("%Y%m%dT%H%M%SZ")
    run_dir = args.output_root / args.experiment_id / run_dir_name(
        args.retriever, args.selector, args.k, args.limit, timestamp
    )
    run_dir.mkdir(parents=True, exist_ok=False)
    retrieval_device = "cpu" if args.retriever == "bm25" else args.device
    if args.selector == "direct":
        attn = None
        selection_mode = "top1"
    elif args.selector == "gemma":
        attn = args.attn_implementation
        selection_mode = "candidate_constrained"
    else:
        attn = "eager" if args.no_flash_attn else "flash_attention_2"
        selection_mode = "candidate_constrained"
    first = next(iter(datasets.values()))[0]
    manifest = build_manifest(
        experiment_id=args.experiment_id,
        retriever=args.retriever,
        selector=args.selector,
        k=args.k,
        seed=args.seed,
        retrieval_device=retrieval_device,
        embedding_model=embedder.model_id if embedder is not None else None,
        embedding_revision=getattr(embedder, "revision", None),
        embedding_window_tokens=getattr(embedder, "max_tokens", None),
        base_model=base_model,
        checkpoint=None if args.checkpoint is None else str(args.checkpoint),
        attn_implementation=attn,
        selection_mode=selection_mode,
        args={key: _json_ready(value) for key, value in vars(args).items()},
        command=" ".join(sys.argv if argv is None else argv),
        data_sha256={name: load_checksums()[name] for name in args.files},
        gpu=gpu,
        gpu_total_memory_bytes=gpu_bytes,
        example_prompt=None,
        example_internalized_catalog=None,
        example_tool_document=tool_document(first.tools[0]),
        started_at_utc=started_at.isoformat(),
    )
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    rows_by_file: dict[str, list[dict[str, Any]]] = {}
    for name, records in datasets.items():
        rows = []
        jsonl_path = run_dir / f"predictions_{Path(name).stem}.jsonl"
        with jsonl_path.open("w", encoding="utf-8") as handle:
            for index, record in enumerate(records):
                row = evaluate_record(
                    record, retriever, args.selector, args.k, reranker, retrieval_device
                )
                rows.append(row)
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                handle.flush()
                print(
                    f"[{name} {index + 1}/{len(records)}] expected={row['correct_tool']} "
                    f"predicted={row['predicted_tool']} correct={row['correct']} "
                    f"hit={row['retrieval_hit']}",
                    flush=True,
                )
        rows_by_file[name] = rows

    example_prompt, example_context = _example_prompt(first, rows_by_file[first.file][0], args.selector)
    manifest["example_prompt"] = example_prompt
    manifest["example_internalized_catalog"] = example_context
    summary_meta = {
        "experiment_id": args.experiment_id,
        "retriever": args.retriever,
        "selector": args.selector,
        "k": args.k,
        "seed": args.seed,
        "retrieval_device": retrieval_device,
        "cpu_model": cpu_model(),
        "cpu_count": os.cpu_count(),
        "gpu": gpu,
        "base_model": base_model,
        "selection_mode": selection_mode,
    }
    summary = write_results(
        run_dir,
        rows_by_file,
        {name: [record.record_id for record in records] for name, records in datasets.items()},
        manifest,
        summary_meta,
    )
    print(f"\nResults: {run_dir}")
    overall = summary["overall"]
    print(
        f"overall accuracy={overall['accuracy']:.3f} "
        f"recall@1={overall['recall_at_1']:.3f} "
        f"recall@8={overall['recall_at_8']:.3f} "
        f"catalogs={overall['index_catalogs']} "
        f"cache_bytes={overall['cache_bytes']}"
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
