"""Sequential adapter-reuse benchmark for configs A-D.

This does not replace tool_selection.eval_adapter or eval_adapter_batched.
Catalog identity is the SHA-256 of render_adapter_context: every tool, in file
order, as JSON lines. Tool names are not an identity. Config C keeps the
adapter installed. Config D serves with that retained hook after the
hypernetwork and context encoder leave the GPU.

Smaller request counts are prefixes of one timed loop per trial.
shortcut: prefixes share warmup and one internalize, run separate trials when a count needs its own cold start.

Run from the repository root:
    python -m tool_selection.benchmark_adapter_reuse \
        --checkpoint trained_d2l/gemma_demo/checkpoint-80000/pytorch_model.bin \
        --data-dir "$PSCRATCH/tool-lora-data/eval" \
        --limit 2 --requests 1 2 --trials 1 --warmup 1
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import math
import os
import platform
import statistics
import sys
import time
import traceback
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from tool_selection.adapter_prompts import render_adapter_context, render_adapter_prompt
from tool_selection.eval_adapter import internalize_for_inference, restore_single_lora_hook
from tool_selection.jamal_data import (
    EVAL_FILES,
    EvalRecord,
    load_checksums,
    load_eval_file,
)
from tool_selection.partial_context_prompts import apply_eval_chat_template
from tool_selection.setup1_prompt_catalog import (
    _git,
    _stats,
    allowed_next_tokens,
    kv_cache_bytes,
    render_prompt,
)

CONFIGS = ("A", "B", "C", "D")
CATALOG_SIZES = (4, 8, 16, 24)
DEFAULT_REQUESTS = (1, 10, 50, 100)
CONDITIONS = ("random_anonymous", "hard_named")
EXECUTION_MODES = {
    "A": "sequential_full_prompt",
    "B": "sequential_regenerate",
    "C": "sequential_reuse",
    "D": "sequential_isolated",
}

STACK_NOTE = (
    "Base weights are bfloat16 and the hypernetwork stays float32, matching "
    "eval_adapter. Attention is flash_attention_2 unless --no-flash-attn. "
    "The chat wrap is eval_adapter's empty system turn and the repo jinja "
    "template. This is not the published 89.0625% eager Hub-template setup-1 number."
)
MEMORY_NOTE = (
    "peak_allocated_bytes is the CUDA caching-allocator high-water mark for that "
    "phase, including weights already resident. It is not KV-cache memory. "
    "kv_cache_bytes_theoretical is the separate logical cache size."
)
ACCURACY_NOTE = (
    "Serving rows repeat one fixed catalog and are not independent accuracy "
    "observations. accuracy_reportable is false and no accuracy is aggregated."
)


def catalog_fingerprint(
    tools: list[dict[str, Any]] | tuple[dict[str, Any], ...],
) -> str:
    """Identity of the ordered catalog the hypernetwork actually reads."""
    payload = render_adapter_context(tools).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def name_key(
    tools: list[dict[str, Any]] | tuple[dict[str, Any], ...],
) -> tuple[str, ...]:
    return tuple(tool["function"]["name"] for tool in tools)


def file_for(condition: str, size: int) -> str:
    name = f"{condition}_{size}_tools.jsonl"
    if name not in EVAL_FILES:
        raise ValueError(f"{name} is not an official evaluation file")
    return name


def limited(records: list[EvalRecord], limit: int | None) -> list[EvalRecord]:
    """First N records of one file. None keeps the whole file."""
    if limit is None:
        return list(records)
    if limit < 1:
        raise ValueError("--limit must be a positive integer")
    return list(records[:limit])


def scan_catalogs(datasets: dict[str, list[EvalRecord]]) -> dict[str, Any]:
    files: dict[str, Any] = {}
    for name, records in datasets.items():
        fingerprints = [catalog_fingerprint(record.tools) for record in records]
        names = [name_key(record.tools) for record in records]
        by_name: dict[tuple[str, ...], set[str]] = defaultdict(set)
        for fingerprint, key in zip(fingerprints, names):
            by_name[key].add(fingerprint)
        counts = Counter(fingerprints)
        files[name] = {
            "examples": len(records),
            "unique_fingerprints": len(counts),
            "max_fingerprint_repeat": max(counts.values(), default=0),
            "rows_in_repeated_fingerprints": sum(
                count for count in counts.values() if count > 1
            ),
            "unique_name_keys": len(set(names)),
            "name_keys_with_multiple_fingerprints": sum(
                1 for group in by_name.values() if len(group) > 1
            ),
        }
    return {
        "identity": "sha256(render_adapter_context)",
        "name_key_is_not_identity": True,
        "files": files,
    }


def select_fixed_catalog(records: list[EvalRecord]) -> tuple[EvalRecord, int, int]:
    """Catalog whose serialized length is closest to the median. Lowest index wins a tie."""
    if not records:
        raise ValueError("cannot choose a catalog from an empty file")
    lengths = [len(render_adapter_context(record.tools)) for record in records]
    median = statistics.median(lengths)
    index = min(range(len(records)), key=lambda i: (abs(lengths[i] - median), i))
    return records[index], index, lengths[index]


def build_workload(
    datasets: dict[str, list[EvalRecord]],
    *,
    condition: str,
    sizes: list[int],
    request_counts: list[int],
    limit: int | None,
) -> list[dict[str, Any]]:
    """Repeat one real catalog per size. Queries cycle through the limited pool.

    The catalog is chosen from the full file. ``limit`` restricts the query pool
    and the agreement records, not the median.
    """
    count = max(request_counts)
    if count < 1:
        raise ValueError("request count must be positive")
    rows: list[dict[str, Any]] = []
    for size in sizes:
        filename = file_for(condition, size)
        records = datasets[filename]
        catalog, catalog_index, _catalog_characters = select_fixed_catalog(records)
        pool = limited(records, limit)
        if not pool:
            raise ValueError(f"{filename} has no queries in the limited pool")
        tools = json.loads(json.dumps(list(catalog.tools), ensure_ascii=False))
        fingerprint = catalog_fingerprint(tools)
        catalog_characters = len(render_adapter_context(tools))
        for request_index in range(count):
            source = pool[request_index % len(pool)]
            rows.append(
                {
                    "workload_kind": "synthetic_fixed_catalog",
                    "accuracy_reportable": False,
                    "condition": condition,
                    "catalog_size": size,
                    "file": filename,
                    "catalog_index": catalog_index,
                    "catalog_characters": catalog_characters,
                    "catalog_fingerprint": fingerprint,
                    "query_index": source.index,
                    "query": source.query,
                    "tools": tools,
                    "request_index": request_index,
                }
            )
    return rows


def workload_hash(rows: list[dict[str, Any]]) -> str:
    payload = "\n".join(
        json.dumps(row, sort_keys=True, ensure_ascii=False) for row in rows
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def prefix_requests(
    rows: list[dict[str, Any]], size: int, count: int
) -> list[dict[str, Any]]:
    chosen = [row for row in rows if row["catalog_size"] == size]
    if count > len(chosen):
        raise ValueError(
            f"size {size} workload has {len(chosen)} requests, asked for {count}"
        )
    return chosen[:count]


def user_content(record: EvalRecord, config: str) -> str:
    if config == "A":
        return render_prompt(record)
    if config in {"B", "C", "D"}:
        return render_adapter_prompt(record.tool_names, record.query)
    raise ValueError(f"unknown config {config}")


def record_from_workload(row: dict[str, Any]) -> EvalRecord:
    tools = tuple(row["tools"])
    # correct_tool is unused. Prompts never read it, and these rows are not scored.
    return EvalRecord(
        file=row["file"],
        index=row["query_index"],
        query=row["query"],
        tools=tools,
        correct_tool=tools[0]["function"]["name"],
    )


class AdapterSession:
    """Reset only when the full-catalog fingerprint changes, unless reuse is off."""

    def __init__(self) -> None:
        self.fingerprint: str | None = None
        self.reset_count = 0
        self.internalize_count = 0
        self.events: list[str] = []

    def prepare(
        self, model: Any, fingerprint: str, context: str, *, reuse: bool
    ) -> str:
        loaded = bool(getattr(model, "generated_loras", None))
        if reuse and loaded and self.fingerprint == fingerprint:
            self.events.append("reuse")
            return "reuse"
        if loaded or self.fingerprint is not None:
            model.reset()
            self.reset_count += 1
            self.events.append("reset")
        internalize_for_inference(model, context)
        if not model.generated_loras:
            raise RuntimeError("internalization did not produce an adapter")
        self.internalize_count += 1
        self.fingerprint = fingerprint
        self.events.append("internalize")
        return "internalize"


def merged_weight_delta(A: Any, B: Any, scaling: float) -> Any:
    """Match lora_forward: delta_out = x @ (scaling * A.T @ B).T, so dW = scaling * B.T @ A.

    A is [r, d_in] or [1, r, d_in]. The rank axis already includes D2L's bias rank.
    Scaling is lora_alpha, not alpha/r.
    """
    if A.ndim == 3:
        if A.shape[0] != 1:
            raise ValueError("merge only supports one context group")
        A = A[0]
        B = B[0]
    return scaling * (B.transpose(-1, -2) @ A)


def lora_delta(x: Any, A: Any, B: Any, scaling: float) -> Any:
    """Eval-mode product from lora_layer.lora_forward. Dropout is off in eval.

    Letters stand in for the einops axes ``r d_in`` and ``r d_out``.
    """
    import torch

    hidden = torch.einsum("ri,si->sr", A, x)
    return scaling * torch.einsum("ro,sr->so", B, hidden)


def amortized_seconds(one_time: float, warm_median: float, requests: int) -> float:
    if requests < 1:
        raise ValueError("request count must be positive")
    return (one_time + requests * warm_median) / requests


def break_even_requests(
    one_time: float, warm_d2l: float, warm_baseline: float
) -> tuple[int | None, str | None]:
    """Smallest N where amortized D2L beats the full-prompt median. None if it never does."""
    if warm_d2l >= warm_baseline:
        return None, "warm_d2l_not_faster_than_full_prompt"
    gap = warm_baseline - warm_d2l
    return max(1, math.ceil(one_time / gap)), None


def serving_flags(config: str) -> dict[str, Any]:
    if config not in EXECUTION_MODES:
        raise ValueError(f"unknown config {config}")
    return {
        "config": config,
        "execution_mode": EXECUTION_MODES[config],
        "prefix_caching": False,
        "batch_size": 1,
        "accuracy_reportable": False,
        "workload_kind": "synthetic_fixed_catalog",
    }


def memory_phase(
    name: str, snapshot: dict[str, int], resident: list[str]
) -> dict[str, Any]:
    return {
        "phase": name,
        "allocated_bytes": snapshot["allocated_bytes"],
        "reserved_bytes": snapshot["reserved_bytes"],
        "peak_allocated_bytes": snapshot["peak_allocated_bytes"],
        "resident_modules": list(resident),
        "peak_is_kv_cache": False,
        "note": MEMORY_NOTE,
    }


def accuracy_summary(rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    if not rows or any(not row["accuracy_reportable"] for row in rows):
        return None
    correct = sum(bool(row["correct"]) for row in rows)
    return {"examples": len(rows), "correct": correct, "accuracy": correct / len(rows)}


def aggregate_numbers(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {"mean": None, "std": None}
    return {"mean": statistics.fmean(values), "std": statistics.pstdev(values)}


def still_on_cuda(module: Any) -> bool:
    return any(t.device.type == "cuda" for tensors in (module.parameters(), module.buffers()) for t in tensors)


def _sync(torch: Any) -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def cuda_snapshot(torch: Any) -> dict[str, int]:
    _sync(torch)
    return {
        "allocated_bytes": int(torch.cuda.memory_allocated()),
        "reserved_bytes": int(torch.cuda.memory_reserved()),
        "peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
    }


def reset_peak(torch: Any) -> None:
    _sync(torch)
    torch.cuda.reset_peak_memory_stats()


def reseed(torch: Any, seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def lora_module_path(name: str) -> str:
    if name in {"q_proj", "k_proj", "v_proj", "o_proj", "qkv_proj"}:
        return f"self_attn.{name}"
    if name in {"down_proj", "up_proj", "gate_proj"}:
        return f"mlp.{name}"
    raise ValueError(f"unsupported LoRA module {name}")


def resident_modules(model: Any, *, plain: bool) -> list[str]:
    if plain:
        return ["gemma"] if still_on_cuda(model) else []
    found = []
    for name in ("base_model", "hypernet", "ctx_encoder"):
        module = model._modules.get(name)
        if module is not None and still_on_cuda(module):
            found.append(name)
    if getattr(model, "_serving_loras", None) is not None:
        found.append("retained_adapter")
    return found


def checkpoint_metadata(checkpoint: Path) -> dict[str, Any]:
    import torch

    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    try:
        hyper = state["hypernet_config"]
        lora = hyper.lora_config
        use_bias = getattr(hyper, "use_bias", None)
        ctx_args = state["ctx_encoder_args"]
        return {
            "base_model": state["base_model_name_or_path"],
            "lora_r": int(lora.r),
            "lora_alpha": float(lora.lora_alpha),
            "use_bias": True if use_bias is None else bool(use_bias),
            "target_modules": sorted(lora.target_modules),
            "quantize_ctx_encoder": bool(
                getattr(ctx_args, "quantize_ctx_encoder", False)
            ),
            "checkpoint_bytes": checkpoint.stat().st_size,
        }
    finally:
        del state


def _stop_ids(tokenizer: Any) -> tuple[int, list[int]]:
    stop_id = tokenizer.convert_tokens_to_ids("<end_of_turn>")
    if stop_id is None or stop_id == getattr(tokenizer, "unk_token_id", None):
        raise RuntimeError("tokenizer is missing <end_of_turn>")
    return stop_id, [tokenizer.eos_token_id, stop_id]


def _timed_constraint(
    torch: Any, stop_id: int, prompt_len: int, candidate_ids: list[list[int]]
) -> Any:
    from transformers import LogitsProcessor

    class TimedConstraint(LogitsProcessor):
        def __init__(self) -> None:
            self.timestamps: list[float] = []

        def __call__(self, input_ids: Any, scores: Any) -> Any:
            torch.cuda.synchronize()
            self.timestamps.append(time.perf_counter())
            generated = input_ids[0, prompt_len:].tolist()
            allowed = allowed_next_tokens(candidate_ids, generated, stop_id)
            mask = torch.full_like(scores, float("-inf"))
            mask[:, allowed] = 0
            return scores + mask

    return TimedConstraint()


def constrained_generate(
    model: Any,
    tokenizer: Any,
    record: EvalRecord,
    config: str,
    *,
    generate,
    eos_ids: list[int],
    stop_id: int,
    model_config: Any,
) -> dict[str, Any]:
    """Greedy candidate-constrained decode. The caller owns seeding and adapter setup."""
    import torch
    from transformers import LogitsProcessorList

    user = user_content(record, config)
    input_ids = apply_eval_chat_template(tokenizer, user).to(
        next(model.parameters()).device
    )
    prompt_tokens = int(input_ids.shape[-1])
    names = record.tool_names
    candidate_ids = [tokenizer.encode(name, add_special_tokens=False) for name in names]
    if any(not ids for ids in candidate_ids):
        raise ValueError(f"{record.record_id}: a tool name tokenized to zero tokens")
    max_new = max(len(ids) for ids in candidate_ids) + 1
    limit = getattr(model_config, "max_position_embeddings", None)
    if limit is not None and prompt_tokens + max_new > limit:
        raise RuntimeError(
            f"{record.record_id}: prompt has {prompt_tokens} tokens plus {max_new} new "
            f"tokens, above the context limit {limit}; refusing to truncate"
        )
    processor = _timed_constraint(torch, stop_id, prompt_tokens, candidate_ids)
    _sync(torch)
    started = time.perf_counter()
    with torch.inference_mode():
        outputs = generate(
            input_ids=input_ids,
            attention_mask=torch.ones_like(input_ids),
            max_new_tokens=max_new,
            do_sample=False,
            logits_processor=LogitsProcessorList([processor]),
            eos_token_id=eos_ids,
            pad_token_id=tokenizer.pad_token_id,
        )
    _sync(torch)
    finished = time.perf_counter()
    generated_ids = outputs[0, prompt_tokens:]
    token_ids = [int(token) for token in generated_ids.tolist()]
    raw_output = tokenizer.decode(generated_ids, skip_special_tokens=True)
    stamps = processor.timestamps
    return {
        "token_ids": token_ids,
        "raw_output": raw_output,
        "prompt_tokens": prompt_tokens,
        "output_tokens": len(token_ids),
        "generate_seconds": finished - started,
        "ttft_seconds": stamps[0] - started if stamps else None,
        "tpot_seconds": (stamps[-1] - stamps[0]) / (len(stamps) - 1)
        if len(stamps) > 1
        else None,
        "kv_cache_bytes_theoretical": kv_cache_bytes(
            model_config, prompt_tokens + len(token_ids)
        ),
    }


def _require_one_chunk(model: Any) -> None:
    sample = next(iter(model.generated_loras.values()))["A"]
    # shortcut: internalize() sends one unsplit context, raise rather than guess a rank
    if sample.shape[0] != 1:
        raise RuntimeError(f"expected one context chunk, got {tuple(sample.shape)}")


def combined_adapter(model: Any) -> dict[str, dict[str, Any]]:
    """Clone the combined A/B that generate() would apply, bias rank included."""
    import torch

    with torch.inference_mode():
        _require_one_chunk(model)
        sample = next(iter(model.generated_loras.values()))["A"]
        n_chunks = torch.tensor((1,), device=sample.device)
        bias = model.hypernet.get_head_bias() if model.hypernet.config.use_bias else None
        combined = model.combine_lora(model.generated_loras, n_chunks, lora_bias=bias)
        return {
            name: {"A": mats["A"].detach().clone(), "B": mats["B"].detach().clone()}
            for name, mats in combined.items()
        }


def stored_adapter_bytes(cloned: dict[str, dict[str, Any]]) -> int:
    return sum(mat.nbytes for mats in cloned.values() for mat in mats.values())


def combined_rank(cloned: dict[str, dict[str, Any]]) -> int:
    return int(next(iter(cloned.values()))["A"].shape[-2])


def install_retained_hook(model: Any, cloned: dict[str, dict[str, Any]]) -> None:
    import torch

    model.reset()
    model.patch_lora_forward()
    sample = next(iter(cloned.values()))["A"]
    for mats in cloned.values():
        for mat in mats.values():
            if mat.device.type != "cuda":
                raise RuntimeError("retained adapter is not on CUDA")
    n_queries = torch.ones(1, dtype=torch.int32, device=sample.device)
    with torch.inference_mode():
        model.apply_lora_to_layers(
            model.base_model, list(model.hypernet.layer_indices), cloned, n_queries, None,
        )
    model._serving_loras = cloned


def release_serving_modules(model: Any) -> str:
    """Move the hypernetwork and context encoder off the serving GPU.

    A 4-bit encoder often cannot .to(cpu). Drop that module after the adapter
    tensors have been cloned. Base Gemma stays on GPU.
    """
    import torch

    if model.generated_loras is not None:
        raise RuntimeError("clear the raw adapter before releasing the serving modules")
    dropped = False
    for name in ("hypernet", "ctx_encoder"):
        module = model._modules.get(name)
        if module is None:
            continue
        moved = False
        try:
            module.to("cpu")
            moved = not still_on_cuda(module)
        except Exception:
            moved = False
        if not moved:
            model._modules.pop(name)
            del module
            dropped = True
    gc.collect()
    torch.cuda.empty_cache()
    for name in ("hypernet", "ctx_encoder"):
        module = model._modules.get(name)
        if module is not None and still_on_cuda(module):
            raise RuntimeError(f"{name} still has CUDA parameters or buffers after release")
    return "deleted" if dropped else "moved_to_cpu"


def restore_compute_modules(model: Any) -> None:
    device = next(model.base_model.parameters()).device
    missing = [
        name for name in ("hypernet", "ctx_encoder") if model._modules.get(name) is None
    ]
    if missing:
        raise RuntimeError(f"cannot restore {missing}")
    for name in ("hypernet", "ctx_encoder"):
        model._modules[name].to(device)
    model._serving_loras = None
    model.reset()


def iter_adapted(
    model: Any, cloned: dict[str, dict[str, Any]]
) -> list[tuple[Any, Any, Any]]:
    from operator import attrgetter

    from ctx_to_lora.utils import get_layers

    layers = get_layers(model.base_model)
    found = []
    for layer_idx in list(model.hypernet.layer_indices):
        layer = layers[layer_idx]
        for name, mats in cloned.items():
            module = attrgetter(lora_module_path(name))(layer)
            found.append((module, mats["A"][:, layer_idx], mats["B"][:, layer_idx]))
    return found


def try_weight_merge(
    model: Any,
    cloned: dict[str, dict[str, Any]],
    generate_queries,
    reference: list[list[int]],
) -> dict[str, Any]:
    """Fold bf16 delta W and compare tokens. The reported D path does not use this."""
    import torch
    import torch.nn as nn

    scaling = float(model.peft_config.lora_alpha)
    touched: list[tuple[Any, Any, Any]] = []
    status = "not_applicable"
    detail = None
    try:
        for module, matrix_a, matrix_b in iter_adapted(model, cloned):
            delta = merged_weight_delta(matrix_a, matrix_b, scaling).to(
                dtype=module.weight.dtype
            )
            if tuple(delta.shape) != tuple(module.weight.shape):
                status = "shape_mismatch"
                detail = f"{tuple(delta.shape)} vs {tuple(module.weight.shape)}"
                break
            saved_weight = module.weight.detach().clone()
            saved_forward = module.forward
            module.weight.data.add_(delta)
            module.forward = nn.Linear.forward.__get__(module, type(module))
            touched.append((module, saved_weight, saved_forward))
        else:
            outputs = generate_queries()
            match = [row["token_ids"] for row in outputs] == reference
            status = "matched" if match else "divergent"
    except Exception as exc:
        status = "not_applicable"
        detail = f"{type(exc).__name__}: {exc}"
    finally:
        for module, saved_weight, saved_forward in touched:
            module.weight.data.copy_(saved_weight)
            module.forward = saved_forward
            if not torch.equal(module.weight.data, saved_weight):
                raise RuntimeError("weight merge check did not restore the base weight")
    result = {"merge_status": status}
    if detail:
        result["detail"] = detail
    return result


def load_plain(base_model: str, use_flash_attn: bool) -> dict[str, Any]:
    import torch

    from ctx_to_lora.model_loading import get_tokenizer
    from tool_selection.eval_partial_context import load_plain_gemma

    reset_peak(torch)
    started = time.perf_counter()
    model = load_plain_gemma(base_model, use_flash_attn)
    _sync(torch)
    load_seconds = time.perf_counter() - started
    tokenizer = get_tokenizer(base_model)
    stop_id, eos_ids = _stop_ids(tokenizer)
    return {
        "kind": "plain",
        "runner": None,
        "model": model,
        "tokenizer": tokenizer,
        "eos_ids": eos_ids,
        "stop_id": stop_id,
        "model_config": model.config,
        "load_seconds": load_seconds,
        "load_phase": memory_phase(
            "model_load", cuda_snapshot(torch), resident_modules(model, plain=True)
        ),
        "attention": str(getattr(model.config, "_attn_implementation", None)),
        "base_dtype": str(next(model.parameters()).dtype),
    }


def load_d2l(checkpoint: Path, seed: int, use_flash_attn: bool) -> dict[str, Any]:
    import torch

    from tool_selection.eval_adapter import AdapterRunner

    reset_peak(torch)
    started = time.perf_counter()
    runner = AdapterRunner(checkpoint, seed, use_flash_attn)
    _sync(torch)
    load_seconds = time.perf_counter() - started
    stop_id, eos_ids = _stop_ids(runner.tokenizer)
    model = runner.model
    return {
        "kind": "d2l",
        "runner": runner,
        "model": model,
        "tokenizer": runner.tokenizer,
        "eos_ids": eos_ids,
        "stop_id": stop_id,
        "model_config": runner.config,
        "load_seconds": load_seconds,
        "load_phase": memory_phase(
            "model_load", cuda_snapshot(torch), resident_modules(model, plain=False)
        ),
        "attention": str(getattr(model.config, "_attn_implementation", None)),
        "base_dtype": str(next(model.base_model.parameters()).dtype),
        "hypernet_dtype": str(next(model.hypernet.parameters()).dtype),
    }


def free_loaded(loaded: dict[str, Any] | None) -> None:
    import torch

    if not loaded:
        return
    loaded.pop("runner", None)
    loaded.pop("model", None)
    loaded.pop("tokenizer", None)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _generate_with(
    loaded: dict[str, Any], record: EvalRecord, config: str
) -> dict[str, Any]:
    model = loaded["model"]
    if config == "D":
        target = model.base_model
        generate = target.generate
        parameter_model = target
    elif config == "A":
        generate = model.generate
        parameter_model = model
    else:
        if config == "C":
            restore_single_lora_hook(model)
        generate = model.generate
        parameter_model = model

    def call(**kwargs: Any) -> Any:
        return generate(**kwargs)

    # constrained_generate reads the device from parameters. D must use the base model.
    holder = parameter_model if config in {"A", "D"} else model
    return constrained_generate(
        holder,
        loaded["tokenizer"],
        record,
        config,
        generate=call,
        eos_ids=loaded["eos_ids"],
        stop_id=loaded["stop_id"],
        model_config=loaded["model_config"],
    )


def serve_request(
    loaded: dict[str, Any],
    row: dict[str, Any],
    *,
    config: str,
    session: AdapterSession | None,
    seed: int,
    clear_cache: bool,
) -> dict[str, Any]:
    import torch

    record = record_from_workload(row) if "tools" in row else row
    if not isinstance(record, EvalRecord):
        raise TypeError("serving request is missing an EvalRecord")
    reseed(torch, seed)
    if clear_cache:
        torch.cuda.empty_cache()
    internalize_seconds = 0.0
    internalize_peak = None
    if config == "B":
        if session is None:
            raise RuntimeError("config B is missing its adapter session")
        # Window the internalize separately from the following generate.
        reset_peak(torch)
        _sync(torch)
        started = time.perf_counter()
        session.prepare(
            loaded["model"],
            catalog_fingerprint(record.tools),
            render_adapter_context(record.tools),
            reuse=False,
        )
        _sync(torch)
        internalize_seconds = time.perf_counter() - started
        internalize_peak = int(torch.cuda.max_memory_allocated())
    elif config in {"C", "D"}:
        if session is None or session.fingerprint != catalog_fingerprint(record.tools):
            raise RuntimeError(
                "serving loop changed catalogs without rebuilding the adapter"
            )
    reset_peak(torch)
    generated = _generate_with(loaded, record, config)
    generated["internalize_seconds"] = internalize_seconds
    generated["internalize_peak_allocated_bytes"] = internalize_peak
    generated["generate_peak_allocated_bytes"] = int(torch.cuda.max_memory_allocated())
    generated["total_seconds"] = internalize_seconds + generated["generate_seconds"]
    return generated


def _context_for(record: EvalRecord) -> str:
    return render_adapter_context(record.tools)


def run_agreement(
    loaded: dict[str, Any],
    datasets: dict[str, list[EvalRecord]],
    workload: list[dict[str, Any]],
    *,
    condition: str,
    sizes: list[int],
    limit: int | None,
    seed: int,
    checkpoint: Path,
    use_flash_attn: bool,
    run_dir: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    """B matches AdapterRunner.predict. C and retained D match B. Merge is diagnostic."""
    import torch

    rows: list[dict[str, Any]] = []
    saved: dict[tuple[str, int], dict[str, Any]] = {}

    def fail(message: str) -> None:
        write_jsonl(run_dir / "agreement.jsonl", rows)
        raise RuntimeError(message)

    runner = loaded["runner"]
    for filename in [file_for(condition, size) for size in sizes]:
        for record in limited(datasets[filename], limit):
            reference = runner.predict(record)
            session = AdapterSession()
            ours = serve_request(
                loaded,
                _agreement_row(record),
                config="B",
                session=session,
                seed=seed,
                clear_cache=True,
            )
            match = ours["raw_output"] == reference["raw_output"]
            row = {
                "check": "sequential_reference",
                "id": record.record_id,
                "match": match,
                "reference_raw_output": reference["raw_output"],
                "raw_output": ours["raw_output"],
                "token_ids": ours["token_ids"],
            }
            rows.append(row)
            saved[(record.file, record.index)] = ours
            if not match:
                fail(
                    f"config B diverged from AdapterRunner.predict on {record.record_id}: "
                    f"{ours['raw_output']!r} vs {reference['raw_output']!r}"
                )
            print(f"[agreement B {record.record_id}] match", flush=True)
    del runner

    changed = _fingerprint_pair(datasets, condition, sizes, limit)
    if changed is None:
        rows.append({"check": "fingerprint_change", "checked": False})
    else:
        first, second = changed
        session = AdapterSession()
        for record in (first, second):
            before = session.reset_count
            reseed(torch, seed)
            session.prepare(
                loaded["model"],
                catalog_fingerprint(record.tools),
                _context_for(record),
                reuse=True,
            )
            if record is second:
                changed_reset = session.reset_count > before
                if (
                    catalog_fingerprint(first.tools)
                    != catalog_fingerprint(second.tools)
                    and not changed_reset
                ):
                    fail("fingerprint change did not reset the adapter")
                if (
                    catalog_fingerprint(first.tools)
                    == catalog_fingerprint(second.tools)
                    and changed_reset
                ):
                    fail("identical fingerprint reset the adapter")
            generated = _generate_with(loaded, record, "C")
            expected = saved[(record.file, record.index)]["token_ids"]
            match = generated["token_ids"] == expected
            rows.append(
                {
                    "check": "fingerprint_change",
                    "id": record.record_id,
                    "match": match,
                    "reset_count": session.reset_count,
                    "token_ids": generated["token_ids"],
                }
            )
            if not match:
                fail(f"reused adapter diverged on {record.record_id}")

    merge_report: dict[str, Any] = {"merge_status": "not_checked"}
    for size in sizes:
        pair = _two_queries(workload, size)
        records = [record_from_workload(row) for row in pair]
        independent = loaded["runner"].predict_file(records, reuse=False)
        reused = loaded["runner"].predict_file(records, reuse=True)
        same = [(row["id"], row["predicted_tool"], row["raw_output"]) for row in independent] == [
            (row["id"], row["predicted_tool"], row["raw_output"]) for row in reused
        ]
        hits = [row["adapter_reused"] for row in reused]
        rows.append({"check": "evaluator_reuse", "catalog_size": size,
                     "match": same, "adapter_hits": sum(hits)})
        if not same or hits != [False, True] or reused[1]["internalize_seconds"] != 0:
            fail(f"official evaluator reuse diverged at size {size}")
        references = []
        session = AdapterSession()
        for row in pair:
            references.append(
                serve_request(
                    loaded,
                    row,
                    config="B",
                    session=session,
                    seed=seed,
                    clear_cache=False,
                )
            )
        reset_before = 0
        session = AdapterSession()
        for index, row in enumerate(pair):
            record = record_from_workload(row)
            # Same seed point as config B: before internalize on the first query,
            # and before generate on a reused adapter.
            reseed(torch, seed)
            action = session.prepare(
                loaded["model"],
                row["catalog_fingerprint"],
                render_adapter_context(record.tools),
                reuse=True,
            )
            resets_between = session.reset_count - reset_before
            if index == 1 and action != "reuse":
                fail("second identical catalog did not reuse the adapter")
            if index == 1 and resets_between != 0:
                fail("shared catalog caused the session to discard its adapter")
            reset_before = session.reset_count
            generated = _generate_with(loaded, record, "C")
            match = generated["token_ids"] == references[index]["token_ids"]
            rows.append(
                {
                    "check": "reuse",
                    "config": "C",
                    "catalog_size": size,
                    "request_index": index,
                    "match": match,
                    "reset_count_between": resets_between,
                    "token_ids": generated["token_ids"],
                }
            )
            if not match:
                fail(f"config C diverged at size {size} query {index}")

        if loaded["model"]._modules.get("hypernet") is None:
            loaded = _reload_d2l(loaded, checkpoint, seed, use_flash_attn)
        session = AdapterSession()
        record0 = record_from_workload(pair[0])
        session.prepare(
            loaded["model"],
            pair[0]["catalog_fingerprint"],
            render_adapter_context(record0.tools),
            reuse=True,
        )
        cloned = combined_adapter(loaded["model"])
        if size == sizes[0]:

            def generate_merged() -> list[dict[str, Any]]:
                # Folded weights are read by Linear.forward. The prompt stays the
                # adapter prompt; this is not config A's full catalog.
                outputs = []
                for row in pair:
                    reseed(torch, seed)
                    outputs.append(
                        constrained_generate(
                            loaded["model"].base_model,
                            loaded["tokenizer"],
                            record_from_workload(row),
                            "B",
                            generate=loaded["model"].base_model.generate,
                            eos_ids=loaded["eos_ids"],
                            stop_id=loaded["stop_id"],
                            model_config=loaded["model_config"],
                        )
                    )
                return outputs

            merge_report = try_weight_merge(
                loaded["model"],
                cloned,
                generate_merged,
                [item["token_ids"] for item in references],
            )
            rows.append({"check": "weight_merge", "catalog_size": size, **merge_report})
            print(f"[agreement merge] {merge_report['merge_status']}", flush=True)

        install_retained_hook(loaded["model"], cloned)
        release = release_serving_modules(loaded["model"])
        resident = resident_modules(loaded["model"], plain=False)
        if "hypernet" in resident or "ctx_encoder" in resident:
            fail(f"isolated serving left {resident} on CUDA")
        for index, row in enumerate(pair):
            reseed(torch, seed)
            generated = _generate_with(loaded, record_from_workload(row), "D")
            match = generated["token_ids"] == references[index]["token_ids"]
            rows.append(
                {
                    "check": "retained_hook",
                    "config": "D",
                    "catalog_size": size,
                    "request_index": index,
                    "match": match,
                    "release": release,
                    "token_ids": generated["token_ids"],
                    "resident_modules": resident_modules(loaded["model"], plain=False),
                }
            )
            if not match:
                fail(f"retained adapter diverged at size {size} query {index}")
        del cloned
        try:
            restore_compute_modules(loaded["model"])
        except RuntimeError:
            loaded = _reload_d2l(loaded, checkpoint, seed, use_flash_attn)
        print(f"[agreement D size {size}] match release={release}", flush=True)
    return rows, merge_report, loaded


def _reload_d2l(
    loaded: dict[str, Any], checkpoint: Path, seed: int, use_flash_attn: bool
) -> dict[str, Any]:
    free_loaded(loaded)
    return load_d2l(checkpoint, seed, use_flash_attn)


def _agreement_row(record: EvalRecord) -> dict[str, Any]:
    return {
        "file": record.file,
        "query_index": record.index,
        "query": record.query,
        "tools": list(record.tools),
        "catalog_fingerprint": catalog_fingerprint(record.tools),
    }


def _fingerprint_pair(
    datasets: dict[str, list[EvalRecord]],
    condition: str,
    sizes: list[int],
    limit: int | None,
) -> tuple[EvalRecord, EvalRecord] | None:
    records = []
    for size in sizes:
        records.extend(limited(datasets[file_for(condition, size)], limit))
    for index, first in enumerate(records):
        first_id = catalog_fingerprint(first.tools)
        for second in records[index + 1 :]:
            if catalog_fingerprint(second.tools) != first_id:
                return first, second
    return None


def _two_queries(workload: list[dict[str, Any]], size: int) -> list[dict[str, Any]]:
    chosen = []
    seen = set()
    for row in workload:
        if row["catalog_size"] != size or row["query"] in seen:
            continue
        seen.add(row["query"])
        chosen.append(row)
        if len(chosen) == 2:
            return chosen
    raise ValueError(
        f"size {size} needs two distinct queries for the reuse check; raise --limit above 1"
    )


def prepare_shared_adapter(
    loaded: dict[str, Any], row: dict[str, Any], config: str
) -> dict[str, Any]:
    """One internalize for C, or internalize plus GPU release for D."""
    import torch

    record = record_from_workload(row)
    session = AdapterSession()
    loaded["model"].reset()
    reset_peak(torch)
    _sync(torch)
    started = time.perf_counter()
    session.prepare(
        loaded["model"],
        row["catalog_fingerprint"],
        render_adapter_context(record.tools),
        reuse=True,
    )
    _sync(torch)
    internalize_seconds = time.perf_counter() - started
    internalize_peak = int(torch.cuda.max_memory_allocated())
    handoff_seconds = 0.0
    handoff_peak = None
    stored = None
    rank = None
    release = "resident"
    if config == "D":
        _sync(torch)
        reset_peak(torch)
        started = time.perf_counter()
        cloned = combined_adapter(loaded["model"])
        stored = stored_adapter_bytes(cloned)
        rank = combined_rank(cloned)
        install_retained_hook(loaded["model"], cloned)
        release = release_serving_modules(loaded["model"])
        _sync(torch)
        handoff_seconds = time.perf_counter() - started
        handoff_peak = int(torch.cuda.max_memory_allocated())
    elif config == "C":
        _require_one_chunk(loaded["model"])
    resident = resident_modules(loaded["model"], plain=False)
    if config == "D" and ("hypernet" in resident or "ctx_encoder" in resident):
        raise RuntimeError(f"config D serving still has {resident}")
    reset_peak(torch)
    return {
        "session": session,
        "adapter_generation_seconds": internalize_seconds,
        "adapter_generation_peak_allocated_bytes": internalize_peak,
        "handoff_seconds": handoff_seconds,
        "handoff_peak_allocated_bytes": handoff_peak,
        "one_time_seconds": internalize_seconds + handoff_seconds,
        "stored_adapter_bytes": stored,
        "combined_rank": rank,
        "release": release,
        "resident_serving_allocated_bytes": int(torch.cuda.memory_allocated()),
        "resident_modules": resident,
    }


def run_trial(
    loaded: dict[str, Any],
    rows: list[dict[str, Any]],
    *,
    config: str,
    seed: int,
    warmup: int,
    trial: int,
) -> dict[str, Any]:
    import torch

    fingerprints = {row["catalog_fingerprint"] for row in rows}
    if len(fingerprints) != 1:
        raise RuntimeError("a serving trial mixed catalogs")
    plain = config == "A"
    setup = {
        "adapter_generation_seconds": None,
        "adapter_generation_peak_allocated_bytes": None,
        "handoff_seconds": 0.0,
        "handoff_peak_allocated_bytes": None,
        "one_time_seconds": 0.0,
        "stored_adapter_bytes": None,
        "combined_rank": None,
        "release": "not_applicable" if plain else "regenerate_each_request",
        "resident_modules": resident_modules(loaded["model"], plain=plain),
        "session": None,
    }
    if config in {"C", "D"}:
        if config == "D" and loaded["model"]._modules.get("hypernet") is None:
            raise RuntimeError("config D trial started without a hypernetwork")
        setup.update(prepare_shared_adapter(loaded, rows[0], config))
    elif config == "B":
        setup["session"] = AdapterSession()
    resident_before = setup.get("resident_serving_allocated_bytes")
    if resident_before is None:
        resident_before = int(torch.cuda.memory_allocated())
        setup["resident_serving_allocated_bytes"] = resident_before
    warmup_rows = rows[:warmup]
    timed_rows = []
    for index, row in enumerate(warmup_rows):
        generated = serve_request(
            loaded,
            row,
            config=config,
            session=setup.get("session"),
            seed=seed,
            clear_cache=False,
        )
        timed_rows.append(
            _request_record(
                row, generated, config, trial, warmup=True, loop_elapsed=None
            )
        )
        print(f"[{config} trial {trial} warmup {index + 1}/{warmup}]", flush=True)
    reset_peak(torch)
    _sync(torch)
    loop_start = time.perf_counter()
    for index, row in enumerate(rows):
        generated = serve_request(
            loaded,
            row,
            config=config,
            session=setup.get("session"),
            seed=seed,
            clear_cache=False,
        )
        loop_elapsed = time.perf_counter() - loop_start
        timed_rows.append(
            _request_record(
                row, generated, config, trial, warmup=False, loop_elapsed=loop_elapsed
            )
        )
        if index == 0 or index + 1 == len(rows) or (index + 1) % 10 == 0:
            print(
                f"[{config} size {row['catalog_size']} trial {trial} {index + 1}/{len(rows)}]",
                flush=True,
            )
    _sync(torch)
    return {
        "trial": trial,
        "catalog_size": rows[0]["catalog_size"],
        "one_time_seconds": setup["one_time_seconds"],
        "adapter_generation_seconds": setup["adapter_generation_seconds"],
        "adapter_generation_peak_allocated_bytes": setup[
            "adapter_generation_peak_allocated_bytes"
        ],
        "handoff_seconds": setup["handoff_seconds"],
        "handoff_peak_allocated_bytes": setup["handoff_peak_allocated_bytes"],
        "stored_adapter_bytes": setup["stored_adapter_bytes"],
        "combined_rank": setup["combined_rank"],
        "release": setup["release"],
        "resident_serving_allocated_bytes": setup["resident_serving_allocated_bytes"],
        "resident_modules": setup["resident_modules"],
        "rows": timed_rows,
    }


def _request_record(
    row: dict[str, Any],
    generated: dict[str, Any],
    config: str,
    trial: int,
    *,
    warmup: bool,
    loop_elapsed: float | None,
) -> dict[str, Any]:
    recorded = {
        **serving_flags(config),
        "trial": trial,
        "warmup": warmup,
        "catalog_size": row["catalog_size"],
        "condition": row["condition"],
        "file": row["file"],
        "catalog_index": row["catalog_index"],
        "catalog_fingerprint": row["catalog_fingerprint"],
        "query_index": row["query_index"],
        "request_index": row["request_index"],
        "query": row["query"],
        "loop_elapsed_seconds": loop_elapsed,
        **generated,
    }
    return recorded


def prefix_metrics(trial: dict[str, Any], count: int) -> dict[str, Any]:
    if count < 1:
        raise ValueError("prefix count must be positive")
    timed = [row for row in trial["rows"] if not row["warmup"]][:count]
    if len(timed) != count:
        raise RuntimeError(f"trial produced {len(timed)} timed rows, expected {count}")
    totals = [row["total_seconds"] for row in timed]
    one_time = float(trial["one_time_seconds"])
    elapsed = float(timed[-1]["loop_elapsed_seconds"])
    warm_median = float(statistics.median(totals))
    adapter_seconds = trial["adapter_generation_seconds"]
    adapter_peak = trial["adapter_generation_peak_allocated_bytes"]
    if timed[0]["config"] == "B":
        adapter_seconds = statistics.median(row["internalize_seconds"] for row in timed)
        adapter_peak = max(row["internalize_peak_allocated_bytes"] for row in timed)
    return {
        "request_count": count,
        "warm_median_total": warm_median,
        "elapsed_seconds": elapsed,
        "throughput_requests_per_second": count / elapsed if elapsed else None,
        "one_time_seconds": one_time,
        "amortized_seconds": amortized_seconds(one_time, warm_median, count),
        "ttft_seconds": _stats(
            [row["ttft_seconds"] for row in timed if row["ttft_seconds"] is not None]
        ),
        "tpot_seconds": _stats(
            [row["tpot_seconds"] for row in timed if row["tpot_seconds"] is not None]
        ),
        "total_seconds": _stats(totals),
        "adapter_generation_seconds": adapter_seconds,
        "adapter_generation_peak_allocated_bytes": adapter_peak,
        "handoff_seconds": trial["handoff_seconds"],
        "handoff_peak_allocated_bytes": trial["handoff_peak_allocated_bytes"],
        "stored_adapter_bytes": trial["stored_adapter_bytes"],
        "resident_serving_allocated_bytes": trial["resident_serving_allocated_bytes"],
        "serving_peak_allocated_bytes": max(row["generate_peak_allocated_bytes"] for row in timed),
        "resident_modules": trial["resident_modules"],
        "combined_rank": trial["combined_rank"],
        "release": trial["release"],
    }


def summarize_config(
    trials: list[dict[str, Any]], request_counts: list[int]
) -> dict[str, Any]:
    by_count: dict[str, Any] = {}
    for count in request_counts:
        metrics = [prefix_metrics(trial, count) for trial in trials]
        summary = {
            "request_count": count,
            "trials": len(metrics),
            "warm_median_total": aggregate_numbers(
                [item["warm_median_total"] for item in metrics]
            ),
            "one_time_seconds": aggregate_numbers(
                [item["one_time_seconds"] for item in metrics]
            ),
            "elapsed_seconds": aggregate_numbers(
                [item["elapsed_seconds"] for item in metrics]
            ),
            "amortized_seconds": aggregate_numbers(
                [item["amortized_seconds"] for item in metrics]
            ),
            "throughput_requests_per_second": aggregate_numbers(
                [item["throughput_requests_per_second"] for item in metrics]
            ),
            "serving_peak_allocated_bytes_max": max(
                item["serving_peak_allocated_bytes"] for item in metrics
            ),
            "resident_serving_allocated_bytes": metrics[-1][
                "resident_serving_allocated_bytes"
            ],
            "resident_modules": metrics[-1]["resident_modules"],
            "adapter_generation_seconds": aggregate_numbers(
                [
                    item["adapter_generation_seconds"]
                    for item in metrics
                    if item["adapter_generation_seconds"] is not None
                ]
            ),
            "adapter_generation_peak_allocated_bytes_max": max(
                (
                    item["adapter_generation_peak_allocated_bytes"]
                    for item in metrics
                    if item["adapter_generation_peak_allocated_bytes"] is not None
                ),
                default=None,
            ),
            "handoff_seconds": aggregate_numbers([item["handoff_seconds"] for item in metrics]),
            "handoff_peak_allocated_bytes_max": max(
                (item["handoff_peak_allocated_bytes"] for item in metrics
                 if item["handoff_peak_allocated_bytes"] is not None), default=None
            ),
            "ttft_p50_seconds": aggregate_numbers(
                [item["ttft_seconds"]["p50"] for item in metrics if item["ttft_seconds"]["p50"] is not None]
            ),
            "tpot_p50_seconds": aggregate_numbers(
                [item["tpot_seconds"]["p50"] for item in metrics if item["tpot_seconds"]["p50"] is not None]
            ),
            "stored_adapter_bytes": metrics[-1]["stored_adapter_bytes"],
            "combined_rank": metrics[-1]["combined_rank"],
            "release": metrics[-1]["release"],
            "break_even_requests": None,
            "break_even_reason": None,
        }
        by_count[str(count)] = summary
    return by_count


def ensure_d2l_ready(
    loaded: dict[str, Any], checkpoint: Path, seed: int, use_flash_attn: bool
) -> dict[str, Any]:
    model = loaded.get("model")
    missing = (
        model is None
        or model._modules.get("hypernet") is None
        or model._modules.get("ctx_encoder") is None
    )
    if missing:
        free_loaded(loaded)
        return load_d2l(checkpoint, seed, use_flash_attn)
    if not still_on_cuda(model.hypernet) or not still_on_cuda(model.ctx_encoder):
        try:
            restore_compute_modules(model)
        except RuntimeError:
            free_loaded(loaded)
            return load_d2l(checkpoint, seed, use_flash_attn)
    elif getattr(model, "_serving_loras", None) is not None:
        model._serving_loras = None
        model.reset()
    return loaded


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field) for field in fields})


CSV_FIELDS = [
    "config",
    "execution_mode",
    "prefix_caching",
    "batch_size",
    "workload_kind",
    "accuracy_reportable",
    "warmup",
    "trial",
    "condition",
    "catalog_size",
    "file",
    "catalog_index",
    "catalog_fingerprint",
    "query_index",
    "request_index",
    "prompt_tokens",
    "output_tokens",
    "ttft_seconds",
    "tpot_seconds",
    "generate_seconds",
    "internalize_seconds",
    "total_seconds",
    "loop_elapsed_seconds",
    "kv_cache_bytes_theoretical",
    "raw_output",
]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--experiment-id", default="adapter_reuse")
    parser.add_argument(
        "--output-root", type=Path, default=Path("tool_selection/results")
    )
    parser.add_argument("--condition", default="random_anonymous", choices=CONDITIONS)
    parser.add_argument("--sizes", nargs="+", type=int, default=list(CATALOG_SIZES))
    parser.add_argument(
        "--requests", nargs="+", type=int, default=list(DEFAULT_REQUESTS)
    )
    parser.add_argument("--include-1000", action="store_true")
    parser.add_argument(
        "--limit", type=int, default=None, help="first N records per file"
    )
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--seed", type=int, default=5470)
    parser.add_argument("--no-flash-attn", action="store_true")
    parser.add_argument("--tag", default=None)
    args = parser.parse_args(argv)
    if args.trials < 1:
        parser.error("--trials must be positive")
    if args.warmup < 0:
        parser.error("--warmup cannot be negative")
    if any(count < 1 for count in args.requests):
        parser.error("request counts must be positive")
    if any(size not in CATALOG_SIZES for size in args.sizes):
        parser.error(f"sizes must be chosen from {CATALOG_SIZES}")
    counts = set(args.requests)
    if args.include_1000:
        counts.add(1000)
    args.requests = sorted(counts)
    return args


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    import torch
    import transformers

    if not torch.cuda.is_available():
        raise RuntimeError("the adapter-reuse benchmark must run on a GPU")
    if not args.checkpoint.is_file():
        raise FileNotFoundError(args.checkpoint)

    datasets = {name: load_eval_file(args.data_dir, name) for name in EVAL_FILES}
    repetition = scan_catalogs(datasets)
    workload = build_workload(
        datasets,
        condition=args.condition,
        sizes=args.sizes,
        request_counts=args.requests,
        limit=args.limit,
    )
    digest = workload_hash(workload)
    meta = checkpoint_metadata(args.checkpoint)
    use_flash = not args.no_flash_attn
    root = Path(__file__).resolve().parents[1]
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    tag = args.tag or args.checkpoint.parent.name
    if args.limit is not None:
        tag = f"{tag}_limit{args.limit}"
    run_dir = args.output_root / args.experiment_id / f"{timestamp}_{tag}"
    run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / "catalog_repetition.json").write_text(
        json.dumps(repetition, indent=2) + "\n"
    )
    write_jsonl(run_dir / "workload.jsonl", workload)

    manifest = {
        "experiment_id": args.experiment_id,
        "stack_note": STACK_NOTE,
        "memory_note": MEMORY_NOTE,
        "accuracy_note": ACCURACY_NOTE,
        "execution_mode": "sequential_requests",
        "prefix_caching": False,
        "batch_size": 1,
        "configs": list(CONFIGS),
        "condition": args.condition,
        "sizes": args.sizes,
        "request_counts": args.requests,
        "request_counts_are_prefixes": True,
        "warmup": args.warmup,
        "trials": args.trials,
        "seed": args.seed,
        "limit": args.limit,
        "workload_sha256": digest,
        "workload_kind": "synthetic_fixed_catalog",
        "accuracy_reportable": False,
        "checkpoint": str(args.checkpoint),
        **meta,
        "command": " ".join(sys.argv if argv is None else argv),
        "git_commit": _git(root, "rev-parse", "HEAD"),
        "git_dirty": bool(_git(root, "status", "--porcelain")),
        "data_sha256": load_checksums(),
        "python": sys.version,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "gpu": torch.cuda.get_device_name(0),
        "gpu_total_memory_bytes": torch.cuda.get_device_properties(0).total_memory,
        "platform": platform.platform(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    print("[agreement] loading D2L", flush=True)
    loaded = load_d2l(args.checkpoint, args.seed, use_flash)
    agreement_rows, merge_report, loaded = run_agreement(
        loaded,
        datasets,
        workload,
        condition=args.condition,
        sizes=args.sizes,
        limit=args.limit,
        seed=args.seed,
        checkpoint=args.checkpoint,
        use_flash_attn=use_flash,
        run_dir=run_dir,
    )
    write_jsonl(run_dir / "agreement.jsonl", agreement_rows)
    free_loaded(loaded)
    loaded = None

    prediction_rows: list[dict[str, Any]] = []
    per_config: dict[str, Any] = {}
    loads = {}
    for config in CONFIGS:
        print(f"[load {config}]", flush=True)
        if config == "A":
            loaded = load_plain(meta["base_model"], use_flash)
        else:
            loaded = load_d2l(args.checkpoint, args.seed, use_flash)
        loads[config] = {
            "model_load_seconds": loaded["load_seconds"],
            "load_phase": loaded["load_phase"],
            "attention": loaded["attention"],
            "base_dtype": loaded["base_dtype"],
            "hypernet_dtype": loaded.get("hypernet_dtype"),
        }
        config_summary: dict[str, Any] = {}
        reloads = 0
        for size in args.sizes:
            size_rows = prefix_requests(workload, size, max(args.requests))
            trials = []
            for trial in range(args.trials):
                if config in {"C", "D"}:
                    replacement = ensure_d2l_ready(
                        loaded, args.checkpoint, args.seed, use_flash
                    )
                    if replacement is not loaded:
                        reloads += 1
                        loaded = replacement
                trial_result = run_trial(
                    loaded,
                    size_rows,
                    config=config,
                    seed=args.seed,
                    warmup=args.warmup,
                    trial=trial,
                )
                trials.append(trial_result)
                prediction_rows.extend(trial_result["rows"])
                write_jsonl(
                    run_dir / f"predictions_{config}_size{size}_trial{trial}.jsonl",
                    trial_result["rows"],
                )
            counted = summarize_config(trials, args.requests)
            config_summary[str(size)] = counted
        per_config[config] = {
            "model_load_seconds": loads[config]["model_load_seconds"],
            "load_phase": loads[config]["load_phase"],
            "attention": loads[config]["attention"],
            "base_dtype": loads[config]["base_dtype"],
            "hypernet_dtype": loads[config]["hypernet_dtype"],
            "checkpoint_reloads": reloads,
            "by_size": config_summary,
        }
        free_loaded(loaded)
        loaded = None

    baseline_by_size = per_config["A"]["by_size"]
    for config in ("B", "C", "D"):
        for size, counted in per_config[config]["by_size"].items():
            baseline_counts = {
                int(count): values for count, values in baseline_by_size[size].items()
            }
            for count, summary in counted.items():
                n, reason = break_even_requests(
                    summary["one_time_seconds"]["mean"],
                    summary["warm_median_total"]["mean"],
                    baseline_counts[int(count)]["warm_median_total"]["mean"],
                )
                summary["break_even_requests"] = n
                summary["break_even_reason"] = reason

    if accuracy_summary(prediction_rows) is not None:
        raise RuntimeError("synthetic serving rows were treated as accuracy")
    summary = {
        "experiment_id": args.experiment_id,
        "workload_kind": "synthetic_fixed_catalog",
        "accuracy_reportable": False,
        "accuracy": None,
        "accuracy_note": ACCURACY_NOTE,
        "stack_note": STACK_NOTE,
        "memory_note": MEMORY_NOTE,
        "execution_mode": "sequential_requests",
        "prefix_caching": False,
        "batch_size": 1,
        "merge": merge_report,
        "workload_sha256": digest,
        "per_config": per_config,
        "finished_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    manifest["merge"] = merge_report
    manifest["finished_at_utc"] = summary["finished_at_utc"]
    manifest["attention_by_config"] = {
        config: loads[config]["attention"] for config in loads
    }
    manifest["base_dtype_by_config"] = {
        config: loads[config]["base_dtype"] for config in loads
    }
    manifest["hypernet_dtype_by_config"] = {
        config: loads[config]["hypernet_dtype"] for config in loads
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    write_csv(run_dir / "requests.csv", prediction_rows, CSV_FIELDS)
    for size in args.sizes:
        write_csv(
            run_dir / "by_size" / f"size{size}.csv",
            [row for row in prediction_rows if row["catalog_size"] == size],
            CSV_FIELDS,
        )
    print(f"Results: {run_dir}", flush=True)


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
