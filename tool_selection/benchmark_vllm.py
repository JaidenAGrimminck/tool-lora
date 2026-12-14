"""vLLM serving benchmark: D2L adapter (query-only) vs. full catalog in context.

Measures TTFT and TPOT under vLLM's real serving engine (PagedAttention +
continuous batching), across catalog sizes, on the same model.

Latency depends on the adapter's SHAPE (rank + target modules), not its values,
so this attaches a shape-correct rank-8 down_proj LoRA for the D2L condition. The
numbers are the D2L serving latency; accuracy comes from the HF eval, not here.

    python -u -m tool_selection.benchmark_vllm \
        --model google/gemma-2-2b-it \
        --data-dir $PSCRATCH/tool-lora-data/eval \
        --sizes 4 8 16 24 --num-prompts 32

Smoke test first:
    python -u -m tool_selection.benchmark_vllm --data-dir $PSCRATCH/tool-lora-data/eval \
        --sizes 4 --num-prompts 2

VALIDATE ON-NODE: (1) vLLM loads a Gemma-2 LoRA, (2) RequestOutput.metrics is
populated (TTFT/TPOT). If metrics come back None, bump vLLM or set the env
flag noted below; the script falls back to total-latency-only and warns.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import time
from pathlib import Path

from tool_selection.adapter_prompts import render_adapter_prompt
from tool_selection.jamal_data import load_eval_file
from tool_selection.setup1_prompt_catalog import render_prompt

CONDITION = "hard_named"  # which eval files to draw catalogs/queries from


def build_latency_lora(model: str, rank: int, out_dir: Path) -> Path:
    """Write a shape-correct rank-`rank` down_proj LoRA PEFT adapter (zero-init B).

    Identical shape to the hypernetwork's generated adapter, so serving latency
    matches. Values are zero (B), which does not affect latency.
    """
    if (out_dir / "adapter_config.json").is_file():
        return out_dir
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM

    base = AutoModelForCausalLM.from_pretrained(model, torch_dtype=torch.bfloat16)
    cfg = LoraConfig(r=rank, lora_alpha=rank, target_modules=["down_proj"], task_type="CAUSAL_LM")
    peft_model = get_peft_model(base, cfg)
    out_dir.mkdir(parents=True, exist_ok=True)
    peft_model.save_pretrained(str(out_dir))
    del peft_model, base
    print(f"wrote shape-correct LoRA (r={rank}, down_proj) to {out_dir}", flush=True)
    return out_dir


def eval_file(condition: str, size: int) -> str:
    return f"{condition}_{size}_tools.jsonl"


def collect_prompts(data_dir: Path, tokenizer, size: int, num: int):
    """Return (incontext_prompts, queryonly_prompts) as chat-templated strings."""
    records = load_eval_file(data_dir, eval_file(CONDITION, size))[:num]
    incontext, queryonly = [], []
    for r in records:
        ic = [{"role": "user", "content": render_prompt(r)}]
        qo = [{"role": "system", "content": ""},
              {"role": "user", "content": render_adapter_prompt(r.tool_names, r.query)}]
        incontext.append(tokenizer.apply_chat_template(ic, add_generation_prompt=True, tokenize=False))
        queryonly.append(tokenizer.apply_chat_template(qo, add_generation_prompt=True, tokenize=False))
    return incontext, queryonly


def request_latencies(outputs) -> list[dict[str, float | None]]:
    """Pull TTFT/TPOT from vLLM RequestOutput.metrics; None if unavailable."""
    rows = []
    for o in outputs:
        m = getattr(o, "metrics", None)
        n_out = len(o.outputs[0].token_ids) if o.outputs else 0
        if m is None or m.first_token_time is None:
            rows.append({"ttft_ms": None, "tpot_ms": None, "n_out": n_out})
            continue
        ttft = (m.first_token_time - m.arrival_time) * 1000
        tpot = ((m.last_token_time - m.first_token_time) / (n_out - 1) * 1000) if n_out > 1 else None
        rows.append({"ttft_ms": ttft, "tpot_ms": tpot, "n_out": n_out})
    return rows


def med(values):
    clean = [v for v in values if v is not None]
    return round(statistics.median(clean), 2) if clean else None


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--model", default="google/gemma-2-2b-it")
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--sizes", nargs="+", type=int, default=[4, 8, 16, 24])
    p.add_argument("--num-prompts", type=int, default=32, help="prompts per size per condition")
    p.add_argument("--rank", type=int, default=8, help="LoRA rank (match the D2L adapter)")
    p.add_argument("--max-new-tokens", type=int, default=16)
    p.add_argument("--max-model-len", type=int, default=8192)
    p.add_argument("--lora-dir", type=Path, default=Path("tool_selection/results/vllm/latency_lora"))
    p.add_argument("--out", type=Path, default=Path("tool_selection/results/vllm/vllm_serving.csv"))
    args = p.parse_args()

    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    from ctx_to_lora.model_loading import get_tokenizer

    # Repo tokenizer loads the custom chat template that supports the (empty) system
    # turn, matching the HF eval prompt format exactly. The stock Gemma template rejects it.
    tokenizer = get_tokenizer(args.model)
    lora_path = build_latency_lora(args.model, args.rank, args.lora_dir)

    print("Loading vLLM engine (enable_lora=True)...", flush=True)
    llm = LLM(model=args.model, enable_lora=True, max_lora_rank=max(16, args.rank),
              max_model_len=args.max_model_len, enforce_eager=False)
    sp = SamplingParams(temperature=0.0, max_tokens=args.max_new_tokens, ignore_eos=True)
    lora_req = LoRARequest("d2l_latency", 1, str(lora_path))

    # Warm up CUDA graphs + LoRA kernels so the first measured size isn't inflated.
    warm_ic, warm_qo = collect_prompts(args.data_dir, tokenizer, args.sizes[0], min(2, args.num_prompts))
    llm.generate(warm_ic, sp)
    llm.generate(warm_qo, sp, lora_request=lora_req)
    print("warmup done", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    results = []
    warned = False
    for size in args.sizes:
        incontext, queryonly = collect_prompts(args.data_dir, tokenizer, size, args.num_prompts)

        t0 = time.perf_counter()
        ic_out = llm.generate(incontext, sp)
        ic_wall = (time.perf_counter() - t0) / max(len(ic_out), 1)

        t0 = time.perf_counter()
        qo_out = llm.generate(queryonly, sp, lora_request=lora_req)
        qo_wall = (time.perf_counter() - t0) / max(len(qo_out), 1)

        ic = request_latencies(ic_out)
        qo = request_latencies(qo_out)
        if not warned and all(r["ttft_ms"] is None for r in ic):
            print("WARNING: RequestOutput.metrics unavailable; reporting per-request wall time only.", flush=True)
            warned = True

        row = {
            "size": size,
            "incontext_ttft_ms": med([r["ttft_ms"] for r in ic]),
            "incontext_tpot_ms": med([r["tpot_ms"] for r in ic]),
            "incontext_wall_ms_per_req": round(ic_wall * 1000, 2),
            "d2l_ttft_ms": med([r["ttft_ms"] for r in qo]),
            "d2l_tpot_ms": med([r["tpot_ms"] for r in qo]),
            "d2l_wall_ms_per_req": round(qo_wall * 1000, 2),
        }
        results.append(row)
        print(f"[size {size}] in-context TTFT={row['incontext_ttft_ms']} "
              f"D2L TTFT={row['d2l_ttft_ms']} (ms)", flush=True)

    with args.out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        w.writeheader()
        w.writerows(results)
    (args.out.parent / "vllm_meta.json").write_text(json.dumps({
        "model": args.model, "rank": args.rank, "num_prompts": args.num_prompts,
        "condition": CONDITION, "vllm_note": "latency uses shape-correct LoRA; accuracy from HF eval",
    }, indent=2) + "\n")

    print(f"\n{'size':>6}{'inctx_ttft':>12}{'d2l_ttft':>10}{'inctx_wall':>12}{'d2l_wall':>10}  (ms)")
    for r in results:
        print(f"{r['size']:>6}{str(r['incontext_ttft_ms']):>12}{str(r['d2l_ttft_ms']):>10}"
              f"{r['incontext_wall_ms_per_req']:>12}{r['d2l_wall_ms_per_req']:>10}")
    if all(r["incontext_ttft_ms"] is None for r in results):
        print("\n(TTFT is None -> set VLLM_USE_V1=0 to get per-request metrics; "
              "wall-ms-per-req columns are still valid.)")
    print(f"\nResults: {args.out}")


if __name__ == "__main__":
    main()
