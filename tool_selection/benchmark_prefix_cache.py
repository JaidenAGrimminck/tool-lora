"""Config E: sequential vLLM timing control, with prefix caching on or off."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from tool_selection.benchmark_adapter_reuse import record_from_workload, user_content
from tool_selection.jamal_data import sha256_file
from tool_selection.partial_context_prompts import CHAT_TEMPLATE_KWARGS, chat_messages
from tool_selection.setup1_prompt_catalog import _stats


def running_inside_d2l_venv(prefix: Path, repo_root: Path) -> bool:
    return prefix.resolve() == (repo_root / ".venv").resolve()


def timed_requests(engine, requests, *, cache_enabled: bool) -> list[dict]:
    def generate(prompt, params):
        [output] = engine.generate([prompt], params, use_tqdm=False)
        return output

    _, prompt, params = requests[0]
    generate(prompt, params)
    if cache_enabled and not engine.reset_prefix_cache():
        raise RuntimeError("vLLM could not clear the prefix cache after warmup")

    recorded = []
    for row, prompt, params in requests:
        started = time.perf_counter()
        output = generate(prompt, params)
        latency = time.perf_counter() - started
        [completion] = output.outputs
        cached = output.num_cached_tokens
        if cached is None and not cache_enabled:
            cached = 0
        if (output.prompt_token_ids != prompt["prompt_token_ids"]
            or cached is None or not 0 <= cached <= len(output.prompt_token_ids)
            or (not cache_enabled and cached)):
            raise RuntimeError("vLLM returned unexpected prompt tokens or cache accounting")
        recorded.append({
            "catalog_fingerprint": row["catalog_fingerprint"],
            "catalog_size": row["catalog_size"],
            "request_index": row["request_index"],
            "latency_seconds": latency,
            "prompt_tokens": len(output.prompt_token_ids),
            "output_tokens": len(completion.token_ids),
            "cached_prompt_tokens": cached,
            "raw_output": completion.text,
        })
    return recorded


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workload", type=Path, required=True)
    parser.add_argument("--model", default="google/gemma-2-2b-it")
    parser.add_argument("--seed", type=int, default=5470)
    parser.add_argument("--max-tokens", type=int, help="override Config A's per-catalog token cap")
    parser.add_argument("--prefix-cache", choices=("on", "off"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.max_tokens is not None and args.max_tokens < 1:
        parser.error("--max-tokens must be positive")
    if args.output.exists():
        parser.error(f"refusing to overwrite {args.output}")

    repo_root = Path(__file__).resolve().parents[1]
    if running_inside_d2l_venv(Path(sys.prefix), repo_root):
        print("use a separate vLLM environment, not the D2L .venv", file=sys.stderr)
        return 2
    try:
        import vllm
    except ImportError:
        print("vllm is not installed; config E was not run", file=sys.stderr)
        return 3
    from transformers import AutoTokenizer

    rows = [json.loads(line) for line in args.workload.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        parser.error(f"{args.workload} has no requests")
    tokenizer = AutoTokenizer.from_pretrained(args.model, add_bos_tokens=False, add_eos_tokens=False)
    template = repo_root / "chat_templates" / f"{args.model}.jinja"
    if not template.is_file():
        parser.error(f"Config A chat template missing: {template}")
    # Match ctx_to_lora.model_loading.get_tokenizer without loading D2L dependencies.
    tokenizer.chat_template = template.read_text(encoding="utf-8").replace("    ", "").replace("\n", "")
    stop_id = tokenizer.convert_tokens_to_ids("<end_of_turn>")
    if stop_id is None or stop_id == tokenizer.unk_token_id:
        parser.error("tokenizer has no <end_of_turn> token")
    requests = []
    for row in rows:
        record = record_from_workload(row)
        token_ids = tokenizer.apply_chat_template(chat_messages(user_content(record, "A")), **CHAT_TEMPLATE_KWARGS)
        token_cap = args.max_tokens or (max(
            len(tokenizer.encode(name, add_special_tokens=False)) for name in record.tool_names
        ) + 1)
        params = vllm.SamplingParams(temperature=0, max_tokens=token_cap, stop_token_ids=[stop_id])
        requests.append((row, {"prompt_token_ids": token_ids}, params))

    enabled = args.prefix_cache == "on"
    # The pinned vLLM can reject prefix caching with sliding-window attention.
    # Use the same engine settings in both arms and refuse any oversized input.
    engine = vllm.LLM(model=args.model, dtype="bfloat16", seed=args.seed,
                      enable_prefix_caching=enabled, disable_sliding_window=True,
                      max_num_seqs=1)
    recorded = timed_requests(engine, requests, cache_enabled=enabled)
    latencies = [row["latency_seconds"] for row in recorded]
    elapsed = sum(latencies)
    report = {
        "config": "E",
        "execution_mode": "sequential_requests",
        "batch_size": 1,
        "prefix_caching": enabled,
        "sliding_window_disabled": True,
        "prediction_comparable": False,
        "accuracy_reportable": False,
        "workload_sha256": sha256_file(args.workload),
        "chat_template_sha256": sha256_file(template),
        "model": args.model,
        "vllm_version": vllm.__version__,
        "seed": args.seed,
        "max_tokens_override": args.max_tokens,
        "summary": {
            "requests": len(recorded),
            "latency_seconds": _stats(latencies),
            "requests_per_second": len(recorded) / elapsed,
            "output_tokens_per_second": sum(row["output_tokens"] for row in recorded) / elapsed,
            "cached_prompt_tokens": sum(row["cached_prompt_tokens"] for row in recorded),
        },
        "rows": recorded,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as out:
        json.dump(report, out, indent=2, allow_nan=False)
        out.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
