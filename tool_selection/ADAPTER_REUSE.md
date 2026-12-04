# Adapter reuse benchmark

This measures whether a D2L adapter compiled from one tool catalog is cheaper to reuse than sending the full catalog on every request. It does not replace `eval_adapter.py` or `eval_adapter_batched.py`, and it does not score repeated queries as accuracy.

The benchmark checks the corrected evaluator's reuse path on a synthetic repeated
catalog. The official evaluator groups by exact serialized catalog, one request
at a time. Reports from the old names-based evaluator are superseded.

Run it from the repository root so `get_tokenizer` finds `chat_templates/`. Use the existing `.venv` on Perlmutter. Do not install vLLM there.

## Configs

All four are batch size 1, sequential, with no cross-request cache. Within a request, Hugging Face still uses its normal KV cache and then discards it. That cache is not prefix caching.

| Config | What stays on the GPU | What each request does |
| --- | --- | --- |
| A | Plain Gemma | Full `render_prompt` catalog, no adapter |
| B | Gemma, hypernetwork, context encoder | `reset`, internalize, generate |
| C | Gemma, hypernetwork, context encoder, one adapter | Internalize once, then `generate` with that adapter left installed |
| D | Gemma plus the retained adapter | Internalize once, clone the combined A/B, move the hypernetwork and context encoder off the GPU, then `base_model.generate` |

`generate()` wraps the LoRA forward every call. C restores clean hooks before
each call and reattaches the same raw adapter. D clears the raw adapter, installs
the combined copy, and uses `base_model.generate` after releasing the modules.

A bf16 weight merge (`scaling * B.T @ A`, scaling = `lora_alpha`, rank including the head bias) is checked on the first catalog. If the tokens differ, `summary.json` records `merge_status: divergent` and the reported D numbers stay on the retained hook. A shape mismatch or a runtime failure is `shape_mismatch` or `not_applicable`. Those are limitations, not serving results.

Config E is `benchmark_prefix_cache.py`. It is a separate environment and a separate Slurm script. Its predictions are not comparable to `eval_adapter`.

## Catalog identity and workload

The identity of a catalog is the SHA-256 of `render_adapter_context`: one unmodified JSON line per tool, file order, no preamble. Reordering tools or changing a schema changes the key. Sharing tool names does not.

`catalog_repetition.json` is a CPU scan of all eight checksummed files. It reports unique full-catalog fingerprints and how many name keys hide more than one fingerprint. The official set does not contain a useful repeated catalog: anonymous files reuse names while the JSON changes, and hard-named files use distinct names. The scan is not an accuracy result.

Serving requests are synthetic. For each size in 4, 8, 16, and 24, the benchmark takes the `random_anonymous_{n}_tools.jsonl` catalog whose serialized length is closest to that file's median. The lowest index wins a tie. It repeats that catalog and cycles the file's query strings. `--condition hard_named` swaps the source file. `--limit N` is the first N records of each file after the checksum check. It limits the agreement set and the query pool. The median catalog is still chosen from the whole file.

Every serving row has `workload_kind: synthetic_fixed_catalog` and `accuracy_reportable: false`. `summary.json` sets `accuracy` to null. Do not report those rows as tool-selection accuracy.

Request counts default to 1, 10, 50, and 100. Inside one trial they are prefixes of a single timed loop: the same warmup, the same adapter build, and the same request order. `--include-1000` adds 1,000. The default job does not.

## Agreement

Before the timed trials, on the limited real records:

- Config B's raw text matches `AdapterRunner.predict` from `eval_adapter.py`.
- Two real records with different fingerprints cause one `reset`. Two queries that share a synthetic catalog do not.
- Config C and the retained-hook config D match B's token ids on those two queries.
- After D's handoff, no hypernetwork or context encoder parameter remains on CUDA.

A retained-hook mismatch aborts the run and writes the agreement rows gathered so far. A divergent weight merge does not.

Agreement B follows `predict` closely enough to call `empty_cache` once per record. The timed trials do not. Greedy tokens do not depend on that call.

## Metrics

GPU times use `cuda.synchronize()`. Peaks are measured separately for adapter
construction, D's handoff, and each timed generation. A summary for N requests
only uses the first N timed requests for serving and B's adapter generation.

`peak_allocated_bytes` is the CUDA allocator high-water mark for that phase, including weights already on the GPU. It is not KV-cache memory. `kv_cache_bytes_theoretical` is the separate logical size from `kv_cache_bytes`.

Reported per config, size, and request count:

- Model load seconds, once per config. Later reloads after a deleted 4-bit encoder are counted as `checkpoint_reloads` and are not added to the request time.
- One-time adapter seconds. Zero for A and B. C includes one internalization.
  D adds the full handoff: combine, clone, install, and release. Its handoff
  time and peak are reported separately.
- Adapter-generation peak allocated bytes.
- Stored adapter bytes: the cloned fp32 combined A/B, bias rank included.
- Resident allocated bytes and the module list at the serving handoff.
- Serving peak allocated bytes over the timed generates.
- Warm TTFT, TPOT, and total seconds. Total for B includes that request's internalize. Total for A, C, and D is the generate. Warmup rows are stored with `warmup: true` and left out of these aggregates.
- Elapsed seconds and sequential throughput for the timed prefix.
- Amortized seconds: `(one_time + N * warm_median_total) / N`, using the mean across trials of each trial's median.

`break_even_requests` is set only when the warm D2L median is lower than warm config A at the same size and request count: `ceil(one_time / (A - D2L))`, at least 1. Otherwise it is null and `break_even_reason` is `warm_d2l_not_faster_than_full_prompt`. There is no break-even claim when reuse is not faster.

## Stack

Base weights are bfloat16. The hypernetwork stays float32. Attention is flash unless `--no-flash-attn` is set. The chat wrap is `eval_adapter`'s empty system turn and the repo jinja template, with `add_special_tokens=False`. This is not the published 89.0625% eager Hub-template setup-1 number. The manifest records the attention implementation and dtypes that were actually loaded.

`internalize()` is used as one context chunk. A catalog that arrives as more than one chunk aborts the run instead of being truncated.

D2L's `generate()` prints a banner on every reused call. That print is left in place so `hypernet.py` stays unchanged.

A quantized context encoder may not `.to("cpu")`. After the adapter tensors are cloned, that module is dropped and a later trial reloads the checkpoint. `release` in the summary is `moved_to_cpu` or `deleted`.

## Outputs

```text
tool_selection/results/<experiment-id>/<UTC>_<checkpoint-tag>[_limitN]/
  manifest.json
  catalog_repetition.json
  workload.jsonl
  agreement.jsonl
  predictions_<config>_size<N>_trial<T>.jsonl
  requests.csv
  by_size/size<N>.csv
  summary.json
```

`manifest.json` records the checkpoint path and size, base model, LoRA rank, alpha, bias, combined rank, seed 5470, git commit, data SHA-256, torch, transformers, GPU, Slurm id, workload hash, and the stack note above.

## Local tests

```bash
python -m unittest tool_selection.tests.test_adapter_reuse
```

These tests do not load a checkpoint or use a GPU. The agreement check is the Perlmutter smoke run.

## Perlmutter

Smoke, two records per file, request counts 1 and 2, one trial:

```bash
sbatch --time=00:40:00 \
  --export=ALL,CHECKPOINT=$PSCRATCH/tool-lora/trained_d2l/gemma_demo/checkpoint-80000/pytorch_model.bin,EVAL_LIMIT=2,REQUESTS="1 2",TRIALS=1,WARMUP=1,EXPERIMENT_ID=adapter_reuse_smoke \
  tool_selection/scripts/benchmark_adapter_reuse.sh
```

Full A-D sweep. This is the command to run yourself; the implementation step does not submit it:

```bash
sbatch --time=04:00:00 \
  --export=ALL,CHECKPOINT=$PSCRATCH/tool-lora/trained_d2l/gemma_demo/checkpoint-80000/pytorch_model.bin,EXPERIMENT_ID=adapter_reuse \
  tool_selection/scripts/benchmark_adapter_reuse.sh
```

The job uses account `m4999_g`, one 80 GB A100, `HF_HUB_OFFLINE=1`, and `.venv/bin/python`. Data defaults to `$PSCRATCH/tool-lora-data/eval`.

Optional exports: `DATA_DIR`, `CONDITION` (`random_anonymous` or `hard_named`), `NO_FLASH_ATTN=1`, `INCLUDE_1000=1`, `OUTPUT_ROOT`, `SEED`. `EVAL_LIMIT` is `--limit`. The full sweep's agreement check covers every record in the selected condition's four files, so scale the time from the smoke run before adding 1,000 requests or the other condition.

One process, for a shorter check after the smoke job has already shown agreement:

```bash
.venv/bin/python -m tool_selection.benchmark_adapter_reuse \
  --checkpoint "$CHECKPOINT" \
  --data-dir "$PSCRATCH/tool-lora-data/eval" \
  --limit 2 \
  --requests 1 2 \
  --trials 1 \
  --warmup 1
```

## Config E

On the Perlmutter login node, prepare a virtualenv separate from `.venv`.
Use a `workload.jsonl` from A–D so both cache modes see the same requests.

```bash
VENV="$PSCRATCH/tool-lora-vllm"
uv venv "$VENV" --python 3.11
uv pip install --python "$VENV/bin/python" 'vllm==0.8.5.post1'
WORKLOAD=/path/to/workload.jsonl
for mode in off on; do
  sbatch --time=01:00:00 \
    --export="ALL,WORKLOAD=$WORKLOAD,OUTPUT=$PWD/prefix_$mode.json,VENV=$VENV,PREFIX_CACHE=$mode" \
    tool_selection/scripts/benchmark_prefix_cache.sh
done
```

Each process warms the engine once; the enabled process clears its prefix cache
before the timed loop. Expect zero cached prompt tokens with caching off and
positive hits after the first request with caching on if the shared prefix spans
at least one cache block. Both arms disable sliding-window attention for
compatibility with the pinned engine. If the engine's context limit rejects a
workload, use a smaller fixed catalog (such as `--sizes 8`) for both arms. E uses
unconstrained greedy decoding, so it is excluded from tool-selection accuracy.
