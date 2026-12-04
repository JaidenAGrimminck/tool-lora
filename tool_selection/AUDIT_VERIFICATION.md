# Verify the audit fixes on Perlmutter

Use the corrected checkout and the [existing Perlmutter setup](../README.md#running-on-perlmutter).
Prepare packages and Hub caches on the login node; run model evaluations in
allocations. These commands leave the older results and datasets in place.

```bash
cd "$PSCRATCH/tool-lora"
export HF_HOME="${HF_HOME:-$PSCRATCH/huggingface}"
export EVAL_DATA="$PSCRATCH/tool-lora-data/eval"
export CHECKPOINT="$PWD/trained_d2l/gemma_demo/checkpoint-80000/pytorch_model.bin"
export AUDIT_OUT="$PSCRATCH/tool-lora-audit/$(date -u +%Y%m%dT%H%M%SZ)"
```

## CPU tests and data

```bash
.venv/bin/python -m unittest discover -s tool_selection/tests
(for script in tool_selection/scripts/*.sh tool_selection/scripts/*.slurm; do
  bash -n "$script" || exit
done)
```

For the query-only pilot, use a separate checkout at `origin/farhan/query-only-pilot`
(the patch is based on `741f8c596758`). From the pilot checkout:

```bash
PILOT_PATCH="$PSCRATCH/tool-lora/tool_selection/patches/query-only-pilot.patch"
git apply --check "$PILOT_PATCH"
git apply "$PILOT_PATCH"
.venv/bin/python -m unittest tool_selection.tests.test_query_only_pilot
bash -n tool_selection/scripts/perlmutter_query_only_pilot.slurm
```

If an old pilot preparation failed before writing its manifest, inspect the
orphaned directory and move it aside before running `query_only_pilot prepare`
again. Leave completed datasets and the GPU job lock intact.

To verify the new training data on the login node, start with a fresh
`tool_sel_v2` destination:

```bash
.venv/bin/python -m tool_selection.prepare_train_data \
  --eval-dir "$EVAL_DATA" --out-dir data/raw_datasets/tool_sel_v2
.venv/bin/python -m tool_selection.verify_overlap_independent \
  --eval-dir "$EVAL_DATA" --data-dir data/raw_datasets/tool_sel_v2
```

Expect two nonempty splits and a summary with full source SHAs and zero
`FAIL` hits. Inspect `REVIEW` hits. Replay with the recorded seed and
`--source-revision SOURCE=FULL_SHA` for each source. If you train from v2,
select `CONFIG=configs/tool_sel/d2l_tool_sel_v2_ce.yaml` and use
`compare_checkpoints` to check a saved checkpoint against its starting weights.

## GPU parity and adapter reuse

On an allocated A100, run from the corrected checkout with `HF_HUB_OFFLINE=1`:

```bash
export HF_HUB_OFFLINE=1
common=(--checkpoint "$CHECKPOINT" --data-dir "$EVAL_DATA" --output-root "$AUDIT_OUT" --limit 2 --no-flash-attn)
.venv/bin/python -m tool_selection.eval_adapter "${common[@]}" --experiment-id independent
.venv/bin/python -m tool_selection.eval_adapter_batched "${common[@]}" --experiment-id reuse
.venv/bin/python -m tool_selection.eval_partial_context "${common[@]}" \
  --experiment-id partial_query_only --model-mode d2l --context-mode query_only

.venv/bin/python -m tool_selection.compare_partial_predictions \
  --reference "$AUDIT_OUT"/independent/* --candidate "$AUDIT_OUT"/reuse/*
.venv/bin/python -m tool_selection.compare_partial_predictions \
  --reference "$AUDIT_OUT"/independent/* --candidate "$AUDIT_OUT"/partial_query_only/*

.venv/bin/python -m tool_selection.benchmark_adapter_reuse "${common[@]}" \
  --experiment-id reuse_benchmark --sizes 24 --requests 1 2 --trials 1 --warmup 1
```

Each official smoke run should produce 16 ordered predictions. Both comparisons
should print `predictions agree`. The official slice may have zero reuse hits;
the benchmark's synthetic `evaluator_reuse` check must show one. Check that B,
C, and D match on tokens, D has no resident CUDA hypernetwork or context
encoder, and D reports the handoff separately. A uses the full catalog prompt
and is the plain-model timing reference. Use the benchmark's `workload.jsonl`
for [Config E](ADAPTER_REUSE.md#config-e). Run cache off and on as separate
processes. Check that off reports zero cached prompt tokens, and that on gets a
hit after a cold first request on the repeated catalog. If vLLM rejects the
24-tool context as too long, regenerate the workload with `--sizes 8` and use
that same workload in both cache modes.

## Retrieval and CLEF

After caching `BAAI/bge-small-en-v1.5` on the login node, use a CPU allocation
and run the same requests twice in separate processes. Start with an unused
`AUDIT_OUT` so the first pass sees misses.

```bash
export HF_HUB_OFFLINE=1
for retriever in bm25 embedding; do
  for pass in first second; do
    .venv/bin/python -m tool_selection.eval_retrieval \
      --retriever "$retriever" --selector direct --k 1 --device cpu \
      --data-dir "$EVAL_DATA" --limit 2 --cache-dir "$AUDIT_OUT/cache" \
      --output-root "$AUDIT_OUT" --experiment-id "${retriever}_$pass"
  done
done
```

Expect the same ranking on both passes. Misses report only fresh build time;
disk hits report read time and no build time. Memory hits, when a catalog
repeats within one process, report neither. BM25 direct should record
`torch_loaded: false`.

Use the separate [CLEF environment and smoke job](DECISION_MODEL.md#perlmutter)
with two records per file and the first request repeated. Check for 16 results,
finite scores, agreement on the repeated first request, and the resolved
Hub SHA in the manifest. For an explicit local weight path, the model source
must be `local_unverified` and its revision must be null.

After the smoke checks pass, rerun the affected official evaluations without
`--limit`, using fresh experiment IDs and result directories. The older
names-only-key reuse runs and pre-fix adapter/retrieval timing summaries are
superseded; keep them for reference without combining their figures with reruns.
