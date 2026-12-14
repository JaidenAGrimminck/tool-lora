# Retrieval baselines

BM25 and `BAAI/bge-small-en-v1.5` rank each example's own catalog. Direct selection takes rank 1 and does not load Gemma. Gemma reranking then sees only that subset. Optional D2L still internalizes the full catalog, but the prompt and the decoder do not.

This does not use `eval_adapter_batched.py`. No package is added, and `.venv` is not upgraded. BM25 is in-repo. The embedding model is BERT and loads through the installed Transformers 4.51.3. If that load fails, the run stops.

Run commands from the repository root. `get_tokenizer` is used only for D2L, and it finds `chat_templates/` by a relative path.

## What is retrieved

Each tool document is the original name, description, and parameter schema. A missing description is empty and missing parameters are `{}`. The gold tool is not an input to the document, the cache key, or the score.

Cache keys include the format version and the canonical JSON of every tool in file
order. Embedding keys also include the model, revision, device, and input window
settings. Two catalogs with the same names and different schemas do not share an
entry. BM25's IDF is fit on that catalog only. Embeddings use masked mean pooling
and L2 normalization.
Queries use the model-card prefix `Represent this sentence for searching relevant passages: `;
documents do not.

Ties break toward the earlier catalog index. The retrieved count is `min(k, catalog size)`. Gemma sees those tools in their original catalog order, not in rank order. The gold tool is never inserted. A miss remains in the accuracy denominator.

Direct selection is always rank 1, so pass `--k 1`. Recall at 2, 4, and 8 is still recorded from the full ranking. On a catalog of 8 or fewer tools, recall at 8 is 1 because the whole catalog was ranked.

## Gemma and D2L

`--selector gemma` matches setup 1: one user turn, the Hub chat template, eager attention, greedy decoding, and seed 5470. The constraint is the retrieved names. With `--k 24`, every official catalog is fully retrieved, so the predictions should match setup 1 on the same files, limit, and seed.

`--selector d2l` matches the adapter evaluator's chat wrap (empty system turn, `add_special_tokens=False`) and internalizes the full catalog. The user turn and the constraint still contain only the retrieved subset. A miss cannot be saved by the decoder. This is not the 89.0625% full-catalog Gemma number. D2L GPU memory includes the resident hypernetwork.

Direct and CPU embedding runs leave generation GPU fields null. `peak_rss_bytes`
is the process high-water mark. In schema v2, `end_to_end_seconds` measures catalog
access, ranking, and optional reranking together for that request.
`catalog_cache_status` is `miss`, `disk`, or `memory`. Only a miss reports build
time and cold latency; only a disk hit reports cache-read time. Both hit types
report warm latency. `index_seconds_sum_unique` counts only catalogs built in
the current run. Older cache files are ignored. Invalid parses count as incorrect,
and a failed example stops the run before `summary.json` is written.

## Outputs

```text
tool_selection/results/<experiment-id>/<UTC>_<retriever>_<selector>_k<k>[_limitN]/
  predictions_<stem>.jsonl
  by_condition/predictions_<stem>.csv
  predictions_combined.csv
  summary.json
  manifest.json
```

`summary.json` has `overall`, `per_file`, `by_condition`, and `by_catalog_size`. It reports exact-match accuracy, direct top-1 accuracy, recall at 1/2/4/8, and accuracy among retrieval hits. The run fails if accuracy exceeds recall at the decision `k`, or if recall decreases as `k` grows. Embedding arrays are cached under `--cache-dir` (default `tool_selection/results/retrieval_cache/`).

`--limit N` keeps the first N records of each selected file after the whole file is checksum-verified.

## Local tests

```bash
python -m unittest tool_selection.tests.test_retrieval
```

These tests do not load a checkpoint, a GPU, or the embedding weights.

## Perlmutter

The archived cold and warm BGE runs used the revision below and 512-token
windows. Download the pinned model on a login node before using it offline:

```bash
export EMBEDDING_REVISION=5c38ec7c405ec4b44b94cc5a9bb96e735b38267a
huggingface-cli download BAAI/bge-small-en-v1.5 --revision "$EMBEDDING_REVISION"
```

Smoke, two examples per file. These do not load Gemma.

```bash
python -m tool_selection.eval_retrieval \
  --retriever bm25 --selector direct --k 1 \
  --data-dir "$PSCRATCH/tool-lora-data/eval" \
  --experiment-id retrieval_bm25_direct_smoke --limit 2

python -m tool_selection.eval_retrieval \
  --retriever embedding --selector direct --k 1 \
  --embedding-model BAAI/bge-small-en-v1.5 --embedding-revision "$EMBEDDING_REVISION" --device cpu \
  --data-dir "$PSCRATCH/tool-lora-data/eval" \
  --experiment-id retrieval_embedding_direct_smoke --limit 2
```

Full direct runs are CPU jobs. Confirm the CPU account; `m4999_g` is the GPU account.

```bash
sbatch --account=m4999 --qos=shared --constraint=cpu \
  --cpus-per-task=32 --time=01:00:00 \
  --export=ALL,RETRIEVER=bm25,SELECTOR=direct,K=1,EXPERIMENT_ID=retrieval_bm25_direct \
  tool_selection/scripts/eval_retrieval.sh

sbatch --account=m4999 --qos=shared --constraint=cpu \
  --cpus-per-task=32 --time=02:00:00 \
  --export=ALL,RETRIEVER=embedding,SELECTOR=direct,K=1,EXPERIMENT_ID=retrieval_embedding_direct \
  tool_selection/scripts/eval_retrieval.sh
```

After those look right, Gemma smoke is a separate GPU job. Repeat it with `K=2`, `K=4`, and `K=8`, and with `RETRIEVER=embedding`, for the full rerank matrix.

```bash
sbatch --account=m4999_g --qos=shared --constraint="gpu&hbm80g" \
  --gpus-per-task=1 --cpus-per-task=32 --time=00:40:00 \
  --export=ALL,RETRIEVER=bm25,SELECTOR=gemma,K=4,EVAL_LIMIT=2,EXPERIMENT_ID=retrieval_bm25_gemma_k4_smoke \
  tool_selection/scripts/eval_retrieval.sh
```

Optional D2L smoke adds `SELECTOR=d2l` and `CHECKPOINT`. Use a Farhan checkpoint or `trained_d2l/gemma_demo/checkpoint-80000/pytorch_model.bin`.

```bash
sbatch --account=m4999_g --qos=shared --constraint="gpu&hbm80g" \
  --gpus-per-task=1 --cpus-per-task=32 --time=00:40:00 \
  --export=ALL,RETRIEVER=bm25,SELECTOR=d2l,K=4,EVAL_LIMIT=2,CHECKPOINT=/path/to/pytorch_model.bin,EXPERIMENT_ID=retrieval_bm25_d2l_k4_smoke \
  tool_selection/scripts/eval_retrieval.sh
```

For a plain-Gemma sanity check, run setup 1 and retrieval with `SELECTOR=gemma` and `K=24` on `--limit 2`. Record ids, predictions, and raw outputs should match.

Optional exports: `FILES`, `DATA_DIR`, `CACHE_DIR`, `OUTPUT_ROOT`, `SEED`, `DEVICE`, `EMBEDDING_MODEL`, `EMBEDDING_REVISION`, `NO_FLASH_ATTN=1` (D2L only).

## Assumptions and limits

- Scoring is an exact tool-name match. Anything `parse_free_form` cannot resolve is incorrect and is counted.
- BM25 uses `k1=1.5`, `b=0.75`, and lowercase `[a-z0-9]+` tokens. Repeated query tokens count again.
- Long embedding inputs are split into nonoverlapping token windows (512 tokens
  including special tokens for BGE-small). The window vectors are weighted by
  non-padding token count, summed, and L2 normalized to one vector per input.
  Use a fast tokenizer. The window policy and limit are recorded in the manifest.
- Catalogs are not shortened to fit Gemma's context. An over-long prompt raises.
- CPU retrieval latency is not a GPU measurement.
- Plain `k=24` is the setup 1 comparison. D2L reranking is the adapter comparison with a smaller prompt and a smaller decoder constraint.
- Query-only agreement with setup 1 is not checked on CPU. Run the `K=24` pair on Perlmutter.
- No training job and no full evaluation job is started by these commands.
