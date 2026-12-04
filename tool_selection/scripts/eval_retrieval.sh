#!/bin/bash
# Retrieval baselines. The header requests a CPU node for direct BM25 or embedding.
# Confirm the CPU account before submitting; m4999_g is the GPU account.
#
#   sbatch --account=m4999 --qos=shared --constraint=cpu \
#     --cpus-per-task=32 --time=01:00:00 \
#     --export=ALL,RETRIEVER=bm25,SELECTOR=direct,K=1,EXPERIMENT_ID=retrieval_bm25_direct \
#     tool_selection/scripts/eval_retrieval.sh
#
# Gemma and D2L override the header. Do not submit the full matrix from setup.
#   sbatch --account=m4999_g --qos=shared --constraint="gpu&hbm80g" \
#     --gpus-per-task=1 --cpus-per-task=32 --time=00:40:00 \
#     --export=ALL,RETRIEVER=bm25,SELECTOR=gemma,K=4,EVAL_LIMIT=2,EXPERIMENT_ID=retrieval_bm25_gemma_k4_smoke \
#     tool_selection/scripts/eval_retrieval.sh
#SBATCH --job-name=retrieval-baseline
#SBATCH --account=m4999
#SBATCH --constraint=cpu
#SBATCH --qos=shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --time=01:00:00
#SBATCH --output=slurm-%x-%j.out

set -euo pipefail

if [[ -z "${PSCRATCH:-}" ]]; then
  echo "PSCRATCH is required. On a laptop, run python -m tool_selection.eval_retrieval instead." >&2
  exit 1
fi

export HF_HOME="${HF_HOME:-$PSCRATCH/huggingface}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"

cd "$PSCRATCH/tool-lora"

RETRIEVER="${RETRIEVER:-bm25}"
SELECTOR="${SELECTOR:-direct}"
K="${K:-1}"
DATA_DIR="${DATA_DIR:-$PSCRATCH/tool-lora-data/eval}"
EXPERIMENT_ID="${EXPERIMENT_ID:-retrieval_${RETRIEVER}_${SELECTOR}}"
OUTPUT_ROOT="${OUTPUT_ROOT:-tool_selection/results}"
CACHE_DIR="${CACHE_DIR:-tool_selection/results/retrieval_cache}"

if [[ "$SELECTOR" == "d2l" && -z "${CHECKPOINT:-}" ]]; then
  echo "CHECKPOINT is required for SELECTOR=d2l" >&2
  exit 1
fi

args=(
  --retriever "$RETRIEVER"
  --selector "$SELECTOR"
  --k "$K"
  --data-dir "$DATA_DIR"
  --output-root "$OUTPUT_ROOT"
  --cache-dir "$CACHE_DIR"
  --experiment-id "$EXPERIMENT_ID"
  --seed "${SEED:-5470}"
  --device "${DEVICE:-cpu}"
)
if [[ -n "${EVAL_LIMIT:-}" ]]; then
  args+=(--limit "$EVAL_LIMIT")
fi
if [[ -n "${FILES:-}" ]]; then
  read -r -a file_array <<< "$FILES"
  args+=(--files "${file_array[@]}")
fi
if [[ -n "${EMBEDDING_MODEL:-}" ]]; then
  args+=(--embedding-model "$EMBEDDING_MODEL")
fi
if [[ -n "${EMBEDDING_REVISION:-}" ]]; then
  args+=(--embedding-revision "$EMBEDDING_REVISION")
fi
if [[ -n "${CHECKPOINT:-}" ]]; then
  args+=(--checkpoint "$CHECKPOINT")
fi
if [[ "${NO_FLASH_ATTN:-0}" == "1" ]]; then
  args+=(--no-flash-attn)
fi

echo "retriever=${RETRIEVER} selector=${SELECTOR} k=${K}"
if [[ "$SELECTOR" != "direct" ]]; then
  nvidia-smi
fi
.venv/bin/python -m tool_selection.eval_retrieval "${args[@]}"
