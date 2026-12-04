#!/bin/bash
# Sequential adapter-reuse benchmark, configs A-D. Does not launch config E.
# Submit from the clone at $PSCRATCH/tool-lora. CHECKPOINT is required.
#
# Smoke:
#   sbatch --time=00:40:00 \
#     --export=ALL,CHECKPOINT=$PSCRATCH/tool-lora/trained_d2l/gemma_demo/checkpoint-80000/pytorch_model.bin,EVAL_LIMIT=2,REQUESTS="1 2",TRIALS=1,WARMUP=1,EXPERIMENT_ID=adapter_reuse_smoke \
#     tool_selection/scripts/benchmark_adapter_reuse.sh
# Full A-D sweep, for you to launch:
#   sbatch --time=04:00:00 \
#     --export=ALL,CHECKPOINT=$PSCRATCH/tool-lora/trained_d2l/gemma_demo/checkpoint-80000/pytorch_model.bin,EXPERIMENT_ID=adapter_reuse \
#     tool_selection/scripts/benchmark_adapter_reuse.sh
#SBATCH --job-name=adapter-reuse
#SBATCH --account=m4999_g
#SBATCH --constraint=gpu&hbm80g
#SBATCH --qos=shared
#SBATCH --ntasks=1
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=32
#SBATCH --time=04:00:00
#SBATCH --output=slurm-%x-%j.out

set -euo pipefail

export HF_HOME="${HF_HOME:-$PSCRATCH/huggingface}"
export HF_HUB_OFFLINE=1

cd "$PSCRATCH/tool-lora"

if [[ -z "${CHECKPOINT:-}" ]]; then
  echo "CHECKPOINT is required" >&2
  exit 1
fi

DATA_DIR="${DATA_DIR:-$PSCRATCH/tool-lora-data/eval}"
EXPERIMENT_ID="${EXPERIMENT_ID:-adapter_reuse}"
OUTPUT_ROOT="${OUTPUT_ROOT:-tool_selection/results}"

args=(
  --checkpoint "$CHECKPOINT"
  --experiment-id "$EXPERIMENT_ID"
  --data-dir "$DATA_DIR"
  --output-root "$OUTPUT_ROOT"
  --condition "${CONDITION:-random_anonymous}"
  --seed "${SEED:-5470}"
  --trials "${TRIALS:-3}"
  --warmup "${WARMUP:-2}"
)
if [[ -n "${EVAL_LIMIT:-}" ]]; then
  args+=(--limit "$EVAL_LIMIT")
fi
if [[ -n "${REQUESTS:-}" ]]; then
  # shellcheck disable=SC2206
  request_array=(${REQUESTS})
  args+=(--requests "${request_array[@]}")
fi
if [[ "${INCLUDE_1000:-0}" == "1" ]]; then
  args+=(--include-1000)
fi
if [[ "${NO_FLASH_ATTN:-0}" == "1" ]]; then
  args+=(--no-flash-attn)
fi

nvidia-smi
.venv/bin/python -m tool_selection.benchmark_adapter_reuse "${args[@]}"
