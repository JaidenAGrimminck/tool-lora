#!/bin/bash
#SBATCH --account=m4999_g
#SBATCH --constraint=gpu&hbm80g
#SBATCH --qos=shared
#SBATCH --ntasks=1
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=32
#SBATCH --time=00:30:00
#SBATCH --output=eval-batched-%j.out

set -euo pipefail

export HF_HOME="${HF_HOME:-$PSCRATCH/huggingface}"
export HF_HUB_OFFLINE=1

cd "${TOOL_LORA_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"

: "${CHECKPOINT:?Set CHECKPOINT to the checkpoint file}"
EXPERIMENT_ID="${EXPERIMENT_ID:-setup3_adapter_reuse}"

args=()
if [[ -n "${EVAL_LIMIT:-}" ]]; then args+=(--limit "$EVAL_LIMIT"); fi
if [[ -n "${TRAINING_PROMPT_VERSION:-}" ]]; then
  args+=(--training-prompt-version "$TRAINING_PROMPT_VERSION")
fi

.venv/bin/python -m tool_selection.eval_adapter_batched \
  --checkpoint "$CHECKPOINT" \
  --experiment-id "$EXPERIMENT_ID" \
  --data-dir "${DATA_DIR:-$PSCRATCH/tool-lora-data/eval}" \
  --prompt-mode "${PROMPT_MODE:-query_only}" \
  --output-root "${OUTPUT_ROOT:-tool_selection/results}" \
  "${args[@]}"
