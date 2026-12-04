#!/bin/bash
# Partial-context sweep. Array tasks 0-6 are plain Gemma and 7-13 are D2L.
# Within each model the context order is query_only, names_only, descriptions_only,
# names_desc_16, names_desc_32, names_desc_full, full_catalog. D2L query_only is task 7.
# This order must match tool_selection.partial_context_prompts.CONTEXT_MODES.
#
# Command-line --array and --time override the defaults below.
# Smoke:
#   sbatch --array=0-13%1 --time=00:30:00 \
#     --export=ALL,CHECKPOINT=/path/to/pytorch_model.bin,EVAL_LIMIT=2,EXPERIMENT_ID=partial_context_smoke \
#     tool_selection/scripts/eval_partial_context.sh
# Full sweep (do not launch this from the implementation step):
#   sbatch --array=0-13%2 --time=04:00:00 \
#     --export=ALL,CHECKPOINT=/path/to/pytorch_model.bin,EXPERIMENT_ID=partial_context \
#     tool_selection/scripts/eval_partial_context.sh
#SBATCH --job-name=partial-context
#SBATCH --account=m4999_g
#SBATCH --constraint=gpu&hbm80g
#SBATCH --qos=shared
#SBATCH --ntasks=1
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=32
#SBATCH --time=04:00:00
#SBATCH --array=0-13%2
#SBATCH --output=slurm-%x-%A_%a.out

set -euo pipefail

export HF_HOME="${HF_HOME:-$PSCRATCH/huggingface}"
export HF_HUB_OFFLINE=1

cd "$PSCRATCH/tool-lora"

if [[ -z "${CHECKPOINT:-}" ]]; then
  echo "CHECKPOINT is required" >&2
  exit 1
fi

MODEL_MODES=(plain d2l)
CONTEXT_MODES=(query_only names_only descriptions_only names_desc_16 names_desc_32 names_desc_full full_catalog)
TASK_ID="${SLURM_ARRAY_TASK_ID:-0}"
if (( TASK_ID < 0 || TASK_ID > 13 )); then
  echo "SLURM_ARRAY_TASK_ID must be 0-13, got ${TASK_ID}" >&2
  exit 1
fi
MODEL_MODE="${MODEL_MODES[$((TASK_ID / 7))]}"
CONTEXT_MODE="${CONTEXT_MODES[$((TASK_ID % 7))]}"

DATA_DIR="${DATA_DIR:-$PSCRATCH/tool-lora-data/eval}"
EXPERIMENT_ID="${EXPERIMENT_ID:-partial_context}"
OUTPUT_ROOT="${OUTPUT_ROOT:-tool_selection/results}"

args=(
  --checkpoint "$CHECKPOINT"
  --experiment-id "$EXPERIMENT_ID"
  --data-dir "$DATA_DIR"
  --output-root "$OUTPUT_ROOT"
  --model-mode "$MODEL_MODE"
  --context-mode "$CONTEXT_MODE"
  --seed "${SEED:-5470}"
)
if [[ -n "${EVAL_LIMIT:-}" ]]; then
  args+=(--limit "$EVAL_LIMIT")
fi
if [[ -n "${FILES:-}" ]]; then
  read -r -a file_array <<< "$FILES"
  args+=(--files "${file_array[@]}")
fi
if [[ -n "${DESCRIPTION_TOKEN_BUDGET:-}" && ( "$CONTEXT_MODE" == names_desc_16 || "$CONTEXT_MODE" == names_desc_32 ) ]]; then
  args+=(--description-token-budget "$DESCRIPTION_TOKEN_BUDGET")
fi
if [[ "${NO_FLASH_ATTN:-0}" == "1" ]]; then
  args+=(--no-flash-attn)
fi

echo "model=${MODEL_MODE} context=${CONTEXT_MODE} task=${TASK_ID}"
nvidia-smi
.venv/bin/python -m tool_selection.eval_partial_context "${args[@]}"
