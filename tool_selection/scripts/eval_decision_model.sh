#!/bin/bash
# CLEF-Flash decision baseline. A bare sbatch does not score the 1,600 records.
# Smoke, two examples per file, first record forwarded twice:
#   sbatch --time=00:40:00 \
#     --export=ALL,EVAL_LIMIT=2,REPEAT_FIRST=2,EXPERIMENT_ID=clef_flash_smoke \
#     tool_selection/scripts/eval_decision_model.sh
# Full run, only when you mean it:
#   sbatch --time=02:00:00 \
#     --export=ALL,FULL_EVAL=1,EXPERIMENT_ID=clef_flash_full \
#     tool_selection/scripts/eval_decision_model.sh
# Names and descriptions, without parameter schemas:
#   sbatch --time=02:00:00 \
#     --export=ALL,FULL_EVAL=1,TOOL_DETAIL=names_descriptions,EXPERIMENT_ID=clef_flash_names_descriptions \
#     tool_selection/scripts/eval_decision_model.sh
#SBATCH --job-name=clef-flash
#SBATCH --account=m4999_g
#SBATCH --constraint=gpu&hbm80g
#SBATCH --qos=shared
#SBATCH --ntasks=1
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=32
#SBATCH --time=02:00:00
#SBATCH --output=slurm-%x-%A.out

set -euo pipefail

export HF_HOME="${HF_HOME:-$PSCRATCH/huggingface}"
export HF_HUB_OFFLINE=1
export PYTHONPATH="$PSCRATCH/tool-lora${PYTHONPATH:+:$PYTHONPATH}"

cd "$PSCRATCH/tool-lora"

if [[ -n "${EVAL_LIMIT:-}" && "${FULL_EVAL:-0}" == "1" ]]; then
  echo "Set only one of EVAL_LIMIT and FULL_EVAL=1" >&2
  exit 1
fi
if [[ -z "${EVAL_LIMIT:-}" && "${FULL_EVAL:-0}" != "1" ]]; then
  echo "Set EVAL_LIMIT for a smoke test or FULL_EVAL=1 for all 1,600 records" >&2
  exit 1
fi

PYTHON="${CLEF_PYTHON:-$PSCRATCH/venvs/clef/bin/python}"
if [[ ! -x "$PYTHON" ]]; then
  echo "missing CLEF interpreter: $PYTHON" >&2
  exit 1
fi

DATA_DIR="${DATA_DIR:-$PSCRATCH/tool-lora-data/eval}"
EXPERIMENT_ID="${EXPERIMENT_ID:-clef_flash}"
OUTPUT_ROOT="${OUTPUT_ROOT:-tool_selection/results}"
TOOL_DETAIL="${TOOL_DETAIL:-full}"

args=(
  --data-dir "$DATA_DIR"
  --experiment-id "$EXPERIMENT_ID"
  --output-root "$OUTPUT_ROOT"
  --tool-detail "$TOOL_DETAIL"
  --seed "${SEED:-5470}"
  --repeat-first "${REPEAT_FIRST:-1}"
)
if [[ -n "${EVAL_LIMIT:-}" ]]; then
  args+=(--limit "$EVAL_LIMIT")
fi
if [[ -n "${MODEL_PATH:-}" ]]; then
  args+=(--model-path "$MODEL_PATH")
fi
if [[ -n "${REVISION:-}" ]]; then
  args+=(--revision "$REVISION")
fi
if [[ -n "${MAX_LENGTH:-}" ]]; then
  args+=(--max-length "$MAX_LENGTH")
fi
if [[ -n "${FILES:-}" ]]; then
  read -r -a file_array <<< "$FILES"
  args+=(--files "${file_array[@]}")
fi

echo "tool_detail=${TOOL_DETAIL} limit=${EVAL_LIMIT:-all} repeat_first=${REPEAT_FIRST:-1}"
nvidia-smi
"$PYTHON" -m tool_selection.eval_decision_model "${args[@]}"
