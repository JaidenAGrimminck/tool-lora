#!/bin/bash
#SBATCH --job-name=d2l-tool-eval
#SBATCH --account=m4999_g
#SBATCH --constraint=gpu
#SBATCH --qos=shared
#SBATCH --ntasks=1
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=32
#SBATCH --time=02:00:00
#SBATCH --output=baseline-%j.out
#SBATCH --error=baseline-%j.err

set -euo pipefail

ROOT="${TOOL_LORA_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
cd "$ROOT"
export HF_HOME="${HF_HOME:-$PSCRATCH/huggingface}"
export HF_HUB_OFFLINE=1
if [[ ! -x .venv/bin/python || ! -r trained_d2l/gemma_demo/checkpoint-80000/pytorch_model.bin ]]; then
  echo "Prepare the checkout's .venv and released checkpoint on the login node (see README.md)." >&2
  exit 1
fi

nvidia-smi

eval_args=(
  --config tool_selection/configs/setup_2_gemma_demo_baseline.json
)
if [[ -n "${EVAL_LIMIT:-}" ]]; then
  eval_args+=(--limit "$EVAL_LIMIT")
fi
if [[ -n "${CATALOG_ORDER_SEED:-}" ]]; then
  eval_args+=(--catalog-order-seed "$CATALOG_ORDER_SEED")
fi

if [[ "${ROBUSTNESS_MODE:-0}" == "1" ]]; then
  .venv/bin/python -m tool_selection.run_robustness \
    --config tool_selection/configs/setup_2_gemma_demo_baseline.json
else
  .venv/bin/python -m tool_selection.run_eval "${eval_args[@]}"
fi
