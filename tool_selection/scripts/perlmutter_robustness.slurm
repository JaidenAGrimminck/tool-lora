#!/bin/bash
#SBATCH --job-name=d2l-robustness
#SBATCH --account=m4999_g
#SBATCH --constraint=gpu
#SBATCH --qos=shared
#SBATCH --ntasks=1
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=32
#SBATCH --time=01:00:00
#SBATCH --output=robustness-%j.out
#SBATCH --error=robustness-%j.err

set -euo pipefail

export TOOL_LORA_ROOT="${TOOL_LORA_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"

unset EVAL_LIMIT CATALOG_ORDER_SEED
export ROBUSTNESS_MODE=1
bash "$TOOL_LORA_ROOT/tool_selection/scripts/perlmutter_baseline.slurm"
