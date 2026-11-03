#!/bin/bash
#SBATCH --job-name=d2l-robustness
#SBATCH --account=m4999_g
#SBATCH --constraint=gpu
#SBATCH --qos=shared
#SBATCH --ntasks=1
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=32
#SBATCH --time=01:00:00
#SBATCH --output=/pscratch/sd/a/agupt/doc-to-lora-tool-selection/tool_selection/results/robustness-%j.out
#SBATCH --error=/pscratch/sd/a/agupt/doc-to-lora-tool-selection/tool_selection/results/robustness-%j.err

set -euo pipefail

ROOT=/pscratch/sd/a/agupt/doc-to-lora-tool-selection
BASELINE_SCRIPT="$ROOT/tool_selection/scripts/perlmutter_baseline.slurm"

cd "$ROOT"

unset EVAL_LIMIT CATALOG_ORDER_SEED
export ROBUSTNESS_MODE=1
bash "$BASELINE_SCRIPT"
