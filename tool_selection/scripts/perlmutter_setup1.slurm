#!/bin/bash
# Proposal setup (1): Gemma with the full tool catalog in the prompt.
# Submit from the repository root on Perlmutter:
#   sbatch --export=ALL,EVAL_LIMIT=5 tool_selection/scripts/perlmutter_setup1.slurm   # quick check
#   sbatch tool_selection/scripts/perlmutter_setup1.slurm                              # all 8 files
#SBATCH --job-name=setup1-prompt-catalog
#SBATCH --account=m4999_g
#SBATCH --constraint=gpu&hbm80g
#SBATCH --qos=shared
#SBATCH --ntasks=1
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=32
#SBATCH --time=01:00:00
#SBATCH --output=slurm-%x-%j.out

set -euo pipefail

export HF_HOME=$PSCRATCH/huggingface
export HF_HUB_OFFLINE=1   # model must already be downloaded on the login node

nvidia-smi

args=(--data-dir "$PSCRATCH/tool-lora-data/eval")
if [[ -n "${EVAL_LIMIT:-}" ]]; then
  args+=(--limit "$EVAL_LIMIT")
fi

.venv/bin/python -m tool_selection.setup1_prompt_catalog "${args[@]}"
