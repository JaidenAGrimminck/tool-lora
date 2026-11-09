#!/bin/bash
# Proposal setup (2): pretrained gemma_demo D2L on the official eight-file eval.
# Submit from the repository root on Perlmutter:
#   sbatch --export=ALL,EVAL_LIMIT=2 tool_selection/scripts/perlmutter_setup2.slurm
#   sbatch tool_selection/scripts/perlmutter_setup2.slurm
#SBATCH --job-name=setup2-pretrained-d2l
#SBATCH --account=m4999_g
#SBATCH --constraint=gpu&hbm80g
#SBATCH --qos=shared
#SBATCH --ntasks=1
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=32
#SBATCH --time=03:00:00
#SBATCH --output=slurm-%x-%j.out

set -euo pipefail

export HF_HOME=$PSCRATCH/huggingface
export HF_HUB_OFFLINE=1

nvidia-smi

args=(--data-dir /global/cfs/cdirs/m4999/studentdata/tool-lora)
if [[ -n "${EVAL_LIMIT:-}" ]]; then
  args+=(--limit "$EVAL_LIMIT")
fi

.venv/bin/python -m tool_selection.setup2_pretrained_d2l "${args[@]}"
