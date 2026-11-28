#!/bin/bash
# Continued D2L training on tool selection, 1 x A100 80 GB.
# Submit from the repository root. Extra train.py overrides go in TRAIN_ARGS, e.g.
#   sbatch --export=ALL,TRAIN_ARGS="--max_steps=5 --save_steps=5 --max_train_samples_per_ds=200 --warmup_steps=1 --logging_steps=1" \
#          --time=01:00:00 tool_selection/scripts/perlmutter_train.slurm      # smoke test
#   sbatch tool_selection/scripts/perlmutter_train.slurm                        # full config
#SBATCH --job-name=d2l-tool-train
#SBATCH --account=m4999_g
#SBATCH --constraint=gpu&hbm80g
#SBATCH --qos=shared
#SBATCH --ntasks=1
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=32
#SBATCH --time=06:00:00
#SBATCH --output=slurm-%x-%j.out

set -euo pipefail

export HF_HOME=$PSCRATCH/huggingface
export HF_HUB_OFFLINE=1
export WANDB_MODE=offline
export WANDB_PROJECT=tool-lora

CONFIG=${CONFIG:-configs/tool_sel/d2l_tool_sel_ce.yaml}
nvidia-smi
echo "config=$CONFIG args=${TRAIN_ARGS:-}"
start=$(date +%s)
# shellcheck disable=SC2086
.venv/bin/python train.py "$CONFIG" ${TRAIN_ARGS:-}
echo "wall_seconds=$(( $(date +%s) - start ))"
