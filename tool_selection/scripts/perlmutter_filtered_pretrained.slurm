#!/bin/bash
#SBATCH --job-name=direct-filtered
#SBATCH --account=m4999_g
#SBATCH --constraint=gpu&hbm80g
#SBATCH --qos=shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=32
#SBATCH --time=05:00:00
#SBATCH --no-requeue
#SBATCH --output=filtered-pretrained-%j.out
set -euo pipefail
cd "$PSCRATCH/tool-lora-filtered-from-pretrained"
export DIRECT_STARTED_AT="$(date +%s)"
export HF_HOME="$PSCRATCH/huggingface"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONUNBUFFERED=1 WANDB_MODE=offline
export PYTHONPATH="$PWD/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export D2L_PREPROCESS_WORKERS=1 D2L_PREPROCESS_BATCH_SIZE=256 D2L_PREPROCESS_WRITER_BATCH_SIZE=128
exec .venv/bin/python -m tool_selection.filtered_pretrained run
