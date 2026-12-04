#!/bin/bash
#SBATCH --job-name=singlecall-acc
#SBATCH --account=m4999_g
#SBATCH --constraint=gpu&hbm80g
#SBATCH --qos=shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=32
#SBATCH --time=08:00:00
#SBATCH --no-requeue
#SBATCH --output=singlecall-accuracy-%j.out
set -euo pipefail
cd "$PSCRATCH/tool-lora-single-call-accuracy"
export ACCURACY_STARTED_AT="$(date +%s)"
export HF_HOME="$PSCRATCH/huggingface"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export WANDB_MODE=offline WANDB_PROJECT=tool-lora-single-call-accuracy
export PYTHONUNBUFFERED=1
export PYTHONPATH="$PWD/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export D2L_PREPROCESS_WORKERS=1 D2L_PREPROCESS_BATCH_SIZE=256
export D2L_PREPROCESS_WRITER_BATCH_SIZE=128
exec .venv/bin/python -m tool_selection.single_call_train run
