#!/bin/bash
#SBATCH --job-name=official-7000
#SBATCH --account=m4999_g
#SBATCH --constraint=gpu&hbm80g
#SBATCH --qos=shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=32
#SBATCH --time=01:30:00
#SBATCH --no-requeue
#SBATCH --output=best-official-%j.out
set -euo pipefail
cd "$PSCRATCH/tool-lora-best-official-evaluation"
export BEST_EVAL_STARTED_AT="$(date +%s)"
export HF_HOME="$PSCRATCH/huggingface"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONUNBUFFERED=1 WANDB_MODE=offline
export PYTHONFAULTHANDLER=1 TORCH_SHOW_CPP_STACKTRACES=1
export PYTHONPATH="$PWD/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
exec .venv/bin/python -u -X faulthandler -m tool_selection.best_official_evaluation run
