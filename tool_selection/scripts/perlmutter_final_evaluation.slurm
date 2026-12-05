#!/bin/bash
#SBATCH --job-name=final-eval
#SBATCH --account=m4999_g
#SBATCH --constraint=gpu&hbm80g
#SBATCH --qos=shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=32
#SBATCH --time=03:00:00
#SBATCH --no-requeue
#SBATCH --output=final-evaluation-%j.out
set -euo pipefail
cd "$PSCRATCH/tool-lora-final-evaluation"
export FINAL_EVAL_STARTED_AT="$(date +%s)"
export HF_HOME="$PSCRATCH/huggingface"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONUNBUFFERED=1
export PYTHONPATH="$PWD/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
exec .venv/bin/python -m tool_selection.final_evaluation run
