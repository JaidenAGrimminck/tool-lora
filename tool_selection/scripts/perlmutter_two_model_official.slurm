#!/bin/bash
#SBATCH --job-name=official-both
#SBATCH --account=m4999_g
#SBATCH --constraint=gpu&hbm80g
#SBATCH --qos=shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=32
#SBATCH --time=03:00:00
#SBATCH --no-requeue
#SBATCH --output=two-official-%j.out
set -euo pipefail
ulimit -c 0
cd "$PSCRATCH/tool-lora-two-model-official"
export TWO_OFFICIAL_STARTED_AT="$(date +%s)"
export HF_HOME="$PSCRATCH/huggingface"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONUNBUFFERED=1 WANDB_MODE=offline
export PYTHONFAULTHANDLER=1 TORCH_SHOW_CPP_STACKTRACES=1
export PYTHONPATH="$PWD/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
IFS= read -r eval_python < tmp/eval_runtime/python_path.txt
printf 'Starting both official evaluations with checked interpreter: %s\n' "$eval_python"
exec "$eval_python" -u -X faulthandler -m tool_selection.two_model_official run
