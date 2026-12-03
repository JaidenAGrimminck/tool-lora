#!/bin/bash
#SBATCH --job-name=qonly-pilot
#SBATCH --account=m4999_g
#SBATCH --constraint=gpu&hbm80g
#SBATCH --qos=shared
#SBATCH --ntasks=1
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=96G
#SBATCH --time=09:00:00
#SBATCH --no-requeue
#SBATCH --output=qonly-pilot-%j.out

set -euo pipefail
cd "$PSCRATCH/tool-lora-query-only-pilot"
export PILOT_JOB_STARTED_AT="$(date +%s)"
export HF_HOME="$PSCRATCH/huggingface"
export HF_HUB_OFFLINE=1
export WANDB_MODE=offline
export WANDB_PROJECT=tool-lora-query-only-pilot
export PYTHONUNBUFFERED=1
export D2L_PREPROCESS_WORKERS=1
export D2L_PREPROCESS_BATCH_SIZE=256
export D2L_PREPROCESS_WRITER_BATCH_SIZE=128

test -r tmp/query_only_pilot/manifest.json
test -r trained_d2l/gemma_demo/checkpoint-80000/pytorch_model.bin
test -r /global/cfs/cdirs/m4999/farhan-data/checkpoints/checkpoint-500/pytorch_model.bin
# One training submission for this prepared experiment; a retry needs a new budget decision.
mkdir tmp/query_only_pilot/gpu_job.lock
printf '%s\n' "$SLURM_JOB_ID" > tmp/query_only_pilot/gpu_job.lock/job_id

echo "One A100; nine-hour total job ceiling; target 4000 steps with evaluation time reserved."
.venv/bin/python -m tool_selection.query_only_pilot train
.venv/bin/python -m tool_selection.query_only_pilot compare
