#!/bin/bash
#SBATCH --account=m4999_g
#SBATCH --constraint=gpu&hbm80g
#SBATCH --qos=shared
#SBATCH --ntasks=1
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=32
#SBATCH --time=00:30:00
#SBATCH --output=eval-batched-%j.out

export HF_HOME=$PSCRATCH/huggingface
export HF_HUB_OFFLINE=1

cd $PSCRATCH/tool-lora
source .venv/bin/activate

# Defaults (override with: sbatch --export=ALL,CHECKPOINT=/path/to/checkpoint.bin,EXPERIMENT_ID=my_exp,BATCH_SIZE=4)
CHECKPOINT="${CHECKPOINT:-/global/cfs/cdirs/m4999/farhan-data/checkpoints/Nov30_11-34-34_nid008496_62315143_34a76975/checkpoint-5000/pytorch_model.bin}"
EXPERIMENT_ID="${EXPERIMENT_ID:-setup3_batched_eval}"
BATCH_SIZE="${BATCH_SIZE:-4}"
EVAL_LIMIT="${EVAL_LIMIT:-}"

echo "Running batched evaluation:"
echo "  Checkpoint: $CHECKPOINT"
echo "  Experiment ID: $EXPERIMENT_ID"
echo "  Batch size: $BATCH_SIZE"
[ -n "$EVAL_LIMIT" ] && echo "  Limit: $EVAL_LIMIT"

EVAL_ARGS="--batch-size $BATCH_SIZE"
[ -n "$EVAL_LIMIT" ] && EVAL_ARGS="$EVAL_ARGS --limit $EVAL_LIMIT"

python -m tool_selection.eval_adapter_batched \
  --checkpoint "$CHECKPOINT" \
  --experiment-id "$EXPERIMENT_ID" \
  --data-dir $PSCRATCH/tool-lora-data/eval \
  --output-root tool_selection/results/ \
  $EVAL_ARGS
