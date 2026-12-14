#!/bin/bash
#SBATCH --account=m4999_g
#SBATCH --constraint=gpu&hbm80g
#SBATCH --qos=shared
#SBATCH --ntasks=1
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=32
#SBATCH --time=02:00:00
#SBATCH --output=eval-inference-%j.out
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=trashgimmulosmani@gmail.com

# Inference-only eval jobs on the checkpoints you already have (no training).
# Prints live progress + ETA so you can gauge total runtime within the first minute.
#
# Datasets for the retention job must be prefetched ONCE on a login node first:
#   export HF_HOME=$PSCRATCH/huggingface
#   cd $PSCRATCH/tool-lora && source .venv/bin/activate
#   python -m tool_selection.eval_retention --download --datasets arc_challenge mmlu hellaswag

export HF_HOME=$PSCRATCH/huggingface
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1

cd $PSCRATCH/tool-lora
source .venv/bin/activate

CKPT=train_outputs/runs/Nov30_11-34-34_nid008496_62315143_34a76975/checkpoint-5000/pytorch_model.bin
GLOB='train_outputs/runs/Nov30_11-34-34_nid008496_62315143_34a76975/checkpoint-*/pytorch_model.bin'
DATA=$PSCRATCH/tool-lora-data/eval

echo "############ JOB START: $(date) ############"

echo "############ [1/2] ACCURACY + SERVING (checkpoint-5000, all 8 files) : $(date) ############"
python -u -m tool_selection.eval_serving \
  --checkpoint "$CKPT" \
  --data-dir "$DATA" \
  --output-root tool_selection/results/serving/

echo "############ [2/2] RETENTION SWEEP (10 checkpoints x 3 datasets) : $(date) ############"
python -u -m tool_selection.eval_retention \
  --checkpoint-glob "$GLOB" \
  --data-dir "$DATA" \
  --catalog-file hard_named_24_tools.jsonl \
  --datasets arc_challenge mmlu hellaswag \
  --n 100 \
  --output-root tool_selection/results/retention/

echo "############ JOB DONE: $(date) ############"
