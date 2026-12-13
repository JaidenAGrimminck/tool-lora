#!/bin/bash
#SBATCH --account=m4999_g
#SBATCH --constraint=gpu&hbm80g
#SBATCH --qos=shared
#SBATCH --ntasks=1
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=32
#SBATCH --time=00:15:00
#SBATCH --output=eval-retention-%j.out

# Compute nodes have no internet: datasets must already be cached in $HF_HOME.
# Prefetch ONCE on a login node first:
#   export HF_HOME=$PSCRATCH/huggingface
#   cd $PSCRATCH/tool-lora && source .venv/bin/activate
#   python -m tool_selection.eval_retention --download

export HF_HOME=$PSCRATCH/huggingface
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1

cd $PSCRATCH/tool-lora
source .venv/bin/activate
python -m tool_selection.eval_retention \
  --checkpoint trained_d2l/gemma_demo/checkpoint-80000/pytorch_model.bin \
  --data-dir $PSCRATCH/tool-lora-data/eval \
  --catalog-file hard_named_24_tools.jsonl \
  --datasets arc_challenge \
  --n 100 \
  --output-root tool_selection/results/retention/
