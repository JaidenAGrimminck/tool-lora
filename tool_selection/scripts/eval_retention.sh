#!/bin/bash
#SBATCH --account=m4999_g
#SBATCH --constraint=gpu&hbm80g
#SBATCH --qos=shared
#SBATCH --ntasks=1
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=32
#SBATCH --time=01:00:00
#SBATCH --output=eval-retention-%j.out
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=trashgimmulosmani@gmail.com

# QLoRA-style capability-retention sweep: base Gemma (measured once) vs each
# checkpoint's hypernetwork-generated adapter, on 100 ARC-Challenge questions.
#
# Compute nodes have no internet: prefetch the dataset ONCE on a login node first:
#   export HF_HOME=$PSCRATCH/huggingface
#   cd $PSCRATCH/tool-lora && source .venv/bin/activate
#   python -m tool_selection.eval_retention --download --datasets arc_challenge

export HF_HOME=$PSCRATCH/huggingface
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1

cd $PSCRATCH/tool-lora
source .venv/bin/activate
python -m tool_selection.eval_retention \
  --checkpoint-glob 'train_outputs/runs/Nov30_11-34-34_nid008496_62315143_34a76975/checkpoint-*/pytorch_model.bin' \
  --data-dir $PSCRATCH/tool-lora-data/eval \
  --catalog-file hard_named_24_tools.jsonl \
  --datasets arc_challenge \
  --n 100 \
  --output-root tool_selection/results/retention/
