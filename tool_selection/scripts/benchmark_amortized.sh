#!/bin/bash
#SBATCH --account=m4999_g
#SBATCH --constraint=gpu&hbm80g
#SBATCH --qos=shared
#SBATCH --ntasks=1
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=32
#SBATCH --time=02:00:00
#SBATCH --output=benchmark-amortized-%j.out
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=trashgimmulosmani@gmail.com

# Amortized-serving benchmark: repeats one fixed catalog per size over a request
# sweep (configs A/B/C/D). C/D reuse the adapter, so you get real cache hits and
# an amortized-cost curve + break-even point. Verifies the "amortized D2L serving"
# item your poster lists as unverified. Inference only -- no training.

export HF_HOME=$PSCRATCH/huggingface
export HF_HUB_OFFLINE=1

cd $PSCRATCH/tool-lora
source .venv/bin/activate

echo "############ START: $(date) ############"
python -u -m tool_selection.benchmark_adapter_reuse \
  --checkpoint train_outputs/runs/Nov30_11-34-34_nid008496_62315143_34a76975/checkpoint-5000/pytorch_model.bin \
  --data-dir $PSCRATCH/tool-lora-data/eval \
  --experiment-id setup3_amortized_5000 \
  --sizes 4 8 16 24 \
  --requests 1 2 4 8 16 32 \
  --trials 3 --warmup 2 \
  --output-root tool_selection/results/
echo "############ DONE: $(date) ############"
