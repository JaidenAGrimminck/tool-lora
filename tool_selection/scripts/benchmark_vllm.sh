#!/bin/bash
#SBATCH --account=m4999_g
#SBATCH --constraint=gpu&hbm80g
#SBATCH --qos=shared
#SBATCH --ntasks=1
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=32
#SBATCH --time=00:45:00
#SBATCH --output=benchmark-vllm-%j.out
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=trashgimmulosmani@gmail.com

# vLLM serving benchmark: D2L (query-only + rank-8 LoRA) vs full catalog in context.
# Measures TTFT/TPOT under vLLM across catalog sizes. Latency uses a shape-correct
# LoRA (values don't affect latency); accuracy comes from the HF eval.
#
# RUN THE SMOKE TEST FIRST (interactively) to confirm vLLM loads the Gemma-2 LoRA
# and that RequestOutput.metrics is populated, before submitting the full job:
#   salloc -A m4999_g -C 'gpu&hbm80g' -q interactive -t 00:20:00 --gpus 1
#   export HF_HOME=$PSCRATCH/huggingface HF_HUB_OFFLINE=1
#   cd $PSCRATCH/tool-lora && source .venv/bin/activate
#   python -u -m tool_selection.benchmark_vllm --data-dir $PSCRATCH/tool-lora-data/eval \
#       --sizes 4 --num-prompts 2

export HF_HOME=$PSCRATCH/huggingface
export HF_HUB_OFFLINE=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_USE_V1=0   # V0 engine populates RequestOutput.metrics (TTFT/TPOT); V1 does not in offline mode

cd $PSCRATCH/tool-lora
source .venv/bin/activate

echo "############ START: $(date) ############"
python -u -m tool_selection.benchmark_vllm \
  --model google/gemma-2-2b-it \
  --data-dir $PSCRATCH/tool-lora-data/eval \
  --sizes 4 8 16 24 \
  --num-prompts 32 \
  --rank 8 \
  --out tool_selection/results/vllm/vllm_serving.csv
echo "############ DONE: $(date) ############"
