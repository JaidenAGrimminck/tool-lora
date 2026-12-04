#!/bin/bash
# Config E only. Do not point VENV at tool-lora/.venv.
# The A-D script does not call this file.
#
#   sbatch --time=01:00:00 \
#     --export=ALL,WORKLOAD=/path/to/workload.jsonl,OUTPUT=/path/to/prefix_on.json,VENV=$PSCRATCH/tool-lora-vllm,PREFIX_CACHE=on \
#     tool_selection/scripts/benchmark_prefix_cache.sh
#SBATCH --job-name=prefix-cache
#SBATCH --account=m4999_g
#SBATCH --constraint=gpu&hbm80g
#SBATCH --qos=shared
#SBATCH --ntasks=1
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=32
#SBATCH --time=01:00:00
#SBATCH --output=slurm-%x-%j.out

set -euo pipefail

export HF_HOME="${HF_HOME:-$PSCRATCH/huggingface}"
export HF_HUB_OFFLINE=1

cd "$PSCRATCH/tool-lora"

if [[ -z "${WORKLOAD:-}" || -z "${OUTPUT:-}" || -z "${PREFIX_CACHE:-}" ]]; then
  echo "WORKLOAD, OUTPUT and PREFIX_CACHE (on or off) are required" >&2
  exit 1
fi
if [[ -z "${VENV:-}" ]]; then
  echo "VENV must be a separate environment, not .venv" >&2
  exit 1
fi

"$VENV/bin/python" -m tool_selection.benchmark_prefix_cache \
  --workload "$WORKLOAD" \
  --output "$OUTPUT" \
  --prefix-cache "$PREFIX_CACHE" \
  --model "${MODEL:-google/gemma-2-2b-it}" \
  --seed "${SEED:-5470}"
