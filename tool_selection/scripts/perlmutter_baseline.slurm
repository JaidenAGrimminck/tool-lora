#!/bin/bash
#SBATCH --job-name=d2l-tool-eval
#SBATCH --account=m4999_g
#SBATCH --constraint=gpu
#SBATCH --qos=shared
#SBATCH --ntasks=1
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=32
#SBATCH --time=02:00:00
#SBATCH --output=/pscratch/sd/a/agupt/doc-to-lora-tool-selection/tool_selection/results/slurm-%j.out
#SBATCH --error=/pscratch/sd/a/agupt/doc-to-lora-tool-selection/tool_selection/results/slurm-%j.err

set -euo pipefail

ROOT=/pscratch/sd/a/agupt/doc-to-lora-tool-selection
export HF_HOME=/pscratch/sd/a/agupt/huggingface
export UV_CACHE_DIR=/pscratch/sd/a/agupt/uv-cache
export UV_PYTHON=/pscratch/sd/a/agupt/sysml-hw2/bin/python3.10
export HF_HUB_ENABLE_HF_TRANSFER=1
export PATH=/pscratch/sd/a/agupt/bin:$PATH

mkdir -p /pscratch/sd/a/agupt/bin "$UV_CACHE_DIR" "$ROOT/tool_selection/results"

if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | \
    env UV_INSTALL_DIR=/pscratch/sd/a/agupt/bin sh
fi

cd "$ROOT"
uv sync --frozen
uv pip install --python "$ROOT/.venv/bin/python" tokenizers==0.21.0
uv pip install --python "$ROOT/.venv/bin/python" \
  'https://github.com/Dao-AILab/flash-attention/releases/download/v2.7.4.post1/flash_attn-2.7.4.post1+cu12torch2.6cxx11abiFALSE-cp310-cp310-linux_x86_64.whl'
uv pip install --python "$ROOT/.venv/bin/python" flashinfer-python==0.2.2 \
  --index-url https://flashinfer.ai/whl/cu124/torch2.6

"$ROOT/.venv/bin/huggingface-cli" download SakanaAI/doc-to-lora \
  --revision 7514da3cf18439265aef805f2a00170199e44456 \
  --local-dir trained_d2l \
  --include 'gemma_demo/checkpoint-80000/pytorch_model.bin'

nvidia-smi

eval_args=(
  --config tool_selection/configs/setup_2_gemma_demo_baseline.json
)
if [[ -n "${EVAL_LIMIT:-}" ]]; then
  eval_args+=(--limit "$EVAL_LIMIT")
fi
if [[ -n "${CATALOG_ORDER_SEED:-}" ]]; then
  eval_args+=(--catalog-order-seed "$CATALOG_ORDER_SEED")
fi

if [[ "${ROBUSTNESS_MODE:-0}" == "1" ]]; then
  "$ROOT/.venv/bin/python" -m tool_selection.run_robustness \
    --config tool_selection/configs/setup_2_gemma_demo_baseline.json
else
  "$ROOT/.venv/bin/python" -m tool_selection.run_eval "${eval_args[@]}"
fi
