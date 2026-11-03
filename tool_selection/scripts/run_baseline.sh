#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

if [[ ! -f trained_d2l/gemma_demo/checkpoint-80000/pytorch_model.bin ]]; then
  echo "Missing trained_d2l/gemma_demo/checkpoint-80000/pytorch_model.bin" >&2
  echo "Run the pinned checkpoint download command in tool_selection/README.md." >&2
  exit 2
fi

uv run python -m tool_selection.run_eval \
  --config tool_selection/configs/setup_2_gemma_demo_baseline.json "$@"

