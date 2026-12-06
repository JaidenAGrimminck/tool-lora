#!/bin/bash
set -euo pipefail
trap 'echo "Second-model validation launcher stopped at line $LINENO (exit $?). No automatic retry." >&2' ERR
base="$PSCRATCH/tool-lora"
experiment="$PSCRATCH/tool-lora-direct-validation-recovery"
if [[ -e "$experiment/tmp/direct_validation_recovery/submission.json" ]]; then
  echo 'A validation submission was already attempted; inspect its receipt and scheduler before retrying.' >&2
  exit 1
fi
git -C "$base" fetch origin farhan/direct-validation-recovery >&2
target=$(git -C "$base" rev-parse FETCH_HEAD)
if [[ ! -e "$experiment" ]]; then
  git -C "$base" worktree add --detach "$experiment" "$target" >&2
else
  if [[ -n "$(git -C "$experiment" status --porcelain)" ]]; then
    echo 'Unexpected changes in the new validation worktree; stopped before submission.' >&2
    exit 1
  fi
  git -C "$experiment" merge --ff-only "$target" >&2
fi
for name in .venv trained_d2l; do
  if [[ ! -e "$experiment/$name" && ! -L "$experiment/$name" ]]; then
    ln -s "$base/$name" "$experiment/$name"
  fi
done
cd "$experiment"
export HF_HOME="$PSCRATCH/huggingface"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONUNBUFFERED=1
export PYTHONPATH="$PWD/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
CUDA_VISIBLE_DEVICES='' .venv/bin/python -m unittest -b tool_selection.tests.test_direct_validation_recovery >&2
.venv/bin/python -u -m tool_selection.direct_validation_recovery submit >&2
