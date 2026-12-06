#!/bin/bash
# Bootstrap a separate worktree; require an explicit NEW GPU-hour cap.
set -euo pipefail
trap 'echo "Direct-filtered launcher stopped at line $LINENO (exit $?). No automatic retry." >&2' ERR
if [[ ${1:-} != --gpu-hours || ! ${2:-} =~ ^[3-9]$ || $# != 2 ]]; then
  echo 'Usage: bash start_filtered_pretrained.sh --gpu-hours 5 (additional hours; choose 3 through 9)' >&2
  exit 2
fi
hours=$2
base="$PSCRATCH/tool-lora"
experiment="$PSCRATCH/tool-lora-filtered-from-pretrained"
if [[ -e "$experiment/tmp/filtered_pretrained/submission.json" ]]; then
  echo 'A submission was already attempted; inspect the receipt and scheduler before retrying.' >&2
  exit 1
fi
git -C "$base" fetch origin farhan/filtered-from-pretrained >&2
target=$(git -C "$base" rev-parse FETCH_HEAD)
if [[ ! -e "$experiment" ]]; then
  git -C "$base" worktree add --detach "$experiment" "$target" >&2
else
  if [[ -n "$(git -C "$experiment" status --porcelain)" ]]; then
    echo 'Unexpected changes in the NEW direct-filtered worktree; stopped before submission.' >&2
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
CUDA_VISIBLE_DEVICES='' ACCELERATE_USE_CPU=true REQUIRE_RESUME_TESTS=1 \
  .venv/bin/python -m unittest -b tool_selection.tests.test_validation_continuation tool_selection.tests.test_validation_resume tool_selection.tests.test_extended_continuation tool_selection.tests.test_filtered_pretrained >&2
.venv/bin/python -m tool_selection.filtered_pretrained submit --gpu-hours "$hours" >&2
if [[ ${DIRECT_RECEIPT_STDOUT:-0} == 1 ]]; then
  exec .venv/bin/python - <<'PY'
import sys,tarfile
from pathlib import Path
root=Path('tmp/filtered_pretrained')
with tarfile.open(fileobj=sys.stdout.buffer,mode='w|gz') as archive:
    for name in ('plan.json','submission.json','scheduler_preflight.json'):
        archive.add(root/name,arcname='filtered-pretrained-submission/'+name)
PY
fi
