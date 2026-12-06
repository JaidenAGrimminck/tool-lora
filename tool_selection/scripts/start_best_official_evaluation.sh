#!/bin/bash
set -euo pipefail
trap 'echo "Official evaluation launcher stopped at line $LINENO (exit $?). No automatic retry." >&2' ERR
base="$PSCRATCH/tool-lora"
experiment="$PSCRATCH/tool-lora-best-official-evaluation"
if [[ -e "$experiment/tmp/best_official_evaluation/submission.json" ]]; then
  echo 'An official evaluation submission was already attempted; inspect receipt and scheduler before retrying.' >&2
  exit 1
fi
git -C "$base" fetch origin farhan/best-official-evaluation >&2
target=$(git -C "$base" rev-parse FETCH_HEAD)
if [[ ! -e "$experiment" ]]; then
  git -C "$base" worktree add --detach "$experiment" "$target" >&2
else
  if [[ -n "$(git -C "$experiment" status --porcelain)" ]]; then
    echo 'Unexpected changes in the official-evaluation worktree; no submission.' >&2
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
CUDA_VISIBLE_DEVICES='' .venv/bin/python -m unittest -b tool_selection.tests.test_best_official_evaluation >&2
.venv/bin/python -u -m tool_selection.best_official_evaluation submit >&2
if [[ ${BEST_RECEIPT_STDOUT:-0} == 1 ]]; then
  exec .venv/bin/python - <<'PY'
from pathlib import Path
import sys,tarfile
root=Path('tmp/best_official_evaluation')
with tarfile.open(fileobj=sys.stdout.buffer,mode='w|gz') as archive:
    for name in ('plan.json','submission.json','scheduler_preflight.json'):
        archive.add(root/name,arcname='best-official-submission/'+name)
PY
fi
