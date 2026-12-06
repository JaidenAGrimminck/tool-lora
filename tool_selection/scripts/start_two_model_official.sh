#!/bin/bash
# Save this script to a file before running; all child stdin is closed explicitly.
set -euo pipefail
trap 'echo "Fresh two-model evaluation stopped at line $LINENO (exit $?). No automatic retry." >&2' ERR
base="$PSCRATCH/tool-lora"
experiment="$PSCRATCH/tool-lora-two-model-official"
if [[ -e "$experiment/tmp/two_model_official/submission.json" ]]; then
  echo 'A two-model evaluation submission was already attempted; inspect its receipt and scheduler.' >&2
  exit 1
fi
printf '%s\n' 'Preparing a NEW allocation: both fixed models, three GPU-hours total, no training.' >&2
git -C "$base" fetch origin farhan/two-model-official >&2
target=$(git -C "$base" rev-parse origin/farhan/two-model-official)
if [[ ! -e "$experiment" ]]; then
  git -C "$base" worktree add --detach "$experiment" "$target" >&2
else
  if [[ -n "$(git -C "$experiment" status --porcelain)" ]]; then
    echo 'Unexpected tracked/unignored changes in the fresh evaluation worktree; stopped.' >&2
    exit 1
  fi
  git -C "$experiment" merge --ff-only "$target" >&2
fi
cd "$experiment"
export HF_HOME="$PSCRATCH/huggingface"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONUNBUFFERED=1
export PYTHONPATH="$PWD/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
eval_python=$(python3 tool_selection/scripts/ensure_eval_runtime.py "$experiment" "$base" </dev/null)
printf 'Verified Python executable: %s\n' "$eval_python" >&2
printf '%s\n' 'Running CPU checks before requesting any GPU...' >&2
CUDA_VISIBLE_DEVICES='' "$eval_python" -u -m unittest -b tool_selection.tests.test_eval_runtime tool_selection.tests.test_two_model_official </dev/null >&2
printf '%s\n' 'CPU checks returned. Starting checkpoint/data preflight and one-time submission...' >&2
"$eval_python" -u -m tool_selection.two_model_official submit </dev/null >&2
# Independent system-Python verification prevents another silent-success launcher.
python3 - <<'PY'
import json
from pathlib import Path
receipt=Path('tmp/two_model_official/submission.json')
if not receipt.is_file():
    raise SystemExit('ERROR: Python returned without writing a submission receipt. No job ID is confirmed.')
value=json.loads(receipt.read_text())
if value.get('phase')!='submitted' or not str(value.get('job_id','')).isdigit():
    raise SystemExit('ERROR: receipt has no confirmed job ID; inspect it before retrying.')
print('CONFIRMED two-model official evaluation job ID: '+value['job_id'],flush=True)
print('Fresh allocation: one A10080GB; THREE GPU-hours maximum TOTAL; both1600-case tests; no training.',flush=True)
PY
