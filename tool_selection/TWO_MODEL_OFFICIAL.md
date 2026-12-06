# Fresh official evaluation of both fixed saved models

Latest user authorization: use a NEW allocation and evaluate both job1 and job2.
This replaces the unsubmitted leftover-budget launchers and the separate second-model
checkpoint-validation recovery. Do not launch those older workflows as well.

Exactly two checkpoints are fixed BEFORE official testing:

| Tag | Source training job | Tool-domain updates | Choice |
|---|---|---:|---|
| continued7000 | 62710694 | 7000 | Best on512 development rows (46.875%) |
| direct3000 | 62725451 | 3000 | Latest completed checkpoint; validation-best is unknown |

Both full checkpoint backups are already verified in shared project storage. The
CPU preflight pins each checkpoint to its recovery-manifest SHA256. No weights are
changed. There is no training, new data, filtering, or official-error-driven model
selection. Both models use Gemma2-2B-IT and the same original question-only evaluator:
full tool catalog into the hypernetwork, instruction/query only into adapted Gemma,
seed5470, constrained greedy decoding, no Flash Attention. All eight frozen official
files are used,200 cases each,1,600 per model. This follows the earlier successful
three-hour two-model final-evaluation workflow. The checkpoints have different
training histories and update counts; their difference does not isolate one knob.

## Fresh compute

One NEW A10080GB allocation,32CPUs/default host RAM, three hours TOTAL for both
sequential evaluations, including initialization and backup. Old allocation usage
does not restrict this new job. Each model has an80-minute worker deadline, with
ten minutes reserved globally for reporting/backup. No automatic retry or requeue.
If one model fails, preserve its progress/trace and still attempt the other fixed
model within the three-hour cap. Never report partial cases as full accuracy.

## Runtime health and the silent launcher

The prior launcher returned without printing tests or a job ID. Its cause is not
yet established. The new launcher verifies that Python really executes code and
returns a machine-readable marker; exit code zero with no marker is a FAILURE.
It then verifies CPU imports and a CPU tensor operation with the original pinned
Torch2.6.0/Transformers4.51.3/Accelerate1.6.0/Datasets3.6.0. No GPU is allocated until
those checks and the source/model/input checks succeed.

If the old interpreter fails execution, the helper prepares a private CPython3.10.22
installation and venv under this worktree's ignored `tmp/eval_runtime/`. It reuses
the existing Python3.10 package files via a new `.pth` file and repeats the checks.
It does NOT replace the original interpreter, environment or package files.
It uses uv's documented isolated Python installation directory:
https://docs.astral.sh/uv/reference/environment/#uv_python_install_dir
If package checks fail, print the error and stop before GPU submission rather than
silently returning. Runtime diagnostics remain in `tmp/eval_runtime/health.json`.
No GPU/model inference occurs during these CPU probes.

Launch from a SAVED script, closing child stdin explicitly. This avoids handing a
launcher source pipe to child processes. After submission, independent system
Python verifies that a real receipt/job ID exists. Native model work runs only in
isolated workers with faulthandler; node-local checkpoint copies are hash-checked,
predictions flushed per row and copied with verification to shared storage.
The original SIGBUS cause is not claimed to be solved by these protections.

## Run on the existing Perlmutter login

Copy all three lines:

```bash
git -C "$PSCRATCH/tool-lora" fetch origin farhan/two-model-official
git -C "$PSCRATCH/tool-lora" show origin/farhan/two-model-official:tool_selection/scripts/start_two_model_official.sh > "$PSCRATCH/start-two-model-official.sh"
bash "$PSCRATCH/start-two-model-official.sh"
```

This uses a separate `$PSCRATCH/tool-lora-two-model-official` worktree. CPU tests,
checkpoint/input SHA checks and Slurm policy verification run first. Then submit
ONE new official-evaluation job. Do not rerun after receiving its confirmed ID.
The batch job survives logout. No job is created by merely preparing these files.

Alternatively, the Mac helper authenticates once and downloads a verified receipt:

```bash
bash ~/Desktop/tool-lora-audit/accuracy-investigation/start-two-model-official.sh
```

Use only one launch path. Both operate the same duplicate guard.

## One command for status and both accuracy tables

```bash
python3 "$PSCRATCH/tool-lora-two-model-official/tool_selection/scripts/show_two_model_results.py"
```

This uses working system Python, consults Slurm, displays last saved counts and
prints full per-file/category accuracy when available. No model or GPU is loaded.

Raw results: `official_outputs/job-JOB_ID/report.json`.
Logs: `two-official-JOB_ID.out`, plus `official_outputs/job-JOB_ID/worker-MODEL.txt`.
Runtime: `tmp/eval_runtime/health.json` and `python_path.txt`.
Shared verified outputs:
`/global/cfs/cdirs/m4999/farhan-data/farhan-two-model-official/job-JOB_ID/`.
Model backups remain separate and unchanged. Official results are final measurement;
512-row development accuracy is not the same metric. The same200 base questions
repeat across eight variants, so1,600 cases are not independent base questions.
