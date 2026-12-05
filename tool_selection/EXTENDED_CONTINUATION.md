# Extended continuation: one GPU, nine hours maximum

This is the user's final requested scope: **continue the existing model only**.
The earlier proposals for a second released-D2L arm and a14-hour budget were
superseded. No direct-from-release arm is submitted.

## Evidence before submission

The graphs in `reports/training_review_20261205/` were generated before this job.
`training-and-validation.png` shows the recorded loss curve, fixed512-example
development results, and the earlier842-example confirmation results. No future
accuracy is extrapolated. `official-evaluation-reporting-only.png` records the
previous final official measurements and is not used to design this training run.

The selected5,000-step model completed0.498 filtered-stage epoch. Its latest
500-update continuation's mean loss fell from0.3477 over its first100 updates to
0.32664 over its last100. This supports testing more training, but does not establish
how much unseen accuracy will improve or whether training has plateaued.

## Fixed protocol

- Start with the full verified5,000-step model and its optimizer, scheduler, RNG,
  Trainer step/data position; starting filtered-stage checkpoint counter1500.
- Keep the same60,284 training examples, exact preserved tokenized/packed Arrow
  caches, seed5470, batch1, accumulation8, objective, rank, NEFTune and frozen base.
- Continue at1e-5 for up to3,000 more optimizer updates: at most8,000 total tool-domain
  updates, beyond the released D2L meta-training. No synthetic/new data is added.
- Use one uninterrupted training resume, including native progression through an
  epoch boundary. Save every250 updates and retain up to16 checkpoints, preserving
  all12 expected new saves. Full resume tests must pass on CPU before sbatch.
- Record/save remaining-budget forecasts at checkpoint boundaries. Training gets
  at most six hours within the nine-hour allocation, reserving time for validation
  and verified shared backups. It may stop earlier if throughput is slower.
- Score the fixed512 development examples at saved500-update intervals after
  training. Score the latest checkpoint first if budget is tight. Choose using
  these development scores only, retaining the earlier checkpoint on ties. The
  starting model can win if no measured new checkpoint improves validation.
- If budget remains, compare the starting model and selected model on the existing
  842 reporting-validation examples. These have already been evaluated in the prior
  run and are **reused validation**, not a fresh untouched holdout. Their scores do
  not change checkpoint selection or training.
- No official evaluation files or detailed official predictions are opened. Any
  future official measurement requires a separate explicit request.
- Back up the selected and latest full checkpoints plus results to shared storage
  with SHA256 verification. Source datasets, old checkpoints and worktrees remain
  read-only. No requeue or automatic retry.

The9-GPU-hour ceiling includes initialization, validation, training and backup.
The job may finish sooner. Queue waiting does not consume this GPU allocation.
Before preparing or submitting a job, duplicate receipts and exact source/version,
checkpoint, cache and validation-snapshot identities are checked on CPU.

## Epoch-boundary resume correction

The first launcher attempt at commit `6c13bb4` stopped in the CPU regression test
before calling sbatch. No GPU job or GPU allocation resulted from that attempt.
The test exposed an upstream Transformers 4.51.3 resume issue: after skipping
already processed batches, its batch counter starts at zero while its test for
the final partial accumulation group still uses the original full epoch length.
It also calculates updates per epoch with floor division even though the final
partial group is an optimizer update. This can change training after resuming
across an epoch boundary; it is not a failed GPU or a failed model fit.

`resume_epoch_boundary.py` supplies a narrowly scoped correction for this new
run. It preserves the absolute batch position, counts partial groups with ceiling
division, and records the correct epoch progress. It requires the exact reviewed
upstream loop SHA256 and Transformers 4.51.3, and only supports the one-device,
batch-one, explicit-step configuration used here. Installed libraries and earlier
experiment code/worktrees are not modified. The existing starting checkpoint is
before its first filtered-data epoch boundary, so its step/data position is
compatible with the correction.

Regression tests compare example order, final weights, optimizer moments and
epoch progress with uninterrupted training. They cover crossing an incomplete
accumulation group, resuming again after that boundary, and accumulation of eight
microbatches as in production. All mandatory tests run on CPU in the original
Perlmutter environment before any GPU submission. The learning rate, data,
starting model and nine-hour cap are unchanged.

## Starting checkpoint

```text
/global/cfs/cdirs/m4999/farhan-data/farhan-validation-continuation/job-62627653/backup-20261205T064900Z/checkpoints/filtered/checkpoint-1500/
```

These are trusted D2L hypernetwork weights, not a normal standalone PEFT directory.
The model's official42.3125% is a previously reported measurement, not a score used
to select this continuation schedule.

## Run from the Mac

```bash
bash ~/Desktop/tool-lora-audit/accuracy-investigation/start-extended-continuation.sh
```

Authenticate to Perlmutter using password/OTP. The helper creates the separate
`$PSCRATCH/tool-lora-extended-continuation` worktree, reuses existing environment
links, runs CPU tests with GPUs hidden, verifies inputs, checks Slurm policy with
`sbatch --test-only`, submits once, and downloads a receipt. No new packages are
installed. Do not rerun the launcher after receiving an actual job ID.

## Check on Perlmutter

```bash
cd "$PSCRATCH/tool-lora-extended-continuation"
squeue -j JOB_ID
.venv/bin/python -m tool_selection.extended_continuation monitor JOB_ID
tail -n 30 extended-continuation-JOB_ID.out
```

Completed or failed scheduler status:

```bash
sacct -X -j JOB_ID -S 2026-12-05 --format=JobID,State,Elapsed,ExitCode
```

Outputs: `extended_outputs/job-JOB_ID/`, including `report.json`, validation
predictions, `training_status.json`, configuration and source plan.
Training saves: `train_outputs/runs/filtered/checkpoint-*/` in this NEW worktree.
Shared backup: `/global/cfs/cdirs/m4999/farhan-data/farhan-extended-continuation/job-JOB_ID/`.
Full resumable models are under `checkpoints/selected/` and `checkpoints/latest/`.

Download completed results and exact shared checkpoint location from the Mac:

```bash
bash ~/Desktop/tool-lora-audit/accuracy-investigation/download-extended-continuation.sh
```

## The60k-only alternative

Training the released D2L checkpoint directly on the60k subset is a valid FUTURE
comparison. It starts from the already meta-trained hypernetwork, not from random
Gemma weights. Reusing a subset of the prior225,575-example training pool is normal
continued training, not evaluation leakage. The prior3,500 updates did not establish
that every example in that pool had been seen. Direct filtered-only training might
avoid some noisy broader supervision; prior broader training might help transfer.
The direction is unknown. A fair comparison would hold validation, new compute,
data representation and optimization settings fixed and report different cumulative
training exposure/cost. That alternative is not implemented in this job.
