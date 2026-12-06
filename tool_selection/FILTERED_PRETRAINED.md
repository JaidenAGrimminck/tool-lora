# Direct filtered adaptation from released D2L

The user authorized **nine additional GPU-hours** for this new job, independently
of the existing continuation's nine-hour cap: eighteen combined maximum.

This is a NEW independent job in `$PSCRATCH/tool-lora-filtered-from-pretrained`
on branch `farhan/filtered-from-pretrained`. It does not edit the running
continuation job 62710694, its source, optimizer, data or checkpoints.
Two separate jobs can be submitted; the scheduler decides when each gets a GPU.
If they overlap, each has its own A100 and their allocated GPU-hours add together.

## Starting point and fixed data

Start with the existing released `gemma_demo/checkpoint-80000/pytorch_model.bin`
D2L hypernetwork, **zero tool-domain optimizer steps**, a fresh optimizer/scheduler,
and the original seed. This is not random initialization of Gemma or D2L. Gemma
and the context encoder stay frozen; only the hypernetwork is updated.

Use the existing 60,284 filtered training examples directly, with no preceding
225,575-example domain-adaptation run. Reuse exact verified tokenized/packed data,
including question-only Gemma prompts and full catalogs supplied to the
hypernetwork. No new cleaning, data synthesis, labels, or official evaluation
examples are used. Original files remain read-only.

Apply the existing standard adaptation recipe: learning rate 4e-5, 20 warmup steps,
constant rate thereafter, batch one and eight accumulation steps, seed 5470, same
CE/L1 objective, LoRA configuration, packing and NEFTune. The later-stage
continuation used 1e-5 without a new warmup; therefore this is a practical direct
adaptation experiment, not a comparison isolating initialization alone. Report
all differences and cumulative training exposure/cost. The already meta-trained
released D2L is the starting baseline, not an untrained model.

## Budget and selection

An explicit **additional** cap is required: `--gpu-hours 5` means this job alone
gets at most five GPU-hours. Together with the existing nine-hour job, their
maximum is fourteen GPU-hours. `--gpu-hours 9` would permit eighteen combined.
No additional cap is inferred from an earlier experiment. The code accepts whole
caps of 3 through 9 hours, one GPU, including initialization, all validation and
backup. Up to 3,000 updates are attempted, with at most six hours of training and
at least 90 minutes reserved for later phases; shorter caps may yield fewer steps.
No automatic retry or requeue is submitted.

Save every 250 updates, retaining all expected saves. Score the fixed 512
training-derived development examples, starting with the released model and then
saved 500-step intervals (latest first if time is tight). Ties retain the earlier
checkpoint; the released model remains eligible if training fails to improve
validation. Optional reporting compares released versus selected on the existing
842 reporting-validation rows. These have been used before and are not a new
untouched holdout. No official test files or detailed official errors are opened.

The epoch-boundary correction from the continuation is used. CPU checks must
verify matching resumed/uninterrupted batches, model weights and optimizer moments
before any GPU submission. New runtime guards require step zero, no resume path
and an empty optimizer state on training start. No optimizer or RNG state from a
previous tool-training run is loaded.

## Launch while already logged into Perlmutter

Launch with the authorized nine-hour ADDITIONAL cap:

```bash
git -C "$PSCRATCH/tool-lora" fetch origin farhan/filtered-from-pretrained
git -C "$PSCRATCH/tool-lora" show FETCH_HEAD:tool_selection/scripts/start_filtered_pretrained.sh | bash -s -- --gpu-hours 9
```

This creates the separate worktree, reuses the existing environment and pretrained
weights, runs all mandatory tests on CPU, verifies data/caches and hashes released
weights, checks Slurm policy, and submits once. Do not rerun after receiving a job
ID. Logging out does not cancel the batch job. Launching directly from Perlmutter
does not download a receipt to the Mac; receipt and plan remain in
`tmp/filtered_pretrained/` in the new worktree.

Mac helper (same explicit cap):

```bash
bash ~/Desktop/tool-lora-audit/accuracy-investigation/start-filtered-pretrained.sh --gpu-hours 9
```

## Monitor and preserve

```bash
cd "$PSCRATCH/tool-lora-filtered-from-pretrained"
squeue -j JOB_ID
.venv/bin/python -m tool_selection.filtered_pretrained monitor JOB_ID
tail -n 30 filtered-pretrained-JOB_ID.out
sacct -X -j JOB_ID -S 2026-12-05 --format=JobID,State,Elapsed,ExitCode
```

Results: `direct_outputs/job-JOB_ID/`. Full training checkpoints are in this NEW
worktree's `train_outputs/runs/direct_filtered*/checkpoint-*/`. Selected and latest
full trained checkpoints and JSON metadata/predictions are automatically copied
with SHA256 verification to:

```text
/global/cfs/cdirs/m4999/farhan-data/farhan-filtered-pretrained/job-JOB_ID/
```

If the released baseline wins validation selection, `checkpoints/selected/pretrained/`
contains its weights, without inventing an optimizer state. `checkpoints/latest/`
still contains the full newly trained model and resume state. The manifest records
which case applies. Official accuracy requires a separate later authorization.
