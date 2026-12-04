# Validation-only continuation

This separate experiment is authorized for **one A10080GB and eight GPU-hours total**,
including all validation, training, initialization and the optional decoding pilot.
No official evaluation inputs or detailed official predictions are opened. Original
datasets, models, caches and the prior worktree are read-only inputs.

The previous experiment saved six checkpoints per arm. Its single-call training
completed roughly half an epoch. Training loss was still falling, and the original
128-example development score fell by only three net answers from additional1000
to1500. This does not establish a plateau or overfitting.

## Fixed protocol

1. CPU preflight hashes both complete additional1000/additional1500 single-call
   checkpoints and the exact prior tokenized and packed Arrow caches. It verifies
   the unchanged60284/1354 parquets. The pinned original environment is reused.
   Saved disk fingerprints and post-load fingerprints are recorded separately:
   HF restores formatting during loading, which can change its metadata fingerprint.
   Exact Arrow/state file hashes protect disk identity; runtime fingerprints and
   row counts must match the CPU-verified loaded datasets.
2. Expand the original128 development examples to a deterministic, balanced512
   selection set:64 per catalog-size/name group. All original128 stay in selection.
   The remaining842 validation examples are reserved for confirmation. Neither
   partition is an official test set; tool definitions can overlap training.
3. Compare the parent3500 model and saved additional1000/additional1500 models
   on the512 selection examples. Choose the best resumable checkpoint from the
   latter two; retain the parent as a reference and possible final winner.
4. Restore the full selected training checkpoint: model weights, optimizer moments,
   scheduler, Trainer step/data-skip state and RNG. Continue for up to500 updates
   at1e-5. Keep the dataset, exact packing/order, seed, batch/accumulation, objective,
   NEFTune noise and architecture fixed. No synthetic examples are generated.
5. Override optimizer and scheduler learning rates **after** checkpoint restoration;
   verify the effective rate after every update. Record initial restored moments,
   data fingerprint, skipped microbatch count and first resumed input hashes.
6. Evaluate the new checkpoint on the same512 examples; select by that score,
   preferring the parent/earlier checkpoint on ties. If resuming1000 and reaching1500,
   the prior1500 checkpoint supplies a same-horizon constant4e-5 comparison. If
   resuming1500, no matched2000 high-rate control exists; do not claim an isolated
   causal learning-rate benefit.
7. If at least100 minutes remain, compare the new continuation and its old reference
   on the842 confirmation examples. Prefer the same-horizon old1500 reference when
   resuming1000 and reaching1500; otherwise use the resume checkpoint and label
   the comparison as joint additional-training/LR adaptation. Selection remains
   fixed by the512 development examples. No per-example confirmation error mining
   or further tuning is part of this job.
8. If at least32 minutes remain, run a64-example selection-only decoding pilot
   using full candidate-name plus end-of-turn log probability, without length
   normalization. Compare with already-recorded greedy predictions on identical
   examples. This exploratory decoder never changes checkpoint selection or any
   official evaluator. No multi-beam reuse of the single-prefix constraint occurs.

The job can stop earlier or omit optional phases to respect its budget. There is
no automatic retry, requeue, official test run or dataset expansion.

## Resume implementation

`from_pretrained_checkpoint` alone is weights-only adaptation. This experiment also
passes the full directory to `trainer.train(resume_from_checkpoint=...)` with
`ignore_data_skip=False`. It reloads exact cached Arrow data to avoid a different
shuffle/packing. The D2L model is initially constructed from the same SHA-verified
resume weights; its redundant vanilla HF reload is skipped to avoid a second
architecture/configuration reload. Optimizer, scheduler, RNG and
Trainer state restoration remain active.

`train.py` derives the output basename from the original checkpoint parent. The
new working directory ensures the effective output path is inside this separate
worktree; a callback asserts this before any update. The old checkpoint is never
overwritten.

CPU toy tests must run in the remote pinned environment **before sbatch**. They
compare uninterrupted training with genuine resume, including visited examples,
dropout RNG, final weights and AdamW moments; verify the lower rate survives
scheduler updates; and reject missing resume state. Missing test dependencies
fail the preflight instead of silently skipping. No packages are installed.

## Commands

On the Mac, run the prepared helper:

```bash
bash ~/Desktop/tool-lora-audit/accuracy-investigation/start-validation-continuation.sh
```

It creates a separate Perlmutter worktree, runs CPU checks/preparation, tests the
Slurm allocation without allocating GPUs, then submits one eight-hour job and
downloads its receipt. The printed actual job ID differs from the dry-run ID.

On Perlmutter:

```bash
cd "$PSCRATCH/tool-lora-validation-continuation"
squeue -j JOB_ID
.venv/bin/python -m tool_selection.validation_continuation monitor JOB_ID
tail -n 30 validation-continuation-JOB_ID.out
```

Outputs are in `continuation_outputs/job-JOB_ID/`. `report.json` reports validation
results only. Keep previous official test numbers unchanged. Do not update the
worktree while the job is queued/running: the source guard rejects mixed versions.
