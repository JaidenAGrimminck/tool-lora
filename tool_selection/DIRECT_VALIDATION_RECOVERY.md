# Finish direct-filtered validation without retraining

Job62725451 completed3,000 updates directly from released pretrained D2L, then
failed with SIGBUS at the first checkpoint-validation stage. All12 saved model
weights (250 through3,000) and latest full resume state are already SHA-verified
in the CPU recovery backup:

```text
/global/cfs/cdirs/m4999/farhan-data/farhan-filtered-pretrained/job-62725451/recovery-20261206T092913735549Z
```

The only completed development score there is the released pretrained baseline,
112/512 =21.875%. It is not an accuracy measurement of the trained model.

This separate job completes the original intended checkpoint selection. Evaluate
six prespecified500-step checkpoints:3,000 first, then500,1,000,1,500,2,000,2,500.
Use exactly the original512 training-derived development examples in their saved
order, seed5470, original question-only prompt, candidate-constrained greedy
AdapterRunner prediction, and no Flash Attention. No dataset changes, training,
optimizer updates, or official evaluation occur. The prior pretrained result is
reused only after hash, identity/order, count and aggregate checks.

Pick the best measured checkpoint by development accuracy; ties retain the
earlier step, and pretrained remains eligible. All six candidates must finish
before the report declares a selected model. If a worker fails, partial predictions
and diagnostics are preserved and the report does not claim complete selection.
Trained-model best accuracy is listed separately from the pretrained baseline.
This uses existing development rows, not a fresh untouched holdout or official
accuracy. The12 saved weights are retained; this protocol measures the six planned
500-step checkpoints rather than claiming every saved250-step point was scored.

## Compute protection

Original job usage was05:49:32 =20,972 seconds on one GPU. CPU preflight re-reads
actual Slurm accounting and permits at most150 further minutes (less if the
remaining original budget is lower). The original plus maximum recovery is
08:19:32, below the authorized nine-hour second-experiment total.
One A10080GB,32CPUs, default host memory; no automatic requeue/resubmission.
The separate first-model official evaluation and its budget are unchanged.

No SIGBUS cause is claimed. Model loads run in isolated workers with faulthandler
and native-stack diagnostics, using hash-checked node-local model copies.
Predictions are flushed incrementally. On failure, already computed scores,
partial predictions and logs are copied to shared storage with hash verification.
No model weights are changed. All recovered training checkpoints remain available.

## Submit once, from an existing Perlmutter login

```bash
git -C "$PSCRATCH/tool-lora" fetch origin farhan/direct-validation-recovery
git -C "$PSCRATCH/tool-lora" show FETCH_HEAD:tool_selection/scripts/start_direct_validation_recovery.sh | bash
```

The helper creates a new `$PSCRATCH/tool-lora-direct-validation-recovery` worktree,
runs CPU checks, validates the six recovered weights and frozen development input,
checks the original accounting/remaining cap and Slurm policy, then submits once.
Do not resubmit after an actual job ID appears. No GPU is submitted just by
preparing the code. No additional authentication is needed in an existing login.

## Check progress/results

```bash
cd "$PSCRATCH/tool-lora-direct-validation-recovery"
squeue -j JOB_ID
python3 -m json.tool validation_outputs/job-JOB_ID/status.json
sacct -X -j JOB_ID -S 2026-12-05 --format=JobID,State,Elapsed,ExitCode
```

After completion:

```bash
python3 -m json.tool validation_outputs/job-JOB_ID/report.json
```

Worker diagnostics: `validation_outputs/job-JOB_ID/worker-stepSTEP.txt`.
The controller log is `direct-validation-JOB_ID.out`.
Shared results:
`/global/cfs/cdirs/m4999/farhan-data/farhan-filtered-pretrained/job-62725451/validation-recovery-JOB_ID/`.
The report distinguishes the completed candidate set, pretrained score, trained
best score and selected model. This job performs no official test. Any later
full official measurement must use a model fixed before viewing test results.
