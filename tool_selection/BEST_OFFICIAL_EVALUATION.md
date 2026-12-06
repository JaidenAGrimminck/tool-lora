# Full official evaluation of the frozen best checkpoint

The user explicitly requested: “Take the best checkpoint and do the full eval
accuracy set test.” This supersedes the proposed unfinished 842-row reporting
retry. That reporting-only retry was not submitted. This job measures official
accuracy of exactly ONE model, selected before official measurement:

- 7,000 total tool-domain training steps; filtered-stage checkpoint counter 3500.
- Selected using the existing 512 development rows: 240/512 = 46.875%.
- Verified source backup:
  `/global/cfs/cdirs/m4999/farhan-data/farhan-extended-continuation/job-62710694/recovery-20261206T054533168387Z/checkpoints/selected/checkpoint-3500/pytorch_model.bin`

No training, new data, cleaning, or selection between checkpoints using official
results occurs. All eight frozen official files are evaluated, 200 records each,
1,600 total. The full catalog goes into the hypernetwork; adapted Gemma receives
only the shared instruction and query. Use seed5470, candidate-constrained greedy
decoding, no Flash Attention, and the original `eval_adapter` evaluator. These
match the earlier official 4,500/5,000-step comparison settings.

## Allocation accounting

The failed original job62710694 used26,261 seconds (07:17:41) on one GPU. Read
actual Slurm accounting during CPU preflight and permit at most90 further GPU
minutes, rounded down if less original budget remains. At the recorded usage,
original plus this evaluation is at most31,661 seconds = 08:47:41, below the
nine-hour first-experiment cap. Waiting in queue consumes no allocated GPU-hours.

One A10080GB, 32CPUs, default host RAM, no requeue/automatic retry. The second
independent training job62725451 is unchanged. Its separate nine-hour cap remains.
The launcher refuses if a reporting-only retry receipt already exists, preventing
unaccounted simultaneous retries against the original budget.

## Failure protection

The original SIGBUS cause is not established. The controller stays stdlib/lightweight;
all model/native imports execute in an isolated worker with Python faulthandler
and native-stack diagnostics enabled. Copy the hash-verified model to temporary
node-local storage before loading. Predictions are flushed per record by the same
standard evaluator. The controller records counts and preserves partial files
and worker diagnostics even if the worker crashes. This improves recoverability;
it does not claim to establish or resolve the underlying SIGBUS cause.

## Submit once on Perlmutter

```bash
git -C "$PSCRATCH/tool-lora" fetch origin farhan/best-official-evaluation
git -C "$PSCRATCH/tool-lora" show FETCH_HEAD:tool_selection/scripts/start_best_official_evaluation.sh | bash
```

This creates a NEW worktree at `$PSCRATCH/tool-lora-best-official-evaluation`,
reuses the existing environment/weights links, runs CPU tests, verifies frozen
checkpoint and all eight official inputs, checks Slurm policy, then submits once.
Do not run it again after an actual job ID appears. No extra login is necessary
when running this from an already logged-in Perlmutter shell.

Alternatively from the Mac:

```bash
bash ~/Desktop/tool-lora-audit/accuracy-investigation/start-best-official-evaluation.sh
```

Use only ONE launch method. The Mac helper downloads and verifies the receipt.
No job is submitted merely by preparing this code/package.

## Monitor and read full accuracy

```bash
cd "$PSCRATCH/tool-lora-best-official-evaluation"
squeue -j JOB_ID
python3 -m json.tool official_outputs/job-JOB_ID/status.json
tail -n 30 official_outputs/job-JOB_ID/worker.txt
sacct -X -j JOB_ID -S 2026-12-05 --format=JobID,State,Elapsed,ExitCode
```

After complete:

```bash
python3 -m json.tool official_outputs/job-JOB_ID/report.json
```

The report recomputes accuracy from all1,600 predictions, rejects incomplete or
mismatched outputs, and gives every catalog/style result, anonymous and hard-named
averages, and overall accuracy. The same200 questions recur across eight variants;
they are not1,600 independent questions. Do not present the earlier46.875%
development score as official accuracy.

Outputs and diagnostics are copied with SHA256 verification to:
`/global/cfs/cdirs/m4999/farhan-data/farhan-best-official-evaluation/job-JOB_ID/`.
The verified model backup remains separate and is never modified.

Mac result download after completion:

```bash
bash ~/Desktop/tool-lora-audit/accuracy-investigation/download-best-official-evaluation.sh
```
