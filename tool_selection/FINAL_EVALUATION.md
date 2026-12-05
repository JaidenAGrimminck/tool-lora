# Final official evaluation of two fixed models

The user explicitly authorized measuring both completed models on the full official
evaluation set after training and validation selection were complete. The earlier
restriction remains in force for training: do not modify the test set, mine its
errors to construct training examples, or select checkpoints/hyperparameters from
these results. This job performs measurement only.

- Old model: filtered4500, validation-selected4500 total updates.
- New model: filtered5000, lower-LR continuation selected by validation,5000 updates.
- Because total training steps differ, this comparison does not isolate the
  learning-rate effect; the earlier matched-step validation comparison did that.
- SHA256 model identities come from the verified preparation/backup manifests.
- Both: same eight frozen files,200 examples each,1600 examples per model.
- Same Gemma base, question-only prompt, seed5470, candidate-constrained greedy
  decoder and no Flash Attention. The existing sequential evaluator is unchanged.
- One A10080GB, three-hour total Slurm ceiling, no requeue or automatic retry.
- No model training, data cleaning, candidate mining or hyperparameter changes.

CPU preflight validates both checkpoints and full frozen input checksums/schema/counts
before submitting. The source guard prevents version changes while queued/running.
Each GPU subprocess flushes output and exits to avoid shutdown hangs; partial JSONL
predictions are preserved on failure or timeout. Comparison verifies paired record
identity, raw correctness, complete counts and matching evaluation manifests.
It reports per-file, anonymous, hard-named and overall accuracy, plus the existing
exploratory query-cluster bootstrap uncertainty. Those are test measurements,
distinct from earlier512/842 validation results.

Outputs: `final_outputs/job-JOB_ID/`, including `comparison.json`, `RESULTS.txt`,
full manifests and raw predictions. Completed outputs are checksum-verified and
copied to `/global/cfs/cdirs/m4999/farhan-data/farhan-final-evaluation/job-JOB_ID/`.
Checkpoint files and evaluation inputs remain unchanged.

Mac submission:

```bash
bash ~/Desktop/tool-lora-audit/accuracy-investigation/start-final-evaluation.sh
```

Perlmutter status:

```bash
cd "$PSCRATCH/tool-lora-final-evaluation"
.venv/bin/python -m tool_selection.final_evaluation monitor JOB_ID
tail -n 30 final-evaluation-JOB_ID.out
```

Download completed results on the Mac:

```bash
bash ~/Desktop/tool-lora-audit/accuracy-investigation/download-final-evaluation.sh
```
