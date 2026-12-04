# Single-call accuracy experiment

This is a separate accuracy experiment on `farhan/single-call-accuracy`. Original
`tool_sel_v1`, the previous query-only pilot, and Jimmy's checkpoints are read-only
inputs. The user authorized a maximum of **eight new GPU-hours**, including the
diagnostic, further training, and evaluation. CPU preparation submits no GPU job.

## What the preparation verifies

`single_call_data.py` verifies the original train/validation SHA-256 hashes, joins
each row to a cached Nemotron/Toucan conversation using `(source, uid)`, and checks
the exact original question and first tool label. It counts calls across the
entire stored conversation, including parallel and repeated calls.

The candidate keeps exactly one recorded call before any user follow-up and
excludes explicit sequential workflows and answer options with identical complete
definitions after removing the name. The workflow screen deliberately does not
reject `and`/`also`, multiple output fields, or physics descriptions such as
“then accelerates.” These rules are conservative proxies; one recorded call
does not guarantee one unambiguous intent. Review the retained sample.

Full catalogs and labels remain unchanged. The names-list prefix is removed from
Gemma's prompts, preserving the question-only protocol. Unicode descriptions are
preserved. No BFCL or new evaluation tools are added.

New datasets are written to:

- `data/raw_datasets/tool_sel_single_call_accuracy_v1/`
- `data/raw_datasets/tool_sel_single_call_random_control_v1/`
- `data/raw_datasets/tool_sel_single_call_diagnostic_v1/`

The random control has the same training-row count in every
source/catalog-size/naming-family/distractor stratum. The two arms use the same
filtered original validation split; it remains name-disjoint, not guaranteed
definition-disjoint. The subsets may overlap. The diagnostic contains at most
64 retained standard-size examples.

`tmp/single_call_accuracy/` records retained/rejected counts, full-conversation
call histograms, source fingerprints, source identity checks, output checksums,
review samples, and a recoverable publication plan. Refuse GPU submission if the
readiness flag is false or sample review reveals unsupported labels.

## CPU preparation

Run from the separate Perlmutter worktree with its existing environment:

```bash
export HF_HOME="$PSCRATCH/huggingface"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
.venv/bin/python -m unittest tool_selection.tests.test_single_call_data
.venv/bin/python -m tool_selection.single_call_data
```

Only cached source datasets are used; no automatic Hub downloads. If caches are
unavailable, the command stops without submitting a GPU. Optional
`--nemotron-source` and `--toucan-source` accept raw local JSONL/parquet or a saved
Hugging Face Dataset directory. The default user cache is also checked offline.
All source IDs must match: do not relax the verification just to get a dataset.

With `--archive-stdout`, progress is redirected to stderr and stdout contains a
small tar.gz review archive. It omits complete datasets and model weights.

## Training after retention and sample review

Both arms will independently start from the **user's existing 3,500-step
question-only hypernetwork**, with fresh optimizer state:

`/global/cfs/cdirs/m4999/farhan-data/farhan-query-only-pilot/job-62534225/checkpoint-3500/pytorch_model.bin`

This is further adaptation for accuracy, not a fresh run from the released
checkpoint or a resume of the old Trainer's dataset position. Keep the optimizer,
prompt, seed and preprocessing consistent across the arms; record additional
steps and actual example/token exposure. The tiny fitting check is separate and
its weights must not initialize the two arms.

Use one A100 80 GB, shared-node QoS, 32 CPUs and queue-default host RAM. Keep
preprocessing serial with batches of 256 and Arrow writers of 128, plus zero
data-loader workers, as in the successful prior pilot. Do not request the rejected
96 GB host-RAM allocation. Use the sequential evaluator, not the known-buggy
batched evaluator. Reserve evaluation time within the eight-hour allocation and
do not automatically retry failed GPU jobs outside the remaining total budget.

The first source-verified preparation retained 63,607 training / 1,409 validation
rows. Subsequent sample review found some polite sequential workflows and generic
thinking-tool positives. `single_call_refine.py` creates separate **v2** datasets
from the verified files, without rescanning raw conversations or changing v1.
It broadens explicit-workflow screening, removes specifically generic thinking
positives, and down-samples the existing random control to the new strata counts.
It preserves multiple-detail requests and multilingual definitions. Thirty-two
diagnostic cases are recorded by source ID and exact text hashes after review by
the primary and independent agents. These are fitting cases, not a benchmark.

Run the bounded experiment from the separate Perlmutter worktree:

```bash
.venv/bin/python -m unittest tool_selection.tests.test_single_call_data tool_selection.tests.test_single_call_train
.venv/bin/python -m tool_selection.single_call_train submit
```

Submission performs CPU refinement and integrity checks, then runs Slurm's
`--test-only` policy check. A saved submission lock prevents duplicate jobs and
automatic retries. It verifies frozen evaluation data and the preserved model's
SHA-256 before requesting a GPU. The job requests exactly one A100 80 GB for at
most eight hours. Queue time uses no GPU allocation.

The GPU job performs:

1. A 32-example diagnostic on the parent, including no-adapter and rotated-alias
   controls. Rotated accuracy is scored against the remapped catalog labels.
   Candidate token IDs are recorded for name-bias analysis.
2. At most 100 fitting steps on the reviewed diagnostic. Its weights are discarded
   from the two main arms. If same-example exact-selection accuracy is below 75%,
   the run stops for inspection. This threshold is an operational check, not a
   claim that low accuracy proves a software bug.
3. Up to 1,500 additional steps per arm, with fresh optimizer states and checkpoints
   every 250 steps. Dynamic phase limits reserve 90 minutes for validation/final
   evaluation and 15 minutes of safety. Actual contexts and token exposure are
   counted, since equal steps do not guarantee equal exposure.
4. A fixed balanced 128-example validation sample. Up to three matching checkpoints
   are compared; fewer are checked if the reserve gets tight. The validation winner
   may be either arm or the unchanged parent; ties prefer the parent/earlier step.
5. A matched-step comparison of both new arms on all eight official files using
   the sequential evaluator. If the parent wins validation, the best evaluated new
   pair is still reported as a diagnostic comparison, not a replacement model.

Monitor from the Perlmutter worktree:

```bash
.venv/bin/python -m tool_selection.single_call_train monitor JOB_ID
squeue -j JOB_ID
tail -n 25 singlecall-accuracy-JOB_ID.out
```

Results and status are stored separately under `accuracy_outputs/job-JOB_ID/`.
Model checkpoints are under new `train_outputs/runs/` directories; the shared
3,500-step parent is never overwritten. The exact planned Git commit and script
are checked before each phase: do not update this worktree while the job is queued
or running. A phase exceeding its deadline stops the job with partial artifacts;
it never automatically requests additional GPU time. Slurm accounting gives the
final exact allocation time; the monitor is a wall-clock estimate.
