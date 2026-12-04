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

## Planned training after retention and sample review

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

No GPU job has been submitted by this preparation module.
