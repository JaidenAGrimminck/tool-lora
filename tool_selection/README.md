# Tool-selection baseline: pretrained `gemma_demo` D2L

This directory implements proposal setup **(2)** without changing the experimental
variable: the tool catalog is internalized by the released pretrained D2L hypernetwork,
and the user query contains no tool definitions. The selected tool name is scored by
exact set match.

## Official eight-file result

The official Jamal evaluation completed on all 1,600 examples: **513/1,600 = 32.1%**
overall with 100% valid selections. Accuracy for 4 / 8 / 16 / 24 tools was
**31.0 / 18.5 / 8.5 / 5.5%** for random anonymous names and
**67.5 / 51.0 / 39.5 / 35.0%** for hard named tools.

Run it with `tool_selection/scripts/perlmutter_setup2.slurm`. The full report is at
`tool_selection/results/setup_2_pretrained_gemma_demo_official/20261105T223508Z_candidate_constrained/report/RESULTS.md`.
The BFCL result documented below predates the official dataset and is retained only as
a smaller-catalog sanity check.

## Earlier BFCL sanity check

The full 200-example Perlmutter run completed with **175/200 correct (87.5%)** and a
100% valid-selection rate. Median adapter internalization was 0.855 seconds, median
selection generation was 0.329 seconds, and maximum recorded GPU allocation was
13,541,900,288 bytes (12.61 GiB). Results are in
`tool_selection/results/setup_2_pretrained_gemma_demo/20261103T003340Z_53233ff6d0dc/`.

Accuracy by original catalog size was 88.6% for 2 tools (70/79), 85.9% for 3 tools
(73/85), and 88.9% for 4 tools (32/36). Treat this as a descriptive breakdown, not a
catalog-size scaling experiment; BFCL controls which examples occur at each size.

## Frozen baseline

- Base model: `google/gemma-2-2b-it` (defined by the released checkpoint)
- Hypernetwork: `SakanaAI/doc-to-lora`, `gemma_demo/checkpoint-80000`
- Upstream D2L source commit: `baa85db4d5df9b29d618af432d6ebf28b3ad5a29`
- Evaluation: BFCL v3 `multiple`, pinned revision
  `61fc0608cfd831fcfbbaa676ebdfef0ed963eeda`
- Normalized dataset SHA-256:
  `5294fb87a2cd542e2abf728aa6b911bc52b439da1632f2e6ef2b0fcc10a1319c`
- Examples: 200, each with 2–4 candidate tools and exactly one correct tool
- Seed: 5470
- Selection: greedy candidate-constrained decoding over the exact catalog tool names
- Primary metric: exact tool-selection accuracy

BFCL `simple` is intentionally not used: it supplies only one candidate tool per example,
which would make tool selection trivial. Nemotron and Toucan remain training-only inputs
for setup (3); using them for this evaluation would create avoidable leakage.

Candidate-constrained decoding isolates tool choice from output-format compliance. The
model still sees no catalog text in the query; the candidate constraint only makes it
choose one exact name from the catalog. The same constraint must be used for all four
proposal setups.

## One-time GPU setup

From the repository root on a CUDA machine:

```bash
./install.sh
uv run huggingface-cli login
uv run huggingface-cli download SakanaAI/doc-to-lora \
  --revision 7514da3cf18439265aef805f2a00170199e44456 \
  --local-dir trained_d2l \
  --include 'gemma_demo/checkpoint-80000/pytorch_model.bin'
```

The Hugging Face account must also have accepted the Gemma 2 license. The released
checkpoint loads the base model and a quantized context encoder, so use a CUDA GPU with
enough memory for the upstream example (24 GiB is a practical starting point).

## Run the baseline

```bash
bash tool_selection/scripts/run_baseline.sh
```

For a quick GPU check before all 200 examples:

```bash
bash tool_selection/scripts/run_baseline.sh --limit 2
```

On Perlmutter, prepare the pinned environment, Hugging Face cache, and checkpoint
on the login node using the [repository setup instructions](../README.md#running-on-perlmutter).
Submit the batch job from that checkout. It uses the existing environment and
cache in offline mode. Submit a two-example validation first:

```bash
sbatch --export=ALL,EVAL_LIMIT=2 tool_selection/scripts/perlmutter_baseline.slurm
```

After that succeeds, submit the complete baseline:

```bash
sbatch tool_selection/scripts/perlmutter_baseline.slurm
```

Every run creates an immutable timestamped directory under
`tool_selection/results/setup_2_pretrained_gemma_demo/` containing:

- `predictions.jsonl`: raw output and per-example correctness/timings/memory
- `summary.json`: accuracy and aggregate runtime/memory metrics
- `manifest.json`: exact command, Git commit, environment, and resolved configuration
- `config.json`: a copy of the frozen run configuration

Do not report the smoke backend's output as a baseline. It exists only to test the
file, prompt, scoring, and result-writing path without a GPU.

## Rebuild the pinned dataset

The normalized dataset is committed under `tool_selection/data`. To reproduce it:

```bash
uv run python -m tool_selection.prepare_bfcl \
  --output tool_selection/data/bfcl_v3_multiple.jsonl
```

## Later comparisons

`experiment_registry.json` lists the four proposal setups and their current
status. See [PROJECT_STATUS.md](../PROJECT_STATUS.md) for the two training
trajectories. Matched comparisons keep the dataset, seed, query wording, scoring
and catalog ordering fixed. Only catalog delivery
or the assigned hypernetwork training configuration should change. Catalog-size sweeps
should be added as a separate experiment axis rather than silently modifying this
baseline.

For new training, build `data/raw_datasets/tool_sel_v2` with
`python -m tool_selection.prepare_train_data` and select
`CONFIG=configs/tool_sel/d2l_tool_sel_v2_ce.yaml` in the training job.
The builder records the pinned source revisions and seed in `summary.json`; supply
`--source-revision SOURCE=FULL_SHA` once per source to replay them. Both splits
must pass the overlap checks before publication. The historical `tool_sel_v1`
dataset and its training config use `adapter_names_only_v1`; `tool_sel_v2` uses
`adapter_query_only_v1`. Label the training version explicitly when evaluating a
checkpoint. A query-only evaluation of a legacy checkpoint is a cross-prompt comparison.

See the [Perlmutter verification checklist](AUDIT_VERIFICATION.md) before using
results from the corrected evaluator and benchmarks.

## Retrieval baselines

`tool_selection/eval_retrieval.py` ranks each catalog with BM25 or `BAAI/bge-small-en-v1.5`, then either takes the top tool or reranks that subset. Plain Gemma reranking matches setup 1. Optional D2L reranking matches the adapter chat wrap, internalizes the full catalog, and still cannot emit a tool that was not retrieved. Commands and the CPU-versus-GPU split are in `tool_selection/RETRIEVAL.md`.

