# Tool LoRA — Efficient hypernetwork training for compiled tool adapters

**Cornell CS 5470 (Fall 2026), Team 1:** Anant Gupta, Jaiden Grimminck, Jimmy Mulosmani,
Farhan Mashrur · **Advisor:** Jamal Hashim

Tool-using LLMs are normally told which tools exist by pasting the whole tool catalog
(names, descriptions, argument schemas) into every prompt. That costs context, prefill
time, and KV-cache memory on every request. **Doc-to-LoRA (D2L)** offers an alternative:
a hypernetwork reads the catalog once and generates a LoRA adapter, so the base model
"knows" its tools without them being in the prompt.

This project asks: **how little additional hypernetwork training is needed for D2L
adapters to select tools accurately, and how much serving cost do they save compared
with putting the catalog in the prompt?** The task is tool *selection* only — pick the
right tool for a query; calling it is out of scope.

## Start here for the submission

Clone the submitted code bundle, which includes the pinned Farhan branches:

```bash
git clone -b main /path/to/tool-lora-submission-code.bundle tool-lora-submission
cd tool-lora-submission
git bundle verify /path/to/tool-lora-submission-code.bundle
```

Run these checks from the checkout root with Python 3.10 or newer. They use only
the standard library and the committed test fixtures:

```bash
python3 -S -B -m unittest \
  tool_selection.tests.test_pinned_dataset \
  tool_selection.tests.test_constrained_selection \
  tool_selection.tests.test_schema_prompts \
  tool_selection.tests.test_scoring \
  tool_selection.tests.test_setup1 \
  tool_selection.tests.test_setup2
```

For the full CPU suite, use an environment with PyTorch, PyArrow, Transformers and
Tokenizers. Run `python3 -B -m unittest discover -s tool_selection/tests`. The full
suite does not download model weights or require a GPU. The [Perlmutter setup
below](#running-on-perlmutter) is for Linux with CUDA; its locked GPU dependencies
are not the macOS CPU test environment.

The separate `tool-lora-poster-final-20261206.zip` contains the older analysis,
figures and run archives. Extract it into its own directory and follow
`poster_analysis/README.md` there to regenerate the figures with Python 3.12+,
NumPy and Matplotlib. It does not contain Farhan's 7,000-update predictions. See
[PROJECT_STATUS.md](PROJECT_STATUS.md) for the comparison and the
[reproducibility record](docs/FARHAN_7000_REPRODUCIBILITY.md) for the checkpoint
digest and archive checksums. The supplemental vLLM, serving and retention
launchers are separate from the poster analysis.

## The four setups

All setups use the same base model, `google/gemma-2-2b-it`, and the same evaluation data.

| # | Setup | How the model learns the tools | Status |
|---|---|---|---|
| 1 | Prompt catalog | Full tool catalog in the prompt, no adapter | **Done** on the official eval set |
| 2 | Pretrained D2L | Adapter from the released `gemma_demo` hypernetwork, no extra training | **Done** on the official eval set |
| 3 | Further-trained D2L | Adapter after continued hypernetwork training on tool-calling data | Farhan's optimized checkpoint: **46.9375%** reported at 7,000 additional updates |
| 4 | Reduced-training D2L | Same as 3 with a reduced training budget (steps, data, batch size, LR) | Jimmy's separate original checkpoint sweep is archived |

## Evaluation data

The official evaluation set is provided by Jamal on Perlmutter at
`/global/cfs/cdirs/m4999/studentdata/tool-lora`: **8 files × 200 questions**.

- **Catalog sizes:** 4, 8, 16, and 24 tools per question.
- **`random_anonymous`:** random distractors; tools are named `tool_a`, `tool_b`, …
- **`hard_named`:** similar-looking distractors with descriptive names.
- Accuracy = exact match with `correct_tool`, reported **per file**.
- Adapter setups may put tool **names** in the prompt, but no other part of the schemas.

Copy the files into `$PSCRATCH`; `tool_selection/jamal_data.py` loads them and checks
them against the frozen hashes in `tool_selection/data/jamal_eval_SHA256SUMS`.
The set is built from BFCL questions, so **BFCL must not be used for training**.

## Results so far

### Setup 1 — Gemma 2-2B with the full catalog in the prompt

| Tools | Random anonymous | Hard named | Prompt tokens | Time to first token (median) | KV cache / request |
|---:|---:|---:|---:|---:|---:|
| 4 | 98.5% | 90.0% | ~620 | 42–64 ms | 64 MiB |
| 8 | 98.5% | 80.5% | ~1,180 | 67–102 ms | ~120 MiB |
| 16 | 97.0% | 78.0% | ~2,315 | 158–187 ms | ~235 MiB |
| 24 | 96.5% | 73.5% | ~3,440 | 238–261 ms | ~350 MiB |

Full tables, 95% confidence intervals, and graphs:
[`tool_selection/results/setup_1_prompt_catalog/20261103T234659Z_candidate_constrained/report/RESULTS.md`](tool_selection/results/setup_1_prompt_catalog/20261103T234659Z_candidate_constrained/report/RESULTS.md)

### Setup 2 — released pretrained `gemma_demo` D2L

| Tools | Random anonymous | Hard named | Setup 1 random | Setup 1 named |
|---:|---:|---:|---:|---:|
| 4 | 31.0% | 67.5% | 98.5% | 90.0% |
| 8 | 18.5% | 51.0% | 98.5% | 80.5% |
| 16 | 8.5% | 39.5% | 97.0% | 78.0% |
| 24 | 5.5% | 35.0% | 96.5% | 73.5% |

Setup 2 achieved **32.1% overall (513/1,600)** with 100% valid selections. Anonymous
accuracy was only modestly above uniform chance and declined with catalog size, while
descriptive tool names provided a large but insufficient semantic shortcut. This shows
that the released general-purpose hypernetwork does not reliably bind tool schemas to
opaque names without tool-selection training.

Full predictions, timings, 95% confidence intervals, and graph:
[`tool_selection/results/setup_2_pretrained_gemma_demo_official/20261105T223508Z_candidate_constrained/report/RESULTS.md`](tool_selection/results/setup_2_pretrained_gemma_demo_official/20261105T223508Z_candidate_constrained/report/RESULTS.md)

The earlier 87.5% BFCL v3 `multiple` result remains an archived sanity check only; it
used smaller 2–4-tool catalogs and is not comparable to the official eight-file table.

### Farhan's optimized D2L continuation

The development-selected checkpoint at **7,000 additional optimizer updates** from the
released hypernetwork scored a reported **751/1,600 (46.9375%)** on the frozen official
evaluation. Farhan's earlier query-only checkpoint at 5,000 updates scored **677/1,600
(42.3125%)**, a descriptive difference of **+4.625 percentage points**.

| Tools | Random anonymous, 7,000 | Hard named, 7,000 |
|---:|---:|---:|
| 4 | 89.5% | 76.0% |
| 8 | 44.5% | 52.0% |
| 16 | 20.5% | 39.5% |
| 24 | 15.5% | 38.0% |

The archived 5,000-update run used query-only prompts with the full catalog
internalized and candidate-constrained greedy decoding. The pinned 7,000-update
evaluator specifies the same protocol. Only the 7,000-update checkpoint was
provided; the reported score could not be checked against predictions. Jimmy's
original FlashAttention sweep is a separate experiment. See the
[comparison table](PROJECT_STATUS.md#farhans-optimized-d2l-continuation) and
[reproducibility record](docs/FARHAN_7000_REPRODUCIBILITY.md).

## Repository layout

| Path | What it is |
|---|---|
| `tool_selection/jamal_data.py` | Loader for the official evaluation files (shared by all setups) |
| `tool_selection/setup1_prompt_catalog.py` | Setup 1 evaluator |
| `tool_selection/report_setup1.py` | Tables and graphs for a setup 1 run |
| `tool_selection/setup2_pretrained_d2l.py` | Setup 2 official evaluator |
| `tool_selection/report_setup2.py` | Setup 2 confidence intervals and graph |
| `tool_selection/run_eval.py`, `backends.py`, … | Archived setup 2 BFCL sanity-check harness |
| `tool_selection/scripts/` | Perlmutter Slurm scripts |
| `tool_selection/results/` | Saved runs: predictions, summaries, manifests, reports |
| `docs/advisor_meeting_notes.md` | Scope and guidance from Jamal |
| `src/ctx_to_lora/`, `train.py`, `configs/` | Upstream D2L code (hypernetwork, training) |

## Running on Perlmutter

The following is the Linux/CUDA setup for Perlmutter model replay. It requires
access to the course dataset on CFS and to gated Gemma weights. Use only trusted
checkpoints; the legacy D2L loader deserializes Python objects. Check the
published SHA-256 before loading archived weights.

One-time setup on a login node, from `$PSCRATCH` (use your existing checkout if
you cloned the bundle):

```bash
git clone git@github.com:JaidenAGrimminck/tool-lora.git && cd tool-lora
uv venv --python 3.10 --seed && uv sync --frozen --python 3.10
uv pip install tokenizers==0.21.0
uv pip install 'https://github.com/Dao-AILab/flash-attention/releases/download/v2.7.4.post1/flash_attn-2.7.4.post1+cu12torch2.6cxx11abiFALSE-cp310-cp310-linux_x86_64.whl'
uv pip install flashinfer-python==0.2.2 --index-url https://flashinfer.ai/whl/cu124/torch2.6
export HF_HOME=$PSCRATCH/huggingface          # add to ~/.bashrc
.venv/bin/huggingface-cli login               # account must accept the Gemma 2 license
.venv/bin/huggingface-cli download google/gemma-2-2b-it
.venv/bin/huggingface-cli download SakanaAI/doc-to-lora \
  --revision 7514da3cf18439265aef805f2a00170199e44456 --local-dir trained_d2l \
  --include 'gemma_demo/checkpoint-80000/pytorch_model.bin' 'gemma_demo/args.yaml'
mkdir -p $PSCRATCH/tool-lora-data/eval
cp /global/cfs/cdirs/m4999/studentdata/tool-lora/* $PSCRATCH/tool-lora-data/eval/
```

Run setup 1 (GPU node; use an interactive 80 GB node or the batch script):

```bash
salloc -A m4999_g -C "gpu&hbm80g" -q shared_interactive -N 1 --gpus 1 -c 32 -t 01:00:00
HF_HUB_OFFLINE=1 .venv/bin/python -m tool_selection.setup1_prompt_catalog \
  --data-dir $PSCRATCH/tool-lora-data/eval            # add --limit 5 for a quick check
.venv/bin/python -m tool_selection.report_setup1 \
  tool_selection/results/setup_1_prompt_catalog/<run>/summary.json
```

Or as a batch job: `sbatch tool_selection/scripts/perlmutter_setup1.slurm`.

Run setup 2 with the released pretrained hypernetwork:

```bash
sbatch --export=ALL,EVAL_LIMIT=2 tool_selection/scripts/perlmutter_setup2.slurm
sbatch tool_selection/scripts/perlmutter_setup2.slurm
.venv/bin/python -m tool_selection.report_setup2 \
  tool_selection/results/setup_2_pretrained_gemma_demo_official/<run>/summary.json
```

Run setup 3+ evaluation independently per record with `tool_selection.eval_adapter`.
For sequential reuse and CSV exports, use the legacy `eval_adapter_batched` entry
point below. It builds one adapter per identical full catalog within each file, with
one request at a time. The manifests report how often a catalog was reused.

**Interactive (quick check):**

```bash
salloc -A m4999_g -C "gpu&hbm80g" -q shared_interactive -N 1 --gpus 1 -c 32 -t 00:30:00
HF_HUB_OFFLINE=1 .venv/bin/python -m tool_selection.eval_adapter_batched \
  --checkpoint /path/to/pytorch_model.bin \
  --experiment-id setup_3_my_training \
  --data-dir "$PSCRATCH/tool-lora-data/eval" \
  --limit 20
```

**Batch job submission:**

```bash
sbatch --export=ALL,CHECKPOINT=/path/to/pytorch_model.bin,EVAL_LIMIT=2 \
  tool_selection/scripts/eval_batched.sh
```

Query-only is the evaluation default. For a prompt match with `tool_sel_v1`, use
`--prompt-mode names_only --training-prompt-version adapter_names_only_v1` (or the
equivalent `PROMPT_MODE` and `TRAINING_PROMPT_VERSION` Slurm exports). See the
[Perlmutter verification checklist](tool_selection/AUDIT_VERIFICATION.md) before
comparing corrected runs with older results.

**Output files** (in `tool_selection/results/<experiment-id>/<timestamp>/`):

- `predictions_*.jsonl` — per-file predictions with all metrics
- `results_analysis.csv` — combined results: input prompts, outputs, predictions, ground truth
- `results_analysis_*.csv` — per-file CSV for analysis
- `summary.json` — aggregate accuracy, timing, memory stats
- `manifest.json` — checkpoint, model, git state, environment

**CSV column reference:** [`tool_selection/CSV_SCHEMA.md`](tool_selection/CSV_SCHEMA.md) documents all columns (inputs, outputs, timing, memory) and includes analysis examples.

## Upstream Doc-to-LoRA

This repository is built on the official Doc-to-LoRA implementation by Sakana AI
([code](https://github.com/SakanaAI/doc-to-lora), [paper](https://arxiv.org/abs/2602.15902)),
included with its full history under the MIT license. The original README — installation,
pretrained checkpoints, Python API, demo, and paper experiments — is preserved at
[`docs/UPSTREAM_D2L_README.md`](docs/UPSTREAM_D2L_README.md).

```bibtex
@inproceedings{charakorn2026doctolora,
  title       ={Doc-to-Lo{RA}: Learning to Instantly Internalize Contexts},
  author      ={Rujikorn Charakorn and Edoardo Cetin and Shinnosuke Uesaka and Robert Tjarko Lange},
  booktitle   ={Forty-third International Conference on Machine Learning},
  year        ={2026},
  url         ={https://openreview.net/forum?id=iW1oBBO72S}
}
```
