# Tool LoRA: Efficient hypernetwork training for compiled tool adapters

**[View the poster (PDF)](docs/poster.pdf) · [Trace the results](PROJECT_STATUS.md) · [Reproduce the analysis](#reproduce-the-archived-analysis)**

**Cornell CS 5470, Fall 2026 · Team 1:** Anant Gupta, Jaiden Grimminck,
Jimmy Mulosmani, and Farhan Mashrur. **Advisor:** Jamal Hashim.

We tested whether additional training helps [Doc-to-LoRA (D2L)](https://arxiv.org/abs/2602.15902)
select tools without putting the full catalog in every prompt. A frozen context
encoder reads the catalog, and a trainable hypernetwork generates a LoRA adapter
for a frozen Gemma 2 2B IT model. We continued training on filtered Nemotron and
TOUCAN examples using tool-name cross-entropy and LoRA factor regularization.
The task is to select one tool; we did not generate arguments or execute calls.

**What we found:** At 4,000 updates, Jimmy’s model retained 88.8% of its observed
5,000-update accuracy gain using 20.3% less estimated training time. Plain Gemma
with short descriptions selected the right tool 89.81% of the time, versus
50.06% for Farhan’s adapted model with the same prompt budget. Caching BGE’s
catalog embeddings cut median CPU retrieval time from 545.9 ms to 25.6 ms
with identical rankings.

## Evaluation and results

The official evaluation uses **1,600 BFCL-derived records from 196 distinct
queries**. Each of the eight conditions has 200 records: four catalog sizes
(4, 8, 16, 24 tools) crossed with random distractors and anonymous names
(`random_anonymous`), or similar distractors and descriptive names
(`hard_named`). We score exact tool-name matches. Gemma and D2L decode from the
same candidate names; CLEF-Flash scores options directly, and BGE ranks tools by
embedding similarity. The [dataset loader](tool_selection/jamal_data.py) verifies
the [frozen file hashes](tool_selection/data/jamal_eval_SHA256SUMS).

| Official evaluation configuration | Correct / 1,600 | Accuracy |
|---|---:|---:|
| CLEF-Flash, direct decision | 1,517 | 94.81% |
| BGE-small, cached CPU retrieval | 1,478 | 92.38% |
| Plain Gemma, names + up to 32 description tokens per tool | 1,437 | 89.81% |
| Plain Gemma, matched full-catalog control | 1,426 | 89.13% |
| Farhan's 5,000-update D2L, names + up to 32 description tokens per tool | 801 | 50.06% |
| Farhan's 5,000-update D2L, query only | 677 | 42.31% |

- **Prompt budget:** Plain Gemma's compressed prompt used a median of 322 tokens
  versus 1,846 with the full catalog (82.6% fewer), with an observed accuracy
  difference of +0.69 percentage points (paired 95% interval: −1.02 to +2.44).
  At the same query-only budget, D2L improved over plain Gemma by 10.50 points.
  With names alone, the adapter helped on random anonymous catalogs (+20.13
  points) and hurt on hard named catalogs (−16.25 points). The full catalog was
  internalized by D2L at each prompt budget.
- **Jimmy's original training sweep:** 38.69% at 4,000 updates versus 39.69%
  at 5,000. The earlier checkpoint retained 88.8% of the observed gain over
  the pretrained checkpoint in that sweep, with 20.3% less estimated additional
  training time. This is a retrospective comparison from one training run.
- **Farhan's training comparisons:** At 4,500 updates, single-call filtering
  reached 41.31% versus 37.50% for the random control on the official set.
  At 5,000 updates, a lower learning rate for the final 500 updates scored
  45.61% versus 40.38% on a separate 842-example confirmation validation set.
- **BGE cache:** Cold and warm runs returned identical rankings. In those runs,
  loading cached catalog embeddings reduced median CPU retrieval time from
  545.9 ms to 25.6 ms. The cold run includes building the catalog indexes.

**Later Farhan continuation (reported):** The development-selected checkpoint
at **7,000 additional optimizer updates** was reported at **751/1,600
(46.9375%)**, versus **677/1,600 (42.3125%)** for the archived 5,000-update
query-only checkpoint: a descriptive **+4.625 percentage points**. The selected
checkpoint's path and checksum are recorded, but the official run manifest and
raw predictions are unavailable. No paired interval or new systems or
partial-context measurements are available for this checkpoint. See the
[per-condition comparison](PROJECT_STATUS.md#farhans-optimized-d2l-continuation)
and the [pinned code and checkpoint record](docs/FARHAN_7000_REPRODUCIBILITY.md).

The archived paired intervals are pointwise and describe sampling across 196
query clusters. We did not repeat training across seeds, and external models
may have seen BFCL. Timing scopes and hardware vary across methods. The adapter
reuse evaluator recorded zero cache hits, so it does not measure warm-adapter
performance. The [experiment record](PROJECT_STATUS.md) also links to the earlier
prompt-catalog and released D2L baselines.

## Reproduce the archived analysis

**In the repository:** Browse the [findings](poster_analysis/findings.md),
[figure set](poster_analysis/final_figures/), and [run provenance](poster_analysis/results/poster_provenance.json).
The repository includes the analysis code and its outputs. The course submission
ZIP additionally contains the eight raw input archives needed to regenerate them.

**In the offline ZIP:** Extract `tool-lora-submission.zip` into an empty directory
and open this README. From the directory containing it, verify the files **before**
regenerating outputs: `shasum -a 256 -c SHA256SUMS` (Linux: `sha256sum -c SHA256SUMS`).
Then follow the [six analysis commands](poster_analysis/README.md#reproduce-locally)
using Python 3.12+ with NumPy and Matplotlib installed. They validate 17,600
sweep predictions across eleven checkpoints and regenerate five figures. No
network, GPU, Git clone, or course storage is needed for this replay.

**Quick check in either format:** These 22 evaluator tests need only Python 3.10+
and the standard library:

```bash
python3 -S -B -m unittest \
  tool_selection.tests.test_pinned_dataset \
  tool_selection.tests.test_constrained_selection \
  tool_selection.tests.test_schema_prompts \
  tool_selection.tests.test_scoring \
  tool_selection.tests.test_setup1 \
  tool_selection.tests.test_setup2
```

For the full CPU suite, install PyTorch, PyArrow, Transformers and Tokenizers in
a local environment and run `python3 -B -m unittest discover -s tool_selection/tests`.

**Source history:** The ZIP records the full submission commit in `COMMIT.txt`.
To inspect the five historical Farhan branches offline, run
`git clone -b main ./tool-lora-submission-code.bundle /path/to/new-checkout`
from the extracted directory. To rebuild the ZIP from a full checkout with those
commits available, run `python3 scripts/package_submission.py /path/to/tool-lora-poster-final-20261206.zip`
from the repository root on the committed `main` branch. The packager verifies
the December 6 input and writes to `submission-outputs/<full-commit>/`.

## Running on Perlmutter

Model replay is separate from analysis replay. From a clean checkout on a
Perlmutter login node, use the Linux/CUDA environment below. The model and data
downloads require access to gated Gemma weights and the course CFS allocation.
The legacy D2L loader deserializes Python objects; load trusted checkpoints and
verify their recorded SHA-256 first.

```bash
uv venv --python 3.10 --seed
uv sync --frozen --python 3.10
uv pip install tokenizers==0.21.0
uv pip install 'https://github.com/Dao-AILab/flash-attention/releases/download/v2.7.4.post1/flash_attn-2.7.4.post1+cu12torch2.6cxx11abiFALSE-cp310-cp310-linux_x86_64.whl'
uv pip install flashinfer-python==0.2.2 --index-url https://flashinfer.ai/whl/cu124/torch2.6
export HF_HOME="$PSCRATCH/huggingface"
.venv/bin/huggingface-cli login
.venv/bin/huggingface-cli download google/gemma-2-2b-it
.venv/bin/huggingface-cli download SakanaAI/doc-to-lora \
  --revision 7514da3cf18439265aef805f2a00170199e44456 --local-dir trained_d2l \
  --include 'gemma_demo/checkpoint-80000/pytorch_model.bin' 'gemma_demo/args.yaml'
mkdir -p "$PSCRATCH/tool-lora-data/eval"
cp /global/cfs/cdirs/m4999/studentdata/tool-lora/*.jsonl "$PSCRATCH/tool-lora-data/eval/"
```

The [original plain Gemma](tool_selection/scripts/perlmutter_setup1.slurm) and
[released D2L](tool_selection/scripts/perlmutter_setup2.slurm) launchers replay
the proposal baselines. See the method guides for
[matched prompt budgets](tool_selection/PARTIAL_CONTEXT.md),
[BGE retrieval](tool_selection/RETRIEVAL.md),
[CLEF-Flash](tool_selection/DECISION_MODEL.md), and
[adapter parity and reuse](tool_selection/AUDIT_VERIFICATION.md). The last guide
also covers training data preparation and overlap checks. Model replay can
depend on the original hub snapshot and environment; the results archive is
the source for the comparisons above.

## Upstream

This project builds on Sakana AI's [Doc-to-LoRA](https://github.com/SakanaAI/doc-to-lora)
implementation. The [upstream README](docs/UPSTREAM_D2L_README.md) preserves the
original installation, API, and citation. See the [MIT license](LICENSE).
