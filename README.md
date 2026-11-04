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

## The four setups

All setups use the same base model, `google/gemma-2-2b-it`, and the same evaluation data.

| # | Setup | How the model learns the tools | Status |
|---|---|---|---|
| 1 | Prompt catalog | Full tool catalog in the prompt, no adapter | **Done** on the official eval set |
| 2 | Pretrained D2L | Adapter from the released `gemma_demo` hypernetwork, no extra training | Preliminary run on BFCL; official eval set pending |
| 3 | Further-trained D2L | Adapter after continued hypernetwork training on tool-calling data | Not started |
| 4 | Reduced-training D2L | Same as 3 with a reduced training budget (steps, data, batch size, LR) | Not started |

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

### Setup 2 — pretrained D2L (preliminary, not on the official set)

175/200 = **87.5%** on 200 BFCL v3 `multiple` questions (2–4 tools each). Details in
[`PROJECT_STATUS.md`](PROJECT_STATUS.md) and [`tool_selection/README.md`](tool_selection/README.md).
This is a sanity check only; it is not comparable to the setup 1 table above.

## Repository layout

| Path | What it is |
|---|---|
| `tool_selection/jamal_data.py` | Loader for the official evaluation files (shared by all setups) |
| `tool_selection/setup1_prompt_catalog.py` | Setup 1 evaluator |
| `tool_selection/report_setup1.py` | Tables and graphs for a setup 1 run |
| `tool_selection/run_eval.py`, `backends.py`, … | Setup 2 evaluator (BFCL baseline) |
| `tool_selection/scripts/` | Perlmutter Slurm scripts |
| `tool_selection/results/` | Saved runs: predictions, summaries, manifests, reports |
| `docs/advisor_meeting_notes.md` | Scope and guidance from Jamal |
| `src/ctx_to_lora/`, `train.py`, `configs/` | Upstream D2L code (hypernetwork, training) |

## Running on Perlmutter

One-time setup on a login node, from `$PSCRATCH`:

```bash
git clone git@github.com:JaidenAGrimminck/tool-lora.git && cd tool-lora
uv venv --python 3.10 --seed && uv sync --frozen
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
