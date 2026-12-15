# Project context — Tool LoRA (CS5470)

**Historical midpoint notes (November 2026).** The statuses and next steps below
describe the project after setups 1 and 2. See the [final evidence index](../PROJECT_STATUS.md)
for the completed training, serving and retention experiments.

## Goal
Train the Doc-to-LoRA (D2L) hypernetwork so the LoRA adapters it generates from a
tool catalog let Gemma 2-2B select the right tool without the catalog in the prompt,
and measure the accuracy vs. training-cost trade-off. Tool *selection* only.

## Evaluation (official)
- Jamal's set: `/global/cfs/cdirs/m4999/studentdata/tool-lora`, copied to
  `$PSCRATCH/tool-lora-data/eval`. 8 files × 200 questions:
  4 / 8 / 16 / 24 tools × `random_anonymous` / `hard_named`.
- Score: exact match with `correct_tool`, reported per file.
- Adapter setups: no tool schemas in the prompt; tool names allowed.
- Built from BFCL questions → never train on BFCL.
- Frozen hashes: `tool_selection/data/jamal_eval_SHA256SUMS`;
  loader: `tool_selection/jamal_data.py` (use for every setup).

## Status
| Setup | Status |
|---|---|
| 1. Gemma + full catalog in prompt | Done (Nov 3) — merged to main |
| 2. Pretrained D2L adapter | Done (Nov 5) — official 8-file eval complete |
| 3. Further-trained D2L | Not started |
| 4. Reduced-training D2L | Not started |

Setup 1 results (4 / 8 / 16 / 24 tools):
- Random anonymous: 98.5 / 98.5 / 97.0 / 96.5%
- Hard named: 90.0 / 80.5 / 78.0 / 73.5%
- Prompt ~620 → ~3,440 tokens; TTFT 42 → 238 ms; KV cache 64 → ~350 MiB per request.
- Full report: `tool_selection/results/setup_1_prompt_catalog/20261103T234659Z_candidate_constrained/report/`

Setup 2 results (4 / 8 / 16 / 24 tools):
- Random anonymous: 31.0 / 18.5 / 8.5 / 5.5%
- Hard named: 67.5 / 51.0 / 39.5 / 35.0%
- Overall: 32.1% (513/1,600); valid selections: 100%.
- Full report: `tool_selection/results/setup_2_pretrained_gemma_demo_official/20261105T223508Z_candidate_constrained/report/`
- Interpretation: the pretrained hypernetwork relies heavily on semantic tool names and
  does not reliably bind schemas to opaque labels; continued tool-selection training is
  necessary rather than optional.

## Perlmutter setup (done for fm454)
- Repo: `$PSCRATCH/tool-lora` (cloned over SSH; GitHub key on Perlmutter).
- Env: `.venv` via `uv sync --frozen` + tokenizers 0.21.0, flash-attn 2.7.4, flashinfer 0.2.2.
- `HF_HOME=$PSCRATCH/huggingface` (in `~/.bashrc`); Gemma 2-2B and
  `gemma_demo/checkpoint-80000` downloaded; D2L checkpoint in `trained_d2l/`.
- GPU: account `m4999_g`, 80 GB nodes (`-C "gpu&hbm80g"`);
  interactive: `salloc ... -q shared_interactive --gpus 1`.
- GPU nodes can't download models → set `HF_HUB_OFFLINE=1` in jobs.

## Gotchas found so far
- DeepSpeed hangs Python on exit → scripts end with `os._exit(0)`.
- Gemma 2 needs `attn_implementation="eager"` (logit soft-capping).
- Pasting several commands at once into a stuck prompt breaks things — one step at a time.

## Training notes (for setups 3/4)
- `train.py --from_pretrained_checkpoint=trained_d2l/gemma_demo/checkpoint-80000/pytorch_model.bin`
  continues from the released hypernetwork; Gemma and the context encoder stay frozen.
- Data format: parquet with `context` (catalog), `prompts` (list), `responses` (list).
- Two losses: cross-entropy on the tool name (`--use_kl_loss=False`, simplest) or KL
  distillation (needs teacher logprobs; how gemma_demo was trained).
- Fix before ablations: `save_total_limit` defaults to 2 (raise it); default cosine LR
  makes step-N checkpoints ≠ N-step runs (use `constant_with_warmup`); always pass a
  `.yaml` config (wandb `WANDB_TAGS` crash); defaults assume 8 GPUs.
- Advisor: train on selecting (not calling) tools; similar-format tools but not the
  eval tools; shorter runs / less data are fine; training is the main time cost.

## Next
1. Training data: Nemotron / Toucan → tool-selection examples in D2L's format.
2. Run a 5-step training smoke test on 1 GPU, then the first real setup 3/4 runs.
3. Compare trained checkpoints against the committed setup 1 and setup 2 tables.

## Key dates
Nov 9 midpoint presentation · Nov 25 adapter vs. baseline comparison · Dec 7 final poster.
