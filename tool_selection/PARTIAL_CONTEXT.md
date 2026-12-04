# Partial-context tool selection

This evaluator asks whether a small explicit catalog improves tool-selection accuracy while D2L still internalizes the full catalog. It does not train anything, and it does not use `eval_adapter_batched.py`.

Run it from the repository root with the existing `.venv`. `get_tokenizer` loads `chat_templates/` by a relative path.

## Modes

`--model-mode plain` loads Gemma with `peft_config=None`. It does not call `ModulatedPretrainedModel.from_state_dict` or `internalize`. Reading the checkpoint still unpickles its config objects on CPU so the base-model name can be read; those weights are dropped before Gemma is loaded.

`--model-mode d2l` loads the hypernetwork and, on every example, internalizes `render_adapter_context`: one unmodified JSON line per tool, in file order, with no preamble. That string does not change with `--context-mode`. The hypernetwork and context encoder stay on GPU for the whole run. The generated adapter is reset after each example.

`--context-mode` changes only the explicit user turn:

| Mode | Explicit catalog |
| --- | --- |
| `query_only` | Instruction and user request only. Same text as `eval_adapter`. |
| `names_only` | Tool names, one per line. No descriptions and no parameter schemas. |
| `descriptions_only` | Descriptions in catalog order, numbered. No name labels and no schemas. |
| `names_desc_16` | Name plus each description truncated to 16 tokenizer tokens. |
| `names_desc_32` | Same, with a 32-token description budget. |
| `names_desc_full` | Name plus the full description. No schemas. |
| `full_catalog` | Same user text as setup 1's `render_prompt`. |

The instruction and `User request:` lines are identical in every mode. `--description-token-budget` is accepted only for `names_desc_16` and `names_desc_32`, and it replaces that mode's default. Truncation encodes each original description with the Gemma prompt tokenizer (`add_special_tokens=False`), keeps the first N tokens, and decodes them. It does not call a summary model and it does not read `correct_tool`. If decoding re-encodes to more than N tokens, whole tokens are dropped until the text fits. The budget is per description, not for the whole catalog.

`descriptions_only` still exposes position: line 1 is the first catalog tool. A name that already appears inside a description is left there. The candidate constraint always uses the full ordered tool names, including when the prompt has no names, so plain and D2L decoding stay matched.

## Metrics

Each JSONL row records exact-match `correct`, `valid`, model-visible `prompt_tokens`, `explicit_catalog_tokens`, `full_catalog_block_tokens`, and `full_catalog_prompt_tokens`. The last of those is the chat-templated `full_catalog` prompt for the same record, counted without a second generation. `prompt_reduction_fraction` is the savings against that matched prompt.

`internalize_seconds` is 0 in plain mode. `ttft_seconds`, `tpot_seconds`, and `total_seconds` use the same logits-processor timing as `eval_adapter`.

`workflow_peak_gpu_memory_bytes` is the max of the internalization window and the generation window. `generation_peak_gpu_memory_bytes` is the peak after a reset taken once internalization has finished. Both include weights already on the GPU. In D2L mode that includes the hypernetwork and the context encoder, so neither number is isolated serving memory. `summary.json` repeats this in `memory_note`.

Invalid parses stay in the accuracy denominator. A failed example aborts the process before `summary.json` is written. JSONL for a finished file is flushed as that file runs; the current file can be partial if generation raises.

## Why plain `full_catalog` is not the Group 1 number

Group 1 (89.0625%) uses one user turn, the Hub chat template, and eager attention. Eager attention is the path that applies Gemma 2 logit soft-capping. This evaluator uses the `eval_adapter` wrap for both model modes: an empty system turn, the repo jinja template, `add_special_tokens=False`, and flash attention unless `--no-flash-attn` is set. The `full_catalog` user text matches setup 1. The tokens and the attention implementation do not. Use the same `--no-flash-attn` setting for any plain-versus-D2L pair.

`query_only` D2L is the cell that should match `eval_adapter` on the same checkpoint, files, limit, and seed.

## Outputs

```text
tool_selection/results/<experiment-id>/<UTC>_<model>_<context>[_budgetN][_limitN]/
  predictions_<stem>.jsonl
  by_condition/predictions_<stem>.csv
  predictions_combined.csv
  summary.json
  manifest.json
```

`summary.json` has `overall`, `per_file`, `by_condition` (`random_anonymous` and `hard_named` when those files were run), and `by_catalog_size`. `manifest.json` records the checkpoint, modes, seed, chat template, attention implementation, command, git commit, data SHA-256, package versions, GPU, and Slurm ids.

`--limit N` keeps the first N records of each selected file after the whole file is checksum-verified.

## Local tests

```bash
python -m unittest tool_selection.tests.test_partial_context
```

These tests do not load a checkpoint or use a GPU.

## Perlmutter

Submit from the clone at `$PSCRATCH/tool-lora`. `CHECKPOINT` is required. Data defaults to `$PSCRATCH/tool-lora-data/eval`. The array default is tasks `0-13` with concurrency 2 and a 4-hour limit. `sbatch --array` and `--time` override those.

Tasks `0-6` are `plain`. Tasks `7-13` are `d2l`. Inside each block the order is `query_only`, `names_only`, `descriptions_only`, `names_desc_16`, `names_desc_32`, `names_desc_full`, `full_catalog`. D2L query-only is `--array=7`.

Smoke, two examples per file, one task at a time:

```bash
sbatch --array=0-13%1 --time=00:30:00 \
  --export=ALL,CHECKPOINT=/path/to/pytorch_model.bin,EVAL_LIMIT=2,EXPERIMENT_ID=partial_context_smoke \
  tool_selection/scripts/eval_partial_context.sh
```

Full sweep, for you to launch when you want it:

```bash
sbatch --array=0-13%2 --time=04:00:00 \
  --export=ALL,CHECKPOINT=/path/to/pytorch_model.bin,EXPERIMENT_ID=partial_context \
  tool_selection/scripts/eval_partial_context.sh
```

Optional exports: `FILES` (space-separated official filenames), `DATA_DIR`, `DESCRIPTION_TOKEN_BUDGET`, `NO_FLASH_ATTN=1`, `SEED`, `OUTPUT_ROOT`. Scale the time limit from the smoke run's per-example time before a full D2L plus `full_catalog` task. That task still internalizes the whole catalog and also prefill the long prompt.

`DESCRIPTION_TOKEN_BUDGET` applies only to `names_desc_16` and `names_desc_32`
(array tasks 3, 4, 10, and 11). The other tasks keep their usual prompt format.
Partial context's `names_only` uses a list with one name per line; the adapter
evaluator's legacy `names_only` reproduces the original comma-separated prompt.

One cell without the array:

```bash
.venv/bin/python -m tool_selection.eval_partial_context \
  --checkpoint "$CHECKPOINT" \
  --experiment-id partial_context_smoke \
  --model-mode d2l \
  --context-mode query_only \
  --data-dir "$PSCRATCH/tool-lora-data/eval" \
  --limit 2
```

## Agreement with the sequential evaluator

```bash
.venv/bin/python -m tool_selection.eval_adapter \
  --checkpoint "$CHECKPOINT" \
  --experiment-id query_only_reference \
  --data-dir "$PSCRATCH/tool-lora-data/eval" \
  --limit 2

.venv/bin/python -m tool_selection.eval_partial_context \
  --checkpoint "$CHECKPOINT" \
  --experiment-id partial_context_agreement \
  --model-mode d2l \
  --context-mode query_only \
  --data-dir "$PSCRATCH/tool-lora-data/eval" \
  --limit 2

.venv/bin/python -m tool_selection.compare_partial_predictions \
  --reference tool_selection/results/query_only_reference/<run> \
  --candidate tool_selection/results/partial_context_agreement/<run>
```

The command exits non-zero unless record ids, `predicted_tool`, and `raw_output` match. Use the same `--no-flash-attn` flag on both commands if you set it.

## Assumptions and limits

- Scoring is an exact tool-name match. Anything `parse_free_form` cannot resolve is incorrect and is counted.
- Catalogs are not truncated to fit the window. An over-long prompt raises.
- Query-only agreement is not checked on CPU. Run the comparison above on Perlmutter.
- Plain `full_catalog` is a matched control against D2L, not a rerun of Group 1.
- D2L memory numbers include the resident hypernetwork.
- No training is started by these commands.
