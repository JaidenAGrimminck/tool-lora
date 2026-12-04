# CLEF-Flash decision baseline

Pure evaluation of [Cloudflare/clef-flash](https://huggingface.co/Cloudflare/clef-flash) on the official eight-file tool-selection set. The model reads the original user query as the decision state and scores every catalog tool as one choice. It does not generate text. This does not train anything, and it does not use `eval_adapter_batched.py` or the D2L `.venv`.

Run the unit tests from the repository root with any Python that has PyTorch installed. They do not download weights or use a GPU.

```bash
python -m unittest tool_selection.tests.test_decision_model
```

## Pin

| Item | Value |
| --- | --- |
| Model | `Cloudflare/clef-flash` |
| Revision | `22b75507981345858dd152fbd9a6f8c0c4068b0a` |
| License | Apache-2.0 |
| Base model | `Qwen/Qwen3.5-9B`, Apache-2.0 |
| Parameters | 9,409,813,744 BF16 on the model card; the run records the loaded count |
| Encoder | vendored `joint_schema_model.py`, SHA-256 `0e304cf7c6500e8bb59bef7e2afd2c6373f82596dfb3b57d1aa93c175e2dc3a3` |
| Context used | 16,384 tokens (`encode_record`'s default). A record that does not fit aborts the run |
| Attention | `sdpa`. FlashAttention is not enabled |
| Precision | BF16. FP8 is not used |

The model card's local API was tested on an H200 with torch 2.11 and transformers 5.10.2. Those versions are pinned in [tool_selection/decision_models/requirements-clef.txt](decision_models/requirements-clef.txt). Perlmutter's driver 580.196.07 reports CUDA 13.0, so the CUDA 12.8 wheel can load. A100 is compute capability 8.0 and has no FP8 tensor cores. The evaluator exits if the GPU is older than 8.0.

Qwen3.5's Gated DeltaNet layers use the PyTorch fallback unless `fla` and `causal_conv1d` both import. The manifest records which of those happened. The vision tower is part of `load_release_model` and stays in memory for text-only examples. H200 latency on the model card does not transfer to this A100 path.

## Contamination

The Cloudflare model card reports 98.8% BFCL case-exact accuracy from Cloudflare's own Decision Index run. This evaluation set is built from BFCL questions. CLEF-Flash training data is undisclosed synthetic data. Overlap with these 200 questions was not measured. Records are not dropped or rewritten to chase that number. The same note is copied into `manifest.json` and `summary.json`.

## What the model sees

For each official record:

- `state` is the original query string.
- One `choice` question asks which single tool handles the request.
- Choice keys are `option_00`, `option_01`, … in catalog order. CLEF sorts keys before scoring, and the zero padding keeps that sort equal to catalog order. Each description is the original tool object.
- `full` keeps the name, description, and parameter schema. `names_descriptions` keeps the name and description and drops `parameters`.
- `correct_tool` is read only after the forward pass, to score the mapped name.

The highest logit wins. A tie takes the earliest catalog index. The winning `option_XX` is mapped back to the original tool name. An unknown name is invalid and incorrect, and it stays in the accuracy denominator. One example per forward pass. `--limit N` keeps the first N records of each selected file after the whole file is checksum-verified.

`ttft_seconds` and `tpot_seconds` are null. This is one classification forward pass, so those generation timings are not applicable. Preprocessing (record construction, encoding, the truncation check, and host-to-device copy) is timed separately and included in `end_to_end_seconds`. Throughput is completed decisions divided by the sum of those end-to-end times, excluding weight load. `load_seconds` is stored on its own. Peak GPU memory includes the resident weights.

## Outputs

```text
tool_selection/results/<experiment-id>/<UTC>_clef-flash_<detail>[_limitN]/
  predictions_<stem>.jsonl
  by_condition/predictions_<stem>.csv
  predictions_combined.csv
  summary.json
  manifest.json
```

`summary.json` is written only when every selected record is present. A forward or encoding error aborts before that write. A full run of all eight files with no `--limit` must contain 1,600 predictions.

A non-finite logit or probability aborts with the record ID. The manifest and
summary give the actual snapshot commit for Hub loads. An explicit
`--model-path` is recorded as `local_unverified`, with `revision: null` even if
a Hub revision was requested.

## Perlmutter

Download and install on a login node. GPU jobs set `HF_HUB_OFFLINE=1`. Do not run `uv sync`, and do not install these packages into `.venv`.

```bash
cd $PSCRATCH/tool-lora
uv venv $PSCRATCH/venvs/clef --python 3.11
uv pip install --python "$PSCRATCH/venvs/clef/bin/python" \
  -r tool_selection/decision_models/requirements-clef.txt
HF_HOME=$PSCRATCH/huggingface $PSCRATCH/venvs/clef/bin/hf download \
  Cloudflare/clef-flash --revision 22b75507981345858dd152fbd9a6f8c0c4068b0a
```

If `torch==2.11.0+cu128` is not on the index, stop and pick the wheel that matches `nvidia-smi`. The smoke job prints the GPU and records `compute_capability` in `manifest.json`. It refuses anything below 8.0.

Smoke, two records per file, first record forwarded twice. Sixteen predictions, not 1,600:

```bash
sbatch --time=00:40:00 \
  --export=ALL,EVAL_LIMIT=2,REPEAT_FIRST=2,EXPERIMENT_ID=clef_flash_smoke \
  tool_selection/scripts/eval_decision_model.sh
```

Full 1,600. One A100 80 GB, account `m4999_g`, constraint `gpu&hbm80g`. Budget two hours. The PyTorch DeltaNet fallback can be much slower than the H200 card number. Submit this yourself; nothing in the repo submits it.

```bash
sbatch --time=02:00:00 \
  --export=ALL,FULL_EVAL=1,EXPERIMENT_ID=clef_flash_full \
  tool_selection/scripts/eval_decision_model.sh
```

Same model, names and descriptions, no argument schemas:

```bash
sbatch --time=02:00:00 \
  --export=ALL,FULL_EVAL=1,TOOL_DETAIL=names_descriptions,EXPERIMENT_ID=clef_flash_names_descriptions \
  tool_selection/scripts/eval_decision_model.sh
```

`sbatch` of the script with neither `EVAL_LIMIT` nor `FULL_EVAL=1` exits before loading the model. Setting both exits as well.

## Assumptions and limits

- Candidate order is preserved by `option_XX` labels, not by the tool name. The name is inside the option description, so the model still sees it.
- The truncation check encodes the same question with an empty state and compares token counts. That work is part of preprocessing.
- Seed 5470 is applied before the load and before every example. CUDA deterministic algorithms are not forced. `REPEAT_FIRST=2` checks that the first record's label and probabilities agree, and it does not write a second row.
- SDPA on CUDA can be nondeterministic. If the repeat check fails, that is a real disagreement, not a skipped example.
- OpenJev (`openjev/openjev`, 27B, about 54 GB BF16) is not wired up. Its published 80 GB recipe is vLLM FP8, which needs Hopper tensor cores.
- ModernJEV-Decide-Preview is not wired up. It is gated, asks for torch 2.12 and transformers 5.17, and its 4,096-token limit can cut a 24-tool schema.
