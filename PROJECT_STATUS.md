# CS5470 Tool-LoRA project status

## Official evaluation set

Jamal's official evaluation set (`/global/cfs/cdirs/m4999/studentdata/tool-lora`) has
8 files × 200 questions: 4 / 8 / 16 / 24 tools, each as `random_anonymous` and
`hard_named`. All reported comparisons between setups use this set, with accuracy
reported per file. See the top-level [README](README.md).

| Setup | Status on the official set |
|---|---|
| (1) Prompt catalog | **Complete** — `tool_selection/results/setup_1_prompt_catalog/20261103T234659Z_candidate_constrained/` |
| (2) Pretrained D2L | **Complete** — `tool_selection/results/setup_2_pretrained_gemma_demo_official/20261105T223508Z_candidate_constrained/` |
| (3) Further-trained D2L | Not started |
| (4) Reduced-training D2L | Not started |

## Setup (2) official result

The released pretrained `gemma_demo` hypernetwork achieved **513/1,600 = 32.1%**
overall accuracy with a 100% valid-selection rate.

| Tools | Random anonymous | Hard named |
|---:|---:|---:|
| 4 | 31.0% | 67.5% |
| 8 | 18.5% | 51.0% |
| 16 | 8.5% | 39.5% |
| 24 | 5.5% | 35.0% |

The catalog schemas were internalized by D2L and never appeared in the query. All files
used the same exact instruction, catalog order, candidate-constrained greedy decoding,
and checksummed records as setup (1). See the committed
[`RESULTS.md`](tool_selection/results/setup_2_pretrained_gemma_demo_official/20261105T223508Z_candidate_constrained/report/RESULTS.md)
for counts, confidence intervals, cost measurements, and the graph.

## Setup (2) preliminary result on BFCL

This section records Anant's setup (2) run on BFCL v3 `multiple`, made before the
official evaluation set was available. It is a sanity check and is not directly
comparable to results on the official set.

The frozen BFCL v3 `multiple` baseline completed on an NVIDIA A100 80 GB GPU:

- **Tool-selection accuracy:** 175/200 = **87.5%**
- **Valid selections:** 200/200 = **100%**
- **Median adapter internalization:** 0.855 seconds per catalog
- **Median selection generation:** 0.329 seconds per query
- **Peak PyTorch GPU allocation:** 12.61 GiB

This is a tool-selection test, not a tool-execution test. Each BFCL example presents
2–4 candidate function schemas and has one correct function. Candidate-constrained
decoding forces an exact catalog name so the metric measures selection rather than
punctuation or output-format compliance. The query itself never contains the catalog.

## Where to look

- `tool_selection/README.md` — methodology, frozen variables, and commands
- `tool_selection/configs/setup_2_gemma_demo_baseline.json` — canonical configuration
- `tool_selection/results/setup_2_pretrained_gemma_demo/` — predictions, summary,
  manifest, and resolved config from the completed run
- `tool_selection/run_eval.py` — shared evaluator
- `tool_selection/run_robustness.py` — exact replay and catalog-order robustness runs
- `tool_selection/analyze_baseline.py` — confidence intervals and graph generation
- `tool_selection/experiment_registry.json` — common structure for setups (1)–(4)
- `tool_selection/scripts/` — local and Perlmutter launch commands

## Experimental boundary

Setup (2) is the fixed pretrained control, so its hypernetwork training parameters are
not varied. Learning-rate, batch-size, and training-step sweeps belong to setups (3)
and (4). Remaining shared comparisons include deliberate catalog-size sweeps, adapter
reuse/amortization, vLLM serving measurements, and comparison with setup (1)'s
prompt-injected catalog.

The BFCL robustness replays are archived separately from the official evaluation. They
do not replace the eight official per-file results above.
