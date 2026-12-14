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
| (3) Further-trained D2L | Farhan's optimized continuation: reported 751/1,600 at 7,000 additional updates |
| (4) Reduced-training D2L | Jimmy's original checkpoint sweep is archived separately |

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

## Farhan's optimized D2L continuation

The archived 5,000-update run used query-only prompts, full-catalog internalization,
candidate-constrained greedy decoding, seed 5470, and eager attention on the
eight official files (200 records each). The pinned 7,000-update evaluation code
specifies the same settings.

| Catalog family | Tools | 5,000 updates | 7,000 updates (reported) | Change (pp) |
|---|---:|---:|---:|---:|
| Random anonymous | 4 | 151/200 (75.5%) | 179/200 (89.5%) | +14.0 |
| Random anonymous | 8 | 69/200 (34.5%) | 89/200 (44.5%) | +10.0 |
| Random anonymous | 16 | 34/200 (17.0%) | 41/200 (20.5%) | +3.5 |
| Random anonymous | 24 | 27/200 (13.5%) | 31/200 (15.5%) | +2.0 |
| Hard named | 4 | 143/200 (71.5%) | 152/200 (76.0%) | +4.5 |
| Hard named | 8 | 104/200 (52.0%) | 104/200 (52.0%) | 0.0 |
| Hard named | 16 | 81/200 (40.5%) | 79/200 (39.5%) | −1.0 |
| Hard named | 24 | 68/200 (34.0%) | 76/200 (38.0%) | +4.0 |
| **Overall** | | **677/1,600 (42.3125%)** | **751/1,600 (46.9375%)** | **+4.625** |

The reported net gain is 74 correct selections: 59 on random anonymous catalogs
(35.125% → 42.5%) and 15 on hard named catalogs (49.5% → 51.375%). This is a
descriptive comparison of two checkpoints from one trajectory. The branch record
identifies the 7,000-update checkpoint as selected on development data. The checkpoint
path was provided, but the official report, run manifest, and predictions were
unavailable, so the 7,000-update score and the executed protocol could not be
independently verified. No paired interval or new serving or partial-context measurement
is reported.

## Jimmy's original checkpoint sweep

Jimmy's original FlashAttention 2 sweep ended at **635/1,600 (39.6875%)** at 5,000
updates. Use its own checkpoints for the poster's reduced-training comparison.
Farhan's eager results above belong to a different trajectory. The
[reproducibility record](docs/FARHAN_7000_REPRODUCIBILITY.md) identifies the separate
archives and the source for each result.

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
