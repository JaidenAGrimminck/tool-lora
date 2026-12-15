# Tool LoRA: evidence behind the CS 5470 poster

Start with the [final poster](docs/poster.pdf). This index identifies the run or table
behind each comparison. Read the linked tables directly in a checkout; to recompute them
from predictions, use the [offline replay](poster_analysis/README.md#reproduce-locally).

| Poster result | Evidence and interpretation |
|---|---|
| How much training is needed? | Jimmy’s [checkpoint sweep](poster_analysis/results/checkpoint_efficiency.csv) and [paired intervals](poster_analysis/results/paired_bootstrap.csv): 619 vs. 635 correct at 4,000 vs. 5,000 updates; 88.8% of the observed gain and 1.84 estimated GPU-hours saved. One trajectory; the time at each step is an estimate. |
| Short descriptions and adapter benefit | [Compressed vs. full Gemma](poster_analysis/results/plain_context_comparisons.csv): 322 vs. 1,846 median tokens at 89.81% vs. 89.13%. [Matched adapter controls](poster_analysis/results/partial_context_matches.csv) and [condition breakdown](poster_analysis/poster_conditions.md) give the query-only +10.50 points and the opposite names-only effects by catalog family. |
| Method comparison and cached BGE | The [systems table](poster_analysis/results/poster_systems.csv) covers five configurations; the poster’s sixth, query-only D2L, is job **62718399** in the [full results](poster_analysis/results/master_with_overnight.csv): 677/1,600, 55 tokens, 962.2 ms including internalization, 16.47 GiB. [Cold/warm CPU timings](poster_analysis/results/bge_cache_latency.csv) and the [run provenance](poster_analysis/results/poster_provenance.json) identify the BGE runs and what each method timed. |
| Filtering and learning rate | Farhan’s [official results](poster_analysis/results/master_comparison.csv) give 661/1,600 vs. 600/1,600 at 4,500 updates. The [validation panels](poster_analysis/results/farhan_validation.csv) give 384/842 vs. 340/842 for lower vs. original learning rate at 5,000. The 842 records are confirmation validation, not official test records. |
| 5,000 vs. 7,000 updates | The 5,000-update count is [verified from archived predictions](poster_analysis/results/integration_audit.json). The 7,000-update count is **reported only**; see the [checkpoint record](docs/FARHAN_7000_REPRODUCIBILITY.md) and the [per-condition counts](#farhans-optimized-d2l-continuation). |
| Time to first token (TTFT) | The [full-catalog Gemma summary](tool_selection/results/setup_1_prompt_catalog/20261103T234659Z_candidate_constrained/summary.json) and [Jimmy’s 5,000-update D2L serving CSV](tool_selection/results/serving/20261214T192347Z_checkpoint-5000/serving_summary.csv) come from separate A100 runs. Averaging the two condition medians per size gives **53.1 → 249.7 ms** for Gemma and **about 55 ms** for D2L (4 → 24 tools). D2L TTFT excludes adapter creation. |
| General knowledge retention | The [ARC-Challenge sweep](tool_selection/results/retention/20261214T030710Z_sweep/sweep.csv) and [run settings](tool_selection/results/retention/20261214T030710Z_sweep/summary.json) cover 100 questions: 71% for base Gemma, 21–37% across ten adapted checkpoints, and 29% at 5,000 updates. The decline is not monotonic. |

**Training and evaluation data.** The [data builder](tool_selection/prepare_train_data.py)
implements Nemotron/TOUCAN filtering. The [historical training config](configs/tool_sel/d2l_tool_sel_ce.yaml)
records tool-name cross-entropy and LoRA regularization; the [serving manifest](tool_selection/results/setup3_amortized_5000/20261214T213524Z_checkpoint-5000/manifest.json)
records rank 8 and the `down_proj` target. The poster reports 429,338 conversations processed,
225,575 training examples and 5,153 validation examples. The original builder summary
for those counts is not included in the offline replay. Evaluation hashes and counts are below.

**Supplementary serving experiments.** On the official replay, the [provenance record](poster_analysis/results/poster_provenance.json)
shows zero adapter-cache hits out of 1,600. The later [fixed-catalog reuse benchmark](tool_selection/results/setup3_amortized_5000/20261214T213524Z_checkpoint-5000/summary.json)
deliberately repeats catalogs to time reuse; it supplies no accuracy estimate. The
[vLLM timings](tool_selection/results/vllm/vllm_serving.csv) use a [shape-matched latency adapter](tool_selection/results/vllm/vllm_meta.json);
they do not measure learned-adapter accuracy. Neither experiment supplies the poster’s TTFT curve.

## Official evaluation set

Jamal's official evaluation set (`/global/cfs/cdirs/m4999/studentdata/tool-lora`) has
8 files × 200 questions: 4 / 8 / 16 / 24 tools, each as `random_anonymous` and
`hard_named`. Official accuracy is exact tool-name match over 1,600 records
from 196 distinct queries. The [frozen hashes](tool_selection/data/jamal_eval_SHA256SUMS)
identify the eight inputs. ARC, the validation panels and the earlier BFCL sanity check use different data.

| Setup | Status on the official set |
|---|---|
| (1) Prompt catalog | [Original Gemma full-catalog run](tool_selection/results/setup_1_prompt_catalog/20261103T234659Z_candidate_constrained/report/RESULTS.md): 1,425/1,600. The poster’s separate matched prompt-budget control scored 1,426. |
| (2) Pretrained D2L | [Released D2L official run](tool_selection/results/setup_2_pretrained_gemma_demo_official/20261105T223508Z_candidate_constrained/report/RESULTS.md): 513/1,600. |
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

See the [baseline guide](tool_selection/README.md) for configuration, replay commands,
and scoring. The [experiment registry](tool_selection/experiment_registry.json)
preserves the original proposal assignments; the named trajectories above identify
the runs behind the final poster.
