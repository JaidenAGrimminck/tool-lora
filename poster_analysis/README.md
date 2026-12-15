# Tool-LoRA reduced-training poster analysis

This is the December 6 analysis behind the [final poster](../docs/poster.pdf).
For the later TTFT and retention runs and the reported 7,000-update score, see
the [evidence index](../PROJECT_STATUS.md). No inference or training is needed for the replay below.

- [findings.md](findings.md): results, uncertainty and limits.
- [final_figures/](final_figures/): the five selected poster figures, in 330-DPI PNG and SVG.
- [poster_systems.md](poster_systems.md) and [poster_conditions.md](poster_conditions.md): the systems table and all matched condition intervals. Their source tables are in `results/`.
- [results/poster_provenance.json](results/poster_provenance.json): model IDs, documented revisions, adapter digest, measurement sources and optional-run status.
- [results/checkpoint_efficiency.csv](results/checkpoint_efficiency.csv): accuracy, estimated time, retained gain and observed Pareto labels for each checkpoint.
- [results/paired_bootstrap.csv](results/paired_bootstrap.csv), [results/sweep_statistics.json](results/sweep_statistics.json): paired intervals, counts, original evaluation commands, Slurm IDs and manifest audit.
- [results/checkpoint_conditions.csv](results/checkpoint_conditions.csv), [results/paired_4000_to_5000_transitions.csv](results/paired_4000_to_5000_transitions.csv), [results/earliest_within_final.csv](results/earliest_within_final.csv): condition counts, per-record switches and observed accuracy tolerances.
- [results/master_comparison.csv](results/master_comparison.csv), [results/integration_audit.json](results/integration_audit.json): verified core entries, Farhan’s separate validation and official results, protocol and source paths.

## Reproduce locally

From the root of the extracted submission ZIP, use Python 3.12+ with NumPy and Matplotlib
(the archived run used NumPy 2.4.2 and Matplotlib 3.10.1). In a Git checkout, copy
the eight tarballs listed below from the submission ZIP to the checkout root first.
The commands unpack their own inputs and regenerate tables and figures in place;
use a fresh directory to preserve the shipped copies. No PyTorch, model files or GPU is required.

```bash
export PYTHONDONTWRITEBYTECODE=1
export MPLBACKEND=Agg
python3 poster_analysis/scripts/analyze_sweep.py
python3 poster_analysis/scripts/plot_sweep.py
python3 poster_analysis/scripts/integrate.py
python3 poster_analysis/scripts/ingest_overnight.py ./tool-lora-overnight-*.tar.gz
python3 poster_analysis/scripts/finalize_poster.py
python3 poster_analysis/scripts/verify_outputs.py
```

The sweep expects `setup4_full_predictions.tar.gz` at the repository root. Use `analyze_sweep.py --archive /path/to/archive.tar.gz` if it moved; optional integrations are located at the root by exact filenames:

| Source | Contents used |
|---|---|
| `setup4_full_predictions.tar.gz` | Setup 4 raw rows, 11 manifests, summaries, and three source CSVs. SHA-256: `bf0209174df687b3763d2d7987736b7540d0335b86e9d0b0d847bb341b84bb0e`. |
| `reduced-20261205T211625Z.tar.gz` | Farhan final official raw rows, prior official summaries, validation predictions, training history, settings, and progress/runtime logs. |
| `tool-lora-completed-20261205T182722Z.tar.gz` | CLEF-Flash and released eager D2L raw official results. |
| `tool-lora-retrieval-62701122.tar.gz` | Full cold CPU BGE and 16-row smoke results. The smoke results are excluded from headline metrics. |
| `tool-lora-overnight-20261205T234746Z.tar.gz` | Full warm CPU BGE, two complete plain Gemma partial-context controls, Slurm accounting and manifests. |
| `tool-lora-overnight-20261206T014432Z.tar.gz` | Complete partial-context array, two reduced-checkpoint names + 32 runs, and warm BGE confirmation. Overlapping runs are deduplicated. |
| `setup4-training-provenance-20261206T014618Z.tar.gz` | Ten original Trainer states and the training debug log (job 62315143). Cross-checks loss and checkpoint identity by step, and corroborates the full duration approximately. |
| `farhan-prior-official-20261206T014705Z.tar.gz` | Raw frozen-evaluation predictions for the 3,500-step pilot and the 4,500-step filtered and random arms. |
| `tool_selection/results/setup_1_prompt_catalog/20261103T234659Z_candidate_constrained/` | Legacy full-context Gemma raw official results, in the repository. |

Extraction leaves source archives intact. Inputs are unpacked under `inputs/<archive>-<SHA256 prefix>/`; the frozen dataset checksums are versioned in `inputs/jamal_eval_SHA256SUMS`. The archived manifest paths and commands are in JSON even if the original Perlmutter absolute paths are unavailable. Optional sources that are absent are reported in the integration audit.

## Add the overnight results

For a different set of overnight runs, pass the archive paths explicitly. If multiple transfers have disjoint runs, pass all archive paths together.

If you have no overnight archive locally, omit the archive argument to render the core method figures without those results.

```bash
python3 poster_analysis/scripts/ingest_overnight.py ./tool-lora-overnight-*.tar.gz
```

This writes `results/master_with_overnight.csv`, `partial_context_matches.csv`, `plain_context_comparisons.csv`, `bge_cache_latency.csv`, `overnight_audit.json` and measured plots under `figures/overnight/`. Use the audit to identify missing, rejected, unmatched and unpaired runs. A/B results must have all 1,600 matching records; matched-control effects further require the same evaluator configuration and row-wise model-visible and explicit catalog token counts. For copied checkpoint paths, pass `--checkpoint-map checkpoint_map.csv` with columns `checkpoint_sha256,trajectory,total_updates,estimated_training_gpu_hours`; leave hours blank when unknown. Exact original CFS paths are mapped separately and labeled as path-based. No-match outputs leave the training or control fields blank.

BGE cold/warm latency needs the same model revision, overflow policy, document format, cache path, CPU model/visibility, compatible allocation metadata where present, and identical rankings. GPU latency, CLEF decision latency and CPU retrieval latency stay in separate scope panels. GPU allocation, CPU peak RSS and disk cache are distinct resource measures. Never promote a smoke-run row to an official result.

The ingestion step also writes `results/partial_context_by_condition.csv`: per-condition counts and pointwise 95% paired intervals with the same query-cluster draws as the overall results. The compressed-versus-full CSV includes generation and GPU allocation measurements when the GPU model and measurement fields match. `finalize_poster.py` selects only five figures for print under `final_figures/`; the underlying scripts also recreate the analysis plots outside that folder.
