# CS5470 Tool-LoRA project status

This repository contains the upstream SakanaAI Doc-to-LoRA implementation plus the
reproducible tool-selection evaluation developed for Anant's assigned setup **(2)**:
the released pretrained `gemma_demo` hypernetwork.

## Current result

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

The current complete result is committed. The robustness harness is also committed;
additional A100 replay/permutation outputs and generated graphs can be added under the
same results directory after the Perlmutter connection is re-established.
