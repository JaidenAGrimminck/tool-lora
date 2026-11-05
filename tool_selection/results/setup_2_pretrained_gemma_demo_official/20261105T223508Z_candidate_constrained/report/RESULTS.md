# Setup 2 results — pretrained `gemma_demo` D2L adapter

- Base model: `google/gemma-2-2b-it`
- Released checkpoint revision: `7514da3cf18439265aef805f2a00170199e44456`
- Selection: `candidate_constrained`, greedy decoding
- GPU: NVIDIA A100-SXM4-80GB
- Data: official CS5470 evaluation set, 200 records per file
- Catalog schemas are internalized by D2L and are absent from the model query
- Source: `tool_selection/results/setup_2_pretrained_gemma_demo_official/20261105T223508Z_candidate_constrained/summary.json`

## Accuracy

| Tools | Random anonymous | 95% CI | Hard named | 95% CI |
|---:|---:|---:|---:|---:|
| 4 | **31.0%** (62/200) | 25.0–37.7 | **67.5%** (135/200) | 60.7–73.6 |
| 8 | **18.5%** (37/200) | 13.7–24.5 | **51.0%** (102/200) | 44.1–57.8 |
| 16 | **8.5%** (17/200) | 5.4–13.2 | **39.5%** (79/200) | 33.0–46.4 |
| 24 | **5.5%** (11/200) | 3.1–9.6 | **35.0%** (70/200) | 28.7–41.8 |

Pooled: Random anonymous: **15.9%** (127/800) | Hard named: **48.2%** (386/800) | Overall: **32.1%** (513/1600).

## Single-request adapter cost

| File | Internalize p50 | Generate p50 | Peak GPU memory | Valid |
|---|---:|---:|---:|---:|
| `random_anonymous_4_tools.jsonl` | 761 ms | 223 ms | 15.96 GiB | 100% |
| `random_anonymous_8_tools.jsonl` | 788 ms | 223 ms | 20.81 GiB | 100% |
| `random_anonymous_16_tools.jsonl` | 817 ms | 223 ms | 28.37 GiB | 100% |
| `random_anonymous_24_tools.jsonl` | 882 ms | 224 ms | 33.15 GiB | 100% |
| `hard_named_4_tools.jsonl` | 781 ms | 331 ms | 12.34 GiB | 100% |
| `hard_named_8_tools.jsonl` | 795 ms | 330 ms | 15.56 GiB | 100% |
| `hard_named_16_tools.jsonl` | 832 ms | 331 ms | 21.88 GiB | 100% |
| `hard_named_24_tools.jsonl` | 882 ms | 331 ms | 27.95 GiB | 100% |

Internalization is measured once per catalog in this evaluator. A serving system can reuse the resulting adapter across multiple queries, so amortized measurements should be reported separately.

## Graph

![Accuracy by catalog size](accuracy_vs_tools.png)
