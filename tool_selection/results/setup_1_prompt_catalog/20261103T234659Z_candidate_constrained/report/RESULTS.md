# Setup 1 results — Gemma 2-2B, full tool catalog in the prompt

- Model: `google/gemma-2-2b-it` (no hypernetwork, no adapter)
- Selection: `candidate_constrained`, greedy decoding
- Prompt version: `setup1_prompt_catalog_v1`
- GPU: NVIDIA A100-SXM4-80GB
- Data: official CS5470 evaluation set, 200 records per file
- Source: `tool_selection/results/setup_1_prompt_catalog/20261103T234659Z_candidate_constrained/summary.json`

## Accuracy

| Tools | Random anonymous | 95% CI | Hard named | 95% CI |
|---:|---:|---:|---:|---:|
| 4 | **98.5%** (197/200) | 95.7–99.5 | **90.0%** (180/200) | 85.1–93.4 |
| 8 | **98.5%** (197/200) | 95.7–99.5 | **80.5%** (161/200) | 74.5–85.4 |
| 16 | **97.0%** (194/200) | 93.6–98.6 | **78.0%** (156/200) | 71.8–83.2 |
| 24 | **96.5%** (193/200) | 93.0–98.3 | **73.5%** (147/200) | 67.0–79.1 |

Pooled: Random anonymous: **97.6%** (781/800) | Hard named: **80.5%** (644/800) | Overall: **89.1%** (1425/1600).

## Cost of carrying the catalog in context

| File | Prompt tokens (mean) | TTFT p50 | TTFT p95 | TPOT p50 | Peak GPU mem | KV cache (mean) | Valid |
|---|---:|---:|---:|---:|---:|---:|---:|
| `random_anonymous_4_tools.jsonl` | 623 | 42 ms | 52 ms | 36.0 ms | 5.22 GiB | 64 MiB | 100% |
| `random_anonymous_8_tools.jsonl` | 1,186 | 67 ms | 90 ms | 35.9 ms | 5.63 GiB | 121 MiB | 100% |
| `random_anonymous_16_tools.jsonl` | 2,311 | 158 ms | 201 ms | 35.6 ms | 6.58 GiB | 235 MiB | 100% |
| `random_anonymous_24_tools.jsonl` | 3,412 | 238 ms | 308 ms | 35.7 ms | 7.50 GiB | 346 MiB | 100% |
| `hard_named_4_tools.jsonl` | 622 | 64 ms | 71 ms | 35.7 ms | 5.72 GiB | 64 MiB | 100% |
| `hard_named_8_tools.jsonl` | 1,179 | 102 ms | 113 ms | 35.7 ms | 5.99 GiB | 120 MiB | 100% |
| `hard_named_16_tools.jsonl` | 2,319 | 187 ms | 210 ms | 35.6 ms | 6.51 GiB | 236 MiB | 100% |
| `hard_named_24_tools.jsonl` | 3,464 | 261 ms | 300 ms | 34.6 ms | 7.01 GiB | 352 MiB | 100% |

Timing is single-request Hugging Face `generate` on one GPU; TTFT includes prefill of the full prompt. Peak memory is `torch.cuda.max_memory_allocated` and is dominated by the ~5 GiB of model weights. KV cache is the theoretical per-request footprint. Batched serving costs are measured separately (vLLM).

## Graphs

![Overview](setup1_overview.png)
