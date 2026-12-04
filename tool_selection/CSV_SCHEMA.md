# Evaluation CSV schema

The legacy `eval_adapter_batched` entry point runs sequential adapter reuse and writes `results_analysis.csv` plus a CSV for each file. The 17 columns below are in export order. Missing values are blank.

| Column | Type | Meaning |
| --- | --- | --- |
| `file` | text | Official evaluation filename |
| `index` | integer | Zero-based record index within the file |
| `query` | text | Original question |
| `num_tools` | integer | Catalog size |
| `correct_tool` | text | Expected tool name |
| `predicted_tool` | text | Parsed tool name, blank if invalid |
| `correct` | boolean | `True` if the prediction is correct; otherwise `False` |
| `raw_output` | text | Decoded model output before parsing |
| `valid` | boolean | `True` if the prediction parsed to a candidate; otherwise `False` |
| `prompt_tokens` | integer | Tokens in the model-visible chat prompt |
| `output_tokens` | integer | Number of tokens generated |
| `ttft_seconds` | seconds | Elapsed generation time to the first token |
| `tpot_seconds` | seconds | Average interval between output tokens; blank for fewer than two |
| `internalize_seconds` | seconds | Time to build the adapter; zero on a reuse hit |
| `total_seconds` | seconds | Wall time of generation, excluding adapter construction |
| `peak_gpu_memory_bytes` | bytes | Per-request peak CUDA allocation, including weights and any resident adapter |
| `kv_cache_bytes_theoretical` | bytes | Estimated logical KV cache size from model config and token counts |

Read by column name so that commas, quotes, and newlines in queries are handled correctly:

```python
import csv
from collections import defaultdict
from statistics import mean, median

by_size = defaultdict(list)
with open("results_analysis.csv", encoding="utf-8", newline="") as handle:
    for row in csv.DictReader(handle):
        by_size[int(row["num_tools"])].append(row)
        if row["correct"] == "False":
            print(f"{row['file']}:{row['index']}", repr(row["query"]),
                  row["predicted_tool"], row["correct_tool"])

for size, rows in sorted(by_size.items()):
    accuracy = mean(row["correct"] == "True" for row in rows)
    peak_gib = mean(int(row["peak_gpu_memory_bytes"]) for row in rows) / 2**30
    ttft = [float(row["ttft_seconds"]) for row in rows if row["ttft_seconds"]]
    print(size, accuracy, peak_gib, median(ttft) if ttft else None)
```
