# Methods on the frozen tool selection benchmark

| Method | Accuracy | Median input tokens | Median latency (ms; timed stages) | Peak GPU allocated (GiB) | Peak CPU RSS (GiB) |
|---|---:|---:|---|---:|---:|
| CLEF-Flash | 94.8125% | 1,728.5 | 376.8; Preprocess + decision | 18.69 | — |
| BGE-small (warm) | 92.375% | — | 25.6; Warm CPU retrieval, end to end | — | 0.97 |
| Gemma (names + 32) | 89.8125% | 322 | 144.1; Generation only | 5.04 | — |
| Gemma (full catalog) | 89.125% | 1,846 | 290.9; Generation only | 7.52 | — |
| Improved D2L (names + 32) | 50.0625% | 322 | 970.9; Internalization + generation | 16.54 | — |

Exact-match accuracy on the same 1,600 records. The full-catalog Gemma row is the matched eager control; CLEF uses its own tokenizer. Improved D2L is Farhan’s lower-LR 5,000-update checkpoint with the full catalog internalized and names + 32 in the explicit prompt.

Gemma generation includes prefill and decoding. D2L latency is the median of the per-record sums of internalization and generation (generation alone: 171.1 ms); it excludes untimed wrapper overhead. CLEF reports preprocessing plus a decision pass. BGE reports warm CPU retrieval including cache access; its disk cache is separate from process RSS. GPU values are allocator peaks, not reserved memory. A dash means not reported or not applicable.
