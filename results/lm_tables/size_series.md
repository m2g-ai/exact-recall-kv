Collapse tokens of the exact model (NLL of the real next token above 9) in the same 32K-64K character span for every model: count (share of positions); repeated = share of them whose (token, next token) pair already occurred 5+ times earlier.

| model | synthetic log | Linux | OpenSSH | ZooKeeper | English book |
|---|---|---|---|---|---|
| Qwen3.5-2B | 50 (0.15%); repeated 0% | 190 (0.58%); repeated 6% | 13 (0.04%); repeated 46% | 1 (0.00%); repeated 100% | 2,055 (6.27%); repeated 1% |
| Qwen3.5-4B | 1,034 (3.16%); repeated 97% | 2,020 (6.16%); repeated 93% | 4,095 (12.50%); repeated 100% | 333 (1.02%); repeated 100% | 1,606 (4.90%); repeated 1% |
| Qwen3.5-4B (GGUF 4-bit weights, weight-precision control) | 474 (1.45%); repeated 95% | 528 (1.61%); repeated 78% | 1,899 (5.80%); repeated 100% | 60 (0.18%); repeated 100% | 1,622 (4.95%); repeated 1% |
| Qwen3.5-4B (llama.cpp, Q8_0) | 985 (3.01%); repeated 97% | 2,165 (6.61%); repeated 94% | 4,107 (12.53%); repeated 100% | 323 (0.99%); repeated 100% | – |
| Qwen3.5-4B (llama.cpp, Q4_K_M) | 492 (1.50%); repeated 95% | 534 (1.63%); repeated 77% | 1,905 (5.81%); repeated 100% | 53 (0.16%); repeated 100% | – |
| Qwen3.5-9B (GGUF 4-bit weights) | 41 (0.13%); repeated 24% | 468 (1.43%); repeated 83% | 980 (2.99%); repeated 99% | 53 (0.16%); repeated 100% | 1,246 (3.80%); repeated 1% |
| Qwen3.5-27B (GGUF 4-bit weights, this harness) | 5,138 (15.68%); repeated 99% | 6,038 (18.43%); repeated 98% | 8,631 (26.34%); repeated 100% | 3,108 (9.48%); repeated 100% | 813 (2.48%); repeated 1% |
| Qwen3.5-27B (same GGUF, llama.cpp) | 5,093 (15.54%); repeated 99% | – | 8,679 (26.49%); repeated 100% | – | – |
| Qwen3.8-27B (GGUF 4-bit weights, other generation) | 1,378 (4.21%); repeated 97% | 64 (0.20%); repeated 11% | 7 (0.02%); repeated 29% | 0 (0.00%); repeated 0% | 1,018 (3.11%); repeated 1% |
| Qwen3-VL-4B (pure attention) | 50 (0.16%); repeated 0% | 192 (0.59%); repeated 12% | 13 (0.04%); repeated 38% | 0 (0.00%); repeated 0% | 1,638 (5.05%); repeated 1% |
| Qwen4-35B-A3B (llama.cpp, 4-bit weights) | 7 (0.02%); repeated 14% | 61 (0.19%); repeated 11% | 3 (0.01%); repeated 0% | 2 (0.01%); repeated 100% | 513 (1.57%); repeated 12% |
| Llama-3.1-8B (pure attention) | 39 (0.16%); repeated 0% | 87 (0.34%); repeated 2% | 11 (0.05%); repeated 18% | 1 (0.00%); repeated 0% | 772 (2.38%); repeated 1% |

Mean NLL (same characters):

| model | synthetic log | Linux | OpenSSH | ZooKeeper | English book |
|---|---|---|---|---|---|
| Qwen3.5-2B | 1.055 | 0.400 | 0.065 | 0.023 | 3.143 |
| Qwen3.5-4B | 1.654 | 1.457 | 2.245 | 0.263 | 2.830 |
| Qwen3.5-4B (GGUF 4-bit weights, weight-precision control) | 1.329 | 0.634 | 1.201 | 0.063 | 2.861 |
| Qwen3.5-4B (llama.cpp, Q8_0) | 1.623 | 1.523 | 2.259 | 0.248 | – |
| Qwen3.5-4B (llama.cpp, Q4_K_M) | 1.332 | 0.634 | 1.196 | 0.062 | – |
| Qwen3.5-9B (GGUF 4-bit weights) | 1.054 | 0.547 | 0.698 | 0.062 | 2.586 |
| Qwen3.5-27B (GGUF 4-bit weights, this harness) | 4.042 | 3.501 | 4.740 | 1.841 | 2.112 |
| Qwen3.5-27B (same GGUF, llama.cpp) | 4.019 | – | 4.748 | – | – |
| Qwen3.8-27B (GGUF 4-bit weights, other generation) | 1.910 | 0.209 | 0.055 | 0.014 | 2.343 |
| Qwen3-VL-4B (pure attention) | 1.086 | 0.371 | 0.063 | 0.019 | 2.991 |
| Qwen4-35B-A3B (llama.cpp, 4-bit weights) | 1.036 | 0.179 | 0.052 | 0.014 | 1.466 |
| Llama-3.1-8B (pure attention) | 1.389 | 0.319 | 0.077 | 0.026 | 2.189 |

Overlap of the NLL > 9 positions (matched by the character position where the predicted token starts; in both / total left / total right):

| comparison | synthetic log | Linux | OpenSSH | ZooKeeper | English book |
|---|---|---|---|---|---|
| Qwen3.5-2B vs Qwen3-VL-4B (pure attention) | 43 / 50 / 50 | 114 / 190 / 192 | 10 / 13 / 13 | 0 / 1 / 0 | 1,335 / 2,055 / 1,638 |
| Qwen3-VL-4B (pure attention) vs Qwen4-35B-A3B (llama.cpp, 4-bit weights) | 6 / 50 / 7 | 35 / 192 / 61 | 2 / 13 / 3 | 0 / 0 / 2 | 141 / 1,638 / 513 |
| Qwen3-VL-4B (pure attention) vs Llama-3.1-8B (pure attention) | 22 / 50 / 39 | 53 / 192 / 87 | 7 / 13 / 11 | 0 / 0 / 1 | 580 / 1,638 / 772 |
| Qwen3.5-2B vs Qwen3.5-4B | 24 / 50 / 1,034 | 104 / 190 / 2,020 | 10 / 13 / 4,095 | 0 / 1 / 333 | 1,306 / 2,055 / 1,606 |
| Qwen3.5-2B vs Qwen3.5-9B (GGUF 4-bit weights) | 30 / 50 / 41 | 54 / 190 / 468 | 12 / 13 / 980 | 0 / 1 / 53 | 1,035 / 2,055 / 1,246 |
| Qwen3.5-4B vs Qwen3.5-4B (GGUF 4-bit weights, weight-precision control) | 431 / 1,034 / 474 | 402 / 2,020 / 528 | 1,424 / 4,095 / 1,899 | 16 / 333 / 60 | 1,490 / 1,606 / 1,622 |
| Qwen3.5-4B vs Qwen3.5-4B (llama.cpp, Q8_0) | 955 / 1,034 / 985 | 1,743 / 2,020 / 2,165 | 3,628 / 4,095 / 4,107 | 241 / 333 / 323 | – |
| Qwen3.5-4B (GGUF 4-bit weights, weight-precision control) vs Qwen3.5-4B (llama.cpp, Q4_K_M) | 459 / 474 / 492 | 433 / 528 / 534 | 1,641 / 1,899 / 1,905 | 44 / 60 / 53 | – |
| Qwen3.5-27B (GGUF 4-bit weights, this harness) vs Qwen3.5-27B (same GGUF, llama.cpp) | 4,724 / 5,138 / 5,093 | – | 7,730 / 8,631 / 8,679 | – | – |
| Qwen3.5-27B (GGUF 4-bit weights, this harness) vs Qwen3.8-27B (GGUF 4-bit weights, other generation) | 938 / 5,138 / 1,378 | 44 / 6,038 / 64 | 7 / 8,631 / 7 | 0 / 3,108 / 0 | 639 / 813 / 1,018 |
