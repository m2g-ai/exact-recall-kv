
#### KL

| setting | synthetic log | OpenSSH |
|---|---|---|
| exact model, run twice (noise floor) | 0.000 | -0.000 |
| random noise as large as 8-bit rounding | 0.128 | 0.002 |
| 8-bit KV (group 32) | 0.129† | 0.002† |
| keep ~57% | – | – |
| keep ~22% | 1.238 | 0.021 |
| keep ~10% | 2.296 | 0.060 |
| keep ~5% | – | – |
| 4 summaries, 4 blocks open (~6%) | – | – |
| 4-bit KV (group 32) | 0.587 | 0.005† |
| Quest-style, read 22% | – | – |
| Quest-style, read 10% | – | – |
| SnapKV-style, keep 22% | – | – |
| SnapKV-style, keep 10% | – | – |

#### perplexity ratio (compressed / exact)

| setting | synthetic log | OpenSSH |
|---|---|---|
| exact model, run twice (noise floor) | 1.000 | 1.000 |
| random noise as large as 8-bit rounding | 1.044 | 1.000 |
| 8-bit KV (group 32) | 1.068 | 1.000 |
| keep ~57% | – | – |
| keep ~22% | 2.723 | 1.019 |
| keep ~10% | 9.241 | 1.053 |
| keep ~5% | – | – |
| 4 summaries, 4 blocks open (~6%) | – | – |
| 4-bit KV (group 32) | 0.685 | 0.999 |
| Quest-style, read 22% | – | – |
| Quest-style, read 10% | – | – |
| SnapKV-style, keep 22% | – | – |
| SnapKV-style, keep 10% | – | – |

#### top-1 same as exact (%)

| setting | synthetic log | OpenSSH |
|---|---|---|
| exact model, run twice (noise floor) | 100.0 | 100.0 |
| random noise as large as 8-bit rounding | 83.1 | 99.7 |
| 8-bit KV (group 32) | 83.5 | 99.7 |
| keep ~57% | – | – |
| keep ~22% | 64.7 | 99.2 |
| keep ~10% | 54.1 | 98.4 |
| keep ~5% | – | – |
| 4 summaries, 4 blocks open (~6%) | – | – |
| 4-bit KV (group 32) | 74.9 | 99.6 |
| Quest-style, read 22% | – | – |
| Quest-style, read 10% | – | – |
| SnapKV-style, keep 22% | – | – |
| SnapKV-style, keep 10% | – | – |

† = KL not more than twice the larger noise control on that text (not clearly above noise).

#### collapse tokens (exact model's NLL of the real next token above a threshold), 32K-64K bucket

| text | positions | NLL > 7 | NLL > 9 | NLL > 11 |
|---|---|---|---|---|
| synthetic log | 32,767 | 1,786 | 1,378 (4.2%) | 1,039 |
| OpenSSH | 32,767 | 13 | 7 (0.0%) | 2 |

#### where the perplexity change comes from (per setting and text): mean NLL change on collapse tokens (exact NLL > 9) / on well-predicted tokens (exact NLL < 1); then the contribution of each group to the overall mean NLL change (collapse + rest = log of the perplexity ratio)

| setting | synthetic log | OpenSSH |
|---|---|---|
| exact model, run twice (noise floor) | +0.00 / +0.000; +0.000 + +0.000 | +0.00 / +0.000; +0.000 + +0.000 |
| random noise as large as 8-bit rounding | -0.43 / +0.067; -0.018 + +0.061 | -2.18 / +0.001; -0.000 + +0.000 |
| 8-bit KV (group 32) | -0.12 / +0.071; -0.005 + +0.071 | -2.82 / +0.001; -0.001 + +0.000 |
| keep ~57% | – | – |
| keep ~22% | +0.37 / +1.208; +0.016 + +0.986 | -1.65 / +0.021; -0.000 + +0.019 |
| keep ~10% | +2.35 / +2.594; +0.099 + +2.125 | -3.34 / +0.054; -0.001 + +0.053 |
| keep ~5% | – | – |
| 4 summaries, 4 blocks open (~6%) | – | – |
| 4-bit KV (group 32) | -6.31 / +0.054; -0.265 + -0.112 | -4.09 / +0.000; -0.001 + -0.000 |
| Quest-style, read 22% | – | – |
| Quest-style, read 10% | – | – |
| SnapKV-style, keep 22% | – | – |
| SnapKV-style, keep 10% | – | – |
