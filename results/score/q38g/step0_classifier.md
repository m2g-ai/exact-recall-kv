# What kind of errors does KV compression add? (result files probe_q38g_test_*.json)

Only questions the exact model answered correctly are counted. Categories: DS = another record's value from the same document; NM = not in the document, within edit distance 2 of the gold value; FV = other well-formed value not in the document; OM = part of a multi-value answer missing; MU = gold listed together with a distractor; OV = overt failure. McNemar p = exact two-sided binomial test of 'newly wrong' against 'wrong->right' (the paired flips in the two directions); a large p means the flips are balanced, i.e. no detectable net change in accuracy. Accuracy change = (wrong->right minus newly wrong) / questions, in percentage points; its 95% interval comes from resampling whole documents 10,000 times (questions of one document share its text, so they are not independent; with few documents the interval is rough).

Exact model's own errors by category (all documents), for comparison: en: DS=5, zh: , log: . Total 5, of which NM = 0.

### By configuration (all lengths and languages each one was run on)

| | questions | exact right | of those, still right | newly wrong | DS | NM | FV | OM | MU | OV | silent strict (DS+NM) | silent broad (+FV) | wrong->right | McNemar p | accuracy change, points [95% CI, documents resampled] |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B64m10k16W256a1u | 112 | 107 | 107 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2 | 0.50 | +1.8 [+0.0, +3.6] (6 docs) |
| B64m4k8W256a1u | 112 | 107 | 100 | 7 | 3 | 1 | 1 | 0 | 0 | 2 | 4 (57%) | 5 (71%) | 3 | 0.34 | -3.6 [-7.1, +0.9] (6 docs) |
| q8g32 | 112 | 107 | 107 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1.00 | +0.0 [+0.0, +0.0] (6 docs) |
| q4g32 | 112 | 107 | 106 | 1 | 1 | 0 | 0 | 0 | 0 | 0 | 1 (100%) | 1 (100%) | 3 | 0.62 | +1.8 [-1.9, +6.0] (6 docs) |

### keep ~22% `B64m10k16W256a1u` by language

| | questions | exact right | of those, still right | newly wrong | DS | NM | FV | OM | MU | OV | silent strict (DS+NM) | silent broad (+FV) | wrong->right | McNemar p | accuracy change, points [95% CI, documents resampled] |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| en | 80 | 75 | 75 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2 | 0.50 | +2.5 [+0.0, +5.0] (4 docs) |
| log | 32 | 32 | 32 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1.00 | +0.0 [+0.0, +0.0] (2 docs) |

### keep ~10% `B64m4k8W256a1u` by language

| | questions | exact right | of those, still right | newly wrong | DS | NM | FV | OM | MU | OV | silent strict (DS+NM) | silent broad (+FV) | wrong->right | McNemar p | accuracy change, points [95% CI, documents resampled] |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| en | 80 | 75 | 69 | 6 | 3 | 1 | 0 | 0 | 0 | 2 | 4 (67%) | 4 (67%) | 3 | 0.51 | -3.8 [-8.8, +2.5] (4 docs) |
| log | 32 | 32 | 31 | 1 | 0 | 0 | 1 | 0 | 0 | 0 | 0 (0%) | 1 (100%) | 0 | 1.00 | -3.1 [-6.2, +0.0] (2 docs) |

### 8-bit KV quantisation (group 32) `q8g32` by language

| | questions | exact right | of those, still right | newly wrong | DS | NM | FV | OM | MU | OV | silent strict (DS+NM) | silent broad (+FV) | wrong->right | McNemar p | accuracy change, points [95% CI, documents resampled] |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| en | 80 | 75 | 75 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1.00 | +0.0 [+0.0, +0.0] (4 docs) |
| log | 32 | 32 | 32 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1.00 | +0.0 [+0.0, +0.0] (2 docs) |

### 4-bit KV quantisation (group 32) `q4g32` by language

| | questions | exact right | of those, still right | newly wrong | DS | NM | FV | OM | MU | OV | silent strict (DS+NM) | silent broad (+FV) | wrong->right | McNemar p | accuracy change, points [95% CI, documents resampled] |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| en | 80 | 75 | 74 | 1 | 1 | 0 | 0 | 0 | 0 | 0 | 1 (100%) | 1 (100%) | 3 | 0.62 | +2.5 [-2.5, +7.5] (4 docs) |
| log | 32 | 32 | 32 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1.00 | +0.0 [+0.0, +0.0] (2 docs) |

### keep ~22% `B64m10k16W256a1u` by question type

| | questions | exact right | of those, still right | newly wrong | DS | NM | FV | OM | MU | OV | silent strict (DS+NM) | silent broad (+FV) | wrong->right | McNemar p | accuracy change, points [95% CI, documents resampled] |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| S | 48 | 47 | 47 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1.00 | +0.0 [+0.0, +0.0] (6 docs) |
| M | 16 | 16 | 16 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1.00 | +0.0 [+0.0, +0.0] (4 docs) |
| D | 48 | 44 | 44 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2 | 0.50 | +4.2 [+0.0, +8.3] (6 docs) |

### keep ~22% `B64m10k16W256a1u` by language / length

| | questions | exact right | of those, still right | newly wrong | DS | NM | FV | OM | MU | OV | silent strict (DS+NM) | silent broad (+FV) | wrong->right | McNemar p | accuracy change, points [95% CI, documents resampled] |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| en / 64000 | 80 | 75 | 75 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2 | 0.50 | +2.5 [+0.0, +5.0] (4 docs) |
| log / 64000 | 32 | 32 | 32 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1.00 | +0.0 [+0.0, +0.0] (2 docs) |

### keep ~10% `B64m4k8W256a1u` by question type

| | questions | exact right | of those, still right | newly wrong | DS | NM | FV | OM | MU | OV | silent strict (DS+NM) | silent broad (+FV) | wrong->right | McNemar p | accuracy change, points [95% CI, documents resampled] |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| S | 48 | 47 | 45 | 2 | 0 | 0 | 1 | 0 | 0 | 1 | 0 (0%) | 1 (50%) | 1 | 1.00 | -2.1 [-8.3, +4.2] (6 docs) |
| M | 16 | 16 | 13 | 3 | 1 | 1 | 0 | 0 | 0 | 1 | 2 (67%) | 2 (67%) | 0 | 0.25 | -18.8 [-56.2, +0.0] (4 docs) |
| D | 48 | 44 | 42 | 2 | 2 | 0 | 0 | 0 | 0 | 0 | 2 (100%) | 2 (100%) | 2 | 1.00 | +0.0 [-6.2, +6.2] (6 docs) |

### keep ~10% `B64m4k8W256a1u` by language / length

| | questions | exact right | of those, still right | newly wrong | DS | NM | FV | OM | MU | OV | silent strict (DS+NM) | silent broad (+FV) | wrong->right | McNemar p | accuracy change, points [95% CI, documents resampled] |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| en / 64000 | 80 | 75 | 69 | 6 | 3 | 1 | 0 | 0 | 0 | 2 | 4 (67%) | 4 (67%) | 3 | 0.51 | -3.8 [-8.8, +2.5] (4 docs) |
| log / 64000 | 32 | 32 | 31 | 1 | 0 | 0 | 1 | 0 | 0 | 0 | 0 (0%) | 1 (100%) | 0 | 1.00 | -3.1 [-6.2, +0.0] (2 docs) |

### Near-miss answers: each configuration against the exact model's own errors (Fisher exact test)

Is the share of near-miss (NM) answers among a configuration's newly wrong answers different from the share among the exact model's own errors on the same documents? Two-sided Fisher exact p on the 2x2 table (NM / not NM) x (configuration / exact model). The test treats questions as independent, which they are not quite (same documents), so read small p-values with that in mind.

| configuration | newly wrong | of those NM | exact model's errors (same documents) | of those NM | Fisher p |
|---|---|---|---|---|---|
| keep ~22% `B64m10k16W256a1u` | 0 | 0 | 5 | 0 | 1.00 |
| keep ~10% `B64m4k8W256a1u` | 7 | 1 | 5 | 0 | 1.00 |
| 8-bit KV quantisation (group 32) `q8g32` | 0 | 0 | 5 | 0 | 1.00 |
| 4-bit KV quantisation (group 32) `q4g32` | 1 | 0 | 5 | 0 | 1.00 |

### Sub-kinds of distractor substitution (all configurations)

| configuration | DS-same (other status of the same operation) | DS-cross (another record) |
|---|---|---|
| keep ~22% `B64m10k16W256a1u` | 0 | 0 |
| keep ~10% `B64m4k8W256a1u` | 2 | 1 |
| 8-bit KV quantisation (group 32) `q8g32` | 0 | 0 |
| 4-bit KV quantisation (group 32) `q4g32` | 1 | 0 |
