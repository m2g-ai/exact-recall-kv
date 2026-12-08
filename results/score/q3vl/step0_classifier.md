# What kind of errors does KV compression add? (result files probe_q3vl_test_*.json)

Only questions the exact model answered correctly are counted. Categories: DS = another record's value from the same document; NM = not in the document, within edit distance 2 of the gold value; FV = other well-formed value not in the document; OM = part of a multi-value answer missing; MU = gold listed together with a distractor; OV = overt failure. McNemar p = exact two-sided binomial test of 'newly wrong' against 'wrong->right' (the paired flips in the two directions); a large p means the flips are balanced, i.e. no detectable net change in accuracy. Accuracy change = (wrong->right minus newly wrong) / questions, in percentage points; its 95% interval comes from resampling whole documents 10,000 times (questions of one document share its text, so they are not independent; with few documents the interval is rough).

Exact model's own errors by category (all documents), for comparison: en: DS=7 OV=1, zh: , log: DS=4 OV=1. Total 13, of which NM = 0.

### By configuration (all lengths and languages each one was run on)

| | questions | exact right | of those, still right | newly wrong | DS | NM | FV | OM | MU | OV | silent strict (DS+NM) | silent broad (+FV) | wrong->right | McNemar p | accuracy change, points [95% CI, documents resampled] |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B64m10k16W256a1u | 180 | 167 | 158 | 9 | 6 | 0 | 0 | 2 | 0 | 1 | 6 (67%) | 6 (67%) | 3 | 0.15 | -3.3 [-5.0, -1.7] (10 docs) |
| B64m4k8W256a1u | 180 | 167 | 121 | 46 | 25 | 1 | 2 | 1 | 0 | 17 | 26 (57%) | 28 (61%) | 6 | 1.0e-08 | -22.2 [-30.6, -14.4] (10 docs) |

### keep ~22% `B64m10k16W256a1u` by language

| | questions | exact right | of those, still right | newly wrong | DS | NM | FV | OM | MU | OV | silent strict (DS+NM) | silent broad (+FV) | wrong->right | McNemar p | accuracy change, points [95% CI, documents resampled] |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| en | 108 | 100 | 93 | 7 | 4 | 0 | 0 | 2 | 0 | 1 | 4 (57%) | 4 (57%) | 2 | 0.18 | -4.6 [-5.6, -2.8] (6 docs) |
| log | 72 | 67 | 65 | 2 | 2 | 0 | 0 | 0 | 0 | 0 | 2 (100%) | 2 (100%) | 1 | 1.00 | -1.4 [-4.2, +0.0] (4 docs) |

### keep ~10% `B64m4k8W256a1u` by language

| | questions | exact right | of those, still right | newly wrong | DS | NM | FV | OM | MU | OV | silent strict (DS+NM) | silent broad (+FV) | wrong->right | McNemar p | accuracy change, points [95% CI, documents resampled] |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| en | 108 | 100 | 65 | 35 | 19 | 1 | 2 | 1 | 0 | 12 | 20 (57%) | 22 (63%) | 4 | 3.4e-07 | -28.7 [-38.0, -19.4] (6 docs) |
| log | 72 | 67 | 56 | 11 | 6 | 0 | 0 | 0 | 0 | 5 | 6 (55%) | 6 (55%) | 2 | 0.02 | -12.5 [-16.7, -4.2] (4 docs) |

### keep ~22% `B64m10k16W256a1u` by question type

| | questions | exact right | of those, still right | newly wrong | DS | NM | FV | OM | MU | OV | silent strict (DS+NM) | silent broad (+FV) | wrong->right | McNemar p | accuracy change, points [95% CI, documents resampled] |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| S | 60 | 60 | 60 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1.00 | +0.0 [+0.0, +0.0] (10 docs) |
| M | 30 | 29 | 26 | 3 | 3 | 0 | 0 | 0 | 0 | 0 | 3 (100%) | 3 (100%) | 0 | 0.25 | -10.0 [-20.0, +0.0] (10 docs) |
| D | 40 | 34 | 32 | 2 | 2 | 0 | 0 | 0 | 0 | 0 | 2 (100%) | 2 (100%) | 2 | 1.00 | +0.0 [-10.0, +10.0] (10 docs) |
| I | 40 | 36 | 34 | 2 | 1 | 0 | 0 | 0 | 0 | 1 | 1 (50%) | 1 (50%) | 1 | 1.00 | -2.5 [-15.0, +7.5] (10 docs) |
| F | 10 | 8 | 6 | 2 | 0 | 0 | 0 | 2 | 0 | 0 | 0 (0%) | 0 (0%) | 0 | 0.50 | -20.0 [-50.0, +0.0] (10 docs) |

### keep ~22% `B64m10k16W256a1u` by language / length

| | questions | exact right | of those, still right | newly wrong | DS | NM | FV | OM | MU | OV | silent strict (DS+NM) | silent broad (+FV) | wrong->right | McNemar p | accuracy change, points [95% CI, documents resampled] |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| en / 16000 | 108 | 100 | 93 | 7 | 4 | 0 | 0 | 2 | 0 | 1 | 4 (57%) | 4 (57%) | 2 | 0.18 | -4.6 [-5.6, -2.8] (6 docs) |
| log / 16000 | 72 | 67 | 65 | 2 | 2 | 0 | 0 | 0 | 0 | 0 | 2 (100%) | 2 (100%) | 1 | 1.00 | -1.4 [-4.2, +0.0] (4 docs) |

### keep ~10% `B64m4k8W256a1u` by question type

| | questions | exact right | of those, still right | newly wrong | DS | NM | FV | OM | MU | OV | silent strict (DS+NM) | silent broad (+FV) | wrong->right | McNemar p | accuracy change, points [95% CI, documents resampled] |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| S | 60 | 60 | 54 | 6 | 3 | 1 | 0 | 0 | 0 | 2 | 4 (67%) | 4 (67%) | 0 | 0.03 | -10.0 [-15.0, -5.0] (10 docs) |
| M | 30 | 29 | 19 | 10 | 9 | 0 | 0 | 0 | 0 | 1 | 9 (90%) | 9 (90%) | 0 | 2.0e-03 | -33.3 [-46.7, -20.0] (10 docs) |
| D | 40 | 34 | 26 | 8 | 6 | 0 | 0 | 0 | 0 | 2 | 6 (75%) | 6 (75%) | 4 | 0.39 | -10.0 [-22.5, +2.5] (10 docs) |
| I | 40 | 36 | 18 | 18 | 6 | 0 | 1 | 0 | 0 | 11 | 6 (33%) | 7 (39%) | 2 | 4.0e-04 | -40.0 [-62.5, -20.0] (10 docs) |
| F | 10 | 8 | 4 | 4 | 1 | 0 | 1 | 1 | 0 | 1 | 1 (25%) | 2 (50%) | 0 | 0.12 | -40.0 [-70.0, -10.0] (10 docs) |

### keep ~10% `B64m4k8W256a1u` by language / length

| | questions | exact right | of those, still right | newly wrong | DS | NM | FV | OM | MU | OV | silent strict (DS+NM) | silent broad (+FV) | wrong->right | McNemar p | accuracy change, points [95% CI, documents resampled] |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| en / 16000 | 108 | 100 | 65 | 35 | 19 | 1 | 2 | 1 | 0 | 12 | 20 (57%) | 22 (63%) | 4 | 3.4e-07 | -28.7 [-38.0, -19.4] (6 docs) |
| log / 16000 | 72 | 67 | 56 | 11 | 6 | 0 | 0 | 0 | 0 | 5 | 6 (55%) | 6 (55%) | 2 | 0.02 | -12.5 [-16.7, -4.2] (4 docs) |

### Near-miss answers: each configuration against the exact model's own errors (Fisher exact test)

Is the share of near-miss (NM) answers among a configuration's newly wrong answers different from the share among the exact model's own errors on the same documents? Two-sided Fisher exact p on the 2x2 table (NM / not NM) x (configuration / exact model). The test treats questions as independent, which they are not quite (same documents), so read small p-values with that in mind.

| configuration | newly wrong | of those NM | exact model's errors (same documents) | of those NM | Fisher p |
|---|---|---|---|---|---|
| keep ~22% `B64m10k16W256a1u` | 9 | 0 | 13 | 0 | 1.00 |
| keep ~10% `B64m4k8W256a1u` | 46 | 1 | 13 | 0 | 1.00 |

### Sub-kinds of distractor substitution (all configurations)

| configuration | DS-same (other status of the same operation) | DS-cross (another record) |
|---|---|---|
| keep ~22% `B64m10k16W256a1u` | 0 | 6 |
| keep ~10% `B64m4k8W256a1u` | 4 | 21 |
