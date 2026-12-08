# What kind of errors does KV compression add? (result files probe_llama31_test_*.json)

Only questions the exact model answered correctly are counted. Categories: DS = another record's value from the same document; NM = not in the document, within edit distance 2 of the gold value; FV = other well-formed value not in the document; OM = part of a multi-value answer missing; MU = gold listed together with a distractor; OV = overt failure. McNemar p = exact two-sided binomial test of 'newly wrong' against 'wrong->right' (the paired flips in the two directions); a large p means the flips are balanced, i.e. no detectable net change in accuracy. Accuracy change = (wrong->right minus newly wrong) / questions, in percentage points; its 95% interval comes from resampling whole documents 10,000 times (questions of one document share its text, so they are not independent; with few documents the interval is rough).

Exact model's own errors by category (all documents), for comparison: en: DS=16 OM=1, zh: , log: DS=7 OM=2. Total 26, of which NM = 0.

### By configuration (all lengths and languages each one was run on)

| | questions | exact right | of those, still right | newly wrong | DS | NM | FV | OM | MU | OV | silent strict (DS+NM) | silent broad (+FV) | wrong->right | McNemar p | accuracy change, points [95% CI, documents resampled] |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B64m10k16W256a1u | 180 | 154 | 144 | 10 | 3 | 4 | 0 | 2 | 0 | 1 | 7 (70%) | 7 (70%) | 5 | 0.30 | -2.8 [-5.6, +0.0] (10 docs) |
| B64m4k8W256a1u | 180 | 154 | 117 | 37 | 22 | 3 | 5 | 2 | 0 | 5 | 25 (68%) | 30 (81%) | 10 | 9.8e-05 | -15.0 [-21.7, -7.8] (10 docs) |
| exact_rerun | 180 | 154 | 154 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 | 0.25 | +1.7 [+0.0, +3.3] (10 docs) |
| quest10+xp | 180 | 154 | 138 | 16 | 8 | 2 | 1 | 4 | 0 | 1 | 10 (62%) | 11 (69%) | 1 | 2.7e-04 | -8.3 [-11.7, -5.0] (10 docs) |

### keep ~22% `B64m10k16W256a1u` by language

| | questions | exact right | of those, still right | newly wrong | DS | NM | FV | OM | MU | OV | silent strict (DS+NM) | silent broad (+FV) | wrong->right | McNemar p | accuracy change, points [95% CI, documents resampled] |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| en | 108 | 91 | 87 | 4 | 1 | 1 | 0 | 1 | 0 | 1 | 2 (50%) | 2 (50%) | 2 | 0.69 | -1.9 [-3.7, +0.0] (6 docs) |
| log | 72 | 63 | 57 | 6 | 2 | 3 | 0 | 1 | 0 | 0 | 5 (83%) | 5 (83%) | 3 | 0.51 | -4.2 [-9.7, +2.8] (4 docs) |

### keep ~10% `B64m4k8W256a1u` by language

| | questions | exact right | of those, still right | newly wrong | DS | NM | FV | OM | MU | OV | silent strict (DS+NM) | silent broad (+FV) | wrong->right | McNemar p | accuracy change, points [95% CI, documents resampled] |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| en | 108 | 91 | 67 | 24 | 14 | 2 | 3 | 1 | 0 | 4 | 16 (67%) | 19 (79%) | 6 | 1.4e-03 | -16.7 [-25.9, -4.6] (6 docs) |
| log | 72 | 63 | 50 | 13 | 8 | 1 | 2 | 1 | 0 | 1 | 9 (69%) | 11 (85%) | 4 | 0.05 | -12.5 [-16.7, -8.3] (4 docs) |

### exact model, second run (noise check) `exact_rerun` by language

| | questions | exact right | of those, still right | newly wrong | DS | NM | FV | OM | MU | OV | silent strict (DS+NM) | silent broad (+FV) | wrong->right | McNemar p | accuracy change, points [95% CI, documents resampled] |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| en | 108 | 91 | 91 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 1.00 | +0.9 [+0.0, +2.8] (6 docs) |
| log | 72 | 63 | 63 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2 | 0.50 | +2.8 [+0.0, +5.6] (4 docs) |

### quest10+xp `quest10+xp` by language

| | questions | exact right | of those, still right | newly wrong | DS | NM | FV | OM | MU | OV | silent strict (DS+NM) | silent broad (+FV) | wrong->right | McNemar p | accuracy change, points [95% CI, documents resampled] |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| en | 108 | 91 | 84 | 7 | 4 | 0 | 0 | 2 | 0 | 1 | 4 (57%) | 4 (57%) | 1 | 0.07 | -5.6 [-9.3, -1.9] (6 docs) |
| log | 72 | 63 | 54 | 9 | 4 | 2 | 1 | 2 | 0 | 0 | 6 (67%) | 7 (78%) | 0 | 3.9e-03 | -12.5 [-16.7, -8.3] (4 docs) |

### keep ~22% `B64m10k16W256a1u` by question type

| | questions | exact right | of those, still right | newly wrong | DS | NM | FV | OM | MU | OV | silent strict (DS+NM) | silent broad (+FV) | wrong->right | McNemar p | accuracy change, points [95% CI, documents resampled] |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| S | 60 | 58 | 53 | 5 | 1 | 4 | 0 | 0 | 0 | 0 | 5 (100%) | 5 (100%) | 0 | 0.06 | -8.3 [-13.3, -3.3] (10 docs) |
| M | 30 | 30 | 29 | 1 | 1 | 0 | 0 | 0 | 0 | 0 | 1 (100%) | 1 (100%) | 0 | 1.00 | -3.3 [-10.0, +0.0] (10 docs) |
| D | 40 | 28 | 27 | 1 | 1 | 0 | 0 | 0 | 0 | 0 | 1 (100%) | 1 (100%) | 3 | 0.62 | +5.0 [+0.0, +12.5] (10 docs) |
| I | 40 | 31 | 30 | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 0 (0%) | 0 (0%) | 2 | 1.00 | +2.5 [+0.0, +7.5] (10 docs) |
| F | 10 | 7 | 5 | 2 | 0 | 0 | 0 | 2 | 0 | 0 | 0 (0%) | 0 (0%) | 0 | 0.50 | -20.0 [-50.0, +0.0] (10 docs) |

### keep ~22% `B64m10k16W256a1u` by language / length

| | questions | exact right | of those, still right | newly wrong | DS | NM | FV | OM | MU | OV | silent strict (DS+NM) | silent broad (+FV) | wrong->right | McNemar p | accuracy change, points [95% CI, documents resampled] |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| en / 16000 | 108 | 91 | 87 | 4 | 1 | 1 | 0 | 1 | 0 | 1 | 2 (50%) | 2 (50%) | 2 | 0.69 | -1.9 [-3.7, +0.0] (6 docs) |
| log / 16000 | 72 | 63 | 57 | 6 | 2 | 3 | 0 | 1 | 0 | 0 | 5 (83%) | 5 (83%) | 3 | 0.51 | -4.2 [-9.7, +2.8] (4 docs) |

### keep ~10% `B64m4k8W256a1u` by question type

| | questions | exact right | of those, still right | newly wrong | DS | NM | FV | OM | MU | OV | silent strict (DS+NM) | silent broad (+FV) | wrong->right | McNemar p | accuracy change, points [95% CI, documents resampled] |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| S | 60 | 58 | 44 | 14 | 5 | 2 | 2 | 0 | 0 | 5 | 7 (50%) | 9 (64%) | 2 | 4.2e-03 | -20.0 [-30.0, -10.0] (10 docs) |
| M | 30 | 30 | 20 | 10 | 8 | 1 | 1 | 0 | 0 | 0 | 9 (90%) | 10 (100%) | 0 | 2.0e-03 | -33.3 [-50.0, -16.7] (10 docs) |
| D | 40 | 28 | 26 | 2 | 2 | 0 | 0 | 0 | 0 | 0 | 2 (100%) | 2 (100%) | 4 | 0.69 | +5.0 [-5.0, +15.0] (10 docs) |
| I | 40 | 31 | 23 | 8 | 6 | 0 | 2 | 0 | 0 | 0 | 6 (75%) | 8 (100%) | 3 | 0.23 | -12.5 [-25.0, +0.0] (10 docs) |
| F | 10 | 7 | 4 | 3 | 1 | 0 | 0 | 2 | 0 | 0 | 1 (33%) | 1 (33%) | 1 | 0.62 | -20.0 [-60.0, +20.0] (10 docs) |

### keep ~10% `B64m4k8W256a1u` by language / length

| | questions | exact right | of those, still right | newly wrong | DS | NM | FV | OM | MU | OV | silent strict (DS+NM) | silent broad (+FV) | wrong->right | McNemar p | accuracy change, points [95% CI, documents resampled] |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| en / 16000 | 108 | 91 | 67 | 24 | 14 | 2 | 3 | 1 | 0 | 4 | 16 (67%) | 19 (79%) | 6 | 1.4e-03 | -16.7 [-25.9, -4.6] (6 docs) |
| log / 16000 | 72 | 63 | 50 | 13 | 8 | 1 | 2 | 1 | 0 | 1 | 9 (69%) | 11 (85%) | 4 | 0.05 | -12.5 [-16.7, -8.3] (4 docs) |

### Near-miss answers: each configuration against the exact model's own errors (Fisher exact test)

Is the share of near-miss (NM) answers among a configuration's newly wrong answers different from the share among the exact model's own errors on the same documents? Two-sided Fisher exact p on the 2x2 table (NM / not NM) x (configuration / exact model). The test treats questions as independent, which they are not quite (same documents), so read small p-values with that in mind.

| configuration | newly wrong | of those NM | exact model's errors (same documents) | of those NM | Fisher p |
|---|---|---|---|---|---|
| keep ~22% `B64m10k16W256a1u` | 10 | 4 | 26 | 0 | 3.6e-03 |
| keep ~10% `B64m4k8W256a1u` | 37 | 3 | 26 | 0 | 0.26 |
| exact model, second run (noise check) `exact_rerun` | 0 | 0 | 26 | 0 | 1.00 |
| quest10+xp `quest10+xp` | 16 | 2 | 26 | 0 | 0.14 |

### Sub-kinds of distractor substitution (all configurations)

| configuration | DS-same (other status of the same operation) | DS-cross (another record) |
|---|---|---|
| keep ~22% `B64m10k16W256a1u` | 1 | 2 |
| keep ~10% `B64m4k8W256a1u` | 2 | 20 |
| exact model, second run (noise check) `exact_rerun` | 0 | 0 |
| quest10+xp `quest10+xp` | 0 | 8 |
