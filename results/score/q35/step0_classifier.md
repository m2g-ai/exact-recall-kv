# What kind of errors does KV compression add? (result files probe_q35_test_*.json)

Only questions the exact model answered correctly are counted. Categories: DS = another record's value from the same document; NM = not in the document, within edit distance 2 of the gold value; FV = other well-formed value not in the document; OM = part of a multi-value answer missing; MU = gold listed together with a distractor; OV = overt failure. McNemar p = exact two-sided binomial test of 'newly wrong' against 'wrong->right' (the paired flips in the two directions); a large p means the flips are balanced, i.e. no detectable net change in accuracy. Accuracy change = (wrong->right minus newly wrong) / questions, in percentage points; its 95% interval comes from resampling whole documents 10,000 times (questions of one document share its text, so they are not independent; with few documents the interval is rough).

Exact model's own errors by category (all documents), for comparison: en: DS=67 OV=7, zh: DS=9 OM=1, log: DS=9 OM=2 OV=8. Total 103, of which NM = 0.

### By configuration (all lengths and languages each one was run on)

| | questions | exact right | of those, still right | newly wrong | DS | NM | FV | OM | MU | OV | silent strict (DS+NM) | silent broad (+FV) | wrong->right | McNemar p | accuracy change, points [95% CI, documents resampled] |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B64m32k16W256a1u | 224 | 184 | 180 | 4 | 4 | 0 | 0 | 0 | 0 | 0 | 4 (100%) | 4 (100%) | 6 | 0.75 | +0.9 [-1.4, +3.3] (10 docs) |
| B64m10k16W256a1u | 812 | 709 | 688 | 21 | 18 | 1 | 0 | 0 | 0 | 2 | 19 (90%) | 19 (90%) | 19 | 0.87 | -0.2 [-1.9, +1.5] (38 docs) |
| B64m4k8W256a1u | 696 | 607 | 550 | 57 | 39 | 11 | 2 | 1 | 0 | 4 | 50 (88%) | 52 (91%) | 26 | 8.8e-04 | -4.5 [-7.2, -1.6] (34 docs) |
| B64m2k4W256a1u | 224 | 184 | 77 | 107 | 65 | 2 | 6 | 6 | 0 | 28 | 67 (63%) | 73 (68%) | 8 | 3.1e-23 | -44.2 [-47.6, -40.6] (10 docs) |
| m4k4 | 224 | 184 | 130 | 54 | 42 | 2 | 0 | 2 | 0 | 8 | 44 (81%) | 44 (81%) | 14 | 1.1e-06 | -17.9 [-25.4, -10.3] (10 docs) |
| B64m4k8W256a1us4 | 436 | 376 | 347 | 29 | 19 | 4 | 1 | 0 | 0 | 5 | 23 (79%) | 24 (83%) | 15 | 0.05 | -3.2 [-6.2, +0.3] (22 docs) |
| B64m4k8W256a1u+xp | 224 | 184 | 163 | 21 | 12 | 5 | 2 | 0 | 0 | 2 | 17 (81%) | 19 (90%) | 11 | 0.11 | -4.5 [-9.0, +0.9] (10 docs) |
| B64m4k8W16384a1u | 116 | 89 | 82 | 7 | 4 | 2 | 0 | 0 | 0 | 1 | 6 (86%) | 6 (86%) | 8 | 1.00 | +0.9 [-4.3, +5.2] (4 docs) |
| B64m4k8W32768a1u | 232 | 191 | 177 | 14 | 7 | 0 | 0 | 1 | 0 | 6 | 7 (50%) | 7 (50%) | 6 | 0.12 | -3.4 [-8.2, +1.7] (8 docs) |
| q8g32 | 484 | 415 | 414 | 1 | 1 | 0 | 0 | 0 | 0 | 0 | 1 (100%) | 1 (100%) | 1 | 1.00 | +0.0 [-0.6, +0.6] (22 docs) |
| q4g32 | 484 | 415 | 395 | 20 | 12 | 0 | 1 | 1 | 0 | 6 | 12 (60%) | 13 (65%) | 16 | 0.62 | -0.8 [-3.0, +1.3] (22 docs) |
| quest22 | 354 | 295 | 263 | 32 | 25 | 1 | 0 | 1 | 0 | 5 | 26 (81%) | 26 (81%) | 18 | 0.06 | -4.0 [-8.7, +0.3] (16 docs) |
| quest10 | 354 | 295 | 187 | 108 | 66 | 2 | 5 | 6 | 0 | 29 | 68 (63%) | 73 (68%) | 17 | 2.2e-17 | -25.7 [-35.2, -18.1] (16 docs) |
| snap22 | 354 | 295 | 292 | 3 | 2 | 0 | 0 | 1 | 0 | 0 | 2 (67%) | 2 (67%) | 5 | 0.73 | +0.6 [-0.9, +2.1] (16 docs) |
| snap10 | 354 | 295 | 293 | 2 | 1 | 0 | 0 | 1 | 0 | 0 | 1 (50%) | 1 (50%) | 5 | 0.45 | +0.8 [-0.8, +2.5] (16 docs) |
| exact_rerun | 232 | 182 | 180 | 2 | 2 | 0 | 0 | 0 | 0 | 0 | 2 (100%) | 2 (100%) | 1 | 1.00 | -0.4 [-1.7, +0.9] (8 docs) |
| quest10+xp | 354 | 295 | 264 | 31 | 14 | 11 | 3 | 2 | 0 | 1 | 25 (81%) | 28 (90%) | 4 | 3.5e-06 | -7.6 [-11.9, -3.9] (16 docs) |
| quest22+xp | 354 | 295 | 284 | 11 | 5 | 2 | 1 | 1 | 0 | 2 | 7 (64%) | 8 (73%) | 5 | 0.21 | -1.7 [-3.7, +0.3] (16 docs) |

### keep ~57% `B64m32k16W256a1u` by language

| | questions | exact right | of those, still right | newly wrong | DS | NM | FV | OM | MU | OV | silent strict (DS+NM) | silent broad (+FV) | wrong->right | McNemar p | accuracy change, points [95% CI, documents resampled] |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| en | 224 | 184 | 180 | 4 | 4 | 0 | 0 | 0 | 0 | 0 | 4 (100%) | 4 (100%) | 6 | 0.75 | +0.9 [-1.4, +3.3] (10 docs) |

### keep ~22% `B64m10k16W256a1u` by language

| | questions | exact right | of those, still right | newly wrong | DS | NM | FV | OM | MU | OV | silent strict (DS+NM) | silent broad (+FV) | wrong->right | McNemar p | accuracy change, points [95% CI, documents resampled] |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| en | 552 | 478 | 463 | 15 | 13 | 0 | 0 | 0 | 0 | 2 | 13 (87%) | 13 (87%) | 9 | 0.31 | -1.1 [-2.8, +0.7] (26 docs) |
| zh | 130 | 120 | 116 | 4 | 3 | 1 | 0 | 0 | 0 | 0 | 4 (100%) | 4 (100%) | 1 | 0.38 | -2.3 [-4.6, +0.0] (6 docs) |
| log | 130 | 111 | 109 | 2 | 2 | 0 | 0 | 0 | 0 | 0 | 2 (100%) | 2 (100%) | 9 | 0.07 | +5.4 [+0.9, +8.6] (6 docs) |

### keep ~10% `B64m4k8W256a1u` by language

| | questions | exact right | of those, still right | newly wrong | DS | NM | FV | OM | MU | OV | silent strict (DS+NM) | silent broad (+FV) | wrong->right | McNemar p | accuracy change, points [95% CI, documents resampled] |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| en | 436 | 376 | 343 | 33 | 20 | 7 | 2 | 0 | 0 | 4 | 27 (82%) | 29 (88%) | 15 | 0.01 | -4.1 [-7.3, -0.3] (22 docs) |
| zh | 130 | 120 | 109 | 11 | 10 | 1 | 0 | 0 | 0 | 0 | 11 (100%) | 11 (100%) | 2 | 0.02 | -6.9 [-13.0, -0.7] (6 docs) |
| log | 130 | 111 | 98 | 13 | 9 | 3 | 0 | 1 | 0 | 0 | 12 (92%) | 12 (92%) | 9 | 0.52 | -3.1 [-9.2, +3.1] (6 docs) |

### keep ~5% `B64m2k4W256a1u` by language

| | questions | exact right | of those, still right | newly wrong | DS | NM | FV | OM | MU | OV | silent strict (DS+NM) | silent broad (+FV) | wrong->right | McNemar p | accuracy change, points [95% CI, documents resampled] |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| en | 224 | 184 | 77 | 107 | 65 | 2 | 6 | 6 | 0 | 28 | 67 (63%) | 73 (68%) | 8 | 3.1e-23 | -44.2 [-47.6, -40.6] (10 docs) |

### 4 summaries, 4 blocks open (~6%) `m4k4` by language

| | questions | exact right | of those, still right | newly wrong | DS | NM | FV | OM | MU | OV | silent strict (DS+NM) | silent broad (+FV) | wrong->right | McNemar p | accuracy change, points [95% CI, documents resampled] |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| en | 224 | 184 | 130 | 54 | 42 | 2 | 0 | 2 | 0 | 8 | 44 (81%) | 44 (81%) | 14 | 1.1e-06 | -17.9 [-25.4, -10.3] (10 docs) |

### keep ~10% + sticky 4 steps `B64m4k8W256a1us4` by language

| | questions | exact right | of those, still right | newly wrong | DS | NM | FV | OM | MU | OV | silent strict (DS+NM) | silent broad (+FV) | wrong->right | McNemar p | accuracy change, points [95% CI, documents resampled] |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| en | 436 | 376 | 347 | 29 | 19 | 4 | 1 | 0 | 0 | 5 | 23 (79%) | 24 (83%) | 15 | 0.05 | -3.2 [-6.2, +0.3] (22 docs) |

### keep ~10%, exact prefill `B64m4k8W256a1u+xp` by language

| | questions | exact right | of those, still right | newly wrong | DS | NM | FV | OM | MU | OV | silent strict (DS+NM) | silent broad (+FV) | wrong->right | McNemar p | accuracy change, points [95% CI, documents resampled] |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| en | 224 | 184 | 163 | 21 | 12 | 5 | 2 | 0 | 0 | 2 | 17 (81%) | 19 (90%) | 11 | 0.11 | -4.5 [-9.0, +0.9] (10 docs) |

### recent 16K exact `B64m4k8W16384a1u` by language

| | questions | exact right | of those, still right | newly wrong | DS | NM | FV | OM | MU | OV | silent strict (DS+NM) | silent broad (+FV) | wrong->right | McNemar p | accuracy change, points [95% CI, documents resampled] |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| en | 116 | 89 | 82 | 7 | 4 | 2 | 0 | 0 | 0 | 1 | 6 (86%) | 6 (86%) | 8 | 1.00 | +0.9 [-4.3, +5.2] (4 docs) |

### recent 32K exact `B64m4k8W32768a1u` by language

| | questions | exact right | of those, still right | newly wrong | DS | NM | FV | OM | MU | OV | silent strict (DS+NM) | silent broad (+FV) | wrong->right | McNemar p | accuracy change, points [95% CI, documents resampled] |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| en | 232 | 191 | 177 | 14 | 7 | 0 | 0 | 1 | 0 | 6 | 7 (50%) | 7 (50%) | 6 | 0.12 | -3.4 [-8.2, +1.7] (8 docs) |

### 8-bit KV quantisation (group 32) `q8g32` by language

| | questions | exact right | of those, still right | newly wrong | DS | NM | FV | OM | MU | OV | silent strict (DS+NM) | silent broad (+FV) | wrong->right | McNemar p | accuracy change, points [95% CI, documents resampled] |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| en | 224 | 184 | 183 | 1 | 1 | 0 | 0 | 0 | 0 | 0 | 1 (100%) | 1 (100%) | 1 | 1.00 | +0.0 [-1.4, +1.2] (10 docs) |
| zh | 130 | 120 | 120 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1.00 | +0.0 [+0.0, +0.0] (6 docs) |
| log | 130 | 111 | 111 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1.00 | +0.0 [+0.0, +0.0] (6 docs) |

### 4-bit KV quantisation (group 32) `q4g32` by language

| | questions | exact right | of those, still right | newly wrong | DS | NM | FV | OM | MU | OV | silent strict (DS+NM) | silent broad (+FV) | wrong->right | McNemar p | accuracy change, points [95% CI, documents resampled] |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| en | 224 | 184 | 172 | 12 | 6 | 0 | 1 | 0 | 0 | 5 | 6 (50%) | 7 (58%) | 4 | 0.08 | -3.6 [-5.9, -1.3] (10 docs) |
| zh | 130 | 120 | 118 | 2 | 1 | 0 | 0 | 0 | 0 | 1 | 1 (50%) | 1 (50%) | 2 | 1.00 | +0.0 [-3.7, +3.5] (6 docs) |
| log | 130 | 111 | 105 | 6 | 5 | 0 | 0 | 1 | 0 | 0 | 5 (83%) | 5 (83%) | 10 | 0.45 | +3.1 [-0.8, +5.7] (6 docs) |

### Quest-style pages, read ~22% `quest22` by language

| | questions | exact right | of those, still right | newly wrong | DS | NM | FV | OM | MU | OV | silent strict (DS+NM) | silent broad (+FV) | wrong->right | McNemar p | accuracy change, points [95% CI, documents resampled] |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| en | 224 | 184 | 169 | 15 | 11 | 1 | 0 | 0 | 0 | 3 | 12 (80%) | 12 (80%) | 12 | 0.70 | -1.3 [-5.9, +3.3] (10 docs) |
| log | 130 | 111 | 94 | 17 | 14 | 0 | 0 | 1 | 0 | 2 | 14 (82%) | 14 (82%) | 6 | 0.03 | -8.5 [-18.5, -1.2] (6 docs) |

### Quest-style pages, read ~10% `quest10` by language

| | questions | exact right | of those, still right | newly wrong | DS | NM | FV | OM | MU | OV | silent strict (DS+NM) | silent broad (+FV) | wrong->right | McNemar p | accuracy change, points [95% CI, documents resampled] |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| en | 224 | 184 | 131 | 53 | 34 | 0 | 0 | 4 | 0 | 15 | 34 (64%) | 34 (64%) | 12 | 2.8e-07 | -18.3 [-26.2, -12.6] (10 docs) |
| log | 130 | 111 | 56 | 55 | 32 | 2 | 5 | 2 | 0 | 14 | 34 (62%) | 39 (71%) | 5 | 1.0e-11 | -38.5 [-56.5, -25.0] (6 docs) |

### SnapKV-style eviction, keep ~22% `snap22` by language

| | questions | exact right | of those, still right | newly wrong | DS | NM | FV | OM | MU | OV | silent strict (DS+NM) | silent broad (+FV) | wrong->right | McNemar p | accuracy change, points [95% CI, documents resampled] |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| en | 224 | 184 | 182 | 2 | 1 | 0 | 0 | 1 | 0 | 0 | 1 (50%) | 1 (50%) | 2 | 1.00 | +0.0 [-1.3, +1.3] (10 docs) |
| log | 130 | 111 | 110 | 1 | 1 | 0 | 0 | 0 | 0 | 0 | 1 (100%) | 1 (100%) | 3 | 0.62 | +1.5 [-1.9, +4.6] (6 docs) |

### SnapKV-style eviction, keep ~10% `snap10` by language

| | questions | exact right | of those, still right | newly wrong | DS | NM | FV | OM | MU | OV | silent strict (DS+NM) | silent broad (+FV) | wrong->right | McNemar p | accuracy change, points [95% CI, documents resampled] |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| en | 224 | 184 | 183 | 1 | 1 | 0 | 0 | 0 | 0 | 0 | 1 (100%) | 1 (100%) | 3 | 0.62 | +0.9 [-0.9, +3.1] (10 docs) |
| log | 130 | 111 | 110 | 1 | 0 | 0 | 0 | 1 | 0 | 0 | 0 (0%) | 0 (0%) | 2 | 1.00 | +0.8 [-1.9, +3.1] (6 docs) |

### exact model, second run (noise check) `exact_rerun` by language

| | questions | exact right | of those, still right | newly wrong | DS | NM | FV | OM | MU | OV | silent strict (DS+NM) | silent broad (+FV) | wrong->right | McNemar p | accuracy change, points [95% CI, documents resampled] |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| en | 116 | 89 | 88 | 1 | 1 | 0 | 0 | 0 | 0 | 0 | 1 (100%) | 1 (100%) | 0 | 1.00 | -0.9 [-2.6, +0.0] (4 docs) |
| zh | 58 | 49 | 48 | 1 | 1 | 0 | 0 | 0 | 0 | 0 | 1 (100%) | 1 (100%) | 1 | 1.00 | +0.0 [-3.4, +3.4] (2 docs) |
| log | 58 | 44 | 44 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1.00 | +0.0 [+0.0, +0.0] (2 docs) |

### quest10+xp `quest10+xp` by language

| | questions | exact right | of those, still right | newly wrong | DS | NM | FV | OM | MU | OV | silent strict (DS+NM) | silent broad (+FV) | wrong->right | McNemar p | accuracy change, points [95% CI, documents resampled] |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| en | 224 | 184 | 170 | 14 | 10 | 2 | 1 | 1 | 0 | 0 | 12 (86%) | 13 (93%) | 0 | 1.2e-04 | -6.2 [-9.4, -3.5] (10 docs) |
| log | 130 | 111 | 94 | 17 | 4 | 9 | 2 | 1 | 0 | 1 | 13 (76%) | 15 (88%) | 4 | 7.2e-03 | -10.0 [-19.4, -1.3] (6 docs) |

### quest22+xp `quest22+xp` by language

| | questions | exact right | of those, still right | newly wrong | DS | NM | FV | OM | MU | OV | silent strict (DS+NM) | silent broad (+FV) | wrong->right | McNemar p | accuracy change, points [95% CI, documents resampled] |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| en | 224 | 184 | 179 | 5 | 3 | 0 | 0 | 0 | 0 | 2 | 3 (60%) | 3 (60%) | 1 | 0.22 | -1.8 [-3.4, -0.4] (10 docs) |
| log | 130 | 111 | 105 | 6 | 2 | 2 | 1 | 1 | 0 | 0 | 4 (67%) | 5 (83%) | 4 | 0.75 | -1.5 [-6.5, +2.8] (6 docs) |

### keep ~22% `B64m10k16W256a1u` by question type

| | questions | exact right | of those, still right | newly wrong | DS | NM | FV | OM | MU | OV | silent strict (DS+NM) | silent broad (+FV) | wrong->right | McNemar p | accuracy change, points [95% CI, documents resampled] |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| S | 244 | 243 | 242 | 1 | 1 | 0 | 0 | 0 | 0 | 0 | 1 (100%) | 1 (100%) | 0 | 1.00 | -0.4 [-1.3, +0.0] (38 docs) |
| M | 122 | 118 | 115 | 3 | 2 | 1 | 0 | 0 | 0 | 0 | 3 (100%) | 3 (100%) | 1 | 0.62 | -1.6 [-4.1, +0.0] (38 docs) |
| D | 204 | 151 | 143 | 8 | 8 | 0 | 0 | 0 | 0 | 0 | 8 (100%) | 8 (100%) | 5 | 0.58 | -1.5 [-5.2, +2.2] (38 docs) |
| I | 204 | 161 | 153 | 8 | 7 | 0 | 0 | 0 | 0 | 1 | 7 (88%) | 7 (88%) | 11 | 0.65 | +1.5 [-3.4, +6.9] (38 docs) |
| F | 38 | 36 | 35 | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 0 (0%) | 0 (0%) | 2 | 1.00 | +2.6 [-5.3, +10.5] (38 docs) |

### keep ~22% `B64m10k16W256a1u` by language / length

| | questions | exact right | of those, still right | newly wrong | DS | NM | FV | OM | MU | OV | silent strict (DS+NM) | silent broad (+FV) | wrong->right | McNemar p | accuracy change, points [95% CI, documents resampled] |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| en / 4000 | 104 | 101 | 101 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1.00 | +0.0 [+0.0, +0.0] (8 docs) |
| en / 16000 | 108 | 95 | 93 | 2 | 2 | 0 | 0 | 0 | 0 | 0 | 2 (100%) | 2 (100%) | 3 | 1.00 | +0.9 [-1.9, +3.7] (6 docs) |
| en / 32000 | 108 | 91 | 89 | 2 | 2 | 0 | 0 | 0 | 0 | 0 | 2 (100%) | 2 (100%) | 0 | 0.50 | -1.9 [-3.7, +0.0] (4 docs) |
| en / 48000 | 58 | 53 | 49 | 4 | 4 | 0 | 0 | 0 | 0 | 0 | 4 (100%) | 4 (100%) | 0 | 0.12 | -6.9 [-6.9, -6.9] (2 docs) |
| en / 64000 | 116 | 89 | 85 | 4 | 4 | 0 | 0 | 0 | 0 | 0 | 4 (100%) | 4 (100%) | 6 | 0.75 | +1.7 [-1.7, +5.2] (4 docs) |
| en / 128000 | 58 | 49 | 46 | 3 | 1 | 0 | 0 | 0 | 0 | 2 | 1 (33%) | 1 (33%) | 0 | 0.25 | -5.2 [-10.3, +0.0] (2 docs) |
| log / 16000 | 72 | 67 | 66 | 1 | 1 | 0 | 0 | 0 | 0 | 0 | 1 (100%) | 1 (100%) | 2 | 1.00 | +1.4 [+0.0, +4.2] (4 docs) |
| log / 64000 | 58 | 44 | 43 | 1 | 1 | 0 | 0 | 0 | 0 | 0 | 1 (100%) | 1 (100%) | 7 | 0.07 | +10.3 [+10.3, +10.3] (2 docs) |
| zh / 16000 | 72 | 71 | 71 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1.00 | +0.0 [+0.0, +0.0] (4 docs) |
| zh / 64000 | 58 | 49 | 45 | 4 | 3 | 1 | 0 | 0 | 0 | 0 | 4 (100%) | 4 (100%) | 1 | 0.38 | -5.2 [-6.9, -3.4] (2 docs) |

### keep ~10% `B64m4k8W256a1u` by question type

| | questions | exact right | of those, still right | newly wrong | DS | NM | FV | OM | MU | OV | silent strict (DS+NM) | silent broad (+FV) | wrong->right | McNemar p | accuracy change, points [95% CI, documents resampled] |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| S | 212 | 212 | 202 | 10 | 4 | 5 | 1 | 0 | 0 | 0 | 9 (90%) | 10 (100%) | 0 | 2.0e-03 | -4.7 [-7.8, -1.9] (34 docs) |
| M | 106 | 103 | 89 | 14 | 9 | 5 | 0 | 0 | 0 | 0 | 14 (100%) | 14 (100%) | 1 | 9.8e-04 | -12.3 [-20.8, -4.7] (34 docs) |
| D | 172 | 128 | 115 | 13 | 12 | 1 | 0 | 0 | 0 | 0 | 13 (100%) | 13 (100%) | 8 | 0.38 | -2.9 [-8.1, +2.5] (34 docs) |
| I | 172 | 132 | 114 | 18 | 13 | 0 | 1 | 0 | 0 | 4 | 13 (72%) | 14 (78%) | 15 | 0.73 | -1.7 [-10.3, +7.0] (34 docs) |
| F | 34 | 32 | 30 | 2 | 1 | 0 | 0 | 1 | 0 | 0 | 1 (50%) | 1 (50%) | 2 | 1.00 | +0.0 [-11.8, +11.8] (34 docs) |

### keep ~10% `B64m4k8W256a1u` by language / length

| | questions | exact right | of those, still right | newly wrong | DS | NM | FV | OM | MU | OV | silent strict (DS+NM) | silent broad (+FV) | wrong->right | McNemar p | accuracy change, points [95% CI, documents resampled] |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| en / 4000 | 104 | 101 | 100 | 1 | 0 | 1 | 0 | 0 | 0 | 0 | 1 (100%) | 1 (100%) | 1 | 1.00 | +0.0 [-2.9, +2.9] (8 docs) |
| en / 16000 | 108 | 95 | 85 | 10 | 7 | 2 | 0 | 0 | 0 | 1 | 9 (90%) | 9 (90%) | 3 | 0.09 | -6.5 [-13.0, +0.9] (6 docs) |
| en / 32000 | 108 | 91 | 82 | 9 | 3 | 3 | 1 | 0 | 0 | 2 | 6 (67%) | 7 (78%) | 2 | 0.07 | -6.5 [-9.3, -3.7] (4 docs) |
| en / 64000 | 116 | 89 | 76 | 13 | 10 | 1 | 1 | 0 | 0 | 1 | 11 (85%) | 12 (92%) | 9 | 0.52 | -3.4 [-12.1, +8.6] (4 docs) |
| log / 16000 | 72 | 67 | 62 | 5 | 3 | 1 | 0 | 1 | 0 | 0 | 4 (80%) | 4 (80%) | 2 | 0.45 | -4.2 [-9.7, +2.8] (4 docs) |
| log / 64000 | 58 | 44 | 36 | 8 | 6 | 2 | 0 | 0 | 0 | 0 | 8 (100%) | 8 (100%) | 7 | 1.00 | -1.7 [-10.3, +6.9] (2 docs) |
| zh / 16000 | 72 | 71 | 65 | 6 | 6 | 0 | 0 | 0 | 0 | 0 | 6 (100%) | 6 (100%) | 1 | 0.12 | -6.9 [-13.9, +1.4] (4 docs) |
| zh / 64000 | 58 | 49 | 44 | 5 | 4 | 1 | 0 | 0 | 0 | 0 | 5 (100%) | 5 (100%) | 1 | 0.22 | -6.9 [-13.8, +0.0] (2 docs) |

### keep ~5% `B64m2k4W256a1u` by question type

| | questions | exact right | of those, still right | newly wrong | DS | NM | FV | OM | MU | OV | silent strict (DS+NM) | silent broad (+FV) | wrong->right | McNemar p | accuracy change, points [95% CI, documents resampled] |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| S | 68 | 68 | 40 | 28 | 13 | 0 | 2 | 0 | 0 | 13 | 13 (46%) | 15 (54%) | 0 | 7.5e-09 | -41.2 [-51.4, -29.0] (10 docs) |
| M | 34 | 33 | 6 | 27 | 20 | 2 | 1 | 4 | 0 | 0 | 22 (81%) | 23 (85%) | 0 | 1.5e-08 | -79.4 [-91.4, -66.7] (10 docs) |
| D | 56 | 33 | 20 | 13 | 13 | 0 | 0 | 0 | 0 | 0 | 13 (100%) | 13 (100%) | 6 | 0.17 | -12.5 [-22.7, -5.4] (10 docs) |
| I | 56 | 40 | 9 | 31 | 17 | 0 | 2 | 0 | 0 | 12 | 17 (55%) | 19 (61%) | 2 | 1.3e-07 | -51.8 [-64.3, -38.3] (10 docs) |
| F | 10 | 10 | 2 | 8 | 2 | 0 | 1 | 2 | 0 | 3 | 2 (25%) | 3 (38%) | 0 | 7.8e-03 | -80.0 [-100.0, -50.0] (10 docs) |

### keep ~5% `B64m2k4W256a1u` by language / length

| | questions | exact right | of those, still right | newly wrong | DS | NM | FV | OM | MU | OV | silent strict (DS+NM) | silent broad (+FV) | wrong->right | McNemar p | accuracy change, points [95% CI, documents resampled] |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| en / 16000 | 108 | 95 | 46 | 49 | 31 | 1 | 3 | 5 | 0 | 9 | 32 (65%) | 35 (71%) | 4 | 7.1e-11 | -41.7 [-46.3, -37.0] (6 docs) |
| en / 64000 | 116 | 89 | 31 | 58 | 34 | 1 | 3 | 1 | 0 | 19 | 35 (60%) | 38 (66%) | 4 | 2.6e-13 | -46.6 [-50.0, -43.1] (4 docs) |

### 4 summaries, 4 blocks open (~6%) `m4k4` by question type

| | questions | exact right | of those, still right | newly wrong | DS | NM | FV | OM | MU | OV | silent strict (DS+NM) | silent broad (+FV) | wrong->right | McNemar p | accuracy change, points [95% CI, documents resampled] |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| S | 68 | 68 | 58 | 10 | 8 | 0 | 0 | 0 | 0 | 2 | 8 (80%) | 8 (80%) | 0 | 2.0e-03 | -14.7 [-25.7, -4.7] (10 docs) |
| M | 34 | 33 | 17 | 16 | 13 | 2 | 0 | 1 | 0 | 0 | 15 (94%) | 15 (94%) | 0 | 3.1e-05 | -47.1 [-67.6, -24.2] (10 docs) |
| D | 56 | 33 | 23 | 10 | 10 | 0 | 0 | 0 | 0 | 0 | 10 (100%) | 10 (100%) | 5 | 0.30 | -8.9 [-21.2, +2.1] (10 docs) |
| I | 56 | 40 | 25 | 15 | 9 | 0 | 0 | 0 | 0 | 6 | 9 (60%) | 9 (60%) | 9 | 0.31 | -10.7 [-23.5, +2.3] (10 docs) |
| F | 10 | 10 | 7 | 3 | 2 | 0 | 0 | 1 | 0 | 0 | 2 (67%) | 2 (67%) | 0 | 0.25 | -30.0 [-60.0, +0.0] (10 docs) |

### 4 summaries, 4 blocks open (~6%) `m4k4` by language / length

| | questions | exact right | of those, still right | newly wrong | DS | NM | FV | OM | MU | OV | silent strict (DS+NM) | silent broad (+FV) | wrong->right | McNemar p | accuracy change, points [95% CI, documents resampled] |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| en / 16000 | 108 | 95 | 78 | 17 | 12 | 1 | 0 | 1 | 0 | 3 | 13 (76%) | 13 (76%) | 7 | 0.06 | -9.3 [-15.7, -3.7] (6 docs) |
| en / 64000 | 116 | 89 | 52 | 37 | 30 | 1 | 0 | 1 | 0 | 5 | 31 (84%) | 31 (84%) | 7 | 5.3e-06 | -25.9 [-36.2, -19.0] (4 docs) |

### Near-miss answers: each configuration against the exact model's own errors (Fisher exact test)

Is the share of near-miss (NM) answers among a configuration's newly wrong answers different from the share among the exact model's own errors on the same documents? Two-sided Fisher exact p on the 2x2 table (NM / not NM) x (configuration / exact model). The test treats questions as independent, which they are not quite (same documents), so read small p-values with that in mind.

| configuration | newly wrong | of those NM | exact model's errors (same documents) | of those NM | Fisher p |
|---|---|---|---|---|---|
| keep ~57% `B64m32k16W256a1u` | 4 | 0 | 40 | 0 | 1.00 |
| keep ~22% `B64m10k16W256a1u` | 21 | 1 | 103 | 0 | 0.17 |
| keep ~10% `B64m4k8W256a1u` | 57 | 11 | 89 | 0 | 1.7e-05 |
| keep ~5% `B64m2k4W256a1u` | 107 | 2 | 40 | 0 | 1.00 |
| 4 summaries, 4 blocks open (~6%) `m4k4` | 54 | 2 | 40 | 0 | 0.51 |
| keep ~10% + sticky 4 steps `B64m4k8W256a1us4` | 29 | 4 | 60 | 0 | 9.7e-03 |
| keep ~10%, exact prefill `B64m4k8W256a1u+xp` | 21 | 5 | 40 | 0 | 3.4e-03 |
| recent 16K exact `B64m4k8W16384a1u` | 7 | 2 | 27 | 0 | 0.04 |
| recent 32K exact `B64m4k8W32768a1u` | 14 | 0 | 41 | 0 | 1.00 |
| 8-bit KV quantisation (group 32) `q8g32` | 1 | 0 | 69 | 0 | 1.00 |
| 4-bit KV quantisation (group 32) `q4g32` | 20 | 0 | 69 | 0 | 1.00 |
| Quest-style pages, read ~22% `quest22` | 32 | 1 | 59 | 0 | 0.35 |
| Quest-style pages, read ~10% `quest10` | 108 | 2 | 59 | 0 | 0.54 |
| SnapKV-style eviction, keep ~22% `snap22` | 3 | 0 | 59 | 0 | 1.00 |
| SnapKV-style eviction, keep ~10% `snap10` | 2 | 0 | 59 | 0 | 1.00 |
| exact model, second run (noise check) `exact_rerun` | 2 | 0 | 50 | 0 | 1.00 |
| quest10+xp `quest10+xp` | 31 | 11 | 59 | 0 | 2.0e-06 |
| quest22+xp `quest22+xp` | 11 | 2 | 59 | 0 | 0.02 |

### Sub-kinds of distractor substitution (all configurations)

| configuration | DS-same (other status of the same operation) | DS-cross (another record) |
|---|---|---|
| keep ~57% `B64m32k16W256a1u` | 3 | 1 |
| keep ~22% `B64m10k16W256a1u` | 8 | 10 |
| keep ~10% `B64m4k8W256a1u` | 10 | 29 |
| keep ~5% `B64m2k4W256a1u` | 10 | 55 |
| 4 summaries, 4 blocks open (~6%) `m4k4` | 8 | 34 |
| keep ~10% + sticky 4 steps `B64m4k8W256a1us4` | 5 | 14 |
| keep ~10%, exact prefill `B64m4k8W256a1u+xp` | 2 | 10 |
| recent 16K exact `B64m4k8W16384a1u` | 1 | 3 |
| recent 32K exact `B64m4k8W32768a1u` | 2 | 5 |
| 8-bit KV quantisation (group 32) `q8g32` | 1 | 0 |
| 4-bit KV quantisation (group 32) `q4g32` | 3 | 9 |
| Quest-style pages, read ~22% `quest22` | 5 | 20 |
| Quest-style pages, read ~10% `quest10` | 13 | 53 |
| SnapKV-style eviction, keep ~22% `snap22` | 1 | 1 |
| SnapKV-style eviction, keep ~10% `snap10` | 0 | 1 |
| exact model, second run (noise check) `exact_rerun` | 1 | 1 |
| quest10+xp `quest10+xp` | 3 | 11 |
| quest22+xp `quest22+xp` | 2 | 3 |
