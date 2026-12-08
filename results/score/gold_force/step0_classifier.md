# What kind of errors does KV compression add? (result files probe_w1c_*.json)

Only questions the exact model answered correctly are counted. Categories: DS = another record's value from the same document; NM = not in the document, within edit distance 2 of the gold value; FV = other well-formed value not in the document; OM = part of a multi-value answer missing; MU = gold listed together with a distractor; OV = overt failure. McNemar p = exact two-sided binomial test of 'newly wrong' against 'wrong->right' (the paired flips in the two directions); a large p means the flips are balanced, i.e. no detectable net change in accuracy. Accuracy change = (wrong->right minus newly wrong) / questions, in percentage points; its 95% interval comes from resampling whole documents 10,000 times (questions of one document share its text, so they are not independent; with few documents the interval is rough).

Exact model's own errors by category (all documents), for comparison: en: DS=20, zh: , log: . Total 20, of which NM = 0.

### By configuration (all lengths and languages each one was run on)

| | questions | exact right | of those, still right | newly wrong | DS | NM | FV | OM | MU | OV | silent strict (DS+NM) | silent broad (+FV) | wrong->right | McNemar p | accuracy change, points [95% CI, documents resampled] |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| gold_all | 94 | 74 | 72 | 2 | 2 | 0 | 0 | 0 | 0 | 0 | 2 (100%) | 2 (100%) | 8 | 0.11 | +6.4 [+1.4, +11.4] (4 docs) |
| gold_early | 94 | 74 | 69 | 5 | 3 | 2 | 0 | 0 | 0 | 0 | 5 (100%) | 5 (100%) | 8 | 0.58 | +3.2 [-2.9, +11.4] (4 docs) |
| gold_late | 94 | 74 | 69 | 5 | 4 | 0 | 0 | 0 | 0 | 1 | 4 (80%) | 4 (80%) | 9 | 0.42 | +4.3 [+0.0, +11.4] (4 docs) |
| oracle | 94 | 74 | 72 | 2 | 2 | 0 | 0 | 0 | 0 | 0 | 2 (100%) | 2 (100%) | 8 | 0.11 | +6.4 [+0.0, +14.3] (4 docs) |
| plain | 94 | 74 | 67 | 7 | 5 | 1 | 0 | 0 | 0 | 1 | 6 (86%) | 6 (86%) | 8 | 1.00 | +1.1 [-6.4, +10.5] (4 docs) |
| rand_all | 94 | 74 | 67 | 7 | 5 | 2 | 0 | 0 | 0 | 0 | 7 (100%) | 7 (100%) | 8 | 1.00 | +1.1 [-8.6, +13.3] (4 docs) |

### gold_all `gold_all` by language

| | questions | exact right | of those, still right | newly wrong | DS | NM | FV | OM | MU | OV | silent strict (DS+NM) | silent broad (+FV) | wrong->right | McNemar p | accuracy change, points [95% CI, documents resampled] |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| en | 94 | 74 | 72 | 2 | 2 | 0 | 0 | 0 | 0 | 0 | 2 (100%) | 2 (100%) | 8 | 0.11 | +6.4 [+1.4, +11.4] (4 docs) |

### gold_early `gold_early` by language

| | questions | exact right | of those, still right | newly wrong | DS | NM | FV | OM | MU | OV | silent strict (DS+NM) | silent broad (+FV) | wrong->right | McNemar p | accuracy change, points [95% CI, documents resampled] |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| en | 94 | 74 | 69 | 5 | 3 | 2 | 0 | 0 | 0 | 0 | 5 (100%) | 5 (100%) | 8 | 0.58 | +3.2 [-2.9, +11.4] (4 docs) |

### gold_late `gold_late` by language

| | questions | exact right | of those, still right | newly wrong | DS | NM | FV | OM | MU | OV | silent strict (DS+NM) | silent broad (+FV) | wrong->right | McNemar p | accuracy change, points [95% CI, documents resampled] |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| en | 94 | 74 | 69 | 5 | 4 | 0 | 0 | 0 | 0 | 1 | 4 (80%) | 4 (80%) | 9 | 0.42 | +4.3 [+0.0, +11.4] (4 docs) |

### oracle `oracle` by language

| | questions | exact right | of those, still right | newly wrong | DS | NM | FV | OM | MU | OV | silent strict (DS+NM) | silent broad (+FV) | wrong->right | McNemar p | accuracy change, points [95% CI, documents resampled] |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| en | 94 | 74 | 72 | 2 | 2 | 0 | 0 | 0 | 0 | 0 | 2 (100%) | 2 (100%) | 8 | 0.11 | +6.4 [+0.0, +14.3] (4 docs) |

### plain `plain` by language

| | questions | exact right | of those, still right | newly wrong | DS | NM | FV | OM | MU | OV | silent strict (DS+NM) | silent broad (+FV) | wrong->right | McNemar p | accuracy change, points [95% CI, documents resampled] |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| en | 94 | 74 | 67 | 7 | 5 | 1 | 0 | 0 | 0 | 1 | 6 (86%) | 6 (86%) | 8 | 1.00 | +1.1 [-6.4, +10.5] (4 docs) |

### rand_all `rand_all` by language

| | questions | exact right | of those, still right | newly wrong | DS | NM | FV | OM | MU | OV | silent strict (DS+NM) | silent broad (+FV) | wrong->right | McNemar p | accuracy change, points [95% CI, documents resampled] |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| en | 94 | 74 | 67 | 7 | 5 | 2 | 0 | 0 | 0 | 0 | 7 (100%) | 7 (100%) | 8 | 1.00 | +1.1 [-8.6, +13.3] (4 docs) |

### Near-miss answers: each configuration against the exact model's own errors (Fisher exact test)

Is the share of near-miss (NM) answers among a configuration's newly wrong answers different from the share among the exact model's own errors on the same documents? Two-sided Fisher exact p on the 2x2 table (NM / not NM) x (configuration / exact model). The test treats questions as independent, which they are not quite (same documents), so read small p-values with that in mind.

| configuration | newly wrong | of those NM | exact model's errors (same documents) | of those NM | Fisher p |
|---|---|---|---|---|---|
| gold_all `gold_all` | 2 | 0 | 20 | 0 | 1.00 |
| gold_early `gold_early` | 5 | 2 | 20 | 0 | 0.03 |
| gold_late `gold_late` | 5 | 0 | 20 | 0 | 1.00 |
| oracle `oracle` | 2 | 0 | 20 | 0 | 1.00 |
| plain `plain` | 7 | 1 | 20 | 0 | 0.26 |
| rand_all `rand_all` | 7 | 2 | 20 | 0 | 0.06 |

### Sub-kinds of distractor substitution (all configurations)

| configuration | DS-same (other status of the same operation) | DS-cross (another record) |
|---|---|---|
| gold_all `gold_all` | 0 | 2 |
| gold_early `gold_early` | 0 | 3 |
| gold_late `gold_late` | 0 | 4 |
| oracle `oracle` | 0 | 2 |
| plain `plain` | 0 | 5 |
| rand_all `rand_all` | 0 | 5 |
