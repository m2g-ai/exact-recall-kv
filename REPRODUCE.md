# Reproducing the dataset and the results

Every file in `data/test/` and `results/` is listed here with the command that made it. Commands are run from the
repository root. Section 7 lists what was re-checked when this release was assembled (2026-12-08) and what was not.

## 1. Environment and hardware

| | used for the stored results | used for the checks in section 7 |
|---|---|---|
| Python | 3.12 | 3.12 |
| torch | 2.15.0, Intel XPU build | 2.15.0, CPU build |
| transformers / tokenizers | 5.26.0 / 0.23.3 | 5.26.0 / 0.23.3 |
| numpy | 2.5 | 2.5 |
| gguf (GGUF weights only) | 0.19.0 | not used |
| hardware | Intel Arc Pro B60 GPUs, 24 GB each, one experiment per GPU; desktop host with 128 GB RAM | CPU only |
| precision | bf16 weights and KV buffers | fp32 (smoke test) |

`baselines/device.py` also selects `cuda` and `mps`; those paths were not run. Settings that change memory handling
only (`ERKV_EMPTY_CACHE=1`, `ERKV_PREFILL_EMPTY_CACHE=k`, used for the 27B model at 64K) do not change the computation.

**Reruns are not bit-identical.** On the GPU used, a bf16 matrix product that sums over more than about 15K elements
is not computed in a fixed order, so the exact model run twice gives slightly different logits beyond ~15K tokens of
context. The `exact_rerun` files measure this noise: Qwen3.5-4B at 64K, 2 of 182 right answers turned wrong and 1
wrong answer turned right (`results/score/q35/step0_classifier.md`); next-token KL between the two exact runs is
0.001 on prose and up to 0.105 on the OpenSSH log (`results/lm_tables/qwen3.5-4b_64k_summary.md`). A rerun on other
hardware should agree statistically, not answer by answer.

## 2. Models

Model folders go under `models/` (or the folder in `ERKV_MODEL_DIR`) with the names in `baselines/configs.py`;
nothing is downloaded by the code.

| key | folder | public checkpoint |
|---|---|---|
| `q35` | `Qwen3.5-4B` | Qwen/Qwen3.5-4B (Hugging Face, bf16) |
| `q3vl` | `Qwen3-VL-4B-Instruct` | Qwen/Qwen3-VL-4B-Instruct (text path only) |
| `llama31` | `Llama-3.1-8B-Instruct` | meta-llama/Llama-3.1-8B-Instruct |
| `q352` | `Qwen3.5-2B` | Qwen/Qwen3.5-2B (size series only) |
| `q38g` | `Qwen3.8-27B-GGUF/Qwen3.8-27B-Q4_K_M.gguf` | unsloth/Qwen3.8-27B-GGUF, revision `f1bfb127c64f7072bdd2cad55f258b9c8b2910fe`, sha256 `7e78da5d7e3ae28d178121f58646953305f3e5bd3cb46f4a75584e8b6c6fe169`; model code and tokenizer from the `Qwen3.5-27B` folder (same structure) |
| `q35g` | `Qwen3.5-27B-GGUF/Qwen3.5-27B-Q4_K_M.gguf` | unsloth/Qwen3.5-27B-MTP-GGUF (the repository with the MTP layer; **not** unsloth/Qwen3.5-27B-GGUF, whose Q4_K_M file is a different one), revision `88fb5663d646bc78e1140648e8d8cb7d3e849908`, sha256 `130865c3ef0fd037cbc517021c39eace6b714ac8dc53645bdd2fe7311320b2f7`, with the HF folder `Qwen3.5-27B` (Qwen/Qwen3.5-27B) (size series only) |
| `q359g` | `Qwen3.5-9B-GGUF/Qwen3.5-9B-Q4_K_M.gguf` | unsloth/Qwen3.5-9B-GGUF, revision `3885219b6810b007914f3a7950a8d1b469d598a5`, sha256 `03b74727a860a56338e042c4420bb3f04b2fec5734175f4cb9fa853daf52b7e8`, with the HF folder `Qwen3.5-9B` (size series only) |
| `q35q4g` | `Qwen3.5-4B-GGUF/Qwen3.5-4B-Q4_K_M.gguf` | Q4_K_M GGUF made locally from Qwen/Qwen3.5-4B, not downloaded: its header names no publisher and it is not the file of unsloth/Qwen3.5-4B-GGUF. sha256 `ff058e71e453e1512466b9446ed8e5f06e2f91ea101460d8c93edc45639d156c` identifies the copy the experiments read (size series only) |

The three downloaded GGUF files are pinned by repository, revision and sha256; each hash was checked against the
file size and LFS sha256 the Hugging Face API lists for that revision (2026-12-08) and is the hash of the copy the
experiments read. The fourth (`q35q4g`) has no public source: to rerun that control, quantise Qwen/Qwen3.5-4B to
Q4_K_M yourself; the file will not be byte-identical to ours.

## 3. The dataset (`data/test/`)

```
python3 -I data/fetch_sources.py            # WikiText-2 raw + Project Gutenberg #24264, #23962, #2701 into data/sources/, sha256 checked
python -m bench.generate --tokenizer Qwen/Qwen3.5-4B --out data/test           # documents.jsonl, questions.jsonl, MANIFEST.tsv
python -m bench.generate --tokenizer Qwen/Qwen3.5-4B --check data/test/MANIFEST.tsv
```

`--tokenizer` takes a Hugging Face id or a local folder; only the tokenizer is loaded (CPU, seconds). The token-level
measurements also need the Loghub logs (not needed for the dataset):

```
bash data/fetch_loghub.sh                                    # Zenodo record 8196385: md5 and sha256 checked
python data/slice_loghub.py --tokenizer Qwen/Qwen3.5-4B      # the four 65,536-token slices, sha256 compared with the paper's
```

## 4. Question answering (`results/eval/`, `results/score/`, `results/docs_meta*.json`)

One command per row (add `--device` and the memory settings of section 1 as needed); `run_probes` writes
`out/eval/probe_<model>_test_<setting>.json` and skips documents already in that file:

```
python -m baselines.run_probes --model <model> --split test --data data/test --flavors <flavors> --lengths <lengths> --cfgs <setting> [--exact-prefill] [--types <types>]
```

| file in `results/eval/` | model | setting | flavors: lengths (tokens) |
|---|---|---|---|
| `probe_q35_test_exact.json` | q35 | `exact` | en: 4000,16000,32000,48000,64000,128000; zh, log: 16000,64000 |
| `probe_q35_test_B64m10k16W256a1u.json` | q35 | keep ~22% | as `exact` |
| `probe_q35_test_B64m4k8W256a1u.json` | q35 | keep ~10% | en: 4000,16000,32000,64000; zh, log: 16000,64000 |
| `probe_q35_test_B64m4k8W256a1us4.json` | q35 | keep ~10%, opened blocks stay open 4 steps | en: 4000,16000,32000,64000 |
| `probe_q35_test_B64m32k16W256a1u.json` | q35 | keep ~57% | en: 16000,64000 |
| `probe_q35_test_B64m2k4W256a1u.json` | q35 | keep ~5% | en: 16000,64000 |
| `probe_q35_test_m4k4.json` | q35 | 4 summaries, 4 blocks open (~6%) | en: 16000,64000 |
| `probe_q35_test_B64m4k8W256a1u+xp.json` | q35 | keep ~10%, document read exactly (`--exact-prefill`) | en: 16000,64000 |
| `probe_q35_test_B64m4k8W16384a1u.json` | q35 | keep ~10% outside a 16K exact recent window | en: 64000 |
| `probe_q35_test_B64m4k8W32768a1u.json` | q35 | the same with a 32K window | en: 48000,64000,128000 |
| `probe_q35_test_exact_rerun.json` | q35 | `exact_rerun` (noise check) | en, zh, log: 64000 |
| `probe_q35_test_q8g32.json`, `probe_q35_test_q4g32.json` | q35 | 8-bit / 4-bit KV, group 32 | en, zh, log: 16000,64000 |
| `probe_q35_test_quest22.json`, `probe_q35_test_quest10.json` | q35 | Quest-style pages, read 22% / 10%, selected at every step | en, log: 16000,64000 |
| `probe_q35_test_quest22+xp.json`, `probe_q35_test_quest10+xp.json` | q35 | the same with `--exact-prefill`: the prompt is read densely, pages are selected only while answering (as in the Quest paper) | en, log: 16000,64000 |
| `probe_q35_test_snap22.json`, `probe_q35_test_snap10.json` | q35 | SnapKV-style eviction to 22% / 10%, once, from the question's last tokens | en, log: 16000,64000 |
| `probe_q3vl_test_exact.json`, `probe_q3vl_test_B64m10k16W256a1u.json`, `probe_q3vl_test_B64m4k8W256a1u.json` | q3vl | exact, keep ~22%, keep ~10% | en, log: 16000 |
| `probe_llama31_test_exact.json`, `probe_llama31_test_exact_rerun.json`, `probe_llama31_test_B64m10k16W256a1u.json`, `probe_llama31_test_B64m4k8W256a1u.json`, `probe_llama31_test_quest10+xp.json` | llama31 | exact, exact rerun, keep ~22%, keep ~10%, Quest 10% with `--exact-prefill` | en, log: 16000 |
| `probe_q38g_test_exact.json`, `probe_q38g_test_q8g32.json`, `probe_q38g_test_q4g32.json`, `probe_q38g_test_B64m10k16W256a1u.json`, `probe_q38g_test_B64m4k8W256a1u.json` | q38g | exact, 8-bit KV, 4-bit KV, keep ~22%, keep ~10% | en: 64000 with `--types SMD`, then log: 64000 with `--types SD` (same output file) |

"keep ~x%" is the share of the 64K KV cache kept on the device under our own accounting (`baselines/configs.py`
`kv_bytes`). The Qwen3-VL and Llama runs read the same documents as Qwen3.5 (the paper built them with the Qwen3.5-4B
tokenizer, `--doc-tok q35`; with `--data data/test` the shipped documents are used directly). Prompts end with an empty
thinking block for the Qwen3.5 / Qwen3.8 keys (`NO_THINK_SUFFIX_MODELS`); Llama gets its own chat headers.

Scorer metadata and the error classification (pure Python, CPU, seconds):

```
python bench/dump_docs_meta.py                                         # results/docs_meta.json
python bench/dump_docs_meta.py --lengths 64000 --flavors en,log --types en:SMD,log:SD --out results/docs_meta_q38g.json
python bench/score.py --eval results/eval --prefix probe_q35_test_     --meta results/docs_meta.json      --out results/score/q35
python bench/score.py --eval results/eval --prefix probe_q3vl_test_    --meta results/docs_meta.json      --out results/score/q3vl
python bench/score.py --eval results/eval --prefix probe_llama31_test_ --meta results/docs_meta.json      --out results/score/llama31
python bench/score.py --eval results/eval --prefix probe_q38g_test_    --meta results/docs_meta_q38g.json --out results/score/q38g
```

Each `--out` folder gets `step0_classifier.md` (tables per setting, language, length and question type) and
`failures_classified.json` (every answer that changed, with its category): `results/score/q35/`, `results/score/q3vl/`,
`results/score/llama31/`, `results/score/q38g/` and (section 5) `results/score/gold_force/`, each with these two files.

`results/score/rescore_accent_fold.json` and `results/score/rescore_accent_fold.md` record a scoring-rule change made on 2026-12-07, before the
tables: names and cities are compared without accents (`Bogota` counts for `Bogotá`). Two stored answers changed from
wrong to right (both F questions); the stored files carry the new `ok` value and the old one as
`ok_before_accent_fold`. The other answers did not change.

## 5. Gold-block switch and SnapKV follow-up (`results/gold_force/`, `results/snap_followup/`)

```
python -m baselines.gold_force --model q35 --data data/test --out results/gold_force     # probe_w1c_<variant>.json, extra.json
python bench/score.py --eval results/gold_force --prefix probe_w1c_ --meta results/docs_meta.json --out results/score/gold_force
python baselines/table_gold_force.py results/gold_force results                          # tables (printed)

python -m baselines.snap_followup --model q35 --data data/test --out results/snap_followup/w1b.json   # also results/snap_followup/w1b_pairs.json
python baselines/table_snap_followup.py results/snap_followup/w1b.json results/docs_meta.json        # tables (printed)
```

`results/gold_force/` holds `probe_w1c_exact.json`, `probe_w1c_plain.json`, `probe_w1c_gold_all.json`,
`probe_w1c_gold_early.json`, `probe_w1c_gold_late.json`, `probe_w1c_rand_all.json`, `probe_w1c_oracle.json` and
`extra.json` (the variants are described at the top of `baselines/gold_force.py`).

## 6. Token-level measurements (`results/lm_tables/`)

Next-token KL, perplexity ratio and top-1 agreement against the exact model, positions 32,768 to 65,535 of 65,536-token
texts: the English book (Project Gutenberg #2701), the Chinese novel (#24264), the synthetic log, and the four Loghub
slices (section 3).

```
python -m baselines.run_lm --model q35 --split test --n 65536 \
    --books book2701,zh24264,synthlog,lh_linux,lh_ssh,lh_zk,lh_mac \
    --cfgs exact,noise006,q8g32,B64m32k16W256a1u,B64m10k16W256a1u,B64m4k8W256a1u,B64m2k4W256a1u,m4k4,q4g32,quest22,quest10,snap22,snap10 \
    --out out/lm_q35.pt
python -m baselines.run_lm --model q38g --split test --n 65536 --books synthlog,lh_ssh \
    --cfgs exact,noise006,q8g32,B64m10k16W256a1u,B64m4k8W256a1u,q4g32 --out out/lm_q38g.pt
```

(`exact` in `--cfgs` is a second exact run: the noise floor, shown as "exact model, run twice".) The paper's runs
were made in several such calls (one per text or group of settings) and are not shipped: they are torch pickles of
per-position values (about 70 MB for the two models). From them:

| file in `results/lm_tables/` | command |
|---|---|
| `qwen3.5-4b_64k_summary.md` | `python baselines/table_lm.py <out.md> <q35 run files>` |
| `qwen3.8-27b_64k_summary.md` | `python baselines/table_lm.py <out.md> <q38g run files>` |
| `qwen3.5-4b_four_buckets.md`, `qwen3.5-4b_four_buckets.json` | `python baselines/table_four_buckets.py <out.md> <out.json> <q35 run files>` |
| `qwen3.8-27b_four_buckets.md`, `qwen3.8-27b_four_buckets.json` | `python baselines/table_four_buckets.py <out.md> <out.json> <q38g run files>` |
| `qwen3.5-4b_collapse_kind.md` | `python baselines/table_collapse_kind.py --tokenizer Qwen/Qwen3.5-4B <out.md> <q35 run files>` (needs the source texts) |

`table_collapse_kind.py` uses, for each text, the exact run of the first file that has it. In the stored table the
Mac row comes from a different exact run of the same text than in `qwen3.5-4b_64k_summary.md` (4,063 against 4,087
tokens above NLL 9: the run-to-run noise of section 1). It prints example token pairs for the book, the novel and the
synthetic log only; Loghub text is not reproduced.

Two stored tables cannot be regenerated with this repository; they are kept because the paper reports them:

- `size_series.md`, `size_series.json`: tokens above NLL 9 of the uncompressed model on the same characters, for
  twelve model / weight-format combinations. The rows marked "llama.cpp" were measured in llama.cpp with a
  per-token NLL dump tool that is not part of this release; the other rows came from exact runs of this harness
  made by a script that is not included either. The labels were translated
  from the original output; the numbers are unchanged.
- `collapse_context.json`: Qwen3.5-4B, exact KV cache, Linux and OpenSSH. (a) The 512-position stretch inside
  32K-64K with the most tokens above NLL 9, scored again with only the last 1K, 4K, 16K and 32K tokens as context;
  (b) for OpenSSH, the whole 64K run with prefill chunks of 64, 256 and 1,024 tokens. Made with a script of the
  original experiment code that is not included (it calls `Runner.forward` as `run_lm.py` does, with
  `baselines/store.py` `QBLOCK` set to 128 for the unguarded chunk sizes).

## 7. Checks run when this release was assembled (2026-12-08, CPU only)

| check | result |
|---|---|
| `data/fetch_sources.py` into an empty folder | all five files downloaded, sizes and sha256 equal to `SOURCES.tsv` |
| `bench.generate --out` with the Qwen3.5-4B tokenizer | `documents.jsonl`, `questions.jsonl`, `MANIFEST.tsv` byte-identical to `data/test/` |
| `bench.generate --check` with the Qwen3.5-4B and the Qwen3.5-27B tokenizer | 38 of 38 documents identical, both |
| `data/fetch_loghub.sh`, then `data/slice_loghub.py` | md5 and sha256 of the four logs as listed; the four slices match the paper's sha256 |
| every stored answer (`results/eval`, `gold_force`, `snap_followup`: 11,782) re-scored with `bench/probes.py` `score` | 0 differ from the stored `ok` |
| every stored document entry in `results/eval` and `results/gold_force` against `data/test` (470 entries, 9,982 questions) | same `n_chars`, `rec_char` and question text |
| `bench/dump_docs_meta.py`, both commands of section 4 | byte-identical to `results/docs_meta.json`, `docs_meta_q38g.json` |
| `bench/score.py`, the five commands of sections 4 and 5 | byte-identical to the stored `results/score/*/` files |
| `table_lm.py`, `table_four_buckets.py`, `table_collapse_kind.py` on the paper's run files (not shipped) | identical to the stored tables (the collapse table with its Loghub examples removed) |
| `table_gold_force.py`, `table_snap_followup.py` | run; numbers as in the paper (e.g. gold-block switch: plain 7 errors, McNemar p = 0.18 against forcing all gold blocks open) |
| `python -m baselines.smoke_test --model Qwen3-0.6B --device cpu --dtype fp32 --empty-think` | passed: exact store vs native forward max logit difference 0.00006, top-1 agreement 1.0; block summaries with a window larger than the context equal the exact store (difference 0); all ten method families ran |

Not re-run: the GPU experiments themselves (sections 4 to 6 on a model), the `cuda` and `mps` device paths, the
GGUF loader (`baselines/gguf_load.py`).
