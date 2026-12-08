# ExactRecall-KV

A benchmark for **exact recall from long documents under KV-cache compression**, and the code and results of the paper

> **When Perplexity Misleads: Error Cancellation and Silent Corruption in KV Cache Compression**
> Chin-Chen Chueh, Yu-Tien Huang, Tsung-Ju Fei (2026). DOI: [10.5281/zenodo.24965163](https://doi.org/10.5281/zenodo.24965163)

- Code (this repository): <https://github.com/m2g-ai/exact-recall-kv>
- Dataset: <https://huggingface.co/datasets/m2g-ai/exact-recall-kv> (the same files as `data/`)

## How to cite

**If you use the benchmark, the dataset, the scorer, the code or the results, please cite the paper.** The citation
metadata is in [`CITATION.cff`](CITATION.cff) (GitHub shows it as "Cite this repository"); the same entry as BibTeX:

```bibtex
@misc{chueh2026perplexity,
  title  = {When Perplexity Misleads: Error Cancellation and Silent Corruption in KV Cache Compression},
  author = {Chueh, Chin-Chen and Huang, Yu-Tien and Fei, Tsung-Ju},
  year   = {2026},
  doi    = {10.5281/zenodo.24965163},
  url    = {https://doi.org/10.5281/zenodo.24965163}
}
```

The dataset is CC BY-SA 4.0: anyone who shares it or something made from it **must** give the credit written in
[data/README.md, "Required attribution"](data/README.md#required-attribution) (ExactRecall-KV and its authors, the
paper, the licence, and the upstream sources Wikipedia/WikiText-2 and Project Gutenberg). Anyone who redistributes the
code must keep [`NOTICE`](NOTICE) (Apache-2.0, section 4).

## What it measures

Long-context models keep a key-value (KV) cache of everything they have read. Compression methods shrink that cache:
quantise it, read only some pages of it, evict part of it, or summarise blocks of it. They are usually judged by
perplexity on long text, or by overall accuracy on a QA set. ExactRecall-KV asks a narrower question: **after
compression, can the model still copy an exact value (a 6-digit code, a build number, a name, a city, a table row)
out of a 4K to 128K-token document, and when it cannot, what does the wrong answer look like?**

Each document carries planted records between paragraphs of filler text; five question types ask about them:

| type | asks for | example of a planted record |
|---|---|---|
| S | one code | "The access code for the silent lagoon vault is 498113." |
| M | three codes in one answer | (three such records) |
| D | the right one of three similar records | three notices for one operation; only one has status "final and confirmed" |
| I | two records joined | a person's company, then that company's headquarters city |
| F | a table over several records | one line per project brief: director, city, budget |

38 documents, 812 questions, in three flavors: `en` (WikiText-2 filler, 4K to 128K tokens), `zh` (Traditional
Chinese records, Chinese-novel filler mixed with WikiText-2, 16K and 64K) and `log` (agent-session style: log lines,
JSON tool output, code; 16K and 64K). Details: [data/README.md](data/README.md).

### Why perplexity can mislead

The stored results show two ways in which a perplexity number hides what compression does (Qwen3.5-4B; files in
`results/`):

1. **Perplexity can go down while the model drifts far from itself.** On repetitive logs the uncompressed model
   fails on many tokens it should only copy: in the second half of the 64K OpenSSH log it gives 4,086 real next tokens
   an NLL above 9, and 4,078 of them continue a token pair it had already seen 5 or more times. Compression changes
   those tokens most. With 4-bit KV quantisation, the 78% of positions the exact model predicts well get worse (mean
   NLL +0.155) while those collapse tokens get better (-2.363); the perplexity ratio (compressed / exact) comes out at
   0.832, lower than exact, although the next-token KL is 1.298 nats (0.105 when the exact model is simply run
   twice). SnapKV-style eviction keeping 10% gives 0.129, the perplexity falls to about an eighth, almost entirely
   because badly predicted tokens get better, while it picks a different top token than the uncompressed model at
   22.1% of the positions (KL 3.714). (`results/lm_tables/qwen3.5-4b_64k_summary.md`, `qwen3.5-4b_four_buckets.md`,
   `qwen3.5-4b_collapse_kind.md`)
2. **New QA errors are mostly well-formed wrong values.** With the block-summary prototype keeping about 10% of the
   cache, 57 of the 607 questions the exact model answered correctly become wrong; 50 of those 57 answers are a valid
   value that is simply wrong: another record's value from the same document (39) or a code one or two characters
   away from the right one (11), for example `560216` instead of `560210`. A format check cannot catch them. The
   uncompressed model's own 103 errors contain no such near-miss. (`results/score/q35/step0_classifier.md`)

The scorer classifies every answer that compression turned from right to wrong:

| category | meaning |
|---|---|
| DS | distractor substitution: a well-formed value that belongs to another record of the same document |
| NM | near miss: a well-formed value not in the document, within edit distance 2 of the gold value |
| FV | other fabricated value: well-formed, not in the document, not near the gold value |
| OM | omission: part of a multi-value answer missing, nothing wrong in its place |
| MU | several candidates listed (the gold value together with a distractor) |
| OV | overt failure: empty, refusal, broken format, placeholder text, unrelated text |

Silent corruption (strict) = DS + NM; broad = DS + NM + FV. For each setting the scorer also gives the paired
McNemar test of "newly wrong" against "wrong to right" and a document-clustered bootstrap interval of the accuracy
change (`bench/score.py`).

## What is in this repository

```
bench/        the benchmark: document and question generator (probes.py, data.py, generate.py), scorer and error
              classifier (score.py, standard library only), metadata dump for the scorer (dump_docs_meta.py)
baselines/    the harness used for the paper's experiments: a Hugging Face model with a swappable KV store for its
              full-attention layers (core.py, store.py, configs.py, device.py, gguf_load.py), the experiment
              scripts (run_probes.py, run_lm.py, gold_force.py, snap_followup.py), the table scripts (table_*.py)
              and a CPU smoke test (smoke_test.py)
data/         the dataset (test/documents.jsonl, test/questions.jsonl, test/MANIFEST.tsv), its card (README.md),
              SOURCES.tsv, and the scripts that fetch the source texts (fetch_sources.py, fetch_loghub.sh,
              slice_loghub.py); fetched files go to data/sources/ and are never committed
results/      the stored results of the paper's runs: answers per question (eval/, gold_force/, snap_followup/),
              error classification (score/), token-level tables (lm_tables/), scorer metadata (docs_meta*.json)
third_party/  licence text of third-party code used in baselines/gguf_load.py
REPRODUCE.md  how every file in data/test/ and results/ was made, and the commands to make it again
```

Methods in the harness: exact attention; KV quantisation to 8 and 4 bits (group 32); Quest-style page selection
(after Tang et al., ICML 2024) and SnapKV-style eviction (after Li et al., NeurIPS 2024), both re-implemented here,
not the authors' code; a random-noise control; and a block-summary prototype of our own (per-block summary vectors
plus exact read-back of the blocks a query routes to). The block-summary prototype was written for this study and is
not an implementation of any published system; its read is a masked dense simulation, so the harness says nothing
about speed or memory actually saved (see `baselines/store.py`).

## Quick start

Python 3.10 or newer. The generator and the scorer need only the standard library plus `transformers` (for the
tokenizer of the generator); the harness needs `torch`, `transformers` and `numpy`, and `gguf` for GGUF weights.
Versions used for the paper: see [REPRODUCE.md](REPRODUCE.md).

**Test your own model or inference engine** (no harness needed): build the prompt from the shipped files and score
the answer with `bench.probes.score`.

```python
import json
from bench import probes as PB

docs = {d["id"]: d for d in map(json.loads, open("data/test/documents.jsonl", encoding="utf-8"))}
right = total = 0
for line in open("data/test/questions.jsonl", encoding="utf-8"):
    q = {k: v for k, v in json.loads(line).items() if v is not None}
    doc = docs[q["doc_id"]]
    head = PB.prefix_for(doc["flavor"]).replace("<|im_start|>user\n", "")  # the instruction line(s) + "<document>\n"
    user_message = head + doc["text"] + PB.MID + q["q"]
    answer = my_model(user_message, max_new_tokens=q["max_new"])  # yours: chat template, greedy decoding
    ok, _ = PB.score(q, answer)
    right += ok; total += 1
print(f"{right} of {total} right")
```

Compare a compressed run with an uncompressed run of the same model question by question; the scorer's error
categories need the answers in the result-file format of `baselines/run_probes.py` (see REPRODUCE.md).

**Re-score the stored results** (CPU, seconds; reproduces `results/score/q35/` exactly):

```
python bench/score.py --eval results/eval --prefix probe_q35_test_ --meta results/docs_meta.json --out score_out
```

**Run the harness** with the model folders under `models/` (or `ERKV_MODEL_DIR`), named as in
`baselines/configs.py` (`q35` = `models/Qwen3.5-4B`, a local copy of the public Hugging Face checkpoint). The paper
ran bf16 on a 24 GB GPU; `--device` takes `cuda`, `xpu`, `mps` or `cpu`:

```
python -m baselines.run_probes --model q35 --split test --data data/test \
    --lengths 16000 --flavors en,log --cfgs exact,q4g32,snap10,B64m4k8W256a1u --out-dir out/eval
python bench/score.py --eval out/eval --prefix probe_q35_test_ --meta results/docs_meta.json --out score_out
```

`--model` also takes the path of any local model folder; for a Qwen3.5 model given by path add `--empty-think`, so
the prompt ends with the empty thinking block the paper used.

**Smoke test** of all method families on a CPU with a small model (a few minutes with Qwen3-0.6B; it checks that the
code paths run and agree where they must, not the paper's numbers):

```
python -m baselines.smoke_test --model /path/to/Qwen3-0.6B --device cpu --dtype fp32 --empty-think
```

**Rebuild the dataset** from its public sources and check it against the manifest (CPU, under a minute after the
download):

```
python3 -I data/fetch_sources.py
python -m bench.generate --tokenizer /path/to/Qwen3.5-4B --check data/test/MANIFEST.tsv
```

## Results included

`results/` holds the answers and tables behind the paper: Qwen3.5-4B (exact on all 38 documents, 17 compressed
settings on subsets of them), Qwen3-VL-4B and Llama-3.1-8B at 16K, Qwen3.8-27B (4-bit weights) at 64K, the
gold-block switch, the SnapKV two-turn follow-up, and the token-level KL / perplexity tables. [REPRODUCE.md](REPRODUCE.md) lists every file, the
command that made it and the checks run on it.

## Licences

| what | licence |
|---|---|
| source code (`bench/`, `baselines/`, `data/*.py`, `data/*.sh`) and documentation (this file, `REPRODUCE.md`, `NOTICE`, `CITATION.cff`) | Apache License 2.0 ([LICENSE](LICENSE)); keep [NOTICE](NOTICE) when redistributing. Every source file carries an `SPDX-License-Identifier` line. |
| dataset (`data/test/`, `data/SOURCES.tsv`, `data/README.md`) and result files (`results/`) | CC BY-SA 4.0, with the [required attribution](data/README.md#required-attribution). They contain text from Wikipedia (via WikiText-2) and from Project Gutenberg eBooks #24264 and #23962. |
| third-party code in `baselines/gguf_load.py` (block unpacking adapted from gguf-py) | MIT, Copyright (c) 2023 Georgi Gerganov ([third_party/gguf-py-LICENSE](third_party/gguf-py-LICENSE)) |

Not included and never redistributed: the source texts (fetched by `data/fetch_sources.py`), the Loghub logs (Zenodo
record 8196385, CC BY 4.0; fetched by `data/fetch_loghub.sh`, cite Zhu et al., ISSRE 2023 if you use them), and any
model weights.

The documents are not synthetic and not public domain: the planted records and questions are generated, the text
between them is not (see [data/README.md](data/README.md)).

## Status

Version 1.0.0 (December 2026), released with the paper (DOI [10.5281/zenodo.24965163](https://doi.org/10.5281/zenodo.24965163)).
