---
license: cc-by-sa-4.0
language:
- en
- zh
pretty_name: ExactRecall-KV
task_categories:
- question-answering
size_categories:
- n<1K
tags:
- long-context
- kv-cache
- kv-cache-compression
- exact-recall
- benchmark
configs:
- config_name: documents
  data_files: test/documents.jsonl
- config_name: questions
  data_files: test/questions.jsonl
---

# ExactRecall-KV (test set)

Long documents with planted records, and questions whose answers are exact strings from those records. The set was
built to measure what key-value (KV) cache compression does to exact recall in long-context language models, for the
paper *When Perplexity Misleads: Error Cancellation and Silent Corruption in KV Cache Compression*.

Code (generator, scorer, the compression methods that were evaluated): <https://github.com/m2g-ai/exact-recall-kv>

**If you use this dataset, you must give the credit described in [Required attribution](#required-attribution) and
we ask you to cite the paper ([How to cite](#how-to-cite)).**

## What is in it

38 documents and 812 questions (the test split, exactly as used in the paper).

| flavor | documents (target length in tokens x count) | questions | what the text between the records is |
|---|---|---|---|
| `en` | 4K x 8, 16K x 6, 32K x 4, 48K x 2, 64K x 4, 128K x 2 | 552 | paragraphs of WikiText-2 (Wikipedia text) |
| `zh` | 16K x 4, 64K x 2 | 130 | paragraphs of two Chinese novels (Project Gutenberg #24264 and #23962), two Chinese paragraphs then one WikiText-2 paragraph, repeated |
| `log` | 16K x 4, 64K x 2 | 130 | generated log lines, JSON tool output, code and shell listings (made by the generator; no external text) |

Lengths are targets counted with the Qwen3.5-4B tokenizer; the document text alone comes out 94 to 950 tokens below
the target (the builder keeps room for the prompt and counts each paragraph on its own). The planted records (codes, dates, names, companies, cities,
budgets) and all questions are generated from fixed seeds by `bench/probes.py`; nothing in them comes from a real
person, system or conversation. The filler text between the records is taken from the sources listed below, so a
document as a whole is **not** synthetic and **not** public domain: it is released under CC BY-SA 4.0 with the
attribution below.

Five question types, all asked about the same document:

| type | what it asks | example |
|---|---|---|
| S | one code | "What is the access code for the silent lagoon vault? Answer with the code only." |
| M | three codes in one answer | "What are the access codes for ..., ... and ...? Answer with the three codes only, in that order." |
| D | the right one among three similar records | "Several notices ... give different departure dates for Operation X. Which departure date has the status "final and confirmed"?" |
| I | two records joined | "Dr. X is the chief engineer of which company, and in which city is the headquarters of that company?" |
| F | a table over several records | "Summarize all the project briefs ... one line per initiative ..." |

Questions per type: S 244, M 122, D 204, I 204, F 38. The `zh` documents ask the same in Traditional Chinese; the
`log` documents ask about `[config]`, `[deploy]`, `[route]`/`[backend]` and `[job]` lines.

## Files

- `test/documents.jsonl`: one document per line. Fields: `id`, `split`, `flavor`, `target_tokens`, `seed`, `n_chars`,
  `sha256` (of the UTF-8 `text`), `text`, `rec_char` (character offset of every planted record, by tag).
- `test/questions.jsonl`: one question per line. Fields: `doc_id`, `qi` (index within the document), `type`, `q`,
  `ans` (gold values), `wrong` (the distractor values of a D or I question), `company` (I), `rows` (F: the gold
  table), `tags` (the records the question needs), `max_new` (answer length limit in tokens), `strict` (D questions of
  `zh` and `log`: date/build matched with digit boundaries). Fields that do not apply are `null`.
- `test/MANIFEST.tsv`: `id`, `flavor`, `target_tokens`, `seed`, `n_chars`, `n_questions`, `sha256` per document.
- `SOURCES.tsv`: the source files with size, sha256 and URL.

The prompt used in the paper is: a user turn `Read the following document carefully. You will be asked a question
about it afterwards.` + `<document>` + text + `</document>` + the question, then the assistant turn (see
`bench/probes.py` for the exact strings, including the Chinese and log variants). Scoring is exact match on the gold
values (`bench/probes.py` `score`; names and cities are compared without accents).

## Sources and licences of the text inside the documents

- **WikiText-2** (Merity, Xiong, Bradbury, Socher, 2016), raw version, train split; the text is from Wikipedia.
  What the source states about its licence: the Hugging Face dataset card `Salesforce/wikitext` lists CC BY-SA 3.0
  and GFDL in its metadata and links CC BY-SA 4.0 in its licensing section (as read on 2026-12-08). Used in every
  `en` document and, mixed in, in every `zh` document.
- **Project Gutenberg eBook #24264**, 紅樓夢 (Cao Xueqin), and **eBook #23962**, 西遊記 (Wu Cheng'en). The Project
  Gutenberg header and licence text at the start and end of each file are removed by the builder, and the first tenth
  of each book (front matter, contents) is skipped. Used in the `zh` documents.
- The `log` filler is produced by the generator (`bench/probes.py`, `synth_log_pars`) and contains no external text.

Exact files, sizes and sha256: `SOURCES.tsv`. This section describes the sources; it is not legal advice.

**Used by the code, not contained in this dataset.** The paper's token-level measurements (next-token KL and
perplexity, not part of this dataset) also read:

- **Project Gutenberg eBook #2701**, *Moby Dick; Or, The Whale* (Herman Melville): the "English book" text.
- **Loghub** (Zenodo record 8196385, CC BY 4.0): four real logs (Linux, OpenSSH, ZooKeeper, Mac). They are never
  redistributed by this project: the code repository only has a download script, the slicing code and the citation
  (Zhu, He, He, Liu, Lyu. *Loghub: A Large Collection of System Log Datasets for AI-driven Log Analytics.* ISSRE 2023).

## Licence

This dataset (the generated documents and the question sets, with `MANIFEST.tsv`, `SOURCES.tsv` and this card) is
released under the
[Creative Commons Attribution-ShareAlike 4.0 International licence](https://creativecommons.org/licenses/by-sa/4.0/)
(CC BY-SA 4.0).

## Required attribution

If you use, share or adapt this dataset or anything made from it (subsets, translations, re-formatted copies, models
or results that include its text), give this credit:

> ExactRecall-KV, by Chin-Chen Chueh, Yu-Tien Huang and Tsung-Ju Fei, from the paper "When Perplexity Misleads: Error
> Cancellation and Silent Corruption in KV Cache Compression" (2026), DOI: 10.5281/zenodo.24965163.
> <https://huggingface.co/datasets/m2g-ai/exact-recall-kv>. Licensed under CC BY-SA 4.0.
> Contains text from Wikipedia (via WikiText-2) and from Project Gutenberg eBooks #24264 and #23962.

The credit has to keep every upstream source the dataset contains:

| upstream source | where it is in the dataset | credit to keep |
|---|---|---|
| Wikipedia, via WikiText-2 (Merity, Xiong, Bradbury, Socher, 2016) | filler of all `en` documents; every third filler paragraph of the `zh` documents | "Contains text from Wikipedia (via WikiText-2)"; the WikiText-2 dataset card lists CC BY-SA 3.0 and GFDL and links CC BY-SA 4.0 |
| Project Gutenberg eBook #24264, 紅樓夢 (Cao Xueqin) | filler of the `zh` documents | "Project Gutenberg eBook #24264" |
| Project Gutenberg eBook #23962, 西遊記 (Wu Cheng'en) | filler of the `zh` documents | "Project Gutenberg eBook #23962" |
| records, questions, `log` filler (generated by `bench/probes.py`) | everywhere | covered by the ExactRecall-KV credit above |

If you also use the token-level measurements of the code repository, credit their inputs too: Project Gutenberg
eBook #2701 (*Moby Dick*) and Loghub (cite the ISSRE 2023 paper and follow the record's CC BY 4.0 terms).

Datasets derived from this one (subsets, translations, re-formatted or extended versions) must be released under the
same licence (CC BY-SA 4.0 or a later version, as the licence allows), must say that they were changed, and must
keep the credits to Wikipedia / WikiText-2 and to Project Gutenberg given above.

## How to cite

The same entry as in the code repository's `CITATION.cff`:

```bibtex
@misc{chueh2026perplexity,
  title  = {When Perplexity Misleads: Error Cancellation and Silent Corruption in KV Cache Compression},
  author = {Chueh, Chin-Chen and Huang, Yu-Tien and Fei, Tsung-Ju},
  year   = {2026},
  doi    = {10.5281/zenodo.24965163},
  url    = {https://doi.org/10.5281/zenodo.24965163}
}
```

Please also cite the sources:

```bibtex
@misc{merity2016pointer,
  title  = {Pointer Sentinel Mixture Models},
  author = {Merity, Stephen and Xiong, Caiming and Bradbury, James and Socher, Richard},
  year   = {2016},
  eprint = {1609.07843},
  archivePrefix = {arXiv}
}
```

and Project Gutenberg for the two books (eBooks #24264 and #23962, <https://www.gutenberg.org>). If you use the
Loghub measurements: Zhu, He, He, Liu, Lyu, *Loghub: A Large Collection of System Log Datasets for AI-driven Log
Analytics*, ISSRE 2023.

## Rebuilding and checking

The documents are a deterministic function of the source files, the tokenizer that counts tokens (Qwen3.5-4B) and the
seeds in `bench/data.py`. With the code repository:

```
python3 -I data/fetch_sources.py                     # WikiText-2 and the Gutenberg books, sha256 checked
python -m bench.generate --tokenizer Qwen/Qwen3.5-4B --check data/test/MANIFEST.tsv
```

must report all 38 documents identical (checked on 2026-12-08: `--out` also rebuilt `documents.jsonl`,
`questions.jsonl` and `MANIFEST.tsv` byte for byte). A different tokenizer gives different documents (the tokenizer
decides how much filler fits); the Qwen3.5-27B tokenizer gives the same ones.

## Limits

- One language model family's tokenizer fixes the lengths; "64K" means 64,000 Qwen3.5 tokens, fewer or more for others.
- The records are template sentences with random values; the five question types are the only ones. The set tests
  exact recall of planted values, not reading comprehension in general.
- The filler was not written for this purpose: WikiText-2 paragraphs are tokenised Wikipedia text (spaces around
  punctuation, `@-@` markers); the Chinese paragraphs are classical-novel prose cut into pieces of at most 500 characters.
- Only the test split is shipped. The development split used while building the methods can be generated with the
  code but uses other source files (WikiText-2 valid split, Project Gutenberg #23950) and is not part of this dataset.
