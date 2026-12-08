# SPDX-License-Identifier: Apache-2.0
"""Document sets of the benchmark: which source texts, lengths, seeds and question counts make up each split.

The source texts are NOT part of this repository. Fetch them with data/fetch_sources.py (WikiText-2, Project Gutenberg)
and data/fetch_loghub.sh (Loghub), or point ERKV_SOURCES at a directory laid out as

    wikitext-2-raw/wiki.train.raw, wiki.valid.raw
    gutenberg/pg<ID>.txt
    loghub/<Name>/<Name>.log

The documents depend on the tokenizer used to count tokens while filling (the paper used the Qwen3.5-4B tokenizer for
every QA document except the Qwen3.8-27B runs, whose tokenizer gives the same documents; see data/README.md)."""
import os, re, torch
from bench import probes as PB

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SOURCES = os.environ.get("ERKV_SOURCES", os.path.join(ROOT, "data", "sources"))
GUT = os.path.join(SOURCES, "gutenberg", "pg%d.txt")
WIKI = os.path.join(SOURCES, "wikitext-2-raw", "wiki.%s.raw")
DEV_BOOKS = [98, 73456]
TEST_BOOKS = [2701, 345, 70123, 69000, 68500, 67890]


def book_text(i):
    t = open(GUT % i, encoding="utf-8").read()
    a = t.find("*** START OF")
    a = t.find("\n", a) + 1 if a >= 0 else 0
    b = t.find("*** END OF")
    t = t[a : b if b > 0 else len(t)]
    t = t.replace("\r\n", "\n")
    return t[len(t) // 10 :]  # skip front matter / contents


def book_ids(tok, i, n):
    return tok(book_text(i)[: n * 8], return_tensors="pt").input_ids[0][:n]


def wiki_ids(tok, split, n, offset_chars=0):
    t = open(WIKI % split, encoding="utf-8").read()[offset_chars : offset_chars + n * 8]
    return tok(t, return_tensors="pt").input_ids[0][:n]


def lm_docs(tok, split, n, only=None):
    """Raw-text documents for next-token KL/PPL (no chat template): English books, zh novel text, synthetic logs/code.
    only: names to build (e.g. ["book2701", "zh24264", "synthlog"]); None builds every document of the split, which
    needs every book of DEV_BOOKS / TEST_BOOKS on disk (the paper reports book2701, zh24264 and synthlog only)."""
    out = {}
    want = lambda name: only is None or name in only
    for b in (DEV_BOOKS if split == "dev" else TEST_BOOKS):
        if want(f"book{b}"):
            out[f"book{b}"] = book_ids(tok, b, n)
    zb = 23950 if split == "dev" else 24264
    if want(f"zh{zb}"):
        t = book_text(zb)
        t = "\n".join("".join(x.strip() for x in par.split("\n")) for par in t.split("\n\n"))
        out[f"zh{zb}"] = tok(t[: n * 3], return_tensors="pt").input_ids[0][:n]
    if want("synthlog"):
        lg = "\n\n".join(PB.synth_log_pars(101 if split == "dev" else 202, max(50, n // 150)))
        out["synthlog"] = tok(lg, return_tensors="pt").input_ids[0][:n]
    return out


# probe sets: (target_tokens, n_docs, counts, flavor)
C4 = dict(S=4, M=2, D=3, I=3, F=4); C16 = dict(S=6, M=3, D=4, I=4, F=6); C32 = dict(S=8, M=4, D=7, I=7, F=6); C64 = dict(S=8, M=4, D=8, I=8, F=6)
PROBE_SPEC = {
    "test": [(4000, 8, C4, "en"), (16000, 6, C16, "en"), (32000, 4, C32, "en"), (64000, 4, C64, "en"),
             (16000, 4, C16, "zh"), (64000, 2, C64, "zh"), (16000, 4, C16, "log"), (64000, 2, C64, "log"),
             (48000, 2, C64, "en"), (128000, 2, C64, "en"), (250000, 1, C64, "en")],
    "dev": [(4000, 3, C4, "en"), (16000, 3, C16, "en"), (32000, 2, C32, "en"), (16000, 2, C16, "zh"), (16000, 2, C16, "log")],
}
_fill = {}


def filler(split, flavor):
    key = (split, flavor)
    if key in _fill:
        return _fill[key]
    en = PB.load_filler(WIKI % ("valid" if split == "dev" else "train"))
    if flavor == "en":
        out = en
    elif flavor == "zh":
        books = [23950] if split == "dev" else [24264, 23962]
        zh = []
        for b in books:
            t = book_text(b)
            for par in t.split("\n\n"):
                par = "".join(x.strip() for x in par.split("\n"))
                for c in range(0, len(par), 500):
                    if len(par[c : c + 500]) >= 150:
                        zh.append(par[c : c + 500])
        out = []  # zh-TW / English mixed: two zh paragraphs, then one English paragraph
        for i in range(min(len(zh) // 2, len(en))):
            out += [zh[2 * i], zh[2 * i + 1], en[i]]
    else:
        out = PB.synth_log_pars(7 if split == "dev" else 11, 6000)
    _fill[key] = out
    return out


def probe_docs(tok, split, lengths=None, flavors=("en",)):
    """dev: filler from wiki.valid / book 23950, seeds 1000+; test: filler from wiki.train / books 24264,23962, seeds 5000+."""
    base = 1000 if split == "dev" else 5000
    out = []
    for li, (n, nd, counts, fl) in enumerate(PROBE_SPEC[split]):
        if (lengths and n not in lengths) or fl not in flavors:
            continue
        for d in range(nd):
            seed = base + 100 * [4000, 16000, 32000, 64000, 48000, 128000, 250000].index(n) + d + {"en": 0, "zh": 37, "log": 71}[fl] * 1000
            doc = PB.build_doc_flavor(seed, n, counts, filler(split, fl), tok, fl)
            doc["target"] = n; doc["flavor"] = fl
            doc["id"] = f"{split}-{fl}-{n}-{d}"
            out.append(doc)
    return out


def load_docs(data_dir, lengths=None, flavors=("en",)):
    """The pre-generated documents (data/test/documents.jsonl + questions.jsonl) in the same form probe_docs returns,
    in the same order. No tokenizer and no source texts needed."""
    import json
    qs = {}
    for line in open(os.path.join(data_dir, "questions.jsonl"), encoding="utf-8"):
        q = json.loads(line)
        qs.setdefault(q.pop("doc_id"), []).append(q)
    out = []
    for line in open(os.path.join(data_dir, "documents.jsonl"), encoding="utf-8"):
        d = json.loads(line)
        if (lengths and d["target_tokens"] not in lengths) or d["flavor"] not in flavors:
            continue
        items = [{k: v for k, v in q.items() if k != "qi" and v is not None} for q in sorted(qs[d["id"]], key=lambda q: q["qi"])]
        doc = dict(seed=d["seed"], text=d["text"], items=items, rec_char=d["rec_char"], n_chars=d["n_chars"])
        if d["flavor"] != "en":
            doc["flavor"] = d["flavor"]
        doc["target"] = d["target_tokens"]; doc["flavor"] = d["flavor"]; doc["id"] = d["id"]
        out.append(doc)
    return out


def get_docs(tok, split, lengths=None, flavors=("en",), data_dir=""):
    """documents from data_dir if given (pre-generated set), else built now from the source texts with tokenizer tok"""
    if data_dir:
        return load_docs(data_dir, lengths, flavors)
    return probe_docs(tok, split, lengths=lengths, flavors=flavors)


PROMPT_STYLE = "qwen"  # "llama": Llama-3 chat headers instead of <|im_start|> (set by the scripts for --model llama31)


def _style(t):
    if PROMPT_STYLE == "llama":
        # the model's own chat template (tokenizer.apply_chat_template, add_generation_prompt) including its default system block
        t = t.replace("<|im_start|>user\n", "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\nCutting Knowledge Date: December 2023\n"
                      "Today Date: 26 Jul 2024\n\n<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n")
        t = t.replace("<|im_end|>\n<|im_start|>assistant\n", "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n")
    return t


def doc_prefix_ids(tok, doc):
    return tok(_style(PB.prefix_for(doc.get("flavor", "en"))) + doc["text"] + PB.MID, return_tensors="pt", add_special_tokens=False).input_ids[0]


def question_ids(tok, item, think=True):
    suf = PB.SUFFIX if think else PB.SUFFIX.replace("<think>\n\n</think>\n\n", "")
    return tok(item["q"] + _style(suf), return_tensors="pt", add_special_tokens=False).input_ids[0]


def record_token_pos(tok, doc):
    """token index (within the prefilled prefix) of the start of each planted record."""
    pre = _style(PB.prefix_for(doc.get("flavor", "en")))  # (styled: the Llama header is part of the prefix)
    enc = tok(pre + doc["text"] + PB.MID, return_offsets_mapping=True, add_special_tokens=False)
    starts = [o[0] for o in enc["offset_mapping"]]
    import bisect
    return {k: bisect.bisect_left(starts, len(pre) + c) for k, c in doc["rec_char"].items()}


# Real public logs (Loghub, Zenodo record 8196385; fetched by data/fetch_loghub.sh, never redistributed here)
LOGHUB_DIR = os.path.join(SOURCES, "loghub")
LOGHUB = {"lh_linux": "Linux/Linux.log", "lh_ssh": "SSH/SSH.log", "lh_zk": "Zookeeper/Zookeeper.log", "lh_mac": "Mac/Mac.log"}


def loghub_text(name, n_chars):
    """one contiguous stretch of the log, starting at the first line after 10% of the file (skips start-up noise)"""
    t = open(f"{LOGHUB_DIR}/{LOGHUB[name]}", encoding="utf-8", errors="replace").read()
    s = t.find("\n", len(t) // 10) + 1
    return t[s : s + n_chars]


def loghub_ids(tok, name, n):
    ids = tok(loghub_text(name, n * 8), return_tensors="pt").input_ids[0][:n]
    assert ids.shape[0] == n, (name, ids.shape)
    return ids
