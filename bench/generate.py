# SPDX-License-Identifier: Apache-2.0
"""Build the ExactRecall-KV documents and questions (tokenizer only: no model, no GPU).

  python -m bench.generate --tokenizer Qwen/Qwen3.5-4B --out data/test            write documents.jsonl, questions.jsonl, MANIFEST.tsv
  python -m bench.generate --tokenizer Qwen/Qwen3.5-4B --check data/test/MANIFEST.tsv   rebuild and compare with a manifest

The documents are a deterministic function of (source texts, tokenizer, seeds in bench/data.py). The tokenizer only
counts tokens while the filler is laid out, so a different tokenizer gives different (equally valid) documents; to
get the documents of the paper use the Qwen3.5-4B tokenizer and source files with the sha256 listed in
data/SOURCES.tsv (data/fetch_sources.py checks them).

Output format
  documents.jsonl  one document per line: id, split, flavor (en | zh | log), target_tokens, seed, n_chars, sha256
                   (of the UTF-8 text), text, rec_char (character offset of every planted record, by tag)
  questions.jsonl  one question per line: doc_id, qi (index within the document), type (S | M | D | I | F), q, ans,
                   wrong, company, rows, tags, max_new, strict (fields that do not apply are null)
  MANIFEST.tsv     id, flavor, target_tokens, seed, n_chars, n_questions, sha256
"""
import argparse, hashlib, json, os, sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bench import data as D  # noqa: E402

PAPER_LENGTHS = [4000, 16000, 32000, 48000, 64000, 128000]  # the 250K document of the spec was never evaluated
QKEYS = ("type", "q", "ans", "wrong", "company", "rows", "tags", "max_new", "strict")


def sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def build(tokenizer, split="test", lengths=None, flavors=("en", "zh", "log")):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(tokenizer)
    return D.probe_docs(tok, split, lengths=lengths or PAPER_LENGTHS, flavors=tuple(flavors))


def manifest_rows(docs):
    return [(d["id"], d["flavor"], d["target"], d["seed"], d["n_chars"], len(d["items"]), sha(d["text"])) for d in docs]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tokenizer", default="Qwen/Qwen3.5-4B", help="Hugging Face id or local folder of the tokenizer that counts tokens")
    ap.add_argument("--split", default="test", choices=["test", "dev"])
    ap.add_argument("--lengths", default="", help="comma separated target lengths in tokens (default: those evaluated in the paper)")
    ap.add_argument("--flavors", default="en,zh,log")
    ap.add_argument("--out", default="", help="directory to write documents.jsonl, questions.jsonl and MANIFEST.tsv")
    ap.add_argument("--check", default="", help="MANIFEST.tsv to compare the rebuilt documents with (nothing is written)")
    a = ap.parse_args()
    lengths = [int(x) for x in a.lengths.split(",")] if a.lengths else None
    docs = build(a.tokenizer, a.split, lengths, a.flavors.split(","))
    rows = manifest_rows(docs)
    if a.check:
        want = {}
        for line in open(a.check, encoding="utf-8").read().splitlines()[1:]:
            f = line.split("\t")
            want[f[0]] = (int(f[4]), f[6])
        bad = 0
        for r in rows:
            if r[0] not in want:
                print(f"{r[0]}: not in the manifest"); continue
            ok = want[r[0]] == (r[4], r[6])
            bad += not ok
            print(f"{r[0]}: {'identical' if ok else 'DIFFERENT'} ({r[4]} characters, sha256 {r[6][:16]})")
        missing = sorted(set(want) - {r[0] for r in rows})
        print(f"{len(rows) - bad} of {len(rows)} rebuilt documents identical to the manifest; {len(missing)} manifest entries not rebuilt")
        sys.exit(1 if bad else 0)
    if not a.out:
        for r in rows:
            print("\t".join(map(str, r)))
        return
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "documents.jsonl"), "w", encoding="utf-8") as fd, \
         open(os.path.join(a.out, "questions.jsonl"), "w", encoding="utf-8") as fq, \
         open(os.path.join(a.out, "MANIFEST.tsv"), "w", encoding="utf-8") as fm:
        fm.write("id\tflavor\ttarget_tokens\tseed\tn_chars\tn_questions\tsha256\n")
        for d, r in zip(docs, rows):
            fd.write(json.dumps(dict(id=d["id"], split=a.split, flavor=d["flavor"], target_tokens=d["target"], seed=d["seed"],
                                     n_chars=d["n_chars"], sha256=r[6], text=d["text"], rec_char=d["rec_char"]), ensure_ascii=False) + "\n")
            for qi, it in enumerate(d["items"]):
                fq.write(json.dumps(dict(doc_id=d["id"], qi=qi, **{k: it.get(k) for k in QKEYS}), ensure_ascii=False) + "\n")
            fm.write("\t".join(map(str, r)) + "\n")
    print(f"wrote {len(docs)} documents, {sum(len(d['items']) for d in docs)} questions to {a.out}")


if __name__ == "__main__":
    main()
