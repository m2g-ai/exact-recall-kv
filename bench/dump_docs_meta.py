# SPDX-License-Identifier: Apache-2.0
"""Build the metadata the classifier (bench/score.py) needs from the shipped question set: per document the questions
with their gold answers and the pools of same-kind values planted in that document. No tokenizer, no model.

  python bench/dump_docs_meta.py                                   -> results/docs_meta.json (all 38 documents, all questions)
  python bench/dump_docs_meta.py --lengths 64000 --flavors en,log --types en:SMD,log:SD --out results/docs_meta_q38g.json

bench/score.py pairs the questions of a result file with this list by position, so a run that asked only some
question types (run_probes --types) needs a metadata file restricted the same way (--types, optionally per flavor)."""
import argparse, json, os

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data/test"); ap.add_argument("--out", default="results/docs_meta.json")
ap.add_argument("--lengths", default=""); ap.add_argument("--flavors", default="en,zh,log")
ap.add_argument("--types", default="SMDIF", help="question types to keep, e.g. SD, or per flavor: en:SMD,log:SD")
a = ap.parse_args()
lengths = [int(x) for x in a.lengths.split(",")] if a.lengths else None
flavors = a.flavors.split(",")
types = dict(x.split(":") for x in a.types.split(",")) if ":" in a.types else {f: a.types for f in flavors}
docs = [json.loads(l) for l in open(os.path.join(a.data, "documents.jsonl"), encoding="utf-8")]
qs = {}
for l in open(os.path.join(a.data, "questions.jsonl"), encoding="utf-8"):
    q = json.loads(l)
    qs.setdefault(q["doc_id"], []).append(q)
meta = {}
for doc in docs:
    if (lengths and doc["target_tokens"] not in lengths) or doc["flavor"] not in flavors:
        continue
    items = sorted(qs[doc["id"]], key=lambda q: q["qi"])  # the pools always come from every question of the document
    codes = sorted({x for it in items if it["type"] in "SM" for x in it["ans"]})
    dvals = sorted({v for it in items if it["type"] == "D" for v in it["ans"] + it["wrong"]})
    cities = sorted({c for it in items if it["type"] == "I" for c in it["ans"] + it["wrong"]} |
                    {r["city"] for it in items if it["type"] == "F" for r in it["rows"]})
    comps = sorted({it["company"] for it in items if it["type"] == "I"})
    keep = types.get(doc["flavor"], "SMDIF")
    meta[doc["id"]] = dict(flavor=doc["flavor"], target=doc["target_tokens"], n_chars=doc["n_chars"], rec_char=doc["rec_char"],
                           pools=dict(codes=codes, dvals=dvals, cities=cities, companies=comps),
                           items=[{k: it.get(k) for k in ("type", "q", "ans", "wrong", "company", "rows", "tags")} for it in items if it["type"] in keep])
os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
json.dump(meta, open(a.out, "w", encoding="utf-8"), ensure_ascii=False)
print("saved", a.out, len(meta), "documents")
