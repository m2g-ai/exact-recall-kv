# SPDX-License-Identifier: Apache-2.0
"""Gold-block switch: at keep ~10% (B64m4k8W256a1u, Qwen3.5-4B), are the errors explained by the gold record's block
not being opened, or does the approximated rest of the context matter even when the gold block is read exactly?

Four documents (test-en-16000-0/1, test-en-64000-0/1), all their questions. Each document is read once with exact
attention (variant "exact") and once with B64m4k8W256a1u; every converted variant restores that same read document
and differs only from the question onward (question prefill and the answer):
  plain       routing as usual
  gold_all    the leaf blocks holding the gold record(s) are opened for every head and query, in every compressed layer
  gold_early  ... only in compressed attention layers 0-3 (of 8)
  gold_late   ... only in layers 4-7
  rand_all    control for gold_all: the same number of randomly chosen non-gold blocks (random.Random(SEED) for every question)
  oracle      oracle_route (blocks with the highest true attention mass, same k) for the question and answer
Gold records: S one record; M, I, F all records of the question; D the "final and confirmed" notice (tags[1]).
All converted variants use the dense read path (force_open and oracle_route do not exist in the sparse decode path
that run_probes uses for plain keep ~10%); table_gold_force.py compares plain here with the stored run_probes run.
The layer split (8 compressed layers) is specific to Qwen3.5-4B.
Output: <out>/probe_w1c_<variant>.json in the run_probes format (bench/score.py --eval <out> --prefix probe_w1c_),
plus <out>/extra.json (blocks added by forcing, gold block counts). Stored run: results/gold_force/."""
import torch, json, time, os, sys, random, bisect, argparse, dataclasses, collections
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from baselines.core import load_model, Runner
from baselines.store import make_store_fn
from baselines import device as DV
from bench import data as D, probes as PB
from baselines.configs import get_cfg, model_path
ap = argparse.ArgumentParser()
ap.add_argument("--docs", default="test-en-16000-0,test-en-16000-1,test-en-64000-0,test-en-64000-1")
ap.add_argument("--variants", default="plain,gold_all,gold_early,gold_late,rand_all,oracle")
ap.add_argument("--seed", type=int, default=7); ap.add_argument("--out", default="out/gold_force")
ap.add_argument("--maxq", type=int, default=0, help="smoke test: only the first n questions per document")
ap.add_argument("--model", default="q35")
ap.add_argument("--data", default="", help="folder with the pre-generated documents.jsonl / questions.jsonl (e.g. data/test); default: build the documents now from the source texts")
ap.add_argument("--device", default="", help="cuda | mps | xpu | cpu (default: ERKV_DEVICE, else the first available)")
ap.add_argument("--dtype", default="bf16", choices=["bf16", "fp16", "fp32"], help="weights and KV buffers (the paper: bf16)")
a = ap.parse_args()
DEV = DV.resolve(a.device); DT = DV.DTYPES[a.dtype]
_T0 = time.time(); _ph = lambda m: print(f"  [{time.time() - _T0:.0f} s] {m}", flush=True)
tok, model = load_model(model_path(a.model), device=DEV, dtype=DT); r = Runner(model, tok, device=DEV, dtype=DT); _ph(f"model loaded on {DEV}")
eos = {tok.convert_tokens_to_ids("<|im_end|>"), tok.eos_token_id}
want = a.docs.split(",")
docs = [d for d in D.get_docs(tok, "test", lengths=sorted({int(x.split("-")[2]) for x in want}), data_dir=a.data) if d["id"] in want]
assert len(docs) == len(want), [d["id"] for d in docs]
cfg = get_cfg("B64m4k8W256a1u")
assert not cfg.sparse_decode and not cfg.up and cfg.union
cfg_or = dataclasses.replace(cfg, oracle_route=True)
B, W = cfg.B, cfg.W
ec = os.environ.get("ERKV_EMPTY_CACHE") == "1"
os.makedirs(a.out, exist_ok=True)
variants = ["exact"] + a.variants.split(",")
res = {v: {} for v in variants}
for v in variants:
    f = f"{a.out}/probe_w1c_{v}.json"
    if os.path.exists(f): res[v] = json.load(open(f))
extra_f = f"{a.out}/extra.json"
extra = json.load(open(extra_f)) if os.path.exists(extra_f) else {}


def gold_blocks(doc, it, pre_len, starts):
    tags = [it["tags"][1]] if it["type"] == "D" else it["tags"]
    out = set()
    for t in tags:
        c0 = doc["rec_char"][t]; c1 = doc["text"].find("\n\n", c0)
        t0 = bisect.bisect_left(starts, pre_len + c0); t1 = max(t0 + 1, bisect.bisect_left(starts, pre_len + c1))
        out.update(range(t0 // B, (t1 - 1) // B + 1))
    return sorted(out)


def answer(it):
    lg = r.prefill(D.question_ids(tok, it, think=True).to(DEV), chunk=min(256, W))
    txt = tok.decode(r.generate(lg, it["max_new"], eos)); ok, det = PB.score(it, txt)
    return dict(type=it["type"], ok=bool(ok), det=det, out=txt, q=it["q"], ans=it.get("ans"), rows=it.get("rows"), tags=it["tags"])


def free():
    r.stores = []; r.lin = None
    import gc; gc.collect(); DV.empty_cache(DEV)


for doc in docs:
    if all(doc["id"] in res[v] for v in variants):
        continue
    ids = D.doc_prefix_ids(tok, doc).to(DEV); n = ids.shape[0]
    pre = D._style(PB.prefix_for(doc.get("flavor", "en")))
    enc = tok(pre + doc["text"] + PB.MID, return_offsets_mapping=True, add_special_tokens=False)
    starts = [o[0] for o in enc["offset_mapping"]]
    assert len(starts) == n
    items = doc["items"][: a.maxq] if a.maxq else doc["items"]
    meta = dict(n_tokens=int(n), target=doc["target"], flavor="en", rec_pos=D.record_token_pos(tok, doc), rec_char=doc["rec_char"], n_chars=doc["n_chars"])
    # exact
    free(); r.reset(make_store_fn(get_cfg("exact")), n + 700); assert len(r.stores) == 8; t0 = time.time(); r.prefill(ids, chunk=256); tp = time.time() - t0
    snap = r.snapshot(); out = []
    for it in items:
        r.restore(snap); out.append(answer(it))
        if ec: DV.empty_cache(DEV)
    res["exact"][doc["id"]] = dict(meta, prefill_s=tp, items=out)
    _ph(f"{doc['id']} exact: {sum(x['ok'] for x in out)}/{len(out)} right")
    # converted: one read, every variant restores it
    snap = None; free(); r.reset(make_store_fn(cfg), n + 700); t0 = time.time(); r.prefill(ids, chunk=min(256, W)); tp = time.time() - t0
    snap = r.snapshot(); nb0 = (n + 1 - W) // B  # aggregated leaf blocks after the document
    _ph(f"{doc['id']} converted read {tp:.0f} s, {nb0} aggregated blocks")
    ex = extra.setdefault(doc["id"], {})
    for v in variants[1:]:
        t0 = time.time(); out = []
        for qi, it in enumerate(items):
            r.restore(snap)
            gb = gold_blocks(doc, it, len(pre), starts)
            gagg = [b for b in gb if b < nb0]
            force, slots = None, ()
            if v.startswith("gold"):
                force = gb; slots = {"gold_all": range(8), "gold_early": range(4), "gold_late": range(4, 8)}[v]
            elif v == "rand_all":
                rng = random.Random(a.seed)
                force = sorted(rng.sample([b for b in range(nb0) if b not in gb], len(gagg))) if gagg else []; slots = range(8)
            for s in r.stores:
                s.fstat = [0, 0]
                s.force_open = torch.tensor(force, dtype=torch.long, device=DEV) if (force is not None and s.slot in slots) else None
                if v == "oracle": s.cfg = cfg_or
            out.append(answer(it))
            fs = [s.fstat for s in r.stores if s.force_open is not None]
            ex.setdefault(str(qi), dict(type=it["type"], gold_blocks=gb, gold_aggregated=len(gagg)))[v] = dict(
                forced=force, added=sum(x[0] for x in fs), reads=sum(x[1] for x in fs))
            for s in r.stores:
                s.force_open = None; s.cfg = cfg
            if ec: DV.empty_cache(DEV)
        res[v][doc["id"]] = dict(meta, prefill_s=tp, items=out)
        _ph(f"{doc['id']} {v}: {sum(x['ok'] for x in out)}/{len(out)} right, answers {time.time() - t0:.0f} s")
    snap = None
    for v in variants:
        json.dump(res[v], open(f"{a.out}/probe_w1c_{v}.json", "w"))
    json.dump(extra, open(extra_f, "w"))
_ph("all documents done")
for v in variants:
    tot = sum(len(d["items"]) for d in res[v].values()); ok = sum(i["ok"] for d in res[v].values() for i in d["items"])
    print("==", v, f"{ok}/{tot}", flush=True)
