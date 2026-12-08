# SPDX-License-Identifier: Apache-2.0
"""SnapKV with a follow-up question (two turns on the same cache), Qwen3.5-4B, 16K test documents (en, log).

Paper-mode SnapKV (baselines/store.py, mode snapkv): the document is read in full ("defer"), then the question is read and
the cache is cut once to the budget using the attention of the question's last `obs` tokens ("once"); after that the
kept set is frozen. Turn 1 asks question A this way and generates its answer; Turn 2 then asks question B (another record
of the same document) on that same cache: the answer to A and B's tokens are appended, nothing is restored and nothing
more is evicted. Controls on the same pairs:
  exact two-turn: the same two turns on the full cache (nothing evicted);
  B alone: B asked as a single turn with SnapKV (the cache restored to the read document, evicted with B's own window).
Pairs: every S and D question of the 10 documents is question B twice, each time with a different question A of the
same document that asks about another record (disjoint tags); A is drawn with a fixed seed. The pairing is written out.

usage: python -m baselines.snap_followup [--cfgs snap10,snap22] [--seed 7] [--out out/snap_followup/w1b.json]
(the stored run: results/snap_followup/w1b.json and w1b_pairs.json; tables: baselines/table_snap_followup.py)
This two-turn construction is ours; the SnapKV paper evaluates one question per compressed prompt."""
import argparse, json, os, random, sys, time
import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from baselines.core import load_model, Runner
from baselines.store import make_store_fn
from baselines import device as DV
from bench import data as D, probes as PB
from baselines.configs import get_cfg, model_path, NO_THINK_SUFFIX_MODELS

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="q35"); ap.add_argument("--cfgs", default="snap10,snap22")
ap.add_argument("--seed", type=int, default=7); ap.add_argument("--per-b", type=int, default=2)
ap.add_argument("--out", default="out/snap_followup/w1b.json"); ap.add_argument("--maxdocs", type=int, default=0)
ap.add_argument("--lengths", default="16000", help="document lengths (the paper: 16000)")
ap.add_argument("--data", default="", help="folder with the pre-generated documents.jsonl / questions.jsonl (e.g. data/test); default: build the documents now from the source texts")
ap.add_argument("--empty-think", action="store_true")
ap.add_argument("--device", default="", help="cuda | mps | xpu | cpu (default: ERKV_DEVICE, else the first available)")
ap.add_argument("--dtype", default="bf16", choices=["bf16", "fp16", "fp32"], help="weights and KV buffers (the paper: bf16)")
a = ap.parse_args()
DEV = DV.resolve(a.device); DT = DV.DTYPES[a.dtype]
T0 = time.time()
os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
tok, model = load_model(model_path(a.model), device=DEV, dtype=DT); r = Runner(model, tok, device=DEV, dtype=DT)
eos = {i for i in (tok.convert_tokens_to_ids("<|im_end|>"), tok.eos_token_id) if isinstance(i, int)}
think = a.empty_think or a.model in NO_THINK_SUFFIX_MODELS
docs = D.get_docs(tok, "test", lengths=[int(x) for x in a.lengths.split(",")], flavors=("en", "log"), data_dir=a.data)
if a.maxdocs:
    docs = docs[: a.maxdocs]
print(f"[{time.time() - T0:.0f} s] model loaded, {len(docs)} documents", flush=True)

# the pairing (fixed seed), written out
rng = random.Random(a.seed)
pairs = []
for doc in docs:
    qs = [(k, it) for k, it in enumerate(doc["items"]) if it["type"] in "SD"]
    for kb, b in qs:
        cand = [ka for ka, x in qs if ka != kb and not set(x["tags"]) & set(b["tags"])]
        for ka in rng.sample(cand, min(a.per_b, len(cand))):
            pairs.append(dict(doc=doc["id"], a=ka, b=kb))
json.dump(dict(seed=a.seed, per_b=a.per_b, pairs=pairs), open(a.out.replace(".json", "_pairs.json"), "w"), indent=0)
print(f"{len(pairs)} pairs", flush=True)

SEP = tok("<|im_end|>\n<|im_start|>user\n", return_tensors="pt", add_special_tokens=False).input_ids[0]


def ask(cfg, it, evict):
    """read question `it` (SnapKV: evict once with its last obs tokens if `evict`) and generate; returns the text"""
    q = D.question_ids(tok, it, think=think).to(DEV)
    if cfg.mode == "snapkv" and evict:
        w = min(cfg.obs, q.shape[0])
        if q.shape[0] > w:
            r.prefill(q[:-w], chunk=min(256, cfg.W))
        for s in r.stores: s.snap_phase = "once"
        lg = r.prefill(q[-w:], chunk=w)
    else:
        lg = r.prefill(q, chunk=min(256, cfg.W))
    return tok.decode(r.generate(lg, it["max_new"], eos))


res = json.load(open(a.out)) if os.path.exists(a.out) else {}
for nm in ["exact"] + a.cfgs.split(","):
    if nm in res and len(res[nm]) == len(pairs):
        continue
    cfg = get_cfg(nm, a.model)
    out = []
    for doc in docs:
        dp = [p for p in pairs if p["doc"] == doc["id"]]
        r.stores = []; r.lin = None
        import gc; gc.collect(); DV.empty_cache(DEV)
        ids = D.doc_prefix_ids(tok, doc).to(DEV)
        r.reset(make_store_fn(cfg), ids.shape[0] + 3000)
        for s in r.stores:
            if cfg.mode == "snapkv": s.snap_phase = "defer"
        r.prefill(ids, chunk=256 if cfg.mode == "exact" else min(256, cfg.W))
        snap = r.snapshot()
        alone = {}
        for p in dp:
            A, B = doc["items"][p["a"]], doc["items"][p["b"]]
            r.restore(snap)
            ta = ask(cfg, A, True)
            n_kept = int(r.stores[0].keep[:, : r.stores[0].n].sum(1).float().mean()) if cfg.mode == "snapkv" else r.stores[0].n
            r.prefill(SEP.to(DEV), chunk=SEP.shape[0])  # end of the assistant turn, a new user turn (frozen: nothing evicted)
            tb = ask(cfg, B, False)
            if p["b"] not in alone:  # B as a single turn on the read document
                r.restore(snap); alone[p["b"]] = ask(cfg, B, True)
            oka, okb, okb1 = PB.score(A, ta)[0], PB.score(B, tb)[0], PB.score(B, alone[p["b"]])[0]
            out.append(dict(p, type_a=A["type"], type_b=B["type"], ok_a=bool(oka), ok_b=bool(okb), ok_b_alone=bool(okb1),
                            out_a=ta, out_b=tb, out_b_alone=alone[p["b"]], kept_after_a=n_kept, n_doc=int(ids.shape[0])))
        print(f"[{time.time() - T0:.0f} s] {nm} {doc['id']}: turn 1 {sum(o['ok_a'] for o in out if o['doc'] == doc['id'])}/{len(dp)}, "
              f"turn 2 {sum(o['ok_b'] for o in out if o['doc'] == doc['id'])}/{len(dp)}, B alone {sum(o['ok_b_alone'] for o in out if o['doc'] == doc['id'])}/{len(dp)}", flush=True)
    res[nm] = out
    json.dump(res, open(a.out, "w"), ensure_ascii=False)
    print(f"== {nm}: turn 1 {sum(o['ok_a'] for o in out)}/{len(out)}, turn 2 {sum(o['ok_b'] for o in out)}/{len(out)}, "
          f"B alone {sum(o['ok_b_alone'] for o in out)}/{len(out)}", flush=True)
print(f"[{time.time() - T0:.0f} s] done", flush=True)
