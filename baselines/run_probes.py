# SPDX-License-Identifier: Apache-2.0
"""ExactRecall-KV question answering: one setting per output file, greedy decoding, exact-match scoring.

  python -m baselines.run_probes --model q35 --split test --lengths 16000,64000 --flavors en,log --cfgs exact,q8g32,snap10

Every document is read once per setting; each question restores that read state, so questions are independent.
Writes <out-dir>/probe_<model>_<split>_<setting>.json (resumable: finished documents are skipped), the input of
bench/score.py. Settings are the names in baselines/configs.py (`exact`, `q8g32`, `q4g32`, `quest10`, `snap22`,
`B64m4k8W256a1u`, ...); `--exact-prefill` adds the suffix `+xp`."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch, json, time, argparse, collections
from baselines.core import load_model, Runner
from baselines.store import KVCfg, make_store_fn
from baselines import device as DV
from bench import data as D, probes as PB
from baselines.configs import get_cfg, model_path, NO_THINK_SUFFIX_MODELS
ap = argparse.ArgumentParser()
ap.add_argument("--model", default="q35"); ap.add_argument("--split", default="dev"); ap.add_argument("--lengths", default="")
ap.add_argument("--cfgs", required=True); ap.add_argument("--exact-prefill", action="store_true"); ap.add_argument("--types", default="SMDIF")
ap.add_argument("--maxdocs", type=int, default=0); ap.add_argument("--flavors", default="en")
ap.add_argument("--doc-tok", default="", help="build the documents with this model's tokenizer (the paper: q35 for the Qwen3-VL and Llama runs, so they see the same text)")
ap.add_argument("--out-dir", default="out/eval")
ap.add_argument("--data", default="", help="folder with the pre-generated documents.jsonl / questions.jsonl (e.g. data/test); default: build the documents now from the source texts")
ap.add_argument("--empty-think", action="store_true", help="end the prompt with an empty <think></think> block for a model that is not in NO_THINK_SUFFIX_MODELS")
ap.add_argument("--device", default="", help="cuda | mps | xpu | cpu (default: ERKV_DEVICE, else the first available)")
ap.add_argument("--dtype", default="bf16", choices=["bf16", "fp16", "fp32"], help="weights and KV buffers (the paper: bf16)")
a = ap.parse_args()
DEV = DV.resolve(a.device); DT = DV.DTYPES[a.dtype]
if a.model.startswith("llama"):
    D.PROMPT_STYLE = "llama"
_T0 = time.time(); _ph = lambda m: print(f"  [{time.time() - _T0:.0f} s] {m}", flush=True)  # phase times (print only)
tok, model = load_model(model_path(a.model), device=DEV, dtype=DT); r = Runner(model, tok, device=DEV, dtype=DT); _ph(f"model loaded on {DEV}")
eos = {i for i in (tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|eot_id|>"), tok.eos_token_id) if isinstance(i, int) and i != tok.unk_token_id}
lengths = [int(x) for x in a.lengths.split(",")] if a.lengths else None
dtok = tok
if a.doc_tok and a.doc_tok != a.model:
    from transformers import AutoTokenizer
    dtok = AutoTokenizer.from_pretrained(model_path(a.doc_tok))
docs = D.get_docs(dtok, a.split, lengths=lengths, flavors=tuple(a.flavors.split(",")), data_dir=a.data); _ph("documents loaded" if a.data else "documents built")
THINK = a.empty_think or a.model in NO_THINK_SUFFIX_MODELS
if a.maxdocs:
    seen = collections.Counter(); keep = []
    for d in docs:
        if seen[d["target"]] < a.maxdocs: keep.append(d); seen[d["target"]] += 1
    docs = keep
os.makedirs(a.out_dir, exist_ok=True)
for nm in a.cfgs.split(","):
    cfg = get_cfg(nm, a.model)
    if cfg.mode == "blocksum" and not cfg.up and not cfg.oracle_route:
        import dataclasses
        cfg = dataclasses.replace(cfg, sparse_decode=True)  # gather path for single-token decode (equivalent, faster)
    tagn = nm + ("+xp" if a.exact_prefill else "")
    out = f"{a.out_dir}/probe_{os.path.basename(a.model.rstrip('/'))}_{a.split}_{tagn}.json"
    done = json.load(open(out)) if os.path.exists(out) else {}
    stat = collections.defaultdict(list)
    for doc in docs:
        if doc["id"] in done:
            continue
        # free everything kept from the previous document before the new KV cache is made (27B at 64K: the old
        # snapshot, logits and the allocator's cached blocks pushed a 24 GB card past ~22 GiB).
        # Only memory handling; the computation and the order of the questions are unchanged.
        snap = lg = None; r.stores = []; r.lin = None
        import gc; gc.collect(); DV.empty_cache(DEV); DV.reset_peak(DEV)
        ids = D.doc_prefix_ids(tok, doc).to(DEV)
        r.reset(make_store_fn(cfg), ids.shape[0] + 700)
        for s in r.stores:
            if cfg.mode == "snapkv": s.snap_phase = "defer"  # SnapKV: full prefill, evict once at the end of the question
        if a.exact_prefill:
            for s in r.stores: s.read_exact = True
        _ph(f"{doc['id']}: cache made")
        t0 = time.time()
        r.prefill(ids, chunk=256 if cfg.mode == "exact" else min(256, cfg.W))
        tp = time.time() - t0
        for s in r.stores: s.read_exact = False
        _ph("read"); snap = r.snapshot(); _ph("snapshot taken")
        # ERKV_EMPTY_CACHE=1: also hand the allocator's cached blocks back after the document is read and after
        # every question. Memory handling only: the computation and the order of the questions are unchanged.
        ec = os.environ.get("ERKV_EMPTY_CACHE") == "1"
        if ec: DV.empty_cache(DEV)
        items = []; t_ans = time.time()
        for it in doc["items"]:
            if it["type"] not in a.types: continue
            r.restore(snap)
            if cfg.mode == "snapkv":  # question without its last `obs` tokens read everything, then evict once
                qids = D.question_ids(tok, it, think=THINK).to(DEV)
                w = min(cfg.obs, qids.shape[0])  # a few questions (with the prompt tail) are shorter than the window
                if qids.shape[0] > w:
                    r.prefill(qids[:-w], chunk=min(256, cfg.W))
                for s in r.stores: s.snap_phase = "once"
                lg = r.prefill(qids[-w:], chunk=w)
            else:
              if a.exact_prefill and cfg.mode == "quest":  # Quest paper: the whole prompt is read densely, only generation selects pages
                  for s in r.stores: s.read_exact = True
              lg = r.prefill(D.question_ids(tok, it, think=THINK).to(DEV), chunk=min(256, cfg.W))
            for s in r.stores: s.read_exact = False
            txt = tok.decode(r.generate(lg, it["max_new"], eos))
            ok, det = PB.score(it, txt)
            items.append(dict(type=it["type"], ok=bool(ok), det=det, out=txt, q=it["q"], ans=it.get("ans"), rows=it.get("rows"), tags=it["tags"]))
            if ec: lg = None; DV.empty_cache(DEV)
        done[doc["id"]] = dict(n_tokens=int(ids.shape[0]), target=doc["target"], flavor=doc["flavor"], rec_pos=D.record_token_pos(tok, doc), prefill_s=tp, items=items, rec_char=doc["rec_char"], n_chars=doc["n_chars"])
        json.dump(done, open(out, "w"))
        print(nm, doc["id"], f"prefill {tp:.0f}s", f"answers {time.time() - t_ans:.0f}s{' empty_cache' if ec else ''}", f"(peak {DV.peak_gib(DEV):.2f} GiB, reserved {DV.reserved_gib(DEV):.2f} GiB)", " ".join(f"{t}:{sum(i['ok'] for i in items if i['type']==t)}/{sum(1 for i in items if i['type']==t)}" for t in "SMDIF"), flush=True)
        _ph("document done")
    agg = collections.defaultdict(lambda: [0, 0])
    for d in done.values():
        for i in d["items"]:
            kk = (d.get("flavor", "en"), d["target"], i["type"])
            agg[kk][0] += i["ok"]; agg[kk][1] += 1
    _ph("all documents done"); print("==", tagn, " ".join(f"{k[0]}{k[1]//1000}K-{k[2]}:{v[0]}/{v[1]}" for k, v in sorted(agg.items())), flush=True)
