# SPDX-License-Identifier: Apache-2.0
"""Small end-to-end check of the harness on one device with a small model (minutes on a CPU with a 0.6B model).

  python -m baselines.smoke_test --model /path/to/small-hf-model --device cpu --dtype fp32 [--empty-think]

1. exact store against the model's own forward pass on 420 tokens (max logit difference, top-1 agreement);
2. block-summary store with a recent window larger than the context: must equal the exact store;
3. one 4K document from data/test, one S and one D question, through every method family.
It checks that the code paths run and agree where they must; the answers of a small model say nothing about the
paper's results. The model must be a Hugging Face causal LM whose attention layers the Runner supports (Qwen3,
Qwen3.5, Qwen3-VL, Llama-3.1 style: q_proj/k_proj/v_proj/o_proj, rotary embedding) and use <|im_start|> chat markers
(for others the prompt format is wrong but the code paths still run)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import argparse, dataclasses, time, torch
from baselines.core import load_model, Runner
from baselines.store import KVCfg, make_store_fn
from baselines import device as DV
from baselines.configs import get_cfg, model_path
from bench import data as D, probes as PB

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True); ap.add_argument("--data", default="data/test")
ap.add_argument("--device", default="cpu"); ap.add_argument("--dtype", default="fp32", choices=["bf16", "fp16", "fp32"])
ap.add_argument("--empty-think", action="store_true")
ap.add_argument("--cfgs", default="exact,q8g32,q4g32,noise006,quest10,quest10+xp,snap10,B64m10k16W256a1u,B64m4k8W256a1u,m4k4")
a = ap.parse_args()
DEV = DV.resolve(a.device); DT = DV.DTYPES[a.dtype]
tok, model = load_model(model_path(a.model), device=DEV, dtype=DT)
r = Runner(model, tok, device=DEV, dtype=DT)
doc = D.load_docs(a.data, lengths=[4000], flavors=("en",))[0]
ids = D.doc_prefix_ids(tok, doc).to(DEV)
print(f"device {DEV}, dtype {a.dtype}, document {doc['id']} = {ids.shape[0]} tokens with this tokenizer", flush=True)

# 1. exact store vs the model's own forward
N = 420
r.unpatch()
ref = model(input_ids=ids[None, :N]).logits[0].float().cpu()
r = Runner(model, tok, device=DEV, dtype=DT)
r.reset(make_store_fn(KVCfg()), N + 8)
lg = r.prefill(ids[:N], chunk=100, want_logits_from=0)
print(f"1. exact store vs native forward, {N} tokens: max |logit difference| {float((lg - ref).abs().max()):.5f}, "
      f"top-1 agreement {float((lg.argmax(-1) == ref.argmax(-1)).float().mean()):.4f}", flush=True)
# 2. block summaries with a window larger than the context
r.reset(make_store_fn(KVCfg(mode="blocksum", W=4096)), N + 8)
lg2 = r.prefill(ids[:N], chunk=100, want_logits_from=0)
print(f"2. block-summary store, window > context, vs exact store: max |logit difference| {float((lg2 - lg).abs().max()):.6f}", flush=True)

# 3. every method family on one document, two questions
eos = {i for i in (tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|eot_id|>"), tok.eos_token_id) if isinstance(i, int) and i != tok.unk_token_id}
items = [it for it in doc["items"] if it["type"] == "S"][:1] + [it for it in doc["items"] if it["type"] == "D"][:1]
for nm in a.cfgs.split(","):
    xp = nm.endswith("+xp"); cfg = get_cfg(nm[:-3] if xp else nm)
    if cfg.mode == "blocksum" and not cfg.up and not cfg.oracle_route:
        cfg = dataclasses.replace(cfg, sparse_decode=True)
    t0 = time.time()
    r.reset(make_store_fn(cfg), ids.shape[0] + 700)
    for s in r.stores:
        if cfg.mode == "snapkv": s.snap_phase = "defer"
        if xp: s.read_exact = True
    r.prefill(ids, chunk=256 if cfg.mode == "exact" else min(256, cfg.W))
    for s in r.stores: s.read_exact = False
    snap = r.snapshot(); outs = []
    for it in items:
        r.restore(snap)
        q = D.question_ids(tok, it, think=a.empty_think).to(DEV)
        if cfg.mode == "snapkv":
            w = min(cfg.obs, q.shape[0])
            if q.shape[0] > w: r.prefill(q[:-w], chunk=min(256, cfg.W))
            for s in r.stores: s.snap_phase = "once"
            lg = r.prefill(q[-w:], chunk=w)
        else:
            if xp and cfg.mode == "quest":
                for s in r.stores: s.read_exact = True
            lg = r.prefill(q, chunk=min(256, cfg.W))
        for s in r.stores: s.read_exact = False
        txt = tok.decode(r.generate(lg, min(it["max_new"], 12), eos))
        outs.append(f"{it['type']} {'right' if PB.score(it, txt)[0] else 'wrong'} {txt[:24]!r}")
    print(f"3. {nm:20s} {time.time() - t0:4.0f} s  " + " | ".join(outs), flush=True)
print("smoke test finished")
