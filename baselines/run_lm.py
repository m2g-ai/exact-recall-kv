# SPDX-License-Identifier: Apache-2.0
"""Token-level side: next-token KL / NLL / top-1 agreement of each setting against exact attention on long raw
documents (same harness, same weights, no chat template).

  python -m baselines.run_lm --model q35 --split test --n 65536 --books synthlog,lh_ssh --cfgs exact_rerun,q4g32,snap10 --out out/lm.pt

Documents: book2701 (English book), zh24264 (Chinese novel), synthlog (synthetic log), lh_linux / lh_ssh / lh_zk /
lh_mac (Loghub, sliced by bench/data.py loghub_text after data/fetch_loghub.sh). Appends to a torch file holding
per-position NLL, KL, agreement; baselines/table_lm.py turns such files into the summary tables."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch, json, time, argparse, numpy as np
from baselines.core import load_model, Runner
from baselines.store import KVCfg, make_store_fn
from baselines import device as DV
from bench import data as D
from baselines.configs import get_cfg, model_path
ap = argparse.ArgumentParser()
ap.add_argument("--model", default="q35"); ap.add_argument("--split", default="dev"); ap.add_argument("--n", type=int, default=32768)
ap.add_argument("--cfgs", required=True); ap.add_argument("--stride", type=int, default=4); ap.add_argument("--books", default="")
ap.add_argument("--out", default="")
ap.add_argument("--device", default="", help="cuda | mps | xpu | cpu (default: ERKV_DEVICE, else the first available)")
ap.add_argument("--dtype", default="bf16", choices=["bf16", "fp16", "fp32"], help="weights and KV buffers (the paper: bf16)")
a = ap.parse_args()
DEV = DV.resolve(a.device); DT = DV.DTYPES[a.dtype]
tok, model = load_model(model_path(a.model), device=DEV, dtype=DT); r = Runner(model, tok, device=DEV, dtype=DT)
books = a.books.split(",") if a.books else None
alld = D.lm_docs(tok, a.split, a.n, only=books)
books = books or list(alld)
for b in books:  # real Loghub logs by name
    if b.startswith("lh_"):
        alld[b] = D.loghub_ids(tok, b, a.n)
names = a.cfgs.split(",")
res = []
for b in books:
    ids = alld[b].to(DEV); N = ids.shape[0]
    def run(cfg, ref=None):
        r.reset(make_store_fn(cfg), N + 8); DV.reset_peak(DEV)
        nll = torch.zeros(N - 1); kl = []; reflp = []; agree = []
        chunk = 256 if cfg.mode == "exact" else min(256, cfg.W)
        t0 = time.time()
        s = -1; nxt = 0; ki = 0
        from baselines.core import safe_chunk
        while nxt < N:
            s = nxt; c = safe_chunk(s, chunk); c = max(a.stride, c // a.stride * a.stride); nxt = s + c
            h = r.forward(ids[s : s + c])
            lp = torch.log_softmax(r.head(h).float(), -1)  # (T,V)
            tgt = ids[s + 1 : s + c + 1]
            T = tgt.shape[0]
            nll[s : s + T] = -lp[:T].gather(1, tgt[:, None])[:, 0].cpu()
            sel = [i for i in range(lp.shape[0]) if (s + i) % a.stride == 0]
            if ref is None:
                reflp.append(lp[sel].to(torch.float16).cpu())
            else:
                p = ref[s // a.stride : s // a.stride + len(sel)].to(DEV).float()
                kl.append((p.exp() * (p - lp[sel])).sum(-1).cpu())
                agree.append((p.argmax(-1) == lp[sel].argmax(-1)).float().cpu())
        dt = time.time() - t0
        if ref is None:
            return nll, torch.cat(reflp), dt
        return nll, torch.cat(kl), torch.cat(agree), dt
    nll0, ref, dt0 = run(KVCfg())
    rec = dict(book=b, N=N, exact_time=dt0, nll_exact=nll0.numpy().astype(np.float32))
    print(f"book {b} N={N} exact: nll(last half)={nll0[N//2:].mean():.4f} time={dt0:.0f}s peak device memory {DV.peak_gib(DEV):.2f} GiB", flush=True)
    for nm in names:
        cfg = get_cfg(nm, a.model)
        nll, kl, agree, dt = run(cfg, ref)
        rec[nm] = dict(nll=nll.numpy().astype(np.float32), kl=kl.numpy().astype(np.float32), agree=agree.numpy().astype(np.float32), time=dt)
        h = N // 2
        print(f"  {nm:28s} KL(last half)={kl[kl.shape[0]//2:].mean():.4f} dNLL={nll[h:].mean()-nll0[h:].mean():+.4f} agree={agree[agree.shape[0]//2:].mean():.3f} time={dt:.0f}s"
              f" peak device memory {DV.peak_gib(DEV):.2f} GiB", flush=True)
    res.append(rec); del ref
out = a.out or f"out/eval/lm_{os.path.basename(a.model.rstrip('/'))}_{a.split}_{a.n}.pt"
os.makedirs(os.path.dirname(out), exist_ok=True)
old = torch.load(out, weights_only=False) if os.path.exists(out) else []
torch.save(old + [dict(cfgs=names, stride=a.stride, res=res)], out)
