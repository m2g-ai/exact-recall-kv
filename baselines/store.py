# SPDX-License-Identifier: Apache-2.0
"""KV stores for the full-attention layers: exact, the block-summary prototype ("converted": per-block summary
vectors plus exact read-back of the routed blocks), and the baselines (KV quantisation, Quest-style page selection,
SnapKV-style eviction, a random-noise control).

The block-summary prototype is our own construction, written for this study; it is not an implementation of any
published system. Its read is a *masked dense simulation*: raw K/V of every token stays on the device and the read
masks out what a real implementation would not have resident. It is mathematically identical to "route -> gather
opened blocks -> one softmax" (tree cut: every history token is covered exactly once) and lets a whole chunk of
queries be processed at once; it is NOT representative of speed or of memory actually saved."""
import torch, math
from dataclasses import dataclass, field

NEG = float("-inf")
DTYPE = torch.bfloat16  # dtype of the K/V buffers (the paper: bf16); Runner(dtype=...) changes it for CPU checks


@dataclass
class KVCfg:
    mode: str = "exact"  # exact | blocksum | quant | quest | snapkv | noise  (quant, quest, snapkv: baselines, see _attend_baseline)
    B: int = 64  # block size (tokens)
    m: int = 4  # atoms per leaf block
    k: int = 4  # leaf blocks opened raw per (query, head)
    W: int = 256  # recent raw window (tokens); actual window is W..W+B-1
    iters: int = 4  # clustering iterations
    cluster: str = "kmeans"  # kmeans | contig | hopfield
    hop_beta: float = 16.0  # only for cluster == hopfield
    imp_alpha: float = 0.0  # tilt of in-atom weights by received attention mass
    up: tuple = ()  # upper levels: ((fanout, atoms, expand_k), ...) from level 2 upward
    calib: dict = None  # slot -> list over groups of list over levels of (tau, beta)
    whiten: dict = None  # slot -> (G,hd,hd) metric for clustering
    oracle_route: bool = False  # open the leaf blocks with the highest TRUE mass (diagnostic, flat only)
    label: str = ""
    union: bool = False  # a leaf block opened by any query head of a KV group is read raw by all heads of the group
    only: tuple = None  # convert only these attention-layer slots (diagnostic); others stay exact
    atom_q8: bool = False  # store atom keys/values as int8 with one scale per vector (simulated)
    sticky: int = 0  # decode only (gather path, needs union): blocks opened in the last `sticky` steps stay opened (LRU working set)
    sparse_decode: bool = False  # T==1 reads use the gather path (flat only) instead of the masked dense simulation
    host_tier: bool = False  # with sparse_decode: aggregated raw K/V are fetched from host RAM copies
    noise_sd: float = 0.0  # mode noise (control): K and V multiplied by (1 + noise_sd * N(0,1)) per element, seeded per layer
    qbits: int = 8  # quant: bits per element (8 or 4), symmetric, one fp16 scale per 32 elements along head_dim
    share: float = 0.0  # quest / snapkv: budget as a share of the current context (tokens read / tokens kept)
    page: int = 64  # quest: page size (tokens)
    obs: int = 32  # snapkv: observation window (last queries of each chunk) that scores the kept tokens
    pool: int = 7  # snapkv: max-pool kernel over token scores (keeps neighbours of attended tokens)

    def name(self):
        if self.label:
            return self.label
        if self.mode == "exact":
            return "exact"
        s = f"B{self.B}m{self.m}k{self.k}W{self.W}"
        for f, mm, kk in self.up:
            s += f"_f{f}m{mm}k{kk}"
        return s


def build_atoms(K, V, m, b_in=None, imp=None, iters=4, cluster="kmeans", imp_alpha=0.0, metric=None, hop_beta=16.0):
    """K,V: (G, nb, B, hd) float32.  b_in: (G,nb,B) log prior mass of each item (None -> 0, i.e. one token each).
    Returns AK, AV (G,nb,m,hd), AB (G,nb,m).
    With responsibilities r_ia (sum_a r_ia = 1) and item masses e^{b_i}:  W_a = sum_i r_ia e^{b_i},
    u_i = r_ia e^{b_i} / W_a,  key = sum u_i k_i,  value = sum u_i v_i,  log-weight = log W_a.
    Jensen: W_a exp(q.k_a) <= sum_i r_ia e^{b_i} exp(q.k_i) for every q, and it is closed under parent pooling.
    (imp_alpha > 0 tilts u_i by received attention; the log-weight then becomes sum u_i (b_i + log r_ia - log u_i),
    which keeps the bound.)"""
    G, nb, B, hd = K.shape
    dev = K.device
    X = K if metric is None else torch.einsum("gnbd,gde->gnbe", K, metric)
    if b_in is None:
        bi = torch.zeros(G, nb, B, device=dev)
        pw = torch.ones(G, nb, B, device=dev)
    else:
        fin = torch.isfinite(b_in)
        bi = torch.where(fin, b_in, torch.zeros_like(b_in))
        pw = torch.where(fin, torch.exp(b_in - b_in.amax(-1, keepdim=True)), torch.zeros_like(b_in))
    seg = (torch.arange(B, device=dev) * m) // B
    A = torch.nn.functional.one_hot(seg, m).float().expand(G, nb, B, m)
    x2 = (X * X).sum(-1, keepdim=True)
    if cluster in ("kmeans", "hopfield") and m > 1:
        for _ in range(iters):
            Aw = A * pw[..., None]
            cnt = Aw.sum(2)  # (G,nb,m)
            C = torch.einsum("gnbm,gnbd->gnmd", Aw, X) / cnt.clamp_min(1e-9)[..., None]
            d = x2 - 2 * torch.einsum("gnbd,gnmd->gnbm", X, C) + (C * C).sum(-1)[:, :, None, :]
            empty = cnt <= 1e-9
            if empty.any():  # re-seed one empty cluster per block with the point farthest from its centroid
                dmin = d.masked_fill(empty[:, :, None, :], float("inf")).amin(-1)
                dmin = dmin.masked_fill(pw <= 0, -1.0)
                far = dmin.argmax(-1)
                Cfar = torch.gather(X, 2, far[..., None, None].expand(G, nb, 1, hd))
                first_empty = empty & (empty.cumsum(-1) == 1)
                C = torch.where(first_empty[..., None], Cfar, C)
                d = x2 - 2 * torch.einsum("gnbd,gnmd->gnbm", X, C) + (C * C).sum(-1)[:, :, None, :]
                d = d.masked_fill((empty & ~first_empty)[:, :, None, :], float("inf"))
            A = torch.nn.functional.one_hot(d.argmin(-1), m).float()
    if cluster == "hopfield" and m > 1:
        # Modern Hopfield update on the atom states: xi <- X softmax_i(beta X^T xi); beta in units of 1/mean|x|^2
        Aw = A * pw[..., None]
        C = torch.einsum("gnbm,gnbd->gnmd", Aw, X) / Aw.sum(2).clamp_min(1e-9)[..., None]
        bscale = hop_beta / x2.mean().clamp_min(1e-9)
        lpw = torch.log(pw.clamp_min(1e-30))[..., None]
        for _ in range(2):
            p = torch.softmax(bscale * torch.einsum("gnbd,gnmd->gnbm", X, C) + lpw, dim=2)  # over tokens
            C = torch.einsum("gnbm,gnbd->gnmd", p, X)
        d = x2 - 2 * torch.einsum("gnbd,gnmd->gnbm", X, C) + (C * C).sum(-1)[:, :, None, :]
        A = torch.softmax(-0.5 * bscale * d, dim=-1)  # responsibilities over atoms (sum to 1 per token)
    w = A * pw[..., None]
    tilt = imp is not None and imp_alpha > 0
    if tilt:
        w = w * ((imp + 1e-4) ** imp_alpha)[..., None]
    tot = w.sum(2, keepdim=True)
    u = w / tot.clamp_min(1e-30)
    AK = torch.einsum("gnbm,gnbd->gnmd", u, K)
    AV = torch.einsum("gnbm,gnbd->gnmd", u, V)
    AB = (u * (bi[..., None] + torch.log(A.clamp_min(1e-30)) - torch.log(u.clamp_min(1e-30)))).sum(2)
    AB = AB.masked_fill(tot[:, :, 0, :] <= 1e-12, NEG)
    return AK, AV, AB


def q8(x):
    """Simulated int8 storage: per-vector absmax scale, round to 127 levels."""
    sc = x.abs().amax(-1, keepdim=True).clamp_min(1e-12) / 127.0
    return torch.round(x / sc).clamp(-127, 127) * sc


def _topk_mask(S, k):
    """S (...,n) with -inf for invalid; returns bool mask of the top-k valid entries."""
    n = S.shape[-1]
    if k <= 0 or n == 0:
        return torch.zeros_like(S, dtype=torch.bool)
    idx = S.topk(min(k, n), dim=-1).indices
    M = torch.zeros_like(S, dtype=torch.bool)
    M.scatter_(-1, idx, True)
    return M & torch.isfinite(S)


def _expand(mask, rep, n):
    """repeat_interleave a (...,nb) node mask to its children and pad/crop with False to length n."""
    x = mask.repeat_interleave(rep, dim=-1)
    if x.shape[-1] < n:
        x = torch.nn.functional.pad(x, (0, n - x.shape[-1]))
    return x[..., :n]


def level_sizes(cfg):
    s = [1]
    for f, _, _ in cfg.up:
        s.append(s[-1] * f)
    return s  # node size in leaf blocks per level (index 0 = leaf level)


def blocksum_read(qg, Kg, Vg, ats, t_abs, cfg, cal=None, want=False, Pe=None, force=None, fstat=None):
    """One KV-head group.  qg (R,T,hd); Kg,Vg (n,hd); ats = list over levels of dict(AK (nodes,m,hd), AV, AB (nodes,m));
    t_abs (T,) absolute positions of the queries.  Returns (out (R,T,hd) float32, Pr (R,T,n) raw probabilities[, info])."""
    R, T, hd = qg.shape
    n = Kg.shape[0]
    B = cfg.B
    dev = qg.device
    scale = hd ** -0.5
    Lr = torch.matmul(qg, Kg.T).float() * scale  # (R,T,n)
    idx = torch.arange(n, device=dev)
    causal = idx[None, :] <= t_abs[:, None]  # (T,n)
    cb = ((t_abs + 1 - cfg.W) // B).clamp_min(0)  # (T,) number of aggregated leaf blocks for each query
    if int(cb.max()) == 0:
        Pr = torch.softmax(Lr.masked_fill(~causal[None], NEG), -1)
        out = torch.matmul(Pr.to(Vg.dtype), Vg).float()
        return (out, Pr, dict(nb=0)) if want else (out, Pr, None)
    sizes = level_sizes(cfg)
    ms = [cfg.m] + [u[1] for u in cfg.up]
    ks = [cfg.k] + [u[2] for u in cfg.up]
    fan = [1] + [u[0] for u in cfg.up]
    Lv = len(sizes)
    cuts = [cb // s for s in sizes]  # complete nodes per level, per query
    E_above = None
    parts, vals = [], []
    info = {}
    for l in range(Lv - 1, -1, -1):
        nl = int(cuts[l].max())
        if nl == 0:
            E_above = None
            continue
        tau, beta = cal[l] if cal is not None else (1.0, 0.0)
        AK, AV, AB = ats[l]["AK"][:nl], ats[l]["AV"][:nl], ats[l]["AB"][:nl]
        ml = ms[l]
        LA = torch.matmul(qg, AK.reshape(nl * ml, hd).T).float() * (scale * tau) + (AB.reshape(-1) + beta)
        ar = torch.arange(nl, device=dev)
        ok = ar[None, :] < cuts[l][:, None]  # (T,nl)
        if l < Lv - 1:
            top = ok & ((ar // fan[l + 1])[None, :] >= cuts[l + 1][:, None])  # parent not complete -> this level governs
        else:
            top = ok
        cand = top[None].expand(R, T, nl)
        if E_above is not None:
            cand = cand | _expand(E_above, fan[l + 1], nl)
        S = torch.logsumexp(LA.view(R, T, nl, ml), -1).masked_fill(~cand, NEG)
        if l == 0 and cfg.oracle_route:
            if Pe is None:
                Pe = torch.softmax(Lr.masked_fill(~causal[None], NEG), -1)
            bm = Pe[..., : nl * B].reshape(R, T, nl, B).sum(-1).masked_fill(~cand, NEG)
            E = _topk_mask(bm, ks[l])
        else:
            E = _topk_mask(S, ks[l])
        if l == 0 and cfg.union:
            E = E.any(0, keepdim=True).expand(R, T, nl) & cand
        if l == 0 and force is not None:  # diagnostic (gold-block switch): these leaf blocks are opened for every head and query, on top of the routed ones
            fm = torch.zeros(nl, dtype=torch.bool, device=dev)
            fm[force[force < nl]] = True
            add = fm[None, None, :] & cand & ~E
            if fstat is not None:
                fstat[0] += int(add.sum()); fstat[1] += R * T
            E = E | add
        vis = (cand & ~E).repeat_interleave(ml, dim=-1)
        parts.append(LA.masked_fill(~vis, NEG))
        vals.append(AV.reshape(nl * ml, hd))
        if want and l == 0:
            info.update(S1=S, cand=cand, LA=LA)
        E_above = E
    O = E_above  # opened leaf blocks (R,T,nb) or None
    recent = causal & ((idx // B)[None, :] >= cb[:, None])  # (T,n)
    raw_vis = recent[None] | _expand(O, B, n) if O is not None else recent[None].expand(R, T, n)
    Pc = torch.softmax(torch.cat([Lr.masked_fill(~raw_vis, NEG)] + parts, -1), -1)
    Pr = Pc[..., :n]
    out = torch.matmul(Pr.to(Vg.dtype), Vg).float()
    o = n
    for p_, v_ in zip(parts, vals):
        w = p_.shape[-1]
        out = out + torch.matmul(Pc[..., o : o + w].to(v_.dtype), v_).float()
        o += w
    if want:
        info.update(O=O, cb=cb, nb=int(cb.max()), recent=recent, Lr=Lr, causal=causal, atom_mass=1 - Pr.sum(-1))
        return out, Pr, info
    return out, Pr, O


class Store:
    """Raw K/V for one attention layer (+ block summaries, called atoms, when cfg.mode == 'blocksum')."""

    def __init__(self, slot, G, R, hd, nmax, device, cfg: KVCfg, dtype=None):
        dtype = dtype or DTYPE
        self.slot, self.G, self.R, self.hd, self.cfg, self.dev = slot, G, R, hd, cfg, device
        self.K = torch.empty(G, nmax, hd, dtype=dtype, device=device)
        self.V = torch.empty(G, nmax, hd, dtype=dtype, device=device)
        self.n = 0
        self.ats = None
        self.dtype = dtype
        self.read_exact = False  # block-summary store but exact reads (used for "exact prefill, converted decode")
        self.force_exact = cfg.only is not None and slot not in cfg.only
        self.track = None
        self.sticky_hist = []  # list over recent steps of list over groups of opened block indices
        self.olog = None  # diagnostic: opened leaf blocks of the last query of each dense read
        self.force_open = None  # diagnostic (gold-block switch), default off: LongTensor of leaf block indices always opened (dense path only)
        self.fstat = [0, 0]  # with force_open: [blocks added beyond the routed ones, (head, query) reads]
        if cfg.mode == "snapkv":
            self.keep = torch.zeros(G, nmax, dtype=torch.bool, device=device)
            # stream: evict after every call (LM test, the document is streamed in chunks);
            # defer: keep everything (QA document prefill); once: evict after this call, then frozen (QA question
            # prefill: the observation window is the end of the question, as in SnapKV); frozen: no more eviction.
            self.snap_phase = "stream"
        if cfg.mode == "blocksum":
            self.sizes = level_sizes(cfg)
            self.ms = [cfg.m] + [u[1] for u in cfg.up]
            self.built = [0] * len(self.sizes)
            self.ats = []
            for s, ml in zip(self.sizes, self.ms):
                nn_ = nmax // (cfg.B * s) + 1
                self.ats.append(dict(
                    AK=torch.zeros(G, nn_, ml, hd, dtype=dtype, device=device),
                    AV=torch.zeros(G, nn_, ml, hd, dtype=dtype, device=device),
                    AB=torch.zeros(G, nn_, ml, dtype=torch.float32, device=device)))
            self.recv = torch.zeros(G, nmax, dtype=torch.float32, device=device)
            self.recv_built = torch.zeros(G, nmax, dtype=torch.float32, device=device)  # importance as seen at aggregation time
            c = (cfg.calib or {}).get(slot)
            self.cal = c if c is not None else [[(1.0, 0.0)] * len(self.sizes)] * G
            self.metric = (cfg.whiten or {}).get(slot)

    def snapshot(self):
        s = dict(n=self.n)
        if self.cfg.mode == "snapkv":
            s["keep"] = self.keep[:, : self.n].clone()
        if self.ats is not None:
            s["built"] = list(self.built)
            s["recv"] = self.recv[:, : self.n].clone()
        return s

    def restore(self, s):
        self.sticky_hist = []
        self.n = s["n"]
        if self.cfg.mode == "snapkv":
            self.keep.zero_(); self.keep[:, : self.n] = s["keep"]
        if self.ats is not None:
            self.built = list(s["built"])
            self.recv.zero_()
            self.recv[:, : self.n] = s["recv"]

    def ensure_atoms(self, nb_need):
        cfg, G, hd = self.cfg, self.G, self.hd
        if nb_need > self.built[0]:
            a, b = self.built[0], nb_need
            B = cfg.B
            K = self.K[:, a * B : b * B].float().view(G, b - a, B, hd)
            V = self.V[:, a * B : b * B].float().view(G, b - a, B, hd)
            imp = self.recv[:, a * B : b * B].view(G, b - a, B)
            self.recv_built[:, a * B : b * B] = self.recv[:, a * B : b * B]
            AK, AV, AB = build_atoms(K, V, cfg.m, imp=imp, iters=cfg.iters, cluster=cfg.cluster, imp_alpha=cfg.imp_alpha, metric=self.metric, hop_beta=cfg.hop_beta)
            if cfg.atom_q8:
                AK, AV = q8(AK), q8(AV)
            self.ats[0]["AK"][:, a:b] = AK.to(self.dtype)
            self.ats[0]["AV"][:, a:b] = AV.to(self.dtype)
            self.ats[0]["AB"][:, a:b] = AB
            self.built[0] = b
        for l in range(1, len(self.sizes)):
            f = cfg.up[l - 1][0]
            need = self.built[l - 1] // f
            if need > self.built[l]:
                a, b = self.built[l], need
                mc = self.ms[l - 1]
                lo = self.ats[l - 1]
                K = lo["AK"][:, a * f : b * f].float().reshape(G, b - a, f * mc, hd)
                V = lo["AV"][:, a * f : b * f].float().reshape(G, b - a, f * mc, hd)
                bi = lo["AB"][:, a * f : b * f].reshape(G, b - a, f * mc)
                AK, AV, AB = build_atoms(K, V, self.ms[l], b_in=bi, iters=cfg.iters, cluster=cfg.cluster, metric=self.metric, hop_beta=cfg.hop_beta)
                self.ats[l]["AK"][:, a:b] = AK.to(self.dtype)
                self.ats[l]["AV"][:, a:b] = AV.to(self.dtype)
                self.ats[l]["AB"][:, a:b] = AB
                self.built[l] = b

    def _attend_rows(self, qg, t_abs, n):
        """exact attention for a block of queries (G,R,t,hd) at absolute positions t_abs, keys 0..n-1 -> (G,R,t,hd)"""
        hd = self.hd
        causal = torch.arange(n, device=self.dev)[None, :] <= t_abs[:, None]
        outs = []
        for g in range(self.G):
            L = torch.matmul(qg[g], self.K[g, :n].T).float() * (hd ** -0.5)
            Pm = torch.softmax(L.masked_fill(~causal[None], NEG), -1)
            outs.append(_pv(Pm.to(self.dtype), self.V[g, :n]))
        return torch.stack(outs, 0)

    def attend(self, q, k, v):
        """q (H,T,hd), k,v (G,T,hd) -> (H,T,hd)"""
        G, R, hd = self.G, self.R, self.hd
        T = q.shape[1]
        n0 = self.n
        if self.cfg.mode == "quant" and not self.force_exact:
            k, v = quant_g32(k, self.cfg.qbits), quant_g32(v, self.cfg.qbits)
        if self.cfg.mode == "noise":
            if not hasattr(self, "gen"):
                self.gen = torch.Generator(device=self.dev); self.gen.manual_seed(1000 + self.slot)
            nz = lambda x: (x.float() * (1 + self.cfg.noise_sd * torch.randn(x.shape, generator=self.gen, device=self.dev))).to(x.dtype)
            k, v = nz(k), nz(v)
        self.K[:, n0 : n0 + T] = k
        self.V[:, n0 : n0 + T] = v
        if self.cfg.mode in ("quest", "snapkv") and not self.force_exact and not self.read_exact:
            self.n = n0 + T
            return _attend_baseline(self, q.view(G, R, T, hd), n0, self.n)
        n = self.n = n0 + T
        qg = q.view(G, R, T, hd)
        t_abs = torch.arange(n0, n, device=self.dev)
        outs = []
        if self.cfg.mode in ("exact", "quant", "noise") or self.read_exact or self.force_exact:
            if self.ats is not None:  # exact reads, but aggregate blocks as they age (same schedule as converted reads)
                self.ensure_atoms(int(max(0, (n - self.cfg.W) // self.cfg.B)))
            if T > QBLOCK and n > 16384 and self.ats is None:  # long query chunks at long context: same exact attention, queries in blocks
                return torch.cat([self._attend_rows(qg[:, :, a:a + QBLOCK], t_abs[a:a + QBLOCK], n) for a in range(0, T, QBLOCK)], 2).view(G * R, T, hd)
            causal = torch.arange(n, device=self.dev)[None, :] <= t_abs[:, None]
            for g in range(G):
                L = torch.matmul(qg[g], self.K[g, :n].T).float() * (hd ** -0.5)
                if T > 1:
                    L = L.masked_fill(~causal[None], NEG)
                Pm = torch.softmax(L, -1)
                if self.ats is not None:
                    self.recv[g, :n] += Pm.sum((0, 1))
                outs.append(_pv(Pm.to(self.dtype), self.V[g, :n]))
            return torch.cat(outs, 0)
        cfg = self.cfg
        nb_need = int(max(0, (n - cfg.W) // cfg.B))
        assert nb_need * cfg.B <= n0 or nb_need <= self.built[0], "chunk larger than recent window"
        self.ensure_atoms(nb_need)
        if T == 1 and cfg.sparse_decode and not cfg.up and nb_need > 0:
            assert self.force_open is None, "force_open needs the dense path"
            return self.attend_sparse(qg[:, :, 0], n, nb_need)
        for g in range(G):
            ats = [{kk: vv[g] for kk, vv in a.items()} for a in self.ats]
            fo = dict(force=self.force_open, fstat=self.fstat) if self.force_open is not None else {}
            if self.olog is not None:
                o, Pr, info = blocksum_read(qg[g], self.K[g, :n], self.V[g, :n], ats, t_abs, cfg, cal=self.cal[g], want=True, **fo)
                O = info.get("O")
                self.olog.append((g, [] if O is None else [x.nonzero().flatten().tolist() for x in O[:, -1]]))
            else:
                o, Pr, O = blocksum_read(qg[g], self.K[g, :n], self.V[g, :n], ats, t_abs, cfg, cal=self.cal[g], **fo)
            if cfg.sticky:
                if g == 0: self.sticky_hist = [[]]
                self.sticky_hist[0].append(O[:, -1].any(0).nonzero().flatten() if O is not None else torch.zeros(0, dtype=torch.long, device=self.dev))
            self.recv[g, :n] += Pr.sum((0, 1))
            outs.append(o.to(self.dtype))
        return torch.cat(outs, 0)


QBLOCK = 256  # exact reads with more queries than this at long context are done in query blocks (driver job timeout)
PV_SPLIT = 0  # > 0: split the P.V sum over keys into equal parts of at most this many and add them in fp32 (reproducible;
              # bf16 matmuls on the card the paper used are not reproducible once the summed length reaches about 15,000). Set by the GGUF loader.


def _pv(P, V):
    n = V.shape[0]
    if not PV_SPLIT or n <= PV_SPLIT:
        return torch.matmul(P, V)
    k = -(-n // PV_SPLIT); step = -(-n // k)
    acc = None
    for a in range(0, n, step):
        y = torch.matmul(P[..., a:a + step], V[a:a + step]).float()
        acc = y if acc is None else acc + y
    return acc.to(V.dtype)


def quant_g32(x, bits):
    """Simulated KV quantisation: groups of 32 consecutive elements along head_dim, symmetric,
    scale d = absmax / (2^(bits-1) - 1) rounded to fp16 (as llama.cpp stores it), integers in [-qmax, qmax],
    dequantised straight back. Differences from llama.cpp: q8_0 is the same scheme (d = amax/127, fp16 d,
    round-to-nearest); llama.cpp's q4_0 instead uses d = (signed value of largest magnitude) / -8 and stores
    q + 8 in [0, 15], i.e. one extra level on one side; here 4-bit is the plain symmetric [-7, 7].
    The dequantised values are stored in the harness's bf16 buffers (bf16 rounding of q*d, relative error <= 2^-9)."""
    qmax = 2 ** (bits - 1) - 1
    sh = x.shape
    xg = x.float().reshape(*sh[:-1], sh[-1] // 32, 32)
    d = (xg.abs().amax(-1, keepdim=True) / qmax).half().float()
    q = torch.where(d > 0, torch.round(xg / torch.where(d > 0, d, torch.ones_like(d))).clamp(-qmax, qmax), torch.zeros_like(xg))
    return (q * d).reshape(sh).to(x.dtype)


def _attend_baseline(self, qg, n0, n):
    """Quest-style and SnapKV-style baselines, as masked dense simulations over the raw K/V (same harness as the converted read).
    Every query (prefill chunks and decode alike) reads at most `share * n` tokens, the recent window included:
      quest : pages of `page` tokens; per page and KV group, elementwise min / max of K; per query head the upper
              bound sum_d max(q_d*min_d, q_d*max_d) ranks the complete pages older than the recent window; the best
              pages that fit the budget are read exactly (Tang et al. 2024, query-aware, nothing is evicted).
      snapkv: token eviction. Kept = last W tokens + the tokens with the highest attention from the observation window
              (last `obs` queries of every chunk, summed over the group's heads, max-pooled over `pool` neighbours);
              after each chunk the kept set is cut back to the budget; evicted tokens never come back
              (Li et al. 2024, applied progressively since the document is streamed in chunks)."""
    cfg, G, R, hd = self.cfg, self.G, self.R, self.hd
    T = qg.shape[2]
    t_abs = torch.arange(n0, n, device=self.dev)
    pos = torch.arange(n, device=self.dev)
    causal = pos[None, :] <= t_abs[:, None]  # (T,n)
    recent = pos[None, :] > (t_abs[:, None] - cfg.W)  # last W tokens of each query (incl. itself)
    budget = max(cfg.W, int(cfg.share * n))
    outs = []
    if cfg.mode == "snapkv":
        self.keep[:, n0:n] = True
    for g in range(G):
        L = torch.matmul(qg[g], self.K[g, :n].T).float() * (hd ** -0.5)  # (R,T,n)
        if cfg.mode == "quest":
            P = cfg.page
            npg = max(0, (n0 - cfg.W) // P)  # complete pages entirely older than every query's recent window
            allow = (causal & (pos[None, :] >= npg * P))[None]  # everything after the last complete old page: >= W tokens
            npick = max(0, (budget - cfg.W) // P)
            if npg > 0 and npick > 0:
                Kp = self.K[g, : npg * P].float().view(npg, P, hd)
                kmin, kmax = Kp.amin(1), Kp.amax(1)
                qf = qg[g].float()
                U = qf.clamp(min=0) @ kmax.T + qf.clamp(max=0) @ kmin.T  # (R,T,npg) upper bound of q.k in the page
                if npick >= npg:
                    sel = torch.ones(R, T, npg, dtype=torch.bool, device=self.dev)
                else:
                    top = U.topk(npick, -1).indices
                    sel = torch.zeros(R, T, npg, dtype=torch.bool, device=self.dev).scatter_(2, top, True)
                tokm = torch.zeros(R, T, n, dtype=torch.bool, device=self.dev)
                tokm[..., : npg * P] = sel[..., None].expand(R, T, npg, P).reshape(R, T, npg * P)
                allow = allow | (tokm & causal[None])
        else:  # snapkv
            allow = causal[None] & (self.keep[g, :n][None, None] | recent[None])
        L = L.masked_fill(~allow, NEG)
        Pm = torch.softmax(L, -1)
        outs.append(_pv(Pm.to(self.dtype), self.V[g, :n]))
        if cfg.mode == "snapkv" and n > budget and self.snap_phase in ("stream", "once"):
            w = min(cfg.obs, T)
            sc = Pm[:, -w:].sum((0, 1))  # (n,) attention mass from the observation window
            sc = torch.nn.functional.max_pool1d(sc[None, None], cfg.pool, 1, cfg.pool // 2)[0, 0][:n]
            prot = pos >= n - cfg.W
            cand = self.keep[g, :n] & ~prot
            nkeep = budget - int(prot.sum())
            if int(cand.sum()) > nkeep:
                sc = sc.masked_fill(~cand, NEG)
                top = sc.topk(nkeep).indices
                newk = torch.zeros(n, dtype=torch.bool, device=self.dev)
                newk[top] = True
                self.keep[g, :n] = newk | prot
    if cfg.mode == "snapkv" and self.snap_phase == "once":
        self.snap_phase = "frozen"
    return torch.cat(outs, 0)


def _attend_sparse(self, q, n, nb):
    """q (G,R,hd): single query per head.  Gather-based read: atoms of all blocks + raw of top-k blocks + recent raw.
    Equivalent to blocksum_read for flat configs."""
    cfg, G, R, hd, B, m = self.cfg, self.G, self.R, self.hd, self.cfg.B, self.cfg.m
    scale = hd ** -0.5
    AK, AV, AB = self.ats[0]["AK"][:, :nb], self.ats[0]["AV"][:, :nb], self.ats[0]["AB"][:, :nb]
    tb = torch.tensor([[c[0][0], c[0][1]] for c in self.cal], device=self.dev)  # (G,2)
    LA = torch.bmm(q, AK.reshape(G, nb * m, hd).transpose(1, 2)).float() * (scale * tb[:, 0, None, None]) + (AB.reshape(G, 1, nb * m) + tb[:, 1, None, None])
    S = torch.logsumexp(LA.view(G, R, nb, m), -1)
    kk = min(cfg.k, nb)
    top = S.topk(kk, -1).indices  # (G,R,kk)
    if cfg.union:  # every head of the group reads the union of the group's opened blocks (same fetched rows)
        u = top.reshape(G, R * kk)
        if cfg.sticky:
            fresh = u
            if self.sticky_hist:  # pad every group's history to a common length with duplicates (masked below)
                hist = []
                for g in range(G):
                    hg = torch.cat([h[g] for h in self.sticky_hist])
                    hist.append(hg if hg.numel() else fresh[g, :1])
                L_ = max(h.numel() for h in hist)
                hist = torch.stack([torch.cat([h, h[:1].expand(L_ - h.numel())]) for h in hist])
                u = torch.cat([u, hist], 1)
            self.sticky_hist = (self.sticky_hist + [[fresh[g] for g in range(G)]])[-cfg.sticky:]
        u = u.sort(-1).values
        nu = u.shape[1]
        dup = torch.zeros_like(u, dtype=torch.bool)
        dup[:, 1:] = u[:, 1:] == u[:, :-1]
        nu = u.shape[1]
        top = u[:, None, :].expand(G, R, nu)
        dupm = dup[:, None, :, None].expand(G, R, nu, B).reshape(G, R, nu * B)
        ko = nu
        fetch_ix = u
    else:
        ko = kk
        dupm = None
        fetch_ix = top.reshape(G, R * kk)
    LA = LA.view(G, R, nb, m).scatter(2, top[..., None].expand(G, R, ko, m), NEG).view(G, R, nb * m)
    tix = (fetch_ix[..., None] * B + torch.arange(B, device=self.dev)).view(G, -1)  # token indices to fetch
    nf = tix.shape[1]
    if cfg.host_tier:
        ti = tix.cpu()
        Ko = torch.gather(self.Kh, 1, ti[..., None].expand(G, nf, hd)).to(self.dev)
        Vo = torch.gather(self.Vh, 1, ti[..., None].expand(G, nf, hd)).to(self.dev)
    else:
        Ko = torch.gather(self.K, 1, tix[..., None].expand(G, nf, hd))
        Vo = torch.gather(self.V, 1, tix[..., None].expand(G, nf, hd))
    if cfg.union:
        Lo = torch.bmm(q, Ko.transpose(1, 2)).float() * scale  # (G,R,R*kk*B)
        Lo = Lo.masked_fill(dupm, NEG)
    else:
        Lo = torch.bmm(Ko.view(G * R, kk * B, hd), q.reshape(G * R, hd, 1)).float().view(G, R, kk * B) * scale
    Krec, Vrec = self.K[:, nb * B : n], self.V[:, nb * B : n]
    Lrec = torch.bmm(q, Krec.transpose(1, 2)).float() * scale  # (G,R,nrec)
    nrec = n - nb * B
    no = Lo.shape[-1]
    Pf = torch.softmax(torch.cat([Lrec, Lo, LA], -1), -1)
    self.recv[:, nb * B : n] += Pf[..., :nrec].sum(1)
    Pc = Pf.to(self.dtype)
    out = torch.bmm(Pc[..., :nrec], Vrec)
    if cfg.union:
        out = out + torch.bmm(Pc[..., nrec : nrec + no], Vo)
    else:
        out = out + torch.bmm(Pc[..., nrec : nrec + no].reshape(G * R, 1, no), Vo.view(G * R, no, hd)).view(G, R, hd)
    out = out + torch.bmm(Pc[..., nrec + no :], AV.reshape(G, nb * m, hd))
    if self.track is not None:
        cur = [set(fetch_ix[g].tolist()) for g in range(G)]
        prev = self.track.get("prev")
        self.track["uniq"] = self.track.get("uniq", 0) + sum(len(c) for c in cur)
        self.track["slots"] = self.track.get("slots", 0) + G * R * kk
        if prev is not None:
            self.track["new"] = self.track.get("new", 0) + sum(len(c - p) for c, p in zip(cur, prev))
            self.track["steps"] = self.track.get("steps", 0) + 1
        self.track["prev"] = cur
    return out.view(G * R, 1, hd)


Store.attend_sparse = _attend_sparse


def make_store_fn(cfg):
    def f(slot, G, R, hd, nmax, device):
        return Store(slot, G, R, hd, nmax, device, cfg)

    return f
