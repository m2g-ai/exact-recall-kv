# SPDX-License-Identifier: Apache-2.0 AND MIT
"""Run a llama.cpp `qwen35` GGUF (Qwen3.5-27B / Qwen3.8-27B, Q4_K_M) inside the harness.

NOT RUN when this release tree was assembled (needs the model files and a GPU); it is the loader the 9B/27B rows
of the paper were measured with, copied with only its import paths changed. Needs the `gguf` Python package.

Model code and tokenizer come from the HF Qwen3.5-27B folder (same structure: checked from GGUF metadata and tensor
shapes). Weights come from the GGUF and stay K-quantised on the card:

* each Q4_K / Q5_K / Q6_K / Q8_0 tensor is unpacked on the CPU into its integer codes and its block scales, and kept on
  the card as packed codes (4 + 1 or 2 high bits per weight) plus the original fp16 super-block scales and the 6-bit /
  8-bit sub-block scales: Q4_K 4.625 bits per weight, Q5_K 5.625, Q6_K 6.56 (same sizes as in the GGUF), Q8_0 12.5 (its high nibble kept unpacked; only small tensors);
* QLinear.forward rebuilds the weight in fp32 exactly as ggml does (d * sc * q - dmin * m, or d * sc * (q - 32) for
  Q6_K), casts it to bf16 and runs one matmul; `check()` compares against gguf-py's numpy dequantisation.

Conversion that llama.cpp's converter applied and that is undone here (verified tensor by tensor against the HF bf16
weights of Qwen3.5-27B): RMSNorm weights are stored as 1 + w (except the gated norm of the linear-attention layers);
ssm_a = -exp(A_log); the 48 value heads of the linear-attention layers are reordered from "grouped" (HF: value head h
uses key head h // 3) to "tiled" (ggml: value head j uses key head j % 16), i.e. ggml head j = HF head (j % 16) * 3 + j // 16.
Row-wise permutations are applied to the packed rows; out_proj (permuted along its input) permutes its input instead.
"""
import os, sys, json, math, numpy as np, torch, torch.nn as nn
import gguf
from baselines import device as DV

QK = 256

# Third-party code: _scale_min and the bit unpacking in unpack() are adapted from gguf-py's numpy dequantisation
# (gguf/quants.py: Q4_K.get_scale_min, Q4_K/Q5_K/Q6_K.dequantize_blocks; https://github.com/ggml-org/llama.cpp,
# directory gguf-py), MIT License, Copyright (c) 2023 Georgi Gerganov; licence text in third_party/gguf-py-LICENSE.
# The rest of this file is ours (Apache-2.0).


def _scale_min(s):  # (nb, 12) uint8 -> sc, m (nb, 8)
    s = s.reshape(-1, 3, 4)
    d, m, md = s[:, 0], s[:, 1], s[:, 2]
    sc = np.concatenate([d & 0x3F, (md & 0x0F) | ((d >> 2) & 0x30)], -1)
    mn = np.concatenate([m & 0x3F, (md >> 4) | ((m >> 2) & 0x30)], -1)
    return sc, mn


def unpack(t):
    """GGUF tensor -> dict with integer codes q (rows, cols) uint8 and per-row block scales; numpy layout (out, in)."""
    rows = int(np.prod(t.shape[1:])); cols = int(t.shape[0])
    ty = t.tensor_type.name
    if ty in ("F32", "F16", "BF16"):
        return dict(kind="f", w=np.array(t.data, dtype=np.float32))  # gguf-py already gives numpy (reversed ggml) order
    b = np.asarray(t.data).view(np.uint8).reshape(rows, -1)
    if ty == "Q8_0":
        b = b.reshape(rows, cols // 32, 34)
        return dict(kind=ty, q=(b[..., 2:].view(np.int8).astype(np.int16) + 128).astype(np.uint8).reshape(rows, cols),
                    d=b[..., :2].copy().view(np.float16)[..., 0])
    nb = cols // QK
    b = b.reshape(rows, nb, -1)
    if ty in ("Q4_K", "Q5_K"):
        d = b[..., 0:2].copy().view(np.float16)[..., 0]; dmin = b[..., 2:4].copy().view(np.float16)[..., 0]
        sc, mn = _scale_min(b[..., 4:16].reshape(-1, 12))
        if ty == "Q4_K":
            qs = b[..., 16:16 + 128].reshape(rows, nb, 4, 1, 32)
            q = ((qs >> np.array([0, 4], np.uint8).reshape(1, 1, 1, 2, 1)) & 15).reshape(rows, nb, 256)
        else:
            qh = b[..., 16:48].reshape(rows, nb, 1, 32); qs = b[..., 48:176].reshape(rows, nb, 4, 1, 32)
            ql = ((qs >> np.array([0, 4], np.uint8).reshape(1, 1, 1, 2, 1)) & 15).reshape(rows, nb, 8, 32)
            hb = ((qh >> np.arange(8, dtype=np.uint8).reshape(1, 1, 8, 1)) & 1).reshape(rows, nb, 8, 32)
            q = (ql | (hb << 4)).reshape(rows, nb, 256)
        return dict(kind=ty, q=q.reshape(rows, cols).astype(np.uint8), d=d, dmin=dmin,
                    sc=sc.reshape(rows, nb * 8), m=mn.reshape(rows, nb * 8))
    if ty == "Q6_K":
        ql = b[..., 0:128].reshape(rows, nb, 2, 1, 64); qh = b[..., 128:192].reshape(rows, nb, 2, 1, 32)
        sc = b[..., 192:208].view(np.int8); d = b[..., 208:210].copy().view(np.float16)[..., 0]
        ql = ((ql >> np.array([0, 4], np.uint8).reshape(1, 1, 1, 2, 1)) & 15).reshape(rows, nb, 2, 4, 32)
        qh = ((qh >> np.array([0, 2, 4, 6], np.uint8).reshape(1, 1, 1, 4, 1)) & 3).reshape(rows, nb, 2, 4, 32)
        q = (ql | (qh << 4)).reshape(rows, cols)
        return dict(kind=ty, q=q.astype(np.uint8), d=d, sc=sc.reshape(rows, nb * 16))
    raise NotImplementedError(ty)


def take_rows(u, idx):
    return {k: (v[idx] if isinstance(v, np.ndarray) and v.ndim >= 1 and k != "kind" else v) for k, v in u.items()}


FUSED = os.environ.get("ERKV_GGUF_FUSED", "1") == "1"
KSPLIT = int(os.environ.get("ERKV_GGUF_KSPLIT", "8192"))  # 0 = off


def _deq_math(kind, lo, hi, d, dmin, sc, m, dtype):
    n = lo.shape[0]
    q = torch.stack([lo & 15, lo >> 4], -1).reshape(n, -1).to(torch.int16)
    if kind == "Q5_K":
        q = q | (((hi[..., None] >> torch.arange(8, device=hi.device, dtype=torch.uint8)) & 1).reshape(n, -1).to(torch.int16) << 4)
    elif kind == "Q6_K":
        q = q | (((hi[..., None] >> (2 * torch.arange(4, device=hi.device, dtype=torch.uint8))) & 3).reshape(n, -1).to(torch.int16) << 4)
    elif kind == "Q8_0":
        q = q | (hi.to(torch.int16) << 4)
    q = q.float(); k = q.shape[1]
    if kind in ("Q4_K", "Q5_K"):
        q = q.view(n, -1, 8, 32)
        w = (d.float()[..., None] * sc.float().view(n, -1, 8))[..., None] * q - (dmin.float()[..., None] * m.float().view(n, -1, 8))[..., None]
    elif kind == "Q6_K":
        q = q.view(n, -1, 16, 16) - 32
        w = (d.float()[..., None] * sc.float().view(n, -1, 16))[..., None] * q
    else:
        w = d.float()[..., None] * (q.view(n, -1, 32) - 128)
    return w.reshape(n, k).to(dtype)


import torch._dynamo
torch._dynamo.config.cache_size_limit = 512
torch._dynamo.config.accumulated_cache_size_limit = 4096
_deq_fused = torch.compile(_deq_math, dynamic=False)


class QLinear(nn.Module):
    """weight kept as packed K-quant codes; rebuilt in bf16 on every call (row chunks for the 248K-row output head)."""

    def __init__(self, u, device, colperm=None, chunk_rows=4096):
        super().__init__()
        self.kind = u["kind"]
        q = u["q"]; self.out_features, self.in_features = q.shape
        T = lambda a, dt=None: torch.from_numpy(np.ascontiguousarray(a)).to(device)
        lo = q & 15
        self.lo = T((lo[:, 0::2] | (lo[:, 1::2] << 4)).astype(np.uint8))  # 2 codes per byte
        hi = q >> 4
        if self.kind == "Q5_K":  # 1 high bit, 8 per byte
            hb = hi.reshape(q.shape[0], -1, 8).astype(np.uint8)
            self.hi = T((hb << np.arange(8, dtype=np.uint8)).sum(-1).astype(np.uint8))
        elif self.kind == "Q6_K":  # 2 high bits, 4 per byte
            hb = hi.reshape(q.shape[0], -1, 4).astype(np.uint8)
            self.hi = T((hb << (2 * np.arange(4, dtype=np.uint8))).sum(-1).astype(np.uint8))
        elif self.kind == "Q8_0":
            self.hi = T(hi.astype(np.uint8))  # 4 high bits (8-bit codes), kept unpacked: one small tensor
        else:
            self.hi = None
        self.d = T(u["d"]); self.dmin = T(u["dmin"]) if "dmin" in u else None
        self.sc = T(u["sc"]) if "sc" in u else None; self.m = T(u["m"]) if "m" in u else None
        self.colperm = None if colperm is None else torch.as_tensor(colperm, device=device)
        self.chunk_rows = chunk_rows
        self.weight = None  # HF code sometimes reads .weight.dtype / .device
        self._dt = torch.bfloat16

    def codes(self, ix):
        lo = self.lo[ix]; n = lo.shape[0]
        q = torch.stack([lo & 15, lo >> 4], -1).reshape(n, -1).to(torch.int16)
        if self.kind == "Q5_K":
            h = self.hi[ix]
            q = q | (((h[..., None] >> torch.arange(8, device=h.device, dtype=torch.uint8)) & 1).reshape(n, -1).to(torch.int16) << 4)
        elif self.kind == "Q6_K":
            h = self.hi[ix]
            q = q | (((h[..., None] >> (2 * torch.arange(4, device=h.device, dtype=torch.uint8))) & 3).reshape(n, -1).to(torch.int16) << 4)
        elif self.kind == "Q8_0":
            q = q | (self.hi[ix].to(torch.int16) << 4)
        return q

    def deq(self, r0=0, r1=None, dtype=torch.float32, ix=None):
        """rows r0:r1 (or the rows listed in ix) in the given dtype, computed in fp32 as ggml does"""
        if ix is None:
            ix = slice(r0, self.out_features if r1 is None else r1)
            if FUSED:  # same arithmetic, one fused kernel (torch.compile); checked bit-identical to the eager path
                g = lambda t: None if t is None else t[ix]
                return _deq_fused(self.kind, self.lo[ix], g(self.hi), self.d[ix], g(self.dmin), g(self.sc), g(self.m), dtype)
        return self.deq_eager(ix, dtype)

    def deq_eager(self, ix, dtype):
        q = self.codes(ix).float(); n = q.shape[0]
        if self.kind in ("Q4_K", "Q5_K"):
            q = q.view(n, -1, 8, 32)
            d = self.d[ix].float()[..., None]; dm = self.dmin[ix].float()[..., None]
            sc = self.sc[ix].float().view(n, -1, 8); m = self.m[ix].float().view(n, -1, 8)
            w = (d * sc)[..., None] * q - (dm * m)[..., None]
        elif self.kind == "Q6_K":
            q = q.view(n, -1, 16, 16) - 32
            w = (self.d[ix].float()[..., None] * self.sc[ix].float().view(n, -1, 16))[..., None] * q
        else:  # Q8_0
            w = self.d[ix].float()[..., None] * (q.view(n, -1, 32) - 128)
        return w.reshape(n, self.in_features).to(dtype)

    def _lin(self, x, w):
        # bf16 matmuls on the card the paper used are not reproducible run to run once the summed length reaches about 15,000
        # (FFN down projection: 17,408). Split such sums into equal parts below 8,192 and add the parts in fp32.
        K = self.in_features
        if not KSPLIT or K <= KSPLIT:
            return torch.nn.functional.linear(x, w)
        n = -(-K // KSPLIT); step = -(-K // n)
        acc = None
        for a in range(0, K, step):
            y = torch.nn.functional.linear(x[..., a:a + step], w[:, a:a + step]).float()
            acc = y if acc is None else acc + y
        return acc.to(x.dtype)

    def forward(self, x):
        if self.colperm is not None:
            x = x[..., self.colperm]
        if self.out_features <= self.chunk_rows:
            return self._lin(x, self.deq(dtype=x.dtype))
        return torch.cat([self._lin(x, self.deq(r, min(r + self.chunk_rows, self.out_features), x.dtype))
                          for r in range(0, self.out_features, self.chunk_rows)], -1)


class QEmbedding(nn.Module):
    def __init__(self, ql):
        super().__init__(); self.ql = ql

    def forward(self, ids):
        return self.ql.deq(ix=ids.reshape(-1), dtype=torch.bfloat16).view(*ids.shape, -1)


def load_gguf_model(gguf_path, hf_dir, device="cpu", skip_mtp=True, log=print):
    """Build the HF Qwen3.5 text model from hf_dir's config with empty weights and fill it from the GGUF."""
    from transformers import AutoConfig, AutoTokenizer, AutoModelForImageTextToText
    from accelerate import init_empty_weights
    tok = AutoTokenizer.from_pretrained(hf_dir)
    cfg = AutoConfig.from_pretrained(hf_dir)
    with init_empty_weights():
        model = AutoModelForImageTextToText.from_config(cfg, dtype=torch.bfloat16)
    model.model.visual = None
    tc = cfg.text_config
    r = gguf.GGUFReader(gguf_path)
    md = {k: f.contents() for k, f in r.fields.items() if k.startswith("qwen35.")}
    assert md["qwen35.embedding_length"] == tc.hidden_size and md["qwen35.attention.head_count"] == tc.num_attention_heads
    assert md["qwen35.attention.head_count_kv"] == tc.num_key_value_heads and md["qwen35.feed_forward_length"] == tc.intermediate_size
    assert md["qwen35.block_count"] in (tc.num_hidden_layers, tc.num_hidden_layers + 1) and md["qwen35.full_attention_interval"] == tc.full_attention_interval
    assert md["qwen35.ssm.group_count"] == tc.linear_num_key_heads and md["qwen35.ssm.time_step_rank"] == tc.linear_num_value_heads
    assert md["qwen35.ssm.state_size"] == tc.linear_key_head_dim and md["qwen35.rope.freq_base"] == tc.rope_parameters["rope_theta"]
    assert list(md["qwen35.rope.dimension_sections"])[:3] == list(tc.rope_parameters["mrope_section"])
    T = {t.name: t for t in r.tensors}
    nk, nv, dk, dv = tc.linear_num_key_heads, tc.linear_num_value_heads, tc.linear_key_head_dim, tc.linear_value_head_dim
    g2h = np.array([(j % nk) * (nv // nk) + j // nk for j in range(nv)])  # ggml v head j = HF v head g2h[j]
    h2g = np.argsort(g2h)  # HF head h = ggml head h2g[h]
    vrows = lambda hd: (h2g[:, None] * hd + np.arange(hd)).reshape(-1)  # HF row order taken from ggml rows
    lm = model.model.language_model
    nbytes = 0
    import os, time
    _load_ec, _t_load = os.environ.get("ERKV_LOAD_EMPTY_CACHE") == "1", time.time()

    def setp(mod, name, arr, dtype=torch.bfloat16):
        setattr(mod, name, nn.Parameter(torch.from_numpy(np.ascontiguousarray(arr)).to(device=device, dtype=dtype), requires_grad=False))

    def q(name, rows=None, colperm=None):
        nonlocal nbytes
        u = unpack(T[name])
        if rows is not None:
            u = take_rows(u, rows)
        ql = QLinear(u, device, colperm=colperm)
        nbytes += sum(t.numel() * t.element_size() for t in (ql.lo, ql.hi, ql.d, ql.dmin, ql.sc, ql.m) if t is not None)
        return ql

    def f32(name):  # small tensors: F32 in the 27B files; the 9B file stores ssm_alpha/ssm_beta as Q8_0
        u = unpack(T[name])
        if "w" in u:
            return u["w"]
        from gguf.quants import dequantize
        return dequantize(T[name].data, T[name].tensor_type).astype(np.float32)
    lm.embed_tokens = QEmbedding(q("token_embd.weight"))
    model.lm_head = q("output.weight") if "output.weight" in T else lm.embed_tokens.ql  # tied embeddings (Qwen3.5-4B file)
    setp(lm.norm, "weight", f32("output_norm.weight") - 1)
    for i, L in enumerate(lm.layers):
        p = f"blk.{i}."
        setp(L.input_layernorm, "weight", f32(p + "attn_norm.weight") - 1)
        setp(L.post_attention_layernorm, "weight", f32(p + "post_attention_norm.weight") - 1)
        L.mlp.gate_proj = q(p + "ffn_gate.weight"); L.mlp.up_proj = q(p + "ffn_up.weight"); L.mlp.down_proj = q(p + "ffn_down.weight")
        if hasattr(L, "self_attn"):
            A = L.self_attn
            A.q_proj = q(p + "attn_q.weight"); A.k_proj = q(p + "attn_k.weight"); A.v_proj = q(p + "attn_v.weight")
            A.o_proj = q(p + "attn_output.weight")
            setp(A.q_norm, "weight", f32(p + "attn_q_norm.weight") - 1); setp(A.k_norm, "weight", f32(p + "attn_k_norm.weight") - 1)
        else:
            G = L.linear_attn
            nqk = 2 * nk * dk
            G.in_proj_qkv = q(p + "attn_qkv.weight", rows=np.concatenate([np.arange(nqk), nqk + vrows(dv)]))
            G.in_proj_z = q(p + "attn_gate.weight", rows=vrows(dv))
            G.out_proj = q(p + "ssm_out.weight", colperm=torch.as_tensor(np.argsort(vrows(dv))))
            setp(G.in_proj_a, "weight", f32(p + "ssm_alpha.weight")[h2g]); setp(G.in_proj_b, "weight", f32(p + "ssm_beta.weight")[h2g])
            conv = f32(p + "ssm_conv1d.weight")  # (channels, kernel)
            conv = conv[np.concatenate([np.arange(nqk), nqk + vrows(dv)])]
            setp(G.conv1d, "weight", conv[:, None, :])
            setp(G, "A_log", np.log(-f32(p + "ssm_a").reshape(-1)[h2g]), torch.float32)
            setp(G, "dt_bias", f32(p + "ssm_dt.bias").reshape(-1)[h2g])
            setp(G.norm, "weight", f32(p + "ssm_norm.weight").reshape(-1))
        if _load_ec:
            DV.empty_cache(device)  # ERKV_LOAD_EMPTY_CACHE=1: hand back the unpacking temporaries (memory only; same weights)
        if i % 8 == 7:
            log(f"  loaded block {i}, packed weights so far {nbytes / 2**30:.2f} GiB ({time.time() - _t_load:.0f} s)")
    # anything left on the meta device (buffers such as rotary inv_freq) is rebuilt from config
    lm.rotary_emb = type(lm.rotary_emb)(config=tc).to(device)
    left = [n for n, t in list(model.named_parameters()) + list(model.named_buffers()) if t.device.type == "meta"]
    assert not left, left[:10]
    model.eval()
    model.packed_bytes = nbytes
    import baselines.store as _S
    _S.PV_SPLIT = 4096  # reproducible (8192 was not enough for this shape: checked at 20K tokens) attention reads for the GGUF models; together with KSPLIT the forward pass is bit-reproducible
    return tok, model
