# SPDX-License-Identifier: Apache-2.0
"""Harness: run a Hugging Face Qwen3.5 (hybrid), Qwen3-VL or Llama-3.1 (pure attention) text model with a swappable
KV source for the full-attention layers. Linear-attention (GatedDeltaNet) layers keep their own constant-size state
and are not compressed."""
import torch, math, time, copy
from transformers import AutoTokenizer, AutoModelForImageTextToText
from baselines import device as DV

DEV = DV.resolve()  # default device; scripts pass --device explicitly
torch.set_grad_enabled(False)


class LinCache:
    """Minimal duck-typed cache for GatedDeltaNet layers (conv state + recurrent state)."""

    def __init__(self):
        self.conv = {}
        self.rec = {}

    def get_recurrent_state(self, layer_idx, state_idx=0):
        return self.rec.get(layer_idx)

    def update_recurrent_state(self, st, layer_idx, state_idx=0, **kw):
        if not isinstance(st, torch.Tensor):
            st = st[-1]
        self.rec[layer_idx] = st
        return st

    def get_recurrent_states_to_keep(self, layer_idx=None):
        return 0

    def get_conv_state(self, layer_idx, state_idx=0):
        return self.conv.get(layer_idx)

    def is_recording_past(self, layer_idx):
        return False

    def increase_count(self, layer_idx, state_idx=0):
        pass

    def update_conv_state(self, x, layer_idx, state_idx=0, conv_kernel_size=None, **kw):
        prev = self.conv.get(layer_idx)
        if prev is None:
            full = x
            if full.shape[-1] < conv_kernel_size:
                full = torch.nn.functional.pad(full, (conv_kernel_size - full.shape[-1], 0))
        else:
            full = torch.cat([prev, x], dim=-1)
        self.conv[layer_idx] = full[..., -conv_kernel_size:].clone()
        return full

    def snapshot(self):
        c = LinCache()
        c.conv = {k: v.clone() for k, v in self.conv.items()}
        c.rec = {k: v.clone() for k, v in self.rec.items()}
        return c


def load_model(path, device=DEV, dtype=torch.bfloat16):
    if path.endswith(".gguf"):
        from baselines.gguf_load import load_gguf_model
        from baselines.configs import GGUF_HF_DIR, GGUF_HF_DIRS
        return load_gguf_model(path, GGUF_HF_DIRS.get(path, GGUF_HF_DIR), device=device)
    tok = AutoTokenizer.from_pretrained(path)
    import json as _json, os as _os
    arch = (_json.load(open(_os.path.join(path, "config.json"))).get("architectures") or [""])[0]
    if arch.endswith("ForCausalLM"):  # plain text models (Llama-3.1, Qwen3): no language_model wrapper
        from transformers import AutoModelForCausalLM
        model = AutoModelForCausalLM.from_pretrained(path, dtype=dtype)
    else:
        model = AutoModelForImageTextToText.from_pretrained(path, dtype=dtype)
    model.eval()
    if hasattr(model.model, "visual"):
        model.model.visual = None  # text path only
    model.to(device)
    return tok, model


def safe_chunk(pos, chunk):
    """Beyond ~100K context a 256-query chunk made single GPU kernels long enough to trip the driver's job timeout on
    the card the paper used; keep queries x context under ~12M per kernel. Kept on every device: the chunk size is
    part of the protocol (it decides what the SnapKV observation window and the page selection see)."""
    if pos < 48000:
        return chunk
    return max(32, min(chunk, (int(12e6 // (pos + chunk)) // 32) * 32))


import os as _os_pf
_PF_EC = int(_os_pf.environ.get("ERKV_PREFILL_EMPTY_CACHE", "0") or 0)


class Runner:
    def __init__(self, model, tok, device=DEV, dtype=None):
        """dtype: dtype of the KV buffers (default bf16, as in the paper; pass torch.float32 for a CPU check)."""
        self.model, self.tok, self.device = model, tok, device
        if dtype is not None:
            from baselines import store as _S
            _S.DTYPE = dtype
        self.lm = getattr(model.model, "language_model", model.model)
        self.head = model.lm_head
        self.layers = self.lm.layers
        self.attn_idx = [i for i, l in enumerate(self.layers) if hasattr(l, "self_attn")]
        self.hybrid = len(self.attn_idx) != len(self.layers)
        a = self.layers[self.attn_idx[0]].self_attn
        self.hd = a.head_dim
        self.nh = a.o_proj.in_features // self.hd
        self.G = a.k_proj.out_features // self.hd
        self.gated = a.q_proj.out_features == 2 * self.nh * self.hd
        self.stores = None
        self.lin = None
        self.pos = 0
        self.capq = None
        self._orig = {}
        for slot, i in enumerate(self.attn_idx):
            attn = self.layers[i].self_attn
            self._orig[i] = attn.forward
            attn.forward = self._make_fwd(slot, attn)

    def unpatch(self):
        for i, f in self._orig.items():
            self.layers[i].self_attn.forward = f

    def _make_fwd(self, slot, attn):
        from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb
        hd, runner = self.hd, self

        def fwd(hidden_states, position_embeddings=None, **kw):
            _, T, _ = hidden_states.shape
            if runner.gated:
                q, gate = torch.chunk(attn.q_proj(hidden_states).view(1, T, -1, hd * 2), 2, dim=-1)
                gate = gate.reshape(1, T, -1)
            else:
                q = attn.q_proj(hidden_states)
            qn = getattr(attn, "q_norm", None) or (lambda x: x)  # Llama has no q/k norm
            kn = getattr(attn, "k_norm", None) or (lambda x: x)
            q = qn(q.reshape(1, T, -1, hd)).transpose(1, 2)
            k = kn(attn.k_proj(hidden_states).view(1, T, -1, hd)).transpose(1, 2)
            v = attn.v_proj(hidden_states).view(1, T, -1, hd).transpose(1, 2)
            cos, sin = position_embeddings
            q, k = apply_rotary_pos_emb(q, k, cos, sin)
            if runner.capq is not None:
                runner.capq[slot].append(q[0].cpu())
            out = runner.stores[slot].attend(q[0], k[0], v[0])  # (H,T,hd)
            out = out.transpose(0, 1).reshape(1, T, -1).to(hidden_states.dtype)
            if runner.gated:
                out = out * torch.sigmoid(gate)
            return attn.o_proj(out), None

        return fwd

    def reset(self, make_store, nmax):
        """make_store(slot, G, R, hd, nmax, device) -> store object with .attend(q,k,v)"""
        self.stores = []; self.lin = None  # free the old KV cache first: at 64K on the 27B model old + new does not fit on the card
        self.stores = [make_store(s, self.G, self.nh // self.G, self.hd, nmax, self.device) for s in range(len(self.attn_idx))]
        self.lin = LinCache()
        self.pos = 0

    def snapshot(self):
        return dict(stores=[s.snapshot() for s in self.stores], lin=self.lin.snapshot(), pos=self.pos)

    def restore(self, snap):
        for s, ss in zip(self.stores, snap["stores"]):
            s.restore(ss)
        self.lin = snap["lin"].snapshot()
        self.pos = snap["pos"]

    @torch.no_grad()
    def forward(self, ids):
        """ids: LongTensor (T,) on device. Returns final hidden (T,H)."""
        T = ids.shape[0]
        x = self.lm.embed_tokens(ids[None])
        pid = torch.arange(self.pos, self.pos + T, device=self.device)[None]
        pe = self.lm.rotary_emb(x, pid)
        for i, layer in enumerate(self.layers):
            if self.hybrid:
                x = layer(x, position_embeddings=pe, attention_mask=None, cache=self.lin)
            else:
                x = layer(x, position_embeddings=pe, attention_mask=None)
                if isinstance(x, tuple):
                    x = x[0]
        x = self.lm.norm(x)
        self.pos += T
        return x[0]

    @torch.no_grad()
    def prefill(self, ids, chunk=256, want_logits_from=None):
        """Feed ids in chunks. Returns logits (float32, cpu) for positions >= want_logits_from (or last-token logits)."""
        outs = []
        last = None
        s = 0
        while s < ids.shape[0]:
            c = safe_chunk(self.pos, chunk)
            h = self.forward(ids[s : s + c])
            if want_logits_from is not None:
                lo = max(want_logits_from - s, 0)
                if lo < h.shape[0]:
                    outs.append(self.head(h[lo:]).float().cpu())
            last = h[-1]
            s += c
            # ERKV_PREFILL_EMPTY_CACHE=k: hand the allocator's cached blocks back every k chunks (memory only; same results).
            # The attention temporaries grow with the context, so each chunk asks for new block sizes; kept cached they reach
            # ~90 GiB reserved on a 24 GB card and the driver moves memory to host RAM (27B at 64K).
            if _PF_EC and (s // chunk) % _PF_EC == 0:
                DV.empty_cache(self.device)
        if want_logits_from is not None:
            return torch.cat(outs) if outs else None
        return self.head(last[None]).float()[0]

    @torch.no_grad()
    def generate(self, last_logits, max_new, eos_ids):
        out = []
        lg = last_logits
        for _ in range(max_new):
            t = int(lg.argmax())
            if t in eos_ids:
                break
            out.append(t)
            h = self.forward(torch.tensor([t], device=self.device))
            lg = self.head(h[-1:]).float()[0]
        return out
