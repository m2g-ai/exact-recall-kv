# SPDX-License-Identifier: Apache-2.0
"""Named settings (what each result file's suffix means) and where the models are looked up.

Models are looked up under ERKV_MODEL_DIR (default: ./models); `--model` also accepts a path to any local Hugging
Face model folder. The folder names below are the public checkpoints listed in REPRODUCE.md; nothing is downloaded
by this code."""
import json, os, dataclasses
from baselines.store import KVCfg, level_sizes
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.environ.get("ERKV_MODEL_DIR", os.path.join(ROOT, "models"))
_m = lambda *p: os.path.join(MODEL_DIR, *p)
MODELS = {"q35": _m("Qwen3.5-4B"), "q3vl": _m("Qwen3-VL-4B-Instruct"),
          # GGUF Q4_K_M weights run inside the harness (baselines/gguf_load.py); model code + tokenizer from the matching HF folder
          "q35g": _m("Qwen3.5-27B-GGUF", "Qwen3.5-27B-Q4_K_M.gguf"),
          "q38g": _m("Qwen3.8-27B-GGUF", "Qwen3.8-27B-Q4_K_M.gguf"),
          "q359g": _m("Qwen3.5-9B-GGUF", "Qwen3.5-9B-Q4_K_M.gguf"),
          "llama31": _m("Llama-3.1-8B-Instruct"),  # HF bf16, pure attention
          "q352": _m("Qwen3.5-2B"),
          "q35q4g": _m("Qwen3.5-4B-GGUF", "Qwen3.5-4B-Q4_K_M.gguf")}  # weight-precision control for the size series
GGUF_HF_DIR = _m("Qwen3.5-27B")
GGUF_HF_DIRS = {MODELS["q359g"]: _m("Qwen3.5-9B"), MODELS["q35q4g"]: _m("Qwen3.5-4B")}  # default for the others: GGUF_HF_DIR
NO_THINK_SUFFIX_MODELS = ("q35", "q35g", "q38g", "q359g", "q352", "q35q4g")  # prompts end with an empty <think></think> block


def model_path(name):
    """a key of MODELS, or a path to a local model folder / .gguf file"""
    return MODELS[name] if name in MODELS else name


P = lambda **kw: KVCfg(mode="blocksum", **kw)
REG = {
    "exact": KVCfg(),
    # flat, leaf atoms only
    "m32k4": P(m=32, k=4, W=256),
    "m16k4": P(m=16, k=4, W=256),
    "m8k4": P(m=8, k=4, W=256),
    "m4k4": P(m=4, k=4, W=256),
    "m4k1": P(m=4, k=1, W=256),
    "m4k0": P(m=4, k=0, W=256),
    "m4k16": P(m=4, k=16, W=256),
    "m2k4": P(m=2, k=4, W=256),
    "m8k16": P(m=8, k=16, W=256),
    "m2k16": P(m=2, k=16, W=256),
    "m4k4o": P(m=4, k=4, W=256, oracle_route=True),
    "m4k16o": P(m=4, k=16, W=256, oracle_route=True),
    # binary fan-out tree, 4 atoms per node, beam 1 / beam 4
    "tree_k1": P(m=4, k=1, W=256, up=((2, 4, 1), (2, 4, 1), (2, 4, 1))),
    "tree_k4": P(m=4, k=4, W=256, up=((2, 4, 4), (2, 4, 4), (2, 4, 4))),
}
# baselines: KV quantisation, Quest-style page selection, SnapKV-style eviction
REG.update({
    "q8g32": KVCfg(mode="quant", qbits=8), "q4g32": KVCfg(mode="quant", qbits=4),
    "quest22": KVCfg(mode="quest", share=0.22, page=64, W=256), "quest10": KVCfg(mode="quest", share=0.10, page=64, W=256),
    "snap22": KVCfg(mode="snapkv", share=0.22, W=256), "snap10": KVCfg(mode="snapkv", share=0.10, W=256),
    "noise006": KVCfg(mode="noise", noise_sd=0.006),
    "exact_rerun": KVCfg(label="exact_rerun"),  # noise check: the exact model run a second time  # control: random perturbation about as large as q8g32's rounding
})
for _n, _c in list(REG.items()):
    if _c.mode in ("quant", "quest", "snapkv", "noise"):
        REG[_n] = dataclasses.replace(_c, label=_n)
# hybrid-by-length: big exact window
for w in (4096, 8192, 16384, 32768, 65536):
    for base in ("m4k4", "m4k16", "m8k16", "m16k4", "m2k16"):
        REG[f"{base}_W{w//1024}k"] = dataclasses.replace(REG[base], W=w)


def get_cfg(name, model="q35", calibrated=True):
    """Block-summary settings are spelled B<block>m<summaries per block>k<blocks opened>W<exact recent window>, then
    a<alpha> (attention-weighted summaries), u (a block opened by one head of a KV group is read by all its heads),
    s<n> (opened blocks stay opened n steps). '@3' converts only attention-layer slot 3; '~q8' stores summaries as int8.
    Suffixes '+cal', '+tau', '+beta', '+e2e' and the 'wh' flag load calibration files that are NOT part of this
    release (no reported result uses them)."""
    name0 = name
    only = None
    q8 = name.endswith("~q8")
    name = name[:-3] if q8 else name
    if "@" in name:
        name, _, o = name.partition("@"); only = tuple(int(x) for x in o.split("."))
    base, _, cal = name.partition("+")
    if base not in REG:
        import re
        mo = re.fullmatch(r"B(\d+)m(\d+)k(\d+)W(\d+)(a[\d.]+)?(wh)?(c)?(u)?(q)?(s\d+)?", base)
        assert mo, base
        REG[base] = P(B=int(mo[1]), m=int(mo[2]), k=int(mo[3]), W=int(mo[4]), imp_alpha=float(mo[5][1:]) if mo[5] else 0.0,
                      cluster="contig" if mo[7] else "kmeans", union=bool(mo[8]), atom_q8=bool(mo[9]), sticky=int(mo[10][1:]) if mo[10] else 0)
        if mo[6]:
            import torch
            REG[base].whiten = torch.load(f"{ROOT}/calib/{model}_whiten.pt")
    cfg = dataclasses.replace(REG[base], label=name0, only=only, atom_q8=q8 or REG[base].atom_q8)
    if cal and calibrated:
        # calibration is shared across W variants of the same atom config
        cbase = base.split("_W")[0]
        suffix = {"cal": "", "tau": "_tau", "beta": "_beta", "e2e": "_e2e"}[cal]
        import re as _re
        cbase = _re.sub(r"W\d+", "W256", cbase)  # calibration measured at W=256, shared across window sizes
        d = json.load(open(f"{ROOT}/calib/{model}_{cbase}{suffix}.json"))
        cfg.calib = {int(k): [[tuple(x) for x in g] for g in v] for k, v in d["calib"].items()}
    return cfg


def kv_bytes(cfg, n, n_layers, G, hd, nh, bytes_per=2):
    """Analytic memory accounting for a context of n tokens (our accounting):
    resident = recent raw window + all atom levels + worst-case working set of opened raw blocks;
    tier = raw K/V of every aggregated token (must exist somewhere for exact read-back)."""
    tok = 2 * hd * G * bytes_per  # K+V bytes per token per layer
    full = n * tok * n_layers
    if cfg.mode == "exact":
        return dict(full=full, resident=full, resident_noopen=full, tier=0, total=full)
    nb = max(0, (n - cfg.W) // cfg.B)
    raw_recent = n - nb * cfg.B
    atom = (2 * hd * bytes_per + 4) * G  # key+value+log weight, per atom index (all groups)
    sizes = level_sizes(cfg); ms = [cfg.m] + [u[1] for u in cfg.up]
    atoms = sum((nb // s) * m for s, m in zip(sizes, ms))
    opened = min(nb, cfg.k * nh) * cfg.B * (2 * hd * bytes_per)  # per query head: k blocks of ONE kv head
    res0 = (raw_recent * tok + atoms * atom) * n_layers
    res = res0 + opened * n_layers
    tier = nb * cfg.B * tok * n_layers
    return dict(full=full, resident=res, resident_noopen=res0, tier=tier, total=res + tier)
