# SPDX-License-Identifier: Apache-2.0
"""Device selection and the few device-specific calls the harness needs (cache release, peak memory).

Device names: "cuda", "cuda:1", "mps", "xpu", "cpu". ERKV_DEVICE or --device picks one; "auto" takes the first of
cuda, xpu, mps that torch reports as available, else cpu.
The numbers in the paper were measured on xpu (Intel Arc Pro B60, bf16). Only the cpu path was exercised when this
release tree was assembled; cuda and mps are selectable but were not run (see REPRODUCE.md)."""
import os
import torch


def _avail(kind):
    if kind == "cuda":
        return torch.cuda.is_available()
    if kind == "xpu":
        return hasattr(torch, "xpu") and torch.xpu.is_available()
    if kind == "mps":
        return hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
    return kind == "cpu"


def resolve(name=None):
    name = name or os.environ.get("ERKV_DEVICE") or "auto"
    if name == "auto":
        for k in ("cuda", "xpu", "mps"):
            if _avail(k):
                return k
        return "cpu"
    if not _avail(name.split(":")[0]):
        raise RuntimeError(f"device {name!r} is not available in this torch build")
    return name


def _mod(device):
    kind = str(device).split(":")[0]
    return {"cuda": torch.cuda, "xpu": getattr(torch, "xpu", None), "mps": getattr(torch, "mps", None)}.get(kind)


def empty_cache(device):
    m = _mod(device)
    if m is not None and hasattr(m, "empty_cache"):
        m.empty_cache()


def reset_peak(device):
    m = _mod(device)
    if m is not None and hasattr(m, "reset_peak_memory_stats"):
        m.reset_peak_memory_stats()


def peak_gib(device):
    """peak memory allocated on the device since reset_peak, in GiB (0.0 where torch does not report it)"""
    m = _mod(device)
    return m.max_memory_allocated() / 2**30 if m is not None and hasattr(m, "max_memory_allocated") else 0.0


def reserved_gib(device):
    m = _mod(device)
    return m.memory_reserved() / 2**30 if m is not None and hasattr(m, "memory_reserved") else 0.0


DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
