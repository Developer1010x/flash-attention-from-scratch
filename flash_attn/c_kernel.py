"""ctypes binding to the NEON C forward kernels in csrc/ (build with `make build`)."""

from __future__ import annotations

import ctypes
import math
import os
from pathlib import Path

import numpy as np

LIB_PATH = Path(
    os.environ.get(
        "FLASH_ATTN_LIB",
        Path(__file__).resolve().parent.parent / "build" / "libflashattn.dylib",
    )
)

_ERRORS = {1: "invalid argument", 2: "out of memory"}
_lib: ctypes.CDLL | None = None


def available() -> bool:
    return LIB_PATH.exists()


def _load() -> ctypes.CDLL:
    global _lib
    if _lib is None:
        if not LIB_PATH.exists():
            raise FileNotFoundError(f"{LIB_PATH} not found; run `make build` first")
        lib = ctypes.CDLL(str(LIB_PATH))
        fp = ctypes.POINTER(ctypes.c_float)
        common = [fp, fp, fp, fp, fp] + [ctypes.c_int] * 5 + [ctypes.c_float, ctypes.c_int]
        lib.fa_forward_tiled.argtypes = (
            common + [ctypes.c_int] * 3 + [ctypes.POINTER(ctypes.c_size_t)]
        )
        lib.fa_forward_tiled.restype = ctypes.c_int
        lib.fa_forward_naive.argtypes = common + [ctypes.c_int, ctypes.POINTER(ctypes.c_size_t)]
        lib.fa_forward_naive.restype = ctypes.c_int
        _lib = lib
    return _lib


def _prep(q: np.ndarray, k: np.ndarray, v: np.ndarray):
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError("expected (B, H, N, d) arrays")
    if k.shape != v.shape or q.shape[:2] != k.shape[:2] or q.shape[3] != k.shape[3]:
        raise ValueError(f"incompatible shapes q{q.shape} k{k.shape} v{v.shape}")
    q, k, v = (np.ascontiguousarray(x, dtype=np.float32) for x in (q, k, v))
    b, h, n_q, d = q.shape
    o = np.empty_like(q)
    lse = np.empty((b, h, n_q), dtype=np.float32)
    return q, k, v, o, lse


def _ptr(x: np.ndarray):
    return x.ctypes.data_as(ctypes.POINTER(ctypes.c_float))


def default_threads() -> int:
    return os.cpu_count() or 1


def forward_tiled(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    causal: bool = False,
    scale: float | None = None,
    block_r: int = 64,
    block_c: int = 64,
    n_threads: int | None = None,
    return_workspace: bool = False,
):
    """Tiled FlashAttention forward in C. Returns (O, lse[, workspace_bytes])."""
    q, k, v, o, lse = _prep(q, k, v)
    b, h, n_q, d = q.shape
    n_k = k.shape[2]
    scale = 1.0 / math.sqrt(d) if scale is None else scale
    ws = ctypes.c_size_t(0)
    rc = _load().fa_forward_tiled(
        _ptr(q), _ptr(k), _ptr(v), _ptr(o), _ptr(lse),
        b, h, n_q, n_k, d, scale, int(causal),
        block_r, block_c, n_threads or default_threads(), ctypes.byref(ws),
    )  # fmt: skip
    if rc != 0:
        raise RuntimeError(f"fa_forward_tiled failed: {_ERRORS.get(rc, rc)}")
    return (o, lse, ws.value) if return_workspace else (o, lse)


def forward_naive(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    causal: bool = False,
    scale: float | None = None,
    n_threads: int | None = None,
    return_workspace: bool = False,
):
    """Standard (N x N materialising) attention in C. Returns (O, lse[, workspace_bytes])."""
    q, k, v, o, lse = _prep(q, k, v)
    b, h, n_q, d = q.shape
    n_k = k.shape[2]
    scale = 1.0 / math.sqrt(d) if scale is None else scale
    ws = ctypes.c_size_t(0)
    rc = _load().fa_forward_naive(
        _ptr(q), _ptr(k), _ptr(v), _ptr(o), _ptr(lse),
        b, h, n_q, n_k, d, scale, int(causal),
        n_threads or default_threads(), ctypes.byref(ws),
    )  # fmt: skip
    if rc != 0:
        raise RuntimeError(f"fa_forward_naive failed: {_ERRORS.get(rc, rc)}")
    return (o, lse, ws.value) if return_workspace else (o, lse)
