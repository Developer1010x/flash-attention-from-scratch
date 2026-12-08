"""Measure the peak *extra* resident memory of one attention call, in a fresh process.

Usage: python -m bench.rss_probe IMPL N [--heads H --dim D --threads T]

Prints one integer: bytes by which the process's peak RSS (getrusage
ru_maxrss, reported in bytes on macOS) grew during the call. Inputs are
allocated and touched first, and every implementation is warmed up on a tiny
problem so library loading and thread start-up are not counted.
"""

from __future__ import annotations

import argparse
import resource
import sys

import numpy as np
import torch
import torch.nn.functional as F

from flash_attn import c_kernel
from flash_attn.reference import attention_reference


def peak_rss_bytes() -> int:
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r if sys.platform == "darwin" else r * 1024  # Linux reports KiB


def make_impls(threads: int):
    def torch_naive(q, k, v):
        with torch.no_grad():
            return attention_reference(*(torch.from_numpy(x) for x in (q, k, v)))

    def torch_sdpa(q, k, v):
        with torch.no_grad():
            return F.scaled_dot_product_attention(*(torch.from_numpy(x) for x in (q, k, v)))

    return {
        "naive_c": lambda q, k, v: c_kernel.forward_naive(q, k, v, n_threads=threads),
        "tiled_c": lambda q, k, v: c_kernel.forward_tiled(q, k, v, n_threads=threads),
        "torch_naive": torch_naive,
        "torch_sdpa": torch_sdpa,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("impl")
    ap.add_argument("n", type=int)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--dim", type=int, default=64)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    fn = make_impls(args.threads)[args.impl]

    rng = np.random.default_rng(0)
    small = [rng.standard_normal((1, args.heads, 64, args.dim), dtype=np.float32)] * 3
    fn(*small)  # warm-up: loads libraries, spins up thread pools
    q, k, v = (
        rng.standard_normal((1, args.heads, args.n, args.dim), dtype=np.float32) for _ in range(3)
    )
    before = peak_rss_bytes()
    out = fn(q, k, v)
    after = peak_rss_bytes()
    del out
    print(after - before)


if __name__ == "__main__":
    main()
