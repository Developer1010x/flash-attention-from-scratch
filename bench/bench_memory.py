"""Peak extra memory vs sequence length: analytic, instrumented and measured.

Three independent views of the same claim (standard attention needs O(N^2)
extra memory, FlashAttention O(N)):

1. Analytic: bytes each algorithm must allocate, from its definition.
2. Instrumented: workspace bytes the C kernels report they malloc'd, and
   tracemalloc peaks for the NumPy naive vs NumPy FlashAttention-2 code.
3. Measured: growth of peak resident set size (ru_maxrss) across one call,
   each in a fresh process (bench/rss_probe.py), for all four runtime-benchmark
   implementations. RSS is page-granular and includes allocator behaviour, so
   it is noisier than (1) and (2); small values are at the noise floor.

"Extra" excludes the inputs Q, K, V; the output O (N*d floats per head) and
the logsumexp are counted in (2)/(3) where the implementation allocates them.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import tracemalloc

import numpy as np
import torch

from bench.common import RESULTS, env_markdown, environment, fmt_bytes, md_table
from flash_attn import c_kernel
from flash_attn.forward import flash_attention_v2_forward
from flash_attn.reference import attention_naive_numpy

F32 = 4


def tracemalloc_peak(fn) -> int:
    tracemalloc.start()
    tracemalloc.reset_peak()
    base = tracemalloc.get_traced_memory()[0]
    out = fn()
    peak = tracemalloc.get_traced_memory()[1] - base
    tracemalloc.stop()
    del out
    return peak


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=int, nargs="+", default=[256, 512, 1024, 2048, 4096, 8192])
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--dim", type=int, default=64)
    ap.add_argument("--threads", type=int, default=torch.get_num_threads())
    ap.add_argument("--block", type=int, default=64)
    args = ap.parse_args()
    h, d, t, blk = args.heads, args.dim, args.threads, args.block
    env = environment()
    rng = np.random.default_rng(0)
    sections = []

    # 1. analytic ---------------------------------------------------------------
    rows = []
    for n in args.sizes:
        torch_naive = 2 * h * n * n * F32  # S and P for every head at once
        naive_c = n * n * F32  # one head's S (reused for P in place), heads in sequence
        tiled_c = t * (blk * blk + blk * d + 2 * blk) * F32  # per-thread tiles, N-independent
        lse = h * n * F32  # the O(N) statistic FlashAttention keeps for backward
        rows.append([str(n), fmt_bytes(torch_naive), fmt_bytes(naive_c), fmt_bytes(tiled_c + lse)])
    sections.append(
        "### 1. Analytic extra memory (excluding Q, K, V, O)\n\n"
        f"heads={h}, head_dim={d}, float32, tiled C with Br=Bc={blk} and {t} threads.\n\n"
        + md_table(
            [
                "N",
                "PyTorch naive: 2·H·N²·4",
                "naive C: N²·4",
                "tiled C: T·(BrBc+Br·d+2Br)·4 + H·N·4",
            ],
            rows,
        )
    )

    # 2a. C kernel instrumented workspace ----------------------------------------
    rows = []
    for n in args.sizes:
        q, k, v = (rng.standard_normal((1, h, n, d), dtype=np.float32) for _ in range(3))
        *_, ws_naive = c_kernel.forward_naive(q, k, v, n_threads=t, return_workspace=True)
        *_, ws_tiled = c_kernel.forward_tiled(
            q, k, v, block_r=blk, block_c=blk, n_threads=t, return_workspace=True
        )
        rows.append(
            [str(n), fmt_bytes(ws_naive), fmt_bytes(ws_tiled), f"{ws_naive / ws_tiled:.0f}x"]
        )
        print(f"workspace N={n}: naive={ws_naive} tiled={ws_tiled}")
    sections.append(
        "### 2a. C kernels: workspace bytes reported by the library\n\n"
        + md_table(["N", "naive C", "tiled C", "ratio"], rows)
    )

    # 2b. NumPy tracemalloc --------------------------------------------------------
    rows = []
    for n in args.sizes:
        q, k, v = (rng.standard_normal((1, 1, n, d), dtype=np.float32) for _ in range(3))
        p_naive = tracemalloc_peak(lambda q=q, k=k, v=v: attention_naive_numpy(q, k, v))
        p_flash = tracemalloc_peak(
            lambda q=q, k=k, v=v: flash_attention_v2_forward(q, k, v, block_r=blk, block_c=blk)
        )
        rows.append([str(n), fmt_bytes(p_naive), fmt_bytes(p_flash), f"{p_naive / p_flash:.1f}x"])
        print(f"tracemalloc N={n}: naive={p_naive} flash={p_flash}")
    sections.append(
        "### 2b. NumPy implementations: tracemalloc peak during one call (1 head)\n\n"
        "Includes the output O and logsumexp each function allocates (N·d + N floats).\n\n"
        + md_table(["N", "NumPy naive", "NumPy FlashAttention-2", "ratio"], rows)
    )

    # 3. measured RSS in fresh processes ---------------------------------------------
    impls = ["naive_c", "tiled_c", "torch_naive", "torch_sdpa"]
    rows = []
    for n in args.sizes:
        vals = []
        for impl in impls:
            cmd = [sys.executable, "-m", "bench.rss_probe", impl, str(n)]
            cmd += ["--heads", str(h), "--dim", str(d), "--threads", str(t)]
            out = subprocess.run(cmd, capture_output=True, text=True, check=True)
            vals.append(int(out.stdout.strip().splitlines()[-1]))
        print(f"rss N={n}: " + ", ".join(f"{i}={b}" for i, b in zip(impls, vals, strict=True)))
        rows.append([str(n)] + [fmt_bytes(b) for b in vals])
    sections.append(
        "### 3. Measured peak-RSS growth during one call (fresh process each)\n\n"
        f"heads={h}, head_dim={d}; includes the output O (H·N·d·4 bytes) where the call "
        "allocates it. Values of a few MiB or less are at the measurement noise floor.\n\n"
        + md_table(["N", "naive C", "tiled C", "PyTorch naive", "PyTorch SDPA"], rows)
    )

    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "memory.md").write_text(
        "# Memory benchmark\n\n" + env_markdown(env) + "\n\n" + "\n\n".join(sections) + "\n"
    )
    print(f"wrote {RESULTS / 'memory.md'}")


if __name__ == "__main__":
    main()
