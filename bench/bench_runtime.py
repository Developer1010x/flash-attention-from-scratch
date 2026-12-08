"""Runtime vs sequence length for four forward-pass implementations (CPU, fp32).

    naive C        csrc fa_forward_naive  (materialises N x N, 3 passes)
    tiled C        csrc fa_forward_tiled  (FlashAttention-2 tiling, NEON)
    PyTorch naive  flash_attn.reference.attention_reference
    PyTorch SDPA   torch.nn.functional.scaled_dot_product_attention (CPU backend)

Every output is checked against SDPA first. Each implementation is then
warmed up once and timed several times, with the repetitions *interleaved*
round-robin across implementations so that background load on the machine
affects all columns alike; the table reports the minimum (best-of-k), the
statistic least contaminated by other processes.
"""

from __future__ import annotations

import argparse
import csv
import time

import numpy as np
import torch
import torch.nn.functional as F

from bench.common import RESULTS, env_markdown, environment, load_average, md_table
from flash_attn import c_kernel
from flash_attn.reference import attention_reference


def time_interleaved(fns: dict, reps: int) -> dict[str, float]:
    """Best-of-`reps` seconds per function, repetitions interleaved round-robin."""
    for fn in fns.values():
        fn()  # warm-up
    times: dict[str, list[float]] = {name: [] for name in fns}
    for _ in range(reps):
        for name, fn in fns.items():
            t0 = time.perf_counter()
            fn()
            times[name].append(time.perf_counter() - t0)
    return {name: min(ts) for name, ts in times.items()}


def make_impls(q: np.ndarray, k: np.ndarray, v: np.ndarray, causal: bool, t: int) -> dict:
    qt, kt, vt = (torch.from_numpy(x) for x in (q, k, v))
    return {
        "naive C": lambda: c_kernel.forward_naive(q, k, v, causal=causal, n_threads=t)[0],
        "tiled C": lambda: c_kernel.forward_tiled(q, k, v, causal=causal, n_threads=t)[0],
        "PyTorch naive": lambda: attention_reference(qt, kt, vt, causal=causal).numpy(),
        "PyTorch SDPA": lambda: F.scaled_dot_product_attention(
            qt, kt, vt, is_causal=causal
        ).numpy(),
    }


def reps_for(n: int) -> int:
    return 10 if n <= 1024 else 5 if n <= 2048 else 3


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=int, nargs="+", default=[256, 512, 1024, 2048, 4096, 8192])
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--dim", type=int, default=64)
    ap.add_argument("--threads", type=int, default=torch.get_num_threads())
    args = ap.parse_args()

    env = environment()
    rng = np.random.default_rng(0)
    b, h, d, t = args.batch, args.heads, args.dim, args.threads
    torch.set_num_threads(t)
    rows_csv = []
    md_sections = []

    for causal in (False, True):
        rows = []
        for n in args.sizes:
            q, k, v = (rng.standard_normal((b, h, n, d), dtype=np.float32) for _ in range(3))
            qt, kt, vt = (torch.from_numpy(x) for x in (q, k, v))
            with torch.no_grad():
                ref = F.scaled_dot_product_attention(qt, kt, vt, is_causal=causal).numpy()
            impls = make_impls(q, k, v, causal, t)
            with torch.no_grad():
                for name, fn in impls.items():
                    np.testing.assert_allclose(fn(), ref, rtol=1e-3, atol=1e-4, err_msg=name)
                ms = {name: 1e3 * sec for name, sec in time_interleaved(impls, reps_for(n)).items()}
            print(f"causal={causal} N={n}: " + ", ".join(f"{k}={v:.2f} ms" for k, v in ms.items()))
            rows.append(
                [str(n)]
                + [f"{ms[name]:.2f}" for name in impls]
                + [f"{ms['naive C'] / ms['tiled C']:.2f}x"]
            )
            rows_csv.append({"causal": causal, "N": n, **{k: round(v, 3) for k, v in ms.items()}})
        title = "causal" if causal else "non-causal"
        headers = ["N", "naive C (ms)", "tiled C (ms)", "PyTorch naive (ms)", "PyTorch SDPA (ms)"]
        md_sections.append(
            f"### Forward runtime, {title}\n\n" + md_table(headers + ["naive C / tiled C"], rows)
        )

    # Thread scaling of the tiled kernel at one size.
    n_scale = 4096 if 4096 in args.sizes else args.sizes[-1]
    q, k, v = (rng.standard_normal((b, h, n_scale, d), dtype=np.float32) for _ in range(3))
    scale_rows = []
    thread_counts = sorted({1, 2, 4, t, c_kernel.default_threads()})
    fns = {
        th: (lambda th=th: c_kernel.forward_tiled(q, k, v, n_threads=th)) for th in thread_counts
    }
    secs = time_interleaved(fns, 3)
    for th in thread_counts:
        scale_rows.append([str(th), f"{1e3 * secs[th]:.1f}", f"{secs[1] / secs[th]:.2f}x"])
        print(f"threads={th}: {1e3 * secs[th]:.1f} ms")
    md_sections.append(
        f"### Tiled C thread scaling (N={n_scale}, non-causal)\n\n"
        + md_table(["threads", "time (ms)", "speed-up vs 1 thread"], scale_rows)
    )

    RESULTS.mkdir(exist_ok=True)
    with open(RESULTS / "runtime.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_csv[0]))
        w.writeheader()
        w.writerows(rows_csv)
    header = (
        "# Runtime benchmark\n\n"
        f"Config: batch={b}, heads={h}, head_dim={d}, float32, CPU only, "
        f"{t} threads for the C kernels and PyTorch (`torch.set_num_threads({t})`). "
        "Best of 3-10 timed runs (interleaved across implementations) after one warm-up; "
        "outputs checked against SDPA.\n\n"
        + env_markdown(env)
        + f"\n- load average after run: `{load_average()}`"
        + "\n\n"
    )
    (RESULTS / "runtime.md").write_text(header + "\n\n".join(md_sections) + "\n")
    print(f"wrote {RESULTS / 'runtime.md'}")


if __name__ == "__main__":
    main()
