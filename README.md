# FlashAttention from scratch

[![CI](https://github.com/Developer1010x/flash-attention-from-scratch/actions/workflows/ci.yml/badge.svg)](https://github.com/Developer1010x/flash-attention-from-scratch/actions/workflows/ci.yml)

This repository re-implements **FlashAttention** from the paper, with no GPU
required. It contains the exact tiled forward pass with online softmax
(Algorithm 1), the recomputation backward pass, and the
FlashAttention-2 work partitioning. It also has a multithreaded **NEON C
kernel** for Apple silicon. Each piece is checked against PyTorch and
benchmarked for memory and speed on an Apple M4.

> Tri Dao, Daniel Y. Fu, Stefano Ermon, Atri Rudra, Christopher Ré.
> **FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness.**
> NeurIPS 2022. [arXiv:2205.14135](https://arxiv.org/abs/2205.14135)
>
> Tri Dao. **FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning.**
> 2023. [arXiv:2307.08691](https://arxiv.org/abs/2307.08691)

For a teaching walkthrough, see **[EXPLAINED.md](EXPLAINED.md)**. It covers
why attention is memory-bound, the IO-complexity argument, the online-softmax
derivation with a worked example, a line-by-line map from the algorithm to
the code, the backward pass, the FA2 changes, the CUDA mapping and ten
interview questions.

## What is implemented

| component | file | checked by |
|---|---|---|
| Standard attention that materialises N×N (PyTorch + NumPy) | `flash_attn/reference.py` | used as ground truth |
| Online softmax: streaming (m, l), state merge, streamed softmax·V | `flash_attn/online_softmax.py` | `tests/test_online_softmax.py` |
| **FA1 Algorithm 1**, line by line: K/V-outer loop, running m and l in "HBM", per-tile renormalisation | `flash_attn/forward.py::flash_attention_v1_forward` | `tests/test_forward.py` |
| **FA2 forward**: Q-outer loop, normalisation delayed to the end, logsumexp output | `flash_attn/forward.py::flash_attention_v2_forward` | `tests/test_forward.py` |
| Causal masking (top-left, same as SDPA `is_causal=True`) with **tile skipping** | both forwards, backward, C kernel | `test_causal_block_skipping` counts skipped tiles |
| **Backward with recomputation** (FA1 Alg. 4 / FA2 Alg. 2): P rebuilt from logsumexp, `D = rowsum(dO∘O)` | `flash_attn/backward.py` | autograd comparison + `torch.autograd.gradcheck` |
| `torch.autograd.Function` wrapper | `flash_attn/autograd.py` | `tests/test_backward.py` |
| **NEON C tiled forward**, pthreads over (batch, head, query-block), vectorised `exp` | `csrc/flash_attn.c` | `tests/test_c_kernel.py` |
| Naive C baseline: full N×N matrix, three passes | `csrc/flash_attn.c` | `tests/test_c_kernel.py` |
| Memory benchmark: analytic, instrumented (workspace bytes, tracemalloc) and measured (peak RSS) | `bench/bench_memory.py` | `results/memory.md` |
| Runtime benchmark against N for four implementations | `bench/bench_runtime.py` | `results/runtime.md` |

**Not implemented:** dropout and arbitrary attention-mask inputs (FA1
Algorithm 2/4 dropout lines), fp16/bf16, the C backward pass, GPU kernels
(CUDA, Triton or Metal), KV-cache/decoding (split-KV), and block-sparse
attention.

## Quickstart

Requirements: macOS on Apple silicon (arm64) for the C kernel, clang, and
[uv](https://docs.astral.sh/uv/). The pure-Python parts also run on Linux and
x86-64.

```bash
make setup    # uv sync: creates .venv from uv.lock (numpy, torch, pytest, ruff)
make build    # clang -O3 -mcpu=native -Werror -> build/libflashattn.dylib
make test     # full pytest suite
make bench    # writes results/runtime.md and results/memory.md
make lint     # ruff check, ruff format --check, C compile with -Werror
```

Without Apple silicon, use `make test-py`, which runs the tests that do not need the C kernel.

```python
import numpy as np
from flash_attn import flash_attention_v2_forward
from flash_attn import c_kernel

q, k, v = (np.random.randn(1, 4, 1024, 64).astype(np.float32) for _ in range(3))
o, lse = flash_attention_v2_forward(q, k, v, causal=True)  # NumPy
o_c, lse_c = c_kernel.forward_tiled(q, k, v, causal=True, n_threads=4)  # NEON C
```

## Results

All numbers below come from a single `make bench` run on one machine: an Apple
M4 (4 performance + 6 efficiency cores), macOS, float32, CPU only. The full
output, including the environment block, is in [`results/`](results/).

**Run conditions:** on AC power, macOS Low Power Mode **off**, other heavy
jobs stopped. The 1-minute load average was 1.66 at the start of the runtime
benchmark and 3.25 at its end (recorded in `results/runtime.md`). This is a
single run of best-of-k timings, so expect some run-to-run variance in the
milliseconds. The ratios between columns are the more robust result.

### Memory: O(N) versus O(N²)

heads = 4, head_dim = 64, float32. In every view the naive implementations grow ~4× per doubling of N (quadratic), while the tiled ones stay flat (workspace) or grow ~2× (only the O(N·d) output).

#### 2a. C kernels: workspace bytes reported by the library

| N | naive C | tiled C | ratio |
|---:|---:|---:|---:|
| 256 | 256.0 KiB | 130.0 KiB | 2x |
| 512 | 1.0 MiB | 130.0 KiB | 8x |
| 1024 | 4.0 MiB | 130.0 KiB | 32x |
| 2048 | 16.0 MiB | 130.0 KiB | 126x |
| 4096 | 64.0 MiB | 130.0 KiB | 504x |
| 8192 | 256.0 MiB | 130.0 KiB | 2016x |

#### 2b. NumPy implementations: tracemalloc peak during one call (1 head)

Includes the output O and logsumexp each function allocates (N·d + N floats).

| N | NumPy naive | NumPy FlashAttention-2 | ratio |
|---:|---:|---:|---:|
| 256 | 835.9 KiB | 164.9 KiB | 5.1x |
| 512 | 3.1 MiB | 229.7 KiB | 14.0x |
| 1024 | 12.3 MiB | 359.7 KiB | 34.9x |
| 2048 | 48.5 MiB | 619.7 KiB | 80.2x |
| 4096 | 193.0 MiB | 1.1 MiB | 173.4x |
| 8192 | 770.1 MiB | 2.1 MiB | 361.8x |

#### 3. Measured peak-RSS growth during one call (fresh process each)

heads=4, head_dim=64; includes the output O (H·N·d·4 bytes) where the call allocates it. Values of a few MiB or less are at the measurement noise floor.

| N | naive C | tiled C | PyTorch naive | PyTorch SDPA |
|---:|---:|---:|---:|---:|
| 256 | 592.0 KiB | 352.0 KiB | 2.3 MiB | 704.0 KiB |
| 512 | 1.6 MiB | 736.0 KiB | 8.7 MiB | 1.3 MiB |
| 1024 | 5.1 MiB | 1.1 MiB | 33.2 MiB | 3.5 MiB |
| 2048 | 18.1 MiB | 2.0 MiB | 130.8 MiB | 4.5 MiB |
| 4096 | 68.1 MiB | 4.1 MiB | 517.6 MiB | 6.5 MiB |
| 8192 | 264.1 MiB | 8.1 MiB | 2.0 GiB | 10.7 MiB |

The analytic table (bytes each algorithm must allocate by definition) is in [`results/memory.md`](results/memory.md); the instrumented C workspace above matches it once the logsumexp array (H·N·4 bytes), which the analytic tiled column includes, is subtracted. At N = 8192 the tiled C kernel's extra memory is **130 KiB against 256 MiB** for the naive C kernel (2016×), and PyTorch's naive path peaks **2.0 GiB higher** while SDPA (which tiles internally) stays near the size of its output (10.7 MiB, of which the output O is 8 MiB).

### Runtime: forward pass, batch 1, 4 heads, head_dim 64, 4 threads

Best-of-k milliseconds, repetitions interleaved across implementations.

#### Forward runtime, non-causal

| N | naive C (ms) | tiled C (ms) | PyTorch naive (ms) | PyTorch SDPA (ms) | naive C / tiled C |
|---:|---:|---:|---:|---:|---:|
| 256 | 0.76 | 0.44 | 0.17 | 0.11 | 1.73x |
| 512 | 2.38 | 1.58 | 0.58 | 0.33 | 1.51x |
| 1024 | 11.51 | 6.21 | 2.93 | 1.23 | 1.86x |
| 2048 | 45.01 | 29.66 | 11.64 | 4.44 | 1.52x |
| 4096 | 159.84 | 107.58 | 48.17 | 17.07 | 1.49x |
| 8192 | 642.51 | 413.01 | 180.38 | 69.70 | 1.56x |

#### Forward runtime, causal

| N | naive C (ms) | tiled C (ms) | PyTorch naive (ms) | PyTorch SDPA (ms) | naive C / tiled C |
|---:|---:|---:|---:|---:|---:|
| 256 | 0.65 | 0.30 | 0.27 | 0.13 | 2.20x |
| 512 | 1.64 | 0.95 | 0.82 | 0.44 | 1.73x |
| 1024 | 6.30 | 3.38 | 3.86 | 1.09 | 1.86x |
| 2048 | 25.59 | 15.48 | 15.06 | 3.16 | 1.65x |
| 4096 | 100.66 | 53.90 | 58.03 | 10.64 | 1.87x |
| 8192 | 392.05 | 228.59 | 232.91 | 41.67 | 1.72x |

#### Tiled C thread scaling (N=4096, non-causal)

| threads | time (ms) | speed-up vs 1 thread |
|---:|---:|---:|
| 1 | 368.5 | 1.00x |
| 2 | 185.5 | 1.99x |
| 4 | 104.4 | 3.53x |
| 10 | 60.6 | 6.08x |

**Reading the runtime tables honestly**

- **Tiled C is 1.5-2.2× faster than naive C** at every N (1.49-1.86× non-causal, 1.65-2.20× causal). Both use identical NEON arithmetic, so the gap is the effect of fusion and tiling alone: the score tile stays in L1 instead of an N×N matrix making three trips through DRAM.
- **PyTorch SDPA is the fastest column throughout**, 4.9-6.7× faster than tiled C at N ≥ 2048. It uses the same tiled idea plus Apple Accelerate matrix kernels; this repository's kernel uses plain NEON dot products with no register blocking. Beating SDPA was not the goal.
- **Causal masking with tile skipping cuts tiled C time by about 45%** at N = 8192 (413.01 → 228.59 ms, 1.81×).
- **Thread scaling:** 3.53× on 4 threads and 6.08× on 10 threads at N = 4096. 10 threads includes the 6 slower efficiency cores, so it is not expected to reach 10×.

## Design decisions & trade-offs

- **NumPy for the algorithms, PyTorch as the oracle.** The algorithm code is
  plain NumPy loops that mirror the paper line by line (`# A1 L9` comments).
  PyTorch autograd is the independent reference the gradients are checked
  against. NumPy allocations are also visible to `tracemalloc`, so the
  O(N) versus O(N²) memory claim can be measured directly. The cost is speed:
  the NumPy kernels are for correctness and teaching, not benchmarking.
- **Both FA1 and FA2 loop orders.** FA1's K/V-outer order is the one the IO
  proof in the paper is written for. FA2's Q-outer order is the one you
  parallelise. Implementing both makes the difference concrete: same tiles,
  different loop nest, different state traffic.
- **C kernel uses the FA2 partitioning.** Each work item is
  (batch, head, query-block). Threads take items from an atomic counter
  (dynamic scheduling suits causal attention's uneven work). Each thread owns
  whole query rows, so no cross-thread reduction is needed and the output is
  **bit-identical for any thread count** (tested).
- **NEON intrinsics, not Accelerate.** Writing the dot products and `exp`
  directly keeps the tiling visible and gives the naive and tiled kernels
  identical arithmetic primitives, so the comparison between them isolates
  tiling and fusion. The trade-off: PyTorch, which links Apple Accelerate
  (`BLAS_INFO=accelerate` in `torch.__config__.show()`), is faster in
  absolute terms (see results).
- **Vectorised `exp` approximation.** NEON has no exponential instruction, and
  scalar `expf` took a large share of the run time in the first version. `exp_neon` uses Cephes-style range
  reduction with a degree-5 polynomial. Inputs below −87.3 flush to exactly 0
  instead of a denormal. Accuracy is checked end to end (C outputs against a
  float64 reference at `rtol=1e-5`).
- **Top-left causal alignment.** This matches
  `torch.nn.functional.scaled_dot_product_attention(is_causal=True)`, so SDPA
  can serve as a second oracle. Rectangular `N_q ≠ N_k` is supported and
  tested.
- **Interleaved best-of-k timing.** The repetitions are interleaved
  round-robin across implementations and the minimum is reported. Background
  load then penalises every column equally, and the minimum is the least
  contaminated statistic.

## Reproducing the results

Hardware and software for the published tables: Apple M4 (arm64), 24 GB,
macOS 26, Apple clang 21, Python 3.12 (uv-managed), PyTorch 2.15.0, NumPy
2.5.5, all pinned in `uv.lock`. The run was on AC power with Low Power Mode
**off**. Check yours with `pmset -g | grep lowpowermode`; each run records it,
and the load average, in the results files.

```bash
git clone https://github.com/Developer1010x/flash-attention-from-scratch
cd flash-attention-from-scratch
make setup build test
make bench                       # about 2-5 minutes; rewrites results/*.md
# smaller or different configurations:
uv run python -m bench.bench_runtime --sizes 256 1024 4096 --heads 8 --threads 4
uv run python -m bench.bench_memory  --sizes 1024 2048
```

Timings will vary with power mode, thermal state and other load on the
machine. The memory results (analytic and instrumented) are deterministic.

## Tests and CI

`make test` runs the whole suite: forward equality across odd and rectangular
sizes, causal and non-causal, head dims 32/64/128; backward gradients;
online-softmax unit tests; and the C kernel against the reference, including
odd head dims that exercise the NEON tail loops, thread counts 1-64, tile
sizes and error handling.

GitHub Actions (`.github/workflows/ci.yml`) runs two jobs:

- **ubuntu-latest** with CPU-only PyTorch (`[tool.uv.sources]` points Linux at
  the PyTorch CPU wheel index). This job runs lint and
  `pytest -m "not native and not slow"`: everything except the C kernel.
- **macos-latest** (arm64) runs lint, `make build` and `pytest -m "not slow"`:
  everything except one test.

**Excluded in CI:** tests marked `slow`. At present that is
`test_c_kernel_long_sequence` (N = 4096, about 1 GB of float64 temporaries in
the reference). Run it locally with `make test`.

## Honest limitations

- **No GPU, so no real SRAM/HBM.** The paper's argument is about
  programmer-managed on-chip SRAM versus HBM. Here the analogue is the CPU
  cache hierarchy: one thread's 64×64 tile working set is 80 KiB and fits the
  128 KiB P-core L1D, while the naive kernel's N×N matrix (256 MiB at
  N = 8192) has to go to DRAM. CPU caches are hardware-managed and K/V for a
  head stay in the 16 MiB L2, so the naive kernel is penalised less than on a
  GPU. **The memory result carries over exactly. The speed result only
  partly does.**
- **The C kernel is not faster than PyTorch SDPA.** SDPA's CPU path and the
  BLAS calls of PyTorch's naive path use Apple Accelerate, while this kernel
  uses NEON dot products with no register blocking for `QKᵀ`. The fair
  comparison is tiled C against naive C, which share the same primitives.
- **Forward only in C.** The backward pass is NumPy (correct, but slow).
- **float32 only in C.** No fp16/bf16.
- **Single benchmark run.** The tables come from one `make bench` run of
  best-of-k timings on a desktop machine, not a dedicated benchmark host, so
  absolute milliseconds will vary between runs. Treat the ratios as the
  result.

## Documentation

- [Requirements](docs/REQUIREMENTS.md)
- [Design](docs/DESIGN.md)
- [Explained](EXPLAINED.md)

## Licence

MIT. See [LICENSE](LICENSE).
