# FlashAttention, explained from first principles

A teaching walkthrough of the ideas in this repository. It assumes you know
what a matrix multiply and a softmax are, and nothing about GPUs. Every number
quoted from a paper is from the paper itself; every number measured on this
machine comes from `make test` or `make bench`.

Contents

1. [Why attention is memory-bound](#1-why-attention-is-memory-bound)
2. [The IO-complexity argument](#2-the-io-complexity-argument)
3. [Online softmax, derived, with a worked example](#3-online-softmax-derived-with-a-worked-example)
4. [Algorithm 1, line by line, mapped to code](#4-algorithm-1-line-by-line-mapped-to-code)
5. [Causal masking and block skipping](#5-causal-masking-and-block-skipping)
6. [The backward pass: recomputation instead of storage](#6-the-backward-pass-recomputation-instead-of-storage)
7. [What FlashAttention-2 changed](#7-what-flashattention-2-changed)
8. [How this maps to CUDA (SRAM/HBM) and to this CPU](#8-how-this-maps-to-cuda-sramhbm-and-to-this-cpu)
9. [File tour](#9-file-tour)
10. [Ten interview questions, with answers](#10-ten-interview-questions-with-answers)

---

## 1. Why attention is memory-bound

For one head, with sequence length `N` and head dimension `d`, attention is

```
S = scale · Q Kᵀ        (N × N)      scale = 1/√d
P = softmax(S)          (N × N)      row-wise
O = P V                 (N × d)
```

The standard implementation (the paper calls it Algorithm 0) runs these as
separate kernels and writes `S` and `P` to main memory in between:

| step | FLOPs | bytes moved to/from main memory |
|---|---|---|
| `S = QKᵀ` | 2N²d | read Q, K (2Nd), **write S (N²)** |
| `P = softmax(S)` | ~5N² | **read S (N²), write P (N²)** |
| `O = PV` | 2N²d | **read P (N²)**, read V (Nd), write O (Nd) |

The two matmuls do `O(d)` FLOPs per byte of `S`/`P` they touch, but the
softmax does a handful of FLOPs per element and has to stream the whole
`N × N` matrix through memory twice. On modern accelerators arithmetic is
far cheaper than memory traffic (the FlashAttention-2 paper cites 312 TFLOPs/s
of FP16/BF16 matmul on an A100 versus 19.5 TFLOPs/s of non-matmul FP32), so
the elementwise and reduction steps, not the matmuls, set the run time. The
`N²` intermediate is also the thing that stops long sequences fitting in
memory at all.

FlashAttention's observation: **you never need `S` or `P` in main memory.**
If you can compute the softmax a tile at a time, everything can stay in fast
on-chip memory and only `Q, K, V, O` (all `O(Nd)`) ever touch main memory.

## 2. The IO-complexity argument

Dao et al. (2022) count accesses to HBM (the GPU's main memory) as a function
of `N`, `d` and `M`, the size of on-chip SRAM, with `d ≤ M ≤ Nd`:

- **Theorem 2.** Standard attention needs **Θ(Nd + N²)** HBM accesses.
  FlashAttention needs **Θ(N²d²/M)**.
- **Proof sketch.** Algorithm 1 picks `Bc = ⌈M/4d⌉` and `Br = min(⌈M/4d⌉, d)`,
  so a K/V tile is `Θ(M)` elements. The outer loop over K/V tiles runs
  `Tc = N/Bc = Θ(Nd/M)` times, and each iteration streams all of Q and O
  (`Θ(Nd)`). Total: `Θ(Nd · Nd/M) = Θ(N²d²/M)`.
- **Why that is smaller.** For typical `d` (64-128) and `M` (around 100 KB),
  `d²/M` is well below 1, so `N²d²/M ≪ N²`. The paper's Figure 2 measures it
  on GPT-2 medium: 40.3 GB of HBM reads/writes for standard attention versus
  4.4 GB for FlashAttention, and 41.7 ms versus 7.3 ms, even though
  FlashAttention does *more* FLOPs (75.2 versus 66.6 GFLOPs) because of
  recomputation in the backward pass.
- **Proposition 3 (lower bound).** No exact-attention algorithm can do
  `o(N²d²/M)` HBM accesses for all `M` in `[d, Nd]`. So FlashAttention is
  asymptotically optimal in that range.

The lesson generalises beyond GPUs: **count bytes moved between levels of the
memory hierarchy, not FLOPs.** Section 8 applies the same count to the Apple
M4 caches this repository runs on.

## 3. Online softmax, derived, with a worked example

A numerically safe softmax of a row `x` subtracts the maximum first:

```
m = max_j x_j          l = Σ_j exp(x_j − m)          softmax(x)_j = exp(x_j − m) / l
```

That looks like it needs the whole row before you can start (to know `m`).
Split the row into two chunks `x = [a, b]` with local statistics
`(m_a, l_a)` and `(m_b, l_b)`, each computed against its *own* maximum. Then

```
m = max(m_a, m_b)
l = Σ_{j∈a} exp(x_j − m) + Σ_{j∈b} exp(x_j − m)
  = exp(m_a − m) Σ_{j∈a} exp(x_j − m_a) + exp(m_b − m) Σ_{j∈b} exp(x_j − m_b)
  = exp(m_a − m) · l_a + exp(m_b − m) · l_b
```

So partial statistics can be **merged** by rescaling with `exp(old max − new
max)`. The merge is associative and commutative (`merge_states` in
`flash_attn/online_softmax.py`, tested in `test_merge_is_associative_and_commutative`).
Processing chunks left to right gives the *online* softmax.

FlashAttention applies the same trick to the weighted sum `softmax(x) · v`.
Keep an un-normalised accumulator `acc = Σ_j exp(x_j − m) v_j`. When the
running max changes from `m_old` to `m_new`, every term already in `acc` is
off by the factor `exp(m_old − m_new)`, so:

```
acc ← exp(m_old − m_new) · acc + Σ_{j∈chunk} exp(x_j − m_new) v_j
l   ← exp(m_old − m_new) · l   + Σ_{j∈chunk} exp(x_j − m_new)
output = acc / l          (once, at the end)
```

### Worked example

Row `x = [1, 3, 2, 5]`, values `v = [10, 20, 30, 40]`, chunks of 2.
(These exact numbers are asserted in `tests/test_online_softmax.py`.)

| step | m | l | acc |
|---|---|---|---|
| start | −∞ | 0 | 0 |
| chunk `[1, 3]`: m = 3 | 3 | e⁻² + e⁰ = 1.1353 | 10·e⁻² + 20·e⁰ = 21.3534 |
| chunk `[2, 5]`: m_new = 5, rescale by e^(3−5) = 0.1353 | 5 | 0.1353·1.1353 + e⁻³ + e⁰ = **1.2034** | 0.1353·21.3534 + 30·e⁻³ + 40 = 2.8899 + 1.4936 + 40 = **44.3835** |
| finish | | | 44.3835 / 1.2034 = **36.8806** |

Check directly: `softmax([1,3,2,5]) = [0.0152, 0.1125, 0.0414, 0.8310]` and
`0.0152·10 + 0.1125·20 + 0.0414·30 + 0.8310·40 = 36.88`. The logsumexp kept
for the backward pass is `m + log l = 5 + log 1.2034 = 5.1852`.

Two practical details:

- **Overflow.** Without max subtraction, `exp(1000)` is `inf` in float64.
  `test_large_values_do_not_overflow` shows the naive formula giving `nan`
  and the online one staying exact.
- **Fully masked chunks.** If every entry in a chunk is `−∞` (masked), then
  `m_chunk = −∞` and `exp(−∞ − (−∞))` is `nan`. The code substitutes 0 for a
  `−∞` shift (`safe_exp_shift`) so masked entries contribute exactly 0.

## 4. Algorithm 1, line by line, mapped to code

`flash_attention_v1_forward` in `flash_attn/forward.py` follows Algorithm 1 of
arXiv:2205.14135 and carries `# A1 L<n>` comments on each step.

| line | paper | code |
|---|---|---|
| 1 | `Bc = ⌈M/4d⌉, Br = min(⌈M/4d⌉, d)` | `paper_block_sizes(M, d)`; the kernels take `block_r`, `block_c` explicitly |
| 2 | initialise `O = 0, l = 0, m = −∞` in HBM | `o = np.zeros`, `l = np.zeros`, `m = np.full(-inf)` |
| 3-4 | split Q, O, l, m into `Tr` row blocks; K, V into `Tc` blocks | slicing `qf[:, r0:r1]`, `kf[:, c0:c1]` |
| 5 | `for j in 1..Tc` (**outer loop over K/V**) | `for c0 in range(0, n_k, block_c)` |
| 6 | load `K_j, V_j` to SRAM | `kj = kf[:, c0:c1]` |
| 7 | `for i in 1..Tr` (inner loop over Q) | `for r0 in range(0, n_q, block_r)` |
| 8 | load `Q_i, O_i, l_i, m_i` | `qi, oi, li, mi = ...` |
| 9 | `S_ij = Q_i K_jᵀ` | `s = scale * (qi @ kjᵀ)` (+ causal mask) |
| 10 | `m̃ = rowmax(S)`, `P̃ = exp(S − m̃)`, `l̃ = rowsum(P̃)` | `m_tilde`, `p_tilde`, `l_tilde` |
| 11 | `m_new = max(m_i, m̃)`, `l_new = e^(m_i−m_new) l_i + e^(m̃−m_new) l̃` | `alpha`, `beta`, `l_new` |
| 12 | `O_i ← diag(l_new)⁻¹ (diag(l_i) e^(m_i−m_new) O_i + e^(m̃−m_new) P̃ V_j)` | `o[:, r0:r1] = (...) / l_div` |
| 13 | write `l_i ← l_new`, `m_i ← m_new` | `l[:, r0:r1] = l_new`, `m[...] = m_new` |
| 16 | return O | returns `(O, m + log l)` |

Notice that in FA1 the output is **re-normalised on every tile** (line 12
divides by `l_new`, and multiplies the old `O_i` back by `l_i`). That is
correct but wasteful, which is the first thing FlashAttention-2 fixes.

`flash_attention_v2_forward` carries `# F2 L<n>` comments for Algorithm 1 of
arXiv:2307.08691, and the C kernel (`tiled_one_block` in `csrc/flash_attn.c`)
implements the same FA2 loop with NEON.

## 5. Causal masking and block skipping

With top-left aligned causal masking (query `i` sees keys `j ≤ i`, the
convention of `torch.nn.functional.scaled_dot_product_attention(is_causal=True)`)
a tile with rows `[r0, r1)` and columns `[c0, c1)` falls into one of three cases:

- `c0 > r1 − 1`: every entry is masked, so **skip the tile entirely**. No load, no compute.
- `c1 − 1 ≤ r0`: every entry is visible, so no mask is needed.
- otherwise the tile straddles the diagonal, so apply an elementwise mask.

For `N = 256` with 64 × 64 tiles that is 6 of 16 tiles skipped, and
`test_causal_block_skipping` asserts exactly those counts. Asymptotically
about half the work disappears. FlashAttention-2 reports a 1.7-1.8× speed-up
from this. In the C kernel the skip is the loop bound
`kv_end = min(r1, Nk)`.

## 6. The backward pass: recomputation instead of storage

Standard backward needs `P` (`N × N`), so it stores it from the forward pass.
FlashAttention stores only `O` and the per-row logsumexp `L = m + log l`
(`N` numbers) and **recomputes** each tile `P_ij = exp(S_ij − L_i)` on the
fly. That spends extra FLOPs to save `O(N²)` memory and `O(N²)` memory traffic,
which is a good trade when memory is the bottleneck (section 2).

With `D_i = rowsum(dO_i ∘ O_i)`, the per-tile gradients are:

```
dV_j += P_ijᵀ dO_i
dP_ij = dO_i V_jᵀ
dS_ij = P_ij ∘ (dP_ij − D_i)
dQ_i += scale · dS_ij K_j
dK_j += scale · dS_ijᵀ Q_i
```

Where `D` comes from: the softmax Jacobian gives
`dS_ij = P_ij (dP_ij − Σ_k P_ik dP_ik)`. The sum `Σ_k P_ik dP_ik` is a
reduction over a whole row of `P`, which we do not have. But
`Σ_k P_ik dP_ik = Σ_k P_ik (dO_i · v_k) = dO_i · (Σ_k P_ik v_k) = dO_i · o_i`,
which is an `O(d)` dot product of two things we *do* have.

Loop order (FA1 Algorithm 4 in Appendix B.4 and FA2 Algorithm 2): the outer
loop runs over K/V tiles, so `dK_j, dV_j` accumulate on chip and are written
once. The inner loop runs over Q tiles and accumulates `dQ_i` in main memory.
On a GPU that inner `dQ` update needs atomic adds when K/V tiles run in
parallel. This repository's backward is NumPy and sequential, so it does not.

Verification: `tests/test_backward.py` compares dQ, dK and dV with PyTorch
autograd on the reference implementation (float64, `rtol=1e-9`) across odd
sizes, rectangular `N_q ≠ N_k`, causal and non-causal, head dims 32/64/128,
and runs `torch.autograd.gradcheck` (finite differences) on the autograd
wrapper.

## 7. What FlashAttention-2 changed

FlashAttention-2 (Dao, 2023) keeps the algorithm and changes how work is
divided. It reports around 2× over FlashAttention and 50-73% of the
theoretical maximum FLOPs/s on an A100, versus 25-40% for FA1.

1. **Fewer non-matmul FLOPs.** Keep `O` un-normalised inside the loop and
   divide by `l` once at the end (FA2 Alg. 1 line 12). Store only `L = m + log l`
   instead of both `m` and `l`. Non-matmul FLOPs matter because they run on
   the slow, non-tensor-core path.
2. **Swap the loops: Q-block outer.** Each Q block is independent, so
   different Q blocks can run on different thread blocks (SMs). This adds
   parallelism along the sequence length, on top of batch × heads, and keeps
   the GPU busy when the batch is small and sequences are long. `m`, `l` and
   `acc` live in registers for the whole inner loop instead of being
   read and written to HBM every tile, as FA1 lines 8 and 12-13 do.
3. **Split work between warps along Q, not K.** FA1 split K/V across the
   warps of a thread block ("split-K"), which forces warps to exchange
   partial results through shared memory. FA2 gives each warp its own slice
   of Q, so the warps never need to communicate in the forward pass.
4. **Causal block skipping** (section 5).

In this repository: change 1 is `flash_attention_v2_forward` and the C
kernel. Change 2 is the C kernel's work item `(batch, head, query-block)`
handed to pthreads through an atomic counter. Change 3 has a CPU analogue:
each thread owns whole query rows, so threads never share partial sums and
the output is bit-identical for any thread count
(`test_thread_counts_give_identical_output`).

## 8. How this maps to CUDA (SRAM/HBM) and to this CPU

| GPU concept (paper) | CUDA reality | this repository on an Apple M4 |
|---|---|---|
| HBM (slow, large) | device global memory | DRAM (unified memory) |
| SRAM (fast, small) | shared memory per SM (plus registers) | per-core L1D: 128 KiB on P-cores (`hw.perflevel0.l1dcachesize`), 16 MiB L2 per P-cluster |
| a thread block computing one tile row | one CTA per (batch, head, Q-block) | one pthread work item per (batch, head, Q-block) |
| registers holding `acc` | per-thread registers in a warp | 4 NEON q-registers hold 16 floats of `acc` across the whole `c` loop (`accumulate_pv`) |
| tensor-core MMA for `QKᵀ`, `PV` | `mma.sync` / WGMMA | NEON `vfmaq_f32` dot products (no matrix unit used) |
| `exp` on the special function unit | `__expf` / `ex2.approx` | `exp_neon`: range reduction + degree-5 polynomial |
| explicit HBM→SRAM loads | `cp.async` / TMA | implicit: hardware caches and prefetchers |

**The CPU cache analogue.** With `Br = Bc = 64` and `d = 64` in float32, one
thread's working set is a Q tile (16 KiB), a K tile (16 KiB), a V tile
(16 KiB), the score tile (16 KiB) and the accumulator (16 KiB), so 80 KiB in
total. That fits in the 128 KiB P-core L1D, so the score tile never leaves L1.
Taking the paper's line 1 with `M` set to L1 (32768 floats) gives
`paper_block_sizes(32768, 64) = (64, 128)`, the same order of magnitude.

The naive C kernel, by contrast, writes the full `N × N` score matrix and then
reads it back twice: `4 · N² · 4` bytes of traffic per head. At `N = 8192`
that is a 256 MiB matrix and about 1 GiB of traffic per head, far beyond the
16 MiB L2, so it goes to DRAM. That is the HBM traffic of Algorithm 0.

**Where the analogy breaks.** A CPU cache is managed by hardware and the
GPU's SRAM is managed by the programmer, so the CPU "gets" some locality for
free. K and V for one head at `N = 4096` total 2 MiB and stay resident in L2
across Q blocks, which softens the naive kernel's penalty compared with a
GPU. The memory claim (O(N) versus O(N²) extra bytes) carries over exactly.
The speed claim carries over only partly: see the README results and
limitations.

## 9. File tour

| path | what it is |
|---|---|
| `flash_attn/reference.py` | standard attention: PyTorch (autograd reference) and NumPy (for tracemalloc) |
| `flash_attn/online_softmax.py` | online softmax, state merging, streamed softmax-times-V |
| `flash_attn/forward.py` | FA1 Algorithm 1 (`flash_attention_v1_forward`) and the FA2 forward (`flash_attention_v2_forward`), causal block skipping, paper block sizes |
| `flash_attn/backward.py` | recomputation backward (FA1 Alg. 4 / FA2 Alg. 2) |
| `flash_attn/autograd.py` | `torch.autograd.Function` wrapper for gradient checks |
| `flash_attn/c_kernel.py` | ctypes binding to the C library |
| `csrc/flash_attn.c`, `csrc/flash_attn.h` | NEON + pthreads tiled forward kernel and naive baseline |
| `tests/` | pytest suite: online softmax, forward, backward, C kernel |
| `bench/bench_runtime.py` | runtime against N for four implementations, writes `results/runtime.md` |
| `bench/bench_memory.py`, `bench/rss_probe.py` | analytic, instrumented and RSS-measured memory, writes `results/memory.md` |

## 10. Ten interview questions, with answers

**1. Is FlashAttention an approximation?**
No. It computes exactly `softmax(QKᵀ/√d)V`. The output differs from the
naive result only by floating-point rounding order. The tests here require
agreement with PyTorch to `rtol=1e-10` in float64. In practice the
differences are around `1e-15`.

**2. FlashAttention does more FLOPs than standard attention. Why is it faster?**
Attention is bound by memory traffic, not by compute. FlashAttention cuts HBM
accesses from Θ(Nd + N²) to Θ(N²d²/M). The backward pass recomputes `P`,
adding FLOPs, but avoids reading an `N × N` matrix from HBM. The paper's
GPT-2 medium measurement: more GFLOPs (75.2 versus 66.6), yet 5.7× faster
(7.3 ms versus 41.7 ms).

**3. What does it store for the backward pass, and why is that enough?**
`O` and the per-row logsumexp `L` (`O(N)`). Any tile of `P` can be rebuilt as
`exp(scale · Q_i K_jᵀ − L_i)`, and the row-sum term in the softmax gradient
equals `rowsum(dO ∘ O)`, so no `N × N` tensor is needed.

**4. Derive the rescaling factor in online softmax.**
If the running max changes from `m_old` to `m_new`, every term accumulated so
far was computed as `exp(x − m_old)`. It needs to be `exp(x − m_new)`, so it
is off by `exp(m_old − m_new)`. Multiply both `l` and `acc` by that factor
(section 3).

**5. How do you choose the block sizes?**
They must fit in on-chip memory together. The paper uses `Bc = ⌈M/4d⌉`,
`Br = min(Bc, d)`. In practice you tune them for registers, shared memory,
occupancy and tensor-core shapes. Larger blocks reduce passes over HBM but
can reduce occupancy or spill registers.

**6. What is the memory complexity, and what is still O(N²)?**
Extra memory is O(N): the logsumexp plus per-thread-block tiles. Compute is
still O(N²d). FlashAttention changes the IO and memory costs, not the FLOP
count. Sub-quadratic compute needs approximate or sparse attention, or a
different architecture.

**7. What were the main changes in FlashAttention-2?**
Fewer non-matmul FLOPs (normalise once at the end, store only `L`).
Parallelism over the sequence length (Q-block outer loop, one thread block per
Q block). Splitting work across warps by Q instead of K, so warps do not
communicate through shared memory. Causal block skipping. About 2× faster than
FA1 and 50-73% of A100 peak.

**8. How does causal masking interact with tiling?**
Tiles entirely above the diagonal are skipped, tiles below it need no mask,
and only diagonal tiles get an elementwise mask. That saves about half the
work. Rows fully masked inside a tile must not produce `exp(−∞ − (−∞)) = nan`,
so implementations guard the max shift.

**9. Why are the backward loops K/V-outer rather than Q-outer?**
`dK_j` and `dV_j` are sums over all query blocks. With K/V outer they
accumulate on chip and are written once, and parallelism is over K/V blocks.
`dQ_i` is then a sum over K/V blocks, accumulated in HBM, which needs atomics
when parallel. The alternative, Q-outer, would need atomics on both dK and dV.

**10. How would you speed up the CPU kernel in this repository?**
Use register blocking for `QKᵀ` (several query rows × several keys per
micro-kernel, as a GEMM does) to raise arithmetic intensity. Use Apple's
matrix unit through Accelerate for the tile matmuls. Use fp16/bf16 inputs.
Order work items so the heaviest causal blocks start first. The tiling and
online softmax would not change. Only the per-tile compute would.
