# flash-attention-from-scratch: design

The theory is in [EXPLAINED.md](../EXPLAINED.md). This document describes how the code is organised.

## Tiled forward pass (FlashAttention-2 order)

```mermaid
flowchart TD
    Q[Take a block of query rows] --> K[Take the next block of K and V]
    K --> S[Score the tile]
    S --> U[Update running max, running sum and output]
    U --> M{More K/V blocks?}
    M -->|yes| K
    M -->|no| N[Divide by the sum and store the logsumexp]
```

## Modules

| File | Responsibility |
|---|---|
| `flash_attn/reference.py` | attention with the full score matrix |
| `flash_attn/online_softmax.py` | running max and sum, and how to merge them |
| `flash_attn/forward.py` | the two NumPy loop orders |
| `flash_attn/backward.py` | gradients, recomputing each tile |
| `flash_attn/autograd.py` | `torch.autograd.Function` wrapper (computes on the CPU in NumPy) |
| `flash_attn/c_kernel.py` | `ctypes` binding |
| `csrc/flash_attn.c`, `.h` | NEON kernels and threads |
| `bench/` | runtime and memory measurements |

## C kernel

- Arrays are `[batch, heads, positions, dim]`, fp32 and contiguous.
- A work item is one (batch, head, query block). Threads take items from an atomic counter.
- Each thread has one score tile, one output accumulator and two short vectors.
- With causal masking, tiles above the diagonal are not visited.
- `exp` is a vectorised polynomial approximation.
- Functions return 0, `FA_EINVAL` or `FA_ENOMEM`; the Python binding raises an error.

## Decisions and trade-offs

- NumPy for the algorithms: readable and measurable with `tracemalloc`, but slow.
- Both loop orders, to show how the paper's order differs from the one that parallelises well.
- Plain NEON dot products instead of Accelerate: a fair comparison with the naive C kernel, but
  slower than PyTorch.
