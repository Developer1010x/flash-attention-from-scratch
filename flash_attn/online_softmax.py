"""Online (streaming) softmax: the primitive FlashAttention is built on.

A softmax over a row x needs two reductions, m = max(x) and l = sum(exp(x - m)).
Milakov & Gimelshein (2018) showed both can be computed in a single pass over
chunks of x by keeping a running pair (m, l) and rescaling l whenever m grows:

    m_new = max(m_old, max(chunk))
    l_new = exp(m_old - m_new) * l_old + sum(exp(chunk - m_new))

FlashAttention extends the same rescaling to the weighted sum softmax(x) @ V,
which is what lets it process K/V one tile at a time without ever holding a
full row of scores.
"""

from __future__ import annotations

import numpy as np


def softmax_stable(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """Two-pass "safe" softmax: subtract the max before exponentiating."""
    m = np.max(x, axis=axis, keepdims=True)
    e = np.exp(x - m)
    return e / np.sum(e, axis=axis, keepdims=True)


def safe_exp_shift(m: np.ndarray) -> np.ndarray:
    """Replace -inf maxima by 0 so exp(x - m) never evaluates (-inf) - (-inf) = nan.

    A row whose entries are all masked has max -inf; with the shift set to 0
    every exp(-inf - 0) is exactly 0, which is the correct contribution.
    """
    return np.where(np.isneginf(m), 0.0, m)


def merge_states(
    m_a: np.ndarray, l_a: np.ndarray, m_b: np.ndarray, l_b: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Combine two partial (max, sum-of-exp) states into one.

    This is associative and commutative, so chunks can be reduced in any order
    (the property FlashAttention-2 and split-KV / "flash decoding" rely on).
    """
    m = np.maximum(m_a, m_b)
    shift = safe_exp_shift(m)
    l = np.exp(m_a - shift) * l_a + np.exp(m_b - shift) * l_b  # noqa: E741
    return m, l


def online_softmax_stats(x: np.ndarray, block: int) -> tuple[np.ndarray, np.ndarray]:
    """Single pass over the last axis in chunks of `block`; returns (m, l)."""
    shape = x.shape[:-1]
    m = np.full(shape, -np.inf, dtype=x.dtype)
    l = np.zeros(shape, dtype=x.dtype)  # noqa: E741
    for start in range(0, x.shape[-1], block):
        chunk = x[..., start : start + block]
        m_chunk = chunk.max(axis=-1)
        l_chunk = np.exp(chunk - safe_exp_shift(m_chunk)[..., None]).sum(axis=-1)
        m, l = merge_states(m, l, m_chunk, l_chunk)  # noqa: E741
    return m, l


def online_softmax(x: np.ndarray, block: int) -> np.ndarray:
    """Softmax over the last axis computed from streamed (m, l) statistics."""
    m, l = online_softmax_stats(x, block)  # noqa: E741
    return np.exp(x - m[..., None]) / l[..., None]


def online_softmax_matmul(x: np.ndarray, v: np.ndarray, block: int) -> np.ndarray:
    """softmax(x) @ v in one pass over chunks, never normalising until the end.

    x: (..., n), v: (n, d). The un-normalised accumulator `acc` is rescaled by
    exp(m_old - m_new) whenever the running max increases; dividing by l at the
    end gives the exact result. This is the FlashAttention-2 inner loop for a
    single query row.
    """
    shape = x.shape[:-1]
    m = np.full(shape, -np.inf, dtype=x.dtype)
    l = np.zeros(shape, dtype=x.dtype)  # noqa: E741
    acc = np.zeros(shape + (v.shape[-1],), dtype=np.result_type(x, v))
    for start in range(0, x.shape[-1], block):
        chunk = x[..., start : start + block]
        m_new = np.maximum(m, chunk.max(axis=-1))
        shift = safe_exp_shift(m_new)
        alpha = np.exp(m - shift)
        p = np.exp(chunk - shift[..., None])
        l = alpha * l + p.sum(axis=-1)  # noqa: E741
        acc = alpha[..., None] * acc + p @ v[start : start + block]
        m = m_new
    return acc / l[..., None]
