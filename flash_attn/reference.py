"""Standard ("naive") attention: the baseline FlashAttention is compared against.

Both functions materialise the full score matrix S = scale * Q K^T and the
probability matrix P = softmax(S), each of shape (..., N_q, N_k). That is the
O(N^2) extra memory FlashAttention removes.

Causal masking is *top-left aligned*, matching
torch.nn.functional.scaled_dot_product_attention(is_causal=True):
query row i may attend to key column j only when j <= i.
"""

from __future__ import annotations

import math

import numpy as np
import torch


def attention_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    causal: bool = False,
    scale: float | None = None,
) -> torch.Tensor:
    """Textbook attention in PyTorch, differentiable with autograd.

    q: (..., N_q, d), k and v: (..., N_k, d). Returns (..., N_q, d).
    """
    d = q.shape[-1]
    scale = 1.0 / math.sqrt(d) if scale is None else scale
    s = scale * (q @ k.transpose(-2, -1))  # (..., N_q, N_k)  <- O(N^2) memory
    if causal:
        n_q, n_k = s.shape[-2], s.shape[-1]
        mask = torch.ones(n_q, n_k, dtype=torch.bool, device=q.device).tril()
        s = s.masked_fill(~mask, float("-inf"))
    p = torch.softmax(s, dim=-1)  # second O(N^2) tensor
    return p @ v


def attention_naive_numpy(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    causal: bool = False,
    scale: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Same computation in NumPy; also returns the row logsumexp.

    Used by the memory benchmark because NumPy allocations are visible to
    Python's tracemalloc, so the N x N buffers can be measured directly.
    """
    d = q.shape[-1]
    scale = 1.0 / math.sqrt(d) if scale is None else scale
    s = scale * (q @ np.swapaxes(k, -1, -2))
    if causal:
        n_q, n_k = s.shape[-2], s.shape[-1]
        s = np.where(np.tri(n_q, n_k, dtype=bool), s, -np.inf)
    m = s.max(axis=-1, keepdims=True)
    p = np.exp(s - m)
    l = p.sum(axis=-1, keepdims=True)  # noqa: E741  (l is the paper's name)
    o = (p / l) @ v
    lse = (m + np.log(l))[..., 0]
    return o, lse
