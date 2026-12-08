"""FlashAttention backward pass with recomputation, in NumPy.

Standard attention backward reads the stored N x N probability matrix P.
FlashAttention does not store P; it stores only O and the per-row logsumexp
L = m + log(l) (O(N) numbers) and *recomputes* each tile of P from Q, K and L
on the fly:  P_ij = exp(scale * Q_i K_j^T - L_i).

The loop order is the one in Algorithm 4 (Appendix B.4) of arXiv:2205.14135
and Algorithm 2 of arXiv:2307.08691 (``# F2B L<n>`` comments refer to its
lines): the outer loop walks K/V blocks (so dK_j, dV_j accumulate on chip),
the inner loop walks Q blocks and accumulates into dQ in "HBM". Following
FA2, only L is stored (not m and l separately) and D = rowsum(dO * O) is
computed once up front (FA2 Algorithm 2 line 4).
Dropout (FA1 Algorithm 4 lines 1, 14-15, 18) is not implemented.

Gradient formulas (per tile, with D_i = rowsum(dO_i * O_i)):
    dV_j += P_ij^T dO_i
    dP_ij = dO_i V_j^T
    dS_ij = P_ij * (dP_ij - D_i)          (softmax Jacobian, using D = rowsum(P * dP))
    dQ_i += scale * dS_ij K_j
    dK_j += scale * dS_ij^T Q_i
"""

from __future__ import annotations

import math

import numpy as np

from flash_attn.forward import _causal_tile_mask, _flatten


def flash_attention_backward(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    o: np.ndarray,
    do: np.ndarray,
    lse: np.ndarray,
    causal: bool = False,
    scale: float | None = None,
    block_r: int = 64,
    block_c: int = 64,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (dQ, dK, dV) given the forward output O and its logsumexp."""
    qf, lead = _flatten(q)
    kf, _ = _flatten(k)
    vf, _ = _flatten(v)
    of, _ = _flatten(o)
    dof, _ = _flatten(do)
    lsef = lse.reshape(qf.shape[0], -1)
    bh, n_q, d = qf.shape
    n_k = kf.shape[1]
    scale = 1.0 / math.sqrt(d) if scale is None else scale
    dtype = np.result_type(q, k, v, do)

    # F2B L4: D_i = rowsum(dO_i * O_i): equal to rowsum(P * dP) but costs O(N d), not O(N^2).
    delta = (dof * of).sum(axis=-1)

    dq = np.zeros((bh, n_q, d), dtype=dtype)
    dk = np.zeros((bh, n_k, d), dtype=dtype)
    dv = np.zeros((bh, n_k, d), dtype=dtype)

    for c0 in range(0, n_k, block_c):  # outer loop over K/V tiles
        c1 = min(c0 + block_c, n_k)
        kj, vj = kf[:, c0:c1], vf[:, c0:c1]
        dkj = np.zeros((bh, c1 - c0, d), dtype=dtype)  # on-chip accumulators
        dvj = np.zeros((bh, c1 - c0, d), dtype=dtype)
        # Causal: rows r < c0 cannot see any column of this tile; start at the
        # first row block that contains row c0.
        r_start = (c0 // block_r) * block_r if causal else 0
        for r0 in range(r_start, n_q, block_r):  # inner loop over Q tiles
            r1 = min(r0 + block_r, n_q)
            qi, doi = qf[:, r0:r1], dof[:, r0:r1]
            s = scale * (qi @ np.swapaxes(kj, -1, -2))
            if causal:
                allowed = _causal_tile_mask(r0, r1, c0, c1)
                if allowed is not None:
                    s = np.where(allowed, s, -np.inf)
            # F2B L11: recompute P from the stored logsumexp instead of reading a stored P
            p = np.exp(s - lsef[:, r0:r1, None])
            dvj += np.swapaxes(p, -1, -2) @ doi  # F2B L12
            dp = doi @ np.swapaxes(vj, -1, -2)  # F2B L13
            ds = p * (dp - delta[:, r0:r1, None])  # F2B L14
            dq[:, r0:r1] += scale * (ds @ kj)  # F2B L15 (accumulate into dQ in HBM)
            dkj += scale * (np.swapaxes(ds, -1, -2) @ qi)  # F2B L16
        dk[:, c0:c1] = dkj  # F2B L18: write dK_j, dV_j once per K/V tile
        dv[:, c0:c1] = dvj

    return (
        dq.reshape(lead + (n_q, d)),
        dk.reshape(lead + (n_k, d)),
        dv.reshape(lead + (n_k, d)),
    )
