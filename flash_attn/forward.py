"""FlashAttention forward pass in NumPy.

Two loop orders over the same tiles are provided:

* ``flash_attention_v1_forward`` follows Algorithm 1 of Dao et al. (2022)
  line by line: the *outer* loop walks K/V blocks, the *inner* loop walks Q
  blocks, and the running statistics (m, l) and the output O live in "HBM"
  (full-size arrays) and are read, updated and written back for every tile.

* ``flash_attention_v2_forward`` uses the FlashAttention-2 order (Dao, 2023):
  the *outer* loop walks Q blocks and the inner loop walks K/V blocks, so
  (m, l, acc) stay "on chip" (local variables) for the whole inner loop, the
  accumulator is left un-normalised until the end, and only the logsumexp
  L = m + log(l) is written out for the backward pass.

Shapes: q is (..., N_q, d); k and v are (..., N_k, d). Leading dimensions
(batch, heads) are flattened and processed together inside each tile, which
does not change the tiling: each tile is still Br x Bc per (batch, head).

Causal masking is top-left aligned (query i sees keys j <= i), the same
convention as torch.nn.functional.scaled_dot_product_attention(is_causal=True).
Tiles strictly above the diagonal are skipped without any work.

Comments of the form ``# A1 L<n>`` refer to the numbered lines of Algorithm 1
in arXiv:2205.14135; ``# F2 L<n>`` refers to Algorithm 1 of arXiv:2307.08691
(v1, July 2023), whose line 10 prints diag(.)^-1 where the rescale factor
e^(m_old - m_new) is meant as a plain multiplier, as implemented here.
"""

from __future__ import annotations

import math

import numpy as np

from flash_attn.online_softmax import safe_exp_shift


def paper_block_sizes(sram_elements: int, d: int) -> tuple[int, int]:
    """Block sizes from Algorithm 1 line 1: Bc = ceil(M / 4d), Br = min(Bc, d).

    M is the on-chip memory size in *elements*. The factor 4 leaves room for
    the Q, K, V and O tiles at the same time.
    """
    bc = math.ceil(sram_elements / (4 * d))
    br = min(bc, d)
    return br, bc


def _flatten(x: np.ndarray) -> tuple[np.ndarray, tuple[int, ...]]:
    lead = x.shape[:-2]
    return x.reshape((-1,) + x.shape[-2:]), lead


def _causal_tile_mask(r0: int, r1: int, c0: int, c1: int) -> np.ndarray | None:
    """Boolean (Br, Bc) mask of *allowed* entries, or None if the tile is fully allowed."""
    if c1 - 1 <= r0:  # every column <= every row: tile entirely on/below the diagonal
        return None
    rows = np.arange(r0, r1)[:, None]
    cols = np.arange(c0, c1)[None, :]
    return cols <= rows


def _new_stats() -> dict[str, int]:
    return {"tiles_computed": 0, "tiles_skipped": 0}


def flash_attention_v1_forward(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    causal: bool = False,
    scale: float | None = None,
    block_r: int = 64,
    block_c: int = 64,
    stats: dict[str, int] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Algorithm 1 of FlashAttention (FA1 loop order). Returns (O, logsumexp)."""
    qf, lead = _flatten(q)
    kf, _ = _flatten(k)
    vf, _ = _flatten(v)
    bh, n_q, d = qf.shape
    n_k = kf.shape[1]
    scale = 1.0 / math.sqrt(d) if scale is None else scale
    dtype = np.result_type(q, k, v)
    st = stats if stats is not None else _new_stats()
    st.setdefault("tiles_computed", 0)
    st.setdefault("tiles_skipped", 0)

    # A1 L2: initialise O = 0, l = 0, m = -inf in HBM.
    o = np.zeros((bh, n_q, d), dtype=dtype)
    l = np.zeros((bh, n_q), dtype=dtype)  # noqa: E741
    m = np.full((bh, n_q), -np.inf, dtype=dtype)

    # A1 L3-4: split Q, O, l, m into Tr blocks of Br rows; K, V into Tc blocks of Bc rows.
    for c0 in range(0, n_k, block_c):  # A1 L5: for 1 <= j <= Tc
        c1 = min(c0 + block_c, n_k)
        kj = kf[:, c0:c1]  # A1 L6: load Kj, Vj from HBM to on-chip SRAM
        vj = vf[:, c0:c1]
        for r0 in range(0, n_q, block_r):  # A1 L7: for 1 <= i <= Tr
            r1 = min(r0 + block_r, n_q)
            if causal and c0 > r1 - 1:  # tile strictly above the diagonal: skip
                st["tiles_skipped"] += 1
                continue
            st["tiles_computed"] += 1
            # A1 L8: load Qi, Oi, li, mi from HBM to SRAM
            qi, oi, li, mi = qf[:, r0:r1], o[:, r0:r1], l[:, r0:r1], m[:, r0:r1]
            # A1 L9: Sij = Qi Kj^T  (scaled by 1/sqrt(d))
            s = scale * (qi @ np.swapaxes(kj, -1, -2))
            if causal:
                allowed = _causal_tile_mask(r0, r1, c0, c1)
                if allowed is not None:
                    s = np.where(allowed, s, -np.inf)
            # A1 L10: m~ij = rowmax(Sij); P~ij = exp(Sij - m~ij); l~ij = rowsum(P~ij)
            m_tilde = s.max(axis=-1)
            p_tilde = np.exp(s - safe_exp_shift(m_tilde)[..., None])
            l_tilde = p_tilde.sum(axis=-1)
            # A1 L11: m_new = max(mi, m~ij); l_new = e^(mi - m_new) li + e^(m~ij - m_new) l~ij
            m_new = np.maximum(mi, m_tilde)
            shift = safe_exp_shift(m_new)
            alpha = np.exp(mi - shift)  # rescales the old state
            beta = np.exp(m_tilde - shift)  # rescales this tile
            l_new = alpha * li + beta * l_tilde
            # A1 L12: Oi <- diag(l_new)^-1 (diag(li) e^(mi - m_new) Oi + e^(m~ij - m_new) P~ij Vj)
            l_div = np.where(l_new == 0, 1.0, l_new)
            o[:, r0:r1] = ((li * alpha)[..., None] * oi + beta[..., None] * (p_tilde @ vj)) / l_div[
                ..., None
            ]
            # A1 L13: write li <- l_new, mi <- m_new to HBM
            l[:, r0:r1] = l_new
            m[:, r0:r1] = m_new

    lse = m + np.log(l)
    return o.reshape(lead + (n_q, d)), lse.reshape(lead + (n_q,))  # A1 L16: return O


def flash_attention_v2_forward(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    causal: bool = False,
    scale: float | None = None,
    block_r: int = 64,
    block_c: int = 64,
    stats: dict[str, int] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """FlashAttention-2 forward (Q-outer loop, delayed normalisation). Returns (O, logsumexp)."""
    qf, lead = _flatten(q)
    kf, _ = _flatten(k)
    vf, _ = _flatten(v)
    bh, n_q, d = qf.shape
    n_k = kf.shape[1]
    scale = 1.0 / math.sqrt(d) if scale is None else scale
    dtype = np.result_type(q, k, v)
    st = stats if stats is not None else _new_stats()
    st.setdefault("tiles_computed", 0)
    st.setdefault("tiles_skipped", 0)

    o = np.empty((bh, n_q, d), dtype=dtype)
    lse = np.empty((bh, n_q), dtype=dtype)
    n_kv_tiles = math.ceil(n_k / block_c)

    for r0 in range(0, n_q, block_r):  # F2 L3: for 1 <= i <= Tr (parallel on a GPU)
        r1 = min(r0 + block_r, n_q)
        qi = qf[:, r0:r1]  # F2 L4: load Qi to SRAM
        # F2 L5: on-chip O_i = 0, l_i = 0, m_i = -inf
        acc = np.zeros((bh, r1 - r0, d), dtype=dtype)
        li = np.zeros((bh, r1 - r0), dtype=dtype)
        mi = np.full((bh, r1 - r0), -np.inf, dtype=dtype)
        # Causal: only key columns c <= r1 - 1 can contribute to this row block.
        kv_end = min(n_k, r1) if causal else n_k
        st["tiles_skipped"] += n_kv_tiles - math.ceil(kv_end / block_c)
        for c0 in range(0, kv_end, block_c):  # F2 L6: for 1 <= j <= Tc
            c1 = min(c0 + block_c, n_k)
            st["tiles_computed"] += 1
            kj, vj = kf[:, c0:c1], vf[:, c0:c1]  # F2 L7: load Kj, Vj
            s = scale * (qi @ np.swapaxes(kj, -1, -2))  # F2 L8: Sij = Qi Kj^T
            if causal:
                allowed = _causal_tile_mask(r0, r1, c0, c1)
                if allowed is not None:
                    s = np.where(allowed, s, -np.inf)
            # F2 L9: m_new = max(m_old, rowmax(Sij)); P~ = exp(Sij - m_new);
            #        l = e^(m_old - m_new) l + rowsum(P~)
            m_new = np.maximum(mi, s.max(axis=-1))
            shift = safe_exp_shift(m_new)
            alpha = np.exp(mi - shift)
            p = np.exp(s - shift[..., None])
            li = alpha * li + p.sum(axis=-1)
            # F2 L10: O_i = diag(e^(m_old - m_new)) O_i + P~ Vj   (no division here)
            acc = alpha[..., None] * acc + p @ vj
            mi = m_new
        # F2 L12: O_i = diag(l_i)^-1 O_i  (single normalisation at the end)
        o[:, r0:r1] = acc / li[..., None]
        # F2 L13: L_i = m_i + log(l_i)  (the only statistic the backward pass needs)
        lse[:, r0:r1] = mi + np.log(li)

    return o.reshape(lead + (n_q, d)), lse.reshape(lead + (n_q,))
