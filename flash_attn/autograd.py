"""torch.autograd.Function wrapper around the NumPy FlashAttention kernels.

The forward saves only Q, K, V, O and the logsumexp (O(N) extra), never P.
The backward calls the recomputation kernel. This lets the tests compare our
gradients with PyTorch autograd applied to the reference implementation.
"""

from __future__ import annotations

import torch

from flash_attn.backward import flash_attention_backward
from flash_attn.forward import flash_attention_v2_forward


class FlashAttentionFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, causal, scale, block_r, block_c):  # noqa: D102
        qn, kn, vn = (t.detach().cpu().numpy() for t in (q, k, v))
        o, lse = flash_attention_v2_forward(
            qn, kn, vn, causal=causal, scale=scale, block_r=block_r, block_c=block_c
        )
        o_t = torch.from_numpy(o).to(q.device)
        lse_t = torch.from_numpy(lse).to(q.device)
        ctx.save_for_backward(q, k, v, o_t, lse_t)
        ctx.cfg = (causal, scale, block_r, block_c)
        return o_t

    @staticmethod
    def backward(ctx, do):  # noqa: D102
        q, k, v, o, lse = ctx.saved_tensors
        causal, scale, block_r, block_c = ctx.cfg
        arrays = (t.detach().cpu().numpy() for t in (q, k, v, o, do.contiguous(), lse))
        dq, dk, dv = flash_attention_backward(
            *arrays, causal=causal, scale=scale, block_r=block_r, block_c=block_c
        )
        to = q.device
        return (
            torch.from_numpy(dq).to(to),
            torch.from_numpy(dk).to(to),
            torch.from_numpy(dv).to(to),
            None,
            None,
            None,
            None,
        )


def flash_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    causal: bool = False,
    scale: float | None = None,
    block_r: int = 64,
    block_c: int = 64,
) -> torch.Tensor:
    """Differentiable FlashAttention on (..., N, d) tensors."""
    return FlashAttentionFunction.apply(q, k, v, causal, scale, block_r, block_c)
