import numpy as np
import pytest
import torch

from flash_attn import flash_attention_backward, flash_attention_v2_forward
from flash_attn.autograd import flash_attention
from flash_attn.reference import attention_reference
from tests.conftest import make_qkv


def reference_grads(q, k, v, do, causal, scale=None):
    qt, kt, vt = (torch.tensor(x, requires_grad=True) for x in (q, k, v))
    attention_reference(qt, kt, vt, causal=causal, scale=scale).backward(torch.from_numpy(do))
    return qt.grad.numpy(), kt.grad.numpy(), vt.grad.numpy()


@pytest.mark.parametrize("n_q,n_k", [(1, 1), (33, 33), (64, 64), (100, 100), (70, 45), (45, 70)])
@pytest.mark.parametrize("d", [32, 64, 128])
@pytest.mark.parametrize("causal", [False, True])
def test_backward_matches_autograd(rng, n_q, n_k, d, causal):
    q, k, v = make_qkv(rng, 2, 2, n_q, n_k, d)
    do = rng.standard_normal(q.shape)
    o, lse = flash_attention_v2_forward(q, k, v, causal=causal, block_r=16, block_c=32)
    grads = flash_attention_backward(q, k, v, o, do, lse, causal=causal, block_r=16, block_c=32)
    for name, got, ref in zip("qkv", grads, reference_grads(q, k, v, do, causal), strict=True):
        np.testing.assert_allclose(got, ref, rtol=1e-9, atol=1e-11, err_msg=f"d{name}")


@pytest.mark.parametrize("block_r,block_c", [(1, 1), (5, 11), (128, 128)])
def test_backward_block_sizes(rng, block_r, block_c):
    q, k, v = make_qkv(rng, 1, 1, 57, 57, 32)
    do = rng.standard_normal(q.shape)
    for causal in (False, True):
        o, lse = flash_attention_v2_forward(q, k, v, causal=causal)
        grads = flash_attention_backward(
            q, k, v, o, do, lse, causal=causal, block_r=block_r, block_c=block_c
        )
        for got, ref in zip(grads, reference_grads(q, k, v, do, causal), strict=True):
            np.testing.assert_allclose(got, ref, rtol=1e-9, atol=1e-11)


def test_autograd_function_end_to_end(rng):
    q, k, v = make_qkv(rng, 2, 3, 80, 80, 64)
    tensors = [torch.tensor(x, requires_grad=True) for x in (q, k, v)]
    out = flash_attention(*tensors, causal=True, block_r=32, block_c=16)
    loss = (out**2).sum()
    loss.backward()
    ref_t = [torch.tensor(x, requires_grad=True) for x in (q, k, v)]
    (attention_reference(*ref_t, causal=True) ** 2).sum().backward()
    for got, ref in zip(tensors, ref_t, strict=True):
        torch.testing.assert_close(got.grad, ref.grad, rtol=1e-9, atol=1e-11)


def test_gradcheck_small():
    """Finite-difference check of our analytic backward (float64)."""
    torch.manual_seed(0)
    q, k, v = (torch.randn(1, 1, 9, 4, dtype=torch.float64, requires_grad=True) for _ in range(3))
    for causal in (False, True):
        assert torch.autograd.gradcheck(
            lambda a, b, c, cz=causal: flash_attention(a, b, c, causal=cz, block_r=4, block_c=3),
            (q, k, v),
        )
