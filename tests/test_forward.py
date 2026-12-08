import math

import numpy as np
import pytest
import torch

from flash_attn import (
    attention_naive_numpy,
    flash_attention_v1_forward,
    flash_attention_v2_forward,
    paper_block_sizes,
)
from tests.conftest import make_qkv, torch_reference

FORWARDS = [flash_attention_v1_forward, flash_attention_v2_forward]
SHAPES = [  # (n_q, n_k): odd, prime, block-aligned, off-by-one, rectangular
    (1, 1),
    (17, 17),
    (63, 63),
    (64, 64),
    (65, 65),
    (127, 127),
    (200, 37),
    (37, 200),
]


@pytest.mark.parametrize("fwd", FORWARDS, ids=["v1", "v2"])
@pytest.mark.parametrize("n_q,n_k", SHAPES)
@pytest.mark.parametrize("d", [32, 64, 128])
@pytest.mark.parametrize("causal", [False, True])
def test_forward_matches_reference(rng, fwd, n_q, n_k, d, causal):
    q, k, v = make_qkv(rng, 2, 3, n_q, n_k, d)
    o_ref, lse_ref = torch_reference(q, k, v, causal)
    o, lse = fwd(q, k, v, causal=causal, block_r=32, block_c=16)
    np.testing.assert_allclose(o, o_ref, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(lse, lse_ref, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("fwd", FORWARDS, ids=["v1", "v2"])
@pytest.mark.parametrize("block_r,block_c", [(1, 1), (7, 13), (64, 64), (512, 512)])
def test_block_sizes_do_not_change_result(rng, fwd, block_r, block_c):
    q, k, v = make_qkv(rng, 1, 2, 90, 90, 32)
    for causal in (False, True):
        o_ref, _ = torch_reference(q, k, v, causal)
        o, _ = fwd(q, k, v, causal=causal, block_r=block_r, block_c=block_c)
        np.testing.assert_allclose(o, o_ref, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("fwd", FORWARDS, ids=["v1", "v2"])
def test_float32_inputs(rng, fwd):
    q, k, v = make_qkv(rng, 1, 2, 100, 100, 64, dtype=np.float32)
    o_ref, _ = torch_reference(q, k, v, True)
    o, _ = fwd(q, k, v, causal=True)
    assert o.dtype == np.float32
    np.testing.assert_allclose(o, o_ref, rtol=1e-5, atol=1e-5)


def test_matches_torch_sdpa(rng):
    q, k, v = make_qkv(rng, 2, 4, 150, 150, 64)
    for causal in (False, True):
        o_sdpa = torch.nn.functional.scaled_dot_product_attention(
            *(torch.from_numpy(x) for x in (q, k, v)), is_causal=causal
        ).numpy()
        o, _ = flash_attention_v2_forward(q, k, v, causal=causal)
        np.testing.assert_allclose(o, o_sdpa, rtol=1e-10, atol=1e-12)


def test_custom_scale(rng):
    q, k, v = make_qkv(rng, 1, 1, 40, 40, 32)
    o_ref, _ = attention_naive_numpy(q, k, v, scale=0.3)
    o, _ = flash_attention_v2_forward(q, k, v, scale=0.3, block_r=8, block_c=8)
    np.testing.assert_allclose(o, o_ref, rtol=1e-10)


@pytest.mark.parametrize("fwd", FORWARDS, ids=["v1", "v2"])
def test_causal_block_skipping(rng, fwd):
    n, b = 256, 64  # 4 x 4 tiles; 6 lie strictly above the diagonal
    q, k, v = make_qkv(rng, 1, 1, n, n, 32)
    stats = {}
    fwd(q, k, v, causal=True, block_r=b, block_c=b, stats=stats)
    assert stats == {"tiles_computed": 10, "tiles_skipped": 6}
    stats = {}
    fwd(q, k, v, causal=False, block_r=b, block_c=b, stats=stats)
    assert stats == {"tiles_computed": 16, "tiles_skipped": 0}


def test_extreme_logits_are_stable(rng):
    q, k, v = make_qkv(rng, 1, 1, 50, 50, 32)
    q *= 200.0  # logits in the thousands: exp would overflow without max subtraction
    o_ref, lse_ref = torch_reference(q, k, v, False)
    o, lse = flash_attention_v2_forward(q, k, v, block_r=8, block_c=8)
    assert np.all(np.isfinite(o))
    np.testing.assert_allclose(o, o_ref, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(lse, lse_ref, rtol=1e-12)


def test_paper_block_sizes():
    # M = 100 KB of fp32 = 25600 elements, d = 64: Bc = ceil(25600 / 256) = 100, Br = min(100, 64)
    assert paper_block_sizes(25600, 64) == (64, 100)
    assert paper_block_sizes(25600, 128) == (50, 50)
    br, bc = paper_block_sizes(1000, 64)
    assert (br, bc) == (4, math.ceil(1000 / 256))
