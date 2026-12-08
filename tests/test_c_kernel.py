import numpy as np
import pytest

from flash_attn import c_kernel
from tests.conftest import make_qkv, torch_reference

pytestmark = [
    pytest.mark.native,
    pytest.mark.skipif(not c_kernel.available(), reason="C library not built (make build)"),
]

KERNELS = {
    "tiled": lambda q, k, v, causal, threads: c_kernel.forward_tiled(
        q, k, v, causal=causal, block_r=32, block_c=48, n_threads=threads
    ),
    "naive": lambda q, k, v, causal, threads: c_kernel.forward_naive(
        q, k, v, causal=causal, n_threads=threads
    ),
}


@pytest.mark.parametrize("kernel", list(KERNELS))
@pytest.mark.parametrize(
    "n_q,n_k", [(1, 1), (17, 17), (63, 63), (65, 65), (127, 127), (200, 37), (37, 200)]
)
@pytest.mark.parametrize("d", [32, 64, 128])
@pytest.mark.parametrize("causal", [False, True])
def test_c_kernel_matches_reference(rng, kernel, n_q, n_k, d, causal):
    q, k, v = make_qkv(rng, 2, 3, n_q, n_k, d, dtype=np.float32)
    o_ref, lse_ref = torch_reference(q, k, v, causal)
    o, lse = KERNELS[kernel](q, k, v, causal, 4)
    np.testing.assert_allclose(o, o_ref, rtol=1e-5, atol=2e-6)
    np.testing.assert_allclose(lse, lse_ref, rtol=1e-5, atol=2e-6)


@pytest.mark.parametrize("d", [1, 3, 5, 20, 36])  # head dims that exercise the NEON tail loops
def test_c_kernel_odd_head_dims(rng, d):
    q, k, v = make_qkv(rng, 1, 2, 50, 50, d, dtype=np.float32)
    for causal in (False, True):
        o_ref, _ = torch_reference(q, k, v, causal)
        for kernel in KERNELS.values():
            o, _ = kernel(q, k, v, causal, 2)
            np.testing.assert_allclose(o, o_ref, rtol=1e-5, atol=2e-6)


@pytest.mark.parametrize("threads", [1, 2, 3, 8, 64])
def test_thread_counts_give_identical_output(rng, threads):
    q, k, v = make_qkv(rng, 2, 2, 300, 300, 64, dtype=np.float32)
    base, _ = c_kernel.forward_tiled(q, k, v, causal=True, n_threads=1)
    o, _ = c_kernel.forward_tiled(q, k, v, causal=True, n_threads=threads)
    # each query block is computed by exactly one thread in a fixed order -> bit-identical
    np.testing.assert_array_equal(o, base)


@pytest.mark.parametrize("block_r,block_c", [(1, 1), (16, 64), (64, 16), (1000, 1000)])
def test_c_tiled_block_sizes(rng, block_r, block_c):
    q, k, v = make_qkv(rng, 1, 2, 130, 130, 64, dtype=np.float32)
    o_ref, _ = torch_reference(q, k, v, True)
    o, _ = c_kernel.forward_tiled(q, k, v, causal=True, block_r=block_r, block_c=block_c)
    np.testing.assert_allclose(o, o_ref, rtol=1e-5, atol=2e-6)


def test_workspace_is_linear_vs_quadratic(rng):
    d, threads, br, bc = 64, 4, 64, 64
    sizes = {}
    for n in (256, 512, 1024):
        q, k, v = make_qkv(rng, 1, 1, n, n, d, dtype=np.float32)
        _, _, ws_tiled = c_kernel.forward_tiled(
            q, k, v, block_r=br, block_c=bc, n_threads=threads, return_workspace=True
        )
        _, _, ws_naive = c_kernel.forward_naive(q, k, v, n_threads=threads, return_workspace=True)
        assert ws_tiled == threads * (br * bc + br * d + 2 * br) * 4
        assert ws_naive == n * n * 4
        sizes[n] = (ws_tiled, ws_naive)
    assert sizes[1024][0] == sizes[256][0]  # independent of N (O(N) total incl. outputs)
    assert sizes[1024][1] == 16 * sizes[256][1]  # quadratic


def test_invalid_arguments_raise(rng):
    q, k, v = make_qkv(rng, 1, 1, 8, 8, 4, dtype=np.float32)
    with pytest.raises(RuntimeError, match="invalid argument"):
        c_kernel.forward_tiled(q, k, v, block_r=0)
    with pytest.raises(ValueError):
        c_kernel.forward_tiled(q[0], k[0], v[0])


@pytest.mark.slow
def test_c_kernel_long_sequence(rng):
    q, k, v = make_qkv(rng, 1, 2, 4096, 4096, 64, dtype=np.float32)
    o_ref, lse_ref = torch_reference(q, k, v, True)
    o, lse = c_kernel.forward_tiled(q, k, v, causal=True)
    np.testing.assert_allclose(o, o_ref, rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(lse, lse_ref, rtol=1e-5, atol=1e-5)
