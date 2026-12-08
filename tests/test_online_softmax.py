import numpy as np
import pytest

from flash_attn.online_softmax import (
    merge_states,
    online_softmax,
    online_softmax_matmul,
    online_softmax_stats,
    safe_exp_shift,
    softmax_stable,
)


@pytest.mark.parametrize("n", [1, 2, 7, 64, 100])
@pytest.mark.parametrize("block", [1, 3, 16, 128])
def test_online_softmax_matches_two_pass(rng, n, block):
    x = rng.standard_normal((5, n)) * 4
    np.testing.assert_allclose(online_softmax(x, block), softmax_stable(x), rtol=1e-12, atol=1e-15)


def test_stats_are_max_and_sum_exp(rng):
    x = rng.standard_normal((3, 50))
    m, l = online_softmax_stats(x, block=7)  # noqa: E741
    np.testing.assert_allclose(m, x.max(-1))
    np.testing.assert_allclose(l, np.exp(x - x.max(-1, keepdims=True)).sum(-1), rtol=1e-12)


def test_large_values_do_not_overflow():
    x = np.array([[1000.0, 1001.0, 999.0, -1000.0]])
    out = online_softmax(x, block=1)
    assert np.all(np.isfinite(out))
    np.testing.assert_allclose(out, softmax_stable(x), rtol=1e-12)
    # The naive formula overflows: exp(1000) = inf -> nan. The online one does not.
    with np.errstate(over="ignore", invalid="ignore"):
        naive = np.exp(x) / np.exp(x).sum()
    assert not np.all(np.isfinite(naive))


def test_masked_chunk_contributes_nothing():
    x = np.array([[0.5, -np.inf, -np.inf, -np.inf, 2.0]])
    # block 2 makes the middle chunk entirely -inf: m = -inf there, must not produce nan
    out = online_softmax(x, block=2)
    np.testing.assert_allclose(out, softmax_stable(x), rtol=1e-12)
    assert out[0, 1] == 0.0


def test_safe_exp_shift():
    m = np.array([-np.inf, 1.5])
    np.testing.assert_array_equal(safe_exp_shift(m), [0.0, 1.5])


def test_merge_is_associative_and_commutative(rng):
    chunks = [rng.standard_normal(9) * 3 for _ in range(3)]
    states = [(c.max(), np.exp(c - c.max()).sum()) for c in chunks]
    left = merge_states(*merge_states(*states[0], *states[1]), *states[2])
    right = merge_states(*states[0], *merge_states(*states[1], *states[2]))
    swapped = merge_states(*states[2], *merge_states(*states[1], *states[0]))
    full = np.concatenate(chunks)
    for m, l in (left, right, swapped):  # noqa: E741
        assert m == pytest.approx(full.max())
        assert l == pytest.approx(np.exp(full - full.max()).sum(), rel=1e-12)


@pytest.mark.parametrize("block", [1, 5, 32, 1000])
def test_online_softmax_matmul(rng, block):
    x = rng.standard_normal((4, 77)) * 3
    v = rng.standard_normal((77, 6))
    np.testing.assert_allclose(
        online_softmax_matmul(x, v, block), softmax_stable(x) @ v, rtol=1e-11, atol=1e-13
    )


def test_worked_example_from_explained_md():
    """The numeric example walked through in EXPLAINED.md section 3."""
    x = np.array([[1.0, 3.0, 2.0, 5.0]])
    m, l = online_softmax_stats(x, block=2)  # noqa: E741
    assert m[0] == 5.0
    assert l[0] == pytest.approx(np.exp(-4) + np.exp(-2) + np.exp(-3) + 1.0)
    assert l[0] == pytest.approx(1.2034, abs=1e-4)
    np.testing.assert_allclose(online_softmax(x, 2), [[0.0152, 0.1125, 0.0414, 0.8310]], atol=1e-4)


def test_worked_example_weighted_sum_from_explained_md():
    """EXPLAINED.md section 3: the same row with values v = [10, 20, 30, 40]."""
    x = np.array([[1.0, 3.0, 2.0, 5.0]])
    v = np.array([[10.0], [20.0], [30.0], [40.0]])
    out = online_softmax_matmul(x, v, block=2)
    assert out[0, 0] == pytest.approx(36.8806, abs=1e-4)
    # logsumexp = m + log(l) = 5 + log(1.2034)
    m, l = online_softmax_stats(x, block=2)  # noqa: E741
    assert (m + np.log(l))[0] == pytest.approx(5.1852, abs=1e-4)
