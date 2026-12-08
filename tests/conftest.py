import numpy as np
import pytest
import torch


@pytest.fixture
def rng():
    return np.random.default_rng(1234)


def make_qkv(rng, b, h, n_q, n_k, d, dtype=np.float64):
    q = rng.standard_normal((b, h, n_q, d)).astype(dtype)
    k = rng.standard_normal((b, h, n_k, d)).astype(dtype)
    v = rng.standard_normal((b, h, n_k, d)).astype(dtype)
    return q, k, v


def torch_reference(q, k, v, causal):
    """(O, logsumexp) from PyTorch in float64, independent of our code."""
    from flash_attn.reference import attention_reference

    qt, kt, vt = (torch.from_numpy(np.asarray(x, dtype=np.float64)) for x in (q, k, v))
    o = attention_reference(qt, kt, vt, causal=causal)
    s = (qt @ kt.transpose(-2, -1)) / np.sqrt(q.shape[-1])
    if causal:
        mask = torch.ones(s.shape[-2], s.shape[-1], dtype=torch.bool).tril()
        s = s.masked_fill(~mask, float("-inf"))
    return o.numpy(), torch.logsumexp(s, dim=-1).numpy()
