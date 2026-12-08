"""FlashAttention from scratch.

Modules
-------
reference       standard attention that materialises the N x N score matrix (PyTorch + NumPy)
online_softmax  the streaming softmax primitive FlashAttention is built on
forward         FlashAttention forward: Algorithm 1 (FA1 loop order) and the FA2 loop order
backward        FlashAttention backward with recomputation (FA1 Algorithm 4 / FA2 Algorithm 2)
autograd        torch.autograd.Function wrapper so gradients can be checked against PyTorch
c_kernel        ctypes binding to the multithreaded NEON C forward kernel (csrc/)
"""

from flash_attn.backward import flash_attention_backward
from flash_attn.forward import (
    flash_attention_v1_forward,
    flash_attention_v2_forward,
    paper_block_sizes,
)
from flash_attn.reference import attention_naive_numpy, attention_reference

__all__ = [
    "attention_naive_numpy",
    "attention_reference",
    "flash_attention_backward",
    "flash_attention_v1_forward",
    "flash_attention_v2_forward",
    "paper_block_sizes",
]
