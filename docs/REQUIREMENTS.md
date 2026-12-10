# flash-attention-from-scratch: requirements

This document describes what the project does in version 0.1.0.

## Purpose

To implement FlashAttention without a GPU, check it against ordinary attention and measure what
tiling changes in memory and time.

## Users

- Someone studying the FlashAttention papers who wants code that follows the algorithms.
- Someone who wants to reproduce the measurements on an Apple silicon Mac.

## Functional requirements

| ID | The code must | Where |
|---|---|---|
| F1 | provide ordinary attention as the reference | `flash_attn/reference.py` |
| F2 | provide the online softmax | `flash_attn/online_softmax.py` |
| F3 | compute the forward pass in both the FlashAttention and FlashAttention-2 loop orders, with optional causal masking | `flash_attn/forward.py` |
| F4 | compute gradients by recomputing the probabilities, usable from PyTorch autograd | `flash_attn/backward.py`, `autograd.py` |
| F5 | provide a multithreaded NEON forward kernel and a naive C baseline | `csrc/`, `flash_attn/c_kernel.py` |
| F6 | measure runtime and memory and write the results | `bench/` |

## Non-functional requirements

| ID | Requirement | How it is checked |
|---|---|---|
| N1 | Outputs match the reference | `tests/test_forward.py`, `tests/test_c_kernel.py` |
| N2 | Gradients match PyTorch | `tests/test_backward.py` |
| N3 | The C output does not depend on the number of threads | `tests/test_c_kernel.py` |
| N4 | The tiled C kernel's scratch memory depends on block size and thread count, not on sequence length | `results/memory.md` |

## Environment

Python 3.12 or later, installed through `uv`. The C kernel needs Apple silicon and `clang`; the
Python parts also run on Linux and x86-64 (`make test-py`).

## Out of scope

- GPU kernels.
- Dropout, arbitrary attention masks, fp16 and bf16.
- A backward pass in C.
- Key/value caching for decoding.
