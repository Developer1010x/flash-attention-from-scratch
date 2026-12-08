/*
 * flash_attn.h -- FlashAttention forward pass on the CPU (Apple silicon, NEON).
 *
 * Layout: q is [B][H][Nq][d], k and v are [B][H][Nk][d], o is [B][H][Nq][d],
 * lse is [B][H][Nq]; all float32, contiguous, row-major.
 * Causal masking is top-left aligned: query i attends to keys j <= i.
 *
 * Both entry points return 0 on success, FA_EINVAL for bad arguments and
 * FA_ENOMEM if a workspace allocation fails. If workspace_bytes is non-NULL
 * it receives the number of bytes of scratch memory the call allocated
 * (excluding the caller-owned q/k/v/o/lse buffers).
 */
#ifndef FLASH_ATTN_H
#define FLASH_ATTN_H

#include <stddef.h>

#define FA_OK 0
#define FA_EINVAL 1
#define FA_ENOMEM 2

/* Tiled, fused forward (FlashAttention-2 loop order). One work item is one
 * (batch, head, query-block); work items are handed out to n_threads
 * pthreads through an atomic counter. Extra memory: per thread one Br x Bc
 * score tile, one Br x d accumulator and two length-Br vectors -> O(N) total. */
int fa_forward_tiled(const float *q, const float *k, const float *v, float *o, float *lse,
                     int B, int H, int Nq, int Nk, int d, float scale, int causal,
                     int block_r, int block_c, int n_threads, size_t *workspace_bytes);

/* Standard attention: materialises the full Nq x Nk score matrix for one
 * (batch, head) at a time, in three separate passes (S = QK^T, softmax in
 * place, O = PV), each parallelised over rows. Extra memory: O(N^2). */
int fa_forward_naive(const float *q, const float *k, const float *v, float *o, float *lse,
                     int B, int H, int Nq, int Nk, int d, float scale, int causal,
                     int n_threads, size_t *workspace_bytes);

#endif /* FLASH_ATTN_H */
