/*
 * flash_attn.c -- tiled FlashAttention forward and a naive baseline, NEON + pthreads.
 *
 * NEON intrinsics used (each checked against clang's arm_neon.h):
 *   vld1q_f32, vst1q_f32, vdupq_n_f32, vfmaq_f32, vfmaq_n_f32, vfmsq_f32,
 *   vmulq_f32, vmulq_n_f32, vaddq_f32, vaddq_s32, vminq_f32, vmaxq_f32,
 *   vaddvq_f32, vmaxvq_f32, vrndnq_f32, vcvtq_s32_f32, vshlq_n_s32,
 *   vreinterpretq_f32_s32, vcltq_f32, vbslq_f32, vsubq_f32, vdupq_n_s32.
 * NEON has no exponential instruction, so exp_neon() below evaluates exp with
 * a range reduction and a degree-5 polynomial (the Cephes expf scheme).
 */
#include "flash_attn.h"

#include <arm_neon.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>

/* ---------------------------------------------------------------- helpers */

/* exp(x) for 4 lanes. x = n ln2 + r with |r| <= ln2/2, exp(r) by the Cephes
 * polynomial, 2^n by building the float exponent bits directly. Inputs below
 * -87.33 (including -inf) return exactly 0 instead of a denormal; inputs are
 * clamped above at 88.37 (largest finite exp). Max relative error is a few
 * ULP, checked against libm expf in tests/test_c_kernel.py via the outputs. */
static inline float32x4_t exp_neon(float32x4_t x) {
    const float32x4_t lo_cut = vdupq_n_f32(-87.33654f);
    const uint32x4_t underflow = vcltq_f32(x, lo_cut);
    x = vminq_f32(x, vdupq_n_f32(88.37626f));
    x = vmaxq_f32(x, lo_cut);
    const float32x4_t n = vrndnq_f32(vmulq_n_f32(x, 1.44269504088896341f)); /* x log2(e) */
    float32x4_t r = vfmsq_f32(x, n, vdupq_n_f32(0.693359375f));               /* ln2 hi */
    r = vfmsq_f32(r, n, vdupq_n_f32(-2.12194440e-4f));                        /* ln2 lo */
    float32x4_t p = vdupq_n_f32(1.9875691500e-4f);
    p = vfmaq_f32(vdupq_n_f32(1.3981999507e-3f), p, r);
    p = vfmaq_f32(vdupq_n_f32(8.3334519073e-3f), p, r);
    p = vfmaq_f32(vdupq_n_f32(4.1665795894e-2f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.6666665459e-1f), p, r);
    p = vfmaq_f32(vdupq_n_f32(5.0000001201e-1f), p, r);
    p = vfmaq_f32(vaddq_f32(r, vdupq_n_f32(1.0f)), p, vmulq_f32(r, r)); /* 1 + r + p r^2 */
    const int32x4_t e = vshlq_n_s32(vaddq_s32(vcvtq_s32_f32(n), vdupq_n_s32(127)), 23);
    const float32x4_t y = vmulq_f32(p, vreinterpretq_f32_s32(e));
    return vbslq_f32(underflow, vdupq_n_f32(0.0f), y);
}

/* x[c] = exp(x[c] - m) for c < n; returns the sum of the new values. */
static float exp_shift_sum(float *x, int n, float m) {
    const float32x4_t mv = vdupq_n_f32(m);
    float32x4_t acc = vdupq_n_f32(0.0f);
    int c = 0;
    for (; c + 4 <= n; c += 4) {
        float32x4_t p = exp_neon(vsubq_f32(vld1q_f32(x + c), mv));
        vst1q_f32(x + c, p);
        acc = vaddq_f32(acc, p);
    }
    float sum = vaddvq_f32(acc);
    for (; c < n; c++) {
        x[c] = expf(x[c] - m);
        sum += x[c];
    }
    return sum;
}

/* dot(a, b) over d floats. */
static inline float dot_f32(const float *a, const float *b, int d) {
    float32x4_t acc0 = vdupq_n_f32(0.0f), acc1 = vdupq_n_f32(0.0f);
    int t = 0;
    for (; t + 8 <= d; t += 8) {
        acc0 = vfmaq_f32(acc0, vld1q_f32(a + t), vld1q_f32(b + t));
        acc1 = vfmaq_f32(acc1, vld1q_f32(a + t + 4), vld1q_f32(b + t + 4));
    }
    for (; t + 4 <= d; t += 4) acc0 = vfmaq_f32(acc0, vld1q_f32(a + t), vld1q_f32(b + t));
    float s = vaddvq_f32(acc0) + vaddvq_f32(acc1);
    for (; t < d; t++) s += a[t] * b[t];
    return s;
}

/* out[c] = scale * dot(qrow, k[c]) for 4 keys at once: the q row is loaded
 * once per 4 keys, which halves load traffic compared with 4 dot_f32 calls. */
static inline void dot4_f32(const float *qr, const float *k0, const float *k1, const float *k2,
                            const float *k3, int d, float scale, float *out) {
    float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
    float32x4_t a2 = vdupq_n_f32(0.0f), a3 = vdupq_n_f32(0.0f);
    int t = 0;
    for (; t + 4 <= d; t += 4) {
        float32x4_t x = vld1q_f32(qr + t);
        a0 = vfmaq_f32(a0, x, vld1q_f32(k0 + t));
        a1 = vfmaq_f32(a1, x, vld1q_f32(k1 + t));
        a2 = vfmaq_f32(a2, x, vld1q_f32(k2 + t));
        a3 = vfmaq_f32(a3, x, vld1q_f32(k3 + t));
    }
    float s0 = vaddvq_f32(a0), s1 = vaddvq_f32(a1), s2 = vaddvq_f32(a2), s3 = vaddvq_f32(a3);
    for (; t < d; t++) {
        s0 += qr[t] * k0[t];
        s1 += qr[t] * k1[t];
        s2 += qr[t] * k2[t];
        s3 += qr[t] * k3[t];
    }
    out[0] = scale * s0;
    out[1] = scale * s1;
    out[2] = scale * s2;
    out[3] = scale * s3;
}

/* scores[c] = scale * dot(qr, k[c]) for c in [0, n). */
static void row_scores(const float *qr, const float *k, int n, int d, float scale, float *scores) {
    int c = 0;
    for (; c + 4 <= n; c += 4)
        dot4_f32(qr, k + (size_t)c * d, k + (size_t)(c + 1) * d, k + (size_t)(c + 2) * d,
                 k + (size_t)(c + 3) * d, d, scale, scores + c);
    for (; c < n; c++) scores[c] = scale * dot_f32(qr, k + (size_t)c * d, d);
}

static float row_max(const float *x, int n) {
    float32x4_t mv = vdupq_n_f32(-INFINITY);
    int c = 0;
    for (; c + 4 <= n; c += 4) mv = vmaxq_f32(mv, vld1q_f32(x + c));
    float m = vmaxvq_f32(mv);
    for (; c < n; c++) m = x[c] > m ? x[c] : m;
    return m;
}

/* acc[0:d] += sum_c p[c] * v[c][0:d]. The accumulator is processed in chunks
 * of 16 floats held in 4 NEON registers across the whole c loop. */
static void accumulate_pv(float *acc, const float *p, const float *v, int n, int d) {
    int t = 0;
    for (; t + 16 <= d; t += 16) {
        float32x4_t a0 = vld1q_f32(acc + t), a1 = vld1q_f32(acc + t + 4);
        float32x4_t a2 = vld1q_f32(acc + t + 8), a3 = vld1q_f32(acc + t + 12);
        for (int c = 0; c < n; c++) {
            float pc = p[c];
            if (pc == 0.0f) continue; /* masked or underflowed */
            const float *vr = v + (size_t)c * d + t;
            a0 = vfmaq_n_f32(a0, vld1q_f32(vr), pc);
            a1 = vfmaq_n_f32(a1, vld1q_f32(vr + 4), pc);
            a2 = vfmaq_n_f32(a2, vld1q_f32(vr + 8), pc);
            a3 = vfmaq_n_f32(a3, vld1q_f32(vr + 12), pc);
        }
        vst1q_f32(acc + t, a0);
        vst1q_f32(acc + t + 4, a1);
        vst1q_f32(acc + t + 8, a2);
        vst1q_f32(acc + t + 12, a3);
    }
    for (; t + 4 <= d; t += 4) {
        float32x4_t a = vld1q_f32(acc + t);
        for (int c = 0; c < n; c++)
            if (p[c] != 0.0f) a = vfmaq_n_f32(a, vld1q_f32(v + (size_t)c * d + t), p[c]);
        vst1q_f32(acc + t, a);
    }
    for (; t < d; t++) {
        float a = acc[t];
        for (int c = 0; c < n; c++) a += p[c] * v[(size_t)c * d + t];
        acc[t] = a;
    }
}

static void scale_vec(float *x, int d, float s) {
    int t = 0;
    for (; t + 4 <= d; t += 4) vst1q_f32(x + t, vmulq_n_f32(vld1q_f32(x + t), s));
    for (; t < d; t++) x[t] *= s;
}

static int check_args(const float *q, const float *k, const float *v, const float *o,
                      const float *lse, int B, int H, int Nq, int Nk, int d, int n_threads) {
    if (!q || !k || !v || !o || !lse) return FA_EINVAL;
    if (B <= 0 || H <= 0 || Nq <= 0 || Nk <= 0 || d <= 0 || n_threads <= 0) return FA_EINVAL;
    return FA_OK;
}

/* Run worker(arg_i) on n_threads pthreads; thread 0 is the caller. */
static int run_threads(void *(*worker)(void *), void *args, size_t arg_size, int n_threads) {
    pthread_t *tids = malloc(sizeof(pthread_t) * (size_t)n_threads);
    if (!tids) return FA_ENOMEM;
    int started = 1;
    for (int t = 1; t < n_threads; t++) {
        if (pthread_create(&tids[t], NULL, worker, (char *)args + arg_size * (size_t)t) != 0)
            break;
        started++;
    }
    worker(args); /* thread 0 */
    for (int t = 1; t < started; t++) pthread_join(tids[t], NULL);
    free(tids);
    /* If some threads failed to start, the atomic work counter still lets the
     * started ones finish every work item, so the result is complete. */
    return FA_OK;
}

/* ------------------------------------------------------------ tiled kernel */

typedef struct {
    const float *q, *k, *v;
    float *o, *lse;
    int B, H, Nq, Nk, d, causal, br, bc;
    float scale;
    int n_qblocks;
    long n_items;
    atomic_long *next; /* shared work counter */
} tiled_shared;

typedef struct {
    tiled_shared *sh;
    float *s_tile; /* Br x Bc scores / probabilities */
    float *acc;    /* Br x d un-normalised output     */
    float *m, *l;  /* Br running max and running sum  */
} tiled_arg;

static void tiled_one_block(const tiled_shared *sh, const tiled_arg *a, long item) {
    const int d = sh->d, br = sh->br, bc = sh->bc, Nq = sh->Nq, Nk = sh->Nk;
    const long bh = item / sh->n_qblocks;
    const int r0 = (int)(item % sh->n_qblocks) * br;
    const int r1 = r0 + br < Nq ? r0 + br : Nq;
    const int rows = r1 - r0;
    const float *q = sh->q + ((size_t)bh * Nq + r0) * d;
    const float *k = sh->k + (size_t)bh * Nk * d;
    const float *v = sh->v + (size_t)bh * Nk * d;
    float *o = sh->o + ((size_t)bh * Nq + r0) * d;
    float *lse = sh->lse + (size_t)bh * Nq + r0;

    memset(a->acc, 0, sizeof(float) * (size_t)rows * d);
    for (int r = 0; r < rows; r++) {
        a->m[r] = -INFINITY;
        a->l[r] = 0.0f;
    }

    /* Causal block skipping: columns >= r1 are masked for every row here. */
    const int kv_end = sh->causal ? (r1 < Nk ? r1 : Nk) : Nk;

    for (int c0 = 0; c0 < kv_end; c0 += bc) {
        const int c1 = c0 + bc < Nk ? c0 + bc : Nk;
        const int cols = c1 - c0;
        const float *kj = k + (size_t)c0 * d;
        const float *vj = v + (size_t)c0 * d;
        const int needs_mask = sh->causal && (c1 - 1 > r0);

        for (int r = 0; r < rows; r++) {
            float *srow = a->s_tile + (size_t)r * bc;
            /* number of visible columns in this tile for row r0 + r */
            int vis = cols;
            if (needs_mask) {
                int lim = r0 + r - c0 + 1; /* columns c0 .. r0+r are visible */
                vis = lim < 0 ? 0 : (lim < cols ? lim : cols);
            }
            if (vis == 0) continue; /* row fully masked in this tile: contributes nothing */

            /* S_ij = scale * Q_i K_j^T (one row) */
            row_scores(q + (size_t)r * d, kj, vis, d, sh->scale, srow);

            /* online softmax update */
            const float m_old = a->m[r];
            const float tile_max = row_max(srow, vis);
            const float m_new = m_old > tile_max ? m_old : tile_max;
            const float alpha = expf(m_old - m_new); /* expf(-inf) == 0 on first tile */
            const float sum = exp_shift_sum(srow, vis, m_new);
            a->l[r] = alpha * a->l[r] + sum;
            a->m[r] = m_new;

            /* acc = diag(alpha) acc + P V_j (no division until the end) */
            float *accr = a->acc + (size_t)r * d;
            if (alpha != 1.0f) scale_vec(accr, d, alpha);
            accumulate_pv(accr, srow, vj, vis, d);
        }
    }

    for (int r = 0; r < rows; r++) {
        const float inv_l = 1.0f / a->l[r];
        float *orow = o + (size_t)r * d;
        memcpy(orow, a->acc + (size_t)r * d, sizeof(float) * (size_t)d);
        scale_vec(orow, d, inv_l);
        lse[r] = a->m[r] + logf(a->l[r]);
    }
}

static void *tiled_worker(void *p) {
    tiled_arg *a = p;
    tiled_shared *sh = a->sh;
    for (;;) {
        long item = atomic_fetch_add_explicit(sh->next, 1, memory_order_relaxed);
        if (item >= sh->n_items) break;
        tiled_one_block(sh, a, item);
    }
    return NULL;
}

int fa_forward_tiled(const float *q, const float *k, const float *v, float *o, float *lse,
                     int B, int H, int Nq, int Nk, int d, float scale, int causal,
                     int block_r, int block_c, int n_threads, size_t *workspace_bytes) {
    int rc = check_args(q, k, v, o, lse, B, H, Nq, Nk, d, n_threads);
    if (rc != FA_OK) return rc;
    if (block_r <= 0 || block_c <= 0) return FA_EINVAL;
    if (block_r > Nq) block_r = Nq;
    if (block_c > Nk) block_c = Nk;

    const int n_qblocks = (Nq + block_r - 1) / block_r;
    const long n_items = (long)B * H * n_qblocks;
    if (n_threads > n_items) n_threads = (int)n_items;

    /* One contiguous workspace: per thread S tile + acc + m + l. */
    const size_t per_thread =
        (size_t)block_r * block_c + (size_t)block_r * d + 2 * (size_t)block_r;
    const size_t ws_bytes = per_thread * (size_t)n_threads * sizeof(float);
    float *ws = malloc(ws_bytes);
    tiled_arg *args = malloc(sizeof(tiled_arg) * (size_t)n_threads);
    if (!ws || !args) {
        free(ws);
        free(args);
        return FA_ENOMEM;
    }
    atomic_long next = 0;
    tiled_shared sh = {q, k, v, o, lse, B, H, Nq, Nk, d, causal != 0, block_r, block_c,
                       scale, n_qblocks, n_items, &next};
    for (int t = 0; t < n_threads; t++) {
        float *base = ws + per_thread * (size_t)t;
        args[t].sh = &sh;
        args[t].s_tile = base;
        args[t].acc = base + (size_t)block_r * block_c;
        args[t].m = args[t].acc + (size_t)block_r * d;
        args[t].l = args[t].m + block_r;
    }
    rc = run_threads(tiled_worker, args, sizeof(tiled_arg), n_threads);
    free(args);
    free(ws);
    if (workspace_bytes) *workspace_bytes = ws_bytes;
    return rc;
}

/* ------------------------------------------------------------ naive kernel */

typedef struct {
    const float *q, *k, *v;
    float *o, *lse, *S;
    int Nq, Nk, d, causal, phase;
    float scale;
    atomic_long *next;
} naive_shared;

typedef struct {
    naive_shared *sh;
} naive_arg;

#define NAIVE_ROWS_PER_ITEM 16

static void naive_rows(const naive_shared *sh, int r0, int r1) {
    const int d = sh->d, Nk = sh->Nk;
    for (int r = r0; r < r1; r++) {
        float *srow = sh->S + (size_t)r * Nk;
        const int vis = sh->causal ? (r + 1 < Nk ? r + 1 : Nk) : Nk;
        if (sh->phase == 0) {
            /* pass 1: S = scale * Q K^T, written to the N x N buffer */
            row_scores(sh->q + (size_t)r * d, sh->k, vis, d, sh->scale, srow);
            for (int c = vis; c < Nk; c++) srow[c] = -INFINITY;
        } else if (sh->phase == 1) {
            /* pass 2: P = softmax(S) in place, read and written back */
            const float m = row_max(srow, vis);
            const float sum = exp_shift_sum(srow, vis, m);
            for (int c = vis; c < Nk; c++) srow[c] = 0.0f;
            const float inv = 1.0f / sum;
            for (int c = 0; c < vis; c++) srow[c] *= inv;
            sh->lse[r] = m + logf(sum);
        } else {
            /* pass 3: O = P V, reading P back from the N x N buffer */
            float *orow = sh->o + (size_t)r * d;
            memset(orow, 0, sizeof(float) * (size_t)d);
            accumulate_pv(orow, srow, sh->v, Nk, d);
        }
    }
}

static void *naive_worker(void *p) {
    naive_shared *sh = ((naive_arg *)p)->sh;
    const long n_items = (sh->Nq + NAIVE_ROWS_PER_ITEM - 1) / NAIVE_ROWS_PER_ITEM;
    for (;;) {
        long item = atomic_fetch_add_explicit(sh->next, 1, memory_order_relaxed);
        if (item >= n_items) break;
        int r0 = (int)item * NAIVE_ROWS_PER_ITEM;
        int r1 = r0 + NAIVE_ROWS_PER_ITEM < sh->Nq ? r0 + NAIVE_ROWS_PER_ITEM : sh->Nq;
        naive_rows(sh, r0, r1);
    }
    return NULL;
}

int fa_forward_naive(const float *q, const float *k, const float *v, float *o, float *lse,
                     int B, int H, int Nq, int Nk, int d, float scale, int causal,
                     int n_threads, size_t *workspace_bytes) {
    int rc = check_args(q, k, v, o, lse, B, H, Nq, Nk, d, n_threads);
    if (rc != FA_OK) return rc;
    const size_t s_bytes = (size_t)Nq * Nk * sizeof(float);
    float *S = malloc(s_bytes);
    naive_arg *args = malloc(sizeof(naive_arg) * (size_t)n_threads);
    if (!S || !args) {
        free(S);
        free(args);
        return FA_ENOMEM;
    }
    atomic_long next = 0;
    naive_shared sh = {q, k, v, o, lse, S, Nq, Nk, d, causal != 0, 0, scale, &next};
    for (int t = 0; t < n_threads; t++) args[t].sh = &sh;

    for (long bh = 0; bh < (long)B * H && rc == FA_OK; bh++) {
        sh.q = q + (size_t)bh * Nq * d;
        sh.k = k + (size_t)bh * Nk * d;
        sh.v = v + (size_t)bh * Nk * d;
        sh.o = o + (size_t)bh * Nq * d;
        sh.lse = lse + (size_t)bh * Nq;
        for (int phase = 0; phase < 3 && rc == FA_OK; phase++) {
            sh.phase = phase;
            atomic_store(&next, 0);
            rc = run_threads(naive_worker, args, sizeof(naive_arg), n_threads);
        }
    }
    free(args);
    free(S);
    if (workspace_bytes) *workspace_bytes = s_bytes;
    return rc;
}
