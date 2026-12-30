// tokbench-meta: target=sku:apple_m3_pro_6p6e_arm64 arch=arm64 requires=neon tier=systems model=gemini-3 author=@aground5
#include "tokbench_abi.h"

#if defined(__ARM_NEON)
#include <arm_neon.h>
#include <string.h>

static const uint8_t PB_SHUF4[16][16] = {
    { 0, 1, 2, 3,  4, 5, 6, 7,  8, 9,10,11, 12,13,14,15},
    { 0, 1, 2, 3,  4, 5, 6, 7,  8, 9,10,11, 12,13,14,15},
    { 4, 5, 6, 7,  0, 1, 2, 3,  8, 9,10,11, 12,13,14,15},
    { 0, 1, 2, 3,  4, 5, 6, 7,  8, 9,10,11, 12,13,14,15},
    { 8, 9,10,11,  0, 1, 2, 3,  4, 5, 6, 7, 12,13,14,15},
    { 0, 1, 2, 3,  8, 9,10,11,  4, 5, 6, 7, 12,13,14,15},
    { 4, 5, 6, 7,  8, 9,10,11,  0, 1, 2, 3, 12,13,14,15},
    { 0, 1, 2, 3,  4, 5, 6, 7,  8, 9,10,11, 12,13,14,15},
    {12,13,14,15,  0, 1, 2, 3,  4, 5, 6, 7,  8, 9,10,11},
    { 0, 1, 2, 3, 12,13,14,15,  4, 5, 6, 7,  8, 9,10,11},
    { 4, 5, 6, 7, 12,13,14,15,  0, 1, 2, 3,  8, 9,10,11},
    { 0, 1, 2, 3,  4, 5, 6, 7, 12,13,14,15,  8, 9,10,11},
    { 8, 9,10,11, 12,13,14,15,  0, 1, 2, 3,  4, 5, 6, 7},
    { 0, 1, 2, 3,  8, 9,10,11, 12,13,14,15,  4, 5, 6, 7},
    { 4, 5, 6, 7,  8, 9,10,11, 12,13,14,15,  0, 1, 2, 3},
    { 0, 1, 2, 3,  4, 5, 6, 7,  8, 9,10,11, 12,13,14,15},
};

/* Independent 4-lane u16 rotations within low 64-bit and high 64-bit halves */
static const uint8_t PB_ROT1_U16[16] = {
    2, 3,  4, 5,  6, 7,  0, 1,
    10,11, 12,13, 14,15, 8, 9
};

static const uint8_t PB_ROT3_U16[16] = {
    6, 7,  0, 1,  2, 3,  4, 5,
    14,15, 8, 9, 10,11, 12,13
};

static inline uint32_t popcnt4(uint32_t mask) {
    return (uint32_t)((0x4332322132212110ULL >> (mask << 2)) & 0xFu);
}

static inline size_t branchless_lower_bound(const uint32_t *arr, size_t lo, size_t hi, uint32_t target) {
    size_t len = hi - lo;
    while (len > 1) {
        size_t half = len >> 1;
        size_t mid = lo + half;
        lo = (arr[mid] < target) ? mid : lo;
        len -= half;
    }
    return (lo < hi && arr[lo] < target) ? (lo + 1) : lo;
}

static inline size_t branchless_upper_bound(const uint32_t *arr, size_t lo, size_t hi, uint32_t target) {
    size_t len = hi - lo;
    while (len > 1) {
        size_t half = len >> 1;
        size_t mid = lo + half;
        lo = (arr[mid] <= target) ? mid : lo;
        len -= half;
    }
    return (lo < hi && arr[lo] <= target) ? (lo + 1) : lo;
}

static inline size_t gallop_lower_bound(const uint32_t *arr, size_t pos, size_t n, uint32_t target) {
    if (pos >= n || arr[pos] >= target) return pos;
    size_t step = 16;
    size_t lo = pos;
    while (lo + step < n && arr[lo + step] < target) {
        lo += step;
        step <<= 1;
    }
    size_t hi = (lo + step < n) ? (lo + step + 1) : n;
    return branchless_lower_bound(arr, lo, hi, target);
}

static inline size_t gallop_upper_bound(const uint32_t *arr, size_t pos, size_t n, uint32_t target) {
    if (pos >= n || arr[pos] > target) return pos;
    size_t step = 16;
    size_t lo = pos;
    while (lo + step < n && arr[lo + step] <= target) {
        lo += step;
        step <<= 1;
    }
    size_t hi = (lo + step < n) ? (lo + step + 1) : n;
    return branchless_upper_bound(arr, lo, hi, target);
}

/* Single-stream NEON 16-element leaf match check (caller guarantees lo + 16 <= m) */
static inline uint32_t neon_contains16(const uint32_t *arr, size_t lo, uint32_t target) {
    uint32x4_t vt = vdupq_n_u32(target);
    uint32x4_t c0 = vceqq_u32(vld1q_u32(arr + lo + 0), vt);
    uint32x4_t c1 = vceqq_u32(vld1q_u32(arr + lo + 4), vt);
    uint32x4_t c2 = vceqq_u32(vld1q_u32(arr + lo + 8), vt);
    uint32x4_t c3 = vceqq_u32(vld1q_u32(arr + lo + 12), vt);
    uint32x4_t h = vorrq_u32(vorrq_u32(c0, c1), vorrq_u32(c2, c3));
    return vmaxvq_u32(h) != 0u;
}

static inline size_t intersect_galloping_scalar(
    const uint32_t *small, size_t n,
    const uint32_t *large, size_t m,
    uint32_t *out
) {
    size_t k = 0, j = 0;
    for (size_t i = 0; i < n && j < m; i++) {
        uint32_t target = small[i];
        if (large[j] < target) {
            size_t step = 16;
            size_t lo = j;
            while (lo + step < m && large[lo + step] < target) {
                lo += step;
                step <<= 1;
            }
            size_t hi = (lo + step < m) ? (lo + step + 1) : m;
            size_t len = hi - lo;
            while (len > 15) {
                size_t half = len >> 1;
                size_t mid = lo + half;
                lo = (large[mid] < target) ? mid : lo;
                len -= half;
            }
            if (lo + 16 <= m) {
                uint32_t eq = neon_contains16(large, lo, target);
                out[k] = target;
                k += eq;
                j = lo;
                continue;
            }
            j = branchless_lower_bound(large, lo, hi, target);
            if (j >= m) break;
        }
        uint32_t eq = (large[j] == target);
        out[k] = target;
        k += eq;
        j += eq;
    }
    return k;
}

/* 4-way interleaved parallel galloping + branchless binary search + 16-elem NEON leaf */
static size_t intersect_galloping_batched(
    const uint32_t *small, size_t n,
    const uint32_t *large, size_t m,
    uint32_t *out
) __attribute__((__noinline__));

static size_t intersect_galloping_batched(
    const uint32_t *small, size_t n,
    const uint32_t *large, size_t m,
    uint32_t *out
) {
    if (n < 64 || m < 256) {
        return intersect_galloping_scalar(small, n, large, m, out);
    }

    size_t init_step = m / n;
    if (init_step < 16) init_step = 16;
    if (init_step > 256) init_step = 256;

    size_t out_k = 0;
    size_t base = 0;
    size_t b_base = 0;

    while (base + 64 <= n && b_base < m) {
        size_t rem = n - base;
        size_t batch = (rem > 1024) ? 1024 : (rem & ~(size_t)3u);
        size_t qlen = batch >> 2;

        const uint32_t *s0 = small + base;
        const uint32_t *s1 = s0 + qlen;
        const uint32_t *s2 = s1 + qlen;
        const uint32_t *s3 = s2 + qlen;

        size_t j0 = gallop_lower_bound(large, b_base, m, s0[0]);
        size_t j1 = gallop_lower_bound(large, j0, m, s1[0]);
        size_t j2 = gallop_lower_bound(large, j1, m, s2[0]);
        size_t j3 = gallop_lower_bound(large, j2, m, s3[0]);

        size_t lim0 = j1 < m ? j1 : m;
        size_t lim1 = j2 < m ? j2 : m;
        size_t lim2 = j3 < m ? j3 : m;
        size_t lim3 = gallop_upper_bound(large, j3, m, s3[qlen - 1]);
        b_base = lim3;

        uint32_t buf0[256], buf1[256], buf2[256], buf3[256];
        size_t k0 = 0, k1 = 0, k2 = 0, k3 = 0;

        for (size_t idx = 0; idx < qlen; idx++) {
            uint32_t t0 = s0[idx];
            uint32_t t1 = s1[idx];
            uint32_t t2 = s2[idx];
            uint32_t t3 = s3[idx];

            size_t lo0 = j0, hi0;
            size_t lo1 = j1, hi1;
            size_t lo2 = j2, hi2;
            size_t lo3 = j3, hi3;

            size_t st0 = init_step, st1 = init_step, st2 = init_step, st3 = init_step;
            if (lo0 < lim0 && large[lo0] < t0) {
                while (lo0 + st0 < lim0 && large[lo0 + st0] < t0) { lo0 += st0; st0 <<= 1; }
                hi0 = (lo0 + st0 < lim0) ? (lo0 + st0 + 1) : lim0;
            } else {
                hi0 = (lo0 < lim0) ? (lo0 + 1) : lim0;
            }
            if (lo1 < lim1 && large[lo1] < t1) {
                while (lo1 + st1 < lim1 && large[lo1 + st1] < t1) { lo1 += st1; st1 <<= 1; }
                hi1 = (lo1 + st1 < lim1) ? (lo1 + st1 + 1) : lim1;
            } else {
                hi1 = (lo1 < lim1) ? (lo1 + 1) : lim1;
            }
            if (lo2 < lim2 && large[lo2] < t2) {
                while (lo2 + st2 < lim2 && large[lo2 + st2] < t2) { lo2 += st2; st2 <<= 1; }
                hi2 = (lo2 + st2 < lim2) ? (lo2 + st2 + 1) : lim2;
            } else {
                hi2 = (lo2 < lim2) ? (lo2 + 1) : lim2;
            }
            if (lo3 < lim3 && large[lo3] < t3) {
                while (lo3 + st3 < lim3 && large[lo3 + st3] < t3) { lo3 += st3; st3 <<= 1; }
                hi3 = (lo3 + st3 < lim3) ? (lo3 + st3 + 1) : lim3;
            } else {
                hi3 = (lo3 < lim3) ? (lo3 + 1) : lim3;
            }

            size_t len0 = hi0 - lo0;
            size_t len1 = hi1 - lo1;
            size_t len2 = hi2 - lo2;
            size_t len3 = hi3 - lo3;

            if (lo0 >= m) lo0 = m - 1;
            if (lo1 >= m) lo1 = m - 1;
            if (lo2 >= m) lo2 = m - 1;
            if (lo3 >= m) lo3 = m - 1;

            while (len0 > 15 || len1 > 15 || len2 > 15 || len3 > 15) {
                size_t h0 = (len0 > 15) ? (len0 >> 1) : 0;
                size_t h1 = (len1 > 15) ? (len1 >> 1) : 0;
                size_t h2 = (len2 > 15) ? (len2 >> 1) : 0;
                size_t h3 = (len3 > 15) ? (len3 >> 1) : 0;

                lo0 = (large[lo0 + h0] < t0) ? (lo0 + h0) : lo0; len0 -= h0;
                lo1 = (large[lo1 + h1] < t1) ? (lo1 + h1) : lo1; len1 -= h1;
                lo2 = (large[lo2 + h2] < t2) ? (lo2 + h2) : lo2; len2 -= h2;
                lo3 = (large[lo3 + h3] < t3) ? (lo3 + h3) : lo3; len3 -= h3;
            }

            if (__builtin_expect(lo0 + 16 <= m && lo1 + 16 <= m && lo2 + 16 <= m && lo3 + 16 <= m, 1)) {
                uint32_t eq0 = (len0 > 0) ? neon_contains16(large, lo0, t0) : 0u;
                uint32_t eq1 = (len1 > 0) ? neon_contains16(large, lo1, t1) : 0u;
                uint32_t eq2 = (len2 > 0) ? neon_contains16(large, lo2, t2) : 0u;
                uint32_t eq3 = (len3 > 0) ? neon_contains16(large, lo3, t3) : 0u;
                buf0[k0] = t0; k0 += eq0; j0 = (len0 > 0) ? lo0 : j0;
                buf1[k1] = t1; k1 += eq1; j1 = (len1 > 0) ? lo1 : j1;
                buf2[k2] = t2; k2 += eq2; j2 = (len2 > 0) ? lo2 : j2;
                buf3[k3] = t3; k3 += eq3; j3 = (len3 > 0) ? lo3 : j3;
            } else {
                if (len0 > 0) {
                    size_t p = branchless_lower_bound(large, lo0, hi0, t0);
                    uint32_t eq = (p < lim0 && large[p] == t0);
                    buf0[k0] = t0; k0 += eq; j0 = p;
                }
                if (len1 > 0) {
                    size_t p = branchless_lower_bound(large, lo1, hi1, t1);
                    uint32_t eq = (p < lim1 && large[p] == t1);
                    buf1[k1] = t1; k1 += eq; j1 = p;
                }
                if (len2 > 0) {
                    size_t p = branchless_lower_bound(large, lo2, hi2, t2);
                    uint32_t eq = (p < lim2 && large[p] == t2);
                    buf2[k2] = t2; k2 += eq; j2 = p;
                }
                if (len3 > 0) {
                    size_t p = branchless_lower_bound(large, lo3, hi3, t3);
                    uint32_t eq = (p < lim3 && large[p] == t3);
                    buf3[k3] = t3; k3 += eq; j3 = p;
                }
            }
        }

        if (k0) { memcpy(out + out_k, buf0, k0 * sizeof(uint32_t)); out_k += k0; }
        if (k1) { memcpy(out + out_k, buf1, k1 * sizeof(uint32_t)); out_k += k1; }
        if (k2) { memcpy(out + out_k, buf2, k2 * sizeof(uint32_t)); out_k += k2; }
        if (k3) { memcpy(out + out_k, buf3, k3 * sizeof(uint32_t)); out_k += k3; }
        base += batch;
    }

    if (base < n && b_base < m) {
        out_k += intersect_galloping_scalar(small + base, n - base, large + b_base, m - b_base, out + out_k);
    }
    return out_k;
}

/* Single-stream branchless NEON 4x4 u32 intersection (guard-page safe for arbitrary out_cap) */
static size_t intersect_single_u32(
    const uint32_t *a, size_t n,
    const uint32_t *b, size_t m,
    uint32_t *out, size_t out_cap
) __attribute__((__noinline__));

static size_t intersect_single_u32(
    const uint32_t *a, size_t n,
    const uint32_t *b, size_t m,
    uint32_t *out, size_t out_cap
) {
    const uint32_t *pa = a;
    const uint32_t *pb = b;
    const uint32_t *const pa_end = a + n;
    const uint32_t *const pb_end = b + m;
    const uint32_t *const pa_lim = (n >= 4) ? (pa_end - 4) : a;
    const uint32_t *const pb_lim = (m >= 4) ? (pb_end - 4) : b;
    uint32_t *pout = out;
    uint32_t *const pout_safe = (out_cap >= 4) ? (out + out_cap - 4) : out;
    const uint32x4_t bit_weights = {1u, 2u, 4u, 8u};

    if (n >= 4 && m >= 4) {
        while (pa <= pa_lim && pb <= pb_lim) {
            uint32_t a_hi = pa[3];
            uint32_t b_hi = pb[3];
            uint32x4_t va = vld1q_u32(pa);
            uint32x4_t vb = vld1q_u32(pb);

            pa += (a_hi <= b_hi) ? 4 : 0;
            pb += (b_hi <= a_hi) ? 4 : 0;

            uint32x4_t c0 = vceqq_u32(va, vb);
            uint32x4_t c1 = vceqq_u32(va, vextq_u32(vb, vb, 1));
            uint32x4_t c2 = vceqq_u32(va, vextq_u32(vb, vb, 2));
            uint32x4_t c3 = vceqq_u32(va, vextq_u32(vb, vb, 3));

            uint32x4_t hit = vorrq_u32(vorrq_u32(c0, c1), vorrq_u32(c2, c3));
            uint32_t mask = vaddvq_u32(vandq_u32(hit, bit_weights));

            if (__builtin_expect(pout <= pout_safe && out_cap >= 4, 1)) {
                uint8x16_t shuf = vld1q_u8(PB_SHUF4[mask]);
                uint32x4_t packed = vreinterpretq_u32_u8(vqtbl1q_u8(vreinterpretq_u8_u32(va), shuf));
                vst1q_u32(pout, packed);
                pout += popcnt4(mask);
            } else if (mask != 0) {
                uint8x16_t shuf = vld1q_u8(PB_SHUF4[mask]);
                uint32x4_t packed = vreinterpretq_u32_u8(vqtbl1q_u8(vreinterpretq_u8_u32(va), shuf));
                uint32_t tmp[4];
                vst1q_u32(tmp, packed);
                uint32_t cnt = popcnt4(mask);
                for (uint32_t t = 0; t < cnt; t++) *pout++ = tmp[t];
            }
        }
    }

    while (pa < pa_end && pb < pb_end) {
        uint32_t va = *pa;
        uint32_t vb = *pb;
        if (va == vb) {
            *pout++ = va;
            pa++;
            pb++;
        } else {
            pa += (va < vb);
            pb += (vb < va);
        }
    }
    return (size_t)(pout - out);
}

typedef struct {
    const uint32_t *pa;
    const uint32_t *a_bkt_end;
    const uint32_t *a_slab_end;
    const uint32_t *pb;
    const uint32_t *b_bkt_end;
    const uint32_t *b_slab_end;
    uint32_t *po;
    uint32_t *out_base;
    size_t out_cap;
} pb_qstream_t;

/* Advance one stream to the next non-empty matching 64K-prefix bucket with >= 4 elements
 * on both sides; drains any tiny (< 4) buckets inline in scalar. Returns 1 if ready for
 * 4-stream u16 SIMD, 0 if this stream's slab is completely finished. */
static inline int refill_bucket(pb_qstream_t *s) {
    const uint32_t *pa = s->pa;
    const uint32_t *pb = s->pb;
    const uint32_t *const ae = s->a_slab_end;
    const uint32_t *const be = s->b_slab_end;
    uint32_t *po = s->po;

    while (pa < ae && pb < be) {
        uint32_t p_a = *pa >> 16;
        uint32_t p_b = *pb >> 16;
        if (p_a < p_b) {
            size_t adv = gallop_lower_bound(pa, 0, (size_t)(ae - pa), *pb);
            pa += adv;
            continue;
        }
        if (p_b < p_a) {
            size_t adv = gallop_lower_bound(pb, 0, (size_t)(be - pb), *pa);
            pb += adv;
            continue;
        }

        const uint32_t *ab_end;
        const uint32_t *bb_end;
        if ((ae[-1] >> 16) == p_a) {
            ab_end = ae;
        } else {
            uint32_t bmax = (p_a << 16) | 0xFFFFu;
            ab_end = pa + gallop_upper_bound(pa, 0, (size_t)(ae - pa), bmax);
        }
        if ((be[-1] >> 16) == p_a) {
            bb_end = be;
        } else {
            uint32_t bmax = (p_a << 16) | 0xFFFFu;
            bb_end = pb + gallop_upper_bound(pb, 0, (size_t)(be - pb), bmax);
        }

        if ((size_t)(ab_end - pa) >= 4 && (size_t)(bb_end - pb) >= 4) {
            s->pa = pa;
            s->a_bkt_end = ab_end;
            s->pb = pb;
            s->b_bkt_end = bb_end;
            s->po = po;
            return 1;
        }

        /* Drain tiny bucket (< 4 elements on at least one side) directly */
        while (pa < ab_end && pb < bb_end) {
            uint32_t va = *pa, vb = *pb;
            if (va == vb) { *po++ = va; pa++; pb++; }
            else { pa += (va < vb); pb += (vb < va); }
        }
        pa = ab_end;
        pb = bb_end;
    }

    s->pa = pa;
    s->a_bkt_end = pa;
    s->pb = pb;
    s->b_bkt_end = pb;
    s->po = po;
    return 0;
}

/* Drain remaining < 4 elements at the end of a stream's current 64K bucket, then refill */
static inline int drain_and_refill(pb_qstream_t *s) {
    const uint32_t *pa = s->pa;
    const uint32_t *pb = s->pb;
    const uint32_t *const abe = s->a_bkt_end;
    const uint32_t *const bbe = s->b_bkt_end;
    uint32_t *po = s->po;
    while (pa < abe && pb < bbe) {
        uint32_t va = *pa, vb = *pb;
        if (va == vb) { *po++ = va; pa++; pb++; }
        else { pa += (va < vb); pb += (vb < va); }
    }
    s->pa = abe;
    s->pb = bbe;
    s->po = po;
    return refill_bucket(s);
}

/* Counted zero-spill 4-stream u16 kernel (DENSE): executes exactly `iters` steps where
 * every pointer is mathematically guaranteed in-bounds -> single subs/b.ne loop counter,
 * same-order cmp flags, and paired vpaddq_u8 computing all 4 masks + 4 popcounts in 1 fmov. */
static void run_quad_u16_dense_iters(
    pb_qstream_t s[4], size_t iters
) __attribute__((__noinline__));

static void run_quad_u16_dense_iters(
    pb_qstream_t s[4], size_t iters
) {
    const uint8x16_t r1 = vld1q_u8(PB_ROT1_U16);
    const uint8x16_t r3 = vld1q_u8(PB_ROT3_U16);
    const uint8x16_t bw16 = {1u, 2u, 4u, 8u, 1u, 2u, 4u, 8u, 1u, 2u, 4u, 8u, 1u, 2u, 4u, 8u};
    const uint8x16_t ones16 = vdupq_n_u8(1u);

    const uint32_t *pa0 = s[0].pa, *pb0 = s[0].pb;
    const uint32_t *pa1 = s[1].pa, *pb1 = s[1].pb;
    const uint32_t *pa2 = s[2].pa, *pb2 = s[2].pb;
    const uint32_t *pa3 = s[3].pa, *pb3 = s[3].pb;
    uint32_t *po0 = s[0].po, *po1 = s[1].po, *po2 = s[2].po, *po3 = s[3].po;

    do {
        uint32_t ah0 = pa0[3], bh0 = pb0[3];
        uint32_t ah1 = pa1[3], bh1 = pb1[3];
        uint32_t ah2 = pa2[3], bh2 = pb2[3];
        uint32_t ah3 = pa3[3], bh3 = pb3[3];

        uint32x4_t va0 = vld1q_u32(pa0), va1 = vld1q_u32(pa1);
        uint32x4_t vb0 = vld1q_u32(pb0), vb1 = vld1q_u32(pb1);
        uint32x4_t va2 = vld1q_u32(pa2), va3 = vld1q_u32(pa3);
        uint32x4_t vb2 = vld1q_u32(pb2), vb3 = vld1q_u32(pb3);

        pa0 += (ah0 <= bh0) ? 4 : 0; pb0 += (ah0 >= bh0) ? 4 : 0;
        pa1 += (ah1 <= bh1) ? 4 : 0; pb1 += (ah1 >= bh1) ? 4 : 0;
        pa2 += (ah2 <= bh2) ? 4 : 0; pb2 += (ah2 >= bh2) ? 4 : 0;
        pa3 += (ah3 <= bh3) ? 4 : 0; pb3 += (ah3 >= bh3) ? 4 : 0;

        uint16x8_t a16_0 = vuzp1q_u16(vreinterpretq_u16_u32(va0), vreinterpretq_u16_u32(va1));
        uint16x8_t b16_0 = vuzp1q_u16(vreinterpretq_u16_u32(vb0), vreinterpretq_u16_u32(vb1));
        uint16x8_t a16_1 = vuzp1q_u16(vreinterpretq_u16_u32(va2), vreinterpretq_u16_u32(va3));
        uint16x8_t b16_1 = vuzp1q_u16(vreinterpretq_u16_u32(vb2), vreinterpretq_u16_u32(vb3));

        uint16x8_t hit0 = vorrq_u16(
            vorrq_u16(vceqq_u16(a16_0, b16_0),
                      vceqq_u16(a16_0, vreinterpretq_u16_u8(vqtbl1q_u8(vreinterpretq_u8_u16(b16_0), r1)))),
            vorrq_u16(vceqq_u16(a16_0, vreinterpretq_u16_u32(vrev64q_u32(vreinterpretq_u32_u16(b16_0)))),
                      vceqq_u16(a16_0, vreinterpretq_u16_u8(vqtbl1q_u8(vreinterpretq_u8_u16(b16_0), r3))))
        );
        uint16x8_t hit1 = vorrq_u16(
            vorrq_u16(vceqq_u16(a16_1, b16_1),
                      vceqq_u16(a16_1, vreinterpretq_u16_u8(vqtbl1q_u8(vreinterpretq_u8_u16(b16_1), r1)))),
            vorrq_u16(vceqq_u16(a16_1, vreinterpretq_u16_u32(vrev64q_u32(vreinterpretq_u32_u16(b16_1)))),
                      vceqq_u16(a16_1, vreinterpretq_u16_u8(vqtbl1q_u8(vreinterpretq_u8_u16(b16_1), r3))))
        );

        uint8x16_t hb = vuzp1q_u8(vreinterpretq_u8_u16(hit0), vreinterpretq_u8_u16(hit1));
        uint8x16_t m16 = vandq_u8(hb, bw16);
        uint8x16_t c16 = vandq_u8(hb, ones16);
        uint8x16_t p1 = vpaddq_u8(m16, c16);
        uint8x16_t p2 = vpaddq_u8(p1, p1);
        uint64_t mc = vgetq_lane_u64(vreinterpretq_u64_u8(p2), 0);

        uint32_t m0 = (uint32_t)(mc & 0xFu);
        uint32_t m1 = (uint32_t)((mc >> 8) & 0xFu);
        uint32_t m2 = (uint32_t)((mc >> 16) & 0xFu);
        uint32_t m3 = (uint32_t)((mc >> 24) & 0xFu);

        vst1q_u32(po0, vreinterpretq_u32_u8(vqtbl1q_u8(vreinterpretq_u8_u32(va0), vld1q_u8(PB_SHUF4[m0]))));
        vst1q_u32(po1, vreinterpretq_u32_u8(vqtbl1q_u8(vreinterpretq_u8_u32(va1), vld1q_u8(PB_SHUF4[m1]))));
        vst1q_u32(po2, vreinterpretq_u32_u8(vqtbl1q_u8(vreinterpretq_u8_u32(va2), vld1q_u8(PB_SHUF4[m2]))));
        vst1q_u32(po3, vreinterpretq_u32_u8(vqtbl1q_u8(vreinterpretq_u8_u32(va3), vld1q_u8(PB_SHUF4[m3]))));
        po0 += (mc >> 32) & 0xFFu;
        po1 += (mc >> 40) & 0xFFu;
        po2 += (mc >> 48) & 0xFFu;
        po3 += (mc >> 56);
    } while (--iters);

    s[0].pa = pa0; s[0].pb = pb0; s[0].po = po0;
    s[1].pa = pa1; s[1].pb = pb1; s[1].po = po1;
    s[2].pa = pa2; s[2].pb = pb2; s[2].po = po2;
    s[3].pa = pa3; s[3].pb = pb3; s[3].po = po3;
}

/* Counted zero-spill 4-stream u16 kernel (SPARSE): single uzp1 + umaxv zero-check across 16 lanes,
 * and a 100% branchless hit handler eliminating all nested match-stream branch mispredictions. */
static void run_quad_u16_sparse_iters(
    pb_qstream_t s[4], size_t iters
) __attribute__((__noinline__));

static void run_quad_u16_sparse_iters(
    pb_qstream_t s[4], size_t iters
) {
    const uint8x16_t r1 = vld1q_u8(PB_ROT1_U16);
    const uint8x16_t r3 = vld1q_u8(PB_ROT3_U16);
    const uint8x16_t bw16 = {1u, 2u, 4u, 8u, 1u, 2u, 4u, 8u, 1u, 2u, 4u, 8u, 1u, 2u, 4u, 8u};
    const uint8x16_t ones16 = vdupq_n_u8(1u);

    const uint32_t *pa0 = s[0].pa, *pb0 = s[0].pb;
    const uint32_t *pa1 = s[1].pa, *pb1 = s[1].pb;
    const uint32_t *pa2 = s[2].pa, *pb2 = s[2].pb;
    const uint32_t *pa3 = s[3].pa, *pb3 = s[3].pb;
    uint32_t *po0 = s[0].po, *po1 = s[1].po, *po2 = s[2].po, *po3 = s[3].po;

    do {
        uint32_t ah0 = pa0[3], bh0 = pb0[3];
        uint32_t ah1 = pa1[3], bh1 = pb1[3];
        uint32_t ah2 = pa2[3], bh2 = pb2[3];
        uint32_t ah3 = pa3[3], bh3 = pb3[3];

        uint32x4_t va0 = vld1q_u32(pa0), va1 = vld1q_u32(pa1);
        uint32x4_t vb0 = vld1q_u32(pb0), vb1 = vld1q_u32(pb1);
        uint32x4_t va2 = vld1q_u32(pa2), va3 = vld1q_u32(pa3);
        uint32x4_t vb2 = vld1q_u32(pb2), vb3 = vld1q_u32(pb3);

        pa0 += (ah0 <= bh0) ? 4 : 0; pb0 += (ah0 >= bh0) ? 4 : 0;
        pa1 += (ah1 <= bh1) ? 4 : 0; pb1 += (ah1 >= bh1) ? 4 : 0;
        pa2 += (ah2 <= bh2) ? 4 : 0; pb2 += (ah2 >= bh2) ? 4 : 0;
        pa3 += (ah3 <= bh3) ? 4 : 0; pb3 += (ah3 >= bh3) ? 4 : 0;

        uint16x8_t a16_0 = vuzp1q_u16(vreinterpretq_u16_u32(va0), vreinterpretq_u16_u32(va1));
        uint16x8_t b16_0 = vuzp1q_u16(vreinterpretq_u16_u32(vb0), vreinterpretq_u16_u32(vb1));
        uint16x8_t a16_1 = vuzp1q_u16(vreinterpretq_u16_u32(va2), vreinterpretq_u16_u32(va3));
        uint16x8_t b16_1 = vuzp1q_u16(vreinterpretq_u16_u32(vb2), vreinterpretq_u16_u32(vb3));

        uint16x8_t hit0 = vorrq_u16(
            vorrq_u16(vceqq_u16(a16_0, b16_0),
                      vceqq_u16(a16_0, vreinterpretq_u16_u8(vqtbl1q_u8(vreinterpretq_u8_u16(b16_0), r1)))),
            vorrq_u16(vceqq_u16(a16_0, vreinterpretq_u16_u32(vrev64q_u32(vreinterpretq_u32_u16(b16_0)))),
                      vceqq_u16(a16_0, vreinterpretq_u16_u8(vqtbl1q_u8(vreinterpretq_u8_u16(b16_0), r3))))
        );
        uint16x8_t hit1 = vorrq_u16(
            vorrq_u16(vceqq_u16(a16_1, b16_1),
                      vceqq_u16(a16_1, vreinterpretq_u16_u8(vqtbl1q_u8(vreinterpretq_u8_u16(b16_1), r1)))),
            vorrq_u16(vceqq_u16(a16_1, vreinterpretq_u16_u32(vrev64q_u32(vreinterpretq_u32_u16(b16_1)))),
                      vceqq_u16(a16_1, vreinterpretq_u16_u8(vqtbl1q_u8(vreinterpretq_u8_u16(b16_1), r3))))
        );

        uint8x16_t hb = vuzp1q_u8(vreinterpretq_u8_u16(hit0), vreinterpretq_u8_u16(hit1));
        if (__builtin_expect(vmaxvq_u32(vreinterpretq_u32_u8(hb)) != 0u, 0)) {
            uint8x16_t m16 = vandq_u8(hb, bw16);
            uint8x16_t c16 = vandq_u8(hb, ones16);
            uint8x16_t p1 = vpaddq_u8(m16, c16);
            uint8x16_t p2 = vpaddq_u8(p1, p1);
            uint64_t mc = vgetq_lane_u64(vreinterpretq_u64_u8(p2), 0);

            uint32_t m0 = (uint32_t)(mc & 0xFu);
            uint32_t m1 = (uint32_t)((mc >> 8) & 0xFu);
            uint32_t m2 = (uint32_t)((mc >> 16) & 0xFu);
            uint32_t m3 = (uint32_t)((mc >> 24) & 0xFu);

            vst1q_u32(po0, vreinterpretq_u32_u8(vqtbl1q_u8(vreinterpretq_u8_u32(va0), vld1q_u8(PB_SHUF4[m0]))));
            vst1q_u32(po1, vreinterpretq_u32_u8(vqtbl1q_u8(vreinterpretq_u8_u32(va1), vld1q_u8(PB_SHUF4[m1]))));
            vst1q_u32(po2, vreinterpretq_u32_u8(vqtbl1q_u8(vreinterpretq_u8_u32(va2), vld1q_u8(PB_SHUF4[m2]))));
            vst1q_u32(po3, vreinterpretq_u32_u8(vqtbl1q_u8(vreinterpretq_u8_u32(va3), vld1q_u8(PB_SHUF4[m3]))));
            po0 += (mc >> 32) & 0xFFu;
            po1 += (mc >> 40) & 0xFFu;
            po2 += (mc >> 48) & 0xFFu;
            po3 += (mc >> 56);
        }
    } while (--iters);

    s[0].pa = pa0; s[0].pb = pb0; s[0].po = po0;
    s[1].pa = pa1; s[1].pb = pb1; s[1].po = po1;
    s[2].pa = pa2; s[2].pb = pb2; s[2].po = po2;
    s[3].pa = pa3; s[3].pb = pb3; s[3].po = po3;
}

static inline void intersect_quad_slab(pb_qstream_t s[4], int sparse_mode) {
    int alive = refill_bucket(&s[0]) & refill_bucket(&s[1]) & refill_bucket(&s[2]) & refill_bucket(&s[3]);

    while (alive) {
        size_t m0 = (size_t)(s[0].a_bkt_end - s[0].pa);
        size_t t  = (size_t)(s[0].b_bkt_end - s[0].pb); if (t < m0) m0 = t;
        t = (size_t)(s[1].a_bkt_end - s[1].pa); if (t < m0) m0 = t;
        t = (size_t)(s[1].b_bkt_end - s[1].pb); if (t < m0) m0 = t;
        t = (size_t)(s[2].a_bkt_end - s[2].pa); if (t < m0) m0 = t;
        t = (size_t)(s[2].b_bkt_end - s[2].pb); if (t < m0) m0 = t;
        t = (size_t)(s[3].a_bkt_end - s[3].pa); if (t < m0) m0 = t;
        t = (size_t)(s[3].b_bkt_end - s[3].pb); if (t < m0) m0 = t;

        size_t safe_iters = m0 >> 2;
        if (safe_iters > 0) {
            if (sparse_mode) {
                run_quad_u16_sparse_iters(s, safe_iters);
            } else {
                run_quad_u16_dense_iters(s, safe_iters);
            }
        }

        /* Refill any stream that finished its current 64K bucket while keeping others in place */
        for (int q = 0; q < 4; q++) {
            if ((size_t)(s[q].a_bkt_end - s[q].pa) < 4 || (size_t)(s[q].b_bkt_end - s[q].pb) < 4) {
                if (!drain_and_refill(&s[q])) {
                    alive = 0;
                }
            }
        }
    }

    /* Clean up short remaining slab tails */
    for (int q = 0; q < 4; q++) {
        if (s[q].pa < s[q].a_slab_end && s[q].pb < s[q].b_slab_end) {
            size_t cur_k = (size_t)(s[q].po - s[q].out_base);
            size_t rem_cap = (s[q].out_cap > cur_k) ? (s[q].out_cap - cur_k) : 0;
            size_t add_k = intersect_single_u32(
                s[q].pa, (size_t)(s[q].a_slab_end - s[q].pa),
                s[q].pb, (size_t)(s[q].b_slab_end - s[q].pb),
                s[q].po, rem_cap
            );
            s[q].po = s[q].out_base + cur_k + add_k;
        }
    }
}

/* 3-way parallel branchless lower_bound inside [lo, hi) for quarter split points */
static inline void lower_bound3(
    const uint32_t *arr, size_t lo, size_t hi,
    uint32_t t1, uint32_t t2, uint32_t t3,
    size_t *r1, size_t *r2, size_t *r3
) {
    size_t l1 = lo, l2 = lo, l3 = lo;
    size_t len = hi - lo;
    while (len > 1) {
        size_t half = len >> 1;
        l1 = (arr[l1 + half] < t1) ? (l1 + half) : l1;
        l2 = (arr[l2 + half] < t2) ? (l2 + half) : l2;
        l3 = (arr[l3 + half] < t3) ? (l3 + half) : l3;
        len -= half;
    }
    *r1 = (l1 < hi && arr[l1] < t1) ? (l1 + 1) : l1;
    *r2 = (l2 < hi && arr[l2] < t2) ? (l2 + 1) : l2;
    *r3 = (l3 < hi && arr[l3] < t3) ? (l3 + 1) : l3;
}

size_t pb_u32_intersect(
    const uint32_t *a,
    size_t n,
    const uint32_t *b,
    size_t m,
    uint32_t *out
) {
    if (n == 0 || m == 0) return 0;

    if (n * 8 < m) return intersect_galloping_batched(a, n, b, m, out);
    if (m * 8 < n) return intersect_galloping_batched(b, m, a, n, out);

    const size_t out_cap = (n < m) ? n : m;
    if (n < 64 || m < 64) {
        return intersect_single_u32(a, n, b, m, out, out_cap);
    }

    if (n > m) {
        const uint32_t *ta = a; a = b; b = ta;
        size_t tn = n; n = m; m = tn;
    }

    const size_t MAX_SLAB = 4096;
    uint32_t tmp0[1036], tmp1[1036], tmp2[1036], tmp3[1036];
    size_t ai = 0, bi = 0, k = 0, seen_a = 0;

    while (ai < n && bi < m) {
        size_t rem = n - ai;
        size_t slab_lim = (seen_a == 0) ? 512u : MAX_SLAB;
        size_t alen = (rem > slab_lim) ? slab_lim : rem;
        size_t a_lo = ai;
        size_t a_hi = ai + alen;

        size_t b_lo = gallop_lower_bound(b, bi, m, a[a_lo]);
        if (b_lo >= m) break;
        size_t b_hi = gallop_upper_bound(b, b_lo, m, a[a_hi - 1]);
        ai = a_hi;
        bi = b_hi;

        if (b_lo >= b_hi) continue;
        size_t blen = b_hi - b_lo;

        /* Use 4-stream 64K-bucket u16 SIMD whenever average bucket occupancy >= 16 */
        size_t nbkts = (size_t)((a[a_hi - 1] >> 16) - (a[a_lo] >> 16)) + 1u;
        if (alen >= 64 && blen >= 32 && alen >= nbkts * 16u) {
            size_t q = alen >> 2;
            size_t a1 = a_lo + q;
            size_t a2 = a_lo + 2u * q;
            size_t a3 = a_lo + 3u * q;

            size_t b1, b2, b3;
            lower_bound3(b, b_lo, b_hi, a[a1], a[a2], a[a3], &b1, &b2, &b3);

            size_t na0 = a1 - a_lo;
            uint32_t *dst0 = (k + na0 + 4 <= out_cap) ? (out + k) : tmp0;

            pb_qstream_t st[4] = {
                {a + a_lo, a + a_lo, a + a1,   b + b_lo, b + b_lo, b + b1,   dst0, dst0, na0 + 4},
                {a + a1,   a + a1,   a + a2,   b + b1,   b + b1,   b + b2,   tmp1, tmp1, 1036},
                {a + a2,   a + a2,   a + a3,   b + b2,   b + b2,   b + b3,   tmp2, tmp2, 1036},
                {a + a3,   a + a3,   a + a_hi, b + b3,   b + b3,   b + b_hi, tmp3, tmp3, 1036},
            };

            int sparse_mode = (seen_a >= 256 && k * 12 < seen_a);
            intersect_quad_slab(st, sparse_mode);

            size_t k0 = (size_t)(st[0].po - dst0);
            size_t k1 = (size_t)(st[1].po - tmp1);
            size_t k2 = (size_t)(st[2].po - tmp2);
            size_t k3 = (size_t)(st[3].po - tmp3);

            if (dst0 == tmp0 && k0 > 0) {
                memcpy(out + k, tmp0, k0 * sizeof(uint32_t));
            }
            k += k0;
            if (k1 > 0) { memcpy(out + k, tmp1, k1 * sizeof(uint32_t)); k += k1; }
            if (k2 > 0) { memcpy(out + k, tmp2, k2 * sizeof(uint32_t)); k += k2; }
            if (k3 > 0) { memcpy(out + k, tmp3, k3 * sizeof(uint32_t)); k += k3; }
            seen_a += alen;
            continue;
        }

        k += intersect_single_u32(a + a_lo, alen, b + b_lo, blen, out + k, out_cap - k);
        seen_a += alen;
    }

    return k;
}
#else
size_t pb_u32_intersect(const uint32_t *a, size_t n, const uint32_t *b, size_t m, uint32_t *out) {
    size_t i = 0, j = 0, k = 0;
    while (i < n && j < m) {
        uint32_t va = a[i], vb = b[j];
        if (va == vb) { out[k++] = va; i++; j++; }
        else if (va < vb) i++;
        else j++;
    }
    return k;
}
#endif
