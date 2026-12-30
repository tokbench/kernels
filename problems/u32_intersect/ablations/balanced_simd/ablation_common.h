#ifndef PB_U32_ABLATION_COMMON_H
#define PB_U32_ABLATION_COMMON_H

#include "tokbench_abi.h"
#include <stddef.h>
#include <stdint.h>
#include <string.h>

/* 16-entry byte-shuffle LUT for compressing 4 x uint32 lanes via vqtbl1q_u8. */
static const uint8_t PB_ABL_SHUF4[16][16] = {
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

/* Independent 4-lane u16 rotations within low 64-bit and high 64-bit halves. */
static const uint8_t PB_ABL_ROT1_U16[16] = {
     2, 3,  4, 5,  6, 7,  0, 1,
    10,11, 12,13, 14,15,  8, 9
};

static const uint8_t PB_ABL_ROT3_U16[16] = {
     6, 7,  0, 1,  2, 3,  4, 5,
    14,15,  8, 9, 10,11, 12,13
};

/* Independent 4-lane u8 rotations within each 32-bit lane (4 streams packed in 16B). */
static const uint8_t PB_ABL_ROT1_U8[16] = {
     1, 2, 3, 0,   5, 6, 7, 4,   9,10,11, 8,  13,14,15,12
};
static const uint8_t PB_ABL_ROT2_U8[16] = {
     2, 3, 0, 1,   6, 7, 4, 5,  10,11, 8, 9,  14,15,12,13
};
static const uint8_t PB_ABL_ROT3_U8[16] = {
     3, 0, 1, 2,   7, 4, 5, 6,  11, 8, 9,10,  15,12,13,14
};

static inline uint32_t pb_abl_popcnt4(uint32_t mask) {
    return (uint32_t)((0x4332322132212110ULL >> (mask << 2)) & 0xFu);
}

static inline size_t pb_abl_lower_bound(
    const uint32_t *arr, size_t lo, size_t hi, uint32_t target
) {
    size_t len = hi - lo;
    while (len > 1) {
        size_t half = len >> 1;
        size_t mid = lo + half;
        lo = (arr[mid] < target) ? mid : lo;
        len -= half;
    }
    return (lo < hi && arr[lo] < target) ? (lo + 1) : lo;
}

static inline size_t pb_abl_upper_bound(
    const uint32_t *arr, size_t lo, size_t hi, uint32_t target
) {
    size_t len = hi - lo;
    while (len > 1) {
        size_t half = len >> 1;
        size_t mid = lo + half;
        lo = (arr[mid] <= target) ? mid : lo;
        len -= half;
    }
    return (lo < hi && arr[lo] <= target) ? (lo + 1) : lo;
}

static inline size_t pb_abl_scalar_intersect(
    const uint32_t *a, size_t n,
    const uint32_t *b, size_t m,
    uint32_t *out
) {
    size_t i = 0, j = 0, k = 0;
    while (i < n && j < m) {
        uint32_t va = a[i], vb = b[j];
        if (va == vb) {
            out[k++] = va;
            i++;
            j++;
        } else if (va < vb) {
            i++;
        } else {
            j++;
        }
    }
    return k;
}

#if defined(__ARM_NEON)
#include <arm_neon.h>

/* Fast single-stream NEON 4x4 tail cleaner so slab-end imbalance does not
 * contaminate multi-stream ablation timings with scalar-loop noise.
 * Caller guarantees `out` has >= min(n, m) + 4 elements of writable slack
 * (satisfied by every slab's tmp[N+4] or checked direct0 buffer). */
static inline size_t pb_abl_neon_tail_intersect(
    const uint32_t *a, size_t n,
    const uint32_t *b, size_t m,
    uint32_t *out
) {
    size_t i = 0, j = 0, k = 0;
    const uint32x4_t bw = {1u, 2u, 4u, 8u};
    while (i + 4 <= n && j + 4 <= m) {
        uint32_t a_hi = a[i + 3], b_hi = b[j + 3];
        if (a_hi < b[j]) { i += 4; continue; }
        if (b_hi < a[i]) { j += 4; continue; }
        uint32x4_t va = vld1q_u32(a + i);
        uint32x4_t vb = vld1q_u32(b + j);
        uint32x4_t hit = vorrq_u32(
            vorrq_u32(vceqq_u32(va, vb), vceqq_u32(va, vextq_u32(vb, vb, 1))),
            vorrq_u32(vceqq_u32(va, vextq_u32(vb, vb, 2)), vceqq_u32(va, vextq_u32(vb, vb, 3)))
        );
        uint32_t mask = vaddvq_u32(vandq_u32(hit, bw));
        if (mask != 0) {
            uint8x16_t sh = vld1q_u8(PB_ABL_SHUF4[mask]);
            vst1q_u32(out + k, vreinterpretq_u32_u8(vqtbl1q_u8(vreinterpretq_u8_u32(va), sh)));
            k += pb_abl_popcnt4(mask);
        }
        i += (a_hi <= b_hi) ? 4 : 0;
        j += (a_hi >= b_hi) ? 4 : 0;
    }
    if (i < n && j < m) {
        k += pb_abl_scalar_intersect(a + i, n - i, b + j, m - j, out + k);
    }
    return k;
}
#else
static inline size_t pb_abl_neon_tail_intersect(
    const uint32_t *a, size_t n,
    const uint32_t *b, size_t m,
    uint32_t *out
) {
    return pb_abl_scalar_intersect(a, n, b, m, out);
}
#endif

/* Stream descriptor for per-stream prefix-bucket refilling + counted inner loops. */
typedef struct {
    const uint32_t *pa;
    const uint32_t *a_bkt_end;
    const uint32_t *a_slab_end;
    const uint32_t *pb;
    const uint32_t *b_bkt_end;
    const uint32_t *b_slab_end;
    uint32_t *po;
} pb_abl_stream_t;

/* Advance one stream to the next overlapping bucket with prefix (val >> shift).
 * Handles residual <4-element tails cleanly via scalar intersection so no
 * matches are ever dropped at bucket boundaries. Returns 1 if both streams
 * have >= 4 elements in the new bucket, 0 if the slab is finished. */
static inline int pb_abl_refill_bucket(pb_abl_stream_t *s, unsigned shift) {
    const uint32_t lo_mask = (1u << shift) - 1u;

    /* Finish any residual elements (< 4 on at least one side) in current bucket */
    if (s->pa < s->a_bkt_end && s->pb < s->b_bkt_end) {
        s->po += pb_abl_scalar_intersect(
            s->pa, (size_t)(s->a_bkt_end - s->pa),
            s->pb, (size_t)(s->b_bkt_end - s->pb),
            s->po
        );
    }
    s->pa = s->a_bkt_end;
    s->pb = s->b_bkt_end;

    for (;;) {
        if (s->pa >= s->a_slab_end || s->pb >= s->b_slab_end) {
            s->a_bkt_end = s->pa;
            s->b_bkt_end = s->pb;
            return 0;
        }
        uint32_t pa_hi = (*s->pa) >> shift;
        uint32_t pb_hi = (*s->pb) >> shift;
        if (pa_hi < pb_hi) {
            uint32_t target = pb_hi << shift;
            if (s->a_slab_end[-1] < target) {
                s->pa = s->a_slab_end;
                s->a_bkt_end = s->pa;
                s->b_bkt_end = s->pb;
                return 0;
            }
            s->pa += pb_abl_lower_bound(s->pa, 0, (size_t)(s->a_slab_end - s->pa), target);
            continue;
        }
        if (pb_hi < pa_hi) {
            uint32_t target = pa_hi << shift;
            if (s->b_slab_end[-1] < target) {
                s->pb = s->b_slab_end;
                s->a_bkt_end = s->pa;
                s->b_bkt_end = s->pb;
                return 0;
            }
            s->pb += pb_abl_lower_bound(s->pb, 0, (size_t)(s->b_slab_end - s->pb), target);
            continue;
        }

        /* Common bucket pa_hi == pb_hi; locate exclusive bucket ends */
        uint32_t bkt_max = (pa_hi << shift) | lo_mask;
        const uint32_t *ae = (s->a_slab_end[-1] <= bkt_max)
            ? s->a_slab_end
            : s->pa + pb_abl_upper_bound(s->pa, 0, (size_t)(s->a_slab_end - s->pa), bkt_max);
        const uint32_t *be = (s->b_slab_end[-1] <= bkt_max)
            ? s->b_slab_end
            : s->pb + pb_abl_upper_bound(s->pb, 0, (size_t)(s->b_slab_end - s->pb), bkt_max);

        size_t na = (size_t)(ae - s->pa);
        size_t nb = (size_t)(be - s->pb);
        if (na >= 4 && nb >= 4) {
            s->a_bkt_end = ae;
            s->b_bkt_end = be;
            return 1;
        }
        /* Tiny bucket (< 4 elems on either side): finish inline and advance */
        s->po += pb_abl_scalar_intersect(s->pa, na, s->pb, nb, s->po);
        s->pa = ae;
        s->pb = be;
    }
}

/* Compute guaranteed in-bounds iteration count across K streams (each step
 * advances at least 4 elements on either pa or pb). */
static inline size_t pb_abl_safe_iters(const pb_abl_stream_t *s, int k) {
    size_t m = SIZE_MAX;
    for (int i = 0; i < k; i++) {
        size_t ra = (size_t)(s[i].a_bkt_end - s[i].pa) >> 2;
        size_t rb = (size_t)(s[i].b_bkt_end - s[i].pb) >> 2;
        if (ra < m) m = ra;
        if (rb < m) m = rb;
    }
    return m;
}

#endif /* PB_U32_ABLATION_COMMON_H */
