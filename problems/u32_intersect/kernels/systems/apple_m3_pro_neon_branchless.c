// tokbench-meta: target=sku:apple_m3_pro_6p6e_arm64 arch=arm64 requires=neon tier=systems model=antigravity-ai author=tokbench
#include "tokbench_abi.h"

#if defined(__ARM_NEON)
#include <arm_neon.h>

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

static const uint8_t PB_POPCNT4[16] = {
    0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4
};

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

static size_t intersect_galloping(
    const uint32_t *small, size_t n,
    const uint32_t *large, size_t m,
    uint32_t *out
) {
    size_t k = 0, j = 0;
    for (size_t i = 0; i < n && j < m; i++) {
        uint32_t target = small[i];
        if (large[j] < target) {
            size_t step = 1;
            size_t lo = j;
            while (lo + step < m && large[lo + step] < target) {
                lo += step;
                step <<= 1;
            }
            size_t hi = (lo + step < m) ? (lo + step + 1) : m;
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

size_t pb_u32_intersect(
    const uint32_t *a,
    size_t n,
    const uint32_t *b,
    size_t m,
    uint32_t *out
) {
    if (n == 0 || m == 0) return 0;

    if (n * 8 < m) return intersect_galloping(a, n, b, m, out);
    if (m * 8 < n) return intersect_galloping(b, m, a, n, out);

    size_t i = 0, j = 0, k = 0;
    const size_t out_cap = (n < m) ? n : m;
    const uint32x4_t bit_weights = {1u, 2u, 4u, 8u};

    /* Rev 2: Branchless NEON 4x4 core (zero match-branch mispredicts!) + safe guard-page tail.
     * In the interior (k + 4 <= out_cap), we unconditionally compress-store 4 lanes and advance
     * k += popcnt(mask), removing the 50%-mispredicted match branch on dense intersections. */
    while (i + 4 <= n && j + 4 <= m) {
        uint32_t a_hi = a[i + 3];
        uint32_t b_hi = b[j + 3];

        /* 8-element fast skip only when clearly disjoint (high-predictability on sparse runs) */
        if (a_hi < b[j]) {
            i += 4;
            while (i + 8 <= n && a[i + 7] < b[j]) i += 8;
            continue;
        }
        if (b_hi < a[i]) {
            j += 4;
            while (j + 8 <= m && b[j + 7] < a[i]) j += 8;
            continue;
        }

        uint32x4_t va = vld1q_u32(a + i);
        uint32x4_t vb = vld1q_u32(b + j);

        /* Broadcast-compare pattern avoids chained vextq dependencies on Apple M3 Pro */
        uint32x4_t c0 = vceqq_u32(va, vdupq_laneq_u32(vb, 0));
        uint32x4_t c1 = vceqq_u32(va, vdupq_laneq_u32(vb, 1));
        uint32x4_t c2 = vceqq_u32(va, vdupq_laneq_u32(vb, 2));
        uint32x4_t c3 = vceqq_u32(va, vdupq_laneq_u32(vb, 3));

        uint32x4_t hit = vorrq_u32(vorrq_u32(c0, c1), vorrq_u32(c2, c3));
        uint32_t mask = vaddvq_u32(vandq_u32(hit, bit_weights));

        if (k + 4 <= out_cap) {
            /* Completely branchless compress + store! */
            uint8x16_t shuf = vld1q_u8(PB_SHUF4[mask]);
            uint32x4_t packed = vreinterpretq_u32_u8(vqtbl1q_u8(vreinterpretq_u8_u32(va), shuf));
            vst1q_u32(out + k, packed);
            k += PB_POPCNT4[mask];
        } else if (mask != 0) {
            uint8x16_t shuf = vld1q_u8(PB_SHUF4[mask]);
            uint32x4_t packed = vreinterpretq_u32_u8(vqtbl1q_u8(vreinterpretq_u8_u32(va), shuf));
            uint32_t tmp[4];
            vst1q_u32(tmp, packed);
            uint32_t cnt = PB_POPCNT4[mask];
            for (uint32_t t = 0; t < cnt; t++) out[k++] = tmp[t];
        }

        i += (a_hi <= b_hi) ? 4 : 0;
        j += (b_hi <= a_hi) ? 4 : 0;
    }

    while (i < n && j < m) {
        uint32_t va = a[i];
        uint32_t vb = b[j];
        if (va == vb) {
            out[k++] = va;
            i++;
            j++;
        } else {
            i += (va < vb);
            j += (vb < va);
        }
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
