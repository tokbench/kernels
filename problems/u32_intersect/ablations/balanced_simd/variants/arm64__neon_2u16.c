// tokbench-ablation-meta: arch=arm64 requires=neon variant=2u16 hypothesis="2-stream 16-bit prefix-bucketed NEON (1 pair packed into uint16x8_t)"
#include "ablation_common.h"

#if defined(__ARM_NEON)
#include <arm_neon.h>

static void run_2u16_dense_iters(pb_abl_stream_t s[2], size_t iters) __attribute__((__noinline__));
static void run_2u16_dense_iters(pb_abl_stream_t s[2], size_t iters) {
    const uint8x16_t r1 = vld1q_u8(PB_ABL_ROT1_U16);
    const uint8x16_t r3 = vld1q_u8(PB_ABL_ROT3_U16);
    const uint8x8_t bw = {1,2,4,8, 16,32,64,128};

    const uint32_t *pa0 = s[0].pa, *pb0 = s[0].pb; uint32_t *po0 = s[0].po;
    const uint32_t *pa1 = s[1].pa, *pb1 = s[1].pb; uint32_t *po1 = s[1].po;

    do {
        uint32_t ah0 = pa0[3], bh0 = pb0[3];
        uint32_t ah1 = pa1[3], bh1 = pb1[3];

        uint32x4_t va0 = vld1q_u32(pa0), vb0 = vld1q_u32(pb0);
        uint32x4_t va1 = vld1q_u32(pa1), vb1 = vld1q_u32(pb1);

        pa0 += (ah0 <= bh0) ? 4 : 0; pb0 += (ah0 >= bh0) ? 4 : 0;
        pa1 += (ah1 <= bh1) ? 4 : 0; pb1 += (ah1 >= bh1) ? 4 : 0;

        uint16x8_t a16 = vuzp1q_u16(vreinterpretq_u16_u32(va0), vreinterpretq_u16_u32(va1));
        uint16x8_t b16 = vuzp1q_u16(vreinterpretq_u16_u32(vb0), vreinterpretq_u16_u32(vb1));

        uint16x8_t hit = vorrq_u16(
            vorrq_u16(
                vceqq_u16(a16, b16),
                vceqq_u16(a16, vreinterpretq_u16_u8(vqtbl1q_u8(vreinterpretq_u8_u16(b16), r1)))
            ),
            vorrq_u16(
                vceqq_u16(a16, vreinterpretq_u16_u32(vrev64q_u32(vreinterpretq_u32_u16(b16)))),
                vceqq_u16(a16, vreinterpretq_u16_u8(vqtbl1q_u8(vreinterpretq_u8_u16(b16), r3)))
            )
        );

        uint32_t mask8 = vaddv_u8(vand_u8(vmovn_u16(hit), bw));
        uint32_t m0 = mask8 & 0xFu;
        uint32_t m1 = mask8 >> 4;

        vst1q_u32(po0, vreinterpretq_u32_u8(vqtbl1q_u8(vreinterpretq_u8_u32(va0), vld1q_u8(PB_ABL_SHUF4[m0]))));
        vst1q_u32(po1, vreinterpretq_u32_u8(vqtbl1q_u8(vreinterpretq_u8_u32(va1), vld1q_u8(PB_ABL_SHUF4[m1]))));

        po0 += pb_abl_popcnt4(m0);
        po1 += pb_abl_popcnt4(m1);
    } while (--iters);

    s[0].pa = pa0; s[0].pb = pb0; s[0].po = po0;
    s[1].pa = pa1; s[1].pb = pb1; s[1].po = po1;
}

static void run_2u16_sparse_iters(pb_abl_stream_t s[2], size_t iters) __attribute__((__noinline__));
static void run_2u16_sparse_iters(pb_abl_stream_t s[2], size_t iters) {
    const uint8x16_t r1 = vld1q_u8(PB_ABL_ROT1_U16);
    const uint8x16_t r3 = vld1q_u8(PB_ABL_ROT3_U16);

    const uint32_t *pa0 = s[0].pa, *pb0 = s[0].pb; uint32_t *po0 = s[0].po;
    const uint32_t *pa1 = s[1].pa, *pb1 = s[1].pb; uint32_t *po1 = s[1].po;

    do {
        uint32_t ah0 = pa0[3], bh0 = pb0[3];
        uint32_t ah1 = pa1[3], bh1 = pb1[3];

        uint32x4_t va0 = vld1q_u32(pa0), vb0 = vld1q_u32(pb0);
        uint32x4_t va1 = vld1q_u32(pa1), vb1 = vld1q_u32(pb1);

        pa0 += (ah0 <= bh0) ? 4 : 0; pb0 += (ah0 >= bh0) ? 4 : 0;
        pa1 += (ah1 <= bh1) ? 4 : 0; pb1 += (ah1 >= bh1) ? 4 : 0;

        uint16x8_t a16 = vuzp1q_u16(vreinterpretq_u16_u32(va0), vreinterpretq_u16_u32(va1));
        uint16x8_t b16 = vuzp1q_u16(vreinterpretq_u16_u32(vb0), vreinterpretq_u16_u32(vb1));

        uint16x8_t hit = vorrq_u16(
            vorrq_u16(
                vceqq_u16(a16, b16),
                vceqq_u16(a16, vreinterpretq_u16_u8(vqtbl1q_u8(vreinterpretq_u8_u16(b16), r1)))
            ),
            vorrq_u16(
                vceqq_u16(a16, vreinterpretq_u16_u32(vrev64q_u32(vreinterpretq_u32_u16(b16)))),
                vceqq_u16(a16, vreinterpretq_u16_u8(vqtbl1q_u8(vreinterpretq_u8_u16(b16), r3)))
            )
        );

        uint64_t h64 = vget_lane_u64(vreinterpret_u64_u8(vmovn_u16(hit)), 0);
        if (__builtin_expect(h64 != 0ULL, 0)) {
            uint32_t h0 = (uint32_t)h64;
            uint32_t h1 = (uint32_t)(h64 >> 32);
            uint32_t m0 = (((h0 & 0x01010101u) * 0x01020408u) >> 24) & 0xFu;
            uint32_t m1 = (((h1 & 0x01010101u) * 0x01020408u) >> 24) & 0xFu;
            vst1q_u32(po0, vreinterpretq_u32_u8(vqtbl1q_u8(vreinterpretq_u8_u32(va0), vld1q_u8(PB_ABL_SHUF4[m0]))));
            vst1q_u32(po1, vreinterpretq_u32_u8(vqtbl1q_u8(vreinterpretq_u8_u32(va1), vld1q_u8(PB_ABL_SHUF4[m1]))));
            po0 += pb_abl_popcnt4(m0);
            po1 += pb_abl_popcnt4(m1);
        }
    } while (--iters);

    s[0].pa = pa0; s[0].pb = pb0; s[0].po = po0;
    s[1].pa = pa1; s[1].pb = pb1; s[1].po = po1;
}

PB_EXPORT size_t pb_u32_ablation(
    const uint32_t *a, size_t n,
    const uint32_t *b, size_t m,
    uint32_t *out
) {
    if (n < 64 || m < 64) return pb_abl_scalar_intersect(a, n, b, m, out);

    const size_t out_cap = (n < m) ? n : m;
    size_t k = 0;
    uint32_t tmp0[1028], tmp1[1028];
    int dense_mode = ((uint64_t)(a[n - 1] - a[0]) < (uint64_t)n * 32ULL) ? 1 : 0;

    for (size_t a_lo = 0; a_lo < n; a_lo += 2048) {
        size_t a_hi = (a_lo + 2048 < n) ? (a_lo + 2048) : n;
        size_t alen = a_hi - a_lo;
        size_t b_lo = pb_abl_lower_bound(b, 0, m, a[a_lo]);
        size_t b_hi = pb_abl_upper_bound(b, b_lo, m, a[a_hi - 1]);
        if (b_lo >= b_hi) continue;
        if (alen < 32 || b_hi - b_lo < 32) {
            k += pb_abl_scalar_intersect(a + a_lo, alen, b + b_lo, b_hi - b_lo, out + k);
            continue;
        }

        size_t a1 = a_lo + (alen >> 1);
        size_t b1 = pb_abl_lower_bound(b, b_lo, b_hi, a[a1]);
        size_t na0 = a1 - a_lo;
        int direct0 = (k + na0 + 4 <= out_cap);
        uint32_t *dst0 = direct0 ? (out + k) : tmp0;

        pb_abl_stream_t st[2] = {
            { a + a_lo, a + a_lo, a + a1,   b + b_lo, b + b_lo, b + b1,   dst0 },
            { a + a1,   a + a1,   a + a_hi, b + b1,   b + b1,   b + b_hi, tmp1 },
        };

        int active = pb_abl_refill_bucket(&st[0], 16) && pb_abl_refill_bucket(&st[1], 16);
        while (active) {
            size_t iters = pb_abl_safe_iters(st, 2);
            if (iters > 0) {
                if (dense_mode) run_2u16_dense_iters(st, iters);
                else            run_2u16_sparse_iters(st, iters);
            }
            for (int i = 0; i < 2; i++) {
                if ((size_t)(st[i].a_bkt_end - st[i].pa) < 4 || (size_t)(st[i].b_bkt_end - st[i].pb) < 4) {
                    if (!pb_abl_refill_bucket(&st[i], 16)) active = 0;
                }
            }
        }

        for (int i = 0; i < 2; i++) {
            if (st[i].pa < st[i].a_slab_end && st[i].pb < st[i].b_slab_end) {
                st[i].po += pb_abl_neon_tail_intersect(
                    st[i].pa, (size_t)(st[i].a_slab_end - st[i].pa),
                    st[i].pb, (size_t)(st[i].b_slab_end - st[i].pb),
                    st[i].po
                );
            }
        }

        size_t k0 = (size_t)(st[0].po - dst0);
        size_t k1 = (size_t)(st[1].po - tmp1);
        if (!direct0 && k0 > 0) memcpy(out + k, tmp0, k0 * sizeof(uint32_t));
        k += k0;
        if (k1 > 0) { memcpy(out + k, tmp1, k1 * sizeof(uint32_t)); k += k1; }
        dense_mode = ((k0 + k1) * 16 > alen) ? 1 : 0;
    }
    return k;
}
#else
PB_EXPORT size_t pb_u32_ablation(const uint32_t *a, size_t n, const uint32_t *b, size_t m, uint32_t *out) {
    return pb_abl_scalar_intersect(a, n, b, m, out);
}
#endif
