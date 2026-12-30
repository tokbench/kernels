// tokbench-ablation-meta: arch=arm64 requires=neon variant=4u16_umov hypothesis="Single-variable ablation of 4u16_addp: NEON lane-extract (umov) vs scalar ldr for pointer advance"
#include "ablation_common.h"

#if defined(__ARM_NEON)
#include <arm_neon.h>

static void run_4u16_umov_dense_iters(pb_abl_stream_t s[4], size_t iters) __attribute__((__noinline__));
static void run_4u16_umov_dense_iters(pb_abl_stream_t s[4], size_t iters) {
    const uint8x16_t r1 = vld1q_u8(PB_ABL_ROT1_U16);
    const uint8x16_t r3 = vld1q_u8(PB_ABL_ROT3_U16);
    const uint8x16_t bw16 = {1,2,4,8, 1,2,4,8, 1,2,4,8, 1,2,4,8};
    const uint8x16_t ones = vdupq_n_u8(1);

    const uint32_t *pa0 = s[0].pa, *pb0 = s[0].pb; uint32_t *po0 = s[0].po;
    const uint32_t *pa1 = s[1].pa, *pb1 = s[1].pb; uint32_t *po1 = s[1].po;
    const uint32_t *pa2 = s[2].pa, *pb2 = s[2].pb; uint32_t *po2 = s[2].po;
    const uint32_t *pa3 = s[3].pa, *pb3 = s[3].pb; uint32_t *po3 = s[3].po;

    do {
        uint32x4_t va0 = vld1q_u32(pa0), vb0 = vld1q_u32(pb0);
        uint32x4_t va1 = vld1q_u32(pa1), vb1 = vld1q_u32(pb1);
        uint32x4_t va2 = vld1q_u32(pa2), vb2 = vld1q_u32(pb2);
        uint32x4_t va3 = vld1q_u32(pa3), vb3 = vld1q_u32(pb3);

        /* Ablated variable: extract high lanes from NEON registers instead of scalar ldr w */
        uint32_t ah0 = vgetq_lane_u32(va0, 3), bh0 = vgetq_lane_u32(vb0, 3);
        uint32_t ah1 = vgetq_lane_u32(va1, 3), bh1 = vgetq_lane_u32(vb1, 3);
        uint32_t ah2 = vgetq_lane_u32(va2, 3), bh2 = vgetq_lane_u32(vb2, 3);
        uint32_t ah3 = vgetq_lane_u32(va3, 3), bh3 = vgetq_lane_u32(vb3, 3);

        pa0 += (ah0 <= bh0) ? 4 : 0; pb0 += (ah0 >= bh0) ? 4 : 0;
        pa1 += (ah1 <= bh1) ? 4 : 0; pb1 += (ah1 >= bh1) ? 4 : 0;
        pa2 += (ah2 <= bh2) ? 4 : 0; pb2 += (ah2 >= bh2) ? 4 : 0;
        pa3 += (ah3 <= bh3) ? 4 : 0; pb3 += (ah3 >= bh3) ? 4 : 0;

        uint16x8_t a16_0 = vuzp1q_u16(vreinterpretq_u16_u32(va0), vreinterpretq_u16_u32(va1));
        uint16x8_t b16_0 = vuzp1q_u16(vreinterpretq_u16_u32(vb0), vreinterpretq_u16_u32(vb1));
        uint16x8_t a16_1 = vuzp1q_u16(vreinterpretq_u16_u32(va2), vreinterpretq_u16_u32(va3));
        uint16x8_t b16_1 = vuzp1q_u16(vreinterpretq_u16_u32(vb2), vreinterpretq_u16_u32(vb3));

        uint16x8_t hit0 = vorrq_u16(
            vorrq_u16(
                vceqq_u16(a16_0, b16_0),
                vceqq_u16(a16_0, vreinterpretq_u16_u8(vqtbl1q_u8(vreinterpretq_u8_u16(b16_0), r1)))
            ),
            vorrq_u16(
                vceqq_u16(a16_0, vreinterpretq_u16_u32(vrev64q_u32(vreinterpretq_u32_u16(b16_0)))),
                vceqq_u16(a16_0, vreinterpretq_u16_u8(vqtbl1q_u8(vreinterpretq_u8_u16(b16_0), r3)))
            )
        );
        uint16x8_t hit1 = vorrq_u16(
            vorrq_u16(
                vceqq_u16(a16_1, b16_1),
                vceqq_u16(a16_1, vreinterpretq_u16_u8(vqtbl1q_u8(vreinterpretq_u8_u16(b16_1), r1)))
            ),
            vorrq_u16(
                vceqq_u16(a16_1, vreinterpretq_u16_u32(vrev64q_u32(vreinterpretq_u32_u16(b16_1)))),
                vceqq_u16(a16_1, vreinterpretq_u16_u8(vqtbl1q_u8(vreinterpretq_u8_u16(b16_1), r3)))
            )
        );

        uint8x16_t hb = vuzp1q_u8(vreinterpretq_u8_u16(hit0), vreinterpretq_u8_u16(hit1));
        uint8x16_t p1 = vpaddq_u8(vandq_u8(hb, bw16), vandq_u8(hb, ones));
        uint8x16_t p2 = vpaddq_u8(p1, p1);
        uint64_t mp = vgetq_lane_u64(vreinterpretq_u64_u8(p2), 0);

        uint32_t m0 = (uint32_t)(mp & 0xFu);
        uint32_t m1 = (uint32_t)((mp >> 8) & 0xFu);
        uint32_t m2 = (uint32_t)((mp >> 16) & 0xFu);
        uint32_t m3 = (uint32_t)((mp >> 24) & 0xFu);

        vst1q_u32(po0, vreinterpretq_u32_u8(vqtbl1q_u8(vreinterpretq_u8_u32(va0), vld1q_u8(PB_ABL_SHUF4[m0]))));
        vst1q_u32(po1, vreinterpretq_u32_u8(vqtbl1q_u8(vreinterpretq_u8_u32(va1), vld1q_u8(PB_ABL_SHUF4[m1]))));
        vst1q_u32(po2, vreinterpretq_u32_u8(vqtbl1q_u8(vreinterpretq_u8_u32(va2), vld1q_u8(PB_ABL_SHUF4[m2]))));
        vst1q_u32(po3, vreinterpretq_u32_u8(vqtbl1q_u8(vreinterpretq_u8_u32(va3), vld1q_u8(PB_ABL_SHUF4[m3]))));

        po0 += (mp >> 32) & 0xFu;
        po1 += (mp >> 40) & 0xFu;
        po2 += (mp >> 48) & 0xFu;
        po3 += (mp >> 56);
    } while (--iters);

    s[0].pa = pa0; s[0].pb = pb0; s[0].po = po0;
    s[1].pa = pa1; s[1].pb = pb1; s[1].po = po1;
    s[2].pa = pa2; s[2].pb = pb2; s[2].po = po2;
    s[3].pa = pa3; s[3].pb = pb3; s[3].po = po3;
}

static void run_4u16_umov_sparse_iters(pb_abl_stream_t s[4], size_t iters) __attribute__((__noinline__));
static void run_4u16_umov_sparse_iters(pb_abl_stream_t s[4], size_t iters) {
    const uint8x16_t r1 = vld1q_u8(PB_ABL_ROT1_U16);
    const uint8x16_t r3 = vld1q_u8(PB_ABL_ROT3_U16);
    const uint8x16_t bw16 = {1,2,4,8, 1,2,4,8, 1,2,4,8, 1,2,4,8};
    const uint8x16_t ones = vdupq_n_u8(1);

    const uint32_t *pa0 = s[0].pa, *pb0 = s[0].pb; uint32_t *po0 = s[0].po;
    const uint32_t *pa1 = s[1].pa, *pb1 = s[1].pb; uint32_t *po1 = s[1].po;
    const uint32_t *pa2 = s[2].pa, *pb2 = s[2].pb; uint32_t *po2 = s[2].po;
    const uint32_t *pa3 = s[3].pa, *pb3 = s[3].pb; uint32_t *po3 = s[3].po;

    do {
        uint32x4_t va0 = vld1q_u32(pa0), vb0 = vld1q_u32(pb0);
        uint32x4_t va1 = vld1q_u32(pa1), vb1 = vld1q_u32(pb1);
        uint32x4_t va2 = vld1q_u32(pa2), vb2 = vld1q_u32(pb2);
        uint32x4_t va3 = vld1q_u32(pa3), vb3 = vld1q_u32(pb3);

        uint32_t ah0 = vgetq_lane_u32(va0, 3), bh0 = vgetq_lane_u32(vb0, 3);
        uint32_t ah1 = vgetq_lane_u32(va1, 3), bh1 = vgetq_lane_u32(vb1, 3);
        uint32_t ah2 = vgetq_lane_u32(va2, 3), bh2 = vgetq_lane_u32(vb2, 3);
        uint32_t ah3 = vgetq_lane_u32(va3, 3), bh3 = vgetq_lane_u32(vb3, 3);

        pa0 += (ah0 <= bh0) ? 4 : 0; pb0 += (ah0 >= bh0) ? 4 : 0;
        pa1 += (ah1 <= bh1) ? 4 : 0; pb1 += (ah1 >= bh1) ? 4 : 0;
        pa2 += (ah2 <= bh2) ? 4 : 0; pb2 += (ah2 >= bh2) ? 4 : 0;
        pa3 += (ah3 <= bh3) ? 4 : 0; pb3 += (ah3 >= bh3) ? 4 : 0;

        uint16x8_t a16_0 = vuzp1q_u16(vreinterpretq_u16_u32(va0), vreinterpretq_u16_u32(va1));
        uint16x8_t b16_0 = vuzp1q_u16(vreinterpretq_u16_u32(vb0), vreinterpretq_u16_u32(vb1));
        uint16x8_t a16_1 = vuzp1q_u16(vreinterpretq_u16_u32(va2), vreinterpretq_u16_u32(va3));
        uint16x8_t b16_1 = vuzp1q_u16(vreinterpretq_u16_u32(vb2), vreinterpretq_u16_u32(vb3));

        uint16x8_t hit0 = vorrq_u16(
            vorrq_u16(
                vceqq_u16(a16_0, b16_0),
                vceqq_u16(a16_0, vreinterpretq_u16_u8(vqtbl1q_u8(vreinterpretq_u8_u16(b16_0), r1)))
            ),
            vorrq_u16(
                vceqq_u16(a16_0, vreinterpretq_u16_u32(vrev64q_u32(vreinterpretq_u32_u16(b16_0)))),
                vceqq_u16(a16_0, vreinterpretq_u16_u8(vqtbl1q_u8(vreinterpretq_u8_u16(b16_0), r3)))
            )
        );
        uint16x8_t hit1 = vorrq_u16(
            vorrq_u16(
                vceqq_u16(a16_1, b16_1),
                vceqq_u16(a16_1, vreinterpretq_u16_u8(vqtbl1q_u8(vreinterpretq_u8_u16(b16_1), r1)))
            ),
            vorrq_u16(
                vceqq_u16(a16_1, vreinterpretq_u16_u32(vrev64q_u32(vreinterpretq_u32_u16(b16_1)))),
                vceqq_u16(a16_1, vreinterpretq_u16_u8(vqtbl1q_u8(vreinterpretq_u8_u16(b16_1), r3)))
            )
        );

        uint8x16_t hb = vuzp1q_u8(vreinterpretq_u8_u16(hit0), vreinterpretq_u8_u16(hit1));
        if (__builtin_expect(vmaxvq_u32(vreinterpretq_u32_u8(hb)) != 0u, 0)) {
            uint8x16_t p1 = vpaddq_u8(vandq_u8(hb, bw16), vandq_u8(hb, ones));
            uint8x16_t p2 = vpaddq_u8(p1, p1);
            uint64_t mp = vgetq_lane_u64(vreinterpretq_u64_u8(p2), 0);

            uint32_t m0 = (uint32_t)(mp & 0xFu);
            uint32_t m1 = (uint32_t)((mp >> 8) & 0xFu);
            uint32_t m2 = (uint32_t)((mp >> 16) & 0xFu);
            uint32_t m3 = (uint32_t)((mp >> 24) & 0xFu);

            vst1q_u32(po0, vreinterpretq_u32_u8(vqtbl1q_u8(vreinterpretq_u8_u32(va0), vld1q_u8(PB_ABL_SHUF4[m0]))));
            vst1q_u32(po1, vreinterpretq_u32_u8(vqtbl1q_u8(vreinterpretq_u8_u32(va1), vld1q_u8(PB_ABL_SHUF4[m1]))));
            vst1q_u32(po2, vreinterpretq_u32_u8(vqtbl1q_u8(vreinterpretq_u8_u32(va2), vld1q_u8(PB_ABL_SHUF4[m2]))));
            vst1q_u32(po3, vreinterpretq_u32_u8(vqtbl1q_u8(vreinterpretq_u8_u32(va3), vld1q_u8(PB_ABL_SHUF4[m3]))));

            po0 += (mp >> 32) & 0xFu;
            po1 += (mp >> 40) & 0xFu;
            po2 += (mp >> 48) & 0xFu;
            po3 += (mp >> 56);
        }
    } while (--iters);

    s[0].pa = pa0; s[0].pb = pb0; s[0].po = po0;
    s[1].pa = pa1; s[1].pb = pb1; s[1].po = po1;
    s[2].pa = pa2; s[2].pb = pb2; s[2].po = po2;
    s[3].pa = pa3; s[3].pb = pb3; s[3].po = po3;
}

PB_EXPORT size_t pb_u32_ablation(
    const uint32_t *a, size_t n,
    const uint32_t *b, size_t m,
    uint32_t *out
) {
    if (n < 64 || m < 64) return pb_abl_scalar_intersect(a, n, b, m, out);

    const size_t out_cap = (n < m) ? n : m;
    size_t k = 0;
    uint32_t tmp0[1028], tmp1[1028], tmp2[1028], tmp3[1028];
    int dense_mode = ((uint64_t)(a[n - 1] - a[0]) < (uint64_t)n * 32ULL) ? 1 : 0;

    for (size_t a_lo = 0; a_lo < n; a_lo += 4096) {
        size_t a_hi = (a_lo + 4096 < n) ? (a_lo + 4096) : n;
        size_t alen = a_hi - a_lo;
        size_t b_lo = pb_abl_lower_bound(b, 0, m, a[a_lo]);
        size_t b_hi = pb_abl_upper_bound(b, b_lo, m, a[a_hi - 1]);
        if (b_lo >= b_hi) continue;
        if (alen < 64 || b_hi - b_lo < 64) {
            k += pb_abl_scalar_intersect(a + a_lo, alen, b + b_lo, b_hi - b_lo, out + k);
            continue;
        }

        size_t q = alen >> 2;
        size_t a1 = a_lo + q, a2 = a_lo + 2 * q, a3 = a_lo + 3 * q;
        size_t b1 = pb_abl_lower_bound(b, b_lo, b_hi, a[a1]);
        size_t b2 = pb_abl_lower_bound(b, b1, b_hi, a[a2]);
        size_t b3 = pb_abl_lower_bound(b, b2, b_hi, a[a3]);

        size_t na0 = a1 - a_lo;
        int direct0 = (k + na0 + 4 <= out_cap);
        uint32_t *dst0 = direct0 ? (out + k) : tmp0;

        pb_abl_stream_t st[4] = {
            { a + a_lo, a + a_lo, a + a1,   b + b_lo, b + b_lo, b + b1,   dst0 },
            { a + a1,   a + a1,   a + a2,   b + b1,   b + b1,   b + b2,   tmp1 },
            { a + a2,   a + a2,   a + a3,   b + b2,   b + b2,   b + b3,   tmp2 },
            { a + a3,   a + a3,   a + a_hi, b + b3,   b + b3,   b + b_hi, tmp3 },
        };

        int active = 1;
        for (int i = 0; i < 4; i++) {
            if (!pb_abl_refill_bucket(&st[i], 16)) active = 0;
        }
        while (active) {
            size_t iters = pb_abl_safe_iters(st, 4);
            if (iters > 0) {
                if (dense_mode) run_4u16_umov_dense_iters(st, iters);
                else            run_4u16_umov_sparse_iters(st, iters);
            }
            for (int i = 0; i < 4; i++) {
                if ((size_t)(st[i].a_bkt_end - st[i].pa) < 4 || (size_t)(st[i].b_bkt_end - st[i].pb) < 4) {
                    if (!pb_abl_refill_bucket(&st[i], 16)) active = 0;
                }
            }
        }

        for (int i = 0; i < 4; i++) {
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
        size_t k2 = (size_t)(st[2].po - tmp2);
        size_t k3 = (size_t)(st[3].po - tmp3);
        if (!direct0 && k0 > 0) memcpy(out + k, tmp0, k0 * sizeof(uint32_t));
        k += k0;
        if (k1 > 0) { memcpy(out + k, tmp1, k1 * sizeof(uint32_t)); k += k1; }
        if (k2 > 0) { memcpy(out + k, tmp2, k2 * sizeof(uint32_t)); k += k2; }
        if (k3 > 0) { memcpy(out + k, tmp3, k3 * sizeof(uint32_t)); k += k3; }

        dense_mode = ((k0 + k1 + k2 + k3) * 16 > alen) ? 1 : 0;
    }
    return k;
}
#else
PB_EXPORT size_t pb_u32_ablation(const uint32_t *a, size_t n, const uint32_t *b, size_t m, uint32_t *out) {
    return pb_abl_scalar_intersect(a, n, b, m, out);
}
#endif
