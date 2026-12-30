// tokbench-ablation-meta: arch=arm64 requires=neon variant=6u16 hypothesis="6-stream 16-bit prefix-bucketed NEON (tests register/port saturation past 4 streams)"
#include "ablation_common.h"

#if defined(__ARM_NEON)
#include <arm_neon.h>

static void run_6u16_dense_iters(pb_abl_stream_t s[6], size_t iters) __attribute__((__noinline__));
static void run_6u16_dense_iters(pb_abl_stream_t s[6], size_t iters) {
    const uint8x16_t r1 = vld1q_u8(PB_ABL_ROT1_U16);
    const uint8x16_t r3 = vld1q_u8(PB_ABL_ROT3_U16);
    const uint8x16_t bw16 = {1,2,4,8, 1,2,4,8, 1,2,4,8, 1,2,4,8};
    const uint8x8_t bw8 = {1,2,4,8, 16,32,64,128};

    const uint32_t *pa0 = s[0].pa, *pb0 = s[0].pb; uint32_t *po0 = s[0].po;
    const uint32_t *pa1 = s[1].pa, *pb1 = s[1].pb; uint32_t *po1 = s[1].po;
    const uint32_t *pa2 = s[2].pa, *pb2 = s[2].pb; uint32_t *po2 = s[2].po;
    const uint32_t *pa3 = s[3].pa, *pb3 = s[3].pb; uint32_t *po3 = s[3].po;
    const uint32_t *pa4 = s[4].pa, *pb4 = s[4].pb; uint32_t *po4 = s[4].po;
    const uint32_t *pa5 = s[5].pa, *pb5 = s[5].pb; uint32_t *po5 = s[5].po;

    do {
        uint32_t ah0 = pa0[3], bh0 = pb0[3], ah1 = pa1[3], bh1 = pb1[3];
        uint32_t ah2 = pa2[3], bh2 = pb2[3], ah3 = pa3[3], bh3 = pb3[3];
        uint32_t ah4 = pa4[3], bh4 = pb4[3], ah5 = pa5[3], bh5 = pb5[3];

        uint32x4_t va0 = vld1q_u32(pa0), vb0 = vld1q_u32(pb0);
        uint32x4_t va1 = vld1q_u32(pa1), vb1 = vld1q_u32(pb1);
        uint32x4_t va2 = vld1q_u32(pa2), vb2 = vld1q_u32(pb2);
        uint32x4_t va3 = vld1q_u32(pa3), vb3 = vld1q_u32(pb3);
        uint32x4_t va4 = vld1q_u32(pa4), vb4 = vld1q_u32(pb4);
        uint32x4_t va5 = vld1q_u32(pa5), vb5 = vld1q_u32(pb5);

        pa0 += (ah0 <= bh0) ? 4 : 0; pb0 += (ah0 >= bh0) ? 4 : 0;
        pa1 += (ah1 <= bh1) ? 4 : 0; pb1 += (ah1 >= bh1) ? 4 : 0;
        pa2 += (ah2 <= bh2) ? 4 : 0; pb2 += (ah2 >= bh2) ? 4 : 0;
        pa3 += (ah3 <= bh3) ? 4 : 0; pb3 += (ah3 >= bh3) ? 4 : 0;
        pa4 += (ah4 <= bh4) ? 4 : 0; pb4 += (ah4 >= bh4) ? 4 : 0;
        pa5 += (ah5 <= bh5) ? 4 : 0; pb5 += (ah5 >= bh5) ? 4 : 0;

        uint16x8_t a0 = vuzp1q_u16(vreinterpretq_u16_u32(va0), vreinterpretq_u16_u32(va1));
        uint16x8_t b0 = vuzp1q_u16(vreinterpretq_u16_u32(vb0), vreinterpretq_u16_u32(vb1));
        uint16x8_t a1 = vuzp1q_u16(vreinterpretq_u16_u32(va2), vreinterpretq_u16_u32(va3));
        uint16x8_t b1 = vuzp1q_u16(vreinterpretq_u16_u32(vb2), vreinterpretq_u16_u32(vb3));
        uint16x8_t a2 = vuzp1q_u16(vreinterpretq_u16_u32(va4), vreinterpretq_u16_u32(va5));
        uint16x8_t b2 = vuzp1q_u16(vreinterpretq_u16_u32(vb4), vreinterpretq_u16_u32(vb5));

        uint16x8_t hit0 = vorrq_u16(
            vorrq_u16(vceqq_u16(a0, b0), vceqq_u16(a0, vreinterpretq_u16_u8(vqtbl1q_u8(vreinterpretq_u8_u16(b0), r1)))),
            vorrq_u16(vceqq_u16(a0, vreinterpretq_u16_u32(vrev64q_u32(vreinterpretq_u32_u16(b0)))),
                      vceqq_u16(a0, vreinterpretq_u16_u8(vqtbl1q_u8(vreinterpretq_u8_u16(b0), r3))))
        );
        uint16x8_t hit1 = vorrq_u16(
            vorrq_u16(vceqq_u16(a1, b1), vceqq_u16(a1, vreinterpretq_u16_u8(vqtbl1q_u8(vreinterpretq_u8_u16(b1), r1)))),
            vorrq_u16(vceqq_u16(a1, vreinterpretq_u16_u32(vrev64q_u32(vreinterpretq_u32_u16(b1)))),
                      vceqq_u16(a1, vreinterpretq_u16_u8(vqtbl1q_u8(vreinterpretq_u8_u16(b1), r3))))
        );
        uint16x8_t hit2 = vorrq_u16(
            vorrq_u16(vceqq_u16(a2, b2), vceqq_u16(a2, vreinterpretq_u16_u8(vqtbl1q_u8(vreinterpretq_u8_u16(b2), r1)))),
            vorrq_u16(vceqq_u16(a2, vreinterpretq_u16_u32(vrev64q_u32(vreinterpretq_u32_u16(b2)))),
                      vceqq_u16(a2, vreinterpretq_u16_u8(vqtbl1q_u8(vreinterpretq_u8_u16(b2), r3))))
        );

        uint8x16_t m16 = vandq_u8(vuzp1q_u8(vreinterpretq_u8_u16(hit0), vreinterpretq_u8_u16(hit1)), bw16);
        uint8x16_t p1 = vpaddq_u8(m16, m16);
        uint8x16_t p2 = vpaddq_u8(p1, p1);
        uint32_t m0123 = vgetq_lane_u32(vreinterpretq_u32_u8(p2), 0);
        uint32_t m45 = vaddv_u8(vand_u8(vmovn_u16(hit2), bw8));

        uint32_t m0 = m0123 & 0xFu;
        uint32_t m1 = (m0123 >> 8) & 0xFu;
        uint32_t m2 = (m0123 >> 16) & 0xFu;
        uint32_t m3 = (m0123 >> 24) & 0xFu;
        uint32_t m4 = m45 & 0xFu;
        uint32_t m5 = m45 >> 4;

        vst1q_u32(po0, vreinterpretq_u32_u8(vqtbl1q_u8(vreinterpretq_u8_u32(va0), vld1q_u8(PB_ABL_SHUF4[m0]))));
        vst1q_u32(po1, vreinterpretq_u32_u8(vqtbl1q_u8(vreinterpretq_u8_u32(va1), vld1q_u8(PB_ABL_SHUF4[m1]))));
        vst1q_u32(po2, vreinterpretq_u32_u8(vqtbl1q_u8(vreinterpretq_u8_u32(va2), vld1q_u8(PB_ABL_SHUF4[m2]))));
        vst1q_u32(po3, vreinterpretq_u32_u8(vqtbl1q_u8(vreinterpretq_u8_u32(va3), vld1q_u8(PB_ABL_SHUF4[m3]))));
        vst1q_u32(po4, vreinterpretq_u32_u8(vqtbl1q_u8(vreinterpretq_u8_u32(va4), vld1q_u8(PB_ABL_SHUF4[m4]))));
        vst1q_u32(po5, vreinterpretq_u32_u8(vqtbl1q_u8(vreinterpretq_u8_u32(va5), vld1q_u8(PB_ABL_SHUF4[m5]))));

        po0 += pb_abl_popcnt4(m0);
        po1 += pb_abl_popcnt4(m1);
        po2 += pb_abl_popcnt4(m2);
        po3 += pb_abl_popcnt4(m3);
        po4 += pb_abl_popcnt4(m4);
        po5 += pb_abl_popcnt4(m5);
    } while (--iters);

    s[0].pa = pa0; s[0].pb = pb0; s[0].po = po0;
    s[1].pa = pa1; s[1].pb = pb1; s[1].po = po1;
    s[2].pa = pa2; s[2].pb = pb2; s[2].po = po2;
    s[3].pa = pa3; s[3].pb = pb3; s[3].po = po3;
    s[4].pa = pa4; s[4].pb = pb4; s[4].po = po4;
    s[5].pa = pa5; s[5].pb = pb5; s[5].po = po5;
}

static void run_6u16_sparse_iters(pb_abl_stream_t s[6], size_t iters) __attribute__((__noinline__));
static void run_6u16_sparse_iters(pb_abl_stream_t s[6], size_t iters) {
    const uint8x16_t r1 = vld1q_u8(PB_ABL_ROT1_U16);
    const uint8x16_t r3 = vld1q_u8(PB_ABL_ROT3_U16);

    const uint32_t *pa0 = s[0].pa, *pb0 = s[0].pb; uint32_t *po0 = s[0].po;
    const uint32_t *pa1 = s[1].pa, *pb1 = s[1].pb; uint32_t *po1 = s[1].po;
    const uint32_t *pa2 = s[2].pa, *pb2 = s[2].pb; uint32_t *po2 = s[2].po;
    const uint32_t *pa3 = s[3].pa, *pb3 = s[3].pb; uint32_t *po3 = s[3].po;
    const uint32_t *pa4 = s[4].pa, *pb4 = s[4].pb; uint32_t *po4 = s[4].po;
    const uint32_t *pa5 = s[5].pa, *pb5 = s[5].pb; uint32_t *po5 = s[5].po;

    do {
        uint32_t ah0 = pa0[3], bh0 = pb0[3], ah1 = pa1[3], bh1 = pb1[3];
        uint32_t ah2 = pa2[3], bh2 = pb2[3], ah3 = pa3[3], bh3 = pb3[3];
        uint32_t ah4 = pa4[3], bh4 = pb4[3], ah5 = pa5[3], bh5 = pb5[3];

        uint32x4_t va0 = vld1q_u32(pa0), vb0 = vld1q_u32(pb0);
        uint32x4_t va1 = vld1q_u32(pa1), vb1 = vld1q_u32(pb1);
        uint32x4_t va2 = vld1q_u32(pa2), vb2 = vld1q_u32(pb2);
        uint32x4_t va3 = vld1q_u32(pa3), vb3 = vld1q_u32(pb3);
        uint32x4_t va4 = vld1q_u32(pa4), vb4 = vld1q_u32(pb4);
        uint32x4_t va5 = vld1q_u32(pa5), vb5 = vld1q_u32(pb5);

        pa0 += (ah0 <= bh0) ? 4 : 0; pb0 += (ah0 >= bh0) ? 4 : 0;
        pa1 += (ah1 <= bh1) ? 4 : 0; pb1 += (ah1 >= bh1) ? 4 : 0;
        pa2 += (ah2 <= bh2) ? 4 : 0; pb2 += (ah2 >= bh2) ? 4 : 0;
        pa3 += (ah3 <= bh3) ? 4 : 0; pb3 += (ah3 >= bh3) ? 4 : 0;
        pa4 += (ah4 <= bh4) ? 4 : 0; pb4 += (ah4 >= bh4) ? 4 : 0;
        pa5 += (ah5 <= bh5) ? 4 : 0; pb5 += (ah5 >= bh5) ? 4 : 0;

        uint16x8_t a0 = vuzp1q_u16(vreinterpretq_u16_u32(va0), vreinterpretq_u16_u32(va1));
        uint16x8_t b0 = vuzp1q_u16(vreinterpretq_u16_u32(vb0), vreinterpretq_u16_u32(vb1));
        uint16x8_t a1 = vuzp1q_u16(vreinterpretq_u16_u32(va2), vreinterpretq_u16_u32(va3));
        uint16x8_t b1 = vuzp1q_u16(vreinterpretq_u16_u32(vb2), vreinterpretq_u16_u32(vb3));
        uint16x8_t a2 = vuzp1q_u16(vreinterpretq_u16_u32(va4), vreinterpretq_u16_u32(va5));
        uint16x8_t b2 = vuzp1q_u16(vreinterpretq_u16_u32(vb4), vreinterpretq_u16_u32(vb5));

        uint16x8_t hit0 = vorrq_u16(
            vorrq_u16(vceqq_u16(a0, b0), vceqq_u16(a0, vreinterpretq_u16_u8(vqtbl1q_u8(vreinterpretq_u8_u16(b0), r1)))),
            vorrq_u16(vceqq_u16(a0, vreinterpretq_u16_u32(vrev64q_u32(vreinterpretq_u32_u16(b0)))),
                      vceqq_u16(a0, vreinterpretq_u16_u8(vqtbl1q_u8(vreinterpretq_u8_u16(b0), r3))))
        );
        uint16x8_t hit1 = vorrq_u16(
            vorrq_u16(vceqq_u16(a1, b1), vceqq_u16(a1, vreinterpretq_u16_u8(vqtbl1q_u8(vreinterpretq_u8_u16(b1), r1)))),
            vorrq_u16(vceqq_u16(a1, vreinterpretq_u16_u32(vrev64q_u32(vreinterpretq_u32_u16(b1)))),
                      vceqq_u16(a1, vreinterpretq_u16_u8(vqtbl1q_u8(vreinterpretq_u8_u16(b1), r3))))
        );
        uint16x8_t hit2 = vorrq_u16(
            vorrq_u16(vceqq_u16(a2, b2), vceqq_u16(a2, vreinterpretq_u16_u8(vqtbl1q_u8(vreinterpretq_u8_u16(b2), r1)))),
            vorrq_u16(vceqq_u16(a2, vreinterpretq_u16_u32(vrev64q_u32(vreinterpretq_u32_u16(b2)))),
                      vceqq_u16(a2, vreinterpretq_u16_u8(vqtbl1q_u8(vreinterpretq_u8_u16(b2), r3))))
        );

        uint16x8_t anyv = vorrq_u16(vorrq_u16(hit0, hit1), hit2);
        if (__builtin_expect(vmaxvq_u32(vreinterpretq_u32_u16(anyv)) != 0u, 0)) {
            uint64_t h;
            h = vget_lane_u64(vreinterpret_u64_u8(vmovn_u16(hit0)), 0);
            if ((uint32_t)h)       { uint32_t m = ((((uint32_t)h & 0x01010101u) * 0x01020408u) >> 24) & 15u; vst1q_u32(po0, vreinterpretq_u32_u8(vqtbl1q_u8(vreinterpretq_u8_u32(va0), vld1q_u8(PB_ABL_SHUF4[m])))); po0 += pb_abl_popcnt4(m); }
            if ((uint32_t)(h>>32)) { uint32_t m = ((((uint32_t)(h>>32) & 0x01010101u) * 0x01020408u) >> 24) & 15u; vst1q_u32(po1, vreinterpretq_u32_u8(vqtbl1q_u8(vreinterpretq_u8_u32(va1), vld1q_u8(PB_ABL_SHUF4[m])))); po1 += pb_abl_popcnt4(m); }
            h = vget_lane_u64(vreinterpret_u64_u8(vmovn_u16(hit1)), 0);
            if ((uint32_t)h)       { uint32_t m = ((((uint32_t)h & 0x01010101u) * 0x01020408u) >> 24) & 15u; vst1q_u32(po2, vreinterpretq_u32_u8(vqtbl1q_u8(vreinterpretq_u8_u32(va2), vld1q_u8(PB_ABL_SHUF4[m])))); po2 += pb_abl_popcnt4(m); }
            if ((uint32_t)(h>>32)) { uint32_t m = ((((uint32_t)(h>>32) & 0x01010101u) * 0x01020408u) >> 24) & 15u; vst1q_u32(po3, vreinterpretq_u32_u8(vqtbl1q_u8(vreinterpretq_u8_u32(va3), vld1q_u8(PB_ABL_SHUF4[m])))); po3 += pb_abl_popcnt4(m); }
            h = vget_lane_u64(vreinterpret_u64_u8(vmovn_u16(hit2)), 0);
            if ((uint32_t)h)       { uint32_t m = ((((uint32_t)h & 0x01010101u) * 0x01020408u) >> 24) & 15u; vst1q_u32(po4, vreinterpretq_u32_u8(vqtbl1q_u8(vreinterpretq_u8_u32(va4), vld1q_u8(PB_ABL_SHUF4[m])))); po4 += pb_abl_popcnt4(m); }
            if ((uint32_t)(h>>32)) { uint32_t m = ((((uint32_t)(h>>32) & 0x01010101u) * 0x01020408u) >> 24) & 15u; vst1q_u32(po5, vreinterpretq_u32_u8(vqtbl1q_u8(vreinterpretq_u8_u32(va5), vld1q_u8(PB_ABL_SHUF4[m])))); po5 += pb_abl_popcnt4(m); }
        }
    } while (--iters);

    s[0].pa = pa0; s[0].pb = pb0; s[0].po = po0;
    s[1].pa = pa1; s[1].pb = pb1; s[1].po = po1;
    s[2].pa = pa2; s[2].pb = pb2; s[2].po = po2;
    s[3].pa = pa3; s[3].pb = pb3; s[3].po = po3;
    s[4].pa = pa4; s[4].pb = pb4; s[4].po = po4;
    s[5].pa = pa5; s[5].pb = pb5; s[5].po = po5;
}

PB_EXPORT size_t pb_u32_ablation(
    const uint32_t *a, size_t n,
    const uint32_t *b, size_t m,
    uint32_t *out
) {
    if (n < 96 || m < 96) return pb_abl_scalar_intersect(a, n, b, m, out);

    const size_t out_cap = (n < m) ? n : m;
    size_t k = 0;
    uint32_t tmp[6][520];
    int dense_mode = ((uint64_t)(a[n - 1] - a[0]) < (uint64_t)n * 32ULL) ? 1 : 0;

    for (size_t a_lo = 0; a_lo < n; a_lo += 3072) {
        size_t a_hi = (a_lo + 3072 < n) ? (a_lo + 3072) : n;
        size_t alen = a_hi - a_lo;
        size_t b_lo = pb_abl_lower_bound(b, 0, m, a[a_lo]);
        size_t b_hi = pb_abl_upper_bound(b, b_lo, m, a[a_hi - 1]);
        if (b_lo >= b_hi) continue;
        if (alen < 96 || b_hi - b_lo < 96) {
            k += pb_abl_scalar_intersect(a + a_lo, alen, b + b_lo, b_hi - b_lo, out + k);
            continue;
        }

        size_t q = alen / 6;
        size_t ax[7] = { a_lo, a_lo + q, a_lo + 2*q, a_lo + 3*q, a_lo + 4*q, a_lo + 5*q, a_hi };
        size_t bx[7];
        bx[0] = b_lo;
        for (int i = 1; i < 6; i++) bx[i] = pb_abl_lower_bound(b, bx[i - 1], b_hi, a[ax[i]]);
        bx[6] = b_hi;

        size_t na0 = ax[1] - ax[0];
        int direct0 = (k + na0 + 4 <= out_cap);
        uint32_t *dst0 = direct0 ? (out + k) : tmp[0];

        pb_abl_stream_t st[6];
        for (int i = 0; i < 6; i++) {
            uint32_t *dst = (i == 0) ? dst0 : tmp[i];
            st[i] = (pb_abl_stream_t){
                a + ax[i], a + ax[i], a + ax[i + 1],
                b + bx[i], b + bx[i], b + bx[i + 1],
                dst
            };
        }

        int active = 1;
        for (int i = 0; i < 6; i++) {
            if (!pb_abl_refill_bucket(&st[i], 16)) active = 0;
        }
        while (active) {
            size_t iters = pb_abl_safe_iters(st, 6);
            if (iters > 0) {
                if (dense_mode) run_6u16_dense_iters(st, iters);
                else            run_6u16_sparse_iters(st, iters);
            }
            for (int i = 0; i < 6; i++) {
                if ((size_t)(st[i].a_bkt_end - st[i].pa) < 4 || (size_t)(st[i].b_bkt_end - st[i].pb) < 4) {
                    if (!pb_abl_refill_bucket(&st[i], 16)) active = 0;
                }
            }
        }

        for (int i = 0; i < 6; i++) {
            if (st[i].pa < st[i].a_slab_end && st[i].pb < st[i].b_slab_end) {
                st[i].po += pb_abl_neon_tail_intersect(
                    st[i].pa, (size_t)(st[i].a_slab_end - st[i].pa),
                    st[i].pb, (size_t)(st[i].b_slab_end - st[i].pb),
                    st[i].po
                );
            }
        }

        size_t slab_k = 0;
        size_t k0 = (size_t)(st[0].po - dst0);
        if (!direct0 && k0 > 0) memcpy(out + k, tmp[0], k0 * sizeof(uint32_t));
        k += k0; slab_k += k0;
        for (int i = 1; i < 6; i++) {
            size_t ki = (size_t)(st[i].po - tmp[i]);
            if (ki > 0) { memcpy(out + k, tmp[i], ki * sizeof(uint32_t)); k += ki; slab_k += ki; }
        }
        dense_mode = (slab_k * 16 > alen) ? 1 : 0;
    }
    return k;
}
#else
PB_EXPORT size_t pb_u32_ablation(const uint32_t *a, size_t n, const uint32_t *b, size_t m, uint32_t *out) {
    return pb_abl_scalar_intersect(a, n, b, m, out);
}
#endif
