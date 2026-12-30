// tokbench-meta: target=sku:apple_m3_pro_6p6e_arm64 arch=arm64 requires=neon,sha3 tier=systems model=claude-opus-5-6
/* Two-phase UTF-8 validation.
 *  1. Scan 32-byte blocks and append the offsets of blocks that are not pure
 *     ASCII (including their 3-byte look-behind) to a list, without branching
 *     on the data: short alternating runs cost no branch mispredictions.
 *  2. Run the Keiser-Lemire nibble-table check on the listed blocks only.
 *     Look-behind bytes come from overlapping loads at p-1/p-2/p-3 rather than
 *     EXT, so blocks are independent and the SIMD ports only do real work. */
#include "tokbench_abi.h"
#include <arm_neon.h>
#include <string.h>

#define BLOCK 32u
#define GROUP 256u    /* 8 blocks share one SIMD->GPR transfer */
#define CHUNK 8192u  /* early-exit granularity; list fits on the stack */

enum {
    SHORT_ = 1, LONG_ = 2, OVER3 = 4, LARGE = 8, SURR = 16, OVER2 = 32,
    LARGE1000 = 64, OVER4 = 64, CONTS = 128, CARRY = SHORT_ | LONG_ | CONTS
};

static const uint8_t T_PREV_HI[16] = {
    LONG_, LONG_, LONG_, LONG_, LONG_, LONG_, LONG_, LONG_,
    CONTS, CONTS, CONTS, CONTS,
    SHORT_ | OVER2, SHORT_, SHORT_ | OVER3 | SURR, SHORT_ | LARGE | LARGE1000
};
static const uint8_t T_PREV_LO[16] = {
    CARRY | OVER3 | OVER2 | OVER4, CARRY | OVER2, CARRY, CARRY,
    CARRY | LARGE, CARRY | LARGE | LARGE1000,
    CARRY | LARGE | LARGE1000, CARRY | LARGE | LARGE1000,
    CARRY | LARGE | LARGE1000, CARRY | LARGE | LARGE1000,
    CARRY | LARGE | LARGE1000, CARRY | LARGE | LARGE1000,
    CARRY | LARGE | LARGE1000, CARRY | LARGE | LARGE1000 | SURR,
    CARRY | LARGE | LARGE1000, CARRY | LARGE | LARGE1000
};
static const uint8_t T_CUR_HI[16] = {
    SHORT_, SHORT_, SHORT_, SHORT_, SHORT_, SHORT_, SHORT_, SHORT_,
    LONG_ | OVER2 | CONTS | OVER3 | LARGE1000,
    LONG_ | OVER2 | CONTS | OVER3 | LARGE,
    LONG_ | OVER2 | CONTS | SURR | LARGE,
    LONG_ | OVER2 | CONTS | SURR | LARGE,
    SHORT_, SHORT_, SHORT_, SHORT_
};

/* Nonzero lanes mark errors among p[0..16). Reads p[-3..16). */
static inline uint8x16_t check16(const uint8_t *p, uint8x16_t t1, uint8x16_t t2, uint8x16_t t3) {
    uint8x16_t cur = vld1q_u8(p), p1 = vld1q_u8(p - 1);
    uint8x16_t p2 = vld1q_u8(p - 2), p3 = vld1q_u8(p - 3);
    uint8x16_t s = vandq_u8(
        vandq_u8(vqtbl1q_u8(t1, vshrq_n_u8(p1, 4)),
                 vqtbl1q_u8(t2, vandq_u8(p1, vdupq_n_u8(15)))),
        vqtbl1q_u8(t3, vshrq_n_u8(cur, 4)));
    /* Bit 7 set where a 3rd/4th byte (second continuation in a row) is due. */
    uint8x16_t must = vorrq_u8(vqsubq_u8(p2, vdupq_n_u8(0xE0 - 0x80)),
                               vqsubq_u8(p3, vdupq_n_u8(0xF0 - 0x80)));
    return vbcaxq_u8(s, must, vdupq_n_u8(0x7F));
}

static inline uint8x16_t check32(const uint8_t *p, uint8x16_t t1, uint8x16_t t2, uint8x16_t t3) {
    return vorrq_u8(check16(p, t1, t2, t3), check16(p + 16, t1, t2, t3));
}

/* High bits of p[-3..32) folded into one vector. */
static inline uint8x16_t fold(const uint8_t *p) {
    return vorrq_u8(vorrq_u8(vld1q_u8(p - 3), vld1q_u8(p + 13)), vld1q_u8(p + 16));
}

static inline int any(uint8x16_t v) { return vmaxvq_u8(v) != 0; }

PB_EXPORT int pb_utf8_validate(const uint8_t *src, size_t len) {
    const uint8x16_t t1 = vld1q_u8(T_PREV_HI), t2 = vld1q_u8(T_PREV_LO), t3 = vld1q_u8(T_CUR_HI);
    uint8_t tmp[16 + 64];

    /* Zero padding supplies look-behind and exposes truncated endings. */
    memset(tmp, 0, sizeof tmp);
    if (len < 48) {
        if (len) memcpy(tmp + 16, src, len);
        return !any(vorrq_u8(check32(tmp + 16, t1, t2, t3), check32(tmp + 48, t1, t2, t3)));
    }
    memcpy(tmp + 16, src, 32);
    uint8x16_t err = check32(tmp + 16, t1, t2, t3);

    size_t i = 32;
    while (len - i >= GROUP) {
        uint16_t list[CHUNK / BLOCK];
        const uint8_t *base = src + i;
        size_t span = len - i;
        span = span > CHUNK ? CHUNK : span & ~(size_t)(GROUP - 1);

        size_t n = 0;
        for (size_t o = 0; o < span; o += GROUP) {
            const uint8_t *p = base + o;
            uint8x16_t a = vpmaxq_u8(fold(p), fold(p + 32));
            uint8x16_t b = vpmaxq_u8(fold(p + 64), fold(p + 96));
            uint8x16_t c = vpmaxq_u8(fold(p + 128), fold(p + 160));
            uint8x16_t d = vpmaxq_u8(fold(p + 192), fold(p + 224));
            uint8x16_t e = vpmaxq_u8(vpmaxq_u8(a, b), vpmaxq_u8(c, d));
            uint64_t m = vgetq_lane_u64(vreinterpretq_u64_u8(vpmaxq_u8(e, e)), 0);
            m = (m >> 7) & 0x0101010101010101ULL; /* byte k = block k needs work */
            for (unsigned k = 0; k < 8; k++) {
                list[n] = (uint16_t)(o + k * BLOCK);
                n += (m >> (8 * k)) & 1u;
            }
        }
        for (size_t k = 0; k < n; k++)
            err = vorrq_u8(err, check32(base + list[k], t1, t2, t3));
        if (any(err)) return 0;
        i += span;
    }
    for (; len - i >= BLOCK; i += BLOCK) err = vorrq_u8(err, check32(src + i, t1, t2, t3));

    /* Overlapping final block, then reject a sequence cut off by the end. */
    err = vorrq_u8(err, check32(src + len - 32, t1, t2, t3));
    return !any(err) && src[len - 1] < 0xC0 && src[len - 2] < 0xE0 && src[len - 3] < 0xF0;
}
