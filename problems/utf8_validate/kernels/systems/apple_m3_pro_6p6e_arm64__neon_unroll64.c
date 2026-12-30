// tokbench-meta: target=sku:apple_m3_pro_6p6e_arm64 arch=arm64 requires=neon tier=systems model=gemini-3 author=tokbench
#include "tokbench_abi.h"

#if defined(__ARM_NEON)
#include <arm_neon.h>

static inline int validate_scalar_tail(const uint8_t *src, size_t len) {
    size_t i = 0;
    while (i < len) {
        uint8_t b0 = src[i];
        if (b0 <= 0x7Fu) {
            i += 1;
        } else if (b0 >= 0xC2u && b0 <= 0xDFu) {
            if (i + 1 >= len || (src[i + 1] & 0xC0u) != 0x80u) return 0;
            i += 2;
        } else if (b0 == 0xE0u) {
            if (i + 2 >= len || src[i + 1] < 0xA0u || src[i + 1] > 0xBFu || (src[i + 2] & 0xC0u) != 0x80u) return 0;
            i += 3;
        } else if ((b0 >= 0xE1u && b0 <= 0xECu) || (b0 >= 0xEEu && b0 <= 0xEFu)) {
            if (i + 2 >= len || (src[i + 1] & 0xC0u) != 0x80u || (src[i + 2] & 0xC0u) != 0x80u) return 0;
            i += 3;
        } else if (b0 == 0xEDu) {
            if (i + 2 >= len || src[i + 1] < 0x80u || src[i + 1] > 0x9Fu || (src[i + 2] & 0xC0u) != 0x80u) return 0;
            i += 3;
        } else if (b0 == 0xF0u) {
            if (i + 3 >= len || src[i + 1] < 0x90u || src[i + 1] > 0xBFu || (src[i + 2] & 0xC0u) != 0x80u || (src[i + 3] & 0xC0u) != 0x80u) return 0;
            i += 4;
        } else if (b0 >= 0xF1u && b0 <= 0xF3u) {
            if (i + 3 >= len || (src[i + 1] & 0xC0u) != 0x80u || (src[i + 2] & 0xC0u) != 0x80u || (src[i + 3] & 0xC0u) != 0x80u) return 0;
            i += 4;
        } else if (b0 == 0xF4u) {
            if (i + 3 >= len || src[i + 1] < 0x80u || src[i + 1] > 0x8Fu || (src[i + 2] & 0xC0u) != 0x80u || (src[i + 3] & 0xC0u) != 0x80u) return 0;
            i += 4;
        } else {
            return 0;
        }
    }
    return 1;
}

/* Keiser-Lemire NEON vqtbl1q_u8 lookup tables */
static const uint8_t PB_UTF8_B1_HIGH[16] = {
    0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02,
    0x80, 0x80, 0x80, 0x80, 0x21, 0x01, 0x15, 0x49
};
static const uint8_t PB_UTF8_B1_LOW[16] = {
    0xE7, 0xA3, 0x83, 0x83, 0x8B, 0xCB, 0xCB, 0xCB,
    0xCB, 0xCB, 0xCB, 0xCB, 0xCB, 0xDB, 0xCB, 0xCB
};
static const uint8_t PB_UTF8_B2_HIGH[16] = {
    0x61, 0x61, 0x61, 0x61, 0x61, 0x61, 0x61, 0x61,
    0xE6, 0xAE, 0xBA, 0xBA, 0x61, 0x61, 0x61, 0x61
};
static const uint8_t PB_UTF8_INCOMPLETE_MAX[16] = {
    0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
    0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xEF, 0xDF, 0xBF
};

static inline uint8x16_t pb_utf8_check16(
    uint8x16_t input,
    uint8x16_t prev_input,
    uint8x16_t t_b1h,
    uint8x16_t t_b1l,
    uint8x16_t t_b2h,
    uint8x16_t mask0f,
    uint8x16_t v_e0,
    uint8x16_t v_f0,
    uint8x16_t v_80
) {
    uint8x16_t prev1 = vextq_u8(prev_input, input, 15);
    uint8x16_t b1h = vqtbl1q_u8(t_b1h, vshrq_n_u8(prev1, 4));
    uint8x16_t b1l = vqtbl1q_u8(t_b1l, vandq_u8(prev1, mask0f));
    uint8x16_t b2h = vqtbl1q_u8(t_b2h, vshrq_n_u8(input, 4));
    uint8x16_t sc  = vandq_u8(vandq_u8(b1h, b1l), b2h);

    uint8x16_t prev2 = vextq_u8(prev_input, input, 14);
    uint8x16_t prev3 = vextq_u8(prev_input, input, 13);
    uint8x16_t is_34 = vorrq_u8(vcgeq_u8(prev2, v_e0), vcgeq_u8(prev3, v_f0));
    uint8x16_t expected_two_conts = vandq_u8(is_34, v_80);
    return veorq_u8(sc, expected_two_conts);
}

/* 64B 4-way unrolled NEON Keiser-Lemire UTF-8 validator tuned for Apple M3 Pro's
 * 4-wide NEON pipelines: single 64B load per iter, zero redundant per-16B vmaxvq_u8,
 * dual independent error accumulators, single prev_incomplete per 64B, and 128B ASCII fast-path. */
int pb_utf8_validate(const uint8_t *src, size_t len) {
    if (len < 16) return validate_scalar_tail(src, len);

    const uint8x16_t t_b1h  = vld1q_u8(PB_UTF8_B1_HIGH);
    const uint8x16_t t_b1l  = vld1q_u8(PB_UTF8_B1_LOW);
    const uint8x16_t t_b2h  = vld1q_u8(PB_UTF8_B2_HIGH);
    const uint8x16_t t_inc  = vld1q_u8(PB_UTF8_INCOMPLETE_MAX);
    const uint8x16_t mask0f = vdupq_n_u8(0x0Fu);
    const uint8x16_t v_e0   = vdupq_n_u8(0xE0u);
    const uint8x16_t v_f0   = vdupq_n_u8(0xF0u);
    const uint8x16_t v_80   = vdupq_n_u8(0x80u);
    const uint8x16_t zero   = vdupq_n_u8(0);

    uint8x16_t prev_input      = zero;
    uint8x16_t prev_incomplete = zero;
    uint8x16_t err0            = zero;
    uint8x16_t err1            = zero;

    size_t i = 0;
    while (i + 64 <= len) {
        uint8x16_t v0 = vld1q_u8(src + i);
        uint8x16_t v1 = vld1q_u8(src + i + 16);
        uint8x16_t v2 = vld1q_u8(src + i + 32);
        uint8x16_t v3 = vld1q_u8(src + i + 48);
        uint8x16_t or_all = vorrq_u8(vorrq_u8(v0, v1), vorrq_u8(v2, v3));

        if (vmaxvq_u8(or_all) < 0x80u) {
            err0 = vorrq_u8(err0, prev_incomplete);
            prev_input = v3;
            prev_incomplete = zero;
            i += 64;
            /* 128B unrolled pure-ASCII sprint */
            while (i + 128 <= len) {
                uint8x16_t a0 = vld1q_u8(src + i);
                uint8x16_t a1 = vld1q_u8(src + i + 16);
                uint8x16_t a2 = vld1q_u8(src + i + 32);
                uint8x16_t a3 = vld1q_u8(src + i + 48);
                uint8x16_t a4 = vld1q_u8(src + i + 64);
                uint8x16_t a5 = vld1q_u8(src + i + 80);
                uint8x16_t a6 = vld1q_u8(src + i + 96);
                uint8x16_t a7 = vld1q_u8(src + i + 112);
                uint8x16_t oa = vorrq_u8(vorrq_u8(vorrq_u8(a0, a1), vorrq_u8(a2, a3)),
                                         vorrq_u8(vorrq_u8(a4, a5), vorrq_u8(a6, a7)));
                if (vmaxvq_u8(oa) >= 0x80u) break;
                prev_input = a7;
                i += 128;
            }
            continue;
        }

        uint8x16_t e0 = pb_utf8_check16(v0, prev_input, t_b1h, t_b1l, t_b2h, mask0f, v_e0, v_f0, v_80);
        uint8x16_t e1 = pb_utf8_check16(v1, v0,         t_b1h, t_b1l, t_b2h, mask0f, v_e0, v_f0, v_80);
        uint8x16_t e2 = pb_utf8_check16(v2, v1,         t_b1h, t_b1l, t_b2h, mask0f, v_e0, v_f0, v_80);
        uint8x16_t e3 = pb_utf8_check16(v3, v2,         t_b1h, t_b1l, t_b2h, mask0f, v_e0, v_f0, v_80);

        err0 = vorrq_u8(err0, vorrq_u8(e0, e1));
        err1 = vorrq_u8(err1, vorrq_u8(e2, e3));
        prev_incomplete = vqsubq_u8(v3, t_inc);
        prev_input = v3;
        i += 64;
    }

    while (i + 16 <= len) {
        uint8x16_t input = vld1q_u8(src + i);
        if (vmaxvq_u8(input) < 0x80u) {
            err0 = vorrq_u8(err0, prev_incomplete);
            prev_input = input;
            prev_incomplete = zero;
        } else {
            uint8x16_t e = pb_utf8_check16(input, prev_input, t_b1h, t_b1l, t_b2h, mask0f, v_e0, v_f0, v_80);
            err0 = vorrq_u8(err0, e);
            prev_incomplete = vqsubq_u8(input, t_inc);
            prev_input = input;
        }
        i += 16;
    }

    if (vmaxvq_u8(vorrq_u8(err0, err1)) != 0) return 0;

    if (i == len) {
        return vmaxvq_u8(prev_incomplete) == 0 ? 1 : 0;
    }

    size_t tail_start = i;
    if (vmaxvq_u8(prev_incomplete) != 0) {
        size_t back = 1;
        while (back < 4 && back <= tail_start && (src[tail_start - back] & 0xC0u) == 0x80u) {
            back++;
        }
        tail_start -= back;
    }
    return validate_scalar_tail(src + tail_start, len - tail_start);
}
#else
int pb_utf8_validate(const uint8_t *src, size_t len) {
    size_t i = 0;
    while (i < len) {
        uint8_t b0 = src[i];
        if (b0 <= 0x7Fu) i += 1;
        else if (b0 >= 0xC2u && b0 <= 0xDFu) { if (i + 1 >= len || (src[i+1] & 0xC0u) != 0x80u) return 0; i += 2; }
        else if (b0 == 0xE0u) { if (i + 2 >= len || src[i+1] < 0xA0u || src[i+1] > 0xBFu || (src[i+2] & 0xC0u) != 0x80u) return 0; i += 3; }
        else if ((b0 >= 0xE1u && b0 <= 0xECu) || (b0 >= 0xEEu && b0 <= 0xEFu)) { if (i + 2 >= len || (src[i+1] & 0xC0u) != 0x80u || (src[i+2] & 0xC0u) != 0x80u) return 0; i += 3; }
        else if (b0 == 0xEDu) { if (i + 2 >= len || src[i+1] < 0x80u || src[i+1] > 0x9Fu || (src[i+2] & 0xC0u) != 0x80u) return 0; i += 3; }
        else if (b0 == 0xF0u) { if (i + 3 >= len || src[i+1] < 0x90u || src[i+1] > 0xBFu || (src[i+2] & 0xC0u) != 0x80u || (src[i+3] & 0xC0u) != 0x80u) return 0; i += 4; }
        else if (b0 >= 0xF1u && b0 <= 0xF3u) { if (i + 3 >= len || (src[i+1] & 0xC0u) != 0x80u || (src[i+2] & 0xC0u) != 0x80u || (src[i+3] & 0xC0u) != 0x80u) return 0; i += 4; }
        else if (b0 == 0xF4u) { if (i + 3 >= len || src[i+1] < 0x80u || src[i+1] > 0x8Fu || (src[i+2] & 0xC0u) != 0x80u || (src[i+3] & 0xC0u) != 0x80u) return 0; i += 4; }
        else return 0;
    }
    return 1;
}
#endif
