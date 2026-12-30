// tokbench-meta: target=sku:apple_m3_pro_6p6e_arm64 arch=arm64 requires=neon,dotprod tier=systems model=antigravity-ai author=tokbench
#include "tokbench_abi.h"

#if defined(__ARM_NEON) && defined(__ARM_FEATURE_DOTPROD)
#include <arm_neon.h>
#include <string.h>

static inline float load_f16_as_f32(const pb_q4_0_block_t *blk) {
    uint16_t bits;
    memcpy(&bits, &blk->d_f16, sizeof(bits));
    return pb_fp16_to_fp32(bits);
}

void pb_q4_gemv(
    const pb_q4_0_block_t *weights,
    const pb_q8_0_block_t *x,
    float *y,
    size_t rows,
    size_t cols
) {
    const size_t nb = cols / PB_Q4_BLOCK_SIZE;
    const uint8x16_t mask0f = vdupq_n_u8(0x0Fu);
    const int8x16_t ones = vdupq_n_s8(1);
    size_t r = 0;

    /* 4-row register-blocked NEON SDOT path:
     * Reuses x[b] loads and x_sum across 4 weight rows and reduces all 4 dot
     * products simultaneously via vpaddq_s32 + vfmaq_f32. */
    for (; r + 4 <= rows; r += 4) {
        const pb_q4_0_block_t *w0 = weights + (r + 0) * nb;
        const pb_q4_0_block_t *w1 = weights + (r + 1) * nb;
        const pb_q4_0_block_t *w2 = weights + (r + 2) * nb;
        const pb_q4_0_block_t *w3 = weights + (r + 3) * nb;

        float32x4_t acc = vdupq_n_f32(0.0f);

        for (size_t b = 0; b < nb; b++) {
            const int8x16_t x_lo = vld1q_s8(x[b].qs);
            const int8x16_t x_hi = vld1q_s8(x[b].qs + 16);

            /* Algebraic zero-point offset: sum((q - 8)*x) = sum(q*x) - 8*sum(x) */
            int32x4_t xs = vdotq_s32(vdupq_n_s32(0), x_lo, ones);
            xs = vdotq_s32(xs, x_hi, ones);
            const int32x4_t x_sum8 = vdupq_n_s32(vaddvq_s32(xs) * 8);

            uint8x16_t q0 = vld1q_u8(w0[b].qs);
            int32x4_t a0 = vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(q0, mask0f)), x_lo);
            a0 = vdotq_s32(a0, vreinterpretq_s8_u8(vshrq_n_u8(q0, 4)), x_hi);

            uint8x16_t q1 = vld1q_u8(w1[b].qs);
            int32x4_t a1 = vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(q1, mask0f)), x_lo);
            a1 = vdotq_s32(a1, vreinterpretq_s8_u8(vshrq_n_u8(q1, 4)), x_hi);

            uint8x16_t q2 = vld1q_u8(w2[b].qs);
            int32x4_t a2 = vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(q2, mask0f)), x_lo);
            a2 = vdotq_s32(a2, vreinterpretq_s8_u8(vshrq_n_u8(q2, 4)), x_hi);

            uint8x16_t q3 = vld1q_u8(w3[b].qs);
            int32x4_t a3 = vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(q3, mask0f)), x_lo);
            a3 = vdotq_s32(a3, vreinterpretq_s8_u8(vshrq_n_u8(q3, 4)), x_hi);

            /* 4-row parallel horizontal reduction into a single int32x4_t */
            int32x4_t p01 = vpaddq_s32(a0, a1);
            int32x4_t p23 = vpaddq_s32(a2, a3);
            int32x4_t dots = vsubq_s32(vpaddq_s32(p01, p23), x_sum8);

            uint16_t d_raw[4];
            memcpy(&d_raw[0], &w0[b].d_f16, 2);
            memcpy(&d_raw[1], &w1[b].d_f16, 2);
            memcpy(&d_raw[2], &w2[b].d_f16, 2);
            memcpy(&d_raw[3], &w3[b].d_f16, 2);
            float32x4_t dw = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(d_raw)));
            float32x4_t scale = vmulq_n_f32(dw, x[b].d);

            acc = vfmaq_f32(acc, scale, vcvtq_f32_s32(dots));
        }

        vst1q_f32(y + r, acc);
    }

    /* Tail rows (rows % 4) */
    for (; r < rows; r++) {
        const pb_q4_0_block_t *wr = weights + r * nb;
        float acc = 0.0f;
        for (size_t b = 0; b < nb; b++) {
            const int8x16_t x_lo = vld1q_s8(x[b].qs);
            const int8x16_t x_hi = vld1q_s8(x[b].qs + 16);
            int32x4_t xs = vdotq_s32(vdupq_n_s32(0), x_lo, ones);
            xs = vdotq_s32(xs, x_hi, ones);

            uint8x16_t q = vld1q_u8(wr[b].qs);
            int32x4_t a = vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(q, mask0f)), x_lo);
            a = vdotq_s32(a, vreinterpretq_s8_u8(vshrq_n_u8(q, 4)), x_hi);

            int32_t dot = vaddvq_s32(a) - (vaddvq_s32(xs) * 8);
            acc += (load_f16_as_f32(&wr[b]) * x[b].d) * (float)dot;
        }
        y[r] = acc;
    }
}
#else
void pb_q4_gemv(
    const pb_q4_0_block_t *weights,
    const pb_q8_0_block_t *x,
    float *y,
    size_t rows,
    size_t cols
) {
    const size_t nb = cols / PB_Q4_BLOCK_SIZE;
    for (size_t r = 0; r < rows; r++) {
        const pb_q4_0_block_t *row_w = weights + r * nb;
        float acc = 0.0f;
        for (size_t b = 0; b < nb; b++) {
            int32_t isum = 0;
            for (int j = 0; j < 16; j++) {
                uint8_t p = row_w[b].qs[j];
                isum += ((int32_t)(p & 0x0Fu) - 8) * (int32_t)x[b].qs[j]
                      + ((int32_t)(p >> 4) - 8) * (int32_t)x[b].qs[j + 16];
            }
            acc += (pb_fp16_to_fp32(row_w[b].d_f16) * x[b].d) * (float)isum;
        }
        y[r] = acc;
    }
}
#endif
