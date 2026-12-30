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

    /* Stack-cached x_sum8 for typical LLM column widths (<= 4096 blocks = 131K cols)
     * eliminates redundant x_sum dot products across every row group! */
    int32_t x_sum8_stack[512];
    const int use_cache = (nb <= 512);
    if (use_cache) {
        for (size_t b = 0; b < nb; b++) {
            int8x16_t x_lo = vld1q_s8(x[b].qs);
            int8x16_t x_hi = vld1q_s8(x[b].qs + 16);
            int32x4_t xs = vdotq_s32(vdupq_n_s32(0), x_lo, ones);
            xs = vdotq_s32(xs, x_hi, ones);
            x_sum8_stack[b] = vaddvq_s32(xs) * 8;
        }
    }

    size_t r = 0;

    /* Rev 2: 8-row register-blocked NEON SDOT with cached x_sum8 + dual float32x4 accumulators.
     * Amortizes every x[b] load 8x and saturates all 4 Apple M3 Pro NEON execution pipes. */
    for (; r + 8 <= rows; r += 8) {
        const pb_q4_0_block_t *w0 = weights + (r + 0) * nb;
        const pb_q4_0_block_t *w1 = weights + (r + 1) * nb;
        const pb_q4_0_block_t *w2 = weights + (r + 2) * nb;
        const pb_q4_0_block_t *w3 = weights + (r + 3) * nb;
        const pb_q4_0_block_t *w4 = weights + (r + 4) * nb;
        const pb_q4_0_block_t *w5 = weights + (r + 5) * nb;
        const pb_q4_0_block_t *w6 = weights + (r + 6) * nb;
        const pb_q4_0_block_t *w7 = weights + (r + 7) * nb;

        float32x4_t acc_lo = vdupq_n_f32(0.0f);
        float32x4_t acc_hi = vdupq_n_f32(0.0f);

        for (size_t b = 0; b < nb; b++) {
            const int8x16_t x_lo = vld1q_s8(x[b].qs);
            const int8x16_t x_hi = vld1q_s8(x[b].qs + 16);
            int32_t xsum;
            if (use_cache) {
                xsum = x_sum8_stack[b];
            } else {
                int32x4_t xs = vdotq_s32(vdupq_n_s32(0), x_lo, ones);
                xs = vdotq_s32(xs, x_hi, ones);
                xsum = vaddvq_s32(xs) * 8;
            }
            const int32x4_t x_sum8 = vdupq_n_s32(xsum);
            const float dx = x[b].d;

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

            uint8x16_t q4 = vld1q_u8(w4[b].qs);
            int32x4_t a4 = vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(q4, mask0f)), x_lo);
            a4 = vdotq_s32(a4, vreinterpretq_s8_u8(vshrq_n_u8(q4, 4)), x_hi);

            uint8x16_t q5 = vld1q_u8(w5[b].qs);
            int32x4_t a5 = vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(q5, mask0f)), x_lo);
            a5 = vdotq_s32(a5, vreinterpretq_s8_u8(vshrq_n_u8(q5, 4)), x_hi);

            uint8x16_t q6 = vld1q_u8(w6[b].qs);
            int32x4_t a6 = vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(q6, mask0f)), x_lo);
            a6 = vdotq_s32(a6, vreinterpretq_s8_u8(vshrq_n_u8(q6, 4)), x_hi);

            uint8x16_t q7 = vld1q_u8(w7[b].qs);
            int32x4_t a7 = vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(q7, mask0f)), x_lo);
            a7 = vdotq_s32(a7, vreinterpretq_s8_u8(vshrq_n_u8(q7, 4)), x_hi);

            int32x4_t dots_lo = vsubq_s32(vpaddq_s32(vpaddq_s32(a0, a1), vpaddq_s32(a2, a3)), x_sum8);
            int32x4_t dots_hi = vsubq_s32(vpaddq_s32(vpaddq_s32(a4, a5), vpaddq_s32(a6, a7)), x_sum8);

            uint16_t d_lo[4], d_hi[4];
            memcpy(&d_lo[0], &w0[b].d_f16, 2);
            memcpy(&d_lo[1], &w1[b].d_f16, 2);
            memcpy(&d_lo[2], &w2[b].d_f16, 2);
            memcpy(&d_lo[3], &w3[b].d_f16, 2);
            memcpy(&d_hi[0], &w4[b].d_f16, 2);
            memcpy(&d_hi[1], &w5[b].d_f16, 2);
            memcpy(&d_hi[2], &w6[b].d_f16, 2);
            memcpy(&d_hi[3], &w7[b].d_f16, 2);

            float32x4_t dw_lo = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(d_lo)));
            float32x4_t dw_hi = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(d_hi)));

            acc_lo = vfmaq_f32(acc_lo, vmulq_n_f32(dw_lo, dx), vcvtq_f32_s32(dots_lo));
            acc_hi = vfmaq_f32(acc_hi, vmulq_n_f32(dw_hi, dx), vcvtq_f32_s32(dots_hi));
        }

        vst1q_f32(y + r + 0, acc_lo);
        vst1q_f32(y + r + 4, acc_hi);
    }

    /* Remaining rows (rows % 8) */
    for (; r < rows; r++) {
        const pb_q4_0_block_t *wr = weights + r * nb;
        float acc = 0.0f;
        for (size_t b = 0; b < nb; b++) {
            const int8x16_t x_lo = vld1q_s8(x[b].qs);
            const int8x16_t x_hi = vld1q_s8(x[b].qs + 16);
            int32_t xsum;
            if (use_cache) {
                xsum = x_sum8_stack[b];
            } else {
                int32x4_t xs = vdotq_s32(vdupq_n_s32(0), x_lo, ones);
                xs = vdotq_s32(xs, x_hi, ones);
                xsum = vaddvq_s32(xs) * 8;
            }
            uint8x16_t q = vld1q_u8(wr[b].qs);
            int32x4_t a = vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(q, mask0f)), x_lo);
            a = vdotq_s32(a, vreinterpretq_s8_u8(vshrq_n_u8(q, 4)), x_hi);
            int32_t dot = vaddvq_s32(a) - xsum;
            acc += (load_f16_as_f32(&wr[b]) * x[b].d) * (float)dot;
        }
        y[r] = acc;
    }
}
#else
void pb_q4_gemv(const pb_q4_0_block_t *weights, const pb_q8_0_block_t *x, float *y, size_t rows, size_t cols) {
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
