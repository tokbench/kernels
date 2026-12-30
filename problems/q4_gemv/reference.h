#ifndef PB_Q4_GEMV_REFERENCE_H
#define PB_Q4_GEMV_REFERENCE_H

#include "tokbench_abi.h"
#include <math.h>
#include <stddef.h>
#include <stdint.h>

/* Portable float32 -> IEEE-754 binary16 encoder for deterministic test generation. */
static inline uint16_t pb_fp32_to_fp16(float f) {
#if defined(__ARM_FP16_FORMAT_IEEE) || (defined(__FLT16_MANT_DIG__) && (!defined(_WIN32) || defined(__F16C__)))
    union { uint16_t u; _Float16 h; } conv;
    conv.h = (_Float16)f;
    return conv.u;
#else
    union { float f; uint32_t u; } in;
    in.f = f;
    uint32_t sign = (in.u >> 16) & 0x8000u;
    int32_t exp = (int32_t)((in.u >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = (in.u >> 13) & 0x03FFu;
    if (exp <= 0) return (uint16_t)sign;
    if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    return (uint16_t)(sign | ((uint32_t)exp << 10) | mant);
#endif
}

/* Frozen FP64-accumulated canonical reference for Q4_0 x Q8_0 GEMV. */
static inline void pb_q4_gemv_ref(
    const pb_q4_0_block_t *weights,
    const pb_q8_0_block_t *x,
    float *y,
    size_t rows,
    size_t cols
) {
    const size_t nb = cols / PB_Q4_BLOCK_SIZE;
    for (size_t r = 0; r < rows; r++) {
        const pb_q4_0_block_t *row_w = weights + r * nb;
        double acc = 0.0;
        for (size_t b = 0; b < nb; b++) {
            const float dw = pb_fp16_to_fp32(row_w[b].d_f16);
            const float dx = x[b].d;
            int32_t isum = 0;
            for (int j = 0; j < 16; j++) {
                const uint8_t packed = row_w[b].qs[j];
                const int32_t w0 = (int32_t)(packed & 0x0Fu) - 8;
                const int32_t w1 = (int32_t)(packed >> 4) - 8;
                isum += w0 * (int32_t)x[b].qs[j] + w1 * (int32_t)x[b].qs[j + 16];
            }
            acc += (double)dw * (double)dx * (double)isum;
        }
        y[r] = (float)acc;
    }
}

/* Unified accuracy contract shared across verifier.c, bench.c, and race_runner.c. */
#define PB_Q4_GEMV_REL_TOL 1e-4
#define PB_Q4_GEMV_ABS_TOL 5e-4

static inline int pb_q4_gemv_close(float got, float ref) {
    if (!isfinite(got) || !isfinite(ref)) return 0;
    double diff = fabs((double)got - (double)ref);
    double denom = fmax(fabs((double)ref), 1.0);
    return (diff <= PB_Q4_GEMV_ABS_TOL) || ((diff / denom) <= PB_Q4_GEMV_REL_TOL);
}

#endif /* PB_Q4_GEMV_REFERENCE_H */
