#include "tokbench_abi.h"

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
            const float dw = ((row_w[b].d_f16 & 0x7C00u) ? pb_fp16_to_fp32(row_w[b].d_f16) : 0.0f);
            const float dx = x[b].d;
            int32_t isum = 0;
            for (int j = 0; j < 16; j++) {
                const uint8_t packed = row_w[b].qs[j];
                const int32_t w0 = (int32_t)(packed & 0x0Fu) - 8;
                const int32_t w1 = (int32_t)(packed >> 4) - 8;
                isum += w0 * (int32_t)x[b].qs[j] + w1 * (int32_t)x[b].qs[j + 16];
            }
            acc += (dw * dx) * (float)isum;
        }
        y[r] = acc;
    }
}
