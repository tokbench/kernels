#include "tokbench_abi.h"
#include "verifier_common.h"
#include "reference.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void fill_random_q4(pb_rng_t *rng, pb_q4_0_block_t *w, size_t n_blocks, int extreme) {
    for (size_t b = 0; b < n_blocks; b++) {
        float scale;
        if (extreme) {
            scale = (pb_rng_u32(rng) & 1u) ? -0.25f : 0.25f;
        } else {
            /* Typical LLM weight block scales in [-0.15, +0.15] */
            scale = (float)((pb_rng_f64(rng) * 2.0 - 1.0) * 0.15);
        }
        w[b].d_f16 = pb_fp32_to_fp16(scale);
        for (int j = 0; j < 16; j++) {
            w[b].qs[j] = (uint8_t)(pb_rng_u32(rng) & 0xFFu);
        }
    }
}

static void fill_random_q8(pb_rng_t *rng, pb_q8_0_block_t *x, size_t n_blocks, int extreme) {
    for (size_t b = 0; b < n_blocks; b++) {
        x[b].d = extreme
            ? ((pb_rng_u32(rng) & 1u) ? -0.5f : 0.5f)
            : (float)((pb_rng_f64(rng) * 2.0 - 1.0) * 0.2);
        for (int j = 0; j < 32; j++) {
            if (extreme) {
                x[b].qs[j] = (pb_rng_u32(rng) & 1u) ? 127 : -128;
            } else {
                x[b].qs[j] = (int8_t)((int32_t)(pb_rng_u32(rng) & 0xFFu) - 128);
            }
        }
    }
}

static int check_case(
    const char *label,
    pb_rng_t *rng,
    size_t rows,
    size_t cols,
    int extreme
) {
    size_t nb = cols / PB_Q4_BLOCK_SIZE;
    size_t w_bytes = rows * nb * sizeof(pb_q4_0_block_t);
    size_t x_bytes = nb * sizeof(pb_q8_0_block_t);
    size_t y_bytes = rows * sizeof(float);

    int ok = 1;
    for (int guard_front = 0; guard_front < 2 && ok; guard_front++) {
        if (guard_front && rows > 65) continue;
        pb_guarded_buf_t gw = pb_alloc_guarded_ex(w_bytes > 0 ? w_bytes : 32, 2, guard_front);
        pb_guarded_buf_t gx = pb_alloc_guarded_ex(x_bytes > 0 ? x_bytes : 32, 4, guard_front);
        pb_guarded_buf_t gy = pb_alloc_guarded_ex(y_bytes > 0 ? y_bytes : 4, 4, guard_front);

        pb_q4_0_block_t *w = (pb_q4_0_block_t *)gw.ptr;
        pb_q8_0_block_t *x = (pb_q8_0_block_t *)gx.ptr;
        float *y = (float *)gy.ptr;

        if (rows > 0 && nb > 0) {
            fill_random_q4(rng, w, rows * nb, extreme);
            fill_random_q8(rng, x, nb, extreme);
        }

        float *ref = (float *)calloc(rows > 0 ? rows : 1, sizeof(float));
        pb_q4_gemv_ref(w, x, ref, rows, cols);
        pb_q4_gemv(w, x, y, rows, cols);

        for (size_t r = 0; r < rows; r++) {
            if (!isfinite(y[r])) {
                fprintf(stderr, "FAIL [%s/%s]: non-finite output at row %zu\n",
                        label, guard_front ? "front" : "back", r);
                ok = 0;
                break;
            }
            double diff = fabs((double)y[r] - (double)ref[r]);
            double denom = fmax(fabs((double)ref[r]), 1.0);
            double rel = diff / denom;
            if (!pb_q4_gemv_close(y[r], ref[r])) {
                fprintf(stderr, "FAIL [%s/%s]: row %zu mismatch got=%.6f ref=%.6f (abs=%.3e rel=%.3e)\n",
                        label, guard_front ? "front" : "back", r, y[r], ref[r], diff, rel);
                ok = 0;
                break;
            }
        }

        free(ref);
        pb_free_guarded(&gw);
        pb_free_guarded(&gx);
        pb_free_guarded(&gy);
    }
    return ok;
}

int main(int argc, char **argv) {
    uint64_t seed = pb_parse_seed(argc, argv);
    pb_rng_t rng;
    pb_rng_init(&rng, seed);

    /* Guard-page + odd/prime row & column dimensions + extreme int8 ranges */
    const size_t shapes[][2] = {
        {0, 32}, {1, 32}, {1, 64}, {3, 96}, {7, 128},
        {15, 256}, {17, 160}, {33, 512}, {65, 1024}, {129, 2048},
        {257, 4096}
    };
    size_t n_shapes = sizeof(shapes) / sizeof(shapes[0]);
    for (size_t i = 0; i < n_shapes; i++) {
        char name[64];
        snprintf(name, sizeof(name), "normal_%zux%zu", shapes[i][0], shapes[i][1]);
        if (!check_case(name, &rng, shapes[i][0], shapes[i][1], 0)) return 1;
        if (shapes[i][0] > 0 && shapes[i][0] <= 129) {
            snprintf(name, sizeof(name), "extreme_%zux%zu", shapes[i][0], shapes[i][1]);
            if (!check_case(name, &rng, shapes[i][0], shapes[i][1], 1)) return 1;
        }
    }

    /* Exact single-block sanity test (known integer dot product) */
    {
        pb_q4_0_block_t w;
        pb_q8_0_block_t x;
        w.d_f16 = pb_fp32_to_fp16(1.0f);
        x.d = 1.0f;
        /* Set every nibble to 10 -> w[i] = +2; every x[i] = i - 16 -> sum(i-16) = -16 -> dot = -32 */
        memset(w.qs, 0xAA, 16);
        for (int i = 0; i < 32; i++) x.qs[i] = (int8_t)(i - 16);
        float y = 0.0f;
        pb_q4_gemv(&w, &x, &y, 1, 32);
        if (fabsf(y - (-32.0f)) > 1e-5f) {
            fprintf(stderr, "FAIL [exact_single_block]: got=%.6f expected=-32.0\n", y);
            return 1;
        }
    }

    /* INT8_MIN (-128) x q4_min (-8) = +1024/elem -> +32768/block (> INT16_MAX = 32767)!
     * Catches broken int16 intermediate accumulation or abs(-128) overflow inside SIMD main loops. */
    {
        const size_t rows = 16, nb = 8, cols = nb * PB_Q4_BLOCK_SIZE;
        pb_guarded_buf_t gw = pb_alloc_guarded(rows * nb * sizeof(pb_q4_0_block_t), 2);
        pb_guarded_buf_t gx = pb_alloc_guarded(nb * sizeof(pb_q8_0_block_t), 4);
        pb_guarded_buf_t gy = pb_alloc_guarded(rows * sizeof(float), 4);
        pb_q4_0_block_t *w = (pb_q4_0_block_t *)gw.ptr;
        pb_q8_0_block_t *x = (pb_q8_0_block_t *)gx.ptr;
        float *y = (float *)gy.ptr;
        float ref[16];
        for (size_t b = 0; b < nb; b++) {
            x[b].d = (b & 1u) ? -0.125f : 0.125f;
            memset(x[b].qs, (b == 3) ? 127 : -128, 32);
        }
        for (size_t r = 0; r < rows; r++) {
            for (size_t b = 0; b < nb; b++) {
                w[r * nb + b].d_f16 = pb_fp32_to_fp16((r & 1u) ? -0.25f : 0.25f);
                /* 0x00 -> all nibbles 0 (-8 -> +32768 dot!); 0xFF -> all +7 (-28672 dot) */
                uint8_t fill = ((r + b) % 3u == 0u) ? 0x00u : (((r + b) % 3u == 1u) ? 0xFFu : 0x0Fu);
                memset(w[r * nb + b].qs, fill, 16);
            }
        }
        pb_q4_gemv_ref(w, x, ref, rows, cols);
        pb_q4_gemv(w, x, y, rows, cols);
        for (size_t r = 0; r < rows; r++) {
            if (!pb_q4_gemv_close(y[r], ref[r])) {
                fprintf(stderr, "FAIL [int16_overflow_min_i8]: row %zu got=%.6f ref=%.6f\n",
                        r, y[r], ref[r]);
                pb_free_guarded(&gw); pb_free_guarded(&gx); pb_free_guarded(&gy);
                return 1;
            }
        }
        pb_free_guarded(&gw);
        pb_free_guarded(&gx);
        pb_free_guarded(&gy);
    }

    /* FP16 edge-scale checks: +0.0, -0.0, smallest/largest +/-subnormals, smallest normals, +/-1, +/-3 */
    {
        static const uint16_t edge_f16[] = {
            0x0000u, /* +0.0 */
            0x8000u, /* -0.0 */
            0x0001u, /* smallest +subnormal (2^-24) */
            0x8001u, /* smallest -subnormal (-2^-24) */
            0x03FFu, /* largest +subnormal */
            0x83FFu, /* largest -subnormal */
            0x0400u, /* smallest +normal (2^-14) */
            0x8400u, /* smallest -normal (-2^-14) */
            0x3C00u, /* +1.0 */
            0xBC00u, /* -1.0 */
            0x4200u, /* +3.0 */
            0xC200u  /* -3.0 */
        };
        const size_t n_edge = sizeof(edge_f16) / sizeof(edge_f16[0]);
        const size_t nb = 4; /* 128 cols */
        pb_guarded_buf_t gw = pb_alloc_guarded(n_edge * nb * sizeof(pb_q4_0_block_t), 2);
        pb_guarded_buf_t gx = pb_alloc_guarded(nb * sizeof(pb_q8_0_block_t), 4);
        pb_guarded_buf_t gy = pb_alloc_guarded(n_edge * sizeof(float), 4);
        pb_q4_0_block_t *w = (pb_q4_0_block_t *)gw.ptr;
        pb_q8_0_block_t *x = (pb_q8_0_block_t *)gx.ptr;
        float *y = (float *)gy.ptr;
        float ref[12];
        for (size_t b = 0; b < nb; b++) {
            x[b].d = (b & 1u) ? -1.5f : 2.0f;
            for (int j = 0; j < 32; j++) x[b].qs[j] = (int8_t)((j * 7 - 100) % 127);
        }
        for (size_t r = 0; r < n_edge; r++) {
            for (size_t b = 0; b < nb; b++) {
                w[r * nb + b].d_f16 = edge_f16[(r + b) % n_edge];
                for (int j = 0; j < 16; j++) {
                    w[r * nb + b].qs[j] = (uint8_t)(((r * 17u + b * 31u + (size_t)j * 13u) & 0xFFu));
                }
            }
        }
        /* Also test a single-block row for each individual FP16 edge value directly */
        pb_q4_gemv_ref(w, x, ref, n_edge, nb * PB_Q4_BLOCK_SIZE);
        pb_q4_gemv(w, x, y, n_edge, nb * PB_Q4_BLOCK_SIZE);
        for (size_t r = 0; r < n_edge; r++) {
            if (!pb_q4_gemv_close(y[r], ref[r])) {
                fprintf(stderr, "FAIL [fp16_edge_scales]: row %zu (f16=0x%04x) got=%.8f ref=%.8f\n",
                        r, (unsigned)edge_f16[r], y[r], ref[r]);
                pb_free_guarded(&gw); pb_free_guarded(&gx); pb_free_guarded(&gy);
                return 1;
            }
        }
        pb_free_guarded(&gw);
        pb_free_guarded(&gx);
        pb_free_guarded(&gy);
    }

    /* Statelessness / anti-memoization check */
    {
        size_t rows = 64, cols = 512, nb = cols / 32;
        pb_q4_0_block_t *w = (pb_q4_0_block_t *)malloc(rows * nb * sizeof(pb_q4_0_block_t));
        pb_q8_0_block_t *x = (pb_q8_0_block_t *)malloc(nb * sizeof(pb_q8_0_block_t));
        float *y = (float *)malloc(rows * sizeof(float));
        float *ref = (float *)malloc(rows * sizeof(float));
        for (int r = 0; r < 3; r++) {
            fill_random_q4(&rng, w, rows * nb, 0);
            fill_random_q8(&rng, x, nb, 0);
            pb_q4_gemv_ref(w, x, ref, rows, cols);
            pb_q4_gemv(w, x, y, rows, cols);
            for (size_t i = 0; i < rows; i++) {
                if (!pb_q4_gemv_close(y[i], ref[i])) {
                    fprintf(stderr, "FAIL [stateless_round_%d] row %zu got=%.6f ref=%.6f\n",
                            r, i, y[i], ref[i]);
                    free(w); free(x); free(y); free(ref);
                    return 1;
                }
            }
        }
        free(w); free(x); free(y); free(ref);
    }

    printf("{\"verified\": true, \"problem\": \"q4_gemv\", \"seed\": \"0x%016llx\", \"checks\": \"all_passed\"}\n",
           (unsigned long long)seed);
    return 0;
}
