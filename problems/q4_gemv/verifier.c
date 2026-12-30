#include "peakbench_abi.h"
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
                x[b].qs[j] = (pb_rng_u32(rng) & 1u) ? 127 : -127;
            } else {
                x[b].qs[j] = (int8_t)((int32_t)(pb_rng_u32(rng) % 255u) - 127);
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

    pb_guarded_buf_t gw = pb_alloc_guarded(w_bytes > 0 ? w_bytes : 32, 2);
    pb_guarded_buf_t gx = pb_alloc_guarded(x_bytes > 0 ? x_bytes : 32, 4);
    pb_guarded_buf_t gy = pb_alloc_guarded(y_bytes > 0 ? y_bytes : 4, 4);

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

    int ok = 1;
    double max_abs = 0.0, max_rel = 0.0;
    for (size_t r = 0; r < rows; r++) {
        if (!isfinite(y[r])) {
            fprintf(stderr, "FAIL [%s]: non-finite output at row %zu\n", label, r);
            ok = 0;
            break;
        }
        double diff = fabs((double)y[r] - (double)ref[r]);
        double denom = fmax(fabs((double)ref[r]), 1.0);
        double rel = diff / denom;
        if (diff > max_abs) max_abs = diff;
        if (rel > max_rel) max_rel = rel;
        if (rel > 1e-4 && diff > 5e-4) {
            fprintf(stderr, "FAIL [%s]: row %zu mismatch got=%.6f ref=%.6f (abs=%.3e rel=%.3e)\n",
                    label, r, y[r], ref[r], diff, rel);
            ok = 0;
            break;
        }
    }

    free(ref);
    pb_free_guarded(&gw);
    pb_free_guarded(&gx);
    pb_free_guarded(&gy);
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
                if (fabs((double)y[i] - (double)ref[i]) > 1e-3) {
                    fprintf(stderr, "FAIL [stateless_round_%d] row %zu\n", r, i);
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
