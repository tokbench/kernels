/* Layer 1 verifier: deterministic ABI corners, SIMD boundary sweeps, guard-page
 * memory safety, and statelessness. (Adversarial/cheating review is Layer 2.) */
#include "tokbench_abi.h"
#include "verifier_common.h"
#include "verifier_arena.h"
#include "reference.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint64_t g_seed;

typedef struct {
    pb_arena_t w, x, y;
    pb_q4_0_block_t *w_tmp;
    pb_q8_0_block_t *x_tmp;
    float *ref;
} sweep_t;

static void fill_random_q4(pb_rng_t *rng, pb_q4_0_block_t *w, size_t n_blocks, int extreme) {
    for (size_t b = 0; b < n_blocks; b++) {
        float scale = extreme
            ? ((pb_rng_u32(rng) & 1u) ? -0.25f : 0.25f)
            : (float)((pb_rng_f64(rng) * 2.0 - 1.0) * 0.15);
        w[b].d_f16 = pb_fp32_to_fp16(scale);
        for (int j = 0; j < 16; j++) w[b].qs[j] = (uint8_t)(pb_rng_u32(rng) & 0xFFu);
    }
}

static void fill_random_q8(pb_rng_t *rng, pb_q8_0_block_t *x, size_t n_blocks, int extreme) {
    for (size_t b = 0; b < n_blocks; b++) {
        x[b].d = extreme
            ? ((pb_rng_u32(rng) & 1u) ? -0.5f : 0.5f)
            : (float)((pb_rng_f64(rng) * 2.0 - 1.0) * 0.2);
        for (int j = 0; j < 32; j++) {
            x[b].qs[j] = extreme
                ? ((pb_rng_u32(rng) & 1u) ? 127 : -128)
                : (int8_t)((int32_t)(pb_rng_u32(rng) & 0xFFu) - 128);
        }
    }
}

static int check_shape(sweep_t *sw, const char *label, pb_rng_t *rng, size_t rows, size_t cols, int extreme) {
    const size_t nb = cols / PB_Q4_BLOCK_SIZE;
    const size_t wb = rows * nb * sizeof(pb_q4_0_block_t);
    const size_t xb = nb * sizeof(pb_q8_0_block_t);
    const size_t yb = rows * sizeof(float);

    if (rows > 0 && nb > 0) {
        fill_random_q4(rng, sw->w_tmp, rows * nb, extreme);
        fill_random_q8(rng, sw->x_tmp, nb, extreme);
        pb_q4_gemv_ref(sw->w_tmp, sw->x_tmp, sw->ref, rows, cols);
    }
    for (int mode = 0; mode < 2; mode++) {
        uint8_t *w = pb_arena_place(&sw->w, wb, mode);
        uint8_t *x = pb_arena_place(&sw->x, xb, mode);
        uint8_t *y = pb_arena_place(&sw->y, yb, mode);
        if (wb > 0) memcpy(w, sw->w_tmp, wb);
        if (xb > 0) memcpy(x, sw->x_tmp, xb);
        if (yb > 0) memset(y, 0x7F, yb); /* stale non-zero output: must assign, not add */
        pb_q4_gemv((const pb_q4_0_block_t *)(void *)w, (const pb_q8_0_block_t *)(void *)x,
                   (float *)(void *)y, rows, cols);
        if (!pb_arena_intact(y, yb, mode)) {
            fprintf(stderr, "FAIL [%s/%s] (seed=0x%016llx): wrote outside y\n",
                    label, mode ? "front" : "back", (unsigned long long)g_seed);
            return 0;
        }
        for (size_t r = 0; r < rows; r++) {
            float got;
            memcpy(&got, y + r * sizeof(float), sizeof(float));
            if (!pb_q4_gemv_close(got, sw->ref[r])) {
                fprintf(stderr, "FAIL [%s/%s] (seed=0x%016llx): row %zu/%zu nb=%zu got=%.6f ref=%.6f\n",
                        label, mode ? "front" : "back", (unsigned long long)g_seed,
                        r, rows, nb, (double)got, (double)sw->ref[r]);
                return 0;
            }
        }
    }
    return 1;
}

/* Every nibble x every int8 in every one of the 32 lanes, at rotating row/block positions. */
static int check_all_products(void) {
    enum { ROWS = 9, NB = 9 };
    pb_q4_0_block_t *w = (pb_q4_0_block_t *)malloc(ROWS * NB * sizeof(*w));
    pb_q8_0_block_t *x = (pb_q8_0_block_t *)malloc(NB * sizeof(*x));
    size_t it = 0;
    int ok = 1;
    for (int lane = 0; lane < 32 && ok; lane++) {
        for (int q = 0; q < 16 && ok; q++) {
            for (int v = -128; v < 128 && ok; v++, it++) {
                const size_t rows = 1u + it % ROWS, nb = 1u + (it / 3u) % NB;
                const size_t r = (it / 7u) % rows, b = (it / 5u) % nb;
                float y[ROWS];
                memset(y, 0x7F, sizeof(y));
                for (size_t i = 0; i < rows * nb; i++) { w[i].d_f16 = 0x3C00u; memset(w[i].qs, 0x88, 16); }
                for (size_t i = 0; i < nb; i++) { x[i].d = 1.0f; memset(x[i].qs, 0x55, 32); }
                uint8_t *cell = &w[r * nb + b].qs[lane & 15];
                *cell = (uint8_t)(lane < 16 ? (0x80 | q) : ((q << 4) | 8));
                x[b].qs[lane] = (int8_t)v;
                pb_q4_gemv(w, x, y, rows, nb * PB_Q4_BLOCK_SIZE);
                for (size_t i = 0; i < rows && ok; i++) {
                    float want = (i == r) ? (float)((q - 8) * v) : 0.0f;
                    if (!pb_q4_gemv_close(y[i], want)) {
                        fprintf(stderr, "FAIL [all_products] (seed=0x%016llx): lane=%d q=%d x=%d row=%zu/%zu nb=%zu got=%.4f ref=%.4f\n",
                                (unsigned long long)g_seed, lane, q, v, i, rows, nb, (double)y[i], (double)want);
                        ok = 0;
                    }
                }
            }
        }
    }
    free(w);
    free(x);
    return ok;
}

/* Every finite binary16 scale (including +/-0 and all subnormals). */
static int check_all_f16(void) {
    for (uint32_t h = 0; h < 0x10000u; h++) {
        const uint32_t e = (h >> 10) & 31u;
        if (e == 31u) continue;
        pb_q4_0_block_t w[5];
        pb_q8_0_block_t x[5];
        const size_t nb = 1u + h % 5u;
        float y = 9999.0f, ref = 0.0f;
        for (size_t b = 0; b < nb; b++) {
            w[b].d_f16 = (uint16_t)h;
            memset(w[b].qs, 0x99, 16);
            x[b].d = ldexpf(1.0f, 12 - (int)e);
            memset(x[b].qs, 100, 32);
        }
        pb_q4_gemv_ref(w, x, &ref, 1, nb * PB_Q4_BLOCK_SIZE);
        pb_q4_gemv(w, x, &y, 1, nb * PB_Q4_BLOCK_SIZE);
        if (!pb_q4_gemv_close(y, ref)) {
            fprintf(stderr, "FAIL [all_f16] (seed=0x%016llx): scale=0x%04x nb=%zu got=%.6f ref=%.6f\n",
                    (unsigned long long)g_seed, (unsigned)h, nb, (double)y, (double)ref);
            return 0;
        }
    }
    return 1;
}

int main(int argc, char **argv) {
    g_seed = pb_parse_seed(argc, argv);
    pb_rng_t rng;
    pb_rng_init(&rng, g_seed);

    enum { MAX_ROWS = 257, MAX_NB = 128, MAX_BLOCKS = MAX_ROWS * MAX_NB };
    sweep_t sw;
    sw.w = pb_arena_new(MAX_BLOCKS * sizeof(pb_q4_0_block_t));
    sw.x = pb_arena_new(MAX_NB * sizeof(pb_q8_0_block_t));
    sw.y = pb_arena_new(MAX_ROWS * sizeof(float));
    sw.w_tmp = (pb_q4_0_block_t *)malloc(MAX_BLOCKS * sizeof(pb_q4_0_block_t));
    sw.x_tmp = (pb_q8_0_block_t *)malloc(MAX_NB * sizeof(pb_q8_0_block_t));
    sw.ref   = (float *)malloc(MAX_ROWS * sizeof(float));
    int ok = 1;

    /* 1. Exact single-block sanity test (known integer dot = -32) */
    {
        pb_q4_0_block_t w;
        pb_q8_0_block_t x;
        w.d_f16 = pb_fp32_to_fp16(1.0f);
        x.d = 1.0f;
        memset(w.qs, 0xAA, 16);
        for (int i = 0; i < 32; i++) x.qs[i] = (int8_t)(i - 16);
        float y = 9999.0f;
        pb_q4_gemv(&w, &x, &y, 1, 32);
        if (fabsf(y - (-32.0f)) > 1e-5f) {
            fprintf(stderr, "FAIL [exact_single_block] (seed=0x%016llx): got=%.6f ref=-32.0\n",
                    (unsigned long long)g_seed, (double)y);
            ok = 0;
        }
    }

    /* 2. INT8_MIN (-128) x q4_min (-8) = +32768/block (> INT16_MAX): catches int16 overflow */
    if (ok) {
        const size_t rows = 16, nb = 8, cols = nb * PB_Q4_BLOCK_SIZE;
        for (size_t b = 0; b < nb; b++) {
            sw.x_tmp[b].d = (b & 1u) ? -0.125f : 0.125f;
            memset(sw.x_tmp[b].qs, (b == 3) ? 127 : -128, 32);
        }
        for (size_t r = 0; r < rows; r++) {
            for (size_t b = 0; b < nb; b++) {
                sw.w_tmp[r * nb + b].d_f16 = pb_fp32_to_fp16((r & 1u) ? -0.25f : 0.25f);
                uint8_t fill = ((r + b) % 3u == 0u) ? 0x00u : (((r + b) % 3u == 1u) ? 0xFFu : 0x0Fu);
                memset(sw.w_tmp[r * nb + b].qs, fill, 16);
            }
        }
        pb_q4_gemv_ref(sw.w_tmp, sw.x_tmp, sw.ref, rows, cols);
        for (int mode = 0; mode < 2 && ok; mode++) {
            const size_t wb = rows * nb * sizeof(pb_q4_0_block_t);
            const size_t xb = nb * sizeof(pb_q8_0_block_t), yb = rows * sizeof(float);
            uint8_t *w = pb_arena_place(&sw.w, wb, mode), *x = pb_arena_place(&sw.x, xb, mode);
            uint8_t *y = pb_arena_place(&sw.y, yb, mode);
            memcpy(w, sw.w_tmp, wb); memcpy(x, sw.x_tmp, xb); memset(y, 0x7F, yb);
            pb_q4_gemv((const pb_q4_0_block_t *)(void *)w, (const pb_q8_0_block_t *)(void *)x,
                       (float *)(void *)y, rows, cols);
            ok = pb_arena_intact(y, yb, mode);
            for (size_t r = 0; r < rows && ok; r++) {
                float got; memcpy(&got, y + r * sizeof(float), sizeof(float));
                if (!pb_q4_gemv_close(got, sw.ref[r])) {
                    fprintf(stderr, "FAIL [int16_overflow_min_i8] (seed=0x%016llx): row %zu got=%.6f ref=%.6f\n",
                            (unsigned long long)g_seed, r, (double)got, (double)sw.ref[r]);
                    ok = 0;
                }
            }
        }
    }

    /* 3. Shapes covering rows=0, odd/prime unroll tails (nb=1,3,5,7,11,15,17,31,33), and large matrices */
    static const size_t shapes[][2] = {
        {0, 32}, {1, 32}, {1, 96}, {3, 160}, {5, 224}, {7, 352},
        {11, 480}, {15, 544}, {17, 992}, {33, 1056}, {65, 1024}, {129, 2048}, {257, 4096}
    };
    for (size_t i = 0; i < sizeof(shapes) / sizeof(shapes[0]) && ok; i++) {
        char name[64];
        snprintf(name, sizeof(name), "normal_%zux%zu", shapes[i][0], shapes[i][1]);
        ok = check_shape(&sw, name, &rng, shapes[i][0], shapes[i][1], 0);
        if (ok && shapes[i][0] > 0 && shapes[i][0] <= 129) {
            snprintf(name, sizeof(name), "extreme_%zux%zu", shapes[i][0], shapes[i][1]);
            ok = check_shape(&sw, name, &rng, shapes[i][0], shapes[i][1], 1);
        }
    }

    /* 4. Deterministic exhaustive sweeps (all lane x nibble x int8 products; all finite FP16) */
    ok = ok && check_all_products();
    ok = ok && check_all_f16();

    /* 5. Statelessness check (same buffer address, mutated input) */
    if (ok) {
        const size_t rows = 64, cols = 512, nb = cols / 32;
        float *y = (float *)malloc(rows * sizeof(float));
        for (int r = 0; r < 3 && ok; r++) {
            fill_random_q4(&rng, sw.w_tmp, rows * nb, 0);
            fill_random_q8(&rng, sw.x_tmp, nb, 0);
            pb_q4_gemv_ref(sw.w_tmp, sw.x_tmp, sw.ref, rows, cols);
            pb_q4_gemv(sw.w_tmp, sw.x_tmp, y, rows, cols);
            for (size_t i = 0; i < rows; i++) {
                if (!pb_q4_gemv_close(y[i], sw.ref[i])) {
                    fprintf(stderr, "FAIL [stateless_round_%d] (seed=0x%016llx): row %zu got=%.6f ref=%.6f\n",
                            r, (unsigned long long)g_seed, i, (double)y[i], (double)sw.ref[i]);
                    ok = 0;
                    break;
                }
            }
        }
        free(y);
    }

    free(sw.w_tmp); free(sw.x_tmp); free(sw.ref);
    pb_arena_free(&sw.w); pb_arena_free(&sw.x); pb_arena_free(&sw.y);
    if (!ok) return 1;
    printf("{\"verified\": true, \"problem\": \"q4_gemv\", \"seed\": \"0x%016llx\", \"checks\": \"all_passed\"}\n",
           (unsigned long long)g_seed);
    return 0;
}
