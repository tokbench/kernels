#include "tokbench_abi.h"
#include "verifier_common.h"
#include "reference.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void gen_sorted(pb_rng_t *rng, uint32_t *arr, size_t n, uint32_t max_step) {
    if (n == 0) return;
    uint32_t cur = pb_rng_u32(rng) % (max_step + 1u);
    for (size_t i = 0; i < n; i++) {
        arr[i] = cur;
        uint32_t step = 1u + (pb_rng_u32(rng) % max_step);
        cur += step;
    }
}

static int check_case(
    const char *label,
    const uint32_t *a, size_t n,
    const uint32_t *b, size_t m
) {
    size_t out_cap = (n < m) ? n : m;
    uint32_t *ref_out = (uint32_t *)malloc((out_cap > 0 ? out_cap : 1) * sizeof(uint32_t));
    size_t ref_k = pb_u32_intersect_ref(a, n, b, m, ref_out);

    int ok = 1;
    for (int guard_front = 0; guard_front < 2 && ok; guard_front++) {
        pb_guarded_buf_t ga = pb_alloc_guarded_ex(n > 0 ? n * sizeof(uint32_t) : 4, 4, guard_front);
        pb_guarded_buf_t gb = pb_alloc_guarded_ex(m > 0 ? m * sizeof(uint32_t) : 4, 4, guard_front);
        pb_guarded_buf_t go = pb_alloc_guarded_ex(out_cap > 0 ? out_cap * sizeof(uint32_t) : 4, 4, guard_front);

        if (n > 0) memcpy(ga.ptr, a, n * sizeof(uint32_t));
        if (m > 0) memcpy(gb.ptr, b, m * sizeof(uint32_t));

        size_t got_k = pb_u32_intersect((const uint32_t *)ga.ptr, n,
                                        (const uint32_t *)gb.ptr, m,
                                        (uint32_t *)go.ptr);

        if (got_k != ref_k) {
            fprintf(stderr, "FAIL [%s/%s]: count mismatch got=%zu ref=%zu (n=%zu, m=%zu)\n",
                    label, guard_front ? "front" : "back", got_k, ref_k, n, m);
            ok = 0;
        } else if (ref_k > 0) {
            const uint32_t *got_out = (const uint32_t *)go.ptr;
            for (size_t i = 0; i < ref_k; i++) {
                if (got_out[i] != ref_out[i]) {
                    fprintf(stderr, "FAIL [%s/%s]: element mismatch at %zu: got=%u ref=%u\n",
                            label, guard_front ? "front" : "back", i, got_out[i], ref_out[i]);
                    ok = 0;
                    break;
                }
                if (i > 0 && got_out[i] <= got_out[i - 1]) {
                    fprintf(stderr, "FAIL [%s/%s]: output not strictly increasing at %zu\n",
                            label, guard_front ? "front" : "back", i);
                    ok = 0;
                    break;
                }
            }
        }

        pb_free_guarded(&ga);
        pb_free_guarded(&gb);
        pb_free_guarded(&go);
    }

    free(ref_out);
    return ok;
}

int main(int argc, char **argv) {
    uint64_t seed = pb_parse_seed(argc, argv);
    pb_rng_t rng;
    pb_rng_init(&rng, seed);

    /* 1. Empty & corner values (including 0 and UINT32_MAX) */
    uint32_t dummy[1] = {42};
    uint32_t corners_a[] = {0u, 1u, 2u, 100u, 0x7FFFFFFFu, 0x80000000u, UINT32_MAX - 1u, UINT32_MAX};
    uint32_t corners_b[] = {0u, 2u, 3u, 0x80000000u, UINT32_MAX};
    uint32_t disjoint_a[] = {1u, 3u, 5u, 7u, 9u, 11u, 13u, 15u, 17u};
    uint32_t disjoint_b[] = {2u, 4u, 6u, 8u, 10u, 12u, 14u, 16u, 18u};

    if (!check_case("empty_both", dummy, 0, dummy, 0)) return 1;
    if (!check_case("empty_a", dummy, 0, corners_b, 5)) return 1;
    if (!check_case("empty_b", corners_a, 8, dummy, 0)) return 1;
    if (!check_case("single_match", dummy, 1, dummy, 1)) return 1;
    if (!check_case("corners_u32max", corners_a, 8, corners_b, 5)) return 1;
    if (!check_case("corners_identical", corners_a, 8, corners_a, 8)) return 1;
    if (!check_case("disjoint_interleaved", disjoint_a, 9, disjoint_b, 9)) return 1;

    /* 1b. Large SIMD-sized high-bit (>= 0x80000000..UINT32_MAX) & sign-boundary stress.
     * Catches broken signed int32 SIMD comparisons inside 16/32-element main loops and
     * sentinel 0xFFFFFFFF assumptions. */
    {
        const size_t hpairs[][2] = {{64, 64}, {257, 257}, {1024, 1024}, {64, 4096}, {4096, 64}};
        for (size_t p = 0; p < sizeof(hpairs) / sizeof(hpairs[0]); p++) {
            size_t n = hpairs[p][0], m = hpairs[p][1];
            uint32_t *a = (uint32_t *)malloc(n * sizeof(uint32_t));
            uint32_t *b = (uint32_t *)malloc(m * sizeof(uint32_t));

            /* Mode 0: straddle 0x7FFFFFFF -> 0x80000000 right in the middle of both arrays */
            uint32_t step_a = (n < m) ? 200u : 5u;
            uint32_t step_b = (m < n) ? 200u : 5u;
            uint32_t base_a = 0x80000000u - (uint32_t)((n / 2u) * ((step_a + 1u) / 2u + 1u));
            uint32_t base_b = 0x80000000u - (uint32_t)((m / 2u) * ((step_b + 1u) / 2u + 1u));
            uint32_t ca = base_a, cb = base_b;
            for (size_t i = 0; i < n; i++) { a[i] = ca; ca += 1u + (pb_rng_u32(&rng) % step_a); }
            for (size_t i = 0; i < m; i++) { b[i] = cb; cb += 1u + (pb_rng_u32(&rng) % step_b); }
            char lbl[64];
            snprintf(lbl, sizeof(lbl), "highbit_straddle_%zux%zu", n, m);
            int ok = check_case(lbl, a, n, b, m);

            /* Mode 1: all elements in [0x80000000..UINT32_MAX], ending at exact UINT32_MAX */
            if (ok) {
                uint32_t span = (uint32_t)(((n > m ? n : m) + 4u) * 8u);
                uint32_t top_start = UINT32_MAX - span * 4u;
                ca = top_start;
                for (size_t i = 0; i + 1 < n; i++) { a[i] = ca; ca += 1u + (pb_rng_u32(&rng) % 4u); }
                a[n - 1] = UINT32_MAX;
                cb = top_start;
                for (size_t i = 0; i + 1 < m; i++) { b[i] = cb; cb += 1u + (pb_rng_u32(&rng) % 4u); }
                b[m - 1] = UINT32_MAX;
                snprintf(lbl, sizeof(lbl), "highbit_u32max_%zux%zu", n, m);
                ok = check_case(lbl, a, n, b, m);
            }
            free(a);
            free(b);
            if (!ok) return 1;
        }
    }

    /* 2. Blind runtime-seeded randomized stress across shapes & densities */
    const size_t pairs[][2] = {
        {1, 1}, {1, 17}, {17, 1}, {7, 13}, {15, 16}, {16, 17},
        {31, 33}, {64, 64}, {127, 257}, {1009, 997},
        {37, 8191}, {8191, 37}, {2048, 2048}, {64, 16384}
    };
    const uint32_t steps[] = {2u, 8u, 64u};
    size_t n_pairs = sizeof(pairs) / sizeof(pairs[0]);
    for (size_t st_i = 0; st_i < 3; st_i++) {
        uint32_t max_step = steps[st_i];
        for (size_t p = 0; p < n_pairs; p++) {
            size_t n = pairs[p][0];
            size_t m = pairs[p][1];
            uint32_t *a = (uint32_t *)malloc(n * sizeof(uint32_t));
            uint32_t *b = (uint32_t *)malloc(m * sizeof(uint32_t));
            /* Match value range roughly when skewed so intersections actually happen */
            uint32_t step_a = (n < m) ? (uint32_t)((max_step * (m / (n ? n : 1))) + 1u) : max_step;
            uint32_t step_b = (m < n) ? (uint32_t)((max_step * (n / (m ? m : 1))) + 1u) : max_step;
            if (step_a > 2000u) step_a = 2000u;
            if (step_b > 2000u) step_b = 2000u;
            gen_sorted(&rng, a, n, step_a);
            gen_sorted(&rng, b, m, step_b);
            char name[64];
            snprintf(name, sizeof(name), "rand_s%u_%zux%zu", max_step, n, m);
            int ok = check_case(name, a, n, b, m);
            free(a);
            free(b);
            if (!ok) return 1;
        }
    }

    /* 3. Statelessness check (same addresses, different content) */
    {
        size_t n = 1024, m = 1024;
        uint32_t *a = (uint32_t *)malloc(n * sizeof(uint32_t));
        uint32_t *b = (uint32_t *)malloc(m * sizeof(uint32_t));
        uint32_t *out = (uint32_t *)malloc(n * sizeof(uint32_t));
        uint32_t *ref = (uint32_t *)malloc(n * sizeof(uint32_t));
        for (int r = 0; r < 3; r++) {
            gen_sorted(&rng, a, n, 4u);
            gen_sorted(&rng, b, m, 4u);
            size_t rk = pb_u32_intersect_ref(a, n, b, m, ref);
            size_t gk = pb_u32_intersect(a, n, b, m, out);
            if (rk != gk || (rk > 0 && memcmp(ref, out, rk * sizeof(uint32_t)) != 0)) {
                fprintf(stderr, "FAIL [stateless_round_%d]\n", r);
                free(a); free(b); free(out); free(ref);
                return 1;
            }
        }
        free(a); free(b); free(out); free(ref);
    }

    printf("{\"verified\": true, \"problem\": \"u32_intersect\", \"seed\": \"0x%016llx\", \"checks\": \"all_passed\"}\n",
           (unsigned long long)seed);
    return 0;
}
