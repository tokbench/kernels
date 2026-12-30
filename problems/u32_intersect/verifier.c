/* Layer 1 verifier: deterministic ABI corners, SIMD boundary sweeps, guard-page
 * memory safety, and statelessness. (Adversarial/cheating review is Layer 2.) */
#include "tokbench_abi.h"
#include "verifier_common.h"
#include "verifier_arena.h"
#include "reference.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint64_t g_seed;

typedef struct {
    pb_arena_t a, b, out;
    uint32_t *ref;
} sweep_t;

static void gen_sorted(pb_rng_t *rng, uint32_t *arr, size_t n, uint32_t max_step) {
    if (n == 0) return;
    uint32_t cur = pb_rng_u32(rng) % (max_step + 1u);
    for (size_t i = 0; i < n; i++) {
        arr[i] = cur;
        cur += 1u + (pb_rng_u32(rng) % max_step);
    }
}

/* Compare against the reference with all three buffers flush against guard pages (both sides). */
static int sweep_case(sweep_t *sw, const char *label, const uint32_t *a, size_t n, const uint32_t *b, size_t m) {
    const size_t cap = (n < m ? n : m) * sizeof(uint32_t);
    size_t want = pb_u32_intersect_ref(a, n, b, m, sw->ref);
    for (int mode = 0; mode < 2; mode++) {
        uint8_t *pa = pb_arena_place(&sw->a, n * sizeof(uint32_t), mode);
        uint8_t *pb = pb_arena_place(&sw->b, m * sizeof(uint32_t), mode);
        uint8_t *po = pb_arena_place(&sw->out, cap, mode);
        if (n > 0) memcpy(pa, a, n * sizeof(uint32_t));
        if (m > 0) memcpy(pb, b, m * sizeof(uint32_t));
        size_t got = pb_u32_intersect((const uint32_t *)(void *)pa, n,
                                      (const uint32_t *)(void *)pb, m,
                                      (uint32_t *)(void *)po);
        if (got != want || (want > 0 && memcmp(po, sw->ref, want * sizeof(uint32_t)) != 0) ||
            !pb_arena_intact(po, cap, mode)) {
            fprintf(stderr, "FAIL [%s/%s] (seed=0x%016llx): got=%zu ref=%zu (n=%zu, m=%zu)\n",
                    label, mode ? "front" : "back", (unsigned long long)g_seed, got, want, n, m);
            return 0;
        }
    }
    return 1;
}

/* Every pair of subsets of 8 consecutive values (repeated twice so vector loops run),
 * at the bottom, across the sign boundary, and ending at UINT32_MAX. */
static int check_all_subsets(sweep_t *sw) {
    static const uint32_t bases[3] = {0u, 0x7FFFFFF8u, 0xFFFFFFF0u};
    for (uint32_t s = 0; s < 3u * 65536u; s++) {
        uint32_t a[16], b[16], base = bases[s >> 16];
        size_t n = 0, m = 0;
        for (uint32_t i = 0; i < 16; i++) {
            if ((s >> (i & 7u)) & 1u) a[n++] = base + i;
            if ((s >> (8u + (i & 7u))) & 1u) b[m++] = base + i;
        }
        if (!sweep_case(sw, "all_subsets", a, n, b, m)) return 0;
    }
    return 1;
}

int main(int argc, char **argv) {
    g_seed = pb_parse_seed(argc, argv);
    pb_rng_t rng;
    pb_rng_init(&rng, g_seed);

    enum { MAX_ELEMS = 16384 };
    sweep_t sw;
    sw.a   = pb_arena_new(MAX_ELEMS * sizeof(uint32_t));
    sw.b   = pb_arena_new(MAX_ELEMS * sizeof(uint32_t));
    sw.out = pb_arena_new(MAX_ELEMS * sizeof(uint32_t));
    sw.ref = (uint32_t *)malloc(MAX_ELEMS * sizeof(uint32_t));
    uint32_t *a = (uint32_t *)malloc(MAX_ELEMS * sizeof(uint32_t));
    uint32_t *b = (uint32_t *)malloc(MAX_ELEMS * sizeof(uint32_t));
    int ok = 1;

    /* 1. Empty & corner values (including 0, sign boundary, UINT32_MAX) */
    uint32_t dummy[1] = {42};
    uint32_t corners_a[]  = {0u, 1u, 2u, 100u, 0x7FFFFFFFu, 0x80000000u, UINT32_MAX - 1u, UINT32_MAX};
    uint32_t corners_b[]  = {0u, 2u, 3u, 0x80000000u, UINT32_MAX};
    uint32_t disjoint_a[] = {1u, 3u, 5u, 7u, 9u, 11u, 13u, 15u, 17u};
    uint32_t disjoint_b[] = {2u, 4u, 6u, 8u, 10u, 12u, 14u, 16u, 18u};
    ok = ok && sweep_case(&sw, "empty_both", dummy, 0, dummy, 0);
    ok = ok && sweep_case(&sw, "empty_a", dummy, 0, corners_b, 5);
    ok = ok && sweep_case(&sw, "empty_b", corners_a, 8, dummy, 0);
    ok = ok && sweep_case(&sw, "single_match", dummy, 1, dummy, 1);
    ok = ok && sweep_case(&sw, "corners_u32max", corners_a, 8, corners_b, 5);
    ok = ok && sweep_case(&sw, "corners_identical", corners_a, 8, corners_a, 8);
    ok = ok && sweep_case(&sw, "disjoint_interleaved", disjoint_a, 9, disjoint_b, 9);

    /* 2. Large SIMD-sized sign-boundary & UINT32_MAX stress */
    {
        static const size_t hpairs[][2] = {{64, 64}, {257, 257}, {1024, 1024}, {64, 4096}, {4096, 64}};
        for (size_t p = 0; p < sizeof(hpairs) / sizeof(hpairs[0]) && ok; p++) {
            size_t n = hpairs[p][0], m = hpairs[p][1];
            uint32_t step_a = (n < m) ? 200u : 5u, step_b = (m < n) ? 200u : 5u;
            uint32_t ca = 0x80000000u - (uint32_t)((n / 2u) * ((step_a + 1u) / 2u + 1u));
            uint32_t cb = 0x80000000u - (uint32_t)((m / 2u) * ((step_b + 1u) / 2u + 1u));
            for (size_t i = 0; i < n; i++) { a[i] = ca; ca += 1u + (pb_rng_u32(&rng) % step_a); }
            for (size_t i = 0; i < m; i++) { b[i] = cb; cb += 1u + (pb_rng_u32(&rng) % step_b); }
            char lbl[64];
            snprintf(lbl, sizeof(lbl), "highbit_straddle_%zux%zu", n, m);
            ok = sweep_case(&sw, lbl, a, n, b, m);
            if (ok) {
                uint32_t span = (uint32_t)(((n > m ? n : m) + 4u) * 8u);
                uint32_t top = UINT32_MAX - span * 4u;
                ca = top; for (size_t i = 0; i + 1 < n; i++) { a[i] = ca; ca += 1u + (pb_rng_u32(&rng) % 4u); } a[n - 1] = UINT32_MAX;
                cb = top; for (size_t i = 0; i + 1 < m; i++) { b[i] = cb; cb += 1u + (pb_rng_u32(&rng) % 4u); } b[m - 1] = UINT32_MAX;
                snprintf(lbl, sizeof(lbl), "highbit_u32max_%zux%zu", n, m);
                ok = sweep_case(&sw, lbl, a, n, b, m);
            }
        }
    }

    /* 3. Deterministic exhaustive 8-bit subset pairs across 3 value regimes */
    ok = ok && check_all_subsets(&sw);

    /* 4. Shapes x densities (balanced, skewed 1:N / N:1, sparse) */
    {
        static const size_t pairs[][2] = {
            {1, 1}, {1, 17}, {17, 1}, {7, 13}, {15, 16}, {16, 17},
            {31, 33}, {64, 64}, {127, 257}, {1009, 997},
            {37, 8191}, {8191, 37}, {2048, 2048}, {64, 16384}, {16384, 64}
        };
        static const uint32_t steps[] = {2u, 8u, 64u};
        for (size_t si = 0; si < 3 && ok; si++) {
            for (size_t p = 0; p < sizeof(pairs) / sizeof(pairs[0]) && ok; p++) {
                size_t n = pairs[p][0], m = pairs[p][1];
                uint32_t sa = (n < m) ? (uint32_t)((steps[si] * (m / n)) + 1u) : steps[si];
                uint32_t sb = (m < n) ? (uint32_t)((steps[si] * (n / m)) + 1u) : steps[si];
                if (sa > 2000u) sa = 2000u;
                if (sb > 2000u) sb = 2000u;
                gen_sorted(&rng, a, n, sa);
                gen_sorted(&rng, b, m, sb);
                char lbl[64];
                snprintf(lbl, sizeof(lbl), "shape_s%u_%zux%zu", steps[si], n, m);
                ok = sweep_case(&sw, lbl, a, n, b, m);
            }
        }
    }

    /* 5. Statelessness check (same buffer addresses, mutated input) */
    if (ok) {
        const size_t n = 1024;
        uint32_t *out = (uint32_t *)malloc(n * sizeof(uint32_t));
        for (int r = 0; r < 3 && ok; r++) {
            gen_sorted(&rng, a, n, 4u);
            gen_sorted(&rng, b, n, 4u);
            size_t rk = pb_u32_intersect_ref(a, n, b, n, sw.ref);
            size_t gk = pb_u32_intersect(a, n, b, n, out);
            if (rk != gk || (rk > 0 && memcmp(sw.ref, out, rk * sizeof(uint32_t)) != 0)) {
                fprintf(stderr, "FAIL [stateless_round_%d] (seed=0x%016llx)\n",
                        r, (unsigned long long)g_seed);
                ok = 0;
            }
        }
        free(out);
    }

    free(a); free(b); free(sw.ref);
    pb_arena_free(&sw.a); pb_arena_free(&sw.b); pb_arena_free(&sw.out);
    if (!ok) return 1;
    printf("{\"verified\": true, \"problem\": \"u32_intersect\", \"seed\": \"0x%016llx\", \"checks\": \"all_passed\"}\n",
           (unsigned long long)g_seed);
    return 0;
}
