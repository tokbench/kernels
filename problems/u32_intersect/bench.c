#include "tokbench_abi.h"
#include "burst_harness.h"
#include "verifier_common.h"
#include "reference.h"

#include <stdio.h>
#include <stdlib.h>

#define WARMUP_RUNS 5
#define BENCH_RUNS  40

static void gen_sorted_step(pb_rng_t *rng, uint32_t *arr, size_t n, uint32_t max_step) {
    uint32_t cur = 1u + (pb_rng_u32(rng) % max_step);
    for (size_t i = 0; i < n; i++) {
        arr[i] = cur;
        cur += 1u + (pb_rng_u32(rng) % max_step);
    }
}

typedef struct {
    uint32_t *a;
    uint32_t *b;
    uint32_t *out;
    uint32_t *ref;
    size_t n;
    size_t m;
    size_t ref_k;
} regime_t;

static regime_t make_regime(pb_rng_t *rng, size_t n, size_t m, uint32_t step_a, uint32_t step_b) {
    regime_t r;
    r.n = n;
    r.m = m;
    r.a = (uint32_t *)malloc(n * sizeof(uint32_t));
    r.b = (uint32_t *)malloc(m * sizeof(uint32_t));
    size_t cap = (n < m) ? n : m;
    r.out = (uint32_t *)malloc(cap * sizeof(uint32_t));
    r.ref = (uint32_t *)malloc(cap * sizeof(uint32_t));
    gen_sorted_step(rng, r.a, n, step_a);
    gen_sorted_step(rng, r.b, m, step_b);
    r.ref_k = pb_u32_intersect_ref(r.a, r.n, r.b, r.m, r.ref);
    return r;
}

static void free_regime(regime_t *r) {
    free(r->a); free(r->b); free(r->out); free(r->ref);
}

static int verify_regime(regime_t *r, const char *name) {
    size_t k = pb_u32_intersect(r->a, r->n, r->b, r->m, r->out);
    if (k != r->ref_k || (k > 0 && memcmp(r->out, r->ref, k * sizeof(uint32_t)) != 0)) {
        fprintf(stderr, "BENCH ABORT: mismatch in regime %s (got=%zu ref=%zu)\n", name, k, r->ref_k);
        return 0;
    }
    return 1;
}

int main(void) {
    pb_pin_pcore();

    pb_rng_t rng;
    pb_rng_init(&rng, 0x50425F5533323031ULL);

    /* 4 real-world regimes (including both skew directions for symmetry) */
    regime_t r_dense      = make_regime(&rng, 131072, 131072, 7u,   7u);   /* ~25% overlap */
    regime_t r_skewed     = make_regime(&rng,   4096, 262144, 192u, 3u);   /* 1:64 posting list */
    regime_t r_skewed_rev = make_regime(&rng, 262144,   4096, 3u,   192u); /* 64:1 posting list */
    regime_t r_sparse     = make_regime(&rng, 131072, 131072, 180u, 180u); /* ~1% overlap */

    if (!verify_regime(&r_dense, "dense") ||
        !verify_regime(&r_skewed, "skewed") ||
        !verify_regime(&r_skewed_rev, "skewed_rev") ||
        !verify_regime(&r_sparse, "sparse")) {
        return 1;
    }

    size_t total_elems = (r_dense.n + r_dense.m) +
                         (r_skewed.n + r_skewed.m) +
                         (r_skewed_rev.n + r_skewed_rev.m) +
                         (r_sparse.n + r_sparse.m);

    /* 1. Cold Burst (Idle -> Immediate Composite Burst) */
    pb_sleep_ms(120);
    uint64_t t0 = pb_now_ns();
    size_t k1 = pb_u32_intersect(r_dense.a, r_dense.n, r_dense.b, r_dense.m, r_dense.out);
    size_t k2 = pb_u32_intersect(r_skewed.a, r_skewed.n, r_skewed.b, r_skewed.m, r_skewed.out);
    size_t k3 = pb_u32_intersect(r_skewed_rev.a, r_skewed_rev.n, r_skewed_rev.b, r_skewed_rev.m, r_skewed_rev.out);
    size_t k4 = pb_u32_intersect(r_sparse.a, r_sparse.n, r_sparse.b, r_sparse.m, r_sparse.out);
    uint64_t cold_ns = pb_now_ns() - t0;
    pb_escape(k1 ^ (k2 << 16) ^ (k3 << 32) ^ (k4 << 48));

    /* 2. Warmup */
    for (int i = 0; i < WARMUP_RUNS; i++) {
        size_t a = pb_u32_intersect(r_dense.a, r_dense.n, r_dense.b, r_dense.m, r_dense.out);
        size_t b = pb_u32_intersect(r_skewed.a, r_skewed.n, r_skewed.b, r_skewed.m, r_skewed.out);
        size_t c = pb_u32_intersect(r_skewed_rev.a, r_skewed_rev.n, r_skewed_rev.b, r_skewed_rev.m, r_skewed_rev.out);
        size_t d = pb_u32_intersect(r_sparse.a, r_sparse.n, r_sparse.b, r_sparse.m, r_sparse.out);
        pb_escape(a + b + c + d);
    }

    /* 3. Timed Composite + Per-Regime Peak Bursts */
    uint64_t samples[BENCH_RUNS];
    uint64_t best_dense = UINT64_MAX, best_skewed = UINT64_MAX, best_skewed_rev = UINT64_MAX, best_sparse = UINT64_MAX;
    for (int i = 0; i < BENCH_RUNS; i++) {
        uint64_t s0 = pb_now_ns();
        size_t a = pb_u32_intersect(r_dense.a, r_dense.n, r_dense.b, r_dense.m, r_dense.out);
        uint64_t s1 = pb_now_ns();
        size_t b = pb_u32_intersect(r_skewed.a, r_skewed.n, r_skewed.b, r_skewed.m, r_skewed.out);
        uint64_t s2 = pb_now_ns();
        size_t c = pb_u32_intersect(r_skewed_rev.a, r_skewed_rev.n, r_skewed_rev.b, r_skewed_rev.m, r_skewed_rev.out);
        uint64_t s3 = pb_now_ns();
        size_t d = pb_u32_intersect(r_sparse.a, r_sparse.n, r_sparse.b, r_sparse.m, r_sparse.out);
        uint64_t s4 = pb_now_ns();

        uint64_t d1 = s1 - s0, d2 = s2 - s1, d3 = s3 - s2, d4 = s4 - s3;
        if (d1 < best_dense)      best_dense = d1;
        if (d2 < best_skewed)     best_skewed = d2;
        if (d3 < best_skewed_rev) best_skewed_rev = d3;
        if (d4 < best_sparse)     best_sparse = d4;
        samples[i] = d1 + d2 + d3 + d4;
        pb_escape(a ^ b ^ c ^ d ^ (a ? r_dense.out[a - 1] : 0));
    }

    pb_burst_stats_t st = pb_compute_stats(cold_ns, samples, BENCH_RUNS);
    double peak_s = st.peak_ns * 1e-9;
    double peak_melems_s       = ((double)total_elems / peak_s) / 1e6;
    double dense_melems_s      = ((double)(r_dense.n + r_dense.m) / (best_dense * 1e-9)) / 1e6;
    double skewed_melems_s     = ((double)(r_skewed.n + r_skewed.m) / (best_skewed * 1e-9)) / 1e6;
    double skewed_rev_melems_s = ((double)(r_skewed_rev.n + r_skewed_rev.m) / (best_skewed_rev * 1e-9)) / 1e6;
    double sparse_melems_s     = ((double)(r_sparse.n + r_sparse.m) / (best_sparse * 1e-9)) / 1e6;

    printf("{\n"
           "  \"problem\": \"u32_intersect\",\n"
           "  \"total_elems\": %zu,\n"
           "  \"matches_dense\": %zu,\n"
           "  \"matches_skewed\": %zu,\n"
           "  \"matches_skewed_rev\": %zu,\n"
           "  \"matches_sparse\": %zu,\n"
           "  \"cold_ns\": %.1f,\n"
           "  \"peak_ns\": %.1f,\n"
           "  \"p50_ns\": %.1f,\n"
           "  \"p95_ns\": %.1f,\n"
           "  \"cv_pct\": %.3f,\n"
           "  \"ramp_ratio\": %.3f,\n"
           "  \"peak_melems_s\": %.3f,\n"
           "  \"dense_melems_s\": %.3f,\n"
           "  \"skewed_melems_s\": %.3f,\n"
           "  \"skewed_rev_melems_s\": %.3f,\n"
           "  \"sparse_melems_s\": %.3f\n"
           "}\n",
           total_elems, r_dense.ref_k, r_skewed.ref_k, r_skewed_rev.ref_k, r_sparse.ref_k,
           st.cold_ns, st.peak_ns, st.p50_ns, st.p95_ns,
           st.cv_pct, st.ramp_ratio,
           peak_melems_s, dense_melems_s, skewed_melems_s, skewed_rev_melems_s, sparse_melems_s);

    free_regime(&r_dense);
    free_regime(&r_skewed);
    free_regime(&r_skewed_rev);
    free_regime(&r_sparse);
    return 0;
}
