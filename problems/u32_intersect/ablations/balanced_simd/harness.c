#if !defined(_WIN32) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif
/* Controlled Multi-Variant Ablation Harness for u32_intersect / balanced_simd
 *
 * Loads compiled variant shared libraries (.dylib/.so/.dll) exporting:
 *   size_t pb_u32_ablation(const uint32_t *a, size_t n,
 *                          const uint32_t *b, size_t m, uint32_t *out);
 *
 * 1. Verifies every variant bit-exactly against pb_u32_intersect_ref on corner
 *    cases (empty, single, UINT32_MAX, 256/64K bucket straddles, 0%/100%
 *    overlap) AND on every timed benchmark corpus (with 0x5A poisoned output).
 * 2. Runs 24 interleaved forward/reverse round-robin timing passes across all
 *    variants on 3 controlled balanced regimes:
 *      - dense     (N=131072, max_step=7,     ~25% overlap)
 *      - sparse    (N=131072, max_step=180,   ~1% overlap)
 *      - wide_step (N=131072, max_step=40000, ~0.005% overlap; exposes prefix-bucket cliff)
 * 3. Emits machine-readable JSON on stdout and a compact table on stderr.
 */
#include "tokbench_abi.h"
#include "burst_harness.h"
#include "verifier_common.h"
#include "problems/u32_intersect/reference.h"

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
typedef HMODULE pb_lib_t;
static inline pb_lib_t pb_dlopen(const char *p) { return LoadLibraryA(p); }
static inline void *pb_dlsym(pb_lib_t l, const char *s) { return (void *)(uintptr_t)GetProcAddress(l, s); }
static inline void pb_dlclose(pb_lib_t l) { if (l) FreeLibrary(l); }
static inline const char *pb_dlerror(void) { return "LoadLibraryA/GetProcAddress failed"; }
#else
#include <dlfcn.h>
typedef void *pb_lib_t;
static inline pb_lib_t pb_dlopen(const char *p) { return dlopen(p, RTLD_NOW | RTLD_LOCAL); }
static inline void *pb_dlsym(pb_lib_t l, const char *s) { return dlsym(l, s); }
static inline void pb_dlclose(pb_lib_t l) { if (l) dlclose(l); }
static inline const char *pb_dlerror(void) { const char *e = dlerror(); return e ? e : "unknown"; }
#endif

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAX_VARIANTS 32
#define WARMUP_RUNS  4
#define TIMED_ROUNDS 24
#define N_ELEMS      131072u
#define NUM_REGIMES  3

typedef size_t (*fn_abl_t)(const uint32_t *, size_t, const uint32_t *, size_t, uint32_t *);

typedef struct {
    const char *name;
    pb_lib_t lib;
    fn_abl_t fn;
} variant_t;

typedef struct {
    const char *name;
    uint32_t max_step;
    size_t n;
    size_t m;
    uint32_t *a;
    uint32_t *b;
    uint32_t *ref;
    size_t ref_k;
} regime_t;

static void gen_sorted_step(pb_rng_t *rng, uint32_t *arr, size_t n, uint32_t max_step) {
    uint32_t cur = 1u + (pb_rng_u32(rng) % max_step);
    for (size_t i = 0; i < n; i++) {
        arr[i] = cur;
        cur += 1u + (pb_rng_u32(rng) % max_step);
    }
}

static int verify_case_guarded(
    const variant_t *v, const char *label,
    const uint32_t *a, size_t n,
    const uint32_t *b, size_t m,
    uint32_t *ref
) {
    size_t cap = (n < m) ? n : m;
    size_t rk = pb_u32_intersect_ref(a, n, b, m, ref);
    for (int gf = 0; gf <= 1; gf++) {
        pb_guarded_buf_t ga   = pb_alloc_guarded_ex(n * sizeof(uint32_t), 4, gf);
        pb_guarded_buf_t gb   = pb_alloc_guarded_ex(m * sizeof(uint32_t), 4, gf);
        pb_guarded_buf_t gout = pb_alloc_guarded_ex(cap * sizeof(uint32_t), 4, gf);
        if (n > 0)   memcpy(ga.ptr, a, n * sizeof(uint32_t));
        if (m > 0)   memcpy(gb.ptr, b, m * sizeof(uint32_t));
        if (cap > 0) memset(gout.ptr, 0x5A, cap * sizeof(uint32_t));

        size_t gk = v->fn((const uint32_t *)ga.ptr, n, (const uint32_t *)gb.ptr, m, (uint32_t *)gout.ptr);
        int ok = (gk == rk) && (rk == 0 || memcmp(gout.ptr, ref, rk * sizeof(uint32_t)) == 0);

        pb_free_guarded(&gout);
        pb_free_guarded(&gb);
        pb_free_guarded(&ga);

        if (!ok) {
            fprintf(stderr, "VERIFY FAIL [%s] on [%s] (guard_front=%d): got_k=%zu ref_k=%zu (n=%zu, m=%zu)\n",
                    v->name, label, gf, gk, rk, n, m);
            return 0;
        }
    }
    return 1;
}

static int verify_corners(const variant_t *v) {
    uint32_t dummy[1] = {7u};
    uint32_t ca[] = {0u, 1u, 255u, 256u, 65535u, 65536u, 0x7FFFFFFFu, 0x80000000u, UINT32_MAX - 1u, UINT32_MAX};
    uint32_t cb[] = {0u, 255u, 256u, 65536u, 0x80000000u, UINT32_MAX};
    uint32_t ref[4096];

    if (!verify_case_guarded(v, "empty_both", dummy, 0, dummy, 0, ref)) return 0;
    if (!verify_case_guarded(v, "empty_a", dummy, 0, cb, 6, ref)) return 0;
    if (!verify_case_guarded(v, "empty_b", ca, 10, dummy, 0, ref)) return 0;
    if (!verify_case_guarded(v, "single_match", dummy, 1, dummy, 1, ref)) return 0;
    if (!verify_case_guarded(v, "corners_u32max", ca, 10, cb, 6, ref)) return 0;
    if (!verify_case_guarded(v, "corners_identical", ca, 10, ca, 10, ref)) return 0;
    if (!verify_case_guarded(v, "odd_tail_3x5", ca, 3, cb, 5, ref)) return 0;
    if (!verify_case_guarded(v, "odd_tail_7x3", ca, 7, cb, 3, ref)) return 0;

    /* Non-SIMD-multiple lengths + 4096-elem straddle across 256, 65536, and 0x80000000 */
    uint32_t a[4096], b[4096];
    for (size_t i = 0; i < 4096; i++) {
        a[i] = 63000u + (uint32_t)(i * 2u);
        b[i] = 63000u + (uint32_t)(i * 2u);
    }
    if (!verify_case_guarded(v, "odd_tail_17x13", a, 17, b, 13, ref)) return 0;
    if (!verify_case_guarded(v, "odd_tail_63x65", a, 63, b, 65, ref)) return 0;
    if (!verify_case_guarded(v, "identical_4096_64k_straddle", a, 4096, b, 4096, ref)) return 0;
    for (size_t i = 0; i < 4096; i++) b[i] = a[i] + 1u;
    if (!verify_case_guarded(v, "disjoint_4096", a, 4096, b, 4096, ref)) return 0;

    for (size_t i = 0; i < 2048; i++) {
        a[i] = UINT32_MAX - 8192u + (uint32_t)(i * 4u);
        b[i] = UINT32_MAX - 8192u + (uint32_t)(i * 4u);
    }
    a[2047] = UINT32_MAX;
    b[2047] = UINT32_MAX;
    if (!verify_case_guarded(v, "u32max_2048", a, 2048, b, 2048, ref)) return 0;
    return 1;
}

static double median_ns(const uint64_t *vals, int n) {
    uint64_t tmp[TIMED_ROUNDS];
    memcpy(tmp, vals, (size_t)n * sizeof(uint64_t));
    qsort(tmp, (size_t)n, sizeof(uint64_t), pb_cmp_u64);
    return (double)tmp[n / 2];
}

static double min_ns(const uint64_t *vals, int n) {
    uint64_t m = UINT64_MAX;
    for (int i = 0; i < n; i++) if (vals[i] < m) m = vals[i];
    return (double)m;
}

int main(int argc, char **argv) {
    int verify_only = 0;
    int arg_start = 1;
    if (argc >= 2 && strcmp(argv[1], "--verify-only") == 0) {
        verify_only = 1;
        arg_start = 2;
    }
    if (argc <= arg_start) {
        fprintf(stderr, "Usage: harness [--verify-only] name1=lib1.dylib [name2=lib2.dylib ...]\n");
        return 2;
    }
    pb_pin_pcore();

    int nvar = 0;
    variant_t vars[MAX_VARIANTS];
    for (int i = arg_start; i < argc && nvar < MAX_VARIANTS; i++) {
        char *eq = strchr(argv[i], '=');
        if (!eq) {
            fprintf(stderr, "FATAL: argument `%s` must be `name=path`\n", argv[i]);
            return 2;
        }
        *eq = '\0';
        const char *name = argv[i];
        const char *path = eq + 1;
        pb_lib_t lib = pb_dlopen(path);
        if (!lib) {
            fprintf(stderr, "FATAL: dlopen `%s` failed: %s\n", path, pb_dlerror());
            return 2;
        }
        fn_abl_t fn = (fn_abl_t)pb_dlsym(lib, "pb_u32_ablation");
        if (!fn) {
            fprintf(stderr, "FATAL: symbol `pb_u32_ablation` not found in `%s`: %s\n", path, pb_dlerror());
            return 2;
        }
        vars[nvar].name = name;
        vars[nvar].lib = lib;
        vars[nvar].fn = fn;
        nvar++;
    }

    pb_rng_t rng;
    pb_rng_init(&rng, 0x50425F5533323031ULL);

    regime_t regs[NUM_REGIMES] = {
        { "dense",     7u,     N_ELEMS, N_ELEMS, NULL, NULL, NULL, 0 },
        { "sparse",    180u,   N_ELEMS, N_ELEMS, NULL, NULL, NULL, 0 },
        { "wide_step", 40000u, N_ELEMS, N_ELEMS, NULL, NULL, NULL, 0 },
    };

    uint32_t *out = (uint32_t *)malloc((size_t)N_ELEMS * sizeof(uint32_t));
    for (int r = 0; r < NUM_REGIMES; r++) {
        regs[r].a   = (uint32_t *)malloc(regs[r].n * sizeof(uint32_t));
        regs[r].b   = (uint32_t *)malloc(regs[r].m * sizeof(uint32_t));
        regs[r].ref = (uint32_t *)malloc(regs[r].n * sizeof(uint32_t));
        gen_sorted_step(&rng, regs[r].a, regs[r].n, regs[r].max_step);
        gen_sorted_step(&rng, regs[r].b, regs[r].m, regs[r].max_step);
        regs[r].ref_k = pb_u32_intersect_ref(regs[r].a, regs[r].n, regs[r].b, regs[r].m, regs[r].ref);
    }

    /* 1. Strict bidirectional guard-page bit-exact verification across corners + all regimes */
    for (int v = 0; v < nvar; v++) {
        if (!verify_corners(&vars[v])) return 1;
        for (int r = 0; r < NUM_REGIMES; r++) {
            if (!verify_case_guarded(&vars[v], regs[r].name, regs[r].a, regs[r].n, regs[r].b, regs[r].m, regs[r].ref)) {
                return 1;
            }
        }
    }

    if (verify_only) {
        printf("{\"verified\": true, \"ablation\": \"balanced_simd\", \"variants\": %d}\n", nvar);
        free(out);
        for (int r = 0; r < NUM_REGIMES; r++) { free(regs[r].a); free(regs[r].b); free(regs[r].ref); }
        for (int v = 0; v < nvar; v++) pb_dlclose(vars[v].lib);
        return 0;
    }

    /* 2. Interleaved forward/reverse round-robin timing per regime */
    uint64_t samples[NUM_REGIMES][MAX_VARIANTS][TIMED_ROUNDS];
    for (int r = 0; r < NUM_REGIMES; r++) {
        for (int w = 0; w < WARMUP_RUNS; w++) {
            for (int v = 0; v < nvar; v++) {
                size_t k = vars[v].fn(regs[r].a, regs[r].n, regs[r].b, regs[r].m, out);
                pb_escape(k ^ (k ? out[k - 1] : 0));
            }
        }
        for (int rd = 0; rd < TIMED_ROUNDS; rd++) {
            for (int idx = 0; idx < nvar; idx++) {
                int v = (rd & 1) ? (nvar - 1 - idx) : idx;
                uint64_t t0 = pb_now_ns();
                size_t k = vars[v].fn(regs[r].a, regs[r].n, regs[r].b, regs[r].m, out);
                uint64_t t1 = pb_now_ns();
                if (k != regs[r].ref_k) {
                    fprintf(stderr, "TIMED FAIL [%s] regime=%s round=%d\n", vars[v].name, regs[r].name, rd);
                    return 1;
                }
                samples[r][v][rd] = t1 - t0;
                pb_escape(k ^ (k ? out[rd % k] : 0));
            }
        }
    }

    /* 3. Human summary table on stderr */
    fprintf(stderr, "\n=== u32_intersect / balanced_simd ablation (N=%u, %d interleaved rounds) ===\n",
            N_ELEMS, TIMED_ROUNDS);
    for (int r = 0; r < NUM_REGIMES; r++) {
        double ref_p50 = median_ns(samples[r][0], TIMED_ROUNDS);
        fprintf(stderr, "\n[%s] max_step=%u, matches=%zu\n", regs[r].name, regs[r].max_step, regs[r].ref_k);
        fprintf(stderr, "  %-24s %9s %9s %10s %9s %8s\n",
                "variant", "p50_us", "peak_us", "Melems/s", "eff_GB/s", "vs_first");
        double total_elems = (double)(regs[r].n + regs[r].m);
        double total_bytes = (double)(regs[r].n + regs[r].m + regs[r].ref_k) * 4.0;
        for (int v = 0; v < nvar; v++) {
            double p50 = median_ns(samples[r][v], TIMED_ROUNDS);
            double pk  = min_ns(samples[r][v], TIMED_ROUNDS);
            double melems = (total_elems / (p50 * 1e-9)) / 1e6;
            double gbs = (total_bytes / (p50 * 1e-9)) / 1e9;
            double ratio = (p50 > 0.0) ? (ref_p50 / p50) : 1.0;
            fprintf(stderr, "  %-24s %9.1f %9.1f %10.1f %9.2f %7.2fx\n",
                    vars[v].name, p50 / 1e3, pk / 1e3, melems, gbs, ratio);
        }
    }

    /* 4. Machine-readable JSON on stdout */
    printf("{\n");
    printf("  \"ablation\": \"balanced_simd\",\n");
    printf("  \"problem\": \"u32_intersect\",\n");
    printf("  \"n_elems\": %u,\n", N_ELEMS);
    printf("  \"rounds\": %d,\n", TIMED_ROUNDS);
    printf("  \"regimes\": [\n");
    for (int r = 0; r < NUM_REGIMES; r++) {
        double ref_p50 = median_ns(samples[r][0], TIMED_ROUNDS);
        double total_elems = (double)(regs[r].n + regs[r].m);
        double total_bytes = (double)(regs[r].n + regs[r].m + regs[r].ref_k) * 4.0;
        printf("    {\n");
        printf("      \"name\": \"%s\",\n", regs[r].name);
        printf("      \"max_step\": %u,\n", regs[r].max_step);
        printf("      \"matches\": %zu,\n", regs[r].ref_k);
        printf("      \"results\": [\n");
        for (int v = 0; v < nvar; v++) {
            double p50 = median_ns(samples[r][v], TIMED_ROUNDS);
            double pk  = min_ns(samples[r][v], TIMED_ROUNDS);
            double melems = (total_elems / (p50 * 1e-9)) / 1e6;
            double gbs = (total_bytes / (p50 * 1e-9)) / 1e9;
            double ratio = (p50 > 0.0) ? (ref_p50 / p50) : 1.0;
            printf("        {\"variant\": \"%s\", \"p50_us\": %.2f, \"peak_us\": %.2f, \"melems_s\": %.2f, \"eff_gb_s\": %.3f, \"ratio_vs_first\": %.3f}%s\n",
                   vars[v].name, p50 / 1e3, pk / 1e3, melems, gbs, ratio,
                   (v + 1 < nvar) ? "," : "");
        }
        printf("      ]\n");
        printf("    }%s\n", (r + 1 < NUM_REGIMES) ? "," : "");
    }
    printf("  ]\n");
    printf("}\n");

    free(out);
    for (int r = 0; r < NUM_REGIMES; r++) { free(regs[r].a); free(regs[r].b); free(regs[r].ref); }
    for (int v = 0; v < nvar; v++) pb_dlclose(vars[v].lib);
    return 0;
}
