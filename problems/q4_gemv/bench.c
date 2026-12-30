#include "peakbench_abi.h"
#include "burst_harness.h"
#include "verifier_common.h"
#include "reference.h"

#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>

#if defined(__APPLE__)
#include <sys/sysctl.h>
#endif

#define GEMV_ROWS  4096u
#define GEMV_COLS  4096u
#define WARMUP_RUNS 4
#define BENCH_RUNS  25
#define MT_RUNS     25
#define MAX_THREADS 32

/* Minimal low-latency spin-barrier worker pool for clean Core-Count Boost Curve */
typedef struct {
    const pb_q4_0_block_t *weights;
    const pb_q8_0_block_t *x;
    float *y;
    size_t rows;
    size_t cols;
    int active_threads;
    atomic_int gen;
    atomic_int done;
    atomic_int stop;
} pb_pool_t;

typedef struct {
    pb_pool_t *pool;
    int tid;
} pb_worker_arg_t;

static void *pb_worker_fn(void *arg) {
    pb_pin_pcore();
    pb_worker_arg_t *wa = (pb_worker_arg_t *)arg;
    pb_pool_t *p = wa->pool;
    int tid = wa->tid;
    int last_gen = 0;

    while (1) {
        int g = atomic_load_explicit(&p->gen, memory_order_acquire);
        while (g == last_gen) {
            if (atomic_load_explicit(&p->stop, memory_order_relaxed)) return NULL;
            g = atomic_load_explicit(&p->gen, memory_order_acquire);
        }
        last_gen = g;
        int nt = p->active_threads;
        if (tid < nt) {
            size_t r0 = (p->rows * (size_t)tid) / (size_t)nt;
            size_t r1 = (p->rows * (size_t)(tid + 1)) / (size_t)nt;
            size_t nb = p->cols / PB_Q4_BLOCK_SIZE;
            pb_q4_gemv(p->weights + r0 * nb, p->x, p->y + r0, r1 - r0, p->cols);
            atomic_fetch_add_explicit(&p->done, 1, memory_order_release);
        }
    }
}

static void pb_pool_run(pb_pool_t *p, int nt) {
    if (nt <= 1) {
        pb_q4_gemv(p->weights, p->x, p->y, p->rows, p->cols);
        return;
    }
    p->active_threads = nt;
    atomic_store_explicit(&p->done, 0, memory_order_relaxed);
    atomic_fetch_add_explicit(&p->gen, 1, memory_order_release);
    /* Main thread takes shard 0 */
    size_t r0 = 0;
    size_t r1 = p->rows / (size_t)nt;
    pb_q4_gemv(p->weights + r0, p->x, p->y + r0, r1 - r0, p->cols);
    while (atomic_load_explicit(&p->done, memory_order_acquire) < nt - 1) {
        /* spin for sub-microsecond burst sync */
    }
}

static int get_hw_cores(int *out_pcores, int *out_allcores) {
    int total = 4, pcores = 4;
#if defined(__APPLE__)
    size_t sz = sizeof(int);
    if (sysctlbyname("hw.ncpu", &total, &sz, NULL, 0) != 0) total = 4;
    sz = sizeof(int);
    if (sysctlbyname("hw.perflevel0.physicalcpu", &pcores, &sz, NULL, 0) != 0) pcores = total;
#else
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    total = (n > 0) ? (int)n : 4;
    pcores = total;
#endif
    if (total > MAX_THREADS) total = MAX_THREADS;
    if (pcores > total) pcores = total;
    *out_pcores = pcores;
    *out_allcores = total;
    return total;
}

int main(void) {
    pb_pin_pcore();

    const size_t rows = GEMV_ROWS;
    const size_t cols = GEMV_COLS;
    const size_t nb = cols / PB_Q4_BLOCK_SIZE;

    pb_q4_0_block_t *weights = NULL;
    pb_q8_0_block_t *x = NULL;
    float *y = NULL;
    float *ref = NULL;
    posix_memalign((void **)&weights, 64, rows * nb * sizeof(pb_q4_0_block_t));
    posix_memalign((void **)&x, 64, nb * sizeof(pb_q8_0_block_t));
    posix_memalign((void **)&y, 64, rows * sizeof(float));
    ref = (float *)malloc(rows * sizeof(float));

    pb_rng_t rng;
    pb_rng_init(&rng, 0x50425F5134473031ULL);
    for (size_t b = 0; b < rows * nb; b++) {
        float sc = (float)((pb_rng_f64(&rng) * 2.0 - 1.0) * 0.12);
        weights[b].d_f16 = pb_fp32_to_fp16(sc);
        for (int j = 0; j < 16; j++) weights[b].qs[j] = (uint8_t)(pb_rng_u32(&rng) & 0xFFu);
    }
    for (size_t b = 0; b < nb; b++) {
        x[b].d = (float)((pb_rng_f64(&rng) * 2.0 - 1.0) * 0.2);
        for (int j = 0; j < 32; j++) x[b].qs[j] = (int8_t)((int32_t)(pb_rng_u32(&rng) % 255u) - 127);
    }

    /* Pre-flight correctness check against frozen FP64 reference */
    pb_q4_gemv_ref(weights, x, ref, rows, cols);
    pb_q4_gemv(weights, x, y, rows, cols);
    for (size_t r = 0; r < rows; r++) {
        double diff = fabs((double)y[r] - (double)ref[r]);
        double denom = fmax(fabs((double)ref[r]), 1.0);
        if (!isfinite(y[r]) || (diff / denom > 1e-4 && diff > 5e-4)) {
            fprintf(stderr, "BENCH ABORT: q4_gemv mismatch at row %zu got=%.5f ref=%.5f\n", r, y[r], ref[r]);
            return 1;
        }
    }

    const double total_bytes = (double)(rows * nb * sizeof(pb_q4_0_block_t) +
                                        nb * sizeof(pb_q8_0_block_t) +
                                        rows * sizeof(float));
    const double total_flops = 2.0 * (double)rows * (double)cols;

    /* 1. Cold 1T Burst (Idle -> Immediate Burst Ramp-up) */
    pb_sleep_ms(120);
    uint64_t t0 = pb_now_ns();
    pb_q4_gemv(weights, x, y, rows, cols);
    uint64_t cold_ns = pb_now_ns() - t0;
    pb_escape((uint64_t)(y[0] * 1000.0f) ^ (uint64_t)(y[rows - 1] * 1000.0f));

    /* 2. Warmup 1T */
    for (int i = 0; i < WARMUP_RUNS; i++) {
        pb_q4_gemv(weights, x, y, rows, cols);
        pb_escape((uint64_t)y[i]);
    }

    /* 3. Timed 1T Peak Burst */
    uint64_t samples[BENCH_RUNS];
    for (int i = 0; i < BENCH_RUNS; i++) {
        uint64_t s0 = pb_now_ns();
        pb_q4_gemv(weights, x, y, rows, cols);
        uint64_t s1 = pb_now_ns();
        samples[i] = s1 - s0;
        pb_escape((uint64_t)(y[(size_t)i * 131u % rows] * 1024.0f));
    }
    pb_burst_stats_t st = pb_compute_stats(cold_ns, samples, BENCH_RUNS);
    double peak_s = st.peak_ns * 1e-9;
    double peak_gb_s_1t = (total_bytes / peak_s) / 1e9;
    double peak_gflops_1t = (total_flops / peak_s) / 1e9;

    /* 4. Core-Count Boost Curve (1T -> 2T -> 4T -> P-Cores -> All-Cores) */
    int pcores = 1, allcores = 1;
    get_hw_cores(&pcores, &allcores);
    int curve_ts[8];
    int n_curve = 0;
    int candidates[] = {1, 2, 4, pcores, allcores};
    for (int c = 0; c < 5; c++) {
        int t = candidates[c];
        if (t < 1 || t > allcores) continue;
        int dup = 0;
        for (int j = 0; j < n_curve; j++) if (curve_ts[j] == t) dup = 1;
        if (!dup) curve_ts[n_curve++] = t;
    }

    pb_pool_t pool;
    pool.weights = weights;
    pool.x = x;
    pool.y = y;
    pool.rows = rows;
    pool.cols = cols;
    pool.active_threads = 1;
    atomic_init(&pool.gen, 0);
    atomic_init(&pool.done, 0);
    atomic_init(&pool.stop, 0);

    pthread_t threads[MAX_THREADS];
    pb_worker_arg_t wargs[MAX_THREADS];
    for (int t = 1; t < allcores; t++) {
        wargs[t].pool = &pool;
        wargs[t].tid = t;
        pthread_create(&threads[t], NULL, pb_worker_fn, &wargs[t]);
    }

    double curve_gb_s[8];
    double curve_gflops[8];
    double peak_gb_s_mt = peak_gb_s_1t;
    int best_mt_threads = 1;

    for (int ci = 0; ci < n_curve; ci++) {
        int nt = curve_ts[ci];
        if (nt == 1) {
            curve_gb_s[ci] = peak_gb_s_1t;
            curve_gflops[ci] = peak_gflops_1t;
            continue;
        }
        /* Warmup */
        for (int w = 0; w < 3; w++) pb_pool_run(&pool, nt);
        uint64_t best_ns = UINT64_MAX;
        for (int i = 0; i < MT_RUNS; i++) {
            uint64_t s0 = pb_now_ns();
            pb_pool_run(&pool, nt);
            uint64_t s1 = pb_now_ns();
            if (s1 - s0 < best_ns) best_ns = s1 - s0;
            pb_escape((uint64_t)(y[i % rows] * 1024.0f));
        }
        double s = (double)best_ns * 1e-9;
        curve_gb_s[ci] = (total_bytes / s) / 1e9;
        curve_gflops[ci] = (total_flops / s) / 1e9;
        if (curve_gb_s[ci] > peak_gb_s_mt) {
            peak_gb_s_mt = curve_gb_s[ci];
            best_mt_threads = nt;
        }
    }

    atomic_store_explicit(&pool.stop, 1, memory_order_release);
    for (int t = 1; t < allcores; t++) pthread_join(threads[t], NULL);

    printf("{\n"
           "  \"problem\": \"q4_gemv\",\n"
           "  \"rows\": %zu,\n"
           "  \"cols\": %zu,\n"
           "  \"weight_bytes\": %.0f,\n"
           "  \"cold_ns\": %.1f,\n"
           "  \"peak_ns\": %.1f,\n"
           "  \"p50_ns\": %.1f,\n"
           "  \"p95_ns\": %.1f,\n"
           "  \"cv_pct\": %.3f,\n"
           "  \"ramp_ratio\": %.3f,\n"
           "  \"peak_gb_s_1t\": %.3f,\n"
           "  \"peak_gflops_1t\": %.3f,\n"
           "  \"peak_gb_s_mt\": %.3f,\n"
           "  \"best_mt_threads\": %d,\n"
           "  \"core_scaling\": [",
           rows, cols, total_bytes,
           st.cold_ns, st.peak_ns, st.p50_ns, st.p95_ns,
           st.cv_pct, st.ramp_ratio,
           peak_gb_s_1t, peak_gflops_1t, peak_gb_s_mt, best_mt_threads);
    for (int ci = 0; ci < n_curve; ci++) {
        printf("%s{\"threads\": %d, \"gb_s\": %.3f, \"gflops\": %.3f}",
               ci ? ", " : "", curve_ts[ci], curve_gb_s[ci], curve_gflops[ci]);
    }
    printf("]\n}\n");

    free(weights);
    free(x);
    free(y);
    free(ref);
    return 0;
}
