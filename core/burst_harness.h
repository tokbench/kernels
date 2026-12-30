#ifndef TOKBENCH_BURST_HARNESS_H
#define TOKBENCH_BURST_HARNESS_H

#if !defined(_WIN32) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#elif defined(__APPLE__)
#include <pthread/qos.h>
#include <unistd.h>
#else
#include <unistd.h>
#endif

static inline void pb_pin_pcore(void) {
#if defined(__APPLE__)
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif
}

static inline uint64_t pb_now_ns(void) {
#if defined(_WIN32)
    LARGE_INTEGER freq, ctr;
    QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&ctr);
    uint64_t f = (uint64_t)freq.QuadPart;
    uint64_t c = (uint64_t)ctr.QuadPart;
    if (f == 0) return 0;
    return (c / f) * 1000000000ULL + ((c % f) * 1000000000ULL) / f;
#elif defined(__APPLE__)
    return clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC_RAW, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
#endif
}

static inline void pb_sleep_ms(uint32_t ms) {
#if defined(_WIN32)
    Sleep((DWORD)ms);
#else
    struct timespec req;
    req.tv_sec = ms / 1000;
    req.tv_nsec = (long)(ms % 1000) * 1000000L;
    nanosleep(&req, NULL);
#endif
}

static inline int pb_cmp_u64(const void *a, const void *b) {
    uint64_t ua = *(const uint64_t *)a;
    uint64_t ub = *(const uint64_t *)b;
    return (ua > ub) - (ua < ub);
}

static inline int pb_cmp_f64(const void *a, const void *b) {
    double da = *(const double *)a;
    double db = *(const double *)b;
    return (da > db) - (da < db);
}

typedef struct {
    double cold_ns;
    double peak_ns;
    double p50_ns;
    double p95_ns;
    double mean_ns;
    double cv_pct;
    double ramp_ratio;
    int    samples;
} pb_burst_stats_t;

static inline pb_burst_stats_t pb_compute_stats(
    uint64_t cold_ns,
    const uint64_t *samples_ns,
    int n
) {
    pb_burst_stats_t st;
    memset(&st, 0, sizeof(st));
    st.cold_ns = (double)cold_ns;
    st.samples = n;
    if (n <= 0) return st;

    uint64_t *sorted = (uint64_t *)malloc((size_t)n * sizeof(uint64_t));
    memcpy(sorted, samples_ns, (size_t)n * sizeof(uint64_t));
    qsort(sorted, (size_t)n, sizeof(uint64_t), pb_cmp_u64);

    st.peak_ns = (double)sorted[0];
    st.p50_ns  = (double)sorted[n / 2];
    st.p95_ns  = (double)sorted[(int)((double)(n - 1) * 0.95)];

    double sum = 0.0;
    for (int i = 0; i < n; i++) sum += (double)sorted[i];
    st.mean_ns = sum / (double)n;

    double var = 0.0;
    for (int i = 0; i < n; i++) {
        double d = (double)sorted[i] - st.mean_ns;
        var += d * d;
    }
    double sd = sqrt(var / (double)n);
    st.cv_pct = (st.mean_ns > 0.0) ? (sd / st.mean_ns) * 100.0 : 0.0;
    st.ramp_ratio = (st.peak_ns > 0.0) ? (st.cold_ns / st.peak_ns) : 1.0;

    free(sorted);
    return st;
}

typedef struct {
    double median_ratio;  /* median(t_A / t_B): >1.0 means Challenger B is faster than Champion A */
    double ci95_low;      /* 95% percentile bootstrap lower bound */
    double ci95_high;     /* 95% percentile bootstrap upper bound */
    double peak_a_ns;
    double peak_b_ns;
    double p50_a_ns;
    double p50_b_ns;
    int    wins_b;        /* pairs where t_B < t_A */
    int    pairs;
} pb_race_stats_t;

static inline pb_race_stats_t pb_compute_race_stats(
    const uint64_t *a_ns,
    const uint64_t *b_ns,
    int n
) {
    pb_race_stats_t rs;
    memset(&rs, 0, sizeof(rs));
    rs.pairs = n;
    if (n <= 0) return rs;

    uint64_t *sa = (uint64_t *)malloc((size_t)n * sizeof(uint64_t));
    uint64_t *sb = (uint64_t *)malloc((size_t)n * sizeof(uint64_t));
    double *ratios = (double *)malloc((size_t)n * sizeof(double));
    for (int i = 0; i < n; i++) {
        sa[i] = a_ns[i];
        sb[i] = b_ns[i];
        ratios[i] = (b_ns[i] > 0) ? ((double)a_ns[i] / (double)b_ns[i]) : 1.0;
        if (b_ns[i] < a_ns[i]) rs.wins_b++;
    }
    qsort(sa, (size_t)n, sizeof(uint64_t), pb_cmp_u64);
    qsort(sb, (size_t)n, sizeof(uint64_t), pb_cmp_u64);
    qsort(ratios, (size_t)n, sizeof(double), pb_cmp_f64);

    rs.peak_a_ns = (double)sa[0];
    rs.peak_b_ns = (double)sb[0];
    rs.p50_a_ns  = (double)sa[n / 2];
    rs.p50_b_ns  = (double)sb[n / 2];
    rs.median_ratio = ratios[n / 2];

    /* Deterministic 500-resample bootstrap 95% CI on median ratio */
    const int B = 500;
    double *boot = (double *)malloc((size_t)B * sizeof(double));
    double *draw = (double *)malloc((size_t)n * sizeof(double));
    uint64_t state = 0x50425F5241434531ULL;
    for (int b = 0; b < B; b++) {
        for (int i = 0; i < n; i++) {
            state = state * 6364136223846793005ULL + 1442695040888963407ULL;
            int idx = (int)((state >> 33) % (uint64_t)n);
            draw[i] = ratios[idx];
        }
        qsort(draw, (size_t)n, sizeof(double), pb_cmp_f64);
        boot[b] = draw[n / 2];
    }
    qsort(boot, (size_t)B, sizeof(double), pb_cmp_f64);
    rs.ci95_low  = boot[(int)(B * 0.025)];
    rs.ci95_high = boot[(int)(B * 0.975)];

    free(sa); free(sb); free(ratios); free(boot); free(draw);
    return rs;
}

static volatile uint64_t pb_sink_u64 = 0;
static inline void pb_escape(uint64_t val) { pb_sink_u64 ^= val; }

#endif /* TOKBENCH_BURST_HARNESS_H */
