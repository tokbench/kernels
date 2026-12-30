#include "tokbench_abi.h"
#include "burst_harness.h"
#include "verifier_common.h"
#include "reference.h"

#include <stdio.h>
#include <stdlib.h>

#define CORPUS_BYTES (2u * 1024u * 1024u)
#define WARMUP_RUNS  5
#define BENCH_RUNS   40

int main(void) {
    pb_pin_pcore();

    uint64_t seed = 0x50425F5554463831ULL;
    uint8_t *buf = (uint8_t *)malloc(CORPUS_BYTES + 16);
    /* Realistic chunked multilingual JSON/Web corpus (ASCII runs + 2B/3B/4B spans) */
    size_t len = pb_utf8_build_corpus(&seed, buf, CORPUS_BYTES);

    if (!pb_utf8_validate_ref(buf, len) || !pb_utf8_validate(buf, len)) {
        fprintf(stderr, "BENCH ABORT: utf8_validate failed on valid benchmark corpus\n");
        free(buf);
        return 1;
    }

    /* 1. Cold Burst */
    pb_sleep_ms(120);
    uint64_t t0 = pb_now_ns();
    int c_ok = pb_utf8_validate(buf, len);
    uint64_t cold_ns = pb_now_ns() - t0;
    pb_escape((uint64_t)c_ok);

    /* 2. Warmup */
    for (int i = 0; i < WARMUP_RUNS; i++) pb_escape((uint64_t)pb_utf8_validate(buf, len));

    /* 3. Timed Peak Bursts */
    uint64_t samples[BENCH_RUNS];
    for (int i = 0; i < BENCH_RUNS; i++) {
        uint64_t s0 = pb_now_ns();
        int r = pb_utf8_validate(buf, len);
        uint64_t s1 = pb_now_ns();
        samples[i] = s1 - s0;
        pb_escape((uint64_t)r);
    }

    pb_burst_stats_t st = pb_compute_stats(cold_ns, samples, BENCH_RUNS);
    double peak_gb_s = ((double)len / (st.peak_ns * 1e-9)) / 1e9;
    double cold_gb_s = ((double)len / (st.cold_ns * 1e-9)) / 1e9;

    printf("{\n"
           "  \"problem\": \"utf8_validate\",\n"
           "  \"bytes\": %zu,\n"
           "  \"cold_ns\": %.1f,\n"
           "  \"peak_ns\": %.1f,\n"
           "  \"p50_ns\": %.1f,\n"
           "  \"p95_ns\": %.1f,\n"
           "  \"cv_pct\": %.3f,\n"
           "  \"ramp_ratio\": %.3f,\n"
           "  \"peak_gb_s\": %.3f,\n"
           "  \"cold_gb_s\": %.3f\n"
           "}\n",
           len, st.cold_ns, st.peak_ns, st.p50_ns, st.p95_ns,
           st.cv_pct, st.ramp_ratio, peak_gb_s, cold_gb_s);

    free(buf);
    return 0;
}
