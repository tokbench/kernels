#include "tokbench_abi.h"
#include "burst_harness.h"
#include "verifier_common.h"
#include "reference.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define RAW_BYTES   (2u * 1024u * 1024u)
#define WARMUP_RUNS 5
#define BENCH_RUNS  40

static void build_bench_corpus(uint8_t *buf, size_t len) {
    uint64_t st = 0x50425F4C5A343031ULL;
    pb_lz4_build_corpus(&st, buf, len);
}

int main(void) {
    pb_pin_pcore();

    uint8_t *raw  = (uint8_t *)malloc(RAW_BYTES);
    size_t comp_cap = RAW_BYTES + (RAW_BYTES / 16) + 1024;
    uint8_t *comp = (uint8_t *)malloc(comp_cap);
    uint8_t *dst  = (uint8_t *)malloc(RAW_BYTES);

    build_bench_corpus(raw, RAW_BYTES);
    size_t comp_len = pb_lz4_block_encode_ref(raw, RAW_BYTES, comp, comp_cap);
    if (comp_len == 0) {
        fprintf(stderr, "BENCH ABORT: lz4 reference compression failed\n");
        return 1;
    }

    size_t got = pb_lz4_block_decode(comp, comp_len, dst, RAW_BYTES);
    if (got != RAW_BYTES || memcmp(dst, raw, RAW_BYTES) != 0) {
        fprintf(stderr, "BENCH ABORT: lz4_block_decode output mismatch (got=%zu expected=%u)\n", got, RAW_BYTES);
        return 1;
    }

    /* 1. Cold Burst */
    pb_sleep_ms(120);
    uint64_t t0 = pb_now_ns();
    size_t c_ret = pb_lz4_block_decode(comp, comp_len, dst, RAW_BYTES);
    uint64_t cold_ns = pb_now_ns() - t0;
    pb_escape(c_ret ^ dst[RAW_BYTES - 1]);

    /* 2. Warmup */
    for (int i = 0; i < WARMUP_RUNS; i++) {
        size_t r = pb_lz4_block_decode(comp, comp_len, dst, RAW_BYTES);
        pb_escape(r ^ dst[i]);
    }

    /* 3. Timed Peak Bursts */
    uint64_t samples[BENCH_RUNS];
    for (int i = 0; i < BENCH_RUNS; i++) {
        uint64_t s0 = pb_now_ns();
        size_t r = pb_lz4_block_decode(comp, comp_len, dst, RAW_BYTES);
        uint64_t s1 = pb_now_ns();
        samples[i] = s1 - s0;
        pb_escape(r ^ dst[(size_t)i * 4093u % RAW_BYTES]);
    }

    pb_burst_stats_t st = pb_compute_stats(cold_ns, samples, BENCH_RUNS);
    double peak_gb_s = ((double)RAW_BYTES / (st.peak_ns * 1e-9)) / 1e9;
    double cold_gb_s = ((double)RAW_BYTES / (st.cold_ns * 1e-9)) / 1e9;
    double ratio = (double)RAW_BYTES / (double)comp_len;

    printf("{\n"
           "  \"problem\": \"lz4_block_decode\",\n"
           "  \"raw_bytes\": %u,\n"
           "  \"compressed_bytes\": %zu,\n"
           "  \"compression_ratio\": %.3f,\n"
           "  \"cold_ns\": %.1f,\n"
           "  \"peak_ns\": %.1f,\n"
           "  \"p50_ns\": %.1f,\n"
           "  \"p95_ns\": %.1f,\n"
           "  \"cv_pct\": %.3f,\n"
           "  \"ramp_ratio\": %.3f,\n"
           "  \"peak_gb_s\": %.3f,\n"
           "  \"cold_gb_s\": %.3f\n"
           "}\n",
           RAW_BYTES, comp_len, ratio,
           st.cold_ns, st.peak_ns, st.p50_ns, st.p95_ns,
           st.cv_pct, st.ramp_ratio, peak_gb_s, cold_gb_s);

    free(raw);
    free(comp);
    free(dst);
    return 0;
}
