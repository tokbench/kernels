#include "peakbench_abi.h"
#include "burst_harness.h"
#include "verifier_common.h"
#include "reference.h"

#include <stdio.h>
#include <stdlib.h>

#define BENCH_COUNT 500000u
#define WARMUP_RUNS 5
#define BENCH_RUNS  40

int main(void) {
    pb_pin_pcore();

    /* Deterministic canonical benchmark corpus (realistic Protobuf/WASM mix). */
    pb_rng_t rng;
    pb_rng_init(&rng, 0x50425F5641523031ULL);

    uint8_t *src = (uint8_t *)malloc((size_t)BENCH_COUNT * 10);
    uint64_t *dst = (uint64_t *)malloc((size_t)BENCH_COUNT * sizeof(uint64_t));
    uint64_t *ref = (uint64_t *)malloc((size_t)BENCH_COUNT * sizeof(uint64_t));

    size_t src_len = 0;
    for (size_t i = 0; i < BENCH_COUNT; i++) {
        uint32_t p = pb_rng_u32(&rng) % 100u;
        uint64_t v = pb_rng_next(&rng);
        uint64_t val;
        if (p < 55)      val = v & 0x7FULL;
        else if (p < 80) val = (v & 0x3FFFULL) | 0x80ULL;
        else if (p < 92) val = (v & 0x1FFFFFULL) | 0x4000ULL;
        else if (p < 97) val = (v & 0xFFFFFFFULL) | 0x200000ULL;
        else if (p < 99) val = (v & 0x7FFFFFFFFULL) | 0x10000000ULL;
        else             val = v;
        src_len += pb_varint_encode_one(val, src + src_len);
    }

    /* Pre-flight correctness check against frozen reference. */
    size_t ref_bytes = pb_varint_decode_ref(src, src_len, ref, BENCH_COUNT);
    size_t got_bytes = pb_varint_decode(src, src_len, dst, BENCH_COUNT);
    if (got_bytes != ref_bytes || memcmp(ref, dst, BENCH_COUNT * sizeof(uint64_t)) != 0) {
        fprintf(stderr, "BENCH ABORT: kernel output mismatch on benchmark corpus\n");
        return 1;
    }

    /* 1. Cold Burst (Idle -> Immediate Burst Ramp-up) */
    pb_sleep_ms(120);
    uint64_t t0 = pb_now_ns();
    size_t c_ret = pb_varint_decode(src, src_len, dst, BENCH_COUNT);
    uint64_t cold_ns = pb_now_ns() - t0;
    pb_escape(c_ret ^ dst[BENCH_COUNT - 1]);

    /* 2. Warmup */
    for (int i = 0; i < WARMUP_RUNS; i++) {
        size_t r = pb_varint_decode(src, src_len, dst, BENCH_COUNT);
        pb_escape(r ^ dst[i]);
    }

    /* 3. Timed Peak Burst trials */
    uint64_t samples[BENCH_RUNS];
    for (int i = 0; i < BENCH_RUNS; i++) {
        uint64_t s0 = pb_now_ns();
        size_t r = pb_varint_decode(src, src_len, dst, BENCH_COUNT);
        uint64_t s1 = pb_now_ns();
        samples[i] = s1 - s0;
        pb_escape(r ^ dst[(size_t)i * 997u % BENCH_COUNT]);
    }

    pb_burst_stats_t st = pb_compute_stats(cold_ns, samples, BENCH_RUNS);
    double peak_s = st.peak_ns * 1e-9;
    double cold_s = st.cold_ns * 1e-9;
    double peak_mvals_s = ((double)BENCH_COUNT / peak_s) / 1e6;
    double cold_mvals_s = ((double)BENCH_COUNT / cold_s) / 1e6;
    double peak_gb_s = ((double)(src_len + BENCH_COUNT * sizeof(uint64_t)) / peak_s) / 1e9;

    printf("{\n"
           "  \"problem\": \"varint_decode\",\n"
           "  \"count\": %u,\n"
           "  \"encoded_bytes\": %zu,\n"
           "  \"cold_ns\": %.1f,\n"
           "  \"peak_ns\": %.1f,\n"
           "  \"p50_ns\": %.1f,\n"
           "  \"p95_ns\": %.1f,\n"
           "  \"cv_pct\": %.3f,\n"
           "  \"ramp_ratio\": %.3f,\n"
           "  \"peak_mvals_s\": %.3f,\n"
           "  \"cold_mvals_s\": %.3f,\n"
           "  \"peak_gb_s\": %.3f\n"
           "}\n",
           BENCH_COUNT, src_len,
           st.cold_ns, st.peak_ns, st.p50_ns, st.p95_ns,
           st.cv_pct, st.ramp_ratio,
           peak_mvals_s, cold_mvals_s, peak_gb_s);

    free(src);
    free(dst);
    free(ref);
    return 0;
}
