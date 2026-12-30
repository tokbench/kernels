#include "peakbench_abi.h"
#include "burst_harness.h"
#include "verifier_common.h"
#include "reference.h"

#include <stdio.h>
#include <stdlib.h>

#define CORPUS_BYTES (2u * 1024u * 1024u)
#define WARMUP_RUNS  5
#define BENCH_RUNS   40

static size_t encode_cp_b(uint32_t cp, uint8_t *out) {
    if (cp <= 0x7Fu) { out[0] = (uint8_t)cp; return 1; }
    if (cp <= 0x7FFu) {
        out[0] = (uint8_t)(0xC0u | (cp >> 6));
        out[1] = (uint8_t)(0x80u | (cp & 0x3Fu));
        return 2;
    }
    if (cp <= 0xFFFFu) {
        out[0] = (uint8_t)(0xE0u | (cp >> 12));
        out[1] = (uint8_t)(0x80u | ((cp >> 6) & 0x3Fu));
        out[2] = (uint8_t)(0x80u | (cp & 0x3Fu));
        return 3;
    }
    out[0] = (uint8_t)(0xF0u | (cp >> 18));
    out[1] = (uint8_t)(0x80u | ((cp >> 12) & 0x3Fu));
    out[2] = (uint8_t)(0x80u | ((cp >> 6) & 0x3Fu));
    out[3] = (uint8_t)(0x80u | (cp & 0x3Fu));
    return 4;
}

int main(void) {
    pb_pin_pcore();

    pb_rng_t rng;
    pb_rng_init(&rng, 0x50425F5554463831ULL);

    uint8_t *buf = (uint8_t *)malloc(CORPUS_BYTES + 16);
    size_t len = 0;
    /* Realistic multilingual JSON/Web corpus: 60% ASCII, 15% 2B, 20% Korean 3B, 5% Emoji 4B */
    while (len + 4 <= CORPUS_BYTES) {
        uint32_t p = pb_rng_u32(&rng) % 100u;
        uint32_t cp;
        if (p < 60u) {
            cp = 32u + (pb_rng_u32(&rng) % 95u);
        } else if (p < 75u) {
            cp = 0x00C0u + (pb_rng_u32(&rng) % 0x0400u);
        } else if (p < 95u) {
            cp = 0xAC00u + (pb_rng_u32(&rng) % (0xD7A3u - 0xAC00u));
        } else {
            cp = 0x1F300u + (pb_rng_u32(&rng) % 0x34Fu);
        }
        len += encode_cp_b(cp, buf + len);
    }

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
