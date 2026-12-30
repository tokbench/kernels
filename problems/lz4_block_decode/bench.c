#include "peakbench_abi.h"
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
    pb_rng_t rng;
    pb_rng_init(&rng, 0x50425F4C5A343031ULL);
    const char *templates[] = {
        "{\"event\":\"burst_sample\",\"sku\":\"apple_m3_pro_arm64\",\"problem\":\"q4_gemv\",\"tier\":\"systems\",\"peak_ns\":",
        "\"cold_ns\":1750834,\"cv_pct\":4.21,\"isa\":[\"AdvSIMD\",\"FEAT_DotProd\",\"FEAT_FP16\"],\"verified\":\"V4\"}\n",
        "{\"event\":\"ab_vote\",\"ratio\":1.142,\"pairs\":20,\"ci95\":[1.12,1.16],\"node\":\"ap-northeast-2\",\"ok\":true}\n",
        "2026-12-30T14:00:00Z INFO peakbench::race champion=apple_m3_pro_neon_sdot8 challenger=rev3 status=promoted\n",
        "{\"payload\":\"0000000000000000\",\"hash\":\"e3b0c44298fc1c149afbf4c8996fb924\",\"seq\":",
    };
    size_t pos = 0;
    uint32_t seq = 1000;
    while (pos < len) {
        const char *t = templates[pb_rng_u32(&rng) % 5u];
        size_t tl = strlen(t);
        size_t take = (pos + tl <= len) ? tl : (len - pos);
        memcpy(buf + pos, t, take);
        pos += take;
        if (pos + 12 < len) {
            char num[16];
            int n = snprintf(num, sizeof(num), "%u,", seq + (pb_rng_u32(&rng) % 97u));
            seq += 3;
            memcpy(buf + pos, num, (size_t)n);
            pos += (size_t)n;
        }
    }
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
