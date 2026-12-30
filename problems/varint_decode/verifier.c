#include "peakbench_abi.h"
#include "verifier_common.h"
#include "reference.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint64_t gen_val_by_dist(pb_rng_t *rng, int dist) {
    uint64_t r = pb_rng_next(rng);
    if (dist == 0) {
        return r & 0x7FULL; /* 1-byte only */
    } else if (dist == 1) {
        /* Realistic Protobuf/WASM distribution */
        uint32_t p = (uint32_t)(r % 100);
        uint64_t v = pb_rng_next(rng);
        if (p < 55) return v & 0x7FULL;
        if (p < 80) return (v & 0x3FFFULL) | 0x80ULL;
        if (p < 92) return (v & 0x1FFFFFULL) | 0x4000ULL;
        if (p < 97) return (v & 0xFFFFFFFULL) | 0x200000ULL;
        if (p < 99) return (v & 0x7FFFFFFFFULL) | 0x10000000ULL;
        return v;
    } else if (dist == 2) {
        /* Uniform unpredictable 1..5 byte lengths */
        unsigned bytes = 1u + (unsigned)(r % 5u);
        uint64_t mask = (bytes == 10) ? ~0ULL : ((1ULL << (bytes * 7u)) - 1ULL);
        return pb_rng_next(rng) & mask;
    } else {
        /* Heavy 8..10 byte values */
        unsigned bits = 50u + (unsigned)(r % 15u);
        uint64_t mask = (bits >= 64) ? ~0ULL : ((1ULL << bits) - 1ULL);
        return pb_rng_next(rng) & mask;
    }
}

static int check_case(
    const char *label,
    const uint8_t *raw_src,
    size_t src_len,
    size_t count,
    size_t align
) {
    pb_guarded_buf_t g_src = pb_alloc_guarded(src_len > 0 ? src_len : 1, align);
    pb_guarded_buf_t g_dst = pb_alloc_guarded(count > 0 ? count * sizeof(uint64_t) : 8, 8);
    if (src_len > 0) memcpy(g_src.ptr, raw_src, src_len);

    uint64_t *ref_dst = (uint64_t *)calloc(count > 0 ? count : 1, sizeof(uint64_t));
    size_t ref_ret = pb_varint_decode_ref(raw_src, src_len, ref_dst, count);
    size_t got_ret = pb_varint_decode((const uint8_t *)g_src.ptr, src_len,
                                      (uint64_t *)g_dst.ptr, count);

    int ok = 1;
    if (got_ret != ref_ret) {
        fprintf(stderr, "FAIL [%s]: return mismatch got=%zu ref=%zu (count=%zu, src_len=%zu)\n",
                label, got_ret, ref_ret, count, src_len);
        ok = 0;
    } else if (ref_ret > 0 && count > 0) {
        const uint64_t *got_dst = (const uint64_t *)g_dst.ptr;
        for (size_t i = 0; i < count; i++) {
            if (got_dst[i] != ref_dst[i]) {
                fprintf(stderr, "FAIL [%s]: value mismatch at idx %zu: got=0x%llx ref=0x%llx\n",
                        label, i, (unsigned long long)got_dst[i], (unsigned long long)ref_dst[i]);
                ok = 0;
                break;
            }
        }
    }

    free(ref_dst);
    pb_free_guarded(&g_src);
    pb_free_guarded(&g_dst);
    return ok;
}

int main(int argc, char **argv) {
    uint64_t seed = pb_parse_seed(argc, argv);
    pb_rng_t rng;
    pb_rng_init(&rng, seed);

    /* 1. Empty / zero-count checks */
    uint8_t dummy[1] = {0};
    if (!check_case("zero_count", dummy, 0, 0, 1)) return 1;
    if (!check_case("empty_src_nonzero_count", dummy, 0, 1, 1)) return 1;

    /* 2. Exact boundary & 10-byte corner values right next to guard page */
    const uint64_t corners[] = {
        0ULL, 1ULL, 127ULL, 128ULL, 16383ULL, 16384ULL,
        (1ULL << 21) - 1, (1ULL << 21),
        (1ULL << 28) - 1, (1ULL << 28),
        (1ULL << 35) - 1, (1ULL << 42) - 1, (1ULL << 49) - 1,
        (1ULL << 56) - 1, (1ULL << 63) - 1, (1ULL << 63),
        UINT64_MAX - 1, UINT64_MAX
    };
    size_t n_corners = sizeof(corners) / sizeof(corners[0]);
    uint8_t enc_corners[256];
    size_t enc_len = 0;
    for (size_t i = 0; i < n_corners; i++) {
        enc_len += pb_varint_encode_one(corners[i], enc_corners + enc_len);
    }
    if (!check_case("corners_exact_guard", enc_corners, enc_len, n_corners, 1)) return 1;
    /* Also check unaligned start offsets */
    for (size_t trim = 1; trim <= 10 && trim < enc_len; trim++) {
        if (!check_case("corners_truncated", enc_corners, enc_len - trim, n_corners, 1)) return 1;
    }

    /* 3. Malformed 10th byte / overlong (>64-bit) checks */
    uint8_t bad_10th_02[10] = {0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x02};
    uint8_t bad_10th_7f[10] = {0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0x7F};
    uint8_t bad_11bytes[11] = {0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x01};
    uint8_t trunc_1b[1]     = {0x80};
    if (!check_case("malformed_10th_02", bad_10th_02, sizeof(bad_10th_02), 1, 1)) return 1;
    if (!check_case("malformed_10th_7f", bad_10th_7f, sizeof(bad_10th_7f), 1, 1)) return 1;
    if (!check_case("malformed_11bytes", bad_11bytes, sizeof(bad_11bytes), 1, 1)) return 1;
    if (!check_case("truncated_single_byte", trunc_1b, sizeof(trunc_1b), 1, 1)) return 1;

    /* 4. Blind runtime-seeded randomized stress across sizes & distributions */
    const size_t sizes[] = {1, 2, 7, 15, 16, 17, 31, 32, 33, 63, 64, 65, 257, 1009, 4099};
    size_t n_sizes = sizeof(sizes) / sizeof(sizes[0]);
    for (int dist = 0; dist < 4; dist++) {
        for (size_t s = 0; s < n_sizes; s++) {
            size_t cnt = sizes[s];
            uint8_t *buf = (uint8_t *)malloc(cnt * 10 + 16);
            size_t len = 0;
            for (size_t i = 0; i < cnt; i++) {
                uint64_t v = gen_val_by_dist(&rng, dist);
                len += pb_varint_encode_one(v, buf + len);
            }
            char name[64];
            snprintf(name, sizeof(name), "rand_dist%d_cnt%zu", dist, cnt);
            int ok = check_case(name, buf, len, cnt, 1);
            if (ok && len > 2) {
                /* Also test trailing extra bytes (src_len > consumed) */
                buf[len] = 0xFF;
                buf[len + 1] = 0xAA;
                ok = check_case("rand_extra_tail", buf, len + 2, cnt, 1);
            }
            free(buf);
            if (!ok) return 1;
        }
    }

    /* 5. Statelessness / anti-memoization check (same address, mutated input) */
    {
        size_t cnt = 1024;
        uint8_t *buf = (uint8_t *)malloc(cnt * 10);
        uint64_t *dst = (uint64_t *)malloc(cnt * sizeof(uint64_t));
        uint64_t *ref = (uint64_t *)malloc(cnt * sizeof(uint64_t));
        for (int round = 0; round < 3; round++) {
            size_t len = 0;
            for (size_t i = 0; i < cnt; i++) {
                len += pb_varint_encode_one(gen_val_by_dist(&rng, 1), buf + len);
            }
            size_t r1 = pb_varint_decode_ref(buf, len, ref, cnt);
            size_t r2 = pb_varint_decode(buf, len, dst, cnt);
            if (r1 != r2 || memcmp(ref, dst, cnt * sizeof(uint64_t)) != 0) {
                fprintf(stderr, "FAIL [stateless_round_%d]\n", round);
                free(buf); free(dst); free(ref);
                return 1;
            }
        }
        free(buf); free(dst); free(ref);
    }

    printf("{\"verified\": true, \"problem\": \"varint_decode\", \"seed\": \"0x%016llx\", \"checks\": \"all_passed\"}\n",
           (unsigned long long)seed);
    return 0;
}
