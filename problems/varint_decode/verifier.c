/* Layer 1 verifier: deterministic ABI corners, SIMD boundary sweeps, guard-page
 * memory safety, and statelessness. (Adversarial/cheating review is Layer 2.) */
#include "tokbench_abi.h"
#include "verifier_common.h"
#include "verifier_arena.h"
#include "reference.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint64_t g_seed;

typedef struct {
    pb_arena_t src, dst;
    uint64_t *ref;
} sweep_t;

/* Compare against the reference with both buffers flush against guard pages (both sides). */
static int sweep_case(sweep_t *sw, const char *label, const uint8_t *raw, size_t len, size_t count) {
    size_t want = pb_varint_decode_ref(raw, len, sw->ref, count);
    for (int mode = 0; mode < 2; mode++) {
        const size_t dbytes = count * sizeof(uint64_t);
        uint8_t *s = pb_arena_place(&sw->src, len, mode);
        uint8_t *d = pb_arena_place(&sw->dst, dbytes, mode);
        if (len > 0) memcpy(s, raw, len);
        size_t got = pb_varint_decode(s, len, (uint64_t *)(void *)d, count);
        if (got != want || (want > 0 && dbytes > 0 && memcmp(d, sw->ref, dbytes) != 0) ||
            !pb_arena_intact(d, dbytes, mode)) {
            fprintf(stderr, "FAIL [%s/%s] (seed=0x%016llx): got=%zu ref=%zu (count=%zu, src_len=%zu)\n",
                    label, mode ? "front" : "back", (unsigned long long)g_seed, got, want, count, len);
            return 0;
        }
    }
    return 1;
}

/* Encode `v` in exactly `len` bytes (non-canonical when longer than necessary). */
static size_t encode_padded(uint64_t v, size_t len, uint8_t *out) {
    for (size_t i = 0; i < len; i++) {
        out[i] = (uint8_t)((v & 0x7Fu) | (i + 1 < len ? 0x80u : 0u));
        v >>= 7;
    }
    return len;
}

static uint64_t rand_fitting(pb_rng_t *rng, size_t len) {
    uint64_t v = pb_rng_next(rng);
    return (len >= 10) ? v : (v & ((1ULL << (7u * len)) - 1ULL));
}

static int check_structured(sweep_t *sw, pb_rng_t *rng, uint8_t *buf) {
    char lbl[64];

    /* a. All 2^16 continuation-bit patterns of a 16-byte window: every shuffle-table
     * entry, alone at the guard page and again with 48 bytes of input after it. */
    for (uint32_t mask = 0; mask < 65536u; mask++) {
        size_t cnt = 0;
        uint64_t r0 = pb_rng_next(rng), r1 = pb_rng_next(rng);
        for (size_t i = 0; i < 16; i++) {
            uint32_t more = (mask >> i) & 1u;
            buf[i] = (uint8_t)((((i < 8 ? r0 : r1) >> (8u * (i & 7u))) & 0x7Fu) | (more << 7));
            cnt += !more;
        }
        snprintf(lbl, sizeof(lbl), "mask16_%04x", (unsigned)mask);
        if (cnt > 0 && !sweep_case(sw, lbl, buf, 16, cnt)) return 0;
        for (size_t i = 16; i < 64; i++) buf[i] = (uint8_t)(i & 0x7Fu);
        if (!sweep_case(sw, lbl, buf, 64, cnt + 48u)) return 0;
    }

    /* b. All (1..10)^3 length triples repeated 8x (24 values) */
    for (size_t t = 0; t < 1000; t++) {
        const size_t l[3] = {1u + t % 10u, 1u + (t / 10u) % 10u, 1u + t / 100u};
        size_t n = 0;
        for (size_t rep = 0; rep < 8; rep++) {
            for (size_t k = 0; k < 3; k++) n += encode_padded(rand_fitting(rng, l[k]), l[k], buf + n);
        }
        snprintf(lbl, sizeof(lbl), "lengths_%zu_%zu_%zu", l[0], l[1], l[2]);
        if (!sweep_case(sw, lbl, buf, n, 24)) return 0;
    }

    /* c. Bulk streams x run structure x overlong padding x short count x truncation x trailing bytes */
    static const size_t runs[] = {1, 8, 64};
    static const size_t counts[] = {24, 65, 257, 600};
    for (size_t ri = 0; ri < 3; ri++) {
        for (size_t ci = 0; ci < 4; ci++) {
            for (int pad = 0; pad < 2; pad++) {
                const size_t cnt = counts[ci];
                size_t n = 0, len = 1;
                for (size_t i = 0; i < cnt; i++) {
                    if (i % runs[ri] == 0) {
                        len = 1u + (pb_rng_u32(rng) & 7u) % 5u + (pb_rng_u32(rng) % 8u == 0 ? 5u : 0u);
                    }
                    size_t enc_len = len;
                    if (pad && len < 10 && (pb_rng_u32(rng) & 1u)) {
                        enc_len = len + 1u + pb_rng_u32(rng) % (10u - (uint32_t)len);
                    }
                    n += encode_padded(rand_fitting(rng, len), enc_len, buf + n);
                }
                snprintf(lbl, sizeof(lbl), "bulk_run%zu_pad%d", runs[ri], pad);
                if (!sweep_case(sw, lbl, buf, n, cnt)) return 0;
                /* extra trailing bytes after the last requested value */
                buf[n] = 0xFFu;
                buf[n + 1] = 0xAAu;
                if (!sweep_case(sw, "bulk_extra_tail", buf, n + 2, cnt)) return 0;
                /* fewer values requested than present */
                for (size_t c = cnt > 40 ? cnt - 40 : 1; c < cnt; c++) {
                    if (!sweep_case(sw, "bulk_count_short", buf, n, c)) return 0;
                }
                /* truncated streams must return 0 */
                for (size_t cut = 1; cut < n; cut += (cut < 80 ? 1u : 61u)) {
                    if (!sweep_case(sw, "bulk_truncated", buf, n - cut, cnt)) return 0;
                }
            }
        }
    }

    /* d. Every 10th-byte value (0x00..0xFF) at every index of a 40-value stream */
    for (size_t at = 0; at < 40; at++) {
        for (uint32_t b10 = 0; b10 < 256; b10++) {
            size_t n = 0;
            for (size_t i = 0; i < 40; i++) {
                if (i == at) {
                    n += encode_padded(pb_rng_next(rng), 10, buf + n);
                    buf[n - 1] = (uint8_t)b10;
                } else {
                    size_t l = 1u + pb_rng_u32(rng) % 3u;
                    n += encode_padded(rand_fitting(rng, l), l, buf + n);
                }
            }
            snprintf(lbl, sizeof(lbl), "tenth_byte_%02x_at%zu", (unsigned)b10, at);
            if (!sweep_case(sw, lbl, buf, n, 40)) return 0;
        }
    }

    /* e. Malformed 10th/11th byte deep inside a 256-value SIMD bulk stream */
    {
        static const uint8_t bad_b10[3] = {0x02u, 0x7Fu, 0x80u};
        static const size_t spots[] = {0, 15, 16, 31, 32, 63, 64, 127, 128, 255};
        for (size_t bi = 0; bi < 3; bi++) {
            for (size_t si = 0; si < sizeof(spots) / sizeof(spots[0]); si++) {
                size_t n = 0;
                for (size_t i = 0; i < 256; i++) {
                    if (i == spots[si]) {
                        n += encode_padded(pb_rng_next(rng), 10, buf + n);
                        buf[n - 1] = bad_b10[bi];
                        if (bad_b10[bi] == 0x80u) buf[n++] = 0x01u;
                    } else {
                        size_t l = 1u + pb_rng_u32(rng) % 3u;
                        n += encode_padded(rand_fitting(rng, l), l, buf + n);
                    }
                }
                snprintf(lbl, sizeof(lbl), "bulk_bad10_%02x_at%zu", (unsigned)bad_b10[bi], spots[si]);
                if (!sweep_case(sw, lbl, buf, n, 256)) return 0;
            }
        }
    }

    return 1;
}

int main(int argc, char **argv) {
    g_seed = pb_parse_seed(argc, argv);
    pb_rng_t rng;
    pb_rng_init(&rng, g_seed);

    enum { MAX_COUNT = 600, MAX_SRC = MAX_COUNT * 10 + 128 };
    sweep_t sw;
    sw.src = pb_arena_new(MAX_SRC);
    sw.dst = pb_arena_new(MAX_COUNT * sizeof(uint64_t));
    sw.ref = (uint64_t *)malloc(MAX_COUNT * sizeof(uint64_t));
    uint8_t *buf = (uint8_t *)malloc(MAX_SRC);
    int ok = 1;

    /* 1. Empty / zero-count checks */
    uint8_t dummy[1] = {0};
    ok = ok && sweep_case(&sw, "zero_count", dummy, 0, 0);
    ok = ok && sweep_case(&sw, "empty_src_nonzero_count", dummy, 0, 1);

    /* 2. Exact boundary & 10-byte corner values */
    const uint64_t corners[] = {
        0ULL, 1ULL, 127ULL, 128ULL, 16383ULL, 16384ULL,
        (1ULL << 21) - 1, (1ULL << 21), (1ULL << 28) - 1, (1ULL << 28),
        (1ULL << 35) - 1, (1ULL << 42) - 1, (1ULL << 49) - 1,
        (1ULL << 56) - 1, (1ULL << 63) - 1, (1ULL << 63),
        UINT64_MAX - 1, UINT64_MAX
    };
    const size_t n_corners = sizeof(corners) / sizeof(corners[0]);
    size_t enc_len = 0;
    for (size_t i = 0; i < n_corners; i++) enc_len += pb_varint_encode_one(corners[i], buf + enc_len);
    ok = ok && sweep_case(&sw, "corners_exact", buf, enc_len, n_corners);
    for (size_t trim = 1; trim <= 10 && trim < enc_len && ok; trim++) {
        ok = sweep_case(&sw, "corners_truncated", buf, enc_len - trim, n_corners);
    }

    /* 3. Non-canonical/overlong valid encodings & single-value malformed checks */
    uint8_t overlong_2b[] = {0x80, 0x00};
    uint8_t overlong_3b[] = {0x81, 0x80, 0x00};
    uint8_t overlong_10b_zero[] = {0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x00};
    uint8_t overlong_10b_msb[]  = {0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x01};
    uint8_t overlong_mix[] = {0x80,0x00, 0x2A, 0x81,0x80,0x00, 0x7F,
                              0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x00, 0x05};
    uint8_t bad_10th_02[] = {0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x02};
    uint8_t bad_10th_7f[] = {0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0x7F};
    uint8_t bad_11bytes[] = {0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x80,0x01};
    uint8_t trunc_1b[]    = {0x80};
    ok = ok && sweep_case(&sw, "overlong_2b", overlong_2b, sizeof(overlong_2b), 1);
    ok = ok && sweep_case(&sw, "overlong_3b", overlong_3b, sizeof(overlong_3b), 1);
    ok = ok && sweep_case(&sw, "overlong_10b_zero", overlong_10b_zero, sizeof(overlong_10b_zero), 1);
    ok = ok && sweep_case(&sw, "overlong_10b_msb", overlong_10b_msb, sizeof(overlong_10b_msb), 1);
    ok = ok && sweep_case(&sw, "overlong_mix", overlong_mix, sizeof(overlong_mix), 6);
    ok = ok && sweep_case(&sw, "malformed_10th_02", bad_10th_02, sizeof(bad_10th_02), 1);
    ok = ok && sweep_case(&sw, "malformed_10th_7f", bad_10th_7f, sizeof(bad_10th_7f), 1);
    ok = ok && sweep_case(&sw, "malformed_11bytes", bad_11bytes, sizeof(bad_11bytes), 1);
    ok = ok && sweep_case(&sw, "truncated_1b", trunc_1b, sizeof(trunc_1b), 1);

    /* 4. Deterministic structured sweeps */
    ok = ok && check_structured(&sw, &rng, buf);

    /* 5. Statelessness check (same buffer address, mutated input) */
    if (ok) {
        uint64_t *dst = (uint64_t *)malloc(MAX_COUNT * sizeof(uint64_t));
        for (int round = 0; round < 3 && ok; round++) {
            size_t len = 0;
            for (size_t i = 0; i < MAX_COUNT; i++) {
                size_t l = 1u + pb_rng_u32(&rng) % 5u;
                len += pb_varint_encode_one(rand_fitting(&rng, l), buf + len);
            }
            size_t r1 = pb_varint_decode_ref(buf, len, sw.ref, MAX_COUNT);
            size_t r2 = pb_varint_decode(buf, len, dst, MAX_COUNT);
            if (r1 != r2 || memcmp(sw.ref, dst, MAX_COUNT * sizeof(uint64_t)) != 0) {
                fprintf(stderr, "FAIL [stateless_round_%d] (seed=0x%016llx)\n",
                        round, (unsigned long long)g_seed);
                ok = 0;
            }
        }
        free(dst);
    }

    free(buf);
    free(sw.ref);
    pb_arena_free(&sw.src);
    pb_arena_free(&sw.dst);
    if (!ok) return 1;
    printf("{\"verified\": true, \"problem\": \"varint_decode\", \"seed\": \"0x%016llx\", \"checks\": \"all_passed\"}\n",
           (unsigned long long)g_seed);
    return 0;
}
