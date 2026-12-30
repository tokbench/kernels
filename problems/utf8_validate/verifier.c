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

static int expect_valid(const char *label, const uint8_t *p, size_t len, int want, size_t pos) {
    int got = pb_utf8_validate(p, len) ? 1 : 0;
    if (got == want) return 1;
    fprintf(stderr, "FAIL [%s] (seed=0x%016llx): len=%zu pos=%zu got=%d ref=%d bytes=",
            label, (unsigned long long)g_seed, len, pos, got, want);
    for (size_t i = pos; i < len && i < pos + 4u; i++) fprintf(stderr, "%02X ", p[i]);
    fprintf(stderr, "\n");
    return 0;
}

static int check_guarded(pb_arena_t *ar, const char *label, const uint8_t *data, size_t len) {
    int want = pb_utf8_validate_ref(data, len);
    for (int mode = 0; mode < 2; mode++) {
        uint8_t *p = pb_arena_place(ar, len, mode);
        if (len > 0) memcpy(p, data, len);
        if (!expect_valid(label, p, len, want, 0)) return 0;
    }
    return 1;
}

/* Every byte string of length 1..3, flush against the back guard page. */
static int check_exhaustive_short(pb_arena_t *ar) {
    for (size_t len = 1; len <= 3; len++) {
        uint8_t *p = pb_arena_place(ar, len, 0);
        for (uint32_t v = 0; v < (1u << (8u * len)); v++) {
            for (size_t k = 0; k < len; k++) p[k] = (uint8_t)(v >> (8u * k));
            if (!expect_valid("exhaustive_short", p, len, pb_utf8_validate_ref(p, len), 0)) return 0;
        }
    }
    return 1;
}

/* Every Unicode scalar value (all scripts) at all 16 byte alignments. */
static int check_all_scalars(void) {
    uint8_t *buf = (uint8_t *)malloc(4500000u);
    size_t n = 16;
    memset(buf, 'A', 16);
    for (uint32_t cp = 0; cp <= 0x10FFFFu; cp++) {
        if (cp < 0xD800u || cp > 0xDFFFu) n += pb_utf8_encode_cp(cp, buf + n);
    }
    int ok = 1;
    for (size_t shift = 0; shift < 16 && ok; shift++) {
        ok = expect_valid("all_unicode_scalars", buf + shift, n - shift, 1, 0);
    }
    free(buf);
    return ok;
}

/* Every (lead >= 0x80, second byte) pair with representative 3rd/4th bytes inside a
 * vector-sized buffer, straddling 16/32/64-byte boundaries. */
static int check_interior_pairs(pb_arena_t *ar) {
    static const uint8_t reps[4] = {0x80, 0xBF, 0x41, 0xC2};
    uint8_t *p = pb_arena_place(ar, 160, 0);
    memset(p, 'A', 160);
    size_t pos = 0;
    for (uint32_t b0 = 0x80; b0 <= 0xFFu; b0++) {
        for (uint32_t b1 = 0; b1 <= 0xFFu; b1++) {
            for (uint32_t r = 0; r < 16; r++) {
                pos = (pos + 37u) % 157u;
                p[pos] = (uint8_t)b0;
                p[pos + 1] = (uint8_t)b1;
                p[pos + 2] = reps[r & 3u];
                p[pos + 3] = reps[r >> 2];
                int want = pb_utf8_validate_ref(p + pos, 160 - pos);
                if (!expect_valid("interior_pairs", p, 160, want, pos)) return 0;
                memset(p + pos, 'A', 4);
            }
        }
    }
    return 1;
}

/* Each invalid sequence at every offset 0..1087 (past 1 KiB unrolled loops) behind
 * 1-, 2-, 3- and 4-byte prefixes, plus exact tail placement against the guard page. */
static int check_offset_sweep(pb_arena_t *ar, const uint8_t *bad, size_t bad_len, const char *name) {
    static const uint8_t fill[4][4] = {{'A'}, {0xD0, 0x96}, {0xE4, 0xB8, 0xAD}, {0xF0, 0x9F, 0x98, 0x80}};
    for (size_t w = 0; w < 4; w++) {
        const size_t unit = w + 1u, total = 1152;
        uint8_t *p = pb_arena_place(ar, total, 0);
        memset(p, 'A', total);
        for (size_t off = 0; off < 1088; off++) {
            if (off >= unit && off % unit == 0) memcpy(p + off - unit, fill[w], unit);
            memcpy(p + off, bad, bad_len);
            if (!expect_valid(name, p, total, 0, off)) return 0;
            memset(p + off, 'A', bad_len);
            if ((off & 31u) == 0 && !expect_valid("offset_sweep_valid", p, total, 1, off)) return 0;
        }
    }
    /* Exact tail flush against back guard page across 0..68B prefixes */
    uint8_t tmp[80];
    for (size_t off = 0; off <= 68; off++) {
        size_t pos = 0;
        while (pos + 3u <= off) { tmp[pos++] = 0xEAu; tmp[pos++] = 0xB0u; tmp[pos++] = 0x80u; }
        while (pos < off) tmp[pos++] = 'A';
        memcpy(tmp + pos, bad, bad_len);
        uint8_t *p = pb_arena_place(ar, pos + bad_len, 0);
        memcpy(p, tmp, pos + bad_len);
        if (!expect_valid(name, p, pos + bad_len, 0, pos)) return 0;
    }
    return 1;
}

int main(int argc, char **argv) {
    g_seed = pb_parse_seed(argc, argv);
    pb_rng_t rng;
    pb_rng_init(&rng, g_seed);

    pb_arena_t ar = pb_arena_new(4200);
    uint8_t empty[1] = {0};
    if (!check_guarded(&ar, "empty", empty, 0)) return 1;

    /* 1. Corner invalid sequences per RFC 3629 (front & back guarded) */
    const struct { const char *name; uint8_t bytes[8]; size_t len; } bads[] = {
        {"overlong_2b_c0",   {0xC0, 0xAF}, 2},
        {"overlong_2b_c1",   {0xC1, 0xBF}, 2},
        {"overlong_3b_e0_80",{0xE0, 0x80, 0x80}, 3},
        {"overlong_3b_e0",   {0xE0, 0x9F, 0xBF}, 3},
        {"overlong_4b_f0_80",{0xF0, 0x80, 0x80, 0x80}, 4},
        {"overlong_4b_f0",   {0xF0, 0x8F, 0xBF, 0xBF}, 4},
        {"surrogate_start",  {0xED, 0xA0, 0x80}, 3},
        {"surrogate_end",    {0xED, 0xBF, 0xBF}, 3},
        {"above_10ffff",     {0xF4, 0x90, 0x80, 0x80}, 4},
        {"bad_lead_f5",      {0xF5, 0x80, 0x80, 0x80}, 4},
        {"bad_lead_ff",      {0xFF}, 1},
        {"stray_cont_80",    {0x80}, 1},
        {"stray_cont_bf",    {0xBF}, 1},
        {"trunc_2b",         {0xC2}, 1},
        {"trunc_3b_1",       {0xE2, 0x82}, 2},
        {"trunc_4b_1",       {0xF1, 0x80}, 2},
        {"trunc_4b_2",       {0xF0, 0x9F, 0x98}, 3},
        {"bad_cont_2b_lead", {0xC2, 0xC2}, 2},
        {"bad_cont_3b_1st",  {0xE2, 0x20, 0x82}, 3},
        {"bad_cont_3b_2nd",  {0xE2, 0x82, 0x20}, 3},
        {"bad_cont_3b_c0",   {0xE2, 0x82, 0xC0}, 3},
        {"bad_cont_4b_2nd",  {0xF0, 0x20, 0x80, 0x80}, 4},
        {"bad_cont_4b_3rd",  {0xF0, 0x90, 0x20, 0x80}, 4},
        {"bad_cont_4b_f1_3", {0xF1, 0x80, 0x20, 0x80}, 4},
        {"bad_cont_4b_4th",  {0xF0, 0x90, 0x80, 0x20}, 4},
        {"bad_cont_4b_f4_4", {0xF4, 0x8F, 0x80, 0xC2}, 4},
    };
    for (size_t i = 0; i < sizeof(bads) / sizeof(bads[0]); i++) {
        if (!check_guarded(&ar, bads[i].name, bads[i].bytes, bads[i].len)) return 1;
    }

    /* 2. Valid boundary codepoints */
    const uint32_t valid_cps[] = {
        0x00, 0x7F, 0x80, 0x7FF, 0x800, 0xD7FF, 0xE000, 0xFFFF, 0x10000, 0x10FFFF
    };
    uint8_t vbuf[64];
    size_t vlen = 0;
    for (size_t i = 0; i < sizeof(valid_cps) / sizeof(valid_cps[0]); i++) {
        vlen += pb_utf8_encode_cp(valid_cps[i], vbuf + vlen);
    }
    if (!check_guarded(&ar, "valid_boundaries", vbuf, vlen)) return 1;

    /* 3. Deterministic structured sweeps (seed-independent) */
    if (!check_exhaustive_short(&ar)) return 1;
    if (!check_all_scalars()) return 1;
    if (!check_interior_pairs(&ar)) return 1;
    for (size_t i = 0; i < sizeof(bads) / sizeof(bads[0]); i++) {
        if (!check_offset_sweep(&ar, bads[i].bytes, bads[i].len, bads[i].name)) return 1;
    }

    /* 4. Multilingual corpus across prime/SIMD lengths (front & back guarded) */
    {
        static const size_t sizes[] = {1, 2, 3, 7, 15, 16, 17, 31, 32, 33, 63, 64, 65, 257, 1009, 4099};
        uint8_t *buf = (uint8_t *)malloc(4200);
        for (size_t s = 0; s < sizeof(sizes) / sizeof(sizes[0]); s++) {
            uint64_t cseed = pb_rng_next(&rng);
            size_t len = pb_utf8_build_corpus(&cseed, buf, sizes[s]);
            if (!check_guarded(&ar, "corpus_valid", buf, len)) { free(buf); return 1; }
            size_t spot = pb_rng_u32(&rng) % len;
            buf[spot] = (uint8_t)((spot & 1u) ? 0xFEu : 0xC0u);
            if (!check_guarded(&ar, "corpus_corrupt", buf, len)) { free(buf); return 1; }
        }
        free(buf);
    }

    /* 5. Statelessness check (same buffer address, alternating valid/invalid) */
    {
        uint8_t buf[512];
        for (int r = 0; r < 4; r++) {
            uint64_t cseed = pb_rng_next(&rng);
            size_t len = pb_utf8_build_corpus(&cseed, buf, sizeof(buf));
            if (r & 1) buf[250] = 0xC0u;
            if (!expect_valid("stateless", buf, len, pb_utf8_validate_ref(buf, len), 0)) return 1;
        }
    }

    pb_arena_free(&ar);
    printf("{\"verified\": true, \"problem\": \"utf8_validate\", \"seed\": \"0x%016llx\", \"checks\": \"all_passed\"}\n",
           (unsigned long long)g_seed);
    return 0;
}
