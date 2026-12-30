#include "tokbench_abi.h"
#include "verifier_common.h"
#include "reference.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static size_t encode_cp(uint32_t cp, uint8_t *out) {
    if (cp <= 0x7Fu) {
        out[0] = (uint8_t)cp;
        return 1;
    } else if (cp <= 0x7FFu) {
        out[0] = (uint8_t)(0xC0u | (cp >> 6));
        out[1] = (uint8_t)(0x80u | (cp & 0x3Fu));
        return 2;
    } else if (cp <= 0xFFFFu) {
        out[0] = (uint8_t)(0xE0u | (cp >> 12));
        out[1] = (uint8_t)(0x80u | ((cp >> 6) & 0x3Fu));
        out[2] = (uint8_t)(0x80u | (cp & 0x3Fu));
        return 3;
    } else {
        out[0] = (uint8_t)(0xF0u | (cp >> 18));
        out[1] = (uint8_t)(0x80u | ((cp >> 12) & 0x3Fu));
        out[2] = (uint8_t)(0x80u | ((cp >> 6) & 0x3Fu));
        out[3] = (uint8_t)(0x80u | (cp & 0x3Fu));
        return 4;
    }
}

static size_t gen_valid_utf8(pb_rng_t *rng, uint8_t *buf, size_t max_len, int ascii_only) {
    size_t pos = 0;
    while (pos + 4 <= max_len) {
        uint32_t r = pb_rng_u32(rng);
        uint32_t cp;
        if (ascii_only || (r % 100u) < 55u) {
            cp = r & 0x7Fu;
        } else if ((r % 100u) < 75u) {
            cp = 0x80u + (pb_rng_u32(rng) % (0x7FFu - 0x80u + 1u));
        } else if ((r % 100u) < 93u) {
            /* Hangul + BMP avoiding surrogates */
            cp = 0xAC00u + (pb_rng_u32(rng) % (0xD7A3u - 0xAC00u + 1u));
        } else {
            cp = 0x10000u + (pb_rng_u32(rng) % (0x10FFFFu - 0x10000u + 1u));
        }
        pos += encode_cp(cp, buf + pos);
    }
    while (pos < max_len) buf[pos++] = (uint8_t)('a' + (pb_rng_u32(rng) % 26u));
    return pos;
}

static int check_case_mode(const char *label, const uint8_t *data, size_t len, int guard_front) {
    pb_guarded_buf_t g = pb_alloc_guarded_ex(len > 0 ? len : 1, 1, guard_front);
    if (len > 0) memcpy(g.ptr, data, len);

    int ref = pb_utf8_validate_ref(data, len);
    int got = pb_utf8_validate((const uint8_t *)g.ptr, len) ? 1 : 0;
    int ok = (ref == got);
    if (!ok) {
        fprintf(stderr, "FAIL [%s/%s]: len=%zu got=%d ref=%d\n",
                label, guard_front ? "front" : "back", len, got, ref);
    }
    pb_free_guarded(&g);
    return ok;
}

static int check_case(const char *label, const uint8_t *data, size_t len) {
    return check_case_mode(label, data, len, 0);
}

int main(int argc, char **argv) {
    uint64_t seed = pb_parse_seed(argc, argv);
    pb_rng_t rng;
    pb_rng_init(&rng, seed);

    uint8_t empty[1] = {0};
    if (!check_case("empty", empty, 0)) return 1;

    /* Corner invalid sequences per RFC 3629 (including 3rd/4th byte corruptions) */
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
        if (!check_case(bads[i].name, bads[i].bytes, bads[i].len)) return 1;
        if (!check_case_mode(bads[i].name, bads[i].bytes, bads[i].len, 1)) return 1;
        /* Sweep 16B, 32B, 64B, AND 128B SIMD/unroll chunk boundaries with both
         * pure-ASCII and multibyte (Hangul 3B) prefixes to catch carry bugs! */
        uint8_t wrapped[320];
        static const size_t ranges[][2] = {{0, 35}, {58, 70}, {122, 134}};
        for (int mb_prefix = 0; mb_prefix < 2; mb_prefix++) {
            for (size_t ri = 0; ri < 3; ri++) {
                for (size_t off = ranges[ri][0]; off <= ranges[ri][1]; off++) {
                    size_t p = 0;
                    if (!mb_prefix) {
                        memset(wrapped, 'A', sizeof(wrapped));
                        p = off;
                    } else {
                        /* Fill prefix with valid 3B Hangul (U+AC00 = EA B0 80) + ASCII padding to reach exact `off` */
                        while (p + 3u <= off) {
                            wrapped[p++] = 0xEAu;
                            wrapped[p++] = 0xB0u;
                            wrapped[p++] = 0x80u;
                        }
                        while (p < off) wrapped[p++] = 'A';
                        memset(wrapped + p, 'A', sizeof(wrapped) - p);
                    }
                    memcpy(wrapped + p, bads[i].bytes, bads[i].len);
                    if (!check_case("wrapped_bad", wrapped, p + bads[i].len + 65)) return 1;
                    if (!check_case("wrapped_bad_tail", wrapped, p + bads[i].len)) return 1;
                }
            }
        }
    }

    /* Valid boundary codepoints (both back- and front-guarded) */
    const uint32_t valid_cps[] = {
        0x00, 0x7F, 0x80, 0x7FF, 0x800, 0xD7FF, 0xE000, 0xFFFF, 0x10000, 0x10FFFF
    };
    uint8_t vbuf[64];
    size_t vlen = 0;
    for (size_t i = 0; i < sizeof(valid_cps) / sizeof(valid_cps[0]); i++) {
        vlen += encode_cp(valid_cps[i], vbuf + vlen);
    }
    if (!check_case("valid_boundaries", vbuf, vlen)) return 1;
    if (!check_case_mode("valid_boundaries", vbuf, vlen, 1)) return 1;

    /* Blind runtime-seeded stress across prime lengths + chunked multilingual corpus */
    const size_t sizes[] = {1, 2, 3, 4, 7, 15, 16, 17, 31, 32, 33, 63, 64, 65, 257, 1009, 4099};
    for (size_t s = 0; s < sizeof(sizes) / sizeof(sizes[0]); s++) {
        size_t len = sizes[s];
        uint8_t *buf = (uint8_t *)malloc(len + 8);
        gen_valid_utf8(&rng, buf, len, 0);
        if (!check_case("rand_valid_mixed", buf, len)) { free(buf); return 1; }
        if (!check_case_mode("rand_valid_mixed", buf, len, 1)) { free(buf); return 1; }
        /* Inject a single corrupt byte at start, middle, and very last byte */
        size_t spots[3] = {0, len / 2, len - 1};
        for (int k = 0; k < 3; k++) {
            uint8_t saved = buf[spots[k]];
            buf[spots[k]] = 0xFEu;
            if (!check_case("rand_corrupt_1byte", buf, len)) { free(buf); return 1; }
            buf[spots[k]] = saved;
        }
        gen_valid_utf8(&rng, buf, len, 1);
        if (!check_case("rand_valid_ascii", buf, len)) { free(buf); return 1; }
        uint64_t cseed = pb_rng_next(&rng);
        size_t clen = pb_utf8_build_corpus(&cseed, buf, len);
        if (!check_case("rand_valid_chunked", buf, clen)) { free(buf); return 1; }
        free(buf);
    }

    /* Statelessness check (same buffer, alternating valid/invalid) */
    {
        uint8_t buf[512];
        for (int r = 0; r < 4; r++) {
            gen_valid_utf8(&rng, buf, sizeof(buf), 0);
            if (r & 1) buf[250] = 0xC0u;
            int ref = pb_utf8_validate_ref(buf, sizeof(buf));
            int got = pb_utf8_validate(buf, sizeof(buf)) ? 1 : 0;
            if (ref != got) {
                fprintf(stderr, "FAIL [stateless_round_%d]\n", r);
                return 1;
            }
        }
    }

    printf("{\"verified\": true, \"problem\": \"utf8_validate\", \"seed\": \"0x%016llx\", \"checks\": \"all_passed\"}\n",
           (unsigned long long)seed);
    return 0;
}
