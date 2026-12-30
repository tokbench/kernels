#include "tokbench_abi.h"
#include "verifier_common.h"
#include "reference.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int check_raw_mode(
    const char *label,
    const uint8_t *comp, size_t comp_len,
    size_t dst_cap,
    int guard_front
) {
    pb_guarded_buf_t g_src = pb_alloc_guarded_ex(comp_len > 0 ? comp_len : 1, 1, guard_front);
    pb_guarded_buf_t g_dst = pb_alloc_guarded_ex(dst_cap > 0 ? dst_cap : 1, 1, guard_front);
    if (comp_len > 0) memcpy(g_src.ptr, comp, comp_len);

    uint8_t *ref_dst = (uint8_t *)malloc(dst_cap > 0 ? dst_cap : 1);
    size_t ref_ret = pb_lz4_block_decode_ref(comp, comp_len, ref_dst, dst_cap);
    size_t got_ret = pb_lz4_block_decode((const uint8_t *)g_src.ptr, comp_len,
                                         (uint8_t *)g_dst.ptr, dst_cap);

    int ok = 1;
    if (got_ret != ref_ret) {
        fprintf(stderr, "FAIL [%s/%s]: ret mismatch got=%zu ref=%zu (comp=%zu cap=%zu)\n",
                label, guard_front ? "front" : "back", got_ret, ref_ret, comp_len, dst_cap);
        ok = 0;
    } else if (ref_ret != PB_LZ4_ERR && ref_ret > 0) {
        if (memcmp(g_dst.ptr, ref_dst, ref_ret) != 0) {
            fprintf(stderr, "FAIL [%s/%s]: output byte mismatch (len=%zu)\n",
                    label, guard_front ? "front" : "back", ref_ret);
            ok = 0;
        }
    }

    free(ref_dst);
    pb_free_guarded(&g_src);
    pb_free_guarded(&g_dst);
    return ok;
}

static int check_raw(
    const char *label,
    const uint8_t *comp, size_t comp_len,
    size_t dst_cap
) {
    if (!check_raw_mode(label, comp, comp_len, dst_cap, 0)) return 0;
    /* Also run front-guarded PROT_NONE pass on critical/compact cases to catch under-reads */
    if (dst_cap <= 70000u) {
        if (!check_raw_mode(label, comp, comp_len, dst_cap, 1)) return 0;
    }
    return 1;
}

/* Build a synthetic raw LZ4 block with an initial literal of length `lit_len`,
 * a single match at `offset` of length `match_len`, and a trailing literal run
 * of length `tail_lit`. Exercises exact short-offset overlap, guard-page ends,
 * and single/multi-255 extended length chains. */
static size_t build_synth_block(
    uint8_t *comp, size_t comp_cap,
    size_t lit_len, size_t offset, size_t match_len, size_t tail_lit
) {
    size_t op = 0;
    size_t ml_code = match_len - 4u;
    if (op + 16 + lit_len + tail_lit + (lit_len / 255u) + (ml_code / 255u) + (tail_lit / 255u) >= comp_cap) {
        return 0;
    }

    uint8_t tok = (uint8_t)(((lit_len >= 15u ? 15u : lit_len) << 4) | (ml_code >= 15u ? 15u : ml_code));
    comp[op++] = tok;
    if (lit_len >= 15u) op += pb_lz4_emit_len(comp + op, lit_len - 15u);
    for (size_t i = 0; i < lit_len; i++) {
        comp[op++] = (uint8_t)(0x21u + ((i * 37u + offset * 13u) % 90u));
    }

    comp[op++] = (uint8_t)(offset & 0xFFu);
    comp[op++] = (uint8_t)((offset >> 8) & 0xFFu);
    if (ml_code >= 15u) op += pb_lz4_emit_len(comp + op, ml_code - 15u);

    comp[op++] = (uint8_t)((tail_lit >= 15u ? 15u : tail_lit) << 4);
    if (tail_lit >= 15u) op += pb_lz4_emit_len(comp + op, tail_lit - 15u);
    for (size_t i = 0; i < tail_lit; i++) {
        comp[op++] = (uint8_t)('a' + (i % 26u));
    }
    return op;
}

static int check_synth_case(
    const char *label,
    size_t lit_len, size_t offset, size_t match_len, size_t tail_lit
) {
    size_t raw_len = lit_len + match_len + tail_lit;
    size_t comp_cap = lit_len + tail_lit + (lit_len / 255u) + (match_len / 255u) + 64u;
    uint8_t *comp = (uint8_t *)malloc(comp_cap);
    size_t clen = build_synth_block(comp, comp_cap, lit_len, offset, match_len, tail_lit);
    if (clen == 0) {
        free(comp);
        fprintf(stderr, "INTERNAL: synth build failed for %s\n", label);
        return 0;
    }

    int ok = check_raw(label, comp, clen, raw_len);
    if (ok && raw_len > 0) {
        char cap_lbl[96];
        snprintf(cap_lbl, sizeof(cap_lbl), "%s_cap_minus1", label);
        ok = check_raw(cap_lbl, comp, clen, raw_len - 1u);
    }
    free(comp);
    return ok;
}

static void gen_json_like(pb_rng_t *rng, uint8_t *buf, size_t len) {
    const char *frags[] = {
        "{\"ts\":1735536000,\"cpu\":\"apple_m3_pro\",\"score\":",
        "\"peak_gb_s\":132.74,\"verified\":true,\"tier\":\"systems\",",
        "\"node\":\"ord-01\",\"tags\":[\"arm64\",\"neon\",\"dotprod\"]}\n",
        "AAAAAAAAAAAAAAAA",
        "abcabcabcabcabcabc",
        "0123456789abcdef"
    };
    size_t pos = 0;
    while (pos < len) {
        const char *f = frags[pb_rng_u32(rng) % 6u];
        size_t fl = strlen(f);
        size_t take = (pos + fl <= len) ? fl : (len - pos);
        memcpy(buf + pos, f, take);
        pos += take;
        if (pos < len && (pb_rng_u32(rng) & 3u) == 0) {
            buf[pos++] = (uint8_t)('0' + (pb_rng_u32(rng) % 10u));
        }
    }
}

int main(int argc, char **argv) {
    uint64_t seed = pb_parse_seed(argc, argv);
    pb_rng_t rng;
    pb_rng_init(&rng, seed);

    uint8_t empty[1] = {0};
    if (!check_raw("empty", empty, 0, 0)) return 1;

    /* 1. Hand-crafted overlapping short-offset tests across ALL critical widths
     * (1..15B sub-NEON, 16..31B sub-AVX2, 32..48B wildcopy) and tight guard tails */
    {
        /* Exact RLE byte-fill and 3-byte overlap */
        uint8_t rle1[] = {0x1F, 'X', 0x01, 0x00, 0x00, 0x10, '!'};
        if (!check_raw("overlap_off1_exact", rle1, sizeof(rle1), 21)) return 1;
        if (!check_raw("overlap_off1_tight_err", rle1, sizeof(rle1), 20)) return 1;

        uint8_t rle3[] = {0x3F, 'A', 'B', 'C', 0x03, 0x00, 251, 0x00};
        if (!check_raw("overlap_off3_270", rle3, sizeof(rle3), 273)) return 1;

        const size_t short_offs[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 15, 16, 17, 24, 31, 32, 48};
        const size_t match_lens[] = {17, 35, 69};
        const size_t tail_lits[]  = {0, 1, 5, 15};
        for (size_t oi = 0; oi < sizeof(short_offs) / sizeof(short_offs[0]); oi++) {
            size_t off = short_offs[oi];
            for (size_t mi = 0; mi < sizeof(match_lens) / sizeof(match_lens[0]); mi++) {
                size_t ml = match_lens[mi];
                size_t tl = tail_lits[(oi + mi) % 4u];
                char lbl[80];
                snprintf(lbl, sizeof(lbl), "overlap_off%zu_ml%zu_tl%zu", off, ml, tl);
                if (!check_synth_case(lbl, off, off, ml, tl)) return 1;
            }
        }

        /* 2. Single-255 & multi-255 extended literal/match length chains */
        if (!check_synth_case("ext_lit15_ml19",     15,  15,  19,  0)) return 1;
        if (!check_synth_case("ext_lit270_ml274",  270,  64, 274,  5)) return 1;
        if (!check_synth_case("ext_lit542_ml560",  542,  80, 560, 17)) return 1;
        if (!check_synth_case("ext_off7_ml560",     19,   7, 560,  3)) return 1;
        if (!check_synth_case("ext_tail_lit542",    32,  16,  24, 542)) return 1;

        /* 2b. High-bit 16-bit offsets (>= 32768..65535) to catch signed int16_t offset bugs! */
        if (!check_synth_case("high_off_32768", 32768, 32768,  96, 17)) return 1;
        if (!check_synth_case("high_off_32769", 32800, 32769, 275,  5)) return 1;
        if (!check_synth_case("high_off_65534", 65536, 65534, 131,  1)) return 1;
        if (!check_synth_case("high_off_65535", 65535, 65535, 520,  0)) return 1;

        /* Truncation right inside a multi-255 length chain */
        uint8_t trunc_lit_255[]   = {0xF0, 255, 255};
        uint8_t trunc_match_255[] = {0x4F, 'A', 'B', 'C', 'D', 0x04, 0x00, 255, 255};
        if (!check_raw("trunc_lit_255_chain", trunc_lit_255, sizeof(trunc_lit_255), 1024)) return 1;
        if (!check_raw("trunc_match_255_chain", trunc_match_255, sizeof(trunc_match_255), 1024)) return 1;

        /* 3. Malformed cases right against guard page */
        uint8_t bad_zero_off[]  = {0x10, 'A', 0x00, 0x00}; /* offset=0 invalid */
        uint8_t bad_oob_off[]   = {0x10, 'A', 0x05, 0x00}; /* offset 5 > op 1 */
        uint8_t bad_trunc_off[] = {0x10, 'A', 0x01};       /* 1-byte truncated offset */
        uint8_t bad_trunc_lit[] = {0x50, 'A', 'B'};        /* lit_len=5 but only 2 bytes */
        uint8_t bad_end_match[] = {0x14, 'A'};             /* end of block with non-zero match nibble */
        if (!check_raw("bad_zero_off", bad_zero_off, sizeof(bad_zero_off), 32)) return 1;
        if (!check_raw("bad_oob_off", bad_oob_off, sizeof(bad_oob_off), 32)) return 1;
        if (!check_raw("bad_trunc_off", bad_trunc_off, sizeof(bad_trunc_off), 32)) return 1;
        if (!check_raw("bad_trunc_lit", bad_trunc_lit, sizeof(bad_trunc_lit), 32)) return 1;
        if (!check_raw("bad_end_match", bad_end_match, sizeof(bad_end_match), 32)) return 1;
    }

    /* 4. Blind runtime-seeded corpora across prime sizes (including >64KiB for high offsets) */
    const size_t sizes[] = {1, 5, 16, 17, 63, 64, 65, 257, 1009, 8191, 32771, 70001};
    for (int mode = 0; mode < 2; mode++) {
        for (size_t s = 0; s < sizeof(sizes) / sizeof(sizes[0]); s++) {
            size_t len = sizes[s];
            uint8_t *raw = (uint8_t *)malloc(len);
            size_t comp_cap = len + (len / 16) + 128;
            uint8_t *comp = (uint8_t *)malloc(comp_cap);

            if (mode == 0) {
                gen_json_like(&rng, raw, len);
            } else {
                uint64_t cseed = pb_rng_next(&rng);
                pb_lz4_build_corpus(&cseed, raw, len);
            }
            size_t clen = pb_lz4_block_encode_ref(raw, len, comp, comp_cap);
            if (clen == 0) { fprintf(stderr, "INTERNAL: encoder failed\n"); return 1; }

            char name[64];
            snprintf(name, sizeof(name), "rand_%s_%zu", mode == 0 ? "json" : "multi", len);
            if (!check_raw(name, comp, clen, len)) { free(raw); free(comp); return 1; }
            /* Capacity 1 byte too small -> must fail cleanly without touching guard page */
            if (len > 1 && !check_raw("rand_cap_minus1", comp, clen, len - 1)) { free(raw); free(comp); return 1; }
            /* Truncated compressed stream -> must fail cleanly without over-reading guard page */
            if (clen > 2 && !check_raw("rand_trunc_comp", comp, clen - 1, len)) { free(raw); free(comp); return 1; }

            free(raw);
            free(comp);
        }
    }

    /* 5. Statelessness check */
    {
        uint8_t raw[1024], comp[1500], out[1024], ref[1024];
        for (int r = 0; r < 3; r++) {
            uint64_t cseed = pb_rng_next(&rng);
            pb_lz4_build_corpus(&cseed, raw, sizeof(raw));
            size_t clen = pb_lz4_block_encode_ref(raw, sizeof(raw), comp, sizeof(comp));
            size_t r1 = pb_lz4_block_decode_ref(comp, clen, ref, sizeof(ref));
            size_t r2 = pb_lz4_block_decode(comp, clen, out, sizeof(out));
            if (r1 != r2 || r1 != sizeof(raw) || memcmp(ref, out, sizeof(raw)) != 0) {
                fprintf(stderr, "FAIL [stateless_round_%d]\n", r);
                return 1;
            }
        }
    }

    printf("{\"verified\": true, \"problem\": \"lz4_block_decode\", \"seed\": \"0x%016llx\", \"checks\": \"all_passed\"}\n",
           (unsigned long long)seed);
    return 0;
}
