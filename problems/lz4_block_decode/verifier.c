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
    uint8_t *ref;
} sweep_t;

/* Compare against the reference with src/dst flush against guard pages (both sides). */
static int sweep_case(sweep_t *sw, const char *label, const uint8_t *comp, size_t clen, size_t cap) {
    size_t want = pb_lz4_block_decode_ref(comp, clen, sw->ref, cap);
    for (int mode = 0; mode < 2; mode++) {
        uint8_t *s = pb_arena_place(&sw->src, clen, mode);
        uint8_t *d = pb_arena_place(&sw->dst, cap, mode);
        if (clen > 0) memcpy(s, comp, clen);
        size_t got = pb_lz4_block_decode(s, clen, d, cap);
        if (got != want || (want != PB_LZ4_ERR && want > 0 && memcmp(d, sw->ref, want) != 0) ||
            !pb_arena_intact(d, cap, mode)) {
            fprintf(stderr, "FAIL [%s/%s] (seed=0x%016llx): got=%zu ref=%zu (comp=%zu cap=%zu)\n",
                    label, mode ? "front" : "back", (unsigned long long)g_seed, got, want, clen, cap);
            return 0;
        }
    }
    return 1;
}

/* Synthetic block: initial literal `lit_len`, single match (`offset`, `match_len`),
 * and trailing literal run `tail_lit`. */
static size_t build_synth_block(
    uint8_t *comp, size_t comp_cap,
    size_t lit_len, size_t offset, size_t match_len, size_t tail_lit
) {
    size_t op = 0, ml_code = match_len - 4u;
    if (op + 16 + lit_len + tail_lit + (lit_len / 255u) + (ml_code / 255u) + (tail_lit / 255u) >= comp_cap) {
        return 0;
    }
    comp[op++] = (uint8_t)(((lit_len >= 15u ? 15u : lit_len) << 4) | (ml_code >= 15u ? 15u : ml_code));
    if (lit_len >= 15u) op += pb_lz4_emit_len(comp + op, lit_len - 15u);
    for (size_t i = 0; i < lit_len; i++) comp[op++] = (uint8_t)(0x21u + ((i * 37u + offset * 13u) % 90u));

    comp[op++] = (uint8_t)(offset & 0xFFu);
    comp[op++] = (uint8_t)((offset >> 8) & 0xFFu);
    if (ml_code >= 15u) op += pb_lz4_emit_len(comp + op, ml_code - 15u);

    comp[op++] = (uint8_t)((tail_lit >= 15u ? 15u : tail_lit) << 4);
    if (tail_lit >= 15u) op += pb_lz4_emit_len(comp + op, tail_lit - 15u);
    for (size_t i = 0; i < tail_lit; i++) comp[op++] = (uint8_t)('a' + (i % 26u));
    return op;
}

static int check_synth(
    sweep_t *sw, uint8_t *comp, size_t comp_cap,
    const char *label, size_t lit_len, size_t offset, size_t match_len, size_t tail_lit
) {
    size_t raw_len = lit_len + match_len + tail_lit;
    size_t clen = build_synth_block(comp, comp_cap, lit_len, offset, match_len, tail_lit);
    if (clen == 0) { fprintf(stderr, "INTERNAL: synth build failed for %s\n", label); return 0; }
    if (!sweep_case(sw, label, comp, clen, raw_len)) return 0;
    if (raw_len > 0) {
        char cap_lbl[96];
        snprintf(cap_lbl, sizeof(cap_lbl), "%s_cap_minus1", label);
        if (!sweep_case(sw, cap_lbl, comp, clen, raw_len - 1u)) return 0;
    }
    return 1;
}

static int check_structured(sweep_t *sw, pb_rng_t *rng, uint8_t *comp, size_t max_comp) {
    char lbl[96];

    /* a. Every overlap offset (1..66) x match length (4..84) x tail/slack for wide SIMD paths */
    static const size_t tails[] = {12, 40, 100};
    static const size_t extra_cap[] = {0, 1, 100};
    for (size_t off = 1; off <= 66; off++) {
        for (size_t ml = 4; ml <= 84; ml++) {
            for (size_t ti = 0; ti < 3; ti++) {
                size_t lit = off + (ml & 1u) * 7u;
                size_t clen = build_synth_block(comp, max_comp, lit, off, ml, tails[ti]);
                size_t raw = lit + ml + tails[ti];
                snprintf(lbl, sizeof(lbl), "sweep_off%zu_ml%zu_tail%zu", off, ml, tails[ti]);
                if (!sweep_case(sw, lbl, comp, clen, raw + extra_cap[(off + ml + ti) % 3u])) return 0;
            }
        }
    }

    /* b. Literal lengths across the 15 and 15+255 extension boundaries */
    for (size_t lit = 1; lit <= 300; lit++) {
        for (size_t ti = 0; ti < 3; ti++) {
            size_t clen = build_synth_block(comp, max_comp, lit, 1, 4 + lit, tails[ti]);
            snprintf(lbl, sizeof(lbl), "sweep_lit%zu_tail%zu", lit, tails[ti]);
            if (!sweep_case(sw, lbl, comp, clen, 2 * lit + 4 + tails[ti] + extra_cap[(lit + ti) % 3u])) return 0;
        }
    }

    /* c. Multi-sequence corpus: every dst_cap, every invalid truncation point, and larger sizes */
    {
        uint8_t raw[700];
        uint64_t cseed = pb_rng_next(rng);
        pb_lz4_build_corpus(&cseed, raw, sizeof(raw));
        size_t clen = pb_lz4_block_encode_ref(raw, sizeof(raw), comp, max_comp);
        if (clen == 0) { fprintf(stderr, "INTERNAL: encoder failed\n"); return 0; }
        for (size_t cap = 0; cap <= sizeof(raw) + 80u; cap++) {
            if (!sweep_case(sw, "every_dst_cap", comp, clen, cap)) return 0;
        }
        for (size_t cut = 1; cut < clen; cut++) {
            if (pb_lz4_block_decode_ref(comp, clen - cut, sw->ref, 4096) != PB_LZ4_ERR) continue;
            if (!sweep_case(sw, "every_truncation", comp, clen - cut, sizeof(raw))) return 0;
            if (!sweep_case(sw, "every_truncation_roomy", comp, clen - cut, 4096)) return 0;
        }

        static const size_t corp_sizes[] = {17, 65, 257, 1009, 8191, 32771, 66000};
        uint8_t *big = (uint8_t *)malloc(66000);
        for (size_t si = 0; si < sizeof(corp_sizes) / sizeof(corp_sizes[0]); si++) {
            size_t len = corp_sizes[si];
            uint64_t s = pb_rng_next(rng);
            pb_lz4_build_corpus(&s, big, len);
            size_t n = pb_lz4_block_encode_ref(big, len, comp, max_comp);
            if (n == 0) { free(big); fprintf(stderr, "INTERNAL: encoder failed\n"); return 0; }
            snprintf(lbl, sizeof(lbl), "corpus_%zu", len);
            if (!sweep_case(sw, lbl, comp, n, len)) { free(big); return 0; }
            if (!sweep_case(sw, "corpus_cap_minus1", comp, n, len - 1u)) { free(big); return 0; }
            if (n > 2 && !sweep_case(sw, "corpus_trunc", comp, n - 1u, len)) { free(big); return 0; }
        }
        free(big);
    }

    /* d. Illegal offsets with bulk input/output remaining */
    for (size_t lit = 1; lit <= 80; lit++) {
        const size_t bad_off[] = {0, lit + 1u, lit + 2u, lit + 16u, 32768u + lit, 65535u};
        for (size_t k = 0; k < sizeof(bad_off) / sizeof(bad_off[0]); k++) {
            size_t n = build_synth_block(comp, max_comp, lit, bad_off[k], 24, 100);
            snprintf(lbl, sizeof(lbl), "bad_offset%zu_after%zu", bad_off[k], lit);
            if (!sweep_case(sw, lbl, comp, n, lit + 24 + 100 + 64)) return 0;
        }
    }

    /* e. Final literal-only sequence: every non-zero match nibble is malformed */
    for (size_t lit = 0; lit <= 14; lit++) {
        for (size_t nib = 1; nib <= 15; nib++) {
            memset(comp, 'A', 1 + lit);
            comp[0] = (uint8_t)((lit << 4) | nib);
            snprintf(lbl, sizeof(lbl), "end_nibble%zu_lit%zu", nib, lit);
            if (!sweep_case(sw, lbl, comp, 1 + lit, 64)) return 0;
        }
    }
    return 1;
}

int main(int argc, char **argv) {
    g_seed = pb_parse_seed(argc, argv);
    pb_rng_t rng;
    pb_rng_init(&rng, g_seed);

    enum { MAX_RAW = 72000, MAX_COMP = 76000 };
    sweep_t sw;
    sw.src = pb_arena_new(MAX_COMP);
    sw.dst = pb_arena_new(MAX_RAW);
    sw.ref = (uint8_t *)malloc(MAX_RAW);
    uint8_t *comp = (uint8_t *)malloc(MAX_COMP);
    int ok = 1;

    /* 1. Empty, RLE/overlap, extended 255 chains, high-bit offsets (32768..65535), malformed */
    uint8_t empty[1] = {0};
    uint8_t rle1[] = {0x1F, 'X', 0x01, 0x00, 0x00, 0x10, '!'};
    uint8_t rle3[] = {0x3F, 'A', 'B', 'C', 0x03, 0x00, 251, 0x00};
    uint8_t trunc_lit_255[]   = {0xF0, 255, 255};
    uint8_t trunc_match_255[] = {0x4F, 'A', 'B', 'C', 'D', 0x04, 0x00, 255, 255};
    uint8_t bad_zero_off[]    = {0x10, 'A', 0x00, 0x00};
    uint8_t bad_oob_off[]     = {0x10, 'A', 0x05, 0x00};
    uint8_t bad_trunc_off[]   = {0x10, 'A', 0x01};
    uint8_t bad_trunc_lit[]   = {0x50, 'A', 'B'};
    uint8_t bad_end_match[]   = {0x14, 'A'};

    ok = ok && sweep_case(&sw, "empty", empty, 0, 0);
    ok = ok && sweep_case(&sw, "overlap_off1_exact", rle1, sizeof(rle1), 21);
    ok = ok && sweep_case(&sw, "overlap_off1_tight_err", rle1, sizeof(rle1), 20);
    ok = ok && sweep_case(&sw, "overlap_off3_270", rle3, sizeof(rle3), 273);
    ok = ok && check_synth(&sw, comp, MAX_COMP, "ext_lit15_ml19",     15,    15,  19,   0);
    ok = ok && check_synth(&sw, comp, MAX_COMP, "ext_lit270_ml274",  270,    64, 274,   5);
    ok = ok && check_synth(&sw, comp, MAX_COMP, "ext_lit542_ml560",  542,    80, 560,  17);
    ok = ok && check_synth(&sw, comp, MAX_COMP, "ext_off7_ml560",     19,     7, 560,   3);
    ok = ok && check_synth(&sw, comp, MAX_COMP, "ext_tail_lit542",    32,    16,  24, 542);
    ok = ok && check_synth(&sw, comp, MAX_COMP, "high_off_32768",  32768, 32768,  96,  17);
    ok = ok && check_synth(&sw, comp, MAX_COMP, "high_off_32769",  32800, 32769, 275,   5);
    ok = ok && check_synth(&sw, comp, MAX_COMP, "high_off_65534",  65536, 65534, 131,   1);
    ok = ok && check_synth(&sw, comp, MAX_COMP, "high_off_65535",  65535, 65535, 520,   0);
    ok = ok && sweep_case(&sw, "trunc_lit_255_chain", trunc_lit_255, sizeof(trunc_lit_255), 1024);
    ok = ok && sweep_case(&sw, "trunc_match_255_chain", trunc_match_255, sizeof(trunc_match_255), 1024);
    ok = ok && sweep_case(&sw, "bad_zero_off", bad_zero_off, sizeof(bad_zero_off), 32);
    ok = ok && sweep_case(&sw, "bad_oob_off", bad_oob_off, sizeof(bad_oob_off), 32);
    ok = ok && sweep_case(&sw, "bad_trunc_off", bad_trunc_off, sizeof(bad_trunc_off), 32);
    ok = ok && sweep_case(&sw, "bad_trunc_lit", bad_trunc_lit, sizeof(bad_trunc_lit), 32);
    ok = ok && sweep_case(&sw, "bad_end_match", bad_end_match, sizeof(bad_end_match), 32);

    /* 2. Deterministic structured sweeps */
    ok = ok && check_structured(&sw, &rng, comp, MAX_COMP);

    /* 3. Statelessness check */
    if (ok) {
        uint8_t raw[1024], cbuf[1500], out[1024], ref[1024];
        for (int r = 0; r < 3 && ok; r++) {
            uint64_t cseed = pb_rng_next(&rng);
            pb_lz4_build_corpus(&cseed, raw, sizeof(raw));
            size_t clen = pb_lz4_block_encode_ref(raw, sizeof(raw), cbuf, sizeof(cbuf));
            size_t r1 = pb_lz4_block_decode_ref(cbuf, clen, ref, sizeof(ref));
            size_t r2 = pb_lz4_block_decode(cbuf, clen, out, sizeof(out));
            if (r1 != r2 || r1 != sizeof(raw) || memcmp(ref, out, sizeof(raw)) != 0) {
                fprintf(stderr, "FAIL [stateless_round_%d] (seed=0x%016llx)\n",
                        r, (unsigned long long)g_seed);
                ok = 0;
            }
        }
    }

    free(comp);
    free(sw.ref);
    pb_arena_free(&sw.src);
    pb_arena_free(&sw.dst);
    if (!ok) return 1;
    printf("{\"verified\": true, \"problem\": \"lz4_block_decode\", \"seed\": \"0x%016llx\", \"checks\": \"all_passed\"}\n",
           (unsigned long long)g_seed);
    return 0;
}
