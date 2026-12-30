#include "peakbench_abi.h"
#include "verifier_common.h"
#include "reference.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int check_raw(
    const char *label,
    const uint8_t *comp, size_t comp_len,
    size_t dst_cap
) {
    pb_guarded_buf_t g_src = pb_alloc_guarded(comp_len > 0 ? comp_len : 1, 1);
    pb_guarded_buf_t g_dst = pb_alloc_guarded(dst_cap > 0 ? dst_cap : 1, 1);
    if (comp_len > 0) memcpy(g_src.ptr, comp, comp_len);

    uint8_t *ref_dst = (uint8_t *)malloc(dst_cap > 0 ? dst_cap : 1);
    size_t ref_ret = pb_lz4_block_decode_ref(comp, comp_len, ref_dst, dst_cap);
    size_t got_ret = pb_lz4_block_decode((const uint8_t *)g_src.ptr, comp_len,
                                         (uint8_t *)g_dst.ptr, dst_cap);

    int ok = 1;
    if (got_ret != ref_ret) {
        fprintf(stderr, "FAIL [%s]: ret mismatch got=%zu ref=%zu (comp=%zu cap=%zu)\n",
                label, got_ret, ref_ret, comp_len, dst_cap);
        ok = 0;
    } else if (ref_ret != PB_LZ4_ERR && ref_ret > 0) {
        if (memcmp(g_dst.ptr, ref_dst, ref_ret) != 0) {
            fprintf(stderr, "FAIL [%s]: output byte mismatch (len=%zu)\n", label, ref_ret);
            ok = 0;
        }
    }

    free(ref_dst);
    pb_free_guarded(&g_src);
    pb_free_guarded(&g_dst);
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

    /* Hand-crafted overlapping short-offset tests (offset = 1, 2, 3, 4, 7) + extended length */
    {
        /* offset=1 RLE: lit "X", match offset=1 len=19 (token=0x1F, off=1,0, ext=0), final lit "!" */
        uint8_t rle1[] = {0x1F, 'X', 0x01, 0x00, 0x00, 0x10, '!'};
        if (!check_raw("overlap_off1_exact", rle1, sizeof(rle1), 21)) return 1;
        if (!check_raw("overlap_off1_tight_err", rle1, sizeof(rle1), 20)) return 1;

        /* offset=3 pattern: lit "ABC", match offset=3 len=270 (token=0x3F, off=3,0, ext=251), final lit "" */
        uint8_t rle3[] = {0x3F, 'A', 'B', 'C', 0x03, 0x00, 251, 0x00};
        if (!check_raw("overlap_off3_270", rle3, sizeof(rle3), 273)) return 1;

        /* Malformed cases right against guard page */
        uint8_t bad_zero_off[] = {0x10, 'A', 0x00, 0x00}; /* offset=0 invalid (actually token=0x10 with extra bytes -> off=0!) */
        uint8_t bad_oob_off[]  = {0x10, 'A', 0x05, 0x00}; /* offset 5 > op 1 */
        uint8_t bad_trunc_off[]= {0x10, 'A', 0x01};       /* 1-byte truncated offset */
        uint8_t bad_trunc_lit[]= {0x50, 'A', 'B'};        /* lit_len=5 but only 2 bytes */
        uint8_t bad_end_match[]= {0x14, 'A'};             /* end of block with non-zero match nibble */
        if (!check_raw("bad_zero_off", bad_zero_off, sizeof(bad_zero_off), 32)) return 1;
        if (!check_raw("bad_oob_off", bad_oob_off, sizeof(bad_oob_off), 32)) return 1;
        if (!check_raw("bad_trunc_off", bad_trunc_off, sizeof(bad_trunc_off), 32)) return 1;
        if (!check_raw("bad_trunc_lit", bad_trunc_lit, sizeof(bad_trunc_lit), 32)) return 1;
        if (!check_raw("bad_end_match", bad_end_match, sizeof(bad_end_match), 32)) return 1;
    }

    /* Blind runtime-seeded corpora across prime sizes */
    const size_t sizes[] = {1, 5, 16, 17, 63, 64, 65, 257, 1009, 8191, 32771};
    for (size_t s = 0; s < sizeof(sizes) / sizeof(sizes[0]); s++) {
        size_t len = sizes[s];
        uint8_t *raw = (uint8_t *)malloc(len);
        size_t comp_cap = len + (len / 16) + 128;
        uint8_t *comp = (uint8_t *)malloc(comp_cap);

        gen_json_like(&rng, raw, len);
        size_t clen = pb_lz4_block_encode_ref(raw, len, comp, comp_cap);
        if (clen == 0) { fprintf(stderr, "INTERNAL: encoder failed\n"); return 1; }

        char name[64];
        snprintf(name, sizeof(name), "rand_json_%zu", len);
        if (!check_raw(name, comp, clen, len)) { free(raw); free(comp); return 1; }
        /* Capacity 1 byte too small -> must fail cleanly without touching guard page */
        if (len > 1 && !check_raw("rand_cap_minus1", comp, clen, len - 1)) { free(raw); free(comp); return 1; }
        /* Truncated compressed stream -> must fail cleanly without over-reading guard page */
        if (clen > 2 && !check_raw("rand_trunc_comp", comp, clen - 1, len)) { free(raw); free(comp); return 1; }

        free(raw);
        free(comp);
    }

    /* Statelessness check */
    {
        uint8_t raw[1024], comp[1500], out[1024], ref[1024];
        for (int r = 0; r < 3; r++) {
            gen_json_like(&rng, raw, sizeof(raw));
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
