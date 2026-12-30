#ifndef PB_LZ4_REFERENCE_H
#define PB_LZ4_REFERENCE_H

#include "tokbench_abi.h"
#include <stddef.h>
#include <stdint.h>
#include <string.h>

/* Frozen canonical raw LZ4 block decoder. Returns decompressed bytes or PB_LZ4_ERR. */
static inline size_t pb_lz4_block_decode_ref(
    const uint8_t *src,
    size_t src_len,
    uint8_t *dst,
    size_t dst_cap
) {
    if (src_len == 0) return 0;
    size_t ip = 0, op = 0;

    while (ip < src_len) {
        uint8_t token = src[ip++];
        size_t lit_len = (size_t)(token >> 4);
        if (lit_len == 15) {
            uint8_t s;
            do {
                if (ip >= src_len) return PB_LZ4_ERR;
                s = src[ip++];
                if (lit_len > SIZE_MAX - 255) return PB_LZ4_ERR;
                lit_len += s;
            } while (s == 255);
        }

        if (lit_len > src_len - ip || lit_len > dst_cap - op) return PB_LZ4_ERR;
        if (lit_len > 0) {
            memcpy(dst + op, src + ip, lit_len);
            ip += lit_len;
            op += lit_len;
        }

        /* End of block: last sequence has no offset/match part; match nibble must be 0 */
        if (ip == src_len) {
            return ((token & 0x0Fu) == 0) ? op : PB_LZ4_ERR;
        }

        if (src_len - ip < 2) return PB_LZ4_ERR;
        size_t offset = (size_t)src[ip] | ((size_t)src[ip + 1] << 8);
        ip += 2;
        if (offset == 0 || offset > op) return PB_LZ4_ERR;

        size_t match_len = (size_t)(token & 0x0Fu) + 4u;
        if ((token & 0x0Fu) == 15u) {
            uint8_t s;
            do {
                if (ip >= src_len) return PB_LZ4_ERR;
                s = src[ip++];
                if (match_len > SIZE_MAX - 255) return PB_LZ4_ERR;
                match_len += s;
            } while (s == 255);
        }

        if (match_len > dst_cap - op) return PB_LZ4_ERR;
        size_t match_pos = op - offset;
        for (size_t k = 0; k < match_len; k++) {
            dst[op++] = dst[match_pos + k];
        }
    }
    return op;
}

/* Simple deterministic raw LZ4 block compressor for test/benchmark corpus generation. */
static inline size_t pb_lz4_emit_len(uint8_t *out, size_t len) {
    size_t n = 0;
    while (len >= 255) {
        out[n++] = 255;
        len -= 255;
    }
    out[n++] = (uint8_t)len;
    return n;
}

static inline size_t pb_lz4_block_encode_ref(
    const uint8_t *src,
    size_t src_len,
    uint8_t *dst,
    size_t dst_cap
) {
    if (src_len == 0) return 0;
    int32_t htab[4096];
    for (int i = 0; i < 4096; i++) htab[i] = -1;

    size_t ip = 0, anchor = 0, op = 0;
    const size_t mflimit = (src_len >= 12) ? (src_len - 12) : 0;

    while (ip < mflimit) {
        uint32_t v;
        memcpy(&v, src + ip, 4);
        uint32_t h = ((v * 2654435761u) >> 20) & 4095u;
        int32_t ref_i = htab[h];
        htab[h] = (int32_t)ip;

        if (ref_i >= 0 && (ip - (size_t)ref_i) >= 1 && (ip - (size_t)ref_i) <= 65535u) {
            uint32_t rv;
            memcpy(&rv, src + ref_i, 4);
            if (rv == v) {
                size_t match_len = 4;
                while (ip + match_len < src_len - 5 && src[ref_i + match_len] == src[ip + match_len]) {
                    match_len++;
                }
                size_t lit_len = ip - anchor;
                size_t ml_code = match_len - 4;
                if (op + 16 + lit_len + (lit_len / 255) + (ml_code / 255) >= dst_cap) return 0;

                uint8_t tok = (uint8_t)(((lit_len >= 15 ? 15 : lit_len) << 4) | (ml_code >= 15 ? 15 : ml_code));
                dst[op++] = tok;
                if (lit_len >= 15) op += pb_lz4_emit_len(dst + op, lit_len - 15);
                if (lit_len > 0) { memcpy(dst + op, src + anchor, lit_len); op += lit_len; }

                uint16_t off = (uint16_t)(ip - (size_t)ref_i);
                dst[op++] = (uint8_t)(off & 0xFFu);
                dst[op++] = (uint8_t)(off >> 8);
                if (ml_code >= 15) op += pb_lz4_emit_len(dst + op, ml_code - 15);

                ip += match_len;
                anchor = ip;
                continue;
            }
        }
        ip++;
    }

    /* Final literal run (no match part -> lower nibble 0) */
    size_t last_lit = src_len - anchor;
    if (op + 8 + last_lit + (last_lit / 255) >= dst_cap) return 0;
    dst[op++] = (uint8_t)((last_lit >= 15 ? 15 : last_lit) << 4);
    if (last_lit >= 15) op += pb_lz4_emit_len(dst + op, last_lit - 15);
    if (last_lit > 0) { memcpy(dst + op, src + anchor, last_lit); op += last_lit; }
    return op;
}

/* Multi-regime realistic ~2 MiB LZ4 benchmark corpus generator shared by
 * bench.c and core/race_runner.c. Exercises all real-world regimes instead of
 * overfitting to a single fixed-width template:
 *   - Medium matches (17..64 B) with varied telemetry/JSON fields
 *   - Short matches (4..16 B) & short literals (1..14 B) in SQL/code snippets
 *   - Short-offset overlapping runs (offset = 1, 2, 3, 4, 6, 8, 12, 16..48)
 *   - Extended literal runs (15..72 B) with base64/hex payload entropy
 *   - Long template matches (65..180 B) */
static inline void pb_lz4_build_corpus(
    uint64_t *rng_state,
    uint8_t *buf,
    size_t len
) {
    static const char *const json_keys[] = {
        "{\"event\":\"burst_sample\",\"sku\":\"",
        "\",\"problem\":\"q4_gemv\",\"tier\":\"systems\",\"p50_ns\":",
        ",\"cv_pct\":4.21,\"isa\":[\"AdvSIMD\",\"AVX2\"],\"v\":\"V4\"}\n",
        "{\"event\":\"ab_vote\",\"ratio\":1.142,\"pairs\":24,\"ok\":true,\"node\":\"",
        "2026-12-30T14:00:00Z INFO tokbench::race status=promoted cid=",
        "{\"payload\":\"00000000\",\"hash\":\"",
    };
    static const char *const code_toks[] = {
        "SELECT id,ts,val FROM metrics WHERE ",
        "host_id=", " AND cpu_sku='", "' ORDER BY ts DESC LIMIT ",
        "uint64_t acc = ", "; for (size_t i = 0; i < n; i++) ",
        "memcpy(dst, src, len); ", "return pb_status_ok;\n",
    };
    static const char *const long_tpls[] = {
        "{\"event\":\"burst_sample\",\"sku\":\"apple_m3_pro_6p6e_arm64\",\"problem\":\"q4_gemv\",\"tier\":\"systems\",\"verified\":\"V4\",\"ok\":true}\n",
        "2026-12-30T14:00:00Z INFO tokbench::race champion=apple_m3_pro_neon_sdot4 challenger=rev3 pairs=24 ci95_low=1.12 status=promoted\n",
    };
    static const char b64[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

    uint64_t st = *rng_state ? *rng_state : 0x50425F4C5A343031ULL;
    size_t pos = 0;
    uint32_t seq = 1000u;

    while (pos < len) {
        /* Inline SplitMix64 step so reference.h stays header-standalone */
        uint64_t z = (st += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        uint32_t r = (uint32_t)((z ^ (z >> 31)) >> 32);
        uint32_t regime = r % 100u;

        if (regime < 32u) {
            /* Regime 0: Variable JSON/log telemetry (medium 17..64B matches + variable literals) */
            const char *k = json_keys[(r >> 7) % 6u];
            size_t kl = strlen(k);
            size_t take = (pos + kl <= len) ? kl : (len - pos);
            memcpy(buf + pos, k, take);
            pos += take;
            /* Emit 4..18 varied chars to break matches into 17..64B segments */
            size_t vlen = 4u + (size_t)((r >> 12) % 15u);
            if (vlen > len - pos) vlen = len - pos;
            for (size_t j = 0; j < vlen; j++) {
                uint32_t x = (r ^ (uint32_t)(seq + j * 13u));
                buf[pos++] = (uint8_t)b64[x & 63u];
            }
            seq += 7u;
        } else if (regime < 58u) {
            /* Regime 1: Short SQL/code tokens (4..32B matches + short literals) */
            const char *t = code_toks[(r >> 7) % 8u];
            size_t tl = strlen(t);
            size_t take = (pos + tl <= len) ? tl : (len - pos);
            memcpy(buf + pos, t, take);
            pos += take;
            if (pos + 6 <= len) {
                uint32_t num = seq + ((r >> 16) % 997u);
                buf[pos++] = (uint8_t)('0' + (num / 1000u) % 10u);
                buf[pos++] = (uint8_t)('0' + (num / 100u) % 10u);
                buf[pos++] = (uint8_t)('0' + (num / 10u) % 10u);
                buf[pos++] = (uint8_t)('0' + num % 10u);
                buf[pos++] = (uint8_t)((r & 1u) ? ',' : ';');
                seq += 5u;
            }
        } else if (regime < 76u) {
            /* Regime 2: Short-offset overlapping runs (offset = 1, 2, 3, 4, 6, 8, 12, 20, 36) */
            static const size_t pat_lens[9] = {1, 2, 3, 4, 6, 8, 12, 20, 36};
            size_t plen = pat_lens[(r >> 7) % 9u];
            size_t reps = 3u + (size_t)((r >> 13) % 7u);
            size_t total = plen * reps;
            if (total > 120u) total = 120u;
            if (total > len - pos) total = len - pos;
            if (total >= plen) {
                for (size_t j = 0; j < plen; j++) {
                    buf[pos + j] = (plen == 1)
                        ? (uint8_t)(((r >> 16) & 1u) ? ' ' : '0')
                        : (uint8_t)b64[((r >> 16) + j * 11u + seq) & 63u];
                }
                for (size_t j = plen; j < total; j++) {
                    buf[pos + j] = buf[pos + j - plen];
                }
                pos += total;
                seq += 3u;
            }
        } else if (regime < 88u) {
            /* Regime 3: High-entropy extended literal run (16..68B, exercises lit_len >= 15) */
            size_t elen = 16u + (size_t)((r >> 8) % 53u);
            if (elen > len - pos) elen = len - pos;
            for (size_t j = 0; j < elen; j++) {
                uint64_t ez = (st += 0x9E3779B97F4A7C15ULL);
                ez = (ez ^ (ez >> 30)) * 0xBF58476D1CE4E5B9ULL;
                buf[pos++] = (uint8_t)b64[(ez >> 32) & 63u];
            }
        } else {
            /* Regime 4: Long repeated structured templates (65..180B matches) */
            const char *t = long_tpls[(r >> 7) & 1u];
            size_t tl = strlen(t);
            size_t take = (pos + tl <= len) ? tl : (len - pos);
            memcpy(buf + pos, t, take);
            pos += take;
        }
    }
    *rng_state = st;
}

#endif /* PB_LZ4_REFERENCE_H */
