#ifndef PB_LZ4_REFERENCE_H
#define PB_LZ4_REFERENCE_H

#include "peakbench_abi.h"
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

#endif /* PB_LZ4_REFERENCE_H */
