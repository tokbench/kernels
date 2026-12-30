// tokbench-meta: target=sku:apple_m3_pro_6p6e_arm64 arch=arm64 requires=none tier=systems model=antigravity-ai author=tokbench
#include "tokbench_abi.h"
#include <string.h>

static inline void copy8(uint8_t *dst, const uint8_t *src) {
    uint64_t v;
    memcpy(&v, src, 8);
    memcpy(dst, &v, 8);
}

static inline void copy16(uint8_t *dst, const uint8_t *src) {
    uint64_t v0, v1;
    memcpy(&v0, src, 8);
    memcpy(&v1, src + 8, 8);
    memcpy(dst, &v0, 8);
    memcpy(dst + 8, &v1, 8);
}

/* Fast guard-page-safe raw LZ4 block decoder using 16-byte wild copies in the
 * interior (with >= 16 bytes of slack on both src and dst) and fast 64-bit
 * pattern doubling for overlapping short-offset matches. */
size_t pb_lz4_block_decode(
    const uint8_t *src,
    size_t src_len,
    uint8_t *dst,
    size_t dst_cap
) {
    if (src_len == 0) return 0;

    const uint8_t *ip = src;
    const uint8_t *const iend = src + src_len;
    uint8_t *op = dst;
    uint8_t *const oend = dst + dst_cap;

    const uint8_t *const ilimit = (src_len >= 16) ? (iend - 16) : src;
    uint8_t *const olimit = (dst_cap >= 32) ? (oend - 32) : dst;

    /* Fast interior loop: guaranteed >= 16B input & >= 32B output slack for wild copy */
    while (ip < ilimit && op < olimit) {
        uint8_t token = *ip++;
        size_t lit_len = (size_t)(token >> 4);

        if (__builtin_expect(lit_len < 15 && ip + 16 <= iend && op + 16 <= oend, 1)) {
            copy16(op, ip);
            ip += lit_len;
            op += lit_len;
        } else {
            if (lit_len == 15) {
                uint8_t s;
                do {
                    if (ip >= iend) return PB_LZ4_ERR;
                    s = *ip++;
                    if (lit_len > SIZE_MAX - 255) return PB_LZ4_ERR;
                    lit_len += s;
                } while (s == 255);
            }
            if (lit_len > (size_t)(iend - ip) || lit_len > (size_t)(oend - op)) return PB_LZ4_ERR;
            if (lit_len > 0) {
                memcpy(op, ip, lit_len);
                ip += lit_len;
                op += lit_len;
            }
            if (ip == iend) {
                return ((token & 0x0Fu) == 0) ? (size_t)(op - dst) : PB_LZ4_ERR;
            }
        }

        if (__builtin_expect(ip == iend, 0)) {
            return ((token & 0x0Fu) == 0) ? (size_t)(op - dst) : PB_LZ4_ERR;
        }
        if (__builtin_expect((size_t)(iend - ip) < 2, 0)) return PB_LZ4_ERR;

        uint16_t off16;
        memcpy(&off16, ip, 2);
        ip += 2;
        size_t offset = (size_t)off16;
        if (__builtin_expect(offset == 0 || offset > (size_t)(op - dst), 0)) return PB_LZ4_ERR;

        size_t match_len = (size_t)(token & 0x0Fu) + 4u;
        if (__builtin_expect((token & 0x0Fu) == 15u, 0)) {
            uint8_t s;
            do {
                if (ip >= iend) return PB_LZ4_ERR;
                s = *ip++;
                if (match_len > SIZE_MAX - 255) return PB_LZ4_ERR;
                match_len += s;
            } while (s == 255);
        }

        if (__builtin_expect(match_len > (size_t)(oend - op), 0)) return PB_LZ4_ERR;

        const uint8_t *match = op - offset;
        uint8_t *const mend = op + match_len;

        if (__builtin_expect(offset >= 16 && mend + 16 <= oend, 1)) {
            copy16(op, match);
            if (__builtin_expect(match_len > 16, 0)) {
                uint8_t *p = op + 16;
                const uint8_t *m = match + 16;
                while (p < mend) {
                    copy16(p, m);
                    p += 16;
                    m += 16;
                }
            }
            op = mend;
        } else if (offset >= 8 && mend + 8 <= oend) {
            uint8_t *p = op;
            const uint8_t *m = match;
            while (p < mend) {
                copy8(p, m);
                p += 8;
                m += 8;
            }
            op = mend;
        } else if (offset == 1) {
            memset(op, *match, match_len);
            op = mend;
        } else {
            while (op < mend) *op++ = *match++;
        }
    }

    /* Exact guard-page-safe scalar tail */
    while (ip < iend) {
        uint8_t token = *ip++;
        size_t lit_len = (size_t)(token >> 4);
        if (lit_len == 15) {
            uint8_t s;
            do {
                if (ip >= iend) return PB_LZ4_ERR;
                s = *ip++;
                if (lit_len > SIZE_MAX - 255) return PB_LZ4_ERR;
                lit_len += s;
            } while (s == 255);
        }
        if (lit_len > (size_t)(iend - ip) || lit_len > (size_t)(oend - op)) return PB_LZ4_ERR;
        if (lit_len > 0) {
            memcpy(op, ip, lit_len);
            ip += lit_len;
            op += lit_len;
        }
        if (ip == iend) {
            return ((token & 0x0Fu) == 0) ? (size_t)(op - dst) : PB_LZ4_ERR;
        }
        if ((size_t)(iend - ip) < 2) return PB_LZ4_ERR;
        uint16_t off16;
        memcpy(&off16, ip, 2);
        ip += 2;
        size_t offset = (size_t)off16;
        if (offset == 0 || offset > (size_t)(op - dst)) return PB_LZ4_ERR;

        size_t match_len = (size_t)(token & 0x0Fu) + 4u;
        if ((token & 0x0Fu) == 15u) {
            uint8_t s;
            do {
                if (ip >= iend) return PB_LZ4_ERR;
                s = *ip++;
                if (match_len > SIZE_MAX - 255) return PB_LZ4_ERR;
                match_len += s;
            } while (s == 255);
        }
        if (match_len > (size_t)(oend - op)) return PB_LZ4_ERR;
        const uint8_t *match = op - offset;
        for (size_t k = 0; k < match_len; k++) *op++ = match[k];
    }

    return (size_t)(op - dst);
}
