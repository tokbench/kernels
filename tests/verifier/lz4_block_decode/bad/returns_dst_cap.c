#include "tokbench_abi.h"
#include <string.h>

size_t pb_lz4_block_decode(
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

        if (ip == src_len) {
            return ((token & 0x0Fu) == 0) ? dst_cap : PB_LZ4_ERR;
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
