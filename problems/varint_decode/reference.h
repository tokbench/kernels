#ifndef PB_VARINT_REFERENCE_H
#define PB_VARINT_REFERENCE_H

#include <stddef.h>
#include <stdint.h>

static inline size_t pb_varint_encode_one(uint64_t v, uint8_t *out) {
    size_t n = 0;
    while (v >= 0x80ULL) {
        out[n++] = (uint8_t)((v & 0x7FULL) | 0x80ULL);
        v >>= 7;
    }
    out[n++] = (uint8_t)v;
    return n;
}

static inline size_t pb_varint_decode_ref(
    const uint8_t *src,
    size_t src_len,
    uint64_t *dst,
    size_t count
) {
    if (count == 0) return 0;
    size_t pos = 0;
    for (size_t i = 0; i < count; i++) {
        uint64_t val = 0;
        unsigned shift = 0;
        while (1) {
            if (pos >= src_len) return 0;
            uint8_t b = src[pos++];
            if (shift == 63) {
                if (b > 1u) return 0;
                val |= ((uint64_t)b) << 63;
                break;
            }
            val |= ((uint64_t)(b & 0x7Fu)) << shift;
            if ((b & 0x80u) == 0) break;
            shift += 7;
        }
        dst[i] = val;
    }
    return pos;
}

#endif /* PB_VARINT_REFERENCE_H */
