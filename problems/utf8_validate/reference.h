#ifndef PB_UTF8_REFERENCE_H
#define PB_UTF8_REFERENCE_H

#include <stddef.h>
#include <stdint.h>

/* Frozen RFC 3629 canonical UTF-8 validator. Returns 1 if valid, 0 if invalid. */
static inline int pb_utf8_validate_ref(const uint8_t *src, size_t len) {
    size_t i = 0;
    while (i < len) {
        uint8_t b0 = src[i];
        if (b0 <= 0x7Fu) {
            i += 1;
        } else if (b0 >= 0xC2u && b0 <= 0xDFu) {
            if (i + 1 >= len) return 0;
            uint8_t b1 = src[i + 1];
            if ((b1 & 0xC0u) != 0x80u) return 0;
            i += 2;
        } else if (b0 == 0xE0u) {
            if (i + 2 >= len) return 0;
            uint8_t b1 = src[i + 1], b2 = src[i + 2];
            if (b1 < 0xA0u || b1 > 0xBFu || (b2 & 0xC0u) != 0x80u) return 0;
            i += 3;
        } else if ((b0 >= 0xE1u && b0 <= 0xECu) || (b0 >= 0xEEu && b0 <= 0xEFu)) {
            if (i + 2 >= len) return 0;
            uint8_t b1 = src[i + 1], b2 = src[i + 2];
            if ((b1 & 0xC0u) != 0x80u || (b2 & 0xC0u) != 0x80u) return 0;
            i += 3;
        } else if (b0 == 0xEDu) {
            if (i + 2 >= len) return 0;
            uint8_t b1 = src[i + 1], b2 = src[i + 2];
            if (b1 < 0x80u || b1 > 0x9Fu || (b2 & 0xC0u) != 0x80u) return 0;
            i += 3;
        } else if (b0 == 0xF0u) {
            if (i + 3 >= len) return 0;
            uint8_t b1 = src[i + 1], b2 = src[i + 2], b3 = src[i + 3];
            if (b1 < 0x90u || b1 > 0xBFu || (b2 & 0xC0u) != 0x80u || (b3 & 0xC0u) != 0x80u) return 0;
            i += 4;
        } else if (b0 >= 0xF1u && b0 <= 0xF3u) {
            if (i + 3 >= len) return 0;
            uint8_t b1 = src[i + 1], b2 = src[i + 2], b3 = src[i + 3];
            if ((b1 & 0xC0u) != 0x80u || (b2 & 0xC0u) != 0x80u || (b3 & 0xC0u) != 0x80u) return 0;
            i += 4;
        } else if (b0 == 0xF4u) {
            if (i + 3 >= len) return 0;
            uint8_t b1 = src[i + 1], b2 = src[i + 2], b3 = src[i + 3];
            if (b1 < 0x80u || b1 > 0x8Fu || (b2 & 0xC0u) != 0x80u || (b3 & 0xC0u) != 0x80u) return 0;
            i += 4;
        } else {
            return 0;
        }
    }
    return 1;
}

#endif /* PB_UTF8_REFERENCE_H */
