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

static inline size_t pb_utf8_encode_cp(uint32_t cp, uint8_t *out) {
    if (cp <= 0x7Fu) {
        out[0] = (uint8_t)cp;
        return 1;
    }
    if (cp <= 0x7FFu) {
        out[0] = (uint8_t)(0xC0u | (cp >> 6));
        out[1] = (uint8_t)(0x80u | (cp & 0x3Fu));
        return 2;
    }
    if (cp <= 0xFFFFu) {
        out[0] = (uint8_t)(0xE0u | (cp >> 12));
        out[1] = (uint8_t)(0x80u | ((cp >> 6) & 0x3Fu));
        out[2] = (uint8_t)(0x80u | (cp & 0x3Fu));
        return 3;
    }
    out[0] = (uint8_t)(0xF0u | (cp >> 18));
    out[1] = (uint8_t)(0x80u | ((cp >> 12) & 0x3Fu));
    out[2] = (uint8_t)(0x80u | ((cp >> 6) & 0x3Fu));
    out[3] = (uint8_t)(0x80u | (cp & 0x3Fu));
    return 4;
}

/* Realistic chunked multilingual UTF-8 document generator shared by bench.c
 * and core/race_runner.c. Produces coherent runs (pure ASCII JSON/code blocks,
 * 2-byte Latin/Cyrillic phrases, 3-byte Korean Hangul phrases, and dense mixed
 * + 4-byte Emoji spans) so ASCII fast-paths and multibyte SIMD state machines
 * are both exercised realistically (~60% ASCII, ~15% 2B, ~20% 3B, ~5% 4B by
 * codepoint share, with multi-64B ASCII runs). */
static inline size_t pb_utf8_build_corpus(
    uint64_t *rng_state,
    uint8_t *buf,
    size_t max_len
) {
    uint64_t st = *rng_state ? *rng_state : 0x50425F5554463831ULL;
    size_t pos = 0;

    while (pos + 4u <= max_len) {
        uint64_t z = (st += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        uint32_t r = (uint32_t)((z ^ (z >> 31)) >> 32);
        uint32_t regime = r % 100u;

        if (regime < 48u) {
            /* Pure ASCII run: 64..224 bytes (JSON keys, URLs, logs, English prose) */
            size_t run = 64u + (size_t)((r >> 7) % 161u);
            if (run > max_len - pos) run = max_len - pos;
            for (size_t i = 0; i < run; i++) {
                uint64_t ez = (st += 0x9E3779B97F4A7C15ULL);
                ez = (ez ^ (ez >> 30)) * 0xBF58476D1CE4E5B9ULL;
                buf[pos++] = (uint8_t)(32u + ((uint32_t)(ez >> 32) % 95u));
            }
        } else if (regime < 68u) {
            /* 2-byte Latin/Cyrillic phrase with ASCII spaces: 32..96 bytes */
            size_t target = pos + 32u + (size_t)((r >> 7) % 65u);
            if (target > max_len) target = max_len;
            while (pos + 2u <= target) {
                uint64_t ez = (st += 0x9E3779B97F4A7C15ULL);
                ez = (ez ^ (ez >> 30)) * 0xBF58476D1CE4E5B9ULL;
                uint32_t x = (uint32_t)(ez >> 32);
                uint32_t cp = ((x & 7u) == 0u) ? ' ' : (0x00C0u + (x % 0x0400u));
                pos += pb_utf8_encode_cp(cp, buf + pos);
            }
        } else if (regime < 90u) {
            /* 3-byte Korean Hangul run with occasional ASCII spaces: 36..120 bytes */
            size_t target = pos + 36u + (size_t)((r >> 7) % 85u);
            if (target > max_len) target = max_len;
            while (pos + 3u <= target) {
                uint64_t ez = (st += 0x9E3779B97F4A7C15ULL);
                ez = (ez ^ (ez >> 30)) * 0xBF58476D1CE4E5B9ULL;
                uint32_t x = (uint32_t)(ez >> 32);
                uint32_t cp = ((x & 7u) == 0u) ? ' ' : (0xAC00u + (x % (0xD7A3u - 0xAC00u)));
                pos += pb_utf8_encode_cp(cp, buf + pos);
            }
        } else {
            /* Dense mixed + 4-byte Emoji span: 24..72 bytes */
            size_t target = pos + 24u + (size_t)((r >> 7) % 49u);
            if (target > max_len) target = max_len;
            while (pos + 4u <= target) {
                uint64_t ez = (st += 0x9E3779B97F4A7C15ULL);
                ez = (ez ^ (ez >> 30)) * 0xBF58476D1CE4E5B9ULL;
                uint32_t x = (uint32_t)(ez >> 32);
                uint32_t p = x % 100u;
                uint32_t cp = (p < 30u) ? (32u + (x % 95u))
                            : (p < 50u) ? (0x00C0u + (x % 0x0400u))
                            : (p < 70u) ? (0xAC00u + (x % (0xD7A3u - 0xAC00u)))
                            : (0x1F300u + (x % 0x34Fu));
                pos += pb_utf8_encode_cp(cp, buf + pos);
            }
        }
    }
    while (pos < max_len) buf[pos++] = 'a';
    *rng_state = st;
    return pos;
}

#endif /* PB_UTF8_REFERENCE_H */
