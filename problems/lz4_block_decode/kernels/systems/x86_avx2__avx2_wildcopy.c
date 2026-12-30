// tokbench-meta: target=isa:x86_avx2 arch=x86_64 requires=avx2 tier=systems model=gemini-3 author=tokbench
#include "tokbench_abi.h"
#include <string.h>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>

#if defined(__GNUC__) || defined(__clang__)
#define PB_AVX2_LZ4_ATTR __attribute__((target("avx2")))
#define PB_LIKELY_X86(x) __builtin_expect(!!(x), 1)
#define PB_UNLIKELY_X86(x) __builtin_expect(!!(x), 0)
#else
#define PB_AVX2_LZ4_ATTR
#define PB_LIKELY_X86(x) (x)
#define PB_UNLIKELY_X86(x) (x)
#endif

/* Guard-page-safe raw LZ4 block decoder tuned for x86_64 AVX2:
 * - 16B vmovdqu literal fast-path for short literals (<15B) and 32B AVX2 wildcopy for long literals
 * - 32B AVX2 / 16B SSE wildcopy for non-overlapping matches
 * - 32B AVX2 broadcast fill for short repeating patterns (offset = 1, 2, 4, 8)
 * - Exact scalar tail with zero reads past src+src_len or writes past dst+dst_cap. */
PB_AVX2_LZ4_ATTR size_t pb_lz4_block_decode(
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

    const uint8_t *const ilimit = (src_len >= 32) ? (iend - 32) : src;
    uint8_t *const olimit = (dst_cap >= 64) ? (oend - 64) : dst;

    while (ip < ilimit && op < olimit) {
        uint8_t token = *ip++;
        size_t lit_len = (size_t)(token >> 4);

        if (PB_LIKELY_X86(lit_len < 15)) {
            /* Interior invariant guarantees ip + 16 <= iend and op + 16 <= oend */
            _mm_storeu_si128((__m128i *)op, _mm_loadu_si128((const __m128i *)ip));
            ip += lit_len;
            op += lit_len;
        } else {
            uint8_t s;
            do {
                if (PB_UNLIKELY_X86(ip >= iend)) return PB_LZ4_ERR;
                s = *ip++;
                if (PB_UNLIKELY_X86(lit_len > SIZE_MAX - 255)) return PB_LZ4_ERR;
                lit_len += s;
            } while (s == 255);

            if (PB_UNLIKELY_X86(lit_len > (size_t)(iend - ip) || lit_len > (size_t)(oend - op))) {
                return PB_LZ4_ERR;
            }
            if (lit_len > 0) {
                if ((size_t)(iend - ip) >= lit_len + 32 && (size_t)(oend - op) >= lit_len + 32) {
                    const uint8_t *sp = ip;
                    uint8_t *dp = op;
                    uint8_t *const dend = op + lit_len;
                    while (dp < dend) {
                        _mm256_storeu_si256((__m256i *)dp, _mm256_loadu_si256((const __m256i *)sp));
                        sp += 32;
                        dp += 32;
                    }
                } else {
                    memcpy(op, ip, lit_len);
                }
                ip += lit_len;
                op += lit_len;
            }
            if (ip == iend) {
                return ((token & 0x0Fu) == 0) ? (size_t)(op - dst) : PB_LZ4_ERR;
            }
        }

        if (PB_UNLIKELY_X86(ip == iend)) {
            return ((token & 0x0Fu) == 0) ? (size_t)(op - dst) : PB_LZ4_ERR;
        }
        if (PB_UNLIKELY_X86((size_t)(iend - ip) < 2)) return PB_LZ4_ERR;

        uint16_t off16;
        memcpy(&off16, ip, 2);
        ip += 2;
        size_t offset = (size_t)off16;
        if (PB_UNLIKELY_X86(offset == 0 || offset > (size_t)(op - dst))) return PB_LZ4_ERR;

        size_t match_len = (size_t)(token & 0x0Fu) + 4u;
        if (PB_UNLIKELY_X86((token & 0x0Fu) == 15u)) {
            uint8_t s;
            do {
                if (PB_UNLIKELY_X86(ip >= iend)) return PB_LZ4_ERR;
                s = *ip++;
                if (PB_UNLIKELY_X86(match_len > SIZE_MAX - 255)) return PB_LZ4_ERR;
                match_len += s;
            } while (s == 255);
        }

        if (PB_UNLIKELY_X86(match_len > (size_t)(oend - op))) return PB_LZ4_ERR;

        const uint8_t *match = op - offset;
        uint8_t *const mend = op + match_len;

        if (PB_LIKELY_X86(offset >= 32 && (size_t)(oend - mend) >= 32)) {
            _mm256_storeu_si256((__m256i *)op, _mm256_loadu_si256((const __m256i *)match));
            if (PB_UNLIKELY_X86(match_len > 32)) {
                uint8_t *p = op + 32;
                const uint8_t *m = match + 32;
                while (p < mend) {
                    _mm256_storeu_si256((__m256i *)p, _mm256_loadu_si256((const __m256i *)m));
                    p += 32;
                    m += 32;
                }
            }
            op = mend;
        } else if (PB_LIKELY_X86(offset >= 16 && (size_t)(oend - mend) >= 16)) {
            uint8_t *p = op;
            const uint8_t *m = match;
            while (p < mend) {
                _mm_storeu_si128((__m128i *)p, _mm_loadu_si128((const __m128i *)m));
                p += 16;
                m += 16;
            }
            op = mend;
        } else if (offset == 1) {
            if ((size_t)(oend - mend) >= 32) {
                __m256i v = _mm256_set1_epi8((char)*match);
                uint8_t *p = op;
                while (p < mend) {
                    _mm256_storeu_si256((__m256i *)p, v);
                    p += 32;
                }
            } else {
                memset(op, *match, match_len);
            }
            op = mend;
        } else if (offset == 8 && (size_t)(oend - mend) >= 32) {
            long long pat8;
            memcpy(&pat8, match, 8);
            __m256i v = _mm256_set1_epi64x(pat8);
            uint8_t *p = op;
            while (p < mend) {
                _mm256_storeu_si256((__m256i *)p, v);
                p += 32;
            }
            op = mend;
        } else if (offset == 4 && (size_t)(oend - mend) >= 32) {
            int pat4;
            memcpy(&pat4, match, 4);
            __m256i v = _mm256_set1_epi32(pat4);
            uint8_t *p = op;
            while (p < mend) {
                _mm256_storeu_si256((__m256i *)p, v);
                p += 32;
            }
            op = mend;
        } else if (offset == 2 && (size_t)(oend - mend) >= 32) {
            short pat2;
            memcpy(&pat2, match, 2);
            __m256i v = _mm256_set1_epi16(pat2);
            uint8_t *p = op;
            while (p < mend) {
                _mm256_storeu_si256((__m256i *)p, v);
                p += 32;
            }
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
#else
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
        if (lit_len > 0) { memcpy(dst + op, src + ip, lit_len); ip += lit_len; op += lit_len; }
        if (ip == src_len) return ((token & 0x0Fu) == 0) ? op : PB_LZ4_ERR;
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
        size_t mp = op - offset;
        for (size_t k = 0; k < match_len; k++) dst[op++] = dst[mp + k];
    }
    return op;
}
#endif
