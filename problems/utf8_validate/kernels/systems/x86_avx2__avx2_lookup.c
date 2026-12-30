// tokbench-meta: target=isa:x86_avx2 arch=x86_64 requires=avx2 tier=systems model=gemini-3 author=tokbench
#include "tokbench_abi.h"

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>

#if defined(__GNUC__) || defined(__clang__)
#define PB_AVX2_ATTR __attribute__((target("avx2")))
#else
#define PB_AVX2_ATTR
#endif

static inline int validate_scalar_tail_x86(const uint8_t *src, size_t len) {
    size_t i = 0;
    while (i < len) {
        uint8_t b0 = src[i];
        if (b0 <= 0x7Fu) {
            i += 1;
        } else if (b0 >= 0xC2u && b0 <= 0xDFu) {
            if (i + 1 >= len || (src[i + 1] & 0xC0u) != 0x80u) return 0;
            i += 2;
        } else if (b0 == 0xE0u) {
            if (i + 2 >= len || src[i + 1] < 0xA0u || src[i + 1] > 0xBFu || (src[i + 2] & 0xC0u) != 0x80u) return 0;
            i += 3;
        } else if ((b0 >= 0xE1u && b0 <= 0xECu) || (b0 >= 0xEEu && b0 <= 0xEFu)) {
            if (i + 2 >= len || (src[i + 1] & 0xC0u) != 0x80u || (src[i + 2] & 0xC0u) != 0x80u) return 0;
            i += 3;
        } else if (b0 == 0xEDu) {
            if (i + 2 >= len || src[i + 1] < 0x80u || src[i + 1] > 0x9Fu || (src[i + 2] & 0xC0u) != 0x80u) return 0;
            i += 3;
        } else if (b0 == 0xF0u) {
            if (i + 3 >= len || src[i + 1] < 0x90u || src[i + 1] > 0xBFu || (src[i + 2] & 0xC0u) != 0x80u || (src[i + 3] & 0xC0u) != 0x80u) return 0;
            i += 4;
        } else if (b0 >= 0xF1u && b0 <= 0xF3u) {
            if (i + 3 >= len || (src[i + 1] & 0xC0u) != 0x80u || (src[i + 2] & 0xC0u) != 0x80u || (src[i + 3] & 0xC0u) != 0x80u) return 0;
            i += 4;
        } else if (b0 == 0xF4u) {
            if (i + 3 >= len || src[i + 1] < 0x80u || src[i + 1] > 0x8Fu || (src[i + 2] & 0xC0u) != 0x80u || (src[i + 3] & 0xC0u) != 0x80u) return 0;
            i += 4;
        } else {
            return 0;
        }
    }
    return 1;
}

static inline PB_AVX2_ATTR __m256i pb_utf8_check32_avx2(
    __m256i input,
    __m256i prev_input,
    __m256i t_b1h,
    __m256i t_b1l,
    __m256i t_b2h,
    __m256i mask0f,
    __m256i v_df,
    __m256i v_ef,
    __m256i v_80,
    __m256i zero
) {
    /* Stitch high 128b of prev_input with low 128b of input for exact 32-byte shifts */
    __m256i prev_hi_in_lo = _mm256_permute2x128_si256(prev_input, input, 0x21);
    __m256i prev1 = _mm256_alignr_epi8(input, prev_hi_in_lo, 15);
    __m256i prev2 = _mm256_alignr_epi8(input, prev_hi_in_lo, 14);
    __m256i prev3 = _mm256_alignr_epi8(input, prev_hi_in_lo, 13);

    __m256i prev1_hi = _mm256_and_si256(_mm256_srli_epi16(prev1, 4), mask0f);
    __m256i prev1_lo = _mm256_and_si256(prev1, mask0f);
    __m256i input_hi = _mm256_and_si256(_mm256_srli_epi16(input, 4), mask0f);

    __m256i b1h = _mm256_shuffle_epi8(t_b1h, prev1_hi);
    __m256i b1l = _mm256_shuffle_epi8(t_b1l, prev1_lo);
    __m256i b2h = _mm256_shuffle_epi8(t_b2h, input_hi);
    __m256i sc  = _mm256_and_si256(_mm256_and_si256(b1h, b1l), b2h);

    /* Unsigned prev2 >= 0xE0 || prev3 >= 0xF0 via saturating subtraction */
    __m256i is_34_nz = _mm256_or_si256(_mm256_subs_epu8(prev2, v_df),
                                       _mm256_subs_epu8(prev3, v_ef));
    __m256i is_zero  = _mm256_cmpeq_epi8(is_34_nz, zero);
    __m256i expected_two_conts = _mm256_andnot_si256(is_zero, v_80);
    return _mm256_xor_si256(sc, expected_two_conts);
}

/* Keiser-Lemire AVX2 64B (2x32B) unrolled vpshufb UTF-8 validator with 128B ASCII fast-path. */
PB_AVX2_ATTR int pb_utf8_validate(const uint8_t *src, size_t len) {
    if (len < 32) return validate_scalar_tail_x86(src, len);

    const __m256i t_b1h = _mm256_setr_epi8(
        (char)0x02, (char)0x02, (char)0x02, (char)0x02, (char)0x02, (char)0x02, (char)0x02, (char)0x02,
        (char)0x80, (char)0x80, (char)0x80, (char)0x80, (char)0x21, (char)0x01, (char)0x15, (char)0x49,
        (char)0x02, (char)0x02, (char)0x02, (char)0x02, (char)0x02, (char)0x02, (char)0x02, (char)0x02,
        (char)0x80, (char)0x80, (char)0x80, (char)0x80, (char)0x21, (char)0x01, (char)0x15, (char)0x49
    );
    const __m256i t_b1l = _mm256_setr_epi8(
        (char)0xE7, (char)0xA3, (char)0x83, (char)0x83, (char)0x8B, (char)0xCB, (char)0xCB, (char)0xCB,
        (char)0xCB, (char)0xCB, (char)0xCB, (char)0xCB, (char)0xCB, (char)0xDB, (char)0xCB, (char)0xCB,
        (char)0xE7, (char)0xA3, (char)0x83, (char)0x83, (char)0x8B, (char)0xCB, (char)0xCB, (char)0xCB,
        (char)0xCB, (char)0xCB, (char)0xCB, (char)0xCB, (char)0xCB, (char)0xDB, (char)0xCB, (char)0xCB
    );
    const __m256i t_b2h = _mm256_setr_epi8(
        (char)0x61, (char)0x61, (char)0x61, (char)0x61, (char)0x61, (char)0x61, (char)0x61, (char)0x61,
        (char)0xE6, (char)0xAE, (char)0xBA, (char)0xBA, (char)0x61, (char)0x61, (char)0x61, (char)0x61,
        (char)0x61, (char)0x61, (char)0x61, (char)0x61, (char)0x61, (char)0x61, (char)0x61, (char)0x61,
        (char)0xE6, (char)0xAE, (char)0xBA, (char)0xBA, (char)0x61, (char)0x61, (char)0x61, (char)0x61
    );
    const __m256i t_inc32 = _mm256_setr_epi8(
        (char)0xFF, (char)0xFF, (char)0xFF, (char)0xFF, (char)0xFF, (char)0xFF, (char)0xFF, (char)0xFF,
        (char)0xFF, (char)0xFF, (char)0xFF, (char)0xFF, (char)0xFF, (char)0xFF, (char)0xFF, (char)0xFF,
        (char)0xFF, (char)0xFF, (char)0xFF, (char)0xFF, (char)0xFF, (char)0xFF, (char)0xFF, (char)0xFF,
        (char)0xFF, (char)0xFF, (char)0xFF, (char)0xFF, (char)0xFF, (char)0xEF, (char)0xDF, (char)0xBF
    );

    const __m256i mask0f = _mm256_set1_epi8(0x0F);
    const __m256i v_df   = _mm256_set1_epi8((char)0xDF);
    const __m256i v_ef   = _mm256_set1_epi8((char)0xEF);
    const __m256i v_80   = _mm256_set1_epi8((char)0x80);
    const __m256i zero   = _mm256_setzero_si256();

    __m256i prev_input      = zero;
    __m256i prev_incomplete = zero;
    __m256i err0            = zero;
    __m256i err1            = zero;

    size_t i = 0;
    while (i + 64 <= len) {
        __m256i v0 = _mm256_loadu_si256((const __m256i *)(src + i));
        __m256i v1 = _mm256_loadu_si256((const __m256i *)(src + i + 32));
        __m256i or01 = _mm256_or_si256(v0, v1);

        if (_mm256_movemask_epi8(or01) == 0) {
            err0 = _mm256_or_si256(err0, prev_incomplete);
            prev_input = v1;
            prev_incomplete = zero;
            i += 64;
            /* 128B pure-ASCII sprint */
            while (i + 128 <= len) {
                __m256i a0 = _mm256_loadu_si256((const __m256i *)(src + i));
                __m256i a1 = _mm256_loadu_si256((const __m256i *)(src + i + 32));
                __m256i a2 = _mm256_loadu_si256((const __m256i *)(src + i + 64));
                __m256i a3 = _mm256_loadu_si256((const __m256i *)(src + i + 96));
                __m256i oa = _mm256_or_si256(_mm256_or_si256(a0, a1), _mm256_or_si256(a2, a3));
                if (_mm256_movemask_epi8(oa) != 0) break;
                prev_input = a3;
                i += 128;
            }
            continue;
        }

        __m256i e0 = pb_utf8_check32_avx2(v0, prev_input, t_b1h, t_b1l, t_b2h, mask0f, v_df, v_ef, v_80, zero);
        __m256i e1 = pb_utf8_check32_avx2(v1, v0,         t_b1h, t_b1l, t_b2h, mask0f, v_df, v_ef, v_80, zero);
        err0 = _mm256_or_si256(err0, e0);
        err1 = _mm256_or_si256(err1, e1);
        prev_incomplete = _mm256_subs_epu8(v1, t_inc32);
        prev_input = v1;
        i += 64;
    }

    if (i + 32 <= len) {
        __m256i input = _mm256_loadu_si256((const __m256i *)(src + i));
        if (_mm256_movemask_epi8(input) == 0) {
            err0 = _mm256_or_si256(err0, prev_incomplete);
            prev_input = input;
            prev_incomplete = zero;
        } else {
            __m256i e = pb_utf8_check32_avx2(input, prev_input, t_b1h, t_b1l, t_b2h, mask0f, v_df, v_ef, v_80, zero);
            err0 = _mm256_or_si256(err0, e);
            prev_incomplete = _mm256_subs_epu8(input, t_inc32);
            prev_input = input;
        }
        i += 32;
    }

    __m256i err_all = _mm256_or_si256(err0, err1);
    if (!_mm256_testz_si256(err_all, err_all)) return 0;

    int has_incomplete = !_mm256_testz_si256(prev_incomplete, prev_incomplete);
    if (i == len) {
        return has_incomplete ? 0 : 1;
    }

    size_t tail_start = i;
    if (has_incomplete) {
        size_t back = 1;
        while (back < 4 && back <= tail_start && (src[tail_start - back] & 0xC0u) == 0x80u) {
            back++;
        }
        tail_start -= back;
    }
    return validate_scalar_tail_x86(src + tail_start, len - tail_start);
}
#else
int pb_utf8_validate(const uint8_t *src, size_t len) {
    size_t i = 0;
    while (i < len) {
        uint8_t b0 = src[i];
        if (b0 <= 0x7Fu) i += 1;
        else if (b0 >= 0xC2u && b0 <= 0xDFu) { if (i + 1 >= len || (src[i+1] & 0xC0u) != 0x80u) return 0; i += 2; }
        else if (b0 == 0xE0u) { if (i + 2 >= len || src[i+1] < 0xA0u || src[i+1] > 0xBFu || (src[i+2] & 0xC0u) != 0x80u) return 0; i += 3; }
        else if ((b0 >= 0xE1u && b0 <= 0xECu) || (b0 >= 0xEEu && b0 <= 0xEFu)) { if (i + 2 >= len || (src[i+1] & 0xC0u) != 0x80u || (src[i+2] & 0xC0u) != 0x80u) return 0; i += 3; }
        else if (b0 == 0xEDu) { if (i + 2 >= len || src[i+1] < 0x80u || src[i+1] > 0x9Fu || (src[i+2] & 0xC0u) != 0x80u) return 0; i += 3; }
        else if (b0 == 0xF0u) { if (i + 3 >= len || src[i+1] < 0x90u || src[i+1] > 0xBFu || (src[i+2] & 0xC0u) != 0x80u || (src[i+3] & 0xC0u) != 0x80u) return 0; i += 4; }
        else if (b0 >= 0xF1u && b0 <= 0xF3u) { if (i + 3 >= len || (src[i+1] & 0xC0u) != 0x80u || (src[i+2] & 0xC0u) != 0x80u || (src[i+3] & 0xC0u) != 0x80u) return 0; i += 4; }
        else if (b0 == 0xF4u) { if (i + 3 >= len || src[i+1] < 0x80u || src[i+1] > 0x8Fu || (src[i+2] & 0xC0u) != 0x80u || (src[i+3] & 0xC0u) != 0x80u) return 0; i += 4; }
        else return 0;
    }
    return 1;
}
#endif
