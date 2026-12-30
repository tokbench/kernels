// tokbench-meta: target=isa:x86_avx2 arch=x86_64 requires=avx2 tier=systems model=gemini-3 author=tokbench
#include "tokbench_abi.h"

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#include <string.h>

#if defined(__GNUC__) || defined(__clang__)
#define PB_AVX2_Q4_ATTR __attribute__((target("avx2")))
#else
#define PB_AVX2_Q4_ATTR
#endif

static inline float load_f16_as_f32_x86(const pb_q4_0_block_t *blk) {
    uint16_t bits;
    memcpy(&bits, &blk->d_f16, sizeof(bits));
    return pb_fp16_to_fp32(bits);
}

static inline PB_AVX2_Q4_ATTR __m256i q4_dot32_avx2(
    const uint8_t *qs,
    __m256i vx,
    __m128i mask0f_128,
    __m256i ones16
) {
    __m128i raw16 = _mm_loadu_si128((const __m128i *)qs);
    __m128i lo = _mm_and_si128(raw16, mask0f_128);
    __m128i hi = _mm_and_si128(_mm_srli_epi16(raw16, 4), mask0f_128);
    __m256i q32 = _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
    /* Unsigned q32 in [0,15] * signed vx in [-128,127]: pairwise sum in [-3840,3810] (no i16 saturation). */
    __m256i prod16 = _mm256_maddubs_epi16(q32, vx);
    return _mm256_madd_epi16(prod16, ones16);
}

static inline PB_AVX2_Q4_ATTR int32_t hsum_epi32_avx2(__m256i v) {
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i s = _mm_add_epi32(lo, hi);
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(s);
}

/* 4-row register-blocked AVX2 Q4_0 x Q8_0 GEMV using _mm256_maddubs_epi16 +
 * algebraic zero-point offset: sum((q - 8)*x) = sum(q*x) - 8*sum(x). */
PB_AVX2_Q4_ATTR void pb_q4_gemv(
    const pb_q4_0_block_t *weights,
    const pb_q8_0_block_t *x,
    float *y,
    size_t rows,
    size_t cols
) {
    const size_t nb = cols / PB_Q4_BLOCK_SIZE;
    const __m128i mask0f_128 = _mm_set1_epi8(0x0F);
    const __m256i ones_u8 = _mm256_set1_epi8(1);
    const __m256i ones16 = _mm256_set1_epi16(1);

    size_t r = 0;
    for (; r + 4 <= rows; r += 4) {
        const pb_q4_0_block_t *w0 = weights + (r + 0) * nb;
        const pb_q4_0_block_t *w1 = weights + (r + 1) * nb;
        const pb_q4_0_block_t *w2 = weights + (r + 2) * nb;
        const pb_q4_0_block_t *w3 = weights + (r + 3) * nb;

        __m128 acc = _mm_setzero_ps();

        for (size_t b = 0; b < nb; b++) {
            __m256i vx = _mm256_loadu_si256((const __m256i *)x[b].qs);

            /* Compute 8 * sum(x[b].qs[0..31]) once and reuse across all 4 rows */
            __m256i xs32 = _mm256_madd_epi16(_mm256_maddubs_epi16(ones_u8, vx), ones16);
            __m128i x_sum8 = _mm_set1_epi32(hsum_epi32_avx2(xs32) * 8);

            __m256i p0 = q4_dot32_avx2(w0[b].qs, vx, mask0f_128, ones16);
            __m256i p1 = q4_dot32_avx2(w1[b].qs, vx, mask0f_128, ones16);
            __m256i p2 = q4_dot32_avx2(w2[b].qs, vx, mask0f_128, ones16);
            __m256i p3 = q4_dot32_avx2(w3[b].qs, vx, mask0f_128, ones16);

            /* 4-row parallel horizontal reduction into a single __m128i [dot0, dot1, dot2, dot3] */
            __m256i h01 = _mm256_hadd_epi32(p0, p1);
            __m256i h23 = _mm256_hadd_epi32(p2, p3);
            __m256i h0123 = _mm256_hadd_epi32(h01, h23);
            __m128i sum4 = _mm_add_epi32(
                _mm256_castsi256_si128(h0123),
                _mm256_extracti128_si256(h0123, 1)
            );
            __m128i dots = _mm_sub_epi32(sum4, x_sum8);

            __m128 dw = _mm_setr_ps(
                load_f16_as_f32_x86(&w0[b]),
                load_f16_as_f32_x86(&w1[b]),
                load_f16_as_f32_x86(&w2[b]),
                load_f16_as_f32_x86(&w3[b])
            );
            __m128 scale = _mm_mul_ps(dw, _mm_set1_ps(x[b].d));
            acc = _mm_add_ps(acc, _mm_mul_ps(scale, _mm_cvtepi32_ps(dots)));
        }

        _mm_storeu_ps(y + r, acc);
    }

    for (; r < rows; r++) {
        const pb_q4_0_block_t *wr = weights + r * nb;
        float acc = 0.0f;
        for (size_t b = 0; b < nb; b++) {
            __m256i vx = _mm256_loadu_si256((const __m256i *)x[b].qs);
            __m256i xs32 = _mm256_madd_epi16(_mm256_maddubs_epi16(ones_u8, vx), ones16);
            __m256i p = q4_dot32_avx2(wr[b].qs, vx, mask0f_128, ones16);
            int32_t dot = hsum_epi32_avx2(p) - hsum_epi32_avx2(xs32) * 8;
            acc += (load_f16_as_f32_x86(&wr[b]) * x[b].d) * (float)dot;
        }
        y[r] = acc;
    }
}
#else
void pb_q4_gemv(
    const pb_q4_0_block_t *weights,
    const pb_q8_0_block_t *x,
    float *y,
    size_t rows,
    size_t cols
) {
    const size_t nb = cols / PB_Q4_BLOCK_SIZE;
    for (size_t r = 0; r < rows; r++) {
        const pb_q4_0_block_t *row_w = weights + r * nb;
        float acc = 0.0f;
        for (size_t b = 0; b < nb; b++) {
            int32_t isum = 0;
            for (int j = 0; j < 16; j++) {
                uint8_t p = row_w[b].qs[j];
                isum += ((int32_t)(p & 0x0Fu) - 8) * (int32_t)x[b].qs[j]
                      + ((int32_t)(p >> 4) - 8) * (int32_t)x[b].qs[j + 16];
            }
            acc += (pb_fp16_to_fp32(row_w[b].d_f16) * x[b].d) * (float)isum;
        }
        y[r] = acc;
    }
}
#endif
