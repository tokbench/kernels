// tokbench-meta: target=isa:x86_avx2 arch=x86_64 requires=avx2 tier=systems model=gemini-3 author=tokbench
#include "tokbench_abi.h"

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>

#if defined(__GNUC__) || defined(__clang__)
#define PB_AVX2_U32_ATTR __attribute__((target("avx2")))
#else
#define PB_AVX2_U32_ATTR
#endif

static inline size_t gallop_intersect_x86(
    const uint32_t *small, size_t sn,
    const uint32_t *large, size_t ln,
    uint32_t *out
) {
    size_t k = 0, j = 0;
    for (size_t i = 0; i < sn && j < ln; i++) {
        uint32_t target = small[i];
        if (large[j] < target) {
            size_t step = 1;
            size_t lo = j;
            while (lo + step < ln && large[lo + step] < target) {
                lo += step;
                step <<= 1;
            }
            size_t hi = (lo + step < ln) ? (lo + step) : (ln - 1);
            while (lo < hi) {
                size_t mid = lo + ((hi - lo) >> 1);
                if (large[mid] < target) lo = mid + 1;
                else hi = mid;
            }
            j = lo;
        }
        if (j < ln && large[j] == target) {
            out[k++] = target;
            j++;
        }
    }
    return k;
}

/* Adaptive AVX2 u32 set intersection:
 * - Skewed posting lists (>8:1): exponential galloping binary search
 * - Balanced dense/sparse: 8x8 AVX2 block range-skip + _mm256_cmpeq_epi32 probe */
PB_AVX2_U32_ATTR size_t pb_u32_intersect(
    const uint32_t *a, size_t n,
    const uint32_t *b, size_t m,
    uint32_t *out
) {
    if (n == 0 || m == 0) return 0;
    if (n * 8u < m) return gallop_intersect_x86(a, n, b, m, out);
    if (m * 8u < n) return gallop_intersect_x86(b, m, a, n, out);

    size_t i = 0, j = 0, k = 0;
    while (i + 8 <= n && j + 8 <= m) {
        uint32_t a_last = a[i + 7];
        uint32_t b_last = b[j + 7];

        if (a_last < b[j]) {
            i += 8;
            continue;
        }
        if (b_last < a[i]) {
            j += 8;
            continue;
        }

        if (a_last <= b_last) {
            __m256i vb = _mm256_loadu_si256((const __m256i *)(b + j));
            for (size_t t = 0; t < 8; t++) {
                uint32_t v = a[i + t];
                __m256i eq = _mm256_cmpeq_epi32(_mm256_set1_epi32((int)v), vb);
                if (_mm256_movemask_ps(_mm256_castsi256_ps(eq)) != 0) {
                    out[k++] = v;
                }
            }
            i += 8;
            if (a_last == b_last) j += 8;
        } else {
            __m256i va = _mm256_loadu_si256((const __m256i *)(a + i));
            for (size_t t = 0; t < 8; t++) {
                uint32_t v = b[j + t];
                __m256i eq = _mm256_cmpeq_epi32(_mm256_set1_epi32((int)v), va);
                if (_mm256_movemask_ps(_mm256_castsi256_ps(eq)) != 0) {
                    out[k++] = v;
                }
            }
            j += 8;
        }
    }

    while (i < n && j < m) {
        uint32_t va = a[i], vb = b[j];
        if (va == vb) {
            out[k++] = va;
            i++;
            j++;
        } else if (va < vb) {
            i++;
        } else {
            j++;
        }
    }
    return k;
}
#else
size_t pb_u32_intersect(const uint32_t *a, size_t n, const uint32_t *b, size_t m, uint32_t *out) {
    size_t i = 0, j = 0, k = 0;
    while (i < n && j < m) {
        if (a[i] == b[j]) { out[k++] = a[i]; i++; j++; }
        else if (a[i] < b[j]) i++;
        else j++;
    }
    return k;
}
#endif
