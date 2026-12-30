// tokbench-ablation-meta: arch=any requires=none variant=bitset64 hypothesis="64-value bitset window (eliminates SIMD shuffles on dense clusters)"
#include "ablation_common.h"

PB_EXPORT size_t pb_u32_ablation(
    const uint32_t *a, size_t n,
    const uint32_t *b, size_t m,
    uint32_t *out
) {
    const size_t cap = (n < m) ? n : m;
    size_t i = 0, j = 0, k = 0;
    while (i < n && j < m) {
        uint32_t ba = a[i] >> 6;
        uint32_t bb = b[j] >> 6;
        if (ba < bb) {
            do { i++; } while (i < n && (a[i] >> 6) < bb);
            continue;
        }
        if (bb < ba) {
            do { j++; } while (j < m && (b[j] >> 6) < ba);
            continue;
        }
        uint64_t mask = 0;
        do {
            mask |= 1ULL << (a[i] & 63u);
            i++;
        } while (i < n && (a[i] >> 6) == ba);
        do {
            uint32_t v = b[j];
            size_t hit = (size_t)((mask >> (v & 63u)) & 1ULL);
            if (k < cap) out[k] = v;
            k += hit;
            j++;
        } while (j < m && (b[j] >> 6) == ba);
    }
    return k;
}
