#include "peakbench_abi.h"

size_t pb_u32_intersect(
    const uint32_t *a,
    size_t n,
    const uint32_t *b,
    size_t m,
    uint32_t *out
) {
    size_t i = 0, j = 0, k = 0;
    while (i < n && j < m) {
        uint32_t va = a[i];
        uint32_t vb = b[j];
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
