// tokbench-ablation-meta: arch=any requires=none variant=scalar hypothesis="Portable two-pointer scalar baseline anchor"
#include "ablation_common.h"

PB_EXPORT size_t pb_u32_ablation(
    const uint32_t *a, size_t n,
    const uint32_t *b, size_t m,
    uint32_t *out
) {
    return pb_abl_scalar_intersect(a, n, b, m, out);
}
