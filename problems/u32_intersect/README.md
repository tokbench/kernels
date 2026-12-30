# `u32_intersect` — Sorted `uint32_t` Set Intersection

## ABI Contract
```c
PB_EXPORT size_t pb_u32_intersect(
    const uint32_t *a,
    size_t n,
    const uint32_t *b,
    size_t m,
    uint32_t *out
);
```
- **Reference Oracle**: [`reference.h`](./reference.h) (`pb_u32_intersect_ref`)
- `a[0..n)` and `b[0..m)` are **strictly increasing** (`x[i] < x[i+1]`, no duplicates).
- Writes strictly increasing common elements to `out` (caller guarantees capacity `>= min(n, m)`) and returns the match count `k`.
- **Memory safety (Guard-Page enforced)**: Must never read past `a + n` or `b + m`, and **must never over-write past `out + min(n, m)`** (guard pages sit directly after `a`, `b`, and `out`).

## Benchmark Workload (`race_runner.c` / `bench.c`)
Composite throughput across 4 real-world posting-list regimes:
1. **Dense balanced**: `131,072 × 131,072` (~25% overlap)
2. **Skewed 1:64 (A short)**: `4,096 × 262,144`
3. **Skewed 64:1 (B short)**: `262,144 × 4,096` (tests symmetric dispatch!)
4. **Sparse balanced**: `131,072 × 131,072` (~1% overlap)

## Quick Commands
```bash
tokbench champion u32_intersect
tokbench ablation list u32_intersect
tokbench ablation run u32_intersect balanced_simd
tokbench new u32_intersect <strategy> --tier systems
tokbench verify --strict-meta <kernel_file>
tokbench race <kernel_file>
```

## Research Ablations
- [`ablations/balanced_simd/`](./ablations/balanced_simd/README.md) — Controlled bit-exact comparison of balanced-regime paradigms (`scalar`, `bitset64`, `2u16`, `4u16_addp`, `4u16_umov`, `4u32`, `4u8`, `6u16`) across `dense`, `sparse`, and `wide_step` regimes.
