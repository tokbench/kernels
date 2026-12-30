# Ablation: `u32_intersect / balanced_simd`

> **Non-gating research ablation.** Results here measure isolated balanced-regime paradigms for guidance across CPUs and follow-up agents. They do **not** guarantee linear composition into a full `pb_u32_intersect` kernel (register pressure, inlining, and multi-regime dispatch overhead can shift outcomes); canonical promotion always uses `tokbench race`.

## Controlled Question

Balanced intersections (`dense` + `sparse`) account for ~84% of `u32_intersect` runtime. This ablation isolates four architectural axes under one bit-exact, implementation-agnostic ABI (`pb_u32_ablation`, identical to `pb_u32_intersect`):

1. **Paradigm**: scalar 2-pointer (`scalar`) vs 64-bit bitset window (`bitset64`) vs multi-stream NEON (`4u32`, `2u16`, `4u16_addp`, `4u8`, `6u16`).
2. **Stream count (ILP vs GPR pressure)**: `2u16` vs `4u16_addp` vs `6u16`.
3. **Prefix-bucket lane width**: full 32-bit (`4u32`, no bucketing) vs 16-bit 64K buckets (`4u16_addp`) vs 8-bit 256-value buckets (`4u8`).
4. **SIMD→GPR crossing**: scalar `ldr w` (`4u16_addp`) vs NEON `umov` (`4u16_umov`) on the exact same counted inner loop.

Every variant is pure stateless C11 (V0 symbol-audit clean) and verified bit-exact against `pb_u32_intersect_ref` using bidirectional hardware guard pages (`pb_alloc_guarded_ex`, catching both under-reads/writes and over-reads/writes on POSIX and Windows) on corner cases (`empty`, `UINT32_MAX`, odd tail lengths, 256/64K straddles, 0%/100% overlap, `0x5A`-poisoned output) plus all three benchmark regimes.

## Run on Your CPU

Use the `tokbench ablation` CLI (handles V0 static/symbol audit, bidirectional guard-page + ASan/UBSan verification, and interleaved timing across macOS/Linux/Windows):

```bash
# Inspect recorded SKU results, structured variant_notes/guidance, and this README
tokbench ablation show u32_intersect balanced_simd

# Verify all host-compatible variants (V0 + Guard-Page + ASan/UBSan)
tokbench ablation verify u32_intersect balanced_simd --skip-incompatible-arch

# Run all host-compatible variants on your CPU (--record requires full host run, not --only)
tokbench ablation run u32_intersect balanced_simd --record
tokbench ablation run u32_intersect balanced_simd --only scalar,4u16_addp,4u32

# Scaffold a new pure-C11 variant and validate via tokbench check-pr before opening a PR
tokbench ablation new u32_intersect balanced_simd my_idea --from 4u16_addp --hypothesis "..."
```

*(Zero-CLI fallback: `python3 problems/u32_intersect/ablations/balanced_simd/run.py`. Multi-SKU measured runs and structured `variant_notes` are stored canonically in `spec.json`.)*

## Measured Results: Apple M3 Pro (`apple_m3_pro_6p6e_arm64`, 24 interleaved rounds, N = 131,072)

| Variant | `dense` (`step<=7`, 25%) p50 / peak | `sparse` (`step<=180`, 1%) p50 / peak | `wide_step` (`step<=40000`, 0.005%) p50 / peak | Inner-loop spills (dense / sparse) | Key Takeaway |
|---|---:|---:|---:|---:|---|
| `scalar` | 545.5 / 524.6 µs (1.00×) | 521.5 / 504.3 µs (1.00×) | 523.4 / 503.1 µs (1.00×) | — | Branch-mispredict bound (~2.0 GB/s) |
| `bitset64` | 166.0 / 159.6 µs (3.29×) | 815.1 / 776.2 µs (0.64×) | 684.0 / 648.2 µs (0.77×) | — | **Rejected**: unpredictable per-64-bucket inner loops lose 2.2× vs `4u16_addp` on dense and regress below scalar on sparse |
| `2u16` | 113.4 / 108.2 µs (4.81×) | 120.0 / 110.0 µs (4.35×) | 1340.5 / 1261.1 µs (0.39×) | 0 / 0 | Under-saturates M3 Pro load/NEON pipes (pointer-advance serial chain) |
| **`4u16_addp`** | **74.8 / 71.2 µs (7.30×, 15.8 GB/s)** | **83.8 / 72.2 µs (6.23×, 12.6 GB/s)** | 1315.0 / 1249.5 µs (0.40×) | **0 / 0** | **Best on `dense` & `sparse`**: 4-stream sweet spot, scalar `ldr`, paired `vpaddq` 1-`fmov`. **Cliff on `wide_step`** (64K buckets average ~3 elems) |
| `4u16_umov` | 87.1 / 86.6 µs (6.26×) | 102.4 / 92.5 µs (5.09×) | 1330.4 / 1262.6 µs (0.39×) | 0 / 0 | **Single-variable proof**: replacing scalar `ldr w` with NEON `umov` (16 `mov.s` ops) costs **+16.4% dense / +22.2% sparse** |
| **`4u32`** | 87.7 / 87.0 µs (6.22×) | 87.0 / 78.7 µs (5.99×) | **81.6 / 74.8 µs (6.42×, 12.9 GB/s)** | **0 / 0** | **Zero bucketing**: only 17% behind `4u16_addp` on dense, near-tied on sparse, **16.1× faster on `wide_step`** |
| `4u8` | 160.0 / 152.8 µs (3.41×) | 1320.7 / 1255.2 µs (0.39×) | 3520.7 / 3426.2 µs (0.15×) | 0 / 0 | **Compositional non-linearity**: 16-lane `vceqq_u8` ties `4u16` only when ignoring boundaries; real 256-bucket refilling loses **2.14× on dense** and collapses on sparse |
| `6u16` | 144.1 / 139.8 µs (3.79×) | 118.8 / 106.3 µs (4.39×) | 1151.5 / 1080.2 µs (0.45×) | **38 / 14** | **ARM64 GPR cliff**: 6 streams overflow 31 GPRs and spill inside hot loop (1.93× slower than `4u16_addp` on dense) |

## Guidance for Follow-Up Research Agents

- **Do not re-test on Apple M3 Pro**: `bitset64`, `4u8` (256-bucketing), `6u16` (GPR spill cliff), or `umov` lane extraction — all are empirically falsified above.
- **Re-run on new silicon (M4/M5, Graviton4/SVE2, Zen 5/AVX-512, Arrow Lake/APX)**:
  - Wider-register ISAs (x86 APX 32 GPRs, SVE2 `MATCH`, AVX-512 `vp2intersectd` / 512-bit lanes) can flip `4u32` vs `4u16` or stream-count saturation in 2 seconds by running `run.py`.
- **Where new headroom still lives on M3 Pro**:
  - `4u16_addp` achieves ~15.8 GB/s (`dense`) and ~12.6 GB/s (`sparse`) inside L2 — still compute/load-port/pointer-chain bound rather than L2 bandwidth bound.
  - Notice `wide_step`: any full kernel using `4u16` must guard against large average steps (`> ~1024`) and dispatch to `4u32` (or a non-bucketed path).
  - Unexplored paradigms worth adding as new `variants/*.c`: adaptive block-skip / galloping inside sparse balanced runs, hierarchical bitmap/Roaring-style hybrid for dense clusters, or SIMD 8×8 / wider-vector ISA variants (`x86_avx2`, `x86_avx512`, `arm64_sve2`).
