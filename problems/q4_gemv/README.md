# `q4_gemv` — `Q4_0 × Q8_0` Quantized GEMV

## ABI Contract
```c
PB_EXPORT void pb_q4_gemv(
    const pb_q4_0_block_t *weights,
    const pb_q8_0_block_t *x,
    float *y,
    size_t rows,
    size_t cols
);
```
- **Reference Oracle**: [`reference.h`](./reference.h) (`pb_q4_gemv_ref`, FP64 accumulation)
- `cols` is a positive multiple of `PB_Q4_BLOCK_SIZE` (`32`), `nb = cols / 32`; `rows` may be `0`.
- **Split-nibble layout (`llama.cpp` Q4_0 standard)**:
  - Each `pb_q4_0_block_t` (`packed`, 18 bytes) holds `uint16_t d_f16` (IEEE-754 binary16 scale) and `uint8_t qs[16]`.
  - For `j = 0..15`:
    - Low nibble `(qs[j] & 0x0F) - 8` multiplies `x[b].qs[j]` (elements `0..15`).
    - High nibble `(qs[j] >> 4) - 8` multiplies `x[b].qs[j + 16]` (elements `16..31`).
  - Block dot product is scaled by `pb_fp16_to_fp32(w[r,b].d_f16) * x[b].d` and accumulated over `b = 0..nb-1` into `y[r]`.
- **Accuracy tolerance (unified across verifier, bench, race)**:
  - Every `y[r]` must be finite and satisfy `|y[r] - ref[r]| <= 5e-4` OR `|y[r] - ref[r]| / max(|ref[r]|, 1.0) <= 1e-4`.
- **Memory safety (Guard-Page enforced)**: Must never read past `weights + rows*nb` or `x + nb`, or write past `y + rows`. `weights` may be 2-byte aligned only.

## Benchmark Workload (`race_runner.c` / `bench.c`)
- Single-thread 4096×4096 projection (`~9.44 MB` weights, 128 blocks/row) in `race_runner.c`; `bench.c` additionally measures multi-core scaling.
- Verification tests odd/prime shapes (`0×32` up to `257×4096`), extreme `±127` activations, exact integer dot check, and FP16 edge scales (`±0.0`, subnormals, smallest normals).

## Quick Commands
```bash
tokbench champion q4_gemv
tokbench new q4_gemv <strategy> --tier systems
tokbench verify --strict-meta <kernel_file>
tokbench race <kernel_file>
```
