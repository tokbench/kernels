# `varint_decode` — Unsigned LEB128 Varint Decode

## ABI Contract
```c
PB_EXPORT size_t pb_varint_decode(
    const uint8_t *src,
    size_t src_len,
    uint64_t *dst,
    size_t count
);
```
- **Reference Oracle**: [`reference.h`](./reference.h) (`pb_varint_decode_ref`)
- Decodes exactly `count` unsigned 64-bit LEB128 values from `src[0..src_len)` into `dst[0..count)`.
- **Return value**:
  - Total consumed input bytes (`<= src_len`) on success.
  - `0` if `count == 0`, if `src` ends before `count` values are decoded, or if a 10th byte exceeds `0x01` (>64-bit overflow).
- **Non-canonical / overlong encodings**: Valid as long as byte length `<= 10` and 10th byte `<= 0x01` (e.g., `{0x80, 0x00}` decodes to `0` and consumes 2 bytes).
- **Memory safety (Guard-Page enforced)**: Must never read past `src + src_len` or write past `dst + count` (no unguarded 16B/32B tail loads/stores).

## Benchmark Workload (`race_runner.c` / `bench.c`)
- 500,000 mixed-width Protobuf/WASM-like unsigned LEB128 values: 55% 1B, 25% 2B, 12% 3B, 5% 4B, 2% 5B, 1% 6–10B.
- Verification (`verifier.c`) additionally tests 1B-only, uniform 1–5B, heavy 8–10B, 10-byte corners (`UINT64_MAX`), overlong encodings, malformed 10th/11th bytes, truncations, and extra trailing bytes.

## Quick Commands
```bash
tokbench champion varint_decode
tokbench new varint_decode <strategy> --tier systems
tokbench verify --strict-meta <kernel_file>
tokbench race <kernel_file>
```
