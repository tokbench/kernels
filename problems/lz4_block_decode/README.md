# `lz4_block_decode` — Standard Raw LZ4 Block Decompression

## ABI Contract
```c
PB_EXPORT size_t pb_lz4_block_decode(
    const uint8_t *src,
    size_t src_len,
    uint8_t *dst,
    size_t dst_cap
);
```
- **Reference Oracle**: [`reference.h`](./reference.h) (`pb_lz4_block_decode_ref`)
- Decodes a standard raw LZ4 block (`src[0..src_len)`) into `dst[0..dst_cap)`.
- **Return value**:
  - Exact decompressed byte count on success (`0` for `src_len == 0`).
  - `PB_LZ4_ERR` (`(size_t)-1`) on any malformed, truncated, or overflowing block (offset `0`, offset `> current_out`, non-zero lower nibble on final literal-only sequence, truncated length/offset/literal, or output exceeding `dst_cap`).
- **Overlapping match semantics**: When `offset < match_len` (e.g., `offset = 1..31`), bytes MUST repeat as if copied byte-by-byte (`dst[op + k] = dst[op - offset + k]`).
- **Memory safety (Guard-Page enforced)**: Must never read past `src + src_len` or write past `dst + dst_cap` (wildcopy loops must stay safely away from both ends).

## Benchmark Workload (`race_runner.c` / `bench.c`)
- 2 MiB multi-regime corpus (`pb_lz4_build_corpus`, ~4.0× compression) covering medium JSON matches (`17..64 B`), short SQL/code tokens (`4..16 B`), short-offset overlapping runs (`offset = 1, 2, 3, 4, 6, 8, 12, 20, 36`), extended literals (`16..68 B`), and long templates (`65..180 B`).

## Quick Commands
```bash
tokbench champion lz4_block_decode
tokbench new lz4_block_decode <strategy> --tier systems
tokbench verify --strict-meta <kernel_file>
tokbench race <kernel_file>
```
