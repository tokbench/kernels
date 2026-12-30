# `utf8_validate` — Strict RFC 3629 UTF-8 Validation

## ABI Contract
```c
PB_EXPORT int pb_utf8_validate(
    const uint8_t *src,
    size_t len
);
```
- **Reference Oracle**: [`reference.h`](./reference.h) (`pb_utf8_validate_ref`)
- Returns `1` (non-zero) if `src[0..len)` is strictly valid RFC 3629 UTF-8 (`len == 0` is valid → `1`), else `0`.
- Must reject overlong encodings (`C0`/`C1`, `E0 80..9F`, `F0 80..8F`), UTF-16 surrogates (`ED A0..BF`), codepoints `> U+10FFFF` (`F4 90..BF`, `F5..FF`), stray continuation bytes, truncated sequences, and invalid continuation bytes at any position.
- **Memory safety (Guard-Page enforced)**: Must never read past `src + len`.

## Benchmark Workload (`race_runner.c` / `bench.c`)
- ~2 MiB realistic chunked multilingual UTF-8 document (`pb_utf8_build_corpus` in `reference.h`) mixing pure ASCII runs (JSON/code/logs), 2-byte Latin/Cyrillic runs, 3-byte Korean Hangul runs, and dense mixed + 4-byte Emoji runs.
- `race_runner.c` also injects a post-race single-byte corruption trap near the end of the buffer.

## Quick Commands
```bash
tokbench champion utf8_validate
tokbench new utf8_validate <strategy> --tier systems
tokbench verify --strict-meta <kernel_file>
tokbench race <kernel_file>
```
