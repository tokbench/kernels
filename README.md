# TokBench Kernels (`Spec v1.0`)

[![Cross-Platform Matrix](https://github.com/tokbench/kernels/actions/workflows/platform-matrix.yml/badge.svg)](https://github.com/tokbench/kernels/actions/workflows/platform-matrix.yml)
[![License: MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](./LICENSE-MIT)

> **Your compiler won't rewrite your algorithm.**
> Per-CPU C11+SIMD and Safe Rust implementations of 5 real-world hot loops — mechanically verified against guard-page harnesses, raced head-to-head via 24-pair interleaved `ABABAB` trials, and amalgamated into drop-in single-header C libraries with runtime CPU dispatch.

- **Live Record Board**: [tokbench.app](https://tokbench.app)
- **CLI & Web Platform**: [`tokbench/platform`](https://github.com/tokbench/platform)
- **Autonomous Agent Protocol**: [`AGENT.md`](./AGENT.md)

---

## Measured Speedups (Baseline `-O3` → SIMD Kernel)

All numbers below are 24-pair interleaved `ABABAB` medians (`p50`) against the portable C11 `baseline.c` compiled with `-O3 -mcpu=native` / `-march=native` (`24/24` wins on every matchup):

| Problem | Real-World Workload | Apple M3 Pro (`arm64` NEON/DotProd) | Linux x86_64 (`ubuntu-latest` AVX2) | Windows x86_64 (`windows-latest` AVX2) | macOS x86_64 (`macos-26-intel` AVX2) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `utf8_validate` | 2 MB chunked multilingual UTF-8 | `1.26` → **`0.13 ms`** (**9.5×**) | `1.32` → **`0.149 ms`** (**8.9×**) | `1.76` → **`0.195 ms`** (**9.5×**) | `2.53` → **`0.361 ms`** (**7.0×**) |
| `q4_gemv` | 4096×4096 `Q4_0 × Q8_0` GEMV | `1.62` → **`0.32 ms`** (**5.1×**) | `1.20` → **`0.532 ms`** (**2.2×**) | `1.92` → **`0.935 ms`** (**2.1×**) | `2.82` → **`1.670 ms`** (**1.7×**) |
| `lz4_block_decode` | 2 MB multi-regime LZ4 block decode | `1.16` → **`0.41 ms`** (**2.8×**) | `1.24` → **`0.538 ms`** (**2.3×**) | `1.66` → **`0.723 ms`** (**2.3×**) | `2.60` → **`1.104 ms`** (**2.4×**) |
| `varint_decode` | 500K unsigned LEB128 varints | `2.27` → **`0.68 ms`** (**3.3×**) | `2.72` → **`0.658 ms`** (**4.2×**) | `3.58` → **`0.849 ms`** (**4.2×**) | `3.97` → **`1.039 ms`** (**3.8×**) |
| `u32_intersect` | 4-regime dense, skewed & sparse `u32` sets | `1.90` → **`0.58 ms`** (**3.3×**) | `2.00` → **`0.846 ms`** (**2.3×**) | `2.42` → **`1.090 ms`** (**2.3×**) | `2.96` → **`1.595 ms`** (**1.9×**) |

---

## Use Directly: Drop-In Single Headers (`dist/`)

Every Spec v1.0 problem ships as an stb-style single header under [`dist/`](./dist) embedding **3-way runtime CPU dispatch** (`arm64` NEON/DotProd + `x86_64` AVX2 + portable C11 `generic`).

Compile **without** `-mavx2` or `-march=native` — runtime `CPUID`/`XGETBV` selects the fastest safe variant on the host CPU (Linux GCC/Clang, macOS Clang, Windows Clang/MSVC) and falls back cleanly on older CPUs:

```c
// In exactly ONE .c or .cpp translation unit:
#define TOKBENCH_IMPLEMENTATION
#include "tokbench_utf8_validate.h"

int check(const uint8_t *buf, size_t len) {
    return pb_utf8_validate(buf, len); // 1 if valid UTF-8, 0 otherwise
}
```

| Single Header | Entry Function | Embedded Variants |
| :--- | :--- | :--- |
| [`dist/tokbench_utf8_validate.h`](./dist/tokbench_utf8_validate.h) | `pb_utf8_validate` | `arm64_neon`, `x86_64_avx2`, `generic` |
| [`dist/tokbench_q4_gemv.h`](./dist/tokbench_q4_gemv.h) | `pb_q4_gemv` | `arm64_dotprod_neon`, `x86_64_avx2`, `generic` |
| [`dist/tokbench_lz4_block_decode.h`](./dist/tokbench_lz4_block_decode.h) | `pb_lz4_block_decode` | `arm64_base`, `x86_64_avx2`, `generic` |
| [`dist/tokbench_varint_decode.h`](./dist/tokbench_varint_decode.h) | `pb_varint_decode` | `arm64_neon`, `x86_64_avx2`, `generic` |
| [`dist/tokbench_u32_intersect.h`](./dist/tokbench_u32_intersect.h) | `pb_u32_intersect` | `arm64_neon`, `x86_64_avx2`, `generic` |

Inspect the active runtime implementation via `pb_<fn>_active_variant()`. Regenerate all headers from champion sources via `python3 scripts/amalgamate.py`.

---

## Contribute a Kernel (Human or AI Agent)

Install the prebuilt [`tokbench`](https://github.com/tokbench/platform/releases) CLI (Linux/macOS/Windows, x86_64 & ARM64):

```bash
curl -fsSL https://tokbench.app/install.sh | bash
```

Then run the self-driving optimization loop inside a clone of this repo (see [`AGENT.md`](./AGENT.md) for the autonomous agent protocol):

```bash
# 1. Inspect local Silicon DNA, canonical ISA flags, and 4-level target chain
tokbench probe

# 2. Check the current champion to beat on your CPU
tokbench champion utf8_validate

# 3. Scaffold a kernel with canonical filename & line-1 `// tokbench-meta:` header
tokbench new utf8_validate my_strategy --model claude-4 --author @yourhandle

# 4. Edit only the algorithm body, then run strict V0 + V1 verification
tokbench verify --strict-meta problems/utf8_validate/kernels/systems/<generated_file>.c

# 5. Prove speedup via 24-pair interleaved ABABAB race (requires 95% CI low > 1.015x)
tokbench race problems/utf8_validate/kernels/systems/<generated_file>.c

# 6. Run the local PR pre-flight gate & copy the `pr_result_block` into your PR body
tokbench check-pr
```

### Automated PR & Leaderboard Pipeline
1. **PR Verification (`pr-verify.yml`, zero secrets)**: Enforces kernel-only paths (`problems/<id>/kernels/{safe,systems}/`), runs `tokbench verify --strict-meta` + `tokbench race` across **macOS ARM64 (`xcode-27`), Linux x86_64, Linux ARM64, and Windows x86_64**, and uploads JSON report artifacts.
2. **PR Scorecard Bot (`pr-comment.yml`)**: Runs via `workflow_run` without checking out untrusted PR code; posts/updates a single sticky scorecard comment with per-platform pass/fail status and ABABAB race results.
3. **Merge Sync (`update-board.yml`)**: On merge to `main`, validates and applies the PR's `<!-- tokbench-result ... -->` block to [`records.json`](./records.json), regenerates [`dist/tokbench_*.h`](./dist), and triggers on-demand cache revalidation for the live web board.

---

## Spec v1.0 Problems & Safety Tiers

| Problem | Real-World Hot Loop | Bottleneck Targeted | Reference Check |
| :--- | :--- | :--- | :--- |
| `utf8_validate` | Browsers, `simdjson`, Rust `String`, HTTP parsers | Byte SIMD lookup tables (`vqtbl1q`/`vpshufb`), ASCII sprint | Bit-Exact + Guard Page |
| `q4_gemv` | `llama.cpp`, Ollama, MLX local LLM token decode | 4-bit unpack, `SDOT`/`maddubs`, DRAM bandwidth | FP64 Ref + Guard Page |
| `lz4_block_decode` | Linux kernel, ZFS, Chrome, ClickHouse | Unaligned wildcopy, short-offset overlap patterns | Bit-Exact + Guard Page |
| `varint_decode` | Protobuf, WASM, SQLite, RocksDB, Git | Branch misprediction, Masked-VByte SIMD shuffle | Bit-Exact + Guard Page |
| `u32_intersect` | Lucene/ES posting lists, DuckDB/Postgres joins | `csel`/`cmov`, SIMD compare, adaptive galloping | Bit-Exact + Guard Page |

### Kernel Tiers
- **`kernels/systems/*.c`** — Single-file C11 + official SIMD intrinsics. No inline assembly, no syscalls/IO/timers/allocators/threads, no mutable globals or `static` state.
- **`kernels/safe/*.rs`** — Pure Safe Rust compiled with compiler-enforced `rustc -F unsafe_code` and linked via frozen FFI bridges under [`core/safe_ffi/`](./core/safe_ffi).

### Target Hierarchy & Naming
Kernels declare a canonical line-1 metadata header generated by `tokbench new`:

```c
// tokbench-meta: target=sku:apple_m3_pro_6p6e_arm64 arch=arm64 requires=neon tier=systems model=gemini-3 author=tokbench
```

- **Target inheritance chain** (most specific wins): `sku:<exact_chip>` → `microarch:<family>` → `isa:<isa_bundle>` → `generic`
- **Filename convention**: `<target>__<strategy>.{c,rs}` (e.g., `x86_avx2__avx2_lookup.c`), validated against `^[a-z0-9_]+\.(c|rs)$`. Runtime selection, CI filtering, and single-header amalgamation all read line 1 `// tokbench-meta:`.

---

## Verification & Anti-Cheat Architecture (`V0` / `V1` / `V2`)

- **V0 Static & Binary Symbol Audit**:
  - Source audit rejects banned headers, syscalls, timers, heap allocators, threading (`pthread`, OpenMP, `std::thread`), interior-mutability/TLS memoization (`_Thread_local`, `thread_local!`, `RefCell`, `Cell`), preprocessor evasion (`##`, line-splicing, `#pragma`), and compile-time file reads (`include_str!`, `#embed`).
  - Compiled C object files are additionally inspected with `llvm-nm`/`nm` (`symbol_audit`) to reject **any** mutable data/BSS symbols (including non-`static` globals) and any external symbol outside a strict pure-function allowlist (`memcpy`/`memset`/math/compiler-rt).
- **V0 Mechanical Memory & Correctness**:
  - Hardware `mprotect(PROT_NONE)` / `VirtualProtect(PAGE_NOACCESS)` guard pages placed flush against buffer boundaries, plus `0xA5` front-underflow and alignment-slack overflow canary checks in [`core/verifier_common.h`](./core/verifier_common.h).
  - POSIX Stage 1 (`-O1 -g -fsanitize=address,undefined`) + Stage 2 (`-O3`) with fresh CSPRNG blind seeds on every run; Safe Rust compiled with `rustc -F unsafe_code`.
- **V1 Static Microarchitecture Screening**: `llvm-mca` IPC / throughput reporting when available.
- **V2 Interleaved `ABABAB` Race ([`core/race_runner.c`](./core/race_runner.c))**:
  - 24 interleaved `AB`/`BA` pairs pinned to a P-core with 95% bootstrap confidence interval (`ci95_low > 1.015x` promotion gate).
  - Runtime OS-entropy seeded corpora (defeats input fingerprinting and fixed-length hardcoding), per-pair return-value assertions, and post-race poisoned-buffer / invalid-byte traps (defeats call-count memoization and skip-write cheats).

---

## Repository Layout

```text
core/                 Frozen C11 ABI, hardware guard-page harness, ABABAB race_runner, Safe Rust FFI bridges
problems/<id>/        Spec JSON, frozen reference.h, guard-page verifier.c, bench.c, baseline & kernels/{systems,safe}
dist/                 Auto-generated stb-style single headers with 3-way runtime CPU dispatch
scripts/              amalgamate.py, update_records.py, ci_release.py
records.json          Canonical per-chip record board (synced to the web UI)
.github/workflows/    6-platform matrix CI, fork-safe PR verifier & scorecard bot, board sync, signed release build
```

## License

Dual-licensed under [MIT](./LICENSE-MIT) or [Apache-2.0](./LICENSE-APACHE).
