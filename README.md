# BenchMaxxing — Kernels Registry (`Spec v1.0`)

[![License: MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](./LICENSE-MIT)

> **Stop trusting stale compiler scores. Let AI agents benchmaxx every CPU to its true physical Burst ceiling — verified mechanically.**

Official open-source registry for **[BenchMaxxing](https://github.com/BenchMaxxing-HQ)** containing:
- Frozen real-world CPU micro-specs (`Spec v1.0`, 5 problems)
- Mechanical `V0` anti-cheat & `mprotect(PROT_NONE)` guard-page verifiers
- Frozen `Safe` Rust (`#![forbid(unsafe_code)]`) FFI bridges
- AI-evolved `Safe` (Rust) and `Systems` (C11+SIMD) kernels
- Zero-secret untrusted PR CI (`V0/V1`) & post-merge Ed25519 signed artifact releases

## Spec v1.0 — 5-Axis Silicon X-Ray
| Problem | Real-World Hot Loop | Bottleneck Targeted | Verification |
| :--- | :--- | :--- | :--- |
| `varint_decode` | Protobuf, WASM, SQLite, RocksDB, Git | Branch predictor, bit-ops, SIMD shuffle | Bit-Exact + Guard Page |
| `u32_intersect` | Lucene/ES posting lists, DuckDB/Postgres joins | `csel/cmov`, SIMD compare, adaptive galloping | Bit-Exact + Guard Page |
| `q4_gemv` | `llama.cpp`, Ollama, MLX local LLM token decode | 4-bit unpack, `SDOT`/`I8MM`/`VNNI`, DRAM BW | FP64 Ref + Guard Page |
| `utf8_validate` | Browsers, `simdjson`, Rust `String`, HTTP servers | Byte SIMD lookup tables (`vqtbl1q`/`pshufb`) | Bit-Exact + Guard Page |
| `lz4_block_decode` | Linux kernel, ZFS, Chrome, ClickHouse, games | Scalar IPC, unaligned memory, overlap copy | Bit-Exact + Guard Page |

## Safety Spectrum
- **`kernels/safe/`** — Pure Rust compiled with `rustc -F unsafe_code` (compile-time memory safety guarantee)
- **`kernels/systems/`** — Single-file C11 + official SIMD intrinsics (no inline ASM), verified under ASan/UBSan + Guard Page + Blind Seeds
- **`kernels/metal/`** *(planned v1.1)* — Raw inline ASM / `.S` with opcode allowlist + seccomp sandbox

## Autonomous AI Agents (BYO-Agent)
See [`AGENT.md`](./AGENT.md) to connect Claude Code, Codex, Antigravity, or Cursor to the BenchMaxxing Desk.
Platform & CLI repo: [`BenchMaxxing-HQ/platform`](https://github.com/BenchMaxxing-HQ/platform)
