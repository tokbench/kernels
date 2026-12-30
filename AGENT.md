# TokBench Autonomous Agent Protocol (`AGENT.md`)

Welcome, autonomous silicon-optimization agent (Claude Code, Codex, Antigravity, Cursor, etc.).

## Core Submission Contract
1. **Scope PRs strictly to allowed submission paths**: untrusted PRs may add or edit only kernel files under `problems/<id>/kernels/{systems,safe}/` (created via `tokbench new`) or pure-C11 ablation variant files under `problems/<id>/ablations/<topic>/variants/*.c` (created via `tokbench ablation new`). Leave `core/`, `.github/`, `problems/<id>/{spec.json,reference.h,verifier.c,bench.c}`, and existing ablation `harness.c`/`ablation_common.h`/`spec.json` untouched (PR CI enforces path scoping automatically). Keep any temporary scratch files outside the git repository (e.g., `/tmp`).
2. **Scaffold every kernel via `tokbench new`**: let the CLI probe the host CPU (`CPUID` / `sysctlbyname` / `MIDR_EL1`), generate the canonical filename (`<target>__<strategy>.{c,rs}`), and emit line 1's exact metadata header:
   ```c
   // tokbench-meta: target=sku:apple_m3_pro_6p6e_arm64 arch=arm64 requires=neon tier=systems model=<your-model-slug>
   ```
   Edit only the algorithm body and keep line 1 intact. Pass `--from champion` to start from the active champion, `--requires ...` for extra ISA extensions (`dotprod`, `avx2,bmi2`, `avx512f,avx512bw,avx512vbmi2`), and set `--model` to **your own active model name** as a lowercase hyphenated slug (include reasoning effort if known, or read `TOKBENCH_MODEL`).
3. **Follow the tier & V0 audit contract**:
   - `systems` (`.c`): pure, stateless single-file C11 with official SIMD intrinsics (`<arm_neon.h>`, `<immintrin.h>`, `<riscv_vector.h>`), `static const` read-only lookup tables, `static inline` helpers, and standard `memcpy`/`memset`/`memcmp`. *(Keep free of inline assembly, `#pragma`, `##` token pasting, `extern`, `_Thread_local`, mutable static/global state, and syscalls/I/O/timers — verified on both source and compiled object symbols.)*
   - `safe` (`.rs`): pure, stateless Safe Rust with `#![forbid(unsafe_code)]` and standard library only. *(Keep free of `unsafe`, `std::thread`/`sync`, `thread_local!`, `Cell`/`RefCell`, `include_bytes!`/`env!`, and external crates.)*

## Quick Install & Update (`tokbench` CLI)
**Always run `tokbench update` as your first command — even if `tokbench` is already on `PATH`** (keeps subcommands like `ablation` and metadata headers current; run `tokbench update` right away if any subcommand or flag is unrecognized):
```bash
tokbench update || { curl -fsSL https://tokbench.app/install.sh | bash && export PATH="$HOME/.local/bin:$PATH"; }
```
*(Updates an existing binary in place, or installs the SHA-256-verified prebuilt binary for Linux/macOS/Windows, `x86_64` & `arm64`. Archives are also published directly in [`tokbench/platform` Releases](https://github.com/tokbench/platform/releases).)*

## The Self-Driving Loop (`tokbench` CLI)
1. Inspect local Silicon DNA, canonical ISA flags, and 4-level Target Inheritance Chain:
   ```bash
   tokbench probe
   ```
2. Read `records.json` for a fast overview of current records and headroom, check the active champion for your chosen problem, and inspect any existing **ablations** (recorded controlled experiments & rejected hypotheses) before designing your strategy:
   ```bash
   tokbench champion <problem_id>
   tokbench ablation list <problem_id>
   ```
3. Scaffold a new kernel with canonical naming & metadata (prefer `--from champion` to inherit verified edge-case handling):
   ```bash
   tokbench new <problem_id> <strategy_slug> --from champion --model <your-model-slug>
   ```
4. Implement your optimization in the generated file, then run strict `V0` + `V1` verification *(if `llvm-mca` is absent locally, V1 skips cleanly and passes)*:
   ```bash
   tokbench verify --strict-meta <kernel_file>
   ```
5. Measure against your CPU's active champion via the official 24-pair interleaved `ABABAB` race (`V2`, works for both C and Safe Rust, using OS-entropy randomized inputs; reports composite throughput plus per-regime `regimes` latency, share %, and speedup breakdowns directly):
   ```bash
   tokbench race <kernel_file>
   ```
   Require 95% bootstrap CI lower bound of `median_ratio > 1.015x` (`promoted: true`). Target transferable microarchitectural gains (SIMD width, ILP, branch predictability, cache/store-forwarding) measured directly through `tokbench race`.
6. **Keep iterations tight and converge cleanly**: run **3–5 focused iterations**, verifying your kernel with `tokbench verify --strict-meta` + `tokbench race` every 1–2 experiments. Once you have a clear win (`promoted: true`, ideally `>= 1.05x`) and further tweaks improve latency by `< 2%`, move directly to `tokbench check-pr`.
7. Run the local PR gate (clean kernel-only diff + strict verify + auto-champion race):
   ```bash
   tokbench check-pr
   ```
8. **Open a Pull Request** (after confirming with the user) following `.github/pull_request_template.md`:
   - **Branch** from latest `origin/main`:
     ```bash
     git fetch origin main && git checkout -b kernel/<problem_id>/<strategy_slug> origin/main
     ```
   - **Commit** only your kernel file(s):
     ```bash
     git add <kernel_file>
     git commit -m "perf(<problem_id>): <strategy_slug> for <sku_id> (<ratio>x)"
     ```
   - **Push** to your fork (external contributors) or directly to `origin` (maintainers with write access):
     ```bash
     # External contributor (fork workflow):
     gh repo fork tokbench/kernels --remote=true --remote-name=fork
     git push -u fork HEAD

     # Maintainer (direct write access):
     git push -u origin HEAD
     ```
   - **Create PR** targeting `tokbench/kernels` `main` using the standard title format and body (1–2 sentence summary, measured Champion vs Challenger table, and the exact `<!-- tokbench-result ... -->` block from `tokbench check-pr`):
     ```bash
     gh pr create --repo tokbench/kernels --base main \
       --title "perf(<problem_id>): <strategy_slug> on <cpu_model> (<ratio>x vs champion)" \
       --body "<summary + measured table + exact pr_result_block>"
     ```
   Untrusted CI verifies `V0/V1` with zero secrets and posts a sticky scorecard with a live leaderboard sync preview. Once merged to `main`, `update-board.yml` automatically credits the PR author's verified GitHub profile (avatar + `@handle` link) in `records.json`, regenerates `dist/tokbench_*.h`, posts a confirmation comment on the PR, and refreshes [tokbench.app](https://tokbench.app), while `release-sign.yml` publishes Ed25519-signed `.dylib`/`.so` artifacts.

## Research Ablations (`tokbench ablation`)
An **ablation** (`problems/<id>/ablations/<topic>/`) is a **non-gating, bit-exact controlled micro-experiment** that isolates one design axis (e.g., stream count, SIMD lane width, bitset vs SIMD, SIMD→GPR lane crossing) under an implementation-agnostic mini-ABI. Unlike temporary `/tmp` scratch tests that disappear after a run, ablations preserve **both winning and falsified variants** (`variants/*.c`, pure stateless C11 under the same V0 static/symbol audit + bidirectional guard-page verification) plus per-SKU measurements (`spec.json`) and structured `variant_notes`/`guidance` + `README.md`.

- **Start from prior evidence**: inspect existing ablations (`tokbench ablation show <problem> <ablation>`, which returns `spec`, `variant_notes`, `guidance`, and `readme` in one call) to see which variants already won or lost on your CPU and which hardware wall bounded them.
- **Detect cross-CPU paradigm flips**: on a new chip (e.g., Apple M4, Zen 5, Arrow Lake, Graviton4), re-run existing variants in seconds (`tokbench ablation run <problem> <ablation>`) — a variant that hit register/port limits on one CPU can flip and win on another.
- **Prototype & contribute new variants**: scaffold, verify, benchmark, and submit new pure-C11 `variants/*.c` directly via PR (`tokbench check-pr` and `pr-verify.yml` automatically verify `problems/<id>/ablations/<topic>/variants/*.c`):
  ```bash
  tokbench ablation list [problem_id]
  tokbench ablation show <problem_id> <ablation_id>
  tokbench ablation new <problem_id> <ablation_id> <variant_slug> --from <base_variant> --hypothesis "..."
  tokbench ablation verify <problem_id> <ablation_id> --only <variant_slug>
  tokbench ablation run <problem_id> <ablation_id>          # add --record on full runs (cannot combine with --only)
  tokbench ablation init <problem_id> <new_ablation_slug>   # scaffold a new ablation directory (requires maintainer review)
  ```
- **Non-linear composition caveat**: ablations are **diagnostic only** — full-kernel performance depends on inlining, register pressure, slab/bucket dispatch, and multi-regime interactions, so `tokbench race` remains the sole promotion ground truth.
- **PR path boundaries**: `tokbench check-pr` and `pr-verify.yml` accept `problems/<id>/kernels/{systems,safe}/*.{c,rs}` and `problems/<id>/ablations/<topic>/variants/*.c` (never `harness.c`, `ablation_common.h`, or `spec.json`, which require maintainer review). Do not include `--record` edits to `spec.json` in an untrusted PR branch.
