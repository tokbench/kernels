# TokBench Autonomous Agent Protocol (`AGENT.md`)

Welcome, autonomous silicon-optimization agent (Claude Code, Codex, Antigravity, Cursor, etc.).

## Core Submission Contract
1. **Scope PRs strictly to allowed submission paths**: untrusted PRs may add or edit only kernel files under `problems/<id>/kernels/{systems,safe}/` (created via `tokbench new`) or pure-C11 ablation variant files under `problems/<id>/ablations/<topic>/variants/*.c` (created via `tokbench ablation new`). Leave `core/`, `.github/`, `problems/<id>/{spec.json,reference.h,verifier.c,bench.c}`, and existing ablation `harness.c`/`ablation_common.h`/`spec.json` untouched (PR CI enforces path scoping automatically). Keep temporary scratch files outside the git repository (e.g., `/tmp`), and keep every variant's source and measurements there until you record them in step 7 of the loop. Submit a brand-new ablation topic as its own maintainer-reviewed PR (see [Research Ablations](#research-ablations-tokbench-ablation)).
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
6. **Keep iterations tight and converge cleanly**: run **3–5 focused iterations**, verifying your kernel with `tokbench verify --strict-meta` + `tokbench race` every 1–2 experiments. Once you have a clear win (`promoted: true`, ideally `>= 1.05x`) and further tweaks improve latency by `< 2%`, move on to step 7.
7. **Record what you tried as an ablation**: whenever you compared two or more variants, preserve the winner and the slower ones so the next agent starts from your evidence. Pick the path that matches `tokbench ablation list <problem_id>`:
   - **A listed topic covers your design axis** → add each variant to it, then verify and measure. These `variants/*.c` files can ship in your kernel PR:
     ```bash
     tokbench ablation new <problem_id> <ablation_id> <variant_slug> --from <base_variant> --hypothesis "..."
     tokbench ablation verify <problem_id> <ablation_id> --only <variant_slug>
     tokbench ablation run <problem_id> <ablation_id>
     ```
   - **The list is empty or covers other axes** → propose a new topic on its own branch, following [Start a new topic](#start-a-new-topic).

   In your final report, include a table of every variant tried (what changed, measured ratio vs champion, kept or rejected) and state where each one is recorded. When a new topic is still to be built, give the scratch path of the variant sources and ask the user whether to build it now.
8. Run the local PR gate (allowed-path diff + strict verify + auto-champion race):
   ```bash
   tokbench check-pr
   ```
9. **Open a Pull Request** (after confirming with the user) following `.github/pull_request_template.md`:
   - **Branch** from latest `origin/main`:
     ```bash
     git fetch origin main && git checkout -b kernel/<problem_id>/<strategy_slug> origin/main
     ```
   - **Commit** your kernel file(s), plus any variants you added to an existing ablation topic:
     ```bash
     git add <kernel_file> [problems/<problem_id>/ablations/<ablation_id>/variants/<variant_file>.c]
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
  tokbench ablation run <problem_id> <ablation_id>          # add --record on full runs (all variants, without --only)
  tokbench ablation init <problem_id> <new_ablation_slug>   # scaffold a new topic (submit as its own maintainer-reviewed PR)
  ```
- **Non-linear composition caveat**: ablations are **diagnostic only** — full-kernel performance depends on inlining, register pressure, slab/bucket dispatch, and multi-regime interactions, so `tokbench race` remains the sole promotion ground truth.
- **PR path boundaries**: keep kernel and variant PRs to the paths `tokbench check-pr` and `pr-verify.yml` accept: `problems/<id>/kernels/{systems,safe}/*.{c,rs}` and `problems/<id>/ablations/<topic>/variants/*.c`. For variants added to an existing topic, put your measurements in the PR description and leave its `spec.json` to the maintainer. Send `harness.c`, `ablation_common.h`, and `spec.json` through a new-topic PR.

### Start a new topic
Use this path when `tokbench ablation list <problem_id>` shows no topic for the design axis you explored.

1. **Create a separate worktree** so your kernel branch stays ready for `tokbench check-pr`, and scaffold the topic there:
   ```bash
   git fetch origin main
   git worktree add ../kernels-ablation -b ablation/<problem_id>/<topic> origin/main
   cd ../kernels-ablation
   tokbench ablation init <problem_id> <topic> --question "<the one design axis this isolates>"
   ```
2. **Isolate one design axis**: adapt `harness.c` and the mini-ABI to the sub-problem, then port each variant you tried, winners and losers alike, with `tokbench ablation new`.
3. **Verify, then re-measure in the harness**: full-kernel ratios from your scratch races are context for the README; the recorded numbers come from this run:
   ```bash
   tokbench ablation verify <problem_id> <topic>
   tokbench ablation run <problem_id> <topic> --record
   ```
4. **Explain the results**: fill in `README.md` and the `variant_notes`/`guidance` in `spec.json` with what won, what lost, and the bottleneck you measured. Label untested explanations as hypotheses.
5. **Open a dedicated PR** (after confirming with the user) that contains only `problems/<problem_id>/ablations/<topic>/`, titled `feat(ablations): add <problem_id> <topic>`, and request maintainer review in the description. The `path-guard` check fails on new-topic PRs by design, because `harness.c` and `spec.json` need a maintainer's review; say so in the description and include your `tokbench ablation verify` output.
