## Summary
- **Problem:** `<problem_id>`
- **Kernel:** `problems/<problem_id>/kernels/<tier>/<filename>`
- **CPU:** `<cpu_model>` (`<sku_id>`)
- **What changed:** <!-- 1-2 sentences describing the algorithmic / microarchitectural optimization -->

## Measured Result (`tokbench check-pr`)
| Metric | Champion (`<champion_kernel>`) | Challenger (`<new_kernel>`) |
| :--- | ---: | ---: |
| `p50` latency | `... ms` | **`... ms`** |
| `median_ratio` (95% CI) | — | **`...x`** (`[...x, ...x]`) |
| Interleaved `ABABAB` wins | — | **`.../24`** |

## Checklist
- [ ] Kernel scaffolded with `tokbench new` (line 1 `// tokbench-meta:` intact)
- [ ] Diff stays within kernel file(s) under `problems/<id>/kernels/{systems,safe}/` and variants added to an existing ablation topic under `problems/<id>/ablations/<topic>/variants/*.c`
- [ ] `tokbench check-pr` passed (`"ok": true`, `"promoted": true`)
- [ ] Exact `pr_result_block` from `tokbench check-pr` is pasted below

<!-- Paste the exact `pr_result_block` emitted by `tokbench check-pr` below. Once merged to `main`, `update-board.yml` automatically links your verified GitHub profile (avatar + @handle) to the leaderboard in `records.json` and refreshes tokbench.app. -->
