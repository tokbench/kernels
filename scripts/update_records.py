#!/usr/bin/env python3
"""Update records.json either from a local bench.c measurement or a merged PR's tokbench-result block.

Examples:
  # Local measurement:
  python3 scripts/update_records.py \
    --chip "Apple M3 Pro" --sku apple_m3_pro_6p6e_arm64 \
    --problem utf8_validate \
    --kernel problems/utf8_validate/kernels/systems/apple_m3_pro_6p6e_arm64__neon_unroll64.c \
    --holder TokBench

  # GitOps PR-merge update:
  python3 scripts/update_records.py \
    --from-pr-body /tmp/pr_body.txt \
    --changed-files /tmp/pr_files.txt \
    --pr-author alice \
    --verification self_reported
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CORE = ROOT / "core"
RECORDS_PATH = ROOT / "records.json"

PR_RESULT_RE = re.compile(r"<!--\s*tokbench-result\s*(\{.*?\})\s*-->", re.S)
SYSTEMS_KERNEL_PATH_RE = re.compile(r"^problems/([a-z0-9_]+)/kernels/systems/([a-z0-9_]+\.c)$")


def sanitize_label(text: str, max_len: int) -> str:
    cleaned = re.sub(r"[\x00-\x1f\x7f<>`]", "", text).strip()
    return cleaned[:max_len]


def round_ms(val: float) -> float:
    return round(val, 3) if val < 0.1 else round(val, 2)


def run_bench_p50_ms(problem: str, kernel_path: Path) -> tuple[float, dict]:
    pdir = ROOT / "problems" / problem
    bench_c = pdir / "bench.c"
    cc = shutil.which("clang") or shutil.which("gcc")
    if not cc:
        raise RuntimeError("clang or gcc required")
    cpu_flag = "-march=native" if platform.machine().lower() in {"x86_64", "amd64"} else "-mcpu=native"

    with tempfile.TemporaryDirectory(prefix="tb_rec_") as tmp:
        b = Path(tmp) / "bench"
        cmd = [
            cc, "-std=c11", "-O3", cpu_flag,
            f"-I{CORE}", f"-I{pdir}",
            str(bench_c), str(kernel_path), "-lm", "-lpthread", "-o", str(b),
        ]
        subprocess.run(cmd, check=True)
        out = subprocess.run([str(b)], capture_output=True, text=True, check=True).stdout
        data = json.loads(out)
        p50_ms = round_ms(float(data["p50_ns"]) / 1e6)
        return p50_ms, data


def find_or_create_chip(board: dict, chip_name: str, sku_id: str | None) -> dict:
    sku = (sku_id or "").strip() or None
    if sku:
        for c in board["chips"]:
            if c.get("sku_id") == sku:
                return c
    norm_name = chip_name.strip().lower()
    for c in board["chips"]:
        if c["name"].strip().lower() == norm_name:
            if sku and not c.get("sku_id"):
                c["sku_id"] = sku
            return c
    entry = {"name": chip_name.strip(), "sku_id": sku, "records": {}}
    board["chips"].append(entry)
    return entry


def apply_pr_body(
    board: dict,
    body_text: str,
    *,
    pr_author: str | None,
    changed_files: set[str] | None,
    verification: str,
    force: bool,
    repo_root: Path = ROOT,
) -> tuple[bool, list[str]]:
    match = PR_RESULT_RE.search(body_text)
    if not match:
        return False, ["No <!-- tokbench-result ... --> block found in PR body; skipping."]

    try:
        payload = json.loads(match.group(1))
    except json.JSONDecodeError as exc:
        return False, [f"Malformed JSON in <!-- tokbench-result --> block: {exc}"]

    if not isinstance(payload, dict) or payload.get("schema_version") != 1:
        return False, ["Unsupported tokbench-result schema_version (expected 1); skipping."]

    cpu_model = sanitize_label(str(payload.get("cpu_model") or ""), 80)
    sku_id = sanitize_label(str(payload.get("sku_id") or ""), 80) or None
    results = payload.get("results")
    if not cpu_model or not isinstance(results, list):
        return False, ["Missing cpu_model or results array in tokbench-result; skipping."]

    known_problems = {p["id"] for p in board.get("problems", []) if isinstance(p, dict) and p.get("id")}
    notes: list[str] = []
    updated = False

    for item in results:
        if not isinstance(item, dict):
            continue
        if not item.get("promoted"):
            notes.append(f"Skip {item.get('kernel', '?')}: not promoted")
            continue
        if item.get("tier") != "systems":
            notes.append(f"Skip {item.get('kernel', '?')}: tier={item.get('tier')} (board tracks systems tier)")
            continue

        rel_path = str(item.get("path") or "").replace("\\", "/").lstrip("./")
        m = SYSTEMS_KERNEL_PATH_RE.fullmatch(rel_path)
        if not m:
            notes.append(f"Reject `{rel_path}`: invalid systems kernel path")
            continue
        prob_from_path, kernel_name = m.group(1), m.group(2)
        problem = str(item.get("problem") or prob_from_path).strip()
        if problem != prob_from_path or problem not in known_problems:
            notes.append(f"Reject `{rel_path}`: unknown or mismatched problem `{problem}`")
            continue
        if changed_files is not None and rel_path not in changed_files:
            notes.append(f"Reject `{rel_path}`: file was not modified in this merged PR")
            continue
        if not (repo_root / rel_path).is_file():
            notes.append(f"Reject `{rel_path}`: file does not exist on main")
            continue

        raw_ms = item.get("ms")
        if not isinstance(raw_ms, (int, float)) or not math.isfinite(raw_ms) or raw_ms < 0.001 or raw_ms > 600000.0:
            notes.append(f"Reject `{rel_path}`: implausible ms `{raw_ms}`")
            continue
        raw_pairs = item.get("pairs")
        if raw_pairs is not None and (not isinstance(raw_pairs, int) or raw_pairs < 20):
            notes.append(f"Reject `{rel_path}`: insufficient ABABAB pairs `{raw_pairs}` (min 20)")
            continue
        raw_ci_lo = item.get("ci95_low")
        if raw_ci_lo is not None and (not isinstance(raw_ci_lo, (int, float)) or not math.isfinite(raw_ci_lo) or raw_ci_lo <= 1.015):
            notes.append(f"Reject `{rel_path}`: ci95_low `{raw_ci_lo}` does not clear 1.015 promotion threshold")
            continue
        new_ms = round_ms(float(raw_ms))

        chip_entry = find_or_create_chip(board, cpu_model, sku_id)
        prev = chip_entry["records"].get(problem)
        if prev and new_ms >= float(prev["ms"]) and not force:
            notes.append(
                f"Keep existing {chip_entry['name']} / {problem}: {prev['ms']} ms <= {new_ms} ms"
            )
            continue

        raw_base = item.get("baseline_ms")
        baseline_ms: float | None = None
        if isinstance(raw_base, (int, float)) and math.isfinite(raw_base) and 0.001 <= raw_base <= 600000.0:
            baseline_ms = round_ms(float(raw_base))
        elif prev and isinstance(prev.get("baseline_ms"), (int, float)):
            baseline_ms = float(prev["baseline_ms"])

        author_raw = sanitize_label(str(item.get("author") or ""), 40)
        if author_raw and author_raw not in {"@local", "local", "unknown", "@unknown"}:
            holder = author_raw
        elif pr_author:
            safe_pr_author = sanitize_label(pr_author, 39)
            holder = safe_pr_author if safe_pr_author.startswith("@") else f"@{safe_pr_author}"
        else:
            holder = "community"

        record: dict[str, object] = {"ms": new_ms}
        if baseline_ms is not None:
            record["baseline_ms"] = baseline_ms
        record["holder"] = holder
        record["kernel"] = kernel_name
        record["verification"] = verification

        chip_entry["records"][problem] = record
        updated = True
        notes.append(f"Updated {chip_entry['name']} / {problem} -> {new_ms} ms ({kernel_name}, {holder}, {verification})")

    return updated, notes


def main() -> int:
    ap = argparse.ArgumentParser(description="Update records.json from local bench.c or merged PR tokbench-result")
    ap.add_argument("--records", default=str(RECORDS_PATH), help="Path to records.json")
    ap.add_argument("--from-pr-body", help="Path to file containing merged PR body markdown")
    ap.add_argument("--changed-files", help="Optional newline-separated file list from the merged PR")
    ap.add_argument("--pr-author", default=None, help="GitHub login of PR author (fallback holder)")
    ap.add_argument(
        "--verification",
        choices=["self_reported", "lab_verified"],
        default="self_reported",
        help="Verification badge stored on PR-derived records",
    )
    ap.add_argument("--chip", help="Display chip name (e.g. 'Apple M3 Pro') for local bench mode")
    ap.add_argument("--sku", default=None, help="Canonical sku_id (e.g. apple_m3_pro_6p6e_arm64)")
    ap.add_argument("--problem", help="Problem ID for local bench mode")
    ap.add_argument("--kernel", help="Path to verified systems .c kernel for local bench mode")
    ap.add_argument("--holder", help="Record holder display name or @handle for local bench mode")
    ap.add_argument("--force", action="store_true", help="Update even if slower than existing record")
    ap.add_argument("--dry-run", action="store_true", help="Print planned changes without writing records.json")
    args = ap.parse_args()

    records_path = Path(args.records)
    board = json.loads(records_path.read_text(encoding="utf-8"))

    if args.from_pr_body:
        body_text = Path(args.from_pr_body).read_text(encoding="utf-8")
        changed_set: set[str] | None = None
        if args.changed_files:
            changed_set = {
                line.strip().replace("\\", "/").lstrip("./")
                for line in Path(args.changed_files).read_text(encoding="utf-8").splitlines()
                if line.strip()
            }
        updated, notes = apply_pr_body(
            board,
            body_text,
            pr_author=args.pr_author,
            changed_files=changed_set,
            verification=args.verification,
            force=args.force,
        )
        for note in notes:
            print(f"[BOARD] {note}")
        if updated and not args.dry_run:
            records_path.write_text(json.dumps(board, indent=2) + "\n", encoding="utf-8")
            print(f"[BOARD] Wrote {records_path}")
        return 0

    if not all([args.chip, args.problem, args.kernel, args.holder]):
        ap.error("Provide either --from-pr-body or all of --chip, --problem, --kernel, --holder")

    kpath = Path(args.kernel)
    if not kpath.is_file():
        kpath = ROOT / args.kernel
    if not kpath.is_file():
        raise SystemExit(f"Kernel not found: {args.kernel}")

    # Run baseline and challenger measurements
    base_ms, _ = run_bench_p50_ms(args.problem, ROOT / "problems" / args.problem / "kernels" / "baseline.c")
    new_ms, _ = run_bench_p50_ms(args.problem, kpath)
    print(f"[BENCH] {args.problem}: baseline p50={base_ms:.2f} ms | {kpath.name} p50={new_ms:.2f} ms ({base_ms / max(new_ms, 1e-6):.1f}x)")

    chip_entry = find_or_create_chip(board, args.chip, args.sku)
    prev = chip_entry["records"].get(args.problem)
    if prev and new_ms >= prev["ms"] and not args.force:
        print(f"Existing record ({prev['ms']:.2f} ms by {prev['holder']}) is already faster or equal; skipping (pass --force to override).")
        return 0

    chip_entry["records"][args.problem] = {
        "ms": new_ms,
        "baseline_ms": base_ms,
        "holder": args.holder,
        "kernel": kpath.name,
        "verification": args.verification,
    }
    if not args.dry_run:
        records_path.write_text(json.dumps(board, indent=2) + "\n", encoding="utf-8")
    print(f"Updated {records_path} -> {args.chip} / {args.problem} = {new_ms:.2f} ms ({kpath.name})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
