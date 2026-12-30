#!/usr/bin/env python3
"""Measure a verified C kernel via problems/<id>/bench.c and update records.json.

Example:
  python3 scripts/update_records.py \
    --chip "Apple M3 Pro" --sku apple_m3_pro_6p6e_arm64 \
    --problem utf8_validate \
    --kernel problems/utf8_validate/kernels/systems/apple_m3_pro_6p6e_arm64__neon_unroll64.c \
    --holder TokBench
"""

from __future__ import annotations

import argparse
import json
import platform
import shutil
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CORE = ROOT / "core"
RECORDS_PATH = ROOT / "records.json"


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
        p50_ms = round(float(data["p50_ns"]) / 1e6, 2)
        return p50_ms, data


def main() -> int:
    ap = argparse.ArgumentParser(description="Update records.json from a verified bench.c measurement")
    ap.add_argument("--chip", required=True, help="Display chip name (e.g. 'Apple M3 Pro')")
    ap.add_argument("--sku", default=None, help="Canonical sku_id (e.g. apple_m3_pro_6p6e_arm64)")
    ap.add_argument("--problem", required=True)
    ap.add_argument("--kernel", required=True, help="Path to verified systems .c kernel")
    ap.add_argument("--holder", required=True, help="Record holder display name or @handle")
    ap.add_argument("--force", action="store_true", help="Update even if slower than existing record")
    args = ap.parse_args()

    kpath = Path(args.kernel)
    if not kpath.is_file():
        kpath = ROOT / args.kernel
    if not kpath.is_file():
        raise SystemExit(f"Kernel not found: {args.kernel}")

    # Run baseline and challenger measurements
    base_ms, _ = run_bench_p50_ms(args.problem, ROOT / "problems" / args.problem / "kernels" / "baseline.c")
    new_ms, raw = run_bench_p50_ms(args.problem, kpath)
    print(f"[BENCH] {args.problem}: baseline p50={base_ms:.2f} ms | {kpath.name} p50={new_ms:.2f} ms ({base_ms / max(new_ms, 1e-6):.1f}x)")

    board = json.loads(RECORDS_PATH.read_text(encoding="utf-8"))
    chip_entry = next((c for c in board["chips"] if c["name"] == args.chip), None)
    if chip_entry is None:
        chip_entry = {"name": args.chip, "sku_id": args.sku, "records": {}}
        board["chips"].append(chip_entry)
    elif args.sku:
        chip_entry["sku_id"] = args.sku

    prev = chip_entry["records"].get(args.problem)
    if prev and new_ms >= prev["ms"] and not args.force:
        print(f"Existing record ({prev['ms']:.2f} ms by {prev['holder']}) is already faster or equal; skipping (pass --force to override).")
        return 0

    chip_entry["records"][args.problem] = {
        "ms": new_ms,
        "baseline_ms": base_ms,
        "holder": args.holder,
        "kernel": kpath.name,
    }
    RECORDS_PATH.write_text(json.dumps(board, indent=2) + "\n", encoding="utf-8")
    print(f"Updated {RECORDS_PATH} -> {args.chip} / {args.problem} = {new_ms:.2f} ms ({kpath.name})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
