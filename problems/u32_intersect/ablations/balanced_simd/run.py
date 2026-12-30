#!/usr/bin/env python3
"""Compile and run all host-compatible variants of the balanced_simd ablation.

Usage:
    python3 problems/u32_intersect/ablations/balanced_simd/run.py
    python3 problems/u32_intersect/ablations/balanced_simd/run.py --only scalar,4u16_addp,4u8
"""
from __future__ import annotations

import argparse
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ABL_DIR = Path(__file__).resolve().parent
REPO_ROOT = ABL_DIR.parents[3]
CORE_DIR = REPO_ROOT / "core"
VARIANTS_DIR = ABL_DIR / "variants"

META_RE = re.compile(r"//\s*tokbench-ablation-meta:\s*(.+)")


def host_arch() -> str:
    m = platform.machine().lower()
    if m in ("arm64", "aarch64"):
        return "arm64"
    if m in ("x86_64", "amd64"):
        return "x86_64"
    return m


def parse_meta(path: Path) -> dict[str, str]:
    first = path.read_text(encoding="utf-8").splitlines()[0]
    m = META_RE.match(first)
    if not m:
        return {"arch": "any", "requires": "none", "variant": path.stem}
    out: dict[str, str] = {}
    for tok in re.findall(r'(\w+)=(?:"([^"]*)"|(\S+))', m.group(1)):
        out[tok[0]] = tok[1] or tok[2]
    out.setdefault("arch", "any")
    out.setdefault("requires", "none")
    out.setdefault("variant", path.stem)
    return out


def isa_flags(arch: str, requires_csv: str) -> list[str]:
    reqs = [r.strip() for r in requires_csv.split(",") if r.strip() and r.strip() != "none"]
    if arch == "x86_64":
        mapping = {
            "avx2": "-mavx2",
            "bmi2": "-mbmi2",
            "avx512f": "-mavx512f",
            "avx512bw": "-mavx512bw",
            "avx512vl": "-mavx512vl",
            "avx512vbmi": "-mavx512vbmi",
            "avx512vbmi2": "-mavx512vbmi2",
        }
        return [mapping[r] for r in reqs if r in mapping]
    return []


def main() -> int:
    ap = argparse.ArgumentParser(description="Run balanced_simd ablation variants on this CPU")
    ap.add_argument("--only", help="Comma-separated variant names to run (default: all host-compatible)")
    ap.add_argument("--json-out", type=Path, help="Optional path to write JSON output")
    args = ap.parse_args()

    cc = shutil.which("clang") or shutil.which("gcc")
    if not cc:
        sys.exit("error: clang or gcc not found in PATH")

    arch = host_arch()
    is_win = os.name == "nt"
    is_mac = sys.platform == "darwin"
    lib_ext = ".dll" if is_win else (".dylib" if is_mac else ".so")
    exe_ext = ".exe" if is_win else ""
    cpu_flag = "-march=native" if arch == "x86_64" else "-mcpu=native"

    only_set = {x.strip() for x in args.only.split(",") if x.strip()} if args.only else None

    # Sort so generic__scalar is always first (baseline anchor), then lexicographical
    candidates = sorted(VARIANTS_DIR.glob("*.c"), key=lambda p: (0 if p.name == "generic__scalar.c" else 1, p.name))
    selected: list[tuple[str, Path, dict[str, str]]] = []
    skipped: list[str] = []
    for p in candidates:
        meta = parse_meta(p)
        vname = meta["variant"]
        if only_set and vname not in only_set and p.stem not in only_set:
            continue
        varch = meta["arch"]
        if varch != "any" and varch != arch:
            skipped.append(f"{vname} (arch={varch})")
            continue
        selected.append((vname, p, meta))

    if skipped:
        print(f"Skipping incompatible variants for host arch={arch}: {', '.join(skipped)}", file=sys.stderr)
    if not selected:
        sys.exit("error: no compatible variants selected")

    with tempfile.TemporaryDirectory(prefix="tb_ablation_") as tmp:
        t = Path(tmp)
        harness_bin = t / f"harness{exe_ext}"
        h_cmd = [
            cc, "-std=c11", "-O3", cpu_flag,
            f"-I{CORE_DIR}", f"-I{REPO_ROOT}",
            str(ABL_DIR / "harness.c"),
            "-o", str(harness_bin),
        ]
        if is_win:
            h_cmd.insert(3, "-D_CRT_SECURE_NO_WARNINGS")
        else:
            h_cmd += ["-lm", "-ldl"]
        subprocess.run(h_cmd, check=True)

        run_args = [str(harness_bin)]
        for vname, vpath, meta in selected:
            lib_path = t / f"{vname}{lib_ext}"
            c_cmd = [
                cc, "-std=c11", "-O3", "-shared", cpu_flag,
                *isa_flags(arch, meta["requires"]),
                f"-I{CORE_DIR}", f"-I{ABL_DIR}",
                str(vpath), "-o", str(lib_path),
            ]
            if is_win:
                c_cmd.insert(3, "-D_CRT_SECURE_NO_WARNINGS")
            else:
                c_cmd.insert(3, "-fPIC")
                c_cmd += ["-lm"]
            subprocess.run(c_cmd, check=True)
            run_args.append(f"{vname}={lib_path}")

        proc = subprocess.run(run_args, capture_output=True, text=True)
        if proc.stderr:
            sys.stderr.write(proc.stderr)
        if proc.returncode != 0:
            if proc.stdout:
                sys.stdout.write(proc.stdout)
            return proc.returncode
        if args.json_out:
            args.json_out.write_text(proc.stdout, encoding="utf-8")
        sys.stdout.write(proc.stdout)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
