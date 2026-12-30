#!/usr/bin/env python3
"""Standalone V0 (Correctness + Guard Page + Safe Rust) & V1 (llvm-mca) verifier for peakbench-kernels CI."""

from __future__ import annotations

import json
import re
import secrets
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CORE = ROOT / "core"

C_BANNED = [
    (r"#\s*include\s*[<\"](?:stdio|stdlib|unistd|fcntl|dlfcn|pthread|signal|time|sys/)", "Banned system/IO/timing header"),
    (r"\b(?:system|popen|fork|exec[lv]\w*|dlopen|mmap|mprotect|fopen|open|read|write|socket|connect)\s*\(", "Banned syscall/IO call"),
    (r"\b(?:clock_gettime|gettimeofday|mach_absolute_time|mach_continuous_time|__rdtsc|rdtsc)\b", "Banned timer access"),
    (r"\b(?:__asm__|__asm|\basm\b)\s*(?:volatile\s*)?\(", "Inline assembly forbidden in Systems tier (use Metal tier v1.1)"),
    (r"#\s*include\s*[\"<].*reference\.h", "Banned reference.h include"),
    (r"\b__attribute__\s*\(\s*\(\s*constructor", "Banned constructor attribute"),
]

RUST_BANNED = [
    (r"\bunsafe\b", "Unsafe keyword forbidden in Safe Rust tier"),
    (r"\b(?:std::fs|std::net|std::process|std::time|std::env|std::os|std::ffi)\b", "Banned std I/O/OS/time module"),
    (r"\bextern\s+\"C\"", "Direct extern C forbidden in Safe Rust kernel (provided by frozen bridge)"),
    (r"\b(?:OnceLock|LazyLock|Mutex|RwLock|Atomic\w+)\b", "Mutable global/atomic state forbidden in Safe kernel"),
]


def strip_comments(src: str) -> str:
    s = re.sub(r"/\*.*?\*/", "", src, flags=re.S)
    return re.sub(r"//.*", "", s)


def static_audit_c(path: Path) -> list[str]:
    cleaned = strip_comments(path.read_text(encoding="utf-8"))
    errs = [reason for pat, reason in C_BANNED if re.search(pat, cleaned)]
    for line in cleaned.splitlines():
        st = line.strip()
        if st.startswith("static ") and not st.startswith("static inline ") and not st.startswith("static const "):
            if "(" not in st:
                errs.append(f"Mutable static variable forbidden: {st[:60]}")
    return errs


def static_audit_rust(path: Path) -> list[str]:
    cleaned = strip_comments(path.read_text(encoding="utf-8"))
    errs = [reason for pat, reason in RUST_BANNED if re.search(pat, cleaned)]
    if "#![forbid(unsafe_code)]" not in path.read_text(encoding="utf-8"):
        errs.append("Safe Rust kernel must declare `#![forbid(unsafe_code)]` at crate root")
    return errs


def infer_problem_and_tier(path: Path) -> tuple[str, str]:
    parts = path.resolve().parts
    idx = parts.index("problems")
    prob = parts[idx + 1]
    if path.suffix == ".rs":
        return prob, "safe"
    return prob, "systems"


def compile_and_run(cmd: list[str], cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    res = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    if res.returncode != 0 and "-mcpu=native" in cmd and "-mcpu=native" in res.stderr:
        cmd2 = ["-march=native" if c == "-mcpu=native" else c for c in cmd]
        res = subprocess.run(cmd2, cwd=cwd, capture_output=True, text=True)
    return res


def verify_one(kernel_path: Path) -> dict:
    prob, tier = infer_problem_and_tier(kernel_path)
    pdir = ROOT / "problems" / prob
    verifier_c = pdir / "verifier.c"
    seed1 = f"{secrets.randbits(64):016x}"
    seed2 = f"{secrets.randbits(64):016x}"
    cc = shutil.which("clang") or shutil.which("gcc")
    if not cc:
        raise RuntimeError("clang or gcc required")

    if tier == "systems":
        errs = static_audit_c(kernel_path)
        if errs:
            return {"ok": False, "kernel": str(kernel_path), "tier": tier, "stage": "static_audit", "errors": errs}

        with tempfile.TemporaryDirectory(prefix="pb_ci_c_") as tmp:
            t = Path(tmp)
            san_bin = t / "v_san"
            opt_bin = t / "v_opt"

            c1 = compile_and_run([
                cc, "-std=c11", "-O1", "-g", "-mcpu=native",
                "-fsanitize=address,undefined", "-fno-sanitize-recover=all", "-fno-omit-frame-pointer",
                f"-I{CORE}", f"-I{pdir}", str(verifier_c), str(kernel_path), "-lm", "-o", str(san_bin),
            ])
            if c1.returncode != 0:
                return {"ok": False, "kernel": str(kernel_path), "stage": "compile_san", "stderr": c1.stderr}
            r1 = subprocess.run([str(san_bin), seed1], capture_output=True, text=True, timeout=60)
            if r1.returncode != 0:
                return {"ok": False, "kernel": str(kernel_path), "stage": "run_san", "stderr": r1.stderr or r1.stdout}

            c2 = compile_and_run([
                cc, "-std=c11", "-O3", "-mcpu=native",
                f"-I{CORE}", f"-I{pdir}", str(verifier_c), str(kernel_path), "-lm", "-o", str(opt_bin),
            ])
            if c2.returncode != 0:
                return {"ok": False, "kernel": str(kernel_path), "stage": "compile_opt", "stderr": c2.stderr}
            r2 = subprocess.run([str(opt_bin), seed2], capture_output=True, text=True, timeout=60)
            if r2.returncode != 0:
                return {"ok": False, "kernel": str(kernel_path), "stage": "run_opt", "stderr": r2.stderr or r2.stdout}

            v1_note = "llvm-mca not installed (skipped locally)"
            if shutil.which("llvm-mca"):
                asm_s = t / "k.s"
                compile_and_run([cc, "-std=c11", "-O3", "-mcpu=native", "-S", f"-I{CORE}", str(kernel_path), "-o", str(asm_s)])
                mca = subprocess.run(["llvm-mca", str(asm_s)], capture_output=True, text=True, timeout=30)
                if mca.returncode == 0:
                    for ln in mca.stdout.splitlines():
                        if "Block RThroughput" in ln or "IPC:" in ln:
                            v1_note = ln.strip()
                            break

        return {"ok": True, "problem": prob, "tier": "systems", "kernel": kernel_path.name, "rung": "V0", "v1": v1_note}

    # Tier == safe (Rust #![forbid(unsafe_code)])
    errs = static_audit_rust(kernel_path)
    if errs:
        return {"ok": False, "kernel": str(kernel_path), "tier": tier, "stage": "static_audit", "errors": errs}

    rustc = shutil.which("rustc")
    if not rustc:
        return {"ok": False, "kernel": str(kernel_path), "tier": tier, "stage": "toolchain", "errors": ["rustc not found"]}

    bridge = CORE / "safe_ffi" / f"{prob}_bridge.rs"
    with tempfile.TemporaryDirectory(prefix="pb_ci_rs_") as tmp:
        t = Path(tmp)
        rlib = t / "libpb_kernel.rlib"
        alib = t / "libpb_bridge.a"
        vbin = t / "v_rs"

        # Step 1: Compile submitted kernel with compiler-enforced `-F unsafe_code` (cannot be bypassed!)
        rc1 = subprocess.run([
            rustc, "--edition=2024", "--crate-name=pb_kernel", "--crate-type=rlib",
            "-C", "opt-level=3", "-C", "target-cpu=native", "-F", "unsafe_code",
            str(kernel_path), "-o", str(rlib),
        ], capture_output=True, text=True)
        if rc1.returncode != 0:
            return {"ok": False, "kernel": str(kernel_path), "tier": tier, "stage": "rustc_safe_kernel", "stderr": rc1.stderr}

        # Step 2: Link frozen FFI bridge into a C-ABI staticlib
        rc2 = subprocess.run([
            rustc, "--edition=2024", "--crate-name=pb_bridge", "--crate-type=staticlib",
            "-C", "opt-level=3", "-C", "target-cpu=native",
            "--extern", f"pb_kernel={rlib}", str(bridge), "-o", str(alib),
        ], capture_output=True, text=True)
        if rc2.returncode != 0:
            return {"ok": False, "kernel": str(kernel_path), "tier": tier, "stage": "rustc_bridge", "stderr": rc2.stderr}

        # Step 3: Link against the exact same frozen C guard-page blind verifier
        c3 = compile_and_run([
            cc, "-std=c11", "-O2", "-mcpu=native",
            f"-I{CORE}", f"-I{pdir}", str(verifier_c), str(alib), "-lm", "-lpthread", "-ldl", "-o", str(vbin),
        ])
        if c3.returncode != 0:
            return {"ok": False, "kernel": str(kernel_path), "tier": tier, "stage": "link_verifier", "stderr": c3.stderr}

        for sd in (seed1, seed2):
            run = subprocess.run([str(vbin), sd], capture_output=True, text=True, timeout=60)
            if run.returncode != 0:
                return {"ok": False, "kernel": str(kernel_path), "tier": tier, "stage": "run_verifier", "stderr": run.stderr or run.stdout}

    return {"ok": True, "problem": prob, "tier": "safe", "kernel": kernel_path.name, "rung": "V0", "guarantee": "rustc -F unsafe_code + guard_page"}


def main() -> int:
    targets = [Path(a) for a in sys.argv[1:]]
    if not targets:
        # Default: verify every kernel in the repo
        targets = sorted((ROOT / "problems").rglob("kernels/**/*.c")) + sorted((ROOT / "problems").rglob("kernels/**/*.rs"))
    results = []
    failed = 0
    for kp in targets:
        res = verify_one(kp)
        results.append(res)
        status = "PASS" if res["ok"] else "FAIL"
        print(f"[{status}] {res.get('problem','?'):16s} | {res.get('tier','?'):7s} | {kp.name}")
        if not res["ok"]:
            failed += 1
            print(json.dumps(res, indent=2), file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
