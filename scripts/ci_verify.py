#!/usr/bin/env python3
"""Standalone V0 (Correctness + Guard Page + Safe Rust) & V1 (llvm-mca) verifier for tokbench-kernels CI."""

from __future__ import annotations

import argparse
import json
import platform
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
    if res.returncode != 0 and "-mcpu=native" in cmd and ("-mcpu=" in res.stderr or "-mcpu=native" in res.stderr):
        cmd2 = ["-march=native" if c == "-mcpu=native" else c for c in cmd]
        res = subprocess.run(cmd2, cwd=cwd, capture_output=True, text=True)
    return res


def parse_tokbench_meta(path: Path) -> dict[str, str] | None:
    for line in path.read_text(encoding="utf-8").splitlines()[:5]:
        st = line.strip()
        if st.startswith("// tokbench-meta:") or st.startswith("//tokbench-meta:"):
            rest = st.split(":", 1)[1].strip()
            kv: dict[str, str] = {}
            for tok in rest.split():
                if "=" in tok:
                    k, v = tok.split("=", 1)
                    kv[k.strip().lower()] = v.strip()
            return kv
    return None


def validate_tokbench_meta(path: Path, tier: str, strict: bool) -> list[str]:
    if path.name == "baseline.c":
        return []
    meta = parse_tokbench_meta(path)
    errs: list[str] = []
    expected_ext = ".rs" if tier == "safe" else ".c"
    if not re.fullmatch(r"[a-z0-9_]+" + re.escape(expected_ext), path.name):
        errs.append(f"Filename `{path.name}` must match `^[a-z0-9_]+{expected_ext}$`")
    if not strict:
        return errs
    if meta is None:
        errs.append("Missing `// tokbench-meta:` header on line 1 (create kernels via `tokbench new`)")
        return errs
    if meta.get("tier") != tier:
        errs.append(f"Metadata `tier={meta.get('tier')}` does not match directory tier `{tier}`")
    target = meta.get("target", "")
    if not (target == "generic" or target.startswith(("sku:", "microarch:", "isa:"))):
        errs.append(f"Metadata `target={target}` must be `generic` or prefixed with `sku:`, `microarch:`, or `isa:`")
    arch = meta.get("arch", "")
    if arch not in {"arm64", "x86_64", "riscv64", "powerpc64", "s390x", "any"}:
        errs.append(f"Metadata `arch={arch}` must be `arm64`, `x86_64`, `riscv64`, `powerpc64`, `s390x`, or `any`")
    if "requires" not in meta:
        errs.append("Metadata must declare `requires=...` (or `requires=none`)")
    if not meta.get("model") or meta.get("model") == "<your-model>":
        errs.append("Metadata `model` must be non-empty")
    if not meta.get("author") or meta.get("author") in {"@<handle>", "@yourhandle"}:
        errs.append("Metadata `author` must be a concrete handle")
    return errs


def isa_flags_from_meta(meta: dict[str, str] | None) -> list[str]:
    if not meta:
        return []
    arch = meta.get("arch", "")
    reqs = [r.strip().lower() for r in meta.get("requires", "").split(",") if r.strip() and r.strip().lower() != "none"]
    if arch == "x86_64":
        x86_map = {
            "sse4_2": "-msse4.2", "popcnt": "-mpopcnt", "aes": "-maes",
            "pclmulqdq": "-mpclmul", "sha": "-msha", "avx": "-mavx",
            "avx2": "-mavx2", "fma": "-mfma", "bmi1": "-mbmi", "bmi2": "-mbmi2",
            "avx_vnni": "-mavxvnni", "avx512f": "-mavx512f", "avx512bw": "-mavx512bw",
            "avx512cd": "-mavx512cd", "avx512dq": "-mavx512dq", "avx512vl": "-mavx512vl",
            "avx512vnni": "-mavx512vnni", "avx512vbmi": "-mavx512vbmi",
            "avx512vbmi2": "-mavx512vbmi2", "avx512vpopcntdq": "-mavx512vpopcntdq",
            "avx512bf16": "-mavx512bf16",
        }
        return [x86_map[r] for r in reqs if r in x86_map]
    if arch == "arm64" and platform.system().lower() != "darwin":
        arm_map = {
            "fp16": "fp16", "dotprod": "dotprod", "i8mm": "i8mm", "bf16": "bf16",
            "sve": "sve", "sve2": "sve2", "sme": "sme", "sme2": "sme2",
            "crc32": "crc", "aes": "crypto", "pmull": "crypto", "sha3": "sha3",
        }
        exts = sorted({arm_map[r] for r in reqs if r in arm_map})
        if exts:
            return [f"-march=armv8.2-a+{'+'.join(exts)}"]
    return []


def host_arch() -> str:
    m = platform.machine().lower()
    if m in {"aarch64", "arm64"}:
        return "arm64"
    if m in {"x86_64", "amd64", "x64"}:
        return "x86_64"
    return m


def verify_one(kernel_path: Path, strict_meta: bool = False, skip_incompatible_arch: bool = False) -> dict:
    prob, tier = infer_problem_and_tier(kernel_path)
    meta_errs = validate_tokbench_meta(kernel_path, tier, strict=strict_meta)
    if meta_errs:
        return {"ok": False, "kernel": str(kernel_path), "problem": prob, "tier": tier, "stage": "metadata_audit", "errors": meta_errs}
    meta = parse_tokbench_meta(kernel_path)
    if skip_incompatible_arch and meta:
        declared_arch = meta.get("arch", "any")
        if declared_arch != "any" and declared_arch != host_arch():
            # Still run static audit before skipping host-incompatible execution!
            errs = static_audit_rust(kernel_path) if tier == "safe" else static_audit_c(kernel_path)
            if errs:
                return {"ok": False, "kernel": str(kernel_path), "problem": prob, "tier": tier, "stage": "static_audit", "errors": errs}
            return {
                "ok": True,
                "skipped": True,
                "problem": prob,
                "tier": tier,
                "kernel": kernel_path.name,
                "reason": f"kernel arch={declared_arch} != host arch={host_arch()}",
            }
    isa_flags = isa_flags_from_meta(meta)
    pdir = ROOT / "problems" / prob
    verifier_c = pdir / "verifier.c"
    seed1 = f"{secrets.randbits(64):016x}"
    seed2 = f"{secrets.randbits(64):016x}"
    cc = shutil.which("clang") or shutil.which("gcc")
    if not cc:
        raise RuntimeError("clang or gcc required")

    is_win = platform.system().lower() == "windows"
    exe_ext = ".exe" if is_win else ""
    cpu_flag = "-march=native" if host_arch() == "x86_64" else "-mcpu=native"
    math_libs = [] if is_win else ["-lm"]
    extra_defs = ["-D_CRT_SECURE_NO_WARNINGS"] if is_win else []

    if tier == "systems":
        errs = static_audit_c(kernel_path)
        if errs:
            return {"ok": False, "kernel": str(kernel_path), "tier": tier, "stage": "static_audit", "errors": errs}

        with tempfile.TemporaryDirectory(prefix="pb_ci_c_") as tmp:
            t = Path(tmp)
            san_bin = t / f"v_san{exe_ext}"
            opt_bin = t / f"v_opt{exe_ext}"

            if is_win:
                # On Windows, clang -fsanitize=address dynamically links clang_rt.asan_dynamic-*.dll (not on PATH);
                # rely on -O1 -g + hardware VirtualProtect(PAGE_NOACCESS) guard pages + -O3 blind seeds.
                c1 = compile_and_run([
                    cc, "-std=c11", "-O1", "-g", cpu_flag, *isa_flags, *extra_defs,
                    f"-I{CORE}", f"-I{pdir}", str(verifier_c), str(kernel_path), *math_libs, "-o", str(san_bin),
                ])
            else:
                c1 = compile_and_run([
                    cc, "-std=c11", "-O1", "-g", cpu_flag, *isa_flags, *extra_defs,
                    "-fsanitize=address,undefined", "-fno-sanitize-recover=all", "-fno-omit-frame-pointer",
                    f"-I{CORE}", f"-I{pdir}", str(verifier_c), str(kernel_path), *math_libs, "-o", str(san_bin),
                ])
            if c1.returncode != 0:
                return {"ok": False, "kernel": str(kernel_path), "stage": "compile_san", "stderr": c1.stderr}
            r1 = subprocess.run([str(san_bin), seed1], capture_output=True, text=True, timeout=60)
            if r1.returncode != 0:
                return {"ok": False, "kernel": str(kernel_path), "stage": "run_san", "stderr": r1.stderr or r1.stdout or f"exit code {r1.returncode}"}

            c2 = compile_and_run([
                cc, "-std=c11", "-O3", cpu_flag, *isa_flags, *extra_defs,
                f"-I{CORE}", f"-I{pdir}", str(verifier_c), str(kernel_path), *math_libs, "-o", str(opt_bin),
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
        alib = t / ("pb_bridge.lib" if is_win else "libpb_bridge.a")
        vbin = t / f"v_rs{exe_ext}"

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
        link_libs = ["-lsynchronization", "-lws2_32", "-luserenv", "-lbcrypt", "-lntdll", "-ladvapi32", "-lkernel32"] if is_win else ["-lm", "-lpthread", "-ldl"]
        c3 = compile_and_run([
            cc, "-std=c11", "-O2", cpu_flag, *extra_defs,
            f"-I{CORE}", f"-I{pdir}", str(verifier_c), str(alib), *link_libs, "-o", str(vbin),
        ])
        if c3.returncode != 0:
            return {"ok": False, "kernel": str(kernel_path), "tier": tier, "stage": "link_verifier", "stderr": c3.stderr}

        for sd in (seed1, seed2):
            run = subprocess.run([str(vbin), sd], capture_output=True, text=True, timeout=60)
            if run.returncode != 0:
                return {"ok": False, "kernel": str(kernel_path), "tier": tier, "stage": "run_verifier", "stderr": run.stderr or run.stdout}

    return {"ok": True, "problem": prob, "tier": "safe", "kernel": kernel_path.name, "rung": "V0", "guarantee": "rustc -F unsafe_code + guard_page"}


def main() -> int:
    ap = argparse.ArgumentParser(description="TokBench V0/V1 Kernel Verifier")
    ap.add_argument("--strict-meta", action="store_true", help="Enforce v2 `// tokbench-meta:` header schema")
    ap.add_argument(
        "--skip-incompatible-arch",
        action="store_true",
        help="Static-audit and skip host execution when metadata `arch=` does not match this runner",
    )
    ap.add_argument("kernels", nargs="*", help="Kernel paths to verify (defaults to all kernels)")
    args = ap.parse_args()

    targets = [Path(a) for a in args.kernels]
    if not targets:
        # Default: verify every kernel in the repo
        targets = sorted((ROOT / "problems").rglob("kernels/**/*.c")) + sorted((ROOT / "problems").rglob("kernels/**/*.rs"))
    results = []
    failed = 0
    for kp in targets:
        res = verify_one(kp, strict_meta=args.strict_meta, skip_incompatible_arch=args.skip_incompatible_arch)
        results.append(res)
        status = "SKIP" if res.get("skipped") else ("PASS" if res["ok"] else "FAIL")
        print(f"[{status}] {res.get('problem','?'):16s} | {res.get('tier','?'):7s} | {kp.name}")
        if not res["ok"]:
            failed += 1
            print(json.dumps(res, indent=2), file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
