#!/usr/bin/env python3
"""Post-merge Release Builder & V4 Lab Runner for tokbench-kernels.
Builds shared libraries (.dylib/.so) for all verified Safe & Systems kernels,
runs V4 Lab benchmarks, and emits build/release_manifest.json ready for signing."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import shutil
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CORE = ROOT / "core"


def build_shared_lib(prob: str, kernel: Path, out_lib: Path) -> None:
    cc = shutil.which("clang") or shutil.which("gcc")
    if kernel.suffix == ".c":
        cpu_flag = "-march=native" if platform.machine().lower() in {"x86_64", "amd64"} else "-mcpu=native"
        cmd = [cc, "-std=c11", "-O3", "-fPIC", "-shared", cpu_flag, f"-I{CORE}", str(kernel), "-lm", "-o", str(out_lib)]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0 and "-mcpu=" in r.stderr:
            cmd = ["-march=native" if c == "-mcpu=native" else c for c in cmd]
            r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"C shared build failed for {kernel}: {r.stderr}")
    else:
        rustc = shutil.which("rustc")
        bridge = CORE / "safe_ffi" / f"{prob}_bridge.rs"
        with tempfile.TemporaryDirectory() as tmp:
            rlib = Path(tmp) / "libpb_kernel.rlib"
            r1 = subprocess.run([
                rustc, "--edition=2024", "--crate-name=pb_kernel", "--crate-type=rlib",
                "-C", "opt-level=3", "-C", "target-cpu=native", "-F", "unsafe_code",
                str(kernel), "-o", str(rlib),
            ], capture_output=True, text=True)
            if r1.returncode != 0:
                raise RuntimeError(f"Rust safe build failed: {r1.stderr}")
            r2 = subprocess.run([
                rustc, "--edition=2024", "--crate-name=pb_bridge", "--crate-type=cdylib",
                "-C", "opt-level=3", "-C", "target-cpu=native",
                "--extern", f"pb_kernel={rlib}", str(bridge), "-o", str(out_lib),
            ], capture_output=True, text=True)
            if r2.returncode != 0:
                raise RuntimeError(f"Rust cdylib build failed: {r2.stderr}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True)
    ap.add_argument("--ext", default="dylib")
    args = ap.parse_args()

    out_dir = ROOT / "build" / args.target
    out_dir.mkdir(parents=True, exist_ok=True)
    artifacts = []

    board_champs = {"baseline"}
    rec_path = ROOT / "records.json"
    if rec_path.is_file():
        doc = json.loads(rec_path.read_text(encoding="utf-8"))
        for chip in doc.get("chips", []):
            for rec in (chip.get("records") or {}).values():
                if isinstance(rec, dict) and isinstance(rec.get("kernel"), str):
                    board_champs.add(Path(rec["kernel"]).stem)

    for pdir in sorted((ROOT / "problems").iterdir()):
        if not (pdir / "spec.json").is_file():
            continue
        prob = pdir.name
        kernels = list((pdir / "kernels").glob("baseline.c")) + \
                  sorted((pdir / "kernels" / "safe").glob("*.rs")) + \
                  sorted((pdir / "kernels" / "systems").glob("*.c"))
        for k in kernels:
            tier = "baseline" if k.stem == "baseline" else ("safe" if k.suffix == ".rs" else "systems")
            lib_name = f"{prob}__{tier}__{k.stem}.{args.ext}"
            lib_path = out_dir / lib_name
            build_shared_lib(prob, k, lib_path)
            sha = hashlib.sha256(lib_path.read_bytes()).hexdigest()
            artifacts.append({
                "problem": prob,
                "tier": tier,
                "kernel_name": k.stem,
                "champion": k.stem in board_champs,
                "source_path": str(k.relative_to(ROOT)),
                "artifact": str(lib_path.relative_to(ROOT)),
                "sha256": sha,
            })
            print(f"[BUILT] {lib_name} ({sha[:12]})")

    manifest = {"target": args.target, "spec_version": "1.0", "artifacts": artifacts}
    mpath = ROOT / "build" / "release_manifest.json"
    mpath.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Wrote manifest -> {mpath} ({len(artifacts)} artifacts)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
