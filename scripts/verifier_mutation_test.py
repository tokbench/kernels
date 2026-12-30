#!/usr/bin/env python3
"""Measures how well problems/<id>/verifier.c separates correct kernels from wrong ones.

  1. Correct kernels (baseline.c + tests/verifier/<id>/good) must pass on every seed.
  2. Known-wrong kernels (tests/verifier/<id>/bad) must fail on every seed.
  3. Every correct kernel is mutated one token at a time (off-by-one literals, flipped
     comparisons/operators). Surviving mutants are listed: each is either equivalent to
     the original (harmless) or points at input the verifier never generates.

Exit code is non-zero if 1 or 2 is violated. Survivors in 3 need a human look, so they
are reported but do not fail the run.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import platform
import re
import secrets
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PROBLEMS = ["utf8_validate", "varint_decode", "lz4_block_decode", "q4_gemv", "u32_intersect"]
IS_ARM = platform.machine().lower() in {"arm64", "aarch64"}
CFLAGS = ["-std=c11", "-O2", "-w", "-mcpu=native" if IS_ARM else "-march=native"]
SWAPS = {"<": "<=", "<=": "<", ">": ">=", ">=": ">", "==": "!=", "!=": "==", "&&": "||",
         "||": "&&", "+": "-", "-": "+", "+=": "-=", "&": "|", "|": "&", "<<": ">>", ">>": "<<"}
TOKEN = re.compile(
    r"//[^\n]*|/\*.*?\*/|^[ \t]*#[^\n]*|\"[^\"\n]*\"|'(?:\\.|[^'])'"
    r"|(?P<num>\b(?:0[xX][0-9a-fA-F]+|\d+)(?P<suf>[uUlL]*)\b)|[A-Za-z_]\w*"
    r"|(?P<op><<=|>>=|->|\+\+|--|<<|>>|<=|>=|==|!=|&&|\|\||\+=|-=|\*=|[<>+\-&|])",
    re.S | re.M,
)


def mutants(src: str):
    """Yield (line:col, description, mutated source)."""
    for m in TOKEN.finditer(src):
        repl = []
        if m.group("num"):
            suf, digits = m.group("suf"), m.group("num")[: len(m.group("num")) - len(m.group("suf"))]
            v = int(digits, 16) if digits[:2].lower() == "0x" else int(digits)
            repl = [f"{v + 1}{suf}"] + ([f"{v - 1}{suf}"] if v > 0 else [])
        elif m.group("op") in SWAPS:
            repl = [SWAPS[m.group("op")]]
        for r in repl:
            line = src.count("\n", 0, m.start()) + 1
            col = m.start() - src.rfind("\n", 0, m.start())
            yield f"{line}:{col}", f"`{m.group(0)}` -> `{r}`", src[: m.start()] + r + src[m.end():]


def compile_obj(src: Path, out: Path, inc: list[str]) -> bool:
    return subprocess.run(["clang", *CFLAGS, *inc, "-c", str(src), "-o", str(out)], capture_output=True).returncode == 0


def passes(exe: Path, seed: str) -> bool:
    try:
        return subprocess.run([str(exe), seed], capture_output=True, timeout=10).returncode == 0
    except subprocess.TimeoutExpired:
        return False


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("problems", nargs="*", default=PROBLEMS)
    ap.add_argument("--seeds", type=int, default=5, help="random seeds per good/bad kernel")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 4) // 2))
    ap.add_argument("--verifier-root", type=Path, default=ROOT, help="repo copy whose verifiers are measured")
    args = ap.parse_args()
    failed = False

    for prob in args.problems:
        vroot = args.verifier_root.resolve()
        cases = ROOT / "tests" / "verifier" / prob
        good = [ROOT / "problems" / prob / "kernels" / "baseline.c", *sorted((cases / "good").glob("*.c"))]
        bad = sorted((cases / "bad").glob("*.c"))
        usable = lambda f: ("immintrin.h" if IS_ARM else "arm_neon.h") not in f.read_text()
        inc = [f"-I{vroot / 'core'}", f"-I{vroot / 'problems' / prob}"]

        with tempfile.TemporaryDirectory(prefix="tb_mut_") as td, ThreadPoolExecutor(args.jobs) as pool:
            tmp = Path(td)
            vobj = tmp / "verifier.o"
            if not compile_obj(vroot / "problems" / prob / "verifier.c", vobj, inc):
                print(f"{prob}: verifier does not compile")
                return 1

            def build(name: str, src: Path) -> tuple[Path | None, str]:
                obj, exe = tmp / f"{name}.o", tmp / f"{name}.exe"
                if not compile_obj(src, obj, inc):
                    return None, ""
                digest = hashlib.sha256(obj.read_bytes()).hexdigest()
                link = subprocess.run(["clang", str(vobj), str(obj), "-lm", "-o", str(exe)], capture_output=True)
                return (exe if link.returncode == 0 else None), digest

            digests = {}
            for kind, files in (("good", good), ("bad", bad)):
                for f in filter(usable, files):
                    exe, digests[f] = build(f"{kind}_{f.stem}", f)
                    seeds = [secrets.token_hex(8) for _ in range(args.seeds)]
                    n = sum(pool.map(lambda s: passes(exe, s), seeds)) if exe else -1
                    ok = n == (args.seeds if kind == "good" else 0)
                    failed |= not ok
                    print(f"{'ok  ' if ok else 'FAIL'} {prob} {kind:4s} {f.stem}: accepted {n}/{args.seeds}")

            def judge(job):
                idx, f, line, desc, text = job
                src = tmp / f"m{idx}.c"
                src.write_text(text)
                exe, digest = build(f"m{idx}", src)
                if exe is None or digest == digests[f]:
                    return None  # does not compile, or identical machine code
                survived = passes(exe, secrets.token_hex(8))
                exe.unlink()
                if survived:  # like `tokbench verify`, a kernel must also pass under ASan/UBSan
                    san = ["-fsanitize=address,undefined", "-fno-sanitize-recover=all"]
                    vsrc = vroot / "problems" / prob / "verifier.c"
                    subprocess.run(["clang", *CFLAGS, *san, *inc, str(vsrc), str(src), "-lm", "-o", str(exe)], check=True)
                    survived = passes(exe, secrets.token_hex(8))
                    exe.unlink()
                return survived, f"{f.stem}.c:{line} {desc}"

            jobs = [(f, *m) for f in filter(usable, good) for m in mutants(f.read_text())]
            results = [r for r in pool.map(judge, [(i, *j) for i, j in enumerate(jobs)]) if r]
            survivors = [d for s, d in results if s]
            print(f"     {prob} mutants: rejected {len(results) - len(survivors)}/{len(results)}, survivors:")
            for d in survivors:
                print(f"       {d}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
