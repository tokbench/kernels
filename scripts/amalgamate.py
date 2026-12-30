#!/usr/bin/env python3
"""TokBench Single-Header Amalgamation & Runtime CPU Dispatch Generator.

Collects the portable baseline.c and all per-architecture/ISA champion C kernels
for each problem under `problems/<id>/kernels/`, namespaces symbols cleanly, and
emits stb-style single-header libraries into `dist/tokbench_<problem>.h`:

    #define TOKBENCH_IMPLEMENTATION
    #include "tokbench_utf8_validate.h"

Calling `pb_utf8_validate(src, len)` automatically dispatches at runtime to the
fastest ISA-compatible champion kernel on the host CPU (with safe fallback to
portable C11 `generic`).
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CORE = ROOT / "core"
DIST = ROOT / "dist"

ABI_SIGNATURES = {
    "varint_decode": {
        "fn": "pb_varint_decode",
        "ret": "size_t",
        "params": "const uint8_t *src, size_t src_len, uint64_t *dst, size_t count",
        "call_args": "src, src_len, dst, count",
    },
    "u32_intersect": {
        "fn": "pb_u32_intersect",
        "ret": "size_t",
        "params": "const uint32_t *a, size_t n, const uint32_t *b, size_t m, uint32_t *out",
        "call_args": "a, n, b, m, out",
    },
    "q4_gemv": {
        "fn": "pb_q4_gemv",
        "ret": "void",
        "params": "const pb_q4_0_block_t *weights, const pb_q8_0_block_t *x, float *y, size_t rows, size_t cols",
        "call_args": "weights, x, y, rows, cols",
    },
    "utf8_validate": {
        "fn": "pb_utf8_validate",
        "ret": "int",
        "params": "const uint8_t *src, size_t len",
        "call_args": "src, len",
    },
    "lz4_block_decode": {
        "fn": "pb_lz4_block_decode",
        "ret": "size_t",
        "params": "const uint8_t *src, size_t src_len, uint8_t *dst, size_t dst_cap",
        "call_args": "src, src_len, dst, dst_cap",
    },
}


def parse_meta(path: Path, src: str) -> dict:
    for line in src.splitlines()[:5]:
        st = line.strip()
        if st.startswith("// tokbench-meta:") or st.startswith("//tokbench-meta:"):
            rest = st.split(":", 1)[1].strip()
            kv: dict[str, str] = {}
            for tok in rest.split():
                if "=" in tok:
                    k, v = tok.split("=", 1)
                    kv[k.strip().lower()] = v.strip()
            arch = kv.get("arch", "")
            reqs = [
                r.strip().lower()
                for r in kv.get("requires", "").split(",")
                if r.strip() and r.strip().lower() != "none"
            ]
            if not arch:
                arch = infer_arch(path.name, src)
            if "requires" not in kv:
                reqs = infer_requires(src, arch)
            return {"target": kv.get("target", path.stem), "arch": arch, "requires": sorted(set(reqs))}
    arch = infer_arch(path.name, src)
    return {"target": path.stem, "arch": arch, "requires": infer_requires(src, arch)}


def infer_arch(name: str, src: str) -> str:
    low = name.lower()
    if any(k in low for k in ("arm64", "aarch64", "apple_m", "neon", "neoverse", "graviton")) or "<arm_neon.h>" in src:
        return "arm64"
    if any(k in low for k in ("x86", "amd64", "avx", "zen", "intel")) or "<immintrin.h>" in src:
        return "x86_64"
    return "any"


def infer_requires(src: str, arch: str) -> list[str]:
    reqs: set[str] = set()
    if arch == "arm64":
        if "<arm_neon.h>" in src or "__ARM_NEON" in src:
            reqs.add("neon")
        if "__ARM_FEATURE_DOTPROD" in src or "vdotq_s32" in src:
            reqs.add("dotprod")
        if "__ARM_FEATURE_MATMUL_INT8" in src or "vmmlaq" in src:
            reqs.add("i8mm")
    elif arch == "x86_64":
        if "__AVX512F__" in src or "_mm512_" in src:
            reqs.add("avx512f")
        if "__AVX2__" in src or "_mm256_" in src:
            reqs.add("avx2")
    return sorted(reqs)


def load_board_champions() -> dict[str, set[str]]:
    out: dict[str, set[str]] = {}
    rec_path = ROOT / "records.json"
    if rec_path.is_file():
        data = json.loads(rec_path.read_text(encoding="utf-8"))
        for chip in data.get("chips", []):
            for prob, rec in chip.get("records", {}).items():
                if rec and rec.get("kernel"):
                    out.setdefault(prob, set()).add(rec["kernel"])
    return out


def namespace_kernel_source(src: str, abi_fn: str, variant_sym: str, prefix: str, target_attr: str) -> str:
    """Strip headers/meta, namespace static helpers/constants, and rename the ABI entrypoint."""
    lines = []
    for ln in src.splitlines():
        st = ln.strip()
        if st.startswith("// tokbench-meta:") or st.startswith("//tokbench-meta:"):
            continue
        if re.match(r'#\s*include\s*"tokbench_abi\.h"', st):
            continue
        lines.append(ln)
    body = "\n".join(lines)

    # Collect `#define`d helper macro names inside the variant so we can `#undef` them cleanly afterward
    defined_macros: list[str] = []
    for m in re.finditer(r"(?m)^[ \t]*#\s*define\s+([A-Z][A-Z0-9_]*)\b", body):
        mac = m.group(1)
        if mac not in defined_macros:
            defined_macros.append(mac)

    # Collect internal `static` identifiers (functions and const tables) to avoid duplicate symbol clashes
    internal_syms: set[str] = set()
    for m in re.finditer(r"\bstatic\s+(?:inline\s+|const\s+)*[A-Za-z_][A-Za-z0-9_\s\*]*?\b([A-Za-z_][A-Za-z0-9_]*)\s*(?:\(|\[|=)", body):
        sym = m.group(1)
        if sym != abi_fn and not sym.startswith("__") and sym not in defined_macros:
            internal_syms.add(sym)

    for sym in sorted(internal_syms, key=len, reverse=True):
        body = re.sub(rf"\b{re.escape(sym)}\b", f"{prefix}{sym}", body)

    # Rename ABI entry function(s) and mark `static` (plus optional target attribute for x86 ISA)
    attr_str = f"{target_attr} " if target_attr else ""
    body, n = re.subn(
        rf"(?m)^([ \t]*)(?:(?:PB_EXPORT|[A-Z][A-Z0-9_]*_ATTR)\s+)*((?:size_t|int|void)\s+){re.escape(abi_fn)}(\s*\()",
        rf"\1static {attr_str}\2{variant_sym}\3",
        body,
    )
    if n == 0:
        body = re.sub(rf"\b{re.escape(abi_fn)}\b", variant_sym, body)
    if defined_macros:
        body = body.rstrip() + "\n" + "\n".join(f"#undef {m}" for m in defined_macros)
    return body.strip()


def arch_guard_for(arch: str, reqs: list[str]) -> tuple[str, str, str]:
    """Returns (ifdef_open, ifdef_close, optional_fn_target_attr)."""
    if arch == "arm64":
        conds = ["(defined(__aarch64__) || defined(_M_ARM64))"]
        if "neon" in reqs:
            conds.append("defined(__ARM_NEON)")
        if "dotprod" in reqs:
            conds.append("defined(__ARM_FEATURE_DOTPROD)")
        if "i8mm" in reqs:
            conds.append("defined(__ARM_FEATURE_MATMUL_INT8)")
        return f"#if {' && '.join(conds)}", "#endif", ""
    if arch == "x86_64":
        cond = "#if (defined(__x86_64__) || defined(_M_X64))"
        gcc_targets = []
        x86_map = {
            "sse4_2": "sse4.2", "popcnt": "popcnt", "aes": "aes",
            "avx": "avx", "avx2": "avx2", "fma": "fma", "bmi1": "bmi", "bmi2": "bmi2",
            "avx512f": "avx512f", "avx512bw": "avx512bw", "avx512cd": "avx512cd",
            "avx512dq": "avx512dq", "avx512vl": "avx512vl", "avx512vnni": "avx512vnni",
            "avx512vbmi": "avx512vbmi", "avx512vbmi2": "avx512vbmi2",
        }
        for r in reqs:
            if r in x86_map:
                gcc_targets.append(x86_map[r])
        attr = ""
        if gcc_targets:
            tstr = ",".join(gcc_targets)
            attr = f'TOKBENCH_TARGET_ATTR("{tstr}")'
        return cond, "#endif", attr
    return "", "", ""


def runtime_condition_for(arch: str, reqs: list[str]) -> str:
    if arch == "arm64":
        # Compile-time guarded by `#if defined(__ARM_NEON)` / `__ARM_FEATURE_DOTPROD`
        return "1"
    if arch == "x86_64":
        if not reqs:
            return "1"
        checks = []
        for r in reqs:
            cpu_tok = "sse4.2" if r == "sse4_2" else r
            checks.append(f'tokbench_x86_has("{cpu_tok}")')
        return " && ".join(checks)
    return "1"


def extract_abi_shared_defs() -> str:
    raw = (CORE / "tokbench_abi.h").read_text(encoding="utf-8")
    # Strip include guards & extern "C" wrapper so it embeds cleanly inside the single header
    lines = []
    for ln in raw.splitlines():
        st = ln.strip()
        if st in {
            "#ifndef TOKBENCH_ABI_H",
            "#define TOKBENCH_ABI_H",
            "#endif /* TOKBENCH_ABI_H */",
        }:
            continue
        lines.append(ln)
    return "\n".join(lines).strip()


def select_variants(problem: str, board_champs: dict[str, set[str]]) -> list[dict]:
    pdir = ROOT / "problems" / problem
    champs = board_champs.get(problem, set())

    # Group systems kernels by (arch, tuple(requires)), picking board champion first if multiple exist
    buckets: dict[tuple[str, tuple[str, ...]], list[tuple[int, Path, dict, str]]] = {}
    for kp in sorted((pdir / "kernels" / "systems").glob("*.c")):
        src = kp.read_text(encoding="utf-8")
        meta = parse_meta(kp, src)
        is_champ = 1 if kp.name in champs else 0
        key = (meta["arch"], tuple(meta["requires"]))
        buckets.setdefault(key, []).append((is_champ, kp, meta, src))

    selected: list[dict] = []
    # Sort buckets: most specific ISA features first so runtime dispatcher picks richest ISA first!
    for (arch, reqs_t), items in sorted(buckets.items(), key=lambda kv: (-len(kv[0][1]), kv[0][0], kv[0][1])):
        items.sort(key=lambda it: (-it[0], it[1].name))
        _, kp, meta, src = items[0]
        reqs = list(reqs_t)
        tag = f"{arch}_{'_'.join(reqs) if reqs else 'base'}"
        selected.append({
            "id": tag,
            "name": kp.name,
            "arch": arch,
            "requires": reqs,
            "target": meta["target"],
            "src": src,
        })

    # Always include portable baseline.c last as guaranteed fallback
    base_path = pdir / "kernels" / "baseline.c"
    selected.append({
        "id": "generic",
        "name": "baseline.c",
        "arch": "any",
        "requires": [],
        "target": "generic",
        "src": base_path.read_text(encoding="utf-8"),
    })
    return selected


def amalgamate_problem(problem: str, out_dir: Path, board_champs: dict[str, set[str]]) -> Path:
    sig = ABI_SIGNATURES[problem]
    abi_fn = sig["fn"]
    ret = sig["ret"]
    params = sig["params"]
    call_args = sig["call_args"]
    guard = f"TOKBENCH_SINGLE_{problem.upper()}_H"

    variants = select_variants(problem, board_champs)
    abi_defs = extract_abi_shared_defs()

    parts: list[str] = []
    parts.append(f"/* AUTO-GENERATED by scripts/amalgamate.py — DO NOT EDIT BY HAND.")
    parts.append(f" * TokBench Single-Header Distribution for `{problem}` (Spec v1.0)")
    parts.append(f" * Embedded variants ({len(variants)}):")
    for v in variants:
        parts.append(f" *   - {v['id']:22s} <- {v['name']} (target={v['target']})")
    parts.append(" *")
    parts.append(" * Usage:")
    parts.append(" *   In ONE .c/.cpp translation unit:")
    parts.append(" *     #define TOKBENCH_IMPLEMENTATION")
    parts.append(f' *     #include "tokbench_{problem}.h"')
    parts.append(" *   In all other files, simply #include the header.")
    parts.append(" */")
    parts.append(f"#ifndef {guard}")
    parts.append(f"#define {guard}")
    parts.append("")
    parts.append("#ifndef TOKBENCH_ABI_H")
    parts.append("#define TOKBENCH_ABI_H")
    parts.append(abi_defs)
    parts.append("#endif /* TOKBENCH_ABI_H */")
    parts.append("")
    parts.append("#ifdef __cplusplus")
    parts.append('extern "C" {')
    parts.append("#endif")
    parts.append(f"PB_EXPORT const char *{abi_fn}_active_variant(void);")
    parts.append("#ifdef __cplusplus")
    parts.append("}")
    parts.append("#endif")
    parts.append("")
    parts.append("#ifdef TOKBENCH_IMPLEMENTATION")
    parts.append("")
    parts.append("#include <string.h>")
    parts.append("#if defined(__GNUC__) || defined(__clang__)")
    parts.append("#define TOKBENCH_TARGET_ATTR(x) __attribute__((target(x)))")
    parts.append("#else")
    parts.append("#define TOKBENCH_TARGET_ATTR(x)")
    parts.append("#endif")
    parts.append("")
    parts.append("#if defined(__x86_64__) || defined(_M_X64)")
    parts.append("#if defined(_WIN32) || defined(_MSC_VER)")
    parts.append("#include <intrin.h>")
    parts.append('static TOKBENCH_TARGET_ATTR("xsave") unsigned long long tokbench_xgetbv0(void) {')
    parts.append("    return _xgetbv(0);")
    parts.append("}")
    parts.append("static inline int tokbench_x86_has(const char *feat) {")
    parts.append("    int r0[4] = {0, 0, 0, 0};")
    parts.append("    __cpuid(r0, 0);")
    parts.append("    int max_leaf = r0[0];")
    parts.append("    if (max_leaf < 1) return 0;")
    parts.append("    int r1[4] = {0, 0, 0, 0};")
    parts.append("    __cpuid(r1, 1);")
    parts.append("    int osxsave = (r1[2] & (1 << 27)) != 0;")
    parts.append("    int avx = (r1[2] & (1 << 28)) != 0;")
    parts.append("    unsigned long long xcr0 = (osxsave && avx) ? tokbench_xgetbv0() : 0ULL;")
    parts.append("    int os_avx = osxsave && avx && ((xcr0 & 0x6ULL) == 0x6ULL);")
    parts.append("    int os_avx512 = os_avx && ((xcr0 & 0xE6ULL) == 0xE6ULL);")
    parts.append('    if (strcmp(feat, "sse4.2") == 0) return (r1[2] & (1 << 20)) != 0;')
    parts.append('    if (strcmp(feat, "fma") == 0) return os_avx && ((r1[2] & (1 << 12)) != 0);')
    parts.append("    if (max_leaf < 7) return 0;")
    parts.append("    int r7[4] = {0, 0, 0, 0};")
    parts.append("    __cpuidex(r7, 7, 0);")
    parts.append('    if (strcmp(feat, "avx2") == 0) return os_avx && ((r7[1] & (1 << 5)) != 0);')
    parts.append('    if (strcmp(feat, "bmi2") == 0) return (r7[1] & (1 << 8)) != 0;')
    parts.append('    if (strcmp(feat, "avx512f") == 0) return os_avx512 && ((r7[1] & (1 << 16)) != 0);')
    parts.append('    if (strcmp(feat, "avx512dq") == 0) return os_avx512 && ((r7[1] & (1 << 17)) != 0);')
    parts.append('    if (strcmp(feat, "avx512cd") == 0) return os_avx512 && ((r7[1] & (1 << 28)) != 0);')
    parts.append('    if (strcmp(feat, "avx512bw") == 0) return os_avx512 && ((r7[1] & (1 << 30)) != 0);')
    parts.append('    if (strcmp(feat, "avx512vl") == 0) return os_avx512 && ((r7[1] & (1 << 31)) != 0);')
    parts.append('    if (strcmp(feat, "avx512vbmi") == 0) return os_avx512 && ((r7[2] & (1 << 1)) != 0);')
    parts.append('    if (strcmp(feat, "avx512vbmi2") == 0) return os_avx512 && ((r7[2] & (1 << 6)) != 0);')
    parts.append('    if (strcmp(feat, "avx512vnni") == 0) return os_avx512 && ((r7[2] & (1 << 11)) != 0);')
    parts.append("    return 0;")
    parts.append("}")
    parts.append("#elif defined(__GNUC__) || defined(__clang__)")
    parts.append("static inline int tokbench_x86_has(const char *feat) {")
    parts.append("    __builtin_cpu_init();")
    parts.append('    if (strcmp(feat, "avx512f") == 0) return __builtin_cpu_supports("avx512f");')
    parts.append('    if (strcmp(feat, "avx512bw") == 0) return __builtin_cpu_supports("avx512bw");')
    parts.append('    if (strcmp(feat, "avx512dq") == 0) return __builtin_cpu_supports("avx512dq");')
    parts.append('    if (strcmp(feat, "avx512cd") == 0) return __builtin_cpu_supports("avx512cd");')
    parts.append('    if (strcmp(feat, "avx512vl") == 0) return __builtin_cpu_supports("avx512vl");')
    parts.append('    if (strcmp(feat, "avx512vbmi") == 0) return __builtin_cpu_supports("avx512vbmi");')
    parts.append('    if (strcmp(feat, "avx512vbmi2") == 0) return __builtin_cpu_supports("avx512vbmi2");')
    parts.append('    if (strcmp(feat, "avx512vnni") == 0) return __builtin_cpu_supports("avx512vnni");')
    parts.append('    if (strcmp(feat, "avx2") == 0) return __builtin_cpu_supports("avx2");')
    parts.append('    if (strcmp(feat, "bmi2") == 0) return __builtin_cpu_supports("bmi2");')
    parts.append('    if (strcmp(feat, "fma") == 0) return __builtin_cpu_supports("fma");')
    parts.append('    if (strcmp(feat, "sse4.2") == 0) return __builtin_cpu_supports("sse4.2");')
    parts.append("    return 0;")
    parts.append("}")
    parts.append("#else")
    parts.append("static inline int tokbench_x86_has(const char *feat) { (void)feat; return 0; }")
    parts.append("#endif")
    parts.append("#endif")
    parts.append("")

    for idx, v in enumerate(variants):
        variant_sym = f"{abi_fn}__{v['id']}"
        prefix = f"tb_{problem}_{idx}_"
        ifdef_open, ifdef_close, target_attr = arch_guard_for(v["arch"], v["requires"])
        code = namespace_kernel_source(v["src"], abi_fn, variant_sym, prefix, target_attr)
        parts.append(f"/* --- Variant: {v['id']} ({v['name']}) --- */")
        if ifdef_open:
            parts.append(ifdef_open)
        parts.append(code)
        if ifdef_close:
            parts.append(ifdef_close)
        parts.append("")

    # Emit one-time cached runtime CPU dispatcher
    fn_typedef = f"tb_{problem}_fn_t"
    parts.append(f"typedef {ret} (*{fn_typedef})({params});")
    parts.append(f"static {fn_typedef} tb_{problem}_resolved_fn = NULL;")
    parts.append(f'static const char *tb_{problem}_resolved_name = "unresolved";')
    parts.append("")
    parts.append(f"static {fn_typedef} tb_{problem}_select_impl(void) {{")
    for v in variants:
        if v["id"] == "generic":
            continue
        variant_sym = f"{abi_fn}__{v['id']}"
        ifdef_open, ifdef_close, _ = arch_guard_for(v["arch"], v["requires"])
        rt_cond = runtime_condition_for(v["arch"], v["requires"])
        if ifdef_open:
            parts.append(ifdef_open)
        parts.append(f"    if ({rt_cond}) {{")
        parts.append(f'        tb_{problem}_resolved_name = "{v["id"]} ({v["name"]})";')
        parts.append(f"        return {variant_sym};")
        parts.append("    }")
        if ifdef_close:
            parts.append(ifdef_close)
    parts.append(f'    tb_{problem}_resolved_name = "generic (baseline.c)";')
    parts.append(f"    return {abi_fn}__generic;")
    parts.append("}")
    parts.append("")
    parts.append(f"const char *{abi_fn}_active_variant(void) {{")
    parts.append(f"    if (!tb_{problem}_resolved_fn) tb_{problem}_resolved_fn = tb_{problem}_select_impl();")
    parts.append(f"    return tb_{problem}_resolved_name;")
    parts.append("}")
    parts.append("")
    parts.append(f"{ret} {abi_fn}({params}) {{")
    parts.append(f"    {fn_typedef} fn = tb_{problem}_resolved_fn;")
    parts.append(f"    if (!fn) {{")
    parts.append(f"        fn = tb_{problem}_select_impl();")
    parts.append(f"        tb_{problem}_resolved_fn = fn;")
    parts.append("    }")
    if ret == "void":
        parts.append(f"    fn({call_args});")
    else:
        parts.append(f"    return fn({call_args});")
    parts.append("}")
    parts.append("")
    parts.append("#endif /* TOKBENCH_IMPLEMENTATION */")
    parts.append(f"#endif /* {guard} */")
    parts.append("")

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"tokbench_{problem}.h"
    out_path.write_text("\n".join(parts), encoding="utf-8", newline="\n")
    return out_path


def main() -> int:
    ap = argparse.ArgumentParser(description="Amalgamate TokBench champion kernels into single-header libraries")
    ap.add_argument("problems", nargs="*", help="Problem IDs (defaults to all Spec v1.0 problems)")
    ap.add_argument("--out-dir", default=str(DIST), help="Output directory (default: dist/)")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    probs = args.problems or list(ABI_SIGNATURES.keys())
    champs = load_board_champions()
    for p in probs:
        if p not in ABI_SIGNATURES:
            raise SystemExit(f"Unknown problem: {p}")
        out = amalgamate_problem(p, out_dir, champs)
        try:
            disp = out.relative_to(ROOT)
        except ValueError:
            disp = out
        print(f"[AMALGAMATED] {p:18s} -> {disp} ({out.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
