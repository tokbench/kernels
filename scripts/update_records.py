#!/usr/bin/env python3
"""Update records.json from a merged PR's tokbench-result block or a local bench.c run.

Verified contributor identity rule:
  When ingesting a GitHub PR (--pr-meta or --from-pr-body + --pr-author), the
  authenticated PR author's GitHub profile (login, numeric id, avatar_url,
  profile_url, optional display name) is always used as the canonical record
  holder so kernel metadata cannot spoof another user's identity.

Examples:
  # GitOps PR-merge update (preferred, using GitHub API metadata JSON):
  python3 scripts/update_records.py \
    --pr-meta /tmp/pr_meta.json \
    --verification self_reported \
    --summary-json /tmp/board_summary.json

  # Preview on an open PR before merge (skips on-main file existence check):
  python3 scripts/update_records.py \
    --pr-meta /tmp/pr_meta.json \
    --preview \
    --summary-json /tmp/board_preview.json

  # Legacy flags (still supported):
  python3 scripts/update_records.py \
    --from-pr-body /tmp/pr_body.txt \
    --changed-files /tmp/pr_files.txt \
    --pr-author alice \
    --verification self_reported

  # Local measurement:
  python3 scripts/update_records.py \
    --chip "Apple M3 Pro" --sku apple_m3_pro_6p6e_arm64 \
    --problem utf8_validate \
    --kernel problems/utf8_validate/kernels/systems/apple_m3_pro_6p6e_arm64__neon_unroll64.c \
    --holder @alice --github-login alice
"""

from __future__ import annotations

import argparse
import datetime
import json
import math
import platform
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
CORE = ROOT / "core"
RECORDS_PATH = ROOT / "records.json"

PR_RESULT_RE = re.compile(r"<!--\s*tokbench-result\s*(\{.*?\})\s*-->", re.S)
SYSTEMS_KERNEL_PATH_RE = re.compile(r"^problems/([a-z0-9_]+)/kernels/systems/([a-z0-9_]+\.c)$")
GITHUB_LOGIN_RE = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9-]{0,37}[A-Za-z0-9])?$")
SAFE_AVATAR_PREFIXES = (
    "https://avatars.githubusercontent.com/",
    "https://github.com/",
)


def sanitize_label(text: str, max_len: int) -> str:
    cleaned = re.sub(r"[\x00-\x1f\x7f<>`]", "", text).strip()
    return cleaned[:max_len]


def is_valid_github_login(login: str) -> bool:
    return bool(GITHUB_LOGIN_RE.fullmatch(login))


def normalize_github_profile(
    author_info: dict[str, Any] | None,
    fallback_login: str | None = None,
) -> dict[str, Any] | None:
    """Build a canonical, XSS-safe GitHub contributor profile from trusted PR author data."""
    raw_login = ""
    author_type = ""
    raw_id: Any = None
    raw_name = ""
    raw_avatar = ""

    if isinstance(author_info, dict):
        raw_login = str(author_info.get("login") or "").strip()
        author_type = str(author_info.get("type") or "").strip().lower()
        if author_info.get("is_bot") is True:
            author_type = "bot"
        raw_id = author_info.get("id")
        raw_name = str(author_info.get("name") or "").strip()
        raw_avatar = str(author_info.get("avatar_url") or "").strip()

    if not raw_login and fallback_login:
        raw_login = fallback_login.strip()

    login = raw_login.lstrip("@").strip()
    if not login or author_type == "bot" or login.lower().endswith("[bot]"):
        return None
    if not is_valid_github_login(login):
        return None

    uid: int | None = None
    if isinstance(raw_id, int) and not isinstance(raw_id, bool) and raw_id > 0:
        uid = raw_id
    elif isinstance(raw_id, str) and raw_id.isdigit() and int(raw_id) > 0:
        uid = int(raw_id)

    if uid is not None:
        avatar_url = f"https://avatars.githubusercontent.com/u/{uid}?v=4"
    elif raw_avatar.startswith(SAFE_AVATAR_PREFIXES):
        avatar_url = raw_avatar
    else:
        avatar_url = f"https://github.com/{login}.png"

    profile: dict[str, Any] = {"login": login}
    if uid is not None:
        profile["id"] = uid
    clean_name = sanitize_label(raw_name, 80)
    if clean_name:
        profile["name"] = clean_name
    profile["avatar_url"] = avatar_url
    profile["profile_url"] = f"https://github.com/{login}"
    return profile


def round_ms(val: float) -> float:
    return round(val, 3) if val < 0.1 else round(val, 2)


def utc_now_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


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
    pr_author: str | None = None,
    pr_author_profile: dict[str, Any] | None = None,
    pr_number: int | None = None,
    pr_url: str | None = None,
    merged_at: str | None = None,
    changed_files: set[str] | None = None,
    verification: str = "self_reported",
    force: bool = False,
    check_files_exist: bool = True,
    repo_root: Path = ROOT,
    summary_out: dict[str, Any] | None = None,
) -> tuple[bool, list[str]]:
    github_profile = normalize_github_profile(pr_author_profile, pr_author)
    if summary_out is not None:
        summary_out.clear()
        summary_out.update(
            {
                "has_result_block": False,
                "updated": False,
                "pr_number": pr_number,
                "pr_url": pr_url,
                "contributor": github_profile,
                "updates": [],
                "skipped": [],
                "rejected": [],
                "notes": [],
            }
        )

    def record_note(msg: str) -> None:
        notes.append(msg)
        if summary_out is not None:
            summary_out["notes"].append(msg)

    notes: list[str] = []
    match = PR_RESULT_RE.search(body_text or "")
    if not match:
        record_note("No <!-- tokbench-result ... --> block found in PR body; skipping.")
        return False, notes

    if summary_out is not None:
        summary_out["has_result_block"] = True

    try:
        payload = json.loads(match.group(1))
    except json.JSONDecodeError as exc:
        msg = f"Malformed JSON in <!-- tokbench-result --> block: {exc}"
        record_note(msg)
        if summary_out is not None:
            summary_out["rejected"].append({"reason": msg})
        return False, notes

    if not isinstance(payload, dict) or payload.get("schema_version") != 1:
        msg = "Unsupported tokbench-result schema_version (expected 1); skipping."
        record_note(msg)
        if summary_out is not None:
            summary_out["rejected"].append({"reason": msg})
        return False, notes

    cpu_model = sanitize_label(str(payload.get("cpu_model") or ""), 80)
    sku_id = sanitize_label(str(payload.get("sku_id") or ""), 80) or None
    results = payload.get("results")
    if not cpu_model or not isinstance(results, list):
        msg = "Missing cpu_model or results array in tokbench-result; skipping."
        record_note(msg)
        if summary_out is not None:
            summary_out["rejected"].append({"reason": msg})
        return False, notes

    known_problems = {p["id"] for p in board.get("problems", []) if isinstance(p, dict) and p.get("id")}
    repo_url = str(board.get("repo_url") or "https://github.com/tokbench/kernels").rstrip("/")
    resolved_pr_url: str | None = None
    if isinstance(pr_url, str) and pr_url.startswith("https://github.com/"):
        resolved_pr_url = pr_url
    elif isinstance(pr_number, int) and pr_number > 0:
        resolved_pr_url = f"{repo_url}/pull/{pr_number}"

    updated_ts = (
        sanitize_label(merged_at, 40)
        if isinstance(merged_at, str) and merged_at.strip()
        else utc_now_iso()
    )
    updated = False

    for item in results:
        if not isinstance(item, dict):
            continue
        klabel = str(item.get("kernel") or item.get("path") or "?")
        if not item.get("promoted"):
            msg = f"Skip {klabel}: not promoted"
            record_note(msg)
            if summary_out is not None:
                summary_out["skipped"].append({"kernel": klabel, "reason": "not promoted (V2 gate not met)"})
            continue
        if item.get("tier") != "systems":
            msg = f"Skip {klabel}: tier={item.get('tier')} (board tracks systems tier)"
            record_note(msg)
            if summary_out is not None:
                summary_out["skipped"].append(
                    {"kernel": klabel, "reason": f"tier={item.get('tier')} (board tracks systems tier)"}
                )
            continue

        rel_path = str(item.get("path") or "").replace("\\", "/").lstrip("./")
        m = SYSTEMS_KERNEL_PATH_RE.fullmatch(rel_path)
        if not m:
            msg = f"Reject `{rel_path}`: invalid systems kernel path"
            record_note(msg)
            if summary_out is not None:
                summary_out["rejected"].append({"path": rel_path, "reason": "invalid systems kernel path"})
            continue
        prob_from_path, kernel_name = m.group(1), m.group(2)
        problem = str(item.get("problem") or prob_from_path).strip()
        if problem != prob_from_path or problem not in known_problems:
            msg = f"Reject `{rel_path}`: unknown or mismatched problem `{problem}`"
            record_note(msg)
            if summary_out is not None:
                summary_out["rejected"].append({"path": rel_path, "reason": f"unknown or mismatched problem `{problem}`"})
            continue
        if changed_files is not None and rel_path not in changed_files:
            msg = f"Reject `{rel_path}`: file was not modified in this PR"
            record_note(msg)
            if summary_out is not None:
                summary_out["rejected"].append({"path": rel_path, "reason": "file was not modified in this PR"})
            continue
        if check_files_exist and not (repo_root / rel_path).is_file():
            msg = f"Reject `{rel_path}`: file does not exist on main"
            record_note(msg)
            if summary_out is not None:
                summary_out["rejected"].append({"path": rel_path, "reason": "file does not exist on main"})
            continue

        raw_ms = item.get("ms")
        if not isinstance(raw_ms, (int, float)) or not math.isfinite(raw_ms) or raw_ms < 0.001 or raw_ms > 600000.0:
            msg = f"Reject `{rel_path}`: implausible ms `{raw_ms}`"
            record_note(msg)
            if summary_out is not None:
                summary_out["rejected"].append({"path": rel_path, "reason": f"implausible ms `{raw_ms}`"})
            continue
        raw_pairs = item.get("pairs")
        if raw_pairs is not None and (not isinstance(raw_pairs, int) or raw_pairs < 20):
            msg = f"Reject `{rel_path}`: insufficient ABABAB pairs `{raw_pairs}` (min 20)"
            record_note(msg)
            if summary_out is not None:
                summary_out["rejected"].append({"path": rel_path, "reason": f"insufficient ABABAB pairs `{raw_pairs}`"})
            continue
        raw_ci_lo = item.get("ci95_low")
        if raw_ci_lo is not None and (not isinstance(raw_ci_lo, (int, float)) or not math.isfinite(raw_ci_lo) or raw_ci_lo <= 1.015):
            msg = f"Reject `{rel_path}`: ci95_low `{raw_ci_lo}` does not clear 1.015 promotion threshold"
            record_note(msg)
            if summary_out is not None:
                summary_out["rejected"].append(
                    {"path": rel_path, "reason": f"ci95_low `{raw_ci_lo}` does not clear 1.015 threshold"}
                )
            continue
        new_ms = round_ms(float(raw_ms))

        chip_entry = find_or_create_chip(board, cpu_model, sku_id)
        prev = chip_entry["records"].get(problem)
        if prev and new_ms >= float(prev["ms"]) and not force:
            msg = f"Keep existing {chip_entry['name']} / {problem}: {prev['ms']} ms <= {new_ms} ms"
            record_note(msg)
            if summary_out is not None:
                summary_out["skipped"].append(
                    {
                        "chip": chip_entry["name"],
                        "problem": problem,
                        "kernel": kernel_name,
                        "reason": f"existing record ({prev['ms']} ms by {prev.get('holder', '?')}) is already faster or equal ({new_ms} ms)",
                    }
                )
            continue

        raw_base = item.get("baseline_ms")
        raw_champ = str(item.get("champion") or "")
        raw_champ_ms = item.get("champion_ms")
        baseline_ms: float | None = None
        if isinstance(raw_base, (int, float)) and math.isfinite(raw_base) and 0.001 <= raw_base <= 600000.0:
            baseline_ms = round_ms(float(raw_base))
        elif (
            raw_champ.endswith("/baseline.c")
            and isinstance(raw_champ_ms, (int, float))
            and math.isfinite(raw_champ_ms)
            and 0.001 <= raw_champ_ms <= 600000.0
        ):
            baseline_ms = round_ms(float(raw_champ_ms))
        elif prev and isinstance(prev.get("baseline_ms"), (int, float)):
            baseline_ms = float(prev["baseline_ms"])

        if github_profile is not None:
            holder = f"@{github_profile['login']}"
        else:
            holder = "community"

        model_raw = sanitize_label(str(item.get("model") or ""), 64)
        model = model_raw if model_raw and model_raw.lower() not in {"unknown", "none"} else None

        record: dict[str, Any] = {"ms": new_ms}
        if baseline_ms is not None:
            record["baseline_ms"] = baseline_ms
        record["holder"] = holder
        if github_profile is not None:
            record["github"] = dict(github_profile)
        if isinstance(pr_number, int) and pr_number > 0:
            record["pr_number"] = pr_number
        if resolved_pr_url:
            record["pr_url"] = resolved_pr_url
        if model:
            record["model"] = model
        record["kernel"] = kernel_name
        record["verification"] = verification
        record["updated_at"] = updated_ts

        prev_ms = float(prev["ms"]) if prev and isinstance(prev.get("ms"), (int, float)) else None
        prev_holder = prev.get("holder") if prev else None
        chip_entry["records"][problem] = record
        updated = True
        record_note(f"Updated {chip_entry['name']} / {problem} -> {new_ms} ms ({kernel_name}, {holder}, {verification})")
        if summary_out is not None:
            summary_out["updates"].append(
                {
                    "chip": chip_entry["name"],
                    "sku_id": chip_entry.get("sku_id"),
                    "problem": problem,
                    "kernel": kernel_name,
                    "path": rel_path,
                    "ms": new_ms,
                    "baseline_ms": baseline_ms,
                    "previous_ms": prev_ms,
                    "previous_holder": prev_holder,
                    "holder": holder,
                    "github": dict(github_profile) if github_profile else None,
                    "model": model,
                    "median_ratio": item.get("median_ratio"),
                    "ci95_low": raw_ci_lo,
                    "pr_number": pr_number,
                    "pr_url": resolved_pr_url,
                    "verification": verification,
                }
            )

    if summary_out is not None:
        summary_out["updated"] = updated

    return updated, notes


def load_pr_meta(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise SystemExit(f"Expected JSON object in --pr-meta file: {path}")

    body = str(data.get("body") or "")
    raw_files = data.get("files")
    changed_files: set[str] | None = None
    if isinstance(raw_files, list):
        changed_files = set()
        for entry in raw_files:
            if isinstance(entry, str) and entry.strip():
                changed_files.add(entry.strip().replace("\\", "/").lstrip("./"))
            elif isinstance(entry, dict):
                p = entry.get("path") or entry.get("filename")
                if isinstance(p, str) and p.strip():
                    changed_files.add(p.strip().replace("\\", "/").lstrip("./"))

    author_obj = data.get("author") or data.get("user")
    pr_author_profile = author_obj if isinstance(author_obj, dict) else None
    pr_author_login = str(pr_author_profile.get("login") or "") if pr_author_profile else None

    raw_num = data.get("number")
    pr_number = int(raw_num) if isinstance(raw_num, int) and raw_num > 0 else None
    pr_url = data.get("html_url") or data.get("url")
    pr_url = str(pr_url) if isinstance(pr_url, str) and pr_url.startswith("https://github.com/") else None
    merged_at = data.get("merged_at") or data.get("mergedAt")
    merged_at = str(merged_at) if isinstance(merged_at, str) and merged_at.strip() else None

    return {
        "body": body,
        "changed_files": changed_files,
        "pr_author": pr_author_login,
        "pr_author_profile": pr_author_profile,
        "pr_number": pr_number,
        "pr_url": pr_url,
        "merged_at": merged_at,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Update records.json from local bench.c or merged PR tokbench-result")
    ap.add_argument("--records", default=str(RECORDS_PATH), help="Path to records.json")
    ap.add_argument("--pr-meta", help="Path to JSON file with GitHub PR metadata (body, author/user, files, number, html_url, merged_at)")
    ap.add_argument("--from-pr-body", help="Path to file containing merged PR body markdown")
    ap.add_argument("--changed-files", help="Optional newline-separated file list from the merged PR")
    ap.add_argument("--pr-author", default=None, help="GitHub login of PR author")
    ap.add_argument("--pr-number", type=int, default=None, help="Merged PR number")
    ap.add_argument("--pr-url", default=None, help="Merged PR HTML URL")
    ap.add_argument("--summary-json", default=None, help="Optional path to write structured JSON update summary")
    ap.add_argument("--preview", action="store_true", help="Dry-run preview for open PRs (skips on-main file existence check)")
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
    ap.add_argument("--github-login", default=None, help="Optional GitHub login to link in local bench mode")
    ap.add_argument("--force", action="store_true", help="Update even if slower than existing record")
    ap.add_argument("--dry-run", action="store_true", help="Print planned changes without writing records.json")
    args = ap.parse_args()

    records_path = Path(args.records)
    board = json.loads(records_path.read_text(encoding="utf-8"))

    if args.pr_meta or args.from_pr_body:
        if args.pr_meta:
            meta = load_pr_meta(Path(args.pr_meta))
            body_text = meta["body"]
            changed_set = meta["changed_files"]
            pr_author = args.pr_author or meta["pr_author"]
            pr_author_profile = meta["pr_author_profile"]
            pr_number = args.pr_number or meta["pr_number"]
            pr_url = args.pr_url or meta["pr_url"]
            merged_at = meta["merged_at"]
        else:
            body_text = Path(args.from_pr_body).read_text(encoding="utf-8")
            changed_set = None
            pr_author = args.pr_author
            pr_author_profile = None
            pr_number = args.pr_number
            pr_url = args.pr_url
            merged_at = None

        if args.changed_files:
            changed_set = {
                line.strip().replace("\\", "/").lstrip("./")
                for line in Path(args.changed_files).read_text(encoding="utf-8").splitlines()
                if line.strip()
            }

        summary: dict[str, Any] = {}
        updated, notes = apply_pr_body(
            board,
            body_text,
            pr_author=pr_author,
            pr_author_profile=pr_author_profile,
            pr_number=pr_number,
            pr_url=pr_url,
            merged_at=merged_at,
            changed_files=changed_set,
            verification=args.verification,
            force=args.force,
            check_files_exist=not args.preview,
            summary_out=summary,
        )
        for note in notes:
            print(f"[BOARD] {note}")
        if args.summary_json:
            Path(args.summary_json).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        if updated and not args.dry_run and not args.preview:
            records_path.write_text(json.dumps(board, indent=2) + "\n", encoding="utf-8")
            print(f"[BOARD] Wrote {records_path}")
        return 0

    if not all([args.chip, args.problem, args.kernel, args.holder]):
        ap.error("Provide --pr-meta, --from-pr-body, or all of --chip, --problem, --kernel, --holder")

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

    github_profile = normalize_github_profile(None, args.github_login) if args.github_login else None
    rec: dict[str, Any] = {
        "ms": new_ms,
        "baseline_ms": base_ms,
        "holder": f"@{github_profile['login']}" if github_profile else args.holder,
    }
    if github_profile:
        rec["github"] = github_profile
    rec["kernel"] = kpath.name
    rec["verification"] = args.verification
    rec["updated_at"] = utc_now_iso()

    chip_entry["records"][args.problem] = rec
    if not args.dry_run:
        records_path.write_text(json.dumps(board, indent=2) + "\n", encoding="utf-8")
    print(f"Updated {records_path} -> {args.chip} / {args.problem} = {new_ms:.2f} ms ({kpath.name})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
