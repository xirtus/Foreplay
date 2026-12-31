#!/usr/bin/env python3
# SPDX-License-Identifier: MPL-2.0
"""Parallel PR collision radar and zero-collision frontier crate scanner.

Scans open GitHub pull requests in parallel (via ``gh`` CLI and
``concurrent.futures.ThreadPoolExecutor``), maps every touched file and
workspace crate (``crates/<name>/...``), checks candidate paths or a live git
worktree diff for exact and directory-prefix collisions, and reports untouched
frontier crates ready for conflict-free parallel work.

Uses Python 3 standard library only.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Any

EXIT_CLEAN = 0
EXIT_ERROR = 1
EXIT_COLLISION = 2

DEFAULT_PR_LIMIT = 200
DEFAULT_WORKERS = 12
GRAPHQL_FILES_PAGE_CAP = 100
DEFAULT_BASE_REF = "origin/master"
FALLBACK_BASE_REFS = ("origin/main", "master", "main")
REPO_SPEC_RE = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")


class RadarError(RuntimeError):
    """Raised when external CLI invocation or input loading fails."""


def normalize_repo_path(raw: str, repo_root: Path | None = None) -> str:
    """Normalize a repository-relative path to POSIX form without edge slashes."""
    text = raw.strip()
    if not text:
        return ""
    if repo_root is not None:
        candidate = Path(text)
        if candidate.is_absolute():
            try:
                text = candidate.resolve().relative_to(repo_root.resolve()).as_posix()
            except ValueError:
                text = candidate.as_posix()
    text = text.replace("\\", "/")
    while text.startswith("./"):
        text = text[2:]
    text = re.sub(r"/+", "/", text)
    text = text.strip("/")
    if text == ".":
        return ""
    return text


def extract_crate_name(path: str) -> str | None:
    """Return ``<name>`` for paths under ``crates/<name>``, otherwise ``None``."""
    norm = normalize_repo_path(path)
    if not norm:
        return None
    parts = norm.split("/")
    if len(parts) >= 2 and parts[0] == "crates" and parts[1]:
        return parts[1]
    return None


def match_path_collision(candidate: str, pr_file: str) -> str | None:
    """Return ``'exact'``, ``'prefix'``, or ``None`` for two normalized paths."""
    if not candidate or not pr_file:
        return None
    if candidate == pr_file:
        return "exact"
    if pr_file.startswith(candidate + "/") or candidate.startswith(pr_file + "/"):
        return "prefix"
    return None


def discover_workspace_crates(crates_dir: Path | None) -> list[str]:
    """Return sorted crate directory names discovered under ``crates_dir``."""
    if crates_dir is None or not crates_dir.is_dir():
        return []
    subdirs = [
        entry
        for entry in sorted(crates_dir.iterdir(), key=lambda p: p.name)
        if entry.is_dir() and not entry.name.startswith(".")
    ]
    with_manifest = [d.name for d in subdirs if (d / "Cargo.toml").is_file()]
    if with_manifest:
        return with_manifest
    return [d.name for d in subdirs]


def _extract_file_list(raw_files: Any) -> list[str]:
    """Normalize PR file lists from ``gh`` JSON, REST JSON, or plain strings."""
    if not raw_files:
        return []
    paths: set[str] = set()
    for item in raw_files:
        if isinstance(item, str):
            norm = normalize_repo_path(item)
        elif isinstance(item, dict):
            raw_path = item.get("path") or item.get("filename") or ""
            norm = normalize_repo_path(str(raw_path))
        else:
            norm = ""
        if norm:
            paths.add(norm)
    return sorted(paths)


def normalize_pr_record(raw: dict[str, Any]) -> dict[str, Any]:
    """Convert a raw PR dictionary into the canonical radar PR record."""
    if "number" not in raw:
        raise RadarError(f"PR record missing required 'number' field: {raw!r}")
    try:
        number = int(raw["number"])
    except (ValueError, TypeError) as exc:
        raise RadarError(f"Invalid PR 'number' value {raw['number']!r}: {exc}") from exc
    head_ref = str(
        raw.get("headRefName")
        or raw.get("head_ref")
        or raw.get("branch")
        or ""
    ).strip()
    files = _extract_file_list(raw.get("files"))
    crates = sorted({c for path in files if (c := extract_crate_name(path))})
    return {
        "number": number,
        "title": str(raw.get("title") or "").strip(),
        "head_ref": head_ref,
        "is_draft": bool(raw.get("isDraft", raw.get("is_draft", False))),
        "url": str(raw.get("url") or "").strip(),
        "file_count": len(files),
        "crates": crates,
        "files": files,
    }


def load_open_prs_from_json(json_path: Path) -> list[dict[str, Any]]:
    """Load open PR records from an offline JSON fixture file."""
    try:
        payload = json.loads(json_path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise RadarError(f"Failed to read fixture file '{json_path}': {exc}") from exc
    except json.JSONDecodeError as exc:
        raise RadarError(f"Invalid JSON in fixture file '{json_path}': {exc}") from exc

    if isinstance(payload, dict):
        if isinstance(payload.get("open_prs"), list):
            raw_list = payload["open_prs"]
        elif isinstance(payload.get("prs"), list):
            raw_list = payload["prs"]
        else:
            raise RadarError(
                "Fixture JSON object must contain an 'open_prs' or 'prs' list."
            )
    elif isinstance(payload, list):
        raw_list = payload
    else:
        raise RadarError("Fixture JSON must be a list of PR objects or an object wrapper.")

    prs = [normalize_pr_record(item) for item in raw_list if isinstance(item, dict)]
    prs.sort(key=lambda pr: pr["number"], reverse=True)
    return prs


def _run_subprocess(
    cmd: list[str],
    cwd: Path | None = None,
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    """Run an external CLI command and capture UTF-8 stdout/stderr."""
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(cwd) if cwd is not None else None,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
    except FileNotFoundError as exc:
        raise RadarError(f"Required executable not found: {cmd[0]}") from exc
    if check and proc.returncode != 0:
        stderr = proc.stderr.strip() or proc.stdout.strip()
        raise RadarError(f"Command failed ({' '.join(cmd)}): {stderr}")
    return proc


def _fetch_pr_files_page(
    pr_number: int,
    page: int | None,
    repo: str | None,
    cwd: Path | None,
) -> list[str]:
    """Fetch one REST page (or paginated stream if ``page is None``) of PR files."""
    base_ep = (
        f"repos/{repo}/pulls/{pr_number}/files"
        if repo
        else f"repos/{{owner}}/{{repo}}/pulls/{pr_number}/files"
    )
    if page is not None:
        cmd = [
            "gh",
            "api",
            f"{base_ep}?per_page=100&page={page}",
            "--jq",
            ".[].filename",
        ]
    else:
        cmd = [
            "gh",
            "api",
            "--paginate",
            f"{base_ep}?per_page=100",
            "--jq",
            ".[].filename",
        ]

    api_proc = _run_subprocess(cmd, cwd=cwd, check=False)
    if api_proc.returncode == 0:
        lines = [line for line in api_proc.stdout.splitlines() if line.strip()]
        return _extract_file_list(lines)

    if page is not None and page > 1:
        raise RadarError(
            f"Failed to fetch page {page} of PR #{pr_number}: "
            f"{api_proc.stderr.strip() or api_proc.stdout.strip()}"
        )

    view_cmd = ["gh", "pr", "view", str(pr_number), "--json", "files"]
    if repo:
        view_cmd.extend(["-R", repo])
    view_proc = _run_subprocess(view_cmd, cwd=cwd, check=True)
    try:
        data = json.loads(view_proc.stdout)
    except json.JSONDecodeError as exc:
        raise RadarError(
            f"Invalid JSON from 'gh pr view {pr_number}': {exc}"
        ) from exc
    return _extract_file_list(data.get("files"))


def fetch_open_prs_live(
    repo: str | None = None,
    workers: int = DEFAULT_WORKERS,
    cwd: Path | None = None,
    limit: int = DEFAULT_PR_LIMIT,
) -> list[dict[str, Any]]:
    """Fetch all open PRs and fan out missing/truncated file pages in parallel."""
    if repo is not None and not REPO_SPEC_RE.match(repo):
        raise RadarError(f"Invalid --repo value '{repo}'; expected 'owner/repo'.")

    base_cmd = ["gh", "pr", "list", "--state", "open", "--limit", str(limit)]
    if repo:
        base_cmd.extend(["-R", repo])

    full_fields = "number,title,headRefName,isDraft,url,changedFiles,files"
    proc = _run_subprocess(base_cmd + ["--json", full_fields], cwd=cwd, check=False)
    tasks: list[tuple[int, int | None]] = []

    if proc.returncode == 0:
        try:
            raw_prs = json.loads(proc.stdout)
        except json.JSONDecodeError as exc:
            raise RadarError(f"Invalid JSON from 'gh pr list': {exc}") from exc
        for pr in raw_prs:
            try:
                pr_num = int(pr["number"])
            except (KeyError, ValueError, TypeError) as exc:
                raise RadarError(f"Malformed PR record from 'gh pr list': {exc}") from exc
            raw_files = pr.get("files")
            changed = pr.get("changedFiles")
            file_len = len(raw_files) if isinstance(raw_files, list) else -1
            needs_more = (
                raw_files is None
                or (isinstance(changed, int) and changed > file_len)
                or (changed is None and file_len >= GRAPHQL_FILES_PAGE_CAP)
            )
            if not needs_more:
                continue
            if isinstance(changed, int) and changed > 0:
                num_pages = min(30, (changed + 99) // 100)
                for page in range(1, num_pages + 1):
                    tasks.append((pr_num, page))
            else:
                tasks.append((pr_num, None))
    else:
        min_fields = "number,title,headRefName,isDraft,url,changedFiles"
        fallback_proc = _run_subprocess(
            base_cmd + ["--json", min_fields], cwd=cwd, check=True
        )
        try:
            raw_prs = json.loads(fallback_proc.stdout)
        except json.JSONDecodeError as exc:
            raise RadarError(f"Invalid JSON from fallback 'gh pr list': {exc}") from exc
        for pr in raw_prs:
            try:
                pr_num = int(pr["number"])
            except (KeyError, ValueError, TypeError) as exc:
                raise RadarError(
                    f"Malformed PR record from fallback 'gh pr list': {exc}"
                ) from exc
            changed = pr.get("changedFiles")
            if isinstance(changed, int) and changed > 0:
                num_pages = min(30, (changed + 99) // 100)
                for page in range(1, num_pages + 1):
                    tasks.append((pr_num, page))
            else:
                tasks.append((pr_num, None))

    fetched_files: dict[int, set[str]] = {}
    if tasks:
        max_workers = max(1, min(workers, len(tasks)))
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            future_map = {
                pool.submit(_fetch_pr_files_page, pr_num, page, repo, cwd): pr_num
                for pr_num, page in tasks
            }
            for future in as_completed(future_map):
                pr_num = future_map[future]
                fetched_files.setdefault(pr_num, set()).update(future.result())

    records: list[dict[str, Any]] = []
    for raw in raw_prs:
        pr_num = int(raw["number"])
        if pr_num in fetched_files:
            enriched = dict(raw)
            enriched["files"] = sorted(fetched_files[pr_num])
            records.append(normalize_pr_record(enriched))
        else:
            records.append(normalize_pr_record(raw))

    records.sort(key=lambda pr: pr["number"], reverse=True)
    return records


def _parse_porcelain_z(raw_output: str) -> list[str]:
    """Parse ``git status --porcelain -uall -z`` output into repo-relative paths."""
    if not raw_output:
        return []
    tokens = raw_output.split("\0")
    paths: list[str] = []
    idx = 0
    while idx < len(tokens):
        token = tokens[idx]
        idx += 1
        if not token or len(token) < 4:
            continue
        status_xy = token[:2]
        path_part = token[3:]
        norm = normalize_repo_path(path_part)
        if norm:
            paths.append(norm)
        if ("R" in status_xy or "C" in status_xy) and idx < len(tokens):
            orig = normalize_repo_path(tokens[idx])
            idx += 1
            if orig:
                paths.append(orig)
    return paths


def _git_ref_exists(worktree_dir: Path, ref: str) -> bool:
    proc = _run_subprocess(
        ["git", "-C", str(worktree_dir), "rev-parse", "--verify", "--quiet", ref],
        check=False,
    )
    return proc.returncode == 0


def collect_worktree_changes(
    worktree_dir: Path,
    base_ref: str = DEFAULT_BASE_REF,
) -> tuple[str | None, list[str]]:
    """Inspect a git worktree and return ``(current_branch, sorted_touched_paths)``."""
    if not worktree_dir.is_dir():
        raise RadarError(f"Worktree directory does not exist: {worktree_dir}")

    branch_proc = _run_subprocess(
        ["git", "-C", str(worktree_dir), "branch", "--show-current"],
        check=True,
    )
    current_branch = branch_proc.stdout.strip() or None

    status_proc = _run_subprocess(
        ["git", "-C", str(worktree_dir), "status", "--porcelain", "-uall", "-z"],
        check=True,
    )
    touched: set[str] = set(_parse_porcelain_z(status_proc.stdout))

    selected_ref: str | None = None
    for candidate_ref in (base_ref, *FALLBACK_BASE_REFS):
        if candidate_ref and _git_ref_exists(worktree_dir, candidate_ref):
            selected_ref = candidate_ref
            break

    if selected_ref is not None:
        diff_proc = _run_subprocess(
            [
                "git",
                "-C",
                str(worktree_dir),
                "diff",
                "--name-only",
                "-z",
                f"{selected_ref}...HEAD",
            ],
            check=False,
        )
        if diff_proc.returncode == 0 and diff_proc.stdout:
            for item in diff_proc.stdout.split("\0"):
                norm = normalize_repo_path(item)
                if norm:
                    touched.add(norm)

    return current_branch, sorted(touched)


def analyze_radar(
    all_open_prs: list[dict[str, Any]],
    candidate_paths: list[str],
    exclude_prs: set[int] | None = None,
    exclude_branch: str | None = None,
    workspace_crates: list[str] | None = None,
    elapsed_ms: int = 0,
) -> dict[str, Any]:
    """Compute peer PR crate coverage, frontier crates, and path collisions."""
    excluded_pr_ids = set(exclude_prs or ())
    active_prs: list[dict[str, Any]] = []
    skipped_prs: list[int] = []

    for pr in all_open_prs:
        pr_num = int(pr["number"])
        pr_branch = str(pr.get("head_ref") or "")
        if pr_num in excluded_pr_ids or (
            exclude_branch and pr_branch and pr_branch == exclude_branch
        ):
            skipped_prs.append(pr_num)
            continue
        active_prs.append(pr)

    active_prs.sort(key=lambda pr: pr["number"], reverse=True)
    skipped_prs.sort()

    touched_crates_map: dict[str, set[int]] = {}
    for pr in active_prs:
        for crate in pr.get("crates", []):
            touched_crates_map.setdefault(crate, set()).add(pr["number"])

    touched_crates = {
        crate: sorted(pr_nums)
        for crate, pr_nums in sorted(touched_crates_map.items())
    }

    all_crates = sorted(set(workspace_crates or ()))
    clean_crates = [crate for crate in all_crates if crate not in touched_crates]

    norm_candidates = sorted(
        {norm for raw in candidate_paths if (norm := normalize_repo_path(raw))}
    )

    collisions: list[dict[str, Any]] = []
    for cand in norm_candidates:
        for pr in active_prs:
            for pr_file in pr["files"]:
                match_type = match_path_collision(cand, pr_file)
                if match_type is not None:
                    collisions.append(
                        {
                            "path": cand,
                            "pr_number": pr["number"],
                            "pr_title": pr["title"],
                            "pr_head_ref": pr["head_ref"],
                            "pr_url": pr["url"],
                            "matched_file": pr_file,
                            "match_type": match_type,
                            "crate": extract_crate_name(pr_file)
                            or extract_crate_name(cand),
                        }
                    )

    collisions.sort(
        key=lambda item: (
            item["path"],
            item["pr_number"],
            item["matched_file"],
        )
    )

    status = "COLLISION" if collisions else "CLEAN"
    return {
        "status": status,
        "pr_count": len(active_prs),
        "open_prs": active_prs,
        "excluded_prs": skipped_prs,
        "excluded_branch": exclude_branch,
        "checked_paths": norm_candidates,
        "touched_crates": touched_crates,
        "clean_crates": clean_crates,
        "collisions": collisions,
        "elapsed_ms": elapsed_ms,
    }


def _escape_md(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ").strip()


def format_markdown(report: dict[str, Any]) -> str:
    """Format the radar report as concise Markdown tables."""
    lines: list[str] = []
    status = report["status"]
    pr_count = report["pr_count"]
    touched_count = len(report["touched_crates"])
    clean_count = len(report["clean_crates"])
    collision_count = len(report["collisions"])

    lines.append(f"### Collision Radar — `{status}`")
    lines.append("")
    summary = (
        f"- **Open PRs:** {pr_count} | **Touched Crates:** {touched_count} "
        f"| **Clean Frontier Crates:** {clean_count} | **Collisions:** {collision_count}"
    )
    if report["excluded_prs"]:
        excluded_str = ", ".join(f"#{n}" for n in report["excluded_prs"])
        summary += f" | **Excluded:** {excluded_str}"
    lines.append(summary)
    lines.append("")

    if report["collisions"]:
        lines.append("#### Collisions")
        lines.append("")
        lines.append("| Candidate Path | Match | PR | Branch | Matched File |")
        lines.append("| --- | --- | --- | --- | --- |")
        for hit in report["collisions"]:
            pr_label = (
                f"[#{hit['pr_number']}]({hit['pr_url']})"
                if hit["pr_url"]
                else f"#{hit['pr_number']}"
            )
            lines.append(
                f"| `{_escape_md(hit['path'])}` | `{hit['match_type']}` | {pr_label} "
                f"| `{_escape_md(hit['pr_head_ref'])}` | `{_escape_md(hit['matched_file'])}` |"
            )
        lines.append("")

    lines.append("#### Active Open PRs")
    lines.append("")
    if report["open_prs"]:
        lines.append("| PR | Branch | Files | Touched Crates | Title |")
        lines.append("| --- | --- | ---: | --- | --- |")
        for pr in report["open_prs"]:
            pr_label = (
                f"[#{pr['number']}]({pr['url']})" if pr["url"] else f"#{pr['number']}"
            )
            crates_str = (
                ", ".join(f"`{c}`" for c in pr["crates"]) if pr["crates"] else "_non-crate_"
            )
            title = _escape_md(pr["title"])
            if len(title) > 72:
                title = title[:69] + "..."
            lines.append(
                f"| {pr_label} | `{_escape_md(pr['head_ref'])}` | {pr['file_count']} "
                f"| {crates_str} | {title} |"
            )
    else:
        lines.append("_No active peer open PRs._")
    lines.append("")

    lines.append(f"#### Zero-Collision Frontier Crates ({clean_count})")
    lines.append("")
    if report["clean_crates"]:
        lines.append(", ".join(f"`{crate}`" for crate in report["clean_crates"]))
    else:
        lines.append("_None discovered (specify `--workspace-crates-dir` if outside workspace)._")
    return "\n".join(lines) + "\n"


def format_text(report: dict[str, Any]) -> str:
    """Format the radar report as a crisp terminal summary."""
    lines: list[str] = []
    status = report["status"]
    pr_count = report["pr_count"]
    touched = report["touched_crates"]
    clean = report["clean_crates"]
    collisions = report["collisions"]

    lines.append(f"=== Collision Radar [{status}] ===")
    meta = (
        f"Open PRs: {pr_count} | Touched crates: {len(touched)} "
        f"| Clean frontier crates: {len(clean)} | Elapsed: {report['elapsed_ms']} ms"
    )
    if report["excluded_prs"]:
        meta += f" | Excluded PRs: {','.join(f'#{n}' for n in report['excluded_prs'])}"
    if report["excluded_branch"]:
        meta += f" | Self branch: {report['excluded_branch']}"
    lines.append(meta)

    if report["checked_paths"]:
        lines.append("")
        if collisions:
            conflict_prs = sorted({c["pr_number"] for c in collisions})
            lines.append(
                f"COLLISIONS ({len(collisions)} hit(s) across "
                f"{len(conflict_prs)} PR(s), checked {len(report['checked_paths'])} path(s)):"
            )
            for hit in collisions:
                lines.append(
                    f"  - [{hit['match_type'].upper()}] {hit['path']} "
                    f"<-> PR #{hit['pr_number']} ({hit['pr_head_ref']}): {hit['matched_file']}"
                )
        else:
            lines.append(
                f"Checked {len(report['checked_paths'])} path(s): ZERO collisions."
            )

    lines.append("")
    lines.append(f"Touched Crates ({len(touched)}):")
    if touched:
        for crate, pr_nums in touched.items():
            prs_str = ", ".join(f"#{n}" for n in pr_nums)
            lines.append(f"  - {crate}: {prs_str}")
    else:
        lines.append("  (none)")

    lines.append("")
    lines.append(f"Zero-Collision Frontier Crates ({len(clean)}):")
    if clean:
        chunk_size = 5
        for idx in range(0, len(clean), chunk_size):
            lines.append("  " + ", ".join(clean[idx : idx + chunk_size]))
    else:
        lines.append("  (none)")

    return "\n".join(lines) + "\n"


def _resolve_default_crates_dir(worktree: Path | None) -> Path | None:
    """Infer ``<repo>/crates`` from worktree, current git top-level, or script location."""
    if worktree is not None and (worktree / "crates").is_dir():
        return worktree / "crates"

    git_top = _run_subprocess(
        ["git", "rev-parse", "--show-toplevel"],
        cwd=worktree,
        check=False,
    )
    if git_top.returncode == 0 and git_top.stdout.strip():
        candidate = Path(git_top.stdout.strip()) / "crates"
        if candidate.is_dir():
            return candidate

    script_candidate = Path(__file__).resolve().parents[1] / "crates"
    if script_candidate.is_dir():
        return script_candidate
    return None


def build_parser() -> argparse.ArgumentParser:
    """Create the command-line argument parser."""
    parser = argparse.ArgumentParser(
        prog="collision_radar.py",
        description=(
            "Scan open PRs in parallel, detect exact/prefix file collisions, "
            "and list zero-collision frontier crates."
        ),
    )
    parser.add_argument(
        "--repo",
        default=None,
        help="Target GitHub repository as 'owner/repo' (defaults to current gh repo).",
    )
    parser.add_argument(
        "--paths",
        nargs="+",
        action="extend",
        default=[],
        help="Candidate file or directory prefix paths to check against open PRs.",
    )
    parser.add_argument(
        "--worktree",
        type=Path,
        default=None,
        help=(
            "Git worktree directory to inspect (reads git status and diff against "
            "origin/master...HEAD, skipping any PR on the worktree's own branch)."
        ),
    )
    parser.add_argument(
        "--exclude-pr",
        type=int,
        action="append",
        default=[],
        help="PR number to exclude from collision checks (repeatable).",
    )
    output_group = parser.add_mutually_exclusive_group()
    output_group.add_argument(
        "--json",
        action="store_true",
        dest="output_json",
        help="Emit structured JSON output.",
    )
    output_group.add_argument(
        "--markdown",
        action="store_true",
        dest="output_markdown",
        help="Emit concise Markdown tables.",
    )
    parser.add_argument(
        "--open-prs-json",
        type=Path,
        default=None,
        help="Offline JSON fixture file of open PRs (disables network/gh calls).",
    )
    parser.add_argument(
        "--workspace-crates-dir",
        type=Path,
        default=None,
        help="Directory containing workspace crates (defaults to <repo>/crates).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=DEFAULT_WORKERS,
        help=f"Maximum parallel worker threads for PR file inspection (default: {DEFAULT_WORKERS}).",
    )
    parser.add_argument(
        "--base-ref",
        default=DEFAULT_BASE_REF,
        help=f"Base git ref for --worktree diff (default: {DEFAULT_BASE_REF}).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point. Returns 0 when clean, 2 on collision, 1 on error."""
    start = time.monotonic()
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        worktree_dir = args.worktree.resolve() if args.worktree is not None else None
        exclude_branch: str | None = None
        candidate_paths: list[str] = []

        if worktree_dir is not None:
            exclude_branch, wt_paths = collect_worktree_changes(
                worktree_dir, base_ref=args.base_ref
            )
            candidate_paths.extend(wt_paths)

        for raw_path in args.paths:
            norm = normalize_repo_path(raw_path, repo_root=worktree_dir)
            if norm:
                candidate_paths.append(norm)

        crates_dir = (
            args.workspace_crates_dir
            if args.workspace_crates_dir is not None
            else _resolve_default_crates_dir(worktree_dir)
        )
        workspace_crates = discover_workspace_crates(crates_dir)

        if args.open_prs_json is not None:
            all_open_prs = load_open_prs_from_json(args.open_prs_json)
        else:
            all_open_prs = fetch_open_prs_live(
                repo=args.repo,
                workers=max(1, args.workers),
                cwd=worktree_dir,
            )

        elapsed_ms = int((time.monotonic() - start) * 1000)
        report = analyze_radar(
            all_open_prs=all_open_prs,
            candidate_paths=candidate_paths,
            exclude_prs=set(args.exclude_pr),
            exclude_branch=exclude_branch,
            workspace_crates=workspace_crates,
            elapsed_ms=elapsed_ms,
        )
    except RadarError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_ERROR

    if args.output_json:
        print(json.dumps(report, indent=2))
    elif args.output_markdown:
        print(format_markdown(report), end="")
    else:
        print(format_text(report), end="")

    return EXIT_COLLISION if report["status"] == "COLLISION" else EXIT_CLEAN


if __name__ == "__main__":
    raise SystemExit(main())
