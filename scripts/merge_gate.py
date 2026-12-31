#!/usr/bin/env python3
# SPDX-License-Identifier: MPL-2.0
"""Strict, zero-dependency GitHub PR merge gate, sweep, and disk headroom CLI.

Eliminates manual bash/jq merge-gate mistakes (such as merging with unresolved
non-outdated review threads, pending CI, or stale recomputation state) and
disk-pressure blind builds across ``xirtus/Foreplay`` and ``Xaebia/sexos``.

Subcommands:
  status [pr...]                 Inspect open PRs (or specific PRs) and gate verdicts
  merge <pr...>                  Merge PRs only when every hard gate check passes
  sweep                          Triage all open PRs and merge-queue state (read-only)
  disk-check [--min-gib 45]      Check free disk space against a GiB threshold

Exit codes:
  0  OK (all checks passed / merged / dry-run clean / disk above threshold)
  1  Blocked / refused (gate rejected a PR, merge rejected, or disk below threshold)
  2  Usage / API error (bad arguments, invalid repo, gh/GraphQL/JSON/OS failure)

Uses Python 3.10+ standard library only plus the ``gh`` CLI.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import math
import re
import shutil
import subprocess
import sys
import time
from typing import Any, Callable, Sequence, TextIO

SCHEMA_VERSION = "merge_gate.v1"
DEFAULT_REPO = "xirtus/Foreplay"
DEFAULT_MIN_GIB = 45.0
DEFAULT_PATH = "/"
DEFAULT_RETRIES = 4
DEFAULT_BACKOFF_SECONDS = 1.5
MAX_BACKOFF_SECONDS = 15.0
DEFAULT_LIMIT = 100
GRAPHQL_PAGE_SIZE = 100
MAX_MERGE_QUEUE_ENTRIES = 5000

EXIT_OK = 0
EXIT_BLOCKED = 1
EXIT_ERROR = 2

REPO_RE = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
BYTES_PER_GIB = 1024 ** 3

QUERY_PR = """\
query($owner: String!, $name: String!, $number: Int!) {
  repository(owner: $owner, name: $name) {
    pullRequest(number: $number) {
      number
      title
      url
      state
      isDraft
      headRefName
      headRefOid
      baseRefName
      mergeable
      mergeStateStatus
      reviewDecision
      mergeQueueEntry {
        position
        state
        estimatedTimeToMerge
      }
      statusCheckRollup {
        state
      }
      reviewThreads(first: 100) {
        totalCount
        pageInfo {
          hasNextPage
          endCursor
        }
        nodes {
          isResolved
          isOutdated
        }
      }
    }
  }
}
"""

QUERY_OPEN_PRS = """\
query($owner: String!, $name: String!, $first: Int!, $after: String) {
  repository(owner: $owner, name: $name) {
    defaultBranchRef {
      name
    }
    pullRequests(
      states: OPEN
      first: $first
      after: $after
      orderBy: {field: UPDATED_AT, direction: DESC}
    ) {
      pageInfo {
        hasNextPage
        endCursor
      }
      nodes {
        number
        title
        url
        state
        isDraft
        headRefName
        headRefOid
        baseRefName
        mergeable
        mergeStateStatus
        reviewDecision
        mergeQueueEntry {
          position
          state
          estimatedTimeToMerge
        }
        statusCheckRollup {
          state
        }
        reviewThreads(first: 100) {
          totalCount
          pageInfo {
            hasNextPage
            endCursor
          }
          nodes {
            isResolved
            isOutdated
          }
        }
      }
    }
  }
}
"""

QUERY_MERGE_QUEUE = """\
query($owner: String!, $name: String!, $branch: String!, $after: String) {
  repository(owner: $owner, name: $name) {
    mergeQueue(branch: $branch) {
      nextEntryEstimatedTimeToMerge
      entries(first: 100, after: $after) {
        totalCount
        pageInfo {
          hasNextPage
          endCursor
        }
        nodes {
          position
          state
          pullRequest {
            number
            title
            headRefOid
          }
        }
      }
    }
  }
}
"""

QUERY_REVIEW_THREADS = """\
query($owner: String!, $name: String!, $number: Int!, $after: String) {
  repository(owner: $owner, name: $name) {
    pullRequest(number: $number) {
      reviewThreads(first: 100, after: $after) {
        totalCount
        pageInfo {
          hasNextPage
          endCursor
        }
        nodes {
          isResolved
          isOutdated
        }
      }
    }
  }
}
"""

CommandRunner = Callable[[list[str]], subprocess.CompletedProcess[str]]
SleepFn = Callable[[float], None]
DiskUsageFn = Callable[[str], Any]


class UsageError(ValueError):
    """Raised for invalid CLI arguments or malformed identifiers."""


class ApiError(RuntimeError):
    """Raised when ``gh``, GraphQL, or OS calls fail."""


@dataclass(frozen=True)
class PrSnapshot:
    number: int
    title: str
    url: str
    state: str
    is_draft: bool
    head_ref_name: str
    head_ref_oid: str
    base_ref_name: str
    mergeable: str
    merge_state_status: str
    ci_state: str
    review_decision: str | None
    unresolved_threads: int
    outdated_unresolved_threads: int
    total_threads: int
    mq_position: int | None = None
    mq_state: str | None = None
    mq_eta_seconds: int | None = None

    @property
    def in_merge_queue(self) -> bool:
        return self.mq_position is not None or self.mq_state is not None


@dataclass(frozen=True)
class GateVerdict:
    ready: bool
    retryable_unknown: bool
    reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "ready": self.ready,
            "retryableUnknown": self.retryable_unknown,
            "reasons": list(self.reasons),
        }


@dataclass(frozen=True)
class MergeQueueSummary:
    branch: str
    total_entries: int
    next_eta_seconds: int | None
    state_counts: dict[str, int]
    entries: list[dict[str, Any]]


def default_runner(cmd: list[str]) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError as exc:
        raise ApiError(f"failed to execute {cmd[0]!r}: {exc}") from exc


def parse_repo(raw: str) -> tuple[str, str]:
    repo = raw.strip()
    if not REPO_RE.match(repo):
        raise UsageError(f"invalid repository {raw!r}; expected owner/repo")
    owner, name = repo.split("/", 1)
    return owner, name


def parse_pr_number(raw: str) -> int:
    text = raw.strip()
    if text.startswith("#"):
        text = text[1:]
    if not text.isdigit():
        raise UsageError(f"invalid PR number {raw!r}")
    num = int(text)
    if num <= 0:
        raise UsageError(f"invalid PR number {raw!r}; must be positive")
    return num


def _validate_non_negative_finite(value: float, label: str) -> float:
    if not math.isfinite(value) or value < 0:
        raise UsageError(f"{label} must be a finite number >= 0, got {value!r}")
    return value


def _run_graphql(
    query: str,
    variables: dict[str, Any],
    runner: CommandRunner,
) -> dict[str, Any]:
    cmd = ["gh", "api", "graphql", "-f", f"query={query}"]
    for key, value in variables.items():
        if value is None:
            continue
        if isinstance(value, bool):
            cmd.extend(["-F", f"{key}={'true' if value else 'false'}"])
        elif isinstance(value, int):
            cmd.extend(["-F", f"{key}={value}"])
        else:
            cmd.extend(["-f", f"{key}={value}"])

    proc = runner(cmd)
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip() or f"exit {proc.returncode}"
        raise ApiError(f"gh api graphql failed: {detail}")

    try:
        payload = json.loads(proc.stdout or "")
    except json.JSONDecodeError as exc:
        raise ApiError(f"invalid JSON from gh api graphql: {exc}") from exc

    if not isinstance(payload, dict):
        raise ApiError("unexpected non-object response from gh api graphql")

    errors = payload.get("errors")
    if errors:
        messages = []
        if isinstance(errors, list):
            for err in errors:
                if isinstance(err, dict) and err.get("message"):
                    messages.append(str(err["message"]))
                else:
                    messages.append(str(err))
        else:
            messages.append(str(errors))
        raise ApiError(f"GraphQL error: {'; '.join(messages)}")

    data = payload.get("data")
    if not isinstance(data, dict):
        raise ApiError("GraphQL response missing 'data' object")
    return data


def _count_threads(nodes: Any) -> tuple[int, int]:
    """Return ``(unresolved_non_outdated, unresolved_outdated)`` counts."""
    if not isinstance(nodes, list):
        return 0, 0
    unresolved = 0
    outdated_unresolved = 0
    for node in nodes:
        if not isinstance(node, dict):
            # Fail closed on malformed entries.
            unresolved += 1
            continue
        is_resolved = bool(node.get("isResolved", False))
        is_outdated = bool(node.get("isOutdated", False))
        if not is_resolved:
            if is_outdated:
                outdated_unresolved += 1
            else:
                unresolved += 1
    return unresolved, outdated_unresolved


def _next_page_cursor(
    page_info: Any,
    seen_cursors: set[str],
    context: str,
) -> str | None:
    """Validate GraphQL ``pageInfo`` and return the next cursor, or ``None``."""
    if page_info is None:
        return None
    if not isinstance(page_info, dict):
        raise ApiError(f"{context} malformed pageInfo payload")
    if not bool(page_info.get("hasNextPage", False)):
        return None
    cursor = page_info.get("endCursor")
    if not isinstance(cursor, str) or not cursor.strip():
        raise ApiError(f"{context} pagination missing endCursor")
    if cursor in seen_cursors:
        raise ApiError(f"{context} pagination cursor stalled")
    seen_cursors.add(cursor)
    return cursor


def _collect_review_thread_counts(
    owner: str,
    name: str,
    pr_number: int,
    initial_conn: Any,
    runner: CommandRunner,
) -> tuple[int, int, int]:
    """Return ``(unresolved_non_outdated, outdated_unresolved, total_count)``."""
    if initial_conn is None:
        return 0, 0, 0
    if not isinstance(initial_conn, dict):
        raise ApiError(f"PR #{pr_number}: malformed reviewThreads payload")

    context = f"PR #{pr_number}: reviewThreads"
    unresolved, outdated_unresolved = _count_threads(initial_conn.get("nodes"))
    total_count = int(initial_conn.get("totalCount") or 0)
    seen_cursors: set[str] = set()
    cursor = _next_page_cursor(initial_conn.get("pageInfo"), seen_cursors, context)

    while cursor is not None:
        data = _run_graphql(
            QUERY_REVIEW_THREADS,
            {"owner": owner, "name": name, "number": pr_number, "after": cursor},
            runner,
        )
        repo_node = data.get("repository")
        pr_node = repo_node.get("pullRequest") if isinstance(repo_node, dict) else None
        if not isinstance(pr_node, dict):
            raise ApiError(f"PR #{pr_number}: missing pullRequest during thread pagination")
        conn = pr_node.get("reviewThreads")
        if not isinstance(conn, dict):
            raise ApiError(f"PR #{pr_number}: malformed reviewThreads page")
        u_add, o_add = _count_threads(conn.get("nodes"))
        unresolved += u_add
        outdated_unresolved += o_add
        if conn.get("totalCount") is not None:
            total_count = max(total_count, int(conn["totalCount"]))
        cursor = _next_page_cursor(conn.get("pageInfo"), seen_cursors, context)

    return unresolved, outdated_unresolved, total_count


def _snapshot_from_node(
    owner: str,
    name: str,
    node: dict[str, Any],
    runner: CommandRunner,
) -> PrSnapshot:
    number = int(node["number"])
    unresolved, outdated_unresolved, total_threads = _collect_review_thread_counts(
        owner, name, number, node.get("reviewThreads"), runner
    )

    rollup = node.get("statusCheckRollup")
    if isinstance(rollup, dict) and rollup.get("state"):
        ci_state = str(rollup["state"]).upper()
    else:
        ci_state = "MISSING"

    mq = node.get("mergeQueueEntry")
    mq_position: int | None = None
    mq_state: str | None = None
    mq_eta: int | None = None
    if isinstance(mq, dict):
        if mq.get("position") is not None:
            mq_position = int(mq["position"])
        if mq.get("state") is not None:
            mq_state = str(mq["state"]).upper()
        if mq.get("estimatedTimeToMerge") is not None:
            mq_eta = int(mq["estimatedTimeToMerge"])

    return PrSnapshot(
        number=number,
        title=str(node.get("title") or ""),
        url=str(node.get("url") or ""),
        state=str(node.get("state") or "UNKNOWN").upper(),
        is_draft=bool(node.get("isDraft", False)),
        head_ref_name=str(node.get("headRefName") or ""),
        head_ref_oid=str(node.get("headRefOid") or ""),
        base_ref_name=str(node.get("baseRefName") or ""),
        mergeable=str(node.get("mergeable") or "UNKNOWN").upper(),
        merge_state_status=str(node.get("mergeStateStatus") or "UNKNOWN").upper(),
        ci_state=ci_state,
        review_decision=(
            str(node["reviewDecision"]).upper() if node.get("reviewDecision") else None
        ),
        unresolved_threads=unresolved,
        outdated_unresolved_threads=outdated_unresolved,
        total_threads=total_threads,
        mq_position=mq_position,
        mq_state=mq_state,
        mq_eta_seconds=mq_eta,
    )


def fetch_pr_snapshot(
    owner: str,
    name: str,
    pr_number: int,
    runner: CommandRunner,
) -> PrSnapshot:
    data = _run_graphql(
        QUERY_PR,
        {"owner": owner, "name": name, "number": pr_number},
        runner,
    )
    repo_node = data.get("repository")
    if not isinstance(repo_node, dict):
        raise ApiError(f"repository {owner}/{name} not found")
    pr_node = repo_node.get("pullRequest")
    if not isinstance(pr_node, dict):
        raise ApiError(f"PR #{pr_number} not found in {owner}/{name}")
    return _snapshot_from_node(owner, name, pr_node, runner)


def fetch_open_prs(
    owner: str,
    name: str,
    limit: int,
    runner: CommandRunner,
) -> tuple[str | None, list[PrSnapshot]]:
    if limit <= 0:
        raise UsageError(f"--limit must be >= 1, got {limit}")
    snapshots: list[PrSnapshot] = []
    default_branch: str | None = None
    cursor: str | None = None
    seen_cursors: set[str] = set()

    while len(snapshots) < limit:
        page_size = min(GRAPHQL_PAGE_SIZE, limit - len(snapshots))
        data = _run_graphql(
            QUERY_OPEN_PRS,
            {"owner": owner, "name": name, "first": page_size, "after": cursor},
            runner,
        )
        repo_node = data.get("repository")
        if not isinstance(repo_node, dict):
            raise ApiError(f"repository {owner}/{name} not found")
        if default_branch is None:
            ref = repo_node.get("defaultBranchRef")
            if isinstance(ref, dict) and ref.get("name"):
                default_branch = str(ref["name"])

        conn = repo_node.get("pullRequests")
        if not isinstance(conn, dict):
            raise ApiError(f"malformed pullRequests payload for {owner}/{name}")
        nodes = conn.get("nodes") or []
        if not isinstance(nodes, list):
            raise ApiError(f"malformed pullRequests.nodes for {owner}/{name}")
        for node in nodes:
            if isinstance(node, dict):
                snapshots.append(_snapshot_from_node(owner, name, node, runner))

        if len(snapshots) >= limit:
            break
        cursor = _next_page_cursor(
            conn.get("pageInfo"),
            seen_cursors,
            f"pullRequests ({owner}/{name})",
        )
        if cursor is None:
            break

    return default_branch, snapshots


def fetch_merge_queue(
    owner: str,
    name: str,
    branch: str,
    runner: CommandRunner,
    *,
    max_entries: int = MAX_MERGE_QUEUE_ENTRIES,
) -> MergeQueueSummary | None:
    if max_entries <= 0:
        raise UsageError(f"max_entries must be >= 1, got {max_entries}")

    context = f"mergeQueue ({owner}/{name}@{branch})"
    cursor: str | None = None
    seen_cursors: set[str] = set()
    state_counts: dict[str, int] = {}
    entries: list[dict[str, Any]] = []
    total_entries = 0
    eta: int | None = None
    first_page = True

    while True:
        data = _run_graphql(
            QUERY_MERGE_QUEUE,
            {"owner": owner, "name": name, "branch": branch, "after": cursor},
            runner,
        )
        repo_node = data.get("repository")
        if not isinstance(repo_node, dict):
            if first_page:
                return None
            raise ApiError(f"{context} missing repository during pagination")
        mq = repo_node.get("mergeQueue")
        if not isinstance(mq, dict):
            if first_page:
                return None
            raise ApiError(f"{context} missing mergeQueue during pagination")

        if eta is None:
            eta_raw = mq.get("nextEntryEstimatedTimeToMerge")
            if eta_raw is not None:
                eta = int(eta_raw)

        entries_conn = mq.get("entries")
        if entries_conn is None and first_page:
            entries_conn = {}
        if not isinstance(entries_conn, dict):
            raise ApiError(f"{context} malformed entries payload")

        raw_total = entries_conn.get("totalCount")
        if raw_total is not None:
            total_entries = max(total_entries, int(raw_total))

        raw_nodes = entries_conn.get("nodes")
        if raw_nodes is None:
            raw_nodes = []
        if not isinstance(raw_nodes, list):
            raise ApiError(f"{context} malformed entries.nodes payload")

        for node in raw_nodes:
            if not isinstance(node, dict):
                continue
            state = str(node.get("state") or "UNKNOWN").upper()
            state_counts[state] = state_counts.get(state, 0) + 1
            pr = node.get("pullRequest") or {}
            entries.append(
                {
                    "position": node.get("position"),
                    "state": state,
                    "number": pr.get("number") if isinstance(pr, dict) else None,
                    "title": pr.get("title") if isinstance(pr, dict) else "",
                    "headRefOid": pr.get("headRefOid") if isinstance(pr, dict) else "",
                }
            )
            if len(entries) > max_entries:
                raise ApiError(f"{context} exceeded entry cap ({max_entries})")

        first_page = False
        cursor = _next_page_cursor(entries_conn.get("pageInfo"), seen_cursors, context)
        if cursor is None:
            break
        if len(entries) >= max_entries:
            raise ApiError(f"{context} exceeded entry cap ({max_entries})")

    return MergeQueueSummary(
        branch=branch,
        total_entries=total_entries,
        next_eta_seconds=eta,
        state_counts=dict(sorted(state_counts.items())),
        entries=entries,
    )


def evaluate_gate(snap: PrSnapshot) -> GateVerdict:
    """Evaluate every hard merge-gate invariant without short-circuiting.

    Only transient GitHub recomputation states (``mergeable == "UNKNOWN"`` or
    ``mergeStateStatus == "UNKNOWN"``) are eligible for bounded retry, and only
    when no hard blocker (draft, conflict, DIRTY, non-SUCCESS CI, unresolved
    non-outdated threads, closed/merged state, or active merge-queue entry) is
    present.
    """
    reasons: list[str] = []
    has_hard_blocker = False
    has_unknown = False

    if snap.state != "OPEN":
        reasons.append(f"state={snap.state}")
        has_hard_blocker = True

    if snap.is_draft:
        reasons.append("draft")
        has_hard_blocker = True

    if snap.in_merge_queue:
        pos = "?" if snap.mq_position is None else str(snap.mq_position)
        mq_state = snap.mq_state or "UNKNOWN"
        reasons.append(f"in_merge_queue(pos={pos},state={mq_state})")
        has_hard_blocker = True

    if snap.mergeable != "MERGEABLE":
        reasons.append(f"mergeable={snap.mergeable}")
        if snap.mergeable == "UNKNOWN":
            has_unknown = True
        else:
            has_hard_blocker = True

    if snap.merge_state_status != "CLEAN":
        reasons.append(f"mergeStateStatus={snap.merge_state_status}")
        if snap.merge_state_status == "UNKNOWN":
            has_unknown = True
        else:
            has_hard_blocker = True

    if snap.ci_state != "SUCCESS":
        reasons.append(f"ci={snap.ci_state}")
        has_hard_blocker = True

    if not snap.head_ref_oid.strip():
        reasons.append("missing_head_ref_oid")
        has_hard_blocker = True

    if snap.unresolved_threads > 0:
        reasons.append(f"unresolved_threads={snap.unresolved_threads}")
        has_hard_blocker = True

    ready = len(reasons) == 0
    retryable_unknown = (not ready) and (not has_hard_blocker) and has_unknown
    return GateVerdict(
        ready=ready,
        retryable_unknown=retryable_unknown,
        reasons=tuple(reasons),
    )


def evaluate_pr_with_retries(
    owner: str,
    name: str,
    pr_number: int,
    *,
    retries: int,
    backoff_seconds: float,
    runner: CommandRunner,
    sleep_fn: SleepFn,
) -> tuple[PrSnapshot, GateVerdict, int]:
    """Fetch PR snapshot and retry bounded times strictly on transient UNKNOWN."""
    attempts = 0
    while True:
        snap = fetch_pr_snapshot(owner, name, pr_number, runner)
        verdict = evaluate_gate(snap)
        if verdict.ready or not verdict.retryable_unknown or attempts >= retries:
            return snap, verdict, attempts
        delay = min(backoff_seconds * (2 ** attempts), MAX_BACKOFF_SECONDS)
        sleep_fn(delay)
        attempts += 1


MERGE_STRATEGIES = ("squash", "merge", "rebase")
DEFAULT_MERGE_STRATEGY = "squash"


def build_merge_command(
    repo: str,
    snap: PrSnapshot,
    *,
    strategy: str = DEFAULT_MERGE_STRATEGY,
    delete_branch: bool,
) -> list[str]:
    if strategy not in MERGE_STRATEGIES:
        raise UsageError(
            f"invalid merge strategy {strategy!r}; "
            f"expected one of {', '.join(MERGE_STRATEGIES)}"
        )
    head_oid = snap.head_ref_oid.strip()
    if not head_oid:
        raise ApiError(
            f"PR #{snap.number}: refusing merge without headRefOid (--match-head-commit)"
        )
    cmd = ["gh", "pr", "merge", str(snap.number), "-R", repo, f"--{strategy}"]
    if delete_branch:
        cmd.append("--delete-branch")
    cmd.extend(["--match-head-commit", head_oid])
    return cmd


def _snapshot_to_dict(snap: PrSnapshot, verdict: GateVerdict) -> dict[str, Any]:
    return {
        "number": snap.number,
        "title": snap.title,
        "url": snap.url,
        "state": snap.state,
        "isDraft": snap.is_draft,
        "headRefName": snap.head_ref_name,
        "headRefOid": snap.head_ref_oid,
        "baseRefName": snap.base_ref_name,
        "mergeable": snap.mergeable,
        "mergeStateStatus": snap.merge_state_status,
        "ciState": snap.ci_state,
        "reviewDecision": snap.review_decision,
        "unresolvedThreads": snap.unresolved_threads,
        "outdatedUnresolvedThreads": snap.outdated_unresolved_threads,
        "totalThreads": snap.total_threads,
        "mergeQueueEntry": (
            {
                "position": snap.mq_position,
                "state": snap.mq_state,
                "estimatedTimeToMerge": snap.mq_eta_seconds,
            }
            if snap.in_merge_queue
            else None
        ),
        "gate": verdict.to_dict(),
    }


def _truncate(text: str, width: int = 72) -> str:
    clean = " ".join(text.split())
    if len(clean) <= width:
        return clean
    return clean[: width - 1] + "…"


def _format_pr_line(snap: PrSnapshot, verdict: GateVerdict) -> str:
    if verdict.ready:
        tag = "READY  "
    elif snap.in_merge_queue:
        tag = "QUEUED "
    else:
        tag = "BLOCKED"
    draft = " draft" if snap.is_draft else ""
    mq = f" mq={snap.mq_position}:{snap.mq_state}" if snap.in_merge_queue else ""
    reasons = f" [{', '.join(verdict.reasons)}]" if verdict.reasons else ""
    return (
        f"#{snap.number:<5} {tag}{draft} "
        f"{snap.mergeable}/{snap.merge_state_status} "
        f"ci={snap.ci_state} unres={snap.unresolved_threads}{mq}"
        f"{reasons} — {_truncate(snap.title)}"
    )


def _emit_json(out: TextIO, payload: dict[str, Any]) -> None:
    out.write(json.dumps(payload, indent=2) + "\n")


def _handle_status(
    args: argparse.Namespace,
    runner: CommandRunner,
    out: TextIO,
) -> int:
    owner, name = parse_repo(args.repo)
    repo = f"{owner}/{name}"
    if args.prs:
        pr_nums = [parse_pr_number(raw) for raw in args.prs]
        snapshots = [fetch_pr_snapshot(owner, name, n, runner) for n in pr_nums]
    else:
        _, snapshots = fetch_open_prs(owner, name, args.limit, runner)

    entries = [(snap, evaluate_gate(snap)) for snap in snapshots]
    ready_count = sum(1 for _, v in entries if v.ready)
    blocked_count = len(entries) - ready_count

    if args.json:
        _emit_json(
            out,
            {
                "schema": SCHEMA_VERSION,
                "command": "status",
                "repo": repo,
                "ok": (blocked_count == 0) if args.strict else True,
                "summary": {
                    "total": len(entries),
                    "ready": ready_count,
                    "blocked": blocked_count,
                },
                "pullRequests": [_snapshot_to_dict(s, v) for s, v in entries],
            },
        )
    else:
        out.write(
            f"merge_gate status ({repo}): {len(entries)} PR(s), "
            f"{ready_count} ready, {blocked_count} blocked\n"
        )
        for snap, verdict in entries:
            out.write(_format_pr_line(snap, verdict) + "\n")

    if args.strict and blocked_count > 0:
        return EXIT_BLOCKED
    return EXIT_OK


def _handle_sweep(
    args: argparse.Namespace,
    runner: CommandRunner,
    out: TextIO,
) -> int:
    owner, name = parse_repo(args.repo)
    repo = f"{owner}/{name}"
    default_branch, snapshots = fetch_open_prs(owner, name, args.limit, runner)
    mq_summary = (
        fetch_merge_queue(owner, name, default_branch, runner)
        if default_branch
        else None
    )

    ready: list[tuple[PrSnapshot, GateVerdict]] = []
    queued: list[tuple[PrSnapshot, GateVerdict]] = []
    blocked: list[tuple[PrSnapshot, GateVerdict]] = []
    blocker_counts: dict[str, int] = {}

    for snap in snapshots:
        verdict = evaluate_gate(snap)
        if verdict.ready:
            ready.append((snap, verdict))
        elif snap.in_merge_queue:
            queued.append((snap, verdict))
        else:
            blocked.append((snap, verdict))
            for reason in verdict.reasons:
                key = reason.split("=", 1)[0] if reason.startswith("unresolved_threads=") else reason
                blocker_counts[key] = blocker_counts.get(key, 0) + 1

    sorted_blockers = dict(sorted(blocker_counts.items(), key=lambda kv: (-kv[1], kv[0])))

    if args.json:
        _emit_json(
            out,
            {
                "schema": SCHEMA_VERSION,
                "command": "sweep",
                "repo": repo,
                "defaultBranch": default_branch,
                "ok": (len(blocked) == 0) if args.fail_on_blocked else True,
                "summary": {
                    "totalOpen": len(snapshots),
                    "ready": len(ready),
                    "queued": len(queued),
                    "blocked": len(blocked),
                    "blockers": sorted_blockers,
                },
                "mergeQueue": asdict(mq_summary) if mq_summary is not None else None,
                "ready": [_snapshot_to_dict(s, v) for s, v in ready],
                "queued": [_snapshot_to_dict(s, v) for s, v in queued],
                "blocked": [_snapshot_to_dict(s, v) for s, v in blocked],
            },
        )
    else:
        mq_text = (
            f", MQ({mq_summary.branch})={mq_summary.total_entries} {mq_summary.state_counts}"
            if mq_summary is not None
            else ""
        )
        out.write(
            f"merge_gate sweep ({repo}): {len(snapshots)} open — "
            f"{len(ready)} ready, {len(queued)} queued, {len(blocked)} blocked{mq_text}\n"
        )
        if sorted_blockers:
            breakdown = ", ".join(f"{k}: {v}" for k, v in sorted_blockers.items())
            out.write(f"  blockers: {breakdown}\n")
        for label, bucket in (("READY", ready), ("QUEUED", queued), ("BLOCKED", blocked)):
            if not bucket:
                continue
            out.write(f"\n[{label} ({len(bucket)})]\n")
            for snap, verdict in bucket:
                out.write("  " + _format_pr_line(snap, verdict) + "\n")

    if args.fail_on_blocked and blocked:
        return EXIT_BLOCKED
    return EXIT_OK


def _handle_merge(
    args: argparse.Namespace,
    runner: CommandRunner,
    sleep_fn: SleepFn,
    out: TextIO,
) -> int:
    owner, name = parse_repo(args.repo)
    repo = f"{owner}/{name}"
    if args.retries < 0:
        raise UsageError(f"--retries must be >= 0, got {args.retries}")
    _validate_non_negative_finite(args.backoff, "--backoff")
    pr_nums = [parse_pr_number(raw) for raw in args.prs]

    results: list[dict[str, Any]] = []
    any_blocked = False

    for num in pr_nums:
        snap, verdict, retries_used = evaluate_pr_with_retries(
            owner,
            name,
            num,
            retries=args.retries,
            backoff_seconds=args.backoff,
            runner=runner,
            sleep_fn=sleep_fn,
        )
        if not verdict.ready:
            any_blocked = True
            results.append(
                {
                    "number": num,
                    "action": "REFUSED",
                    "merged": False,
                    "queued": False,
                    "dryRun": bool(args.dry_run),
                    "retries": retries_used,
                    "snapshot": _snapshot_to_dict(snap, verdict),
                    "error": None,
                }
            )
            continue

        cmd = build_merge_command(
            repo,
            snap,
            strategy=args.strategy,
            delete_branch=bool(args.delete_branch),
        )
        if args.dry_run:
            results.append(
                {
                    "number": num,
                    "action": "DRY_RUN_WOULD_MERGE",
                    "merged": False,
                    "queued": False,
                    "dryRun": True,
                    "retries": retries_used,
                    "command": cmd,
                    "snapshot": _snapshot_to_dict(snap, verdict),
                    "error": None,
                }
            )
            continue

        proc = runner(cmd)
        if proc.returncode != 0:
            any_blocked = True
            detail = (proc.stderr or proc.stdout or "").strip() or f"exit {proc.returncode}"
            results.append(
                {
                    "number": num,
                    "action": "MERGE_FAILED",
                    "merged": False,
                    "queued": False,
                    "dryRun": False,
                    "retries": retries_used,
                    "command": cmd,
                    "snapshot": _snapshot_to_dict(snap, verdict),
                    "error": detail,
                }
            )
            continue

        post_snap = fetch_pr_snapshot(owner, name, num, runner)
        post_verdict = evaluate_gate(post_snap)
        if post_snap.state == "MERGED":
            results.append(
                {
                    "number": num,
                    "action": "MERGED",
                    "merged": True,
                    "queued": False,
                    "dryRun": False,
                    "retries": retries_used,
                    "command": cmd,
                    "snapshot": _snapshot_to_dict(post_snap, post_verdict),
                    "error": None,
                }
            )
        elif post_snap.in_merge_queue:
            results.append(
                {
                    "number": num,
                    "action": "QUEUED",
                    "merged": False,
                    "queued": True,
                    "dryRun": False,
                    "retries": retries_used,
                    "command": cmd,
                    "snapshot": _snapshot_to_dict(post_snap, post_verdict),
                    "error": None,
                }
            )
        else:
            any_blocked = True
            results.append(
                {
                    "number": num,
                    "action": "MERGE_UNCONFIRMED",
                    "merged": False,
                    "queued": False,
                    "dryRun": False,
                    "retries": retries_used,
                    "command": cmd,
                    "snapshot": _snapshot_to_dict(post_snap, post_verdict),
                    "error": (
                        f"unexpected post-merge state={post_snap.state} "
                        "(no mergeQueueEntry)"
                    ),
                }
            )

    ok = not any_blocked
    if args.json:
        _emit_json(
            out,
            {
                "schema": SCHEMA_VERSION,
                "command": "merge",
                "repo": repo,
                "dryRun": bool(args.dry_run),
                "ok": ok,
                "results": results,
            },
        )
    else:
        for item in results:
            action = item["action"]
            num = item["number"]
            retries_note = f" (retries={item['retries']})" if item["retries"] else ""
            gate = item["snapshot"]["gate"]
            if action == "REFUSED":
                reasons = ", ".join(gate["reasons"])
                out.write(f"#{num} REFUSED{retries_note}: {reasons}\n")
            elif action == "DRY_RUN_WOULD_MERGE":
                out.write(
                    f"#{num} DRY-RUN WOULD MERGE{retries_note}: "
                    f"{' '.join(item['command'])}\n"
                )
            elif action == "MERGE_FAILED":
                out.write(f"#{num} MERGE FAILED{retries_note}: {item['error']}\n")
            elif action == "MERGE_UNCONFIRMED":
                out.write(f"#{num} MERGE UNCONFIRMED{retries_note}: {item['error']}\n")
            elif action == "QUEUED":
                mq = item["snapshot"].get("mergeQueueEntry") or {}
                pos = "?" if mq.get("position") is None else str(mq["position"])
                mq_state = mq.get("state") or "UNKNOWN"
                out.write(
                    f"#{num} QUEUED{retries_note} (pos={pos}, state={mq_state}): "
                    f"{' '.join(item['command'])}\n"
                )
            else:
                out.write(f"#{num} MERGED{retries_note}: {' '.join(item['command'])}\n")

    return EXIT_OK if ok else EXIT_BLOCKED


def _handle_disk_check(
    args: argparse.Namespace,
    disk_usage_fn: DiskUsageFn,
    out: TextIO,
) -> int:
    min_gib = _validate_non_negative_finite(args.min_gib, "--min-gib")
    path = args.path
    try:
        usage = disk_usage_fn(path)
    except OSError as exc:
        raise ApiError(f"disk-check failed for {path!r}: {exc}") from exc

    total_gib = usage.total / BYTES_PER_GIB
    used_gib = usage.used / BYTES_PER_GIB
    free_gib = usage.free / BYTES_PER_GIB
    used_pct = (usage.used / usage.total * 100.0) if usage.total > 0 else 0.0
    ok = free_gib >= min_gib

    if args.json:
        _emit_json(
            out,
            {
                "schema": SCHEMA_VERSION,
                "command": "disk-check",
                "path": path,
                "ok": ok,
                "freeGib": round(free_gib, 3),
                "usedGib": round(used_gib, 3),
                "totalGib": round(total_gib, 3),
                "usedPercent": round(used_pct, 2),
                "minGib": min_gib,
            },
        )
    else:
        label = "DISK OK" if ok else "DISK LOW"
        out.write(
            f"{label}: {free_gib:.1f} GiB free / {total_gib:.1f} GiB total "
            f"({used_pct:.1f}% used, min {min_gib:.1f} GiB) at {path}\n"
        )

    return EXIT_OK if ok else EXIT_BLOCKED


def _add_common_flags(parser: argparse.ArgumentParser, *, with_repo: bool, suppress: bool) -> None:
    if with_repo:
        parser.add_argument(
            "-R",
            "--repo",
            default=argparse.SUPPRESS if suppress else DEFAULT_REPO,
            help=f"GitHub repository in owner/repo format (default: {DEFAULT_REPO})",
        )
    parser.add_argument(
        "--json",
        action="store_true",
        default=argparse.SUPPRESS if suppress else False,
        help="Emit structured JSON output to stdout",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="merge_gate.py",
        description=(
            "Strict GitHub PR merge gate, open-PR/MQ sweep, and disk headroom checker."
        ),
    )
    _add_common_flags(parser, with_repo=True, suppress=False)

    sub = parser.add_subparsers(dest="command", required=True)

    p_status = sub.add_parser("status", help="Inspect open PRs (or specific PRs)")
    _add_common_flags(p_status, with_repo=True, suppress=True)
    p_status.add_argument("prs", nargs="*", help="Optional PR numbers to inspect")
    p_status.add_argument(
        "--limit",
        type=int,
        default=DEFAULT_LIMIT,
        help=f"Maximum open PRs to inspect (default: {DEFAULT_LIMIT})",
    )
    p_status.add_argument(
        "--strict",
        action="store_true",
        help="Exit 1 if any inspected PR is blocked",
    )

    p_merge = sub.add_parser("merge", help="Gate and merge one or more PRs")
    _add_common_flags(p_merge, with_repo=True, suppress=True)
    p_merge.add_argument("prs", nargs="+", help="PR numbers to gate and merge")
    strategy_group = p_merge.add_mutually_exclusive_group()
    strategy_group.add_argument(
        "--squash",
        dest="strategy",
        action="store_const",
        const="squash",
        help="Pass --squash to gh pr merge (default)",
    )
    strategy_group.add_argument(
        "--merge",
        dest="strategy",
        action="store_const",
        const="merge",
        help="Pass --merge to gh pr merge",
    )
    strategy_group.add_argument(
        "--rebase",
        dest="strategy",
        action="store_const",
        const="rebase",
        help="Pass --rebase to gh pr merge",
    )
    p_merge.set_defaults(strategy=DEFAULT_MERGE_STRATEGY)
    p_merge.add_argument(
        "--delete-branch",
        action="store_true",
        help="Pass --delete-branch to gh pr merge",
    )
    p_merge.add_argument(
        "--dry-run",
        action="store_true",
        help="Evaluate full gate without calling gh pr merge",
    )
    p_merge.add_argument(
        "--retries",
        type=int,
        default=DEFAULT_RETRIES,
        help=f"Bounded retries for transient UNKNOWN state (default: {DEFAULT_RETRIES})",
    )
    p_merge.add_argument(
        "--backoff",
        type=float,
        default=DEFAULT_BACKOFF_SECONDS,
        help=f"Initial exponential backoff seconds for UNKNOWN retries (default: {DEFAULT_BACKOFF_SECONDS})",
    )

    p_sweep = sub.add_parser("sweep", help="Triage open PRs and merge queue (read-only)")
    _add_common_flags(p_sweep, with_repo=True, suppress=True)
    p_sweep.add_argument(
        "--limit",
        type=int,
        default=DEFAULT_LIMIT,
        help=f"Maximum open PRs to scan (default: {DEFAULT_LIMIT})",
    )
    p_sweep.add_argument(
        "--fail-on-blocked",
        action="store_true",
        help="Exit 1 if any open non-queued PR is blocked",
    )

    p_disk = sub.add_parser("disk-check", help="Verify free disk space meets threshold")
    _add_common_flags(p_disk, with_repo=False, suppress=True)
    p_disk.add_argument(
        "--min-gib",
        type=float,
        default=DEFAULT_MIN_GIB,
        help=f"Minimum required free space in GiB (default: {DEFAULT_MIN_GIB:g})",
    )
    p_disk.add_argument(
        "--path",
        default=DEFAULT_PATH,
        help=f"Filesystem path to check (default: {DEFAULT_PATH})",
    )

    return parser


def main(
    argv: Sequence[str] | None = None,
    *,
    runner: CommandRunner = default_runner,
    sleep_fn: SleepFn = time.sleep,
    disk_usage_fn: DiskUsageFn = shutil.disk_usage,
    stdout: TextIO | None = None,
    stderr: TextIO | None = None,
) -> int:
    out = sys.stdout if stdout is None else stdout
    err = sys.stderr if stderr is None else stderr
    parser = build_parser()
    try:
        args = parser.parse_args(list(argv) if argv is not None else None)
    except SystemExit as exc:
        code = exc.code
        if isinstance(code, int):
            return code
        return EXIT_ERROR

    try:
        if args.command == "status":
            return _handle_status(args, runner, out)
        if args.command == "sweep":
            return _handle_sweep(args, runner, out)
        if args.command == "merge":
            return _handle_merge(args, runner, sleep_fn, out)
        if args.command == "disk-check":
            return _handle_disk_check(args, disk_usage_fn, out)
        raise UsageError(f"unknown subcommand: {args.command}")
    except (UsageError, ApiError) as exc:
        if getattr(args, "json", False):
            _emit_json(
                out,
                {
                    "schema": SCHEMA_VERSION,
                    "command": getattr(args, "command", None),
                    "ok": False,
                    "error": str(exc),
                },
            )
        else:
            err.write(f"error: {exc}\n")
        return EXIT_ERROR


if __name__ == "__main__":
    raise SystemExit(main())
