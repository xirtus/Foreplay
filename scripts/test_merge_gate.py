#!/usr/bin/env python3
# SPDX-License-Identifier: MPL-2.0
"""Unit tests for scripts/merge_gate.py (zero network, mocked gh/disk)."""

from __future__ import annotations

from collections import namedtuple
import io
import json
from pathlib import Path
import subprocess
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import merge_gate as mg  # noqa: E402

DiskUsage = namedtuple("DiskUsage", ["total", "used", "free"])


def make_pr_payload(
    number: int = 1352,
    *,
    title: str = "fix(core): sample PR",
    state: str = "OPEN",
    is_draft: bool = False,
    head_ref_name: str = "feat/sample",
    head_ref_oid: str = "a" * 40,
    base_ref_name: str = "master",
    mergeable: str = "MERGEABLE",
    merge_state_status: str = "CLEAN",
    ci_state: str | None = "SUCCESS",
    review_decision: str | None = None,
    threads: list[dict[str, bool]] | None = None,
    threads_has_next: bool = False,
    threads_end_cursor: str | None = None,
    threads_total: int | None = None,
    mq_entry: dict[str, object] | None = None,
) -> dict[str, object]:
    thread_nodes = threads if threads is not None else []
    return {
        "number": number,
        "title": title,
        "url": f"https://github.com/xirtus/Foreplay/pull/{number}",
        "state": state,
        "isDraft": is_draft,
        "headRefName": head_ref_name,
        "headRefOid": head_ref_oid,
        "baseRefName": base_ref_name,
        "mergeable": mergeable,
        "mergeStateStatus": merge_state_status,
        "reviewDecision": review_decision,
        "mergeQueueEntry": mq_entry,
        "statusCheckRollup": {"state": ci_state} if ci_state is not None else None,
        "reviewThreads": {
            "totalCount": len(thread_nodes) if threads_total is None else threads_total,
            "pageInfo": {
                "hasNextPage": threads_has_next,
                "endCursor": threads_end_cursor,
            },
            "nodes": thread_nodes,
        },
    }


def ok_json(data: dict[str, object]) -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess(
        args=["gh"], returncode=0, stdout=json.dumps({"data": data}), stderr=""
    )


class FakeRunner:
    def __init__(self, responses: list[subprocess.CompletedProcess[str]]) -> None:
        self.responses = list(responses)
        self.commands: list[list[str]] = []

    def __call__(self, cmd: list[str]) -> subprocess.CompletedProcess[str]:
        self.commands.append(list(cmd))
        if not self.responses:
            raise AssertionError(f"unexpected extra command: {cmd}")
        return self.responses.pop(0)

    def merge_commands(self) -> list[list[str]]:
        return [c for c in self.commands if c[:3] == ["gh", "pr", "merge"]]


class MergeGateTests(unittest.TestCase):
    def _run(
        self,
        argv: list[str],
        runner: FakeRunner | None = None,
        *,
        disk_free_gib: float = 100.0,
        disk_total_gib: float = 500.0,
        disk_exc: OSError | None = None,
    ) -> tuple[int, str, str, list[float]]:
        out = io.StringIO()
        err = io.StringIO()
        sleeps: list[float] = []

        def fake_disk(_path: str) -> DiskUsage:
            if disk_exc is not None:
                raise disk_exc
            total = int(disk_total_gib * mg.BYTES_PER_GIB)
            free = int(disk_free_gib * mg.BYTES_PER_GIB)
            return DiskUsage(total=total, used=total - free, free=free)

        code = mg.main(
            argv,
            runner=runner if runner is not None else FakeRunner([]),
            sleep_fn=sleeps.append,
            disk_usage_fn=fake_disk,
            stdout=out,
            stderr=err,
        )
        return code, out.getvalue(), err.getvalue(), sleeps

    def test_unres_gt_zero_hard_refusal_no_retry_no_merge(self) -> None:
        pr = make_pr_payload(
            1352,
            threads=[
                {"isResolved": False, "isOutdated": False},  # blocker
                {"isResolved": False, "isOutdated": True},   # outdated, ignored
                {"isResolved": True, "isOutdated": False},   # resolved, ignored
            ],
        )
        runner = FakeRunner([ok_json({"repository": {"pullRequest": pr}})])
        code, out, _err, sleeps = self._run(
            ["merge", "1352", "--squash", "--delete-branch", "--json"], runner
        )
        self.assertEqual(code, mg.EXIT_BLOCKED)
        self.assertEqual(sleeps, [])
        self.assertEqual(runner.merge_commands(), [])
        payload = json.loads(out)
        self.assertFalse(payload["ok"])
        self.assertEqual(payload["results"][0]["action"], "REFUSED")
        self.assertEqual(
            payload["results"][0]["snapshot"]["unresolvedThreads"], 1
        )
        self.assertEqual(
            payload["results"][0]["snapshot"]["outdatedUnresolvedThreads"], 1
        )
        self.assertIn("unresolved_threads=1", payload["results"][0]["snapshot"]["gate"]["reasons"])

    def test_unres_with_unknown_does_not_retry(self) -> None:
        pr = make_pr_payload(
            1352,
            mergeable="UNKNOWN",
            merge_state_status="UNKNOWN",
            threads=[{"isResolved": False, "isOutdated": False}],
        )
        runner = FakeRunner([ok_json({"repository": {"pullRequest": pr}})])
        code, out, _err, sleeps = self._run(["merge", "1352", "--json"], runner)
        self.assertEqual(code, mg.EXIT_BLOCKED)
        self.assertEqual(sleeps, [])
        self.assertEqual(runner.merge_commands(), [])
        reasons = json.loads(out)["results"][0]["snapshot"]["gate"]["reasons"]
        self.assertIn("unresolved_threads=1", reasons)
        self.assertIn("mergeable=UNKNOWN", reasons)

    def test_review_threads_pagination_catches_late_unresolved(self) -> None:
        page1 = make_pr_payload(
            1400,
            threads=[{"isResolved": True, "isOutdated": False}],
            threads_has_next=True,
            threads_end_cursor="cursor-1",
            threads_total=2,
        )
        page2 = {
            "repository": {
                "pullRequest": {
                    "reviewThreads": {
                        "totalCount": 2,
                        "pageInfo": {"hasNextPage": False, "endCursor": None},
                        "nodes": [{"isResolved": False, "isOutdated": False}],
                    }
                }
            }
        }
        runner = FakeRunner(
            [ok_json({"repository": {"pullRequest": page1}}), ok_json(page2)]
        )
        code, out, _err, _sleeps = self._run(["merge", "1400", "--json"], runner)
        self.assertEqual(code, mg.EXIT_BLOCKED)
        self.assertEqual(runner.merge_commands(), [])
        result = json.loads(out)["results"][0]["snapshot"]
        self.assertEqual(result["unresolvedThreads"], 1)
        self.assertEqual(result["totalThreads"], 2)

    def test_draft_refusal(self) -> None:
        pr = make_pr_payload(101, is_draft=True)
        runner = FakeRunner([ok_json({"repository": {"pullRequest": pr}})])
        code, out, _err, sleeps = self._run(["merge", "101", "--json"], runner)
        self.assertEqual(code, mg.EXIT_BLOCKED)
        self.assertEqual(sleeps, [])
        self.assertEqual(runner.merge_commands(), [])
        self.assertIn("draft", json.loads(out)["results"][0]["snapshot"]["gate"]["reasons"])

    def test_ci_pending_and_failure_refusal_no_retry(self) -> None:
        for state in ("PENDING", "FAILURE", "ERROR", None):
            with self.subTest(ci_state=state):
                pr = make_pr_payload(
                    202,
                    merge_state_status="UNKNOWN" if state == "PENDING" else "CLEAN",
                    ci_state=state,
                )
                runner = FakeRunner([ok_json({"repository": {"pullRequest": pr}})])
                code, out, _err, sleeps = self._run(["merge", "202", "--json"], runner)
                self.assertEqual(code, mg.EXIT_BLOCKED)
                self.assertEqual(sleeps, [])
                self.assertEqual(runner.merge_commands(), [])
                expected = f"ci={'MISSING' if state is None else state}"
                self.assertIn(expected, json.loads(out)["results"][0]["snapshot"]["gate"]["reasons"])

    def test_dirty_and_conflicting_refusal(self) -> None:
        pr = make_pr_payload(
            303,
            mergeable="CONFLICTING",
            merge_state_status="DIRTY",
        )
        runner = FakeRunner([ok_json({"repository": {"pullRequest": pr}})])
        code, out, _err, sleeps = self._run(["merge", "303", "--json"], runner)
        self.assertEqual(code, mg.EXIT_BLOCKED)
        self.assertEqual(sleeps, [])
        self.assertEqual(runner.merge_commands(), [])
        reasons = json.loads(out)["results"][0]["snapshot"]["gate"]["reasons"]
        self.assertIn("mergeable=CONFLICTING", reasons)
        self.assertIn("mergeStateStatus=DIRTY", reasons)

    def test_unknown_bounded_retry_then_clean_merge(self) -> None:
        p_unk1 = make_pr_payload(404, mergeable="UNKNOWN", merge_state_status="UNKNOWN")
        p_unk2 = make_pr_payload(404, mergeable="MERGEABLE", merge_state_status="UNKNOWN")
        p_clean = make_pr_payload(404, mergeable="MERGEABLE", merge_state_status="CLEAN")
        p_merged = make_pr_payload(404, state="MERGED", mergeable="UNKNOWN", merge_state_status="UNKNOWN")
        runner = FakeRunner(
            [
                ok_json({"repository": {"pullRequest": p_unk1}}),
                ok_json({"repository": {"pullRequest": p_unk2}}),
                ok_json({"repository": {"pullRequest": p_clean}}),
                subprocess.CompletedProcess(args=["gh"], returncode=0, stdout="", stderr=""),
                ok_json({"repository": {"pullRequest": p_merged}}),
            ]
        )
        code, out, _err, sleeps = self._run(
            [
                "merge",
                "404",
                "--squash",
                "--delete-branch",
                "--retries",
                "3",
                "--backoff",
                "0.5",
                "--json",
            ],
            runner,
        )
        self.assertEqual(code, mg.EXIT_OK)
        self.assertEqual(sleeps, [0.5, 1.0])
        merge_cmds = runner.merge_commands()
        self.assertEqual(len(merge_cmds), 1)
        self.assertEqual(
            merge_cmds[0],
            [
                "gh",
                "pr",
                "merge",
                "404",
                "-R",
                "xirtus/Foreplay",
                "--squash",
                "--delete-branch",
                "--match-head-commit",
                "a" * 40,
            ],
        )
        payload = json.loads(out)
        self.assertTrue(payload["ok"])
        self.assertEqual(payload["results"][0]["action"], "MERGED")
        self.assertTrue(payload["results"][0]["merged"])
        self.assertFalse(payload["results"][0]["queued"])
        self.assertEqual(payload["results"][0]["retries"], 2)

    def test_merge_default_and_explicit_strategy_flags(self) -> None:
        cases = (
            (["merge", "601", "--json"], "--squash"),
            (["merge", "601", "--squash", "--json"], "--squash"),
            (["merge", "601", "--merge", "--json"], "--merge"),
            (["merge", "601", "--rebase", "--json"], "--rebase"),
        )
        for argv, expected_flag in cases:
            with self.subTest(argv=argv):
                p_clean = make_pr_payload(601)
                p_merged = make_pr_payload(601, state="MERGED")
                runner = FakeRunner(
                    [
                        ok_json({"repository": {"pullRequest": p_clean}}),
                        subprocess.CompletedProcess(args=["gh"], returncode=0, stdout="", stderr=""),
                        ok_json({"repository": {"pullRequest": p_merged}}),
                    ]
                )
                code, out, _err, _sleeps = self._run(argv, runner)
                self.assertEqual(code, mg.EXIT_OK)
                merge_cmds = runner.merge_commands()
                self.assertEqual(len(merge_cmds), 1)
                self.assertIn(expected_flag, merge_cmds[0])
                for other in ("--squash", "--merge", "--rebase"):
                    if other != expected_flag:
                        self.assertNotIn(other, merge_cmds[0])
                self.assertEqual(json.loads(out)["results"][0]["action"], "MERGED")

        # Mutually exclusive flags must fail with usage exit code 2.
        code_conflict, _out, _err, _ = self._run(
            ["merge", "601", "--squash", "--rebase"]
        )
        self.assertEqual(code_conflict, mg.EXIT_ERROR)

    def test_post_merge_queued_reported_separately_from_merged(self) -> None:
        p_clean = make_pr_payload(2158)
        p_queued = make_pr_payload(
            2158,
            state="OPEN",
            mq_entry={"position": 57, "state": "QUEUED", "estimatedTimeToMerge": 900},
        )
        runner = FakeRunner(
            [
                ok_json({"repository": {"pullRequest": p_clean}}),
                subprocess.CompletedProcess(args=["gh"], returncode=0, stdout="", stderr=""),
                ok_json({"repository": {"pullRequest": p_queued}}),
            ]
        )
        code, out, _err, _sleeps = self._run(
            ["-R", "Xaebia/sexos", "merge", "2158", "--json"], runner
        )
        self.assertEqual(code, mg.EXIT_OK)
        payload = json.loads(out)
        self.assertTrue(payload["ok"])
        result = payload["results"][0]
        self.assertEqual(result["action"], "QUEUED")
        self.assertFalse(result["merged"])
        self.assertTrue(result["queued"])
        self.assertEqual(result["snapshot"]["mergeQueueEntry"]["position"], 57)

    def test_post_merge_unconfirmed_fails_cleanly(self) -> None:
        p_clean = make_pr_payload(707)
        p_still_open = make_pr_payload(707, state="OPEN", mq_entry=None)
        runner = FakeRunner(
            [
                ok_json({"repository": {"pullRequest": p_clean}}),
                subprocess.CompletedProcess(args=["gh"], returncode=0, stdout="", stderr=""),
                ok_json({"repository": {"pullRequest": p_still_open}}),
            ]
        )
        code, out, _err, _sleeps = self._run(["merge", "707", "--json"], runner)
        self.assertEqual(code, mg.EXIT_BLOCKED)
        payload = json.loads(out)
        self.assertFalse(payload["ok"])
        result = payload["results"][0]
        self.assertEqual(result["action"], "MERGE_UNCONFIRMED")
        self.assertFalse(result["merged"])
        self.assertFalse(result["queued"])
        self.assertIn("unexpected post-merge state=OPEN", result["error"])

    def test_unknown_exhausted_retries_refuses(self) -> None:
        p_unk = make_pr_payload(405, mergeable="UNKNOWN", merge_state_status="UNKNOWN")
        runner = FakeRunner(
            [ok_json({"repository": {"pullRequest": p_unk}}) for _ in range(3)]
        )
        code, out, _err, sleeps = self._run(
            ["merge", "405", "--retries", "2", "--backoff", "0.25", "--json"],
            runner,
        )
        self.assertEqual(code, mg.EXIT_BLOCKED)
        self.assertEqual(sleeps, [0.25, 0.5])
        self.assertEqual(runner.merge_commands(), [])
        self.assertEqual(json.loads(out)["results"][0]["retries"], 2)

    def test_dry_run_never_calls_gh_pr_merge(self) -> None:
        p_clean = make_pr_payload(505)
        runner = FakeRunner([ok_json({"repository": {"pullRequest": p_clean}})])
        code, out, _err, _sleeps = self._run(
            ["merge", "#505", "--squash", "--delete-branch", "--dry-run", "--json"],
            runner,
        )
        self.assertEqual(code, mg.EXIT_OK)
        self.assertEqual(runner.merge_commands(), [])
        payload = json.loads(out)
        self.assertTrue(payload["ok"])
        self.assertTrue(payload["dryRun"])
        self.assertEqual(payload["results"][0]["action"], "DRY_RUN_WOULD_MERGE")

    def test_merge_queue_entry_blocks_direct_merge(self) -> None:
        pr = make_pr_payload(
            2104,
            mq_entry={"position": 1, "state": "AWAITING_CHECKS", "estimatedTimeToMerge": 600},
        )
        runner = FakeRunner([ok_json({"repository": {"pullRequest": pr}})])
        code, out, _err, sleeps = self._run(
            ["-R", "Xaebia/sexos", "merge", "2104", "--json"], runner
        )
        self.assertEqual(code, mg.EXIT_BLOCKED)
        self.assertEqual(sleeps, [])
        self.assertEqual(runner.merge_commands(), [])
        reasons = json.loads(out)["results"][0]["snapshot"]["gate"]["reasons"]
        self.assertIn("in_merge_queue(pos=1,state=AWAITING_CHECKS)", reasons)

    def test_sweep_supports_sexos_merge_queue(self) -> None:
        open_prs = {
            "repository": {
                "defaultBranchRef": {"name": "master"},
                "pullRequests": {
                    "pageInfo": {"hasNextPage": False, "endCursor": None},
                    "nodes": [
                        make_pr_payload(10, title="ready PR"),
                        make_pr_payload(
                            11,
                            title="queued PR",
                            mq_entry={
                                "position": 1,
                                "state": "AWAITING_CHECKS",
                                "estimatedTimeToMerge": 1200,
                            },
                        ),
                        make_pr_payload(
                            12,
                            title="blocked PR",
                            ci_state="PENDING",
                            merge_state_status="UNSTABLE",
                        ),
                    ],
                },
            }
        }
        mq_data = {
            "repository": {
                "mergeQueue": {
                    "nextEntryEstimatedTimeToMerge": 1200,
                    "entries": {
                        "totalCount": 2,
                        "nodes": [
                            {
                                "position": 1,
                                "state": "AWAITING_CHECKS",
                                "pullRequest": {"number": 11, "title": "queued PR", "headRefOid": "b" * 40},
                            },
                            {
                                "position": 2,
                                "state": "UNMERGEABLE",
                                "pullRequest": {"number": 99, "title": "stuck PR", "headRefOid": "c" * 40},
                            },
                        ],
                    },
                }
            }
        }
        runner = FakeRunner([ok_json(open_prs), ok_json(mq_data)])
        code, out, _err, _sleeps = self._run(
            ["sweep", "-R", "Xaebia/sexos", "--json"], runner
        )
        self.assertEqual(code, mg.EXIT_OK)
        payload = json.loads(out)
        self.assertEqual(payload["repo"], "Xaebia/sexos")
        self.assertEqual(payload["summary"]["ready"], 1)
        self.assertEqual(payload["summary"]["queued"], 1)
        self.assertEqual(payload["summary"]["blocked"], 1)
        self.assertEqual(payload["mergeQueue"]["total_entries"], 2)
        self.assertEqual(
            payload["mergeQueue"]["state_counts"],
            {"AWAITING_CHECKS": 1, "UNMERGEABLE": 1},
        )

    def test_disk_check_below_and_above_threshold(self) -> None:
        code_low, out_low, _err, _ = self._run(
            ["disk-check", "--min-gib", "45", "--json"],
            disk_free_gib=44.5,
            disk_total_gib=500.0,
        )
        self.assertEqual(code_low, mg.EXIT_BLOCKED)
        low_payload = json.loads(out_low)
        self.assertFalse(low_payload["ok"])
        self.assertAlmostEqual(low_payload["freeGib"], 44.5, places=2)

        code_ok, out_ok, _err, _ = self._run(
            ["disk-check", "--min-gib", "45"],
            disk_free_gib=45.0,
            disk_total_gib=500.0,
        )
        self.assertEqual(code_ok, mg.EXIT_OK)
        self.assertIn("DISK OK", out_ok)

    def test_invalid_inputs_return_exit_2(self) -> None:
        code_repo, _out, err_repo, _ = self._run(["status", "-R", "not-a-repo"])
        self.assertEqual(code_repo, mg.EXIT_ERROR)
        self.assertIn("invalid repository", err_repo)

        code_pr, _out, err_pr, _ = self._run(["merge", "abc"])
        self.assertEqual(code_pr, mg.EXIT_ERROR)
        self.assertIn("invalid PR number", err_pr)

        code_gib, _out, err_gib, _ = self._run(["disk-check", "--min-gib", "-1"])
        self.assertEqual(code_gib, mg.EXIT_ERROR)
        self.assertIn("--min-gib", err_gib)

        code_os, _out, err_os, _ = self._run(
            ["disk-check", "--path", "/nonexistent"],
            disk_exc=OSError("no such path"),
        )
        self.assertEqual(code_os, mg.EXIT_ERROR)
        self.assertIn("disk-check failed", err_os)

    def test_graphql_error_returns_exit_2(self) -> None:
        runner = FakeRunner(
            [
                subprocess.CompletedProcess(
                    args=["gh"],
                    returncode=0,
                    stdout=json.dumps({"errors": [{"message": "Could not resolve PR"}]}),
                    stderr="",
                )
            ]
        )
        code, out, _err, _ = self._run(["merge", "999999", "--json"], runner)
        self.assertEqual(code, mg.EXIT_ERROR)
        payload = json.loads(out)
        self.assertFalse(payload["ok"])
        self.assertIn("Could not resolve PR", payload["error"])

    def test_status_repo_flag_before_and_after_subcommand(self) -> None:
        pr = make_pr_payload(77, title="clean")
        for argv in (
            ["-R", "Xaebia/sexos", "status", "77", "--json"],
            ["status", "77", "-R", "Xaebia/sexos", "--json"],
        ):
            with self.subTest(argv=argv):
                runner = FakeRunner([ok_json({"repository": {"pullRequest": pr}})])
                code, out, _err, _ = self._run(argv, runner)
                self.assertEqual(code, mg.EXIT_OK)
                self.assertEqual(json.loads(out)["repo"], "Xaebia/sexos")


if __name__ == "__main__":
    unittest.main()
