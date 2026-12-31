#!/usr/bin/env python3
"""Unit tests for handover.py phantom /tmp/ worktree hygiene guard."""

from __future__ import annotations

import io
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest import mock

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import handover


def _make_position(where: str) -> str:
    return (
        "## Goal\nTest hygiene guard.\n\n"
        f"## Where the code is\n{where}\n\n"
        "## Works now\nUnit test.\n\n"
        "## Not finished\nNothing.\n\n"
        "## Next step\nVerify tests.\n\n"
        "## How to test\npython3 -m unittest\n\n"
        "## Do not touch\nNothing.\n\n"
        "## Waiting for Andreas\nNothing.\n"
    )


def _fake_api_responder(me: str, initial_body: str):
    state = {"body": initial_body}

    def fake_api_with_meta(path: str, method: str = "GET", data: dict | None = None):
        if method == "PATCH":
            state["body"] = data["body"]
            return {"body": state["body"], "state": "open", "labels": [{"name": handover.LABEL}]}, None
        return {
            "number": 950,
            "state": "open",
            "labels": [{"name": handover.LABEL}],
            "body": state["body"],
            "updated_at": "2026-12-27T00:00:00Z",
        }, None

    return fake_api_with_meta


class HandoverHygieneTests(unittest.TestCase):
    def test_blocks_unpushed_private_tmp_worktree(self) -> None:
        text = "Worktree: /private/tmp/wt-948-egui-clone (not pushed or PR'd yet)"
        self.assertEqual(
            handover.find_ephemeral_worktree_refs(text),
            ["/private/tmp/wt-948-egui-clone"],
        )
        me = "Gemini, Test, hygiene"
        position = _make_position(text)
        with mock.patch.object(handover, "api_with_meta") as mock_api:
            with self.assertRaises(SystemExit) as ctx:
                handover.save(950, me, position)
            mock_api.assert_not_called()
        msg = str(ctx.exception)
        self.assertIn("/private/tmp/wt-948-egui-clone", msg)
        self.assertIn("wip/", msg)
        self.assertIn("--allow-local-tmp", msg)

    def test_blocks_unpushed_tmp_target_cache(self) -> None:
        text = "Build deliverable: /tmp/target-sexos-demo"
        self.assertEqual(
            handover.find_ephemeral_worktree_refs(text),
            ["/tmp/target-sexos-demo"],
        )

    def test_allows_removed_worktree_after_pr_merge(self) -> None:
        text = "Removed /tmp/wt-948-xray after merging PR #1163"
        self.assertEqual(handover.find_ephemeral_worktree_refs(text), [])
        me = "Gemini, Test, hygiene"
        initial = handover.join(me, _make_position("origin/master"))
        with mock.patch.object(handover, "api_with_meta", side_effect=_fake_api_responder(me, initial)):
            result = handover.save(950, me, _make_position(text))
        self.assertIn(text, result["body"])

    def test_allows_pushed_origin_wip_branch_with_local_worktree(self) -> None:
        text = "Pushed to origin/wip/gemini/test (local worktree /tmp/wt-test)"
        self.assertEqual(handover.find_ephemeral_worktree_refs(text), [])
        me = "Gemini, Test, hygiene"
        initial = handover.join(me, _make_position("origin/master"))
        with (
            mock.patch.object(handover, "api_with_meta", side_effect=_fake_api_responder(me, initial)),
            mock.patch.object(handover, "branch_exists_on_remote", return_value=True) as mock_remote,
        ):
            result = handover.save(950, me, _make_position(text))
        mock_remote.assert_called_once()
        self.assertEqual(mock_remote.call_args[0][1], "wip/gemini/test")
        self.assertIn(text, result["body"])

    def test_allows_explicit_allow_local_tmp_override(self) -> None:
        text = "Worktree: /private/tmp/wt-948-egui-clone (not pushed or PR'd yet)"
        me = "Gemini, Test, hygiene"
        initial = handover.join(me, _make_position("origin/master"))
        with mock.patch.object(handover, "api_with_meta", side_effect=_fake_api_responder(me, initial)):
            result = handover.save(950, me, _make_position(text), allow_local_tmp=True)
        self.assertIn(text, result["body"])

    def test_cli_allow_local_tmp_override(self) -> None:
        text = "Worktree: /private/tmp/wt-948-egui-clone (not pushed or PR'd yet)"
        me = "Gemini, Test, hygiene"
        initial = handover.join(me, _make_position("origin/master"))
        with tempfile.NamedTemporaryFile("w", suffix=".md", delete=False) as tmp:
            tmp.write(_make_position(text))
            tmp_path = tmp.name
        try:
            with (
                mock.patch.object(handover, "api_with_meta") as mock_api,
                mock.patch.object(sys, "argv", ["handover.py", "save", "950", "--as", me, "--file", tmp_path]),
            ):
                with self.assertRaises(SystemExit):
                    handover.main()
                mock_api.assert_not_called()

            with (
                mock.patch.object(handover, "api_with_meta", side_effect=_fake_api_responder(me, initial)),
                mock.patch.object(
                    sys,
                    "argv",
                    ["handover.py", "save", "950", "--as", me, "--file", tmp_path, "--allow-local-tmp"],
                ),
            ):
                handover.main()
        finally:
            Path(tmp_path).unlink(missing_ok=True)

    def test_blocks_pr_url_elsewhere_in_position(self) -> None:
        text = "PR: https://github.com/xirtus/Foreplay/pull/1163\nLocal scratch: /tmp/wt-followup"
        self.assertEqual(handover.find_ephemeral_worktree_refs(text), ["/tmp/wt-followup"])
        me = "Gemini, Test, hygiene"
        with mock.patch.object(handover, "api_with_meta") as mock_api:
            with self.assertRaises(SystemExit) as ctx:
                handover.save(950, me, _make_position(text))
            mock_api.assert_not_called()
        self.assertIn("/tmp/wt-followup", str(ctx.exception))

    def test_blocks_unrelated_origin_master_with_phantom_worktree(self) -> None:
        text = "Base branch is origin/master. Unpushed work lives in /tmp/wt-phantom-999"
        self.assertEqual(handover.find_ephemeral_worktree_refs(text), ["/tmp/wt-phantom-999"])
        me = "Gemini, Test, hygiene"
        with mock.patch.object(handover, "api_with_meta") as mock_api:
            with self.assertRaises(SystemExit) as ctx:
                handover.save(950, me, _make_position(text))
            mock_api.assert_not_called()
        self.assertIn("/tmp/wt-phantom-999", str(ctx.exception))

    def test_blocks_negated_cleanup_verbs(self) -> None:
        cases = [
            "NOT removed yet: /tmp/wt-active",
            "not yet deleted /tmp/wt-keep",
            "never cleaned /tmp/wt-dirty",
            "un-pruned /tmp/wt-old",
            "unremoved /tmp/wt-still-here",
        ]
        for text in cases:
            with self.subTest(text=text):
                self.assertEqual(len(handover.find_ephemeral_worktree_refs(text)), 1)
                with self.assertRaises(SystemExit):
                    handover._check_ephemeral_worktrees(text, remote_checker=None)

    def test_splits_semicolon_clauses(self) -> None:
        text = "Removed old logs; live code is in /tmp/wt-live"
        self.assertEqual(handover.find_ephemeral_worktree_refs(text), ["/tmp/wt-live"])
        with self.assertRaises(SystemExit) as ctx:
            handover._check_ephemeral_worktrees(text, remote_checker=None)
        self.assertIn("/tmp/wt-live", str(ctx.exception))

    def test_blocks_expanded_ephemeral_path_prefixes(self) -> None:
        cases = [
            ("Cache: /tmp/sexos-build", ["/tmp/sexos-build"]),
            ("Worktree: /tmp/wt_foo", ["/tmp/wt_foo"]),
            ("Worktree: /tmp/worktree-bar", ["/tmp/worktree-bar"]),
            ("Worktree: /private/tmp/wt_baz", ["/private/tmp/wt_baz"]),
            ("Cache: /tmp/target_qux", ["/tmp/target_qux"]),
        ]
        for text, expected in cases:
            with self.subTest(text=text):
                self.assertEqual(handover.find_ephemeral_worktree_refs(text), expected)
                with self.assertRaises(SystemExit) as ctx:
                    handover._check_ephemeral_worktrees(text, remote_checker=None)
                self.assertIn(expected[0], str(ctx.exception))

    def test_allows_same_clause_codeberg_and_github_pr_urls(self) -> None:
        cb = "Opened https://codeberg.org/anderslum/got-ui/pulls/42 (local /tmp/wt-cb)"
        gh = "Opened https://github.com/xirtus/Foreplay/pull/1163 (local /tmp/wt-gh)"
        self.assertEqual(handover.find_ephemeral_worktree_refs(cb), [])
        self.assertEqual(handover.find_ephemeral_worktree_refs(gh), [])
        handover._check_ephemeral_worktrees(cb, remote_checker=None)
        handover._check_ephemeral_worktrees(gh, remote_checker=None)

    def test_blocks_unpushed_origin_branch_and_warns_offline(self) -> None:
        text = "Pushed to origin/wip/never-pushed (local /tmp/wt-unpushed)"
        # Confirmed missing on remote -> blocked.
        with self.assertRaises(SystemExit) as ctx:
            handover._check_ephemeral_worktrees(text, remote_checker=lambda _root, _branch: False)
        msg = str(ctx.exception)
        self.assertIn("/tmp/wt-unpushed", msg)
        self.assertIn("origin/wip/never-pushed", msg)

        # Offline / network error (None) -> warn cleanly and allow.
        err = io.StringIO()
        with redirect_stderr(err):
            handover._check_ephemeral_worktrees(text, remote_checker=lambda _root, _branch: None)
        self.assertIn("warning:", err.getvalue())
        self.assertIn("origin/wip/never-pushed", err.getvalue())

        # Confirmed present (True) -> allow silently.
        err_ok = io.StringIO()
        with redirect_stderr(err_ok):
            handover._check_ephemeral_worktrees(text, remote_checker=lambda _root, _branch: True)
        self.assertEqual(err_ok.getvalue(), "")

    def test_new_and_free_enforce_ephemeral_guard_and_allow_override(self) -> None:
        text = "Worktree: /tmp/wt-phantom-cli (not pushed)"
        me = "Gemini, Test, hygiene"
        initial = handover.join(me, _make_position("origin/master"))
        with tempfile.NamedTemporaryFile("w", suffix=".md", delete=False) as tmp:
            tmp.write(_make_position(text))
            tmp_path = tmp.name
        try:
            # `new` blocks without --allow-local-tmp, succeeds with it.
            with (
                mock.patch.object(handover, "api") as mock_api,
                mock.patch.object(
                    sys, "argv", ["handover.py", "new", "--as", me, "--title", "Test", "--file", tmp_path]
                ),
            ):
                with self.assertRaises(SystemExit):
                    handover.main()
                mock_api.assert_not_called()

            with (
                mock.patch.object(handover, "api", return_value={"html_url": "https://example.test/1"}) as mock_api,
                mock.patch.object(
                    sys,
                    "argv",
                    ["handover.py", "new", "--as", me, "--title", "Test", "--file", tmp_path, "--allow-local-tmp"],
                ),
            ):
                handover.main()
                mock_api.assert_called_once()

            # `free --file` blocks without --allow-local-tmp, succeeds with it.
            with (
                mock.patch.object(handover, "api_with_meta") as mock_api,
                mock.patch.object(sys, "argv", ["handover.py", "free", "950", "--as", me, "--file", tmp_path]),
            ):
                with self.assertRaises(SystemExit):
                    handover.main()
                mock_api.assert_not_called()

            with (
                mock.patch.object(handover, "api_with_meta", side_effect=_fake_api_responder(me, initial)),
                mock.patch.object(
                    sys,
                    "argv",
                    ["handover.py", "free", "950", "--as", me, "--file", tmp_path, "--allow-local-tmp"],
                ),
            ):
                handover.main()

            # Direct `free()` call also enforces the guard.
            with mock.patch.object(handover, "api_with_meta") as mock_api:
                with self.assertRaises(SystemExit):
                    handover.free(950, me, _make_position(text))
                mock_api.assert_not_called()
        finally:
            Path(tmp_path).unlink(missing_ok=True)

    def test_branch_exists_on_remote_mocked(self) -> None:
        ok = subprocess.CompletedProcess(["git"], 0, stdout="abc123\trefs/heads/wip/gemini/test\n", stderr="")
        missing = subprocess.CompletedProcess(["git"], 2, stdout="", stderr="")
        offline = subprocess.CompletedProcess(["git"], 128, stdout="", stderr="fatal: unable to access")
        with mock.patch.object(handover.subprocess, "run", return_value=ok) as mock_run:
            self.assertIs(handover.branch_exists_on_remote(Path("/tmp/repo"), "origin/wip/gemini/test"), True)
            self.assertEqual(mock_run.call_args[0][0][-1], "wip/gemini/test")
        with mock.patch.object(handover.subprocess, "run", return_value=missing):
            self.assertIs(handover.branch_exists_on_remote(Path("/tmp/repo"), "wip/gemini/missing"), False)
        with mock.patch.object(handover.subprocess, "run", return_value=offline):
            self.assertIsNone(handover.branch_exists_on_remote(Path("/tmp/repo"), "wip/gemini/offline"))
        with mock.patch.object(handover.subprocess, "run", side_effect=OSError("no git")):
            self.assertIsNone(handover.branch_exists_on_remote(Path("/tmp/repo"), "wip/gemini/err"))

    def test_cli_help_works(self) -> None:
        run = subprocess.run(
            [sys.executable, str(SCRIPT_DIR / "handover.py"), "--help"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(run.returncode, 0)
        self.assertIn("--allow-local-tmp", run.stdout)


if __name__ == "__main__":
    unittest.main()
