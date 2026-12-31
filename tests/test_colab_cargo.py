"""Unit tests for scripts/colab_cargo.py (zero network, mocked colab CLI)."""

from __future__ import annotations

import hashlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

import colab_cargo as cc  # noqa: E402


class FakeColabRunner:
    """In-memory mock for `/Users/xmacbookm5/.local/bin/colab` and `git`."""

    def __init__(
        self,
        *,
        exec_rc: int = 0,
        exec_stdout: str = "",
        download_bytes: bytes = b"artifact-payload",
        sessions_output: str = "No active sessions.\n",
        usage_outputs: list[str] | None = None,
        new_rc: int = 0,
        new_stderr: str = "",
        stop_rc: int = 0,
        stop_stderr: str = "stop boom\n",
        raise_on_exec: BaseException | None = None,
        active_after_stop_all: int = 0,
    ) -> None:
        self.calls: list[list[str]] = []
        self.exec_rc = exec_rc
        self.exec_stdout = exec_stdout
        self.download_bytes = download_bytes
        self.sessions_output = sessions_output
        self.usage_outputs = list(
            usage_outputs
            or [
                "Current balance: 3448.97 compute units\nUsage rate: 0.00/hr\nActive assignments: 0\n"
            ]
        )
        self.new_rc = new_rc
        self.new_stderr = new_stderr
        self.stop_rc = stop_rc
        self.stop_stderr = stop_stderr
        self.raise_on_exec = raise_on_exec
        self.active_after_stop_all = active_after_stop_all
        self.last_driver_source: str = ""
        self.last_exec_env_flags: list[str] = []

    def __call__(
        self,
        cmd: list[str] | tuple[str, ...],
        *,
        timeout=None,
        env=None,
        stream: bool = False,
    ) -> cc.CommandResult:
        argv = list(cmd)
        self.calls.append(argv)

        if argv[0] == "git":
            proc = subprocess.run(argv, capture_output=True, text=True, check=False)
            return cc.CommandResult(proc.returncode, proc.stdout, proc.stderr)

        sub = None
        for idx, tok in enumerate(argv[1:], start=1):
            if tok == "--config":
                continue
            if idx > 1 and argv[idx - 1] == "--config":
                continue
            sub = tok
            break

        if sub == "usage":
            out = (
                self.usage_outputs.pop(0)
                if len(self.usage_outputs) > 1
                else self.usage_outputs[0]
            )
            return cc.CommandResult(0, out, "")
        if sub == "sessions":
            return cc.CommandResult(0, self.sessions_output, "")
        if sub == "status":
            return cc.CommandResult(0, "Session status: IDLE\n", "")
        if sub == "new":
            return cc.CommandResult(self.new_rc, "Created session\n" if self.new_rc == 0 else "", self.new_stderr)
        if sub == "upload":
            return cc.CommandResult(0, "Uploaded\n", "")
        if sub == "download":
            local_dest = Path(argv[-1])
            local_dest.parent.mkdir(parents=True, exist_ok=True)
            local_dest.write_bytes(self.download_bytes)
            return cc.CommandResult(0, "Downloaded\n", "")
        if sub == "exec":
            self.last_exec_env_flags = [
                argv[i + 1] for i, t in enumerate(argv) if t == "--env"
            ]
            f_idx = argv.index("-f")
            src = Path(argv[f_idx + 1]).read_text(encoding="utf-8")
            self.last_driver_source = src
            if "os.makedirs(" in src and "PAYLOAD" not in src:
                return cc.CommandResult(0, "", "")
            if self.raise_on_exec is not None:
                raise self.raise_on_exec
            return cc.CommandResult(self.exec_rc, self.exec_stdout, "")
        if sub == "stop":
            if "--all" in argv:
                self.usage_outputs = [
                    "Current balance: 3448.97 compute units\n"
                    f"Usage rate: 0.00/hr\nActive assignments: {self.active_after_stop_all}\n"
                ]
            return cc.CommandResult(self.stop_rc, "Stopped\n", "" if self.stop_rc == 0 else self.stop_stderr)
        raise AssertionError(f"Unexpected command: {argv}")

    def subcommands(self) -> list[str]:
        out = []
        for argv in self.calls:
            if argv[0] == "git":
                continue
            for idx, tok in enumerate(argv[1:], start=1):
                if tok == "--config" or argv[idx - 1] == "--config":
                    continue
                out.append(tok)
                break
        return out


class TestColabCargo(unittest.TestCase):
    def _make_git_repo(self, root: Path) -> Path:
        repo = root / "sample-crate"
        repo.mkdir()
        subprocess.run(["git", "init", "-q", str(repo)], check=True)
        subprocess.run(["git", "-C", str(repo), "config", "user.email", "test@example.com"], check=True)
        subprocess.run(["git", "-C", str(repo), "config", "user.name", "Tester"], check=True)
        (repo / "Cargo.toml").write_text('[package]\nname = "sample"\nversion = "0.1.0"\n', encoding="utf-8")
        (repo / "secret.env").write_text("GITHUB_TOKEN=ghp_untracked_secret_value\n", encoding="utf-8")
        subprocess.run(["git", "-C", str(repo), "add", "Cargo.toml"], check=True)
        subprocess.run(["git", "-C", str(repo), "commit", "-q", "-m", "init"], check=True)
        return repo

    def test_finally_stops_vm_on_command_failure(self) -> None:
        runner = FakeColabRunner(
            exec_rc=42,
            exec_stdout=cc.RESULT_MARKER + json.dumps({"mode": "run", "ok": False, "cmd_rc": 42}) + "\n",
        )
        stdout, stderr = io.StringIO(), io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            rc = cc.main(
                [
                    "run",
                    "--session",
                    "fail-test",
                    "--tier",
                    "cpu",
                    "--repo",
                    "https://github.com/xirtus/savile.git",
                    "--cmd",
                    "cargo test",
                ],
                runner=runner,
            )
        self.assertEqual(rc, 42)
        self.assertIn("new", runner.subcommands())
        self.assertEqual(runner.subcommands()[-1], "stop")

    def test_finally_stops_vm_on_exception(self) -> None:
        runner = FakeColabRunner(raise_on_exec=RuntimeError("kernel died"))
        with self.assertRaises(RuntimeError):
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                cc.main(
                    [
                        "run",
                        "--session",
                        "boom-test",
                        "--tier",
                        "t4",
                        "--repo",
                        "https://github.com/xirtus/savile.git",
                        "--cmd",
                        "nvidia-smi",
                    ],
                    runner=runner,
                )
        self.assertIn("stop", runner.subcommands())
        self.assertEqual(runner.subcommands()[-1], "stop")

    def test_keep_skips_stop_and_reuses_active_session(self) -> None:
        runner = FakeColabRunner(
            sessions_output="Active:\n  warm-s  (CPU, IDLE)\n",
            exec_rc=0,
            exec_stdout=cc.RESULT_MARKER + json.dumps({"mode": "run", "ok": True, "cmd_rc": 0, "pulls": []}) + "\n",
        )
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            rc = cc.main(
                [
                    "run",
                    "--session",
                    "warm-s",
                    "--tier",
                    "cpu",
                    "--repo",
                    "https://github.com/xirtus/savile.git",
                    "--cmd",
                    "cargo check",
                    "--keep",
                ],
                runner=runner,
            )
        self.assertEqual(rc, 0)
        self.assertNotIn("new", runner.subcommands())
        self.assertNotIn("stop", runner.subcommands())

    def test_pull_sha256_match_and_mismatch(self) -> None:
        payload = b"hello-verified-artifact"
        good_sha = hashlib.sha256(payload).hexdigest()
        with tempfile.TemporaryDirectory() as tmp:
            out_ok = Path(tmp) / "out.bin"
            runner_ok = FakeColabRunner(
                download_bytes=payload,
                exec_stdout=cc.RESULT_MARKER
                + json.dumps(
                    {
                        "mode": "run",
                        "ok": True,
                        "cmd_rc": 0,
                        "pulls": [
                            {
                                "requested": "/content/out.bin",
                                "resolved": "/content/out.bin",
                                "size": len(payload),
                                "sha256": good_sha,
                            }
                        ],
                    }
                )
                + "\n",
            )
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                rc = cc.main(
                    [
                        "run",
                        "--session",
                        "dl-ok",
                        "--tier",
                        "cpu",
                        "--repo",
                        "https://github.com/xirtus/savile.git",
                        "--cmd",
                        "echo ok > /content/out.bin",
                        "--pull",
                        f"/content/out.bin:{out_ok}",
                    ],
                    runner=runner_ok,
                )
            self.assertEqual(rc, 0)
            self.assertEqual(out_ok.read_bytes(), payload)

            out_bad = Path(tmp) / "bad.bin"
            runner_bad = FakeColabRunner(
                download_bytes=b"CORRUPTED-BYTES",
                exec_stdout=cc.RESULT_MARKER
                + json.dumps(
                    {
                        "mode": "run",
                        "ok": True,
                        "cmd_rc": 0,
                        "pulls": [
                            {
                                "requested": "/content/out.bin",
                                "resolved": "/content/out.bin",
                                "size": len(payload),
                                "sha256": good_sha,
                            }
                        ],
                    }
                )
                + "\n",
            )
            stderr = io.StringIO()
            with redirect_stdout(io.StringIO()), redirect_stderr(stderr):
                rc = cc.main(
                    [
                        "run",
                        "--session",
                        "dl-bad",
                        "--tier",
                        "cpu",
                        "--repo",
                        "https://github.com/xirtus/savile.git",
                        "--cmd",
                        "echo ok > /content/out.bin",
                        "--pull",
                        f"/content/out.bin:{out_bad}",
                    ],
                    runner=runner_bad,
                )
            self.assertEqual(rc, 1)
            self.assertIn("SHA-256 mismatch", stderr.getvalue())
            self.assertFalse(out_bad.exists())
            self.assertFalse(Path(str(out_bad) + ".colab-part").exists())
            self.assertEqual(runner_bad.subcommands()[-1], "stop")

    def test_token_redaction_url_and_output(self) -> None:
        secret = "ghp_SuperSecretTokenValue1234567890"
        pat = "github_pat_11ABCDEFG_secret987654321"
        runner = FakeColabRunner(
            exec_rc=1,
            exec_stdout=(
                f"fatal: could not access https://x-access-token:{secret}@github.com/xirtus/priv.git\n"
                f"Authorization: Bearer {pat}\n"
                f"GITHUB_TOKEN={secret}\n"
                + cc.RESULT_MARKER
                + json.dumps(
                    {
                        "mode": "run",
                        "ok": False,
                        "error": f"clone failed for https://user:{secret}@github.com/xirtus/priv.git",
                    }
                )
                + "\n"
            ),
        )
        stdout, stderr = io.StringIO(), io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            rc = cc.main(
                [
                    "run",
                    "--session",
                    "sec-test",
                    "--tier",
                    "cpu",
                    "--repo",
                    f"https://x-access-token:{secret}@github.com/xirtus/priv.git",
                    "--cmd",
                    "true",
                ],
                runner=runner,
            )
        self.assertEqual(rc, 1)
        combined = stdout.getvalue() + stderr.getvalue()
        self.assertNotIn(secret, combined)
        self.assertNotIn(pat, combined)
        self.assertIn("[REDACTED]", combined)
        # Token must NOT be embedded in the generated remote Python driver script.
        self.assertNotIn(secret, runner.last_driver_source)
        # Only passed in env header flag, never in repo URL payload.
        self.assertTrue(any(f.startswith("COLAB_CARGO_AUTH_HEADER=Basic ") for f in runner.last_exec_env_flags))
        self.assertEqual(runner.subcommands()[-1], "stop")

    def test_local_repo_archive_uploads_only_tracked_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = self._make_git_repo(Path(tmp))
            runner = FakeColabRunner(
                exec_rc=0,
                exec_stdout=cc.RESULT_MARKER + json.dumps({"mode": "run", "ok": True, "cmd_rc": 0, "pulls": []}) + "\n",
            )
            stderr = io.StringIO()
            with redirect_stdout(io.StringIO()), redirect_stderr(stderr):
                rc = cc.main(
                    [
                        "run",
                        "--session",
                        "local-arc",
                        "--tier",
                        "cpu",
                        "--repo",
                        str(repo),
                        "--cmd",
                        "cargo --version",
                    ],
                    runner=runner,
                )
            self.assertEqual(rc, 0)
            self.assertIn("upload", runner.subcommands())
            self.assertEqual(runner.subcommands()[-1], "stop")

    def test_archive_excludes_untracked_secret_file(self) -> None:
        import tarfile

        with tempfile.TemporaryDirectory() as tmp:
            repo = self._make_git_repo(Path(tmp))
            out_tar = Path(tmp) / "repo.tar.gz"
            name, digest = cc.archive_local_repo(
                str(repo), "HEAD", str(out_tar), runner=cc.default_runner, redactor=cc.Redactor()
            )
            self.assertEqual(name, "sample-crate")
            self.assertEqual(len(digest), 64)
            with tarfile.open(out_tar, "r:gz") as tf:
                names = tf.getnames()
            self.assertIn("Cargo.toml", names)
            self.assertNotIn("secret.env", names)

    def test_parse_usage_and_stop_all_guard(self) -> None:
        usage = cc.parse_usage(
            "Current balance: 3448.97 compute units\nUsage rate: 1.96/hr\nActive assignments: 2\n"
        )
        self.assertEqual(usage.balance, 3448.97)
        self.assertEqual(usage.rate_per_hr, 1.96)
        self.assertEqual(usage.active_assignments, 2)

        runner_bad = FakeColabRunner(active_after_stop_all=1)
        stderr = io.StringIO()
        with redirect_stdout(io.StringIO()), redirect_stderr(stderr):
            rc = cc.main(["stop-all"], runner=runner_bad)
        self.assertEqual(rc, 1)
        self.assertIn("still 1", stderr.getvalue())

        runner_ok = FakeColabRunner(active_after_stop_all=0)
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            rc = cc.main(["stop-all", "--json"], runner=runner_ok)
        self.assertEqual(rc, 0)

    def test_validation_rejects_bad_tier_and_session(self) -> None:
        with self.assertRaises(cc.ColabCargoError):
            cc.validate_tier("h100")
        with self.assertRaises(cc.ColabCargoError):
            cc.validate_toolchain("stable; rm -rf /")
        with self.assertRaises(cc.ColabCargoError):
            cc.validate_session_name("../evil;rm")
        with self.assertRaises(cc.ColabCargoError):
            cc.parse_pull_spec("/only-one-side")

    def test_probe_refused_new_suppresses_not_found_stop_error(self) -> None:
        runner = FakeColabRunner(
            new_rc=1,
            new_stderr="Allocation refused (precondition failed)",
            stop_rc=1,
            stop_stderr="[colab] Session 'm3-refused' not found.\n",
            usage_outputs=[
                "Current balance: 3448.97 compute units\nUsage rate: 1.40/hr\nActive assignments: 2\n",
                "Current balance: 3448.97 compute units\nUsage rate: 1.40/hr\nActive assignments: 2\n",
            ],
        )
        stderr = io.StringIO()
        with redirect_stdout(io.StringIO()), redirect_stderr(stderr):
            rc = cc.main(
                ["probe", "--session", "m3-refused", "--tier", "t4"],
                runner=runner,
            )
        self.assertEqual(rc, 1)
        self.assertIn("Allocation refused", stderr.getvalue())
        self.assertNotIn("failed to stop", stderr.getvalue())
        self.assertEqual(runner.subcommands()[-2], "stop")

    def test_probe_computes_rate_and_active_deltas(self) -> None:
        runner = FakeColabRunner(
            usage_outputs=[
                "Current balance: 3448.97 compute units\nUsage rate: 1.40/hr\nActive assignments: 2\n",
                "Current balance: 3448.97 compute units\nUsage rate: 1.48/hr\nActive assignments: 3\n",
                "Current balance: 3448.97 compute units\nUsage rate: 1.40/hr\nActive assignments: 2\n",
            ],
            exec_stdout=cc.RESULT_MARKER + json.dumps({"mode": "probe", "ok": True}) + "\n",
        )
        stdout = io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(io.StringIO()):
            rc = cc.main(
                ["--json", "probe", "--session", "m3-delta", "--tier", "cpu"],
                runner=runner,
            )
        self.assertEqual(rc, 0)
        parsed = json.loads(stdout.getvalue())
        self.assertEqual(parsed["rate_delta_per_hr"], 0.08)
        self.assertEqual(parsed["active_delta"], 1)


if __name__ == "__main__":
    unittest.main()
