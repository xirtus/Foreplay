#!/usr/bin/env python3
# SPDX-License-Identifier: MPL-2.0
"""Unit tests for scripts/collision_radar.py."""

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import collision_radar as cr  # noqa: E402


SAMPLE_OPEN_PRS = [
    {
        "number": 1237,
        "title": "perf(flora): shadow pass and wind compute",
        "headRefName": "wave/flora-perf",
        "isDraft": False,
        "url": "https://github.com/example/repo/pull/1237",
        "files": [
            {"path": "crates/foreplay-flora/src/render.rs"},
            {"path": "crates/foreplay-flora/src/grow.rs"},
            {"path": "docs/flora-notes.md"},
        ],
    },
    {
        "number": 1236,
        "title": "fix(render): postprocess mask pipeline",
        "headRefName": "wave/render-fix",
        "isDraft": False,
        "url": "https://github.com/example/repo/pull/1236",
        "files": [
            {"path": "crates/foreplay-render/src/cine_postprocess.rs"},
            {"path": "crates/foreplay-render/src/rays_house/pipeline.rs"},
        ],
    },
    {
        "number": 1230,
        "title": "chore(scripts): helper update",
        "headRefName": "wave/scripts-misc",
        "isDraft": True,
        "url": "https://github.com/example/repo/pull/1230",
        "files": [
            {"path": "crates/foreplay-renderer/src/lib.rs"},
            {"path": "scripts/check_gaps.py"},
        ],
    },
]


def _run_main(argv: list[str]) -> tuple[int, str, str]:
    stdout = io.StringIO()
    stderr = io.StringIO()
    with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
        code = cr.main(argv)
    return code, stdout.getvalue(), stderr.getvalue()


def _make_crates_dir(root: Path, crate_names: list[str], with_toml: bool = True) -> Path:
    crates_dir = root / "crates"
    crates_dir.mkdir(parents=True, exist_ok=True)
    for name in crate_names:
        cdir = crates_dir / name
        cdir.mkdir(parents=True, exist_ok=True)
        if with_toml:
            (cdir / "Cargo.toml").write_text(
                f'[package]\nname = "{name}"\nversion = "0.1.0"\n',
                encoding="utf-8",
            )
    return crates_dir


class CollisionRadarOfflineTests(unittest.TestCase):
    """Offline fixture, matching, formatting, and schema tests."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self._tmp.name)
        self.fixture_path = self.tmp_path / "open_prs.json"
        self.fixture_path.write_text(json.dumps(SAMPLE_OPEN_PRS), encoding="utf-8")
        self.crates_dir = _make_crates_dir(
            self.tmp_path,
            [
                "foreplay-audio",
                "foreplay-core",
                "foreplay-flora",
                "foreplay-net",
                "foreplay-render",
                "foreplay-renderer",
            ],
        )
        # Non-crate hidden and scratch folders should be ignored when Cargo.toml exists.
        (self.crates_dir / ".hidden").mkdir()
        (self.crates_dir / "not-a-crate").mkdir()

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_fixture_parsing_variants(self) -> None:
        """Accept gh-style lists, wrapped objects, filename dicts, and string file lists."""
        wrapped = {
            "open_prs": [
                {
                    "number": 42,
                    "title": "rest style",
                    "branch": "feat/rest",
                    "files": [
                        {"filename": "./crates/foreplay-net/src/lib.rs"},
                        "crates/foreplay-net/Cargo.toml",
                    ],
                }
            ]
        }
        alt_fixture = self.tmp_path / "wrapped.json"
        alt_fixture.write_text(json.dumps(wrapped), encoding="utf-8")
        prs = cr.load_open_prs_from_json(alt_fixture)
        self.assertEqual(len(prs), 1)
        self.assertEqual(prs[0]["number"], 42)
        self.assertEqual(prs[0]["head_ref"], "feat/rest")
        self.assertEqual(prs[0]["crates"], ["foreplay-net"])
        self.assertEqual(
            prs[0]["files"],
            ["crates/foreplay-net/Cargo.toml", "crates/foreplay-net/src/lib.rs"],
        )

    def test_missing_fixture_returns_error_exit_code(self) -> None:
        code, _out, err = _run_main(
            [
                "--open-prs-json",
                str(self.tmp_path / "does_not_exist.json"),
                "--workspace-crates-dir",
                str(self.crates_dir),
            ]
        )
        self.assertEqual(code, cr.EXIT_ERROR)
        self.assertIn("error:", err)

    def test_exact_file_collision_and_exit_code_2(self) -> None:
        code, out, err = _run_main(
            [
                "--open-prs-json",
                str(self.fixture_path),
                "--workspace-crates-dir",
                str(self.crates_dir),
                "--paths",
                "./crates/foreplay-render/src/rays_house/pipeline.rs",
                "--json",
            ]
        )
        self.assertEqual(code, cr.EXIT_COLLISION)
        self.assertEqual(err, "")
        payload = json.loads(out)
        self.assertEqual(payload["status"], "COLLISION")
        self.assertEqual(len(payload["collisions"]), 1)
        hit = payload["collisions"][0]
        self.assertEqual(hit["pr_number"], 1236)
        self.assertEqual(hit["match_type"], "exact")
        self.assertEqual(hit["crate"], "foreplay-render")
        self.assertEqual(
            hit["matched_file"],
            "crates/foreplay-render/src/rays_house/pipeline.rs",
        )

    def test_directory_prefix_collision_and_boundary_safety(self) -> None:
        """Directory prefix must match children without bleeding into sibling names."""
        code, out, _err = _run_main(
            [
                "--open-prs-json",
                str(self.fixture_path),
                "--workspace-crates-dir",
                str(self.crates_dir),
                "--paths",
                "crates/foreplay-render/",
                "--json",
            ]
        )
        self.assertEqual(code, cr.EXIT_COLLISION)
        payload = json.loads(out)
        self.assertEqual(payload["status"], "COLLISION")
        # Must match PR #1236 (foreplay-render) and NOT PR #1230 (foreplay-renderer).
        matched_prs = {hit["pr_number"] for hit in payload["collisions"]}
        self.assertEqual(matched_prs, {1236})
        self.assertEqual(len(payload["collisions"]), 2)
        self.assertTrue(all(h["match_type"] == "prefix" for h in payload["collisions"]))

    def test_clean_paths_and_frontier_crate_discovery(self) -> None:
        code, out, _err = _run_main(
            [
                "--open-prs-json",
                str(self.fixture_path),
                "--workspace-crates-dir",
                str(self.crates_dir),
                "--paths",
                "crates/foreplay-audio/src/lib.rs",
                "scripts/collision_radar.py",
                "--json",
            ]
        )
        self.assertEqual(code, cr.EXIT_CLEAN)
        payload = json.loads(out)

        # Verify required JSON schema keys and invariants.
        required_keys = {
            "open_prs",
            "pr_count",
            "touched_crates",
            "clean_crates",
            "collisions",
            "status",
        }
        self.assertTrue(required_keys.issubset(payload.keys()))
        self.assertEqual(payload["status"], "CLEAN")
        self.assertEqual(payload["pr_count"], 3)
        self.assertEqual(len(payload["open_prs"]), 3)
        self.assertEqual(payload["collisions"], [])
        self.assertEqual(
            payload["touched_crates"],
            {
                "foreplay-flora": [1237],
                "foreplay-render": [1236],
                "foreplay-renderer": [1230],
            },
        )
        self.assertEqual(
            payload["clean_crates"],
            ["foreplay-audio", "foreplay-core", "foreplay-net"],
        )
        self.assertTrue(
            set(payload["touched_crates"]).isdisjoint(payload["clean_crates"])
        )

    def test_exclude_pr_removes_collision_and_frees_crate(self) -> None:
        code, out, _err = _run_main(
            [
                "--open-prs-json",
                str(self.fixture_path),
                "--workspace-crates-dir",
                str(self.crates_dir),
                "--paths",
                "crates/foreplay-render/src/cine_postprocess.rs",
                "--exclude-pr",
                "1236",
                "--json",
            ]
        )
        self.assertEqual(code, cr.EXIT_CLEAN)
        payload = json.loads(out)
        self.assertEqual(payload["status"], "CLEAN")
        self.assertEqual(payload["pr_count"], 2)
        self.assertEqual(payload["excluded_prs"], [1236])
        self.assertIn("foreplay-render", payload["clean_crates"])

    def test_markdown_output_for_clean_and_collision(self) -> None:
        code_clean, md_clean, _ = _run_main(
            [
                "--open-prs-json",
                str(self.fixture_path),
                "--workspace-crates-dir",
                str(self.crates_dir),
                "--paths",
                "crates/foreplay-core/src/lib.rs",
                "--markdown",
            ]
        )
        self.assertEqual(code_clean, cr.EXIT_CLEAN)
        self.assertIn("### Collision Radar — `CLEAN`", md_clean)
        self.assertIn("| PR | Branch | Files | Touched Crates | Title |", md_clean)
        self.assertIn("#### Zero-Collision Frontier Crates (3)", md_clean)
        self.assertIn("`foreplay-audio`", md_clean)
        self.assertNotIn("#### Collisions", md_clean)

        code_hit, md_hit, _ = _run_main(
            [
                "--open-prs-json",
                str(self.fixture_path),
                "--workspace-crates-dir",
                str(self.crates_dir),
                "--paths",
                "crates/foreplay-flora/src/render.rs",
                "--markdown",
            ]
        )
        self.assertEqual(code_hit, cr.EXIT_COLLISION)
        self.assertIn("### Collision Radar — `COLLISION`", md_hit)
        self.assertIn("#### Collisions", md_hit)
        self.assertIn("| Candidate Path | Match | PR | Branch | Matched File |", md_hit)
        self.assertIn("`crates/foreplay-flora/src/render.rs`", md_hit)

    def test_directory_only_crates_fallback(self) -> None:
        no_toml_dir = _make_crates_dir(
            self.tmp_path / "alt",
            ["crate-alpha", "crate-beta"],
            with_toml=False,
        )
        self.assertEqual(
            cr.discover_workspace_crates(no_toml_dir),
            ["crate-alpha", "crate-beta"],
        )

    def test_cli_subprocess_exit_codes(self) -> None:
        """Invoke the executable script directly and confirm exit codes 0 and 2."""
        script = SCRIPT_DIR / "collision_radar.py"
        clean_proc = subprocess.run(
            [
                sys.executable,
                str(script),
                "--open-prs-json",
                str(self.fixture_path),
                "--workspace-crates-dir",
                str(self.crates_dir),
                "--paths",
                "crates/foreplay-net/src/lib.rs",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(clean_proc.returncode, 0, clean_proc.stderr)
        self.assertIn("Collision Radar [CLEAN]", clean_proc.stdout)

        hit_proc = subprocess.run(
            [
                sys.executable,
                str(script),
                "--open-prs-json",
                str(self.fixture_path),
                "--workspace-crates-dir",
                str(self.crates_dir),
                "--paths",
                "crates/foreplay-flora/src/grow.rs",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(hit_proc.returncode, 2, hit_proc.stderr)
        self.assertIn("Collision Radar [COLLISION]", hit_proc.stdout)


class WorktreeSelfExclusionTests(unittest.TestCase):
    """Verify --worktree git status + origin/master...HEAD diff and self-branch skip."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.repo = Path(self._tmp.name) / "repo"
        self.repo.mkdir()
        self._git("init", "-b", "master")
        self._git("config", "user.email", "test@example.com")
        self._git("config", "user.name", "Test User")

        _make_crates_dir(self.repo, ["foreplay-audio", "foreplay-flora", "foreplay-render"])
        (self.repo / "crates/foreplay-audio/src").mkdir(parents=True)
        (self.repo / "crates/foreplay-audio/src/lib.rs").write_text("// base\n", encoding="utf-8")
        (self.repo / "crates/foreplay-render/src").mkdir(parents=True)
        (self.repo / "crates/foreplay-render/src/lib.rs").write_text("// base\n", encoding="utf-8")
        self._git("add", ".")
        self._git("commit", "-m", "initial")

        # Establish origin/master ref pointing at the base commit.
        base_sha = self._git("rev-parse", "HEAD").strip()
        self._git("update-ref", "refs/remotes/origin/master", base_sha)

        # Create a feature branch with one committed change and one untracked file.
        self._git("checkout", "-b", "wave/self-audio")
        (self.repo / "crates/foreplay-audio/src/lib.rs").write_text("// changed\n", encoding="utf-8")
        self._git("add", "crates/foreplay-audio/src/lib.rs")
        self._git("commit", "-m", "audio work")
        (self.repo / "crates/foreplay-audio/src/new_file.rs").write_text(
            "// untracked\n", encoding="utf-8"
        )

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _git(self, *args: str) -> str:
        proc = subprocess.run(
            ["git", "-C", str(self.repo), *args],
            capture_output=True,
            text=True,
            check=True,
        )
        return proc.stdout

    def test_worktree_skips_own_branch_pr_and_flags_peer_pr(self) -> None:
        fixture = Path(self._tmp.name) / "prs.json"
        # First: only a PR on our own branch touches the same files -> CLEAN.
        fixture.write_text(
            json.dumps(
                [
                    {
                        "number": 900,
                        "title": "self PR",
                        "headRefName": "wave/self-audio",
                        "files": [
                            {"path": "crates/foreplay-audio/src/lib.rs"},
                            {"path": "crates/foreplay-audio/src/new_file.rs"},
                        ],
                    },
                    {
                        "number": 901,
                        "title": "unrelated peer PR",
                        "headRefName": "wave/peer-flora",
                        "files": [{"path": "crates/foreplay-flora/src/lib.rs"}],
                    },
                ]
            ),
            encoding="utf-8",
        )

        code, out, err = _run_main(
            [
                "--open-prs-json",
                str(fixture),
                "--worktree",
                str(self.repo),
                "--json",
            ]
        )
        self.assertEqual(code, cr.EXIT_CLEAN, err)
        payload = json.loads(out)
        self.assertEqual(payload["status"], "CLEAN")
        self.assertEqual(payload["excluded_branch"], "wave/self-audio")
        self.assertEqual(payload["excluded_prs"], [900])
        self.assertEqual(
            payload["checked_paths"],
            [
                "crates/foreplay-audio/src/lib.rs",
                "crates/foreplay-audio/src/new_file.rs",
            ],
        )
        self.assertIn("foreplay-audio", payload["clean_crates"])
        self.assertIn("foreplay-render", payload["clean_crates"])
        self.assertNotIn("foreplay-flora", payload["clean_crates"])

        # Second: a peer PR on another branch touches our untracked file -> COLLISION.
        fixture.write_text(
            json.dumps(
                [
                    {
                        "number": 900,
                        "title": "self PR",
                        "headRefName": "wave/self-audio",
                        "files": [{"path": "crates/foreplay-audio/src/lib.rs"}],
                    },
                    {
                        "number": 902,
                        "title": "colliding peer PR",
                        "headRefName": "wave/peer-conflict",
                        "files": [{"path": "crates/foreplay-audio/src/new_file.rs"}],
                    },
                ]
            ),
            encoding="utf-8",
        )
        code2, out2, _ = _run_main(
            [
                "--open-prs-json",
                str(fixture),
                "--worktree",
                str(self.repo),
                "--json",
            ]
        )
        self.assertEqual(code2, cr.EXIT_COLLISION)
        payload2 = json.loads(out2)
        self.assertEqual(payload2["status"], "COLLISION")
        self.assertEqual(len(payload2["collisions"]), 1)
        self.assertEqual(payload2["collisions"][0]["pr_number"], 902)
        self.assertEqual(
            payload2["collisions"][0]["matched_file"],
            "crates/foreplay-audio/src/new_file.rs",
        )


class ParallelLiveFetchTests(unittest.TestCase):
    """Verify parallel ThreadPoolExecutor enrichment for truncated or missing PR files."""

    def test_enriches_truncated_pr_pages_in_parallel(self) -> None:
        truncated_files = [{"path": f"crates/foreplay-core/src/f{i}.rs"} for i in range(100)]
        list_payload = [
            {
                "number": 501,
                "title": "small PR",
                "headRefName": "feat/small",
                "isDraft": False,
                "url": "https://github.com/org/repo/pull/501",
                "changedFiles": 1,
                "files": [{"path": "crates/foreplay-net/src/lib.rs"}],
            },
            {
                "number": 502,
                "title": "large PR spanning 2 REST pages",
                "headRefName": "feat/large",
                "isDraft": False,
                "url": "https://github.com/org/repo/pull/502",
                "changedFiles": 106,
                "files": truncated_files,
            },
        ]

        api_calls: list[list[str]] = []

        def fake_run(cmd: list[str], cwd: Path | None = None, check: bool = True) -> subprocess.CompletedProcess[str]:
            if cmd[:3] == ["gh", "pr", "list"]:
                return subprocess.CompletedProcess(cmd, 0, json.dumps(list_payload), "")
            if cmd[:2] == ["gh", "api"]:
                api_calls.append(cmd)
                if cmd[2].endswith("&page=1"):
                    lines = [f"crates/foreplay-core/src/f{i}.rs" for i in range(100)]
                elif cmd[2].endswith("&page=2"):
                    lines = [f"crates/foreplay-core/src/f{i}.rs" for i in range(100, 105)] + [
                        "crates/foreplay-audio/src/extra.rs"
                    ]
                else:
                    raise AssertionError(f"Unexpected page query: {cmd}")
                return subprocess.CompletedProcess(cmd, 0, "\n".join(lines) + "\n", "")
            raise AssertionError(f"Unexpected command: {cmd}")

        with mock.patch.object(cr, "_run_subprocess", side_effect=fake_run):
            prs = cr.fetch_open_prs_live(repo="org/repo", workers=4)

        self.assertEqual(len(api_calls), 2)
        endpoints = {cmd[2] for cmd in api_calls}
        self.assertEqual(
            endpoints,
            {
                "repos/org/repo/pulls/502/files?per_page=100&page=1",
                "repos/org/repo/pulls/502/files?per_page=100&page=2",
            },
        )
        by_num = {pr["number"]: pr for pr in prs}
        self.assertEqual(by_num[501]["file_count"], 1)
        self.assertEqual(by_num[502]["file_count"], 106)
        self.assertEqual(by_num[502]["crates"], ["foreplay-audio", "foreplay-core"])


if __name__ == "__main__":
    unittest.main()
