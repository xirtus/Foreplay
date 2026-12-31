#!/usr/bin/env python3
"""Unit tests for exact file-level PR collision radar in tools/agent-chat/mission.py."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import mission as mission_mod  # noqa: E402


def _make_handover(
    number: int,
    title: str,
    *,
    body: str = "",
    next_step: str = "",
    is_free: bool = True,
    repo: str = "xirtus/Foreplay",
) -> dict:
    return {
        "key": f"{repo}#{number}",
        "repo": repo,
        "number": number,
        "title": title,
        "html_url": f"https://github.com/{repo}/issues/{number}",
        "body": body,
        "next_step": next_step,
        "holder": {"id": "free" if is_free else "claude", "name": "Free" if is_free else "Claude", "color": "#34d399"},
        "is_free": is_free,
        "marked_free": is_free,
        "stale": False,
        "age_hours": 0.2,
    }


class TestMissionExactFileRadar(unittest.TestCase):
    def test_disjoint_files_same_crate_no_false_positive(self):
        pr_a = {
            "key": "xirtus/Foreplay#1353",
            "repo": "xirtus/Foreplay",
            "number": 1353,
            "title": "Add society_live.rs",
            "body": "Touches foreplay-eris",
            "files": ["crates/foreplay-eris/src/society/live.rs"],
        }
        pr_b = {
            "key": "xirtus/Foreplay#1354",
            "repo": "xirtus/Foreplay",
            "number": 1354,
            "title": "Add society_studio.rs",
            "body": "Touches foreplay-eris",
            "files": ["crates/foreplay-eris/src/society/studio.rs"],
        }
        ho = _make_handover(
            1400,
            "Fix cartridge helper",
            next_step="Edit crates/foreplay-eris/src/society/cartridge.rs",
        )
        snap = mission_mod.compute_mission_control([ho], open_prs=[pr_a, pr_b])
        self.assertEqual(snap["totals"]["pr_file_collisions"], 0)
        self.assertEqual(snap["pr_collisions"], [])
        self.assertTrue(snap["dispatch_queue"][0]["conflict_free"])
        self.assertEqual(snap["dispatch_queue"][0]["overlaps"], [])

    def test_shared_exact_file_triggers_pr_and_handover_collision(self):
        pr_a = {
            "key": "xirtus/Foreplay#1001",
            "repo": "xirtus/Foreplay",
            "number": 1001,
            "title": "Refactor society runtime",
            "body": "",
            "files": [
                "crates/foreplay-player/src/runtime.rs",
                "crates/foreplay-player/src/lib.rs",
            ],
        }
        pr_b = {
            "key": "xirtus/Foreplay#1002",
            "repo": "xirtus/Foreplay",
            "number": 1002,
            "title": "Wire society hook",
            "body": "",
            "files": [
                "./crates/foreplay-player/src/runtime.rs",
                "crates/foreplay-player/tests/new_test.rs",
            ],
        }
        ho = _make_handover(
            1003,
            "Hook player frame loop",
            next_step="Update crates/foreplay-player/src/runtime.rs",
        )
        snap = mission_mod.compute_mission_control([ho], open_prs=[pr_a, pr_b])
        self.assertEqual(snap["totals"]["pr_file_collisions"], 1)
        pc = snap["pr_collisions"][0]
        self.assertEqual(pc["severity"], "pr-file")
        self.assertEqual(pc["shared_files"], ["crates/foreplay-player/src/runtime.rs"])
        entry = snap["dispatch_queue"][0]
        self.assertFalse(entry["conflict_free"])
        self.assertEqual(len(entry["overlaps"]), 2)
        for ov in entry["overlaps"]:
            self.assertEqual(ov["shared_places"], ["crates/foreplay-player/src/runtime.rs"])

    def test_mixed_handover_narrows_one_crate_and_matches_coarse_other(self):
        pr = {
            "key": "xirtus/Foreplay#1100",
            "repo": "xirtus/Foreplay",
            "number": 1100,
            "title": "Big refactor",
            "body": "",
            "files": [
                "crates/foreplay-eris/src/society/other.rs",
                "crates/foreplay-audio/src/mix.rs",
            ],
        }
        ho = _make_handover(
            1101,
            "Edit eris cartridge and audio",
            next_step="Edit crates/foreplay-eris/src/society/cartridge.rs and tune foreplay-audio",
        )
        snap = mission_mod.compute_mission_control([ho], open_prs=[pr])
        ov = snap["dispatch_queue"][0]["overlaps"]
        self.assertEqual(len(ov), 1)
        self.assertEqual(ov[0]["shared_places"], ["foreplay-audio"])

    def test_pr_files_fallback_when_files_absent_offline(self):
        pr = {
            "key": "xirtus/Foreplay#1200",
            "repo": "xirtus/Foreplay",
            "number": 1200,
            "title": "Motion polish",
            "body": "Updates foreplay-motion solver",
            # No `files` key -> graceful body/title regex fallback
        }
        ho = _make_handover(1201, "Fix foreplay-motion", next_step="Edit foreplay-motion")
        snap = mission_mod.compute_mission_control([ho], open_prs=[pr])
        self.assertEqual(snap["totals"]["pr_file_collisions"], 0)
        self.assertFalse(snap["dispatch_queue"][0]["conflict_free"])
        self.assertEqual(snap["dispatch_queue"][0]["overlaps"][0]["shared_places"], ["foreplay-motion"])

    def test_gh_get_pr_files_caching_renames_pagination_and_offline_fallback(self):
        cache: dict = {}
        calls: list[str] = []

        def _fake_get(endpoint: str):
            calls.append(endpoint)
            if endpoint.endswith("&page=1"):
                rows = [{"filename": f"crates/foo/src/f{i}.rs"} for i in range(99)]
                rows.append({"filename": "crates/foo/src/new.rs", "previous_filename": "crates/foo/src/old.rs"})
                return rows
            if endpoint.endswith("&page=2"):
                return [{"filename": "crates/foo/src/last.rs"}]
            return []

        with patch.object(mission_mod, "_gh_get", side_effect=_fake_get):
            files1 = mission_mod._gh_get_pr_files("xirtus/Foreplay", 42, head_sha="aaa111", cache=cache, now_ts=100.0)
            self.assertIsNotNone(files1)
            self.assertIn("crates/foo/src/old.rs", files1)
            self.assertIn("crates/foo/src/new.rs", files1)
            self.assertIn("crates/foo/src/last.rs", files1)
            self.assertEqual(len(calls), 2)

            # Second call with same sha inside TTL hits cache
            files2 = mission_mod._gh_get_pr_files("xirtus/Foreplay", 42, head_sha="aaa111", cache=cache, now_ts=150.0)
            self.assertEqual(files1, files2)
            self.assertEqual(len(calls), 2)

            # Different sha refetches
            files3 = mission_mod._gh_get_pr_files("xirtus/Foreplay", 42, head_sha="bbb222", cache=cache, now_ts=160.0)
            self.assertIsNotNone(files3)
            self.assertEqual(len(calls), 4)

        # Offline / rate-limit returns None cleanly
        with patch.object(mission_mod, "_gh_get", side_effect=RuntimeError("API rate limit exceeded")):
            self.assertIsNone(
                mission_mod._gh_get_pr_files("xirtus/Foreplay", 99, head_sha="ccc333", cache=cache, now_ts=200.0)
            )

    def test_gh_get_pr_files_301_files_fetches_all_pages_and_detects_final_file_collision(self):
        all_files = [f"crates/foreplay-ai/src/f{i}.rs" for i in range(300)]
        final_file = "crates/foreplay-audio/src/final_hit.rs"
        all_files.append(final_file)
        cache: dict = {}
        calls: list[str] = []

        def _fake_get(endpoint: str):
            calls.append(endpoint)
            page = int(endpoint.rsplit("page=", 1)[1])
            start = (page - 1) * 100
            return [{"filename": fp} for fp in all_files[start : start + 100]]

        with patch.object(mission_mod, "_gh_get", side_effect=_fake_get):
            fetched = mission_mod._gh_get_pr_files("xirtus/Foreplay", 301, head_sha="sha301", cache=cache, now_ts=100.0)
            self.assertIsNotNone(fetched)
            self.assertEqual(len(fetched), 301)
            self.assertIn(final_file, fetched)
            self.assertEqual(len(calls), 4)

        pr_a = {
            "key": "xirtus/Foreplay#301",
            "repo": "xirtus/Foreplay",
            "number": 301,
            "title": "Large wave",
            "body": "",
            "files": fetched,
        }
        pr_b = {
            "key": "xirtus/Foreplay#302",
            "repo": "xirtus/Foreplay",
            "number": 302,
            "title": "Audio tweak",
            "body": "",
            "files": [final_file],
        }
        snap = mission_mod.compute_mission_control([], open_prs=[pr_a, pr_b])
        self.assertEqual(snap["totals"]["pr_file_collisions"], 1)
        self.assertEqual(snap["pr_collisions"][0]["shared_files"], [final_file])

    def test_gh_get_pr_files_truncated_page_limit_returns_none_and_preserves_fallback(self):
        cache: dict = {}
        calls: list[str] = []

        def _fake_get(endpoint: str):
            calls.append(endpoint)
            page = int(endpoint.rsplit("page=", 1)[1])
            if page <= 3:
                return [{"filename": f"crates/foreplay-ai/src/f{(page - 1) * 100 + i}.rs"} for i in range(100)]
            return [{"filename": "crates/foreplay-audio/src/final_hit.rs"}]

        with patch.object(mission_mod, "_gh_get", side_effect=_fake_get):
            res = mission_mod._gh_get_pr_files(
                "xirtus/Foreplay", 500, head_sha="sha500", cache=cache, max_pages=3, now_ts=100.0
            )
            self.assertIsNone(res)
            self.assertEqual(len(calls), 3)

            # Cached incomplete result stays None inside TTL without re-fetching.
            res2 = mission_mod._gh_get_pr_files(
                "xirtus/Foreplay", 500, head_sha="sha500", cache=cache, max_pages=3, now_ts=150.0
            )
            self.assertIsNone(res2)
            self.assertEqual(len(calls), 3)

            # New SHA re-queries cleanly.
            res3 = mission_mod._gh_get_pr_files(
                "xirtus/Foreplay", 500, head_sha="sha501", cache=cache, max_pages=4, now_ts=160.0
            )
            self.assertIsNotNone(res3)
            self.assertEqual(len(res3), 301)
            self.assertEqual(len(calls), 7)

        # Non-list API payload returns None and is NOT cached as an empty complete list.
        with patch.object(mission_mod, "_gh_get", return_value={"message": "API rate limit"}):
            self.assertIsNone(
                mission_mod._gh_get_pr_files("xirtus/Foreplay", 600, head_sha="sha600", cache=cache, now_ts=200.0)
            )
        self.assertNotIn(("xirtus/foreplay", 600, "sha600"), cache)

        # Omitting `files` preserves conservative title/body regex fallback.
        pr = {
            "key": "xirtus/Foreplay#500",
            "repo": "xirtus/Foreplay",
            "number": 500,
            "title": "Large wave touching foreplay-audio",
            "body": "",
        }
        ho = _make_handover(501, "Tune foreplay-audio", next_step="Edit foreplay-audio")
        snap = mission_mod.compute_mission_control([ho], open_prs=[pr])
        self.assertFalse(snap["dispatch_queue"][0]["conflict_free"])
        self.assertEqual(snap["dispatch_queue"][0]["overlaps"][0]["shared_places"], ["foreplay-audio"])


if __name__ == "__main__":
    unittest.main()
