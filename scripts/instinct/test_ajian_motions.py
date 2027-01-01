#!/usr/bin/env python3
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""Offline unit tests for scripts/instinct/fetch_ajian_motions.py."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import fetch_ajian_motions as fam


SAMPLE_CSV_WITH_BOM = (
    "\ufeffID,EN,简体中文,日本語,featured,frames,seconds,sameBodyAs,json,bvh,SHA256 JSON,SHA256 BVH\n"
    "stairFlow/ArmFlowFree,Stairs · Stop and run,楼梯,階段,36,490,8.15,,JSON/stairFlow/ArmFlowFree.json,BVH/stairFlow/ArmFlowFree.bvh,"
    + "a" * 64
    + ","
    + "b" * 64
    + "\n"
    "move/TurnOther,Walk turn,转向,歩行,,512,8.5167,,JSON/move/TurnOther.json,BVH/move/TurnOther.bvh,"
    + "c" * 64
    + ","
    + "d" * 64
    + "\n"
)


class AjianMotionCatalogTests(unittest.TestCase):
    def test_utf8_bom_parsing_and_fields(self) -> None:
        entries = fam.parse_index_csv(SAMPLE_CSV_WITH_BOM)
        self.assertEqual(len(entries), 2)
        first = entries[0]
        self.assertEqual(first["id"], "stairFlow/ArmFlowFree")
        self.assertEqual(first["frames"], 490)
        self.assertAlmostEqual(first["seconds"], 8.15)
        self.assertTrue(first["is_featured"])
        self.assertFalse(entries[1]["is_featured"])

    def test_category_and_featured_filtering(self) -> None:
        entries = fam.parse_index_csv(SAMPLE_CSV_WITH_BOM)
        stair = fam.filter_entries(entries, category="stairFlow")
        self.assertEqual([e["id"] for e in stair], ["stairFlow/ArmFlowFree"])

        featured = fam.filter_entries(entries, featured_only=True)
        self.assertEqual([e["id"] for e in featured], ["stairFlow/ArmFlowFree"])

        none_match = fam.filter_entries(entries, category="move", featured_only=True)
        self.assertEqual(none_match, [])

    def test_sha256_verification_pass_and_fail(self) -> None:
        payload = b"HIERARCHY\nROOT hips\n"
        digest = hashlib.sha256(payload).hexdigest()
        self.assertTrue(fam.verify_sha256_bytes(payload, digest))
        self.assertTrue(fam.verify_sha256_bytes(payload, digest.upper()))
        self.assertFalse(fam.verify_sha256_bytes(payload + b"!", digest))
        self.assertFalse(fam.verify_sha256_bytes(payload, "not-a-sha256"))

    def test_hard_rejection_of_blocked_paths_and_ids(self) -> None:
        blocked_samples = [
            "AC02/char.bvh",
            "motions/ac02_walk.json",
            "licenses/AJIAN-CHARACTER.md",
            "Start.html",
            "../secret.bvh",
            "JSON/../../etc/passwd",
            "/etc/passwd",
            "C:\\Windows\\System32\\cmd.exe",
            "https://example.com/clip.bvh",
        ]
        for sample in blocked_samples:
            self.assertTrue(fam.is_blocked_path(sample), f"expected blocked: {sample}")

        self.assertFalse(fam.is_blocked_path("BVH/stairFlow/ArmFlowFree.bvh"))

        for bad_id, bad_path in (
            ("AC02/Idle", "BVH/ok.bvh"),
            ("move/Ok", "../escape.bvh"),
            ("move/Ok", "/abs/path.bvh"),
            ("move/Ok", "Start.html"),
            ("move/Ok", "licenses/AJIAN-CHARACTER.md"),
        ):
            csv_text = (
                "ID,EN,简体中文,日本語,featured,frames,seconds,sameBodyAs,json,bvh,SHA256 JSON,SHA256 BVH\n"
                f"{bad_id},Test,测试,テスト,,10,0.5,,JSON/ok.json,{bad_path},{'a'*64},{'b'*64}\n"
            )
            with self.assertRaises(ValueError):
                fam.parse_index_csv(csv_text)

    def test_cli_offline_manifest_and_verify_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            index_path = tmp_dir / "index.csv"
            index_path.write_bytes(SAMPLE_CSV_WITH_BOM.encode("utf-8"))

            bvh_path = tmp_dir / "ArmFlowFree.bvh"
            bvh_bytes = b"MOTION\nFrames: 1\n"
            bvh_path.write_bytes(bvh_bytes)
            bvh_sha = hashlib.sha256(bvh_bytes).hexdigest()

            rc = fam.main(
                [
                    "--verify-file",
                    str(bvh_path),
                    "--expected-sha256",
                    bvh_sha,
                ]
            )
            self.assertEqual(rc, 0)

            rc_bad = fam.main(
                [
                    "--verify-file",
                    str(bvh_path),
                    "--expected-sha256",
                    "0" * 64,
                ]
            )
            self.assertEqual(rc_bad, 1)

            entries = fam.parse_index_csv(index_path.read_text(encoding="utf-8-sig"))
            self.assertEqual(len(entries), 2)
            # Ensure JSON manifest serialization stays valid.
            encoded = json.dumps({"entries": entries})
            self.assertIn("stairFlow/ArmFlowFree", encoded)


if __name__ == "__main__":
    unittest.main()
