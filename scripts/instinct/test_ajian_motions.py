#!/usr/bin/env python3
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""Offline unit tests for scripts/instinct/fetch_ajian_motions.py."""

from __future__ import annotations

import hashlib
import io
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

    def test_download_bvh_valid_and_sha256_verification(self) -> None:
        bvh1 = b"HIERARCHY\nROOT Hips\nMOTION\nFrames: 1\nFrame Time: 0.016667\n"
        bvh2 = b"HIERARCHY\nROOT Hips\nMOTION\nFrames: 2\nFrame Time: 0.016667\n"
        sha1 = hashlib.sha256(bvh1).hexdigest()
        sha2 = hashlib.sha256(bvh2).hexdigest()
        csv_text = (
            "ID,EN,简体中文,日本語,featured,frames,seconds,sameBodyAs,json,bvh,SHA256 JSON,SHA256 BVH\n"
            f"stairFlow/ArmFlowFree,Stairs,楼梯,階段,36,490,8.15,,JSON/stairFlow/ArmFlowFree.json,BVH/stairFlow/ArmFlowFree.bvh,{'a'*64},{sha1}\n"
            f"move/TurnOther,Turn,转向,歩行,,512,8.5167,,JSON/move/TurnOther.json,BVH/move/TurnOther.bvh,{'c'*64},{sha2}\n"
        )
        payloads = {
            f"{fam.AJIAN_MOTIONS_BASE_URL}BVH/stairFlow/ArmFlowFree.bvh": bvh1,
            f"{fam.AJIAN_MOTIONS_BASE_URL}BVH/move/TurnOther.bvh": bvh2,
        }

        def fake_opener(req, timeout=20):
            url = req.full_url if hasattr(req, "full_url") else str(req)
            if url not in payloads:
                raise AssertionError(f"unexpected url: {url}")
            return io.BytesIO(payloads[url])

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            index_path = tmp_dir / "index.csv"
            index_path.write_text(csv_text, encoding="utf-8")
            out_dir = tmp_dir / "bvh_out"
            manifest_path = tmp_dir / "audit_manifest.json"

            rc = fam.main(
                [
                    "--index-file",
                    str(index_path),
                    "--download-bvh",
                    str(out_dir),
                    "--emit-audit-manifest",
                    str(manifest_path),
                ],
                opener=fake_opener,
            )
            self.assertEqual(rc, 0)

            dest1 = out_dir / "BVH/stairFlow/ArmFlowFree.bvh"
            dest2 = out_dir / "BVH/move/TurnOther.bvh"
            self.assertEqual(dest1.read_bytes(), bvh1)
            self.assertEqual(dest2.read_bytes(), bvh2)

            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(manifest["count"], 2)
            self.assertEqual(len(manifest["entries"]), 2)
            first = manifest["entries"][0]
            self.assertEqual(first["id"], "stairFlow/ArmFlowFree")
            self.assertEqual(first["bvh_path"], str(dest1))
            self.assertEqual(first["sha256_bvh"], sha1)
            self.assertEqual(first["frames"], 490)
            self.assertAlmostEqual(first["seconds"], 8.15)
            self.assertTrue(first["featured"])
            self.assertFalse(manifest["entries"][1]["featured"])

    def test_download_bvh_rejects_corrupted_sha256(self) -> None:
        good_bytes = b"HIERARCHY\nROOT Hips\n"
        expected_sha = hashlib.sha256(good_bytes).hexdigest()
        csv_text = (
            "ID,EN,简体中文,日本語,featured,frames,seconds,sameBodyAs,json,bvh,SHA256 JSON,SHA256 BVH\n"
            f"move/TurnOther,Turn,转向,歩行,,10,0.5,,JSON/move/TurnOther.json,BVH/move/TurnOther.bvh,{'a'*64},{expected_sha}\n"
        )

        def corrupt_opener(req, timeout=20):
            return io.BytesIO(b"CORRUPTED BVH BYTES")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            index_path = tmp_dir / "index.csv"
            index_path.write_text(csv_text, encoding="utf-8")
            out_dir = tmp_dir / "bvh_out"

            rc = fam.main(
                [
                    "--index-file",
                    str(index_path),
                    "--download-bvh",
                    str(out_dir),
                ],
                opener=corrupt_opener,
            )
            self.assertEqual(rc, 1)
            self.assertFalse((out_dir / "BVH/move/TurnOther.bvh").exists())

    def test_download_bvh_rejects_symlink_traversal_and_ac02(self) -> None:
        payload = b"HIERARCHY\nROOT Hips\n"
        sha = hashlib.sha256(payload).hexdigest()

        def ok_opener(req, timeout=20):
            return io.BytesIO(payload)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            outside = tmp_dir / "outside_target"
            outside.mkdir()

            # 1. Symlink directory escape inside out_dir.
            out_dir = tmp_dir / "out_sym"
            (out_dir / "BVH").mkdir(parents=True)
            (out_dir / "BVH/move").symlink_to(outside, target_is_directory=True)
            entry = {
                "id": "move/TurnOther",
                "bvh": "BVH/move/TurnOther.bvh",
                "sha256_bvh": sha,
                "frames": 10,
                "seconds": 0.5,
                "is_featured": False,
            }
            with self.assertRaises(ValueError):
                fam.download_bvh_entries([entry], out_dir, opener=ok_opener)
            self.assertFalse((outside / "TurnOther.bvh").exists())

            # 2. Traversal and AC02 entry refusal.
            out_clean = tmp_dir / "out_clean"
            for bad_entry in (
                {**entry, "id": "AC02/Idle", "bvh": "BVH/AC02/Idle.bvh"},
                {**entry, "bvh": "../escape.bvh"},
                {**entry, "bvh": "BVH/../../escape.bvh"},
            ):
                with self.assertRaises(ValueError):
                    fam.download_bvh_entries([bad_entry], out_clean, opener=ok_opener)

            # 3. Blocked AC02 output directory path refusal.
            with self.assertRaises(ValueError):
                fam.download_bvh_entries([entry], tmp_dir / "AC02_dump", opener=ok_opener)

    def test_emit_audit_manifest_without_download(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            index_path = tmp_dir / "index.csv"
            index_path.write_bytes(SAMPLE_CSV_WITH_BOM.encode("utf-8"))
            out_json = tmp_dir / "manifest.json"

            rc = fam.main(
                [
                    "--index-file",
                    str(index_path),
                    "--featured-only",
                    "--emit-audit-manifest",
                    str(out_json),
                ]
            )
            self.assertEqual(rc, 0)
            manifest = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(manifest["schema"], "foreplay.instinct.audit_manifest.v1")
            self.assertEqual(manifest["count"], 1)
            self.assertEqual(
                manifest["entries"],
                [
                    {
                        "id": "stairFlow/ArmFlowFree",
                        "bvh_path": "BVH/stairFlow/ArmFlowFree.bvh",
                        "sha256_bvh": "b" * 64,
                        "frames": 490,
                        "seconds": 8.15,
                        "featured": True,
                    }
                ],
            )


if __name__ == "__main__":
    unittest.main()
