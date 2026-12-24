"""Stdlib-only tests for the capture manifest helper; no Houdini required."""

from __future__ import annotations

import contextlib
import io
import json
import struct
import sys
import tempfile
import unittest
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import capture_manifest as cm  # noqa: E402


def _png(width=1920, height=1080):
    def chunk(kind, payload):
        body = kind + payload
        return struct.pack(">I", len(payload)) + body + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)
    raw = b"".join(b"\x00" + bytes([0, 0, 0, 255]) * width for _ in range(height))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw, 1)) + chunk(b"IEND", b""))


class ManifestTests(unittest.TestCase):
    def run_cli(self, argv):
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            rc = cm.main(argv)
        return rc, out.getvalue()

    def test_plan_has_sixty_unique_shots(self):
        shots = cm.planned_shots()
        self.assertEqual(len(shots), 60)
        paths = [s["relative_path"] for s in shots]
        self.assertEqual(len(paths), len(set(paths)))
        self.assertIn("tpose/front_ortho.png", paths)
        self.assertIn("bicep_curl_ramp/phase24_cu_biceps_left_front_ortho.png", paths)
        self.assertIn("run_cycle/phase14_three_quarter_left_ortho.png", paths)
        self.assertEqual(sum(1 for s in shots if s["pose"] == "run_cycle"), 24)

    def test_init_refresh_verify_cycle(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "private"
            manifest = root / "manifest.json"
            rc, out = self.run_cli(["init", "--manifest", str(manifest), "--run-id", "test-run"])
            self.assertEqual(rc, 0, out)
            data = json.loads(manifest.read_text())
            self.assertEqual(len(data["shots"]), 60)
            rc, out = self.run_cli(["refresh", "--manifest", str(manifest), "--root", str(root)])
            self.assertEqual(rc, 0)
            self.assertIn("missing=60", out)
            rc, out = self.run_cli(["verify", "--manifest", str(manifest), "--root", str(root), "--allow-missing"])
            self.assertEqual(rc, 0)  # all shots are currently missing and the caller opted in
            rc, out = self.run_cli(["verify", "--manifest", str(manifest), "--root", str(root)])
            self.assertEqual(rc, 1)
            png = _png()
            for shot in data["shots"][:2]:
                target = root / shot["relative_path"]
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(png)
            rc, out = self.run_cli(["refresh", "--manifest", str(manifest), "--root", str(root)])
            self.assertEqual(rc, 0)
            data = json.loads(manifest.read_text())
            self.assertEqual(data["shots"][0]["status"], "present")
            self.assertEqual(data["shots"][0]["width"], 1920)
            rc, out = self.run_cli(["verify", "--manifest", str(manifest), "--root", str(root), "--allow-missing"])
            self.assertEqual(rc, 0, out)
            rc, out = self.run_cli(["verify", "--manifest", str(manifest), "--root", str(root)])
            self.assertEqual(rc, 1)

    def test_hash_mismatch_is_detected(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            manifest = root / "manifest.json"
            self.run_cli(["init", "--manifest", str(manifest), "--run-id", "test-run"])
            data = json.loads(manifest.read_text())
            png = _png(1, 1)  # deliberately wrong size; present for hash test
            for shot in data["shots"]:
                target = root / shot["relative_path"]
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(png)
            self.run_cli(["refresh", "--manifest", str(manifest), "--root", str(root)])
            data = json.loads(manifest.read_text())
            self.assertEqual(data["shots"][0]["status"], "wrong-size")
            rc, out = self.run_cli(["verify", "--manifest", str(manifest), "--root", str(root)])
            self.assertEqual(rc, 1)
            target = root / data["shots"][0]["relative_path"]
            target.write_bytes(png + b"tamper")
            rc, out = self.run_cli(["verify", "--manifest", str(manifest), "--root", str(root)])
            self.assertEqual(rc, 1)
            self.assertIn("HASH_MISMATCH", out)

    def test_init_refuses_overwrite_without_force(self):
        with tempfile.TemporaryDirectory() as td:
            manifest = Path(td) / "manifest.json"
            self.run_cli(["init", "--manifest", str(manifest), "--run-id", "a"])
            rc, out = self.run_cli(["init", "--manifest", str(manifest), "--run-id", "b"])
            self.assertEqual(rc, 2)
            self.assertIn("refusing", out)


if __name__ == "__main__":
    unittest.main()
