# SPDX-License-Identifier: MPL-2.0
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

try:
    from .realism_gallery import build
except ImportError:
    from realism_gallery import build


class CaptureReview(unittest.TestCase):
    def test_only_verified_player_frames(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            image = folder / "winter" / "land.png"
            image.parent.mkdir()
            image.write_bytes(b"fixture")
            sha = hashlib.sha256(image.read_bytes()).hexdigest()
            receipt = {
                "schema": "foreplay.native-realism/1",
                "runs": {"winter": {"png_sha256": {"land": sha}}},
                "requested": ["winter", "trials"], "passed": False, "profile": "debug",
                "gpu": {"adapter": "<device>", "backend": "Metal"},
            }
            (folder / "native.json").write_text(json.dumps(receipt))
            build(folder)
            page = (folder / "review.html").read_text()
            self.assertIn("winter/land.png", page)
            self.assertIn("&lt;device&gt;", page)
            self.assertIn("Incomplete", page)
            self.assertIn("Unchecked or failed", page)
            self.assertNotIn("/*GLASS*/", page)
            image.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "Changed capture"):
                build(folder)


if __name__ == "__main__":
    unittest.main()
