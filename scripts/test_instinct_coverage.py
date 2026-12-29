# SPDX-License-Identifier: MPL-2.0
import json
import struct
import tempfile
import unittest
from pathlib import Path

from instinct_coverage import fnv64, inventory, load


class TestCoverage(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.meta = dict(train_clip_count=1, holdout_clip_count=1, pack_file="example.fipack")
        (self.root / "manifest.json").write_text(json.dumps(self.meta))

    def test_inventory_preserves_duplicates_and_counts_broken_files(self):
        data = json.dumps({"animations": [{"name": "WalkTurn"}] * 2}).encode()
        header = struct.pack("<4sIII4s", b"glTF", 2, len(data) + 20, len(data), b"JSON")
        (self.root / "clips.glb").write_bytes(header + data)
        (self.root / "broken.glb").write_bytes(b"?")
        (self.root / "Ski.FBX").touch()
        stats, counts, files, distinct = inventory(self.root)
        self.assertEqual((counts["walk"], distinct["turn"], files["ski"], stats["unreadable"]),
                         (2, 1, 1, 1))

    def test_legacy_never_guesses_split(self):
        (self.root / "moves.tsv").write_text("move\tright\nRun\tStudy\nJump\tPrivate\n")
        _, rows, exact = load(self.root)
        self.assertFalse(exact)
        self.assertEqual(rows, [("Run", "study"), ("Jump", "unknown")])

    def test_pair_split_and_stale_or_inconsistent_data(self):
        pack = self.root / "example.fipack"
        pack.write_bytes(b"test")
        receipt = dict(version=1, pack_fnv1a64=fnv64(pack.read_bytes()),
                       clips=[dict(move="Turn", right="Open", split="pair_split")])
        path = self.root / "splits.json"
        path.write_text(json.dumps(receipt))
        self.assertEqual(load(self.root)[1], [("Turn", "pair_split")])
        receipt["clips"][0]["right"] = "Study"
        path.write_text(json.dumps(receipt))
        with self.assertRaisesRegex(ValueError, "rights"):
            load(self.root)
        pack.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "stale"):
            load(self.root)


if __name__ == "__main__":
    unittest.main()
