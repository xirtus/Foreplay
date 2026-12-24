import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import ue_city_inventory as city


class InventoryTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve() / "Project"
        self.content = self.root / "Content"
        self.content.mkdir(parents=True)
        (self.root / "Local.uproject").write_bytes(b"{}")
        self.asset = self.content / "private.uasset"
        self.asset.write_bytes(b"truncated")
        self.placements = self.root.parent / "placements.jsonl"
        files = [{"path": str(p), "bytes": p.stat().st_size} for p in city.project_files(self.root)]
        self.placements.write_text(json.dumps({"root": str(self.root), "files": files}))

    def test_reject_staging_and_incomplete_project(self):
        with self.assertRaisesRegex(ValueError, "assembled"):
            city.inventory(self.content)
        with self.assertRaisesRegex(ValueError, "Manifest mismatch"):
            city.inventory(self.root, expected_files=3)
        with self.assertRaisesRegex(ValueError, "Manifest mismatch"):
            city.inventory(self.root, expected_bytes=99)

    def test_detect_placement_changes(self):
        self.asset.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "size mismatch"):
            city.inventory(self.root, placements=self.placements)
        self.asset.unlink()
        with self.assertRaisesRegex(ValueError, "Missing"):
            city.inventory(self.root, placements=self.placements)

    def test_corrupt_package_and_skip_staging(self):
        staging = self.root / ".fab-staging"
        staging.mkdir()
        (staging / "ignored.chunk").touch()
        report = city.inventory(self.root, 2, 11, self.placements)
        self.assertEqual(report["counts"]["unreadable"], 1)
        self.assertTrue(report["placement_sizes_checked"])

    def test_partition_and_plugin_aggregates(self):
        actors = self.content / "__ExternalActors__"
        actors.mkdir()
        (actors / "actor.uasset").touch()
        plugin = self.root / "Plugins/Example/Content"
        plugin.mkdir(parents=True)
        (plugin / "graph.uasset").touch()
        (plugin / "map.umap").touch()
        package = {"primary_class": "PCGGraph", "names": ["/Script/PCG", "/Script/PCGExtra"],
                   "imports": [("", "Class", 0, "PCGNode")], "exports": [(-1, 0, 0, "private")]}
        with patch.object(city, "parse_uasset_binary", side_effect=[
            package, {"primary_class": "private", "names": []}
        ]):
            report = city.inventory(self.root)
        self.assertEqual(report["counts"]["external_actors"], 1)
        self.assertEqual(report["counts"]["maps"], 1)
        self.assertEqual(report["counts"]["pcg_nodes"], 1)
        self.assertEqual(report["packages_with_script_prefix"], {"PCG": 1})
        self.assertNotIn("private", json.dumps(report))
        self.assertNotIn(str(self.root), json.dumps(report))


if __name__ == "__main__":
    unittest.main()
