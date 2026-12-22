"""Small, entirely synthetic trees. No installed Unreal projects are opened."""
import hashlib
import json
import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import ue_city_coverage as city
from test_ue_city_deep import synthetic_graph


def package(module, dependency, type_name="DummyClass"):
    data = synthetic_graph()
    ptr = 160
    for text in ["Class", "Package", "/Script/CoreUObject", "/Script/" + module,
                 type_name, "DummyNode", "PrivateObject", dependency, "/Game/NotAnImport"]:
        raw = text.encode() + b"\0"
        struct.pack_into("<i", data, ptr, len(raw))
        data[ptr + 4:ptr + 4 + len(raw)] = raw
        ptr += len(raw) + 8
    return data


class CoverageTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve() / "PrivateProject"
        self.placements = self.root.parent / "placements.jsonl"
        files = {
            "Private.uproject": b"{}",
            "Content/First.umap": package("MassTraffic", "/Game/Second"),
            "Content/Second.uasset": package("MassCrowd", "/PrivateAddon/Third"),
            "Plugins/OtherName/PrivateAddon.uplugin": b"{}",
            "Plugins/OtherName/Content/Third.uasset": package("PCG", "/game/FIRST"),
            "Content/__ExternalActors__/First/D/DD/Fourth.uasset": package("Engine", "/Game/First"),
            "Content/NotAnImport.uasset": package("Engine", "/Engine/Default", "RuleProcessorTask"),
            "Source/Private.cpp": b"private code",
            "Content/Private.ubulk": b"A" * 200,
        }
        self.items = []
        for name, payload in files.items():
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(payload)
            self.items.append({"path": str(path), "bytes": len(payload)})
        self.save_placement()

    def save_placement(self):
        self.placements.write_text(json.dumps({"root": str(self.root), "files": self.items}))

    def scan(self):
        return city.coverage(self.root, self.placements, len(self.items), sum(f["bytes"] for f in self.items))

    def test_tree_order_group_isolation_and_same_size_mutation(self):
        with patch.object(city, "CHUNK", 13):
            first = self.scan()
        self.items.reverse()
        self.save_placement()
        self.assertEqual(first, self.scan())
        expected = hashlib.sha256(b"foreplay.ue_tree_sha256/1\0")
        for path in sorted(item["path"] for item in self.items):
            name = Path(path).relative_to(self.root).as_posix().encode()
            raw = Path(path).read_bytes()
            expected.update(len(name).to_bytes(4, "big") + name + len(raw).to_bytes(8, "big"))
            expected.update(hashlib.sha256(raw).digest())
        self.assertEqual(first["tree"]["sha256"], expected.hexdigest())
        (self.root / "Content/Private.ubulk").write_bytes(b"A" * 199 + b"B")
        second = self.scan()
        self.assertNotEqual(first["tree"]["sha256"], second["tree"]["sha256"])
        changed = [k for k in first["by_kind"] if first["by_kind"][k] != second["by_kind"][k]]
        self.assertEqual(changed, ["bulk_or_cache"])
        self.assertEqual(first["dependencies"], second["dependencies"])
        for leak in ("Private", "NotAnImport", "private code", "DummyClass", str(self.root)):
            self.assertNotIn(leak, json.dumps(first))

    def test_missing_and_symlinked_files(self):
        source = self.root / "Source/Private.cpp"
        outside = self.placements.parent / "outside"
        source.rename(outside)
        with self.assertRaisesRegex(ValueError, "Missing"):
            self.scan()
        source.symlink_to(outside)
        with self.assertRaisesRegex(ValueError, "symlinked"):
            self.scan()

    def test_observed_imports_mounts_cycles_and_reachability(self):
        report = self.scan()
        graph = report["dependencies"]
        self.assertEqual(graph["table_status"], {"tables_verified": 5})
        self.assertEqual(graph["package_imports"], {"local": 4, "engine_mount": 1})
        self.assertEqual(graph["local_edges_by_kind"]["maps"]["assets"], 1)
        self.assertEqual(graph["local_edges_by_kind"]["external_actors"]["maps"], 1)
        reach = graph["reachability"]
        self.assertEqual(reach["MassTraffic"]["direct_edges_to_seed_groups"]["Crowd"], 1)
        self.assertEqual(reach["Crowd"]["reachable"], reach["PCG"]["reachable"])
        self.assertEqual(reach["PCG"]["reachable"]["files"], 3)
        self.assertEqual(reach["WorldPartition"]["reachable"]["files"], 4)
        self.assertEqual(reach["RuleProcessor"]["reachable"]["files"], 1)
        self.assertEqual(graph["fanout"]["zero"], 1)
        self.assertEqual(sum(row["bytes"] for row in report["by_kind"].values()), report["tree"]["bytes"])

    def test_ambiguous_mount_and_partial_parse_stay_visible(self):
        duplicate = self.root / "Content/Second.umap"
        duplicate.write_bytes(b"bad")
        self.items.append({"path": str(duplicate), "bytes": 3})
        self.save_placement()
        graph = self.scan()["dependencies"]
        self.assertEqual(graph["ambiguous_names"], 1)
        self.assertEqual(graph["package_imports"]["ambiguous"], 1)
        self.assertEqual(graph["table_status"]["unreadable"], 1)
        self.assertEqual(graph["reachability"]["MassTraffic"]["reachable"]["files"], 1)

    def test_file_changed_mid_scan(self):
        original = city.read_leaf
        def read_then_mutate(path, expected):
            digest = original(path, expected)
            if path.suffix == ".ubulk":
                path.write_bytes(b"changed")
            return digest
        with patch.object(city, "read_leaf", side_effect=read_then_mutate):
            with self.assertRaisesRegex(ValueError, "changed"):
                self.scan()


if __name__ == "__main__":
    unittest.main()
