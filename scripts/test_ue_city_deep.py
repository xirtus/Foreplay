import json
import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import ue_city_deep as city
from ue_deep_uasset_scrape import UASSET_TAG
from verify_ue_city_deep import verify, unique_object


def synthetic_graph():
    """Construct a small UE5 package from scratch, including PCGNode and module imports."""
    data = bytearray(1024)
    struct.pack_into("<I7i", data, 0, UASSET_TAG, -8, 0, 522, 1009, 0, 0, len(data))
    # Empty folder, package flags, names, SoftObjectPaths, empty localization ID.
    names = ["Class", "Package", "/Script/CoreUObject", "/Script/CitySamplePCG",
             "PCGGraph", "PCGNode", "PrivateIdentifier", "/Script/MassTraffic", "PCGMeshSpawnerSettings"]
    struct.pack_into("<7i", data, 32, 0, 0, len(names), 160, 0, 0, 0)
    struct.pack_into("<7i", data, 60, 0, 0, 2, 672, 4, 512, 896)
    ptr = 160
    for name in names:
        raw = name.encode() + b"\x00"
        struct.pack_into("<i", data, ptr, len(raw))
        data[ptr + 4:ptr + 4 + len(raw)] = raw
        ptr += len(raw) + 8
    for idx, (kind, outer, item) in enumerate(((1, 0, 3), (0, -1, 4), (0, -1, 5), (1, 0, 7))):
        struct.pack_into("<7i", data, 512 + 40 * idx, 2, 0, kind, 0, outer, item, 0)
    struct.pack_into("<6i", data, 672, -2, 0, 0, 0, 6, 0)
    struct.pack_into("<6i", data, 784, -3, 0, 0, 1, 6, 0)
    return data


class DeepTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve() / "PrivateProject"
        self.content = self.root / "Content"
        self.content.mkdir(parents=True)
        self.descriptor = self.root / "PrivateProject.uproject"
        self.descriptor.write_text('{"Modules":[{"Name":"PrivateModule","Type":"Runtime"},]}')
        self.asset = self.content / "PrivateIdentifier.uasset"
        self.asset.write_bytes(synthetic_graph())

    def test_counts_and_no_payloads(self):
        world = self.content / "PrivateMap.umap"
        world.write_bytes(synthetic_graph())
        actor = self.content / "__ExternalActors__/PrivateMap/7/8/PrivateActor.uasset"
        actor.parent.mkdir(parents=True)
        actor.write_bytes(synthetic_graph())
        (self.root / "PrivateImplementation.cpp").write_text(
            'UCLASS() class PrivateSource {}; /* USTRUCT() */ // UFUNCTION()\n'
            'const char* S = "UPROPERTY()";')
        (self.root / "PrivateConfig.ini").write_text("[PrivateSection]\nkey=PrivateSecret\n")
        (self.root / "PrivateTexture.png").write_text("PrivatePixels")
        report = city.audit(self.root, expected_files=7)
        self.assertEqual(report["totals"]["errors"], 0)
        self.assertEqual(report["source_and_descriptors"]["reflection_macros"], {"UCLASS": 1})
        self.assertEqual(report["source_and_descriptors"]["descriptors"]["relaxed_json"], 1)
        self.assertEqual(report["packages"]["external_actors"]["typed_exports"]["PCGNode"], 1)
        self.assertEqual(report["pcg"]["counts"]["node_exports"], 3)
        self.assertEqual(report["systems"]["MassTraffic"]["co_imports"]["CitySamplePCG"], 3)
        self.assertEqual(report["file_categories"]["media"]["inventory_only"], 1)
        self.assertEqual(list(report["world_partitions_by_map_id"].values()),
                         [{"maps": 1, "external_actors": 1}])
        self.assertNotIn("Private", json.dumps(report))
        self.assertEqual(report, city.audit(self.root))

    def test_invalid_references_and_fallback(self):
        for offset, value, status in ((160, -999999, "summary_only"),
                                      (512, 110, "invalid_import"),
                                      (672, -999, "invalid_export"),
                                      (28, 4000, "invalid_summary"),
                                      (0, 0, "unreadable")):
            with self.subTest(status=status):
                data = synthetic_graph()
                struct.pack_into("<i", data, offset, value)
                self.asset.write_bytes(data)
                report = city.audit(self.root)
                self.assertEqual(report["totals"]["errors"], 1)
                self.assertEqual(report["packages"]["assets"]["status"], {status: 1})
                self.assertEqual(report["failures_by_file_id"]["package/" + status],
                                 [city.token("Content/PrivateIdentifier.uasset")])

    def test_descriptor_normalization_preserves_strings(self):
        data, normalized = city.parse_descriptor(b'{"uri":"https://host/,]", // note\n "v":[1, /*foo*/ ],}')
        self.assertTrue(normalized)
        self.assertEqual(data, {"uri": "https://host/,]", "v": [1]})
        self.descriptor.write_text('{invalid')
        self.assertEqual(city.audit(self.root)["file_categories"]["descriptor"]["errors"], 1)

    def test_placement_enforced(self):
        placements = self.root.parent / "placements.jsonl"
        sizes = [{"path": str(p), "bytes": p.stat().st_size} for p in city.project_files(self.root)]
        placements.write_text(json.dumps({"root": str(self.root), "files": sizes}))
        report = city.audit(self.root, placements)
        expected = sum(item["bytes"] for item in sizes)
        self.assertEqual(verify(report, 2, expected)["packages"], 1)
        with self.assertRaisesRegex(ValueError, "files"):
            verify(report, 3, expected)
        report["pcg"]["counts"]["node_exports"] += 1
        with self.assertRaisesRegex(ValueError, "PCG nodes"):
            verify(report, 2, expected)
        report["packages"]["assets"]["status"]["tables_verified"] = 0
        with self.assertRaisesRegex(ValueError, "table status"):
            verify(report, 2, expected)
        self.asset.write_bytes(b"bad")
        with self.assertRaisesRegex(ValueError, "size mismatch"):
            city.audit(self.root, placements)

    def test_report_rejects_payloads_and_disagreeing_indexes(self):
        placements = self.root.parent / "placements.jsonl"
        sizes = [{"path": str(p), "bytes": p.stat().st_size} for p in city.project_files(self.root)]
        placements.write_text(json.dumps({"root": str(self.root), "files": sizes}))
        baseline = json.dumps(city.audit(self.root, placements))
        expected = sum(item["bytes"] for item in sizes)
        for path, value in (
            (("source_and_descriptors", "source"), {"lines": "class Private {}"}),
            (("source_and_descriptors", "source"), {"lines": [1, 2, 3]}),
            (("packages", "assets", "classes", "PrivateSymbol"), 1),
            (("pcg", "payload"), "SGVsbG8="),
            (("systems", "CitySamplePCG", "co_imports", "MassTraffic"), 0),
            (("systems", "MassTraffic", "script_imports", "assets"), 0),
            (("file_categories", "package", "errors"), 1),
        ):
            with self.subTest(path=path):
                report = json.loads(baseline)
                row = report
                for key in path[:-1]:
                    row = row[key]
                row[path[-1]] = value
                with self.assertRaises(ValueError):
                    verify(report, 2, expected)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            json.loads('{"a": 0, "a": 1}', object_pairs_hook=unique_object)

    def test_mach_o_tools_unavailable_is_explicit(self):
        (self.root / "PrivateLibrary.dylib").write_bytes(b"Dummy")
        with patch.object(city, "native_output", side_effect=OSError):
            report = city.audit(self.root)
        self.assertEqual(report["totals"]["errors"], 1)
        self.assertIn("mach_o/architecture_unavailable", report["failures_by_file_id"])


if __name__ == "__main__":
    unittest.main()
