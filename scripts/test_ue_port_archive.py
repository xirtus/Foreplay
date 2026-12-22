import json
from pathlib import Path
import sqlite3
import struct
import tempfile
import unittest

from test_ue_city_deep import synthetic_graph
from ue_deep_uasset_scrape import UASSET_TAG
import ue_port_archive as a


def legacy(version):
    """Original fixture at UE4's localization and non-outer-import version cuts."""
    data = bytearray(1024)
    struct.pack_into("<I6i", data, 0, UASSET_TAG, -7, 864, version, 0, 0, len(data))
    names = ["/Script/CoreUObject", "Package", "/Game/Foo", "Class", "Object", "Blue"]
    struct.pack_into("<4i", data, 28, 0, 0, len(names), 160)
    base = 44 if version < 516 else 48
    stride = 28 if version < 520 else 36
    start = 512 + 2 * stride
    struct.pack_into("<7i", data, base, 0, 0, 1, start, 2, 512, start + 104)
    ptr = 160
    for name in names:
        encoded = name.encode() + b"\0"
        struct.pack_into("<i", data, ptr, len(encoded))
        data[ptr + 4:ptr + 4 + len(encoded)] = encoded
        ptr += 8 + len(encoded)
    struct.pack_into("<7i", data, 512, 0, 0, 1, 0, 0, 2, 0)
    struct.pack_into("<7i", data, 512+stride, 0, 0, 3, 0, -1, 4, 0)
    struct.pack_into("<6i", data, start, -2, 0, 0, 0, 5, 0)
    return data


class Archive(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.root = self.base / "source"
        self.content = self.root / "Content"
        self.content.mkdir(parents=True)
        self.folder = self.base / "report"
        self.db = self.folder / "index.sqlite"
        self.receipt = self.base / "receipt.json"

    def build(self):
        (self.content / "Foo.uasset").write_bytes(synthetic_graph() + b"do-not-retain-raw-art")
        (self.root / "Source.cpp").write_text("private source marker")
        (self.content / "B.uasset").write_bytes(legacy(514))
        return a.make(self.root, self.folder, self.receipt)

    def test_metadata_not_payload_and_replay_without_project(self):
        receipt = self.build()
        for marker in (b"do-not-retain-raw-art", b"private source marker"):
            self.assertNotIn(marker, self.db.read_bytes())
        self.root.rename(self.base / "offline")
        self.assertEqual(a.replay(self.db), json.loads(self.receipt.read_text()))
        self.assertEqual(receipt["package_status"], {"tables_verified": 2})
        self.assertEqual(receipt["package_imports"]["local"], 1)
        self.assertNotIn("PrivateIdentifier", self.receipt.read_text())
        self.assertEqual(self.db.stat().st_mode & 0o777, 0o600)

    def test_plugin_mount_comes_from_descriptor(self):
        (self.root / "Traffic.uplugin").write_text("{}")
        report = self.build()
        self.assertEqual(report["mounted_packages"], 2)
        with sqlite3.connect(self.db) as db:
            self.assertEqual(db.execute("SELECT package FROM files WHERE path='Content/B.uasset'").fetchone(),
                             ("/traffic/b",))
        db.close()

    def test_version_boundaries(self):
        path = self.content / "B.uasset"
        for version in (513, 514, 515, 516, 518, 519, 520, 522):
            path.write_bytes(legacy(version))
            status, p = a.read_package(path, path.stat().st_size)
            self.assertEqual(status, "tables_verified", version)
            self.assertEqual(p["imports"][1], ("/Script/CoreUObject", "Class", -1, "Object"))
            self.assertEqual(p["exports"][0], (-2, 0, 0, "Blue"))

    def test_verified_tables_distinct_from_candidates(self):
        p = {"imports": [("a", "Package", 0, "/Game/A"), ("b", "Package", 0, "/Script/PCG")],
             "exports": [], "names": ["/Game/A.A", "/Game/B", "/Game/b", "/Game/B.B"]}
        edges, types = a.relations(1, p, {"/game/a": 0, "/game/b": 2}, a.Counter())
        self.assertEqual(edges, [(1, 0, "import"), (1, 2, "name_candidate")])
        self.assertEqual(types, [(1, "script", "PCG", 1)])

    def test_missing_or_corrupt_records_fail_replay(self):
        self.build()
        with sqlite3.connect(self.db) as db:
            db.execute("DELETE FROM edges")
        db.close()
        with self.assertRaisesRegex(ValueError, "Edge set"):
            a.replay(self.db)
        blob, digest = a.encode({"hello": "world"}, a.zstd.ZstdCompressor())
        for bad, checksum in ((blob[:-1], digest), (blob+blob, digest), (blob, bytes(32))):
            with self.assertRaises(ValueError):
                a.decode(bad, checksum)

    def test_never_confuses_unreadable_with_success(self):
        (self.content / "bad.uasset").write_bytes(b"incomplete")
        report = self.build()
        self.assertEqual(report["package_status"], {"tables_verified": 2, "unreadable": 1})
        with self.assertRaisesRegex(ValueError, "must be new"):
            self.build()

    def test_launcher_rejects_incomplete_and_checks_exact_set(self):
        path = self.content / "game.uasset"
        manifest = self.base / "placements.jsonl"
        manifest.write_text(json.dumps({"root": str(self.root.resolve()), "files": [
            {"path": str(path.resolve()), "bytes": len(legacy(514))}
        ]})+"\n")
        with self.assertRaisesRegex(ValueError, "Missing"):
            a.make(self.root, self.folder, self.receipt, placements=manifest)
        path.write_bytes(legacy(514))
        result = a.make(self.root, self.folder, self.receipt, placements=manifest)
        self.assertEqual(result["tree"]["files"], 1)

    def test_guards_and_manifest_mismatches(self):
        (self.root / "source").symlink_to(self.content, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "Symlink"):
            self.build()
        with self.assertRaisesRegex(ValueError, "read-only"):
            a.make(self.root, self.root / "out", self.receipt)
        with self.assertRaisesRegex(ValueError, "Source tree"):
            a.matches({"tree": {"files": 2}}, {"tree": {"files": 3}})


if __name__ == "__main__":
    unittest.main()
