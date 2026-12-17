import io
import json
from pathlib import Path
import sqlite3
import stat
import tempfile
import unittest
from unittest.mock import patch
import zipfile
import zlib
import hashlib

import ue_city_code_index as index


def make_zip(entries):
    target = io.BytesIO()
    with zipfile.ZipFile(target, "w") as archive:
        for name, data in entries:
            archive.writestr(name, data)
    return target.getvalue()


class IndexTests(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)

    def test_export_and_lookup(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp).resolve()
            root = base / "mock"
            root.mkdir()
            files = {
                "Private.Build.cs": b'PrivateDependencyModuleNames.AddRange(new[] {"Helper"});',
                "Private.cpp": b'// Fake();\n#include "Private.h"\nvoid APrivate::Run() { Notify(); }',
                "Private.h": (b'/*\n Missing(); */\nUCLASS()\nclass PRIVATE_API APrivate : public AActor {\n'
                              b'UPROPERTY() float Delta;\nvoid Run();\n};'),
                "Private.ini": b'[/Script/Private]\n+Option=secret-value\n',
                "Private.uplugin": b'{"Modules":[{"Name":"Private"},]}',
                "Private.ush": b'float Sample(float u){return u;}',
                "Private.uasset": b"excluded",
                index.ARCHIVE: make_zip([("stuff/", b""), ("stuff/model.fbx", b"mock-payload"),
                                         ("stuff/entry.py", b"def task(): pass")]),
            }
            for name, data in files.items():
                (root/name).write_bytes(data)
            totals = (len(files),sum(map(len,files.values())))
            index.index_project(self.db,root,totals)
            out = base / "private"
            receipt = base / "receipt.json"
            index.publish(self.db,out,receipt)
            db,report = index.verify(out,receipt)
            self.addCleanup(db.close)
            self.assertEqual((out/"reference.sqlite3").stat().st_mode & 0o777,0o600)
            self.assertEqual(out.stat().st_mode & 0o777,0o700)
            self.assertNotIn("Private",json.dumps(report))
            self.assertNotIn(b"secret-value",db.serialize())
            self.assertNotIn(b"mock-payload",db.serialize())
            self.assertEqual(report["zip"]["entries"],3)
            self.assertEqual(report["placement"]["packages_excluded"],1)
            self.assertEqual(db.execute("SELECT crc32,sha256 FROM members WHERE kind='mesh'").fetchone(),
                             (f"{zlib.crc32(b'mock-payload'):08x}",hashlib.sha256(b"mock-payload").hexdigest()))
            rows = set(db.execute("SELECT kind,name,line FROM lookup"))
            for row in [("definition","Run",3), ("definition","Sample",1),("call_reference","Notify",3),
                        ("class","APrivate",4),("inherits","AActor",4),("declaration","Run",6),
                        ("property","Option",2),("include","Private.h",2),("python_def","task",1),
                        ("module_reference","Helper",1),("macro","UCLASS",3),("reflected_field","Delta",5)]:
                self.assertIn(row,rows)
            self.assertFalse(any(name in ("Fake","Missing") for _,name,_ in rows))
            receipt.write_text("{}")
            with self.assertRaises(ValueError):
                index.verify(out,receipt)

    def test_archive_rejects_unsafe_entries_and_corruption(self):
        self.db.executescript(index.SCHEMA)
        link = zipfile.ZipInfo("link")
        link.external_attr = (stat.S_IFLNK | 0o777) << 16
        for entries in [[("../x",b"")],[("/x",b"")],[(link,b"x")],[("a",b""),("A",b"")]]:
            with self.assertRaises(ValueError):
                index.zip_inventory(self.db,io.BytesIO(make_zip(entries)))
        raw = make_zip([("a",b"test-payload")])
        with patch.object(index,"MAX_MEMBER",1), self.assertRaises(ValueError):
            index.zip_inventory(self.db,io.BytesIO(raw))
        with self.assertRaises(zipfile.BadZipFile):
            index.zip_inventory(self.db,io.BytesIO(raw.replace(b"test-payload",b"fake-payload")))

    def test_other_project_cli_without_archive(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(index, "ROOT", Path(tmp).resolve()):
            root = index.ROOT / "fixture"
            root.mkdir()
            (root/"Game.uproject").write_text('{"Modules":[{"Name":"Play"}]}')
            (root/"Entry.h").write_text("class UTeamService {};")
            size = sum(p.stat().st_size for p in root.iterdir())
            options = ["--key", "sample-lab"]
            with self.assertRaises(ValueError):
                index.main([*options, "--expected-files", "2", "--expected-bytes", "1", str(root)])
            with patch("builtins.print") as printer:
                index.main([*options, "--expected-files", "2", "--expected-bytes", str(size), str(root)])
                index.main([*options, "--verify"])
                report = json.loads(printer.call_args.args[0])
                self.assertEqual(report["key"], "sample-lab")
                self.assertTrue(report["placement"]["expected_totals_checked"])
                self.assertNotIn("zip", report)
                index.main([*options, "--find", "UTeamService", "--kind", "class"])
                self.assertIn("Entry.h:1",printer.call_args.args[0])
                with self.assertRaises(ValueError):
                    index.main([*options, str(root)])
            for key in ["../bad", "x/y", "", "city-sample"]:
                with self.assertRaises(ValueError):
                    index.locations(key)

    def test_symlinks_and_missing_placements(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            with self.assertRaises(ValueError):
                index.index_project(self.db,root,(1,0))
            (root/"cycle").symlink_to(root)
            with self.assertRaises(ValueError):
                list(index.entries(root))
            with self.assertRaises(ValueError):
                index.safe_path(root/"cycle"/"file")


if __name__=="__main__":
    unittest.main()
