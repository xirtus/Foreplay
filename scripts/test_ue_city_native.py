"""Synthetic Mach-O headers and reports. No installed project or executable data."""
import hashlib
import struct
import tempfile
import unittest
from pathlib import Path

from ue_city_coverage import tree
from verify_ue_city_native import ARM64, FAT, X86_64, slices, verify_native


def member(cpu):
    # A segment and two string commands with short placeholder install names.
    commands = struct.pack("<II64x", 0x19, 72)
    for kind in (0xD, 0xC):
        commands += struct.pack("<6I8s", kind, 32, 24, 0, 0, 0, b"test")
    return struct.pack("<8I", 0xFEEDFACF, cpu, 0, 6, 3, len(commands), 0, 0) + commands


def universal():
    a, b = member(ARM64), member(X86_64)
    return struct.pack(">12I", FAT, 2, ARM64, 0, 48, len(a), 0,
                       X86_64, 0, 48 + len(a), len(b), 0) + a + b


class NativeTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.sizes, records, self.rows, self.libs = {}, [], [], {}
        for i, data in enumerate([member(ARM64), universal(), universal()]):
            name = f"{i}.dylib"
            path = self.root / name
            path.write_bytes(data)
            self.sizes[path] = len(data)
            digest = hashlib.sha256(data)
            records.append((name.encode(), len(data), digest.digest()))
            arches = ["arm64"] if i == 0 else ["x86_64", "arm64"]
            self.rows.append(dict(file=name, sha256=digest.hexdigest(), evidence=f"ev_{i:064x}",
                                  architectures=arches, architectures_complete=True,
                                  selected_architecture="arm64", segments=1, commands=3,
                                  dependencies_excluding_id=1))
            ident = hashlib.sha256(name.encode()).hexdigest()[:20]
            self.libs[ident] = dict(sha256=digest.hexdigest(),
                                    slices={k: {"linked_images_including_self": 2} for k in arches})
        self.native = dict(schema="foreplay.city_macho_inventory/1", files=3, uniqueFiles=2,
                           slices=5, libraries=self.rows)
        by_kind = tree(records, range(len(records)))
        self.deep = dict(mach_o=self.libs, file_categories={"mach_o": dict(files=3, inspected=3,
                                                                          bytes=by_kind["bytes"])})
        self.coverage = dict(schema="foreplay.ue_city_coverage/1", by_kind={"mach_o": by_kind})

    def check(self):
        return verify_native(self.root, self.sizes, self.native, self.deep, self.coverage)

    def test_repeated_bytes_at_distinct_placements(self):
        self.rows.reverse()
        result = self.check()
        self.assertEqual(result["architectures"], {"arm64": 3, "x86_64": 2})
        self.assertEqual(result["unique_sha256"], 2)

    def test_report_disagreements(self):
        deep_record = next(iter(self.libs.values()))
        for row, key, wrong in [
            (self.rows[1], "file", self.rows[2]["file"]),
            (self.rows[2], "evidence", self.rows[1]["evidence"]),
            (self.rows[1], "architectures", ["arm64", "arm64"]),
            (self.rows[1], "architectures_complete", False),
            (self.rows[0], "selected_architecture", "x86_64"),
            (self.rows[1], "commands", 5),
            (self.rows[1], "sha256", "0" * 64),
            (self.native, "slices", 4),
            (self.native, "uniqueFiles", 3),
            (self.native, "libraries", self.rows[:-1]),
            (deep_record, "sha256", "f" * 64),
            (deep_record, "slices", {}),
            (deep_record["slices"]["arm64"], "linked_images_including_self", 1),
            (self.deep["file_categories"]["mach_o"], "bytes", 1),
            (self.coverage["by_kind"]["mach_o"], "sha256", "0" * 64),
        ]:
            with self.subTest(key=key):
                old, row[key] = row[key], wrong
                with self.assertRaises(ValueError):
                    self.check()
                row[key] = old

    def test_size_same_size_mutation_and_symlink(self):
        path = self.root / "1.dylib"
        path.write_bytes(universal()[:-1])
        with self.assertRaisesRegex(ValueError, "size"):
            self.check()
        path.write_bytes(universal()[:-1] + b"!")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            self.check()
        target = self.root / "target"
        path.rename(target)
        path.symlink_to(target)
        with self.assertRaisesRegex(ValueError, "type"):
            self.check()

    def test_malformed_architecture_table_or_command(self):
        for offset, fmt, value in [(28, ">I", ARM64), (36, ">I", 48), (52, "<I", X86_64),
                                    (48 + 36, "<I", 0), (48 + 20, "<I", 999)]:
            data = bytearray(universal())
            struct.pack_into(fmt, data, offset, value)
            with self.subTest(offset=offset), self.assertRaises(ValueError):
                slices(data)


if __name__ == "__main__":
    unittest.main()
