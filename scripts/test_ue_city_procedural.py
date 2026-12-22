import gzip
import json
import struct
import unittest

import ue_city_procedural as proc


def cpio(items):
    out = bytearray()
    for name, data in [*items, ("TRAILER!!!", b"")]:
        out.extend(b"070707"+b"0"*53+f"{len(name)+1:06o}{len(data):011o}".encode())
        out.extend(name.encode()+b"\0"+data)
    return bytes(out)


def directory(name, data):
    return (b"INDX"+bytes(8)+struct.pack(">II", 1, len(name))+name
            +struct.pack(">III", 0, len(data), 0)+data)


def point_archive(n, ids):
    buf = bytearray(b"Ogawa\xff\0\1"+bytes(8))

    def record(payload):
        at = len(buf)
        buf.extend(struct.pack("<Q", len(payload))+payload)
        return at | proc.DATA

    def group(*refs):
        offset = len(buf)
        buf.extend(struct.pack(f"<{len(refs)+1}Q", len(refs), *refs))
        return offset

    def fixed(size):
        return group(record(bytes(16+size)), proc.DATA)

    def compound(*fields):
        names = b""
        for name, flags, _ in fields:
            names += struct.pack("<I", flags)+(b"\1\1" if flags & 3 else b"")
            names += bytes([len(name)])+name
        return group(*(ref for _, _, ref in fields), record(names))

    attrs = compound((b"index", 0x201d62, fixed(n*4)))
    geom = compound((b"P", 0x39a2, fixed(n*12)), (b".pointIds", 0x1d72, fixed(ids*8)),
                    (b".arbGeomParams", 0, attrs))
    props = compound((b".geom", 0x100000, geom))
    obj = group(props, proc.DATA)
    for _ in range(2):
        obj = group(0, obj, proc.DATA)
    meta = (b"schema=AbcGeom_Points_v1", b"podName=int32_t;isGeomParam=true;podExtent=1;arrayExtent=1")
    root = group(proc.DATA, proc.DATA, obj, proc.DATA, proc.DATA, record(
        b"".join(bytes([len(m)])+m for m in meta)))
    struct.pack_into("<Q", buf, 8, root)
    return bytes(buf)


class MetadataTests(unittest.TestCase):
    def test_schema_and_inconsistent_array_lengths(self):
        cloud = proc.Ogawa(point_archive(3, 3)).schema()
        self.assertEqual(cloud["points"], 3)
        self.assertEqual(cloud["attributes"]["index"]["type"], "int32_t")
        with self.assertRaisesRegex(ValueError, "Position/ID"):
            proc.Ogawa(point_archive(2, 3)).schema()
        with self.assertRaises(ValueError):
            proc.Ogawa(point_archive(3, 3)[:-1])

    def test_direct_and_indirect_connections_exclude_payloads(self):
        data = cpio([("net/secret.init", b"type = branch\n"),
                     ("net/b.init", b"type = collect\n"),
                     ("net/b.def", b'inputs\n{\n0 secret 1 0\n1 (0) 1 0\n2 "" 1 0\n}\n'),
                     ("net/b.parm", b"private-code")])
        content = gzip.compress(struct.pack("<I", len(data))+data)
        library = proc.library(directory(b"operator", directory(b"Contents.gz", content)))
        g = library["operator"]["graph"]
        self.assertEqual(g["relations"], [["branch", "collect", 1, 0, 1]])
        self.assertEqual(g["unmatched"], {"indirect": 1, "empty": 1})
        self.assertEqual(proc.graph_summary([g])["nodes"], 2)
        self.assertNotIn("private-code", json.dumps(g))
        self.assertNotIn("secret", json.dumps(g))

    def test_malformed_directories_and_length(self):
        for blob in (b"INDX", directory(b"x", b"data")[:-1]):
            with self.assertRaises(ValueError):
                list(proc.sections(blob))
        with self.assertRaises(ValueError):
            proc.contents(gzip.compress(b"\0"*8))
        with self.assertRaises(ValueError):
            list(proc.cpio(cpio([])[:-1]))


if __name__ == "__main__":
    unittest.main()
