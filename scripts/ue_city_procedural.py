#!/usr/bin/env python3
"""Static City Sample point schemas and operator relationships. No scene execution.

Usage: python3 -B scripts/ue_city_procedural.py PROJECT
       python3 -B scripts/ue_city_procedural.py --verify
Requires an existing private, verified ue_city_code_index.py archive index.
Only metadata crosses the reader boundary. Never extract individual files.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import struct
import zipfile
import zlib

from ue_city_code_index import ARCHIVE, MIB, OUT, RECEIPT, atomic, check, open_read, verify

LOCAL = OUT / "procedural.json"
PUBLIC = RECEIPT.with_name("procedural-index.json")
DATA = 1 << 63
LIMIT = 16 * MIB
POD = {5: ("uint32_t", 4), 6: ("int32_t", 4), 7: ("uint64_t", 8),
       10: ("float32_t", 4), 11: ("float64_t", 8), 12: ("string", 0)}


def identifier(raw):
    check(re.fullmatch(rb"[.a-zA-Z_][\w.:/-]{0,191}", raw), "Invalid identifier")
    return raw.decode("ascii")


class Ogawa:
    """Read the single-sample point layout seen here. Reject other storage variants."""
    def __init__(self, raw):
        self.raw = memoryview(raw)
        check(raw[:8] == b"Ogawa\xff\0\1", "Unsupported Ogawa header")
        self.root = self.group(self.word(8))
        check(len(self.root) == 6, "Unexpected archive root")
        meta = self.record(self.root[5])
        self.dictionary = [{}]
        while meta:
            n = meta[0]
            check(0 < n < len(meta), "Truncated metadata dictionary")
            fields = bytes(meta[1:n+1]).decode("utf-8").split(";")
            self.dictionary.append(dict(field.split("=", 1) for field in fields if "=" in field))
            meta = meta[n+1:]

    def word(self, offset):
        check(0 <= offset <= len(self.raw)-8, "Invalid Ogawa offset")
        return struct.unpack_from("<Q", self.raw, offset)[0]

    def group(self, offset):
        check(16 <= offset < DATA, "Expected nonempty group")
        n = self.word(offset)
        check(0 < n <= 1024 and offset+8+8*n <= len(self.raw), "Group overrun")
        return struct.unpack_from(f"<{n}Q", self.raw, offset+8)

    def record(self, token):
        check(token & DATA, "Expected data token")
        offset = token ^ DATA
        if not offset:
            return self.raw[:0]
        size = self.word(offset)
        check(offset >= 16 and offset+8+size <= len(self.raw), "Record overrun")
        return self.raw[offset+8:offset+8+size]

    def properties(self, group):
        children = self.group(group)
        raw = self.record(children[-1])
        check(len(raw) <= MIB, "Large property directory")
        result = {}
        for child in children[:-1]:
            check(len(raw) >= 5, "Truncated property")
            flags = int.from_bytes(raw[:4], "little")
            shape = flags & 3
            index = flags >> 20
            check(index < len(self.dictionary) and not flags & 12, "Unknown property metadata")
            # This exporter writes a short single-sample count and time index.
            if shape:
                check(len(raw) >= 7 and bytes(raw[4:6]) == b"\1\1", "Unsupported sample layout")
            start = 7 if shape else 5
            end = start + raw[start-1]
            check(end <= len(raw), "Truncated name")
            name = identifier(bytes(raw[start:end]))
            check(name not in result, "Duplicate property")
            result[name] = (child, flags, self.dictionary[index])
            raw = raw[end:]
        check(not raw, "Trailing property data")
        return result

    def array_count(self, row):
        offset, flags, _ = row
        pod = (flags >> 4) & 15
        extent = (flags >> 12) & 255
        check(flags & 3 == 2 and pod in POD and extent > 0, "Unsupported array")
        size = POD[pod][1] * extent
        parts = self.group(offset)
        check(len(parts) == 2, "Unexpected sample count")
        if pod == 12:
            dim = self.record(parts[1])
            check(len(dim) == 8 and len(self.record(parts[0])) >= 16, "String dimensions")
            return int.from_bytes(dim, "little")
        check(not self.record(parts[1]), "Unexpected dimensions")
        # Fixed-width Ogawa data records start with a 16-byte sample digest.
        n = len(self.record(parts[0])) - 16
        check(size and n >= 0 and n % size == 0, "Malformed array size")
        return n // size

    def schema(self):
        # Top object, transform child, points child, compound properties.
        obj = self.root[2]
        for _ in range(2):
            children = self.group(obj)
            check(len(children) == 3, "Unexpected object hierarchy")
            obj = children[1]
        properties = self.properties(self.group(obj)[0])
        geom, _, meta = properties[".geom"]
        check(meta.get("schema") == "AbcGeom_Points_v1", "Not points")
        fields = self.properties(geom)
        n = self.array_count(fields["P"])
        check(n == self.array_count(fields[".pointIds"]), "Position/ID mismatch")
        attrs = {}
        for name, row in self.properties(fields[".arbGeomParams"][0]).items():
            child, flags, meta = row
            extent = int(meta["podExtent"]) * int(meta["arrayExtent"])
            pod = meta["podName"]
            check(meta.get("isGeomParam") == "true" and extent > 0, "Invalid attribute")
            indexed = flags & 3 == 0
            if indexed:
                parts = self.properties(child)
                check(set(parts) == {".vals", ".indices"}, "Unknown dictionary layout")
                check(self.array_count(parts[".indices"]) == n, "Incorrect index count")
                flags = parts[".vals"][1]
            else:
                check(self.array_count(row) == n*int(meta["arrayExtent"]), "Attribute length mismatch")
            check(POD[(flags >> 4) & 15][0] == pod, "POD mismatch")
            attrs[name] = {"type": pod, "components": extent, "indexed": indexed}
        return {"points": n, "attributes": attrs}


def sections(raw):
    """INDX uses a big-endian directory and relative offsets after its last entry."""
    check(raw[:4] == b"INDX" and len(raw) >= 16, "Invalid section header")
    n = int.from_bytes(raw[12:16], "big")
    check(0 < n <= 4096, "Section count")
    pos = 16
    table = {}
    for _ in range(n):
        size = int.from_bytes(raw[pos:pos+4], "big")
        pos += 4
        check(0 < size <= 4096 and pos+size+12 <= len(raw), "Section name overrun")
        name = raw[pos:pos+size].decode("utf-8")
        pos += size
        offset, length = struct.unpack_from(">II", raw, pos)
        pos += 12
        check(name not in table, "Duplicate section")
        table[name] = (offset, length)
    for name, (offset, length) in table.items():
        check(pos+offset+length <= len(raw), "Truncated section")
        yield name, raw[pos+offset:pos+offset+length]


def contents(raw):
    stream = zlib.decompressobj(31)
    data = stream.decompress(raw, LIMIT+1)
    check(len(data) <= LIMIT and stream.eof and not stream.unused_data, "Gzip limit or malformed stream")
    check(int.from_bytes(data[:4], "little") == len(data)-4, "Content length mismatch")
    return data[4:]


def cpio(raw):
    """Read old ASCII CPIO metadata only, never create filesystem entries."""
    pos = 0
    for _ in range(100000):
        header = raw[pos:pos+76]
        check(len(header) == 76 and header[:6] == b"070707", "Invalid CPIO header")
        n, size = int(header[59:65], 8), int(header[65:76], 8)
        pos += 76
        check(1 <= n <= 4096 and 0 <= size <= LIMIT and pos+n+size <= len(raw)
              and raw[pos+n-1] == 0, "CPIO range")
        name = raw[pos:pos+n-1]
        pos += n
        if name == b"TRAILER!!!":
            check(pos == len(raw) and size == 0, "Trailing CPIO bytes")
            return
        if name.endswith((b".def", b".init")):
            yield name, raw[pos:pos+size]
        pos += size
    raise ValueError("Missing CPIO trailer")


def graph(raw):
    """Collapse local connections into operator-type pairs. Omit user labels and expressions."""
    types = {}
    ports = []
    for filename, content in cpio(raw):
        node, suffix = filename.rsplit(b".", 1)
        if suffix == b"init":
            match = re.search(rb"(?m)^type\s*=\s*([\w:./-]+)", content)
            check(match and node not in types, "Missing or repeated type")
            types[node] = identifier(match[1])
        else:
            for match in re.finditer(rb"(?m)^inputs\n\{\n([^}]*)\}", content):
                for line in match[1].splitlines():
                    parts = line.split()
                    check(len(parts) == 4, "Unsupported port")
                    ports.append((node, parts[1], int(parts[0]), int(parts[2])))
    pairs = Counter()
    unmatched = Counter()
    for node, source, dest_pin, src_pin in ports:
        parent = node.rpartition(b"/")[0]
        key = parent+b"/"+source if parent else source
        if node in types and key in types:
            pairs[types[key], types[node], src_pin, dest_pin] += 1
        else:
            if source == b'""':
                unmatched["empty"] += 1
            elif source.startswith(b"("):
                unmatched["indirect"] += 1
            else:
                unmatched["unresolved"] += 1
    return {"operators": Counter(types.values()), "input_records": len(ports),
            "unmatched": unmatched, "relations": [[*k, n] for k,n in sorted(pairs.items())]}


def library(raw):
    result = {}
    for name, data in sections(raw):
        if not data.startswith(b"INDX"):
            continue
        check(len(name) <= 256 and name.isprintable(), "Unexpected library label")
        parts = dict(sections(data))
        dialog = parts.get("DialogScript", b"")
        # Direct parameter declarations only. Never retain defaults, menu values or callbacks.
        params = re.findall(rb'(?m)^\s*parm\s*\{\s*name\s+"([\w#]+)"\s+label[^\n]*\n\s*type\s+(\w+)',dialog)
        record = {"parameters": [[n.decode("ascii"), k.decode("ascii")] for n,k in params],
                  "parameter_blocks": len(re.findall(rb"(?m)^\s*parm\s*\{",dialog))}
        if "Contents.gz" in parts:
            record["graph"] = graph(contents(parts["Contents.gz"]))
        result[name] = record
    return result


def inspect(root, db):
    members = dict(db.execute("SELECT path,sha256 FROM members WHERE kind IN "
                              "('houdini_scene','houdini_asset','point_cache')"))
    result = {"libraries": {}, "scenes": {}, "clouds": {}}
    with open_read(root / ARCHIVE) as f, zipfile.ZipFile(f) as archive:
        for name, digest in members.items():
            info = archive.getinfo(name)
            check(info.file_size <= 64*MIB and info.compress_type in (0, 8), "Member size or compression")
            payload = archive.read(info)
            check(hashlib.sha256(payload).hexdigest() == digest, "Member differs from inventory")
            ext = Path(name).suffix.lower()
            category, reader = {".hda": ("libraries", library), ".hip": ("scenes", graph),
                                ".pbc": ("clouds", lambda b: Ogawa(b).schema())}[ext]
            result[category][name] = reader(payload)
    return result


def graph_summary(graphs):
    totals = Counter()
    for g in graphs:
        totals["graphs"] += 1
        totals["nodes"] += sum(g["operators"].values())
        totals["input_records"] += g["input_records"]
        totals.update(g["unmatched"])
        direct = sum(pair[-1] for pair in g["relations"])
        check(g["input_records"] == direct + sum(g["unmatched"].values()), "Input coverage")
        totals["direct_local_connections"] += direct
    return totals


def summary(data):
    libs, scenes, clouds = (data[k] for k in ("libraries", "scenes", "clouds"))
    check((len(libs), len(scenes), len(clouds)) == (9, 2, 29), "Incomplete source set")
    report = {"schema": "foreplay.city_procedural/1", "scenes": graph_summary(scenes.values()),
              "method": "Static INDX and CPIO metadata, local input references, Ogawa point and ID array sizes. "
                        "No parameter values, coordinates, code bodies or geometry. Counts include sample subsets."}
    for tag, labs in (("project_libraries", False), ("labs_library", True)):
        records = [rec for k, lib in libs.items() if k.endswith("SideFX_Labs.hda") == labs
                   for rec in lib.values()]
        counts = graph_summary(r["graph"] for r in records if "graph" in r)
        counts["definitions"] = len(records)
        counts["parameter_blocks"] = sum(r["parameter_blocks"] for r in records)
        counts["named_typed_parameters"] = sum(len(r["parameters"]) for r in records)
        report[tag] = counts
    for tag, samples in (("point_caches", False), ("sample_point_caches", True)):
        rows = [v for k, v in clouds.items() if ("/sample/" in k) == samples]
        report[tag] = {"files": len(rows), "point_records": sum(r["points"] for r in rows),
                       "attribute_columns": sum(len(r["attributes"]) for r in rows),
                       "column_types": Counter(a["type"] for r in rows for a in r["attributes"].values()),
                       "indexed_columns": sum(a["indexed"] for r in rows for a in r["attributes"].values())}
    return report


def receipt(raw):
    return {**summary(json.loads(raw)), "private_sha256": hashlib.sha256(raw).hexdigest()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("root", type=Path, nargs="?")
    mode.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    db, _ = verify(OUT, RECEIPT)
    if args.root:
        check(not LOCAL.exists() and not PUBLIC.exists(), "Existing procedural report")
        raw = json.dumps(inspect(args.root.absolute(), db), sort_keys=True, separators=(",", ":")).encode()
        report = receipt(raw)
        atomic(LOCAL, raw, 0o600)
        atomic(PUBLIC, (json.dumps(report, sort_keys=True, indent=2)+"\n").encode(), 0o644)
    db.close()
    with open_read(LOCAL) as f:
        report = receipt(f.read())
    with open_read(PUBLIC) as f:
        check(json.load(f) == report, "Procedural index or receipt mismatch")
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
