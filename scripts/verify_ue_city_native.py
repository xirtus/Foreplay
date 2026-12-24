#!/usr/bin/env python3
"""Check placed Mac dylibs against the archived native, deep and coverage reports.

Reads only placement metadata and the placed dylibs. No library is loaded.
"""

import argparse
import hashlib
import json
import os
import re
import stat
import struct
from collections import Counter
from pathlib import Path

from ue_city_coverage import fingerprint, tree
from ue_city_inventory import placed_files
from verify_ue_city_deep import require, unique_object, verify as verify_deep

# Mach-O constants for the 64-bit Mac editor build. Refuse unknown formats.
ARM64, X86_64 = 0x0100000C, 0x01000007
FAT, FAT64 = 0xCAFEBABE, 0xCAFEBABF
LOAD_DYLIBS = {0xC, 0x80000018, 0x8000001F, 0x20, 0x80000023}


def slices(data):
    """Validate each member independently, including the outer architecture table."""
    magic, count = struct.unpack_from(">II", data)
    members = [(0, len(data), None)]
    if magic in (FAT, FAT64):
        fmt = struct.Struct(">IIIII" if magic == FAT else ">IIQQII")
        end = 8 + count * fmt.size
        require(0 < count <= 3 and end <= len(data), "universal table")
        members = []
        for i in range(count):
            cpu, sub, offset, size, *_ = fmt.unpack_from(data, 8 + i * fmt.size)
            require(offset >= end and offset + size <= len(data), "member extent")
            members.append((offset, size, (cpu, sub)))
    result = {}
    previous = 0
    for start, size, advertised in sorted(members):
        require(start >= previous and size >= 32, "truncated or overlapping slice")
        previous = start + size
        magic, cpu, sub, kind, commands, length = struct.unpack_from("<6I", data, start)
        require(magic == 0xFEEDFACF and kind == 6 and cpu in (ARM64, X86_64), "Mac dylib header")
        require(advertised is None or advertised == (cpu, sub), "inner architecture mismatch")
        name = "x86_64" if cpu == X86_64 else ("arm64e" if sub & 0xFFFFFF == 2 else "arm64")
        require(name not in result, "duplicate architecture")
        pos = start + 32
        limit = pos + length
        require(limit <= previous and commands <= length // 8, "command area")
        ids = dependencies = segments = 0
        for _ in range(commands):
            require(pos + 8 <= limit, "missing command")
            code, width = struct.unpack_from("<II", data, pos)
            require(width >= 8 and width % 8 == 0 and pos + width <= limit, "invalid command size")
            segments += code == 0x19
            dependencies += code in LOAD_DYLIBS
            ids += code == 0xD
            pos += width
        require(pos == limit and ids == 1 and segments > 0, "command accounting")
        result[name] = {"segments": segments, "commands": commands, "dependencies_excluding_id": dependencies}
    return result


def verify_native(root, sizes, native, deep, coverage):
    require(native["schema"] == "foreplay.city_macho_inventory/1" and
            coverage["schema"] == "foreplay.ue_city_coverage/1", "report versions")
    require(not root.is_symlink() and root.is_absolute(), "project root")
    root = root.resolve()
    placed = {}
    for path, size in sizes.items():
        if path.suffix.lower() != ".dylib":
            continue
        rel = path.relative_to(root)
        require(".." not in rel.parts and type(size) is int and size > 0, "placement entry")
        placed[rel.as_posix()] = size

    rows = native["libraries"]
    require(isinstance(rows, list) and placed and type(native["files"]) is int and
            len(rows) == native["files"] == len(placed) == len(deep["mach_o"]), "library totals")
    require({row["file"] for row in rows} == placed.keys(), "missing or repeated native file")
    evidence = {row["evidence"] for row in rows}
    require(len(evidence) == len(rows) and all(re.fullmatch(r"ev_[0-9a-f]{64}", k) for k in evidence),
            "missing or repeated native evidence")
    architectures = Counter()
    leaves = []
    file_ids = set()
    for row in rows:
        name = row["file"]
        key = hashlib.sha256(name.encode()).hexdigest()[:20]
        require(key in deep["mach_o"] and key not in file_ids, "deep file IDs")
        file_ids.add(key)
        archived = deep["mach_o"][key]
        path = root / name
        info = path.lstat()
        require(path.resolve() == path and stat.S_ISREG(info.st_mode) and info.st_size == placed[name],
                key + " placement size or type")
        with path.open("rb") as stream:
            data = stream.read()
            require(fingerprint(info) == fingerprint(os.fstat(stream.fileno())) ==
                    fingerprint(path.lstat()) and len(data) == info.st_size, key + " changed during read")
        digest = hashlib.sha256(data)
        require(digest.hexdigest() == row["sha256"] == archived["sha256"], key + " SHA-256")
        leaves.append((name.encode(), len(data), digest.digest()))
        observed = slices(data)
        del data
        require(row["architectures_complete"] is True and isinstance(row["architectures"], list) and
                len(row["architectures"]) == len(observed) and
                set(row["architectures"]) == observed.keys() == archived["slices"].keys(),
                key + " architecture list")
        architectures.update(observed.keys())
        for arch, metrics in observed.items():
            require(metrics["dependencies_excluding_id"] + 1 ==
                    archived["slices"][arch]["linked_images_including_self"], key + " linked images")
        selected = row["selected_architecture"]
        require(selected in observed and all(type(row[k]) is int and row[k] == value
                for k, value in observed[selected].items()), key + " native load commands")

    leaves.sort()
    category = tree(leaves, range(len(leaves)))
    bucket = deep["file_categories"]["mach_o"]
    require(category == coverage["by_kind"]["mach_o"] and
            bucket["inspected"] == bucket["files"] == category["files"] and
            bucket["bytes"] == category["bytes"], "native category totals and digest")
    unique = len({leaf for _, _, leaf in leaves})
    require(native["uniqueFiles"] == unique and native["slices"] == sum(architectures.values()),
            "unique digests and slice totals")
    return dict(category, unique_sha256=unique, architectures=architectures, slices=native["slices"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("--placements", type=Path, required=True)
    parser.add_argument("--reports", type=Path, required=True)
    args = parser.parse_args()
    try:
        def load(name):
            with (args.reports / name).open(encoding="utf-8") as stream:
                return json.load(stream, object_pairs_hook=unique_object)

        root = args.project.expanduser().absolute()
        sizes = placed_files(root, args.placements)
        deep = load("deep_inventory.json")
        verify_deep(deep, len(sizes), sum(sizes.values()))
        result = verify_native(root, sizes, load("native_inspection.json"), deep, load("coverage.json"))
        print(json.dumps(result, sort_keys=True))
    except (ValueError, OSError, TypeError, KeyError, AttributeError, struct.error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
