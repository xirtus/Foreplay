#!/usr/bin/env python3
"""Stream a placed Unreal project into SHA-256 tree roots and anonymous import counts.

For every tree (whole project, file kind or dependency closure), sort by UTF-8
POSIX relative path bytes. Hash DOMAIN followed by each u32be path length, path,
u64be size and raw 32-byte SHA-256 of the file. Paths and individual hashes stay
in memory. Compare roots only against a separately trusted scan of the same build.

Local edges are unique directed Package imports resolved via /Game or a plugin
descriptor's default mount. No soft-reference inference or project execution.
Subsystem roots are imported script module/type fragments and, separately,
external package layout for WorldPartition. Traversal includes the roots.
"""

import argparse
import hashlib
import json
import os
import stat
import struct
import sys
from collections import Counter, defaultdict
from pathlib import Path

from ue_city_deep import categories, classify, package_group, read_package
from ue_city_inventory import placed_files, project_files

DOMAIN = b"foreplay.ue_tree_sha256/1\0"
SUBSYSTEMS = ("MassTraffic", "Crowd", "RuleProcessor", "PCG", "WorldPartition")
MODULES = ("Engine", "CoreUObject", "MassEntity", "MassTraffic", "MassCrowd",
           "RuleProcessor", "ZoneGraph", "PCG", "CitySamplePCG", "StateTree",
           "SmartObjectsModule", "Niagara", "ChaosVehicles", "WorldPartition")
CHUNK = 1024 * 1024


def fingerprint(info):
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def read_leaf(path, expected):
    """Reject non-regular files and changes before, during or after hashing."""
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as stream:
        if fingerprint(os.fstat(stream.fileno())) != expected:
            raise ValueError("File changed before reading")
        while block := stream.read(CHUNK):
            digest.update(block)
            size += len(block)
        if size != expected[2] or fingerprint(os.fstat(stream.fileno())) != expected:
            raise ValueError("File changed during reading")
    return digest.digest()


def tree(records, indexes):
    digest = hashlib.sha256(DOMAIN)
    count = total = 0
    for index in indexes:
        name, size, leaf = records[index]
        digest.update(struct.pack(">I", len(name)))
        digest.update(name)
        digest.update(struct.pack(">Q", size))
        digest.update(leaf)
        count += 1
        total += size
    return {"files": count, "bytes": total, "sha256": digest.hexdigest()}


def manifest(root, placements, expected_files, expected_bytes):
    sizes = placed_files(root, placements)
    if len(sizes) != expected_files or sum(sizes.values()) != expected_bytes:
        raise ValueError("Placement totals disagree with expected manifest")
    entries = []
    for path in project_files(root):
        info = path.lstat()
        if not stat.S_ISREG(info.st_mode) or sizes.pop(path, None) != info.st_size:
            raise ValueError("Unexpected file, non-regular file or size mismatch")
        entries.append((path.relative_to(root).as_posix().encode("utf-8"), path, fingerprint(info)))
    if sizes:
        raise ValueError(f"Missing or symlinked placement entries: {len(sizes)}")
    return sorted(entries)


def package_index(root, entries):
    """Index long package names case-insensitively. Never guess ambiguous mounts."""
    mounts = {root / "Content": "Game"}
    for _, path, _ in entries:
        if path.suffix.lower() == ".uplugin":
            folder = path.parent / "Content"
            mounts[folder] = path.stem if folder not in mounts else None
    names = {}
    unmounted = 0
    for i, (_, path, _) in enumerate(entries):
        if classify(path) != "package":
            continue
        base = next((p for p in path.parents if p in mounts), None)
        if base is None or not mounts[base]:
            unmounted += 1
            continue
        suffix = path.relative_to(base).with_suffix("").as_posix()
        key = f"/{mounts[base]}/{suffix}".casefold()
        names[key] = i if key not in names else None
    return names, unmounted


def imports(package, source, kind, index, report, seeds):
    """Resolve only import-table references. A miss is evidence of an unresolved name."""
    refs = set()
    labels = set()
    modules = set()
    for _, cls, _, name in package["imports"]:
        if cls == "Package":
            if name.casefold().startswith("/script/"):
                modules.add(name[8:])
            else:
                refs.add(name.casefold())
        elif cls in {"Class", "ScriptStruct", "Enum"}:
            labels.add(name)
    for module in modules:
        report["script_imports_by_kind"][kind][module if module in MODULES else "other"] += 1
    for evidence, values in (("script_module", modules), ("imported_type", labels)):
        for tag in categories(" ".join(values), SUBSYSTEMS):
            seeds[tag].add(source)
            report["seed_evidence"][tag][evidence] += 1
    if kind in ("external_objects", "external_actors"):
        seeds["WorldPartition"].add(source)
        report["seed_evidence"]["WorldPartition"]["external_layout"] += 1

    edges = set()
    counts = report["package_imports"]
    for key in refs:
        if key not in index:
            counts["engine_mount" if key.startswith("/engine/") else "unresolved"] += 1
        elif index[key] is None:
            counts["ambiguous"] += 1
        elif index[key] == source:
            counts["self"] += 1
        else:
            edges.add(index[key])
    counts["local"] += len(edges)
    return edges


def summarize_graph(records, graph, kinds, seeds, report):
    fanout = Counter()
    for source, targets in graph.items():
        fanout[len(targets)] += 1
        for target in targets:
            report["local_edges_by_kind"][kinds[source]][kinds[target]] += 1
    report["fanout"] = {
        "zero": fanout[0],
        "one_to_ten": sum(n for k, n in fanout.items() if 1 <= k <= 10),
        "above_ten": sum(n for k, n in fanout.items() if k > 10),
        "maximum": max(fanout, default=0),
    }
    for tag, direct in seeds.items():
        seen = set(direct)
        queue = list(seen)
        while queue:
            for target in graph[queue.pop()]:
                if target not in seen:
                    seen.add(target)
                    queue.append(target)
        report["reachability"][tag] = {
            "direct": len(direct),
            "reachable": tree(records, sorted(seen)),
            "reachable_by_kind": Counter(kinds[i] for i in seen),
            "direct_edges_to_seed_groups": {
                other: sum(len(graph[i] & targets) for i in direct)
                for other, targets in seeds.items()
            },
        }


def coverage(root, placements, expected_files, expected_bytes):
    if root.is_symlink():
        raise ValueError("Refusing symlinked project root")
    root = root.resolve()
    entries = manifest(root, placements, expected_files, expected_bytes)
    index, unmounted = package_index(root, entries)
    graph = {}
    seeds = {key: set() for key in SUBSYSTEMS}
    report = {
        "unmounted_files": unmounted,
        "ambiguous_names": sum(value is None for value in index.values()),
        "table_status": Counter(),
        "package_imports": Counter(),
        "script_imports_by_kind": defaultdict(Counter),
        "local_edges_by_kind": defaultdict(Counter),
        "seed_evidence": defaultdict(Counter),
        "reachability": {},
    }
    records = []
    groups = defaultdict(list)
    kinds = []
    for i, (name, path, info) in enumerate(entries):
        records.append((name, info[2], read_leaf(path, info)))
        kind = classify(path)
        if kind == "package":
            kind = package_group(path.relative_to(root))
            status, package = read_package(path, info[2])
            report["table_status"][status] += 1
            graph[i] = imports(package, i, kind, index, report, seeds) if package else set()
        elif path.suffix.lower() in (".uplugin", ".uproject", ".modules", ".uclasses", ".target"):
            kind = path.suffix.lower()[1:]
        kinds.append(kind)
        groups[kind].append(i)
        if (i + 1) % 10000 == 0:
            print(f"Hashed {i+1}/{len(entries)} files", file=sys.stderr)
    if any(fingerprint(path.lstat()) != info for _, path, info in entries):
        raise ValueError("Placed files changed before finalization")
    if not graph:
        raise ValueError("No Unreal packages found")
    summarize_graph(records, graph, kinds, seeds, report)
    return {
        "schema": "foreplay.ue_city_coverage/1",
        "tree": tree(records, range(len(records))),
        "by_kind": {key: tree(records, ids) for key, ids in groups.items()},
        "dependencies": report,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("--placements", type=Path, required=True)
    parser.add_argument("--expected-files", type=int, required=True)
    parser.add_argument("--expected-bytes", type=int, required=True)
    parser.add_argument("-o", "--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        root = args.project.expanduser()
        if args.out.exists() or root.resolve() in args.out.resolve().parents:
            raise ValueError("Choose a new output outside the source tree")
        report = coverage(root, args.placements, args.expected_files, args.expected_bytes)
        rendered = json.dumps(report, sort_keys=True, indent=2)
        with args.out.open("x", encoding="utf-8") as stream:
            print(rendered, file=stream)
        print(json.dumps(report["tree"], sort_keys=True))
        statuses = report["dependencies"]["table_status"]
        return 0 if set(statuses) == {"tables_verified"} else 1
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    sys.exit(main())
