#!/usr/bin/env python3
"""Read a local Unreal project and emit aggregate package metadata only."""

import argparse
import json
import os
import struct
from collections import Counter
from pathlib import Path

from ue_deep_uasset_scrape import extract_pcg_topology, parse_uasset_binary, should_preskip_asset

# Keep output keys independent of project-defined symbols and asset names.
CLASSES = {
    "PCGGraph", "PCGGraphInstance", "PCGBlueprintSettings", "PCGBlueprintElement",
    "Blueprint", "AnimBlueprint", "WidgetBlueprint", "DataTable", "CurveTable",
    "BehaviorTree", "StateTree", "MassEntityConfigAsset", "ZoneShape",
    "InputAction", "InputMappingContext", "DataLayerAsset", "WorldPartitionHLODLayer",
}
SYSTEMS = ("PCG", "Mass", "ZoneGraph", "StateTree", "Chaos", "Niagara", "SmartObjects")


def raise_walk_error(error):
    raise error


def project_files(root):
    for directory, dirs, files in os.walk(root, onerror=raise_walk_error):
        base = Path(directory)
        dirs[:] = [d for d in dirs if d != ".fab-staging" and not (base / d).is_symlink()]
        for name in files:
            path = base / name
            if name != ".DS_Store" and not path.is_symlink():
                yield path


def placed_files(root, placements):
    """Look up the last launcher entry for this exact local directory."""
    matched = None
    with placements.open(encoding="utf-8") as records:
        for line in records:
            if str(root) not in line:
                continue
            entry = json.loads(line)
            if entry.get("root") == str(root):
                matched = entry["files"]
    if not matched:
        raise ValueError("No completed placement found for this project")
    sizes = {Path(item["path"]): item["bytes"] for item in matched}
    if len(sizes) != len(matched):
        raise ValueError("Duplicate file in placement")
    return sizes


def inventory(root, expected_files=None, expected_bytes=None, placements=None):
    if len(list(root.glob("*.uproject"))) != 1 or not (root / "Content").is_dir():
        raise ValueError("Expected an assembled project with one .uproject and Content directory")

    root = root.resolve()
    sizes = placed_files(root, placements) if placements else None
    counts = Counter(files=0, bytes=0, maps=0, assets=0, external_actors=0,
                     external_objects=0, skipped=0, unreadable=0, pcg_nodes=0)
    classes = Counter()
    systems = Counter()
    for path in project_files(root):
        counts["files"] += 1
        size = path.stat().st_size
        if sizes is not None and sizes.pop(path, None) != size:
            raise ValueError(f"Unexpected file or size mismatch for {path.relative_to(root)}")
        counts["bytes"] += size
        rel = path.relative_to(root)
        if rel.parts[0] not in ("Content", "Plugins") or "Content" not in rel.parts:
            continue
        if "Intermediate" in rel.parts:
            continue
        if path.suffix.lower() == ".umap":
            counts["maps"] += 1
            continue
        if path.suffix.lower() != ".uasset":
            continue
        counts["assets"] += 1
        if "__ExternalActors__" in rel.parts:
            counts["external_actors"] += 1
            continue
        if "__ExternalObjects__" in rel.parts:
            counts["external_objects"] += 1
            continue
        if should_preskip_asset(rel):
            counts["skipped"] += 1
            continue
        try:
            package = parse_uasset_binary(path)
        except (ValueError, struct.error, IndexError):
            package = None
        if not package:
            counts["unreadable"] += 1
            continue
        kind = package["primary_class"]
        classes[kind if kind in CLASSES else "other"] += 1
        if kind == "PCGGraph":
            counts["pcg_nodes"] += extract_pcg_topology(rel, package, set(), [])["node_count"]
        for system in SYSTEMS:
            if any(name.startswith("/Script/" + system) for name in package["names"]):
                systems[system] += 1

    if sizes:
        raise ValueError(f"Missing {len(sizes)} files from placement")
    for field, expected in (("files", expected_files), ("bytes", expected_bytes)):
        if expected is not None and counts[field] != expected:
            raise ValueError(f"Manifest mismatch for {field}, expected {expected}, found {counts[field]}")
    if not counts["assets"]:
        raise ValueError("No content packages found")
    return {"schema": "foreplay.ue_city_inventory/1", "counts": counts,
            "placement_sizes_checked": placements is not None, "package_classes": classes, "packages_with_script_prefix": systems}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("--placements", type=Path, help="Launcher fab/placements.jsonl")
    parser.add_argument("--expected-files", type=int)
    parser.add_argument("--expected-bytes", type=int)
    parser.add_argument("-o", "--out", type=Path, help="Create a new JSON file (default stdout)")
    args = parser.parse_args()
    try:
        report = inventory(args.project.expanduser(), args.expected_files, args.expected_bytes, args.placements)
        rendered = json.dumps(report, indent=2, sort_keys=True)
        if args.out:
            with args.out.open("x", encoding="utf-8") as output:
                print(rendered, file=output)
        else:
            print(rendered)
    except (ValueError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
