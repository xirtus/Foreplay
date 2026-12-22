#!/usr/bin/env python3
"""Read-only UE project audit. Outputs functional counts, never source or asset payloads."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import struct
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

from ue_city_inventory import CLASSES, placed_files, project_files
from ue_deep_uasset_scrape import extract_pcg_topology, parse_uasset_binary

# Only emit known functional categories. Unknown project-specific classes are grouped.
KINDS = CLASSES | {
    "StaticMeshActor", "StaticMeshComponent", "StaticMesh", "SkeletalMesh", "Texture2D",
    "SoundWave", "Material", "MaterialInstanceConstant", "MaterialFunction", "World",
    "WorldPartition", "WorldPartitionHLOD", "WorldPartitionRuntimeSpatialHash", "ActorFolder",
    "LevelInstance", "PackedLevelActor", "Landscape", "LandscapeStreamingProxy", "ZoneGraphData",
    "NiagaraSystem", "NiagaraEmitter", "AnimSequence", "AnimMontage", "PhysicsAsset",
    "ControlRigBlueprint", "Skeleton", "DataAsset", "PrimaryDataAsset", "BehaviorTree",
    "BlackboardData", "CurveFloat", "UserDefinedEnum", "UserDefinedStruct", "ObjectRedirector",
    "InstancedFoliageActor", "PointLight", "RectLight", "SpotLight", "CineCameraActor",
    "MassSpawner", "MassEntityConfigAsset", "StateTree", "Unknown",
}
SYSTEMS = (
    "MassTraffic", "MassCrowd", "MassEntity", "MassAI", "MassRepresentation",
    "MassSpawner", "MassMovement", "MassNavigation", "MassSimulation", "ZoneGraph",
    "Traffic", "Crowd", "RuleProcessor", "CitySamplePCG", "PCG", "WorldPartition",
    "DataLayer", "HLOD", "StateTree", "SmartObject", "Chaos", "Vehicle",
    "Niagara", "MetaHuman", "AnimToTexture", "MetaSound", "EnhancedInput", "ControlRig",
    "Nanite", "Lumen", "GeometryCollection", "MotionWarping", "GameplayAbilities",
)
MACROS = re.compile(r'\b(UCLASS|USTRUCT|UENUM|UINTERFACE|UPROPERTY|UFUNCTION|'
                    r'IMPLEMENT_MODULE|IMPLEMENT_PRIMARY_GAME_MODULE|IMPLEMENT_GAME_MODULE)\s*\(')
NON_CODE = re.compile(r'//[^\n]*|/\*.*?\*/|"(?:[^"\\]|\\.)*"|\'(?:[^\'\\]|\\.)*\'', re.S)
CODE = {".h", ".hpp", ".c", ".cc", ".cpp", ".inl", ".cs", ".mm", ".usf", ".ush"}
DESCRIPTORS = {".uproject", ".uplugin", ".uclasses", ".modules", ".target"}
HEADER_ERRORS = (struct.error, ValueError, IndexError, OverflowError)
PCG_STAGES = ("Sampler", "Spawner", "Filter", "Transform", "Attribute", "Spline", "Surface",
              "Mesh", "Subgraph", "Projection", "Intersection", "Difference", "Union", "Density")


def token(text):
    return hashlib.sha256(str(text).encode("utf-8", errors="surrogateescape")).hexdigest()[:20]


def categories(text, labels=SYSTEMS):
    text = text.lower()
    return [key for key in labels if key.lower() in text]


def package_group(rel):
    if rel.suffix.lower() == ".umap":
        return "maps"
    if "__ExternalActors__" in rel.parts:
        return "external_actors"
    if "__ExternalObjects__" in rel.parts:
        return "external_objects"
    return "assets"


def map_key(rel):
    """Join /Content/__ExternalActors__/Map/Submap/a/b/c to /Content/Map/Submap.umap."""
    if rel.suffix.lower() == ".umap":
        return token(rel.with_suffix("").as_posix().casefold())
    for folder in ("__ExternalActors__", "__ExternalObjects__"):
        if folder in rel.parts:
            index = rel.parts.index(folder)
            if len(rel.parts) - index >= 5:
                parts = rel.parts[:index] + rel.parts[index + 1:-3]
                return token("/".join(parts).casefold())
    return None


def valid_summary(summary, size):
    if not summary or not 64 <= summary["header_bytes"] <= size:
        return False
    for table, minimum in (("name", 8), ("import", 28), ("export", 24)):
        count, offset = summary[table + "_count"], summary[table + "_offset"]
        if count < 0 or (count and (offset < 32 or offset + count * minimum > summary["header_bytes"])):
            return False
    return summary["name_count"] > 0


def read_package(path, size):
    """Return a verified table set or an explicitly degraded status."""
    try:
        parsed = parse_uasset_binary(path)
    except HEADER_ERRORS:
        parsed = None
    if not parsed:
        try:
            summary = parse_uasset_binary(path, summary_only=True)
        except HEADER_ERRORS:
            summary = None
        return ("summary_only" if valid_summary(summary, size) else "unreadable"), None
    if not valid_summary(parsed["summary"], size):
        return "invalid_summary", None
    for table in ("name", "import", "export"):
        if len(parsed[table + "s"]) != parsed["summary"][table + "_count"]:
            return "incomplete_tables", None
    lo, hi = -len(parsed["imports"]), len(parsed["exports"])
    if any(not cp or not cn or not name or not lo <= outer <= hi
           for cp, cn, outer, name in parsed["imports"]):
        return "invalid_import", None
    if any(not name or not (lo <= cls <= hi and lo <= sup <= hi and lo <= outer <= hi)
           for cls, sup, outer, name in parsed["exports"]):
        return "invalid_export", None
    return "tables_verified", parsed


def inspect_package(rel, package, group, totals, systems, pcg):
    kind = package["primary_class"]
    label = kind if kind in KINDS else ("generated_class" if kind.endswith("_C") else "other")
    group["classes"][label] += 1
    group["ue5"][str(package["ue5"])] += 1
    group["tables"].update({key: len(package[key]) for key in ("names", "imports", "exports")})
    totals["header_bytes"] += package["summary"]["header_bytes"]
    # Use imported script package objects as stronger evidence than arbitrary NameMap text.
    imports = package["imports"]
    modules = {name for _, cls, _, name in imports if cls == "Package" and name.startswith("/Script/")}
    group["tables"]["script_modules_per_package_sum"] += len(modules)
    # Count typed exports without retaining any user-defined symbol, property or function names.
    for cls, _, _, _ in package["exports"]:
        if cls >= 0:
            continue
        name = imports[-cls-1][3]
        if name in {"Function", "EdGraph", "PCGNode", "PCGPin", "PCGEdge", "BlueprintGeneratedClass",
                    "AnimBlueprintGeneratedClass", "WidgetBlueprintGeneratedClass", "DataTable",
                    "HierarchicalInstancedStaticMeshComponent", "InstancedStaticMeshComponent",
                    "StaticMeshComponent", "SkeletalMeshComponent", "ActorComponent", "SceneComponent"}:
            group["typed_exports"][name] += 1
        elif name.startswith("K2Node_"):
            group["typed_exports"]["K2Node"] += 1
    matched = categories(" ".join(modules))
    for system in matched:
        systems[system]["script_imports"][package_group(rel)] += 1
        systems[system]["classes"][label] += 1
        systems[system]["co_imports"].update(key for key in matched if key != system)
    for system in categories(" ".join(package["names"])):
        systems[system]["name_table"][package_group(rel)] += 1
    for system in categories(str(rel)):
        systems[system]["paths"][package_group(rel)] += 1
    if kind == "PCGGraph":
        topology = extract_pcg_topology(rel, package, set(), [])
        count = topology["node_count"]
        pcg["counts"].update(graphs=1, node_exports=count,
                             unique_class_sum=len(topology["pcg_node_classes"]))
        pcg["counts"]["max_nodes"] = max(pcg["counts"]["max_nodes"], count)
        for stage in categories(" ".join(topology["pcg_node_classes"]), PCG_STAGES):
            pcg["graphs_by_class_fragment"][stage] += 1
        pcg["nodes_by_graph_id"][token(rel.as_posix())] = count


def inspect_text(path, kind, meta):
    raw = path.read_bytes()
    text = raw.decode("utf-16" if raw.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8-sig")
    if kind == "config":
        lines = [line.strip() for line in text.splitlines() if not line.lstrip().startswith((";", "#"))]
        meta["ini"].update(sections=sum(s.startswith("[") for s in lines),
                           assignments=sum("=" in s for s in lines))
        meta["config_files_by_subsystem"].update(categories(" ".join(lines)))
    else:
        code = NON_CODE.sub(" ", text)
        macros = MACROS.findall(code)
        meta["reflection_macros"].update(macros)
        for system in categories(path.name + " " + code):
            meta["reflection_" + system].update(macros)
        meta["code_files_by_subsystem"].update(categories(code))
        if path.name.endswith(".Build.cs"):
            meta["build_files_by_subsystem"].update(categories(text))
            meta["source"]["build_rules"] += 1
        meta["source"]["lines"] += len(text.splitlines())


# Mask string tokens while accepting Unreal descriptor comments and trailing commas.
_JSON_TOKENS = re.compile(r'"(?:[^"\\]|\\.)*"|//[^\n]*|/\*.*?\*/', re.S)
_JSON_COMMA = re.compile(r'"(?:[^"\\]|\\.)*"|,(?=\s*[}\]])')


def parse_descriptor(raw):
    try:
        return json.loads(raw), False
    except json.JSONDecodeError:
        text = raw.decode("utf-16" if raw.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8-sig")
        text = _JSON_TOKENS.sub(lambda m: m[0] if m[0].startswith('"') else " ", text)
        text = _JSON_COMMA.sub(lambda m: "" if m[0] == "," else m[0], text)
        return json.loads(text), True


def descriptor(path, meta):
    data, normalized = parse_descriptor(path.read_bytes())
    if normalized:
        meta["descriptors"]["relaxed_json"] += 1
    if not isinstance(data, dict):
        raise ValueError("descriptor")
    modules = data.get("Modules", [])
    if path.suffix.lower() in {".uproject", ".uplugin"}:
        for mod in modules:
            role = mod.get("Type")
            known_roles = {"Runtime", "RuntimeNoCommandlet", "Editor", "EditorNoCommandlet",
                           "Developer", "DeveloperTool", "UncookedOnly", "Program"}
            meta["module_types"][role if role in known_roles else "other"] += 1
            meta["modules_by_subsystem"].update(categories(mod.get("Name", "")))
        for plugin in data.get("Plugins", []):
            if plugin.get("Enabled"):
                meta["enabled_plugin_references"].update(categories(plugin.get("Name", "")))
                meta["descriptors"]["enabled_plugin_references"] += 1
        meta["descriptors"]["contains_content"] += bool(data.get("CanContainContent"))
    elif path.suffix.lower() == ".uclasses":
        for mod in modules.values():
            for key in ("Classes", "Structs", "Enums", "Delegates"):
                meta["binary_reflection"][key] += len(mod.get(key, []))
    elif path.suffix.lower() == ".modules":
        meta["descriptors"]["compiled_modules"] += len(modules)
    elif path.suffix.lower() == ".target":
        meta["descriptors"]["build_products"] += len(data.get("BuildProducts", []))
    meta["descriptors"][path.suffix.lower()] += 1


def native_output(*args):
    return subprocess.run(args, check=True, capture_output=True, timeout=90,
                          text=True, errors="replace").stdout.splitlines()


def inspect_library(path):
    """Read Mach-O tables for every architecture without loading the target."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    result = {"sha256": digest.hexdigest(), "slices": {}}
    try:
        arches = native_output("/usr/bin/lipo", "-archs", str(path))[0].split()
    except (OSError, IndexError, subprocess.SubprocessError):
        arches = []
    if not arches:
        result["error"] = "architecture_unavailable"
    for arch in arches:
        if arch not in {"arm64", "arm64e", "x86_64", "i386"}:
            result["error"] = "unsupported_architecture"
            continue
        metrics = {}
        result["slices"][arch] = metrics
        for label, args in (
            ("global_defined", ("/usr/bin/nm", "-arch", arch, "-gUj")),
            ("global_undefined", ("/usr/bin/nm", "-arch", arch, "-guj")),
            ("linked_images_including_self", ("/usr/bin/otool", "-arch", arch, "-L")),
        ):
            try:
                entries = native_output(*args, str(path))
                if label.startswith("linked"):
                    entries = [line for line in entries if line.startswith("\t")]
                metrics[label] = len(entries)
                hits = Counter()
                for entry in entries:
                    hits.update(categories(entry))
                metrics[label + "_by_subsystem"] = hits
            except (OSError, subprocess.SubprocessError):
                result["error"] = "partial_tool_failure"
                metrics[label] = None
    return result


def classify(path):
    ext = path.suffix.lower()
    if ext in {".uasset", ".umap"}:
        return "package"
    if ext in CODE:
        return "code"
    if ext in DESCRIPTORS:
        return "descriptor"
    if ext == ".ini":
        return "config"
    if ext == ".dylib":
        return "mach_o"
    if ext in {".ubulk", ".uexp", ".uptnl", ".ddp", ".ucas", ".utoc", ".pak"}:
        return "bulk_or_cache"
    if ext in {".png", ".jpg", ".bmp", ".wav", ".mp4", ".tga", ".exr", ".fbx"}:
        return "media"
    return "other"


def audit(root, placements=None, expected_files=None, expected_bytes=None):
    root = root.resolve()
    if len(list(root.glob("*.uproject"))) != 1 or not (root / "Content").is_dir():
        raise ValueError("Expected one assembled project with Content")
    sizes = placed_files(root, placements) if placements else None
    totals = Counter(files=0, bytes=0, header_bytes=0, errors=0)
    groups = defaultdict(lambda: defaultdict(Counter))
    systems = defaultdict(lambda: defaultdict(Counter))
    by_kind = defaultdict(Counter)
    by_world = defaultdict(Counter)
    pcg = defaultdict(Counter)
    meta = defaultdict(Counter)
    libraries = {}
    errors = defaultdict(list)
    # Sorted order makes error samples and aggregate reports reproducible.
    for path in sorted(project_files(root)):
        size = path.stat().st_size
        rel = path.relative_to(root)
        if sizes is not None and sizes.pop(path, None) != size:
            raise ValueError(f"Unexpected file or size mismatch at {token(rel)}")
        totals.update(files=1, bytes=size)
        if totals["files"] % 10000 == 0:
            print(f"Inspected {totals['files']} files, {totals['errors']} errors", file=sys.stderr)
        kind = classify(path)
        bucket = by_kind[kind]
        bucket.update(files=1, bytes=size)
        failure = None
        try:
            if kind == "package":
                label = package_group(rel)
                group = groups[label]
                group["coverage"].update(files=1, bytes=size)
                key = map_key(rel)
                if key:
                    by_world[key][label] += 1
                elif label.startswith("external"):
                    group["coverage"]["unmapped"] += 1
                status, package = read_package(path, size)
                group["status"][status] += 1
                if package is None:
                    failure = status
                else:
                    inspect_package(rel, package, group, totals, systems, pcg)
            elif kind == "descriptor":
                descriptor(path, meta)
            elif kind in ("config", "code"):
                inspect_text(path, kind, meta)
            elif kind == "mach_o":
                record = inspect_library(path)
                libraries[token(rel.as_posix())] = record
                failure = record.get("error")
            else:
                bucket["inventory_only"] += 1
                continue
        except (OSError, ValueError, TypeError, IndexError, KeyError, AttributeError, struct.error) as exc:
            failure = type(exc).__name__
        if failure:
            totals["errors"] += 1
            bucket["errors"] += 1
            errors[kind + "/" + failure].append(token(rel.as_posix()))
        else:
            bucket["inspected"] += 1

    if sizes:
        raise ValueError(f"Missing {len(sizes)} files from placement")
    for field, expected in (("files", expected_files), ("bytes", expected_bytes)):
        if expected is not None and totals[field] != expected:
            raise ValueError(f"Manifest mismatch for {field}, expected {expected}, found {totals[field]}")
    if not groups:
        raise ValueError("No Unreal packages found")
    for values in by_kind.values():
        if values["files"] != values["inspected"] + values["inventory_only"] + values["errors"]:
            raise RuntimeError("File accounting mismatch")
    return {
        "schema": "foreplay.ue_city_deep/1",
        "placement_sizes_checked": placements is not None,
        "totals": totals,
        "file_categories": by_kind,
        "packages": groups,
        "world_partitions_by_map_id": dict(by_world),
        "systems": {key: systems[key] for key in SYSTEMS},
        "pcg": pcg,
        "source_and_descriptors": meta,
        "mach_o": libraries,
        "failures_by_file_id": errors,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("--placements", type=Path)
    parser.add_argument("--expected-files", type=int)
    parser.add_argument("--expected-bytes", type=int)
    parser.add_argument("-o", "--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.out.exists() or args.project.resolve() in args.out.resolve().parents:
            raise ValueError("Choose a new output path outside the source project")
        report = audit(args.project.expanduser(), args.placements, args.expected_files, args.expected_bytes)
        rendered = json.dumps(report, sort_keys=True, indent=2)
        with args.out.open("x", encoding="utf-8") as output:
            print(rendered, file=output)
        print(json.dumps(report["totals"], sort_keys=True))
        return 1 if report["totals"]["errors"] else 0
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    sys.exit(main())
