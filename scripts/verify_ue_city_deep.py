#!/usr/bin/env python3
"""Reconcile an archived UE audit without re-opening any Unreal assets."""

import argparse
import json
import re
from collections import Counter

from ue_city_deep import DESCRIPTORS, KINDS, PCG_STAGES, SYSTEMS
from pathlib import Path


def require(condition, label):
    if not condition:
        raise ValueError(f"Audit reconciliation failed for {label}")


GROUPS = {"external_actors", "external_objects", "assets", "maps"}
CLASSES = KINDS | {"generated_class", "other"}
SYMBOL_COUNTS = {"global_defined", "global_undefined", "linked_images_including_self"}


def keys(row, allowed):
    require(isinstance(row, dict) and row.keys() <= set(allowed), "unexpected field")


def counts(row, allowed):
    keys(row, allowed)
    require(all(type(n) is int and 0 <= n < 2**63 for n in row.values()), "numeric metadata")


def ids(row):
    require(isinstance(row, dict) and all(re.fullmatch(r"[0-9a-f]{20}", k) for k in row),
            "opaque IDs")


def verify_shape(report):
    """Reject text/blob payloads, arrays, arbitrary keys and malformed IDs."""
    keys(report, {"schema", "totals", "placement_sizes_checked", "file_categories", "packages",
                  "systems", "pcg", "world_partitions_by_map_id", "mach_o",
                  "source_and_descriptors", "failures_by_file_id"})
    counts(report["totals"], {"files", "bytes", "header_bytes", "errors"})
    keys(report["file_categories"], {"package", "code", "config", "descriptor", "mach_o",
                                     "bulk_or_cache", "media", "other"})
    for row in report["file_categories"].values():
        counts(row, {"files", "bytes", "inspected", "inventory_only", "errors"})
    keys(report["packages"], GROUPS)
    for group in report["packages"].values():
        keys(group, {"status", "coverage", "classes", "tables", "ue5", "typed_exports"})
        counts(group["coverage"], {"files", "bytes", "unmapped"})
        counts(group["status"], {"tables_verified"})
        counts(group["classes"], CLASSES)
        counts(group["tables"], {"names", "imports", "exports", "script_modules_per_package_sum"})
        counts(group["ue5"], {k for k in group["ue5"] if re.fullmatch(r"[0-9]{1,5}", k)})
        counts(group.get("typed_exports", {}), {
            "Function", "EdGraph", "PCGNode", "PCGPin", "PCGEdge", "BlueprintGeneratedClass",
            "AnimBlueprintGeneratedClass", "WidgetBlueprintGeneratedClass", "DataTable",
            "HierarchicalInstancedStaticMeshComponent", "InstancedStaticMeshComponent",
            "StaticMeshComponent", "SkeletalMeshComponent", "ActorComponent", "SceneComponent", "K2Node",
        })
    worlds = report["world_partitions_by_map_id"]
    ids(worlds)
    for row in worlds.values():
        counts(row, GROUPS - {"assets"})
    pcg = report["pcg"]
    keys(pcg, {"counts", "graphs_by_class_fragment", "nodes_by_graph_id"})
    counts(pcg.get("counts", {}), {"graphs", "node_exports", "unique_class_sum", "max_nodes"})
    counts(pcg.get("graphs_by_class_fragment", {}), PCG_STAGES)
    nodes = pcg.get("nodes_by_graph_id", {})
    ids(nodes)
    counts(nodes, nodes)
    ids(report["mach_o"])
    for library in report["mach_o"].values():
        keys(library, {"sha256", "slices"})
        require(re.fullmatch(r"[0-9a-f]{64}", library["sha256"]), "library hash")
        keys(library["slices"], {"arm64", "arm64e", "x86_64", "i386"})
        for values in library["slices"].values():
            keys(values, SYMBOL_COUNTS | {field + "_by_subsystem" for field in SYMBOL_COUNTS})
            for field in SYMBOL_COUNTS:
                counts({field: values[field]}, SYMBOL_COUNTS)
                hits = values[field + "_by_subsystem"]
                counts(hits, SYSTEMS)
                require(all(n <= values[field] for n in hits.values()), "symbol totals")
    macros = {"UCLASS", "UENUM", "USTRUCT", "UINTERFACE", "UFUNCTION", "UPROPERTY",
              "IMPLEMENT_MODULE", "IMPLEMENT_PRIMARY_GAME_MODULE", "IMPLEMENT_GAME_MODULE"}
    source_fields = {
        "source": {"lines", "build_rules"},
        "reflection_macros": macros,
        "ini": {"sections", "assignments"},
        "binary_reflection": {"Classes", "Structs", "Enums", "Delegates"},
        "module_types": {"Runtime", "RuntimeNoCommandlet", "Editor", "EditorNoCommandlet",
                         "Developer", "DeveloperTool", "UncookedOnly", "Program", "other"},
        "descriptors": DESCRIPTORS | {"build_products", "compiled_modules", "contains_content",
                                      "enabled_plugin_references", "relaxed_json"},
    }
    for key in ("code_files_by_subsystem", "config_files_by_subsystem", "build_files_by_subsystem",
                "modules_by_subsystem", "enabled_plugin_references"):
        source_fields[key] = SYSTEMS
    source_fields.update({"reflection_" + key: macros for key in SYSTEMS})
    meta = report["source_and_descriptors"]
    keys(meta, source_fields)
    for key, values in meta.items():
        counts(values, source_fields[key])


def verify_systems(report):
    systems, groups = report["systems"], report["packages"]
    require(systems.keys() == set(SYSTEMS), "subsystem index")
    inventory = Counter()
    for group in groups.values():
        inventory.update(group["classes"])
    for name, data in systems.items():
        keys(data, {"classes", "script_imports", "paths", "name_table", "co_imports"})
        for source in ("script_imports", "paths", "name_table"):
            matches = data.get(source, {})
            counts(matches, GROUPS)
            for key, value in matches.items():
                require(value <= groups[key]["coverage"]["files"], "subsystem package count")
        classes = data.get("classes", {})
        counts(classes, CLASSES)
        imports = data.get("script_imports", {})
        require(sum(classes.values()) == sum(imports.values()), "subsystem classes")
        require(all(value <= inventory[key] for key, value in classes.items()), "class coverage")
        require(all(value <= data.get("name_table", {}).get(key, 0) for key, value in imports.items()),
                "subsystem import evidence")
        pairs = data.get("co_imports", {})
        counts(pairs, SYSTEMS)
        for other, value in pairs.items():
            require(other != name and value <= sum(imports.values()) and
                    value == systems[other].get("co_imports", {}).get(name), "paired subsystem imports")


def unique_object(items):
    obj = dict(items)
    require(len(obj) == len(items), "duplicate JSON key")
    return obj


def verify(report, expected_files, expected_bytes):
    require(report["schema"] == "foreplay.ue_city_deep/1", "schema")
    require(report["placement_sizes_checked"] is True, "placement checks")
    totals, kinds = report["totals"], report["file_categories"]
    require(report["failures_by_file_id"] == {} and totals["errors"] == 0 and
            sum(row.get("errors", 0) for row in kinds.values()) == 0, "scan errors")
    verify_shape(report)
    verify_systems(report)
    for key, expected in (("files", expected_files), ("bytes", expected_bytes)):
        require(sum(row[key] for row in kinds.values()) == totals[key] == expected, key)
    for name, row in kinds.items():
        require(row["files"] == row.get("inspected", 0) + row.get("inventory_only", 0), name)
        if name in {"package", "mach_o", "code", "descriptor", "config"}:
            require(row.get("inspected") == row["files"], name + " coverage")

    groups = report["packages"]
    require(0 < totals["header_bytes"] <= kinds["package"]["bytes"], "header bytes")
    for key in ("files", "bytes"):
        require(sum(g["coverage"][key] for g in groups.values()) == kinds["package"][key],
                "package " + key)
    for label, group in groups.items():
        count = group["coverage"]["files"]
        require(group["status"] == {"tables_verified": count}, label + " table status")
        for key in ("classes", "ue5"):
            require(sum(group[key].values()) == count, label + " " + key)
        if label in ("maps", "external_actors", "external_objects"):
            joined = sum(v.get(label, 0) for v in report["world_partitions_by_map_id"].values())
            require(joined + group["coverage"].get("unmapped", 0) == count, label + " map IDs")

    pcg = report["pcg"]
    nodes = pcg.get("nodes_by_graph_id", {})
    graph_count = sum(group["classes"].get("PCGGraph", 0) for group in groups.values())
    require(len(nodes) == graph_count == pcg.get("counts", {}).get("graphs", 0), "PCG graphs")
    require(sum(nodes.values()) == pcg.get("counts", {}).get("node_exports", 0), "PCG nodes")
    require(len(report["mach_o"]) == kinds.get("mach_o", {}).get("files", 0), "library count")
    for library in report["mach_o"].values():
        require(library["slices"], "native slices")
    return {"files": totals["files"], "bytes": totals["bytes"], "packages": kinds["package"]["files"],
            "pcg_graphs": graph_count, "pcg_nodes": sum(nodes.values()), "mach_o": len(report["mach_o"])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--expected-files", type=int, required=True)
    parser.add_argument("--expected-bytes", type=int, required=True)
    args = parser.parse_args()
    try:
        report = json.loads(args.report.read_bytes(), object_pairs_hook=unique_object)
        print(json.dumps(verify(report, args.expected_files, args.expected_bytes), sort_keys=True))
    except (OSError, KeyError, ValueError, TypeError, AttributeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
