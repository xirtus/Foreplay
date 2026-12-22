#!/usr/bin/env python3
"""Cross-check four completed local reports without opening the UE project.

Usage: python3 -B scripts/verify_ue_city_reports.py inventory.json deep_inventory.json
       coverage.json deep_uasset_scrape.json --expected-files N --expected-bytes B
       [--expected-sha256 HEX]

Only coverage records a content digest. Matching aggregates cannot establish
that the other scans read identical bytes. Pin a trusted digest when available.
"""

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from verify_ue_city_deep import require, unique_object, verify as verify_deep

SEEDS = {"MassTraffic", "Crowd", "RuleProcessor", "PCG", "WorldPartition"}
SYSTEMS = SEEDS | {"MassCrowd", "ZoneGraph", "CitySample", "StateTree", "MassEntity", "Traffic"}
DESCRIPTORS = {"uproject", "uplugin", "uclasses", "modules", "target"}


def load(path):
    with path.open(encoding="utf-8") as stream:
        return json.load(stream, object_pairs_hook=unique_object)


def numeric(row):
    for value in row.values():
        if isinstance(value, dict):
            numeric(value)
        else:
            require(type(value) is int and 0 <= value < 2**63, "nonnegative integer counts")


def digest(row):
    require(row.keys() == {"files", "bytes", "sha256"}, "digest fields")
    numeric({"files": row["files"], "bytes": row["bytes"]})
    require(re.fullmatch("[0-9a-f]{64}", row["sha256"]), "SHA-256")
    if not row["files"]:
        require(not row["bytes"] and row["sha256"] == hashlib.sha256(
            b"foreplay.ue_tree_sha256/1\0").hexdigest(), "empty digest")


def check_kinds(coverage, deep):
    groups = deep["packages"]
    kinds = deep["file_categories"]
    desc = deep["source_and_descriptors"]["descriptors"]
    expected = {key: row for key, row in kinds.items() if key not in {"package", "descriptor"}}
    expected.update({key: row["coverage"] for key, row in groups.items()})
    by_kind = coverage["by_kind"]
    require(by_kind.keys() == expected.keys() | {k for k in DESCRIPTORS if "." + k in desc},
            "file categories")
    for kind, row in by_kind.items():
        digest(row)
        require(row["files"] > 0, "empty category")
        if kind in DESCRIPTORS:
            require(row["files"] == desc["." + kind], "descriptor count")
        else:
            require(all(row[k] == expected[kind][k] for k in ("files", "bytes")), kind)
    for k in ("files", "bytes"):
        require(sum(v[k] for v in by_kind.values()) == coverage["tree"][k], "category " + k)
        require(sum(v[k] for t, v in by_kind.items() if t in DESCRIPTORS)
                == kinds["descriptor"][k], "descriptor " + k)


def check_graph(graph, groups, systems, by_kind):
    counts = {key: row["coverage"]["files"] for key, row in groups.items()}
    n = sum(counts.values())
    numeric({k: v for k, v in graph.items() if k != "reachability"})
    require(graph["table_status"] == {"tables_verified": n}, "verified tables")
    require(graph["unmounted_files"] + graph["ambiguous_names"] <= n, "mount counts")
    imports = graph["script_imports_by_kind"]
    require(imports.keys() <= groups.keys(), "script package kinds")
    for kind, group in groups.items():
        require(sum(imports.get(kind, {}).values()) == group["tables"]["script_modules_per_package_sum"],
                "script imports by kind")
    edges = graph["local_edges_by_kind"]
    require(edges.keys() <= groups.keys() and all(r.keys() <= groups.keys() for r in edges.values()),
            "local edge categories")
    local = graph["package_imports"]["local"]
    require(local == sum(sum(row.values()) for row in edges.values()), "local edges")
    fan = graph["fanout"]
    small, large, maximum = fan["one_to_ten"], fan["above_ten"], fan["maximum"]
    require(fan["zero"] + small + large == n and maximum < n and
            bool(large) == (maximum > 10) and maximum <= local and
            small + large * 11 <= local <= small * min(10, maximum) + large * maximum, "fanout")

    evidence = graph["seed_evidence"]
    require(graph["reachability"].keys() == SEEDS and evidence.keys() <= SEEDS, "seed index")
    for name, row in graph["reachability"].items():
        numeric({k: v for k, v in row.items() if k != "reachable"})
        digest(row["reachable"])
        data = systems[name]
        direct = data.get("packages_by_kind", {})
        sources = data.get("package_evidence", {})
        for key in ("script_module", "external_layout", "type_import"):
            alias = "imported_type" if key == "type_import" else key
            require(evidence.get(name, {}).get(alias, 0) == sources.get(key, 0), name + " seeds")
        reached = row["reachable_by_kind"]
        require(reached.keys() <= counts.keys() and
                all(direct.get(k, 0) <= reached.get(k, 0) <= counts[k] for k in counts) and
                sum(reached.values()) == row["reachable"]["files"] and
                row["direct"] == sum(direct.values()) and bool(row["direct"]) == bool(reached),
                name + " reachability")
        # Fully reached categories contribute every byte. A partial category
        # contributes at least one byte per verified package.
        lower = upper = 0
        for kind, total in reached.items():
            require(total > 0, "empty reachability category")
            bucket = by_kind[kind]
            lower += bucket["bytes"] if total == bucket["files"] else total
            upper += bucket["bytes"] - (bucket["files"] - total)
        require(lower <= row["reachable"]["bytes"] <= upper, name + " reachable bytes")
        if len(reached) == 1 and lower == upper:
            kind = next(iter(reached))
            if reached[kind] == counts[kind]:
                require(row["reachable"] == by_kind[kind], name + " reachable digest")
        pairs = row["direct_edges_to_seed_groups"]
        require(pairs.keys() == SEEDS and all(v <= local for v in pairs.values()), "seed edges")


def check_semantics(semantic, deep, counts):
    summary, assets = semantic["content_summary"], semantic["assets"]
    require(not summary["parse_errors"] and assets["packages_by_kind"] == counts and
            summary["total_umap_files"] == counts.get("maps", 0) and
            summary["total_uasset_files"] == sum(counts.values()) - counts.get("maps", 0),
            "semantic package coverage")
    configs = semantic["configs"]
    require(configs["candidates_also_configured"] <= summary["unique_tag_candidates"] and
            max(configs["candidates_also_configured"], configs["configured_tag_roots"])
            <= configs["configured_tags"], "tag coverage")
    kinds = deep["file_categories"]
    require(semantic["configs"].get("file_count", 0) == kinds.get("config", {}).get("files", 0)
            and summary.get("headers", 0) <= kinds.get("code", {}).get("files", 0), "source counts")
    cpp = semantic["cpp_source"]
    macros = deep["source_and_descriptors"].get("reflection_macros", {})
    require(all(v <= macros.get(k, 0) for k, v in cpp.get("annotations", {}).items()), "annotations")
    annotations, api = cpp.get("annotations", {}), cpp.get("api", {})
    require(sum(api.get(k, 0) for k in ("signatures", "unclassified_declaration",
                "not_explicitly_public_or_exposed")) == annotations.get("UFUNCTION", 0) and
            sum(cpp.get("property_types", {}).values()) == annotations.get("UPROPERTY", 0),
            "reflected members")
    for key in ("arity", "signature_shapes", "return_types", "signature_owners"):
        require(sum(cpp.get(key, {}).values()) == cpp.get("api", {}).get("signatures", 0), key)
    for name, key in (("K2Node", "k2_nodes"), ("Function", "graph_exports"), ("EdGraph", "graph_exports")):
        observed = assets.get(key, {})
        require((sum(observed.values()) if name == "K2Node" else observed.get(name, 0)) ==
                sum(g.get("typed_exports", {}).get(name, 0) for g in deep["packages"].values()), name)
    require(semantic["systems"].keys() == SYSTEMS, "semantic systems")
    for name, data in semantic["systems"].items():
        hits = data.get("packages_by_kind", {})
        evidence = data.get("package_evidence", {})
        require(all(v <= counts.get(k, 0) for k, v in hits.items()) and
                max(evidence.values(), default=0) <= sum(hits.values()) <= sum(evidence.values()),
                name + " package evidence")
        if name in deep["systems"]:
            imports = deep["systems"][name].get("script_imports", {})
            require(sum(imports.values()) == evidence.get("script_module", 0) and
                    all(v <= hits.get(k, 0) for k, v in imports.items()), name + " script imports")
    external = sum(v for k, v in counts.items() if k.startswith("external_"))
    wp = semantic["systems"]["WorldPartition"].get("package_evidence", {})
    require(wp.get("external_layout", 0) == external, "external layout")


def verify(shallow, deep, coverage, semantic, files, size, sha256=None):
    require(shallow.keys() == {"schema", "counts", "placement_sizes_checked", "package_classes",
            "packages_with_script_prefix"} and coverage.keys() == {"schema", "tree", "by_kind",
            "dependencies"} and semantic.keys() == {"schema", "project", "content_summary",
            "configs", "cpp_source", "assets", "systems"}, "report fields")
    result = verify_deep(deep, files, size)
    require(shallow["schema"] == "foreplay.ue_city_inventory/1" and
            coverage["schema"] == "foreplay.ue_city_coverage/1" and
            semantic["schema"] == "foreplay.ue_deep_scrape/semantic-1", "schemas")
    project, inventory, tree = semantic["project"], shallow["counts"], coverage["tree"]
    require(shallow["placement_sizes_checked"] is True and project["placement_sizes_checked"] is True,
            "placement validation")
    digest(tree)
    require(sha256 is None or tree["sha256"] == sha256, "trusted digest")
    for row in (project, inventory, tree):
        require(type(row["files"]) is int and type(row["bytes"]) is int and
                (row["files"], row["bytes"]) == (files, size), "manifest counts")
    numeric({k: v for k, v in semantic.items() if k not in ("schema", "project")})
    numeric({k: v for k, v in shallow.items() if k not in ("schema", "placement_sizes_checked")})
    groups = deep["packages"]
    counts = {k: g["coverage"]["files"] for k, g in groups.items()}
    # Shallow only includes eligible Content roots and excludes preskipped assets.
    classes = shallow["package_classes"]
    parsed = sum(classes.values())
    require(not inventory["unreadable"] and inventory["assets"] > 0 and
            all(inventory[k] <= counts.get(k, 0) for k in ("maps", "external_actors", "external_objects"))
            and parsed + inventory["skipped"] <= counts.get("assets", 0) and
            parsed + inventory["skipped"] + inventory["external_actors"] +
            inventory["external_objects"] == inventory["assets"], "shallow accounting")
    require(inventory["pcg_nodes"] <= result["pcg_nodes"] and
            all(v <= parsed for v in shallow["packages_with_script_prefix"].values()) and
            all(v <= groups["assets"]["classes"].get(k, 0) for k, v in classes.items() if k != "other"),
            "shallow evidence")
    check_kinds(coverage, deep)
    check_semantics(semantic, deep, counts)
    check_graph(coverage["dependencies"], groups, semantic["systems"], coverage["by_kind"])
    return dict(result, sha256=tree["sha256"], shallow_parsed=parsed,
                local_edges=coverage["dependencies"]["package_imports"]["local"])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("inventory", "deep", "coverage", "semantics"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--expected-files", required=True, type=int)
    parser.add_argument("--expected-bytes", required=True, type=int)
    parser.add_argument("--expected-sha256")
    args = parser.parse_args()
    try:
        reports = [load(path) for path in (args.inventory, args.deep, args.coverage, args.semantics)]
        print(json.dumps(verify(*reports, args.expected_files, args.expected_bytes, args.expected_sha256),
                         sort_keys=True))
    except (OSError, ValueError, TypeError, KeyError, AttributeError, RecursionError) as exc:
        parser.error(f"incomplete or inconsistent reports ({exc})")


if __name__ == "__main__":
    main()
