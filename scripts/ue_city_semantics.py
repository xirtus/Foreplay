#!/usr/bin/env python3
"""Collect aggregate reflected API and Blueprint evidence from a placed UE project."""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

from ue_city_coverage import fingerprint, manifest
from ue_city_deep import NON_CODE, categories, package_group, parse_descriptor, read_package
from ue_deep_uasset_scrape import INI_TAG_RE, extract_balanced_parens, is_likely_gameplay_tag

SYSTEMS = ("MassTraffic", "MassCrowd", "RuleProcessor", "ZoneGraph", "WorldPartition",
           "CitySample", "PCG", "StateTree", "MassEntity", "Crowd", "Traffic")
CATEGORY_LABELS = ("Traffic", "Crowd", "Mass", "Rule", "Zone", "Navigation", "Spawn",
                   "Vehicle", "Camera", "Audio", "Animation", "Movement", "Input", "Debug",
                   "Simulation", "World", "Actor", "Physics", "Rendering", "PCG")
CATEGORY = re.compile(r'\bCategory\s*=\s*(?:"([^"]*)"|([a-zA-Z_]\w*))')
REFLECTED = re.compile(r"\b(UCLASS|USTRUCT|UENUM|UINTERFACE|UPROPERTY|UFUNCTION)\s*\(")
ACCESS = re.compile(r"\b(public|private|protected)\s*:(?!:)")
FLAGS = {
    "BlueprintCallable", "BlueprintPure", "BlueprintNativeEvent", "BlueprintImplementableEvent",
    "BlueprintReadOnly", "BlueprintReadWrite", "BlueprintAssignable", "BlueprintType",
    "Blueprintable", "EditAnywhere", "EditDefaultsOnly", "VisibleAnywhere", "Replicated",
    "ReplicatedUsing", "Server", "Client", "NetMulticast", "Reliable", "SaveGame",
    "Transient", "Config", "Category", "Abstract", "CallInEditor",
}
ROLE_MARKERS = (
    ("observer", "ObserverProcessor"), ("processor", "Processor"), ("trait", "TraitBase"),
    ("shared_fragment", "SharedFragment"), ("fragment", "Fragment"), ("tag", "MassTag"),
    ("subsystem", "Subsystem"), ("actor_component", "Component"), ("library", "FunctionLibrary"),
    ("data_asset", "DataAsset"), ("settings", "Settings"), ("controller", "Controller"),
    ("character", "Character"), ("pawn", "Pawn"), ("actor", "Actor"), ("interface", "Interface"),
)
TYPE_MARKERS = (
    ("array", r"TArray|TArrayView"), ("set", r"TSet"), ("map", r"TMap"),
    ("soft_reference", r"TSoftObjectPtr|TSoftClassPtr|FSoftObjectPath"),
    ("object_reference", r"TObjectPtr|TWeakObjectPtr|TSubclassOf"),
    ("gameplay_tag", r"FGameplayTag|FGameplayTagContainer"), ("name", r"FName"),
    ("text", r"FString|FText"), ("vector", r"FVector\w*|FQuat|FRotator|FTransform"),
    ("bool", r"bool"), ("integer", r"u?int(?:8|16|32|64)?"), ("real", r"float|double"),
    ("void", r"void"),
)
TYPE_PATTERNS = [(label, re.compile(r"\b(?:" + expr + r")\b")) for label, expr in TYPE_MARKERS]


def first_marker(text, markers, default):
    return next((label for label, marker in markers if marker in text), default)


def type_group(text):
    hits = [(match.start(), label) for label, pattern in TYPE_PATTERNS if (match := pattern.search(text))]
    return min(hits)[1] if hits else ("pointer" if "*" in text else "other")


def macro_args(text, start):
    spec, end = extract_balanced_parens(text, start)
    if end <= start or text[end - 1] != ")" or spec.count("(") != spec.count(")"):
        raise ValueError("Unbalanced reflection declaration")
    return spec, end


def parameters(text):
    """Split top-level arguments while ignoring template commas and default constructors."""
    depth = 0
    start = 0
    for i, char in enumerate(text + ","):
        if char in "(<[{":
            depth += 1
        elif char in ")>]}":
            depth = max(0, depth - 1)
        elif char == "," and not depth:
            decl = text[start:i].split("=", 1)[0].strip()
            if decl and decl != "void":
                yield decl
            start = i + 1


def member(row, code, end, macro, flags, role, access):
    row["member_access"][access] += 1
    row["member_owner"][role] += 1
    if macro == "UPROPERTY":
        decl = re.split(r"[;={]", code[end:end + 1024], maxsplit=1)[0]
        row["property_types"][type_group(decl)] += 1
        return
    # Include Blueprint-visible events even when the C++ access label is protected.
    visible = bool(flags & {"BlueprintCallable", "BlueprintPure", "BlueprintNativeEvent",
                            "BlueprintImplementableEvent"})
    if access != "public" and not visible:
        row["api"]["not_explicitly_public_or_exposed"] += 1
        return
    prefix = re.match(r"([^;{}()]+?)\b\w+\s*\(", code[end:end + 1024])
    if not prefix:
        row["api"]["unclassified_declaration"] += 1
        return
    raw, _ = macro_args(code, end + prefix.end() - 1)
    args = list(parameters(raw))
    row["api"]["signatures"] += 1
    row["api"]["blueprint_exposed"] += int(visible)
    row["api"]["static"] += int(bool(re.search(r"\bstatic\b", prefix[1])))
    result = type_group(prefix[1])
    arity = str(len(args)) if len(args) <= 8 else "9+"
    row["return_types"][result] += 1
    row["signature_owners"][role] += 1
    row["arity"][arity] += 1
    row["signature_shapes"][f"{role}/{result}/{arity}"] += 1
    for arg in args:
        row["parameter_types"][type_group(arg)] += 1
        passing = "value"
        if "&" in arg:
            passing = "const_reference" if re.search(r"\bconst\b", arg) else "mutable_reference"
        elif "*" in arg:
            passing = "pointer"
        row["parameter_passing"][passing] += 1


def reflected_header(text):
    # Member access and ownership are lexical evidence, not preprocessed C++.
    # Preserve byte-independent string offsets for local category classification.
    code = NON_CODE.sub(lambda m: " " * len(m[0]), text)
    row = defaultdict(Counter)
    role, access, cursor = "unknown", "unspecified", 0
    for match in REFLECTED.finditer(code):
        macro = match[1]
        spec, end = macro_args(code, match.end() - 1)
        flags = FLAGS.intersection(re.findall(r"\b\w+\b", spec))
        row["annotations"][macro] += 1
        row["specifiers"].update(flags)
        if "Category" in flags:
            match_category = CATEGORY.search(text[match.end():end])
            category = (match_category[1] or match_category[2] or "") if match_category else ""
            row["category_markers"].update(categories(category, CATEGORY_LABELS) or ["other"])
        if macro in ("UPROPERTY", "UFUNCTION"):
            for label in ACCESS.finditer(code, cursor, match.start()):
                access = label[1]
            member(row, code, end, macro, flags, role, access)
        else:
            decl = re.split(r"[;{]", code[end:end + 1024], maxsplit=1)[0]
            access = "implicit_struct" if macro == "USTRUCT" else "unspecified"
            role = {"UENUM": "enum", "UINTERFACE": "interface"}.get(macro)
            if not role:
                role = first_marker(decl.partition(":")[2], ROLE_MARKERS,
                                    "struct" if macro == "USTRUCT" else "object")
            row["roles"][role] += 1
        cursor = end
    return row, categories(code, SYSTEMS)


def merge(bucket, row):
    for key, counter in row.items():
        bucket[key].update(counter)


def pairs(values):
    return ["+".join(pair) for pair in combinations(sorted(values), 2)]


NODE_FAMILIES = (
    ("interface", "Message"), ("event", "Event"), ("call", "CallFunction"),
    ("variable", "Variable"), ("branch", "IfThenElse"), ("cast", "Cast"),
    ("delegate", "Delegate"), ("macro", "MacroInstance"), ("entry", "FunctionEntry"),
    ("return", "FunctionResult"), ("spawn", "SpawnActor"), ("switch", "Switch"),
)
COMPONENTS = (
    ("instanced_mesh", "InstancedStaticMesh"), ("static_mesh", "StaticMesh"),
    ("skeletal_mesh", "SkeletalMesh"), ("movement", "Movement"), ("audio", "Audio"),
    ("camera", "Camera"), ("spline", "Spline"), ("collision", "Collision"),
    ("navigation", "Nav"), ("light", "Light"), ("scene", "Scene"),
)
GRAPH_TYPES = {"EdGraph", "AnimationGraph", "BehaviorTreeGraph", "StateTree", "PCGGraph",
               "PCGNode", "PCGEdge", "PCGPin", "Function", "SCS_Node"}
BLUEPRINT_TYPES = {"Blueprint", "AnimBlueprint", "WidgetBlueprint", "BlueprintGeneratedClass",
                   "AnimBlueprintGeneratedClass", "WidgetBlueprintGeneratedClass"}


def package_evidence(package, tag_roots):
    row = defaultdict(Counter)
    imports, names = package["imports"], package["names"]
    modules = {name for _, cls, _, name in imports if cls == "Package" and name.startswith("/Script/")}
    types = {name for _, cls, _, name in imports if cls in {"Class", "ScriptStruct", "Enum"}}
    features = set()
    if package["primary_class"] in BLUEPRINT_TYPES:
        features.add("blueprint")
    if {"ImplementedInterfaces", "BlueprintInterface", "BPTYPE_Interface"} & set(names):
        features.add("interface_marker")
    if any(name.endswith("Interface") for name in types):
        features.add("interface_type_import")
    if "GameplayTag" in types or "GameplayTagContainer" in names:
        features.add("gameplay_tag_type")
    tags = {name for name in names if "." in name and
            is_likely_gameplay_tag(name, package["primary_class"], "gameplay_tag_type" in features, tag_roots)}
    if tags:
        features.add("tag_candidate")
        row["tag_depths"].update(str(tag.count(".") + 1) for tag in tags)
    kinds = [imports[-cls - 1][3] if cls < 0 else "" for cls, _, _, _ in package["exports"]]
    for kind, (_, _, outer, _) in zip(kinds, package["exports"]):
        parent = kinds[outer - 1] if outer > 0 else ""
        if kind.startswith("K2Node_"):
            features.add("k2")
            family = first_marker(kind, NODE_FAMILIES, "other")
            row["k2_nodes"][family] += 1
            if parent in GRAPH_TYPES:
                row["graph_children"][parent + "/K2Node"] += 1
            if family in ("interface", "event", "call"):
                features.add(family)
        elif kind.endswith("Component"):
            features.add("component")
            row["component_exports"][first_marker(kind, COMPONENTS, "other")] += 1
        elif kind in GRAPH_TYPES:
            features.add("function" if kind == "Function" else "graph_or_construction")
            row["graph_exports"][kind] += 1
            if parent in GRAPH_TYPES:
                row["graph_children"][parent + "/" + kind] += 1
        elif kind in BLUEPRINT_TYPES:
            features.add("blueprint")
    row["feature_packages"].update(features)
    row["co_occurring_features"].update(pairs(features))
    return row, tags, categories(" ".join(modules), SYSTEMS), categories(" ".join(types), SYSTEMS)


def read_text(path):
    raw = path.read_bytes()
    return raw.decode("utf-16" if raw.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8-sig")


def scrape(root, placements, expected_files, expected_bytes):
    if root.is_symlink():
        raise ValueError("Refusing symlinked project")
    root = root.resolve()
    entries = manifest(root, placements, expected_files, expected_bytes)
    if len(list(root.glob("*.uproject"))) != 1 or not (root / "Content").is_dir():
        raise ValueError("Expected one assembled project with Content")
    configs, configured, candidates = Counter(), set(), set()
    cpp = defaultdict(Counter)
    assets = defaultdict(Counter)
    systems = {key: defaultdict(Counter) for key in SYSTEMS}
    content = Counter(total_uasset_files=0, total_umap_files=0, parse_errors=0)
    for _, path, _ in entries:
        ext = path.suffix.lower()
        if ext in (".uproject", ".uplugin"):
            data, _ = parse_descriptor(path.read_bytes())
            if not isinstance(data, dict):
                raise ValueError("Invalid project or plugin descriptor")
        elif ext == ".ini":
            configs["file_count"] += 1
            for line in read_text(path).splitlines():
                if not line.lstrip().startswith((";", "#")):
                    configured.update(INI_TAG_RE.findall(line))
        elif ext in (".h", ".hpp", ".inl"):
            content["headers"] += 1
            row, markers = reflected_header(read_text(path))
            merge(cpp, row)
            by_path = categories(path.relative_to(root).as_posix(), SYSTEMS)
            for key in set(by_path) | set(markers):
                group = systems[key]
                group["header_evidence"]["path"] += int(key in by_path)
                group["header_evidence"]["code"] += int(key in markers)
                group["header_evidence"]["union"] += 1
                merge(group, row)
    tag_roots = {name.split(".")[0] for name in configured if "." in name}
    for _, path, info in entries:
        ext = path.suffix.lower()
        if ext not in (".uasset", ".umap"):
            continue
        status, parsed = read_package(path, info[2])
        if parsed is None:
            raise ValueError("Package failed table verification: " + status)
        content["total_uasset_files" if ext == ".uasset" else "total_umap_files"] += 1
        row, tags, modules, types = package_evidence(parsed, tag_roots)
        candidates.update(tags)
        merge(assets, row)
        group = package_group(path.relative_to(root))
        observed = set(modules) | set(types)
        if group.startswith("external_"):
            observed.add("WorldPartition")
        assets["subsystem_pairs"].update(pairs(observed))
        assets["packages_by_kind"][group] += 1
        for key in observed:
            bucket = systems[key]
            bucket["package_evidence"]["script_module"] += int(key in modules)
            bucket["package_evidence"]["type_import"] += int(key in types)
            bucket["package_evidence"]["external_layout"] += int(
                key == "WorldPartition" and group.startswith("external_"))
            bucket["packages_by_kind"][group] += 1
            merge(bucket, row)
    if not content["total_uasset_files"]:
        raise ValueError("No Unreal asset packages")
    if any(fingerprint(path.lstat()) != info for _, path, info in entries):
        raise ValueError("Placed file changed during scan")
    configs.update(configured_tags=len(configured), configured_tag_roots=len(tag_roots),
                   candidates_also_configured=len(candidates & configured))
    content["unique_tag_candidates"] = len(candidates)
    return {
        "schema": "foreplay.ue_deep_scrape/semantic-1",
        "project": {"placement_sizes_checked": True, "files": len(entries), "bytes": expected_bytes},
        "content_summary": content, "configs": configs, "cpp_source": cpp,
        "assets": assets, "systems": systems,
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
            raise ValueError("Choose a new output outside the project")
        result = scrape(root, args.placements, args.expected_files, args.expected_bytes)
        rendered = json.dumps(result, indent=2, sort_keys=True)
        with args.out.open("x", encoding="utf-8") as stream:
            print(rendered, file=stream)
        print(json.dumps(result["content_summary"], sort_keys=True))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
