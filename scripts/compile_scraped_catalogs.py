#!/usr/bin/env python3
"""Compile deep UE `.uasset` scrapes into clean runtime-ready JSON catalogs.

Zero external dependencies (Python 3 stdlib only). Reads the archived deep scrapes:
  - `docs/ports/hyper-gamedev-suite/deep_uasset_scrape.json`
  - `docs/ports/moores-rpg/deep_uasset_scrape.json`
  - `docs/ports/voyager-fps/deep_uasset_scrape.json`

And compiles 3 runtime catalogs:
  1. `templates/hyper-rpg/hyper_2259_tags_and_tables.json`
  2. `templates/moores-rpg/moores_enums_and_datatables.json`
  3. `templates/voyager-fps/voyager_datatables_catalog.json`
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

GENERIC_STRUCTS = frozenset({
    "GameplayTag",
    "GameplayTagContainer",
    "Vector",
    "Vector2D",
    "Vector4",
    "Rotator",
    "Quat",
    "Transform",
    "LinearColor",
    "Color",
    "Guid",
    "DateTime",
    "Timespan",
    "SoftObjectPath",
    "SoftClassPath",
    "DataTableRowHandle",
    "RichCurveKey",
})

UDS_BOILERPLATE_IDS = frozenset({
    "UserDefinedStruct",
    "StructVariableDescription",
    "MakeStructureDefaultValue",
    "SubCategory",
    "SubCategoryObject",
    "ToolTip",
    "DefaultValue",
    "FriendlyName",
    "Category",
    "PinValueType",
    "TerminalCategory",
    "TerminalSubCategory",
    "TerminalSubCategoryObject",
    "bDontEditOnInstance",
    "bEnableMultiLineText",
    "bEnable3dWidget",
    "bEnableSaveGame",
    "ContainerType",
    "EPinContainerType",
    "EPinContainerType::None",
    "bIsReference",
    "bIsConst",
    "bIsWeakPointer",
    "bIsUObjectWrapper",
    "TagName",
    "GameplayTag",
    "GameplayTagContainer",
    "Struct",
    "struct",
    "real",
    "double",
    "float",
    "int",
    "int64",
    "byte",
    "bool",
    "string",
    "name",
    "text",
    "object",
    "class",
    "softobject",
    "softclass",
    "interface",
    "Array",
    "Set",
    "Map",
    "LinearColor",
    "Vector",
    "Vector2D",
    "Rotator",
    "Transform",
    "Quat",
    "SoftObjectPath",
    "SoftClassPath",
    "DataTableRowHandle",
    "bHasValidCookedData",
})

MPC_BOILERPLATE_IDS = frozenset({
    "CollectionScalarParameter",
    "CollectionVectorParameter",
    "MaterialParameterCollection",
    "ScalarParameters",
    "VectorParameters",
    "ParameterName",
    "DefaultValue",
    "LinearColor",
    "Id",
    "StateId",
    "Guid",
    "bNeedsRecompile",
})

SAVEGAME_BOILERPLATE_IDS = frozenset({
    "COND_None",
    "EdGraphPinType",
    "ELifetimeCondition",
    "MetaDataArray",
    "MultiLine",
    "PropertyGuids",
    "RepNotifyFunc",
    "SavedViewOffset",
    "SavedZoomAmount",
    "SoftObjectPath",
    "SoftClassPath",
    "SaveGame",
    "Blueprint",
    "BlueprintGeneratedClass",
    "Vector",
    "Vector2D",
    "Rotator",
    "Quat",
    "Transform",
    "LinearColor",
    "bool",
    "byte",
    "int",
    "int64",
    "float",
    "double",
    "real",
    "string",
    "name",
    "text",
    "object",
    "class",
    "struct",
    "Array",
    "Set",
    "Map",
    "bIsEditable",
    "bDefaultsToPureFunc",
    "bMadeAfterOverridePinRemoval",
    "bPropertyIsCustomized",
})

TOOLTIP_ID_RE = re.compile(r"^NewEnumerator\d+\.ToolTip$")
GUID_DASHED_RE = re.compile(r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$")
UE_KEY_NAMES = frozenset({
    "A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M",
    "N", "O", "P", "Q", "R", "S", "T", "U", "V", "W", "X", "Y", "Z",
    "Zero", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine",
    "SpaceBar", "Enter", "Escape", "Tab", "BackSpace", "LeftShift", "RightShift",
    "LeftControl", "RightControl", "LeftAlt", "RightAlt", "Up", "Down", "Left", "Right",
    "LeftMouseButton", "RightMouseButton", "MiddleMouseButton", "MouseX", "MouseY",
    "Mouse2D", "MouseWheelAxis", "MouseScrollUp", "MouseScrollDown",
})


def asset_stem(path_str: str) -> str:
    """Return asset filename stem without `.uasset`."""
    return Path(path_str).stem


def build_uds_index(assets: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Index UserDefinedStruct schemas by struct name."""
    index: dict[str, dict[str, Any]] = {}
    for asset in assets:
        if asset.get("class") != "UserDefinedStruct":
            continue
        name = asset_stem(asset["path"])
        raw_ids = asset.get("identifiers", [])
        fields = [
            ident for ident in raw_ids
            if ident not in UDS_BOILERPLATE_IDS
            and ident != name
            and not ident.endswith(("_Value", "_Key"))
            and not GUID_DASHED_RE.match(ident)
        ]
        index[name] = {
            "name": name,
            "path": asset["path"],
            "fields": fields,
            "referenced_assets": asset.get("asset_refs", []),
            "defaults_and_strings": asset.get("strings", []),
        }
    return index


def split_enum_strings(asset: dict[str, Any]) -> tuple[list[str], list[str]]:
    """Separate UserDefinedEnum enumerator display values from tooltip descriptions."""
    raw_strings = asset.get("strings", [])
    has_tooltip_ids = any(TOOLTIP_ID_RE.match(i) for i in asset.get("identifiers", []))
    values: list[str] = []
    descriptions: list[str] = []

    for s in raw_strings:
        lower = s.lower()
        is_prose = (
            len(s) > 42
            or ", " in s
            or ". " in s
            or s.endswith(".")
            or "e.g" in lower
            or "pc/npc" in lower
            or "npc is " in lower
            or "character is " in lower
            or "an enumeration" in lower
            or "used in " in lower
            or "such as " in lower
            or " is " in lower
            or " are " in lower
            or (has_tooltip_ids and s == "Spell casts")
            or len(s.split()) >= 6
        )
        if is_prose:
            descriptions.append(s)
        else:
            values.append(s)

    if not values and raw_strings and not has_tooltip_ids:
        values = list(raw_strings)
        descriptions = []

    return values, descriptions


def build_enum_record(asset: dict[str, Any]) -> dict[str, Any]:
    """Build structured enum definition from a UserDefinedEnum asset record."""
    name = asset_stem(asset["path"])
    values, descriptions = split_enum_strings(asset)
    tooltip_indices = [
        int(m.group(1))
        for ident in asset.get("identifiers", [])
        if (m := re.match(r"^NewEnumerator(\d+)\.ToolTip$", ident))
    ]
    declared_slots = (max(tooltip_indices) + 1) if tooltip_indices else len(values)
    rec: dict[str, Any] = {
        "name": name,
        "path": asset["path"],
        "values": values,
        "enumerator_count": max(len(values), declared_slots),
    }
    if descriptions:
        rec["descriptions"] = descriptions
    return rec


def resolve_datatable_row_struct(
    asset: dict[str, Any],
    uds_index: dict[str, dict[str, Any]],
) -> tuple[str, str]:
    """Resolve DataTable `row_struct` accurately, fixing generic `GameplayTag` collisions."""
    raw_rs = asset.get("row_struct", "") or ""
    if raw_rs and raw_rs not in GENERIC_STRUCTS:
        return raw_rs, "direct"

    dt_stem = asset_stem(asset["path"])
    dt_norm = re.sub(r"^DT_", "", dt_stem).lower().rstrip("s")
    dt_dir_parts = set(Path(asset["path"]).parts[:-1])

    candidates: list[str] = []
    seen: set[str] = set()
    for ref in asset.get("asset_refs", []):
        rname = ref.rsplit("/", 1)[-1]
        if rname in uds_index and rname not in seen:
            seen.add(rname)
            candidates.append(rname)
    for ident in asset.get("identifiers", []):
        if ident in uds_index and ident not in seen:
            seen.add(ident)
            candidates.append(ident)

    if not candidates:
        # CompositeDataTable fallback (e.g., DT_Status_Effects)
        if "Status_Effects" in dt_stem and "F_State_Effects" in uds_index:
            return "F_State_Effects", "inferred_composite"
        return raw_rs or "Unknown", ("generic" if raw_rs else "unresolved")

    def score_candidate(cname: str) -> tuple[int, int, str]:
        uds = uds_index[cname]
        uds_parts = set(Path(uds["path"]).parts[:-1])
        shared_dirs = len(dt_dir_parts & uds_parts)
        cnorm = re.sub(r"^[FS]_", "", cname).lower().replace("_", "")
        dnorm = dt_norm.replace("_", "")
        stem_match = 3 if cnorm == dnorm else (2 if dnorm and (dnorm in cnorm or cnorm in dnorm) else 0)
        main_bonus = 1 if ("Main" in uds["path"] or "/Structures/" in uds["path"] or "/Structs/" in uds["path"]) else 0
        # Penalize generic helper structs
        helper_penalty = -3 if ("GameplayTag_" in cname or "RowHandle" in cname or "Assigned_Attributes" in cname) else 0
        return (stem_match + shared_dirs + main_bonus + helper_penalty, -len(cname), cname)

    best = max(candidates, key=score_candidate)
    return best, "resolved_from_refs"


def build_datatable_record(
    asset: dict[str, Any],
    uds_index: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Build clean DataTable schema record with resolved `row_struct` and fields."""
    name = asset_stem(asset["path"])
    row_struct, resolution = resolve_datatable_row_struct(asset, uds_index)
    ref_structs = sorted({
        r.rsplit("/", 1)[-1]
        for r in asset.get("asset_refs", [])
        if r.rsplit("/", 1)[-1] in uds_index
    })
    uds = uds_index.get(row_struct)
    rec: dict[str, Any] = {
        "name": name,
        "path": asset["path"],
        "asset_class": asset.get("class", "DataTable"),
        "row_struct": row_struct,
        "row_struct_resolution": resolution,
    }
    if uds is not None:
        rec["row_struct_path"] = uds["path"]
        rec["row_struct_fields"] = uds["fields"]
    if ref_structs:
        rec["referenced_structs"] = ref_structs
    if asset.get("gameplay_tags"):
        rec["gameplay_tags"] = asset["gameplay_tags"]
    if asset.get("strings"):
        rec["strings"] = asset["strings"]
    return rec


def build_tag_hierarchy(tags: list[str]) -> dict[str, Any]:
    """Group GameplayTags hierarchically by root domain with nested prefix trees."""
    grouped: dict[str, list[str]] = defaultdict(list)
    for tag in sorted(set(tags)):
        root = tag.split(".", 1)[0]
        grouped[root].append(tag)

    by_root: dict[str, Any] = {}
    for root in sorted(grouped):
        root_tags = grouped[root]
        tree: dict[str, Any] = {}
        for tag in root_tags:
            parts = tag.split(".")
            node = tree
            for seg in parts[1:]:
                node = node.setdefault(seg, {})
        by_root[root] = {
            "count": len(root_tags),
            "tree": tree,
            "tags": root_tags,
        }
    return by_root


def plugin_from_cpp_file(rel_file: str) -> str:
    """Extract UE plugin or module bucket from a relative C++ header path."""
    parts = Path(rel_file).parts
    if len(parts) >= 2 and parts[0] == "Plugins":
        return parts[1]
    return parts[0] if parts else "Game"


def compile_hyper_catalog(scrape: dict[str, Any]) -> dict[str, Any]:
    """Compile Hyper GameDev Suite 2,259 tags, DataTables, and C++ plugin struct catalog."""
    assets = scrape.get("assets", [])
    uds_index = build_uds_index(assets)
    enums = sorted(
        (build_enum_record(a) for a in assets if a.get("class") == "UserDefinedEnum"),
        key=lambda e: e["path"],
    )
    datatables = sorted(
        (
            build_datatable_record(a, uds_index)
            for a in assets
            if a.get("class") in ("DataTable", "CompositeDataTable")
        ),
        key=lambda d: d["path"],
    )

    all_tags = sorted(set(scrape.get("all_gameplay_tags", [])))
    by_root = build_tag_hierarchy(all_tags)

    cpp_src = scrape.get("cpp_source", {})
    plugins: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(
        lambda: {"structs": [], "classes": [], "enums": []}
    )
    featured_hyperfps_structs: dict[str, Any] = {}

    for st in cpp_src.get("structs", []):
        plg = plugin_from_cpp_file(st.get("file", ""))
        plugins[plg]["structs"].append(st)
        if st.get("name", "").startswith("FHyperFPS") or st.get("name") == "FAnimNode_HyperFPS":
            featured_hyperfps_structs[st["name"]] = st

    for cls in cpp_src.get("classes", []):
        plg = plugin_from_cpp_file(cls.get("file", ""))
        plugins[plg]["classes"].append(cls)

    for en in cpp_src.get("enums", []):
        plg = plugin_from_cpp_file(en.get("file", ""))
        plugins[plg]["enums"].append(en)

    plugins_sorted = {
        k: {
            "struct_count": len(v["structs"]),
            "class_count": len(v["classes"]),
            "enum_count": len(v["enums"]),
            "structs": sorted(v["structs"], key=lambda x: x.get("name", "")),
            "classes": sorted(v["classes"], key=lambda x: x.get("name", "")),
            "enums": sorted(v["enums"], key=lambda x: x.get("name", "")),
        }
        for k, v in sorted(plugins.items())
    }

    return {
        "schema": "foreplay.hyper_tags_and_tables_catalog/0.1",
        "source_scrape": "docs/ports/hyper-gamedev-suite/deep_uasset_scrape.json",
        "project": scrape.get("project", {}),
        "summary": {
            "total_gameplay_tags": len(all_tags),
            "root_domain_count": len(by_root),
            "datatable_count": len(datatables),
            "data_table_assets": sum(1 for d in datatables if d["asset_class"] == "DataTable"),
            "composite_data_table_assets": sum(1 for d in datatables if d["asset_class"] == "CompositeDataTable"),
            "user_defined_struct_count": len(uds_index),
            "user_defined_enum_count": len(enums),
            "cpp_struct_count": len(cpp_src.get("structs", [])),
            "cpp_class_count": len(cpp_src.get("classes", [])),
            "cpp_enum_count": len(cpp_src.get("enums", [])),
        },
        "gameplay_tags": {
            "total": len(all_tags),
            "by_root_domain": by_root,
            "all_tags": all_tags,
        },
        "datatables": datatables,
        "user_defined_structs": dict(sorted(uds_index.items())),
        "user_defined_enums": enums,
        "cpp_plugin_catalog": {
            "featured_motion_settings": featured_hyperfps_structs.get("FHyperFPSMotionSettings"),
            "hyperfps_structs": dict(sorted(featured_hyperfps_structs.items())),
            "plugins": plugins_sorted,
        },
    }


def compile_moores_catalog(scrape: dict[str, Any]) -> dict[str, Any]:
    """Compile Moore's RPG 84 UserDefinedEnums, 44 DataTables, and 8 MPCs."""
    assets = scrape.get("assets", [])
    uds_index = build_uds_index(assets)
    enums = sorted(
        (build_enum_record(a) for a in assets if a.get("class") == "UserDefinedEnum"),
        key=lambda e: e["path"],
    )
    datatables = sorted(
        (
            build_datatable_record(a, uds_index)
            for a in assets
            if a.get("class") == "DataTable"
        ),
        key=lambda d: d["path"],
    )

    mpcs: list[dict[str, Any]] = []
    for a in assets:
        if a.get("class") != "MaterialParameterCollection":
            continue
        name = asset_stem(a["path"])
        params = [
            ident for ident in a.get("identifiers", [])
            if ident not in MPC_BOILERPLATE_IDS and ident != name
        ]
        mpcs.append({
            "name": name,
            "path": a["path"],
            "parameters": params,
        })
    mpcs.sort(key=lambda m: m["path"])

    return {
        "schema": "foreplay.moores_enums_and_datatables_catalog/0.1",
        "source_scrape": "docs/ports/moores-rpg/deep_uasset_scrape.json",
        "project": scrape.get("project", {}),
        "summary": {
            "user_defined_enum_count": len(enums),
            "datatable_count": len(datatables),
            "material_parameter_collection_count": len(mpcs),
            "user_defined_struct_count": len(uds_index),
        },
        "user_defined_enums": enums,
        "datatables": datatables,
        "material_parameter_collections": mpcs,
        "user_defined_structs": dict(sorted(uds_index.items())),
    }


def compile_voyager_catalog(scrape: dict[str, Any]) -> dict[str, Any]:
    """Compile Voyager FPS 80 DataTables, 11 BehaviorTrees, 15 IMCs, and 16 SaveGame schemas."""
    assets = scrape.get("assets", [])
    uds_index = build_uds_index(assets)

    datatables = sorted(
        (
            build_datatable_record(a, uds_index)
            for a in assets
            if a.get("class") == "DataTable"
        ),
        key=lambda d: d["path"],
    )

    behavior_trees: list[dict[str, Any]] = []
    for a in assets:
        if a.get("class") != "BehaviorTree":
            continue
        name = asset_stem(a["path"])
        refs = a.get("asset_refs", [])
        k2 = a.get("k2_nodes", [])
        blackboard = next((r.rsplit("/", 1)[-1] for r in refs if "/BB_" in r or r.rsplit("/", 1)[-1].startswith("BB_")), "")
        services = sorted({r.rsplit("/", 1)[-1] for r in refs if "Service" in r or r.rsplit("/", 1)[-1].startswith("BTS")} | {n for n in k2 if n.startswith(("BTService", "BTS_"))})
        tasks = sorted({r.rsplit("/", 1)[-1] for r in refs if "Task" in r or r.rsplit("/", 1)[-1].startswith("BTT")} | {n for n in k2 if n.startswith(("BTTask", "BTT_"))})
        decorators = sorted({r.rsplit("/", 1)[-1] for r in refs if "Decorator" in r or r.rsplit("/", 1)[-1].startswith("BTD")} | {n for n in k2 if n.startswith(("BTDecorator", "BTD_"))})
        eqs_queries = sorted({r.rsplit("/", 1)[-1] for r in refs if "EQS_" in r or "/EQS/" in r})
        bb_keys = [
            ident for ident in a.get("identifiers", [])
            if ident not in {"ArithmeticOperation", "BasicOperation", "BlackboardAsset", "BlackboardKey", "BlackboardKeySelector", "BoundGraph", "BTCompositeChild", name}
            and not ident.startswith(("BT_", "BB_"))
        ]
        behavior_trees.append({
            "name": name,
            "path": a["path"],
            "blackboard": blackboard,
            "services": services,
            "tasks": tasks,
            "decorators": decorators,
            "eqs_queries": eqs_queries,
            "blackboard_keys_and_fields": bb_keys,
            "asset_refs": refs,
        })
    behavior_trees.sort(key=lambda b: b["path"])

    imcs: list[dict[str, Any]] = []
    for a in assets:
        if a.get("class") != "InputMappingContext":
            continue
        name = asset_stem(a["path"])
        refs = a.get("asset_refs", [])
        mapped_actions = sorted({
            r.rsplit("/", 1)[-1]
            for r in refs
            if r.rsplit("/", 1)[-1].startswith("IA_")
        } | {
            ident for ident in a.get("identifiers", [])
            if ident.startswith("IA_")
        })
        bound_keys = sorted({
            ident for ident in a.get("identifiers", [])
            if ident in UE_KEY_NAMES or ident.startswith(("Gamepad_", "Mouse", "Touch"))
        })
        imcs.append({
            "name": name,
            "path": a["path"],
            "mapped_actions": mapped_actions,
            "bound_keys": bound_keys,
            "asset_refs": refs,
        })
    imcs.sort(key=lambda m: m["path"])

    savegames: list[dict[str, Any]] = []
    for a in assets:
        if a.get("parent") != "SaveGame":
            continue
        name = asset_stem(a["path"])
        raw_ids = a.get("identifiers", [])
        fields = [
            ident for ident in raw_ids
            if ident not in SAVEGAME_BOILERPLATE_IDS
            and ident != name
            and ident != f"{name}_C"
            and not ident.endswith("_Value")
            and not GUID_DASHED_RE.match(ident)
            and not ident.startswith(("Array_", "CallFunc_", "Boolean", "Add_"))
        ]
        linked_structs = {}
        for cand in list(fields) + [r.rsplit("/", 1)[-1] for r in a.get("asset_refs", [])]:
            if cand in uds_index:
                linked_structs[cand] = uds_index[cand]["fields"]
        savegames.append({
            "name": name,
            "path": a["path"],
            "parent": a.get("parent"),
            "properties_and_fields": fields,
            "linked_save_structs": linked_structs,
            "asset_refs": a.get("asset_refs", []),
        })
    savegames.sort(key=lambda s: s["path"])

    savegame_structs = {
        k: v for k, v in sorted(uds_index.items())
        if "SaveGame" in v["path"] or k.startswith("SaveGame")
    }

    return {
        "schema": "foreplay.voyager_datatables_catalog/0.1",
        "source_scrape": "docs/ports/voyager-fps/deep_uasset_scrape.json",
        "project": scrape.get("project", {}),
        "summary": {
            "datatable_count": len(datatables),
            "behavior_tree_count": len(behavior_trees),
            "input_mapping_context_count": len(imcs),
            "savegame_schema_count": len(savegames),
            "savegame_struct_count": len(savegame_structs),
            "user_defined_struct_count": len(uds_index),
        },
        "datatables": datatables,
        "behavior_trees": behavior_trees,
        "input_mapping_contexts": imcs,
        "savegame_schemas": savegames,
        "savegame_structs": savegame_structs,
        "user_defined_structs": dict(sorted(uds_index.items())),
    }


def write_json(path: Path, payload: dict[str, Any]) -> int:
    """Serialize deterministically with indentation and return byte size."""
    path.parent.mkdir(parents=True, exist_ok=True)
    rendered = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    path.write_text(rendered, encoding="utf-8")
    return len(rendered.encode("utf-8"))


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Compile saved deep UE scrapes into runtime JSON catalogs"
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="Foreplay repository root (default: parent of scripts/)",
    )
    args = parser.parse_args()
    root = args.root.resolve()

    jobs = [
        (
            root / "docs/ports/hyper-gamedev-suite/deep_uasset_scrape.json",
            root / "templates/hyper-rpg/hyper_2259_tags_and_tables.json",
            compile_hyper_catalog,
            "hyper",
        ),
        (
            root / "docs/ports/moores-rpg/deep_uasset_scrape.json",
            root / "templates/moores-rpg/moores_enums_and_datatables.json",
            compile_moores_catalog,
            "moores",
        ),
        (
            root / "docs/ports/voyager-fps/deep_uasset_scrape.json",
            root / "templates/voyager-fps/voyager_datatables_catalog.json",
            compile_voyager_catalog,
            "voyager",
        ),
    ]

    for src_path, dst_path, compiler, label in jobs:
        with src_path.open("r", encoding="utf-8") as f:
            scrape = json.load(f)
        compiled = compiler(scrape)
        nbytes = write_json(dst_path, compiled)
        print(f"[{label}] {dst_path.relative_to(root)} ({nbytes / 1024:.1f} KB) summary={compiled['summary']}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
