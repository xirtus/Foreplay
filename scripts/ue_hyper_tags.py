#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Recover Hyper's mounted tag routing, map aliases and placed identity facts."""
import argparse
from collections import Counter
from contextlib import closing
import gzip
import hashlib
import json
from pathlib import Path
import re
import sqlite3

from ue_gameplay_rules import (enum_names, function, linked, literal, load_selected,
                               nodes, one, pin, receipt, require, values)
from ue_hyper_items import DOC, STORE, data, key
from ue_hyper_quest import capture, tags_report

SCHEMA = "foreplay.tag_mapper/1"
PREFIX = "BP_TagMap_Generator_"
GENERATORS = {"Items", "StatusEffects", "Building", "Recipes", "Equipment", "Farming",
              "Quest", "Dialogues", "Guides", "RadialPings"}
EXCLUDE = re.compile(r"weapon|ammo|ammunition|rifle|pistol|melee|grenade|bullet|gun|combat|"
                     r"explosive|knife|projectile|rocket|sniper|sword|arrow|dagger|bomb", re.I)


def vocabulary(root):
    raw = gzip.decompress((STORE / "properties/quest-tags.json.gz").read_bytes())
    source = json.loads((DOC / "quest-evidence.json").read_bytes())
    require(hashlib.sha256(raw).hexdigest() == source["tag_data_sha256"], "configuration digest")
    config = json.loads(raw)
    if root:
        require(config == json.loads(json.dumps(capture(root))), "tag archive differs from live Config")
        main = root / "Config/DefaultGameplayTags.ini"
        parts = list((root / "Config/Tags").glob("*.ini"))
        require(len(parts) == 53, "config file count")
        for paths, expected in [([main], (74, 6)), (parts, (2136, 11))]:
            counts = Counter()
            for path in paths:
                b = path.read_bytes()
                s = b.decode("utf-16" if b.startswith(b"\xff\xfe") else "utf-8-sig")
                counts.update(re.findall(r"(?m)^\s*\+?GameplayTag(List|Redirects)=", s))
            require((counts["List"], counts["Redirects"]) == expected, "config directive counts")
    stats = tags_report(config)
    names = {".".join(tag.lower().split(".")[:i+1]) for tag in config["tags"]
             for i in range(tag.count(".")+1)}
    require(all(s.isascii() for s in names), "registry uses ASCII normalization")
    aliases = [(a, b) for a, b in config["redirects"] if b.lower() in names]
    missing = [a for a, b in config["redirects"] if b.lower() not in names]
    require(len(aliases) == stats["resolved"] and len(missing) == 2, "changed redirect graph")
    return config["tags"], aliases, missing, names, stats


def generator_fields(pkg, kind):
    graph = nodes(pkg, "Generate Tag Map")
    macro = one(n for n in graph.values() if n["class"] == "K2Node_MacroInstance")
    node = linked(graph, macro, "Current Gameplay Tag")
    if kind == "Items":
        require(node["class"] == "K2Node_GetArrayItem" and literal(node, "Dimension 1") == "0",
                "item primary index")
        node = linked(graph, node, "Array")
        require(function(node) == "BreakGameplayTagContainer", "item container split")
        node = linked(graph, node, "GameplayTagContainer")
    fields = []
    while node["class"] == "K2Node_BreakStruct" and len(fields) < 4:
        fields.append(one(p["name"] for p in node["pins"] if p["direction"] and p["links"]).split("_")[0])
        source = one(p for p in node["pins"] if not p["direction"] and p["links"])
        node = linked(graph, node, source["name"])
    require(fields and node == macro, "unrecognized tag generator")
    return fields[::-1]


def check_graphs(packages):
    p = packages["AC_GS_TagMapper"]
    category = nodes(p, "Get Category From Tag")
    compare = one(n for n in category.values() if function(n) == "MatchesTag")
    require(literal(compare, "bExactMatch") == "false", "hierarchical category")
    require(linked(category, compare, "TagOne")["class"] == "K2Node_VariableGet", "category input")
    branch = linked(category, compare, "ReturnValue")
    require(literal(linked(category, branch, "then"), "Found") == "true", "first matching category")
    for suffix in ("", " Explicit"):
        calls = Counter(function(n) for n in nodes(p, "Tag To Row Handle"+suffix).values())
        require(calls["Map_Find"] == 2 and calls["Get Category From Tag"] == int(not suffix),
                "category and exact lookup")
    relation = nodes(packages["BFL_Actor_Identifier"], "Get Relationship Status Between Actors")
    exact = [literal(n, "bExactMatch") for n in relation.values() if function(n) == "HasAnyTags"]
    require(exact == ["true"] * 3, "affiliation uses exact intersections")
    labels = enum_names(packages["E_RelationshipStatus"])
    decisions = {function(linked(relation, n, "Condition")):n for n in relation.values()
                 if n["class"] == "K2Node_IfThenElse"}
    for test, edge, outcome in [("BooleanOR", "then", "Friendly"), ("HasAnyTags", "then", "Enemy"),
                                ("HasAnyTags", "else", "Neutral")]:
        result = linked(relation, decisions[test], edge)
        require(labels[literal(result, "ReturnValue")] == outcome, "relationship decision")
    closest = nodes(packages["BFL_Generic"], "Get Closest Actor From Array")
    calls = {function(n) for n in closest.values()}
    require({"GetSquaredDistanceTo", "Less_DoubleDouble", "Sqrt"} <= calls, "nearest selector")


def identities(world, names):
    actors = {(a["owner"], a["id"]): a for m in world["maps"] for a in m["actors"]}
    require(sum(len(m["actors"]) for m in world["maps"]) == len(actors) ==
            len({a["guid"] for a in actors.values()}) == 10445, "source actor GUIDs")
    paths = {m["source"].replace("/game/", "content/")+".umap":m["id"] for m in world["maps"]}
    found = []
    player = None
    # load_selected independently checks the entire property stream digest.
    with gzip.open(STORE / "properties/properties.jsonl.gz") as f:
        for line in f:
            if b'AC_Actor_Identifier_C' not in line:
                continue
            package = json.loads(line)
            path = package["path"]
            for obj in package["objects"]:
                if obj["class"] != "AC_Actor_Identifier_C":
                    continue
                v = data(obj)
                identity = v.get("Actor ID", {}).get("tag")
                team = v.get("Own Affiliations", {}).get("tags", [])
                if not team and not identity:
                    continue
                if path.lower() not in paths and Path(path).stem != "PC_GDS-C":
                    continue
                groups = [v.get(k+" Affiliations", {}).get("tags", []) for k in ["Own","Friendly","Enemy"]]
                require(all(t.lower() in names for g in groups for t in g)
                        and (not identity or identity.lower() in names), "unregistered identity")
                record = dict(tag=identity, groups=groups)
                if Path(path).stem == "PC_GDS-C":
                    require(player is None, "duplicate player")
                    player = record
                else:
                    a = actors[paths[path.lower()], obj["outer"]]
                    found.append(dict(guid=a["guid"], **record))
    require(player and len(found) == 8, "placed identities")
    return player, found


def permitted(tag):
    if EXCLUDE.search(tag):
        return False
    return not tag.startswith("Items.Equipment.") or tag.split(".")[2] in {
        "Wearable", "Building", "Farming", "Fishing"}


def assemble(db, root):
    tags, aliases, missing, names, stats = vocabulary(root)
    tables, packages = load_selected(DOC, STORE, {PREFIX+k for k in GENERATORS} | {
        "GS_GDS-C", "DT_Status_Effects", "AC_GS_TagMapper", "BFL_Generic",
        "BFL_Actor_Identifier", "E_RelationshipStatus"})
    check_graphs(packages)
    world = json.loads((STORE / "scene/world.json").read_bytes())
    props = json.loads((DOC / "property-index.json").read_bytes())
    require(world["property_sha256"] == props["uncompressed_sha256"], "stale mounted scene")
    player, actors = identities(world, names)
    maps = {m["source"]:m for m in world["maps"]}
    aliases_map = {}
    for name, raw in one(t for t in tables if t["schema"] == "F_Playable_Maps")["rows"].items():
        path, level, _ = data(raw)["Map"]["WorldAsset"]
        m = maps[path.lower()]
        require(level == m["name"], "map alias target")
        aliases_map[name] = m["id"]
    state = packages["GS_GDS-C"]
    order = one(data(o)["TagMapper Objects"] for o in state["objects"] if o["class"] == "AC_GS_TagMapper_C")
    kinds = [state["imports"][-i-1][-1].removeprefix(PREFIX).removesuffix("_C") for i in order]
    kinds = [k for k in kinds if k in GENERATORS]
    require(set(kinds) == GENERATORS and len(kinds) == len(GENERATORS), "unexpected generator order")
    schemas = {Path(t["path"]).stem:t["rows"] for t in tables}
    composite = packages["DT_Status_Effects"]
    children = one(data(o)["ParentTables"] for o in composite["objects"] if o["class"]=="CompositeDataTable")
    schemas["DT_Status_Effects"] = {}
    for ref in children:
        rows = schemas[composite["imports"][-ref-1][-1]]
        require(schemas["DT_Status_Effects"].keys().isdisjoint(rows), "ambiguous composite rows")
        schemas["DT_Status_Effects"].update(rows)
    tables_by_name = {Path(p).stem:i for i,p in db.execute(
        "select id,path from files where class in ('DataTable','CompositeDataTable')")}
    survival = json.loads((STORE / "survival.json").read_bytes())
    icons = survival["icons"]
    mounted = json.loads((STORE / "scene/widgets/layout.json").read_bytes())["images"]
    categories = []
    stats.update(placed_identities=len(actors), map_aliases=len(aliases_map), generators=len(kinds),
                 actor_guids=10445, inspected=0, empty=0, excluded=0, mapped=0, mounted_icons=0, labels=0)
    seen = Counter()
    for kind in kinds:
        p = packages[PREFIX+kind]
        v = data(one(o for o in p["objects"] if o["name"].startswith("Default__")))
        cat = v["Category Tag"]["tag"]
        require(cat.lower() in names, "unknown category")
        table = p["imports"][-v["Data Table"]-1][-1]
        fields = generator_fields(p, kind)
        bound = []
        for row, raw in schemas[table].items():
            stats["inspected"] += 1
            cell = data(raw)
            path = cell
            for field in fields:
                path = path.get(field,{})
            token = (path.get("tags") or [""])[0] if kind == "Items" else path.get("tag","")
            if not token:
                stats["empty"] += 1
                continue
            require(token.lower() in names, "unknown row tag")
            if not permitted(token) or EXCLUDE.search(row):
                stats["excluded"] += 1
                continue
            identifier = key(row)
            label = cell.get("GenericAttributes",{}).get("ItemName") or cell.get("Item_Name") or cell.get("Title")
            if isinstance(label,list):
                label = label[-1]
            if not isinstance(label,str) or not label.strip():
                label = None
            icon = icons.get(identifier) if kind == "Items" else None
            if icon and str(icon) not in mounted:
                icon = None
            if icon:
                require((STORE/f"scene/widgets/{icon}.fpt").is_file(), "missing mounted icon")
            stats["mounted_icons"] += int(bool(icon))
            stats["labels"] += int(bool(label))
            stats["mapped"] += 1
            seen[token] += 1
            bound.append(dict(tag=token, key=identifier, label=label, icon=icon))
        categories.append(dict(category=cat,table=tables_by_name[table], rows=bound))
    item_ids = {row["key"] for c in categories if c["category"] == "Items" for row in c["rows"]}
    pickups = [a["pickup"]["id"] for m in world["maps"] for a in m["actors"] if a.get("pickup")]
    stats.update(shared_keys=sum(n>1 for n in seen.values()), distinct_keys=len(seen),
                 source_pickups=len(pickups), tagged_pickups=sum(id_ in item_ids for id_ in pickups),
                 category_sizes=[len(c["rows"]) for c in categories])
    body = dict(schema=SCHEMA, source=world["property_sha256"], tags=tags, aliases=aliases,
                unresolved=missing, categories=categories, maps=aliases_map, actors=actors, player=player)
    return body, stats


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write",action="store_true")
    mode.add_argument("--verify",action="store_true")
    parser.add_argument("--root", type=Path, help="also compare live Config against the archive")
    args=parser.parse_args()
    path=(STORE / "reference/index.sqlite").resolve().as_uri()
    with closing(sqlite3.connect(path+"?mode=ro&immutable=1",uri=True)) as db:
        db.execute("pragma trusted_schema=off")
        body,counts=assemble(db,args.root)
    receipt(STORE, DOC/"tag-mapper.json",SCHEMA, {
        "tag-mapper.json":json.dumps(body,sort_keys=True,separators=(",",":")).encode()
    },counts,args.write)
