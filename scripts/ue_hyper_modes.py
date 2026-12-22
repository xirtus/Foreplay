#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Recheck Hyper's placed modes and abstract roles. No project, recook or network needed."""
import argparse
import gzip
import hashlib
import json
import re
import sqlite3
from collections import Counter
from contextlib import closing

from ue_city_properties import require
from ue_hyper_items import STORE, DOC, data


def one(values):
    result, = values
    return result


def verify():
    meta = json.loads((DOC / "property-index.json").read_bytes())
    world = json.loads((STORE / "scene/world.json").read_bytes())
    packs = {477, 503, 535, 650, 846, 848, 863, 8826, 8828, 8833, 8841, 8843, 9440, 9444, 13429}
    with closing(sqlite3.connect((STORE / "reference/index.sqlite").as_uri() + "?mode=ro&immutable=1",
                                 uri=True)) as db:
        paths = {path: i for i, path in db.execute("SELECT id,path FROM files")
                 if i in packs or 897 <= i <= 907}
    abstract = {"AC_PC_LoadoutManager_Abstract_C", "AC_PC_Guild_Abstract_C",
                "AC_GM_GameMode_Initializer_Abstract_C"}
    tokens = tuple(n.encode() for n in sorted(abstract))
    rows, children, instances = {}, Counter(), Counter()
    props = STORE / "properties"
    digest = hashlib.sha256()
    with gzip.open(props / "properties.jsonl.gz") as stream:
        for line in stream:
            digest.update(line)
            key = line[:512].split(b'"')[3].decode() if line.startswith(b'{"path":"') else ''
            if key not in paths and not any(t in line for t in tokens):
                continue
            row = json.loads(line)
            if key in paths:
                rows[paths[key]] = row
            for obj in row["objects"]:
                cls = obj["class"]
                if cls in abstract and not obj["name"].startswith("Default__"):
                    instances[cls] += 1
                if cls == "Blueprint":
                    parent = data(obj).get("ParentClass", 0)
                    if isinstance(parent, int) and parent < 0:
                        base = row["imports"][-parent-1][3]
                        if base in abstract:
                            children[base] += 1
    require(digest.hexdigest() == meta["uncompressed_sha256"] == world["property_sha256"],
            "incompatible source receipts")
    require(not children and not instances, f"new direct child {children} or component {instances}")
    with gzip.open(props / "tables.json.gz") as stream:
        blob = stream.read()
    require(hashlib.sha256(blob).hexdigest() == meta["tables_sha256"], "table receipt")
    tables = json.loads(blob)
    require(not any(re.match("F_(Guild|Loadout|Class_)", t["schema"]) for t in tables)
            and not one(t["rows"] for t in tables if t["path"].endswith("/DT_Perks.uasset")),
            "new definitions")
    require(not any(re.search("ClassSelect|Guild|Loadout|Rarity", a["class"], re.I)
                    for m in world["maps"] for a in m["actors"]), "placed role actor")

    def objects(i, name):
        return [o for o in rows[i]["objects"] if o["class"] == name]

    def default(i):
        return data(one(o for o in rows[i]["objects"] if o["name"].startswith("Default__")))

    require(not default(503)["Class Definition"] and world["startup"]["GameInstanceClass"] == 503,
            "selected class")
    calls = objects(650, "K2Node_CallFunction")
    require(default(650)["Loadout Index Currently Equipped"] == -1 and
            data(one(calls))["FunctionReference"]["MemberName"].startswith("OnRep_"),
            "loadout logic")
    require(not objects(535, "K2Node_CallFunction"), "guild logic")
    tiers = data(one(objects(846, "PDA_Rarity_C")))["RarityRepresentations"]
    assignments = [data(v)["GenericAttributes"]["Rarity"]["tag"]
                   for t in tables if t["schema"] == "F_Item" for v in t["rows"].values()]
    require(len(tiers) == 5 and assignments == ["None"] * 243, "rarity assignments")
    search = one(o for o in objects(848, "K2Node_CallFunction")
                 if data(o)["FunctionReference"]["MemberName"] == "MatchesTag")
    exact = one(k for k in search["pins"] if k["name"] == "bExactMatch")
    require(exact["default"] == "true" and not exact["links"], "match mode changed")
    require({v["RarityID"]["tag"]: [round(c, 6) for c in v["Color"]] for v in tiers} == {
        "Rarity.Common": [0.7, 0.7, 0.7, 1.0],
        "Rarity.Uncommon": [0.12, 0.82, 0.22, 1.0],
        "Rarity.Rare": [0.05, 0.42, 1.0, 1.0],
        "Rarity.Epic": [0.62, 0.15, 1.0, 1.0],
        "Rarity.Legendary": [1.0, 0.617333, 0.002798, 1.0],
    }, "mounted rarity palette changed")
    require(default(477)["Game Type"]["tag"] == "None", "initializer")
    presets = [data(one(objects(i, "PDA_GameMode_Default_Settings_C")))["GameSettings"]
               for i in range(897, 908)]
    modes = {m["id"]: m["mode_id"] for m in world["maps"] if m["mode_id"] in (9440, 8841)}
    require(modes == {8843: 8841, 9444: 9440, 9445: 9440, 9446: 9440}, "mode placement")
    for i in sorted(set(modes.values())):
        handler = data(one(objects(i, "AC_GM_Respawn_Handler_C")))
        routes = handler["GameType To Respawn Component"]
        tag = handler["Game Type"]["tag"]
        dest = one(ref for game, ref in routes if game["tag"] == tag)
        require(tag == "GameType.Survival" and dest < 0 and
                rows[i]["imports"][-dest-1][3] == "AC_GM_Respawn_OpenWorld_C", "survival routing")
        if i == 9440:
            require(handler["Use Respawn On Beginplay"] is False and
                    handler["Delay To Spawn When Player Joins"] == 0 and
                    handler["Delay Until Respawn Is Possible"] == 0, "startup timing")
    graphs = {o["name"] for o in objects(8826, "EdGraph")}
    require({"Get Random Zone Spawn Location", "Save Spawn Locations"} <= graphs, "zone resolver")
    require(not any(data(o).get("Accessible By All Players") for i in (8828, 8833)
                    for o in objects(i, "AC_Respawn_Location_OpenWorld_C")), "access default")
    names = dict(data(rows[863]["objects"][0])["DisplayNameMap"])
    require([names[f"NewEnumerator{i}"][-1] for i in (0, 1)] == ["Forest", "Beach"], "zone labels")
    public, zones, unverified = {}, {}, set()
    for m in world["maps"]:
        for a in m["actors"]:
            if a["class"] != "BP_Respawn_Location_OpenWorld_C" or a["hidden"]:
                continue
            pkg, actor = a["owner"], a["id"]
            opts = data(one(o for o in objects(pkg, "AC_Respawn_Location_OpenWorld_C")
                            if o["outer"] == actor and o["id"] == a["fields"]["AC_Respawn_Location_OpenWorld"]))
            if opts.get("Is Part Of Zone"):
                zones[(pkg, actor)] = opts["Respawn Zone Type"]
            elif opts.get("Accessible By All Players"):
                public[(pkg, actor)] = opts["Location Name"]
            else:
                unverified.add((pkg, actor))
    require(public == {(8843, 114): "Sleeping bag", (8843, 115): "Single Bed", (9444, 98): "Fernbank Arrival"}
            and unverified == {(13429, 5)}
            and zones == {(8843, e): f"E_Zone_Name::NewEnumerator{(e+1)%2}" for e in range(110, 114)},
            "open world sites")
    return {
        "schema": "foreplay.hyper_role_audit/1", "property_sha256": digest.hexdigest(),
        "maps": len(world["maps"]),
        "12": {"selected_class_fields": 0, "class_tables": 0},
        "17": {"initial_index": -1, "perk_rows": 0, "direct_children": 0, "rep_notify_calls": len(calls)},
        "21": {"representations": len(tiers), "items_with_unset_rarity": len(assignments)},
        "75": {"direct_children": 0, "component_instances": 0, "component_calls": 0,
               "component_event_declarations": len(objects(535, "K2Node_CustomEvent"))},
        "79": {"preset_assets": len(presets), "setting_entries": sum(map(len, presets)),
               "verified_survival_maps": len(modes), "initializer_instances": 0,
               "zone_points": len(zones), "public": len(public), "unverified_access": len(unverified)},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    result = verify()
    path = DOC / "role-audit.json"
    if args.write:
        path.write_text(json.dumps(result, indent=2) + "\n")
    require(result == json.loads(path.read_bytes()), "role receipt changed")
    print(json.dumps(result))
