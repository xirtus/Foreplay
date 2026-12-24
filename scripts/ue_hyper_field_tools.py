#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Check Hyper field-equipment links. Keep the tool bindings private."""
import argparse
from contextlib import closing
import json
import math
import sqlite3

from ue_gameplay_rules import function, load_selected, one, receipt, require
from ue_hyper_items import DOC, STORE, data, key

TOOLS = ("Fishing_Rod", "Watering_Can", "Fertilizer", "Plant_Cure")
PROFILES = ("Lyra", "GASP", "FPS")
BINDINGS = {f"DA_{profile}_AttachInfo_{name}" for profile in PROFILES for name in TOOLS}


def vector(d, field, default=0):
    value = d.get(field, [default] * 3)
    require(len(value) == 3 and all(math.isfinite(v) and abs(v) < 500 for v in value),
            "invalid attachment vector")
    return value


def assemble(db):
    tables, packages = load_selected(DOC, STORE, BINDINGS | {
        "DT_Equipment", "BP_Equipment_Farming", "BP_Equipment_Fishing",
        "AC_CH_Farming_Abstract", "AC_CH_Fishing_Abstract"})
    def table(name):
        return one(t["rows"] for t in tables if t["schema"] == name)
    equipment = table("F_Equipment")
    imports = packages["DT_Equipment"]["imports"]
    inspection = json.loads((STORE / "scene/inspection.json").read_bytes())
    interactions = json.loads((STORE / "interactions.json").read_bytes())
    def mesh_id(path, kind):
        return one(row[0] for row in db.execute(
            "select id from files where package=? and class=?", (path.casefold(), kind)))
    def refs(name):
        return {function(o) for o in packages[name]["objects"] if function(o)}
    require(not refs("AC_CH_Farming_Abstract") and
            {"Initialize Try add Water", "Initialize Try Cure Plant", "Initialize Try add Fertilizer"}
            <= refs("BP_Equipment_Farming"), "farming hooks")
    require({"Start Primary Action", "Stop Primary Action"} <= refs("BP_Equipment_Fishing")
            and {"On Fish Caught", "On Rod Casted", "On Fish Hooked"}
            <= refs("AC_CH_Fishing_Abstract"), "fishing hooks")
    require(not table("F_Plant") and not any(t["schema"]=="F_Fish" for t in tables),
            "revisit crop/fish tables")
    tree_files = db.execute("select class from files where path like '%/TreeCutting/%'").fetchall()
    require(tree_files == [("MaterialFunction",)], "revisit tree cutting")
    rows = {}
    for name in TOOLS:
        row = data(equipment[name])
        eq = row["Equip"]
        uid = key(name)
        rod = name == TOOLS[0]
        role = "Fishing" if rod else "Farming"
        tag = f"Items.Equipment.{role}.{name}"
        require(eq["EquipmentActorClass"][1] == f"BP_Equipment_{role}_C" and
                eq["Equipatthisslot"] == "E_Equipment_Slots::NewEnumerator8" and
                row["Generic"]["EquipmentType"]["tag"] == tag and
                row["Generic"]["LinkedInventoryItem"]["RowName"] == name,
                "equipment join")
        item = data(table("F_Item")[name])["GenericAttributes"]
        require(tag in item["GameplayTag"]["tags"] and item["DefaultItemAction"]["tag"]=="ItemAction.Equip",
                "equip action")
        if rod:
            ref = eq["SkeletalMesh"][0]
            animated = mesh_id(ref, "SkeletalMesh")
            mesh = inspection[uid]
            require(eq["UsesSkeletalMesh"] and mesh == mesh_id(
                ref.rsplit("/",1)[0]+"/SM_Fishing_Rod","StaticMesh"), "rod preview companion")
        else:
            animated = None
            mesh = mesh_id(eq["StaticMesh"][0], "StaticMesh")
        with (STORE / f"scene/meshes/{mesh}.fpm").open("rb") as f:
            require(f.read(8)==b"FPUE5MSH", "missing tool export")
        sockets = {}
        for profile, index in row["EquipmentPosition"]:
            name_profile = profile["tag"].removeprefix("EquipmentProfile.")
            expected = f"DA_{name_profile}_AttachInfo_{name}"
            require(-len(imports)<=index<0 and imports[-index-1][-1] == expected and
                    name_profile not in sockets, "wrong equipment profile")
            pkg = packages[expected]
            attrs = data(one(o for o in pkg["objects"] if o["class"] == pkg["primary"]))
            transform = attrs.get("Socket Offset", {})
            sockets[name_profile] = dict(joint=attrs["Attach Socket"],
                position=vector(transform, "Location"), rotation=vector(transform, "Rotation"),
                scale=vector(transform, "Scale", 1))
        require(sockets.keys()==set(PROFILES), "missing profile")
        rows[uid] = dict(mesh=mesh, skeletal=animated, profiles=sockets)
    for i in range(2):
        rig = (STORE/f"motion/outfit{i}.fpa").read_bytes()
        require(all(d["profiles"]["Lyra"]["joint"].encode() in rig for d in rows.values()),
                "missing mannequin tool socket")
    flows = {"Farmer": TOOLS[1:], "Fisher": (TOOLS[0], "Raw_Fish", "Cooked_Fish"),
             "Woodcutter": ("Wooden_Log","Wooden_Plank"),
             "General_Goods_Merchant": ("Wooden_Log",)}
    for shop, names in flows.items():
        require(interactions["vendors"][f"BP_Vendor_Child_{shop}_C"] == key(shop) and
                all(interactions["stock"][key(shop)].get(key(n),0)>0 for n in names), "vendor stock")
    for shop in ("Woodcutter","General_Goods_Merchant"):
        require(interactions["stock"][key(shop)][key("Wooden_Log")]==1,"lumber supply changed")
    recipes=json.loads((STORE/"items.json").read_bytes())["recipes"]
    for src,dst,n,q in [("Raw_Fish","Cooked_Fish",1,1),("Wooden_Log","Wooden_Plank",2,4)]:
        r=recipes[key(dst)]
        cost=one(r["inputs"])
        require(cost["id"]==key(src) and cost["quantity"]==n and r["output"]["id"]==key(dst)
                and r["output"]["quantity"]==q and r["known"] and r["seconds"]==5, "recipe link")
    return rows, dict(tools=len(rows), profiles=len(PROFILES), bindings=len(BINDINGS),
        wearable_bodies=2, slot_groups=1, vendor_offers=sum(map(len,flows.values())),
        station_recipes=2, static_companions=1, crop_rows=0, fish_tables=0,
        tree_material_functions=len(tree_files))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write",action="store_true")
    mode.add_argument("--verify",action="store_true")
    options=parser.parse_args()
    path = (STORE/"reference/index.sqlite").resolve().as_uri()
    with closing(sqlite3.connect(path+"?mode=ro&immutable=1",uri=True)) as db:
        db.execute("pragma trusted_schema=off")
        rows, counts = assemble(db)
    receipt(STORE,DOC/"field-tools.json","foreplay.field-tools/1",
        {"field-tools.json": json.dumps(rows,sort_keys=True,separators=(",",":")).encode()},
        counts,options.write)
