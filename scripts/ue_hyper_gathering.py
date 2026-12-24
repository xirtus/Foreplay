#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Verify inherited resource defaults, local pickup timers and item links."""
import argparse
from contextlib import closing
import gzip
import json
import sqlite3
from ue_gameplay_rules import one, receipt, require, sha
from ue_hyper_exhibit import verified_packages
from ue_hyper_items import DOC, STORE, data, key

RESOURCE = {
    "BP_Pickup_Child_FlowersAndPlants_Mushrooms": "Mushroom",
    "BP_Pickup_Stick": "Stick",
    "BP_Pickup_Ore_Stone": "Stone",
}
LEVELS = {"LI_Save", "LI_Guide"}
BASE = "BP_Pickup_Base"
COMP = "AC_Respawn_Actor_PickupItem"
POLICY = "DA_Respawn_Moderate"


def assemble(db):
    names = LEVELS | RESOURCE.keys() | {BASE, "BP_Pickup_Log", "BP_Pickup_Child_Physics_NoRespawn",
        "BP_Pickup_Child_NoPhysics_Respawn", "PDA_Respawn", POLICY, "AC_Respawn_Actor_Abstract"}
    _, source, packages = verified_packages(names)
    raw = gzip.decompress((STORE/"properties/tables.json.gz").read_bytes())
    require(sha(raw) == json.loads((DOC/"property-index.json").read_bytes())["tables_sha256"],"table digest")
    tables = json.loads(raw)

    def default(cls):
        return data(one(o for o in packages[cls]["objects"] if o["name"] == f"Default__{cls}_C"))

    def components(cls):
        return [data(o) for o in packages[cls]["objects"] if o["class"] == COMP+"_C"]

    def ancestors(cls):
        if cls == BASE:
            return [cls]
        parent = one(n for n, in db.execute("select parent from files where path=?", (packages[cls]["path"],)))
        require(parent.endswith("_C"), "unresolved parent")
        return ancestors(parent[:-2]) + [cls]

    catalog = json.loads((STORE/"items.json").read_bytes())
    survival = json.loads((STORE/"survival.json").read_bytes())
    world = json.loads((STORE/"scene/world.json").read_bytes())
    require(source == world["property_sha256"] == catalog["property_sha256"] == survival["property_sha256"], "stale archive")
    config = default("PDA_Respawn") | data(one(o for o in packages[POLICY]["objects"]
                                               if o["class"] == "PDA_Respawn_C"))
    enabled = default("AC_Respawn_Actor_Abstract")["Does Respawn"]
    rows = []
    for level in LEVELS:
        scene = one(m for m in world["maps"] if m["name"] == level)
        exports = {o["id"]:o for o in packages[level]["objects"]}
        for a in scene["actors"]:
            cls = a["class"].removesuffix("_C")
            if cls not in RESOURCE:
                continue
            instance = data(exports[a["id"]])
            comp = exports[instance[COMP]]
            require(comp["outer"] == a["id"] and comp["class"] == COMP+"_C", "component owner")
            link = {"Does Respawn":enabled}
            settings = None
            item = {}
            for parent in ancestors(cls):
                item.update(default(parent).get("Inventory Item", {}))
                for variables in components(parent):
                    link.update(variables)
                    if "Respawn_Settings" in variables:
                        settings = packages[parent]["imports"][-1-variables["Respawn_Settings"]][-1]
            link.update(data(comp))
            item.update(instance.get("Inventory Item", {}))
            label = item["Item"]["RowName"]
            uid = key(label)
            require(label == RESOURCE[cls] and item.get("Amount", 1) == 1 and uid in catalog["items"]
                    and not a["hidden"] and not a["pickup"], "pickup inheritance changed")
            mesh = one(p["mesh"] for p in a["parts"] if not p["hidden"])
            require(mesh and (STORE/f"scene/meshes/{mesh}.fpm").is_file(), "missing resource mesh")
            seconds = radius = 0
            if link["Does Respawn"]:
                require(settings == POLICY and "Respawn_Settings" not in data(comp), "changed policy")
                seconds = config["Respawn Time"]
                if config["Respawn at random point in radius"]:
                    radius = config["Random respawn radius"]
            pcg = "PCG Generated Actor" in a["tags"]
            require((pcg, seconds, radius) == ((False,120,1000) if label=="Mushroom" else (True,0,0)),
                    "changed generation mode")
            rows.append(dict(level=scene["id"], export=a["id"], item=uid, kind=a["class"],
                             seconds=seconds, radius_cm=radius))
    rows.sort(key=lambda r:(r["level"],r["export"]))
    require([sum(r["item"] == key(n) for r in rows) for n in ("Stick","Stone","Mushroom")] == [6,2,1],
            "resource census changed")
    camp = catalog["recipes"][key("Campfire")]
    require({a["id"]:a["quantity"] for a in camp["inputs"]} ==
            {key("Stick"):2,key("Stone"):2,key("Fiber"):1} and camp["known"],"recipe")
    require(len(one(t["rows"] for t in tables if t["schema"]=="F_Plant")) == 0
            and not any(t["schema"]=="F_Fish" for t in tables), "revisit farming / fishing")
    return dict(property_sha256=source, resources=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    opt = parser.add_mutually_exclusive_group(required=True)
    opt.add_argument("--write",action="store_true")
    opt.add_argument("--verify",action="store_true")
    args = parser.parse_args()
    path = (STORE/"reference/index.sqlite").resolve().as_uri()
    with closing(sqlite3.connect(path+"?mode=ro&immutable=1", uri=True)) as db:
        db.execute("pragma trusted_schema=off")
        data_out = assemble(db)
    receipt(STORE, DOC/"gathering.json", "foreplay.hyper_gathering/1",
            {"gathering.json":json.dumps(data_out,sort_keys=True,separators=(",",":")).encode()},
            dict(placements=9,pcg_one_time=8,renewable=1,seconds=120,radius_cm=1000),args.write)
    print("Verified 9 placed resources, 8 generated one-time and 1 renewable.")
