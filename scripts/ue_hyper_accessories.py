#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Rigid mannequin accessories and their concrete inventory grants."""
import argparse
from collections import Counter
from contextlib import closing
import gzip
import json
import sqlite3

from ue_gameplay_rules import load_selected, one, receipt, require
from ue_hyper_field_tools import vector
from ue_hyper_items import DOC, STORE, data, key

SKELETON = "Content/Hyper/Locomotion/Chars/Mannequin_UE5/Meshes/SK_Mannequin.uasset"
ATTACH = "DA_Lyra_AttachInfo_"
SPECIAL = {"Backpack", "BackpackExtraSlots", "Cowboy_Hat", "Necklace", "Ring"}


def skeleton():
    # The GASP mannequin uses a different package with the same basename.
    # load_selected already verifies the complete property stream digest.
    with gzip.open(STORE / "properties/properties.jsonl.gz") as f:
        packages = [json.loads(line) for line in f if SKELETON.encode() in line[:256]]
    objects = one(p for p in packages if p["path"] == SKELETON)["objects"]
    return [data(o) for o in objects if o["class"] == "SkeletalMeshSocket"]


def assemble(db):
    tables, packages = load_selected(DOC, STORE, {"DT_Equipment"} | {ATTACH+n for n in SPECIAL})
    slots = json.loads((STORE / "motion/wearable-slots.json").read_bytes())
    interactions = json.loads((STORE / "interactions.json").read_bytes())
    sockets = skeleton()
    items = one(t["rows"] for t in tables if t["schema"] == "F_Item")
    equipment = one(t["rows"] for t in tables if t["schema"] == "F_Equipment")
    imports = packages["DT_Equipment"]["imports"]
    grants = {"Maximum Inventory Weight": "weight", "Additional Inventory Slots": "slots"}
    groups = {"Backpack": 6, "Necklace": 7, "Ring_l": 8, "Head": 3}
    enums = {6: "NewEnumerator11", 7: "NewEnumerator5", 8: "NewEnumerator6", 3: None}
    models = {}
    clothing = set()
    for name, raw in equipment.items():
        row = data(raw)
        g, eq = row["Generic"], row["Equip"]
        uid = key(name)
        tag = g["EquipmentType"].get("tag", "")
        if not tag.startswith("Items.Equipment.Wearable."):
            continue
        if tag.startswith("Items.Equipment.Wearable.Example."):
            clothing.add(uid)
            if slots.get(uid)==3:
                require("Equipatthisslot" not in eq, "changed head default")
            continue
        item = data(items[name])
        require(g["LinkedInventoryItem"]["RowName"] == name and
                {"ItemAction.Equip","ItemAction.Unequip"} <= {a["tag"] for a in item["GenericAttributes"]["ItemActions"]},
                "accessory item link")
        mesh = one(r[0] for r in db.execute(
            "select id from files where class='StaticMesh' and package=?",
            (eq["StaticMesh"][0].casefold(),)))
        with (STORE / f"scene/meshes/{mesh}.fpm").open("rb") as f:
            require(f.read(8)==b"FPUE5MSH", "missing accessory export")
        idx = one(i for profile,i in row["EquipmentPosition"] if profile["tag"]=="EquipmentProfile.Lyra")
        require(-len(imports)<=idx<0, "accessory reference")
        pkg = packages[imports[-idx-1][-1]]
        attached = data(one(o for o in pkg["objects"] if o["class"]==pkg["primary"]))
        require("Socket Offset" not in attached, "compose nonidentity child offset")
        joint = attached["Attach Socket"]
        socket = one(s for s in sockets if s["SocketName"].casefold()==joint.casefold())
        group = groups[joint]
        require(eq.get("Equipatthisslot","").split("::")[-1] == (enums[group] or ""), "slot mismatch")
        require("RelativeScale" not in socket, "changed socket scale")
        local = dict(joint=socket["BoneName"],position=vector(socket,"RelativeLocation"),
                     rotation=vector(socket,"RelativeRotation"), scale=[1,1,1])
        capacity = dict(weight=0,slots=0)
        attrs=item.get("AssignedAttributes",{}).get("PersistentAttributes",{}).get("Attributes",[])
        for attr in attrs:
            name_tag = attr["GameplayTag"]["tag"]
            for suffix,field in grants.items():
                if name_tag=="Attribute.Persistent.Character."+suffix:
                    amount=attr["Attribute"]["Added"]
                    require(amount==int(amount) and amount>0, "unexpected inventory grant")
                    capacity[field]=int(amount)
        vendor="Tanner" if group in (3,6) else "Jewelry"
        require(interactions["stock"][interactions["vendors"][f"BP_Vendor_Child_{vendor}_C"]].get(uid,0)>0, "missing mounted offer")
        models[uid]=dict(group=group, **capacity,
            model=dict(mesh=mesh,skeletal=None,profiles={"Lyra":local}))
    require(clothing == slots.keys() and len(clothing)==30 and len(models)==7,"wearable coverage")
    require(sorted((v["slots"],v["weight"]) for v in models.values())==
            [(0,0)]*5+[(0,100),(10,0)],"inventory grants changed")
    slots_used = Counter(v["group"] for v in models.values())
    require(slots_used == {3: 1, 6: 2, 7: 2, 8: 2}, "unexpected accessory sockets")
    meshes = {v["model"]["mesh"] for v in models.values()}
    packs = {v["model"]["mesh"] for v in models.values() if v["group"] == 6}
    require(len(meshes) == 6 and len(packs) == 1, "changed accessory mesh sharing")
    return models, dict(garments=len(clothing), accessories=len(models), sockets=len(slots_used),
                        inventory_grants=sum(bool(v["slots"] or v["weight"]) for v in models.values()),
                        static_meshes=len(meshes))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write",action="store_true")
    mode.add_argument("--verify",action="store_true")
    options=parser.parse_args()
    path=(STORE / "reference/index.sqlite").resolve().as_uri()
    with closing(sqlite3.connect(path+"?mode=ro&immutable=1",uri=True)) as db:
        db.execute("pragma trusted_schema=off")
        rows, counts=assemble(db)
    receipt(STORE, DOC/"accessories.json","foreplay.accessories/1",
            {"accessories.json":json.dumps(rows,sort_keys=True,separators=(",",":")).encode()},
            counts,options.write)
