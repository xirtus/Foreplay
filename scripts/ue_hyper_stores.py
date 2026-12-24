#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Verify six-slot station inheritance and resolve per-instance AC_Inventory overrides."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

from ue_city_properties import destinations, require, schema_defaults
from ue_hyper_items import data, key
from ue_motion_mount import write


def cook():
    folder, receipt = destinations("hyper-gamedev-suite")
    root = folder.parent
    digest = hashlib.sha256()
    maps = {}
    names_table = json.loads((root / "interactions.json").read_bytes())
    children = {k[:-2] for k in names_table["benches"]} | {"BP_Interact_Location_Child_preserving_bin"}
    checked = set()
    parent = "BP_Interact_Location_Base"
    defaults = {}
    dynamic = False
    names = ("F_Inventory_Container_Settings", "F_Inventory_Slot_Item")
    levels = {"LI_Crafting": 1867, "LI_Hotbar": 1868, "LI_InventorySlot": 1869, "LI_Storage": 1872}
    with gzip.open(folder / "properties.jsonl.gz") as lines:
        for line in lines:
            digest.update(line)
            if b"Inventories To Create" not in line and b"BP_Interact_Location_Child_" not in line[:512] and not any(
                    name.encode() in line[:1024] for name in (*names, "AC_Inventory.uasset")):
                continue
            r = json.loads(line)
            name = Path(r["path"]).stem
            if name == parent or name in children:
                inv, = [data(o) for o in r["objects"] if o["class"] == "AC_Inventory_C"]
                if name == parent:
                    require(inv["Inventories To Create"] == [{"InventorySize": 6}]
                            and inv["Inventory Type"]["tag"] == "InventoryTypes.Storage",
                            "base storage changed")
                else:
                    bases = {i[3] for i in r["imports"] if i[1] == "BlueprintGeneratedClass"
                             and i[3].startswith("BP_Interact_Location")}
                    require(bases == {parent + "_C"} and "Inventories To Create" not in inv,
                            "child storage override")
                checked.add(name)
            if name in names:
                for o in r["objects"]:
                    if o["class"] == "UserDefinedStructEditorData":
                        for k, (_, v) in schema_defaults(o).items():
                            defaults[k.split("_")[0]] = v
            if name == "AC_Inventory":
                obj = {o["id"]: o for o in r["objects"]}
                branch = obj[1901]
                dynamic = (obj[branch["outer"]]["name"] == "Can All Items Be Added"
                           and any(v["name"].startswith("UseDynamicSlotCreation")
                                   and v["links"] and v["links"][0][0] == 1901 for v in obj[686]["pins"])
                           and any(v["name"] == "then" and v["links"][0][0] == 1725 for v in branch["pins"])
                           and any(v["name"] == "All items can be added" and v["default"] == "true"
                                   for v in obj[1725]["pins"]))
            if r["path"].endswith(".umap"):
                for o in r["objects"]:
                    if "Inventories To Create" in data(o):
                        require(name in levels and o["class"] == "AC_Inventory_C", "unknown override")
                        maps[name] = r["objects"]
                        break
    sha = digest.hexdigest()
    require(dynamic and sha == json.loads(receipt.read_bytes())["uncompressed_sha256"]
            == json.loads((root / "fixtures.json").read_bytes())["property_sha256"], "stale inventory")
    items = json.loads((root / "items.json").read_bytes())["items"]
    stores = {}
    for name, exports in maps.items():
        by_id = {o["id"]: o for o in exports}
        for o in exports:
            cfg = data(o).get("Inventories To Create")
            if not cfg:
                continue
            container, = cfg
            owner = by_id[o["outer"]]
            require(o["id"] in data(owner).values() and o["class"] == "AC_Inventory_C", "owner")
            address = f'{levels[name]}/{owner["id"]}'
            require(address not in stores, "duplicate storage")
            stock = []
            for row in container.get("StartingItems", []):
                slot = row["InventorySlotItem"]
                item = key(slot["Item"]["RowName"])
                count = slot.get("Amount", defaults["Amount"])
                require(item in items and 0 < count <= 100000, "invalid supply")
                stock.append([item, count])
            stores[address] = dict(role=owner["class"], items=stock,
                                   size=container.get("InventorySize", defaults["InventorySize"]),
                                   dynamic=container.get("UseDynamicSlotCreation", defaults["UseDynamicSlotCreation"]))
    require(len(stores) == 15 and not defaults["UseDynamicSlotCreation"] and len(children) == 10 and checked == children | {parent}, "storage coverage")
    return root, dict(property_sha256=sha, stores=stores)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    directory, payload = cook()
    out = directory / "stores.json"
    cooked = (json.dumps(payload, sort_keys=True)+"\n").encode()
    if args.write:
        write(out, cooked)
    require(out.read_bytes() == cooked, "stale local supplies")
    print("Verified", len(payload["stores"]), "stores, 10 six-slot classes", hashlib.sha256(cooked).hexdigest())
