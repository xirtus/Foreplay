#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Resolve the supplied Open action, wearable pack and inherited container defaults."""
import argparse
import gzip
import hashlib
import json

from ue_city_properties import require
from ue_hyper_exhibit import verified_packages
from ue_hyper_items import data, key
from ue_hyper_ping import member
from ue_motion_mount import write
from ue_surface_nodes import EXCLUDED


def cook():
    root, sha, packages = verified_packages(("AC_Inventory", "F_Attributes_Container",
                                             "BP_Inventory_Action_Open", "DA_Rarity"))
    raw = gzip.decompress((root / "properties/tables.json.gz").read_bytes())
    book = json.loads((root / "items.json").read_bytes())
    require(hashlib.sha256(raw).hexdigest() == book["tables_sha256"]
            and book["property_sha256"] == sha, "item revision")
    calls = {"BP_Inventory_Action_Open": {7: "Try Create Draggable Inventory"},
             "AC_Inventory": {952: "Create Container With Starting Items",
                              1256: "K2_AttachToActor",
                              1260: "Add Or Remove Inventory Container To Owned Containers"}}
    for name, expected in calls.items():
        graph = {o["id"]: o for o in packages[name]["objects"]}
        for index, fn in expected.items():
            require(member(graph[index]) == fn, fn)
    editor, = [o for o in packages["F_Attributes_Container"]["objects"]
               if o["class"] == "UserDefinedStructEditorData"]
    fields = {v["FriendlyName"]: v["DefaultValue"] for v in data(editor)["VariablesDescriptions"]}
    require(fields["Width"] == "4" and fields["Inventory Size"] == "16"
            and fields["Decay Multiplier"] == "1.000000"
            and fields["Use Dynamic Slot Creation"] == "False", "container defaults")
    table, = [t["rows"] for t in json.loads(raw) if t["schema"] == "F_Item"]
    palette = data(packages["DA_Rarity"]["objects"][0])["RarityRepresentations"]
    require(len(palette) == 5 and len(table) == 243 and all(
        data(v)["GenericAttributes"]["Rarity"]["tag"] == "None" for v in table.values()),
        "recheck assigned rarity")
    packs, allowed = [], []
    for name, v in table.items():
        r = data(v)
        item = r["GenericAttributes"]
        actions = [t["tag"] for t in item.get("ItemActions", [])]
        if "ItemAction.Open" in actions:
            require(r.get("ContainerAttributes") == {"HasAContainer": True}
                    and "ItemAction.Equip" in actions, "openable pack")
            packs.append(name)
        elif ("ItemAction.Transfer" in actions and "ContainerAttributes" not in r
              and not EXCLUDED.search(" ".join([name, str(item.get("Mesh")),
                                                str(item.get("GameplayTag")),
                                                str(item.get("ItemName"))]))):
            allowed.append(key(name))
    require(packs == ["Backpack"], "recheck pack bindings")
    rules = json.loads((root / "food-aging.json").read_bytes())["items"]
    allowed = sorted(i for i in allowed if not rules.get(i) or rules[i] in allowed)
    return root, dict(version=1, property_sha256=sha, item=key(packs[0]), width=4, slots=16,
                      allowed=allowed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    root, policy = cook()
    out = root / "backpack.json"
    payload = json.dumps(policy, separators=(",", ":")).encode()
    if not args.verify:
        write(out, payload)
    require(out.read_bytes() == payload, "stale backpack data")
    print("1 pack, 4x4 cells,", len(policy["allowed"]), "transferable rows, 0/243 assigned rarity")
