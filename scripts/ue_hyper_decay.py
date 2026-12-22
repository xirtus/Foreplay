#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Verify Hyper automatic inventory decay rules. Emit opaque IDs only."""
import argparse
import gzip
import hashlib
import json
from ue_city_properties import schema_defaults, require
from ue_hyper_exhibit import objects, verified_packages
from ue_hyper_items import data, key
from ue_motion_mount import write


def cook():
    names = ("AC_Inventory", "AC_Inventory_Abstract", "BP_Interact_Location_Child_preserving_bin",
             "F_Attributes_Durability", "F_Inventory_Slot_Item", "F_Inventory_Container_Settings")
    root, sha, records = verified_packages(names)
    rules = json.loads((root / "items.json").read_bytes())
    raw = gzip.decompress((root / "properties/tables.json.gz").read_bytes())
    require(hashlib.sha256(raw).hexdigest() == rules["tables_sha256"]
            and rules["property_sha256"] == sha, "inventory source")
    table, = [v for v in json.loads(raw) if v["schema"] == "F_Item"]
    graph, abstract, bin_asset, durability, slot, container = [objects(records[n]) for n in names]

    def defaults(record):
        editor, = [o for o, d in record.values() if o["class"] == "UserDefinedStructEditorData"]
        return {k.split("_")[0]: v for k, (_, v) in schema_defaults(editor).items()}

    def pin(node, name):
        part, = [p for p in graph[node][0]["pins"] if p["name"].split("_")[0] == name]
        return part

    def edge(node, name, dest):
        return any(v[0] == dest for v in pin(node, name)["links"])

    for node, method in [(989, "RandomFloatInRange"), (986, "K2_SetTimerDelegate"),
                         (1367, "Multiply_DoubleDouble"), (958, "Subtract_DoubleDouble"),
                         (957, "Subtract_IntInt"), (959, "LessEqual_DoubleDouble")]:
        require(graph[node][1]["FunctionReference"]["MemberName"] == method, "decay operation")
    require(edge(986, "Time", 989) and float(pin(989, "Min")["default"]) == .9
            and float(pin(989, "Max")["default"]) == 1.1, "decay timer")
    require(edge(715, "Automaticdecayamountperinterval", 3290) and edge(1367, "A", 3290)
            and edge(1367, "B", 3714) and edge(1367, "C", 711)
            and edge(958, "B", 1367) and edge(959, "A", 958)
            and edge(3288, "Option 1", 957) and pin(957, "B")["default"] == "1"
            and edge(765, "Automaticdestroywhenzerodurability", 2004)
            and edge(765, "Spawnitemwhendestroyed", 2654), "durability branch")
    rate = "Decay multiplier for All inventories"
    require([d[rate] for o, d in abstract.values() if rate in d] == [1.]
            and [d[rate] for o, d in bin_asset.values() if rate in d] == [.25]
            and defaults(container)["DecayMultiplier"] == 1., "container rate")
    base, amount = defaults(durability), defaults(slot)["Amount"]
    items = {}
    for name, row in table["rows"].items():
        cfg = base | data(row).get("DurabilityAttributes", {})
        if not cfg["Hasautomaticdecayininventory"]:
            continue
        require(cfg["HasDurability"] and not cfg["Hasdecayduetouse"]
                and cfg["MaxDurability"] == 100. and cfg["Automaticdecayamountperinterval"] == .1,
                "unsupported food timing")
        if not cfg["Automaticdestroywhenzerodurability"]:
            require(name == "Milk", "unexpected non-destructive food row")
            continue
        spoil = None
        if cfg["Spawnitemwhendestroyed"]:
            output, = cfg["Itemtospawn"]
            require(output.get("Amount", amount) == 1, "unsupported yield")
            spoil = key(output["Item"]["RowName"])
            require(spoil in rules["items"], "invalid spoil result")
        items[key(name)] = spoil
    require(len(items) == 39 and sum(bool(v) for v in items.values()) == 6, "food coverage")
    return root, dict(property_sha256=sha, version=1, ticks=120000, preserved_rate=4, items=items)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    root, payload = cook()
    blob = (json.dumps(payload, sort_keys=True)+"\n").encode()
    out = root / "food-aging.json"
    if args.write:
        write(out, blob)
    require(out.read_bytes() == blob, "stale food aging")
    print("Verified 39 destructive inventory rows, 6 byproducts, one non-destructive exclusion",
          hashlib.sha256(blob).hexdigest())
