#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Mount the AC_Crafting on/off, ignition order and fuel timer contract."""
from contextlib import closing
import argparse
import sqlite3
import gzip
import hashlib
import json
from ue_city_properties import require
from ue_hyper_exhibit import verified_packages
from ue_hyper_items import data, key
from ue_hyper_ping import constant, member, pin
from ue_motion_mount import write
from ue_port_archive import decode


def cook():
    names = tuple("BP_Interact_Location_Child_" + n for n in
                  ("Forge", "Campfire", "Cooking_Pot", "Smelter"))
    root, sha, packages = verified_packages(("AC_Crafting", "BML_Inventory_Component") + names)
    graph = {o["id"]: o for o in packages["AC_Crafting"]["objects"]}
    # Several unrelated macros share GraphGuid. Resolve both owner and graph
    # through FObjectImport before checking the component's GetOwner path.
    uri = (root / "reference/index.sqlite").as_uri() + "?mode=ro&immutable=1"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        imports = decode(*db.execute("SELECT metadata,digest FROM objects WHERE id=988").fetchone())["imports"]
    require(imports[109][1:] == ["EdGraph", -11, "Get Inventory Manager"]
            and imports[10][1:] == ["Blueprint", -255, "BML_Inventory_Component"]
            and imports[254][3] == "/Game/" + packages["BML_Inventory_Component"]["path"][8:-7],
            "inventory macro identity")
    macro = {o["id"]: o for o in packages["BML_Inventory_Component"]["objects"]}
    require(macro[4]["name"] == "Get Inventory Manager" and member(macro[7]) == "GetOwner"
            and member(macro[5]) == "GetComponentByClass"
            and pin(macro[5], "self")["links"][0][0] == 7
            and pin(macro[9], "Component")["links"][0][0] == 5, "owner store")
    for node, caller in [(871, 288), (876, 295), (864, 282), (933, 415)]:
        ref = data(graph[node])["MacroGraphReference"]
        require(ref["MacroGraph"] == -110 and ref["GraphBlueprint"] == -11
                and pin(graph[caller], "self")["links"][0][0] == node, "queue store binding")
    settings = data(graph[1])
    raw = gzip.decompress((root / "properties/tables.json.gz").read_bytes())
    book = json.loads((root / "items.json").read_bytes())
    require(hashlib.sha256(raw).hexdigest() == book["tables_sha256"]
            and book["property_sha256"] == sha, "item revision")
    labels = json.loads((root / "interactions.json").read_bytes())
    table, = [t["rows"] for t in json.loads(raw) if t["schema"] == "F_Item"]
    fuels = []
    for slot in settings["Accepted Fuel"]:
        item = slot["Item"]["RowName"]
        rule = data(table[item])["CombustableAttributes"]
        require(rule["IsCombustible"] and slot.get("Amount", 1) == 1, "invalid fuel")
        seconds = rule["Combustionratepersecond"] * settings["Combustion Rate Multiplier"]
        require(seconds == int(seconds) and labels["labels"][key(item)] == item, "burn rate")
        fuels.append((key(item), int(seconds) * 120))
    require(fuels == [(key(k), n * 120) for k, n in
                      (("Coal_Ore", 60), ("Wooden_Log", 60), ("Stick", 15), ("Wooden_Plank", 35))],
            "fuel priority")
    stations = []
    for name in names:
        component, = [data(o) for o in packages[name]["objects"] if o["class"] == "AC_Crafting_C"]
        tag = key(component["Crafting Location Type"]["tag"])
        require(component["Has Turn On Off"] and component["Requires Fuel To Be Turned On"]
                and labels["benches"][name + "_C"] == tag, "station")
        stations.append(tag)
    require(settings["Use Old Fuel When Restarting Crafter"] and
            constant(graph[367], "Time") == constant(graph[963], "B") == .01 and
            pin(graph[367], "bLooping")["default"] == "true", "timer")
    for index, field in [(1128, "Has Turn On Off"), (1129, "Is On"),
                         (1131, "Requires Fuel To Be Turned On"), (1065, "Accepted Fuel"),
                         (1068, "Combustion Rate Multiplier"), (1067, "Current Fuel"),
                         (1070, "Use Old Fuel When Restarting Crafter"),
                         (288, "Remove Item From Any Inventory Automatically"),
                         (289, "K2_IsTimerPausedHandle"), (945, "Multiply_DoubleDouble"),
                         (367, "K2_SetTimerDelegate"), (963, "Subtract_DoubleDouble"),
                         (964, "LessEqual_DoubleDouble"), (369, "Event: Check To Start Fuel Timer"),
                         (366, "Event: Pause Crafting Queue Timer"),
                         (295, "Remove Item From Any Inventory Automatically By Gameplay Tag"),
                         (300, "Add Item To Crafting Queue"),
                         (282, "Try Add Item To Any Inventory Automatically"),
                         (415, "Try Add Item To Any Inventory Automatically")]:
        require(member(graph[index]) == field, field)
    for index, field, other in [
            (878, "LoopBody", 295), (878, "Completed", 691), (875, "execute", 691),
            (875, "Found", 300), (282, "All items added", 545), (930, "LoopBody", 415),
            (620, "Condition", 1128), (622, "Condition", 1129), (623, "Condition", 1131),
            (623, "then", 464), (464, "Fuel Found", 361), (464, "No Fuel Found", 465),
            (596, "Condition", 1070), (595, "Condition", 289), (872, "Array", 1065),
            (872, "LoopBody", 288), (288, "Success", 593), (593, "then", 1222),
            (1223, "Current Fuel", 670), (870, "Inventory Slot Item", 1067),
            (945, "A", 210), (945, "B", 1068), (1224, "Current Fuel Time", 945),
            (1253, "Current Fuel Time", 963), (964, "A", 1253), (625, "Condition", 964),
            (368, "then", 369), (624, "else", 1251), (1251, "then", 366)]:
        require(other in [i for i, _ in pin(graph[index], field)["links"]], field)
    return root, dict(version=1, property_sha256=sha, fuels=fuels, stations=stations)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    root, policy = cook()
    output = root / "fuel.json"
    payload = json.dumps(policy, separators=(",", ":")).encode()
    if not args.verify:
        write(output, payload)
    require(output.read_bytes() == payload, "stale station fuel")
    print("owner queue, refund and output bindings, 4 station tags, four fuels in source order, ticks", [t for _, t in policy["fuels"]])
