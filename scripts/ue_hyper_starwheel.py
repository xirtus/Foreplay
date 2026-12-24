#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Offline verification of the guide's sealed branch and optional Wayfarer timing profile."""
import argparse
import json

from ue_gameplay_rules import one, receipt, require
from ue_hyper_exhibit import verified_packages
from ue_hyper_guides import assemble as guide
from ue_hyper_items import DOC, STORE, data


def assemble():
    original, counts = guide()
    asset = "DA_Lock_Data_Medieval_Chest"
    puzzle = "BP_LockPick_Medieval_01"
    names = {"LI_Guide", "BP_Lootchest_RPG_Locked", "AC_Lock", asset, puzzle,
             "BP_Lock_Pick_Base", "IM_Lockpick"}
    _, source, packages = verified_packages(names)
    require(source == original["property_sha256"] and
            counts["required_item_matches"] == counts["loot_row_matches"] == 0,
            "Reassess original guide semantics")
    scene = {o["id"]:o for o in packages["LI_Guide"]["objects"]}
    component = scene[data(scene[91])["AC_Lock_Basic"]]
    require(component["outer"] == 91 and component["class"] == "AC_Lock_C"
            and not {"Is Locked", "Can be lockpicked", "Lock Data Asset"} & data(component).keys(),
            "Guide actor overrides")
    inherited = data(one(o for o in packages["BP_Lootchest_RPG_Locked"]["objects"]
                         if o["class"] == "AC_Lock_C"))
    require(inherited["Can be lockpicked"], "Reassess locked archetype")

    comp = packages["AC_Lock"]
    graph = {o["id"]:o for o in comp["objects"]}
    def edge(a, output, b, target):
        return any(src==a and dst==b and
                   any(p["id"]==i and p["name"]==output for p in graph[a]["pins"]) and
                   any(p["id"]==j and p["name"]==target for p in graph[b]["pins"])
                   for src,i,dst,j in comp["pin_links"])
    require(data(graph[131])["FunctionReference"]["MemberName"]=="Has Bypass Tool"
            and edge(330,"Can be lockpicked",206,"Condition")
            and edge(131,"Succes",200,"Condition") and edge(200,"else",158,"execute")
            and edge(200,"then",201,"execute") and edge(138,"then",139,"execute")
            and data(graph[139])["FunctionReference"]["MemberName"]=="Client: Create minigame",
            "Unexpected item gate")

    settings = data(one(packages[asset]["objects"]))
    def ref(name):
        return packages[asset]["imports"][-settings[name]-1][3]
    require(ref("Lock Actor") == puzzle+"_C" and ref("Input Map") == "IM_Lockpick",
            "Unexpected puzzle references")
    context = packages["IM_Lockpick"]
    actions = {context["imports"][-m["Action"]-1][3] for m in
               data(context["objects"][0])["DefaultKeyMappings"]["Mappings"]}
    require(actions == {"IA_EngageLock", "IA_Rotate_Pick", "IA_Cancel_LockPicking"},
            "Training input roles")
    for name, funcs in [("BP_Lock_Pick_Base", {"Generate Solution","Stop Lockpicking"}),
                        (puzzle, {"Generate Solution","Release","Engage Lock","In Tolerance Range"})]:
        require(funcs <= {o["name"] for o in packages[name]["objects"] if o["class"]=="Function"},
                "Missing puzzle roles")
    params = data(one(o for o in packages[puzzle]["objects"] if o["name"]=="Default__"+puzzle+"_C"))
    rates = [params["Prong Rotate Speed"],params["Engage Speed"],params["Release Speed"]]
    levels = [[entry["Pickrange"],entry["Tolerance"],entry["Prongdamage"]]
              for entry in settings["Difficuly Settings"]]
    require(rates == [.5,1,2] and settings["Lockpick Reset Delay"]==1 and
            levels == [[.1,.05,1],[.05,.025,2],[.033333,.015,3],[.025,.0125,4]],
            "Revalidate timing windows")
    return dict(source=source, rates=rates, reset=settings["Lockpick Reset Delay"], levels=levels)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write",action="store_true")
    args = parser.parse_args()
    data_out = json.dumps(assemble(), sort_keys=True, separators=(",",":")).encode()
    receipt(STORE,DOC/"starwheel.json","foreplay.starwheel/1",{"starwheel.json":data_out},
            dict(levels=4,actions=3,required_item_matches=0,loot_rows_resolved=0),args.write)
