#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Validate the placed manager, alternate village, text map and control pairs.
Store only mount-local anchor bindings and one private text display. Default
invocation verifies the previously generated output.
"""
import argparse
import hashlib
import json
import math
from ue_city_properties import require
from ue_hyper_exhibit import verified_packages, objects
from ue_motion_mount import write


def compile_bindings():
    base, control, manager, original, variant, text = names = (
        "BP_InteractionPad_Base", "BP_Example_LevelInstanceControl", "LI_Level_Instance_Manager",
        "LI_HyperVillage_Example", "LI_HyperVillage_02_Example", "LI_Level_Instance_Text_Sample")
    archive, sha, packages = verified_packages(names)
    values = objects(packages[manager])
    code = objects(packages[control])
    require({"Multicast_Load Level Instance", "Multicast_Unload Level Instance", "Multicast_UnloadWorldInstances",
             "EnableControl", "FinishRequest", "K2_GetComponentLocation", "K2_GetComponentRotation"} <= {
                d.get("FunctionReference", {}).get("MemberName") for _, d in code.values()}, "unsupported control")
    sphere, = [d for o, d in objects(packages[base]).values() if o["name"] == "Interact_Area_Sphere_GEN_VARIABLE"]
    require(sphere["RelativeLocation"] == [0, 0, 110] and sphere["SphereRadius"] == 100, "trigger changed")
    default, = [v for o, v in code.values() if o["name"].startswith("Default__")]
    require(default["CanExecute"] and values[103][1]["WorldAsset"][1] == original, "initial instance")
    anchors = []
    targets = [(text, None, 35), (variant, original, 36), (None, text, 33), (original, variant, 34)]
    for index, (unload, load, partner) in enumerate(targets, 33):
        _, d = values[index]
        require(d["PartnerControl"] == partner and d.get("CanExecute", True) == (index >= 35), "pair")
        for level, action in ((unload, "Unload"), (load, "Load")):
            require(d.get(action+"Requested", False) == bool(level), "operation")
            if level:
                require(d["LevelTo"+action]["WorldAsset"][1] == level, "level")
        if index == 36:
            require(d["LoadAsTemporaryPackage"] and len(d["PlacedInstancesToUnload"]) == 1, "placed swap")
        anchor = values[d["LoadAnchor"]][1]
        require(anchor["AttachParent"] == d["RootComponent"], "invalid anchor")
        root = values[d["RootComponent"]][1]
        angle = math.radians(root["RelativeRotation"][1])
        x, y, z = anchor["RelativeLocation"]
        origin = root["RelativeLocation"]
        position = [origin[0]+x*math.cos(angle)-y*math.sin(angle), origin[1]+x*math.sin(angle)+y*math.cos(angle), origin[2]+z]
        require(all(abs(a-b)<0.01 for a,b in zip(position, [-450,150,-40] if index%2==0 else [-450,-1200,105])),
                "unexpected placement")
        require(abs(root["RelativeRotation"][1]+anchor["RelativeRotation"][1])<0.01, "rotation")
        anchors.append([x, y, z])
    message = objects(packages[text])[11][1]
    require(message["WorldSize"] == 78 and message["HorizontalAlignment"] == "EHTA_Center", "label")
    return archive, dict(schema=1, property_sha256=sha, anchors=anchors, text=message["Text"][-1])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    opts = parser.parse_args()
    root, value = compile_bindings()
    path = root/"village.json"
    payload = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    if opts.write:
        write(path, payload)
    require(payload == path.read_bytes(), "stale instance contract")
    print("Verified 4 paired controls and 3 instance targets", len(payload), hashlib.sha256(payload).hexdigest())
