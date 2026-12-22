#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Resolve the two tagged Hyper save doors and both return references.
Includes the World Partition external door and player start. Verifies the
archive locally without launching a game or reading the original installation.
"""
import argparse
import hashlib
import json
from ue_city_properties import require
from ue_hyper_exhibit import verified_packages, objects
from ue_motion_mount import write


def build():
    home, cave, field = "LI_Save", "Map_Save_Cave_Blockout", "Map_Save_WorldPartition"
    door, transit = "BP_TransferPlayerToLevel_Base", "AC_TransferPlayerToLevel"
    external_gate, external_spawn = "AFU1A82AM4OHJ4W11AXMZW", "0DCMFRRYBDSAUEFRAZS566"
    root, sha, pkgs = verified_packages([home, cave, field, door, transit, external_gate, external_spawn])

    def calls(name):
        return {d.get("FunctionReference", {}).get("MemberName") for _, d in objects(pkgs[name]).values()}

    require({"IsStandalone", "Client_Create Confirmation Dialogue", "Try transfer player to level"} <= calls(door)
            and {"Resolve Destination Map", "Prepare Level Transfer", "Open Level By Name And State"} <= calls(transit),
            "unsupported transfer path")
    sphere, = [d for o, d in objects(pkgs[door]).values() if o["name"] == "CanInteractSphere_GEN_VARIABLE"]
    travel = []
    tags = ("TransferLevel", "WorldPartition")
    for level, package, export, target, tag, start_pkg, start, destination in (
            (8875, home, 85, cave, 0, cave, 36, 8872),
            (8875, home, 86, field, 1, external_spawn, 4, 8873),
            (8872, cave, 37, home, 0, home, 79, 8875),
            (8873, external_gate, 2, home, 1, home, 80, 8875)):
        scene = objects(pkgs[package])
        gate, fields = scene[export]
        component, route = scene[fields["AC_TransferPlayerToLevel"]]
        spawn, point = objects(pkgs[start_pkg])[start]
        trigger = scene[fields["CanInteractSphere"]][1]
        require(gate["class"] == door+"_C" and component["class"] == transit+"_C"
                and route["Level to Open"][1] == target and route["TargetPlayerStartName"] == tags[tag]
                and spawn["class"] == "BP_PlayerStart_TransferPlayerToLevel_C" and point["Spawn Tag"] == tags[tag]
                and not set(trigger).intersection(("RelativeScale3D", "RelativeLocation", "SphereRadius")),
                "invalid tagged transfer")
        travel.append([level, export, destination, start])
    logs = [o["id"] for o, d in objects(pkgs[cave]).values() if o["class"] == "BP_Pickup_Base_C"]
    require(logs == [32, 33, 34, 35], "cave pickup identity")
    cfg = dict(schema=1, property_sha256=sha, travel=travel, logs=logs,
               center=sphere["RelativeLocation"], radius=sphere["SphereRadius"]*min(sphere["RelativeScale3D"]))
    return root/"transfers.json", json.dumps(cfg, sort_keys=True, separators=(",", ":")).encode()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    path, payload = build()
    if args.write:
        write(path, payload)
    require(payload == path.read_bytes(), "stale transfer controls")
    print("Verified two destination and two return gates, four cave pickups", len(payload), hashlib.sha256(payload).hexdigest())
