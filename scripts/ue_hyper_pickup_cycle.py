#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Bind the three pickup modes placed in LI_PickupRespawn."""
import argparse
import hashlib
import json

from ue_city_properties import require
from ue_hyper_exhibit import verified_packages, objects
from ue_hyper_items import key
from ue_motion_mount import write


def cook():
    names = ("LI_PickupRespawn", "AC_Respawn_Actor_Abstract", "AC_Respawn_Actor_PickupItem",
             "PDA_Respawn", "DA_Respawn_Quick_Testing", "DA_Respawn_Quick_InRadius")
    root, sha, raw = verified_packages(names)
    level, parent, pickup, settings, *_ = [objects(raw[k]) for k in names]
    require(parent[1][1]["Does Respawn"] and any(
        d.get("FunctionReference", {}).get("MemberName") == "Spawn Respawn Actor"
        for _, d in pickup.values()), "respawn class")
    defaults, = [d for o, d in settings.values() if o["name"].startswith("Default__")]
    rows = {}
    for i, (o, d) in level.items():
        if o["class"] != "BP_Pickup_Base_C":
            continue
        component, props = level[d["AC_Respawn_Actor_PickupItem"]]
        require(component["outer"] == i and component["class"] == "AC_Respawn_Actor_PickupItem_C",
                "respawn component")
        slot = d["Inventory Item"]
        row = dict(item=key(slot["Item"]["RowName"]), seconds=0, radius_cm=0)
        require(slot.get("Amount", 1) == 1, "unsupported quantity")
        if props.get("Does Respawn", parent[1][1]["Does Respawn"]):
            ref = props["Respawn_Settings"]
            require(ref < 0, "missing setting reference")
            asset = raw[names[0]]["imports"][-1-ref][-1]
            require(asset in names[-2:], "unknown setting")
            override, = [s for obj, s in objects(raw[asset]).values() if obj["class"] == "PDA_Respawn_C"]
            config = defaults | override
            row["seconds"] = config["Respawn Time"]
            if config.get("Respawn at random point in radius"):
                row["radius_cm"] = config["Random respawn radius"]
        rows[i] = row
    require(len(rows) == 3 and sorted((r["seconds"], r["radius_cm"]) for r in rows.values())
            == [(0, 0), (10, 0), (10, 1000)], "pickup modes")
    return root, dict(property_sha256=sha, pickups=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    directory, payload = cook()
    out = directory / "pickup-cycle.json"
    cooked = (json.dumps(payload, sort_keys=True)+"\n").encode()
    if args.write:
        write(out, cooked)
    require(out.read_bytes() == cooked, "stale pickup schedule")
    print("Verified single, delayed and radius pickups", hashlib.sha256(cooked).hexdigest())
