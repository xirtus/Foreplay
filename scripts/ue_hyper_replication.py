#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Verify the four LI_Replication triggers without retaining animation or sound."""
import argparse
from contextlib import closing
import hashlib
import json
from pathlib import Path
import sqlite3

from ue_hyper_exhibit import verified_packages, objects
from ue_city_properties import require
from ue_motion_mount import write


def build(save):
    names = ["LI_Replication", "BP_Trigger_Animation", "BP_Trigger_Latent_Montage",
             "BP_Trigger_Sound", "BP_Trigger_Spawn"]
    root, sha, records = verified_packages(names)
    level, animation, montage, sound, spawn = [objects(records[k]) for k in names]
    triggers = []
    for index in range(41, 45):
        component = level[level[index][1]["Box"]][1]
        require(component["OnComponentBeginOverlap"][0]["object"] == index, "begin overlap")
        triggers.append([component["RelativeLocation"], component["BoxExtent"]])
    calls = {d.get("FunctionReference", {}).get("MemberName") for g in (animation, montage, sound, spawn)
             for _, d in g.values()}
    require({"IsServer", "Initialize Multicast Animation", "Initialize Attach Sound",
             "Server: Spawn Actor", "Server: Destroy Spawned actor", "Is Actor Spawned"} <= calls, "trigger roles")

    def pin(node, name):
        value, = [p for p in node[0]["pins"] if p["name"] == name]
        return value

    require(pin(spawn[13], "Target Socket Name")["default"] == "head"
            and pin(spawn[13], "Auto Cleanup After Finished")["default"] == "false"
            and pin(spawn[13], "Attach To Component")["default"] == "true"
            and pin(spawn[13], "Static Mesh Relative Transform")["links"][0][0] == 16
            and pin(spawn[16], "Location")["default"] == "3.000000,0.000000,-5.000000"
            and pin(spawn[16], "Rotation")["default"] == "0, 0, 0"
            and pin(spawn[16], "Scale")["default"] == "0.300000,0.300000,0.300000"
            and pin(montage[27], "Play Rate")["default"] == "1.000000", "attached item and montage")
    with closing(sqlite3.connect((root/"reference/index.sqlite").as_uri()+"?mode=ro&immutable=1", uri=True)) as db:
        for i, node, field, target in [(1, animation[10], "Animation To Play", 1992),
                                       (2, montage[27], "Montage To Play", 1977), (3, sound[11], "Sound", 5860)]:
            index = pin(node, field)["default_object"]
            row, = db.execute("SELECT path FROM files WHERE id=?", (target,))
            require(index < 0 and records[names[i]]["imports"][-index-1][-1] == Path(row[0]).stem,
                    "mismatched local cue")
    result = dict(schema=1, property_sha256=sha, triggers=triggers)
    payload = json.dumps(result, sort_keys=True, separators=(",", ":")).encode()
    if save:
        write(root/"replication.json", payload)
    require((root/"replication.json").read_bytes() == payload, "stale triggers")
    print("Verified 4 replication sensors", len(payload), hashlib.sha256(payload).hexdigest())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    build(args.write)
