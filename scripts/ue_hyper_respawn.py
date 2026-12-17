#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Extract the LI_Respawn arena exhibit from verified local gameplay properties."""
import argparse
import hashlib
import json

from ue_city_properties import require
from ue_hyper_exhibit import verified_packages, objects
from ue_motion_mount import write


def cook():
    names = ("BP_InteractionPad_Base", "BP_InteractionPad_Switch_Arena", "BP_InteractionPad_Respawn",
             "AC_PC_Respawn_Manager_Arena", "WBP_RespawnSelection_Arena", "AC_GM_Respawn_Arena",
             "E_Player_Spawn_Type", "LI_Respawn")
    root, sha, records = verified_packages(names)
    packages = {k: objects(v) for k, v in records.items()}
    base, select, restart, manager, ui, logic, modes, level = [packages[n] for n in names]

    def trace(graph, ids, event, call):
        require(graph[ids[0]][1]["EventReference"]["MemberName"] == event
                and graph[ids[-1]][1]["FunctionReference"]["MemberName"] == call, "arena event")
        for a, b in zip(ids, ids[1:]):
            require(any(pin["category"] == "exec" and pin["direction"] == 1
                        and any(link[0] == b for link in pin["links"]) for pin in graph[a][0]["pins"]),
                    "arena event edge")

    trace(select, (17, 22, 20, 21, 9), "ReceiveActorBeginOverlap", "Server_Set Spawn Type")
    trace(restart, (14, 13, 18, 16, 10), "ReceiveActorBeginOverlap", "Client_Initiate Respawn")
    require(manager[109][1]["EventReference"]["MemberName"] == "Client_Initiate Respawn"
            and manager[213][1]["VariableReference"]["MemberName"] == "Time To Automatically Respawn"
            and any(p["name"] == "Time To Automatically Respawn" and p["links"][0][0] == 213
                    for p in manager[94][0]["pins"])
            and ui[31][1]["FunctionReference"]["MemberName"] == "Server_Spawn Player Arena"
            and ui[95][1]["VariableReference"]["MemberName"] == "Time To Automatically Respawn",
            "countdown graph")
    require(any(d.get("FunctionReference", {}).get("MemberName") == "Array_Random"
                and logic[o["outer"]][0]["name"] == "Get Random Spawn Location By Type"
                for o, d in logic.values()), "arena spawn selection")
    enum, = [dict(d["DisplayNameMap"]) for _, d in modes.values() if "DisplayNameMap" in d]
    require(enum["NewEnumerator0"][-1] == "FreeForAll" and enum["NewEnumerator1"][-1] == "Team",
            "arena spawn modes")

    def mode(k, team):
        if k.endswith("::NewEnumerator0"):
            return -1
        require(k.endswith("::NewEnumerator1") and team in (0, 2), "unsupported team")
        return team

    pad, = [d for o, d in base.values() if o["name"] == "Interact_Area_Sphere_GEN_VARIABLE"]
    require(pad["RelativeLocation"][:2] == [0, 0], "offset pad")
    settings, = [d for o, d in manager.values() if o["name"].startswith("Default__")]
    defaults = select[3][1]
    pads, targets = {}, {}
    for index, (o, d) in level.items():
        if o["class"] in ("BP_InteractionPad_Switch_Arena_C", "BP_InteractionPad_Respawn_C"):
            sph, props = level[d["Interact_Area_Sphere"]]
            require(sph["outer"] == index and sph["class"] == "SphereComponent"
                    and props["AttachParent"] == d["RootComponent"]
                    and not set(props).intersection(("RelativeLocation", "RelativeScale3D", "SphereRadius")),
                    "unexpected arena pad")
            pads[index] = (mode(d.get("Mode To Switch To", defaults["Mode To Switch To"]),
                                d.get("Team To Switch To", defaults["Team To Switch To"]))
                           if o["class"] == "BP_InteractionPad_Switch_Arena_C" else None)
        elif o["class"] == "BP_Respawn_Location_Arena_C":
            comp, cfg = level[d["AC_Respawn_Location_Arena"]]
            require(comp["outer"] == index and comp["class"] == "AC_Respawn_Location_Arena_C"
                    and cfg.get("Is Active", True), "arena target")
            targets[index] = mode(cfg["Spawn Type"], cfg.get("Team", 0))
    require(set(pads.values()) == {None, -1, 0, 2} and len(pads) == 4
            and sorted(targets.values()) == [-1, -1, 0, 0, 2, 2], "arena count")
    return root, dict(property_sha256=sha, pads=pads, targets=targets, radius=pad["SphereRadius"],
                      height=pad["RelativeLocation"][2], delay=settings["Time To Automatically Respawn"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    directory, payload = cook()
    out = directory / "arena.json"
    cooked = (json.dumps(payload, sort_keys=True)+"\n").encode()
    if args.write:
        write(out, cooked)
    require(out.read_bytes() == cooked, "stale local arena")
    print("Verified 4 arena pads and 6 points", hashlib.sha256(cooked).hexdigest())
