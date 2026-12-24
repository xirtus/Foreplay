#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Compile LI_Network and LI_OMF_Session_Manager local preview controls.
No user accounts, session names, hosts or online credentials are consumed.
"""
import argparse
import hashlib
import json
from ue_city_properties import require
from ue_hyper_exhibit import verified_packages, objects
from ue_motion_mount import write


def build():
    names = ("LI_Network", "BP_Example_GameSettingsControl", "BP_Cube_Spawner",
             "LI_OMF_Session_Manager", "BP_Example_SessionControl", "BP_Example_SessionReadout",
             "AC_Example_SessionPreview", "AC_GS_SessionManager_Base", "BP_Button_Base")
    root, sha, packages = verified_packages(names)
    network, setting, display, clock, button, readout, preview, timer, base = [
        objects(packages[name]) for name in names]

    def default(records):
        value, = [d for o, d in records.values() if o["name"].startswith("Default__")]
        return value

    def calls(records):
        return {d.get("FunctionReference", {}).get("MemberName") for _, d in records.values()}

    def pin(records, index, name):
        p, = [p for p in records[index][0]["pins"] if p["name"] == name]
        return p["default"]

    require("Send Game Settings" in calls(setting) and
            {"RefreshCubeDisplay", "ClearInstances", "AddInstance"} <= calls(display),
            "local game display actions")
    require(pin(setting, 13, "Max") == "5" and pin(display, 37, "bWorldSpace") == "false" and
            pin(display, 32, "B") == "5" and pin(display, 35, "Z") == "0" and
            display[22][1]["BodyInstance"]["CollisionEnabled"].endswith("::NoCollision"),
            "cube inputs")
    values = []
    for actor in range(24, 28):
        d = network[actor][1]
        require(d["Display"] == 23, "game settings target")
        values.append(d.get("Count", default(setting)["Count"]))
    require(values == [5, 1, 3, 0] and network[23][1]["DisplayedCubeCount"] == 0, "count controls")
    require({"Server_Start Waiting For Start Timer", "Server_Start Session", "Server_Pause Session",
             "Server_Resume Session", "Server_End Session"} <= calls(button) and
            {"K2_PauseTimerHandle", "K2_UnPauseTimerHandle", "Start Session", "End Session"} <= calls(timer)
            and "RefreshReadout" in calls(readout), "session actions")
    require(clock[37][1]["SessionPreview"] == 1 and
            clock[1][0]["class"] == "AC_Example_SessionPreview_C" and
            not default(preview)["Use Game Duration Setting"], "preview binding")
    trigger, = [d for o, d in base.values() if o["class"] == "BoxComponent" and "BoxExtent" in d]
    controls = []
    for actor in range(31, 37):
        d = clock[actor][1]
        require(d["Use Triggerbox to excecute button"] and d["PreviewStation"] == 37 and
                clock[d["Trigger"]][1]["OnComponentBeginOverlap"][0]["object"] == actor, "trigger")
        controls.append([d.get("Action", default(button)["Action"]),
                         d.get("ActiveDuration", default(button)["ActiveDuration"])])
    result = dict(schema=1, property_sha256=sha,
                  cube=dict(counts=values, label=network[201][1]["RelativeLocation"],
                            pitch=float(pin(display, 60, "B")), offset=float(pin(display, 61, "B")),
                            scale=list(map(float, pin(display, 36, "Scale").split(",")))),
                  session=dict(actions=controls, step=default(timer)["Session Time Tick"],
                               waiting=default(preview)["Default Waiting For Start Time"],
                               duration=default(preview)["Default Session Time"],
                               half=trigger["BoxExtent"], center=trigger["RelativeLocation"]))
    return root/"exhibits.json", json.dumps(result, sort_keys=True, separators=(",", ":")).encode()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    path, payload = build()
    if args.write:
        write(path, payload)
    require(payload == path.read_bytes(), "stale preview controls")
    print("Verified four count and six session controls", len(payload), hashlib.sha256(payload).hexdigest())
