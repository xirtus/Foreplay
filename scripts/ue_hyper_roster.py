#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Resolve the placed Player Manager pad contracts from private K2 records."""
import argparse
import hashlib
import json

from ue_city_properties import require
from ue_hyper_exhibit import verified_packages, objects
from ue_motion_mount import write

LEVEL = "LI_OMF_Player_Manager"
PREFIX = "BP_InteractionPad_"
CALLS = {
    "ActiveSession": "Server_Start Session",
    "EndSession": "Server_End Session",
    "StartWaitingForStart": "Server_Start Waiting For Start Timer",
    "BalancePlayer": "Server_Try Join Team",
    "BalanceTeams": "Server_Balance Teams",
    "CleanupTeams": "Server_Cleanup Empty Teams",
    "CreateTeam": "Event Create Team With Automatic Name",
    "JoinSpecificTeam": "Server_Switch Player From Team",
    "LeaveTeam": "Server_Remove Player From Team",
    "RemoveSpecificTeam": "Server_Remove Team",
    "SwitchTeam": "Server_Switch Player From Team",
    "AddScoreToPlayer": "Server_Add Score To Player",
    "AddScoreToTeam": "Server_Add Score To Team",
    "RemoveScoreFromTeam": "Server_Remove Score From Team",
}
PARTY = ("CreateParty", "JoinParty", "LeaveParty")


def cook():
    names = [LEVEL, "GS_PlayerManager", "AC_GS_TeamManager", "AC_GS_ScoreManager", "AC_PS_Team"]
    pads = (*CALLS, *PARTY, "SwitchBalanceTeams", "Base")
    root, sha, src = verified_packages(names + [PREFIX + name for name in pads])

    def values(name):
        return objects(src[name]).values()

    def defaults(name):
        row, = [d for o, d in values(name) if o["name"].startswith("Default__")]
        return row

    sphere, = [d for o, d in values(PREFIX+"Base") if o["name"] == "Interact_Area_Sphere_GEN_VARIABLE"]
    require(sphere["RelativeLocation"] == [0, 0, 110] and sphere["SphereRadius"] == 100, "pad extent")
    for pad in pads[:-1]:
        nodes = list(values(PREFIX+pad))
        require(any("BeginOverlap" in d.get("EventReference", {}).get("MemberName", "")
                    and "Interact_Area_Sphere" in d.get("CustomFunctionName", "") for _, d in nodes), pad)
        calls = [(d["FunctionReference"].get("MemberName"), o) for o, d in nodes
                 if o["class"] == "K2Node_CallFunction" and "FunctionReference" in d]
        if pad in PARTY:
            require([k for k, _ in calls] == ["PrintString"]
                    and any(p["name"] == "InString" and p["default"] == "NOT CONNECTED"
                            for p in calls[0][1]["pins"]), "party logic changed")
        elif pad in CALLS:
            invoked = [o for k, o in calls if k == CALLS[pad]]
            require(len(invoked) == (2 if pad == "SwitchTeam" else 1)
                    and all(any(p["name"] == "execute" and p["links"] for p in o["pins"])
                            for o in invoked), pad)
        else:
            require(any(o["class"] == "K2Node_VariableSet"
                        and d["VariableReference"]["MemberName"] == "Should Balance Teams"
                        for o, d in nodes), "balance toggle")

    # The level's GameState overrides the generic manager's two-team cap.
    component, = [d for o, d in values("GS_PlayerManager")
                  if o["name"] == "AC_GS_TeamManager_GEN_VARIABLE"]
    teams = defaults("AC_GS_TeamManager") | component
    require(teams["Assign New Player To Team"] and teams["Max Teams"] == 4
            and teams["Max Team Balance Difference"] == 1, "team settings")
    mode, = [m["mode"] for m in json.loads((root / "scene/world.json").read_bytes())["maps"]
             if m["name"] == LEVEL and m["id"] == 5661]
    require(mode == "GM_PlayerManager_C", "unexpected mode")
    require(defaults("AC_PS_Team")["Own Team Index"] == -1, "initial assignment")
    score = defaults("AC_GS_ScoreManager")
    table = {tag["tag"]: n for tag, n in score["Game Score Multipliers"]}
    require(score["Score Multiplier"] == 1., "unsupported scale")
    entries = {}
    for obj, d in values(LEVEL):
        if not obj["class"].startswith(PREFIX):
            continue
        pad = obj["class"][len(PREFIX):-2]
        require(pad in pads[:-1], "unknown player pad")
        value = d.get("Team Index", d.get("Team Index To Remove", 0))
        if pad == "AddScoreToPlayer":
            value = table[d["Score Source To Add"]["tag"]]
        elif pad == "AddScoreToTeam":
            value = defaults(PREFIX+pad)["Score to Add"]
        elif pad == "RemoveScoreFromTeam":
            value = -defaults(PREFIX+pad)["Score to Remove"]
        entries[obj["id"]] = [pad, value]
    require(len(entries) == 28 and sum(k in PARTY for k, v in entries.values()) == 5, "pad coverage")
    return root, dict(version=1, property_sha256=sha, entries=entries,
                      initial=teams["Amount Of Teams To Create Initially"],
                      auto=teams["Assign New Player To Team"], maximum=teams["Max Teams"], members=teams["Max Team Members"],
                      balance=teams["Should Balance Teams"], difference=teams["Max Team Balance Difference"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--write", action="store_true")
    args = cli.parse_args()
    root, payload = cook()
    result = root / "roster.json"
    blob = (json.dumps(payload, sort_keys=True)+"\n").encode()
    if args.write:
        write(result, blob)
    require(result.read_bytes() == blob, "stale player manager")
    print("Verified 23 manager actions and five disconnected party pads", hashlib.sha256(blob).hexdigest())
