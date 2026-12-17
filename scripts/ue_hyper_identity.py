#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Recover the displayed version and console grammar from private graph records.

Mirrors BP_GameInstance_Base.Get Game Version, WBP_GameVersion.Get_Version_Text,
BFL_Generic.Set Float Precision and BFL_Console_Command_Manager. The config
network protocol version is independent of the title screen version.
"""

import argparse
import json
import hashlib

from ue_city_properties import require
from ue_hyper_exhibit import objects, verified_packages
from ue_hyper_ping import pin, member
from ue_motion_mount import write


def build(save):
    names = [
        "BP_GameInstance_Base",
        "BP_GameInstance_HOI",
        "BFL_Generic",
        "WBP_GameVersion",
        "WBP_Startup",
        "WBP_MainMenu_Main",
        "AC_GS_ConsoleCommandManager_Abstract",
        "BFL_Console_Command_Manager",
        "WBP_Chat_Panel",
    ]
    root, sha, records = verified_packages(names)
    base, hoi, generic, version, start, menu, abstract, commands, chat = [
        objects(records[k]) for k in names
    ]

    def field(nodes, i, k):
        return pin(nodes[i][0], k)

    def linked(nodes, i, k, target):
        require(
            [v[0] for v in field(nodes, i, k)["links"]] == [target],
            "changed widget link",
        )

    v = base[3][1]["Game Version"]
    stage = base[3][1].get("Current Release Stage", "")
    require(
        v == 5.0
        and not stage
        and set(hoi[3][1]).isdisjoint({"Game Version", "Current Release Stage"})
        and "BP_GameInstance_Base_C" in {t[-1] for t in records[names[1]]["imports"]},
        "instance version",
    )
    linked(base, 82, "Release Stage", 121)
    linked(base, 82, "Current Game Version", 120)
    require(
        member(base[120][0]) == "Game Version"
        and member(base[121][0]) == "Current Release Stage",
        "settings",
    )
    linked(generic, 257, "ReturnValue", 258)
    require(
        member(generic[257][0]) == "Conv_DoubleToString"
        and field(generic, 258, "Delimiter")["default"] == "."
        and member(generic[259][0]) == "GetSubstring"
        and field(generic, 259, "StartIndex")["default"] == "0",
        "precision conversion",
    )
    linked(generic, 259, "Length", 776)
    linked(generic, 259, "ReturnValue", 292)
    linked(generic, 292, "ReturnValue", 293)
    (binding,) = version[21][1]["Bindings"]
    require(
        binding["FunctionName"] == "Get_Version_Text"
        and binding["PropertyName"] == "Text",
        "widget binding",
    )
    require(
        member(version[7][0]) == "Set Float Precision"
        and field(version, 7, "Length")["default"] == "2",
        "digits",
    )
    linked(version, 7, "InFloat", 15)
    linked(version, 11, "version", 7)
    linked(version, 11, "Result", 13)
    pattern = field(version, 11, "Format")["default_text"][-1]
    require(
        pattern.splitlines() == ["{Release Stage} ", "v: {version}"], "version label"
    )
    panels = []
    for nodes in (start, menu):
        slots = []
        for node, props in nodes.values():
            if node["class"] != "WBP_GameVersion_C":
                continue
            panel = nodes[props["Slot"]][1]
            layout = panel["LayoutData"]
            require(
                panel["Content"] == node["id"]
                and layout["Anchors"] == {"Minimum": [1.0, 1.0], "Maximum": [1.0, 1.0]}
                and layout["Alignment"] == [1.0, 1.0],
                "version anchor",
            )
            slots.append(
                [
                    layout["Offsets"].get(k, 0.0)
                    for k in ["Left", "Top", "Right", "Bottom"]
                ]
            )
        require(len(slots) == 2 and slots[0] == slots[1], "template and live slots")
        panels.append(slots[0])
    defaults = abstract[1][1]
    (registry,) = [
        var
        for var in abstract[2][1]["NewVariables"]
        if var["VarName"] == "Accepted Commands"
    ]
    require(
        registry["VarType"]["category"] == "string"
        and registry["VarType"]["container"] == 3
        and not registry["DefaultValue"]
        and not defaults.get("Accepted Commands"),
        "abstract registry changed",
    )
    require(
        member(commands[20][0]) == "StartsWith"
        and member(commands[21][0]) == "Map_Contains"
        and member(commands[22][0]) == "Map_Find",
        "command map",
    )
    for n, key in [(24, "Command Prefix"), (25, "Command delimiter")]:
        (ref,) = field(commands, n, "InStr")["links"]
        require(
            member(commands[n][0]) == "Split"
            and member(commands[ref[0]][0]) == key
            and field(commands, n, "SearchDir")["default"] == "FromStart",
            "delimiter",
        )
    require(
        member(chat[216][0]) == "StartsWith"
        and field(chat, 216, "SearchCase")["default"] == "IgnoreCase",
        "command suggestion",
    )
    linked(chat, 698, "MapPin", 769)
    result = dict(
        schema=1,
        property_sha256=sha,
        game_version=v,
        stage=stage,
        digits=2,
        panels=panels,
        prefix=defaults["Command Prefix"],
        delimiter=defaults["Command delimiter"],
    )
    payload = json.dumps(result, sort_keys=True, separators=(",", ":")).encode()
    target = root / "identity.json"
    if save:
        write(target, payload)
    require(target.read_bytes() == payload, "missing or stale identity")
    print(
        "Verified game version",
        v,
        "on startup and menu, console grammar,",
        len(payload),
        "bytes",
        hashlib.sha256(payload).hexdigest(),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    build(parser.parse_args().write)
