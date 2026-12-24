#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Bind only three local exhibits. Verify-only unless --write is supplied."""

import argparse
import hashlib
import json

from ue_city_properties import require
from ue_hyper_exhibit import verified_packages
from ue_hyper_items import data
from ue_motion_mount import write


def inputs():
    maps = ["LI_CharacterVisuals", "LI_ActorHealth", "LI_AvatarContext"]
    bp = [
        "BP_InteractPad_ChangeVisualOverride",
        "BP_InteractionPad_Base",
        "BP_Health_Example",
        "AC_Actor_Health_Abstract",
        "BP_Example_AvatarReadout",
        "BP_Button_Base",
        "BP_Example_Button",
    ]
    return verified_packages(maps + bp)


def bindings(p):
    def objects(name):
        return {o["id"]: (o, data(o)) for o in p[name]["objects"]}

    def one(name, field="name", value=None):
        (rec,) = [d for o, d in objects(name).values() if o[field] == value]
        return rec

    def defaults(name):
        return one(name, value="Default__" + name + "_C")

    def member(o, field):
        return o[1].get(field + "Reference", {}).get("MemberName")

    def linked(o, key, dest):
        return any(
            a == dest
            for pin in o[0]["pins"]
            if pin["name"] == key
            for a, _ in pin["links"]
        )

    def spheres(level, role, attr):
        m = objects(level)
        for idx, (obj, d) in m.items():
            if obj["class"] == role:
                sph, cfg = m[d[attr]]
                require(
                    sph["outer"] == idx
                    and sph["class"] == "SphereComponent"
                    and cfg["AttachParent"] == d["RootComponent"]
                    and not set(cfg).intersection(
                        ("SphereRadius", "RelativeScale3D", "RelativeLocation")
                    ),
                    "unsupported sphere override",
                )
                yield idx, d

    a = objects("BP_InteractPad_ChangeVisualOverride")
    require(
        member(a[19], "Event") == "BeginOverlap Server"
        and linked(a[19], "then", 21)
        and linked(a[10], "execute", 21)
        and linked(a[10], "VisualOverride", 23)
        and member(a[23], "Variable") == "Set to this class"
        and member(a[10], "Function") == "Update Visual Override"
        and linked(a[10], "then", 22)
        and linked(a[13], "execute", 22)
        and member(a[13], "Function") == "Client_Refresh all",
        "visual override graph",
    )
    base = one("BP_InteractionPad_Base", value="Interact_Area_Sphere_GEN_VARIABLE")
    require(base["RelativeLocation"][:2] == [0, 0], "pad offset")
    roles = {}
    level = "LI_CharacterVisuals"
    profiles = {"CH_VisualOverride_Manny_C": False, "CH_VisualOverride_Quinn_C": True}
    for i, d in spheres(
        level, "BP_InteractPad_ChangeVisualOverride_C", "Interact_Area_Sphere"
    ):
        ref = d["Set to this class"]
        require(ref < 0, "unbound override")
        roles[i] = profiles[p[level]["imports"][-ref - 1][-1]]

    h = objects("BP_Health_Example")
    amount = "Amount of Damage to deal"
    require(
        h[32][1]["DelegatePropertyName"] == "OnComponentBeginOverlap"
        and linked(h[32], "then", 45)
        and linked(h[45], "Authority", 33)
        and linked(h[20], "execute", 33)
        and linked(h[20], "self", 47)
        and member(h[47], "Variable") == "AC_Actor_Health"
        and member(h[20], "Function") == "Server_Apply Damage"
        and linked(h[20], "Damage", 49)
        and member(h[49], "Variable") == amount,
        "health graph",
    )
    table = {}
    health = defaults("AC_Actor_Health_Abstract")
    for i, d in spheres("LI_ActorHealth", "BP_Health_Example_C", "Sphere"):
        o, attrs = objects("LI_ActorHealth")[d["AC_Actor_Health"]]
        require(
            o["outer"] == i and o["class"] == "AC_Actor_Health_C", "health component"
        )
        vals = [attrs.get(k, health[k]) for k in ("Current Health", "Max Health")]
        vals.append(d.get(amount, defaults("BP_Health_Example")[amount]))
        require(all(0 < n <= 65535 and n == int(n) for n in vals), "health range")
        table[i] = list(map(int, vals))

    board = objects("LI_AvatarContext")
    _, actor = board[17]
    trigger = board[actor["Trigger"]][1]
    parent = board[actor["Base"]][1]
    require(
        actor["Use Triggerbox to excecute button"]
        and trigger["AttachParent"] == actor["Base"]
        and trigger["OnComponentBeginOverlap"][0]["object"] == 17
        and parent["RelativeRotation"] == [0, 90, 0]
        and not set(trigger).intersection(
            ("BoxExtent", "RelativeLocation", "RelativeScale3D")
        ),
        "readout trigger",
    )
    v = objects("BP_Example_AvatarReadout")
    require(
        member(v[40], "Event") == "HandleExample"
        and member(v[14], "Function") == "GetPlayerAvatar"
        and member(v[27], "Function") == "K2_GetPawn"
        and linked(v[30], "ReturnValue", 59)
        and member(v[59], "Function") == "Less_DoubleDouble",
        "readout graph",
    )

    def pin(record, name):
        (value,) = (k for k in record[0]["pins"] if k["name"] == name)
        return value

    # BP_Health_Example::Update Health and BP_Example_AvatarReadout::RefreshReadout.
    # The exact authored quads are rebuilt once in the player's glyph atlas.
    require(
        member(h[24], "Function") == "MapRangeClamped"
        and member(h[26], "Function") == "MapRangeClamped"
        and linked(h[25], "R", 24)
        and linked(h[25], "G", 26)
        and all(linked(h[i], "InRangeA", 52) for i in (24, 26))
        and [
            float(pin(h[i], k)["default"])
            for i in (24, 26)
            for k in ("InRangeB", "OutRangeA", "OutRangeB")
        ]
        == [0, 0, 1, 0, 1, 0]
        and pin(h[27], "ParameterName")["default"] == "Color"
        and h[67][1]["RelativeLocation"] == [0, 0, 130]
        and pin(h[35], "Format")["default_text"][-1] == "Health reached zero!"
        and pin(h[36], "Format")["default_text"][-1] == "Current Health: {health}",
        "meter text or tint",
    )
    require(
        member(v[24], "Function") == "K2_SetTimerDelegate"
        and pin(v[24], "Time")["default"] == "0.5"
        and pin(v[24], "bLooping")["default"] == "true"
        and linked(v[24], "then", 73)
        and linked(v[73], "then", 26)
        and member(v[26], "Function") == "RefreshReadout"
        and linked(v[17], "Class", 16)
        and linked(v[19], "Class", 18)
        and linked(v[34], "B", 15)
        and linked(v[35], "B", 17)
        and linked(v[36], "B", 19)
        and all(
            member(v[i], "Function") == "K2_ClearAndInvalidateTimerHandle"
            for i in (21, 22, 23, 25)
        ),
        "avatar readout cadence",
    )
    extent = one("BP_Button_Base", "class", "BoxComponent")["BoxExtent"]
    require(
        any(
            i[-1].endswith("/InputInteract/BP_Button_InputInteract_Clickable_Stand")
            for i in p["BP_Example_Button"]["imports"]
        ),
        "button hierarchy",
    )
    offset = one("BP_Button_Base", "class", "BoxComponent")["RelativeLocation"]
    require(
        extent[0] == extent[1] and len(table) == 4 and len(roles) == 3, "exhibit counts"
    )
    return dict(
        bodies=roles,
        health=table,
        height=base["RelativeLocation"][2],
        radius=base["SphereRadius"],
        contact=one("BP_Health_Example", value="Sphere_GEN_VARIABLE")["SphereRadius"],
        offset=[-offset[1], offset[0], offset[2]],
        extent=extent,
        follow=float(next(k["default"] for k in v[59][0]["pins"] if k["name"] == "B")),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    root, sha, packages = inputs()
    out = root / "avatar.json"
    cooked = (
        json.dumps(dict(property_sha256=sha, **bindings(packages)), sort_keys=True)
        + "\n"
    ).encode()
    if parser.parse_args().write:
        write(out, cooked)
    require(out.read_bytes() == cooked, "stale local exhibit controls")
    print(
        "Verified 3 appearance pads, 4 health counters and 1 avatar display",
        hashlib.sha256(cooked).hexdigest(),
    )
