#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Local LI_Information bindings. Never publish the prompt text."""
import argparse
import hashlib
import json

from ue_city_properties import require
from ue_hyper_exhibit import verified_packages, objects
from ue_hyper_narrative import text
from ue_motion_mount import write


def verify_input(records):
    """The repeatable hint is loaded from its placed IR fields by the player."""
    row = records["LI_InputPrompt"]
    graph = records["BP_TriggerBox_InputPrompt"]
    level, nodes = objects(row), objects(graph)
    inherited, = [d for o, d in nodes.values() if o["name"].startswith("Default__")]
    calls = {d.get("FunctionReference", {}).get("MemberName") for o, d in nodes.values()}
    require({"Client_Create Input Prompt", "Client_Remove Input Prompt"} <= calls
            and inherited["Create On Beginoverlap"]
            and any(i[3] == "TriggerBox" and i[1] == "Class" for i in graph["imports"]),
            "interaction trigger type")
    actor, props = level[22]
    shape, settings = level[props["CollisionComponent"]]
    defaults = nodes[inherited["CollisionComponent"]][1]
    require(actor["class"] == "BP_TriggerBox_InputPrompt_C" and shape["outer"] == 22
            and settings["OnComponentBeginOverlap"][0]["object"] == 22
            and settings["RelativeScale3D"] == [1.2, 1.2, 1.0]
            and "BoxExtent" not in settings and "BoxExtent" not in defaults,
            "interaction box")
    info = props["Input Prompt Info"]
    require(info["InputAction"] == -64 and row["imports"][63][3] == "IA_TryInteract"
            and info["InputMapping"] == -65 and row["imports"][64][3] == "IM_Interaction"
            and info["RemoveAfterTime"] == 4. and text(info["Text"])
            and not any(props[k] for k in ("Remove On Endoverlap", "Destroy On Beginoverlap",
                                            "Destroy On Endoverlap")), "interaction prompt mode")


def cook():
    names = ("LI_Information", "BP_InteractionPad_Base", "E_Widget_Location",
             "BP_InteractionPad_InformationPrompt", "BP_InteractionPad_InformationPrompt_CustomWidget",
             "BP_Overlap_InformationPrompt")
    root, sha, records = verified_packages((*names, "LI_InputPrompt", "BP_TriggerBox_InputPrompt"))
    verify_input(records)
    level, base, enum, standard, custom, zone = [objects(records[k]) for k in names]
    sphere, = [d for o, d in base.values() if o["name"] == "Interact_Area_Sphere_GEN_VARIABLE"]
    require(sphere["RelativeLocation"][:2] == [0., 0.], "sphere offset")
    bounds, = [d["BoxExtent"] for o, d in zone.values() if o["class"] == "BoxComponent"]
    positions, = [dict(d["DisplayNameMap"]) for _, d in enum.values() if "DisplayNameMap" in d]
    names_grid = ("Top Left", "Top Middle", "Top Right", "Middle Left", "Middle",
                  "Middle Right", "Bottom Left", "Bottom Middle", "Bottom Right")
    defaults = {}
    for k, graph in zip(names[3:], (standard, custom, zone)):
        call = "Create Custom Information Prompt At Location" if graph is custom else "Client_Create Information Prompt At Location"
        require(any(d.get("FunctionReference", {}).get("MemberName") == call for _, d in graph.values()),
                "prompt call")
        defaults[k+"_C"], = [d for o, d in graph.values() if o["name"].startswith("Default__")]
    entries = {}
    for i, (obj, d) in level.items():
        if obj["class"] not in defaults:
            continue
        cfg = defaults[obj["class"]] | d
        require(cfg["Add Information prompt"] and not cfg.get("Is Stackable", False), "prompt mode")
        if "Box" in cfg:
            shape, options = level[cfg["Box"]]
            require(shape["outer"] == i and cfg["Box"] == cfg["RootComponent"]
                    and "BoxExtent" not in options and options["OnComponentBeginOverlap"][0]["object"] == i,
                    "welcome trigger")
        else:
            shape, options = level[cfg["Interact_Area_Sphere"]]
            require(shape["outer"] == i and options["AttachParent"] == cfg["RootComponent"]
                    and not set(options).intersection(("SphereRadius", "RelativeScale3D", "RelativeLocation"))
                    and options["OnComponentBeginOverlap"][0]["object"] == i, "prompt sphere")
        key = cfg.get("Location", "NewEnumerator0").split("::")[-1]
        slot = names_grid.index(text(positions[key]))
        entries[i] = dict(slot=slot, title=text(cfg["Main Title"]), body=text(cfg["Secondary Title"]),
                          duration=cfg["Prompt Time"])
        require(entries[i]["title"] and entries[i]["body"], "missing local prompt")
    require(set(entries) == set(range(40, 51)) and set(entries[j]["slot"] for j in range(40, 49)) == set(range(9)),
            "prompt coverage")
    return root, dict(property_sha256=sha, radius=sphere["SphereRadius"], height=sphere["RelativeLocation"][2],
                      extent=bounds, entries=entries)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    directory, payload = cook()
    out = directory / "prompts.json"
    cooked = (json.dumps(payload, sort_keys=True)+"\n").encode()
    if args.write:
        write(out, cooked)
    require(out.read_bytes() == cooked, "stale local prompts")
    print("Verified 9 anchors, 1 custom prompt, 1 welcome box and 1 repeatable input hint", hashlib.sha256(cooked).hexdigest())
