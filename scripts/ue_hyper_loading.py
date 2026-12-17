#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Bind HyperLoadingScreen example definitions and inherited primitive roles.
Use --root PATH to build locally. Without --root, validate offline against
the verified property archive and file census. Never export source or art.
"""
import argparse
from contextlib import closing
import hashlib
import json
import math
from pathlib import Path
import re
import sqlite3

from ue_city_properties import require
from ue_hyper_exhibit import verified_packages, objects
from ue_hyper_world import read_checked
from ue_motion_mount import write

MAPS = ("Map_LoadingScreenOverview", "Map_LoadingSimulation", "Map_LoadingSimulation_Midnight")
DEFS = ("DA_Loading_Cinematic", "DA_Loading_Simulation", "DA_Loading_Simulation_Midnight")
# AHyperLoadingSimulationEnvironment constructor, floor and boundary assembly.
ROLES = {"Fragments": 200, "Motes": 4000, "Columns": 960, "GroundMist": 16,
         "Lines": 2834, "Boundary": 96, "Sky": 1, "Floor": 1}
CHECKS = {
    "Private/HyperLoadingExampleActor.cpp": ["PreviewScreen(Screen, 20)", "InteractiveScreen : CinematicScreen"],
    "Private/HyperLoadingSimulationEnvironment.cpp": ["SafetyBoundary", "BoundarySegments = 96",
                                                      "Floor->SetRelativeLocation(FVector(0, 0, -10))"],
    "Private/HyperLoadingPreviewCharacter.cpp": ["MaxWalkSpeed = 450", "JumpZVelocity = 450", "AirControl = 0.35"],
    "Public/HyperLoadingScreenDefinition.h": ["FieldOfView = 55", "TipInterval = 8"],
    "Private/HyperLoadingScreenSettings.cpp": ["bBuiltInShowcase = true"],
}


def build(original):
    archive, sha, packages = verified_packages([*MAPS, *DEFS, "LI_LoadingScreens", "BP_InteractionPad_OpenLevel",
                                               "BP_InteractionPad_Base", "BP_Loading_SimulationEnvironment"])
    native = {}
    with closing(sqlite3.connect((archive/"reference/index.sqlite").as_uri()+"?mode=ro&immutable=1", uri=True)) as db:
        db.row_factory = sqlite3.Row
        for path, terms in CHECKS.items():
            row, = db.execute("SELECT id,path,size,sha256 FROM files WHERE path=?",
                              ("Plugins/HyperLoadingScreen/Source/HyperLoadingScreen/"+path,))
            native[str(row["id"])] = row["sha256"].hex()
            if original:
                raw = read_checked(original.resolve(), row).decode("utf8")
                require(all(re.sub(r"\s+", "", t) in re.sub(r"\s+", "", raw) for t in terms), "changed native defaults")
    pad = objects(packages["LI_LoadingScreens"])
    require(pad[21][1]["Level To Open"]["WorldAsset"][1] == MAPS[0] and
            pad[58][1]["OnComponentBeginOverlap"][0]["object"] == 21, "portal binding")
    sphere, = [v for o, v in objects(packages["BP_InteractionPad_Base"]).values()
               if o["name"] == "Interact_Area_Sphere_GEN_VARIABLE"]
    require(sphere["RelativeLocation"] == [0, 0, 110] and sphere["SphereRadius"] == 100, "pad size")
    require({"IsStandalone", "OpenLevelBySoftObjectPtr"} <= {d.get("FunctionReference", {}).get("MemberName")
            for _, d in objects(packages["BP_InteractionPad_OpenLevel"]).values()}, "travel logic")
    defs = [objects(packages[name])[1][1] for name in DEFS]
    require(not any("Background" in d or "Backgrounds" in d for d in defs) and "Scene" not in defs[0],
            "new presentation binding")
    for d, name in zip(defs[1:], MAPS[1:]):
        require(d["Scene"]["Level"][1] == name and not d["Scene"]["bShowFloor"] and
                d["Presentation"].endswith("::InteractiveScene"), "preview scene")
    camera = objects(packages[MAPS[0]])
    cam = camera[camera[14][1]["Camera"]][1]
    x, y, z = cam["RelativeLocation"]
    pitch, yaw, roll = map(math.radians, cam["RelativeRotation"])
    require(roll == 0, "unsupported lens roll")
    world = json.loads((archive/"scene/world.json").read_bytes())
    require(world["property_sha256"] == sha, "inconsistent level revision")
    maps = []
    for i, name in enumerate(MAPS, 14008):
        level, = [m for m in world["maps"] if m["id"] == i]
        actor, = [a for a in level["actors"] if a["class_id"] == 14004]
        fields = objects(packages[name])[actor["id"]][1]
        links = {}
        for role, count in ROLES.items():
            part, = [p for p in actor["parts"] if p["id"] == fields[role]]
            require(part["mesh"] == 0 and len(part["instances"] or [1]) == count
                    and actor["fields"][role] == fields[role], "changed environment")
            links[role] = part["id"]
        maps.append(dict(level=i, actor=actor["id"], links=links))
    result = dict(schema=1, property_sha256=sha, native=native, maps=maps,
                  eye=[y/100, z/100, -x/100],
                  forward=[math.sin(yaw)*math.cos(pitch), math.sin(pitch), -math.cos(yaw)*math.cos(pitch)],
                  fov=90, duration=20, interactive_map=14009, interactive_fov=55,
                  distance=defs[1]["Scene"]["CameraDistance"]/100,
                  profiles=[dict(title=d["Title"][-1], tips=[t[-1] for t in d["Tips"]], accent=d["Accent"])
                            for d in defs[:2]])
    raw = json.dumps(result, sort_keys=True, separators=(",", ":")).encode()
    path = archive/"loading.json"
    if original:
        write(path, raw)
    require(path.read_bytes() == raw, "stale loading contract")
    print("Verified three preview environments, five presentations and standalone trigger", len(raw), hashlib.sha256(raw).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path)
    build(parser.parse_args().root)
