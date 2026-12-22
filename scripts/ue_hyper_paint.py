#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Bind BP_ChangeColor_Box's material parameter and loop semantics."""
import argparse
import hashlib
import json
from ue_city_properties import require
from ue_hyper_exhibit import verified_packages, objects
from ue_motion_mount import write


def build():
    name = "BP_ChangeColor_Box"
    root, sha, pkgs = verified_packages([name])
    entries = objects(pkgs[name])
    defaults, = [d for o, d in entries.values() if o["name"].startswith("Default__")]
    macro = entries[92][1]["MacroGraphReference"]["MacroGraph"]
    require(pkgs[name]["imports"][-macro-1][-1] == "Get Next Index Looped"
            and any(p["name"] == "Next" and p["default"] == "true" for p in entries[92][0]["pins"])
            and entries[56][1]["EventReference"]["MemberName"] == "Interact"
            and entries[102][1]["VariableReference"]["MemberName"] == "Current Index"
            and entries[52][1]["FunctionReference"]["MemberName"] == "SetColorParameterValueOnMaterials"
            and defaults["Use Random Color On Beginplay If Not Loaded"], "unsupported color behavior")
    world = json.loads((root/"scene/world.json").read_bytes())
    require(world["property_sha256"] == sha, "mixed properties")
    ids = []
    for key, count in ((8875, 3), (8872, 3), (8873, 3580)):
        scene, = [m for m in world["maps"] if m["id"] == key]
        boxes = [a for a in scene["actors"] if a["class"] == name+"_C"]
        require(len(boxes) == count and all(len(a["parts"]) == 1 and a["parts"][0]["mesh"] == 1000001
                and not set(a["fields"]).intersection(("Colors", "Current Index",
                    "Use Random Color On Beginplay If Not Loaded")) for a in boxes), "unexpected display")
        ids.extend(sorted((a["owner"], a["id"]) for a in boxes))
    require(len(set(ids)) == len(ids), "duplicate display")
    value = dict(property_sha256=sha, colors=[v[:3] for v in defaults["Colors"]], ids=ids)
    return root/"paint.json", json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    path, payload = build()
    if args.write:
        write(path, payload)
    require(payload == path.read_bytes(), "stale color bindings")
    print("Verified 3,586 color switches", len(payload), hashlib.sha256(payload).hexdigest())
