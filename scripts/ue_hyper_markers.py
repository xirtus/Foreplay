#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Bind the four LI_MapAndTravel marker contacts to their authored targets."""
import argparse
import hashlib
import json

from ue_city_properties import require
from ue_hyper_exhibit import objects, verified_packages
from ue_hyper_narrative import text
from ue_motion_mount import write


def cook():
    level, blueprint = "LI_MapAndTravel", "BP_Overlap_Trigger_Quest"
    root, sha, src = verified_packages([level, blueprint])
    actors, graph = objects(src[level]), objects(src[blueprint])
    calls = {d.get("FunctionReference", {}).get("MemberName") for _, d in graph.values()}
    require({"GetAllActorsWithTag", "Client_Attach quest marker to actor",
             "Client_Remove quest marker from Actor"} <= calls, "marker graph")
    sphere, = [d for o, d in graph.values() if o["class"] == "SphereComponent"]
    require(not {"RelativeLocation", "RelativeScale3D"}.intersection(sphere)
            and 0 < sphere["SphereRadius"] <= 500, "sphere bounds")
    entries = {}
    for i, (o, d) in actors.items():
        if o["class"] != blueprint + "_C":
            continue
        component, cfg = actors[d["Sphere"]]
        require(component["outer"] == i and cfg.get("AttachParent") == d["RootComponent"]
                and not {"SphereRadius", "RelativeLocation", "RelativeScale3D"}.intersection(cfg)
                and cfg["OnComponentBeginOverlap"][0]["object"] == i, "overlap mismatch")
        tag = d["Example Quest Tag"]
        target, = [j for j, (_, a) in actors.items() if tag in a.get("Tags", [])]
        require(actors[target][0]["class"] == "StaticMeshActor", "marker target")
        entry = entries.setdefault(target, {})
        if d.get("Remove"):
            entry["remove"] = i
        else:
            entry.update(add=i, label=text(d["Quest Marker Title"]))
    require(set(entries) == {602, 604}
            and {entries[t][op] for t in entries for op in ("add", "remove")} == set(range(188, 192))
            and all(e["label"] for e in entries.values()), "marker coverage")
    return root, dict(property_sha256=sha, radius=sphere["SphereRadius"], entries=entries)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    directory, payload = cook()
    out = directory / "quest-markers.json"
    cooked = (json.dumps(payload, sort_keys=True)+"\n").encode()
    if args.write:
        write(out, cooked)
    require(out.read_bytes() == cooked, "stale marker bindings")
    print("Verified 2 marker pairs and 2 tagged targets", hashlib.sha256(cooked).hexdigest())
