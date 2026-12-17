#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Verify the placed two-stage map discoveries. Labels stay on the local mount."""
import argparse
import hashlib
import json

from ue_city_properties import require
from ue_hyper_exhibit import objects, verified_packages
from ue_hyper_narrative import text
from ue_motion_mount import write


def cook():
    names = ("LI_MapAndTravel", "E_Map_Discovery_State", "AC_Map_Element_Passive_Discoverable")
    root, sha, packages = verified_packages(names)
    level, enum, graph = [objects(packages[n]) for n in names]
    labels, = [dict(d["DisplayNameMap"]) for _, d in enum.values() if "DisplayNameMap" in d]
    default, = [d for o, d in graph.values() if o["name"].startswith("Default__")]
    state = default["Map Element Info"]["Discovery"]
    require(state["IsDiscoverable"] and default["Show Discovered Information Prompt"]
            and text(labels[state["CurrentState"].split("::")[-1]]) == "Unknown"
            and {text(v) for v in labels.values()} == {"Unknown", "Undiscovered", "Discovered"},
            "unknown discovery state")
    calls = {d.get("FunctionReference", {}).get("MemberName") for _, d in graph.values()}
    require({"EnsureDiscoverySpheres", "SetSphereRadius", "Change Discovery State To",
             "Client_Update Map Element", "Client_Create Information Prompt At Location"} <= calls,
            "missing discovery graph")
    sites = {}
    for i, (o, d) in level.items():
        if o["class"] != "BP_POI_Discoverable_C":
            continue
        c, fields = level[d[names[2]]]
        require(c["outer"] == i and c["class"] == names[2]+"_C", "component mismatch")
        info = fields["Map Element Info"]
        radii = info["Discovery"]
        inner = radii["DiscoverRadius"] * .01
        outer = radii["FromunknowntoundiscoverdRadius"] * .01
        label = text(info["Generic"]["Name"])
        require(0 < inner < outer <= 100 and label and len(radii) == 2, "unsupported discovery")
        sites[i] = dict(label=label, inner=inner, outer=outer)
    require(set(sites) == {192, 193, 194}, "POI coverage")
    return root, dict(property_sha256=sha, sites=sites)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    directory, payload = cook()
    out = directory / "places.json"
    cooked = (json.dumps(payload, sort_keys=True)+"\n").encode()
    if args.write:
        write(out, cooked)
    require(out.read_bytes() == cooked, "stale places")
    print("Verified 3 two-stage discoveries", hashlib.sha256(cooked).hexdigest())
