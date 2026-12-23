#!/usr/bin/env python3
# SPDX-License-Identifier: MPL-2.0
"""Pack the verified Humanoit response samples in a separate Studio working GLB."""

import argparse
import json
from pathlib import Path
import runpy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("samples", type=Path)
    parser.add_argument("output", type=Path, help="new editable working GLB")
    parser.add_argument("--mesh", type=int, required=True)
    args = parser.parse_args()

    tool = runpy.run_path(Path(__file__).with_name("bake-persona-dimensional-body.py"))
    oracle = tool["Oracle"](args.samples)
    source = args.source.read_bytes()
    baker = tool["VariantBaker"](source, args.mesh, oracle)
    _, baseline, _ = baker.bake(oracle.cases["neutral"], {}, 0.5, oracle)
    for case in oracle.cases.values():
        if case["kind"] != "reference":
            baker.bake(case, baseline, 0.5, oracle)
    document = baker.reference
    binary = bytearray(baker.original_binary)

    def store(values):
        start = len(binary)
        binary.extend(values.astype("<f4").tobytes())
        return start

    def sample(name):
        return {
            "positions": store(oracle.array(name, "rest", "surface")),
            "normals": store(oracle.array(name, "rest", "normals")),
            "poses": [store(oracle.array(name, pose["name"], "local")) for pose in oracle.poses],
        }

    axes = {}
    for axis in tool["AXES"]:
        sides = []
        for positive in (False, True):
            name, limit = oracle.endpoints[(axis, positive)]
            sides.append({"percent": limit, "sample": sample(name)})
        axes[axis] = sides
    basis = {
        "schema": "foreplay.persona.dimensions/1",
        "origin": baker.source_digest,
        "mesh": args.mesh,
        "skin": baker.skin_index,
        "originalBytes": len(baker.original_binary),
        "transition": store(oracle.neck_transition),
        "times": [pose["time"] for pose in oracle.poses],
        "neutral": sample("neutral"),
        **axes,
    }
    extras = document.setdefault("extras", {})
    if "personaDimensions" in extras:
        raise ValueError("the source already has a dimensional workspace")
    extras["personaDimensions"] = basis
    if args.source.read_bytes() != source:
        raise ValueError("the source GLB changed during basis preparation")
    with args.output.open("xb") as output:
        output.write(tool["encode_glb"](document, binary))
    print(json.dumps({"source": basis["origin"], "studio_basis": args.output.name}, indent=2))


if __name__ == "__main__":
    main()
