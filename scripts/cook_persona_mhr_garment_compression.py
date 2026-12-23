"""Append a garment-only inward fit morph and write a portable control take."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import struct
import sys

from mathutils import Matrix, Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cook_persona_mhr_motion_studies import Rig
from cook_persona_mhr_reciprocal_garment import REGION_CENTER, skin_palette, source_geometry
from cook_persona_mhr_studio_shorts import append_accessor, array, glb_read


MORPH = "Fit - Garment compression"
CONTROL = "body/fit/garment_compression"


def append_morph(document, binary, region, depth_m, spread_m=0.020):
    garment = region["close_up"]["garment"]
    node_id, = {particle["node"] for particle in garment["particles"]}
    node = document["nodes"][node_id]
    if "skin" not in node or "mesh" not in node:
        raise ValueError("Expected one skinned MHR garment mesh.")
    mesh = document["meshes"][node["mesh"]]
    primitives = mesh["primitives"]
    first = primitives[0]["attributes"]
    rig = Rig(document)
    posed, _ = source_geometry(document, binary, node_id, rig.rest_world)
    joints = array(document, binary, first["JOINTS_0"])
    weights = array(document, binary, first["WEIGHTS_0"])
    palette = skin_palette(document, binary, document["skins"][node["skin"]], rig.rest_world)
    pins = set(garment["pinned"])
    driven = {ref["vertex"] for index, ref in enumerate(garment["particles"]) if index not in pins}
    driven.update(ref["vertex"] for ref in garment["transfer"] if ref["particle"] not in pins)
    pinned_vertices = {ref["vertex"] for index, ref in enumerate(garment["particles"]) if index in pins}
    pinned_vertices.update(ref["vertex"] for ref in garment["transfer"] if ref["particle"] in pins)
    if not driven or driven & pinned_vertices:
        raise ValueError("Compression mask has invalid anchors or aliases.")

    points = [(0.0, 0.0, 0.0)] * len(posed)
    peak_m = 0.0
    for index in sorted(driven):
        x, y, _ = posed[index]
        distance = ((x - REGION_CENTER[0]) / spread_m) ** 2 + ((y - REGION_CENTER[1]) / spread_m) ** 2
        inward = depth_m * math.exp(-distance)
        total = sum(weights[index])
        transform = Matrix(((0, 0, 0), (0, 0, 0), (0, 0, 0)))
        for joint, weight in zip(joints[index], weights[index]):
            transform += palette[joint].to_3x3() * (weight / total)
        points[index] = tuple(transform.inverted() @ Vector((0.0, 0.0, inward)))
        peak_m = max(peak_m, inward)

    targets = mesh.setdefault("extras", {}).setdefault("targetNames", [])
    if MORPH in targets or any(len(primitive.get("targets", [])) != len(targets) for primitive in primitives):
        raise ValueError("Unexpected garment target count or duplicate compression morph.")
    accessor = append_accessor(document, binary, points, 5126, "VEC3", bounds=True)
    weights = mesh.setdefault("weights", [0.0] * len(targets))
    weights.append(0.0)
    if "weights" in node:
        node["weights"].append(0.0)
    targets.append(MORPH)
    for primitive in primitives:
        primitive.setdefault("targets", []).append({"POSITION": accessor})
    return len(driven), len(pinned_vertices), peak_m


def write_glb(document, binary, output):
    document["buffers"][0]["byteLength"] = len(binary)
    recipe = json.dumps(document, separators=(",", ":")).encode()
    recipe += b" " * ((-len(recipe)) % 4)
    binary.extend(bytes((-len(binary)) % 4))
    total = 28 + len(recipe) + len(binary)
    with output.open("xb") as stream:
        stream.write(struct.pack("<4sIII4s", b"glTF", 2, total, len(recipe), b"JSON"))
        stream.write(recipe)
        stream.write(struct.pack("<I4s", len(binary), b"BIN\0"))
        stream.write(binary)


def write_take(output):
    def cubic(value):
        value = max(0.0, min(1.0, value))
        return value * value * (3.0 - 2.0 * value)

    samples = [{CONTROL: cubic((frame - 30) / 30) - cubic((frame - 138) / 42)}
               for frame in range(360)]
    payload = json.dumps({"schema": "persona.houdini.control-take/1", "fps": 120,
                          "first_frame": 0, "samples": samples}, separators=(",", ":")).encode()
    with output.open("xb") as stream:
        stream.write(payload)
    return hashlib.sha256(payload).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("profile", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("take", type=Path)
    parser.add_argument("--depth-mm", type=float, default=6.0)
    parser.add_argument("--spread-mm", type=float, default=20.0)
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:])
    if not 0.0 < args.depth_mm <= 20.0:
        raise ValueError("Use a compression depth above 0 and at most 20 mm.")
    if not 0.0 < args.spread_mm <= 100.0:
        raise ValueError("Use a compression spread above 0 and at most 100 mm.")
    document, original = glb_read(args.source)
    profile = json.loads(args.profile.read_text())
    binary = bytearray(original)
    driven, pins, peak_m = append_morph(document, binary, profile["regions"][0], args.depth_mm / 1_000.0,
                                      args.spread_mm / 1_000.0)
    write_glb(document, binary, args.output)
    _, saved = glb_read(args.output)
    if not saved.startswith(original):
        raise ValueError("The new file did not preserve the original GLB binary prefix.")
    digest = write_take(args.take)
    print(json.dumps({"control": CONTROL, "take_sha256": digest, "samples": 360,
                      "driven_vertices": driven, "untouched_pins": pins,
                      "peak_neutral_displacement_m": peak_m,
                      "unchanged_source_binary_bytes": len(original)}, indent=2))


if __name__ == "__main__":
    main()
