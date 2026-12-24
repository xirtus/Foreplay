#!/usr/bin/env python3
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Append a Creator-evaluated outfit capture to an immutable local Persona character."""
import argparse
import json
import math
from pathlib import Path
import struct

from attach_persona_dcc_eyes import (
    digest, glb_bytes, glb_contents, png_texture, updated_groom, write_new,
)
from attach_persona_lacrimal import accessor, triangles


def load_evaluated_outfits(path):
    assets = []
    active = None
    model = None
    advertised = None
    for line in path.read_text().splitlines():
        kind, *data = line.split("\t")
        if kind == "cloth-count":
            advertised = int(data[0])
        elif kind == "outfit":
            if int(data[0]) != len(assets) or data[1].startswith("/Game/") or data[1] == "None":
                raise ValueError("Creator did not return a fitted, transient Chaos outfit")
            active = {"source": data[1], "joints": {}, "models": [], "masks": [], "overrides": []}
            assets.append(active)
        elif kind == "hidden-mask":
            active["masks"].append(data)
        elif kind == "override":
            active["overrides"].append(data)
        elif kind == "joint":
            index, name, *position = data
            active["joints"][int(index)] = (name, tuple(map(float, position)))
        elif kind == "model":
            slot, name, vertices, faces = data
            model = {"name": name, "sizes": (int(vertices), int(faces)), "material": None,
                     "vertices": [], "normals": [], "uv_sets": [], "weights": [], "faces": []}
            active["models"].append(model)
        elif kind == "pattern":
            if model["material"] is not None:
                raise ValueError("Expected one render pattern per model")
            model["material"] = data[1]
        elif kind == "point":
            model["vertices"].append(tuple(map(float, data[:3])))
            model["normals"].append(tuple(map(float, data[3:6])))
            uv_count = int(data[6])
            uv_end = 7 + uv_count * 2
            model["uv_sets"].append(tuple(zip(map(float, data[7:uv_end:2]), map(float, data[8:uv_end:2]), strict=True)))
            model["weights"].append(tuple(zip(map(int, data[uv_end::2]), map(float, data[uv_end+1::2]), strict=True)))
        elif kind == "triangle":
            model["faces"].append(tuple(map(int, data)))
    if len(assets) != 2 or advertised != 2 or any(len(asset["models"]) != 1 for asset in assets):
        raise ValueError("Expected both of Tina's saved outfit components")
    for asset in assets:
        model = asset["models"][0]
        if model["sizes"] != (len(model["vertices"]), len(model["faces"])):
            raise ValueError("Incomplete Creator garment surface")
    return assets


def coordinates(row, scale=0.01):
    x, y, z = row
    return (-x * scale, z * scale, y * scale)


def access_rows(doc, binary, slot, fmt):
    item = doc["accessors"][slot]
    view = doc["bufferViews"][item["bufferView"]]
    offset = item.get("byteOffset", 0) + view.get("byteOffset", 0)
    size = struct.calcsize(fmt)
    if view.get("buffer") != 0 or view.get("byteStride", size) != size:
        raise ValueError("Expected a tightly packed source accessor")
    return list(struct.iter_unpack(fmt, binary[offset:offset + item["count"] * size]))


def body_rig(doc, binary):
    body, = [x for x in doc["nodes"] if x.get("name") == "body_lod0_mesh" and "mesh" in x]
    skin = doc["skins"][body["skin"]]
    names = [doc["nodes"][index]["name"].lower() for index in skin["joints"]]
    if len(names) != len(set(names)):
        raise ValueError("Ambiguous joint names in the Persona body skin")
    inv = access_rows(doc, binary, skin["inverseBindMatrices"], "<16f")
    position = lambda mat: tuple(-sum(mat[i*4+j] * mat[12+j] for j in range(3)) for i in range(3))
    return body["skin"], {name: (index, position(mat)) for index, (name, mat) in enumerate(zip(names, inv, strict=True))}


def make_material(doc, binary, spec, map_root):
    pbr = {"metallicFactor": 0, "roughnessFactor": spec.get("roughness", 1),
           "baseColorFactor": spec.get("color", [1, 1, 1, 1])}
    material = {"name": spec["name"], "pbrMetallicRoughness": pbr, "doubleSided": True}
    receipts = {}
    for role, key, target in (
        ("base_color", "baseColorTexture", pbr),
        ("normal", "normalTexture", material),
        ("roughness_map", "metallicRoughnessTexture", pbr),
    ):
        if role in spec:
            index, receipts[role] = png_texture(doc, binary, map_root / spec[role])
            target[key] = {"index": index}
    doc["materials"].append(material)
    return len(doc["materials"]) - 1, receipts


def install_outfit(doc, binary, asset, skin, poses, specs):
    model = asset["models"][0]
    # The graph-created collections retain the selected slot order but omit
    # original material soft paths. The receipt supplies proven source slots.
    spec = specs.get(model["material"]) if model["material"] else next(
        (entry for entry in specs["slots"] if entry["sizes"] == list(model["sizes"])), None
    )
    if spec is None:
        raise ValueError(f"Missing exact source material for {model['name']}")
    source_material = model["material"] or spec["source"]
    mat, textures = make_material(doc, binary, spec, specs["root"])
    positions = [coordinates(row) for row in model["vertices"]]
    normals = [coordinates(row, 1) for row in model["normals"]]
    rows = {}
    for key, kind, values in (("POSITION", "VEC3", positions), ("NORMAL", "VEC3", normals)):
        rows[key] = accessor(doc, binary, values, kind, bounds=key == "POSITION")
    for channel in range(len(model["uv_sets"][0])):
        rows[f"TEXCOORD_{channel}"] = accessor(doc, binary, [uv[channel] for uv in model["uv_sets"]], "VEC2")
    indices = accessor(doc, binary, triangles(positions, normals, model["faces"]), "SCALAR", "I")
    used_joints = {j for row in model["weights"] for j, w in row if w > 0}
    mapping = {}
    errors = {}
    for joint in sorted(used_joints):
        name, rest = asset["joints"][joint]
        index, expected = poses[name.lower()]
        mapping[joint] = index
        errors[name] = math.dist(coordinates(rest), expected) * 1000
    if not mapping or max(errors.values()) > 2:
        raise ValueError(f"Creator outfit bind is outside 2 mm of the Persona body rig: {errors}")
    count = max(len(row) for row in model["weights"])
    if not 1 <= count <= 12:
        raise ValueError("Unexpected Creator garment bone influence count")
    joints, weights = [], []
    for row in model["weights"]:
        total = sum(weight for _, weight in row)
        if not 0.995 <= total <= 1.005 or any(weight < 0 for _, weight in row):
            raise ValueError("Invalid Creator garment bone weights")
        entries = [(mapping[joint], weight / total) for joint, weight in row if weight > 0]
        entries += [(0, 0)] * (12 - len(entries))
        joint_row, weight_row = zip(*entries)
        joints.append(joint_row)
        weights.append(weight_row)
    for start in range(0, count, 4):
        channel = start // 4
        rows[f"JOINTS_{channel}"] = accessor(doc, binary, [j[start:start+4] for j in joints], "VEC4", "H")
        rows[f"WEIGHTS_{channel}"] = accessor(doc, binary, [w[start:start+4] for w in weights], "VEC4")
    primitive = {"attributes": rows, "indices": indices, "material": mat,
                 "extras": {"sourceMeshName": model["name"], "sourceMaterial": source_material}}
    doc["meshes"].append({"name": spec["name"], "primitives": [primitive]})
    doc["nodes"].append({"name": spec["name"], "mesh": len(doc["meshes"]) - 1, "skin": skin})
    doc["scenes"][doc["scene"]]["nodes"].append(len(doc["nodes"]) - 1)
    return {"garment": spec["name"], "source": asset["source"], "material": source_material,
            "vertices": len(positions), "faces": len(model["faces"]), "uv_channels": len(model["uv_sets"][0]),
            "joint_count": len(mapping), "max_influences": count, "max_bind_difference_mm": max(errors.values()),
            "masks": asset["masks"], "material_overrides": asset["overrides"], "textures": textures}


def add_fit_check(doc, binary, skin):
    joint_ids = {doc["nodes"][index]["name"]: index for index in doc["skins"][skin]["joints"]}
    clock = accessor(doc, binary, [(0,), (0.5,), (1,)], "SCALAR", bounds=True)
    clip = {"name": "Persona wardrobe fit check", "samplers": [], "channels": []}
    for name, degrees in (("clavicle_l", 8), ("thigh_l", -10)):
        joint_id = joint_ids[name]
        baseline = doc["nodes"][joint_id]["rotation"]
        x,y,z,w = baseline
        angle = math.radians(degrees) / 2
        c = math.cos(angle)
        s = math.sin(angle)
        local_pose = (x*c + y*s, y*c - x*s, z*c + w*s, w*c - z*s)
        result = accessor(doc, binary, [baseline, local_pose, baseline], "VEC4")
        clip["channels"].append({"sampler": len(clip["samplers"]), "target": {"node": joint_id, "path": "rotation"}})
        clip["samplers"].append({"input": clock, "output": result, "interpolation": "LINEAR"})
    doc["animations"].append(clip)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("garments", type=Path)
    parser.add_argument("material_map", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    source = args.source.read_bytes()
    old_hash = digest(source)
    doc, original_bin = glb_contents(source)
    binary = bytearray(original_bin)
    assets = load_evaluated_outfits(args.garments)
    specs = json.loads(args.material_map.read_text())
    specs["root"] = args.material_map.parent
    skin, poses = body_rig(doc, binary)
    garments = [install_outfit(doc, binary, asset, skin, poses, specs) for asset in assets]
    add_fit_check(doc, binary, skin)
    if not binary.startswith(original_bin):
        raise AssertionError("Original model buffers changed")
    doc["buffers"][0]["byteLength"] = len(binary)
    merged = glb_bytes(doc, binary)
    new_hash = digest(merged)
    grooms = {}
    for filename, magic in (("Roots.pgbind", b"PGBIND01"), ("Curves.pgdraw", b"PGDRAW01")):
        grooms[filename] = updated_groom(args.source.parent / "groom" / filename, old_hash, new_hash, magic)
    args.output.mkdir()
    write_new(args.output / "Character.glb", merged)
    groom_folder = args.output / "groom"
    groom_folder.mkdir()
    for filename, payload in grooms.items():
        write_new(groom_folder / filename, payload)
    evidence = {"original": old_hash, "result": new_hash, "unchanged_binary_prefix_bytes": len(original_bin),
                "creator_probe_sha256": digest(args.garments.read_bytes()), "garments": garments,
                "preview_coverage": {}}
    write_new(args.output / "Wardrobe Receipt.json", (json.dumps(evidence, indent=2) + "\n").encode())


if __name__ == "__main__":
    main()
