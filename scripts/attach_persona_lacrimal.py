#!/usr/bin/env python3
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""Append authored lacrimal geometry as two transparent glTF primitives."""

import argparse
import json
import math
from pathlib import Path
import struct

from attach_persona_dcc_eyes import (
    digest,
    glb_bytes,
    glb_contents,
    png_texture,
    updated_groom,
    write_new,
)

PARTS = ("eyeEdge_lod0_mesh", "eyeshell_lod0_mesh")


def accessor(doc, binary, rows, shape, code="f", bounds=False):
    width = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[shape]
    if not rows or any(len(row) != width or any(not math.isfinite(v) for v in row) for row in rows):
        raise ValueError(f"Invalid {shape} source rows")
    packed = b"".join(struct.pack(f"<{width}{code}", *row) for row in rows)
    doc["bufferViews"].append({"buffer": 0, "byteOffset": len(binary), "byteLength": len(packed)})
    binary.extend(packed)
    binary.extend(bytes(-len(binary) % 4))
    layout = {
        "bufferView": len(doc["bufferViews"]) - 1,
        "componentType": {"f": 5126, "H": 5123, "I": 5125}[code],
        "count": len(rows),
        "type": shape,
    }
    if bounds:
        components = list(zip(*rows, strict=True))
        layout["min"] = [min(component) for component in components]
        layout["max"] = [max(component) for component in components]
    doc["accessors"].append(layout)
    return len(doc["accessors"]) - 1


def triangles(positions, normals, faces):
    output = []
    agreement = 0
    for face in faces:
        if len(face) < 3 or any(not 0 <= index < len(positions) for index in face):
            raise ValueError("Invalid authored face")
        for b, c in zip(face[1:], face[2:]):
            a = face[0]
            p, q, r = (positions[index] for index in (a, b, c))
            u = [x - y for x, y in zip(q, p)]
            v = [x - y for x, y in zip(r, p)]
            cross = [u[1]*v[2]-u[2]*v[1], u[2]*v[0]-u[0]*v[2], u[0]*v[1]-u[1]*v[0]]
            dot = sum(component * (normals[a][i] + normals[b][i] + normals[c][i])
                      for i, component in enumerate(cross))
            if abs(dot) > 1e-12:
                agreement += 1 if dot > 0 else -1
            output.append((a, b, c))
    if agreement < 0:
        output = [(a, c, b) for a, b, c in output]
    return [(index,) for triangle in output for index in triangle]


def check_head(doc, binary, pack):
    candidates = [
        (mesh_id, primitive)
        for mesh_id, mesh in enumerate(doc["meshes"])
        for primitive in mesh["primitives"]
        if primitive.get("extras", {}).get("sourceMeshName") == "head_lod0_mesh"
    ]
    (mesh_id, head), = candidates
    node, = [node for node in doc["nodes"] if node.get("mesh") == mesh_id]
    joints = doc["skins"][node["skin"]]["joints"]
    names = pack["head_joint_table"]
    if len(joints) != len(names):
        raise ValueError("Different authored skeleton")
    for role in PARTS:
        used = {joint for indices, _ in pack[role]["weights"] for joint in indices}
        for index in used:
            if not 0 <= index < len(joints) or names[index] != doc["nodes"][joints[index]]["name"]:
                raise ValueError("Lacrimal joint map disagrees with source head")
    existing = doc["accessors"][head["attributes"]["POSITION"]]
    view = doc["bufferViews"][existing["bufferView"]]
    if (existing["componentType"] != 5126 or existing["type"] != "VEC3"
        or view.get("buffer") != 0 or view.get("byteStride", 12) != 12):
        raise ValueError("Expected a tightly packed authored head POSITION accessor")
    start = view.get("byteOffset", 0) + existing.get("byteOffset", 0)
    reference = pack["head_lod0_mesh"]["neutral"]
    coords = struct.iter_unpack("<3f", binary[start:start + 12 * existing["count"]])
    max_error = max(math.dist(a, b) for a, b in zip(coords, reference, strict=True))
    if max_error > 1e-5:
        raise ValueError(f"Authored head position mismatch {max_error * 1000:.6f} mm")
    return doc["meshes"][mesh_id], max_error


def add_mesh(doc, binary, name, mesh, names, color, normal, surface):
    vertices = mesh["bind_meters"]
    if any(len(mesh[key]) != len(vertices) for key in ("normals", "uv", "weights")):
        raise ValueError("Lacrimal geometry row counts differ")
    attrs = {
        "POSITION": accessor(doc, binary, vertices, "VEC3", bounds=True),
        "NORMAL": accessor(doc, binary, mesh["normals"], "VEC3"),
        "TEXCOORD_0": accessor(doc, binary, mesh["uv"], "VEC2"),
    }

    indices = triangles(vertices, mesh["normals"], mesh["face_layouts"])
    index = accessor(doc, binary, indices, "SCALAR", "I")

    joint_rows, weight_rows = [], []
    for joint, weight in mesh["weights"]:
        weight_sum = sum(weight)
        if (len(joint) != len(weight) or len(joint) > 8
            or any(value < 0 for value in weight) or not 0.99 <= weight_sum <= 1.01):
            raise ValueError("Invalid lacrimal skin influences")
        joint_rows.append(joint + [0] * (8 - len(joint)))
        weight_rows.append([w / weight_sum for w in weight] + [0.0] * (8 - len(weight)))
    for set_id in range(2):
        lo = 4 * set_id
        attrs[f"JOINTS_{set_id}"] = accessor(
            doc, binary, [j[lo:lo+4] for j in joint_rows], "VEC4", "H"
        )
        attrs[f"WEIGHTS_{set_id}"] = accessor(
            doc, binary, [w[lo:lo+4] for w in weight_rows], "VEC4"
        )

    poses = mesh["positions_meters"]
    targets = []
    for control in names:
        delta = [[a-b for a,b in zip(pose, rest, strict=True)]
                 for pose,rest in zip(poses[control], poses["neutral"], strict=True)]
        targets.append({"POSITION": accessor(doc, binary, delta, "VEC3", bounds=True)})

    texture, receipt = png_texture(doc, binary, color)
    material = {
        "name": name,
        "alphaMode": "BLEND",
        "doubleSided": False,
        "pbrMetallicRoughness": {
            "baseColorTexture": {"index": texture},
            "metallicFactor": 1.0 if name == PARTS[0] else 0.0,
            "roughnessFactor": 0.22 if name == PARTS[0] else 0.9,
        },
        "extras": {"personaOpticalLayer": name},
    }
    maps = {"color_and_alpha": receipt}
    if normal:
        normal_id, receipt = png_texture(doc, binary, normal)
        material["normalTexture"] = {"index": normal_id}
        maps["normal"] = receipt
    if surface:
        surface_id, receipt = surface
        material["pbrMetallicRoughness"]["metallicRoughnessTexture"] = {"index": surface_id}
        maps["surface"] = receipt
    materials = doc.setdefault("materials", [])
    material_id = len(materials)
    materials.append(material)
    primitive = {
        "attributes": attrs,
        "indices": index,
        "targets": targets,
        "material": material_id,
        "extras": {"sourceMeshName": name},
    }
    return primitive, {"vertices": len(vertices), "triangles": len(indices)//3, "maps": maps}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("geometry", type=Path)
    parser.add_argument("eye_edge", type=Path)
    parser.add_argument("eye_shell", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--edge-normal", type=Path)
    parser.add_argument("--surface-map", type=Path)
    parser.add_argument("--groom", nargs=2, type=Path, metavar=("BINDING", "CURVES"))
    args = parser.parse_args()
    if args.source.stat().st_size > 256 * 1024 * 1024:
        raise ValueError("Source GLB exceeds the character import limit")

    original = args.source.read_bytes()
    doc, original_buffer = glb_contents(original)
    binary = bytearray(original_buffer)
    geometry = json.loads(args.geometry.read_text())
    head, error = check_head(doc, original_buffer, geometry)
    names = head["extras"]["targetNames"]
    surface = png_texture(doc, binary, args.surface_map) if args.surface_map else None
    roles = {}
    for name, color, normal in zip(PARTS, (args.eye_edge, args.eye_shell),
                                  (args.edge_normal, None), strict=True):
        if any(p.get("extras", {}).get("sourceMeshName")==name for p in head["primitives"]):
            raise ValueError(f"Source already contains {name}")
        primitive, roles[name] = add_mesh(doc, binary, name, geometry[name], names, color, normal, surface)
        head["primitives"].append(primitive)

    if not binary.startswith(original_buffer):
        raise AssertionError("Source GLB buffer changed")
    doc["buffers"][0]["byteLength"] = len(binary)
    modified = glb_bytes(doc, binary)
    original_hash, modified_hash = digest(original), digest(modified)
    sidecars = []
    if args.groom:
        binding, curves = args.groom
        sidecars = [
            ("Roots.pgbind", updated_groom(binding, original_hash, modified_hash, b"PGBIND01")),
            ("Curves.pgdraw", updated_groom(curves, original_hash, modified_hash, b"PGDRAW01")),
        ]

    args.output.mkdir()
    write_new(args.output/"Character.glb", modified)
    if sidecars:
        folder = args.output/"groom"
        folder.mkdir()
        for name, payload in sidecars:
            write_new(folder/name, payload)
    evidence = {
        "source_glb_sha256": original_hash,
        "derived_glb_sha256": modified_hash,
        "unchanged_original_bin_sha256": digest(original_buffer),
        "unchanged_original_bin_bytes": len(original_buffer),
        "target_bind_max_mm": error * 1000,
        "parts": roles,
        "morph_targets": names,
        "rebound_groom": {name: digest(payload) for name, payload in sidecars},
    }
    write_new(args.output/"Lacrimal Material Receipt.json",
              (json.dumps(evidence, indent=2)+"\n").encode())


if __name__ == "__main__":
    main()
