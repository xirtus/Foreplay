#!/usr/bin/env python3
# SPDX-License-Identifier: MPL-2.0
"""Attach Humanoit's measured Petite 01 head turn to the untouched rigged export."""

import argparse
import hashlib
import json
from pathlib import Path
import runpy

import numpy as np


helpers = runpy.run_path(Path(__file__).with_name("bake-persona-dimensional-body.py"))
body = helpers["helpers"]
CLIP = "Petite Humanoit head turn"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def multiply_quaternions(a, b):
    av, aw = a[:3], a[3]
    bv, bw = b[:3], b[3]
    return np.array([*(aw * bv + bw * av + np.cross(av, bv)), aw * bw - np.dot(av, bv)])


def indices(document, binary, index):
    accessor = document["accessors"][index]
    view = document["bufferViews"][accessor["bufferView"]]
    dtype = np.dtype({5121: "<u1", 5123: "<u2", 5125: "<u4"}[accessor["componentType"]])
    if accessor["type"] != "SCALAR" or view["buffer"] != 0 or "sparse" in accessor:
        raise ValueError("the authored triangle indices must use a dense index array")
    offset = view.get("byteOffset", 0) + accessor.get("byteOffset", 0)
    return np.ndarray((accessor["count"],), dtype=dtype, buffer=binary, offset=offset)


def world_bounds(document, binary, parents):
    transforms = {}

    def world(index):
        if index not in transforms:
            node = document["nodes"][index]
            if "matrix" in node:
                transform = np.array(node["matrix"]).reshape(4, 4).T
            else:
                local = body["node_transform"](node)
                transform = body["matrix"](local[:3], local[3:7], local[7:])
            transforms[index] = world(parents[index]) @ transform if index in parents else transform
        return transforms[index]

    bounds = []
    for index, node in enumerate(document["nodes"]):
        if "mesh" not in node:
            continue
        positions = {p["attributes"]["POSITION"] for p in document["meshes"][node["mesh"]]["primitives"]}
        for accessor in positions:
            points = body["read_positions"](document, binary, accessor)
            matrix = world(index)
            world_points = points @ matrix[:3, :3].T + matrix[:3, 3]
            bounds.append([world_points.min(0), world_points.max(0)])
    return np.min([bound[0] for bound in bounds], axis=0), np.max([bound[1] for bound in bounds], axis=0)


def bake(source, samples):
    document, binary = body["glb_document"](source)
    oracle = json.loads((samples / "petite-oracle.json").read_text())
    if document.get("animations") or oracle["preset"] != "asian" or oracle["referencePose"] != "asianFitted":
        raise ValueError("expected the original Petite 01 export and its fitted Humanoit recipe")
    names = {node["name"]: node for node in document["nodes"] if "mesh" in node}
    expected = {
        "Fitted body", "Left eye", "Right eye", "Individual brow hairs", "Articulated lashes",
        "Teeth", "Baked hair cards", "Sand track shorts", "Sand crop top",
    }
    if names.keys() != expected:
        raise ValueError("named Petite surfaces, wearables and portrait attachments are required")
    mesh = document["meshes"][names["Fitted body"]["mesh"]]
    primitive, = mesh["primitives"]
    attributes = primitive["attributes"]
    read_positions = body["read_positions"]
    read_accessor = body["read_accessor"]
    rest = read_positions(document, binary, attributes["POSITION"])
    expected_rest = np.fromfile(samples / "rest-body.f32", dtype="<f4").reshape(rest.shape)
    expected_pose = np.fromfile(samples / "head-turn-body.f32", dtype="<f4").reshape(rest.shape)
    expected_indices = np.fromfile(samples / "petite-body-indices.u32", dtype="<u4")
    expected_uv = np.fromfile(samples / "petite-body-uv.f32", dtype="<f4").reshape(-1, 2)
    expected_uv[:, 0] *= 0.5
    uv = document["accessors"][attributes["TEXCOORD_0"]]
    view = document["bufferViews"][uv["bufferView"]]
    source_uv = np.ndarray((uv["count"], 2), dtype="<f4", buffer=binary,
                           offset=view.get("byteOffset", 0) + uv.get("byteOffset", 0),
                           strides=(view.get("byteStride", 8), 4))
    if not np.array_equal(rest, expected_rest) or not np.array_equal(
        indices(document, binary, primitive["indices"]), expected_indices,
    ) or not np.array_equal(source_uv, expected_uv):
        raise ValueError("the GLB body position, topology or packed UVs differ from the Petite recipe")

    skin = document["skins"][names["Fitted body"]["skin"]]
    joints = skin["joints"]
    if [document["nodes"][j]["name"] for j in joints] != oracle["joints"]:
        raise ValueError("Petite's bone order does not match the recipe")
    binds = read_accessor(document, binary, skin["inverseBindMatrices"])
    for label in ("Sand track shorts", "Sand crop top"):
        garment = document["skins"][names[label]["skin"]]
        if garment["joints"] != joints or not np.array_equal(
            binds, read_accessor(document, binary, garment["inverseBindMatrices"]),
        ):
            raise ValueError(f"{label} needs a distinct rig export")
    head = oracle["joints"].index("head")
    parents = {child: index for index, node in enumerate(document["nodes"]) for child in node.get("children", [])}
    for label in expected - {"Fitted body", "Sand track shorts", "Sand crop top"}:
        attachment, = (index for index, node in enumerate(document["nodes"]) if node is names[label])
        if parents.get(attachment) != joints[head]:
            raise ValueError(f"the source expected {label} to be attached to the head")
    neutral = np.array([body["node_transform"](document["nodes"][joint]) for joint in joints])
    oracle_rest = np.fromfile(samples / "rest-local.f32", dtype="<f4").reshape(neutral.shape)
    oracle_pose = np.fromfile(samples / "head-turn-local.f32", dtype="<f4").reshape(neutral.shape)
    expected_changes = oracle_pose.copy()
    helpers["align_rotations"](oracle_rest, expected_changes)
    changed, = np.flatnonzero(np.any(abs(expected_changes - oracle_rest) > 1e-6, axis=1))
    if changed != head or np.any(abs(expected_changes[head, [0, 1, 2, 7, 8, 9]] - oracle_rest[head, [0, 1, 2, 7, 8, 9]]) > 1e-6):
        raise ValueError("the portable head turn must rotate the head without changing unrelated transforms")
    inverse_rest = oracle_rest[head, 3:7] * np.array([-1.0, -1.0, -1.0, 1.0])
    delta = multiply_quaternions(inverse_rest, expected_changes[head, 3:7])
    posed = neutral.copy()
    posed[head, 3:7] = multiply_quaternions(neutral[head, 3:7], delta)
    helpers["normalize"](posed[head:head + 1, 3:7])
    helpers["align_rotations"](neutral, posed)

    influences = read_accessor(document, binary, attributes["JOINTS_0"])
    weights = read_accessor(document, binary, attributes["WEIGHTS_0"]).astype(np.float64)
    normalization = weights.sum(1, keepdims=True)
    if np.any(normalization <= 0) or np.any(weights < 0) or influences.max() >= len(joints):
        raise ValueError("the original body has invalid skin weights")
    weights /= normalization
    binds = binds.reshape(-1, 4, 4).transpose(0, 2, 1)

    def project(frame):
        _, transforms = body["skin_pose"](document, skin, frame, binds, influences, weights)
        return np.einsum("nij,nj->ni", transforms[:, :3, :3], rest) + transforms[:, :3, 3]

    predicted_rest, predicted_pose = project(neutral), project(posed)
    effect_error = body["error"](predicted_pose - predicted_rest, expected_pose - expected_rest)
    bind_error = body["error"](predicted_rest, expected_rest)
    if effect_error > 2.0 or bind_error > 0.01:
        raise ValueError(f"Petite's source rig does not reproduce the head turn: {effect_error:.6f} mm")

    out = bytearray(binary)
    add = body["append_accessor"]
    key_times = add(document, out, np.array([0.0, 1.0, 2.0]), "SCALAR", limits=True)
    rotations = add(document, out, np.array([neutral[head, 3:7], posed[head, 3:7], neutral[head, 3:7]]), "VEC4")
    document["animations"] = [{"name": CLIP, "samplers": [{
        "input": key_times, "output": rotations, "interpolation": "LINEAR",
    }], "channels": [{"sampler": 0, "target": {"node": joints[head], "path": "rotation"}}]}]
    encoded = helpers["encode_glb"](document, out)
    named_coverage = {
        label: {"primitives": len(document["meshes"][node["mesh"]]["primitives"]),
                "binding": "shared skin" if "skin" in node else "head bone"}
        for label, node in names.items()
    }
    lower, upper = world_bounds(document, binary, parents)
    center = (lower + upper) * 0.5
    return encoded, {
        "source_sha256": digest(source), "derivative_sha256": digest(encoded),
        "binary_prefix_bytes": len(binary), "recipe_body_positions_exact": True,
        "recipe_body_indices_exact": True, "recipe_body_uv_exact_after_atlas_packing": True,
        "vertices": len(rest), "joints": len(joints), "skins": len(document["skins"]),
        "clip": CLIP, "tracked_joint": "head", "angle_degrees": oracle["phases"][1]["angles"]["head"],
        "bind_error_mm": bind_error, "head_turn_effect_error_mm": effect_error,
        "head_turn_maximum_surface_movement_mm": body["error"](expected_rest, expected_pose),
        "named_coverage": named_coverage,
        "source_placement": {"center": center.tolist(), "height": float((upper - lower)[1])},
        "camera": {"target": [0.0, float(center[1]), 0.0], "fov": 35.0, "distance": 3.20},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("samples", type=Path)
    parser.add_argument("output", type=Path, help="new GLB file")
    args = parser.parse_args()
    source = args.source.read_bytes()
    derived, receipt = bake(source, args.samples)
    if digest(args.source.read_bytes()) != receipt["source_sha256"]:
        raise ValueError("source changed during the bake")
    with args.output.open("xb") as output:
        output.write(derived)
    with args.output.with_suffix(".receipt.json").open("x") as output:
        json.dump(receipt, output, indent=2)
        output.write("\n")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
