#!/usr/bin/env python3
"""Append verified Humanoit body shape samples and a validation pose clip to a rigged GLB."""

import argparse
import copy
import hashlib
import json
from pathlib import Path
import runpy
import struct

import numpy as np


# Reuse the container and exact-neutral checks used by the sampled head bake.
move = runpy.run_path(Path(__file__).with_name("bake-persona-head-basis.py"))
glb_document = move["glb_document"]
read_positions = move["positions"]
sample = move["sample"]
error = move["error"]

CLIP = "Humanoit flex and counterpose"


def read_accessor(document, binary, index):
    field = document["accessors"][index]
    view = document["bufferViews"][field["bufferView"]]
    dtype = np.dtype({5121: "<u1", 5123: "<u2", 5126: "<f4"}[field["componentType"]])
    width = {"VEC4": 4, "MAT4": 16}[field["type"]]
    stride = view.get("byteStride", width * dtype.itemsize)
    start = view.get("byteOffset", 0) + field.get("byteOffset", 0)
    return np.ndarray(
        (field["count"], width), dtype=dtype, buffer=binary,
        offset=start, strides=(stride, dtype.itemsize),
    )


def matrix(translation, rotation, scale):
    x, y, z, w = rotation / np.linalg.norm(rotation)
    transform = np.eye(4)
    transform[:3, :3] = np.array([
        [1 - 2 * (y*y + z*z), 2 * (x*y - z*w), 2 * (x*z + y*w)],
        [2 * (x*y + z*w), 1 - 2 * (x*x + z*z), 2 * (y*z - x*w)],
        [2 * (x*z - y*w), 2 * (y*z + x*w), 1 - 2 * (x*x + y*y)],
    ]) * scale
    transform[:3, 3] = translation
    return transform


def node_transform(node):
    return np.array([
        *node.get("translation", [0, 0, 0]),
        *node.get("rotation", [0, 0, 0, 1]),
        *node.get("scale", [1, 1, 1]),
    ], dtype="<f4")


def joint_worlds(document, skin, pose):
    nodes = document["nodes"]
    parents = {child: i for i, node in enumerate(nodes) for child in node.get("children", [])}
    joints = {node: values for node, values in zip(skin["joints"], pose)}
    cache = {}

    def world(index):
        if index not in cache:
            node = nodes[index]
            if index not in joints and "matrix" in node:
                local = np.array(node["matrix"]).reshape(4, 4).T
            else:
                trs = joints.get(index, node_transform(node))
                local = matrix(trs[:3], trs[3:7], trs[7:])
            cache[index] = world(parents[index]) @ local if index in parents else local
        return cache[index]

    return np.array([world(index) for index in skin["joints"]])


def skin_pose(document, skin, pose, inverse_binds, joint_indices, weights):
    matrices = joint_worlds(document, skin, pose)
    palette = matrices @ inverse_binds
    vertex_transforms = np.einsum("ni,nijk->njk", weights, palette[joint_indices])
    return matrices[:, :3, 3], vertex_transforms


def append_accessor(document, binary, data, kind, target=None, limits=False):
    view = len(document["bufferViews"])
    index = len(document["accessors"])
    raw = data.astype("<f4").tobytes()
    record = {"buffer": 0, "byteOffset": len(binary), "byteLength": len(raw)}
    if target is not None:
        record["target"] = target
    document["bufferViews"].append(record)
    accessor = {"bufferView": view, "componentType": 5126, "count": len(data), "type": kind}
    if limits:
        values = data.reshape(len(data), -1)
        accessor.update(min=values.min(axis=0).tolist(), max=values.max(axis=0).tolist())
    document["accessors"].append(accessor)
    binary.extend(raw)
    return index


def bake(source, samples, mesh_index, rest_limit, pose_limit):
    original, binary = glb_document(source)
    document = copy.deepcopy(original)
    metadata = json.loads((samples / "body-sampling.json").read_text())
    mesh = document["meshes"][mesh_index]
    primitive, = mesh["primitives"]
    if primitive.get("targets") or mesh.get("weights") or original.get("animations"):
        raise ValueError("use the neutral rig before adding authored morphs or clips")
    node, = (node for node in document["nodes"] if node.get("mesh") == mesh_index)
    skin = document["skins"][node["skin"]]
    if [document["nodes"][j]["name"] for j in skin["joints"]] != metadata["joints"]:
        raise ValueError("the sampled joint order differs from the GLB skin")
    if any("matrix" in document["nodes"][j] for j in skin["joints"]):
        raise ValueError("export the reference skin with joint translation, rotation, and scale channels")
    attributes = primitive["attributes"]
    neutral = read_positions(document, binary, attributes["POSITION"])
    if not np.array_equal(neutral, sample(samples, "rest-neutral", neutral.shape)):
        raise ValueError("the GLB rest surface differs from the sampled rest")
    inverse_binds = read_accessor(document, binary, skin["inverseBindMatrices"]).reshape(-1, 4, 4).transpose(0, 2, 1)
    joint_indices = read_accessor(document, binary, attributes["JOINTS_0"])
    weights = read_accessor(document, binary, attributes["WEIGHTS_0"]).astype(np.float64)
    totals = np.sum(weights, axis=1, keepdims=True)
    if (
        len(joint_indices) != len(neutral) or len(weights) != len(neutral)
        or not np.isfinite(weights).all() or np.any(weights < 0)
        or np.any(totals <= 0) or joint_indices.max() >= len(inverse_binds)
    ):
        raise ValueError("the reference skin needs valid vertex indices and weights")
    weights /= totals

    output = bytearray(binary)
    entries = {}
    names = []
    if not metadata["cases"] or not metadata["held"]:
        raise ValueError("body controls need endpoint and held-out samples")
    for case in metadata["cases"]:
        if len(case["values"]) != 1:
            raise ValueError("each stored target must isolate one distinct signed axis")
        axis, requested = next(iter(case["values"].items()))
        key = (axis, requested > 0)
        if not np.isfinite(requested) or not requested or key in entries:
            raise ValueError("each stored target must isolate one distinct signed axis")
        name = case["name"]
        pose = sample(samples, "rest-" + name, neutral.shape)
        delta = pose - neutral
        index = append_accessor(document, output, delta, "VEC3", 34962, True)
        primitive.setdefault("targets", []).append({"POSITION": index})
        names.append(f"Fit - {name}")
        published = read_positions(document, output, index).copy()
        entries[key] = (abs(requested), published)
        if error(pose, neutral + published) > rest_limit:
            raise ValueError(f"{name} exceeds the rest endpoint tolerance")
    mesh["weights"] = [0.0] * len(names)
    mesh.setdefault("extras", {})["targetNames"] = names

    # Each pose is stored as the producer's local TRS values, including
    # corrective scale. Interpolation is part of the clip, whereas shape
    # fidelity is tested at the exact recorded keyframes.
    before = np.array([node_transform(document["nodes"][j]) for j in skin["joints"]])
    frames = [before]
    times = [0.0]
    if len(metadata["poses"]) < 2 or metadata["poses"][0]["time"] != 0:
        raise ValueError("the clip needs a time-zero rest and at least one posed sample")
    for pose in metadata["poses"][1:]:
        name = pose["name"]
        if Path(name).name != name or not np.isfinite(pose["time"]) or pose["time"] <= times[-1]:
            raise ValueError("pose samples must have local filenames and increasing finite times")
        values = np.fromfile(samples / f"{name}-local.f32", dtype="<f4").reshape(before.shape)
        if not np.isfinite(values).all() or np.any(np.linalg.norm(values[:, 3:7], axis=1) <= 1e-6):
            raise ValueError(f"{name} contains unusable local joint channels")
        frames.append(values)
        times.append(pose["time"])
    frames.append(before)
    times.append(times[-1] + 1)
    frames = np.array(frames)
    for i in range(1, len(frames)):
        before_rotation = frames[i - 1, :, 3:7]
        rotation = frames[i, :, 3:7]
        rotation[np.sum(before_rotation * rotation, axis=1) < 0] *= -1
    time_accessor = append_accessor(document, output, np.array(times), "SCALAR", limits=True)
    tracks = []
    samplers = []
    published_frames = np.broadcast_to(before, frames.shape).copy()
    for index, joint in enumerate(skin["joints"]):
        for prop, start, end, kind in (
            ("translation", 0, 3, "VEC3"), ("rotation", 3, 7, "VEC4"), ("scale", 7, 10, "VEC3"),
        ):
            values = frames[:, index, start:end]
            if not np.any(np.abs(values - values[0]) > 1.0e-6):
                continue
            track = append_accessor(document, output, values, kind)
            tracks.append({"sampler": len(samplers), "target": {"node": joint, "path": prop}})
            samplers.append({"input": time_accessor, "output": track, "interpolation": "LINEAR"})
            published_frames[:, index, start:end] = values
    document["animations"] = [{"name": CLIP, "samplers": samplers, "channels": tracks}]

    results = {}
    for frame, metadata_pose in zip(published_frames, metadata["poses"]):
        name = metadata_pose["name"]
        upstream_neutral = sample(samples, f"{name}-neutral", neutral.shape)
        joints, transforms = skin_pose(document, skin, frame, inverse_binds, joint_indices, weights)
        predicted_neutral = np.einsum("nij,nj->ni", transforms[:, :3, :3], neutral) + transforms[:, :3, 3]
        expected_joints = sample(samples, f"{name}-joints", joints.shape)
        joint_error = error(expected_joints, joints)
        if joint_error > rest_limit:
            raise ValueError(f"{name} neutral skeleton differs by {joint_error:.6f} mm")
        tests = {}
        for case in metadata["cases"] + metadata["held"]:
            target = sample(samples, f'{name}-{case["name"]}', neutral.shape)
            delta = np.zeros_like(neutral)
            for axis, value in case["values"].items():
                extent, sampled_delta = entries[(axis, value > 0)]
                gain = abs(value) / extent
                if not 0 < gain <= 1:
                    raise ValueError(f'{case["name"]} is outside the sampled range')
                delta += sampled_delta * gain
            applied_delta = np.einsum("nij,nj->ni", transforms[:, :3, :3], delta)
            difference = error(target - upstream_neutral, applied_delta)
            tolerance = rest_limit if metadata_pose["time"] == 0 else pose_limit
            if difference > tolerance:
                raise ValueError(f'{name}: {case["name"]} differs by {difference:.6f} mm')
            tests[case["name"]] = {"shape_effect_error_mm": difference}
        results[name] = {
            "neutral_absolute_error_mm": error(upstream_neutral, predicted_neutral),
            "neutral_joint_error_mm": joint_error,
            "samples": tests,
        }

    document["buffers"][0]["byteLength"] = len(output)
    header = json.dumps(document, separators=(",", ":")).encode()
    header += b" " * (-len(header) % 4)
    encoded = (
        struct.pack("<4sIII4s", b"glTF", 2, 28 + len(header) + len(output), len(header), b"JSON")
        + header + struct.pack("<I4s", len(output), b"BIN\x00") + output
    )
    return encoded, {
        "source_sha256": hashlib.sha256(source).hexdigest(),
        "source_vertex_count": len(neutral),
        "source_joint_count": len(skin["joints"]),
        "source_BIN_prefix_bytes": len(binary),
        "clip": CLIP,
        "clip_tracks": len(tracks),
        "morphs": names,
        "rest_tolerance_mm": rest_limit,
        "pose_delta_tolerance_mm": pose_limit,
        "poses": results,
        "upstream_joint_and_head_audit": metadata["audit"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("samples", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--mesh", type=int, required=True)
    parser.add_argument("--rest-error-mm", type=float, required=True)
    parser.add_argument("--pose-error-mm", type=float, required=True)
    args = parser.parse_args()
    if args.mesh < 0 or any(
        not np.isfinite(limit) or limit <= 0 for limit in (args.rest_error_mm, args.pose_error_mm)
    ):
        parser.error("use a nonnegative mesh index and positive finite tolerances")
    artifact, receipt = bake(
        args.source.read_bytes(), args.samples, args.mesh, args.rest_error_mm, args.pose_error_mm
    )
    with args.output.open("xb") as destination:
        destination.write(artifact)
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
