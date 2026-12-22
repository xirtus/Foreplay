#!/usr/bin/env python3
"""Extract the real Tina breast/glute tissue patches for the browser jiggle lab.

Reads the local high-quality Tina tissue review source (a GLB, its version 3
profile and the source skin) and writes a compact gzipped JSON bundle:

    scripts/review/static/tissue-lab-tina.json.gz

The bundle contains the rest-pose skinned body, head, top and shorts meshes in
scene metres plus the four authored close-up cages, their skin-surface
triangles, and a lab pinch point/outward direction per region.

The input directory is local-only (port_mounts is git-ignored); the generated
bundle is the versioned lab input.  Requires numpy (python3.13 on this host).
"""

import argparse
import gzip
import hashlib
import json
import math
import struct
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = ROOT / "port_mounts/persona-tissue-high-quality-review/native-single"
DEFAULT_OUTPUT = ROOT / "scripts/review/static/tissue-lab-tina.json.gz"

COMPONENT = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
WIDTH = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


def glb_read(path):
    source = path.read_bytes()
    magic, version, length, json_size, kind = struct.unpack_from("<4sIII4s", source)
    if (magic, version, length, kind) != (b"glTF", 2, len(source), b"JSON"):
        raise ValueError("expected a GLB 2.0 file with a single JSON chunk")
    end = 20 + json_size
    size, kind = struct.unpack_from("<I4s", source, end)
    if kind != b"BIN\0":
        raise ValueError("expected a single BIN chunk")
    return json.loads(source[20:end]), source[end + 8:]


def array(document, binary, index):
    accessor = document["accessors"][index]
    view = document["bufferViews"][accessor["bufferView"]]
    offset = view.get("byteOffset", 0) + accessor.get("byteOffset", 0)
    count = accessor["count"]
    width = WIDTH[accessor["type"]]
    dtype = np.dtype(COMPONENT[accessor["componentType"]])
    stride = view.get("byteStride", width * dtype.itemsize)
    if stride == width * dtype.itemsize:
        values = np.frombuffer(binary, dtype=dtype, count=count * width, offset=offset).reshape(count, width)
    else:
        values = np.stack([np.frombuffer(binary, dtype=dtype, count=width, offset=offset + i * stride) for i in range(count)])
    return values.astype(np.float64 if dtype == np.float32 else dtype).copy()


def quaternion_matrix(q):
    x, y, z, w = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w), 0],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w), 0],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y), 0],
        [0, 0, 0, 1],
    ], dtype=np.float64)


def local_matrix(node):
    if "matrix" in node:
        return np.array(node["matrix"], dtype=np.float64).reshape(4, 4).T
    matrix = quaternion_matrix(node.get("rotation", [0, 0, 0, 1]))
    matrix[:3, :3] *= np.array(node.get("scale", [1, 1, 1]), dtype=np.float64)
    matrix[:3, 3] = node.get("translation", [0, 0, 0])
    return matrix


def world_transforms(document):
    nodes = document["nodes"]
    parent = {}
    for index, node in enumerate(nodes):
        for child in node.get("children", []):
            parent[child] = index
    cache = {}

    def world(index):
        if index not in cache:
            matrix = local_matrix(nodes[index])
            cache[index] = world(parent[index]) @ matrix if index in parent else matrix
        return cache[index]

    for index in range(len(nodes)):
        world(index)
    return cache


def skinned_positions(document, binary, world, node_index):
    node = document["nodes"][node_index]
    skin = document["skins"][node["skin"]]
    primitive = document["meshes"][node["mesh"]]["primitives"][0]
    attributes = primitive["attributes"]
    positions = array(document, binary, attributes["POSITION"])
    joint_keys = sorted(key for key in attributes if key.startswith("JOINTS_"))
    weight_keys = [key.replace("JOINTS", "WEIGHTS") for key in joint_keys]
    inverse_bind = array(document, binary, skin["inverseBindMatrices"]).reshape(-1, 4, 4).transpose(0, 2, 1)
    palette = np.stack([world[joint] @ inverse_bind[i] for i, joint in enumerate(skin["joints"])])
    out = np.zeros((len(positions), 3), dtype=np.float64)
    for joint_key, weight_key in zip(joint_keys, weight_keys):
        joints = array(document, binary, attributes[joint_key]).astype(np.int64)
        weights = array(document, binary, attributes[weight_key]).astype(np.float64)
        for slot in range(joints.shape[1]):
            weight = weights[:, slot]
            if not np.any(weight):
                continue
            matrix = palette[joints[:, slot]]
            out += np.einsum("nij,nj->ni", matrix[:, :3, :3], positions) * weight[:, None] + matrix[:, :3, 3] * weight[:, None]
    return out, array(document, binary, primitive["indices"]).astype(np.uint32).reshape(-1, 3)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    source = args.source
    document, binary = glb_read(source / "Source.glb")
    profile = json.loads((source / "Profile.json").read_text())
    world = world_transforms(document)

    body, body_indices = skinned_positions(document, binary, world, 1)
    head, head_indices = skinned_positions(document, binary, world, 0)
    top, top_indices = skinned_positions(document, binary, world, 1188)
    shorts, shorts_indices = skinned_positions(document, binary, world, 1189)

    regions = []
    for region in profile["regions"]:
        close_up = region["close_up"]
        frame = world[region["anchor_node"]]
        local_rest = np.array(close_up["rest_points_m"], dtype=np.float64)
        points = local_rest @ frame[:3, :3].T + frame[:3, 3]
        tetrahedra = np.array(close_up["tetrahedra"], dtype=np.int64)
        pins = np.array(close_up["pinned_points"], dtype=np.int64)

        bindings = close_up["surfaces"][0]["bindings"]
        lookup = {}
        for binding in bindings:
            weights = np.array(binding["cage"]["weights"], dtype=np.float64)
            corner = int(np.argmax(weights))
            if weights[corner] < 0.999:
                raise ValueError("lab extraction expects one-hot skin bindings")
            vertex = int(binding["vertex"])
            cage_vertex = int(tetrahedra[binding["cage"]["tetrahedron"], corner])
            if cage_vertex in lookup.values():
                raise ValueError("duplicate surface vertex binding")
            lookup[vertex] = cage_vertex
        # Skin triangles whose three vertices are all bound to this cage.
        remap = np.full(len(body), -1, dtype=np.int64)
        for vertex, cage_vertex in lookup.items():
            remap[vertex] = cage_vertex
        mapped = remap[body_indices]
        triangles = mapped[(mapped >= 0).all(axis=1)]
        if len(triangles) == 0:
            raise ValueError("no surface triangles for " + region["id"])
        a, b, c = (points[triangles[:, i]] for i in range(3))
        normal = np.cross(b - a, c - a).sum(axis=0)
        expect = np.array([0.0, 0.0, 1.0 if region["id"].startswith("breast") else -1.0])
        if float(np.dot(normal, expect)) < 0.0:
            triangles = triangles[:, [0, 2, 1]]
            normal = -normal
        outward = normal / np.linalg.norm(normal)
        pinch_vertex = int(np.argmax(points @ outward))
        pinch_point = points[pinch_vertex]

        volumes = []
        for tet in tetrahedra:
            a_, b_, c_, d_ = (points[int(index)] for index in tet)
            volumes.append(float(np.dot(np.cross(b_ - a_, c_ - a_), d_ - a_)) / 6.0)
        if min(volumes) <= 0.0:
            raise ValueError("non-positive rest tetrahedron in " + region["id"])

        centroid = points.mean(axis=0)
        regions.append({
            "id": region["id"],
            "group": "breasts" if region["id"].startswith("breast") else "glutes",
            "anchor": document["nodes"][region["anchor_node"]].get("name"),
            "points": points.round(7).ravel().tolist(),
            "tetrahedra": tetrahedra.ravel().astype(int).tolist(),
            "pins": pins.astype(int).tolist(),
            "triangles": triangles.ravel().astype(int).tolist(),
            "pinch_point": [float(v) for v in pinch_point],
            "pinch_outward": [float(v) for v in outward],
            "rest_volume": float(sum(volumes)),
            "center": [float(v) for v in centroid],
        })

    bundle = {
        "schema": "foreplay.persona.tissue-lab-bodies/1",
        "source": {
            "directory": "port_mounts/persona-tissue-high-quality-review/native-single",
            "glb_sha256": hashlib.sha256((source / "Source.glb").read_bytes()).hexdigest(),
            "profile_sha256": hashlib.sha256((source / "Profile.json").read_bytes()).hexdigest(),
            "note": "MC Tina high-quality tissue review source; full authored close-up cages (version 3 profile).",
        },
        "units": "metres, rest-pose skinned scene space",
        "meshes": {
            "body": {"positions": body.round(6).ravel().tolist(), "indices": body_indices.ravel().astype(int).tolist()},
            "head": {"positions": head.round(6).ravel().tolist(), "indices": head_indices.ravel().astype(int).tolist()},
            "top": {"positions": top.round(6).ravel().tolist(), "indices": top_indices.ravel().astype(int).tolist()},
            "shorts": {"positions": shorts.round(6).ravel().tolist(), "indices": shorts_indices.ravel().astype(int).tolist()},
        },
        "regions": regions,
    }
    payload = json.dumps(bundle, separators=(",", ":"), ensure_ascii=True).encode()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(gzip.compress(payload, compresslevel=9, mtime=0))
    print(json.dumps({
        "output": str(args.output), "json_bytes": len(payload), "gzip_bytes": args.output.stat().st_size,
        "body_vertices": len(body), "body_triangles": len(body_indices),
        "regions": {r["id"]: {"points": len(r["points"]) // 3, "tets": len(r["tetrahedra"]) // 4,
                                "surface_triangles": len(r["triangles"]) // 3} for r in regions},
    }, indent=2))


if __name__ == "__main__":
    main()
