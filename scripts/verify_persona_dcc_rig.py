#!/usr/bin/env python3
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""Verify a Persona DCC GLB in Blender's independent glTF and armature pipeline.

blender --background --factory-startup --python-exit-code 1 \
  --python scripts/verify_persona_dcc_rig.py -- /tmp/halloween.glb /tmp/tina.glb
"""

from collections import Counter, defaultdict
import json
import math
from pathlib import Path
from statistics import mean
import struct
import sys

import bpy
from mathutils import Matrix, Quaternion, Vector
from mathutils.kdtree import KDTree


def read_preview(path):
    data = path.read_bytes()
    tag, version, length, size, chunk = struct.unpack_from("<4sIII4s", data)
    assert (tag, version, length, chunk) == (b"glTF", 2, len(data), b"JSON")
    binary_len, binary_tag = struct.unpack_from("<I4s", data, 20 + size)
    assert (binary_len, binary_tag) == (len(data) - 28 - size, b"BIN\0")
    return json.loads(data[20 : 20 + size]), memoryview(data)[28 + size :]


def accessor(root, binary, index, shape, component_type, code, width):
    item = root["accessors"][index]
    assert (item["type"], item["componentType"]) == (shape, component_type)
    view = root["bufferViews"][item["bufferView"]]
    start = view.get("byteOffset", 0) + item.get("byteOffset", 0)
    fmt = "<" + code * width
    step = struct.calcsize(fmt)
    assert view.get("byteStride", step) == step
    return struct.iter_unpack(fmt, binary[start : start + item["count"] * step])


def check_bind_data(root, binary):
    nodes = root["nodes"]
    parents = {
        child: index for index, node in enumerate(nodes) for child in node.get("children", [])
    }
    worlds = {}

    def world(index):
        if index not in worlds:
            node = nodes[index]
            x, y, z, w = node.get("rotation", (0, 0, 0, 1))
            local = Matrix.LocRotScale(
                Vector(node.get("translation", (0, 0, 0))),
                Quaternion((w, x, y, z)),
                Vector(node.get("scale", (1, 1, 1))),
            )
            worlds[index] = world(parents[index]) @ local if index in parents else local
        return worlds[index]

    identity = Matrix.Identity(4)
    inverse_error = 0.0
    result = {}
    for skin in root["skins"]:
        values = accessor(root, binary, skin["inverseBindMatrices"], "MAT4", 5126, "f", 16)
        for columns, joint in zip(values, skin["joints"], strict=True):
            inverse = Matrix([columns[i : i + 4] for i in range(0, 16, 4)]).transposed()
            product = world(joint) @ inverse
            inverse_error = max(
                inverse_error, max(abs(a - b) for ra, rb in zip(product, identity) for a, b in zip(ra, rb))
            )
        result[skin["name"]] = len(skin["joints"])
    assert inverse_error < 1e-4, inverse_error
    assert result.keys() == {"Head", "Body"}, result
    assert min(result.values()) > 100, result

    max_influences = 0
    for node in nodes:
        if "mesh" not in node:
            continue
        joint_count = len(root["skins"][node["skin"]]["joints"])
        for primitive in root["meshes"][node["mesh"]]["primitives"]:
            attrs = primitive["attributes"]
            count = root["accessors"][attrs["POSITION"]]["count"]
            totals = [0.0] * count
            influences = [0] * count
            joint_sets = sorted(int(key.removeprefix("JOINTS_")) for key in attrs if key.startswith("JOINTS_"))
            assert joint_sets == list(range(len(joint_sets))) and joint_sets
            for slot in joint_sets:
                joints = accessor(root, binary, attrs[f"JOINTS_{slot}"], "VEC4", 5123, "H", 4)
                weights = accessor(root, binary, attrs[f"WEIGHTS_{slot}"], "VEC4", 5126, "f", 4)
                for vertex, (indices, weights) in enumerate(zip(joints, weights, strict=True)):
                    for index, weight in zip(indices, weights, strict=True):
                        assert math.isfinite(weight) and weight >= 0.0 and index < joint_count
                        totals[vertex] += weight
                        influences[vertex] += weight > 0.0
            assert all(abs(total - 1.0) < 1e-6 for total in totals)
            max_influences = max(max_influences, max(influences))
    assert max_influences > 4, max_influences

    clips = {clip["name"]: clip for clip in root["animations"]}
    clip = clips["Persona forearm check"]
    target = clip["channels"][0]["target"]
    assert target["path"] == "rotation" and nodes[target["node"]]["name"] == "lowerarm_l"
    body_skin = next(skin for skin in root["skins"] if skin["name"] == "Body")
    assert target["node"] in body_skin["joints"]
    head_skin = next(skin for skin in root["skins"] if skin["name"] == "Head")
    shared = set(head_skin["joints"]) & set(body_skin["joints"])
    if shared:
        assert head_skin["skeleton"] == body_skin["skeleton"]
        target = clips["Persona neck check"]["channels"][0]["target"]
        assert target["path"] == "rotation" and nodes[target["node"]]["name"] == "neck_01"
        assert target["node"] in shared
    else:
        assert "Persona neck check" not in clips
    return {
        "joints": result,
        "max_influences": max_influences,
        "inverse_bind_error": inverse_error,
        "shared_joints": len(shared),
    }


def measure_neck_seam(root, binary):
    rings = {}
    for mesh in root["meshes"]:
        for primitive in mesh["primitives"]:
            name = primitive["extras"]["sourceMeshName"]
            if name not in {"head_lod0_mesh", "body_lod0_mesh"}:
                continue
            positions = accessor(root, binary, primitive["attributes"]["POSITION"], "VEC3", 5126, "f", 3)
            # Weld only the layout copies at UV seams in this measurement.
            points = [tuple(round(value, 6) for value in position) for position in positions]
            indices = accessor(root, binary, primitive["indices"], "SCALAR", 5125, "I", 1)
            edges = Counter()
            for triangle in zip(*[iter(indices)] * 3, strict=True):
                a, b, c = (points[index] for (index,) in triangle)
                for first, last in ((a, b), (b, c), (c, a)):
                    if first != last:
                        edges[tuple(sorted((first, last)))] += 1
            adjacent = defaultdict(set)
            for (first, last), count in edges.items():
                if count == 1:
                    adjacent[first].add(last)
                    adjacent[last].add(first)
            # The verified fixture shells have one open neck boundary.
            assert adjacent and all(len(neighbors) == 2 for neighbors in adjacent.values()), name
            todo = [next(iter(adjacent))]
            ring = set()
            while todo:
                vertex = todo.pop()
                if vertex not in ring:
                    ring.add(vertex)
                    todo.extend(adjacent[vertex])
            assert len(ring) == len(adjacent), name
            rings[name] = ring
    head, body = rings["head_lod0_mesh"], rings["body_lod0_mesh"]
    distances = [min(math.dist(first, last) for last in body) for first in head]
    distances += [min(math.dist(first, last) for last in head) for first in body]
    return {
        "head_boundary_vertices": len(head),
        "body_boundary_vertices": len(body),
        "mean_gap_mm": 1000 * mean(distances),
        "max_gap_mm": 1000 * max(distances),
    }, (head, body)


def evaluate_pose(path, shared_joints, neck_boundaries):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(path))
    scene = bpy.context.scene
    arms = [obj for obj in scene.objects if obj.type == "ARMATURE"]
    bone_shapes = {bone.custom_shape for arm in arms for bone in arm.pose.bones}
    meshes = [obj for obj in scene.objects if obj.type == "MESH" and obj not in bone_shapes]
    assert len(arms) == (1 if shared_joints else 2) and meshes, (len(arms), len(meshes))
    assert all(any(mod.type == "ARMATURE" for mod in obj.modifiers) for obj in meshes), [
        (obj.name, [mod.type for mod in obj.modifiers]) for obj in meshes
    ]
    def snapshot(frame):
        whole = math.floor(frame)
        scene.frame_set(whole, subframe=frame - whole)
        depsgraph = bpy.context.evaluated_depsgraph_get()
        points = {}
        for obj in meshes:
            evaluated = obj.evaluated_get(depsgraph)
            mesh = evaluated.to_mesh()
            points[obj.name] = [evaluated.matrix_world @ vertex.co for vertex in mesh.vertices]
            evaluated.to_mesh_clear()
        return points

    def evaluate_clip(clip_name):
        action, = [action for action in bpy.data.actions if clip_name in action.name]
        for arm in arms:
            state = arm.animation_data
            if state is None:
                continue
            assigned = state.action is action
            for track in state.nla_tracks:
                track.mute = True
                for strip in track.strips:
                    if strip.action is action:
                        state.action = action
                        state.action_slot = strip.action_slot
                        assigned = True
            if not assigned:
                state.action = None
        start, end = action.frame_range
        assert end > start
        rest = snapshot(start)
        pose = snapshot((start + end) / 2)
        returned = snapshot(end)
        changes = {}
        for name, neutral in rest.items():
            motion = [(a - b).length for a, b in zip(neutral, pose[name], strict=True)]
            drift = max((a - b).length for a, b in zip(neutral, returned[name], strict=True))
            assert drift < 1e-5, (name, drift)
            changes[name] = {
                "moved_vertices": sum(change > 1e-3 for change in motion),
                "max_displacement_m": max(motion),
            }
        receipt = {"clip_frame_range": [start, end], "mesh_motion": changes}
        if clip_name == "Persona neck check":
            posed_rings = []
            for part, ring in zip(("head", "body_"), neck_boundaries, strict=True):
                name, = [name for name in rest if part in name.lower()]
                tree = KDTree(len(rest[name]))
                for index, point in enumerate(rest[name]):
                    tree.insert(point, index)
                tree.balance()
                posed_ring = []
                for x, y, z in ring:
                    # glTF's Y-up right-handed coordinates become Blender Z-up.
                    _, index, distance = tree.find(Vector((x, -z, y)))
                    assert distance < 1e-4, (name, distance)
                    posed_ring.append(pose[name][index])
                posed_rings.append(posed_ring)
            head, body = posed_rings
            posed_gap = max(
                max(min(math.dist(p, q) for q in body) for p in head),
                max(min(math.dist(p, q) for q in head) for p in body),
            )
            receipt["max_posed_neck_gap_mm"] = 1000 * posed_gap
            assert posed_gap < 1e-4, receipt
        return receipt

    forearm = evaluate_clip("Persona forearm check")
    body_motion = [
        value["moved_vertices"]
        for name, value in forearm["mesh_motion"].items()
        if "body_" in name.lower()
    ]
    assert body_motion and max(body_motion) > 100, forearm
    assert not any(
        value["moved_vertices"] for name, value in forearm["mesh_motion"].items() if "head" in name.lower()
    )
    result = {"armatures": len(arms), "forearm": forearm}
    if shared_joints:
        neck = evaluate_clip("Persona neck check")
        assert any(
            value["moved_vertices"] > 1000 for name, value in neck["mesh_motion"].items() if "head" in name.lower()
        ), neck
        result["neck"] = neck
    return result


fixtures = sys.argv[sys.argv.index("--") + 1 :]
if not fixtures:
    raise SystemExit("Pass at least one GLB after --")

for fixture in fixtures:
    source = Path(fixture).resolve(strict=True)
    metadata, payload = read_preview(source)
    receipt = check_bind_data(metadata, payload)
    receipt["neutral_neck_seam"], boundaries = measure_neck_seam(metadata, payload)
    if receipt["shared_joints"]:
        assert receipt["neutral_neck_seam"]["max_gap_mm"] < 0.1, receipt
    receipt.update(evaluate_pose(source, receipt["shared_joints"], boundaries))
    print(json.dumps({"verified_dcc_rig": str(source), **receipt}, sort_keys=True))
