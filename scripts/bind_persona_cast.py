"""Bind the local lean athletic or bodybuilder Persona GLB in Blender.

Usage: blender -b --factory-startup --python-exit-code 1 --python \
    scripts/bind_persona_cast.py -- lean SOURCE.glb NEW_OUTPUT.glb
The original position, face, material and gaze buffers stay in the output.
"""

import argparse
import copy
import json
import math
from pathlib import Path
import struct
import sys

import bpy
from mathutils.kdtree import KDTree
import numpy as np


def landmarks(profile):
    if profile == "lean":
        center = [(0,.526,-.02),(0,.594,-.012),(0,.655,-.025),(0,.723,-.035),
                  (0,.808,-.023),(0,.864,-.012),(0,.980,-.005)]
        arm = [(.079,.805,-.044),(.151,.652,-.041),(.218,.542,-.026),(.248,.492,-.022)]
        leg = [(.055,.526,-.027),(.043,.341,-.016),(.043,.079,-.021),(.045,.017,.041),(.045,.011,.073)]
    else:
        center = [(0,.508,-.03),(0,.573,-.016),(0,.641,-.026),(0,.711,-.042),
                  (0,.804,-.029),(0,.857,-.018),(0,.975,-.008)]
        arm = [(.109,.807,-.036),(.191,.662,-.045),(.265,.537,-.024),(.293,.475,-.01)]
        leg = [(.074,.511,-.028),(.067,.312,.001),(.065,.062,-.005),(.069,.021,.045),(.071,.01,.073)]
    chain = ["root", "pelvis", "spine_01", "spine_02", "spine_03", "neck_01", "head"]
    joints = [("root", None, (0, 0, 0), (0, .06, 0))]
    for index, (head, tail) in enumerate(zip(center, center[1:])):
        joints.append((chain[index + 1], chain[index], head, tail))
    clavicle = (.036, center[4][1] - .008, -.026)
    for side, sign in [("l", 1), ("r", -1)]:
        for names, points, parent in [
            (["clavicle", "upperarm", "lowerarm", "hand"], [clavicle, *arm], "spine_03"),
            (["thigh", "calf", "foot", "ball"], leg, "pelvis"),
        ]:
            def mirrored(point):
                return point[0] * sign, point[1], point[2]
            for name, head, tail in zip(names, points, points[1:]):
                name = f"{name}_{side}"
                joints.append((name, parent, mirrored(head), mirrored(tail)))
                parent = name
    return joints


def read_glb(path):
    content = path.read_bytes()
    if len(content) < 28:
        raise ValueError("Expected a GLB 2.0 source.")
    magic, version, length, json_size, chunk = struct.unpack_from("<4sIII4s", content)
    if (magic, version, length, chunk) != (b"glTF", 2, len(content), b"JSON"):
        raise ValueError("Invalid GLB header.")
    binary_offset = 20 + json_size
    binary_size, kind = struct.unpack_from("<I4s", content, binary_offset)
    if kind != b"BIN\0" or binary_offset + 8 + binary_size != length:
        raise ValueError("Expected a self-contained GLB with one BIN chunk.")
    return json.loads(content[20:binary_offset]), content[binary_offset + 8:]


def read_accessor(asset, binary, index):
    accessor = asset["accessors"][index]
    view = asset["bufferViews"][accessor["bufferView"]]
    stride = view.get("byteStride")
    if view["buffer"] != 0 or stride is not None or "sparse" in accessor:
        raise ValueError("The solver expects densely packed source positions and indices.")
    start = view.get("byteOffset", 0) + accessor.get("byteOffset", 0)
    width = {"VEC3": 3, "SCALAR": 1}[accessor["type"]]
    dtype = {5121: "u1", 5123: "<u2", 5125: "<u4", 5126: "<f4"}[accessor["componentType"]]
    data = np.frombuffer(binary, dtype=dtype, count=accessor["count"] * width, offset=start)
    return data.reshape(-1, width).copy()


def validate_profile(asset, profile):
    root = asset["nodes"][asset["scenes"][asset.get("scene", 0)]["nodes"][0]]
    orientation = [0, 0, 0, 1] if profile == "lean" else [0, 1, 0, 0]
    named_meshes = asset.get("meshes", [])
    if asset.get("skins") or len(named_meshes) != 3 or root.get("rotation") != orientation:
        raise ValueError("Profile expects the original Persona live-gaze cast export.")
    control_names = {name for mesh in named_meshes for name in mesh.get("extras", {}).get("targetNames", [])}
    if not {"Gaze left", "Gaze right", "Gaze up", "Gaze down"} <= control_names:
        raise ValueError("Original gaze targets are missing.")
    for node in asset["nodes"]:
        if "mesh" in node and any(name in node for name in ("matrix", "translation", "rotation", "scale")):
            raise ValueError("The cast profile expects mesh nodes with identity local transforms.")
    body = named_meshes[0]["primitives"][0]
    signature = (asset["accessors"][body["attributes"]["POSITION"]]["count"],
                 asset["accessors"][body["indices"]]["count"])
    expected = (12885, 66528) if profile == "lean" else (12853, 66975)
    if signature != expected:
        raise ValueError(f"Expected cast topology {expected}, found {signature}.")
    matrix = np.eye(4)
    if profile == "bodybuilder":
        matrix[0, 0] = matrix[2, 2] = -1
    return body, matrix


def heat_weights(positions, faces, joints):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    mesh = bpy.data.meshes.new("Weight solver proxy")
    mesh.from_pydata(positions.tolist(), [], faces.tolist())
    mesh.update()
    surface = bpy.data.objects.new("Weight solver proxy", mesh)
    bpy.context.collection.objects.link(surface)
    bpy.context.view_layer.objects.active = surface
    surface.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.mesh.remove_doubles(threshold=1e-6)
    bpy.ops.object.mode_set(mode="OBJECT")

    armature = bpy.data.armatures.new("Weight solver joints")
    rig = bpy.data.objects.new("Weight solver joints", armature)
    bpy.context.collection.objects.link(rig)
    bpy.context.view_layer.objects.active = rig
    surface.select_set(False)
    rig.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")
    for name, parent, head, tail in joints:
        bone = armature.edit_bones.new(name)
        bone.head, bone.tail = head, tail
        if parent:
            bone.parent = armature.edit_bones[parent]
        if name in {"root", "ball_l", "ball_r"}:
            bone.use_deform = False
    bpy.ops.object.mode_set(mode="OBJECT")
    surface.select_set(True)
    bpy.ops.object.parent_set(type="ARMATURE_AUTO")

    tree = KDTree(len(mesh.vertices))
    for vertex in mesh.vertices:
        tree.insert(vertex.co, vertex.index)
    tree.balance()
    groups = {group.index: group.name for group in surface.vertex_groups}
    joint_ids = {name: i for i, (name, _, _, _) in enumerate(joints)}
    packed_ids, packed_weights = [], []
    for position in positions:
        _, index, distance = tree.find(position)
        if distance > 1e-5:
            raise ValueError("A source vertex no longer matches the weight solver proxy.")
        ranked = sorted(
            ((joint_ids[groups[g.group]], g.weight) for g in mesh.vertices[index].groups if g.weight > 1e-5),
            key=lambda entry: (-entry[1], entry[0]),
        )[:4]
        total = sum(weight for _, weight in ranked)
        if total <= 0:
            raise ValueError("Blender bone heat left an unbound source vertex.")
        ranked.extend([(0, 0.0)] * (4 - len(ranked)))
        packed_ids.append([joint for joint, _ in ranked])
        packed_weights.append([weight / total for _, weight in ranked])
    return packed_ids, packed_weights


def write_skin(asset, original, orientation, joints, packed, path, pose_check):
    binary = bytearray(original)

    def append(data, dtype, kind, target=None):
        array = np.asarray(data, dtype=dtype)
        payload = array.tobytes()
        view = {"buffer": 0, "byteLength": len(payload), "byteOffset": len(binary)}
        if target is not None:
            view["target"] = target
        binary.extend(payload)
        binary.extend(b"\0" * (-len(binary) % 4))
        asset["bufferViews"].append(view)
        field = {"bufferView": len(asset["bufferViews"]) - 1, "count": len(array),
                 "componentType": {"<f4": 5126, "<u2": 5123}[dtype], "type": kind}
        if kind == "SCALAR":
            field.update(min=[float(array.min())], max=[float(array.max())])
        asset["accessors"].append(field)
        return len(asset["accessors"]) - 1

    parents, ids, binds = {}, {}, []
    for name, parent, head, _ in joints:
        bind = np.eye(4)
        bind[:3, 3] = head
        binds.append((np.linalg.inv(bind) @ orientation).T.flatten())
        index = len(asset["nodes"])
        asset["nodes"].append({"name": name, "translation": (np.array(head) - parents.get(parent, np.zeros(3))).tolist()})
        parents[name], ids[name] = np.array(head), index
        if parent is None:
            asset["scenes"][asset.get("scene", 0)]["nodes"].append(index)
        else:
            asset["nodes"][ids[parent]].setdefault("children", []).append(index)
    asset["skins"] = [{"name": "Persona A-pose body rig", "joints": list(ids.values()), "skeleton": ids["root"],
                       "inverseBindMatrices": append(binds, "<f4", "MAT4")}]
    head_id = list(ids).index("head")
    for node in asset["nodes"]:
        if "mesh" not in node:
            continue
        node["skin"] = 0
        for primitive in asset["meshes"][node["mesh"]]["primitives"]:
            attrs = primitive["attributes"]
            count = asset["accessors"][attrs["POSITION"]]["count"]
            if node["mesh"] == 0:
                indices, weights = packed
            else:
                indices, weights = [(head_id, 0, 0, 0)] * count, [(1, 0, 0, 0)] * count
            attrs["JOINTS_0"] = append(indices, "<u2", "VEC4", 34962)
            attrs["WEIGHTS_0"] = append(weights, "<f4", "VEC4", 34962)
    angle = math.radians(72) / 2
    rest, flex = [0, 0, 0, 1], [0, 0, math.sin(angle), math.cos(angle)]
    asset["animations"] = [{
        "name": "Left forearm flex check",
        "samplers": [{"input": append([0, 1, 2], "<f4", "SCALAR"),
                      "output": append([rest, flex, rest], "<f4", "VEC4"), "interpolation": "LINEAR"}],
        "channels": [{"sampler": 0, "target": {"node": ids["lowerarm_l"], "path": "rotation"}}],
    }]
    asset["buffers"][0]["byteLength"] = len(binary)
    assert binary[:len(original)] == original

    def save(destination, document):
        data = json.dumps(document, allow_nan=False, separators=(",", ":")).encode()
        data += b" " * (-len(data) % 4)
        with destination.open("xb") as output:
            output.write(struct.pack("<4sIII4s", b"glTF", 2, 28 + len(data) + len(binary), len(data), b"JSON"))
            output.write(data)
            output.write(struct.pack("<I4s", len(binary), b"BIN\0"))
            output.write(binary)
    save(path, asset)
    if pose_check:
        posed = copy.deepcopy(asset)
        posed["nodes"][ids["lowerarm_l"]]["rotation"] = flex
        save(pose_check, posed)


def verify_motion(source, rigged):
    def open_body(path):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.ops.import_scene.gltf(filepath=str(path))
        return max(
            (obj for obj in bpy.context.scene.objects if obj.type == "MESH"),
            key=lambda obj: len(obj.data.vertices),
        )

    def sample(body):
        result = body.evaluated_get(bpy.context.evaluated_depsgraph_get())
        return [result.matrix_world @ vertex.co for vertex in result.data.vertices]

    original = sample(open_body(source))
    tree = KDTree(len(original))
    for index, point in enumerate(original):
        tree.insert(point, index)
    tree.balance()
    body = open_body(rigged)
    clip, = (action for action in bpy.data.actions if "Left forearm flex check" in action.name)
    scene = bpy.context.scene
    first, last = clip.frame_range
    scene.frame_set(round(first))
    neutral = sample(body)
    scene.frame_set(round((first + last) / 2))
    flexed = sample(body)
    scene.frame_set(round(last))
    returned = sample(body)
    neutral_error = max(tree.find(point)[2] for point in neutral)
    motion = max((rest - flex).length for rest, flex in zip(neutral, flexed))
    foot_drift = max((rest - flex).length for rest, flex in zip(neutral, flexed) if rest.z < 0.09)
    return_error = max((rest - end).length for rest, end in zip(neutral, returned))
    print(f"GLB clip check: neutral max {neutral_error:.3g}, flex max {motion:.3g}, "
          f"foot drift {foot_drift:.3g}, return max {return_error:.3g} source units.")
    if neutral_error >= 2e-5 or motion <= 0.05 or foot_drift >= 0.002 or return_error >= 2e-5:
        raise ValueError("The reopened GLB did not pass the motion gates.")


def main(args):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", choices=("lean", "bodybuilder"))
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--pose-check", type=Path)
    options = parser.parse_args(args)
    asset, binary = read_glb(options.source)
    body, orientation = validate_profile(asset, options.profile)
    coords = read_accessor(asset, binary, body["attributes"]["POSITION"])
    faces = read_accessor(asset, binary, body["indices"]).reshape(-1, 3)
    joints = landmarks(options.profile)
    packed = heat_weights(coords @ orientation[:3, :3].T, faces, joints)
    write_skin(asset, binary, orientation, joints, packed, options.output, options.pose_check)
    print(f"Bound {len(coords)} source vertices to {len(joints)} body joints. Preserved original BIN and four gaze targets.")
    verify_motion(options.source, options.output)


if __name__ == "__main__":
    main(sys.argv[sys.argv.index("--") + 1:])
