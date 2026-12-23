#!/usr/bin/env python3
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""Export actual head layout samples through Blender's glTF neck animation."""

import json
import math
from pathlib import Path
import struct
import sys

import bpy
from mathutils import Vector
from mathutils.kdtree import KDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from verify_persona_groom_attachment import head_mesh


def sample(scene, head, frame):
    whole = math.floor(frame)
    scene.frame_set(whole, subframe=frame-whole)
    depgraph = bpy.context.evaluated_depsgraph_get()
    obj = head.evaluated_get(depgraph)
    data = obj.to_mesh()
    try:
        return [obj.matrix_world @ vertex.co for vertex in data.vertices]
    finally:
        obj.to_mesh_clear()


def run(source, output):
    layout = [position for position, _ in head_mesh(source)]
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(source))
    scene = bpy.context.scene
    armature, = [obj for obj in scene.objects if obj.type == "ARMATURE"]
    head, = [obj for obj in scene.objects if obj.type == "MESH" and obj.name == "Head"]
    action, = [item for item in bpy.data.actions if "Persona neck check" in item.name]
    state = armature.animation_data
    for track in state.nla_tracks:
        track.mute = True
        for strip in track.strips:
            if strip.action is action:
                state.action = action
                state.action_slot = strip.action_slot
    assert state.action is action
    start, end = action.frame_range
    rest = sample(scene, head, start)
    pose = sample(scene, head, (start+end)/2)
    returned = sample(scene, head, end)
    tree = KDTree(len(rest))
    for index, position in enumerate(rest):
        tree.insert(position, index)
    tree.balance()
    mapping = []
    max_error = 0.0
    for x, y, z in layout:
        _, index, error = tree.find(Vector((x, -z, y)))
        if error >= 1e-4:
            raise ValueError(f"Authored head vertex differs by {error} m")
        max_error = max(max_error, error)
        mapping.append(index)
    output.mkdir()
    for name, surface in (("rest", rest), ("pose", pose), ("returned", returned)):
        packed = b"".join(struct.pack("<3f", surface[i].x, surface[i].z, -surface[i].y) for i in mapping)
        (output / f"head-{name}.f32").write_bytes(packed)
    print(json.dumps({"head_layout_vertices":len(layout), "max_bind_error_m":max_error, "frame_range":[start, end]}))


source, output = (Path(raw).resolve() for raw in sys.argv[sys.argv.index("--")+1:])
run(source, output)
