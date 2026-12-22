"""Verify the original GLB payload and actual Blender skinning of the studio shorts."""

import argparse
import json
from pathlib import Path
import sys

import bpy
from mathutils import Quaternion
from mathutils.bvhtree import BVHTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cook_persona_mhr_studio_shorts import glb_read


def evaluated(obj):
    obj = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    return [obj.matrix_world @ vertex.co for vertex in obj.data.vertices]


def fit(body, garment):
    bpy.context.view_layer.update()
    torso, cloth = evaluated(body), evaluated(garment)
    tree = BVHTree.FromPolygons(torso, [polygon.vertices[:] for polygon in body.data.polygons])
    nearest = [tree.find_nearest(vertex) for vertex in cloth]
    signed = [
        (vertex - point).dot(normal)
        for vertex, (point, normal, _, _) in zip(cloth, nearest)
    ]
    return cloth, {
        "clearance_min_metres": min(signed),
        "median_clearance_metres": sorted(signed)[len(signed) // 2],
        "vertices_below_body_surface": sum(distance < -0.0005 for distance in signed),
    }


def verify(source, derivative):
    before, before_bin = glb_read(source)
    after, after_bin = glb_read(derivative)
    assert after_bin[:len(before_bin)] == before_bin, "The original BIN changed."
    for key in ("animations", "skins", "scenes"):
        assert before[key] == after[key], key
    for key in ("accessors", "bufferViews", "meshes", "materials"):
        assert before[key] == after[key][:len(before[key])], key
    for original, derived in zip(before["nodes"], after["nodes"]):
        if original["name"] == "body_world":
            derived = dict(derived, children=derived["children"][:-1])
        assert original == derived, original["name"]
    assert after["nodes"][-1]["skin"] == before["nodes"][-2]["skin"]

    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(derivative))
    garment, = [obj for obj in bpy.context.scene.objects if obj.name == "Original studio training shorts"]
    body, = [obj for obj in bpy.context.scene.objects if obj.name == "MHR full-body LOD 1"]
    armature, = [obj for obj in bpy.context.scene.objects if obj.type == "ARMATURE"]
    for obj in (body, garment):
        assert any(modifier.type == "ARMATURE" and modifier.object == armature for modifier in obj.modifiers)
    assert all(abs(sum(group.weight for group in vertex.groups) - 1) <= 1e-5
               for vertex in garment.data.vertices)

    scene = bpy.context.scene
    scene.frame_set(1)
    rest, rest_fit = fit(body, garment)
    # Exercise the supplied arm clip before testing a new non-destructive hinge pose.
    scene.frame_set(25)
    _, forearm_fit = fit(body, garment)
    scene.frame_set(1)
    thigh = armature.pose.bones["l_upleg"]
    thigh.rotation_mode = "QUATERNION"
    thigh.rotation_quaternion = Quaternion((0, 0, 1), 0.25)
    posed, pose_fit = fit(body, garment)
    thigh.rotation_quaternion = Quaternion()
    returned, return_fit = fit(body, garment)
    for obj in (body, garment):
        key = obj.data.shape_keys.key_blocks["Body - MHR body 01"]
        key.value = 0.8
    shaped, shape_fit = fit(body, garment)

    motion = max((original - changed).length for original, changed in zip(rest, posed))
    drift = max((original - reset).length for original, reset in zip(rest, returned))
    shape_motion = max((original - changed).length for original, changed in zip(rest, shaped))
    metrics = {
        "rest": rest_fit, "forearm_clip_peak": forearm_fit, "thigh_flex_radians": 0.25,
        "thigh_flex": pose_fit, "return_to_rest": return_fit,
        "maximum_garment_vertex_motion_metres": motion, "return_drift_metres": drift,
        "body_direction_01_at_0_8": shape_fit, "maximum_shape_motion_metres": shape_motion,
    }
    print(json.dumps(metrics, indent=2))
    assert motion > 0.01 and drift < 0.00001, "The garment did not follow and return from the thigh pose."
    assert shape_motion > 0.005, "The garment did not follow the body shape direction."
    for label in ("rest", "forearm_clip_peak", "thigh_flex", "return_to_rest", "body_direction_01_at_0_8"):
        assert not metrics[label]["vertices_below_body_surface"], f"Body intersection at {label}."


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("derivative", type=Path)
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:])
    verify(args.source, args.derivative)
