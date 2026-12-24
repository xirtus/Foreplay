"""Check exact GLB preservation and evaluated squat/reach motion in Blender."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

import bpy
from mathutils.bvhtree import BVHTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cook_persona_mhr_motion_studies import FPS, REACH, SQUAT
from cook_persona_mhr_studio_shorts import glb_read
from verify_persona_mhr_studio_shorts import evaluated


def verify_payload(source, output, added_clips=(SQUAT, REACH)):
    original, original_bin = glb_read(source)
    result, result_bin = glb_read(output)
    assert result_bin[:len(original_bin)] == original_bin
    assert set(original) == set(result)
    for key, value in original.items():
        if key in ("accessors", "bufferViews", "animations"):
            assert result[key][:len(value)] == value, key
        elif key == "buffers":
            assert result[key] == [{"byteLength": len(result_bin)}]
        else:
            assert result[key] == value, key
    assert tuple(clip["name"] for clip in result["animations"][len(original["animations"]):]) == added_clips
    return hashlib.sha256(source.read_bytes()).hexdigest()


def choose_clip(armature, name):
    data = armature.animation_data
    for track in data.nla_tracks:
        for strip in track.strips:
            if strip.action.name == name or track.name == name:
                action, slot = strip.action, strip.action_slot
                for layer in data.nla_tracks:
                    layer.mute = True
                data.action = action
                data.action_slot = slot
                return tuple(action.frame_range)
    action = bpy.data.actions.get(name)
    if action is None:
        raise ValueError(f"Imported armature has no {name} action.")
    for track in data.nla_tracks:
        track.mute = True
    data.action = action
    data.action_slot = action.slots[0]
    return tuple(action.frame_range)


def set_frame(scene, frame):
    whole = math.floor(frame)
    scene.frame_set(whole, subframe=frame - whole)
    bpy.context.view_layer.update()


def point(armature, name):
    return armature.matrix_world @ armature.pose.bones[name].head


def longest_displacement(a, b):
    return max((p - q).length for p, q in zip(a, b))


def sample_motion(scene, start, stop, body, garment, armature, posed_name):
    set_frame(scene, start)
    rest = evaluated(body)
    garment_rest = evaluated(garment)
    bone_names = ("root", "l_foot", "r_foot", "l_lowleg", "r_lowleg", "r_wrist", "l_wrist", "r_uparm")
    rest_points = {name: point(armature, name) for name in bone_names}
    from_ground = min(v.z for v in rest)
    soles = [i for i, vertex in enumerate(rest) if vertex.z < from_ground + 0.018]
    assert soles and any(rest[i].x < 0.0 for i in soles) and any(rest[i].x > 0.0 for i in soles)
    wrist_region = [i for i, vertex in enumerate(rest) if (vertex - rest_points["r_wrist"]).length < 0.12]
    faces = [polygon.vertices[:] for polygon in body.data.polygons]

    results = {
        "sampled_poses": 0, "minimum_shorts_clearance_metres": float("inf"),
        "samples_with_penetrating_shorts": 0, "maximum_penetrating_shorts_vertices": 0,
        "maximum_ankle_drift_metres": 0.0,
        "maximum_sole_drift_metres": 0.0, "maximum_below_rest_floor_metres": 0.0,
        "maximum_root_drop_metres": 0.0, "maximum_knee_bend_degrees": 0.0,
        "maximum_right_wrist_excursion_metres": 0.0, "maximum_right_wrist_rise_metres": 0.0,
        "maximum_forearm_vertex_change_metres": 0.0, "maximum_shorts_motion_metres": 0.0,
    }
    frame_count = round(stop - start)
    for step in range(frame_count * 2 + 1):
        set_frame(scene, start + step / 2)
        positions = evaluated(body)
        cloth = evaluated(garment)
        surface = BVHTree.FromPolygons(positions, faces)
        distances = [
            (vertex - nearest).dot(normal)
            for vertex in cloth
            for nearest, normal, _, _ in [surface.find_nearest(vertex)]
        ]
        penetrating = sum(distance < -0.0005 for distance in distances)
        pairs = {name: point(armature, name) for name in bone_names}
        results["sampled_poses"] += 1
        results["minimum_shorts_clearance_metres"] = min(results["minimum_shorts_clearance_metres"], min(distances))
        results["samples_with_penetrating_shorts"] += bool(penetrating)
        results["maximum_penetrating_shorts_vertices"] = max(results["maximum_penetrating_shorts_vertices"], penetrating)
        results["maximum_ankle_drift_metres"] = max(
            results["maximum_ankle_drift_metres"],
            max((pairs[name] - rest_points[name]).length for name in ("l_foot", "r_foot")),
        )
        results["maximum_sole_drift_metres"] = max(
            results["maximum_sole_drift_metres"],
            max((positions[i] - rest[i]).length for i in soles),
        )
        results["maximum_below_rest_floor_metres"] = max(
            results["maximum_below_rest_floor_metres"], from_ground - min(positions[i].z for i in soles),
        )
        results["maximum_root_drop_metres"] = max(
            results["maximum_root_drop_metres"], rest_points["root"].z - pairs["root"].z,
        )
        for side in ("l", "r"):
            thigh = point(armature, f"{side}_upleg")
            knee = pairs[f"{side}_lowleg"]
            ankle = pairs[f"{side}_foot"]
            bend = math.degrees((knee - thigh).angle(ankle - knee))
            results["maximum_knee_bend_degrees"] = max(results["maximum_knee_bend_degrees"], bend)
        results["maximum_right_wrist_excursion_metres"] = max(
            results["maximum_right_wrist_excursion_metres"],
            (pairs["r_wrist"] - rest_points["r_wrist"]).length,
        )
        results["maximum_right_wrist_rise_metres"] = max(
            results["maximum_right_wrist_rise_metres"], pairs["r_wrist"].z - rest_points["r_wrist"].z,
        )
        if posed_name == REACH:
            results["maximum_forearm_vertex_change_metres"] = max(
                results["maximum_forearm_vertex_change_metres"],
                max((positions[i] - rest[i]).length for i in wrist_region),
            )
        results["maximum_shorts_motion_metres"] = max(
            results["maximum_shorts_motion_metres"], longest_displacement(garment_rest, cloth),
        )
    set_frame(scene, stop)
    results["return_body_drift_metres"] = longest_displacement(rest, evaluated(body))
    results["return_shorts_drift_metres"] = longest_displacement(garment_rest, evaluated(garment))
    return results


def verify(source, derivative):
    sha256 = verify_payload(source, derivative)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.fps = FPS
    bpy.ops.import_scene.gltf(filepath=str(derivative))
    body = bpy.data.objects["MHR full-body LOD 1"]
    garment = bpy.data.objects["Original studio training shorts"]
    armature, = [obj for obj in bpy.context.scene.objects if obj.type == "ARMATURE"]
    assert len(armature.data.bones) == 126
    assert len(body.data.shape_keys.key_blocks) == 118
    for model in (body, garment):
        assert any(mod.type == "ARMATURE" and mod.object == armature for mod in model.modifiers)

    reports = {}
    for clip in (SQUAT, REACH):
        start, stop = choose_clip(armature, clip)
        assert 59 <= stop - start <= 61, (clip, start, stop)
        reports[clip] = sample_motion(scene, start, stop, body, garment, armature, clip)
    set_frame(scene, (start + stop) * 0.5)
    posed = evaluated(body)
    face = {}
    for name in ("Face - Blink left", "Face - Blink right", "Face - Jaw drop"):
        key = body.data.shape_keys.key_blocks[name]
        key.value = 1.0
        bpy.context.view_layer.update()
        face[name] = longest_displacement(posed, evaluated(body))
        key.value = 0.0
    print(json.dumps({"source_sha256": sha256, "reports": reports,
                      "face_controls_during_reach_metres": face}, indent=2))

    squat, reach = reports[SQUAT], reports[REACH]
    assert squat["maximum_root_drop_metres"] > 0.08
    assert squat["maximum_knee_bend_degrees"] > 35.0
    assert squat["maximum_shorts_motion_metres"] > 0.04
    assert reach["maximum_right_wrist_excursion_metres"] > 0.3
    assert reach["maximum_right_wrist_rise_metres"] > 0.18
    assert reach["maximum_forearm_vertex_change_metres"] > 0.2
    assert all(value > 0.001 for value in face.values())
    for report in reports.values():
        assert report["maximum_ankle_drift_metres"] < 0.0005, report
        assert report["maximum_sole_drift_metres"] < 0.003, report
        assert report["maximum_below_rest_floor_metres"] < 0.003, report
        assert report["return_body_drift_metres"] < 0.00002, report
        assert report["return_shorts_drift_metres"] < 0.00002, report
        assert report["maximum_penetrating_shorts_vertices"] == 0, report
        assert report["minimum_shorts_clearance_metres"] > 0.0, report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("derivative", type=Path)
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:])
    verify(args.source, args.derivative)
