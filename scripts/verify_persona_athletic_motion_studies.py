"""Verify athletic catalog pose studies in Blender while checking exact source preservation."""

import argparse
import json
import math
from pathlib import Path
import sys

import bpy

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cook_persona_athletic_motion_studies import BODY_IDS, REACH, SQUAT
from cook_persona_mhr_motion_studies import FPS
from verify_persona_mhr_motion_studies import choose_clip, longest_displacement, point, set_frame, verify_payload
from verify_persona_mhr_studio_shorts import evaluated


def verify(profile, source, derivative):
    clip = SQUAT if profile == "lean" else REACH
    sha256 = verify_payload(source, derivative, (clip,))
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.fps = FPS
    bpy.ops.import_scene.gltf(filepath=str(derivative))
    armature, = [obj for obj in scene.objects if obj.type == "ARMATURE"]
    eyes = [bpy.data.objects[name] for name in ("Right Eye", "Left Eye")]
    body, = [obj for obj in scene.objects if obj.type == "MESH" and obj.name == BODY_IDS[profile]]
    assert len(armature.data.bones) == 23
    for obj in (body, *eyes):
        assert any(mod.type == "ARMATURE" and mod.object == armature for mod in obj.modifiers)
    start, end = choose_clip(armature, clip)
    assert 59 <= end - start <= 61
    set_frame(scene, start)
    rest = evaluated(body)
    eye_rest = [evaluated(eye) for eye in eyes]
    floor = min(vertex.z for vertex in rest)
    height = max(vertex.z for vertex in rest) - floor
    soles = [i for i, vertex in enumerate(rest) if vertex.z - floor < height * 0.021]
    assert any(rest[i].x < 0 for i in soles) and any(rest[i].x > 0 for i in soles)
    ankles = {name: point(armature, name) for name in ("foot_l", "foot_r")}
    pelvis = point(armature, "pelvis")
    wrist = point(armature, "hand_r")
    neutral_head = point(armature, "head")
    max_drop, max_knee, max_wrist, max_up, max_sole, max_ankle, max_below = (0.0,) * 7
    max_stretch = 0.0
    edges = [(i, j, (rest[i] - rest[j]).length) for i, j in
             (edge.vertices[:] for edge in body.data.edges)]
    edges = [(i, j, length) for i, j, length in edges if length > height * 0.003]
    samples = round((end - start) * 2) + 1
    for sample in range(samples):
        set_frame(scene, start + (end - start) * sample / (samples - 1))
        posed = evaluated(body)
        assert all(math.isfinite(coordinate) for vertex in posed for coordinate in vertex)
        max_stretch = max(max_stretch, max((posed[i] - posed[j]).length / length for i, j, length in edges))
        max_drop = max(max_drop, pelvis.z - point(armature, "pelvis").z)
        right = point(armature, "hand_r")
        max_wrist = max(max_wrist, (right - wrist).length)
        max_up = max(max_up, right.z - wrist.z)
        max_sole = max(max_sole, max((posed[i] - rest[i]).length for i in soles))
        max_below = max(max_below, floor - min(posed[i].z for i in soles))
        max_ankle = max(max_ankle, max((point(armature, name) - anchor).length for name, anchor in ankles.items()))
        for side in ("l", "r"):
            thigh, calf, foot = (point(armature, f"{joint}_{side}") for joint in ("thigh", "calf", "foot"))
            max_knee = max(max_knee, math.degrees((calf - thigh).angle(foot - calf)))
    return_body = longest_displacement(rest, evaluated(body))
    return_eyes = max(longest_displacement(original, evaluated(eye)) for original, eye in zip(eye_rest, eyes))
    set_frame(scene, (start + end) / 2)
    head_peak = (point(armature, "head") - neutral_head).length
    gaze = {}
    for eye in eyes:
        original = evaluated(eye)
        keys = eye.data.shape_keys.key_blocks
        for label in ("Gaze left", "Gaze right", "Gaze up", "Gaze down"):
            key = keys[label]
            key.value = 0.7
            bpy.context.view_layer.update()
            gaze[f"{eye.name} / {label}"] = longest_displacement(original, evaluated(eye))
            key.value = 0.0
    receipt = {
        "profile": profile, "clip": clip, "source_sha256": sha256,
        "sampled_poses": samples, "source_height_units": height, "source_floor_units": floor,
        "pelvis_drop_units": max_drop, "knee_flex_degrees": max_knee,
        "right_wrist_excursion_units": max_wrist, "right_wrist_rise_units": max_up,
        "maximum_ankle_drift_units": max_ankle, "maximum_sole_drift_units": max_sole,
        "maximum_below_rest_floor_units": max_below,
        "maximum_edge_stretch_factor_for_edges_longer_than_0_3_percent_of_height": max_stretch,
        "head_follow_through_units_at_peak": head_peak,
        "returned_body_drift_units": return_body, "returned_eye_drift_units": return_eyes,
        "gaze_displacement_units_at_peak": gaze,
        "outfit_geometry": "Baked into the exact original skinned body primitive. Separate garment clearance requires a garment mesh.",
    }
    print(json.dumps(receipt, indent=2), flush=True)
    if profile == "lean":
        assert max_drop > 0.01 * height and max_knee > 25.0
    else:
        assert max_wrist > 0.25 * height and max_up > 0.15 * height
    assert max_ankle < 0.002 * height and max_below < 0.004 * height
    assert max_sole < 0.009 * height
    assert max_stretch < 2.0 and return_body < 1e-5 and return_eyes < 1e-5
    assert min(gaze.values()) > 0.0002


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", choices=BODY_IDS)
    parser.add_argument("source", type=Path)
    parser.add_argument("derivative", type=Path)
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:])
    verify(args.profile, args.source, args.derivative)
