"""Export a full-body Momentum Human Rig v1.2.2 starter using Blender."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import zipfile

import bpy
from mathutils import Quaternion, Vector
from mathutils.kdtree import KDTree


ARCHIVE_SHA256 = "e4f4f205cd87c0fa106577ba1de4fc763e4eb197c924461d2ef7e6944e9d6b94"
RELEASE = "https://github.com/facebookresearch/MHR/releases/tag/v1.2.2"
EXPRESSION_NAMES = {
    49: "Cheek raise left",
    50: "Cheek raise right",
    57: "Blink left",
    58: "Blink right",
    69: "Jaw drop",
    77: "Smile left",
    78: "Smile right",
}
POSE_NAME = "Forearm flex"


def import_character(path):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    if path.suffix == ".fbx":
        bpy.ops.import_scene.fbx(filepath=str(path))
    else:
        bpy.ops.import_scene.gltf(filepath=str(path))
    mesh, = [
        obj for obj in bpy.context.scene.objects
        if obj.type == "MESH" and any(modifier.type == "ARMATURE" for modifier in obj.modifiers)
    ]
    armature, = [obj for obj in bpy.context.scene.objects if obj.type == "ARMATURE"]
    bpy.context.view_layer.update()
    mesh.data.calc_loop_triangles()
    return mesh, armature


def control_name(index):
    if index < 20:
        return f"Body - MHR body {index + 1:02}"
    if index < 40:
        return f"Face - MHR head {index - 19:02}"
    if index < 45:
        return f"Body - MHR hand {index - 39:02}"
    return f"Face - {EXPRESSION_NAMES.get(index, f'MHR expression {index - 44:02}')}"


def positions(mesh, evaluated=False):
    if evaluated:
        mesh = mesh.evaluated_get(bpy.context.evaluated_depsgraph_get())
    return [mesh.matrix_world @ v.co for v in mesh.data.vertices]


def weights(mesh):
    return [
        {mesh.vertex_groups[g.group].name: g.weight for g in v.groups if g.weight > 0.0}
        for v in mesh.data.vertices
    ]


def pose(armature):
    scene = bpy.context.scene
    scene.render.fps = 24
    scene.frame_start = 1
    scene.frame_end = 49
    forearm = armature.pose.bones["l_lowarm"]
    wrist = armature.pose.bones["l_wrist"]
    facing = (armature.matrix_world.to_3x3() @ (wrist.head - forearm.head)).normalized()
    target = Vector((0.45, -0.55, 0.7)).normalized()
    bind = (armature.matrix_world @ forearm.matrix).to_quaternion()
    forearm.rotation_mode = "QUATERNION"
    flex = bind.inverted() @ facing.rotation_difference(target) @ bind
    for frame, rotation in [(1, Quaternion()), (25, flex), (49, Quaternion())]:
        forearm.rotation_quaternion = rotation
        forearm.keyframe_insert(data_path="rotation_quaternion", frame=frame)
    armature.animation_data.action.name = POSE_NAME
    scene.frame_set(1)


def sample_frame(scene, mesh, frame):
    scene.frame_set(frame)
    bpy.context.view_layer.update()
    return positions(mesh, evaluated=True)


def nearest(points):
    tree = KDTree(len(points))
    for index, point in enumerate(points):
        tree.insert(point, index)
    tree.balance()
    return tree


def compare(source_points, observed_points, tolerance=0.00002):
    tree = nearest(source_points)
    match = [tree.find(point) for point in observed_points]
    maximum = max(distance for _, _, distance in match)
    assert maximum < tolerance, f"Surface differs by {maximum:.6f} m"
    return maximum, [index for _, index, _ in match]


def save_starter(source, output):
    mesh, armature = import_character(source)
    keys = mesh.data.shape_keys.key_blocks
    assert (len(mesh.data.vertices), len(mesh.data.loop_triangles), len(armature.data.bones)) == (
        18439, 36874, 126,
    )
    assert [key.name for key in keys][1:] == [f"shape_{index}" for index in range(117)]
    source_points = positions(mesh)
    source_weights = weights(mesh)
    source_joints = {bone.name for bone in armature.data.bones}
    assert all(1 <= len(groups) <= 4 and abs(sum(groups.values()) - 1.0) < 1e-5
               for groups in source_weights)
    for index, key in enumerate(list(keys)[1:]):
        key.name = control_name(index)
        key.slider_min = -1.0
        key.slider_max = 1.0
        key.value = 0.0
    material = bpy.data.materials.new("Study clay")
    material.use_nodes = True
    surface = material.node_tree.nodes.get("Principled BSDF")
    surface.inputs["Base Color"].default_value = (0.52, 0.33, 0.27, 1.0)
    surface.inputs["Roughness"].default_value = 0.74
    mesh.data.materials.append(material)
    mesh.name = "MHR full-body LOD 1"
    mesh["persona_source"] = RELEASE
    mesh["persona_mhr_shape_order"] = [control_name(index) for index in range(117)]
    mesh["persona_mhr_pose_correctives"] = False
    pose(armature)
    scene = bpy.context.scene
    rest = sample_frame(scene, mesh, 1)
    posed = sample_frame(scene, mesh, 25)
    assert max((a - b).length for a, b in zip(rest, source_points)) < 0.00002
    compare(rest, sample_frame(scene, mesh, 49))
    pose_motion = [(a - b).length for a, b in zip(rest, posed)]
    assert max(pose_motion) > 0.07
    assert max(motion for point, motion in zip(rest, pose_motion) if point.z < 0.25) < 0.00002
    scene.frame_set(1)
    for obj in bpy.context.selected_objects:
        obj.select_set(False)
    mesh.select_set(True)
    armature.select_set(True)
    bpy.context.view_layer.objects.active = mesh
    glb = output / "MHR Full Body Starter.glb"
    bpy.ops.export_scene.gltf(
        filepath=str(glb), export_format="GLB", use_selection=True,
        export_animations=True, export_animation_mode="ACTIONS",
        export_morph=True, export_morph_normal=False, export_morph_tangent=False,
        export_try_sparse_sk=True, export_extras=True,
    )
    exported, exported_armature = import_character(glb)
    assert {bone.name for bone in exported_armature.data.bones} == source_joints
    assert len(exported.data.loop_triangles) == 36874
    assert bool(exported.data.uv_layers)
    assert [key.name for key in exported.data.shape_keys.key_blocks][1:] == [
        control_name(index) for index in range(117)
    ]
    assert all(abs(key.value) < 1e-7 for key in list(exported.data.shape_keys.key_blocks)[1:])
    neutral_error, source_indices = compare(source_points, positions(exported))
    for index, observed_weights in zip(source_indices, weights(exported)):
        expected_weights = source_weights[index]
        assert observed_weights.keys() == expected_weights.keys()
        assert all(abs(weight - expected_weights[joint]) < 1e-5
                   for joint, weight in observed_weights.items())
    scene = bpy.context.scene
    action = exported_armature.animation_data.action
    if action is None:
        track, = exported_armature.animation_data.nla_tracks
        strip, = track.strips
        start, end = strip.frame_start, strip.frame_end
    else:
        start, end = action.frame_range
    assert end > start
    # Blender may round the source sample times by a frame on import.
    start_frame = int(round(start))
    half_frame = int(round((start + end) * 0.5))
    end_frame = int(round(end))
    compare(rest, sample_frame(scene, exported, start_frame))
    pose_error, _ = compare(posed, sample_frame(scene, exported, half_frame), tolerance=0.002)
    compare(rest, sample_frame(scene, exported, end_frame))
    roundtrip_rest = sample_frame(scene, exported, start_frame)
    morph_checks = {}
    for control in (control_name(0), "Face - Blink left", "Face - Jaw drop"):
        key = exported.data.shape_keys.key_blocks[control]
        key.value = 1.0
        bpy.context.view_layer.update()
        deltas = [(a - b).length for a, b in zip(roundtrip_rest, positions(exported, evaluated=True))]
        morph_checks[control] = max(deltas)
        assert max(deltas) > 0.001, (control, max(deltas))
        key.value = 0.0
    return {
        "source": RELEASE,
        "source_archive_sha256": ARCHIVE_SHA256,
        "source_vertices": len(source_points),
        "export_vertices_after_uv_split": len(exported.data.vertices),
        "triangles": len(exported.data.loop_triangles),
        "joints": len(source_joints),
        "body_identity_controls": 20,
        "head_identity_controls": 20,
        "hand_identity_controls": 5,
        "expression_controls": 72,
        "neutral_max_error_metres": neutral_error,
        "pose_max_error_metres": pose_error,
        "pose_vertex_max_displacement_metres": max(pose_motion),
        "morph_max_displacements_metres": morph_checks,
        "pose_correctives": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release_zip", type=Path)
    parser.add_argument("new_output_folder", type=Path)
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:])
    with args.release_zip.open("rb") as archive:
        if hashlib.file_digest(archive, "sha256").hexdigest() != ARCHIVE_SHA256:
            raise ValueError("Expected the original MHR v1.2.2 assets.zip.")
    output = args.new_output_folder.resolve()
    output.mkdir()
    try:
        with zipfile.ZipFile(args.release_zip) as archive:
            with archive.open("assets/lod1.fbx") as asset, (output / "lod1.fbx").open("xb") as copy:
                shutil.copyfileobj(asset, copy)
            (output / "LICENSE-MHR.txt").write_bytes(archive.read("assets/LICENSE.txt"))
        source = output / "lod1.fbx"
        receipt = save_starter(source, output)
        source.unlink()
        (output / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    except Exception:
        shutil.rmtree(output)
        raise
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
