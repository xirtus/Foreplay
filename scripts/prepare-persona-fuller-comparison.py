#!/usr/bin/env python3
# SPDX-License-Identifier: MPL-2.0
"""Check the two fuller cast sources and append a local comparative head-turn clip."""

import argparse
import hashlib
import json
from pathlib import Path
import runpy
import shutil
import subprocess
import zipfile

import numpy as np
from scipy.spatial.transform import Rotation


CAST = {
    "Old Fat Lady": ("oldfatlady", 1.63),
    "Fat Man": ("fatman", 1.78),
}
CLIP = "Fuller identity head turn"
HEAD_DEGREES = 12.0


def append_head_turn(character, append, encode):
    doc = character.document
    original = bytes(character.blob)
    assert not doc.get("animations") and len(doc["skins"]) == 1
    nodes = doc["nodes"]
    head, = (i for i, node in enumerate(nodes) if node.get("name") == "head")
    assert head in doc["skins"][0]["joints"]
    parents = {child: i for i, node in enumerate(nodes) for child in node.get("children", [])}
    hierarchy = []
    successor = head
    while successor in parents:
        successor = parents[successor]
        assert successor not in hierarchy
        hierarchy.append(successor)
    parent_world = Rotation.identity()
    for node in reversed(hierarchy):
        spec = nodes[node]
        assert "matrix" not in spec and np.max(np.abs(np.asarray(spec.get("scale", [1, 1, 1])) - 1)) < 1e-5
        parent_world = parent_world * Rotation.from_quat(spec.get("rotation", [0, 0, 0, 1]))
    neutral = Rotation.from_quat(nodes[head]["rotation"])
    yaw = Rotation.from_euler("y", HEAD_DEGREES, degrees=True)
    turned = parent_world.inv() * yaw * parent_world * neutral
    frames = np.vstack([neutral.as_quat(), turned.as_quat(), neutral.as_quat()])
    if np.dot(frames[0], frames[1]) < 0:
        frames[1] *= -1
    binary = bytearray(original)
    time = append(doc, binary, np.asarray([0, 1, 2]), "SCALAR", limits=True)
    rotation = append(doc, binary, frames, "VEC4")
    doc["animations"] = [{
        "name": CLIP,
        "samplers": [{"input": time, "output": rotation, "interpolation": "LINEAR"}],
        "channels": [{"sampler": 0, "target": {"node": head, "path": "rotation"}}],
    }]
    assert binary.startswith(original)
    return encode(doc, binary), frames.tolist()


def audit(raw, cast, height, pixels):
    original, native = raw.primitive(), cast.primitive()
    positions = raw.read(original["attributes"]["POSITION"])
    baked = cast.read(native["attributes"]["POSITION"])
    for attribute in ("POSITION", "NORMAL", "TEXCOORD_0", "JOINTS_0", "WEIGHTS_0"):
        current = cast.read(native["attributes"][attribute])
        assert np.array_equal(raw.read(original["attributes"][attribute]), current[:len(positions)])
    before = set(map(tuple, raw.read(original["indices"]).reshape(-1, 3)))
    after = set(map(tuple, cast.read(native["indices"]).reshape(-1, 3)))
    removed, new = before - after, after - before
    edited = np.asarray(list(removed))
    replaced = np.asarray(list(new))
    changed_height = min(float(positions[edited, 1].min()), float(baked[replaced, 1].min()))
    assert changed_height > 0.88
    assert bytes(cast.blob).startswith(raw.blob)
    before_maps, after_maps = raw.skin_maps(), cast.skin_maps()
    maps = {}
    for role, payload in before_maps.items():
        a, b = pixels(payload), pixels(after_maps[role])
        maps[role] = {
            "encoded_bytes_match": payload == after_maps[role],
            "original_size": list(a.shape[1::-1]),
            "cast_size": list(b.shape[1::-1]),
            "changed_pixels_at_same_resolution": int(np.any(a != b, axis=2).sum()) if a.shape == b.shape else None,
        }
    cast_doc = cast.document
    skin = cast_doc["skins"][0]
    assert len(raw.document["skins"][0]["joints"]) == 87
    assert skin["joints"][:87] == raw.document["skins"][0]["joints"]
    joint_fields = ("name", "matrix", "translation", "rotation", "scale")
    for index in skin["joints"][:87]:
        source, adapted = raw.document["nodes"][index], cast_doc["nodes"][index]
        assert all(source.get(field) == adapted.get(field) for field in joint_fields)
    old_binds = raw.document["skins"][0]["inverseBindMatrices"]
    new_binds = skin["inverseBindMatrices"]
    assert np.array_equal(raw.read(old_binds), cast.read(new_binds)[:87])
    return {
        "source_original_vertices": len(positions),
        "active_cast_body_vertices": len(baked),
        "original_triangle_count": len(before),
        "active_cast_body_triangles": len(after),
        "exact_original_triangle_count": len(before & after),
        "removed_eye_region_triangles": len(removed),
        "added_eye_region_triangles": len(new),
        "minimum_edited_surface_y_original_units": changed_height,
        "original_binary_prefix_bytes": len(raw.blob),
        "original_skin_joints": 87,
        "cast_skin_joints": len(skin["joints"]),
        "source_mesh_assignment": {"material": native["material"], "body_primitives": 1},
        "maps": maps,
        "height": height,
        "camera": {"target": [0.0, 0.89, 0.0], "fov": 35.0, "distance": 3.20},
    }


def check_pose(glb, frames, height):
    doc = glb.document
    nodes = doc["nodes"]
    head, = (i for i, node in enumerate(nodes) if node.get("name") == "head")
    parents = {child: i for i, node in enumerate(nodes) for child in node.get("children", [])}
    skin = doc["skins"][0]
    binds = glb.read(skin["inverseBindMatrices"]).reshape(-1, 4, 4).transpose(0, 2, 1)
    primitives = [primitive for mesh in doc["meshes"] for primitive in mesh["primitives"]]
    attributes = [primitive["attributes"] for primitive in primitives]
    points = [glb.read(mesh["POSITION"]).astype("f8") for mesh in attributes]
    scaling = height / float(np.ptp(points[0][:, 1]))

    def world(rotation):
        locals = []
        for index, node in enumerate(nodes):
            if "matrix" in node:
                local = np.asarray(node["matrix"]).reshape(4, 4).T
            else:
                local = np.eye(4)
                local[:3, :3] = Rotation.from_quat(
                    rotation if index == head else node.get("rotation", [0, 0, 0, 1])
                ).as_matrix() * node.get("scale", [1, 1, 1])
                local[:3, 3] = node.get("translation", [0, 0, 0])
            locals.append(local)
        matrices = {}

        def resolve(index):
            if index not in matrices:
                parent = parents.get(index)
                matrices[index] = locals[index] if parent is None else resolve(parent) @ locals[index]
            return matrices[index]

        return np.array([resolve(index) for index in skin["joints"]])

    def deform(rotation):
        palette = world(rotation) @ binds
        for mesh, vertices in zip(attributes, points, strict=True):
            joints = glb.read(mesh["JOINTS_0"])
            weights = glb.read(mesh["WEIGHTS_0"]).astype("f8")
            weights /= weights.sum(axis=1, keepdims=True)
            vertex_palette = np.einsum("ij,ijkm->ikm", weights, palette[joints])
            yield np.einsum("ijk,ik->ij", vertex_palette[:, :3, :3], vertices) + vertex_palette[:, :3, 3]

    rest, posed, returned = [list(deform(frame)) for frame in frames]
    receipt = []
    for a, b, c in zip(rest, posed, returned, strict=True):
        movement = np.linalg.norm(b - a, axis=1) * scaling * 1000
        back = np.linalg.norm(c - a, axis=1) * scaling * 1000
        lower = a[:, 1] < 0.65
        assert movement.max() > 5 and movement.max() < 100
        assert not lower.any() or movement[lower].max() < 0.002
        assert back.max() < 0.002
        receipt.append({
            "vertices": len(a), "maximum_motion_mm": float(movement.max()),
            "lower_body_motion_mm": float(movement[lower].max()) if lower.any() else None,
            "return_drift_mm": float(back.max()),
        })
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("persona", type=Path)
    parser.add_argument("humanoit_tool", type=Path)
    parser.add_argument("character_tool", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    skin = runpy.run_path(Path(__file__).with_name("audit-persona-cast-skin.py"))
    bake = runpy.run_path(Path(__file__).with_name("bake-persona-dimensional-body.py"))
    args.output.mkdir()
    for label, (stem, height) in CAST.items():
        root = args.output / label
        root.mkdir()
        source_archive = args.persona / "humanoit/Tripo-Body-Studies/Fuller-Cast" / f"{label}.humanoit"
        source_cast = args.persona / "Persona-Tripo-Cast" / f"{label} - Humanoit skin and eyes.glb"
        original = root / "Original handoff"
        subprocess.run([
            str(args.humanoit_tool.resolve()), "publish", str(source_archive),
            str(source_cast), str(original), "--neutral-export",
        ], check=True)
        cast = skin["Glb"](original / "Character.glb")
        raw = skin["Glb"](args.persona / "tribo" / f"{stem}.glb")
        assert cast.data == source_cast.read_bytes()
        report = audit(raw, cast, height, skin["pixels"])
        pose, frames = append_head_turn(cast, bake["append_accessor"], bake["encode_glb"])
        project_source = original / "Source.humanoit"
        assert project_source.read_bytes() == source_archive.read_bytes()
        with zipfile.ZipFile(project_source) as archive:
            project = json.loads(archive.read("project.json"))
        shutil.copyfile(project_source, root / "Source.humanoit")
        variant = root / "Head turn.glb"
        variant.write_bytes(pose)
        subprocess.run([
            str(args.character_tool.resolve()), "create-character", str(root / "Character.persona.json"),
            str(variant.resolve()), "humanoit", f"{label} head-turn study",
        ], check=True)
        (root / "Scene.fscn").write_text(
            f'[foreplay_scene name="{label} contrast" format=1]\n\n'
            f'[node id="1:1" name="{label}" type="MeshInstance3D" groups=["persona"]]\n'
            'persona_document = "Character.persona.json"\n'
            'persona_document_revision = 0\n'
            f'persona_clip = "{CLIP}"\n'
            'persona_clip_loop = false\n'
            f'position = Vec3(0, {height * 0.5}, 0)\n'
            f'scale = Vec3({height}, {height}, {height})\n'
        )
        report["local_head_quaternions"] = frames
        report["head_yaw_degrees"] = HEAD_DEGREES
        report["checked_pose_geometry"] = check_pose(skin["Glb"](variant), frames, height)
        report["input_sha256"] = {
            "platform_glb": hashlib.sha256(cast.data).hexdigest(),
            "raw_glb": hashlib.sha256(raw.data).hexdigest(),
            "original_recipe": hashlib.sha256(project_source.read_bytes()).hexdigest(),
            "posed_glb": hashlib.sha256(pose).hexdigest(),
        }
        report["authored_recipe_fields"] = {
            "pose": project["pose"], "angles": project["angles"], "body_detail": project["detail"],
            "face_values": project["head"]["values"], "expression": project["head"]["expression"],
            "raw_expression": project["head"]["rawExpression"],
            "attachments": sorted(project["attachments"]),
            "wardrobe": project.get("wardrobe"),
            "look": {key: project["look"].get(key) for key in ("outer", "bottom", "clothing", "hair", "skinLibrary")},
        }
        (root / "Source receipt.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
