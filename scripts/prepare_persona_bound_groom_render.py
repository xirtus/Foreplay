#!/usr/bin/env python3
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""Prepare source-pinned Persona groom render inputs using Blender's glTF pose."""

import argparse
from contextlib import ExitStack
import hashlib
import json
import math
import mmap
from pathlib import Path
import struct
import sys

import bpy
from mathutils import Vector
from mathutils.kdtree import KDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from verify_persona_groom_attachment import read_attachment


def sha(data):
    return hashlib.sha256(data).hexdigest()


def unpack_glb(path):
    data = path.read_bytes()
    tag, version, size, json_size, chunk = struct.unpack_from("<4sIII4s", data)
    if (tag, version, size, chunk) != (b"glTF", 2, len(data), b"JSON"):
        raise ValueError("Expected the authored Tina GLB")
    root = json.loads(data[20:20 + json_size])
    binary = memoryview(data)[28 + json_size:]

    def view(index):
        spec = root["bufferViews"][index]
        return binary[spec.get("byteOffset", 0):][:spec["byteLength"]]

    def values(index, fmt, shape, kind):
        accessor = root["accessors"][index]
        if (accessor["type"], accessor["componentType"]) != (shape, kind):
            raise ValueError("Unsupported Persona DCC accessor")
        return view(accessor["bufferView"])[accessor.get("byteOffset", 0):][:accessor["count"] * struct.calcsize(fmt)]

    meshes = []
    for mesh in root["meshes"]:
        for primitive in mesh["primitives"]:
            name = primitive["extras"]["sourceMeshName"]
            attrs = primitive["attributes"]
            positions = list(struct.iter_unpack("<3f", values(attrs["POSITION"], "<3f", "VEC3", 5126)))
            uv = values(attrs["TEXCOORD_0"], "<2f", "VEC2", 5126)
            indices = values(primitive["indices"], "<I", "SCALAR", 5125)
            png = None
            if "material" in primitive:
                material = root["materials"][primitive["material"]]
                base = material.get("pbrMetallicRoughness", {}).get("baseColorTexture")
                if base:
                    img = root["images"][root["textures"][base["index"]]["source"]]
                    if img.get("mimeType") != "image/png":
                        raise ValueError("Expected an embedded source PNG")
                    png = view(img["bufferView"])
            meshes.append((mesh["name"], name, positions, uv, indices, png))
    return data, meshes


def snapshot(scene, obj, frame):
    whole = math.floor(frame)
    scene.frame_set(whole, subframe=frame-whole)
    evaluated = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    mesh = evaluated.to_mesh()
    try:
        return [evaluated.matrix_world @ vertex.co for vertex in mesh.vertices]
    finally:
        evaluated.to_mesh_clear()


def sample_surfaces(path, meshes, output):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(path))
    scene = bpy.context.scene
    armature, = [obj for obj in scene.objects if obj.type == "ARMATURE"]
    action, = [item for item in bpy.data.actions if "Persona neck check" in item.name]
    state = armature.animation_data
    for track in state.nla_tracks:
        track.mute = True
        for strip in track.strips:
            if strip.action is action:
                state.action = action
                state.action_slot = strip.action_slot
    if state.action is not action:
        raise ValueError("Cannot select the authored neck clip")
    start, end = action.frame_range
    snapshots = {}
    folders = []
    max_error = 0.0
    for obj_name, mesh_name, vertices, uv, indices, png in meshes:
        if obj_name not in snapshots:
            obj = bpy.data.objects[obj_name]
            rest = snapshot(scene, obj, start)
            tree = KDTree(len(rest))
            for i, point in enumerate(rest):
                tree.insert(point, i)
            tree.balance()
            snapshots[obj_name] = (
                tree, rest, snapshot(scene, obj, (start + end) / 2), snapshot(scene, obj, end),
            )
        tree, rest, peak, returned = snapshots[obj_name]
        if mesh_name == "body_lod0_mesh":
            # The neck clip targets only the head-side skin. Verify the
            # evaluated body stays still and keep the original GLB layout.
            if any((a-b).length > 1e-5 for a, b in zip(rest, peak, strict=True)):
                raise ValueError("The neck clip unexpectedly moved the body")
            folder = output / mesh_name
            folder.mkdir()
            folders.append(mesh_name)
            (folder / "uv.f32").write_bytes(uv)
            (folder / "indices.u32").write_bytes(indices)
            if png:
                (folder / "albedo.png").write_bytes(png)
            data = b"".join(struct.pack("<3f", *point) for point in vertices)
            for label in ("rest", "peak", "returned"):
                (folder / f"{label}.f32").write_bytes(data)
            continue
        matches = [tree.find(Vector((x, -z, y))) for x, y, z in vertices]
        max_error = max(max_error, max(item[2] for item in matches))
        if max_error >= 1e-4:
            raise ValueError(f"Authored posed mesh correspondence failed for {mesh_name}")
        folder = output / mesh_name
        folder.mkdir()
        folders.append(mesh_name)
        (folder / "uv.f32").write_bytes(uv)
        (folder / "indices.u32").write_bytes(indices)
        if png:
            (folder / "albedo.png").write_bytes(png)
        for name, pose in (("rest", rest), ("peak", peak), ("returned", returned)):
            with (folder / f"{name}.f32").open("xb") as f:
                for _, index, _ in matches:
                    point = pose[index]
                    f.write(struct.pack("<3f", point.x, point.z, -point.y))
    (output / "surfaces.txt").write_text("\n".join(folders) + "\n")
    return {"frame_range": [start, end], "max_position_mapping_error_m": max_error, "surfaces": folders}


def position(x, y, z):
    return -x * 0.01, z * 0.01, y * 0.01


def write_strands(mounts, source_binding, native_binding, source_glb, output, follower_budget):
    prefix = mounts / "persona-mc-tina-groom-cpp-strand"
    manifest = json.loads(Path(f"{prefix}-manifest.json").read_text())
    entry, = [item for item in manifest["grooms"] if "MessyWavy" in item["groom"]]
    attrs = json.loads((mounts / "persona-mc-tina-groom-attrs.json").read_text())
    data = []
    for kind, suffix in (("VERTEX_WIDTH", "vertex-width"), ("COLOR", "vertex-color")):
        raw = (mounts / f"persona-mc-tina-groom-attrs-messy-{suffix}-f32.bin").read_bytes()
        digest = next(item["sha256_uncompressed"] for item in attrs["binary_validation"] if item["kind"] == kind)
        if sha(raw) != digest:
            raise ValueError(f"Source attribute digest mismatch: {kind}")
        data.append(raw)
    widths, colors = data
    sidecar = native_binding.read_bytes()
    if sidecar[:8] != b"PGBIND01" or sidecar[8:40] != hashlib.sha256(source_glb).digest():
        raise ValueError("Wrong authored Tina GLB for the scalp binding")
    head_count, native_count = struct.unpack_from("<II", sidecar, 40)
    source = read_attachment(source_binding)
    if native_count != entry["strand_count"] or len(sidecar) != 48 + native_count * 36:
        raise ValueError("Scalp sidecar strand count differs from the source groom")
    roots = {}
    for key, group in source.items():
        for index, tri, _, x, y, z, _, _, _ in group.roots:
            if index in roots:
                raise ValueError("Duplicate source strand index in the transfer payload")
            roots[index] = (key, (x, y, z), group.bind_corners[tri])
    if len(roots) != native_count:
        raise ValueError("Groom transfer does not cover the selected full source")
    non_guide = native_count - entry["guide_strands"]
    if not 0 <= follower_budget <= non_guide:
        raise ValueError("Requested follower subset exceeds the source groom")
    chosen = {(2*i+1)*non_guide//(2*follower_budget) for i in range(follower_budget)}
    points = guides = followers = ordinal = 0
    cursor = entry["vertex_start_index"]
    with ExitStack() as stack:
        vf = stack.enter_context(Path(f"{prefix}-vertices.bin").open("rb"))
        mf = stack.enter_context(Path(f"{prefix}-meta.bin").open("rb"))
        vertices = stack.enter_context(mmap.mmap(vf.fileno(), 0, access=mmap.ACCESS_READ))
        metadata = stack.enter_context(mmap.mmap(mf.fileno(), 0, access=mmap.ACCESS_READ))
        for key, content in (("vertex_positions", vertices), ("strand_metadata", metadata)):
            if sha(content) != manifest[key]["sha256"]:
                raise ValueError(f"Source strand manifest digest mismatch: {key}")
        wire = stack.enter_context((output / "strands.bin").open("xb"))
        wire.write(b"PGDRAW01")
        wire.write(sidecar[8:40])
        wire.write(struct.pack("<II", entry["guide_strands"] + follower_budget, head_count))
        for index in range(native_count):
            count, guide, _ = struct.unpack_from("<iii", metadata, (entry["strand_start_index"] + index) * 12)
            if count < 2 or guide not in (0, 1):
                raise ValueError("Invalid source strand record")
            start = cursor
            cursor += count
            if not guide:
                draw = ordinal in chosen
                ordinal += 1
                if not draw:
                    continue
            mode, root, triangle = roots[index]
            if (mode == "guides") != bool(guide) or struct.unpack_from("<3f", vertices, start * 12) != root:
                raise ValueError("Pose draw source root differs from the verified binding")
            local = start - entry["vertex_start_index"]
            rgb = [struct.unpack_from("<3f", colors, (local + i) * 12) for i in range(count)]
            tint = [sum(pixel[channel] for pixel in rgb) / count for channel in range(3)]
            corners = struct.unpack_from("<3I", sidecar, 48 + index * 36)
            wire.write(struct.pack("<5I", index, count, *corners))
            wire.write(struct.pack("<12f", *(f for point in triangle for f in position(*point)), *tint))
            for point in range(count):
                xyz = struct.unpack_from("<3f", vertices, (start + point)*12)
                width, = struct.unpack_from("<f", widths, (local + point)*4)
                effective_width = 0.01 if guide and width == 0.0 else width
                offset = position(*(v - r for v, r in zip(xyz, root, strict=True)))
                wire.write(struct.pack("<4f", *offset, effective_width * 0.005))
            points += count
            guides += guide
            followers += not guide
    if cursor != entry["vertex_start_index"] + entry["vertex_count"] or ordinal != non_guide or followers != follower_budget:
        raise ValueError("Source span or deterministic strand subset mismatch")
    return {
        "gltf_sha256": sha(source_glb), "native_binding_sha256": sha(sidecar),
        "source_attachment_sha256": sha(source_binding.read_bytes()),
        "source_roots": native_count, "rendered_guides": guides,
        "rendered_followers": followers, "rendered_source_points": points,
        "color": "Mean source linear RGB per strand", "width": "Authored per-vertex radius",
    }


def run():
    cli = argparse.ArgumentParser()
    cli.add_argument("source", type=Path)
    cli.add_argument("native_binding", type=Path)
    cli.add_argument("source_binding", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--mounts", type=Path, default=Path("port_mounts"))
    cli.add_argument("--followers", type=int, default=16384)
    args = cli.parse_args(sys.argv[sys.argv.index("--") + 1:])
    source_glb, meshes = unpack_glb(args.source)
    args.output.mkdir()
    receipt = sample_surfaces(args.source, meshes, args.output)
    receipt.update(write_strands(args.mounts, args.source_binding, args.native_binding, source_glb, args.output, args.followers))
    (args.output / "prepared.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt))


run()
