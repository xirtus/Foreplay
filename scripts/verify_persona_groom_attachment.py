#!/usr/bin/env python3
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""Validate Unreal LOD0 binding rows against the verified source strand bundle."""

import argparse
from bisect import bisect_left
from dataclasses import dataclass
import hashlib
import json
import math
import mmap
from pathlib import Path
from statistics import mean
import struct


@dataclass
class Group:
    triangles: list
    bind_corners: list
    roots: list


def read_attachment(path):
    with path.open("rb") as f:
        data = f.read(16 * 1024 * 1024 + 1)
    if len(data) > 16 * 1024 * 1024 or data[:8] != b"PGROOT01":
        raise ValueError("Expected a bounded PGROOT01 attachment")
    offset = 8

    def read(layout):
        nonlocal offset
        item = struct.unpack_from(layout, data, offset)
        offset += struct.calcsize(layout)
        return item

    groups = {}
    for name in ("render", "guides"):
        root_count, triangle_count = read("<II")
        if not (0 < root_count <= 200_000 and 0 < triangle_count <= 50_000):
            raise ValueError("Unexpected attachment group sizes")
        triangles = [(read("<I")[0], [read("<I5f") for _ in range(3)]) for _ in range(triangle_count)]
        positions = [[read("<3f") for _ in range(3)] for _ in range(triangle_count)]
        roots = [read("<3I6f") for _ in range(root_count)]
        groups[name] = Group(triangles, positions, roots)
    if offset != len(data):
        raise ValueError("Trailing bytes in attachment payload")
    return groups


def authored_roots(manifest_path, vertices_path, strands_path, groom):
    manifest = json.loads(manifest_path.read_text())
    source, = [entry for entry in manifest["grooms"] if groom in entry["groom"]]
    root_cursor = source["vertex_start_index"]
    records = []
    with vertices_path.open("rb") as vf, strands_path.open("rb") as sf:
        with mmap.mmap(vf.fileno(), 0, access=mmap.ACCESS_READ) as vb, mmap.mmap(sf.fileno(), 0, access=mmap.ACCESS_READ) as sb:
            for index in range(source["strand_count"]):
                length, guide, _ = struct.unpack_from("<iii", sb, 12 * (source["strand_start_index"] + index))
                if length < 2 or guide not in (0, 1):
                    raise ValueError("Invalid verified strand layout")
                records.append((bool(guide), struct.unpack_from("<3f", vb, 12 * root_cursor)))
                root_cursor += length
    if root_cursor != source["vertex_start_index"] + source["vertex_count"]:
        raise ValueError("Strand roots did not cover the verified vertex range")
    return records


def barycentric(packed):
    u, v = struct.unpack("<ee", struct.pack("<I", packed))
    w = 1.0 - u - v
    if not all(math.isfinite(x) and -0.002 <= x <= 1.002 for x in (u, v, w)):
        raise ValueError("Invalid Unreal barycentric data")
    return u, v, w


def sample(weights, corners):
    return tuple(sum(w * corner[i] for w, corner in zip(weights, corners, strict=True)) for i in range(3))


def verify_binding(groups, reference_roots):
    receipts = {}
    seen = set()
    for name, group in groups.items():
        if any(not math.isfinite(value) for encoded, corners in group.triangles for row in corners for value in row[1:]):
            raise ValueError("Non-finite target triangle")
        error, offsets, target_shifts = [], [], []
        for strand, triangle, packed, x, y, z, dx, dy, dz in group.roots:
            root, offset = (x, y, z), (dx, dy, dz)
            if strand in seen or strand >= len(reference_roots) or triangle >= len(group.triangles):
                raise ValueError("Invalid or duplicate source strand or triangle")
            is_guide, reference = reference_roots[strand]
            if root != reference or is_guide != (name == "guides"):
                raise ValueError("Attachment strand order does not match the verified source data")
            seen.add(strand)
            weights = barycentric(packed)
            bind = sample(weights, group.bind_corners[triangle])
            target = sample(weights, [row[1:4] for row in group.triangles[triangle][1]])
            error.append(math.dist(root, [a + b for a, b in zip(bind, offset, strict=True)]))
            offsets.append(math.hypot(*offset) * 10)
            target_shifts.append(math.dist(bind, target) * 10)
        if not all(math.isfinite(e) and e < 6e-5 for e in error):
            raise ValueError("Root and rest-offset reconstruction exceeded 0.6 microns")
        receipts[name] = {
            "root_count": len(group.roots),
            "unique_triangles": len(group.triangles),
            "first_source_strands": [item[0] for item in group.roots[:8]],
            "root_reconstruction_max_mm": max(error) * 10,
            "root_offset_mean_mm": mean(offsets),
            "root_offset_max_mm": max(offsets),
            "target_triangle_shift_mean_mm": mean(target_shifts),
            "target_triangle_shift_max_mm": max(target_shifts),
        }
    if len(seen) != len(reference_roots):
        raise ValueError("Attachment did not bind every original source strand")
    return receipts


def head_mesh(path):
    data = path.read_bytes()
    tag, version, size, json_size, chunk = struct.unpack_from("<4sIII4s", data)
    if (tag, version, size, chunk) != (b"glTF", 2, len(data), b"JSON"):
        raise ValueError("Expected an authored DCC GLB")
    root = json.loads(data[20:20 + json_size])
    primitive, = [p for mesh in root["meshes"] for p in mesh["primitives"] if p.get("extras", {}).get("sourceMeshName") == "head_lod0_mesh"]

    def vertices(name, fmt):
        accessor = root["accessors"][primitive["attributes"][name]]
        view = root["bufferViews"][accessor["bufferView"]]
        start = 28 + json_size + view.get("byteOffset", 0) + accessor.get("byteOffset", 0)
        return list(struct.iter_unpack(fmt, data[start:start + struct.calcsize(fmt) * accessor["count"]]))

    return list(zip(vertices("POSITION", "<3f"), vertices("TEXCOORD_0", "<2f"), strict=True))


def map_target(groups, source_glb):
    head = head_mesh(source_glb)
    # Position and UV must both agree with the actual exported Tina mesh.
    # A tolerance of 0.05 mm covers float and skeletal-build quantization.
    tolerance = 5e-5
    sorted_head = sorted((item[0][0], index) for index, item in enumerate(head))
    xs = [item[0] for item in sorted_head]
    target = {corner[0]: corner[1:] for group in groups.values() for _, triangle in group.triangles for corner in triangle}
    if any(not math.isfinite(value) for corner in target.values() for value in corner):
        raise ValueError("Invalid target vertices")

    def locate(point, uv):
        x, _, _ = point
        start = bisect_left(xs, x - tolerance)
        candidates = []
        for row in range(start, len(xs)):
            if xs[row] > x + tolerance:
                break
            _, index = sorted_head[row]
            position, texture = head[index]
            distance, uv_distance = math.dist(point, position), math.dist(uv, texture)
            if distance <= tolerance and uv_distance <= 0.001:
                candidates.append((distance, uv_distance, index))
        return min(candidates) if candidates else None

    # MetaHuman's generated Unreal FaceMesh uses Z-up with X lateral.
    # The DCC GLB keeps the UV convention of that built render mesh.
    matches = {}
    for ue_index, (x, y, z, u, v) in target.items():
        match = locate((-x * 0.01, z * 0.01, y * 0.01), (u, v))
        if match:
            matches[ue_index] = match
    if len(target) != len(matches):
        raise ValueError(
            f"Strict LOD0 scalp transfer failed: {len(matches)}/{len(target)} target vertices match"
        )
    return {
        "position_basis_ue_cm_to_gltf_m": ["-X", "+Z", "+Y"],
        "texture_v_flipped": False,
        "mapped_target_vertices": len(matches),
        "max_position_error_mm": 1000 * max(item[0] for item in matches.values()),
        "max_uv_error": max(item[1] for item in matches.values()),
        "head_vertex_count": len(head),
        "gltf_targets": {index: item[2] for index, item in matches.items()},
    }


def write_native_attachment(path, groups, authored):
    """Serialize rows in original strand order, tied to the exact GLB source."""
    roots = [None] * sum(len(group.roots) for group in groups.values())
    target_vertices = authored["gltf_targets"]
    for group in groups.values():
        for strand, triangle, packed, _, _, _, dx, dy, dz in group.roots:
            corners = [target_vertices[row[0]] for row in group.triangles[triangle][1]]
            roots[strand] = struct.pack(
                "<3I6f", *corners, *barycentric(packed),
                -dx * 0.01, dz * 0.01, dy * 0.01,
            )
    with path.open("xb") as f:
        f.write(b"PGBIND01")
        f.write(bytes.fromhex(authored["gltf_sha256"]))
        f.write(struct.pack("<II", authored["head_vertex_count"], len(roots)))
        for row in roots:
            f.write(row)


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("binding", type=Path)
    cli.add_argument("--gltf", type=Path)
    cli.add_argument("--out", type=Path)
    cli.add_argument("--native-binding", type=Path, help="write a source-pinned Persona sidecar")
    cli.add_argument("--strand-prefix", type=Path, default=Path("port_mounts/persona-mc-tina-groom-cpp-strand"))
    cli.add_argument("--groom", default="MessyWavy")
    args = cli.parse_args()
    if args.native_binding and not args.gltf:
        cli.error("--native-binding requires --gltf")
    groups = read_attachment(args.binding)
    source = authored_roots(
        Path(f"{args.strand_prefix}-manifest.json"),
        Path(f"{args.strand_prefix}-vertices.bin"),
        Path(f"{args.strand_prefix}-meta.bin"),
        args.groom,
    )
    receipt = {"binding_sha256": hashlib.sha256(args.binding.read_bytes()).hexdigest(), "groups": verify_binding(groups, source)}
    if args.gltf:
        receipt["authored_target"] = map_target(groups, args.gltf)
        receipt["authored_target"]["gltf_sha256"] = hashlib.sha256(args.gltf.read_bytes()).hexdigest()
    if args.native_binding:
        write_native_attachment(args.native_binding, groups, receipt["authored_target"])
        receipt["native_binding_sha256"] = hashlib.sha256(args.native_binding.read_bytes()).hexdigest()
    if args.out:
        with args.out.open("x") as f:
            json.dump(receipt, f, indent=2)
            f.write("\n")
    if "authored_target" in receipt:
        del receipt["authored_target"]["gltf_targets"]
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
