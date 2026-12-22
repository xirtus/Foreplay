#!/usr/bin/env python3
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""Embed exported eye maps without rewriting any authored geometry or skinning."""

import argparse
import hashlib
import json
from pathlib import Path
import struct

EYES = ("eyeLeft_lod0_mesh", "eyeRight_lod0_mesh")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def glb_contents(data):
    if len(data) < 28:
        raise ValueError("GLB header is missing")
    magic, version, size, json_size, kind = struct.unpack_from("<4sIII4s", data)
    if (magic, version, size, kind) != (b"glTF", 2, len(data), b"JSON"):
        raise ValueError("Expected a self-contained GLB 2.0")
    offset = 20 + json_size
    bin_size, bin_kind = struct.unpack_from("<I4s", data, offset)
    if bin_kind != b"BIN\0" or offset + 8 + bin_size != size:
        raise ValueError("Expected one standard BIN chunk")
    doc = json.loads(data[20:offset])
    buffer, = doc["buffers"]
    binary = data[offset + 8:]
    if buffer.get("uri") or not 0 <= bin_size - buffer["byteLength"] < 4:
        raise ValueError("Expected one embedded buffer")
    return doc, binary


def glb_bytes(doc, binary):
    content = json.dumps(doc, separators=(",", ":"), ensure_ascii=False).encode()
    content += b" " * (-len(content) % 4)
    size = 28 + len(content) + len(binary)
    return (
        struct.pack("<4sIII4s", b"glTF", 2, size, len(content), b"JSON")
        + content + struct.pack("<I4s", len(binary), b"BIN\0") + binary
    )


def png_texture(doc, binary, path):
    if not 33 <= path.stat().st_size <= 32 * 1024 * 1024:
        raise ValueError(f"PNG outside permitted size range: {path.name}")
    pixels = path.read_bytes()
    if not pixels.startswith(b"\x89PNG\r\n\x1a\n\x00\x00\x00\x0dIHDR"):
        raise ValueError(f"Expected a standard PNG: {path.name}")
    width, height = struct.unpack_from(">II", pixels, 16)
    if not 1 <= width <= 4096 or not 1 <= height <= 4096:
        raise ValueError(f"PNG dimensions outside permitted range: {path.name}")
    view = doc.setdefault("bufferViews", [])
    images = doc.setdefault("images", [])
    textures = doc.setdefault("textures", [])
    view.append({"buffer": 0, "byteOffset": len(binary), "byteLength": len(pixels)})
    images.append({"bufferView": len(view) - 1, "mimeType": "image/png"})
    textures.append({"source": len(images) - 1})
    binary.extend(pixels)
    binary.extend(bytes(-len(binary) % 4))
    return len(textures) - 1, {"name": path.name, "sha256": digest(pixels), "size": [width, height]}


def install_eyes(doc, binary, colors, normals):
    assets = {}
    for role, color, normal in zip(EYES, colors, normals, strict=True):
        eye, = [
            primitive
            for mesh in doc["meshes"]
            for primitive in mesh["primitives"]
            if primitive.get("extras", {}).get("sourceMeshName") == role
        ]
        if "TEXCOORD_0" not in eye["attributes"] or eye.get("mode", 4) != 4:
            raise ValueError(f"Expected UV-mapped triangles for {role}")
        color_id, receipt = png_texture(doc, binary, color)
        material = {
            "name": role,
            "extras": {"personaEye": True},
            "pbrMetallicRoughness": {
                "baseColorTexture": {"index": color_id},
                "metallicFactor": 0,
                "roughnessFactor": 0.22,
            },
        }
        assets[role] = {"base_color": receipt}
        if normal:
            normal_id, receipt = png_texture(doc, binary, normal)
            material["normalTexture"] = {"index": normal_id}
            assets[role]["normal"] = receipt
        materials = doc.setdefault("materials", [])
        eye["material"] = len(materials)
        materials.append(material)
    return assets


def updated_groom(sheet, current_hash, new_hash, magic):
    data = sheet.read_bytes()
    if len(data) < 48 or data[:8] != magic or data[8:40].hex() != current_hash:
        raise ValueError(f"Sidecar is not pinned to the original GLB: {sheet.name}")
    return data[:8] + bytes.fromhex(new_hash) + data[40:]


def write_new(path, payload):
    with path.open("xb") as output:
        output.write(payload)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("left_color", type=Path)
    parser.add_argument("right_color", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--left-normal", type=Path)
    parser.add_argument("--right-normal", type=Path)
    parser.add_argument("--groom", nargs=2, type=Path, metavar=("BINDING", "CURVES"))
    args = parser.parse_args()

    source = args.source.read_bytes()
    original_hash = digest(source)
    doc, original_buffer = glb_contents(source)
    binary = bytearray(original_buffer)
    assets = install_eyes(
        doc, binary, (args.left_color, args.right_color), (args.left_normal, args.right_normal)
    )
    # Every original buffer view, accessor, index, joint, morph and animation
    # still refers to the same bytes at the same offset.
    if not binary.startswith(original_buffer):
        raise AssertionError("Original GLB buffer was changed")
    doc["buffers"][0]["byteLength"] = len(binary)
    result = glb_bytes(doc, binary)
    result_hash = digest(result)

    sidecars = []
    if args.groom:
        binding, curves = args.groom
        sidecars = [
            ("Roots.pgbind", updated_groom(binding, original_hash, result_hash, b"PGBIND01")),
            ("Curves.pgdraw", updated_groom(curves, original_hash, result_hash, b"PGDRAW01")),
        ]

    args.output.mkdir()
    write_new(args.output / "Character.glb", result)
    if sidecars:
        folder = args.output / "groom"
        folder.mkdir()
        for name, payload in sidecars:
            write_new(folder / name, payload)
    evidence = {
        "source_glb_sha256": original_hash,
        "derived_glb_sha256": result_hash,
        "unchanged_original_bin_sha256": digest(original_buffer),
        "unchanged_original_bin_bytes": len(original_buffer),
        "eyes": assets,
        "rebound_groom": {name: digest(payload) for name, payload in sidecars},
    }
    write_new(args.output / "Eye Material Receipt.json", (json.dumps(evidence, indent=2) + "\n").encode())


if __name__ == "__main__":
    main()
