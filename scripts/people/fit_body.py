#!/usr/bin/env python3
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""Turn a body model into a Foreplay body preset: our own procedural body,
matched to the model's shape with our sliders.

    python3 scripts/people/fit_body.py                 # pick a file in a window
    python3 scripts/people/fit_body.py body.glb        # or name it (drag it in)
    python3 scripts/people/fit_body.py body.fbx --name "Coach" --sex man
    python3 scripts/people/fit_body.py ~/Scans/            # a whole folder

Reads OBJ, glTF, GLB, PLY and STL with plain Python (nothing to install).
FBX, DAE, BLEND and USD go through Blender when it is installed; otherwise
export the model as glTF/GLB first. Any units, Y or Z up, any facing, T-pose,
A-pose or arms down.

Writes three files to ~/Foreplay Bodies (or --out):
    NAME.fpbody          the preset: a dozen numbers, nothing of the model
    NAME-compare.png     the model and our body, front, side and back, outlines on top
    NAME-report.txt      tape measures, closeness, every slider (and .json)

--wrap also lays our body onto the model's skin, so chest, stomach, face
and every other surface come out like the model's, not just its tape
measures. It writes NAME.fpwrap beside the preset (one small offset per
vertex of our own mesh, loaded by BodyPreset::load) and
NAME-wrap-compare.png. A wrap is close to a copy of the model's shape: only
wrap models you made, CC0 models, or models whose owner lets you. A preset
can always be shared without its .fpwrap.

A folder or several files also writes summary.csv (every measure, slider
and closeness per body) and reach.md (where our controls fall short).

Use the preset in a game:
    let preset = BodyPreset::load(Path::new("NAME.fpbody"))?;  // with NAME.fpwrap if there
    let person = preset.person(seed)?;

Adults only. Use models you made yourself, CC0 models, or models you have
permission to use. Your model never leaves your computer: it is read here,
passed to the fitter in a temporary file that is deleted afterwards, and no
vertex, triangle or texture of it goes into the preset.
"""

import argparse
import base64
import json
import math
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import urllib.parse
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]

NOTICE = (
    "Adults only. Use models you made yourself, CC0 models, or models you have\n"
    "permission to use. The model stays on this computer; the preset keeps only\n"
    "our slider numbers."
)


# ---------------------------------------------------------------- readers


def read_obj(path):
    pos, tris = [], []
    with open(path, "r", errors="replace") as f:
        for line in f:
            if line.startswith("v "):
                p = line.split()
                pos.append((float(p[1]), float(p[2]), float(p[3])))
            elif line.startswith("f "):
                idx = []
                n = len(pos)
                for w in line.split()[1:]:
                    i = int(w.split("/")[0])
                    idx.append(n + i if i < 0 else i - 1)
                for k in range(1, len(idx) - 1):
                    tris.append((idx[0], idx[k], idx[k + 1]))
    return pos, tris


def read_stl(path):
    data = Path(path).read_bytes()
    pos, tris = [], []
    if data[:5] == b"solid" and b"facet" in data[:1024]:
        cur = []
        for line in data.decode("ascii", "replace").splitlines():
            w = line.split()
            if w and w[0] == "vertex":
                cur.append((float(w[1]), float(w[2]), float(w[3])))
                if len(cur) == 3:
                    n = len(pos)
                    pos.extend(cur)
                    tris.append((n, n + 1, n + 2))
                    cur = []
        return pos, tris
    (count,) = struct.unpack_from("<I", data, 80)
    for i in range(count):
        o = 84 + 50 * i + 12
        v = struct.unpack_from("<9f", data, o)
        n = len(pos)
        pos.extend([v[0:3], v[3:6], v[6:9]])
        tris.append((n, n + 1, n + 2))
    return pos, tris


def read_ply(path):
    data = Path(path).read_bytes()
    end = data.index(b"end_header") + len(b"end_header")
    while data[end : end + 1] in (b"\r", b"\n"):
        end += 1
    header = data[:end].decode("ascii", "replace").splitlines()
    fmt, elements = "ascii", []
    for line in header:
        w = line.split()
        if not w:
            continue
        if w[0] == "format":
            fmt = w[1]
        elif w[0] == "element":
            elements.append([w[1], int(w[2]), []])
        elif w[0] == "property":
            elements[-1][2].append(w[1:])
    types = {"char": "b", "uchar": "B", "int8": "b", "uint8": "B", "short": "h", "ushort": "H",
             "int16": "h", "uint16": "H", "int": "i", "uint": "I", "int32": "i", "uint32": "I",
             "float": "f", "float32": "f", "double": "d", "float64": "d"}
    pos, tris = [], []
    if fmt == "ascii":
        words = data[end:].split()
        k = 0
        for name, count, props in elements:
            for _ in range(count):
                vals = []
                for p in props:
                    if p[0] == "list":
                        n = int(words[k]); k += 1
                        vals.append([float(x) for x in words[k : k + n]]); k += n
                    else:
                        vals.append(float(words[k])); k += 1
                if name == "vertex":
                    pos.append(tuple(vals[:3]))
                elif name == "face":
                    f = [int(x) for x in vals[0]]
                    tris.extend((f[0], f[i], f[i + 1]) for i in range(1, len(f) - 1))
        return pos, tris
    e = "<" if fmt == "binary_little_endian" else ">"
    o = end
    for name, count, props in elements:
        for _ in range(count):
            vals = []
            for p in props:
                if p[0] == "list":
                    (n,) = struct.unpack_from(e + types[p[1]], data, o); o += struct.calcsize(types[p[1]])
                    t = types[p[2]]
                    vals.append(struct.unpack_from(e + t * n, data, o)); o += struct.calcsize(t) * n
                else:
                    t = types[p[0]]
                    vals.append(struct.unpack_from(e + t, data, o)[0]); o += struct.calcsize(t)
            if name == "vertex":
                pos.append(tuple(vals[:3]))
            elif name == "face":
                f = vals[0]
                tris.extend((f[0], f[i], f[i + 1]) for i in range(1, len(f) - 1))
    return pos, tris


def _mat_mul(a, b):
    # Column-major 4x4, as glTF stores them.
    return [sum(a[k * 4 + r] * b[c * 4 + k] for k in range(4)) for c in range(4) for r in range(4)]


def _node_matrix(n):
    if "matrix" in n:
        return list(n["matrix"])
    t = n.get("translation", [0, 0, 0])
    x, y, z, w = n.get("rotation", [0, 0, 0, 1])
    s = n.get("scale", [1, 1, 1])
    r = [1 - 2 * (y * y + z * z), 2 * (x * y + z * w), 2 * (x * z - y * w),
         2 * (x * y - z * w), 1 - 2 * (x * x + z * z), 2 * (y * z + x * w),
         2 * (x * z + y * w), 2 * (y * z - x * w), 1 - 2 * (x * x + y * y)]
    return [r[0] * s[0], r[1] * s[0], r[2] * s[0], 0,
            r[3] * s[1], r[4] * s[1], r[5] * s[1], 0,
            r[6] * s[2], r[7] * s[2], r[8] * s[2], 0,
            t[0], t[1], t[2], 1]


def _transform_normal(use, nx, ny, nz):
    # Inverse-transpose of the upper 3x3 handles non-uniform scale cleanly.
    a00, a01, a02 = use[0], use[4], use[8]
    a10, a11, a12 = use[1], use[5], use[9]
    a20, a21, a22 = use[2], use[6], use[10]
    c00 = a11 * a22 - a12 * a21
    c01 = -(a10 * a22 - a12 * a20)
    c02 = a10 * a21 - a11 * a20
    c10 = -(a01 * a22 - a02 * a21)
    c11 = a00 * a22 - a02 * a20
    c12 = -(a00 * a21 - a01 * a20)
    c20 = a01 * a12 - a02 * a11
    c21 = -(a00 * a12 - a02 * a10)
    c22 = a00 * a11 - a01 * a10
    det = a00 * c00 + a01 * c01 + a02 * c02
    if abs(det) > 1e-18:
        # Cofactor matrix is det * inv(A)^T; flip sign when det < 0 so mirrored
        # nodes (e.g. scale=[-1, 1, 1]) preserve outward normal orientation.
        sign = -1.0 if det < 0.0 else 1.0
        tx = sign * (c00 * nx + c01 * ny + c02 * nz)
        ty = sign * (c10 * nx + c11 * ny + c12 * nz)
        tz = sign * (c20 * nx + c21 * ny + c22 * nz)
    else:
        tx = a00 * nx + a01 * ny + a02 * nz
        ty = a10 * nx + a11 * ny + a12 * nz
        tz = a20 * nx + a21 * ny + a22 * nz
    length = math.sqrt(tx * tx + ty * ty + tz * tz)
    if length > 1e-12:
        return (tx / length, ty / length, tz / length)
    return (0.0, 0.0, 1.0)


def _safe_relative_path(base_dir, uri):
    root = base_dir.resolve()
    src = (root / urllib.parse.unquote(uri)).resolve()
    if not src.is_relative_to(root):
        raise ValueError(f"glTF external URI escapes asset directory: {uri!r}")
    return src


def _dequantize_component(val, component_type, normalized):
    if not normalized:
        return float(val)
    if component_type == 5121:
        return float(val) / 255.0
    if component_type == 5123:
        return float(val) / 65535.0
    if component_type == 5120:
        return max(float(val) / 127.0, -1.0)
    if component_type == 5122:
        return max(float(val) / 32767.0, -1.0)
    return float(val)


def _guess_image_ext(mime_type, raw):
    mime_map = {
        "image/png": ".png",
        "image/jpeg": ".jpg",
        "image/jpg": ".jpg",
        "image/webp": ".webp",
        "image/ktx2": ".ktx2",
    }
    if mime_type and mime_type.lower() in mime_map:
        return mime_map[mime_type.lower()]
    if raw.startswith(b"\x89PNG\r\n\x1a\n"):
        return ".png"
    if raw.startswith(b"\xff\xd8\xff"):
        return ".jpg"
    if raw[:4] == b"RIFF" and raw[8:12] == b"WEBP":
        return ".webp"
    if raw.startswith(b"\xabKTX 20\xbb\r\n\x1a\n"):
        return ".ktx2"
    return ".bin"


def _parse_gltf(path, include_attributes=False):
    """Parse a .gltf or .glb file into positioned mesh geometry and metadata."""
    gltf_path = Path(path)
    data = gltf_path.read_bytes()
    bin_chunk = None
    if data[:4] == b"glTF":
        o = 12
        doc = None
        while o < len(data):
            length, kind = struct.unpack_from("<II", data, o)
            chunk = data[o + 8 : o + 8 + length]
            if kind == 0x4E4F534A:
                doc = json.loads(chunk)
            elif kind == 0x004E4942:
                bin_chunk = chunk
            o += 8 + length
    else:
        doc = json.loads(data)
    buffers = []
    for b in doc.get("buffers", []):
        uri = b.get("uri")
        if uri is None:
            buffers.append(bin_chunk)
        elif uri.startswith("data:"):
            buffers.append(base64.b64decode(uri.split(",", 1)[1]))
        else:
            buffers.append(_safe_relative_path(gltf_path.parent, uri).read_bytes())

    comp = {5120: "b", 5121: "B", 5122: "h", 5123: "H", 5125: "I", 5126: "f"}
    ncomp = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}

    def accessor(i):
        a = doc["accessors"][i]
        bv = doc["bufferViews"][a["bufferView"]]
        buf = buffers[bv.get("buffer", 0)]
        c, n = comp[a["componentType"]], ncomp[a["type"]]
        size = struct.calcsize(c)
        stride = bv.get("byteStride") or size * n
        base = bv.get("byteOffset", 0) + a.get("byteOffset", 0)
        return [struct.unpack_from("<" + c * n, buf, base + k * stride) for k in range(a["count"])]

    pos, tris = [], []
    normals, uvs = [], []
    has_normals, has_uvs = False, False
    material_indices = []

    def visit(ni, parent):
        nonlocal has_normals, has_uvs
        node = doc["nodes"][ni]
        m = _mat_mul(parent, _node_matrix(node))
        if "mesh" in node:
            use = m if "skin" not in node else [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]
            for prim in doc["meshes"][node["mesh"]]["primitives"]:
                attrs = prim.get("attributes", {})
                if prim.get("mode", 4) != 4 or "POSITION" not in attrs:
                    continue
                if "material" in prim and prim["material"] not in material_indices:
                    material_indices.append(prim["material"])
                base = len(pos)
                raw_pos = accessor(attrs["POSITION"])
                for x, y, z in raw_pos:
                    pos.append((use[0] * x + use[4] * y + use[8] * z + use[12],
                                use[1] * x + use[5] * y + use[9] * z + use[13],
                                use[2] * x + use[6] * y + use[10] * z + use[14]))
                if include_attributes:
                    if "NORMAL" in attrs:
                        has_normals = True
                        for nx, ny, nz in accessor(attrs["NORMAL"]):
                            normals.append(_transform_normal(use, nx, ny, nz))
                    else:
                        normals.extend([(0.0, 0.0, 1.0)] * len(raw_pos))
                    if "TEXCOORD_0" in attrs:
                        has_uvs = True
                        uv_acc = doc["accessors"][attrs["TEXCOORD_0"]]
                        uv_ctype = uv_acc["componentType"]
                        uv_norm = bool(uv_acc.get("normalized", False))
                        for u, v in accessor(attrs["TEXCOORD_0"]):
                            uvs.append((
                                _dequantize_component(u, uv_ctype, uv_norm),
                                _dequantize_component(v, uv_ctype, uv_norm),
                            ))
                    else:
                        uvs.extend([(0.0, 0.0)] * len(raw_pos))
                if "indices" in prim:
                    idx = [i[0] for i in accessor(prim["indices"])]
                else:
                    idx = list(range(len(pos) - base))
                tris.extend((base + idx[k], base + idx[k + 1], base + idx[k + 2]) for k in range(0, len(idx) - 2, 3))
        for c in node.get("children", []):
            visit(c, m)

    ident = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]
    scene = doc.get("scenes", [{}])[doc.get("scene", 0)] if doc.get("scenes") else {}
    roots = scene.get("nodes")
    if roots is None:
        children = {c for n in doc.get("nodes", []) for c in n.get("children", [])}
        roots = [i for i in range(len(doc.get("nodes", []))) if i not in children]
    for r in roots:
        visit(r, ident)
    return {
        "doc": doc,
        "buffers": buffers,
        "positions": pos,
        "normals": normals,
        "uvs": uvs,
        "triangles": tris,
        "has_normals": has_normals,
        "has_uvs": has_uvs,
        "material_indices": material_indices,
    }


def read_gltf(path):
    """Positions and triangles of every mesh in a .gltf or .glb, placed by
    the node tree (skinned meshes keep their bind pose)."""
    parsed = _parse_gltf(path, include_attributes=False)
    return parsed["positions"], parsed["triangles"]


def extract_gltf_surface_assets(path, out_dir):
    """Extract POSITION, NORMAL, TEXCOORD_0, triangles, and embedded or linked
    PBR textures (`baseColorTexture`, `normalTexture`, `metallicRoughnessTexture`)
    from a .gltf or .glb into `out_dir` without discarding image bytes."""
    gltf_path = Path(path)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    parsed = _parse_gltf(gltf_path, include_attributes=True)
    doc = parsed["doc"]
    buffers = parsed["buffers"]
    textures = doc.get("textures", [])
    images = doc.get("images", [])
    materials = doc.get("materials", [])
    mat_ids = parsed["material_indices"] or list(range(len(materials)))

    def load_image_bytes(img_idx):
        img = images[img_idx]
        mime = img.get("mimeType")
        if "bufferView" in img:
            bv = doc["bufferViews"][img["bufferView"]]
            buf = buffers[bv.get("buffer", 0)]
            off = bv.get("byteOffset", 0)
            length = bv["byteLength"]
            raw = bytes(buf[off : off + length])
            return raw, mime
        uri = img.get("uri")
        if uri and uri.startswith("data:"):
            header, payload = uri.split(",", 1)
            if not mime and ";" in header:
                mime = header[5:].split(";", 1)[0]
            return base64.b64decode(payload), mime
        if uri:
            src = _safe_relative_path(gltf_path.parent, uri)
            raw = src.read_bytes()
            if not mime:
                ext = src.suffix.lower()
                mime = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
                        ".webp": "image/webp", ".ktx2": "image/ktx2"}.get(ext)
            return raw, mime
        return None, mime

    saved_textures = {}
    manifest_textures = {}
    texture_files = []
    seen_slot_img = set()
    slot_counts = {}
    for mid in mat_ids:
        if mid >= len(materials):
            continue
        mat = materials[mid]
        pbr = mat.get("pbrMetallicRoughness", {})
        slots = [
            ("baseColorTexture", pbr.get("baseColorTexture")),
            ("normalTexture", mat.get("normalTexture")),
            ("metallicRoughnessTexture", pbr.get("metallicRoughnessTexture")),
        ]
        for slot, tex_info in slots:
            if not tex_info or "index" not in tex_info:
                continue
            tex_idx = tex_info["index"]
            if tex_idx >= len(textures):
                continue
            img_idx = textures[tex_idx].get("source")
            if img_idx is None or img_idx >= len(images):
                continue
            key = (slot, img_idx)
            if key in seen_slot_img:
                continue
            seen_slot_img.add(key)
            raw, mime = load_image_bytes(img_idx)
            if raw is None:
                continue
            ext = _guess_image_ext(mime, raw)
            count = slot_counts.get(slot, 0)
            slot_counts[slot] = count + 1
            filename = f"{slot}{ext}" if count == 0 else f"{slot}_{count}{ext}"
            dest = out / filename
            dest.write_bytes(raw)
            if slot not in saved_textures:
                saved_textures[slot] = str(dest.resolve())
                manifest_textures[slot] = filename
            texture_files.append({
                "slot": slot,
                "image_index": img_idx,
                "path": filename,
                "mime_type": mime,
                "bytes": len(raw),
            })

    mesh_path = out / "surface_mesh.fpsm"
    write_fpsm(
        mesh_path,
        parsed["positions"],
        parsed["triangles"],
        normals=parsed["normals"] if parsed["has_normals"] else None,
        uvs=parsed["uvs"] if parsed["has_uvs"] else None,
    )

    material_count = len(parsed["material_indices"])
    manifest = {
        "source": str(gltf_path),
        "surface_mesh": str(mesh_path),
        "vertices": len(parsed["positions"]),
        "triangles": len(parsed["triangles"]),
        "has_normals": parsed["has_normals"],
        "has_uvs": parsed["has_uvs"],
        "material_count": material_count,
        "textures": manifest_textures,
        "texture_files": texture_files,
    }
    manifest_path = out / "surface_assets.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    return {
        "positions": parsed["positions"],
        "normals": parsed["normals"],
        "uvs": parsed["uvs"],
        "triangles": parsed["triangles"],
        "has_normals": parsed["has_normals"],
        "has_uvs": parsed["has_uvs"],
        "material_count": material_count,
        "textures": saved_textures,
        "texture_files": texture_files,
        "surface_mesh_path": str(mesh_path),
        "manifest_path": str(manifest_path),
    }


def find_blender():
    for c in (shutil.which("blender"), "/Applications/Blender.app/Contents/MacOS/Blender",
              "C:/Program Files/Blender Foundation/Blender/blender.exe"):
        if c and Path(c).exists():
            return c
    return None


def through_blender(path, tmp):
    blender = find_blender()
    if not blender:
        sys.exit(f"{Path(path).suffix} files need Blender (blender.org) to read. "
                 "Install it, or export the model as glTF/GLB or OBJ and run this again.")
    out = Path(tmp) / "model.glb"
    ext = Path(path).suffix.lower()
    imp = {".fbx": "bpy.ops.import_scene.fbx(filepath=p)",
           ".dae": "bpy.ops.wm.collada_import(filepath=p)",
           ".usd": "bpy.ops.wm.usd_import(filepath=p)", ".usdz": "bpy.ops.wm.usd_import(filepath=p)",
           ".usda": "bpy.ops.wm.usd_import(filepath=p)", ".usdc": "bpy.ops.wm.usd_import(filepath=p)",
           ".blend": "bpy.ops.wm.open_mainfile(filepath=p)"}[ext]
    code = (f"import bpy, sys\np = {str(path)!r}\n"
            + ("" if ext == ".blend" else "bpy.ops.wm.read_factory_settings(use_empty=True)\n")
            + f"{imp}\nbpy.ops.export_scene.gltf(filepath={str(out)!r}, export_format='GLB', "
            "export_apply=True, export_animations=False, export_materials='NONE')\n")
    script = Path(tmp) / "to_glb.py"
    script.write_text(code)
    r = subprocess.run([blender, "-b", "--factory-startup", "--python", str(script)],
                       capture_output=True, text=True)
    if not out.exists():
        sys.exit("Blender could not convert the model:\n" + r.stdout[-2000:] + r.stderr[-2000:])
    return read_gltf(out)


def load(path, tmp):
    ext = Path(path).suffix.lower()
    if ext == ".obj":
        return read_obj(path)
    if ext in (".gltf", ".glb"):
        return read_gltf(path)
    if ext == ".stl":
        return read_stl(path)
    if ext == ".ply":
        return read_ply(path)
    if ext in (".fbx", ".dae", ".blend", ".usd", ".usda", ".usdc", ".usdz"):
        return through_blender(path, tmp)
    try:
        import trimesh  # optional, if the user has it

        m = trimesh.load(path, force="mesh")
        return [tuple(v) for v in m.vertices], [tuple(f) for f in m.faces]
    except Exception:
        sys.exit(f"Can't read {ext} files. Export the model as glTF/GLB, OBJ, PLY or STL.")


def write_fpm(path, pos, tris):
    with open(path, "wb") as f:
        f.write(b"FPM1" + struct.pack("<II", len(pos), len(tris)))
        f.write(struct.pack(f"<{3 * len(pos)}f", *[c for p in pos for c in p]))
        f.write(struct.pack(f"<{3 * len(tris)}I", *[i for t in tris for i in t]))


def write_fpsm(path, pos, tris, normals=None, uvs=None):
    """Write a compact binary surface-asset mesh (`FPSM0001`, little-endian):
    positions (`f32x3`), optional normals (`f32x3`), optional UVs (`f32x2`),
    and triangle indices (`u32x3`)."""
    nv = len(pos)
    nt = len(tris)
    has_n = normals is not None and len(normals) == nv
    has_uv = uvs is not None and len(uvs) == nv
    flags = (1 if has_n else 0) | (2 if has_uv else 0)
    with open(path, "wb") as f:
        f.write(b"FPSM0001" + struct.pack("<III", nv, nt, flags))
        if nv:
            f.write(struct.pack(f"<{3 * nv}f", *[c for p in pos for c in p]))
            if has_n:
                f.write(struct.pack(f"<{3 * nv}f", *[c for n in normals for c in n]))
            if has_uv:
                f.write(struct.pack(f"<{2 * nv}f", *[c for uv in uvs for c in uv]))
        if nt:
            f.write(struct.pack(f"<{3 * nt}I", *[i for t in tris for i in t]))


def build_fit_command(mesh, out, name, a, surface_assets_dir=None):
    cmd = ["cargo", "run", "--release", "-q", "-p", "foreplay-people", "--example", "fit_body", "--",
           str(mesh), str(out), "--name", name]
    auto_layers = bool(getattr(a, "auto_layers", False))
    if auto_layers:
        cmd += ["--auto-layers"]
    if a.fat is not None:
        cmd += ["--fat", str(a.fat)]
    elif not auto_layers:
        cmd += ["--fat", "0.25"]
    if a.sex:
        cmd += ["--sex", a.sex]
    if a.height:
        cmd += ["--height", str(a.height)]
    if a.wrap:
        cmd += ["--wrap"]
    if a.keep_head:
        cmd += ["--keep-head"]
    if a.keep_feet:
        cmd += ["--keep-feet"]
    if a.reach_m is not None:
        cmd += ["--reach-m", str(a.reach_m)]
    if a.rounds is not None:
        cmd += ["--rounds", str(a.rounds)]
    if a.min_cos is not None:
        cmd += ["--min-cos", str(a.min_cos)]
    if a.along_normal is not None:
        cmd += ["--along-normal", str(a.along_normal)]
    if a.face:
        cmd += ["--face"]
    if a.face_warp:
        cmd += ["--face-warp"]
    if a.bake_maps is not None and surface_assets_dir is not None:
        cmd += ["--surface-assets", str(surface_assets_dir), "--bake-maps", str(a.bake_maps)]
    return cmd


# ---------------------------------------------------------------- front end


def pick_file():
    try:
        import tkinter
        from tkinter import filedialog, messagebox

        root = tkinter.Tk()
        root.withdraw()
        if not messagebox.askokcancel("Fit a body", NOTICE + "\n\nContinue?"):
            sys.exit(0)
        p = filedialog.askopenfilename(
            title="Pick an adult body model",
            filetypes=[("3D models", "*.glb *.gltf *.obj *.fbx *.ply *.stl *.dae *.blend *.usd *.usdz"),
                       ("All files", "*")])
        root.destroy()
        return p, True
    except Exception:
        print(NOTICE)
        p = input("Drag the model file here and press Return: ").strip().strip("'\"")
        return p, False


def open_file(p):
    try:
        if sys.platform == "darwin":
            subprocess.Popen(["open", str(p)])
        elif os.name == "nt":
            os.startfile(str(p))  # noqa
        else:
            subprocess.Popen(["xdg-open", str(p)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except Exception:
        pass


MODEL_EXT = {".obj", ".glb", ".gltf", ".ply", ".stl", ".fbx", ".dae", ".blend", ".usd", ".usda", ".usdc", ".usdz"}


def fit_one(model, name, out, a):
    with tempfile.TemporaryDirectory(prefix="fpbody-") as tmp:
        print(f"Reading {model.name} ...")
        pos, tris = load(str(model), tmp)
        if not tris:
            print("  no triangles, skipped")
            return False
        print(f"  {len(pos)} points, {len(tris)} triangles. Fitting our body ...")
        mesh = Path(tmp) / "model.fpm"
        write_fpm(mesh, pos, tris)
        del pos, tris
        surface_assets_dir = None
        if a.extract_textures or a.bake_maps is not None:
            if model.suffix.lower() in (".glb", ".gltf"):
                tex_dir = out / f"{name}-textures"
                assets = extract_gltf_surface_assets(str(model), tex_dir)
                surface_assets_dir = tex_dir
                print(
                    f"  extracted surface assets -> {tex_dir} "
                    f"(mesh={Path(assets['surface_mesh_path']).name}, normals={assets['has_normals']}, "
                    f"uvs={assets['has_uvs']}, textures={list(assets['textures'].keys())})"
                )
            else:
                flag = "--bake-maps" if a.bake_maps is not None else "--extract-textures"
                print(f"  {flag} skipped for non-glTF input {model.name}")
        cmd = build_fit_command(mesh, out, name, a, surface_assets_dir=surface_assets_dir)
        r = subprocess.run(cmd, cwd=REPO)
        # The temporary copy of the model is deleted here, with the folder.
    return r.returncode == 0


def summarise(names, out):
    """summary.csv (one row per body: measures, sliders, closeness) and
    reach.md (where our controls fall short, over the whole set)."""
    rows = []
    for n in names:
        f = out / f"{n}-report.json"
        if f.exists():
            rows.append(json.loads(f.read_text()))
    if not rows:
        return
    measures = list(rows[0]["model"].keys())
    sliders = list(rows[0]["sliders"].keys())
    gaps = list(rows[0]["gaps"].keys())
    has_body_fat = any("body_fat" in r for r in rows)
    has_layers = any("body_layers" in r for r in rows)
    with open(out / "summary.csv", "w") as f:
        extra_head = (["body_fat"] if has_body_fat else []) + (
            ["tone", "brawn", "flesh"] if has_layers else []
        )
        head = ["name", "sex", "height_m", "mass_kg", "rms_cm"] + extra_head \
            + [f"model {m}" for m in measures] \
            + [f"ours {m}" for m in measures] + [f"gap {g}" for g in gaps] + sliders
        f.write(",".join(f'"{h}"' for h in head) + "\n")
        for r in rows:
            extra_vals = ([r.get("body_fat", "")] if has_body_fat else [])
            if has_layers:
                ly = r.get("body_layers") or {}
                extra_vals += [ly.get("tone", ""), ly.get("brawn", ""), ly.get("flesh", "")]
            vals = [r["name"], r["sex"], r["height_m"], r["mass_kg"], r["rms_cm"]] + extra_vals \
                + [r["model"][m] for m in measures] + [r["ours"][m] for m in measures] \
                + [r["gaps"][g] for g in gaps] + [r["sliders"][s] for s in sliders]
            f.write(",".join(f'"{v}"' if isinstance(v, str) else f"{v}" for v in vals) + "\n")
    lines = ["# Where our body controls fall short", "",
             f"{len(rows)} bodies. Average difference per region, cm (over 1 cm = our controls can't follow).", "",
             "| body | " + " | ".join(gaps) + " | sliders at their limit |",
             "|---" * (len(gaps) + 2) + "|"]
    for r in rows:
        lines.append(f"| {r['name']} | " + " | ".join(f"{r['gaps'][g]:.2f}" for g in gaps)
                     + f" | {', '.join(r['at_limit']) or '-'} |")
    lines.append("| **average** | " + " | ".join(
        f"{sum(r['gaps'][g] for r in rows) / len(rows):.2f}" for g in gaps) + " | |")
    if has_layers:
        lines += ["", "Estimated body layers (`--auto-layers`):", "",
                  "| body | body_fat | tone | brawn | flesh |",
                  "|---|---|---|---|---|"]
        for r in rows:
            ly = r.get("body_layers")
            if ly:
                bf = r.get("body_fat", 0.0)
                lines.append(
                    f"| {r['name']} | {bf:.3f} | {ly.get('tone', 0.0):.2f} | "
                    f"{ly.get('brawn', 0.0):+.2f} | {ly.get('flesh', 0.0):+.2f} |"
                )
    lines += ["", "Largest measure differences (model vs ours):", ""]
    diffs = []
    for r in rows:
        for m in measures:
            if "%" in m or "deg" in m:
                continue
            diffs.append((abs(r["model"][m] - r["ours"][m]), r["name"], m, r["model"][m], r["ours"][m]))
    for d, n, m, x, y in sorted(diffs, reverse=True)[:15]:
        lines.append(f"- {n}: {m} {x:.1f} vs ours {y:.1f} cm")
    (out / "reach.md").write_text("\n".join(lines) + "\n")
    print(f"\nSummary: {out / 'summary.csv'}\nWhere our controls fall short: {out / 'reach.md'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("models", nargs="*", help="model files or folders of them: OBJ, GLB/glTF, PLY, STL "
                    "(FBX/DAE/BLEND/USD with Blender)")
    ap.add_argument("--name", help="preset name for a single model (default: the file name)")
    ap.add_argument("--sex", help="woman, man, or 0..1 (default: the fit decides)")
    ap.add_argument("--height", type=float, help="real height in metres, if the model's units are odd")
    ap.add_argument("--fat", type=float, default=None,
                    help="body fat fraction (sets mass, not shape; default 0.25 unless --auto-layers is set)")
    ap.add_argument("--auto-layers", action="store_true",
                    help="infer realistic body_fat and per-region BodyLayers from the source profile "
                         "(an explicit --fat still overrides the estimated body_fat)")
    ap.add_argument("--out", help="folder for the presets (default: ~/Foreplay Bodies)")
    ap.add_argument("--wrap", action="store_true",
                    help="also copy the model's surface shape onto our body (NAME.fpwrap); "
                         "only for your own, CC0 or permitted models")
    ap.add_argument("--keep-head", action="store_true",
                    help="with --wrap, keep our head/face shape rigidly aligned by similarity transform "
                         "(enabled automatically when combining --face and --wrap)")
    ap.add_argument("--keep-feet", action="store_true",
                    help="with --wrap, keep our own feet/toes shape aligned as a whole")
    ap.add_argument("--reach-m", type=float,
                    help="with --wrap, maximum skin correspondence distance in metres (default: 0.06)")
    ap.add_argument("--rounds",
                    help="with --wrap, round count (e.g. 8) or comma-separated stiffness schedule "
                         "(default: 40,20,10,5,2.5,1.2,0.6,0.3)")
    ap.add_argument("--min-cos", type=float,
                    help="with --wrap, minimum normal cosine for correspondence in -1..1 (default: 0.3)")
    ap.add_argument("--along-normal", type=float,
                    help="with --wrap, fraction of pull projected along target normal in 0..1 (default: 0.7)")
    ap.add_argument("--face", action="store_true",
                    help="also read the face and write the whole person (NAME.fpperson); "
                         "only your own face, or with permission")
    ap.add_argument("--face-warp", action="store_true",
                    help="with --face (implied), also write bounded dense face residual offsets (NAME.fpfacewarp)")
    ap.add_argument("--extract-textures", action="store_true",
                    help="for GLB/glTF inputs, also extract embedded/linked PBR textures and surface manifest into OUT/NAME-textures")
    ap.add_argument("--bake-maps", nargs="?", const=512, type=int, default=None, metavar="SIZE",
                    help="for GLB/glTF inputs, extract surface assets (including binary surface_mesh.fpsm) "
                         "and bake albedo, OpenGL normal, SRMF, 16-bit displacement, and 2x2 contact sheet at SIZE×SIZE (default: 512)")
    ap.add_argument("--yes", action="store_true", help="skip the adults-only question")
    ap.add_argument("--no-open", action="store_true", help="don't open the picture")
    a = ap.parse_args()
    if a.bake_maps is not None and not (16 <= a.bake_maps <= 4096):
        ap.error("--bake-maps SIZE must be in 16..=4096")
    if a.auto_layers and a.fat is not None:
        print(f"Note: explicit --fat {a.fat:.3f} overrides the body_fat estimated by --auto-layers.")
    if a.face_warp:
        a.face = True
    if a.face and a.wrap:
        a.keep_head = True

    if not a.models:
        m, _ = pick_file()
        if not m:
            sys.exit(0)
        a.models = [m]
    elif not a.yes:
        print(NOTICE)
        if input("Are these adult bodies you may use? [y/N] ").strip().lower() not in ("y", "yes"):
            sys.exit(0)
        if a.face and input("--face reads each model's likeness. Is it your own face, or do you have "
                            "permission to use it? [y/N] ").strip().lower() not in ("y", "yes"):
            sys.exit("Stopped.")
        if a.wrap and input("--wrap copies each model's own shape. Do you own these models, are they CC0, "
                            "or has their owner let you? [y/N] ").strip().lower() not in ("y", "yes"):
            sys.exit(0)
    files = []
    for m in a.models:
        m = Path(m).expanduser()
        if m.is_dir():
            files += sorted(f for f in m.rglob("*") if f.suffix.lower() in MODEL_EXT)
        elif m.exists():
            files.append(m)
        else:
            sys.exit(f"No such file: {m}")
    out = Path(a.out).expanduser() if a.out else Path.home() / "Foreplay Bodies"
    out.mkdir(parents=True, exist_ok=True)
    names = []
    for f in files:
        name = a.name if (a.name and len(files) == 1) else f.stem
        if fit_one(f, name, out, a):
            names.append(name)
    if not names:
        sys.exit(1)
    if len(names) > 1:
        summarise(names, out)
    else:
        pic = out / f"{names[0]}-compare.png"
        print(f"\nPreset: {out / (names[0] + '.fpbody')}\nPhysiology: {out / (names[0] + '-physiology.json')}\nPicture: {pic}")
        if a.face:
            print(f"Person: {out / (names[0] + '.fpperson')}")
        if a.face_warp:
            print(f"Face warp: {out / (names[0] + '.fpfacewarp')}")
        if a.wrap:
            print(f"Wrap: {out / (names[0] + '.fpwrap')}")
        if a.bake_maps is not None:
            print(f"Bake sheet: {out / (names[0] + '-bake-sheet.png')}")
            print(f"Bake maps: {out / (names[0] + '-albedo.png')}, {out / (names[0] + '-normal.png')}, "
                  f"{out / (names[0] + '-srmf.png')}, {out / (names[0] + '-disp16.png')}, "
                  f"{out / (names[0] + '-disp16.raw')}")
        if not a.no_open:
            open_file(pic)


if __name__ == "__main__":
    main()
