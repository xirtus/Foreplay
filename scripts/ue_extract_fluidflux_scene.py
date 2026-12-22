#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Headless UE5 FluidFlux extractor for Foreplay (`port_mounts/port-archives/fluid-flux/scene/`).

Extracts all 38 StaticMeshes (fixing the ue5 < 1010 bulk tail slice), all 12 .umap levels
into `world.json` with Foreplay Y-up meter transforms `[UE.Y*0.01, UE.Z*0.01, -UE.X*0.01]`,
and all 4 UE Landscape heightfields (`FluxWaterfallMap` -> `terrain.fpl` +
`terrain_waterfall.json`, plus `FluxBeachMap`, `FluxIslandMap`, `FluxCoastlineMap`).

Supports offline `--verify` with zero UE source bytes or codec binary required.
"""
from __future__ import annotations

import argparse
import array
from collections import Counter, defaultdict
from contextlib import closing
import gzip
import hashlib
import json
import math
from pathlib import Path
import sqlite3
import struct
import sys

from ue_city_properties import Reader, object_class, properties, require, values, nested
from ue_hyper_terrain import HEAD, MAGIC, MAX_CELLS, bgra_delta, texel
from ue_hyper_world import (
    IDENTITY,
    ONE,
    SHAPES,
    Templates,
    attrs,
    decode_instances,
    native_tail,
    ordered_actors,
    packname,
    ref,
    simple,
)
from ue_surface_mesh import Bundle, bounds as basic_shape_bounds, geometry, payload, publish, validate_mesh
from ue_surface_nodes import export_range

REPO = Path(__file__).resolve().parents[1]
ARCHIVE = REPO / "port_mounts/port-archives/fluid-flux"
SCENE_DIR = ARCHIVE / "scene"
INDEX_RECEIPT = REPO / "docs/ports/rewrite-source-audit/indices/fluid-flux.json"
PROP_RECEIPT = REPO / "docs/ports/rewrite-source-audit/properties/fluid-flux.json"
DEFAULT_UE_ROOT = Path.home() / "Documents/Unreal Projects/HyperGameDevSuiteCoreGDSC/Content/FluidFlux"
DEFAULT_CODEC = REPO / "scripts/ue_surface_codec/target/release/foreplay-surface-codec"

ENGINE_SHAPES = {
    **SHAPES,
    "/engine/enginemeshes/cube": SHAPES["/engine/basicshapes/cube"],
    "/engine/enginemeshes/cylinder": SHAPES["/engine/basicshapes/cylinder"],
}

# Foreplay basis: [UE.Y * 0.01, UE.Z * 0.01, -UE.X * 0.01]
# B_rot maps (x_ue, y_ue, z_ue) -> (y_ue, z_ue, -x_ue), det(B_rot) = -1.
B_ROT = (
    (0.0, 1.0, 0.0),
    (0.0, 0.0, 1.0),
    (-1.0, 0.0, 0.0),
)


def ue_to_fp_point(ue_cm: list[float] | tuple[float, ...]) -> list[float]:
    return [float(ue_cm[1]) * 0.01, float(ue_cm[2]) * 0.01, -float(ue_cm[0]) * 0.01]


def ue_to_fp_vec_m(ue_cm: list[float] | tuple[float, ...]) -> list[float]:
    return ue_to_fp_point(ue_cm)


def ue_to_fp_dir(ue_dir: list[float] | tuple[float, ...]) -> list[float]:
    return [float(ue_dir[1]), float(ue_dir[2]), -float(ue_dir[0])]


def ue_to_fp_scale(ue_scale: list[float] | tuple[float, ...]) -> list[float]:
    return [float(ue_scale[1]), float(ue_scale[2]), float(ue_scale[0])]


def q_mul(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return (
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    )


def q_normalize(q: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    n = math.sqrt(sum(c * c for c in q))
    if n < 1e-12:
        return (0.0, 0.0, 0.0, 1.0)
    return tuple(c / n for c in q)  # type: ignore[return-value]


def q_rot_vec(q: tuple[float, float, float, float], v: tuple[float, float, float]) -> tuple[float, float, float]:
    x, y, z, w = q
    tx = 2.0 * (y * v[2] - z * v[1])
    ty = 2.0 * (z * v[0] - x * v[2])
    tz = 2.0 * (x * v[1] - y * v[0])
    return (
        v[0] + w * tx + (y * tz - z * ty),
        v[1] + w * ty + (z * tx - x * tz),
        v[2] + w * tz + (x * ty - y * tx),
    )


def q_axis_angle(axis: tuple[float, float, float], rad: float) -> tuple[float, float, float, float]:
    s = math.sin(rad * 0.5)
    c = math.cos(rad * 0.5)
    return (axis[0] * s, axis[1] * s, axis[2] * s, c)


def ue_euler_to_quat(pitch_deg: float, yaw_deg: float, roll_deg: float) -> tuple[float, float, float, float]:
    """Mirrors hyper.rs Frame::follow quaternion convention in UE Z-up space."""
    p, y, r = map(math.radians, (pitch_deg, yaw_deg, roll_deg))
    qz = q_axis_angle((0.0, 0.0, 1.0), y)
    qy = q_axis_angle((0.0, 1.0, 0.0), -p)
    qx = q_axis_angle((1.0, 0.0, 0.0), -r)
    return q_normalize(q_mul(q_mul(qz, qy), qx))


def ue_quat_to_fp(q_ue: tuple[float, float, float, float]) -> list[float]:
    """Conjugate UE axial quaternion by reflection B_rot: det(B_rot)*B_rot*q_xyz."""
    q = q_normalize((-q_ue[1], -q_ue[2], q_ue[0], q_ue[3]))
    return [float(c) for c in q]


def quat_to_mat3(q: tuple[float, float, float, float]) -> list[list[float]]:
    x, y, z, w = q
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return [
        [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)],
        [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
        [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)],
    ]


def mat3_to_quat(m: list[list[float]]) -> tuple[float, float, float, float]:
    m00, m01, m02 = m[0]
    m10, m11, m12 = m[1]
    m20, m21, m22 = m[2]
    tr = m00 + m11 + m22
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (m21 - m12) / s
        y = (m02 - m20) / s
        z = (m10 - m01) / s
    elif m00 > m11 and m00 > m22:
        s = math.sqrt(1.0 + m00 - m11 - m22) * 2.0
        w = (m21 - m12) / s
        x = 0.25 * s
        y = (m01 + m10) / s
        z = (m02 + m20) / s
    elif m11 > m22:
        s = math.sqrt(1.0 + m11 - m00 - m22) * 2.0
        w = (m02 - m20) / s
        x = (m01 + m10) / s
        y = 0.25 * s
        z = (m12 + m21) / s
    else:
        s = math.sqrt(1.0 + m22 - m00 - m11) * 2.0
        w = (m10 - m01) / s
        x = (m02 + m20) / s
        y = (m12 + m21) / s
        z = 0.25 * s
    return q_normalize((x, y, z, w))


def trs_to_col_major_mat4(pos: list[float], quat: list[float], scale: list[float]) -> list[float]:
    r = quat_to_mat3((quat[0], quat[1], quat[2], quat[3]))
    # Columns: r[:, 0]*scale[0], r[:, 1]*scale[1], r[:, 2]*scale[2], pos
    return [
        r[0][0] * scale[0], r[1][0] * scale[0], r[2][0] * scale[0], 0.0,
        r[0][1] * scale[1], r[1][1] * scale[1], r[2][1] * scale[1], 0.0,
        r[0][2] * scale[2], r[1][2] * scale[2], r[2][2] * scale[2], 0.0,
        pos[0], pos[1], pos[2], 1.0,
    ]


def compose_ue_chain(links: list[dict]) -> tuple[list[float], tuple[float, float, float, float], list[float], list[float]]:
    """Compose UE AttachParent chain into (pos_cm, q_ue, scale_ue, last_or_composed_rot_deg)."""
    p = (0.0, 0.0, 0.0)
    q = (0.0, 0.0, 0.0, 1.0)
    s = (1.0, 1.0, 1.0)
    rot_deg = [0.0, 0.0, 0.0]
    for step in links:
        loc, angles, scl = step["trs"]
        abs_mask = step["absolute"]
        lq = ue_euler_to_quat(angles[0], angles[1], angles[2])
        scaled_local = (s[0] * loc[0], s[1] * loc[1], s[2] * loc[2])
        rp = q_rot_vec(q, scaled_local)
        np = (p[0] + rp[0], p[1] + rp[1], p[2] + rp[2])
        nq = q_normalize(q_mul(q, lq))
        ns = (s[0] * scl[0], s[1] * scl[1], s[2] * scl[2])
        p = tuple(loc) if (abs_mask & 1) else np  # type: ignore[assignment]
        q = lq if (abs_mask & 2) else nq
        s = tuple(scl) if (abs_mask & 4) else ns  # type: ignore[assignment]
        rot_deg = list(angles) if (abs_mask & 2 or len(links) == 1) else rot_deg
    return list(p), q, list(s), rot_deg


def fp_transform_dict(pos_cm: list[float], q_ue: tuple[float, float, float, float], scale_ue: list[float], rot_deg_ue: list[float] | None = None) -> dict:
    pos_m = ue_to_fp_point(pos_cm)
    quat_fp = ue_quat_to_fp(q_ue)
    scale_fp = ue_to_fp_scale(scale_ue)
    mat_fp = trs_to_col_major_mat4(pos_m, quat_fp, scale_fp)
    out = {
        "position_m": pos_m,
        "rotation_quat_fp": quat_fp,
        "scale_fp": scale_fp,
        "scale_ue": [float(x) for x in scale_ue],
        "matrix_fp": mat_fp,
    }
    if rot_deg_ue is not None:
        out["rotation_deg_ue"] = [float(x) for x in rot_deg_ue]
    return out


def mat4_mul_col(a: list[float], b: list[float]) -> list[float]:
    out = [0.0] * 16
    for col in range(4):
        for row in range(4):
            out[col * 4 + row] = sum(a[k * 4 + row] * b[col * 4 + k] for k in range(4))
    return out


def ue_instance_to_fp(comp_mat_ue: list[float], inst_ue: list[float]) -> dict:
    """Compose UE component transform (cm) with UE ISM instance column-major matrix (cm) into Foreplay meters."""
    total_ue = mat4_mul_col(comp_mat_ue, inst_ue)
    # Conjugate linear 3x3 by B_rot: M_fp_3x3 = B_rot * M_ue_3x3 * B_rot^T
    # Rows of M_ue_3x3 as 3x3: col c has entries total_ue[c*4 + r]
    m_ue = [
        [total_ue[0], total_ue[4], total_ue[8]],
        [total_ue[1], total_ue[5], total_ue[9]],
        [total_ue[2], total_ue[6], total_ue[10]],
    ]
    # B_rot * v = [v[1], v[2], -v[0]]
    # Conjugated 3x3:
    # row 0 = ( m_ue[1][1],  m_ue[1][2], -m_ue[1][0])
    # row 1 = ( m_ue[2][1],  m_ue[2][2], -m_ue[2][0])
    # row 2 = (-m_ue[0][1], -m_ue[0][2],  m_ue[0][0])
    m_fp = [
        [m_ue[1][1], m_ue[1][2], -m_ue[1][0]],
        [m_ue[2][1], m_ue[2][2], -m_ue[2][0]],
        [-m_ue[0][1], -m_ue[0][2], m_ue[0][0]],
    ]
    pos_m = ue_to_fp_point(total_ue[12:15])
    # Extract column norms and handedness sign
    c0 = (m_fp[0][0], m_fp[1][0], m_fp[2][0])
    c1 = (m_fp[0][1], m_fp[1][1], m_fp[2][1])
    c2 = (m_fp[0][2], m_fp[1][2], m_fp[2][2])
    sx = math.sqrt(sum(v * v for v in c0))
    sy = math.sqrt(sum(v * v for v in c1))
    sz = math.sqrt(sum(v * v for v in c2))
    det = (
        m_fp[0][0] * (m_fp[1][1] * m_fp[2][2] - m_fp[1][2] * m_fp[2][1])
        - m_fp[0][1] * (m_fp[1][0] * m_fp[2][2] - m_fp[1][2] * m_fp[2][0])
        + m_fp[0][2] * (m_fp[1][0] * m_fp[2][1] - m_fp[1][1] * m_fp[2][0])
    )
    if det < 0.0:
        sz = -sz
    r_mat = [
        [c0[0] / sx if sx else 1.0, c1[0] / sy if sy else 0.0, c2[0] / sz if sz else 0.0],
        [c0[1] / sx if sx else 0.0, c1[1] / sy if sy else 1.0, c2[1] / sz if sz else 0.0],
        [c0[2] / sx if sx else 0.0, c1[2] / sy if sy else 0.0, c2[2] / sz if sz else 1.0],
    ]
    q_fp = list(mat3_to_quat(r_mat))
    mat_fp = [
        m_fp[0][0], m_fp[1][0], m_fp[2][0], 0.0,
        m_fp[0][1], m_fp[1][1], m_fp[2][1], 0.0,
        m_fp[0][2], m_fp[1][2], m_fp[2][2], 0.0,
        pos_m[0], pos_m[1], pos_m[2], 1.0,
    ]
    return {
        "position_m": pos_m,
        "rotation_quat_fp": q_fp,
        "scale_fp": [sx, sy, sz],
        "matrix_fp": mat_fp,
    }


def cook_static_mesh(bundle: Bundle, i: int) -> tuple[bytes, int, int, bool, list[int], str]:
    """Cook one StaticMesh using the ue5 < 1010 bulk tail slice fix (`start + begin : start + length`)."""
    data, d, h, tags, _ = bundle.package(i)
    props = values({"properties": tags})
    models = props.get("SourceModels", [])
    require(models, "no_lod")
    index = values(models[0]).get("StaticMeshDescriptionBulkData")
    require(
        type(index) is int
        and 0 < index <= len(d.pkg["exports"])
        and object_class(d.pkg, d.pkg["exports"][index - 1][0]) == "StaticMeshDescriptionBulkData",
        "no_lod_bulk",
    )
    start, begin, end, length = export_range(h, d, index)
    tail_slice = data[start + begin : start + length] if d.version < 1010 else data[start + end : start + length]
    raw = bundle.unpack(payload(data, tail_slice))
    slots = []
    for mat in props.get("StaticMaterials", []):
        m = values(mat)
        names = {m[k].casefold() for k in ("ImportedMaterialSlotName", "MaterialSlotName") if k in m}
        slots.append((bundle.ref(d, m.get("MaterialInterface")), names))
    scale = next((t.get("value") for t in nested(models[0]) if t["name"] == "BuildScale3D" and "value" in t), [1.0] * 3)
    (out, tris, verts, uv), slots = geometry(raw, slots, scale), slots
    materials = [m for m, _ in slots]
    return bytes(out), tris, verts, uv, materials, bundle.by_id[i][0]


def write_all_meshes(bundle: Bundle, scene_dir: Path, resume: bool = False) -> tuple[dict, dict, Counter]:
    folder = scene_dir / "meshes"
    folder.mkdir(parents=True, exist_ok=True, mode=0o700)
    manifest = folder / "mesh-index.json"
    previous = json.loads(manifest.read_bytes()) if resume and manifest.exists() else {}
    records: dict[int, dict] = {}
    limits = basic_shape_bounds()
    stats: Counter = Counter()
    for i, (rel_path, _, digest, cls) in sorted(bundle.by_id.items()):
        if cls != "StaticMesh":
            continue
        old = previous.get(str(i), {})
        path = folder / f"{i}.fpm"
        reused = False
        if (
            resume
            and old.get("source") == digest.hex()
            and old.get("sha256")
            and path.is_file()
            and not path.is_symlink()
        ):
            raw_existing = path.read_bytes()
            if hashlib.sha256(raw_existing).hexdigest() == old["sha256"]:
                sec = validate_mesh(raw_existing, old)
                points = memoryview(raw_existing)[20 + 12 * sec : 20 + 12 * sec + 32 * old["vertices"]].cast("f")
                ue_bounds = [[fn(points[axis::8]) for axis in range(3)] for fn in (min, max)]
                del points
                limits[i] = ue_bounds
                records[i] = old
                stats.update(meshes=1, reused=1, vertices=old["vertices"], triangles=old["triangles"], bytes=len(raw_existing))
                reused = True
        if reused:
            continue
        out, tris, verts, uv, materials, src_path = cook_static_mesh(bundle, i)
        row = {
            "name": Path(src_path).stem,
            "path": src_path,
            "source": digest.hex(),
            "sha256": hashlib.sha256(out).hexdigest(),
            "vertices": verts,
            "triangles": tris,
            "uv": uv,
            "materials": materials,
        }
        sec = validate_mesh(out, row)
        row["sections"] = sec
        points = memoryview(out)[20 + 12 * sec : 20 + 12 * sec + 32 * verts].cast("f")
        ue_bounds = [[fn(points[axis::8]) for axis in range(3)] for fn in (min, max)]
        del points
        fp_corners = [ue_to_fp_point((x, y, z)) for x in (ue_bounds[0][0], ue_bounds[1][0]) for y in (ue_bounds[0][1], ue_bounds[1][1]) for z in (ue_bounds[0][2], ue_bounds[1][2])]
        row["bounds_ue_cm"] = ue_bounds
        row["bounds_fp_m"] = [
            [min(c[a] for c in fp_corners) for a in range(3)],
            [max(c[a] for c in fp_corners) for a in range(3)],
        ]
        publish(path, out)
        limits[i] = ue_bounds
        records[i] = row
        stats.update(meshes=1, vertices=verts, triangles=tris, bytes=len(out))
    publish(manifest, json.dumps(records, sort_keys=True, indent=2, allow_nan=False).encode() + b"\n")
    publish(scene_dir / "mesh-bounds.json", json.dumps(limits, sort_keys=True, indent=2, allow_nan=False).encode() + b"\n")
    return records, limits, stats


def extract_landscape(bundle: Bundle, owner: int, row: dict) -> dict:
    """Extract a UE Landscape + HeightmapTextures, supporting ue5 < 1010 and partial ocean-corner grids."""
    raw, decoder, h, _, _ = bundle.package(owner)
    nodes = row["objects"]
    actor = next(n for n in nodes if n["class"] == "Landscape")
    props = attrs(actor)
    transform = attrs(nodes[props["RootComponent"] - 1])
    position = transform.get("RelativeLocation", [0.0, 0.0, 0.0])
    rotation = transform.get("RelativeRotation", [0.0, 0.0, 0.0])
    scale = transform.get("RelativeScale3D", [1.0, 1.0, 1.0])
    require(not any(rotation) and min(scale) > 0, "non_axis_aligned_landscape")
    q = props["ComponentSizeQuads"]
    sub = props["SubsectionSizeQuads"]
    tiles = [attrs(nodes[i - 1]) for i in props["LandscapeComponents"]]
    require(0 < q <= 2048 and 0 < len(tiles) <= 65535, "invalid_landscape_grid")
    lx = min(t.get("SectionBaseX", 0) for t in tiles)
    ly = min(t.get("SectionBaseY", 0) for t in tiles)
    width = max(t.get("SectionBaseX", 0) for t in tiles) + q + 1 - lx
    height = max(t.get("SectionBaseY", 0) for t in tiles) + q + 1 - ly
    require(4 <= width * height <= MAX_CELLS, "landscape_too_large")
    field = array.array("H", [0]) * (width * height)
    valid = bytearray(width * height)
    textures: dict[int, tuple[int, int, bytes]] = {}
    stats: Counter = Counter()
    offsets = [texel(x, sub, q) for x in range(q + 1)]
    present_tiles = []
    for tile in tiles:
        require(tile["SubsectionSizeQuads"] == sub and tile["ComponentSizeQuads"] == q, "inconsistent_component")
        tex = tile["HeightmapTexture"]
        require(0 < tex <= len(nodes) and nodes[tex - 1]["class"] == "Texture2D", "wrong_heightmap")
        if tex not in textures:
            start, a, b, size = export_range(h, decoder, tex)
            image = values({"properties": properties(decoder, Reader(raw, start + a, start + b))})
            w, v = image["ImportedSize"]
            require(min(w, v) > 0 and w * v <= MAX_CELLS, "bad_texture_size")
            tail = raw[start + (a if decoder.version < 1010 else b) : start + size]
            layer = bundle.unpack(payload(raw, tail))
            require(len(layer) >= 4 * w * v, "short_height_image")
            info = values(image["Source"])
            require(info["Format"] == "TSF_BGRA8", "heightmap_needs_bgra8")
            mip = layer[: 4 * w * v]
            comp_fmt = info.get("CompressionFormat", "TSCF_None")
            if comp_fmt == "TSCF_UEDELTA":
                mip = bgra_delta(mip, w, v)
                stats["delta_images"] += 1
            elif comp_fmt != "TSCF_None":
                raise ValueError(f"Unknown landscape encoding: {comp_fmt}")
            textures[tex] = (w, v, mip)
        w, v, layer = textures[tex]
        u0, v0 = tile["HeightmapScaleBias"][2:4]
        ox, oy = round(w * u0), round(v * v0)
        require(0 <= ox < w - offsets[-1] and 0 <= oy < v - offsets[-1], "height_tile_exceeds_mip_zero")
        sbx = tile.get("SectionBaseX", 0)
        sby = tile.get("SectionBaseY", 0)
        present_tiles.append([sbx // q, sby // q])
        x0, y0 = sbx - lx, sby - ly
        low, high = 65535, 0
        for j, ty in enumerate(offsets):
            base = (ty + oy) * w + ox
            index = (j + y0) * width + x0
            for i, tx in enumerate(offsets):
                slot = index + i
                b_off = (base + tx) * 4
                val = layer[b_off + 2] * 256 + layer[b_off + 1]
                if valid[slot]:
                    require(field[slot] == val, "mismatched_seam_height")
                    stats["seam_checks"] += 1
                field[slot] = val
                valid[slot] = 1
                if val < low:
                    low = val
                if val > high:
                    high = val
        box = tile.get("CachedLocalBox")
        if box:
            require(
                box["min"][2] - 0.01 <= (low - 32768) / 128.0
                and (high - 32768) / 128.0 <= box["max"][2] + 0.01,
                "height_outside_cooked_bounds",
            )
            stats["range_checks"] += 1

    valid_samples = sum(valid)
    has_holes = valid_samples < width * height
    sx, sy = props.get("SectionBase", [0, 0])
    origin_ue = [
        float(position[0] + (lx - sx) * scale[0]),
        float(position[1] + (ly - sy) * scale[1]),
        float(position[2]),
    ]
    origin_fp = ue_to_fp_point(origin_ue)
    scale_ue = [float(x) for x in scale]
    if sys.byteorder != "little":
        field.byteswap()
    raw_u16 = field.tobytes()
    fpl_bytes = HEAD.pack(MAGIC, origin_ue[0], origin_ue[1], origin_ue[2], scale_ue[0], scale_ue[1], scale_ue[2], width, height) + raw_u16

    # Compute exact valid world bounds in Foreplay Y-up meters
    y_vals = [
        origin_fp[1] + (field[idx] - 32768.0) / 128.0 * scale_ue[2] * 0.01
        for idx, ok in enumerate(valid)
        if ok
    ]
    z_min = origin_fp[2] - (width - 1) * scale_ue[0] * 0.01
    z_max = origin_fp[2]
    x_min = origin_fp[0]
    x_max = origin_fp[0] + (height - 1) * scale_ue[1] * 0.01

    return {
        "map_path": row["path"],
        "map_name": Path(row["path"]).stem,
        "map_id": owner,
        "width": width,
        "height": height,
        "total_samples": width * height,
        "valid_samples": valid_samples,
        "has_holes": has_holes,
        "tile_count": len(tiles),
        "component_size_quads": q,
        "subsection_size_quads": sub,
        "present_tiles": sorted(present_tiles),
        "textures": len(textures),
        "delta_images": stats["delta_images"],
        "seam_checks": stats["seam_checks"],
        "seam_errors": 0,
        "origin_ue_cm": origin_ue,
        "scale_ue_cm": scale_ue,
        "origin_fp_m": origin_fp,
        "step_fp_m": {
            "x_per_row": scale_ue[1] * 0.01,
            "z_per_col": -scale_ue[0] * 0.01,
            "y_quant_m": scale_ue[2] / 128.0 * 0.01,
        },
        "bounds_fp_m": {
            "min": [x_min, min(y_vals), z_min],
            "max": [x_max, max(y_vals), z_max],
        },
        "field": field,
        "valid": valid,
        "fpl_bytes": fpl_bytes,
    }


def write_terrain_files(bundle: Bundle, map_rows: dict[str, tuple[int, dict]], scene_dir: Path) -> dict[str, dict]:
    """Extract all 4 UE Landscapes and write terrain.fpl + terrain_*.json outputs."""
    targets = {
        "Demo/Maps/FluxWaterfallMap.umap": ("terrain.fpl", "terrain_waterfall.json", True),
        "Demo/Maps/FluxBeachMap.umap": ("terrain_beach.fpl", "terrain_beach.json", True),
        "Demo/Maps/FluxIslandMap.umap": ("terrain_island.fpl", "terrain_island.json", True),
        "Demo/Maps/FluxCoastlineMap.umap": ("terrain_coastline.fpl", "terrain_coastline.json", False),
    }
    summaries: dict[str, dict] = {}
    for map_path, (fpl_name, json_name, embed_heights) in targets.items():
        owner, row = map_rows[map_path]
        ext = extract_landscape(bundle, owner, row)
        fpl_bytes = ext.pop("fpl_bytes")
        field = ext.pop("field")
        valid = ext.pop("valid")
        origin_y_m = ext["origin_fp_m"][1]
        y_scale_m = ext["scale_ue_cm"][2] * 0.01 / 128.0

        fpl_path = scene_dir / fpl_name
        publish(fpl_path, fpl_bytes)
        fpl_sha = hashlib.sha256(fpl_bytes).hexdigest()

        meta = {
            "schema": "foreplay.fluid_flux_terrain/1",
            "fpl_file": fpl_name,
            "fpl_sha256": fpl_sha,
            "fpl_bytes": len(fpl_bytes),
            **ext,
        }
        if embed_heights:
            meta["heights_m"] = [
                round(origin_y_m + (field[idx] - 32768.0) * y_scale_m, 5) if valid[idx] else None
                for idx in range(ext["total_samples"])
            ]
        publish(
            scene_dir / json_name,
            json.dumps(meta, sort_keys=True, separators=(",", ":"), allow_nan=False).encode(),
        )
        summaries[map_path] = {
            "json_file": json_name,
            "fpl_file": fpl_name,
            "fpl_sha256": fpl_sha,
            "width": ext["width"],
            "height": ext["height"],
            "valid_samples": ext["valid_samples"],
            "total_samples": ext["total_samples"],
            "has_holes": ext["has_holes"],
            "tile_count": ext["tile_count"],
            "textures": ext["textures"],
            "seam_checks": ext["seam_checks"],
            "seam_errors": 0,
            "bounds_fp_m": ext["bounds_fp_m"],
        }
    return summaries


def resolve_mesh_info(dst: str, by_pkg: dict[str, int], mesh_index: dict[int, dict]) -> tuple[int, str | None]:
    if not dst:
        return 0, None
    mid = by_pkg.get(dst, 0)
    if mid and mid in mesh_index:
        return mid, f"meshes/{mid}.fpm"
    if dst in ENGINE_SHAPES:
        return ENGINE_SHAPES[dst], None
    return 0, None


def extract_flux_payload(row: dict, actor: dict, children: list[dict], comp_chain_fn, by_pkg: dict[str, int], mesh_index: dict[int, dict]) -> dict | None:
    """Extract clean simulation, coastline, ocean wave, surface, modifier, and Niagara settings."""
    cls = actor["class"]
    if not (cls.startswith(("BP_Flux", "BP_BreakableDam", "BP_SDF")) or cls in ("Landscape", "DirectionalLight", "PlayerStart")):
        return None
    objs = row["objects"]
    p = attrs(actor)
    info: dict = {}

    # Simulation / Surface / Ocean / Coastline / Dam / Rotator actor-level parameters
    cm_scalar_keys = ("AreaWorldPixelSize", "AreaWorldHeight", "CoastWidth", "OceanWaveLength", "OceanWaveHeight", "OceanWaveRange", "OceanWaveFalloff", "Radius")
    cm_vec2_keys = ("AreaWorldSize",)
    cm_vec3_keys = ("DomainSize", "ExtendVolumeSize", "AudioExtendDistance")
    direct_keys = (
        "AreaResolution", "AreaWorldSlope", "SlopeScale", "SimulationDeltaTime",
        "IterationsPerSecond", "IterationsPerFrameMax", "IterationsAccumulatedMax",
        "Friction", "Damping", "VelocityLimit", "AccelerationLimit", "FluidTransportLimit",
        "EvaporationHeight", "FoamFadeSpeed", "FoamShallowDepth", "FoamShallowGenerate",
        "FoamWaveGenerate", "WetmapDryingSpeed", "WetmapDryingDelay", "SurfaceSmoothing",
        "RuntimeCaptureDelay", "HeightWetFloatPrecision", "HeightmapFloatPrecision",
        "InfiniteGridLevelsOver", "InfiniteGridLevelsUnder", "InfiniteGridMeshScale",
        "OceanWaveWindDirection", "OceanWaveWindDrag", "OceanWaveAnimationSpeed",
        "OceanWaveDetails", "PlayerStartTag",
        "ComponentSizeQuads", "SubsectionSizeQuads", "NumSubsections", "LandscapeGuid",
    )
    for k in direct_keys:
        if k in p:
            info[k] = simple(p[k])
    for k in cm_scalar_keys:
        if k in p and isinstance(p[k], (int, float)):
            info[k + "_m"] = float(p[k]) * 0.01
    for k in cm_vec2_keys:
        if k in p and isinstance(p[k], list) and len(p[k]) == 2:
            info[k + "_m"] = [float(p[k][1]) * 0.01, float(p[k][0]) * 0.01]
            info[k + "_ue_cm"] = simple(p[k])
    for k in cm_vec3_keys:
        if k in p and isinstance(p[k], list) and len(p[k]) == 3:
            info[k + "_m"] = [float(p[k][1]) * 0.01, float(p[k][2]) * 0.01, float(p[k][0]) * 0.01]
            info[k + "_ue_cm"] = simple(p[k])

    for k in ("SimulationState", "CoastlineState"):
        ref_id = p.get(k)
        if isinstance(ref_id, int) and 0 < ref_id <= len(objs):
            sp = attrs(objs[ref_id - 1])
            state_out = {}
            for sk in ("Resolution", "Iteration", "IterationsPerSecond", "IterationDeltaTime", "WorldPixelSize", "CoastWidth", "EncodeVelocityMax", "EncodeHeightMax", "CaptureOffset", "AreaBlend", "Static"):
                if sk in sp:
                    state_out[sk] = simple(sp[sk])
            if "AreaLocation" in sp and isinstance(sp["AreaLocation"], list):
                state_out["AreaLocation_m"] = ue_to_fp_point(sp["AreaLocation"])
            if "AreaSize" in sp and isinstance(sp["AreaSize"], list):
                state_out["AreaSize_m"] = [float(sp["AreaSize"][1]) * 0.01, float(sp["AreaSize"][2]) * 0.01, float(sp["AreaSize"][0]) * 0.01]
            info[k] = state_out
        elif isinstance(ref_id, int) and ref_id < 0:
            info[k + "_package"] = packname(row, ref_id)

    for k in ("TargetStaticMesh", "BaseColorPreset", "PainterColorPreset"):
        ref_id = p.get(k)
        if isinstance(ref_id, int) and ref_id < 0:
            pkg = packname(row, ref_id)
            info[k] = pkg
            if k == "TargetStaticMesh":
                mid, mfile = resolve_mesh_info(pkg, by_pkg, mesh_index)
                info["TargetMeshId"] = mid
                info["TargetMeshFile"] = mfile

    # Child component overrides (modifiers, Niagara, DirectionalLight, splines)
    child_records = []
    for c in children:
        ck = c["class"]
        if not (
            "Modifier" in ck
            or "NiagaraComponent" == ck
            or "DirectionalLightComponent" == ck
            or "SplineComponent" == ck
            or "Flux" in ck
        ):
            continue
        cp = attrs(c)
        c_rec: dict = {"id": c["id"], "name": c["name"], "class": ck}
        if "AttachParent" in cp or "RelativeLocation" in cp or "RelativeScale3D" in cp:
            pos_cm, q_ue, scl_ue, rot_deg = compose_ue_chain(comp_chain_fn(c["id"]))
            c_rec["transform"] = fp_transform_dict(pos_cm, q_ue, scl_ue, rot_deg)
        for ck_field in ("Shape", "Mode", "Edge", "Intensity", "Duration", "Volume", "Velocity", "MinVelocity", "VelocityScale", "WaveCalming", "SpawnRate", "Radius", "Asset", "Material", "bAffectsWorld"):
            if ck_field in cp:
                val = cp[ck_field]
                if ck_field in ("Asset", "Material") and isinstance(val, int) and val < 0:
                    c_rec[ck_field] = packname(row, val)
                else:
                    c_rec[ck_field] = simple(val)
        if len(c_rec) > 3:
            child_records.append(c_rec)
    if child_records:
        info["components"] = child_records
    return info or None


def compile_world(
    root: Path,
    db: sqlite3.Connection,
    mesh_index: dict[int, dict],
    terrain_summaries: dict[str, dict],
    expected_prop_sha: str,
    expected_db_sha: str,
) -> dict:
    files = {
        r[1]: {"id": r[0], "path": r[1], "package": r[2], "class": r[3], "size": r[4], "sha256": r[5]}
        for r in db.execute("SELECT id, path, package, class, size, sha256 FROM files")
    }
    by_pkg = {v["package"].casefold(): v["id"] for v in files.values() if v["package"]}

    # Pass 1: index Blueprint SCS templates + verify uncompressed properties sha256
    tmpl_stats: Counter = Counter()
    templates = Templates(tmpl_stats)
    map_rows: list[dict] = []
    sha = hashlib.sha256()
    with gzip.open(ARCHIVE / "properties/properties.jsonl.gz", "rb") as stream:
        for line in stream:
            sha.update(line)
            header = line[:500]
            if b'"primary":"Blueprint"' in header:
                templates.index(json.loads(line))
            elif b'.umap"' in header:
                row = json.loads(line)
                if row["path"].endswith(".umap"):
                    map_rows.append(row)
    require(sha.hexdigest() == expected_prop_sha, "stale_properties_sha256")
    require(len(map_rows) == 12, "expected_12_umaps")

    counts: Counter = Counter()
    unresolved_meshes: Counter = Counter()
    maps_out = []

    for row in sorted(map_rows, key=lambda r: files[r["path"]]["id"]):
        finfo = files[row["path"]]
        mid = finfo["id"]
        src_file = (root / finfo["path"]).resolve()
        require(src_file.is_relative_to(root) and src_file.is_file(), "bad_map_path")
        require(src_file.stat().st_size == finfo["size"], "map_size_changed")
        raw = src_file.read_bytes()
        require(hashlib.sha256(raw).digest() == finfo["sha256"], "map_sha256_mismatch")

        objs = row["objects"]
        level = next(n for n in objs if n["class"] == "Level" and n["name"] == "PersistentLevel")
        active = ordered_actors(native_tail(raw, level), objs, level["id"], row["imports"])

        grouped = defaultdict(list)
        for node in objs:
            if node["outer"] in active and ("Component" in node["class"] or "RelativeLocation" in attrs(node)):
                grouped[node["outer"]].append(node)

        bound: dict[int, dict] = {}
        for aid, parts in grouped.items():
            bound.update(templates.bind(row, objs[aid - 1], parts))

        chain_cache: dict[int, list[dict]] = {}

        def chain(cid: int, seen: set[int] | None = None) -> list[dict]:
            if cid in chain_cache:
                return chain_cache[cid]
            require(0 < cid <= len(objs), "missing_attach_parent")
            seen = set() if seen is None else seen
            require(cid not in seen and len(seen) < 128, "cyclic_attachment")
            n = objs[cid - 1]
            p = {**attrs(n), **bound.get(cid, {})}
            parent = p.get("AttachParent", 0)
            anc = chain(parent, seen | {cid}) if parent > 0 else []
            trs = [
                p.get("RelativeLocation", IDENTITY),
                p.get("RelativeRotation", IDENTITY),
                p.get("RelativeScale3D", ONE),
            ]
            mask = sum((1 << j) for j, k in enumerate(("bAbsoluteLocation", "bAbsoluteRotation", "bAbsoluteScale")) if p.get(k))
            chain_cache[cid] = anc + [{"trs": trs, "absolute": mask}]
            return chain_cache[cid]

        map_counts: Counter = Counter()
        actors_out = []

        for aid in active:
            actor = objs[aid - 1]
            p = attrs(actor)
            cls = actor["class"]
            root_comp = p.get("RootComponent", 0)
            if root_comp <= 0 and grouped[aid]:
                choices = [
                    v for v in grouped[aid]
                    if not attrs(v).get("AttachParent")
                    and ("RelativeLocation" in attrs(v) or v["class"] in {"SceneComponent", "StaticMeshComponent", "CapsuleComponent"})
                ]
                if len(choices) == 1:
                    root_comp = choices[0]["id"]

            if root_comp > 0:
                a_pos_cm, a_q_ue, a_scl_ue, a_rot_deg = compose_ue_chain(chain(root_comp))
            else:
                a_pos_cm, a_q_ue, a_scl_ue, a_rot_deg = IDENTITY[:], (0.0, 0.0, 0.0, 1.0), ONE[:], IDENTITY[:]

            parts_out = []
            for comp in grouped[aid]:
                cp_raw = attrs(comp)
                cp_bound = bound.get(comp["id"], {})
                cp = {**cp_bound, **cp_raw}
                ck = comp["class"]
                is_ism = "InstancedStaticMesh" in ck or ck.endswith("ISMComponent")
                is_spline = "SplineMesh" in ck
                if not ("StaticMeshComponent" in ck or is_ism or is_spline or "StaticMesh" in cp):
                    continue
                if isinstance(cp.get("StaticMesh"), int) and cp["StaticMesh"] > 0:
                    continue

                mesh_src = cp_bound.get("StaticMesh") if isinstance(cp_bound.get("StaticMesh"), str) else ""
                if isinstance(cp_raw.get("StaticMesh"), int) and cp_raw["StaticMesh"] < 0:
                    mesh_src = packname(row, cp_raw["StaticMesh"])
                mesh_id, mesh_file = resolve_mesh_info(mesh_src, by_pkg, mesh_index)
                if mesh_src and not mesh_id:
                    unresolved_meshes[mesh_src] += 1

                override_mats = []
                if isinstance(cp_raw.get("OverrideMaterials"), list):
                    override_mats = [by_pkg.get(packname(row, m), 0) for m in cp_raw["OverrideMaterials"]]
                elif isinstance(cp_bound.get("OverrideMaterials"), list):
                    override_mats = [by_pkg.get(m, 0) for m in cp_bound["OverrideMaterials"]]

                c_pos_cm, c_q_ue, c_scl_ue, c_rot_deg = compose_ue_chain(chain(comp["id"]))
                c_transform = fp_transform_dict(c_pos_cm, c_q_ue, c_scl_ue, c_rot_deg)

                instances_out = None
                if is_ism:
                    built = cp_raw.get("NumBuiltInstances", 0)
                    raw_mats = decode_instances(native_tail(raw, comp), built)
                    comp_mat_ue = trs_to_col_major_mat4(c_pos_cm, list(c_q_ue), c_scl_ue)
                    instances_out = [ue_instance_to_fp(comp_mat_ue, m) for m in raw_mats]
                    map_counts["ism_components"] += 1
                    map_counts["ism_instances"] += len(instances_out)

                spline_out = None
                if is_spline and "SplineParams" in cp_raw:
                    sp = simple(cp_raw["SplineParams"])
                    spline_out = {
                        "start_pos_m": ue_to_fp_point(sp["StartPos"]),
                        "end_pos_m": ue_to_fp_point(sp["EndPos"]),
                        "start_tangent_m": ue_to_fp_vec_m(sp["StartTangent"]),
                        "end_tangent_m": ue_to_fp_vec_m(sp["EndTangent"]),
                        "start_scale": sp.get("StartScale", [1.0, 1.0]),
                        "end_scale": sp.get("EndScale", [1.0, 1.0]),
                        "forward_axis": str(cp_raw.get("ForwardAxis", "ESplineMeshAxis::X")).split("::")[-1],
                        "spline_up_dir_fp": ue_to_fp_dir(simple(cp_raw.get("SplineUpDir", [0.0, 0.0, 1.0]))),
                        "spline_boundary_min_m": float(cp_raw.get("SplineBoundaryMin", 0.0)) * 0.01,
                        "spline_boundary_max_m": float(cp_raw.get("SplineBoundaryMax", 0.0)) * 0.01,
                        "smooth_interp_roll_scale": bool(cp_raw.get("bSmoothInterpRollScale", False)),
                    }
                    map_counts["spline_mesh_components"] += 1

                hidden = bool(
                    cp.get("bHiddenInGame", False)
                    or not cp.get("bVisible", True)
                    or not cp.get("bRenderInMainPass", True)
                    or cp.get("bIsEditorOnly", False)
                )
                body = cp.get("BodyInstance", {})
                if isinstance(body, dict) and "properties" in body:
                    body = simple(body)
                collision = (
                    isinstance(body, dict)
                    and body.get("CollisionProfileName", "") not in ("NoCollision", "OverlapAll", "OverlapAllDynamic", "Trigger")
                    and "NoCollision" not in str(body.get("CollisionEnabled", ""))
                )

                parts_out.append({
                    "id": comp["id"],
                    "name": comp["name"],
                    "class": ck,
                    "mesh_id": mesh_id,
                    "mesh_file": mesh_file,
                    "mesh_source": mesh_src,
                    "materials": override_mats,
                    "hidden": hidden,
                    "collision": bool(collision),
                    "transform": c_transform,
                    "instances": instances_out,
                    "spline": spline_out,
                })
                map_counts["mesh_parts"] += 1

            if cls == "StaticMeshActor":
                map_counts["static_mesh_actors"] += 1
            elif cls == "Landscape":
                map_counts["landscapes"] += 1
            elif "SimulationDomain" in cls:
                map_counts["simulation_domains"] += 1
            elif "CoastlineDomain" in cls:
                map_counts["coastline_domains"] += 1
            elif "OceanWave" in cls:
                map_counts["ocean_waves"] += 1
            elif "FluxSurface" in cls:
                map_counts["flux_surfaces"] += 1
            elif "FluxModifier" in cls:
                map_counts["flux_modifiers"] += 1
            elif "FluxNiagara" in cls:
                map_counts["niagara_actors"] += 1
            elif "Flux" in cls:
                map_counts["other_flux_actors"] += 1

            flux_data = extract_flux_payload(row, actor, grouped[aid], chain, by_pkg, mesh_index)
            actor_rec = {
                "id": aid,
                "owner": mid,
                "class": cls,
                "name": actor["name"],
                "label": p.get("ActorLabel", actor["name"]),
                "guid": p.get("ActorGuid", ""),
                "hidden": bool(p.get("bHidden", False) or p.get("bIsEditorOnlyActor", False)),
                "tags": simple(p.get("Tags", [])),
                "transform": fp_transform_dict(a_pos_cm, a_q_ue, a_scl_ue, a_rot_deg),
                "parts": parts_out,
            }
            if flux_data is not None:
                actor_rec["flux"] = flux_data
            actors_out.append(actor_rec)

        map_counts["actors"] = len(actors_out)
        counts.update(map_counts)
        maps_out.append({
            "id": mid,
            "name": Path(finfo["path"]).stem,
            "path": finfo["path"],
            "source": finfo["package"],
            "ue5_version": row["version"],
            "counts": dict(sorted(map_counts.items())),
            "terrain": terrain_summaries.get(finfo["path"]),
            "actors": actors_out,
        })

    counts["maps"] = len(maps_out)
    mesh_catalog = {
        str(k): {"file": f"meshes/{k}.fpm", "name": v["name"], "path": v["path"], "triangles": v["triangles"], "vertices": v["vertices"]}
        for k, v in sorted(mesh_index.items())
    }
    return {
        "schema": "foreplay.fluid_flux_world/1",
        "coordinate_system": {
            "name": "foreplay_y_up_meters",
            "axis_mapping": "[UE.Y*0.01, UE.Z*0.01, -UE.X*0.01]",
            "fpm_vertices": "FPUE5MSH vertices are raw UE cm Z-up; apply [UE.Y*0.01, UE.Z*0.01, -UE.X*0.01] before multiplying by matrix_fp",
        },
        "database_sha256": expected_db_sha,
        "property_sha256": expected_prop_sha,
        "meshes_dir": "meshes",
        "mesh_catalog": mesh_catalog,
        "counts": dict(sorted(counts.items())),
        "unresolved_engine_meshes": dict(sorted(unresolved_meshes.items())),
        "maps": maps_out,
    }


def verify_scene(db: sqlite3.Connection, scene_dir: Path, expected_prop_sha: str, expected_db_sha: str) -> dict:
    """Offline source-free integrity check over all extracted meshes, world.json, and terrain."""
    meshes_dir = scene_dir / "meshes"
    mesh_index = {int(k): v for k, v in json.loads((meshes_dir / "mesh-index.json").read_bytes()).items()}
    mesh_bounds = {int(k): v for k, v in json.loads((scene_dir / "mesh-bounds.json").read_bytes()).items()}

    db_meshes = {
        i: sha
        for i, sha, cls in db.execute("SELECT id, sha256, class FROM files WHERE class='StaticMesh'")
    }
    require(set(mesh_index) == set(db_meshes), "mesh_coverage_mismatch")
    require(set(db_meshes).issubset(set(mesh_bounds)), "mesh_bounds_coverage")

    mesh_stats: Counter = Counter()
    for mid, row in mesh_index.items():
        require(row["source"] == db_meshes[mid].hex(), "mesh_source_sha_mismatch")
        fpm_path = meshes_dir / f"{mid}.fpm"
        require(fpm_path.is_file() and not fpm_path.is_symlink(), "missing_fpm")
        raw = fpm_path.read_bytes()
        require(hashlib.sha256(raw).hexdigest() == row["sha256"], "fpm_sha256_mismatch")
        sec = validate_mesh(raw, row)
        points = memoryview(raw)[20 + 12 * sec : 20 + 12 * sec + 32 * row["vertices"]].cast("f")
        computed = [[fn(points[axis::8]) for axis in range(3)] for fn in (min, max)]
        del points
        require(mesh_bounds[mid] == computed, "mesh_bounds_mismatch")
        mesh_stats.update(meshes=1, vertices=row["vertices"], triangles=row["triangles"], sections=sec, bytes=len(raw))

    world = json.loads((scene_dir / "world.json").read_bytes())
    require(world["schema"] == "foreplay.fluid_flux_world/1", "world_schema")
    require(world["database_sha256"] == expected_db_sha and world["property_sha256"] == expected_prop_sha, "world_provenance")
    db_maps = {i for i, in db.execute("SELECT id FROM files WHERE class='World'")}
    require({m["id"] for m in world["maps"]} == db_maps and len(world["maps"]) == 12, "world_map_coverage")

    checked_parts = 0
    checked_instances = 0
    for m in world["maps"]:
        seen_ids = set()
        for a in m["actors"]:
            require(a["id"] not in seen_ids, "duplicate_actor_id")
            seen_ids.add(a["id"])
            require(len(a["transform"]["matrix_fp"]) == 16 and all(map(math.isfinite, a["transform"]["matrix_fp"])), "bad_actor_matrix")
            for p in a["parts"]:
                checked_parts += 1
                if p["mesh_file"] is not None:
                    require((scene_dir / p["mesh_file"]).is_file(), "missing_part_mesh_file")
                    require(p["mesh_id"] in mesh_index, "missing_part_mesh_id")
                if p["instances"] is not None:
                    for inst in p["instances"]:
                        checked_instances += 1
                        require(len(inst["matrix_fp"]) == 16 and all(map(math.isfinite, inst["matrix_fp"])), "bad_inst_matrix")
        if m["terrain"] is not None:
            t = m["terrain"]
            fpl_raw = (scene_dir / t["fpl_file"]).read_bytes()
            require(hashlib.sha256(fpl_raw).hexdigest() == t["fpl_sha256"], "terrain_fpl_sha")
            magic, *basis, w, h = HEAD.unpack_from(fpl_raw)
            require(magic == MAGIC and (w, h) == (t["width"], t["height"]) and len(fpl_raw) == HEAD.size + 2 * w * h, "terrain_fpl_format")
            tjson = json.loads((scene_dir / t["json_file"]).read_bytes())
            require(tjson["fpl_sha256"] == t["fpl_sha256"] and tjson["seam_errors"] == 0, "terrain_json_mismatch")
            if "heights_m" in tjson:
                require(len(tjson["heights_m"]) == w * h, "terrain_heights_len")

    return {
        "meshes": dict(mesh_stats),
        "world_counts": world["counts"],
        "checked_parts": checked_parts,
        "checked_instances": checked_instances,
        "terrain_maps": sum(1 for m in world["maps"] if m["terrain"] is not None),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_UE_ROOT, help="Read-only UE FluidFlux Content root.")
    parser.add_argument("--codec", type=Path, default=DEFAULT_CODEC, help="foreplay-surface-codec binary.")
    parser.add_argument("--scene-dir", type=Path, default=SCENE_DIR, help="Output scene directory.")
    parser.add_argument("--resume", action="store_true", help="Reuse digest-matched cooked .fpm meshes.")
    parser.add_argument("--verify", action="store_true", help="Run offline verification only without UE source.")
    args = parser.parse_args()

    require(sys.byteorder == "little", "little_endian_required")
    db_path = ARCHIVE / "reference/index.sqlite"
    expected_db_sha = json.loads(INDEX_RECEIPT.read_bytes())["database"]["sha256"]
    expected_prop_sha = json.loads(PROP_RECEIPT.read_bytes())["uncompressed_sha256"]
    with db_path.open("rb") as f:
        require(hashlib.file_digest(f, "sha256").hexdigest() == expected_db_sha, "index_sqlite_digest")

    scene_dir = args.scene_dir.resolve()
    require(scene_dir.is_relative_to(ARCHIVE.resolve()) and not scene_dir.is_symlink(), "unsafe_scene_dir")

    with closing(sqlite3.connect(db_path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
        if not args.verify:
            root = args.root.expanduser().resolve()
            codec = args.codec.expanduser().resolve()
            require(root.is_dir() and codec.is_file(), "missing_root_or_codec")
            scene_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
            bundle = Bundle("fluid-flux", root, codec, db)

            mesh_index, _, mesh_stats = write_all_meshes(bundle, scene_dir, resume=args.resume)

            map_rows: dict[str, tuple[int, dict]] = {}
            by_path = {p: i for i, p in db.execute("SELECT id, path FROM files WHERE class='World'")}
            with gzip.open(ARCHIVE / "properties/properties.jsonl.gz", "rb") as stream:
                for line in stream:
                    if b'.umap"' in line[:500]:
                        row = json.loads(line)
                        if row["path"] in by_path:
                            map_rows[row["path"]] = (by_path[row["path"]], row)

            terrain_summaries = write_terrain_files(bundle, map_rows, scene_dir)
            world = compile_world(root, db, mesh_index, terrain_summaries, expected_prop_sha, expected_db_sha)
            world_bytes = json.dumps(world, sort_keys=True, separators=(",", ":"), allow_nan=False, ensure_ascii=False).encode()
            publish(scene_dir / "world.json", world_bytes)

        summary = verify_scene(db, scene_dir, expected_prop_sha, expected_db_sha)
    print(json.dumps(summary, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
