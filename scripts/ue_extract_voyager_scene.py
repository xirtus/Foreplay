#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Headless UE5 VoyagerThirdPersonShooter extractor (`port_mounts/port-archives/voyager-fps/scene/`).

Extracts:
  1. All 436 readable StaticMeshes -> `scene/meshes/<id>.fpm` (`FPUE5MSH`),
     validated with `ue_surface_mesh.validate_mesh`, plus `mesh-index.json` & `mesh-bounds.json`.
  2. All 99 readable SkeletalMeshes -> `scene/skeletal/<id>.fpa` (`FPSKIN01` / `FPSKIN02`),
     plus `skeletal-index.json`.
  3. All 22 `.umap` levels -> `scene/world.json` with every StaticMeshActor, HISM/ISM,
     SkeletalMeshActor/Blueprint character/weapon, PlayerStart, spawner, destructible,
     light, and trigger transform converted to Foreplay Y-up meters
     `[UE.Y * 0.01, UE.Z * 0.01, -UE.X * 0.01]`.

UE 5.x (package version `1013`) quirks handled cleanly without modifying shared runtime crates:
  - No `EXCLUDED` weapon/combat filter (Voyager IS a shooter).
  - Reads `FObjectImport` `FName::Number` (`<7i`) directly from raw `.uasset`/`.umap` headers
    so numbered asset imports (`SM_NYC_Sidewalks_Straight_3`, `SM_Hallway_Floor_600`,
    `SM_DemoDivider_1`, `SM_Frame_1`, `SM_Vase_1`, `SM_Keypad_Key_10..11`, `BP_Trahbag_2..4`)
    resolve with zero missing `/Game/` meshes.
  - Allows sparse `PolygonGroups` (`holes > 0`) when `Vertices`/`VertexInstances`/`Triangles`
    have `holes == 0` and every triangle's `PolygonGroupIndex` is valid (`SM_SubwayEntranceSide_01`,
    `SM_SubwayPit2x_01`, `SKM_TwinBlast_ActionHero`).
  - Reads 24-byte `FMeshUVChannelInfo` in `FSkeletalMaterial` (UE `1013` omits the 4-byte
    `OverlayMaterialInterface` present in UE `1018`), raises the `Vertices` attribute cap
    to 512 for morph-target meshes (`SKM_Echo`), supports optional UVs (`_UCX` collision rigs),
    falls back to root-bone rigid weight `(65535,)` for unskinned static weapon vertices
    (`SK_AssaultRifle`), and handles renamed single-slot `PolygonGroups` (`m_med_nrw_body`).

Supports offline `--verify` with zero UE source bytes or codec binary required.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import closing
import gzip
import hashlib
import json
import math
from pathlib import Path
import re
import sqlite3
import struct
import sys

from ue_actor_mount import weights
from ue_city_properties import Reader, Unsupported, nested, object_class, require, values
from ue_hyper_world import (
    IDENTITY,
    ONE,
    SHAPES,
    attrs,
    decode_instances,
    native_tail,
    ordered_actors,
    simple,
)
from ue_port_archive import decode
from ue_surface_mesh import (
    VERTEX,
    Bundle,
    attributes,
    bounds as basic_shape_bounds,
    count,
    description,
    name_channel,
    payload,
    publish,
    validate_mesh,
)
from ue_surface_nodes import export_range

REPO = Path(__file__).resolve().parents[1]
ARCHIVE = REPO / "port_mounts/port-archives/voyager-fps"
SCENE_DIR = ARCHIVE / "scene"
INDEX_RECEIPT = REPO / "docs/ports/voyager-fps/port-archive.json"
PROP_RECEIPT = REPO / "docs/ports/voyager-fps/property-index.json"
DEFAULT_UE_ROOT = Path.home() / "Documents/Unreal Projects/VoyagerThirdPersonShooter"
DEFAULT_CODEC = REPO / "scripts/ue_surface_codec/target/release/foreplay-surface-codec"

ENGINE_SHAPES = {
    **SHAPES,
    "/engine/enginemeshes/cube": SHAPES["/engine/basicshapes/cube"],
    "/engine/enginemeshes/cylinder": SHAPES["/engine/basicshapes/cylinder"],
    "/engine/enginemeshes/sphere": SHAPES["/engine/basicshapes/sphere"],
}

DESTRUCTIBLE_INTACT_BY_COLLECTION = {
    "/game/voyager/addons/destructibles/meshes/barrel/gm_woodenbarrel": "/game/voyager/addons/destructibles/meshes/barrel/sm_woodenbarrel",
    "/game/voyager/addons/destructibles/meshes/vase/gm_vase1": "/game/voyager/addons/destructibles/meshes/vase/sm_vase1",
    "/game/voyager/addons/destructibles/meshes/vase/gm_vase2": "/game/voyager/addons/destructibles/meshes/vase/sm_vase2",
    "/game/voyager/addons/destructibles/meshes/woodenbox/gm_woodenbox": "/game/voyager/addons/destructibles/meshes/woodenbox/sm_woodenbox",
    "/game/voyager/addons/destructibles/meshes/woodenbox/gm_woodenboxsmall": "/game/voyager/addons/destructibles/meshes/woodenbox/sm_woodenboxsmall",
    "/game/voyager/addons/destructibles/meshes/woodenbox/gm_woodenboxwide": "/game/voyager/addons/destructibles/meshes/woodenbox/sm_woodenboxwide",
}

LIGHT_COMPONENT_CLASSES = frozenset({
    "DirectionalLightComponent",
    "SpotLightComponent",
    "PointLightComponent",
    "SkyLightComponent",
    "RectLightComponent",
})

TRIGGER_SHAPE_CLASSES = frozenset({
    "BoxComponent",
    "SphereComponent",
    "CapsuleComponent",
})

BLUEPRINT_FIELDS = frozenset({
    "bAbsoluteLocation", "bAbsoluteRotation", "bAbsoluteScale",
    "RelativeLocation", "RelativeRotation", "RelativeScale3D",
    "BodyInstance", "bHiddenInGame", "bVisible", "bRenderInMainPass", "bIsEditorOnly",
    "StaticMesh", "OverrideMaterials", "SkeletalMesh", "SkinnedAsset", "SkeletalMeshAsset",
    "RestCollection", "Intensity", "LightColor", "AttenuationRadius",
    "InnerConeAngle", "OuterConeAngle", "IntensityUnits", "bUseTemperature", "Temperature",
    "CastShadows", "Mobility", "BoxExtent", "SphereRadius", "CapsuleHalfHeight", "CapsuleRadius",
    "ChildActorClass",
})

CDO_DEFAULT_FIELDS = frozenset({
    "ActorToSpawn", "LootClass", "LootType", "WeaponClass",
    "ProjectileDamageThreshold", "Health", "ExplodeDamage",
    "GameStateClass", "PlayerControllerClass", "PlayerStateClass",
    "HUDClass", "DefaultPawnClass", "SpectatorClass",
    "GameInstanceClass", "InputComponentClass", "CheatClass",
    "CameraManagerClass", "PlayerCameraManagerClass",
})


# ---------------------------------------------------------------------------
# Coordinate & matrix math (UE cm Z-up LH -> Foreplay m Y-up RH)
# ---------------------------------------------------------------------------

def ue_to_fp_point(ue_cm: list[float] | tuple[float, ...]) -> list[float]:
    return [float(ue_cm[1]) * 0.01, float(ue_cm[2]) * 0.01, -float(ue_cm[0]) * 0.01]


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
        w, x, y, z = 0.25 * s, (m21 - m12) / s, (m02 - m20) / s, (m10 - m01) / s
    elif m00 > m11 and m00 > m22:
        s = math.sqrt(1.0 + m00 - m11 - m22) * 2.0
        w, x, y, z = (m21 - m12) / s, 0.25 * s, (m01 + m10) / s, (m02 + m20) / s
    elif m11 > m22:
        s = math.sqrt(1.0 + m11 - m00 - m22) * 2.0
        w, x, y, z = (m02 - m20) / s, (m01 + m10) / s, 0.25 * s, (m12 + m21) / s
    else:
        s = math.sqrt(1.0 + m22 - m00 - m11) * 2.0
        w, x, y, z = (m10 - m01) / s, (m02 + m20) / s, (m12 + m21) / s, 0.25 * s
    return q_normalize((x, y, z, w))


def trs_to_col_major_mat4(pos: list[float], quat: list[float], scale: list[float]) -> list[float]:
    r = quat_to_mat3((quat[0], quat[1], quat[2], quat[3]))
    return [
        r[0][0] * scale[0], r[1][0] * scale[0], r[2][0] * scale[0], 0.0,
        r[0][1] * scale[1], r[1][1] * scale[1], r[2][1] * scale[1], 0.0,
        r[0][2] * scale[2], r[1][2] * scale[2], r[2][2] * scale[2], 0.0,
        pos[0], pos[1], pos[2], 1.0,
    ]


def compose_ue_chain(links: list[dict]) -> tuple[list[float], tuple[float, float, float, float], list[float], list[float]]:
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
    out: dict = {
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
    total_ue = mat4_mul_col(comp_mat_ue, inst_ue)
    m_ue = [
        [total_ue[0], total_ue[4], total_ue[8]],
        [total_ue[1], total_ue[5], total_ue[9]],
        [total_ue[2], total_ue[6], total_ue[10]],
    ]
    m_fp = [
        [m_ue[1][1], m_ue[1][2], -m_ue[1][0]],
        [m_ue[2][1], m_ue[2][2], -m_ue[2][0]],
        [-m_ue[0][1], -m_ue[0][2], m_ue[0][0]],
    ]
    pos_m = ue_to_fp_point(total_ue[12:15])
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
        [c0[2] / sx if sx else 0.0, c1[2] / sy if sy else 0.0, c2[2] / sz if sz else 0.0],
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


def fp_aabb_from_ue(ue_bounds: list[list[float]]) -> list[list[float]]:
    corners = [
        ue_to_fp_point((x, y, z))
        for x in (ue_bounds[0][0], ue_bounds[1][0])
        for y in (ue_bounds[0][1], ue_bounds[1][1])
        for z in (ue_bounds[0][2], ue_bounds[1][2])
    ]
    return [
        [min(c[a] for c in corners) for a in range(3)],
        [max(c[a] for c in corners) for a in range(3)],
    ]


# ---------------------------------------------------------------------------
# Voyager Bundle (no EXCLUDED filter; UE 1013 mesh/skeletal adapters)
# ---------------------------------------------------------------------------

class VoyagerBundle(Bundle):
    """Mounted Voyager project bundle retaining all combat, weapon, character, and world assets."""

    def __init__(self, root: Path, codec: Path, db: sqlite3.Connection) -> None:
        self.root = root.resolve()
        self.codec = str(codec)
        self.db = db
        self.by_id = {
            i: (p, size, sha, k)
            for i, p, size, sha, k in db.execute(
                "SELECT id, path, size, sha256, class FROM files WHERE package IS NOT NULL"
            )
        }
        self.by_name = {
            s.casefold(): i
            for i, s in db.execute("SELECT id, package FROM files WHERE package IS NOT NULL")
            if i in self.by_id
        }
        self.folder = SCENE_DIR / "meshes"


def get_attr(elements: dict, owner: str, key: str, kind: int, extent: int = 1, optional: bool = False, allow_holes: bool = False):
    require(owner in elements and len(elements[owner]) == 1, "missing_element")
    _, holes, attr_map = elements[owner][0]
    if not allow_holes:
        require(not holes, "sparse_geometry")
    if optional and (key not in attr_map or not attr_map[key][2]):
        return None
    require(key in attr_map, "missing_attribute")
    t, dim, channels = attr_map[key]
    require((t, dim) == (kind, extent) and channels, "attribute_layout")
    return channels[0]


def cook_static_mesh(bundle: VoyagerBundle, i: int) -> tuple[bytes, int, int, bool, list[int], str]:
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
    start, _, end, length = export_range(h, d, index)
    raw = bundle.unpack(payload(data, data[start + end : start + length]))
    slots = []
    for mat in props.get("StaticMaterials", []):
        m = values(mat)
        names = {m[k].casefold() for k in ("ImportedMaterialSlotName", "MaterialSlotName") if k in m}
        slots.append((bundle.ref(d, m.get("MaterialInterface")), names))
    scale = next((t.get("value") for t in nested(models[0]) if t["name"] == "BuildScale3D" and "value" in t), [1.0] * 3)

    mesh = description(raw)
    points = get_attr(mesh, "Vertices", "Position", 1)
    refs = get_attr(mesh, "VertexInstances", "VertexIndex", 4).cast("i")
    normals = get_attr(mesh, "VertexInstances", "Normal", 1)
    uv = get_attr(mesh, "VertexInstances", "TextureCoordinate", 2, optional=True)
    tris = get_attr(mesh, "Triangles", "VertexInstanceIndex", 4, 3).cast("i")
    groups = get_attr(mesh, "Triangles", "PolygonGroupIndex", 4).cast("i")
    names = get_attr(mesh, "PolygonGroups", "ImportedMaterialSlotName", 6, allow_holes=True)
    require(len(refs) > 0 and len(groups) > 0 and len(tris) == 3 * len(groups), "empty_mesh")
    require(len(scale) == 3 and all(math.isfinite(x) and abs(x) > 1e-7 for x in scale), "build_scale")

    vertices = bytearray(len(refs) * VERTEX.size)
    for vi, point in enumerate(refs):
        require(0 <= point < len(points) // 12, "point_reference")
        p = struct.unpack_from("<3f", points, point * 12)
        normal = struct.unpack_from("<3f", normals, vi * 12)
        tex = struct.unpack_from("<2f", uv, vi * 8) if uv else (0.0, 0.0)
        vals = (
            p[0] * scale[0], p[1] * scale[1], p[2] * scale[2],
            normal[0] / scale[0], normal[1] / scale[1], normal[2] / scale[2],
            *tex,
        )
        require(all(map(math.isfinite, vals)), "nonfinite_vertex")
        VERTEX.pack_into(vertices, vi * 32, *vals)

    parts: dict[int, bytearray] = {}
    for j, group in enumerate(groups):
        require(0 <= group < len(names), "group_reference")
        tri = tris[j * 3 : j * 3 + 3]
        require(min(tri) >= 0 and max(tri) < len(refs), "triangle_index")
        parts.setdefault(group, bytearray()).extend(tri.cast("B"))

    out = bytearray(struct.pack("<8sIII", b"FPUE5MSH", len(refs), len(tris), len(parts)))
    for group, idx in sorted(parts.items()):
        name = names[group].casefold()
        slot = next((j for j, (_, labels) in enumerate(slots) if name in labels), group)
        target = slots[slot][0] if slot < len(slots) else 0
        out.extend(struct.pack("<III", slot, target, len(idx) // 4))
    out.extend(vertices)
    for _, idx in sorted(parts.items()):
        out.extend(idx)
    return bytes(out), len(groups), len(refs), uv is not None, [m for m, _ in slots], bundle.by_id[i][0]


def skeletal_section(c: Reader):
    n = count(c)
    require(n <= 1000000, "element_limit")
    c.take(((n + 31) // 32) * 4)
    require(c.i() == 0 and c.i() == n, "sparse_skin")
    attrs_out = {}
    for _ in range(count(c, 512)):
        name = c.string().rstrip()
        kind, extent, amount, nc = c.unpack("4i")
        require(amount == n and nc == 1 and name not in attrs_out, "skin_attribute")
        if (kind, extent, name) == (4, 0, "SkinWeights"):
            data = weights(c, n)
            c.take(4)
        else:
            require(extent == c.i() == 1, "skin_extent")
            if kind == 6:
                data = name_channel(c)
                c.string()
            elif kind == 7:
                require(c.i() == n, "bind_count")
                data = [c.unpack("10d") for _ in range(n)]
                c.take(80)
            else:
                width = c.i()
                require((kind, width) in ((1, 12), (4, 4)) and c.i() == n, "skin_width")
                at = c.take(width * n)
                data = memoryview(c.data)[at : at + width * n]
                c.take(width)
        c.take(4)
        attrs_out[name] = (kind, extent, [data])
    return n, 0, attrs_out


def parse_skeletal_description(raw: bytes) -> dict:
    c = Reader(raw)
    elements = {}
    for _ in range(count(c, 64)):
        key = c.string().rstrip()
        require(key not in elements, "dup_section")
        parser = skeletal_section if key in ("Vertices", "BonesElementName") else attributes
        elements[key] = [parser(c) for _ in range(count(c, 64))]
    require(not any(memoryview(raw)[c.pos :]), "mesh_tail")
    return elements


def cook_skeletal_mesh(bundle: VoyagerBundle, i: int) -> tuple[bytes, int, dict]:
    data, d, h, tags, tail = bundle.package(i)
    cfg = values({"properties": tags})
    source = values(cfg["SourceModels"][0])
    j = source["MeshDescriptionBulkData"]
    require(d.version >= 1010 and 1 <= j <= len(d.pkg["exports"]), "editor_layout")
    start, _, end, length = export_range(h, d, j)
    mesh = parse_skeletal_description(bundle.unpack(payload(data, data[start + end : start + length])))

    joints = get_attr(mesh, "BonesElementName", "Name", 6)
    parents = get_attr(mesh, "BonesElementName", "ParentIndex", 4).cast("i")
    rest = get_attr(mesh, "BonesElementName", "Pose", 7)
    require(len(joints) == len(parents) == len(rest) <= 4096, "hierarchy")

    pos = get_attr(mesh, "Vertices", "Position", 1)
    skin = get_attr(mesh, "Vertices", "SkinWeights", 4, 0)
    influences = 12 if max(map(len, skin)) > 8 else 8
    layout = struct.Struct(f"<8f{influences}I")
    refs = get_attr(mesh, "VertexInstances", "VertexIndex", 4).cast("i")
    norm = get_attr(mesh, "VertexInstances", "Normal", 1)
    uv = get_attr(mesh, "VertexInstances", "TextureCoordinate", 2, optional=True)
    tris = get_attr(mesh, "Triangles", "VertexInstanceIndex", 4, 3).cast("i")
    groups = get_attr(mesh, "Triangles", "PolygonGroupIndex", 4).cast("i")
    slots = get_attr(mesh, "PolygonGroups", "ImportedMaterialSlotName", 6, allow_holes=True)
    require(len(groups) == source["TriangleCount"] and len(skin) == source["VertexCount"], "lod_count")

    c = Reader(tail)
    require(not c.flag() and c.unpack("H")[0] == 0, "strip_flags")
    c.take(56)
    mats = {}
    mat_refs = []
    for _ in range(count(c, 128)):
        mat_ref = bundle.ref(d, c.i())
        name = d.name(c)
        if c.flag():
            name = d.name(c)
        c.take(24)  # UE 1013 FSkeletalMaterial FMeshUVChannelInfo = 24 bytes
        mats[name.casefold()] = mat_ref
        mat_refs.append(mat_ref)

    if not joints:
        n = count(c, 4096)
        require(n > 0, "empty_reference_skeleton")
        joints, parents = [], []
        for idx_j in range(n):
            name, parent = d.name(c), c.i()
            c.string()
            require(name and name not in joints and (-1 if idx_j == 0 else 0) <= parent < idx_j, "native_joint")
            joints.append(name)
            parents.append(parent)
        require(c.i() == n, "native_bind_count")
        rest = [c.unpack("10d") for _ in joints]
        require(all(abs(sum(a * a for a in t[:4]) - 1.0) < 0.001 for t in rest), "native_rotation")

    used_groups = set(groups)

    def resolve_group_mat(g: int) -> int:
        require(0 <= g < len(slots), "group")
        key_name = slots[g].casefold()
        if key_name in mats:
            return mats[key_name]
        if len(used_groups) == 1 and len(mat_refs) == 1:
            return mat_refs[0]
        if g < len(mat_refs):
            return mat_refs[g]
        raise Unsupported("material_slots")

    records = bytearray()
    for idx_j, (name, parent, trs) in enumerate(zip(joints, parents, rest)):
        require((-1 if not idx_j else 0) <= parent < idx_j and all(map(math.isfinite, trs)), "bind")
        name_bytes = name.encode()
        records.extend(struct.pack("<i10fH", parent, *trs, len(name_bytes)))
        records.extend(name_bytes)

    vertices = bytearray()
    unique: dict[bytes, int] = {}
    parts: dict[int, bytearray] = {}
    for t, group in enumerate(groups):
        mat_id = resolve_group_mat(group)
        part = parts.setdefault(mat_id, bytearray())
        for idx in tris[t * 3 : t * 3 + 3]:
            require(0 <= idx < len(refs) and 0 <= refs[idx] < len(skin), "point")
            p = refs[idx]
            tex = struct.unpack_from("<2f", uv, 8 * idx) if uv else (0.0, 0.0)
            v = struct.unpack_from("<3f", pos, 12 * p) + struct.unpack_from("<3f", norm, 12 * idx) + tex
            weights_p = skin[p] or (65535,)
            require(all(map(math.isfinite, v)) and weights_p and max(weights_p) >> 16 < len(joints), "vertex")
            record = layout.pack(*v, *weights_p, *(0,) * (influences - len(weights_p)))
            k = unique.setdefault(record, len(unique))
            if k == len(vertices) // layout.size:
                vertices.extend(record)
            part.extend(struct.pack("<I", k))

    magic = b"FPSKIN02" if influences == 12 else b"FPSKIN01"
    out = bytearray(struct.pack("<8s4I", magic, len(joints), len(unique), len(tris), len(parts)))
    out.extend(records)
    for material, indices in parts.items():
        out.extend(struct.pack("<II", material, len(indices) // 4))
    out.extend(vertices)
    for indices in parts.values():
        out.extend(indices)

    ue_bounds = compute_fpa_bounds(bytes(out))
    meta = {
        "format": magic.decode(),
        "influences": influences,
        "joints": len(joints),
        "vertices": len(unique),
        "triangles": len(groups),
        "uv": uv is not None,
        "materials": list(parts),
        "skeleton_id": bundle.ref(d, cfg.get("Skeleton")),
        "bounds_ue_cm": ue_bounds,
        "bounds_fp_m": fp_aabb_from_ue(ue_bounds),
    }
    return bytes(out), meta["skeleton_id"], meta


def compute_fpa_bounds(data: bytes) -> list[list[float]]:
    magic, n, nv, ni, np = struct.unpack_from("<8s4I", data)
    stride = {b"FPSKIN01": 64, b"FPSKIN02": 80}[magic]
    p = 24
    for _ in range(n):
        p += 46 + struct.unpack_from("<H", data, p + 44)[0]
    v_start = p + np * 8
    mn = [math.inf, math.inf, math.inf]
    mx = [-math.inf, -math.inf, -math.inf]
    for off in range(v_start, v_start + nv * stride, stride):
        x, y, z = struct.unpack_from("<3f", data, off)
        for a, val in enumerate((x, y, z)):
            if val < mn[a]:
                mn[a] = val
            if val > mx[a]:
                mx[a] = val
    return [mn, mx]


def validate_fpa(data: bytes, row: dict) -> None:
    require(len(data) >= 24, "short_fpa")
    magic, n, nv, ni, np = struct.unpack_from("<8s4I", data)
    require(magic in (b"FPSKIN01", b"FPSKIN02"), "fpa_magic")
    require(magic.decode() == row["format"], "fpa_format_mismatch")
    require(1 <= n <= 4096 and 1 <= nv <= 10_000_000 and 3 <= ni <= 30_000_000 and ni % 3 == 0 and 1 <= np <= 256, "fpa_counts")
    require((n, nv, ni // 3) == (row["joints"], row["vertices"], row["triangles"]), "fpa_row_counts")
    stride = 64 if magic == b"FPSKIN01" else 80
    influences = 8 if magic == b"FPSKIN01" else 12
    p = 24
    for i in range(n):
        require(p + 46 <= len(data), "short_joint")
        parent = struct.unpack_from("<i", data, p)[0]
        trs = struct.unpack_from("<10f", data, p + 4)
        nlen = struct.unpack_from("<H", data, p + 44)[0]
        require((-1 if i == 0 else 0) <= parent < i and all(map(math.isfinite, trs)), "fpa_joint")
        p += 46
        require(p + nlen <= len(data), "short_joint_name")
        data[p : p + nlen].decode("utf-8")
        p += nlen
    require(p + np * 8 + nv * stride + ni * 4 == len(data), "fpa_length")
    covered = 0
    for _ in range(np):
        _, cnt = struct.unpack_from("<II", data, p)
        require(cnt > 0 and cnt % 3 == 0, "fpa_part")
        covered += cnt
        p += 8
    require(covered == ni, "fpa_coverage")
    v_end = p + nv * stride
    for off in range(p, v_end, stride):
        floats = struct.unpack_from("<8f", data, off)
        require(all(map(math.isfinite, floats)), "fpa_nonfinite_vert")
        ws = struct.unpack_from(f"<{influences}I", data, off + 32)
        wsum = sum(x & 65535 for x in ws)
        require(wsum == 65535 and all((x >> 16) < n for x in ws if x & 65535), "fpa_weights")
    idx_view = memoryview(data)[v_end:].cast("I")
    require(max(idx_view) < nv, "fpa_index_bounds")


def write_all_meshes(bundle: VoyagerBundle, scene_dir: Path, resume: bool = False) -> tuple[dict[int, dict], dict[int, list], Counter]:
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
                continue
        out, tris, verts, uv, materials, src_path = cook_static_mesh(bundle, i)
        pkg_name = db_package_for(bundle.db, i)
        row = {
            "name": Path(src_path).stem,
            "path": src_path,
            "package": pkg_name,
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
        row["bounds_ue_cm"] = ue_bounds
        row["bounds_fp_m"] = fp_aabb_from_ue(ue_bounds)
        publish(path, out)
        limits[i] = ue_bounds
        records[i] = row
        stats.update(meshes=1, vertices=verts, triangles=tris, bytes=len(out))
    publish(manifest, json.dumps(records, sort_keys=True, indent=2, allow_nan=False).encode() + b"\n")
    publish(scene_dir / "mesh-bounds.json", json.dumps(limits, sort_keys=True, indent=2, allow_nan=False).encode() + b"\n")
    return records, limits, stats


def write_all_skeletal(bundle: VoyagerBundle, scene_dir: Path, resume: bool = False) -> tuple[dict[int, dict], Counter]:
    folder = scene_dir / "skeletal"
    folder.mkdir(parents=True, exist_ok=True, mode=0o700)
    manifest = folder / "skeletal-index.json"
    previous = json.loads(manifest.read_bytes()) if resume and manifest.exists() else {}
    records: dict[int, dict] = {}
    stats: Counter = Counter()
    for i, (rel_path, _, digest, cls) in sorted(bundle.by_id.items()):
        if cls != "SkeletalMesh":
            continue
        old = previous.get(str(i), {})
        path = folder / f"{i}.fpa"
        if (
            resume
            and old.get("source") == digest.hex()
            and old.get("sha256")
            and path.is_file()
            and not path.is_symlink()
        ):
            raw_existing = path.read_bytes()
            if hashlib.sha256(raw_existing).hexdigest() == old["sha256"]:
                validate_fpa(raw_existing, old)
                records[i] = old
                stats.update(skeletal=1, reused=1, vertices=old["vertices"], triangles=old["triangles"], bytes=len(raw_existing))
                stats[old["format"]] += 1
                continue
        out, skel_id, meta = cook_skeletal_mesh(bundle, i)
        pkg_name = db_package_for(bundle.db, i)
        row = {
            "name": Path(rel_path).stem,
            "path": rel_path,
            "package": pkg_name,
            "file": f"skeletal/{i}.fpa",
            "source": digest.hex(),
            "sha256": hashlib.sha256(out).hexdigest(),
            **meta,
        }
        validate_fpa(out, row)
        publish(path, out)
        records[i] = row
        stats.update(skeletal=1, vertices=meta["vertices"], triangles=meta["triangles"], bytes=len(out))
        stats[meta["format"]] += 1
    publish(manifest, json.dumps(records, sort_keys=True, indent=2, allow_nan=False).encode() + b"\n")
    return records, stats


def db_package_for(db: sqlite3.Connection, file_id: int) -> str:
    row = db.execute("SELECT package FROM files WHERE id=?", (file_id,)).fetchone()
    return row[0] if row and row[0] else ""


# ---------------------------------------------------------------------------
# Import FName::Number recovery & Blueprint inheritance resolution
# ---------------------------------------------------------------------------

def read_imports_with_numbers(db: sqlite3.Connection, root: Path, file_id: int, rel_path: str, size: int, sha: bytes) -> list[tuple[str, str, int, str]]:
    """Read FObjectImport table preserving FName::Number (`_N-1`) from raw verified package."""
    fp = (root / rel_path).resolve()
    require(fp.is_relative_to(root) and fp.is_file() and fp.stat().st_size == size, "bad_package_path")
    raw = fp.read_bytes()
    require(hashlib.sha256(raw).digest() == sha, f"package_sha256_mismatch:{rel_path}")
    pkg = decode(*db.execute("SELECT metadata, digest FROM objects WHERE id=?", (file_id,)).fetchone())
    s = pkg["summary"]
    io, ic, eo = s["import_offset"], s["import_count"], s["export_offset"]
    if not ic:
        return []
    stride = (eo - io) // ic
    names = pkg["names"]
    out: list[tuple[str, str, int, str]] = []
    for idx in range(ic):
        cp_i, _, cn_i, cn_n, outer, on_i, on_n = struct.unpack_from("<7i", raw, io + idx * stride)
        cname = names[cn_i] if cn_n == 0 else f"{names[cn_i]}_{cn_n - 1}"
        oname = names[on_i] if on_n == 0 else f"{names[on_i]}_{on_n - 1}"
        out.append((names[cp_i], cname, outer, oname))
    return out


def iref(row: dict, imps: list[tuple[str, str, int, str]], index: int) -> str:
    if not isinstance(index, int) or not index:
        return ""
    if index < 0:
        require(-index <= len(imps), "bad_object_import")
        return imps[-index - 1][3]
    require(index <= len(row["objects"]), "bad_object_export")
    return row["objects"][index - 1]["name"]


def ipack(imps: list[tuple[str, str, int, str]], index: int) -> str:
    if not isinstance(index, int) or index >= 0:
        return ""
    seen = set()
    cur = index
    while cur < 0:
        require(cur not in seen and -cur <= len(imps), "bad_package_import_chain")
        seen.add(cur)
        _, kind, cur, name = imps[-cur - 1]
        if kind == "Package":
            return name.casefold()
    return ""


def combine_comp(base: dict, child: dict) -> dict:
    out = {**base, **child}
    if "BodyInstance" in child and isinstance(base.get("BodyInstance"), dict) and isinstance(child.get("BodyInstance"), dict):
        out["BodyInstance"] = {**base["BodyInstance"], **child["BodyInstance"]}
    return out


def extract_comp_fields(row: dict, imps: list[tuple[str, str, int, str]], p: dict) -> dict:
    out = {k: simple(v) for k, v in p.items() if k in BLUEPRINT_FIELDS}
    for key in ("StaticMesh", "SkeletalMesh", "SkinnedAsset", "SkeletalMeshAsset", "RestCollection", "ChildActorClass"):
        if key in p and isinstance(p[key], int):
            if p[key] < 0:
                out[key] = ipack(imps, p[key])
                out[key + "_name"] = iref(row, imps, p[key])
            else:
                out[key] = ""
    if "OverrideMaterials" in p and isinstance(p["OverrideMaterials"], list):
        out["OverrideMaterials"] = [ipack(imps, v) if isinstance(v, int) and v < 0 else "" for v in p["OverrideMaterials"]]
    return out


class VoyagerBlueprints:
    """Resolves SCS_Node, InheritableComponentHandler, and CDO subobjects across Blueprint parents."""

    def __init__(self, stats: Counter) -> None:
        self.stats = stats
        self.types: dict[str, tuple[str, list, dict, dict, int] | None] = {}
        self.resolved_scs: dict[str, dict] = {}
        self.resolved_cdo_subs: dict[str, dict] = {}
        self.resolved_cdo_props: dict[str, dict] = {}
        self.class_ids: dict[str, int] = {}
        self.demo_spawner_targets: list[str] = []

    def index(self, row: dict, file_id: int, imps: list[tuple[str, str, int, str]]) -> None:
        nodes = row["objects"]
        bp = next((attrs(n) for n in nodes if n["class"] == "Blueprint"), None)
        if not bp or not bp.get("GeneratedClass"):
            return
        name = iref(row, imps, bp["GeneratedClass"])
        if not name.endswith("_C"):
            return
        parent = iref(row, imps, bp.get("ParentClass", 0))
        self.class_ids[name] = file_id

        components = []

        def register(desc: dict, override: bool) -> None:
            i = desc.get("ComponentTemplate", 0)
            if not isinstance(i, int) or i <= 0:
                return
            require(i <= len(nodes) and nodes[i - 1]["id"] == i, "bad_component_template")
            node = nodes[i - 1]
            if not node["class"].endswith("Component"):
                return
            if override:
                ident = desc.get("ComponentKey", {})
                var = ident.get("SCSVariableName")
                guid = ident.get("AssociatedGuid")
                owner = iref(row, imps, ident.get("OwnerClass", 0))
            else:
                var = desc.get("InternalVariableName")
                guid = desc.get("VariableGuid")
                owner = name
            if not var or not guid:
                return
            components.append((var, guid, owner, node["class"], extract_comp_fields(row, imps, attrs(node)), override))
            self.stats["scs_overrides" if override else "scs_templates"] += 1

        handler = bp.get("InheritableComponentHandler")
        for n in nodes:
            if n["class"] == "SCS_Node":
                register(attrs(n), False)
            elif n["class"] == "InheritableComponentHandler" and handler == n["id"]:
                for t in simple(attrs(n).get("Records", [])):
                    register(t, True)

        cdo = next((n for n in nodes if n["name"].startswith("Default__") and n["class"] == name), None)
        cdo_subs: dict[str, tuple[str, dict]] = {}
        cdo_props: dict = {}
        if cdo:
            cp = attrs(cdo)
            for k, v in cp.items():
                if k in CDO_DEFAULT_FIELDS:
                    if isinstance(v, int) and v < 0:
                        cdo_props[k] = {"name": iref(row, imps, v), "package": ipack(imps, v)}
                    else:
                        cdo_props[k] = simple(v)
            for n in nodes:
                if n["outer"] == cdo["id"] and n["class"].endswith("Component"):
                    cdo_subs[n["name"]] = (n["class"], extract_comp_fields(row, imps, attrs(n)))

        if name == "BP_DemoEnemySpawner_C":
            self.demo_spawner_targets = sorted(
                {imp[3] for imp in imps if imp[1] == "BlueprintGeneratedClass" and "Soldier" in imp[3] and "Parent" not in imp[3]}
            )

        if name in self.types:
            self.stats["ambiguous_component_classes"] += 1
            self.types[name] = None
        else:
            self.types[name] = (parent, components, cdo_subs, cdo_props, file_id)

    def resolve(self, name: str, stack: tuple[str, ...] = ()) -> tuple[dict, dict, dict]:
        if name in self.resolved_scs:
            return self.resolved_scs[name], self.resolved_cdo_subs[name], self.resolved_cdo_props[name]
        require(name not in stack and len(stack) < 64, "cyclic_parent_bp")
        entry = self.types.get(name)
        if not entry:
            return {}, {}, {}
        parent, local_scs, local_cdo_subs, local_cdo_props, _ = entry
        p_scs, p_subs, p_props = self.resolve(parent, stack + (name,))
        scs = p_scs.copy()
        for var, guid, owner, kind, vals, override in local_scs:
            if override:
                prior = scs.get(var)
                if not prior or prior[:3] != (guid, owner, kind):
                    self.stats["unmatched_component_overrides"] += 1
                    continue
                vals = combine_comp(prior[3], vals)
                self.stats["bound_component_overrides"] += 1
            scs[var] = (guid, owner, kind, vals)
        subs = {k: (cls, vals.copy()) for k, (cls, vals) in p_subs.items()}
        for sub_name, (sub_cls, sub_vals) in local_cdo_subs.items():
            if sub_name in subs and subs[sub_name][0] == sub_cls:
                subs[sub_name] = (sub_cls, combine_comp(subs[sub_name][1], sub_vals))
            else:
                subs[sub_name] = (sub_cls, sub_vals)
        props = {**p_props, **local_cdo_props}
        self.resolved_scs[name] = scs
        self.resolved_cdo_subs[name] = subs
        self.resolved_cdo_props[name] = props
        return scs, subs, props

    def bind(self, actor: dict, parts: list[dict]) -> dict[int, dict]:
        scs, subs, _ = self.resolve(actor["class"])
        if not scs and not subs:
            return {}
        fields = attrs(actor)
        refs = {fields[var]: var for var in scs if type(fields.get(var)) is int and fields[var] > 0}
        result: dict[int, dict] = {}
        for c in parts:
            var = refs.get(c["id"], c["name"])
            t = scs.get(var)
            if t and c["class"] == t[2]:
                cp = attrs(c)
                if cp.get("CreationMethod", "").endswith("SimpleConstructionScript") or c["id"] in refs:
                    result[c["id"]] = t[3]
                    self.stats["scs_bindings"] += 1
                    continue
            sub = subs.get(c["name"])
            if sub and c["class"] == sub[0]:
                result[c["id"]] = sub[1]
                self.stats["cdo_sub_bindings"] += 1
        return result


# ---------------------------------------------------------------------------
# World compilation (all 22 .umap levels -> Foreplay Y-up meters)
# ---------------------------------------------------------------------------

def resolve_mesh_info(dst: str, by_pkg: dict[str, int], mesh_index: dict[int, dict]) -> tuple[int, str | None]:
    if not dst:
        return 0, None
    mid = by_pkg.get(dst, 0)
    if mid and mid in mesh_index:
        return mid, f"meshes/{mid}.fpm"
    if dst in ENGINE_SHAPES:
        return ENGINE_SHAPES[dst], None
    return 0, None


def resolve_skeletal_info(dst: str, by_pkg: dict[str, int], skel_index: dict[int, dict]) -> tuple[int, str | None]:
    if not dst:
        return 0, None
    sid = by_pkg.get(dst, 0)
    if sid and sid in skel_index:
        return sid, f"skeletal/{sid}.fpa"
    return 0, None


def classify_actor(cls: str, has_sm: bool, has_sk: bool, has_light: bool, has_trigger: bool, has_gc: bool) -> str:
    if cls == "PlayerStart":
        return "player_start"
    if cls in ("BP_ActorSpawnerTarget_C", "BP_LootSpawner_C", "BP_DemoEnemySpawner_C"):
        return "spawner"
    if has_gc or "Destructible" in cls or "BarrelExplosive" in cls or "BarrelPlasma" in cls:
        return "destructible"
    if cls.startswith("BP_Loot"):
        return "loot"
    if cls in ("DirectionalLight", "SpotLight", "PointLight", "SkyLight", "RectLight") or "Lighting" in cls or "Light" in cls or has_light:
        if cls in ("DirectionalLight", "SpotLight", "PointLight", "SkyLight", "RectLight") or "Lighting" in cls or "StreetLight" in cls or "FlickeringLight" in cls or "SpotlightFollow" in cls:
            return "light"
    if "Trigger" in cls or "Teleporter" in cls or "Checkpoint" in cls or "Volume" in cls:
        return "trigger"
    if "Vehicle" in cls:
        return "vehicle"
    if "Turret" in cls or "MountedGun" in cls:
        return "turret"
    if "Door" in cls:
        return "door"
    if cls == "StaticMeshActor":
        return "static_mesh"
    if cls == "SkeletalMeshActor":
        return "skeletal_mesh"
    if has_sk:
        return "character"
    if has_sm:
        return "static_prop"
    if has_trigger:
        return "trigger"
    if "Camera" in cls:
        return "camera"
    return "other"


def extract_class_visual_summary(bp_mgr: VoyagerBlueprints, cls_name: str, by_pkg: dict[str, int], mesh_index: dict[int, dict], skel_index: dict[int, dict]) -> dict:
    scs, subs, props = bp_mgr.resolve(cls_name)
    sk_ids: list[int] = []
    sm_ids: list[int] = []
    for _, _, kind, vals in scs.values():
        if kind == "SkeletalMeshComponent":
            dst = vals.get("SkinnedAsset") or vals.get("SkeletalMesh") or vals.get("SkeletalMeshAsset") or ""
            sid, _ = resolve_skeletal_info(dst, by_pkg, skel_index)
            if sid and sid not in sk_ids:
                sk_ids.append(sid)
        elif kind == "StaticMeshComponent":
            dst = vals.get("StaticMesh") or ""
            mid, _ = resolve_mesh_info(dst, by_pkg, mesh_index)
            if mid and mid not in sm_ids:
                sm_ids.append(mid)
    for _, (kind, vals) in subs.items():
        if kind == "SkeletalMeshComponent":
            dst = vals.get("SkinnedAsset") or vals.get("SkeletalMesh") or vals.get("SkeletalMeshAsset") or ""
            sid, _ = resolve_skeletal_info(dst, by_pkg, skel_index)
            if sid and sid not in sk_ids:
                sk_ids.append(sid)
        elif kind == "StaticMeshComponent":
            dst = vals.get("StaticMesh") or ""
            mid, _ = resolve_mesh_info(dst, by_pkg, mesh_index)
            if mid and mid not in sm_ids:
                sm_ids.append(mid)
    return {
        "class_id": bp_mgr.class_ids.get(cls_name, 0),
        "skeletal_ids": sk_ids,
        "skeletal_files": [f"skeletal/{sid}.fpa" for sid in sk_ids],
        "mesh_ids": sm_ids,
        "mesh_files": [f"meshes/{mid}.fpm" for mid in sm_ids if mid in mesh_index],
        "weapon_class": props.get("WeaponClass", {}).get("name") if isinstance(props.get("WeaponClass"), dict) else None,
    }


def read_startup_settings(root: Path, by_pkg: dict[str, int]) -> dict:
    ini_path = root / "Config/DefaultEngine.ini"
    out: dict = {}
    if not ini_path.is_file():
        return out
    keys = {"GameDefaultMap", "EditorStartupMap", "ServerDefaultMap", "GameInstanceClass", "GlobalDefaultGameMode"}
    for line in ini_path.read_text(encoding="utf-8-sig", errors="replace").splitlines():
        left, sep, right = line.strip().partition("=")
        if sep and left in keys:
            pkg = right.strip().split(".", 1)[0].casefold()
            out[left] = {"package": pkg, "id": by_pkg.get(pkg, 0)}
    return out


def compile_world(
    root: Path,
    db: sqlite3.Connection,
    mesh_index: dict[int, dict],
    skel_index: dict[int, dict],
    expected_prop_sha: str,
    expected_db_sha: str,
) -> dict:
    files = {
        r[1]: {"id": r[0], "path": r[1], "package": r[2], "class": r[3], "size": r[4], "sha256": r[5]}
        for r in db.execute("SELECT id, path, package, class, size, sha256 FROM files")
    }
    by_pkg = {v["package"].casefold(): v["id"] for v in files.values() if v["package"]}
    gc_by_pkg = {v["package"].casefold(): v["id"] for v in files.values() if v["package"] and v["class"] == "GeometryCollection"}

    bp_stats: Counter = Counter()
    bp_mgr = VoyagerBlueprints(bp_stats)
    map_rows: list[dict] = []
    sha = hashlib.sha256()

    with gzip.open(ARCHIVE / "properties/properties.jsonl.gz", "rb") as stream:
        for line in stream:
            sha.update(line)
            header = line[:500]
            if b'"primary":"Blueprint"' in header:
                row = json.loads(line)
                finfo = files[row["path"]]
                imps = read_imports_with_numbers(db, root, finfo["id"], finfo["path"], finfo["size"], finfo["sha256"])
                bp_mgr.index(row, finfo["id"], imps)
            elif b'.umap"' in header:
                row = json.loads(line)
                if row["path"].endswith(".umap"):
                    map_rows.append(row)
    require(sha.hexdigest() == expected_prop_sha, "stale_properties_sha256")
    require(len(map_rows) == 22, "expected_22_umaps")

    for name in list(bp_mgr.types):
        bp_mgr.resolve(name)

    counts: Counter = Counter()
    unresolved_meshes: Counter = Counter()
    unresolved_skeletal: Counter = Counter()
    maps_out = []

    for row in sorted(map_rows, key=lambda r: files[r["path"]]["id"]):
        finfo = files[row["path"]]
        mid = finfo["id"]
        imps = read_imports_with_numbers(db, root, mid, finfo["path"], finfo["size"], finfo["sha256"])
        raw = (root / finfo["path"]).read_bytes()

        objs = row["objects"]
        level = next(n for n in objs if n["class"] == "Level" and n["name"] == "PersistentLevel")
        active = ordered_actors(native_tail(raw, level), objs, level["id"], imps)
        world_settings = objs[attrs(level)["WorldSettings"] - 1]
        ws_props = attrs(world_settings)
        gm_idx = ws_props.get("DefaultGameMode", 0)
        gm_name = iref(row, imps, gm_idx)
        gm_id = by_pkg.get(ipack(imps, gm_idx), 0)

        grouped: dict[int, list[dict]] = defaultdict(list)
        for node in objs:
            if node["outer"] in active and ("Component" in node["class"] or "RelativeLocation" in attrs(node)):
                grouped[node["outer"]].append(node)

        bound: dict[int, dict] = {}
        for aid, comp_list in grouped.items():
            bound.update(bp_mgr.bind(objs[aid - 1], comp_list))

        chain_cache: dict[int, list[dict]] = {}

        def chain(cid: int, seen: set[int] | None = None) -> list[dict]:
            if cid in chain_cache:
                return chain_cache[cid]
            require(0 < cid <= len(objs), "missing_attach_parent")
            seen = set() if seen is None else seen
            require(cid not in seen and len(seen) < 128, "cyclic_attachment")
            n = objs[cid - 1]
            p = {**bound.get(cid, {}), **attrs(n)}
            parent = p.get("AttachParent", 0)
            anc = chain(parent, seen | {cid}) if isinstance(parent, int) and parent > 0 else []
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
            if (not isinstance(root_comp, int) or root_comp <= 0) and grouped[aid]:
                choices = [
                    v for v in grouped[aid]
                    if not attrs(v).get("AttachParent")
                    and ("RelativeLocation" in attrs(v) or v["class"] in {"SceneComponent", "StaticMeshComponent", "CapsuleComponent", "BoxComponent", "SkeletalMeshComponent"})
                ]
                if len(choices) == 1:
                    root_comp = choices[0]["id"]

            if isinstance(root_comp, int) and root_comp > 0:
                a_pos_cm, a_q_ue, a_scl_ue, a_rot_deg = compose_ue_chain(chain(root_comp))
            else:
                a_pos_cm, a_q_ue, a_scl_ue, a_rot_deg = IDENTITY[:], (0.0, 0.0, 0.0, 1.0), ONE[:], IDENTITY[:]

            a_transform = fp_transform_dict(a_pos_cm, a_q_ue, a_scl_ue, a_rot_deg)

            parts_out = []
            skeletal_out = []
            lights_out = []
            triggers_out = []
            destructible_info = None

            for comp in grouped[aid]:
                cp_raw = attrs(comp)
                cp_bound = bound.get(comp["id"], {})
                cp = {**cp_bound, **cp_raw}
                ck = comp["class"]

                hidden_comp = bool(
                    cp.get("bHiddenInGame", False)
                    or not cp.get("bVisible", True)
                    or not cp.get("bRenderInMainPass", True)
                    or cp.get("bIsEditorOnly", False)
                )

                # 1. StaticMeshComponent / ISM / HISM / SplineMeshComponent
                is_ism = "InstancedStaticMesh" in ck or ck.endswith("ISMComponent")
                is_spline = "SplineMesh" in ck
                if ("StaticMeshComponent" in ck or is_ism or is_spline or "StaticMesh" in cp) and not (isinstance(cp.get("StaticMesh"), int) and cp["StaticMesh"] > 0):
                    mesh_src = cp_bound.get("StaticMesh", "") if isinstance(cp_bound.get("StaticMesh"), str) else ""
                    if isinstance(cp_raw.get("StaticMesh"), int) and cp_raw["StaticMesh"] < 0:
                        mesh_src = ipack(imps, cp_raw["StaticMesh"])
                    mesh_id, mesh_file = resolve_mesh_info(mesh_src, by_pkg, mesh_index)
                    if mesh_src and not mesh_id:
                        unresolved_meshes[mesh_src] += 1

                    override_mats = []
                    if isinstance(cp_raw.get("OverrideMaterials"), list):
                        override_mats = [by_pkg.get(ipack(imps, m), 0) if isinstance(m, int) and m < 0 else 0 for m in cp_raw["OverrideMaterials"]]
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
                        "hidden": hidden_comp,
                        "collision": bool(collision),
                        "transform": c_transform,
                        "instances": instances_out,
                    })
                    map_counts["mesh_parts"] += 1

                # 2. SkeletalMeshComponent
                elif ck == "SkeletalMeshComponent":
                    sk_src = ""
                    for sk_key in ("SkinnedAsset", "SkeletalMesh", "SkeletalMeshAsset"):
                        if isinstance(cp_bound.get(sk_key), str) and cp_bound[sk_key]:
                            sk_src = cp_bound[sk_key]
                            break
                    for sk_key in ("SkinnedAsset", "SkeletalMesh", "SkeletalMeshAsset"):
                        if isinstance(cp_raw.get(sk_key), int) and cp_raw[sk_key] < 0:
                            sk_src = ipack(imps, cp_raw[sk_key])
                            break
                    sk_id, sk_file = resolve_skeletal_info(sk_src, by_pkg, skel_index)
                    if sk_src and not sk_id:
                        unresolved_skeletal[sk_src] += 1
                    override_mats = []
                    if isinstance(cp_raw.get("OverrideMaterials"), list):
                        override_mats = [by_pkg.get(ipack(imps, m), 0) if isinstance(m, int) and m < 0 else 0 for m in cp_raw["OverrideMaterials"]]
                    elif isinstance(cp_bound.get("OverrideMaterials"), list):
                        override_mats = [by_pkg.get(m, 0) for m in cp_bound["OverrideMaterials"]]
                    c_pos_cm, c_q_ue, c_scl_ue, c_rot_deg = compose_ue_chain(chain(comp["id"]))
                    skeletal_out.append({
                        "id": comp["id"],
                        "name": comp["name"],
                        "skeletal_id": sk_id,
                        "skeletal_file": sk_file,
                        "skeletal_source": sk_src,
                        "materials": override_mats,
                        "hidden": hidden_comp,
                        "transform": fp_transform_dict(c_pos_cm, c_q_ue, c_scl_ue, c_rot_deg),
                    })
                    map_counts["skeletal_parts"] += 1

                # 3. GeometryCollectionComponent (Chaos Destructibles)
                elif ck == "GeometryCollectionComponent":
                    gc_src = cp_bound.get("RestCollection", "") if isinstance(cp_bound.get("RestCollection"), str) else ""
                    if isinstance(cp_raw.get("RestCollection"), int) and cp_raw["RestCollection"] < 0:
                        gc_src = ipack(imps, cp_raw["RestCollection"])
                    intact_pkg = DESTRUCTIBLE_INTACT_BY_COLLECTION.get(gc_src, "")
                    intact_id, intact_file = resolve_mesh_info(intact_pkg, by_pkg, mesh_index)
                    c_pos_cm, c_q_ue, c_scl_ue, c_rot_deg = compose_ue_chain(chain(comp["id"]))
                    destructible_info = {
                        "kind": "geometry_collection",
                        "rest_collection": gc_src,
                        "rest_collection_id": gc_by_pkg.get(gc_src, 0),
                        "intact_mesh_id": intact_id,
                        "intact_mesh_file": intact_file,
                        "damage_threshold": 10.0 if "Vase" in cls else 50.0,
                        "transform": fp_transform_dict(c_pos_cm, c_q_ue, c_scl_ue, c_rot_deg),
                    }
                    map_counts["destructibles"] += 1

                # 4. Light components
                elif ck in LIGHT_COMPONENT_CLASSES:
                    c_pos_cm, c_q_ue, c_scl_ue, c_rot_deg = compose_ue_chain(chain(comp["id"]))
                    c_t = fp_transform_dict(c_pos_cm, c_q_ue, c_scl_ue, c_rot_deg)
                    q_fp = tuple(c_t["rotation_quat_fp"])
                    fwd_fp = q_rot_vec(q_fp, (0.0, 0.0, -1.0))  # type: ignore[arg-type]
                    lc = simple(cp.get("LightColor", [255, 255, 255, 255]))
                    lights_out.append({
                        "id": comp["id"],
                        "name": comp["name"],
                        "type": ck.removesuffix("Component"),
                        "transform": c_t,
                        "direction_fp": [float(x) for x in fwd_fp],
                        "intensity": float(cp.get("Intensity", 1.0)),
                        "color_rgba": lc,
                        "attenuation_radius_m": float(cp["AttenuationRadius"]) * 0.01 if "AttenuationRadius" in cp else None,
                        "inner_cone_deg": float(cp["InnerConeAngle"]) if "InnerConeAngle" in cp else None,
                        "outer_cone_deg": float(cp["OuterConeAngle"]) if "OuterConeAngle" in cp else None,
                        "cast_shadows": bool(cp.get("CastShadows", True)),
                        "mobility": str(cp.get("Mobility", "Stationary")).split("::")[-1],
                    })
                    map_counts["lights"] += 1

                # 5. Box / Sphere / Capsule trigger & volume bounds
                elif ck in TRIGGER_SHAPE_CLASSES:
                    c_pos_cm, c_q_ue, c_scl_ue, c_rot_deg = compose_ue_chain(chain(comp["id"]))
                    c_t = fp_transform_dict(c_pos_cm, c_q_ue, c_scl_ue, c_rot_deg)
                    trig = {
                        "id": comp["id"],
                        "name": comp["name"],
                        "shape": ck.removesuffix("Component").lower(),
                        "transform": c_t,
                    }
                    if "BoxExtent" in cp and isinstance(cp["BoxExtent"], list):
                        ext = cp["BoxExtent"]
                        trig["half_extents_m"] = [abs(float(ext[1])) * 0.01, abs(float(ext[2])) * 0.01, abs(float(ext[0])) * 0.01]
                    if "SphereRadius" in cp:
                        trig["radius_m"] = float(cp["SphereRadius"]) * 0.01
                    if "CapsuleRadius" in cp:
                        trig["radius_m"] = float(cp["CapsuleRadius"]) * 0.01
                    if "CapsuleHalfHeight" in cp:
                        trig["half_height_m"] = float(cp["CapsuleHalfHeight"]) * 0.01
                    triggers_out.append(trig)

            if destructible_info is None and ("BarrelExplosive" in cls or "BarrelPlasma" in cls):
                destructible_info = {
                    "kind": "plasma_barrel" if "Plasma" in cls else "explosive_barrel",
                    "health": 30.0,
                    "explode_damage": 333.0,
                    "intact_mesh_id": parts_out[0]["mesh_id"] if parts_out else 0,
                    "intact_mesh_file": parts_out[0]["mesh_file"] if parts_out else None,
                }
                map_counts["destructibles"] += 1

            # PlayerStart
            start_info = None
            if cls == "PlayerStart":
                q_fp = tuple(a_transform["rotation_quat_fp"])
                fwd_fp = q_rot_vec(q_fp, (0.0, 0.0, -1.0))  # type: ignore[arg-type]
                yaw_rad = math.atan2(-fwd_fp[0], -fwd_fp[2])
                start_info = {
                    "tag": str(p.get("PlayerStartTag", "")),
                    "position_m": a_transform["position_m"],
                    "rotation_quat_fp": a_transform["rotation_quat_fp"],
                    "forward_fp": [float(x) for x in fwd_fp],
                    "yaw_rad": yaw_rad,
                }
                map_counts["player_starts"] += 1

            # Spawners
            spawner_info = None
            if cls == "BP_ActorSpawnerTarget_C":
                target_idx = p.get("ActorToSpawn", 0)
                target_cls = iref(row, imps, target_idx) if isinstance(target_idx, int) and target_idx < 0 else "BP_Trooper_C"
                spawner_info = {
                    "kind": "actor_spawner",
                    "spawn_class": target_cls,
                    "dissolve_effect": bool(p.get("bDissolveEffect", True)),
                    **extract_class_visual_summary(bp_mgr, target_cls, by_pkg, mesh_index, skel_index),
                }
                map_counts["spawners"] += 1
            elif cls == "BP_LootSpawner_C":
                loot_idx = p.get("LootClass", 0)
                if isinstance(loot_idx, int) and loot_idx < 0:
                    loot_cls = iref(row, imps, loot_idx)
                else:
                    _, _, cdo_p = bp_mgr.resolve(cls)
                    lc_default = cdo_p.get("LootClass", {})
                    loot_cls = lc_default.get("name", "BP_LootAssaultRifle_C") if isinstance(lc_default, dict) else "BP_LootAssaultRifle_C"
                spawner_info = {
                    "kind": "loot_spawner",
                    "loot_class": loot_cls,
                    "loot_type": str(p.get("LootType", "")).split("::")[-1],
                    **extract_class_visual_summary(bp_mgr, loot_cls, by_pkg, mesh_index, skel_index),
                }
                map_counts["spawners"] += 1
            elif cls == "BP_DemoEnemySpawner_C":
                targets = bp_mgr.demo_spawner_targets or ["BP_SoldierTest2_C", "BP_SoldierTest3_C"]
                spawner_info = {
                    "kind": "demo_enemy_spawner",
                    "spawn_class": targets[0],
                    "candidate_classes": targets,
                    **extract_class_visual_summary(bp_mgr, targets[0], by_pkg, mesh_index, skel_index),
                }
                map_counts["spawners"] += 1

            cat = classify_actor(cls, bool(parts_out), bool(skeletal_out), bool(lights_out), bool(triggers_out), destructible_info is not None)
            map_counts[f"cat_{cat}"] += 1
            if cls == "StaticMeshActor":
                map_counts["static_mesh_actors"] += 1
            elif cls == "SkeletalMeshActor":
                map_counts["skeletal_mesh_actors"] += 1
            if triggers_out and cat == "trigger":
                map_counts["triggers"] += 1

            actor_rec: dict = {
                "id": aid,
                "owner": mid,
                "class": cls,
                "class_id": bp_mgr.class_ids.get(cls, 0),
                "category": cat,
                "name": actor["name"],
                "label": p.get("ActorLabel", actor["name"]),
                "guid": p.get("ActorGuid", ""),
                "hidden": bool(p.get("bHidden", False) or p.get("bIsEditorOnlyActor", False)),
                "tags": simple(p.get("Tags", [])),
                "transform": a_transform,
                "parts": parts_out,
                "skeletal_parts": skeletal_out,
            }
            if start_info is not None:
                actor_rec["start"] = start_info
            if spawner_info is not None:
                actor_rec["spawner"] = spawner_info
            if destructible_info is not None:
                actor_rec["destructible"] = destructible_info
            if lights_out:
                actor_rec["lights"] = lights_out
            if triggers_out:
                actor_rec["triggers"] = triggers_out
            actors_out.append(actor_rec)

        map_counts["actors"] = len(actors_out)
        counts.update(map_counts)
        rel_map_path = finfo["path"]
        map_cat = "test" if "/TestLevels/" in rel_map_path else ("addon" if "/Addons/" in rel_map_path else "demo")
        maps_out.append({
            "id": mid,
            "name": Path(rel_map_path).stem,
            "path": rel_map_path,
            "source": finfo["package"],
            "category": map_cat,
            "mode": gm_name,
            "mode_id": gm_id,
            "ue5_version": row["version"],
            "counts": dict(sorted(map_counts.items())),
            "actors": actors_out,
        })

    counts["maps"] = len(maps_out)
    mesh_catalog = {
        str(k): {
            "file": f"meshes/{k}.fpm",
            "name": v["name"],
            "path": v["path"],
            "package": v["package"],
            "triangles": v["triangles"],
            "vertices": v["vertices"],
            "bounds_fp_m": v["bounds_fp_m"],
        }
        for k, v in sorted(mesh_index.items())
    }
    skeletal_catalog = {
        str(k): {
            "file": f"skeletal/{k}.fpa",
            "name": v["name"],
            "path": v["path"],
            "package": v["package"],
            "format": v["format"],
            "joints": v["joints"],
            "triangles": v["triangles"],
            "vertices": v["vertices"],
            "bounds_fp_m": v["bounds_fp_m"],
        }
        for k, v in sorted(skel_index.items())
    }
    return {
        "schema": "foreplay.voyager_world/1",
        "coordinate_system": {
            "name": "foreplay_y_up_meters",
            "axis_mapping": "[UE.Y*0.01, UE.Z*0.01, -UE.X*0.01]",
            "quat_mapping": "[-q_ue.y, -q_ue.z, q_ue.x, q_ue.w]",
            "scale_mapping": "[scale_ue.y, scale_ue.z, scale_ue.x]",
            "fpm_fpa_vertices": "FPUE5MSH (.fpm) and FPSKIN01/02 (.fpa) vertices are raw UE cm Z-up; convert [UE.Y*0.01, UE.Z*0.01, -UE.X*0.01] before multiplying by matrix_fp",
        },
        "database_sha256": expected_db_sha,
        "property_sha256": expected_prop_sha,
        "startup": read_startup_settings(root, by_pkg),
        "meshes_dir": "meshes",
        "skeletal_dir": "skeletal",
        "mesh_catalog": mesh_catalog,
        "skeletal_catalog": skeletal_catalog,
        "counts": dict(sorted(counts.items())),
        "blueprint_stats": dict(sorted(bp_stats.items())),
        "unresolved_engine_meshes": dict(sorted(unresolved_meshes.items())),
        "unresolved_skeletal_meshes": dict(sorted(unresolved_skeletal.items())),
        "maps": maps_out,
    }


def verify_scene(db: sqlite3.Connection, scene_dir: Path, expected_prop_sha: str, expected_db_sha: str) -> dict:
    """Offline source-free verification over all extracted .fpm, .fpa, mesh-bounds.json, and world.json."""
    meshes_dir = scene_dir / "meshes"
    skel_dir = scene_dir / "skeletal"
    mesh_index = {int(k): v for k, v in json.loads((meshes_dir / "mesh-index.json").read_bytes()).items()}
    mesh_bounds = {int(k): v for k, v in json.loads((scene_dir / "mesh-bounds.json").read_bytes()).items()}
    skel_index = {int(k): v for k, v in json.loads((skel_dir / "skeletal-index.json").read_bytes()).items()}

    db_static = {i: sha for i, sha in db.execute("SELECT id, sha256 FROM files WHERE class='StaticMesh'")}
    db_skel = {i: sha for i, sha in db.execute("SELECT id, sha256 FROM files WHERE class='SkeletalMesh'")}
    require(set(mesh_index) == set(db_static), "static_mesh_coverage_mismatch")
    require(set(db_static).issubset(set(mesh_bounds)), "mesh_bounds_coverage")
    require(set(skel_index) == set(db_skel), "skeletal_mesh_coverage_mismatch")

    mesh_stats: Counter = Counter()
    for mid, row in mesh_index.items():
        require(row["source"] == db_static[mid].hex(), "mesh_source_sha_mismatch")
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

    skel_stats: Counter = Counter()
    for sid, row in skel_index.items():
        require(row["source"] == db_skel[sid].hex(), "skel_source_sha_mismatch")
        fpa_path = skel_dir / f"{sid}.fpa"
        require(fpa_path.is_file() and not fpa_path.is_symlink(), "missing_fpa")
        raw = fpa_path.read_bytes()
        require(hashlib.sha256(raw).hexdigest() == row["sha256"], "fpa_sha256_mismatch")
        validate_fpa(raw, row)
        skel_stats.update(skeletal=1, vertices=row["vertices"], triangles=row["triangles"], joints=row["joints"], bytes=len(raw))
        skel_stats[row["format"]] += 1
        if row["joints"] <= 256:
            skel_stats["joints_le_256"] += 1
        else:
            skel_stats["joints_gt_256"] += 1

    world = json.loads((scene_dir / "world.json").read_bytes())
    require(world["schema"] == "foreplay.voyager_world/1", "world_schema")
    require(world["database_sha256"] == expected_db_sha and world["property_sha256"] == expected_prop_sha, "world_provenance")
    db_maps = {i for i, in db.execute("SELECT id FROM files WHERE class='World'")}
    require({m["id"] for m in world["maps"]} == db_maps and len(world["maps"]) == 22, "world_map_coverage")

    checked_parts = 0
    checked_skeletal_parts = 0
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
            for sp in a["skeletal_parts"]:
                checked_skeletal_parts += 1
                if sp["skeletal_file"] is not None:
                    require((scene_dir / sp["skeletal_file"]).is_file(), "missing_part_skeletal_file")
                    require(sp["skeletal_id"] in skel_index, "missing_part_skeletal_id")

    game_unresolved = {k: v for k, v in world["unresolved_engine_meshes"].items() if not k.startswith("/engine/")}
    require(not game_unresolved, f"unresolved_game_meshes:{game_unresolved}")
    require(not world["unresolved_skeletal_meshes"], f"unresolved_skeletal:{world['unresolved_skeletal_meshes']}")

    return {
        "static_meshes": dict(mesh_stats),
        "skeletal_meshes": dict(skel_stats),
        "world_counts": world["counts"],
        "checked_parts": checked_parts,
        "checked_skeletal_parts": checked_skeletal_parts,
        "checked_instances": checked_instances,
        "unresolved_engine_meshes": world["unresolved_engine_meshes"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_UE_ROOT, help="Read-only VoyagerThirdPersonShooter project root.")
    parser.add_argument("--codec", type=Path, default=DEFAULT_CODEC, help="foreplay-surface-codec binary.")
    parser.add_argument("--scene-dir", type=Path, default=SCENE_DIR, help="Output scene directory.")
    parser.add_argument("--resume", action="store_true", help="Reuse digest-matched cooked .fpm/.fpa meshes.")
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
            bundle = VoyagerBundle(root, codec, db)

            print("Extracting StaticMeshes...", file=sys.stderr, flush=True)
            mesh_index, _, mesh_stats = write_all_meshes(bundle, scene_dir, resume=args.resume)
            print("StaticMeshes:", dict(mesh_stats), file=sys.stderr, flush=True)

            print("Extracting SkeletalMeshes...", file=sys.stderr, flush=True)
            skel_index, skel_stats = write_all_skeletal(bundle, scene_dir, resume=args.resume)
            print("SkeletalMeshes:", dict(skel_stats), file=sys.stderr, flush=True)

            print("Compiling 22 .umap worlds...", file=sys.stderr, flush=True)
            world = compile_world(root, db, mesh_index, skel_index, expected_prop_sha, expected_db_sha)
            world_bytes = json.dumps(world, sort_keys=True, separators=(",", ":"), allow_nan=False, ensure_ascii=False).encode()
            publish(scene_dir / "world.json", world_bytes)
            print(f"Wrote world.json ({len(world_bytes)} bytes)", file=sys.stderr, flush=True)

        summary = verify_scene(db, scene_dir, expected_prop_sha, expected_db_sha)
    print(json.dumps(summary, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
