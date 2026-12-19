#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Additive Hyper asset gap extractor and offline verifier.

Closes remaining extraction gaps from HyperGameDevSuiteCoreGDSC without mutating
existing `foreplay-player` receipts (`world.json`, `world-index.json`,
`surface-mount.json`, `surface-widgets.json`, `motion/native/manifest.json`,
`motion/library/manifest.json`, `terrain.fpl`, `terrain-8873.fpl`):

1. Handles `HyperGameDevSuiteCoreGDSC.uproject` and modified `Config/DefaultEngine.ini`
   while enforcing strict SHA-256 verification on every `.uasset`/`.umap`/`.mp4` source.
2. Cooks all missing SkeletalMeshes (58 newly cooked -> 62/62 total in `motion/extra/`)
   and all missing AnimSequences (1,806 -> 1,913/1,913 total) + all 1,530 curve banks
   via `target/release/examples/cook_motion` into `motion/extra/`.
3. Cooks all 87 excluded StaticMeshes, 65 missing Materials/MaterialInstanceConstants,
   and their referenced Texture2Ds into `scene/meshes_extra/`.
4. Extracts missed World components (`ChildActorComponent`, `SkeletalMeshComponent`,
   `LightComponent`s + sky/fog/cloud/postprocess, `LevelStreamingAlwaysLoaded` /
   `LevelStreamingDynamic`, `PCGManagedISMComponent`, and `LI_Save.umap` `Landscape_0`
   -> `scene/terrain-8875.fpl`) into additive `scene/world_gaps.json`.
5. Extracts full-resolution MainMenu Texture2Ds (`T_GDS_Core_MainMenu`, etc.) and
   `main-menu-bg-05-loop-lightbeams-dust-30fps-6s.mp4` + metadata into `scene/mainmenu/`.
"""
from __future__ import annotations

import argparse
import collections
from contextlib import closing
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sqlite3
import struct
import subprocess
import sys

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from ue_actor_mount import actor as cook_actor_mesh  # noqa: E402
from ue_city_properties import Reader, properties, values  # noqa: E402
from ue_cook_motion import run as run_motion_worker, validate as validate_motion_packet  # noqa: E402
from ue_extract_voyager_scene import (  # noqa: E402
    compute_fpa_bounds,
    fp_aabb_from_ue,
    validate_fpa,
)
from ue_hyper_terrain import decode as decode_terrain, verify as verify_terrain  # noqa: E402
from ue_hyper_world import (  # noqa: E402
    ARCHIVE as DEFAULT_ARCHIVE,
    BASE,
    IDENTITY,
    ONE,
    atomic,
    attrs,
    check,
    data as canonical_json,
    digest,
    packname,
    read_checked,
    read_config,
    ref,
    settings as parse_engine_settings,
    simple,
    vectors,
)
from ue_surface_mesh import (  # noqa: E402
    Bundle,
    albedo_inputs,
    key_name,
    payload,
    publish,
    resolve as resolve_material_chain,
    validate_mesh,
)
from ue_surface_nodes import (  # noqa: E402
    export_range,
    import_links,
    inputs as surface_inputs,
    relevant as surface_relevant,
    route_refs,
    settings as surface_settings,
    technique,
)

DEFAULT_UE_ROOT = Path("/Users/xmacbookm5/Documents/Unreal Projects/HyperGameDevSuiteCoreGDSC")
DEFAULT_CODEC = SCRIPT_DIR / "ue_surface_codec/target/release/foreplay-surface-codec"
DEFAULT_WORKER = Path(os.environ.get("CARGO_TARGET_DIR", BASE / "target")) / "release/examples/cook_motion"
DOC_DIR = BASE / "docs/ports/hyper-gamedev-suite"

LIGHT_AND_ENV_CLASSES = frozenset({
    "DirectionalLightComponent",
    "SkyLightComponent",
    "PointLightComponent",
    "SpotLightComponent",
    "RectLightComponent",
    "LightComponent",
    "SkyAtmosphereComponent",
    "ExponentialHeightFogComponent",
    "VolumetricCloudComponent",
    "PostProcessComponent",
})

GAP_COMPONENT_FIELDS = frozenset({
    "bAbsoluteLocation", "bAbsoluteRotation", "bAbsoluteScale",
    "RelativeLocation", "RelativeRotation", "RelativeScale3D",
    "bHiddenInGame", "bVisible", "bRenderInMainPass", "bIsEditorOnly",
    "SkeletalMesh", "SkinnedAsset", "SkeletalMeshAsset", "OverrideMaterials",
    "AnimClass", "AnimationMode", "AnimationData",
    "ChildActorClass", "ChildActor",
    "Intensity", "LightColor", "Temperature", "bUseTemperature",
    "AttenuationRadius", "InnerConeAngle", "OuterConeAngle",
    "SourceRadius", "SoftSourceRadius", "CastShadows", "CastStaticShadows",
    "CastDynamicShadows", "Mobility", "FogDensity", "FogHeightFalloff",
    "bRealTimeCapture", "bAffectsWorld", "Cubemap",
})


class RawBundle(Bundle):
    """Unfiltered Bundle over all `index.sqlite` packages (no `EXCLUDED` drop)."""

    def __init__(self, key_name_str: str, root: Path, codec: Path, db: sqlite3.Connection) -> None:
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
        self.folder = DEFAULT_ARCHIVE / "scene/meshes"


def cook_skeletal_with_meta(bundle: RawBundle, mesh_id: int) -> tuple[bytes, int, dict]:
    """Cook SkeletalMesh via ue_actor_mount.actor and validate FPSKIN01/02 bounds & weights."""
    raw_buf, skel_id, stats = cook_actor_mesh(bundle, mesh_id)
    raw_bytes = bytes(raw_buf)
    magic = raw_bytes[:8].decode()
    ue_bounds = compute_fpa_bounds(raw_bytes)
    meta = {
        "format": magic,
        "influences": 12 if magic == "FPSKIN02" else 8,
        "joints": stats["joints"],
        "vertices": stats["vertices"],
        "triangles": stats["triangles"],
        "materials": stats["materials"],
        "skeleton_id": skel_id,
        "bounds_ue_cm": ue_bounds,
        "bounds_fp_m": fp_aabb_from_ue(ue_bounds),
    }
    validate_fpa(raw_bytes, meta)
    return raw_bytes, skel_id, meta


def cook_extra_meshes_and_materials(
    bundle: RawBundle,
    archive: Path,
    root: Path,
    db: sqlite3.Connection,
    props_path: Path,
    resume: bool,
) -> dict:
    """Cook the 87 excluded StaticMeshes, 65 missing Materials, and their Texture2Ds into scene/meshes_extra/."""
    base_meshes = archive / "scene/meshes"
    extra_dir = archive / "scene/meshes_extra"
    extra_dir.mkdir(parents=True, exist_ok=True, mode=0o700)

    base_mesh_idx = json.loads((base_meshes / "mesh-index.json").read_bytes())
    base_mat_idx = json.loads((base_meshes / "material-index.json").read_bytes())
    base_tex_idx = json.loads((base_meshes / "texture-index.json").read_bytes())

    # 1. StaticMeshes missing from scene/meshes/mesh-index.json
    mesh_manifest = extra_dir / "mesh-extra-index.json"
    prev_meshes = json.loads(mesh_manifest.read_bytes()) if resume and mesh_manifest.exists() else {}
    mesh_records: dict[str, dict] = {}
    mesh_bounds: dict[str, list] = {}
    sm_rows = db.execute("SELECT id, path, sha256 FROM files WHERE class='StaticMesh' ORDER BY id").fetchall()
    cooked_sm = reused_sm = 0
    for mid, path, sha in sm_rows:
        if str(mid) in base_mesh_idx:
            continue
        src_hex = sha.hex()
        out_path = extra_dir / f"{mid}.fpm"
        old = prev_meshes.get(str(mid), {})
        if (
            resume
            and old.get("source") == src_hex
            and old.get("sha256")
            and out_path.is_file()
            and not out_path.is_symlink()
        ):
            raw = out_path.read_bytes()
            if digest(raw) == old["sha256"]:
                sec = validate_mesh(raw, old)
                pts = memoryview(raw)[20 + 12 * sec : 20 + 12 * sec + 32 * old["vertices"]].cast("f")
                ue_b = [[fn(pts[axis::8]) for axis in range(3)] for fn in (min, max)]
                del pts
                mesh_bounds[str(mid)] = ue_b
                mesh_records[str(mid)] = old
                reused_sm += 1
                continue
        (mdata, tris, verts, uv), slots = bundle.mesh(mid)
        raw = bytes(mdata)
        row = {
            "name": Path(path).stem,
            "path": path,
            "source": src_hex,
            "sha256": digest(raw),
            "triangles": tris,
            "vertices": verts,
            "uv": uv,
            "materials": [m for m, _ in slots],
        }
        sec = validate_mesh(raw, row)
        row["sections"] = sec
        pts = memoryview(raw)[20 + 12 * sec : 20 + 12 * sec + 32 * verts].cast("f")
        ue_b = [[fn(pts[axis::8]) for axis in range(3)] for fn in (min, max)]
        del pts
        row["bounds_ue_cm"] = ue_b
        row["bounds_fp_m"] = fp_aabb_from_ue(ue_b)
        publish(out_path, raw)
        mesh_bounds[str(mid)] = ue_b
        mesh_records[str(mid)] = row
        cooked_sm += 1

    # 2. Missing Materials / MaterialInstanceConstants
    all_mats = db.execute(
        "SELECT id, path, class FROM files WHERE class IN ('Material','MaterialInstanceConstant') ORDER BY id"
    ).fetchall()
    missing_mat_ids = {mid for mid, _, _ in all_mats if str(mid) not in base_mat_idx}
    mat_prop_rows = {}
    if missing_mat_ids:
        id_by_path = {p: i for i, p, _ in all_mats}
        with gzip.open(props_path, "rb") as stream:
            for line in stream:
                head = line[:400]
                if b'"primary":"Material"' in head or b'"primary":"MaterialInstanceConstant"' in head:
                    row = json.loads(line)
                    rid = id_by_path.get(row["path"])
                    if rid in missing_mat_ids:
                        mat_prop_rows[rid] = row

    extra_mat_records: dict[int, dict] = {}
    for mid, path, cls in all_mats:
        if mid not in missing_mat_ids:
            continue
        data_bytes, d, h, tags, _ = bundle.package(mid)
        props = values({"properties": tags})
        parent = bundle.ref(d, props.get("Parent"))
        record = {"source": bundle.by_id[mid][2].hex(), "parent": parent, "refs": [], "path": path}
        choices = {}
        for pkey in ("Texture", "Vector", "Scalar"):
            for entry in props.get(pkey + "ParameterValues", []):
                val = values(entry)
                pname = key_name(values(val.get("ParameterInfo", {})).get("Name", ""))
                x = val.get("ParameterValue")
                if pkey == "Texture":
                    x = bundle.ref(d, x)
                    if x:
                        record["refs"].append(x)
                if pname and x is not None:
                    choices[pname] = x
        if cls == "Material" and mid in mat_prop_rows:
            prow = mat_prop_rows[mid]
            nodes_out, inputs_out, refs_out = [], [], []
            counts = collections.Counter()
            with (root / prow["path"]).open("rb") as fh:
                def _rd(file, offset, n):
                    file.seek(offset)
                    return file.read(n)
                for o in prow["objects"]:
                    k = o["class"]
                    if not surface_relevant(k):
                        continue
                    oid = o["id"]
                    otags, _ = technique(fh, h, d, o, counts, _rd)
                    nodes_out.append([oid, k, surface_settings(otags, k)])
                    inputs_out.extend(surface_inputs(otags, oid, counts))
                    refs_out.extend(import_links(d.pkg, otags, bundle.by_name, oid))
            srow = {
                "nodes": nodes_out,
                "inputs": inputs_out,
                "refs": refs_out,
                "reroutes": route_refs(prow, {n[0] for n in nodes_out}, counts),
            }
            route = albedo_inputs(srow)
            bump = albedo_inputs(srow, "Normal")
            for j, k, _ in srow["nodes"]:
                if k not in {"MaterialExpressionVectorParameter", "MaterialExpressionScalarParameter"}:
                    continue
                start, a, end, _ = export_range(h, d, j)
                p = values({"properties": properties(d, Reader(data_bytes, start + a, start + end))})
                if "ParameterName" in p and "DefaultValue" in p:
                    choices.setdefault(key_name(p["ParameterName"]), p["DefaultValue"])
            for node, field, tex in srow["refs"]:
                if field != "Texture" or tex not in bundle.by_id:
                    continue
                record["refs"].append(tex)
                if node in bump and bundle.by_id[tex][3] == "Texture2D":
                    role = key_name(Path(bundle.by_id[tex][0]).stem.split("_")[-1])
                    if role in {"n", "normal", "normals", "normalmap"}:
                        record.setdefault("normal", tex)
                if node in route and bundle.by_id[tex][3] == "Texture2D":
                    role = key_name(Path(bundle.by_id[tex][0]).stem.split("_")[-1])
                    if role in {"d", "bc", "diffuse", "basecolor", "albedo", "color", "rgb", "a"}:
                        record.setdefault("texture", tex)
            record["masked"] = any(
                k == "Material" and dict(t).get("BlendMode") == "BLEND_Masked"
                for _, k, t in srow["nodes"]
            )
        for role in ("normal", "normaltexture", "normalmap", "normaltex"):
            tex = choices.get(role)
            if type(tex) is int and tex in record["refs"] and bundle.by_id[tex][3] == "Texture2D":
                record["normal"] = tex
                break
        for role in ("basecolortexture", "basecolor", "albedo", "diffuse", "basetexture", "diffusetexture", "albedotexture"):
            tex = choices.get(role)
            if type(tex) is int and tex in record["refs"] and bundle.by_id[tex][3] == "Texture2D":
                record["texture"] = tex
                break
        for role in ("basecolor", "surfacecolor", "color", "tint", "colormultiplier", "albedo", "diffusecolor"):
            v = choices.get(role)
            if isinstance(v, (tuple, list)) and len(v) == 4 and all(map(math.isfinite, v)):
                record["tint"] = [min(max(x, 0), 16) for x in v[:3]]
                break
        for role in ("roughness", "metallic"):
            v = choices.get(role)
            if type(v) is float and math.isfinite(v):
                record[role] = max(0, min(1, v))
        extra_mat_records[mid] = record

    merged_mat_records = {int(k): v for k, v in base_mat_idx.items()}
    merged_mat_records.update(extra_mat_records)
    resolved_extra_mats = {str(mid): resolve_material_chain(merged_mat_records, mid) for mid in sorted(extra_mat_records)}

    # 3. Missing Texture2Ds referenced by extra materials
    tex_manifest = extra_dir / "texture-extra-index.json"
    prev_tex = json.loads(tex_manifest.read_bytes()) if resume and tex_manifest.exists() else {}
    needed_tex: set[int] = set()
    normals_set: set[int] = set()
    for row in resolved_extra_mats.values():
        if "normal" in row:
            normals_set.add(row["normal"])
            needed_tex.add(row["normal"])
        if "texture" in row:
            needed_tex.add(row["texture"])
    # Also ensure every Texture2D referenced directly in extra material refs is extracted if needed
    for rec in extra_mat_records.values():
        for ref_id in rec.get("refs", ()):
            if ref_id in bundle.by_id and bundle.by_id[ref_id][3] == "Texture2D":
                needed_tex.add(ref_id)

    tex_records: dict[str, dict] = {}
    cooked_tex = reused_tex = 0
    for tid in sorted(needed_tex):
        if str(tid) in base_tex_idx:
            continue
        src_hex = bundle.by_id[tid][2].hex()
        out_path = extra_dir / f"{tid}.fpt"
        old = prev_tex.get(str(tid), {})
        if (
            resume
            and old.get("source") == src_hex
            and old.get("sha256")
            and out_path.is_file()
            and not out_path.is_symlink()
        ):
            raw = out_path.read_bytes()
            if digest(raw) == old["sha256"]:
                tex_records[str(tid)] = old
                reused_tex += 1
                continue
        data_bytes, _, _, tags, tail = bundle.package(tid)
        source = values(values({"properties": tags})["Source"])
        check(source.get("NumSlices", 1) == 1, f"texture_slices {tid}")
        fmt = source.get("Format", "TSF_BGRA8")
        kind = source.get("CompressionFormat", "TSCF_None")
        tex = bundle.unpack(
            payload(data_bytes, tail),
            ("tex-linear" if tid in normals_set else "tex", str(source["SizeX"]), str(source["SizeY"]), fmt, kind),
        )
        publish(out_path, tex)
        tex_records[str(tid)] = {"sha256": digest(tex), "source": src_hex, "path": bundle.by_id[tid][0]}
        cooked_tex += 1

    publish(mesh_manifest, json.dumps(mesh_records, sort_keys=True, indent=2).encode() + b"\n")
    publish(extra_dir / "mesh-extra-bounds.json", json.dumps(mesh_bounds, sort_keys=True).encode())
    publish(extra_dir / "material-extra-index.json", json.dumps({str(k): v for k, v in extra_mat_records.items()}, sort_keys=True).encode())
    publish(extra_dir / "materials-extra.json", json.dumps(resolved_extra_mats, sort_keys=True).encode())
    publish(tex_manifest, json.dumps(tex_records, sort_keys=True, indent=2).encode() + b"\n")

    return {
        "static_meshes_total_extra": len(mesh_records),
        "static_meshes_newly_cooked": cooked_sm,
        "static_meshes_reused": reused_sm,
        "materials_extra": len(resolved_extra_mats),
        "textures_extra": len(tex_records),
        "textures_newly_cooked": cooked_tex,
        "textures_reused": reused_tex,
    }


def cook_extra_motion(
    bundle: RawBundle,
    archive: Path,
    root: Path,
    db: sqlite3.Connection,
    worker_bin: Path,
    props_path: Path,
    resume: bool,
) -> dict:
    """Cook all 58 missing SkeletalMeshes, 1,806 missing AnimSequences, and 1,530 curves into motion/extra/."""
    motion_dir = archive / "motion"
    extra_dir = motion_dir / "extra"
    extra_dir.mkdir(parents=True, exist_ok=True, mode=0o700)

    # 1. SkeletalMeshes (all 62 in DB; 2855..2858 already exist in motion/, cook all 58 missing)
    existing_standalone = {2855, 2856, 2857, 2858}
    skel_manifest = extra_dir / "skeletal-index.json"
    prev_skel = json.loads(skel_manifest.read_bytes()) if resume and skel_manifest.exists() else {}
    skm_rows = db.execute("SELECT id, path, sha256 FROM files WHERE class='SkeletalMesh' ORDER BY id").fetchall()
    skel_records: dict[str, dict] = {}
    cooked_skm = reused_skm = 0
    for mid, path, sha in skm_rows:
        src_hex = sha.hex()
        if mid in existing_standalone:
            ref_path = motion_dir / f"{mid}.fpa"
            check(ref_path.is_file(), f"Missing standalone {ref_path}")
            raw = ref_path.read_bytes()
            magic, n_j, n_v, n_i, _ = struct.unpack_from("<8s4I", raw)
            row = {
                "file": f"../{mid}.fpa",
                "existing": True,
                "path": path,
                "source": src_hex,
                "sha256": digest(raw),
                "format": magic.decode(),
                "joints": n_j,
                "vertices": n_v,
                "triangles": n_i // 3,
                "bytes": len(raw),
            }
            validate_fpa(raw, row)
            skel_records[str(mid)] = row
            continue

        out_path = extra_dir / f"{mid}.fpa"
        old = prev_skel.get(str(mid), {})
        if (
            resume
            and old.get("source") == src_hex
            and old.get("sha256")
            and out_path.is_file()
            and not out_path.is_symlink()
        ):
            raw = out_path.read_bytes()
            if digest(raw) == old["sha256"]:
                validate_fpa(raw, old)
                skel_records[str(mid)] = old
                reused_skm += 1
                continue

        raw, skel_id, meta = cook_skeletal_with_meta(bundle, mid)
        atomic(out_path, raw)
        skel_records[str(mid)] = {
            "file": f"{mid}.fpa",
            "existing": False,
            "path": path,
            "source": src_hex,
            "sha256": digest(raw),
            "bytes": len(raw),
            **meta,
        }
        cooked_skm += 1

    atomic(skel_manifest, json.dumps(skel_records, sort_keys=True, indent=2).encode() + b"\n")

    # 2. CH_Char_MainMenu binding metadata (SKM_Quinn 2857 + Anim_Sitting_Idle 2011)
    mainmenu_char = {}
    with gzip.open(props_path, "rb") as stream:
        for line in stream:
            if b'"Content/Hyper/MainMenu/MenuCharacter/CH_Char_MainMenu.uasset"' in line[:300]:
                row = json.loads(line)
                if row["path"] == "Content/Hyper/MainMenu/MenuCharacter/CH_Char_MainMenu.uasset":
                    mesh_comp = next(o for o in row["objects"] if o["class"] == "SkeletalMeshComponent")
                    p = attrs(mesh_comp)
                    anim_data = attrs(p.get("AnimationData", {})) if isinstance(p.get("AnimationData"), dict) else {}
                    skm_pkg = packname(row, p.get("SkeletalMesh") or p.get("SkinnedAsset"))
                    abp_pkg = packname(row, p.get("AnimClass"))
                    anim_pkg = packname(row, anim_data.get("AnimToPlay"))
                    mainmenu_char = {
                        "schema": "foreplay.hyper_mainmenu_character/1",
                        "blueprint_id": bundle.by_name.get("/game/hyper/mainmenu/menucharacter/ch_char_mainmenu"),
                        "blueprint_path": row["path"],
                        "skeletal_mesh_id": bundle.by_name.get(skm_pkg),
                        "skeletal_mesh_file": f"../{bundle.by_name.get(skm_pkg)}.fpa",
                        "anim_blueprint_id": bundle.by_name.get(abp_pkg),
                        "anim_to_play_id": bundle.by_name.get(anim_pkg),
                        "anim_to_play_clip": f"{bundle.by_name.get(anim_pkg)}.fpclip.fp",
                        "relative_location_cm": p.get("RelativeLocation", IDENTITY),
                        "relative_rotation_deg": p.get("RelativeRotation", IDENTITY),
                        "relative_scale": p.get("RelativeScale3D", ONE),
                    }
                    break
    check(mainmenu_char.get("skeletal_mesh_id") == 2857 and mainmenu_char.get("anim_to_play_id") == 2011, "CH_Char_MainMenu mismatch")
    atomic(extra_dir / "mainmenu-character.json", json.dumps(mainmenu_char, sort_keys=True, indent=2).encode() + b"\n")

    # 3. Missing AnimSequences (1,806) & all AnimCurves (1,530) via cook_motion worker
    catalog = json.loads((motion_dir / "catalog.json").read_bytes())
    native_manifest = json.loads((motion_dir / "native/manifest.json").read_bytes())
    native_clips = set(native_manifest["records"])
    missing_clips = [c for c in catalog["clips"] if c["index"] not in native_clips]
    all_curves = list(catalog["curves"])

    manifest_path = extra_dir / "manifest.json"
    prev_manifest = json.loads(manifest_path.read_bytes()) if resume and manifest_path.exists() else {}
    prev_clips = prev_manifest.get("clips", {})
    prev_curves = prev_manifest.get("curves", {})

    file_rows = {
        r["id"]: dict(r)
        for r in db.execute("SELECT id, path, sha256, size FROM files")
    }

    clip_records: dict[str, dict] = {}
    curve_records: dict[str, dict] = {}
    raw_cache_id: int | None = None
    raw_cache_bytes = b""
    cooked_clips = reused_clips = cooked_curves = reused_curves = 0
    clip_bytes = curve_bytes = 0

    check(worker_bin.is_file(), f"Missing cook_motion binary at {worker_bin}")
    with subprocess.Popen([str(worker_bin.resolve())], stdin=subprocess.PIPE, stdout=subprocess.PIPE) as worker:
        try:
            for kind, items, prev_map, out_map in (
                (1, missing_clips, prev_clips, clip_records),
                (2, all_curves, prev_curves, curve_records),
            ):
                for row in items:
                    idx_name = row["index"]
                    fid = row["file_id"]
                    info = file_rows[fid]
                    check(info["path"] == row["path"], f"catalog path mismatch {idx_name}")
                    idx_path = motion_dir / idx_name
                    idx_bytes = idx_path.read_bytes()
                    out_name = idx_name + ".fp"
                    out_path = extra_dir / out_name
                    old = prev_map.get(idx_name, {})
                    src_hex = info["sha256"].hex()
                    idx_hex = digest(idx_bytes)
                    if (
                        resume
                        and old.get("source") == src_hex
                        and old.get("index_sha256") == idx_hex
                        and old.get("sha256")
                        and out_path.is_file()
                        and not out_path.is_symlink()
                    ):
                        packet = out_path.read_bytes()
                        if digest(packet) == old["sha256"]:
                            validate_motion_packet(kind, idx_bytes, packet)
                            out_map[idx_name] = old
                            if kind == 1:
                                reused_clips += 1
                                clip_bytes += len(packet)
                            else:
                                reused_curves += 1
                                curve_bytes += len(packet)
                            continue
                    if raw_cache_id != fid:
                        raw_cache_bytes = read_checked(root, info)
                        raw_cache_id = fid
                    packet = run_motion_worker(worker, kind, idx_bytes, raw_cache_bytes)
                    validate_motion_packet(kind, idx_bytes, packet)
                    atomic(out_path, packet)
                    out_map[idx_name] = {
                        "file": out_name,
                        "file_id": fid,
                        "path": row["path"],
                        "source": src_hex,
                        "index_sha256": idx_hex,
                        "sha256": digest(packet),
                        "bytes": len(packet),
                        **(
                            {
                                "skeleton_id": row["skeleton_id"],
                                "duration": row["duration"],
                                "joints": row["joints"],
                                "root_motion": row["root_motion"],
                                "additive": row["additive"],
                            }
                            if kind == 1
                            else {"channels": row["channels"]}
                        ),
                    }
                    if kind == 1:
                        cooked_clips += 1
                        clip_bytes += len(packet)
                    else:
                        cooked_curves += 1
                        curve_bytes += len(packet)
            worker.stdin.write(b"\0")
            worker.stdin.close()
            check(worker.wait(timeout=30) == 0, "cook_motion worker failed")
        finally:
            if worker.poll() is None:
                worker.kill()

    categories = collections.Counter()
    for row in missing_clips:
        p = row["path"]
        for tag in ("Sword_Shield", "Sword", "Bow", "Dodge", "HeavyHitReact", "Sitting", "Pistol", "Rifle", "Shotgun", "Blade", "Spear", "Dagger", "Staff"):
            if tag.lower() in p.lower():
                categories[tag] += 1

    manifest = {
        "schema": "foreplay.hyper_motion_extra/1",
        "native_existing_clips": len(native_clips),
        "extra_clips": len(clip_records),
        "total_clips_covered": len(native_clips) + len(clip_records),
        "catalog_clips_total": len(catalog["clips"]),
        "extra_curves": len(curve_records),
        "skeletal_newly_cooked": sum(1 for v in skel_records.values() if not v["existing"]),
        "skeletal_total": len(skel_records),
        "clip_bytes": clip_bytes,
        "curve_bytes": curve_bytes,
        "categories": dict(sorted(categories.items())),
        "mainmenu_character": mainmenu_char,
        "clips": clip_records,
        "curves": curve_records,
    }
    atomic(manifest_path, canonical_json(manifest))
    return {
        "skeletal_newly_cooked": sum(1 for v in skel_records.values() if not v["existing"]),
        "skeletal_total": len(skel_records),
        "clips_extra_total": len(clip_records),
        "clips_newly_cooked": cooked_clips,
        "clips_reused": reused_clips,
        "curves_extra_total": len(curve_records),
        "curves_newly_cooked": cooked_curves,
        "curves_reused": reused_curves,
        "categories": dict(sorted(categories.items())),
    }


class BlueprintTemplates:
    """Resolve both SCS/InheritableComponentHandler AND CDO subobject component defaults across BP chains."""

    def __init__(self, pkg_lookup: dict[str, int]) -> None:
        self.pkg_lookup = pkg_lookup
        self.types: dict[str, tuple[str, list, dict] | None] = {}
        self.resolved: dict[str, dict] = {}

    def _extract_fields(self, row: dict, node: dict) -> dict:
        p = attrs(node)
        out = {k: simple(v) for k, v in p.items() if k in GAP_COMPONENT_FIELDS}
        for ref_key in ("SkeletalMesh", "SkinnedAsset", "SkeletalMeshAsset", "AnimClass", "ChildActorClass", "Cubemap"):
            if ref_key in p:
                out[ref_key] = packname(row, p[ref_key])
        if "OverrideMaterials" in p:
            out["OverrideMaterials"] = [packname(row, v) for v in p["OverrideMaterials"]]
        if "AnimationData" in p and isinstance(p["AnimationData"], dict):
            ad = attrs(p["AnimationData"])
            if "AnimToPlay" in ad:
                out["AnimToPlay"] = packname(row, ad["AnimToPlay"])
        return out

    def index(self, row: dict) -> None:
        nodes = row["objects"]
        bp = next((attrs(n) for n in nodes if n["class"] == "Blueprint"), None)
        if not bp or not bp.get("GeneratedClass"):
            return
        name = ref(row, bp["GeneratedClass"])
        if not name.endswith("_C"):
            return
        parent = ref(row, bp.get("ParentClass"))
        scs_items = []

        def reg(desc: dict, override: bool) -> None:
            i = desc.get("ComponentTemplate", 0)
            if i <= 0 or i > len(nodes):
                return
            node = nodes[i - 1]
            if not node["class"].endswith("Component"):
                return
            if override:
                ident = desc.get("ComponentKey", {})
                var = ident.get("SCSVariableName")
                guid = ident.get("AssociatedGuid")
                owner = ref(row, ident.get("OwnerClass"))
            else:
                var = desc.get("InternalVariableName")
                guid = desc.get("VariableGuid")
                owner = name
            if not var or not guid:
                return
            scs_items.append((var, guid, owner, node["class"], self._extract_fields(row, node), override))

        handler = bp.get("InheritableComponentHandler")
        for n in nodes:
            if n["class"] == "SCS_Node":
                reg(attrs(n), False)
            elif n["class"] == "InheritableComponentHandler" and handler == n["id"]:
                for t in simple(attrs(n).get("Records", [])):
                    reg(t, True)

        cdo_subs: dict[str, tuple[str, dict]] = {}
        cdo = next((n for n in nodes if n["name"].startswith("Default__") and n["class"] == name), None)
        if cdo:
            for n in nodes:
                if n["outer"] == cdo["id"] and n["class"].endswith("Component"):
                    cdo_subs[n["name"]] = (n["class"], self._extract_fields(row, n))

        if name in self.types:
            self.types[name] = None
        else:
            self.types[name] = (parent, scs_items, cdo_subs)

    def resolve(self, name: str, stack: tuple[str, ...] = ()) -> tuple[dict, dict]:
        if name in self.resolved:
            return self.resolved[name]
        check(name not in stack and len(stack) < 64, "Cyclic parent Blueprint")
        entry = self.types.get(name)
        if not entry:
            return {}, {}
        parent, local_scs, local_cdo = entry
        p_scs, p_cdo = self.resolve(parent, stack + (name,))
        scs = dict(p_scs)
        for var, guid, owner, kind, vals, override in local_scs:
            if override:
                prior = scs.get(var)
                if not prior or prior[:3] != (guid, owner, kind):
                    continue
                vals = {**prior[3], **vals}
            scs[var] = (guid, owner, kind, vals)
        cdo = {k: (v[0], dict(v[1])) for k, v in p_cdo.items()}
        for cname, (ckind, vals) in local_cdo.items():
            if cname in cdo and cdo[cname][0] == ckind:
                cdo[cname] = (ckind, {**cdo[cname][1], **vals})
            else:
                cdo[cname] = (ckind, vals)
        self.resolved[name] = (scs, cdo)
        return scs, cdo

    def bind_actor(self, row: dict, actor: dict, parts: list[dict]) -> tuple[dict[int, dict], list[tuple[str, str, dict]]]:
        scs, cdo = self.resolve(actor["class"])
        fields = attrs(actor)
        refs = {fields[var]: var for var in scs if type(fields.get(var)) is int and fields[var] > 0}
        bound: dict[int, dict] = {}
        matched_scs: set[str] = set()
        for c in parts:
            cid = c["id"]
            inst = self._extract_fields(row, c)
            var = refs.get(cid, c["name"])
            if var in scs and scs[var][2] == c["class"]:
                bound[cid] = {**scs[var][3], **inst}
                matched_scs.add(var)
            elif c["name"] in cdo and cdo[c["name"]][0] == c["class"]:
                bound[cid] = {**cdo[c["name"]][1], **inst}
            else:
                bound[cid] = inst
        unexported = []
        for var, (_, _, kind, vals) in scs.items():
            if var not in matched_scs and (kind in LIGHT_AND_ENV_CLASSES or kind in ("SkeletalMeshComponent", "ChildActorComponent")):
                unexported.append((var, kind, vals))
        return bound, unexported


def extract_world_gaps(
    bundle: RawBundle,
    archive: Path,
    db: sqlite3.Connection,
    props_path: Path,
    prop_receipt: dict,
    world_receipt: dict,
) -> dict:
    """Extract LI_Save.umap Landscape_0 + missed World components into scene/world_gaps.json."""
    world_bytes = (archive / "scene/world.json").read_bytes()
    check(digest(world_bytes) == world_receipt["world_sha256"], "world.json digest changed")
    world = json.loads(world_bytes)

    # Map package_id -> map_id (note external actor packages belong to their PersistentLevel map)
    world_actors = {(a["owner"], a["id"]): (m["id"], a) for m in world["maps"] for a in m["actors"]}
    id_by_path = {r["path"]: r["id"] for r in db.execute("SELECT id, path FROM files")}

    # 1. Extract LI_Save.umap (8875) Landscape_0 -> scene/terrain-8875.fpl
    li_save_row = None
    templates = BlueprintTemplates(bundle.by_name)
    map_rows = []

    sha = hashlib.sha256()
    with gzip.open(props_path, "rb") as stream:
        for line in stream:
            sha.update(line)
            head = line[:500]
            if b'"primary":"Blueprint"' in head:
                templates.index(json.loads(line))
            elif b'.umap"' in head or b'__ExternalActors__' in head:
                row = json.loads(line)
                p = row["path"]
                if p.endswith(".umap") or "__ExternalActors__" in p:
                    map_rows.append(row)
                    if p == "Content/Hyper/Save/Map/LI_Save.umap":
                        li_save_row = row
    check(sha.hexdigest() == prop_receipt["uncompressed_sha256"] == world["property_sha256"], "Property SHA mismatch")
    check(li_save_row is not None, "Missing LI_Save.umap in properties.jsonl.gz")

    raw_8875, summary_8875 = decode_terrain(bundle, 8875, li_save_row)
    w8875, h8875 = verify_terrain(raw_8875)
    terrain_8875_path = archive / "scene/terrain-8875.fpl"
    atomic(terrain_8875_path, raw_8875)
    terrain_8875_meta = {
        "schema": "foreplay.heightfield/1",
        "map": 8875,
        "owner": 8875,
        "bytes": len(raw_8875),
        "sha256": digest(raw_8875),
        "source_sha256": bundle.by_id[8875][2].hex(),
        "summary": summary_8875,
    }
    atomic(archive / "scene/terrain-8875.json", json.dumps(terrain_8875_meta, sort_keys=True, indent=2).encode() + b"\n")

    landscapes = []
    for map_id, fname, owner_id in (
        (9446, "scene/terrain.fpl", 13503),
        (8873, "scene/terrain-8873.fpl", 9931),
        (8875, "scene/terrain-8875.fpl", 8875),
    ):
        fpath = archive / fname
        fraw = fpath.read_bytes()
        lw, lh = verify_terrain(fraw)
        _, ox, oy, oz, sx, sy, sz, _, _ = struct.unpack_from("<8s6dII", fraw)
        landscapes.append({
            "map_id": map_id,
            "owner": owner_id,
            "file": fname,
            "bytes": len(fraw),
            "sha256": digest(fraw),
            "width": lw,
            "height": lh,
            "origin_cm": [ox, oy, oz],
            "scale_cm": [sx, sy, sz],
        })

    # 2. Extract ChildActorComponent, SkeletalMeshComponent, Light/Env components,
    #    LevelStreamingAlwaysLoaded/Dynamic/Volume, and PCGManagedISMComponent
    child_actors = []
    skeletal_components = []
    light_components = []
    level_streaming = []
    pcg_managed_ism = []

    for row in map_rows:
        owner = id_by_path[row["path"]]
        nodes = row["objects"]
        grouped: dict[int, list[dict]] = collections.defaultdict(list)
        for o in nodes:
            if (owner, o["outer"]) in world_actors and o["class"].endswith("Component"):
                grouped[o["outer"]].append(o)

            # LevelStreaming* objects live under World or PersistentLevel
            if o["class"] in ("LevelStreamingAlwaysLoaded", "LevelStreamingDynamic", "LevelStreamingVolume"):
                p = attrs(o)
                wa = p.get("WorldAsset")
                target_pkg = wa[0].casefold() if isinstance(wa, list) and wa else ""
                stream_names = p.get("StreamingLevelNames", [])
                level_streaming.append({
                    "owner": owner,
                    "map_id": owner if owner in {m["id"] for m in world["maps"]} else None,
                    "object_id": o["id"],
                    "class": o["class"],
                    "name": o["name"],
                    "target_package": target_pkg,
                    "target_map_id": bundle.by_name.get(target_pkg, 0),
                    "streaming_level_names": stream_names if isinstance(stream_names, list) else [],
                    "actor_label": p.get("ActorLabel", ""),
                })

            # PCGManagedISMComponent lives under PCGComponent (outer = PCGComponent -> outer = actor)
            if o["class"] == "PCGManagedISMComponent":
                pcg_comp = nodes[o["outer"] - 1] if 0 < o["outer"] <= len(nodes) else None
                actor_id = pcg_comp["outer"] if pcg_comp else 0
                map_id, wactor = world_actors.get((owner, actor_id), (0, {}))
                p = attrs(o)
                desc = attrs(p.get("Descriptor", {})) if isinstance(p.get("Descriptor"), dict) else {}
                sm_pkg = packname(row, desc.get("StaticMesh"))
                gen = p.get("GeneratedComponent")
                gen_name = gen[-1].rsplit(".", 1)[-1] if isinstance(gen, list) and gen else ""
                gen_node = next((x for x in nodes if x["name"] == gen_name), None)
                bi = attrs(desc.get("BodyInstance", {})) if isinstance(desc.get("BodyInstance"), dict) else {}
                pcg_managed_ism.append({
                    "map_id": map_id,
                    "owner": owner,
                    "actor_id": actor_id,
                    "component_id": o["id"],
                    "name": o["name"],
                    "mesh_id": bundle.by_name.get(sm_pkg, 0),
                    "mesh_source": sm_pkg,
                    "generated_component_name": gen_name,
                    "generated_part_id": gen_node["id"] if gen_node else 0,
                    "mobility": desc.get("Mobility", ""),
                    "collision_profile": bi.get("CollisionProfileName", ""),
                    "collision_enabled": bi.get("CollisionEnabled", ""),
                    "root_location_cm": simple(p.get("RootLocation", IDENTITY)),
                    "settings_crc": p.get("SettingsCrc", 0),
                    "data_crc": p.get("DataCrc", 0),
                    "crc": p.get("Crc", 0),
                })

        row_actors = [o["id"] for o in nodes if (owner, o["id"]) in world_actors]
        for actor_id in row_actors:
            parts = grouped.get(actor_id, [])
            map_id, wactor = world_actors[(owner, actor_id)]
            actor_node = nodes[actor_id - 1]
            bound, unexported = templates.bind_actor(row, actor_node, parts)

            def comp_chain(cid: int, seen: set[int] | None = None) -> list[dict]:
                seen = set() if seen is None else seen
                check(cid not in seen and len(seen) < 128, "Cyclic gap component attachment")
                n = nodes[cid - 1]
                p = bound.get(cid, attrs(n))
                parent = p.get("AttachParent", 0)
                anc = comp_chain(parent, seen | {cid}) if isinstance(parent, int) and parent > 0 else []
                mask = sum((1 << j) for j, k in enumerate(("bAbsoluteLocation", "bAbsoluteRotation", "bAbsoluteScale")) if p.get(k))
                return anc + [{"trs": vectors(n, p), "absolute": mask}]

            for c in parts:
                ckind = c["class"]
                cid = c["id"]
                p = bound.get(cid, attrs(c))
                hidden = bool(
                    wactor["hidden"]
                    or p.get("bHiddenInGame", False)
                    or not p.get("bVisible", True)
                    or not p.get("bRenderInMainPass", True)
                    or p.get("bIsEditorOnly", False)
                )
                if ckind == "ChildActorComponent":
                    ca_pkg = p.get("ChildActorClass", "")
                    if not ca_pkg and isinstance(attrs(c).get("ChildActorClass"), int):
                        ca_pkg = packname(row, attrs(c)["ChildActorClass"])
                    ca_name = ref(row, attrs(c).get("ChildActorClass")) if isinstance(attrs(c).get("ChildActorClass"), int) else ""
                    child_actors.append({
                        "map_id": map_id,
                        "owner": owner,
                        "actor_id": actor_id,
                        "actor_class": wactor["class"],
                        "actor_name": wactor["name"],
                        "component_id": cid,
                        "component_name": c["name"],
                        "child_actor_class": ca_name or (Path(ca_pkg).name + "_C" if ca_pkg else ""),
                        "child_actor_package": ca_pkg,
                        "child_actor_class_id": bundle.by_name.get(ca_pkg, 0),
                        "child_actor_export_id": p.get("ChildActor", 0) if isinstance(p.get("ChildActor"), int) else 0,
                        "hidden": hidden,
                        "chain": comp_chain(cid),
                    })
                elif ckind == "SkeletalMeshComponent":
                    sm_pkg = p.get("SkeletalMesh") or p.get("SkinnedAsset") or p.get("SkeletalMeshAsset") or ""
                    abp_pkg = p.get("AnimClass", "")
                    anim_pkg = p.get("AnimToPlay", "")
                    mats = [bundle.by_name.get(m, 0) for m in p.get("OverrideMaterials", []) if isinstance(m, str)]
                    skeletal_components.append({
                        "map_id": map_id,
                        "owner": owner,
                        "actor_id": actor_id,
                        "actor_class": wactor["class"],
                        "actor_name": wactor["name"],
                        "component_id": cid,
                        "component_name": c["name"],
                        "mesh_id": bundle.by_name.get(sm_pkg, 0),
                        "mesh_source": sm_pkg,
                        "anim_class_id": bundle.by_name.get(abp_pkg, 0),
                        "anim_class_source": abp_pkg,
                        "animation_mode": p.get("AnimationMode", ""),
                        "anim_to_play_id": bundle.by_name.get(anim_pkg, 0),
                        "anim_to_play_source": anim_pkg,
                        "materials": mats,
                        "hidden": hidden,
                        "chain": comp_chain(cid),
                    })
                elif ckind in LIGHT_AND_ENV_CLASSES:
                    light_components.append({
                        "map_id": map_id,
                        "owner": owner,
                        "actor_id": actor_id,
                        "actor_class": wactor["class"],
                        "actor_name": wactor["name"],
                        "component_id": cid,
                        "component_name": c["name"],
                        "component_class": ckind,
                        "intensity": p.get("Intensity"),
                        "light_color": p.get("LightColor"),
                        "use_temperature": p.get("bUseTemperature"),
                        "temperature": p.get("Temperature"),
                        "attenuation_radius": p.get("AttenuationRadius"),
                        "inner_cone_angle": p.get("InnerConeAngle"),
                        "outer_cone_angle": p.get("OuterConeAngle"),
                        "source_radius": p.get("SourceRadius"),
                        "cast_shadows": p.get("CastShadows"),
                        "mobility": p.get("Mobility"),
                        "fog_density": p.get("FogDensity"),
                        "real_time_capture": p.get("bRealTimeCapture"),
                        "affects_world": p.get("bAffectsWorld"),
                        "hidden": hidden,
                        "chain": comp_chain(cid),
                    })

            # Also emit un-exported SCS template components on placed actors (e.g. BP_Vendor_Child_*)
            for var, kind, vals in unexported:
                trs = [
                    vals.get("RelativeLocation", IDENTITY),
                    vals.get("RelativeRotation", IDENTITY),
                    vals.get("RelativeScale3D", ONE),
                ]
                mask = sum((1 << j) for j, k in enumerate(("bAbsoluteLocation", "bAbsoluteRotation", "bAbsoluteScale")) if vals.get(k))
                chain = wactor["chain"] + [{"trs": trs, "absolute": mask}]
                hidden = bool(wactor["hidden"] or vals.get("bHiddenInGame", False) or not vals.get("bVisible", True))
                if kind == "ChildActorComponent":
                    ca_pkg = vals.get("ChildActorClass", "")
                    child_actors.append({
                        "map_id": map_id,
                        "owner": owner,
                        "actor_id": actor_id,
                        "actor_class": wactor["class"],
                        "actor_name": wactor["name"],
                        "component_id": 0,
                        "component_name": var,
                        "inherited_scs": True,
                        "child_actor_class": Path(ca_pkg).name + "_C" if ca_pkg else "",
                        "child_actor_package": ca_pkg,
                        "child_actor_class_id": bundle.by_name.get(ca_pkg, 0),
                        "child_actor_export_id": 0,
                        "hidden": hidden,
                        "chain": chain,
                    })
                elif kind == "SkeletalMeshComponent":
                    sm_pkg = vals.get("SkeletalMesh") or vals.get("SkinnedAsset") or vals.get("SkeletalMeshAsset") or ""
                    abp_pkg = vals.get("AnimClass", "")
                    anim_pkg = vals.get("AnimToPlay", "")
                    skeletal_components.append({
                        "map_id": map_id,
                        "owner": owner,
                        "actor_id": actor_id,
                        "actor_class": wactor["class"],
                        "actor_name": wactor["name"],
                        "component_id": 0,
                        "component_name": var,
                        "inherited_scs": True,
                        "mesh_id": bundle.by_name.get(sm_pkg, 0),
                        "mesh_source": sm_pkg,
                        "anim_class_id": bundle.by_name.get(abp_pkg, 0),
                        "anim_class_source": abp_pkg,
                        "animation_mode": vals.get("AnimationMode", ""),
                        "anim_to_play_id": bundle.by_name.get(anim_pkg, 0),
                        "anim_to_play_source": anim_pkg,
                        "materials": [],
                        "hidden": hidden,
                        "chain": chain,
                    })

    gaps = {
        "schema": "foreplay.hyper_world_gaps/1",
        "property_sha256": world["property_sha256"],
        "world_sha256": world_receipt["world_sha256"],
        "counts": {
            "child_actors": len(child_actors),
            "skeletal_components": len(skeletal_components),
            "light_components": len(light_components),
            "level_streaming": len(level_streaming),
            "pcg_managed_ism": len(pcg_managed_ism),
            "landscapes": len(landscapes),
        },
        "child_actors": child_actors,
        "skeletal_components": skeletal_components,
        "light_components": light_components,
        "level_streaming": level_streaming,
        "pcg_managed_ism": pcg_managed_ism,
        "landscapes": landscapes,
    }
    atomic(archive / "scene/world_gaps.json", canonical_json(gaps))
    return gaps["counts"]


def parse_mp4_metadata(mp4_path: Path) -> dict:
    """Parse ISO BMFF MP4 boxes (`mvhd`, `tkhd`, `mdhd`, `stsz`, `avc1`) in pure Python."""
    raw = mp4_path.read_bytes()
    meta: dict = {"bytes": len(raw), "sha256": digest(raw)}

    def walk(start: int, end: int) -> None:
        pos = start
        while pos + 8 <= end:
            size, box = struct.unpack_from(">I4s", raw, pos)
            hdr = 8
            if size == 1:
                size = struct.unpack_from(">Q", raw, pos + 8)[0]
                hdr = 16
            elif size == 0:
                size = end - pos
            if size < hdr or pos + size > end:
                break
            bname = box.decode("latin1")
            body = pos + hdr
            bend = pos + size
            if bname in ("moov", "trak", "mdia", "minf", "stbl"):
                walk(body, bend)
            elif bname == "mvhd" and bend - body >= 20:
                ver = raw[body]
                if ver == 0:
                    timescale, dur = struct.unpack_from(">II", raw, body + 12)
                else:
                    timescale, dur = struct.unpack_from(">IQ", raw, body + 20)
                if timescale > 0:
                    meta["duration_s"] = round(dur / timescale, 6)
            elif bname == "tkhd" and bend - body >= 84:
                ver = raw[body]
                off = body + (76 if ver == 0 else 88)
                if off + 8 <= bend:
                    w_fp, h_fp = struct.unpack_from(">II", raw, off)
                    w, h = w_fp >> 16, h_fp >> 16
                    if w > 0 and h > 0:
                        meta["width"] = w
                        meta["height"] = h
            elif bname == "mdhd" and bend - body >= 20:
                ver = raw[body]
                if ver == 0:
                    timescale, dur = struct.unpack_from(">II", raw, body + 12)
                else:
                    timescale, dur = struct.unpack_from(">IQ", raw, body + 20)
                meta["media_timescale"] = timescale
                meta["media_duration"] = dur
            elif bname == "stsz" and bend - body >= 12:
                sample_count = struct.unpack_from(">I", raw, body + 8)[0]
                meta["frame_count"] = sample_count
            elif bname == "stsd" and bend - body >= 16:
                codec_tag = raw[body + 12 : body + 16].decode("latin1", errors="replace")
                meta["codec"] = codec_tag
            pos = bend

    walk(0, len(raw))
    if meta.get("duration_s") and meta.get("frame_count"):
        meta["fps"] = round(meta["frame_count"] / meta["duration_s"], 3)
    return meta


def extract_mainmenu_media(
    bundle: RawBundle,
    archive: Path,
    root: Path,
    db: sqlite3.Connection,
    props_path: Path,
) -> dict:
    """Extract full-resolution MainMenu Texture2Ds and MainMenu MP4 loop + metadata into scene/mainmenu/."""
    out_dir = archive / "scene/mainmenu"
    out_dir.mkdir(parents=True, exist_ok=True, mode=0o700)

    textures = []
    for tid in (9453, 5446, 5460):
        data_bytes, _, _, tags, tail = bundle.package(tid)
        src = values(values({"properties": tags})["Source"])
        fmt = src.get("Format", "TSF_BGRA8")
        comp = src.get("CompressionFormat", "TSCF_None")
        tex = bundle.unpack(
            payload(data_bytes, tail),
            ("tex-full", str(src["SizeX"]), str(src["SizeY"]), fmt, comp),
        )
        magic, w, h = struct.unpack_from("<8sII", tex)
        check(magic == b"FPUETEX1" and w == src["SizeX"] and h == src["SizeY"] and len(tex) == 16 + w * h * 4, f"tex-full {tid}")
        fname = f"{tid}_{Path(bundle.by_id[tid][0]).stem}.fpt"
        atomic(out_dir / fname, tex)
        textures.append({
            "file_id": tid,
            "path": bundle.by_id[tid][0],
            "file": fname,
            "width": w,
            "height": h,
            "source_format": fmt,
            "compression": comp,
            "bytes": len(tex),
            "sha256": digest(tex),
            "source_sha256": bundle.by_id[tid][2].hex(),
        })

    # FileMediaSource (9432) + MP4 (9551)
    mp4_row = db.execute("SELECT id, path, size, sha256 FROM files WHERE id=9551").fetchone()
    check(mp4_row is not None, "Missing MP4 file record 9551")
    mp4_rel = mp4_row[1]
    mp4_src = (root / mp4_rel).resolve()
    check(mp4_src.is_relative_to(root) and mp4_src.is_file() and mp4_src.stat().st_size == mp4_row[2], "Bad MP4 source")
    mp4_raw = mp4_src.read_bytes()
    check(hashlib.sha256(mp4_raw).digest() == mp4_row[3], "MP4 SHA mismatch")
    mp4_dst = out_dir / Path(mp4_rel).name
    atomic(mp4_dst, mp4_raw)
    mp4_meta = parse_mp4_metadata(mp4_dst)

    media_source_props = {}
    with gzip.open(props_path, "rb") as stream:
        for line in stream:
            if b"main-menu-bg-05-loop-lightbeams-dust-30fps-6s.uasset" in line[:300]:
                row = json.loads(line)
                for o in row["objects"]:
                    if o["class"] == "FileMediaSource":
                        media_source_props = simple(attrs(o))
                        break
                break

    manifest = {
        "schema": "foreplay.hyper_mainmenu/1",
        "textures": textures,
        "video": {
            "media_source_id": 9432,
            "media_source_path": bundle.by_id[9432][0],
            "media_source_properties": media_source_props,
            "file_id": 9551,
            "source_path": mp4_rel,
            "file": mp4_dst.name,
            **mp4_meta,
        },
    }
    atomic(out_dir / "manifest.json", json.dumps(manifest, sort_keys=True, indent=2).encode() + b"\n")
    return {
        "textures": len(textures),
        "mainmenu_tex_dims": [(t["file_id"], t["width"], t["height"]) for t in textures],
        "video_bytes": mp4_meta["bytes"],
        "video_dims": [mp4_meta.get("width"), mp4_meta.get("height")],
        "video_duration_s": mp4_meta.get("duration_s"),
    }


def verify_all_outputs(archive: Path, db: sqlite3.Connection) -> dict:
    """Offline verify 100% of newly extracted .fpm, .fpa, .fpclip.fp, .fpcurves.fp, .fpt, .fpl, .mp4, and world_gaps.json."""
    # 1. Verify scene/meshes_extra/
    extra_mesh_dir = archive / "scene/meshes_extra"
    mesh_idx = json.loads((extra_mesh_dir / "mesh-extra-index.json").read_bytes())
    tex_idx = json.loads((extra_mesh_dir / "texture-extra-index.json").read_bytes())
    mats_extra = json.loads((extra_mesh_dir / "materials-extra.json").read_bytes())
    for sid, row in mesh_idx.items():
        fpath = extra_mesh_dir / f"{int(sid)}.fpm"
        check(fpath.is_file() and not fpath.is_symlink(), f"Missing {fpath}")
        raw = fpath.read_bytes()
        check(digest(raw) == row["sha256"], f"SHA mismatch {fpath}")
        validate_mesh(raw, row)
    for tid, row in tex_idx.items():
        fpath = extra_mesh_dir / f"{int(tid)}.fpt"
        check(fpath.is_file() and not fpath.is_symlink(), f"Missing {fpath}")
        raw = fpath.read_bytes()
        check(digest(raw) == row["sha256"], f"SHA mismatch {fpath}")
        magic, w, h = struct.unpack_from("<8sII", raw)
        check(magic == b"FPUETEX1" and 0 < w <= 512 and 0 < h <= 512 and len(raw) == 16 + 4 * w * h, f"Bad fpt {fpath}")

    # 2. Verify motion/extra/
    motion_dir = archive / "motion"
    motion_extra = motion_dir / "extra"
    skel_idx = json.loads((motion_extra / "skeletal-index.json").read_bytes())
    check(len(skel_idx) == 62, f"Expected 62 SkeletalMeshes, got {len(skel_idx)}")
    for sid, row in skel_idx.items():
        fpath = (motion_extra / row["file"]).resolve()
        check(fpath.is_file() and fpath.is_relative_to(motion_dir.resolve()), f"Bad fpa path {fpath}")
        raw = fpath.read_bytes()
        check(digest(raw) == row["sha256"], f"SHA mismatch {fpath}")
        validate_fpa(raw, row)

    motion_manifest = json.loads((motion_extra / "manifest.json").read_bytes())
    check(motion_manifest["schema"] == "foreplay.hyper_motion_extra/1", "Wrong motion extra schema")
    check(motion_manifest["total_clips_covered"] == motion_manifest["catalog_clips_total"] == 1913, "Incomplete clip coverage")
    for idx_name, row in motion_manifest["clips"].items():
        idx_bytes = (motion_dir / idx_name).read_bytes()
        pkt = (motion_extra / row["file"]).read_bytes()
        check(digest(idx_bytes) == row["index_sha256"] and digest(pkt) == row["sha256"], f"Clip digest mismatch {idx_name}")
        validate_motion_packet(1, idx_bytes, pkt)
    for idx_name, row in motion_manifest["curves"].items():
        idx_bytes = (motion_dir / idx_name).read_bytes()
        pkt = (motion_extra / row["file"]).read_bytes()
        check(digest(idx_bytes) == row["index_sha256"] and digest(pkt) == row["sha256"], f"Curve digest mismatch {idx_name}")
        validate_motion_packet(2, idx_bytes, pkt)

    # 3. Verify scene/terrain-8875.fpl + scene/world_gaps.json
    gaps = json.loads((archive / "scene/world_gaps.json").read_bytes())
    check(gaps["schema"] == "foreplay.hyper_world_gaps/1", "Wrong world_gaps schema")
    check(gaps["counts"]["child_actors"] == len(gaps["child_actors"]), "child_actors count mismatch")
    check(gaps["counts"]["skeletal_components"] == len(gaps["skeletal_components"]), "skeletal_components count mismatch")
    check(gaps["counts"]["light_components"] == len(gaps["light_components"]), "light_components count mismatch")
    check(gaps["counts"]["level_streaming"] == len(gaps["level_streaming"]), "level_streaming count mismatch")
    check(gaps["counts"]["pcg_managed_ism"] == len(gaps["pcg_managed_ism"]), "pcg_managed_ism count mismatch")
    check(gaps["counts"]["landscapes"] == len(gaps["landscapes"]) == 3, "landscapes count mismatch")
    for p in gaps["pcg_managed_ism"]:
        check(p["mesh_id"] > 0 and p["generated_part_id"] > 0, f"Unresolved PCGManagedISM {p['name']}")
    for land in gaps["landscapes"]:
        raw = (archive / land["file"]).read_bytes()
        check(digest(raw) == land["sha256"] and len(raw) == land["bytes"], f"Terrain mismatch {land['file']}")
        w, h = verify_terrain(raw)
        check((w, h) == (land["width"], land["height"]), f"Terrain dims mismatch {land['file']}")

    # 4. Verify scene/mainmenu/
    mm_dir = archive / "scene/mainmenu"
    mm = json.loads((mm_dir / "manifest.json").read_bytes())
    check(mm["schema"] == "foreplay.hyper_mainmenu/1", "Wrong mainmenu schema")
    for t in mm["textures"]:
        raw = (mm_dir / t["file"]).read_bytes()
        check(digest(raw) == t["sha256"], f"MainMenu tex SHA mismatch {t['file']}")
        magic, w, h = struct.unpack_from("<8sII", raw)
        check(magic == b"FPUETEX1" and (w, h) == (t["width"], t["height"]) and len(raw) == 16 + 4 * w * h, f"Bad MainMenu fpt {t['file']}")
    mp4_raw = (mm_dir / mm["video"]["file"]).read_bytes()
    check(digest(mp4_raw) == mm["video"]["sha256"] and len(mp4_raw) == mm["video"]["bytes"], "MainMenu MP4 mismatch")

    return {
        "extra_static_meshes": len(mesh_idx),
        "extra_materials": len(mats_extra),
        "extra_textures": len(tex_idx),
        "skeletal_total": len(skel_idx),
        "skeletal_newly_cooked": motion_manifest["skeletal_newly_cooked"],
        "extra_clips": len(motion_manifest["clips"]),
        "total_clips_covered": motion_manifest["total_clips_covered"],
        "extra_curves": len(motion_manifest["curves"]),
        "world_gaps_counts": gaps["counts"],
        "mainmenu_textures": len(mm["textures"]),
        "mainmenu_video_bytes": mm["video"]["bytes"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_UE_ROOT)
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--codec", type=Path, default=DEFAULT_CODEC)
    parser.add_argument("--worker", type=Path, default=DEFAULT_WORKER)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()

    archive = args.archive.resolve()
    db_path = archive / "reference/index.sqlite"
    port_meta = json.loads((DOC_DIR / "port-archive.json").read_bytes())
    with db_path.open("rb") as f:
        check(hashlib.file_digest(f, "sha256").hexdigest() == port_meta["database"]["sha256"], "index.sqlite SHA mismatch")

    with closing(sqlite3.connect(db_path.as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA trusted_schema=OFF")
        if not args.verify:
            root = args.root.resolve()
            check(root.is_dir() and any(root.glob("*.uproject")), f"Invalid UE root {root}")
            check(args.codec.is_file(), f"Missing codec {args.codec}")
            check(args.worker.is_file(), f"Missing cook_motion worker {args.worker}")

            # Verify Config/DefaultEngine.ini reads cleanly from renamed/modified project root
            de_row = dict(db.execute("SELECT id, path, size, sha256 FROM files WHERE path='Config/DefaultEngine.ini'").fetchone())
            cfg_map = parse_engine_settings(read_config(root, de_row))
            check("GameDefaultMap" in cfg_map and "ServerDefaultMap" in cfg_map, "Missing startup maps in DefaultEngine.ini")

            props_path = archive / "properties/properties.jsonl.gz"
            prop_receipt = json.loads((DOC_DIR / "property-index.json").read_bytes())
            world_receipt = json.loads((DOC_DIR / "world-index.json").read_bytes())
            bundle = RawBundle("hyper-gamedev-suite", root, args.codec.resolve(), db)

            surface_summary = cook_extra_meshes_and_materials(bundle, archive, root, db, props_path, args.resume)
            print("Surface extras:", json.dumps(surface_summary, sort_keys=True), flush=True)

            motion_summary = cook_extra_motion(bundle, archive, root, db, args.worker, props_path, args.resume)
            print("Motion extras:", json.dumps(motion_summary, sort_keys=True), flush=True)

            world_summary = extract_world_gaps(bundle, archive, db, props_path, prop_receipt, world_receipt)
            print("World gaps:", json.dumps(world_summary, sort_keys=True), flush=True)

            mainmenu_summary = extract_mainmenu_media(bundle, archive, root, db, props_path)
            print("MainMenu media:", json.dumps(mainmenu_summary, sort_keys=True), flush=True)

        verified = verify_all_outputs(archive, db)
        print("Verified all gaps:", json.dumps(verified, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
