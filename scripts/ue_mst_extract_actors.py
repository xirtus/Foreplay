#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Headless extractor and offline verifier for Hyper Multiplayer Survival Template Pro [MST] V5.

Reuses existing Foreplay cookers (`ue_actor_mount`, `ue_motion_mount`, `ue_cook_motion`,
`ue_extract_voyager_scene`, `ue_surface_codec`, and `cook_motion`) to populate
`port_mounts/port-archives/hyper-mst/`:

1. SkeletalMeshes -> `motion/*.fpa` (`FPSKIN01` / `FPSKIN02`):
   - Core 15 rigs (`SKM_Echo`, `SKM_Echo_Hair`, `SKM_red_deer_*`, `SKM_Teuthisan_rig_v001`,
     `SKM_Khaimera`, `SKM_Quinn`, `SKM_Manny`, `SKM_UEFN_Mannequin`, `SKM_Backpack`,
     `SKM_Bow_Legend`, `SKM_Pistol`, `SKM_Rifle`, `SKM_Shotgun`)
   - Plus `--all-rigs` to cook all 57 `SkeletalMesh` assets across `Content/`
     (including `BrokenDownSkeleton_*`, `SKM_Khaimera_*` skins, `SKM_S_Chain`,
     `SKM_cannon_01`, `SKM_Fishing_Rod_BlendShaped`, and GASP mannequin variants).
2. Animations -> `motion/*.fpclip` + `motion/*.fpclip.fp` (`FPPOSE01`) + optional `*.fpcurves*`:
   - All 14 Deer animations (`Grazing_*`, `Idle_*`, `Run_*`, `Walk_A`, `Incline_*`)
   - All 4 Teuthisan animations (`Anim_Teuthisan_Crawl`, `Idle`, `Scream`, `Standup`)
   - All 9 Echo pose AnimSequences (`Echo/Rig/PoseAssets/*`)
   - UE5 Mannequin & GASP core locomotion and combat (`DefaultUE5`, `Actions/Dodge`,
     `Sitting`, `GetUp`, `Sword*`, `Bow`, `Unarmed`, `Swimming`, `HeavyHitReact`,
     `Melee_Heavy_Dual`, `OverlaySystem`, `GASP` core loops/starts/stops/slide/traversal)
   - Plus `--all-anims` to cook all 1,554 AnimSequences when desired.
3. Creature/AI & Spawner Catalog -> `scene/creatures.json`:
   - Full Blueprint inheritance resolution for `CH_AI_Buck_Antler`, `CH_AI_Doe`,
     `CH_AI_Teuthisan`, `CH_AI_Basic_Combat_Khaimera`, `CH_AI_Basic_Combat_Male`,
     `CH_AI_Basic_Combat_Female`, `BP_AIController_Base`, and `BP_AIController_Perception`.
   - Placed AI spawn transforms from `Map_MST_Pro.umap` converted to Foreplay Y-up meters
     (`[UE.Y * 0.01, UE.Z * 0.01, -UE.X * 0.01]`, column-major 4x4) matching `scene/world.json`.
4. Offline `--verify` checks SHA-256 digests, `FPSKIN01`/`FPSKIN02` headers/weights/indices,
   `FPPOSE01`/`FPCTRL01` CRC32 packets, and `creatures.json` schema & finite transforms.
"""
from __future__ import annotations

import argparse
import collections
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import re
import struct
import subprocess
import sys

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from ue_actor_mount import actor as cook_actor_mesh  # noqa: E402
from ue_city_deep import read_package  # noqa: E402
from ue_city_properties import (  # noqa: E402
    Reader,
    Unsupported,
    decode as decode_package_props,
    object_class,
    properties,
)
from ue_cook_motion import (  # noqa: E402
    run as run_motion_worker,
    validate as validate_motion_packet,
)
from ue_extract_voyager_scene import (  # noqa: E402
    compute_fpa_bounds,
    fp_aabb_from_ue,
    trs_to_col_major_mat4,
    ue_euler_to_quat,
    ue_quat_to_fp,
    ue_to_fp_point,
    ue_to_fp_scale,
    validate_fpa,
)
from ue_hyper_world import (  # noqa: E402
    BASE,
    IDENTITY,
    ONE,
    atomic,
    attrs,
    check,
    data as canonical_json,
    digest,
    packname,
    ref,
    simple,
)
from ue_motion_mount import (  # noqa: E402
    extract as extract_motion_index,
    scalar_index,
    skeleton as read_ue_skeleton,
)
from ue_surface_nodes import SurfaceDecoder, export_range  # noqa: E402

FAB_UE_ROOT = Path(
    "/Users/xmacbookm5/Library/Application Support/com.epicgames.eglv2/FabLibrary/"
    "Hyper Multiplayer Survival Template Pro [MST] V5-b2af9830"
)
PROJECT_UE_ROOT = Path.home() / "Documents/Unreal Projects/HyperMultiplayerSurvivalT"
DEFAULT_UE_ROOT = FAB_UE_ROOT if FAB_UE_ROOT.is_dir() else PROJECT_UE_ROOT
DEFAULT_ARCHIVE = BASE / "port_mounts/port-archives/hyper-mst"
DEFAULT_CODEC = SCRIPT_DIR / "ue_surface_codec/target/release/foreplay-surface-codec"
DEFAULT_WORKER = Path(os.environ.get("CARGO_TARGET_DIR", BASE / "target")) / "release/examples/cook_motion"

TARGET_SKELETAL_MESHES: tuple[tuple[str, str, str], ...] = (
    ("SKM_Echo", "Content/Hyper/Locomotion/Chars/Echo/Meshes/SKM_Echo.uasset", "character"),
    ("SKM_Echo_Hair", "Content/Hyper/Locomotion/Chars/Echo/Meshes/SKM_Echo_Hair.uasset", "character_hair"),
    ("SKM_red_deer_buck_SKELMESH", "Content/Hyper/ResourcePack/Creatures/Deer/SKM_red_deer_buck_SKELMESH.uasset", "creature"),
    ("SKM_red_deer_doe_SKELMESH", "Content/Hyper/ResourcePack/Creatures/Deer/SKM_red_deer_doe_SKELMESH.uasset", "creature"),
    ("SKM_red_deer", "Content/Hyper/ResourcePack/Creatures/Deer/SKM_red_deer.uasset", "creature"),
    ("SKM_Teuthisan_rig_v001", "Content/Hyper/Locomotion/Chars/Creatures/Teuthisan/Rig/SKM_Teuthisan_rig_v001.uasset", "creature"),
    ("SKM_Khaimera", "Content/Hyper/ResourcePack/Epic/ParagonKhaimera/Characters/Heroes/Khaimera/Meshes/SKM_Khaimera.uasset", "creature"),
    ("SKM_Quinn", "Content/Hyper/Locomotion/Chars/Mannequin_UE5/Meshes/SKM_Quinn.uasset", "character"),
    ("SKM_Manny", "Content/Hyper/Locomotion/Chars/Mannequin_UE5/Meshes/SKM_Manny.uasset", "character"),
    ("SKM_UEFN_Mannequin", "Content/Hyper/Locomotion/GASP/Characters/UEFN_Mannequin/Meshes/SKM_UEFN_Mannequin.uasset", "character"),
    ("SKM_Backpack", "Content/Hyper/ResourcePack/Equipment/Jetpack/Mesh/SKM_Backpack.uasset", "equipment"),
    ("SKM_Bow_Legend", "Content/Hyper/ResourcePack/Weapons/Bows/Bow_Legend/SkeletalMesh/SKM_Bow_Legend.uasset", "weapon"),
    ("SKM_Pistol", "Content/Hyper/ResourcePack/Weapons/Pistol_Basic/Mesh/SKM_Pistol.uasset", "weapon"),
    ("SKM_Rifle", "Content/Hyper/ResourcePack/Weapons/Rifle_Basic/Mesh/SKM_Rifle.uasset", "weapon"),
    ("SKM_Shotgun", "Content/Hyper/ResourcePack/Weapons/Shotgun_Basic/Mesh/SKM_Shotgun.uasset", "weapon"),
)

CREATURE_BLUEPRINTS: tuple[str, ...] = (
    "Content/Hyper/AI/Example/Configurations/Aggressive/Deer/CH_AI_Buck_Antler.uasset",
    "Content/Hyper/AI/Example/Configurations/Fleeing/Deer/CH_AI_Doe.uasset",
    "Content/Hyper/AI/Example/Configurations/Aggressive/Teuthisan/CH_AI_Teuthisan.uasset",
    "Content/Hyper/AI/Example/Configurations/Aggressive/Humanoids/CH_AI_Basic_Combat_Khaimera.uasset",
    "Content/Hyper/AI/Example/Configurations/Aggressive/Humanoids/CH_AI_Basic_Combat_Male.uasset",
    "Content/Hyper/AI/Example/Configurations/Aggressive/Humanoids/CH_AI_Basic_Combat_Female.uasset",
)

CONTROLLER_BLUEPRINTS: tuple[str, ...] = (
    "Content/Hyper/AI/Example/Controllers/BP_AIController_Base.uasset",
    "Content/Hyper/AI/Example/Controllers/BasicAIControllers/BP_AIController_Perception.uasset",
)

MAP_MST_PRO_REL = "Content/Hyper/_Templates/MultiplayerSurvivalTemplate/Map/MST_Pro/Map_MST_Pro.umap"
MAP_MAINMENU_REL = "Content/Hyper/_Templates/MultiplayerSurvivalTemplate/Map/MST_Pro/MainMenu/Map_MainMenu_Cave_MST_Pro.umap"


class MstStandaloneBundle:
    """Direct file-backed UE package bundle compatible with `ue_actor_mount.actor()`."""

    def __init__(self, root: Path, codec: Path) -> None:
        self.root = root.resolve()
        self.codec = str(codec.resolve())
        self.by_id: dict[int, tuple[str, Path, bytes, str | None]] = {}
        self.by_name: dict[str, int] = {}
        self.path_to_id: dict[str, int] = {}
        self._pkg_cache: dict[int, dict] = {}
        self._sha_cache: dict[Path, str] = {}

        idx = 1
        for p in sorted((self.root / "Content").rglob("*.uasset")):
            if "__ExternalActors__" in p.parts or "__ExternalObjects__" in p.parts:
                continue
            rel = p.relative_to(self.root).as_posix()
            pkg_name = ("/game/" + p.relative_to(self.root / "Content").with_suffix("").as_posix()).casefold()
            self.by_id[idx] = (rel, p, pkg_name, None)
            self.by_name[pkg_name] = idx
            self.path_to_id[rel] = idx
            idx += 1

    def sha256_path(self, path: Path) -> str:
        cached = self._sha_cache.get(path)
        if cached is not None:
            return cached
        h = hashlib.sha256(path.read_bytes()).hexdigest()
        self._sha_cache[path] = h
        return h

    def pkg_info(self, i: int) -> dict:
        cached = self._pkg_cache.get(i)
        if cached is not None:
            return cached
        _, p, _, _ = self.by_id[i]
        status, pkg = read_package(p, p.stat().st_size)
        check(pkg is not None, f"Failed package parse ({status}): {p}")
        self._pkg_cache[i] = pkg
        return pkg

    def package(self, i: int):
        _, p, _, _ = self.by_id[i]
        data = p.read_bytes()
        pkg = dict(self.pkg_info(i))
        pkg["file_size"] = len(data)
        d = SurfaceDecoder(pkg)
        h = data[: pkg["summary"]["header_bytes"]]
        d.header(h)
        k = pkg["primary_class"]
        index = next((j for j, e in enumerate(pkg["exports"], 1) if object_class(pkg, e[0]) == k), 0)
        check(index > 0, f"Missing main object {k} in {p}")
        start, a, b, length = export_range(h, d, index)
        c = Reader(data, start + a, start + b)
        tags = properties(d, c, point_data=False)
        check(d.version < 1010 or c.remaining() == 0, f"Properties tail nonzero in {p}")
        return data, d, h, tags, data[start + b : start + length]

    def ref(self, d, ref_idx) -> int:
        if type(ref_idx) is not int or ref_idx >= 0 or -ref_idx > len(d.pkg["imports"]):
            return 0
        parent = d.pkg["imports"][-1 - ref_idx][2]
        if parent >= 0:
            return 0
        return self.by_name.get(d.pkg["imports"][-1 - parent][3].casefold(), 0)

    def unpack(self, block: bytes, args: tuple[str, ...] = ()) -> bytes:
        res = subprocess.run([self.codec, *args], input=block, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        check(res.returncode == 0, f"foreplay-surface-codec failed: {res.stderr.decode(errors='replace')}")
        return res.stdout


def classify_mst_animation(rel: str, stem: str, include_all: bool) -> str | None:
    """Categorize MST AnimSequence assets for core locomotion/combat/creature extraction."""
    if rel.startswith("Content/Hyper/ResourcePack/Creatures/Deer/Animations/"):
        return "deer"
    if rel.startswith("Content/Hyper/Locomotion/Chars/Creatures/Teuthisan/Animations/"):
        return "teuthisan"
    if rel.startswith("Content/Hyper/Locomotion/Chars/Echo/Rig/PoseAssets/"):
        return "echo_poses"
    if rel.startswith("Content/Hyper/Locomotion/Chars/Mannequin_UE5/Anims/DefaultUE5/"):
        return "mannequin_default"
    if rel.startswith("Content/Hyper/Locomotion/Chars/Mannequin_UE5/Anims/Actions/"):
        return "mannequin_actions"
    if rel.startswith("Content/Hyper/Locomotion/Chars/Mannequin_UE5/Anims/Locomotion/Sword"):
        return "mannequin_sword"
    if rel.startswith("Content/Hyper/Locomotion/Chars/Mannequin_UE5/Anims/Locomotion/Bow/"):
        return "mannequin_bow"
    if rel.startswith("Content/Hyper/Locomotion/Chars/Mannequin_UE5/Anims/Locomotion/Unarmed/"):
        return "mannequin_unarmed"
    if rel.startswith("Content/Hyper/Locomotion/Chars/Mannequin_UE5/Anims/Locomotion/Swimming/"):
        return "mannequin_swimming"
    if rel.startswith("Content/Hyper/Locomotion/Chars/Mannequin_UE5/Anims/Locomotion/HeavyHitReact/"):
        return "mannequin_hitreact"
    if rel.startswith("Content/Hyper/Locomotion/Chars/Mannequin_UE5/Anims/Locomotion/Melee_Heavy_Dual/"):
        return "mannequin_melee_heavy"
    if rel.startswith("Content/Hyper/Locomotion/Chars/Mannequin_UE5/Anims/AimOffsets/MM_Unarmed_Idle_Ready_AO_"):
        return "mannequin_unarmed_ao"
    if rel.startswith("Content/Hyper/Locomotion/Chars/Mannequin_UE5/Rig/Poses/"):
        return "mannequin_poses"
    if rel.startswith("Content/Hyper/Locomotion/GASP/Hyper/Systems/OverlaySystem/"):
        return "gasp_overlay"
    if rel.startswith("Content/Hyper/Locomotion/GASP/Characters/UEFN_Mannequin/Animations/"):
        sub = rel.split("/")[7]
        if sub in ("Custom", "Idle", "Poses", "Slide"):
            return f"gasp_{sub.lower()}"
        if sub in ("Walk", "Run", "Sprint", "Crouch", "Jump", "Traversal"):
            if include_all or (
                any(k in stem for k in ("_Loop_", "_Start_", "_Stop_", "Fall", "Land_Stand", "Climb", "Mantle", "Vault"))
                and not any(k in stem for k in ("Box_", "Reface", "Pivot", "Turn"))
            ):
                return f"gasp_{sub.lower()}_core"
    if rel.startswith("Content/Hyper/ResourcePack/Animations/"):
        return "resourcepack_anims"
    if rel.startswith("Content/Hyper/ResourcePack/Weapons/") and "/Animations/" in rel:
        return "weapon_anims"
    if include_all:
        return "extra"
    return None


def unique_clip_key(rel: str, stem: str, seen_keys: dict[str, str]) -> str:
    """Assign a collision-free clip key (`stem` normally, or disambiguated parent prefix)."""
    if stem not in seen_keys:
        seen_keys[stem] = rel
        return stem
    parent = Path(rel).parent.name
    alt = f"{stem}_{parent}"
    check(alt not in seen_keys, f"Clip key collision: {alt} for {rel} vs {seen_keys.get(alt)}")
    seen_keys[alt] = rel
    return alt


GENERIC_SKELETAL_DIRS = frozenset(
    {"Content", "Hyper", "Meshes", "Mesh", "Rig", "SkeletalMesh", "Characters", "Character"}
)


def unique_skeletal_key(rel: str, stem: str, seen_keys: dict[str, str]) -> str:
    """Assign a collision-free key for a SkeletalMesh (`stem` unless duplicated across folders)."""
    if stem not in seen_keys:
        seen_keys[stem] = rel
        return stem
    parts = [p for p in Path(rel).parts[:-1] if p not in GENERIC_SKELETAL_DIRS]
    for part in reversed(parts):
        alt = f"{stem}_{part}"
        if alt not in seen_keys:
            seen_keys[alt] = rel
            return alt
    for i in range(len(parts) - 1, 0, -1):
        alt = f"{stem}_{parts[i - 1]}_{parts[i]}"
        if alt not in seen_keys:
            seen_keys[alt] = rel
            return alt
    check(False, f"SkeletalMesh key collision: {stem} for {rel} vs {seen_keys.get(stem)}")
    return stem


def classify_skeletal_role(rel: str, stem: str) -> str:
    """Categorize discovered MST SkeletalMesh assets for manifest metadata."""
    if "BrokenDownSkeleton_" in rel:
        return "character_part"
    if "SKM_Khaimera_" in stem or "/ParagonKhaimera/" in rel:
        return "creature_skin"
    if "/Creatures/" in rel:
        return "creature"
    if "Hair" in stem:
        return "character_hair"
    if "/Weapons/" in rel:
        return "weapon"
    if "/Equipment/" in rel:
        return "equipment"
    if "/Tools/" in rel:
        return "tool"
    if "/Props/" in rel:
        return "prop"
    if "/Interactions/" in rel:
        return "interaction"
    return "character"


def collect_skeletal_targets(
    bundle: MstStandaloneBundle,
    include_all: bool,
) -> list[tuple[str, str, str, int, bool]]:
    """Return `(name, rel, role, mid, is_core)` targets for SkeletalMesh cooking."""
    targets: list[tuple[str, str, str, int, bool]] = []
    seen_keys: dict[str, str] = {}
    seen_rels: set[str] = set()

    for name, rel, role in TARGET_SKELETAL_MESHES:
        mid = bundle.path_to_id.get(rel)
        check(mid is not None, f"Missing SkeletalMesh {rel}")
        seen_keys[name] = rel
        seen_rels.add(rel)
        targets.append((name, rel, role, mid, True))

    if include_all:
        for mid, (rel, path, _, _) in sorted(bundle.by_id.items()):
            if rel in seen_rels:
                continue
            pkg = bundle.pkg_info(mid)
            pclass = pkg.get("primary_class")
            if pclass == "SkeletalMesh":
                name = unique_skeletal_key(rel, path.stem, seen_keys)
                role = classify_skeletal_role(rel, path.stem)
                seen_rels.add(rel)
                targets.append((name, rel, role, mid, False))
            elif path.stem.startswith("SKM_"):
                print(f"SKIP non-SkeletalMesh SKM_* asset ({pclass}): {rel}", flush=True)

    return targets


def cook_skeletal_meshes(
    bundle: MstStandaloneBundle,
    motion_dir: Path,
    include_all: bool,
    resume: bool,
    prev_skeletal: dict,
) -> tuple[dict[str, dict], dict[str, dict], list[dict]]:
    """Cook target SkeletalMeshes into `motion/*.fpa` using `ue_actor_mount.actor`."""
    skeletal_records: dict[str, dict] = {}
    material_table: dict[str, dict] = {}
    skipped_stubs: list[dict] = []
    cooked = reused = 0

    for name, rel, role, mid, is_core in collect_skeletal_targets(bundle, include_all):
        src_path = bundle.by_id[mid][1]
        src_sha = bundle.sha256_path(src_path)
        out_name = f"{name}.fpa"
        out_path = motion_dir / out_name
        old = prev_skeletal.get(name, {})

        if (
            resume
            and old.get("source_sha256") == src_sha
            and old.get("path") == rel
            and old.get("sha256")
            and out_path.is_file()
            and not out_path.is_symlink()
        ):
            raw = out_path.read_bytes()
            if digest(raw) == old["sha256"]:
                validate_fpa(raw, old)
                skeletal_records[name] = old
                for mat_id_s, mat_info in old.get("material_refs", {}).items():
                    material_table[mat_id_s] = mat_info
                reused += 1
                continue

        try:
            raw_buf, skel_id, stats = cook_actor_mesh(bundle, mid)
        except (Unsupported, KeyError, IndexError, ValueError, struct.error) as exc:
            if is_core:
                raise
            print(f"SKIP pure non-mesh SkeletalMesh stub {name} ({rel}): {exc}", flush=True)
            skipped_stubs.append({"name": name, "path": rel, "reason": str(exc)})
            continue

        if stats.get("vertices", 0) == 0 or stats.get("triangles", 0) == 0:
            check(not is_core, f"Core SkeletalMesh {rel} has empty geometry")
            reason = f"empty geometry (v={stats.get('vertices', 0)}, t={stats.get('triangles', 0)})"
            print(f"SKIP pure non-mesh SkeletalMesh stub {name} ({rel}): {reason}", flush=True)
            skipped_stubs.append({"name": name, "path": rel, "reason": reason})
            continue

        raw = bytes(raw_buf)
        magic = raw[:8].decode("ascii")
        ue_bounds = compute_fpa_bounds(raw)

        mat_refs_meta: dict[str, dict] = {}
        mat_names: list[str] = []
        mat_packages: list[str] = []
        for mat_id in stats["materials"]:
            if mat_id and mat_id in bundle.by_id:
                m_rel, _, m_pkg, _ = bundle.by_id[mat_id]
                m_name = Path(m_rel).stem
                mat_refs_meta[str(mat_id)] = {
                    "id": mat_id,
                    "name": m_name,
                    "package": m_pkg,
                    "path": m_rel,
                }
                material_table[str(mat_id)] = mat_refs_meta[str(mat_id)]
                mat_names.append(m_name)
                mat_packages.append(m_pkg)
            else:
                mat_names.append("Default")
                mat_packages.append("")

        skel_rel = bundle.by_id[skel_id][0] if skel_id and skel_id in bundle.by_id else ""
        skel_pkg = bundle.by_id[skel_id][2] if skel_id and skel_id in bundle.by_id else ""

        rec = {
            "name": name,
            "role": role,
            "file": out_name,
            "path": rel,
            "source_sha256": src_sha,
            "sha256": digest(raw),
            "bytes": len(raw),
            "format": magic,
            "influences": 12 if magic == "FPSKIN02" else 8,
            "joints": stats["joints"],
            "vertices": stats["vertices"],
            "triangles": stats["triangles"],
            "materials": stats["materials"],
            "material_names": mat_names,
            "material_packages": mat_packages,
            "material_refs": mat_refs_meta,
            "skeleton": skel_pkg,
            "skeleton_path": skel_rel,
            "bounds_ue_cm": ue_bounds,
            "bounds_fp_m": fp_aabb_from_ue(ue_bounds),
        }
        validate_fpa(raw, rec)
        atomic(out_path, raw)
        skeletal_records[name] = rec
        cooked += 1

    print(
        f"SkeletalMeshes: total={len(skeletal_records)} newly_cooked={cooked} reused={reused} skipped={len(skipped_stubs)}",
        flush=True,
    )
    return skeletal_records, material_table, skipped_stubs


def cook_animations(
    bundle: MstStandaloneBundle,
    motion_dir: Path,
    worker_bin: Path,
    include_all: bool,
    resume: bool,
    prev_clips: dict,
    prev_curves: dict,
) -> tuple[dict[str, dict], dict[str, dict], dict[str, int]]:
    """Cook selected MST AnimSequences into `.fpclip` + `.fpclip.fp` via `cook_motion`."""
    jobs: list[tuple[str, str, int, Path, str]] = []
    seen_keys: dict[str, str] = {}

    for mid, (rel, path, _, _) in sorted(bundle.by_id.items()):
        cat = classify_mst_animation(rel, path.stem, include_all)
        if cat is None:
            continue
        pkg = bundle.pkg_info(mid)
        if pkg.get("primary_class") != "AnimSequence":
            continue
        clip_key = unique_clip_key(rel, path.stem, seen_keys)
        jobs.append((clip_key, cat, mid, path, rel))

    check(jobs, "No MST AnimSequences matched selection")
    check(worker_bin.is_file(), f"Missing cook_motion binary at {worker_bin}")

    skel_cache: dict[Path, list] = {}
    clip_records: dict[str, dict] = {}
    curve_records: dict[str, dict] = {}
    cat_counts: collections.Counter[str] = collections.Counter()
    cooked_clips = reused_clips = cooked_curves = reused_curves = 0

    with subprocess.Popen([str(worker_bin.resolve())], stdin=subprocess.PIPE, stdout=subprocess.PIPE) as worker:
        try:
            for clip_key, cat, mid, anim_path, rel in jobs:
                src_sha = bundle.sha256_path(anim_path)
                idx_name = f"{clip_key}.fpclip"
                pkt_name = f"{clip_key}.fpclip.fp"
                idx_path = motion_dir / idx_name
                pkt_path = motion_dir / pkt_name
                old = prev_clips.get(clip_key, {})

                cat_counts[cat] += 1

                if (
                    resume
                    and old.get("source_sha256") == src_sha
                    and old.get("index_sha256")
                    and old.get("sha256")
                    and idx_path.is_file()
                    and pkt_path.is_file()
                    and not idx_path.is_symlink()
                    and not pkt_path.is_symlink()
                ):
                    idx_bytes = idx_path.read_bytes()
                    pkt_bytes = pkt_path.read_bytes()
                    if digest(idx_bytes) == old["index_sha256"] and digest(pkt_bytes) == old["sha256"]:
                        validate_motion_packet(1, idx_bytes, pkt_bytes)
                        clip_records[clip_key] = old
                        reused_clips += 1

                        # Check if curve record existed and is valid too
                        old_c = prev_curves.get(clip_key)
                        if old_c:
                            c_idx_path = motion_dir / old_c["index_file"]
                            c_pkt_path = motion_dir / old_c["file"]
                            if c_idx_path.is_file() and c_pkt_path.is_file():
                                c_idx_bytes = c_idx_path.read_bytes()
                                c_pkt_bytes = c_pkt_path.read_bytes()
                                if digest(c_idx_bytes) == old_c["index_sha256"] and digest(c_pkt_bytes) == old_c["sha256"]:
                                    validate_motion_packet(2, c_idx_bytes, c_pkt_bytes)
                                    curve_records[clip_key] = old_c
                                    reused_curves += 1
                                    continue
                        elif not old.get("has_curves", False):
                            continue

                row = decode_package_props(anim_path, Path(rel))
                tags = dict(row["assets"][0]["tags"])
                target_skel = tags["Skeleton"].split("'")[1].split(".")[0].casefold()
                skel_id = bundle.by_name.get(target_skel)
                check(skel_id is not None, f"Missing skeleton {target_skel} for {rel}")
                skel_rel, skel_path, _, _ = bundle.by_id[skel_id]
                if skel_path not in skel_cache:
                    skel_cache[skel_path] = read_ue_skeleton(skel_path, skel_path.read_bytes())

                raw_uasset = anim_path.read_bytes()
                idx_bytes, info = extract_motion_index(row, skel_cache[skel_path], raw_uasset, anim_path)
                pkt_bytes = run_motion_worker(worker, 1, idx_bytes, raw_uasset)
                validate_motion_packet(1, idx_bytes, pkt_bytes)
                atomic(idx_path, idx_bytes)
                atomic(pkt_path, pkt_bytes)

                scalar = scalar_index(anim_path, raw_uasset, row)
                if scalar is not None:
                    c_idx_bytes, ch_count = scalar
                    c_idx_bytes = bytes(c_idx_bytes)
                    c_pkt_bytes = run_motion_worker(worker, 2, c_idx_bytes, raw_uasset)
                    validate_motion_packet(2, c_idx_bytes, c_pkt_bytes)
                    c_idx_name = f"{clip_key}.fpcurves"
                    c_pkt_name = f"{clip_key}.fpcurves.fp"
                    atomic(motion_dir / c_idx_name, c_idx_bytes)
                    atomic(motion_dir / c_pkt_name, c_pkt_bytes)
                    curve_records[clip_key] = {
                        "name": clip_key,
                        "file": c_pkt_name,
                        "index_file": c_idx_name,
                        "path": rel,
                        "source_sha256": src_sha,
                        "index_sha256": digest(c_idx_bytes),
                        "sha256": digest(c_pkt_bytes),
                        "bytes": len(c_pkt_bytes),
                        "index_bytes": len(c_idx_bytes),
                        "channels": ch_count,
                    }
                    cooked_curves += 1

                clip_records[clip_key] = {
                    "name": clip_key,
                    "category": cat,
                    "file": pkt_name,
                    "index_file": idx_name,
                    "path": rel,
                    "source_sha256": src_sha,
                    "index_sha256": digest(idx_bytes),
                    "sha256": digest(pkt_bytes),
                    "bytes": len(pkt_bytes),
                    "index_bytes": len(idx_bytes),
                    "skeleton": target_skel,
                    "skeleton_path": skel_rel,
                    "duration": info["duration"],
                    "joints": info["joints"],
                    "layout": info["layout"],
                    "root_motion": info["root_motion"],
                    "additive": info["additive"],
                    "has_curves": scalar is not None,
                }
                cooked_clips += 1

            check(worker.stdin is not None and worker.stdout is not None, "worker pipes")
            worker.stdin.write(b"\0")
            worker.stdin.close()
            check(worker.wait(timeout=30) == 0, "cook_motion worker failed")
        finally:
            if worker.poll() is None:
                worker.kill()

    print(
        f"Animations: clips={len(clip_records)} (cooked={cooked_clips}, reused={reused_clips}), "
        f"curves={len(curve_records)} (cooked={cooked_curves}, reused={reused_curves})",
        flush=True,
    )
    return clip_records, curve_records, dict(sorted(cat_counts.items()))


def load_enum_labels(bundle: MstStandaloneBundle, pkg_name: str) -> dict[str, str]:
    """Decode `UserDefinedEnum` `DisplayNameMap` (`NewEnumerator0` -> `Melee`, etc.)."""
    eid = bundle.by_name.get(pkg_name.casefold())
    if eid is None:
        return {}
    rel, path, _, _ = bundle.by_id[eid]
    row = decode_package_props(path, Path(rel))
    out: dict[str, str] = {}
    for o in row["objects"]:
        if o["class"] == "UserDefinedEnum":
            for pair in simple(attrs(o).get("DisplayNameMap", [])):
                if isinstance(pair, list) and len(pair) == 2:
                    key = str(pair[0])
                    val = pair[1][-1] if isinstance(pair[1], list) and pair[1] else str(pair[1])
                    out[key] = str(val)
    return out


def decode_enum_val(raw_val: str | None, labels: dict[str, str]) -> str | None:
    if not raw_val or not isinstance(raw_val, str):
        return None
    suffix = raw_val.split("::")[-1]
    return labels.get(suffix, suffix)


REF_TYPES = frozenset({"ObjectProperty", "ClassProperty", "WeakObjectProperty", "InterfaceProperty"})
GUID_SUFFIX_RE = re.compile(r"_\d+_[0-9A-F]{32}$")


def _resolve_prop_val(row: dict, val, kind: str = "", params=None):
    if kind in REF_TYPES and isinstance(val, int) and val < 0:
        return packname(row, val) or ref(row, val)
    if isinstance(val, dict):
        if "properties" in val:
            return resolve_node_props(row, val)
        return {GUID_SUFFIX_RE.sub("", k): _resolve_prop_val(row, sv) for k, sv in val.items()}
    if isinstance(val, list):
        inner_kind = ""
        if kind == "ArrayProperty" and isinstance(params, list) and params:
            first = params[0]
            if isinstance(first, list) and first:
                inner_kind = str(first[0])
        return [_resolve_prop_val(row, item, inner_kind) for item in val]
    return simple(val)


def resolve_node_props(row: dict, node: dict) -> dict:
    """Resolve import references and simplify nested UE property structs recursively."""
    out: dict = {}
    for prop in node.get("properties", ()):
        name = prop.get("name")
        if not name or name in ("UberGraphFrame", "BlueprintCreatedComponents") or "value" not in prop:
            continue
        clean_name = GUID_SUFFIX_RE.sub("", name)
        out[clean_name] = _resolve_prop_val(
            row,
            prop["value"],
            str(prop.get("type", "")),
            prop.get("params"),
        )
    return out


class BlueprintChainResolver:
    """Resolve Blueprint CDO + SCS + InheritableComponentHandler across arbitrary parent chains."""

    def __init__(self, bundle: MstStandaloneBundle) -> None:
        self.bundle = bundle
        self._decoded: dict[str, dict] = {}
        self._resolved: dict[str, dict] = {}

    def _decode_pkg(self, pkg_path: str) -> dict | None:
        k = pkg_path.casefold()
        if k in self._decoded:
            return self._decoded[k]
        fid = self.bundle.by_name.get(k)
        if fid is None:
            return None
        rel, path, _, _ = self.bundle.by_id[fid]
        row = decode_package_props(path, Path(rel))
        self._decoded[k] = row
        return row

    def resolve(self, pkg_path: str, stack: tuple[str, ...] = ()) -> dict:
        k = pkg_path.casefold()
        if k in self._resolved:
            return self._resolved[k]
        check(k not in stack and len(stack) < 32, f"Cyclic blueprint inheritance: {k}")

        row = self._decode_pkg(k)
        check(row is not None, f"Missing Blueprint package {pkg_path}")
        nodes = row["objects"]
        bp = next((o for o in nodes if o["class"] == "Blueprint"), None)
        check(bp is not None, f"No Blueprint export in {pkg_path}")
        bp_props = attrs(bp)
        gen_class = ref(row, bp_props.get("GeneratedClass"))
        parent_pkg = packname(row, bp_props.get("ParentClass"))
        parent_cls = ref(row, bp_props.get("ParentClass"))

        if parent_pkg and parent_pkg.startswith("/game/") and parent_pkg in self.bundle.by_name:
            base = self.resolve(parent_pkg, stack + (k,))
            cdo = copy.deepcopy(base["cdo"])
            components = copy.deepcopy(base["components"])
            chain = list(base["parent_chain"]) + [gen_class]
        else:
            cdo = {}
            components = {}
            chain = [parent_cls, gen_class]

        # 1. Merge CDO properties
        cdo_node = next((n for n in nodes if n["name"].startswith("Default__") and n["class"] == gen_class), None)
        if cdo_node is not None:
            cdo.update(resolve_node_props(row, cdo_node))

        # 2. Merge inherited/CDO subobject components (`CharacterMesh0`, `CharMoveComp`, `CollisionCylinder`, etc.)
        if cdo_node is not None:
            for n in nodes:
                if n["outer"] == cdo_node["id"] and n["class"].endswith("Component"):
                    cname = n["name"]
                    props = resolve_node_props(row, n)
                    entry = components.setdefault(
                        cname,
                        {"name": cname, "class": n["class"], "source": "CDO", "properties": {}},
                    )
                    entry["properties"].update(props)

        # 3. Merge SCS_Node components
        for n in nodes:
            if n["class"] != "SCS_Node":
                continue
            sp = attrs(n)
            ct = sp.get("ComponentTemplate", 0)
            var_name = sp.get("InternalVariableName")
            if not var_name or not isinstance(ct, int) or not (0 < ct <= len(nodes)):
                continue
            comp = nodes[ct - 1]
            cprops = resolve_node_props(row, comp)
            components[var_name] = {
                "name": var_name,
                "class": comp["class"],
                "source": "SCS",
                "parent_var": sp.get("ParentComponentOrVariableName"),
                "attach_to": sp.get("AttachToName"),
                "properties": cprops,
            }

        # 4. Merge InheritableComponentHandler overrides (including AISenseConfig_* subobjects)
        ich = bp_props.get("InheritableComponentHandler")
        for n in nodes:
            if n["class"] == "InheritableComponentHandler" and n["id"] == ich:
                for rec in simple(attrs(n).get("Records", [])):
                    ct = rec.get("ComponentTemplate", 0)
                    key_info = rec.get("ComponentKey", {})
                    var_name = key_info.get("SCSVariableName")
                    if not var_name or not isinstance(ct, int) or not (0 < ct <= len(nodes)):
                        continue
                    comp = nodes[ct - 1]
                    cprops = resolve_node_props(row, comp)
                    entry = components.setdefault(
                        var_name,
                        {"name": var_name, "class": comp["class"], "source": "ICH", "properties": {}},
                    )
                    entry["properties"].update(cprops)

        result = {
            "class_name": gen_class,
            "package": k,
            "path": row["path"],
            "source_sha256": self.bundle.sha256_path(self.bundle.root / row["path"]),
            "parent_chain": chain,
            "cdo": cdo,
            "components": components,
            "raw_row": row,
        }
        self._resolved[k] = result
        return result


def ue_trs_to_fp(
    loc_cm: list[float] | tuple[float, ...],
    rot_deg: list[float] | tuple[float, ...],
    scale: list[float] | tuple[float, ...],
) -> dict:
    """Convert UE cm Z-up TRS to Foreplay Y-up meters matching `world.json`."""
    pos_m = ue_to_fp_point(loc_cm)
    q_ue = ue_euler_to_quat(float(rot_deg[0]), float(rot_deg[1]), float(rot_deg[2]))
    quat_fp = ue_quat_to_fp(q_ue)
    scale_fp = ue_to_fp_scale(scale)
    mat_fp = trs_to_col_major_mat4(pos_m, quat_fp, scale_fp)
    return {
        "location_ue_cm": [float(loc_cm[0]), float(loc_cm[1]), float(loc_cm[2])],
        "rotation_ue_deg": [float(rot_deg[0]), float(rot_deg[1]), float(rot_deg[2])],
        "scale_ue": [float(scale[0]), float(scale[1]), float(scale[2])],
        "position_fp_m": pos_m,
        "rotation_quat_fp": quat_fp,
        "scale_fp": scale_fp,
        "matrix_fp": mat_fp,
    }


def extract_controllers(resolver: BlueprintChainResolver) -> dict[str, dict]:
    """Decode `BP_AIController_Base` and `BP_AIController_Perception`."""
    out: dict[str, dict] = {}
    for rel in CONTROLLER_BLUEPRINTS:
        pkg = "/game/" + rel.removeprefix("Content/").removesuffix(".uasset").casefold()
        res = resolver.resolve(pkg)
        row = res["raw_row"]
        nodes = row["objects"]

        senses: dict[str, dict] = {}
        dominant_sense = None
        for comp in res["components"].values():
            if comp["class"] == "AIPerceptionComponent":
                dominant_sense = comp["properties"].get("DominantSense")
                # Also decode linked AISenseConfig_* exports referenced by SensesConfig
                raw_comp = next((n for n in nodes if n["class"] == "AIPerceptionComponent"), None)
                if raw_comp:
                    for sid in attrs(raw_comp).get("SensesConfig", []):
                        if isinstance(sid, int) and 0 < sid <= len(nodes):
                            snode = nodes[sid - 1]
                            sp = resolve_node_props(row, snode)
                            senses[snode["class"]] = sp

        tags_comp = res["components"].get("AC_GameplayTags", {}).get("properties", {})
        gameplay_tags = tags_comp.get("Gameplay Tags", {}).get("tags", [])
        stem = Path(rel).stem
        out[stem] = {
            "class_name": res["class_name"],
            "blueprint_path": res["path"],
            "source_sha256": res["source_sha256"],
            "parent_chain": res["parent_chain"],
            "gameplay_tags": gameplay_tags,
            "dominant_sense": dominant_sense,
            "senses": senses,
        }
    return out


def extract_archetypes(
    bundle: MstStandaloneBundle,
    resolver: BlueprintChainResolver,
    skeletal_records: dict[str, dict],
    clip_records: dict[str, dict],
    scene_dir: Path,
) -> dict[str, dict]:
    """Decode all 6 creature/NPC archetypes with full inherited CDO + SCS/ICH resolution."""
    combat_styles = load_enum_labels(bundle, "/game/hyper/core/npcbehaviorsystem/datamodel/enumerations/aicombat/e_combatstyles")
    move_modes = load_enum_labels(bundle, "/game/hyper/core/locomotion/datamodel/enumerations/e_grounded_movementmodes")

    mesh_idx_path = scene_dir / "mesh-index.json"
    scene_meshes_by_pkg: dict[str, dict] = {}
    if mesh_idx_path.is_file():
        for row in json.loads(mesh_idx_path.read_bytes()).values():
            scene_meshes_by_pkg[row["package"].casefold()] = row

    # Also read AC_CH_Attribute_Manager_Base defaults for complete base metrics
    attr_mgr_fid = bundle.by_name.get("/game/hyper/attribute_system/blueprints/ac_ch_attribute_manager_base")
    attr_defaults: dict = {}
    if attr_mgr_fid is not None:
        a_rel, a_path, _, _ = bundle.by_id[attr_mgr_fid]
        a_row = decode_package_props(a_path, Path(a_rel))
        a_cdo = next((o for o in a_row["objects"] if o["name"].startswith("Default__")), None)
        if a_cdo:
            attr_defaults = resolve_node_props(a_row, a_cdo)

    fpa_by_pkg = {
        ("/game/" + v["path"].removeprefix("Content/").removesuffix(".uasset")).casefold(): k
        for k, v in skeletal_records.items()
    }

    deer_clips = sorted(k for k, v in clip_records.items() if v["category"] == "deer")
    teuthisan_clips = sorted(k for k, v in clip_records.items() if v["category"] == "teuthisan")
    humanoid_clips = sorted(
        k
        for k, v in clip_records.items()
        if v["category"] in ("mannequin_default", "mannequin_actions", "mannequin_sword", "mannequin_bow", "mannequin_unarmed", "mannequin_swimming", "mannequin_hitreact")
    )

    out: dict[str, dict] = {}
    for rel in CREATURE_BLUEPRINTS:
        stem = Path(rel).stem
        pkg = "/game/" + rel.removeprefix("Content/").removesuffix(".uasset").casefold()
        res = resolver.resolve(pkg)
        cdo = res["cdo"]
        comps = res["components"]

        ident = comps.get("AC_Actor_Identifier", {}).get("properties", {})
        actor_name_raw = ident.get("Actor Name")
        ident_name = actor_name_raw[-1] if isinstance(actor_name_raw, list) and actor_name_raw else ""
        cdo_name = cdo.get("Character Name", "")
        if ident_name and ident_name != "AI":
            actor_display = ident_name
        elif cdo_name and cdo_name != "AI":
            actor_display = cdo_name
        else:
            actor_display = ident_name or cdo_name or stem

        mesh_p = comps.get("CharacterMesh0", {}).get("properties", {})
        retarget_p = comps.get("SkeletalMesh", {}).get("properties", {})
        primary_mesh_pkg = (retarget_p or mesh_p).get("SkeletalMesh") or (retarget_p or mesh_p).get("SkinnedAsset") or ""
        primary_anim_pkg = (retarget_p or mesh_p).get("AnimClass") or ""
        base_mesh_pkg = mesh_p.get("SkeletalMesh") or mesh_p.get("SkinnedAsset") or ""

        attached_static: list[dict] = []
        for cname, cinfo in comps.items():
            if cinfo["class"] == "StaticMeshComponent":
                sp = cinfo["properties"]
                sm_pkg = sp.get("StaticMesh")
                if sm_pkg:
                    sm_entry = scene_meshes_by_pkg.get(str(sm_pkg).casefold(), {})
                    attached_static.append({
                        "component": cname,
                        "parent": cinfo.get("parent_var"),
                        "static_mesh_package": sm_pkg,
                        "scene_mesh_id": sm_entry.get("id"),
                        "scene_mesh_file": sm_entry.get("file"),
                    })

        cap_p = comps.get("CollisionCylinder", {}).get("properties", {})
        half_h_cm = float(cap_p.get("CapsuleHalfHeight", 88.0))
        radius_cm = float(cap_p.get("CapsuleRadius", 34.0))

        move_p = comps.get("CharMoveComp", {}).get("properties", {})
        nav_props = move_p.get("NavAgentProps", {})
        max_walk_cm_s = float(move_p.get("MaxWalkSpeed", 500.0))

        attr_comp = (
            comps.get("AC_Attribute_Manager_Example")
            or comps.get("AC_Attribute_Manager_Base")
            or {}
        ).get("properties", {})
        ragdoll_p = comps.get("AC_Ragdoll", {}).get("properties", {})
        alloc_p = comps.get("AC_Item_Allocator_Advanced", {}).get("properties", {})
        inv_p = comps.get("AC_Inventory_Advanced", {}).get("properties", {})
        voice_p = comps.get("AC_Voice", {}).get("properties", {})
        dlg_p = comps.get("AC_WorldDialogue_Manager", {}).get("properties", {})
        opt_p = comps.get("AC_PlayerProximity_DisableCharacter", {}).get("properties", {})

        is_flee = "CH_AI_Flee_C" in res["parent_chain"]
        if stem in ("CH_AI_Buck_Antler", "CH_AI_Doe"):
            linked_clips = deer_clips
        elif stem == "CH_AI_Teuthisan":
            linked_clips = teuthisan_clips
        else:
            linked_clips = humanoid_clips

        loc_cm = (retarget_p if retarget_p else mesh_p).get("RelativeLocation", list(IDENTITY))
        rot_deg = (retarget_p if retarget_p else mesh_p).get("RelativeRotation", list(IDENTITY))
        scl_vec = (retarget_p if retarget_p else mesh_p).get("RelativeScale3D", list(ONE))

        fpa_key = fpa_by_pkg.get(primary_mesh_pkg.casefold(), "")
        out[stem] = {
            "class_name": res["class_name"],
            "blueprint_path": res["path"],
            "source_sha256": res["source_sha256"],
            "parent_chain": res["parent_chain"],
            "character_name": actor_display,
            "actor_id_tag": ident.get("Actor ID", {}).get("tag") if isinstance(ident.get("Actor ID"), dict) else None,
            "own_affiliations": ident.get("Own Affiliations", {}).get("tags", []) if isinstance(ident.get("Own Affiliations"), dict) else [],
            "actor_tags": cdo.get("Tags", []),
            "ai_controller_class": cdo.get("AIControllerClass"),
            "auto_possess_ai": cdo.get("AutoPossessAI"),
            "skeletal_mesh": {
                "package": primary_mesh_pkg,
                "fpa_name": fpa_key,
                "fpa_file": f"../motion/{fpa_key}.fpa" if fpa_key else None,
                "anim_blueprint": primary_anim_pkg,
                "base_retarget_mesh_package": base_mesh_pkg if retarget_p else None,
                "base_retarget_anim_blueprint": mesh_p.get("AnimClass") if retarget_p else None,
                "relative_location_cm": list(loc_cm),
                "relative_rotation_deg": list(rot_deg),
                "relative_scale": list(scl_vec),
                "attached_static_meshes": attached_static,
            },
            "capsule": {
                "half_height_cm": half_h_cm,
                "radius_cm": radius_cm,
                "half_height_m": round(half_h_cm * 0.01, 6),
                "radius_m": round(radius_cm * 0.01, 6),
            },
            "movement": {
                "max_walk_speed_cm_s": max_walk_cm_s,
                "max_walk_speed_m_s": round(max_walk_cm_s * 0.01, 6),
                "min_analog_walk_speed_cm_s": float(move_p.get("MinAnalogWalkSpeed", 200.0)),
                "braking_deceleration_walking": float(move_p.get("BrakingDecelerationWalking", 2000.0)),
                "max_step_height_cm": float(move_p.get("MaxStepHeight", 50.0)),
                "rotation_rate_deg_s": list(move_p.get("RotationRate", (0.0, 720.0, 0.0))),
                "orient_rotation_to_movement": bool(move_p.get("bOrientRotationToMovement", False)),
                "use_controller_desired_rotation": bool(move_p.get("bUseControllerDesiredRotation", True)),
                "nav_agent_radius_cm": float(nav_props.get("AgentRadius", radius_cm)),
                "nav_agent_height_cm": float(nav_props.get("AgentHeight", half_h_cm * 2.0)),
                "can_crouch": bool(nav_props.get("bCanCrouch", False)),
            },
            "combat_and_behavior": {
                "behavior_mode": "flee" if is_flee else "combat",
                "combat_style": "None" if is_flee else decode_enum_val(cdo.get("Combat Style"), combat_styles),
                "movement_mode_in_combat": decode_enum_val(cdo.get("Movement Mode In Combat"), move_modes),
                "should_roam": bool(cdo.get("Should Roam", True)),
                "roam_radius_cm": float(cdo.get("Radius", 1000.0)),
                "wait_at_target_s": float(cdo.get("Wait At Target (Seconds)", 2.0)),
                "wait_at_flee_target_s": float(cdo.get("Wait At Flee Target (Seconds)", 1.0)),
                "flee_distance_cm": float(cdo.get("Flee Distance", 2000.0)),
                "max_follow_distance_cm": float(cdo.get("Max Follow Distance", 1500.0)),
                "distance_to_maintain_cm": float(cdo.get("Distance To Maintain", 750.0)),
                "melee_attack_range_cm": float(cdo.get("Melee Attack Range", 150.0)),
                "melee_attack_speed": float(cdo.get("Melee Attack Speed", 1.0)),
                "ranged_attack_speed": float(cdo.get("Ranged Attack Speed", 1.0)),
                "damage_override": float(cdo.get("Damage Override", 5.0)),
                "attack_radius_override_cm": float(cdo.get("Attack Radius Override", 100.0)),
                "attack_animation_override": cdo.get("Attack Animation Override"),
                "start_following_montage": cdo.get("Start Following Montage"),
                "start_following_montage_play_rate": float(cdo.get("Start Following Montage Play Rate", 1.0)),
                "possible_weapons": [
                    w.get("RowName") for w in cdo.get("Possible Weapons", []) if isinstance(w, dict) and w.get("RowName")
                ],
                "should_respond_on_sight": bool(cdo.get("Should Respond On Sight", True)),
                "should_respond_on_attacked": bool(cdo.get("Should Respond On Attacked", True)),
                "should_respond_to_sound": bool(cdo.get("Should Respond To Sound", True)),
                "respawn_time_s": float(cdo.get("Respawn Time", 90.0)),
                "should_disable_when_no_player_near": bool(cdo.get("Should Disable When No Player Near", True)),
                "in_sphere_radius_cm": float(cdo.get("In Sphere Radius", 2500.0)),
                "ai_visibility_enabled_on_disable": bool(opt_p.get("AI Visibility Enabled", False)),
            },
            "vitals_and_ragdoll": {
                "current_health": attr_comp.get("Current Health"),
                "set_random_current_health": bool(cdo.get("Set Random Current Health", False)),
                "health_range": cdo.get("Health Range"),
                "use_additive_hit_animation": bool(attr_comp.get("Use additive hit animation", True)),
                "use_additive_hit_animation_on_die": bool(attr_comp.get("Use Additive Hit Animation On Die", True)),
                "default_hit_animations": attr_comp.get("Default Hit Animations", attr_defaults.get("Default Hit Animations")),
                "bone_damage_multiplier": attr_defaults.get("Bone Damage Multiplier", []),
                "ragdoll_root_bone": ragdoll_p.get("Ragdoll Root Bone"),
                "ragdoll_uses_snapshot": ragdoll_p.get("Uses Snapshot"),
            },
            "loot_and_dialogue": {
                "has_loot_bag_spawner": "AC_InventoryLootBagSpawner" in comps,
                "inventory_type": inv_p.get("Inventory Type", {}).get("tag") if isinstance(inv_p.get("Inventory Type"), dict) else None,
                "allocation_list_row": alloc_p.get("Allocation List", {}).get("RowName") if isinstance(alloc_p.get("Allocation List"), dict) else None,
                "voice": voice_p.get("Voice"),
                "predefined_sentences": voice_p.get("Predefined Sentences"),
                "dialogue_proximity_radius_cm": dlg_p.get("Proximity Radius"),
            },
            "animations": linked_clips,
        }
    return out


def extract_map_spawns(
    bundle: MstStandaloneBundle,
    archetypes: dict[str, dict],
) -> tuple[list[dict], list[dict], str]:
    """Extract all placed AI spawns from `Map_MST_Pro.umap` (+ NPC/vendor/mainmenu placements)."""
    map_path = bundle.root / MAP_MST_PRO_REL
    map_sha = bundle.sha256_path(map_path)
    row = decode_package_props(map_path, Path(MAP_MST_PRO_REL))
    nodes = row["objects"]

    archetype_by_cls = {v["class_name"]: k for k, v in archetypes.items()}
    ai_spawns: list[dict] = []
    npc_placements: list[dict] = []

    for o in nodes:
        if not o["outer"] or nodes[o["outer"] - 1]["class"] != "Level":
            continue
        cls = o["class"]
        p = attrs(o)
        root_id = p.get("RootComponent")
        loc = list(IDENTITY)
        rot = list(IDENTITY)
        scl = list(ONE)
        if isinstance(root_id, int) and 0 < root_id <= len(nodes):
            rp = attrs(nodes[root_id - 1])
            if "RelativeLocation" in rp:
                loc = list(simple(rp["RelativeLocation"]))
            if "RelativeRotation" in rp:
                rot = list(simple(rp["RelativeRotation"]))
            if "RelativeScale3D" in rp:
                scl = list(simple(rp["RelativeScale3D"]))

        if cls in archetype_by_cls:
            arch_name = archetype_by_cls[cls]
            trs = ue_trs_to_fp(loc, rot, scl)
            overrides: dict = {}
            if "Set Random Current Health" in p:
                overrides["set_random_current_health"] = bool(p["Set Random Current Health"])
            if "SpawnCollisionHandlingMethod" in p:
                overrides["spawn_collision_handling"] = p["SpawnCollisionHandlingMethod"]
            # Check component overrides on CharMoveComp if present
            for c in nodes:
                if c["outer"] == o["id"] and c["class"] == "CharacterMovementComponent":
                    cp = attrs(c)
                    if "NavAgentProps" in cp:
                        overrides["nav_agent_props"] = simple(cp["NavAgentProps"])
            ai_spawns.append({
                "map": "mst_pro_island",
                "object_id": o["id"],
                "actor_name": o["name"],
                "actor_label": p.get("ActorLabel", o["name"]),
                "actor_guid": p.get("ActorGuid", ""),
                "class_name": cls,
                "archetype": arch_name,
                "tags": list(simple(p.get("Tags", []))),
                "instance_overrides": overrides,
                **trs,
            })
        elif cls.startswith(("BP_Vendor_", "CH_VisualOverride_")) or cls == "BP_Interact_Location_Vendor_Base_C":
            trs = ue_trs_to_fp(loc, rot, scl)
            npc_placements.append({
                "map": "mst_pro_island",
                "object_id": o["id"],
                "actor_name": o["name"],
                "actor_label": p.get("ActorLabel", o["name"]),
                "actor_guid": p.get("ActorGuid", ""),
                "class_name": cls,
                **trs,
            })

    # Include MainMenu Echo showcase character placement from Map_MainMenu_Cave_MST_Pro.umap
    mm_path = bundle.root / MAP_MAINMENU_REL
    if mm_path.is_file():
        mm_row = decode_package_props(mm_path, Path(MAP_MAINMENU_REL))
        mm_nodes = mm_row["objects"]
        for o in mm_nodes:
            if o["class"] == "CH_MainMenu_Echo_C":
                p = attrs(o)
                root_id = p.get("RootComponent")
                loc, rot, scl = list(IDENTITY), list(IDENTITY), list(ONE)
                if isinstance(root_id, int) and 0 < root_id <= len(mm_nodes):
                    rp = attrs(mm_nodes[root_id - 1])
                    if "RelativeLocation" in rp:
                        loc = list(simple(rp["RelativeLocation"]))
                    if "RelativeRotation" in rp:
                        rot = list(simple(rp["RelativeRotation"]))
                    if "RelativeScale3D" in rp:
                        scl = list(simple(rp["RelativeScale3D"]))
                npc_placements.append({
                    "map": "main_menu_cave",
                    "object_id": o["id"],
                    "actor_name": o["name"],
                    "actor_label": p.get("ActorLabel", o["name"]),
                    "actor_guid": p.get("ActorGuid", ""),
                    "class_name": o["class"],
                    "skeletal_mesh": "SKM_Echo",
                    **ue_trs_to_fp(loc, rot, scl),
                })

    ai_spawns.sort(key=lambda r: (r["archetype"], r["object_id"]))
    npc_placements.sort(key=lambda r: (r["map"], r["object_id"]))
    return ai_spawns, npc_placements, map_sha


def verify_all(archive: Path) -> dict:
    """Offline verification of `motion/*.fpa`, `motion/*.fpclip.fp`, `motion/*.fpcurves.fp`, and `scene/creatures.json`."""
    motion_dir = archive / "motion"
    scene_dir = archive / "scene"

    manifest_path = motion_dir / "manifest.json"
    skel_idx_path = motion_dir / "skeletal-index.json"
    creatures_path = scene_dir / "creatures.json"
    check(manifest_path.is_file(), f"Missing {manifest_path}")
    check(skel_idx_path.is_file(), f"Missing {skel_idx_path}")
    check(creatures_path.is_file(), f"Missing {creatures_path}")

    manifest = json.loads(manifest_path.read_bytes())
    check(manifest.get("schema") == "foreplay.mst_motion/1", "Wrong motion manifest schema")
    skel_idx = json.loads(skel_idx_path.read_bytes())

    skeletal_meshes = manifest["skeletal_meshes"]
    counts = manifest.get("counts", {})
    core_names = {name for name, _, _ in TARGET_SKELETAL_MESHES}
    check(core_names.issubset(skeletal_meshes), f"Missing core skeletal meshes: {sorted(core_names - set(skeletal_meshes))}")
    check(
        len(skeletal_meshes) == counts.get("skeletal_meshes", len(skeletal_meshes)),
        f"skeletal_meshes count mismatch: {len(skeletal_meshes)} vs {counts.get('skeletal_meshes')}",
    )
    if counts.get("all_rigs"):
        skipped = len(counts.get("skipped_skeletal_stubs", []))
        check(
            len(skeletal_meshes) + skipped >= 57,
            f"Expected >= 57 SkeletalMeshes when all_rigs=true, got {len(skeletal_meshes)} + {skipped} skipped",
        )
    else:
        check(
            len(skeletal_meshes) >= len(TARGET_SKELETAL_MESHES),
            f"Expected >= {len(TARGET_SKELETAL_MESHES)} skeletal meshes, got {len(skeletal_meshes)}",
        )
    check(skel_idx == skeletal_meshes, "skeletal-index.json mismatch vs manifest.json")

    for name, row in skeletal_meshes.items():
        fpa_path = motion_dir / row["file"]
        check(fpa_path.is_file() and not fpa_path.is_symlink(), f"Missing {fpa_path}")
        raw = fpa_path.read_bytes()
        check(digest(raw) == row["sha256"] and len(raw) == row["bytes"], f"SHA/size mismatch on {fpa_path}")
        validate_fpa(raw, row)

    clips = manifest["clips"]
    check(len(clips) > 0, "No clips in motion/manifest.json")
    check(
        len(clips) == counts.get("clips", len(clips)),
        f"clips count mismatch: {len(clips)} vs {counts.get('clips')}",
    )
    if counts.get("all_anims"):
        check(len(clips) >= 1554, f"Expected >= 1554 clips when all_anims=true, got {len(clips)}")
    cat_counts: collections.Counter[str] = collections.Counter()
    for key, row in clips.items():
        idx_path = motion_dir / row["index_file"]
        pkt_path = motion_dir / row["file"]
        check(idx_path.is_file() and not idx_path.is_symlink(), f"Missing {idx_path}")
        check(pkt_path.is_file() and not pkt_path.is_symlink(), f"Missing {pkt_path}")
        idx_bytes = idx_path.read_bytes()
        pkt_bytes = pkt_path.read_bytes()
        check(digest(idx_bytes) == row["index_sha256"], f"Index SHA mismatch on {idx_path}")
        check(digest(pkt_bytes) == row["sha256"] and len(pkt_bytes) == row["bytes"], f"Packet SHA mismatch on {pkt_path}")
        validate_motion_packet(1, idx_bytes, pkt_bytes)
        cat_counts[row["category"]] += 1

    check(cat_counts["deer"] == 14, f"Expected 14 deer clips, got {cat_counts['deer']}")
    check(cat_counts["teuthisan"] == 4, f"Expected 4 teuthisan clips, got {cat_counts['teuthisan']}")
    check(cat_counts["echo_poses"] == 9, f"Expected 9 echo pose clips, got {cat_counts['echo_poses']}")

    curves = manifest.get("curves", {})
    for key, row in curves.items():
        idx_path = motion_dir / row["index_file"]
        pkt_path = motion_dir / row["file"]
        check(idx_path.is_file() and pkt_path.is_file(), f"Missing curve files for {key}")
        idx_bytes = idx_path.read_bytes()
        pkt_bytes = pkt_path.read_bytes()
        check(digest(idx_bytes) == row["index_sha256"] and digest(pkt_bytes) == row["sha256"], f"Curve SHA mismatch {key}")
        validate_motion_packet(2, idx_bytes, pkt_bytes)

    creatures = json.loads(creatures_path.read_bytes())
    check(creatures.get("schema") == "foreplay.mst_creatures/1", "Wrong creatures.json schema")
    check(len(creatures.get("archetypes", {})) == 6, "Expected 6 creature/NPC archetypes")
    check("BP_AIController_Perception" in creatures.get("controllers", {}), "Missing BP_AIController_Perception")
    spawns = creatures.get("spawns", [])
    check(len(spawns) == 18, f"Expected 18 AI spawns in Map_MST_Pro.umap, got {len(spawns)}")

    for name, arch in creatures["archetypes"].items():
        fpa_name = arch["skeletal_mesh"].get("fpa_name")
        check(fpa_name in skeletal_meshes, f"Archetype {name} references missing .fpa {fpa_name}")
        for anim_key in arch.get("animations", []):
            check(anim_key in clips, f"Archetype {name} references missing clip {anim_key}")

    for sp in spawns:
        check(sp["archetype"] in creatures["archetypes"], f"Spawn references unknown archetype {sp['archetype']}")
        check(len(sp["position_fp_m"]) == 3 and all(map(math.isfinite, sp["position_fp_m"])), "Non-finite spawn pos")
        check(len(sp["rotation_quat_fp"]) == 4 and all(map(math.isfinite, sp["rotation_quat_fp"])), "Non-finite spawn quat")
        check(len(sp["matrix_fp"]) == 16 and all(map(math.isfinite, sp["matrix_fp"])), "Non-finite spawn matrix")

    return {
        "skeletal_meshes": len(skeletal_meshes),
        "clips": len(clips),
        "curves": len(curves),
        "clip_categories": dict(sorted(cat_counts.items())),
        "controllers": len(creatures["controllers"]),
        "archetypes": len(creatures["archetypes"]),
        "map_ai_spawns": len(spawns),
        "npc_placements": len(creatures.get("npc_placements", [])),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_UE_ROOT)
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--codec", type=Path, default=DEFAULT_CODEC)
    parser.add_argument("--worker", type=Path, default=DEFAULT_WORKER)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--all-rigs", action="store_true")
    parser.add_argument("--all-anims", action="store_true")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()

    archive = args.archive.resolve()
    motion_dir = archive / "motion"
    scene_dir = archive / "scene"

    if not args.verify:
        root = args.root.resolve()
        has_uproject = (root / "MST_Pro.uproject").is_file() or any(root.glob("*.uproject"))
        check(root.is_dir() and (root / "Content").is_dir() and has_uproject, f"Invalid MST UE root: {root}")
        check(args.codec.is_file(), f"Missing foreplay-surface-codec at {args.codec}")
        check(args.worker.is_file(), f"Missing cook_motion worker at {args.worker}")
        motion_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        scene_dir.mkdir(parents=True, exist_ok=True, mode=0o700)

        manifest_path = motion_dir / "manifest.json"
        prev = json.loads(manifest_path.read_bytes()) if args.resume and manifest_path.exists() else {}
        bundle = MstStandaloneBundle(root, args.codec)

        skeletal_records, material_table, skipped_stubs = cook_skeletal_meshes(
            bundle,
            motion_dir,
            args.all_rigs,
            args.resume,
            prev.get("skeletal_meshes", {}),
        )
        clip_records, curve_records, cat_counts = cook_animations(
            bundle,
            motion_dir,
            args.worker,
            args.all_anims,
            args.resume,
            prev.get("clips", {}),
            prev.get("curves", {}),
        )

        # Flat index compatible with oxide_mst_view.rs (`HashMap<String, MotionIndexEntry>`)
        atomic(
            motion_dir / "skeletal-index.json",
            json.dumps(skeletal_records, sort_keys=True, indent=2).encode() + b"\n",
        )
        manifest = {
            "schema": "foreplay.mst_motion/1",
            "counts": {
                "all_rigs": args.all_rigs,
                "all_anims": args.all_anims,
                "skeletal_meshes": len(skeletal_records),
                "skipped_skeletal_stubs": skipped_stubs,
                "clips": len(clip_records),
                "curves": len(curve_records),
                "categories": cat_counts,
            },
            "material_table": material_table,
            "skeletal_meshes": skeletal_records,
            "clips": clip_records,
            "curves": curve_records,
        }
        atomic(manifest_path, canonical_json(manifest))

        resolver = BlueprintChainResolver(bundle)
        controllers = extract_controllers(resolver)
        archetypes = extract_archetypes(bundle, resolver, skeletal_records, clip_records, scene_dir)
        spawns, npc_placements, map_sha = extract_map_spawns(bundle, archetypes)

        spawns_by_class = collections.Counter(s["archetype"] for s in spawns)
        creatures_doc = {
            "schema": "foreplay.mst_creatures/1",
            "coordinate_system": {
                "name": "foreplay_y_up_meters",
                "axis_mapping": "[UE.Y*0.01, UE.Z*0.01, -UE.X*0.01]",
                "matrix_layout": "column_major_4x4",
            },
            "source_map": {
                "name": "mst_pro_island",
                "umap": MAP_MST_PRO_REL,
                "source_sha256": map_sha,
            },
            "counts": {
                "controllers": len(controllers),
                "archetypes": len(archetypes),
                "map_ai_spawns": len(spawns),
                "spawns_by_archetype": dict(sorted(spawns_by_class.items())),
                "npc_placements": len(npc_placements),
            },
            "controllers": controllers,
            "archetypes": archetypes,
            "spawns": spawns,
            "npc_placements": npc_placements,
        }
        atomic(scene_dir / "creatures.json", json.dumps(creatures_doc, sort_keys=True, indent=2).encode() + b"\n")
        print(
            f"Creatures catalog: controllers={len(controllers)} archetypes={len(archetypes)} "
            f"spawns={dict(sorted(spawns_by_class.items()))} npc_placements={len(npc_placements)}",
            flush=True,
        )

    summary = verify_all(archive)
    print("Verified MST actors & motion:", json.dumps(summary, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
