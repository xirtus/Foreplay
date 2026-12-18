#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Headless UE 5.9 Hyper Multiplayer Survival Template (MST Pro) scene extractor.

Extracts 100% real UE 5.9 binary meshes, PBR textures, materials, lights,
landscapes, and actor/ISM/Blueprint/LevelInstance transforms from read-only
`/Users/xmacbookm5/Documents/Unreal Projects/HyperMultiplayerSurvivalT` into
`port_mounts/port-archives/hyper-mst/scene/`:

  - Three MST Pro maps:
      1. `main_menu_cave`: `Map_MainMenu_Cave_MST_Pro.umap` (+ expanded `LI_Cave_Small`)
      2. `cave_small`: `LI_Cave_Small.umap` + all 157 `__ExternalActors__`
      3. `mst_pro_island`: `Map_MST_Pro.umap` (+ expanded `LI_Cave_Small` & Landscape)
  - Only referenced `StaticMesh`es -> `scene/meshes/<mesh_id>.fpm` (`FPUE5MSH`),
    validated with `ue_surface_mesh.validate_mesh`.
  - Only referenced `Material` / `MaterialInstanceConstant` PBR graphs ->
    `scene/materials.json` + mip-0 `<= 1024px` PNGs in `scene/textures/<tex_id>.png`.
  - `scene/mesh-index.json`, `scene/landscape_<map>.f32`, and `scene/world.json`
    in Foreplay Y-up meters (`[UE.Y*0.01, UE.Z*0.01, -UE.X*0.01]`, column-major
    `matrix_fp: [[f32; 4]; 4]`, `world_pos: [x, y, z]`).

Supports offline `--verify` without touching the read-only UE source project.
"""
from __future__ import annotations

import argparse
import array
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import ctypes
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import sys
import zlib

from ue_city_deep import read_package
from ue_city_properties import Reader, Unsupported, nested, object_class, properties, require, values
from ue_extract_pbr_textures import (
    ATTRIBUTE_GUID_TO_NAME,
    LINEAR_COMPRESSION_SETTINGS,
    MAX_PNG_DIM,
    PbrDecoder,
    classify_tex_param,
    classify_tex_stem,
    collect_sockets,
    downsample_box_rgba,
    encode_png_rgba,
    extract_rgba,
    linear_to_srgb_u8,
    norm_key,
    pick_scalar_channel,
    restore_uedelta_8bit,
    verify_png_bytes,
)

# Precomputed 8-bit linear -> sRGB LUT and 16-bit half-float -> linear u8 LUT.
_SRGB_U8_LUT = bytes(linear_to_srgb_u8(i / 255.0) for i in range(256))


def _build_f16_lut() -> bytes:
    raw_u16 = struct.pack("<65536H", *range(65536))
    halves = struct.unpack("<65536e", raw_u16)
    out = bytearray(65536)
    for idx, val in enumerate(halves):
        if not math.isfinite(val) or val <= 0.0:
            out[idx] = 0
        elif val >= 1.0:
            out[idx] = 255
        else:
            out[idx] = int(round(val * 255.0))
    return bytes(out)


_F16_TO_LINEAR_U8 = _build_f16_lut()


def restore_uedelta_16bit_swar(buf: bytearray, w: int, h: int, channels: int) -> None:
    """SWAR big-int vectorized UE5 FImageCoreDelta 16-bit restore (+0x7F80 mod 2^16 == -0x8080)."""
    bpp = channels * 2
    row = w * bpp
    parts = (row + 4095) // 4096
    step = row if (row <= 4096 or w * h <= 136 * 136) else (((row + parts // 2) // parts + 63) // 64) * 64
    mv = memoryview(buf)
    for x in range(0, row, step):
        length = min(step, row - x)
        cuts = max(1, (length // bpp) * h // 32768)
        while cuts > 512:
            cuts //= 2
        rows = (h + cuts - 1) // cuts
        n_pairs = (length // 2 + 1) // 2
        even_mask = int.from_bytes((b"\xff\xff\x00\x00" * n_pairs)[:length], "little")
        bias_even = int.from_bytes((b"\x80\x7f\x00\x00" * n_pairs)[:length], "little")
        prev = int.from_bytes(mv[x : x + length], "little")
        for y in range(1, h):
            off = y * row + x
            cur = int.from_bytes(mv[off : off + length], "little")
            if y % rows:
                s_even = ((prev & even_mask) + (cur & even_mask) + bias_even) & even_mask
                s_odd = (((prev >> 16) & even_mask) + ((cur >> 16) & even_mask) + bias_even) & even_mask
                cur = s_even | (s_odd << 16)
                mv[off : off + length] = cur.to_bytes(length, "little")
            prev = cur


def _apply_srgb_rgb_inplace(rgba: bytearray) -> bytes:
    mv = memoryview(rgba)
    for ch in range(3):
        mv[ch::4] = bytes(mv[ch::4]).translate(_SRGB_U8_LUT)
    return bytes(rgba)
from ue_extract_voyager_scene import (
    BLUEPRINT_FIELDS,
    CDO_DEFAULT_FIELDS,
    LIGHT_COMPONENT_CLASSES,
    VoyagerBlueprints,
    compose_ue_chain,
    fp_aabb_from_ue,
    fp_transform_dict,
    mat3_to_quat,
    mat4_mul_col,
    q_mul,
    q_normalize,
    q_rot_vec,
    trs_to_col_major_mat4,
    ue_euler_to_quat,
    ue_instance_to_fp,
    ue_quat_to_fp,
    ue_to_fp_dir,
    ue_to_fp_point,
    ue_to_fp_scale,
)
from ue_hyper_terrain import bgra_delta, texel
from ue_hyper_world import IDENTITY, ONE, attrs, decode_instances, native_tail, ordered_actors, simple
from ue_surface_mesh import SIZES, UCB, VERTEX, publish, validate_mesh
from ue_surface_nodes import SurfaceDecoder, export_range

REPO = Path(__file__).resolve().parents[1]
ARCHIVE = REPO / "port_mounts/port-archives/hyper-mst"
SCENE_DIR = ARCHIVE / "scene"
DEFAULT_UE_ROOT = Path.home() / "Documents/Unreal Projects/HyperMultiplayerSurvivalT"
DEFAULT_ENGINE_CONTENT = Path("/Users/Shared/Epic Games/UE_5.9/Engine/Content")
DEFAULT_OODLE_PATHS = (
    Path("/Users/Shared/Epic Games/UE_5.9/Engine/Binaries/DotNET/UnrealBuildTool/runtimes/osx-arm64/native/liboo2core.dylib"),
    Path("/Users/Shared/Epic Games/UE_5.8/Engine/Binaries/DotNET/UnrealBuildTool/runtimes/osx-arm64/native/liboo2core.dylib"),
)
DEFAULT_CODEC_PATHS = (
    REPO / "scripts/ue_surface_codec/target/release/foreplay-surface-codec",
    REPO.parent / "fp-engine/scripts/ue_surface_codec/target/release/foreplay-surface-codec",
)

MAX_UCB_LIMIT = 1024 << 20
MAX_FPM_VERTS = 1_900_000
MAX_FPM_INDICES = 11_700_000
DEDUP_THRESHOLD_REFS = 400_000

TARGET_MAPS = {
    "main_menu_cave": "Hyper/_Templates/MultiplayerSurvivalTemplate/Map/MST_Pro/MainMenu/Map_MainMenu_Cave_MST_Pro.umap",
    "cave_small": "Hyper/Environment_Building/LevelInstances/LI_Cave_Small.umap",
    "mst_pro_island": "Hyper/_Templates/MultiplayerSurvivalTemplate/Map/MST_Pro/Map_MST_Pro.umap",
}
CAVE_EXTERNAL_DIR = "Hyper/Environment_Building/LevelInstances/LI_Cave_Small"

SKIP_MESH_PACKAGES = frozenset({
    "/engine/enginesky/sm_skysphere",
    "/engine/maptemplates/sky/sm_skysphere",
    "/game/hyper/daynightcycle/sm_skysphere",
    "/game/hyper/resourcepack/environments/godray/mesh/sm_godray_plane",
    "/water/meshes/lakemesh",
})

ALLOWED_ROLES = frozenset({
    "cave", "terrain", "rock", "ore", "tree", "foliage", "buildable",
    "station", "campfire", "farm", "fishing", "chest", "prop", "water",
})

# Extend Blueprint CDO/SCS capture for MST interactive/harvestable actors.
MST_CDO_MESH_FIELDS = ("Static Mesh", "Buildable Mesh", "Mesh", "DefaultMesh")

# Real UE 5.9 AutoLandscape PBR ground texture targets (slot_key, canonical /Game/... asset, as_linear).
LANDSCAPE_GROUND_TEXTURES: tuple[tuple[str, str, bool], ...] = (
    ("sand_albedo", "/Game/Hyper/ResourcePack/Tileable_Materials/sand_02/textures/T_sand_02_diff", False),
    ("sand_normal", "/Game/Hyper/ResourcePack/Tileable_Materials/sand_02/textures/T_sand_02_nor", True),
    ("sand_disp", "/Game/Hyper/ResourcePack/Tileable_Materials/sand_02/textures/T_sand_02_disp", True),
    ("forest_albedo", "/Game/Hyper/ResourcePack/Tileable_Materials/Landscape/forest_ground_04/textures/T_forest_ground_04_diff", False),
    ("forest_normal", "/Game/Hyper/ResourcePack/Tileable_Materials/Landscape/forest_ground_04/textures/T_forest_ground_04_nor", True),
    ("mud_albedo", "/Game/Hyper/ResourcePack/Tileable_Materials/Landscape/brown_mud_leaves_01/textures/T_brown_mud_leaves_01_diff", False),
    ("mud_normal", "/Game/Hyper/ResourcePack/Tileable_Materials/Landscape/brown_mud_leaves_01/textures/T_brown_mud_leaves_01_nor", True),
    ("path_albedo", "/Game/Hyper/ResourcePack/Tileable_Materials/Landscape/LeafyPath/Textures/T_LeafPathStones_D", False),
    ("path_normal", "/Game/Hyper/ResourcePack/Tileable_Materials/Landscape/LeafyPath/Textures/T_LeafPathStones_N", True),
    ("cliff_albedo", "/Game/Hyper/ResourcePack/Tileable_Materials/Landscape/RockWall/Textures/T_RockCliff_4K_Color", False),
    ("cliff_normal", "/Game/Hyper/ResourcePack/Tileable_Materials/Landscape/RockWall/Textures/T_RockCliff_4K_Normal", True),
    ("cliff_disp", "/Game/Hyper/ResourcePack/Tileable_Materials/Landscape/RockWall/Textures/T_RockCliff_4K_Displacement", True),
    ("snow_albedo", "/Game/Hyper/ResourcePack/Tileable_Materials/Landscape/Snow/Textures/T_Snow_Color", False),
    ("sandstone_albedo", "/Game/Hyper/ResourcePack/Tileable_Materials/Sandstone/Textures/T_Sandstone_Color", False),
    ("grass_dirt_mask", "/Game/Hyper/ResourcePack/Environments/Textures/T_GrassVsDirst_Mask_4k_Blur_LargeOpenSpots", True),
    ("macro_variation", "/Game/Hyper/ResourcePack/Tileable_Materials/Landscape/Grass/Textures/T_MacroVariation", True),
)

AUTOLANDSCAPE_MATERIAL_CHAIN: tuple[str, ...] = (
    "/Game/Hyper/Environment_Building/AutoLandscape/BaseMaterial/Base/M_AutoLandscape_Base",
    "/Game/Hyper/Environment_Building/AutoLandscape/BaseMaterial/Instance/MI_AutoLandscape_Island_Green",
    "/Game/Hyper/Environment_Building/AutoLandscape/BaseMaterial/Instance/Configs/MI_AutoLandscape_Island_Island_BeachAndGrass",
    "/Game/Hyper/Environment_Building/AutoLandscape/BaseMaterial/Instance/Configs/Edits/MI_AutoLandscape_Island_Green_Island_MSTPro",
)

GRASS_LAYER_ASSETS: tuple[tuple[str, str], ...] = (
    ("GT_Dummy_01", "/Game/Hyper/Environment_Building/AutoLandscape/FoliageLayers/GT_Dummy_01"),
    ("LG_GrassDebris_01", "/Game/Hyper/Environment_Building/AutoLandscape/FoliageLayers/LG_GrassDebris_01"),
    ("LG_Rocks_01", "/Game/Hyper/Environment_Building/AutoLandscape/FoliageLayers/LG_Rocks_01"),
    ("LG_Rocks_02", "/Game/Hyper/Environment_Building/AutoLandscape/FoliageLayers/LG_Rocks_02"),
)

EXTRA_GRASS_MESH_ASSETS: tuple[str, ...] = (
    "/Game/Hyper/ResourcePack/Environments/Foliage/Grass/GrassPatch_B/SM_GrassPatch_B04",
)

NIAGARA_SYSTEM_ASSETS: tuple[tuple[str, str], ...] = (
    ("NS_2DGasTorch", "/Game/Hyper/ResourcePack/Effects/Particles/2DGas/NS_2DGasTorch"),
    ("NS_Echo_Footstep_Dust", "/Game/Hyper/Locomotion/Chars/Echo/EchoContent/Effects/Footsteps/Niagara/NS_Echo_Footstep_Dust"),
    ("NS_Dusty", "/Game/Hyper/ResourcePack/Effects/Particles/Environment/NS_Dusty"),
    ("NS_FishingSchool", "/Game/Hyper/Fishing/Blueprints/Fish/NS_FishingSchool"),
    ("NS_Aurora", "/Game/Hyper/ResourcePack/Effects/Abilities/System/NS_Aurora"),
)


# ---------------------------------------------------------------------------
# Codec & Oodle UCB Decompression
# ---------------------------------------------------------------------------

def discover_codec(explicit: Path | None) -> Path | None:
    """Locate prebuilt foreplay-surface-codec if present on disk."""
    if explicit is not None:
        p = explicit.expanduser().resolve()
        return p if p.is_file() else None
    for cand in DEFAULT_CODEC_PATHS:
        if cand.is_file():
            return cand.resolve()
    return None


def discover_oodle() -> ctypes.CDLL | None:
    """Load UE 5.x native liboo2core.dylib via ctypes when available."""
    for cand in DEFAULT_OODLE_PATHS:
        if cand.is_file():
            try:
                lib = ctypes.CDLL(str(cand))
                lib.OodleLZ_Decompress.argtypes = [
                    ctypes.c_void_p, ctypes.c_ssize_t,
                    ctypes.c_void_p, ctypes.c_ssize_t,
                    ctypes.c_int, ctypes.c_int, ctypes.c_int,
                    ctypes.c_void_p, ctypes.c_ssize_t,
                    ctypes.c_void_p, ctypes.c_void_p,
                    ctypes.c_void_p, ctypes.c_ssize_t, ctypes.c_int,
                ]
                lib.OodleLZ_Decompress.restype = ctypes.c_ssize_t
                return lib
            except OSError:
                continue
    return None


class BulkDecoder:
    """Hybrid UCB block & Texture2D decoder using liboo2core and/or foreplay-surface-codec."""

    def __init__(self, codec: Path | None, oodle: ctypes.CDLL | None) -> None:
        self.codec = codec
        self.oodle = oodle

    def unpack_ucb(self, ucb: bytes) -> bytes:
        require(len(ucb) >= 64 and ucb[:4] == UCB, "invalid_ucb_header")
        magic, crc, method, _lvl, _m2, b11 = struct.unpack_from(">IIBBBB", ucb, 0)
        n_blocks = struct.unpack_from(">I", ucb, 12)[0]
        unc_size = struct.unpack_from(">Q", ucb, 16)[0]
        cmp_size = struct.unpack_from(">Q", ucb, 24)[0]
        require(magic == 0xB7756362 and cmp_size == len(ucb), "bad_ucb_sizes")

        if method == 0:
            require(
                n_blocks == 1
                and unc_size == len(ucb) - 64
                and (zlib.crc32(ucb[8:]) & 0xFFFFFFFF) == crc,
                "bad_raw_ucb",
            )
            return ucb[64:]

        # Prefer foreplay-surface-codec when <= 512 MiB (verifies blake3 too);
        # use liboo2core for > 512 MiB Nanite meshes or when codec is absent.
        if self.codec is not None and unc_size <= (512 << 20):
            res = subprocess.run([str(self.codec)], input=ucb, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            if res.returncode == 0:
                return res.stdout

        require(self.oodle is not None and method == 3 and 10 <= b11 <= 26, "missing_oodle_for_ucb")
        block_cap = 1 << b11
        require(n_blocks == (unc_size + block_cap - 1) // block_cap, "ucb_block_count")
        at = 64 + n_blocks * 4
        require(at <= len(ucb) and (zlib.crc32(ucb[8:at]) & 0xFFFFFFFF) == crc, "ucb_header_crc")
        out = bytearray(unc_size)
        out_buf = (ctypes.c_ubyte * unc_size).from_buffer(out)
        pos = 0
        for b_idx in range(n_blocks):
            cnt = struct.unpack_from(">I", ucb, 64 + b_idx * 4)[0]
            blk_len = min(block_cap, unc_size - pos)
            require(0 < cnt <= blk_len and at + cnt <= len(ucb), "ucb_block_bounds")
            if cnt == blk_len:
                out[pos : pos + blk_len] = ucb[at : at + cnt]
            else:
                src_buf = (ctypes.c_ubyte * cnt).from_buffer_copy(ucb[at : at + cnt])
                dec = self.oodle.OodleLZ_Decompress(
                    ctypes.addressof(src_buf), cnt,
                    ctypes.addressof(out_buf) + pos, blk_len,
                    1, 0, 0, None, 0, None, None, None, 0, 3,
                )
                require(dec == blk_len, f"oodle_decompress_failed:{b_idx}:{dec}!={blk_len}")
            at += cnt
            pos += blk_len
        require(at == len(ucb) and pos == unc_size, "ucb_tail_mismatch")
        return bytes(out)

    def decode_screen_texture(self, ucb: bytes, w: int, h: int, fmt: str, comp: str, as_linear: bool) -> tuple[bytes, int, int]:
        """Decode Texture2D mip-0 to RGBA8 bytes (possibly pre-downscaled <= 2048px if codec screen used)."""
        if self.codec is not None:
            use_screen = (
                comp in ("TSCF_PNG", "TSCF_JPEG")
                or fmt in ("TSF_BGRA8", "TSF_G8")
                or (fmt in ("TSF_RGBA16", "TSF_RGBA16F") and comp == "TSCF_None" and not as_linear)
            )
            if use_screen:
                res = subprocess.run(
                    [str(self.codec), "screen", str(w), str(h), fmt, comp],
                    input=ucb, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                )
                if res.returncode == 0:
                    tex_bin = res.stdout
                    magic, rw, rh = struct.unpack_from("<8sII", tex_bin, 0)
                    require(magic == b"FPUETEX1" and len(tex_bin) == 16 + rw * rh * 4, "bad_fpuetex1")
                    return tex_bin[16:], rw, rh

        raw_px = bytearray(self.unpack_ucb(ucb))
        if comp in ("TSCF_PNG", "TSCF_JPEG"):
            rgba, rw, rh = decode_compressed_image_fallback(bytes(raw_px), w, h)
            return rgba, rw, rh

        pixels = w * h
        if fmt == "TSF_BGRA8":
            require(len(raw_px) >= pixels * 4, "short_bgra8")
            del raw_px[pixels * 4 :]
            if comp == "TSCF_UEDELTA":
                restore_uedelta_8bit(raw_px, w, h, 4)
            elif comp != "TSCF_None":
                raise Unsupported(f"unsupported_bgra8_comp:{comp}")
            # Swap B<->R in place
            mv = memoryview(raw_px)
            b_ch = bytes(mv[0::4])
            r_ch = bytes(mv[2::4])
            mv[0::4] = r_ch
            mv[2::4] = b_ch
            return bytes(raw_px), w, h

        if fmt == "TSF_G8":
            require(len(raw_px) >= pixels, "short_g8")
            del raw_px[pixels:]
            if comp == "TSCF_UEDELTA":
                restore_uedelta_8bit(raw_px, w, h, 1)
            elif comp != "TSCF_None":
                raise Unsupported(f"unsupported_g8_comp:{comp}")
            out_px = bytearray(pixels * 4)
            mv = memoryview(out_px)
            mv[0::4] = raw_px
            mv[1::4] = raw_px
            mv[2::4] = raw_px
            mv[3::4] = b"\xff" * pixels
            return bytes(out_px), w, h

        if fmt == "TSF_G16":
            require(len(raw_px) >= pixels * 2, "short_g16")
            del raw_px[pixels * 2 :]
            if comp == "TSCF_UEDELTA":
                restore_uedelta_16bit_swar(raw_px, w, h, 1)
            elif comp != "TSCF_None":
                raise Unsupported(f"unsupported_g16_comp:{comp}")
            g_bytes = bytes(memoryview(raw_px)[1::2])
            out_px = bytearray(pixels * 4)
            mv = memoryview(out_px)
            mv[0::4] = g_bytes
            mv[1::4] = g_bytes
            mv[2::4] = g_bytes
            mv[3::4] = b"\xff" * pixels
            rgba, w, h = downsample_box_rgba(bytes(out_px), w, h, MAX_PNG_DIM)
            return (rgba if as_linear else _apply_srgb_rgb_inplace(bytearray(rgba))), w, h

        if fmt == "TSF_RGBA16":
            require(len(raw_px) >= pixels * 8, "short_rgba16")
            del raw_px[pixels * 8 :]
            if comp == "TSCF_UEDELTA":
                restore_uedelta_16bit_swar(raw_px, w, h, 4)
            elif comp != "TSCF_None":
                raise Unsupported(f"unsupported_rgba16_comp:{comp}")
            linear_rgba = bytes(memoryview(raw_px)[1::2])
            rgba, w, h = downsample_box_rgba(linear_rgba, w, h, MAX_PNG_DIM)
            return (rgba if as_linear else _apply_srgb_rgb_inplace(bytearray(rgba))), w, h

        if fmt == "TSF_RGBA16F":
            require(len(raw_px) >= pixels * 8, "short_rgba16f")
            del raw_px[pixels * 8 :]
            if comp == "TSCF_UEDELTA":
                restore_uedelta_16bit_swar(raw_px, w, h, 4)
            elif comp != "TSCF_None":
                raise Unsupported(f"unsupported_rgba16f_comp:{comp}")
            words = memoryview(raw_px).cast("H")
            # Stride-sample down if > 2048px before scalar lookup, then exact box downsample <= 1024px
            step = max(1, max(w, h) // (MAX_PNG_DIM * 2))
            if step > 1:
                nw, nh = w // step, h // step
                lut = _F16_TO_LINEAR_U8
                out_px = bytearray(nw * nh * 4)
                di = 0
                for y in range(nh):
                    row_base = y * step * w * 4
                    for x in range(nw):
                        s_base = row_base + x * step * 4
                        out_px[di] = lut[words[s_base]]
                        out_px[di + 1] = lut[words[s_base + 1]]
                        out_px[di + 2] = lut[words[s_base + 2]]
                        out_px[di + 3] = lut[words[s_base + 3]]
                        di += 4
                rgba, w, h = downsample_box_rgba(bytes(out_px), nw, nh, MAX_PNG_DIM)
            else:
                lut = _F16_TO_LINEAR_U8
                linear_rgba = bytes(lut[v] for v in words)
                rgba, w, h = downsample_box_rgba(linear_rgba, w, h, MAX_PNG_DIM)
            return (rgba if as_linear else _apply_srgb_rgb_inplace(bytearray(rgba))), w, h

        if fmt == "TSF_R16F":
            require(len(raw_px) >= pixels * 2, "short_r16f")
            del raw_px[pixels * 2 :]
            if comp == "TSCF_UEDELTA":
                restore_uedelta_16bit_swar(raw_px, w, h, 1)
            elif comp != "TSCF_None":
                raise Unsupported(f"unsupported_r16f_comp:{comp}")
            words = memoryview(raw_px).cast("H")
            lut = _F16_TO_LINEAR_U8
            g_bytes = bytes(lut[v] for v in words)
            out_px = bytearray(pixels * 4)
            mv = memoryview(out_px)
            mv[0::4] = g_bytes
            mv[1::4] = g_bytes
            mv[2::4] = g_bytes
            mv[3::4] = b"\xff" * pixels
            rgba, w, h = downsample_box_rgba(bytes(out_px), w, h, MAX_PNG_DIM)
            return (rgba if as_linear else _apply_srgb_rgb_inplace(bytearray(rgba))), w, h

        raise Unsupported(f"unsupported_pixel_format:{fmt}")


def decode_compressed_image_fallback(data: bytes, w: int, h: int) -> tuple[bytes, int, int]:
    """Fallback PNG/JPEG decoder using PIL or macOS sips when foreplay-surface-codec is absent."""
    try:
        from PIL import Image  # type: ignore
        import io
        im = Image.open(io.BytesIO(data)).convert("RGBA")
        return im.tobytes(), im.width, im.height
    except ImportError:
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "in.img"
            dst = Path(td) / "out.tiff"
            src.write_bytes(data)
            subprocess.run(["/usr/bin/sips", "-s", "format", "tiff", str(src), "--out", str(dst)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            raw = dst.read_bytes()
            # Minimal uncompressed RGBA/RGB TIFF reader fallback via PIL-less Python
            raise Unsupported("png_jpeg_fallback_requires_codec_or_pil")


def find_ucb_payload(data: bytes, tail: bytes, max_limit: int = MAX_UCB_LIMIT) -> bytes:
    """Locate the UCB payload whose BLAKE3 prefix appears in `tail`."""
    at = 0
    while (at := data.find(UCB, at)) != -1:
        if at + 64 <= len(data):
            size = struct.unpack_from(">Q", data, at + 24)[0]
            if 64 <= size <= max_limit and at + size <= len(data) and data[at + 32 : at + 52] in tail:
                return data[at : at + size]
        at += 4
    raise Unsupported("missing_bulk")


# ---------------------------------------------------------------------------
# Direct UE 5.9 Package Reader & Indexer (Read-Only)
# ---------------------------------------------------------------------------

@dataclass
class LoadedPkg:
    pkg_name: str
    path: Path
    rel_path: str
    sha256_hex: str
    raw: bytes
    pkg: dict
    header_bytes: bytes
    imports: list[tuple[str, str, int, str]]
    primary_class: str


class PackageStore:
    """Read-only on-demand loader for HyperMultiplayerSurvivalT + Engine/Content assets."""

    def __init__(self, ue_root: Path, engine_content: Path | None) -> None:
        self.ue_root = ue_root.resolve()
        self.content_root = self.ue_root / "Content"
        require(self.content_root.is_dir(), f"missing_content_dir:{self.content_root}")
        self.engine_content = engine_content.resolve() if (engine_content and engine_content.is_dir()) else None

        self.pkg_paths: dict[str, Path] = {}
        for ext in ("*.uasset", "*.umap"):
            for p in sorted(self.content_root.rglob(ext)):
                if p.is_symlink() or ".fab-staging" in p.parts:
                    continue
                rel_no_ext = p.relative_to(self.content_root).with_suffix("").as_posix()
                self.pkg_paths[("/game/" + rel_no_ext).casefold()] = p

        self.engine_paths: dict[str, Path] = {}
        if self.engine_content is not None:
            for sub in ("BasicShapes", "EngineMaterials", "MapTemplates"):
                d = self.engine_content / sub
                if d.is_dir():
                    for p in sorted(d.rglob("*.uasset")):
                        if not p.is_symlink():
                            rel_no_ext = p.relative_to(self.engine_content).with_suffix("").as_posix()
                            self.engine_paths[("/engine/" + rel_no_ext).casefold()] = p

        self._cache: dict[str, LoadedPkg] = {}
        self._decoded_cache: dict[Path, dict] = {}

    def resolve_path(self, pkg_name: str) -> Path | None:
        k = pkg_name.casefold()
        if k in self.pkg_paths:
            return self.pkg_paths[k]
        return self.engine_paths.get(k)

    def load(self, pkg_name: str) -> LoadedPkg:
        k = pkg_name.casefold()
        if k in self._cache:
            return self._cache[k]
        p = self.resolve_path(k)
        require(p is not None and p.is_file(), f"missing_package:{pkg_name}")
        lp = self.load_from_file(p, k)
        self._cache[k] = lp
        return lp

    def load_from_file(self, p: Path, pkg_name: str = "") -> LoadedPkg:
        raw = p.read_bytes()
        st, pkg = read_package(p, len(raw))
        require(st == "tables_verified" and pkg is not None, f"bad_package_tables:{p}:{st}")
        pkg["file_size"] = len(raw)
        s = pkg["summary"]
        io, ic, eo = s["import_offset"], s["import_count"], s["export_offset"]
        imps: list[tuple[str, str, int, str]] = []
        if ic:
            stride = (eo - io) // ic
            names = pkg["names"]
            for idx in range(ic):
                cp_i, _, cn_i, cn_n, outer, on_i, on_n = struct.unpack_from("<7i", raw, io + idx * stride)
                cname = names[cn_i] if cn_n == 0 else f"{names[cn_i]}_{cn_n - 1}"
                oname = names[on_i] if on_n == 0 else f"{names[on_i]}_{on_n - 1}"
                imps.append((names[cp_i], cname, outer, oname))
        if p.is_relative_to(self.ue_root):
            rel = p.relative_to(self.ue_root).as_posix()
            if not pkg_name:
                pkg_name = ("/game/" + p.relative_to(self.content_root).with_suffix("").as_posix()).casefold()
        elif self.engine_content and p.is_relative_to(self.engine_content):
            rel = "Engine/Content/" + p.relative_to(self.engine_content).as_posix()
        else:
            rel = p.name
        return LoadedPkg(
            pkg_name=pkg_name,
            path=p,
            rel_path=rel,
            sha256_hex=hashlib.sha256(raw).hexdigest(),
            raw=raw,
            pkg=pkg,
            header_bytes=raw[: s["header_bytes"]],
            imports=imps,
            primary_class=pkg["primary_class"],
        )

    def decode_objects(self, p: Path) -> tuple[LoadedPkg, dict]:
        """Decode tagged properties of all objects in a map or external actor package."""
        if p.is_relative_to(self.ue_root):
            rel = p.relative_to(self.ue_root)
            pk = ("/game/" + p.relative_to(self.content_root).with_suffix("").as_posix()).casefold()
        else:
            rel = Path(p.name)
            pk = ""
        lp = self._cache.get(pk) if pk else None
        if lp is None:
            lp = self.load_from_file(p, pk)
            if pk:
                self._cache[pk] = lp
        if p not in self._decoded_cache:
            from ue_city_properties import decode as ucp_decode
            row = ucp_decode(p, rel)
            require(row.get("status") == "tables_verified", f"bad_decode:{rel}:{row.get('status')}")
            self._decoded_cache[p] = row
        return lp, self._decoded_cache[p]


def ipack(imps: list[tuple[str, str, int, str]], index: object) -> str:
    if type(index) is not int or index >= 0 or -index > len(imps):
        return ""
    seen: set[int] = set()
    cur = index
    while cur < 0:
        if cur in seen or -cur > len(imps):
            return ""
        seen.add(cur)
        _, kind, cur, name = imps[-cur - 1]
        if kind == "Package":
            return name.casefold()
    return ""


def iref(row: dict, imps: list[tuple[str, str, int, str]], index: object) -> str:
    if type(index) is not int or not index:
        return ""
    if index < 0:
        return imps[-index - 1][3] if -index <= len(imps) else ""
    objs = row["objects"]
    return objs[index - 1]["name"] if index <= len(objs) else ""


# ---------------------------------------------------------------------------
# Blueprint SCS / CDO / Inheritance Resolver
# ---------------------------------------------------------------------------

class MstBlueprints:
    """Resolves SCS_Node, InheritableComponentHandler, and CDO mesh/light fields."""

    def __init__(self, store: PackageStore) -> None:
        self.store = store
        self.types: dict[str, tuple[str, list, dict, dict, str] | None] = {}
        self.resolved: dict[str, tuple[dict, dict, dict]] = {}
        self.visited_pkgs: set[str] = set()

    def ensure_blueprint(self, pkg_name: str) -> None:
        q = [pkg_name.casefold()]
        while q:
            pk = q.pop()
            if not pk or pk in self.visited_pkgs or not pk.startswith("/game/"):
                continue
            self.visited_pkgs.add(pk)
            if self.store.resolve_path(pk) is None:
                continue
            lp = self.store.load(pk)
            if lp.primary_class not in ("Blueprint", "BlueprintGeneratedClass"):
                continue
            _, row = self.store.decode_objects(lp.path)
            nodes = row["objects"]
            bp = next((attrs(n) for n in nodes if n["class"] == "Blueprint"), None)
            if not bp or not bp.get("GeneratedClass"):
                continue
            name = iref(row, lp.imports, bp["GeneratedClass"])
            if not name.endswith("_C"):
                continue
            parent_idx = bp.get("ParentClass", 0)
            parent = iref(row, lp.imports, parent_idx)
            parent_pkg = ipack(lp.imports, parent_idx)
            if parent_pkg.startswith("/game/"):
                q.append(parent_pkg)

            def extract_fields(p: dict) -> dict:
                out = {k: simple(v) for k, v in p.items() if k in BLUEPRINT_FIELDS}
                for key in ("StaticMesh", "SkeletalMesh", "SkinnedAsset", "SkeletalMeshAsset", "ChildActorClass"):
                    if key in p and isinstance(p[key], int) and p[key] < 0:
                        out[key] = ipack(lp.imports, p[key])
                        out[key + "_name"] = iref(row, lp.imports, p[key])
                if "OverrideMaterials" in p and isinstance(p["OverrideMaterials"], list):
                    out["OverrideMaterials"] = [
                        ipack(lp.imports, v) if isinstance(v, int) and v < 0 else "" for v in p["OverrideMaterials"]
                    ]
                return out

            components = []

            def register(desc: dict, override: bool) -> None:
                i = desc.get("ComponentTemplate", 0)
                if type(i) is not int or i <= 0 or i > len(nodes):
                    return
                node = nodes[i - 1]
                if not node["class"].endswith("Component"):
                    return
                if override:
                    ident = desc.get("ComponentKey", {})
                    var = ident.get("SCSVariableName")
                    guid = ident.get("AssociatedGuid")
                    owner = iref(row, lp.imports, ident.get("OwnerClass", 0))
                else:
                    var = desc.get("InternalVariableName")
                    guid = desc.get("VariableGuid")
                    owner = name
                if not var or not guid:
                    return
                flds = extract_fields(attrs(node))
                components.append((var, guid, owner, node["class"], flds, override))
                if flds.get("ChildActorClass", "").startswith("/game/"):
                    q.append(flds["ChildActorClass"])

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
                for k in MST_CDO_MESH_FIELDS:
                    v = cp.get(k)
                    if isinstance(v, int) and v < 0:
                        mpk = ipack(lp.imports, v)
                        if mpk:
                            cdo_props["CdoStaticMesh"] = mpk
                            break
                for n in nodes:
                    if n["outer"] == cdo["id"] and n["class"].endswith("Component"):
                        cdo_subs[n["name"]] = (n["class"], extract_fields(attrs(n)))

            self.types[name] = (parent, components, cdo_subs, cdo_props, pk)

    def resolve(self, name: str, stack: tuple[str, ...] = ()) -> tuple[dict, dict, dict]:
        if name in self.resolved:
            return self.resolved[name]
        if name in stack or len(stack) >= 64:
            return {}, {}, {}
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
                    continue
                merged = {**prior[3], **vals}
                if "BodyInstance" in vals and isinstance(prior[3].get("BodyInstance"), dict) and isinstance(vals["BodyInstance"], dict):
                    merged["BodyInstance"] = {**prior[3]["BodyInstance"], **vals["BodyInstance"]}
                vals = merged
            scs[var] = (guid, owner, kind, vals)
        subs = {k: (cls, vals.copy()) for k, (cls, vals) in p_subs.items()}
        for sub_name, (sub_cls, sub_vals) in local_cdo_subs.items():
            if sub_name in subs and subs[sub_name][0] == sub_cls:
                subs[sub_name] = (sub_cls, {**subs[sub_name][1], **sub_vals})
            else:
                subs[sub_name] = (sub_cls, sub_vals)
        props = {**p_props, **local_cdo_props}
        self.resolved[name] = (scs, subs, props)
        return scs, subs, props

    def bind(self, actor: dict, parts: list[dict]) -> tuple[dict[int, dict], dict]:
        scs, subs, cdo_props = self.resolve(actor["class"])
        if not scs and not subs:
            return {}, cdo_props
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
                    continue
            sub = subs.get(c["name"])
            if sub and c["class"] == sub[0]:
                result[c["id"]] = sub[1]
        return result, cdo_props


# ---------------------------------------------------------------------------
# StaticMesh Cooking (`FPUE5MSH` with exact deduplication & >10M safety)
# ---------------------------------------------------------------------------

def _count_u(c: Reader, cap: int = 200_000_000) -> int:
    n = c.i()
    require(0 <= n <= cap, f"mesh_array_count:{n}")
    return n


def _name_channel_u(c: Reader) -> list[str]:
    size = _count_u(c)
    if not size:
        return []
    save = c.pos
    n = _count_u(c)
    if n > size or (c.remaining() >= 4 and abs(struct.unpack_from("<i", c.data, c.pos)[0]) > 65536):
        c.pos = save
        return [c.string() for _ in range(size)]
    require(n > 0, "empty_slot_dictionary")
    names = [c.string() for _ in range(n)]
    if n == size:
        return names
    if n == 1:
        return names * size
    kind = c.byte()
    require(kind < 3, "slot_index_size")
    ix = c.unpack(str(size) + "BHI"[kind])
    require(all(i < n for i in ix), "slot_index")
    return [names[i] for i in ix]


def _attributes_u(c: Reader) -> tuple[int, int, dict]:
    n = _count_u(c)
    bits = c.sub(((n + 31) // 32) * 4)
    holes = _count_u(c, n)
    require(n - holes == sum(b.bit_count() for b in bits.data[bits.pos : bits.stop]), "sparse_bits")
    require(_count_u(c) == n, "element_count")
    out_attrs = {}
    for _ in range(_count_u(c, 256)):
        label = c.string().rstrip()
        kind = c.i()
        extent = _count_u(c, 256)
        require(kind in range(7) and extent > 0 and label not in out_attrs, "attribute_type")
        require(_count_u(c) == n, "attribute_count")
        channels = []
        for _ in range(_count_u(c, 64)):
            require(_count_u(c, 256) == extent, "attribute_extent")
            if kind == 6:
                items = _name_channel_u(c)
                require(len(items) == n * extent, "name_count")
                channels.append(items)
            else:
                width = SIZES[kind]
                require(c.i() == width, "attribute_stride")
                length = _count_u(c, 200_000_000)
                require(length == n * extent, "attribute_length")
                start = c.take(length * width)
                channels.append(memoryview(c.data)[start : start + length * width])
        if kind == 6:
            c.string()
        else:
            c.take(max(4, SIZES[kind]))
        c.take(4)
        out_attrs[label] = (kind, extent, channels)
    return n, holes, out_attrs


def parse_mesh_description(raw: bytes) -> dict:
    c = Reader(raw)
    elements = {}
    for _ in range(_count_u(c, 64)):
        key = c.string().rstrip()
        require(key not in elements, "duplicate_element")
        elements[key] = [_attributes_u(c) for _ in range(_count_u(c, 64))]
    require(not any(memoryview(raw)[c.pos :]), "mesh_tail")
    return elements


def get_mesh_attr(elements: dict, owner: str, key: str, kind: int, extent: int = 1, optional: bool = False, allow_holes: bool = False):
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


def cook_static_mesh_bytes(
    lp: LoadedPkg,
    bulk_decoder: BulkDecoder,
    mat_pkg_to_id: dict[str, int],
) -> tuple[bytes, int, int, bool, list[int], list[str]]:
    """Cook one StaticMesh `.uasset` into validated `FPUE5MSH` bytes."""
    raw = lp.raw
    d = SurfaceDecoder(lp.pkg)
    h = lp.header_bytes
    d.header(h)
    idx = next((j for j, e in enumerate(lp.pkg["exports"], 1) if object_class(lp.pkg, e[0]) == "StaticMesh"), 0)
    require(idx > 0, f"missing_static_mesh_export:{lp.pkg_name}")
    start, a, b, _ = export_range(h, d, idx)
    props = values({"properties": properties(d, Reader(raw, start + a, start + b), point_data=True)})

    models = props.get("SourceModels", [])
    require(models, f"no_lod:{lp.pkg_name}")
    bulk_idx = values(models[0]).get("StaticMeshDescriptionBulkData")
    require(
        type(bulk_idx) is int
        and 0 < bulk_idx <= len(lp.pkg["exports"])
        and object_class(lp.pkg, lp.pkg["exports"][bulk_idx - 1][0]) == "StaticMeshDescriptionBulkData",
        f"no_lod_bulk:{lp.pkg_name}",
    )
    bs, ba, bb, bl = export_range(h, d, bulk_idx)
    tail_slice = raw[bs + ba : bs + bl] if d.version < 1010 else raw[bs + bb : bs + bl]
    blk = find_ucb_payload(raw, tail_slice, max_limit=MAX_UCB_LIMIT)
    unpacked = bulk_decoder.unpack_ucb(blk)

    slots: list[tuple[int, str, set[str]]] = []
    for mat in props.get("StaticMaterials", []):
        m = values(mat)
        names = {m[k].casefold() for k in ("ImportedMaterialSlotName", "MaterialSlotName") if k in m}
        mpkg = ipack(lp.imports, m.get("MaterialInterface"))
        mid = mat_pkg_to_id.get(mpkg, 0) if mpkg else 0
        slots.append((mid, mpkg, names))

    scale = next((t.get("value") for t in nested(models[0]) if t["name"] == "BuildScale3D" and "value" in t), [1.0, 1.0, 1.0])
    require(len(scale) == 3 and all(math.isfinite(x) and abs(x) > 1e-7 for x in scale), "build_scale")
    sx, sy, sz = float(scale[0]), float(scale[1]), float(scale[2])

    mesh = parse_mesh_description(unpacked)
    points = get_mesh_attr(mesh, "Vertices", "Position", 1)
    refs = get_mesh_attr(mesh, "VertexInstances", "VertexIndex", 4).cast("i")
    normals = get_mesh_attr(mesh, "VertexInstances", "Normal", 1)
    uv = get_mesh_attr(mesh, "VertexInstances", "TextureCoordinate", 2, optional=True)
    tris = get_mesh_attr(mesh, "Triangles", "VertexInstanceIndex", 4, 3).cast("i")
    groups = get_mesh_attr(mesh, "Triangles", "PolygonGroupIndex", 4).cast("i")
    pg_names = get_mesh_attr(mesh, "PolygonGroups", "ImportedMaterialSlotName", 6, allow_holes=True)

    num_pts = len(points) // 12
    num_vis = len(refs)
    num_tris = len(groups)
    require(num_vis > 0 and num_tris > 0 and len(tris) == 3 * num_tris, "empty_mesh")

    # Map polygon groups to material slots
    group_to_slot: list[int] = []
    for pg_name in pg_names:
        lname = pg_name.casefold()
        slot_idx = next((j for j, (_, _, labels) in enumerate(slots) if lname in labels), len(group_to_slot))
        group_to_slot.append(slot_idx)

    # Assemble vertices & triangle sections (deduplicating huge meshes to stay <= 10M verts)
    if num_vis <= DEDUP_THRESHOLD_REFS:
        vertices = bytearray(num_vis * VERTEX.size)
        for vi, point in enumerate(refs):
            require(0 <= point < num_pts, "point_reference")
            p = struct.unpack_from("<3f", points, point * 12)
            normal = struct.unpack_from("<3f", normals, vi * 12)
            tex = struct.unpack_from("<2f", uv, vi * 8) if uv else (0.0, 0.0)
            vals = (p[0] * sx, p[1] * sy, p[2] * sz, normal[0] / sx, normal[1] / sy, normal[2] / sz, tex[0], tex[1])
            require(all(map(math.isfinite, vals)), "nonfinite_vertex")
            VERTEX.pack_into(vertices, vi * 32, *vals)
        parts: dict[int, bytearray] = {}
        for j, group in enumerate(groups):
            require(0 <= group < len(pg_names), "group_reference")
            slot_idx = group_to_slot[group]
            tri = tris[j * 3 : j * 3 + 3]
            require(min(tri) >= 0 and max(tri) < num_vis, "triangle_index")
            parts.setdefault(slot_idx, bytearray()).extend(tri.cast("B"))
        nv = num_vis
        tri_count = num_tris
    else:
        # Exact deduplication by (point_idx, normal_bytes, uv_bytes)
        seen: dict[tuple[int, bytes, bytes], int] = {}
        vertices = bytearray()
        parts_ix: dict[int, array.array] = {}
        vi_to_new: list[int] = [-1] * num_vis
        uv_bytes_view = memoryview(uv) if uv else None
        norm_view = memoryview(normals)
        pt_view = memoryview(points)

        for j in range(num_tris):
            group = groups[j]
            require(0 <= group < len(pg_names), "group_reference")
            slot_idx = group_to_slot[group]
            arr = parts_ix.get(slot_idx)
            if arr is None:
                arr = array.array("I")
                parts_ix[slot_idx] = arr
            base_t = j * 3
            for k_off in range(3):
                vi = tris[base_t + k_off]
                require(0 <= vi < num_vis, "triangle_index")
                nv_idx = vi_to_new[vi]
                if nv_idx < 0:
                    point = refs[vi]
                    require(0 <= point < num_pts, "point_reference")
                    nb = bytes(norm_view[vi * 12 : vi * 12 + 12])
                    ub = bytes(uv_bytes_view[vi * 8 : vi * 8 + 8]) if uv_bytes_view is not None else b""
                    dkey = (point, nb, ub)
                    nv_idx = seen.get(dkey)
                    if nv_idx is None:
                        nv_idx = len(seen)
                        seen[dkey] = nv_idx
                        p = struct.unpack_from("<3f", pt_view, point * 12)
                        n_u = struct.unpack_from("<3f", nb)
                        tex = struct.unpack_from("<2f", ub) if ub else (0.0, 0.0)
                        vals = (p[0] * sx, p[1] * sy, p[2] * sz, n_u[0] / sx, n_u[1] / sy, n_u[2] / sz, tex[0], tex[1])
                        require(all(map(math.isfinite, vals)), "nonfinite_vertex")
                        vertices.extend(VERTEX.pack(*vals))
                    vi_to_new[vi] = nv_idx
                arr.append(nv_idx)

        nv = len(seen)
        total_ix = sum(len(a) for a in parts_ix.values())
        # If still > MAX_FPM_VERTS or MAX_FPM_INDICES (e.g. dense Nanite foliage/caves),
        # apply minimal spatial vertex clustering for both validate_mesh and Foreplay 2M/12M bounds.
        if nv > MAX_FPM_VERTS or total_ix > MAX_FPM_INDICES:
            eps = 0.25
            while nv > MAX_FPM_VERTS or total_ix > MAX_FPM_INDICES:
                vertices, parts_ix, nv = _cluster_mesh_vertices(vertices, parts_ix, eps)
                total_ix = sum(len(a) for a in parts_ix.values())
                eps *= 1.5
                require(eps <= 64.0, f"failed_vertex_cap:{lp.pkg_name}:{nv}:{total_ix}")

        parts = {s_idx: bytearray(arr.tobytes()) for s_idx, arr in parts_ix.items() if len(arr) > 0}
        tri_count = sum(len(b_arr) // 12 for b_arr in parts.values())

    require(0 < nv <= MAX_FPM_VERTS and 0 < tri_count * 3 <= MAX_FPM_INDICES and len(parts) > 0, f"fpm_limits:{nv}:{tri_count}")
    out = bytearray(struct.pack("<8sIII", b"FPUE5MSH", nv, tri_count * 3, len(parts)))
    for slot_idx, idx_bytes in sorted(parts.items()):
        target = slots[slot_idx][0] if slot_idx < len(slots) else 0
        out.extend(struct.pack("<III", slot_idx, target, len(idx_bytes) // 4))
    out.extend(vertices)
    for _, idx_bytes in sorted(parts.items()):
        out.extend(idx_bytes)

    mat_ids = [s[0] for s in slots]
    mat_pkgs = [s[1] for s in slots]
    return bytes(out), tri_count, nv, uv is not None, mat_ids, mat_pkgs


def _cluster_mesh_vertices(
    vertices: bytearray,
    parts_ix: dict[int, array.array],
    eps_cm: float,
) -> tuple[bytearray, dict[int, array.array], int]:
    """Spatial-grid vertex clustering for ultra-dense >10M vertex Nanite meshes."""
    inv = 1.0 / eps_cm
    v_mv = memoryview(vertices)
    grid_map: dict[tuple[int, int, int], int] = {}
    old_to_new: list[int] = [-1] * (len(vertices) // 32)
    new_verts = bytearray()

    for s_idx, arr in parts_ix.items():
        for i in arr:
            if old_to_new[i] >= 0:
                continue
            px, py, pz = struct.unpack_from("<3f", v_mv, i * 32)
            cell = (round(px * inv), round(py * inv), round(pz * inv))
            ni = grid_map.get(cell)
            if ni is None:
                ni = len(grid_map)
                grid_map[cell] = ni
                new_verts.extend(v_mv[i * 32 : (i + 1) * 32])
            old_to_new[i] = ni

    new_parts: dict[int, array.array] = {}
    for s_idx, arr in parts_ix.items():
        out_arr = array.array("I")
        for k in range(0, len(arr), 3):
            a = old_to_new[arr[k]]
            b = old_to_new[arr[k + 1]]
            c = old_to_new[arr[k + 2]]
            if a != b and b != c and a != c:
                out_arr.extend((a, b, c))
        if out_arr:
            new_parts[s_idx] = out_arr
    return new_verts, new_parts, len(grid_map)


# ---------------------------------------------------------------------------
# Material & Texture2D Resolution
# ---------------------------------------------------------------------------

def parse_material_graph(
    lp: LoadedPkg,
    store: PackageStore,
    primary_class: str,
) -> tuple[dict, dict, dict[int, dict]]:
    """Parse Material/MaterialFunction properties and expression nodes."""
    raw = lp.raw
    d = PbrDecoder(lp.pkg)
    h = lp.header_bytes
    d.header(h)

    main_props: dict = {}
    ed_props: dict = {}
    nodes: dict[int, dict] = {}
    reroute_decl: dict[int, int] = {}

    for j, exp in enumerate(lp.pkg["exports"], 1):
        ec = object_class(lp.pkg, exp[0])
        es, ea, eb, _ = export_range(h, d, j)
        ep = values({"properties": properties(d, Reader(raw, es + ea, es + eb), point_data=False)})
        if ec == primary_class:
            main_props = ep
        elif ec == "MaterialEditorOnlyData":
            ed_props = ep
        elif ec.startswith("MaterialExpression") and ec != "MaterialExpressionComment":
            tex_pkg = ipack(lp.imports, ep.get("Texture"))
            mf_pkg = ipack(lp.imports, ep.get("MaterialFunction"))
            port_sockets: dict[str, list[tuple[int, int, int]]] = defaultdict(list)
            all_inputs: list[tuple[int, int, int]] = []
            if ec == "MaterialExpressionSetMaterialAttributes":
                types = ep.get("AttributeSetTypes", [])
                inps = ep.get("Inputs", [])
                if inps:
                    s0 = collect_sockets(inps[0])
                    if s0:
                        port_sockets["MaterialAttributes"].extend(s0)
                        all_inputs.extend(s0)
                for guid, inp in zip(types, inps[1:]):
                    pname = ATTRIBUTE_GUID_TO_NAME.get(guid, "aux")
                    ss = collect_sockets(inp)
                    if ss:
                        port_sockets[pname].extend(ss)
                        all_inputs.extend(ss)
            else:
                for k, v in ep.items():
                    if k in ("Outputs", "AttributeGetTypes", "AttributeSetTypes"):
                        continue
                    ss = collect_sockets(v)
                    if ss:
                        port_sockets[k].extend(ss)
                        all_inputs.extend(ss)

            if ec == "MaterialExpressionNamedRerouteUsage":
                decl = ep.get("Declaration")
                if type(decl) is int and decl > 0:
                    reroute_decl[j] = decl

            nodes[j] = {
                "class": ec,
                "props": ep,
                "port_sockets": dict(port_sockets),
                "inputs": all_inputs,
                "tex_pkg": tex_pkg if (tex_pkg and store.resolve_path(tex_pkg) is not None) else "",
                "mf_pkg": mf_pkg if (mf_pkg and store.resolve_path(mf_pkg) is not None) else "",
            }

    for usage_id, decl_id in reroute_decl.items():
        if usage_id in nodes and decl_id in nodes:
            nodes[usage_id]["inputs"].append((decl_id, 0, 0))
            nodes[usage_id]["port_sockets"].setdefault("Declaration", []).append((decl_id, 0, 0))

    return main_props, ed_props, nodes


def resolve_referenced_materials(
    store: PackageStore,
    root_mat_pkgs: set[str],
    mat_pkg_to_id: dict[str, int],
) -> tuple[dict[str, dict], dict[str, set[str]]]:
    """Resolve all referenced Materials, MaterialInstanceConstants, and their PBR Textures."""
    mfs: dict[str, dict[int, dict]] = {}
    mats: dict[str, tuple[dict, dict, dict[int, dict]]] = {}
    mics: dict[str, dict] = {}
    tex_classes: dict[str, str] = {}

    q = sorted(pk for pk in root_mat_pkgs if pk and store.resolve_path(pk) is not None)
    seen: set[str] = set()

    while q:
        pk = q.pop(0)
        if pk in seen:
            continue
        seen.add(pk)
        if store.resolve_path(pk) is None:
            continue
        lp = store.load(pk)
        pcls = lp.primary_class
        if pcls == "MaterialInstanceConstant":
            d = PbrDecoder(lp.pkg)
            h = lp.header_bytes
            d.header(h)
            idx = next((j for j, e in enumerate(lp.pkg["exports"], 1) if object_class(lp.pkg, e[0]) == pcls), 0)
            require(idx > 0, f"missing_mic_export:{pk}")
            start, a, b, _ = export_range(h, d, idx)
            props = values({"properties": properties(d, Reader(lp.raw, start + a, start + b), point_data=False)})
            parent_pkg = ipack(lp.imports, props.get("Parent"))
            if parent_pkg and parent_pkg not in seen and store.resolve_path(parent_pkg) is not None:
                q.append(parent_pkg)

            tex_params: dict[str, str] = {}
            vec_params: dict[str, list[float]] = {}
            scl_params: dict[str, float] = {}
            for entry in props.get("TextureParameterValues", []):
                ev = values(entry)
                pname = values(ev.get("ParameterInfo", {})).get("Name", "")
                tpk = ipack(lp.imports, ev.get("ParameterValue"))
                if pname and tpk and store.resolve_path(tpk) is not None:
                    tlp = store.load(tpk)
                    tex_classes[tpk] = tlp.primary_class
                    if tlp.primary_class == "Texture2D":
                        tex_params[pname] = tpk
            for entry in props.get("VectorParameterValues", []):
                ev = values(entry)
                pname = values(ev.get("ParameterInfo", {})).get("Name", "")
                rgba = extract_rgba(ev.get("ParameterValue"))
                if pname and rgba is not None:
                    vec_params[pname] = rgba
            for entry in props.get("ScalarParameterValues", []):
                ev = values(entry)
                pname = values(ev.get("ParameterInfo", {})).get("Name", "")
                val = ev.get("ParameterValue")
                if pname and isinstance(val, (int, float)) and math.isfinite(val):
                    scl_params[pname] = float(val)

            bpo = values(props.get("BasePropertyOverrides", {})) if "BasePropertyOverrides" in props else {}
            mics[pk] = {
                "parent": parent_pkg,
                "tex_params": tex_params,
                "vec_params": vec_params,
                "scl_params": scl_params,
                "blend_mode": bpo.get("BlendMode") if bpo.get("bOverride_BlendMode") else None,
                "shading_model": bpo.get("ShadingModel") if bpo.get("bOverride_ShadingModel") else None,
                "two_sided": bpo.get("TwoSided") if bpo.get("bOverride_TwoSided") else None,
            }
        elif pcls in ("Material", "MaterialFunction", "MaterialFunctionInstance"):
            target_cls = "MaterialFunction" if pcls == "MaterialFunctionInstance" else pcls
            if pcls == "MaterialFunctionInstance":
                d = PbrDecoder(lp.pkg)
                h = lp.header_bytes
                d.header(h)
                idx = next((j for j, e in enumerate(lp.pkg["exports"], 1) if object_class(lp.pkg, e[0]) == pcls), 0)
                if idx:
                    start, a, b, _ = export_range(h, d, idx)
                    props = values({"properties": properties(d, Reader(lp.raw, start + a, start + b), point_data=False)})
                    ppk = ipack(lp.imports, props.get("Parent"))
                    if ppk and ppk not in seen and store.resolve_path(ppk) is not None:
                        q.append(ppk)
                mfs[pk] = {}
                continue

            main_props, ed_props, nodes = parse_material_graph(lp, store, target_cls)
            for node in nodes.values():
                if node["tex_pkg"]:
                    tlp = store.load(node["tex_pkg"])
                    tex_classes[node["tex_pkg"]] = tlp.primary_class
                    if tlp.primary_class != "Texture2D":
                        node["tex_pkg"] = ""
                if node["mf_pkg"] and node["mf_pkg"] not in seen:
                    q.append(node["mf_pkg"])
            if pcls == "MaterialFunction":
                mfs[pk] = nodes
            else:
                mats[pk] = (main_props, ed_props, nodes)

    def collect_graph_port(
        root_mat_pkg: str,
        port_name: str,
        eff_tex_params: dict[str, tuple[str, str]],
    ) -> tuple[list[tuple[str, str, str, int]], list[tuple[int, dict, int, int]]]:
        if root_mat_pkg not in mats:
            return [], []
        main_props, ed_props, nodes = mats[root_mat_pkg]
        use_attrs = bool(main_props.get("bUseMaterialAttributes"))
        root_source = ed_props if ed_props else main_props
        queue: list[tuple[str, str, int, int, int, int, bool]] = []
        if not use_attrs:
            for s in collect_sockets(root_source.get(port_name)):
                queue.append(("mat", root_mat_pkg, s[0], s[1], s[2], 1, False))
        else:
            for s in collect_sockets(root_source.get("MaterialAttributes")):
                queue.append(("mat", root_mat_pkg, s[0], s[1], s[2], 1, True))

        tex_hits: list[tuple[str, str, str, int]] = []
        const_hits: list[tuple[int, dict, int, int]] = []
        visited: set[tuple[str, str, int, bool]] = set()

        while queue:
            scope, owner_pkg, nid, out_idx, mask_bits, depth, ma_mode = queue.pop(0)
            vkey = (scope, owner_pkg, nid, ma_mode)
            if vkey in visited:
                continue
            visited.add(vkey)

            table = nodes if scope == "mat" else mfs.get(owner_pkg, {})
            if nid not in table:
                continue
            node = table[nid]
            ec = node["class"]
            ep = node["props"]

            if ec in ("MaterialExpressionMakeMaterialAttributes", "MaterialExpressionSetMaterialAttributes"):
                for ss in node["port_sockets"].get(port_name, []):
                    queue.append((scope, owner_pkg, ss[0], ss[1], ss[2], depth + 1, False))
                if ec == "MaterialExpressionSetMaterialAttributes":
                    for ss in node["port_sockets"].get("MaterialAttributes", []):
                        queue.append((scope, owner_pkg, ss[0], ss[1], ss[2], depth + 1, True))
                continue

            if ma_mode:
                if ec == "MaterialExpressionMaterialFunctionCall" and node["mf_pkg"] in mfs:
                    for fid_node, fnode in mfs[node["mf_pkg"]].items():
                        if fnode["class"] == "MaterialExpressionFunctionOutput":
                            queue.append(("mf", node["mf_pkg"], fid_node, 0, 0, depth + 1, True))
                for nxt_id, nxt_out, nxt_mask in node["inputs"]:
                    queue.append((scope, owner_pkg, nxt_id, nxt_out, nxt_mask, depth + 1, True))
                continue

            if ec in (
                "MaterialExpressionTextureSample",
                "MaterialExpressionTextureSampleParameter2D",
                "MaterialExpressionTextureObject",
                "MaterialExpressionTextureObjectParameter",
                "MaterialExpressionTextureSampleParameterSubUV",
                "MaterialExpressionAntialiasedTextureMask",
            ):
                pname = ep.get("ParameterName", "")
                tpk = node["tex_pkg"]
                if pname and norm_key(pname) in eff_tex_params:
                    tpk = eff_tex_params[norm_key(pname)][1]
                if tpk:
                    tex_hits.append((tpk, pname, ep.get("SamplerType", ""), depth))
                continue

            if ec in (
                "MaterialExpressionVectorParameter",
                "MaterialExpressionScalarParameter",
                "MaterialExpressionConstant",
                "MaterialExpressionConstant2Vector",
                "MaterialExpressionConstant3Vector",
                "MaterialExpressionConstant4Vector",
            ):
                const_hits.append((nid, node, out_idx, mask_bits))

            if ec == "MaterialExpressionMaterialFunctionCall" and node["mf_pkg"] in mfs:
                for fid_node, fnode in mfs[node["mf_pkg"]].items():
                    if fnode["class"] == "MaterialExpressionFunctionOutput":
                        oname = fnode["props"].get("OutputName", "")
                        if not oname or oname == "Result" or norm_key(oname) in (norm_key(port_name), "emissive"):
                            queue.append(("mf", node["mf_pkg"], fid_node, 0, 0, depth + 1, False))

            for nxt_id, nxt_out, nxt_mask in node["inputs"]:
                queue.append((scope, owner_pkg, nxt_id, nxt_out, nxt_mask, depth + 1, False))

        return tex_hits, const_hits

    resolved_mats: dict[str, dict] = {}
    used_textures: dict[str, set[str]] = defaultdict(set)

    for mat_pkg in sorted(mat_pkg_to_id):
        if mat_pkg not in mats and mat_pkg not in mics:
            continue
        chain: list[str] = []
        cur = mat_pkg
        seen_c: set[str] = set()
        while cur and cur not in seen_c and (cur in mats or cur in mics):
            seen_c.add(cur)
            chain.append(cur)
            cur = mics[cur]["parent"] if cur in mics else ""

        root_mat_pkg = next((c for c in reversed(chain) if c in mats), "")
        eff_tex_params: dict[str, tuple[str, str]] = {}
        eff_vec_params: dict[str, tuple[str, list[float]]] = {}
        eff_scl_params: dict[str, tuple[str, float]] = {}

        if root_mat_pkg in mats:
            _, _, rnodes = mats[root_mat_pkg]
            for node in rnodes.values():
                ec = node["class"]
                ep = node["props"]
                pn = ep.get("ParameterName", "")
                if not pn:
                    continue
                nk = norm_key(pn)
                if ec in ("MaterialExpressionTextureSampleParameter2D", "MaterialExpressionTextureObjectParameter", "MaterialExpressionTextureSampleParameterSubUV"):
                    if node["tex_pkg"]:
                        eff_tex_params[nk] = (pn, node["tex_pkg"])
                elif ec == "MaterialExpressionVectorParameter":
                    rgba = extract_rgba(ep.get("DefaultValue"))
                    if rgba is not None:
                        eff_vec_params[nk] = (pn, rgba)
                elif ec == "MaterialExpressionScalarParameter":
                    dv = ep.get("DefaultValue")
                    if isinstance(dv, (int, float)) and math.isfinite(dv):
                        eff_scl_params[nk] = (pn, float(dv))

        blend_mode = mats[root_mat_pkg][0].get("BlendMode", "BLEND_Opaque") if root_mat_pkg in mats else "BLEND_Opaque"
        shading_model = mats[root_mat_pkg][0].get("ShadingModel", "MSM_DefaultLit") if root_mat_pkg in mats else "MSM_DefaultLit"
        two_sided = bool(mats[root_mat_pkg][0].get("TwoSided", False)) if root_mat_pkg in mats else False

        for cid in reversed(chain):
            if cid not in mics:
                continue
            mc = mics[cid]
            for pn, tpk in mc["tex_params"].items():
                eff_tex_params[norm_key(pn)] = (pn, tpk)
            for pn, rgba in mc["vec_params"].items():
                eff_vec_params[norm_key(pn)] = (pn, rgba)
            for pn, val in mc["scl_params"].items():
                eff_scl_params[norm_key(pn)] = (pn, val)
            if mc["blend_mode"] is not None:
                blend_mode = mc["blend_mode"]
            if mc["shading_model"] is not None:
                shading_model = mc["shading_model"]
            if mc["two_sided"] is not None:
                two_sided = bool(mc["two_sided"])

        mat_dir = Path(store.load(mat_pkg).rel_path).parent
        root_dir = Path(store.load(root_mat_pkg).rel_path).parent if root_mat_pkg in mats else mat_dir

        def folder_dist(tpk: str) -> int:
            tp = Path(store.load(tpk).rel_path).parent
            if tp == mat_dir or tp == root_dir:
                return 0
            if tp.parent == mat_dir.parent or tp.parent == root_dir.parent:
                return 1
            return 2

        slot_candidates: dict[str, list[tuple[int, int, int, int, str, str]]] = defaultdict(list)
        for _, (pn, tpk) in eff_tex_params.items():
            cls_hit = classify_tex_param(pn)
            if cls_hit is not None:
                slot, prio = cls_hit
                slot_candidates[slot].append((0, prio, 0, folder_dist(tpk), pn, tpk))

        port_const_hits: dict[str, list[tuple[int, dict, int, int]]] = {}
        for port_name, target_slot in (
            ("BaseColor", "albedo"),
            ("Normal", "normal"),
            ("Roughness", "orm"),
            ("Metallic", "orm"),
            ("AmbientOcclusion", "orm"),
            ("EmissiveColor", "emissive"),
        ):
            thits, chits = collect_graph_port(root_mat_pkg, port_name, eff_tex_params)
            port_const_hits[port_name] = chits
            for tpk, pname, sampler_type, depth in thits:
                stem = Path(store.load(tpk).rel_path).stem
                inferred = classify_tex_stem(stem)
                if sampler_type == "SAMPLERTYPE_Normal":
                    inferred = "normal"
                if target_slot in ("orm", "emissive") and inferred == "albedo":
                    continue
                if target_slot in ("albedo", "emissive") and inferred == "normal":
                    continue
                if target_slot == "albedo" and inferred == "orm" and sampler_type == "SAMPLERTYPE_Masks":
                    continue
                prio = 0 if inferred == target_slot else (1 if (inferred is None or (target_slot == "orm" and sampler_type in ("SAMPLERTYPE_Masks", "SAMPLERTYPE_LinearColor"))) else 2)
                slot_candidates[target_slot].append((1, prio, depth, folder_dist(tpk), pname or port_name, tpk))

        if shading_model == "MSM_Unlit" and not slot_candidates["albedo"] and slot_candidates["emissive"]:
            slot_candidates["albedo"].extend(slot_candidates["emissive"])

        chosen: dict[str, str] = {}
        for slot in ("albedo", "normal", "orm", "emissive"):
            cands = slot_candidates.get(slot, [])
            if not cands:
                continue
            cands.sort(key=lambda x: (x[0], x[1], x[2], x[3], x[4].casefold(), x[5]))
            best_tpk = ""
            for src_rank, _, _, _, _, tpk in cands:
                if slot in ("orm", "emissive") and tpk == chosen.get("albedo") and src_rank == 1:
                    continue
                best_tpk = tpk
                break
            if best_tpk:
                chosen[slot] = best_tpk
                used_textures[best_tpk].add(slot)

        base_color: list[float] | None = None
        for key in (
            "basecolor", "basecolorfactor", "diffusecolor", "albedo", "surfacecolor",
            "tintcolor", "tint", "color", "colour", "bodycolor", "maincolor",
            "metalcolour", "colormultiplier",
        ):
            if key in eff_vec_params:
                base_color = eff_vec_params[key][1]
                break
        if base_color is None and root_mat_pkg in mats:
            for _, node, _, _ in port_const_hits.get("BaseColor", []):
                ec = node["class"]
                ep = node["props"]
                if ec == "MaterialExpressionVectorParameter" and ep.get("ParameterName"):
                    nk = norm_key(ep["ParameterName"])
                    if nk in eff_vec_params:
                        base_color = eff_vec_params[nk][1]
                        break
                elif ec in ("MaterialExpressionConstant3Vector", "MaterialExpressionConstant4Vector"):
                    base_color = extract_rgba(ep.get("Constant"))
                    if base_color is not None:
                        break
                elif ec == "MaterialExpressionConstant" and not chosen.get("albedo"):
                    v = float(ep.get("R", 0.0))
                    base_color = [v, v, v, 1.0]
                    break
        if base_color is None:
            if "albedo" in chosen:
                base_color = [1.0, 1.0, 1.0, 1.0]
            else:
                ed = mats[root_mat_pkg][1] if root_mat_pkg in mats else {}
                bc_inp = ed.get("BaseColor")
                if isinstance(bc_inp, dict) and bc_inp.get("const_val") is not None and not mats[root_mat_pkg][0].get("bUseMaterialAttributes"):
                    base_color = extract_rgba(bc_inp["const_val"])
                if base_color is None:
                    base_color = [0.5, 0.5, 0.5, 1.0]

        def resolve_scalar(names: tuple[str, ...], port: str, default: float) -> float:
            for key in names:
                if key in eff_scl_params:
                    return max(0.0, min(1.0, eff_scl_params[key][1]))
            for _, node, out_idx, mask_bits in port_const_hits.get(port, []):
                ec = node["class"]
                ep = node["props"]
                if ec == "MaterialExpressionScalarParameter" and ep.get("ParameterName"):
                    nk = norm_key(ep["ParameterName"])
                    if nk in eff_scl_params:
                        return max(0.0, min(1.0, eff_scl_params[nk][1]))
                elif ec == "MaterialExpressionVectorParameter" and ep.get("ParameterName"):
                    nk = norm_key(ep["ParameterName"])
                    if nk in eff_vec_params:
                        return max(0.0, min(1.0, pick_scalar_channel(eff_vec_params[nk][1], out_idx, mask_bits)))
                elif ec == "MaterialExpressionConstant":
                    return max(0.0, min(1.0, float(ep.get("R", 0.0))))
            if root_mat_pkg in mats and not mats[root_mat_pkg][0].get("bUseMaterialAttributes"):
                inp = mats[root_mat_pkg][1].get(port)
                if isinstance(inp, dict) and isinstance(inp.get("const_val"), (int, float)):
                    return max(0.0, min(1.0, float(inp["const_val"])))
            return default

        roughness = resolve_scalar(("roughness", "roughnessfactor", "roughnessmin", "baseroughness", "hairroughness", "foamroughness"), "Roughness", 0.5)
        metallic = resolve_scalar(("metallic", "metallicfactor", "metalness"), "Metallic", 0.0)

        emissive_rgba = [0.0, 0.0, 0.0, 1.0]
        for key in ("emissivecolor", "emissivetint", "emissivecolortint", "emissive", "glowcolor"):
            if key in eff_vec_params:
                emissive_rgba = eff_vec_params[key][1]
                break
        else:
            for _, node, _, _ in port_const_hits.get("EmissiveColor", []):
                ec = node["class"]
                ep = node["props"]
                if ec in ("MaterialExpressionConstant3Vector", "MaterialExpressionConstant4Vector"):
                    cv = extract_rgba(ep.get("Constant"))
                    if cv is not None:
                        emissive_rgba = cv
                        break

        emissive_mult = 1.0
        for key in ("emissiveint", "emissiveintensity", "emissive"):
            if key in eff_scl_params:
                emissive_mult = max(0.0, eff_scl_params[key][1])
                break
        emissive_rgb = [round(min(64.0, max(0.0, emissive_rgba[c] * emissive_mult)), 6) for c in range(3)]

        resolved_mats[mat_pkg] = {
            "id": mat_pkg_to_id[mat_pkg],
            "stem": Path(store.load(mat_pkg).rel_path).stem,
            "package": mat_pkg,
            "albedo_pkg": chosen.get("albedo"),
            "normal_pkg": chosen.get("normal"),
            "orm_pkg": chosen.get("orm"),
            "emissive_pkg": chosen.get("emissive"),
            "base_color": [round(x, 6) for x in base_color],
            "roughness": round(roughness, 6),
            "metallic": round(metallic, 6),
            "emissive_color": emissive_rgb,
            "two_sided": bool(two_sided),
            "alpha_masked": blend_mode == "BLEND_Masked",
        }

    return resolved_mats, used_textures


def decode_texture2d_png(lp: LoadedPkg, bulk_decoder: BulkDecoder, as_linear: bool) -> bytes:
    """Decode Texture2D mip-0 (capped <= 1024px) into PNG bytes."""
    raw = lp.raw
    d = SurfaceDecoder(lp.pkg)
    h = lp.header_bytes
    d.header(h)
    idx = next((j for j, e in enumerate(lp.pkg["exports"], 1) if object_class(lp.pkg, e[0]) == "Texture2D"), 0)
    require(idx > 0, f"missing_tex_export:{lp.pkg_name}")
    start, a, b, length = export_range(h, d, idx)
    props = values({"properties": properties(d, Reader(raw, start + a, start + b), point_data=False)})
    src = values(props.get("Source", {}))
    require(src and src.get("NumSlices", 1) == 1, f"unsupported_texture_source:{lp.pkg_name}")
    src_w = int(src["SizeX"])
    src_h = int(src["SizeY"])
    fmt = src.get("Format", "TSF_BGRA8")
    comp = src.get("CompressionFormat", "TSCF_None")
    comp_settings = props.get("CompressionSettings", "TC_Default")
    srgb_flag = props.get("SRGB")
    if comp_settings in LINEAR_COMPRESSION_SETTINGS or srgb_flag is False:
        as_linear = True
    tail = raw[start + (a if d.version < 1010 else b) : start + length]
    blk = find_ucb_payload(raw, tail, max_limit=MAX_UCB_LIMIT)
    rgba, w, cur_h = bulk_decoder.decode_screen_texture(blk, src_w, src_h, fmt, comp, as_linear)
    rgba, out_w, out_h = downsample_box_rgba(rgba, w, cur_h, MAX_PNG_DIM)
    png_bytes = encode_png_rgba(rgba, out_w, out_h)
    verify_png_bytes(png_bytes, MAX_PNG_DIM)
    return png_bytes


# ---------------------------------------------------------------------------
# Landscape Extraction (`landscape_<map>.f32`)
# ---------------------------------------------------------------------------

def extract_landscape_f32(
    lp: LoadedPkg,
    row: dict,
    bulk_decoder: BulkDecoder,
    offset_ue_cm: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> dict | None:
    """Extract UE Landscape HeightmapTextures -> raw little-endian f32 Y-up meter grid."""
    nodes = row["objects"]
    land = next((n for n in nodes if n["class"] == "Landscape"), None)
    if land is None:
        return None
    props = attrs(land)
    tiles_idx = props.get("LandscapeComponents", [])
    if not tiles_idx:
        return None
    rc_idx = props.get("RootComponent", 0)
    rc_props = attrs(nodes[rc_idx - 1]) if type(rc_idx) is int and 0 < rc_idx <= len(nodes) else {}
    pos = rc_props.get("RelativeLocation", [0.0, 0.0, 0.0])
    scl = rc_props.get("RelativeScale3D", [1.0, 1.0, 1.0])
    q = int(props["ComponentSizeQuads"])
    sub = int(props["SubsectionSizeQuads"])
    tiles = [attrs(nodes[i - 1]) for i in tiles_idx]

    lx = min(t.get("SectionBaseX", 0) for t in tiles)
    ly = min(t.get("SectionBaseY", 0) for t in tiles)
    width = max(t.get("SectionBaseX", 0) for t in tiles) + q + 1 - lx
    height = max(t.get("SectionBaseY", 0) for t in tiles) + q + 1 - ly
    offsets = [texel(x, sub, q) for x in range(q + 1)]

    raw = lp.raw
    d = SurfaceDecoder(lp.pkg)
    h = lp.header_bytes
    d.header(h)

    field = array.array("H", [0]) * (width * height)
    valid = bytearray(width * height)
    tex_cache: dict[int, tuple[int, int, bytes]] = {}
    for tile in tiles:
        htid = tile["HeightmapTexture"]
        if htid not in tex_cache:
            hs, ha, hb, hl = export_range(h, d, htid)
            img = values({"properties": properties(d, Reader(raw, hs + ha, hs + hb))})
            w, v = img["ImportedSize"]
            blk = find_ucb_payload(raw, raw[hs + (ha if d.version < 1010 else hb) : hs + hl], max_limit=MAX_UCB_LIMIT)
            unp = bulk_decoder.unpack_ucb(blk)
            info = values(img["Source"])
            require(info["Format"] == "TSF_BGRA8", "landscape_requires_bgra8")
            mip = unp[: 4 * w * v]
            if info.get("CompressionFormat", "TSCF_None") == "TSCF_UEDELTA":
                mip = bgra_delta(mip, w, v)
            tex_cache[htid] = (w, v, mip)
        w, v, layer = tex_cache[htid]
        u0, v0 = tile["HeightmapScaleBias"][2:4]
        ox, oy = round(w * u0), round(v * v0)
        x0, y0 = tile.get("SectionBaseX", 0) - lx, tile.get("SectionBaseY", 0) - ly
        for j, ty in enumerate(offsets):
            base = (ty + oy) * w + ox
            row_idx = (j + y0) * width + x0
            for i, tx in enumerate(offsets):
                slot = row_idx + i
                b_off = (base + tx) * 4
                field[slot] = layer[b_off + 2] * 256 + layer[b_off + 1]
                valid[slot] = 1

    sx, sy = props.get("SectionBase", [0, 0])
    origin_ue = [
        float(pos[0] + (lx - sx) * scl[0] + offset_ue_cm[0]),
        float(pos[1] + (ly - sy) * scl[1] + offset_ue_cm[1]),
        float(pos[2] + offset_ue_cm[2]),
    ]
    origin_fp = ue_to_fp_point(origin_ue)
    y_base = origin_fp[1]
    y_scale = float(scl[2]) * 0.01 / 128.0
    step_x_ue = float(scl[1]) * 0.01
    step_z_ue = -float(scl[0]) * 0.01
    fp_width = height
    fp_height = width
    x_a = origin_fp[0]
    x_b = origin_fp[0] + (fp_width - 1) * step_x_ue
    z_a = origin_fp[2]
    z_b = origin_fp[2] + (fp_height - 1) * step_z_ue
    x_min, x_max = min(x_a, x_b), max(x_a, x_b)
    z_min, z_max = min(z_a, z_b), max(z_a, z_b)
    flip_x = step_x_ue < 0.0
    flip_z = step_z_ue < 0.0

    # Store row-major (iz * fp_width + ix) with ascending Foreplay X and ascending Foreplay Z.
    heights_f32 = array.array("f")
    for iz in range(fp_height):
        i_ue = (width - 1 - iz) if flip_z else iz
        for ix in range(fp_width):
            j_ue = (height - 1 - ix) if flip_x else ix
            u16 = field[j_ue * width + i_ue]
            heights_f32.append(y_base + (u16 - 32768.0) * y_scale)
    if sys.byteorder != "little":
        heights_f32.byteswap()
    f32_bytes = heights_f32.tobytes()

    y_min = min(heights_f32)
    y_max = max(heights_f32)
    step_x_m = abs(step_x_ue)
    step_z_m = abs(step_z_ue)

    return {
        "bytes_data": f32_bytes,
        "width": fp_width,
        "height": fp_height,
        "origin_fp_m": [round(x_min, 6), round(origin_fp[1], 6), round(z_min, 6)],
        "step_x_m": round(step_x_m, 6),
        "step_z_m": round(step_z_m, 6),
        "bounds_xz": [round(x_min, 4), round(x_max, 4), round(z_min, 4), round(z_max, 4)],
        "min_y_m": round(float(y_min), 6),
        "max_y_m": round(float(y_max), 6),
        "bounds_fp_m": {
            "min": [round(x_min, 4), round(float(y_min), 4), round(z_min, 4)],
            "max": [round(x_max, 4), round(float(y_max), 4), round(z_max, 4)],
        },
        "bytes": len(f32_bytes),
    }


# ---------------------------------------------------------------------------
# Role Classification & Transform Helpers
# ---------------------------------------------------------------------------

def classify_role(mesh_pkg: str, actor_cls: str, actor_name: str, comp_cls: str) -> str:
    """Classify instance into one of the exact 14 Foreplay MST scene roles."""
    s = f"{mesh_pkg} {actor_cls} {actor_name}".casefold()
    if "translucentwater" in s or "water" in actor_cls.casefold() or "oceanwater" in s or "lakemesh" in s:
        return "water"
    if "sm_cave_part" in s or "/cave/" in mesh_pkg.casefold() or (mesh_pkg == "/engine/basicshapes/cube" and "cube" in actor_name.casefold()):
        return "cave"
    if "campfire" in s or "cooking_pot" in s or "firelight" in s or "sm_torch" in s or "effect_fire" in s:
        return "campfire"
    if any(k in s for k in ("workbench", "forge", "smelter", "alchemy", "tanning", "blacksmith", "anvil", "preserving")):
        return "station"
    if any(k in s for k in ("growing_plot", "bp_farming", "seeds", "sprinkler", "sm_beet", "sm_pumpkin", "strawberry")):
        return "farm"
    if any(k in s for k in ("fish", "drying_rack")):
        return "fishing"
    if any(k in s for k in ("chest", "storage_chest", "loot_chest")):
        return "chest"
    if any(k in s for k in ("bp_buildable", "buildingsystem", "wooden_foundation", "wooden_wall", "wooden_door", "thatch_", "stone_foundation")):
        return "buildable"
    if "bp_mineablerock" in s or "sm_mineablerock_" in s or "sm_ore_" in s:
        return "ore"
    if any(k in s for k in ("cliff", "rockface", "marsdoncliff", "landscape", "ground_")):
        return "terrain"
    if any(k in s for k in ("boulder", "scree", "smallrocks")):
        return "rock"
    if "choppabletree" in s or "breakabletree" in s or "/environments/trees/" in mesh_pkg.casefold():
        if "bush" in s:
            return "foliage"
        return "tree"
    if (
        "foliage" in comp_cls.casefold()
        or "berrypicking" in s
        or any(k in s for k in ("fern", "bush", "heather", "mushroom", "poppy", "aloe", "calathea", "dry_branches", "shrub", "cornflower", "bogmyrtle", "flower", "grass", "herb", "fiber", "sulfur"))
    ):
        return "foliage"
    return "prop"


def flat_mat4_to_cols(m: list[float]) -> list[list[float]]:
    """Convert flat 16-element column-major list into column-major `[[f32; 4]; 4]`."""
    return [
        [round(float(m[0]), 6), round(float(m[1]), 6), round(float(m[2]), 6), round(float(m[3]), 6)],
        [round(float(m[4]), 6), round(float(m[5]), 6), round(float(m[6]), 6), round(float(m[7]), 6)],
        [round(float(m[8]), 6), round(float(m[9]), 6), round(float(m[10]), 6), round(float(m[11]), 6)],
        [round(float(m[12]), 6), round(float(m[13]), 6), round(float(m[14]), 6), round(float(m[15]), 6)],
    ]


def ue_light_color_rgb(lc: object) -> list[float]:
    """Convert UE FColor (BGRA u8) or LinearColor into normalized [r, g, b]."""
    if isinstance(lc, (list, tuple)) and len(lc) >= 3:
        if all(isinstance(x, int) for x in lc[:3]) and max(lc[:3]) > 1:
            # FColor in UE is serialized as B, G, R, A bytes
            return [round(lc[2] / 255.0, 4), round(lc[1] / 255.0, 4), round(lc[0] / 255.0, 4)]
        return [round(float(lc[0]), 4), round(float(lc[1]), 4), round(float(lc[2]), 4)]
    return [1.0, 1.0, 1.0]


# ---------------------------------------------------------------------------
# Map & Package Parsing
# ---------------------------------------------------------------------------

def collect_package_actors(
    store: PackageStore,
    bp_mgr: MstBlueprints,
    pkg_files: list[Path],
    is_umap: bool,
) -> dict:
    """Parse one map (.umap) or set of ExternalActor packages into raw UE instances/lights/cameras."""
    instances_raw: list[dict] = []
    lights_raw: list[dict] = []
    cameras_raw: list[dict] = []
    starts_raw: list[dict] = []
    level_instances: list[dict] = []
    water_levels_cm: list[float] = []
    landscape_info: tuple[LoadedPkg, dict] | None = None

    for pf in pkg_files:
        lp, row = store.decode_objects(pf)
        objs = row["objects"]
        imps = lp.imports
        raw = lp.raw

        if is_umap and pf.suffix.lower() == ".umap":
            lvl = next((n for n in objs if n["class"] == "Level" and n["name"] == "PersistentLevel"), None)
            if lvl is None:
                continue
            active = ordered_actors(native_tail(raw, lvl), objs, lvl["id"], imps)
        else:
            active = [n["id"] for n in objs if n["outer"] < 0 and iref(row, imps, n["outer"]) == "PersistentLevel"]

        if not active:
            continue

        # Ensure Blueprint definitions exist for every placed actor class
        for aid in active:
            cls_idx = lp.pkg["exports"][aid - 1][0]
            if cls_idx < 0:
                cpkg = ipack(imps, cls_idx)
                if cpkg.startswith("/game/"):
                    bp_mgr.ensure_blueprint(cpkg)

        grouped: dict[int, list[dict]] = defaultdict(list)
        for node in objs:
            if node["outer"] in active and ("Component" in node["class"] or "RelativeLocation" in attrs(node)):
                grouped[node["outer"]].append(node)

        bound: dict[int, dict] = {}
        cdo_props_map: dict[int, dict] = {}
        for aid, comp_list in grouped.items():
            bmap, cdo_p = bp_mgr.bind(objs[aid - 1], comp_list)
            bound.update(bmap)
            if cdo_p:
                cdo_props_map[aid] = cdo_p

        chain_cache: dict[int, list[dict]] = {}

        def chain(cid: int, seen: set[int] | None = None) -> list[dict]:
            if cid in chain_cache:
                return chain_cache[cid]
            require(0 < cid <= len(objs), "missing_attach_parent")
            seen_s = set() if seen is None else seen
            require(cid not in seen_s and len(seen_s) < 128, "cyclic_attachment")
            n = objs[cid - 1]
            p = {**bound.get(cid, {}), **attrs(n)}
            parent = p.get("AttachParent", 0)
            anc = chain(parent, seen_s | {cid}) if isinstance(parent, int) and parent > 0 else []
            trs = [
                p.get("RelativeLocation", IDENTITY),
                p.get("RelativeRotation", IDENTITY),
                p.get("RelativeScale3D", ONE),
            ]
            mask = sum((1 << j) for j, k in enumerate(("bAbsoluteLocation", "bAbsoluteRotation", "bAbsoluteScale")) if p.get(k))
            chain_cache[cid] = anc + [{"trs": trs, "absolute": mask}]
            return chain_cache[cid]

        for aid in active:
            actor = objs[aid - 1]
            ap = attrs(actor)
            cls = actor["class"]
            aname = str(ap.get("ActorLabel", actor["name"]))
            if ap.get("bHidden", False) or ap.get("bIsEditorOnlyActor", False):
                continue

            if cls == "Landscape":
                landscape_info = (lp, row)
                continue

            if cls == "LevelInstance":
                wa = ap.get("WorldAsset")
                rc = ap.get("RootComponent", 0)
                if isinstance(wa, list) and wa and type(rc) is int and 0 < rc <= len(objs):
                    li_pos, li_q, li_scl, _ = compose_ue_chain(chain(rc))
                    level_instances.append({
                        "world_asset": wa[0].casefold(),
                        "mat_ue": trs_to_col_major_mat4(li_pos, list(li_q), li_scl),
                        "pos_cm": li_pos,
                        "rot_zero": all(abs(c) < 1e-4 for c in li_q[:3]),
                    })
                continue

            if cls == "WaterBodyLake":
                rc = ap.get("RootComponent", 0)
                if type(rc) is int and 0 < rc <= len(objs):
                    wpos, _, _, _ = compose_ue_chain(chain(rc))
                    water_levels_cm.append(wpos[2])
                continue

            if cls == "BP_TranslucentWater_C":
                rc = ap.get("RootComponent", 0)
                if type(rc) is int and 0 < rc <= len(objs):
                    wpos, _, _, _ = compose_ue_chain(chain(rc))
                    water_levels_cm.append(wpos[2])

            if cls in ("CameraActor", "CineCameraActor") or cls == "BP_StartCameraViewOnStart_C":
                rc = ap.get("RootComponent", 0)
                if type(rc) is int and 0 < rc <= len(objs):
                    cpos, cq, _, _ = compose_ue_chain(chain(rc))
                    fwd_ue = q_rot_vec(cq, (1.0, 0.0, 0.0))
                    cameras_raw.append({"name": aname, "class": cls, "pos_cm": cpos, "fwd_ue": list(fwd_ue)})

            if cls == "PlayerStart":
                rc = ap.get("RootComponent", 0)
                if type(rc) is int and 0 < rc <= len(objs):
                    spos, sq, _, _ = compose_ue_chain(chain(rc))
                    fwd_ue = q_rot_vec(sq, (1.0, 0.0, 0.0))
                    starts_raw.append({"name": aname, "pos_cm": spos, "fwd_ue": list(fwd_ue)})

            # Inspect actor components
            cdo_p = cdo_props_map.get(aid, {})
            # Check if this actor has Stage_01 (skip Stage_02/Stage_03 inner mineable duplicates)
            comp_names = {c["name"] for c in grouped[aid]}
            has_stage_01 = "Stage_01" in comp_names

            for comp in grouped[aid]:
                cp_raw = attrs(comp)
                cp_bound = bound.get(comp["id"], {})
                cp = {**cp_bound, **cp_raw}
                ck = comp["class"]

                if (
                    cp.get("bHiddenInGame", False)
                    or not cp.get("bVisible", True)
                    or not cp.get("bRenderInMainPass", True)
                    or cp.get("bIsEditorOnly", False)
                ):
                    continue

                if has_stage_01 and comp["name"] in ("Stage_02", "Stage_03"):
                    continue

                if ck in LIGHT_COMPONENT_CLASSES:
                    if cls == "BP_Sun_C" and comp["name"] in ("LightningFlash", "Moon"):
                        continue
                    l_pos_cm, l_q_ue, l_scl_ue, _ = compose_ue_chain(chain(comp["id"]))
                    # UE directional/spot light shines along +X in local component space
                    fwd_ue = q_rot_vec(l_q_ue, (1.0, 0.0, 0.0))
                    lc = simple(cp.get("LightColor", [255, 255, 255, 255]))
                    lights_raw.append({
                        "name": f"{aname}.{comp['name']}",
                        "type": ck.removesuffix("Component"),
                        "pos_cm": l_pos_cm,
                        "fwd_ue": list(fwd_ue),
                        "color": ue_light_color_rgb(lc),
                        "intensity": float(cp.get("Intensity", 1.0)),
                        "radius_m": float(cp["AttenuationRadius"]) * 0.01 if "AttenuationRadius" in cp else None,
                        "inner_cone_deg": float(cp["InnerConeAngle"]) if "InnerConeAngle" in cp else None,
                        "outer_cone_deg": float(cp["OuterConeAngle"]) if "OuterConeAngle" in cp else None,
                        "cast_shadows": bool(cp.get("CastShadows", True)),
                    })
                    continue

                is_ism = "InstancedStaticMesh" in ck or ck.endswith("ISMComponent")
                if not ("StaticMeshComponent" in ck or is_ism or "StaticMesh" in cp):
                    continue
                if type(cp_raw.get("StaticMesh")) is int and cp_raw["StaticMesh"] > 0:
                    continue

                mesh_pkg = cp_bound.get("StaticMesh", "") if isinstance(cp_bound.get("StaticMesh"), str) else ""
                if isinstance(cp_raw.get("StaticMesh"), int) and cp_raw["StaticMesh"] < 0:
                    mesh_pkg = ipack(imps, cp_raw["StaticMesh"])
                if not mesh_pkg and comp["name"] in ("StaticMesh", "BaseMesh", "StaticMeshComponent") and "CdoStaticMesh" in cdo_p:
                    mesh_pkg = cdo_p["CdoStaticMesh"]
                if not mesh_pkg or mesh_pkg in SKIP_MESH_PACKAGES:
                    continue
                if store.resolve_path(mesh_pkg) is None:
                    continue

                override_mats: list[str] = []
                if isinstance(cp_raw.get("OverrideMaterials"), list):
                    override_mats = [
                        ipack(imps, m) if (isinstance(m, int) and m < 0) else ""
                        for m in cp_raw["OverrideMaterials"]
                    ]
                elif isinstance(cp_bound.get("OverrideMaterials"), list):
                    override_mats = list(cp_bound["OverrideMaterials"])

                c_pos_cm, c_q_ue, c_scl_ue, _ = compose_ue_chain(chain(comp["id"]))
                comp_mat_ue = trs_to_col_major_mat4(c_pos_cm, list(c_q_ue), c_scl_ue)
                role = classify_role(mesh_pkg, cls, aname, ck)

                if is_ism:
                    built = cp_raw.get("NumBuiltInstances", 0)
                    raw_mats = decode_instances(native_tail(raw, comp), built)
                    for inst_mat_ue in raw_mats:
                        total_mat_ue = mat4_mul_col(comp_mat_ue, inst_mat_ue)
                        instances_raw.append({
                            "mesh_pkg": mesh_pkg,
                            "role": role,
                            "actor_name": aname,
                            "actor_class": cls,
                            "override_mats": override_mats,
                            "mat_ue": total_mat_ue,
                        })
                else:
                    instances_raw.append({
                        "mesh_pkg": mesh_pkg,
                        "role": role,
                        "actor_name": aname,
                        "actor_class": cls,
                        "override_mats": override_mats,
                        "mat_ue": comp_mat_ue,
                    })

    return {
        "instances": instances_raw,
        "lights": lights_raw,
        "cameras": cameras_raw,
        "starts": starts_raw,
        "level_instances": level_instances,
        "water_levels_cm": water_levels_cm,
        "landscape": landscape_info,
    }


def expand_level_instances(
    map_data: dict[str, dict],
    map_key: str,
    stack: tuple[str, ...] = (),
) -> tuple[list[dict], list[dict], tuple[LoadedPkg, dict, tuple[float, float, float]] | None, list[float]]:
    """Recursively expand LevelInstance placements inside a map."""
    cur = map_data[map_key]
    instances = list(cur["instances"])
    lights = list(cur["lights"])
    water_zs = list(cur["water_levels_cm"])
    land = (*cur["landscape"], (0.0, 0.0, 0.0)) if cur["landscape"] is not None else None

    pkg_to_key = {
        "/game/hyper/environment_building/levelinstances/li_cave_small": "cave_small",
    }
    for li in cur["level_instances"]:
        child_key = pkg_to_key.get(li["world_asset"])
        if not child_key or child_key in stack:
            continue
        c_insts, c_lights, c_land, c_waters = expand_level_instances(map_data, child_key, stack + (map_key,))
        li_mat = li["mat_ue"]
        for ci in c_insts:
            instances.append({
                **ci,
                "mat_ue": mat4_mul_col(li_mat, ci["mat_ue"]),
            })
        for cl in c_lights:
            px, py, pz = cl["pos_cm"]
            nx = li_mat[0] * px + li_mat[4] * py + li_mat[8] * pz + li_mat[12]
            ny = li_mat[1] * px + li_mat[5] * py + li_mat[9] * pz + li_mat[13]
            nz = li_mat[2] * px + li_mat[6] * py + li_mat[10] * pz + li_mat[14]
            fx, fy, fz = cl["fwd_ue"]
            nfx = li_mat[0] * fx + li_mat[4] * fy + li_mat[8] * fz
            nfy = li_mat[1] * fx + li_mat[5] * fy + li_mat[9] * fz
            nfz = li_mat[2] * fx + li_mat[6] * fy + li_mat[10] * fz
            fl = math.sqrt(nfx * nfx + nfy * nfy + nfz * nfz) or 1.0
            lights.append({
                **cl,
                "pos_cm": [nx, ny, nz],
                "fwd_ue": [nfx / fl, nfy / fl, nfz / fl],
            })
        for wz in c_waters:
            water_zs.append(wz + li["pos_cm"][2])
        if land is None and c_land is not None and li["rot_zero"]:
            c_lp, c_row, c_off = c_land
            land = (c_lp, c_row, (c_off[0] + li["pos_cm"][0], c_off[1] + li["pos_cm"][1], c_off[2] + li["pos_cm"][2]))

    return instances, lights, land, water_zs


# ---------------------------------------------------------------------------
# Extras Stage: Landscape Ground PBR Textures, Grass Scatter Layers & Meshes,
# and Real UE 5.9 Binary Niagara System Specs
# ---------------------------------------------------------------------------

def _png_dimensions(png_bytes: bytes) -> tuple[int, int]:
    """Read (width, height) directly from a validated PNG IHDR chunk."""
    require(len(png_bytes) >= 24 and png_bytes[:8] == b"\x89PNG\r\n\x1a\n", "invalid_png_sig")
    w, h = struct.unpack_from(">II", png_bytes, 16)
    require(0 < w <= MAX_PNG_DIM and 0 < h <= MAX_PNG_DIM, f"bad_png_dims:{w}x{h}")
    return int(w), int(h)


def _canonical_game_asset_path(store: PackageStore, pkg_key: str) -> str:
    """Return case-preserving `/Game/...` package path from the on-disk `.uasset` path."""
    p = store.resolve_path(pkg_key)
    if p is not None and p.is_relative_to(store.content_root):
        return "/Game/" + p.relative_to(store.content_root).with_suffix("").as_posix()
    return pkg_key


def _discover_grass_ground_textures(store: PackageStore) -> list[tuple[str, str, bool]]:
    """Scan Grass/Textures and AutoLandscape material chain for any grass albedo/normal Texture2Ds."""
    candidates: set[str] = set()
    grass_dir = store.content_root / "Hyper/ResourcePack/Tileable_Materials/Landscape/Grass/Textures"
    if grass_dir.is_dir():
        for p in sorted(grass_dir.rglob("*.uasset")):
            if not p.is_symlink():
                pk = ("/game/" + p.relative_to(store.content_root).with_suffix("").as_posix()).casefold()
                candidates.add(pk)

    seen: set[str] = set()
    q = [a.casefold() for a in AUTOLANDSCAPE_MATERIAL_CHAIN]
    while q:
        pk = q.pop(0)
        if pk in seen or store.resolve_path(pk) is None:
            continue
        seen.add(pk)
        lp = store.load(pk)
        if lp.primary_class == "Texture2D":
            stem = Path(lp.rel_path).stem.casefold()
            if "grass" in stem and "mask" not in stem and "macrovariation" not in stem:
                candidates.add(pk)
            continue
        if lp.primary_class in ("Material", "MaterialInstanceConstant", "MaterialFunction", "MaterialFunctionInstance"):
            for imp in lp.imports:
                if imp[1] == "Package":
                    child = imp[3].casefold()
                    if child.startswith("/game/") and child not in seen:
                        q.append(child)

    found: dict[str, tuple[str, bool]] = {}
    for pk in sorted(candidates):
        if store.resolve_path(pk) is None:
            continue
        lp = store.load(pk)
        if lp.primary_class != "Texture2D":
            continue
        stem = Path(lp.rel_path).stem.casefold()
        if "macrovariation" in stem or "mask" in stem:
            continue
        slot_kind = classify_tex_stem(Path(lp.rel_path).stem)
        canon = _canonical_game_asset_path(store, pk)
        if slot_kind == "albedo" and "grass_albedo" not in found:
            found["grass_albedo"] = (canon, False)
        elif slot_kind == "normal" and "grass_normal" not in found:
            found["grass_normal"] = (canon, True)
    return [(k, v[0], v[1]) for k, v in sorted(found.items())]


def extract_landscape_materials(
    store: PackageStore,
    bulk_decoder: BulkDecoder,
    scene_dir: Path,
    resume: bool = False,
) -> dict[str, dict]:
    """Extract AutoLandscape PBR ground textures into `scene/textures/ground/` + `scene/landscape_materials.json`."""
    ground_dir = scene_dir / "textures" / "ground"
    ground_dir.mkdir(parents=True, exist_ok=True, mode=0o700)

    targets: list[tuple[str, str, bool]] = list(LANDSCAPE_GROUND_TEXTURES)
    existing_slots = {t[0] for t in targets}
    for slot_key, src_asset, as_lin in _discover_grass_ground_textures(store):
        if slot_key not in existing_slots:
            targets.append((slot_key, src_asset, as_lin))
            existing_slots.add(slot_key)

    manifest_path = scene_dir / "landscape_materials.json"
    prev_manifest: dict[str, dict] = {}
    if resume and manifest_path.is_file():
        try:
            prev_manifest = json.loads(manifest_path.read_bytes())
        except Exception:
            prev_manifest = {}

    print(f"Decoding {len(targets)} AutoLandscape PBR ground textures...", file=sys.stderr, flush=True)
    todo: list[tuple[str, str, bool, LoadedPkg]] = []
    out_manifest: dict[str, dict] = {}
    expected_files: set[str] = set()

    for slot_key, src_asset, as_lin in targets:
        lp = store.load(src_asset)
        canon_src = _canonical_game_asset_path(store, lp.pkg_name)
        fname = f"{slot_key}.png"
        rel = f"textures/ground/{fname}"
        expected_files.add(fname)
        out_p = scene_dir / rel
        old = prev_manifest.get(slot_key, {})
        if (
            resume
            and old.get("file") == rel
            and old.get("source_asset") == canon_src
            and out_p.is_file()
            and not out_p.is_symlink()
        ):
            raw_png = out_p.read_bytes()
            verify_png_bytes(raw_png, MAX_PNG_DIM)
            w, h = _png_dimensions(raw_png)
            out_manifest[slot_key] = {
                "file": rel,
                "width": w,
                "height": h,
                "source_asset": canon_src,
            }
            continue
        todo.append((slot_key, canon_src, as_lin, lp))

    if todo:
        def _decode_ground_job(item: tuple[str, str, bool, LoadedPkg]) -> tuple[str, str, bytes]:
            slot_key, canon_src, as_lin, lp = item
            png_bytes = decode_texture2d_png(lp, bulk_decoder, as_lin)
            return slot_key, canon_src, png_bytes

        with ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 4)) as pool:
            for slot_key, canon_src, png_bytes in pool.map(_decode_ground_job, todo):
                rel = f"textures/ground/{slot_key}.png"
                publish(scene_dir / rel, png_bytes)
                w, h = _png_dimensions(png_bytes)
                out_manifest[slot_key] = {
                    "file": rel,
                    "width": w,
                    "height": h,
                    "source_asset": canon_src,
                }
                print(f"  Ground texture {slot_key}: {w}x{h} ({len(png_bytes)} bytes)", file=sys.stderr, flush=True)

    for item in ground_dir.iterdir():
        if not item.is_symlink() and item.is_file() and item.name not in expected_files:
            item.unlink()

    publish(
        manifest_path,
        json.dumps(out_manifest, sort_keys=True, indent=2, allow_nan=False).encode() + b"\n",
    )
    return out_manifest


def _decode_per_platform_scalar(raw: bytes, abs_offset: int, size: int, is_float: bool) -> float | int:
    """Decode UE5 FPerPlatformFloat / FPerPlatformInt / FPerQualityLevelFloat / FPerQualityLevelInt default value."""
    require(size >= 8 and abs_offset + size <= len(raw), f"bad_per_platform_bounds:{abs_offset}:{size}")
    if size >= 12:
        fmt = "<IfI" if is_float else "<IiI"
        _, default_val, _ = struct.unpack_from(fmt, raw, abs_offset)
        return round(float(default_val), 6) if is_float else int(default_val)
    fmt = "<Bf" if is_float else "<Bi"
    _, default_val = struct.unpack_from(fmt, raw, abs_offset)
    return round(float(default_val), 6) if is_float else int(default_val)


def _read_static_mesh_mat_pkgs(store: PackageStore, lp: LoadedPkg) -> list[str]:
    """Read ordered StaticMaterials package list from a StaticMesh `.uasset`."""
    d = SurfaceDecoder(lp.pkg)
    h = lp.header_bytes
    d.header(h)
    idx = next(j for j, e in enumerate(lp.pkg["exports"], 1) if object_class(lp.pkg, e[0]) == "StaticMesh")
    s, a, b, _ = export_range(h, d, idx)
    props = values({"properties": properties(d, Reader(lp.raw, s + a, s + b), point_data=True)})
    mpkgs: list[str] = []
    for mat in props.get("StaticMaterials", []):
        mi = values(mat).get("MaterialInterface")
        mpk = ipack(lp.imports, mi) if isinstance(mi, int) and mi < 0 else ""
        if mpk and store.resolve_path(mpk) is not None:
            mpkgs.append(mpk)
        else:
            mpkgs.append("")
    return mpkgs


def extract_grass_layers_and_meshes(
    store: PackageStore,
    bulk_decoder: BulkDecoder,
    scene_dir: Path,
    resume: bool = False,
) -> dict:
    """Extract all 4 AutoLandscape FoliageLayers, cook missing `.fpm` meshes, merge `mesh-index.json` & `materials.json`."""
    mesh_index_path = scene_dir / "mesh-index.json"
    materials_path = scene_dir / "materials.json"
    tex_manifest_path = scene_dir / "texture-cache.json"
    require(mesh_index_path.is_file() and materials_path.is_file(), "missing_base_scene_for_grass_merge")

    mesh_index: dict[str, dict] = json.loads(mesh_index_path.read_bytes())
    materials_json: dict = json.loads(materials_path.read_bytes())
    meshes_mat_map: dict[str, list[str]] = dict(materials_json["meshes"])
    materials_out: dict[str, dict] = dict(materials_json["materials"])
    tex_cache: dict[str, dict] = json.loads(tex_manifest_path.read_bytes()) if tex_manifest_path.is_file() else {}

    # Preserve all existing mesh IDs, material IDs, and texture IDs intact.
    existing_pkg_to_mid: dict[str, int] = {rec["package"]: int(mid_str) for mid_str, rec in mesh_index.items()}
    next_mid = max((int(k) for k in mesh_index), default=0) + 1

    existing_mat_name_to_id: dict[str, int] = {}
    max_mat_id = 0
    for rec in mesh_index.values():
        mids = rec.get("materials", [])
        mnames = rec.get("material_names", [])
        for mid_v in mids:
            if isinstance(mid_v, int) and mid_v > max_mat_id:
                max_mat_id = mid_v
        for mn, mid_v in zip(mnames, mids):
            if isinstance(mid_v, int) and mid_v > 0 and mn not in existing_mat_name_to_id:
                existing_mat_name_to_id[mn] = mid_v
    next_mat_id = max_mat_id + 1

    # Index existing textures in texture-cache.json by (source_sha256, as_linear) for exact deduplication.
    existing_tex_by_key: dict[tuple[str, bool], str] = {}
    max_tex_id = 0
    for rel, meta in tex_cache.items():
        stem = Path(rel).stem
        if stem.isdigit():
            max_tex_id = max(max_tex_id, int(stem))
        src_sha = meta.get("source_sha256")
        if src_sha and (scene_dir / rel).is_file():
            existing_tex_by_key[(src_sha, bool(meta.get("as_linear", False)))] = rel
    textures_dir = scene_dir / "textures"
    textures_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    for p in textures_dir.iterdir():
        if p.is_file() and p.stem.isdigit():
            max_tex_id = max(max_tex_id, int(p.stem))
    next_tex_id = max_tex_id + 1

    # 1. Parse all 4 LandscapeGrassType `.uasset` binaries directly
    parsed_layers: dict[str, dict] = {}
    referenced_mesh_pkgs: set[str] = set()
    referenced_override_mat_pkgs: set[str] = set()

    for layer_name, layer_asset in GRASS_LAYER_ASSETS:
        lp = store.load(layer_asset)
        d = SurfaceDecoder(lp.pkg)
        h = lp.header_bytes
        d.header(h)
        idx = next((j for j, e in enumerate(lp.pkg["exports"], 1) if object_class(lp.pkg, e[0]) == "LandscapeGrassType"), 0)
        require(idx > 0, f"missing_grass_type_export:{layer_asset}")
        es, ea, eb, _ = export_range(h, d, idx)
        raw_props = properties(d, Reader(lp.raw, es + ea, es + eb), point_data=False)
        top_vals = values({"properties": raw_props})

        varieties_out: list[dict] = []
        for v_idx, gv_raw in enumerate(top_vals.get("GrassVarieties", [])):
            gv = values(gv_raw)
            gm_ref = gv.get("GrassMesh")
            mesh_pkg = ipack(lp.imports, gm_ref) if isinstance(gm_ref, int) and gm_ref < 0 else ""
            require(bool(mesh_pkg) and store.resolve_path(mesh_pkg) is not None, f"missing_grass_mesh:{layer_name}:{v_idx}")
            referenced_mesh_pkgs.add(mesh_pkg)

            override_mats = [
                ipack(lp.imports, m) for m in gv.get("OverrideMaterials", [])
                if isinstance(m, int) and m < 0 and ipack(lp.imports, m)
            ]
            for omp in override_mats:
                if store.resolve_path(omp) is not None:
                    referenced_override_mat_pkgs.add(omp)

            # Decode FPerPlatformFloat / FPerPlatformInt / FPerQualityLevel* fields
            # (SurfaceDecoder decodes these into {"levels": [[None, default_val], ...]}).
            pp_vals: dict[str, float | int] = {}
            for prop in gv_raw.get("properties", []):
                if prop.get("params"):
                    sname = prop["params"][0][0]
                    if sname in ("PerPlatformFloat", "PerQualityLevelFloat", "PerPlatformInt", "PerQualityLevelInt"):
                        is_f = "Float" in sname
                        val_obj = prop.get("value")
                        if isinstance(val_obj, dict) and isinstance(val_obj.get("levels"), list) and val_obj["levels"]:
                            default_v = next((lv[1] for lv in val_obj["levels"] if lv[0] is None), val_obj["levels"][0][1])
                            pp_vals[prop["name"]] = round(float(default_v), 6) if is_f else int(default_v)
                        elif prop.get("opaque"):
                            pp_vals[prop["name"]] = _decode_per_platform_scalar(
                                lp.raw, prop["offset"], prop["size"], is_float=is_f
                            )

            sx = values(gv.get("ScaleX", {}))
            sy = values(gv.get("ScaleY", {}))
            sz = values(gv.get("ScaleZ", {}))
            sx_min, sx_max = round(float(sx.get("Min", 1.0)), 6), round(float(sx.get("Max", 1.0)), 6)
            sy_min, sy_max = round(float(sy.get("Min", 1.0)), 6), round(float(sy.get("Max", 1.0)), 6)
            sz_min, sz_max = round(float(sz.get("Min", 1.0)), 6), round(float(sz.get("Max", 1.0)), 6)
            scaling_raw = str(gv.get("Scaling", "EGrassScaling::Uniform"))
            scaling_mode = scaling_raw.split("::")[-1]
            if scaling_mode == "Uniform":
                min_scale = [sx_min, sx_min, sx_min]
                max_scale = [sx_max, sx_max, sx_max]
            elif scaling_mode == "LockXY":
                min_scale = [sx_min, sx_min, sz_min]
                max_scale = [sx_max, sx_max, sz_max]
            else:
                min_scale = [sx_min, sy_min, sz_min]
                max_scale = [sx_max, sy_max, sz_max]

            start_cull_cm = int(pp_vals.get("StartCullDistance", 0))
            end_cull_cm = int(pp_vals.get("EndCullDistance", 10000))
            density = float(pp_vals.get("GrassDensity", 0.0))
            density_quality = float(pp_vals.get("GrassDensityQuality", density))

            varieties_out.append({
                "index": v_idx,
                "mesh_pkg": mesh_pkg,
                "source_mesh": _canonical_game_asset_path(store, mesh_pkg),
                "override_mat_pkgs": override_mats,
                "density": round(density, 6),
                "density_quality": round(density_quality, 6),
                "scaling": scaling_mode,
                "min_scale": min_scale,
                "max_scale": max_scale,
                "scale_x_range": [sx_min, sx_max],
                "scale_y_range": [sy_min, sy_max],
                "scale_z_range": [sz_min, sz_max],
                "start_cull_distance_cm": start_cull_cm,
                "end_cull_distance_cm": end_cull_cm,
                "start_cull_distance_m": round(start_cull_cm * 0.01, 4),
                "end_cull_distance_m": round(end_cull_cm * 0.01, 4),
                "use_grid": bool(gv.get("bUseGrid", True)),
                "placement_jitter": round(float(gv.get("PlacementJitter", 1.0)), 6),
                "random_rotation": bool(gv.get("RandomRotation", True)),
                "align_to_surface": bool(gv.get("AlignToSurface", True)),
                "cast_dynamic_shadow": bool(gv.get("bCastDynamicShadow", True)),
            })

        parsed_layers[layer_name] = {
            "name": layer_name,
            "source_asset": _canonical_game_asset_path(store, lp.pkg_name),
            "varieties": varieties_out,
        }

    # Also include requested extra grass mesh (SM_GrassPatch_B04) if present in Content
    extra_mesh_pkgs: list[str] = []
    for asset in EXTRA_GRASS_MESH_ASSETS:
        pk = asset.casefold()
        if store.resolve_path(pk) is not None:
            referenced_mesh_pkgs.add(pk)
            extra_mesh_pkgs.append(pk)

    # 2. Identify meshes to cook (assign new sequential IDs only for meshes not already in mesh-index.json)
    new_mesh_pkgs = sorted(pk for pk in referenced_mesh_pkgs if pk not in existing_pkg_to_mid)
    pkg_to_mid = dict(existing_pkg_to_mid)
    for pk in new_mesh_pkgs:
        pkg_to_mid[pk] = next_mid
        next_mid += 1

    # Gather materials referenced by new meshes + any grass override materials
    mesh_mat_pkgs: dict[str, list[str]] = {}
    needed_mat_pkgs: set[str] = set(referenced_override_mat_pkgs)
    for pk in new_mesh_pkgs:
        lp = store.load(pk)
        mpkgs = _read_static_mesh_mat_pkgs(store, lp)
        mesh_mat_pkgs[pk] = mpkgs
        for mpk in mpkgs:
            if mpk:
                needed_mat_pkgs.add(mpk)

    # Resolve materials for new meshes, reusing existing materials.json entries when stem matches
    mat_pkg_to_name: dict[str, str] = {}
    mat_pkg_to_id: dict[str, int] = {}
    brand_new_mat_pkgs: set[str] = set()
    for mpk in sorted(needed_mat_pkgs):
        stem = Path(store.load(mpk).rel_path).stem
        if stem in materials_out and stem in existing_mat_name_to_id:
            mat_pkg_to_name[mpk] = stem
            mat_pkg_to_id[mpk] = existing_mat_name_to_id[stem]
        elif stem in materials_out:
            mat_pkg_to_name[mpk] = stem
            mat_pkg_to_id[mpk] = next_mat_id
            next_mat_id += 1
        else:
            brand_new_mat_pkgs.add(mpk)
            mat_pkg_to_id[mpk] = next_mat_id
            next_mat_id += 1

    if brand_new_mat_pkgs:
        print(f"Resolving {len(brand_new_mat_pkgs)} new grass/foliage Materials...", file=sys.stderr, flush=True)
        resolved_new_mats, used_new_tex = resolve_referenced_materials(
            store, brand_new_mat_pkgs, {pk: mat_pkg_to_id[pk] for pk in brand_new_mat_pkgs}
        )
        tex_pkg_to_rel: dict[str, str] = {}
        todo_new_tex: list[tuple[str, str, bool, LoadedPkg]] = []
        for tpk in sorted(used_new_tex):
            tlp = store.load(tpk)
            roles = sorted(used_new_tex[tpk])
            as_lin = bool(roles) and all(r in ("normal", "orm") for r in roles)
            cache_key = (tlp.sha256_hex, as_lin)
            if cache_key in existing_tex_by_key:
                tex_pkg_to_rel[tpk] = existing_tex_by_key[cache_key]
            else:
                rel = f"textures/{next_tex_id}.png"
                next_tex_id += 1
                tex_pkg_to_rel[tpk] = rel
                existing_tex_by_key[cache_key] = rel
                todo_new_tex.append((tpk, rel, as_lin, tlp))

        if todo_new_tex:
            print(f"Decoding {len(todo_new_tex)} new grass/foliage PBR Texture2Ds...", file=sys.stderr, flush=True)
            def _decode_extra_tex(item: tuple[str, str, bool, LoadedPkg]) -> tuple[str, str, bool, bytes, str]:
                tpk, rel, as_lin, tlp = item
                return tpk, rel, as_lin, decode_texture2d_png(tlp, bulk_decoder, as_lin), tlp.sha256_hex

            with ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 4)) as pool:
                for tpk, rel, as_lin, png_bytes, src_sha in pool.map(_decode_extra_tex, todo_new_tex):
                    publish(scene_dir / rel, png_bytes)
                    tex_cache[rel] = {
                        "source_sha256": src_sha,
                        "sha256": hashlib.sha256(png_bytes).hexdigest(),
                        "as_linear": as_lin,
                    }
            publish(tex_manifest_path, json.dumps(tex_cache, sort_keys=True).encode())

        stem_counts = Counter(m["stem"] for m in resolved_new_mats.values())
        for mpk, m in sorted(resolved_new_mats.items()):
            mname = m["stem"] if (stem_counts[m["stem"]] == 1 and m["stem"] not in materials_out) else f"{m['stem']}@{m['id']}"
            mat_pkg_to_name[mpk] = mname
            materials_out[mname] = {
                "albedo": tex_pkg_to_rel.get(m["albedo_pkg"]) if m["albedo_pkg"] else None,
                "normal": tex_pkg_to_rel.get(m["normal_pkg"]) if m["normal_pkg"] else None,
                "orm": tex_pkg_to_rel.get(m["orm_pkg"]) if m["orm_pkg"] else None,
                "emissive": tex_pkg_to_rel.get(m["emissive_pkg"]) if m["emissive_pkg"] else None,
                "base_color": m["base_color"],
                "roughness": m["roughness"],
                "metallic": m["metallic"],
                "emissive_color": m["emissive_color"],
                "two_sided": m["two_sided"],
                "alpha_masked": m["alpha_masked"],
            }

    # 3. Cook new grass/rock StaticMeshes -> scene/meshes/<mid>.fpm
    meshes_dir = scene_dir / "meshes"
    meshes_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    if new_mesh_pkgs:
        print(f"Cooking {len(new_mesh_pkgs)} new AutoLandscape grass/rock StaticMeshes...", file=sys.stderr, flush=True)
    for pk in new_mesh_pkgs:
        mid = pkg_to_mid[pk]
        lp = store.load(pk)
        fpm_bytes, tris, verts, uv, mat_ids, mat_pkgs = cook_static_mesh_bytes(lp, bulk_decoder, mat_pkg_to_id)
        sec = validate_mesh(fpm_bytes, {"vertices": verts, "triangles": tris, "materials": mat_ids})
        points = memoryview(fpm_bytes)[20 + 12 * sec : 20 + 12 * sec + 32 * verts].cast("f")
        ue_bounds = [[fn(points[axis::8]) for axis in range(3)] for fn in (min, max)]
        del points
        fpm_path = meshes_dir / f"{mid}.fpm"
        publish(fpm_path, fpm_bytes)
        mat_names = [mat_pkg_to_name.get(mpk, "WorldGridMaterial") if mpk else "WorldGridMaterial" for mpk in mat_pkgs]
        meshes_mat_map[str(mid)] = mat_names
        mesh_index[str(mid)] = {
            "id": mid,
            "name": Path(lp.rel_path).stem,
            "file": f"meshes/{mid}.fpm",
            "package": pk,
            "path": lp.rel_path,
            "source_sha256": lp.sha256_hex,
            "sha256": hashlib.sha256(fpm_bytes).hexdigest(),
            "vertices": verts,
            "triangles": tris,
            "sections": sec,
            "uv": uv,
            "materials": mat_ids,
            "material_names": mat_names,
            "bounds_ue_cm": ue_bounds,
            "bounds_fp_m": fp_aabb_from_ue(ue_bounds),
        }
        print(f"  Cooked mesh {mid}: {Path(lp.rel_path).stem} ({verts} verts, {tris} tris)", file=sys.stderr, flush=True)

    if new_mesh_pkgs or brand_new_mat_pkgs:
        publish(
            materials_path,
            json.dumps({"meshes": meshes_mat_map, "materials": materials_out}, sort_keys=True, indent=2, allow_nan=False).encode() + b"\n",
        )
        publish(
            mesh_index_path,
            json.dumps(mesh_index, sort_keys=True, indent=2, allow_nan=False).encode() + b"\n",
        )

    # 4. Finalize grass_layers.json with exact mesh_id, mesh_name, mesh_file, material_names
    layers_final: dict[str, dict] = {}
    for layer_name, ldata in parsed_layers.items():
        vars_clean: list[dict] = []
        for v in ldata["varieties"]:
            mpk = v.pop("mesh_pkg")
            ov_pkgs = v.pop("override_mat_pkgs")
            mid = pkg_to_mid[mpk]
            mrec = mesh_index[str(mid)]
            mat_names = list(mrec["material_names"])
            if ov_pkgs:
                for s_i, omp in enumerate(ov_pkgs):
                    if omp and omp in mat_pkg_to_name and s_i < len(mat_names):
                        mat_names[s_i] = mat_pkg_to_name[omp]
            vars_clean.append({
                "index": v["index"],
                "mesh_id": mid,
                "mesh_name": mrec["name"],
                "mesh_file": mrec["file"],
                "source_mesh": v["source_mesh"],
                "material_names": mat_names,
                "density": v["density"],
                "density_quality": v["density_quality"],
                "scaling": v["scaling"],
                "min_scale": v["min_scale"],
                "max_scale": v["max_scale"],
                "scale_x_range": v["scale_x_range"],
                "scale_y_range": v["scale_y_range"],
                "scale_z_range": v["scale_z_range"],
                "start_cull_distance_cm": v["start_cull_distance_cm"],
                "end_cull_distance_cm": v["end_cull_distance_cm"],
                "start_cull_distance_m": v["start_cull_distance_m"],
                "end_cull_distance_m": v["end_cull_distance_m"],
                "use_grid": v["use_grid"],
                "placement_jitter": v["placement_jitter"],
                "random_rotation": v["random_rotation"],
                "align_to_surface": v["align_to_surface"],
                "cast_dynamic_shadow": v["cast_dynamic_shadow"],
            })
        layers_final[layer_name] = {
            "name": layer_name,
            "source_asset": ldata["source_asset"],
            "varieties": vars_clean,
        }

    extra_meshes_out: dict[str, dict] = {}
    for pk in extra_mesh_pkgs:
        mid = pkg_to_mid[pk]
        mrec = mesh_index[str(mid)]
        extra_meshes_out[mrec["name"]] = {
            "mesh_id": mid,
            "mesh_name": mrec["name"],
            "mesh_file": mrec["file"],
            "source_mesh": _canonical_game_asset_path(store, pk),
            "material_names": list(mrec["material_names"]),
        }

    grass_out = {
        "schema": "foreplay.mst_grass_layers/1",
        "layers": layers_final,
        "extra_meshes": extra_meshes_out,
    }
    publish(
        scene_dir / "grass_layers.json",
        json.dumps(grass_out, sort_keys=True, indent=2, allow_nan=False).encode() + b"\n",
    )
    return grass_out


def _read_niagara_param_data_bytes(lp: LoadedPkg, pd_prop: dict) -> bytes:
    """Read raw ParameterData bytes from a Niagara ParameterStore property (inline list or binary_array)."""
    val = pd_prop.get("value")
    if isinstance(val, list):
        return bytes(val)
    off = pd_prop["offset"]
    sz = pd_prop["size"]
    cnt = struct.unpack_from("<i", lp.raw, off)[0]
    require(0 <= cnt <= sz - 4, f"bad_niagara_param_data:{cnt}:{sz}")
    return lp.raw[off + 4 : off + 4 + cnt]


def _decode_niagara_param_store(
    lp: LoadedPkg,
    d: SurfaceDecoder,
    spo_prop: dict,
    pdata_bytes: bytes,
) -> list[tuple[str, str, object]]:
    """Decode UE 5.9 FNiagaraParameterStore SortedParameterOffsets + ParameterData."""
    off = spo_prop["offset"]
    sz = spo_prop["size"]
    r = Reader(lp.raw, off, off + sz)
    cnt = r.i()
    out: list[tuple[str, str, object]] = []
    for _ in range(cnt):
        sym = d.name(r)
        tprops = values({"properties": d.properties(r)})
        p_off = r.i()
        type_idx = tprops.get("ClassStructOrEnum", 0)
        type_name = lp.imports[-type_idx - 1][3] if isinstance(type_idx, int) and type_idx < 0 else str(type_idx)
        val: object = None
        if 0 <= p_off < len(pdata_bytes):
            if type_name in ("NiagaraFloat", "Float", "float") and p_off + 4 <= len(pdata_bytes):
                f = struct.unpack_from("<f", pdata_bytes, p_off)[0]
                if math.isfinite(f):
                    val = round(float(f), 6)
            elif (type_name in ("NiagaraInt32", "Int32", "int32") or "Enum" in type_name or type_name.startswith("E")) and p_off + 4 <= len(pdata_bytes):
                val = int(struct.unpack_from("<i", pdata_bytes, p_off)[0])
            elif type_name in ("NiagaraBool", "Bool") and p_off + 4 <= len(pdata_bytes):
                val = struct.unpack_from("<i", pdata_bytes, p_off)[0] != 0
            elif type_name in ("Vector2f", "Vector2D", "FVector2f") and p_off + 8 <= len(pdata_bytes):
                vec = struct.unpack_from("<2f", pdata_bytes, p_off)
                if all(math.isfinite(x) for x in vec):
                    val = [round(float(x), 6) for x in vec]
            elif type_name in ("Vector3f", "Vector", "NiagaraPosition", "FVector3f") and p_off + 12 <= len(pdata_bytes):
                vec = struct.unpack_from("<3f", pdata_bytes, p_off)
                if all(math.isfinite(x) for x in vec):
                    val = [round(float(x), 6) for x in vec]
            elif type_name in ("Vector4f", "Vector4", "Quat4f", "Quat", "LinearColor") and p_off + 16 <= len(pdata_bytes):
                vec = struct.unpack_from("<4f", pdata_bytes, p_off)
                if all(math.isfinite(x) for x in vec):
                    val = [round(float(x), 6) for x in vec]
        if val is not None:
            out.append((sym, type_name, val))
    require(r.remaining() == 0, f"niagara_spo_tail:{r.remaining()}")
    return out


def _summarize_niagara_params(
    params: dict[str, object],
    user_params: dict[str, object],
    color_curves: dict[str, dict],
) -> dict:
    """Build concise, strictly binary-extracted numeric summary from decoded Niagara parameters."""
    def _first_match(suffixes: tuple[str, ...]) -> object | None:
        for suf in suffixes:
            s_low = suf.casefold()
            for k, v in sorted(params.items()):
                if k.casefold().endswith(s_low):
                    return v
        return None

    def _all_matching_floats(suffixes: tuple[str, ...]) -> list[float]:
        vals: list[float] = []
        for k, v in sorted(params.items()):
            kl = k.casefold()
            if isinstance(v, (int, float)) and not isinstance(v, bool) and any(kl.endswith(s.casefold()) for s in suffixes):
                vals.append(float(v))
        return vals

    summary: dict[str, object] = {}

    spawn_rates = _all_matching_floats((".spawnrate.spawnrate",))
    if spawn_rates:
        summary["spawn_rate"] = round(max(spawn_rates), 6)
    elif "User.Density" in user_params and isinstance(user_params["User.Density"], (int, float)):
        summary["spawn_rate"] = round(float(user_params["User.Density"]), 6)

    # Instantaneous burst count (e.g. RandomRangeInt001 or User.FishCount)
    burst_mins = _all_matching_floats((".randomrangeint001.minimum",))
    burst_maxs = _all_matching_floats((".randomrangeint001.maximum",))
    if burst_mins and burst_maxs:
        summary["spawn_burst_range"] = [int(min(burst_mins)), int(max(burst_maxs))]
    elif "User.FishCount" in user_params and isinstance(user_params["User.FishCount"], int):
        summary["spawn_burst_count"] = int(user_params["User.FishCount"])

    loop_durs = _all_matching_floats((".emitterstate.loop duration", ".systemstate.loop duration"))
    if loop_durs:
        summary["loop_duration_s"] = round(loop_durs[0], 6)

    life_mins = _all_matching_floats((".lifetime min",))
    life_maxs = _all_matching_floats((".lifetime max",))
    life_single = _all_matching_floats((".initializeparticle.lifetime", ".initializeparticle001.lifetime"))
    if life_mins and life_maxs:
        summary["lifetime_min_s"] = round(min(life_mins), 6)
        summary["lifetime_max_s"] = round(max(life_maxs), 6)
    elif life_single:
        summary["lifetime_min_s"] = round(min(life_single), 6)
        summary["lifetime_max_s"] = round(max(life_single), 6)

    drag_vals = _all_matching_floats((".drag.drag", ".aerodynamicdrag.aerodynamic rotational drag", ".windforce.air resistance"))
    if drag_vals:
        summary["drag"] = round(drag_vals[0], 6)
    rot_drag_vals = _all_matching_floats((".drag.rotational drag", ".aerodynamicdrag.aerodynamic rotational drag"))
    if rot_drag_vals:
        summary["rotational_drag"] = round(rot_drag_vals[0], 6)

    gravs = [
        v for k, v in sorted(params.items())
        if k.casefold().endswith(".gravityforce.gravity") and isinstance(v, list) and len(v) == 3
    ]
    if gravs:
        # Prefer first non-zero gravity vector if multiple emitters exist
        chosen_g = next((g for g in gravs if any(abs(c) > 1e-6 for c in g)), gravs[0])
        summary["gravity_ue_cm_s2"] = chosen_g
        summary["gravity_fp_m_s2"] = [round(c, 6) for c in ue_to_fp_point(chosen_g)]

    dens_buoy = _first_match((".fluids_gas_manager.density bouyancy", ".grid2d_gas_buoyancy.densitybuoyancy"))
    temp_buoy = _first_match((".fluids_gas_manager.temperature bouyancy", ".grid2d_gas_buoyancy.temperaturebuoyancy"))
    if dens_buoy is not None:
        summary["density_buoyancy"] = dens_buoy
    if temp_buoy is not None:
        summary["temperature_buoyancy"] = temp_buoy

    wind_vec = _first_match((".windforce.wind speed", ".grid2d_windforce.winddirection"))
    if wind_vec is not None:
        summary["wind_velocity_ue"] = wind_vec
    wind_scale = _first_match((".windforce.wind speed scale", ".grid2d_windforce.windspeed"))
    if wind_scale is not None:
        summary["wind_speed_scale"] = wind_scale
    speed_lim = _first_match((".solveforcesandvelocity.speed limit",))
    if speed_lim is not None:
        summary["speed_limit_ue_cm_s"] = speed_lim
    cone_axis = _first_match((".addvelocityincone.cone axis",))
    if cone_axis is not None:
        summary["velocity_cone_axis_ue"] = cone_axis
    cone_angle = _first_match((".addvelocityincone.cone angle",))
    if cone_angle is not None:
        summary["velocity_cone_angle_deg"] = cone_angle
    if "User.Speed" in user_params:
        summary["user_speed"] = user_params["User.Speed"]

    sz_mins = _all_matching_floats((".uniform sprite size min",))
    sz_maxs = _all_matching_floats((".uniform sprite size max",))
    if sz_mins and sz_maxs:
        summary["sprite_size_min_cm"] = round(min(sz_mins), 6)
        summary["sprite_size_max_cm"] = round(max(sz_maxs), 6)

    ms_mins = _all_matching_floats((".mesh uniform scale min",))
    ms_maxs = _all_matching_floats((".mesh uniform scale max",))
    if ms_mins and ms_maxs:
        summary["mesh_scale_min"] = round(min(ms_mins), 6)
        summary["mesh_scale_max"] = round(max(ms_maxs), 6)
    elif "User.Scale_Min" in user_params and "User.Scale_Max" in user_params:
        summary["scale_min"] = user_params["User.Scale_Min"]
        summary["scale_max"] = user_params["User.Scale_Max"]

    colors = [
        (k, v) for k, v in sorted(params.items())
        if (k.casefold().endswith(".initializeparticle.color") or k.casefold().endswith(".initializeparticle001.color"))
        and isinstance(v, list) and len(v) == 4
    ]
    if colors:
        # Prefer first non-white color if multiple emitters exist
        chosen_c = next((v for _, v in colors if v != [1.0, 1.0, 1.0, 1.0]), colors[0][1])
        summary["color_rgba"] = chosen_c
    if color_curves:
        summary["color_curves"] = color_curves

    return summary


def extract_niagara_specs(store: PackageStore, scene_dir: Path) -> dict:
    """Binary-extract real Niagara system parameters from all 5 target UE 5.9 `.uasset` files."""
    print(f"Extracting {len(NIAGARA_SYSTEM_ASSETS)} UE 5.9 Niagara system specs...", file=sys.stderr, flush=True)
    systems_out: dict[str, dict] = {}

    for sys_name, sys_asset in NIAGARA_SYSTEM_ASSETS:
        lp = store.load(sys_asset)
        d = SurfaceDecoder(lp.pkg)
        h = lp.header_bytes
        d.header(h)

        emitters: list[str] = []
        renderers: list[dict] = []
        all_params: dict[str, object] = {}
        user_params: dict[str, object] = {}
        color_curves: dict[str, dict] = {}

        for j, exp in enumerate(lp.pkg["exports"], 1):
            ec = object_class(lp.pkg, exp[0])
            exp_name = exp[3]
            if ec not in (
                "NiagaraSystem",
                "NiagaraEmitter",
                "NiagaraScript",
                "NiagaraDataInterfaceColorCurve",
            ) and "RendererProperties" not in ec:
                continue

            es, ea, eb, _ = export_range(h, d, j)
            raw_props = properties(d, Reader(lp.raw, es + ea, es + eb), point_data=True)
            op = values({"properties": raw_props})

            if ec == "NiagaraEmitter":
                ename = str(op.get("UniqueEmitterName") or exp_name)
                if ename not in emitters:
                    emitters.append(ename)
            elif "RendererProperties" in ec:
                mat_pkg = ipack(lp.imports, op.get("Material")) if isinstance(op.get("Material"), int) else ""
                mesh_pkgs = [
                    ipack(lp.imports, values(m).get("Mesh"))
                    for m in op.get("Meshes", [])
                    if isinstance(values(m).get("Mesh"), int)
                ]
                kind = (
                    "ribbon" if "Ribbon" in ec
                    else "mesh" if "Mesh" in ec
                    else "light" if "Light" in ec
                    else "sprite"
                )
                renderers.append({
                    "type": kind,
                    "class": ec,
                    "material": _canonical_game_asset_path(store, mat_pkg) if mat_pkg else None,
                    "meshes": [_canonical_game_asset_path(store, mp) for mp in mesh_pkgs if mp],
                })
            elif ec == "NiagaraDataInterfaceColorCurve":
                lut = op.get("ShaderLUT", [])
                if isinstance(lut, list) and len(lut) >= 4:
                    n = len(lut) // 4
                    sample_indices = sorted({0, n // 4, n // 2, (3 * n) // 4, n - 1})
                    samples = [
                        [round(float(lut[si * 4 + c]), 6) for c in range(4)]
                        for si in sample_indices
                    ]
                    if exp_name not in color_curves:
                        color_curves[exp_name] = {
                            "num_samples": n,
                            "samples_rgba": samples,
                        }
            elif ec in ("NiagaraScript", "NiagaraSystem"):
                for prop in raw_props:
                    if prop["name"] in ("RapidIterationParameters", "ExposedParameters"):
                        subs = prop.get("value", {}).get("properties", [])
                        spo = next((s for s in subs if s["name"] == "SortedParameterOffsets"), None)
                        pd = next((s for s in subs if s["name"] == "ParameterData"), None)
                        if spo and pd:
                            pb = _read_niagara_param_data_bytes(lp, pd)
                            for sym, _tname, val in _decode_niagara_param_store(lp, d, spo, pb):
                                all_params[sym] = val
                                if sym.startswith("User."):
                                    user_params[sym] = val

        # Determine primary renderer hint (sprite / ribbon / mesh)
        renderer_types = [r["type"] for r in renderers]
        if "ribbon" in renderer_types:
            renderer_hint = "ribbon"
        elif "mesh" in renderer_types and "sprite" not in renderer_types:
            renderer_hint = "mesh"
        elif "sprite" in renderer_types:
            renderer_hint = "sprite"
        else:
            renderer_hint = renderer_types[0] if renderer_types else "sprite"

        summary = _summarize_niagara_params(all_params, user_params, color_curves)
        systems_out[sys_name] = {
            "name": sys_name,
            "source_asset": _canonical_game_asset_path(store, lp.pkg_name),
            "renderer_hint": renderer_hint,
            "emitters": emitters,
            "renderers": renderers,
            "summary": summary,
            "user_parameters": dict(sorted(user_params.items())),
            "parameters": dict(sorted(all_params.items())),
        }
        print(
            f"  Niagara {sys_name}: {len(all_params)} params, emitters={emitters}, hint={renderer_hint}",
            file=sys.stderr,
            flush=True,
        )

    out_doc = {
        "schema": "foreplay.mst_niagara_specs/1",
        "systems": systems_out,
    }
    publish(
        scene_dir / "niagara_specs.json",
        json.dumps(out_doc, sort_keys=True, indent=2, allow_nan=False).encode() + b"\n",
    )
    return out_doc


def extract_extras(
    store: PackageStore,
    bulk_decoder: BulkDecoder,
    scene_dir: Path,
    resume: bool = False,
) -> dict:
    """Run all 3 extras stages: landscape PBR textures, grass layers/meshes, and Niagara specs."""
    lm = extract_landscape_materials(store, bulk_decoder, scene_dir, resume=resume)
    gl = extract_grass_layers_and_meshes(store, bulk_decoder, scene_dir, resume=resume)
    ns = extract_niagara_specs(store, scene_dir)
    return {
        "landscape_materials": len(lm),
        "grass_layers": len(gl["layers"]),
        "niagara_systems": len(ns["systems"]),
    }


# ---------------------------------------------------------------------------
# Offline Verifier & Main Extraction Pipeline
# ---------------------------------------------------------------------------

def verify_scene(scene_dir: Path) -> dict:
    """Verify all cooked meshes, textures, materials.json, mesh-index.json, world.json, and landscapes."""
    mesh_index_path = scene_dir / "mesh-index.json"
    materials_path = scene_dir / "materials.json"
    world_path = scene_dir / "world.json"
    require(mesh_index_path.is_file() and materials_path.is_file() and world_path.is_file(), "missing_scene_manifests")

    mesh_index = json.loads(mesh_index_path.read_bytes())
    materials_json = json.loads(materials_path.read_bytes())
    world = json.loads(world_path.read_bytes())

    require(len(mesh_index) > 0, "zero_meshes_extracted")
    mesh_stats = Counter()
    seen_stems = set()
    for mid_str, row in mesh_index.items():
        fpm_path = scene_dir / row["file"]
        require(fpm_path.is_file() and not fpm_path.is_symlink(), f"missing_fpm:{row['file']}")
        raw = fpm_path.read_bytes()
        require(hashlib.sha256(raw).hexdigest() == row["sha256"], f"fpm_sha_mismatch:{mid_str}")
        sec = validate_mesh(raw, row)
        require(0 < row["vertices"] <= MAX_FPM_VERTS and 0 < row["triangles"] * 3 <= MAX_FPM_INDICES, f"oversized_fpm:{mid_str}")
        seen_stems.add(row["name"])
        mesh_stats.update(meshes=1, vertices=row["vertices"], triangles=row["triangles"], sections=sec, bytes=len(raw))

    for cave_part in ("SM_Cave_Part_01", "SM_Cave_Part_02", "SM_Cave_Part_03"):
        require(cave_part in seen_stems, f"missing_cave_part:{cave_part}")

    # Verify materials.json schema & PNG textures
    require(set(materials_json.keys()) >= {"meshes", "materials"}, "bad_materials_keys")
    require(set(materials_json["meshes"].keys()) == set(mesh_index.keys()), "materials_mesh_coverage")
    mat_defs = materials_json["materials"]
    for mid_str, mnames in materials_json["meshes"].items():
        for mn in mnames:
            require(mn in mat_defs, f"missing_mat_def:{mid_str}:{mn}")

    checked_pngs: set[str] = set()
    for mname, mdef in mat_defs.items():
        for slot in ("albedo", "normal", "orm", "emissive"):
            rel = mdef[slot]
            if rel is not None:
                p = scene_dir / rel
                require(p.is_file() and not p.is_symlink(), f"missing_tex_png:{mname}:{rel}")
                if rel not in checked_pngs:
                    verify_png_bytes(p.read_bytes(), MAX_PNG_DIM)
                    checked_pngs.add(rel)
        require(len(mdef["base_color"]) == 4 and len(mdef["emissive_color"]) == 3, f"bad_mat_colors:{mname}")
        require(isinstance(mdef["two_sided"], bool) and isinstance(mdef["alpha_masked"], bool), f"bad_mat_flags:{mname}")
    disk_pngs = {f"textures/{p.name}" for p in (scene_dir / "textures").iterdir() if not p.name.startswith(".") and p.is_file()}
    require(disk_pngs == checked_pngs, f"unreferenced_or_missing_pngs:{len(disk_pngs)}!={len(checked_pngs)}")
    require(len(checked_pngs) > 0, "zero_png_textures")

    # Verify world.json across all 3 maps
    maps = world["maps"]
    require(set(maps.keys()) == {"main_menu_cave", "cave_small", "mst_pro_island"}, "missing_target_maps")
    map_summary: dict[str, dict] = {}
    for mkey, mdata in maps.items():
        insts = mdata["instances"]
        require(len(insts) > 0, f"zero_instances_in_map:{mkey}")
        for inst in insts:
            mid_str = str(inst["mesh_id"])
            require(mid_str in mesh_index, f"broken_mesh_id:{mkey}:{mid_str}")
            require(inst["role"] in ALLOWED_ROLES, f"invalid_role:{inst['role']}")
            require(len(inst["world_pos"]) == 3 and all(map(math.isfinite, inst["world_pos"])), "bad_world_pos")
            mat_fp = inst["matrix_fp"]
            require(len(mat_fp) == 4 and all(len(c) == 4 and all(map(math.isfinite, c)) for c in mat_fp), "bad_matrix_fp")
            for ov in inst.get("material_overrides", []):
                if ov is not None:
                    require(ov in mat_defs, f"missing_override_mat:{ov}")
        if mdata.get("landscape") is not None:
            lnd = mdata["landscape"]
            lpath = scene_dir / lnd["file"]
            require(lpath.is_file() and lpath.stat().st_size == lnd["width"] * lnd["height"] * 4, f"bad_landscape_f32:{mkey}")
        map_summary[mkey] = {
            "instances": len(insts),
            "lights": len(mdata["lights"]),
            "water_level_y": mdata["water_level_y"],
            "has_landscape": mdata.get("landscape") is not None,
        }

    out_summary: dict = {
        "meshes": dict(mesh_stats),
        "materials": len(mat_defs),
        "textures_png": len(checked_pngs),
        "maps": map_summary,
    }

    # Verify landscape_materials.json + textures/ground/*.png if present
    lm_path = scene_dir / "landscape_materials.json"
    if lm_path.is_file():
        lm_json = json.loads(lm_path.read_bytes())
        require(len(lm_json) >= len(LANDSCAPE_GROUND_TEXTURES), f"missing_ground_textures:{len(lm_json)}")
        checked_ground: set[str] = set()
        for slot_key, entry in lm_json.items():
            rel = entry["file"]
            require(rel.startswith("textures/ground/") and rel.endswith(".png"), f"bad_ground_rel:{slot_key}:{rel}")
            gp = scene_dir / rel
            require(gp.is_file() and not gp.is_symlink(), f"missing_ground_png:{slot_key}:{rel}")
            raw_png = gp.read_bytes()
            require(len(raw_png) > 0, f"empty_ground_png:{slot_key}")
            verify_png_bytes(raw_png, MAX_PNG_DIM)
            w, h = _png_dimensions(raw_png)
            require(entry["width"] == w and entry["height"] == h, f"ground_dim_mismatch:{slot_key}")
            require(str(entry.get("source_asset", "")).startswith("/Game/"), f"bad_ground_source:{slot_key}")
            checked_ground.add(rel)
        ground_dir = scene_dir / "textures" / "ground"
        disk_ground = {f"textures/ground/{p.name}" for p in ground_dir.iterdir() if not p.name.startswith(".") and p.is_file()}
        require(disk_ground == checked_ground, f"unreferenced_or_missing_ground_pngs:{len(disk_ground)}!={len(checked_ground)}")
        out_summary["landscape_materials"] = {
            "count": len(lm_json),
            "slots": sorted(lm_json.keys()),
        }

    # Verify grass_layers.json if present
    gl_path = scene_dir / "grass_layers.json"
    if gl_path.is_file():
        gl_json = json.loads(gl_path.read_bytes())
        layers = gl_json.get("layers", {})
        expected_layers = {name for name, _ in GRASS_LAYER_ASSETS}
        require(set(layers.keys()) == expected_layers, f"missing_grass_layers:{set(layers.keys())}")
        total_varieties = 0
        for lname, ldata in layers.items():
            vars_list = ldata.get("varieties", [])
            require(len(vars_list) > 0, f"empty_grass_layer:{lname}")
            for v in vars_list:
                mid_str = str(v["mesh_id"])
                require(mid_str in mesh_index, f"broken_grass_mesh_id:{lname}:{mid_str}")
                require(mesh_index[mid_str]["file"] == v["mesh_file"], f"grass_mesh_file_mismatch:{lname}:{mid_str}")
                for mn in v["material_names"]:
                    require(mn in mat_defs, f"missing_grass_mat:{lname}:{mn}")
                require(math.isfinite(v["density"]) and v["density"] > 0.0, f"bad_grass_density:{lname}")
                require(len(v["min_scale"]) == 3 and len(v["max_scale"]) == 3, f"bad_grass_scale:{lname}")
                total_varieties += 1
        for em_name, em in gl_json.get("extra_meshes", {}).items():
            mid_str = str(em["mesh_id"])
            require(mid_str in mesh_index, f"broken_extra_grass_mesh:{em_name}:{mid_str}")
        out_summary["grass_layers"] = {
            "layers": len(layers),
            "varieties": total_varieties,
            "extra_meshes": len(gl_json.get("extra_meshes", {})),
        }

    # Verify niagara_specs.json if present
    ns_path = scene_dir / "niagara_specs.json"
    if ns_path.is_file():
        ns_json = json.loads(ns_path.read_bytes())
        systems = ns_json.get("systems", {})
        expected_sys = {name for name, _ in NIAGARA_SYSTEM_ASSETS}
        require(set(systems.keys()) == expected_sys, f"missing_niagara_systems:{set(systems.keys())}")
        param_counts: dict[str, int] = {}
        for sname, sdata in systems.items():
            require(str(sdata.get("source_asset", "")).startswith("/Game/"), f"bad_niagara_source:{sname}")
            require(sdata.get("renderer_hint") in ("sprite", "ribbon", "mesh", "light"), f"bad_niagara_hint:{sname}")
            require(len(sdata.get("emitters", [])) > 0, f"empty_niagara_emitters:{sname}")
            require(len(sdata.get("parameters", {})) > 0, f"empty_niagara_params:{sname}")
            param_counts[sname] = len(sdata["parameters"])
        out_summary["niagara_specs"] = {
            "systems": len(systems),
            "param_counts": param_counts,
        }

    return out_summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_UE_ROOT, help="Read-only HyperMultiplayerSurvivalT project root.")
    parser.add_argument("--engine-content", type=Path, default=DEFAULT_ENGINE_CONTENT, help="Read-only UE 5.9 Engine Content fallback.")
    parser.add_argument("--codec", type=Path, default=None, help="Optional foreplay-surface-codec binary.")
    parser.add_argument("--scene-dir", type=Path, default=SCENE_DIR, help="Output scene directory.")
    parser.add_argument("--resume", action="store_true", help="Reuse digest-matched cooked .fpm/.png files.")
    parser.add_argument("--extras-only", action="store_true", help="Fast stage: extract only AutoLandscape ground textures, 4 grass layers/meshes, and 5 Niagara specs.")
    parser.add_argument("--verify", action="store_true", help="Verify extracted scene outputs offline (or after --extras-only).")
    args = parser.parse_args()

    require(sys.byteorder == "little", "little_endian_required")
    scene_dir = args.scene_dir.resolve()
    require(scene_dir.is_relative_to(ARCHIVE.resolve()) and not scene_dir.is_symlink(), "unsafe_scene_dir")

    if args.extras_only:
        root = args.root.expanduser().resolve()
        require(root.is_dir(), f"missing_ue_root:{root}")
        codec = discover_codec(args.codec)
        oodle = discover_oodle()
        bulk_decoder = BulkDecoder(codec, oodle)
        print("Indexing UE 5.9 MST Pro Content (extras-only)...", file=sys.stderr, flush=True)
        store = PackageStore(root, args.engine_content)
        extract_extras(store, bulk_decoder, scene_dir, resume=args.resume)
    elif not args.verify:
        root = args.root.expanduser().resolve()
        require(root.is_dir(), f"missing_ue_root:{root}")
        codec = discover_codec(args.codec)
        oodle = discover_oodle()
        bulk_decoder = BulkDecoder(codec, oodle)

        meshes_dir = scene_dir / "meshes"
        textures_dir = scene_dir / "textures"
        scene_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        meshes_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        textures_dir.mkdir(parents=True, exist_ok=True, mode=0o700)

        print("Indexing UE 5.9 MST Pro Content...", file=sys.stderr, flush=True)
        store = PackageStore(root, args.engine_content)
        bp_mgr = MstBlueprints(store)

        # 1. Parse all 3 target maps + 157 LI_Cave_Small ExternalActors
        raw_maps: dict[str, dict] = {}
        for mkey, rel_umap in TARGET_MAPS.items():
            print(f"Parsing map `{mkey}`...", file=sys.stderr, flush=True)
            files = [store.content_root / rel_umap]
            if mkey == "cave_small":
                ext_root = store.content_root / "__ExternalActors__" / CAVE_EXTERNAL_DIR
                files.extend(sorted(ext_root.rglob("*.uasset")))
            raw_maps[mkey] = collect_package_actors(store, bp_mgr, files, is_umap=True)

        # Expand LevelInstances per map
        expanded_maps: dict[str, dict] = {}
        all_mesh_pkgs: set[str] = set()
        all_override_mat_pkgs: set[str] = set()
        for mkey in TARGET_MAPS:
            insts, lights, land, water_zs = expand_level_instances(raw_maps, mkey)
            for inst in insts:
                all_mesh_pkgs.add(inst["mesh_pkg"])
                for mp in inst["override_mats"]:
                    if mp:
                        all_override_mat_pkgs.add(mp)
            expanded_maps[mkey] = {
                "instances": insts,
                "lights": lights,
                "landscape": land,
                "water_zs": water_zs,
                "cameras": raw_maps[mkey]["cameras"],
                "starts": raw_maps[mkey]["starts"],
            }

        # 2. Discover materials referenced by all referenced StaticMeshes
        sorted_mesh_pkgs = sorted(all_mesh_pkgs)
        mesh_pkg_to_id = {pk: idx for idx, pk in enumerate(sorted_mesh_pkgs, 1)}

        mesh_mat_pkgs: dict[str, list[str]] = {}
        all_mat_pkgs: set[str] = set(all_override_mat_pkgs)
        for pk in sorted_mesh_pkgs:
            lp = store.load(pk)
            d = SurfaceDecoder(lp.pkg)
            h = lp.header_bytes
            d.header(h)
            idx = next(j for j, e in enumerate(lp.pkg["exports"], 1) if object_class(lp.pkg, e[0]) == "StaticMesh")
            s, a, b, _ = export_range(h, d, idx)
            props = values({"properties": properties(d, Reader(lp.raw, s + a, s + b), point_data=True)})
            mpkgs: list[str] = []
            for mat in props.get("StaticMaterials", []):
                mi = values(mat).get("MaterialInterface")
                mpk = ipack(lp.imports, mi) if isinstance(mi, int) and mi < 0 else ""
                if mpk and store.resolve_path(mpk) is not None:
                    all_mat_pkgs.add(mpk)
                    mpkgs.append(mpk)
                else:
                    mpkgs.append("")
            mesh_mat_pkgs[pk] = mpkgs

        sorted_mat_pkgs = sorted(all_mat_pkgs)
        mat_pkg_to_id = {pk: idx for idx, pk in enumerate(sorted_mat_pkgs, 1)}

        # 3. Cook ONLY referenced StaticMeshes -> scene/meshes/<mesh_id>.fpm
        prev_mesh_index: dict[str, dict] = {}
        mesh_index_path = scene_dir / "mesh-index.json"
        if args.resume and mesh_index_path.is_file():
            try:
                prev_mesh_index = json.loads(mesh_index_path.read_bytes())
            except Exception:
                prev_mesh_index = {}

        print(f"Cooking {len(sorted_mesh_pkgs)} referenced StaticMeshes...", file=sys.stderr, flush=True)
        mesh_records_raw: dict[int, dict] = {}
        for pk in sorted_mesh_pkgs:
            mid = mesh_pkg_to_id[pk]
            lp = store.load(pk)
            fpm_path = meshes_dir / f"{mid}.fpm"
            old = prev_mesh_index.get(str(mid), {})
            if (
                args.resume
                and old.get("package") == pk
                and old.get("source_sha256") == lp.sha256_hex
                and fpm_path.is_file()
                and not fpm_path.is_symlink()
            ):
                raw_fpm = fpm_path.read_bytes()
                expected_mat_ids = [mat_pkg_to_id.get(mpk, 0) if mpk else 0 for mpk in mesh_mat_pkgs[pk]]
                if (
                    old.get("materials") == expected_mat_ids
                    and hashlib.sha256(raw_fpm).hexdigest() == old.get("sha256")
                    and 0 < old.get("vertices", 0) <= MAX_FPM_VERTS
                    and 0 < old.get("triangles", 0) * 3 <= MAX_FPM_INDICES
                ):
                    validate_mesh(raw_fpm, old)
                    mesh_records_raw[mid] = {**old, "material_ids": expected_mat_ids, "material_pkgs": mesh_mat_pkgs[pk]}
                    continue

            fpm_bytes, tris, verts, uv, mat_ids, mat_pkgs = cook_static_mesh_bytes(lp, bulk_decoder, mat_pkg_to_id)
            sec = validate_mesh(fpm_bytes, {"vertices": verts, "triangles": tris, "materials": mat_ids})
            points = memoryview(fpm_bytes)[20 + 12 * sec : 20 + 12 * sec + 32 * verts].cast("f")
            ue_bounds = [[fn(points[axis::8]) for axis in range(3)] for fn in (min, max)]
            del points
            publish(fpm_path, fpm_bytes)
            mesh_records_raw[mid] = {
                "id": mid,
                "name": Path(lp.rel_path).stem,
                "file": f"meshes/{mid}.fpm",
                "package": pk,
                "path": lp.rel_path,
                "source_sha256": lp.sha256_hex,
                "sha256": hashlib.sha256(fpm_bytes).hexdigest(),
                "vertices": verts,
                "triangles": tris,
                "sections": sec,
                "uv": uv,
                "materials": mat_ids,
                "material_ids": mat_ids,
                "material_pkgs": mat_pkgs,
                "bounds_ue_cm": ue_bounds,
                "bounds_fp_m": fp_aabb_from_ue(ue_bounds),
            }

        # 4. Resolve Materials & Decode referenced PBR Texture2Ds
        print(f"Resolving {len(sorted_mat_pkgs)} Materials...", file=sys.stderr, flush=True)
        resolved_mats, used_textures = resolve_referenced_materials(store, all_mat_pkgs, mat_pkg_to_id)
        sorted_tex_pkgs = sorted(used_textures)
        tex_pkg_to_id = {tpk: idx for idx, tpk in enumerate(sorted_tex_pkgs, 1)}
        tex_pkg_to_rel = {tpk: f"textures/{tid}.png" for tpk, tid in tex_pkg_to_id.items()}

        print(f"Decoding {len(sorted_tex_pkgs)} referenced PBR Texture2Ds...", file=sys.stderr, flush=True)
        expected_tex_files: set[str] = set()
        if sorted_tex_pkgs:
            prev_tex_meta: dict[str, dict] = {}
            tex_manifest_path = scene_dir / "texture-cache.json"
            if args.resume and tex_manifest_path.is_file():
                try:
                    prev_tex_meta = json.loads(tex_manifest_path.read_bytes())
                except Exception:
                    prev_tex_meta = {}

            todo_tex: list[str] = []
            reused_tex = 0
            new_tex_meta: dict[str, dict] = {}
            for tpk in sorted_tex_pkgs:
                rel = tex_pkg_to_rel[tpk]
                fname = Path(rel).name
                expected_tex_files.add(fname)
                out_p = scene_dir / rel
                tlp = store.load(tpk)
                old_t = prev_tex_meta.get(rel, {})
                roles = sorted(used_textures[tpk])
                as_linear = bool(roles) and all(r in ("normal", "orm") for r in roles)
                if (
                    args.resume
                    and old_t.get("source_sha256") == tlp.sha256_hex
                    and old_t.get("as_linear") == as_linear
                    and out_p.is_file()
                    and not out_p.is_symlink()
                ):
                    raw_png = out_p.read_bytes()
                    if hashlib.sha256(raw_png).hexdigest() == old_t.get("sha256"):
                        new_tex_meta[rel] = old_t
                        reused_tex += 1
                        continue
                todo_tex.append(tpk)

            if todo_tex:
                def _decode_job(tpk: str) -> tuple[str, bytes, bool, str]:
                    roles = used_textures[tpk]
                    as_linear = bool(roles) and all(r in ("normal", "orm") for r in roles)
                    tlp = store.load(tpk)
                    return tpk, decode_texture2d_png(tlp, bulk_decoder, as_linear), as_linear, tlp.sha256_hex

                with ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 4)) as pool:
                    for idx_t, (tpk, png_bytes, as_linear, src_sha) in enumerate(pool.map(_decode_job, todo_tex), 1):
                        rel = tex_pkg_to_rel[tpk]
                        publish(scene_dir / rel, png_bytes)
                        new_tex_meta[rel] = {
                            "source_sha256": src_sha,
                            "sha256": hashlib.sha256(png_bytes).hexdigest(),
                            "as_linear": as_linear,
                        }
                        if idx_t % 50 == 0 or idx_t == len(todo_tex):
                            print(f"  Decoded {idx_t}/{len(todo_tex)} PNGs ({reused_tex} reused)", file=sys.stderr, flush=True)
            publish(tex_manifest_path, json.dumps(new_tex_meta, sort_keys=True).encode())

        for item in textures_dir.iterdir():
            if not item.is_symlink() and item.is_file() and item.name not in expected_tex_files:
                item.unlink()

        # Assign unique <mat_name> keys cleanly
        stem_counts = Counter(m["stem"] for m in resolved_mats.values())
        mat_pkg_to_name: dict[str, str] = {}
        materials_out: dict[str, dict] = {}
        for mpk, m in sorted(resolved_mats.items()):
            mname = m["stem"] if stem_counts[m["stem"]] == 1 else f"{m['stem']}@{m['id']}"
            mat_pkg_to_name[mpk] = mname
            materials_out[mname] = {
                "albedo": tex_pkg_to_rel.get(m["albedo_pkg"]) if m["albedo_pkg"] else None,
                "normal": tex_pkg_to_rel.get(m["normal_pkg"]) if m["normal_pkg"] else None,
                "orm": tex_pkg_to_rel.get(m["orm_pkg"]) if m["orm_pkg"] else None,
                "emissive": tex_pkg_to_rel.get(m["emissive_pkg"]) if m["emissive_pkg"] else None,
                "base_color": m["base_color"],
                "roughness": m["roughness"],
                "metallic": m["metallic"],
                "emissive_color": m["emissive_color"],
                "two_sided": m["two_sided"],
                "alpha_masked": m["alpha_masked"],
            }

        # Fallback default material only if not already provided by UE Engine WorldGridMaterial
        if "WorldGridMaterial" not in materials_out:
            materials_out["WorldGridMaterial"] = {
                "albedo": None,
                "normal": None,
                "orm": None,
                "emissive": None,
                "base_color": [0.5, 0.5, 0.5, 1.0],
                "roughness": 0.5,
                "metallic": 0.0,
                "emissive_color": [0.0, 0.0, 0.0],
                "two_sided": False,
                "alpha_masked": False,
            }

        meshes_mat_map: dict[str, list[str]] = {}
        mesh_index_out: dict[str, dict] = {}
        for mid, rec in sorted(mesh_records_raw.items()):
            mat_names = [mat_pkg_to_name.get(mpk, "WorldGridMaterial") if mpk else "WorldGridMaterial" for mpk in rec["material_pkgs"]]
            meshes_mat_map[str(mid)] = mat_names
            mesh_index_out[str(mid)] = {
                "id": rec["id"],
                "name": rec["name"],
                "file": rec["file"],
                "package": rec["package"],
                "path": rec["path"],
                "source_sha256": rec["source_sha256"],
                "sha256": rec["sha256"],
                "vertices": rec["vertices"],
                "triangles": rec["triangles"],
                "sections": rec["sections"],
                "uv": rec["uv"],
                "materials": rec["material_ids"],
                "material_names": mat_names,
                "bounds_ue_cm": rec["bounds_ue_cm"],
                "bounds_fp_m": rec["bounds_fp_m"],
            }

        publish(
            scene_dir / "materials.json",
            json.dumps({"meshes": meshes_mat_map, "materials": materials_out}, sort_keys=True, indent=2, allow_nan=False).encode() + b"\n",
        )
        publish(
            scene_dir / "mesh-index.json",
            json.dumps(mesh_index_out, sort_keys=True, indent=2, allow_nan=False).encode() + b"\n",
        )

        # 5. Build scene/world.json & scene/landscape_<map>.f32
        maps_json: dict[str, dict] = {}
        total_instances = 0
        total_lights = 0
        ident_ue = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0]

        for mkey, emap in expanded_maps.items():
            insts_out = []
            b_min = [math.inf, math.inf, math.inf]
            b_max = [-math.inf, -math.inf, -math.inf]

            for raw_inst in emap["instances"]:
                mid = mesh_pkg_to_id[raw_inst["mesh_pkg"]]
                m_rec = mesh_index_out[str(mid)]
                fp_xform = ue_instance_to_fp(ident_ue, raw_inst["mat_ue"])
                mat_cols = flat_mat4_to_cols(fp_xform["matrix_fp"])
                wpos = [round(float(fp_xform["position_m"][k]), 6) for k in range(3)]
                # Transform mesh AABB corners into world bounds
                mb_min, mb_max = m_rec["bounds_ue_cm"]
                for x in (mb_min[0], mb_max[0]):
                    for y in (mb_min[1], mb_max[1]):
                        for z in (mb_min[2], mb_max[2]):
                            m = raw_inst["mat_ue"]
                            wx = m[0] * x + m[4] * y + m[8] * z + m[12]
                            wy = m[1] * x + m[5] * y + m[9] * z + m[13]
                            wz = m[2] * x + m[6] * y + m[10] * z + m[14]
                            fp = ue_to_fp_point((wx, wy, wz))
                            for a_idx in range(3):
                                b_min[a_idx] = min(b_min[a_idx], fp[a_idx])
                                b_max[a_idx] = max(b_max[a_idx], fp[a_idx])

                ov_names = [
                    mat_pkg_to_name.get(mpk) if mpk else None
                    for mpk in raw_inst["override_mats"]
                ]
                inst_rec: dict = {
                    "mesh_id": mid,
                    "mesh_name": m_rec["name"],
                    "role": raw_inst["role"],
                    "actor_name": raw_inst["actor_name"],
                    "actor_class": raw_inst["actor_class"],
                    "world_pos": wpos,
                    "matrix_fp": mat_cols,
                }
                if any(v is not None for v in ov_names):
                    inst_rec["material_overrides"] = ov_names
                insts_out.append(inst_rec)

            # Landscape
            land_meta = None
            if emap["landscape"] is not None:
                c_lp, c_row, c_off = emap["landscape"]
                l_res = extract_landscape_f32(c_lp, c_row, bulk_decoder, offset_ue_cm=c_off)
                if l_res is not None:
                    l_bytes = l_res.pop("bytes_data")
                    l_fname = f"landscape_{mkey}.f32"
                    publish(scene_dir / l_fname, l_bytes)
                    l_res["file"] = l_fname
                    land_meta = l_res
                    for a_idx in range(3):
                        b_min[a_idx] = min(b_min[a_idx], l_res["bounds_fp_m"]["min"][a_idx])
                        b_max[a_idx] = max(b_max[a_idx], l_res["bounds_fp_m"]["max"][a_idx])

            if not all(math.isfinite(x) for x in b_min):
                b_min, b_max = [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]

            # Lights
            lights_out = []
            for lraw in emap["lights"]:
                wpos = [round(x, 6) for x in ue_to_fp_point(lraw["pos_cm"])]
                fdir = [round(x, 6) for x in ue_to_fp_dir(lraw["fwd_ue"])]
                lights_out.append({
                    "name": lraw["name"],
                    "type": lraw["type"],
                    "world_pos": wpos,
                    "direction_fp": fdir,
                    "color": lraw["color"],
                    "intensity": lraw["intensity"],
                    "radius_m": lraw["radius_m"],
                    "inner_cone_deg": lraw["inner_cone_deg"],
                    "outer_cone_deg": lraw["outer_cone_deg"],
                    "cast_shadows": lraw["cast_shadows"],
                })

            # Spawn pose from CameraActor / PlayerStart / cave framing
            if emap["starts"]:
                st = emap["starts"][0]
                s_pos = ue_to_fp_point(st["pos_cm"])
                s_fwd = ue_to_fp_dir(st["fwd_ue"])
                s_tgt = [s_pos[k] + s_fwd[k] * 12.0 for k in range(3)]
            elif emap["cameras"]:
                cam = next((c for c in emap["cameras"] if "Home" in c["name"]), emap["cameras"][0])
                s_pos = ue_to_fp_point(cam["pos_cm"])
                s_fwd = ue_to_fp_dir(cam["fwd_ue"])
                s_tgt = [s_pos[k] + s_fwd[k] * 12.0 for k in range(3)]
            else:
                # Frame cave_small nicely at the cavern mouth looking toward the cave water pool
                water_y = (emap["water_zs"][0] * 0.01) if emap["water_zs"] else (0.5 * (b_min[1] + b_max[1]))
                s_pos = [-4.0, water_y + 1.4, -0.5]
                s_tgt = [8.5, water_y + 0.4, -3.5]

            water_level_y = round(emap["water_zs"][0] * 0.01, 4) if emap["water_zs"] else None

            total_instances += len(insts_out)
            total_lights += len(lights_out)
            maps_json[mkey] = {
                "name": mkey,
                "source_umap": TARGET_MAPS[mkey],
                "spawn_pos": [round(x, 4) for x in s_pos],
                "spawn_target": [round(x, 4) for x in s_tgt],
                "water_level_y": water_level_y,
                "bounds_fp_m": {
                    "min": [round(x, 4) for x in b_min],
                    "max": [round(x, 4) for x in b_max],
                },
                "landscape": land_meta,
                "lights": lights_out,
                "instances": insts_out,
            }

        world_out = {
            "schema": "foreplay.mst_world/1",
            "coordinate_system": {
                "name": "foreplay_y_up_meters",
                "axis_mapping": "[UE.Y*0.01, UE.Z*0.01, -UE.X*0.01]",
                "matrix_layout": "column_major_4x4",
                "fpm_vertices": "FPUE5MSH vertices are raw UE cm Z-up; convert [UE.Y*0.01, UE.Z*0.01, -UE.X*0.01] before multiplying by matrix_fp",
            },
            "counts": {
                "maps": len(maps_json),
                "meshes": len(mesh_index_out),
                "materials": len(materials_out),
                "textures_png": len(sorted_tex_pkgs),
                "total_instances": total_instances,
                "total_lights": total_lights,
            },
            "maps": maps_json,
        }
        publish(
            scene_dir / "world.json",
            json.dumps(world_out, sort_keys=True, separators=(",", ":"), allow_nan=False).encode(),
        )

        # 6. Run AutoLandscape ground textures, grass layers/meshes, and Niagara specs stage by default
        extract_extras(store, bulk_decoder, scene_dir, resume=args.resume)

    summary = verify_scene(scene_dir)
    print(json.dumps(summary, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
