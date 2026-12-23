#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Additive full-world extractor and offline verifier for Hyper Multiplayer Survival Template Pro [MST] V5.

Extracts everything not yet covered by `ue_extract_mst_scene.py` without breaking
existing `scene/world.json`, `scene/mesh-index.json`, `scene/materials.json`,
or `scene/textures/`:

1. Unplaced `SM_*` & remaining StaticMeshes:
   - Extracts every `StaticMesh` package not already in `scene/mesh-index.json`
     (covering 100% of all `989` `SM_*` `.uasset` files: `214` already in
     `scene/meshes/` + `699` unplaced `SM_*` StaticMeshes + `4` `S_*` StaticMeshes
     + `4` Engine BasicShapes, while explicitly auditing the `76` non-StaticMesh
     `SM_*` packages such as Chaos `GeometryCollection`s and `SoundMix`es).
   - Verifies 100% resolution of StaticMeshes referenced by `DT_Buildables`,
     `DT_Items`, `DT_Farmables`, and `DT_Fishes` (incl. `SM_Fish_Perch`).
   - Outputs `scene/meshes_extra/<id>.fpm` (`FPUE5MSH`),
     `scene/mesh-extra-index.json`, `scene/materials_extra.json`,
     `scene/textures_extra/<tex_id>.png`, and
     `scene/textures_extra/texture-extra-index.json`.

2. Remaining 31 `.umap` maps (`scene/maps_extra.json`):
   - Extracts all remaining 31 `.umap` maps (`LI_Farming`, `LI_Fishing`,
     `LI_Building`, `Map_OMF_Lobby_HOI`, `LI_Mining`, `LI_TreeCutting`,
     `LI_Combat_Framework_Actions`, `Map_Save_WorldPartition` + all 3,721
     `__ExternalActors__`, `LI_Save`, etc.) with actors, transforms in Foreplay
     Y-up meters (`[UE.Y*0.01, UE.Z*0.01, -UE.X*0.01]`), mesh IDs, `PlayerStart`s,
     lights, spawners, signs, `LevelInstance` links, and assembled `LI_Save` /
     `Map_Save_WorldPartition` terrain heightfields (`landscape_li_save.f32`,
     `landscape_map_save_world_partition.f32`).

3. Offline `--verify`:
   - Re-verifies every `.fpm`, `.png`, `.f32`, JSON digest, DataTable coverage,
     `989` `SM_*` audit, and `31`-map (`34` total) completeness with zero UE
     source files or codec binary required.
"""
from __future__ import annotations

import argparse
import array
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import ctypes
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
import zlib

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from ue_city_deep import read_package  # noqa: E402
from ue_city_properties import (  # noqa: E402
    Reader,
    Unsupported,
    decode as decode_package_props,
    nested,
    object_class,
    properties,
    require,
    values,
)
from ue_extract_pbr_textures import (  # noqa: E402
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
from ue_extract_voyager_scene import (  # noqa: E402
    BLUEPRINT_FIELDS,
    LIGHT_COMPONENT_CLASSES,
    compose_ue_chain,
    fp_aabb_from_ue,
    fp_transform_dict,
    mat4_mul_col,
    q_rot_vec,
    trs_to_col_major_mat4,
    ue_instance_to_fp,
    ue_to_fp_dir,
    ue_to_fp_point,
)
from ue_hyper_terrain import bgra_delta, texel  # noqa: E402
from ue_hyper_world import (  # noqa: E402
    BASE,
    IDENTITY,
    ONE,
    atomic,
    attrs,
    decode_instances,
    native_tail,
    ordered_actors,
    simple,
)
from ue_surface_mesh import SIZES, UCB, VERTEX, attributes, count, name_channel, publish, validate_mesh  # noqa: E402
from ue_surface_nodes import SurfaceDecoder, export_range  # noqa: E402

ARCHIVE = BASE / "port_mounts/port-archives/hyper-mst"
SCENE_DIR = ARCHIVE / "scene"

DEFAULT_UE_ROOT_CANDIDATES: tuple[Path, ...] = (
    Path(
        "/Users/xmacbookm5/Library/Application Support/com.epicgames.eglv2/FabLibrary/"
        "Hyper Multiplayer Survival Template Pro [MST] V5-b2af9830"
    ),
    Path.home() / "Documents/Unreal Projects/HyperMultiplayerSurvivalT",
)
DEFAULT_ENGINE_CONTENT_CANDIDATES: tuple[Path, ...] = (
    Path("/Users/Shared/Epic Games/UE_5.9/Engine/Content"),
    Path("/Users/Shared/Epic Games/UE_5.8/Engine/Content"),
)
DEFAULT_OODLE_PATHS: tuple[Path, ...] = (
    Path("/Users/Shared/Epic Games/UE_5.9/Engine/Binaries/DotNET/UnrealBuildTool/runtimes/osx-arm64/native/liboo2core.dylib"),
    Path("/Users/Shared/Epic Games/UE_5.8/Engine/Binaries/DotNET/UnrealBuildTool/runtimes/osx-arm64/native/liboo2core.dylib"),
)
DEFAULT_CODEC_PATHS: tuple[Path, ...] = (
    SCRIPT_DIR / "ue_surface_codec/target/release/foreplay-surface-codec",
    BASE.parent / "fp-engine-waterfall/scripts/ue_surface_codec/target/release/foreplay-surface-codec",
)

MAX_UCB_LIMIT = 1024 << 20
MAX_FPM_VERTS = 1_900_000
MAX_FPM_INDICES = 11_700_000
DEDUP_THRESHOLD_REFS = 400_000

CORE_DATATABLES: tuple[tuple[str, str], ...] = (
    ("DT_Buildables", "Content/Hyper/Core/BuildingSystem/Datamodel/Datatables/DT_Buildables.uasset"),
    ("DT_Items", "Content/Hyper/Core/Inventory/Datamodel/Datatables/DT_Items.uasset"),
    ("DT_Farmables", "Content/Hyper/Core/FarmingSystem/Datamodel/Datatables/DT_Farmables.uasset"),
    ("DT_Fishes", "Content/Hyper/Core/Fishing/Datamodels/Datatables/DT_Fishes.uasset"),
)

MST_CDO_MESH_FIELDS = ("Static Mesh", "Static Mesh ", "Buildable Mesh", "Mesh", "DefaultMesh")

ENGINE_SHAPE_PACKAGES: tuple[str, ...] = (
    "/engine/basicshapes/cube",
    "/engine/basicshapes/cone",
    "/engine/basicshapes/cylinder",
    "/engine/basicshapes/sphere",
    "/engine/basicshapes/plane",
)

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
    """SWAR vectorized UE5 FImageCoreDelta 16-bit restore."""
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


# ---------------------------------------------------------------------------
# Discovery & Bulk/Oodle Decompression
# ---------------------------------------------------------------------------

def discover_ue_root(explicit: Path | None) -> Path:
    if explicit is not None:
        p = explicit.expanduser().resolve()
        require(p.is_dir() and (p / "Content").is_dir(), f"invalid_ue_root:{p}")
        return p
    for cand in DEFAULT_UE_ROOT_CANDIDATES:
        if cand.is_dir() and (cand / "Content").is_dir():
            return cand.resolve()
    raise FileNotFoundError(f"Could not find MST UE project root in {DEFAULT_UE_ROOT_CANDIDATES}")


def discover_engine_content(explicit: Path | None) -> Path | None:
    if explicit is not None:
        p = explicit.expanduser().resolve()
        return p if p.is_dir() else None
    for cand in DEFAULT_ENGINE_CONTENT_CANDIDATES:
        if cand.is_dir():
            return cand.resolve()
    return None


def discover_codec(explicit: Path | None) -> Path | None:
    if explicit is not None:
        p = explicit.expanduser().resolve()
        return p if p.is_file() else None
    for cand in DEFAULT_CODEC_PATHS:
        if cand.is_file():
            return cand.resolve()
    return None


def discover_oodle() -> ctypes.CDLL | None:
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
    """Hybrid UCB block & Texture2D decoder using foreplay-surface-codec and liboo2core."""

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
            from PIL import Image  # type: ignore
            import io
            im = Image.open(io.BytesIO(bytes(raw_px))).convert("RGBA")
            return im.tobytes(), im.width, im.height

        pixels = w * h
        if fmt == "TSF_BGRA8":
            require(len(raw_px) >= pixels * 4, "short_bgra8")
            del raw_px[pixels * 4 :]
            if comp == "TSCF_UEDELTA":
                restore_uedelta_8bit(raw_px, w, h, 4)
            elif comp != "TSCF_None":
                raise Unsupported(f"unsupported_bgra8_comp:{comp}")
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


def find_ucb_payload(data: bytes, tail: bytes, max_limit: int = MAX_UCB_LIMIT) -> bytes:
    at = 0
    while (at := data.find(UCB, at)) != -1:
        if at + 64 <= len(data):
            size = struct.unpack_from(">Q", data, at + 24)[0]
            if 64 <= size <= max_limit and at + size <= len(data) and data[at + 32 : at + 52] in tail:
                return data[at : at + size]
        at += 4
    raise Unsupported("missing_bulk")


# ---------------------------------------------------------------------------
# PackageStore & Imports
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
    """Read-only package index and on-demand reader over MST Content & Engine BasicShapes."""

    def __init__(self, ue_root: Path, engine_content: Path | None) -> None:
        self.ue_root = ue_root.resolve()
        self.content_root = self.ue_root / "Content"
        require(self.content_root.is_dir(), f"missing_content_dir:{self.content_root}")
        self.engine_content = engine_content.resolve() if (engine_content and engine_content.is_dir()) else None

        self.pkg_paths: dict[str, Path] = {}
        self.umap_paths: dict[str, Path] = {}
        for ext in ("*.uasset", "*.umap"):
            for p in sorted(self.content_root.rglob(ext)):
                if p.is_symlink() or ".fab-staging" in p.parts:
                    continue
                rel_no_ext = p.relative_to(self.content_root).with_suffix("").as_posix()
                pk = ("/game/" + rel_no_ext).casefold()
                self.pkg_paths[pk] = p
                if ext == "*.umap":
                    self.umap_paths[pk] = p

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
            row = decode_package_props(p, rel)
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
# Blueprint SCS / CDO Resolver
# ---------------------------------------------------------------------------

class MstBlueprints:
    """Resolves Blueprint CDO, SCS_Node, and InheritableComponentHandler chains."""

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
# StaticMesh Cooking (`FPUE5MSH`)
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


def parse_mesh_description(raw: bytes, expected_tris: int | None = None) -> dict:
    c = Reader(raw)
    elements = {}
    for _ in range(_count_u(c, 64)):
        key = c.string().rstrip()
        require(key not in elements, "duplicate_element")
        elements[key] = [_attributes_u(c) for _ in range(_count_u(c, 64))]
    if any(memoryview(raw)[c.pos :]):
        # Some older assets (e.g. SM_ValueableCoin) retain unzeroed slack bytes
        # after a complete element table when FMeshDescription shrunk in UE.
        # Accept trailing slack ONLY if all 7 expected tables parsed and the
        # serialized Triangle count matches CacheMeshDescriptionTrianglesCount.
        require(
            expected_tris is not None
            and expected_tris > 0
            and "Triangles" in elements
            and len(elements["Triangles"]) == 1
            and elements["Triangles"][0][0] == expected_tris,
            "mesh_tail",
        )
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


def _cluster_mesh_vertices(
    vertices: bytearray,
    parts_ix: dict[int, array.array],
    eps_cm: float,
) -> tuple[bytearray, dict[int, array.array], int]:
    inv = 1.0 / eps_cm
    v_mv = memoryview(vertices)
    grid_map: dict[tuple[int, int, int], int] = {}
    old_to_new: list[int] = [-1] * (len(vertices) // 32)
    new_verts = bytearray()

    for arr in parts_ix.values():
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


def cook_static_mesh_bytes(
    lp: LoadedPkg,
    bulk_decoder: BulkDecoder,
    mat_pkg_to_id: dict[str, int],
) -> tuple[bytes, int, int, bool, list[int], list[str]]:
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
    lod0 = values(models[0])
    bulk_idx = lod0.get("StaticMeshDescriptionBulkData")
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
    unit_scale = sx == 1.0 and sy == 1.0 and sz == 1.0

    cached_tris = lod0.get("CacheMeshDescriptionTrianglesCount")
    mesh = parse_mesh_description(unpacked, expected_tris=cached_tris if isinstance(cached_tris, int) else None)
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

    group_to_slot: list[int] = []
    for pg_name in pg_names:
        lname = pg_name.casefold()
        slot_idx = next((j for j, (_, _, labels) in enumerate(slots) if lname in labels), len(group_to_slot))
        group_to_slot.append(slot_idx)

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
        seen: dict[tuple[int, bytes, bytes], int] = {}
        vert_chunks: list[bytes] = []
        parts_ix: dict[int, array.array] = {}
        vi_to_new: list[int] = [-1] * num_vis
        pt_bytes = bytes(points)
        norm_bytes = bytes(normals)
        uv_bytes = bytes(uv) if uv else b""
        refs_list = refs.tolist()
        tris_list = tris.tolist()
        groups_list = groups.tolist()
        n_pg = len(pg_names)

        for j in range(num_tris):
            group = groups_list[j]
            require(0 <= group < n_pg, "group_reference")
            slot_idx = group_to_slot[group]
            arr = parts_ix.get(slot_idx)
            if arr is None:
                arr = array.array("I")
                parts_ix[slot_idx] = arr
            base_t = j * 3
            for k_off in range(3):
                vi = tris_list[base_t + k_off]
                require(0 <= vi < num_vis, "triangle_index")
                nv_idx = vi_to_new[vi]
                if nv_idx < 0:
                    point = refs_list[vi]
                    require(0 <= point < num_pts, "point_reference")
                    nb = norm_bytes[vi * 12 : vi * 12 + 12]
                    ub = uv_bytes[vi * 8 : vi * 8 + 8] if uv_bytes else b"\x00" * 8
                    dkey = (point, nb, ub)
                    nv_idx = seen.get(dkey)
                    if nv_idx is None:
                        nv_idx = len(seen)
                        seen[dkey] = nv_idx
                        pb = pt_bytes[point * 12 : point * 12 + 12]
                        if unit_scale:
                            vert_chunks.append(pb + nb + ub)
                        else:
                            p = struct.unpack_from("<3f", pb)
                            n_u = struct.unpack_from("<3f", nb)
                            tex = struct.unpack_from("<2f", ub)
                            vals = (p[0] * sx, p[1] * sy, p[2] * sz, n_u[0] / sx, n_u[1] / sy, n_u[2] / sz, tex[0], tex[1])
                            vert_chunks.append(VERTEX.pack(*vals))
                    vi_to_new[vi] = nv_idx
                arr.append(nv_idx)

        vertices = bytearray(b"".join(vert_chunks))
        require(all(map(math.isfinite, memoryview(vertices).cast("f"))), "nonfinite_vertex")
        nv = len(seen)
        total_ix = sum(len(a) for a in parts_ix.values())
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


# Multiprocessing worker state for parallel StaticMesh cooking
_WORKER_DECODER: BulkDecoder | None = None
_WORKER_MAT_MAP: dict[str, int] = {}
_WORKER_UE_ROOT: Path | None = None
_WORKER_ENG_CONTENT: Path | None = None


def _init_mesh_worker(codec_str: str | None, mat_pkg_to_id: dict[str, int], ue_root_str: str, eng_str: str | None) -> None:
    global _WORKER_DECODER, _WORKER_MAT_MAP, _WORKER_UE_ROOT, _WORKER_ENG_CONTENT
    codec_p = Path(codec_str) if codec_str else None
    _WORKER_DECODER = BulkDecoder(codec_p, discover_oodle())
    _WORKER_MAT_MAP = mat_pkg_to_id
    _WORKER_UE_ROOT = Path(ue_root_str)
    _WORKER_ENG_CONTENT = Path(eng_str) if eng_str else None


def _load_pkg_standalone(p: Path, pk: str, ue_root: Path, eng_content: Path | None) -> LoadedPkg:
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
    if p.is_relative_to(ue_root):
        rel = p.relative_to(ue_root).as_posix()
    elif eng_content and p.is_relative_to(eng_content):
        rel = "Engine/Content/" + p.relative_to(eng_content).as_posix()
    else:
        rel = p.name
    return LoadedPkg(
        pkg_name=pk,
        path=p,
        rel_path=rel,
        sha256_hex=hashlib.sha256(raw).hexdigest(),
        raw=raw,
        pkg=pkg,
        header_bytes=raw[: s["header_bytes"]],
        imports=imps,
        primary_class=pkg["primary_class"],
    )


def _cook_mesh_worker(job: tuple[int, str, str, str]) -> dict:
    mid, pk, path_str, out_path_str = job
    assert _WORKER_DECODER is not None and _WORKER_UE_ROOT is not None
    lp = _load_pkg_standalone(Path(path_str), pk, _WORKER_UE_ROOT, _WORKER_ENG_CONTENT)
    fpm_bytes, tris, verts, uv, mat_ids, mat_pkgs = cook_static_mesh_bytes(lp, _WORKER_DECODER, _WORKER_MAT_MAP)
    sec = validate_mesh(fpm_bytes, {"vertices": verts, "triangles": tris, "materials": mat_ids})
    points = memoryview(fpm_bytes)[20 + 12 * sec : 20 + 12 * sec + 32 * verts].cast("f")
    ue_bounds = [[fn(points[axis::8]) for axis in range(3)] for fn in (min, max)]
    del points
    publish(Path(out_path_str), fpm_bytes)
    return {
        "id": mid,
        "name": Path(lp.rel_path).stem,
        "file": f"meshes_extra/{mid}.fpm",
        "package": pk,
        "path": lp.rel_path,
        "source_sha256": lp.sha256_hex,
        "sha256": hashlib.sha256(fpm_bytes).hexdigest(),
        "vertices": verts,
        "triangles": tris,
        "sections": sec,
        "uv": uv,
        "material_ids": mat_ids,
        "material_pkgs": mat_pkgs,
        "bounds_ue_cm": ue_bounds,
        "bounds_fp_m": fp_aabb_from_ue(ue_bounds),
    }


# ---------------------------------------------------------------------------
# Material & Texture2D Resolution
# ---------------------------------------------------------------------------

def parse_material_graph(lp: LoadedPkg, store: PackageStore, primary_class: str) -> tuple[dict, dict, dict[int, dict]]:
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
    mfs: dict[str, dict[int, dict]] = {}
    mats: dict[str, tuple[dict, dict, dict[int, dict]]] = {}
    mics: dict[str, dict] = {}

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
# Landscape Extraction (`LI_Save` + `Map_Save_WorldPartition` 64 proxies)
# ---------------------------------------------------------------------------

def _decode_landscape_u16_grid(
    lp: LoadedPkg,
    row: dict,
    actor_class: str,
    bulk_decoder: BulkDecoder,
) -> dict:
    nodes = row["objects"]
    actor = next(n for n in nodes if n["class"] == actor_class)
    props = attrs(actor)
    rc_idx = props.get("RootComponent", 0)
    rc_props = attrs(nodes[rc_idx - 1]) if type(rc_idx) is int and 0 < rc_idx <= len(nodes) else {}
    pos = rc_props.get("RelativeLocation", [0.0, 0.0, 0.0])
    rot = rc_props.get("RelativeRotation", [0.0, 0.0, 0.0])
    scl = rc_props.get("RelativeScale3D", [1.0, 1.0, 1.0])
    require(not any(rot) and min(scl) > 0, "non_axis_aligned_landscape")

    q = int(props["ComponentSizeQuads"])
    sub = int(props["SubsectionSizeQuads"])
    tiles_idx = props.get("LandscapeComponents", [])
    require(0 < q <= 2048 and 0 < len(tiles_idx) <= 65535, "invalid_landscape_grid")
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
    seam_checks = 0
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
                val = layer[b_off + 2] * 256 + layer[b_off + 1]
                if valid[slot]:
                    require(field[slot] == val, "mismatched_landscape_seam")
                    seam_checks += 1
                field[slot] = val
                valid[slot] = 1
    require(all(valid), "landscape_has_holes")
    sx, sy = props.get("SectionBase", [0, 0])
    origin_ue = [
        float(pos[0] + (lx - sx) * scl[0]),
        float(pos[1] + (ly - sy) * scl[1]),
        float(pos[2]),
    ]
    return {
        "field": field,
        "width": width,
        "height": height,
        "origin_ue": origin_ue,
        "scale_ue": [float(x) for x in scl],
        "section_base": [int(sx), int(sy)],
        "props": props,
        "actor": actor,
        "seam_checks": seam_checks,
        "tile_count": len(tiles),
    }


def _u16_grid_to_f32_meta(
    field: array.array,
    width: int,
    height: int,
    origin_ue: list[float],
    scl: list[float],
    out_fname: str,
    scene_dir: Path,
    extra_meta: dict,
) -> dict:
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

    y_min = float(min(heights_f32))
    y_max = float(max(heights_f32))
    publish(scene_dir / out_fname, f32_bytes)
    return {
        "file": out_fname,
        "sha256": hashlib.sha256(f32_bytes).hexdigest(),
        "bytes": len(f32_bytes),
        "width": fp_width,
        "height": fp_height,
        "origin_fp_m": [round(x_min, 6), round(origin_fp[1], 6), round(z_min, 6)],
        "step_x_m": round(abs(step_x_ue), 6),
        "step_z_m": round(abs(step_z_ue), 6),
        "bounds_xz": [round(x_min, 4), round(x_max, 4), round(z_min, 4), round(z_max, 4)],
        "min_y_m": round(y_min, 6),
        "max_y_m": round(y_max, 6),
        "bounds_fp_m": {
            "min": [round(x_min, 4), round(y_min, 4), round(z_min, 4)],
            "max": [round(x_max, 4), round(y_max, 4), round(z_max, 4)],
        },
        **extra_meta,
    }


def extract_single_landscape_f32(
    lp: LoadedPkg,
    row: dict,
    bulk_decoder: BulkDecoder,
    out_fname: str,
    scene_dir: Path,
) -> dict | None:
    nodes = row["objects"]
    land = next((n for n in nodes if n["class"] == "Landscape"), None)
    if land is None or not attrs(land).get("LandscapeComponents"):
        return None
    g = _decode_landscape_u16_grid(lp, row, "Landscape", bulk_decoder)
    return _u16_grid_to_f32_meta(
        g["field"],
        g["width"],
        g["height"],
        g["origin_ue"],
        g["scale_ue"],
        out_fname,
        scene_dir,
        {"proxies": 0, "tile_count": g["tile_count"], "seam_checks": g["seam_checks"]},
    )


def extract_partition_landscape_f32(
    parent_pkg: tuple[LoadedPkg, dict],
    proxy_pkgs: list[tuple[LoadedPkg, dict]],
    bulk_decoder: BulkDecoder,
    out_fname: str,
    scene_dir: Path,
) -> dict | None:
    if not proxy_pkgs:
        return None
    p_lp, p_row = parent_pkg
    parent_node = next(n for n in p_row["objects"] if n["class"] == "Landscape")
    base_props = attrs(parent_node)
    rc_idx = base_props.get("RootComponent", 0)
    rc_props = attrs(p_row["objects"][rc_idx - 1])
    require(not any(rc_props.get("RelativeRotation", [0.0] * 3)), "non_axis_aligned_wp_landscape")
    origin_ue = [float(x) for x in rc_props["RelativeLocation"]]
    scale_ue = [float(x) for x in rc_props["RelativeScale3D"]]

    pieces: list[tuple[int, int, int, int, array.array]] = []
    total_w = total_h = 0
    seam_checks = 0
    tile_count = 0
    for pr_lp, pr_row in proxy_pkgs:
        g = _decode_landscape_u16_grid(pr_lp, pr_row, "LandscapeStreamingProxy", bulk_decoder)
        require(g["scale_ue"] == scale_ue and g["origin_ue"][2] == origin_ue[2], "wp_proxy_scale_mismatch")
        u = (g["origin_ue"][0] - origin_ue[0]) / scale_ue[0]
        v = (g["origin_ue"][1] - origin_ue[1]) / scale_ue[1]
        i0, j0 = round(u), round(v)
        require(i0 >= 0 and j0 >= 0 and abs(i0 - u) < 1e-5 and abs(j0 - v) < 1e-5, "wp_proxy_off_grid")
        pw, ph = g["width"], g["height"]
        total_w = max(total_w, i0 + pw)
        total_h = max(total_h, j0 + ph)
        pieces.append((i0, j0, pw, ph, g["field"]))
        seam_checks += g["seam_checks"]
        tile_count += g["tile_count"]

    full_field = array.array("H", [0]) * (total_w * total_h)
    valid = bytearray(total_w * total_h)
    proxy_seams = 0
    for i0, j0, pw, ph, sub_field in pieces:
        for y in range(ph):
            dst_base = (j0 + y) * total_w + i0
            src_base = y * pw
            for x in range(pw):
                slot = dst_base + x
                val = sub_field[src_base + x]
                if valid[slot]:
                    require(full_field[slot] == val, "wp_proxy_border_mismatch")
                    proxy_seams += 1
                full_field[slot] = val
                valid[slot] = 1
    require(all(valid), "wp_landscape_has_holes")
    return _u16_grid_to_f32_meta(
        full_field,
        total_w,
        total_h,
        origin_ue,
        scale_ue,
        out_fname,
        scene_dir,
        {
            "proxies": len(pieces),
            "proxy_seams": proxy_seams,
            "tile_count": tile_count,
            "seam_checks": seam_checks,
        },
    )


# ---------------------------------------------------------------------------
# Role / Spawner Classification & Map Extraction
# ---------------------------------------------------------------------------

def classify_role(mesh_pkg: str, actor_cls: str, actor_name: str, comp_cls: str) -> str:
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
        return "foliage" if "bush" in s else "tree"
    if (
        "foliage" in comp_cls.casefold()
        or "berrypicking" in s
        or any(k in s for k in ("fern", "bush", "heather", "mushroom", "poppy", "aloe", "calathea", "dry_branches", "shrub", "cornflower", "bogmyrtle", "flower", "grass", "herb", "fiber", "sulfur"))
    ):
        return "foliage"
    return "prop"


def classify_spawner_kind(cls: str) -> str | None:
    low = cls.casefold()
    if cls.startswith("CH_AI_"):
        return "ai_creature"
    if "pickup" in low:
        return "pickup"
    if "respawn_location" in low:
        return "respawn"
    if "vendor" in low:
        return "vendor"
    if "loot_chest" in low or "storage_chest" in low:
        return "chest"
    if "fishing" in low or "water" in low and "interact" in low:
        return "fishing"
    if "farming" in low:
        return "farming"
    if "mineable" in low:
        return "mineable"
    if "tree" in low and ("choppable" in low or "breakable" in low):
        return "tree"
    if "transfer" in low:
        return "level_transfer"
    if "spawner" in low:
        return "spawner"
    if cls.startswith("BP_Interact_Location_"):
        return "station"
    return None


def flat_mat4_to_cols(m: list[float]) -> list[list[float]]:
    return [
        [round(float(m[0]), 6), round(float(m[1]), 6), round(float(m[2]), 6), round(float(m[3]), 6)],
        [round(float(m[4]), 6), round(float(m[5]), 6), round(float(m[6]), 6), round(float(m[7]), 6)],
        [round(float(m[8]), 6), round(float(m[9]), 6), round(float(m[10]), 6), round(float(m[11]), 6)],
        [round(float(m[12]), 6), round(float(m[13]), 6), round(float(m[14]), 6), round(float(m[15]), 6)],
    ]


def ue_light_color_rgb(lc: object) -> list[float]:
    if isinstance(lc, (list, tuple)) and len(lc) >= 3:
        if all(isinstance(x, int) for x in lc[:3]) and max(lc[:3]) > 1:
            return [round(lc[2] / 255.0, 4), round(lc[1] / 255.0, 4), round(lc[0] / 255.0, 4)]
        return [round(float(lc[0]), 4), round(float(lc[1]), 4), round(float(lc[2]), 4)]
    return [1.0, 1.0, 1.0]


def _extract_spawner_fields(ap: dict, row: dict, imps: list[tuple[str, str, int, str]]) -> dict:
    out: dict = {}
    for k, v in ap.items():
        if k in ("UberGraphFrame", "BlueprintCreatedComponents", "RootComponent", "ActorGuid", "ActorLabel", "FolderPath", "FolderGuid", "RuntimeGrid", "bEnableAutoLODGeneration", "bIsSpatiallyLoaded"):
            continue
        if isinstance(v, int) and v > 0 and k in ("DefaultSceneRoot", "SceneRoot", "StaticMeshComponent", "SkeletalMesh", "Can_Interact_Sphere", "Interact_Area_Sphere", "Interact_Area_Box", "NearbyVolume"):
            continue
        if isinstance(v, int) and v < 0:
            pk = ipack(imps, v)
            out[k] = pk or iref(row, imps, v)
        else:
            sv = simple(v)
            if isinstance(sv, (str, bool, int, float, list, dict)):
                out[k] = sv
    return out


def extract_map_package_group(
    store: PackageStore,
    bp_mgr: MstBlueprints,
    pkg_files: list[Path],
    is_world_partition: bool,
) -> dict:
    actors_raw: list[dict] = []
    instances_raw: list[dict] = []
    lights_raw: list[dict] = []
    starts_raw: list[dict] = []
    spawners_raw: list[dict] = []
    signs_raw: list[dict] = []
    level_instances: list[dict] = []
    cameras_raw: list[dict] = []
    water_levels_cm: list[float] = []
    wp_landscape_parent: tuple[LoadedPkg, dict] | None = None
    wp_landscape_proxies: list[tuple[LoadedPkg, dict]] = []
    single_landscape: tuple[LoadedPkg, dict] | None = None
    default_game_mode = ""

    ident_ue = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0]

    for pf in pkg_files:
        lp, row = store.decode_objects(pf)
        objs = row["objects"]
        imps = lp.imports
        raw = lp.raw

        if pf.suffix.lower() == ".umap":
            lvl = next((n for n in objs if n["class"] == "Level" and n["name"] == "PersistentLevel"), None)
            if lvl is None:
                continue
            ws_idx = attrs(lvl).get("WorldSettings", 0)
            if isinstance(ws_idx, int) and 0 < ws_idx <= len(objs):
                gm_idx = attrs(objs[ws_idx - 1]).get("DefaultGameMode", 0)
                if isinstance(gm_idx, int) and gm_idx < 0:
                    default_game_mode = ipack(imps, gm_idx) or iref(row, imps, gm_idx)
            active = ordered_actors(native_tail(raw, lvl), objs, lvl["id"], imps)
        else:
            active = [n["id"] for n in objs if n["outer"] < 0 and iref(row, imps, n["outer"]) == "PersistentLevel"]

        if not active:
            continue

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
            hidden_actor = bool(ap.get("bHidden", False) or ap.get("bIsEditorOnlyActor", False))

            if cls == "Landscape":
                if attrs(actor).get("LandscapeComponents"):
                    single_landscape = (lp, row)
                else:
                    wp_landscape_parent = (lp, row)
            elif cls == "LandscapeStreamingProxy":
                wp_landscape_proxies.append((lp, row))

            rc = ap.get("RootComponent", 0)
            if (not isinstance(rc, int) or rc <= 0) and grouped[aid]:
                choices = [
                    v for v in grouped[aid]
                    if not attrs(v).get("AttachParent")
                    and ("RelativeLocation" in attrs(v) or v["class"] in {"SceneComponent", "StaticMeshComponent", "CapsuleComponent", "BoxComponent", "SkeletalMeshComponent"})
                ]
                if len(choices) == 1:
                    rc = choices[0]["id"]

            if isinstance(rc, int) and 0 < rc <= len(objs):
                a_pos_cm, a_q_ue, a_scl_ue, a_rot_deg = compose_ue_chain(chain(rc))
            else:
                a_pos_cm, a_q_ue, a_scl_ue, a_rot_deg = IDENTITY[:], (0.0, 0.0, 0.0, 1.0), ONE[:], IDENTITY[:]

            a_xform = fp_transform_dict(a_pos_cm, a_q_ue, a_scl_ue, a_rot_deg)
            a_mat_cols = flat_mat4_to_cols(a_xform["matrix_fp"])
            a_wpos = [round(float(a_xform["position_m"][k]), 6) for k in range(3)]
            a_fwd_ue = q_rot_vec(a_q_ue, (1.0, 0.0, 0.0))
            a_fwd_fp = [round(float(v), 6) for v in ue_to_fp_dir(a_fwd_ue)]

            if cls == "LevelInstance":
                wa = ap.get("WorldAsset")
                if isinstance(wa, list) and wa:
                    level_instances.append({
                        "actor_name": aname,
                        "world_asset": str(wa[0]).casefold(),
                        "world_pos": a_wpos,
                        "matrix_fp": a_mat_cols,
                    })

            if cls in ("WaterBodyLake", "BP_TranslucentWater_C") or ("HyperWater" in aname and cls == "PhysicsVolume"):
                water_levels_cm.append(a_pos_cm[2])

            if cls in ("CameraActor", "CineCameraActor") or cls == "BP_StartCameraViewOnStart_C":
                cameras_raw.append({"name": aname, "class": cls, "pos_cm": a_pos_cm, "fwd_ue": list(a_fwd_ue)})

            is_ps = cls == "PlayerStart" or cls.startswith("BP_PlayerStart_")
            if is_ps:
                starts_raw.append({
                    "name": actor["name"],
                    "label": aname,
                    "class": cls,
                    "tag": str(ap.get("PlayerStartTag", "")),
                    "world_pos": a_wpos,
                    "forward_fp": a_fwd_fp,
                    "matrix_fp": a_mat_cols,
                    "pos_cm": a_pos_cm,
                    "fwd_ue": list(a_fwd_ue),
                })

            sp_kind = classify_spawner_kind(cls)
            if sp_kind is not None:
                spawners_raw.append({
                    "id": aid,
                    "owner_package": lp.pkg_name,
                    "class": cls,
                    "name": actor["name"],
                    "label": aname,
                    "category": sp_kind,
                    "world_pos": a_wpos,
                    "matrix_fp": a_mat_cols,
                    "properties": _extract_spawner_fields(ap, row, imps),
                })

            cdo_p = cdo_props_map.get(aid, {})
            comp_names = {c["name"] for c in grouped[aid]}
            has_stage_01 = "Stage_01" in comp_names

            actor_parts: list[dict] = []
            actor_skeletal: list[dict] = []
            actor_lights: list[dict] = []

            for comp in grouped[aid]:
                cp_raw = attrs(comp)
                cp_bound = bound.get(comp["id"], {})
                cp = {**cp_bound, **cp_raw}
                ck = comp["class"]
                comp_hidden = bool(
                    cp.get("bHiddenInGame", False)
                    or not cp.get("bVisible", True)
                    or not cp.get("bRenderInMainPass", True)
                    or cp.get("bIsEditorOnly", False)
                )

                if ck == "TextRenderComponent":
                    txt = cp.get("Text")
                    if isinstance(txt, str) and txt:
                        t_pos_cm, t_q_ue, t_scl_ue, t_rot_deg = compose_ue_chain(chain(comp["id"]))
                        t_xf = fp_transform_dict(t_pos_cm, t_q_ue, t_scl_ue, t_rot_deg)
                        signs_raw.append({
                            "actor_name": aname,
                            "actor_class": cls,
                            "component": comp["name"],
                            "text": txt,
                            "world_size": float(cp.get("WorldSize", 30.0)),
                            "world_pos": [round(float(x), 6) for x in t_xf["position_m"]],
                            "matrix_fp": flat_mat4_to_cols(t_xf["matrix_fp"]),
                        })

                if ck in LIGHT_COMPONENT_CLASSES and not (cls == "BP_Sun_C" and comp["name"] in ("LightningFlash", "Moon")):
                    l_pos_cm, l_q_ue, _, _ = compose_ue_chain(chain(comp["id"]))
                    fwd_ue = q_rot_vec(l_q_ue, (1.0, 0.0, 0.0))
                    lc = simple(cp.get("LightColor", [255, 255, 255, 255]))
                    l_rec = {
                        "name": f"{aname}.{comp['name']}",
                        "type": ck.removesuffix("Component"),
                        "world_pos": [round(x, 6) for x in ue_to_fp_point(l_pos_cm)],
                        "direction_fp": [round(x, 6) for x in ue_to_fp_dir(fwd_ue)],
                        "color": ue_light_color_rgb(lc),
                        "intensity": float(cp.get("Intensity", 1.0)),
                        "radius_m": float(cp["AttenuationRadius"]) * 0.01 if "AttenuationRadius" in cp else None,
                        "inner_cone_deg": float(cp["InnerConeAngle"]) if "InnerConeAngle" in cp else None,
                        "outer_cone_deg": float(cp["OuterConeAngle"]) if "OuterConeAngle" in cp else None,
                        "cast_shadows": bool(cp.get("CastShadows", True)),
                    }
                    lights_raw.append(l_rec)
                    actor_lights.append(l_rec)
                    continue

                if ck == "SkeletalMeshComponent":
                    sk_pkg = cp_bound.get("SkinnedAsset") or cp_bound.get("SkeletalMesh") or cp_bound.get("SkeletalMeshAsset") or ""
                    for sk_key in ("SkinnedAsset", "SkeletalMesh", "SkeletalMeshAsset"):
                        if isinstance(cp_raw.get(sk_key), int) and cp_raw[sk_key] < 0:
                            sk_pkg = ipack(imps, cp_raw[sk_key])
                            break
                    if sk_pkg:
                        c_pos_cm, c_q_ue, c_scl_ue, c_rot_deg = compose_ue_chain(chain(comp["id"]))
                        c_xf = fp_transform_dict(c_pos_cm, c_q_ue, c_scl_ue, c_rot_deg)
                        actor_skeletal.append({
                            "component": comp["name"],
                            "package": sk_pkg,
                            "name": sk_pkg.split("/")[-1],
                            "world_pos": [round(float(x), 6) for x in c_xf["position_m"]],
                            "matrix_fp": flat_mat4_to_cols(c_xf["matrix_fp"]),
                        })
                    continue

                is_ism = "InstancedStaticMesh" in ck or ck.endswith("ISMComponent")
                is_spline = "SplineMesh" in ck
                if not ("StaticMeshComponent" in ck or is_ism or is_spline or "StaticMesh" in cp):
                    continue
                if type(cp_raw.get("StaticMesh")) is int and cp_raw["StaticMesh"] > 0:
                    continue

                mesh_pkg = cp_bound.get("StaticMesh", "") if isinstance(cp_bound.get("StaticMesh"), str) else ""
                if isinstance(cp_raw.get("StaticMesh"), int) and cp_raw["StaticMesh"] < 0:
                    mesh_pkg = ipack(imps, cp_raw["StaticMesh"])
                if not mesh_pkg and comp["name"] in ("StaticMesh", "BaseMesh", "StaticMeshComponent") and "CdoStaticMesh" in cdo_p:
                    mesh_pkg = cdo_p["CdoStaticMesh"]
                if not mesh_pkg:
                    continue

                override_mats: list[str] = []
                if isinstance(cp_raw.get("OverrideMaterials"), list):
                    override_mats = [ipack(imps, m) if (isinstance(m, int) and m < 0) else "" for m in cp_raw["OverrideMaterials"]]
                elif isinstance(cp_bound.get("OverrideMaterials"), list):
                    override_mats = list(cp_bound["OverrideMaterials"])

                c_pos_cm, c_q_ue, c_scl_ue, _ = compose_ue_chain(chain(comp["id"]))
                comp_mat_ue = trs_to_col_major_mat4(c_pos_cm, list(c_q_ue), c_scl_ue)
                role = classify_role(mesh_pkg, cls, aname, ck)

                skip_for_visible = hidden_actor or comp_hidden or (has_stage_01 and comp["name"] in ("Stage_02", "Stage_03"))

                inst_matrices_ue: list[list[float]] = []
                if is_ism:
                    built = cp_raw.get("NumBuiltInstances", 0)
                    raw_mats = decode_instances(native_tail(raw, comp), built)
                    inst_matrices_ue = [mat4_mul_col(comp_mat_ue, im) for im in raw_mats]

                spline_data = None
                if is_spline and "SplineParams" in cp_raw:
                    sp = simple(cp_raw["SplineParams"])
                    spline_data = {
                        "start_pos_m": ue_to_fp_point(sp["StartPos"]),
                        "end_pos_m": ue_to_fp_point(sp["EndPos"]),
                        "start_tangent_m": ue_to_fp_point(sp["StartTangent"]),
                        "end_tangent_m": ue_to_fp_point(sp["EndTangent"]),
                    }

                c_fp_xf = ue_instance_to_fp(ident_ue, comp_mat_ue)
                part_rec = {
                    "id": comp["id"],
                    "name": comp["name"],
                    "class": ck,
                    "mesh_pkg": mesh_pkg,
                    "override_mats": override_mats,
                    "hidden": comp_hidden,
                    "role": role,
                    "world_pos": [round(float(x), 6) for x in c_fp_xf["position_m"]],
                    "matrix_fp": flat_mat4_to_cols(c_fp_xf["matrix_fp"]),
                    "instance_count": len(inst_matrices_ue) if is_ism else 1,
                }
                if spline_data is not None:
                    part_rec["spline"] = spline_data
                actor_parts.append(part_rec)

                if not skip_for_visible:
                    if is_ism:
                        for total_mat_ue in inst_matrices_ue:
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
                            "spline": spline_data,
                        })

            actors_raw.append({
                "id": aid,
                "owner_package": lp.pkg_name,
                "class": cls,
                "name": actor["name"],
                "label": aname,
                "guid": str(ap.get("ActorGuid", "")),
                "hidden": hidden_actor,
                "tags": list(simple(ap.get("Tags", []))),
                "world_pos": a_wpos,
                "rotation_quat_fp": [round(float(x), 6) for x in a_xform["rotation_quat_fp"]],
                "scale_fp": [round(float(x), 6) for x in a_xform["scale_fp"]],
                "matrix_fp": a_mat_cols,
                "is_player_start": is_ps,
                "spawner_category": sp_kind,
                "parts": actor_parts,
                "skeletal_meshes": actor_skeletal,
                "lights": actor_lights,
            })

    return {
        "actors": actors_raw,
        "instances": instances_raw,
        "lights": lights_raw,
        "starts": starts_raw,
        "spawners": spawners_raw,
        "signs": signs_raw,
        "level_instances": level_instances,
        "cameras": cameras_raw,
        "water_levels_cm": water_levels_cm,
        "single_landscape": single_landscape,
        "wp_landscape_parent": wp_landscape_parent,
        "wp_landscape_proxies": wp_landscape_proxies,
        "default_game_mode": default_game_mode,
        "is_world_partition": is_world_partition,
    }


# ---------------------------------------------------------------------------
# DataTable StaticMesh Reference Extraction
# ---------------------------------------------------------------------------

def extract_datatable_mesh_audit(root: Path, store: PackageStore, all_mesh_by_pkg: dict[str, dict]) -> dict:
    """Verify 100% StaticMesh coverage for DT_Buildables, DT_Items, DT_Farmables, DT_Fishes."""
    out: dict[str, dict] = {}
    for dt_name, rel in CORE_DATATABLES:
        p = root / rel
        if not p.is_file():
            out[dt_name] = {"missing_file": rel}
            continue
        raw = p.read_bytes()
        # Scan both plain ASCII SoftObjectPath strings and FName references
        raw_refs = {m.decode("ascii", "ignore") for m in re.findall(rb"/Game/[A-Za-z0-9_/.-]+", raw)}
        candidates: set[str] = set()
        for r in raw_refs:
            pkg = r.split(".")[0].casefold()
            if pkg in all_mesh_by_pkg or "/sm_" in pkg or "/s_" in pkg:
                # Handle FName::Number truncated stems (e.g. SM_Poppy -> SM_Poppy_0, SM_Plant_Bush_Stage -> _1/_2/_3)
                if store.resolve_path(pkg) is not None:
                    candidates.add(pkg)
                else:
                    stem = pkg.rsplit("/", 1)[-1]
                    prefix = pkg + "_"
                    matched = [k for k in store.pkg_paths if k.startswith(prefix) and k.rsplit("/", 1)[-1].removeprefix(stem + "_").isdigit()]
                    candidates.update(matched)

        resolved_ids: dict[str, int] = {}
        unresolved: list[str] = []
        for pk in sorted(candidates):
            lp = store.load(pk)
            if lp.primary_class != "StaticMesh":
                continue
            if pk in all_mesh_by_pkg:
                resolved_ids[pk] = all_mesh_by_pkg[pk]["id"]
            else:
                unresolved.append(pk)
        out[dt_name] = {
            "path": rel,
            "static_mesh_refs": len(resolved_ids) + len(unresolved),
            "resolved_count": len(resolved_ids),
            "unresolved": unresolved,
            "sample_meshes": [
                {"package": pk, "id": resolved_ids[pk], "file": all_mesh_by_pkg[pk]["file"]}
                for pk in sorted(resolved_ids)[:12]
            ],
        }
    return out


# ---------------------------------------------------------------------------
# Extraction Entry Point
# ---------------------------------------------------------------------------

def run_extraction(
    root: Path,
    engine_content: Path | None,
    codec: Path | None,
    scene_dir: Path,
    resume: bool,
) -> dict:
    # 1. Load existing base scene manifests (read-only; NEVER break or mutate!)
    base_mesh_idx_path = scene_dir / "mesh-index.json"
    base_mats_path = scene_dir / "materials.json"
    base_tex_cache_path = scene_dir / "texture-cache.json"
    base_world_path = scene_dir / "world.json"
    for req_p in (base_mesh_idx_path, base_mats_path, base_world_path):
        require(req_p.is_file(), f"missing_base_scene_file:{req_p}")

    base_mesh_index: dict[str, dict] = json.loads(base_mesh_idx_path.read_bytes())
    base_mats_json: dict = json.loads(base_mats_path.read_bytes())
    base_tex_cache: dict[str, dict] = json.loads(base_tex_cache_path.read_bytes()) if base_tex_cache_path.is_file() else {}
    base_world: dict = json.loads(base_world_path.read_bytes())

    base_pkg_to_rec: dict[str, dict] = {v["package"].casefold(): v for v in base_mesh_index.values()}
    next_mid = max((int(k) for k in base_mesh_index), default=0) + 1

    # Index existing base materials & textures
    base_materials_dict: dict[str, dict] = dict(base_mats_json.get("materials", {}))
    base_mat_name_to_id: dict[str, int] = {}
    max_mat_id = 0
    for rec in base_mesh_index.values():
        for mid_v in rec.get("materials", []):
            if isinstance(mid_v, int) and mid_v > max_mat_id:
                max_mat_id = mid_v
        for mn, mid_v in zip(rec.get("material_names", []), rec.get("materials", [])):
            if isinstance(mid_v, int) and mid_v > 0 and mn not in base_mat_name_to_id:
                base_mat_name_to_id[mn] = mid_v
    next_mat_id = max_mat_id + 1

    existing_tex_by_key: dict[tuple[str, bool], str] = {}
    max_tex_id = 0
    for rel, meta in base_tex_cache.items():
        stem = Path(rel).stem
        if stem.isdigit():
            max_tex_id = max(max_tex_id, int(stem))
        src_sha = meta.get("source_sha256")
        if src_sha and (scene_dir / rel).is_file():
            existing_tex_by_key[(src_sha, bool(meta.get("as_linear", False)))] = rel
    base_tex_dir = scene_dir / "textures"
    if base_tex_dir.is_dir():
        for p in base_tex_dir.iterdir():
            if p.is_file() and p.stem.isdigit():
                max_tex_id = max(max_tex_id, int(p.stem))
    next_tex_id = max_tex_id + 1

    print(f"Indexing UE Content from {root}...", file=sys.stderr, flush=True)
    store = PackageStore(root, engine_content)
    oodle = discover_oodle()
    bulk_decoder = BulkDecoder(codec, oodle)

    # 2. Scan ALL Content *.uasset packages for StaticMeshes + SM_* audit
    sm_uasset_classes: Counter = Counter()
    all_sm_uassets: list[str] = []
    non_sm_static_assets: dict[str, str] = {}
    extra_mesh_pkgs: list[str] = []

    for pk, p in sorted(store.pkg_paths.items()):
        if "__ExternalActors__" in p.parts or "__ExternalObjects__" in p.parts or p.suffix.lower() != ".uasset":
            continue
        rel = p.relative_to(root).as_posix()
        is_sm_name = p.name.startswith("SM_")
        st, pkg = read_package(p, p.stat().st_size)
        require(st == "tables_verified" and pkg is not None, f"bad_pkg_header:{rel}:{st}")
        pcls = pkg["primary_class"]
        if is_sm_name:
            all_sm_uassets.append(rel)
            sm_uasset_classes[pcls] += 1
            if pcls != "StaticMesh":
                non_sm_static_assets[rel] = pcls
        if pcls == "StaticMesh" and pk not in base_pkg_to_rec:
            extra_mesh_pkgs.append(pk)

    for eng_pk in ENGINE_SHAPE_PACKAGES:
        if eng_pk not in base_pkg_to_rec and store.resolve_path(eng_pk) is not None:
            extra_mesh_pkgs.append(eng_pk)

    extra_mesh_pkgs = sorted(set(extra_mesh_pkgs))
    extra_pkg_to_mid: dict[str, int] = {}
    for pk in extra_mesh_pkgs:
        extra_pkg_to_mid[pk] = next_mid
        next_mid += 1

    print(
        f"SM_* audit: total={len(all_sm_uassets)} classes={dict(sm_uasset_classes)}; "
        f"missing StaticMeshes to extract={len(extra_mesh_pkgs)}",
        file=sys.stderr,
        flush=True,
    )

    # 3. Parse all remaining 31 .umap maps (including Map_Save_WorldPartition __ExternalActors__)
    base_source_umaps = {
        m["source_umap"].casefold()
        for m in base_world.get("maps", {}).values()
        if m.get("source_umap")
    }
    all_umap_rels = sorted(
        p.relative_to(store.content_root).as_posix()
        for p in store.umap_paths.values()
    )
    remaining_umaps = [r for r in all_umap_rels if r.casefold() not in base_source_umaps]
    require(len(all_umap_rels) == 34 and len(remaining_umaps) == 31, f"unexpected_umap_counts:{len(all_umap_rels)}:{len(remaining_umaps)}")

    bp_mgr = MstBlueprints(store)
    raw_maps: dict[str, dict] = {}
    map_source_info: dict[str, dict] = {}
    ext_actor_total = 0

    for rel_umap in remaining_umaps:
        umap_path = store.content_root / rel_umap
        map_stem = umap_path.stem
        files = [umap_path]
        ext_rel_dir = rel_umap.removesuffix(".umap")
        ext_dir = store.content_root / "__ExternalActors__" / ext_rel_dir
        ext_files = sorted(ext_dir.rglob("*.uasset")) if ext_dir.is_dir() else []
        files.extend(ext_files)
        ext_actor_total += len(ext_files)
        print(f"Parsing map `{map_stem}` ({len(files)} package(s))...", file=sys.stderr, flush=True)
        raw_maps[map_stem] = extract_map_package_group(store, bp_mgr, files, is_world_partition=bool(ext_files))
        map_source_info[map_stem] = {
            "source_umap": rel_umap,
            "source_sha256": hashlib.sha256(umap_path.read_bytes()).hexdigest(),
            "external_actor_packages": len(ext_files),
        }

    # Gather all materials referenced by extra StaticMeshes + override materials in the 31 maps
    needed_mat_pkgs: set[str] = set()
    extra_mesh_mat_pkgs: dict[str, list[str]] = {}
    for pk in extra_mesh_pkgs:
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
                needed_mat_pkgs.add(mpk)
                mpkgs.append(mpk)
            else:
                mpkgs.append("")
        extra_mesh_mat_pkgs[pk] = mpkgs

    for mdata in raw_maps.values():
        for inst in mdata["instances"]:
            for omp in inst["override_mats"]:
                if omp and store.resolve_path(omp) is not None:
                    needed_mat_pkgs.add(omp)

    # 4. Resolve extra materials & decode newly required PBR textures into scene/textures_extra/
    mat_pkg_to_name: dict[str, str] = {}
    mat_pkg_to_id: dict[str, int] = {}
    brand_new_mat_pkgs: set[str] = set()

    # Reuse base material IDs where package stem already resolved in base materials.json
    base_pkg_to_mat_id: dict[str, int] = {}
    for rec in base_mesh_index.values():
        # Match by material name stem
        for mn, mid_v in zip(rec.get("material_names", []), rec.get("materials", [])):
            if isinstance(mid_v, int) and mid_v > 0:
                base_pkg_to_mat_id.setdefault(mn, mid_v)

    for mpk in sorted(needed_mat_pkgs):
        stem = Path(store.load(mpk).rel_path).stem
        if stem in base_materials_dict and stem in base_mat_name_to_id:
            mat_pkg_to_name[mpk] = stem
            mat_pkg_to_id[mpk] = base_mat_name_to_id[stem]
        else:
            brand_new_mat_pkgs.add(mpk)
            mat_pkg_to_id[mpk] = next_mat_id
            next_mat_id += 1

    textures_extra_dir = scene_dir / "textures_extra"
    textures_extra_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    tex_extra_index_path = textures_extra_dir / "texture-extra-index.json"
    prev_tex_extra = json.loads(tex_extra_index_path.read_bytes()) if (resume and tex_extra_index_path.is_file()) else {}

    materials_extra_defs: dict[str, dict] = {}
    tex_extra_index: dict[str, dict] = {}
    tex_pkg_to_rel: dict[str, str] = {}

    if brand_new_mat_pkgs:
        print(f"Resolving {len(brand_new_mat_pkgs)} extra Materials...", file=sys.stderr, flush=True)
        resolved_extra_mats, used_extra_tex = resolve_referenced_materials(
            store,
            brand_new_mat_pkgs,
            {pk: mat_pkg_to_id[pk] for pk in brand_new_mat_pkgs},
        )
        todo_tex: list[tuple[str, int, str, bool, LoadedPkg]] = []
        reused_from_base = 0
        reused_extra = 0

        # Index existing extra textures by (source_sha256, as_linear) for resume
        prev_extra_by_key: dict[tuple[str, bool], tuple[str, dict]] = {}
        for rel, meta in prev_tex_extra.items():
            src_sha = meta.get("source_sha256")
            if src_sha and (scene_dir / rel).is_file() and not (scene_dir / rel).is_symlink():
                prev_extra_by_key[(src_sha, bool(meta.get("as_linear", False)))] = (rel, meta)

        for tpk in sorted(used_extra_tex):
            tlp = store.load(tpk)
            roles = sorted(used_extra_tex[tpk])
            as_lin = bool(roles) and all(r in ("normal", "orm") for r in roles)
            cache_key = (tlp.sha256_hex, as_lin)
            if cache_key in existing_tex_by_key:
                tex_pkg_to_rel[tpk] = existing_tex_by_key[cache_key]
                reused_from_base += 1
                continue
            if resume and cache_key in prev_extra_by_key:
                prev_rel, prev_meta = prev_extra_by_key[cache_key]
                raw_png = (scene_dir / prev_rel).read_bytes()
                if hashlib.sha256(raw_png).hexdigest() == prev_meta.get("sha256"):
                    verify_png_bytes(raw_png, MAX_PNG_DIM)
                    tex_pkg_to_rel[tpk] = prev_rel
                    tex_extra_index[prev_rel] = prev_meta
                    existing_tex_by_key[cache_key] = prev_rel
                    reused_extra += 1
                    continue

            tid = next_tex_id
            next_tex_id += 1
            rel = f"textures_extra/{tid}.png"
            tex_pkg_to_rel[tpk] = rel
            existing_tex_by_key[cache_key] = rel
            todo_tex.append((tpk, tid, rel, as_lin, tlp))

        print(
            f"Decoding {len(todo_tex)} new extra PBR Texture2Ds "
            f"(reused_from_base={reused_from_base}, reused_extra={reused_extra})...",
            file=sys.stderr,
            flush=True,
        )
        if todo_tex:
            def _decode_job(item: tuple[str, int, str, bool, LoadedPkg]) -> tuple[str, int, str, bool, LoadedPkg, bytes]:
                tpk, tid, rel, as_lin, tlp = item
                return tpk, tid, rel, as_lin, tlp, decode_texture2d_png(tlp, bulk_decoder, as_lin)

            with ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 4)) as pool:
                for idx_t, (tpk, tid, rel, as_lin, tlp, png_bytes) in enumerate(pool.map(_decode_job, todo_tex), 1):
                    publish(scene_dir / rel, png_bytes)
                    w, h = struct.unpack_from(">II", png_bytes, 16)
                    tex_extra_index[rel] = {
                        "id": tid,
                        "name": Path(tlp.rel_path).stem,
                        "path": tlp.rel_path,
                        "package": tpk,
                        "source_sha256": tlp.sha256_hex,
                        "sha256": hashlib.sha256(png_bytes).hexdigest(),
                        "as_linear": as_lin,
                        "bytes": len(png_bytes),
                        "size": [w, h],
                        "roles": sorted(used_extra_tex[tpk]),
                    }
                    if idx_t % 100 == 0 or idx_t == len(todo_tex):
                        print(f"  Decoded {idx_t}/{len(todo_tex)} extra PNGs", file=sys.stderr, flush=True)

        stem_counts = Counter(m["stem"] for m in resolved_extra_mats.values())
        for mpk, m in sorted(resolved_extra_mats.items()):
            mname = m["stem"] if (stem_counts[m["stem"]] == 1 and m["stem"] not in base_materials_dict) else f"{m['stem']}@{m['id']}"
            mat_pkg_to_name[mpk] = mname
            materials_extra_defs[mname] = {
                "id": m["id"],
                "package": m["package"],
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

    # Remove stale PNGs in textures_extra/
    expected_extra_pngs = {Path(rel).name for rel in tex_extra_index}
    for item in textures_extra_dir.iterdir():
        if item.name == "texture-extra-index.json":
            continue
        if not item.is_symlink() and item.is_file() and item.name not in expected_extra_pngs:
            item.unlink()
    publish(
        tex_extra_index_path,
        json.dumps(tex_extra_index, sort_keys=True, indent=2, allow_nan=False).encode() + b"\n",
    )

    # 5. Cook all remaining StaticMeshes -> scene/meshes_extra/<id>.fpm
    meshes_extra_dir = scene_dir / "meshes_extra"
    meshes_extra_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    mesh_extra_idx_path = scene_dir / "mesh-extra-index.json"
    prev_extra_meshes = json.loads(mesh_extra_idx_path.read_bytes()) if (resume and mesh_extra_idx_path.is_file()) else {}
    prev_by_pkg = {v.get("package"): v for v in prev_extra_meshes.values() if v.get("package")}

    mesh_extra_records: dict[str, dict] = {}
    cook_jobs: list[tuple[int, str, str, str]] = []
    reused_meshes = 0

    for pk in extra_mesh_pkgs:
        mid = extra_pkg_to_mid[pk]
        lp = store.load(pk)
        out_path = meshes_extra_dir / f"{mid}.fpm"
        old = prev_by_pkg.get(pk, {})
        expected_mat_ids = [mat_pkg_to_id.get(mpk, 0) if mpk else 0 for mpk in extra_mesh_mat_pkgs[pk]]
        if (
            resume
            and old.get("id") == mid
            and old.get("source_sha256") == lp.sha256_hex
            and old.get("materials") == expected_mat_ids
            and out_path.is_file()
            and not out_path.is_symlink()
        ):
            raw_fpm = out_path.read_bytes()
            if hashlib.sha256(raw_fpm).hexdigest() == old.get("sha256"):
                validate_mesh(raw_fpm, old)
                mat_names = [mat_pkg_to_name.get(mpk, "WorldGridMaterial") if mpk else "WorldGridMaterial" for mpk in extra_mesh_mat_pkgs[pk]]
                mesh_extra_records[str(mid)] = {**old, "material_names": mat_names}
                reused_meshes += 1
                continue
        cook_jobs.append((mid, pk, str(lp.path), str(out_path)))

    print(
        f"Cooking {len(cook_jobs)} remaining StaticMeshes into scene/meshes_extra/ ({reused_meshes} reused)...",
        file=sys.stderr,
        flush=True,
    )
    if cook_jobs:
        workers = min(8, os.cpu_count() or 4)
        with ProcessPoolExecutor(
            max_workers=workers,
            initializer=_init_mesh_worker,
            initargs=(str(codec) if codec else None, mat_pkg_to_id, str(root), str(engine_content) if engine_content else None),
        ) as pool:
            for done_idx, rec in enumerate(pool.map(_cook_mesh_worker, cook_jobs), 1):
                mid = rec["id"]
                mat_names = [mat_pkg_to_name.get(mpk, "WorldGridMaterial") if mpk else "WorldGridMaterial" for mpk in rec["material_pkgs"]]
                mesh_extra_records[str(mid)] = {
                    "id": mid,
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
                if done_idx % 50 == 0 or done_idx == len(cook_jobs):
                    print(f"  Cooked {done_idx}/{len(cook_jobs)} extra StaticMeshes", file=sys.stderr, flush=True)

    # Remove stale .fpm files in meshes_extra/
    expected_fpms = {f"{rec['id']}.fpm" for rec in mesh_extra_records.values()}
    for item in meshes_extra_dir.iterdir():
        if not item.is_symlink() and item.is_file() and item.name not in expected_fpms:
            item.unlink()

    publish(
        mesh_extra_idx_path,
        json.dumps(mesh_extra_records, sort_keys=True, indent=2, allow_nan=False).encode() + b"\n",
    )

    # Combined mesh lookup covering 100% of base + extra StaticMeshes
    all_mesh_by_pkg: dict[str, dict] = {**base_pkg_to_rec}
    for rec in mesh_extra_records.values():
        all_mesh_by_pkg[rec["package"].casefold()] = rec

    # Verify 100% DT_Buildables / DT_Items / DT_Farmables / DT_Fishes coverage
    dt_coverage = extract_datatable_mesh_audit(root, store, all_mesh_by_pkg)
    for dt_name, dinfo in dt_coverage.items():
        require(not dinfo.get("unresolved"), f"unresolved_datatable_meshes:{dt_name}:{dinfo.get('unresolved')}")

    meshes_extra_mat_map = {
        str(rec["id"]): rec["material_names"]
        for rec in sorted(mesh_extra_records.values(), key=lambda r: r["id"])
    }
    base_sm_count = sum(1 for rec in base_mesh_index.values() if Path(rec["path"]).name.startswith("SM_"))
    extra_sm_count = sum(1 for rec in mesh_extra_records.values() if Path(rec["path"]).name.startswith("SM_"))
    sm_audit = {
        "total_sm_uassets": len(all_sm_uassets),
        "base_sm_static_meshes": base_sm_count,
        "extra_sm_static_meshes": extra_sm_count,
        "total_sm_static_meshes": base_sm_count + extra_sm_count,
        "non_static_mesh_sm_uassets": len(non_sm_static_assets),
        "sm_uasset_primary_classes": dict(sorted(sm_uasset_classes.items())),
        "non_static_mesh_samples": {k: non_sm_static_assets[k] for k in sorted(non_sm_static_assets)[:20]},
    }
    require(
        sm_audit["total_sm_static_meshes"] + sm_audit["non_static_mesh_sm_uassets"] == sm_audit["total_sm_uassets"],
        "sm_uasset_audit_mismatch",
    )

    materials_extra_out = {
        "schema": "foreplay.mst_materials_extra/1",
        "counts": {
            "extra_meshes": len(mesh_extra_records),
            "extra_materials": len(materials_extra_defs),
            "extra_textures_png": len(tex_extra_index),
            "base_materials_reused": sum(1 for pk in needed_mat_pkgs if pk not in brand_new_mat_pkgs),
        },
        "sm_uasset_audit": sm_audit,
        "datatable_coverage": dt_coverage,
        "meshes": meshes_extra_mat_map,
        "materials": materials_extra_defs,
    }
    publish(
        scene_dir / "materials_extra.json",
        json.dumps(materials_extra_out, sort_keys=True, indent=2, allow_nan=False).encode() + b"\n",
    )

    # 6. Build scene/maps_extra.json & LI_Save / Map_Save_WorldPartition terrains
    ident_ue = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0]
    maps_out: dict[str, dict] = {}
    total_actors = total_instances = total_lights = total_starts = total_spawners = total_landscapes = 0

    for map_stem in sorted(raw_maps):
        rmap = raw_maps[map_stem]
        insts_out: list[dict] = []
        b_min = [math.inf, math.inf, math.inf]
        b_max = [-math.inf, -math.inf, -math.inf]

        for raw_inst in rmap["instances"]:
            m_rec = all_mesh_by_pkg.get(raw_inst["mesh_pkg"].casefold())
            if m_rec is None:
                continue
            fp_xform = ue_instance_to_fp(ident_ue, raw_inst["mat_ue"])
            mat_cols = flat_mat4_to_cols(fp_xform["matrix_fp"])
            wpos = [round(float(fp_xform["position_m"][k]), 6) for k in range(3)]
            mb_min, mb_max = m_rec["bounds_ue_cm"]
            m = raw_inst["mat_ue"]
            for x in (mb_min[0], mb_max[0]):
                for y in (mb_min[1], mb_max[1]):
                    for z in (mb_min[2], mb_max[2]):
                        wx = m[0] * x + m[4] * y + m[8] * z + m[12]
                        wy = m[1] * x + m[5] * y + m[9] * z + m[13]
                        wz = m[2] * x + m[6] * y + m[10] * z + m[14]
                        fp = ue_to_fp_point((wx, wy, wz))
                        for a_idx in range(3):
                            b_min[a_idx] = min(b_min[a_idx], fp[a_idx])
                            b_max[a_idx] = max(b_max[a_idx], fp[a_idx])

            ov_names = [
                (
                    mat_pkg_to_name.get(mpk)
                    or (Path(store.load(mpk).rel_path).stem if Path(store.load(mpk).rel_path).stem in base_materials_dict else None)
                )
                if (mpk and store.resolve_path(mpk) is not None)
                else None
                for mpk in raw_inst["override_mats"]
            ]
            inst_rec: dict = {
                "mesh_id": m_rec["id"],
                "mesh_name": m_rec["name"],
                "mesh_file": m_rec["file"],
                "role": raw_inst["role"],
                "actor_name": raw_inst["actor_name"],
                "actor_class": raw_inst["actor_class"],
                "world_pos": wpos,
                "matrix_fp": mat_cols,
            }
            if any(v is not None for v in ov_names):
                inst_rec["material_overrides"] = ov_names
            if raw_inst.get("spline") is not None:
                inst_rec["spline"] = raw_inst["spline"]
            insts_out.append(inst_rec)

        # Resolve mesh IDs inside each actor's parts
        actors_out: list[dict] = []
        for a in rmap["actors"]:
            parts_clean: list[dict] = []
            mesh_ids_set: list[int] = []
            for pt in a["parts"]:
                m_rec = all_mesh_by_pkg.get(pt["mesh_pkg"].casefold())
                mid = m_rec["id"] if m_rec else 0
                if mid and mid not in mesh_ids_set:
                    mesh_ids_set.append(mid)
                pt_out = {
                    "id": pt["id"],
                    "name": pt["name"],
                    "class": pt["class"],
                    "mesh_id": mid,
                    "mesh_name": m_rec["name"] if m_rec else pt["mesh_pkg"].split("/")[-1],
                    "mesh_file": m_rec["file"] if m_rec else None,
                    "mesh_package": pt["mesh_pkg"],
                    "hidden": pt["hidden"],
                    "role": pt["role"],
                    "world_pos": pt["world_pos"],
                    "matrix_fp": pt["matrix_fp"],
                    "instance_count": pt["instance_count"],
                }
                if "spline" in pt:
                    pt_out["spline"] = pt["spline"]
                parts_clean.append(pt_out)
            actors_out.append({
                "id": a["id"],
                "owner_package": a["owner_package"],
                "class": a["class"],
                "name": a["name"],
                "label": a["label"],
                "guid": a["guid"],
                "hidden": a["hidden"],
                "tags": a["tags"],
                "world_pos": a["world_pos"],
                "rotation_quat_fp": a["rotation_quat_fp"],
                "scale_fp": a["scale_fp"],
                "matrix_fp": a["matrix_fp"],
                "is_player_start": a["is_player_start"],
                "spawner_category": a["spawner_category"],
                "mesh_ids": mesh_ids_set,
                "parts": parts_clean,
                "skeletal_meshes": a["skeletal_meshes"],
                "lights": a["lights"],
            })

        # Landscape extraction for LI_Save and Map_Save_WorldPartition
        land_meta = None
        slug = re.sub(r"[^a-z0-9]+", "_", map_stem.casefold()).strip("_")
        if rmap["wp_landscape_parent"] is not None and rmap["wp_landscape_proxies"]:
            print(f"Assembling WorldPartition landscape for `{map_stem}` ({len(rmap['wp_landscape_proxies'])} proxies)...", file=sys.stderr, flush=True)
            land_meta = extract_partition_landscape_f32(
                rmap["wp_landscape_parent"],
                rmap["wp_landscape_proxies"],
                bulk_decoder,
                f"landscape_{slug}.f32",
                scene_dir,
            )
        elif rmap["single_landscape"] is not None:
            print(f"Extracting single landscape for `{map_stem}`...", file=sys.stderr, flush=True)
            slp, srow = rmap["single_landscape"]
            land_meta = extract_single_landscape_f32(
                slp,
                srow,
                bulk_decoder,
                f"landscape_{slug}.f32",
                scene_dir,
            )

        if land_meta is not None:
            total_landscapes += 1
            for a_idx in range(3):
                b_min[a_idx] = min(b_min[a_idx], land_meta["bounds_fp_m"]["min"][a_idx])
                b_max[a_idx] = max(b_max[a_idx], land_meta["bounds_fp_m"]["max"][a_idx])

        if not all(math.isfinite(x) for x in b_min):
            b_min, b_max = [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]

        player_starts_out = [
            {
                "name": st["name"],
                "label": st["label"],
                "class": st["class"],
                "tag": st["tag"],
                "world_pos": st["world_pos"],
                "forward_fp": st["forward_fp"],
                "matrix_fp": st["matrix_fp"],
            }
            for st in rmap["starts"]
        ]
        if rmap["starts"]:
            st0 = rmap["starts"][0]
            s_pos = ue_to_fp_point(st0["pos_cm"])
            s_fwd = ue_to_fp_dir(st0["fwd_ue"])
            s_tgt = [s_pos[k] + s_fwd[k] * 12.0 for k in range(3)]
        elif rmap["cameras"]:
            cam0 = rmap["cameras"][0]
            s_pos = ue_to_fp_point(cam0["pos_cm"])
            s_fwd = ue_to_fp_dir(cam0["fwd_ue"])
            s_tgt = [s_pos[k] + s_fwd[k] * 12.0 for k in range(3)]
        else:
            cx = 0.5 * (b_min[0] + b_max[0])
            cy = 0.5 * (b_min[1] + b_max[1]) + 2.0
            cz = 0.5 * (b_min[2] + b_max[2])
            s_pos = [cx - 8.0, cy, cz]
            s_tgt = [cx, cy - 1.0, cz]

        water_level_y = round(rmap["water_levels_cm"][0] * 0.01, 4) if rmap["water_levels_cm"] else None
        src_info = map_source_info[map_stem]

        total_actors += len(actors_out)
        total_instances += len(insts_out)
        total_lights += len(rmap["lights"])
        total_starts += len(player_starts_out)
        total_spawners += len(rmap["spawners"])

        maps_out[map_stem] = {
            "name": map_stem,
            "slug": slug,
            "source_umap": src_info["source_umap"],
            "source_sha256": src_info["source_sha256"],
            "external_actor_packages": src_info["external_actor_packages"],
            "default_game_mode": rmap["default_game_mode"] or None,
            "spawn_pos": [round(x, 4) for x in s_pos],
            "spawn_target": [round(x, 4) for x in s_tgt],
            "water_level_y": water_level_y,
            "bounds_fp_m": {
                "min": [round(x, 4) for x in b_min],
                "max": [round(x, 4) for x in b_max],
            },
            "landscape": land_meta,
            "player_starts": player_starts_out,
            "lights": rmap["lights"],
            "spawners": rmap["spawners"],
            "signs": rmap["signs"],
            "level_instances": rmap["level_instances"],
            "instances": insts_out,
            "actors": actors_out,
        }

    maps_extra_doc = {
        "schema": "foreplay.mst_maps_extra/1",
        "coordinate_system": base_world["coordinate_system"],
        "source_root": str(root),
        "counts": {
            "maps": len(maps_out),
            "base_maps": len(base_world.get("maps", {})),
            "total_all_umaps": len(maps_out) + len(base_world.get("maps", {})),
            "external_actor_packages": ext_actor_total,
            "total_actors": total_actors,
            "total_instances": total_instances,
            "total_lights": total_lights,
            "total_player_starts": total_starts,
            "total_spawners": total_spawners,
            "landscapes": total_landscapes,
        },
        "maps": maps_out,
    }
    publish(
        scene_dir / "maps_extra.json",
        json.dumps(maps_extra_doc, sort_keys=True, separators=(",", ":"), allow_nan=False).encode(),
    )

    return {
        "source_root": str(root),
        "sm_audit": sm_audit,
        "extra_meshes": len(mesh_extra_records),
        "extra_materials": len(materials_extra_defs),
        "extra_textures_png": len(tex_extra_index),
        "extra_maps": maps_extra_doc["counts"],
    }


# ---------------------------------------------------------------------------
# Offline Verification
# ---------------------------------------------------------------------------

def verify_all(scene_dir: Path) -> dict:
    """Offline source-free verification of base scene integrity + all extra meshes, textures, materials, and 31 maps."""
    # 1. Verify existing base scene/world.json & mesh-index.json & materials.json remain intact
    base_mesh_idx = json.loads((scene_dir / "mesh-index.json").read_bytes())
    base_mats = json.loads((scene_dir / "materials.json").read_bytes())
    base_world = json.loads((scene_dir / "world.json").read_bytes())
    require(len(base_world.get("maps", {})) == 3, "base_world_maps_altered")
    require(len(base_mesh_idx) > 0, "base_mesh_index_empty")

    # 2. Verify mesh-extra-index.json & scene/meshes_extra/*.fpm
    mesh_extra_path = scene_dir / "mesh-extra-index.json"
    meshes_extra_dir = scene_dir / "meshes_extra"
    require(mesh_extra_path.is_file() and meshes_extra_dir.is_dir(), "missing_mesh_extra_outputs")

    extra_mesh_idx: dict[str, dict] = json.loads(mesh_extra_path.read_bytes())
    require(len(extra_mesh_idx) > 0, "empty_mesh_extra_index")
    require(set(base_mesh_idx).isdisjoint(set(extra_mesh_idx)), "mesh_id_collision_with_base")

    disk_fpms = {p.name for p in meshes_extra_dir.iterdir() if not p.name.startswith(".") and p.is_file()}
    expected_fpms = {f"{mid}.fpm" for mid in extra_mesh_idx}
    require(disk_fpms == expected_fpms, f"meshes_extra_disk_mismatch:{len(disk_fpms)}!={len(expected_fpms)}")

    mesh_stats = Counter()
    all_mesh_ids: set[int] = {int(k) for k in base_mesh_idx}
    for mid_str, row in extra_mesh_idx.items():
        mid = int(mid_str)
        require(row["id"] == mid and row["file"] == f"meshes_extra/{mid}.fpm", f"bad_extra_mesh_row:{mid_str}")
        fpm_path = scene_dir / row["file"]
        require(fpm_path.is_file() and not fpm_path.is_symlink(), f"missing_extra_fpm:{row['file']}")
        raw = fpm_path.read_bytes()
        require(hashlib.sha256(raw).hexdigest() == row["sha256"], f"extra_fpm_sha_mismatch:{mid_str}")
        sec = validate_mesh(raw, row)
        require(0 < row["vertices"] <= MAX_FPM_VERTS and 0 < row["triangles"] * 3 <= MAX_FPM_INDICES, f"oversized_extra_fpm:{mid_str}")
        points = memoryview(raw)[20 + 12 * sec : 20 + 12 * sec + 32 * row["vertices"]].cast("f")
        computed_bounds = [[fn(points[axis::8]) for axis in range(3)] for fn in (min, max)]
        del points
        require(row["bounds_ue_cm"] == computed_bounds, f"extra_fpm_bounds_mismatch:{mid_str}")
        all_mesh_ids.add(mid)
        mesh_stats.update(meshes=1, vertices=row["vertices"], triangles=row["triangles"], sections=sec, bytes=len(raw))

    # 3. Verify textures_extra/ & materials_extra.json & 989 SM_* audit + DataTables
    tex_extra_dir = scene_dir / "textures_extra"
    tex_extra_idx_path = tex_extra_dir / "texture-extra-index.json"
    mats_extra_path = scene_dir / "materials_extra.json"
    require(tex_extra_dir.is_dir() and tex_extra_idx_path.is_file() and mats_extra_path.is_file(), "missing_extra_mat_tex_manifests")

    tex_extra_idx: dict[str, dict] = json.loads(tex_extra_idx_path.read_bytes())
    mats_extra: dict = json.loads(mats_extra_path.read_bytes())
    require(mats_extra.get("schema") == "foreplay.mst_materials_extra/1", "bad_materials_extra_schema")
    require(set(mats_extra["meshes"]) == set(extra_mesh_idx), "materials_extra_mesh_coverage_mismatch")

    sm_audit = mats_extra["sm_uasset_audit"]
    require(sm_audit["total_sm_uassets"] == 989, f"expected_989_sm_uassets:{sm_audit['total_sm_uassets']}")
    require(
        sm_audit["base_sm_static_meshes"] + sm_audit["extra_sm_static_meshes"] + sm_audit["non_static_mesh_sm_uassets"] == 989,
        "incomplete_989_sm_coverage",
    )
    for dt_name, _, in CORE_DATATABLES:
        dt_info = mats_extra["datatable_coverage"].get(dt_name, {})
        require(dt_info.get("resolved_count", 0) > 0 and not dt_info.get("unresolved"), f"bad_datatable_coverage:{dt_name}")

    disk_tex_pngs = {
        f"textures_extra/{p.name}"
        for p in tex_extra_dir.iterdir()
        if not p.name.startswith(".") and p.name != "texture-extra-index.json" and p.is_file()
    }
    require(disk_tex_pngs == set(tex_extra_idx), f"textures_extra_disk_mismatch:{len(disk_tex_pngs)}!={len(tex_extra_idx)}")

    verified_png_bytes = 0
    for rel, meta in tex_extra_idx.items():
        p = scene_dir / rel
        require(p.is_file() and not p.is_symlink(), f"missing_extra_png:{rel}")
        raw_png = p.read_bytes()
        require(len(raw_png) == meta["bytes"] and hashlib.sha256(raw_png).hexdigest() == meta["sha256"], f"extra_png_digest_mismatch:{rel}")
        w, h = verify_png_bytes(raw_png, MAX_PNG_DIM)
        require([w, h] == meta["size"], f"extra_png_dim_mismatch:{rel}")
        verified_png_bytes += len(raw_png)

    base_mat_defs = base_mats.get("materials", {})
    extra_mat_defs = mats_extra.get("materials", {})
    for mname, mdef in extra_mat_defs.items():
        for slot in ("albedo", "normal", "orm", "emissive"):
            trel = mdef[slot]
            if trel is not None:
                if trel.startswith("textures_extra/"):
                    require(trel in tex_extra_idx, f"missing_extra_tex_ref:{mname}:{trel}")
                else:
                    require((scene_dir / trel).is_file(), f"missing_base_tex_ref:{mname}:{trel}")

    for mid_str, mnames in mats_extra["meshes"].items():
        for mn in mnames:
            require(mn in extra_mat_defs or mn in base_mat_defs, f"missing_extra_mesh_mat:{mid_str}:{mn}")

    # 4. Verify maps_extra.json (31 maps, transforms, mesh IDs, landscapes)
    maps_extra_path = scene_dir / "maps_extra.json"
    require(maps_extra_path.is_file(), "missing_maps_extra_json")
    maps_extra = json.loads(maps_extra_path.read_bytes())
    require(maps_extra.get("schema") == "foreplay.mst_maps_extra/1", "bad_maps_extra_schema")

    maps_dict: dict[str, dict] = maps_extra.get("maps", {})
    require(len(maps_dict) == 31, f"expected_31_extra_maps:{len(maps_dict)}")
    base_umaps = {m["source_umap"].casefold() for m in base_world["maps"].values()}
    extra_umaps = {m["source_umap"].casefold() for m in maps_dict.values()}
    require(base_umaps.isdisjoint(extra_umaps) and len(base_umaps | extra_umaps) == 34, "total_34_umaps_mismatch")

    checked_instances = 0
    checked_actors = 0
    checked_lights = 0
    checked_starts = 0
    checked_spawners = 0
    verified_landscapes: dict[str, dict] = {}

    for mkey, mdata in maps_dict.items():
        require(len(mdata["spawn_pos"]) == 3 and all(map(math.isfinite, mdata["spawn_pos"])), f"bad_spawn_pos:{mkey}")
        require(len(mdata["spawn_target"]) == 3 and all(map(math.isfinite, mdata["spawn_target"])), f"bad_spawn_target:{mkey}")

        for inst in mdata["instances"]:
            checked_instances += 1
            require(inst["mesh_id"] in all_mesh_ids, f"broken_inst_mesh_id:{mkey}:{inst['mesh_id']}")
            require((scene_dir / inst["mesh_file"]).is_file(), f"missing_inst_mesh_file:{mkey}:{inst['mesh_file']}")
            require(len(inst["world_pos"]) == 3 and all(map(math.isfinite, inst["world_pos"])), f"bad_inst_pos:{mkey}")
            mat_fp = inst["matrix_fp"]
            require(len(mat_fp) == 4 and all(len(c) == 4 and all(map(math.isfinite, c)) for c in mat_fp), f"bad_inst_mat:{mkey}")
            for ov in inst.get("material_overrides", []):
                if ov is not None:
                    require(ov in extra_mat_defs or ov in base_mat_defs, f"missing_override_mat:{mkey}:{ov}")

        for actor in mdata["actors"]:
            checked_actors += 1
            require(len(actor["world_pos"]) == 3 and all(map(math.isfinite, actor["world_pos"])), f"bad_actor_pos:{mkey}")
            mat_fp = actor["matrix_fp"]
            require(len(mat_fp) == 4 and all(len(c) == 4 and all(map(math.isfinite, c)) for c in mat_fp), f"bad_actor_mat:{mkey}")
            for pt in actor["parts"]:
                if pt["mesh_id"]:
                    require(pt["mesh_id"] in all_mesh_ids, f"broken_part_mesh_id:{mkey}:{pt['mesh_id']}")
                    require((scene_dir / pt["mesh_file"]).is_file(), f"missing_part_mesh_file:{mkey}:{pt['mesh_file']}")

        for lgt in mdata["lights"]:
            checked_lights += 1
            require(len(lgt["world_pos"]) == 3 and all(map(math.isfinite, lgt["world_pos"])), f"bad_light_pos:{mkey}")
        for ps in mdata["player_starts"]:
            checked_starts += 1
            require(len(ps["world_pos"]) == 3 and all(map(math.isfinite, ps["world_pos"])), f"bad_ps_pos:{mkey}")
        for sp in mdata["spawners"]:
            checked_spawners += 1
            require(len(sp["world_pos"]) == 3 and all(map(math.isfinite, sp["world_pos"])), f"bad_spawner_pos:{mkey}")

        lnd = mdata.get("landscape")
        if lnd is not None:
            lpath = scene_dir / lnd["file"]
            require(lpath.is_file() and not lpath.is_symlink(), f"missing_landscape_f32:{mkey}")
            raw_f32 = lpath.read_bytes()
            require(len(raw_f32) == lnd["width"] * lnd["height"] * 4 == lnd["bytes"], f"bad_landscape_size:{mkey}")
            require(hashlib.sha256(raw_f32).hexdigest() == lnd["sha256"], f"bad_landscape_sha:{mkey}")
            floats = memoryview(raw_f32).cast("f")
            require(all(map(math.isfinite, floats)), f"nonfinite_landscape:{mkey}")
            verified_landscapes[mkey] = {
                "file": lnd["file"],
                "width": lnd["width"],
                "height": lnd["height"],
                "proxies": lnd.get("proxies", 0),
                "min_y_m": lnd["min_y_m"],
                "max_y_m": lnd["max_y_m"],
            }

    return {
        "base_world_maps": len(base_world["maps"]),
        "base_meshes": len(base_mesh_idx),
        "extra_meshes": dict(mesh_stats),
        "total_meshes_covered": len(all_mesh_ids),
        "sm_uasset_audit": sm_audit,
        "datatable_coverage": {
            k: {"static_mesh_refs": v["static_mesh_refs"], "resolved_count": v["resolved_count"], "unresolved": len(v["unresolved"])}
            for k, v in mats_extra["datatable_coverage"].items()
        },
        "extra_materials": len(extra_mat_defs),
        "extra_textures_png": len(tex_extra_idx),
        "extra_textures_bytes": verified_png_bytes,
        "extra_maps": len(maps_dict),
        "total_umaps_covered": len(base_world["maps"]) + len(maps_dict),
        "checked_actors": checked_actors,
        "checked_instances": checked_instances,
        "checked_lights": checked_lights,
        "checked_player_starts": checked_starts,
        "checked_spawners": checked_spawners,
        "verified_landscapes": verified_landscapes,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=None, help="MST UE project root.")
    parser.add_argument("--engine-content", type=Path, default=None, help="UE 5.x Engine/Content path.")
    parser.add_argument("--codec", type=Path, default=None, help="Optional foreplay-surface-codec binary.")
    parser.add_argument("--scene-dir", type=Path, default=SCENE_DIR, help="Target hyper-mst/scene/ directory.")
    parser.add_argument("--resume", action="store_true", help="Reuse digest-matched extra .fpm and .png files.")
    parser.add_argument("--verify", action="store_true", help="Run offline verification only.")
    args = parser.parse_args()

    require(sys.byteorder == "little", "little_endian_required")
    scene_dir = args.scene_dir.resolve()
    require(scene_dir.is_relative_to(ARCHIVE.resolve()) and not scene_dir.is_symlink(), "unsafe_scene_dir")

    if not args.verify:
        root = discover_ue_root(args.root)
        engine_content = discover_engine_content(args.engine_content)
        codec = discover_codec(args.codec)
        run_extraction(root, engine_content, codec, scene_dir, resume=args.resume)

    summary = verify_all(scene_dir)
    print(json.dumps(summary, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
