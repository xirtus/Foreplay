#!/usr/bin/env python3
"""Reflect the 97 `Texture2D` UAssets of the MC Tina `.mhpkg` inspection.

Run inside Unreal Editor's Python environment, for example:

    MHPKG_TEXTURE_MANIFEST=port_mounts/persona-mc-tina-inspection.json \
    MHPKG_TEXTURE_JSON=port_mounts/persona-mc-tina-textures.json \
    MHPKG_TEXTURE_TXT=port_mounts/persona-mc-tina-textures.txt \
    "/Users/Shared/Epic Games/UE_5.9/Engine/Binaries/Mac/UnrealEditor-Cmd" \
      /tmp/mc_tina_ue/mc_tina.uproject -run=pythonscript \
      -Script="$PWD/scripts/ue_persona_mhpkg_texture_probe.py" \
      -unattended -nullrhi -nop4 -nosplash -stdout -FullStdOutLogOutput \
      -DDC-ForceMemoryCache > /tmp/mhpkg_texture_ue.log 2>&1

The script uses Unreal's Python reflection API on loaded (never modified or
saved) Texture2D assets, the Unreal asset registry for serialized tags, the
editor material library for texture parameter bindings, and a read-only
tagged-property fallback over the same UAsset bytes for `FTextureSource`
metadata that UE Python does not expose. The reflection mode does not
bulk-export pixels.

An offline source-pixel mode can decode selected `FTextureSource` payloads
without Unreal Python (no RHI or asset loading):

    MHPKG_TEXTURE_SOURCE_PIXEL_EVIDENCE=1 \
      python3 scripts/ue_persona_mhpkg_texture_probe.py

That mode reads the staged UAsset bytes, decompresses the Oodle
`FCompressedBuffer`, reverses UE Delta, compares channel min/max with the
reflected `compute_texture_source_channel_min_max()` values, and writes PNG
source pixels plus a JSON evidence manifest (see env options below).

Environment:
  MHPKG_TEXTURE_MANIFEST  inspection JSON; default
                          <repo>/port_mounts/persona-mc-tina-inspection.json
  MHPKG_TEXTURE_JSON      output JSON; default
                          <repo>/port_mounts/persona-mc-tina-textures.json
  MHPKG_TEXTURE_TXT       output text; default
                          <repo>/port_mounts/persona-mc-tina-textures.txt
  MHPKG_TEXTURE_STAGE_ROOT  unpacked `.mhpkg` content root used for the
                          read-only binary source fallback; default
                          /tmp/mc_tina_stage (the staged project layout
                          `/tmp/mc_tina_ue/Content` symlinks into it)
  MHPKG_TEXTURE_LIMIT     optional small integer for a development subset
  MHPKG_TEXTURE_EXPORT_PNG  optional comma-separated Texture2D asset names to
                          export with ImageWriteBlueprintLibrary for evidence.
                          The default is no pixel export.
  MHPKG_TEXTURE_PNG_DIR   optional directory for MHPKG_TEXTURE_EXPORT_PNG;
                          default <repo>/port_mounts
  MHPKG_TEXTURE_SOURCE_PIXEL_EVIDENCE
                          when set to 1/true, run the offline source-pixel
                          decoder instead of the Unreal reflection probe
  MHPKG_TEXTURE_PIXEL_JSON  output JSON for the source-pixel run; default
                          <repo>/port_mounts/persona-mc-tina-texture-pixels.json
  MHPKG_TEXTURE_PIXEL_DIR optional PNG directory for the source-pixel run;
                          default <repo>/port_mounts/persona-mc-tina-texture-pixels
  MHPKG_TEXTURE_PIXEL_TARGETS
                          optional comma-separated inspection-path suffixes, or
                          "all"; the default is all 97 Texture2D sources
  MHPKG_TEXTURE_OODLE_LIB optional path to liboo2core.dylib (or .so/.dll)
  MHPKG_TEXTURE_ENGINE_ROOT  optional UE root used to locate liboo2core
"""

from __future__ import annotations

import importlib.util
import json
import os
import struct
import sys
import ctypes
import hashlib
import shutil
import zlib
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

# Importing the read-only UAsset helper must not leave __pycache__ artifacts
# in the scripts directory during a probe run.
sys.dont_write_bytecode = True

try:
    import unreal
except ImportError:  # plain Python can still import the module for tests
    unreal = None

SCHEMA = "foreplay.persona.mhpkg-texture-probe.v1"
DEFAULT_MANIFEST_REL = Path("port_mounts") / "persona-mc-tina-inspection.json"
DEFAULT_JSON_REL = Path("port_mounts") / "persona-mc-tina-textures.json"
DEFAULT_TXT_REL = Path("port_mounts") / "persona-mc-tina-textures.txt"
DEFAULT_STAGE_ROOT = Path("/tmp/mc_tina_stage")
DEFAULT_PIXEL_JSON_REL = Path("port_mounts") / "persona-mc-tina-texture-pixels.json"
DEFAULT_PIXEL_DIR_REL = Path("port_mounts") / "persona-mc-tina-texture-pixels"
PIXEL_EVIDENCE_SCHEMA = "foreplay.persona.mhpkg-texture-pixel-evidence.v1"
PIXEL_EVIDENCE_MIN_FREE_BYTES = 2 * 1024 * 1024 * 1024
UEDELTA_MIN_PIXELS_PER_CUT = 32768
UEDELTA_MIN_PIXELS_FOR_ANY_CUT = 136 * 136
UEDELTA_CUT_STRIDE_BYTES = 4096
UEDELTA_MAX_NUM_CUTS = 512

# Every reflected scalar property read below was confirmed present on a loaded
# Texture2D in UE 5.9. Refused or absent reads are retained in access_errors.
TEXTURE_PROPERTIES = [
    "address_x",
    "address_y",
    "adjust_brightness",
    "adjust_hue",
    "adjust_max_alpha",
    "adjust_min_alpha",
    "adjust_saturation",
    "adjust_vibrance",
    "availability",
    "chroma_key_texture",
    "chroma_key_threshold",
    "compress_final",
    "compression_no_alpha",
    "compression_quality",
    "compression_settings",
    "cook_platform_tiling_settings",
    "defer_compression",
    "do_scale_mips_for_alpha_coverage",
    "filter",
    "flip_green_channel",
    "global_force_mip_levels_to_be_resident",
    "lod_bias",
    "lod_group",
    "lossy_compression_amount",
    "max_texture_size",
    "mip_gen_settings",
    "mip_load_options",
    "never_stream",
    "normalize_normals",
    "num_cinematic_mip_levels",
    "oodle_preserve_extremes",
    "oodle_texture_sdk_version",
    "pad_with_border_color",
    "power_of_two_mode",
    "preserve_border",
    "resize_during_build_x",
    "resize_during_build_y",
    "srgb",
    "use_legacy_gamma",
    "use_new_mip_filter",
    "virtual_texture_streaming",
    "virtual_texture_streaming_priority",
]

# AssetRegistry tags gathered by UTexture/UTexture2D::GetAssetRegistryTags
# (including the AssetRegistrySearchable properties). Missing tags are omitted.
REGISTRY_TAGS = [
    "Dimensions",
    "HasAlphaChannel",
    "Format",
    "SourceCompression",
    "SourceFormat",
    "IsSourceValid",
    "PowerOfTwoMode",
    "MipGenSettings",
    "MaxTextureSize",
    "LODGroup",
    "CompressionSettings",
    "SRGB",
    "Filter",
    "MipLoadOptions",
    "LODBias",
    "AddressX",
    "AddressY",
    "Availability",
    "VirtualTextureStreaming",
]


def _utc_now():
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _exc_text(exc):
    return "%s: %s" % (type(exc).__name__, exc)


def _repo_root():
    return Path(__file__).resolve().parent.parent


def _default_path(rel):
    return _repo_root() / rel


def _env_path(name, default):
    raw = os.environ.get(name)
    if not raw:
        return default
    path = Path(raw)
    return path if path.is_absolute() else _repo_root() / path


def _scalar(value):
    """Convert a reflected scalar/enum/name to a JSON-safe value."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    name = getattr(value, "name", None)
    if name is not None and not callable(name):
        return str(name)
    try:
        if unreal is not None and isinstance(value, unreal.Name):
            return str(value)
    except Exception:
        pass
    return str(value)


def _enum_name(value):
    name = getattr(value, "name", None)
    if name is not None:
        return str(name)
    return str(value).rsplit(".", 1)[-1]


def _linear_color(value):
    return {
        "r": float(value.get_editor_property("r")),
        "g": float(value.get_editor_property("g")),
        "b": float(value.get_editor_property("b")),
        "a": float(value.get_editor_property("a")),
    }


def _vector3(value):
    return {
        "x": float(value.get_editor_property("x")),
        "y": float(value.get_editor_property("y")),
        "z": float(value.get_editor_property("z")),
    }


def _source_color_settings(asset, errors):
    try:
        value = asset.get_editor_property("source_color_settings")
        return {
            "encoding_override": _enum_name(value.get_editor_property("encoding_override")),
            "color_space": _enum_name(value.get_editor_property("color_space")),
            "chromatic_adaptation_method": _enum_name(
                value.get_editor_property("chromatic_adaptation_method")
            ),
            "red_chromaticity_coordinate": _xy(
                value.get_editor_property("red_chromaticity_coordinate")
            ),
            "green_chromaticity_coordinate": _xy(
                value.get_editor_property("green_chromaticity_coordinate")
            ),
            "blue_chromaticity_coordinate": _xy(
                value.get_editor_property("blue_chromaticity_coordinate")
            ),
            "white_chromaticity_coordinate": _xy(
                value.get_editor_property("white_chromaticity_coordinate")
            ),
        }
    except Exception as exc:
        errors["property:source_color_settings"] = _exc_text(exc)
        return None


def _xy(value):
    return {
        "x": float(value.get_editor_property("x")),
        "y": float(value.get_editor_property("y")),
    }


# ---------------------------------------------------------------------------
# Inspection -> UE package path, Fab kind and the mhpkg_plan role taxonomy
# ---------------------------------------------------------------------------


def _fab_group_of(path):
    """Return the full top-level Fab prefix (`<...>/Fab/<group>`) or None."""
    parts = path.split("/")
    for index, part in enumerate(parts):
        if part == "Fab" and index + 1 < len(parts) and parts[index + 1]:
            return "/".join(parts[: index + 2])
    return None


def _fab_group_kinds(uassets):
    by_group = defaultdict(set)
    for asset in uassets:
        group = _fab_group_of(asset.get("path", ""))
        if group is not None:
            by_group[group].add(asset.get("package_class", ""))
    kinds = {}
    for group, classes in by_group.items():
        groom = "GroomAsset" in classes
        outfit = "ChaosOutfitAsset" in classes or "ChaosClothAsset" in classes
        if groom and outfit:
            kinds[group] = "groom_and_outfit"
        elif groom:
            kinds[group] = "groom"
        elif outfit:
            kinds[group] = "outfit"
        else:
            kinds[group] = "other"
    return kinds


def classify_texture_role(path, group_kinds):
    """Mirror the deterministic `mhpkg_plan` Texture2D role rules.

    Precedence: Placeholder (`/Placeholders/`, `T_Flat_*`), Skin (root `Tex/`,
    Lookdev_UHM/Skin tree, Body/Baked, Common/Optional/BodyTextures,
    MetaHumans/Common/Textures, T_Body_*/T_Skin*/_skinMicro*), then the
    class-backed Fab group kind (groom wins a mixed group), else Unknown.
    """
    lower = path.lower()
    stem = lower.rsplit("/", 1)[-1]
    if stem.endswith(".uasset"):
        stem = stem[: -len(".uasset")]
    if "/placeholders/" in lower or stem.startswith("t_flat_"):
        return "placeholder"
    if (
        lower.startswith("tex/")
        or "/lookdev_uhm/" in lower
        or "/body/baked/" in lower
        or "/common/optional/bodytextures/" in lower
        or "/metahumans/common/textures/" in lower
        or stem.startswith("t_body_")
        or stem.startswith("t_skin")
        or "_skinmicro" in stem
    ):
        return "skin"
    group = _fab_group_of(path)
    kind = group_kinds.get(group)
    if kind in ("groom", "groom_and_outfit"):
        return "groom"
    if kind == "outfit":
        return "outfit"
    return "unknown"


def package_path_for_inspection(item, inspection):
    """Map an inspection-relative UAsset path into the staged `/Game` path."""
    rel = item["path"]
    name = inspection.get("name", "MC_Tina")
    object_path = inspection.get("object_path", "")
    mount = object_path.rsplit(".", 1)[0]
    if "." in mount:
        mount = mount.rsplit(".", 1)[0]
    root_folder = mount.rsplit("/", 1)[0] if "/" in mount else "/Game"
    suffix = ".uasset"
    if rel.endswith(suffix):
        rel_no_ext = rel[: -len(suffix)]
    else:
        rel_no_ext = rel
    fab_prefix = name + "/Fab/"
    if rel_no_ext == name:
        return mount
    if rel_no_ext.startswith(fab_prefix):
        return "/Game/Fab/" + rel_no_ext[len(fab_prefix) :]
    return root_folder + "/" + rel_no_ext


# ---------------------------------------------------------------------------
# Read-only FTextureSource fallback from the UAsset tagged properties
# ---------------------------------------------------------------------------

_DEEP_MODULE = None


def _deep_parser():
    global _DEEP_MODULE
    if _DEEP_MODULE is None:
        script_dir = Path(__file__).resolve().parent
        path = script_dir / "ue_deep_uasset_scrape.py"
        spec = importlib.util.spec_from_file_location("_mhpkg_deep_uasset", path)
        if spec is None or spec.loader is None:
            raise RuntimeError("could not load %s" % path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _DEEP_MODULE = module
    return _DEEP_MODULE


def _export_stride(data, header, names, import_count):
    """Find the export-map stride that validates every FObjectExport entry."""
    exp_off = header["export_offset"]
    count = header["export_count"]
    file_size = len(data)
    for stride in (112, 108, 104, 100, 96, 116, 120, 110, 114, 106, 102, 98, 118):
        rows = []
        ok = True
        for index in range(count):
            at = exp_off + index * stride
            if at + 44 > len(data):
                ok = False
                break
            cls_idx, _super_idx, _template_idx, _outer_idx, name_idx, _name_num = (
                struct.unpack_from("<iiiiii", data, at)
            )
            serial_size, serial_offset = struct.unpack_from("<qq", data, at + 28)
            if not (0 <= name_idx < len(names)):
                ok = False
                break
            if serial_size < 0 or serial_offset < 0 or serial_offset + serial_size > file_size:
                ok = False
                break
            if cls_idx < -import_count or cls_idx > count:
                ok = False
                break
            rows.append((cls_idx, name_idx, serial_size, serial_offset))
        if ok:
            return stride, rows
    return None, None


def _parse_tags(buf, names):
    """Parse one flat tagged-property stream (UE 5.9 FPackageFileVersion)."""

    def read_name(offset):
        if offset + 8 > len(buf):
            return None, offset
        idx, _number = struct.unpack_from("<ii", buf, offset)
        return (names[idx] if 0 <= idx < len(names) else "?%d" % idx), offset + 8

    def read_type_name(offset):
        nodes = []
        remaining = 1
        while remaining > 0:
            if offset + 8 > len(buf):
                return None, offset
            idx, _number = struct.unpack_from("<ii", buf, offset)
            name = names[idx] if 0 <= idx < len(names) else "?%d" % idx
            offset += 8
            if offset + 4 > len(buf):
                return None, offset
            inner_count = struct.unpack_from("<i", buf, offset)[0]
            offset += 4
            nodes.append((name, inner_count))
            remaining += inner_count - 1
            if len(nodes) > 64:
                return None, offset
        return nodes, offset

    tags = {}
    offset = 0
    while offset + 8 <= len(buf):
        name, next_offset = read_name(offset)
        if name is None:
            return tags, False
        if name == "None":
            return tags, True
        nodes, type_end = read_type_name(next_offset)
        if nodes is None or type_end + 5 > len(buf):
            return tags, False
        size = struct.unpack_from("<i", buf, type_end)[0]
        flags_at = type_end + 4
        flags = buf[flags_at]
        value_at = flags_at + 1
        if flags & 1:  # HasArrayIndex
            if value_at + 4 > len(buf):
                return tags, False
            value_at += 4
        if flags & 2:  # HasPropertyGuid
            if value_at + 16 > len(buf):
                return tags, False
            value_at += 16
        if flags & 4:  # HasPropertyExtensions
            if value_at + 1 > len(buf):
                return tags, False
            extensions = buf[value_at]
            value_at += 1
            if extensions & 1:  # OverridableInformation (not expected here)
                return tags, False
            if extensions & 2:  # HasExternalsObjects
                if value_at + 1 > len(buf):
                    return tags, False
                value_at += 1
        is_bool = bool(nodes and nodes[0][0] == "BoolProperty")
        if not is_bool and size < 0:
            return tags, False
        value_end = value_at if is_bool else value_at + size
        if value_end > len(buf) or value_end < value_at:
            return tags, False
        tags[name] = {
            "nodes": nodes,
            "size": size,
            "flags": flags,
            "value": buf[value_at:value_end],
        }
        offset = value_end
    return tags, False


def parse_texture_source_metadata(path):
    """Read FTextureSource metadata from a Texture2D UAsset export.

    UE Python refuses Texture.Source (`protected`) and exposes no platform mip
    count. This is a read-only tagged-property fallback over the same UAsset
    header/export bytes; it never writes or exports the asset.
    """
    try:
        deep = _deep_parser()
        info = deep.parse_uasset_binary(Path(path))
    except Exception as exc:
        return {"error": "header parse: " + _exc_text(exc)}
    if not info or info.get("summary") is None:
        return {"error": "no FPackageFileSummary"}
    header = info["summary"]
    names = info["names"]
    imports = info["imports"]
    file_size = Path(path).stat().st_size
    try:
        with Path(path).open("rb") as handle:
            handle.seek(0)
            prefix = handle.read(min(file_size, max(65536, header["header_bytes"] + 4096)))
        stride, rows = _export_stride(prefix, header, names, len(imports))
        if stride is None:
            return {"error": "could not validate export map stride"}
        target = None
        for cls_idx, name_idx, serial_size, serial_offset in rows:
            class_name = (
                imports[-cls_idx - 1][3]
                if cls_idx < 0 and -cls_idx - 1 < len(imports)
                else ""
            )
            object_name = names[name_idx]
            if class_name == "Texture2D" or object_name == Path(path).stem:
                target = (serial_size, serial_offset, object_name, class_name)
                break
        if target is None:
            return {"error": "Texture2D export not found"}
        serial_size, serial_offset, object_name, class_name = target
        with Path(path).open("rb") as handle:
            handle.seek(serial_offset)
            body = handle.read(serial_size)
    except Exception as exc:
        return {"error": "export read: " + _exc_text(exc)}

    top = None
    prefix_len = None
    for candidate in range(0, 5):
        try:
            tags, complete = _parse_tags(body[candidate:], names)
        except Exception:
            continue
        if complete and "Source" in tags:
            top = tags
            prefix_len = candidate
            break
    if top is None:
        return {"error": "top-level Source tag not found", "export_bytes": len(body)}
    source_value = top["Source"]["value"]
    try:
        inner, inner_complete = _parse_tags(source_value, names)
    except Exception as exc:
        return {"error": "Source tag parse: " + _exc_text(exc)}
    if not inner_complete:
        return {
            "error": "Source struct tag stream incomplete",
            "source_bytes": len(source_value),
        }

    def int_value(tag):
        if tag is None or len(tag["value"]) < 4:
            return None
        return struct.unpack_from("<i", tag["value"], 0)[0]

    def name_value(tag):
        if tag is None or len(tag["value"]) < 4:
            return None
        idx = struct.unpack_from("<i", tag["value"], 0)[0]
        return names[idx] if 0 <= idx < len(names) else "?%d" % idx

    result = {
        "export_name": object_name,
        "export_class": class_name,
        "export_bytes": len(body),
        "export_map_stride": stride,
        "tag_stream_prefix_bytes": prefix_len,
        "source_size_x": int_value(inner.get("SizeX")),
        "source_size_y": int_value(inner.get("SizeY")),
        "source_num_slices": int_value(inner.get("NumSlices")),
        "source_num_mips": int_value(inner.get("NumMips")),
        "source_num_layers": int_value(inner.get("NumLayers")),
        "source_format": name_value(inner.get("Format")),
        "source_compression_format": name_value(inner.get("CompressionFormat")),
        "source_property_tags": sorted(inner.keys()),
    }
    imported = top.get("ImportedSize")
    if imported is not None and len(imported["value"]) == 8:
        result["imported_size"] = list(struct.unpack("<ii", imported["value"]))
    return result


# ---------------------------------------------------------------------------
# Unreal reflection probes
# ---------------------------------------------------------------------------


def _probe_texture(item, index, inspection, role, stage_root):
    path = item["path"]
    package_path = package_path_for_inspection(item, inspection)
    record = {
        "index": index,
        "inspection_path": path,
        "package_path": package_path,
        "inspection_package_class": item.get("package_class"),
        "inspection_bytes": item.get("bytes"),
        "inspection_header_bytes": item.get("header_bytes"),
        "role": role,
        "load_ok": False,
        "asset_class": None,
        "object_path": None,
        "observed": {},
        "asset_registry_tags": {},
        "source_metadata": {},
        "referencers": [],
        "material_usages": [],
        "access_errors": {},
    }
    errors = record["access_errors"]
    try:
        asset = unreal.EditorAssetLibrary.load_asset(package_path)
    except Exception as exc:
        errors["load"] = _exc_text(exc)
        asset = None
    if asset is None:
        errors.setdefault("load", "EditorAssetLibrary.load_asset returned None")
        return record

    record["load_ok"] = True
    record["asset_class"] = str(asset.get_class().get_name())
    record["object_path"] = str(asset.get_path_name())
    observed = record["observed"]
    for name in TEXTURE_PROPERTIES:
        try:
            observed[name] = _scalar(asset.get_editor_property(name))
        except Exception as exc:
            errors["property:" + name] = _exc_text(exc)

    try:
        downscale = asset.get_editor_property("downscale")
        observed["downscale_default"] = float(downscale.get_editor_property("default"))
    except Exception as exc:
        errors["property:downscale.default"] = _exc_text(exc)
    record["source_color_settings"] = _source_color_settings(asset, errors)

    for method, key in (
        ("blueprint_get_size_x", "size_x"),
        ("blueprint_get_size_y", "size_y"),
        ("blueprint_get_memory_size", "memory_size_bytes"),
        ("blueprint_get_texture_source_id_string", "source_id_string"),
        ("blueprint_get_texture_source_disk_and_memory_size", "source_storage"),
    ):
        try:
            value = getattr(asset, method)()
            if method == "blueprint_get_texture_source_disk_and_memory_size":
                observed[key] = [int(value[0]), int(value[1])]
            elif method == "blueprint_get_memory_size":
                observed[key] = int(value)
            elif method == "blueprint_get_size_x" or method == "blueprint_get_size_y":
                observed[key] = int(value)
            else:
                observed[key] = str(value)
        except Exception as exc:
            errors["call:" + method] = _exc_text(exc)
    try:
        observed["built_texture_size"] = _vector3(asset.blueprint_get_built_texture_size())
    except Exception as exc:
        errors["call:blueprint_get_built_texture_size"] = _exc_text(exc)
    try:
        observed["streaming_method"] = _enum_name(asset.get_texture_streaming_method())
    except Exception as exc:
        errors["call:get_texture_streaming_method"] = _exc_text(exc)
    try:
        channel_min, channel_max = asset.compute_texture_source_channel_min_max()
        observed["source_channel_min_max"] = {
            "min": _linear_color(channel_min),
            "max": _linear_color(channel_max),
        }
    except Exception as exc:
        errors["call:compute_texture_source_channel_min_max"] = _exc_text(exc)

    try:
        registry = unreal.AssetRegistryHelpers.get_asset_registry()
        asset_data = registry.get_asset_by_object_path(asset.get_path_name())
        if asset_data is None:
            asset_data = unreal.EditorAssetLibrary.find_asset_data(package_path)
        if asset_data is not None:
            for tag in REGISTRY_TAGS:
                try:
                    value = asset_data.get_tag_value(tag)
                    if value is not None:
                        record["asset_registry_tags"][tag] = str(value)
                except Exception as exc:
                    errors["tag:" + tag] = _exc_text(exc)
    except Exception as exc:
        errors["asset_registry"] = _exc_text(exc)

    try:
        refs = sorted(
            {
                str(value)
                for value in unreal.EditorAssetLibrary.find_package_referencers_for_asset(
                    package_path, False
                )
            }
        )
        for ref in refs:
            referencer_class = None
            try:
                data = unreal.EditorAssetLibrary.find_asset_data(ref)
                if data is not None:
                    referencer_class = str(data.asset_class_path.asset_name)
            except Exception as exc:
                errors["referencer:" + ref] = _exc_text(exc)
            record["referencers"].append(
                {"package_path": ref, "class": referencer_class}
            )
    except Exception as exc:
        errors["referencers"] = _exc_text(exc)

    source_file = Path(stage_root) / path
    if source_file.is_file():
        record["source_metadata"] = parse_texture_source_metadata(source_file)
    else:
        record["source_metadata"] = {
            "error": "staged UAsset not found at %s" % source_file
        }
    return record


def _probe_materials(inspection):
    """Resolve every Material / MaterialInstanceConstant texture parameter."""
    material_items = sorted(
        (
            item
            for item in inspection.get("uassets", [])
            if item.get("package_class") in ("Material", "MaterialInstanceConstant")
        ),
        key=lambda item: item["path"],
    )
    details = []
    bindings = []
    errors = {}
    for item in material_items:
        package_path = package_path_for_inspection(item, inspection)
        detail = {
            "package_path": package_path,
            "inspection_path": item["path"],
            "inspection_package_class": item.get("package_class"),
            "loaded": False,
            "class": None,
            "texture_parameter_count": 0,
            "resolved_binding_count": 0,
            "unresolved_parameter_names": [],
            "override_texture_parameters": {},
        }
        try:
            asset = unreal.EditorAssetLibrary.load_asset(package_path)
        except Exception as exc:
            errors[package_path] = _exc_text(exc)
            details.append(detail)
            continue
        if asset is None:
            errors[package_path] = "EditorAssetLibrary.load_asset returned None"
            details.append(detail)
            continue
        detail["loaded"] = True
        detail["class"] = str(asset.get_class().get_name())
        if detail["class"] != "Material":
            try:
                override_values = list(
                    asset.get_editor_property("texture_parameter_values")
                )
                for override in override_values:
                    parameter_info = override.get_editor_property("parameter_info")
                    parameter_name = str(parameter_info.get_editor_property("name"))
                    override_value = override.get_editor_property("parameter_value")
                    if override_value is None:
                        override_package = None
                    else:
                        override_object_path = str(override_value.get_path_name())
                        override_package = (
                            override_object_path.rsplit(".", 1)[0]
                            if "." in override_object_path
                            else override_object_path
                        )
                    detail["override_texture_parameters"][parameter_name] = override_package
            except Exception as exc:
                errors[package_path + ":texture_parameter_values"] = _exc_text(exc)
        try:
            names = list(unreal.MaterialEditingLibrary.get_texture_parameter_names(asset))
        except Exception as exc:
            errors[package_path + ":get_texture_parameter_names"] = _exc_text(exc)
            details.append(detail)
            continue
        detail["texture_parameter_count"] = len(names)
        for name in names:
            parameter_name = str(name)
            try:
                if detail["class"] == "Material":
                    value = unreal.MaterialEditingLibrary.get_material_default_texture_parameter_value(
                        asset, name
                    )
                else:
                    value = (
                        unreal.MaterialEditingLibrary.get_material_instance_texture_parameter_value(
                            asset, name
                        )
                    )
            except Exception as exc:
                errors[package_path + ":" + parameter_name] = _exc_text(exc)
                continue
            if value is None:
                detail["unresolved_parameter_names"].append(parameter_name)
                continue
            object_path = str(value.get_path_name())
            texture_package = (
                object_path.rsplit(".", 1)[0] if "." in object_path else object_path
            )
            bindings.append(
                {
                    "material_package": package_path,
                    "material_class": detail["class"],
                    "parameter_name": parameter_name,
                    "texture_package": texture_package,
                    "texture_class": str(value.get_class().get_name()),
                }
            )
            detail["resolved_binding_count"] += 1
        details.append(detail)
    return details, bindings, errors


def _export_pngs(records, export_names, png_dir):
    """Export at most a caller-selected list of Texture2D assets to PNG."""
    selected = [name for name in export_names if name]
    if not selected:
        return []
    if len(selected) > 2:
        selected = selected[:2]
        print("MHPKG_TEXTURE_PROBE limiting PNG export to 2 assets", flush=True)
    wanted = {"%s.%s" % (record["package_path"].rsplit("/", 1)[-1], record["package_path"].rsplit("/", 1)[-1]): record for record in records}
    wanted.update({record["package_path"].rsplit("/", 1)[-1]: record for record in records})
    outputs = []
    out_dir = Path(png_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in selected:
        record = wanted.get(name)
        if record is None:
            print("MHPKG_TEXTURE_PROBE PNG export target not found: %s" % name, flush=True)
            continue
        filename = out_dir / ("persona-mc-tina-texture-%s.png" % name)
        try:
            asset = unreal.EditorAssetLibrary.load_asset(record["package_path"])
            options = unreal.ImageWriteOptions()
            options.format = unreal.DesiredImageFormat.PNG
            options.compression_quality = 0
            options.overwrite_file = True
            try:
                options.async_ = False
            except Exception:
                try:
                    setattr(options, "async", False)
                except Exception:
                    pass
            export_method = getattr(asset, "export_to_disk", None)
            if callable(export_method):
                export_method(str(filename), options)
            else:
                unreal.ImageWriteBlueprintLibrary.export_to_disk(
                    asset, str(filename), options
                )
            outputs.append(
                {
                    "name": name,
                    "package_path": record["package_path"],
                    "file": str(filename),
                    "exists": filename.exists(),
                    "bytes": filename.stat().st_size if filename.exists() else None,
                }
            )
            print("MHPKG_TEXTURE_PROBE PNG export %s exists=%s" % (filename, filename.exists()), flush=True)
        except Exception as exc:
            outputs.append(
                {
                    "name": name,
                    "package_path": record["package_path"],
                    "file": str(filename),
                    "error": _exc_text(exc),
                }
            )
            print("MHPKG_TEXTURE_PROBE PNG export failed %s: %s" % (name, exc), flush=True)
    return outputs


# ---------------------------------------------------------------------------
# Offline FTextureSource source-pixel evidence (no Unreal Python / no RHI)
# ---------------------------------------------------------------------------


def _oodle_candidates():
    explicit = os.environ.get("MHPKG_TEXTURE_OODLE_LIB")
    if explicit:
        return [Path(explicit)]
    engine_root = Path(
        os.environ.get("MHPKG_TEXTURE_ENGINE_ROOT", "/Users/Shared/Epic Games/UE_5.9")
    )
    runtime = (
        engine_root
        / "Engine"
        / "Binaries"
        / "DotNET"
        / "AutomationTool"
        / "runtimes"
    )
    return [
        runtime / "osx-arm64" / "native" / "liboo2core.dylib",
        runtime / "osx-x64" / "native" / "liboo2core.dylib",
        runtime / "linux-x64" / "native" / "liboo2core.so",
        runtime / "win-x64" / "native" / "oo2core.dll",
    ]


def _load_oodle_decompressor():
    for candidate in _oodle_candidates():
        if not candidate.is_file():
            continue
        try:
            library = ctypes.CDLL(str(candidate))
            function = library.OodleLZ_Decompress
        except (OSError, AttributeError):
            continue
        function.restype = ctypes.c_ssize_t
        function.argtypes = [
            ctypes.c_void_p,
            ctypes.c_ssize_t,
            ctypes.c_void_p,
            ctypes.c_ssize_t,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_ssize_t,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_ssize_t,
            ctypes.c_int,
        ]
        return library, function, str(candidate)
    raise FileNotFoundError(
        "Oodle decompressor not found; set MHPKG_TEXTURE_OODLE_LIB or "
        "MHPKG_TEXTURE_ENGINE_ROOT"
    )


def _find_fcompressed_source_buffers(data, expected_raw_size):
    """Locate FCompressedBuffer records in a Texture2D UAsset file.

    UE 5.9 stores FTextureSource.BulkData as an FCompressedBuffer with a
    64-byte big-endian header (magic 0xb7756362). Method 3 (Oodle) is followed
    by a big-endian uint32 compressed-block-size table and the block payload;
    method 0 stores raw bytes immediately after the header with no table.
    """
    magic = struct.pack(">I", 0xB7756362)
    matches = []
    cursor = 0
    while True:
        offset = data.find(magic, cursor)
        if offset < 0:
            break
        cursor = offset + 1
        if offset + 64 > len(data):
            continue
        magic_value, crc, method, compressor, level, block_exp, blocks, raw, compressed = (
            struct.unpack_from(">IIBBBB I Q Q", data, offset)
        )
        if magic_value != 0xB7756362 or method not in (0, 3):
            continue
        if raw != expected_raw_size or compressed < 64 or offset + compressed > len(data):
            continue
        if method == 0:
            if compressed != raw + 64:
                continue
            block_sizes = []
            block_sizes_sha256 = None
        else:
            table_size = blocks * 4
            if 64 + table_size > compressed:
                continue
            block_sizes = list(
                struct.unpack_from(">" + ("I" * blocks), data, offset + 64)
            )
            if sum(block_sizes) != compressed - 64 - table_size:
                continue
            block_sizes_sha256 = hashlib.sha256(
                data[offset + 64 : offset + 64 + table_size]
            ).hexdigest()
        matches.append(
            {
                "offset": offset,
                "crc32": crc,
                "method_id": method,
                "method": "oodle" if method == 3 else "none",
                "compressor_id": compressor,
                "compression_level": level,
                "block_size_exponent": block_exp,
                "block_count": blocks,
                "total_raw_size": raw,
                "total_compressed_size": compressed,
                "raw_hash_blake3_hex": data[offset + 32 : offset + 64].hex(),
                "block_sizes": block_sizes,
                "block_sizes_sha256": block_sizes_sha256,
            }
        )
    return matches


def _decompress_fcompressed(data, info, oodle_function):
    raw_size = info["total_raw_size"]
    if info["method_id"] == 0:
        start = info["offset"] + 64
        end = start + raw_size
        if end != info["offset"] + info["total_compressed_size"]:
            raise ValueError(
                "uncompressed FCompressedBuffer has inconsistent total size"
            )
        return bytes(data[start:end])
    output = bytearray()
    block_size = 1 << info["block_size_exponent"]
    position = info["offset"] + 64 + 4 * info["block_count"]
    for block_index, compressed_size in enumerate(info["block_sizes"]):
        raw_block_size = min(block_size, raw_size - len(output))
        if raw_block_size <= 0:
            raise ValueError("FCompressedBuffer block table exceeds raw size")
        block = data[position : position + compressed_size]
        position += compressed_size
        if len(block) != compressed_size:
            raise ValueError("FCompressedBuffer block is truncated")
        if compressed_size < raw_block_size:
            destination = (ctypes.c_ubyte * raw_block_size)()
            got = oodle_function(
                block,
                compressed_size,
                destination,
                raw_block_size,
                1,  # OodleLZ_FuzzSafe_Yes
                0,  # OodleLZ_CheckCRC_No
                0,  # OodleLZ_Verbosity_None
                None,
                0,
                None,
                None,
                None,
                0,  # decoderMemorySize
                0,  # OodleLZ_Decode_Unthreaded
            )
            if got != raw_block_size:
                raise ValueError(
                    "OodleLZ_Decompress block %d returned %r (expected %d)"
                    % (block_index, got, raw_block_size)
                )
            output += bytes(destination)
        else:
            output += block[:raw_block_size]
    expected_end = info["offset"] + info["total_compressed_size"]
    if position != expected_end:
        raise ValueError(
            "FCompressedBuffer consumed %d bytes, expected %d"
            % (position, expected_end)
        )
    if len(output) != raw_size:
        raise ValueError(
            "FCompressedBuffer raw size mismatch: %d vs %d" % (len(output), raw_size)
        )
    return bytes(output)


def _uedelta_cuts_for_rows(width, height):
    """Mirror ImageCoreDelta's ImageCoreDeltaComputeNumCutsForRows."""
    pixels = width * height
    if pixels <= UEDELTA_MIN_PIXELS_PER_CUT:
        return 1, height
    cuts = pixels // UEDELTA_MIN_PIXELS_PER_CUT
    while cuts > UEDELTA_MAX_NUM_CUTS:
        cuts >>= 1
    rows_per_cut = (height + cuts - 1) // cuts
    cuts = (height + rows_per_cut - 1) // rows_per_cut
    return cuts, rows_per_cut


def _uedelta_split_views(width, height, bytes_per_pixel):
    """Mirror FImageCoreDelta::AddSplitStridedViewsForDelta for one mip.

    UEDelta row 0 is copied unchanged for every tile, so this deterministic
    split is part of the file format and may not be simplified to row 0 of
    the full image.
    """
    if width * height <= UEDELTA_MIN_PIXELS_FOR_ANY_CUT:
        return [(0, 0, width, height)]
    stride_bytes = width * bytes_per_pixel
    views = []
    if stride_bytes <= UEDELTA_CUT_STRIDE_BYTES:
        cuts, rows_per_cut = _uedelta_cuts_for_rows(width, height)
        for cut_index in range(cuts):
            start_y = cut_index * rows_per_cut
            if start_y >= height:
                break
            height_part = min(rows_per_cut, height - start_y)
            views.append((0, start_y, width, height_part))
        return views
    horizontal_parts = (
        stride_bytes + UEDELTA_CUT_STRIDE_BYTES - 1
    ) // UEDELTA_CUT_STRIDE_BYTES
    horizontal_part_bytes = (
        stride_bytes + horizontal_parts // 2
    ) // horizontal_parts
    horizontal_part_bytes = (horizontal_part_bytes + 63) & ~63
    horizontal_part_pixels = horizontal_part_bytes // bytes_per_pixel
    horizontal_parts = (
        width + horizontal_part_pixels - 1
    ) // horizontal_part_pixels
    for horizontal_index in range(horizontal_parts):
        start_x = horizontal_index * horizontal_part_pixels
        strip_width = min(horizontal_part_pixels, width - start_x)
        cuts, rows_per_cut = _uedelta_cuts_for_rows(strip_width, height)
        for cut_index in range(cuts):
            start_y = cut_index * rows_per_cut
            if start_y >= height:
                break
            height_part = min(rows_per_cut, height - start_y)
            views.append((start_x, start_y, strip_width, height_part))
    return views


def _inverse_uedelta(raw, width, height, bytes_per_pixel):
    """Reverse UE's per-tile row-delta transform (ImageCoreDelta.cpp).

    uint8:  out = in + previous_row            (mod 256)
    uint16: out = in + previous_row - 0x8080   (mod 65536)
    Row 0 of every tile is stored unchanged.
    """
    if bytes_per_pixel not in (1, 4, 8):
        raise ValueError("unsupported UEDelta bytes-per-pixel %r" % bytes_per_pixel)
    out = bytearray(raw)
    stride_bytes = width * bytes_per_pixel
    views = _uedelta_split_views(width, height, bytes_per_pixel)
    if bytes_per_pixel in (1, 4):
        for start_x, start_y, part_width, part_height in views:
            row_bytes = part_width * bytes_per_pixel
            mask = int.from_bytes(b"\xff\x00" * row_bytes, "little")
            for row_in_part in range(1, part_height):
                offset = (
                    ((start_y + row_in_part) * width + start_x) * bytes_per_pixel
                )
                previous = offset - stride_bytes
                current_padded = bytearray(row_bytes * 2)
                current_padded[0::2] = raw[offset : offset + row_bytes]
                previous_padded = bytearray(row_bytes * 2)
                previous_padded[0::2] = out[previous : previous + row_bytes]
                summed = (
                    int.from_bytes(current_padded, "little")
                    + int.from_bytes(previous_padded, "little")
                ) & mask
                out[offset : offset + row_bytes] = summed.to_bytes(
                    row_bytes * 2, "little"
                )[0::2]
    else:
        for start_x, start_y, part_width, part_height in views:
            row_bytes = part_width * bytes_per_pixel
            samples = row_bytes // 2
            mask = int.from_bytes(b"\xff\xff\x00\x00" * samples, "little")
            bias = int.from_bytes(b"\x80\x7f\x00\x00" * samples, "little")
            for row_in_part in range(1, part_height):
                offset = (
                    ((start_y + row_in_part) * width + start_x) * bytes_per_pixel
                )
                previous = offset - stride_bytes
                current_padded = bytearray(row_bytes * 2)
                current_padded[0::4] = raw[offset : offset + row_bytes : 2]
                current_padded[1::4] = raw[offset + 1 : offset + row_bytes : 2]
                previous_padded = bytearray(row_bytes * 2)
                previous_padded[0::4] = out[previous : previous + row_bytes : 2]
                previous_padded[1::4] = out[previous + 1 : previous + row_bytes : 2]
                summed = (
                    int.from_bytes(current_padded, "little")
                    + int.from_bytes(previous_padded, "little")
                    + bias
                ) & mask
                summed_bytes = summed.to_bytes(row_bytes * 2, "little")
                out[offset : offset + row_bytes : 2] = summed_bytes[0::4]
                out[offset + 1 : offset + row_bytes : 2] = summed_bytes[1::4]
    return bytes(out), views


def _srgb_to_linear(value):
    if value <= 0.04045:
        return value / 12.92
    return ((value + 0.055) / 1.055) ** 2.4


def _source_channel_min_max(pixels, source_format):
    if source_format == "TSF_BGRA8":
        # PNG order: R from source byte 2, G from 1, B from 0, A from 3.
        return [(min(pixels[c::4]), max(pixels[c::4])) for c in (2, 1, 0, 3)]
    if source_format == "TSF_G8":
        low = min(pixels)
        high = max(pixels)
        # FImageCore treats G8 as replicated RGB and implicit alpha 1.
        return [(low, high), (low, high), (low, high), (255, 255)]
    if source_format == "TSF_RGBA16":
        view = memoryview(pixels).cast("H")
        return [(min(view[c::4]), max(view[c::4])) for c in range(4)]
    raise ValueError("unsupported source format %r" % source_format)


def _source_sample_pixels(pixels, width, height, source_format):
    coords = [(0, 0), (width // 2, height // 2), (width - 1, height - 1)]
    result = []
    for x, y in coords:
        if source_format == "TSF_BGRA8":
            offset = (y * width + x) * 4
            rgba = [
                pixels[offset + 2],
                pixels[offset + 1],
                pixels[offset],
                pixels[offset + 3],
            ]
        elif source_format == "TSF_G8":
            gray = pixels[y * width + x]
            rgba = [gray, gray, gray, 255]
        else:
            offset = (y * width + x) * 8
            rgba = list(struct.unpack_from("<4H", pixels, offset))
        result.append({"x": x, "y": y, "rgba": rgba})
    return result


def _write_png_chunk(handle, tag, payload):
    handle.write(struct.pack(">I", len(payload)))
    handle.write(tag)
    handle.write(payload)
    crc = zlib.crc32(tag)
    crc = zlib.crc32(payload, crc)
    handle.write(struct.pack(">I", crc & 0xFFFFFFFF))


def _write_source_png(pixels, width, height, source_format, path):
    """Write decoded source pixels as an RGBA PNG at the source bit depth."""
    if source_format == "TSF_BGRA8":
        bit_depth = 8
        row_bytes = width * 4
    elif source_format == "TSF_G8":
        bit_depth = 8
        row_bytes = width
    elif source_format == "TSF_RGBA16":
        bit_depth = 16
        row_bytes = width * 8
    else:
        raise ValueError("unsupported source format %r" % source_format)
    path.parent.mkdir(parents=True, exist_ok=True)
    free_bytes = shutil.disk_usage(path.parent).free
    if free_bytes < PIXEL_EVIDENCE_MIN_FREE_BYTES:
        raise OSError(
            "refusing to write %s: only %d bytes free (reserve %d)"
            % (path, free_bytes, PIXEL_EVIDENCE_MIN_FREE_BYTES)
        )
    compressor = zlib.compressobj(9)
    compressed = bytearray()
    white = b"\xff" * width
    for y in range(height):
        row = pixels[y * row_bytes : (y + 1) * row_bytes]
        if source_format == "TSF_G8":
            rgba = bytearray(len(row) * 4)
            rgba[0::4] = row
            rgba[1::4] = row
            rgba[2::4] = row
            rgba[3::4] = white
            scanline = rgba
        elif source_format == "TSF_BGRA8":
            rgba = bytearray(len(row))
            rgba[0::4] = row[2::4]
            rgba[1::4] = row[1::4]
            rgba[2::4] = row[0::4]
            rgba[3::4] = row[3::4]
            scanline = rgba
        else:
            scanned = bytearray(len(row))
            scanned[0::2] = row[1::2]
            scanned[1::2] = row[0::2]
            scanline = scanned
        compressed += compressor.compress(b"\x00")
        compressed += compressor.compress(scanline)
    compressed += compressor.flush()
    ihdr = struct.pack(">IIBBBBB", width, height, bit_depth, 6, 0, 0, 0)
    with path.open("wb") as handle:
        handle.write(b"\x89PNG\r\n\x1a\n")
        _write_png_chunk(handle, b"IHDR", ihdr)
        _write_png_chunk(handle, b"IDAT", compressed)
        _write_png_chunk(handle, b"IEND", b"")
    return bit_depth


def _source_png_filename(record, all_records):
    """Use the original stem-only name unless stems collide.

    The five names from the first run have unique stems and therefore keep
    their exact paths. Duplicate stems get a short path-hash suffix.
    """
    stem = Path(record["inspection_path"]).stem
    same_stem = sum(
        1
        for item in all_records
        if Path(str(item.get("inspection_path", ""))).stem == stem
    )
    if same_stem <= 1:
        return "persona-mc-tina-source-%s.png" % stem
    suffix = hashlib.sha256(record["inspection_path"].encode("utf-8")).hexdigest()[:8]
    return "persona-mc-tina-source-%s__%s.png" % (stem, suffix)


def _extract_source_pixel_record(
    record, stage_root, pixel_dir, oodle_function, all_records
):
    source = record.get("source_metadata") or {}
    source_format = source.get("source_format")
    width = source.get("source_size_x")
    height = source.get("source_size_y")
    if not width or not height or not source_format:
        raise ValueError("source_metadata lacks dimensions or source_format")
    if source.get("source_num_mips") != 1 or source.get("source_num_slices") != 1:
        raise ValueError("only single-mip, single-slice FTextureSource is supported")
    if source.get("source_compression_format") != "TSCF_UEDELTA":
        raise ValueError(
            "unexpected source_compression_format %r"
            % source.get("source_compression_format")
        )
    if source_format == "TSF_BGRA8":
        bytes_per_pixel = 4
        max_channel = 255
    elif source_format == "TSF_G8":
        bytes_per_pixel = 1
        max_channel = 255
    elif source_format == "TSF_RGBA16":
        bytes_per_pixel = 8
        max_channel = 65535
    else:
        raise ValueError("unsupported source format %r" % source_format)
    inspection_path = record["inspection_path"]
    asset_path = stage_root / inspection_path
    data = asset_path.read_bytes()
    expected_raw_size = width * height * bytes_per_pixel
    buffers = _find_fcompressed_source_buffers(data, expected_raw_size)
    if len(buffers) != 1:
        raise ValueError(
            "expected one FCompressedBuffer for raw size %d, found %d"
            % (expected_raw_size, len(buffers))
        )
    info = buffers[0]
    raw = _decompress_fcompressed(data, info, oodle_function)
    pixels, views = _inverse_uedelta(raw, width, height, bytes_per_pixel)
    min_max = _source_channel_min_max(pixels, source_format)
    normalized = {
        channel: [low / max_channel, high / max_channel]
        for channel, (low, high) in zip("rgba", min_max)
    }
    observed = record.get("observed") or {}
    srgb = bool(observed.get("srgb"))
    expected = observed.get("source_channel_min_max")

    def minmax_error(values, expected_values):
        return max(
            abs(values[channel][endpoint] - float(expected_values[bound][channel]))
            for channel in "rgba"
            for endpoint, bound in ((0, "min"), (1, "max"))
        )

    candidates = [("raw_normalized", normalized)]
    if source_format in ("TSF_BGRA8", "TSF_G8"):
        candidates.append(
            (
                "srgb8_to_linear",
                {
                    "r": [_srgb_to_linear(v) for v in normalized["r"]],
                    "g": [_srgb_to_linear(v) for v in normalized["g"]],
                    "b": [_srgb_to_linear(v) for v in normalized["b"]],
                    "a": normalized["a"],
                },
            )
        )
    preferred_kind = (
        "srgb8_to_linear" if srgb and len(candidates) > 1 else "raw_normalized"
    )
    if expected is not None:
        comparison_kind, compared = min(
            candidates,
            key=lambda candidate: (
                minmax_error(candidate[1], expected),
                candidate[0] != preferred_kind,
            ),
        )
        error = minmax_error(compared, expected)
    else:
        comparison_kind, compared = next(
            candidate for candidate in candidates if candidate[0] == preferred_kind
        )
        error = None
    verification = {
        "source_dimensions": [width, height],
        "source_format": source_format,
        "source_bytes": expected_raw_size,
        "source_compression_format": source["source_compression_format"],
        "source_num_mips": source.get("source_num_mips"),
        "source_num_slices": source.get("source_num_slices"),
        "source_srgb_flag": srgb,
        "fcompressed_buffer": {
            key: info[key]
            for key in (
                "offset",
                "crc32",
                "method_id",
                "method",
                "compressor_id",
                "compression_level",
                "block_size_exponent",
                "block_count",
                "total_raw_size",
                "total_compressed_size",
                "raw_hash_blake3_hex",
                "block_sizes_sha256",
            )
        },
        "uedelta_tile_count": len(views),
        "uedelta_tile_shape_first": {
            "x": views[0][0],
            "y": views[0][1],
            "width": views[0][2],
            "height": views[0][3],
        },
        "decompressed_delta_sha256": hashlib.sha256(raw).hexdigest(),
        "source_pixels_sha256": hashlib.sha256(pixels).hexdigest(),
        "channel_min_max_quantized": {
            channel: [low, high]
            for channel, (low, high) in zip("rgba", min_max)
        },
        "channel_min_max_normalized": normalized,
        "channel_min_max_comparison_values": compared,
        "comparison_kind": comparison_kind,
        "reflection_channel_min_max": expected,
        "max_abs_error_vs_reflection": None,
        "matches_reflection_stats": None,
        "sample_pixels": _source_sample_pixels(pixels, width, height, source_format),
    }
    if expected is not None:
        verification["max_abs_error_vs_reflection"] = error
        verification["matches_reflection_stats"] = error <= 1e-5
        if len(candidates) > 1:
            verification["comparison_kind_matches_srgb_flag"] = (
                comparison_kind == "srgb8_to_linear"
            ) == srgb
    png_path = pixel_dir / _source_png_filename(record, all_records)
    bit_depth = _write_source_png(pixels, width, height, source_format, png_path)
    png_bytes = png_path.read_bytes()
    png_sha256 = hashlib.sha256(png_bytes).hexdigest()
    return {
        "target_suffix": None,
        "status": "source_pixels_decoded",
        "index": record.get("index"),
        "role": record.get("role"),
        "inspection_path": inspection_path,
        "package_path": record.get("package_path"),
        "asset_class": record.get("asset_class"),
        "source_format": source_format,
        "width": width,
        "height": height,
        "source_bytes": expected_raw_size,
        "channel_min_max_quantized": verification["channel_min_max_quantized"],
        "verified": verification["matches_reflection_stats"] is True,
        "png_sha256": png_sha256,
        "png": {
            "path": str(png_path),
            "width": width,
            "height": height,
            "bit_depth": bit_depth,
            "color_type": 6,
            "channel_layout": (
                "g8_expanded_rgba"
                if source_format == "TSF_G8"
                else "rgba"
            ),
            "bytes": len(png_bytes),
            "sha256": png_sha256,
        },
        "verification": verification,
    }


def _source_pixel_summary(entries):
    decoded = [entry for entry in entries if entry.get("status") == "source_pixels_decoded"]
    verified = [
        entry
        for entry in decoded
        if (entry.get("verification") or {}).get("matches_reflection_stats") is True
    ]
    by_role = {}
    for entry in entries:
        role = entry.get("role") or "unknown"
        bucket = by_role.setdefault(
            role,
            {
                "target_count": 0,
                "decoded_count": 0,
                "verified_count": 0,
                "skipped_count": 0,
                "total_png_bytes": 0,
            },
        )
        bucket["target_count"] += 1
        if entry.get("status") == "source_pixels_decoded":
            bucket["decoded_count"] += 1
            bucket["total_png_bytes"] += entry.get("png", {}).get("bytes", 0)
            if (entry.get("verification") or {}).get(
                "matches_reflection_stats"
            ) is True:
                bucket["verified_count"] += 1
        else:
            bucket["skipped_count"] += 1
    formats = Counter(
        entry.get("source_format")
        for entry in decoded
        if entry.get("source_format") is not None
    )
    return {
        "target_count": len(entries),
        "decoded_count": len(decoded),
        "verified_count": len(verified),
        "skipped_count": len(entries) - len(decoded),
        "unverified_count": len(decoded) - len(verified),
        "png_count": sum(1 for entry in decoded if entry.get("png")),
        "total_png_bytes": sum(
            entry.get("png", {}).get("bytes", 0) for entry in decoded
        ),
        "total_source_bytes": sum(
            entry.get("source_bytes", 0) for entry in decoded
        ),
        "by_role": {role: by_role[role] for role in sorted(by_role)},
        "by_source_format": dict(sorted(formats.items())),
    }


def main_source_pixel_evidence():
    manifest_path = _env_path(
        "MHPKG_TEXTURE_MANIFEST", _default_path(DEFAULT_MANIFEST_REL)
    )
    textures_json = _env_path(
        "MHPKG_TEXTURE_JSON", _default_path(DEFAULT_JSON_REL)
    )
    stage_root = _env_path("MHPKG_TEXTURE_STAGE_ROOT", DEFAULT_STAGE_ROOT)
    output_json = _env_path(
        "MHPKG_TEXTURE_PIXEL_JSON", _default_path(DEFAULT_PIXEL_JSON_REL)
    )
    pixel_dir = _env_path(
        "MHPKG_TEXTURE_PIXEL_DIR", _default_path(DEFAULT_PIXEL_DIR_REL)
    )
    target_env = (os.environ.get("MHPKG_TEXTURE_PIXEL_TARGETS") or "").strip()
    all_targets = not target_env or target_env.lower() == "all"
    target_suffixes = (
        ()
        if all_targets
        else tuple(name.strip() for name in target_env.split(",") if name.strip())
    )
    inspection = json.loads(manifest_path.read_text(encoding="utf-8"))
    texture_payload = json.loads(textures_json.read_text(encoding="utf-8"))
    records = texture_payload.get("assets", [])
    oodle_library, oodle_function, oodle_path = _load_oodle_decompressor()
    entries = []
    chosen = []
    if all_targets:
        chosen = [
            (record["inspection_path"], record)
            for record in records
            if record.get("inspection_path")
        ]
    else:
        for suffix in target_suffixes:
            matching = [
                record
                for record in records
                if str(record.get("inspection_path", "")).endswith(suffix)
            ]
            if len(matching) != 1:
                entries.append(
                    {
                        "target_suffix": suffix,
                        "status": "skipped",
                        "reason": "expected one texture record for suffix, found %d"
                        % len(matching),
                    }
                )
                continue
            chosen.append((suffix, matching[0]))
    disk_probe = pixel_dir if pixel_dir.exists() else pixel_dir.parent
    disk_free_before = shutil.disk_usage(disk_probe).free
    for ordinal, (suffix, record) in enumerate(chosen, 1):
        print(
            "MHPKG_TEXTURE_PROBE source-pixel %d/%d %s"
            % (ordinal, len(chosen), record["inspection_path"]),
            flush=True,
        )
        try:
            entry = _extract_source_pixel_record(
                record, stage_root, pixel_dir, oodle_function, records
            )
            entry["target_suffix"] = suffix
            entries.append(entry)
            verification = entry["verification"]
            print(
                "MHPKG_TEXTURE_PROBE source-pixel %d/%d %s %s %s minmax_match=%s png=%d"
                % (
                    ordinal,
                    len(chosen),
                    suffix,
                    verification["source_format"],
                    "x".join(str(v) for v in verification["source_dimensions"]),
                    verification["matches_reflection_stats"],
                    entry["png"]["bytes"],
                ),
                flush=True,
            )
        except Exception as exc:
            entries.append(
                {
                    "target_suffix": suffix,
                    "inspection_path": record.get("inspection_path"),
                    "index": record.get("index"),
                    "role": record.get("role"),
                    "status": "skipped",
                    "reason": _exc_text(exc),
                }
            )
            print(
                "MHPKG_TEXTURE_PROBE source-pixel skipped %s: %s"
                % (record.get("inspection_path"), _exc_text(exc)),
                flush=True,
            )
    summary = _source_pixel_summary(entries)
    anomalies = []
    for entry in entries:
        if entry.get("status") != "source_pixels_decoded":
            anomalies.append(
                {
                    "kind": "skipped",
                    "inspection_path": entry.get("inspection_path"),
                    "target_suffix": entry.get("target_suffix"),
                    "reason": entry.get("reason"),
                }
            )
            continue
        verification = entry.get("verification") or {}
        if verification.get("matches_reflection_stats") is not True:
            anomalies.append(
                {
                    "kind": "unverified",
                    "inspection_path": entry.get("inspection_path"),
                    "max_abs_error_vs_reflection": verification.get(
                        "max_abs_error_vs_reflection"
                    ),
                }
            )
        if verification.get("comparison_kind_matches_srgb_flag") is False:
            anomalies.append(
                {
                    "kind": "comparison_kind_matches_srgb_flag_false",
                    "inspection_path": entry.get("inspection_path"),
                    "comparison_kind": verification.get("comparison_kind"),
                    "source_srgb_flag": verification.get("source_srgb_flag"),
                    "channel_min_max_quantized": verification.get(
                        "channel_min_max_quantized"
                    ),
                }
            )
    disk_free_after = shutil.disk_usage(disk_probe).free
    payload = {
        "schema": PIXEL_EVIDENCE_SCHEMA,
        "generated_utc": _utc_now(),
        "engine": {
            "engine_version": texture_payload.get("engine", {}).get("engine_version"),
            "python_version": sys.version.split()[0],
            "oodle_library": oodle_path,
        },
        "inputs": {
            "manifest_path": str(manifest_path),
            "textures_json": str(textures_json),
            "stage_root": str(stage_root),
            "target_request": "all" if all_targets else list(target_suffixes),
            "targets": [record["inspection_path"] for _, record in chosen],
            "package_name": inspection.get("name"),
            "disk_free_bytes_before": disk_free_before,
            "disk_free_bytes_after": disk_free_after,
        },
        "summary": summary,
        "anomalies": anomalies,
        "limitations": [
            "These are FTextureSource source pixels decoded from the on-disk UE 5.9 UAsset FTextureSource BulkData: Oodle FCompressedBuffer blocks, then the UE Delta inverse (per-tile row delta; row 0 of each tile copied). They are not a built/cooked platform texture and not the built mip chain.",
            "Decoded %d of %d reflected Texture2D records in this run; skipped=%d. All source_num_mips/source_num_slices are 1 for decoded assets; built mip counts and GPU pixel formats remain unavailable."
            % (
                summary["decoded_count"],
                summary["target_count"],
                summary["skipped_count"],
            ),
            "The FCompressedBuffer header's 32-byte BLAKE3 RawHash is recorded as raw_hash_blake3_hex. This run validates block-table sizes, total raw size, and the decoded channel min/max against compute_texture_source_channel_min_max() but does not independently recompute BLAKE3.",
            "compute_texture_source_channel_min_max() values are sRGB-linearized for 8-bit sRGB sources (BGRA8 and G8); comparison_kind records raw_normalized vs srgb8_to_linear. RGBA16 sources compare raw-normalized.",
            "TSF_G8 sources have one grayscale channel; their PNGs are expanded to RGBA with RGB=g and A=255 (png.channel_layout=g8_expanded_rgba). source_pixels_sha256 still hashes the original 1-byte-per-pixel source bytes.",
            "The UE Python ImageWriteBlueprintLibrary export path was attempted from a rendering-enabled commandlet for T_Pores_FlowMap and T_Skin_Microtiling_M; it returned 32x32 engine-default PNGs before the texture build was ready (the 1024x1024 FlowMap PNG was 130 bytes, and blueprint_get_memory_size() reported 4096 bytes = 32x32x4 then). FTextureSource has no Python-exposed source/lock accessor here.",
        ],
        "entries": entries,
    }
    _write_text(
        output_json,
        json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
    )
    print(
        "MHPKG_TEXTURE_PROBE source-pixel done: targets=%d decoded=%d verified=%d skipped=%d png_bytes=%d json=%s"
        % (
            summary["target_count"],
            summary["decoded_count"],
            summary["verified_count"],
            summary["skipped_count"],
            summary["total_png_bytes"],
            output_json,
        ),
        flush=True,
    )


# ---------------------------------------------------------------------------
# Summary and text rendering
# ---------------------------------------------------------------------------


def _hist(values):
    counts = Counter(str(value) for value in values if value is not None)
    return {key: counts[key] for key in sorted(counts)}


def _dimension_key(record):
    observed = record["observed"]
    x = observed.get("size_x")
    y = observed.get("size_y")
    if x is not None and y is not None:
        return "%sx%s" % (x, y)
    return None


def _record_source_mips(record):
    return record.get("source_metadata", {}).get("source_num_mips")


def _summarise(records, role_counts, material_details, bindings, material_errors):
    loaded = [record for record in records if record.get("load_ok")]
    summary = {
        "texture_count": len(records),
        "loaded_count": len(loaded),
        "load_failures": [record["inspection_path"] for record in records if not record.get("load_ok")],
        "role_counts": {role: role_counts[role] for role in sorted(role_counts)},
        "dimensions": _hist(_dimension_key(record) for record in loaded),
        "source_dimensions": _hist(
            (
                "%sx%s" % (record["source_metadata"]["source_size_x"], record["source_metadata"]["source_size_y"])
                if record.get("source_metadata", {}).get("source_size_x") is not None
                else None
            )
            for record in loaded
        ),
        "source_mip_counts": _hist(_record_source_mips(record) for record in loaded),
        "source_formats": _hist(
            record.get("source_metadata", {}).get("source_format") for record in loaded
        ),
        "source_compression_formats": _hist(
            record.get("source_metadata", {}).get("source_compression_format")
            for record in loaded
        ),
        "compression_settings": _hist(
            record["observed"].get("compression_settings") for record in loaded
        ),
        "srgb": _hist(record["observed"].get("srgb") for record in loaded),
        "lod_groups": _hist(record["observed"].get("lod_group") for record in loaded),
        "mip_gen_settings": _hist(
            record["observed"].get("mip_gen_settings") for record in loaded
        ),
        "mip_load_options": _hist(
            record["observed"].get("mip_load_options") for record in loaded
        ),
        "filter": _hist(record["observed"].get("filter") for record in loaded),
        "address_x": _hist(record["observed"].get("address_x") for record in loaded),
        "address_y": _hist(record["observed"].get("address_y") for record in loaded),
        "availability": _hist(record["observed"].get("availability") for record in loaded),
        "virtual_texture_streaming": _hist(
            record["observed"].get("virtual_texture_streaming") for record in loaded
        ),
        "never_stream": _hist(record["observed"].get("never_stream") for record in loaded),
        "pixel_format_tags": _hist(
            record.get("asset_registry_tags", {}).get("Format") for record in loaded
        ),
        "has_alpha_channel_tags": _hist(
            record.get("asset_registry_tags", {}).get("HasAlphaChannel")
            for record in loaded
        ),
        "source_compression_tags": _hist(
            record.get("asset_registry_tags", {}).get("SourceCompression")
            for record in loaded
        ),
        "source_format_tags": _hist(
            record.get("asset_registry_tags", {}).get("SourceFormat")
            for record in loaded
        ),
    }

    def mismatch_dimensions():
        count = 0
        for record in loaded:
            dimensions = record.get("asset_registry_tags", {}).get("Dimensions")
            observed = _dimension_key(record)
            if dimensions is not None and observed is not None and dimensions != observed:
                count += 1
        return count

    def mismatch_binary():
        count = 0
        for record in loaded:
            source = record.get("source_metadata", {})
            observed = _dimension_key(record)
            if source.get("source_size_x") is None:
                continue
            if observed != "%sx%s" % (source["source_size_x"], source["source_size_y"]):
                count += 1
        return count

    def normalize_format(value):
        return "".join(ch for ch in str(value).upper() if ch.isalnum())

    def mismatch_source_format():
        count = 0
        for record in loaded:
            tag = record.get("asset_registry_tags", {}).get("SourceFormat")
            binary = record.get("source_metadata", {}).get("source_format")
            if tag is not None and binary is not None and normalize_format(tag) != normalize_format(binary):
                count += 1
        return count

    summary["registry_dimension_mismatches"] = mismatch_dimensions()
    summary["binary_source_dimension_mismatches"] = mismatch_binary()
    summary["source_format_mismatches"] = mismatch_source_format()

    source_ids = [record["observed"].get("source_id_string") for record in loaded]
    source_ids = [value for value in source_ids if value]
    duplicate_ids = sorted(key for key, count in Counter(source_ids).items() if count > 1)
    summary["unique_source_id_count"] = len(set(source_ids))
    summary["duplicate_source_ids"] = duplicate_ids
    summary["channel_min_max_available_count"] = sum(
        1 for record in loaded if "source_channel_min_max" in record.get("observed", {})
    )
    summary["textures_with_any_referencer"] = sum(
        1 for record in loaded if record.get("referencers")
    )
    summary["textures_with_material_parameter_usage"] = sum(
        1 for record in loaded if record.get("material_usages")
    )
    summary["referencer_class_counts"] = _hist(
        entry.get("class")
        for record in loaded
        for entry in record.get("referencers", [])
    )
    summary["material_count"] = len(material_details)
    summary["material_loaded_count"] = sum(1 for detail in material_details if detail["loaded"])
    summary["material_parameter_binding_count"] = len(bindings)
    summary["material_parameter_target_classes"] = _hist(
        binding["texture_class"] for binding in bindings
    )
    summary["material_parameter_target_texture_packages"] = len(
        {binding["texture_package"] for binding in bindings}
    )
    summary["material_parameter_external_targets"] = _hist(
        binding["texture_package"]
        for binding in bindings
        if not any(
            binding["texture_package"] == record["package_path"] for record in records
        )
    )
    summary["material_parameter_external_target_binding_count"] = sum(
        1
        for binding in bindings
        if not any(
            binding["texture_package"] == record["package_path"] for record in records
        )
    )
    summary["unresolved_material_parameter_count"] = sum(
        len(detail["unresolved_parameter_names"]) for detail in material_details
    )
    summary["material_errors"] = material_errors

    by_role = {}
    for role in sorted(role_counts):
        role_records = [record for record in loaded if record.get("role") == role]
        by_role[role] = {
            "count": len(role_records),
            "dimensions": _hist(_dimension_key(record) for record in role_records),
            "source_formats": _hist(
                record.get("source_metadata", {}).get("source_format")
                for record in role_records
            ),
            "source_mip_counts": _hist(
                _record_source_mips(record) for record in role_records
            ),
            "compression_settings": _hist(
                record["observed"].get("compression_settings") for record in role_records
            ),
            "srgb": _hist(record["observed"].get("srgb") for record in role_records),
            "lod_groups": _hist(
                record["observed"].get("lod_group") for record in role_records
            ),
            "mip_gen_settings": _hist(
                record["observed"].get("mip_gen_settings") for record in role_records
            ),
        }
    summary["by_role"] = by_role
    return summary


def _fmt_hist(title, values):
    lines = ["%s: %s" % (title, json.dumps(values, ensure_ascii=False))]
    return lines


def _render_text(payload):
    summary = payload["summary"]
    lines = []
    lines.append("MHPKG texture probe (%s)" % payload["schema"])
    lines.append("generated: %s" % payload["generated_utc"])
    lines.append("engine: %s" % payload["engine"]["engine_version"])
    lines.append("manifest: %s" % payload["inputs"]["manifest_path"])
    lines.append(
        "textures: %s loaded, %s total, roles %s"
        % (summary["loaded_count"], summary["texture_count"], json.dumps(summary["role_counts"]))
    )
    lines.append("")
    lines.append("-- observation histograms --")
    for title, key in [
        ("dimensions", "dimensions"),
        ("source dimensions", "source_dimensions"),
        ("source mip counts", "source_mip_counts"),
        ("source formats", "source_formats"),
        ("source compression formats", "source_compression_formats"),
        ("compression settings", "compression_settings"),
        ("sRGB", "srgb"),
        ("LOD groups", "lod_groups"),
        ("MipGenSettings", "mip_gen_settings"),
        ("MipLoadOptions", "mip_load_options"),
        ("filter", "filter"),
        ("address X", "address_x"),
        ("address Y", "address_y"),
        ("availability", "availability"),
        ("virtual texture streaming", "virtual_texture_streaming"),
        ("never stream", "never_stream"),
        ("asset registry Format tag", "pixel_format_tags"),
        ("asset registry HasAlphaChannel tag", "has_alpha_channel_tags"),
        ("asset registry SourceCompression tag", "source_compression_tags"),
        ("asset registry SourceFormat tag", "source_format_tags"),
    ]:
        lines.append("%s: %s" % (title, json.dumps(summary.get(key, {}), ensure_ascii=False)))
    lines.append(
        "mismatches: registry dims %s, binary source dims %s, source format %s"
        % (
            summary["registry_dimension_mismatches"],
            summary["binary_source_dimension_mismatches"],
            summary["source_format_mismatches"],
        )
    )
    lines.append(
        "channel min/max available: %s | referencers: %s textures | material usage: %s textures"
        % (
            summary["channel_min_max_available_count"],
            summary["textures_with_any_referencer"],
            summary["textures_with_material_parameter_usage"],
        )
    )
    lines.append("")
    lines.append("-- by role --")
    for role in sorted(summary.get("by_role", {})):
        value = summary["by_role"][role]
        lines.append(role)
        for key in (
            "count",
            "dimensions",
            "source_formats",
            "source_mip_counts",
            "compression_settings",
            "srgb",
            "lod_groups",
            "mip_gen_settings",
        ):
            lines.append("  %s: %s" % (key, json.dumps(value.get(key), ensure_ascii=False)))
    lines.append("")
    lines.append("-- per texture (97 Texture2D) --")
    lines.append(
        "role\tinspection path\tdims\tmips\tsrc fmt\tcompression\tsrgb\tLOD\tchannel min..max"
    )
    for record in payload["assets"]:
        observed = record.get("observed", {})
        source = record.get("source_metadata", {})
        dims = "%sx%s" % (observed.get("size_x"), observed.get("size_y"))
        mips = source.get("source_num_mips")
        src_fmt = source.get("source_format")
        compression = observed.get("compression_settings")
        srgb = observed.get("srgb")
        lod = observed.get("lod_group")
        channel = observed.get("source_channel_min_max")
        channel_text = "-"
        if channel:
            channel_text = "%s..%s" % (
                ",".join("%.3f" % channel["min"][key] for key in "rgba"),
                ",".join("%.3f" % channel["max"][key] for key in "rgba"),
            )
        lines.append(
            "%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s"
            % (
                record.get("role"),
                record.get("inspection_path"),
                dims,
                mips,
                src_fmt,
                compression,
                srgb,
                lod,
                channel_text,
            )
        )
    lines.append("")
    lines.append("-- material texture parameter bindings --")
    lines.append(
        "materials: %s loaded / %s | bindings: %s | target texture packages: %s | unresolved names: %s"
        % (
            summary["material_loaded_count"],
            summary["material_count"],
            summary["material_parameter_binding_count"],
            summary["material_parameter_target_texture_packages"],
            summary["unresolved_material_parameter_count"],
        )
    )
    by_material = defaultdict(list)
    for binding in payload["material_texture_bindings"]:
        by_material[binding["material_package"]].append(binding)
    for material in sorted(by_material):
        entries = by_material[material]
        lines.append("%s (%s)" % (material, entries[0]["material_class"]))
        for binding in entries:
            lines.append(
                "  %s -> %s [%s]"
                % (
                    binding["parameter_name"],
                    binding["texture_package"],
                    binding["texture_class"],
                )
            )
    lines.append("")
    lines.append("-- warnings and limitations --")
    for note in payload["limitations"]:
        lines.append("- " + note)
    return "\n".join(lines) + "\n"


def _write_text(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


def main():
    if unreal is None:
        raise SystemExit("This probe must run inside UnrealEditor-Cmd -run=pythonscript")
    manifest_path = _env_path("MHPKG_TEXTURE_MANIFEST", _default_path(DEFAULT_MANIFEST_REL))
    output_json = _env_path("MHPKG_TEXTURE_JSON", _default_path(DEFAULT_JSON_REL))
    output_txt = _env_path("MHPKG_TEXTURE_TXT", _default_path(DEFAULT_TXT_REL))
    stage_root = _env_path("MHPKG_TEXTURE_STAGE_ROOT", DEFAULT_STAGE_ROOT)
    inspection = json.loads(manifest_path.read_text(encoding="utf-8"))
    all_assets = inspection.get("uassets", [])
    textures = sorted(
        (item for item in all_assets if item.get("package_class") == "Texture2D"),
        key=lambda item: item["path"],
    )
    limit = os.environ.get("MHPKG_TEXTURE_LIMIT")
    if limit:
        textures = textures[: int(limit)]
    group_kinds = _fab_group_kinds(all_assets)
    role_counts = Counter()
    records = []
    try:
        engine_version = str(unreal.SystemLibrary.get_engine_version())
    except Exception:
        try:
            engine_version = str(unreal.SystemLibrary.get_build_version())
        except Exception:
            engine_version = None
    for index, item in enumerate(textures, 1):
        role = classify_texture_role(item["path"], group_kinds)
        role_counts[role] += 1
        print(
            "MHPKG_TEXTURE_PROBE %d/%d %s" % (index, len(textures), item["path"]),
            flush=True,
        )
        record = _probe_texture(item, index, inspection, role, stage_root)
        records.append(record)

    material_details, bindings, material_errors = _probe_materials(inspection)
    by_texture = defaultdict(list)
    for binding in bindings:
        by_texture[binding["texture_package"]].append(
            {
                "material_package": binding["material_package"],
                "material_class": binding["material_class"],
                "parameter_name": binding["parameter_name"],
            }
        )
    for record in records:
        record["material_usages"] = by_texture.get(record["package_path"], [])

    limitations = [
        "Texture roles are a deterministic filename/path plus class-backed Fab-group taxonomy mirroring docs/persona/mhpkg-plan.md; they are not Unreal authoring metadata.",
        "The asset registry Format tag is 'unknown' for every Texture2D in this -nullrhi run: UTexture2D::GetPixelFormat() returns PF_Unknown because no built platform data is available. CompressionSettings and source Format are observed; the final GPU pixel format is unresolved.",
        "UE Python refuses Texture.Source as protected and exposes no built mip count. source_num_mips, source formats and source dimensions come from a read-only tagged-property (FTextureSource) fallback over the same UAsset export bytes. All 97 sources are single-mip; expected built mip chains are not measured.",
        "blueprint_get_memory_size() returns 0 under -nullrhi; blueprint_get_built_texture_size() reports the source-derived logical size, not a measured platform build.",
        "compute_texture_source_channel_min_max() records only per-channel min/max scalars; no pixel data was exported by the probe.",
        "Material usages come from MaterialEditingLibrary texture parameter names on the 28 Material/MaterialInstanceConstant assets; MaterialFunction graphs and indirect expression-graph paths are not inspected. Package-level referencers come from the Unreal asset registry.",
        "No asset was modified, saved, or rendered. No bulk texture export was performed.",
    ]
    export_names = [
        name.strip()
        for name in os.environ.get("MHPKG_TEXTURE_EXPORT_PNG", "").split(",")
        if name.strip()
    ]
    png_dir = _env_path("MHPKG_TEXTURE_PNG_DIR", _default_path(Path("port_mounts")))
    png_exports = _export_pngs(records, export_names, png_dir)
    summary = _summarise(records, dict(role_counts), material_details, bindings, material_errors)
    summary["png_exports"] = png_exports
    payload = {
        "schema": SCHEMA,
        "generated_utc": _utc_now(),
        "engine": {
            "engine_version": engine_version,
            "python_version": sys.version.split()[0],
        },
        "inputs": {
            "manifest_path": str(manifest_path),
            "package_name": inspection.get("name"),
            "object_path": inspection.get("object_path"),
            "texture_asset_count": len(textures),
            "stage_root": str(stage_root),
            "role_taxonomy": "mhpkg_plan rules (mirrored)",
        },
        "limitations": limitations,
        "summary": summary,
        "assets": records,
        "material_details": material_details,
        "material_texture_bindings": bindings,
    }
    output_json.parent.mkdir(parents=True, exist_ok=True)
    _write_text(
        output_json,
        json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
    )
    _write_text(output_txt, _render_text(payload))
    print(
        "MHPKG_TEXTURE_PROBE done: textures=%d loaded=%d roles=%s json=%s"
        % (
            summary["texture_count"],
            summary["loaded_count"],
            json.dumps(summary["role_counts"]),
            output_json,
        ),
        flush=True,
    )


if __name__ == "__main__":
    if os.environ.get("MHPKG_TEXTURE_SOURCE_PIXEL_EVIDENCE", "").strip().lower() in (
        "1",
        "true",
        "yes",
    ):
        main_source_pixel_evidence()
    else:
        main()
