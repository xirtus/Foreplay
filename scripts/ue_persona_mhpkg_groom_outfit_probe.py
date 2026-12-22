#!/usr/bin/env python3
"""UE 5.9 reflection probe for the MC Tina .mhpkg groom / binding / outfit / cloth assets.

This script runs inside ``UnrealEditor-Cmd -run=pythonscript`` and writes JSON and
human-readable text.  It only reads authoring properties through UE Python
reflection; it never imports, saves or modifies an asset.

Example invocation (from a UE 5.9 staged copy of the .mhpkg):

    MHPKG_GROOM_OUTFIT_MANIFEST=/repo/port_mounts/persona-mc-tina-inspection.json \\
    MHPKG_GROOM_OUTFIT_JSON=/repo/port_mounts/persona-mc-tina-groom-outfit.json \\
    MHPKG_GROOM_OUTFIT_TXT=/repo/port_mounts/persona-mc-tina-groom-outfit.txt \\
    MHPKG_GROOM_OUTFIT_LOG=/tmp/mhpkg-groom-outfit-ue.log \\
    MHPKG_GROOM_OUTFIT_INCLUDE_CHARACTER=1 \\
    /path/to/UnrealEditor-Cmd /path/to/mc_tina.uproject \\
        -run=pythonscript -Script=/repo/scripts/ue_persona_mhpkg_groom_outfit_probe.py \\
        -unattended -nullrhi -nop4 -nosplash -stdout -FullStdOutLogOutput \\
        -DDC-ForceMemoryCache > /tmp/mhpkg-groom-outfit-ue.log 2>&1

Environment:
  MHPKG_GROOM_OUTFIT_MANIFEST   inspection JSON (default: this repo's
                               port_mounts/persona-mc-tina-inspection.json).
                               ``uassets[].package_class`` selects the four target
                               classes; ``MC_Tina/<path>.uasset`` maps to
                               ``/Game/<path>`` for this package.
  MHPKG_GROOM_OUTFIT_ASSETS     comma/newline separated package paths or object
                               paths; overrides manifest asset discovery.
  MHPKG_GROOM_OUTFIT_JSON       output JSON path.
  MHPKG_GROOM_OUTFIT_TXT        output text path.
  MHPKG_GROOM_OUTFIT_LOG        UE stdout log path.  Read at the end of the run
                               for Unreal load warnings and outfit build counts.
  MHPKG_GROOM_OUTFIT_INCLUDE_CHARACTER
                               "1" to also load the inspection JSON root
                               ``object_path`` (MC_Tina).  Its load makes the
                               missing optional groom slot warnings observable.
  MHPKG_GROOM_OUTFIT_CLASS_FILTER
                               comma separated subset of the four classes.

Reflection notes (observed on UE 5.9, 2026-12-20 build 61469031):
* ``dir(asset)`` lists only part of the UPROPERTY surface (for example
  ``hair_groups_info`` is accepted by ``get_editor_property`` but is absent from
  ``dir``).  The script therefore uses a curated candidate list derived from the
  installed UE 5.9 headers and records every failed read.
* Several USTRUCT ``to_dict()`` calls return ``{}``.  Per-field
  ``get_editor_property`` plus the struct's ``export_text()`` are used instead.
* Some UPROPERTYs (``ChaosOutfitAsset.pieces`` / ``bodies`` / ``outfit`` and
  ``UDataflow.nodes``) are protected: Python's getter rejects them even inside
  ``unreal.LegacyPropertyAccess()``.  Those exact errors are recorded.
"""
from __future__ import annotations

import datetime
import json
import os
import re
import sys
import time
import traceback
from pathlib import Path

try:
    import unreal
except Exception:  # plain-Python "--refresh-log" mode does not need UE
    unreal = None

SCHEMA = "foreplay.persona.mhpkg-groom-outfit-probe.v1"
TARGET_CLASSES = ("GroomAsset", "GroomBindingAsset", "ChaosOutfitAsset", "ChaosClothAsset")
CLASS_ORDER = {name: index for index, name in enumerate(TARGET_CLASSES)}

SCRIPT_PATH = Path(__file__).resolve()
REPO_ROOT = SCRIPT_PATH.parent.parent
DEFAULT_MANIFEST = REPO_ROOT / "port_mounts" / "persona-mc-tina-inspection.json"
DEFAULT_JSON = REPO_ROOT / "port_mounts" / "persona-mc-tina-groom-outfit.json"
DEFAULT_TXT = REPO_ROOT / "port_mounts" / "persona-mc-tina-groom-outfit.txt"


def _utc_now():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _exc_text(exc):
    return "%s: %s" % (type(exc).__name__, exc)


def _safe_len(value):
    try:
        return len(value)
    except Exception:
        return None


def _safe_text(value):
    try:
        return str(value)
    except Exception:
        return repr(value)


def _export_text(value, limit=20000):
    try:
        text = value.export_text()
    except Exception:
        return None
    if text is None:
        return None
    return text if len(text) <= limit else text[:limit] + "\n...[truncated]"


def _to_dict(value):
    try:
        result = value.to_dict()
    except Exception:
        return None
    return result


def _jsonable(value, depth=0):
    """Conservative conversion for values we read from UE reflection."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if depth > 3:
        return _safe_text(value)
    type_name = type(value).__name__
    if type_name in ("Name", "Text"):
        return str(value)
    if hasattr(value, "get_path_name") and hasattr(value, "get_class"):
        try:
            return {"object_path": value.get_path_name(), "class": value.get_class().get_name()}
        except Exception:
            pass
    if type_name in ("Array", "tuple", "list"):
        try:
            return [_jsonable(item, depth + 1) for item in value]
        except Exception:
            return _safe_text(value)
    # UE enum objects expose static_enum and name; their __str__ is the repr
    # form ("<GroomGeometryType.STRANDS: 0>").  Return the stable dotted form.
    if hasattr(value, "static_enum") or (hasattr(value, "value") and hasattr(value, "name")):
        enum_name = getattr(value, "name", None)
        if enum_name is not None:
            return "%s.%s" % (type(value).__name__, enum_name)
        return _safe_text(value)
    return _safe_text(value)


def _is_protected_error(text):
    return "is protected and cannot be read" in text


def _is_not_found_error(text):
    return "Failed to find property" in text


def _merge_error(errors, path, exc):
    errors[path] = _exc_text(exc)


def _read(obj, name, errors, path=None):
    """get_editor_property with an explicit, recorded failure."""
    try:
        return obj.get_editor_property(name), True
    except Exception as exc:
        if errors is not None:
            errors[path or name] = _exc_text(exc)
        return None, False


def _read_fields(obj, names, prefix, errors):
    out = {}
    for name in names:
        value, ok = _read(obj, name, errors, "%s%s" % (prefix, name))
        if ok:
            out[name] = _jsonable(value)
    return out


def _struct_summary(value):
    """Small representation for simple per-platform structs and dataflow instances."""
    out = {}
    as_dict = _to_dict(value)
    if isinstance(as_dict, dict) and as_dict:
        out["to_dict"] = as_dict
    text = _export_text(value, 12000)
    if text is not None:
        out["export_text"] = text
    return out


def _package_from_inspection_path(path):
    """Map an inspection JSON UAsset path to the staged /Game package path.

    The MC Tina archive stores the character at MC_Tina/... while the staged
    project mounts Content/Fab at /Game/Fab.  Every groom/outfit dependency is
    under MC_Tina/Fab, so stripping the outer MC_Tina/ component yields the
    /Game package path.
    """
    if not path:
        return None
    path = str(path).replace("\\", "/")
    if path.endswith(".uasset"):
        path = path[: -len(".uasset")]
    if path.startswith("MC_Tina/"):
        return "/Game/" + path[len("MC_Tina/") :]
    if path.startswith("/Game/"):
        return path.split(".")[0]
    return None


def _normalise_selector(text):
    text = text.strip()
    if not text:
        return None
    if text.endswith(".uasset"):
        return _package_from_inspection_path(text)
    if text.startswith("/Game/"):
        base = text.rsplit("/", 1)[-1]
        if "." in base:
            return text.rsplit(".", 1)[0]
        return text
    return _package_from_inspection_path(text) or text


def _asset_class_from_manifest_record(record):
    if not isinstance(record, dict):
        return None
    for key in ("package_class", "class", "asset_class:", "asset_class"):
        if record.get(key):
            return record[key]
    return None


def _read_manifest_and_assets():
    errors = []
    env_assets = os.environ.get("MHPKG_GROOM_OUTFIT_ASSETS", "").strip()
    manifest_path = Path(os.environ.get("MHPKG_GROOM_OUTFIT_MANIFEST") or DEFAULT_MANIFEST)
    manifest = None
    character_object_path = None
    items = []
    source = "env:MHPKG_GROOM_OUTFIT_ASSETS" if env_assets else "manifest"
    if env_assets:
        for token in re.split(r"[,\n]", env_assets):
            package = _normalise_selector(token)
            if package:
                items.append({"package_path": package, "expected_class": None, "origin": "env"})
    elif manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text())
        except Exception as exc:
            raise SystemExit("Cannot read manifest %s: %s" % (manifest_path, _exc_text(exc)))
        if isinstance(manifest, dict):
            character_object_path = manifest.get("object_path")
            if isinstance(manifest.get("uassets"), list):
                for record in manifest["uassets"]:
                    cls = _asset_class_from_manifest_record(record)
                    if cls not in TARGET_CLASSES:
                        continue
                    package = None
                    if isinstance(record, dict):
                        package = record.get("package_path") or record.get("object_path")
                        if package is None:
                            package = _package_from_inspection_path(record.get("path"))
                        else:
                            package = _normalise_selector(package)
                    if package:
                        items.append(
                            {
                                "package_path": package,
                                "expected_class": cls,
                                "origin": "inspection.uassets",
                                "source_path": record.get("path") if isinstance(record, dict) else None,
                                "bytes": record.get("bytes") if isinstance(record, dict) else None,
                            }
                        )
                    else:
                        errors.append("could not map manifest asset path: %r" % (record,))
            elif isinstance(manifest.get("assets"), list):
                for record in manifest["assets"]:
                    if isinstance(record, str):
                        items.append({"package_path": _normalise_selector(record), "expected_class": None, "origin": "manifest.assets"})
                    elif isinstance(record, dict):
                        selector = record.get("package_path") or record.get("object_path") or record.get("path")
                        package = _normalise_selector(selector)
                        if package:
                            items.append(
                                {
                                    "package_path": package,
                                    "expected_class": _asset_class_from_manifest_record(record),
                                    "origin": "manifest.assets",
                                }
                            )
            else:
                errors.append("manifest has neither 'uassets' nor 'assets' list")
        elif isinstance(manifest, list):
            for record in manifest:
                if isinstance(record, str):
                    items.append({"package_path": _normalise_selector(record), "expected_class": None, "origin": "manifest.list"})
                elif isinstance(record, dict):
                    package = _normalise_selector(record.get("package_path") or record.get("object_path") or record.get("path"))
                    if package:
                        items.append(
                            {
                                "package_path": package,
                                "expected_class": _asset_class_from_manifest_record(record),
                                "origin": "manifest.list",
                            }
                        )
        else:
            raise SystemExit("Unsupported manifest JSON shape in %s" % manifest_path)
    else:
        raise SystemExit("Manifest not found: %s" % manifest_path)

    # Deduplicate while preserving order; prefer a record that carries an expected class.
    deduped = {}
    for item in items:
        package = item.get("package_path")
        if not package:
            continue
        if package not in deduped or (deduped[package].get("expected_class") is None and item.get("expected_class")):
            deduped[package] = item
    items = list(deduped.values())

    class_filter = os.environ.get("MHPKG_GROOM_OUTFIT_CLASS_FILTER", "").strip()
    if class_filter:
        wanted = {part.strip() for part in class_filter.split(",") if part.strip()}
        items = [item for item in items if item.get("expected_class") in wanted]

    items.sort(key=lambda item: (CLASS_ORDER.get(item.get("expected_class"), 99), item.get("package_path") or ""))
    return {
        "manifest_path": str(manifest_path) if manifest_path.exists() else None,
        "source": source,
        "items": items,
        "errors": errors,
        "character_object_path": character_object_path,
        "manifest": manifest,
    }


GROOM_GROUP_FIELDS = [
    "group_index",
    "group_id",
    "group_name",
    "num_curves",
    "num_guides",
    "num_curve_vertices",
    "num_guide_vertices",
    "max_curve_length",
    "is_visible",
]
GROOM_GROUP_EXTRA_ATTEMPTS = ["flags", "lod_infos"]
GROOM_LOD_FIELDS = [
    "curve_decimation",
    "vertex_decimation",
    "angular_threshold",
    "screen_size",
    "thickness_scale",
    "visible",
    "geometry_type",
    "binding_type",
    "simulation",
    "global_interpolation",
]
GROOM_LODS_GROUP_FIELDS = ["auto_lod_bias"]
GROOM_INTERPOLATION_SETTING_FIELDS = [
    "guide_type",
    "hair_to_guide_density",
    "rigged_guide_num_curves",
    "rigged_guide_num_points",
    "interpolation_quality",
    "interpolation_distance",
    "randomize_guide",
    "use_unique_guide",
]
GROOM_DECIMATION_SETTING_FIELDS = ["curve_decimation", "vertex_decimation"]
GROOM_CARD_FIELDS = ["guide_type", "group_index", "lod_index"]
GROOM_CARD_INFO_FIELDS = ["num_cards", "num_card_vertices"]
GROOM_CARDS_TEXTURE_FIELDS = ["layout"]
GROOM_CARD_EXTRA_ATTEMPTS = ["material_slot_name", "invert_uv"]
GROOM_MESH_FIELDS = ["group_index", "lod_index"]
GROOM_MATERIAL_FIELDS = ["slot_name", "material"]
GROOM_RENDERING_FIELDS = ["material_slot_name"]
GROOM_RENDERING_GEOMETRY_FIELDS = [
    "hair_width",
    "hair_width_override",
    "hair_root_scale",
    "hair_tip_scale",
]
GROOM_PHYSICS_SOLVER_FIELDS = [
    "enable_deformation",
    "enable_simulation",
    "niagara_solver",
    "sub_steps",
    "iteration_count",
]


def _probe_groom(asset, errors):
    observed = {}
    derived = {}

    info_array, _ = _read(asset, "hair_groups_info", errors)
    info_records = []
    if info_array is not None:
        for index, info in enumerate(info_array):
            record = _read_fields(info, GROOM_GROUP_FIELDS, "hair_groups_info[%d]." % index, errors)
            for extra in GROOM_GROUP_EXTRA_ATTEMPTS:
                _read(info, extra, errors, "hair_groups_info[%d].%s" % (index, extra))
            record["export_text"] = _export_text(info, 8000)
            info_records.append(record)
        observed["hair_groups_info"] = info_records
        observed["hair_groups_info_count"] = len(info_array)

        derived["hair_group_count"] = len(info_array)
        for field in ("num_curves", "num_guides", "num_curve_vertices", "num_guide_vertices"):
            values = [r.get(field) for r in info_records if isinstance(r.get(field), (int, float))]
            derived[field] = sum(values) if values else None
        lengths = [r.get("max_curve_length") for r in info_records if isinstance(r.get("max_curve_length"), (int, float))]
        derived["max_curve_length"] = max(lengths) if lengths else None

    lod_groups_array, _ = _read(asset, "hair_groups_lod", errors)
    lod_group_records = []
    geometry_histogram = {}
    if lod_groups_array is not None:
        for group_index, lod_group in enumerate(lod_groups_array):
            record = _read_fields(lod_group, GROOM_LODS_GROUP_FIELDS, "hair_groups_lod[%d]." % group_index, errors)
            lods_array, _ = _read(
                lod_group,
                "lods",
                errors,
                "hair_groups_lod[%d].lods" % group_index,
            )
            lods = []
            if lods_array is not None:
                for lod_index, lod in enumerate(lods_array):
                    lod_record = _read_fields(
                        lod,
                        GROOM_LOD_FIELDS,
                        "hair_groups_lod[%d].lods[%d]." % (group_index, lod_index),
                        errors,
                    )
                    geometry_text = _safe_text(lod_record.get("geometry_type", ""))
                    geometry_name = geometry_text.rsplit(".", 1)[-1].lower()
                    if geometry_name in ("strands", "cards", "meshes"):
                        geometry_histogram[geometry_name] = geometry_histogram.get(geometry_name, 0) + 1
                    lods.append(lod_record)
                record["lod_count"] = len(lods_array)
                record["lods"] = lods
            record["export_text"] = _export_text(lod_group, 12000)
            lod_group_records.append(record)
        observed["hair_groups_lod"] = lod_group_records
        observed["hair_groups_lod_count"] = len(lod_groups_array)
        derived["hair_groups_lod_count"] = len(lod_groups_array)
        derived["lod_count_per_group"] = [len(r.get("lods", [])) for r in lod_group_records]
        derived["lod_geometry_histogram"] = geometry_histogram

    interp_array, _ = _read(asset, "hair_groups_interpolation", errors)
    interp_records = []
    if interp_array is not None:
        for index, interp in enumerate(interp_array):
            record = {}
            group_name, ok = _read(interp, "group_name", errors, "hair_groups_interpolation[%d].group_name" % index)
            if ok:
                record["group_name"] = _jsonable(group_name)
            decimation, ok_dec = _read(
                interp, "decimation_settings", errors, "hair_groups_interpolation[%d].decimation_settings" % index
            )
            if ok_dec and decimation is not None:
                record["decimation_settings"] = _read_fields(
                    decimation,
                    GROOM_DECIMATION_SETTING_FIELDS,
                    "hair_groups_interpolation[%d].decimation_settings." % index,
                    errors,
                )
            interpolation, ok_int = _read(
                interp, "interpolation_settings", errors, "hair_groups_interpolation[%d].interpolation_settings" % index
            )
            if ok_int and interpolation is not None:
                record["interpolation_settings"] = _read_fields(
                    interpolation,
                    GROOM_INTERPOLATION_SETTING_FIELDS,
                    "hair_groups_interpolation[%d].interpolation_settings." % index,
                    errors,
                )
            record["export_text"] = _export_text(interp, 8000)
            interp_records.append(record)
        observed["hair_groups_interpolation"] = interp_records
        observed["hair_groups_interpolation_count"] = len(interp_array)
        derived["hair_groups_interpolation_count"] = len(interp_array)

    # Cards and meshes are source descriptions.  The per-LOD counts live in CardsInfo.
    cards_array, _ = _read(asset, "hair_groups_cards", errors)
    card_records = []
    if cards_array is not None:
        for index, card in enumerate(cards_array):
            record = _read_fields(card, GROOM_CARD_FIELDS, "hair_groups_cards[%d]." % index, errors)
            for extra in GROOM_CARD_EXTRA_ATTEMPTS:
                _read(card, extra, errors, "hair_groups_cards[%d].%s" % (index, extra))
            imported_mesh, ok = _read(
                card, "imported_mesh", errors, "hair_groups_cards[%d].imported_mesh" % index
            )
            if ok:
                record["imported_mesh"] = _jsonable(imported_mesh)
            cards_info, ok_info = _read(
                card, "cards_info", errors, "hair_groups_cards[%d].cards_info" % index
            )
            if ok_info and cards_info is not None:
                record["cards_info"] = _read_fields(
                    cards_info,
                    GROOM_CARD_INFO_FIELDS,
                    "hair_groups_cards[%d].cards_info." % index,
                    errors,
                )
            textures, ok_textures = _read(
                card, "textures", errors, "hair_groups_cards[%d].textures" % index
            )
            if ok_textures and textures is not None:
                texture_record = _read_fields(
                    textures,
                    GROOM_CARDS_TEXTURE_FIELDS,
                    "hair_groups_cards[%d].textures." % index,
                    errors,
                )
                textures_array, ok_ta = _read(
                    textures,
                    "textures",
                    errors,
                    "hair_groups_cards[%d].textures.textures" % index,
                )
                if ok_ta and textures_array is not None:
                    non_null = [entry for entry in textures_array if entry is not None]
                    texture_record["texture_count"] = len(textures_array)
                    texture_record["non_null_texture_count"] = len(non_null)
                    texture_record["non_null_texture_paths"] = [
                        entry.get_path_name() if hasattr(entry, "get_path_name") else _safe_text(entry)
                        for entry in non_null
                    ]
                record["textures"] = texture_record
            record["export_text"] = _export_text(card, 8000)
            card_records.append(record)
        observed["hair_groups_cards"] = card_records
        observed["hair_groups_cards_count"] = len(cards_array)
        derived["hair_groups_cards_count"] = len(cards_array)
        card_counts = [r.get("cards_info", {}).get("num_cards", 0) or 0 for r in card_records]
        card_vertex_counts = [r.get("cards_info", {}).get("num_card_vertices", 0) or 0 for r in card_records]
        derived["cards_info_num_cards_total"] = sum(card_counts)
        derived["cards_info_num_card_vertices_total"] = sum(card_vertex_counts)

    meshes_array, _ = _read(asset, "hair_groups_meshes", errors)
    mesh_records = []
    if meshes_array is not None:
        for index, mesh in enumerate(meshes_array):
            record = _read_fields(mesh, GROOM_MESH_FIELDS, "hair_groups_meshes[%d]." % index, errors)
            imported_mesh, ok = _read(
                mesh,
                "imported_mesh",
                errors,
                "hair_groups_meshes[%d].imported_mesh" % index,
            )
            if ok:
                record["imported_mesh"] = _jsonable(imported_mesh)
            record["export_text"] = _export_text(mesh, 8000)
            mesh_records.append(record)
        observed["hair_groups_meshes"] = mesh_records
        observed["hair_groups_meshes_count"] = len(meshes_array)
        derived["hair_groups_meshes_count"] = len(meshes_array)

    materials_array, _ = _read(asset, "hair_groups_materials", errors)
    material_records = []
    if materials_array is not None:
        for index, material in enumerate(materials_array):
            record = _read_fields(
                material,
                GROOM_MATERIAL_FIELDS,
                "hair_groups_materials[%d]." % index,
                errors,
            )
            record["export_text"] = _export_text(material, 4000)
            material_records.append(record)
        observed["hair_groups_materials"] = material_records
        observed["hair_groups_materials_count"] = len(materials_array)
        derived["hair_groups_materials_count"] = len(materials_array)

    # Rendering: keep the compact per-group values and the raw struct export.
    rendering_array, _ = _read(asset, "hair_groups_rendering", errors)
    rendering_records = []
    if rendering_array is not None:
        for index, rendering in enumerate(rendering_array):
            record = _read_fields(
                rendering,
                GROOM_RENDERING_FIELDS,
                "hair_groups_rendering[%d]." % index,
                errors,
            )
            for struct_name, fields in (
                ("geometry_settings", GROOM_RENDERING_GEOMETRY_FIELDS),
                ("shadow_settings", []),
                ("advanced_settings", []),
            ):
                value, ok = _read(
                    rendering,
                    struct_name,
                    errors,
                    "hair_groups_rendering[%d].%s" % (index, struct_name),
                )
                if ok and value is not None:
                    record[struct_name] = _read_fields(
                        value,
                        fields,
                        "hair_groups_rendering[%d].%s." % (index, struct_name),
                        errors,
                    )
                    record[struct_name]["export_text"] = _export_text(value, 4000)
            record["export_text"] = _export_text(rendering, 8000)
            rendering_records.append(record)
        observed["hair_groups_rendering"] = rendering_records
        observed["hair_groups_rendering_count"] = len(rendering_array)

    physics_array, _ = _read(asset, "hair_groups_physics", errors)
    physics_records = []
    if physics_array is not None:
        for index, physics in enumerate(physics_array):
            record = {}
            solver, ok = _read(
                physics,
                "solver_settings",
                errors,
                "hair_groups_physics[%d].solver_settings" % index,
            )
            if ok and solver is not None:
                record["solver_settings"] = _read_fields(
                    solver,
                    GROOM_PHYSICS_SOLVER_FIELDS,
                    "hair_groups_physics[%d].solver_settings." % index,
                    errors,
                )
                record["solver_settings"]["export_text"] = _export_text(solver, 4000)
            record["export_text"] = _export_text(physics, 4000)
            physics_records.append(record)
        observed["hair_groups_physics"] = physics_records
        observed["hair_groups_physics_count"] = len(physics_array)

    # Global, editor-visible settings.
    for name in (
        "enable_global_interpolation",
        "enable_simulation_cache",
        "hair_interpolation_type",
        "rigged_skeletal_mesh",
        "lod_mode",
        "auto_lod_bias",
    ):
        value, ok = _read(asset, name, errors, "groom.%s" % name)
        if ok:
            observed[name] = _jsonable(value)
    for name in ("min_lod", "disable_below_min_lod_stripping"):
        value, ok = _read(asset, name, errors, "groom.%s" % name)
        if ok and value is not None:
            observed[name] = _struct_summary(value)
    value, ok = _read(asset, "dataflow_settings", errors, "groom.dataflow_settings")
    if ok and value is not None:
        observed["dataflow_settings"] = _struct_summary(value)

    # Probe candidates that were removed or report them as absent in this build.
    for absent_candidate in ("deformed_group_sections", "effective_lod_bias"):
        _read(asset, absent_candidate, errors, "groom.%s" % absent_candidate)

    return observed, derived


BINDING_FIELDS = [
    "groom_binding_type",
    "source_mesh_requested_lod",
    "source_mesh_used_lod",
    "target_mesh_requested_min_lod",
    "target_mesh_used_min_lod",
    "num_interpolation_points",
    "matching_section",
    "target_binding_attribute",
]
BINDING_GROUP_INFO_FIELDS = ["ren_root_count", "ren_lod_count", "sim_root_count", "sim_lod_count"]


def _probe_binding(asset, errors):
    observed = {}
    derived = {}
    for name in ("groom", "source_skeletal_mesh", "target_skeletal_mesh"):
        value, ok = _read(asset, name, errors, "binding.%s" % name)
        if ok:
            observed[name] = _jsonable(value)
    for name in BINDING_FIELDS:
        value, ok = _read(asset, name, errors, "binding.%s" % name)
        if ok:
            observed[name] = _jsonable(value)
    for name in ("source_geometry_cache", "target_geometry_cache"):
        value, ok = _read(asset, name, errors, "binding.%s" % name)
        if ok:
            observed[name] = _jsonable(value)
    _read(asset, "bindings", errors, "binding.bindings")

    groups, _ = _read(asset, "group_infos", errors, "binding.group_infos")
    group_records = []
    if groups is not None:
        for index, group in enumerate(groups):
            record = _read_fields(
                group,
                BINDING_GROUP_INFO_FIELDS,
                "binding.group_infos[%d]." % index,
                errors,
            )
            record["export_text"] = _export_text(group, 4000)
            group_records.append(record)
        observed["group_infos"] = group_records
        observed["group_infos_count"] = len(groups)
        derived["group_info_count"] = len(groups)

    source = observed.get("source_skeletal_mesh")
    target = observed.get("target_skeletal_mesh")
    source_path = source.get("object_path") if isinstance(source, dict) else None
    target_path = target.get("object_path") if isinstance(target, dict) else None
    derived["source_equals_target_mesh"] = (
        source_path == target_path if source_path is not None and target_path is not None else None
    )
    if isinstance(observed.get("num_interpolation_points"), int):
        derived["num_interpolation_points"] = observed["num_interpolation_points"]
    return observed, derived


def _probe_dataflow_instance(asset, errors, label):
    """Read the DataflowInstance fields that Python does expose and keep its text."""
    instance, ok = _read(asset, "dataflow_instance", errors, "%s.dataflow_instance" % label)
    if not ok or instance is None:
        return None
    record = {}
    dataflow_asset, ok_df = _read(
        instance, "dataflow_asset", errors, "%s.dataflow_instance.dataflow_asset" % label
    )
    if ok_df:
        record["dataflow_asset"] = _jsonable(dataflow_asset)
    terminal, ok_term = _read(
        instance, "dataflow_terminal", errors, "%s.dataflow_instance.dataflow_terminal" % label
    )
    if ok_term:
        record["dataflow_terminal"] = _jsonable(terminal)
    overrides, ok_over = _read(
        instance,
        "variable_overrides",
        errors,
        "%s.dataflow_instance.variable_overrides" % label,
    )
    if ok_over:
        record["variable_overrides_export_text"] = _export_text(overrides, 12000)
    text = _export_text(instance, 20000)
    record["export_text"] = text
    # Strings in the export text reference source cloth assets and source body
    # parts.  Keep the concise list of /Game object references as a convenience.
    if text:
        record["referenced_game_paths"] = sorted(set(re.findall(r"/Game/[A-Za-z0-9_./\\-]+", text)))
    # These fields exist in C++ but are not readable from Python reflection.
    for name in ("owner", "preview_blueprint_variable_overrides"):
        _read(instance, name, errors, "%s.dataflow_instance.%s" % (label, name))
    return record


def _probe_cloth_common(asset, errors, label):
    """Fields shared by UChaosClothAsset and UChaosOutfitAsset (UChaosClothAssetBase)."""
    observed = {}
    derived = {}
    observed["dataflow_instance"] = _probe_dataflow_instance(asset, errors, label)

    materials, _ = _read(asset, "materials", errors, "%s.materials" % label)
    material_records = []
    if materials is not None:
        for index, material in enumerate(materials):
            record = {}
            slot_name, ok_slot = _read(
                material, "material_slot_name", errors, "%s.materials[%d].material_slot_name" % (label, index)
            )
            if ok_slot:
                record["material_slot_name"] = _jsonable(slot_name)
            material_interface = None
            try:
                material_interface = material.material_interface
            except Exception:
                pass
            if material_interface is None:
                try:
                    material_interface = material.get_editor_property("material_interface")
                except Exception as exc:
                    errors["%s.materials[%d].material_interface" % (label, index)] = _exc_text(exc)
            if material_interface is not None:
                record["material_interface"] = _jsonable(material_interface)
            record["export_text"] = _export_text(material, 8000)
            material_records.append(record)
        observed["materials"] = material_records
        observed["materials_count"] = len(materials)
        derived["materials_count"] = len(materials)

    lod_info, _ = _read(asset, "lod_info", errors, "%s.lod_info" % label)
    lod_records = []
    if lod_info is not None:
        for index, lod in enumerate(lod_info):
            record = {}
            for name in ("screen_size", "lod_hysteresis"):
                value, ok = _read(lod, name, errors, "%s.lod_info[%d].%s" % (label, index, name))
                if ok:
                    record[name] = _struct_summary(value) if hasattr(value, "export_text") else _jsonable(value)
            record["export_text"] = _export_text(lod, 16000)
            lod_records.append(record)
        observed["lod_info"] = lod_records
        observed["lod_info_count"] = len(lod_info)
        derived["lod_info_count"] = len(lod_info)

    for name in (
        "support_ray_tracing",
        "ray_tracing_min_lod",
        "shadow_physics_asset",
        "overlay_material",
        "overlay_material_max_draw_distance",
        "asset_import_data",
    ):
        value, ok = _read(asset, name, errors, "%s.%s" % (label, name))
        if ok:
            observed[name] = _jsonable(value)
    for name in (
        "min_lod",
        "min_quality_level_lod",
        "disable_below_min_lod_stripping",
    ):
        value, ok = _read(asset, name, errors, "%s.%s" % (label, name))
        if ok and value is not None:
            observed[name] = _struct_summary(value)
    return observed, derived


def _probe_cloth(asset, errors):
    observed, derived = _probe_cloth_common(asset, errors, "cloth")
    for name in ("skeleton", "physics_asset"):
        value, ok = _read(asset, name, errors, "cloth.%s" % name)
        if ok:
            observed[name] = _jsonable(value)
    # Confirm that the C++ count/collection accessors are not Python-callable.
    for method_name in (
        "has_dataflow",
        "get_dataflow",
        "get_num_cloth_simulation_models",
        "get_collections",
        "get_cloth_collections",
        "get_lod_info",
        "get_lod_num",
        "get_ref_skeleton",
    ):
        present = hasattr(asset, method_name)
        derived.setdefault("python_method_availability", {})[method_name] = present
    derived["cloth_simulation_model_count_exposed_to_python"] = None
    return observed, derived


OUTFIT_KNOWN_FIELDS = [
    "dataflow_instance",
    "materials",
    "lod_info",
    "min_quality_level_lod",
    "disable_below_min_lod_stripping",
    "min_lod",
    "support_ray_tracing",
    "ray_tracing_min_lod",
    "shadow_physics_asset",
    "overlay_material",
    "overlay_material_max_draw_distance",
]


def _probe_outfit(asset, errors):
    observed, derived = _probe_cloth_common(asset, errors, "outfit")
    # UChaosOutfitAsset's piece/body/outfit and collection state is C++-protected.
    # Probe both through get_editor_property and within the legacy access scope so
    # the JSON records the exact refusal from this editor build.
    legacy_errors = {}
    for name in ("pieces", "bodies", "outfit", "outfit_collection"):
        value, ok = _read(asset, name, errors, "outfit.%s" % name)
        if ok:
            observed.setdefault("unexpectedly_readable", {})[name] = _jsonable(value)
    try:
        legacy_scope = getattr(unreal, "LegacyPropertyAccess", None)
        if legacy_scope is not None:
            with legacy_scope():
                for name in ("pieces", "bodies", "outfit", "outfit_collection"):
                    _read(asset, name, legacy_errors, "outfit.legacy.%s" % name)
        else:
            legacy_errors["outfit.legacy"] = "unreal.LegacyPropertyAccess is not exposed"
    except Exception as exc:
        legacy_errors["outfit.legacy.scope"] = _exc_text(exc)
    observed["legacy_property_access_attempt"] = legacy_errors
    derived["outfit_piece_count_exposed_to_python"] = None
    derived["outfit_bodies_count_exposed_to_python"] = None
    derived["cloth_simulation_model_count_exposed_to_python"] = None
    for method_name in ("get_num_cloth_simulation_models", "get_num_lods", "get_num_pieces"):
        derived.setdefault("python_method_availability", {})[method_name] = hasattr(asset, method_name)
    return observed, derived


def probe_asset(item):
    package_path = item["package_path"]
    expected_class = item.get("expected_class")
    record = {
        "package_path": package_path,
        "expected_class": expected_class,
        "origin": item.get("origin"),
        "source_path": item.get("source_path"),
        "uasset_bytes": item.get("bytes"),
        "load_ok": False,
    }
    errors = {}
    try:
        asset = unreal.EditorAssetLibrary.load_asset(package_path)
    except Exception as exc:
        record["load_error"] = _exc_text(exc)
        return record
    if asset is None:
        record["load_error"] = "EditorAssetLibrary.load_asset returned None"
        return record

    record["load_ok"] = True
    try:
        record["object_path"] = asset.get_path_name()
        record["class_path"] = asset.get_class().get_path_name()
        record["class"] = asset.get_class().get_name()
        try:
            record["object_name"] = asset.get_name()
        except Exception:
            pass
        try:
            dir_names = sorted(name for name in dir(asset) if not name.startswith("_"))
            record["dir_name_count"] = len(dir_names)
            record["dir_names"] = dir_names
        except Exception as exc:
            record["dir_error"] = _exc_text(exc)

        actual_class = record["class"]
        if expected_class and expected_class != actual_class:
            record["class_mismatch"] = "%s != manifest %s" % (actual_class, expected_class)
        record["kind"] = actual_class
        if actual_class == "GroomAsset":
            observed, derived = _probe_groom(asset, errors)
        elif actual_class == "GroomBindingAsset":
            observed, derived = _probe_binding(asset, errors)
        elif actual_class == "ChaosOutfitAsset":
            observed, derived = _probe_outfit(asset, errors)
        elif actual_class == "ChaosClothAsset":
            observed, derived = _probe_cloth(asset, errors)
        else:
            observed, derived = {}, {"unsupported_actual_class": actual_class}
        record["observed"] = observed
        record["derived"] = derived
    except Exception as exc:
        record["probe_exception"] = traceback.format_exc(limit=8)
        record["probe_error"] = _exc_text(exc)

    record["access_errors"] = errors
    protected = [key for key, text in errors.items() if _is_protected_error(text)]
    not_found = [key for key, text in errors.items() if _is_not_found_error(text)]
    record["access_error_counts"] = {
        "protected": len(protected),
        "not_found": len(not_found),
        "other": len(errors) - len(protected) - len(not_found),
    }
    return record


LOG_WARNING_LOGGER_PREFIXES = (
    "LogMetaHumanCharacter",
    "LogSkeletalMesh",
    "LogChaosClothAsset",
    "LogChaosOutfitAsset",
    "LogGroom",
    "LogHairStrands",
    "LogLinker",
    "LogStreaming",
    "LogStaticMesh",
    "LogDerivedDataCache",
    "LogZenServiceInstance",
)


def read_ue_log(log_path):
    """Summarise relevant UE warnings and outfit build lines from this run's log."""
    result = {"path": log_path, "available": False}
    if not log_path:
        return result
    p = Path(log_path)
    if not p.exists():
        result["error"] = "log path does not exist"
        return result
    try:
        text = p.read_text(errors="replace")
    except Exception as exc:
        result["error"] = _exc_text(exc)
        return result
    result["available"] = True
    result["bytes_read_at_script_end"] = len(text)
    warning_lines = []
    detail_lines = []
    outfit_builds = []
    fixup_by_asset = {}
    missing_slots = []
    for line in text.splitlines():
        if not (": Warning:" in line or ": Error:" in line or ": Error " in line):
            continue
        if "LogPython" in line or "LogInit: Display:" in line:
            # Exclude the editor's duplicated Warning/Error summary block.
            continue
        if any(prefix in line for prefix in LOG_WARNING_LOGGER_PREFIXES):
            warning_lines.append(line)
        if "Removing slot selection with missing item" in line:
            missing_slots.append(line)
        if "Optional Content folder not found" in line:
            detail_lines.append(line)
    for line in text.splitlines():
        match = re.search(
            r"LogChaosOutfitAsset: Display: \[(?P<asset>[^\]]+)\] Build start: InOutfit=(?P<outfit>[^ ]+) Pieces=(?P<pieces>\d+)\.",
            line,
        )
        if match:
            outfit_builds.append(
                {
                    "asset": match.group("asset"),
                    "in_outfit": match.group("outfit"),
                    "pieces": int(match.group("pieces")),
                    "raw_line": line,
                }
            )
        fixup = re.search(
            r"\[AssetLog\] (?P<asset>[^:]+\.uasset): Fix LOD \d+ Section \d+ Material index from \d+ to \d+\.",
            line,
        )
        if fixup:
            key = fixup.group("asset")
            fixup_by_asset[key] = fixup_by_asset.get(key, 0) + 1
    result["warning_error_lines"] = warning_lines
    result["warning_error_line_count"] = len(warning_lines)
    result["optional_content_folder_warning_lines"] = detail_lines
    result["missing_optional_slot_selection_lines"] = missing_slots
    result["outfit_build_events"] = outfit_builds
    result["skeletal_mesh_material_index_fixup_count"] = sum(fixup_by_asset.values())
    result["skeletal_mesh_material_index_fixups_by_asset"] = fixup_by_asset
    # De-duplicate lines that the UE summary repeats.
    unique_warnings = []
    seen = set()
    for line in warning_lines:
        message = line.split("]Log", 1)[-1] if "]Log" in line else line
        if message not in seen:
            seen.add(message)
            unique_warnings.append(line)
    result["unique_warning_error_lines"] = unique_warnings
    return result


def _histogram_add(target, key):
    if key is None:
        return
    key = _safe_text(key).rsplit(".", 1)[-1].lower()
    target[key] = target.get(key, 0) + 1


def summarise(records):
    out = {
        "asset_count_expected": len(records),
        "asset_count_loaded": sum(1 for record in records if record.get("load_ok")),
        "class_counts_loaded": {},
        "class_counts_expected": {},
        "groom_totals": {},
        "grooms": [],
        "bindings": [],
        "outfits": [],
        "cloths": [],
    }
    for record in records:
        cls = record.get("expected_class") or record.get("class")
        if cls:
            out["class_counts_expected"][cls] = out["class_counts_expected"].get(cls, 0) + 1
        if record.get("load_ok") and record.get("class"):
            out["class_counts_loaded"][record["class"]] = out["class_counts_loaded"].get(record["class"], 0) + 1

    grooms = [record for record in records if record.get("class") == "GroomAsset"]
    totals = {
        "hair_groups": 0,
        "num_curves": 0,
        "num_guides": 0,
        "num_curve_vertices": 0,
        "num_guide_vertices": 0,
        "lod_entries": 0,
        "lod_geometry_histogram": {},
        "hair_groups_cards_entries": 0,
        "hair_groups_meshes_entries": 0,
        "hair_groups_materials_entries": 0,
    }
    any_value = False
    for record in grooms:
        derived = record.get("derived", {})
        observed = record.get("observed", {})
        summary = {
            "package_path": record.get("package_path"),
            "object_name": record.get("object_name"),
            "hair_group_count": derived.get("hair_group_count"),
            "num_curves": derived.get("num_curves"),
            "num_guides": derived.get("num_guides"),
            "num_curve_vertices": derived.get("num_curve_vertices"),
            "num_guide_vertices": derived.get("num_guide_vertices"),
            "max_curve_length": derived.get("max_curve_length"),
            "lod_count_per_group": derived.get("lod_count_per_group"),
            "lod_geometry_histogram": derived.get("lod_geometry_histogram"),
            "hair_groups_cards_count": derived.get("hair_groups_cards_count"),
            "hair_groups_meshes_count": derived.get("hair_groups_meshes_count"),
            "hair_groups_materials_count": derived.get("hair_groups_materials_count"),
            "groups": [
                {
                    "group_name": group.get("group_name"),
                    "num_curves": group.get("num_curves"),
                    "num_guides": group.get("num_guides"),
                    "num_curve_vertices": group.get("num_curve_vertices"),
                    "num_guide_vertices": group.get("num_guide_vertices"),
                    "max_curve_length": group.get("max_curve_length"),
                }
                for group in observed.get("hair_groups_info", [])
            ],
        }
        out["grooms"].append(summary)
        for key in ("hair_group_count", "num_curves", "num_guides", "num_curve_vertices", "num_guide_vertices"):
            value = derived.get(key)
            if isinstance(value, (int, float)):
                totals[key if key != "hair_group_count" else "hair_groups"] += value
                any_value = True
        for group_lod in observed.get("hair_groups_lod", []):
            lods = group_lod.get("lods", [])
            totals["lod_entries"] += len(lods)
            for lod in lods:
                _histogram_add(totals["lod_geometry_histogram"], lod.get("geometry_type"))
        totals["hair_groups_cards_entries"] += derived.get("hair_groups_cards_count") or 0
        totals["hair_groups_meshes_entries"] += derived.get("hair_groups_meshes_count") or 0
        totals["hair_groups_materials_entries"] += derived.get("hair_groups_materials_count") or 0
    out["groom_totals"] = totals

    for record in records:
        if record.get("class") == "GroomBindingAsset":
            observed = record.get("observed", {})
            out["bindings"].append(
                {
                    "package_path": record.get("package_path"),
                    "object_name": record.get("object_name"),
                    "groom": observed.get("groom"),
                    "source_skeletal_mesh": observed.get("source_skeletal_mesh"),
                    "target_skeletal_mesh": observed.get("target_skeletal_mesh"),
                    "source_equals_target_mesh": record.get("derived", {}).get("source_equals_target_mesh"),
                    "groom_binding_type": observed.get("groom_binding_type"),
                    "num_interpolation_points": observed.get("num_interpolation_points"),
                    "matching_section": observed.get("matching_section"),
                    "target_binding_attribute": observed.get("target_binding_attribute"),
                    "source_mesh_used_lod": observed.get("source_mesh_used_lod"),
                    "target_mesh_used_min_lod": observed.get("target_mesh_used_min_lod"),
                    "group_infos": [
                        {k: v for k, v in group.items() if k != "export_text"}
                        for group in observed.get("group_infos", [])
                    ],
                }
            )
        elif record.get("class") == "ChaosOutfitAsset":
            observed = record.get("observed", {})
            dataflow = observed.get("dataflow_instance") or {}
            out["outfits"].append(
                {
                    "package_path": record.get("package_path"),
                    "object_name": record.get("object_name"),
                    "material_count": observed.get("materials_count"),
                    "lod_info_count": observed.get("lod_info_count"),
                    "dataflow_asset": (dataflow.get("dataflow_asset") or {}).get("object_path")
                    if isinstance(dataflow.get("dataflow_asset"), dict)
                    else dataflow.get("dataflow_asset"),
                    "dataflow_terminal": dataflow.get("dataflow_terminal"),
                    "dataflow_referenced_game_paths": dataflow.get("referenced_game_paths"),
                    "piece_count_exposed_to_python": record.get("derived", {}).get(
                        "outfit_piece_count_exposed_to_python"
                    ),
                    "protected_fields": [
                        key for key, text in record.get("access_errors", {}).items() if _is_protected_error(text)
                    ],
                }
            )
        elif record.get("class") == "ChaosClothAsset":
            observed = record.get("observed", {})
            dataflow = observed.get("dataflow_instance") or {}
            out["cloths"].append(
                {
                    "package_path": record.get("package_path"),
                    "object_name": record.get("object_name"),
                    "material_count": observed.get("materials_count"),
                    "lod_info_count": observed.get("lod_info_count"),
                    "skeleton": (observed.get("skeleton") or {}).get("object_path")
                    if isinstance(observed.get("skeleton"), dict)
                    else observed.get("skeleton"),
                    "physics_asset": observed.get("physics_asset"),
                    "dataflow_asset": (dataflow.get("dataflow_asset") or {}).get("object_path")
                    if isinstance(dataflow.get("dataflow_asset"), dict)
                    else dataflow.get("dataflow_asset"),
                    "dataflow_terminal": dataflow.get("dataflow_terminal"),
                    "simulation_model_count_exposed_to_python": record.get("derived", {}).get(
                        "cloth_simulation_model_count_exposed_to_python"
                    ),
                }
            )
    out["groom_totals"]["any_numeric_values"] = any_value
    return out


def render_text(payload):
    lines = []
    lines.append("MC Tina .mhpkg groom / binding / outfit / cloth reflection probe")
    lines.append("schema: %s" % payload["schema"])
    lines.append("generated_utc: %s" % payload["generated_utc"])
    engine = payload.get("engine", {})
    lines.append("engine: %s" % engine.get("engine_version"))
    lines.append("manifest: %s" % payload.get("inputs", {}).get("manifest_path"))
    summary = payload.get("summary", {})
    lines.append(
        "loaded: %s/%s assets; class counts: %s"
        % (
            summary.get("asset_count_loaded"),
            summary.get("asset_count_expected"),
            json.dumps(summary.get("class_counts_loaded", {}), sort_keys=True),
        )
    )
    lines.append("")
    lines.append("== GroomAsset ==")
    totals = summary.get("groom_totals", {})
    lines.append(
        "totals: groups=%s curves=%s guides=%s curve_vertices=%s guide_vertices=%s lod_entries=%s geometry=%s"
        % (
            totals.get("hair_groups"),
            totals.get("num_curves"),
            totals.get("num_guides"),
            totals.get("num_curve_vertices"),
            totals.get("num_guide_vertices"),
            totals.get("lod_entries"),
            json.dumps(totals.get("lod_geometry_histogram", {}), sort_keys=True),
        )
    )
    for groom in summary.get("grooms", []):
        lines.append("- %s" % groom.get("package_path"))
        lines.append(
            "  groups=%s curves=%s guides=%s curve_vertices=%s guide_vertices=%s max_curve_length=%s"
            % (
                groom.get("hair_group_count"),
                groom.get("num_curves"),
                groom.get("num_guides"),
                groom.get("num_curve_vertices"),
                groom.get("num_guide_vertices"),
                groom.get("max_curve_length"),
            )
        )
        lines.append(
            "  lods_per_group=%s geometry=%s cards=%s meshes=%s materials=%s"
            % (
                groom.get("lod_count_per_group"),
                json.dumps(groom.get("lod_geometry_histogram", {}), sort_keys=True),
                groom.get("hair_groups_cards_count"),
                groom.get("hair_groups_meshes_count"),
                groom.get("hair_groups_materials_count"),
            )
        )
        for group in groom.get("groups", []):
            lines.append(
                "  group %s: curves=%s guides=%s curve_vertices=%s guide_vertices=%s max_len=%s"
                % (
                    group.get("group_name"),
                    group.get("num_curves"),
                    group.get("num_guides"),
                    group.get("num_curve_vertices"),
                    group.get("num_guide_vertices"),
                    group.get("max_curve_length"),
                )
            )
    lines.append("")
    lines.append("== GroomBindingAsset ==")
    for binding in summary.get("bindings", []):
        lines.append(
            "- %s: groom=%s type=%s source=%s target=%s same=%s interp_points=%s matching_section=%s attr=%s"
            % (
                binding.get("package_path"),
                (binding.get("groom") or {}).get("object_path") if isinstance(binding.get("groom"), dict) else binding.get("groom"),
                binding.get("groom_binding_type"),
                (binding.get("source_skeletal_mesh") or {}).get("object_path")
                if isinstance(binding.get("source_skeletal_mesh"), dict)
                else binding.get("source_skeletal_mesh"),
                (binding.get("target_skeletal_mesh") or {}).get("object_path")
                if isinstance(binding.get("target_skeletal_mesh"), dict)
                else binding.get("target_skeletal_mesh"),
                binding.get("source_equals_target_mesh"),
                binding.get("num_interpolation_points"),
                binding.get("matching_section"),
                binding.get("target_binding_attribute"),
            )
        )
        lines.append("  group_infos=%s" % json.dumps(binding.get("group_infos", []), sort_keys=True))
    lines.append("")
    lines.append("== ChaosOutfitAsset ==")
    for outfit in summary.get("outfits", []):
        lines.append(
            "- %s: materials=%s lod_info=%s dataflow=%s terminal=%s piece_count_python=%s"
            % (
                outfit.get("package_path"),
                outfit.get("material_count"),
                outfit.get("lod_info_count"),
                outfit.get("dataflow_asset"),
                outfit.get("dataflow_terminal"),
                outfit.get("piece_count_exposed_to_python"),
            )
        )
        if outfit.get("dataflow_referenced_game_paths"):
            lines.append("  dataflow /Game refs: %s" % ", ".join(outfit["dataflow_referenced_game_paths"]))
    lines.append("")
    lines.append("== ChaosClothAsset ==")
    for cloth in summary.get("cloths", []):
        lines.append(
            "- %s: materials=%s lod_info=%s skeleton=%s physics_asset=%s dataflow=%s terminal=%s sim_models_python=%s"
            % (
                cloth.get("package_path"),
                cloth.get("material_count"),
                cloth.get("lod_info_count"),
                cloth.get("skeleton"),
                cloth.get("physics_asset"),
                cloth.get("dataflow_asset"),
                cloth.get("dataflow_terminal"),
                cloth.get("simulation_model_count_exposed_to_python"),
            )
        )
    log = payload.get("ue_log", {})
    lines.append("")
    lines.append("== UE log evidence ==")
    lines.append("log: %s (available=%s)" % (log.get("path"), log.get("available")))
    for event in log.get("outfit_build_events", []):
        lines.append(
            "outfit build: asset=%s in_outfit=%s pieces=%s" % (event.get("asset"), event.get("in_outfit"), event.get("pieces"))
        )
    lines.append("missing optional slot selection lines: %s" % len(log.get("missing_optional_slot_selection_lines", [])))
    for line in log.get("missing_optional_slot_selection_lines", []):
        lines.append("  %s" % line)
    lines.append("warning/error lines that mention missing optional content:")
    for line in log.get("optional_content_folder_warning_lines", []):
        lines.append("  %s" % line)
    lines.append("relevant warning/error lines (unique): %s" % len(log.get("unique_warning_error_lines", [])))
    for line in log.get("unique_warning_error_lines", []):
        lines.append("  %s" % line)
    lines.append(
        "skeletal mesh material-index fixups: %s %s"
        % (log.get("skeletal_mesh_material_index_fixup_count"), json.dumps(log.get("skeletal_mesh_material_index_fixups_by_asset", {}), sort_keys=True))
    )
    lines.append("")
    lines.append("== Reflection limitations recorded ==")
    for note in payload.get("reflection_notes", []):
        lines.append("- %s" % note)
    lines.append("")
    return "\n".join(lines)


def main():
    manifest_info = _read_manifest_and_assets()
    items = manifest_info["items"]
    out_json = Path(os.environ.get("MHPKG_GROOM_OUTFIT_JSON") or DEFAULT_JSON)
    out_txt = Path(os.environ.get("MHPKG_GROOM_OUTFIT_TXT") or DEFAULT_TXT)
    log_path = os.environ.get("MHPKG_GROOM_OUTFIT_LOG")
    for path in (out_json, out_txt):
        path.parent.mkdir(parents=True, exist_ok=True)

    engine_version = None
    try:
        engine_version = unreal.SystemLibrary.get_engine_version()
    except Exception:
        try:
            engine_version = unreal.SystemLibrary.get_build_version()
        except Exception:
            pass

    payload = {
        "schema": SCHEMA,
        "generated_utc": _utc_now(),
        "engine": {
            "engine_version": _safe_text(engine_version) if engine_version is not None else None,
            "python_version": sys.version.split()[0],
            "sys_argv": list(sys.argv),
        },
        "inputs": {
            "manifest_path": manifest_info.get("manifest_path"),
            "asset_source": manifest_info.get("source"),
            "asset_count": len(items),
            "asset_packages": [item["package_path"] for item in items],
            "character_object_path": manifest_info.get("character_object_path"),
            "manifest_errors": manifest_info.get("errors", []),
            "include_character": os.environ.get("MHPKG_GROOM_OUTFIT_INCLUDE_CHARACTER", "") in ("1", "true", "yes"),
        },
        "reflection_notes": [
            "Values are UE Python get_editor_property reads on loaded (not imported) assets; no asset was saved or modified.",
            "dir(asset) is not a complete UPROPERTY enumerator in UE 5.9; the probe reads a curated candidate list derived from the installed UE 5.9 headers and records every refused or absent candidate in each asset's access_errors.",
            "Struct to_dict() returned {} for several UE 5.9 structs (for example HairGroupInfoWithVisibility); export_text() and per-field get_editor_property were used instead. export_text strings are kept as evidence.",
            "ChaosOutfitAsset.pieces / bodies / outfit and UDataflow.nodes are C++-protected. get_editor_property refuses them (recorded verbatim) and does not expose piece/body counts; unreal.LegacyPropertyAccess() did not bypass that refusal in this build.",
            "A UE log line emitted while loading an outfit reports its piece count (LogChaosOutfitAsset Build start: InOutfit=... Pieces=N). It is log evidence, not a reflected property, and is kept separately in ue_log.outfit_build_events.",
            "No groom strands were imported, meshes were built, or visual parity was asserted by this probe. Counts are authoring metadata read from the asset, not a claim of active runtime geometry.",
        ],
        "assets": [],
    }

    def write_payload():
        payload["summary"] = summarise(payload["assets"])
        payload["ue_log"] = read_ue_log(log_path)
        out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
        try:
            out_txt.write_text(render_text(payload) + "\n")
        except Exception:
            pass

    for index, item in enumerate(items):
        print("MHPKG_GROOM_OUTFIT_PROBE asset %d/%d %s" % (index + 1, len(items), item["package_path"]), flush=True)
        try:
            record = probe_asset(item)
        except Exception:
            record = {
                "package_path": item.get("package_path"),
                "expected_class": item.get("expected_class"),
                "load_ok": False,
                "probe_exception": traceback.format_exc(limit=8),
            }
        payload["assets"].append(record)
        write_payload()

    include_character = os.environ.get("MHPKG_GROOM_OUTFIT_INCLUDE_CHARACTER", "") in ("1", "true", "yes")
    character_path = manifest_info.get("character_object_path")
    if include_character and character_path:
        package = character_path.rsplit(".", 1)[0] if "." in character_path else character_path
        print("MHPKG_GROOM_OUTFIT_PROBE optional character load %s" % package, flush=True)
        try:
            character = unreal.EditorAssetLibrary.load_asset(package)
            payload["character_check"] = {
                "object_path": character_path,
                "package_path": package,
                "loaded": character is not None,
                "class": character.get_class().get_name() if character is not None else None,
            }
        except Exception as exc:
            payload["character_check"] = {"object_path": character_path, "loaded": False, "error": _exc_text(exc)}

    # The UE stdout log is written by the engine's output device thread.  Give
    # it a moment to append the tail of the character-load warnings; the
    # --refresh-log helper then merges anything written during shutdown.
    time.sleep(0.5)
    write_payload()
    print("MHPKG_GROOM_OUTFIT_PROBE done: %s" % out_json, flush=True)


def refresh_log():
    """Plain-Python helper: merge the now-complete UE log into an existing JSON/TXT.

    ``UnrealEditor-Cmd`` still writes log lines while Python is finishing and
    during shutdown.  Run this after the editor process has exited:

        MHPKG_GROOM_OUTFIT_LOG=/tmp/ue.log \
        MHPKG_GROOM_OUTFIT_JSON=...json MHPKG_GROOM_OUTFIT_TXT=...txt \
        python3 scripts/ue_persona_mhpkg_groom_outfit_probe.py --refresh-log
    """
    json_path = Path(os.environ.get("MHPKG_GROOM_OUTFIT_JSON") or DEFAULT_JSON)
    txt_path = Path(os.environ.get("MHPKG_GROOM_OUTFIT_TXT") or DEFAULT_TXT)
    payload = json.loads(json_path.read_text())
    log_path = os.environ.get("MHPKG_GROOM_OUTFIT_LOG") or payload.get("ue_log", {}).get("path")
    payload["ue_log"] = read_ue_log(log_path)
    payload["ue_log"]["refreshed_after_engine_exit_utc"] = _utc_now()
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    txt_path.write_text(render_text(payload) + "\n")
    print("refreshed ue_log from %s: %d warning/error lines, %d outfit build events" % (
        log_path,
        payload["ue_log"].get("warning_error_line_count", 0),
        len(payload["ue_log"].get("outfit_build_events", [])),
    ))


if __name__ == "__main__":
    if "--refresh-log" in sys.argv:
        refresh_log()
    else:
        if unreal is None:
            raise SystemExit(
                "This probe must run inside UnrealEditor-Cmd -run=pythonscript; "
                "plain Python only supports --refresh-log."
            )
        main()
