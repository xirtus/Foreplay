#!/usr/bin/env python3
"""Dump authored `MetaHumanCharacter` look settings to JSON through UE reflection.

Run inside Unreal Editor's Python environment, for example:

    MHPKG_LOOK_ASSET=/Game/Tina/MC_Tina \
    MHPKG_LOOK_OUTPUT=port_mounts/persona-mc-tina-look.json \
    "/Users/Shared/Epic Games/UE_5.9/Engine/Binaries/Mac/UnrealEditor-Cmd" \
      /tmp/mc_tina_ue/mc_tina.uproject -run=pythonscript \
      -Script="$PWD/scripts/ue_persona_mhpkg_probe.py" \
      -unattended -nullrhi -nop4 -nosplash -stdout -FullStdOutLogOutput

Environment variables:
  MHPKG_LOOK_ASSET   Asset path passed to EditorAssetLibrary.load_asset.
                     Default: /Game/Tina/MC_Tina
  MHPKG_LOOK_OUTPUT  Output JSON path. Default:
                     <repo>/port_mounts/persona-mc-tina-look.json
  MHPKG_LOOK_EDITOR_LOG  Optional path to the Unreal commandlet's text log.
                     When set, post-load "Removing slot selection with missing
                     item" warnings are copied into
                     internal_collection.log_derived_missing_item_selections
                     with source="editor_log". These entries are explicitly
                     log-derived; they cannot be read from the live instance
                     because MetaHumanInstance::PostLoad has already removed
                     those selections before Python can observe them.

Every value is read through Unreal's reflection API (`get_editor_property` on
the loaded object and its structs/maps). The only log use is the optional,
explicitly labelled missing-selection evidence described above. The probe never
imports, builds, or saves assets. Struct fields are listed explicitly so the
JSON schema is stable and deprecated duplicates are not emitted.
"""

import json
import os
import sys
import tempfile

import unreal

SCHEMA = "foreplay.mhpkg-look/1"
DEFAULT_ASSET_PATH = "/Game/Tina/MC_Tina"
DEFAULT_OUTPUT_REL = os.path.join("port_mounts", "persona-mc-tina-look.json")

# Explicit reflected field lists (Unreal Python property names). The same lists
# are the typed sections in crates/foreplay-persona/src/mhpkg_look.rs.
STRUCT_FIELDS = {
    "LinearColor": ["r", "g", "b", "a"],
    "DirectoryPath": ["path"],
    "MetaHumanCharacterTextureInfo": [
        "size_x", "size_y", "num_slices", "format", "gamma_space",
    ],
    "MetaHumanCharacterSkinProperties": [
        "u", "v", "show_top_underwear", "body_texture_index", "face_texture_index",
        "roughness", "palm_lightness", "palm_tint", "palm_cavity_darkness",
        "fingernail_tint_color", "fingernail_tint_intensity", "fingernail_metallic",
        "fingernail_roughness", "toenail_tint_color", "toenail_tint_intensity",
        "toenail_metallic", "toenail_roughness",
    ],
    "MetaHumanCharacterFrecklesProperties": [
        "density", "strength", "saturation", "tone_shift", "mask",
    ],
    "MetaHumanCharacterAccentRegionProperties": ["redness", "saturation", "lightness"],
    "MetaHumanCharacterAccentRegions": [
        "scalp", "forehead", "nose", "under_eye", "cheeks", "lips", "chin", "ears",
    ],
    "MetaHumanCharacterTextureSourceResolutions": [
        "face_albedo", "face_normal", "face_cavity", "face_animated_maps",
        "body_albedo", "body_normal", "body_cavity", "body_masks",
    ],
    "MetaHumanCharacterSkinTextureSoftSet": ["face", "body"],
    "MetaHumanCharacterMaterialOverrideSet": ["skin", "teeth_and_eyes", "body"],
    "MetaHumanCharacterTextureMaterialOverrides": [
        "enable_texture_overrides", "texture_overrides",
        "enable_material_overrides", "material_overrides",
        "inherit_ui_params_and_src_textures",
    ],
    "MetaHumanCharacterSkinSettings": [
        "skin", "freckles", "accents", "desired_texture_sources_resolutions",
        "texture_material_overrides",
    ],
    "MetaHumanCharacterEyeIrisProperties": [
        "pattern", "rotation", "primary_color_u", "primary_color_v",
        "secondary_color_u", "secondary_color_v", "color_blend",
        "color_blend_softness", "blend_method", "shadow_details",
        "limbal_ring_size", "limbal_ring_softness", "limbal_ring_color",
        "global_saturation", "global_tint",
    ],
    "MetaHumanCharacterEyePupilProperties": ["dilation", "feather"],
    "MetaHumanCharacterEyeCorneaProperties": ["size", "limbus_softness", "limbus_color"],
    "MetaHumanCharacterEyeScleraProperties": [
        "rotation", "use_custom_tint", "tint", "transmission_spread",
        "transmission_color", "vascularity_intensity", "vascularity_coverage",
    ],
    "MetaHumanCharacterEyeProperties": ["iris", "pupil", "cornea", "sclera"],
    "MetaHumanCharacterEyesSettings": ["eye_left", "eye_right"],
    "MetaHumanCharacterFoundationMakeupProperties": [
        "apply_foundation", "preset_index", "color", "intensity", "roughness",
        "concealer",
    ],
    "MetaHumanCharacterEyeMakeupProperties": [
        "type", "primary_color", "secondary_color", "roughness", "opacity", "metalness",
    ],
    "MetaHumanCharacterBlushMakeupProperties": [
        "type", "color", "intensity", "roughness",
    ],
    "MetaHumanCharacterLipsMakeupProperties": [
        "type", "color", "roughness", "opacity", "metalness",
    ],
    "MetaHumanCharacterMakeupSettings": ["foundation", "eyes", "blush", "lips"],
    "MetaHumanCharacterEyelashesProperties": [
        "type", "dye_color", "melanin", "redness", "roughness", "salt_and_pepper",
        "lightness", "enable_grooms",
    ],
    "MetaHumanCharacterTeethProperties": [
        "tooth_length", "tooth_spacing", "upper_shift", "lower_shift", "overbite",
        "overjet", "worn_down", "polycanine", "receding_gums", "narrowness",
        "variation", "jaw_open", "teeth_color", "gum_color", "plaque_color",
        "plaque_amount",
    ],
    "MetaHumanCharacterHeadModelSettings": ["eyelashes", "teeth"],
    "MetaHumanCharacterFaceEvaluationSettings": [
        "global_delta", "high_frequency_delta", "head_scale",
    ],
    "MetaHumanCharacterViewportSettings": [
        "character_environment", "custom_lighting_environment",
        "custom_lighting_environment_key", "background_color", "light_rotation",
        "level_of_detail", "camera_frame", "use_distance_scaled_camera_speed",
        "rendering_quality_profile_index", "always_use_hair_cards",
        "show_viewport_overlays", "show_face_bones", "show_body_bones",
        "show_face_normals", "show_body_normals", "show_face_tangents",
        "show_body_tangents", "show_face_binormals", "show_body_binormals",
        "face_bone_size", "body_bone_size",
    ],
    "MetaHumanCharacterAssemblySettings": [
        "pipeline_type", "pipeline_quality", "root_directory", "common_directory",
        "animation_system_name", "name_override", "archive_name", "output_folder",
        "bake_makeup", "export_zip_file",
    ],
}

# Top-level MetaHumanCharacter properties, in output order.
TOP_LEVEL_PROPERTIES = [
    "preview_material_type",
    "fixed_body_type",
    "has_high_resolution_textures",
    "skin_settings",
    "eyes_settings",
    "makeup_settings",
    "head_model_settings",
    "face_evaluation_settings",
    "viewport_settings",
    "assembly_settings",
    "high_res_body_textures_info",
    "synthesized_face_textures_info",
    "body_textures",
    "synthesized_face_textures",
]


# Python exposes enum entry names as UPPER_SNAKE (UE Pythonizes them). The
# authored C++ enumerator spelling is HumanCase; these few enum tables need
# their exact interior-underscore spelling. Every other entry is rebuilt from
# its reflected UPPER_SNAKE name by the deterministic HumanCase conversion
# below. No value is inferred from display text or from the binary package.
ENUM_LABEL_OVERRIDES = {
    "BodyTextureType": {
        "BODY_BASECOLOR": "Body_Basecolor",
        "BODY_NORMAL": "Body_Normal",
        "BODY_CAVITY": "Body_Cavity",
        "BODY_UNDERWEAR_BASECOLOR": "Body_Underwear_Basecolor",
        "BODY_UNDERWEAR_NORMAL": "Body_Underwear_Normal",
        "BODY_UNDERWEAR_MASK": "Body_Underwear_Mask",
        "CHEST_BASECOLOR": "Chest_Basecolor",
        "CHEST_NORMAL": "Chest_Normal",
        "CHEST_CAVITY": "Chest_Cavity",
        "CHEST_UNDERWEAR_BASECOLOR": "Chest_Underwear_Basecolor",
        "CHEST_UNDERWEAR_NORMAL": "Chest_Underwear_Normal",
    },
    "FaceTextureType": {
        "BASECOLOR": "Basecolor",
        "BASECOLOR_ANIMATED_CM1": "Basecolor_Animated_CM1",
        "BASECOLOR_ANIMATED_CM2": "Basecolor_Animated_CM2",
        "BASECOLOR_ANIMATED_CM3": "Basecolor_Animated_CM3",
        "NORMAL": "Normal",
        "NORMAL_ANIMATED_WM1": "Normal_Animated_WM1",
        "NORMAL_ANIMATED_WM2": "Normal_Animated_WM2",
        "NORMAL_ANIMATED_WM3": "Normal_Animated_WM3",
        "CAVITY": "Cavity",
    },
    "MetaHumanCharacterSkinMaterialSlot": {"LOD5TO7": "LOD5to7"},
}


def _enum_label(value):
    """Return the reflected enum entry name in Unreal's authored spelling."""
    name = getattr(value, "name", None)
    if not name:
        name = str(value).rsplit(".", 1)[-1]
    name = str(name)
    enum_name = type(value).__name__
    overrides = ENUM_LABEL_OVERRIDES.get(enum_name)
    if overrides is not None and name in overrides:
        return overrides[name]
    if name.startswith("LOD") and name[3:].isdigit():
        return name
    if name == "UEFN":
        return name
    return "".join(
        part[:1].upper() + part[1:].lower() for part in name.split("_") if part
    )


def _soft_path_string(value):
    for attr in ("get_asset_path_string", "to_string", "export_text"):
        method = getattr(value, attr, None)
        if callable(method):
            try:
                text = method()
            except Exception:
                continue
            if text is not None:
                return str(text)
    return str(value)


def _object_identity(value):
    if value is None:
        return None
    value_class = value.get_class()
    return {
        "name": str(value.get_name()),
        "class": str(value_class.get_name()),
        "class_path": str(value_class.get_path_name()),
        "object_path": str(value.get_path_name()),
    }


def _asset_reference_record(reference):
    """Reflect an EditorOnlyAssetReference (or equivalent soft reference)."""
    if reference is None:
        return None
    is_null = bool(reference.is_null())
    asset_name = str(reference.get_asset_name()) if not is_null else ""
    path = None
    if not is_null:
        soft_path = reference.to_soft_object_path()
        text = _soft_path_string(soft_path)
        if text and text != "None":
            path = text
    return {
        "is_null": is_null,
        "asset_name": asset_name or None,
        "path": path,
    }


def _palette_item_key_record(key):
    """Reflect one FMetaHumanPaletteItemKey (including its null-key state)."""
    reference = key.get_principal_asset_or_external_wardrobe_item()
    record = _asset_reference_record(reference)
    record["variation"] = str(key.get_editor_property("variation"))
    record["references_external_wardrobe_item"] = bool(
        key.get_editor_property("references_external_wardrobe_item")
    )
    return {
        "variation": record["variation"],
        "references_external_wardrobe_item": record["references_external_wardrobe_item"],
        "is_null": record["is_null"],
        "reference_path": record["path"],
        "reference_asset_name": record["asset_name"],
    }


def _optional_key_lookup(collection, key, key_record):
    """Look up a key's slot/display name, but only for a non-null key.

    UE's lookup treats a null key as a hash-bucket hit and returns an arbitrary
    entry (observed: every null key reported Eyelashes), so null keys must not
    be presented as resolved lookup results.
    """
    if key_record["is_null"]:
        return None, None
    return (
        str(collection.get_item_slot_name(key)),
        str(collection.get_item_display_name(key)),
    )


def _collect_internal_collection(asset, editor_log_path):
    collection = asset.get_editor_property("internal_collection")
    if collection is None:
        return None

    raw_slot_names = list(collection.get_slot_names())
    slot_names = [str(slot) for slot in raw_slot_names]
    raw_all_item_keys = list(collection.get_all_item_keys())
    all_item_keys = [_palette_item_key_record(key) for key in raw_all_item_keys]

    raw_items = list(collection.get_items())
    items = []
    for index, item in enumerate(raw_items):
        wardrobe_item = item.get_editor_property("wardrobe_item")
        principal_asset = None
        if wardrobe_item is not None:
            principal_asset = _asset_reference_record(
                wardrobe_item.get_editor_property("principal_asset")
            )
        items.append(
            {
                "index": index,
                "slot_name": str(item.get_editor_property("slot_name")),
                "variation": str(item.get_editor_property("variation")),
                "display_name": str(item.get_editor_property("display_name")),
                "wardrobe_item": (
                    str(wardrobe_item.get_path_name()) if wardrobe_item is not None else None
                ),
                "principal_asset": principal_asset,
                "unresolved": wardrobe_item is None,
            }
        )

    available_item_keys = {}
    for raw_slot, slot_name in zip(raw_slot_names, slot_names):
        available_item_keys[slot_name] = [
            _palette_item_key_record(key)
            for key in list(collection.get_item_keys_for_slot(raw_slot))
        ]

    instance = collection.get_default_instance()
    allowed_item_keys = {}
    if instance is not None:
        for raw_slot, slot_name in zip(raw_slot_names, slot_names):
            allowed_item_keys[slot_name] = [
                _palette_item_key_record(key)
                for key in list(instance.get_allowed_item_keys_for_slot(raw_slot))
            ]

    slot_selections = []
    selected_slot_names = set()
    if instance is not None:
        for selection in list(instance.get_slot_selections()):
            selected_item = selection.get_editor_property("selected_item")
            key_record = _palette_item_key_record(selected_item)
            resolved_slot, resolved_display = _optional_key_lookup(
                collection, selected_item, key_record
            )
            slot_selections.append(
                {
                    "slot_name": str(selection.get_editor_property("slot_name")),
                    "selected_item": key_record,
                    "resolved_slot_name": resolved_slot,
                    "resolved_display_name": resolved_display,
                }
            )
            selected_slot_names.add(str(selection.get_editor_property("slot_name")))

    collection_identity = _object_identity(collection)
    default_instance = None
    if instance is not None:
        default_instance = _object_identity(instance)
        default_instance["is_assembled"] = bool(instance.is_assembled())
        default_instance["slot_selections"] = slot_selections
        default_instance["unselected_slot_names"] = [
            slot_name for slot_name in slot_names if slot_name not in selected_slot_names
        ]

    return {
        "name": collection_identity["name"],
        "class": collection_identity["class"],
        "class_path": collection_identity["class_path"],
        "object_path": collection_identity["object_path"],
        "is_built": bool(collection.is_built()),
        "quality": reflect(collection.get_quality()),
        "pipeline": _object_identity(collection.get_pipeline()),
        "pipeline_specification": _object_identity(collection.get_pipeline_specification()),
        "slot_names": slot_names,
        "all_item_keys": all_item_keys,
        "items": items,
        "available_item_keys_by_slot": available_item_keys,
        "allowed_item_keys_by_slot": allowed_item_keys,
        "default_instance": default_instance,
        "log_derived_missing_item_selections": _read_log_derived_missing_selections(
            editor_log_path
        ),
    }


MISSING_SELECTION_LOG_PREFIX = (
    "LogMetaHumanCharacterPalette: Warning: Removing slot selection with missing item "
    "from Instance "
)


def _read_log_derived_missing_selections(log_path):
    """Extract explicitly log-derived missing slot-selection warnings.

    UE has already removed these selections by the time Python runs, so they
    cannot come from reflection. Every record says source="editor_log".
    """
    if not log_path:
        return []
    records = []
    seen = set()
    with open(log_path, "r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            offset = line.find(MISSING_SELECTION_LOG_PREFIX)
            if offset < 0:
                continue
            message = line[offset:].rstrip("\r\n")
            rest = message[len(MISSING_SELECTION_LOG_PREFIX):]
            marker = ". SelectedItem=("
            if marker not in rest:
                continue
            instance_path, remainder = rest.split(marker, 1)
            tail = ") is missing from Collection "
            if tail not in remainder:
                continue
            selected_item_text, collection_path = remainder.split(tail, 1)
            if not selected_item_text.startswith("Asset="):
                continue
            selected_item_text = selected_item_text[len("Asset="):]
            variation_marker = ',Variation="'
            if variation_marker not in selected_item_text:
                continue
            asset_path, variation = selected_item_text.rsplit(variation_marker, 1)
            variation = variation[:-1] if variation.endswith('"') else variation
            collection_path = collection_path.strip()
            if collection_path.endswith("."):
                collection_path = collection_path[:-1]
            identity = (asset_path, variation, instance_path, collection_path)
            if identity in seen:
                continue
            seen.add(identity)
            records.append(
                {
                    "source": "editor_log",
                    "item_name": asset_path.rsplit(".", 1)[-1],
                    "asset_path": asset_path,
                    "variation": variation,
                    "instance_path": instance_path,
                    "collection_path": collection_path,
                    "message": message,
                }
            )
    records.sort(key=lambda record: (record["asset_path"], record["variation"]))
    return records


_DIRECT_OBJECT_REFERENCE_PROPERTIES = ("head", "body", "face")


def _direct_object_references(asset):
    """Best-effort explicit head/body/face object property reads.

    MetaHumanCharacter currently exposes no such Python properties; the
    failed lookups are recorded rather than treated as resolved references.
    """
    record = {"head": None, "body": None, "face": None, "lookup_errors": {}}
    for property_name in _DIRECT_OBJECT_REFERENCE_PROPERTIES:
        try:
            value = asset.get_editor_property(property_name)
        except Exception as exc:
            record["lookup_errors"][property_name] = str(exc)
            continue
        if value is None:
            continue
        record[property_name] = (
            str(value.get_path_name()) if hasattr(value, "get_path_name") else str(value)
        )
    return record


def reflect(value):
    """Recursively convert one reflected Unreal Python value to JSON data."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value

    # FName / FText helpers: keep their reflected text.
    if isinstance(value, unreal.Name):
        return str(value)
    text_type = getattr(unreal, "Text", None)
    if text_type is not None and isinstance(value, text_type):
        return str(value)

    # UE enum values expose the reflected enum object plus .name/.value.
    if hasattr(value, "static_enum") and hasattr(value, "name"):
        return _enum_label(value)

    # Structs are reflected member by member via get_editor_property.
    if hasattr(value, "static_struct") and callable(getattr(value, "get_editor_property", None)):
        type_name = str(value.static_struct().get_name())
        if type_name == "SoftObjectPath":
            return _soft_path_string(value)
        fields = STRUCT_FIELDS.get(type_name)
        if fields is None:
            raise TypeError("unhandled reflected struct type: %s" % type_name)
        return {field: reflect(value.get_editor_property(field)) for field in fields}

    # A hard UObject reference is represented by its Unreal object path.
    if hasattr(value, "get_path_name") and hasattr(value, "get_class"):
        return str(value.get_path_name())

    # TMap -> JSON object. Enum keys use their reflected enumerator name.
    if callable(getattr(value, "items", None)):
        out = {}
        for key, item in value.items():
            key_text = _enum_label(key) if hasattr(key, "static_enum") else str(key)
            out[key_text] = reflect(item)
        return out

    # TArray / tuple / Python sequence.
    if hasattr(value, "__iter__") and not isinstance(value, (bytes, bytearray)):
        return [reflect(item) for item in value]

    raise TypeError("unhandled reflected value type: %s (%r)" % (type(value), value))


def _read(object_value, property_name):
    try:
        return object_value.get_editor_property(property_name)
    except Exception as exc:  # include the property in the failure
        raise RuntimeError(
            "could not reflect property %r on %r: %s" % (property_name, object_value, exc)
        ) from exc


def build_look_spec(asset, asset_path, editor_log_path=None):
    asset_class = asset.get_class()
    spec = {
        "schema": SCHEMA,
        "asset": {
            "name": str(asset.get_name()),
            "class": str(asset_class.get_name()),
            "class_path": str(asset_class.get_path_name()),
            "object_path": str(asset.get_path_name()),
            "loaded_asset_path": asset_path,
            "engine_version": str(unreal.SystemLibrary.get_engine_version()),
        },
    }
    for property_name in TOP_LEVEL_PROPERTIES:
        spec[property_name] = reflect(_read(asset, property_name))
    spec["internal_collection"] = _collect_internal_collection(asset, editor_log_path)
    spec["direct_object_references"] = _direct_object_references(asset)
    return spec


def _default_output_path():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    repo_root = os.path.dirname(script_dir)
    return os.path.normpath(os.path.join(repo_root, DEFAULT_OUTPUT_REL))


def _write_json_atomic(path, spec):
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    payload = json.dumps(spec, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"
    fd, temporary = tempfile.mkstemp(prefix=".persona-mhpkg-look-", suffix=".tmp", dir=directory)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except OSError:
            pass
        raise


def main():
    asset_path = os.environ.get("MHPKG_LOOK_ASSET", DEFAULT_ASSET_PATH)
    output_path = os.environ.get("MHPKG_LOOK_OUTPUT") or _default_output_path()
    editor_log_path = os.environ.get("MHPKG_LOOK_EDITOR_LOG") or None

    asset = unreal.EditorAssetLibrary.load_asset(asset_path)
    if asset is None:
        runtime_asset = getattr(unreal, "load_asset", None)
        if callable(runtime_asset):
            asset = runtime_asset(asset_path)
    if asset is None:
        raise RuntimeError("could not load asset %r" % asset_path)

    spec = build_look_spec(asset, asset_path, editor_log_path)
    _write_json_atomic(output_path, spec)

    print(
        "MHPKG_LOOK_OK asset=%s class=%s schema=%s output=%s high_res_body=%d high_res_face=%d "
        "slots=%d items=%d selections=%d log_missing=%d"
        % (
            spec["asset"]["name"],
            spec["asset"]["class"],
            SCHEMA,
            output_path,
            len(spec["high_res_body_textures_info"]),
            len(spec["synthesized_face_textures_info"]),
            len((spec.get("internal_collection") or {}).get("slot_names", [])),
            len((spec.get("internal_collection") or {}).get("items", [])),
            len(
                ((spec.get("internal_collection") or {}).get("default_instance") or {}).get(
                    "slot_selections", []
                )
            ),
            len(
                (spec.get("internal_collection") or {}).get(
                    "log_derived_missing_item_selections", []
                )
            ),
        )
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print("MHPKG_LOOK_ERROR %s: %s" % (type(exc).__name__, exc), file=sys.stderr)
        raise
