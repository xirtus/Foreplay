#!/usr/bin/env python3
"""Dump the MC Tina Lookdev_UHM skin material/channel contract through UE 5.9.

Run inside Unreal Editor's Python environment (reflection only; nothing is
saved, imported, or rendered):

    MHPKG_MATERIAL_OUTPUT="$PWD/port_mounts/persona-mc-tina-material-contract.json" \
    "/Users/Shared/Epic Games/UE_5.9/Engine/Binaries/Mac/UnrealEditor-Cmd" \
      /tmp/mc_tina_ue/mc_tina.uproject -run=pythonscript \
      -Script="$PWD/scripts/ue_persona_material_contract_probe.py" \
      -unattended -nullrhi -nop4 -nosplash -stdout -FullStdOutLogOutput

Environment variables:
  MHPKG_MATERIAL_OUTPUT   Output JSON path. Default:
                          <repo>/port_mounts/persona-mc-tina-material-contract.json
  MHPKG_MATERIAL_ROOT     Lookdev skin root. Default:
                          /Game/Fab/MetaHuman_Casual_Shorts_01/OA_ARCJ_SHORTS/MetaHumans/Common/Lookdev_UHM
  MHPKG_MATERIAL_CHARACTER  Character asset path (for authored look overrides).
                          Default: /Game/Tina/MC_Tina

The probe records graph expressions, input links, named-reroute declarations,
material-instance effective parameters, Texture2DArray source-slice order and
the character's explicit texture/material override settings. It does not try to
resolve an engine C++ parameter-name mapping; that mismatch is left explicit in
the generated evidence and discussed in docs/persona/mhpkg-material-contract.md.
"""

import json
import os
import sys
import tempfile

import unreal

MEL = unreal.MaterialEditingLibrary
SCHEMA = "foreplay.mhpkg-material-contract/1"
DEFAULT_ROOT = (
    "/Game/Fab/MetaHuman_Casual_Shorts_01/OA_ARCJ_SHORTS/MetaHumans/"
    "Common/Lookdev_UHM"
)
DEFAULT_CHARACTER = "/Game/Tina/MC_Tina"
DEFAULT_OUTPUT_REL = os.path.join(
    "port_mounts", "persona-mc-tina-material-contract.json"
)
RUNTIME_UI_PREFIX = "/MetaHumanCharacter"
RUNTIME_HEAD_UI_LOD0 = "/MetaHumanCharacter/Materials/MI_Skin_Head_UI_LOD0"
RUNTIME_BODY_UI = "/MetaHumanCharacter/Materials/MI_Skin_Body_MHC"
RUNTIME_UI_MATERIAL = (
    "/MetaHumanCharacter/Lookdev_UHM/Skin/Materials/M_skin_unified_UI"
)
RUNTIME_UI_ENTRY_ASSETS = [
    RUNTIME_HEAD_UI_LOD0,
    "/MetaHumanCharacter/Materials/MI_Skin_Head_UI_LOD1",
    "/MetaHumanCharacter/Materials/MI_Skin_Head_UI_LOD2",
    "/MetaHumanCharacter/Materials/MI_Skin_Head_UI_LOD3",
    "/MetaHumanCharacter/Materials/MI_Skin_Head_UI_LOD4",
    "/MetaHumanCharacter/Materials/MI_Skin_Head_UI_LOD57",
    "/MetaHumanCharacter/Materials/MI_Skin_Head_UI_LOD0_VT",
    "/MetaHumanCharacter/Materials/MI_Skin_Head_UI_LOD1_VT",
    "/MetaHumanCharacter/Materials/MI_Skin_Head_UI_LOD2_VT",
    "/MetaHumanCharacter/Materials/MI_Skin_Head_UI_LOD3_VT",
    "/MetaHumanCharacter/Materials/MI_Skin_Head_UI_LOD4_VT",
    "/MetaHumanCharacter/Materials/MI_Skin_Head_UI_LOD57_VT",
    RUNTIME_BODY_UI,
    "/MetaHumanCharacter/Materials/MI_Skin_Body_MHC_VT",
]

RUNTIME_KEY_SCALARS = [
    "Use Texture Override",
    "Roughness UI Multiply",
    "Micro Skin Tiling",
    "Micro Skin Normal Strength",
    "Micro Skin Cavity Specular Multiply",
    "Micro MaskA Strength",
    "Micro MaskB Strength",
    "Micro MaskC Strength",
    "Micro MaskD Strength",
    "Flow Map Strength",
]

RUNTIME_KEY_TEXTURES = [
    "Basecolor",
    "Basecolor VT",
    "Normal",
    "Normal VT",
    "Cavity",
    "Cavity VT",
    "Basecolor Animated Delta cm1",
    "Basecolor Animated Delta cm2",
    "Basecolor Animated Delta cm3",
    "Normal Animated Delta wm1",
    "Normal Animated Delta wm2",
    "Normal Animated Delta wm3",
    "Basecolor Original",
    "Basecolor Baked",
    "SRMF Baked",
    "Scatter Baked",
    "Color_CHEST",
    "Normal_CHEST",
    "Cavity_Chest",
    "Underwear_Body_BaseColor",
    "Underwear_Chest_BaseColor",
    "Underwear_Body_Normal",
    "Underwear_Chest_Normal",
    "Underwear_Mask",
]

UE_ENGINE_SOURCE_ROOT = "/Users/Shared/Epic Games/UE_5.9/Engine"
MH_SOURCE_PREFIX = (
    "Plugins/MetaHuman/MetaHumanCharacter/Source/"
)
RUNTIME_SOURCE_EVIDENCE = [
    {
        "file": MH_SOURCE_PREFIX + "MetaHumanCharacterEditor/Private/Subsystem/MetaHumanCharacterSkinMaterials.cpp",
        "lines": "120-143",
        "symbol": "FMetaHumanCharacterSkinMaterials::GetFaceTextureParameterName",
        "fact": "EFaceTextureType Basecolor->'Basecolor', Basecolor_Animated_CM1/2/3->'Basecolor Animated Delta cm1/2/3', Normal->'Normal', Normal_Animated_WM1/2/3->'Normal Animated Delta wm1/2/3', Cavity->'Cavity'. Basecolor/Normal/Cavity gain ' VT' for virtual-texture textures.",
    },
    {
        "file": MH_SOURCE_PREFIX + "MetaHumanCharacterEditor/Private/Subsystem/MetaHumanCharacterSkinMaterials.cpp",
        "lines": "149-179",
        "symbol": "FMetaHumanCharacterSkinMaterials::GetBodyTextureParameterName",
        "fact": "Body_Basecolor->'Basecolor', Body_Normal->'Normal', Body_Cavity->'Cavity', Body_Underwear_Basecolor->'Underwear_Body_BaseColor', Body_Underwear_Normal->'Underwear_Body_Normal', Body_Underwear_Mask->'Underwear_Mask', Chest_Basecolor->'Color_CHEST', Chest_Normal->'Normal_CHEST', Chest_Cavity->'Cavity_Chest', Chest_Underwear_Basecolor->'Underwear_Chest_BaseColor', Chest_Underwear_Normal->'Underwear_Chest_Normal'; VT added for Body_Basecolor/Normal/Cavity and Chest_Cavity.",
    },
    {
        "file": MH_SOURCE_PREFIX + "MetaHumanCharacterEditor/Private/Subsystem/MetaHumanCharacterSkinMaterials.cpp",
        "lines": "787-811",
        "symbol": "FMetaHumanCharacterSkinMaterials::ApplySynthesizedTexturesToFaceMaterial",
        "fact": "Loops the EFaceTextureType map, resolves GetFaceTextureParameterName(TextureType, bWithVTSupport) from the actual texture's VirtualTextureStreaming and calls UMaterialInstanceDynamic::SetTextureParameterValue(ParameterName, Texture) on every face Skin MID.",
    },
    {
        "file": MH_SOURCE_PREFIX + "MetaHumanCharacterEditor/Private/Subsystem/MetaHumanCharacterSkinMaterials.cpp",
        "lines": "1028-1166",
        "symbol": "FMetaHumanCharacterSkinMaterials::GetHeadPreviewMaterialInstance",
        "fact": "Editable/Clay branch loads /MetaHumanCharacter/Materials/MI_Skin_Head_UI_LOD0 (line 1078) or MI_Skin_Head_UI_LOD0_VT (line 1069), with LOD1/2/3/4/57 variants, then wraps each in CreateMaterialInstance(...) (UMaterialInstanceDynamic::Create, line 36).",
    },
    {
        "file": MH_SOURCE_PREFIX + "MetaHumanCharacterEditor/Private/Subsystem/MetaHumanCharacterSkinMaterials.cpp",
        "lines": "1168-1209",
        "symbol": "FMetaHumanCharacterSkinMaterials::GetBodyPreviewMaterialInstance",
        "fact": "Editable/Clay branch loads /MetaHumanCharacter/Materials/MI_Skin_Body_MHC (line 1187) or MI_Skin_Body_MHC_VT (line 1183); returns CreateMaterialInstance(BaseBodyMaterial, ...).",
    },
    {
        "file": MH_SOURCE_PREFIX + "MetaHumanCharacterEditor/Private/MetaHumanCharacterEditorSubsystem.cpp",
        "lines": "4113-4160",
        "symbol": "UMetaHumanCharacterEditorSubsystem::UpdateActorsSkinPreviewMaterial",
        "fact": "Creates HeadMaterialSet with GetHeadPreviewMaterialInstance(Editable, bFaceVirtualTextures) and BodyPreviewMaterialInstance with GetBodyPreviewMaterialInstance(Editable, bBodyVirtualTextures), assigns them to CharacterData->HeadMaterials/BodyMaterial and to the face and body skeletal meshes.",
    },
    {
        "file": MH_SOURCE_PREFIX + "MetaHumanCharacterEditor/Private/MetaHumanCharacterEditorSubsystem.cpp",
        "lines": "1582-1623",
        "symbol": "UMetaHumanCharacterEditorSubsystem::CreateEditorDataForCharacter",
        "fact": "Calls UpdateActorsSkinPreviewMaterial at line 1610; builds GetFinalSkinTextureSet at 1613-1619 and passes it to ApplySkinSettings at 1620. bForceUseExistingTextures is true when SkinSettings.TextureMaterialOverrides.bEnableTextureOverrides is true (line 1604).",
    },
    {
        "file": MH_SOURCE_PREFIX + "MetaHumanCharacterEditor/Private/MetaHumanCharacterEditorSubsystem.cpp",
        "lines": "4852-4866",
        "symbol": "UMetaHumanCharacterEditorSubsystem::UpdateSkinTextures",
        "fact": "Calls FMetaHumanCharacterSkinMaterials::ApplySynthesizedTexturesToFaceMaterial(HeadMaterials, InSkinTextureSet.Face) at 4859 and FMetaHumanCharacterBodyTextureUtils::GetSkinToneAndUpdateMaterials(..., InSkinTextureSet.Body, HeadMaterials, BodyMaterial) at 4862-4865.",
    },
    {
        "file": MH_SOURCE_PREFIX + "MetaHumanCharacterEditor/Private/Subsystem/MetaHumanCharacterBodyTextureUtils.cpp",
        "lines": "388-430",
        "symbol": "FMetaHumanCharacterBodyTextureUtils::UpdateBodyMaterialFromSkinProperties",
        "fact": "For every EBodyTextureType in the supplied map resolves GetBodyTextureParameterName(TextureType, Texture->VirtualTextureStreaming) at 413; Body_* types <= Body_Underwear_Mask call InBodyMID->SetTextureParameterValue (418), types >= Body_Underwear_Mask also call it on every face Skin MID (425).",
    },
    {
        "file": MH_SOURCE_PREFIX + "MetaHumanCharacterEditor/Private/Subsystem/MetaHumanCharacterSkinMaterials.cpp",
        "lines": "336-360",
        "symbol": "FMetaHumanCharacterSkinMaterials::ApplyTextureOverrideParameterToMaterials",
        "fact": "If bEnableTextureOverrides and a non-null TextureOverrides.Body[Body_Basecolor] exists, sets scalar parameter 'Use Texture Override'=1.0 on every face MID and on BodyMID via SetScalarParameterValue(UseTextureOverrideParamName,...); otherwise 0.0.",
    },
    {
        "file": MH_SOURCE_PREFIX + "MetaHumanCharacterEditor/Private/Subsystem/MetaHumanCharacterSkinMaterials.cpp",
        "lines": "36-49",
        "symbol": "UE::MetaHuman::CreateMaterialInstance",
        "fact": "UMaterialInstanceDynamic::Create(InBaseMaterial, GetTransientPackage(), MID_{BaseMaterialName}_{PreviewMaterialType}) - preview skin instances are transient MIDs, not saved MIC assets.",
    },
    {
        "file": MH_SOURCE_PREFIX + "MetaHumanCharacter/Private/MetaHumanCharacterSkin.cpp",
        "lines": "78-104",
        "symbol": "FMetaHumanCharacterSkinTextureSet::Append / FMetaHumanCharacterSkinSettings::GetFinalSkinTextureSet",
        "fact": "Append calls TMap::Append on Face and Body (same-key replacement). GetFinalSkinTextureSet copies InSkinTextureSet, and when bEnableTextureOverrides is true appends LoadedOverrides.",
    },
    {
        "file": MH_SOURCE_PREFIX + "MetaHumanCharacter/Public/MetaHumanCharacterSkin.h",
        "lines": "334-337",
        "symbol": "FMetaHumanCharacterTextureMaterialOverrides::ShouldInheritUIParamsAndSrcTextures",
        "fact": "Returns !bEnableMaterialOverrides || bInheritUIParamsAndSrcTextures. For MC Tina (enable_material_overrides=false) this is true so UI skin params and the character's selected source textures are applied.",
    },
    {
        "file": MH_SOURCE_PREFIX + "MetaHumanDefaultEditorPipeline/Private/MetaHumanDefaultEditorPipelineBase.cpp",
        "lines": "1140-1161",
        "symbol": "UMetaHumanDefaultEditorPipelineBase::ProcessBakedMaterials",
        "fact": "For baked face UMaterialInstanceConstant assets, loops the animated EFaceTextureType set and calls GetFaceTextureParameterName(AnimatedMapType, bUseVTParameterName) then SetTextureParameterValueEditorOnly; these names ('Basecolor Animated Delta cm1..3', 'Normal Animated Delta wm1..3') exist in the baked graph. Lines 858-863 also use 'Basecolor Baked', 'SRMF Baked', 'Normal Baked' on the baked face material.",
    },
    {
        "file": MH_SOURCE_PREFIX + "MetaHumanDefaultEditorPipeline/Private/MetaHumanDefaultEditorPipelineBase.cpp",
        "lines": "819-820",
        "symbol": "UMetaHumanDefaultEditorPipelineBase::ProcessBakedMaterials",
        "fact": "Optional scalable-normal pipeline path sets face MIC static switches 'Use Scalable Normals'=true and 'Use Micro Skin Details'=false. This explains that the saved Lookdev_UHM instance state is not necessarily the exported/built state.",
    },
]

CANDIDATE_PROPS = [
    "material_function", "function", "parameter_name", "default_value",
    "default", "r", "g", "b", "a", "constant", "texture", "sampler_type",
    "sampler_source", "mip_value_mode", "channel", "mask_r", "mask_g",
    "mask_b", "mask_a", "coordinate_index", "u_tiling", "v_tiling",
    "const_coordinate_r", "const_coordinate_g", "desc", "text", "code",
    "input_name", "output_name", "param_name", "value", "location_x",
    "location_y", "name", "world_position_shader_offset", "sampler_index",
    "texture_index", "declaration", "declaration_guid", "variable_guid",
    "input_type", "sort_priority", "bias", "scale", "const_a", "const_b",
    "const_r", "const_g", "use_constant_a", "use_constant_b",
]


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


def _enum_label(value):
    name = getattr(value, "name", None)
    if name:
        return str(name)
    return str(value).rsplit(".", 1)[-1]


def _cv(value, depth=0):
    """Small JSON-safe projection for expression property values."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, unreal.EnumBase):
        return "ENUM:%s.%s" % (type(value).__name__, _enum_label(value))
    if hasattr(value, "get_path_name"):
        return "OBJ:" + str(value.get_path_name())
    if isinstance(value, (list, tuple)):
        return [_cv(item, depth + 1) for item in value[:8]]
    return str(value)[:500]


def _props(expr):
    out = {}
    for name in CANDIDATE_PROPS:
        try:
            value = expr.get_editor_property(name)
        except Exception:
            continue
        out[name] = _cv(value)
    return out


def _graph(owner, exprs, is_function):
    """Serialize a material/material-function graph plus its pin links."""
    by_path = {expr.get_path_name(): index for index, expr in enumerate(exprs)}
    records = []
    for index, expr in enumerate(exprs):
        try:
            input_names = [str(x) for x in MEL.get_material_expression_input_names(expr)]
        except Exception as exc:
            input_names = ["<err:%s>" % exc]
        try:
            output_names = [str(x) for x in MEL.get_material_expression_output_names(expr)]
        except Exception as exc:
            output_names = ["<err:%s>" % exc]
        try:
            if is_function:
                nodes = list(MEL.get_inputs_for_material_function_expression(owner, expr))
            else:
                nodes = list(MEL.get_inputs_for_material_expression(owner, expr))
        except Exception as exc:
            nodes = ["<err:%s>" % exc]
        try:
            source_output_names = [
                str(x)
                for x in MEL.get_input_node_output_names_for_material_expression(expr)
            ]
        except Exception as exc:
            source_output_names = ["<err:%s>" % exc]

        links = []
        for pin_index, pin_name in enumerate(input_names):
            node = nodes[pin_index] if pin_index < len(nodes) else None
            if isinstance(node, str):
                links.append({"input": pin_name, "error": node})
                continue
            if node is None:
                links.append({"input": pin_name, "source": None})
                continue
            links.append({
                "input": pin_name,
                "source": node.get_path_name(),
                "source_index": by_path.get(node.get_path_name()),
                "source_class": str(node.get_class().get_name()),
                "source_name": str(node.get_name()),
                "source_output": (
                    source_output_names[pin_index]
                    if pin_index < len(source_output_names)
                    else None
                ),
            })
        record = {
            "index": index,
            "class": str(expr.get_class().get_name()),
            "name": str(expr.get_name()),
            "path": str(expr.get_path_name()),
            "inputs": input_names,
            "outputs": output_names,
            "links": links,
            "props": _props(expr),
        }
        if record["class"] == "MaterialExpressionNamedRerouteUsage":
            try:
                declaration = MEL.get_named_reroute_declaration(expr)
                if declaration is not None:
                    record["reroute_declaration"] = {
                        "name": str(declaration.get_name()),
                        "index": by_path.get(declaration.get_path_name()),
                        "declaration_name": str(
                            declaration.get_editor_property("name")
                        ),
                    }
            except Exception as exc:
                record["reroute_declaration_error"] = str(exc)
        records.append(record)
    return records


def _color(value):
    try:
        return {
            "r": float(value.get_editor_property("r")),
            "g": float(value.get_editor_property("g")),
            "b": float(value.get_editor_property("b")),
            "a": float(value.get_editor_property("a")),
        }
    except Exception:
        return str(value)


def _parameter_snapshot(asset):
    """Effective scalar/vector/static-switch/texture parameter snapshot."""
    is_material = str(asset.get_class().get_name()) == "Material"
    record = {
        "object_path": str(asset.get_path_name()),
        "class": str(asset.get_class().get_name()),
        "scalar": {},
        "vector": {},
        "static_switch": {},
        "texture": {},
    }
    if not is_material:
        try:
            parent = asset.get_editor_property("parent")
            record["parent_path"] = str(parent.get_path_name()) if parent else None
        except Exception as exc:
            record["parent_path_error"] = str(exc)

    for kind, names_getter, getter in [
        (
            "scalar",
            "get_scalar_parameter_names",
            "get_material_default_scalar_parameter_value",
        ),
        (
            "vector",
            "get_vector_parameter_names",
            "get_material_default_vector_parameter_value",
        ),
        (
            "static_switch",
            "get_static_switch_parameter_names",
            "get_material_default_static_switch_parameter_value",
        ),
        (
            "texture",
            "get_texture_parameter_names",
            "get_material_default_texture_parameter_value",
        ),
    ]:
        try:
            names = list(getattr(MEL, names_getter)(asset))
        except Exception as exc:
            record[kind + "_error"] = str(exc)
            continue
        for raw_name in names:
            name = str(raw_name)
            try:
                if is_material:
                    value = getattr(MEL, getter)(asset, raw_name)
                else:
                    instance_getter = getter.replace(
                        "get_material_default_", "get_material_instance_"
                    )
                    value = getattr(MEL, instance_getter)(asset, raw_name)
                if kind == "vector":
                    record[kind][name] = _color(value)
                elif kind == "texture":
                    record[kind][name] = (
                        str(value.get_path_name()) if value is not None else None
                    )
                else:
                    record[kind][name] = bool(value) if kind == "static_switch" else value
            except Exception as exc:
                record[kind][name] = {"error": str(exc)}
    return record


def _diff_from_parent(child, parent):
    output = {}
    for kind in ("scalar", "vector", "static_switch", "texture"):
        child_values = child.get(kind, {})
        parent_values = parent.get(kind, {})
        output[kind] = sorted(
            name
            for name in child_values
            if child_values.get(name) != parent_values.get(name)
        )
    return output


def _texture_material_overrides(asset):
    """Read the character's authored texture/material override settings."""
    try:
        skin_settings = asset.get_editor_property("skin_settings")
        overrides = skin_settings.get_editor_property("texture_material_overrides")
    except Exception as exc:
        return {"error": str(exc)}
    result = {
        "enable_texture_overrides": bool(
            overrides.get_editor_property("enable_texture_overrides")
        ),
        "enable_material_overrides": bool(
            overrides.get_editor_property("enable_material_overrides")
        ),
        "inherit_ui_params_and_src_textures": bool(
            overrides.get_editor_property("inherit_ui_params_and_src_textures")
        ),
        "texture_overrides": {},
    }
    texture_type_labels = {
        "BASECOLOR": "Basecolor",
        "NORMAL": "Normal",
        "BODY_BASECOLOR": "Body_Basecolor",
        "BODY_UNDERWEAR_MASK": "Body_Underwear_Mask",
        "CHEST_NORMAL": "Chest_Normal",
    }

    def _reference_text(value):
        if value is None:
            return None
        if isinstance(value, str):
            return value
        try:
            if hasattr(value, "get_path_name"):
                return str(value.get_path_name())
        except Exception:
            pass
        try:
            return _soft_path_string(value)
        except Exception:
            return str(value)

    try:
        texture_overrides = overrides.get_editor_property("texture_overrides")
        for side in ("face", "body"):
            mapping = texture_overrides.get_editor_property(side)
            side_record = {}
            for key, value in mapping.items():
                raw_key = _enum_label(key) if hasattr(key, "static_enum") else str(key)
                key_text = texture_type_labels.get(raw_key, raw_key)
                side_record[key_text] = _reference_text(value)
            result["texture_overrides"][side] = side_record
    except Exception as exc:
        result["texture_overrides_error"] = str(exc)
    try:
        material_overrides = overrides.get_editor_property("material_overrides")
        result["material_overrides"] = {
            "skin_count": len(list(material_overrides.get_editor_property("skin"))),
            "teeth_and_eyes_count": len(
                list(material_overrides.get_editor_property("teeth_and_eyes"))
            ),
            "body": (
                _reference_text(material_overrides.get_editor_property("body"))
                if material_overrides.get_editor_property("body") is not None
                else None
            ),
        }
    except Exception as exc:
        result["material_overrides_error"] = str(exc)
    return result


def _runtime_skin_material_contract():
    """Probe the plugin-owned UI skin graph used by transient preview MIDs.

    The /Game Fab Lookdev_UHM copy is the baked branch.  The Editable
    MetaHumanCharacter preview path instead instantiates MIDs from
    /MetaHumanCharacter/Materials/MI_Skin_Head_UI_LOD0 and
    MI_Skin_Body_MHC, which descend from M_skin_unified_UI.  That content is
    shipped with the MetaHumanCharacter plugin, not the MC Tina archive.
    """
    result = {
        "scan_root": RUNTIME_UI_PREFIX,
        "entry_assets": {},
        "chains": {},
        "assets": {},
        "ui_material_graph": None,
    }
    try:
        registry = unreal.AssetRegistryHelpers.get_asset_registry()
        registry.scan_paths_synchronous([RUNTIME_UI_PREFIX], True)
    except Exception as exc:
        result["scan_error"] = str(exc)

    def load(path):
        asset = unreal.EditorAssetLibrary.load_asset(path)
        if asset is None:
            asset = unreal.load_object(None, path + "." + path.rsplit("/", 1)[-1])
        return asset

    cache = {}

    def compact(asset):
        path = str(asset.get_path_name())
        if path in cache:
            return cache[path]
        snapshot = _parameter_snapshot(asset)
        record = {
            "object_path": snapshot["object_path"],
            "class": snapshot["class"],
            "parent_path": snapshot.get("parent_path"),
            "parameter_counts": {
                kind: len(snapshot[kind])
                for kind in ("scalar", "vector", "static_switch", "texture")
            },
            "static_switches": snapshot["static_switch"],
            "key_scalar_values": {
                name: snapshot["scalar"].get(name)
                for name in RUNTIME_KEY_SCALARS
                if name in snapshot["scalar"]
            },
            "key_texture_values": {
                name: snapshot["texture"].get(name)
                for name in RUNTIME_KEY_TEXTURES
                if name in snapshot["texture"]
            },
            "texture_parameter_names": sorted(snapshot["texture"].keys()),
        }
        cache[path] = record
        return record

    for path in RUNTIME_UI_ENTRY_ASSETS:
        asset = load(path)
        if asset is None:
            result["entry_assets"][path] = {"error": "asset-not-loaded"}
            continue
        object_path = str(asset.get_path_name())
        result["entry_assets"][path] = object_path
        chain = []
        current = asset
        for _ in range(12):
            current_path = str(current.get_path_name())
            chain.append(current_path)
            record = compact(current)
            result["assets"][current_path] = record
            parent_path = record.get("parent_path")
            if not parent_path:
                break
            parent = load(parent_path.rsplit(".", 1)[0])
            if parent is None:
                result.setdefault("chain_load_errors", {})[current_path] = parent_path
                break
            current = parent
        result["chains"][path] = chain

    ui_material = load(RUNTIME_UI_MATERIAL)
    if ui_material is None:
        result["ui_material_error"] = "asset-not-loaded"
    else:
        try:
            expressions = list(MEL.get_material_expressions(ui_material))
            result["ui_material_graph"] = {
                "object_path": str(ui_material.get_path_name()),
                "expression_count": len(expressions),
                "material_outputs": _material_outputs(ui_material),
                "expressions": _graph(ui_material, expressions, False),
            }
            print("MHPKG_MATERIAL_UI_GRAPH", len(expressions))
        except Exception as exc:
            result["ui_material_graph_error"] = str(exc)
    return result


def _material_outputs(material):
    outputs = []
    for property_name in dir(unreal.MaterialProperty):
        if not property_name.startswith("MP_"):
            continue
        try:
            prop = getattr(unreal.MaterialProperty, property_name)
            node = MEL.get_material_property_input_node(material, prop)
        except Exception:
            continue
        if node is None:
            continue
        outputs.append({
            "property": property_name,
            "node_class": str(node.get_class().get_name()),
            "node_name": str(node.get_name()),
            "output_name": str(MEL.get_material_property_input_node_output_name(material, prop)),
        })
    return outputs


def _write_atomic(path, document):
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    payload = json.dumps(document, indent=2, sort_keys=True, allow_nan=False) + "\n"
    fd, temporary = tempfile.mkstemp(prefix=".persona-material-contract-", suffix=".tmp", dir=directory)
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
    root = os.environ.get("MHPKG_MATERIAL_ROOT", DEFAULT_ROOT)
    character_path = os.environ.get("MHPKG_MATERIAL_CHARACTER", DEFAULT_CHARACTER)
    output_path = os.environ.get("MHPKG_MATERIAL_OUTPUT") or os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        DEFAULT_OUTPUT_REL,
    )
    material_path = root + "/Skin/Materials/M_skin_unified_baked"
    head_path = root + "/Skin/Materials/Baked/MI_Head_Baked_LOD0"
    body_path = root + "/Skin/Materials/Baked/MI_Body_Baked"

    material = unreal.EditorAssetLibrary.load_asset(material_path)
    head = unreal.EditorAssetLibrary.load_asset(head_path)
    body = unreal.EditorAssetLibrary.load_asset(body_path) or unreal.EditorAssetLibrary.load_asset(
        "/Game/Fab/MetaHuman_Casual_Shorts_01/OA_ARCJ_SHORTS/MetaHumans/Alina/Body/Materials/MI_Body_Baked"
    )
    if material is None or head is None or body is None:
        raise RuntimeError(
            "could not load one of M_skin_unified_baked / MI_Head_Baked_LOD0 / MI_Body_Baked under %r" % root
        )

    material_exprs = list(MEL.get_material_expressions(material))
    graph = {
        "M_skin_unified_baked": {
            "object_path": str(material.get_path_name()),
            "expression_count": len(material_exprs),
            "material_outputs": _material_outputs(material),
            "expressions": _graph(material, material_exprs, False),
        }
    }

    function_specs = [
        ("Skin/Material_Functions", "MF_Skin_ScalableNormals"),
        ("Skin/Material_Functions", "MF_skin_bakedInputs"),
        ("Skin/Material_Functions", "MF_skin_microSkinDetails"),
        ("Skin/Material_Functions", "MF_skin_bentNormalsAO"),
        ("Skin/Material_Functions", "MF_Skin_ScalableNormals_Regions"),
        ("Skin/Material_Functions", "MF_skin_animated"),
        ("Skin/Material_Functions", "MF_skin_globalAdjustmentsPostBake"),
        ("Skin/Material_Functions", "MF_skin_mipmapAdjustments"),
        ("Skin/Material_Functions", "MF_skin_utils"),
        ("Skin/Material_Functions", "MF_skin_scatterAnisotropyPT"),
        ("Skin/Material_Functions", "MF_skin_fuzzApply"),
        ("Skin/Material_Functions", "MF_skin_fakeAO"),
        ("Skin/Material_Functions", "MF_skin_scalability"),
        ("Skin/Material_Functions/Skin_Animated", "MF_HeadMask_TexArraySample"),
        ("Skin/Material_Functions/Skin_Animated", "MF_AnimatedMaps"),
        ("Skin/Material_Functions/Skin_Animated", "MF_HeadMask_01A"),
        ("Skin/Material_Functions/Skin_Animated", "MF_HeadMask_02A"),
        ("Skin/Material_Functions/Skin_Animated", "MF_HeadMask_03A"),
        ("Common/Material_Functions", "MF_normalStrength"),
        ("Common/Material_Functions", "MF_blendNormals"),
        ("Common/Material_Functions", "MF_UDIMs"),
        ("Common/Material_Functions", "MF_UHM_QualitySwitch_Vector3"),
        ("Common/Material_Functions", "MF_UHM_QualitySwitch_Scalar"),
        ("Common/Material_Functions", "MF_UHM_QualitySwitch_MaterialAttributes"),
    ]
    functions = {}
    for folder, name in function_specs:
        path = root + "/" + folder + "/" + name
        function = unreal.EditorAssetLibrary.load_asset(path)
        if function is None:
            print("MHPKG_MATERIAL_SKIP_FUNCTION", name, path)
            continue
        expressions = list(MEL.get_material_function_expressions(function))
        functions[name] = {
            "object_path": str(function.get_path_name()),
            "expression_count": len(expressions),
            "expressions": _graph(function, expressions, True),
        }
        print("MHPKG_MATERIAL_FUNCTION", name, len(expressions))

    array_path = root + "/Skin/Textures/Skin_Animated/T_head_wm_msk_Array"
    array = unreal.EditorAssetLibrary.load_asset(array_path)
    array_record = None
    if array is not None:
        try:
            source_textures = list(array.get_editor_property("source_textures"))
        except Exception as exc:
            source_textures = []
            array_record = {"error": str(exc)}
        if array_record is None:
            array_record = {
                "object_path": str(array.get_path_name()),
                "class": str(array.get_class().get_name()),
                "source_texture_count": len(source_textures),
                "source_textures": [
                    str(texture.get_path_name()) if texture else None
                    for texture in source_textures
                ],
                "srgb": bool(array.get_editor_property("srgb")),
                "compression_settings": _enum_label(
                    array.get_editor_property("compression_settings")
                ),
                "address_x": _enum_label(array.get_editor_property("address_x")),
                "address_y": _enum_label(array.get_editor_property("address_y")),
                "address_z": _enum_label(array.get_editor_property("address_z")),
            }

    snapshots = {
        "M_skin_unified_baked": _parameter_snapshot(material),
        "MI_Head_Baked_LOD0": _parameter_snapshot(head),
        "MI_Body_Baked": _parameter_snapshot(body),
    }
    snapshots["MI_Head_Baked_LOD0"]["differs_from_parent"] = _diff_from_parent(
        snapshots["MI_Head_Baked_LOD0"], snapshots["M_skin_unified_baked"]
    )
    snapshots["MI_Body_Baked"]["differs_from_parent"] = _diff_from_parent(
        snapshots["MI_Body_Baked"], snapshots["MI_Head_Baked_LOD0"]
    )

    character = unreal.EditorAssetLibrary.load_asset(character_path)
    look_overrides = (
        _texture_material_overrides(character)
        if character is not None
        else {"error": "could not load character %r" % character_path}
    )
    runtime_skin = _runtime_skin_material_contract()
    print(
        "MHPKG_MATERIAL_RUNTIME runtime_assets=%d ui_graph_exprs=%s"
        % (
            len(runtime_skin.get("assets", {})),
            (
                runtime_skin["ui_material_graph"]["expression_count"]
                if runtime_skin.get("ui_material_graph")
                else None
            ),
        )
    )

    document = {
        "schema": SCHEMA,
        "engine_version": str(unreal.SystemLibrary.get_engine_version()),
        "sources": {
            "material": str(material.get_path_name()),
            "head_instance": str(head.get_path_name()),
            "body_instance": str(body.get_path_name()),
            "texture_array": str(array.get_path_name()) if array is not None else None,
            "character": str(character.get_path_name()) if character is not None else character_path,
        },
        "material_graph": graph,
        "material_functions": functions,
        "material_instances": snapshots,
        "texture_array": array_record,
        "character_look_overrides": look_overrides,
        "runtime_skin_materials": runtime_skin,
        "runtime_source_evidence": {
            "ue_engine_source_root": UE_ENGINE_SOURCE_ROOT,
            "entries": RUNTIME_SOURCE_EVIDENCE,
        },
    }
    _write_atomic(output_path, document)
    print(
        "MHPKG_MATERIAL_OK output=%s material_exprs=%d functions=%d array_slices=%s"
        % (
            output_path,
            len(material_exprs),
            len(functions),
            array_record["source_texture_count"] if array_record else None,
        )
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print("MHPKG_MATERIAL_ERROR %s: %s" % (type(exc).__name__, exc), file=sys.stderr)
        raise
