// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Typed import of the authored reference-character look settings.
//!
//! [`MhpkgLookSpec`] mirrors the JSON written by
//! `scripts/ue_persona_mhpkg_probe.py`. The probe reads the properties through
//! the commercial host's Python reflection API (`get_editor_property`) from a
//! loaded character asset; it does not scrape log text or parse the binary
//! package. This module only depends on `serde`/`serde_json` and does not need
//! the commercial host at runtime.
//!
//! UE enum labels are intentionally kept as strings. They are the enum
//! spellings observed through reflection (`Res4k`, `Iris006`, `Type2`, ...),
//! not a closed Rust enum, so a newly authored enumeration value still yields
//! a readable, round-trippable spec.
//!
//! # Conversion to [`SkinComplexionParams`]
//!
//! Persona's [`SkinComplexionParams`] is a compact, whole-skin shading block
//! rather than a full reference-character material description. Only
//! `skin_settings.freckles.density` has an exact counterpart
//! (`freckle_density`). Everything else keeps the [`SkinComplexionParams`]
//! default and the authored values stay available through [`MhpkgLookSpec`].
//! Deliberately unmapped:
//!
//! * `melanin`, `hemoglobin_flush`, `scatter_radius_mm`, `oil_sheen`,
//!   `sweat_amount`, `ior` and `separable_sss_weights`: the character payload
//!   does not author these scalars. Its skin colour comes from the texture
//!   sets and its per-region redness from `accents`.
//! * `skin.roughness`: this is a PBR roughness multiplier, not Persona's
//!   `oil_sheen` (a sebum intensity) or `pore_scale` (micro-pore detail
//!   scale), so neither is fabricated from it.
//! * palm lightness/tint/cavity darkness and fingernail/toenail values:
//!   Persona's `SkinComplexionParams` has no hand/foot regional inputs.
//! * freckle `strength`, `saturation`, `tone_shift` and `mask`, plus the
//!   eight per-region accent triples: no counterpart in
//!   `SkinComplexionParams`.
//! * eye, makeup, teeth, viewport and assembly settings: outside the scope of
//!   `SkinComplexionParams`.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::skin_optics::SkinComplexionParams;

/// Schema identifier written by `scripts/ue_persona_mhpkg_probe.py`.
pub const MHPKG_LOOK_SCHEMA: &str = "foreplay.mhpkg-look/1";

/// Errors raised while importing look-settings JSON.
#[derive(Debug, Error)]
pub enum MhpkgLookError {
    /// The JSON is not a valid [`MhpkgLookSpec`].
    #[error("invalid reference-character look-settings JSON: {0}")]
    Json(#[from] serde_json::Error),
    /// The JSON has a schema tag this build does not understand.
    #[error("unsupported reference-character look schema {found:?}; expected {expected:?}")]
    UnsupportedSchema {
        /// Value found in the payload.
        found: String,
        /// Identifier understood by this module.
        expected: &'static str,
    },
}

/// A linear RGBA colour as exposed by the commercial host's `FLinearColor` reflection.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RgbaColor {
    /// Red channel.
    pub r: f32,
    /// Green channel.
    pub g: f32,
    /// Blue channel.
    pub b: f32,
    /// Alpha channel.
    pub a: f32,
}

/// Commercial host `FDirectoryPath` wrapper used by assembly settings.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DirectoryPath {
    /// Commercial host content directory path.
    pub path: String,
}

/// `FMetaHumanCharacterTextureInfo` recorded for each high-resolution texture.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct TextureInfo {
    /// Image width in pixels (`SizeX`).
    pub size_x: i32,
    /// Image height in pixels (`SizeY`).
    pub size_y: i32,
    /// Number of array slices (`NumSlices`).
    pub num_slices: i32,
    /// `ERawImageFormat` numeric format tag.
    pub format: i32,
    /// `EGammaSpace` numeric tag.
    pub gamma_space: i32,
}

/// Identity of the loaded `MetaHumanCharacter` asset.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LookAsset {
    /// `UObject::GetName()` (for MC Tina: `MC_Tina`).
    pub name: String,
    /// Native class name (for MC Tina: `MetaHumanCharacter`).
    pub class: String,
    /// Fully qualified class path.
    pub class_path: String,
    /// `UObject::GetPathName()` for the loaded object.
    pub object_path: String,
    /// Asset path passed to `EditorAssetLibrary.load_asset`.
    pub loaded_asset_path: String,
    /// Commercial host version string reported while probing, when recorded.
    #[serde(default)]
    pub engine_version: Option<String>,
}

/// Authored skin settings (`FMetaHumanCharacterSkinSettings`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SkinSettings {
    /// Core skin properties (`skin`).
    pub skin: SkinProperties,
    /// Freckle appearance (`freckles`).
    pub freckles: FrecklesProperties,
    /// Per-region redness/saturation/lightness triples (`accents`).
    pub accents: SkinAccentRegions,
    /// Requested source texture resolutions (`desired_texture_sources_resolutions`).
    pub desired_texture_sources_resolutions: DesiredTextureSourceResolutions,
    /// Explicit texture and material override state (`texture_material_overrides`).
    pub texture_material_overrides: TextureMaterialOverrides,
}

/// `FMetaHumanCharacterSkinProperties`; includes palm and nail values.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SkinProperties {
    /// Skin albedo U coordinate.
    pub u: f32,
    /// Skin albedo V coordinate.
    pub v: f32,
    /// Whether to show the top underwear texture.
    pub show_top_underwear: bool,
    /// Body texture set index.
    pub body_texture_index: i32,
    /// Face texture set index.
    pub face_texture_index: i32,
    /// Authored roughness multiplier (not a direct Persona roughness field).
    pub roughness: f32,
    /// Palm lightness.
    pub palm_lightness: f32,
    /// Palm tint.
    pub palm_tint: f32,
    /// Palm cavity darkening.
    pub palm_cavity_darkness: f32,
    /// Fingernail tint colour.
    pub fingernail_tint_color: RgbaColor,
    /// Fingernail tint intensity.
    pub fingernail_tint_intensity: f32,
    /// Fingernail metallic response.
    pub fingernail_metallic: f32,
    /// Fingernail roughness.
    pub fingernail_roughness: f32,
    /// Toenail tint colour.
    pub toenail_tint_color: RgbaColor,
    /// Toenail tint intensity.
    pub toenail_tint_intensity: f32,
    /// Toenail metallic response.
    pub toenail_metallic: f32,
    /// Toenail roughness.
    pub toenail_roughness: f32,
}

/// `FMetaHumanCharacterFrecklesProperties`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FrecklesProperties {
    /// Freckle coverage density.
    pub density: f32,
    /// Freckle contrast/strength.
    pub strength: f32,
    /// Freckle saturation.
    pub saturation: f32,
    /// Freckle tone shift.
    pub tone_shift: f32,
    /// Freckle mask label (`None`, `Type1`, ...).
    pub mask: String,
}

/// One `FMetaHumanCharacterAccentRegionProperties` triple.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SkinAccent {
    /// Regional redness amount.
    pub redness: f32,
    /// Regional saturation.
    pub saturation: f32,
    /// Regional lightness.
    pub lightness: f32,
}

/// The eight regions of `FMetaHumanCharacterAccentRegions`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SkinAccentRegions {
    /// Scalp accent.
    pub scalp: SkinAccent,
    /// Forehead accent.
    pub forehead: SkinAccent,
    /// Nose accent.
    pub nose: SkinAccent,
    /// Under-eye accent.
    pub under_eye: SkinAccent,
    /// Cheek accent.
    pub cheeks: SkinAccent,
    /// Lip accent.
    pub lips: SkinAccent,
    /// Chin accent.
    pub chin: SkinAccent,
    /// Ear accent.
    pub ears: SkinAccent,
}

/// `FMetaHumanCharacterTextureSourceResolutions` (one resolution request per channel).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DesiredTextureSourceResolutions {
    /// Requested face albedo resolution.
    pub face_albedo: String,
    /// Requested face normal resolution.
    pub face_normal: String,
    /// Requested face cavity resolution.
    pub face_cavity: String,
    /// Requested animated face-map resolution.
    pub face_animated_maps: String,
    /// Requested body albedo resolution.
    pub body_albedo: String,
    /// Requested body normal resolution.
    pub body_normal: String,
    /// Requested body cavity resolution.
    pub body_cavity: String,
    /// Requested body mask resolution.
    pub body_masks: String,
}

/// Texture and material override switches (`FMetaHumanCharacterTextureMaterialOverrides`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TextureMaterialOverrides {
    /// Enable explicit texture overrides.
    pub enable_texture_overrides: bool,
    /// Face/body explicit texture overrides keyed by texture-slot label.
    pub texture_overrides: SkinTextureSoftSet,
    /// Enable material overrides.
    pub enable_material_overrides: bool,
    /// Material override paths. Meshes are keyed by slot label.
    pub material_overrides: MaterialOverrideSet,
    /// Inherit authored UI parameters and source textures on override materials.
    pub inherit_ui_params_and_src_textures: bool,
}

/// `FMetaHumanCharacterSkinTextureSoftSet`: explicit face and body texture paths.
///
/// The authored struct is a `TMap<FName, TSoftObjectPtr<...>>`: a slot label can
/// be present while its soft-object path is unset. UE Python reflection reports
/// that as JSON `null`, so the value is `Option<String>` and an unset entry is
/// retained as `None` instead of being dropped or treated as an empty path
/// (observed on the Halloween probe's `Basecolor`/`Basecolor_Animated_CM1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SkinTextureSoftSet {
    /// Face texture overrides keyed by `EFaceTextureType` label.
    pub face: BTreeMap<String, Option<String>>,
    /// Body texture overrides keyed by `EBodyTextureType` label.
    pub body: BTreeMap<String, Option<String>>,
}

/// `FMetaHumanCharacterMaterialOverrideSet`.
///
/// Like the texture soft set these are soft-object-path maps, so an authored
/// slot label with no path is represented as `None`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MaterialOverrideSet {
    /// Skin material slots keyed by slot label.
    pub skin: BTreeMap<String, Option<String>>,
    /// Teeth and eye material slots keyed by slot label.
    pub teeth_and_eyes: BTreeMap<String, Option<String>>,
    /// Optional body material path.
    pub body: Option<String>,
}

/// Authored eye settings (`FMetaHumanCharacterEyesSettings`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EyesSettings {
    /// Left eye settings.
    pub eye_left: EyeProperties,
    /// Right eye settings.
    pub eye_right: EyeProperties,
}

/// `FMetaHumanCharacterEyeProperties`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EyeProperties {
    /// Iris properties.
    pub iris: EyeIrisProperties,
    /// Pupil properties.
    pub pupil: EyePupilProperties,
    /// Cornea properties.
    pub cornea: EyeCorneaProperties,
    /// Sclera properties.
    pub sclera: EyeScleraProperties,
}

/// `FMetaHumanCharacterEyeIrisProperties`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EyeIrisProperties {
    /// Iris pattern label (`Iris006`, ...).
    pub pattern: String,
    /// Iris rotation.
    pub rotation: f32,
    /// Primary colour hue.
    pub primary_color_u: f32,
    /// Primary colour value.
    pub primary_color_v: f32,
    /// Secondary colour hue.
    pub secondary_color_u: f32,
    /// Secondary colour value.
    pub secondary_color_v: f32,
    /// Colour blend amount.
    pub color_blend: f32,
    /// Colour blend softness.
    pub color_blend_softness: f32,
    /// Blend method label (`Radial`, `Structural`).
    pub blend_method: String,
    /// Shadow detail amount.
    pub shadow_details: f32,
    /// Limbal ring size.
    pub limbal_ring_size: f32,
    /// Limbal ring softness.
    pub limbal_ring_softness: f32,
    /// Limbal ring multiply colour.
    pub limbal_ring_color: RgbaColor,
    /// Global iris saturation.
    pub global_saturation: f32,
    /// Global iris tint.
    pub global_tint: RgbaColor,
}

/// `FMetaHumanCharacterEyePupilProperties`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct EyePupilProperties {
    /// Pupil dilation.
    pub dilation: f32,
    /// Pupil edge feather.
    pub feather: f32,
}

/// `FMetaHumanCharacterEyeCorneaProperties`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EyeCorneaProperties {
    /// Cornea size.
    pub size: f32,
    /// Limbus softness.
    pub limbus_softness: f32,
    /// Limbus colour.
    pub limbus_color: RgbaColor,
}

/// `FMetaHumanCharacterEyeScleraProperties`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EyeScleraProperties {
    /// Sclera rotation.
    pub rotation: f32,
    /// Whether the authored custom tint is used.
    pub use_custom_tint: bool,
    /// Custom sclera tint.
    pub tint: RgbaColor,
    /// Transmission spread.
    pub transmission_spread: f32,
    /// Transmission colour.
    pub transmission_color: RgbaColor,
    /// Vascularity intensity.
    pub vascularity_intensity: f32,
    /// Vascularity coverage.
    pub vascularity_coverage: f32,
}

/// Authored makeup settings (`FMetaHumanCharacterMakeupSettings`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MakeupSettings {
    /// Foundation makeup.
    pub foundation: FoundationMakeup,
    /// Eye makeup.
    pub eyes: EyeMakeup,
    /// Blush makeup.
    pub blush: BlushMakeup,
    /// Lip makeup.
    pub lips: LipsMakeup,
}

/// `FMetaHumanCharacterFoundationMakeupProperties`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FoundationMakeup {
    /// Whether foundation is applied.
    pub apply_foundation: bool,
    /// Selected foundation preset index.
    pub preset_index: i32,
    /// Foundation colour.
    pub color: RgbaColor,
    /// Foundation intensity.
    pub intensity: f32,
    /// Foundation roughness.
    pub roughness: f32,
    /// Concealer amount.
    pub concealer: f32,
}

/// `FMetaHumanCharacterEyeMakeupProperties`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EyeMakeup {
    /// Eye makeup type label (`ThinLiner`, `None`, ...).
    #[serde(rename = "type")]
    pub r#type: String,
    /// Primary eye makeup colour.
    pub primary_color: RgbaColor,
    /// Secondary eye makeup colour.
    pub secondary_color: RgbaColor,
    /// Eye makeup roughness.
    pub roughness: f32,
    /// Eye makeup opacity.
    pub opacity: f32,
    /// Eye makeup metalness.
    pub metalness: f32,
}

/// `FMetaHumanCharacterBlushMakeupProperties`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BlushMakeup {
    /// Blush type label.
    #[serde(rename = "type")]
    pub r#type: String,
    /// Blush colour.
    pub color: RgbaColor,
    /// Blush intensity.
    pub intensity: f32,
    /// Blush roughness.
    pub roughness: f32,
}

/// `FMetaHumanCharacterLipsMakeupProperties`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LipsMakeup {
    /// Lip makeup type label.
    #[serde(rename = "type")]
    pub r#type: String,
    /// Lip colour.
    pub color: RgbaColor,
    /// Lip roughness.
    pub roughness: f32,
    /// Lip opacity.
    pub opacity: f32,
    /// Lip metalness.
    pub metalness: f32,
}

/// Authored head-model settings (`FMetaHumanCharacterHeadModelSettings`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HeadModelSettings {
    /// Eyelash groom appearance.
    pub eyelashes: EyelashesProperties,
    /// Teeth shaping and colours.
    pub teeth: TeethProperties,
}

/// `FMetaHumanCharacterEyelashesProperties` (the field is named `eyelashes` here).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EyelashesProperties {
    /// Eyelash type label (`LongCurl`, ...).
    #[serde(rename = "type")]
    pub r#type: String,
    /// Dye colour.
    pub dye_color: RgbaColor,
    /// Melanin amount.
    pub melanin: f32,
    /// Redness amount.
    pub redness: f32,
    /// Roughness.
    pub roughness: f32,
    /// Salt-and-pepper amount.
    pub salt_and_pepper: f32,
    /// Lightness.
    pub lightness: f32,
    /// Whether authored grooms are enabled.
    pub enable_grooms: bool,
}

/// `FMetaHumanCharacterTeethProperties`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TeethProperties {
    /// Tooth length shaping value.
    pub tooth_length: f32,
    /// Tooth spacing shaping value.
    pub tooth_spacing: f32,
    /// Upper teeth shift.
    pub upper_shift: f32,
    /// Lower teeth shift.
    pub lower_shift: f32,
    /// Overbite amount.
    pub overbite: f32,
    /// Overjet amount.
    pub overjet: f32,
    /// Worn-down amount.
    pub worn_down: f32,
    /// Polycanine amount.
    pub polycanine: f32,
    /// Receding gums amount.
    pub receding_gums: f32,
    /// Narrowness amount.
    pub narrowness: f32,
    /// Variation amount.
    pub variation: f32,
    /// Jaw-open amount.
    pub jaw_open: f32,
    /// Teeth colour.
    pub teeth_color: RgbaColor,
    /// Gum colour.
    pub gum_color: RgbaColor,
    /// Plaque colour.
    pub plaque_color: RgbaColor,
    /// Plaque amount.
    pub plaque_amount: f32,
}

/// `FMetaHumanCharacterFaceEvaluationSettings`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct FaceEvaluationSettings {
    /// Global face delta.
    pub global_delta: f32,
    /// High-frequency texture-position delta.
    pub high_frequency_delta: f32,
    /// Head scale.
    pub head_scale: f32,
}

/// `FMetaHumanCharacterViewportSettings` as exposed by Python reflection.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ViewportSettings {
    /// Lighting environment label (`Studio`, ...).
    pub character_environment: String,
    /// Optional custom lighting world path.
    pub custom_lighting_environment: Option<String>,
    /// Custom lighting environment key.
    pub custom_lighting_environment_key: String,
    /// Viewport background colour.
    pub background_color: RgbaColor,
    /// Lighting rotation in degrees.
    pub light_rotation: f32,
    /// Level-of-detail label (`LOD0`, ...).
    pub level_of_detail: String,
    /// Camera frame label (`Face`, ...).
    pub camera_frame: String,
    /// Whether camera speed scales with distance.
    pub use_distance_scaled_camera_speed: bool,
    /// Rendering quality profile index.
    pub rendering_quality_profile_index: i32,
    /// Whether hair cards are always used.
    pub always_use_hair_cards: bool,
    /// Whether viewport overlays are shown.
    pub show_viewport_overlays: bool,
    /// Show face bone overlay.
    pub show_face_bones: bool,
    /// Show body bone overlay.
    pub show_body_bones: bool,
    /// Show face normals.
    pub show_face_normals: bool,
    /// Show body normals.
    pub show_body_normals: bool,
    /// Show face tangents.
    pub show_face_tangents: bool,
    /// Show body tangents.
    pub show_body_tangents: bool,
    /// Show face binormals.
    pub show_face_binormals: bool,
    /// Show body binormals.
    pub show_body_binormals: bool,
    /// Face bone overlay marker size.
    pub face_bone_size: f32,
    /// Body bone overlay marker size.
    pub body_bone_size: f32,
}

/// `FMetaHumanCharacterAssemblySettings`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AssemblySettings {
    /// Pipeline type label (`Cinematic`, ...).
    pub pipeline_type: String,
    /// Pipeline quality label (`High`, ...).
    pub pipeline_quality: String,
    /// Root output directory.
    pub root_directory: DirectoryPath,
    /// Common output directory.
    pub common_directory: DirectoryPath,
    /// Animation system name.
    pub animation_system_name: String,
    /// Character name override.
    pub name_override: String,
    /// Archive name.
    pub archive_name: String,
    /// Output folder.
    pub output_folder: DirectoryPath,
    /// Whether to bake makeup during assembly.
    pub bake_makeup: bool,
    /// Whether to export a zip file.
    pub export_zip_file: bool,
}

/// Identity and object path of a referenced host object.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LookObjectIdentity {
    /// `UObject::GetName()`.
    pub name: String,
    /// Native class name.
    pub class: String,
    /// Fully qualified native class path.
    pub class_path: String,
    /// `UObject::GetPathName()` for the object.
    pub object_path: String,
}

/// Reflected state of an `EditorOnlyAssetReference` or an equivalent soft reference.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AssetReference {
    /// Whether the reflected reference is null.
    pub is_null: bool,
    /// Asset name from `EditorOnlyAssetReference.get_asset_name`, when non-null.
    pub asset_name: Option<String>,
    /// Soft object path string, when non-null.
    pub path: Option<String>,
}

/// One `FMetaHumanPaletteItemKey` from the InternalCollection.
///
/// A null key (observed for the nine unresolved binding items) has
/// `is_null == true`, no `reference_path` and no `reference_asset_name`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PaletteItemKey {
    /// Variation name (usually the string `None`).
    pub variation: String,
    /// Whether the key points at an external wardrobe-item asset.
    pub references_external_wardrobe_item: bool,
    /// Whether the key's principal/wardrobe reference is null.
    pub is_null: bool,
    /// Soft object path of the principal asset or external wardrobe item.
    pub reference_path: Option<String>,
    /// Asset name of the principal asset or external wardrobe item.
    pub reference_asset_name: Option<String>,
}

/// One `FMetaHumanCharacterPaletteItem` from `collection.get_items()`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CollectionItem {
    /// Position in the collection's `Items` array.
    pub index: u32,
    /// Target slot name.
    pub slot_name: String,
    /// Item variation name.
    pub variation: String,
    /// Friendly display name.
    pub display_name: String,
    /// Wardrobe-item object path, or `None` when the hard reference is unresolved.
    pub wardrobe_item: Option<String>,
    /// Principal asset of the resolved wardrobe item, when the wardrobe item exists.
    pub principal_asset: Option<AssetReference>,
    /// Whether `wardrobe_item` was null in the live object (unresolved reference).
    pub unresolved: bool,
}

/// One slot selection from the default instance's `get_slot_selections()`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SlotSelection {
    /// Slot selected by this entry.
    pub slot_name: String,
    /// The selected item key.
    pub selected_item: PaletteItemKey,
    /// Slot name resolved through the collection for a non-null key.
    #[serde(default)]
    pub resolved_slot_name: Option<String>,
    /// Display name resolved through the collection for a non-null key.
    #[serde(default)]
    pub resolved_display_name: Option<String>,
}

/// The collection's default `MetaHumanInstance` and its current selections.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DefaultInstanceReport {
    /// `UObject::GetName()`.
    pub name: String,
    /// Native class name.
    pub class: String,
    /// Fully qualified native class path.
    pub class_path: String,
    /// `UObject::GetPathName()` for the instance.
    pub object_path: String,
    /// Current `is_assembled` state.
    pub is_assembled: bool,
    /// Live post-load slot selections (in `get_slot_selections()` order).
    #[serde(default)]
    pub slot_selections: Vec<SlotSelection>,
    /// Slot names with no selection after UE's post-load missing-item cleanup.
    #[serde(default)]
    pub unselected_slot_names: Vec<String>,
}

/// A missing slot-selection warning copied from the optional editor log.
///
/// UE's `MetaHumanInstance::PostLoad` removes selections whose item is no
/// longer in the collection before Python can observe the instance. These
/// entries are therefore **log-derived**, not reflection data: `source` is
/// `editor_log` and `message` is the warning text. They are never presented as
/// live slot selections.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LogDerivedMissingItemSelection {
    /// Evidence origin; always `editor_log` for this structure.
    pub source: String,
    /// Item asset name extracted from the missing item's asset path.
    pub item_name: String,
    /// Full object path of the missing wardrobe item asset.
    pub asset_path: String,
    /// Variation name parsed from `Variation="..."`.
    pub variation: String,
    /// Instance path named in the warning.
    pub instance_path: String,
    /// Collection path named in the warning.
    pub collection_path: String,
    /// Verbatim warning text (without the log timestamp prefix).
    pub message: String,
}

/// Python-reflected state of `MetaHumanCharacter.internal_collection`.
///
/// Everything here was read live from the loaded collection and default
/// instance except `log_derived_missing_item_selections`, whose entries carry
/// `source == "editor_log"`. The optional block is serde-defaulted so JSON
/// written before collection support was added still parses.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InternalCollectionSpec {
    /// `UObject::GetName()` (usually `InternalCollection`).
    pub name: String,
    /// Native class name (`MetaHumanCollection`).
    pub class: String,
    /// Fully qualified native class path.
    pub class_path: String,
    /// `UObject::GetPathName()` for the collection subobject.
    pub object_path: String,
    /// `collection.is_built()`.
    pub is_built: bool,
    /// Reflected build-quality enum label (for MC Tina: `Production`).
    pub quality: String,
    /// Collection pipeline object, when present.
    #[serde(default)]
    pub pipeline: Option<LookObjectIdentity>,
    /// Collection pipeline specification object, when present.
    #[serde(default)]
    pub pipeline_specification: Option<LookObjectIdentity>,
    /// `collection.get_slot_names()` in authored order.
    #[serde(default)]
    pub slot_names: Vec<String>,
    /// `collection.get_all_item_keys()` in returned order. Nine keys on MC Tina
    /// are null because their wardrobe-item references did not resolve.
    #[serde(default)]
    pub all_item_keys: Vec<PaletteItemKey>,
    /// `collection.get_items()` in authored order.
    #[serde(default)]
    pub items: Vec<CollectionItem>,
    /// `collection.get_item_keys_for_slot(slot)` for every slot name.
    #[serde(default)]
    pub available_item_keys_by_slot: BTreeMap<String, Vec<PaletteItemKey>>,
    /// `instance.get_allowed_item_keys_for_slot(slot)` for every slot name on
    /// the default instance. On MC Tina this was empty for every slot.
    #[serde(default)]
    pub allowed_item_keys_by_slot: BTreeMap<String, Vec<PaletteItemKey>>,
    /// Default instance state after UE's post-load validation.
    #[serde(default)]
    pub default_instance: Option<DefaultInstanceReport>,
    /// Missing slot-selection warnings copied from `MHPKG_LOOK_EDITOR_LOG`.
    #[serde(default)]
    pub log_derived_missing_item_selections: Vec<LogDerivedMissingItemSelection>,
}

/// Results of explicit `head` / `body` / `face` object-property lookups.
///
/// UE 5.9's Python reflection exposes no such object references on
/// `MetaHumanCharacter`; their failed lookups are retained in `lookup_errors`
/// rather than silently dropped.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DirectObjectReferences {
    /// Direct head object path, if that property can ever be read.
    #[serde(default)]
    pub head: Option<String>,
    /// Direct body object path, if that property can ever be read.
    #[serde(default)]
    pub body: Option<String>,
    /// Direct face object path, if that property can ever be read.
    #[serde(default)]
    pub face: Option<String>,
    /// Reflected lookup error text for unavailable properties.
    #[serde(default)]
    pub lookup_errors: BTreeMap<String, String>,
}

/// Typed view of the look-settings JSON extracted from a `MetaHumanCharacter`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MhpkgLookSpec {
    /// Schema identifier; must equal [`MHPKG_LOOK_SCHEMA`].
    pub schema: String,
    /// The asset the values came from.
    pub asset: LookAsset,
    /// Skin preview material enum label (`Editable`, ...).
    pub preview_material_type: String,
    /// Whether the body type is fixed.
    pub fixed_body_type: bool,
    /// Whether high-resolution reference textures are present.
    pub has_high_resolution_textures: bool,
    /// Authored skin settings.
    pub skin_settings: SkinSettings,
    /// Authored eye settings.
    pub eyes_settings: EyesSettings,
    /// Authored makeup settings.
    pub makeup_settings: MakeupSettings,
    /// Authored head-model settings.
    pub head_model_settings: HeadModelSettings,
    /// Face evaluation deltas.
    pub face_evaluation_settings: FaceEvaluationSettings,
    /// Editor viewport state.
    pub viewport_settings: ViewportSettings,
    /// Assembly output settings.
    pub assembly_settings: AssemblySettings,
    /// Live identity/slot data from `MetaHumanCharacter.internal_collection`,
    /// including the default instance's post-load selections and optional
    /// explicitly log-derived missing-selection evidence. Defaults to `None`
    /// so pre-collection probe JSON still parses.
    #[serde(default)]
    pub internal_collection: Option<InternalCollectionSpec>,
    /// Explicit head/body/face object lookups. Defaults to `None` for older
    /// probe JSON; on UE 5.9 the names exist only as recorded lookup errors.
    #[serde(default)]
    pub direct_object_references: Option<DirectObjectReferences>,
    /// Metadata for the embedded high-resolution body textures, keyed by
    /// `EBodyTextureType` label.
    #[serde(default)]
    pub high_res_body_textures_info: BTreeMap<String, TextureInfo>,
    /// Metadata for the embedded synthesized face textures, keyed by
    /// `EFaceTextureType` label.
    #[serde(default)]
    pub synthesized_face_textures_info: BTreeMap<String, TextureInfo>,
    /// Transient body texture paths (empty in the authored on-disk payload).
    #[serde(default)]
    pub body_textures: BTreeMap<String, String>,
    /// Transient synthesized face texture paths (empty in the authored
    /// on-disk payload).
    #[serde(default)]
    pub synthesized_face_textures: BTreeMap<String, String>,
}

/// Which authored look settings the current Persona pipeline consumes and
/// which are retained typed but remain unsupported.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LookImportReport {
    /// Setting paths actively mapped by [`MhpkgLookSpec::to_skin_complexion_params`].
    pub active_fields: Vec<String>,
    /// Authored setting groups retained on the typed spec but not consumed by
    /// the current Persona skin/eye material path.
    pub unsupported_fields: Vec<String>,
}

impl MhpkgLookSpec {
    /// Parses the probe's JSON and checks its schema identifier.
    ///
    /// Missing required fields and wrong JSON types are reported as
    /// [`MhpkgLookError::Json`]; a different schema tag is reported as
    /// [`MhpkgLookError::UnsupportedSchema`].
    pub fn from_json_str(json: &str) -> Result<Self, MhpkgLookError> {
        let spec: Self = serde_json::from_str(json)?;
        if spec.schema != MHPKG_LOOK_SCHEMA {
            return Err(MhpkgLookError::UnsupportedSchema {
                found: spec.schema,
                expected: MHPKG_LOOK_SCHEMA,
            });
        }
        Ok(spec)
    }

    /// Converts the authored values that have a meaningful Persona counterpart
    /// into [`SkinComplexionParams`].
    ///
    /// **Compatibility-only shortcut (not the G4-1 production path).** Use
    /// [`Self::to_runtime_look`] →
    /// [`crate::runtime_look::RuntimeLookDocument`] for the typed
    /// layer/value/mask/texture-role document.
    ///
    /// Only `skin_settings.freckles.density` maps exactly: it becomes
    /// `freckle_density`, clamped to the documented `[0, 1]` range. All other
    /// fields keep [`SkinComplexionParams::default`] values. See the module
    /// documentation for why skin roughness, accents, palm values and the
    /// remaining complexion fields are not invented from data the payload
    /// does not author.
    pub fn to_skin_complexion_params(&self) -> SkinComplexionParams {
        SkinComplexionParams {
            freckle_density: self.skin_settings.freckles.density.clamp(0.0, 1.0),
            ..SkinComplexionParams::default()
        }
    }

    /// Reports which authored settings are active and which remain
    /// unsupported. Only `skin_settings.freckles.density` is currently
    /// consumed (by [`Self::to_skin_complexion_params`]); every other setting
    /// group below is preserved typed but has no active consumer.
    #[must_use]
    pub fn import_report(&self) -> LookImportReport {
        LookImportReport {
            active_fields: vec!["skin_settings.freckles.density".to_string()],
            unsupported_fields: [
                "skin_settings.skin",
                "skin_settings.freckles.strength",
                "skin_settings.freckles.saturation",
                "skin_settings.freckles.tone_shift",
                "skin_settings.freckles.mask",
                "skin_settings.accents",
                "skin_settings.desired_texture_sources_resolutions",
                "skin_settings.texture_material_overrides",
                "eyes_settings",
                "makeup_settings",
                "head_model_settings",
                "face_evaluation_settings",
                "viewport_settings",
                "assembly_settings",
                "internal_collection",
                "direct_object_references",
                "high_res_body_textures_info",
                "synthesized_face_textures_info",
                "body_textures",
                "synthesized_face_textures",
            ]
            .into_iter()
            .map(str::to_string)
            .collect(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Minimal but complete payload covering every required look section.
    /// Values are intentionally distinct from the MC Tina asset so the tests
    /// cannot pass by reading the ignored real probe output.
    const FIXTURE: &str = r#"{
      "schema": "foreplay.mhpkg-look/1",
      "asset": {
        "name": "FixtureCharacter",
        "class": "MetaHumanCharacter",
        "class_path": "/Script/MetaHumanCharacter.MetaHumanCharacter",
        "object_path": "/Game/Fixture/FixtureCharacter.FixtureCharacter",
        "loaded_asset_path": "/Game/Fixture/FixtureCharacter",
        "engine_version": "5.9.0-test"
      },
      "preview_material_type": "Editable",
      "fixed_body_type": false,
      "has_high_resolution_textures": true,
      "skin_settings": {
        "skin": {
          "u": 0.25, "v": 0.75, "show_top_underwear": false,
          "body_texture_index": 2, "face_texture_index": 1, "roughness": 0.5,
          "palm_lightness": 0.4, "palm_tint": 0.3, "palm_cavity_darkness": 0.2,
          "fingernail_tint_color": {"r": 0.1, "g": 0.2, "b": 0.3, "a": 1.0},
          "fingernail_tint_intensity": 0.1, "fingernail_metallic": 0.2, "fingernail_roughness": 0.3,
          "toenail_tint_color": {"r": 0.2, "g": 0.3, "b": 0.4, "a": 1.0},
          "toenail_tint_intensity": 0.4, "toenail_metallic": 0.5, "toenail_roughness": 0.6
        },
        "freckles": {"density": 0.35, "strength": 0.4, "saturation": 0.5, "tone_shift": 0.6, "mask": "Type1"},
        "accents": {
          "scalp": {"redness": 0.10, "saturation": 0.20, "lightness": 0.30},
          "forehead": {"redness": 0.11, "saturation": 0.21, "lightness": 0.31},
          "nose": {"redness": 0.12, "saturation": 0.22, "lightness": 0.32},
          "under_eye": {"redness": 0.13, "saturation": 0.23, "lightness": 0.33},
          "cheeks": {"redness": 0.14, "saturation": 0.24, "lightness": 0.34},
          "lips": {"redness": 0.15, "saturation": 0.25, "lightness": 0.35},
          "chin": {"redness": 0.16, "saturation": 0.26, "lightness": 0.36},
          "ears": {"redness": 0.17, "saturation": 0.27, "lightness": 0.37}
        },
        "desired_texture_sources_resolutions": {
          "face_albedo": "Res2k", "face_normal": "Res2k", "face_cavity": "Res2k", "face_animated_maps": "Res2k",
          "body_albedo": "Res4k", "body_normal": "Res4k", "body_cavity": "Res4k", "body_masks": "Res4k"
        },
        "texture_material_overrides": {
          "enable_texture_overrides": true,
          "texture_overrides": {
            "face": {"Basecolor": "/Game/Fixture/Head"},
            "body": {"Body_Basecolor": "/Game/Fixture/Body"}
          },
          "enable_material_overrides": false,
          "material_overrides": {"skin": {}, "teeth_and_eyes": {}, "body": null},
          "inherit_ui_params_and_src_textures": false
        }
      },
      "eyes_settings": {
        "eye_left": {
          "iris": {
            "pattern": "Iris004", "rotation": 0.1, "primary_color_u": 0.2, "primary_color_v": 0.3,
            "secondary_color_u": 0.4, "secondary_color_v": 0.5, "color_blend": 0.6,
            "color_blend_softness": 0.7, "blend_method": "Radial", "shadow_details": 0.8,
            "limbal_ring_size": 0.7, "limbal_ring_softness": 0.09,
            "limbal_ring_color": {"r": 0.1, "g": 0.1, "b": 0.1, "a": 1.0},
            "global_saturation": 2.0, "global_tint": {"r": 1.0, "g": 0.9, "b": 0.8, "a": 1.0}
          },
          "pupil": {"dilation": 0.9, "feather": 0.5},
          "cornea": {"size": 0.17, "limbus_softness": 0.08, "limbus_color": {"r": 0.9, "g": 0.9, "b": 1.0, "a": 1.0}},
          "sclera": {
            "rotation": 0.05, "use_custom_tint": true, "tint": {"r": 0.8, "g": 0.7, "b": 0.6, "a": 1.0},
            "transmission_spread": 0.04, "transmission_color": {"r": 0.7, "g": 0.7, "b": 0.7, "a": 1.0},
            "vascularity_intensity": 0.2, "vascularity_coverage": 0.3
          }
        },
        "eye_right": {
          "iris": {
            "pattern": "Iris004", "rotation": 0.1, "primary_color_u": 0.2, "primary_color_v": 0.3,
            "secondary_color_u": 0.4, "secondary_color_v": 0.5, "color_blend": 0.6,
            "color_blend_softness": 0.7, "blend_method": "Radial", "shadow_details": 0.8,
            "limbal_ring_size": 0.7, "limbal_ring_softness": 0.09,
            "limbal_ring_color": {"r": 0.1, "g": 0.1, "b": 0.1, "a": 1.0},
            "global_saturation": 2.0, "global_tint": {"r": 1.0, "g": 0.9, "b": 0.8, "a": 1.0}
          },
          "pupil": {"dilation": 0.9, "feather": 0.5},
          "cornea": {"size": 0.17, "limbus_softness": 0.08, "limbus_color": {"r": 0.9, "g": 0.9, "b": 1.0, "a": 1.0}},
          "sclera": {
            "rotation": 0.05, "use_custom_tint": true, "tint": {"r": 0.8, "g": 0.7, "b": 0.6, "a": 1.0},
            "transmission_spread": 0.04, "transmission_color": {"r": 0.7, "g": 0.7, "b": 0.7, "a": 1.0},
            "vascularity_intensity": 0.2, "vascularity_coverage": 0.3
          }
        }
      },
      "makeup_settings": {
        "foundation": {"apply_foundation": true, "preset_index": 3, "color": {"r": 0.6, "g": 0.4, "b": 0.3, "a": 1.0}, "intensity": 0.2, "roughness": 0.3, "concealer": 0.4},
        "eyes": {"type": "ThinLiner", "primary_color": {"r": 0.1, "g": 0.0, "b": 0.0, "a": 1.0}, "secondary_color": {"r": 0.0, "g": 0.0, "b": 0.0, "a": 1.0}, "roughness": 0.7, "opacity": 0.8, "metalness": 0.1},
        "blush": {"type": "None", "color": {"r": 0.2, "g": 0.0, "b": 0.0, "a": 1.0}, "intensity": 0.4, "roughness": 0.6},
        "lips": {"type": "None", "color": {"r": 0.2, "g": 0.0, "b": 0.0, "a": 1.0}, "roughness": 0.25, "opacity": 0.7, "metalness": 1.0}
      },
      "head_model_settings": {
        "eyelashes": {"type": "LongCurl", "dye_color": {"r": 1.0, "g": 1.0, "b": 1.0, "a": 1.0}, "melanin": 0.3, "redness": 0.28, "roughness": 0.25, "salt_and_pepper": 0.2, "lightness": 0.5, "enable_grooms": true},
        "teeth": {
          "tooth_length": 0.01, "tooth_spacing": 0.02, "upper_shift": 0.03, "lower_shift": 0.04,
          "overbite": 0.05, "overjet": 0.06, "worn_down": 0.07, "polycanine": 0.08,
          "receding_gums": 0.09, "narrowness": 0.10, "variation": 0.11, "jaw_open": 0.12,
          "teeth_color": {"r": 1.0, "g": 1.0, "b": 1.0, "a": 1.0},
          "gum_color": {"r": 1.0, "g": 1.0, "b": 1.0, "a": 1.0},
          "plaque_color": {"r": 1.0, "g": 1.0, "b": 1.0, "a": 1.0},
          "plaque_amount": 0.13
        }
      },
      "face_evaluation_settings": {"global_delta": 0.9, "high_frequency_delta": 0.2, "head_scale": 1.05},
      "viewport_settings": {
        "character_environment": "Studio", "custom_lighting_environment": null,
        "custom_lighting_environment_key": "", "background_color": {"r": 0.0, "g": 0.0, "b": 0.0, "a": 1.0},
        "light_rotation": -30.0, "level_of_detail": "LOD0", "camera_frame": "Face",
        "use_distance_scaled_camera_speed": true, "rendering_quality_profile_index": 0,
        "always_use_hair_cards": false, "show_viewport_overlays": false,
        "show_face_bones": false, "show_body_bones": false,
        "show_face_normals": false, "show_body_normals": false,
        "show_face_tangents": false, "show_body_tangents": false,
        "show_face_binormals": false, "show_body_binormals": false,
        "face_bone_size": 1.0, "body_bone_size": 1.0
      },
      "assembly_settings": {
        "pipeline_type": "Cinematic", "pipeline_quality": "High",
        "root_directory": {"path": "/Game/MetaHumans"},
        "common_directory": {"path": "/Game/MetaHumans/Common"},
        "animation_system_name": "AnimBP", "name_override": "FixtureCharacter",
        "archive_name": "", "output_folder": {"path": ""},
        "bake_makeup": true, "export_zip_file": false
      },
      "high_res_body_textures_info": {
        "BODY_BASECOLOR": {"size_x": 4096, "size_y": 4096, "num_slices": 1, "format": 2, "gamma_space": 1}
      },
      "synthesized_face_textures_info": {
        "BASECOLOR": {"size_x": 4096, "size_y": 4096, "num_slices": 1, "format": 2, "gamma_space": 1}
      },
      "body_textures": {},
      "synthesized_face_textures": {}
    }"#;

    #[test]
    fn fixture_parses_every_required_section() {
        let spec = MhpkgLookSpec::from_json_str(FIXTURE).expect("fixture must parse");
        assert_eq!(spec.schema, MHPKG_LOOK_SCHEMA);
        assert_eq!(spec.asset.name, "FixtureCharacter");
        assert_eq!(spec.asset.class, "MetaHumanCharacter");
        assert_eq!(spec.asset.engine_version.as_deref(), Some("5.9.0-test"));
        assert_eq!(spec.preview_material_type, "Editable");
        assert!(!spec.fixed_body_type);
        assert!(spec.has_high_resolution_textures);
        assert!(spec.internal_collection.is_none());
        assert!(spec.direct_object_references.is_none());

        let skin = &spec.skin_settings;
        assert_eq!(skin.skin.roughness, 0.5);
        assert_eq!(skin.skin.palm_lightness, 0.4);
        assert_eq!(skin.skin.palm_tint, 0.3);
        assert_eq!(skin.skin.palm_cavity_darkness, 0.2);
        assert_eq!(skin.freckles.density, 0.35);
        assert_eq!(skin.freckles.mask, "Type1");
        assert_eq!(skin.accents.nose.redness, 0.12);
        assert_eq!(skin.accents.cheeks.saturation, 0.24);
        assert_eq!(
            skin.desired_texture_sources_resolutions.face_albedo,
            "Res2k"
        );
        assert_eq!(skin.desired_texture_sources_resolutions.body_masks, "Res4k");
        assert!(skin.texture_material_overrides.enable_texture_overrides);
        assert_eq!(
            skin.texture_material_overrides
                .texture_overrides
                .face
                .get("Basecolor")
                .and_then(|path| path.as_deref()),
            Some("/Game/Fixture/Head")
        );
        assert_eq!(
            skin.texture_material_overrides
                .texture_overrides
                .body
                .get("Body_Basecolor")
                .and_then(|path| path.as_deref()),
            Some("/Game/Fixture/Body")
        );
        assert!(
            skin.texture_material_overrides
                .material_overrides
                .body
                .is_none()
        );

        let left = &spec.eyes_settings.eye_left;
        assert_eq!(left.iris.pattern, "Iris004");
        assert_eq!(left.iris.color_blend, 0.6);
        assert_eq!(left.iris.limbal_ring_size, 0.7);
        assert_eq!(left.iris.limbal_ring_softness, 0.09);
        assert_eq!(left.pupil.dilation, 0.9);
        assert_eq!(left.cornea.size, 0.17);
        assert_eq!(left.sclera.vascularity_coverage, 0.3);
        assert_eq!(spec.eyes_settings.eye_right.iris.pattern, "Iris004");

        assert!(spec.makeup_settings.foundation.apply_foundation);
        assert_eq!(spec.makeup_settings.eyes.r#type, "ThinLiner");
        assert_eq!(spec.makeup_settings.blush.r#type, "None");
        assert_eq!(spec.makeup_settings.lips.r#type, "None");

        assert_eq!(spec.head_model_settings.eyelashes.r#type, "LongCurl");
        assert_eq!(spec.head_model_settings.eyelashes.melanin, 0.3);
        assert_eq!(spec.head_model_settings.teeth.tooth_length, 0.01);
        assert_eq!(spec.head_model_settings.teeth.plaque_amount, 0.13);

        assert_eq!(spec.face_evaluation_settings.global_delta, 0.9);
        assert_eq!(spec.face_evaluation_settings.high_frequency_delta, 0.2);
        assert_eq!(spec.face_evaluation_settings.head_scale, 1.05);

        assert_eq!(spec.viewport_settings.character_environment, "Studio");
        assert_eq!(spec.viewport_settings.light_rotation, -30.0);
        assert!(spec.viewport_settings.use_distance_scaled_camera_speed);
        assert!(!spec.viewport_settings.show_body_binormals);

        assert_eq!(spec.assembly_settings.pipeline_type, "Cinematic");
        assert_eq!(spec.assembly_settings.pipeline_quality, "High");
        assert_eq!(
            spec.assembly_settings.root_directory.path,
            "/Game/MetaHumans"
        );
        assert!(spec.assembly_settings.bake_makeup);

        let body_info = spec
            .high_res_body_textures_info
            .get("BODY_BASECOLOR")
            .expect("body texture info");
        assert_eq!(body_info.size_x, 4096);
        assert_eq!(body_info.num_slices, 1);
        assert_eq!(body_info.format, 2);
        assert!(
            spec.synthesized_face_textures_info
                .contains_key("BASECOLOR")
        );
    }

    /// Real Halloween probe output pairs authored texture-override labels with
    /// an unset soft-object path (JSON null). Deserialization must keep the
    /// entry as `None` instead of rejecting the whole look or inventing a path.
    #[test]
    fn null_override_soft_paths_are_retained_as_none() {
        let with_null = FIXTURE
            .replace(
                r#""face": {"Basecolor": "/Game/Fixture/Head"}"#,
                r#""face": {"Basecolor": null, "Basecolor_Animated_CM1": null}"#,
            )
            .replace(
                r#""material_overrides": {"skin": {}, "teeth_and_eyes": {}, "body": null}"#,
                r#""material_overrides": {"skin": {"Slot": null}, "teeth_and_eyes": {"Eye": null}, "body": null}"#,
            );
        assert_ne!(with_null, FIXTURE, "fixture replacements must hit");

        let spec =
            MhpkgLookSpec::from_json_str(&with_null).expect("null override paths must parse");
        let overrides = &spec.skin_settings.texture_material_overrides;
        assert_eq!(overrides.texture_overrides.face.len(), 2);
        assert_eq!(
            overrides.texture_overrides.face.get("Basecolor"),
            Some(&None)
        );
        assert_eq!(
            overrides
                .texture_overrides
                .face
                .get("Basecolor_Animated_CM1"),
            Some(&None)
        );
        assert_eq!(
            overrides
                .texture_overrides
                .body
                .get("Body_Basecolor")
                .and_then(|path| path.as_deref()),
            Some("/Game/Fixture/Body")
        );
        assert_eq!(overrides.material_overrides.skin.get("Slot"), Some(&None));
        assert_eq!(
            overrides.material_overrides.teeth_and_eyes.get("Eye"),
            Some(&None)
        );
    }

    #[test]
    fn fixture_round_trips_through_serde() {
        let spec = MhpkgLookSpec::from_json_str(FIXTURE).expect("fixture must parse");
        let encoded = serde_json::to_string(&spec).expect("spec must serialize");
        let decoded = MhpkgLookSpec::from_json_str(&encoded).expect("encoded spec must parse");
        assert_eq!(spec, decoded);
    }

    #[test]
    fn collection_and_slot_data_are_typed_when_present() {
        let mut value: serde_json::Value = serde_json::from_str(FIXTURE).expect("fixture JSON");
        let valid_key = serde_json::json!({
            "variation": "None",
            "references_external_wardrobe_item": false,
            "is_null": false,
            "reference_path": "/Game/Fixture/FixtureCharacter.FixtureCharacter",
            "reference_asset_name": "FixtureCharacter"
        });
        let null_key = serde_json::json!({
            "variation": "None",
            "references_external_wardrobe_item": false,
            "is_null": true,
            "reference_path": null,
            "reference_asset_name": null
        });
        value["internal_collection"] = serde_json::json!({
            "name": "InternalCollection",
            "class": "MetaHumanCollection",
            "class_path": "/Script/MetaHumanCharacterPalette.MetaHumanCollection",
            "object_path": "/Game/Fixture/FixtureCharacter.FixtureCharacter:InternalCollection",
            "is_built": false,
            "quality": "Production",
            "pipeline": {
                "name": "BP_DefaultPipeline_C_0",
                "class": "BP_DefaultPipeline_C",
                "class_path": "/Game/Fixture/BP_DefaultPipeline.BP_DefaultPipeline_C",
                "object_path": "/Game/Fixture/FixtureCharacter.FixtureCharacter:InternalCollection.BP_DefaultPipeline_C_0"
            },
            "pipeline_specification": null,
            "slot_names": ["Hair", "Character"],
            "all_item_keys": [null_key.clone(), valid_key.clone()],
            "items": [
                {
                    "index": 0,
                    "slot_name": "Hair",
                    "variation": "None",
                    "display_name": "Hair_Missing_Binding",
                    "wardrobe_item": null,
                    "principal_asset": null,
                    "unresolved": true
                },
                {
                    "index": 1,
                    "slot_name": "Character",
                    "variation": "None",
                    "display_name": "FixtureCharacter",
                    "wardrobe_item": "/Game/Fixture/FixtureCharacter.FixtureCharacter:InternalCollection.MetaHumanWardrobeItem_1",
                    "principal_asset": {
                        "is_null": false,
                        "asset_name": "FixtureCharacter",
                        "path": "/Game/Fixture/FixtureCharacter.FixtureCharacter"
                    },
                    "unresolved": false
                }
            ],
            "available_item_keys_by_slot": {
                "Hair": [null_key.clone()],
                "Character": [valid_key.clone()]
            },
            "allowed_item_keys_by_slot": {"Hair": [], "Character": []},
            "default_instance": {
                "name": "DefaultInstance",
                "class": "MetaHumanInstance",
                "class_path": "/Script/MetaHumanCharacterPalette.MetaHumanInstance",
                "object_path": "/Game/Fixture/FixtureCharacter.FixtureCharacter:InternalCollection.DefaultInstance",
                "is_assembled": false,
                "slot_selections": [
                    {
                        "slot_name": "Character",
                        "selected_item": valid_key.clone(),
                        "resolved_slot_name": "Character",
                        "resolved_display_name": "FixtureCharacter"
                    }
                ],
                "unselected_slot_names": ["Hair"]
            },
            "log_derived_missing_item_selections": [
                {
                    "source": "editor_log",
                    "item_name": "WI_Missing_Test",
                    "asset_path": "/MetaHumanCharacter/Optional/Test/WI_Missing_Test.WI_Missing_Test",
                    "variation": "None",
                    "instance_path": "/Game/Fixture/FixtureCharacter.FixtureCharacter:InternalCollection.DefaultInstance",
                    "collection_path": "/Game/Fixture/FixtureCharacter.FixtureCharacter:InternalCollection",
                    "message": "Removing slot selection with missing item from Instance ..."
                }
            ]
        });
        value["direct_object_references"] = serde_json::json!({
            "head": null,
            "body": null,
            "face": null,
            "lookup_errors": {
                "head": "missing head property",
                "body": "missing body property",
                "face": "missing face property"
            }
        });

        let spec =
            MhpkgLookSpec::from_json_str(&value.to_string()).expect("extended JSON must parse");
        let collection = spec
            .internal_collection
            .as_ref()
            .expect("internal collection block");
        assert_eq!(collection.name, "InternalCollection");
        assert_eq!(collection.quality, "Production");
        assert!(!collection.is_built);
        assert_eq!(collection.slot_names, ["Hair", "Character"]);
        assert_eq!(collection.all_item_keys.len(), 2);
        assert!(collection.all_item_keys[0].is_null);
        assert_eq!(
            collection.all_item_keys[1].reference_path.as_deref(),
            Some("/Game/Fixture/FixtureCharacter.FixtureCharacter")
        );
        assert_eq!(collection.items.len(), 2);
        assert!(collection.items[0].unresolved);
        assert!(collection.items[0].wardrobe_item.is_none());
        assert!(!collection.items[1].unresolved);
        assert_eq!(
            collection.items[1]
                .principal_asset
                .as_ref()
                .and_then(|asset| asset.asset_name.as_deref()),
            Some("FixtureCharacter")
        );
        assert_eq!(
            collection
                .available_item_keys_by_slot
                .get("Hair")
                .map(Vec::len),
            Some(1)
        );
        assert!(collection.allowed_item_keys_by_slot["Character"].is_empty());
        let instance = collection
            .default_instance
            .as_ref()
            .expect("default instance block");
        assert!(!instance.is_assembled);
        assert_eq!(instance.slot_selections.len(), 1);
        assert_eq!(instance.slot_selections[0].slot_name, "Character");
        assert_eq!(
            instance.slot_selections[0].resolved_display_name.as_deref(),
            Some("FixtureCharacter")
        );
        assert_eq!(instance.unselected_slot_names, ["Hair"]);
        assert_eq!(collection.log_derived_missing_item_selections.len(), 1);
        assert_eq!(
            collection.log_derived_missing_item_selections[0].source,
            "editor_log"
        );
        assert_eq!(
            collection.log_derived_missing_item_selections[0].item_name,
            "WI_Missing_Test"
        );

        let direct = spec
            .direct_object_references
            .as_ref()
            .expect("direct reference block");
        assert!(direct.head.is_none());
        assert!(direct.body.is_none());
        assert!(direct.face.is_none());
        assert_eq!(
            direct.lookup_errors.get("head").map(String::as_str),
            Some("missing head property")
        );

        let encoded = serde_json::to_string(&spec).expect("extended spec must serialize");
        let decoded =
            MhpkgLookSpec::from_json_str(&encoded).expect("extended spec must round-trip");
        assert_eq!(spec, decoded);
    }

    #[test]
    fn missing_required_section_is_rejected() {
        let mut value: serde_json::Value = serde_json::from_str(FIXTURE).expect("fixture JSON");
        value
            .as_object_mut()
            .expect("object")
            .remove("eyes_settings");
        let err = MhpkgLookSpec::from_json_str(&value.to_string())
            .expect_err("missing eyes_settings must be rejected");
        assert!(
            matches!(err, MhpkgLookError::Json(_)),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn wrong_schema_is_rejected() {
        let mut value: serde_json::Value = serde_json::from_str(FIXTURE).expect("fixture JSON");
        value["schema"] = serde_json::Value::String("foreplay.mhpkg-look/999".to_owned());
        let err = MhpkgLookSpec::from_json_str(&value.to_string())
            .expect_err("unknown schema must be rejected");
        assert!(
            matches!(err, MhpkgLookError::UnsupportedSchema { ref found, .. } if found == "foreplay.mhpkg-look/999"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn import_report_separates_active_and_unsupported_settings() {
        let spec = MhpkgLookSpec::from_json_str(FIXTURE).expect("fixture must parse");
        let report = spec.import_report();
        assert_eq!(report.active_fields, vec!["skin_settings.freckles.density"]);
        for expected in [
            "eyes_settings",
            "makeup_settings",
            "skin_settings.accents",
            "skin_settings.texture_material_overrides",
        ] {
            assert!(
                report
                    .unsupported_fields
                    .iter()
                    .any(|field| field == expected),
                "missing unsupported field {expected}"
            );
        }
        assert!(
            !report
                .unsupported_fields
                .contains(&"skin_settings.freckles.density".to_string())
        );
    }

    #[test]
    fn complexion_conversion_maps_only_authored_freckle_density() {
        let spec = MhpkgLookSpec::from_json_str(FIXTURE).expect("fixture must parse");
        let mapped = spec.to_skin_complexion_params();
        let default = SkinComplexionParams::default();
        assert_eq!(mapped.freckle_density, 0.35);
        assert_eq!(mapped.melanin, default.melanin);
        assert_eq!(mapped.hemoglobin_flush, default.hemoglobin_flush);
        assert_eq!(mapped.scatter_radius_mm, default.scatter_radius_mm);
        assert_eq!(mapped.pore_scale, default.pore_scale);
        assert_eq!(mapped.oil_sheen, default.oil_sheen);
        assert_eq!(mapped.sweat_amount, default.sweat_amount);
        assert_eq!(mapped.ior, default.ior);
        assert_eq!(mapped.separable_sss_weights, default.separable_sss_weights);
    }

    #[test]
    fn complexion_conversion_clamps_freckle_density_to_unit_range() {
        let mut value: serde_json::Value = serde_json::from_str(FIXTURE).expect("fixture JSON");
        value["skin_settings"]["freckles"]["density"] = serde_json::json!(1.7);
        let spec = MhpkgLookSpec::from_json_str(&value.to_string()).expect("fixture must parse");
        assert_eq!(spec.skin_settings.freckles.density, 1.7);
        assert_eq!(spec.to_skin_complexion_params().freckle_density, 1.0);
    }

    fn assert_close(actual: f32, expected: f32) {
        assert!(
            (actual - expected).abs() <= 1e-5,
            "expected {expected}, got {actual}"
        );
    }

    /// Parses the ignored real probe output if it has been generated. The
    /// repository intentionally does not commit that reference JSON, so a clean
    /// checkout skips this test instead of failing.
    #[test]
    fn real_mc_tina_probe_parses_when_present() {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../port_mounts/persona-mc-tina-look.json"
        );
        let json = match std::fs::read_to_string(path) {
            Ok(json) => json,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                eprintln!(
                    "skipping: {path} is not present (run scripts/ue_persona_mhpkg_probe.py)"
                );
                return;
            }
            Err(err) => panic!("could not read {path}: {err}"),
        };
        let spec = MhpkgLookSpec::from_json_str(&json).expect("real MC Tina look JSON must parse");

        assert_eq!(spec.asset.name, "MC_Tina");
        assert_eq!(spec.asset.class, "MetaHumanCharacter");
        assert!(spec.has_high_resolution_textures);
        assert!(!spec.fixed_body_type);

        let skin = &spec.skin_settings;
        assert_close(skin.skin.roughness, 1.0);
        assert_close(skin.skin.palm_lightness, 0.75);
        assert_close(skin.skin.palm_tint, 0.5);
        assert_close(skin.skin.palm_cavity_darkness, 0.15);
        assert_close(skin.freckles.density, 0.12);
        assert_close(skin.freckles.strength, 0.2);
        assert_close(skin.freckles.saturation, 0.6);
        assert_close(skin.freckles.tone_shift, 0.65);
        assert_eq!(skin.freckles.mask, "Type2");
        assert_close(skin.accents.nose.redness, 0.85);
        assert_close(skin.accents.under_eye.redness, 0.763);
        assert_close(skin.accents.cheeks.redness, 0.801);
        for resolution in [
            &skin.desired_texture_sources_resolutions.face_albedo,
            &skin.desired_texture_sources_resolutions.face_normal,
            &skin.desired_texture_sources_resolutions.face_cavity,
            &skin.desired_texture_sources_resolutions.face_animated_maps,
            &skin.desired_texture_sources_resolutions.body_albedo,
            &skin.desired_texture_sources_resolutions.body_normal,
            &skin.desired_texture_sources_resolutions.body_cavity,
            &skin.desired_texture_sources_resolutions.body_masks,
        ] {
            assert_eq!(resolution, "Res4k");
        }
        let overrides = &skin.texture_material_overrides.texture_overrides;
        assert_eq!(overrides.face.len(), 2);
        assert_eq!(overrides.body.len(), 3);
        assert_eq!(
            overrides
                .face
                .get("Basecolor")
                .and_then(|path| path.as_deref()),
            Some("/Game/Tina/Tex/head/Head.Head")
        );
        assert_eq!(
            overrides
                .face
                .get("Normal")
                .and_then(|path| path.as_deref()),
            Some("/Game/Tina/Tex/head/2.2")
        );
        assert_eq!(
            overrides
                .body
                .get("Body_Basecolor")
                .and_then(|path| path.as_deref()),
            Some("/Game/Tina/Tex/Body/Body.Body")
        );
        assert_eq!(
            overrides
                .body
                .get("Chest_Normal")
                .and_then(|path| path.as_deref()),
            Some("/Game/Tina/Tex/Body/2.2")
        );
        assert_eq!(
            overrides
                .body
                .get("Body_Underwear_Mask")
                .and_then(|path| path.as_deref()),
            Some("/Engine/EngineResources/Black.Black")
        );
        assert!(skin.texture_material_overrides.enable_texture_overrides);
        assert!(!skin.texture_material_overrides.enable_material_overrides);
        assert_eq!(spec.high_res_body_textures_info.len(), 11);
        assert_eq!(spec.synthesized_face_textures_info.len(), 9);
        assert!(spec.body_textures.is_empty());
        assert!(spec.synthesized_face_textures.is_empty());

        let left = &spec.eyes_settings.eye_left;
        let right = &spec.eyes_settings.eye_right;
        assert_eq!(left.iris.pattern, "Iris006");
        assert_eq!(right.iris.pattern, "Iris006");
        assert_close(left.iris.color_blend, 0.837016);
        assert_close(left.iris.limbal_ring_size, 0.775);
        assert_close(left.iris.limbal_ring_softness, 0.085849);
        assert_close(left.iris.global_saturation, 4.0);
        assert_close(left.pupil.dilation, 0.955);
        assert_close(left.pupil.feather, 0.66);
        assert_close(left.cornea.size, 0.185);
        assert_close(left.cornea.limbus_softness, 0.0905);
        assert!(left.sclera.use_custom_tint);
        assert_close(left.sclera.tint.r, 0.878125);
        assert_close(left.sclera.tint.g, 0.837268);
        assert_close(left.sclera.tint.b, 0.81684);
        assert_close(left.sclera.transmission_spread, 0.03);
        assert_close(left.sclera.vascularity_intensity, 0.0);
        assert_close(left.sclera.vascularity_coverage, 0.1);

        let makeup = &spec.makeup_settings;
        assert!(makeup.foundation.apply_foundation);
        assert_close(makeup.foundation.intensity, 0.1);
        assert_close(makeup.foundation.roughness, 0.1);
        assert_close(makeup.foundation.concealer, 0.1);
        assert_eq!(makeup.eyes.r#type, "ThinLiner");
        assert_close(makeup.eyes.roughness, 0.75);
        assert_close(makeup.eyes.opacity, 0.85);
        assert_eq!(makeup.blush.r#type, "None");
        assert_eq!(makeup.lips.r#type, "None");

        let head = &spec.head_model_settings;
        assert_eq!(head.eyelashes.r#type, "LongCurl");
        assert!(head.eyelashes.enable_grooms);
        assert_close(head.eyelashes.melanin, 0.3);
        assert_close(head.eyelashes.redness, 0.28);
        assert_close(head.eyelashes.roughness, 0.25);
        assert_close(head.eyelashes.salt_and_pepper, 0.2);
        assert_close(head.teeth.tooth_length, 0.0);
        assert_close(head.teeth.jaw_open, 0.0);
        assert_close(head.teeth.teeth_color.r, 1.0);
        assert_close(head.teeth.plaque_amount, 0.0);

        assert_close(spec.face_evaluation_settings.global_delta, 1.0);
        assert_close(spec.face_evaluation_settings.high_frequency_delta, 0.0);
        assert_close(spec.face_evaluation_settings.head_scale, 1.0);

        assert_eq!(spec.viewport_settings.character_environment, "Studio");
        assert_close(spec.viewport_settings.light_rotation, -43.043_47);
        assert_eq!(spec.viewport_settings.level_of_detail, "LOD0");
        assert_eq!(spec.viewport_settings.camera_frame, "Face");

        assert_eq!(spec.assembly_settings.pipeline_type, "Cinematic");
        assert_eq!(spec.assembly_settings.pipeline_quality, "High");
        assert_eq!(
            spec.assembly_settings.root_directory.path,
            "/Game/MetaHumans"
        );
        assert_eq!(spec.assembly_settings.name_override, "MC_Tina");
        assert!(spec.assembly_settings.bake_makeup);
        assert_eq!(spec.preview_material_type, "Editable");

        let collection = spec
            .internal_collection
            .as_ref()
            .expect("real JSON must include internal_collection");
        assert_eq!(collection.name, "InternalCollection");
        assert_eq!(collection.class, "MetaHumanCollection");
        assert_eq!(
            collection.class_path,
            "/Script/MetaHumanCharacterPalette.MetaHumanCollection"
        );
        assert_eq!(
            collection.object_path,
            "/Game/Tina/MC_Tina.MC_Tina:InternalCollection"
        );
        assert!(!collection.is_built);
        assert_eq!(collection.quality, "Production");
        let pipeline = collection.pipeline.as_ref().expect("collection pipeline");
        assert_eq!(pipeline.name, "BP_DefaultPipeline_C_934");
        assert_eq!(pipeline.class, "BP_DefaultPipeline_C");
        assert_eq!(
            pipeline.class_path,
            "/MetaHumanCharacter/BuildPipeline/BP_DefaultPipeline.BP_DefaultPipeline_C"
        );
        assert_eq!(
            pipeline.object_path,
            "/Game/Tina/MC_Tina.MC_Tina:InternalCollection.BP_DefaultPipeline_C_934"
        );
        let pipeline_spec = collection
            .pipeline_specification
            .as_ref()
            .expect("collection pipeline specification");
        assert_eq!(pipeline_spec.name, "Specification");
        assert_eq!(
            pipeline_spec.object_path,
            "/Game/Tina/MC_Tina.MC_Tina:InternalCollection.BP_DefaultPipeline_C_934.Specification"
        );
        assert_eq!(
            collection.slot_names,
            [
                "Hair",
                "Eyebrows",
                "Beard",
                "Mustache",
                "Eyelashes",
                "Peachfuzz",
                "Outfits",
                "Top Garment",
                "Bottom Garment",
                "SkeletalMesh",
                "Character",
            ]
        );
        assert_eq!(collection.all_item_keys.len(), 16);
        assert_eq!(
            collection
                .all_item_keys
                .iter()
                .filter(|key| key.is_null)
                .count(),
            9
        );
        assert_eq!(
            collection.all_item_keys[0].reference_path.as_deref(),
            Some("/Game/Tina/MC_Tina.MC_Tina")
        );
        assert_eq!(
            collection.all_item_keys[0].reference_asset_name.as_deref(),
            Some("MC_Tina")
        );
        assert_eq!(collection.all_item_keys[0].variation, "None");
        assert!(collection.all_item_keys[1].is_null);
        assert!(collection.all_item_keys[1].reference_path.is_none());
        assert_eq!(collection.items.len(), 16);
        assert_eq!(
            collection
                .items
                .iter()
                .filter(|item| item.unresolved)
                .count(),
            9
        );
        assert_eq!(collection.items[0].slot_name, "Character");
        assert_eq!(collection.items[0].display_name, "MC_Tina");
        assert_eq!(
            collection.items[0].wardrobe_item.as_deref(),
            Some("/Game/Tina/MC_Tina.MC_Tina:InternalCollection.MetaHumanWardrobeItem_934")
        );
        assert!(!collection.items[0].unresolved);
        assert_eq!(
            collection.items[0]
                .principal_asset
                .as_ref()
                .and_then(|asset| asset.path.as_deref()),
            Some("/Game/Tina/MC_Tina.MC_Tina")
        );
        assert_eq!(collection.items[1].slot_name, "Eyelashes");
        assert_eq!(
            collection.items[1].display_name,
            "Eyelashes_L_SlightCurl_Binding"
        );
        assert!(collection.items[1].unresolved);
        assert!(collection.items[1].wardrobe_item.is_none());
        assert!(collection.items[1].principal_asset.is_none());
        assert_eq!(collection.items[2].slot_name, "Eyebrows");
        assert_eq!(
            collection.items[2].display_name,
            "Eyebrows_M_Shaded_Binding"
        );
        assert_eq!(collection.items[6].display_name, "Eyelashes_L_Curl_Binding");
        assert_eq!(collection.items[10].slot_name, "Outfits");
        assert_eq!(collection.items[10].display_name, "vivi_tt101");
        assert_eq!(
            collection.items[10]
                .principal_asset
                .as_ref()
                .and_then(|asset| asset.path.as_deref()),
            Some("/Game/Fab/Top_-_101/vivi_tt101.vivi_tt101")
        );
        assert_eq!(collection.items[15].slot_name, "Peachfuzz");

        let available = &collection.available_item_keys_by_slot;
        assert_eq!(available.len(), 11);
        assert_eq!(available["Hair"].len(), 6);
        assert!(available["Hair"].iter().all(|key| key.is_null));
        assert_eq!(available["Eyebrows"].len(), 1);
        assert_eq!(available["Eyelashes"].len(), 2);
        assert_eq!(available["Peachfuzz"].len(), 3);
        assert_eq!(available["Outfits"].len(), 3);
        assert_eq!(available["Character"].len(), 1);
        assert!(available["Beard"].is_empty());
        assert!(available["Mustache"].is_empty());
        assert!(available["Top Garment"].is_empty());
        assert!(available["Bottom Garment"].is_empty());
        assert!(available["SkeletalMesh"].is_empty());
        assert_eq!(
            available["Character"][0].reference_path.as_deref(),
            Some("/Game/Tina/MC_Tina.MC_Tina")
        );
        assert_eq!(collection.allowed_item_keys_by_slot.len(), 11);
        assert!(
            collection
                .allowed_item_keys_by_slot
                .values()
                .all(Vec::is_empty)
        );

        let instance = collection
            .default_instance
            .as_ref()
            .expect("default instance block");
        assert_eq!(instance.name, "DefaultInstance");
        assert_eq!(instance.class, "MetaHumanInstance");
        assert_eq!(
            instance.class_path,
            "/Script/MetaHumanCharacterPalette.MetaHumanInstance"
        );
        assert_eq!(
            instance.object_path,
            "/Game/Tina/MC_Tina.MC_Tina:InternalCollection.DefaultInstance"
        );
        assert!(!instance.is_assembled);
        assert_eq!(instance.slot_selections.len(), 4);
        let selected_slots: Vec<&str> = instance
            .slot_selections
            .iter()
            .map(|selection| selection.slot_name.as_str())
            .collect();
        assert_eq!(
            selected_slots,
            ["Outfits", "Peachfuzz", "Outfits", "Character"]
        );
        let selected_display_names: Vec<&str> = instance
            .slot_selections
            .iter()
            .map(|selection| selection.resolved_display_name.as_deref().unwrap_or(""))
            .collect();
        assert_eq!(
            selected_display_names,
            [
                "vivi_tt101",
                "GB_Hair_F_Ponytail_MessyWavy_01",
                "OA_ARCJ_SHORTS",
                "MC_Tina",
            ]
        );
        assert_eq!(
            instance.slot_selections[0]
                .selected_item
                .reference_path
                .as_deref(),
            Some("/Game/Fab/Top_-_101/WI_vivi_tt101.WI_vivi_tt101")
        );
        assert!(
            instance.slot_selections[0]
                .selected_item
                .references_external_wardrobe_item
        );
        assert!(
            !instance.slot_selections[3]
                .selected_item
                .references_external_wardrobe_item
        );
        assert_eq!(
            instance.slot_selections[3]
                .selected_item
                .reference_asset_name
                .as_deref(),
            Some("MC_Tina")
        );
        assert_eq!(
            instance.unselected_slot_names,
            [
                "Hair",
                "Eyebrows",
                "Beard",
                "Mustache",
                "Eyelashes",
                "Top Garment",
                "Bottom Garment",
                "SkeletalMesh",
            ]
        );

        let log_missing = &collection.log_derived_missing_item_selections;
        assert_eq!(log_missing.len(), 2);
        assert_eq!(log_missing[0].source, "editor_log");
        assert_eq!(log_missing[0].item_name, "WI_Eyebrows_M_Shaded");
        assert_eq!(
            log_missing[0].asset_path,
            "/MetaHumanCharacter/Optional/Grooms/Bindings/Eyebrows/WI_Eyebrows_M_Shaded.WI_Eyebrows_M_Shaded"
        );
        assert_eq!(log_missing[1].source, "editor_log");
        assert_eq!(log_missing[1].item_name, "WI_Eyelashes_L_Curl");
        assert_eq!(
            log_missing[1].asset_path,
            "/MetaHumanCharacter/Optional/Grooms/Bindings/Eyelashes/WI_Eyelashes_L_Curl.WI_Eyelashes_L_Curl"
        );
        for entry in log_missing {
            assert_eq!(entry.variation, "None");
            assert_eq!(
                entry.instance_path,
                "/Game/Tina/MC_Tina.MC_Tina:InternalCollection.DefaultInstance"
            );
            assert_eq!(
                entry.collection_path,
                "/Game/Tina/MC_Tina.MC_Tina:InternalCollection"
            );
            assert!(
                entry
                    .message
                    .contains("Removing slot selection with missing item")
            );
        }

        let direct = spec
            .direct_object_references
            .as_ref()
            .expect("direct object reference lookups");
        assert!(direct.head.is_none());
        assert!(direct.body.is_none());
        assert!(direct.face.is_none());
        assert_eq!(direct.lookup_errors.len(), 3);
        for property_name in ["head", "body", "face"] {
            assert!(
                direct
                    .lookup_errors
                    .get(property_name)
                    .is_some_and(|message| message.contains("Failed to find property"))
            );
        }
    }

    /// The other three example looks were extracted in round 3. Parse every
    /// present file and check the live identity shape without requiring the
    /// large reference packages.
    #[test]
    fn other_example_looks_parse_when_present() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let examples = [
            ("halloween", "Halloween", 51usize, 3usize),
            ("mhc-nr", "MHC_NR", 29, 5),
            ("skotukeda", "skotukeda", 48, 6),
        ];
        for (file_stem, asset_name, items, log_missing) in examples {
            let path = root.join(format!("port_mounts/persona-{file_stem}-look.json"));
            let Ok(text) = std::fs::read_to_string(&path) else {
                crate::fixtures::skip_or_fail(&format!("skipping {}: look file is absent", path.display()));
                continue;
            };
            let spec = MhpkgLookSpec::from_json_str(&text)
                .unwrap_or_else(|error| panic!("{}: {error}", path.display()));
            assert_eq!(spec.asset.name, asset_name);
            assert_eq!(spec.asset.class, "MetaHumanCharacter");
            assert!(spec.has_high_resolution_textures);
            let collection = spec
                .internal_collection
                .as_ref()
                .expect("round 3 look JSON has internal_collection");
            assert_eq!(collection.slot_names.len(), 11);
            assert_eq!(collection.items.len(), items);
            assert_eq!(
                collection
                    .items
                    .iter()
                    .filter(|item| !item.unresolved)
                    .count(),
                1
            );
            assert_eq!(
                collection.log_derived_missing_item_selections.len(),
                log_missing
            );
            let instance = collection
                .default_instance
                .as_ref()
                .expect("round 3 look JSON has default_instance");
            assert_eq!(instance.slot_selections.len(), 1);
            let selection = &instance.slot_selections[0];
            assert_eq!(selection.slot_name, "Character");
            assert_eq!(selection.resolved_slot_name.as_deref(), Some("Character"));
            assert!(!selection.selected_item.is_null);
            assert_eq!(
                selection.selected_item.reference_path.as_deref(),
                Some(spec.asset.object_path.as_str())
            );
        }
    }
}
