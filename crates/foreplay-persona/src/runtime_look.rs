// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! G4-1: typed runtime look layer/value/mask/texture-role document.
//!
//! [`MhpkgLookSpec`] is the parsed authored look from a commercial
//! MetaHumanCharacter. This module turns that spec into an explicit runtime
//! document: named layers with typed values, masks, texture roles, and a
//! lossless per-setting active report. It is deliberately broader than the
//! legacy two-field [`MhpkgLookSpec::to_skin_complexion_params`] shortcut:
//! that helper is kept for compatibility only and is **not** the production
//! runtime look path.
//!
//! Coverage built here (values, not invented):
//!
//! * skin surface values (u/v, texture indices, roughness, palm values),
//! * fingernail and toenail tint/intensity/metallic/roughness,
//! * freckle density/strength/saturation/tone_shift plus the authored mask,
//! * all eight accent regions (redness/saturation/lightness) with region masks,
//! * foundation, eye, blush and lip makeup values + type masks,
//! * both eyes: iris, pupil, cornea and sclera values,
//! * eyelids/lashes and teeth values,
//! * requested texture-source resolution roles and explicit texture-override
//!   roles.
//!
//! The parsed look has **no authored tears or wetness fields**. Those
//! categories are reported in [`RuntimeLookDocument::unavailable`] with the
//! exact reason; no default is fabricated. `SkinComplexionParams::sweat_amount`
//! (default 0.0) has no source value here.
//!
//! Every leaf field of the serialized spec is tracked exactly once in
//! [`RuntimeLookDocument::active_fields`] or
//! [`RuntimeLookDocument::inactive_fields`]. All typed layer values are
//! carried from the spec without clamping or re-defaulting.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::mhpkg_look::{MhpkgLookSpec, RgbaColor};

/// Schema tag for the typed runtime look document.
pub const RUNTIME_LOOK_SCHEMA: &str = "foreplay.persona.runtime-look/1";

/// Authored look family a runtime layer belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum RuntimeLookFamily {
    Skin,
    Nails,
    Freckles,
    Accents,
    Makeup,
    EyeIris,
    EyePupil,
    EyeCornea,
    EyeSclera,
    Eyelashes,
    Teeth,
}

impl RuntimeLookFamily {
    /// Stable lowercase name used in reports.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::Skin => "skin",
            Self::Nails => "nails",
            Self::Freckles => "freckles",
            Self::Accents => "accents",
            Self::Makeup => "makeup",
            Self::EyeIris => "eye_iris",
            Self::EyePupil => "eye_pupil",
            Self::EyeCornea => "eye_cornea",
            Self::EyeSclera => "eye_sclera",
            Self::Eyelashes => "eyelashes",
            Self::Teeth => "teeth",
        }
    }
}

/// A typed authored value carried into a runtime look layer.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum RuntimeLookValue {
    /// f32 authored scalar (exact value from the parsed spec).
    Scalar(f32),
    /// i32 authored index (texture index, foundation preset, ...).
    Integer(i32),
    /// Authored boolean switch.
    Bool(bool),
    /// Authored label (`Type2`, `Iris006`, `ThinLiner`, ...).
    Text(String),
    /// Authored linear RGBA colour.
    Color(RgbaColor),
}

impl RuntimeLookValue {
    /// f32 payload for a scalar/index, when the value is numeric.
    #[must_use]
    pub fn as_f32(&self) -> Option<f32> {
        match self {
            Self::Scalar(value) => Some(*value),
            Self::Integer(value) => Some(*value as f32),
            _ => None,
        }
    }
}

/// A selector/mask attached to a runtime layer.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RuntimeLookMask {
    /// `freckle_mask`, `accent_region`, `makeup_type`, `eyelash_type`,
    /// `eye_side`, `iris_pattern`, ...
    pub kind: String,
    /// Authored selector text / region name / side.
    pub selector: String,
    /// Source JSON path of the selector when it is an authored field.
    pub source_path: Option<String>,
}

/// One explicit runtime look layer: ordered values, optional mask and the
/// texture roles it references.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RuntimeLookLayer {
    /// Stable layer id (`skin.base`, `freckles`, `accents.nose`, ...).
    pub id: String,
    pub family: RuntimeLookFamily,
    /// Leaf field -> typed authored value (`density` -> Scalar(0.12), ...).
    pub values: BTreeMap<String, RuntimeLookValue>,
    pub mask: Option<RuntimeLookMask>,
    /// Texture role ids consumed/declared for this layer.
    pub texture_roles: Vec<String>,
    /// Source setting paths represented by this layer (values + mask).
    pub source_fields: Vec<String>,
}

/// Where a texture role comes from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum RuntimeLookTextureRoleKind {
    /// `skin_settings.desired_texture_sources_resolutions.<field>`.
    RequestedResolution,
    /// `skin_settings.texture_material_overrides.texture_overrides.<side>.<label>`.
    ExplicitOverride,
}

/// One texture role built from the parsed look.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RuntimeLookTextureRole {
    /// e.g. `face.albedo`, `body.override.Chest_Normal`.
    pub id: String,
    pub kind: RuntimeLookTextureRoleKind,
    /// Requested resolution label or authored override path (may be `None`
    /// for an explicitly present but unset soft override).
    pub value: Option<String>,
    /// True when the explicit override switch is enabled and a path is set.
    pub enabled: bool,
    pub source_fields: Vec<String>,
}

/// A look family that has no authored runtime field in the parsed payload.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RuntimeLookUnavailable {
    /// `tears` or `wetness`.
    pub group: String,
    /// Exact, honest reason; no default was invented.
    pub reason: String,
}

/// Lossless per-leaf-field active tracking summary.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RuntimeLookCoverage {
    /// Total leaf paths of the serialized `MhpkgLookSpec`.
    pub authored_fields: usize,
    /// Leaf paths actively represented by a runtime layer/mask/texture role.
    pub active_fields: usize,
    /// Leaf paths retained in the source spec but not runtime look settings
    /// (viewport, assembly, collection, metadata, ...).
    pub inactive_fields: usize,
    pub layers: usize,
    pub texture_roles: usize,
}

/// Typed runtime look layer/value/mask/texture-role document (G4-1).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RuntimeLookDocument {
    /// [`RUNTIME_LOOK_SCHEMA`].
    pub schema: String,
    /// Source asset name (for traceability only).
    pub asset_name: String,
    pub layers: Vec<RuntimeLookLayer>,
    pub texture_roles: Vec<RuntimeLookTextureRole>,
    /// Every leaf field of the parsed look actively represented in a layer,
    /// mask, or texture role (sorted, unique).
    pub active_fields: Vec<String>,
    /// Every other leaf field of the parsed look (context/metadata/etc.);
    /// tracked so the active report partitions the spec losslessly.
    pub inactive_fields: Vec<String>,
    pub coverage: RuntimeLookCoverage,
    pub unavailable: Vec<RuntimeLookUnavailable>,
}

impl RuntimeLookDocument {
    /// Finds a layer by stable id.
    #[must_use]
    pub fn layer(&self, id: &str) -> Option<&RuntimeLookLayer> {
        self.layers.iter().find(|layer| layer.id == id)
    }

    /// Number of layers in one family.
    #[must_use]
    pub fn family_layer_count(&self, family: RuntimeLookFamily) -> usize {
        self.layers
            .iter()
            .filter(|layer| layer.family == family)
            .count()
    }

    /// Per-family count of unique source fields represented by its layers
    /// (values + authored mask fields).
    #[must_use]
    pub fn family_field_counts(&self) -> Vec<(RuntimeLookFamily, usize)> {
        let mut families = BTreeMap::<RuntimeLookFamily, BTreeSet<String>>::new();
        for layer in &self.layers {
            let set = families.entry(layer.family).or_default();
            for field in &layer.source_fields {
                set.insert(field.clone());
            }
            if let Some(mask) = &layer.mask
                && let Some(source) = &mask.source_path
            {
                set.insert(source.clone());
            }
        }
        families
            .into_iter()
            .map(|(family, fields)| (family, fields.len()))
            .collect()
    }

    /// True when `path` is one of the active runtime fields.
    #[must_use]
    pub fn is_active(&self, path: &str) -> bool {
        self.active_fields.iter().any(|field| field == path)
    }
}

fn is_color_object(object: &serde_json::Map<String, Value>) -> bool {
    object.len() == 4
        && ["r", "g", "b", "a"]
            .iter()
            .all(|key| object.get(*key).is_some_and(Value::is_number))
}

fn value_from_json(value: &Value) -> Option<RuntimeLookValue> {
    match value {
        Value::Bool(flag) => Some(RuntimeLookValue::Bool(*flag)),
        Value::Number(number) => {
            if let Some(integer) = number.as_i64()
                && let Ok(integer) = i32::try_from(integer)
            {
                return Some(RuntimeLookValue::Integer(integer));
            }
            number
                .as_f64()
                .map(|float| RuntimeLookValue::Scalar(float as f32))
        }
        Value::String(text) => Some(RuntimeLookValue::Text(text.clone())),
        Value::Object(object) if is_color_object(object) => {
            Some(RuntimeLookValue::Color(RgbaColor {
                r: object["r"].as_f64()? as f32,
                g: object["g"].as_f64()? as f32,
                b: object["b"].as_f64()? as f32,
                a: object["a"].as_f64()? as f32,
            }))
        }
        _ => None,
    }
}

/// Collects typed leaf values and their source paths from a JSON value.
fn collect_values(
    relative: &str,
    source_prefix: &str,
    value: &Value,
    values: &mut BTreeMap<String, RuntimeLookValue>,
    source_fields: &mut Vec<String>,
) {
    if let Value::Object(object) = value {
        if !is_color_object(object) {
            for (key, child) in object {
                let relative = if relative.is_empty() {
                    key.clone()
                } else {
                    format!("{relative}.{key}")
                };
                collect_values(&relative, &source_prefix, child, values, source_fields);
            }
            return;
        }
    }
    if let Some(value) = value_from_json(value) {
        values.insert(relative.to_string(), value);
        source_fields.push(format!("{source_prefix}.{relative}"));
    }
}

fn make_layer(
    id: &str,
    family: RuntimeLookFamily,
    source_prefix: &str,
    value: &Value,
) -> RuntimeLookLayer {
    let mut values = BTreeMap::new();
    let mut source_fields = Vec::new();
    collect_values("", source_prefix, value, &mut values, &mut source_fields);
    source_fields.sort();
    source_fields.dedup();
    RuntimeLookLayer {
        id: id.to_string(),
        family,
        values,
        mask: None,
        texture_roles: Vec::new(),
        source_fields,
    }
}

fn skip_object_keys(value: &Value, skipped: &[&str]) -> Value {
    let mut value = value.clone();
    if let Value::Object(object) = &mut value {
        for key in skipped {
            object.remove(*key);
        }
    }
    value
}

fn flatten_paths(value: &Value, prefix: &str, out: &mut BTreeSet<String>) {
    match value {
        Value::Object(object) if !is_color_object(object) => {
            for (key, child) in object {
                let path = if prefix.is_empty() {
                    key.clone()
                } else {
                    format!("{prefix}.{key}")
                };
                flatten_paths(child, &path, out);
            }
        }
        _ => {
            if !prefix.is_empty() {
                out.insert(prefix.to_string());
            }
        }
    }
}

fn as_value<T: Serialize>(value: &T) -> Value {
    serde_json::to_value(value).unwrap_or(Value::Null)
}

fn accent_layer(accents: &Value, region: &str) -> Option<RuntimeLookLayer> {
    let region_value = accents.get(region)?;
    let mut layer = make_layer(
        &format!("accents.{region}"),
        RuntimeLookFamily::Accents,
        &format!("skin_settings.accents.{region}"),
        region_value,
    );
    layer.mask = Some(RuntimeLookMask {
        kind: "accent_region".to_string(),
        selector: region.to_string(),
        source_path: None,
    });
    Some(layer)
}

fn eye_layers(
    eyes: &Value,
    side_key: &str,
    side_label: &str,
    family: RuntimeLookFamily,
    part: &str,
) -> Option<RuntimeLookLayer> {
    let value = eyes.get(side_key)?.get(part)?;
    let mut layer = make_layer(
        &format!("eye_{side_label}.{part}"),
        family,
        &format!("eyes_settings.{side_key}.{part}"),
        value,
    );
    layer.mask = Some(RuntimeLookMask {
        kind: "eye_side".to_string(),
        selector: side_label.to_string(),
        source_path: None,
    });
    if part == "iris"
        && let Some(pattern) = layer.values.get("pattern").and_then(|value| match value {
            RuntimeLookValue::Text(text) => Some(text.clone()),
            _ => None,
        })
    {
        layer.mask = Some(RuntimeLookMask {
            kind: "iris_pattern".to_string(),
            selector: pattern,
            source_path: Some(format!("eyes_settings.{side_key}.iris.pattern")),
        });
    }
    Some(layer)
}

impl MhpkgLookSpec {
    /// Builds the typed runtime look document (G4-1 production path).
    ///
    /// This is the typed layer/value/mask/texture-role consumer for the parsed
    /// look. The legacy [`MhpkgLookSpec::to_skin_complexion_params`] shortcut
    /// (freckle density only) is kept solely for compatibility and is not
    /// called by this document.
    #[must_use]
    pub fn to_runtime_look(&self) -> RuntimeLookDocument {
        RuntimeLookDocument::from_spec(self)
    }
}

impl RuntimeLookDocument {
    /// Builds the typed runtime look document from a parsed [`MhpkgLookSpec`].
    #[must_use]
    pub fn from_spec(spec: &MhpkgLookSpec) -> Self {
        let mut layers = Vec::new();
        let mut texture_roles = Vec::new();
        let mut active = BTreeSet::new();

        // --- skin surface + nails -------------------------------------------
        let skin_json = as_value(&spec.skin_settings.skin);
        let nail_keys = [
            "fingernail_tint_color",
            "fingernail_tint_intensity",
            "fingernail_metallic",
            "fingernail_roughness",
            "toenail_tint_color",
            "toenail_tint_intensity",
            "toenail_metallic",
            "toenail_roughness",
        ];
        let surface_json = skip_object_keys(&skin_json, &nail_keys);
        layers.push(make_layer(
            "skin.base",
            RuntimeLookFamily::Skin,
            "skin_settings.skin",
            &surface_json,
        ));
        let fingernail = skip_object_keys(&as_value(&spec.skin_settings.skin), &nail_keys[4..]);
        let mut fingernail_layer = make_layer(
            "nails.fingernail",
            RuntimeLookFamily::Nails,
            "skin_settings.skin",
            &skip_object_keys(
                &fingernail,
                &[
                    "u",
                    "v",
                    "show_top_underwear",
                    "body_texture_index",
                    "face_texture_index",
                    "roughness",
                    "palm_lightness",
                    "palm_tint",
                    "palm_cavity_darkness",
                ],
            ),
        );
        fingernail_layer.id = "nails.fingernail".to_string();
        layers.push(fingernail_layer);
        let toenail_layer = make_layer(
            "nails.toenail",
            RuntimeLookFamily::Nails,
            "skin_settings.skin",
            &skip_object_keys(
                &as_value(&spec.skin_settings.skin),
                &[
                    "u",
                    "v",
                    "show_top_underwear",
                    "body_texture_index",
                    "face_texture_index",
                    "roughness",
                    "palm_lightness",
                    "palm_tint",
                    "palm_cavity_darkness",
                    "fingernail_tint_color",
                    "fingernail_tint_intensity",
                    "fingernail_metallic",
                    "fingernail_roughness",
                ],
            ),
        );
        layers.push(toenail_layer);

        // --- freckles (mask kept in the mask slot) --------------------------
        let freckles_json = as_value(&spec.skin_settings.freckles);
        let freckles = make_layer(
            "freckles",
            RuntimeLookFamily::Freckles,
            "skin_settings.freckles",
            &skip_object_keys(&freckles_json, &["mask"]),
        );
        let mut freckles = freckles;
        freckles.mask = Some(RuntimeLookMask {
            kind: "freckle_mask".to_string(),
            selector: spec.skin_settings.freckles.mask.clone(),
            source_path: Some("skin_settings.freckles.mask".to_string()),
        });
        freckles
            .source_fields
            .push("skin_settings.freckles.mask".to_string());
        freckles.source_fields.sort();
        freckles.source_fields.dedup();
        layers.push(freckles);

        // --- accents ---------------------------------------------------------
        let accents_json = as_value(&spec.skin_settings.accents);
        for region in [
            "scalp",
            "forehead",
            "nose",
            "under_eye",
            "cheeks",
            "lips",
            "chin",
            "ears",
        ] {
            if let Some(layer) = accent_layer(&accents_json, region) {
                layers.push(layer);
            }
        }

        // --- makeup ----------------------------------------------------------
        let makeup_json = as_value(&spec.makeup_settings);
        for (id, key) in [
            ("makeup.foundation", "foundation"),
            ("makeup.eyes", "eyes"),
            ("makeup.blush", "blush"),
            ("makeup.lips", "lips"),
        ] {
            let Some(value) = makeup_json.get(key) else {
                continue;
            };
            let mut layer = make_layer(
                id,
                RuntimeLookFamily::Makeup,
                &format!("makeup_settings.{key}"),
                value,
            );
            if let Some(Value::String(label)) = value.get("type") {
                layer.mask = Some(RuntimeLookMask {
                    kind: "makeup_type".to_string(),
                    selector: label.clone(),
                    source_path: Some(format!("makeup_settings.{key}.type")),
                });
            }
            layers.push(layer);
        }

        // --- eyes ------------------------------------------------------------
        let eyes_json = as_value(&spec.eyes_settings);
        for (side_label, side_key) in [("left", "eye_left"), ("right", "eye_right")] {
            if let Some(layer) = eye_layers(
                &eyes_json,
                side_key,
                side_label,
                RuntimeLookFamily::EyeIris,
                "iris",
            ) {
                layers.push(layer);
            }
            if let Some(layer) = eye_layers(
                &eyes_json,
                side_key,
                side_label,
                RuntimeLookFamily::EyePupil,
                "pupil",
            ) {
                layers.push(layer);
            }
            if let Some(layer) = eye_layers(
                &eyes_json,
                side_key,
                side_label,
                RuntimeLookFamily::EyeCornea,
                "cornea",
            ) {
                layers.push(layer);
            }
            if let Some(layer) = eye_layers(
                &eyes_json,
                side_key,
                side_label,
                RuntimeLookFamily::EyeSclera,
                "sclera",
            ) {
                layers.push(layer);
            }
        }

        // --- eyelashes + teeth ----------------------------------------------
        let head_json = as_value(&spec.head_model_settings);
        if let Some(value) = head_json.get("eyelashes") {
            let mut layer = make_layer(
                "eyelashes",
                RuntimeLookFamily::Eyelashes,
                "head_model_settings.eyelashes",
                value,
            );
            if let Some(Value::String(label)) = value.get("type") {
                layer.mask = Some(RuntimeLookMask {
                    kind: "eyelash_type".to_string(),
                    selector: label.clone(),
                    source_path: Some("head_model_settings.eyelashes.type".to_string()),
                });
            }
            layers.push(layer);
        }
        if let Some(value) = head_json.get("teeth") {
            layers.push(make_layer(
                "teeth",
                RuntimeLookFamily::Teeth,
                "head_model_settings.teeth",
                value,
            ));
        }

        // --- texture roles ---------------------------------------------------
        let resolutions = as_value(&spec.skin_settings.desired_texture_sources_resolutions);
        for (field, id) in [
            ("face_albedo", "face.albedo"),
            ("face_normal", "face.normal"),
            ("face_cavity", "face.cavity"),
            ("face_animated_maps", "face.animated_maps"),
            ("body_albedo", "body.albedo"),
            ("body_normal", "body.normal"),
            ("body_cavity", "body.cavity"),
            ("body_masks", "body.masks"),
        ] {
            let resolution = resolutions
                .get(field)
                .and_then(Value::as_str)
                .map(str::to_string);
            texture_roles.push(RuntimeLookTextureRole {
                id: id.to_string(),
                kind: RuntimeLookTextureRoleKind::RequestedResolution,
                value: resolution,
                enabled: true,
                source_fields: vec![format!(
                    "skin_settings.desired_texture_sources_resolutions.{field}"
                )],
            });
        }
        let overrides = as_value(
            &spec
                .skin_settings
                .texture_material_overrides
                .texture_overrides,
        );
        let overrides_enabled = spec
            .skin_settings
            .texture_material_overrides
            .enable_texture_overrides;
        for (side, prefix) in [("face", "face"), ("body", "body")] {
            let Some(map) = overrides.get(prefix).and_then(Value::as_object) else {
                continue;
            };
            for (label, value) in map {
                let path = value.as_str().map(str::to_string);
                texture_roles.push(RuntimeLookTextureRole {
                    id: format!("{side}.override.{label}"),
                    kind: RuntimeLookTextureRoleKind::ExplicitOverride,
                    enabled: overrides_enabled && path.is_some(),
                    value: path,
                    source_fields: vec![format!(
                        "skin_settings.texture_material_overrides.texture_overrides.{prefix}.{label}"
                    )],
                });
            }
        }

        // active fields = layer values + masks + texture role source fields
        for layer in &layers {
            for source in &layer.source_fields {
                active.insert(source.clone());
            }
            if let Some(mask) = &layer.mask
                && let Some(source) = &mask.source_path
            {
                active.insert(source.clone());
            }
        }
        for role in &texture_roles {
            for source in &role.source_fields {
                active.insert(source.clone());
            }
        }

        let mut all = BTreeSet::new();
        flatten_paths(&as_value(spec), "", &mut all);
        let inactive: Vec<String> = all
            .iter()
            .filter(|path| !active.contains(*path))
            .cloned()
            .collect();
        let active_fields: Vec<String> = active.iter().cloned().collect();
        let coverage = RuntimeLookCoverage {
            authored_fields: all.len(),
            active_fields: active_fields.len(),
            inactive_fields: inactive.len(),
            layers: layers.len(),
            texture_roles: texture_roles.len(),
        };

        Self {
            schema: RUNTIME_LOOK_SCHEMA.to_string(),
            asset_name: spec.asset.name.clone(),
            layers,
            texture_roles,
            active_fields,
            inactive_fields: inactive,
            coverage,
            unavailable: vec![
                RuntimeLookUnavailable {
                    group: "tears".to_string(),
                    reason: "MhpkgLookSpec / the MC Tina look JSON has no authored tear or \
                             tearline field; only the authored eye layers exist. No value is \
                             invented."
                        .to_string(),
                },
                RuntimeLookUnavailable {
                    group: "wetness".to_string(),
                    reason: "MhpkgLookSpec / the MC Tina look JSON has no authored wetness field; \
                             SkinComplexionParams::sweat_amount (default 0.0) has no source value \
                             here. No value is invented."
                        .to_string(),
                },
            ],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mhpkg_look::MhpkgLookSpec;
    use std::path::PathBuf;

    fn mc_tina_look() -> Option<MhpkgLookSpec> {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../port_mounts/persona-mc-tina-look.json");
        if !path.is_file() {
            eprintln!(
                "skipping runtime look test: {} is absent (git-ignored MC Tina look fixture)",
                path.display()
            );
            return None;
        }
        let json = std::fs::read_to_string(&path).ok()?;
        Some(MhpkgLookSpec::from_json_str(&json).expect("parse MC Tina look fixture"))
    }

    fn collect_json_leaves(value: &Value, prefix: &str, out: &mut BTreeSet<String>) {
        match value {
            Value::Object(map) if !is_color_object(map) => {
                for (key, child) in map {
                    let path = if prefix.is_empty() {
                        key.clone()
                    } else {
                        format!("{prefix}.{key}")
                    };
                    collect_json_leaves(child, &path, out);
                }
            }
            _ => {
                if !prefix.is_empty() {
                    out.insert(prefix.to_string());
                }
            }
        }
    }

    #[test]
    fn mc_tina_runtime_look_has_typed_layers_masks_texture_roles_and_lossless_tracking() {
        let Some(look) = mc_tina_look() else {
            return;
        };
        let document = look.to_runtime_look();
        assert_eq!(document.schema, RUNTIME_LOOK_SCHEMA);
        assert_eq!(document.asset_name, "MC_Tina");

        // layer inventory
        let families = [
            (RuntimeLookFamily::Skin, 1usize),
            (RuntimeLookFamily::Nails, 2),
            (RuntimeLookFamily::Freckles, 1),
            (RuntimeLookFamily::Accents, 8),
            (RuntimeLookFamily::Makeup, 4),
            (RuntimeLookFamily::EyeIris, 2),
            (RuntimeLookFamily::EyePupil, 2),
            (RuntimeLookFamily::EyeCornea, 2),
            (RuntimeLookFamily::EyeSclera, 2),
            (RuntimeLookFamily::Eyelashes, 1),
            (RuntimeLookFamily::Teeth, 1),
        ];
        for (family, count) in families {
            assert_eq!(
                document.family_layer_count(family),
                count,
                "layer count for {}",
                family.name()
            );
        }
        assert_eq!(document.layers.len(), 26);
        assert_eq!(document.texture_roles.len(), 13);

        // exact typed values (no clamping or defaulting)
        let skin = document.layer("skin.base").unwrap();
        assert_eq!(
            skin.values.get("roughness"),
            Some(&RuntimeLookValue::Scalar(look.skin_settings.skin.roughness))
        );
        assert_eq!(
            skin.values.get("palm_tint"),
            Some(&RuntimeLookValue::Scalar(look.skin_settings.skin.palm_tint))
        );
        assert_eq!(
            skin.values.get("show_top_underwear"),
            Some(&RuntimeLookValue::Bool(
                look.skin_settings.skin.show_top_underwear
            ))
        );
        let fingernail = document.layer("nails.fingernail").unwrap();
        assert_eq!(
            fingernail.values.get("fingernail_tint_color"),
            Some(&RuntimeLookValue::Color(
                look.skin_settings.skin.fingernail_tint_color
            ))
        );
        assert_eq!(
            fingernail.values.get("fingernail_metallic"),
            Some(&RuntimeLookValue::Scalar(
                look.skin_settings.skin.fingernail_metallic
            ))
        );
        let toenail = document.layer("nails.toenail").unwrap();
        assert_eq!(
            toenail.values.get("toenail_roughness"),
            Some(&RuntimeLookValue::Scalar(
                look.skin_settings.skin.toenail_roughness
            ))
        );

        // masks
        let freckles = document.layer("freckles").unwrap();
        assert_eq!(
            freckles.mask.as_ref().map(|mask| mask.selector.as_str()),
            Some(look.skin_settings.freckles.mask.as_str())
        );
        assert_eq!(freckles.mask.as_ref().unwrap().kind, "freckle_mask");
        assert_eq!(
            freckles.values.get("density"),
            Some(&RuntimeLookValue::Scalar(
                look.skin_settings.freckles.density
            ))
        );
        let nose = document.layer("accents.nose").unwrap();
        assert_eq!(nose.mask.as_ref().unwrap().selector, "nose");
        assert_eq!(
            nose.values.get("redness"),
            Some(&RuntimeLookValue::Scalar(
                look.skin_settings.accents.nose.redness
            ))
        );
        let eye_makeup = document.layer("makeup.eyes").unwrap();
        assert_eq!(
            eye_makeup.mask.as_ref().map(|mask| mask.selector.as_str()),
            Some(look.makeup_settings.eyes.r#type.as_str())
        );
        assert_eq!(
            eye_makeup.values.get("opacity"),
            Some(&RuntimeLookValue::Scalar(look.makeup_settings.eyes.opacity))
        );
        let iris = document.layer("eye_left.iris").unwrap();
        assert_eq!(iris.mask.as_ref().unwrap().selector, "Iris006");
        assert_eq!(
            iris.values.get("pattern"),
            Some(&RuntimeLookValue::Text("Iris006".to_string()))
        );
        assert_eq!(
            document
                .layer("eye_right.sclera")
                .unwrap()
                .mask
                .as_ref()
                .unwrap()
                .selector,
            "right"
        );
        assert_eq!(
            document
                .layer("eyelashes")
                .unwrap()
                .mask
                .as_ref()
                .unwrap()
                .selector,
            "LongCurl"
        );
        assert_eq!(
            document.layer("teeth").unwrap().values.get("teeth_color"),
            Some(&RuntimeLookValue::Color(
                look.head_model_settings.teeth.teeth_color
            ))
        );

        // texture roles: 8 resolution roles + 5 MC Tina explicit overrides
        let face_albedo = document
            .texture_roles
            .iter()
            .find(|role| role.id == "face.albedo")
            .unwrap();
        assert_eq!(
            face_albedo.kind,
            RuntimeLookTextureRoleKind::RequestedResolution
        );
        assert_eq!(face_albedo.value.as_deref(), Some("Res4k"));
        let chest_normal = document
            .texture_roles
            .iter()
            .find(|role| role.id == "body.override.Chest_Normal")
            .unwrap();
        assert_eq!(
            chest_normal.kind,
            RuntimeLookTextureRoleKind::ExplicitOverride
        );
        assert_eq!(
            chest_normal.value.as_deref(),
            Some("/Game/Tina/Tex/Body/2.2")
        );
        assert!(chest_normal.enabled);
        let head_override = document
            .texture_roles
            .iter()
            .find(|role| role.id == "face.override.Basecolor")
            .unwrap();
        assert_eq!(
            head_override.value.as_deref(),
            Some("/Game/Tina/Tex/head/Head.Head")
        );

        // active report: representative fields from every required family
        for path in [
            "skin_settings.skin.roughness",
            "skin_settings.skin.fingernail_metallic",
            "skin_settings.freckles.strength",
            "skin_settings.accents.nose.redness",
            "makeup_settings.eyes.opacity",
            "eyes_settings.eye_left.iris.pattern",
            "eyes_settings.eye_right.sclera.vascularity_coverage",
            "head_model_settings.teeth.teeth_color",
            "head_model_settings.eyelashes.melanin",
            "skin_settings.desired_texture_sources_resolutions.face_albedo",
            "skin_settings.texture_material_overrides.texture_overrides.face.Basecolor",
        ] {
            assert!(document.is_active(path), "expected active field {path}");
        }
        assert!(!document.is_active("viewport_settings.camera_frame"));
        assert!(!document.is_active("assembly_settings.archive_name"));
        assert!(!document.is_active("asset.name"));

        // lossless partition of every leaf of the serialized spec
        let mut all_leaves = BTreeSet::new();
        collect_json_leaves(&serde_json::to_value(&look).unwrap(), "", &mut all_leaves);
        let active: BTreeSet<String> = document.active_fields.iter().cloned().collect();
        let inactive: BTreeSet<String> = document.inactive_fields.iter().cloned().collect();
        assert_eq!(active.len(), document.active_fields.len());
        assert_eq!(inactive.len(), document.inactive_fields.len());
        assert!(active.is_disjoint(&inactive));
        assert_eq!(&active | &inactive, all_leaves);
        assert_eq!(document.coverage.authored_fields, all_leaves.len());
        assert_eq!(document.coverage.active_fields, active.len());
        assert_eq!(document.coverage.inactive_fields, inactive.len());
        assert_eq!(document.coverage.layers, document.layers.len());
        assert_eq!(
            document.coverage.texture_roles,
            document.texture_roles.len()
        );
        assert!(active.len() > 150, "only {} active fields", active.len());

        // unavailable families are explicit, never defaulted
        let unavailable: BTreeSet<&str> = document
            .unavailable
            .iter()
            .map(|entry| entry.group.as_str())
            .collect();
        assert_eq!(unavailable, BTreeSet::from(["tears", "wetness"]));
        for entry in &document.unavailable {
            assert!(entry.reason.contains("no authored"));
        }

        // serialized document round-trips exactly
        let json = serde_json::to_string(&document).unwrap();
        let back: RuntimeLookDocument = serde_json::from_str(&json).unwrap();
        assert_eq!(back, document);

        eprintln!(
            "RUNTIME_LOOK_COVERAGE authored={} active={} inactive={} layers={} texture_roles={}",
            document.coverage.authored_fields,
            document.coverage.active_fields,
            document.coverage.inactive_fields,
            document.coverage.layers,
            document.coverage.texture_roles,
        );
        eprintln!(
            "RUNTIME_LOOK_FAMILIES {:?}",
            document
                .family_field_counts()
                .into_iter()
                .map(|(family, count)| (family.name(), count))
                .collect::<Vec<_>>()
        );
    }

    #[test]
    fn legacy_complexion_shortcut_remains_distinct_from_the_runtime_look_document() {
        let Some(look) = mc_tina_look() else {
            return;
        };
        let document = look.to_runtime_look();
        // The old shortcut still leaves everything but freckle density at
        // defaults; the production runtime document carries the full set.
        let legacy = look.to_skin_complexion_params();
        assert!(
            (legacy.freckle_density - look.skin_settings.freckles.density.clamp(0.0, 1.0)).abs()
                < 1e-7
        );
        assert_eq!(legacy.melanin, 0.25);
        assert!(document.is_active("skin_settings.skin.roughness"));
        assert!(document.is_active("makeup_settings.lips.opacity"));
        assert!(document.layer("skin.base").unwrap().values.len() >= 9);
    }

    #[test]
    fn runtime_look_preview_params_and_summary_track_exactly_what_preview_can_apply() {
        let Some(look) = mc_tina_look() else {
            return;
        };
        let document = look.to_runtime_look();
        let params = document.preview_params();
        assert_eq!(
            params.skin_roughness,
            Some(look.skin_settings.skin.roughness)
        );
        assert_eq!(
            params.freckle_density,
            Some(look.skin_settings.freckles.density)
        );
        let accents = &look.skin_settings.accents;
        let mean = (accents.scalp.redness
            + accents.forehead.redness
            + accents.nose.redness
            + accents.under_eye.redness
            + accents.cheeks.redness
            + accents.lips.redness
            + accents.chin.redness
            + accents.ears.redness)
            / 8.0;
        assert!(
            (params.accent_redness_mean.unwrap() - mean).abs() < 1e-6,
            "accent mean"
        );
        assert_eq!(
            params.foundation_linear_rgb,
            Some([
                look.makeup_settings.foundation.color.r,
                look.makeup_settings.foundation.color.g,
                look.makeup_settings.foundation.color.b,
            ])
        );
        assert_eq!(
            params.foundation_intensity,
            Some(look.makeup_settings.foundation.intensity)
        );

        let summary = document.preview_summary();
        assert_eq!(summary.applied_source_fields.len(), 12);
        assert_eq!(summary.applied.len(), 4);
        assert_eq!(summary.active_fields, 158);
        assert_eq!(summary.unsupported_source_fields.len(), 146);
        assert_eq!(summary.unsupported_by_family.values().sum::<usize>(), 146);
        assert!(
            summary
                .applied_source_fields
                .iter()
                .any(|field| field == "skin_settings.skin.roughness")
        );
        assert!(
            summary
                .applied_source_fields
                .iter()
                .any(|field| field == "skin_settings.freckles.density")
        );
        assert!(
            summary
                .applied_source_fields
                .iter()
                .any(|field| field == "makeup_settings.foundation.color")
        );
        assert!(
            summary
                .applied_source_fields
                .iter()
                .filter(|field| field.ends_with(".redness"))
                .count()
                == 8
        );
        assert!(
            !summary
                .unsupported_source_fields
                .contains(&"skin_settings.skin.roughness".to_string())
        );
        assert_eq!(summary.unavailable_groups, ["tears", "wetness"]);
        assert!(summary.summary_line().contains("applied 4/158"));
        assert!(summary.unsupported_by_family.contains_key("texture_roles"));
        eprintln!(
            "RUNTIME_LOOK_PREVIEW_SUMMARY {:?}",
            summary.unsupported_by_family
        );
    }
}

/// Preview-applicable subset derived from active [`RuntimeLookDocument`] layers.
///
/// These are the authored values that the existing Persona skin preview can
/// honestly consume: it has one skin surface tile (no region/makeup/eye/teeth
/// masks). Everything else stays in the typed document and is reported as
/// unsupported by [`RuntimeLookDocument::preview_summary`] — no value is
/// invented or silently defaulted here.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct RuntimeLookPreviewParams {
    /// `skin_settings.skin.roughness` -> `PersonaSkinSurfaceSpec::base_roughness`
    /// (the preview consumer clamps to `[0, 1]`).
    pub skin_roughness: Option<f32>,
    /// `skin_settings.freckles.density` -> `SkinComplexionParams::freckle_density`.
    pub freckle_density: Option<f32>,
    /// Mean of the eight `skin_settings.accents.*.redness` values ->
    /// `SkinComplexionParams::hemoglobin_flush` and
    /// `PersonaSkinSurfaceSpec::base_flush` (region masks collapse to one
    /// global preview value; documented approximation).
    pub accent_redness_mean: Option<f32>,
    /// `makeup_settings.foundation.color` linear RGB when
    /// `apply_foundation == true`. The preview blends it into its one
    /// `PersonaSkinAlbedoSwatch::base_linear_rgb` by `foundation_intensity`.
    pub foundation_linear_rgb: Option<[f32; 3]>,
    /// `makeup_settings.foundation.intensity`.
    pub foundation_intensity: Option<f32>,
}

impl RuntimeLookPreviewParams {
    /// Builds the preview-only parameter subset from the document's active
    /// layer values. Missing layers simply stay `None`.
    #[must_use]
    pub fn from_document(document: &RuntimeLookDocument) -> Self {
        let skin_roughness = document
            .layer("skin.base")
            .and_then(|layer| layer.values.get("roughness"))
            .and_then(RuntimeLookValue::as_f32);
        let freckle_density = document
            .layer("freckles")
            .and_then(|layer| layer.values.get("density"))
            .and_then(RuntimeLookValue::as_f32);
        let accent_redness: Vec<f32> = document
            .layers
            .iter()
            .filter(|layer| layer.family == RuntimeLookFamily::Accents)
            .filter_map(|layer| {
                layer
                    .values
                    .get("redness")
                    .and_then(RuntimeLookValue::as_f32)
            })
            .collect();
        let accent_redness_mean = if accent_redness.is_empty() {
            None
        } else {
            Some(accent_redness.iter().sum::<f32>() / accent_redness.len() as f32)
        };
        let foundation = document.layer("makeup.foundation");
        let apply_foundation = foundation
            .and_then(|layer| layer.values.get("apply_foundation"))
            .is_some_and(|value| matches!(value, RuntimeLookValue::Bool(true)));
        let foundation_linear_rgb = if apply_foundation {
            foundation
                .and_then(|layer| layer.values.get("color"))
                .and_then(|value| match value {
                    RuntimeLookValue::Color(color) => Some([color.r, color.g, color.b]),
                    _ => None,
                })
        } else {
            None
        };
        let foundation_intensity = if apply_foundation {
            foundation
                .and_then(|layer| layer.values.get("intensity"))
                .and_then(RuntimeLookValue::as_f32)
        } else {
            None
        };
        Self {
            skin_roughness,
            freckle_density,
            accent_redness_mean,
            foundation_linear_rgb,
            foundation_intensity,
        }
    }

    /// True when no authored preview parameter is present (the default
    /// preview must then use the legacy defaults unchanged).
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.skin_roughness.is_none()
            && self.freckle_density.is_none()
            && self.accent_redness_mean.is_none()
            && self.foundation_linear_rgb.is_none()
            && self.foundation_intensity.is_none()
    }
}

/// Exact report of what a preview consumer can apply from the document.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct RuntimeLookPreviewSummary {
    /// Source field paths that feed a typed preview parameter.
    pub applied_source_fields: Vec<String>,
    /// Human-readable `source -> consumer` mapping lines.
    pub applied: Vec<String>,
    /// Active source paths that have no supported preview application.
    pub unsupported_source_fields: Vec<String>,
    /// Number of unsupported active fields per look family.
    pub unsupported_by_family: BTreeMap<String, usize>,
    /// Groups reported unavailable by the document (`tears`, `wetness`).
    pub unavailable_groups: Vec<String>,
    pub active_fields: usize,
}

impl RuntimeLookPreviewSummary {
    /// One-line summary suitable for a Studio status label.
    #[must_use]
    pub fn summary_line(&self) -> String {
        format!(
            "RuntimeLook preview params: applied {}/{} active fields ({} source fields); \
             unsupported {} active fields; unavailable: {}",
            self.applied.len(),
            self.active_fields,
            self.applied_source_fields.len(),
            self.unsupported_source_fields.len(),
            self.unavailable_groups.join(", "),
        )
    }
}

impl RuntimeLookDocument {
    /// The preview-applicable parameter subset (see [`RuntimeLookPreviewParams`]).
    #[must_use]
    pub fn preview_params(&self) -> RuntimeLookPreviewParams {
        RuntimeLookPreviewParams::from_document(self)
    }

    /// Exact report of what the preview consumer applies and what it does not.
    #[must_use]
    pub fn preview_summary(&self) -> RuntimeLookPreviewSummary {
        let params = self.preview_params();
        let mut applied_sources = BTreeSet::new();
        let mut applied = Vec::new();
        if params.skin_roughness.is_some() {
            applied_sources.insert("skin_settings.skin.roughness".to_string());
            applied.push(
                "skin_settings.skin.roughness -> PersonaSkinSurfaceSpec.base_roughness".to_string(),
            );
        }
        if params.freckle_density.is_some() {
            applied_sources.insert("skin_settings.freckles.density".to_string());
            applied.push(
                "skin_settings.freckles.density -> SkinComplexionParams.freckle_density"
                    .to_string(),
            );
        }
        if params.accent_redness_mean.is_some() {
            for layer in &self.layers {
                if layer.family == RuntimeLookFamily::Accents
                    && layer.values.contains_key("redness")
                {
                    for source in &layer.source_fields {
                        if source.ends_with(".redness") {
                            applied_sources.insert(source.clone());
                        }
                    }
                }
            }
            applied.push(
                "skin_settings.accents.*.redness (mean) -> SkinComplexionParams.hemoglobin_flush \
                 + PersonaSkinSurfaceSpec.base_flush"
                    .to_string(),
            );
        }
        if params.foundation_linear_rgb.is_some() {
            applied_sources.insert("makeup_settings.foundation.color".to_string());
            applied_sources.insert("makeup_settings.foundation.intensity".to_string());
            applied.push(
                "makeup_settings.foundation.color + .intensity -> \
                 PersonaSkinAlbedoSwatch.base_linear_rgb blend"
                    .to_string(),
            );
        }
        let applied_source_fields: Vec<String> = applied_sources.iter().cloned().collect();
        let unsupported_source_fields: Vec<String> = self
            .active_fields
            .iter()
            .filter(|field| !applied_sources.contains(*field))
            .cloned()
            .collect();
        let mut unsupported_by_family: BTreeMap<String, usize> = BTreeMap::new();
        for layer in &self.layers {
            let mut count = 0usize;
            for field in &layer.source_fields {
                if !applied_sources.contains(field) {
                    count += 1;
                }
            }
            if count > 0 {
                *unsupported_by_family
                    .entry(layer.family.name().to_string())
                    .or_insert(0) += count;
            }
        }
        // texture-role fields are structural recipe metadata, not preview params
        let role_only = self
            .texture_roles
            .iter()
            .flat_map(|role| role.source_fields.iter())
            .filter(|field| !applied_sources.contains(*field))
            .count();
        if role_only > 0 {
            *unsupported_by_family
                .entry("texture_roles".to_string())
                .or_insert(0) += role_only;
        }
        RuntimeLookPreviewSummary {
            applied_source_fields,
            applied,
            unsupported_source_fields,
            unsupported_by_family,
            unavailable_groups: self
                .unavailable
                .iter()
                .map(|entry| entry.group.clone())
                .collect(),
            active_fields: self.active_fields.len(),
        }
    }
}
