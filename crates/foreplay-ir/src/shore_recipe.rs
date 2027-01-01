// SPDX-License-Identifier: MPL-2.0
//! Saved Neptune shoreline authoring intent (`foreplay-ir`).
//!
//! The recipe is durable data stored as the `neptune_shore_recipe` node property.
//! A live field snapshot is a separate, read-only value (`ShoreInspection`):
//! Neptune's water authority and the terrain field own the runtime numbers,
//! while this module only carries the authored controls and a stable identity.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::{EditorCommand, IrNode, IrValue};

pub const SHORE_RECIPE_VERSION: u32 = 1;
/// Suggested class for a dedicated authored shore domain node. Any node may
/// carry the recipe property; the selected node is its binding anchor.
pub const SHORE_RECIPE_CLASS: &str = "NeptuneShoreNode";
/// Node property key used by `EditorCommand::SetProperty`.
pub const SHORE_RECIPE_PROPERTY: &str = "neptune_shore_recipe";

/// Default footprint: the 48 × 32 m review site at the 0.4 m T3/S0 grid.
pub const SHORE_DEFAULT_BOUNDS_MIN_XZ_M: [f32; 2] = [-24.0, -16.0];
pub const SHORE_DEFAULT_BOUNDS_MAX_XZ_M: [f32; 2] = [24.0, 16.0];
pub const SHORE_DEFAULT_RESOLUTION: [u16; 2] = [120, 80];

pub const SHORE_MAX_RESOLUTION_AXIS: u16 = 1024;
pub const SHORE_MAX_DOMAIN_CELLS: u32 = 262_144;
pub const SHORE_MAX_DOMAIN_SPAN_M: f32 = 1024.0;
pub const SHORE_MIN_CELL_SIZE_M: f32 = 0.05;
pub const SHORE_MAX_CELL_SIZE_M: f32 = 16.0;
pub const SHORE_MIN_RETENTION_SCALE: f32 = 0.25;
pub const SHORE_MAX_RETENTION_SCALE: f32 = 4.0;
pub const SHORE_MIN_FOAM_AGING_S: f32 = 0.25;
pub const SHORE_MAX_FOAM_AGING_S: f32 = 600.0;
pub const SHORE_MAX_ID_BYTES: usize = 64;
pub const SHORE_MAX_LABEL_BYTES: usize = 96;
pub const SHORE_MAX_BUDGET_NOTES_BYTES: usize = 512;
/// Keeps every integer JSON field representable as an `IrValue::I64`.
pub const SHORE_MAX_REVISION: u64 = i64::MAX as u64;
pub const SHORE_MAX_SEED: u64 = i64::MAX as u64;

/// One authored shoreline support. All biases are 0..1, retention scales
/// multiply the field's time constants, and the domain rect is world-space
/// metres (X and Z) partitioned into `resolution[0] × resolution[1]` cells.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ShoreRecipe {
    pub version: u32,
    /// Monotonic authoring revision; every accepted commit increments it.
    pub revision: u64,
    /// Neptune water domain this shoreline support belongs to.
    pub domain_id: String,
    /// Human-readable support label shown in the builder.
    pub label: String,
    /// World-space minimum X/Z corner of the support, in metres.
    pub bounds_min_xz_m: [f32; 2],
    /// World-space maximum X/Z corner of the support, in metres.
    pub bounds_max_xz_m: [f32; 2],
    /// Cells along +X and +Z.
    pub resolution: [u16; 2],
    pub wet: ShoreWetControls,
    pub foam: ShoreFoamControls,
    pub sediment: ShoreSedimentControls,
    pub enabled: ShoreEnabledFlags,
    /// Free-form budget note for the authoring review (bounded text).
    pub budget_notes: String,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ShoreWetControls {
    /// Overall wetting bias, 0 (dry) .. 1 (saturated).
    pub wetting_bias: f32,
    /// Additive bias for the fast surface film, 0..1.
    pub film_bias: f32,
    /// Additive bias for the slow pore-water field, 0..1.
    pub pore_bias: f32,
    /// Multiplies the film drying/retention time constant.
    pub film_retention_scale: f32,
    /// Multiplies the pore drying/retention time constant.
    pub pore_retention_scale: f32,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ShoreFoamControls {
    /// Foam source strength at breaking/contact, 0..1.
    pub source: f32,
    /// Additive foam density bias, 0..1.
    pub density_bias: f32,
    /// How strongly foam stays with the surface film, 0..1.
    pub film_adhesion: f32,
    /// Stable seed for authored foam patches.
    pub seed: u64,
    /// Foam lifetime in seconds.
    pub aging_s: f32,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ShoreSedimentControls {
    /// Sediment packing/support strength, 0..1.
    pub packing_strength: f32,
    /// Erosion strength, 0..1. Disabled by default.
    pub erosion_strength: f32,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ShoreEnabledFlags {
    pub film: bool,
    pub pores: bool,
    pub foam: bool,
    pub packing: bool,
    pub erosion: bool,
}

impl Default for ShoreRecipe {
    fn default() -> Self {
        Self {
            version: SHORE_RECIPE_VERSION,
            revision: 1,
            domain_id: "surf-cove".into(),
            label: "Surf Cove shore".into(),
            bounds_min_xz_m: SHORE_DEFAULT_BOUNDS_MIN_XZ_M,
            bounds_max_xz_m: SHORE_DEFAULT_BOUNDS_MAX_XZ_M,
            resolution: SHORE_DEFAULT_RESOLUTION,
            wet: ShoreWetControls::default(),
            foam: ShoreFoamControls::default(),
            sediment: ShoreSedimentControls::default(),
            enabled: ShoreEnabledFlags::default(),
            budget_notes: String::new(),
        }
    }
}

impl Default for ShoreWetControls {
    fn default() -> Self {
        Self {
            wetting_bias: 0.5,
            film_bias: 0.35,
            pore_bias: 0.25,
            film_retention_scale: 1.0,
            pore_retention_scale: 1.0,
        }
    }
}

impl Default for ShoreFoamControls {
    fn default() -> Self {
        Self {
            source: 0.45,
            density_bias: 0.25,
            film_adhesion: 0.5,
            seed: 1,
            aging_s: 6.0,
        }
    }
}

impl Default for ShoreSedimentControls {
    fn default() -> Self {
        Self {
            packing_strength: 0.35,
            erosion_strength: 0.15,
        }
    }
}

impl Default for ShoreEnabledFlags {
    fn default() -> Self {
        Self {
            film: true,
            pores: true,
            foam: true,
            packing: true,
            // Erosion changes sediment; keep it off until an author enables it.
            erosion: false,
        }
    }
}

/// Read-only values sampled from the shared Neptune/terrain field at an
/// inspection point. Not authored, and not stored in `ShoreRecipe`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ShoreInspection {
    pub domain_id: String,
    /// Revision of the persistent field that produced these numbers.
    pub revision: u64,
    pub depth_m: f32,
    /// Estimated water table, same datum as depth, in metres.
    pub water_table_m: f32,
    pub flow_speed_mps: f32,
    /// Breaking intensity, 0..1.
    pub breaking: f32,
    /// Fast surface film wetness, 0..1.
    pub film: f32,
    /// Slow pore-water saturation, 0..1.
    pub pore: f32,
    /// Foam density, 0..1.
    pub foam_density: f32,
    pub foam_age_s: f32,
    /// Sediment packing, 0..1.
    pub packing: f32,
}

impl Default for ShoreInspection {
    fn default() -> Self {
        Self {
            domain_id: String::new(),
            revision: 0,
            depth_m: 0.0,
            water_table_m: 0.0,
            flow_speed_mps: 0.0,
            breaking: 0.0,
            film: 0.0,
            pore: 0.0,
            foam_density: 0.0,
            foam_age_s: 0.0,
            packing: 0.0,
        }
    }
}

impl ShoreInspection {
    pub fn validate(&self) -> Result<(), String> {
        bounded_text(
            "inspection.domain_id",
            &self.domain_id,
            SHORE_MAX_ID_BYTES,
            true,
            false,
        )?;
        if self.revision > SHORE_MAX_REVISION {
            return Err("inspection revision is out of range".into());
        }
        bounded("depth_m", self.depth_m, 0.0, 1000.0)?;
        bounded("water_table_m", self.water_table_m, -10_000.0, 10_000.0)?;
        bounded("flow_speed_mps", self.flow_speed_mps, 0.0, 100.0)?;
        bounded("breaking", self.breaking, 0.0, 1.0)?;
        bounded("film", self.film, 0.0, 1.0)?;
        bounded("pore", self.pore, 0.0, 1.0)?;
        bounded("foam_density", self.foam_density, 0.0, 1.0)?;
        bounded("foam_age_s", self.foam_age_s, 0.0, 3600.0)?;
        bounded("packing", self.packing, 0.0, 1.0)
    }
}

/// Accepted next revision plus the exact command that writes it.
#[derive(Clone, Debug, PartialEq)]
pub struct ShoreCommitPlan {
    pub recipe: ShoreRecipe,
    pub command: EditorCommand,
}

impl ShoreRecipe {
    /// Checks finite values, bounded domain rect/resolution and field ranges.
    pub fn validate(&self) -> Result<(), String> {
        if self.version != SHORE_RECIPE_VERSION {
            return Err(format!(
                "unsupported Neptune shore recipe version {}",
                self.version
            ));
        }
        if self.revision == 0 || self.revision > SHORE_MAX_REVISION {
            return Err(format!(
                "revision must be between 1 and {SHORE_MAX_REVISION}"
            ));
        }
        if self.domain_id.is_empty()
            || self.domain_id.len() > SHORE_MAX_ID_BYTES
            || !self
                .domain_id
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.' | ':'))
        {
            return Err(format!(
                "domain_id must be 1–{SHORE_MAX_ID_BYTES} ASCII identifier bytes ([A-Za-z0-9_.:-])"
            ));
        }
        bounded_text("label", &self.label, SHORE_MAX_LABEL_BYTES, true, false)?;
        bounded_text(
            "budget_notes",
            &self.budget_notes,
            SHORE_MAX_BUDGET_NOTES_BYTES,
            true,
            true,
        )?;
        for value in self
            .bounds_min_xz_m
            .iter()
            .chain(self.bounds_max_xz_m.iter())
        {
            bounded("domain bounds", *value, -1_000_000.0, 1_000_000.0)?;
        }
        let [rx, rz] = self.resolution;
        if rx == 0 || rz == 0 || rx > SHORE_MAX_RESOLUTION_AXIS || rz > SHORE_MAX_RESOLUTION_AXIS {
            return Err(format!(
                "resolution must be 1–{SHORE_MAX_RESOLUTION_AXIS} cells on each axis"
            ));
        }
        if u32::from(rx) * u32::from(rz) > SHORE_MAX_DOMAIN_CELLS {
            return Err(format!(
                "domain needs more than {SHORE_MAX_DOMAIN_CELLS} cells"
            ));
        }
        for axis in 0..2 {
            let span = self.bounds_max_xz_m[axis] - self.bounds_min_xz_m[axis];
            if !(span > 0.0 && span <= SHORE_MAX_DOMAIN_SPAN_M) {
                return Err(format!(
                    "domain span on axis {axis} must be > 0 and ≤ {SHORE_MAX_DOMAIN_SPAN_M} m"
                ));
            }
            let cells = f32::from(self.resolution[axis]);
            let cell = span / cells;
            if !(SHORE_MIN_CELL_SIZE_M..=SHORE_MAX_CELL_SIZE_M).contains(&cell) {
                return Err(format!(
                    "cell size on axis {axis} must be between {SHORE_MIN_CELL_SIZE_M} and {SHORE_MAX_CELL_SIZE_M} m"
                ));
            }
        }

        bounded("wetting_bias", self.wet.wetting_bias, 0.0, 1.0)?;
        bounded("film_bias", self.wet.film_bias, 0.0, 1.0)?;
        bounded("pore_bias", self.wet.pore_bias, 0.0, 1.0)?;
        bounded(
            "film_retention_scale",
            self.wet.film_retention_scale,
            SHORE_MIN_RETENTION_SCALE,
            SHORE_MAX_RETENTION_SCALE,
        )?;
        bounded(
            "pore_retention_scale",
            self.wet.pore_retention_scale,
            SHORE_MIN_RETENTION_SCALE,
            SHORE_MAX_RETENTION_SCALE,
        )?;

        bounded("foam.source", self.foam.source, 0.0, 1.0)?;
        bounded("foam.density_bias", self.foam.density_bias, 0.0, 1.0)?;
        bounded("foam.film_adhesion", self.foam.film_adhesion, 0.0, 1.0)?;
        bounded(
            "foam.aging_s",
            self.foam.aging_s,
            SHORE_MIN_FOAM_AGING_S,
            SHORE_MAX_FOAM_AGING_S,
        )?;
        if self.foam.seed > SHORE_MAX_SEED {
            return Err(format!("foam.seed must be at most {SHORE_MAX_SEED}"));
        }

        bounded("packing_strength", self.sediment.packing_strength, 0.0, 1.0)?;
        bounded("erosion_strength", self.sediment.erosion_strength, 0.0, 1.0)
    }

    /// World-space X/Z footprint, in metres.
    pub fn footprint_m(&self) -> [f32; 2] {
        [
            self.bounds_max_xz_m[0] - self.bounds_min_xz_m[0],
            self.bounds_max_xz_m[1] - self.bounds_min_xz_m[1],
        ]
    }

    /// Actual cell size along X and Z, in metres. A zero resolution axis reads 0.
    pub fn cell_size_xz_m(&self) -> [f32; 2] {
        let span = self.footprint_m();
        [
            if self.resolution[0] == 0 {
                0.0
            } else {
                span[0] / f32::from(self.resolution[0])
            },
            if self.resolution[1] == 0 {
                0.0
            } else {
                span[1] / f32::from(self.resolution[1])
            },
        ]
    }

    pub fn cell_count(&self) -> u32 {
        u32::from(self.resolution[0]) * u32::from(self.resolution[1])
    }

    fn canonical_copy(&self) -> Self {
        fn clean(value: &mut f32) {
            if *value == 0.0 {
                *value = 0.0;
            }
        }
        let mut recipe = self.clone();
        for value in recipe
            .bounds_min_xz_m
            .iter_mut()
            .chain(recipe.bounds_max_xz_m.iter_mut())
        {
            clean(value);
        }
        clean(&mut recipe.wet.wetting_bias);
        clean(&mut recipe.wet.film_bias);
        clean(&mut recipe.wet.pore_bias);
        clean(&mut recipe.wet.film_retention_scale);
        clean(&mut recipe.wet.pore_retention_scale);
        clean(&mut recipe.foam.source);
        clean(&mut recipe.foam.density_bias);
        clean(&mut recipe.foam.film_adhesion);
        clean(&mut recipe.foam.aging_s);
        clean(&mut recipe.sediment.packing_strength);
        clean(&mut recipe.sediment.erosion_strength);
        recipe
    }

    /// Deterministic, compact JSON for this validated recipe.
    pub fn stable_json(&self) -> Result<String, String> {
        self.validate()?;
        serde_json::to_string(&self.canonical_copy())
            .map_err(|error| format!("Neptune shore recipe JSON: {error}"))
    }

    /// Stable FNV-1a 64-bit digest over [`Self::stable_json`].
    pub fn stable_hash(&self) -> Result<u64, String> {
        let json = self.stable_json()?;
        let mut hash = 0xcbf2_9ce4_8422_2325_u64;
        for byte in json.as_bytes() {
            hash ^= u64::from(*byte);
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
        Ok(hash)
    }

    pub fn stable_hash_hex(&self) -> Result<String, String> {
        self.stable_hash().map(|hash| format!("{hash:016x}"))
    }

    /// Encodes the validated recipe as a JSON-shaped `IrValue::Map` for a node property.
    pub fn to_value(&self) -> Result<IrValue, String> {
        self.validate()?;
        let json = serde_json::to_value(self.canonical_copy())
            .map_err(|error| format!("Neptune shore recipe encoding: {error}"))?;
        json_to_ir_value(json)
    }

    /// Decodes a node property value. Missing fields take their defaults;
    /// unknown fields and out-of-range values are rejected.
    pub fn from_value(value: &IrValue) -> Result<Self, String> {
        let json = ir_value_to_json(value)?;
        let recipe: Self = serde_json::from_value(json)
            .map_err(|error| format!("Neptune shore recipe decode: {error}"))?;
        recipe.validate()?;
        Ok(recipe)
    }

    /// Reads the durable recipe from a node, failing on a malformed or stale schema.
    pub fn from_node(node: &IrNode) -> Result<Option<Self>, String> {
        node.properties
            .get(SHORE_RECIPE_PROPERTY)
            .map(Self::from_value)
            .transpose()
    }

    /// Validates this draft as the next revision over the loaded snapshot and
    /// builds the invertible `SetProperty` command. `self.revision` is replaced
    /// with the accepted next revision, and `loaded_value` must still equal the
    /// node's current property (including `None` for a brand-new binding).
    pub fn plan_commit(
        &self,
        node: &IrNode,
        loaded_value: Option<&IrValue>,
    ) -> Result<ShoreCommitPlan, String> {
        let current = node.properties.get(SHORE_RECIPE_PROPERTY);
        if current != loaded_value {
            return Err(format!(
                "stale shore recipe on node '{}' ({:?}): reload from the node before committing",
                node.name, node.id
            ));
        }
        let base_revision = match current {
            Some(value) => Self::from_value(value)?.revision,
            None => 0,
        };
        let mut recipe = self.clone();
        recipe.revision = base_revision
            .checked_add(1)
            .filter(|revision| *revision <= SHORE_MAX_REVISION)
            .ok_or_else(|| "Neptune shore recipe revision limit reached".to_owned())?;
        recipe.validate()?;
        let command = EditorCommand::SetProperty {
            node_id: node.id,
            key: SHORE_RECIPE_PROPERTY.into(),
            old_value: current.cloned(),
            new_value: Some(recipe.to_value()?),
        };
        Ok(ShoreCommitPlan { recipe, command })
    }

    /// Convenience wrapper around [`Self::plan_commit`] when only the command is needed.
    pub fn commit_command(
        &self,
        node: &IrNode,
        loaded_value: Option<&IrValue>,
    ) -> Result<EditorCommand, String> {
        self.plan_commit(node, loaded_value)
            .map(|plan| plan.command)
    }
}

fn bounded(label: &str, value: f32, min: f32, max: f32) -> Result<(), String> {
    if !value.is_finite() {
        return Err(format!("{label} must be finite"));
    }
    if (min..=max).contains(&value) {
        Ok(())
    } else {
        Err(format!("{label} must be between {min} and {max}"))
    }
}

fn bounded_text(
    label: &str,
    text: &str,
    max_bytes: usize,
    allow_empty: bool,
    allow_newlines: bool,
) -> Result<(), String> {
    if text.len() > max_bytes {
        return Err(format!("{label} must be at most {max_bytes} bytes"));
    }
    if !allow_empty && text.trim().is_empty() {
        return Err(format!("{label} must not be empty"));
    }
    if text
        .chars()
        .any(|c| c.is_control() && !(allow_newlines && c == '\n'))
    {
        return Err(format!("{label} must not contain control characters"));
    }
    Ok(())
}

const MAX_SHORE_VALUE_DEPTH: usize = 128;

fn json_to_ir_value(value: serde_json::Value) -> Result<IrValue, String> {
    json_to_ir_value_bounded(value, 0)
}

fn json_to_ir_value_bounded(value: serde_json::Value, depth: usize) -> Result<IrValue, String> {
    Ok(match value {
        serde_json::Value::Null => IrValue::Nil,
        serde_json::Value::Bool(flag) => IrValue::Bool(flag),
        serde_json::Value::Number(number) => {
            if let Some(integer) = number.as_i64() {
                IrValue::I64(integer)
            } else if let Some(float) = number.as_f64() {
                if !float.is_finite() {
                    return Err("Neptune shore recipe numbers must be finite".into());
                }
                IrValue::F64(float)
            } else {
                return Err("Neptune shore recipe number is not representable".into());
            }
        }
        serde_json::Value::String(text) => IrValue::String(text),
        serde_json::Value::Array(items) => {
            if depth >= MAX_SHORE_VALUE_DEPTH {
                return Err(format!(
                    "Neptune shore recipe nesting depth exceeded (limit: {MAX_SHORE_VALUE_DEPTH})"
                ));
            }
            IrValue::Array(
                items
                    .into_iter()
                    .map(|item| json_to_ir_value_bounded(item, depth + 1))
                    .collect::<Result<_, _>>()?,
            )
        }
        serde_json::Value::Object(fields) => {
            if depth >= MAX_SHORE_VALUE_DEPTH {
                return Err(format!(
                    "Neptune shore recipe nesting depth exceeded (limit: {MAX_SHORE_VALUE_DEPTH})"
                ));
            }
            IrValue::Map(
                fields
                    .into_iter()
                    .map(|(key, value)| Ok((key, json_to_ir_value_bounded(value, depth + 1)?)))
                    .collect::<Result<BTreeMap<_, _>, String>>()?,
            )
        }
    })
}

fn ir_value_to_json(value: &IrValue) -> Result<serde_json::Value, String> {
    ir_value_to_json_bounded(value, 0)
}

fn ir_value_to_json_bounded(value: &IrValue, depth: usize) -> Result<serde_json::Value, String> {
    use serde_json::Value as Json;

    fn number(value: f64) -> Result<Json, String> {
        serde_json::Number::from_f64(value)
            .map(Json::Number)
            .ok_or_else(|| "Neptune shore recipe numbers must be finite".to_owned())
    }
    fn floats(values: &[f32]) -> Result<Json, String> {
        Ok(Json::Array(
            values
                .iter()
                .map(|value| number(f64::from(*value)))
                .collect::<Result<_, _>>()?,
        ))
    }

    Ok(match value {
        IrValue::Nil => Json::Null,
        IrValue::Bool(flag) => Json::Bool(*flag),
        IrValue::I64(integer) => Json::Number((*integer).into()),
        IrValue::F64(float) => number(*float)?,
        IrValue::String(text) | IrValue::NodePath(text) | IrValue::ResourcePath(text) => {
            Json::String(text.clone())
        }
        IrValue::Vec2(values) => floats(values)?,
        IrValue::Vec3(values) => floats(values)?,
        IrValue::Quat(values) | IrValue::Color(values) => floats(values)?,
        IrValue::Array(items) => {
            if depth >= MAX_SHORE_VALUE_DEPTH {
                return Err(format!(
                    "Neptune shore recipe nesting depth exceeded (limit: {MAX_SHORE_VALUE_DEPTH})"
                ));
            }
            Json::Array(
                items
                    .iter()
                    .map(|item| ir_value_to_json_bounded(item, depth + 1))
                    .collect::<Result<_, _>>()?,
            )
        }
        IrValue::Map(fields) => {
            if depth >= MAX_SHORE_VALUE_DEPTH {
                return Err(format!(
                    "Neptune shore recipe nesting depth exceeded (limit: {MAX_SHORE_VALUE_DEPTH})"
                ));
            }
            Json::Object(
                fields
                    .iter()
                    .map(|(key, value)| Ok((key.clone(), ir_value_to_json_bounded(value, depth + 1)?)))
                    .collect::<Result<serde_json::Map<_, _>, String>>()?,
            )
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{IrError, IrScene};

    fn node(id: u32, name: &str) -> IrNode {
        IrNode {
            id: crate::NodeId::new(id, 1).unwrap(),
            name: name.into(),
            class_name: "Node3D".into(),
            parent: None,
            instance_scene: None,
            properties: BTreeMap::new(),
            groups: Vec::new(),
        }
    }

    #[test]
    fn default_recipe_validates_and_roundtrips_through_ir_value() {
        let recipe = ShoreRecipe::default();
        recipe.validate().unwrap();
        assert_eq!(recipe.cell_size_xz_m(), [0.4, 0.4]);
        assert_eq!(recipe.cell_count(), 9_600);
        let value = recipe.to_value().unwrap();
        assert!(matches!(value, IrValue::Map(_)));
        assert_eq!(ShoreRecipe::from_value(&value).unwrap(), recipe);
        let json = serde_json::to_string(&recipe).unwrap();
        assert_eq!(serde_json::from_str::<ShoreRecipe>(&json).unwrap(), recipe);
    }

    #[test]
    fn invalid_ranges_and_non_finite_values_are_rejected() {
        let base = ShoreRecipe::default();
        let cases: Vec<(&str, ShoreRecipe)> = vec![
            (
                "wetting_bias",
                ShoreRecipe {
                    wet: ShoreWetControls {
                        wetting_bias: 1.01,
                        ..base.wet.clone()
                    },
                    ..base.clone()
                },
            ),
            (
                "film_bias",
                ShoreRecipe {
                    wet: ShoreWetControls {
                        film_bias: -0.01,
                        ..base.wet.clone()
                    },
                    ..base.clone()
                },
            ),
            (
                "pore_bias",
                ShoreRecipe {
                    wet: ShoreWetControls {
                        pore_bias: 1.5,
                        ..base.wet.clone()
                    },
                    ..base.clone()
                },
            ),
            (
                "film_retention_scale",
                ShoreRecipe {
                    wet: ShoreWetControls {
                        film_retention_scale: 0.1,
                        ..base.wet.clone()
                    },
                    ..base.clone()
                },
            ),
            (
                "pore_retention_scale",
                ShoreRecipe {
                    wet: ShoreWetControls {
                        pore_retention_scale: 5.0,
                        ..base.wet.clone()
                    },
                    ..base.clone()
                },
            ),
            (
                "foam.source",
                ShoreRecipe {
                    foam: ShoreFoamControls {
                        source: 1.25,
                        ..base.foam.clone()
                    },
                    ..base.clone()
                },
            ),
            (
                "foam.aging_s",
                ShoreRecipe {
                    foam: ShoreFoamControls {
                        aging_s: 0.0,
                        ..base.foam.clone()
                    },
                    ..base.clone()
                },
            ),
            (
                "packing_strength",
                ShoreRecipe {
                    sediment: ShoreSedimentControls {
                        packing_strength: f32::NAN,
                        ..base.sediment.clone()
                    },
                    ..base.clone()
                },
            ),
            (
                "erosion_strength",
                ShoreRecipe {
                    sediment: ShoreSedimentControls {
                        erosion_strength: 2.0,
                        ..base.sediment.clone()
                    },
                    ..base.clone()
                },
            ),
            (
                "domain bounds",
                ShoreRecipe {
                    bounds_max_xz_m: [24.0, 16.0],
                    bounds_min_xz_m: [24.0, -16.0],
                    ..base.clone()
                },
            ),
            (
                "domain span",
                ShoreRecipe {
                    bounds_max_xz_m: [1024.0, 16.0],
                    ..base.clone()
                },
            ),
            (
                "resolution",
                ShoreRecipe {
                    resolution: [0, 80],
                    ..base.clone()
                },
            ),
            (
                "cells",
                ShoreRecipe {
                    resolution: [1024, 1024],
                    ..base.clone()
                },
            ),
            (
                "cell size",
                ShoreRecipe {
                    resolution: [1, 1],
                    ..base.clone()
                },
            ),
            (
                "version",
                ShoreRecipe {
                    version: 2,
                    ..base.clone()
                },
            ),
            (
                "revision",
                ShoreRecipe {
                    revision: 0,
                    ..base.clone()
                },
            ),
            (
                "domain_id",
                ShoreRecipe {
                    domain_id: " ".into(),
                    ..base.clone()
                },
            ),
            (
                "label",
                ShoreRecipe {
                    label: "x".repeat(SHORE_MAX_LABEL_BYTES + 1),
                    ..base.clone()
                },
            ),
            (
                "budget_notes",
                ShoreRecipe {
                    budget_notes: "x".repeat(SHORE_MAX_BUDGET_NOTES_BYTES + 1),
                    ..base.clone()
                },
            ),
            (
                "seed",
                ShoreRecipe {
                    foam: ShoreFoamControls {
                        seed: SHORE_MAX_SEED + 1,
                        ..base.foam.clone()
                    },
                    ..base.clone()
                },
            ),
            (
                "NaN bound",
                ShoreRecipe {
                    bounds_min_xz_m: [f32::NAN, -16.0],
                    ..base.clone()
                },
            ),
            (
                "infinite bound",
                ShoreRecipe {
                    bounds_max_xz_m: [f32::INFINITY, 16.0],
                    ..base.clone()
                },
            ),
        ];
        for (label, recipe) in cases {
            let error = recipe.validate().expect_err(label).to_lowercase();
            assert!(!error.is_empty(), "{label} needs an error");
            assert!(
                recipe.to_value().is_err(),
                "{label} must not encode into a node property"
            );
        }
        assert!(ShoreRecipe::default().validate().is_ok());
    }

    #[test]
    fn stable_json_and_hash_are_deterministic_and_change_with_content() {
        let recipe = ShoreRecipe::default();
        let json_a = recipe.stable_json().unwrap();
        let json_b = recipe.clone().stable_json().unwrap();
        assert_eq!(json_a, json_b);
        assert_eq!(
            recipe.stable_hash().unwrap(),
            recipe.clone().stable_hash().unwrap()
        );
        // Pinned so an accidental schema/serialization change is caught.
        assert_eq!(recipe.stable_hash_hex().unwrap(), "5591b106205af7d2");
        let parsed: ShoreRecipe = serde_json::from_str(&json_a).unwrap();
        assert_eq!(parsed.stable_hash().unwrap(), recipe.stable_hash().unwrap());

        let changed = ShoreRecipe {
            wet: ShoreWetControls {
                wetting_bias: 0.51,
                ..recipe.wet.clone()
            },
            ..recipe.clone()
        };
        assert_ne!(
            changed.stable_hash().unwrap(),
            recipe.stable_hash().unwrap()
        );
        let negative_zero = ShoreRecipe {
            wet: ShoreWetControls {
                film_bias: -0.0,
                ..recipe.wet.clone()
            },
            ..recipe.clone()
        };
        let positive_zero = ShoreRecipe {
            wet: ShoreWetControls {
                film_bias: 0.0,
                ..recipe.wet.clone()
            },
            ..recipe.clone()
        };
        assert_eq!(
            negative_zero.stable_json().unwrap(),
            positive_zero.stable_json().unwrap()
        );
    }

    #[test]
    fn old_recipe_json_with_missing_fields_takes_defaults() {
        let legacy = r#"{
            "version": 1,
            "revision": 4,
            "domain_id": "surf-cove",
            "bounds_min_xz_m": [-4.0, -3.0],
            "bounds_max_xz_m": [4.0, 3.0],
            "resolution": [20, 15]
        }"#;
        let recipe: ShoreRecipe = serde_json::from_str(legacy).unwrap();
        assert_eq!(recipe.revision, 4);
        assert_eq!(recipe.wet, ShoreWetControls::default());
        assert_eq!(recipe.foam, ShoreFoamControls::default());
        assert_eq!(recipe.sediment, ShoreSedimentControls::default());
        assert_eq!(recipe.enabled, ShoreEnabledFlags::default());
        assert_eq!(recipe.label, ShoreRecipe::default().label);
        assert_eq!(recipe.budget_notes, "");
        recipe.validate().unwrap();

        let minimal = IrValue::Map(BTreeMap::from([
            ("version".into(), IrValue::I64(1)),
            ("revision".into(), IrValue::I64(2)),
            ("domain_id".into(), IrValue::String("surf-cove".into())),
        ]));
        let decoded = ShoreRecipe::from_value(&minimal).unwrap();
        assert_eq!(decoded.version, SHORE_RECIPE_VERSION);
        assert_eq!(decoded.revision, 2);
        assert_eq!(decoded.resolution, SHORE_DEFAULT_RESOLUTION);
        assert_eq!(decoded.wet, ShoreWetControls::default());

        let typo = serde_json::json!({"version": 1, "wettng_bias": 0.4});
        assert!(serde_json::from_value::<ShoreRecipe>(typo).is_err());
    }

    #[test]
    fn commit_plan_roundtrips_readback_undo_and_rejects_stale_revision() {
        let mut scene = IrScene::new("ShoreTest");
        let first_id = crate::NodeId::new(1, 1).unwrap();
        let second_id = crate::NodeId::new(2, 1).unwrap();
        crate::EditorCommand::InsertNode {
            node: node(1, "Shore domain"),
        }
        .apply(&mut scene)
        .unwrap();
        crate::EditorCommand::InsertNode {
            node: node(2, "Other node"),
        }
        .apply(&mut scene)
        .unwrap();
        let before = scene.clone();

        let draft = ShoreRecipe {
            revision: 1,
            foam: ShoreFoamControls {
                seed: 77,
                aging_s: 12.5,
                ..ShoreFoamControls::default()
            },
            ..ShoreRecipe::default()
        };
        let plan = draft.plan_commit(&scene.nodes[&first_id], None).unwrap();
        assert_eq!(plan.recipe.revision, 1);
        assert!(matches!(
            &plan.command,
            EditorCommand::SetProperty {
                node_id,
                key,
                old_value: None,
                new_value: Some(_)
            } if *node_id == first_id && key == SHORE_RECIPE_PROPERTY
        ));
        plan.command.apply(&mut scene).unwrap();
        let node = &scene.nodes[&first_id];
        assert_eq!(
            ShoreRecipe::from_node(node).unwrap(),
            Some(plan.recipe.clone())
        );
        assert!(
            ShoreRecipe::from_node(&scene.nodes[&second_id])
                .unwrap()
                .is_none()
        );
        let planned_value = match &plan.command {
            EditorCommand::SetProperty {
                new_value: Some(value),
                ..
            } => value.clone(),
            other => panic!("unexpected shore commit command: {other:?}"),
        };
        assert_eq!(node.properties[SHORE_RECIPE_PROPERTY], planned_value);

        // The exact inverse restores the old scene, and the accepted recipe can be
        // reopened from `.fscn` text without changing the committed value.
        let reopened = IrScene::from_fscn_str(&scene.to_fscn_string()).unwrap();
        assert_eq!(
            ShoreRecipe::from_node(&reopened.nodes[&first_id]).unwrap(),
            Some(plan.recipe.clone())
        );
        plan.command.inverse().apply(&mut scene).unwrap();
        assert_eq!(scene, before);

        // Commit again; a stale draft loaded from revision 1 must not write revision 3.
        plan.command.apply(&mut scene).unwrap();
        let loaded_after_first = scene.nodes[&first_id].clone();
        let second = ShoreRecipe {
            label: "Surf Cove shore, revision 2".into(),
            ..draft.clone()
        };
        let second_plan = second
            .plan_commit(
                &loaded_after_first,
                loaded_after_first.properties.get(SHORE_RECIPE_PROPERTY),
            )
            .unwrap();
        assert_eq!(second_plan.recipe.revision, 2);
        second_plan.command.apply(&mut scene).unwrap();
        let stale_draft = ShoreRecipe {
            label: "Stale edit".into(),
            ..draft.clone()
        };
        let error = stale_draft
            .plan_commit(&scene.nodes[&first_id], Some(&draft.to_value().unwrap()))
            .unwrap_err();
        assert!(error.contains("stale"), "{error}");
        assert_eq!(
            ShoreRecipe::from_node(&scene.nodes[&first_id])
                .unwrap()
                .unwrap()
                .label,
            "Surf Cove shore, revision 2"
        );

        // IR authority also rejects a stale old_value and an invalid new_value.
        let current_value = scene.nodes[&first_id].properties[SHORE_RECIPE_PROPERTY].clone();
        let stale_command = EditorCommand::SetProperty {
            node_id: first_id,
            key: SHORE_RECIPE_PROPERTY.into(),
            old_value: None,
            new_value: Some(current_value.clone()),
        };
        assert!(matches!(
            stale_command.apply(&mut scene),
            Err(IrError::InvalidShoreRecipe(_))
        ));
        let IrValue::Map(mut fields) = current_value.clone() else {
            panic!("shore recipe must be a map");
        };
        let IrValue::Map(wet) = fields.get_mut("wet").unwrap() else {
            panic!("wet controls must be a map");
        };
        wet.insert("wetting_bias".into(), IrValue::F64(2.0));
        let invalid_command = EditorCommand::SetProperty {
            node_id: first_id,
            key: SHORE_RECIPE_PROPERTY.into(),
            old_value: Some(current_value.clone()),
            new_value: Some(IrValue::Map(fields)),
        };
        assert!(matches!(
            invalid_command.apply(&mut scene),
            Err(IrError::InvalidShoreRecipe(_))
        ));
        let invalid_command = EditorCommand::SetProperty {
            node_id: first_id,
            key: SHORE_RECIPE_PROPERTY.into(),
            old_value: Some(current_value.clone()),
            new_value: Some(IrValue::String("not a recipe".into())),
        };
        assert!(matches!(
            invalid_command.apply(&mut scene),
            Err(IrError::InvalidShoreRecipe(_))
        ));
        assert_eq!(
            scene.nodes[&first_id].properties[SHORE_RECIPE_PROPERTY],
            current_value
        );
        assert!(ShoreRecipe::from_node(&scene.nodes[&first_id]).is_ok());
    }

    #[test]
    fn hostile_deep_ir_value_nesting_returns_err_without_stack_overflow() {
        let mut deep_arr = IrValue::I64(1);
        let mut deep_map = IrValue::I64(1);
        for _ in 0..256 {
            deep_arr = IrValue::Array(vec![deep_arr]);
            let mut m = BTreeMap::new();
            m.insert("a".into(), deep_map);
            deep_map = IrValue::Map(m);
        }
        let arr_err = ShoreRecipe::from_value(&deep_arr)
            .expect_err("256-deep array must be rejected cleanly");
        assert!(
            arr_err.contains("nesting depth"),
            "unexpected error: {arr_err}"
        );
        let map_err = ShoreRecipe::from_value(&deep_map)
            .expect_err("256-deep map must be rejected cleanly");
        assert!(
            map_err.contains("nesting depth"),
            "unexpected error: {map_err}"
        );
    }
}
