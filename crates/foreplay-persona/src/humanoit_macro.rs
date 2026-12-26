// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Humanoit's 29 MHR body macros — a **separate** state, not 29 more ids in
//! [`crate::body_controls`].
//!
//! This is the A2 layer from `docs/persona/research/anatomy-research.md`:
//! a small named "body type" vocabulary (`height`, `frame`, `fullness`,
//! `muscle`, torso/leg/arm/head controls) that drives MHR v1.2.2's identity
//! and skeleton parameters through Humanoit's published mapping. It does not
//! touch the 128-control [`crate::body_controls::BodyControlState`] registry,
//! its names, ranges or evaluation path.
//!
//! # Provenance and scope
//!
//! Formula ported from `azakhary/humanoit` at commit
//! `29ef3b4d429ff6211194d36fe369158e784d0e1c`,
//! `src/body/parameters.js` (20 controls active at the MHR parameter layer)
//! and `src/body/pose-data.js` is not needed for the shape-only mapping.
//! `parameters.js` SHA-256:
//! `eb051a46a1129c15a168217407127385e8b2af7069688c8c8cbcd16d41238507`.
//!
//! **This is the parameter-mapping portion of Humanoit's body system only.**
//! Upstream `configure()` also writes six pose parameters for its A-pose
//! (`p[34]`, `p[44]`, `p[51]`, `p[56]`, `p[60]`, `p[65]`); those are *not*
//! ported and stay zero here. Upstream also layers `shape.js` local analytic
//! sculpt fields (chest, forearms, wrists, ankles, foot width, arch, neck
//! width), `headScale`, the forefoot/lip passes and the outer height rescale.
//! Those layers are **not** in this module. Consequently 20 of 29 controls
//! affect the identity/skeleton arrays and **9 do not**:
//! `height` (outer height rescale), `chest`, `ankles`, `footWidth`, `arch`,
//! `forearms`, `wrists`, `neckWidth` (shape.js/forefoot layers), and
//! `headSize` (head scale). The per-control `affects_mhr_parameter_layer`
//! flag records this honestly for UI/tests.
//!
//! Also note that the upstream defaults are `height=173`, all others `0`;
//! they are not a zero delta (`identity[0] = -0.1`). The state reproduces
//! Humanoit's own defaults; the evaluator should not treat a default state as
//! the MHR zero-identity state.
//!
//! The upstream formula can exceed MHR's published skeleton limits (for
//! example `shoulders = 100` gives `scale_shoulder_width = 0.275`, beyond the
//! release limit `±0.2`). This module does **not** clamp those values
//! silently. Use [`crate::mhr_skeleton_limits::MhrSkeletonLimitPolicy`] to
//! gate them explicitly (the opt-in shoulder extension is evidence-backed by
//! `docs/persona/research/mhr-identity-parity-probe.json`).
//!
//! ## Upstream notice
//!
//! ```text
//! MIT License
//!
//! Copyright (c) 2026 Avetis Zakharyan and Humanoit contributors
//!
//! Permission is hereby granted, free of charge, to any person obtaining a copy
//! of this software and associated documentation files (the "Software"), to deal
//! in the Software without restriction, including without limitation the rights
//! to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
//! copies of the Software, and to permit persons to whom the Software is
//! furnished to do so, subject to the following conditions:
//!
//! The above copyright notice and this permission notice shall be included in all
//! copies or substantial portions of the Software.
//!
//! THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
//! IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
//! FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
//! AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
//! LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
//! OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
//! SOFTWARE.
//! ```
//!
//! Humanoit's MIT grant covers its code, not its character models, artwork or
//! third-party assets; no Humanoit asset is copied here.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::fmt;
use std::str::FromStr;

use serde::de::Error as _;
use serde::{Deserialize, Deserializer, Serialize};

/// Versioned wire schema for a serialized [`HumanoitMacroState`].
pub const HUMANOIT_BODY_MACRO_SCHEMA: &str = "foreplay.persona.humanoit-body-macro/1";
/// Pinned upstream Humanoit revision this mapping was read from.
pub const HUMANOIT_BODY_MACRO_REVISION: &str = "29ef3b4d429ff6211194d36fe369158e784d0e1c";
/// Number of controls in Humanoit's `controls` table.
pub const HUMANOIT_BODY_MACRO_COUNT: usize = 29;

/// Identity-coefficient indices this mapping can write (19 of 45).
pub const HUMANOIT_MHR_IDENTITY_INDICES: [usize; 19] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 20, 21, 22, 23, 24, 40,
];

/// Model-parameter indices this mapping can write (12 of 204; all skeleton).
pub const HUMANOIT_MHR_MODEL_INDICES: [usize; 12] =
    [139, 140, 141, 142, 143, 144, 145, 146, 149, 150, 152, 153];

/// UI / documentation grouping, matching the upstream `rows` table.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum HumanoitMacroGroup {
    Body,
    Torso,
    Legs,
    Arms,
    Head,
}

/// One Humanoit MHR body macro.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum HumanoitMacroId {
    #[serde(rename = "height")]
    Height,
    #[serde(rename = "frame")]
    Frame,
    #[serde(rename = "fullness")]
    Fullness,
    #[serde(rename = "muscle")]
    Muscle,
    #[serde(rename = "shoulders")]
    Shoulders,
    #[serde(rename = "chest")]
    Chest,
    #[serde(rename = "bust")]
    Bust,
    #[serde(rename = "waist")]
    Waist,
    #[serde(rename = "hips")]
    Hips,
    #[serde(rename = "seat")]
    Seat,
    #[serde(rename = "depth")]
    Depth,
    #[serde(rename = "torsoLength")]
    TorsoLength,
    #[serde(rename = "legLength")]
    LegLength,
    #[serde(rename = "thighLength")]
    ThighLength,
    #[serde(rename = "thighs")]
    Thighs,
    #[serde(rename = "knees")]
    Knees,
    #[serde(rename = "calves")]
    Calves,
    #[serde(rename = "ankles")]
    Ankles,
    #[serde(rename = "footLength")]
    FootLength,
    #[serde(rename = "footWidth")]
    FootWidth,
    #[serde(rename = "arch")]
    Arch,
    #[serde(rename = "armLength")]
    ArmLength,
    #[serde(rename = "upperArms")]
    UpperArms,
    #[serde(rename = "forearms")]
    Forearms,
    #[serde(rename = "wrists")]
    Wrists,
    #[serde(rename = "handSize")]
    HandSize,
    #[serde(rename = "neckLength")]
    NeckLength,
    #[serde(rename = "neckWidth")]
    NeckWidth,
    #[serde(rename = "headSize")]
    HeadSize,
}

/// Static metadata for one macro (exactly Humanoit's `controls` table).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HumanoitMacroSpec {
    pub id: HumanoitMacroId,
    /// Upstream UI label.
    pub label: &'static str,
    pub group: HumanoitMacroGroup,
    pub min: f32,
    pub max: f32,
    pub step: f32,
    pub default: f32,
    /// Whether this control changes the MHR identity/skeleton arrays in this
    /// parameters-only port (false = handled by another upstream layer).
    pub affects_mhr_parameter_layer: bool,
    /// Why a control is inactive in the parameter layer (None when active).
    pub inactive_reason: Option<&'static str>,
}

const fn body_spec(
    id: HumanoitMacroId,
    label: &'static str,
    group: HumanoitMacroGroup,
) -> HumanoitMacroSpec {
    HumanoitMacroSpec {
        id,
        label,
        group,
        min: -100.0,
        max: 100.0,
        step: 1.0,
        default: 0.0,
        affects_mhr_parameter_layer: true,
        inactive_reason: None,
    }
}

const fn inactive(mut spec: HumanoitMacroSpec, reason: &'static str) -> HumanoitMacroSpec {
    spec.affects_mhr_parameter_layer = false;
    spec.inactive_reason = Some(reason);
    spec
}

const fn height_spec() -> HumanoitMacroSpec {
    let mut spec = body_spec(HumanoitMacroId::Height, "Height", HumanoitMacroGroup::Body);
    spec.min = 145.0;
    spec.max = 210.0;
    spec.default = 173.0;
    spec
}

/// The 29 specs in upstream `controls` order.
pub const HUMANOIT_MACRO_SPECS: [HumanoitMacroSpec; HUMANOIT_BODY_MACRO_COUNT] = [
    inactive(
        height_spec(),
        "handled by the outer uniform height rescale, not MHR parameters",
    ),
    body_spec(HumanoitMacroId::Frame, "Frame", HumanoitMacroGroup::Body),
    body_spec(
        HumanoitMacroId::Fullness,
        "Fullness",
        HumanoitMacroGroup::Body,
    ),
    body_spec(HumanoitMacroId::Muscle, "Muscle", HumanoitMacroGroup::Body),
    body_spec(
        HumanoitMacroId::Shoulders,
        "Shoulder width",
        HumanoitMacroGroup::Torso,
    ),
    inactive(
        body_spec(
            HumanoitMacroId::Chest,
            "Chest width",
            HumanoitMacroGroup::Torso,
        ),
        "handled by the shape.js chest/rib sculpt field",
    ),
    body_spec(HumanoitMacroId::Bust, "Bust", HumanoitMacroGroup::Torso),
    body_spec(HumanoitMacroId::Waist, "Waist", HumanoitMacroGroup::Torso),
    body_spec(
        HumanoitMacroId::Hips,
        "Hip width",
        HumanoitMacroGroup::Torso,
    ),
    body_spec(HumanoitMacroId::Seat, "Seat", HumanoitMacroGroup::Torso),
    body_spec(
        HumanoitMacroId::Depth,
        "Torso depth",
        HumanoitMacroGroup::Torso,
    ),
    body_spec(
        HumanoitMacroId::TorsoLength,
        "Torso length",
        HumanoitMacroGroup::Torso,
    ),
    body_spec(
        HumanoitMacroId::LegLength,
        "Leg length",
        HumanoitMacroGroup::Legs,
    ),
    body_spec(
        HumanoitMacroId::ThighLength,
        "Thigh length",
        HumanoitMacroGroup::Legs,
    ),
    body_spec(HumanoitMacroId::Thighs, "Thighs", HumanoitMacroGroup::Legs),
    body_spec(HumanoitMacroId::Knees, "Knees", HumanoitMacroGroup::Legs),
    body_spec(HumanoitMacroId::Calves, "Calves", HumanoitMacroGroup::Legs),
    inactive(
        body_spec(HumanoitMacroId::Ankles, "Ankles", HumanoitMacroGroup::Legs),
        "handled by the shape.js ankle/calf sculpt field",
    ),
    body_spec(
        HumanoitMacroId::FootLength,
        "Foot length",
        HumanoitMacroGroup::Legs,
    ),
    inactive(
        body_spec(
            HumanoitMacroId::FootWidth,
            "Foot width",
            HumanoitMacroGroup::Legs,
        ),
        "handled by the shape.js foot-width field",
    ),
    inactive(
        body_spec(HumanoitMacroId::Arch, "Arch", HumanoitMacroGroup::Legs),
        "handled by the shape.js arch field",
    ),
    body_spec(
        HumanoitMacroId::ArmLength,
        "Arm length",
        HumanoitMacroGroup::Arms,
    ),
    body_spec(
        HumanoitMacroId::UpperArms,
        "Upper arms",
        HumanoitMacroGroup::Arms,
    ),
    inactive(
        body_spec(
            HumanoitMacroId::Forearms,
            "Forearms",
            HumanoitMacroGroup::Arms,
        ),
        "handled by the shape.js forearm field",
    ),
    inactive(
        body_spec(HumanoitMacroId::Wrists, "Wrists", HumanoitMacroGroup::Arms),
        "handled by the shape.js wrist field",
    ),
    body_spec(
        HumanoitMacroId::HandSize,
        "Hand size",
        HumanoitMacroGroup::Arms,
    ),
    body_spec(
        HumanoitMacroId::NeckLength,
        "Neck length",
        HumanoitMacroGroup::Head,
    ),
    inactive(
        body_spec(
            HumanoitMacroId::NeckWidth,
            "Neck width",
            HumanoitMacroGroup::Head,
        ),
        "handled by the shape.js neck field",
    ),
    inactive(
        body_spec(
            HumanoitMacroId::HeadSize,
            "Head size",
            HumanoitMacroGroup::Head,
        ),
        "handled by the headScale path, not MHR parameters",
    ),
];

impl HumanoitMacroId {
    /// All 29 ids in upstream `controls` order.
    pub const ALL: [Self; HUMANOIT_BODY_MACRO_COUNT] = [
        Self::Height,
        Self::Frame,
        Self::Fullness,
        Self::Muscle,
        Self::Shoulders,
        Self::Chest,
        Self::Bust,
        Self::Waist,
        Self::Hips,
        Self::Seat,
        Self::Depth,
        Self::TorsoLength,
        Self::LegLength,
        Self::ThighLength,
        Self::Thighs,
        Self::Knees,
        Self::Calves,
        Self::Ankles,
        Self::FootLength,
        Self::FootWidth,
        Self::Arch,
        Self::ArmLength,
        Self::UpperArms,
        Self::Forearms,
        Self::Wrists,
        Self::HandSize,
        Self::NeckLength,
        Self::NeckWidth,
        Self::HeadSize,
    ];

    /// Position in the upstream `controls` order / normalized array.
    #[must_use]
    pub const fn index(self) -> usize {
        self as usize
    }

    /// Upstream control id token (e.g. `torsoLength`).
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Height => "height",
            Self::Frame => "frame",
            Self::Fullness => "fullness",
            Self::Muscle => "muscle",
            Self::Shoulders => "shoulders",
            Self::Chest => "chest",
            Self::Bust => "bust",
            Self::Waist => "waist",
            Self::Hips => "hips",
            Self::Seat => "seat",
            Self::Depth => "depth",
            Self::TorsoLength => "torsoLength",
            Self::LegLength => "legLength",
            Self::ThighLength => "thighLength",
            Self::Thighs => "thighs",
            Self::Knees => "knees",
            Self::Calves => "calves",
            Self::Ankles => "ankles",
            Self::FootLength => "footLength",
            Self::FootWidth => "footWidth",
            Self::Arch => "arch",
            Self::ArmLength => "armLength",
            Self::UpperArms => "upperArms",
            Self::Forearms => "forearms",
            Self::Wrists => "wrists",
            Self::HandSize => "handSize",
            Self::NeckLength => "neckLength",
            Self::NeckWidth => "neckWidth",
            Self::HeadSize => "headSize",
        }
    }

    /// Static metadata for this control.
    #[must_use]
    pub const fn spec(self) -> &'static HumanoitMacroSpec {
        &HUMANOIT_MACRO_SPECS[self as usize]
    }
}

impl fmt::Display for HumanoitMacroId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

impl FromStr for HumanoitMacroId {
    type Err = HumanoitMacroError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::ALL
            .into_iter()
            .find(|id| id.name() == s)
            .ok_or_else(|| HumanoitMacroError::UnknownControl(s.to_owned()))
    }
}

/// Errors for the separate macro state.
#[derive(Clone, Debug, PartialEq, thiserror::Error)]
pub enum HumanoitMacroError {
    #[error("humanoit macro `{control}` value {value} is outside [{min}, {max}]")]
    OutOfRange {
        control: &'static str,
        value: f32,
        min: f32,
        max: f32,
    },
    #[error("humanoit macro `{control}` value is not finite")]
    NonFinite { control: &'static str },
    #[error("unsupported humanoit-macro schema `{found}` (expected `{expected}`)")]
    Schema {
        found: String,
        expected: &'static str,
    },
    #[error("unknown humanoit macro control `{0}`")]
    UnknownControl(String),
}

fn default_state_schema() -> String {
    HUMANOIT_BODY_MACRO_SCHEMA.to_owned()
}

/// Sparse validated overrides over Humanoit's 29 body macro defaults.
///
/// This is deliberately a different type from
/// [`crate::body_controls::BodyControlState`]: its names are plain upstream
/// tokens (no `proportions.*` etc), its range is `height 145..210` and the
/// others `−100..100`, and its output is an MHR identity/skeleton parameter
/// pair, not vertex displacements. It is stored beside the 128-control state
/// and must not be merged into it.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct HumanoitMacroState {
    schema: String,
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    values: BTreeMap<HumanoitMacroId, f32>,
}

impl Default for HumanoitMacroState {
    fn default() -> Self {
        Self {
            schema: default_state_schema(),
            values: BTreeMap::new(),
        }
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct HumanoitMacroStateWire {
    #[serde(default = "default_state_schema")]
    schema: String,
    #[serde(default)]
    values: BTreeMap<HumanoitMacroId, f32>,
}

impl<'de> Deserialize<'de> for HumanoitMacroState {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let wire = HumanoitMacroStateWire::deserialize(deserializer)?;
        if wire.schema != HUMANOIT_BODY_MACRO_SCHEMA {
            return Err(D::Error::custom(format!(
                "unsupported humanoit-macro schema `{}` (expected `{HUMANOIT_BODY_MACRO_SCHEMA}`)",
                wire.schema
            )));
        }
        let state = Self {
            schema: wire.schema,
            values: wire.values,
        };
        state.validate().map_err(D::Error::custom)?;
        Ok(state)
    }
}

impl HumanoitMacroState {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// The schema token this state serializes with.
    #[must_use]
    pub fn schema(&self) -> &str {
        &self.schema
    }

    /// Effective value: an override or the upstream default.
    #[must_use]
    pub fn value(&self, id: HumanoitMacroId) -> f32 {
        self.values.get(&id).copied().unwrap_or(id.spec().default)
    }

    /// Whether the control has an explicit override.
    #[must_use]
    pub fn is_overridden(&self, id: HumanoitMacroId) -> bool {
        self.values.contains_key(&id)
    }

    /// Number of explicit overrides.
    #[must_use]
    pub fn override_count(&self) -> usize {
        self.values.len()
    }

    /// Explicit overrides in upstream control order.
    pub fn overrides(&self) -> impl Iterator<Item = (HumanoitMacroId, f32)> + '_ {
        HumanoitMacroId::ALL
            .iter()
            .filter_map(|&id| self.values.get(&id).map(|&value| (id, value)))
    }

    /// Validates the schema and every explicit override.
    pub fn validate(&self) -> Result<(), HumanoitMacroError> {
        if self.schema != HUMANOIT_BODY_MACRO_SCHEMA {
            return Err(HumanoitMacroError::Schema {
                found: self.schema.clone(),
                expected: HUMANOIT_BODY_MACRO_SCHEMA,
            });
        }
        for (&id, &value) in &self.values {
            check_value(id, value)?;
        }
        Ok(())
    }

    /// Sets one override, validating finiteness and the upstream range.
    ///
    /// Setting a value back to the upstream default removes the override.
    pub fn set(&mut self, id: HumanoitMacroId, value: f32) -> Result<(), HumanoitMacroError> {
        check_value(id, value)?;
        if value == id.spec().default {
            self.values.remove(&id);
        } else {
            self.values.insert(id, value);
        }
        Ok(())
    }

    /// Removes one override, restoring the upstream default.
    pub fn reset(&mut self, id: HumanoitMacroId) {
        self.values.remove(&id);
    }

    /// Removes every override.
    pub fn reset_all(&mut self) {
        self.values.clear();
    }

    /// Maps a calibrated [`crate::body_mhr::PersonaBodyPreset`] to a valid
    /// [`HumanoitMacroState`] spanning stature, frame, fullness, muscle, and
    /// torso/hip/shoulder proportions.
    #[must_use]
    pub fn from_body_preset(preset: crate::body_mhr::PersonaBodyPreset) -> Self {
        let m = preset.measurements();
        let p = preset.phenotype();
        Self::from_measurements(&m, &p)
    }

    /// Maps anthropometric [`crate::body_mhr::BodyMeasurements`] and
    /// [`crate::anatomy_phenotype::AnatomicalPhenotypeParams`] into a bounded
    /// [`HumanoitMacroState`].
    #[must_use]
    pub fn from_measurements(
        measurements: &crate::body_mhr::BodyMeasurements,
        phenotype: &crate::anatomy_phenotype::AnatomicalPhenotypeParams,
    ) -> Self {
        let mut state = Self::new();
        let mut set_clamped = |id: HumanoitMacroId, raw: f32| {
            let spec = id.spec();
            let clamped = if raw.is_finite() {
                raw.clamp(spec.min, spec.max)
            } else {
                spec.default
            };
            let _ = state.set(id, clamped);
        };

        set_clamped(HumanoitMacroId::Height, measurements.height_cm);
        set_clamped(
            HumanoitMacroId::Frame,
            (phenotype.bone_frame_robustness - 0.5) * 140.0,
        );
        set_clamped(
            HumanoitMacroId::Fullness,
            (phenotype.body_fat - 0.25) * 160.0,
        );
        set_clamped(
            HumanoitMacroId::Muscle,
            (phenotype.muscle_mass - 0.35) * 150.0,
        );
        set_clamped(
            HumanoitMacroId::Shoulders,
            (measurements.shoulder_width_cm - 42.0) * 5.0,
        );
        set_clamped(
            HumanoitMacroId::Chest,
            (measurements.chest_cm - 94.0) * 2.5,
        );
        set_clamped(
            HumanoitMacroId::Bust,
            (1.0 - phenotype.sex_spectrum) * ((measurements.chest_cm - 88.0) * 2.0),
        );
        set_clamped(
            HumanoitMacroId::Waist,
            (measurements.waist_cm - 76.0) * 2.5,
        );
        set_clamped(
            HumanoitMacroId::Hips,
            (measurements.hips_cm - 96.0) * 2.5,
        );
        set_clamped(
            HumanoitMacroId::LegLength,
            (measurements.inseam_cm - 79.0) * 4.0,
        );
        set_clamped(
            HumanoitMacroId::ArmLength,
            (measurements.arm_length_cm - 60.0) * 4.5,
        );
        set_clamped(
            HumanoitMacroId::Depth,
            (phenotype.ribcage_depth - 1.0) * 120.0,
        );

        state
    }

    /// Humanoit's `normalized()`: `height` stays in cm; every other value is
    /// multiplied by 0.01. Values are already range-validated.
    #[must_use]
    pub fn normalized_values(&self) -> [f64; HUMANOIT_BODY_MACRO_COUNT] {
        let mut out = [0.0_f64; HUMANOIT_BODY_MACRO_COUNT];
        for id in HumanoitMacroId::ALL {
            let raw = f64::from(self.value(id));
            out[id.index()] = if id == HumanoitMacroId::Height {
                raw
            } else {
                raw * 0.01
            };
        }
        out
    }

    /// Evaluates Humanoit's `configure(u, pose, p, id)` shape portion into a
    /// new MHR identity-45 / model-parameters-204 pair.
    ///
    /// The 136 pose parameters are left zero (the upstream arm/leg pose and
    /// arm-opening writes are intentionally not ported). The caller is
    /// responsible for choosing an MHR skeleton limit policy; values are not
    /// clamped silently.
    #[must_use]
    pub fn mhr_mapping(&self) -> HumanoitMhrMapping {
        let u = self.normalized_values();
        let get = |id: HumanoitMacroId| -> f64 { u[id.index()] };

        let frame = get(HumanoitMacroId::Frame);
        let w = get(HumanoitMacroId::Fullness);
        let m = get(HumanoitMacroId::Muscle);

        let mut identity = [0.0_f32; 45];
        identity[0] = (w * (if w < 0.0 { 2.48 } else { 1.87 }) - 0.2 * m - 0.1) as f32;
        identity[1] = (-1.74 * frame - 0.39 * m + 0.27 * get(HumanoitMacroId::Hips)) as f32;
        identity[2] = (-0.64 * m
            + 0.39 * get(HumanoitMacroId::Depth)
            + 0.27 * get(HumanoitMacroId::Bust)) as f32;
        identity[3] = (-0.46 * get(HumanoitMacroId::Seat) - 0.32 * m) as f32;
        identity[4] = (0.68 * frame - 0.46 * get(HumanoitMacroId::Bust)
            + 0.36 * get(HumanoitMacroId::Waist)) as f32;
        identity[5] = (0.49 * m - 0.28 * get(HumanoitMacroId::Depth)) as f32;
        identity[6] = (-0.71 * m - 0.48 * get(HumanoitMacroId::UpperArms)) as f32;
        identity[7] = (0.29 * get(HumanoitMacroId::Calves) - 0.19 * w) as f32;
        identity[8] =
            (0.39 * get(HumanoitMacroId::Knees) + 0.28 * get(HumanoitMacroId::Thighs)) as f32;
        identity[9] = (0.55 * get(HumanoitMacroId::Calves) + 0.19 * m) as f32;
        identity[10] = (0.41 * get(HumanoitMacroId::Thighs)) as f32;
        identity[11] = (0.36 * m) as f32;
        identity[12] = (0.21 * get(HumanoitMacroId::Seat)) as f32;
        identity[20] = (0.8 * frame + 0.25 * w + 0.16 * m) as f32;
        identity[21] = (-0.25 * frame - 0.14 * w) as f32;
        identity[22] = (-0.21 * frame) as f32;
        identity[23] = (0.3 * frame) as f32;
        identity[24] = (0.31 * w) as f32;
        identity[40] = get(HumanoitMacroId::HandSize) as f32;

        let mut model = [0.0_f32; 204];
        let torso_length = get(HumanoitMacroId::TorsoLength);
        let leg_length = get(HumanoitMacroId::LegLength);
        model[139] = (0.74 * torso_length - 0.12 * leg_length + 0.06 * frame) as f32;
        model[140] = (0.225 * get(HumanoitMacroId::NeckLength) - 0.033 * m) as f32;
        let ribs = (w
            + 0.24
            + 0.54 * get(HumanoitMacroId::Chest)
            + 0.25 * m
            + 0.21 * get(HumanoitMacroId::UpperArms))
        .clamp(0.0, 1.0);
        let shoulders = get(HumanoitMacroId::Shoulders);
        model[141] = (0.275 * shoulders
            + 0.151 * frame
            + 0.032 * m
            + 0.162 * ribs * (-shoulders - 0.29).max(0.0)) as f32;
        model[142] = (0.392 * get(HumanoitMacroId::ArmLength) + 0.025 * frame) as f32;
        model[143] = (0.356 * get(HumanoitMacroId::ArmLength) + 0.016 * frame) as f32;
        let hand = (0.18 * get(HumanoitMacroId::HandSize) + 0.022 * frame) as f32;
        model[144] = hand;
        model[145] = hand;
        model[146] = (0.14 * get(HumanoitMacroId::Hips) - 0.041 * frame) as f32;
        model[149] = (0.52 * leg_length + 0.317 * get(HumanoitMacroId::ThighLength)) as f32;
        model[150] = (0.588 * leg_length - 0.369 * get(HumanoitMacroId::ThighLength)) as f32;
        // Upstream reads p[153] back from the float32 array before writing p[152].
        let foot_length_param = (-0.147 * get(HumanoitMacroId::FootLength)) as f32;
        model[153] = foot_length_param;
        model[152] = (0.931 * f64::from(foot_length_param) - 0.049 * leg_length) as f32;

        HumanoitMhrMapping {
            identity_coefficients: identity,
            model_parameters: model,
        }
    }
}

fn check_value(id: HumanoitMacroId, value: f32) -> Result<(), HumanoitMacroError> {
    let spec = id.spec();
    if !value.is_finite() {
        return Err(HumanoitMacroError::NonFinite { control: id.name() });
    }
    if value < spec.min || value > spec.max {
        return Err(HumanoitMacroError::OutOfRange {
            control: id.name(),
            value,
            min: spec.min,
            max: spec.max,
        });
    }
    Ok(())
}

/// Output of the parameter-mapping layer: the two MHR argument arrays, no pose.
#[derive(Clone, Debug, PartialEq)]
pub struct HumanoitMhrMapping {
    /// MHR `identity_coeffs` (45): body 0..19, head 20..39, hands 40..44.
    pub identity_coefficients: [f32; 45],
    /// MHR `model_parameters` (204): 0..135 pose (all zero here), 136..203 skeleton.
    pub model_parameters: [f32; 204],
}

impl HumanoitMhrMapping {
    /// The 20 body identity coefficients (`identity_coefficients[..20]`).
    #[must_use]
    pub fn body_identity20(&self) -> &[f32] {
        &self.identity_coefficients[..20]
    }

    /// The 68 skeleton parameters (`model_parameters[136..204]`).
    #[must_use]
    pub fn skeleton68(&self) -> &[f32] {
        &self.model_parameters[136..204]
    }

    /// `scale_shoulder_width`, upstream model parameter 141 / skeleton index 5.
    #[must_use]
    pub fn shoulder_width_parameter(&self) -> f32 {
        self.model_parameters[141]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture_controls() -> Vec<serde_json::Value> {
        let fixture: serde_json::Value = serde_json::from_str(include_str!(
            "../../../docs/persona/research/humanoit-macro-parity-fixtures.json"
        ))
        .unwrap();
        fixture["controls"].as_array().unwrap().clone()
    }

    #[test]
    fn registry_matches_upstream_controls_table() {
        assert_eq!(HUMANOIT_BODY_MACRO_COUNT, 29);
        assert_eq!(HumanoitMacroId::ALL.len(), 29);
        let fixture = fixture_controls();
        assert_eq!(fixture.len(), 29);
        for (i, spec) in HUMANOIT_MACRO_SPECS.iter().enumerate() {
            let want = &fixture[i];
            assert_eq!(spec.id.index(), i, "enum order != controls order at {i}");
            assert_eq!(spec.id.name(), want["id"].as_str().unwrap());
            assert_eq!(spec.label, want["label"].as_str().unwrap());
            assert_eq!(format!("{:?}", spec.group), want["group"].as_str().unwrap());
            assert_eq!(f64::from(spec.min), want["min"].as_f64().unwrap());
            assert_eq!(f64::from(spec.max), want["max"].as_f64().unwrap());
            assert_eq!(f64::from(spec.step), want["step"].as_f64().unwrap());
            assert_eq!(f64::from(spec.default), want["default"].as_f64().unwrap());
        }
    }

    #[test]
    fn macro_state_is_separate_from_the_128_control_registry() {
        use crate::body_controls::BodyControlRegistry;

        assert_eq!(BodyControlRegistry::len(), 128);
        for spec in &HUMANOIT_MACRO_SPECS {
            assert!(
                BodyControlRegistry::lookup(spec.id.name()).is_none(),
                "macro name {} must not duplicate a body-control id",
                spec.id.name()
            );
        }
        // A distinct Rust type and schema: the body-controls schema is untouched.
        assert_ne!(
            HUMANOIT_BODY_MACRO_SCHEMA,
            crate::body_controls::BODY_CONTROLS_SCHEMA
        );
    }

    #[test]
    fn state_round_trips_validates_and_keeps_upstream_defaults() {
        let mut state = HumanoitMacroState::default();
        assert_eq!(state.value(HumanoitMacroId::Height), 173.0);
        assert_eq!(state.value(HumanoitMacroId::Frame), 0.0);
        assert_eq!(state.override_count(), 0);
        assert_eq!(
            state.normalized_values()[HumanoitMacroId::Height.index()],
            173.0
        );
        assert_eq!(
            state.normalized_values()[HumanoitMacroId::Frame.index()],
            0.0
        );

        state.set(HumanoitMacroId::Frame, 50.0).unwrap();
        assert_eq!(state.value(HumanoitMacroId::Frame), 50.0);
        assert_eq!(state.override_count(), 1);
        assert!((state.normalized_values()[HumanoitMacroId::Frame.index()] - 0.5).abs() < 1e-12);
        let json = serde_json::to_string(&state).unwrap();
        assert!(json.contains("foreplay.persona.humanoit-body-macro/1"));
        let back: HumanoitMacroState = serde_json::from_str(&json).unwrap();
        assert_eq!(state, back);
        state.set(HumanoitMacroId::Frame, 0.0).unwrap();
        assert_eq!(state.override_count(), 0);

        assert!(matches!(
            state.set(HumanoitMacroId::Height, 211.0),
            Err(HumanoitMacroError::OutOfRange { .. })
        ));
        assert!(matches!(
            state.set(HumanoitMacroId::Frame, f32::NAN),
            Err(HumanoitMacroError::NonFinite { .. })
        ));
        assert!(matches!(
            "torso_length".parse::<HumanoitMacroId>(),
            Err(HumanoitMacroError::UnknownControl(_))
        ));
        let bad_schema = r#"{"schema":"foreplay.persona.humanoit-body-macro/2","values":{}}"#;
        assert!(serde_json::from_str::<HumanoitMacroState>(bad_schema).is_err());
        let unknown_field =
            r#"{"schema":"foreplay.persona.humanoit-body-macro/1","values":{},"extra":1}"#;
        assert!(serde_json::from_str::<HumanoitMacroState>(unknown_field).is_err());
        let out_of_range =
            r#"{"schema":"foreplay.persona.humanoit-body-macro/1","values":{"frame":150}}"#;
        assert!(serde_json::from_str::<HumanoitMacroState>(out_of_range).is_err());
    }

    #[test]
    fn upstream_defaults_are_not_the_mhr_zero_identity() {
        // Humanoit's default is height 173 / all others 0 -> identity[0] = -0.1.
        let m = HumanoitMacroState::default().mhr_mapping();
        assert!((m.identity_coefficients[0] + 0.1).abs() < 1e-6);
        assert!(m.identity_coefficients[1..].iter().all(|&x| x == 0.0));
        assert!(m.model_parameters.iter().all(|&x| x == 0.0));
    }

    #[test]
    fn mapping_matches_every_pinned_upstream_javascript_fixture_case() {
        let fixture: serde_json::Value = serde_json::from_str(include_str!(
            "../../../docs/persona/research/humanoit-macro-parity-fixtures.json"
        ))
        .unwrap();
        assert_eq!(
            fixture["source"]["commit"], HUMANOIT_BODY_MACRO_REVISION,
            "fixture must come from the pinned commit"
        );
        let order = fixture["control_order"].as_array().unwrap();
        let cases = fixture["cases"].as_array().unwrap();
        assert_eq!(cases.len(), 69);
        let mut worst_identity = 0.0_f64;
        let mut worst_skeleton = 0.0_f64;
        for case in cases {
            let mut state = HumanoitMacroState::default();
            let values = case["values"].as_array().unwrap();
            assert_eq!(values.len(), 29);
            for (i, value) in values.iter().enumerate() {
                let id = order[i]
                    .as_str()
                    .unwrap()
                    .parse::<HumanoitMacroId>()
                    .unwrap();
                state.set(id, value.as_f64().unwrap() as f32).unwrap();
            }
            let got = state.mhr_mapping();
            let want_id = case["identity"].as_array().unwrap();
            let want_sk = case["skeleton"].as_array().unwrap();
            assert_eq!(want_id.len(), 45);
            assert_eq!(want_sk.len(), 68);
            for i in 0..45 {
                let d =
                    (f64::from(got.identity_coefficients[i]) - want_id[i].as_f64().unwrap()).abs();
                worst_identity = worst_identity.max(d);
                assert!(d < 2e-5, "case {} identity[{i}] diff {d}", case["name"]);
            }
            for i in 0..68 {
                let d =
                    (f64::from(got.model_parameters[136 + i]) - want_sk[i].as_f64().unwrap()).abs();
                worst_skeleton = worst_skeleton.max(d);
                assert!(d < 2e-5, "case {} skeleton[{i}] diff {d}", case["name"]);
            }
            // Only the documented indices can be non-zero; pose stays zero.
            assert!(got.model_parameters[..136].iter().all(|&x| x == 0.0));
            for (i, &x) in got.identity_coefficients.iter().enumerate() {
                if !HUMANOIT_MHR_IDENTITY_INDICES.contains(&i) {
                    assert_eq!(x, 0.0, "case {} unexpected identity[{i}]", case["name"]);
                }
            }
            for (i, &x) in got.model_parameters.iter().enumerate() {
                if i >= 136 && !HUMANOIT_MHR_MODEL_INDICES.contains(&i) {
                    assert_eq!(x, 0.0, "case {} unexpected model[{i}]", case["name"]);
                }
            }
        }
        assert!(worst_identity < 2e-5 && worst_skeleton < 2e-5);
    }

    #[test]
    fn active_control_count_and_inactive_list_are_honest() {
        let inactive: Vec<&str> = HUMANOIT_MACRO_SPECS
            .iter()
            .filter(|s| !s.affects_mhr_parameter_layer)
            .map(|s| s.id.name())
            .collect();
        assert_eq!(inactive.len(), 9);
        assert_eq!(
            inactive,
            [
                "height",
                "chest",
                "ankles",
                "footWidth",
                "arch",
                "forearms",
                "wrists",
                "neckWidth",
                "headSize"
            ]
        );
        assert_eq!(
            HUMANOIT_MACRO_SPECS
                .iter()
                .filter(|s| s.affects_mhr_parameter_layer)
                .count(),
            20
        );
        for s in &HUMANOIT_MACRO_SPECS {
            assert_eq!(s.affects_mhr_parameter_layer, s.inactive_reason.is_none());
        }
    }

    #[test]
    fn single_control_extremes_only_change_the_expected_indices() {
        for id in HumanoitMacroId::ALL {
            let mut lo = HumanoitMacroState::default();
            let mut hi = HumanoitMacroState::default();
            lo.set(id, id.spec().min).unwrap();
            hi.set(id, id.spec().max).unwrap();
            let a = lo.mhr_mapping();
            let b = hi.mhr_mapping();
            let changed_any = a != b;
            assert_eq!(
                changed_any,
                id.spec().affects_mhr_parameter_layer,
                "control {} active flag disagrees with the mapping",
                id.name()
            );
        }
    }

    #[test]
    fn geometry_probe_receipt_agrees_with_the_active_flags() {
        let probe: serde_json::Value = serde_json::from_str(include_str!(
            "../../../docs/persona/research/humanoit-macro-probe.json"
        ))
        .unwrap();
        assert_eq!(probe["schema"], "foreplay.persona.humanoit-macro-probe/1");
        assert_eq!(probe["summary"]["total_controls"], 29);
        assert_eq!(probe["summary"]["parameter_layer_active"], 20);
        assert_eq!(probe["summary"]["parameter_layer_inactive"], 9);
        assert_eq!(probe["summary"]["gate_29_of_29"], false);
        assert_eq!(probe["summary"]["all_controls_geometry_active"], false);
        assert_eq!(
            probe["summary"]["parameter_layer_active_geometry_active"],
            true
        );
        let inactive = probe["summary"]["inactive_ids"].as_array().unwrap();
        let inactive: Vec<&str> = inactive.iter().map(|v| v.as_str().unwrap()).collect();
        assert_eq!(
            inactive,
            [
                "height",
                "chest",
                "ankles",
                "footWidth",
                "arch",
                "forearms",
                "wrists",
                "neckWidth",
                "headSize"
            ]
        );
        let rows = probe["controls"].as_array().unwrap();
        assert_eq!(rows.len(), 29);
        for (i, spec) in HUMANOIT_MACRO_SPECS.iter().enumerate() {
            let row = &rows[i];
            assert_eq!(row["id"], spec.id.name());
            assert_eq!(
                row["parameter_layer_active"],
                spec.affects_mhr_parameter_layer
            );
            assert_eq!(row["geometry_active"], spec.affects_mhr_parameter_layer);
            assert_eq!(
                row["parameter_layer_active"].as_bool().unwrap(),
                !row["max_vertex_delta_mm_at_max"].as_f64().unwrap().eq(&0.0)
                    || !row["max_vertex_delta_mm_at_min"].as_f64().unwrap().eq(&0.0)
            );
        }
    }

    #[test]
    fn from_body_preset_produces_valid_diverse_macro_states() {
        use crate::body_mhr::PersonaBodyPreset;
        let petite = HumanoitMacroState::from_body_preset(PersonaBodyPreset::FemalePetiteSlender);
        let muscular =
            HumanoitMacroState::from_body_preset(PersonaBodyPreset::MaleAthleticMuscular);
        let curvy = HumanoitMacroState::from_body_preset(PersonaBodyPreset::FemaleCurvyHeavy);

        for preset in PersonaBodyPreset::ALL {
            let state = HumanoitMacroState::from_body_preset(preset);
            assert!(state.validate().is_ok(), "preset {preset:?} must validate");
        }

        assert!(petite.value(HumanoitMacroId::Height) < muscular.value(HumanoitMacroId::Height));
        assert!(muscular.value(HumanoitMacroId::Muscle) > petite.value(HumanoitMacroId::Muscle));
        assert!(curvy.value(HumanoitMacroId::Fullness) > petite.value(HumanoitMacroId::Fullness));
        assert!(curvy.value(HumanoitMacroId::Hips) > petite.value(HumanoitMacroId::Hips));
    }
}
