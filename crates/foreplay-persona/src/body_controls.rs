// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Canonical parametric body controls for Super Persona.
//!
//! This module is the single registry of body-authoring settings: stable
//! names, units, ranges, defaults, side scopes and symmetry policy. It also
//! contains a deterministic geometry evaluator that turns a control state into
//! actual vertex displacement and measurement deltas.
//!
//! The evaluator is intentionally split in two:
//!
//! 1. Anthropometric controls (`proportions.*`, `age.*`, `build.*`) reuse
//!    [`crate::anatomy_phenotype::SomaUnifiedBodyAdapter`] and the
//!    [`crate::body_mhr::PersonaBodySolver`] measurement solver, so changing a
//!    girth, stature or build parameter has the same global scaling effect as
//!    the existing calibrated body path.
//! 2. Regional soft-tissue and limb controls (`breast.*`, `glute.*`, `hip.*`,
//!    `calf.*`, `hand.*`, `foot.*`) apply analytic, topology-independent
//!    displacement fields around anatomical anchors derived from the mesh and
//!    the 24 life-drawing landmarks. These fields are independent of the
//!    proprietary Humanoit patch masks. They are designed to be re-targetable
//!    onto any full-body base (MHR starter, imported DNA body, authored mesh)
//!    with no baked vertex index table.
//!
//! 3. The 13 `measurements.*` offsets extend the registry for the Metahuman
//!    5.9-shaped absolute measurement constraints. [`BODY_MEASUREMENT_SPECS`]
//!    records their exact UE display names, units, captured ranges and
//!    targets, and [`BodyControlState::to_measurements`] /
//!    [`BodyControlState::from_measurements`] convert between the absolute
//!    values and the offset controls.
//!
//! Neutral contract: a [`BodyControlState::default`] state evaluated against
//! any base returns the base vertices exactly. Every non-default setting is
//! required to move at least one probe vertex (see the unit tests), so a
//! control can never be a silent no-op.
//!
//! Not claimed: MetaHuman/DCC parity. The upstream Humanoit 29 MHR controls,
//! 40 proportion controls and local-contour curves need that project's joint
//! anchors and 73,639-vertex base index space; those are deliberately not
//! copied. See `docs/persona/body-controls.md` for the coverage and blockers.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::fmt;
use std::str::FromStr;

use bevy_math::Vec3;
use serde::de::Error as _;
use serde::{Deserialize, Deserializer, Serialize};
use thiserror::Error;

use crate::anatomy_phenotype::{
    AnatomicalLandmarkSet, AnatomicalPhenotypeParams, SomaUnifiedBodyAdapter,
};
use crate::body_mhr::{BodyMeasurements, ExtremityProfile, PersonaBodyPreset, PersonaBodySolver};
use crate::skin_optics::SkinComplexionParams;

/// Versioned wire schema for a serialized [`BodyControlState`].
pub const BODY_CONTROLS_SCHEMA: &str = "foreplay.persona.body-controls/1";

/// UI / documentation grouping for a body control.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BodyControlGroup {
    Proportions,
    Age,
    Build,
    Breast,
    Glute,
    Hip,
    Calf,
    Hand,
    Foot,
    /// Named offsets corresponding to the MetaHuman-shaped absolute
    /// measurement table (see [`BodyMeasurementSpec`]).
    Measurements,
}

impl BodyControlGroup {
    /// All groups in authoring order.
    pub const ALL: [Self; 10] = [
        Self::Proportions,
        Self::Age,
        Self::Build,
        Self::Breast,
        Self::Glute,
        Self::Hip,
        Self::Calf,
        Self::Hand,
        Self::Foot,
        Self::Measurements,
    ];

    /// Human-readable group label for a settings panel.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Proportions => "Proportions",
            Self::Age => "Age",
            Self::Build => "Build",
            Self::Breast => "Breast",
            Self::Glute => "Glute",
            Self::Hip => "Hip",
            Self::Calf => "Calf",
            Self::Hand => "Hand",
            Self::Foot => "Foot",
            Self::Measurements => "Measurements",
        }
    }
}

/// Unit of a body control. Values are always stored in these canonical units.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BodyControlUnit {
    Centimeter,
    Millimeter,
    Percent,
    Year,
    Degree,
    Unitless,
    Ratio,
}

impl BodyControlUnit {
    /// Short suffix shown next to the numeric field.
    #[must_use]
    pub const fn symbol(self) -> &'static str {
        match self {
            Self::Centimeter => "cm",
            Self::Millimeter => "mm",
            Self::Percent => "%",
            Self::Year => "yr",
            Self::Degree => "deg",
            Self::Unitless => "",
            Self::Ratio => "ratio",
        }
    }

    /// Sentences describing the unit; used in generated help text.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Centimeter => "centimetres",
            Self::Millimeter => "millimetres",
            Self::Percent => "percent",
            Self::Year => "years",
            Self::Degree => "degrees",
            Self::Unitless => "unitless",
            Self::Ratio => "ratio",
        }
    }
}

/// Anatomical side. Matches the `body_mhr` coordinate convention:
/// `-X` is anatomical left, `+X` is anatomical right.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BodyControlSide {
    Left,
    Right,
}

impl BodyControlSide {
    /// Sign of the X axis for this side (`-1.0` left, `+1.0` right).
    #[must_use]
    pub const fn sign(self) -> f32 {
        match self {
            Self::Left => -1.0,
            Self::Right => 1.0,
        }
    }

    /// The opposite side.
    #[must_use]
    pub const fn opposite(self) -> Self {
        match self {
            Self::Left => Self::Right,
            Self::Right => Self::Left,
        }
    }

    /// Canonical lower-case token used in names.
    #[must_use]
    pub const fn token(self) -> &'static str {
        match self {
            Self::Left => "left",
            Self::Right => "right",
        }
    }

    /// Human-readable side label.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Left => "Left",
            Self::Right => "Right",
        }
    }
}

/// Bilateral editing policy.
///
/// `Linked` (the default) keeps every left/right control pair equal; `set`
/// mirrors a side edit onto its partner. Call [`BodyControlState::set_symmetry`]
/// with `Independent` before authoring an asymmetry.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BodyControlSymmetry {
    #[default]
    Linked,
    Independent,
}

impl BodyControlSymmetry {
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Linked => "Linked (mirror both sides)",
            Self::Independent => "Independent (per-side asymmetry)",
        }
    }
}

/// Metadata for one canonical body control.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BodyControlSpec {
    /// Typed identifier.
    pub id: BodyControlId,
    /// Stable, dotted, lower-case canonical name. This is also the JSON key.
    pub name: &'static str,
    /// Short human-readable row label.
    pub label: &'static str,
    /// Settings group.
    pub group: BodyControlGroup,
    /// Canonical unit of `value`/`min`/`max`/`default`.
    pub unit: BodyControlUnit,
    /// Inclusive lower bound, in `unit`.
    pub min: f32,
    /// Inclusive upper bound, in `unit`.
    pub max: f32,
    /// Neutral value. The zero-effect point for every control (even one-way
    /// controls such as `foot.*.arch` whose neutral point is `0.5`).
    pub default: f32,
    /// `Some(side)` only for per-side controls; `None` for central controls.
    pub side: Option<BodyControlSide>,
    /// Sign convention, effect direction, and data meaning.
    pub summary: &'static str,
}

impl BodyControlSpec {
    /// Whether this control has an independent left/right instance.
    #[must_use]
    pub const fn is_bilateral(&self) -> bool {
        self.side.is_some()
    }

    /// Whether the display should show a signed, zero-centred range (its
    /// neutral sits strictly inside the range and is zero).
    #[must_use]
    pub fn is_signed(&self) -> bool {
        self.min < 0.0 && self.max > 0.0 && self.default == 0.0
    }

    /// The partner control for a bilateral setting, or `None` for central
    /// settings.
    #[must_use]
    pub fn bilateral_pair(&self) -> Option<BodyControlId> {
        let side = self.side?;
        let old = format!(".{}.", side.token());
        let new = format!(".{}.", side.opposite().token());
        let partner = self.name.replacen(&old, &new, 1);
        BodyControlRegistry::lookup(&partner).map(|spec| spec.id)
    }

    /// The normalised neutral position: `(default - min) / (max - min)`.
    /// Useful for UI slider initialisation.
    #[must_use]
    pub fn default_fraction(&self) -> f32 {
        let span = self.max - self.min;
        if span <= 0.0 {
            0.0
        } else {
            ((self.default - self.min) / span).clamp(0.0, 1.0)
        }
    }
}

macro_rules! define_body_controls {
    ($( $variant:ident : [$name:literal, $group:ident, $label:literal, $unit:ident, $min:expr, $max:expr, $default:expr, $side:expr, $summary:literal] ),* $(,)?) => {
        /// Typed canonical identifier for one body control.
        ///
        /// Serde uses the same stable dotted name as
        /// [`BodyControlSpec::name`], so a JSON value map round-trips without
        /// a separate lookup table.
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
        pub enum BodyControlId {
            $( #[serde(rename = $name)] $variant, )*
        }

        impl BodyControlId {
            /// Every control in authoring order.
            pub const ALL: &'static [BodyControlId] = &[ $( Self::$variant, )* ];

            /// Metadata for this control.
            #[must_use]
            pub fn spec(self) -> &'static BodyControlSpec {
                // The enum is generated in the same order as the table.
                &BODY_CONTROL_SPECS[self as usize]
            }

            /// Canonical dotted name (the JSON key).
            #[must_use]
            pub fn name(self) -> &'static str {
                self.spec().name
            }

            /// True when this control has an independent left/right partner.
            #[must_use]
            pub fn is_bilateral(self) -> bool {
                self.spec().is_bilateral()
            }
        }

        impl fmt::Display for BodyControlId {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str(self.name())
            }
        }

        impl FromStr for BodyControlId {
            type Err = BodyControlError;

            fn from_str(value: &str) -> Result<Self, Self::Err> {
                BodyControlRegistry::lookup(value)
                    .map(|spec| spec.id)
                    .ok_or_else(|| BodyControlError::UnknownControl(value.to_owned()))
            }
        }

        /// Complete registry table in authoring order.
        pub static BODY_CONTROL_SPECS: &[BodyControlSpec] = &[
            $( BodyControlSpec {
                id: BodyControlId::$variant,
                name: $name,
                label: $label,
                group: BodyControlGroup::$group,
                unit: BodyControlUnit::$unit,
                min: $min,
                max: $max,
                default: $default,
                side: $side,
                summary: $summary,
            }, )*
        ];
    };
}

define_body_controls! {
    ProportionHeight: ["proportions.height", Proportions, "Height", Centimeter, -20.0, 20.0, 0.0, None, "Total standing stature change in centimetres; positive is taller. Scales the whole body about the floor."],
    ProportionShoulderWidth: ["proportions.shoulder_width", Proportions, "Shoulder width", Centimeter, -14.0, 14.0, 0.0, None, "Biacromial shoulder-width change in centimetres; positive is broader."],
    ProportionChestGirth: ["proportions.chest_girth", Proportions, "Chest girth", Centimeter, -25.0, 25.0, 0.0, None, "Chest circumference change in centimetres; positive is fuller."],
    ProportionWaistGirth: ["proportions.waist_girth", Proportions, "Waist girth", Centimeter, -30.0, 30.0, 0.0, None, "Waist circumference change in centimetres; positive is fuller."],
    ProportionHipGirth: ["proportions.hip_girth", Proportions, "Hip girth", Centimeter, -25.0, 25.0, 0.0, None, "Hip circumference change in centimetres; positive is fuller."],
    ProportionInseam: ["proportions.inseam", Proportions, "Inseam", Centimeter, -12.0, 12.0, 0.0, None, "Crotch-to-ankle length change in centimetres; positive lengthens the legs."],
    ProportionArmLength: ["proportions.arm_length", Proportions, "Arm length", Centimeter, -10.0, 10.0, 0.0, None, "Acromion-to-wrist length change in centimetres; positive lengthens both arms."],
    ProportionTorsoLength: ["proportions.torso_length", Proportions, "Torso length", Centimeter, -6.0, 6.0, 0.0, None, "Hip-to-shoulder torso length in centimetres; positive stretches everything above the hip upward."],
    ProportionNeckLength: ["proportions.neck_length", Proportions, "Neck length", Centimeter, -4.0, 4.0, 0.0, None, "C7-to-jaw neck length change in centimetres; positive raises the head."],
    ProportionNeckGirth: ["proportions.neck_girth", Proportions, "Neck girth", Centimeter, -6.0, 6.0, 0.0, None, "Neck circumference change in centimetres; positive is fuller."],
    ProportionHeadWidth: ["proportions.head_width", Proportions, "Head width", Centimeter, -2.0, 2.0, 0.0, None, "Head breadth change in centimetres; positive is wider, negative narrower."],
    ProportionUpperArmGirth: ["proportions.upper_arm_girth", Proportions, "Upper arm girth", Centimeter, -6.0, 6.0, 0.0, None, "Upper-arm circumference change in centimetres; positive is fuller."],
    ProportionForearmGirth: ["proportions.forearm_girth", Proportions, "Forearm girth", Centimeter, -5.0, 5.0, 0.0, None, "Forearm circumference change in centimetres; positive is fuller."],
    ProportionThighGirth: ["proportions.thigh_girth", Proportions, "Thigh girth", Centimeter, -12.0, 12.0, 0.0, None, "Thigh circumference change in centimetres; positive is fuller."],
    ProportionAnkleGirth: ["proportions.ankle_girth", Proportions, "Ankle girth", Centimeter, -4.0, 4.0, 0.0, None, "Ankle circumference change in centimetres; positive is fuller."],
    ProportionShoulderBalance: ["proportions.shoulder_balance", Proportions, "Shoulder balance", Unitless, -1.0, 1.0, 0.0, None, "Signed shoulder tilt: positive elevates the left shoulder and lowers the right, negative mirrors it."],
    AgeYears: ["age.years", Age, "Age", Year, 0.0, 120.0, 28.0, None, "Chronological age in years. Drives stature and leg-growth curves outside the adult plateau and the default skin elasticity."],
    AgeSkinElasticity: ["age.skin_elasticity", Age, "Skin elasticity", Unitless, 0.0, 1.0, 0.81, None, "Dermal elasticity override. When unset it follows the expected elasticity for age.years; feeds crease intensity and skin optics, not skeletal shape."],
    BuildMuscleMass: ["build.muscle_mass", Build, "Muscle mass", Unitless, 0.0, 1.0, 0.45, None, "Relative skeletal-muscle development; positive enlarges chest, waist, hips, shoulders and hand scale through the phenotype adapter."],
    BuildBodyFat: ["build.body_fat", Build, "Body fat", Unitless, 0.0, 1.0, 0.25, None, "Relative subcutaneous fullness; positive enlarges chest, waist, hips and shoulders through the phenotype adapter."],
    BuildBoneFrame: ["build.bone_frame", Build, "Bone frame", Unitless, 0.0, 1.0, 0.5, None, "Skeletal frame robustness; positive broadens shoulder, hip and chest measures and lengthens the hand."],
    BuildSexSpectrum: ["build.sex_spectrum", Build, "Skeletal soft-tissue balance", Unitless, 0.0, 1.0, 0.5, None, "Continuous skeletal/soft-tissue spectrum (0 = gynoid balance, 0.5 = neutral, 1 = android balance). Not gender identity."],
    BuildShoulderToHipRatio: ["build.shoulder_to_hip_ratio", Build, "Shoulder-to-hip ratio", Ratio, 0.75, 1.85, 1.25, None, "Target biacromial shoulder breadth relative to hip breadth."],
    BuildRibcageDepth: ["build.ribcage_depth", Build, "Ribcage depth", Ratio, 0.65, 1.55, 1.0, None, "Anteroposterior ribcage depth multiplier; above 1 deepens the chest."],
    BuildAbdominalDistension: ["build.abdominal_distension", Build, "Abdominal distension", Unitless, 0.0, 1.0, 0.0, None, "Forward abdominal fullness in [0, 1]; positive increases waist girth."],
    BuildPelvicTilt: ["build.pelvic_tilt", Build, "Pelvic tilt", Degree, -20.0, 25.0, 0.0, None, "Anterior (+) / posterior (-) pelvic tilt in degrees about the hip pivot."],
    BuildPostureArch: ["build.posture_arch", Build, "Posture arch", Unitless, -1.0, 1.0, 0.0, None, "Sagittal spine arch (-1 kyphotic, 0 neutral, 1 extended); bends the upper body forward/back."],
    BreastLeftSize: ["breast.left.size", Breast, "Size (left)", Percent, -30.0, 45.0, 0.0, Some(BodyControlSide::Left), "Radial breast volume growth around the mound centre in percent; spacing stays fixed."],
    BreastLeftProjection: ["breast.left.projection", Breast, "Projection (left)", Millimeter, -12.0, 20.0, 0.0, Some(BodyControlSide::Left), "Anterior projection in millimetres; positive moves the front surface forward."],
    BreastLeftWidth: ["breast.left.width", Breast, "Width (left)", Percent, -25.0, 25.0, 0.0, Some(BodyControlSide::Left), "Base width change around the mound centre in percent; positive is wider."],
    BreastLeftRoundness: ["breast.left.roundness", Breast, "Roundness (left)", Percent, -100.0, 100.0, 0.0, Some(BodyControlSide::Left), "Profile transition from tapered (negative) to rounded (positive) in percent."],
    BreastLeftUpper: ["breast.left.upper", Breast, "Upper fullness (left)", Percent, -100.0, 100.0, 0.0, Some(BodyControlSide::Left), "Upper-pole fullness toward the collarbone in percent; positive fills the upper curve."],
    BreastLeftLower: ["breast.left.lower", Breast, "Lower fullness (left)", Percent, -100.0, 100.0, 0.0, Some(BodyControlSide::Left), "Lower-pole fullness above the fold in percent; positive fills the lower curve."],
    BreastLeftLift: ["breast.left.lift", Breast, "Lift (left)", Millimeter, -15.0, 20.0, 0.0, Some(BodyControlSide::Left), "Vertical translation of the mound in millimetres; positive raises it."],
    BreastLeftSpacing: ["breast.left.spacing", Breast, "Spacing (left)", Millimeter, -22.0, 22.0, 0.0, Some(BodyControlSide::Left), "Change in total span in millimetres; each side moves by half the setting, positive outward."],
    BreastLeftGravity: ["breast.left.gravity", Breast, "Gravity (left)", Percent, -100.0, 100.0, 0.0, Some(BodyControlSide::Left), "Downward loading in percent; positive shifts fullness lower, negative gives more support."],
    BreastRightSize: ["breast.right.size", Breast, "Size (right)", Percent, -30.0, 45.0, 0.0, Some(BodyControlSide::Right), "Radial breast volume growth around the mound centre in percent; spacing stays fixed."],
    BreastRightProjection: ["breast.right.projection", Breast, "Projection (right)", Millimeter, -12.0, 20.0, 0.0, Some(BodyControlSide::Right), "Anterior projection in millimetres; positive moves the front surface forward."],
    BreastRightWidth: ["breast.right.width", Breast, "Width (right)", Percent, -25.0, 25.0, 0.0, Some(BodyControlSide::Right), "Base width change around the mound centre in percent; positive is wider."],
    BreastRightRoundness: ["breast.right.roundness", Breast, "Roundness (right)", Percent, -100.0, 100.0, 0.0, Some(BodyControlSide::Right), "Profile transition from tapered (negative) to rounded (positive) in percent."],
    BreastRightUpper: ["breast.right.upper", Breast, "Upper fullness (right)", Percent, -100.0, 100.0, 0.0, Some(BodyControlSide::Right), "Upper-pole fullness toward the collarbone in percent; positive fills the upper curve."],
    BreastRightLower: ["breast.right.lower", Breast, "Lower fullness (right)", Percent, -100.0, 100.0, 0.0, Some(BodyControlSide::Right), "Lower-pole fullness above the fold in percent; positive fills the lower curve."],
    BreastRightLift: ["breast.right.lift", Breast, "Lift (right)", Millimeter, -15.0, 20.0, 0.0, Some(BodyControlSide::Right), "Vertical translation of the mound in millimetres; positive raises it."],
    BreastRightSpacing: ["breast.right.spacing", Breast, "Spacing (right)", Millimeter, -22.0, 22.0, 0.0, Some(BodyControlSide::Right), "Change in total span in millimetres; each side moves by half the setting, positive outward."],
    BreastRightGravity: ["breast.right.gravity", Breast, "Gravity (right)", Percent, -100.0, 100.0, 0.0, Some(BodyControlSide::Right), "Downward loading in percent; positive shifts fullness lower, negative gives more support."],
    GluteLeftSize: ["glute.left.size", Glute, "Size (left)", Percent, -30.0, 40.0, 0.0, Some(BodyControlSide::Left), "Depth and breadth growth around the rear mound in percent; positive is larger."],
    GluteLeftProjection: ["glute.left.projection", Glute, "Projection (left)", Millimeter, -16.0, 25.0, 0.0, Some(BodyControlSide::Left), "Rearward projection in millimetres without widening the hips; positive is fuller."],
    GluteLeftRoundness: ["glute.left.roundness", Glute, "Roundness (left)", Percent, -100.0, 100.0, 0.0, Some(BodyControlSide::Left), "Side-profile curvature in percent; positive rounds the middle."],
    GluteLeftSpread: ["glute.left.spread", Glute, "Fullness position (left)", Percent, -100.0, 100.0, 0.0, Some(BodyControlSide::Left), "Transfers fullness from the centre toward the outer hip; positive moves it outward."],
    GluteLeftTurn: ["glute.left.turn", Glute, "Lower arc (left)", Percent, -100.0, 100.0, 0.0, Some(BodyControlSide::Left), "Moves the lower fullness outward; positive widens the lower arc."],
    GluteLeftWidth: ["glute.left.width", Glute, "Hip width (left)", Millimeter, -14.0, 14.0, 0.0, Some(BodyControlSide::Left), "Outer hip silhouette change in millimetres; positive widens."],
    GluteLeftHigh: ["glute.left.high", Glute, "High hip (left)", Millimeter, -12.0, 12.0, 0.0, Some(BodyControlSide::Left), "Fills (+) or tapers (-) the upper curve below the waist, in millimetres."],
    GluteLeftDip: ["glute.left.dip", Glute, "Hip dip (left)", Millimeter, -12.0, 12.0, 0.0, Some(BodyControlSide::Left), "Blends the pelvis-to-outer-thigh transition in millimetres; positive fills the dip."],
    GluteLeftUpper: ["glute.left.upper", Glute, "Upper fullness (left)", Percent, -100.0, 100.0, 0.0, Some(BodyControlSide::Left), "Slope fullness below the lower back in percent; positive fills it."],
    GluteLeftLower: ["glute.left.lower", Glute, "Lower fullness (left)", Percent, -100.0, 100.0, 0.0, Some(BodyControlSide::Left), "Surface fullness above the thigh in percent; positive fills it."],
    GluteLeftLift: ["glute.left.lift", Glute, "Lift (left)", Millimeter, -15.0, 18.0, 0.0, Some(BodyControlSide::Left), "Raises (+) or lowers (-) the rear volume around its attachment, in millimetres."],
    GluteLeftTransition: ["glute.left.transition", Glute, "Inner thigh (left)", Millimeter, 0.0, 12.0, 0.0, Some(BodyControlSide::Left), "Inward taper of the inner upper thigh just under the fold, in millimetres."],
    GluteLeftAdductor: ["glute.left.adductor", Glute, "Thigh fullness (left)", Millimeter, 0.0, 16.0, 0.0, Some(BodyControlSide::Left), "Inner-thigh fullness below the hem in millimetres, kept away from the midline."],
    GluteLeftFold: ["glute.left.fold", Glute, "Fold definition (left)", Percent, -100.0, 100.0, 0.0, Some(BodyControlSide::Left), "Sharpens (+) or softens (-) the inner crease into the thigh."],
    GluteLeftGravity: ["glute.left.gravity", Glute, "Gravity (left)", Percent, -100.0, 100.0, 0.0, Some(BodyControlSide::Left), "Downward loading in percent; positive shifts fullness lower, negative gives more support."],
    GluteRightSize: ["glute.right.size", Glute, "Size (right)", Percent, -30.0, 40.0, 0.0, Some(BodyControlSide::Right), "Depth and breadth growth around the rear mound in percent; positive is larger."],
    GluteRightProjection: ["glute.right.projection", Glute, "Projection (right)", Millimeter, -16.0, 25.0, 0.0, Some(BodyControlSide::Right), "Rearward projection in millimetres without widening the hips; positive is fuller."],
    GluteRightRoundness: ["glute.right.roundness", Glute, "Roundness (right)", Percent, -100.0, 100.0, 0.0, Some(BodyControlSide::Right), "Side-profile curvature in percent; positive rounds the middle."],
    GluteRightSpread: ["glute.right.spread", Glute, "Fullness position (right)", Percent, -100.0, 100.0, 0.0, Some(BodyControlSide::Right), "Transfers fullness from the centre toward the outer hip; positive moves it outward."],
    GluteRightTurn: ["glute.right.turn", Glute, "Lower arc (right)", Percent, -100.0, 100.0, 0.0, Some(BodyControlSide::Right), "Moves the lower fullness outward; positive widens the lower arc."],
    GluteRightWidth: ["glute.right.width", Glute, "Hip width (right)", Millimeter, -14.0, 14.0, 0.0, Some(BodyControlSide::Right), "Outer hip silhouette change in millimetres; positive widens."],
    GluteRightHigh: ["glute.right.high", Glute, "High hip (right)", Millimeter, -12.0, 12.0, 0.0, Some(BodyControlSide::Right), "Fills (+) or tapers (-) the upper curve below the waist, in millimetres."],
    GluteRightDip: ["glute.right.dip", Glute, "Hip dip (right)", Millimeter, -12.0, 12.0, 0.0, Some(BodyControlSide::Right), "Blends the pelvis-to-outer-thigh transition in millimetres; positive fills the dip."],
    GluteRightUpper: ["glute.right.upper", Glute, "Upper fullness (right)", Percent, -100.0, 100.0, 0.0, Some(BodyControlSide::Right), "Slope fullness below the lower back in percent; positive fills it."],
    GluteRightLower: ["glute.right.lower", Glute, "Lower fullness (right)", Percent, -100.0, 100.0, 0.0, Some(BodyControlSide::Right), "Surface fullness above the thigh in percent; positive fills it."],
    GluteRightLift: ["glute.right.lift", Glute, "Lift (right)", Millimeter, -15.0, 18.0, 0.0, Some(BodyControlSide::Right), "Raises (+) or lowers (-) the rear volume around its attachment, in millimetres."],
    GluteRightTransition: ["glute.right.transition", Glute, "Inner thigh (right)", Millimeter, 0.0, 12.0, 0.0, Some(BodyControlSide::Right), "Inward taper of the inner upper thigh just under the fold, in millimetres."],
    GluteRightAdductor: ["glute.right.adductor", Glute, "Thigh fullness (right)", Millimeter, 0.0, 16.0, 0.0, Some(BodyControlSide::Right), "Inner-thigh fullness below the hem in millimetres, kept away from the midline."],
    GluteRightFold: ["glute.right.fold", Glute, "Fold definition (right)", Percent, -100.0, 100.0, 0.0, Some(BodyControlSide::Right), "Sharpens (+) or softens (-) the inner crease into the thigh."],
    GluteRightGravity: ["glute.right.gravity", Glute, "Gravity (right)", Percent, -100.0, 100.0, 0.0, Some(BodyControlSide::Right), "Downward loading in percent; positive shifts fullness lower, negative gives more support."],
    HipLeftWidth: ["hip.left.width", Hip, "Width (left)", Millimeter, -15.0, 15.0, 0.0, Some(BodyControlSide::Left), "Lateral silhouette change at the trochanter in millimetres; positive widens."],
    HipLeftDepth: ["hip.left.depth", Hip, "Depth (left)", Millimeter, -15.0, 15.0, 0.0, Some(BodyControlSide::Left), "Anteroposterior hip depth change in millimetres; positive deepens front to back."],
    HipLeftShelf: ["hip.left.shelf", Hip, "Shelf (left)", Millimeter, -10.0, 10.0, 0.0, Some(BodyControlSide::Left), "Upper-hip/iliac-crest fullness in millimetres; positive fills the shelf."],
    HipLeftTaper: ["hip.left.taper", Hip, "Taper (left)", Millimeter, -10.0, 10.0, 0.0, Some(BodyControlSide::Left), "Hip-to-thigh transition fullness in millimetres; negative tapers it inward."],
    HipRightWidth: ["hip.right.width", Hip, "Width (right)", Millimeter, -15.0, 15.0, 0.0, Some(BodyControlSide::Right), "Lateral silhouette change at the trochanter in millimetres; positive widens."],
    HipRightDepth: ["hip.right.depth", Hip, "Depth (right)", Millimeter, -15.0, 15.0, 0.0, Some(BodyControlSide::Right), "Anteroposterior hip depth change in millimetres; positive deepens front to back."],
    HipRightShelf: ["hip.right.shelf", Hip, "Shelf (right)", Millimeter, -10.0, 10.0, 0.0, Some(BodyControlSide::Right), "Upper-hip/iliac-crest fullness in millimetres; positive fills the shelf."],
    HipRightTaper: ["hip.right.taper", Hip, "Taper (right)", Millimeter, -10.0, 10.0, 0.0, Some(BodyControlSide::Right), "Hip-to-thigh transition fullness in millimetres; negative tapers it inward."],
    CalfLeftGirth: ["calf.left.girth", Calf, "Girth (left)", Centimeter, -6.0, 6.0, 0.0, Some(BodyControlSide::Left), "Calf circumference change in centimetres; positive is fuller."],
    CalfLeftHeight: ["calf.left.height", Calf, "Belly height (left)", Centimeter, -4.0, 4.0, 0.0, Some(BodyControlSide::Left), "Moves the calf-muscle belly up (+) or down (-) along the shin, in centimetres."],
    CalfRightGirth: ["calf.right.girth", Calf, "Girth (right)", Centimeter, -6.0, 6.0, 0.0, Some(BodyControlSide::Right), "Calf circumference change in centimetres; positive is fuller."],
    CalfRightHeight: ["calf.right.height", Calf, "Belly height (right)", Centimeter, -4.0, 4.0, 0.0, Some(BodyControlSide::Right), "Moves the calf-muscle belly up (+) or down (-) along the shin, in centimetres."],
    HandLeftLength: ["hand.left.length", Hand, "Length (left)", Centimeter, -2.0, 2.0, 0.0, Some(BodyControlSide::Left), "Wrist-to-fingertip length change in centimetres; positive lengthens the hand."],
    HandLeftWidth: ["hand.left.width", Hand, "Width (left)", Centimeter, -1.5, 1.5, 0.0, Some(BodyControlSide::Left), "Hand breadth change across the palm in centimetres; positive is wider."],
    HandLeftThickness: ["hand.left.thickness", Hand, "Thickness (left)", Centimeter, -1.0, 1.0, 0.0, Some(BodyControlSide::Left), "Palm thickness change in centimetres; positive thickens the hand."],
    HandLeftFingerLength: ["hand.left.finger_length", Hand, "Finger length (left)", Centimeter, -2.0, 2.0, 0.0, Some(BodyControlSide::Left), "Finger length change from the knuckles to the tips in centimetres; positive lengthens."],
    HandLeftFingerTaper: ["hand.left.finger_taper", Hand, "Finger taper (left)", Unitless, -1.0, 1.0, 0.0, Some(BodyControlSide::Left), "Finger cross-section taper; positive narrows the fingers toward the tips, negative broadens them."],
    HandLeftFingerSplay: ["hand.left.finger_splay", Hand, "Finger splay (left)", Unitless, -1.0, 1.0, 0.0, Some(BodyControlSide::Left), "Lateral finger spread; positive spreads the fingers apart, negative closes them."],
    HandLeftNailLength: ["hand.left.nail_length", Hand, "Nail length (left)", Unitless, 0.0, 1.0, 0.25, Some(BodyControlSide::Left), "Nail extension beyond the fingertip, 0 = short, 1 = long; default 0.25 is neutral."],
    HandRightLength: ["hand.right.length", Hand, "Length (right)", Centimeter, -2.0, 2.0, 0.0, Some(BodyControlSide::Right), "Wrist-to-fingertip length change in centimetres; positive lengthens the hand."],
    HandRightWidth: ["hand.right.width", Hand, "Width (right)", Centimeter, -1.5, 1.5, 0.0, Some(BodyControlSide::Right), "Hand breadth change across the palm in centimetres; positive is wider."],
    HandRightThickness: ["hand.right.thickness", Hand, "Thickness (right)", Centimeter, -1.0, 1.0, 0.0, Some(BodyControlSide::Right), "Palm thickness change in centimetres; positive thickens the hand."],
    HandRightFingerLength: ["hand.right.finger_length", Hand, "Finger length (right)", Centimeter, -2.0, 2.0, 0.0, Some(BodyControlSide::Right), "Finger length change from the knuckles to the tips in centimetres; positive lengthens."],
    HandRightFingerTaper: ["hand.right.finger_taper", Hand, "Finger taper (right)", Unitless, -1.0, 1.0, 0.0, Some(BodyControlSide::Right), "Finger cross-section taper; positive narrows the fingers toward the tips, negative broadens them."],
    HandRightFingerSplay: ["hand.right.finger_splay", Hand, "Finger splay (right)", Unitless, -1.0, 1.0, 0.0, Some(BodyControlSide::Right), "Lateral finger spread; positive spreads the fingers apart, negative closes them."],
    HandRightNailLength: ["hand.right.nail_length", Hand, "Nail length (right)", Unitless, 0.0, 1.0, 0.25, Some(BodyControlSide::Right), "Nail extension beyond the fingertip, 0 = short, 1 = long; default 0.25 is neutral."],
    FootLeftLength: ["foot.left.length", Foot, "Length (left)", Centimeter, -2.0, 2.0, 0.0, Some(BodyControlSide::Left), "Heel-to-toe foot length change in centimetres; positive lengthens the foot."],
    FootLeftWidth: ["foot.left.width", Foot, "Width (left)", Centimeter, -1.5, 1.5, 0.0, Some(BodyControlSide::Left), "Foot breadth change in centimetres; positive is wider."],
    FootLeftArch: ["foot.left.arch", Foot, "Arch height (left)", Unitless, 0.0, 1.0, 0.5, Some(BodyControlSide::Left), "Medial arch height blend; 0.5 is neutral, 1 raises the arch, 0 flattens it."],
    FootLeftToeSpread: ["foot.left.toe_spread", Foot, "Toe spread (left)", Unitless, -1.0, 1.0, 0.0, Some(BodyControlSide::Left), "Toe splay; positive widens the toes, negative narrows them."],
    FootLeftToeLength: ["foot.left.toe_length", Foot, "Toe length (left)", Centimeter, -1.5, 1.5, 0.0, Some(BodyControlSide::Left), "Toe length change in centimetres; positive lengthens the toes."],
    FootLeftHeelWidth: ["foot.left.heel_width", Foot, "Heel width (left)", Centimeter, -1.0, 1.0, 0.0, Some(BodyControlSide::Left), "Heel breadth change in centimetres; positive widens the heel."],
    FootLeftInstep: ["foot.left.instep", Foot, "Instep (left)", Centimeter, -1.5, 1.5, 0.0, Some(BodyControlSide::Left), "Instep height change in centimetres; positive raises the top of the foot."],
    FootRightLength: ["foot.right.length", Foot, "Length (right)", Centimeter, -2.0, 2.0, 0.0, Some(BodyControlSide::Right), "Heel-to-toe foot length change in centimetres; positive lengthens the foot."],
    FootRightWidth: ["foot.right.width", Foot, "Width (right)", Centimeter, -1.5, 1.5, 0.0, Some(BodyControlSide::Right), "Foot breadth change in centimetres; positive is wider."],
    FootRightArch: ["foot.right.arch", Foot, "Arch height (right)", Unitless, 0.0, 1.0, 0.5, Some(BodyControlSide::Right), "Medial arch height blend; 0.5 is neutral, 1 raises the arch, 0 flattens it."],
    FootRightToeSpread: ["foot.right.toe_spread", Foot, "Toe spread (right)", Unitless, -1.0, 1.0, 0.0, Some(BodyControlSide::Right), "Toe splay; positive widens the toes, negative narrows them."],
    FootRightToeLength: ["foot.right.toe_length", Foot, "Toe length (right)", Centimeter, -1.5, 1.5, 0.0, Some(BodyControlSide::Right), "Toe length change in centimetres; positive lengthens the toes."],
    FootRightHeelWidth: ["foot.right.heel_width", Foot, "Heel width (right)", Centimeter, -1.0, 1.0, 0.0, Some(BodyControlSide::Right), "Heel breadth change in centimetres; positive widens the heel."],
    FootRightInstep: ["foot.right.instep", Foot, "Instep (right)", Centimeter, -1.5, 1.5, 0.0, Some(BodyControlSide::Right), "Instep height change in centimetres; positive raises the top of the foot."],
    MeasurementBustSpan: ["measurements.bust_span", Measurements, "Bust span", Centimeter, -10.8, 10.8, 0.0, None, "MetaHuman `Bust Span` (cm). Positive widens the lateral separation of the two breast apex lines by this many centimetres total (half per side)."],
    MeasurementUnderbust: ["measurements.underbust", Measurements, "Underbust", Centimeter, -50.4, 50.4, 0.0, None, "MetaHuman `Underbust` circumference (cm). Positive expands the under-bust rib band radially; distinct from `proportions.chest_girth`."],
    MeasurementHighHip: ["measurements.high_hip", Measurements, "High hip", Centimeter, -48.4, 48.4, 0.0, None, "MetaHuman `High Hip` circumference (cm). Positive expands the iliac-crest band radially; distinct from `proportions.hip_girth` and the glute fields."],
    MeasurementKnee: ["measurements.knee", Measurements, "Knee", Centimeter, -15.2, 15.2, 0.0, None, "MetaHuman `Knee` circumference (cm). Positive expands the knee band on both legs radially."],
    MeasurementFrontInterscyeLength: ["measurements.front_interscye_length", Measurements, "Front interscye length", Centimeter, -13.7, 13.7, 0.0, None, "MetaHuman `Front Interscye Length` (cm). Positive widens the front upper chest between the shoulder points; arms are excluded."],
    MeasurementUpperArmLength: ["measurements.upper_arm_length", Measurements, "Upper arm length", Centimeter, -14.2, 14.2, 0.0, None, "MetaHuman `Upper Arm Length` (cm). Positive lengthens the shoulder-to-elbow segment; the elbow and everything distal move outward."],
    MeasurementLowerArmLength: ["measurements.lower_arm_length", Measurements, "Lower arm length", Centimeter, -8.4, 8.4, 0.0, None, "MetaHuman `Lower Arm Length` (cm). Positive lengthens the elbow-to-wrist segment; the wrist and hand move outward."],
    MeasurementElbow: ["measurements.elbow", Measurements, "Elbow", Centimeter, -15.7, 15.7, 0.0, None, "MetaHuman `Elbow` circumference (cm). Positive expands the elbow band radially around the arm axis."],
    MeasurementWrist: ["measurements.wrist", Measurements, "Wrist", Centimeter, -10.3, 10.3, 0.0, None, "MetaHuman `Wrist` circumference (cm). Positive expands the wrist band radially around the arm axis."],
    MeasurementNeckBase: ["measurements.neck_base", Measurements, "Neck base", Centimeter, -15.7, 15.7, 0.0, None, "MetaHuman `Neck Base` circumference (cm). Positive expands the neck-base band radially; distinct from `proportions.neck_girth`."],
    MeasurementNeckToWaist: ["measurements.neck_to_waist", Measurements, "Neck to waist", Centimeter, -12.8, 12.8, 0.0, None, "MetaHuman `Neck to Waist` length (cm). Positive stretches the torso vertically from the waist line to the neck base/shoulder line."],
    MeasurementShoulderToApex: ["measurements.shoulder_to_apex", Measurements, "Shoulder to apex", Centimeter, -12.3, 12.3, 0.0, None, "MetaHuman `Shoulder to Apex` (cm); affects chest shaping. Positive raises the breast mound (apex) relative to the shoulder line."],
    MeasurementHandCircumference: ["measurements.hand_circumference", Measurements, "Hand circumference", Centimeter, -9.8, 9.8, 0.0, None, "MetaHuman `Hand Circumference` (cm). Positive expands the hand cross-section radially around the arm axis."],
}

/// Errors raised by registry lookup, control-state validation and evaluation.
#[derive(Clone, Debug, PartialEq, Error)]
pub enum BodyControlError {
    #[error("unknown body control `{0}`")]
    UnknownControl(String),
    #[error("body control `{control}` value {value} is outside [{min}, {max}]")]
    OutOfRange {
        control: &'static str,
        value: f32,
        min: f32,
        max: f32,
    },
    #[error("body control `{control}` value is not finite")]
    NonFinite { control: &'static str },
    #[error("unsupported body-control schema `{found}` (expected `{expected}`)")]
    Schema {
        found: String,
        expected: &'static str,
    },
    #[error(
        "linked symmetry requires `{left}` ({left_value}) and `{right}` ({right_value}) to match"
    )]
    SymmetryMismatch {
        left: &'static str,
        right: &'static str,
        left_value: f32,
        right_value: f32,
    },
    #[error("invalid body-control base: {0}")]
    InvalidBase(&'static str),
    #[error("body measurement `{measurement}` is not finite")]
    NonFiniteMeasurement { measurement: &'static str },
    #[error("body measurement set is missing `{0}`")]
    MissingMeasurement(&'static str),
    #[error(
        "body measurement `{measurement}` is read-only in the MetaHuman parametric editor and has no offset control"
    )]
    ReadOnlyMeasurement { measurement: &'static str },
}

fn default_state_schema() -> String {
    BODY_CONTROLS_SCHEMA.to_owned()
}

/// A serialisable body-control state: sparse overrides plus a symmetry policy.
///
/// A missing control uses its registry default. Values are validated against
/// the registry on `set`, on deserialisation and again before evaluation.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct BodyControlState {
    schema: String,
    symmetry: BodyControlSymmetry,
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    values: BTreeMap<BodyControlId, f32>,
}

impl Default for BodyControlState {
    fn default() -> Self {
        Self {
            schema: default_state_schema(),
            symmetry: BodyControlSymmetry::Linked,
            values: BTreeMap::new(),
        }
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct BodyControlStateWire {
    #[serde(default = "default_state_schema")]
    schema: String,
    #[serde(default)]
    symmetry: BodyControlSymmetry,
    #[serde(default)]
    values: BTreeMap<BodyControlId, f32>,
}

impl<'de> Deserialize<'de> for BodyControlState {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let wire = BodyControlStateWire::deserialize(deserializer)?;
        if wire.schema != BODY_CONTROLS_SCHEMA {
            return Err(D::Error::custom(format!(
                "unsupported body-control schema `{}` (expected `{BODY_CONTROLS_SCHEMA}`)",
                wire.schema
            )));
        }
        let state = Self {
            schema: wire.schema,
            symmetry: wire.symmetry,
            values: wire.values,
        };
        state.validate().map_err(D::Error::custom)?;
        Ok(state)
    }
}

impl BodyControlState {
    /// Creates an all-default, linked state.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// The schema token this state was serialised with.
    #[must_use]
    pub fn schema(&self) -> &str {
        &self.schema
    }

    /// Current bilateral editing policy.
    #[must_use]
    pub fn symmetry(&self) -> BodyControlSymmetry {
        self.symmetry
    }

    /// Changes the bilateral editing policy.
    ///
    /// Switching to [`BodyControlSymmetry::Linked`] fails if any bilateral
    /// pair is currently different; call [`Self::mirror_left_to_right`] first
    /// to make the state symmetric.
    pub fn set_symmetry(&mut self, symmetry: BodyControlSymmetry) -> Result<(), BodyControlError> {
        if symmetry == BodyControlSymmetry::Linked {
            self.ensure_linked()?;
        }
        self.symmetry = symmetry;
        Ok(())
    }

    /// Copies the left value of every bilateral pair onto the right.
    /// Central controls are unaffected.
    pub fn mirror_left_to_right(&mut self) {
        for spec in BODY_CONTROL_SPECS {
            let Some(BodyControlSide::Left) = spec.side else {
                continue;
            };
            let Some(partner) = spec.bilateral_pair() else {
                continue;
            };
            let value = self.value(spec.id);
            if value == partner.spec().default {
                self.values.remove(&partner);
            } else {
                self.values.insert(partner, value);
            }
        }
    }

    /// Validates that every linked pair has matching values.
    fn ensure_linked(&self) -> Result<(), BodyControlError> {
        for spec in BODY_CONTROL_SPECS {
            let Some(BodyControlSide::Left) = spec.side else {
                continue;
            };
            let Some(partner) = spec.bilateral_pair() else {
                continue;
            };
            let left_value = self.value(spec.id);
            let right_value = self.value(partner);
            if left_value != right_value {
                return Err(BodyControlError::SymmetryMismatch {
                    left: spec.name,
                    right: partner.name(),
                    left_value,
                    right_value,
                });
            }
        }
        Ok(())
    }

    /// Returns the effective value (override or default).
    #[must_use]
    pub fn value(&self, id: BodyControlId) -> f32 {
        self.values.get(&id).copied().unwrap_or(id.spec().default)
    }

    /// Whether this control has an explicit override.
    #[must_use]
    pub fn is_overridden(&self, id: BodyControlId) -> bool {
        self.values.contains_key(&id)
    }

    /// Iterate explicit overrides in registry order.
    pub fn overrides(&self) -> impl Iterator<Item = (BodyControlId, f32)> + '_ {
        BODY_CONTROL_SPECS
            .iter()
            .filter_map(|spec| self.values.get(&spec.id).map(|&v| (spec.id, v)))
    }

    /// Number of explicit overrides.
    #[must_use]
    pub fn override_count(&self) -> usize {
        self.values.len()
    }

    /// Validates range, finiteness and the symmetry policy.
    pub fn validate(&self) -> Result<(), BodyControlError> {
        if self.schema != BODY_CONTROLS_SCHEMA {
            return Err(BodyControlError::Schema {
                found: self.schema.clone(),
                expected: BODY_CONTROLS_SCHEMA,
            });
        }
        for (&id, &value) in &self.values {
            let spec = id.spec();
            validate_value(spec, value)?;
        }
        if self.symmetry == BodyControlSymmetry::Linked {
            self.ensure_linked()?;
        }
        Ok(())
    }

    /// Sets a control value.
    ///
    /// Non-finite and out-of-range values are rejected without changing the
    /// state. In `Linked` mode a bilateral edit is mirrored to its partner.
    pub fn set(&mut self, id: BodyControlId, value: f32) -> Result<(), BodyControlError> {
        let spec = id.spec();
        validate_value(spec, value)?;
        write_override(&mut self.values, id, value);
        if self.symmetry == BodyControlSymmetry::Linked {
            if let Some(partner) = spec.bilateral_pair() {
                write_override(&mut self.values, partner, value);
            }
        }
        Ok(())
    }

    /// Removes one override (and its linked partner) so it returns to default.
    pub fn reset(&mut self, id: BodyControlId) {
        self.values.remove(&id);
        if let Some(partner) = id.spec().bilateral_pair() {
            self.values.remove(&partner);
        }
    }

    /// Removes every override; symmetry mode is retained.
    pub fn reset_all(&mut self) {
        self.values.clear();
    }

    /// Materialises the phenotype described by this state (age, build, and
    /// skin elasticity). `age.skin_elasticity` follows `age.years` unless it
    /// was explicitly overridden.
    #[must_use]
    pub fn phenotype(&self) -> AnatomicalPhenotypeParams {
        let age = self.value(BodyControlId::AgeYears);
        let elasticity = if self.is_overridden(BodyControlId::AgeSkinElasticity) {
            self.value(BodyControlId::AgeSkinElasticity)
        } else {
            AnatomicalPhenotypeParams::expected_skin_elasticity(age)
        };
        AnatomicalPhenotypeParams {
            age_years: age,
            sex_spectrum: self.value(BodyControlId::BuildSexSpectrum),
            muscle_mass: self.value(BodyControlId::BuildMuscleMass),
            body_fat: self.value(BodyControlId::BuildBodyFat),
            bone_frame_robustness: self.value(BodyControlId::BuildBoneFrame),
            shoulder_to_hip_ratio: self.value(BodyControlId::BuildShoulderToHipRatio),
            pelvic_tilt_deg: self.value(BodyControlId::BuildPelvicTilt),
            ribcage_depth: self.value(BodyControlId::BuildRibcageDepth),
            abdominal_distension: self.value(BodyControlId::BuildAbdominalDistension),
            posture_arch: self.value(BodyControlId::BuildPostureArch),
            skin_elasticity: elasticity,
        }
        .clamped()
    }

    /// Seeds age/build/elasticity overrides from an existing phenotype (for
    /// example a calibrated `PersonaBodyPreset` phenotype). Only values that
    /// differ from the canonical defaults become explicit overrides.
    #[must_use]
    pub fn from_phenotype(phenotype: &AnatomicalPhenotypeParams) -> Self {
        let p = phenotype.clamped();
        let mut state = Self::default();
        let mapped: [(BodyControlId, f32); 9] = [
            (BodyControlId::AgeYears, p.age_years),
            (BodyControlId::BuildMuscleMass, p.muscle_mass),
            (BodyControlId::BuildBodyFat, p.body_fat),
            (BodyControlId::BuildBoneFrame, p.bone_frame_robustness),
            (BodyControlId::BuildSexSpectrum, p.sex_spectrum),
            (
                BodyControlId::BuildShoulderToHipRatio,
                p.shoulder_to_hip_ratio,
            ),
            (BodyControlId::BuildRibcageDepth, p.ribcage_depth),
            (
                BodyControlId::BuildAbdominalDistension,
                p.abdominal_distension,
            ),
            (BodyControlId::BuildPelvicTilt, p.pelvic_tilt_deg),
        ];
        for (id, value) in mapped {
            if value != id.spec().default {
                let _ = state.set(id, value);
            }
        }
        if p.posture_arch != 0.0 {
            let _ = state.set(BodyControlId::BuildPostureArch, p.posture_arch);
        }
        let expected = AnatomicalPhenotypeParams::expected_skin_elasticity(p.age_years);
        if (p.skin_elasticity - expected).abs() > 1e-6 {
            let _ = state.set(BodyControlId::AgeSkinElasticity, p.skin_elasticity);
        }
        state
    }

    /// Converts a calibrated [`PersonaBodyPreset`] into a control state that
    /// reproduces its calibrated measurements when evaluated on the canonical
    /// default measurements.
    ///
    /// This is the bridge between the legacy six-preset calibration table and
    /// the continuous body-control system: build comes from the preset
    /// phenotype, proportions are the offset from the phenotype-only synthesis
    /// to the preset's published measurement table. Rounding is below 0.01 cm.
    pub fn from_preset(preset: PersonaBodyPreset) -> Result<Self, BodyControlError> {
        let mut state = Self::from_phenotype(&preset.phenotype());
        let base = BodyMeasurements::default();
        let target = preset.measurements();
        let s = normalized_phenotype_measurements(&preset.phenotype(), &base);
        let rows = [
            (
                BodyControlId::ProportionHeight,
                target.height_cm - s.height_cm,
            ),
            (
                BodyControlId::ProportionShoulderWidth,
                target.shoulder_width_cm - s.shoulder_width_cm,
            ),
            (
                BodyControlId::ProportionChestGirth,
                target.chest_cm - s.chest_cm,
            ),
            (
                BodyControlId::ProportionWaistGirth,
                target.waist_cm - s.waist_cm,
            ),
            (
                BodyControlId::ProportionHipGirth,
                target.hips_cm - s.hips_cm,
            ),
            (
                BodyControlId::ProportionInseam,
                target.inseam_cm - s.inseam_cm,
            ),
            (
                BodyControlId::ProportionArmLength,
                target.arm_length_cm - s.arm_length_cm,
            ),
        ];
        for (id, delta) in rows {
            if delta.abs() > 1e-6 {
                state.set(id, delta)?;
            }
        }
        Ok(state)
    }
}

fn validate_value(spec: &BodyControlSpec, value: f32) -> Result<(), BodyControlError> {
    if !value.is_finite() {
        return Err(BodyControlError::NonFinite { control: spec.name });
    }
    if value < spec.min || value > spec.max {
        return Err(BodyControlError::OutOfRange {
            control: spec.name,
            value,
            min: spec.min,
            max: spec.max,
        });
    }
    Ok(())
}

fn write_override(values: &mut BTreeMap<BodyControlId, f32>, id: BodyControlId, value: f32) {
    if value == id.spec().default {
        values.remove(&id);
    } else {
        values.insert(id, value);
    }
}

/// Namespace for querying the canonical body-control registry.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BodyControlRegistry;

impl BodyControlRegistry {
    /// Every registered control, in authoring order.
    #[must_use]
    pub const fn all() -> &'static [BodyControlSpec] {
        BODY_CONTROL_SPECS
    }

    /// Metadata for one control.
    #[must_use]
    pub fn get(id: BodyControlId) -> &'static BodyControlSpec {
        id.spec()
    }

    /// Finds a control by canonical dotted name.
    #[must_use]
    pub fn lookup(name: &str) -> Option<&'static BodyControlSpec> {
        BODY_CONTROL_SPECS.iter().find(|spec| spec.name == name)
    }

    /// Iterates one settings group in registry order.
    pub fn in_group(group: BodyControlGroup) -> impl Iterator<Item = &'static BodyControlSpec> {
        BODY_CONTROL_SPECS
            .iter()
            .filter(move |spec| spec.group == group)
    }

    /// Number of canonical controls in the registry.
    #[must_use]
    pub const fn len() -> usize {
        BODY_CONTROL_SPECS.len()
    }
}

/// Absolute measurement identifier shaped after the live MetaHuman 5.9
/// parametric body constraint table captured on 2026-12-20
/// (`docs/persona/body-controls-ue59-constraints.json`).
///
/// The 27 variants are the measurement constraints. The three latent axes in
/// the same table (`Fat`, `Masculine/Feminine`, `Muscularity`) use a different
/// numeric scale and are represented by `build.body_fat`, `build.sex_spectrum`
/// and `build.muscle_mass`; they are intentionally not part of this absolute
/// measurement set.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BodyMeasurementId {
    Height,
    Chest,
    BustSpan,
    Underbust,
    Waist,
    Rise,
    Inseam,
    Hip,
    HighHip,
    NeckBase,
    Neck,
    Thigh,
    Knee,
    Calf,
    FrontInterscyeLength,
    UpperArmLength,
    LowerArmLength,
    Bicep,
    Elbow,
    Wrist,
    NeckToWaist,
    AcrossShoulder,
    ShoulderHeight,
    ShoulderToApex,
    NeckLength,
    Forearm,
    HandCircumference,
}

/// Static description of one MetaHuman-shaped absolute measurement.
///
/// `captured_target`, `captured_unscaled` and `captured_scaled` are copied
/// from the UE 5.9 probe output for the MC Tina character: they are evidence
/// of the table that the MetaHuman editor exposes, **not** universal human
/// bounds or our own canonical neutral values. `name` is the stable
/// snake_case API key; `ue_name` is the exact display name from UE 5.9.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BodyMeasurementSpec {
    /// Typed identifier.
    pub id: BodyMeasurementId,
    /// Exact `FMetaHumanCharacterBodyConstraint.Name` from the UE 5.9 probe.
    pub ue_name: &'static str,
    /// Stable snake_case API key.
    pub name: &'static str,
    /// Meaning and unit note.
    pub summary: &'static str,
    /// False for constraints the UE 5.9 parametric panel marks read-only
    /// (`Rise`, `Shoulder Height`).
    pub editable: bool,
    /// The canonical offset control this absolute value drives. `None` only
    /// for the two read-only constraints.
    pub control: Option<BodyControlId>,
    /// MC Tina's captured target, in centimetres (unitless only for latent axes,
    /// which are not listed here).
    pub captured_target: f32,
    /// Captured min/max with `bScaleMeasurementRangesWithHeight = false`.
    pub captured_unscaled: (f32, f32),
    /// Captured min/max with `bScaleMeasurementRangesWithHeight = true`.
    pub captured_scaled: (f32, f32),
}

impl BodyMeasurementId {
    /// Every MetaHuman-shaped absolute measurement, in UE constraint order.
    pub const ALL: &'static [BodyMeasurementId] = &[
        Self::Height,
        Self::Chest,
        Self::BustSpan,
        Self::Underbust,
        Self::Waist,
        Self::Rise,
        Self::Inseam,
        Self::Hip,
        Self::HighHip,
        Self::NeckBase,
        Self::Neck,
        Self::Thigh,
        Self::Knee,
        Self::Calf,
        Self::FrontInterscyeLength,
        Self::UpperArmLength,
        Self::LowerArmLength,
        Self::Bicep,
        Self::Elbow,
        Self::Wrist,
        Self::NeckToWaist,
        Self::AcrossShoulder,
        Self::ShoulderHeight,
        Self::ShoulderToApex,
        Self::NeckLength,
        Self::Forearm,
        Self::HandCircumference,
    ];

    /// Metadata for this measurement.
    #[must_use]
    pub fn spec(self) -> &'static BodyMeasurementSpec {
        &BODY_MEASUREMENT_SPECS[self as usize]
    }

    /// Stable snake_case key.
    #[must_use]
    pub fn name(self) -> &'static str {
        self.spec().name
    }

    /// Exact UE 5.9 display name (for example `Bust Span`).
    #[must_use]
    pub fn ue_name(self) -> &'static str {
        self.spec().ue_name
    }

    /// True when the UE 5.9 panel exposes an editable constraint for it.
    #[must_use]
    pub fn is_editable(self) -> bool {
        self.spec().editable
    }

    /// The canonical offset control this absolute value maps to.
    #[must_use]
    pub fn control(self) -> Option<BodyControlId> {
        self.spec().control
    }

    /// The captured UE range, optionally height-scaled by the UE heuristic.
    #[must_use]
    pub fn captured_range(self, height_scaled: bool) -> (f32, f32) {
        let spec = self.spec();
        if height_scaled {
            spec.captured_scaled
        } else {
            spec.captured_unscaled
        }
    }
}

impl fmt::Display for BodyMeasurementId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// Complete MetaHuman 5.9-shaped absolute measurement table, in UE order.
pub static BODY_MEASUREMENT_SPECS: &[BodyMeasurementSpec] = &[
    BodyMeasurementSpec {
        id: BodyMeasurementId::Height,
        ue_name: "Height",
        name: "height",
        summary: "Height (cm).",
        editable: true,
        control: Some(BodyControlId::ProportionHeight),
        captured_target: 168.503,
        captured_unscaled: (131.926, 214.991),
        captured_scaled: (131.926, 214.991),
    },
    BodyMeasurementSpec {
        id: BodyMeasurementId::Chest,
        ue_name: "Chest",
        name: "chest",
        summary: "Chest/bust circumference (cm).",
        editable: true,
        control: Some(BodyControlId::ProportionChestGirth),
        captured_target: 72.5964,
        captured_unscaled: (73.2923, 156.357),
        captured_scaled: (80.1774, 135.574),
    },
    BodyMeasurementSpec {
        id: BodyMeasurementId::BustSpan,
        ue_name: "Bust Span",
        name: "bust_span",
        summary: "Bust span (cm).",
        editable: true,
        control: Some(BodyControlId::MeasurementBustSpan),
        captured_target: 15.6439,
        captured_unscaled: (13.6812, 35.1803),
        captured_scaled: (16.6935, 29.1643),
    },
    BodyMeasurementSpec {
        id: BodyMeasurementId::Underbust,
        ue_name: "Underbust",
        name: "underbust",
        summary: "Underbust circumference (cm).",
        editable: true,
        control: Some(BodyControlId::MeasurementUnderbust),
        captured_target: 54.2289,
        captured_unscaled: (60.5883, 161.243),
        captured_scaled: (69.1947, 131.163),
    },
    BodyMeasurementSpec {
        id: BodyMeasurementId::Waist,
        ue_name: "Waist",
        name: "waist",
        summary: "Waist circumference (cm).",
        editable: true,
        control: Some(BodyControlId::ProportionWaistGirth),
        captured_target: 44.3205,
        captured_unscaled: (53.7477, 156.357),
        captured_scaled: (60.2024, 137.215),
    },
    BodyMeasurementSpec {
        id: BodyMeasurementId::Rise,
        ue_name: "Rise",
        name: "rise",
        summary: "Top of waistband in front to top of waistband at the back; read-only in the MetaHuman parametric editor.",
        editable: false,
        control: None,
        captured_target: 66.4706,
        captured_unscaled: (56.6794, 136.812),
        captured_scaled: (56.6794, 136.812),
    },
    BodyMeasurementSpec {
        id: BodyMeasurementId::Inseam,
        ue_name: "Inseam",
        name: "inseam",
        summary: "Floor to crotch length (cm).",
        editable: true,
        control: Some(BodyControlId::ProportionInseam),
        captured_target: 79.6852,
        captured_unscaled: (46.9071, 107.495),
        captured_scaled: (64.9804, 76.8683),
    },
    BodyMeasurementSpec {
        id: BodyMeasurementId::Hip,
        ue_name: "Hip",
        name: "hip",
        summary: "Hip circumference (cm).",
        editable: true,
        control: Some(BodyControlId::ProportionHipGirth),
        captured_target: 84.0303,
        captured_unscaled: (74.2695, 161.243),
        captured_scaled: (86.3184, 142.101),
    },
    BodyMeasurementSpec {
        id: BodyMeasurementId::HighHip,
        ue_name: "High Hip",
        name: "high_hip",
        summary: "High hip circumference (cm).",
        editable: true,
        control: Some(BodyControlId::MeasurementHighHip),
        captured_target: 64.3277,
        captured_unscaled: (64.4972, 161.243),
        captured_scaled: (71.3823, 142.101),
    },
    BodyMeasurementSpec {
        id: BodyMeasurementId::NeckBase,
        ue_name: "Neck Base",
        name: "neck_base",
        summary: "Neck base circumference (cm).",
        editable: true,
        control: Some(BodyControlId::MeasurementNeckBase),
        captured_target: 27.7334,
        captured_unscaled: (32.2486, 63.52),
        captured_scaled: (32.2486, 55.3163),
    },
    BodyMeasurementSpec {
        id: BodyMeasurementId::Neck,
        ue_name: "Neck",
        name: "neck",
        summary: "Neck circumference (cm).",
        editable: true,
        control: Some(BodyControlId::ProportionNeckGirth),
        captured_target: 28.8114,
        captured_unscaled: (30.2941, 54.7249),
        captured_scaled: (30.2941, 48.7089),
    },
    BodyMeasurementSpec {
        id: BodyMeasurementId::Thigh,
        ue_name: "Thigh",
        name: "thigh",
        summary: "Thigh circumference (cm).",
        editable: true,
        control: Some(BodyControlId::ProportionThighGirth),
        captured_target: 47.7665,
        captured_unscaled: (38.112, 102.609),
        captured_scaled: (43.2758, 77.9981),
    },
    BodyMeasurementSpec {
        id: BodyMeasurementId::Knee,
        ue_name: "Knee",
        name: "knee",
        summary: "Knee circumference (cm).",
        editable: true,
        control: Some(BodyControlId::MeasurementKnee),
        captured_target: 25.7662,
        captured_unscaled: (25.408, 55.7021),
        captured_scaled: (29.7112, 46.4046),
    },
    BodyMeasurementSpec {
        id: BodyMeasurementId::Calf,
        ue_name: "Calf",
        name: "calf",
        summary: "Calf circumference (cm); paired left/right calf girth control.",
        editable: true,
        control: Some(BodyControlId::CalfLeftGirth),
        captured_target: 30.3833,
        captured_unscaled: (25.408, 58.6338),
        captured_scaled: (28.8505, 48.7894),
    },
    BodyMeasurementSpec {
        id: BodyMeasurementId::FrontInterscyeLength,
        ue_name: "Front Interscye Length",
        name: "front_interscye_length",
        summary: "Front interscye width (cm).",
        editable: true,
        control: Some(BodyControlId::MeasurementFrontInterscyeLength),
        captured_target: 27.5068,
        captured_unscaled: (26.3852, 53.7477),
        captured_scaled: (28.9671, 48.8255),
    },
    BodyMeasurementSpec {
        id: BodyMeasurementId::UpperArmLength,
        ue_name: "Upper Arm Length",
        name: "upper_arm_length",
        summary: "Upper arm length (cm).",
        editable: true,
        control: Some(BodyControlId::MeasurementUpperArmLength),
        captured_target: 28.0065,
        captured_unscaled: (24.4308, 52.7705),
        captured_scaled: (30.0249, 39.6446),
    },
    BodyMeasurementSpec {
        id: BodyMeasurementId::LowerArmLength,
        ue_name: "Lower Arm Length",
        name: "lower_arm_length",
        summary: "Lower arm length (cm).",
        editable: true,
        control: Some(BodyControlId::MeasurementLowerArmLength),
        captured_target: 22.739,
        captured_unscaled: (17.5901, 34.2031),
        captured_scaled: (19.3114, 27.6401),
    },
    BodyMeasurementSpec {
        id: BodyMeasurementId::Bicep,
        ue_name: "Bicep",
        name: "bicep",
        summary: "Bicep circumference (cm).",
        editable: true,
        control: Some(BodyControlId::ProportionUpperArmGirth),
        captured_target: 19.9331,
        captured_unscaled: (19.5446, 61.5655),
        captured_scaled: (22.1265, 49.5335),
    },
    BodyMeasurementSpec {
        id: BodyMeasurementId::Elbow,
        ue_name: "Elbow",
        name: "elbow",
        summary: "Elbow circumference (cm).",
        editable: true,
        control: Some(BodyControlId::MeasurementElbow),
        captured_target: 17.7966,
        captured_unscaled: (15.6357, 46.9071),
        captured_scaled: (16.9266, 38.1565),
    },
    BodyMeasurementSpec {
        id: BodyMeasurementId::Wrist,
        ue_name: "Wrist",
        name: "wrist",
        summary: "Wrist circumference (cm).",
        editable: true,
        control: Some(BodyControlId::MeasurementWrist),
        captured_target: 10.3304,
        captured_unscaled: (10.7495, 31.2714),
        captured_scaled: (11.6102, 24.7084),
    },
    BodyMeasurementSpec {
        id: BodyMeasurementId::NeckToWaist,
        ue_name: "Neck to Waist",
        name: "neck_to_waist",
        summary: "Neck to waist length (cm).",
        editable: true,
        control: Some(BodyControlId::MeasurementNeckToWaist),
        captured_target: 31.8912,
        captured_unscaled: (26.3852, 51.7932),
        captured_scaled: (26.3852, 43.5895),
    },
    BodyMeasurementSpec {
        id: BodyMeasurementId::AcrossShoulder,
        ue_name: "Across Shoulder",
        name: "across_shoulder",
        summary: "Shoulder width (cm).",
        editable: true,
        control: Some(BodyControlId::ProportionShoulderWidth),
        captured_target: 25.5349,
        captured_unscaled: (21.4991, 52.7705),
        captured_scaled: (24.9416, 45.1137),
    },
    BodyMeasurementSpec {
        id: BodyMeasurementId::ShoulderHeight,
        ue_name: "Shoulder Height",
        name: "shoulder_height",
        summary: "Floor to shoulder height; read-only in the MetaHuman parametric editor.",
        editable: false,
        control: None,
        captured_target: 144.111,
        captured_unscaled: (109.45, 187.628),
        captured_scaled: (109.45, 187.628),
    },
    BodyMeasurementSpec {
        id: BodyMeasurementId::ShoulderToApex,
        ue_name: "Shoulder to Apex",
        name: "shoulder_to_apex",
        summary: "Shoulder to apex (cm); affects chest shaping.",
        editable: true,
        control: Some(BodyControlId::MeasurementShoulderToApex),
        captured_target: 23.6619,
        captured_unscaled: (18.5674, 42.9981),
        captured_scaled: (19.428, 35.3414),
    },
    BodyMeasurementSpec {
        id: BodyMeasurementId::NeckLength,
        ue_name: "Neck Length",
        name: "neck_length",
        summary: "Neck length (cm).",
        editable: true,
        control: Some(BodyControlId::ProportionNeckLength),
        captured_target: 7.9849,
        captured_unscaled: (3.90892, 17.5901),
        captured_scaled: (5.63019, 12.121),
    },
    BodyMeasurementSpec {
        id: BodyMeasurementId::Forearm,
        ue_name: "Forearm",
        name: "forearm",
        summary: "Forearm circumference (cm).",
        editable: true,
        control: Some(BodyControlId::ProportionForearmGirth),
        captured_target: 17.2691,
        captured_unscaled: (13.6812, 48.8615),
        captured_scaled: (18.4147, 39.0171),
    },
    BodyMeasurementSpec {
        id: BodyMeasurementId::HandCircumference,
        ue_name: "Hand Circumference",
        name: "hand_circumference",
        summary: "Hand circumference (cm).",
        editable: true,
        control: Some(BodyControlId::MeasurementHandCircumference),
        captured_target: 17.4447,
        captured_unscaled: (11.7268, 31.2714),
        captured_scaled: (17.3209, 23.6146),
    },
];

/// Namespace for querying the MetaHuman-shaped absolute measurement table.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BodyMeasurementRegistry;

impl BodyMeasurementRegistry {
    /// Every absolute measurement in UE constraint-table order.
    #[must_use]
    pub const fn all() -> &'static [BodyMeasurementSpec] {
        BODY_MEASUREMENT_SPECS
    }

    /// Finds a measurement by its snake_case API name.
    #[must_use]
    pub fn lookup(name: &str) -> Option<&'static BodyMeasurementSpec> {
        BODY_MEASUREMENT_SPECS.iter().find(|spec| spec.name == name)
    }

    /// Finds a measurement by its exact UE 5.9 display name (case-sensitive).
    #[must_use]
    pub fn lookup_ue_name(ue_name: &str) -> Option<&'static BodyMeasurementSpec> {
        BODY_MEASUREMENT_SPECS
            .iter()
            .find(|spec| spec.ue_name == ue_name)
    }

    /// Number of measurements in the absolute table (27).
    #[must_use]
    pub const fn len() -> usize {
        BODY_MEASUREMENT_SPECS.len()
    }
}

impl BodyControlId {
    /// The MetaHuman-shaped absolute measurement this offset control maps to,
    /// if any. Works for both the existing mapped controls (for example
    /// `ProportionWaistGirth` → `Waist`) and the 13 added `measurements.*`
    /// controls. The paired calf controls both represent `Calf`; the left one
    /// is the canonical mapping (read both sides via [`BodyMeasurementValues`]).
    #[must_use]
    pub fn measurement(self) -> Option<BodyMeasurementId> {
        BODY_MEASUREMENT_SPECS
            .iter()
            .find(|spec| spec.control == Some(self))
            .map(|spec| spec.id)
    }
}

/// A complete absolute measurement set for the 27 MetaHuman-shaped measures.
///
/// This is an authoring conversion type, not the evaluated mesh geometry.
/// Values are centimetres. Build the neutral set with
/// [`BodyMeasurementValues::reference`], then pass it through
/// [`BodyControlState::from_measurements`] to get offset controls.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct BodyMeasurementValues {
    values: BTreeMap<BodyMeasurementId, f32>,
}

impl BodyMeasurementValues {
    /// Absolute reference values for a base body at the default control state.
    ///
    /// The six fields that `BodyMeasurements` owns directly come from the
    /// base (`height`, `chest`, `waist`, `hip`, `inseam`, `across_shoulder`).
    /// For all remaining constraints no absolute neutral exists in the
    /// `BodyMeasurements` struct, so this function scales the captured MC Tina
    /// target by `base.height_cm / 168.503` (the captured Height target). That
    /// is a documented reference estimator for the converter, not an
    /// anthropometric measurement of an arbitrary mesh. Callers with external
    /// measurements should overwrite the values they know.
    #[must_use]
    pub fn reference(base: &BodyControlBase) -> Self {
        let reference_height = BodyMeasurementId::Height.spec().captured_target;
        let height_scale = base.reference_measurements.height_cm / reference_height;
        let mut values = BTreeMap::new();
        for spec in BODY_MEASUREMENT_SPECS {
            let value = match spec.id {
                BodyMeasurementId::Height => base.reference_measurements.height_cm,
                BodyMeasurementId::Chest => base.reference_measurements.chest_cm,
                BodyMeasurementId::Waist => base.reference_measurements.waist_cm,
                BodyMeasurementId::Hip => base.reference_measurements.hips_cm,
                BodyMeasurementId::Inseam => base.reference_measurements.inseam_cm,
                BodyMeasurementId::AcrossShoulder => base.reference_measurements.shoulder_width_cm,
                _ => spec.captured_target * height_scale,
            };
            values.insert(spec.id, value);
        }
        Self { values }
    }

    /// Returns the value for one measurement, if present.
    #[must_use]
    pub fn get(&self, id: BodyMeasurementId) -> Option<f32> {
        self.values.get(&id).copied()
    }

    /// Sets one measurement; non-finite values are rejected. The captured UE
    /// range is deliberately *not* enforced as a hard bound because it is one
    /// character's table, not a universal human range.
    pub fn set(&mut self, id: BodyMeasurementId, value: f32) -> Result<(), BodyControlError> {
        if !value.is_finite() {
            return Err(BodyControlError::NonFiniteMeasurement {
                measurement: id.name(),
            });
        }
        self.values.insert(id, value);
        Ok(())
    }

    /// Iterates values in UE constraint-table order (missing entries skipped).
    pub fn entries(&self) -> impl Iterator<Item = (BodyMeasurementId, f32)> + '_ {
        BODY_MEASUREMENT_SPECS
            .iter()
            .filter_map(|spec| self.values.get(&spec.id).map(|&v| (spec.id, v)))
    }

    /// Number of stored measurements.
    #[must_use]
    pub fn len(&self) -> usize {
        self.values.len()
    }

    /// True when the set contains no measurements.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }
}

impl BodyControlState {
    /// Converts this offset state into absolute MetaHuman-shaped measurement
    /// values relative to `base`'s reference profile.
    ///
    /// This is a **control-space** conversion:
    /// `absolute = BodyMeasurementValues::reference(base) + mapped control offset`.
    /// It includes the `proportions.*` girth/length offsets and the
    /// `measurements.*` offsets, plus paired `calf.{left,right}.girth` averaged.
    /// It does not fold in independent phenotype scaling from `age.*`/`build.*`
    /// (set those through the phenotype adapter; use
    /// [`evaluate_body_controls`] for the evaluated seven-field
    /// `BodyMeasurements`). Use [`Self::from_measurements`] for the inverse.
    #[must_use]
    pub fn to_measurements(&self, base: &BodyControlBase) -> BodyMeasurementValues {
        let mut out = BodyMeasurementValues::reference(base);
        for spec in BODY_MEASUREMENT_SPECS {
            let Some(control) = spec.control else {
                continue;
            };
            let offset = if spec.id == BodyMeasurementId::Calf {
                0.5 * (self.value(BodyControlId::CalfLeftGirth)
                    + self.value(BodyControlId::CalfRightGirth))
            } else {
                self.value(control)
            };
            if let Some(slot) = out.values.get_mut(&spec.id) {
                *slot += offset;
            }
        }
        out
    }

    /// Replaces the measurement-offset controls with offsets that make
    /// [`Self::to_measurements`] return `targets`.
    ///
    /// The returned state starts from default (linked symmetry) and sets only
    /// measurement-offset controls: `proportions.*` for measurements that map
    /// directly to `BodyMeasurements`, and `measurements.*` for the added
    /// table. Age/build phenotype and soft-tissue fields are not set. Changing
    /// the two read-only UE constraints (`Rise`, `Shoulder Height`) beyond the
    /// reference values returns [`BodyControlError::ReadOnlyMeasurement`];
    /// setting an offset beyond its canonical range returns
    /// [`BodyControlError::OutOfRange`].
    ///
    /// # Examples
    ///
    /// ```
    /// use foreplay_persona::{
    ///     BodyControlBase, BodyControlId, BodyControlState, BodyMeasurementId,
    ///     BodyMeasurementValues, BodyMeasurements,
    /// };
    ///
    /// let base = BodyControlBase::new(Vec::new(), BodyMeasurements::default());
    /// let mut targets = BodyMeasurementValues::reference(&base);
    /// targets.set(BodyMeasurementId::Waist, 85.0).unwrap();
    /// let state = BodyControlState::from_measurements(&base, &targets).unwrap();
    /// assert!((state.value(BodyControlId::ProportionWaistGirth) - 5.0).abs() < 1e-4);
    /// assert_eq!(state.to_measurements(&base).get(BodyMeasurementId::Waist), Some(85.0));
    /// ```
    pub fn from_measurements(
        base: &BodyControlBase,
        targets: &BodyMeasurementValues,
    ) -> Result<Self, BodyControlError> {
        let reference = BodyMeasurementValues::reference(base);
        let mut state = Self::default();
        for spec in BODY_MEASUREMENT_SPECS {
            let target = targets
                .get(spec.id)
                .ok_or(BodyControlError::MissingMeasurement(spec.name))?;
            if !target.is_finite() {
                return Err(BodyControlError::NonFiniteMeasurement {
                    measurement: spec.name,
                });
            }
            let reference_value = reference
                .get(spec.id)
                .expect("reference defines every measurement");
            let delta = target - reference_value;
            match spec.control {
                Some(control) => state.set(control, delta)?,
                None => {
                    if delta.abs() > 1e-4 {
                        return Err(BodyControlError::ReadOnlyMeasurement {
                            measurement: spec.name,
                        });
                    }
                }
            }
        }
        Ok(state)
    }
}

/// One row of the local City Sample Crowds six-tier body-shape ladder and the
/// body-control preset that reproduces its measured silhouette proxies.
///
/// These are reference-only *numbers* derived from the local City Sample
/// Crowds outfit shells (`jeans` + `turtleneck` + `loafers`, LOD0). No
/// reference mesh or texture is included. The derived ladder lives in
/// `docs/persona/city-crowd-body-shape-ladder.json`; the source `_body`
/// meshes are hand-only skin patches and cannot be used as full-body
/// silhouettes.
///
/// `height_cm` is the explicit reference convention `head joint y + 0.115 m`.
/// The other values are convex-hull circumferences of garment slices (chest at
/// `spine_05.y - 0.02`, waist at `spine_03.y + 0.05`, hip at `pelvis.y + 0.02`)
/// and skeleton joint spans. They are silhouette proxies, not tape measurements
/// and not body DNA.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CityCrowdsShapePreset {
    /// Stable lower-case key: `male_under`, `female_over`, …
    pub key: &'static str,
    /// Estimated stature proxy in centimetres.
    pub height_cm: f32,
    /// Chest-slice hull perimeter in centimetres.
    pub chest_perimeter_cm: f32,
    /// Waist-slice hull perimeter in centimetres.
    pub waist_perimeter_cm: f32,
    /// Hip-slice hull perimeter in centimetres.
    pub hip_perimeter_cm: f32,
    /// Skeleton shoulder-joint span (`upperarm_l` ↔ `upperarm_r`), cm.
    pub shoulder_joint_span_cm: f32,
    /// Skeleton shoulder → elbow length, cm.
    pub upper_arm_length_cm: f32,
    /// Skeleton elbow → wrist length, cm.
    pub lower_arm_length_cm: f32,
    /// Build fat input chosen for this weight tier (not a measured value).
    pub body_fat: f32,
    /// Build bone-frame input chosen for this tier (not a measured value).
    pub bone_frame: f32,
    /// Build sex-spectrum input (0 = gynoid, 0.5 neutral, 1 = android).
    pub sex_spectrum: f32,
}

/// Six local City Sample Crowds shape-ladder presets: two sex labels × three
/// weight tiers (underweight, normalweight, overweight).
///
/// All six start from the canonical `BodyMeasurements::default()` base and use
/// only already-existing control ids (the 128-id registry is unchanged). Values
/// come from `city-crowd-body-shape-ladder.json`.
pub const CITY_CROWDS_SHAPE_PRESETS: [CityCrowdsShapePreset; 6] = [
    CityCrowdsShapePreset {
        key: "male_under",
        height_cm: 174.08,
        chest_perimeter_cm: 101.43,
        waist_perimeter_cm: 86.89,
        hip_perimeter_cm: 97.00,
        shoulder_joint_span_cm: 32.76,
        upper_arm_length_cm: 29.20,
        lower_arm_length_cm: 27.17,
        body_fat: 0.10,
        bone_frame: 0.40,
        sex_spectrum: 0.50,
    },
    CityCrowdsShapePreset {
        key: "male_normal",
        height_cm: 174.08,
        chest_perimeter_cm: 112.75,
        waist_perimeter_cm: 92.55,
        hip_perimeter_cm: 102.94,
        shoulder_joint_span_cm: 38.02,
        upper_arm_length_cm: 27.77,
        lower_arm_length_cm: 27.25,
        body_fat: 0.25,
        bone_frame: 0.50,
        sex_spectrum: 0.50,
    },
    CityCrowdsShapePreset {
        key: "male_over",
        height_cm: 174.69,
        chest_perimeter_cm: 120.85,
        waist_perimeter_cm: 123.16,
        hip_perimeter_cm: 132.72,
        shoulder_joint_span_cm: 40.02,
        upper_arm_length_cm: 28.14,
        lower_arm_length_cm: 27.63,
        body_fat: 0.74,
        bone_frame: 0.50,
        sex_spectrum: 0.50,
    },
    CityCrowdsShapePreset {
        key: "female_under",
        height_cm: 162.99,
        chest_perimeter_cm: 85.47,
        waist_perimeter_cm: 69.33,
        hip_perimeter_cm: 87.16,
        shoulder_joint_span_cm: 27.50,
        upper_arm_length_cm: 26.51,
        lower_arm_length_cm: 24.76,
        body_fat: 0.10,
        bone_frame: 0.40,
        sex_spectrum: 0.15,
    },
    CityCrowdsShapePreset {
        key: "female_normal",
        height_cm: 162.95,
        chest_perimeter_cm: 95.04,
        waist_perimeter_cm: 76.81,
        hip_perimeter_cm: 95.45,
        shoulder_joint_span_cm: 29.92,
        upper_arm_length_cm: 25.25,
        lower_arm_length_cm: 24.32,
        body_fat: 0.25,
        bone_frame: 0.50,
        sex_spectrum: 0.15,
    },
    CityCrowdsShapePreset {
        key: "female_over",
        height_cm: 163.27,
        chest_perimeter_cm: 107.95,
        waist_perimeter_cm: 103.13,
        hip_perimeter_cm: 123.30,
        shoulder_joint_span_cm: 32.46,
        upper_arm_length_cm: 24.15,
        lower_arm_length_cm: 24.37,
        body_fat: 0.74,
        bone_frame: 0.50,
        sex_spectrum: 0.15,
    },
];

impl CityCrowdsShapePreset {
    /// Builds the body-control preset state for `base`.
    ///
    /// The builder first sets the build inputs (`build.body_fat`,
    /// `build.bone_frame`, `build.sex_spectrum`), evaluates the resulting
    /// phenotype measurements, then uses the difference to the ladder targets
    /// as the `proportions.*` offsets (height, chest, waist, hip, shoulder) and
    /// `measurements.*` offsets (upper/lower arm lengths). Every value is
    /// checked by [`BodyControlState::set`]; a target outside the existing
    /// control bounds is returned as [`BodyControlError::OutOfRange`] rather
    /// than silently clamped.
    pub fn control_state(
        &self,
        base: &BodyControlBase,
    ) -> Result<BodyControlState, BodyControlError> {
        let mut state = BodyControlState::default();
        state.set(BodyControlId::BuildBodyFat, self.body_fat)?;
        state.set(BodyControlId::BuildBoneFrame, self.bone_frame)?;
        state.set(BodyControlId::BuildSexSpectrum, self.sex_spectrum)?;

        let built = evaluate_body_controls(base, &state)?;
        let m = built.measurements;
        state.set(
            BodyControlId::ProportionHeight,
            self.height_cm - m.height_cm,
        )?;
        state.set(
            BodyControlId::ProportionChestGirth,
            self.chest_perimeter_cm - m.chest_cm,
        )?;
        state.set(
            BodyControlId::ProportionWaistGirth,
            self.waist_perimeter_cm - m.waist_cm,
        )?;
        state.set(
            BodyControlId::ProportionHipGirth,
            self.hip_perimeter_cm - m.hips_cm,
        )?;
        state.set(
            BodyControlId::ProportionShoulderWidth,
            self.shoulder_joint_span_cm - m.shoulder_width_cm,
        )?;

        let reference = BodyMeasurementValues::reference(base);
        let upper_ref = reference
            .get(BodyMeasurementId::UpperArmLength)
            .ok_or(BodyControlError::MissingMeasurement("upper_arm_length"))?;
        let lower_ref = reference
            .get(BodyMeasurementId::LowerArmLength)
            .ok_or(BodyControlError::MissingMeasurement("lower_arm_length"))?;
        state.set(
            BodyControlId::MeasurementUpperArmLength,
            self.upper_arm_length_cm - upper_ref,
        )?;
        state.set(
            BodyControlId::MeasurementLowerArmLength,
            self.lower_arm_length_cm - lower_ref,
        )?;
        Ok(state)
    }
}

/// Result of evaluating a body-control state on a base mesh.
#[derive(Clone, Debug, PartialEq)]
pub struct BodyControlEvaluation {
    /// Deformed neutral vertex positions in metres (same order and count as
    /// the base).
    pub vertices: Vec<Vec3>,
    /// Anthropometric measurements after phenotype scaling and proportion
    /// offsets (centimetres).
    pub measurements: BodyMeasurements,
    /// Effective age/build phenotype used by the evaluation.
    pub phenotype: AnatomicalPhenotypeParams,
    /// Number of vertices whose displacement exceeds 1e-9 m from the base.
    pub moved_vertices: usize,
    /// Largest per-vertex displacement from the base, in metres.
    pub max_displacement_m: f32,
}

/// A neutral base for body-control evaluation: rest-pose vertices plus the
/// anthropometric reference they were measured from.
#[derive(Clone, Debug, PartialEq)]
pub struct BodyControlBase {
    /// Rest-pose vertices in metres (Y-up; `-X` anatomical left, `+Z` anterior).
    pub rest_vertices: Vec<Vec3>,
    /// Reference anthropometry for those vertices, in centimetres.
    pub reference_measurements: BodyMeasurements,
}

impl BodyControlBase {
    /// Builds a base from rest vertices and reference anthropometry.
    #[must_use]
    pub fn new(rest_vertices: Vec<Vec3>, reference_measurements: BodyMeasurements) -> Self {
        Self {
            rest_vertices,
            reference_measurements,
        }
    }
}

impl BodyControlEvaluation {
    /// Per-vertex displacement vectors relative to the base mesh.
    #[must_use]
    pub fn displacements(&self, base: &BodyControlBase) -> Vec<Vec3> {
        self.vertices
            .iter()
            .zip(&base.rest_vertices)
            .map(|(&after, &before)| after - before)
            .collect()
    }
}

// ---------------------------------------------------------------------------
// Evaluation
// ---------------------------------------------------------------------------

/// Evaluate a body-control state on a neutral base mesh.
///
/// The returned vertices are the base mesh after:
///
/// 1. the phenotype adapter's age/build scaling (stature, girths, shoulder,
///    arm length, hand scale);
/// 2. the additive `proportions.*` deltas on those measurements;
/// 3. the global measurement solver (whole-body / regional anthropometric
///    scaling) including the signed `proportions.shoulder_balance` tilt;
/// 4. analytic per-region silhouette fields (torso length, neck, breasts,
///    glutes, hips, calves, hands, feet, posture, pelvic tilt).
///
/// A default state, evaluated on canonical reference measurements, returns
/// the base vertices exactly (bit-identical for finite, normal inputs). Every
/// non-default registry value produces a non-zero geometric delta on the
/// canonical probe mesh.
pub fn evaluate_body_controls(
    base: &BodyControlBase,
    state: &BodyControlState,
) -> Result<BodyControlEvaluation, BodyControlError> {
    evaluate_body_controls_with_attachment(base, state, &[]).map(|(body, _)| body)
}

/// Apply the body's prepared deformation field to fitted attachment vertices
/// supplied in the same rest coordinate space. The attachment never contributes
/// to the reference landmarks, body bands or body displacement summary.
pub fn evaluate_body_controls_with_attachment(
    base: &BodyControlBase,
    state: &BodyControlState,
    attachment: &[Vec3],
) -> Result<(BodyControlEvaluation, Vec<Vec3>), BodyControlError> {
    state.validate()?;
    validate_base(base)?;
    if attachment.iter().any(|point| !point.is_finite()) {
        return Err(BodyControlError::InvalidBase(
            "attachment rest vertices must be finite",
        ));
    }

    let phenotype = state.phenotype();
    if state.override_count() == 0 {
        // The default phenotype is the identity of the Soma adapter: age 28
        // keeps the adult growth curves at 1.0, build biases are zero and
        // every proportion delta is zero. Return the base untouched so the
        // neutral contract is exact even when floating-point interpolation
        // of the measurement solver would introduce rounding noise.
        return Ok((
            BodyControlEvaluation {
                vertices: base.rest_vertices.clone(),
                measurements: base.reference_measurements,
                phenotype,
                moved_vertices: 0,
                max_displacement_m: 0.0,
            },
            attachment.to_vec(),
        ));
    }
    let (mut params, _skin) = SomaUnifiedBodyAdapter::synthesize_body_and_skin(
        &phenotype,
        &base.reference_measurements,
        &SkinComplexionParams::default(),
    );
    // Normalise the phenotype result against the default phenotype for the
    // same reference measurements. This removes the small adult-plateau leg
    // drift in the legacy age curve so the default state is exactly neutral
    // while relative adult changes stay identical.
    params.measurements =
        normalized_phenotype_measurements(&phenotype, &base.reference_measurements);

    add_proportion_deltas(&mut params.measurements, state);
    // The legacy solver's default ExtremityProfile contains small baseline
    // offsets (nail 0.25, arch 0.5). Body-control defaults are neutral by
    // definition, so the measurement solver runs with zero extremal offsets;
    // hand/foot controls below supply the entire extremity deformation.
    params.extremities = ExtremityProfile {
        hand_scale: 1.0,
        finger_taper: 0.0,
        nail_length: 0.0,
        foot_arch: 0.0,
        toe_spread: 0.0,
    };
    params.shoulder_balance = state.value(BodyControlId::ProportionShoulderBalance);
    params.shape_weights.clear();

    let frame = BodyFieldFrame::new(
        &base.rest_vertices,
        &base.reference_measurements,
        &phenotype,
    );
    let apply = |rest: &[Vec3]| {
        let solver = PersonaBodySolver::from_base_mesh(rest.to_vec(), base.reference_measurements);
        let mut vertices = vec![Vec3::ZERO; rest.len()];
        solver.solve_neutral_vertices(&params, &mut vertices);
        apply_structural_fields(&mut vertices, rest, &frame, state);
        apply_measurement_fields(&mut vertices, rest, &frame, state);
        apply_breast_fields(&mut vertices, rest, &frame, state);
        apply_glute_fields(&mut vertices, rest, &frame, state);
        apply_hip_fields(&mut vertices, rest, &frame, state);
        apply_calf_fields(&mut vertices, rest, &frame, state);
        apply_hand_fields(&mut vertices, rest, &frame, state);
        apply_foot_fields(&mut vertices, rest, &frame, state);
        vertices
    };
    let vertices = apply(&base.rest_vertices);
    let fitted = apply(attachment);

    let mut moved_vertices = 0usize;
    let mut max_displacement_m = 0.0f32;
    for (&after, &before) in vertices.iter().zip(&base.rest_vertices) {
        let d = (after - before).length();
        if d > 1e-9 {
            moved_vertices += 1;
        }
        max_displacement_m = max_displacement_m.max(d);
    }

    Ok((
        BodyControlEvaluation {
            vertices,
            measurements: params.measurements,
            phenotype,
            moved_vertices,
            max_displacement_m,
        },
        fitted,
    ))
}

fn validate_base(base: &BodyControlBase) -> Result<(), BodyControlError> {
    if base.rest_vertices.iter().any(|v| !v.is_finite()) {
        return Err(BodyControlError::InvalidBase(
            "rest vertices must be finite",
        ));
    }
    let m = &base.reference_measurements;
    let values = [
        m.height_cm,
        m.chest_cm,
        m.waist_cm,
        m.hips_cm,
        m.inseam_cm,
        m.shoulder_width_cm,
        m.arm_length_cm,
    ];
    if values.iter().any(|v| !v.is_finite() || *v <= 0.0) {
        return Err(BodyControlError::InvalidBase(
            "reference measurements must be positive and finite",
        ));
    }
    Ok(())
}

/// Phenotype-driven measurements relative to the default-phenotype baseline.
///
/// [`SomaUnifiedBodyAdapter::synthesize_body_and_skin`] contains an adult
/// plateau where the leg-proportion curve still drifts by 0.1 % between ages
/// 20 and 28. To make the all-default body-control state exactly neutral, the
/// synthesis is expressed as a ratio to the default phenotype for the same
/// reference measurements. At the default phenotype every ratio is 1.0.
fn normalized_phenotype_measurements(
    phenotype: &AnatomicalPhenotypeParams,
    base: &BodyMeasurements,
) -> BodyMeasurements {
    let (current, _) = SomaUnifiedBodyAdapter::synthesize_body_and_skin(
        phenotype,
        base,
        &SkinComplexionParams::default(),
    );
    let (baseline, _) = SomaUnifiedBodyAdapter::synthesize_body_and_skin(
        &AnatomicalPhenotypeParams::default(),
        base,
        &SkinComplexionParams::default(),
    );
    let rel = |value: f32, baseline_value: f32, reference: f32| -> f32 {
        if baseline_value.abs() > 1e-9 {
            reference * value / baseline_value
        } else {
            value
        }
    };
    let c = current.measurements;
    let b = baseline.measurements;
    BodyMeasurements {
        height_cm: rel(c.height_cm, b.height_cm, base.height_cm),
        chest_cm: rel(c.chest_cm, b.chest_cm, base.chest_cm),
        waist_cm: rel(c.waist_cm, b.waist_cm, base.waist_cm),
        hips_cm: rel(c.hips_cm, b.hips_cm, base.hips_cm),
        inseam_cm: rel(c.inseam_cm, b.inseam_cm, base.inseam_cm),
        shoulder_width_cm: rel(
            c.shoulder_width_cm,
            b.shoulder_width_cm,
            base.shoulder_width_cm,
        ),
        arm_length_cm: rel(c.arm_length_cm, b.arm_length_cm, base.arm_length_cm),
    }
}

fn add_proportion_deltas(measurements: &mut BodyMeasurements, state: &BodyControlState) {
    let v = |id| state.value(id);
    measurements.height_cm =
        (measurements.height_cm + v(BodyControlId::ProportionHeight)).clamp(50.0, 250.0);
    measurements.shoulder_width_cm = (measurements.shoulder_width_cm
        + v(BodyControlId::ProportionShoulderWidth))
    .clamp(16.0, 90.0);
    measurements.chest_cm =
        (measurements.chest_cm + v(BodyControlId::ProportionChestGirth)).clamp(38.0, 220.0);
    measurements.waist_cm =
        (measurements.waist_cm + v(BodyControlId::ProportionWaistGirth)).clamp(30.0, 200.0);
    measurements.hips_cm =
        (measurements.hips_cm + v(BodyControlId::ProportionHipGirth)).clamp(40.0, 220.0);
    measurements.inseam_cm += v(BodyControlId::ProportionInseam);
    measurements.arm_length_cm += v(BodyControlId::ProportionArmLength);

    let height = measurements.height_cm;
    measurements.inseam_cm = measurements.inseam_cm.clamp(height * 0.28, height * 0.56);
    measurements.arm_length_cm = measurements
        .arm_length_cm
        .clamp(height * 0.20, height * 0.45);
}

#[inline]
fn ss(edge0: f32, edge1: f32, x: f32) -> f32 {
    let span = edge1 - edge0;
    if span.abs() < 1e-12 {
        return if x >= edge1 { 1.0 } else { 0.0 };
    }
    let t = ((x - edge0) / span).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn bell(x: f32) -> f32 {
    (-0.5 * x * x).exp()
}

#[inline]
fn side_index(side: BodyControlSide) -> usize {
    match side {
        BodyControlSide::Left => 0,
        BodyControlSide::Right => 1,
    }
}

fn bilateral_id(group: &str, side: BodyControlSide, setting: &str) -> BodyControlId {
    let name = format!("{group}.{}.{setting}", side.token());
    BodyControlRegistry::lookup(&name)
        .unwrap_or_else(|| panic!("canonical body control `{name}` must be registered"))
        .id
}

#[derive(Clone, Copy, Debug, Default)]
struct LimbBand {
    center_x: f32,
    center_z: f32,
    radius_m: f32,
    y_min: f32,
    y_max: f32,
}

#[derive(Clone, Copy, Debug)]
struct ArmFrame {
    shoulder: Vec3,
    dir: Vec3,
    length: f32,
    wrist_t: f32,
    elbow_t: f32,
    radius_upper: f32,
    radius_fore: f32,
    radius_width: f32,
    radius_thick: f32,
    width_dir: Vec3,
    thick_dir: Vec3,
}

impl ArmFrame {
    fn t_of(&self, point: Vec3) -> f32 {
        (point - self.shoulder).dot(self.dir) / self.length.max(1e-6)
    }

    fn point_at(&self, t: f32) -> Vec3 {
        self.shoulder + self.dir * (t * self.length)
    }
}

#[derive(Clone, Copy, Debug)]
struct FootFrame {
    heel_z: f32,
    center_x: f32,
    top_y: f32,
    half_width: f32,
    length_m: f32,
}

struct BodyFieldFrame {
    height_m: f32,
    half_shoulder_m: f32,
    acromion_y: f32,
    xiphoid_y: f32,
    c7_y: f32,
    menton_y: f32,
    hip_y: f32,
    hip_mid_z: f32,
    crest_y: f32,
    knee_y: f32,
    ankle_y: f32,
    /// Approximate waist line (45 % from hip to acromion); only used by the
    /// `measurements.neck_to_waist` vertical field.
    waist_y: f32,
    head_half_width_m: f32,
    bust_y: f32,
    bust_x: f32,
    bust_z: [f32; 2],
    glute_y: f32,
    glute_x: f32,
    glute_z: [f32; 2],
    calf_belly_y: f32,
    arm: [Option<ArmFrame>; 2],
    foot: [Option<FootFrame>; 2],
    thigh: [Option<LimbBand>; 2],
    calf: [Option<LimbBand>; 2],
    ankle_band: [Option<LimbBand>; 2],
    neck: Option<LimbBand>,
    neck_base: Option<LimbBand>,
    underbust: Option<LimbBand>,
    high_hip: Option<LimbBand>,
    knee: [Option<LimbBand>; 2],
}

impl BodyFieldFrame {
    fn new(
        rest: &[Vec3],
        measurements: &BodyMeasurements,
        phenotype: &AnatomicalPhenotypeParams,
    ) -> Self {
        let landmarks = AnatomicalLandmarkSet::compute(measurements, phenotype);
        let pos = |name: &str| landmarks.get(name).map(|l| l.position_m);

        let height_m = pos("cranial_vertex")
            .map(|p| p.y)
            .unwrap_or(measurements.height_cm * 0.01)
            .max(0.5);
        let acromion = pos("acromion_l").unwrap_or(Vec3::new(-0.22, height_m * 0.81, -0.008));
        let half_shoulder_m = acromion.x.abs().max(0.04);
        let acromion_y = acromion.y;
        let xiphoid = pos("xiphoid").unwrap_or(Vec3::new(0.0, height_m * 0.71, 0.09));
        let t12 = pos("t12").unwrap_or(Vec3::new(0.0, height_m * 0.64, -0.09));
        let c7 = pos("c7").unwrap_or(Vec3::new(0.0, height_m * 0.85, -0.06));
        let menton = pos("menton").unwrap_or(Vec3::new(0.0, height_m * 0.87, 0.06));
        let crest = pos("iliac_crest_l").unwrap_or(Vec3::new(-0.15, height_m * 0.56, 0.0));
        let hip = pos("greater_trochanter_l").unwrap_or(Vec3::new(-0.16, height_m * 0.475, -0.01));
        let knee = pos("patella_l").unwrap_or(Vec3::new(-0.09, height_m * 0.26, 0.03));
        let ankle = pos("lateral_malleolus_l").unwrap_or(Vec3::new(-0.08, height_m * 0.043, -0.01));

        let hip_y = hip.y;
        let hip_half_m = hip.x.abs().max(0.04);
        let crest_y = crest.y;
        let knee_y = knee.y;
        let ankle_y = ankle.y;

        let mut torso_min_z = f32::INFINITY;
        let mut torso_max_z = f32::NEG_INFINITY;
        for p in rest {
            if (p.y - hip_y).abs() < 0.07 && p.x.abs() <= hip_half_m * 1.15 {
                torso_min_z = torso_min_z.min(p.z);
                torso_max_z = torso_max_z.max(p.z);
            }
        }
        let hip_mid_z = if torso_min_z.is_finite() && torso_max_z.is_finite() {
            (torso_min_z + torso_max_z) * 0.5
        } else {
            0.0
        };

        let bust_y = xiphoid.y + 0.33 * (acromion_y - xiphoid.y);
        let bust_x = 0.42 * half_shoulder_m;
        let mut bust_z = [xiphoid.z + 0.02; 2];
        for side in [BodyControlSide::Left, BodyControlSide::Right] {
            let mut best = f32::NEG_INFINITY;
            let s = side.sign();
            for p in rest {
                if p.x * s > 0.0
                    && (p.x.abs() - bust_x).abs() < 0.075
                    && (p.y - bust_y).abs() < 0.08
                {
                    best = best.max(p.z);
                }
            }
            if best.is_finite() {
                bust_z[side_index(side)] = best;
            }
        }

        let glute_y = hip_y + 0.40 * (crest_y - hip_y);
        let glute_x = 0.55 * hip_half_m;
        let mut glute_z = [t12.z * 0.8; 2];
        for side in [BodyControlSide::Left, BodyControlSide::Right] {
            let mut best = f32::INFINITY;
            let s = side.sign();
            for p in rest {
                if p.x * s > 0.0
                    && (p.x.abs() - glute_x).abs() < 0.09
                    && (p.y - glute_y).abs() < 0.085
                {
                    best = best.min(p.z);
                }
            }
            if best.is_finite() {
                glute_z[side_index(side)] = best;
            }
        }

        let mut head_half_width = 0.0f32;
        for p in rest {
            if p.y > menton.y + 0.015 && p.x.abs() < half_shoulder_m * 1.2 {
                head_half_width = head_half_width.max(p.x.abs());
            }
        }
        if head_half_width <= 0.0 {
            head_half_width = 0.05 * height_m;
        }

        let arm = [
            arm_frame(
                rest,
                BodyControlSide::Left,
                acromion,
                half_shoulder_m,
                height_m,
            ),
            arm_frame(
                rest,
                BodyControlSide::Right,
                Vec3::new(-acromion.x, acromion.y, acromion.z),
                half_shoulder_m,
                height_m,
            ),
        ];

        let foot_y_top = (ankle_y * 1.4).max(0.06);
        let foot = [
            foot_frame(rest, BodyControlSide::Left, foot_y_top, half_shoulder_m),
            foot_frame(rest, BodyControlSide::Right, foot_y_top, half_shoulder_m),
        ];

        let x_limit = half_shoulder_m * 1.20;
        let thigh = [
            limb_band(
                rest,
                BodyControlSide::Left,
                knee_y + 0.06,
                hip_y - 0.05,
                x_limit,
            ),
            limb_band(
                rest,
                BodyControlSide::Right,
                knee_y + 0.06,
                hip_y - 0.05,
                x_limit,
            ),
        ];
        let calf = [
            limb_band(
                rest,
                BodyControlSide::Left,
                ankle_y + 0.05,
                knee_y - 0.05,
                x_limit,
            ),
            limb_band(
                rest,
                BodyControlSide::Right,
                ankle_y + 0.05,
                knee_y - 0.05,
                x_limit,
            ),
        ];
        let ankle_band = [
            limb_band(
                rest,
                BodyControlSide::Left,
                ankle_y + 0.005,
                ankle_y + 0.055,
                x_limit,
            ),
            limb_band(
                rest,
                BodyControlSide::Right,
                ankle_y + 0.005,
                ankle_y + 0.055,
                x_limit,
            ),
        ];
        let neck = central_band(
            rest,
            acromion_y + 0.03,
            menton.y - 0.005,
            half_shoulder_m * 0.58,
        );
        let calf_belly_y = knee_y - 0.36 * (knee_y - ankle_y);
        let waist_y = hip_y + 0.45 * (acromion_y - hip_y);
        let neck_base = central_band(
            rest,
            acromion_y,
            acromion_y + 0.05 * height_m,
            half_shoulder_m * 0.58,
        );
        let underbust = central_band(
            rest,
            bust_y - 0.085 * height_m,
            bust_y - 0.025 * height_m,
            half_shoulder_m * 1.05,
        );
        let high_hip = central_band(
            rest,
            crest_y - 0.035 * height_m,
            crest_y + 0.01 * height_m,
            half_shoulder_m * 1.05,
        );
        let knee = [
            limb_band(
                rest,
                BodyControlSide::Left,
                knee_y - 0.035 * height_m,
                knee_y + 0.035 * height_m,
                x_limit,
            ),
            limb_band(
                rest,
                BodyControlSide::Right,
                knee_y - 0.035 * height_m,
                knee_y + 0.035 * height_m,
                x_limit,
            ),
        ];

        Self {
            height_m,
            half_shoulder_m,
            acromion_y,
            xiphoid_y: xiphoid.y,
            c7_y: c7.y,
            menton_y: menton.y,
            hip_y,
            hip_mid_z,
            crest_y,
            knee_y,
            ankle_y,
            waist_y,
            head_half_width_m: head_half_width,
            bust_y,
            bust_x,
            bust_z,
            glute_y,
            glute_x,
            glute_z,
            calf_belly_y,
            arm,
            foot,
            thigh,
            calf,
            ankle_band,
            neck,
            neck_base,
            underbust,
            high_hip,
            knee,
        }
    }
}

fn limb_band(
    rest: &[Vec3],
    side: BodyControlSide,
    y_min: f32,
    y_max: f32,
    x_limit: f32,
) -> Option<LimbBand> {
    let s = side.sign();
    let mut count = 0u32;
    let mut sx = 0.0f32;
    let mut sz = 0.0f32;
    for p in rest {
        if p.y >= y_min && p.y <= y_max && p.x * s > 0.0 && p.x.abs() <= x_limit {
            sx += p.x;
            sz += p.z;
            count += 1;
        }
    }
    if count < 3 {
        return None;
    }
    let center_x = sx / count as f32;
    let center_z = sz / count as f32;
    let mut radius = 0.0f32;
    for p in rest {
        if p.y >= y_min && p.y <= y_max && p.x * s > 0.0 && p.x.abs() <= x_limit {
            radius += ((p.x - center_x).powi(2) + (p.z - center_z).powi(2)).sqrt();
        }
    }
    radius /= count as f32;
    Some(LimbBand {
        center_x,
        center_z,
        radius_m: radius.max(0.008),
        y_min,
        y_max,
    })
}

fn central_band(rest: &[Vec3], y_min: f32, y_max: f32, x_limit: f32) -> Option<LimbBand> {
    let mut count = 0u32;
    let mut sx = 0.0f32;
    let mut sz = 0.0f32;
    for p in rest {
        if p.y >= y_min && p.y <= y_max && p.x.abs() <= x_limit {
            sx += p.x;
            sz += p.z;
            count += 1;
        }
    }
    if count < 3 {
        return None;
    }
    let center_x = sx / count as f32;
    let center_z = sz / count as f32;
    let mut radius = 0.0f32;
    for p in rest {
        if p.y >= y_min && p.y <= y_max && p.x.abs() <= x_limit {
            radius += ((p.x - center_x).powi(2) + (p.z - center_z).powi(2)).sqrt();
        }
    }
    radius /= count as f32;
    Some(LimbBand {
        center_x,
        center_z,
        radius_m: radius.max(0.008),
        y_min,
        y_max,
    })
}

fn arm_frame(
    rest: &[Vec3],
    side: BodyControlSide,
    acromion: Vec3,
    half_shoulder_m: f32,
    height_m: f32,
) -> Option<ArmFrame> {
    let s = side.sign();
    let mut tip = None;
    let mut best = 0.0f32;
    for &p in rest {
        if p.x * s > half_shoulder_m * 1.05 && p.y > acromion.y - 0.55 * height_m {
            let d2 = (p - acromion).length_squared();
            if d2 > best {
                best = d2;
                tip = Some(p);
            }
        }
    }
    let tip = tip?;
    let length = best.sqrt();
    if length < height_m * 0.10 {
        return None;
    }
    let dir = (tip - acromion) / length;
    let hand_length = 0.105 * height_m;
    let wrist_t = (1.0 - hand_length / length).clamp(0.45, 0.93);
    let elbow_t = wrist_t * 0.53;

    let mut thick_dir = Vec3::Y - dir * Vec3::Y.dot(dir);
    if thick_dir.length_squared() < 1e-4 {
        thick_dir = Vec3::Z - dir * Vec3::Z.dot(dir);
    }
    let thick_dir = thick_dir.normalize_or_zero();
    let width_dir = dir.cross(thick_dir).normalize_or_zero();

    let mut upper_sum = 0.0f32;
    let mut upper_n = 0u32;
    let mut fore_sum = 0.0f32;
    let mut fore_n = 0u32;
    let mut width_sum = 0.0f32;
    let mut thick_sum = 0.0f32;

    for &p in rest {
        if p.x * s <= half_shoulder_m * 1.05 {
            continue;
        }
        let t = (p - acromion).dot(dir) / length;
        if t <= 0.03 || t > 1.05 {
            continue;
        }
        let rel = p - acromion - dir * (t * length);
        let r = rel.length();
        if t >= 0.10 && t <= elbow_t - 0.04 {
            upper_sum += r;
            upper_n += 1;
        } else if t >= elbow_t + 0.04 && t <= wrist_t - 0.03 {
            fore_sum += r;
            fore_n += 1;
        } else if t >= wrist_t {
            width_sum = width_sum.max(rel.dot(width_dir).abs());
            thick_sum = thick_sum.max(rel.dot(thick_dir).abs());
        }
    }

    Some(ArmFrame {
        shoulder: acromion,
        dir,
        length,
        wrist_t,
        elbow_t,
        radius_upper: (upper_sum / upper_n.max(1) as f32).max(0.012),
        radius_fore: (fore_sum / fore_n.max(1) as f32).max(0.010),
        radius_width: width_sum.max(0.012),
        radius_thick: thick_sum.max(0.008),
        width_dir,
        thick_dir,
    })
}

fn foot_frame(
    rest: &[Vec3],
    side: BodyControlSide,
    y_top: f32,
    half_shoulder_m: f32,
) -> Option<FootFrame> {
    let s = side.sign();
    let mut heel_z = f32::INFINITY;
    let mut toe_z = f32::NEG_INFINITY;
    let mut top_y = 0.0f32;
    let mut center_x = 0.0f32;
    let mut count = 0u32;
    for &p in rest {
        if p.y < y_top && p.x * s > 0.0 && p.x.abs() <= half_shoulder_m * 1.25 {
            heel_z = heel_z.min(p.z);
            toe_z = toe_z.max(p.z);
            top_y = top_y.max(p.y);
            center_x += p.x;
            count += 1;
        }
    }
    if count < 4 || !heel_z.is_finite() || !toe_z.is_finite() || toe_z <= heel_z + 0.02 {
        return None;
    }
    center_x /= count as f32;
    let mut width_max = 0.0f32;
    for &p in rest {
        if p.y < y_top && p.x * s > 0.0 && p.x.abs() <= half_shoulder_m * 1.25 {
            width_max = width_max.max((p.x - center_x).abs());
        }
    }
    let half_width = width_max.max(0.015);
    Some(FootFrame {
        heel_z,
        center_x,
        top_y: top_y.max(0.03),
        half_width,
        length_m: toe_z - heel_z,
    })
}

// ---------------------------------------------------------------------------
// Global / structural fields
// ---------------------------------------------------------------------------

fn apply_structural_fields(
    out: &mut [Vec3],
    rest: &[Vec3],
    f: &BodyFieldFrame,
    state: &BodyControlState,
) {
    let torso_delta = state.value(BodyControlId::ProportionTorsoLength) * 0.01;
    if torso_delta != 0.0 {
        let span = (f.acromion_y - f.hip_y).max(0.1);
        for (o, b) in out.iter_mut().zip(rest) {
            let u = ((b.y - f.hip_y) / span).clamp(0.0, 1.0);
            o.y += torso_delta * u;
        }
    }

    let neck_delta = state.value(BodyControlId::ProportionNeckLength) * 0.01;
    if neck_delta != 0.0 {
        for (o, b) in out.iter_mut().zip(rest) {
            let w = ss(f.c7_y - 0.02, f.c7_y + 0.03, b.y);
            o.y += neck_delta * w;
        }
    }

    let arch = state.value(BodyControlId::BuildPostureArch);
    if arch != 0.0 {
        let span = (f.height_m - f.hip_y).max(0.1);
        for (o, b) in out.iter_mut().zip(rest) {
            let u = ((b.y - f.hip_y) / span).clamp(0.0, 1.0);
            o.z -= arch * 0.045 * u * u;
            o.y += arch * 0.008 * u;
        }
    }

    let tilt_deg = state.value(BodyControlId::BuildPelvicTilt);
    if tilt_deg != 0.0 {
        let pivot_y = f.hip_y;
        let (sin, cos) = tilt_deg.to_radians().sin_cos();
        for (o, b) in out.iter_mut().zip(rest) {
            let w = (1.0 - ss(f.crest_y + 0.01, f.xiphoid_y, b.y))
                * ss(f.hip_y - 0.18, f.hip_y - 0.06, b.y);
            if w <= 0.0 {
                continue;
            }
            let dy = b.y - pivot_y;
            let dz = b.z;
            let rotated_y = pivot_y + dy * cos - dz * sin;
            let rotated_z = dy * sin + dz * cos;
            o.y += (rotated_y - b.y) * w;
            o.z += (rotated_z - b.z) * w;
        }
    }

    let head_width_delta = state.value(BodyControlId::ProportionHeadWidth) * 0.01;
    if head_width_delta != 0.0 {
        let denom = (2.0 * f.head_half_width_m).max(0.05);
        let k = head_width_delta / denom;
        for (o, b) in out.iter_mut().zip(rest) {
            let w = ss(f.menton_y, f.menton_y + 0.03, b.y);
            o.x += b.x * k * w;
        }
    }

    let neck_girth_delta = state.value(BodyControlId::ProportionNeckGirth) * 0.01;
    if neck_girth_delta != 0.0 {
        if let Some(band) = f.neck {
            let k = neck_girth_delta / (2.0 * std::f32::consts::PI * band.radius_m);
            for (o, b) in out.iter_mut().zip(rest) {
                let w = ss(band.y_min, band.y_min + 0.02, b.y)
                    * (1.0 - ss(band.y_max - 0.02, band.y_max, b.y));
                if w <= 0.0 {
                    continue;
                }
                o.x += (b.x - band.center_x) * k * w;
                o.z += (b.z - band.center_z) * k * w;
            }
        }
    }

    // Arm girths use the mesh-derived arm axis so the fields follow both
    // T-pose and A-pose rest meshes.
    for side in [BodyControlSide::Left, BodyControlSide::Right] {
        let Some(arm) = f.arm[side_index(side)] else {
            continue;
        };
        for (id, t0, t1, radius) in [
            (
                BodyControlId::ProportionUpperArmGirth,
                0.06f32,
                arm.elbow_t,
                arm.radius_upper,
            ),
            (
                BodyControlId::ProportionForearmGirth,
                arm.elbow_t,
                arm.wrist_t,
                arm.radius_fore,
            ),
        ] {
            let delta = state.value(id) * 0.01;
            if delta == 0.0 || t1 <= t0 {
                continue;
            }
            let k = delta / (2.0 * std::f32::consts::PI * radius.max(0.01));
            for (o, b) in out.iter_mut().zip(rest) {
                let t = arm.t_of(*b);
                if t <= t0 || t >= t1 {
                    continue;
                }
                let w = ss(t0, t0 + 0.04, t) * (1.0 - ss(t1 - 0.04, t1, t));
                if w <= 0.0 {
                    continue;
                }
                let axis = arm.point_at(t);
                let rel = b - axis;
                let perp = rel - arm.dir * rel.dot(arm.dir);
                // The arm frame is a line: a diagonal A-pose arm can project
                // over a leg or the opposite hip. Keep only vertices inside
                // the local limb tube before scaling.
                let tube = if t > arm.wrist_t {
                    0.055 * f.height_m
                } else {
                    0.085 * f.height_m
                };
                if perp.length() > tube {
                    continue;
                }
                *o += perp * (k * w);
            }
        }
    }

    let thigh_delta = state.value(BodyControlId::ProportionThighGirth) * 0.01;
    if thigh_delta != 0.0 {
        for side in [BodyControlSide::Left, BodyControlSide::Right] {
            let Some(band) = f.thigh[side_index(side)] else {
                continue;
            };
            let k = thigh_delta / (2.0 * std::f32::consts::PI * band.radius_m);
            let s = side.sign();
            for (o, b) in out.iter_mut().zip(rest) {
                if b.x * s <= 0.0 || b.y < f.knee_y || b.y > f.hip_y {
                    continue;
                }
                let w = ss(f.knee_y + 0.03, f.knee_y + 0.10, b.y)
                    * (1.0 - ss(f.hip_y - 0.12, f.hip_y - 0.03, b.y));
                if w <= 0.0 {
                    continue;
                }
                o.x += (b.x - band.center_x) * k * w;
                o.z += (b.z - band.center_z) * k * w;
            }
        }
    }

    let ankle_delta = state.value(BodyControlId::ProportionAnkleGirth) * 0.01;
    if ankle_delta != 0.0 {
        for side in [BodyControlSide::Left, BodyControlSide::Right] {
            let Some(band) = f.ankle_band[side_index(side)] else {
                continue;
            };
            let k = ankle_delta / (2.0 * std::f32::consts::PI * band.radius_m);
            let s = side.sign();
            for (o, b) in out.iter_mut().zip(rest) {
                if b.x * s <= 0.0 || b.y < band.y_min || b.y > band.y_max {
                    continue;
                }
                let w = ss(band.y_min, band.y_min + 0.015, b.y)
                    * (1.0 - ss(band.y_max - 0.015, band.y_max, b.y));
                if w <= 0.0 {
                    continue;
                }
                o.x += (b.x - band.center_x) * k * w;
                o.z += (b.z - band.center_z) * k * w;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// MetaHuman-named measurement fields (`measurements.*`)
// ---------------------------------------------------------------------------

fn apply_band_radial(
    out: &mut [Vec3],
    rest: &[Vec3],
    band: &LimbBand,
    delta_m: f32,
    side: Option<BodyControlSide>,
) {
    if delta_m == 0.0 {
        return;
    }
    let feather = ((band.y_max - band.y_min) * 0.25).max(0.005);
    let k = delta_m / (2.0 * std::f32::consts::PI * band.radius_m.max(0.008));
    for (o, b) in out.iter_mut().zip(rest) {
        if let Some(side) = side {
            if b.x * side.sign() <= 0.0 {
                continue;
            }
        }
        if b.y < band.y_min || b.y > band.y_max {
            continue;
        }
        let w = ss(band.y_min, band.y_min + feather, b.y)
            * (1.0 - ss(band.y_max - feather, band.y_max, b.y));
        if w <= 0.0 {
            continue;
        }
        o.x += (b.x - band.center_x) * k * w;
        o.z += (b.z - band.center_z) * k * w;
    }
}

/// Geometry for the 13 `measurements.*` offsets added from the UE 5.9
/// MetaHuman constraint table. They complement the six `proportions.*`
/// measurement controls that already exist (height, chest, waist, hip,
/// inseam, shoulder width) and the bicep/thigh/forearm/neck girths.
fn apply_measurement_fields(
    out: &mut [Vec3],
    rest: &[Vec3],
    f: &BodyFieldFrame,
    state: &BodyControlState,
) {
    let h = f.height_m;

    // Bust span changes separation; shoulder-to-apex moves the breast mounds
    // (apex) vertically relative to the shoulder line.
    let bust_span = state.value(BodyControlId::MeasurementBustSpan) * 0.01;
    let shoulder_to_apex = state.value(BodyControlId::MeasurementShoulderToApex) * 0.01;
    if bust_span != 0.0 || shoulder_to_apex != 0.0 {
        let (rx, ry, rz) = (0.075 * h, 0.075 * h, 0.115 * h);
        for side in [BodyControlSide::Left, BodyControlSide::Right] {
            let si = side_index(side);
            let s = side.sign();
            for (o, b) in out.iter_mut().zip(rest) {
                if b.x * s <= 0.0 {
                    continue;
                }
                let dx = b.x - s * f.bust_x;
                let dy = b.y - f.bust_y;
                let dz = b.z - f.bust_z[si];
                let rr = ((dx / rx).powi(2) + (dy / ry).powi(2) + (dz / rz).powi(2)).sqrt();
                let ell = 1.0 - ss(0.55, 1.0, rr);
                if ell <= 0.0 {
                    continue;
                }
                let w = ell * ss(0.0, 0.03, b.x.abs());
                if w <= 0.0 {
                    continue;
                }
                if bust_span != 0.0 {
                    o.x += s * 0.5 * bust_span * w;
                }
                if shoulder_to_apex != 0.0 {
                    o.y += shoulder_to_apex * w;
                }
            }
        }
    }

    let underbust = state.value(BodyControlId::MeasurementUnderbust) * 0.01;
    if let Some(band) = &f.underbust {
        apply_band_radial(out, rest, band, underbust, None);
    }
    let high_hip = state.value(BodyControlId::MeasurementHighHip) * 0.01;
    if let Some(band) = &f.high_hip {
        apply_band_radial(out, rest, band, high_hip, None);
    }
    let neck_base = state.value(BodyControlId::MeasurementNeckBase) * 0.01;
    if let Some(band) = &f.neck_base {
        apply_band_radial(out, rest, band, neck_base, None);
    }
    let knee = state.value(BodyControlId::MeasurementKnee) * 0.01;
    if knee != 0.0 {
        for side in [BodyControlSide::Left, BodyControlSide::Right] {
            if let Some(band) = &f.knee[side_index(side)] {
                apply_band_radial(out, rest, band, knee, Some(side));
            }
        }
    }

    // Front interscye: width of the front upper chest between the shoulder
    // points. Scale x about the midline inside a chest band.
    let front = state.value(BodyControlId::MeasurementFrontInterscyeLength) * 0.01;
    if front != 0.0 {
        let reference_width = BodyMeasurementId::FrontInterscyeLength
            .spec()
            .captured_target
            / BodyMeasurementId::Height.spec().captured_target
            * h;
        let k = front / reference_width.max(0.05);
        let lo = f.acromion_y - 0.16 * h;
        let hi = f.acromion_y - 0.02 * h;
        let feather = 0.03 * h;
        for (o, b) in out.iter_mut().zip(rest) {
            if b.x.abs() > f.half_shoulder_m * 1.05 {
                continue;
            }
            let w = ss(lo, lo + feather, b.y) * (1.0 - ss(hi - feather, hi, b.y));
            if w <= 0.0 {
                continue;
            }
            o.x += b.x * k * w;
        }
    }

    // Neck to waist: stretch the torso vertically from the waist line up to
    // the neck base; the head and shoulders ride on the top of the stretch.
    let neck_to_waist = state.value(BodyControlId::MeasurementNeckToWaist) * 0.01;
    if neck_to_waist != 0.0 {
        let span = (f.acromion_y - f.waist_y).max(0.1);
        for (o, b) in out.iter_mut().zip(rest) {
            let u = ((b.y - f.waist_y) / span).clamp(0.0, 1.0);
            o.y += neck_to_waist * u;
        }
    }

    // Arm-segment lengths and arm girths (upper/lower arm length, elbow,
    // wrist, hand circumference). These share the arm tube derivation used by
    // the hand fields, so they follow A-pose and T-pose rest meshes.
    let upper_len = state.value(BodyControlId::MeasurementUpperArmLength) * 0.01;
    let lower_len = state.value(BodyControlId::MeasurementLowerArmLength) * 0.01;
    let elbow_girth = state.value(BodyControlId::MeasurementElbow) * 0.01;
    let wrist_girth = state.value(BodyControlId::MeasurementWrist) * 0.01;
    let hand_circ = state.value(BodyControlId::MeasurementHandCircumference) * 0.01;
    if upper_len != 0.0
        || lower_len != 0.0
        || elbow_girth != 0.0
        || wrist_girth != 0.0
        || hand_circ != 0.0
    {
        for side in [BodyControlSide::Left, BodyControlSide::Right] {
            let Some(arm) = f.arm[side_index(side)] else {
                continue;
            };
            let s = side.sign();
            let upper_m = (arm.elbow_t * arm.length).max(0.02);
            let fore_m = ((arm.wrist_t - arm.elbow_t) * arm.length).max(0.02);
            for (o, b) in out.iter_mut().zip(rest) {
                if b.x * s <= 0.0 {
                    continue;
                }
                let t = arm.t_of(*b);
                if t <= 0.02 || t > 1.6 {
                    continue;
                }
                let axis = arm.point_at(t);
                let rel = b - axis;
                let perp = rel - arm.dir * rel.dot(arm.dir);
                let tube = if t > arm.wrist_t {
                    0.055 * h
                } else {
                    0.085 * h
                };
                if perp.length() > tube {
                    continue;
                }

                if upper_len != 0.0 || lower_len != 0.0 {
                    let axial = t * arm.length;
                    let new_axial = if t <= arm.elbow_t {
                        axial * (upper_m + upper_len) / upper_m
                    } else if t <= arm.wrist_t {
                        upper_m + upper_len + (axial - upper_m) * (fore_m + lower_len) / fore_m
                    } else {
                        axial + upper_len + lower_len
                    };
                    *o += arm.dir * (new_axial - axial);
                }
                if elbow_girth != 0.0 {
                    let w = bell((t - arm.elbow_t) / 0.05);
                    let radius = 0.5 * (arm.radius_upper + arm.radius_fore);
                    let k = elbow_girth / (2.0 * std::f32::consts::PI * radius.max(0.01));
                    *o += perp * (k * w);
                }
                if wrist_girth != 0.0 {
                    let w = bell((t - arm.wrist_t) / 0.05);
                    let k = wrist_girth / (2.0 * std::f32::consts::PI * arm.radius_fore.max(0.01));
                    *o += perp * (k * w);
                }
                if hand_circ != 0.0 {
                    let w = ss(arm.wrist_t - 0.01, arm.wrist_t + 0.01, t);
                    let radius = 0.5 * (arm.radius_width + arm.radius_thick);
                    let k = hand_circ / (2.0 * std::f32::consts::PI * radius.max(0.008));
                    *o += perp * (k * w);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Breast fields
// ---------------------------------------------------------------------------

fn apply_breast_fields(
    out: &mut [Vec3],
    rest: &[Vec3],
    f: &BodyFieldFrame,
    state: &BodyControlState,
) {
    let height = f.height_m;
    let (rx, ry, rz) = (0.075 * height, 0.075 * height, 0.115 * height);
    for side in [BodyControlSide::Left, BodyControlSide::Right] {
        let si = side_index(side);
        let s = side.sign();
        let cx = f.bust_x;
        let cy = f.bust_y;
        let cz = f.bust_z[si];

        let size = state.value(bilateral_id("breast", side, "size"));
        let projection = state.value(bilateral_id("breast", side, "projection"));
        let width = state.value(bilateral_id("breast", side, "width"));
        let roundness = state.value(bilateral_id("breast", side, "roundness"));
        let upper = state.value(bilateral_id("breast", side, "upper"));
        let lower = state.value(bilateral_id("breast", side, "lower"));
        let lift = state.value(bilateral_id("breast", side, "lift"));
        let spacing = state.value(bilateral_id("breast", side, "spacing"));
        let gravity = state.value(bilateral_id("breast", side, "gravity"));
        if [
            size, projection, width, roundness, upper, lower, lift, spacing, gravity,
        ]
        .iter()
        .all(|v| *v == 0.0)
        {
            continue;
        }

        for (o, b) in out.iter_mut().zip(rest) {
            if b.x * s <= 0.0 {
                continue;
            }
            let dx = b.x - s * cx;
            let dy = b.y - cy;
            let dz = b.z - cz;
            let rr = ((dx / rx).powi(2) + (dy / ry).powi(2) + (dz / rz).powi(2)).sqrt();
            let ell = 1.0 - ss(0.55, 1.0, rr);
            if ell <= 0.0 {
                continue;
            }
            let midline = ss(0.0, 0.03, b.x.abs());
            let w = ell * midline;
            if w <= 0.0 {
                continue;
            }
            let h = dy / ry;
            let upper_w = ss(0.05, 0.85, h);
            let lower_w = 1.0 - ss(-0.85, -0.05, h);
            let rim = ss(0.30, 0.80, h.abs());

            let depth_mm = 0.56 * size
                + projection
                + 0.125 * roundness * rim
                + 0.21 * upper * upper_w
                + 0.16 * lower * lower_w
                + 0.10 * gravity * (lower_w - upper_w);

            o.x += w * (dx * (0.007 * size + 0.01 * width) + s * 0.0005 * spacing);
            o.y += w * (dy * 0.006 * size + 0.001 * lift - 0.00013 * gravity * w);
            o.z += w * 0.001 * depth_mm;
        }
    }
}

// ---------------------------------------------------------------------------
// Glute fields
// ---------------------------------------------------------------------------

fn apply_glute_fields(
    out: &mut [Vec3],
    rest: &[Vec3],
    f: &BodyFieldFrame,
    state: &BodyControlState,
) {
    let height = f.height_m;
    let (rx, ry, rz) = (0.09 * height, 0.105 * height, 0.10 * height);
    for side in [BodyControlSide::Left, BodyControlSide::Right] {
        let si = side_index(side);
        let s = side.sign();
        let cx = f.glute_x;
        let cy = f.glute_y;
        let cz = f.glute_z[si];

        let size = state.value(bilateral_id("glute", side, "size"));
        let projection = state.value(bilateral_id("glute", side, "projection"));
        let roundness = state.value(bilateral_id("glute", side, "roundness"));
        let spread = state.value(bilateral_id("glute", side, "spread"));
        let turn = state.value(bilateral_id("glute", side, "turn"));
        let width = state.value(bilateral_id("glute", side, "width"));
        let high = state.value(bilateral_id("glute", side, "high"));
        let dip = state.value(bilateral_id("glute", side, "dip"));
        let upper = state.value(bilateral_id("glute", side, "upper"));
        let lower = state.value(bilateral_id("glute", side, "lower"));
        let lift = state.value(bilateral_id("glute", side, "lift"));
        let transition = state.value(bilateral_id("glute", side, "transition"));
        let adductor = state.value(bilateral_id("glute", side, "adductor"));
        let fold = state.value(bilateral_id("glute", side, "fold"));
        let gravity = state.value(bilateral_id("glute", side, "gravity"));
        if [
            size, projection, roundness, spread, turn, width, high, dip, upper, lower, lift,
            transition, adductor, fold, gravity,
        ]
        .iter()
        .all(|v| *v == 0.0)
        {
            continue;
        }

        for (o, b) in out.iter_mut().zip(rest) {
            if b.x * s <= 0.0 {
                continue;
            }
            let dx = b.x - s * cx;
            let dy = b.y - cy;
            let dz = b.z - cz;
            let rr = ((dx / rx).powi(2) + (dy / ry).powi(2) + (dz / rz).powi(2)).sqrt();
            let ell = 1.0 - ss(0.55, 1.0, rr);

            // Inner-thigh transition/adductor are not part of the rear glute
            // mound; they act on the medial upper thigh below the fold, so
            // they use their own vertical band instead of the glute ellipsoid.
            let inner_w = 1.0 - ss(cx - 0.065, cx - 0.005, b.x.abs());
            if inner_w > 0.0 && (transition != 0.0 || adductor != 0.0) {
                let transition_w = bell((b.y - (f.hip_y - 0.05 * height)) / (0.04 * height));
                let add_w = ss(f.hip_y - 0.30 * height, f.hip_y - 0.18 * height, b.y)
                    * (1.0 - ss(f.hip_y - 0.12 * height, f.hip_y - 0.04 * height, b.y));
                let inward_m = 0.001 * inner_w * (transition * transition_w + adductor * add_w);
                let room = (b.x.abs() - 0.004).max(0.0);
                o.x -= s * inward_m.min(room * 0.75);
            }

            if ell <= 0.0 {
                continue;
            }
            let w = ell * ss(0.0, 0.02, b.x.abs());
            if w <= 0.0 {
                continue;
            }
            let h = dy / ry;
            let upper_w = ss(0.05, 0.85, h);
            let lower_w = 1.0 - ss(-0.85, -0.05, h);
            let roundness_w = ss(0.25, 0.75, h.abs());
            let fold_w = bell((b.y - (cy - 0.03 * height)) / (0.03 * height));
            let high_w = bell((b.y - (f.crest_y - 0.04 * height)) / (0.04 * height));
            let dip_w = bell((b.y - (f.hip_y + 0.45 * (f.crest_y - f.hip_y))) / (0.035 * height));
            let outer_w = ss(cx - 0.01, cx + 0.06, b.x.abs());
            let inner_w = 1.0 - ss(cx - 0.065, cx - 0.005, b.x.abs());
            let lobe = outer_w - inner_w;

            let lateral_mm = outer_w * (width + 0.17 * size) + high_w * high + dip_w * dip;
            let shift_mm = lobe * (0.11 * spread + 0.092 * turn * lower_w);

            o.x += s * 0.001 * w * (lateral_mm + shift_mm);

            let depth_mm = (0.51 * size + projection)
                + 0.12 * roundness * roundness_w
                + 0.15 * upper * upper_w
                + 0.13 * lower * lower_w
                + 0.10 * gravity * (lower_w - upper_w);
            o.z -= 0.001 * w * depth_mm;
            o.z += 0.001 * 0.065 * fold * fold_w;
            o.y += w * (0.001 * lift - 0.00009 * gravity);
        }
    }
}

// ---------------------------------------------------------------------------
// Hip fields
// ---------------------------------------------------------------------------

fn apply_hip_fields(out: &mut [Vec3], rest: &[Vec3], f: &BodyFieldFrame, state: &BodyControlState) {
    let height = f.height_m;
    for side in [BodyControlSide::Left, BodyControlSide::Right] {
        let s = side.sign();
        let width = state.value(bilateral_id("hip", side, "width"));
        let depth = state.value(bilateral_id("hip", side, "depth"));
        let shelf = state.value(bilateral_id("hip", side, "shelf"));
        let taper = state.value(bilateral_id("hip", side, "taper"));
        if [width, depth, shelf, taper].iter().all(|v| *v == 0.0) {
            continue;
        }
        let sigma = 0.05 * height;
        let shelf_y = f.crest_y - 0.01;
        let taper_y = f.hip_y - 0.06 * height;
        for (o, b) in out.iter_mut().zip(rest) {
            if b.x * s <= 0.0 {
                continue;
            }
            let side_w = ss(0.0, 0.03, b.x.abs());
            let w = bell((b.y - f.hip_y) / sigma) * side_w;
            if w > 0.0 {
                o.x += s * 0.001 * width * w;
                if depth != 0.0 {
                    let zdir = if b.z >= f.hip_mid_z { 1.0 } else { -1.0 };
                    o.z += zdir * 0.001 * 0.5 * depth * w;
                }
            }
            if shelf != 0.0 {
                let shelf_w = bell((b.y - shelf_y) / (0.45 * sigma)) * side_w;
                o.x += s * 0.001 * shelf * shelf_w;
            }
            if taper != 0.0 {
                let taper_w = bell((b.y - taper_y) / sigma) * side_w;
                o.x += s * 0.001 * taper * taper_w;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Calf fields
// ---------------------------------------------------------------------------

fn apply_calf_fields(
    out: &mut [Vec3],
    rest: &[Vec3],
    f: &BodyFieldFrame,
    state: &BodyControlState,
) {
    for side in [BodyControlSide::Left, BodyControlSide::Right] {
        let si = side_index(side);
        let s = side.sign();
        let girth = state.value(bilateral_id("calf", side, "girth")) * 0.01;
        let height_delta = state.value(bilateral_id("calf", side, "height")) * 0.01;
        if girth == 0.0 && height_delta == 0.0 {
            continue;
        }
        let band = f.calf[si];
        if let Some(band) = band {
            if girth != 0.0 {
                let k = girth / (2.0 * std::f32::consts::PI * band.radius_m);
                for (o, b) in out.iter_mut().zip(rest) {
                    if b.x * s <= 0.0 || b.y < band.y_min || b.y > band.y_max {
                        continue;
                    }
                    let w = ss(band.y_min, band.y_min + 0.06, b.y)
                        * (1.0 - ss(band.y_max - 0.06, band.y_max, b.y));
                    if w <= 0.0 {
                        continue;
                    }
                    o.x += (b.x - band.center_x) * k * w;
                    o.z += (b.z - band.center_z) * k * w;
                }
            }
        }
        if height_delta != 0.0 {
            let sigma = 0.055 * f.height_m;
            for (o, b) in out.iter_mut().zip(rest) {
                if b.x * s <= 0.0 || b.y < f.ankle_y || b.y > f.knee_y {
                    continue;
                }
                let w = ss(f.ankle_y + 0.02, f.ankle_y + 0.08, b.y)
                    * (1.0 - ss(f.knee_y - 0.05, f.knee_y, b.y));
                if w <= 0.0 {
                    continue;
                }
                let g = bell((b.y - f.calf_belly_y) / sigma);
                o.y += height_delta * w * g;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Hand fields
// ---------------------------------------------------------------------------

fn apply_hand_fields(
    out: &mut [Vec3],
    rest: &[Vec3],
    f: &BodyFieldFrame,
    state: &BodyControlState,
) {
    for side in [BodyControlSide::Left, BodyControlSide::Right] {
        let Some(arm) = f.arm[side_index(side)] else {
            continue;
        };
        let s = side.sign();
        let hand_len = state.value(bilateral_id("hand", side, "length")) * 0.01;
        let hand_width = state.value(bilateral_id("hand", side, "width")) * 0.01;
        let hand_thickness = state.value(bilateral_id("hand", side, "thickness")) * 0.01;
        let finger_len = state.value(bilateral_id("hand", side, "finger_length")) * 0.01;
        let finger_taper = state.value(bilateral_id("hand", side, "finger_taper"));
        let finger_splay = state.value(bilateral_id("hand", side, "finger_splay"));
        let nail = state.value(bilateral_id("hand", side, "nail_length"));
        if [
            hand_len,
            hand_width,
            hand_thickness,
            finger_len,
            finger_taper,
            finger_splay,
        ]
        .iter()
        .all(|v| *v == 0.0)
            && (nail - 0.25).abs() < 1e-9
        {
            continue;
        }
        let t_wrist = arm.wrist_t;
        let t_finger = t_wrist + 0.55 * (1.0 - t_wrist).max(0.05);
        let width_scale = 0.5 * hand_width / arm.radius_width;
        let thick_scale = 0.5 * hand_thickness / arm.radius_thick;

        for (o, b) in out.iter_mut().zip(rest) {
            if b.x * s <= 0.0 {
                continue;
            }
            let t = arm.t_of(*b);
            if t <= t_wrist - 0.01 {
                continue;
            }
            let w_hand = ss(t_wrist - 0.01, t_wrist + 0.01, t);
            if w_hand <= 0.0 {
                continue;
            }
            let axis = arm.point_at(t);
            let rel = b - axis;
            let perp = rel - arm.dir * rel.dot(arm.dir);
            // Exclude vertices that merely project onto the (possibly
            // diagonal) arm axis, such as the legs in an A-pose.
            if perp.length() > 0.055 * f.height_m {
                continue;
            }
            let f_len = ((t - t_wrist) / (1.0 - t_wrist).max(0.05)).clamp(0.0, 1.5);
            let f_finger = ((t - t_finger) / (1.0 - t_finger).max(0.05)).clamp(0.0, 1.5);

            if hand_len != 0.0 {
                *o += arm.dir * (hand_len * f_len * w_hand);
            }
            let w_u = rel.dot(arm.width_dir);
            let w_v = rel.dot(arm.thick_dir);
            if hand_width != 0.0 {
                *o += arm.width_dir * (w_u * width_scale * w_hand);
            }
            if hand_thickness != 0.0 {
                *o += arm.thick_dir * (w_v * thick_scale * w_hand);
            }
            if finger_len != 0.0 && t > t_finger {
                *o += arm.dir * (finger_len * f_finger * w_hand);
            }
            if finger_taper != 0.0 {
                let w = ss(t_finger, 1.0, t);
                *o += perp * (-finger_taper * 0.08 * w);
            }
            if finger_splay != 0.0 {
                let w = ss(t_finger, 1.0, t);
                *o += arm.width_dir * (w_u * finger_splay * 0.15 * w);
            }
            let nail_delta = nail - 0.25;
            if nail_delta != 0.0 {
                let w = ss(0.965, 1.0, t);
                *o += arm.dir * (nail_delta * 0.006 * w);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Foot fields
// ---------------------------------------------------------------------------

fn apply_foot_fields(
    out: &mut [Vec3],
    rest: &[Vec3],
    f: &BodyFieldFrame,
    state: &BodyControlState,
) {
    for side in [BodyControlSide::Left, BodyControlSide::Right] {
        let Some(foot) = f.foot[side_index(side)] else {
            continue;
        };
        let s = side.sign();
        let length = state.value(bilateral_id("foot", side, "length")) * 0.01;
        let width = state.value(bilateral_id("foot", side, "width")) * 0.01;
        let arch = state.value(bilateral_id("foot", side, "arch")) - 0.5;
        let toe_spread = state.value(bilateral_id("foot", side, "toe_spread"));
        let toe_length = state.value(bilateral_id("foot", side, "toe_length")) * 0.01;
        let heel_width = state.value(bilateral_id("foot", side, "heel_width")) * 0.01;
        let instep = state.value(bilateral_id("foot", side, "instep")) * 0.01;
        if [
            length, width, arch, toe_spread, toe_length, heel_width, instep,
        ]
        .iter()
        .all(|v| *v == 0.0)
        {
            continue;
        }
        let length_m = foot.length_m.max(0.05);
        let width_scale = 0.5 * width / foot.half_width;
        let heel_scale = 0.5 * heel_width / foot.half_width;
        for (o, b) in out.iter_mut().zip(rest) {
            if b.x * s <= 0.0 || b.y >= foot.top_y {
                continue;
            }
            let w = 1.0 - ss(0.82 * foot.top_y, foot.top_y, b.y);
            if w <= 0.0 {
                continue;
            }
            let u = ((b.z - foot.heel_z) / length_m).clamp(0.0, 1.5);
            if length != 0.0 {
                o.z += (b.z - foot.heel_z) * (length / length_m) * w;
            }
            if width != 0.0 {
                o.x += (b.x - foot.center_x) * width_scale * w;
            }
            if arch != 0.0 {
                let w_arch = bell((u - 0.42) / 0.20);
                o.y += arch * 0.02 * w_arch * w;
            }
            if toe_spread != 0.0 {
                let wt = ss(0.70, 0.95, u) * w;
                o.x += (b.x - foot.center_x) * toe_spread * 0.15 * wt;
            }
            if toe_length != 0.0 {
                let wt = ss(0.72, 0.95, u) * w;
                o.z += toe_length * ((u - 0.72) / 0.28).clamp(0.0, 1.5) * wt;
            }
            if heel_width != 0.0 {
                let wh = (1.0 - ss(0.15, 0.35, u)) * w;
                o.x += (b.x - foot.center_x) * heel_scale * wh;
            }
            if instep != 0.0 {
                let wi = bell((u - 0.52) / 0.18) * w;
                o.y += instep * wi;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    fn interp(s: f32, knots: &[(f32, f32)]) -> f32 {
        if s <= knots[0].0 {
            return knots[0].1;
        }
        for pair in knots.windows(2) {
            if s <= pair[1].0 {
                let span = (pair[1].0 - pair[0].0).max(1e-6);
                let t = ((s - pair[0].0) / span).clamp(0.0, 1.0);
                return pair[0].1 + (pair[1].1 - pair[0].1) * t;
            }
        }
        knots[knots.len() - 1].1
    }

    fn push_ring_xz(out: &mut Vec<Vec3>, y: f32, rx: f32, rz: f32, zc: f32, count: u32) {
        for k in 0..count {
            let a = std::f32::consts::TAU * k as f32 / count as f32;
            out.push(Vec3::new(rx * a.cos(), y, zc + rz * a.sin()));
        }
    }

    fn push_ring_around_x(out: &mut Vec<Vec3>, x: f32, y: f32, z: f32, r: f32, count: u32) {
        for k in 0..count {
            let a = std::f32::consts::TAU * k as f32 / count as f32;
            out.push(Vec3::new(x, y + r * a.cos(), z + r * a.sin()));
        }
    }

    /// A deterministic, mirror-symmetric full-body point cloud with every
    /// anatomical region the control fields address. It is a test aid, not a
    /// rendering mesh: torso, neck, head, two legs, two T-pose arms and two feet.
    fn probe_base() -> BodyControlBase {
        let measurements = BodyMeasurements::default();
        let phenotype = AnatomicalPhenotypeParams::default();
        let lms = AnatomicalLandmarkSet::compute(&measurements, &phenotype);
        let at = |name: &str| {
            lms.get(name)
                .unwrap_or_else(|| panic!("landmark {name} present"))
                .position_m
        };
        let acromion = at("acromion_l");
        let acromion_x = acromion.x.abs();
        let acromion_y = acromion.y;
        let hip_y = at("greater_trochanter_l").y;
        let hip_x = at("greater_trochanter_l").x.abs();
        let ankle_y = at("lateral_malleolus_l").y;
        let menton_y = at("menton").y;
        let height_m = at("cranial_vertex").y;
        let leg_x = at("patella_l").x.abs();

        let mut v = Vec::new();

        // Torso: 11 rings of 40 vertices from below the hip to the acromion.
        let t_values = [
            0.0f32, 0.08, 0.16, 0.28, 0.40, 0.52, 0.64, 0.76, 0.86, 0.94, 1.0,
        ];
        let rx_factors = [
            1.0f32, 1.02, 1.0, 0.92, 0.86, 0.88, 0.95, 1.05, 1.15, 1.27, 1.35,
        ];
        for (t, factor) in t_values.iter().zip(rx_factors) {
            let y = hip_y - 0.03 + t * (acromion_y - hip_y + 0.04);
            let rx = hip_x * factor;
            let rz = (0.66 * hip_x) * (0.95 + 0.2 * ss(0.45, 1.0, *t));
            push_ring_xz(&mut v, y, rx, rz, 0.0, 40);
        }

        // Neck rings.
        for k in 0..3 {
            let y = acromion_y + 0.01 + (menton_y - acromion_y - 0.015) * k as f32 / 2.0;
            push_ring_xz(&mut v, y, 0.052, 0.052, -0.008, 16);
        }

        // Head ellipsoid.
        let head_center = (menton_y + height_m) * 0.5;
        let head_half = (height_m - menton_y) * 0.5;
        for k in 1..8 {
            let lat = std::f32::consts::PI * k as f32 / 8.0;
            let y = head_center + head_half * lat.cos();
            let r = lat.sin();
            push_ring_xz(&mut v, y, 0.072 * r, 0.088 * r, 0.01, 16);
        }

        // Legs: 9 rings per side.
        for side in [BodyControlSide::Left, BodyControlSide::Right] {
            let s = side.sign();
            for k in 0..9 {
                let t = k as f32 / 8.0;
                let y = ankle_y + 0.01 + t * (hip_y - ankle_y - 0.02);
                let radius = interp(
                    t,
                    &[
                        (0.0, 0.032),
                        (0.30, 0.058),
                        (0.50, 0.052),
                        (0.72, 0.075),
                        (0.97, 0.086),
                        (1.0, 0.088),
                    ],
                );
                push_ring_xz(&mut v, y, radius, radius, 0.0, 16);
                // Shift the ring to the leg axis by translating the just-added ring.
                let start = v.len() - 16;
                for p in &mut v[start..] {
                    p.x += s * leg_x;
                }
            }
        }

        // T-pose arms: 14 rings per side around the X axis.
        let hand_len = 0.105 * height_m;
        let tip_x = acromion_x + measurements.arm_length_cm * 0.01 + hand_len;
        for side in [BodyControlSide::Left, BodyControlSide::Right] {
            let s = side.sign();
            for k in 0..14 {
                let t = k as f32 / 13.0;
                let x = acromion_x * 1.08 + t * (tip_x - acromion_x * 1.08);
                let radius = interp(
                    t,
                    &[
                        (0.0, 0.048),
                        (0.45, 0.045),
                        (0.70, 0.036),
                        (0.82, 0.030),
                        (0.95, 0.024),
                        (1.0, 0.014),
                    ],
                );
                push_ring_around_x(&mut v, s * x, acromion_y, acromion.z, radius, 12);
            }
        }

        // Feet: 5 rings per side.
        for side in [BodyControlSide::Left, BodyControlSide::Right] {
            let s = side.sign();
            for k in 0..5 {
                let z = -0.11 + k as f32 / 4.0 * 0.235;
                let rx = if k == 4 { 0.028 } else { 0.040 };
                for j in 0..8 {
                    let a = std::f32::consts::TAU * j as f32 / 8.0;
                    v.push(Vec3::new(
                        s * leg_x + rx * a.cos(),
                        0.04 + 0.04 * a.sin(),
                        z,
                    ));
                }
            }
        }

        BodyControlBase::new(v, measurements)
    }

    fn mirror_index(rest: &[Vec3], index: usize) -> usize {
        let target = Vec3::new(-rest[index].x, rest[index].y, rest[index].z);
        rest.iter()
            .position(|p| (*p - target).length_squared() < 1e-8)
            .unwrap_or_else(|| panic!("probe vertex {index} has a mirror partner"))
    }

    #[test]
    fn registry_is_complete_well_formed_and_round_trips_names() {
        assert_eq!(BodyControlRegistry::len(), 128);
        assert_eq!(BodyControlRegistry::len(), BodyControlId::ALL.len());
        assert_eq!(BODY_CONTROL_SPECS.len(), BodyControlId::ALL.len());

        let mut names = BTreeSet::new();
        for (index, spec) in BODY_CONTROL_SPECS.iter().enumerate() {
            assert_eq!(spec.id as usize, index, "registry order matches enum order");
            assert_eq!(spec.id, BodyControlId::ALL[index]);
            assert_eq!(spec.id.spec().name, spec.name);
            assert_eq!(spec.id.name(), spec.name);
            assert!(names.insert(spec.name), "duplicate name {}", spec.name);
            assert!(spec.min.is_finite() && spec.max.is_finite() && spec.default.is_finite());
            assert!(spec.min < spec.max, "{} has an empty range", spec.name);
            assert!(
                spec.min <= spec.default && spec.default <= spec.max,
                "{} default outside range",
                spec.name
            );
            assert!(
                !spec.summary.is_empty(),
                "{} lacks a description",
                spec.name
            );
            assert_eq!(spec.name.parse::<BodyControlId>().unwrap(), spec.id);
            assert_eq!(spec.id.to_string(), spec.name);
            assert_eq!(spec.default_fraction().is_finite(), true);
            if let Some(side) = spec.side {
                assert!(spec.name.contains(&format!(".{}.", side.token())));
                let pair = spec.bilateral_pair().expect("bilateral partner");
                assert_ne!(pair, spec.id);
                let ps = pair.spec();
                assert_eq!(ps.side, Some(side.opposite()));
                assert_eq!(ps.min, spec.min);
                assert_eq!(ps.max, spec.max);
                assert_eq!(ps.default, spec.default);
                assert_eq!(ps.unit, spec.unit);
                assert_eq!(ps.group, spec.group);
                assert_eq!(ps.bilateral_pair(), Some(spec.id));
                assert!(ps.name.contains(&format!(".{}.", side.opposite().token())));
            } else {
                assert_eq!(spec.bilateral_pair(), None);
                assert!(!spec.name.contains(".left.") && !spec.name.contains(".right."));
            }
        }

        let count = |group: BodyControlGroup| BodyControlRegistry::in_group(group).count();
        assert_eq!(count(BodyControlGroup::Proportions), 16);
        assert_eq!(count(BodyControlGroup::Age), 2);
        assert_eq!(count(BodyControlGroup::Build), 9);
        assert_eq!(count(BodyControlGroup::Breast), 18);
        assert_eq!(count(BodyControlGroup::Glute), 30);
        assert_eq!(count(BodyControlGroup::Hip), 8);
        assert_eq!(count(BodyControlGroup::Calf), 4);
        assert_eq!(count(BodyControlGroup::Hand), 14);
        assert_eq!(count(BodyControlGroup::Foot), 14);
        assert_eq!(count(BodyControlGroup::Measurements), 13);
        assert_eq!(
            BodyControlRegistry::get(BodyControlId::AgeYears).unit,
            BodyControlUnit::Year
        );
        assert_eq!(
            BodyControlRegistry::lookup("breast.left.projection")
                .unwrap()
                .id,
            BodyControlId::BreastLeftProjection
        );
        assert!(BodyControlRegistry::lookup("not a control").is_none());
        assert_eq!(
            "not a control".parse::<BodyControlId>(),
            Err(BodyControlError::UnknownControl("not a control".to_owned()))
        );
    }

    #[test]
    fn default_state_is_neutral_and_round_trips() {
        let base = probe_base();
        let state = BodyControlState::default();

        let evaluation = evaluate_body_controls(&base, &state).unwrap();
        assert_eq!(evaluation.vertices, base.rest_vertices);
        assert_eq!(evaluation.measurements, base.reference_measurements);
        assert_eq!(evaluation.moved_vertices, 0);
        assert_eq!(evaluation.max_displacement_m, 0.0);
        assert_eq!(evaluation.phenotype, state.phenotype());
        assert_eq!(state.schema(), BODY_CONTROLS_SCHEMA);

        let json = serde_json::to_string(&state).unwrap();
        let back: BodyControlState = serde_json::from_str(&json).unwrap();
        assert_eq!(back, state);
        assert_eq!(back.symmetry(), BodyControlSymmetry::Linked);
        assert_eq!(back.override_count(), 0);
        assert_eq!(state.validate(), Ok(()));
    }

    #[test]
    fn values_are_range_checked_and_round_trip_across_sides() {
        let mut state = BodyControlState::default();
        assert!(matches!(
            state.set(BodyControlId::ProportionHeight, 20.01),
            Err(BodyControlError::OutOfRange { .. })
        ));
        assert!(matches!(
            state.set(BodyControlId::ProportionHeadWidth, -2.01),
            Err(BodyControlError::OutOfRange { .. })
        ));
        assert!(matches!(
            state.set(BodyControlId::AgeYears, f32::NAN),
            Err(BodyControlError::NonFinite { .. })
        ));
        assert!(matches!(
            state.set(BodyControlId::BuildBodyFat, f32::INFINITY),
            Err(BodyControlError::NonFinite { .. })
        ));
        assert_eq!(state.override_count(), 0, "rejected writes do not mutate");

        state.set(BodyControlId::ProportionHeight, 20.0).unwrap();
        state.set(BodyControlId::AgeYears, 0.0).unwrap();
        state
            .set(BodyControlId::BreastLeftProjection, 20.0)
            .unwrap();
        state.set(BodyControlId::GluteRightSize, 40.0).unwrap();
        assert_eq!(state.value(BodyControlId::BreastLeftProjection), 20.0);
        assert_eq!(
            state.value(BodyControlId::BuildBodyFat),
            BodyControlRegistry::get(BodyControlId::BuildBodyFat).default
        );

        let json = serde_json::to_value(&state).unwrap();
        assert_eq!(json["schema"], BODY_CONTROLS_SCHEMA);
        assert_eq!(json["values"]["breast.left.projection"], 20.0);
        let back: BodyControlState = serde_json::from_value(json.clone()).unwrap();
        assert_eq!(back, state);
        assert_eq!(back.validate(), Ok(()));

        // Unknown control names and future schema versions are rejected.
        let mut unknown = json.clone();
        unknown["values"]["breast.left.wingspan"] = serde_json::json!(2.0);
        assert!(serde_json::from_value::<BodyControlState>(unknown).is_err());
        let mut future = json.clone();
        future["schema"] = serde_json::json!("foreplay.persona.body-controls/99");
        assert!(serde_json::from_value::<BodyControlState>(future).is_err());

        state.reset(BodyControlId::ProportionHeight);
        assert_eq!(state.value(BodyControlId::ProportionHeight), 0.0);
        state.reset_all();
        assert_eq!(state.override_count(), 0);
        assert_eq!(state.value(BodyControlId::AgeYears), 28.0);
    }

    #[test]
    fn linked_mirrors_and_independent_is_asymmetric() {
        let base = probe_base();
        let left = BodyControlId::BreastLeftProjection;
        let right = BodyControlId::BreastRightProjection;

        let mut linked = BodyControlState::default();
        linked.set(left, 20.0).unwrap();
        assert_eq!(linked.value(left), 20.0);
        assert_eq!(linked.value(right), 20.0);
        let symmetric = evaluate_body_controls(&base, &linked).unwrap();
        assert!(symmetric.max_displacement_m > 0.01);
        for (index, &p) in base.rest_vertices.iter().enumerate() {
            if p.x < -0.03 {
                let j = mirror_index(&base.rest_vertices, index);
                let di = symmetric.vertices[index] - p;
                let dj = symmetric.vertices[j] - base.rest_vertices[j];
                let mirrored = Vec3::new(-di.x, di.y, di.z);
                assert!(
                    (mirrored - dj).length() < 1e-4,
                    "linked symmetry mismatch at {index}: {mirrored:?} vs {dj:?}"
                );
            }
        }

        let mut independent = BodyControlState::default();
        independent
            .set_symmetry(BodyControlSymmetry::Independent)
            .unwrap();
        independent.set(left, 20.0).unwrap();
        assert_eq!(independent.value(right), 0.0);
        let asymmetric = evaluate_body_controls(&base, &independent).unwrap();
        assert!(asymmetric.max_displacement_m > 0.01);
        let mut left_moved = 0usize;
        for (index, &p) in base.rest_vertices.iter().enumerate() {
            let moved = (asymmetric.vertices[index] - p).length();
            if p.x > 0.0 {
                assert!(
                    moved < 1e-7,
                    "independent left edit moved right-side vertex {index}"
                );
            } else if moved > 1e-6 {
                left_moved += 1;
            }
        }
        assert!(left_moved > 10, "left-side geometry actually changed");
        assert!(matches!(
            independent.set_symmetry(BodyControlSymmetry::Linked),
            Err(BodyControlError::SymmetryMismatch { .. })
        ));
        independent.mirror_left_to_right();
        assert_eq!(independent.value(right), 20.0);
        independent
            .set_symmetry(BodyControlSymmetry::Linked)
            .unwrap();
    }

    #[test]
    fn every_geometric_control_changes_geometry_at_an_extreme() {
        let base = probe_base();
        let mut failures = Vec::new();
        let mut tested = 0usize;
        for &id in BodyControlId::ALL {
            if id == BodyControlId::AgeSkinElasticity {
                continue; // dermal value, covered separately below
            }
            let spec = id.spec();
            let value = if (spec.default - spec.max).abs() < 1e-9 {
                spec.min
            } else {
                spec.max
            };
            let mut state = BodyControlState::default();
            state.set(id, value).unwrap();
            let evaluation = evaluate_body_controls(&base, &state).unwrap();
            tested += 1;
            if evaluation.moved_vertices == 0 || evaluation.max_displacement_m < 1e-5 {
                failures.push(format!(
                    "{} @ {} -> moved={} max={}e-3 m",
                    spec.name,
                    value,
                    evaluation.moved_vertices,
                    evaluation.max_displacement_m * 1000.0
                ));
            }
        }
        assert_eq!(tested, BodyControlRegistry::len() - 1);
        assert!(failures.is_empty(), "silent no-op controls: {failures:#?}");

        // The dermal control is not a geometry field; it must still change the
        // evaluated phenotype rather than being a dead setting.
        let mut elasticity = BodyControlState::default();
        elasticity
            .set(BodyControlId::AgeSkinElasticity, 1.0)
            .unwrap();
        let evaluated = evaluate_body_controls(&base, &elasticity).unwrap();
        assert!((evaluated.phenotype.skin_elasticity - 1.0).abs() < 1e-6);
        let mut aged = BodyControlState::default();
        aged.set(BodyControlId::AgeYears, 70.0).unwrap();
        let aged_eval = evaluate_body_controls(&base, &aged).unwrap();
        assert!(
            (aged_eval.phenotype.skin_elasticity
                - AnatomicalPhenotypeParams::expected_skin_elasticity(70.0))
            .abs()
                < 1e-6,
            "skin elasticity follows age unless explicitly overridden"
        );
    }

    #[test]
    fn proportions_change_measurements_and_geometry() {
        let base = probe_base();
        let mut state = BodyControlState::default();
        state.set(BodyControlId::ProportionHeight, 10.0).unwrap();
        let evaluated = evaluate_body_controls(&base, &state).unwrap();
        assert!((evaluated.measurements.height_cm - 185.0).abs() < 1e-3);
        assert!(evaluated.max_displacement_m > 0.09);
        assert_eq!(
            evaluated.measurements.height_cm,
            evaluated.measurements.height_cm
        );

        let mut waist = BodyControlState::default();
        waist
            .set(BodyControlId::ProportionWaistGirth, 10.0)
            .unwrap();
        let e = evaluate_body_controls(&base, &waist).unwrap();
        assert!((e.measurements.waist_cm - 90.0).abs() < 1e-3);
        assert!(e.max_displacement_m > 0.005);

        let mut shoulder = BodyControlState::default();
        shoulder
            .set(BodyControlId::ProportionShoulderBalance, 1.0)
            .unwrap();
        let e = evaluate_body_controls(&base, &shoulder).unwrap();
        assert!(e.moved_vertices > 0 && e.max_displacement_m > 1e-4);
    }

    #[test]
    fn calibrated_presets_are_reproduced_by_the_continuous_controls() {
        let base = probe_base();
        for preset in PersonaBodyPreset::ALL {
            let state = BodyControlState::from_preset(preset).unwrap();
            assert_eq!(state.validate(), Ok(()));
            let evaluation = evaluate_body_controls(&base, &state).unwrap();
            let target = preset.measurements();
            let got = evaluation.measurements;
            let pairs = [
                ("height", got.height_cm, target.height_cm),
                ("chest", got.chest_cm, target.chest_cm),
                ("waist", got.waist_cm, target.waist_cm),
                ("hips", got.hips_cm, target.hips_cm),
                ("inseam", got.inseam_cm, target.inseam_cm),
                ("shoulder", got.shoulder_width_cm, target.shoulder_width_cm),
                ("arm", got.arm_length_cm, target.arm_length_cm),
            ];
            for (name, a, b) in pairs {
                assert!(
                    (a - b).abs() < 0.01,
                    "{preset:?} {name}: got {a} expected {b}"
                );
            }
            assert!(evaluation.moved_vertices > 0, "{preset:?} must move body");
        }
    }

    #[test]
    fn breast_projection_is_forward_local_and_keeps_the_midline_still() {
        let base = probe_base();
        let mut state = BodyControlState::default();
        state
            .set_symmetry(BodyControlSymmetry::Independent)
            .unwrap();
        state
            .set(BodyControlId::BreastLeftProjection, 20.0)
            .unwrap();
        let evaluated = evaluate_body_controls(&base, &state).unwrap();
        let mut max_forward = 0.0f32;
        let mut max_backward = 0.0f32;
        for (i, &p) in base.rest_vertices.iter().enumerate() {
            let d = evaluated.vertices[i] - p;
            if p.x.abs() < 0.004 || p.x > 0.0 {
                assert!(d.length() < 1e-6, "midline/right vertex {i} moved");
            }
            if p.x < 0.0 {
                max_forward = max_forward.max(d.z);
                max_backward = max_backward.min(d.z);
                if p.y < 0.85 || p.y > 1.46 {
                    assert!(
                        d.length() < 1e-6,
                        "field leaked outside chest at {i}: {d:?}"
                    );
                }
            }
        }
        assert!(
            max_forward > 0.012,
            "breast apex moved forward: {max_forward}"
        );
        assert_eq!(max_backward, 0.0, "projection only moves forward");
    }

    #[test]
    fn glute_projection_is_rearward_side_local_and_does_not_cross_midline() {
        let base = probe_base();
        let mut state = BodyControlState::default();
        state
            .set_symmetry(BodyControlSymmetry::Independent)
            .unwrap();
        state
            .set(BodyControlId::GluteRightProjection, 25.0)
            .unwrap();
        let evaluated = evaluate_body_controls(&base, &state).unwrap();
        let mut max_backward = 0.0f32;
        for (i, &p) in base.rest_vertices.iter().enumerate() {
            let d = evaluated.vertices[i] - p;
            assert!(
                p.x * (evaluated.vertices[i].x) >= 0.0,
                "vertex {i} crossed the midline"
            );
            if p.x < 0.0 || p.x.abs() < 0.004 {
                assert!(d.length() < 1e-6, "left/midline vertex {i} moved");
            } else if p.x > 0.0 {
                assert!(d.z <= 1e-9, "glute projection moves only rearward");
                max_backward = max_backward.max(-d.z);
            }
        }
        assert!(
            max_backward > 0.01,
            "right glute moved rearward: {max_backward}"
        );
    }

    #[test]
    fn hand_and_foot_controls_are_side_local_and_limb_scoped() {
        let base = probe_base();
        let mut state = BodyControlState::default();
        state
            .set_symmetry(BodyControlSymmetry::Independent)
            .unwrap();
        state.set(BodyControlId::HandLeftLength, 2.0).unwrap();
        state.set(BodyControlId::FootRightLength, 2.0).unwrap();
        let evaluated = evaluate_body_controls(&base, &state).unwrap();
        let mut left_hand = 0usize;
        let mut right_foot = 0usize;
        for (i, &p) in base.rest_vertices.iter().enumerate() {
            let d = evaluated.vertices[i] - p;
            let moved = d.length() > 1e-6;
            if p.x > 0.0 && p.y > 0.5 {
                assert!(!moved, "left hand edit moved right-upper vertex {i}");
            }
            if p.x < 0.0 && p.y < 0.15 {
                assert!(!moved, "right foot edit moved left-foot vertex {i}");
            }
            if p.x < 0.0 && p.y > 0.9 && moved {
                left_hand += 1;
            }
            if p.x > 0.0 && p.y < 0.15 && moved {
                right_foot += 1;
            }
        }
        assert!(left_hand > 5, "left hand geometry changed");
        assert!(right_foot > 5, "right foot geometry changed");
    }

    #[test]
    fn age_and_build_drive_the_phenotype_and_change_the_silhouette() {
        let base = probe_base();
        let mut state = BodyControlState::default();
        state.set(BodyControlId::AgeYears, 8.0).unwrap();
        let child = evaluate_body_controls(&base, &state).unwrap();
        assert!(child.measurements.height_cm < 140.0);
        assert!(child.max_displacement_m > 0.05);

        let mut muscular = BodyControlState::default();
        muscular.set(BodyControlId::BuildMuscleMass, 0.9).unwrap();
        let strong = evaluate_body_controls(&base, &muscular).unwrap();
        assert!(strong.measurements.chest_cm > 96.0);
        assert!(strong.max_displacement_m > 0.002);

        let mut fat = BodyControlState::default();
        fat.set(BodyControlId::BuildBodyFat, 0.9).unwrap();
        let full = evaluate_body_controls(&base, &fat).unwrap();
        assert!(full.measurements.waist_cm > 80.0);
        assert!(full.max_displacement_m > 0.002);
    }

    #[test]
    fn original_115_control_ids_are_extended_not_reordered() {
        // Original slice ended at index 114 with FootRightInstep; new rows are
        // appended so any persisted state that references a canonical name
        // keeps the same id, serde key and metadata.
        assert_eq!(BodyControlId::ALL[0], BodyControlId::ProportionHeight);
        assert_eq!(BodyControlId::ALL[114], BodyControlId::FootRightInstep);
        assert_eq!(BodyControlId::ALL[115], BodyControlId::MeasurementBustSpan);
        assert_eq!(
            BodyControlId::ALL[127],
            BodyControlId::MeasurementHandCircumference
        );
        assert_eq!(BodyControlId::ProportionHeight.name(), "proportions.height");
        assert_eq!(BodyControlId::FootRightInstep.name(), "foot.right.instep");
        // Existing bounds were not loosened in this extension.
        for (id, min, max) in [
            (BodyControlId::ProportionHeight, -20.0, 20.0),
            (BodyControlId::ProportionShoulderWidth, -14.0, 14.0),
            (BodyControlId::AgeYears, 0.0, 120.0),
            (BodyControlId::BuildBodyFat, 0.0, 1.0),
            (BodyControlId::BreastLeftSize, -30.0, 45.0),
            (BodyControlId::GluteRightProjection, -16.0, 25.0),
            (BodyControlId::HandLeftNailLength, 0.0, 1.0),
            (BodyControlId::FootLeftArch, 0.0, 1.0),
        ] {
            assert_eq!(id.spec().min, min, "{} min", id.name());
            assert_eq!(id.spec().max, max, "{} max", id.name());
        }
        // New offsets use a symmetric bound of half the captured UE range width.
        for spec in BodyControlRegistry::in_group(BodyControlGroup::Measurements) {
            assert_eq!(spec.unit, BodyControlUnit::Centimeter);
            assert_eq!(spec.default, 0.0);
            assert!(spec.min < 0.0 && -spec.min == spec.max);
            assert_eq!(spec.side, None);
        }
        assert_eq!(
            BodyControlRegistry::get(BodyControlId::MeasurementBustSpan).min,
            -10.8
        );
        assert_eq!(
            BodyControlRegistry::get(BodyControlId::MeasurementBustSpan).max,
            10.8
        );
        assert_eq!(
            BodyControlRegistry::get(BodyControlId::MeasurementUnderbust).min,
            -50.4
        );
        // Round-1 JSON states still deserialize unchanged after the additive
        // registry extension.
        let legacy = r#"{"schema":"foreplay.persona.body-controls/1","symmetry":"independent","values":{"proportions.height":5.0,"breast.left.projection":20.0}}"#;
        let old: BodyControlState = serde_json::from_str(legacy).unwrap();
        assert_eq!(old.value(BodyControlId::ProportionHeight), 5.0);
        assert_eq!(old.value(BodyControlId::BreastLeftProjection), 20.0);
        assert_eq!(old.value(BodyControlId::BreastRightProjection), 0.0);
    }

    #[test]
    fn ue59_measurement_table_is_complete_and_exact() {
        assert_eq!(BodyMeasurementRegistry::len(), 27);
        assert_eq!(BodyMeasurementId::ALL.len(), 27);
        for (index, spec) in BODY_MEASUREMENT_SPECS.iter().enumerate() {
            assert_eq!(spec.id as usize, index);
            assert_eq!(spec.id, BodyMeasurementId::ALL[index]);
            assert_eq!(spec.id.spec().ue_name, spec.ue_name);
            assert_eq!(spec.id.name(), spec.name);
            assert!(!spec.summary.is_empty());
            assert!(spec.captured_target.is_finite());
            assert!(spec.captured_unscaled.0 < spec.captured_unscaled.1);
            assert!(spec.captured_scaled.0 < spec.captured_scaled.1);
            assert_eq!(spec.control.is_some(), spec.editable);
            if let Some(control) = spec.control {
                assert_eq!(control.spec().unit, BodyControlUnit::Centimeter);
                assert_eq!(control.spec().default, 0.0);
            }
        }

        let height = BodyMeasurementId::Height.spec();
        assert_eq!(height.ue_name, "Height");
        assert!((height.captured_unscaled.0 - 131.926).abs() < 0.001);
        assert!((height.captured_unscaled.1 - 214.991).abs() < 0.001);
        let bust = BodyMeasurementId::BustSpan.spec();
        assert_eq!(bust.ue_name, "Bust Span");
        assert_eq!(bust.control, Some(BodyControlId::MeasurementBustSpan));
        assert!((bust.captured_unscaled.0 - 13.681).abs() < 0.001);
        assert!((bust.captured_unscaled.1 - 35.180).abs() < 0.001);
        assert!((bust.captured_scaled.0 - 16.69).abs() < 0.01);
        assert!((bust.captured_scaled.1 - 29.16).abs() < 0.01);
        assert_eq!(
            BodyControlId::MeasurementBustSpan.measurement(),
            Some(BodyMeasurementId::BustSpan)
        );
        assert_eq!(
            BodyControlId::ProportionWaistGirth.measurement(),
            Some(BodyMeasurementId::Waist)
        );
        assert_eq!(BodyControlId::BreastLeftSize.measurement(), None);
        let hand = BodyMeasurementId::HandCircumference.spec();
        assert_eq!(hand.ue_name, "Hand Circumference");
        assert_eq!(
            hand.control,
            Some(BodyControlId::MeasurementHandCircumference)
        );

        let read_only: Vec<&str> = BODY_MEASUREMENT_SPECS
            .iter()
            .filter(|spec| !spec.editable)
            .map(|spec| spec.name)
            .collect();
        assert_eq!(read_only, vec!["rise", "shoulder_height"]);
        assert!(BodyMeasurementId::Rise.control().is_none());
        assert!(BodyMeasurementId::ShoulderHeight.control().is_none());

        assert_eq!(
            BodyMeasurementRegistry::lookup_ue_name("Front Interscye Length")
                .unwrap()
                .id,
            BodyMeasurementId::FrontInterscyeLength
        );
        assert_eq!(
            BodyMeasurementRegistry::lookup("hand_circumference")
                .unwrap()
                .id,
            BodyMeasurementId::HandCircumference
        );
        assert!(BodyMeasurementRegistry::lookup_ue_name("bust span").is_none());
        assert!(BodyMeasurementRegistry::lookup("not_a_measurement").is_none());
    }

    #[test]
    fn absolute_vs_offset_measurement_conversion_round_trips() {
        let base = probe_base();
        let default = BodyControlState::default();
        let reference = default.to_measurements(&base);
        assert_eq!(reference.len(), 27);
        assert!((reference.get(BodyMeasurementId::Height).unwrap() - 175.0).abs() < 1e-4);
        assert!((reference.get(BodyMeasurementId::Chest).unwrap() - 96.0).abs() < 1e-4);
        assert!((reference.get(BodyMeasurementId::AcrossShoulder).unwrap() - 44.0).abs() < 1e-4);
        let scaled_bust = 15.643859 * 175.0 / 168.503159;
        assert!((reference.get(BodyMeasurementId::BustSpan).unwrap() - scaled_bust).abs() < 0.01);
        assert_eq!(
            BodyControlState::from_measurements(&base, &reference).unwrap(),
            default
        );

        // Edit several absolute values across old and new measurement controls.
        let mut targets = reference.clone();
        targets
            .set(
                BodyMeasurementId::Underbust,
                reference.get(BodyMeasurementId::Underbust).unwrap() + 8.0,
            )
            .unwrap();
        targets
            .set(
                BodyMeasurementId::Knee,
                reference.get(BodyMeasurementId::Knee).unwrap() + 2.5,
            )
            .unwrap();
        targets
            .set(
                BodyMeasurementId::Calf,
                reference.get(BodyMeasurementId::Calf).unwrap() + 3.0,
            )
            .unwrap();
        targets
            .set(
                BodyMeasurementId::Waist,
                reference.get(BodyMeasurementId::Waist).unwrap() + 4.0,
            )
            .unwrap();
        targets
            .set(
                BodyMeasurementId::HandCircumference,
                reference.get(BodyMeasurementId::HandCircumference).unwrap() - 1.0,
            )
            .unwrap();
        let state = BodyControlState::from_measurements(&base, &targets).unwrap();
        assert!((state.value(BodyControlId::MeasurementUnderbust) - 8.0).abs() < 1e-4);
        assert!((state.value(BodyControlId::MeasurementKnee) - 2.5).abs() < 1e-4);
        assert!((state.value(BodyControlId::CalfLeftGirth) - 3.0).abs() < 1e-4);
        assert!((state.value(BodyControlId::CalfRightGirth) - 3.0).abs() < 1e-4);
        assert!((state.value(BodyControlId::ProportionWaistGirth) - 4.0).abs() < 1e-4);
        assert!((state.value(BodyControlId::MeasurementHandCircumference) + 1.0).abs() < 1e-4);

        let after = state.to_measurements(&base);
        for spec in BODY_MEASUREMENT_SPECS {
            assert!(
                (after.get(spec.id).unwrap() - targets.get(spec.id).unwrap()).abs() < 1e-3,
                "{}: {} vs {}",
                spec.name,
                after.get(spec.id).unwrap(),
                targets.get(spec.id).unwrap()
            );
        }
        let evaluation = evaluate_body_controls(&base, &state).unwrap();
        assert!(evaluation.moved_vertices > 0 && evaluation.max_displacement_m > 0.005);
        assert!((evaluation.measurements.waist_cm - 84.0).abs() < 1e-3);
        assert_eq!(
            BodyControlState::from_measurements(&base, &after).unwrap(),
            state
        );
        let json = serde_json::to_string(&state).unwrap();
        let back: BodyControlState = serde_json::from_str(&json).unwrap();
        assert_eq!(back, state);
        let values_json = serde_json::to_string(&targets).unwrap();
        let values_back: BodyMeasurementValues = serde_json::from_str(&values_json).unwrap();
        assert_eq!(values_back, targets);
        assert!(values_json.contains("\"bust_span\""));
    }

    #[test]
    fn absolute_measurement_conversion_rejects_read_only_missing_and_bad_values() {
        let base = probe_base();
        let reference = BodyControlState::default().to_measurements(&base);

        let mut read_only = reference.clone();
        read_only
            .set(
                BodyMeasurementId::Rise,
                reference.get(BodyMeasurementId::Rise).unwrap() + 1.0,
            )
            .unwrap();
        assert!(matches!(
            BodyControlState::from_measurements(&base, &read_only),
            Err(BodyControlError::ReadOnlyMeasurement {
                measurement: "rise"
            })
        ));
        let mut read_only = reference.clone();
        read_only
            .set(
                BodyMeasurementId::ShoulderHeight,
                reference.get(BodyMeasurementId::ShoulderHeight).unwrap() + 1.0,
            )
            .unwrap();
        assert!(matches!(
            BodyControlState::from_measurements(&base, &read_only),
            Err(BodyControlError::ReadOnlyMeasurement {
                measurement: "shoulder_height"
            })
        ));

        let mut out_of_range = reference.clone();
        out_of_range
            .set(
                BodyMeasurementId::BustSpan,
                reference.get(BodyMeasurementId::BustSpan).unwrap() + 100.0,
            )
            .unwrap();
        assert!(matches!(
            BodyControlState::from_measurements(&base, &out_of_range),
            Err(BodyControlError::OutOfRange {
                control: "measurements.bust_span",
                ..
            })
        ));
        let mut nonfinite = reference.clone();
        assert!(matches!(
            nonfinite.set(BodyMeasurementId::Height, f32::NAN),
            Err(BodyControlError::NonFiniteMeasurement {
                measurement: "height"
            })
        ));
        let partial: BodyMeasurementValues = serde_json::from_str("{\"height\": 175.0}").unwrap();
        assert!(matches!(
            BodyControlState::from_measurements(&base, &partial),
            Err(BodyControlError::MissingMeasurement(_))
        ));
        let bad_json = serde_json::from_str::<BodyMeasurementValues>("{\"not_a_measurement\": 1}");
        assert!(bad_json.is_err());
    }

    #[test]
    fn new_measurement_controls_change_the_expected_region() {
        let base = probe_base();
        let measurements: Vec<BodyControlId> =
            BodyControlRegistry::in_group(BodyControlGroup::Measurements)
                .map(|spec| spec.id)
                .collect();
        assert_eq!(measurements.len(), 13);
        for id in measurements {
            let mut state = BodyControlState::default();
            state.set(id, id.spec().max).unwrap();
            let evaluation = evaluate_body_controls(&base, &state).unwrap();
            assert!(
                evaluation.moved_vertices > 0 && evaluation.max_displacement_m > 1e-4,
                "{} produced no geometry",
                id.name()
            );
        }

        // Bust span separates the mound centres, not the sternum.
        let mut state = BodyControlState::default();
        state.set(BodyControlId::MeasurementBustSpan, 10.8).unwrap();
        let evaluation = evaluate_body_controls(&base, &state).unwrap();
        for (i, &p) in base.rest_vertices.iter().enumerate() {
            if p.x.abs() < 0.004 {
                assert!((evaluation.vertices[i] - p).length() < 1e-6);
            }
        }

        // Upper-arm length moves the elbow/hand along the arm axis; the
        // shoulder root stays essentially in place.
        let mut state = BodyControlState::default();
        state
            .set(BodyControlId::MeasurementUpperArmLength, 5.0)
            .unwrap();
        let evaluation = evaluate_body_controls(&base, &state).unwrap();
        assert!(evaluation.max_displacement_m > 0.04);
        let root = base
            .rest_vertices
            .iter()
            .enumerate()
            .filter(|(_, p)| p.x.abs() < 0.235 && p.y > 1.3)
            .all(|(i, p)| (evaluation.vertices[i] - *p).length() < 1e-5);
        assert!(root, "upper-arm length must not move the torso root");
    }
    #[test]
    fn city_crowds_shape_ladder_match_and_control_presets_reproduce_it() {
        use std::collections::BTreeMap;

        let base = probe_base();
        let ladder: serde_json::Value = serde_json::from_str(include_str!(
            "../../../docs/persona/city-crowd-body-shape-ladder.json"
        ))
        .unwrap();
        assert_eq!(ladder["schema"], "city-crowd-body-shape-ladder/1");
        assert_eq!(CITY_CROWDS_SHAPE_PRESETS.len(), 6);

        let lookup = [
            ("male_under", "Male", "UnderWeight"),
            ("male_normal", "Male", "NormalWeight"),
            ("male_over", "Male", "OverWeight"),
            ("female_under", "Female", "UnderWeight"),
            ("female_normal", "Female", "NormalWeight"),
            ("female_over", "Female", "OverWeight"),
        ];

        let mut measured: BTreeMap<&str, BodyMeasurements> = BTreeMap::new();
        let mut worst_abs_cm = 0.0f32;
        let mut worst_ratio = 0.0f32;

        for (preset, (key, sex, tier)) in CITY_CROWDS_SHAPE_PRESETS.iter().zip(lookup) {
            assert_eq!(preset.key, key);
            let entry = &ladder["tiers"][format!("{sex}/{tier}")];
            assert_eq!(entry["sex"], sex);
            assert_eq!(entry["tier"], tier);
            // The six Crowds `_body` meshes are hand-only; they are not a
            // full-body silhouette ladder.
            assert_eq!(entry["body_mesh"]["full_body_silhouette"], false);
            assert!(
                entry["body_mesh"]["hand_or_wrist_dominant_vertices"]
                    .as_u64()
                    .unwrap()
                    > 10_000
            );

            // Constants must stay in sync with the local ladder evidence file.
            assert!(
                (preset.height_cm - entry["estimated_stature_cm"].as_f64().unwrap() as f32).abs()
                    < 0.02
            );
            assert!(
                (preset.chest_perimeter_cm
                    - entry["slices"]["chest"]["perimeter_m"].as_f64().unwrap() as f32 * 100.0)
                    .abs()
                    < 0.02
            );
            assert!(
                (preset.waist_perimeter_cm
                    - entry["slices"]["waist"]["perimeter_m"].as_f64().unwrap() as f32 * 100.0)
                    .abs()
                    < 0.02
            );
            assert!(
                (preset.hip_perimeter_cm
                    - entry["slices"]["hip"]["perimeter_m"].as_f64().unwrap() as f32 * 100.0)
                    .abs()
                    < 0.02
            );
            assert!(
                (preset.shoulder_joint_span_cm
                    - entry["landmarks_m"]["shoulder_joint_span"]
                        .as_f64()
                        .unwrap() as f32
                        * 100.0)
                    .abs()
                    < 0.02
            );

            let state = preset.control_state(&base).unwrap();
            assert_eq!(state.validate(), Ok(()));
            let evaluation = evaluate_body_controls(&base, &state).unwrap();
            assert!(evaluation.moved_vertices > 0);
            let m = evaluation.measurements;

            for (name, got, expected) in [
                ("height", m.height_cm, preset.height_cm),
                ("chest", m.chest_cm, preset.chest_perimeter_cm),
                ("waist", m.waist_cm, preset.waist_perimeter_cm),
                ("hip", m.hips_cm, preset.hip_perimeter_cm),
                (
                    "shoulder",
                    m.shoulder_width_cm,
                    preset.shoulder_joint_span_cm,
                ),
            ] {
                let error = (got - expected).abs();
                worst_abs_cm = worst_abs_cm.max(error);
                assert!(
                    error < 0.05,
                    "{key} {name}: got {got} expected {expected} (error {error})"
                );
            }

            // Silhouette proportion comparison (waist-to-hip and chest-to-hip).
            for (a, b) in [
                (
                    m.waist_cm / m.hips_cm,
                    preset.waist_perimeter_cm / preset.hip_perimeter_cm,
                ),
                (
                    m.chest_cm / m.hips_cm,
                    preset.chest_perimeter_cm / preset.hip_perimeter_cm,
                ),
            ] {
                let error = (a - b).abs();
                worst_ratio = worst_ratio.max(error);
                assert!(error < 0.005, "{key}: ratio error {error} ({a} vs {b})");
            }
            // Distinct geometry: each preset moves vertices from the base.
            measured.insert(key, m);
        }
        assert!(worst_abs_cm < 0.05, "worst abs error {worst_abs_cm}");
        assert!(worst_ratio < 0.005, "worst ratio error {worst_ratio}");

        // Weight ordering: under < normal < over in chest, waist and hips for
        // each sex label.
        for (under, normal, over) in [
            ("male_under", "male_normal", "male_over"),
            ("female_under", "female_normal", "female_over"),
        ] {
            for (field, less, mid, more) in [
                (
                    "chest",
                    measured[under].chest_cm,
                    measured[normal].chest_cm,
                    measured[over].chest_cm,
                ),
                (
                    "waist",
                    measured[under].waist_cm,
                    measured[normal].waist_cm,
                    measured[over].waist_cm,
                ),
                (
                    "hips",
                    measured[under].hips_cm,
                    measured[normal].hips_cm,
                    measured[over].hips_cm,
                ),
            ] {
                assert!(
                    less < mid && mid < more,
                    "{under}/{normal}/{over} {field}: {less} {mid} {more}"
                );
            }
        }
        // All six are distinct as body measurements.
        let keys: Vec<&str> = measured.keys().copied().collect();
        for a in 0..keys.len() {
            for b in (a + 1)..keys.len() {
                let ma = &measured[keys[a]];
                let mb = &measured[keys[b]];
                let max_diff = [
                    (ma.height_cm - mb.height_cm).abs(),
                    (ma.chest_cm - mb.chest_cm).abs(),
                    (ma.waist_cm - mb.waist_cm).abs(),
                    (ma.hips_cm - mb.hips_cm).abs(),
                ]
                .into_iter()
                .fold(0.0f32, f32::max);
                assert!(
                    max_diff > 5.0,
                    "{} and {} are not distinct ({max_diff})",
                    keys[a],
                    keys[b]
                );
            }
        }
    }
}
