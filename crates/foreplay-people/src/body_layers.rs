// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! What a body is made of, one part at a time: single muscles (left and right
//! apart), muscle tone, pads of fat and bones.
//!
//! [`BodyShape`](crate::BodyShape) asks for a measurement and lets everything
//! under it share the work. [`BodyLayers`] is the other way round: it grows
//! one muscle, thickens one pad or lengthens one bone, and the measurements
//! follow. Layers go on after the sliders: bones first, then fat; muscles are
//! grown by Persona (`foreplay_persona::people_bridge`), which knows where
//! each one lies.

use crate::basis::Basis;
use crate::body_shape::{BodyArea, BodyShape, b_normal, dot, ease, limb_joints, mound, normals, plateau, scale_of, sub};
use crate::muscles::VoluntaryFlex;
use crate::person::PersonRecipe;
use std::sync::OnceLock;

/// How many muscle groups there are.
pub const MUSCLES: usize = 17;
/// How many fat pads there are.
pub const FAT_PADS: usize = 13;
/// How many bone controls there are.
pub const BONES: usize = 15;
/// How many soft-tissue biomechanical regions there are.
pub const SOFT_TISSUE_REGIONS: usize = 8;

macro_rules! parts {
    ($(#[$doc:meta])* $name:ident, $count:ident, $($(#[$d:meta])* $v:ident = $text:literal),+ $(,)?) => {
        $(#[$doc])*
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
        #[repr(usize)]
        pub enum $name { $($(#[$d])* $v),+ }

        impl $name {
            /// All of them, in slider order.
            pub const ALL: [$name; $count] = [$($name::$v),+];

            /// Name for menus and files.
            #[must_use]
            pub fn name(self) -> &'static str {
                [$($text),+][self as usize]
            }

            /// The one with this name.
            #[must_use]
            pub fn from_name(name: &str) -> Option<Self> {
                Self::ALL.into_iter().find(|p| p.name() == name)
            }
        }
    };
}

parts! {
    /// A muscle group that can grow or flex by itself.
    Muscle, MUSCLES,
    /// Chest.
    Pecs = "pecs",
    /// Shoulder caps.
    Delts = "delts",
    /// Neck to shoulder and between the shoulder blades.
    Traps = "traps",
    /// Shoulder blade muscles.
    RearShoulder = "rear_shoulder",
    /// The wings of the back.
    Lats = "lats",
    /// Columns along the spine.
    LowerBack = "lower_back",
    /// The six-pack.
    Abs = "abs",
    /// Sides of the waist.
    Obliques = "obliques",
    /// Fingers on the ribs.
    Serratus = "serratus",
    /// Buttocks.
    Glutes = "glutes",
    /// Front of the upper arm.
    Biceps = "biceps",
    /// Back of the upper arm.
    Triceps = "triceps",
    /// Forearm.
    Forearms = "forearm_muscles",
    /// Front of the thigh.
    Quads = "quads",
    /// Inside of the thigh.
    Adductors = "adductors",
    /// Back of the thigh.
    Hamstrings = "hamstrings",
    /// Calf and shin.
    Calves = "calf_muscles",
}

parts! {
    /// A pad of fat under the skin.
    FatPad, FAT_PADS,
    /// Under the chin.
    Chin = "chin_fat",
    /// Back and underside of the upper arm.
    UpperArm = "upper_arm_fat",
    /// Over the chest muscle and into the armpit.
    Chest = "chest_fat",
    /// Upper back, under the shoulder blades.
    Back = "back_fat",
    /// Sides of the waist, over the hip bone.
    Flanks = "flank_fat",
    /// Belly above the navel.
    UpperBelly = "upper_belly_fat",
    /// Belly under the navel.
    LowerBelly = "lower_belly_fat",
    /// Outer hip, over the top of the thigh bone.
    Hips = "hip_fat",
    /// Buttocks.
    Buttocks = "buttock_fat",
    /// Inside of the thigh.
    InnerThigh = "inner_thigh_fat",
    /// Outside of the thigh.
    OuterThigh = "outer_thigh_fat",
    /// Around the knee.
    Knee = "knee_fat",
    /// Calf.
    Calf = "calf_fat",
}

parts! {
    /// A bone, or a set of them, that can be longer, wider or thicker.
    Bone, BONES,
    /// Collarbones: the width of the shoulders.
    Collarbones = "collarbones",
    /// Depth of the ribcage, front to back.
    RibcageDepth = "ribcage_depth",
    /// Width of the ribcage.
    RibcageWidth = "ribcage_width",
    /// Width of the pelvis; the legs move with it.
    Pelvis = "pelvis",
    /// Length of the neck.
    NeckLength = "neck_length",
    /// Upper arm, at the same whole arm (the forearm gives way).
    UpperArm = "upper_arm_bone",
    /// Thigh bone, at the same whole leg (the shin gives way).
    Thigh = "thigh_bone",
    /// Size of the hands.
    Hands = "hands",
    /// Size of the feet.
    Feet = "feet",
    /// Thickness of the elbow.
    Elbows = "elbows",
    /// Thickness of the wrist.
    Wrists = "wrists",
    /// Thickness of the knee.
    Knees = "knees",
    /// Thickness of the ankle.
    Ankles = "ankles",
    /// Collarbones and shoulder joints higher or lower.
    ShoulderHeight = "shoulder_height",
    /// How far forward the hips are carried under the ribs.
    PelvisForward = "pelvis_forward",
}

parts! {
    /// Soft-tissue region for regional jiggle, flesh, and firmness controls.
    SoftTissueRegion, SOFT_TISSUE_REGIONS,
    /// Chest / pectoral region.
    Chest = "chest",
    /// Upper and lower abdomen.
    Belly = "belly",
    /// Sides of the waist and lower back.
    Flanks = "flanks",
    /// Buttocks and outer hips.
    Glutes = "glutes",
    /// Front, back, and inner thighs.
    Thighs = "thighs",
    /// Biceps, triceps, and deltoid cap.
    UpperArms = "upper_arms",
    /// Lower leg calf complex.
    Calves = "calves",
    /// Lower face and cheek/submental soft tissue.
    Cheeks = "cheeks",
}

/// Regional soft-tissue mechanical multipliers (1.0 = neutral relaxed baseline).
///
/// Designed to feed directly into `Jiggle` / `Flesh` solvers once regional
/// overrides are wired.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SoftTissueRegionControl {
    /// Restoring shear stiffness multiplier (higher = tighter, faster rebound).
    pub stiffness: f32,
    /// Damping ratio multiplier (higher = settles faster, less wobble).
    pub damping: f32,
    /// Passive gravity hang / sag multiplier (higher = heavier droop).
    pub hang: f32,
    /// Surface firmness multiplier (higher = resists indentation).
    pub firmness: f32,
}

impl SoftTissueRegionControl {
    /// Neutral baseline multiplier (all 1.0).
    pub const NEUTRAL: Self = Self {
        stiffness: 1.0,
        damping: 1.0,
        hang: 1.0,
        firmness: 1.0,
    };
}

impl Default for SoftTissueRegionControl {
    fn default() -> Self {
        Self::NEUTRAL
    }
}

/// Per-region soft-tissue biomechanics computed from [`BodyLayers`],
/// [`VoluntaryFlex`], and `body_fat`, with optional per-region user overrides.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SoftTissueProfile {
    base: [SoftTissueRegionControl; SOFT_TISSUE_REGIONS],
    overrides: [Option<SoftTissueRegionControl>; SOFT_TISSUE_REGIONS],
}

impl SoftTissueProfile {
    /// Computes biomechanics deterministically from body layers, voluntary flex,
    /// and whole-body fat fraction.
    ///
    /// Higher regional muscle size, voluntary flex, vascular pump, or tone
    /// increases `stiffness`, `damping`, and `firmness` and reduces passive
    /// `hang`. Higher regional fat thickness increases mass/compliance and
    /// gravity `hang` while softening `stiffness` and `firmness`.
    #[must_use]
    pub fn compute(layers: &BodyLayers, flex: &VoluntaryFlex, body_fat: f32) -> Self {
        let mut p = Self {
            base: [SoftTissueRegionControl::NEUTRAL; SOFT_TISSUE_REGIONS],
            overrides: [None; SOFT_TISSUE_REGIONS],
        };
        p.recompute(layers, flex, body_fat);
        p
    }

    /// Recomputes the physics-derived base controls while keeping user overrides.
    pub fn recompute(&mut self, layers: &BodyLayers, flex: &VoluntaryFlex, body_fat: f32) {
        let brawn = held(layers.brawn, -1.2, 1.5);
        let flesh = held(layers.flesh, -1.2, 1.5);
        let tone_eff = held(layers.tone, 0.0, 3.0) - 1.0;
        let bf_eff = held(body_fat, 0.04, 0.50) - 0.22;
        let pump = held(flex.pump, 0.0, 1.0);
        for r in SoftTissueRegion::ALL {
            let (muscles, pads, fat_scale): (&[Muscle], &[FatPad], f32) = match r {
                SoftTissueRegion::Chest => (&[Muscle::Pecs, Muscle::Serratus], &[FatPad::Chest], 1.0),
                SoftTissueRegion::Belly => (
                    &[Muscle::Abs],
                    &[FatPad::UpperBelly, FatPad::LowerBelly],
                    1.0,
                ),
                SoftTissueRegion::Flanks => (
                    &[Muscle::Obliques, Muscle::LowerBack],
                    &[FatPad::Flanks, FatPad::Back],
                    1.0,
                ),
                SoftTissueRegion::Glutes => {
                    (&[Muscle::Glutes], &[FatPad::Buttocks, FatPad::Hips], 1.0)
                }
                SoftTissueRegion::Thighs => (
                    &[Muscle::Quads, Muscle::Hamstrings, Muscle::Adductors],
                    &[FatPad::InnerThigh, FatPad::OuterThigh],
                    1.0,
                ),
                SoftTissueRegion::UpperArms => (
                    &[Muscle::Biceps, Muscle::Triceps, Muscle::Delts],
                    &[FatPad::UpperArm],
                    1.0,
                ),
                SoftTissueRegion::Calves => (&[Muscle::Calves], &[FatPad::Calf], 1.0),
                SoftTissueRegion::Cheeks => (&[], &[FatPad::Chin], 0.65),
            };
            let muscle_size = if muscles.is_empty() {
                0.25 * brawn
            } else {
                let sum: f32 = muscles
                    .iter()
                    .map(|&m| {
                        let [l, r] = layers.muscle(m);
                        0.5 * (l + r)
                    })
                    .sum();
                sum / muscles.len() as f32 + 0.65 * brawn
            };
            let flex_act = if muscles.is_empty() {
                0.0
            } else {
                let sum: f32 = muscles
                    .iter()
                    .map(|&m| 0.5 * (flex.flex_side(m, 0) + flex.flex_side(m, 1)))
                    .sum();
                sum / muscles.len() as f32
            };
            let fat_cm = if pads.is_empty() {
                0.0
            } else {
                let sum: f32 = pads.iter().map(|&p| layers.fat(p)).sum();
                sum / pads.len() as f32
            } + 2.5 * flesh
                + 10.0 * bf_eff;
            let muscle_load =
                (0.35 * muscle_size + 1.25 * flex_act + 0.22 * pump + 0.30 * tone_eff)
                    .clamp(-1.0, 4.0);
            let fat_load = (fat_scale * fat_cm / 4.0).clamp(-1.0, 3.5);
            self.base[r as usize] = SoftTissueRegionControl {
                stiffness: (0.55 * muscle_load - 0.24 * fat_load).exp().clamp(0.20, 6.0),
                damping: (0.28 * muscle_load + 0.08 * fat_load).exp().clamp(0.35, 3.0),
                hang: (-0.42 * muscle_load + 0.38 * fat_load).exp().clamp(0.15, 4.5),
                firmness: (0.45 * muscle_load - 0.26 * fat_load).exp().clamp(0.20, 4.0),
            };
        }
    }

    /// Resolved control for `region` (user override when set, else computed base).
    #[must_use]
    pub fn region(&self, region: SoftTissueRegion) -> SoftTissueRegionControl {
        self.overrides[region as usize].unwrap_or(self.base[region as usize])
    }

    /// Physics-computed baseline control for `region`, ignoring overrides.
    #[must_use]
    pub fn base_region(&self, region: SoftTissueRegion) -> SoftTissueRegionControl {
        self.base[region as usize]
    }

    /// Sets or clears a user override for `region`.
    pub fn set_override(
        &mut self,
        region: SoftTissueRegion,
        control: Option<SoftTissueRegionControl>,
    ) {
        self.overrides[region as usize] = control.map(|c| SoftTissueRegionControl {
            stiffness: held(c.stiffness, 0.05, 10.0),
            damping: held(c.damping, 0.05, 10.0),
            hang: held(c.hang, 0.0, 10.0),
            firmness: held(c.firmness, 0.05, 10.0),
        });
    }

    /// Returns the active user override for `region`, if any.
    #[must_use]
    pub fn override_for(&self, region: SoftTissueRegion) -> Option<SoftTissueRegionControl> {
        self.overrides[region as usize]
    }

    /// Resolved controls for all regions, indexed by [`SoftTissueRegion`].
    #[must_use]
    pub fn all(&self) -> [SoftTissueRegionControl; SOFT_TISSUE_REGIONS] {
        SoftTissueRegion::ALL.map(|r| self.region(r))
    }
}

/// Ten anatomically grounded adult body archetypes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BodyArchetype {
    AverageNatural,
    AthleticSprinter,
    Powerlifter,
    Swimmer,
    Dancer,
    PlusCurvy,
    LeanEndurance,
    BroadShouldered,
    PearSilhouette,
    SeniorNatural,
}

impl BodyArchetype {
    /// All ten archetypes.
    pub const ALL: [Self; 10] = [
        Self::AverageNatural,
        Self::AthleticSprinter,
        Self::Powerlifter,
        Self::Swimmer,
        Self::Dancer,
        Self::PlusCurvy,
        Self::LeanEndurance,
        Self::BroadShouldered,
        Self::PearSilhouette,
        Self::SeniorNatural,
    ];

    /// Display / serialization name.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::AverageNatural => "average_natural",
            Self::AthleticSprinter => "athletic_sprinter",
            Self::Powerlifter => "powerlifter",
            Self::Swimmer => "swimmer",
            Self::Dancer => "dancer",
            Self::PlusCurvy => "plus_curvy",
            Self::LeanEndurance => "lean_endurance",
            Self::BroadShouldered => "broad_shouldered",
            Self::PearSilhouette => "pear_silhouette",
            Self::SeniorNatural => "senior_natural",
        }
    }

    /// Anatomically grounded [`BodyLayers`] (bones + bilateral muscles + fat
    /// pads + tone/brawn/flesh) for this archetype.
    #[must_use]
    pub fn layers(self) -> BodyLayers {
        use Bone as B;
        use FatPad as F;
        use Muscle as M;
        let mut l = BodyLayers::NONE;
        match self {
            Self::AverageNatural => {
                l.tone = 1.0;
            }
            Self::AthleticSprinter => {
                l.tone = 1.65;
                l.brawn = 0.45;
                l.flesh = -0.15;
                for (m, v) in [
                    (M::Quads, 1.6),
                    (M::Hamstrings, 1.5),
                    (M::Glutes, 1.5),
                    (M::Calves, 1.3),
                    (M::Abs, 1.1),
                    (M::Obliques, 0.7),
                    (M::Delts, 0.9),
                    (M::Biceps, 0.8),
                    (M::Triceps, 0.8),
                    (M::Pecs, 0.7),
                    (M::Lats, 0.7),
                ] {
                    l.set_muscle(m, v);
                }
                for (p, cm) in [(F::Flanks, -0.5), (F::LowerBelly, -0.5), (F::UpperBelly, -0.4)] {
                    l.set_fat(p, cm);
                }
                l.set_bone(B::Collarbones, 0.7);
                l.set_bone(B::Pelvis, -0.3);
            }
            Self::Powerlifter => {
                l.tone = 1.25;
                l.brawn = 0.85;
                l.flesh = 0.20;
                for (m, v) in [
                    (M::Quads, 2.3),
                    (M::Hamstrings, 1.9),
                    (M::Adductors, 1.7),
                    (M::Glutes, 2.2),
                    (M::LowerBack, 2.0),
                    (M::Traps, 2.2),
                    (M::Lats, 1.9),
                    (M::Pecs, 2.0),
                    (M::Delts, 1.7),
                    (M::RearShoulder, 1.4),
                    (M::Biceps, 1.4),
                    (M::Triceps, 1.6),
                    (M::Forearms, 1.6),
                    (M::Abs, 1.1),
                    (M::Obliques, 1.3),
                    (M::Calves, 1.4),
                ] {
                    l.set_muscle(m, v);
                }
                for (p, cm) in [
                    (F::UpperBelly, 0.5),
                    (F::LowerBelly, 0.6),
                    (F::Flanks, 0.5),
                    (F::Buttocks, 0.4),
                ] {
                    l.set_fat(p, cm);
                }
                for (b, sd) in [
                    (B::Collarbones, 1.3),
                    (B::RibcageWidth, 1.4),
                    (B::RibcageDepth, 1.2),
                    (B::Pelvis, 0.5),
                    (B::Elbows, 1.1),
                    (B::Wrists, 1.1),
                    (B::Knees, 1.1),
                    (B::Ankles, 1.0),
                ] {
                    l.set_bone(b, sd);
                }
            }
            Self::Swimmer => {
                l.tone = 1.45;
                l.brawn = 0.40;
                l.flesh = -0.10;
                for (m, v) in [
                    (M::Lats, 1.8),
                    (M::Delts, 1.3),
                    (M::Pecs, 1.0),
                    (M::Triceps, 1.1),
                    (M::Abs, 1.2),
                    (M::Serratus, 1.2),
                    (M::Obliques, 0.8),
                    (M::Quads, 0.7),
                    (M::Calves, 0.6),
                ] {
                    l.set_muscle(m, v);
                }
                for (p, cm) in [(F::Flanks, -0.4), (F::LowerBelly, -0.4)] {
                    l.set_fat(p, cm);
                }
                for (b, sd) in [
                    (B::Collarbones, 1.8),
                    (B::RibcageWidth, 1.0),
                    (B::Pelvis, -0.5),
                    (B::Hands, 0.9),
                    (B::Feet, 0.9),
                ] {
                    l.set_bone(b, sd);
                }
            }
            Self::Dancer => {
                l.tone = 1.55;
                l.brawn = 0.12;
                l.flesh = -0.15;
                for (m, v) in [
                    (M::Calves, 1.1),
                    (M::Quads, 0.7),
                    (M::Hamstrings, 0.8),
                    (M::Glutes, 0.8),
                    (M::Abs, 0.9),
                    (M::LowerBack, 0.5),
                ] {
                    l.set_muscle(m, v);
                }
                for (p, cm) in [(F::Flanks, -0.25), (F::LowerBelly, -0.25), (F::UpperBelly, -0.2)] {
                    l.set_fat(p, cm);
                }
                for (b, sd) in [
                    (B::NeckLength, 1.0),
                    (B::ShoulderHeight, -0.3),
                    (B::Pelvis, -0.2),
                ] {
                    l.set_bone(b, sd);
                }
            }
            Self::PlusCurvy => {
                l.tone = 0.60;
                l.brawn = -0.10;
                l.flesh = 0.45;
                for (p, cm) in [
                    (F::Chin, 0.8),
                    (F::UpperArm, 1.0),
                    (F::Chest, 1.3),
                    (F::Back, 0.8),
                    (F::Flanks, 1.1),
                    (F::UpperBelly, 0.8),
                    (F::LowerBelly, 1.2),
                    (F::Hips, 1.6),
                    (F::Buttocks, 1.8),
                    (F::InnerThigh, 1.1),
                    (F::OuterThigh, 1.3),
                    (F::Calf, 0.5),
                ] {
                    l.set_fat(p, cm);
                }
                l.set_bone(B::Pelvis, 0.8);
                l.set_bone(B::RibcageDepth, 0.4);
            }
            Self::LeanEndurance => {
                l.tone = 1.50;
                l.brawn = -0.15;
                l.flesh = -0.25;
                for (m, v) in [
                    (M::Calves, 0.8),
                    (M::Quads, 0.4),
                    (M::Hamstrings, 0.6),
                    (M::Abs, 0.6),
                ] {
                    l.set_muscle(m, v);
                }
                for (p, cm) in [
                    (F::Chest, -0.2),
                    (F::Flanks, -0.3),
                    (F::UpperBelly, -0.3),
                    (F::LowerBelly, -0.3),
                    (F::Hips, -0.2),
                    (F::Buttocks, -0.2),
                ] {
                    l.set_fat(p, cm);
                }
                for (b, sd) in [
                    (B::Collarbones, -0.3),
                    (B::RibcageWidth, -0.5),
                    (B::RibcageDepth, -0.4),
                ] {
                    l.set_bone(b, sd);
                }
            }
            Self::BroadShouldered => {
                l.tone = 1.25;
                l.brawn = 0.55;
                l.flesh = 0.05;
                for (m, v) in [
                    (M::Delts, 1.7),
                    (M::Traps, 1.3),
                    (M::Lats, 1.6),
                    (M::Pecs, 1.4),
                    (M::RearShoulder, 1.3),
                    (M::Triceps, 1.0),
                    (M::Biceps, 0.9),
                ] {
                    l.set_muscle(m, v);
                }
                l.set_fat(F::UpperArm, -0.2);
                for (b, sd) in [
                    (B::Collarbones, 2.4),
                    (B::RibcageWidth, 1.4),
                    (B::ShoulderHeight, 0.6),
                    (B::Pelvis, -0.4),
                ] {
                    l.set_bone(b, sd);
                }
            }
            Self::PearSilhouette => {
                l.tone = 0.85;
                l.brawn = -0.10;
                l.flesh = 0.10;
                for (p, cm) in [
                    (F::Chest, -0.2),
                    (F::UpperArm, 0.1),
                    (F::Flanks, 0.2),
                    (F::LowerBelly, 0.3),
                    (F::Hips, 1.4),
                    (F::Buttocks, 1.3),
                    (F::InnerThigh, 0.8),
                    (F::OuterThigh, 1.1),
                    (F::Calf, 0.5),
                ] {
                    l.set_fat(p, cm);
                }
                for (b, sd) in [
                    (B::Collarbones, -0.9),
                    (B::RibcageWidth, -0.7),
                    (B::Pelvis, 1.0),
                ] {
                    l.set_bone(b, sd);
                }
            }
            Self::SeniorNatural => {
                l.tone = 0.45;
                l.brawn = -0.45;
                l.flesh = 0.15;
                for (m, v) in [
                    (M::Quads, -0.6),
                    (M::Glutes, -0.6),
                    (M::Biceps, -0.5),
                    (M::Triceps, -0.5),
                    (M::Delts, -0.4),
                    (M::Calves, -0.4),
                    (M::Pecs, -0.3),
                ] {
                    l.set_muscle(m, v);
                }
                for (p, cm) in [
                    (F::Chin, 0.8),
                    (F::UpperArm, 0.9),
                    (F::Flanks, 1.2),
                    (F::UpperBelly, 1.1),
                    (F::LowerBelly, 1.9),
                    (F::Buttocks, -0.6),
                ] {
                    l.set_fat(p, cm);
                }
                for (b, sd) in [
                    (B::ShoulderHeight, -0.8),
                    (B::PelvisForward, -0.5),
                    (B::RibcageDepth, 0.6),
                ] {
                    l.set_bone(b, sd);
                }
            }
        }
        l
    }

    /// Applies this archetype onto `base`, preserving `base.height_m`, `seed`,
    /// `sex`, and facial/skin identity settings.
    #[must_use]
    pub fn apply_to_recipe(&self, base: PersonRecipe) -> PersonRecipe {
        use BodyArea as A;
        let (bmi, body_fat, muscle, shape): (f32, f32, f32, &[(A, f32)]) = match *self {
            Self::AverageNatural => (23.2, 0.22, 1.00, &[]),
            Self::AthleticSprinter => (
                23.6,
                0.12,
                1.28,
                &[
                    (A::ShoulderWidth, 0.6),
                    (A::Waist, -0.7),
                    (A::Belly, -0.8),
                    (A::Chest, 0.6),
                    (A::Thighs, 0.9),
                    (A::Buttocks, 0.8),
                    (A::Calves, 0.6),
                    (A::UpperArms, 0.5),
                ],
            ),
            Self::Powerlifter => (
                29.2,
                0.19,
                1.55,
                &[
                    (A::ShoulderWidth, 1.5),
                    (A::Ribcage, 1.0),
                    (A::Back, 1.3),
                    (A::Chest, 1.4),
                    (A::Waist, 0.4),
                    (A::Hips, 0.5),
                    (A::Buttocks, 1.0),
                    (A::Thighs, 1.4),
                    (A::Calves, 0.8),
                    (A::UpperArms, 1.4),
                    (A::Forearms, 1.2),
                ],
            ),
            Self::Swimmer => (
                23.4,
                0.13,
                1.25,
                &[
                    (A::ShoulderWidth, 1.7),
                    (A::Back, 1.5),
                    (A::Ribcage, 0.9),
                    (A::Chest, 0.9),
                    (A::Waist, -0.8),
                    (A::Hips, -0.5),
                    (A::UpperArms, 0.6),
                ],
            ),
            Self::Dancer => (
                20.6,
                0.15,
                1.08,
                &[
                    (A::ShoulderWidth, -0.3),
                    (A::Waist, -0.6),
                    (A::Belly, -0.5),
                    (A::Hips, -0.1),
                    (A::Thighs, -0.2),
                    (A::Calves, 0.4),
                    (A::UpperArms, -0.3),
                ],
            ),
            Self::PlusCurvy => (
                29.5,
                0.36,
                0.96,
                &[
                    (A::Chest, 0.7),
                    (A::Waist, 0.4),
                    (A::Belly, 0.6),
                    (A::Hips, 1.1),
                    (A::Buttocks, 1.1),
                    (A::Thighs, 0.9),
                    (A::UpperArms, 0.6),
                    (A::Calves, 0.4),
                ],
            ),
            Self::LeanEndurance => (
                20.2,
                0.10,
                0.98,
                &[
                    (A::ShoulderWidth, -0.5),
                    (A::Ribcage, -0.4),
                    (A::Waist, -0.5),
                    (A::Belly, -0.5),
                    (A::Hips, -0.3),
                    (A::Thighs, -0.4),
                    (A::UpperArms, -0.5),
                    (A::Calves, 0.2),
                ],
            ),
            Self::BroadShouldered => (
                26.2,
                0.17,
                1.32,
                &[
                    (A::ShoulderWidth, 2.3),
                    (A::Back, 1.3),
                    (A::Ribcage, 1.1),
                    (A::Chest, 1.2),
                    (A::Waist, -0.5),
                    (A::Hips, -0.4),
                    (A::UpperArms, 0.9),
                ],
            ),
            Self::PearSilhouette => (
                23.8,
                0.29,
                0.98,
                &[
                    (A::ShoulderWidth, -1.0),
                    (A::Ribcage, -0.6),
                    (A::Chest, -0.4),
                    (A::Waist, -0.3),
                    (A::Hips, 1.0),
                    (A::Buttocks, 0.9),
                    (A::Thighs, 0.8),
                    (A::Calves, 0.4),
                ],
            ),
            Self::SeniorNatural => (
                25.6,
                0.29,
                0.78,
                &[
                    (A::ShoulderWidth, -0.6),
                    (A::ShoulderSlope, -0.7),
                    (A::Waist, 1.2),
                    (A::Belly, 1.4),
                    (A::Buttocks, -0.6),
                    (A::Thighs, -0.5),
                    (A::UpperArms, -0.3),
                ],
            ),
        };
        PersonRecipe {
            mass_kg: Some(bmi * base.height_m * base.height_m),
            body_fat,
            muscle,
            measured: 0.0,
            sculpt: 1.0,
            body: BodyShape::of(shape),
            layers: self.layers(),
            ..base
        }
    }
}

/// One muscle, fat or bone setting per part, on top of the rest of the
/// recipe. All zero (and tone 1) changes nothing.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BodyLayers {
    muscles: [[f32; 2]; MUSCLES],
    /// Extra thickness of each fat pad, left (`[0]`, +X) then right (`[1]`, -X), cm.
    fat: [[f32; 2]; FAT_PADS],
    pub(crate) bones: [f32; BONES],
    /// How firmly muscles show through the skin at rest: 0 = smooth,
    /// 1 = natural for the body fat, 2 = carved.
    pub tone: f32,
    /// Muscle all over, apart from weight: -1 = hardly any, 1 = a
    /// bodybuilder's. The body keeps the mass asked for.
    pub brawn: f32,
    /// Flesh all over, on bones that stay: -1 = skin and bone, 1 = heavy.
    pub flesh: f32,
}

impl Default for BodyLayers {
    fn default() -> Self {
        Self::NONE
    }
}

fn held(v: f32, lo: f32, hi: f32) -> f32 {
    if v.is_finite() { v.clamp(lo, hi) } else { 0.0 }
}

impl BodyLayers {
    /// Nothing changed.
    pub const NONE: BodyLayers = BodyLayers {
        muscles: [[0.0; 2]; MUSCLES],
        fat: [[0.0; 2]; FAT_PADS],
        bones: [0.0; BONES],
        tone: 1.0,
        brawn: 0.0,
        flesh: 0.0,
    };

    /// Nothing is changed.
    #[must_use]
    pub fn is_none(&self) -> bool {
        *self == Self::NONE
    }

    /// Size of a muscle, left and right: 0 = as the body has it, 1 = clearly
    /// trained, 3 = competition size, -1 = wasted.
    #[must_use]
    pub fn muscle(&self, m: Muscle) -> [f32; 2] {
        self.muscles[m as usize]
    }

    /// Sets a muscle on both sides (-2 to 4).
    pub fn set_muscle(&mut self, m: Muscle, size: f32) {
        self.muscles[m as usize] = [held(size, -2.0, 4.0); 2];
    }

    /// Sets a muscle on one side: 0 = left, 1 = right.
    pub fn set_muscle_side(&mut self, m: Muscle, side: usize, size: f32) {
        self.muscles[m as usize][side.min(1)] = held(size, -2.0, 4.0);
    }

    /// Extra thickness of a fat pad (mean of left and right), centimetres.
    #[must_use]
    pub fn fat(&self, pad: FatPad) -> f32 {
        let [l, r] = self.fat[pad as usize];
        0.5 * (l + r)
    }

    /// Extra thickness of a fat pad on one side (`0` = left `+X`, `1` = right `-X`), centimetres.
    #[must_use]
    pub fn fat_side(&self, pad: FatPad, side: usize) -> f32 {
        self.fat[pad as usize][side.min(1)]
    }

    /// Sets a fat pad's extra thickness on both sides, centimetres (-2 to 8).
    pub fn set_fat(&mut self, pad: FatPad, cm: f32) {
        self.fat[pad as usize] = [held(cm, -2.0, 8.0); 2];
    }

    /// Sets a fat pad's extra thickness on one side (`0` = left `+X`, `1` = right `-X`), centimetres (-2 to 8).
    pub fn set_fat_side(&mut self, pad: FatPad, side: usize, cm: f32) {
        self.fat[pad as usize][side.min(1)] = held(cm, -2.0, 8.0);
    }

    /// A bone's setting, in standard deviations.
    #[must_use]
    pub fn bone(&self, b: Bone) -> f32 {
        self.bones[b as usize]
    }

    /// Sets a bone, in standard deviations (-4 to 4).
    pub fn set_bone(&mut self, b: Bone, sd: f32) {
        self.bones[b as usize] = held(sd, -4.0, 4.0);
    }

    /// Sets any part by its name (including `pad.l` / `pad.r` for bilateral fat pads),
    /// or `tone`, `brawn` or `flesh`. `false` if there is none.
    pub fn set(&mut self, name: &str, value: f32) -> bool {
        if name == "tone" {
            self.tone = held(value, 0.0, 3.0);
        } else if name == "brawn" {
            self.brawn = held(value, -1.2, 1.5);
        } else if name == "flesh" {
            self.flesh = held(value, -1.2, 1.5);
        } else if let Some(base) = name.strip_suffix(".l") {
            let Some(p) = FatPad::from_name(base) else {
                return false;
            };
            self.set_fat_side(p, 0, value);
        } else if let Some(base) = name.strip_suffix(".r") {
            let Some(p) = FatPad::from_name(base) else {
                return false;
            };
            self.set_fat_side(p, 1, value);
        } else if let Some(m) = Muscle::from_name(name) {
            self.set_muscle(m, value);
        } else if let Some(p) = FatPad::from_name(name) {
            self.set_fat(p, value);
        } else if let Some(b) = Bone::from_name(name) {
            self.set_bone(b, value);
        } else {
            return false;
        }
        true
    }

    /// These layers plus `t` times the difference `other` makes.
    #[must_use]
    pub fn plus(mut self, other: &BodyLayers, t: f32) -> Self {
        for m in Muscle::ALL {
            for s in 0..2 {
                let v = self.muscles[m as usize][s] + t * other.muscles[m as usize][s];
                self.set_muscle_side(m, s, v);
            }
        }
        for p in FatPad::ALL {
            for s in 0..2 {
                let v = self.fat[p as usize][s] + t * other.fat[p as usize][s];
                self.set_fat_side(p, s, v);
            }
        }
        for b in Bone::ALL {
            self.set_bone(b, self.bone(b) + t * other.bone(b));
        }
        self.tone = held(self.tone + t * (other.tone - 1.0), 0.0, 3.0);
        self.brawn = held(self.brawn + t * other.brawn, -1.2, 1.5);
        self.flesh = held(self.flesh + t * other.flesh, -1.2, 1.5);
        self
    }

    /// Layers for a named build: muscle sizes (both sides), then fat pads.
    pub(crate) const fn of(muscles: &[(Muscle, f32)], fat: &[(FatPad, f32)], tone: f32) -> Self {
        let mut l = Self::NONE;
        let mut i = 0;
        while i < muscles.len() {
            l.muscles[muscles[i].0 as usize] = [muscles[i].1; 2];
            i += 1;
        }
        i = 0;
        while i < fat.len() {
            l.fat[fat[i].0 as usize] = [fat[i].1; 2];
            i += 1;
        }
        l.tone = tone;
        l
    }

    /// Changes the bones, then the fat, of a body in the basis rest pose.
    /// Height stays as it was.
    pub fn apply(&self, skin: &mut [[f32; 3]], joints: &mut [[f32; 3]]) {
        if self.bones.iter().any(|&b| b != 0.0) {
            self.apply_bones(skin, joints);
        }
        if self.fat.iter().any(|&[l, r]| l != 0.0 || r != 0.0) {
            self.apply_fat(skin);
        }
    }

    fn apply_fat(&self, skin: &mut [[f32; 3]]) {
        let n = normals(skin, &Basis::builtin().triangles);
        let k = scale_of(skin);
        let half_blend = 0.025 * k;
        let pads = fat_pads();
        for ((p, n), w) in skin.iter_mut().zip(&n).zip(pads) {
            // +X is the person's left (side 0), -X is right (side 1).
            // Smoothstep across |x| < 0.025 m eliminates midline creases.
            let w_left = ease(-half_blend, half_blend, p[0]);
            let w_right = 1.0 - w_left;
            let cm: f32 = w
                .iter()
                .zip(&self.fat)
                .map(|(w, &[fl, fr])| w * (w_left * fl + w_right * fr))
                .sum();
            // Heavy pads hang: they grow down as well as out.
            let hang = 0.12 * cm.max(0.0);
            for a in 0..3 {
                p[a] += 0.01 * k * cm * n[a];
            }
            p[1] -= 0.01 * k * hang;
        }
    }

    fn apply_bones(&self, skin: &mut [[f32; 3]], joints: &mut [[f32; 3]]) {
        let b = Basis::builtin();
        let k = scale_of(skin);
        let limbs = limb_joints();
        let rest = &b.joint_rest;
        let here = joints.to_vec();
        let v = |x: Bone| self.bone(x);
        // Metres (or shares) per standard deviation. GUESS: near the spread
        // of adults of one sex.
        let collar = 0.008 * k * v(Bone::Collarbones);
        let lift = 0.007 * k * v(Bone::ShoulderHeight);
        let pelvis = 0.008 * k * v(Bone::Pelvis);
        let forward = 0.01 * k * v(Bone::PelvisForward);
        let neck = 0.009 * k * v(Bone::NeckLength);
        let (rib_w, rib_d) = (0.035 * v(Bone::RibcageWidth), 0.04 * v(Bone::RibcageDepth));
        let (elbow, knee) = (0.03 * v(Bone::UpperArm), 0.03 * v(Bone::Thigh));
        let (hand, foot) = (0.045 * v(Bone::Hands), 0.04 * v(Bone::Feet));
        let thick = [
            (Bone::Elbows, true, 1),
            (Bone::Wrists, true, 2),
            (Bone::Knees, false, 1),
            (Bone::Ankles, false, 2),
        ]
        .map(|(b, arm, at)| (0.05 * v(b), arm, at));
        let rib_z = 0.5 * (here[limbs.spine][2] + here[limbs.spine][2] + 0.06 * k);
        // `c` = place on the mean body, `p` = here, `arm`, `hand` = shares
        // of arm and hand bones.
        let moved = |c: [f32; 3], p: [f32; 3], arm: f32, hand_w: f32, is_skin: bool| {
            let mut d = [0.0_f32; 3];
            let (ax, s) = (c[0].abs(), if c[0] < 0.0 { -1.0 } else { 1.0 });
            let side = usize::from(c[0] < 0.0);
            let y = c[1];
            let shoulder = arm + (1.0 - arm) * ease(0.03, 0.17, ax) * ease(1.22, 1.40, y);
            d[0] += s * collar * shoulder;
            d[1] += lift * (arm + (1.0 - arm) * ease(0.04, 0.16, ax) * ease(1.28, 1.42, y));
            // The pelvis widens and takes the legs along.
            let legs = (1.0 - arm) * (1.0 - ease(0.93, 1.10, y));
            d[0] += s * pelvis * legs * ease(0.0, 0.07, ax);
            // Carried forward, the hips lean the thighs and the waist.
            d[2] += forward * (1.0 - arm) * ease(0.48, 0.92, y) * (1.0 - ease(0.98, 1.20, y));
            d[1] += neck * (1.0 - arm) * ease(1.44, 1.53, y) * (1.0 - ease(0.12, 0.17, ax));
            let ribs = plateau(1.06, 1.18, 1.32, 1.44, y) * (1.0 - ease(0.0, 0.7, arm));
            d[0] += p[0] * rib_w * ribs;
            d[2] += (p[2] - rib_z) * rib_d * ribs;
            // Elbow and knee slide along their limb.
            let tent = |bones: [usize; 3], share: f32| {
                let (a, m, e) = (rest[bones[0]], rest[bones[1]], rest[bones[2]]);
                let along = |a: [f32; 3], b: [f32; 3]| {
                    let x = sub(b, a);
                    dot(sub(c, a), x) / dot(x, x)
                };
                let t = along(a, m)
                    .clamp(0.0, 1.0)
                    .min(1.0 - along(m, e).clamp(0.0, 1.0));
                let axis = sub(here[bones[2]], here[bones[0]]);
                axis.map(|x| x * share * t)
            };
            if arm > 0.0 {
                let t = tent(limbs.arms[side], elbow);
                (0..3).for_each(|a| d[a] += t[a] * arm);
            }
            let leg = (1.0 - ease(0.05, 0.3, arm)) * (1.0 - ease(0.80, 0.95, y));
            if leg > 0.0 {
                let t = tent(limbs.legs[side], knee);
                (0..3).for_each(|a| d[a] += t[a] * leg);
            }
            // Hands and feet grow about their joint; feet stay on the floor.
            if hand_w > 0.0 {
                let at = here[limbs.arms[side][2]];
                (0..3).for_each(|a| d[a] += (p[a] - at[a]) * hand * hand_w);
            }
            let foot_w = 1.0 - ease(0.05, 0.12, y);
            if foot_w > 0.0 {
                let at = here[limbs.legs[side][2]];
                d[0] += (p[0] - at[0]) * foot * foot_w;
                d[2] += (p[2] - at[2]) * foot * foot_w;
            }
            // Thicker joints (skin only: the joint centre stays).
            if is_skin {
                for (grow, is_arm, at) in thick {
                    let bones = if is_arm {
                        limbs.arms[side]
                    } else {
                        limbs.legs[side]
                    };
                    let w = if is_arm { ease(0.4, 0.9, arm) } else { leg };
                    if grow == 0.0 || w == 0.0 {
                        continue;
                    }
                    let (c0, axis) = (rest[bones[at]], sub(rest[bones[at]], rest[bones[at - 1]]));
                    let len = dot(axis, axis).sqrt();
                    let q = dot(sub(c, c0), axis) / len / 0.065;
                    let r = sub(p, here[bones[at]]);
                    let real = sub(here[bones[at]], here[bones[at - 1]]);
                    let h = dot(r, real) / dot(real, real);
                    let w = w * mound(q * q) * grow;
                    (0..3).for_each(|a| d[a] += (r[a] - real[a] * h) * w);
                }
            }
            d
        };
        let old = skin.iter().fold(f32::MIN, |m, p| m.max(p[1]));
        for (i, p) in skin.iter_mut().enumerate() {
            let d = moved(b.base[i], *p, limbs.arm[i], limbs.hand[i], true);
            (0..3).for_each(|a| p[a] += d[a]);
        }
        for (i, p) in joints.iter_mut().enumerate() {
            let arm = limbs.arm_joint[i].abs();
            let hand = if arm > 0.0 { limbs.hand_joint[i] } else { 0.0 };
            let d = moved(rest[i], *p, arm, hand, false);
            (0..3).for_each(|a| p[a] += d[a]);
        }
        // A longer neck must not make a taller person.
        let new = skin.iter().fold(f32::MIN, |m, p| m.max(p[1]));
        let s = old / new.max(1e-3);
        for p in skin.iter_mut().chain(joints.iter_mut()) {
            *p = p.map(|x| x * s);
        }
    }
}

/// Weight of every fat pad at every vertex, drawn once on the mean body.
pub(crate) fn fat_pads() -> &'static [[f32; FAT_PADS]] {
    static W: OnceLock<Vec<[f32; FAT_PADS]>> = OnceLock::new();
    W.get_or_init(|| {
        let b = Basis::builtin();
        let limbs = limb_joints();
        (0..b.vertex_count())
            .map(|i| {
                let [x, y, z] = b.base[i];
                let n = b_normal(i);
                let (ax, side) = (x.abs(), usize::from(x < 0.0));
                let out = n[0] * if x < 0.0 { -1.0 } else { 1.0 };
                let arm = limbs.arm[i];
                let body = 1.0 - ease(0.0, 0.5, arm);
                let front = ease(-0.15, 0.4, n[2]) * body;
                let rear = ease(-0.15, 0.4, -n[2]) * body;
                let at = |cx: f32, cy: f32, rx: f32, ry: f32| {
                    mound(((ax - cx) / rx).powi(2) + ((y - cy) / ry).powi(2))
                };
                let share = |bones: [usize; 3], from: usize| {
                    let (a, e) = (b.joint_rest[bones[from]], b.joint_rest[bones[from + 1]]);
                    let axis = sub(e, a);
                    dot(sub(b.base[i], a), axis) / dot(axis, axis)
                };
                let is_arm = ease(0.4, 0.9, arm);
                let leg = body * (1.0 - ease(0.80, 0.93, y));
                let thigh = share(limbs.legs[side], 0);
                let shin = share(limbs.legs[side], 1);
                let mut w = [0.0; FAT_PADS];
                let mut put = |p: FatPad, v: f32| w[p as usize] = v;
                put(
                    FatPad::Chin,
                    // The hollow behind the chin, not the chin itself.
                    0.8 * mound((ax / 0.065).powi(2) + ((z - 0.085) / 0.055).powi(2))
                        * plateau(1.44, 1.505, 1.53, 1.555, y)
                        * ease(0.35, -0.35, n[1]),
                );
                put(
                    FatPad::UpperArm,
                    is_arm
                        * plateau(0.0, 0.35, 0.60, 0.98, share(limbs.arms[side], 0))
                        * (0.35 + 0.65 * ease(0.3, -0.5, n[1])),
                );
                put(FatPad::Chest, at(0.095, 1.275, 0.10, 0.09) * front);
                put(FatPad::Back, at(0.09, 1.22, 0.10, 0.11) * rear);
                put(
                    FatPad::Flanks,
                    plateau(0.95, 1.02, 1.06, 1.17, y)
                        * ease(0.05, 0.13, ax)
                        * (0.6 + 0.4 * ease(0.0, 0.7, out))
                        * body,
                );
                put(FatPad::UpperBelly, at(0.0, 1.125, 0.16, 0.10) * front);
                put(FatPad::LowerBelly, at(0.0, 0.985, 0.17, 0.085) * front);
                put(
                    FatPad::Hips,
                    plateau(0.74, 0.85, 0.89, 0.99, y) * ease(0.15, 0.75, out) * body,
                );
                put(
                    FatPad::Buttocks,
                    at(0.078, 0.875, 0.105, 0.115) * rear * (0.3 + 0.7 * ease(0.0, 0.03, ax)),
                );
                put(
                    FatPad::InnerThigh,
                    leg * plateau(0.10, 0.24, 0.42, 0.80, thigh) * ease(-0.05, -0.65, out),
                );
                put(
                    FatPad::OuterThigh,
                    leg * plateau(0.02, 0.25, 0.45, 0.92, thigh) * ease(0.05, 0.65, out),
                );
                put(
                    FatPad::Knee,
                    // Thin places: a step here is well under a centimetre.
                    0.4 * leg
                        * mound(((thigh - 0.94) / 0.24).powi(2))
                        * (0.4 + 0.6 * ease(0.2, -0.5, out)),
                );
                put(
                    FatPad::Calf,
                    0.6 * leg
                        * plateau(0.02, 0.22, 0.42, 0.90, shin)
                        * (0.4 + 0.6 * ease(0.3, -0.4, n[2])),
                );
                w
            })
            .collect()
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::person::{Person, mesh_volume};
    use crate::PoseSpec;

    #[test]
    fn bilateral_fat_pad_api_and_string_set() {
        let mut l = BodyLayers::NONE;
        assert!(l.set("flank_fat.l", 3.0));
        assert!(l.set("flank_fat.r", 1.0));
        assert!(!l.set("not_a_pad.l", 1.0));
        assert!((l.fat_side(FatPad::Flanks, 0) - 3.0).abs() < 1e-6);
        assert!((l.fat_side(FatPad::Flanks, 1) - 1.0).abs() < 1e-6);
        assert!((l.fat(FatPad::Flanks) - 2.0).abs() < 1e-6);

        l.set_fat(FatPad::UpperBelly, 2.5);
        assert!((l.fat_side(FatPad::UpperBelly, 0) - 2.5).abs() < 1e-6);
        assert!((l.fat_side(FatPad::UpperBelly, 1) - 2.5).abs() < 1e-6);
        assert!((l.fat(FatPad::UpperBelly) - 2.5).abs() < 1e-6);

        l.set_fat_side(FatPad::LowerBelly, 0, 99.0);
        l.set_fat_side(FatPad::LowerBelly, 1, f32::NAN);
        assert!((l.fat_side(FatPad::LowerBelly, 0) - 8.0).abs() < 1e-6);
        assert!((l.fat_side(FatPad::LowerBelly, 1) - 0.0).abs() < 1e-6);

        let mut other = BodyLayers::NONE;
        other.set_fat_side(FatPad::Flanks, 0, 2.0);
        other.set_fat_side(FatPad::Flanks, 1, 0.0);
        let blended = l.plus(&other, 0.5);
        assert!((blended.fat_side(FatPad::Flanks, 0) - 4.0).abs() < 1e-6);
        assert!((blended.fat_side(FatPad::Flanks, 1) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn bilateral_fat_asymmetry_has_smooth_midline_and_asymmetric_volume() {
        let base_r = PersonRecipe::man(11, 1.78, 76.0);
        let base_p = Person::new(&base_r).expect("base person");
        let base_rest = base_p.pose(&PoseSpec::rest()).expect("rest");
        let tris = base_p.triangles();

        let mut asym_r = base_r;
        asym_r.layers.set_fat_side(FatPad::LowerBelly, 0, 4.0);
        asym_r.layers.set_fat_side(FatPad::LowerBelly, 1, 0.0);
        asym_r.layers.set_fat_side(FatPad::Flanks, 0, 4.0);
        asym_r.layers.set_fat_side(FatPad::Flanks, 1, 0.0);
        let asym_p = Person::new(&asym_r).expect("asym person");
        let asym_rest = asym_p.pose(&PoseSpec::rest()).expect("asym rest");

        assert!(asym_rest.iter().flatten().all(|v| v.is_finite()));
        assert!(mesh_volume(&asym_rest, tris) > mesh_volume(&base_rest, tris));

        let (mut left_sum, mut right_sum, mut max_mid_step) = (0.0_f32, 0.0_f32, 0.0_f32);
        let (mut left_n, mut right_n) = (0usize, 0usize);
        for (a, b) in base_rest.iter().zip(&asym_rest) {
            let d = ((b[0] - a[0]).powi(2) + (b[1] - a[1]).powi(2) + (b[2] - a[2]).powi(2)).sqrt();
            if a[1] > 0.88 && a[1] < 1.22 && a[2] > 0.02 {
                if a[0] > 0.05 {
                    left_sum += d;
                    left_n += 1;
                } else if a[0] < -0.05 {
                    right_sum += d;
                    right_n += 1;
                }
            }
        }
        let left_mean = left_sum / left_n.max(1) as f32;
        let right_mean = right_sum / right_n.max(1) as f32;
        assert!(
            left_mean > right_mean * 3.0 + 0.005,
            "expected clear L>R belly/flank fat delta: L={left_mean:.4}m R={right_mean:.4}m"
        );

        // Verify smooth C^1 transition across the x = 0 midline (no sharp step/crease)
        // on abdominal triangles for a 40 mm L-R asymmetry across the 50 mm blend band.
        // Theoretical peak smoothstep slope: 1.5 * 40 mm / 50 mm = 1.20 mm/mm.
        let disp: Vec<[f32; 3]> = base_rest
            .iter()
            .zip(&asym_rest)
            .map(|(a, b)| [b[0] - a[0], b[1] - a[1], b[2] - a[2]])
            .collect();
        let mut max_mid_slope = 0.0_f32;
        for t in tris {
            let xs = [
                base_rest[t[0] as usize][0],
                base_rest[t[1] as usize][0],
                base_rest[t[2] as usize][0],
            ];
            let y_mid = (base_rest[t[0] as usize][1]
                + base_rest[t[1] as usize][1]
                + base_rest[t[2] as usize][1])
                / 3.0;
            let z_mid = (base_rest[t[0] as usize][2]
                + base_rest[t[1] as usize][2]
                + base_rest[t[2] as usize][2])
                / 3.0;
            let crosses = xs.iter().any(|&x| x >= 0.0) && xs.iter().any(|&x| x < 0.0);
            if crosses && (0.90..1.20).contains(&y_mid) && z_mid > 0.0 {
                for k in 0..3 {
                    let (u, v) = (t[k] as usize, t[(k + 1) % 3] as usize);
                    let dx = (base_rest[u][0] - base_rest[v][0]).abs();
                    let edge_len = ((base_rest[u][0] - base_rest[v][0]).powi(2)
                        + (base_rest[u][1] - base_rest[v][1]).powi(2)
                        + (base_rest[u][2] - base_rest[v][2]).powi(2))
                    .sqrt();
                    if edge_len > 0.04 || dx < 1e-4 {
                        continue;
                    }
                    let step = ((disp[u][0] - disp[v][0]).powi(2)
                        + (disp[u][1] - disp[v][1]).powi(2)
                        + (disp[u][2] - disp[v][2]).powi(2))
                    .sqrt();
                    max_mid_step = max_mid_step.max(step);
                    max_mid_slope = max_mid_slope.max(step / edge_len);
                }
            }
        }
        // Check vertices right along x = 0 get ~50% of the peak L-side displacement
        // (smooth midpoint blend instead of jumping from 0 to 100%).
        let mid_disps: Vec<f32> = base_rest
            .iter()
            .zip(&disp)
            .filter(|(a, _)| a[0].abs() < 0.004 && a[1] > 0.94 && a[1] < 1.06 && a[2] > 0.06)
            .map(|(_, d)| (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt())
            .collect();
        let mid_mean = mid_disps.iter().sum::<f32>() / mid_disps.len().max(1) as f32;
        println!(
            "bilateral fat asym: L_mean={:.2}mm mid_mean={:.2}mm R_mean={:.2}mm max_edge_step={:.2}mm max_slope={:.3}mm/mm",
            left_mean * 1000.0,
            mid_mean * 1000.0,
            right_mean * 1000.0,
            max_mid_step * 1000.0,
            max_mid_slope
        );
        // Compare against unblended step (~40 mm across a single edge -> slope > 2.5).
        assert!(
            max_mid_slope < 1.35,
            "midline blend slope exceeds smoothstep bound: {max_mid_slope:.3} mm/mm"
        );
        assert!(
            !mid_disps.is_empty() && mid_mean > right_mean + 0.004 && mid_mean < left_mean * 1.4,
            "midline should blend smoothly between L and R: mid={mid_mean:.4}m L={left_mean:.4}m R={right_mean:.4}m"
        );
    }

    #[test]
    fn soft_tissue_profile_monotonicity_and_overrides() {
        let base_layers = BodyLayers::NONE;
        let relaxed = VoluntaryFlex::RELAXED;
        let base = SoftTissueProfile::compute(&base_layers, &relaxed, 0.22);
        for r in SoftTissueRegion::ALL {
            let c = base.region(r);
            assert!((c.stiffness - 1.0).abs() < 1e-5, "{r:?} baseline stiffness");
            assert!((c.damping - 1.0).abs() < 1e-5, "{r:?} baseline damping");
            assert!((c.hang - 1.0).abs() < 1e-5, "{r:?} baseline hang");
            assert!((c.firmness - 1.0).abs() < 1e-5, "{r:?} baseline firmness");
        }

        // Higher regional muscle increases stiffness & firmness and lowers hang.
        let mut muscular = base_layers;
        muscular.set_muscle(Muscle::Biceps, 2.0);
        muscular.set_muscle(Muscle::Pecs, 2.0);
        muscular.set_muscle(Muscle::Glutes, 2.0);
        muscular.set_muscle(Muscle::Quads, 2.0);
        let p_musc = SoftTissueProfile::compute(&muscular, &relaxed, 0.22);
        for r in [
            SoftTissueRegion::UpperArms,
            SoftTissueRegion::Chest,
            SoftTissueRegion::Glutes,
            SoftTissueRegion::Thighs,
        ] {
            let (a, b) = (base.region(r), p_musc.region(r));
            assert!(b.stiffness > a.stiffness, "{r:?} muscle stiffness");
            assert!(b.firmness > a.firmness, "{r:?} muscle firmness");
            assert!(b.hang < a.hang, "{r:?} muscle hang");
        }

        // Higher voluntary flex increases stiffness & firmness and lowers hang.
        let p_flex = SoftTissueProfile::compute(&muscular, &VoluntaryFlex::MOST_MUSCULAR, 0.22);
        for r in [
            SoftTissueRegion::Chest,
            SoftTissueRegion::UpperArms,
            SoftTissueRegion::Belly,
        ] {
            let (a, b) = (p_musc.region(r), p_flex.region(r));
            assert!(b.stiffness > a.stiffness, "{r:?} flex stiffness");
            assert!(b.firmness > a.firmness, "{r:?} flex firmness");
            assert!(b.hang < a.hang, "{r:?} flex hang");
        }

        // Higher tone increases stiffness & firmness and lowers hang.
        let mut toned = base_layers;
        toned.tone = 2.0;
        let p_tone = SoftTissueProfile::compute(&toned, &relaxed, 0.22);
        assert!(p_tone.region(SoftTissueRegion::Belly).stiffness > base.region(SoftTissueRegion::Belly).stiffness);
        assert!(p_tone.region(SoftTissueRegion::Belly).firmness > base.region(SoftTissueRegion::Belly).firmness);
        assert!(p_tone.region(SoftTissueRegion::Belly).hang < base.region(SoftTissueRegion::Belly).hang);

        // Higher regional fat pad thickness lowers stiffness & firmness and raises hang.
        let mut fatty = base_layers;
        fatty.set_fat(FatPad::LowerBelly, 4.0);
        fatty.set_fat(FatPad::UpperBelly, 4.0);
        fatty.set_fat(FatPad::Buttocks, 4.0);
        fatty.set_fat(FatPad::OuterThigh, 4.0);
        let p_fat = SoftTissueProfile::compute(&fatty, &relaxed, 0.22);
        for r in [
            SoftTissueRegion::Belly,
            SoftTissueRegion::Glutes,
            SoftTissueRegion::Thighs,
        ] {
            let (a, b) = (base.region(r), p_fat.region(r));
            assert!(b.stiffness < a.stiffness, "{r:?} fat stiffness");
            assert!(b.firmness < a.firmness, "{r:?} fat firmness");
            assert!(b.hang > a.hang, "{r:?} fat hang");
            assert!(b.damping > a.damping, "{r:?} fat damping");
        }

        // Per-region user overrides survive recompute and can be cleared cleanly.
        let mut overridden = base;
        let custom = SoftTissueRegionControl {
            stiffness: 2.5,
            damping: 1.8,
            hang: 0.3,
            firmness: 2.2,
        };
        overridden.set_override(SoftTissueRegion::Chest, Some(custom));
        overridden.recompute(&fatty, &VoluntaryFlex::MOST_MUSCULAR, 0.32);
        assert_eq!(overridden.region(SoftTissueRegion::Chest), custom);
        assert_ne!(overridden.base_region(SoftTissueRegion::Chest), custom);
        overridden.set_override(SoftTissueRegion::Chest, None);
        assert_eq!(
            overridden.region(SoftTissueRegion::Chest),
            overridden.base_region(SoftTissueRegion::Chest)
        );
    }

    #[test]
    fn all_ten_archetypes_valid_height_preserved_and_distinct() {
        let base = PersonRecipe {
            seed: 7,
            sex: 0.5,
            height_m: 1.74,
            variety: 0.0,
            ..PersonRecipe::default()
        };
        let mut silhouettes: Vec<(&str, [f32; 4])> = Vec::new();
        println!("archetype,mass_kg,height_m,shoulder_cm,chest_cm,waist_cm,hips_cm");
        for arch in BodyArchetype::ALL {
            let r = arch.apply_to_recipe(base);
            let p = Person::new(&r).expect("archetype person");
            let v = p.pose(&PoseSpec::rest()).expect("archetype rest");
            assert!(v.iter().flatten().all(|x| x.is_finite()), "{}", arch.name());
            let (lo, hi) = v
                .iter()
                .fold((f32::MAX, f32::MIN), |(l, h), pt| (l.min(pt[1]), h.max(pt[1])));
            let h = hi - lo;
            assert!(
                (h / base.height_m - 1.0).abs() <= 0.02,
                "{} height {h:.4} vs {:.4}",
                arch.name(),
                base.height_m
            );
            let s = [
                p.tape.cm(BodyArea::ShoulderWidth),
                p.tape.cm(BodyArea::Chest),
                p.tape.cm(BodyArea::Waist),
                p.tape.cm(BodyArea::Hips),
            ];
            println!(
                "{},{:.2},{:.4},{:.2},{:.2},{:.2},{:.2}",
                arch.name(),
                p.mass_kg,
                h,
                s[0],
                s[1],
                s[2],
                s[3]
            );
            for (prev_name, prev_s) in &silhouettes {
                let dist = (0..4)
                    .map(|k| (s[k] - prev_s[k]).powi(2))
                    .sum::<f32>()
                    .sqrt();
                assert!(
                    dist > 0.8,
                    "{} too similar to {prev_name}: dist={dist:.2} cm ({s:?} vs {prev_s:?})",
                    arch.name()
                );
            }
            silhouettes.push((arch.name(), s));
        }
    }
}
