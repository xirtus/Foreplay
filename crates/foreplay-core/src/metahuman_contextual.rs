//! UE 5.9 RigLogic MetaHuman Facial Solver, NeuralMorphModel Deformer,
//! Synchronized Multi-Actor ContextualAnimation, and Procedural N-Legged Locomotor
//! (`foreplay-core::metahuman_contextual`).
//!
//! Licensed under `MPL-2.0`.
//!
//! Clean-room SoA implementation mirroring audited UE 5.9 systems:
//! - [`RigLogicDnaRig`], [`FacsControl`], [`FacsChannel`], [`PsdCorrectiveRule`],
//!   [`FacialPoseOutput`], and [`PhonemeVisemeCoarticulator`]
//!   (*Mirrors `rl4::RigLogic`, `rl4::RigInstance`, `rl4::PSDNetImpl`, `rl4::ConditionalTable`*).
//! - [`NeuralMorphDeformer`]
//!   (*Mirrors `UNeuralMorphModel` and `UNeuralMorphNetwork`*).
//! - [`ContextualAnimScene`], [`ContextualWarpTrack`], [`IkContactTarget`], and [`ContextualSelectionCriterion`]
//!   (*Mirrors `UContextualAnimSceneAsset`, `UContextualAnimSelectionCriterion`, `FContextualAnimSceneBindings`*).
//! - [`MultiLegLocomotor`], [`RigPreset`], and [`GaitSchedule`]
//!   (*Mirrors `FLocomotor`, `FLocomotorFootSet`, `FLocomotorPelvis`, `FRigUnit_Locomotor`*).

use crate::motion_warping::quintic_smoothstep;
use bevy_math::{EulerRot, Quat, Vec2, Vec3};
use serde::{Deserialize, Serialize};
use std::f32::consts::{PI, TAU};

// ============================================================================
// Shared Math & Deterministic Helpers
// ============================================================================

#[inline]
fn safe_normalize_quat(q: Quat) -> Quat {
    let len_sq = q.length_squared();
    if len_sq.is_finite() && len_sq > 1e-12 {
        q / len_sq.sqrt()
    } else {
        Quat::IDENTITY
    }
}

#[inline]
fn shortest_arc_slerp(a: Quat, b: Quat, t: f32) -> Quat {
    let qa = safe_normalize_quat(a);
    let mut qb = safe_normalize_quat(b);
    if qa.dot(qb) < 0.0 {
        qb = -qb;
    }
    safe_normalize_quat(qa.slerp(qb, t.clamp(0.0, 1.0)))
}

#[inline]
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[inline]
fn rand_unit_f32(state: &mut u64) -> f32 {
    let bits = (splitmix64(state) >> 40) as u32;
    (bits as f32) * (1.0 / 16_777_216.0)
}

#[inline]
fn rand_signed_f32(state: &mut u64) -> f32 {
    rand_unit_f32(state) * 2.0 - 1.0
}

// ============================================================================
// 1. MetaHuman RigLogic FACS 52-Channel + PSD + Wrinkle Maps + Coarticulator
// ============================================================================

/// Total number of standard ARKit / MetaHuman FACS control channels.
pub const FACS_CHANNEL_COUNT: usize = 52;

/// Number of facial wrinkle drive regions.
pub const WRINKLE_REGION_COUNT: usize = 4;

/// Standard 52-channel ARKit / MetaHuman FACS facial control indices.
///
/// Mirrors raw GUI/FACS control curves in `rl4::RigLogic` (`RigLogic.h`).
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum FacsControl {
    EyeBlinkLeft = 0,
    EyeLookDownLeft = 1,
    EyeLookInLeft = 2,
    EyeLookOutLeft = 3,
    EyeLookUpLeft = 4,
    EyeSquintLeft = 5,
    EyeWideLeft = 6,
    EyeBlinkRight = 7,
    EyeLookDownRight = 8,
    EyeLookInRight = 9,
    EyeLookOutRight = 10,
    EyeLookUpRight = 11,
    EyeSquintRight = 12,
    EyeWideRight = 13,
    JawForward = 14,
    JawLeft = 15,
    JawRight = 16,
    JawOpen = 17,
    MouthClose = 18,
    MouthFunnel = 19,
    MouthPucker = 20,
    MouthLeft = 21,
    MouthRight = 22,
    MouthSmileLeft = 23,
    MouthSmileRight = 24,
    MouthFrownLeft = 25,
    MouthFrownRight = 26,
    MouthDimpleLeft = 27,
    MouthDimpleRight = 28,
    MouthStretchLeft = 29,
    MouthStretchRight = 30,
    MouthRollLower = 31,
    MouthRollUpper = 32,
    MouthShrugLower = 33,
    MouthShrugUpper = 34,
    MouthPressLeft = 35,
    MouthPressRight = 36,
    MouthLowerDownLeft = 37,
    MouthLowerDownRight = 38,
    MouthUpperUpLeft = 39,
    MouthUpperUpRight = 40,
    BrowDownLeft = 41,
    BrowDownRight = 42,
    BrowInnerUp = 43,
    BrowOuterUpLeft = 44,
    BrowOuterUpRight = 45,
    CheekPuff = 46,
    CheekSquintLeft = 47,
    CheekSquintRight = 48,
    NoseSneerLeft = 49,
    NoseSneerRight = 50,
    TongueOut = 51,
}

impl FacsControl {
    /// Ordered table of all 52 standard [`FacsControl`] variants.
    pub const ALL: [Self; FACS_CHANNEL_COUNT] = [
        Self::EyeBlinkLeft,
        Self::EyeLookDownLeft,
        Self::EyeLookInLeft,
        Self::EyeLookOutLeft,
        Self::EyeLookUpLeft,
        Self::EyeSquintLeft,
        Self::EyeWideLeft,
        Self::EyeBlinkRight,
        Self::EyeLookDownRight,
        Self::EyeLookInRight,
        Self::EyeLookOutRight,
        Self::EyeLookUpRight,
        Self::EyeSquintRight,
        Self::EyeWideRight,
        Self::JawForward,
        Self::JawLeft,
        Self::JawRight,
        Self::JawOpen,
        Self::MouthClose,
        Self::MouthFunnel,
        Self::MouthPucker,
        Self::MouthLeft,
        Self::MouthRight,
        Self::MouthSmileLeft,
        Self::MouthSmileRight,
        Self::MouthFrownLeft,
        Self::MouthFrownRight,
        Self::MouthDimpleLeft,
        Self::MouthDimpleRight,
        Self::MouthStretchLeft,
        Self::MouthStretchRight,
        Self::MouthRollLower,
        Self::MouthRollUpper,
        Self::MouthShrugLower,
        Self::MouthShrugUpper,
        Self::MouthPressLeft,
        Self::MouthPressRight,
        Self::MouthLowerDownLeft,
        Self::MouthLowerDownRight,
        Self::MouthUpperUpLeft,
        Self::MouthUpperUpRight,
        Self::BrowDownLeft,
        Self::BrowDownRight,
        Self::BrowInnerUp,
        Self::BrowOuterUpLeft,
        Self::BrowOuterUpRight,
        Self::CheekPuff,
        Self::CheekSquintLeft,
        Self::CheekSquintRight,
        Self::NoseSneerLeft,
        Self::NoseSneerRight,
        Self::TongueOut,
    ];

    /// Zero-based channel index in `[0, 52)`.
    #[inline]
    #[must_use]
    pub const fn index(self) -> usize {
        self as usize
    }

    /// Canonical ARKit/MetaHuman camelCase curve name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::EyeBlinkLeft => "eyeBlinkLeft",
            Self::EyeLookDownLeft => "eyeLookDownLeft",
            Self::EyeLookInLeft => "eyeLookInLeft",
            Self::EyeLookOutLeft => "eyeLookOutLeft",
            Self::EyeLookUpLeft => "eyeLookUpLeft",
            Self::EyeSquintLeft => "eyeSquintLeft",
            Self::EyeWideLeft => "eyeWideLeft",
            Self::EyeBlinkRight => "eyeBlinkRight",
            Self::EyeLookDownRight => "eyeLookDownRight",
            Self::EyeLookInRight => "eyeLookInRight",
            Self::EyeLookOutRight => "eyeLookOutRight",
            Self::EyeLookUpRight => "eyeLookUpRight",
            Self::EyeSquintRight => "eyeSquintRight",
            Self::EyeWideRight => "eyeWideRight",
            Self::JawForward => "jawForward",
            Self::JawLeft => "jawLeft",
            Self::JawRight => "jawRight",
            Self::JawOpen => "jawOpen",
            Self::MouthClose => "mouthClose",
            Self::MouthFunnel => "mouthFunnel",
            Self::MouthPucker => "mouthPucker",
            Self::MouthLeft => "mouthLeft",
            Self::MouthRight => "mouthRight",
            Self::MouthSmileLeft => "mouthSmileLeft",
            Self::MouthSmileRight => "mouthSmileRight",
            Self::MouthFrownLeft => "mouthFrownLeft",
            Self::MouthFrownRight => "mouthFrownRight",
            Self::MouthDimpleLeft => "mouthDimpleLeft",
            Self::MouthDimpleRight => "mouthDimpleRight",
            Self::MouthStretchLeft => "mouthStretchLeft",
            Self::MouthStretchRight => "mouthStretchRight",
            Self::MouthRollLower => "mouthRollLower",
            Self::MouthRollUpper => "mouthRollUpper",
            Self::MouthShrugLower => "mouthShrugLower",
            Self::MouthShrugUpper => "mouthShrugUpper",
            Self::MouthPressLeft => "mouthPressLeft",
            Self::MouthPressRight => "mouthPressRight",
            Self::MouthLowerDownLeft => "mouthLowerDownLeft",
            Self::MouthLowerDownRight => "mouthLowerDownRight",
            Self::MouthUpperUpLeft => "mouthUpperUpLeft",
            Self::MouthUpperUpRight => "mouthUpperUpRight",
            Self::BrowDownLeft => "browDownLeft",
            Self::BrowDownRight => "browDownRight",
            Self::BrowInnerUp => "browInnerUp",
            Self::BrowOuterUpLeft => "browOuterUpLeft",
            Self::BrowOuterUpRight => "browOuterUpRight",
            Self::CheekPuff => "cheekPuff",
            Self::CheekSquintLeft => "cheekSquintLeft",
            Self::CheekSquintRight => "cheekSquintRight",
            Self::NoseSneerLeft => "noseSneerLeft",
            Self::NoseSneerRight => "noseSneerRight",
            Self::TongueOut => "tongueOut",
        }
    }

    /// Resolves a channel from its canonical name (case-insensitive ASCII match).
    #[must_use]
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL
            .iter()
            .copied()
            .find(|c| c.name().eq_ignore_ascii_case(name))
    }
}

/// Named FACS channel weight pair.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct FacsChannel {
    pub control: FacsControl,
    pub weight: f32,
}

impl FacsChannel {
    /// Creates a new clamped [`FacsChannel`] sample.
    #[must_use]
    pub fn new(control: FacsControl, weight: f32) -> Self {
        Self {
            control,
            weight: weight.clamp(0.0, 1.0),
        }
    }
}

/// Four animated facial wrinkle-map mask regions driven by [`RigLogicDnaRig`].
#[repr(usize)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum WrinkleRegion {
    Forehead = 0,
    NasolabialCheek = 1,
    CrowFeetEye = 2,
    ChinJaw = 3,
}

/// Sparse multiplicative Pose-Space Deformation corrective rule.
///
/// Evaluates `clamp(weight * product(clamp(controls[i], 0.0, 1.0)), 0.0, max_output)`.
/// Mirrors `rl4::PSDNetImpl` (`PSDNetImpl.cpp`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PsdCorrectiveRule {
    pub name: String,
    pub inputs: Vec<FacsControl>,
    pub weight: f32,
    pub max_output: f32,
    /// Optional corrective blendshape channel driven by this PSD output.
    pub corrective_blendshape_index: Option<u16>,
    /// Optional anti-double-deform negative feedback subtracted from raw input blendshapes.
    pub anti_double_deform_feedback: f32,
}

impl PsdCorrectiveRule {
    /// Creates a multiplicative corrective rule with weight `1.0` and max output `1.0`.
    #[must_use]
    pub fn new(name: impl Into<String>, inputs: Vec<FacsControl>) -> Self {
        Self {
            name: name.into(),
            inputs,
            weight: 1.0,
            max_output: 1.0,
            corrective_blendshape_index: None,
            anti_double_deform_feedback: 0.0,
        }
    }

    /// Sets the target corrective blendshape slot and optional anti-double-deform attenuation.
    #[must_use]
    pub fn with_corrective_blendshape(
        mut self,
        blendshape_index: u16,
        anti_double_deform_feedback: f32,
    ) -> Self {
        self.corrective_blendshape_index = Some(blendshape_index);
        self.anti_double_deform_feedback = anti_double_deform_feedback.clamp(0.0, 1.0);
        self
    }
}

/// Evaluated delta transform for a single facial skeleton joint.
#[derive(Clone, Copy, Debug, PartialEq, Default, Serialize, Deserialize)]
pub struct FacialJointDelta {
    pub joint_index: u16,
    pub translation: Vec3,
    pub rotation_euler: Vec3,
}

/// Output buffers produced by [`RigLogicDnaRig::evaluate`] / [`RigLogicDnaRig::evaluate_into`].
#[derive(Clone, Debug, PartialEq, Default, Serialize, Deserialize)]
pub struct FacialPoseOutput {
    pub psd_weights: Vec<f32>,
    pub blendshape_weights: Vec<f32>,
    pub facial_joint_deltas: Vec<FacialJointDelta>,
    /// Region masks ordered `[Forehead, NasolabialCheek, CrowFeetEye, ChinJaw]`.
    pub wrinkle_region_masks: [f32; WRINKLE_REGION_COUNT],
}

impl FacialPoseOutput {
    /// Allocates output buffers sized to match `rig` so subsequent [`RigLogicDnaRig::evaluate_into`]
    /// calls perform zero heap allocations.
    #[must_use]
    pub fn preallocated_for(rig: &RigLogicDnaRig) -> Self {
        let joint_deltas = rig
            .joint_indices
            .iter()
            .map(|&joint_index| FacialJointDelta {
                joint_index,
                translation: Vec3::ZERO,
                rotation_euler: Vec3::ZERO,
            })
            .collect();
        Self {
            psd_weights: vec![0.0; rig.psd_count()],
            blendshape_weights: vec![0.0; rig.blendshape_count],
            facial_joint_deltas: joint_deltas,
            wrinkle_region_masks: [0.0; WRINKLE_REGION_COUNT],
        }
    }
}

/// Source selector inside CSR sparse evaluation tables: `[0..52)` raw FACS or `52 + psd_idx`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum RigControlSource {
    Raw(FacsControl),
    Psd(u16),
}

impl RigControlSource {
    #[inline]
    fn encode(self) -> u16 {
        match self {
            Self::Raw(c) => c as u16,
            Self::Psd(p) => (FACS_CHANNEL_COUNT as u16).saturating_add(p),
        }
    }
}

/// Linear drive entry targeting a single blendshape weight.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct BlendshapeDriveEntry {
    pub blendshape_index: u16,
    pub source: RigControlSource,
    pub weight: f32,
}

/// Linear drive entry targeting a facial joint's translation and Euler rotation delta.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct JointDriveEntry {
    pub joint_index: u16,
    pub source: RigControlSource,
    pub translation_delta: Vec3,
    pub rotation_euler_delta: Vec3,
}

/// Conditional piecewise-linear drive rule for animated wrinkle maps.
///
/// Mirrors `rl4::ConditionalTable` (`ConditionalTable.cpp`): active when `from <= input <= to`,
/// contributing `slope * input + cut`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct WrinkleDriveRule {
    pub region: WrinkleRegion,
    pub source: RigControlSource,
    pub from_value: f32,
    pub to_value: f32,
    pub slope: f32,
    pub cut: f32,
}

/// Builder for compiling human-authored FACS, PSD, joint, and wrinkle mappings into flat CSR arrays.
#[derive(Clone, Debug, Default)]
pub struct RigLogicDnaBuilder {
    blendshape_names: Vec<String>,
    psd_rules: Vec<PsdCorrectiveRule>,
    blendshape_drives: Vec<BlendshapeDriveEntry>,
    joint_drives: Vec<JointDriveEntry>,
    wrinkle_rules: Vec<WrinkleDriveRule>,
}

impl RigLogicDnaBuilder {
    /// Creates an empty [`RigLogicDnaBuilder`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers a named blendshape channel and returns its index.
    pub fn add_blendshape(&mut self, name: impl Into<String>) -> u16 {
        let idx = self.blendshape_names.len() as u16;
        self.blendshape_names.push(name.into());
        idx
    }

    /// Registers a [`PsdCorrectiveRule`] and returns its PSD index.
    ///
    /// If `corrective_blendshape_index` is set, wires the positive corrective drive and optional
    /// negative anti-double-deform feedback automatically.
    pub fn add_psd_rule(&mut self, rule: PsdCorrectiveRule) -> u16 {
        let psd_idx = self.psd_rules.len() as u16;
        if let Some(bs_idx) = rule.corrective_blendshape_index {
            self.blendshape_drives.push(BlendshapeDriveEntry {
                blendshape_index: bs_idx,
                source: RigControlSource::Psd(psd_idx),
                weight: 1.0,
            });
        }
        if rule.anti_double_deform_feedback > 0.0 {
            let feedback = -rule.anti_double_deform_feedback;
            for &ctrl in &rule.inputs {
                let target_bs = ctrl.index() as u16;
                if (target_bs as usize) < self.blendshape_names.len() {
                    self.blendshape_drives.push(BlendshapeDriveEntry {
                        blendshape_index: target_bs,
                        source: RigControlSource::Psd(psd_idx),
                        weight: feedback,
                    });
                }
            }
        }
        self.psd_rules.push(rule);
        psd_idx
    }

    /// Adds a sparse linear blendshape drive entry.
    pub fn add_blendshape_drive(&mut self, entry: BlendshapeDriveEntry) {
        self.blendshape_drives.push(entry);
    }

    /// Adds a sparse facial joint drive entry.
    pub fn add_joint_drive(&mut self, entry: JointDriveEntry) {
        self.joint_drives.push(entry);
    }

    /// Adds a conditional wrinkle region drive entry.
    pub fn add_wrinkle_rule(&mut self, rule: WrinkleDriveRule) {
        self.wrinkle_rules.push(rule);
    }

    /// Compiles all registered rules into cache-friendly CSR flat arrays inside [`RigLogicDnaRig`].
    #[must_use]
    pub fn build(self) -> RigLogicDnaRig {
        let num_psds = self.psd_rules.len();
        let mut psd_offsets = Vec::with_capacity(num_psds + 1);
        let mut psd_input_indices = Vec::new();
        let mut psd_weights = Vec::with_capacity(num_psds);
        let mut psd_max_outputs = Vec::with_capacity(num_psds);
        let mut psd_names = Vec::with_capacity(num_psds);

        psd_offsets.push(0);
        for rule in &self.psd_rules {
            for &ctrl in &rule.inputs {
                psd_input_indices.push(ctrl as u16);
            }
            psd_offsets.push(psd_input_indices.len() as u32);
            psd_weights.push(rule.weight);
            psd_max_outputs.push(rule.max_output.clamp(0.0, 1.0));
            psd_names.push(rule.name.clone());
        }

        let blendshape_count = self.blendshape_names.len();
        let mut bs_buckets: Vec<Vec<(u16, f32)>> = vec![Vec::new(); blendshape_count];
        for drive in &self.blendshape_drives {
            let idx = drive.blendshape_index as usize;
            if idx < blendshape_count {
                bs_buckets[idx].push((drive.source.encode(), drive.weight));
            }
        }
        let mut bs_row_offsets = Vec::with_capacity(blendshape_count + 1);
        let mut bs_col_sources = Vec::new();
        let mut bs_weights = Vec::new();
        bs_row_offsets.push(0);
        for bucket in bs_buckets {
            for (src, w) in bucket {
                bs_col_sources.push(src);
                bs_weights.push(w);
            }
            bs_row_offsets.push(bs_col_sources.len() as u32);
        }

        // Group sparse joint entries by sorted unique joint_index.
        let mut unique_joints: Vec<u16> = self.joint_drives.iter().map(|j| j.joint_index).collect();
        unique_joints.sort_unstable();
        unique_joints.dedup();
        let mut joint_buckets: Vec<Vec<(u16, Vec3, Vec3)>> = vec![Vec::new(); unique_joints.len()];
        for drive in &self.joint_drives {
            if let Ok(slot) = unique_joints.binary_search(&drive.joint_index) {
                joint_buckets[slot].push((
                    drive.source.encode(),
                    drive.translation_delta,
                    drive.rotation_euler_delta,
                ));
            }
        }
        let mut joint_row_offsets = Vec::with_capacity(unique_joints.len() + 1);
        let mut joint_col_sources = Vec::new();
        let mut joint_trans_deltas = Vec::new();
        let mut joint_rot_deltas = Vec::new();
        joint_row_offsets.push(0);
        for bucket in joint_buckets {
            for (src, t, r) in bucket {
                joint_col_sources.push(src);
                joint_trans_deltas.push(t);
                joint_rot_deltas.push(r);
            }
            joint_row_offsets.push(joint_col_sources.len() as u32);
        }

        // Group wrinkle rules by the 4 WrinkleRegion buckets.
        let mut w_buckets: [Vec<WrinkleDriveRule>; WRINKLE_REGION_COUNT] =
            [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
        for rule in &self.wrinkle_rules {
            w_buckets[rule.region as usize].push(*rule);
        }
        let mut wrinkle_region_offsets = [0u32; WRINKLE_REGION_COUNT + 1];
        let mut wrinkle_sources = Vec::new();
        let mut wrinkle_from = Vec::new();
        let mut wrinkle_to = Vec::new();
        let mut wrinkle_slope = Vec::new();
        let mut wrinkle_cut = Vec::new();
        for (region_idx, bucket) in w_buckets.into_iter().enumerate() {
            for rule in bucket {
                wrinkle_sources.push(rule.source.encode());
                wrinkle_from.push(rule.from_value);
                wrinkle_to.push(rule.to_value);
                wrinkle_slope.push(rule.slope);
                wrinkle_cut.push(rule.cut);
            }
            wrinkle_region_offsets[region_idx + 1] = wrinkle_sources.len() as u32;
        }

        RigLogicDnaRig {
            blendshape_count,
            blendshape_names: self.blendshape_names,
            psd_names,
            psd_offsets,
            psd_input_indices,
            psd_weights,
            psd_max_outputs,
            bs_row_offsets,
            bs_col_sources,
            bs_weights,
            joint_indices: unique_joints,
            joint_row_offsets,
            joint_col_sources,
            joint_trans_deltas,
            joint_rot_deltas,
            wrinkle_region_offsets,
            wrinkle_sources,
            wrinkle_from,
            wrinkle_to,
            wrinkle_slope,
            wrinkle_cut,
        }
    }
}

/// Cache-friendly CSR DNA facial rig evaluator.
///
/// Mirrors `rl4::RigLogic` (`RigLogic.h`) with flat SoA/CSR storage for zero-allocation evaluation.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RigLogicDnaRig {
    blendshape_count: usize,
    blendshape_names: Vec<String>,
    psd_names: Vec<String>,
    psd_offsets: Vec<u32>,
    psd_input_indices: Vec<u16>,
    psd_weights: Vec<f32>,
    psd_max_outputs: Vec<f32>,
    bs_row_offsets: Vec<u32>,
    bs_col_sources: Vec<u16>,
    bs_weights: Vec<f32>,
    joint_indices: Vec<u16>,
    joint_row_offsets: Vec<u32>,
    joint_col_sources: Vec<u16>,
    joint_trans_deltas: Vec<Vec3>,
    joint_rot_deltas: Vec<Vec3>,
    wrinkle_region_offsets: [u32; WRINKLE_REGION_COUNT + 1],
    wrinkle_sources: Vec<u16>,
    wrinkle_from: Vec<f32>,
    wrinkle_to: Vec<f32>,
    wrinkle_slope: Vec<f32>,
    wrinkle_cut: Vec<f32>,
}

impl RigLogicDnaRig {
    /// Builds a standard MetaHuman 52-channel FACS DNA rig with corrective PSD rules
    /// (including `JawOpen * MouthSmileLeft -> corrective_laugh_crease`), facial joint deltas,
    /// and 4-region wrinkle masks.
    #[must_use]
    pub fn standard_metahuman() -> Self {
        let mut builder = RigLogicDnaBuilder::new();
        for ctrl in FacsControl::ALL {
            let bs = builder.add_blendshape(ctrl.name());
            builder.add_blendshape_drive(BlendshapeDriveEntry {
                blendshape_index: bs,
                source: RigControlSource::Raw(ctrl),
                weight: 1.0,
            });
        }

        // Corrective PSD blendshapes (indices 52..56)
        let laugh_l = builder.add_blendshape("corrective_laugh_crease");
        let laugh_r = builder.add_blendshape("corrective_laugh_crease_r");
        let smile_squint_l = builder.add_blendshape("corrective_smile_squint_l");
        let glabella_scowl = builder.add_blendshape("corrective_glabella_scowl");

        builder.add_psd_rule(
            PsdCorrectiveRule::new(
                "psd_jawOpen_mouthSmileLeft",
                vec![FacsControl::JawOpen, FacsControl::MouthSmileLeft],
            )
            .with_corrective_blendshape(laugh_l, 0.25),
        );
        builder.add_psd_rule(
            PsdCorrectiveRule::new(
                "psd_jawOpen_mouthSmileRight",
                vec![FacsControl::JawOpen, FacsControl::MouthSmileRight],
            )
            .with_corrective_blendshape(laugh_r, 0.25),
        );
        builder.add_psd_rule(
            PsdCorrectiveRule::new(
                "psd_smileLeft_cheekSquintLeft",
                vec![FacsControl::MouthSmileLeft, FacsControl::CheekSquintLeft],
            )
            .with_corrective_blendshape(smile_squint_l, 0.15),
        );
        builder.add_psd_rule(
            PsdCorrectiveRule::new(
                "psd_browDownLeft_noseSneerLeft",
                vec![FacsControl::BrowDownLeft, FacsControl::NoseSneerLeft],
            )
            .with_corrective_blendshape(glabella_scowl, 0.20),
        );

        // Facial joints: 0=Jaw, 1=EyeL, 2=EyeR, 3=UpperLidL, 4=UpperLidR, 5=LipCornerL, 6=LipCornerR, 7=Tongue
        builder.add_joint_drive(JointDriveEntry {
            joint_index: 0,
            source: RigControlSource::Raw(FacsControl::JawOpen),
            translation_delta: Vec3::new(0.0, -0.004, 0.001),
            rotation_euler_delta: Vec3::new(0.45, 0.0, 0.0),
        });
        builder.add_joint_drive(JointDriveEntry {
            joint_index: 0,
            source: RigControlSource::Raw(FacsControl::JawForward),
            translation_delta: Vec3::new(0.0, 0.0, 0.008),
            rotation_euler_delta: Vec3::ZERO,
        });
        builder.add_joint_drive(JointDriveEntry {
            joint_index: 1,
            source: RigControlSource::Raw(FacsControl::EyeLookInLeft),
            translation_delta: Vec3::ZERO,
            rotation_euler_delta: Vec3::new(0.0, -0.35, 0.0),
        });
        builder.add_joint_drive(JointDriveEntry {
            joint_index: 1,
            source: RigControlSource::Raw(FacsControl::EyeLookOutLeft),
            translation_delta: Vec3::ZERO,
            rotation_euler_delta: Vec3::new(0.0, 0.35, 0.0),
        });
        builder.add_joint_drive(JointDriveEntry {
            joint_index: 2,
            source: RigControlSource::Raw(FacsControl::EyeLookInRight),
            translation_delta: Vec3::ZERO,
            rotation_euler_delta: Vec3::new(0.0, 0.35, 0.0),
        });
        builder.add_joint_drive(JointDriveEntry {
            joint_index: 2,
            source: RigControlSource::Raw(FacsControl::EyeLookOutRight),
            translation_delta: Vec3::ZERO,
            rotation_euler_delta: Vec3::new(0.0, -0.35, 0.0),
        });
        builder.add_joint_drive(JointDriveEntry {
            joint_index: 3,
            source: RigControlSource::Raw(FacsControl::EyeBlinkLeft),
            translation_delta: Vec3::new(0.0, -0.009, 0.0),
            rotation_euler_delta: Vec3::new(0.42, 0.0, 0.0),
        });
        builder.add_joint_drive(JointDriveEntry {
            joint_index: 4,
            source: RigControlSource::Raw(FacsControl::EyeBlinkRight),
            translation_delta: Vec3::new(0.0, -0.009, 0.0),
            rotation_euler_delta: Vec3::new(0.42, 0.0, 0.0),
        });
        builder.add_joint_drive(JointDriveEntry {
            joint_index: 5,
            source: RigControlSource::Raw(FacsControl::MouthSmileLeft),
            translation_delta: Vec3::new(-0.008, 0.010, -0.004),
            rotation_euler_delta: Vec3::ZERO,
        });
        builder.add_joint_drive(JointDriveEntry {
            joint_index: 6,
            source: RigControlSource::Raw(FacsControl::MouthSmileRight),
            translation_delta: Vec3::new(0.008, 0.010, -0.004),
            rotation_euler_delta: Vec3::ZERO,
        });
        builder.add_joint_drive(JointDriveEntry {
            joint_index: 7,
            source: RigControlSource::Raw(FacsControl::TongueOut),
            translation_delta: Vec3::new(0.0, -0.002, 0.025),
            rotation_euler_delta: Vec3::ZERO,
        });

        // Conditional wrinkle region maps (Forehead, NasolabialCheek, CrowFeetEye, ChinJaw)
        for &ctrl in &[
            FacsControl::BrowInnerUp,
            FacsControl::BrowOuterUpLeft,
            FacsControl::BrowOuterUpRight,
            FacsControl::BrowDownLeft,
            FacsControl::BrowDownRight,
        ] {
            builder.add_wrinkle_rule(WrinkleDriveRule {
                region: WrinkleRegion::Forehead,
                source: RigControlSource::Raw(ctrl),
                from_value: 0.1,
                to_value: 1.0,
                slope: 0.55,
                cut: -0.055,
            });
        }
        for &ctrl in &[
            FacsControl::MouthSmileLeft,
            FacsControl::MouthSmileRight,
            FacsControl::NoseSneerLeft,
            FacsControl::NoseSneerRight,
        ] {
            builder.add_wrinkle_rule(WrinkleDriveRule {
                region: WrinkleRegion::NasolabialCheek,
                source: RigControlSource::Raw(ctrl),
                from_value: 0.15,
                to_value: 1.0,
                slope: 0.65,
                cut: -0.0975,
            });
        }
        builder.add_wrinkle_rule(WrinkleDriveRule {
            region: WrinkleRegion::NasolabialCheek,
            source: RigControlSource::Psd(0),
            from_value: 0.05,
            to_value: 1.0,
            slope: 0.35,
            cut: 0.0,
        });
        for &ctrl in &[
            FacsControl::EyeSquintLeft,
            FacsControl::EyeSquintRight,
            FacsControl::CheekSquintLeft,
            FacsControl::CheekSquintRight,
        ] {
            builder.add_wrinkle_rule(WrinkleDriveRule {
                region: WrinkleRegion::CrowFeetEye,
                source: RigControlSource::Raw(ctrl),
                from_value: 0.1,
                to_value: 1.0,
                slope: 0.6,
                cut: -0.06,
            });
        }
        for &ctrl in &[
            FacsControl::MouthPucker,
            FacsControl::MouthShrugLower,
            FacsControl::JawOpen,
        ] {
            builder.add_wrinkle_rule(WrinkleDriveRule {
                region: WrinkleRegion::ChinJaw,
                source: RigControlSource::Raw(ctrl),
                from_value: 0.2,
                to_value: 1.0,
                slope: 0.6,
                cut: -0.12,
            });
        }

        builder.build()
    }

    /// Number of PSD corrective rules in this rig.
    #[must_use]
    pub fn psd_count(&self) -> usize {
        self.psd_weights.len()
    }

    /// Number of blendshape output channels.
    #[must_use]
    pub fn blendshape_count(&self) -> usize {
        self.blendshape_count
    }

    /// Names of all blendshape channels.
    #[must_use]
    pub fn blendshape_names(&self) -> &[String] {
        &self.blendshape_names
    }

    /// Names of all PSD rules.
    #[must_use]
    pub fn psd_names(&self) -> &[String] {
        &self.psd_names
    }

    /// Finds a blendshape index by name.
    #[must_use]
    pub fn blendshape_index(&self, name: &str) -> Option<usize> {
        self.blendshape_names.iter().position(|n| n == name)
    }

    #[inline]
    fn sample_source(
        controls: &[f32; FACS_CHANNEL_COUNT],
        psd_weights: &[f32],
        encoded_source: u16,
    ) -> f32 {
        let idx = encoded_source as usize;
        if idx < FACS_CHANNEL_COUNT {
            controls[idx].clamp(0.0, 1.0)
        } else {
            let p_idx = idx - FACS_CHANNEL_COUNT;
            psd_weights.get(p_idx).copied().unwrap_or(0.0)
        }
    }

    /// Evaluates sparse FACS channels into a freshly allocated [`FacialPoseOutput`].
    #[must_use]
    pub fn evaluate_channels(&self, channels: &[FacsChannel]) -> FacialPoseOutput {
        let mut controls = [0.0_f32; FACS_CHANNEL_COUNT];
        for ch in channels {
            controls[ch.control.index()] = ch.weight.clamp(0.0, 1.0);
        }
        self.evaluate(&controls)
    }

    /// Evaluates a 52-channel FACS frame into a freshly allocated [`FacialPoseOutput`].
    #[must_use]
    pub fn evaluate(&self, controls: &[f32; FACS_CHANNEL_COUNT]) -> FacialPoseOutput {
        let mut out = FacialPoseOutput::preallocated_for(self);
        self.evaluate_into(controls, &mut out);
        out
    }

    /// Evaluates a 52-channel FACS frame into `out` with **zero heap allocations**
    /// (provided `out` was constructed via [`FacialPoseOutput::preallocated_for`]).
    pub fn evaluate_into(&self, controls: &[f32; FACS_CHANNEL_COUNT], out: &mut FacialPoseOutput) {
        let num_psds = self.psd_weights.len();
        if out.psd_weights.len() != num_psds {
            out.psd_weights.resize(num_psds, 0.0);
        }
        if out.blendshape_weights.len() != self.blendshape_count {
            out.blendshape_weights.resize(self.blendshape_count, 0.0);
        }
        if out.facial_joint_deltas.len() != self.joint_indices.len() {
            out.facial_joint_deltas = self
                .joint_indices
                .iter()
                .map(|&joint_index| FacialJointDelta {
                    joint_index,
                    translation: Vec3::ZERO,
                    rotation_euler: Vec3::ZERO,
                })
                .collect();
        }

        // 1. Evaluate sparse multiplicative PSD rules
        for p in 0..num_psds {
            let begin = self.psd_offsets[p] as usize;
            let end = self.psd_offsets[p + 1] as usize;
            let mut prod = if begin < end {
                self.psd_weights[p]
            } else {
                0.0
            };
            for &raw_idx in &self.psd_input_indices[begin..end] {
                prod *= controls[raw_idx as usize].clamp(0.0, 1.0);
            }
            out.psd_weights[p] = prod.clamp(0.0, self.psd_max_outputs[p]);
        }

        // 2. Evaluate sparse CSR blendshape matrix
        for row in 0..self.blendshape_count {
            let begin = self.bs_row_offsets[row] as usize;
            let end = self.bs_row_offsets[row + 1] as usize;
            let mut acc = 0.0_f32;
            for i in begin..end {
                let val = Self::sample_source(controls, &out.psd_weights, self.bs_col_sources[i]);
                acc += val * self.bs_weights[i];
            }
            out.blendshape_weights[row] = acc.clamp(0.0, 1.0);
        }

        // 3. Evaluate sparse CSR facial joint deltas
        for (slot, &joint_index) in self.joint_indices.iter().enumerate() {
            let begin = self.joint_row_offsets[slot] as usize;
            let end = self.joint_row_offsets[slot + 1] as usize;
            let mut trans = Vec3::ZERO;
            let mut rot = Vec3::ZERO;
            for i in begin..end {
                let val =
                    Self::sample_source(controls, &out.psd_weights, self.joint_col_sources[i]);
                trans += self.joint_trans_deltas[i] * val;
                rot += self.joint_rot_deltas[i] * val;
            }
            out.facial_joint_deltas[slot] = FacialJointDelta {
                joint_index,
                translation: trans,
                rotation_euler: rot,
            };
        }

        // 4. Evaluate 4 conditional wrinkle region masks
        for region in 0..WRINKLE_REGION_COUNT {
            let begin = self.wrinkle_region_offsets[region] as usize;
            let end = self.wrinkle_region_offsets[region + 1] as usize;
            let mut sum = 0.0_f32;
            for i in begin..end {
                let val = Self::sample_source(controls, &out.psd_weights, self.wrinkle_sources[i]);
                if val >= self.wrinkle_from[i] && val <= self.wrinkle_to[i] {
                    sum += (self.wrinkle_slope[i] * val + self.wrinkle_cut[i]).max(0.0);
                }
            }
            out.wrinkle_region_masks[region] = sum.clamp(0.0, 1.0);
        }
    }
}

/// 15 standard speech viseme / phoneme tokens for coarticulated lip-sync.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PhonemeToken {
    Sil,
    PP,
    FF,
    TH,
    DD,
    KK,
    CH,
    SS,
    NN,
    RR,
    AA,
    EE,
    IH,
    OH,
    OU,
}

impl PhonemeToken {
    /// Articulator dominance weight controlling how strongly a viseme resists vowel bleed.
    #[inline]
    #[must_use]
    pub const fn dominance(self) -> f32 {
        match self {
            Self::Sil => 0.5,
            Self::PP => 1.35, // bilabial closure dominates coarticulation
            Self::FF => 1.25, // labiodental tuck
            Self::OU => 1.15, // strong lip rounding
            Self::OH => 1.05,
            Self::TH | Self::CH | Self::SS => 1.0,
            Self::DD | Self::KK | Self::NN | Self::RR | Self::AA | Self::EE | Self::IH => 0.95,
        }
    }

    /// Canonical FACS mouth target weights for this phoneme at full activation (`1.0`).
    #[must_use]
    pub fn target_facs(self) -> [f32; FACS_CHANNEL_COUNT] {
        let mut c = [0.0_f32; FACS_CHANNEL_COUNT];
        match self {
            Self::Sil => {}
            Self::PP => {
                c[FacsControl::MouthClose.index()] = 0.85;
                c[FacsControl::MouthPressLeft.index()] = 0.70;
                c[FacsControl::MouthPressRight.index()] = 0.70;
                c[FacsControl::MouthRollLower.index()] = 0.25;
                c[FacsControl::MouthRollUpper.index()] = 0.20;
            }
            Self::FF => {
                c[FacsControl::MouthRollLower.index()] = 0.65;
                c[FacsControl::MouthUpperUpLeft.index()] = 0.35;
                c[FacsControl::MouthUpperUpRight.index()] = 0.35;
                c[FacsControl::JawOpen.index()] = 0.12;
            }
            Self::TH => {
                c[FacsControl::JawOpen.index()] = 0.22;
                c[FacsControl::TongueOut.index()] = 0.45;
                c[FacsControl::MouthStretchLeft.index()] = 0.20;
                c[FacsControl::MouthStretchRight.index()] = 0.20;
            }
            Self::DD => {
                c[FacsControl::JawOpen.index()] = 0.28;
                c[FacsControl::MouthUpperUpLeft.index()] = 0.25;
                c[FacsControl::MouthUpperUpRight.index()] = 0.25;
                c[FacsControl::MouthLowerDownLeft.index()] = 0.25;
                c[FacsControl::MouthLowerDownRight.index()] = 0.25;
            }
            Self::KK => {
                c[FacsControl::JawOpen.index()] = 0.35;
                c[FacsControl::MouthStretchLeft.index()] = 0.18;
                c[FacsControl::MouthStretchRight.index()] = 0.18;
            }
            Self::CH => {
                c[FacsControl::MouthFunnel.index()] = 0.60;
                c[FacsControl::JawOpen.index()] = 0.24;
                c[FacsControl::MouthShrugUpper.index()] = 0.25;
            }
            Self::SS => {
                c[FacsControl::JawOpen.index()] = 0.14;
                c[FacsControl::MouthStretchLeft.index()] = 0.45;
                c[FacsControl::MouthStretchRight.index()] = 0.45;
                c[FacsControl::MouthUpperUpLeft.index()] = 0.22;
                c[FacsControl::MouthUpperUpRight.index()] = 0.22;
            }
            Self::NN => {
                c[FacsControl::JawOpen.index()] = 0.18;
                c[FacsControl::MouthClose.index()] = 0.30;
            }
            Self::RR => {
                c[FacsControl::MouthPucker.index()] = 0.45;
                c[FacsControl::MouthFunnel.index()] = 0.35;
                c[FacsControl::JawOpen.index()] = 0.20;
            }
            Self::AA => {
                c[FacsControl::JawOpen.index()] = 0.78;
                c[FacsControl::MouthLowerDownLeft.index()] = 0.45;
                c[FacsControl::MouthLowerDownRight.index()] = 0.45;
            }
            Self::EE => {
                c[FacsControl::JawOpen.index()] = 0.20;
                c[FacsControl::MouthSmileLeft.index()] = 0.50;
                c[FacsControl::MouthSmileRight.index()] = 0.50;
                c[FacsControl::MouthStretchLeft.index()] = 0.55;
                c[FacsControl::MouthStretchRight.index()] = 0.55;
            }
            Self::IH => {
                c[FacsControl::JawOpen.index()] = 0.34;
                c[FacsControl::MouthStretchLeft.index()] = 0.32;
                c[FacsControl::MouthStretchRight.index()] = 0.32;
                c[FacsControl::MouthUpperUpLeft.index()] = 0.20;
                c[FacsControl::MouthUpperUpRight.index()] = 0.20;
            }
            Self::OH => {
                c[FacsControl::JawOpen.index()] = 0.52;
                c[FacsControl::MouthFunnel.index()] = 0.72;
                c[FacsControl::MouthPucker.index()] = 0.35;
            }
            Self::OU => {
                c[FacsControl::JawOpen.index()] = 0.22;
                c[FacsControl::MouthPucker.index()] = 0.85;
                c[FacsControl::MouthFunnel.index()] = 0.45;
            }
        }
        c
    }
}

/// Emotional expression valence overlaid on speech and idle facial rigs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum EmotionValence {
    Neutral,
    Happy,
    Angry,
    Exhausted,
}

/// Time-stamped phoneme token for coarticulated speech curve synthesis.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct TimedPhoneme {
    pub phoneme: PhonemeToken,
    pub start_time: f32,
    pub duration: f32,
    pub stress: f32,
}

impl TimedPhoneme {
    /// Creates a new [`TimedPhoneme`].
    #[must_use]
    pub fn new(phoneme: PhonemeToken, start_time: f32, duration: f32, stress: f32) -> Self {
        Self {
            phoneme,
            start_time,
            duration: duration.max(0.01),
            stress: stress.clamp(0.0, 1.5),
        }
    }
}

/// Tuning parameters for [`PhonemeVisemeCoarticulator`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct CoarticulationConfig {
    /// Window extension before and after each phoneme for overlapping Dominance/Bell blending.
    pub overlap_tail_s: f32,
    pub blink_interval_mean_s: f32,
    pub blink_interval_jitter_s: f32,
    pub blink_duration_s: f32,
    pub saccade_interval_s: f32,
    pub saccade_amplitude: f32,
    pub seed: u64,
}

impl Default for CoarticulationConfig {
    fn default() -> Self {
        Self {
            overlap_tail_s: 0.06,
            blink_interval_mean_s: 3.2,
            blink_interval_jitter_s: 1.0,
            blink_duration_s: 0.16,
            saccade_interval_s: 0.45,
            saccade_amplitude: 0.18,
            seed: 0xFACE_B11C_5A2C_0001,
        }
    }
}

/// Coarticulates timed phonemes, emotional valence, blinks, and eye micro-saccades
/// into smooth 52-channel FACS curves.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PhonemeVisemeCoarticulator {
    pub config: CoarticulationConfig,
    pub emotion: EmotionValence,
    pub emotion_intensity: f32,
    elapsed_s: f32,
    next_blink_s: f32,
    blink_elapsed_s: f32,
    is_blinking: bool,
    blink_count: u32,
    next_saccade_s: f32,
    target_eye_yaw: f32,
    target_eye_pitch: f32,
    current_eye_yaw: f32,
    current_eye_pitch: f32,
    rng_state: u64,
}

impl Default for PhonemeVisemeCoarticulator {
    fn default() -> Self {
        Self::new(CoarticulationConfig::default())
    }
}

impl PhonemeVisemeCoarticulator {
    /// Creates a new [`PhonemeVisemeCoarticulator`].
    #[must_use]
    pub fn new(config: CoarticulationConfig) -> Self {
        let mut rng = config.seed ^ 0xA5A5_5A5A_1234_5678;
        let first_blink = (config.blink_interval_mean_s * 0.5
            + rand_unit_f32(&mut rng) * config.blink_interval_jitter_s)
            .max(0.2);
        Self {
            config,
            emotion: EmotionValence::Neutral,
            emotion_intensity: 1.0,
            elapsed_s: 0.0,
            next_blink_s: first_blink,
            blink_elapsed_s: 0.0,
            is_blinking: false,
            blink_count: 0,
            next_saccade_s: config.saccade_interval_s.max(0.1),
            target_eye_yaw: 0.0,
            target_eye_pitch: 0.0,
            current_eye_yaw: 0.0,
            current_eye_pitch: 0.0,
            rng_state: rng,
        }
    }

    /// Sets active emotional valence and blend strength `[0.0, 1.0]`.
    pub fn set_emotion(&mut self, emotion: EmotionValence, intensity: f32) {
        self.emotion = emotion;
        self.emotion_intensity = intensity.clamp(0.0, 1.0);
    }

    /// Total completed or triggered blinks so far.
    #[must_use]
    pub fn blink_count(&self) -> u32 {
        self.blink_count
    }

    /// Converts plain English text into a clean timed sequence of [`PhonemeToken`]s.
    #[must_use]
    pub fn tokenize_text(
        text: &str,
        start_time: f32,
        phoneme_duration_s: f32,
    ) -> Vec<TimedPhoneme> {
        let dur = phoneme_duration_s.max(0.03);
        let bytes = text.as_bytes();
        let mut out = Vec::new();
        let mut t = start_time;
        let mut i = 0;

        while i < bytes.len() {
            let b0 = bytes[i].to_ascii_lowercase();
            let b1 = bytes.get(i + 1).map(|b| b.to_ascii_lowercase());
            let (tok, advance) = match (b0, b1) {
                (b't', Some(b'h')) => (PhonemeToken::TH, 2),
                (b'c', Some(b'h')) | (b's', Some(b'h')) => (PhonemeToken::CH, 2),
                (b'o', Some(b'o')) | (b'o', Some(b'u')) => (PhonemeToken::OU, 2),
                (b'e', Some(b'e')) | (b'e', Some(b'a')) => (PhonemeToken::EE, 2),
                (b'p', _) | (b'b', _) | (b'm', _) => (PhonemeToken::PP, 1),
                (b'f', _) | (b'v', _) => (PhonemeToken::FF, 1),
                (b'd', _) | (b't', _) => (PhonemeToken::DD, 1),
                (b'k', _) | (b'g', _) | (b'q', _) => (PhonemeToken::KK, 1),
                (b's', _) | (b'z', _) | (b'c', _) => (PhonemeToken::SS, 1),
                (b'n', _) | (b'l', _) => (PhonemeToken::NN, 1),
                (b'r', _) => (PhonemeToken::RR, 1),
                (b'a', _) => (PhonemeToken::AA, 1),
                (b'e', _) => (PhonemeToken::EE, 1),
                (b'i', _) | (b'y', _) => (PhonemeToken::IH, 1),
                (b'o', _) => (PhonemeToken::OH, 1),
                (b'u', _) | (b'w', _) => (PhonemeToken::OU, 1),
                (b' ', _) | (b',', _) | (b'.', _) | (b'!', _) | (b'?', _) => (PhonemeToken::Sil, 1),
                _ => (PhonemeToken::Sil, 1),
            };
            let span = if tok == PhonemeToken::Sil {
                dur * 0.65
            } else {
                dur
            };
            out.push(TimedPhoneme::new(tok, t, span, 1.0));
            t += span;
            i += advance;
        }
        out
    }

    /// Evaluates pure overlapping Dominance/Bell speech viseme curves at `time` without advancing
    /// blink or saccade timers.
    #[must_use]
    pub fn sample_viseme_curve(
        &self,
        time: f32,
        phonemes: &[TimedPhoneme],
    ) -> [f32; FACS_CHANNEL_COUNT] {
        let mut accum = [0.0_f32; FACS_CHANNEL_COUNT];
        let mut total_weight = 0.0_f32;
        let tail = self.config.overlap_tail_s.max(0.0);

        for tp in phonemes {
            let win_start = tp.start_time - tail;
            let win_end = tp.start_time + tp.duration + tail;
            if time < win_start || time > win_end {
                continue;
            }
            let len = (win_end - win_start).max(1e-4);
            let u = ((time - win_start) / len).clamp(0.0, 1.0);
            // C1 raised-cosine bell envelope
            let bell = 0.5 * (1.0 - (TAU * u).cos());
            let w = bell * tp.stress * tp.phoneme.dominance();
            if w <= 1e-6 {
                continue;
            }
            total_weight += w;
            let target = tp.phoneme.target_facs();
            for (dst, src) in accum.iter_mut().zip(target.iter()) {
                *dst += *src * w;
            }
        }

        if total_weight > 1.0 {
            let inv = 1.0 / total_weight;
            for dst in &mut accum {
                *dst = (*dst * inv).clamp(0.0, 1.0);
            }
        } else {
            for dst in &mut accum {
                *dst = dst.clamp(0.0, 1.0);
            }
        }
        accum
    }

    /// Advances internal blink + micro-saccade clocks by `dt`, evaluates coarticulated visemes at
    /// `speech_time`, layers [`EmotionValence`], and returns all 52 FACS channels.
    pub fn step(
        &mut self,
        dt: f32,
        speech_time: f32,
        phonemes: &[TimedPhoneme],
    ) -> [f32; FACS_CHANNEL_COUNT] {
        let safe_dt = dt.max(0.0);
        self.elapsed_s += safe_dt;

        // 1. Speech viseme curves
        let mut out = self.sample_viseme_curve(speech_time, phonemes);

        // 2. Emotional valence layering (attenuating mouth closure during active vowel/jaw opening)
        let k = self.emotion_intensity;
        let speech_mouth_activity = out[FacsControl::JawOpen.index()]
            .max(out[FacsControl::MouthPucker.index()])
            .max(out[FacsControl::MouthFunnel.index()]);
        let mouth_blend = 1.0 - 0.6 * speech_mouth_activity;
        match self.emotion {
            EmotionValence::Neutral => {}
            EmotionValence::Happy => {
                out[FacsControl::MouthSmileLeft.index()] =
                    (out[FacsControl::MouthSmileLeft.index()] + 0.55 * k * mouth_blend).min(1.0);
                out[FacsControl::MouthSmileRight.index()] =
                    (out[FacsControl::MouthSmileRight.index()] + 0.55 * k * mouth_blend).min(1.0);
                out[FacsControl::CheekSquintLeft.index()] =
                    (out[FacsControl::CheekSquintLeft.index()] + 0.40 * k).min(1.0);
                out[FacsControl::CheekSquintRight.index()] =
                    (out[FacsControl::CheekSquintRight.index()] + 0.40 * k).min(1.0);
                out[FacsControl::BrowOuterUpLeft.index()] =
                    (out[FacsControl::BrowOuterUpLeft.index()] + 0.20 * k).min(1.0);
                out[FacsControl::BrowOuterUpRight.index()] =
                    (out[FacsControl::BrowOuterUpRight.index()] + 0.20 * k).min(1.0);
            }
            EmotionValence::Angry => {
                out[FacsControl::BrowDownLeft.index()] =
                    (out[FacsControl::BrowDownLeft.index()] + 0.75 * k).min(1.0);
                out[FacsControl::BrowDownRight.index()] =
                    (out[FacsControl::BrowDownRight.index()] + 0.75 * k).min(1.0);
                out[FacsControl::NoseSneerLeft.index()] =
                    (out[FacsControl::NoseSneerLeft.index()] + 0.45 * k).min(1.0);
                out[FacsControl::NoseSneerRight.index()] =
                    (out[FacsControl::NoseSneerRight.index()] + 0.45 * k).min(1.0);
                out[FacsControl::MouthFrownLeft.index()] =
                    (out[FacsControl::MouthFrownLeft.index()] + 0.35 * k * mouth_blend).min(1.0);
                out[FacsControl::MouthFrownRight.index()] =
                    (out[FacsControl::MouthFrownRight.index()] + 0.35 * k * mouth_blend).min(1.0);
                out[FacsControl::EyeSquintLeft.index()] =
                    (out[FacsControl::EyeSquintLeft.index()] + 0.30 * k).min(1.0);
                out[FacsControl::EyeSquintRight.index()] =
                    (out[FacsControl::EyeSquintRight.index()] + 0.30 * k).min(1.0);
            }
            EmotionValence::Exhausted => {
                out[FacsControl::EyeBlinkLeft.index()] =
                    out[FacsControl::EyeBlinkLeft.index()].max(0.32 * k);
                out[FacsControl::EyeBlinkRight.index()] =
                    out[FacsControl::EyeBlinkRight.index()].max(0.32 * k);
                out[FacsControl::BrowInnerUp.index()] =
                    (out[FacsControl::BrowInnerUp.index()] + 0.35 * k).min(1.0);
                out[FacsControl::JawOpen.index()] = (out[FacsControl::JawOpen.index()]
                    + 0.14 * k * (1.0 - speech_mouth_activity))
                    .min(1.0);
            }
        }

        // 3. Deterministic stochastic blink cadence
        if !self.is_blinking && self.elapsed_s >= self.next_blink_s {
            self.is_blinking = true;
            self.blink_elapsed_s = 0.0;
            self.blink_count += 1;
        }
        let mut blink_weight = 0.0_f32;
        if self.is_blinking {
            self.blink_elapsed_s += safe_dt;
            let dur = self.config.blink_duration_s.max(0.05);
            let u = (self.blink_elapsed_s / dur).clamp(0.0, 1.0);
            // Asymmetric blink: brisk close (first 35%), smooth open (remaining 65%)
            blink_weight = if u < 0.35 {
                quintic_smoothstep(u / 0.35)
            } else {
                1.0 - quintic_smoothstep((u - 0.35) / 0.65)
            };
            if self.blink_elapsed_s >= dur {
                self.is_blinking = false;
                let jitter =
                    rand_signed_f32(&mut self.rng_state) * self.config.blink_interval_jitter_s;
                self.next_blink_s =
                    self.elapsed_s + (self.config.blink_interval_mean_s + jitter).max(0.4);
            }
        }
        out[FacsControl::EyeBlinkLeft.index()] =
            out[FacsControl::EyeBlinkLeft.index()].max(blink_weight);
        out[FacsControl::EyeBlinkRight.index()] =
            out[FacsControl::EyeBlinkRight.index()].max(blink_weight);
        out[FacsControl::CheekSquintLeft.index()] =
            (out[FacsControl::CheekSquintLeft.index()] + blink_weight * 0.15).min(1.0);
        out[FacsControl::CheekSquintRight.index()] =
            (out[FacsControl::CheekSquintRight.index()] + blink_weight * 0.15).min(1.0);

        // 4. Micro-saccade conjugate eye jitter
        if self.elapsed_s >= self.next_saccade_s {
            let amp = self.config.saccade_amplitude.clamp(0.0, 1.0);
            self.target_eye_yaw = rand_signed_f32(&mut self.rng_state) * amp;
            self.target_eye_pitch = rand_signed_f32(&mut self.rng_state) * amp * 0.65;
            let interval = self.config.saccade_interval_s.max(0.08);
            self.next_saccade_s =
                self.elapsed_s + interval * (0.5 + rand_unit_f32(&mut self.rng_state));
        }
        let saccade_alpha = if safe_dt > 0.0 {
            1.0 - (-24.0 * safe_dt).exp()
        } else {
            0.0
        };
        self.current_eye_yaw += (self.target_eye_yaw - self.current_eye_yaw) * saccade_alpha;
        self.current_eye_pitch += (self.target_eye_pitch - self.current_eye_pitch) * saccade_alpha;

        if self.current_eye_yaw >= 0.0 {
            out[FacsControl::EyeLookOutLeft.index()] = self.current_eye_yaw;
            out[FacsControl::EyeLookInRight.index()] = self.current_eye_yaw;
        } else {
            out[FacsControl::EyeLookInLeft.index()] = -self.current_eye_yaw;
            out[FacsControl::EyeLookOutRight.index()] = -self.current_eye_yaw;
        }
        if self.current_eye_pitch >= 0.0 {
            out[FacsControl::EyeLookUpLeft.index()] = self.current_eye_pitch;
            out[FacsControl::EyeLookUpRight.index()] = self.current_eye_pitch;
        } else {
            out[FacsControl::EyeLookDownLeft.index()] = -self.current_eye_pitch;
            out[FacsControl::EyeLookDownRight.index()] = -self.current_eye_pitch;
        }

        for v in &mut out {
            *v = v.clamp(0.0, 1.0);
        }
        out
    }
}

// ============================================================================
// 2. Compact NeuralMorphDeformer (Mirrors UE 5.9 UNeuralMorphModel)
// ============================================================================

/// Hidden-layer non-linearity supported by [`NeuralMorphDeformer`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ActivationKind {
    ReLU,
    SiLU,
}

impl ActivationKind {
    #[inline]
    #[must_use]
    pub fn apply(self, x: f32) -> f32 {
        match self {
            Self::ReLU => x.max(0.0),
            Self::SiLU => x / (1.0 + (-x).exp()),
        }
    }
}

/// Errors returned while constructing or evaluating a [`NeuralMorphDeformer`].
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum NeuralMorphError {
    #[error(
        "neural morph dimensions must be non-zero (in={input_dim}, hidden={hidden_dim}, out={output_dim})"
    )]
    ZeroDimension {
        input_dim: usize,
        hidden_dim: usize,
        output_dim: usize,
    },
    #[error("buffer '{field}' length mismatch: expected {expected}, got {actual}")]
    BufferSizeMismatch {
        field: &'static str,
        expected: usize,
        actual: usize,
    },
}

/// Lightweight 2-layer MLP (`joint_angles -> hidden_latent -> morph_target_weights`)
/// with deterministic flat `f32` storage and WGSL staging export.
///
/// Mirrors `UNeuralMorphModel` & `UNeuralMorphNetwork` (`NeuralMorphModel.h`, `NeuralMorphNetwork.h`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NeuralMorphDeformer {
    pub input_dim: usize,
    pub hidden_dim: usize,
    pub output_dim: usize,
    pub hidden_activation: ActivationKind,
    pub input_means: Vec<f32>,
    pub input_stds: Vec<f32>,
    pub weights_hidden: Vec<f32>,
    pub biases_hidden: Vec<f32>,
    pub weights_out: Vec<f32>,
    pub biases_out: Vec<f32>,
    pub output_clamp: Option<(f32, f32)>,
}

impl NeuralMorphDeformer {
    /// Validates layer buffer sizes and creates a [`NeuralMorphDeformer`].
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        input_dim: usize,
        hidden_dim: usize,
        output_dim: usize,
        hidden_activation: ActivationKind,
        input_means: Vec<f32>,
        input_stds: Vec<f32>,
        weights_hidden: Vec<f32>,
        biases_hidden: Vec<f32>,
        weights_out: Vec<f32>,
        biases_out: Vec<f32>,
        output_clamp: Option<(f32, f32)>,
    ) -> Result<Self, NeuralMorphError> {
        if input_dim == 0 || hidden_dim == 0 || output_dim == 0 {
            return Err(NeuralMorphError::ZeroDimension {
                input_dim,
                hidden_dim,
                output_dim,
            });
        }
        let check = |field: &'static str, expected: usize, actual: usize| {
            if actual != expected {
                Err(NeuralMorphError::BufferSizeMismatch {
                    field,
                    expected,
                    actual,
                })
            } else {
                Ok(())
            }
        };
        check("input_means", input_dim, input_means.len())?;
        check("input_stds", input_dim, input_stds.len())?;
        check(
            "weights_hidden",
            hidden_dim * input_dim,
            weights_hidden.len(),
        )?;
        check("biases_hidden", hidden_dim, biases_hidden.len())?;
        check("weights_out", output_dim * hidden_dim, weights_out.len())?;
        check("biases_out", output_dim, biases_out.len())?;

        Ok(Self {
            input_dim,
            hidden_dim,
            output_dim,
            hidden_activation,
            input_means,
            input_stds,
            weights_hidden,
            biases_hidden,
            weights_out,
            biases_out,
            output_clamp,
        })
    }

    /// Creates a deterministic zero-initialized network with unit input stds.
    pub fn zero_initialized(
        input_dim: usize,
        hidden_dim: usize,
        output_dim: usize,
        hidden_activation: ActivationKind,
    ) -> Result<Self, NeuralMorphError> {
        Self::new(
            input_dim,
            hidden_dim,
            output_dim,
            hidden_activation,
            vec![0.0; input_dim],
            vec![1.0; input_dim],
            vec![0.0; hidden_dim * input_dim],
            vec![0.0; hidden_dim],
            vec![0.0; output_dim * hidden_dim],
            vec![0.0; output_dim],
            None,
        )
    }

    /// Total memory footprint in bytes (struct header + contiguous `f32` parameter arrays).
    #[must_use]
    pub fn byte_footprint(&self) -> usize {
        let float_count = self.input_means.len()
            + self.input_stds.len()
            + self.weights_hidden.len()
            + self.biases_hidden.len()
            + self.weights_out.len()
            + self.biases_out.len();
        std::mem::size_of::<Self>() + float_count * std::mem::size_of::<f32>()
    }

    /// Packs network parameters into a flat `f32` buffer ready for WGSL storage upload:
    /// `[input_dim, hidden_dim, output_dim, activation_id, means..., stds..., w1..., b1..., w2..., b2...]`.
    #[must_use]
    pub fn pack_wgsl_uniform_floats(&self) -> Vec<f32> {
        let mut buf = Vec::with_capacity(
            4 + self.input_means.len()
                + self.input_stds.len()
                + self.weights_hidden.len()
                + self.biases_hidden.len()
                + self.weights_out.len()
                + self.biases_out.len(),
        );
        buf.push(self.input_dim as f32);
        buf.push(self.hidden_dim as f32);
        buf.push(self.output_dim as f32);
        buf.push(match self.hidden_activation {
            ActivationKind::ReLU => 0.0,
            ActivationKind::SiLU => 1.0,
        });
        buf.extend_from_slice(&self.input_means);
        buf.extend_from_slice(&self.input_stds);
        buf.extend_from_slice(&self.weights_hidden);
        buf.extend_from_slice(&self.biases_hidden);
        buf.extend_from_slice(&self.weights_out);
        buf.extend_from_slice(&self.biases_out);
        buf
    }

    /// Zero-allocation deterministic CPU forward pass writing into `out_morph_weights`.
    pub fn infer_into(
        &self,
        joint_angles: &[f32],
        hidden_scratch: &mut [f32],
        out_morph_weights: &mut [f32],
    ) -> Result<(), NeuralMorphError> {
        if joint_angles.len() != self.input_dim {
            return Err(NeuralMorphError::BufferSizeMismatch {
                field: "joint_angles",
                expected: self.input_dim,
                actual: joint_angles.len(),
            });
        }
        if hidden_scratch.len() != self.hidden_dim {
            return Err(NeuralMorphError::BufferSizeMismatch {
                field: "hidden_scratch",
                expected: self.hidden_dim,
                actual: hidden_scratch.len(),
            });
        }
        if out_morph_weights.len() != self.output_dim {
            return Err(NeuralMorphError::BufferSizeMismatch {
                field: "out_morph_weights",
                expected: self.output_dim,
                actual: out_morph_weights.len(),
            });
        }

        // Layer 1: normalized input -> hidden latent
        for (h, hidden_out) in hidden_scratch.iter_mut().enumerate() {
            let row = &self.weights_hidden[h * self.input_dim..(h + 1) * self.input_dim];
            let mut sum = self.biases_hidden[h];
            for (((&angle, &mean), &std_dev), &w) in joint_angles
                .iter()
                .zip(self.input_means.iter())
                .zip(self.input_stds.iter())
                .zip(row.iter())
            {
                let norm_in = if std_dev.abs() > 1e-6 {
                    (angle - mean) / std_dev
                } else {
                    angle - mean
                };
                sum += w * norm_in;
            }
            *hidden_out = self.hidden_activation.apply(sum);
        }

        // Layer 2: hidden latent -> morph target weights
        for (o, morph_out) in out_morph_weights.iter_mut().enumerate() {
            let row = &self.weights_out[o * self.hidden_dim..(o + 1) * self.hidden_dim];
            let mut sum = self.biases_out[o];
            for (&h_val, &w) in hidden_scratch.iter().zip(row.iter()) {
                sum += w * h_val;
            }
            if let Some((min_v, max_v)) = self.output_clamp {
                sum = sum.clamp(min_v, max_v);
            }
            *morph_out = sum;
        }
        Ok(())
    }

    /// Convenience inference allocating output and temporary hidden vectors.
    pub fn infer(&self, joint_angles: &[f32]) -> Result<Vec<f32>, NeuralMorphError> {
        let mut hidden = vec![0.0_f32; self.hidden_dim];
        let mut out = vec![0.0_f32; self.output_dim];
        self.infer_into(joint_angles, &mut hidden, &mut out)?;
        Ok(out)
    }
}

// ============================================================================
// 3. Synchronized Multi-Actor ContextualAnimScene & Warp Alignment
// ============================================================================

/// Role of a participant bound inside a [`ContextualAnimScene`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum ContextualRole {
    Initiator,
    Target,
    Prop,
}

/// Rigid 3D transform (`position` + unit `rotation`) for synchronized scene alignment.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ContextualTransform {
    pub position: Vec3,
    pub rotation: Quat,
}

impl Default for ContextualTransform {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl ContextualTransform {
    /// Identity rigid transform (`Vec3::ZERO`, `Quat::IDENTITY`).
    pub const IDENTITY: Self = Self {
        position: Vec3::ZERO,
        rotation: Quat::IDENTITY,
    };

    /// Creates a rigid transform from translation and yaw radians about Y-up.
    #[must_use]
    pub fn from_pos_yaw(position: Vec3, yaw_rad: f32) -> Self {
        Self {
            position,
            rotation: safe_normalize_quat(Quat::from_rotation_y(yaw_rad)),
        }
    }

    /// Transforms a child local transform into world/parent coordinates (`self * child`).
    #[must_use]
    pub fn mul_transform(self, child: Self) -> Self {
        let r_self = safe_normalize_quat(self.rotation);
        let r_child = safe_normalize_quat(child.rotation);
        Self {
            position: self.position + r_self * child.position,
            rotation: safe_normalize_quat(r_self * r_child),
        }
    }

    /// Computes shortest-arc interpolated transform using normalized rotation slerp.
    #[must_use]
    pub fn slerp(self, other: Self, t: f32) -> Self {
        let u = t.clamp(0.0, 1.0);
        Self {
            position: self.position.lerp(other.position, u),
            rotation: shortest_arc_slerp(self.rotation, other.rotation, u),
        }
    }

    /// Local forward vector (`+Z` in Foreplay/Bevy right-handed Y-up convention).
    #[must_use]
    pub fn forward(self) -> Vec3 {
        safe_normalize_quat(self.rotation) * Vec3::Z
    }
}

/// Live actor snapshot passed into contextual selection queries.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ContextualBindingContext {
    pub actor_id: u64,
    pub role: ContextualRole,
    pub transform: ContextualTransform,
    pub velocity: Vec3,
    pub tags: Vec<String>,
}

/// Distance, angular cone, and gameplay-tag gating for triggering a [`ContextualAnimScene`].
///
/// Mirrors `UContextualAnimSelectionCriterion` (`ContextualAnimSelectionCriterion.h`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ContextualSelectionCriterion {
    pub min_distance: f32,
    pub max_distance: f32,
    pub distance_2d_only: bool,
    /// Maximum cone half-angle in radians (`PI` = omnidirectional).
    pub cone_half_angle_rad: f32,
    pub cone_offset_yaw_rad: f32,
    /// If true, cone is anchored on Target facing outward toward Initiator (`FromPrimary`).
    /// If false, cone is anchored on Initiator facing toward Target (`ToPrimary`).
    pub cone_from_target: bool,
    pub required_initiator_tags: Vec<String>,
    pub required_target_tags: Vec<String>,
}

impl Default for ContextualSelectionCriterion {
    fn default() -> Self {
        Self {
            min_distance: 0.2,
            max_distance: 3.0,
            distance_2d_only: true,
            cone_half_angle_rad: PI * 0.4,
            cone_offset_yaw_rad: 0.0,
            cone_from_target: false,
            required_initiator_tags: Vec::new(),
            required_target_tags: Vec::new(),
        }
    }
}

impl ContextualSelectionCriterion {
    /// Returns `Some(score)` in `(0.0, 1.0]` when all tag, distance, and cone criteria pass.
    #[must_use]
    pub fn evaluate_score(
        &self,
        initiator: &ContextualBindingContext,
        target: &ContextualBindingContext,
    ) -> Option<f32> {
        for tag in &self.required_initiator_tags {
            if !initiator.tags.iter().any(|t| t == tag) {
                return None;
            }
        }
        for tag in &self.required_target_tags {
            if !target.tags.iter().any(|t| t == tag) {
                return None;
            }
        }

        let delta = target.transform.position - initiator.transform.position;
        let dist = if self.distance_2d_only {
            Vec2::new(delta.x, delta.z).length()
        } else {
            delta.length()
        };
        if dist < self.min_distance || dist > self.max_distance {
            return None;
        }

        let dir_xz = if self.cone_from_target {
            Vec3::new(-delta.x, 0.0, -delta.z)
        } else {
            Vec3::new(delta.x, 0.0, delta.z)
        };
        let cone_score = if dir_xz.length_squared() > 1e-8 {
            let dir_norm = dir_xz.normalize();
            let base_rot = if self.cone_from_target {
                target.transform.rotation
            } else {
                initiator.transform.rotation
            };
            let rotated_fwd =
                safe_normalize_quat(Quat::from_rotation_y(self.cone_offset_yaw_rad) * base_rot)
                    * Vec3::Z;
            let fwd_xz = Vec3::new(rotated_fwd.x, 0.0, rotated_fwd.z).normalize_or_zero();
            let cos_ang = fwd_xz.dot(dir_norm).clamp(-1.0, 1.0);
            let min_cos = self.cone_half_angle_rad.clamp(0.0, PI).cos();
            if cos_ang + 1e-5 < min_cos {
                return None;
            }
            ((cos_ang + 1.0) * 0.5).clamp(0.0, 1.0)
        } else {
            1.0
        };

        let dist_span = (self.max_distance - self.min_distance).max(1e-4);
        let dist_score = 1.0 - ((dist - self.min_distance) / dist_span).clamp(0.0, 1.0);
        Some((0.5 * dist_score + 0.5 * cone_score).max(1e-3))
    }
}

/// Root-motion warp track converging an initiator smoothly onto a moving or stationary `SyncPoint`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ContextualWarpTrack {
    pub warp_start_time: f32,
    pub sync_time: f32,
    /// Target-local offset at `sync_time` (the exact `SyncPoint` relative to the Target actor).
    pub sync_offset_in_target_space: ContextualTransform,
    /// Tangent scale applied to entry velocity during cubic Hermite trajectory blending.
    pub entry_tangent_scale: f32,
    /// Target-local velocity into the sync point (`Vec3::ZERO` for crisp planted contact).
    pub sync_approach_velocity_local: Vec3,
}

impl ContextualWarpTrack {
    /// Evaluates the warped initiator world transform and normalized blend weight `alpha` at `time`.
    ///
    /// Uses a C1 cubic Hermite trajectory on position and hemisphere-aligned shortest-arc `Quat::slerp`
    /// eased with [`quintic_smoothstep`] over `[warp_start_time, sync_time]`.
    #[must_use]
    pub fn evaluate(
        &self,
        time: f32,
        initiator_entry: ContextualTransform,
        initiator_entry_vel: Vec3,
        target_live_world: ContextualTransform,
        target_live_vel: Vec3,
    ) -> (ContextualTransform, f32) {
        let sync_world = target_live_world.mul_transform(self.sync_offset_in_target_space);
        let window = self.sync_time - self.warp_start_time;
        if time <= self.warp_start_time && window > 1e-6 {
            return (initiator_entry, 0.0);
        }
        if time >= self.sync_time || window <= 1e-6 {
            return (sync_world, 1.0);
        }

        let u = ((time - self.warp_start_time) / window).clamp(0.0, 1.0);
        let u2 = u * u;
        let u3 = u2 * u;

        let h00 = 2.0 * u3 - 3.0 * u2 + 1.0;
        let h10 = u3 - 2.0 * u2 + u;
        let h01 = -2.0 * u3 + 3.0 * u2;
        let h11 = u3 - u2;

        let m0 = initiator_entry_vel * (window * self.entry_tangent_scale);
        let m1 = (target_live_vel + target_live_world.rotation * self.sync_approach_velocity_local)
            * window;

        let pos = initiator_entry.position * h00 + m0 * h10 + sync_world.position * h01 + m1 * h11;
        let rot_alpha = quintic_smoothstep(u);
        let rot = shortest_arc_slerp(initiator_entry.rotation, sync_world.rotation, rot_alpha);

        (
            ContextualTransform {
                position: pos,
                rotation: rot,
            },
            u,
        )
    }
}

/// Cross-actor IK hand or prop alignment target active across `[start_time, end_time]`.
///
/// Mirrors `FContextualAnimIKTargetDefinition` & `FContextualAnimIKTarget`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct IkContactTarget {
    pub goal_name: String,
    pub source_role: ContextualRole,
    pub target_role: ContextualRole,
    pub target_socket_local: ContextualTransform,
    pub start_time: f32,
    pub end_time: f32,
    pub blend_in_s: f32,
    pub blend_out_s: f32,
}

impl IkContactTarget {
    /// Evaluates the smooth IK blend alpha at `time`.
    #[must_use]
    pub fn alpha_at(&self, time: f32) -> f32 {
        if time < self.start_time || time > self.end_time || self.end_time <= self.start_time {
            return 0.0;
        }
        let fade_in = if self.blend_in_s > 1e-5 {
            quintic_smoothstep((time - self.start_time) / self.blend_in_s)
        } else {
            1.0
        };
        let fade_out = if self.blend_out_s > 1e-5 {
            quintic_smoothstep((self.end_time - time) / self.blend_out_s)
        } else {
            1.0
        };
        fade_in.min(fade_out).clamp(0.0, 1.0)
    }
}

/// Evaluated world-space IK contact goal for a single limb/socket.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ResolvedIkContact {
    pub goal_name: String,
    pub source_role: ContextualRole,
    pub alpha: f32,
    pub world_transform: ContextualTransform,
}

/// Frame evaluation output for [`ContextualAnimScene::evaluate_at_time`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ContextualSceneEval {
    pub normalized_time: f32,
    pub warp_alpha: f32,
    pub is_synced: bool,
    pub initiator_world: ContextualTransform,
    pub target_world: ContextualTransform,
    pub prop_world: Option<ContextualTransform>,
    pub ik_contacts: Vec<ResolvedIkContact>,
}

/// Multi-role synchronized contextual interaction asset & evaluator.
///
/// Mirrors `UContextualAnimSceneAsset` (`ContextualAnimSceneAsset.h`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ContextualAnimScene {
    pub name: String,
    pub interaction_tag: String,
    pub duration: f32,
    pub roles: Vec<ContextualRole>,
    pub criterion: ContextualSelectionCriterion,
    pub warp_track: ContextualWarpTrack,
    pub prop_sync_local: Option<ContextualTransform>,
    pub ik_contacts: Vec<IkContactTarget>,
}

impl ContextualAnimScene {
    /// Checks whether `initiator` and `target` satisfy selection criteria, returning the match score.
    #[must_use]
    pub fn can_start(
        &self,
        initiator: &ContextualBindingContext,
        target: &ContextualBindingContext,
    ) -> Option<f32> {
        self.criterion.evaluate_score(initiator, target)
    }

    /// Evaluates synchronized world transforms for all bound roles (`Initiator`, `Target`, optional `Prop`)
    /// and resolves active cross-actor [`IkContactTarget`]s at `time`.
    #[must_use]
    pub fn evaluate_at_time(
        &self,
        time: f32,
        initiator_entry: ContextualTransform,
        initiator_entry_vel: Vec3,
        target_live_world: ContextualTransform,
        target_live_vel: Vec3,
        prop_override_world: Option<ContextualTransform>,
    ) -> ContextualSceneEval {
        let clamped_t = time.clamp(0.0, self.duration.max(1e-4));
        let (initiator_world, warp_alpha) = self.warp_track.evaluate(
            clamped_t,
            initiator_entry,
            initiator_entry_vel,
            target_live_world,
            target_live_vel,
        );
        let prop_world = prop_override_world.or_else(|| {
            self.prop_sync_local
                .map(|local| target_live_world.mul_transform(local))
        });

        let mut ik_contacts = Vec::with_capacity(self.ik_contacts.len());
        for contact in &self.ik_contacts {
            let alpha = contact.alpha_at(clamped_t);
            if alpha <= 0.0 {
                continue;
            }
            let base = match contact.target_role {
                ContextualRole::Initiator => Some(initiator_world),
                ContextualRole::Target => Some(target_live_world),
                ContextualRole::Prop => prop_world,
            };
            if let Some(target_tx) = base {
                ik_contacts.push(ResolvedIkContact {
                    goal_name: contact.goal_name.clone(),
                    source_role: contact.source_role,
                    alpha,
                    world_transform: target_tx.mul_transform(contact.target_socket_local),
                });
            }
        }

        ContextualSceneEval {
            normalized_time: (clamped_t / self.duration.max(1e-4)).clamp(0.0, 1.0),
            warp_alpha,
            is_synced: clamped_t >= self.warp_track.sync_time,
            initiator_world,
            target_world: target_live_world,
            prop_world,
            ik_contacts,
        }
    }
}

// ============================================================================
// 4. Procedural N-Legged MultiLegLocomotor (Mirrors UE 5.9 FLocomotor)
// ============================================================================

/// Built-in skeletal rig leg topologies for [`MultiLegLocomotor`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum RigPreset {
    Biped,
    QuadrupedHorse,
    HexapodInsect,
    OctopodSpider,
    QuadMech,
}

/// Gait phase scheduling and support-lock discipline for [`MultiLegLocomotor`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum GaitSchedule {
    /// Staggered ripple wave; guarantees at most 1 leg lifts in any contralateral pair
    /// and preserves continuous multi-leg support.
    WalkRipple,
    /// Diagonal pair trot (`(FL+RR)` vs `(FR+RL)`); contralateral partners never lift together.
    TrotDiagonal,
    /// High-speed bounding gait pairing front vs rear limbs.
    GallopBound,
    /// Alternating tetrapod (8-leg) / tripod (6-leg) / diagonal (4-leg) support groups:
    /// opposing support groups NEVER lift simultaneously.
    ArachnidAlternatingTetrapod,
}

/// Abstract ground-contact height and surface-normal query for [`MultiLegLocomotor`].
pub trait GroundContactQuery {
    /// Samples ground height `y` and outward surface normal at `(world_pos.x, world_pos.z)`.
    fn sample_ground(&self, world_pos: Vec3) -> (f32, Vec3);
}

/// Flat horizontal ground plane query (`y = height_y`, `normal = +Y`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct FlatGround {
    pub height_y: f32,
}

impl Default for FlatGround {
    fn default() -> Self {
        Self { height_y: 0.0 }
    }
}

impl GroundContactQuery for FlatGround {
    fn sample_ground(&self, _world_pos: Vec3) -> (f32, Vec3) {
        (self.height_y, Vec3::Y)
    }
}

/// Infinite tilted ground plane passing through `origin` with unit `normal`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SlopedGround {
    pub origin: Vec3,
    pub normal: Vec3,
}

impl GroundContactQuery for SlopedGround {
    fn sample_ground(&self, world_pos: Vec3) -> (f32, Vec3) {
        let n = self.normal.normalize_or_zero();
        let ny = if n.y.abs() > 1e-4 { n.y } else { 1.0 };
        let y = self.origin.y
            - (n.x * (world_pos.x - self.origin.x) + n.z * (world_pos.z - self.origin.z)) / ny;
        (y, n)
    }
}

/// Static configuration for a single leg in [`MultiLegLocomotor`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LegConfig {
    pub name: String,
    pub rest_offset_local: Vec3,
    pub contralateral_partner: Option<usize>,
    /// Alternating support group (`0` or `1`) used by diagonal/tripod/tetrapod schedules.
    pub support_group: u8,
    /// Normalized gait phase offset in `[0.0, 1.0)`.
    pub phase_offset: f32,
    pub collision_radius: f32,
}

/// Live runtime state of an individual procedural leg.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct LegState {
    pub planted_world: Vec3,
    pub swing_start_world: Vec3,
    pub target_world: Vec3,
    pub current_world: Vec3,
    pub ground_normal: Vec3,
    pub phase: f32,
    pub swing_progress: f32,
    pub in_swing: bool,
    pub stride_error: f32,
}

/// Tuning parameters for [`MultiLegLocomotor`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct MultiLegLocomotorConfig {
    pub gait: GaitSchedule,
    pub cycle_frequency_hz: f32,
    pub stride_threshold: f32,
    pub step_height: f32,
    pub swing_duration_s: f32,
    pub velocity_lead_prediction_s: f32,
    pub body_height_offset: f32,
    pub orient_pitch_weight: f32,
    pub orient_roll_weight: f32,
    pub use_cycloid_arc: bool,
}

impl Default for MultiLegLocomotorConfig {
    fn default() -> Self {
        Self {
            gait: GaitSchedule::WalkRipple,
            cycle_frequency_hz: 1.4,
            stride_threshold: 0.16,
            step_height: 0.14,
            swing_duration_s: 0.22,
            velocity_lead_prediction_s: 0.18,
            body_height_offset: 0.80,
            orient_pitch_weight: 0.70,
            orient_roll_weight: 0.70,
            use_cycloid_arc: true,
        }
    }
}

/// Per-frame summary produced by [`MultiLegLocomotor::step`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct LocomotorStepReport {
    pub body_position: Vec3,
    pub body_rotation: Quat,
    pub support_centroid: Vec3,
    pub com_stability_margin: f32,
    pub planted_count: usize,
    pub swinging_count: usize,
}

/// Procedural N-legged stepping gait generator with contralateral/support-polygon stability.
///
/// Mirrors `FLocomotor` (`LocomotorCore.h`), adding strict `can_lift_foot` contralateral and
/// support-group safety locks so opposing legs never lift simultaneously during walk or arachnid gaits.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MultiLegLocomotor {
    pub config: MultiLegLocomotorConfig,
    pub leg_configs: Vec<LegConfig>,
    pub leg_states: Vec<LegState>,
    pub body_position: Vec3,
    pub body_rotation: Quat,
    pub global_phase: f32,
}

impl MultiLegLocomotor {
    /// Generates standard leg layouts for a [`RigPreset`] and [`GaitSchedule`].
    #[must_use]
    pub fn preset_legs(preset: RigPreset, gait: GaitSchedule) -> Vec<LegConfig> {
        let mut legs = match preset {
            RigPreset::Biped => vec![
                LegConfig {
                    name: "LeftFoot".into(),
                    rest_offset_local: Vec3::new(-0.14, 0.0, 0.0),
                    contralateral_partner: Some(1),
                    support_group: 0,
                    phase_offset: 0.0,
                    collision_radius: 0.10,
                },
                LegConfig {
                    name: "RightFoot".into(),
                    rest_offset_local: Vec3::new(0.14, 0.0, 0.0),
                    contralateral_partner: Some(0),
                    support_group: 1,
                    phase_offset: 0.5,
                    collision_radius: 0.10,
                },
            ],
            RigPreset::QuadrupedHorse => vec![
                LegConfig {
                    name: "FrontLeft".into(),
                    rest_offset_local: Vec3::new(-0.24, 0.0, 0.65),
                    contralateral_partner: Some(1),
                    support_group: 0,
                    phase_offset: 0.0,
                    collision_radius: 0.10,
                },
                LegConfig {
                    name: "FrontRight".into(),
                    rest_offset_local: Vec3::new(0.24, 0.0, 0.65),
                    contralateral_partner: Some(0),
                    support_group: 1,
                    phase_offset: 0.5,
                    collision_radius: 0.10,
                },
                LegConfig {
                    name: "RearLeft".into(),
                    rest_offset_local: Vec3::new(-0.24, 0.0, -0.65),
                    contralateral_partner: Some(3),
                    support_group: 1,
                    phase_offset: 0.75,
                    collision_radius: 0.10,
                },
                LegConfig {
                    name: "RearRight".into(),
                    rest_offset_local: Vec3::new(0.24, 0.0, -0.65),
                    contralateral_partner: Some(2),
                    support_group: 0,
                    phase_offset: 0.25,
                    collision_radius: 0.10,
                },
            ],
            RigPreset::QuadMech => vec![
                LegConfig {
                    name: "FrontLeft".into(),
                    rest_offset_local: Vec3::new(-0.75, 0.0, 0.75),
                    contralateral_partner: Some(1),
                    support_group: 0,
                    phase_offset: 0.0,
                    collision_radius: 0.18,
                },
                LegConfig {
                    name: "FrontRight".into(),
                    rest_offset_local: Vec3::new(0.75, 0.0, 0.75),
                    contralateral_partner: Some(0),
                    support_group: 1,
                    phase_offset: 0.5,
                    collision_radius: 0.18,
                },
                LegConfig {
                    name: "RearLeft".into(),
                    rest_offset_local: Vec3::new(-0.75, 0.0, -0.75),
                    contralateral_partner: Some(3),
                    support_group: 1,
                    phase_offset: 0.75,
                    collision_radius: 0.18,
                },
                LegConfig {
                    name: "RearRight".into(),
                    rest_offset_local: Vec3::new(0.75, 0.0, -0.75),
                    contralateral_partner: Some(2),
                    support_group: 0,
                    phase_offset: 0.25,
                    collision_radius: 0.18,
                },
            ],
            RigPreset::HexapodInsect => {
                // 3 pairs: Front (0,1), Mid (2,3), Rear (4,5); alternating tripod {0, 3, 4} vs {1, 2, 5}
                let zs = [0.55, 0.0, -0.55];
                let mut out = Vec::with_capacity(6);
                for (pair_idx, &z) in zs.iter().enumerate() {
                    let left_idx = pair_idx * 2;
                    let right_idx = left_idx + 1;
                    let left_group = (pair_idx % 2) as u8;
                    let right_group = 1 - left_group;
                    out.push(LegConfig {
                        name: format!("Left_{}", pair_idx + 1),
                        rest_offset_local: Vec3::new(-0.55, 0.0, z),
                        contralateral_partner: Some(right_idx),
                        support_group: left_group,
                        phase_offset: if left_group == 0 {
                            0.0 + (pair_idx as f32) * 0.06
                        } else {
                            0.5 + (pair_idx as f32) * 0.06
                        },
                        collision_radius: 0.08,
                    });
                    out.push(LegConfig {
                        name: format!("Right_{}", pair_idx + 1),
                        rest_offset_local: Vec3::new(0.55, 0.0, z),
                        contralateral_partner: Some(left_idx),
                        support_group: right_group,
                        phase_offset: if right_group == 0 {
                            0.0 + (pair_idx as f32) * 0.06
                        } else {
                            0.5 + (pair_idx as f32) * 0.06
                        },
                        collision_radius: 0.08,
                    });
                }
                out
            }
            RigPreset::OctopodSpider => {
                // 4 pairs: L1..L4, R1..R4; alternating tetrapod {L1, R2, L3, R4} vs {R1, L2, R3, L4}
                let zs = [0.65, 0.22, -0.22, -0.65];
                let xs = [0.55, 0.72, 0.72, 0.55];
                let mut out = Vec::with_capacity(8);
                for pair_idx in 0..4 {
                    let left_idx = pair_idx * 2;
                    let right_idx = left_idx + 1;
                    let left_group = (pair_idx % 2) as u8;
                    let right_group = 1 - left_group;
                    out.push(LegConfig {
                        name: format!("L{}", pair_idx + 1),
                        rest_offset_local: Vec3::new(-xs[pair_idx], 0.0, zs[pair_idx]),
                        contralateral_partner: Some(right_idx),
                        support_group: left_group,
                        phase_offset: if left_group == 0 { 0.0 } else { 0.5 },
                        collision_radius: 0.07,
                    });
                    out.push(LegConfig {
                        name: format!("R{}", pair_idx + 1),
                        rest_offset_local: Vec3::new(xs[pair_idx], 0.0, zs[pair_idx]),
                        contralateral_partner: Some(left_idx),
                        support_group: right_group,
                        phase_offset: if right_group == 0 { 0.0 } else { 0.5 },
                        collision_radius: 0.07,
                    });
                }
                out
            }
        };

        // Refine phase offsets for the requested GaitSchedule
        let n = legs.len().max(1);
        match gait {
            GaitSchedule::WalkRipple => {
                if n == 4 {
                    // Classic 4-beat lateral sequence walk: RL(0.0) -> FL(0.25) -> RR(0.5) -> FR(0.75)
                    let order = [0.25_f32, 0.75, 0.0, 0.5];
                    for (leg, &ph) in legs.iter_mut().zip(order.iter()) {
                        leg.phase_offset = ph;
                    }
                } else {
                    for (idx, leg) in legs.iter_mut().enumerate() {
                        leg.phase_offset = (idx as f32 / n as f32).rem_euclid(1.0);
                    }
                }
            }
            GaitSchedule::TrotDiagonal | GaitSchedule::ArachnidAlternatingTetrapod => {
                for leg in &mut legs {
                    leg.phase_offset = if leg.support_group == 0 { 0.0 } else { 0.5 };
                }
            }
            GaitSchedule::GallopBound => {
                for (idx, leg) in legs.iter_mut().enumerate() {
                    let is_front = leg.rest_offset_local.z >= 0.0;
                    let side_lag = if idx % 2 == 0 { 0.0 } else { 0.10 };
                    leg.phase_offset = (if is_front { 0.0 } else { 0.45 } + side_lag) % 1.0;
                }
            }
        }
        legs
    }

    /// Creates a [`MultiLegLocomotor`] from a built-in [`RigPreset`] and [`GaitSchedule`].
    #[must_use]
    pub fn from_preset(
        preset: RigPreset,
        gait: GaitSchedule,
        initial_root_pos: Vec3,
        initial_root_yaw: f32,
        ground: &dyn GroundContactQuery,
    ) -> Self {
        let legs = Self::preset_legs(preset, gait);
        let body_height = match preset {
            RigPreset::Biped => 0.92,
            RigPreset::QuadrupedHorse => 1.05,
            RigPreset::QuadMech => 1.35,
            RigPreset::HexapodInsect => 0.42,
            RigPreset::OctopodSpider => 0.38,
        };
        let config = MultiLegLocomotorConfig {
            gait,
            body_height_offset: body_height,
            ..Default::default()
        };
        Self::from_legs(legs, config, initial_root_pos, initial_root_yaw, ground)
    }

    /// Creates a [`MultiLegLocomotor`] from custom leg definitions.
    #[must_use]
    pub fn from_legs(
        leg_configs: Vec<LegConfig>,
        config: MultiLegLocomotorConfig,
        initial_root_pos: Vec3,
        initial_root_yaw: f32,
        ground: &dyn GroundContactQuery,
    ) -> Self {
        let root_rot = safe_normalize_quat(Quat::from_rotation_y(initial_root_yaw));
        let mut leg_states = Vec::with_capacity(leg_configs.len());
        let mut avg_y = 0.0_f32;
        for leg in &leg_configs {
            let mut world = initial_root_pos + root_rot * leg.rest_offset_local;
            let (gy, normal) = ground.sample_ground(world);
            world.y = gy;
            avg_y += gy;
            leg_states.push(LegState {
                planted_world: world,
                swing_start_world: world,
                target_world: world,
                current_world: world,
                ground_normal: normal,
                phase: leg.phase_offset,
                swing_progress: 0.0,
                in_swing: false,
                stride_error: 0.0,
            });
        }
        if !leg_configs.is_empty() {
            avg_y /= leg_configs.len() as f32;
        } else {
            avg_y = initial_root_pos.y;
        }
        Self {
            config,
            leg_configs,
            leg_states,
            body_position: Vec3::new(
                initial_root_pos.x,
                avg_y + config.body_height_offset,
                initial_root_pos.z,
            ),
            body_rotation: root_rot,
            global_phase: 0.0,
        }
    }

    /// Returns `true` when `leg_idx` is permitted to unplant without breaking gait support invariants.
    ///
    /// Enforces:
    /// - The leg is currently planted (`!in_swing`).
    /// - Contralateral partner is planted (for all non-gallop gaits, and always ensures at least
    ///   minimum support legs remain planted).
    /// - In `WalkRipple` (`>= 4` legs), at least `n - 1` legs remain planted when `n <= 4`, or at least
    ///   `n - 2` legs remain planted when `n >= 6` with no adjacent same-side neighbor swinging.
    /// - In `ArachnidAlternatingTetrapod`, NO leg in the opposing `support_group` is swinging.
    #[must_use]
    pub fn can_lift_foot(&self, leg_idx: usize) -> bool {
        let Some(cfg) = self.leg_configs.get(leg_idx) else {
            return false;
        };
        let Some(state) = self.leg_states.get(leg_idx) else {
            return false;
        };
        if state.in_swing {
            return false;
        }

        let n = self.leg_states.len();
        let swinging_count = self.leg_states.iter().filter(|s| s.in_swing).count();
        let planted_after_lift = n.saturating_sub(swinging_count + 1);

        // Hard safety floor: never leave zero planted feet during walk/trot/arachnid, and for
        // >= 4 legs keep a minimum tripod/tri-support unless galloping.
        match self.config.gait {
            GaitSchedule::GallopBound => {
                if n >= 4 && planted_after_lift == 0 {
                    return false;
                }
            }
            GaitSchedule::WalkRipple => {
                if n == 2 && planted_after_lift < 1 {
                    return false;
                }
                if n == 4 && planted_after_lift < 3 {
                    return false;
                }
                if n >= 6 && planted_after_lift < (n - 2).max(3) {
                    return false;
                }
            }
            GaitSchedule::TrotDiagonal | GaitSchedule::ArachnidAlternatingTetrapod => {
                let min_support = (n / 2).max(1);
                if planted_after_lift < min_support {
                    return false;
                }
            }
        }

        // Contralateral safety lock for WalkRipple, TrotDiagonal, and ArachnidAlternatingTetrapod:
        // two opposing left/right legs in a pair NEVER lift simultaneously.
        if self.config.gait != GaitSchedule::GallopBound
            && let Some(partner_idx) = cfg.contralateral_partner
            && self.leg_states.get(partner_idx).is_some_and(|p| p.in_swing)
        {
            return false;
        }

        // Group isolation for ArachnidAlternatingTetrapod & TrotDiagonal:
        // opposing support group must remain 100% planted while our group swings.
        if matches!(
            self.config.gait,
            GaitSchedule::ArachnidAlternatingTetrapod | GaitSchedule::TrotDiagonal
        ) {
            for (other_idx, other_state) in self.leg_states.iter().enumerate() {
                if other_state.in_swing
                    && self.leg_configs[other_idx].support_group != cfg.support_group
                {
                    return false;
                }
            }
        }

        // Same-side neighbor lock for WalkRipple on >= 6-leg rigs (prevents adjacent legs lifting together)
        if self.config.gait == GaitSchedule::WalkRipple && n >= 6 {
            for prev_next in [leg_idx.checked_sub(2), Some(leg_idx + 2)] {
                if let Some(adj_idx) = prev_next
                    && self.leg_states.get(adj_idx).is_some_and(|s| s.in_swing)
                {
                    return false;
                }
            }
        }

        true
    }

    /// Computes the centroid of all currently planted feet (falls back to all feet if empty).
    #[must_use]
    pub fn support_polygon_centroid(&self) -> Vec3 {
        let mut sum = Vec3::ZERO;
        let mut count = 0usize;
        for state in &self.leg_states {
            if !state.in_swing {
                sum += state.current_world;
                count += 1;
            }
        }
        if count > 0 {
            return sum / count as f32;
        }
        if self.leg_states.is_empty() {
            return self.body_position;
        }
        self.leg_states
            .iter()
            .map(|s| s.current_world)
            .sum::<Vec3>()
            / self.leg_states.len() as f32
    }

    /// Signed 2D support-polygon Center-of-Mass stability margin in meters (`>= 0.0` inside convex
    /// hull of planted feet, `< 0.0` outside).
    #[must_use]
    pub fn com_stability_margin(&self) -> f32 {
        let mut pts: Vec<Vec2> = self
            .leg_states
            .iter()
            .filter(|s| !s.in_swing)
            .map(|s| Vec2::new(s.current_world.x, s.current_world.z))
            .collect();
        let com = Vec2::new(self.body_position.x, self.body_position.z);
        if pts.is_empty() {
            return -1.0;
        }
        if pts.len() == 1 {
            return -com.distance(pts[0]);
        }
        if pts.len() == 2 {
            // Distance to line segment [a, b] negated (negative off-segment, 0 on segment)
            let a = pts[0];
            let b = pts[1];
            let ab = b - a;
            let len_sq = ab.length_squared();
            let proj = if len_sq > 1e-8 {
                a + ab * ((com - a).dot(ab) / len_sq).clamp(0.0, 1.0)
            } else {
                a
            };
            return -com.distance(proj);
        }

        // Andrew's monotone chain 2D convex hull
        pts.sort_by(|a, b| a.x.total_cmp(&b.x).then_with(|| a.y.total_cmp(&b.y)));
        let cross = |o: Vec2, a: Vec2, b: Vec2| -> f32 {
            (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x)
        };
        let mut hull: Vec<Vec2> = Vec::with_capacity(pts.len() * 2);
        for &p in &pts {
            while hull.len() >= 2 && cross(hull[hull.len() - 2], hull[hull.len() - 1], p) <= 0.0 {
                hull.pop();
            }
            hull.push(p);
        }
        let lower_len = hull.len() + 1;
        for &p in pts.iter().rev().skip(1) {
            while hull.len() >= lower_len
                && cross(hull[hull.len() - 2], hull[hull.len() - 1], p) <= 0.0
            {
                hull.pop();
            }
            hull.push(p);
        }
        hull.pop();

        if hull.len() < 3 {
            return -com.distance(hull[0]);
        }

        // Signed distance to CCW hull edges (inward normal is `(-edge.y, edge.x)` for CCW)
        let mut min_signed_dist = f32::INFINITY;
        for i in 0..hull.len() {
            let a = hull[i];
            let b = hull[(i + 1) % hull.len()];
            let edge = b - a;
            let len = edge.length();
            if len <= 1e-6 {
                continue;
            }
            let inward_normal = Vec2::new(-edge.y / len, edge.x / len);
            let signed_dist = (com - a).dot(inward_normal);
            if signed_dist < min_signed_dist {
                min_signed_dist = signed_dist;
            }
        }
        min_signed_dist
    }

    /// Advances the N-legged locomotion simulation by `dt` seconds.
    pub fn step(
        &mut self,
        dt: f32,
        target_root_pos: Vec3,
        target_root_yaw: f32,
        body_velocity: Vec3,
        ground: &dyn GroundContactQuery,
    ) -> LocomotorStepReport {
        let safe_dt = dt.max(0.0);
        self.global_phase =
            (self.global_phase + safe_dt * self.config.cycle_frequency_hz.max(0.0)).rem_euclid(1.0);

        let target_yaw_rot = safe_normalize_quat(Quat::from_rotation_y(target_root_yaw));
        let lead_offset = body_velocity * self.config.velocity_lead_prediction_s;
        let swing_dur = self.config.swing_duration_s.max(0.03);

        // 1. Update airborne swinging feet and compute stride error for planted feet
        let mut ideal_targets = Vec::with_capacity(self.leg_configs.len());
        let mut step_candidates: Vec<(f32, usize)> = Vec::new();

        for idx in 0..self.leg_configs.len() {
            let cfg = &self.leg_configs[idx];
            let leg_phase = (self.global_phase + cfg.phase_offset).rem_euclid(1.0);
            self.leg_states[idx].phase = leg_phase;

            let mut ideal_world =
                target_root_pos + lead_offset + target_yaw_rot * cfg.rest_offset_local;
            let (gy, g_normal) = ground.sample_ground(ideal_world);
            ideal_world.y = gy;
            ideal_targets.push((ideal_world, g_normal));

            let state = &mut self.leg_states[idx];
            if state.in_swing {
                state.target_world = ideal_world;
                state.ground_normal = g_normal;
                state.swing_progress = (state.swing_progress + safe_dt / swing_dur).min(1.0);

                let u = state.swing_progress;
                let eased_u = quintic_smoothstep(u);
                let mut pos = state.swing_start_world.lerp(state.target_world, eased_u);
                let (ground_y, _) = ground.sample_ground(pos);
                let arc_lift = if self.config.use_cycloid_arc {
                    self.config.step_height * (PI * u).sin()
                } else {
                    self.config.step_height * (4.0 * u * (1.0 - u))
                };
                pos.y = ground_y + arc_lift.max(0.0);
                state.current_world = pos;
                state.stride_error =
                    Vec2::new(ideal_world.x - pos.x, ideal_world.z - pos.z).length();

                if state.swing_progress >= 1.0 - 1e-5 {
                    state.in_swing = false;
                    state.swing_progress = 0.0;
                    state.planted_world = state.target_world;
                    state.current_world = state.target_world;
                    state.stride_error = 0.0;
                }
            } else {
                let err = Vec2::new(
                    ideal_world.x - state.planted_world.x,
                    ideal_world.z - state.planted_world.z,
                )
                .length();
                state.stride_error = err;
                state.current_world = state.planted_world;

                if err > self.config.stride_threshold {
                    // Prioritize legs whose phase is in the swing window [0.0, 0.5) or largest error
                    let in_window = leg_phase < 0.5 || err > self.config.stride_threshold * 1.65;
                    if in_window {
                        let priority_score = err
                            + if leg_phase < 0.5 {
                                1.0 - leg_phase
                            } else {
                                0.0
                            };
                        step_candidates.push((priority_score, idx));
                    }
                }
            }
        }

        // 2. Trigger steps deterministically through `can_lift_foot` gate
        step_candidates.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        for &(_, idx) in &step_candidates {
            if self.can_lift_foot(idx) {
                let (ideal_world, g_normal) = ideal_targets[idx];
                let state = &mut self.leg_states[idx];
                state.in_swing = true;
                state.swing_progress = 0.0;
                state.swing_start_world = state.planted_world;
                state.target_world = ideal_world;
                state.ground_normal = g_normal;
            }
        }

        // 3. Adapt body CoM position and pitch/roll orientation from planted ground normals
        let support_centroid = self.support_polygon_centroid();
        let desired_body_pos = Vec3::new(
            target_root_pos.x,
            support_centroid.y + self.config.body_height_offset,
            target_root_pos.z,
        );
        let pos_alpha = if safe_dt > 0.0 {
            1.0 - (-12.0 * safe_dt).exp()
        } else {
            1.0
        };
        self.body_position = self.body_position.lerp(desired_body_pos, pos_alpha);

        // Average planted ground normals for terrain pitch/roll adaptation
        let mut avg_normal = Vec3::ZERO;
        let mut planted_count = 0usize;
        for state in &self.leg_states {
            if !state.in_swing {
                avg_normal += state.ground_normal;
                planted_count += 1;
            }
        }
        let avg_normal = if planted_count > 0 && avg_normal.length_squared() > 1e-6 {
            avg_normal.normalize()
        } else {
            Vec3::Y
        };

        let local_normal = target_yaw_rot.inverse() * avg_normal;
        let target_pitch = local_normal.z.atan2(local_normal.y.max(1e-3))
            * self.config.orient_pitch_weight.clamp(0.0, 1.0);
        let target_roll = (-local_normal.x.atan2(local_normal.y.max(1e-3)))
            * self.config.orient_roll_weight.clamp(0.0, 1.0);
        let slope_local = Quat::from_euler(EulerRot::YXZ, 0.0, target_pitch, target_roll);
        let desired_body_rot = safe_normalize_quat(target_yaw_rot * slope_local);
        let rot_alpha = if safe_dt > 0.0 {
            1.0 - (-10.0 * safe_dt).exp()
        } else {
            1.0
        };
        self.body_rotation = shortest_arc_slerp(self.body_rotation, desired_body_rot, rot_alpha);

        let swinging_count = self.leg_states.len().saturating_sub(planted_count);
        let com_stability_margin = self.com_stability_margin();

        LocomotorStepReport {
            body_position: self.body_position,
            body_rotation: self.body_rotation,
            support_centroid,
            com_stability_margin,
            planted_count,
            swinging_count,
        }
    }
}

// ============================================================================
// Unit Tests (>= 15 thorough verification tests)
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn facs_control_enum_covers_all_52_unique_arkit_channels() {
        assert_eq!(FacsControl::ALL.len(), FACS_CHANNEL_COUNT);
        for (expected_idx, ctrl) in FacsControl::ALL.iter().enumerate() {
            assert_eq!(ctrl.index(), expected_idx);
            assert_eq!(FacsControl::from_name(ctrl.name()), Some(*ctrl));
        }
    }

    #[test]
    fn riglogic_psd_multiplicative_rule_clamps_and_avoids_double_deformation() {
        let rig = RigLogicDnaRig::standard_metahuman();
        let laugh_idx = rig
            .blendshape_index("corrective_laugh_crease")
            .expect("corrective_laugh_crease exists");

        // Case A: only JawOpen active -> PSD rule (JawOpen * MouthSmileLeft) must stay 0.0
        let out_jaw_only = rig.evaluate_channels(&[FacsChannel::new(FacsControl::JawOpen, 0.8)]);
        assert!((out_jaw_only.psd_weights[0] - 0.0).abs() < 1e-6);
        assert!((out_jaw_only.blendshape_weights[laugh_idx] - 0.0).abs() < 1e-6);
        assert!((out_jaw_only.blendshape_weights[FacsControl::JawOpen.index()] - 0.8).abs() < 1e-6);

        // Case B: JawOpen (0.8) + MouthSmileLeft (0.5) -> multiplicative PSD = 0.40,
        // and anti-double-deform compensation (-0.25 * 0.40 = -0.10) reduces raw JawOpen & SmileLeft!
        let out_combined = rig.evaluate_channels(&[
            FacsChannel::new(FacsControl::JawOpen, 0.8),
            FacsChannel::new(FacsControl::MouthSmileLeft, 0.5),
        ]);
        assert!((out_combined.psd_weights[0] - 0.4).abs() < 1e-5);
        assert!((out_combined.blendshape_weights[laugh_idx] - 0.4).abs() < 1e-5);
        assert!(
            (out_combined.blendshape_weights[FacsControl::JawOpen.index()] - 0.7).abs() < 1e-5,
            "JawOpen must receive -0.10 corrective subtraction to prevent double deformation"
        );
        assert!(
            (out_combined.blendshape_weights[FacsControl::MouthSmileLeft.index()] - 0.4).abs()
                < 1e-5
        );

        // Case C: Oversaturated inputs > 1.0 clamp strictly to [0.0, 1.0]
        let mut raw_oversat = [0.0_f32; FACS_CHANNEL_COUNT];
        raw_oversat[FacsControl::JawOpen.index()] = 2.5;
        raw_oversat[FacsControl::MouthSmileLeft.index()] = 1.9;
        let out_clamped = rig.evaluate(&raw_oversat);
        assert!((out_clamped.psd_weights[0] - 1.0).abs() < 1e-6);
        assert!(out_clamped.blendshape_weights[laugh_idx] <= 1.0);
        assert!(out_clamped.blendshape_weights[FacsControl::JawOpen.index()] <= 1.0);
    }

    #[test]
    fn riglogic_zero_alloc_evaluate_into_produces_joints_and_wrinkle_masks() {
        let rig = RigLogicDnaRig::standard_metahuman();
        let mut out = FacialPoseOutput::preallocated_for(&rig);

        let mut controls = [0.0_f32; FACS_CHANNEL_COUNT];
        controls[FacsControl::BrowInnerUp.index()] = 0.9;
        controls[FacsControl::MouthSmileLeft.index()] = 0.8;
        controls[FacsControl::EyeSquintLeft.index()] = 0.75;
        controls[FacsControl::MouthPucker.index()] = 0.7;

        rig.evaluate_into(&controls, &mut out);

        // Wrinkle masks for all 4 regions must activate in (0.0, 1.0]
        assert!(out.wrinkle_region_masks[WrinkleRegion::Forehead as usize] > 0.2);
        assert!(out.wrinkle_region_masks[WrinkleRegion::NasolabialCheek as usize] > 0.2);
        assert!(out.wrinkle_region_masks[WrinkleRegion::CrowFeetEye as usize] > 0.2);
        assert!(out.wrinkle_region_masks[WrinkleRegion::ChinJaw as usize] > 0.2);
        for &m in &out.wrinkle_region_masks {
            assert!((0.0..=1.0).contains(&m));
        }

        // LipCornerL joint (index 5) must reflect smile translation
        let lip_l = out
            .facial_joint_deltas
            .iter()
            .find(|j| j.joint_index == 5)
            .expect("LipCornerL joint delta present");
        assert!(lip_l.translation.y > 0.005);
    }

    #[test]
    fn phoneme_viseme_coarticulation_overlaps_smoothly_and_preserves_bilabial_closure() {
        let coart = PhonemeVisemeCoarticulator::default();
        let seq = vec![
            TimedPhoneme::new(PhonemeToken::PP, 0.0, 0.12, 1.0),
            TimedPhoneme::new(PhonemeToken::AA, 0.12, 0.16, 1.0),
            TimedPhoneme::new(PhonemeToken::OU, 0.28, 0.14, 1.0),
        ];

        // Mid-PP bilabial peak (t = 0.06)
        let f_pp = coart.sample_viseme_curve(0.06, &seq);
        assert!(f_pp[FacsControl::MouthClose.index()] > 0.5);
        assert!(f_pp[FacsControl::MouthPressLeft.index()] > 0.4);

        // Coarticulation boundary (t = 0.12): smooth transition blending PP closure and AA jaw drop
        let f_bound = coart.sample_viseme_curve(0.12, &seq);
        assert!(f_bound[FacsControl::JawOpen.index()] > 0.1);
        assert!(f_bound[FacsControl::MouthClose.index()] > 0.1);

        // Mid-AA jaw drop peak (t = 0.20)
        let f_aa = coart.sample_viseme_curve(0.20, &seq);
        assert!(f_aa[FacsControl::JawOpen.index()] > 0.55);

        // Mid-OU pucker peak (t = 0.35)
        let f_ou = coart.sample_viseme_curve(0.35, &seq);
        assert!(f_ou[FacsControl::MouthPucker.index()] > 0.55);
    }

    #[test]
    fn phoneme_coarticulator_emotion_valence_and_blink_saccade_cadence() {
        let mut coart = PhonemeVisemeCoarticulator::new(CoarticulationConfig {
            blink_interval_mean_s: 1.0,
            blink_interval_jitter_s: 0.1,
            blink_duration_s: 0.18,
            ..Default::default()
        });
        coart.set_emotion(EmotionValence::Happy, 1.0);
        let tokens = PhonemeVisemeCoarticulator::tokenize_text("hello world!", 0.0, 0.08);
        assert!(tokens.len() >= 8);

        let mut max_blink = 0.0_f32;
        let mut saw_smile = false;
        let mut saccade_energy = 0.0_f32;
        for step_idx in 0..180 {
            let t = step_idx as f32 * (1.0 / 60.0);
            let facs = coart.step(1.0 / 60.0, t, &tokens);
            max_blink = max_blink.max(facs[FacsControl::EyeBlinkLeft.index()]);
            if facs[FacsControl::MouthSmileLeft.index()] > 0.35 {
                saw_smile = true;
            }
            saccade_energy += facs[FacsControl::EyeLookInLeft.index()]
                + facs[FacsControl::EyeLookOutLeft.index()]
                + facs[FacsControl::EyeLookUpLeft.index()]
                + facs[FacsControl::EyeLookDownLeft.index()];
        }

        assert!(
            coart.blink_count() >= 2,
            "must trigger natural periodic blinks"
        );
        assert!(
            max_blink > 0.85,
            "blink cadence must reach full eyelid closure"
        );
        assert!(saw_smile, "Happy emotional valence must drive smile curves");
        assert!(
            saccade_energy > 0.1,
            "micro-saccade generator must produce conjugate eye motion"
        );

        // Angry & Exhausted valences produce distinct facial baselines
        coart.set_emotion(EmotionValence::Angry, 1.0);
        let angry = coart.step(0.016, 10.0, &[]);
        assert!(angry[FacsControl::BrowDownLeft.index()] > 0.6);

        coart.set_emotion(EmotionValence::Exhausted, 1.0);
        let exhausted = coart.step(0.016, 10.0, &[]);
        assert!(exhausted[FacsControl::EyeBlinkLeft.index()] >= 0.30);
    }

    #[test]
    fn neural_morph_deformer_deterministic_relu_and_silu_inference_and_footprint() {
        let deformer_relu = NeuralMorphDeformer::new(
            3,
            2,
            2,
            ActivationKind::ReLU,
            vec![0.0, 0.0, 0.0],
            vec![1.0, 2.0, 1.0],
            vec![
                1.0, 2.0, 0.0, // hidden 0: x0 + x1/2
                -1.0, 0.0, 1.0, // hidden 1: -x0 + x2
            ],
            vec![0.5, -0.25],
            vec![
                2.0, 0.5, // morph 0
                0.0, 1.5, // morph 1
            ],
            vec![0.1, -0.2],
            Some((0.0, 1.0)),
        )
        .expect("valid dims");

        let input = [0.5_f32, 1.0, 0.25];
        // norm_in = [0.5, 0.5, 0.25]
        // h0 = ReLU(0.5 + 2*0.5 + 0.5) = 2.0
        // h1 = ReLU(-0.5 + 0.25 - 0.25) = ReLU(-0.5) = 0.0
        // m0 = clamp(2.0*2.0 + 0.1, 0, 1) = 1.0; m1 = clamp(-0.2, 0, 1) = 0.0
        let out_a = deformer_relu.infer(&input).unwrap();
        let out_b = deformer_relu.infer(&input).unwrap();
        assert_eq!(out_a, out_b, "inference must be bit-deterministic");
        assert!((out_a[0] - 1.0).abs() < 1e-6);
        assert!((out_a[1] - 0.0).abs() < 1e-6);

        let mut scratch = vec![0.0; 2];
        let mut out_zero_alloc = vec![0.0; 2];
        deformer_relu
            .infer_into(&input, &mut scratch, &mut out_zero_alloc)
            .unwrap();
        assert_eq!(out_a, out_zero_alloc);

        // SiLU path + byte_footprint + WGSL float packing check
        let mut deformer_silu = deformer_relu.clone();
        deformer_silu.hidden_activation = ActivationKind::SiLU;
        deformer_silu.output_clamp = None;
        let out_silu = deformer_silu.infer(&input).unwrap();
        assert!(
            out_silu[1] < 0.0,
            "SiLU allows smooth negative hidden contribution"
        );
        let expected_floats = 3 + 3 + 6 + 2 + 4 + 2;
        assert_eq!(
            deformer_silu.byte_footprint(),
            std::mem::size_of::<NeuralMorphDeformer>() + expected_floats * 4
        );
        let wgsl = deformer_silu.pack_wgsl_uniform_floats();
        assert_eq!(wgsl.len(), 4 + expected_floats);
        assert_eq!(wgsl[3], 1.0);
    }

    #[test]
    fn neural_morph_deformer_rejects_mismatched_dimensions() {
        let err = NeuralMorphDeformer::new(
            2,
            2,
            1,
            ActivationKind::ReLU,
            vec![0.0], // invalid len 1 != 2
            vec![1.0, 1.0],
            vec![0.0; 4],
            vec![0.0; 2],
            vec![0.0; 2],
            vec![0.0; 1],
            None,
        );
        assert!(matches!(
            err,
            Err(NeuralMorphError::BufferSizeMismatch {
                field: "input_means",
                ..
            })
        ));
    }

    #[test]
    fn contextual_anim_selection_criterion_enforces_distance_cone_and_tags() {
        let scene = ContextualAnimScene {
            name: "StealthTakedown".into(),
            interaction_tag: "combat.finisher".into(),
            duration: 1.5,
            roles: vec![ContextualRole::Initiator, ContextualRole::Target],
            criterion: ContextualSelectionCriterion {
                min_distance: 0.4,
                max_distance: 2.5,
                distance_2d_only: true,
                cone_half_angle_rad: 0.7,
                cone_offset_yaw_rad: 0.0,
                cone_from_target: false,
                required_initiator_tags: vec!["State.Stealth".into()],
                required_target_tags: vec!["Faction.Enemy".into()],
            },
            warp_track: ContextualWarpTrack {
                warp_start_time: 0.0,
                sync_time: 0.4,
                sync_offset_in_target_space: ContextualTransform::from_pos_yaw(
                    Vec3::new(0.0, 0.0, -0.85),
                    0.0,
                ),
                entry_tangent_scale: 1.0,
                sync_approach_velocity_local: Vec3::ZERO,
            },
            prop_sync_local: None,
            ik_contacts: vec![],
        };

        let target = ContextualBindingContext {
            actor_id: 2,
            role: ContextualRole::Target,
            transform: ContextualTransform::from_pos_yaw(Vec3::new(0.0, 0.0, 2.0), 0.0),
            velocity: Vec3::ZERO,
            tags: vec!["Faction.Enemy".into()],
        };
        let valid_initiator = ContextualBindingContext {
            actor_id: 1,
            role: ContextualRole::Initiator,
            transform: ContextualTransform::from_pos_yaw(Vec3::new(0.2, 0.0, 0.4), 0.0),
            velocity: Vec3::new(0.0, 0.0, 2.0),
            tags: vec!["State.Stealth".into()],
        };
        assert!(scene.can_start(&valid_initiator, &target).is_some());

        // Facing away fails cone check
        let facing_away = ContextualBindingContext {
            transform: ContextualTransform::from_pos_yaw(Vec3::new(0.2, 0.0, 0.4), PI),
            ..valid_initiator.clone()
        };
        assert!(scene.can_start(&facing_away, &target).is_none());

        // Missing stealth tag fails tag filter
        let missing_tag = ContextualBindingContext {
            tags: vec![],
            ..valid_initiator
        };
        assert!(scene.can_start(&missing_tag, &target).is_none());
    }

    #[test]
    fn contextual_anim_scene_warps_initiator_onto_exact_moving_sync_point_and_ik_contacts() {
        let scene = ContextualAnimScene {
            name: "PairedDoorBreach".into(),
            interaction_tag: "interact.door".into(),
            duration: 1.6,
            roles: vec![
                ContextualRole::Initiator,
                ContextualRole::Target,
                ContextualRole::Prop,
            ],
            criterion: ContextualSelectionCriterion::default(),
            warp_track: ContextualWarpTrack {
                warp_start_time: 0.1,
                sync_time: 0.5,
                sync_offset_in_target_space: ContextualTransform::from_pos_yaw(
                    Vec3::new(0.0, 0.0, -0.9),
                    0.0,
                ),
                entry_tangent_scale: 1.0,
                sync_approach_velocity_local: Vec3::ZERO,
            },
            prop_sync_local: Some(ContextualTransform::from_pos_yaw(
                Vec3::new(0.45, 1.0, 0.0),
                0.0,
            )),
            ik_contacts: vec![IkContactTarget {
                goal_name: "RightHandHandle".into(),
                source_role: ContextualRole::Initiator,
                target_role: ContextualRole::Prop,
                target_socket_local: ContextualTransform::from_pos_yaw(
                    Vec3::new(0.0, 0.05, -0.1),
                    0.0,
                ),
                start_time: 0.4,
                end_time: 1.2,
                blend_in_s: 0.1,
                blend_out_s: 0.1,
            }],
        };

        let entry = ContextualTransform::from_pos_yaw(Vec3::new(-1.2, 0.0, -2.0), -0.6);
        let entry_vel = Vec3::new(1.5, 0.0, 2.0);

        // Moving target at sync_time = 0.5
        let target_live = ContextualTransform::from_pos_yaw(Vec3::new(3.0, 0.0, 4.0), 0.5);
        let target_vel = Vec3::new(0.5, 0.0, 0.0);

        // Before warp window: holds entry
        let eval_pre =
            scene.evaluate_at_time(0.05, entry, entry_vel, target_live, target_vel, None);
        assert_eq!(eval_pre.warp_alpha, 0.0);
        assert!(!eval_pre.is_synced);
        assert!(eval_pre.initiator_world.position.distance(entry.position) < 1e-5);

        // Mid warp: smooth interior point
        let eval_mid = scene.evaluate_at_time(0.3, entry, entry_vel, target_live, target_vel, None);
        assert!(eval_mid.warp_alpha > 0.0 && eval_mid.warp_alpha < 1.0);
        assert!(!eval_mid.is_synced);

        // Exact sync_time = 0.5: converges onto exact SyncPoint relative to moving Target + IK contact!
        let expected_sync = target_live.mul_transform(scene.warp_track.sync_offset_in_target_space);
        let eval_sync =
            scene.evaluate_at_time(0.5, entry, entry_vel, target_live, target_vel, None);
        assert!(eval_sync.is_synced);
        assert!((eval_sync.warp_alpha - 1.0).abs() < 1e-6);
        assert!(
            eval_sync
                .initiator_world
                .position
                .distance(expected_sync.position)
                < 1e-5
        );
        assert!(
            eval_sync
                .initiator_world
                .rotation
                .dot(expected_sync.rotation)
                .abs()
                > 0.9999
        );
        assert_eq!(eval_sync.ik_contacts.len(), 1);
        assert_eq!(eval_sync.ik_contacts[0].goal_name, "RightHandHandle");
        assert!((eval_sync.ik_contacts[0].alpha - 1.0).abs() < 1e-5);
    }

    #[test]
    fn multileg_locomotor_quadruped_walk_never_lifts_contralateral_pairs_simultaneously() {
        let ground = FlatGround { height_y: 0.0 };
        let mut loco = MultiLegLocomotor::from_preset(
            RigPreset::QuadrupedHorse,
            GaitSchedule::WalkRipple,
            Vec3::ZERO,
            0.0,
            &ground,
        );

        let dt = 1.0 / 60.0;
        let vel = Vec3::new(0.0, 0.0, 1.4);
        let mut pos = Vec3::ZERO;
        let mut steps_taken = 0usize;

        for _ in 0..240 {
            pos += vel * dt;
            let report = loco.step(dt, pos, 0.0, vel, &ground);
            // WalkRipple on 4 legs must always keep at least 3 legs planted!
            assert!(
                report.planted_count >= 3,
                "quadruped WalkRipple must keep >= 3 legs planted (planted={}, swinging={})",
                report.planted_count,
                report.swinging_count
            );
            // Contralateral pairs (0,1) and (2,3) never lift together
            assert!(!(loco.leg_states[0].in_swing && loco.leg_states[1].in_swing));
            assert!(!(loco.leg_states[2].in_swing && loco.leg_states[3].in_swing));
            if report.swinging_count > 0 {
                steps_taken += 1;
            }
        }
        assert!(
            steps_taken > 20,
            "quadruped must actively step while moving"
        );
        assert!(loco.body_position.z > 4.0);
    }

    #[test]
    fn multileg_locomotor_octopod_arachnid_gait_preserves_tetrapod_support_and_com_margin() {
        let ground = FlatGround { height_y: 0.0 };
        let mut spider = MultiLegLocomotor::from_preset(
            RigPreset::OctopodSpider,
            GaitSchedule::ArachnidAlternatingTetrapod,
            Vec3::ZERO,
            0.0,
            &ground,
        );

        let dt = 1.0 / 60.0;
        let vel = Vec3::new(0.8, 0.0, 1.0);
        let mut pos = Vec3::ZERO;

        for _ in 0..240 {
            pos += vel * dt;
            let report = spider.step(dt, pos, 0.35, vel, &ground);
            // Arachnid alternating tetrapod MUST always keep >= 4 legs planted
            assert!(
                report.planted_count >= 4,
                "spider must always retain >= 4 planted legs (got {})",
                report.planted_count
            );
            // All 4 contralateral pairs (0,1), (2,3), (4,5), (6,7) never lift simultaneously
            for pair in 0..4 {
                let l = pair * 2;
                let r = l + 1;
                assert!(
                    !(spider.leg_states[l].in_swing && spider.leg_states[r].in_swing),
                    "contralateral spider pair {pair} lifted simultaneously!"
                );
            }
            // Opposing support groups (group 0 vs group 1) never swing simultaneously
            let group0_swinging = spider
                .leg_configs
                .iter()
                .enumerate()
                .any(|(i, c)| c.support_group == 0 && spider.leg_states[i].in_swing);
            let group1_swinging = spider
                .leg_configs
                .iter()
                .enumerate()
                .any(|(i, c)| c.support_group == 1 && spider.leg_states[i].in_swing);
            assert!(!(group0_swinging && group1_swinging));
            assert!(
                report.com_stability_margin > -0.35,
                "CoM margin collapsed: {}",
                report.com_stability_margin
            );
        }
    }

    #[test]
    fn multileg_locomotor_swing_arc_height_and_slope_body_pitch_adaptation() {
        // 15-degree uphill ramp facing +Z: normal = (0, cos 15, -sin 15) -> y rises as z increases
        let slope_rad = 15.0_f32.to_radians();
        let uphill_normal = Vec3::new(0.0, slope_rad.cos(), -slope_rad.sin()).normalize();
        let ground = SlopedGround {
            origin: Vec3::ZERO,
            normal: uphill_normal,
        };

        let mut mech = MultiLegLocomotor::from_preset(
            RigPreset::QuadMech,
            GaitSchedule::TrotDiagonal,
            Vec3::ZERO,
            0.0,
            &ground,
        );
        // Set crisp parabolic swing parameters
        mech.config.step_height = 0.25;
        mech.config.use_cycloid_arc = false;

        let dt = 1.0 / 60.0;
        let vel = Vec3::new(0.0, 0.0, 1.5);
        let mut pos = Vec3::ZERO;
        let mut max_swing_clearance = 0.0_f32;

        for _ in 0..180 {
            pos += vel * dt;
            let report = mech.step(dt, pos, 0.0, vel, &ground);
            for state in &mech.leg_states {
                if state.in_swing {
                    let (gy, _) = ground.sample_ground(state.current_world);
                    max_swing_clearance = max_swing_clearance.max(state.current_world.y - gy);
                }
            }
            assert!(report.planted_count >= 2);
        }

        assert!(
            max_swing_clearance > 0.18,
            "swing arc must lift foot cleanly above sloped ground (got {max_swing_clearance})"
        );
        // Body forward (+Z) must tilt upward (+Y component > 0.05) on uphill slope
        let body_fwd = mech.body_rotation * Vec3::Z;
        assert!(
            body_fwd.y > 0.05,
            "body pitch must adapt uphill to ground normal (fwd={body_fwd:?})"
        );
    }

    #[test]
    fn multileg_locomotor_hexapod_and_biped_presets_and_velocity_lead_prediction() {
        let ground = FlatGround { height_y: 0.0 };

        let mut hex = MultiLegLocomotor::from_preset(
            RigPreset::HexapodInsect,
            GaitSchedule::ArachnidAlternatingTetrapod,
            Vec3::ZERO,
            0.0,
            &ground,
        );
        assert_eq!(hex.leg_configs.len(), 6);
        for step in 0..120 {
            let pos = Vec3::new(0.0, 0.0, step as f32 * 0.02);
            let rep = hex.step(1.0 / 60.0, pos, 0.0, Vec3::new(0.0, 0.0, 1.2), &ground);
            assert!(
                rep.planted_count >= 3,
                "hexapod tripod keeps >= 3 legs planted"
            );
        }

        let mut biped = MultiLegLocomotor::from_preset(
            RigPreset::Biped,
            GaitSchedule::WalkRipple,
            Vec3::ZERO,
            0.0,
            &ground,
        );
        assert_eq!(biped.leg_configs.len(), 2);
        let rep = biped.step(
            1.0 / 60.0,
            Vec3::new(0.0, 0.0, 0.35),
            0.0,
            Vec3::new(0.0, 0.0, 1.8),
            &ground,
        );
        // Never lift both biped feet during WalkRipple
        assert!(rep.planted_count >= 1);
        // Swinging foot target should lead ahead of root due to velocity_lead_prediction_s
        let swinging_target_z = biped
            .leg_states
            .iter()
            .find(|s| s.in_swing)
            .map(|s| s.target_world.z)
            .expect("one biped foot must trigger swing");
        assert!(swinging_target_z > 0.35);
    }

    #[test]
    fn multileg_locomotor_can_lift_foot_blocks_concurrent_contralateral_and_wrong_group() {
        let ground = FlatGround { height_y: 0.0 };
        let mut spider = MultiLegLocomotor::from_preset(
            RigPreset::OctopodSpider,
            GaitSchedule::ArachnidAlternatingTetrapod,
            Vec3::ZERO,
            0.0,
            &ground,
        );
        // Lift leg 0 (group 0, partner = leg 1)
        assert!(spider.can_lift_foot(0));
        spider.leg_states[0].in_swing = true;

        // Leg 1 (contralateral partner, group 1) MUST be blocked
        assert!(!spider.can_lift_foot(1));
        // Any group 1 leg (e.g. leg 2) MUST be blocked while group 0 swings
        assert!(!spider.can_lift_foot(2));
        // Another leg in group 0 whose partner is planted (leg 3) IS allowed
        assert!(spider.can_lift_foot(3));
    }

    #[test]
    fn riglogic_builder_custom_rules_and_facs_channel_helpers() {
        let mut builder = RigLogicDnaBuilder::new();
        let bs_brow = builder.add_blendshape("brow_raise");
        let bs_combo = builder.add_blendshape("brow_surprise_wide");
        builder.add_blendshape_drive(BlendshapeDriveEntry {
            blendshape_index: bs_brow,
            source: RigControlSource::Raw(FacsControl::BrowInnerUp),
            weight: 1.0,
        });
        builder.add_psd_rule(
            PsdCorrectiveRule::new(
                "psd_brow_wide",
                vec![FacsControl::BrowInnerUp, FacsControl::EyeWideLeft],
            )
            .with_corrective_blendshape(bs_combo, 0.1),
        );
        let rig = builder.build();
        assert_eq!(rig.psd_count(), 1);
        assert_eq!(rig.blendshape_count(), 2);
        assert_eq!(rig.psd_names(), &["psd_brow_wide"]);
        assert_eq!(
            rig.blendshape_names(),
            &["brow_raise", "brow_surprise_wide"]
        );

        let out = rig.evaluate_channels(&[
            FacsChannel::new(FacsControl::BrowInnerUp, 0.8),
            FacsChannel::new(FacsControl::EyeWideLeft, 0.5),
        ]);
        assert!((out.psd_weights[0] - 0.4).abs() < 1e-6);
        assert!((out.blendshape_weights[bs_combo as usize] - 0.4).abs() < 1e-6);
    }

    #[test]
    fn contextual_anim_scene_stationary_prop_override_and_ik_window_fade() {
        let scene = ContextualAnimScene {
            name: "BenchSit".into(),
            interaction_tag: "social.sit".into(),
            duration: 2.0,
            roles: vec![ContextualRole::Initiator, ContextualRole::Target],
            criterion: ContextualSelectionCriterion::default(),
            warp_track: ContextualWarpTrack {
                warp_start_time: 0.0,
                sync_time: 0.5,
                sync_offset_in_target_space: ContextualTransform::from_pos_yaw(
                    Vec3::new(0.0, 0.0, 0.4),
                    PI,
                ),
                entry_tangent_scale: 0.5,
                sync_approach_velocity_local: Vec3::ZERO,
            },
            prop_sync_local: None,
            ik_contacts: vec![IkContactTarget {
                goal_name: "LeftHandBenchRest".into(),
                source_role: ContextualRole::Initiator,
                target_role: ContextualRole::Target,
                target_socket_local: ContextualTransform::from_pos_yaw(
                    Vec3::new(-0.35, 0.45, 0.0),
                    0.0,
                ),
                start_time: 0.5,
                end_time: 1.5,
                blend_in_s: 0.2,
                blend_out_s: 0.2,
            }],
        };

        let entry = ContextualTransform::from_pos_yaw(Vec3::new(0.0, 0.0, 1.8), PI);
        let bench = ContextualTransform::from_pos_yaw(Vec3::new(2.0, 0.0, 0.0), 0.0);
        let custom_prop = ContextualTransform::from_pos_yaw(Vec3::new(2.0, 0.5, 0.0), 0.0);

        // At t = 0.6 (halfway through 0.2s blend-in): alpha == 0.5
        let eval_in =
            scene.evaluate_at_time(0.6, entry, Vec3::ZERO, bench, Vec3::ZERO, Some(custom_prop));
        assert_eq!(eval_in.prop_world, Some(custom_prop));
        assert_eq!(eval_in.ik_contacts.len(), 1);
        assert!((eval_in.ik_contacts[0].alpha - 0.5).abs() < 1e-5);
        assert!(
            eval_in.ik_contacts[0]
                .world_transform
                .position
                .distance(Vec3::new(1.65, 0.45, 0.0))
                < 1e-5
        );

        // Past end_time = 1.5: IK contact deactivates
        let eval_out = scene.evaluate_at_time(1.8, entry, Vec3::ZERO, bench, Vec3::ZERO, None);
        assert!(eval_out.ik_contacts.is_empty());
    }

    #[test]
    fn multileg_locomotor_gallop_and_com_stability_margin_math() {
        let ground = FlatGround { height_y: 0.0 };
        let mut horse = MultiLegLocomotor::from_preset(
            RigPreset::QuadrupedHorse,
            GaitSchedule::GallopBound,
            Vec3::ZERO,
            0.0,
            &ground,
        );
        // At rest, all 4 feet planted -> body CoM inside support polygon -> positive margin!
        let rest_margin = horse.com_stability_margin();
        assert!(
            rest_margin > 0.15,
            "resting quadruped CoM must be strictly inside support polygon (margin={rest_margin})"
        );

        let dt = 1.0 / 60.0;
        let vel = Vec3::new(0.0, 0.0, 3.2);
        let mut pos = Vec3::ZERO;
        for _ in 0..90 {
            pos += vel * dt;
            let rep = horse.step(dt, pos, 0.0, vel, &ground);
            assert!(rep.planted_count >= 1 || rep.swinging_count < 4);
        }
        assert!(horse.body_position.z > 3.5);
    }

    #[test]
    fn contextual_warp_track_takes_shortest_arc_rotation_across_pi_boundary() {
        let track = ContextualWarpTrack {
            warp_start_time: 0.0,
            sync_time: 1.0,
            sync_offset_in_target_space: ContextualTransform::IDENTITY,
            entry_tangent_scale: 1.0,
            sync_approach_velocity_local: Vec3::ZERO,
        };
        // Entry at +170 deg, target at -170 deg (shortest arc is +20 deg across PI, NOT 340 deg!)
        let entry = ContextualTransform::from_pos_yaw(Vec3::ZERO, 170.0_f32.to_radians());
        let target =
            ContextualTransform::from_pos_yaw(Vec3::new(0.0, 0.0, 1.0), -170.0_f32.to_radians());

        let (mid, alpha) = track.evaluate(0.5, entry, Vec3::ZERO, target, Vec3::ZERO);
        assert!((alpha - 0.5).abs() < 1e-6);
        // At mid-point across +-170 deg, forward (+Z) points along -Z (z < -0.9)
        let fwd = mid.forward();
        assert!(
            fwd.z < -0.95,
            "shortest-arc slerp across +-170 deg must pass through -Z (fwd={fwd:?})"
        );
    }

    #[test]
    fn neural_morph_deformer_zero_initialized_and_zero_std_safe() {
        let mut deformer =
            NeuralMorphDeformer::zero_initialized(2, 2, 2, ActivationKind::SiLU).unwrap();
        deformer.input_stds = vec![0.0, 0.0];
        deformer.biases_out = vec![0.25, -0.25];
        let out = deformer.infer(&[1.0, -2.0]).unwrap();
        assert!((out[0] - 0.25).abs() < 1e-6);
        assert!((out[1] + 0.25).abs() < 1e-6);
    }
}
