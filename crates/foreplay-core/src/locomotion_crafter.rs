//! Studio-Grade Quaternion TRS Locomotion Blending, Bollo Inertialization,
//! Phase Sync, Warping, Anatomical Look-At, Slope Foot-Plant IK, and Procedural
//! Clip Crafter (`foreplay-core::locomotion_crafter`).
//!
//! Licensed under `MPL-2.0`.
//!
//! Designed as a lean, cache-friendly, zero-pop alternative to Unreal Engine 5
//! Animation Blueprints / Control Rig / ALS / GASP:
//! - [`JointTrs`], [`HumanoidPoseTrs`], [`BoneFeatherMask`], and [`AuthoredTrsClip`]
//!   with shortest-arc hemisphere-aligned quaternion slerp, component-space FK,
//!   feathered upper/lower body masking, and local + mesh-space additive layering.
//! - [`QuinticScalarDecay`] and [`BonePoseInertializer`]: Bollo GDC 2018
//!   velocity-difference quintic dead-blending that mathematically cannot overshoot
//!   zero while evaluating only the single incoming clip.
//! - [`FootPhaseSyncGroup`] and [`PhaseSyncedBlendSpace`]: phase-synchronized
//!   multi-clip gait blending eliminating leg-crossing during speed transitions.
//! - [`StrideWarper`], [`OrientationWarper`], [`AnatomicalLookAtSolver`], and
//!   [`SlopeFootPlantSolver`]: analytic stride/orientation warping, 40/60 neck-head
//!   clamped look-at, and 2-bone slope foot-lock IK reusing [`crate::ik_motion::solve_two_bone_ik`].
//! - [`GaitArchetype`], [`GaitStyleKnobs`], and [`LocomotionClipCrafter`]: procedural
//!   looping locomotion synthesizer and non-destructive clip restyler.

use crate::ik_motion::solve_two_bone_ik;
use bevy_math::{EulerRot, Mat4, Quat, Vec3};
use bevy_reflect::Reflect;
use serde::{Deserialize, Serialize};
use std::f32::consts::{FRAC_PI_2, FRAC_PI_4, PI, TAU};

// ============================================================================
// 1. Quaternion TRS Helpers & Pose Graph
// ============================================================================

/// Normalizes a quaternion safely, falling back to [`Quat::IDENTITY`] for degenerate inputs.
#[inline]
fn safe_normalize_quat(q: Quat) -> Quat {
    let len_sq = q.length_squared();
    if len_sq.is_finite() && len_sq > 1e-12 {
        q / len_sq.sqrt()
    } else {
        Quat::IDENTITY
    }
}

/// Aligns `target` to the same hemisphere as `reference` (`reference.dot(out) >= 0.0`).
#[inline]
fn hemisphere_align(reference: Quat, target: Quat) -> Quat {
    let r = safe_normalize_quat(reference);
    let t = safe_normalize_quat(target);
    if r.dot(t) < 0.0 { -t } else { t }
}

/// Wraps an angle in radians onto `(-PI, PI]`.
#[inline]
fn wrap_angle_pi(angle: f32) -> f32 {
    let mut wrapped = (angle + PI).rem_euclid(TAU) - PI;
    if wrapped <= -PI {
        wrapped += TAU;
    }
    wrapped
}

/// Exponential smoothing factor `1 - exp(-rate_hz * dt)` clamped to `[0.0, 1.0]`.
#[inline]
fn exp_smooth_alpha(rate_hz: f32, dt: f32) -> f32 {
    if rate_hz <= 0.0 || dt <= 0.0 {
        return 0.0;
    }
    (1.0 - (-rate_hz * dt).exp()).clamp(0.0, 1.0)
}

/// Canonical Translation-Rotation-Scale transform for a single skeletal joint.
#[derive(Clone, Copy, Debug, PartialEq, Reflect, Serialize, Deserialize)]
pub struct JointTrs {
    pub translation: Vec3,
    pub rotation: Quat,
    pub scale: Vec3,
}

impl Default for JointTrs {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl JointTrs {
    /// Identity TRS transform (`translation = ZERO`, `rotation = IDENTITY`, `scale = ONE`).
    pub const IDENTITY: Self = Self {
        translation: Vec3::ZERO,
        rotation: Quat::IDENTITY,
        scale: Vec3::ONE,
    };

    /// Creates a new [`JointTrs`] with a normalized rotation quaternion.
    #[must_use]
    pub fn new(translation: Vec3, rotation: Quat, scale: Vec3) -> Self {
        Self {
            translation,
            rotation: safe_normalize_quat(rotation),
            scale,
        }
    }

    /// Creates a [`JointTrs`] with only translation set.
    #[must_use]
    pub const fn from_translation(translation: Vec3) -> Self {
        Self {
            translation,
            rotation: Quat::IDENTITY,
            scale: Vec3::ONE,
        }
    }

    /// Creates a [`JointTrs`] with only rotation set (normalized).
    #[must_use]
    pub fn from_rotation(rotation: Quat) -> Self {
        Self {
            translation: Vec3::ZERO,
            rotation: safe_normalize_quat(rotation),
            scale: Vec3::ONE,
        }
    }

    /// Creates a [`JointTrs`] with translation and rotation (`scale = ONE`).
    #[must_use]
    pub fn from_tr(translation: Vec3, rotation: Quat) -> Self {
        Self {
            translation,
            rotation: safe_normalize_quat(rotation),
            scale: Vec3::ONE,
        }
    }

    /// Returns a copy with a unit-length quaternion.
    #[must_use]
    pub fn normalized(self) -> Self {
        Self {
            translation: self.translation,
            rotation: safe_normalize_quat(self.rotation),
            scale: self.scale,
        }
    }

    /// Shortest-arc hemisphere-aligned slerp between `self` and `other`.
    ///
    /// Guarantees `q0.dot(q1) >= 0.0` before interpolation and returns a normalized unit quaternion.
    #[must_use]
    pub fn slerp(self, other: Self, alpha: f32) -> Self {
        let t = alpha.clamp(0.0, 1.0);
        let q0 = safe_normalize_quat(self.rotation);
        let q1 = hemisphere_align(q0, other.rotation);
        let rot = safe_normalize_quat(q0.slerp(q1, t));
        Self {
            translation: self.translation.lerp(other.translation, t),
            rotation: rot,
            scale: self.scale.lerp(other.scale, t),
        }
    }

    /// Concatenates parent component-space TRS with a child local-space TRS.
    #[must_use]
    pub fn mul_trs(self, child: Self) -> Self {
        let parent_rot = safe_normalize_quat(self.rotation);
        let child_rot = safe_normalize_quat(child.rotation);
        Self {
            translation: self.translation + parent_rot * (self.scale * child.translation),
            rotation: safe_normalize_quat(parent_rot * child_rot),
            scale: self.scale * child.scale,
        }
    }

    /// Converts this TRS transform into a 4x4 homogeneous affine matrix.
    #[must_use]
    pub fn to_mat4(self) -> Mat4 {
        Mat4::from_scale_rotation_translation(
            self.scale,
            safe_normalize_quat(self.rotation),
            self.translation,
        )
    }

    /// Decomposes a 4x4 homogeneous matrix into [`JointTrs`].
    #[must_use]
    pub fn from_mat4(mat: Mat4) -> Self {
        let (scale, rotation, translation) = mat.to_scale_rotation_translation();
        Self {
            translation,
            rotation: safe_normalize_quat(rotation),
            scale,
        }
    }
}

/// Evaluates component-space (model-space) poses from local poses and parent indices.
///
/// Supports both topological order (`parent < child`) in a single linear pass and arbitrary
/// parent ordering with cycle protection.
#[must_use]
pub fn evaluate_component_space_poses(
    parents: &[Option<usize>],
    local_poses: &[JointTrs],
) -> Vec<JointTrs> {
    let n = parents.len().min(local_poses.len());
    let mut out: Vec<JointTrs> = Vec::with_capacity(n);
    let mut resolved = vec![false; n];

    for i in 0..n {
        let local = local_poses[i].normalized();
        match parents[i] {
            Some(p) if p < i && p < n => {
                out.push(out[p].mul_trs(local));
                resolved[i] = true;
            }
            Some(p) if p < n && p != i => {
                out.push(local);
            }
            _ => {
                out.push(local);
                resolved[i] = true;
            }
        }
    }

    // Resolve any out-of-order parent chains safely with cycle bounding.
    for i in 0..n {
        if resolved[i] {
            continue;
        }
        let mut chain = Vec::new();
        let mut curr = Some(i);
        let mut steps = 0;
        let mut base_cs = JointTrs::IDENTITY;
        while let Some(idx) = curr {
            if idx >= n || steps >= n {
                break;
            }
            if resolved[idx] {
                base_cs = out[idx];
                break;
            }
            chain.push(idx);
            curr = parents[idx];
            steps += 1;
        }
        let mut acc = base_cs;
        for &idx in chain.iter().rev() {
            acc = acc.mul_trs(local_poses[idx].normalized());
            out[idx] = acc;
            resolved[idx] = true;
        }
    }

    out
}

/// Canonical humanoid joint slots used by procedural crafters, warpers, and IK solvers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(usize)]
pub enum HumanoidBone {
    Pelvis = 0,
    Spine01 = 1,
    Spine02 = 2,
    Spine03 = 3,
    Neck = 4,
    Head = 5,
    LeftClavicle = 6,
    LeftUpperArm = 7,
    LeftForearm = 8,
    LeftHand = 9,
    RightClavicle = 10,
    RightUpperArm = 11,
    RightForearm = 12,
    RightHand = 13,
    LeftThigh = 14,
    LeftShin = 15,
    LeftFoot = 16,
    LeftToe = 17,
    RightThigh = 18,
    RightShin = 19,
    RightFoot = 20,
    RightToe = 21,
}

impl HumanoidBone {
    /// Total number of canonical humanoid bone slots.
    pub const COUNT: usize = 22;

    /// All canonical humanoid bone slots in hierarchical order.
    pub const ALL: [Self; Self::COUNT] = [
        Self::Pelvis,
        Self::Spine01,
        Self::Spine02,
        Self::Spine03,
        Self::Neck,
        Self::Head,
        Self::LeftClavicle,
        Self::LeftUpperArm,
        Self::LeftForearm,
        Self::LeftHand,
        Self::RightClavicle,
        Self::RightUpperArm,
        Self::RightForearm,
        Self::RightHand,
        Self::LeftThigh,
        Self::LeftShin,
        Self::LeftFoot,
        Self::LeftToe,
        Self::RightThigh,
        Self::RightShin,
        Self::RightFoot,
        Self::RightToe,
    ];

    /// Canonical snake_case joint name.
    #[must_use]
    pub const fn canonical_name(self) -> &'static str {
        match self {
            Self::Pelvis => "pelvis",
            Self::Spine01 => "spine_01",
            Self::Spine02 => "spine_02",
            Self::Spine03 => "spine_03",
            Self::Neck => "neck",
            Self::Head => "head",
            Self::LeftClavicle => "clavicle_l",
            Self::LeftUpperArm => "upperarm_l",
            Self::LeftForearm => "lowerarm_l",
            Self::LeftHand => "hand_l",
            Self::RightClavicle => "clavicle_r",
            Self::RightUpperArm => "upperarm_r",
            Self::RightForearm => "lowerarm_r",
            Self::RightHand => "hand_r",
            Self::LeftThigh => "thigh_l",
            Self::LeftShin => "calf_l",
            Self::LeftFoot => "foot_l",
            Self::LeftToe => "ball_l",
            Self::RightThigh => "thigh_r",
            Self::RightShin => "calf_r",
            Self::RightFoot => "foot_r",
            Self::RightToe => "ball_r",
        }
    }

    /// Slot index in `0..22`.
    #[must_use]
    pub const fn slot_index(self) -> usize {
        self as usize
    }
}

/// Rig topology, rest pose, and semantic slot mapping for a humanoid skeleton.
///
/// Supports the standard 22-bone Foreplay/UE5 rig, the 24-bone Mixamo rig,
/// and arbitrary imported skeletons mapped via heuristic bone name matching.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HumanoidRigMap {
    pub bone_names: Vec<String>,
    pub parents: Vec<Option<usize>>,
    pub rest_poses: Vec<JointTrs>,
    pub slot_indices: [Option<usize>; HumanoidBone::COUNT],
}

impl Default for HumanoidRigMap {
    fn default() -> Self {
        Self::standard_humanoid()
    }
}

impl HumanoidRigMap {
    /// Builds the canonical 22-bone metric humanoid rig (`+Z` forward, `+Y` up, `+X` left).
    #[must_use]
    pub fn standard_humanoid() -> Self {
        let specs: &[(HumanoidBone, Option<HumanoidBone>, Vec3)] = &[
            (HumanoidBone::Pelvis, None, Vec3::new(0.0, 0.94, 0.0)),
            (
                HumanoidBone::Spine01,
                Some(HumanoidBone::Pelvis),
                Vec3::new(0.0, 0.12, 0.0),
            ),
            (
                HumanoidBone::Spine02,
                Some(HumanoidBone::Spine01),
                Vec3::new(0.0, 0.13, 0.0),
            ),
            (
                HumanoidBone::Spine03,
                Some(HumanoidBone::Spine02),
                Vec3::new(0.0, 0.14, 0.0),
            ),
            (
                HumanoidBone::Neck,
                Some(HumanoidBone::Spine03),
                Vec3::new(0.0, 0.14, 0.0),
            ),
            (
                HumanoidBone::Head,
                Some(HumanoidBone::Neck),
                Vec3::new(0.0, 0.10, 0.0),
            ),
            (
                HumanoidBone::LeftClavicle,
                Some(HumanoidBone::Spine03),
                Vec3::new(0.06, 0.10, 0.0),
            ),
            (
                HumanoidBone::LeftUpperArm,
                Some(HumanoidBone::LeftClavicle),
                Vec3::new(0.14, 0.0, 0.0),
            ),
            (
                HumanoidBone::LeftForearm,
                Some(HumanoidBone::LeftUpperArm),
                Vec3::new(0.0, -0.26, 0.0),
            ),
            (
                HumanoidBone::LeftHand,
                Some(HumanoidBone::LeftForearm),
                Vec3::new(0.0, -0.24, 0.0),
            ),
            (
                HumanoidBone::RightClavicle,
                Some(HumanoidBone::Spine03),
                Vec3::new(-0.06, 0.10, 0.0),
            ),
            (
                HumanoidBone::RightUpperArm,
                Some(HumanoidBone::RightClavicle),
                Vec3::new(-0.14, 0.0, 0.0),
            ),
            (
                HumanoidBone::RightForearm,
                Some(HumanoidBone::RightUpperArm),
                Vec3::new(0.0, -0.26, 0.0),
            ),
            (
                HumanoidBone::RightHand,
                Some(HumanoidBone::RightForearm),
                Vec3::new(0.0, -0.24, 0.0),
            ),
            (
                HumanoidBone::LeftThigh,
                Some(HumanoidBone::Pelvis),
                Vec3::new(0.10, -0.02, 0.0),
            ),
            (
                HumanoidBone::LeftShin,
                Some(HumanoidBone::LeftThigh),
                Vec3::new(0.0, -0.42, 0.0),
            ),
            (
                HumanoidBone::LeftFoot,
                Some(HumanoidBone::LeftShin),
                Vec3::new(0.0, -0.41, 0.0),
            ),
            (
                HumanoidBone::LeftToe,
                Some(HumanoidBone::LeftFoot),
                Vec3::new(0.0, -0.09, 0.12),
            ),
            (
                HumanoidBone::RightThigh,
                Some(HumanoidBone::Pelvis),
                Vec3::new(-0.10, -0.02, 0.0),
            ),
            (
                HumanoidBone::RightShin,
                Some(HumanoidBone::RightThigh),
                Vec3::new(0.0, -0.42, 0.0),
            ),
            (
                HumanoidBone::RightFoot,
                Some(HumanoidBone::RightShin),
                Vec3::new(0.0, -0.41, 0.0),
            ),
            (
                HumanoidBone::RightToe,
                Some(HumanoidBone::RightFoot),
                Vec3::new(0.0, -0.09, 0.12),
            ),
        ];

        let mut bone_names = Vec::with_capacity(specs.len());
        let mut parents = Vec::with_capacity(specs.len());
        let mut rest_poses = Vec::with_capacity(specs.len());
        let mut slot_indices = [None; HumanoidBone::COUNT];

        for (idx, (bone, parent, offset)) in specs.iter().enumerate() {
            bone_names.push(bone.canonical_name().to_string());
            parents.push(parent.map(HumanoidBone::slot_index));
            rest_poses.push(JointTrs::from_translation(*offset));
            slot_indices[bone.slot_index()] = Some(idx);
        }

        Self {
            bone_names,
            parents,
            rest_poses,
            slot_indices,
        }
    }

    /// Builds a 24-bone Mixamo-compatible humanoid rig matching `mixamorig:*` joint names.
    #[must_use]
    pub fn mixamo_24() -> Self {
        let base = Self::standard_humanoid();
        let bone_names = vec![
            "mixamorig:Hips".to_string(),
            "mixamorig:Spine".to_string(),
            "mixamorig:Spine1".to_string(),
            "mixamorig:Spine2".to_string(),
            "mixamorig:Neck".to_string(),
            "mixamorig:Head".to_string(),
            "mixamorig:LeftShoulder".to_string(),
            "mixamorig:LeftArm".to_string(),
            "mixamorig:LeftForeArm".to_string(),
            "mixamorig:LeftHand".to_string(),
            "mixamorig:RightShoulder".to_string(),
            "mixamorig:RightArm".to_string(),
            "mixamorig:RightForeArm".to_string(),
            "mixamorig:RightHand".to_string(),
            "mixamorig:LeftUpLeg".to_string(),
            "mixamorig:LeftLeg".to_string(),
            "mixamorig:LeftFoot".to_string(),
            "mixamorig:LeftToeBase".to_string(),
            "mixamorig:RightUpLeg".to_string(),
            "mixamorig:RightLeg".to_string(),
            "mixamorig:RightFoot".to_string(),
            "mixamorig:RightToeBase".to_string(),
            "mixamorig:HeadTop_End".to_string(),
            "mixamorig:HeadFront".to_string(),
        ];
        let mut parents = base.parents;
        let mut rest_poses = base.rest_poses;
        let head_idx = HumanoidBone::Head.slot_index();
        parents.push(Some(head_idx));
        rest_poses.push(JointTrs::from_translation(Vec3::new(0.0, 0.18, 0.0)));
        parents.push(Some(head_idx));
        rest_poses.push(JointTrs::from_translation(Vec3::new(0.0, 0.08, 0.12)));

        Self::from_skeleton(bone_names, parents, rest_poses)
    }

    /// Constructs a [`HumanoidRigMap`] from arbitrary bone names, parent links, and rest transforms.
    ///
    /// Automatically maps Mixamo, UE5 Mannequin, Godot `SkeletonProfileHumanoid`, and generic joint names.
    #[must_use]
    pub fn from_skeleton(
        bone_names: Vec<String>,
        parents: Vec<Option<usize>>,
        rest_poses: Vec<JointTrs>,
    ) -> Self {
        let mut slot_indices = [None; HumanoidBone::COUNT];
        for (idx, name) in bone_names.iter().enumerate() {
            if let Some(bone) = classify_humanoid_bone_name(name)
                && slot_indices[bone.slot_index()].is_none()
            {
                slot_indices[bone.slot_index()] = Some(idx);
            }
        }
        Self {
            bone_names,
            parents,
            rest_poses,
            slot_indices,
        }
    }

    /// Number of bones in the mapped skeleton.
    #[must_use]
    pub fn bone_count(&self) -> usize {
        self.bone_names.len()
    }

    /// Resolves a canonical humanoid bone slot to a skeleton joint index.
    #[must_use]
    pub fn bone_index(&self, bone: HumanoidBone) -> Option<usize> {
        self.slot_indices[bone.slot_index()]
    }

    /// Looks up a skeleton joint index by exact or ASCII case-insensitive name.
    #[must_use]
    pub fn find_bone(&self, name: &str) -> Option<usize> {
        self.bone_names.iter().position(|b| b == name).or_else(|| {
            self.bone_names
                .iter()
                .position(|b| b.eq_ignore_ascii_case(name))
        })
    }

    /// Returns a [`HumanoidPoseTrs`] initialized to the rig's rest pose.
    #[must_use]
    pub fn rest_pose(&self) -> HumanoidPoseTrs {
        HumanoidPoseTrs {
            joints: self.rest_poses.clone(),
        }
    }
}

fn classify_humanoid_bone_name(raw_name: &str) -> Option<HumanoidBone> {
    let lower = raw_name
        .trim()
        .strip_prefix("mixamorig:")
        .unwrap_or(raw_name.trim())
        .to_ascii_lowercase();
    let compact: String = lower
        .chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .collect();

    match compact.as_str() {
        "hips" | "pelvis" | "rootpelvis" => Some(HumanoidBone::Pelvis),
        "spine" | "spine01" => Some(HumanoidBone::Spine01),
        "spine1" | "spine02" | "chest" => Some(HumanoidBone::Spine02),
        "spine2" | "spine03" | "upperchest" => Some(HumanoidBone::Spine03),
        "neck" | "neck01" => Some(HumanoidBone::Neck),
        "head" => Some(HumanoidBone::Head),
        "leftshoulder" | "claviclel" | "lclavicle" | "leftclavicle" => {
            Some(HumanoidBone::LeftClavicle)
        }
        "leftarm" | "leftupperarm" | "upperarml" | "lupperarm" => Some(HumanoidBone::LeftUpperArm),
        "leftforearm" | "leftlowerarm" | "lowerarml" | "forearml" => {
            Some(HumanoidBone::LeftForearm)
        }
        "lefthand" | "handl" | "lhand" => Some(HumanoidBone::LeftHand),
        "rightshoulder" | "clavicler" | "rclavicle" | "rightclavicle" => {
            Some(HumanoidBone::RightClavicle)
        }
        "rightarm" | "rightupperarm" | "upperarmr" | "rupperarm" => {
            Some(HumanoidBone::RightUpperArm)
        }
        "rightforearm" | "rightlowerarm" | "lowerarmr" | "forearmr" => {
            Some(HumanoidBone::RightForearm)
        }
        "righthand" | "handr" | "rhand" => Some(HumanoidBone::RightHand),
        "leftupleg" | "leftupperleg" | "thighl" | "leftthigh" => Some(HumanoidBone::LeftThigh),
        "leftleg" | "leftlowerleg" | "calfl" | "leftshin" | "shinl" => Some(HumanoidBone::LeftShin),
        "leftfoot" | "footl" | "lfoot" => Some(HumanoidBone::LeftFoot),
        "lefttoebase" | "lefttoes" | "balll" | "toel" | "lefttoe" => Some(HumanoidBone::LeftToe),
        "rightupleg" | "rightupperleg" | "thighr" | "rightthigh" => Some(HumanoidBone::RightThigh),
        "rightleg" | "rightlowerleg" | "calfr" | "rightshin" | "shinr" => {
            Some(HumanoidBone::RightShin)
        }
        "rightfoot" | "footr" | "rfoot" => Some(HumanoidBone::RightFoot),
        "righttoebase" | "righttoes" | "ballr" | "toer" | "righttoe" => {
            Some(HumanoidBone::RightToe)
        }
        _ => None,
    }
}

/// Complete per-joint local TRS pose buffer for an articulated skeleton.
#[derive(Clone, Debug, PartialEq, Default, Serialize, Deserialize)]
pub struct HumanoidPoseTrs {
    pub joints: Vec<JointTrs>,
}

impl HumanoidPoseTrs {
    /// Creates a pose from an explicit vector of local [`JointTrs`] transforms.
    #[must_use]
    pub fn new(joints: Vec<JointTrs>) -> Self {
        Self { joints }
    }

    /// Creates a pose initialized to `rig.rest_poses`.
    #[must_use]
    pub fn from_rest(rig: &HumanoidRigMap) -> Self {
        rig.rest_pose()
    }

    /// Number of joints in this pose.
    #[must_use]
    pub fn len(&self) -> usize {
        self.joints.len()
    }

    /// Returns `true` if the pose has zero joints.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.joints.is_empty()
    }

    /// Blends `self` toward `other` across all joints using shortest-arc [`JointTrs::slerp`].
    #[must_use]
    pub fn slerp(&self, other: &Self, alpha: f32) -> Self {
        let count = self.joints.len().min(other.joints.len());
        let mut joints = Vec::with_capacity(count);
        for i in 0..count {
            joints.push(self.joints[i].slerp(other.joints[i], alpha));
        }
        Self { joints }
    }

    /// Evaluates component-space poses using `parents`.
    #[must_use]
    pub fn evaluate_component_space(&self, parents: &[Option<usize>]) -> Vec<JointTrs> {
        evaluate_component_space_poses(parents, &self.joints)
    }
}

/// Per-bone hierarchical feather weights (`0.0..=1.0`) for layered pose blending.
#[derive(Clone, Debug, PartialEq, Default, Serialize, Deserialize)]
pub struct BoneFeatherMask {
    pub weights: Vec<f32>,
}

impl BoneFeatherMask {
    /// Creates a uniform mask with `bone_count` entries initialized to `default_weight`.
    #[must_use]
    pub fn new(bone_count: usize, default_weight: f32) -> Self {
        Self {
            weights: vec![default_weight.clamp(0.0, 1.0); bone_count],
        }
    }

    /// Builder helper setting a single bone's weight (`0.0..=1.0`).
    #[must_use]
    pub fn with_weight(mut self, bone_idx: usize, weight: f32) -> Self {
        self.set_weight(bone_idx, weight);
        self
    }

    /// Mutates a single bone's weight (`0.0..=1.0`).
    pub fn set_weight(&mut self, bone_idx: usize, weight: f32) {
        if let Some(slot) = self.weights.get_mut(bone_idx) {
            *slot = weight.clamp(0.0, 1.0);
        }
    }

    /// Returns the weight for `bone_idx` (`0.0` if out of bounds).
    #[must_use]
    pub fn weight(&self, bone_idx: usize) -> f32 {
        self.weights.get(bone_idx).copied().unwrap_or(0.0)
    }

    /// Builds a feathered mask from `(bone_name, weight)` overrides with hierarchical inheritance.
    ///
    /// Bones without an explicit override inherit their parent's resolved weight, allowing a concise
    /// specification like `[("pelvis", 0.0), ("spine_01", 0.35), ("spine_02", 0.70), ("spine_03", 1.0)]`
    /// to automatically assign `1.0` to neck, head, and arms while keeping legs at `0.0`.
    #[must_use]
    pub fn from_hierarchical_overrides(
        parents: &[Option<usize>],
        bone_names: &[String],
        overrides: &[(&str, f32)],
    ) -> Self {
        let n = parents.len().min(bone_names.len());
        let mut explicit = vec![None; n];
        for (i, name) in bone_names.iter().enumerate().take(n) {
            for &(target, w) in overrides {
                if name.eq_ignore_ascii_case(target) {
                    explicit[i] = Some(w.clamp(0.0, 1.0));
                }
            }
        }

        let mut weights = vec![0.0_f32; n];
        let mut resolved = vec![false; n];
        for i in 0..n {
            resolve_inherited_weight(i, parents, &explicit, &mut weights, &mut resolved, 0);
        }
        Self { weights }
    }

    /// Preset upper-body feathered mask (`pelvis = 0.0`, `spine_01 = 0.35`, `spine_02 = 0.70`,
    /// `spine_03..head & arms = 1.0`, legs = `0.0`).
    #[must_use]
    pub fn upper_body_feathered(rig: &HumanoidRigMap) -> Self {
        let mut explicit = vec![None; rig.bone_count()];
        if let Some(i) = rig.bone_index(HumanoidBone::Pelvis) {
            explicit[i] = Some(0.0);
        }
        if let Some(i) = rig.bone_index(HumanoidBone::Spine01) {
            explicit[i] = Some(0.35);
        }
        if let Some(i) = rig.bone_index(HumanoidBone::Spine02) {
            explicit[i] = Some(0.70);
        }
        if let Some(i) = rig.bone_index(HumanoidBone::Spine03) {
            explicit[i] = Some(1.0);
        }
        let n = rig.bone_count();
        let mut weights = vec![0.0_f32; n];
        let mut resolved = vec![false; n];
        for i in 0..n {
            resolve_inherited_weight(i, &rig.parents, &explicit, &mut weights, &mut resolved, 0);
        }
        Self { weights }
    }
}

fn resolve_inherited_weight(
    idx: usize,
    parents: &[Option<usize>],
    explicit: &[Option<f32>],
    weights: &mut [f32],
    resolved: &mut [bool],
    depth: usize,
) -> f32 {
    if resolved[idx] {
        return weights[idx];
    }
    if depth >= parents.len() {
        return explicit[idx].unwrap_or(0.0);
    }
    let val = if let Some(w) = explicit[idx] {
        w
    } else if let Some(p) = parents[idx]
        && p < parents.len()
        && p != idx
    {
        resolve_inherited_weight(p, parents, explicit, weights, resolved, depth + 1)
    } else {
        0.0
    };
    weights[idx] = val;
    resolved[idx] = true;
    val
}

/// UE `LayeredBlendPerBone` upgrade: blends `base` and `overlay` per bone using `mask * global_weight`.
#[must_use]
pub fn blend_layered_per_bone(
    base: &HumanoidPoseTrs,
    overlay: &HumanoidPoseTrs,
    mask: &BoneFeatherMask,
    global_weight: f32,
) -> HumanoidPoseTrs {
    let gw = global_weight.clamp(0.0, 1.0);
    let count = base.joints.len().min(overlay.joints.len());
    let mut joints = Vec::with_capacity(count);
    for i in 0..count {
        let w = (mask.weight(i) * gw).clamp(0.0, 1.0);
        joints.push(base.joints[i].slerp(overlay.joints[i], w));
    }
    HumanoidPoseTrs { joints }
}

/// Extracts a local-space additive delta pose from `(reference -> additive)`.
///
/// Computes `delta_rot = ref_rot.inverse() * additive_rot` (hemisphere-aligned to identity),
/// `delta_trans = additive_trans - ref_trans`, and `delta_scale = additive_scale - ref_scale`.
#[must_use]
pub fn extract_additive_delta(
    reference: &HumanoidPoseTrs,
    additive: &HumanoidPoseTrs,
) -> HumanoidPoseTrs {
    let count = reference.joints.len().min(additive.joints.len());
    let mut joints = Vec::with_capacity(count);
    for i in 0..count {
        let r = reference.joints[i].normalized();
        let a = additive.joints[i].normalized();
        let delta_rot = hemisphere_align(Quat::IDENTITY, r.rotation.inverse() * a.rotation);
        joints.push(JointTrs {
            translation: a.translation - r.translation,
            rotation: delta_rot,
            scale: a.scale - r.scale,
        });
    }
    HumanoidPoseTrs { joints }
}

/// Applies a local-space additive delta pose onto `base` with optional per-bone feather masking.
///
/// Computes `out_rot = (base_rot * Quat::IDENTITY.slerp(delta_rot, w)).normalize()`.
#[must_use]
pub fn apply_local_additive_pose(
    base: &HumanoidPoseTrs,
    additive_delta: &HumanoidPoseTrs,
    weight: f32,
    mask: Option<&BoneFeatherMask>,
) -> HumanoidPoseTrs {
    let base_w = weight.clamp(0.0, 1.0);
    let count = base.joints.len().min(additive_delta.joints.len());
    let mut joints = Vec::with_capacity(count);
    for i in 0..count {
        let w = match mask {
            Some(m) => (base_w * m.weight(i)).clamp(0.0, 1.0),
            None => base_w,
        };
        let b = base.joints[i].normalized();
        let d = &additive_delta.joints[i];
        let delta_rot = hemisphere_align(Quat::IDENTITY, d.rotation);
        let scaled_rot = safe_normalize_quat(Quat::IDENTITY.slerp(delta_rot, w));
        joints.push(JointTrs {
            translation: b.translation + d.translation * w,
            rotation: safe_normalize_quat(b.rotation * scaled_rot),
            scale: b.scale + d.scale * w,
        });
    }
    HumanoidPoseTrs { joints }
}

/// Extracts a mesh/component-space additive delta pose from `(reference -> additive)`.
///
/// Component-space rotations satisfy `delta_cs_rot * ref_cs_rot == additive_cs_rot`, while
/// translation and scale remain local-space offsets so applying to `reference` at `weight = 1.0`
/// recovers `additive` identically.
#[must_use]
pub fn extract_mesh_space_additive_delta(
    parents: &[Option<usize>],
    reference: &HumanoidPoseTrs,
    additive: &HumanoidPoseTrs,
) -> HumanoidPoseTrs {
    let ref_cs = evaluate_component_space_poses(parents, &reference.joints);
    let add_cs = evaluate_component_space_poses(parents, &additive.joints);
    let count = ref_cs.len().min(add_cs.len());
    let mut joints = Vec::with_capacity(count);

    for i in 0..count {
        let delta_cs_rot = hemisphere_align(
            Quat::IDENTITY,
            add_cs[i].rotation * ref_cs[i].rotation.inverse(),
        );
        joints.push(JointTrs {
            translation: additive.joints[i].translation - reference.joints[i].translation,
            rotation: delta_cs_rot,
            scale: additive.joints[i].scale - reference.joints[i].scale,
        });
    }
    HumanoidPoseTrs { joints }
}

/// Applies a mesh/component-space additive delta onto `base` so leans, recoil, and breathing
/// act around mesh axes regardless of how the base clip twists parent bones.
#[must_use]
pub fn apply_mesh_space_additive_pose(
    parents: &[Option<usize>],
    base: &HumanoidPoseTrs,
    mesh_delta: &HumanoidPoseTrs,
    weight: f32,
    mask: Option<&BoneFeatherMask>,
) -> HumanoidPoseTrs {
    let base_w = weight.clamp(0.0, 1.0);
    let base_cs = evaluate_component_space_poses(parents, &base.joints);
    let n = base
        .joints
        .len()
        .min(mesh_delta.joints.len())
        .min(base_cs.len());

    let mut out_cs_rot = Vec::with_capacity(n);
    for (i, base_j) in base_cs.iter().enumerate().take(n) {
        let w = match mask {
            Some(m) => (base_w * m.weight(i)).clamp(0.0, 1.0),
            None => base_w,
        };
        let dq = hemisphere_align(Quat::IDENTITY, mesh_delta.joints[i].rotation);
        let weighted_dq = safe_normalize_quat(Quat::IDENTITY.slerp(dq, w));
        out_cs_rot.push(safe_normalize_quat(weighted_dq * base_j.rotation));
    }

    let mut joints = Vec::with_capacity(n);
    for i in 0..n {
        let w = match mask {
            Some(m) => (base_w * m.weight(i)).clamp(0.0, 1.0),
            None => base_w,
        };
        let local_rot = match parents.get(i).copied().flatten() {
            Some(p) if p < n && p != i => {
                safe_normalize_quat(out_cs_rot[p].inverse() * out_cs_rot[i])
            }
            _ => out_cs_rot[i],
        };
        joints.push(JointTrs {
            translation: base.joints[i].translation + mesh_delta.joints[i].translation * w,
            rotation: local_rot,
            scale: base.joints[i].scale + mesh_delta.joints[i].scale * w,
        });
    }
    HumanoidPoseTrs { joints }
}

/// Normalized foot-contact event categories for phase sync groups.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum FootSyncEventKind {
    LeftHeelStrike,
    LeftToeOff,
    RightHeelStrike,
    RightToeOff,
    Custom(u32),
}

/// Foot contact timing marker placed in normalized gait cycle phase `[0.0, 1.0)`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct FootSyncMarker {
    pub kind: FootSyncEventKind,
    pub phase: f32,
}

impl FootSyncMarker {
    /// Creates a new [`FootSyncMarker`] with phase wrapped onto `[0.0, 1.0)`.
    #[must_use]
    pub fn new(kind: FootSyncEventKind, phase: f32) -> Self {
        Self {
            kind,
            phase: phase.rem_euclid(1.0),
        }
    }
}

/// Per-joint linear and angular velocity used by Bollo velocity-difference inertialization.
#[derive(Clone, Copy, Debug, PartialEq, Default, Serialize, Deserialize)]
pub struct JointVelocity {
    pub linear: Vec3,
    pub angular: Vec3,
}

/// Computes per-joint linear and angular velocities via finite difference between two poses.
#[must_use]
pub fn compute_pose_velocities(
    prev_pose: &HumanoidPoseTrs,
    next_pose: &HumanoidPoseTrs,
    dt: f32,
) -> Vec<JointVelocity> {
    let safe_dt = dt.max(1e-5);
    let n = prev_pose.joints.len().min(next_pose.joints.len());
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let p0 = prev_pose.joints[i].normalized();
        let p1 = next_pose.joints[i].normalized();
        let linear = (p1.translation - p0.translation) / safe_dt;
        let dq = hemisphere_align(Quat::IDENTITY, p1.rotation * p0.rotation.inverse());
        let (axis, angle) = dq.to_axis_angle();
        let angular = if angle.abs() > 1e-6 {
            axis * (angle / safe_dt)
        } else {
            Vec3::ZERO
        };
        out.push(JointVelocity { linear, angular });
    }
    out
}

/// Sampled TRS animation clip with topology metadata, authored ground speed, and sync markers.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AuthoredTrsClip {
    pub name: String,
    pub sample_fps: f32,
    pub duration: f32,
    pub looping: bool,
    pub authored_speed_mps: f32,
    pub bone_names: Vec<String>,
    pub parents: Vec<Option<usize>>,
    pub rest_poses: Vec<JointTrs>,
    pub frames: Vec<HumanoidPoseTrs>,
    pub sync_markers: Vec<FootSyncMarker>,
}

impl AuthoredTrsClip {
    /// Returns the number of sampled frames in this clip.
    #[must_use]
    pub fn frame_count(&self) -> usize {
        self.frames.len()
    }

    /// Samples the clip at `time_s` seconds using shortest-arc TRS slerp between adjacent frames.
    #[must_use]
    pub fn sample_pose(&self, time_s: f32) -> HumanoidPoseTrs {
        if self.frames.is_empty() {
            return HumanoidPoseTrs::default();
        }
        if self.frames.len() == 1 || self.duration <= 1e-6 {
            return self.frames[0].clone();
        }

        let t = if self.looping {
            time_s.rem_euclid(self.duration)
        } else {
            time_s.clamp(0.0, self.duration)
        };

        let last_idx = self.frames.len() - 1;
        let pos = (t / self.duration) * (last_idx as f32);
        let idx0 = (pos.floor() as usize).min(last_idx);
        let idx1 = if idx0 < last_idx {
            idx0 + 1
        } else if self.looping {
            0
        } else {
            last_idx
        };
        let frac = (pos - (idx0 as f32)).clamp(0.0, 1.0);
        self.frames[idx0].slerp(&self.frames[idx1], frac)
    }

    /// Samples the clip at normalized phase `phase in [0.0, 1.0)`.
    #[must_use]
    pub fn sample_pose_at_phase(&self, phase: f32) -> HumanoidPoseTrs {
        self.sample_pose(phase.rem_euclid(1.0) * self.duration)
    }

    /// Samples both the pose and finite-difference per-joint velocities at `time_s`.
    #[must_use]
    pub fn sample_pose_and_velocities(
        &self,
        time_s: f32,
        probe_dt: f32,
    ) -> (HumanoidPoseTrs, Vec<JointVelocity>) {
        let h = probe_dt.max(1e-4);
        let pose = self.sample_pose(time_s);
        let prev = self.sample_pose(time_s - h);
        let next = self.sample_pose(time_s + h);
        let vels = compute_pose_velocities(&prev, &next, 2.0 * h);
        (pose, vels)
    }
}

// ============================================================================
// 2. Bollo GDC 2018 Velocity-Difference Quintic Inertialization
// ============================================================================

/// Exact C2-continuous quintic scalar decay polynomial from Bollo (GDC 2018).
///
/// Evaluates:
/// `x(t) = A*t^5 + B*t^4 + C*t^3 + 0.5*a0*t^2 + v*t + x0`
/// over `[0, t1]` and `0.0` for `t >= t1`, where:
/// - opening rate `v` is clamped to `<= 0` in the offset-closing direction,
/// - transition horizon is shortened to `t1 = min(duration, -5 * x0 / v)` when `v < 0`,
/// - `a0 = (-8*v*t1 - 20*x0) / t1^2`, guaranteeing `x(t)` never crosses zero.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct QuinticScalarDecay {
    /// Initial non-negative offset magnitude.
    pub x0: f32,
    /// Clamped non-positive closing velocity (`<= 0.0`).
    pub v0: f32,
    /// Initial acceleration chosen so `x(t)` never overshoots zero.
    pub a0: f32,
    /// Effective transition duration `t1 <= requested_duration`.
    pub t1: f32,
    /// Quintic `t^5` coefficient.
    pub a: f32,
    /// Quartic `t^4` coefficient.
    pub b: f32,
    /// Cubic `t^3` coefficient.
    pub c: f32,
    /// Sign of the original signed offset (`+1.0` or `-1.0`).
    pub sign: f32,
    /// Internal playback elapsed time for stateful `advance` calls.
    pub elapsed: f32,
}

impl Default for QuinticScalarDecay {
    fn default() -> Self {
        Self::INACTIVE
    }
}

impl QuinticScalarDecay {
    /// Zeroed inactive decay curve.
    pub const INACTIVE: Self = Self {
        x0: 0.0,
        v0: 0.0,
        a0: 0.0,
        t1: 0.0,
        a: 0.0,
        b: 0.0,
        c: 0.0,
        sign: 1.0,
        elapsed: 0.0,
    };

    /// Constructs a Bollo GDC 2018 quintic decay from initial discrepancy `x`,
    /// velocity difference `v = v_outgoing - v_incoming`, and `duration`.
    #[must_use]
    pub fn new(x: f32, v: f32, duration: f32) -> Self {
        let x_abs = x.abs();
        if !x_abs.is_finite()
            || !v.is_finite()
            || !duration.is_finite()
            || x_abs <= 1e-6
            || duration <= 1e-6
        {
            return Self::INACTIVE;
        }

        let sign = if x < 0.0 { -1.0 } else { 1.0 };
        // Clamp opening rate in the offset-closing sign (`v <= 0`).
        let v_clamped = (v * sign).min(0.0);

        // Shorten horizon so the curve mathematically cannot overshoot zero.
        let t1 = if v_clamped < -1e-6 {
            duration.min(-5.0 * x_abs / v_clamped)
        } else {
            duration
        };

        if t1 <= 1e-6 {
            return Self::INACTIVE;
        }

        let x64 = f64::from(x_abs);
        let v64 = f64::from(v_clamped);
        let t64 = f64::from(t1);
        let vt = v64 * t64;
        let t2 = t64 * t64;
        let t3 = t2 * t64;
        let t4 = t3 * t64;
        let t5 = t4 * t64;

        let a0 = (-8.0 * vt - 20.0 * x64) / t2;
        let a = (4.0 * x64 + vt) / t5;
        let b = (-4.0 * vt - 15.0 * x64) / t4;
        let c = (6.0 * vt + 20.0 * x64) / t3;

        Self {
            x0: x_abs,
            v0: v_clamped,
            a0: a0 as f32,
            t1,
            a: a as f32,
            b: b as f32,
            c: c as f32,
            sign,
            elapsed: 0.0,
        }
    }

    /// Returns `true` if the decay is still active at `t`.
    #[inline]
    #[must_use]
    pub fn is_active_at(&self, t: f32) -> bool {
        self.t1 > 1e-6 && t < self.t1
    }

    /// Evaluates the exact quintic decay displacement at `t` seconds.
    #[must_use]
    pub fn evaluate_at(&self, t: f32) -> f32 {
        if self.t1 <= 1e-6 || t >= self.t1 {
            return 0.0;
        }
        if t <= 0.0 {
            return self.sign * self.x0;
        }

        // Recompute in f64 from x0/v0/t1 to avoid f32 subtractive cancellation near t = t1.
        let x64 = f64::from(self.x0);
        let v64 = f64::from(self.v0);
        let t64 = f64::from(self.t1);
        let vt = v64 * t64;
        let t2 = t64 * t64;
        let t3 = t2 * t64;
        let t4 = t3 * t64;
        let t5 = t4 * t64;

        let a0 = (-8.0 * vt - 20.0 * x64) / t2;
        let a = (4.0 * x64 + vt) / t5;
        let b = (-4.0 * vt - 15.0 * x64) / t4;
        let c = (6.0 * vt + 20.0 * x64) / t3;

        let tf = f64::from(t);
        let val = ((((a * tf + b) * tf + c) * tf + 0.5 * a0) * tf + v64) * tf + x64;
        self.sign * (val.max(0.0) as f32)
    }

    /// Evaluates the first derivative `dx/dt` at `t` seconds.
    #[must_use]
    pub fn derivative_at(&self, t: f32) -> f32 {
        if self.t1 <= 1e-6 || t >= self.t1 {
            return 0.0;
        }
        if t <= 0.0 {
            return self.sign * self.v0;
        }

        let x64 = f64::from(self.x0);
        let v64 = f64::from(self.v0);
        let t64 = f64::from(self.t1);
        let vt = v64 * t64;
        let t2 = t64 * t64;
        let t3 = t2 * t64;
        let t4 = t3 * t64;
        let t5 = t4 * t64;

        let a0 = (-8.0 * vt - 20.0 * x64) / t2;
        let a = (4.0 * x64 + vt) / t5;
        let b = (-4.0 * vt - 15.0 * x64) / t4;
        let c = (6.0 * vt + 20.0 * x64) / t3;

        let tf = f64::from(t);
        let dval = (((5.0 * a * tf + 4.0 * b) * tf + 3.0 * c) * tf + a0) * tf + v64;
        self.sign * (dval as f32)
    }

    /// Evaluates the second derivative `d^2x/dt^2` at `t` seconds.
    #[must_use]
    pub fn second_derivative_at(&self, t: f32) -> f32 {
        if self.t1 <= 1e-6 || t >= self.t1 {
            return 0.0;
        }
        if t <= 0.0 {
            return self.sign * self.a0;
        }

        let x64 = f64::from(self.x0);
        let v64 = f64::from(self.v0);
        let t64 = f64::from(self.t1);
        let vt = v64 * t64;
        let t2 = t64 * t64;
        let t3 = t2 * t64;
        let t4 = t3 * t64;
        let t5 = t4 * t64;

        let a0 = (-8.0 * vt - 20.0 * x64) / t2;
        let a = (4.0 * x64 + vt) / t5;
        let b = (-4.0 * vt - 15.0 * x64) / t4;
        let c = (6.0 * vt + 20.0 * x64) / t3;

        let tf = f64::from(t);
        let ddval = ((20.0 * a * tf + 12.0 * b) * tf + 6.0 * c) * tf + a0;
        self.sign * (ddval as f32)
    }

    /// Advances internal `elapsed` by `dt` and returns the value at the start of the step.
    pub fn advance(&mut self, dt: f32) -> f32 {
        let val = self.evaluate_at(self.elapsed);
        self.elapsed += dt.max(0.0);
        val
    }
}

/// Per-bone inertialized offset state capturing translation, rotation, and scale decays.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
struct BoneInertialChannel {
    trans_dir: Vec3,
    trans_decay: QuinticScalarDecay,
    rot_axis: Vec3,
    rot_decay: QuinticScalarDecay,
    scale_dir: Vec3,
    scale_decay: QuinticScalarDecay,
}

impl Default for BoneInertialChannel {
    fn default() -> Self {
        Self {
            trans_dir: Vec3::Y,
            trans_decay: QuinticScalarDecay::INACTIVE,
            rot_axis: Vec3::Y,
            rot_decay: QuinticScalarDecay::INACTIVE,
            scale_dir: Vec3::ONE,
            scale_decay: QuinticScalarDecay::INACTIVE,
        }
    }
}

/// Multi-bone Bollo velocity-difference dead-blending inertializer.
///
/// Captures pose discrepancies and `v_outgoing - v_incoming` velocity differences at transition
/// time, then blends seamlessly over a single incoming clip evaluation without double-pose blending.
#[derive(Clone, Debug, PartialEq, Default, Serialize, Deserialize)]
pub struct BonePoseInertializer {
    channels: Vec<BoneInertialChannel>,
    elapsed: f32,
    max_t1: f32,
}

impl BonePoseInertializer {
    /// Creates a new [`BonePoseInertializer`] sized for `bone_count` joints.
    #[must_use]
    pub fn new(bone_count: usize) -> Self {
        Self {
            channels: vec![BoneInertialChannel::default(); bone_count],
            elapsed: 0.0,
            max_t1: 0.0,
        }
    }

    /// Returns `true` if any bone channel still has an active inertial residual.
    #[must_use]
    pub fn is_active(&self) -> bool {
        self.max_t1 > 1e-6 && self.elapsed < self.max_t1
    }

    /// Current elapsed time since the latest [`Self::trigger_transition`] call.
    #[must_use]
    pub fn elapsed_s(&self) -> f32 {
        self.elapsed
    }

    /// Triggers a velocity-difference inertialized transition from `(outgoing_pose, outgoing_vel)`
    /// to `(incoming_pose, incoming_vel)` over `duration_s`.
    pub fn trigger_transition(
        &mut self,
        outgoing_pose: &HumanoidPoseTrs,
        outgoing_vel: &[JointVelocity],
        incoming_pose: &HumanoidPoseTrs,
        incoming_vel: &[JointVelocity],
        duration_s: f32,
    ) {
        let n = outgoing_pose.joints.len().min(incoming_pose.joints.len());
        self.channels.resize(n, BoneInertialChannel::default());
        self.elapsed = 0.0;
        self.max_t1 = 0.0;

        for i in 0..n {
            let out_j = outgoing_pose.joints[i].normalized();
            let in_j = incoming_pose.joints[i].normalized();
            let out_v = outgoing_vel.get(i).copied().unwrap_or_default();
            let in_v = incoming_vel.get(i).copied().unwrap_or_default();

            // Translation discrepancy + velocity difference
            let dx = out_j.translation - in_j.translation;
            let dv = out_v.linear - in_v.linear;
            let dx_len = dx.length();
            let (trans_dir, trans_decay) = if dx_len > 1e-6 {
                let dir = dx / dx_len;
                let v_proj = dv.dot(dir);
                (dir, QuinticScalarDecay::new(dx_len, v_proj, duration_s))
            } else {
                (Vec3::Y, QuinticScalarDecay::INACTIVE)
            };

            // Rotation discrepancy (shortest arc) + angular rate difference
            let dq = hemisphere_align(Quat::IDENTITY, out_j.rotation * in_j.rotation.inverse());
            let (raw_axis, theta0) = dq.to_axis_angle();
            let (rot_axis, rot_decay) = if theta0.abs() > 1e-6 && raw_axis.length_squared() > 1e-8 {
                let axis = raw_axis.normalize();
                let dw = out_v.angular - in_v.angular;
                let omega0 = dw.dot(axis);
                (axis, QuinticScalarDecay::new(theta0, omega0, duration_s))
            } else {
                (Vec3::Y, QuinticScalarDecay::INACTIVE)
            };

            // Scale discrepancy
            let ds = out_j.scale - in_j.scale;
            let ds_len = ds.length();
            let (scale_dir, scale_decay) = if ds_len > 1e-6 {
                (
                    ds / ds_len,
                    QuinticScalarDecay::new(ds_len, 0.0, duration_s),
                )
            } else {
                (Vec3::ONE, QuinticScalarDecay::INACTIVE)
            };

            self.max_t1 = self
                .max_t1
                .max(trans_decay.t1)
                .max(rot_decay.t1)
                .max(scale_decay.t1);

            self.channels[i] = BoneInertialChannel {
                trans_dir,
                trans_decay,
                rot_axis,
                rot_decay,
                scale_dir,
                scale_decay,
            };
        }
    }

    /// Triggers an inertialized switch directly between two [`AuthoredTrsClip`] clips,
    /// automatically sampling poses and finite-difference velocities at their respective times.
    pub fn trigger_clip_switch(
        &mut self,
        outgoing_clip: &AuthoredTrsClip,
        outgoing_time_s: f32,
        incoming_clip: &AuthoredTrsClip,
        incoming_time_s: f32,
        duration_s: f32,
    ) {
        let probe_dt = (1.0 / outgoing_clip.sample_fps.max(30.0)).min(1.0 / 60.0);
        let (out_pose, out_vel) =
            outgoing_clip.sample_pose_and_velocities(outgoing_time_s, probe_dt);
        let (in_pose, in_vel) = incoming_clip.sample_pose_and_velocities(incoming_time_s, probe_dt);
        self.trigger_transition(&out_pose, &out_vel, &in_pose, &in_vel, duration_s);
    }

    /// Evaluates the inertialized pose at `time_since_switch` using ONLY the single `incoming` pose.
    #[must_use]
    pub fn evaluate_at(
        &self,
        incoming: &HumanoidPoseTrs,
        time_since_switch: f32,
    ) -> HumanoidPoseTrs {
        if self.max_t1 <= 1e-6 || time_since_switch >= self.max_t1 {
            return incoming.clone();
        }
        let n = incoming.joints.len();
        let mut joints = Vec::with_capacity(n);
        for i in 0..n {
            let in_j = incoming.joints[i].normalized();
            let Some(ch) = self.channels.get(i) else {
                joints.push(in_j);
                continue;
            };
            let t_off = ch.trans_dir * ch.trans_decay.evaluate_at(time_since_switch);
            let theta_off = ch.rot_decay.evaluate_at(time_since_switch);
            let r_off = if theta_off.abs() > 1e-6 {
                Quat::from_axis_angle(ch.rot_axis, theta_off)
            } else {
                Quat::IDENTITY
            };
            let s_off = ch.scale_dir * ch.scale_decay.evaluate_at(time_since_switch);

            joints.push(JointTrs {
                translation: in_j.translation + t_off,
                rotation: safe_normalize_quat(r_off * in_j.rotation),
                scale: in_j.scale + s_off,
            });
        }
        HumanoidPoseTrs { joints }
    }

    /// Evaluates the inertialized pose at current `elapsed` and advances internal time by `dt`.
    pub fn advance_and_apply(&mut self, dt: f32, incoming: &HumanoidPoseTrs) -> HumanoidPoseTrs {
        let out = self.evaluate_at(incoming, self.elapsed);
        self.elapsed += dt.max(0.0);
        out
    }

    /// Computes effective inertialized pose and joint velocities at `self.elapsed`, useful for
    /// interruption-safe chaining when switching states mid-blend.
    #[must_use]
    pub fn current_effective_state(
        &self,
        current_incoming: &HumanoidPoseTrs,
        current_incoming_vel: &[JointVelocity],
    ) -> (HumanoidPoseTrs, Vec<JointVelocity>) {
        let pose = self.evaluate_at(current_incoming, self.elapsed);
        let n = current_incoming.joints.len();
        let mut vels = Vec::with_capacity(n);
        for i in 0..n {
            let in_v = current_incoming_vel.get(i).copied().unwrap_or_default();
            let Some(ch) = self.channels.get(i) else {
                vels.push(in_v);
                continue;
            };
            let lin_off_v = ch.trans_dir * ch.trans_decay.derivative_at(self.elapsed);
            let ang_off_v = ch.rot_axis * ch.rot_decay.derivative_at(self.elapsed);
            vels.push(JointVelocity {
                linear: in_v.linear + lin_off_v,
                angular: in_v.angular + ang_off_v,
            });
        }
        (pose, vels)
    }
}

// ============================================================================
// 3. Foot-Phase Sync Groups & Phase-Synced Blend Space
// ============================================================================

/// Registered clip entry inside a [`FootPhaseSyncGroup`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FootPhaseSyncEntry {
    pub clip_name: String,
    pub duration_s: f32,
    pub weight: f32,
    pub phase_offset: f32,
    pub authored_speed_mps: f32,
    pub sync_markers: Vec<FootSyncMarker>,
}

/// Leader-follower foot-phase synchronization group eliminating leg-crossing during speed transitions.
///
/// Tracks normalized gait cycle phase `phase in [0.0, 1.0)` (`0.0` = left heel strike, `0.5` = right
/// heel strike), advances via effective weighted cycle frequency `freq = sum(w_i / duration_i)`,
/// and samples every clip at `t_i = ((phase + phase_offset) % 1.0) * duration_i`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FootPhaseSyncGroup {
    pub group_name: String,
    pub phase: f32,
    pub playback_rate_scale: f32,
    pub entries: Vec<FootPhaseSyncEntry>,
}

impl Default for FootPhaseSyncGroup {
    fn default() -> Self {
        Self::new("LocomotionSync")
    }
}

impl FootPhaseSyncGroup {
    /// Creates an empty [`FootPhaseSyncGroup`].
    #[must_use]
    pub fn new(group_name: impl Into<String>) -> Self {
        Self {
            group_name: group_name.into(),
            phase: 0.0,
            playback_rate_scale: 1.0,
            entries: Vec::new(),
        }
    }

    /// Adds a clip entry to the sync group. Automatically aligns `LeftHeelStrike` if marked.
    pub fn add_clip(
        &mut self,
        clip_name: impl Into<String>,
        duration_s: f32,
        authored_speed_mps: f32,
        sync_markers: Vec<FootSyncMarker>,
    ) -> usize {
        let phase_offset = sync_markers
            .iter()
            .find(|m| m.kind == FootSyncEventKind::LeftHeelStrike)
            .map(|m| m.phase.rem_euclid(1.0))
            .unwrap_or(0.0);

        let idx = self.entries.len();
        self.entries.push(FootPhaseSyncEntry {
            clip_name: clip_name.into(),
            duration_s: duration_s.max(1e-4),
            weight: if idx == 0 { 1.0 } else { 0.0 },
            phase_offset,
            authored_speed_mps,
            sync_markers,
        });
        idx
    }

    /// Registers an [`AuthoredTrsClip`] directly into this sync group.
    pub fn add_authored_clip(&mut self, clip: &AuthoredTrsClip) -> usize {
        self.add_clip(
            clip.name.clone(),
            clip.duration,
            clip.authored_speed_mps,
            clip.sync_markers.clone(),
        )
    }

    /// Sets blend weights by clip name (entries not listed are zeroed).
    pub fn set_weights(&mut self, weights: &[(&str, f32)]) {
        for entry in &mut self.entries {
            entry.weight = 0.0;
        }
        for &(name, w) in weights {
            if let Some(entry) = self.entries.iter_mut().find(|e| e.clip_name == name) {
                entry.weight = w.max(0.0);
            }
        }
    }

    /// Sets a single clip's blend weight by name.
    pub fn set_weight(&mut self, clip_name: &str, weight: f32) {
        if let Some(entry) = self.entries.iter_mut().find(|e| e.clip_name == clip_name) {
            entry.weight = weight.max(0.0);
        }
    }

    /// Computes normalized entry weights summing to `1.0` (or `0.0` if all weights are zero).
    #[must_use]
    pub fn normalized_weights(&self) -> Vec<f32> {
        let sum: f32 = self.entries.iter().map(|e| e.weight.max(0.0)).sum();
        if sum <= 1e-6 {
            return vec![0.0; self.entries.len()];
        }
        self.entries
            .iter()
            .map(|e| e.weight.max(0.0) / sum)
            .collect()
    }

    /// Computes weighted gait cycle frequency `freq = sum(w_i / duration_i) * playback_rate_scale`.
    #[must_use]
    pub fn effective_frequency_hz(&self) -> f32 {
        let norm_w = self.normalized_weights();
        let freq: f32 = self
            .entries
            .iter()
            .zip(norm_w.iter())
            .map(|(e, &w)| w / e.duration_s.max(1e-4))
            .sum();
        freq * self.playback_rate_scale.max(0.0)
    }

    /// Advances normalized cycle phase by `dt * effective_frequency_hz()`, returning the new phase.
    pub fn advance(&mut self, dt: f32) -> f32 {
        let freq = self.effective_frequency_hz();
        self.phase = (self.phase + dt.max(0.0) * freq).rem_euclid(1.0);
        self.phase
    }

    /// Advances cycle phase and reports all [`FootSyncEventKind`] markers crossed during `dt`.
    pub fn advance_with_events(&mut self, dt: f32) -> (f32, Vec<FootSyncEventKind>) {
        let prev = self.phase;
        let freq = self.effective_frequency_hz();
        let delta = dt.max(0.0) * freq;
        let next = (prev + delta).rem_euclid(1.0);
        self.phase = next;

        let mut events = Vec::new();
        if delta <= 1e-6 {
            return (next, events);
        }

        // Emit events from the highest-weight active leader entry.
        let norm_w = self.normalized_weights();
        if let Some((leader_idx, _)) = norm_w
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
        {
            let leader = &self.entries[leader_idx];
            for marker in &leader.sync_markers {
                let canonical_m = (marker.phase - leader.phase_offset).rem_euclid(1.0);
                if phase_crossed(prev, delta, canonical_m) {
                    events.push(marker.kind);
                }
            }
        }
        (next, events)
    }

    /// Returns the exact sample time in seconds `t_i = phase_i * duration_i` for entry `idx`.
    #[must_use]
    pub fn clip_sample_time(&self, idx: usize) -> Option<f32> {
        self.entries.get(idx).map(|e| {
            let p = (self.phase + e.phase_offset).rem_euclid(1.0);
            p * e.duration_s
        })
    }

    /// Returns `(clip_name, normalized_weight, sample_time_s)` for all active entries (`weight > 0`).
    #[must_use]
    pub fn sample_times(&self) -> Vec<(&str, f32, f32)> {
        let norm_w = self.normalized_weights();
        self.entries
            .iter()
            .zip(norm_w.iter())
            .filter(|(_, w)| **w > 1e-5)
            .map(|(e, &w)| {
                let p = (self.phase + e.phase_offset).rem_euclid(1.0);
                (e.clip_name.as_str(), w, p * e.duration_s)
            })
            .collect()
    }
}

fn phase_crossed(prev: f32, delta: f32, marker_phase: f32) -> bool {
    if delta >= 1.0 {
        return true;
    }
    let m = marker_phase.rem_euclid(1.0);
    let end = prev + delta;
    if end < 1.0 {
        m > prev && m <= end
    } else {
        m > prev || m <= (end - 1.0)
    }
}

/// Output produced by [`PhaseSyncedBlendSpace::evaluate`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PhaseSyncedEvalOutput {
    pub pose: HumanoidPoseTrs,
    pub phase: f32,
    pub effective_frequency_hz: f32,
    pub effective_authored_speed_mps: f32,
    pub active_weights: Vec<(String, f32)>,
    pub triggered_events: Vec<FootSyncEventKind>,
}

/// 1D speed-indexed locomotion blend space with integrated [`FootPhaseSyncGroup`].
#[derive(Clone, Debug, PartialEq, Default, Serialize, Deserialize)]
pub struct PhaseSyncedBlendSpace {
    pub clips: Vec<(f32, AuthoredTrsClip)>,
    pub sync_group: FootPhaseSyncGroup,
}

impl PhaseSyncedBlendSpace {
    /// Creates an empty [`PhaseSyncedBlendSpace`].
    #[must_use]
    pub fn new(group_name: impl Into<String>) -> Self {
        Self {
            clips: Vec::new(),
            sync_group: FootPhaseSyncGroup::new(group_name),
        }
    }

    /// Adds a clip keyed by `speed_mps` and registers it in the internal sync group.
    pub fn add_clip(&mut self, speed_mps: f32, clip: AuthoredTrsClip) {
        if !speed_mps.is_finite() {
            return;
        }
        self.clips.push((speed_mps, clip));
        self.clips.sort_by(|a, b| a.0.total_cmp(&b.0));
        self.rebuild_sync_entries();
    }

    fn rebuild_sync_entries(&mut self) {
        let prev_phase = self.sync_group.phase;
        let rate = self.sync_group.playback_rate_scale;
        let mut group = FootPhaseSyncGroup::new(self.sync_group.group_name.clone());
        group.phase = prev_phase;
        group.playback_rate_scale = rate;
        for (_, clip) in &self.clips {
            group.add_authored_clip(clip);
        }
        self.sync_group = group;
    }

    /// Advances the synchronized phase and blends the active bracketing clips at `target_speed_mps`.
    pub fn evaluate(&mut self, target_speed_mps: f32, dt: f32) -> PhaseSyncedEvalOutput {
        if self.clips.is_empty() {
            return PhaseSyncedEvalOutput {
                pose: HumanoidPoseTrs::default(),
                phase: 0.0,
                effective_frequency_hz: 0.0,
                effective_authored_speed_mps: 0.0,
                active_weights: Vec::new(),
                triggered_events: Vec::new(),
            };
        }

        let (i0, i1, t) = if self.clips.len() == 1 || target_speed_mps <= self.clips[0].0 {
            (0, 0, 0.0)
        } else if target_speed_mps >= self.clips[self.clips.len() - 1].0 {
            let last = self.clips.len() - 1;
            (last, last, 0.0)
        } else {
            let idx = self.clips.partition_point(|p| p.0 <= target_speed_mps);
            let s0 = self.clips[idx - 1].0;
            let s1 = self.clips[idx].0;
            let span = (s1 - s0).max(1e-5);
            (
                idx - 1,
                idx,
                ((target_speed_mps - s0) / span).clamp(0.0, 1.0),
            )
        };

        for (idx, entry) in self.sync_group.entries.iter_mut().enumerate() {
            entry.weight = if i0 == i1 {
                if idx == i0 { 1.0 } else { 0.0 }
            } else if idx == i0 {
                1.0 - t
            } else if idx == i1 {
                t
            } else {
                0.0
            };
        }

        let freq = self.sync_group.effective_frequency_hz();
        let (phase, triggered_events) = self.sync_group.advance_with_events(dt);

        if i0 == i1 {
            let clip = &self.clips[i0].1;
            let sample_t = self.sync_group.clip_sample_time(i0).unwrap_or(0.0);
            let pose = clip.sample_pose(sample_t);
            return PhaseSyncedEvalOutput {
                pose,
                phase,
                effective_frequency_hz: freq,
                effective_authored_speed_mps: clip.authored_speed_mps,
                active_weights: vec![(clip.name.clone(), 1.0)],
                triggered_events,
            };
        }

        let clip_a = &self.clips[i0].1;
        let clip_b = &self.clips[i1].1;
        let t_a = self.sync_group.clip_sample_time(i0).unwrap_or(0.0);
        let t_b = self.sync_group.clip_sample_time(i1).unwrap_or(0.0);
        let pose_a = clip_a.sample_pose(t_a);
        let pose_b = clip_b.sample_pose(t_b);
        let pose = pose_a.slerp(&pose_b, t);

        let effective_authored_speed_mps =
            clip_a.authored_speed_mps * (1.0 - t) + clip_b.authored_speed_mps * t;

        PhaseSyncedEvalOutput {
            pose,
            phase,
            effective_frequency_hz: freq,
            effective_authored_speed_mps,
            active_weights: vec![(clip_a.name.clone(), 1.0 - t), (clip_b.name.clone(), t)],
            triggered_events,
        }
    }
}

// ============================================================================
// 4. Stride Warping, Orientation Warping, Look-At & Slope Foot-Plant IK
// ============================================================================

/// Configuration parameters for [`StrideWarper`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct StrideWarperConfig {
    pub min_scale: f32,
    pub max_scale: f32,
    pub leg_length_m: f32,
    pub hip_drop_factor: f32,
    pub min_authored_speed_mps: f32,
}

impl Default for StrideWarperConfig {
    fn default() -> Self {
        Self {
            min_scale: 0.40,
            max_scale: 1.65,
            leg_length_m: 0.83,
            hip_drop_factor: 0.50,
            min_authored_speed_mps: 0.10,
        }
    }
}

/// Output from [`StrideWarper::warp_foot_targets`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct StrideWarpOutput {
    pub stride_scale: f32,
    pub hip_drop_y: f32,
    pub warped_left_foot: Vec3,
    pub warped_right_foot: Vec3,
}

/// Speed/stride warper scaling foot horizontal excursion in travel direction and lowering pelvis
/// by `-0.5 * extra_reach_drop` to prevent knee hyperextension or foot skating.
#[derive(Clone, Copy, Debug, PartialEq, Default, Serialize, Deserialize)]
pub struct StrideWarper {
    pub config: StrideWarperConfig,
}

impl StrideWarper {
    /// Creates a [`StrideWarper`] with custom configuration.
    #[must_use]
    pub const fn new(config: StrideWarperConfig) -> Self {
        Self { config }
    }

    /// Computes clamped `stride_scale = (actual_speed / authored_clip_speed).clamp(min, max)`.
    #[must_use]
    pub fn compute_stride_scale(&self, actual_speed: f32, authored_clip_speed: f32) -> f32 {
        if authored_clip_speed <= self.config.min_authored_speed_mps {
            return 1.0_f32.clamp(self.config.min_scale, self.config.max_scale);
        }
        (actual_speed.max(0.0) / authored_clip_speed)
            .clamp(self.config.min_scale, self.config.max_scale)
    }

    /// Warps foot target positions along `travel_dir_xz` and computes compensating pelvis drop.
    #[must_use]
    pub fn warp_foot_targets(
        &self,
        pelvis_pos: Vec3,
        left_foot: Vec3,
        right_foot: Vec3,
        travel_dir_xz: Vec3,
        actual_speed: f32,
        authored_clip_speed: f32,
    ) -> StrideWarpOutput {
        let stride_scale = self.compute_stride_scale(actual_speed, authored_clip_speed);
        let dir = Vec3::new(travel_dir_xz.x, 0.0, travel_dir_xz.z).normalize_or(Vec3::Z);

        let warp_foot = |foot: Vec3| -> (Vec3, f32) {
            let rel = foot - pelvis_pos;
            let rel_xz = Vec3::new(rel.x, 0.0, rel.z);
            let along = rel_xz.dot(dir);
            let warped = foot + dir * (along * (stride_scale - 1.0));

            let orig_span = rel_xz.length();
            let warped_rel_xz = Vec3::new(warped.x - pelvis_pos.x, 0.0, warped.z - pelvis_pos.z);
            let warped_span = warped_rel_xz.length();

            let leg_len = self.config.leg_length_m.max(0.1);
            let vert_orig = (leg_len * leg_len - orig_span * orig_span).max(0.0).sqrt();
            let vert_warped = (leg_len * leg_len - warped_span * warped_span)
                .max(0.0)
                .sqrt();
            let extra_drop = (vert_orig - vert_warped).max(0.0);
            (warped, extra_drop)
        };

        let (warped_left_foot, drop_l) = warp_foot(left_foot);
        let (warped_right_foot, drop_r) = warp_foot(right_foot);
        let extra_reach_drop = drop_l.max(drop_r);
        let hip_drop_y = -self.config.hip_drop_factor.max(0.0) * extra_reach_drop;

        StrideWarpOutput {
            stride_scale,
            hip_drop_y,
            warped_left_foot,
            warped_right_foot,
        }
    }

    /// Warps a full [`HumanoidPoseTrs`] in-place using two-bone IK to match warped foot targets.
    pub fn apply_to_pose(
        &self,
        pose: &mut HumanoidPoseTrs,
        rig: &HumanoidRigMap,
        travel_dir_xz: Vec3,
        actual_speed: f32,
        authored_clip_speed: f32,
    ) -> Option<StrideWarpOutput> {
        let pelvis_idx = rig.bone_index(HumanoidBone::Pelvis)?;
        let l_thigh = rig.bone_index(HumanoidBone::LeftThigh)?;
        let l_shin = rig.bone_index(HumanoidBone::LeftShin)?;
        let l_foot = rig.bone_index(HumanoidBone::LeftFoot)?;
        let r_thigh = rig.bone_index(HumanoidBone::RightThigh)?;
        let r_shin = rig.bone_index(HumanoidBone::RightShin)?;
        let r_foot = rig.bone_index(HumanoidBone::RightFoot)?;

        let cs = pose.evaluate_component_space(&rig.parents);
        let out = self.warp_foot_targets(
            cs[pelvis_idx].translation,
            cs[l_foot].translation,
            cs[r_foot].translation,
            travel_dir_xz,
            actual_speed,
            authored_clip_speed,
        );

        pose.joints[pelvis_idx].translation.y += out.hip_drop_y;

        let forward_pole = Vec3::new(travel_dir_xz.x, 0.0, travel_dir_xz.z).normalize_or(Vec3::Z);
        solve_and_write_leg_ik(
            pose,
            &rig.parents,
            [pelvis_idx, l_thigh, l_shin, l_foot],
            out.warped_left_foot,
            forward_pole,
            None,
        );
        solve_and_write_leg_ik(
            pose,
            &rig.parents,
            [pelvis_idx, r_thigh, r_shin, r_foot],
            out.warped_right_foot,
            forward_pole,
            None,
        );

        Some(out)
    }
}

/// Cardinal locomotion clip sector for 4-way 360-degree orientation warping.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CardinalSector {
    Forward,
    Right,
    Backward,
    Left,
}

impl CardinalSector {
    /// Center angle (radians relative to facing yaw) for this cardinal clip.
    #[must_use]
    pub const fn center_angle_rad(self) -> f32 {
        match self {
            Self::Forward => 0.0,
            Self::Right => -FRAC_PI_2,
            Self::Backward => PI,
            Self::Left => FRAC_PI_2,
        }
    }

    /// Selects the closest cardinal sector for a relative movement angle `rel_angle_rad` in `(-PI, PI]`.
    #[must_use]
    pub fn from_relative_angle(rel_angle_rad: f32) -> Self {
        let a = wrap_angle_pi(rel_angle_rad);
        if (-FRAC_PI_4..=FRAC_PI_4).contains(&a) {
            Self::Forward
        } else if a > FRAC_PI_4 && a < 3.0 * FRAC_PI_4 {
            Self::Left
        } else if a < -FRAC_PI_4 && a > -3.0 * FRAC_PI_4 {
            Self::Right
        } else {
            Self::Backward
        }
    }
}

/// Configuration for [`OrientationWarper`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct OrientationWarperConfig {
    /// Spine counter-twist weights across `[Spine01, Spine02, Spine03]` (default `[0.45, 0.32, 0.23]`).
    pub spine_counter_weights: [f32; 3],
    /// Angular smoothing rate (`Hz`).
    pub smoothing_hz: f32,
    /// Hysteresis deadband preventing rapid flipping at `±45°` / `±135°` sector boundaries.
    pub sector_hysteresis_rad: f32,
}

impl Default for OrientationWarperConfig {
    fn default() -> Self {
        Self {
            spine_counter_weights: [0.45, 0.32, 0.23],
            smoothing_hz: 16.0,
            sector_hysteresis_rad: 0.14,
        }
    }
}

/// Rotates lower-body pelvis toward travel while counter-twisting spine segments (`[0.45, 0.32, 0.23]`)
/// so 4 cardinal clips (`Fwd`, `Bwd`, `Left`, `Right`) produce smooth 360-degree strafing.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct OrientationWarper {
    pub config: OrientationWarperConfig,
    pub active_sector: CardinalSector,
    pub current_warp_rad: f32,
}

impl Default for OrientationWarper {
    fn default() -> Self {
        Self::new(OrientationWarperConfig::default())
    }
}

impl OrientationWarper {
    /// Creates a new [`OrientationWarper`].
    #[must_use]
    pub const fn new(config: OrientationWarperConfig) -> Self {
        Self {
            config,
            active_sector: CardinalSector::Forward,
            current_warp_rad: 0.0,
        }
    }

    /// Updates the cardinal sector with hysteresis and returns `(sector, residual_warp_rad)`.
    pub fn select_sector_with_hysteresis(&mut self, rel_angle_rad: f32) -> (CardinalSector, f32) {
        let a = wrap_angle_pi(rel_angle_rad);
        let current_err = wrap_angle_pi(a - self.active_sector.center_angle_rad()).abs();
        let switch_threshold = FRAC_PI_4 + self.config.sector_hysteresis_rad.max(0.0);
        if current_err > switch_threshold {
            self.active_sector = CardinalSector::from_relative_angle(a);
        }
        let residual = wrap_angle_pi(a - self.active_sector.center_angle_rad()).clamp(
            -FRAC_PI_4 - self.config.sector_hysteresis_rad,
            FRAC_PI_4 + self.config.sector_hysteresis_rad,
        );
        (self.active_sector, residual)
    }

    /// Statelessly warps `pose` for a direct `locomotion_angle_rad` within `[-PI/4, PI/4]`,
    /// rotating `Pelvis` by `+locomotion_angle_rad` and counter-twisting `Spine01..Spine03`.
    pub fn warp_pose_direct(
        pose: &mut HumanoidPoseTrs,
        rig: &HumanoidRigMap,
        locomotion_angle_rad: f32,
        spine_weights: [f32; 3],
    ) {
        let clamped = locomotion_angle_rad.clamp(-FRAC_PI_4, FRAC_PI_4);
        if let Some(pelvis) = rig.bone_index(HumanoidBone::Pelvis)
            && let Some(j) = pose.joints.get_mut(pelvis)
        {
            j.rotation = safe_normalize_quat(Quat::from_rotation_y(clamped) * j.rotation);
        }
        let spine_slots = [
            HumanoidBone::Spine01,
            HumanoidBone::Spine02,
            HumanoidBone::Spine03,
        ];
        for (slot, &w) in spine_slots.iter().zip(spine_weights.iter()) {
            if let Some(idx) = rig.bone_index(*slot)
                && let Some(j) = pose.joints.get_mut(idx)
            {
                j.rotation = safe_normalize_quat(Quat::from_rotation_y(-clamped * w) * j.rotation);
            }
        }
    }

    /// Smoothly updates cardinal sector + warp angle for 360-degree movement and applies to `pose`.
    pub fn apply_360_strafe(
        &mut self,
        pose: &mut HumanoidPoseTrs,
        rig: &HumanoidRigMap,
        rel_move_angle_rad: f32,
        dt: f32,
    ) -> (CardinalSector, f32) {
        let (sector, target_warp) = self.select_sector_with_hysteresis(rel_move_angle_rad);
        let alpha = if dt <= 0.0 {
            1.0
        } else {
            exp_smooth_alpha(self.config.smoothing_hz, dt)
        };
        let diff = wrap_angle_pi(target_warp - self.current_warp_rad);
        self.current_warp_rad = wrap_angle_pi(self.current_warp_rad + diff * alpha);

        let warp_clamped = self.current_warp_rad.clamp(-FRAC_PI_4, FRAC_PI_4);
        Self::warp_pose_direct(pose, rig, warp_clamped, self.config.spine_counter_weights);
        (sector, warp_clamped)
    }
}

/// Anatomical limits and spring settings for [`AnatomicalLookAtSolver`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct AnatomicalLookAtConfig {
    /// Maximum horizontal gaze yaw (`±66°` in radians).
    pub max_yaw_rad: f32,
    /// Minimum vertical gaze pitch (`-26°` looking down in radians).
    pub min_pitch_rad: f32,
    /// Maximum vertical gaze pitch (`+20°` looking up in radians).
    pub max_pitch_rad: f32,
    /// Fraction of gaze distributed onto the neck (`0.40`).
    pub neck_share: f32,
    /// Fraction of gaze distributed onto the head (`0.60`).
    pub head_share: f32,
    /// Critically-damped natural spring angular frequency (`rad/s`).
    pub spring_omega: f32,
}

impl Default for AnatomicalLookAtConfig {
    fn default() -> Self {
        Self {
            max_yaw_rad: 66.0_f32.to_radians(),
            min_pitch_rad: -26.0_f32.to_radians(),
            max_pitch_rad: 20.0_f32.to_radians(),
            neck_share: 0.40,
            head_share: 0.60,
            spring_omega: 14.0,
        }
    }
}

/// Output rotations and clamped gaze angles produced by [`AnatomicalLookAtSolver`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct AnatomicalLookAtOutput {
    pub clamped_yaw_rad: f32,
    pub clamped_pitch_rad: f32,
    pub neck_rotation: Quat,
    pub head_rotation: Quat,
}

/// Anatomical neck/head look-at solver distributing gaze `40%` Neck / `60%` Head,
/// clamped to human anatomical limits (`yaw: ±66°`, `pitch: -26°..+20°`) with spring damping.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct AnatomicalLookAtSolver {
    pub config: AnatomicalLookAtConfig,
    pub current_yaw_rad: f32,
    pub yaw_velocity: f32,
    pub current_pitch_rad: f32,
    pub pitch_velocity: f32,
}

impl Default for AnatomicalLookAtSolver {
    fn default() -> Self {
        Self::new(AnatomicalLookAtConfig::default())
    }
}

impl AnatomicalLookAtSolver {
    /// Creates a new [`AnatomicalLookAtSolver`].
    #[must_use]
    pub const fn new(config: AnatomicalLookAtConfig) -> Self {
        Self {
            config,
            current_yaw_rad: 0.0,
            yaw_velocity: 0.0,
            current_pitch_rad: 0.0,
            pitch_velocity: 0.0,
        }
    }

    /// Updates spring state toward clamped `(target_yaw_rad, target_pitch_rad)` over `dt` seconds.
    ///
    /// Pass `dt <= 0.0` (or large `dt`) to evaluate or snap directly.
    pub fn solve_angles(
        &mut self,
        target_yaw_rad: f32,
        target_pitch_rad: f32,
        dt: f32,
    ) -> AnatomicalLookAtOutput {
        let clamped_target_yaw =
            wrap_angle_pi(target_yaw_rad).clamp(-self.config.max_yaw_rad, self.config.max_yaw_rad);
        let clamped_target_pitch =
            target_pitch_rad.clamp(self.config.min_pitch_rad, self.config.max_pitch_rad);

        if dt > 0.0 {
            let (y, yv) = critical_spring_step(
                self.current_yaw_rad,
                self.yaw_velocity,
                clamped_target_yaw,
                self.config.spring_omega,
                dt,
            );
            let (p, pv) = critical_spring_step(
                self.current_pitch_rad,
                self.pitch_velocity,
                clamped_target_pitch,
                self.config.spring_omega,
                dt,
            );
            self.current_yaw_rad = y.clamp(-self.config.max_yaw_rad, self.config.max_yaw_rad);
            self.yaw_velocity = yv;
            self.current_pitch_rad = p.clamp(self.config.min_pitch_rad, self.config.max_pitch_rad);
            self.pitch_velocity = pv;
        } else {
            self.current_yaw_rad = clamped_target_yaw;
            self.yaw_velocity = 0.0;
            self.current_pitch_rad = clamped_target_pitch;
            self.pitch_velocity = 0.0;
        }

        let neck_yaw = self.current_yaw_rad * self.config.neck_share;
        let neck_pitch = self.current_pitch_rad * self.config.neck_share;
        let neck_rotation = Quat::from_euler(EulerRot::YXZ, neck_yaw, -neck_pitch, 0.0);
        let total_rotation = Quat::from_euler(
            EulerRot::YXZ,
            self.current_yaw_rad,
            -self.current_pitch_rad,
            0.0,
        );
        // Compute head local rotation relative to neck so `neck * head == total_rotation`
        // without Euler YXZ cross-coupling drift.
        let head_rotation = safe_normalize_quat(neck_rotation.inverse() * total_rotation);

        AnatomicalLookAtOutput {
            clamped_yaw_rad: self.current_yaw_rad,
            clamped_pitch_rad: self.current_pitch_rad,
            neck_rotation,
            head_rotation,
        }
    }

    /// Converts a character-local gaze direction (`+Z` forward, `+Y` up) to yaw/pitch and solves.
    pub fn solve_direction(&mut self, local_dir: Vec3, dt: f32) -> AnatomicalLookAtOutput {
        let dir = local_dir.normalize_or(Vec3::Z);
        let yaw = dir.x.atan2(dir.z);
        let horiz = (dir.x * dir.x + dir.z * dir.z).sqrt().max(1e-6);
        let pitch = dir.y.atan2(horiz);
        self.solve_angles(yaw, pitch, dt)
    }

    /// Applies the solved `40%` Neck / `60%` Head look-at rotations onto `pose`.
    pub fn apply_to_pose(
        &mut self,
        pose: &mut HumanoidPoseTrs,
        rig: &HumanoidRigMap,
        local_dir: Vec3,
        weight: f32,
        dt: f32,
    ) -> AnatomicalLookAtOutput {
        let out = self.solve_direction(local_dir, dt);
        let w = weight.clamp(0.0, 1.0);
        if let Some(neck_idx) = rig.bone_index(HumanoidBone::Neck)
            && let Some(j) = pose.joints.get_mut(neck_idx)
        {
            let weighted = safe_normalize_quat(Quat::IDENTITY.slerp(out.neck_rotation, w));
            j.rotation = safe_normalize_quat(weighted * j.rotation);
        }
        if let Some(head_idx) = rig.bone_index(HumanoidBone::Head)
            && let Some(j) = pose.joints.get_mut(head_idx)
        {
            let weighted = safe_normalize_quat(Quat::IDENTITY.slerp(out.head_rotation, w));
            j.rotation = safe_normalize_quat(weighted * j.rotation);
        }
        out
    }
}

fn critical_spring_step(x: f32, v: f32, target: f32, omega: f32, dt: f32) -> (f32, f32) {
    let w = omega.max(0.1);
    let e = x - target;
    let exp_term = (-w * dt).exp();
    let v_plus_we = v + w * e;
    let new_e = (e + v_plus_we * dt) * exp_term;
    let new_v = (v - w * v_plus_we * dt) * exp_term;
    (target + new_e, new_v)
}

/// Raycast ground sample under one foot for [`SlopeFootPlantSolver`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct FootGroundContact {
    /// Ground surface elevation in character root space (`0.0` = flat nominal floor).
    pub ground_height: f32,
    /// Unit surface normal under the foot.
    pub ground_normal: Vec3,
    /// Height from sole to ankle joint (`0.09` m default).
    pub ankle_height_offset: f32,
    /// Stance blend weight in `[0.0, 1.0]` (`1.0` = fully planted, `0.0` = free swing).
    pub planted_weight: f32,
}

impl Default for FootGroundContact {
    fn default() -> Self {
        Self {
            ground_height: 0.0,
            ground_normal: Vec3::Y,
            ankle_height_offset: 0.09,
            planted_weight: 1.0,
        }
    }
}

/// Configuration for [`SlopeFootPlantSolver`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SlopeFootPlantConfig {
    pub pelvis_smoothing_hz: f32,
    pub max_pelvis_drop_m: f32,
    pub max_pelvis_lift_m: f32,
    pub max_ankle_tilt_rad: f32,
}

impl Default for SlopeFootPlantConfig {
    fn default() -> Self {
        Self {
            pelvis_smoothing_hz: 14.0,
            max_pelvis_drop_m: 0.45,
            max_pelvis_lift_m: 0.15,
            max_ankle_tilt_rad: FRAC_PI_4,
        }
    }
}

/// Output telemetry produced by [`SlopeFootPlantSolver::solve_pose`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SlopeFootPlantOutput {
    pub pelvis_offset_y: f32,
    pub left_ankle_pos: Vec3,
    pub left_knee_pos: Vec3,
    pub right_ankle_pos: Vec3,
    pub right_knee_pos: Vec3,
}

/// Analytic 2-bone knee-pole leg IK, ankle ground-normal alignment, and smoothed pelvis lowering
/// (`min(left_ground_delta, right_ground_delta)`) for stairs, hills, and surf/skate decks.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SlopeFootPlantSolver {
    pub config: SlopeFootPlantConfig,
    pub smoothed_pelvis_offset_y: f32,
}

impl Default for SlopeFootPlantSolver {
    fn default() -> Self {
        Self::new(SlopeFootPlantConfig::default())
    }
}

impl SlopeFootPlantSolver {
    /// Creates a new [`SlopeFootPlantSolver`].
    #[must_use]
    pub const fn new(config: SlopeFootPlantConfig) -> Self {
        Self {
            config,
            smoothed_pelvis_offset_y: 0.0,
        }
    }

    /// Computes ground-normal alignment quaternion tilting `Vec3::Y` toward `normal` up to `max_tilt_rad`.
    #[must_use]
    pub fn clamp_slope_alignment(normal: Vec3, max_tilt_rad: f32) -> Quat {
        let n = normal.normalize_or(Vec3::Y);
        let dot = Vec3::Y.dot(n).clamp(-1.0, 1.0);
        let angle = dot.acos();
        if angle <= 1e-5 {
            return Quat::IDENTITY;
        }
        let axis = Vec3::Y.cross(n);
        if axis.length_squared() <= 1e-8 {
            return Quat::IDENTITY;
        }
        Quat::from_axis_angle(axis.normalize(), angle.min(max_tilt_rad.max(0.0)))
    }

    /// Solves pelvis lowering, dual-leg 2-bone knee-pole IK, and ankle ground-normal alignment on `pose`.
    pub fn solve_pose(
        &mut self,
        pose: &mut HumanoidPoseTrs,
        rig: &HumanoidRigMap,
        left_contact: FootGroundContact,
        right_contact: FootGroundContact,
        knee_forward_dir: Vec3,
        dt: f32,
    ) -> Option<SlopeFootPlantOutput> {
        let pelvis_idx = rig.bone_index(HumanoidBone::Pelvis)?;
        let l_thigh = rig.bone_index(HumanoidBone::LeftThigh)?;
        let l_shin = rig.bone_index(HumanoidBone::LeftShin)?;
        let l_foot = rig.bone_index(HumanoidBone::LeftFoot)?;
        let r_thigh = rig.bone_index(HumanoidBone::RightThigh)?;
        let r_shin = rig.bone_index(HumanoidBone::RightShin)?;
        let r_foot = rig.bone_index(HumanoidBone::RightFoot)?;

        let left_delta = left_contact.ground_height * left_contact.planted_weight.clamp(0.0, 1.0);
        let right_delta =
            right_contact.ground_height * right_contact.planted_weight.clamp(0.0, 1.0);
        let target_pelvis_offset = left_delta.min(right_delta).clamp(
            -self.config.max_pelvis_drop_m,
            self.config.max_pelvis_lift_m,
        );

        let alpha = if dt <= 0.0 {
            1.0
        } else {
            exp_smooth_alpha(self.config.pelvis_smoothing_hz, dt)
        };
        self.smoothed_pelvis_offset_y +=
            (target_pelvis_offset - self.smoothed_pelvis_offset_y) * alpha;

        pose.joints[pelvis_idx].translation.y += self.smoothed_pelvis_offset_y;

        let cs = pose.evaluate_component_space(&rig.parents);
        let l_fk_ankle = cs[l_foot].translation;
        let r_fk_ankle = cs[r_foot].translation;

        let lw = left_contact.planted_weight.clamp(0.0, 1.0);
        let rw = right_contact.planted_weight.clamp(0.0, 1.0);
        let target_l_ankle = Vec3::new(
            l_fk_ankle.x,
            l_fk_ankle.y * (1.0 - lw)
                + (left_contact.ground_height + left_contact.ankle_height_offset) * lw,
            l_fk_ankle.z,
        );
        let target_r_ankle = Vec3::new(
            r_fk_ankle.x,
            r_fk_ankle.y * (1.0 - rw)
                + (right_contact.ground_height + right_contact.ankle_height_offset) * rw,
            r_fk_ankle.z,
        );

        let l_slope_align = Quat::IDENTITY.slerp(
            Self::clamp_slope_alignment(left_contact.ground_normal, self.config.max_ankle_tilt_rad),
            lw,
        );
        let r_slope_align = Quat::IDENTITY.slerp(
            Self::clamp_slope_alignment(
                right_contact.ground_normal,
                self.config.max_ankle_tilt_rad,
            ),
            rw,
        );

        let pole_dir = knee_forward_dir.normalize_or(Vec3::Z);
        let (left_knee_pos, left_ankle_pos) = solve_and_write_leg_ik(
            pose,
            &rig.parents,
            [pelvis_idx, l_thigh, l_shin, l_foot],
            target_l_ankle,
            pole_dir,
            Some(l_slope_align),
        );
        let (right_knee_pos, right_ankle_pos) = solve_and_write_leg_ik(
            pose,
            &rig.parents,
            [pelvis_idx, r_thigh, r_shin, r_foot],
            target_r_ankle,
            pole_dir,
            Some(r_slope_align),
        );

        Some(SlopeFootPlantOutput {
            pelvis_offset_y: self.smoothed_pelvis_offset_y,
            left_ankle_pos,
            left_knee_pos,
            right_ankle_pos,
            right_knee_pos,
        })
    }
}

fn solve_and_write_leg_ik(
    pose: &mut HumanoidPoseTrs,
    parents: &[Option<usize>],
    chain: [usize; 4], // [pelvis, thigh, shin, foot]
    target_ankle: Vec3,
    knee_forward_dir: Vec3,
    ankle_slope_align: Option<Quat>,
) -> (Vec3, Vec3) {
    let cs = evaluate_component_space_poses(parents, &pose.joints);
    let pelvis_cs = cs[chain[0]];
    let thigh_cs = cs[chain[1]];
    let shin_cs = cs[chain[2]];
    let foot_cs = cs[chain[3]];

    let hip = thigh_cs.translation;
    let knee = shin_cs.translation;
    let ankle = foot_cs.translation;

    // `solve_two_bone_ik` takes `pole` as a 3D world/component point.
    let pole_point = knee + knee_forward_dir.normalize_or(Vec3::Z) * 0.5;
    let (new_knee, new_ankle) = solve_two_bone_ik(hip, knee, ankle, target_ankle, pole_point);

    let orig_upper_dir = (knee - hip).normalize_or(Vec3::NEG_Y);
    let new_upper_dir = (new_knee - hip).normalize_or(Vec3::NEG_Y);
    let q_thigh_delta = Quat::from_rotation_arc(orig_upper_dir, new_upper_dir);
    let new_thigh_cs_rot = safe_normalize_quat(q_thigh_delta * thigh_cs.rotation);

    pose.joints[chain[1]].rotation =
        safe_normalize_quat(pelvis_cs.rotation.inverse() * new_thigh_cs_rot);

    let rotated_lower_dir = q_thigh_delta * (ankle - knee).normalize_or(Vec3::NEG_Y);
    let new_lower_dir = (new_ankle - new_knee).normalize_or(Vec3::NEG_Y);
    let inter_shin_cs_rot = safe_normalize_quat(q_thigh_delta * shin_cs.rotation);
    let q_shin_delta = Quat::from_rotation_arc(rotated_lower_dir, new_lower_dir);
    let new_shin_cs_rot = safe_normalize_quat(q_shin_delta * inter_shin_cs_rot);

    pose.joints[chain[2]].rotation =
        safe_normalize_quat(new_thigh_cs_rot.inverse() * new_shin_cs_rot);

    if let Some(slope_q) = ankle_slope_align {
        let desired_foot_cs_rot = safe_normalize_quat(slope_q * foot_cs.rotation);
        pose.joints[chain[3]].rotation =
            safe_normalize_quat(new_shin_cs_rot.inverse() * desired_foot_cs_rot);
    }

    (new_knee, new_ankle)
}

// ============================================================================
// 5. Procedural Locomotion Clip Crafter
// ============================================================================

/// Preset locomotion style archetypes for instant in-engine clip synthesis.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum GaitArchetype {
    NeutralWalk,
    AthleticJog,
    HeroicSprint,
    /// Tuned for the colorful Suprasurfer heroine: confident contrapposto hip sway & shoulder attitude.
    HipsterSwaggerWalk,
    /// Tuned for Andreas: wide grounded stance, heavy shoulder swagger, forward brawler presence.
    HeavyBrawlerStride,
    StealthCrouchWalk,
    ExhaustedTrudge,
    BoardRideTrim,
}

/// Parametric biomechanical knobs driving procedural locomotion synthesis and clip restyling.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct GaitStyleKnobs {
    pub cadence_hz: f32,
    pub stride_length_m: f32,
    pub vertical_bounce_m: f32,
    pub hip_sway_rad: f32,
    pub hip_twist_rad: f32,
    pub pelvis_tilt_rad: f32,
    pub torso_lean_rad: f32,
    pub spine_counter_twist: f32,
    pub shoulder_swagger_rad: f32,
    pub arm_swing_rad: f32,
    pub elbow_bend_rad: f32,
    pub knee_lift_rad: f32,
    pub crouch_depth_m: f32,
    pub limp_asymmetry: f32,
    pub head_bob_m: f32,
}

impl Default for GaitStyleKnobs {
    fn default() -> Self {
        Self::from_archetype(GaitArchetype::NeutralWalk)
    }
}

impl From<GaitArchetype> for GaitStyleKnobs {
    fn from(archetype: GaitArchetype) -> Self {
        Self::from_archetype(archetype)
    }
}

impl GaitStyleKnobs {
    /// Returns tuned biomechanical knobs for a [`GaitArchetype`].
    #[must_use]
    pub const fn from_archetype(archetype: GaitArchetype) -> Self {
        match archetype {
            GaitArchetype::NeutralWalk => Self {
                cadence_hz: 0.95,
                stride_length_m: 1.50,
                vertical_bounce_m: 0.032,
                hip_sway_rad: 0.055,
                hip_twist_rad: 0.09,
                pelvis_tilt_rad: 0.02,
                torso_lean_rad: 0.04,
                spine_counter_twist: 0.90,
                shoulder_swagger_rad: 0.05,
                arm_swing_rad: 0.42,
                elbow_bend_rad: 0.30,
                knee_lift_rad: 0.48,
                crouch_depth_m: 0.0,
                limp_asymmetry: 0.0,
                head_bob_m: 0.012,
            },
            GaitArchetype::AthleticJog => Self {
                cadence_hz: 1.35,
                stride_length_m: 2.60,
                vertical_bounce_m: 0.065,
                hip_sway_rad: 0.045,
                hip_twist_rad: 0.14,
                pelvis_tilt_rad: 0.06,
                torso_lean_rad: 0.14,
                spine_counter_twist: 1.05,
                shoulder_swagger_rad: 0.07,
                arm_swing_rad: 0.72,
                elbow_bend_rad: 1.25,
                knee_lift_rad: 0.74,
                crouch_depth_m: 0.03,
                limp_asymmetry: 0.0,
                head_bob_m: 0.018,
            },
            GaitArchetype::HeroicSprint => Self {
                cadence_hz: 1.78,
                stride_length_m: 3.80,
                vertical_bounce_m: 0.085,
                hip_sway_rad: 0.04,
                hip_twist_rad: 0.19,
                pelvis_tilt_rad: 0.10,
                torso_lean_rad: 0.28,
                spine_counter_twist: 1.10,
                shoulder_swagger_rad: 0.09,
                arm_swing_rad: 0.96,
                elbow_bend_rad: 1.50,
                knee_lift_rad: 1.06,
                crouch_depth_m: 0.06,
                limp_asymmetry: 0.0,
                head_bob_m: 0.022,
            },
            GaitArchetype::HipsterSwaggerWalk => Self {
                cadence_hz: 0.92,
                stride_length_m: 1.56,
                vertical_bounce_m: 0.045,
                hip_sway_rad: 0.145,
                hip_twist_rad: 0.185,
                pelvis_tilt_rad: -0.02,
                torso_lean_rad: -0.02,
                spine_counter_twist: 1.15,
                shoulder_swagger_rad: 0.135,
                arm_swing_rad: 0.50,
                elbow_bend_rad: 0.36,
                knee_lift_rad: 0.52,
                crouch_depth_m: 0.0,
                limp_asymmetry: 0.0,
                head_bob_m: 0.016,
            },
            GaitArchetype::HeavyBrawlerStride => Self {
                cadence_hz: 0.84,
                stride_length_m: 1.72,
                vertical_bounce_m: 0.052,
                hip_sway_rad: 0.04,
                hip_twist_rad: 0.125,
                pelvis_tilt_rad: 0.05,
                torso_lean_rad: 0.11,
                spine_counter_twist: 0.85,
                shoulder_swagger_rad: 0.165,
                arm_swing_rad: 0.54,
                elbow_bend_rad: 0.58,
                knee_lift_rad: 0.44,
                crouch_depth_m: 0.055,
                limp_asymmetry: 0.0,
                head_bob_m: 0.018,
            },
            GaitArchetype::StealthCrouchWalk => Self {
                cadence_hz: 0.78,
                stride_length_m: 1.24,
                vertical_bounce_m: 0.015,
                hip_sway_rad: 0.035,
                hip_twist_rad: 0.11,
                pelvis_tilt_rad: 0.14,
                torso_lean_rad: 0.32,
                spine_counter_twist: 0.95,
                shoulder_swagger_rad: 0.04,
                arm_swing_rad: 0.28,
                elbow_bend_rad: 0.95,
                knee_lift_rad: 0.70,
                crouch_depth_m: 0.34,
                limp_asymmetry: 0.0,
                head_bob_m: 0.006,
            },
            GaitArchetype::ExhaustedTrudge => Self {
                cadence_hz: 0.68,
                stride_length_m: 1.05,
                vertical_bounce_m: 0.025,
                hip_sway_rad: 0.075,
                hip_twist_rad: 0.06,
                pelvis_tilt_rad: 0.08,
                torso_lean_rad: 0.26,
                spine_counter_twist: 0.60,
                shoulder_swagger_rad: 0.08,
                arm_swing_rad: 0.22,
                elbow_bend_rad: 0.20,
                knee_lift_rad: 0.26,
                crouch_depth_m: 0.04,
                limp_asymmetry: 0.22,
                head_bob_m: 0.024,
            },
            GaitArchetype::BoardRideTrim => Self {
                cadence_hz: 0.55,
                stride_length_m: 6.50,
                vertical_bounce_m: 0.028,
                hip_sway_rad: 0.15,
                hip_twist_rad: 0.14,
                pelvis_tilt_rad: 0.08,
                torso_lean_rad: 0.12,
                spine_counter_twist: 1.0,
                shoulder_swagger_rad: 0.11,
                arm_swing_rad: 0.24,
                elbow_bend_rad: 0.68,
                knee_lift_rad: 0.08,
                crouch_depth_m: 0.18,
                limp_asymmetry: 0.0,
                head_bob_m: 0.010,
            },
        }
    }

    /// Ground locomotion speed authored by `cadence_hz * stride_length_m` (`m/s`).
    #[must_use]
    pub fn authored_speed_mps(&self) -> f32 {
        self.cadence_hz.max(0.0) * self.stride_length_m.max(0.0)
    }
}

/// Procedural locomotion clip generator and non-destructive clip restyler.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LocomotionClipCrafter;

impl LocomotionClipCrafter {
    /// Synthesizes a seamless looping [`AuthoredTrsClip`] directly from a [`GaitArchetype`] or
    /// custom [`GaitStyleKnobs`] mapped onto `rig_map`.
    ///
    /// Guarantees exact loop continuity (`frames[0] == frames[last]`) and auto-tags normalized
    /// [`FootSyncMarker`]s (`LeftHeelStrike = 0.0`, `RightHeelStrike = 0.5`, plus toe-offs).
    #[must_use]
    pub fn synthesize_clip(
        name: impl Into<String>,
        style: impl Into<GaitStyleKnobs>,
        rig_map: &HumanoidRigMap,
        sample_fps: f32,
        num_cycles: usize,
    ) -> AuthoredTrsClip {
        let knobs: GaitStyleKnobs = style.into();
        let fps = sample_fps.max(10.0);
        let cycles = num_cycles.max(1);
        let cycle_duration = 1.0 / knobs.cadence_hz.max(0.05);
        let duration = cycle_duration * (cycles as f32);
        let intervals = ((duration * fps).round() as usize).max(8 * cycles);

        let mut frames = Vec::with_capacity(intervals + 1);
        for k in 0..=intervals {
            let phase = if k == 0 || k == intervals {
                0.0
            } else {
                ((k as f32) * (cycles as f32) / (intervals as f32)).rem_euclid(1.0)
            };
            frames.push(evaluate_procedural_gait_pose(rig_map, &knobs, phase));
        }

        let mut sync_markers = Vec::with_capacity(cycles * 4);
        let inv_cycles = 1.0 / (cycles as f32);
        for c in 0..cycles {
            let base = c as f32;
            sync_markers.push(FootSyncMarker::new(
                FootSyncEventKind::LeftHeelStrike,
                base * inv_cycles,
            ));
            sync_markers.push(FootSyncMarker::new(
                FootSyncEventKind::RightToeOff,
                (base + 0.12) * inv_cycles,
            ));
            sync_markers.push(FootSyncMarker::new(
                FootSyncEventKind::RightHeelStrike,
                (base + 0.50) * inv_cycles,
            ));
            sync_markers.push(FootSyncMarker::new(
                FootSyncEventKind::LeftToeOff,
                (base + 0.62) * inv_cycles,
            ));
        }

        AuthoredTrsClip {
            name: name.into(),
            sample_fps: fps,
            duration,
            looping: true,
            authored_speed_mps: knobs.authored_speed_mps(),
            bone_names: rig_map.bone_names.clone(),
            parents: rig_map.parents.clone(),
            rest_poses: rig_map.rest_poses.clone(),
            frames,
            sync_markers,
        }
    }

    /// Layers procedural swagger, sway, crouch, limp, and torso lean from `additive_style`
    /// onto any existing [`AuthoredTrsClip`] at `weight in [0.0, 1.0]`, preserving loop continuity.
    #[must_use]
    pub fn restyle_existing_clip(
        clip: &AuthoredTrsClip,
        additive_style: &GaitStyleKnobs,
        weight: f32,
    ) -> AuthoredTrsClip {
        let w = weight.clamp(0.0, 1.0);
        if clip.frames.is_empty() || w <= 1e-6 {
            return clip.clone();
        }

        let rig = HumanoidRigMap::from_skeleton(
            clip.bone_names.clone(),
            clip.parents.clone(),
            clip.rest_poses.clone(),
        );
        let rest_pose = rig.rest_pose();
        let frame_count = clip.frames.len();
        let mut new_frames = Vec::with_capacity(frame_count);

        for (k, frame) in clip.frames.iter().enumerate() {
            let phase = if frame_count <= 1 || (clip.looping && (k == 0 || k == frame_count - 1)) {
                0.0
            } else {
                (k as f32) / ((frame_count - 1) as f32)
            };

            let style_pose = evaluate_style_overlay_pose(&rig, additive_style, phase);
            let delta = extract_additive_delta(&rest_pose, &style_pose);
            new_frames.push(apply_local_additive_pose(frame, &delta, w, None));
        }

        let mut out = clip.clone();
        out.name = format!("{}_restyled", clip.name);
        out.frames = new_frames;
        out
    }
}

/// Evaluates a full procedural locomotion pose at normalized gait cycle phase `phase in [0.0, 1.0)`.
fn evaluate_procedural_gait_pose(
    rig: &HumanoidRigMap,
    k: &GaitStyleKnobs,
    phase: f32,
) -> HumanoidPoseTrs {
    let mut pose = rig.rest_pose();
    let theta = TAU * phase.rem_euclid(1.0);
    let limp = k.limp_asymmetry.clamp(0.0, 1.0);

    // Phase 0 = Left heel strike (`cos(0) = +1`), Phase 0.5 = Right heel strike (`cos(pi) = -1`).
    let stride_cos = theta.cos();
    let stride_sin = theta.sin();
    let double_cos = (2.0 * theta).cos();
    let double_sin = (2.0 * theta).sin();

    // Leg swing amplitude derived from stride length relative to ~0.83m leg length.
    let stride_swing = (k.stride_length_m * 0.28).clamp(0.04, 1.05);
    let left_swing = stride_swing * stride_cos;
    let right_swing = -stride_swing * (1.0 - 0.55 * limp) * stride_cos;

    // Knee flexes on swing forward (after toe-off around phase 0.65..0.95 for left, 0.15..0.45 for right).
    let crouch = k.crouch_depth_m.max(0.0);
    let crouch_hip_flex = (crouch * 1.45).clamp(0.0, 0.95);
    let crouch_knee_flex = (crouch * 2.55).clamp(0.0, 1.65);

    let left_swing_lift = (-stride_sin).max(0.0);
    let right_swing_lift = stride_sin.max(0.0) * (1.0 - 0.50 * limp);

    // Pelvis vertical bounce (2 cycles per gait cycle) + crouch + limp dip on affected right stance.
    let limp_dip = -0.06 * limp * (-stride_cos).max(0.0);
    let pelvis_bounce = -k.vertical_bounce_m * 0.5 * (1.0 + double_cos) - crouch + limp_dip;
    let pelvis_lateral = (k.hip_sway_rad * 0.22) * stride_sin;

    let pelvis_roll = k.hip_sway_rad * stride_sin + 0.09 * limp * stride_cos;
    let pelvis_yaw = k.hip_twist_rad * stride_cos;
    let pelvis_pitch = k.pelvis_tilt_rad + 0.04 * double_sin;

    if let Some(i) = rig.bone_index(HumanoidBone::Pelvis) {
        pose.joints[i].translation += Vec3::new(pelvis_lateral, pelvis_bounce, 0.0);
        pose.joints[i].rotation = safe_normalize_quat(
            Quat::from_euler(EulerRot::YXZ, pelvis_yaw, pelvis_pitch, pelvis_roll)
                * pose.joints[i].rotation,
        );
    }

    // Spine counter-twist, torso lean, and shoulder swagger distributed over 3 segments.
    let spine_counter_yaw = -pelvis_yaw * k.spine_counter_twist;
    let spine_weights = [0.45_f32, 0.32, 0.23];
    let spine_bones = [
        HumanoidBone::Spine01,
        HumanoidBone::Spine02,
        HumanoidBone::Spine03,
    ];
    for (bone, &w) in spine_bones.iter().zip(spine_weights.iter()) {
        if let Some(i) = rig.bone_index(*bone) {
            let yaw = spine_counter_yaw * w;
            let pitch = k.torso_lean_rad * w;
            let roll = (-k.hip_sway_rad * 0.45 + k.shoulder_swagger_rad * 0.35) * w * stride_sin;
            pose.joints[i].rotation = safe_normalize_quat(
                Quat::from_euler(EulerRot::YXZ, yaw, pitch, roll) * pose.joints[i].rotation,
            );
        }
    }

    // Neck & Head stabilization + head bob.
    if let Some(i) = rig.bone_index(HumanoidBone::Neck) {
        pose.joints[i].rotation = safe_normalize_quat(
            Quat::from_rotation_x(-k.torso_lean_rad * 0.35) * pose.joints[i].rotation,
        );
    }
    if let Some(i) = rig.bone_index(HumanoidBone::Head) {
        pose.joints[i].translation.y += k.head_bob_m * 0.5 * double_cos;
        pose.joints[i].rotation = safe_normalize_quat(
            Quat::from_euler(
                EulerRot::YXZ,
                -spine_counter_yaw * 0.2,
                -k.torso_lean_rad * 0.35 + k.head_bob_m * 1.8 * double_sin,
                0.0,
            ) * pose.joints[i].rotation,
        );
    }

    // Clavicles & Arms (contralateral arm swing: right arm swings forward with left leg).
    if let Some(i) = rig.bone_index(HumanoidBone::LeftClavicle) {
        pose.joints[i].rotation = safe_normalize_quat(
            Quat::from_rotation_z(k.shoulder_swagger_rad * stride_sin) * pose.joints[i].rotation,
        );
    }
    if let Some(i) = rig.bone_index(HumanoidBone::RightClavicle) {
        pose.joints[i].rotation = safe_normalize_quat(
            Quat::from_rotation_z(-k.shoulder_swagger_rad * stride_sin) * pose.joints[i].rotation,
        );
    }

    let left_arm_pitch = k.arm_swing_rad * stride_cos; // +X rot swings downward arm backward when left leg is forward
    let right_arm_pitch = -k.arm_swing_rad * (1.0 + 0.25 * limp) * stride_cos;
    if let Some(i) = rig.bone_index(HumanoidBone::LeftUpperArm) {
        pose.joints[i].rotation = safe_normalize_quat(
            Quat::from_euler(EulerRot::XYZ, left_arm_pitch, 0.0, -0.06) * pose.joints[i].rotation,
        );
    }
    if let Some(i) = rig.bone_index(HumanoidBone::RightUpperArm) {
        pose.joints[i].rotation = safe_normalize_quat(
            Quat::from_euler(EulerRot::XYZ, right_arm_pitch, 0.0, 0.06) * pose.joints[i].rotation,
        );
    }

    let left_elbow = -k.elbow_bend_rad.max(0.0) - 0.15 * (-stride_cos).max(0.0);
    let right_elbow = -k.elbow_bend_rad.max(0.0) - 0.15 * stride_cos.max(0.0);
    if let Some(i) = rig.bone_index(HumanoidBone::LeftForearm) {
        pose.joints[i].rotation =
            safe_normalize_quat(Quat::from_rotation_x(left_elbow) * pose.joints[i].rotation);
    }
    if let Some(i) = rig.bone_index(HumanoidBone::RightForearm) {
        pose.joints[i].rotation =
            safe_normalize_quat(Quat::from_rotation_x(right_elbow) * pose.joints[i].rotation);
    }

    // Legs (negative Rx swings downward leg forward toward +Z).
    let l_thigh_pitch = -(left_swing + crouch_hip_flex + 0.35 * k.knee_lift_rad * left_swing_lift);
    let r_thigh_pitch =
        -(right_swing + crouch_hip_flex + 0.35 * k.knee_lift_rad * right_swing_lift);
    let l_knee_pitch = crouch_knee_flex + k.knee_lift_rad * left_swing_lift;
    let r_knee_pitch = crouch_knee_flex + k.knee_lift_rad * right_swing_lift;

    if let Some(i) = rig.bone_index(HumanoidBone::LeftThigh) {
        pose.joints[i].rotation =
            safe_normalize_quat(Quat::from_rotation_x(l_thigh_pitch) * pose.joints[i].rotation);
    }
    if let Some(i) = rig.bone_index(HumanoidBone::LeftShin) {
        pose.joints[i].rotation =
            safe_normalize_quat(Quat::from_rotation_x(l_knee_pitch) * pose.joints[i].rotation);
    }
    if let Some(i) = rig.bone_index(HumanoidBone::LeftFoot) {
        let foot_pitch = -(l_thigh_pitch + l_knee_pitch) * 0.65 - 0.18 * stride_cos;
        pose.joints[i].rotation =
            safe_normalize_quat(Quat::from_rotation_x(foot_pitch) * pose.joints[i].rotation);
    }

    if let Some(i) = rig.bone_index(HumanoidBone::RightThigh) {
        pose.joints[i].rotation =
            safe_normalize_quat(Quat::from_rotation_x(r_thigh_pitch) * pose.joints[i].rotation);
    }
    if let Some(i) = rig.bone_index(HumanoidBone::RightShin) {
        pose.joints[i].rotation =
            safe_normalize_quat(Quat::from_rotation_x(r_knee_pitch) * pose.joints[i].rotation);
    }
    if let Some(i) = rig.bone_index(HumanoidBone::RightFoot) {
        let foot_pitch = -(r_thigh_pitch + r_knee_pitch) * 0.65 + 0.18 * stride_cos;
        pose.joints[i].rotation =
            safe_normalize_quat(Quat::from_rotation_x(foot_pitch) * pose.joints[i].rotation);
    }

    pose
}

/// Evaluates purely stylistic overlays (swagger, sway, crouch, limp, lean) for restyling existing clips.
fn evaluate_style_overlay_pose(
    rig: &HumanoidRigMap,
    k: &GaitStyleKnobs,
    phase: f32,
) -> HumanoidPoseTrs {
    let mut pose = rig.rest_pose();
    let theta = TAU * phase.rem_euclid(1.0);
    let limp = k.limp_asymmetry.clamp(0.0, 1.0);
    let stride_cos = theta.cos();
    let stride_sin = theta.sin();
    let double_cos = (2.0 * theta).cos();

    let crouch = k.crouch_depth_m.max(0.0);
    let crouch_hip_flex = (crouch * 1.45).clamp(0.0, 0.95);
    let crouch_knee_flex = (crouch * 2.55).clamp(0.0, 1.65);

    let limp_dip = -0.06 * limp * (-stride_cos).max(0.0);
    let pelvis_y = -crouch + limp_dip - k.vertical_bounce_m * 0.25 * (1.0 + double_cos);
    let pelvis_x = (k.hip_sway_rad * 0.18) * stride_sin;
    let pelvis_roll = k.hip_sway_rad * stride_sin + 0.09 * limp * stride_cos;
    let pelvis_yaw = k.hip_twist_rad * 0.65 * stride_cos;

    if let Some(i) = rig.bone_index(HumanoidBone::Pelvis) {
        pose.joints[i].translation += Vec3::new(pelvis_x, pelvis_y, 0.0);
        pose.joints[i].rotation = safe_normalize_quat(
            Quat::from_euler(EulerRot::YXZ, pelvis_yaw, k.pelvis_tilt_rad, pelvis_roll)
                * pose.joints[i].rotation,
        );
    }

    let spine_counter_yaw = -pelvis_yaw * k.spine_counter_twist;
    let spine_weights = [0.45_f32, 0.32, 0.23];
    for (bone, &w) in [
        HumanoidBone::Spine01,
        HumanoidBone::Spine02,
        HumanoidBone::Spine03,
    ]
    .iter()
    .zip(spine_weights.iter())
    {
        if let Some(i) = rig.bone_index(*bone) {
            pose.joints[i].rotation = safe_normalize_quat(
                Quat::from_euler(
                    EulerRot::YXZ,
                    spine_counter_yaw * w,
                    k.torso_lean_rad * w,
                    k.shoulder_swagger_rad * 0.4 * w * stride_sin,
                ) * pose.joints[i].rotation,
            );
        }
    }

    if let Some(i) = rig.bone_index(HumanoidBone::LeftClavicle) {
        pose.joints[i].rotation = safe_normalize_quat(
            Quat::from_rotation_z(k.shoulder_swagger_rad * stride_sin) * pose.joints[i].rotation,
        );
    }
    if let Some(i) = rig.bone_index(HumanoidBone::RightClavicle) {
        pose.joints[i].rotation = safe_normalize_quat(
            Quat::from_rotation_z(-k.shoulder_swagger_rad * stride_sin) * pose.joints[i].rotation,
        );
    }
    if let Some(i) = rig.bone_index(HumanoidBone::Head) {
        pose.joints[i].translation.y += k.head_bob_m * 0.5 * double_cos;
    }

    // Apply crouch bend on legs if `crouch_depth_m > 0`.
    if crouch > 1e-4 {
        for thigh in [HumanoidBone::LeftThigh, HumanoidBone::RightThigh] {
            if let Some(i) = rig.bone_index(thigh) {
                pose.joints[i].rotation = safe_normalize_quat(
                    Quat::from_rotation_x(-crouch_hip_flex) * pose.joints[i].rotation,
                );
            }
        }
        for shin in [HumanoidBone::LeftShin, HumanoidBone::RightShin] {
            if let Some(i) = rig.bone_index(shin) {
                pose.joints[i].rotation = safe_normalize_quat(
                    Quat::from_rotation_x(crouch_knee_flex) * pose.joints[i].rotation,
                );
            }
        }
        for foot in [HumanoidBone::LeftFoot, HumanoidBone::RightFoot] {
            if let Some(i) = rig.bone_index(foot) {
                pose.joints[i].rotation = safe_normalize_quat(
                    Quat::from_rotation_x(-(crouch_knee_flex - crouch_hip_flex))
                        * pose.joints[i].rotation,
                );
            }
        }
    }

    pose
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    /// Numerically stable shortest-arc geodesic angle between two unit quaternions.
    /// Avoids `glam::Quat::angle_between`'s `acos_approx(abs(dot))` cancellation,
    /// where a single `f32` ULP near `dot == 1.0` produces `6.91e-4 rad` (above `1e-4`).
    fn quat_angle_exact(a: Quat, b: Quat) -> f32 {
        let dq = a.normalize().conjugate() * b.normalize();
        2.0 * Vec3::new(dq.x, dq.y, dq.z).length().atan2(dq.w.abs())
    }

    fn yaw_from_quat(q: Quat) -> f32 {
        let fwd = q * Vec3::Z;
        fwd.x.atan2(fwd.z)
    }

    #[test]
    fn test_joint_trs_slerp_antipodal_and_unit_norm() {
        let a = JointTrs::from_rotation(Quat::from_rotation_y(0.4));
        // Exact antipodal quaternion (-q represents the identical 3D orientation).
        let b = JointTrs {
            translation: Vec3::new(2.0, 4.0, 6.0),
            rotation: -Quat::from_rotation_y(0.4),
            scale: Vec3::splat(2.0),
        };
        let mid = a.slerp(b, 0.5);
        assert!((mid.rotation.length() - 1.0).abs() < 1e-5);
        // Must take shortest arc (zero rotation angle between q and -q).
        assert!(mid.rotation.angle_between(a.rotation) < 1e-4);
        assert!((mid.translation - Vec3::new(1.0, 2.0, 3.0)).length() < 1e-5);
        assert!((mid.scale - Vec3::splat(1.5)).length() < 1e-5);

        // Non-antipodal slerp across 180+ degree boundary (`dot < 0`).
        let c = JointTrs::from_rotation(Quat::from_rotation_y(2.9));
        let d = JointTrs::from_rotation(-Quat::from_rotation_y(-2.9));
        let blended = c.slerp(d, 0.5);
        assert!((blended.rotation.length() - 1.0).abs() < 1e-5);
        let fwd = blended.rotation * Vec3::Z;
        assert!(
            fwd.z < -0.99,
            "shortest arc between 166° and -166° passes through 180° (-Z)"
        );
    }

    #[test]
    fn test_component_space_pose_evaluation_matches_mat4() {
        let rig = HumanoidRigMap::standard_humanoid();
        let mut pose = rig.rest_pose();
        let pelvis = rig.bone_index(HumanoidBone::Pelvis).unwrap();
        let spine1 = rig.bone_index(HumanoidBone::Spine01).unwrap();
        let head = rig.bone_index(HumanoidBone::Head).unwrap();

        pose.joints[pelvis].rotation = Quat::from_rotation_y(0.6);
        pose.joints[spine1].rotation = Quat::from_rotation_x(0.25);

        let cs = evaluate_component_space_poses(&rig.parents, &pose.joints);
        let mut expected_head_mat = Mat4::IDENTITY;
        let mut chain = vec![head];
        let mut cur = head;
        while let Some(p) = rig.parents[cur] {
            chain.push(p);
            cur = p;
        }
        for idx in chain.into_iter().rev() {
            expected_head_mat *= pose.joints[idx].to_mat4();
        }
        let got_head_mat = cs[head].to_mat4();
        assert!((got_head_mat - expected_head_mat).abs_diff_eq(Mat4::ZERO, 1e-4));
    }

    #[test]
    fn test_bone_feather_mask_upper_lower_isolation() {
        let rig = HumanoidRigMap::standard_humanoid();
        let mask = BoneFeatherMask::upper_body_feathered(&rig);

        let pelvis = rig.bone_index(HumanoidBone::Pelvis).unwrap();
        let spine1 = rig.bone_index(HumanoidBone::Spine01).unwrap();
        let spine2 = rig.bone_index(HumanoidBone::Spine02).unwrap();
        let spine3 = rig.bone_index(HumanoidBone::Spine03).unwrap();
        let head = rig.bone_index(HumanoidBone::Head).unwrap();
        let hand_r = rig.bone_index(HumanoidBone::RightHand).unwrap();
        let foot_l = rig.bone_index(HumanoidBone::LeftFoot).unwrap();

        assert!((mask.weight(pelvis) - 0.0).abs() < 1e-6);
        assert!((mask.weight(spine1) - 0.35).abs() < 1e-6);
        assert!((mask.weight(spine2) - 0.70).abs() < 1e-6);
        assert!((mask.weight(spine3) - 1.0).abs() < 1e-6);
        assert!((mask.weight(head) - 1.0).abs() < 1e-6);
        assert!((mask.weight(hand_r) - 1.0).abs() < 1e-6);
        assert!((mask.weight(foot_l) - 0.0).abs() < 1e-6);

        let mut base = rig.rest_pose();
        let mut wave = rig.rest_pose();
        base.joints[pelvis].rotation = Quat::from_rotation_y(0.3);
        base.joints[foot_l].rotation = Quat::from_rotation_x(0.5);
        wave.joints[pelvis].rotation = Quat::from_rotation_y(-0.9);
        wave.joints[foot_l].rotation = Quat::from_rotation_x(-0.8);
        wave.joints[hand_r].rotation = Quat::from_rotation_z(1.2);

        let layered = blend_layered_per_bone(&base, &wave, &mask, 1.0);
        // Pelvis and legs remain completely unaffected by upper-body wave.
        assert!(
            layered.joints[pelvis]
                .rotation
                .angle_between(base.joints[pelvis].rotation)
                < 1e-5
        );
        assert!(
            layered.joints[foot_l]
                .rotation
                .angle_between(base.joints[foot_l].rotation)
                < 1e-5
        );
        // Hand gets 100% of overlay wave.
        assert!(
            layered.joints[hand_r]
                .rotation
                .angle_between(wave.joints[hand_r].rotation)
                < 1e-5
        );
    }

    #[test]
    fn test_local_and_mesh_space_additive_layering() {
        let rig = HumanoidRigMap::standard_humanoid();
        let spine2 = rig.bone_index(HumanoidBone::Spine02).unwrap();
        let pelvis = rig.bone_index(HumanoidBone::Pelvis).unwrap();

        let reference = rig.rest_pose();
        let mut lean_clip = rig.rest_pose();
        let lean_x = Quat::from_rotation_x(0.35);
        lean_clip.joints[spine2].rotation = lean_x;
        lean_clip.joints[spine2].translation.z += 0.05;

        // 1. Local additive identity check: base == reference, weight == 1.0 -> exact additive pose.
        let local_delta = extract_additive_delta(&reference, &lean_clip);
        let applied_local = apply_local_additive_pose(&reference, &local_delta, 1.0, None);
        assert!(
            applied_local.joints[spine2]
                .rotation
                .angle_between(lean_clip.joints[spine2].rotation)
                < 1e-5
        );
        assert!(
            (applied_local.joints[spine2].translation - lean_clip.joints[spine2].translation)
                .length()
                < 1e-5
        );

        // 2. Mesh-space additive invariance when base pelvis is twisted 90 degrees yaw.
        let mesh_delta = extract_mesh_space_additive_delta(&rig.parents, &reference, &lean_clip);
        let mut twisted_base = rig.rest_pose();
        twisted_base.joints[pelvis].rotation = Quat::from_rotation_y(FRAC_PI_2);

        let base_cs = evaluate_component_space_poses(&rig.parents, &twisted_base.joints);
        let applied_mesh =
            apply_mesh_space_additive_pose(&rig.parents, &twisted_base, &mesh_delta, 1.0, None);
        let out_cs = evaluate_component_space_poses(&rig.parents, &applied_mesh.joints);

        // In mesh space, spine2 rotated by `lean_x` around the mesh X-axis regardless of pelvis yaw!
        let expected_spine2_cs_rot = (lean_x * base_cs[spine2].rotation).normalize();
        assert!(
            out_cs[spine2]
                .rotation
                .angle_between(expected_spine2_cs_rot)
                < 1e-4
        );
    }

    #[test]
    fn test_quintic_scalar_decay_c0_c1_c2_and_zero_overshoot() {
        let cases = [
            (0.8_f32, -2.5_f32, 0.35_f32),
            (1.2, 4.0, 0.25),   // Positive velocity clamped to 0
            (0.5, -15.0, 0.40), // Fast closing velocity shortens horizon t1 = -5*x/v
            (-0.6, 3.5, 0.30),  // Negative initial offset
        ];

        for (x0, v0, dur) in cases {
            let decay = QuinticScalarDecay::new(x0, v0, dur);
            assert!((decay.evaluate_at(0.0) - x0).abs() < 1e-5);
            assert!((decay.evaluate_at(decay.t1) - 0.0).abs() < 1e-6);
            assert!((decay.evaluate_at(decay.t1 + 0.1) - 0.0).abs() < 1e-6);
            assert!((decay.derivative_at(decay.t1) - 0.0).abs() < 1e-5);
            assert!((decay.second_derivative_at(decay.t1) - 0.0).abs() < 1e-5);

            // Check t=0 velocity matches clamped velocity (not raw away-moving velocity).
            let sign = if x0 < 0.0 { -1.0 } else { 1.0 };
            let expected_v0 = sign * (v0 * sign).min(0.0);
            assert!((decay.derivative_at(0.0) - expected_v0).abs() < 1e-5);

            // Sample densely across [0, t1]: curve must NEVER cross zero.
            let steps = 500;
            for s in 0..=steps {
                let t = decay.t1 * (s as f32 / steps as f32);
                let val = decay.evaluate_at(t);
                assert!(
                    val * sign >= -1e-6,
                    "overshoot detected at t={t} (val={val}, x0={x0}, v0={v0})"
                );
            }
        }
    }

    #[test]
    fn test_bone_pose_inertializer_seamless_transition_and_velocity_difference() {
        let rig = HumanoidRigMap::standard_humanoid();
        let walk = LocomotionClipCrafter::synthesize_clip(
            "Walk",
            GaitArchetype::NeutralWalk,
            &rig,
            60.0,
            1,
        );
        let sprint = LocomotionClipCrafter::synthesize_clip(
            "Sprint",
            GaitArchetype::HeroicSprint,
            &rig,
            60.0,
            1,
        );

        let mut inert = BonePoseInertializer::new(rig.bone_count());
        let t_out = 0.21;
        let t_in = 0.11;
        let (out_pose, _out_vel) = walk.sample_pose_and_velocities(t_out, 1.0 / 60.0);
        let (in_pose, _in_vel) = sprint.sample_pose_and_velocities(t_in, 1.0 / 60.0);

        inert.trigger_clip_switch(&walk, t_out, &sprint, t_in, 0.25);
        assert!(inert.is_active());

        // At t = 0, inertialized output equals outgoing pose (zero pop).
        let eval0 = inert.evaluate_at(&in_pose, 0.0);
        for i in 0..rig.bone_count() {
            assert!((eval0.joints[i].translation - out_pose.joints[i].translation).length() < 1e-4);
            let angle = quat_angle_exact(eval0.joints[i].rotation, out_pose.joints[i].rotation);
            assert!(
                angle < 1e-4,
                "joint {i}: angle {angle:.3e} rad >= 1e-4"
            );
        }

        // At t >= duration, inertialized output matches incoming pose identically.
        let eval_end = inert.evaluate_at(&in_pose, 0.26);
        for i in 0..rig.bone_count() {
            assert!(
                (eval_end.joints[i].translation - in_pose.joints[i].translation).length() < 1e-5
            );
            assert!(
                eval_end.joints[i]
                    .rotation
                    .angle_between(in_pose.joints[i].rotation)
                    < 1e-5
            );
        }
    }

    #[test]
    fn test_foot_phase_sync_group_frequency_and_phase_continuity() {
        let mut group = FootPhaseSyncGroup::new("Gait");
        group.add_clip(
            "Walk",
            1.0,
            1.5,
            vec![
                FootSyncMarker::new(FootSyncEventKind::LeftHeelStrike, 0.0),
                FootSyncMarker::new(FootSyncEventKind::RightHeelStrike, 0.5),
            ],
        );
        group.add_clip(
            "Sprint",
            0.5,
            6.5,
            vec![
                FootSyncMarker::new(FootSyncEventKind::LeftHeelStrike, 0.0),
                FootSyncMarker::new(FootSyncEventKind::RightHeelStrike, 0.5),
            ],
        );

        // 50/50 blend -> freq = 0.5*(1/1.0) + 0.5*(1/0.5) = 1.5 Hz
        group.set_weights(&[("Walk", 0.5), ("Sprint", 0.5)]);
        assert!((group.effective_frequency_hz() - 1.5).abs() < 1e-5);

        // Advance 0.5s -> phase advances 0.75, firing both RightHeelStrike (0.5) and LeftHeelStrike? No, 0 -> 0.75 crosses 0.5!
        let (p1, events) = group.advance_with_events(0.5);
        assert!((p1 - 0.75).abs() < 1e-5);
        assert!(events.contains(&FootSyncEventKind::RightHeelStrike));

        // Walk and Sprint sample times correspond to exact same normalized phase `0.75`!
        assert!((group.clip_sample_time(0).unwrap() - 0.75).abs() < 1e-5);
        assert!((group.clip_sample_time(1).unwrap() - 0.375).abs() < 1e-5);
    }

    #[test]
    fn test_phase_synced_blend_space_sweep() {
        let rig = HumanoidRigMap::standard_humanoid();
        let walk = LocomotionClipCrafter::synthesize_clip(
            "Walk",
            GaitArchetype::NeutralWalk,
            &rig,
            60.0,
            1,
        );
        let jog = LocomotionClipCrafter::synthesize_clip(
            "Jog",
            GaitArchetype::AthleticJog,
            &rig,
            60.0,
            1,
        );
        let sprint = LocomotionClipCrafter::synthesize_clip(
            "Sprint",
            GaitArchetype::HeroicSprint,
            &rig,
            60.0,
            1,
        );

        let mut bs = PhaseSyncedBlendSpace::new("LocoSweep");
        bs.add_clip(walk.authored_speed_mps, walk);
        bs.add_clip(jog.authored_speed_mps, jog);
        bs.add_clip(sprint.authored_speed_mps, sprint);

        let mut prev_phase = 0.0_f32;
        for step in 0..30 {
            let speed = 1.4 + (step as f32) * 0.18;
            let out = bs.evaluate(speed, 1.0 / 60.0);
            assert_eq!(out.pose.len(), rig.bone_count());
            let delta = (out.phase - prev_phase).rem_euclid(1.0);
            assert!(
                delta > 0.0 && delta < 0.1,
                "phase must advance monotonically during sweep"
            );
            prev_phase = out.phase;
        }
    }

    #[test]
    fn test_stride_warper_scale_clamp_and_hip_drop() {
        let warper = StrideWarper::default();
        assert!((warper.compute_stride_scale(3.0, 1.5) - 1.65).abs() < 1e-5);
        assert!((warper.compute_stride_scale(0.1, 1.5) - 0.40).abs() < 1e-5);

        let pelvis = Vec3::new(0.0, 0.94, 0.0);
        let l_foot = Vec3::new(0.10, 0.09, 0.30);
        let r_foot = Vec3::new(-0.10, 0.09, -0.30);
        let out = warper.warp_foot_targets(pelvis, l_foot, r_foot, Vec3::Z, 2.25, 1.50);

        assert!((out.stride_scale - 1.50).abs() < 1e-5);
        assert!((out.warped_left_foot.z - 0.45).abs() < 1e-5);
        assert!((out.warped_right_foot.z + 0.45).abs() < 1e-5);
        assert!(
            out.hip_drop_y < 0.0,
            "extending stride must lower pelvis to prevent hyperextension"
        );
    }

    #[test]
    fn test_orientation_warper_spine_counter_twist_preservation() {
        let rig = HumanoidRigMap::standard_humanoid();
        let mut pose = rig.rest_pose();
        let pelvis = rig.bone_index(HumanoidBone::Pelvis).unwrap();
        let spine3 = rig.bone_index(HumanoidBone::Spine03).unwrap();
        let head = rig.bone_index(HumanoidBone::Head).unwrap();
        let foot_l = rig.bone_index(HumanoidBone::LeftFoot).unwrap();

        let warp_angle = 0.6; // ~34 degrees within [-pi/4, pi/4]
        OrientationWarper::warp_pose_direct(&mut pose, &rig, warp_angle, [0.45, 0.32, 0.23]);

        let cs = pose.evaluate_component_space(&rig.parents);
        // Lower body (pelvis + feet) rotated toward travel direction (`+0.6` rad).
        assert!((yaw_from_quat(cs[pelvis].rotation) - warp_angle).abs() < 1e-4);
        assert!((yaw_from_quat(cs[foot_l].rotation) - warp_angle).abs() < 1e-4);
        // Upper body (chest + head) counter-twisted back to 0.0 net yaw!
        assert!(yaw_from_quat(cs[spine3].rotation).abs() < 1e-4);
        assert!(yaw_from_quat(cs[head].rotation).abs() < 1e-4);

        // Stateful 360-degree strafe sector check
        let mut ow = OrientationWarper::default();
        let (sector_fwd, _) = ow.select_sector_with_hysteresis(0.2);
        assert_eq!(sector_fwd, CardinalSector::Forward);
        let (sector_left, _) = ow.select_sector_with_hysteresis(1.55);
        assert_eq!(sector_left, CardinalSector::Left);
        let (sector_bwd, _) = ow.select_sector_with_hysteresis(3.0);
        assert_eq!(sector_bwd, CardinalSector::Backward);
        let (sector_right, _) = ow.select_sector_with_hysteresis(-1.55);
        assert_eq!(sector_right, CardinalSector::Right);
    }

    #[test]
    fn test_anatomical_look_at_solver_clamps_and_40_60_split() {
        let mut solver = AnatomicalLookAtSolver::default();

        // Extreme angle (+120° yaw, +60° pitch up) must clamp to +66° yaw and +20° pitch.
        let out_up = solver.solve_angles(120.0_f32.to_radians(), 60.0_f32.to_radians(), 0.0);
        assert!((out_up.clamped_yaw_rad - 66.0_f32.to_radians()).abs() < 1e-5);
        assert!((out_up.clamped_pitch_rad - 20.0_f32.to_radians()).abs() < 1e-5);

        // Extreme downward pitch (-80°) must clamp to -26°.
        let out_down = solver.solve_angles(-100.0_f32.to_radians(), -80.0_f32.to_radians(), 0.0);
        assert!((out_down.clamped_yaw_rad + 66.0_f32.to_radians()).abs() < 1e-5);
        assert!((out_down.clamped_pitch_rad + 26.0_f32.to_radians()).abs() < 1e-5);

        // Verify 40% Neck / 60% Head accumulation on a rig.
        let rig = HumanoidRigMap::standard_humanoid();
        let mut pose = rig.rest_pose();
        let neck_idx = rig.bone_index(HumanoidBone::Neck).unwrap();
        let head_idx = rig.bone_index(HumanoidBone::Head).unwrap();
        let mut spring_solver = AnatomicalLookAtSolver::default();
        let target_dir = Vec3::new(0.5, 0.2, 1.0).normalize();
        for _ in 0..120 {
            pose = rig.rest_pose();
            spring_solver.apply_to_pose(&mut pose, &rig, target_dir, 1.0, 1.0 / 60.0);
        }
        let cs = pose.evaluate_component_space(&rig.parents);
        let neck_yaw = yaw_from_quat(cs[neck_idx].rotation);
        let head_yaw = yaw_from_quat(cs[head_idx].rotation);
        let expected_yaw = target_dir.x.atan2(target_dir.z);
        assert!((neck_yaw - 0.40 * expected_yaw).abs() < 1e-3);
        assert!((head_yaw - expected_yaw).abs() < 1e-3);
    }

    #[test]
    fn test_slope_foot_plant_solver_stairs_and_deck_normal() {
        let rig = HumanoidRigMap::standard_humanoid();
        let mut pose = rig.rest_pose();
        let mut solver = SlopeFootPlantSolver::default();

        let pelvis = rig.bone_index(HumanoidBone::Pelvis).unwrap();
        let l_foot = rig.bone_index(HumanoidBone::LeftFoot).unwrap();
        let r_foot = rig.bone_index(HumanoidBone::RightFoot).unwrap();

        let deck_normal = Vec3::new(0.0, 0.93969, 0.34202).normalize(); // ~20 deg incline
        let left_contact = FootGroundContact {
            ground_height: 0.14,
            ground_normal: deck_normal,
            ankle_height_offset: 0.09,
            planted_weight: 1.0,
        };
        let right_contact = FootGroundContact {
            ground_height: -0.10,
            ground_normal: Vec3::Y,
            ankle_height_offset: 0.09,
            planted_weight: 1.0,
        };

        let out = solver
            .solve_pose(&mut pose, &rig, left_contact, right_contact, Vec3::Z, 0.0)
            .expect("solve_pose succeeds");

        // Pelvis lowers by `min(+0.14, -0.10) = -0.10`.
        assert!((out.pelvis_offset_y + 0.10).abs() < 1e-5);

        let cs = pose.evaluate_component_space(&rig.parents);
        assert!((cs[pelvis].translation.y - 0.84).abs() < 1e-4);
        // Both ankles land on their ground height + ankle_height_offset!
        assert!((cs[l_foot].translation.y - 0.23).abs() < 1e-2);
        assert!((cs[r_foot].translation.y - (-0.01)).abs() < 1e-2);
        // Left ankle up-axis aligns with sloped deck normal.
        let l_up = cs[l_foot].rotation * Vec3::Y;
        assert!(l_up.dot(deck_normal) > 0.99);
    }

    #[test]
    fn test_locomotion_clip_crafter_loop_periodicity_across_archetypes() {
        let rig = HumanoidRigMap::standard_humanoid();
        let archetypes = [
            GaitArchetype::HipsterSwaggerWalk,
            GaitArchetype::HeavyBrawlerStride,
            GaitArchetype::StealthCrouchWalk,
            GaitArchetype::HeroicSprint,
            GaitArchetype::ExhaustedTrudge,
            GaitArchetype::BoardRideTrim,
        ];

        for arch in archetypes {
            let clip =
                LocomotionClipCrafter::synthesize_clip(format!("{arch:?}"), arch, &rig, 60.0, 1);
            assert!(clip.frame_count() >= 10);
            assert!(
                clip.sync_markers
                    .iter()
                    .any(|m| m.kind == FootSyncEventKind::LeftHeelStrike && m.phase == 0.0)
            );
            assert!(
                clip.sync_markers
                    .iter()
                    .any(|m| m.kind == FootSyncEventKind::RightHeelStrike
                        && (m.phase - 0.5).abs() < 1e-5)
            );

            // Exact loop periodicity: pose(0.0) ~= pose(duration) and frames[0] == frames[last].
            let p0 = clip.sample_pose(0.0);
            let p_end = clip.sample_pose(clip.duration);
            let last = clip.frames.last().unwrap();
            assert_eq!(clip.frames[0], *last);
            for i in 0..rig.bone_count() {
                assert!((p0.joints[i].translation - p_end.joints[i].translation).length() < 1e-5);
                assert!((p0.joints[i].rotation - p_end.joints[i].rotation).length() < 1e-5);
            }
        }
    }

    #[test]
    fn test_restyle_existing_clip_preserves_loop_and_applies_crouch_and_swagger() {
        let rig = HumanoidRigMap::standard_humanoid();
        let base_walk = LocomotionClipCrafter::synthesize_clip(
            "BaseWalk",
            GaitArchetype::NeutralWalk,
            &rig,
            60.0,
            1,
        );

        let stealth_knobs = GaitStyleKnobs::from_archetype(GaitArchetype::StealthCrouchWalk);
        let restyled =
            LocomotionClipCrafter::restyle_existing_clip(&base_walk, &stealth_knobs, 1.0);

        let pelvis = rig.bone_index(HumanoidBone::Pelvis).unwrap();
        let base_pelvis_y = base_walk.frames[0].joints[pelvis].translation.y;
        let restyled_pelvis_y = restyled.frames[0].joints[pelvis].translation.y;
        assert!(
            restyled_pelvis_y < base_pelvis_y - 0.25,
            "restyling with StealthCrouchWalk must lower pelvis height"
        );

        // Verify exact loop periodicity is preserved after restyling!
        let first = &restyled.frames[0];
        let last = restyled.frames.last().unwrap();
        assert_eq!(first, last);

        // Zero weight returns identical clip.
        let unstyled =
            LocomotionClipCrafter::restyle_existing_clip(&base_walk, &stealth_knobs, 0.0);
        assert_eq!(unstyled.frames, base_walk.frames);
    }

    #[test]
    fn test_mixamo_24_rig_mapping_and_synthesis() {
        let mixamo = HumanoidRigMap::mixamo_24();
        assert_eq!(mixamo.bone_count(), 24);
        assert_eq!(mixamo.bone_index(HumanoidBone::Pelvis), Some(0));
        assert_eq!(mixamo.bone_index(HumanoidBone::Head), Some(5));
        assert_eq!(mixamo.bone_index(HumanoidBone::RightFoot), Some(20));

        let clip = LocomotionClipCrafter::synthesize_clip(
            "SuprasurferHeroineWalk",
            GaitArchetype::HipsterSwaggerWalk,
            &mixamo,
            60.0,
            2,
        );
        assert_eq!(clip.sync_markers.len(), 8);
        assert_eq!(clip.frames[0], *clip.frames.last().unwrap());
    }

    #[test]
    fn test_inertializer_mid_blend_interruption_continuity() {
        let rig = HumanoidRigMap::standard_humanoid();
        let walk = LocomotionClipCrafter::synthesize_clip(
            "Walk",
            GaitArchetype::NeutralWalk,
            &rig,
            60.0,
            1,
        );
        let jog = LocomotionClipCrafter::synthesize_clip(
            "Jog",
            GaitArchetype::AthleticJog,
            &rig,
            60.0,
            1,
        );
        let sprint = LocomotionClipCrafter::synthesize_clip(
            "Sprint",
            GaitArchetype::HeroicSprint,
            &rig,
            60.0,
            1,
        );

        let mut inert = BonePoseInertializer::new(rig.bone_count());
        inert.trigger_clip_switch(&walk, 0.1, &jog, 0.1, 0.3);

        // Advance halfway through Walk -> Jog transition.
        let (jog_pose, jog_vel) = jog.sample_pose_and_velocities(0.22, 1.0 / 60.0);
        let _ = inert.advance_and_apply(0.12, &jog.sample_pose(0.1));
        let (mid_pose, mid_vel) = inert.current_effective_state(&jog_pose, &jog_vel);

        // Interrupt mid-blend toward Sprint!
        let (sprint_pose, sprint_vel) = sprint.sample_pose_and_velocities(0.15, 1.0 / 60.0);
        inert.trigger_transition(&mid_pose, &mid_vel, &sprint_pose, &sprint_vel, 0.25);

        let eval_after_interrupt = inert.evaluate_at(&sprint_pose, 0.0);
        for i in 0..rig.bone_count() {
            assert!(
                (eval_after_interrupt.joints[i].translation - mid_pose.joints[i].translation)
                    .length()
                    < 1e-4
            );
            let angle =
                quat_angle_exact(eval_after_interrupt.joints[i].rotation, mid_pose.joints[i].rotation);
            assert!(
                angle < 1e-4,
                "joint {i}: angle {angle:.3e} rad >= 1e-4"
            );
        }
    }

    #[test]
    fn test_stride_warper_apply_to_pose_maintains_leg_lengths() {
        let rig = HumanoidRigMap::standard_humanoid();
        let walk = LocomotionClipCrafter::synthesize_clip(
            "Walk",
            GaitArchetype::NeutralWalk,
            &rig,
            60.0,
            1,
        );
        let mut pose = walk.sample_pose(0.25);
        let warper = StrideWarper::default();
        let cs_before = pose.evaluate_component_space(&rig.parents);
        let l_thigh = rig.bone_index(HumanoidBone::LeftThigh).unwrap();
        let l_shin = rig.bone_index(HumanoidBone::LeftShin).unwrap();
        let l_foot = rig.bone_index(HumanoidBone::LeftFoot).unwrap();
        let upper_len_before = cs_before[l_thigh]
            .translation
            .distance(cs_before[l_shin].translation);
        let lower_len_before = cs_before[l_shin]
            .translation
            .distance(cs_before[l_foot].translation);

        let res = warper
            .apply_to_pose(&mut pose, &rig, Vec3::Z, 2.4, walk.authored_speed_mps)
            .expect("stride warp succeeds");
        assert!(res.stride_scale > 1.2);

        let cs_after = pose.evaluate_component_space(&rig.parents);
        let upper_len_after = cs_after[l_thigh]
            .translation
            .distance(cs_after[l_shin].translation);
        let lower_len_after = cs_after[l_shin]
            .translation
            .distance(cs_after[l_foot].translation);
        assert!((upper_len_before - upper_len_after).abs() < 1e-4);
        assert!((lower_len_before - lower_len_after).abs() < 1e-4);
    }

    #[test]
    fn test_authored_clip_non_looping_clamp_and_zero_dt() {
        let rig = HumanoidRigMap::standard_humanoid();
        let mut clip = LocomotionClipCrafter::synthesize_clip(
            "OneShotWalk",
            GaitArchetype::NeutralWalk,
            &rig,
            30.0,
            1,
        );
        clip.looping = false;

        let p_neg = clip.sample_pose(-1.0);
        let p_start = clip.sample_pose(0.0);
        assert_eq!(p_neg, p_start);

        let p_over = clip.sample_pose(clip.duration + 5.0);
        let p_end = clip.sample_pose(clip.duration);
        assert_eq!(p_over, p_end);
    }

    #[test]
    fn test_inertializer_velocity_difference_avoids_2x_pop() {
        let out_pose =
            HumanoidPoseTrs::new(vec![JointTrs::from_translation(Vec3::new(0.0, 1.0, 0.0))]);
        let in_pose =
            HumanoidPoseTrs::new(vec![JointTrs::from_translation(Vec3::new(0.0, 0.0, 0.0))]);
        // Outgoing moves up at +2.0 m/s, incoming moves up at +4.0 m/s => dv0 = -2.0 m/s (closing!).
        let out_vel = vec![JointVelocity {
            linear: Vec3::new(0.0, 2.0, 0.0),
            angular: Vec3::ZERO,
        }];
        let in_vel = vec![JointVelocity {
            linear: Vec3::new(0.0, 4.0, 0.0),
            angular: Vec3::ZERO,
        }];

        let mut inert = BonePoseInertializer::new(1);
        inert.trigger_transition(&out_pose, &out_vel, &in_pose, &in_vel, 0.4);

        // Evaluate effective velocity via tiny step dt = 1e-4 while incoming moves at +4.0 m/s.
        let dt = 1e-4_f32;
        let in_t0 = in_pose.clone();
        let in_t1 = HumanoidPoseTrs::new(vec![JointTrs::from_translation(Vec3::new(
            0.0,
            4.0 * dt,
            0.0,
        ))]);
        let y0 = inert.evaluate_at(&in_t0, 0.0).joints[0].translation.y;
        let y1 = inert.evaluate_at(&in_t1, dt).joints[0].translation.y;
        let effective_vel_y = (y1 - y0) / dt;

        // Effective velocity at switch matches outgoing velocity +2.0 m/s (NOT 6.0 m/s!).
        assert!(
            (effective_vel_y - 2.0).abs() < 0.02,
            "expected outgoing velocity 2.0 m/s, got {effective_vel_y}"
        );
    }

    #[test]
    fn test_locomotion_clip_crafter_limp_asymmetry_and_loop_continuity() {
        let rig = HumanoidRigMap::standard_humanoid();
        let mut knobs = GaitStyleKnobs::from_archetype(GaitArchetype::NeutralWalk);
        knobs.limp_asymmetry = 1.0;

        let clip = LocomotionClipCrafter::synthesize_clip("LimpWalk", knobs, &rig, 60.0, 1);
        assert_eq!(clip.frames[0], *clip.frames.last().unwrap());

        let l_thigh = rig.bone_index(HumanoidBone::LeftThigh).unwrap();
        let r_thigh = rig.bone_index(HumanoidBone::RightThigh).unwrap();
        let p_left_strike = clip.sample_pose_at_phase(0.0);
        let p_right_strike = clip.sample_pose_at_phase(0.5);

        let left_swing_angle = p_left_strike.joints[l_thigh]
            .rotation
            .angle_between(rig.rest_poses[l_thigh].rotation);
        let right_swing_angle = p_right_strike.joints[r_thigh]
            .rotation
            .angle_between(rig.rest_poses[r_thigh].rotation);
        assert!(
            left_swing_angle > right_swing_angle + 0.10,
            "limp_asymmetry=1.0 must noticeably attenuate right-leg swing ({left_swing_angle} vs {right_swing_angle})"
        );
    }

    #[test]
    fn test_phase_synced_blend_space_ignores_nan_and_sorts_with_total_cmp() {
        let rig = HumanoidRigMap::standard_humanoid();
        let walk = LocomotionClipCrafter::synthesize_clip(
            "Walk",
            GaitArchetype::NeutralWalk,
            &rig,
            60.0,
            1,
        );
        let sprint = LocomotionClipCrafter::synthesize_clip(
            "Sprint",
            GaitArchetype::HeroicSprint,
            &rig,
            60.0,
            1,
        );
        let mut bs = PhaseSyncedBlendSpace::new("NanGuard");
        bs.add_clip(sprint.authored_speed_mps, sprint.clone());
        bs.add_clip(f32::NAN, walk.clone());
        bs.add_clip(f32::INFINITY, walk.clone());
        bs.add_clip(walk.authored_speed_mps, walk.clone());
        assert_eq!(bs.clips.len(), 2);
        assert!(bs.clips[0].0 <= bs.clips[1].0);

        // Even if a NaN key is pushed directly into the public Vec, sorting stays panic-free.
        bs.clips.push((f32::NAN, walk.clone()));
        bs.add_clip(2.0, walk);
        assert_eq!(bs.clips.len(), 4);
    }
}
