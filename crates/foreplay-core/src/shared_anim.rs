// SPDX-License-Identifier: MPL-2.0
#![forbid(unsafe_code)]

//! Engine-wide Shared Character Animation Runtime & Instinct Pack Adapter
//! (`foreplay-core::shared_anim`).
//!
//! Solves the 2-clip Meshy ceiling (`Walking` / `Running` only) while supporting
//! Instinct packs (`manifest.json`, `.fipack` v1/v2, `moves.tsv`), Genny / Persona rigs,
//! Mixamo 24-joint GLBs, and non-humanoid rigged characters such as Sasquatch:
//!
//! - [`CanonicalRigBone`] & [`RigSkeletonMap`]: 24 core standard joints + optional
//!   facial/weapon/creature joints (`Jaw`, `LeftWeaponSocket`, `RightWeaponSocket`,
//!   `TailBase`) with case-insensitive alias mapping across Mixamo (`mixamorig:*`),
//!   Meshy, Genny/Persona/UE5 Mannequin, and Sasquatch/creature naming dialects.
//! - [`CoordFrame`]: Explicit handedness guard converting points, directions,
//!   quaternions (`S R S^-1`), and full poses between Genny (`+X` character left)
//!   and Persona/Meshy (`-X` character left) with zero silent mirroring.
//! - [`AnimActionState`] & [`SharedAnimRuntime`]:
//!   - Stride-phase-locked locomotion blending (`Walk`, `Run`, `Sprint`) and
//!     velocity-difference inertialized crossfades ([`BonePoseInertializer`], zero pops).
//!   - Procedural augmentation layers on top of sparse 2-clip rigs: relaxed breathing
//!     idle from the authored rest pose (zero pelvis/spine kink), strict contralateral
//!     arm swing (left leg forward -> right arm forward), natural relaxed hand curl
//!     (fixing T-pose hand overhang), swim stroke, hover bank, beat-synced dance groove,
//!     and instrument stances.
//!   - Analytical two-hand weapon/instrument IK hook (`TwoHandIkConstraint`) reusing
//!     [`crate::ik_motion::solve_two_bone_ik`] for Twin Blades / lance / keytar / guitar / drums.
//!   - Optional ARKit-52 facial weight vector (`[f32; 52]`) via [`FacsControl`] for
//!     dialogue lip-sync and periodic eye blink.
//! - [`InstinctPackManifest`], [`InstinctPackContainerInfo`], and [`InstinctMoveCatalog`]:
//!   Pure-Rust, zero-hardcoded-path loaders for Instinct `manifest.json`, binary `.fipack`
//!   (`FPACK01` v1 / `FPACK02` v2) headers & sections, and `moves.tsv` move catalogs.

use std::collections::BTreeMap;
use std::f32::consts::{FRAC_PI_2, PI, TAU};
use std::path::Path;

use bevy_math::{Quat, Vec3};
use serde::{Deserialize, Serialize};

use crate::ik_motion::solve_two_bone_ik;
use crate::locomotion_crafter::{
    BonePoseInertializer, HumanoidPoseTrs, JointTrs, JointVelocity, compute_pose_velocities,
    evaluate_component_space_poses,
};
use crate::metahuman_contextual::{FACS_CHANNEL_COUNT, FacsControl};
use crate::motion_library::MotionDomain;

// ============================================================================
// 1. Errors & Math Helpers
// ============================================================================

/// Errors returned by [`SharedAnimRuntime`] and Instinct pack loaders.
#[derive(Debug, thiserror::Error)]
pub enum SharedAnimError {
    #[error("I/O error reading Instinct pack file: {0}")]
    Io(#[from] std::io::Error),
    #[error("UTF-8 decoding error: {0}")]
    Utf8(#[from] std::str::Utf8Error),
    #[error("invalid JSON at byte {offset}: {message}")]
    InvalidJson { offset: usize, message: String },
    #[error("missing required manifest field '{0}'")]
    MissingField(&'static str),
    #[error("invalid Instinct .fipack container: {0}")]
    InvalidContainer(String),
    #[error("invalid moves.tsv row {line}: {message}")]
    InvalidTsv { line: usize, message: String },
    #[error("invalid skeleton topology: {0}")]
    InvalidSkeleton(String),
}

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
fn safe_rotation_arc(from: Vec3, to: Vec3) -> Quat {
    let a = from.normalize_or_zero();
    let b = to.normalize_or_zero();
    if a.length_squared() < 1e-8 || b.length_squared() < 1e-8 {
        return Quat::IDENTITY;
    }
    let dot = a.dot(b).clamp(-1.0, 1.0);
    if dot > 1.0 - 1e-6 {
        return Quat::IDENTITY;
    }
    if dot < -1.0 + 1e-6 {
        let ortho = if a.x.abs() < 0.9 { Vec3::X } else { Vec3::Y };
        let axis = a.cross(ortho).normalize_or_zero();
        return if axis.length_squared() > 1e-8 {
            Quat::from_axis_angle(axis, PI)
        } else {
            Quat::IDENTITY
        };
    }
    safe_normalize_quat(Quat::from_rotation_arc(a, b))
}

#[inline]
fn sanitize_f32(v: f32, fallback: f32) -> f32 {
    if v.is_finite() { v } else { fallback }
}

// ============================================================================
// 2. Explicit Coordinate-Frame & Handedness Guard
// ============================================================================

/// Explicit coordinate-frame contract preventing silent mirroring between
/// Genny (`+X` character's left) and Persona/Meshy (`-X` character's left).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CoordFrame {
    /// Canonical Foreplay space (`+Y` up, `+Z` forward, `+X` character's left, right-handed).
    #[default]
    ForeplayYUpPlusXLeft,
    /// Genny / `foreplay-anatomy` / `foreplay-people` space (`+Y` up, `+Z` forward, `+X` left).
    GennyYUpPlusXLeft,
    /// Persona / Meshy glTF mirrored space (`+Y` up, `+Z` forward, **`-X` character's left**).
    PersonaMeshyYUpMinusXLeft,
    /// `FPM1` on-disk Z-up space (`+Z` up, `-Y` forward, `+X` character's left).
    Fpm1ZUpPlusXLeft,
}

impl CoordFrame {
    /// Returns `true` when this coordinate frame has reflected handedness vs canonical Foreplay.
    #[inline]
    #[must_use]
    pub const fn is_mirrored_canonical(self) -> bool {
        matches!(self, Self::PersonaMeshyYUpMinusXLeft)
    }

    /// Returns `true` when converting between `self` and `dst` flips handedness.
    #[inline]
    #[must_use]
    pub const fn is_mirrored_relative_to(self, dst: Self) -> bool {
        self.is_mirrored_canonical() != dst.is_mirrored_canonical()
    }

    /// Lateral axis sign for character's anatomical left (`+1.0` for `+X` left, `-1.0` for `-X` left).
    #[inline]
    #[must_use]
    pub const fn left_x_sign(self) -> f32 {
        match self {
            Self::PersonaMeshyYUpMinusXLeft => -1.0,
            Self::ForeplayYUpPlusXLeft | Self::GennyYUpPlusXLeft | Self::Fpm1ZUpPlusXLeft => 1.0,
        }
    }

    /// Converts a point from `self` into canonical [`CoordFrame::ForeplayYUpPlusXLeft`].
    #[inline]
    #[must_use]
    pub const fn point_to_canonical(self, p: Vec3) -> Vec3 {
        match self {
            Self::ForeplayYUpPlusXLeft | Self::GennyYUpPlusXLeft => p,
            Self::PersonaMeshyYUpMinusXLeft => Vec3::new(-p.x, p.y, p.z),
            Self::Fpm1ZUpPlusXLeft => Vec3::new(p.x, p.z, -p.y),
        }
    }

    /// Converts a point from canonical [`CoordFrame::ForeplayYUpPlusXLeft`] into `self`.
    #[inline]
    #[must_use]
    pub const fn point_from_canonical(self, p: Vec3) -> Vec3 {
        match self {
            Self::ForeplayYUpPlusXLeft | Self::GennyYUpPlusXLeft => p,
            Self::PersonaMeshyYUpMinusXLeft => Vec3::new(-p.x, p.y, p.z),
            Self::Fpm1ZUpPlusXLeft => Vec3::new(p.x, -p.z, p.y),
        }
    }

    /// Converts a 3D point from `self` into `dst`.
    #[inline]
    #[must_use]
    pub const fn convert_point(self, dst: Self, p: Vec3) -> Vec3 {
        dst.point_from_canonical(self.point_to_canonical(p))
    }

    /// Converts a unit direction vector from `self` into `dst`.
    #[inline]
    #[must_use]
    pub fn convert_direction(self, dst: Self, dir: Vec3) -> Vec3 {
        self.convert_point(dst, dir).normalize_or_zero()
    }

    /// Converts a rotation quaternion via exact similarity transform `S R S^-1`, preserving
    /// `convert_quat(q) * convert_point(v) == convert_point(q * v)` even across reflections.
    #[inline]
    #[must_use]
    pub fn convert_quat(self, dst: Self, q: Quat) -> Quat {
        let qn = safe_normalize_quat(q);
        if self == dst {
            return qn;
        }
        let q_canon = self.quat_to_canonical(qn);
        dst.quat_from_canonical(q_canon)
    }

    /// Converts a single [`JointTrs`] transform from `self` into `dst`.
    #[inline]
    #[must_use]
    pub fn convert_trs(self, dst: Self, trs: JointTrs) -> JointTrs {
        if self == dst {
            return trs.normalized();
        }
        let scale = match (self, dst) {
            (Self::Fpm1ZUpPlusXLeft, Self::Fpm1ZUpPlusXLeft) => trs.scale,
            (Self::Fpm1ZUpPlusXLeft, _) | (_, Self::Fpm1ZUpPlusXLeft) => {
                Vec3::new(trs.scale.x, trs.scale.z, trs.scale.y)
            }
            _ => trs.scale,
        };
        JointTrs {
            translation: self.convert_point(dst, trs.translation),
            rotation: self.convert_quat(dst, trs.rotation),
            scale,
        }
    }

    /// Converts an entire [`HumanoidPoseTrs`] buffer from `self` into `dst`.
    #[must_use]
    pub fn convert_pose(self, dst: Self, pose: &HumanoidPoseTrs) -> HumanoidPoseTrs {
        if self == dst {
            return pose.clone();
        }
        HumanoidPoseTrs {
            joints: pose
                .joints
                .iter()
                .map(|&j| self.convert_trs(dst, j))
                .collect(),
        }
    }

    #[inline]
    fn quat_to_canonical(self, q: Quat) -> Quat {
        let q = safe_normalize_quat(q);
        match self {
            Self::ForeplayYUpPlusXLeft | Self::GennyYUpPlusXLeft => q,
            // Reflection S = diag(-1, 1, 1): S R S^-1 keeps qx, negates qy and qz.
            Self::PersonaMeshyYUpMinusXLeft => Quat::from_xyzw(q.x, -q.y, -q.z, q.w),
            // Proper basis rotation (x, y, z) -> (x, z, -y).
            Self::Fpm1ZUpPlusXLeft => Quat::from_xyzw(q.x, q.z, -q.y, q.w),
        }
    }

    #[inline]
    fn quat_from_canonical(self, q: Quat) -> Quat {
        let q = safe_normalize_quat(q);
        match self {
            Self::ForeplayYUpPlusXLeft | Self::GennyYUpPlusXLeft => q,
            Self::PersonaMeshyYUpMinusXLeft => Quat::from_xyzw(q.x, -q.y, -q.z, q.w),
            Self::Fpm1ZUpPlusXLeft => Quat::from_xyzw(q.x, -q.z, q.y, q.w),
        }
    }
}

// ============================================================================
// 3. CanonicalRigBone & RigSkeletonMap (Mixamo / Meshy / Genny / Sasquatch)
// ============================================================================

/// Canonical engine-wide rig bone taxonomy covering the 24 standard Mixamo/Meshy/Genny
/// joints plus optional facial, weapon socket, and creature tail joints.
#[repr(usize)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum CanonicalRigBone {
    Root = 0,
    Hips = 1,
    Spine = 2,
    Spine1 = 3,
    Spine2 = 4,
    Neck = 5,
    Head = 6,
    HeadTopEnd = 7,
    LeftShoulder = 8,
    LeftArm = 9,
    LeftForeArm = 10,
    LeftHand = 11,
    RightShoulder = 12,
    RightArm = 13,
    RightForeArm = 14,
    RightHand = 15,
    LeftUpLeg = 16,
    LeftLeg = 17,
    LeftFoot = 18,
    LeftToeBase = 19,
    RightUpLeg = 20,
    RightLeg = 21,
    RightFoot = 22,
    RightToeBase = 23,
    Jaw = 24,
    LeftWeaponSocket = 25,
    RightWeaponSocket = 26,
    TailBase = 27,
}

impl CanonicalRigBone {
    /// Total number of canonical bone variants (24 core + 4 optional facial/weapon/creature).
    pub const COUNT: usize = 28;

    /// The 24 standard Mixamo/Meshy/Genny/Sasquatch joints in parent-first canonical order.
    pub const CORE_24: [Self; 24] = [
        Self::Root,
        Self::Hips,
        Self::Spine,
        Self::Spine1,
        Self::Spine2,
        Self::Neck,
        Self::Head,
        Self::HeadTopEnd,
        Self::LeftShoulder,
        Self::LeftArm,
        Self::LeftForeArm,
        Self::LeftHand,
        Self::RightShoulder,
        Self::RightArm,
        Self::RightForeArm,
        Self::RightHand,
        Self::LeftUpLeg,
        Self::LeftLeg,
        Self::LeftFoot,
        Self::LeftToeBase,
        Self::RightUpLeg,
        Self::RightLeg,
        Self::RightFoot,
        Self::RightToeBase,
    ];

    /// All 28 canonical rig bones.
    pub const ALL: [Self; Self::COUNT] = [
        Self::Root,
        Self::Hips,
        Self::Spine,
        Self::Spine1,
        Self::Spine2,
        Self::Neck,
        Self::Head,
        Self::HeadTopEnd,
        Self::LeftShoulder,
        Self::LeftArm,
        Self::LeftForeArm,
        Self::LeftHand,
        Self::RightShoulder,
        Self::RightArm,
        Self::RightForeArm,
        Self::RightHand,
        Self::LeftUpLeg,
        Self::LeftLeg,
        Self::LeftFoot,
        Self::LeftToeBase,
        Self::RightUpLeg,
        Self::RightLeg,
        Self::RightFoot,
        Self::RightToeBase,
        Self::Jaw,
        Self::LeftWeaponSocket,
        Self::RightWeaponSocket,
        Self::TailBase,
    ];

    /// Dense array index `0..Self::COUNT`.
    #[inline]
    #[must_use]
    pub const fn index(self) -> usize {
        self as usize
    }

    /// Canonical Mixamo-style joint identifier.
    #[must_use]
    pub const fn canonical_name(self) -> &'static str {
        match self {
            Self::Root => "Root",
            Self::Hips => "Hips",
            Self::Spine => "Spine",
            Self::Spine1 => "Spine1",
            Self::Spine2 => "Spine2",
            Self::Neck => "Neck",
            Self::Head => "Head",
            Self::HeadTopEnd => "HeadTop_End",
            Self::LeftShoulder => "LeftShoulder",
            Self::LeftArm => "LeftArm",
            Self::LeftForeArm => "LeftForeArm",
            Self::LeftHand => "LeftHand",
            Self::RightShoulder => "RightShoulder",
            Self::RightArm => "RightArm",
            Self::RightForeArm => "RightForeArm",
            Self::RightHand => "RightHand",
            Self::LeftUpLeg => "LeftUpLeg",
            Self::LeftLeg => "LeftLeg",
            Self::LeftFoot => "LeftFoot",
            Self::LeftToeBase => "LeftToeBase",
            Self::RightUpLeg => "RightUpLeg",
            Self::RightLeg => "RightLeg",
            Self::RightFoot => "RightFoot",
            Self::RightToeBase => "RightToeBase",
            Self::Jaw => "Jaw",
            Self::LeftWeaponSocket => "WeaponSocket_L",
            Self::RightWeaponSocket => "WeaponSocket_R",
            Self::TailBase => "TailBase",
        }
    }

    /// Canonical hierarchical parent in the 28-bone template.
    #[must_use]
    pub const fn canonical_parent(self) -> Option<Self> {
        match self {
            Self::Root => None,
            Self::Hips => Some(Self::Root),
            Self::Spine => Some(Self::Hips),
            Self::Spine1 => Some(Self::Spine),
            Self::Spine2 => Some(Self::Spine1),
            Self::Neck => Some(Self::Spine2),
            Self::Head => Some(Self::Neck),
            Self::HeadTopEnd | Self::Jaw => Some(Self::Head),
            Self::LeftShoulder | Self::RightShoulder => Some(Self::Spine2),
            Self::LeftArm => Some(Self::LeftShoulder),
            Self::LeftForeArm => Some(Self::LeftArm),
            Self::LeftHand => Some(Self::LeftForeArm),
            Self::LeftWeaponSocket => Some(Self::LeftHand),
            Self::RightArm => Some(Self::RightShoulder),
            Self::RightForeArm => Some(Self::RightArm),
            Self::RightHand => Some(Self::RightForeArm),
            Self::RightWeaponSocket => Some(Self::RightHand),
            Self::LeftUpLeg | Self::RightUpLeg | Self::TailBase => Some(Self::Hips),
            Self::LeftLeg => Some(Self::LeftUpLeg),
            Self::LeftFoot => Some(Self::LeftLeg),
            Self::LeftToeBase => Some(Self::LeftFoot),
            Self::RightLeg => Some(Self::RightUpLeg),
            Self::RightFoot => Some(Self::RightLeg),
            Self::RightToeBase => Some(Self::RightFoot),
        }
    }

    /// Case-insensitive alias mapper covering Mixamo (`mixamorig:*`), Meshy, Genny/Persona/UE5,
    /// Blender Rigify (`.l`/`.r`), and Sasquatch/creature rig conventions.
    ///
    /// Automatically rejects twist, finger, IK/FK pole, and helper bones so they never
    /// hijack primary limb joints.
    #[must_use]
    pub fn from_alias(raw_name: &str) -> Option<Self> {
        let trimmed = raw_name.trim();
        if trimmed.is_empty() {
            return None;
        }
        // Strip namespace/armature prefixes (`mixamorig:`, `mixamorig9:`, `Manny_Mgear_Rig:`, `Armature|`).
        let after_ns = trimmed
            .rsplit_once(':')
            .map(|(_, tail)| tail)
            .unwrap_or(trimmed);
        let after_pipe = after_ns
            .rsplit_once('|')
            .map(|(_, tail)| tail)
            .unwrap_or(after_ns);
        let lower = after_pipe.to_ascii_lowercase();

        // Guard against helper/twist/finger/IK bones polluting primary joint bindings.
        for banned in [
            "twist", "ik_", "_ik", "pole", "target", "ctrl", "thumb", "index", "middle", "ring",
            "pinky", "little", "metacarpal", "eye_", "eyelid", "brow", "cheek",
        ] {
            if lower.contains(banned) {
                return None;
            }
        }
        if lower.ends_with("ik") || lower.ends_with("ctrl") {
            return None;
        }

        // Strip common rig/species prefixes while preserving meaningful tokens.
        let mut stripped = lower.as_str();
        for prefix in [
            "sasquatch_",
            "sasquatch-",
            "sasq_",
            "bigfoot_",
            "creature_",
            "beast_",
            "genny_",
            "persona_",
            "meshy_",
            "bip01_",
            "bip01 ",
            "bip001_",
            "bip001 ",
            "def-",
            "def_",
            "org-",
            "org_",
            "mch-",
            "mch_",
            "jnt_",
            "bone_",
            "sk_",
            "cc_base_",
            "valvebiped_",
            "c_",
        ] {
            if let Some(rest) = stripped.strip_prefix(prefix) {
                stripped = rest;
                break;
            }
        }

        // Strip trailing `.x` center markers (e.g. `Jaw_ref.x`, `spine_01.x`).
        if let Some(rest) = stripped.strip_suffix(".x") {
            stripped = rest;
        }

        // Extract explicit side marker if present.
        let (side, base_str) = extract_side_and_base(stripped);
        let compact: String = base_str
            .chars()
            .filter(|c| c.is_ascii_alphanumeric())
            .collect();

        // Check weapon sockets before hand fallback.
        if compact.contains("weapon") || compact.contains("propsocket") || compact.contains("grip")
        {
            return match side {
                BoneSide::Left => Some(Self::LeftWeaponSocket),
                BoneSide::Right => Some(Self::RightWeaponSocket),
                BoneSide::Center => None,
            };
        }

        match side {
            BoneSide::Center => match compact.as_str() {
                "root" | "armature" | "armatureroot" | "rootmotion" | "skeletonroot" | "master" => {
                    Some(Self::Root)
                }
                "hips" | "hip" | "pelvis" | "rootpelvis" | "cog" => Some(Self::Hips),
                "spine" | "spine0" | "spine01" | "waist" | "abdomen" | "lowerspine" => {
                    Some(Self::Spine)
                }
                "spine1" | "spine02" | "spine03" | "chest" | "torso" | "midspine" => {
                    Some(Self::Spine1)
                }
                "spine2" | "spine04" | "spine05" | "upperchest" | "upperspine" | "ribcage" => {
                    Some(Self::Spine2)
                }
                "neck" | "neck01" | "neck1" | "neckbase" => Some(Self::Neck),
                "head" | "headbase" | "skull" => Some(Self::Head),
                "headtopend" | "headtop" | "headend" | "crown" | "headtip" | "headfront" => {
                    Some(Self::HeadTopEnd)
                }
                "jaw" | "jawref" | "jawbone" | "chin" | "mandible" => Some(Self::Jaw),
                "tail" | "tailbase" | "tail01" | "tail1" | "tailroot" => Some(Self::TailBase),
                _ => None,
            },
            BoneSide::Left => match compact.as_str() {
                "shoulder" | "clavicle" | "collar" | "collarbone" => Some(Self::LeftShoulder),
                "arm" | "upperarm" | "bicep" | "humerus" | "shldr" => Some(Self::LeftArm),
                "forearm" | "lowerarm" | "elbow" | "ulna" => Some(Self::LeftForeArm),
                "hand" | "wrist" | "paw" | "palm" | "claw" => Some(Self::LeftHand),
                "upleg" | "upperleg" | "thigh" | "hip" | "femur" => Some(Self::LeftUpLeg),
                "leg" | "lowerleg" | "calf" | "shin" | "knee" | "tibia" => Some(Self::LeftLeg),
                "foot" | "ankle" | "hindpaw" | "hoof" => Some(Self::LeftFoot),
                "toebase" | "toe" | "toes" | "ball" | "foottoe" | "toeend" => {
                    Some(Self::LeftToeBase)
                }
                _ => None,
            },
            BoneSide::Right => match compact.as_str() {
                "shoulder" | "clavicle" | "collar" | "collarbone" => Some(Self::RightShoulder),
                "arm" | "upperarm" | "bicep" | "humerus" | "shldr" => Some(Self::RightArm),
                "forearm" | "lowerarm" | "elbow" | "ulna" => Some(Self::RightForeArm),
                "hand" | "wrist" | "paw" | "palm" | "claw" => Some(Self::RightHand),
                "upleg" | "upperleg" | "thigh" | "hip" | "femur" => Some(Self::RightUpLeg),
                "leg" | "lowerleg" | "calf" | "shin" | "knee" | "tibia" => Some(Self::RightLeg),
                "foot" | "ankle" | "hindpaw" | "hoof" => Some(Self::RightFoot),
                "toebase" | "toe" | "toes" | "ball" | "foottoe" | "toeend" => {
                    Some(Self::RightToeBase)
                }
                _ => None,
            },
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BoneSide {
    Center,
    Left,
    Right,
}

fn extract_side_and_base(s: &str) -> (BoneSide, &str) {
    // Prefix forms: `left_...`, `left...`, `l_...`, `l-...`, `l....`
    for (p, side) in [
        ("left_", BoneSide::Left),
        ("left-", BoneSide::Left),
        ("left.", BoneSide::Left),
        ("left ", BoneSide::Left),
        ("l_", BoneSide::Left),
        ("l-", BoneSide::Left),
        ("l.", BoneSide::Left),
        ("right_", BoneSide::Right),
        ("right-", BoneSide::Right),
        ("right.", BoneSide::Right),
        ("right ", BoneSide::Right),
        ("r_", BoneSide::Right),
        ("r-", BoneSide::Right),
        ("r.", BoneSide::Right),
    ] {
        if let Some(rest) = s.strip_prefix(p) {
            return (side, rest);
        }
    }
    // Suffix forms: `..._l`, `....l`, `...-l`, `..._left`, `...left`
    for (suf, side) in [
        ("_left", BoneSide::Left),
        (".left", BoneSide::Left),
        ("-left", BoneSide::Left),
        ("_l", BoneSide::Left),
        (".l", BoneSide::Left),
        ("-l", BoneSide::Left),
        ("_right", BoneSide::Right),
        (".right", BoneSide::Right),
        ("-right", BoneSide::Right),
        ("_r", BoneSide::Right),
        (".r", BoneSide::Right),
        ("-r", BoneSide::Right),
    ] {
        if let Some(rest) = s.strip_suffix(suf) {
            return (side, rest);
        }
    }
    // Concatenated camel-lowered Mixamo/Meshy prefixes: `leftarm`, `rightupleg`, etc.
    if let Some(rest) = s.strip_prefix("left")
        && !rest.is_empty()
    {
        return (BoneSide::Left, rest);
    }
    if let Some(rest) = s.strip_prefix("right")
        && !rest.is_empty()
    {
        return (BoneSide::Right, rest);
    }
    // Concatenated suffix forms (`handl`, `thighr`) only for known compact suffixes.
    if let Some(rest) = s.strip_suffix("left")
        && !rest.is_empty()
    {
        return (BoneSide::Left, rest);
    }
    if let Some(rest) = s.strip_suffix("right")
        && !rest.is_empty()
    {
        return (BoneSide::Right, rest);
    }
    (BoneSide::Center, s)
}

/// Target skeleton binding table mapping any Mixamo/Meshy/Genny/Persona/Sasquatch rig
/// into [`CanonicalRigBone`] slots while preserving the rig's authored rest pose and
/// explicit [`CoordFrame`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RigSkeletonMap {
    pub rig_name: String,
    pub coord_frame: CoordFrame,
    pub bone_names: Vec<String>,
    pub parents: Vec<Option<usize>>,
    /// Rest pose stored in canonical [`CoordFrame::ForeplayYUpPlusXLeft`].
    pub canonical_rest_pose: HumanoidPoseTrs,
    /// Mapping from `CanonicalRigBone::index()` -> skeleton joint index.
    pub canonical_to_joint: [Option<usize>; CanonicalRigBone::COUNT],
    /// Measured rest-pose arm elevation angle from straight-down `-Y` (`~FRAC_PI_2` for T-pose, `~0.0` for arms-down).
    pub rest_left_arm_abduction_rad: f32,
    pub rest_right_arm_abduction_rad: f32,
    /// Measured anatomical leg length from hip to foot in metres.
    pub leg_length_m: f32,
    /// Measured pelvis rest height above ground in metres.
    pub pelvis_height_m: f32,
}

impl RigSkeletonMap {
    /// Builds a [`RigSkeletonMap`] from an imported skeleton's joint names, parent links,
    /// rest transforms (expressed in `coord_frame`), and explicit [`CoordFrame`].
    pub fn from_skeleton(
        rig_name: impl Into<String>,
        coord_frame: CoordFrame,
        bone_names: Vec<String>,
        parents: Vec<Option<usize>>,
        rest_poses_in_source_frame: Vec<JointTrs>,
    ) -> Result<Self, SharedAnimError> {
        let n = bone_names.len();
        if n == 0 || parents.len() != n || rest_poses_in_source_frame.len() != n {
            return Err(SharedAnimError::InvalidSkeleton(format!(
                "mismatched skeleton arrays: names={n}, parents={}, rest={}",
                parents.len(),
                rest_poses_in_source_frame.len()
            )));
        }
        for (i, &p) in parents.iter().enumerate() {
            if let Some(parent_idx) = p
                && (parent_idx >= n || parent_idx == i)
            {
                return Err(SharedAnimError::InvalidSkeleton(format!(
                    "invalid parent {parent_idx} for bone {i}"
                )));
            }
        }

        let source_pose = HumanoidPoseTrs::new(rest_poses_in_source_frame);
        let canonical_rest_pose =
            coord_frame.convert_pose(CoordFrame::ForeplayYUpPlusXLeft, &source_pose);

        let mut canonical_to_joint = [None; CanonicalRigBone::COUNT];
        for (idx, name) in bone_names.iter().enumerate() {
            if let Some(bone) = CanonicalRigBone::from_alias(name)
                && canonical_to_joint[bone.index()].is_none()
            {
                canonical_to_joint[bone.index()] = Some(idx);
            }
        }

        // Fall back weapon sockets to hands when explicit socket bones are absent.
        if canonical_to_joint[CanonicalRigBone::LeftWeaponSocket.index()].is_none() {
            canonical_to_joint[CanonicalRigBone::LeftWeaponSocket.index()] =
                canonical_to_joint[CanonicalRigBone::LeftHand.index()];
        }
        if canonical_to_joint[CanonicalRigBone::RightWeaponSocket.index()].is_none() {
            canonical_to_joint[CanonicalRigBone::RightWeaponSocket.index()] =
                canonical_to_joint[CanonicalRigBone::RightHand.index()];
        }

        let cs = canonical_rest_pose.evaluate_component_space(&parents);
        let rest_left_arm_abduction_rad = measure_arm_abduction(
            &cs,
            canonical_to_joint[CanonicalRigBone::LeftArm.index()],
            canonical_to_joint[CanonicalRigBone::LeftForeArm.index()],
        );
        let rest_right_arm_abduction_rad = measure_arm_abduction(
            &cs,
            canonical_to_joint[CanonicalRigBone::RightArm.index()],
            canonical_to_joint[CanonicalRigBone::RightForeArm.index()],
        );

        let leg_length_m = measure_leg_length(
            &cs,
            canonical_to_joint[CanonicalRigBone::LeftUpLeg.index()],
            canonical_to_joint[CanonicalRigBone::LeftLeg.index()],
            canonical_to_joint[CanonicalRigBone::LeftFoot.index()],
        )
        .unwrap_or(0.84);

        let pelvis_height_m = canonical_to_joint[CanonicalRigBone::Hips.index()]
            .and_then(|i| cs.get(i))
            .map(|j| j.translation.y.max(0.2))
            .unwrap_or(0.94);

        Ok(Self {
            rig_name: rig_name.into(),
            coord_frame,
            bone_names,
            parents,
            canonical_rest_pose,
            canonical_to_joint,
            rest_left_arm_abduction_rad,
            rest_right_arm_abduction_rad,
            leg_length_m,
            pelvis_height_m,
        })
    }

    /// Canonical 24-bone humanoid rig in relaxed standing bind pose (arms hanging along `-Y`).
    #[must_use]
    pub fn canonical_humanoid(coord_frame: CoordFrame) -> Self {
        Self::build_preset_humanoid("canonical_humanoid_24", coord_frame, false, 1.0, 1.0)
    }

    /// Canonical 24-bone Mixamo/Meshy T-pose rig (arms extended horizontally along `±X`),
    /// matching typical Meshy GLB exports so T-pose correction can be verified end-to-end.
    #[must_use]
    pub fn meshy_tpose_24(coord_frame: CoordFrame) -> Self {
        Self::build_preset_humanoid("meshy_tpose_24", coord_frame, true, 1.0, 1.0)
    }

    /// Heavy non-humanoid Sasquatch rig preset (`2.35 m` tall, broad shoulders, longer arms,
    /// jaw + tail bones, Sasquatch naming dialect).
    #[must_use]
    pub fn sasquatch_preset() -> Self {
        let specs: &[(&str, Option<usize>, Vec3)] = &[
            ("sasquatch_root", None, Vec3::ZERO),
            ("sasquatch_pelvis", Some(0), Vec3::new(0.0, 1.18, 0.0)),
            ("sasquatch_spine", Some(1), Vec3::new(0.0, 0.17, 0.02)),
            ("sasquatch_chest", Some(2), Vec3::new(0.0, 0.20, 0.02)),
            ("sasquatch_upperchest", Some(3), Vec3::new(0.0, 0.19, 0.0)),
            ("sasquatch_neck", Some(4), Vec3::new(0.0, 0.15, 0.03)),
            ("sasquatch_head", Some(5), Vec3::new(0.0, 0.13, 0.02)),
            ("sasquatch_crown", Some(6), Vec3::new(0.0, 0.22, 0.0)),
            ("sasquatch_jaw", Some(6), Vec3::new(0.0, -0.05, 0.09)),
            ("sasquatch_l_collar", Some(4), Vec3::new(0.11, 0.12, 0.0)),
            ("sasquatch_l_upperarm", Some(9), Vec3::new(0.24, -0.02, 0.0)),
            ("sasquatch_l_forearm", Some(10), Vec3::new(0.0, -0.40, 0.0)),
            ("sasquatch_l_paw", Some(11), Vec3::new(0.0, -0.38, 0.0)),
            ("sasquatch_r_collar", Some(4), Vec3::new(-0.11, 0.12, 0.0)),
            (
                "sasquatch_r_upperarm",
                Some(13),
                Vec3::new(-0.24, -0.02, 0.0),
            ),
            ("sasquatch_r_forearm", Some(14), Vec3::new(0.0, -0.40, 0.0)),
            ("sasquatch_r_paw", Some(15), Vec3::new(0.0, -0.38, 0.0)),
            ("sasquatch_l_thigh", Some(1), Vec3::new(0.16, -0.04, 0.0)),
            ("sasquatch_l_shin", Some(17), Vec3::new(0.0, -0.52, 0.0)),
            ("sasquatch_l_foot", Some(18), Vec3::new(0.0, -0.50, 0.0)),
            ("sasquatch_l_toes", Some(19), Vec3::new(0.0, -0.10, 0.19)),
            ("sasquatch_r_thigh", Some(1), Vec3::new(-0.16, -0.04, 0.0)),
            ("sasquatch_r_shin", Some(21), Vec3::new(0.0, -0.52, 0.0)),
            ("sasquatch_r_foot", Some(22), Vec3::new(0.0, -0.50, 0.0)),
            ("sasquatch_r_toes", Some(23), Vec3::new(0.0, -0.10, 0.19)),
            ("sasquatch_tail_base", Some(1), Vec3::new(0.0, -0.06, -0.14)),
        ];

        let bone_names = specs.iter().map(|(n, _, _)| (*n).to_string()).collect();
        let parents = specs.iter().map(|(_, p, _)| *p).collect();
        let rest_poses = specs
            .iter()
            .map(|(_, _, t)| JointTrs::from_translation(*t))
            .collect();

        Self::from_skeleton(
            "sasquatch_preset",
            CoordFrame::ForeplayYUpPlusXLeft,
            bone_names,
            parents,
            rest_poses,
        )
        .expect("built-in sasquatch preset is topologically valid")
    }

    fn build_preset_humanoid(
        name: &str,
        coord_frame: CoordFrame,
        t_pose: bool,
        height_scale: f32,
        width_scale: f32,
    ) -> Self {
        let sx = coord_frame.left_x_sign() * width_scale;
        let sy = height_scale;
        let (l_fore, l_hand, r_fore, r_hand) = if t_pose {
            (
                Vec3::new(0.26 * sx, 0.0, 0.0),
                Vec3::new(0.24 * sx, 0.0, 0.0),
                Vec3::new(-0.26 * sx, 0.0, 0.0),
                Vec3::new(-0.24 * sx, 0.0, 0.0),
            )
        } else {
            (
                Vec3::new(0.0, -0.26 * sy, 0.0),
                Vec3::new(0.0, -0.24 * sy, 0.0),
                Vec3::new(0.0, -0.26 * sy, 0.0),
                Vec3::new(0.0, -0.24 * sy, 0.0),
            )
        };

        let specs: &[(CanonicalRigBone, Option<usize>, Vec3)] = &[
            (CanonicalRigBone::Root, None, Vec3::ZERO),
            (CanonicalRigBone::Hips, Some(0), Vec3::new(0.0, 0.94 * sy, 0.0)),
            (CanonicalRigBone::Spine, Some(1), Vec3::new(0.0, 0.12 * sy, 0.0)),
            (CanonicalRigBone::Spine1, Some(2), Vec3::new(0.0, 0.13 * sy, 0.0)),
            (CanonicalRigBone::Spine2, Some(3), Vec3::new(0.0, 0.14 * sy, 0.0)),
            (CanonicalRigBone::Neck, Some(4), Vec3::new(0.0, 0.14 * sy, 0.0)),
            (CanonicalRigBone::Head, Some(5), Vec3::new(0.0, 0.10 * sy, 0.0)),
            (
                CanonicalRigBone::HeadTopEnd,
                Some(6),
                Vec3::new(0.0, 0.18 * sy, 0.0),
            ),
            (
                CanonicalRigBone::LeftShoulder,
                Some(4),
                Vec3::new(0.06 * sx, 0.10 * sy, 0.0),
            ),
            (
                CanonicalRigBone::LeftArm,
                Some(8),
                Vec3::new(0.14 * sx, 0.0, 0.0),
            ),
            (CanonicalRigBone::LeftForeArm, Some(9), l_fore),
            (CanonicalRigBone::LeftHand, Some(10), l_hand),
            (
                CanonicalRigBone::RightShoulder,
                Some(4),
                Vec3::new(-0.06 * sx, 0.10 * sy, 0.0),
            ),
            (
                CanonicalRigBone::RightArm,
                Some(12),
                Vec3::new(-0.14 * sx, 0.0, 0.0),
            ),
            (CanonicalRigBone::RightForeArm, Some(13), r_fore),
            (CanonicalRigBone::RightHand, Some(14), r_hand),
            (
                CanonicalRigBone::LeftUpLeg,
                Some(1),
                Vec3::new(0.10 * sx, -0.02 * sy, 0.0),
            ),
            (
                CanonicalRigBone::LeftLeg,
                Some(16),
                Vec3::new(0.0, -0.42 * sy, 0.0),
            ),
            (
                CanonicalRigBone::LeftFoot,
                Some(17),
                Vec3::new(0.0, -0.41 * sy, 0.0),
            ),
            (
                CanonicalRigBone::LeftToeBase,
                Some(18),
                Vec3::new(0.0, -0.09 * sy, 0.12 * sy),
            ),
            (
                CanonicalRigBone::RightUpLeg,
                Some(1),
                Vec3::new(-0.10 * sx, -0.02 * sy, 0.0),
            ),
            (
                CanonicalRigBone::RightLeg,
                Some(20),
                Vec3::new(0.0, -0.42 * sy, 0.0),
            ),
            (
                CanonicalRigBone::RightFoot,
                Some(21),
                Vec3::new(0.0, -0.41 * sy, 0.0),
            ),
            (
                CanonicalRigBone::RightToeBase,
                Some(22),
                Vec3::new(0.0, -0.09 * sy, 0.12 * sy),
            ),
        ];

        let bone_names = specs
            .iter()
            .map(|(b, _, _)| format!("mixamorig:{}", b.canonical_name()))
            .collect();
        let parents = specs.iter().map(|(_, p, _)| *p).collect();
        let rest_poses = specs
            .iter()
            .map(|(_, _, t)| JointTrs::from_translation(*t))
            .collect();

        Self::from_skeleton(name, coord_frame, bone_names, parents, rest_poses)
            .expect("built-in humanoid preset is topologically valid")
    }

    /// Number of joints in the target skeleton.
    #[inline]
    #[must_use]
    pub fn bone_count(&self) -> usize {
        self.bone_names.len()
    }

    /// Resolves a [`CanonicalRigBone`] to its target skeleton joint index.
    #[inline]
    #[must_use]
    pub fn joint_index(&self, bone: CanonicalRigBone) -> Option<usize> {
        self.canonical_to_joint[bone.index()]
    }

    /// Fraction of the 24 core canonical joints successfully resolved (`0.0..=1.0`).
    #[must_use]
    pub fn core_coverage_ratio(&self) -> f32 {
        let mapped = CanonicalRigBone::CORE_24
            .iter()
            .filter(|&&b| self.joint_index(b).is_some())
            .count();
        mapped as f32 / CanonicalRigBone::CORE_24.len() as f32
    }

    /// Lists any unmapped core bones out of [`CanonicalRigBone::CORE_24`].
    #[must_use]
    pub fn unmapped_core_bones(&self) -> Vec<CanonicalRigBone> {
        CanonicalRigBone::CORE_24
            .iter()
            .copied()
            .filter(|&b| self.joint_index(b).is_none())
            .collect()
    }
}

fn measure_arm_abduction(
    cs: &[JointTrs],
    arm_idx: Option<usize>,
    fore_idx: Option<usize>,
) -> f32 {
    let (Some(a), Some(f)) = (arm_idx, fore_idx) else {
        return 0.0;
    };
    let (Some(ja), Some(jf)) = (cs.get(a), cs.get(f)) else {
        return 0.0;
    };
    let dir = (jf.translation - ja.translation).normalize_or_zero();
    if dir.length_squared() < 1e-8 {
        return 0.0;
    }
    // Angle from straight-down `-Y`: 0 rad = hanging down, FRAC_PI_2 = T-pose horizontal.
    dir.dot(Vec3::NEG_Y).clamp(-1.0, 1.0).acos()
}

fn measure_leg_length(
    cs: &[JointTrs],
    hip: Option<usize>,
    knee: Option<usize>,
    ankle: Option<usize>,
) -> Option<f32> {
    let h = cs.get(hip?)?.translation;
    let k = cs.get(knee?)?.translation;
    let a = cs.get(ankle?)?.translation;
    let len = h.distance(k) + k.distance(a);
    (len.is_finite() && len > 0.1).then_some(len)
}

// ============================================================================
// 4. AnimActionState, Sparse Clips, Two-Hand IK, and ARKit-52 Facial Frame
// ============================================================================

/// Engine-wide character action state taxonomy replacing hard-coded per-game clip enums.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum AnimActionState {
    #[default]
    Idle,
    Walk,
    Run,
    Sprint,
    Jump,
    HoverFlight,
    Swim,
    Dive,
    MeleeSlash,
    TwoHandLance,
    DanceGroove,
    PlayInstrument,
    CinematicTalk,
    HitReact,
}

impl AnimActionState {
    /// All 14 canonical action states.
    pub const ALL: [Self; 14] = [
        Self::Idle,
        Self::Walk,
        Self::Run,
        Self::Sprint,
        Self::Jump,
        Self::HoverFlight,
        Self::Swim,
        Self::Dive,
        Self::MeleeSlash,
        Self::TwoHandLance,
        Self::DanceGroove,
        Self::PlayInstrument,
        Self::CinematicTalk,
        Self::HitReact,
    ];

    /// Returns `true` for continuous ground locomotion gaits driven by stride phase.
    #[inline]
    #[must_use]
    pub const fn is_locomotion(self) -> bool {
        matches!(self, Self::Walk | Self::Run | Self::Sprint)
    }

    /// Returns `true` if this state loops seamlessly rather than clamping as a one-shot action.
    #[inline]
    #[must_use]
    pub const fn is_looping(self) -> bool {
        !matches!(self, Self::Jump | Self::MeleeSlash | Self::HitReact)
    }

    /// Recommended inertialized crossfade duration in seconds when entering this state.
    #[must_use]
    pub const fn default_blend_duration_s(self) -> f32 {
        match self {
            Self::HitReact => 0.08,
            Self::MeleeSlash | Self::Jump => 0.11,
            Self::Sprint | Self::Dive => 0.14,
            Self::Walk | Self::Run | Self::TwoHandLance => 0.16,
            Self::HoverFlight | Self::Swim | Self::DanceGroove | Self::PlayInstrument => 0.20,
            Self::Idle | Self::CinematicTalk => 0.22,
        }
    }

    /// Nominal horizontal speed (`m/s`) used for stride-phase cadence estimation.
    #[must_use]
    pub const fn nominal_speed_mps(self) -> f32 {
        match self {
            Self::Walk => 1.45,
            Self::Run => 3.60,
            Self::Sprint => 6.20,
            Self::Swim => 2.10,
            Self::HoverFlight => 8.50,
            _ => 0.0,
        }
    }

    /// Nominal full-cycle stride distance (`m`) for a 1.0x scale humanoid (scaled by leg length).
    #[must_use]
    pub const fn nominal_stride_length_m(self) -> f32 {
        match self {
            Self::Walk => 1.38,
            Self::Run => 2.45,
            Self::Sprint => 3.35,
            _ => 1.40,
        }
    }

    /// Nominal one-shot or cycle duration in seconds when not stride-driven.
    #[must_use]
    pub const fn nominal_cycle_duration_s(self) -> f32 {
        match self {
            Self::Idle | Self::CinematicTalk => 3.2,
            Self::Walk => 0.95,
            Self::Run => 0.68,
            Self::Sprint => 0.54,
            Self::Jump => 0.72,
            Self::HoverFlight => 1.60,
            Self::Swim => 1.05,
            Self::Dive => 1.10,
            Self::MeleeSlash => 0.56,
            Self::TwoHandLance => 0.90,
            Self::DanceGroove => 1.00,
            Self::PlayInstrument => 1.00,
            Self::HitReact => 0.45,
        }
    }

    /// Maps this action state to its closest [`MotionDomain`] in [`crate::motion_library`].
    #[must_use]
    pub const fn to_motion_domain(self) -> MotionDomain {
        match self {
            Self::MeleeSlash | Self::TwoHandLance | Self::HitReact => MotionDomain::Combat,
            Self::Swim | Self::Dive => MotionDomain::Swimming,
            Self::HoverFlight => MotionDomain::AerialAndFlight,
            Self::Jump => MotionDomain::ParkourAndClimb,
            Self::Idle
            | Self::Walk
            | Self::Run
            | Self::Sprint
            | Self::DanceGroove
            | Self::PlayInstrument
            | Self::CinematicTalk => MotionDomain::SportsAndSkate,
        }
    }
}

/// Instrument or two-hand prop archetype for [`TwoHandIkConstraint::for_instrument`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum InstrumentKind {
    #[default]
    Keytar,
    Guitar,
    Drums,
    DualBlades,
    TwoHandLance,
}

/// Single hand IK target expressed in canonical character component space.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct HandIkTarget {
    pub position: Vec3,
    pub rotation: Option<Quat>,
    pub pole_hint: Option<Vec3>,
    pub weight: f32,
}

impl HandIkTarget {
    /// Creates a position-only hand IK target with full weight (`1.0`).
    #[must_use]
    pub const fn at_position(position: Vec3) -> Self {
        Self {
            position,
            rotation: None,
            pole_hint: None,
            weight: 1.0,
        }
    }
}

/// Two-hand weapon or instrument IK constraint hook applied after base + augmentation evaluation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct TwoHandIkConstraint {
    pub left_hand: Option<HandIkTarget>,
    pub right_hand: Option<HandIkTarget>,
}

impl TwoHandIkConstraint {
    /// Builds a two-hand shaft/lance/blade grip from a primary right-hand anchor,
    /// shaft direction, and left-hand spacing along the shaft.
    #[must_use]
    pub fn two_hand_grip(
        right_hand_pos: Vec3,
        shaft_dir: Vec3,
        hand_spacing_m: f32,
        weight: f32,
    ) -> Self {
        let dir = shaft_dir.normalize_or(Vec3::Z);
        let w = weight.clamp(0.0, 1.0);
        Self {
            right_hand: Some(HandIkTarget {
                position: right_hand_pos,
                rotation: None,
                pole_hint: Some(right_hand_pos + Vec3::new(-0.30, -0.18, -0.25)),
                weight: w,
            }),
            left_hand: Some(HandIkTarget {
                position: right_hand_pos + dir * hand_spacing_m,
                rotation: None,
                pole_hint: Some(right_hand_pos + dir * hand_spacing_m + Vec3::new(0.30, -0.18, -0.25)),
                weight: w,
            }),
        }
    }

    /// Generates reachable component-space two-hand targets for a musical instrument or weapon
    /// anchored relative to `pelvis_height_m` and synced to `beat_phase ∈ [0, 1)`.
    #[must_use]
    pub fn for_instrument(kind: InstrumentKind, pelvis_height_m: f32, beat_phase: f32) -> Self {
        let beat = (beat_phase * TAU).sin();
        let double_beat = (beat_phase * TAU * 2.0).sin();
        match kind {
            InstrumentKind::Keytar => Self {
                // Left hand on pitch/mod ribbon neck, right hand comping the keybed.
                left_hand: Some(HandIkTarget {
                    position: Vec3::new(0.22, pelvis_height_m + 0.24 + 0.02 * beat, 0.28),
                    rotation: None,
                    pole_hint: Some(Vec3::new(0.42, pelvis_height_m + 0.14, 0.02)),
                    weight: 1.0,
                }),
                right_hand: Some(HandIkTarget {
                    position: Vec3::new(-0.12 + 0.03 * beat, pelvis_height_m + 0.18, 0.27),
                    rotation: None,
                    pole_hint: Some(Vec3::new(-0.38, pelvis_height_m + 0.10, -0.02)),
                    weight: 1.0,
                }),
            },
            InstrumentKind::Guitar => Self {
                // Left hand fretting the neck, right hand strumming across the body.
                left_hand: Some(HandIkTarget {
                    position: Vec3::new(0.24, pelvis_height_m + 0.22 + 0.02 * beat, 0.28),
                    rotation: None,
                    pole_hint: Some(Vec3::new(0.40, pelvis_height_m + 0.08, 0.05)),
                    weight: 1.0,
                }),
                right_hand: Some(HandIkTarget {
                    position: Vec3::new(
                        -0.10,
                        pelvis_height_m + 0.17 + 0.04 * double_beat,
                        0.25,
                    ),
                    rotation: None,
                    pole_hint: Some(Vec3::new(-0.36, pelvis_height_m + 0.10, -0.04)),
                    weight: 1.0,
                }),
            },
            InstrumentKind::Drums => Self {
                // Alternating stick strike arc in front of chest/snare plane.
                left_hand: Some(HandIkTarget {
                    position: Vec3::new(0.18, pelvis_height_m + 0.22 + 0.06 * beat.max(0.0), 0.30),
                    rotation: None,
                    pole_hint: Some(Vec3::new(0.38, pelvis_height_m + 0.14, -0.05)),
                    weight: 1.0,
                }),
                right_hand: Some(HandIkTarget {
                    position: Vec3::new(
                        -0.18,
                        pelvis_height_m + 0.22 + 0.06 * (-beat).max(0.0),
                        0.30,
                    ),
                    rotation: None,
                    pole_hint: Some(Vec3::new(-0.38, pelvis_height_m + 0.14, -0.05)),
                    weight: 1.0,
                }),
            },
            InstrumentKind::DualBlades => Self {
                left_hand: Some(HandIkTarget {
                    position: Vec3::new(0.24, pelvis_height_m + 0.22 + 0.03 * beat, 0.28),
                    rotation: None,
                    pole_hint: Some(Vec3::new(0.42, pelvis_height_m + 0.12, -0.08)),
                    weight: 1.0,
                }),
                right_hand: Some(HandIkTarget {
                    position: Vec3::new(-0.24, pelvis_height_m + 0.24 - 0.03 * beat, 0.30),
                    rotation: None,
                    pole_hint: Some(Vec3::new(-0.42, pelvis_height_m + 0.14, -0.08)),
                    weight: 1.0,
                }),
            },
            InstrumentKind::TwoHandLance => Self::two_hand_grip(
                Vec3::new(-0.16, pelvis_height_m + 0.22, 0.18),
                Vec3::new(0.82, 0.14, 0.55),
                0.28,
                1.0,
            ),
        }
    }
}

/// ARKit-52 facial blendshape weight frame compatible with [`FacsControl`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FacialWeightFrame {
    pub weights: [f32; FACS_CHANNEL_COUNT],
}

impl Default for FacialWeightFrame {
    fn default() -> Self {
        Self::NEUTRAL
    }
}

impl FacialWeightFrame {
    /// Neutral zeroed ARKit-52 weight vector.
    pub const NEUTRAL: Self = Self {
        weights: [0.0; FACS_CHANNEL_COUNT],
    };

    /// Sets a single [`FacsControl`] channel clamped to `[0.0, 1.0]`.
    #[inline]
    pub fn set(&mut self, control: FacsControl, value: f32) {
        self.weights[control.index()] = sanitize_f32(value, 0.0).clamp(0.0, 1.0);
    }

    /// Reads a single [`FacsControl`] channel.
    #[inline]
    #[must_use]
    pub fn get(&self, control: FacsControl) -> f32 {
        self.weights[control.index()]
    }

    /// Linearly blends two ARKit-52 frames.
    #[must_use]
    pub fn lerp(&self, other: &Self, alpha: f32) -> Self {
        let t = alpha.clamp(0.0, 1.0);
        let mut weights = [0.0_f32; FACS_CHANNEL_COUNT];
        for i in 0..FACS_CHANNEL_COUNT {
            weights[i] = (self.weights[i] + (other.weights[i] - self.weights[i]) * t).clamp(0.0, 1.0);
        }
        Self { weights }
    }

    /// Generates organic dialogue lip-sync + periodic eye-blink ARKit-52 weights from
    /// normalized `speech_energy ∈ [0, 1]`, elapsed `time_s`, `smile ∈ [0, 1]`, and `brow_emphasis ∈ [0, 1]`.
    #[must_use]
    pub fn from_dialogue_speech(
        speech_energy: f32,
        time_s: f32,
        smile: f32,
        brow_emphasis: f32,
    ) -> Self {
        let energy = sanitize_f32(speech_energy, 0.0).clamp(0.0, 1.0);
        let t = sanitize_f32(time_s, 0.0).max(0.0);
        let smile_w = sanitize_f32(smile, 0.0).clamp(0.0, 1.0);
        let brow_w = sanitize_f32(brow_emphasis, 0.0).clamp(0.0, 1.0);

        let mut frame = Self::NEUTRAL;

        // Syllable modulation (4.2 Hz primary + 7.1 Hz harmonic) for natural coarticulation.
        let syllable = (0.5 + 0.5 * (t * TAU * 4.2).sin()) * 0.72
            + (0.5 + 0.5 * (t * TAU * 7.1 + 1.1).sin()) * 0.28;
        let vowel_round = 0.5 + 0.5 * (t * TAU * 2.6 + 0.5).sin();

        let jaw = (energy * (0.28 + 0.52 * syllable)).clamp(0.0, 0.85);
        frame.set(FacsControl::JawOpen, jaw);
        frame.set(FacsControl::MouthFunnel, energy * 0.36 * vowel_round);
        frame.set(FacsControl::MouthPucker, energy * 0.24 * (1.0 - syllable));
        frame.set(FacsControl::MouthClose, (1.0 - energy) * 0.12);
        frame.set(FacsControl::MouthLowerDownLeft, jaw * 0.45);
        frame.set(FacsControl::MouthLowerDownRight, jaw * 0.45);
        frame.set(FacsControl::MouthUpperUpLeft, jaw * 0.22);
        frame.set(FacsControl::MouthUpperUpRight, jaw * 0.22);

        frame.set(FacsControl::MouthSmileLeft, smile_w * 0.75);
        frame.set(FacsControl::MouthSmileRight, smile_w * 0.75);
        frame.set(FacsControl::CheekSquintLeft, smile_w * 0.35);
        frame.set(FacsControl::CheekSquintRight, smile_w * 0.35);

        let emphasis = (brow_w + energy * 0.25 * syllable).clamp(0.0, 1.0);
        frame.set(FacsControl::BrowInnerUp, emphasis * 0.55);
        frame.set(FacsControl::BrowOuterUpLeft, emphasis * 0.30);
        frame.set(FacsControl::BrowOuterUpRight, emphasis * 0.30);

        // Periodic natural blink every 3.8 s with 0.16 s closure envelope.
        let blink_cycle = t.rem_euclid(3.8);
        let blink = if blink_cycle < 0.16 {
            (blink_cycle / 0.16 * PI).sin().clamp(0.0, 1.0)
        } else {
            0.0
        };
        frame.set(FacsControl::EyeBlinkLeft, blink);
        frame.set(FacsControl::EyeBlinkRight, blink);

        frame
    }
}

/// Authored sparse keyframe clip stored in [`CanonicalRigBone`] delta/local space
/// (e.g. a Meshy `Walking` or `Running` clip, or a retargeted Oxide/Instinct clip).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SparseActionClip {
    pub name: String,
    pub duration_s: f32,
    pub looping: bool,
    pub authored_speed_mps: f32,
    pub coord_frame: CoordFrame,
    /// Per-canonical-bone evenly sampled additive local rotation tracks over `[0, duration_s)`.
    pub bone_rotation_deltas: BTreeMap<CanonicalRigBone, Vec<Quat>>,
    /// Optional pelvis vertical bounce track (metres) over `[0, duration_s)`.
    pub pelvis_vertical_offsets: Vec<f32>,
}

impl SparseActionClip {
    /// Samples the additive local rotation delta for `bone` at normalized `phase ∈ [0, 1)`
    /// already converted into canonical [`CoordFrame::ForeplayYUpPlusXLeft`].
    #[must_use]
    pub fn sample_rotation_delta(&self, bone: CanonicalRigBone, phase: f32) -> Option<Quat> {
        let frames = self.bone_rotation_deltas.get(&bone)?;
        if frames.is_empty() {
            return None;
        }
        let q = if frames.len() == 1 {
            frames[0]
        } else {
            let p = if self.looping {
                sanitize_f32(phase, 0.0).rem_euclid(1.0)
            } else {
                sanitize_f32(phase, 0.0).clamp(0.0, 1.0)
            };
            let span = if self.looping {
                frames.len() as f32
            } else {
                (frames.len() - 1) as f32
            };
            let f = p * span;
            let i0 = (f.floor() as usize).min(frames.len() - 1);
            let i1 = if self.looping {
                (i0 + 1) % frames.len()
            } else {
                (i0 + 1).min(frames.len() - 1)
            };
            let frac = (f - f.floor()).clamp(0.0, 1.0);
            shortest_arc_slerp(frames[i0], frames[i1], frac)
        };
        Some(
            self.coord_frame
                .convert_quat(CoordFrame::ForeplayYUpPlusXLeft, q),
        )
    }

    /// Samples optional pelvis vertical bounce offset in metres at `phase ∈ [0, 1)`.
    #[must_use]
    pub fn sample_pelvis_vertical(&self, phase: f32) -> f32 {
        if self.pelvis_vertical_offsets.is_empty() {
            return 0.0;
        }
        if self.pelvis_vertical_offsets.len() == 1 {
            return sanitize_f32(self.pelvis_vertical_offsets[0], 0.0);
        }
        let n = self.pelvis_vertical_offsets.len();
        let p = if self.looping {
            sanitize_f32(phase, 0.0).rem_euclid(1.0)
        } else {
            sanitize_f32(phase, 0.0).clamp(0.0, 1.0)
        };
        let span = if self.looping { n as f32 } else { (n - 1) as f32 };
        let f = p * span;
        let i0 = (f.floor() as usize).min(n - 1);
        let i1 = if self.looping {
            (i0 + 1) % n
        } else {
            (i0 + 1).min(n - 1)
        };
        let frac = (f - f.floor()).clamp(0.0, 1.0);
        let a = sanitize_f32(self.pelvis_vertical_offsets[i0], 0.0);
        let b = sanitize_f32(self.pelvis_vertical_offsets[i1], 0.0);
        a + (b - a) * frac
    }
}

/// Optional bank of authored clips (supports sparse 2-clip Meshy rigs with only `Walk`/`Run`
/// as well as full decoded `.fipack` Instinct keyframe clip banks).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct SharedClipBank {
    pub clips: BTreeMap<AnimActionState, SparseActionClip>,
    #[serde(default)]
    pub named_clips: BTreeMap<String, SparseActionClip>,
}

impl SharedClipBank {
    /// Creates an empty clip bank (pure procedural + rest-pose augmentation).
    #[must_use]
    pub fn empty() -> Self {
        Self::default()
    }

    /// Registers an authored clip for `state` (and indexes it by `clip.name`).
    pub fn insert(&mut self, state: AnimActionState, clip: SparseActionClip) {
        self.named_clips.insert(clip.name.clone(), clip.clone());
        self.clips.insert(state, clip);
    }

    /// Registers a named authored clip without overwriting an existing [`AnimActionState`] slot.
    pub fn insert_named(&mut self, clip: SparseActionClip) {
        self.named_clips.insert(clip.name.clone(), clip);
    }

    /// Looks up an authored clip for `state`.
    #[must_use]
    pub fn get(&self, state: AnimActionState) -> Option<&SparseActionClip> {
        self.clips.get(&state)
    }

    /// Looks up an authored clip by its exact name (e.g. `"VoltekkaCast"`, `"Defend"`, `"TalkGesture"`).
    #[must_use]
    pub fn get_by_name(&self, name: &str) -> Option<&SparseActionClip> {
        self.named_clips.get(name)
    }

    /// Number of decoded/authored action-state clips loaded in this bank.
    #[must_use]
    pub fn len(&self) -> usize {
        self.clips.len()
    }

    /// True if no authored clips are registered in this bank.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.clips.is_empty() && self.named_clips.is_empty()
    }

    /// True if the bank only provides locomotion clips (`Walk`/`Run`), triggering
    /// sparse-rig procedural augmentation for all remaining action states.
    #[must_use]
    pub fn is_sparse_locomotion_only(&self) -> bool {
        !self.clips.is_empty()
            && self
                .clips
                .keys()
                .all(|&s| matches!(s, AnimActionState::Walk | AnimActionState::Run))
    }
}

// ============================================================================
// 5. SharedAnimRuntime — Stride-Locked, Inertialized, Augmented Runtime
// ============================================================================

/// Per-tick control inputs fed into [`SharedAnimRuntime::step`].
#[derive(Clone, Debug, PartialEq)]
pub struct SharedAnimInput {
    pub action: AnimActionState,
    /// Horizontal movement speed in metres/second.
    pub speed_mps: f32,
    /// Vertical velocity in metres/second (`> 0` rising, `< 0` falling/diving).
    pub vertical_mps: f32,
    /// Lateral bank/turn bias in `[-1.0, 1.0]` (`-1` left bank, `+1` right bank).
    pub lateral_bank: f32,
    /// Music tempo in beats per minute for `DanceGroove` and `PlayInstrument`.
    pub music_bpm: f32,
    /// Active instrument/prop archetype for `PlayInstrument`.
    pub instrument: InstrumentKind,
    /// Optional explicit two-hand IK constraint (overrides auto instrument targets when set).
    pub two_hand_ik: Option<TwoHandIkConstraint>,
    /// Normalized speech amplitude `[0.0, 1.0]` for `CinematicTalk` ARKit-52 lip-sync.
    pub dialogue_speech_energy: f32,
    /// Smile intensity `[0.0, 1.0]` for `CinematicTalk`.
    pub dialogue_smile: f32,
    /// Optional explicit ARKit-52 facial weights overriding procedural dialogue lip-sync.
    pub facial_override: Option<[f32; FACS_CHANNEL_COUNT]>,
    /// Optional custom crossfade duration override in seconds when switching states.
    pub blend_duration_override_s: Option<f32>,
}

impl Default for SharedAnimInput {
    fn default() -> Self {
        Self {
            action: AnimActionState::Idle,
            speed_mps: 0.0,
            vertical_mps: 0.0,
            lateral_bank: 0.0,
            music_bpm: 120.0,
            instrument: InstrumentKind::Keytar,
            two_hand_ik: None,
            dialogue_speech_energy: 0.0,
            dialogue_smile: 0.15,
            facial_override: None,
            blend_duration_override_s: None,
        }
    }
}

/// Complete evaluated frame produced by [`SharedAnimRuntime::step`].
#[derive(Clone, Debug, PartialEq)]
pub struct SharedAnimOutput {
    /// Local-space joint TRS pose expressed in the target rig's native [`CoordFrame`].
    pub local_pose: HumanoidPoseTrs,
    /// Local-space joint TRS pose in canonical [`CoordFrame::ForeplayYUpPlusXLeft`].
    pub canonical_local_pose: HumanoidPoseTrs,
    /// Component-space joint TRS transforms in canonical [`CoordFrame::ForeplayYUpPlusXLeft`].
    pub canonical_component_space: Vec<JointTrs>,
    /// Active animation state.
    pub action: AnimActionState,
    /// Current stride-locked locomotion phase in `[0.0, 1.0)`.
    pub stride_phase: f32,
    /// Current action/cycle phase in `[0.0, 1.0)`.
    pub action_phase: f32,
    /// `true` while an inertialized state crossfade is actively decaying.
    pub crossfading: bool,
    /// Optional ARKit-52 facial blendshape vector (`[f32; 52]`) when dialogue or override is active.
    pub facial_weights: Option<[f32; FACS_CHANNEL_COUNT]>,
}

/// Reusable engine-wide animation runtime uniting sparse Meshy clips, Instinct pack metadata,
/// stride-phase-locked locomotion, Bollo inertialization, anatomical augmentation layers,
/// two-hand IK, and ARKit-52 dialogue lip-sync.
#[derive(Clone, Debug)]
pub struct SharedAnimRuntime {
    rig: RigSkeletonMap,
    clip_bank: SharedClipBank,
    instinct_manifest: Option<InstinctPackManifest>,
    active_action: AnimActionState,
    stride_phase: f32,
    action_phase: f32,
    beat_phase: f32,
    elapsed_s: f32,
    inertializer: BonePoseInertializer,
    last_canonical_pose: HumanoidPoseTrs,
    last_velocities: Vec<JointVelocity>,
    last_facial: Option<FacialWeightFrame>,
}

impl SharedAnimRuntime {
    /// Creates a new [`SharedAnimRuntime`] bound to `rig` with an empty procedural clip bank.
    #[must_use]
    pub fn new(rig: RigSkeletonMap) -> Self {
        let bone_count = rig.bone_count();
        let initial_pose = rig.canonical_rest_pose.clone();
        Self {
            rig,
            clip_bank: SharedClipBank::empty(),
            instinct_manifest: None,
            active_action: AnimActionState::Idle,
            stride_phase: 0.0,
            action_phase: 0.0,
            beat_phase: 0.0,
            elapsed_s: 0.0,
            inertializer: BonePoseInertializer::new(bone_count),
            last_canonical_pose: initial_pose,
            last_velocities: vec![JointVelocity::default(); bone_count],
            last_facial: None,
        }
    }

    /// Attaches an authored [`SharedClipBank`] (e.g. a 2-clip Meshy `Walk`/`Run` bank).
    #[must_use]
    pub fn with_clip_bank(mut self, clip_bank: SharedClipBank) -> Self {
        self.clip_bank = clip_bank;
        self
    }

    /// Attaches a loaded [`InstinctPackManifest`] for telemetry and pack-aware retargeting.
    #[must_use]
    pub fn with_instinct_manifest(mut self, manifest: InstinctPackManifest) -> Self {
        self.instinct_manifest = Some(manifest);
        self
    }

    /// Decodes a binary `.fipack` (`FPACK01` / `FPACK02`) payload, loads all decoded
    /// keyframe tracks into [`SharedClipBank`], and binds its [`InstinctPackManifest`]
    /// so subsequent [`Self::step`] calls sample the decoded `.fipack` keyframes directly
    /// with Bollo inertialization.
    pub fn load_instinct_fipack_bytes(
        &mut self,
        bytes: &[u8],
    ) -> Result<InstinctPackContainerInfo, SharedAnimError> {
        let decoded = decode_instinct_fipack_bytes(bytes)?;
        for (state, clip) in decoded.clips {
            self.clip_bank.insert(state, clip);
        }
        for clip in decoded.extra_named_clips {
            self.clip_bank.insert_named(clip);
        }
        self.instinct_manifest = Some(decoded.info.header_manifest.clone());
        Ok(decoded.info)
    }

    /// Reads and loads a binary `.fipack` file from disk into [`SharedClipBank`].
    pub fn load_instinct_fipack_path(
        &mut self,
        path: impl AsRef<Path>,
    ) -> Result<InstinctPackContainerInfo, SharedAnimError> {
        let bytes = std::fs::read(path)?;
        self.load_instinct_fipack_bytes(&bytes)
    }

    /// Borrows the bound [`RigSkeletonMap`].
    #[must_use]
    pub fn rig(&self) -> &RigSkeletonMap {
        &self.rig
    }

    /// Borrows the attached [`SharedClipBank`].
    #[must_use]
    pub fn clip_bank(&self) -> &SharedClipBank {
        &self.clip_bank
    }

    /// Mutable access to register additional clips at runtime.
    pub fn clip_bank_mut(&mut self) -> &mut SharedClipBank {
        &mut self.clip_bank
    }

    /// Borrows the attached [`InstinctPackManifest`] if any.
    #[must_use]
    pub fn instinct_manifest(&self) -> Option<&InstinctPackManifest> {
        self.instinct_manifest.as_ref()
    }

    /// Currently active [`AnimActionState`].
    #[must_use]
    pub fn active_action(&self) -> AnimActionState {
        self.active_action
    }

    /// Current normalized locomotion stride phase in `[0.0, 1.0)`.
    #[must_use]
    pub fn stride_phase(&self) -> f32 {
        self.stride_phase
    }

    /// Advances the animation runtime deterministically by `dt_s` seconds and evaluates
    /// the blended, augmented, IK-refined pose and optional ARKit-52 facial weights.
    pub fn step(&mut self, input: &SharedAnimInput, dt_s: f32) -> SharedAnimOutput {
        let dt = sanitize_f32(dt_s, 0.0).clamp(0.0, 0.25);
        let speed = sanitize_f32(input.speed_mps, 0.0).max(0.0);
        let bpm = sanitize_f32(input.music_bpm, 120.0).clamp(40.0, 240.0);

        let state_changed = input.action != self.active_action;
        if state_changed {
            let incoming_action = input.action;
            // Preserve stride_phase seamlessly across Walk <-> Run <-> Sprint!
            if !incoming_action.is_locomotion() {
                self.action_phase = 0.0;
            }
            let blend_s = input
                .blend_duration_override_s
                .map(|v| sanitize_f32(v, incoming_action.default_blend_duration_s()))
                .unwrap_or_else(|| incoming_action.default_blend_duration_s())
                .clamp(0.02, 1.0);

            let incoming_now = self.evaluate_raw_canonical_pose(
                incoming_action,
                input,
                self.stride_phase,
                self.action_phase,
                self.beat_phase,
                self.elapsed_s,
            );
            let probe_dt = dt.max(1.0 / 120.0);
            let (next_stride, next_action_phase, next_beat) = self.project_phases(
                incoming_action,
                speed,
                bpm,
                probe_dt,
                self.stride_phase,
                self.action_phase,
                self.beat_phase,
            );
            let incoming_next = self.evaluate_raw_canonical_pose(
                incoming_action,
                input,
                next_stride,
                next_action_phase,
                next_beat,
                self.elapsed_s + probe_dt,
            );
            let incoming_vel = compute_pose_velocities(&incoming_now, &incoming_next, probe_dt);

            self.inertializer.trigger_transition(
                &self.last_canonical_pose,
                &self.last_velocities,
                &incoming_now,
                &incoming_vel,
                blend_s,
            );
            self.active_action = incoming_action;
        }

        // Advance clocks deterministically.
        self.elapsed_s += dt;
        let (next_stride, next_action_phase, next_beat) = self.project_phases(
            self.active_action,
            speed,
            bpm,
            dt,
            self.stride_phase,
            self.action_phase,
            self.beat_phase,
        );
        self.stride_phase = next_stride;
        self.action_phase = next_action_phase;
        self.beat_phase = next_beat;

        let raw_pose = self.evaluate_raw_canonical_pose(
            self.active_action,
            input,
            self.stride_phase,
            self.action_phase,
            self.beat_phase,
            self.elapsed_s,
        );

        let mut canonical_pose = if self.inertializer.is_active() {
            self.inertializer.advance_and_apply(dt, &raw_pose)
        } else {
            raw_pose
        };

        // Resolve optional two-hand IK constraint (explicit override or automatic instrument hook).
        // When an authored `.fipack` / clip-bank track explicitly drives arm keyframes for
        // `TwoHandLance` (e.g. a decoded `Defend` guard clip), preserve those authored arm
        // keyframes unless the caller provides an explicit `input.two_hand_ik` override.
        let authored_drives_arms = self.clip_bank.get(self.active_action).is_some_and(|clip| {
            clip.bone_rotation_deltas
                .contains_key(&CanonicalRigBone::LeftArm)
                || clip
                    .bone_rotation_deltas
                    .contains_key(&CanonicalRigBone::RightArm)
        });
        let active_ik = input.two_hand_ik.or_else(|| match self.active_action {
            AnimActionState::PlayInstrument => Some(TwoHandIkConstraint::for_instrument(
                input.instrument,
                self.rig.pelvis_height_m,
                self.beat_phase,
            )),
            AnimActionState::TwoHandLance if !authored_drives_arms => {
                Some(TwoHandIkConstraint::for_instrument(
                    InstrumentKind::TwoHandLance,
                    self.rig.pelvis_height_m,
                    self.action_phase,
                ))
            }
            _ => None,
        });
        if let Some(ik) = active_ik {
            apply_two_hand_ik(&self.rig, &mut canonical_pose, &ik);
        }

        // Evaluate optional ARKit-52 facial weights and sync optional Jaw bone.
        let facial_frame = self.evaluate_facial_weights(input, dt);
        if let (Some(frame), Some(jaw_idx)) = (
            facial_frame,
            self.rig.joint_index(CanonicalRigBone::Jaw),
        ) {
            let jaw_open = frame.get(FacsControl::JawOpen);
            let jaw_rot = Quat::from_rotation_x(jaw_open * 0.34);
            canonical_pose.joints[jaw_idx].rotation =
                safe_normalize_quat(canonical_pose.joints[jaw_idx].rotation * jaw_rot);
        }

        // Track finite-difference velocities for zero-pop future transitions.
        if dt > 1e-6 {
            self.last_velocities =
                compute_pose_velocities(&self.last_canonical_pose, &canonical_pose, dt);
        }
        self.last_canonical_pose = canonical_pose.clone();

        let canonical_component_space =
            canonical_pose.evaluate_component_space(&self.rig.parents);
        let local_pose = CoordFrame::ForeplayYUpPlusXLeft
            .convert_pose(self.rig.coord_frame, &canonical_pose);

        SharedAnimOutput {
            local_pose,
            canonical_local_pose: canonical_pose,
            canonical_component_space,
            action: self.active_action,
            stride_phase: self.stride_phase,
            action_phase: self.action_phase,
            crossfading: self.inertializer.is_active(),
            facial_weights: facial_frame.map(|f| f.weights),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn project_phases(
        &self,
        action: AnimActionState,
        speed_mps: f32,
        bpm: f32,
        dt: f32,
        stride_phase: f32,
        action_phase: f32,
        beat_phase: f32,
    ) -> (f32, f32, f32) {
        let next_beat = (beat_phase + dt * (bpm / 60.0)).rem_euclid(1.0);
        let leg_scale = (self.rig.leg_length_m / 0.84).clamp(0.5, 2.2);

        if action.is_locomotion() {
            let eff_speed = if speed_mps > 0.05 {
                speed_mps
            } else {
                action.nominal_speed_mps()
            };
            let stride_len = (action.nominal_stride_length_m() * leg_scale).max(0.4);
            let next_stride = (stride_phase + (eff_speed / stride_len) * dt).rem_euclid(1.0);
            (next_stride, next_stride, next_beat)
        } else {
            let dur = action.nominal_cycle_duration_s().max(0.1);
            let next_act = if action.is_looping() {
                (action_phase + dt / dur).rem_euclid(1.0)
            } else {
                (action_phase + dt / dur).clamp(0.0, 1.0)
            };
            (stride_phase, next_act, next_beat)
        }
    }

    fn evaluate_facial_weights(
        &mut self,
        input: &SharedAnimInput,
        dt: f32,
    ) -> Option<FacialWeightFrame> {
        let target = if let Some(override_weights) = input.facial_override {
            let mut clamped = [0.0_f32; FACS_CHANNEL_COUNT];
            for (dst, &src) in clamped.iter_mut().zip(override_weights.iter()) {
                *dst = sanitize_f32(src, 0.0).clamp(0.0, 1.0);
            }
            Some(FacialWeightFrame { weights: clamped })
        } else if self.active_action == AnimActionState::CinematicTalk
            || input.dialogue_speech_energy > 1e-3
        {
            let energy = if self.active_action == AnimActionState::CinematicTalk
                && input.dialogue_speech_energy <= 1e-3
            {
                0.55
            } else {
                input.dialogue_speech_energy
            };
            Some(FacialWeightFrame::from_dialogue_speech(
                energy,
                self.elapsed_s,
                input.dialogue_smile,
                0.28,
            ))
        } else {
            None
        };

        let smoothed = match (self.last_facial, target) {
            (Some(prev), Some(next)) => {
                let alpha = (1.0 - (-18.0 * dt).exp()).clamp(0.0, 1.0);
                Some(prev.lerp(&next, if dt > 0.0 { alpha } else { 1.0 }))
            }
            (None, Some(next)) => Some(next),
            (_, None) => None,
        };
        self.last_facial = smoothed;
        smoothed
    }

    fn evaluate_raw_canonical_pose(
        &self,
        action: AnimActionState,
        input: &SharedAnimInput,
        stride_phase: f32,
        action_phase: f32,
        beat_phase: f32,
        elapsed_s: f32,
    ) -> HumanoidPoseTrs {
        let mut pose = self.rig.canonical_rest_pose.clone();

        // 1. Always neutralize any T-pose/A-pose rest bind abduction into an anatomical baseline
        //    and give wrists/hands a natural relaxed alignment (fixes Rainline T-pose hand overhang).
        apply_relaxed_arm_baseline(&self.rig, &mut pose);

        // 2. If an authored sparse/decoded `.fipack` clip exists for this state (or Run for
        //    Sprint fallback), sample its canonical bone rotation deltas.
        //    Consult `self.instinct_manifest` so auxiliary channels (`Jaw`, `WeaponSocket`,
        //    `TailBase`) from `humanoid+aux` packs are applied faithfully when authored.
        let authored_match: Option<(&SparseActionClip, f32, f32)> =
            if let Some(clip) = self.clip_bank.get(action) {
                let phase = if action.is_locomotion() {
                    stride_phase
                } else {
                    action_phase
                };
                Some((clip, phase, 1.0))
            } else if action == AnimActionState::Sprint {
                self.clip_bank
                    .get(AnimActionState::Run)
                    .map(|run_clip| (run_clip, stride_phase, 0.85))
            } else {
                None
            };

        let aux_enabled = self
            .instinct_manifest
            .as_ref()
            .is_none_or(|m| m.has_aux_rig() || m.aux_channel_count == 0);

        if let Some((clip, phase, weight)) = authored_match {
            for &bone in &CanonicalRigBone::ALL {
                let is_aux_bone = matches!(
                    bone,
                    CanonicalRigBone::Jaw
                        | CanonicalRigBone::LeftWeaponSocket
                        | CanonicalRigBone::RightWeaponSocket
                        | CanonicalRigBone::TailBase
                );
                if is_aux_bone && !aux_enabled {
                    continue;
                }
                if let (Some(j_idx), Some(delta)) =
                    (self.rig.joint_index(bone), clip.sample_rotation_delta(bone, phase))
                {
                    // For joints explicitly authored in the clip, compose from the authored
                    // canonical rest pose directly so decoded `.fipack` keyframes reproduce
                    // without baseline arm-curl drift.
                    let base_rot = self.rig.canonical_rest_pose.joints[j_idx].rotation;
                    let scaled = shortest_arc_slerp(Quat::IDENTITY, delta, weight);
                    pose.joints[j_idx].rotation = safe_normalize_quat(base_rot * scaled);
                }
            }
            if let Some(hips_idx) = self.rig.joint_index(CanonicalRigBone::Hips) {
                pose.joints[hips_idx].translation.y += clip.sample_pelvis_vertical(phase) * weight;
            }
            // If Sprint was warped from a sparse Run clip, add sprint drive augmentation on top.
            if action == AnimActionState::Sprint
                && self.clip_bank.get(AnimActionState::Sprint).is_none()
            {
                apply_sprint_warp_overlay(&self.rig, &mut pose, stride_phase);
            }
            return pose;
        }

        // 3. Procedural augmentation layers covering all 14 states (solves the 2-clip Meshy ceiling!).
        match action {
            AnimActionState::Idle => {
                apply_idle_breathing_layer(&self.rig, &mut pose, elapsed_s);
            }
            AnimActionState::Walk => {
                apply_locomotion_layer(&self.rig, &mut pose, stride_phase, 0.42, 0.34, 0.04, 0.03);
            }
            AnimActionState::Run => {
                apply_locomotion_layer(&self.rig, &mut pose, stride_phase, 0.78, 0.68, 0.14, 0.065);
            }
            AnimActionState::Sprint => {
                apply_locomotion_layer(&self.rig, &mut pose, stride_phase, 1.02, 0.92, 0.26, 0.085);
            }
            AnimActionState::Jump => {
                apply_jump_layer(&self.rig, &mut pose, action_phase, input.vertical_mps);
            }
            AnimActionState::HoverFlight => {
                apply_hover_flight_layer(
                    &self.rig,
                    &mut pose,
                    elapsed_s,
                    sanitize_f32(input.lateral_bank, 0.0).clamp(-1.0, 1.0),
                );
            }
            AnimActionState::Swim => {
                apply_swim_layer(&self.rig, &mut pose, action_phase);
            }
            AnimActionState::Dive => {
                apply_dive_layer(&self.rig, &mut pose, action_phase);
            }
            AnimActionState::MeleeSlash => {
                apply_melee_slash_layer(&self.rig, &mut pose, action_phase);
            }
            AnimActionState::TwoHandLance => {
                apply_two_hand_lance_layer(&self.rig, &mut pose, action_phase);
            }
            AnimActionState::DanceGroove => {
                apply_dance_groove_layer(&self.rig, &mut pose, beat_phase);
            }
            AnimActionState::PlayInstrument => {
                apply_play_instrument_layer(&self.rig, &mut pose, beat_phase, input.instrument);
            }
            AnimActionState::CinematicTalk => {
                apply_cinematic_talk_layer(
                    &self.rig,
                    &mut pose,
                    elapsed_s,
                    sanitize_f32(input.dialogue_speech_energy, 0.5).clamp(0.0, 1.0),
                );
            }
            AnimActionState::HitReact => {
                apply_hit_react_layer(&self.rig, &mut pose, action_phase);
            }
        }

        pose
    }
}

// ============================================================================
// 6. Anatomical Procedural Augmentation Layers (Canonical +Y Up, +Z Fwd, +X Left)
// ============================================================================

#[inline]
fn mul_bone_rot(rig: &RigSkeletonMap, pose: &mut HumanoidPoseTrs, bone: CanonicalRigBone, q: Quat) {
    if let Some(idx) = rig.joint_index(bone) {
        pose.joints[idx].rotation = safe_normalize_quat(pose.joints[idx].rotation * q);
    }
}

/// Neutralizes T-pose / A-pose bind abduction so arms hang comfortably alongside the torso
/// (~6° natural hip clearance) with softly flexed elbows and inward-curled palms (never T-pose).
fn apply_relaxed_arm_baseline(rig: &RigSkeletonMap, pose: &mut HumanoidPoseTrs) {
    // Target resting abduction from straight down `-Y` is ~0.11 rad (~6.3 deg) so hands stay close to hips.
    let target_abduction = 0.11_f32;
    let left_delta = (rig.rest_left_arm_abduction_rad - target_abduction).max(0.0);
    let right_delta = (rig.rest_right_arm_abduction_rad - target_abduction).max(0.0);

    // In canonical (+Y up, +Z fwd, +X left):
    // Rotating `+X` downward toward `-Y` is a NEGATIVE rotation around `+Z`.
    // Rotating `-X` downward toward `-Y` is a POSITIVE rotation around `+Z`.
    if left_delta > 1e-4 {
        mul_bone_rot(
            rig,
            pose,
            CanonicalRigBone::LeftArm,
            Quat::from_rotation_z(-left_delta),
        );
    } else {
        mul_bone_rot(
            rig,
            pose,
            CanonicalRigBone::LeftArm,
            Quat::from_rotation_z(0.06),
        );
    }

    if right_delta > 1e-4 {
        mul_bone_rot(
            rig,
            pose,
            CanonicalRigBone::RightArm,
            Quat::from_rotation_z(right_delta),
        );
    } else {
        mul_bone_rot(
            rig,
            pose,
            CanonicalRigBone::RightArm,
            Quat::from_rotation_z(-0.06),
        );
    }

    // Soft anatomical elbow flexion (`-X` bends downward forearm forward toward `+Z`).
    mul_bone_rot(
        rig,
        pose,
        CanonicalRigBone::LeftForeArm,
        Quat::from_rotation_x(-0.18),
    );
    mul_bone_rot(
        rig,
        pose,
        CanonicalRigBone::RightForeArm,
        Quat::from_rotation_x(-0.18),
    );

    // Natural relaxed hand curl & pronation aligned along the forearm (eliminates T-pose wrist kink).
    mul_bone_rot(
        rig,
        pose,
        CanonicalRigBone::LeftHand,
        Quat::from_rotation_z(-0.14) * Quat::from_rotation_y(-0.12),
    );
    mul_bone_rot(
        rig,
        pose,
        CanonicalRigBone::RightHand,
        Quat::from_rotation_z(0.14) * Quat::from_rotation_y(0.12),
    );
}

/// Relaxed standing idle built cleanly from the authored rest pose:
/// level pelvis (zero spine kink), gentle chest respiration, subtle shoulder lift & weight sway.
fn apply_idle_breathing_layer(rig: &RigSkeletonMap, pose: &mut HumanoidPoseTrs, elapsed_s: f32) {
    let breath = (elapsed_s * TAU / 3.4).sin();
    let sway = (elapsed_s * TAU / 6.8).sin();

    // Keep pelvis level in pitch/roll to prevent spine kink; only tiny natural lateral weight shift.
    if let Some(hips_idx) = rig.joint_index(CanonicalRigBone::Hips) {
        pose.joints[hips_idx].translation.x += sway * 0.008;
        pose.joints[hips_idx].translation.y += breath * 0.004;
    }

    mul_bone_rot(
        rig,
        pose,
        CanonicalRigBone::Spine,
        Quat::from_rotation_x(breath * 0.014),
    );
    mul_bone_rot(
        rig,
        pose,
        CanonicalRigBone::Spine1,
        Quat::from_rotation_x(-breath * 0.020),
    );
    mul_bone_rot(
        rig,
        pose,
        CanonicalRigBone::Spine2,
        Quat::from_rotation_x(-breath * 0.018),
    );
    mul_bone_rot(
        rig,
        pose,
        CanonicalRigBone::LeftShoulder,
        Quat::from_rotation_z(breath * 0.025),
    );
    mul_bone_rot(
        rig,
        pose,
        CanonicalRigBone::RightShoulder,
        Quat::from_rotation_z(-breath * 0.025),
    );
    mul_bone_rot(
        rig,
        pose,
        CanonicalRigBone::Head,
        Quat::from_rotation_y(sway * 0.04) * Quat::from_rotation_x(breath * 0.012),
    );
}

/// Stride-phase-locked bipedal locomotion with guaranteed CONTRALATERAL arm swing:
/// - In canonical `(+Y up, +Z forward, +X left)`, rotating a downward `-Y` limb by `theta < 0`
///   around `+X` swings its distal end FORWARD (`+Z`).
/// - At `stride = sin(TAU * phase) > 0` (e.g. `phase = 0.25`):
///   - `LeftUpLeg` pitches by `-stride * leg_amp` -> Left foot swings FORWARD (`+Z`).
///   - `RightUpLeg` pitches by `+stride * leg_amp` -> Right foot swings BACKWARD (`-Z`).
///   - `RightArm` pitches by `-stride * arm_amp` -> Right hand swings FORWARD (`+Z`)!
///   - `LeftArm` pitches by `+stride * arm_amp` -> Left hand swings BACKWARD (`-Z`)!
fn apply_locomotion_layer(
    rig: &RigSkeletonMap,
    pose: &mut HumanoidPoseTrs,
    stride_phase: f32,
    leg_amp: f32,
    arm_amp: f32,
    forward_lean: f32,
    bounce_m: f32,
) {
    let angle = stride_phase * TAU;
    let stride = angle.sin();
    let double_freq = (angle * 2.0).cos();

    // Vertical gait bob (double stride frequency) + pelvis counter-yaw.
    if let Some(hips_idx) = rig.joint_index(CanonicalRigBone::Hips) {
        pose.joints[hips_idx].translation.y += -double_freq * bounce_m;
    }
    mul_bone_rot(
        rig,
        pose,
        CanonicalRigBone::Hips,
        Quat::from_rotation_y(-stride * 0.09) * Quat::from_rotation_z(stride * 0.03),
    );

    // Torso forward lean + counter-rotation opposing pelvis yaw.
    mul_bone_rot(
        rig,
        pose,
        CanonicalRigBone::Spine,
        Quat::from_rotation_x(forward_lean * 0.45) * Quat::from_rotation_y(stride * 0.06),
    );
    mul_bone_rot(
        rig,
        pose,
        CanonicalRigBone::Spine1,
        Quat::from_rotation_x(forward_lean * 0.35) * Quat::from_rotation_y(stride * 0.08),
    );
    mul_bone_rot(
        rig,
        pose,
        CanonicalRigBone::Spine2,
        Quat::from_rotation_x(forward_lean * 0.20) * Quat::from_rotation_y(stride * 0.07),
    );
    // Keep head level despite torso forward lean.
    mul_bone_rot(
        rig,
        pose,
        CanonicalRigBone::Neck,
        Quat::from_rotation_x(-forward_lean * 0.45),
    );
    mul_bone_rot(
        rig,
        pose,
        CanonicalRigBone::Head,
        Quat::from_rotation_x(-forward_lean * 0.35) * Quat::from_rotation_y(-stride * 0.05),
    );

    // Legs: left leg forward when stride > 0 (`-stride * leg_amp`).
    let left_hip_pitch = -stride * leg_amp;
    let right_hip_pitch = stride * leg_amp;
    mul_bone_rot(
        rig,
        pose,
        CanonicalRigBone::LeftUpLeg,
        Quat::from_rotation_x(left_hip_pitch),
    );
    mul_bone_rot(
        rig,
        pose,
        CanonicalRigBone::RightUpLeg,
        Quat::from_rotation_x(right_hip_pitch),
    );

    // Knee bends strictly backward (`+X` rotation on downward `-Y` shin).
    let left_knee = (0.14 + (angle - 0.8).sin().max(0.0) * (leg_amp * 0.95)).clamp(0.05, 1.45);
    let right_knee =
        (0.14 + (angle + PI - 0.8).sin().max(0.0) * (leg_amp * 0.95)).clamp(0.05, 1.45);
    mul_bone_rot(
        rig,
        pose,
        CanonicalRigBone::LeftLeg,
        Quat::from_rotation_x(left_knee),
    );
    mul_bone_rot(
        rig,
        pose,
        CanonicalRigBone::RightLeg,
        Quat::from_rotation_x(right_knee),
    );

    // Ankle dorsiflexion / push-off.
    mul_bone_rot(
        rig,
        pose,
        CanonicalRigBone::LeftFoot,
        Quat::from_rotation_x(-left_knee * 0.35 + stride * 0.14),
    );
    mul_bone_rot(
        rig,
        pose,
        CanonicalRigBone::RightFoot,
        Quat::from_rotation_x(-right_knee * 0.35 - stride * 0.14),
    );

    // CONTRALATERAL arm swing: left leg forward (`stride > 0`) => RIGHT arm forward (`-stride * arm_amp`)!
    let left_arm_pitch = stride * arm_amp;
    let right_arm_pitch = -stride * arm_amp;
    mul_bone_rot(
        rig,
        pose,
        CanonicalRigBone::LeftArm,
        Quat::from_rotation_x(left_arm_pitch),
    );
    mul_bone_rot(
        rig,
        pose,
        CanonicalRigBone::RightArm,
        Quat::from_rotation_x(right_arm_pitch),
    );

    // Dynamic elbow flex increases on forward arm drive (`-X` flexes elbow forward).
    let base_elbow_extra = (arm_amp * 0.65).clamp(0.08, 0.85);
    mul_bone_rot(
        rig,
        pose,
        CanonicalRigBone::LeftForeArm,
        Quat::from_rotation_x(-(base_elbow_extra + (-stride).max(0.0) * 0.28)),
    );
    mul_bone_rot(
        rig,
        pose,
        CanonicalRigBone::RightForeArm,
        Quat::from_rotation_x(-(base_elbow_extra + stride.max(0.0) * 0.28)),
    );
}

fn apply_sprint_warp_overlay(rig: &RigSkeletonMap, pose: &mut HumanoidPoseTrs, stride_phase: f32) {
    let stride = (stride_phase * TAU).sin();
    mul_bone_rot(rig, pose, CanonicalRigBone::Spine, Quat::from_rotation_x(0.14));
    mul_bone_rot(rig, pose, CanonicalRigBone::Spine1, Quat::from_rotation_x(0.10));
    mul_bone_rot(rig, pose, CanonicalRigBone::Neck, Quat::from_rotation_x(-0.14));
    mul_bone_rot(
        rig,
        pose,
        CanonicalRigBone::LeftArm,
        Quat::from_rotation_x(stride * 0.22),
    );
    mul_bone_rot(
        rig,
        pose,
        CanonicalRigBone::RightArm,
        Quat::from_rotation_x(-stride * 0.22),
    );
    mul_bone_rot(
        rig,
        pose,
        CanonicalRigBone::LeftForeArm,
        Quat::from_rotation_x(-0.42),
    );
    mul_bone_rot(
        rig,
        pose,
        CanonicalRigBone::RightForeArm,
        Quat::from_rotation_x(-0.42),
    );
}

fn apply_jump_layer(
    rig: &RigSkeletonMap,
    pose: &mut HumanoidPoseTrs,
    phase: f32,
    vertical_mps: f32,
) {
    let apex = (phase * PI).sin().clamp(0.0, 1.0);
    let rise_bias = (vertical_mps * 0.08).clamp(-0.35, 0.35);

    mul_bone_rot(
        rig,
        pose,
        CanonicalRigBone::Spine,
        Quat::from_rotation_x(0.12 - rise_bias * 0.3),
    );
    mul_bone_rot(
        rig,
        pose,
        CanonicalRigBone::LeftUpLeg,
        Quat::from_rotation_x(-0.62 * apex - 0.15),
    );
    mul_bone_rot(
        rig,
        pose,
        CanonicalRigBone::RightUpLeg,
        Quat::from_rotation_x(-0.32 * apex - 0.05),
    );
    mul_bone_rot(
        rig,
        pose,
        CanonicalRigBone::LeftLeg,
        Quat::from_rotation_x(0.95 * apex + 0.20),
    );
    mul_bone_rot(
        rig,
        pose,
        CanonicalRigBone::RightLeg,
        Quat::from_rotation_x(0.65 * apex + 0.15),
    );
    mul_bone_rot(
        rig,
        pose,
        CanonicalRigBone::LeftArm,
        Quat::from_rotation_x(-0.75 * apex) * Quat::from_rotation_z(0.32 * apex),
    );
    mul_bone_rot(
        rig,
        pose,
        CanonicalRigBone::RightArm,
        Quat::from_rotation_x(-0.55 * apex) * Quat::from_rotation_z(-0.32 * apex),
    );
}

fn apply_hover_flight_layer(
    rig: &RigSkeletonMap,
    pose: &mut HumanoidPoseTrs,
    elapsed_s: f32,
    lateral_bank: f32,
) {
    let hover = (elapsed_s * TAU / 1.8).sin();
    let bank_roll = -lateral_bank * 0.42;

    if let Some(hips_idx) = rig.joint_index(CanonicalRigBone::Hips) {
        pose.joints[hips_idx].translation.y += hover * 0.04;
    }
    mul_bone_rot(
        rig,
        pose,
        CanonicalRigBone::Hips,
        Quat::from_rotation_x(0.36) * Quat::from_rotation_z(bank_roll),
    );
    mul_bone_rot(
        rig,
        pose,
        CanonicalRigBone::Spine1,
        Quat::from_rotation_x(-0.14),
    );
    mul_bone_rot(
        rig,
        pose,
        CanonicalRigBone::Neck,
        Quat::from_rotation_x(-0.22),
    );
    // Trailing heroic legs with slight stagger.
    mul_bone_rot(
        rig,
        pose,
        CanonicalRigBone::LeftUpLeg,
        Quat::from_rotation_x(0.24 + hover * 0.05),
    );
    mul_bone_rot(
        rig,
        pose,
        CanonicalRigBone::RightUpLeg,
        Quat::from_rotation_x(-0.18 - hover * 0.05),
    );
    mul_bone_rot(
        rig,
        pose,
        CanonicalRigBone::RightLeg,
        Quat::from_rotation_x(0.42),
    );
    // Swept stabilizing arms reacting to lateral bank.
    mul_bone_rot(
        rig,
        pose,
        CanonicalRigBone::LeftArm,
        Quat::from_rotation_x(0.35) * Quat::from_rotation_z(0.38 + lateral_bank * 0.16),
    );
    mul_bone_rot(
        rig,
        pose,
        CanonicalRigBone::RightArm,
        Quat::from_rotation_x(0.35) * Quat::from_rotation_z(-0.38 + lateral_bank * 0.16),
    );
}

fn apply_swim_layer(rig: &RigSkeletonMap, pose: &mut HumanoidPoseTrs, phase: f32) {
    let a = phase * TAU;
    let stroke = a.sin();
    let kick = (a * 2.0).sin();

    // Prone horizontal swim body pitch (~76 deg forward) + body roll.
    mul_bone_rot(
        rig,
        pose,
        CanonicalRigBone::Hips,
        Quat::from_rotation_x(1.32) * Quat::from_rotation_y(stroke * 0.22),
    );
    mul_bone_rot(
        rig,
        pose,
        CanonicalRigBone::Spine1,
        Quat::from_rotation_x(-0.18) * Quat::from_rotation_y(-stroke * 0.15),
    );
    mul_bone_rot(
        rig,
        pose,
        CanonicalRigBone::Neck,
        Quat::from_rotation_x(-0.68),
    );
    mul_bone_rot(
        rig,
        pose,
        CanonicalRigBone::Head,
        Quat::from_rotation_x(-0.28) * Quat::from_rotation_y(stroke * 0.18),
    );
    // Alternating freestyle reach/pull arms.
    mul_bone_rot(
        rig,
        pose,
        CanonicalRigBone::LeftArm,
        Quat::from_rotation_x(-1.45 - stroke * 1.15) * Quat::from_rotation_z(0.28),
    );
    mul_bone_rot(
        rig,
        pose,
        CanonicalRigBone::RightArm,
        Quat::from_rotation_x(-1.45 + stroke * 1.15) * Quat::from_rotation_z(-0.28),
    );
    // Flutter kick legs.
    mul_bone_rot(
        rig,
        pose,
        CanonicalRigBone::LeftUpLeg,
        Quat::from_rotation_x(-kick * 0.26),
    );
    mul_bone_rot(
        rig,
        pose,
        CanonicalRigBone::RightUpLeg,
        Quat::from_rotation_x(kick * 0.26),
    );
    mul_bone_rot(
        rig,
        pose,
        CanonicalRigBone::LeftLeg,
        Quat::from_rotation_x(0.18 + kick.max(0.0) * 0.22),
    );
    mul_bone_rot(
        rig,
        pose,
        CanonicalRigBone::RightLeg,
        Quat::from_rotation_x(0.18 + (-kick).max(0.0) * 0.22),
    );
}

fn apply_dive_layer(rig: &RigSkeletonMap, pose: &mut HumanoidPoseTrs, phase: f32) {
    let streamline = (phase * PI).sin().clamp(0.0, 1.0);
    mul_bone_rot(
        rig,
        pose,
        CanonicalRigBone::Hips,
        Quat::from_rotation_x(1.75 + 0.18 * streamline),
    );
    mul_bone_rot(
        rig,
        pose,
        CanonicalRigBone::Spine1,
        Quat::from_rotation_x(0.10),
    );
    // Arms extended cleanly overhead into a hydrodynamic needle.
    mul_bone_rot(
        rig,
        pose,
        CanonicalRigBone::LeftArm,
        Quat::from_rotation_x(-2.85) * Quat::from_rotation_z(-0.08),
    );
    mul_bone_rot(
        rig,
        pose,
        CanonicalRigBone::RightArm,
        Quat::from_rotation_x(-2.85) * Quat::from_rotation_z(0.08),
    );
    mul_bone_rot(
        rig,
        pose,
        CanonicalRigBone::LeftForeArm,
        Quat::from_rotation_x(0.14),
    );
    mul_bone_rot(
        rig,
        pose,
        CanonicalRigBone::RightForeArm,
        Quat::from_rotation_x(0.14),
    );
}

fn apply_melee_slash_layer(rig: &RigSkeletonMap, pose: &mut HumanoidPoseTrs, phase: f32) {
    // Windup [0, 0.3), strike [0.3, 0.65), follow-through [0.65, 1.0].
    let swing = if phase < 0.30 {
        -(phase / 0.30)
    } else if phase < 0.65 {
        -1.0 + 2.0 * ((phase - 0.30) / 0.35)
    } else {
        1.0 - 0.45 * ((phase - 0.65) / 0.35)
    };

    mul_bone_rot(
        rig,
        pose,
        CanonicalRigBone::Hips,
        Quat::from_rotation_y(swing * 0.35),
    );
    mul_bone_rot(
        rig,
        pose,
        CanonicalRigBone::Spine1,
        Quat::from_rotation_x(0.16) * Quat::from_rotation_y(swing * 0.42),
    );
    mul_bone_rot(
        rig,
        pose,
        CanonicalRigBone::RightArm,
        Quat::from_rotation_x(-1.15 - swing * 0.55)
            * Quat::from_rotation_y(swing * 0.95)
            * Quat::from_rotation_z(-0.35),
    );
    mul_bone_rot(
        rig,
        pose,
        CanonicalRigBone::RightForeArm,
        Quat::from_rotation_x(-0.45),
    );
    mul_bone_rot(
        rig,
        pose,
        CanonicalRigBone::LeftArm,
        Quat::from_rotation_x(-0.45 + swing * 0.35) * Quat::from_rotation_z(0.28),
    );
    mul_bone_rot(
        rig,
        pose,
        CanonicalRigBone::LeftUpLeg,
        Quat::from_rotation_x(-0.28),
    );
    mul_bone_rot(
        rig,
        pose,
        CanonicalRigBone::LeftLeg,
        Quat::from_rotation_x(0.32),
    );
    mul_bone_rot(
        rig,
        pose,
        CanonicalRigBone::RightUpLeg,
        Quat::from_rotation_x(0.24),
    );
}

fn apply_two_hand_lance_layer(rig: &RigSkeletonMap, pose: &mut HumanoidPoseTrs, phase: f32) {
    let thrust = (phase * TAU).sin();
    mul_bone_rot(
        rig,
        pose,
        CanonicalRigBone::Hips,
        Quat::from_rotation_y(-0.32),
    );
    mul_bone_rot(
        rig,
        pose,
        CanonicalRigBone::Spine1,
        Quat::from_rotation_x(0.14) * Quat::from_rotation_y(0.18 + thrust * 0.08),
    );
    mul_bone_rot(
        rig,
        pose,
        CanonicalRigBone::LeftUpLeg,
        Quat::from_rotation_x(-0.24),
    );
    mul_bone_rot(
        rig,
        pose,
        CanonicalRigBone::LeftLeg,
        Quat::from_rotation_x(0.28),
    );
    mul_bone_rot(
        rig,
        pose,
        CanonicalRigBone::RightUpLeg,
        Quat::from_rotation_x(0.22),
    );
}

fn apply_dance_groove_layer(rig: &RigSkeletonMap, pose: &mut HumanoidPoseTrs, beat_phase: f32) {
    let beat = (beat_phase * TAU).sin();
    let bounce = (beat_phase * TAU * 2.0).sin().max(0.0);

    if let Some(hips_idx) = rig.joint_index(CanonicalRigBone::Hips) {
        pose.joints[hips_idx].translation.y -= bounce * 0.045;
        pose.joints[hips_idx].translation.x += beat * 0.04;
    }
    mul_bone_rot(
        rig,
        pose,
        CanonicalRigBone::Hips,
        Quat::from_rotation_y(beat * 0.22) * Quat::from_rotation_z(-beat * 0.08),
    );
    mul_bone_rot(
        rig,
        pose,
        CanonicalRigBone::Spine1,
        Quat::from_rotation_y(-beat * 0.18) * Quat::from_rotation_x(bounce * 0.08),
    );
    mul_bone_rot(
        rig,
        pose,
        CanonicalRigBone::Head,
        Quat::from_rotation_x(bounce * 0.14) * Quat::from_rotation_z(beat * 0.07),
    );
    // Knees absorb the beat bounce.
    mul_bone_rot(
        rig,
        pose,
        CanonicalRigBone::LeftUpLeg,
        Quat::from_rotation_x(-bounce * 0.24),
    );
    mul_bone_rot(
        rig,
        pose,
        CanonicalRigBone::RightUpLeg,
        Quat::from_rotation_x(-bounce * 0.24),
    );
    mul_bone_rot(
        rig,
        pose,
        CanonicalRigBone::LeftLeg,
        Quat::from_rotation_x(bounce * 0.48),
    );
    mul_bone_rot(
        rig,
        pose,
        CanonicalRigBone::RightLeg,
        Quat::from_rotation_x(bounce * 0.48),
    );
    // Rhythmic alternating dance arms.
    mul_bone_rot(
        rig,
        pose,
        CanonicalRigBone::LeftArm,
        Quat::from_rotation_x(-0.65 - beat * 0.35) * Quat::from_rotation_z(0.28 + bounce * 0.12),
    );
    mul_bone_rot(
        rig,
        pose,
        CanonicalRigBone::RightArm,
        Quat::from_rotation_x(-0.65 + beat * 0.35) * Quat::from_rotation_z(-0.28 - bounce * 0.12),
    );
    mul_bone_rot(
        rig,
        pose,
        CanonicalRigBone::LeftForeArm,
        Quat::from_rotation_x(-0.75),
    );
    mul_bone_rot(
        rig,
        pose,
        CanonicalRigBone::RightForeArm,
        Quat::from_rotation_x(-0.75),
    );
}

fn apply_play_instrument_layer(
    rig: &RigSkeletonMap,
    pose: &mut HumanoidPoseTrs,
    beat_phase: f32,
    instrument: InstrumentKind,
) {
    let beat = (beat_phase * TAU).sin();
    let nod = (beat_phase * TAU * 2.0).sin().max(0.0);
    let torso_yaw = match instrument {
        InstrumentKind::Keytar | InstrumentKind::Guitar => -0.18,
        InstrumentKind::Drums => 0.0,
        InstrumentKind::DualBlades | InstrumentKind::TwoHandLance => -0.12,
    };

    if let Some(hips_idx) = rig.joint_index(CanonicalRigBone::Hips) {
        pose.joints[hips_idx].translation.y -= nod * 0.022;
    }
    mul_bone_rot(
        rig,
        pose,
        CanonicalRigBone::Spine1,
        Quat::from_rotation_y(torso_yaw + beat * 0.08) * Quat::from_rotation_x(0.08),
    );
    mul_bone_rot(
        rig,
        pose,
        CanonicalRigBone::Head,
        Quat::from_rotation_x(nod * 0.12) * Quat::from_rotation_y(-torso_yaw * 0.6),
    );
    // Arms are subsequently locked to exact instrument hand positions by `apply_two_hand_ik`.
}

fn apply_cinematic_talk_layer(
    rig: &RigSkeletonMap,
    pose: &mut HumanoidPoseTrs,
    elapsed_s: f32,
    speech_energy: f32,
) {
    apply_idle_breathing_layer(rig, pose, elapsed_s);
    let gesture = (elapsed_s * TAU * 0.65).sin();
    let emphasis = (elapsed_s * TAU * 1.45).sin() * speech_energy;

    mul_bone_rot(
        rig,
        pose,
        CanonicalRigBone::Head,
        Quat::from_rotation_x(emphasis * 0.09)
            * Quat::from_rotation_y(gesture * 0.10)
            * Quat::from_rotation_z(emphasis * 0.05),
    );
    mul_bone_rot(
        rig,
        pose,
        CanonicalRigBone::RightArm,
        Quat::from_rotation_x(-0.28 - speech_energy * 0.22 * (0.5 + 0.5 * gesture)),
    );
    mul_bone_rot(
        rig,
        pose,
        CanonicalRigBone::RightForeArm,
        Quat::from_rotation_x(-0.55 - speech_energy * 0.25),
    );
    mul_bone_rot(
        rig,
        pose,
        CanonicalRigBone::LeftArm,
        Quat::from_rotation_x(-0.18 - speech_energy * 0.14 * (0.5 - 0.5 * gesture)),
    );
    mul_bone_rot(
        rig,
        pose,
        CanonicalRigBone::LeftForeArm,
        Quat::from_rotation_x(-0.38 - speech_energy * 0.15),
    );
}

fn apply_hit_react_layer(rig: &RigSkeletonMap, pose: &mut HumanoidPoseTrs, phase: f32) {
    // Sharp recoil peaking at phase ~ 0.22, decaying cleanly to 0 at phase = 1.0.
    let recoil = if phase < 0.22 {
        (phase / 0.22 * FRAC_PI_2).sin()
    } else {
        (((1.0 - phase) / 0.78).clamp(0.0, 1.0) * FRAC_PI_2).sin()
    };

    mul_bone_rot(
        rig,
        pose,
        CanonicalRigBone::Hips,
        Quat::from_rotation_x(-recoil * 0.24) * Quat::from_rotation_y(-recoil * 0.18),
    );
    mul_bone_rot(
        rig,
        pose,
        CanonicalRigBone::Spine1,
        Quat::from_rotation_x(-recoil * 0.34),
    );
    mul_bone_rot(
        rig,
        pose,
        CanonicalRigBone::Head,
        Quat::from_rotation_x(-recoil * 0.28),
    );
    mul_bone_rot(
        rig,
        pose,
        CanonicalRigBone::LeftArm,
        Quat::from_rotation_x(-recoil * 0.45) * Quat::from_rotation_z(recoil * 0.45),
    );
    mul_bone_rot(
        rig,
        pose,
        CanonicalRigBone::RightArm,
        Quat::from_rotation_x(-recoil * 0.35) * Quat::from_rotation_z(-recoil * 0.45),
    );
}

// ============================================================================
// 7. Analytical Two-Hand IK Solver Hook
// ============================================================================

/// Solves two-hand weapon or instrument IK targets onto `pose` in canonical component space,
/// preserving exact upper-arm and forearm bone lengths via [`solve_two_bone_ik`].
pub fn apply_two_hand_ik(
    rig: &RigSkeletonMap,
    pose: &mut HumanoidPoseTrs,
    constraint: &TwoHandIkConstraint,
) {
    if let Some(target) = constraint.left_hand
        && let (Some(u), Some(f), Some(h)) = (
            rig.joint_index(CanonicalRigBone::LeftArm),
            rig.joint_index(CanonicalRigBone::LeftForeArm),
            rig.joint_index(CanonicalRigBone::LeftHand),
        )
    {
        solve_arm_chain_ik(rig, pose, u, f, h, 1.0, &target);
    }

    if let Some(target) = constraint.right_hand
        && let (Some(u), Some(f), Some(h)) = (
            rig.joint_index(CanonicalRigBone::RightArm),
            rig.joint_index(CanonicalRigBone::RightForeArm),
            rig.joint_index(CanonicalRigBone::RightHand),
        )
    {
        solve_arm_chain_ik(rig, pose, u, f, h, -1.0, &target);
    }
}

fn solve_arm_chain_ik(
    rig: &RigSkeletonMap,
    pose: &mut HumanoidPoseTrs,
    upper_idx: usize,
    fore_idx: usize,
    hand_idx: usize,
    side_x_sign: f32,
    target: &HandIkTarget,
) {
    let weight = sanitize_f32(target.weight, 0.0).clamp(0.0, 1.0);
    if weight <= 1e-5 || !target.position.is_finite() {
        return;
    }

    let cs = evaluate_component_space_poses(&rig.parents, &pose.joints);
    let (Some(&upper_cs), Some(&fore_cs), Some(&hand_cs)) =
        (cs.get(upper_idx), cs.get(fore_idx), cs.get(hand_idx))
    else {
        return;
    };

    let parent_cs = rig
        .parents
        .get(upper_idx)
        .copied()
        .flatten()
        .and_then(|p| cs.get(p).copied())
        .unwrap_or(JointTrs::IDENTITY);

    let p0 = upper_cs.translation;
    let p1 = fore_cs.translation;
    let p2 = hand_cs.translation;
    let pole = target
        .pole_hint
        .filter(|v| v.is_finite())
        .unwrap_or_else(|| p1 + Vec3::new(side_x_sign * 0.28, -0.15, -0.32));

    let (solved_mid, solved_tip) = solve_two_bone_ik(p0, p1, p2, target.position, pole);

    // Step 1: Align upper arm bone vector `p0 -> p1` onto `p0 -> solved_mid`.
    let u_old = p1 - p0;
    let u_new = solved_mid - p0;
    let dq_upper = safe_rotation_arc(u_old, u_new);
    let r_upper_cs_target = safe_normalize_quat(dq_upper * upper_cs.rotation);
    let r_upper_local_target =
        safe_normalize_quat(parent_cs.rotation.inverse() * r_upper_cs_target);
    pose.joints[upper_idx].rotation =
        shortest_arc_slerp(pose.joints[upper_idx].rotation, r_upper_local_target, weight);

    // Step 2: Re-evaluate forearm & hand CS from the updated upper arm, then align forearm onto `solved_tip`.
    let upper_cs_new = parent_cs.mul_trs(pose.joints[upper_idx]);
    let fore_cs_mid = upper_cs_new.mul_trs(pose.joints[fore_idx]);
    let hand_cs_mid = fore_cs_mid.mul_trs(pose.joints[hand_idx]);

    let f_old = hand_cs_mid.translation - fore_cs_mid.translation;
    let f_new = solved_tip - fore_cs_mid.translation;
    let dq_fore = safe_rotation_arc(f_old, f_new);
    let r_fore_cs_target = safe_normalize_quat(dq_fore * fore_cs_mid.rotation);
    let r_fore_local_target =
        safe_normalize_quat(upper_cs_new.rotation.inverse() * r_fore_cs_target);
    pose.joints[fore_idx].rotation =
        shortest_arc_slerp(pose.joints[fore_idx].rotation, r_fore_local_target, weight);

    // Step 3: Optional wrist/hand world orientation lock.
    if let Some(hand_cs_rot) = target.rotation {
        let fore_cs_final = upper_cs_new.mul_trs(pose.joints[fore_idx]);
        let r_hand_local_target =
            safe_normalize_quat(fore_cs_final.rotation.inverse() * safe_normalize_quat(hand_cs_rot));
        pose.joints[hand_idx].rotation =
            shortest_arc_slerp(pose.joints[hand_idx].rotation, r_hand_local_target, weight);
    }
}

// ============================================================================
// 8. Instinct Pack Manifest, .fipack Container & moves.tsv Loaders
// ============================================================================

/// Aux or universal rig bus declaration recorded in v2 Instinct manifests (`FPACK02`).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct InstinctRigBus {
    pub rig_class: String,
    pub namespace: String,
    pub schema_hash: String,
    pub root: String,
    pub tip_count: usize,
    pub channel_count: usize,
    pub holdout_err_deg: f32,
    pub tips: Vec<String>,
    pub channels: Vec<String>,
}

/// Complete parsed Instinct pack manifest matching on-disk `manifest.json` and `.fipack` JSON headers.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct InstinctPackManifest {
    pub name: String,
    pub slug: Option<String>,
    pub author: String,
    pub version: String,
    pub description: String,
    pub created_utc: String,
    pub license: String,
    pub shareable: bool,
    pub has_private_sources: bool,
    pub pack_file: Option<String>,
    pub instinct_file: Option<String>,
    pub report_file: Option<String>,
    pub moves_file: Option<String>,
    pub clip_count: usize,
    pub unique_clip_count: Option<usize>,
    pub train_clip_count: Option<usize>,
    pub holdout_clip_count: Option<usize>,
    pub frame_count: usize,
    pub hidden_width: usize,
    pub holdout_err_deg: f32,
    pub holdout_elbows_cm: Option<f32>,
    pub holdout_knees_cm: Option<f32>,
    pub holdout_shoulders_cm: Option<f32>,
    pub baseline_elbows_cm: Option<f32>,
    pub baseline_knees_cm: Option<f32>,
    pub baseline_shoulders_cm: Option<f32>,
    pub rig_mode: Option<String>,
    pub aux_channel_count: usize,
    pub aux_holdout_err_deg: f32,
    pub aux_channels: Vec<String>,
    pub universal_tip_count: usize,
    pub universal_channel_count: usize,
    pub universal_holdout_err_deg: f32,
    pub universal_tips: Vec<String>,
    pub buses: Vec<InstinctRigBus>,
    pub warnings: Vec<String>,
    pub sources: Vec<String>,
}

impl InstinctPackManifest {
    /// Parses an Instinct `manifest.json` payload from raw UTF-8 bytes.
    pub fn from_json_bytes(bytes: &[u8]) -> Result<Self, SharedAnimError> {
        let text = std::str::from_utf8(bytes)?;
        Self::from_json_str(text)
    }

    /// Parses an Instinct `manifest.json` payload from a JSON string.
    pub fn from_json_str(json: &str) -> Result<Self, SharedAnimError> {
        let root = parse_json(json)?;
        let obj = root
            .as_object()
            .ok_or_else(|| SharedAnimError::InvalidJson {
                offset: 0,
                message: "expected top-level JSON object".into(),
            })?;

        let name = get_required_str(obj, "name")?.to_string();
        let author = get_optional_str(obj, "author").unwrap_or_default().to_string();
        let version = get_required_str(obj, "version")?.to_string();

        let mut buses = Vec::new();
        if let Some(arr) = obj.get("buses").and_then(JsonValue::as_array) {
            for item in arr {
                if let Some(b_obj) = item.as_object() {
                    buses.push(InstinctRigBus {
                        rig_class: get_optional_str(b_obj, "rig_class")
                            .unwrap_or_default()
                            .to_string(),
                        namespace: get_optional_str(b_obj, "namespace")
                            .unwrap_or_default()
                            .to_string(),
                        schema_hash: get_optional_str(b_obj, "schema_hash")
                            .unwrap_or_default()
                            .to_string(),
                        root: get_optional_str(b_obj, "root")
                            .unwrap_or_default()
                            .to_string(),
                        tip_count: get_optional_usize(b_obj, "tip_count").unwrap_or(0),
                        channel_count: get_optional_usize(b_obj, "channel_count").unwrap_or(0),
                        holdout_err_deg: get_optional_f32(b_obj, "holdout_err_deg").unwrap_or(0.0),
                        tips: get_string_array(b_obj, "tips"),
                        channels: get_string_array(b_obj, "channels"),
                    });
                }
            }
        }

        Ok(Self {
            name,
            slug: get_optional_str(obj, "slug").map(str::to_string),
            author,
            version,
            description: get_optional_str(obj, "description")
                .unwrap_or_default()
                .to_string(),
            created_utc: get_optional_str(obj, "created_utc")
                .unwrap_or_default()
                .to_string(),
            license: get_optional_str(obj, "license")
                .unwrap_or_default()
                .to_string(),
            shareable: get_optional_bool(obj, "shareable").unwrap_or(false),
            has_private_sources: get_optional_bool(obj, "has_private_sources").unwrap_or(false),
            pack_file: get_optional_str(obj, "pack_file").map(str::to_string),
            instinct_file: get_optional_str(obj, "instinct_file").map(str::to_string),
            report_file: get_optional_str(obj, "report_file").map(str::to_string),
            moves_file: get_optional_str(obj, "moves_file").map(str::to_string),
            clip_count: get_optional_usize(obj, "clip_count").unwrap_or(0),
            unique_clip_count: get_optional_usize(obj, "unique_clip_count"),
            train_clip_count: get_optional_usize(obj, "train_clip_count"),
            holdout_clip_count: get_optional_usize(obj, "holdout_clip_count"),
            frame_count: get_optional_usize(obj, "frame_count").unwrap_or(0),
            hidden_width: get_optional_usize(obj, "hidden_width").unwrap_or(0),
            holdout_err_deg: get_optional_f32(obj, "holdout_err_deg").unwrap_or(0.0),
            holdout_elbows_cm: get_optional_f32(obj, "holdout_elbows_cm"),
            holdout_knees_cm: get_optional_f32(obj, "holdout_knees_cm"),
            holdout_shoulders_cm: get_optional_f32(obj, "holdout_shoulders_cm"),
            baseline_elbows_cm: get_optional_f32(obj, "baseline_elbows_cm"),
            baseline_knees_cm: get_optional_f32(obj, "baseline_knees_cm"),
            baseline_shoulders_cm: get_optional_f32(obj, "baseline_shoulders_cm"),
            rig_mode: get_optional_str(obj, "rig_mode").map(str::to_string),
            aux_channel_count: get_optional_usize(obj, "aux_channel_count").unwrap_or(0),
            aux_holdout_err_deg: get_optional_f32(obj, "aux_holdout_err_deg").unwrap_or(0.0),
            aux_channels: get_string_array(obj, "aux_channels"),
            universal_tip_count: get_optional_usize(obj, "universal_tip_count").unwrap_or(0),
            universal_channel_count: get_optional_usize(obj, "universal_channel_count").unwrap_or(0),
            universal_holdout_err_deg: get_optional_f32(obj, "universal_holdout_err_deg")
                .unwrap_or(0.0),
            universal_tips: get_string_array(obj, "universal_tips"),
            buses,
            warnings: get_string_array(obj, "warnings"),
            sources: get_string_array(obj, "sources"),
        })
    }

    /// Loads an Instinct `manifest.json` from an explicit file path.
    pub fn from_manifest_path(path: impl AsRef<Path>) -> Result<Self, SharedAnimError> {
        let bytes = std::fs::read(path)?;
        Self::from_json_bytes(&bytes)
    }

    /// Loads `manifest.json` from an Instinct pack directory.
    pub fn from_pack_dir(dir: impl AsRef<Path>) -> Result<Self, SharedAnimError> {
        Self::from_manifest_path(dir.as_ref().join("manifest.json"))
    }

    /// Returns `true` when this pack includes aux rig channels (`humanoid+aux` / `FPACK02`).
    #[must_use]
    pub fn has_aux_rig(&self) -> bool {
        self.aux_channel_count > 0 || !self.aux_channels.is_empty() || !self.buses.is_empty()
    }
}

/// Summary of a binary section embedded inside a `.fipack` container (`FPINST01` / `FPINST02`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct InstinctContainerSection {
    pub tag: u8,
    pub magic: String,
    pub byte_len: usize,
}

/// Parsed binary header and payload layout of a `.fipack` (`FPACK01` v1 or `FPACK02` v2) file.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct InstinctPackContainerInfo {
    pub format_magic: String,
    pub format_version: u8,
    pub header_manifest: InstinctPackManifest,
    pub sections: Vec<InstinctContainerSection>,
    pub trailer_bytes: usize,
}

fn read_u32_le(bytes: &[u8], cursor: &mut usize) -> Result<u32, SharedAnimError> {
    let end = cursor
        .checked_add(4)
        .ok_or_else(|| SharedAnimError::InvalidContainer("cursor overflow reading u32".into()))?;
    let raw = bytes.get(*cursor..end).ok_or_else(|| {
        SharedAnimError::InvalidContainer(format!(
            "truncated u32 at offset {}: need {end} bytes, have {}",
            *cursor,
            bytes.len()
        ))
    })?;
    let arr: [u8; 4] = raw.try_into().map_err(|_| {
        SharedAnimError::InvalidContainer(format!("invalid u32 slice at offset {}", *cursor))
    })?;
    *cursor = end;
    Ok(u32::from_le_bytes(arr))
}

fn read_u16_le(bytes: &[u8], cursor: &mut usize) -> Result<u16, SharedAnimError> {
    let end = cursor
        .checked_add(2)
        .ok_or_else(|| SharedAnimError::InvalidContainer("cursor overflow reading u16".into()))?;
    let raw = bytes.get(*cursor..end).ok_or_else(|| {
        SharedAnimError::InvalidContainer(format!(
            "truncated u16 at offset {}: need {end} bytes, have {}",
            *cursor,
            bytes.len()
        ))
    })?;
    let arr: [u8; 2] = raw.try_into().map_err(|_| {
        SharedAnimError::InvalidContainer(format!("invalid u16 slice at offset {}", *cursor))
    })?;
    *cursor = end;
    Ok(u16::from_le_bytes(arr))
}

fn read_f32_le(bytes: &[u8], cursor: &mut usize) -> Result<f32, SharedAnimError> {
    let bits = read_u32_le(bytes, cursor)?;
    let v = f32::from_bits(bits);
    if !v.is_finite() {
        return Err(SharedAnimError::InvalidContainer(
            "non-finite f32 in .fipack track payload".into(),
        ));
    }
    Ok(v)
}

/// Binary section magic for embedded keyframe animation tracks inside `.fipack` (`FPACK01`/`FPACK02`).
pub const FIPACK_CLIPS_SECTION_MAGIC: &[u8; 8] = b"FPCLIPS1";
/// Section tag used for embedded keyframe clip sections inside `FPACK02` containers.
pub const FIPACK_CLIPS_SECTION_TAG: u8 = 2;

/// Complete decoded result of parsing a `.fipack` (`FPACK01`/`FPACK02`) container,
/// including its header metadata and all decoded binary keyframe clips.
#[derive(Clone, Debug, PartialEq)]
pub struct DecodedInstinctPack {
    pub info: InstinctPackContainerInfo,
    pub clips: Vec<(AnimActionState, SparseActionClip)>,
    pub extra_named_clips: Vec<SparseActionClip>,
}

fn action_state_to_u16(state: AnimActionState) -> u16 {
    match state {
        AnimActionState::Idle => 0,
        AnimActionState::Walk => 1,
        AnimActionState::Run => 2,
        AnimActionState::Sprint => 3,
        AnimActionState::Jump => 4,
        AnimActionState::HoverFlight => 5,
        AnimActionState::Swim => 6,
        AnimActionState::Dive => 7,
        AnimActionState::MeleeSlash => 8,
        AnimActionState::TwoHandLance => 9,
        AnimActionState::DanceGroove => 10,
        AnimActionState::PlayInstrument => 11,
        AnimActionState::CinematicTalk => 12,
        AnimActionState::HitReact => 13,
    }
}

fn action_state_from_u16(id: u16) -> Option<AnimActionState> {
    match id {
        0 => Some(AnimActionState::Idle),
        1 => Some(AnimActionState::Walk),
        2 => Some(AnimActionState::Run),
        3 => Some(AnimActionState::Sprint),
        4 => Some(AnimActionState::Jump),
        5 => Some(AnimActionState::HoverFlight),
        6 => Some(AnimActionState::Swim),
        7 => Some(AnimActionState::Dive),
        8 => Some(AnimActionState::MeleeSlash),
        9 => Some(AnimActionState::TwoHandLance),
        10 => Some(AnimActionState::DanceGroove),
        11 => Some(AnimActionState::PlayInstrument),
        12 => Some(AnimActionState::CinematicTalk),
        13 => Some(AnimActionState::HitReact),
        _ => None,
    }
}

fn coord_frame_to_u8(frame: CoordFrame) -> u8 {
    match frame {
        CoordFrame::ForeplayYUpPlusXLeft => 0,
        CoordFrame::GennyYUpPlusXLeft => 1,
        CoordFrame::PersonaMeshyYUpMinusXLeft => 2,
        CoordFrame::Fpm1ZUpPlusXLeft => 3,
    }
}

fn coord_frame_from_u8(id: u8) -> Result<CoordFrame, SharedAnimError> {
    match id {
        0 => Ok(CoordFrame::ForeplayYUpPlusXLeft),
        1 => Ok(CoordFrame::GennyYUpPlusXLeft),
        2 => Ok(CoordFrame::PersonaMeshyYUpMinusXLeft),
        3 => Ok(CoordFrame::Fpm1ZUpPlusXLeft),
        other => Err(SharedAnimError::InvalidContainer(format!(
            "unknown CoordFrame tag {other} in FPCLIPS1 section"
        ))),
    }
}

/// Encodes a slice of `(AnimActionState, SparseActionClip)` into an `FPCLIPS1` binary section.
#[must_use]
pub fn encode_fipack_clips_section(clips: &[(AnimActionState, SparseActionClip)]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(FIPACK_CLIPS_SECTION_MAGIC);
    out.extend_from_slice(&1_u16.to_le_bytes()); // section format version 1
    out.extend_from_slice(&0_u16.to_le_bytes()); // reserved flags
    out.extend_from_slice(&(clips.len() as u32).to_le_bytes());

    for (state, clip) in clips {
        out.extend_from_slice(&action_state_to_u16(*state).to_le_bytes());
        out.push(u8::from(clip.looping));
        out.push(coord_frame_to_u8(clip.coord_frame));

        let name_bytes = clip.name.as_bytes();
        let name_len = name_bytes.len().min(u16::MAX as usize) as u16;
        out.extend_from_slice(&name_len.to_le_bytes());
        out.extend_from_slice(&name_bytes[..usize::from(name_len)]);

        out.extend_from_slice(&sanitize_f32(clip.duration_s, 1.0).max(0.05).to_le_bytes());
        out.extend_from_slice(&sanitize_f32(clip.authored_speed_mps, 0.0).max(0.0).to_le_bytes());

        out.extend_from_slice(&(clip.pelvis_vertical_offsets.len() as u32).to_le_bytes());
        for &y in &clip.pelvis_vertical_offsets {
            out.extend_from_slice(&sanitize_f32(y, 0.0).to_le_bytes());
        }

        out.extend_from_slice(&(clip.bone_rotation_deltas.len() as u32).to_le_bytes());
        for (&bone, frames) in &clip.bone_rotation_deltas {
            out.extend_from_slice(&(bone.index() as u16).to_le_bytes());
            out.push(0_u8); // encoding 0 = quaternion xyzw f32x4
            out.push(0_u8); // reserved
            out.extend_from_slice(&(frames.len() as u32).to_le_bytes());
            for &q in frames {
                let qn = safe_normalize_quat(q);
                out.extend_from_slice(&qn.x.to_le_bytes());
                out.extend_from_slice(&qn.y.to_le_bytes());
                out.extend_from_slice(&qn.z.to_le_bytes());
                out.extend_from_slice(&qn.w.to_le_bytes());
            }
        }
    }
    out
}

/// Decodes an `FPCLIPS1` binary section into `(AnimActionState, SparseActionClip)` entries.
/// Supports both quaternion (`encoding = 0`, 4x `f32`) and Euler YXZ (`encoding = 1`, 3x `f32`)
/// per-joint keyframe tracks.
pub fn decode_fipack_clips_section(
    section_bytes: &[u8],
) -> Result<Vec<(AnimActionState, SparseActionClip)>, SharedAnimError> {
    if section_bytes.len() < 16 || section_bytes.get(0..8) != Some(FIPACK_CLIPS_SECTION_MAGIC) {
        return Err(SharedAnimError::InvalidContainer(
            "missing FPCLIPS1 section magic".into(),
        ));
    }
    let mut cursor = 8_usize;
    let sec_ver = read_u16_le(section_bytes, &mut cursor)?;
    let _flags = read_u16_le(section_bytes, &mut cursor)?;
    if sec_ver != 1 {
        return Err(SharedAnimError::InvalidContainer(format!(
            "unsupported FPCLIPS1 section version {sec_ver}"
        )));
    }
    let clip_count = read_u32_le(section_bytes, &mut cursor)? as usize;
    if clip_count > 1024 {
        return Err(SharedAnimError::InvalidContainer(format!(
            "implausible FPCLIPS1 clip count {clip_count}"
        )));
    }

    let mut out = Vec::with_capacity(clip_count);
    for _ in 0..clip_count {
        let action_id = read_u16_le(section_bytes, &mut cursor)?;
        let action = action_state_from_u16(action_id).ok_or_else(|| {
            SharedAnimError::InvalidContainer(format!(
                "unknown AnimActionState tag {action_id} in FPCLIPS1"
            ))
        })?;
        let looping_byte = *section_bytes.get(cursor).ok_or_else(|| {
            SharedAnimError::InvalidContainer("truncated clip looping byte".into())
        })?;
        cursor += 1;
        let frame_byte = *section_bytes.get(cursor).ok_or_else(|| {
            SharedAnimError::InvalidContainer("truncated clip coord_frame byte".into())
        })?;
        cursor += 1;
        let coord_frame = coord_frame_from_u8(frame_byte)?;

        let name_len = usize::from(read_u16_le(section_bytes, &mut cursor)?);
        let name_end = cursor.checked_add(name_len).ok_or_else(|| {
            SharedAnimError::InvalidContainer("clip name length overflow".into())
        })?;
        let name_raw = section_bytes.get(cursor..name_end).ok_or_else(|| {
            SharedAnimError::InvalidContainer("truncated clip name bytes".into())
        })?;
        let name = std::str::from_utf8(name_raw)?.to_string();
        cursor = name_end;

        let duration_s = read_f32_le(section_bytes, &mut cursor)?.max(0.05);
        let authored_speed_mps = read_f32_le(section_bytes, &mut cursor)?.max(0.0);

        let pelvis_count = read_u32_le(section_bytes, &mut cursor)? as usize;
        if pelvis_count > 16_384 {
            return Err(SharedAnimError::InvalidContainer(format!(
                "implausible pelvis sample count {pelvis_count}"
            )));
        }
        let mut pelvis_vertical_offsets = Vec::with_capacity(pelvis_count);
        for _ in 0..pelvis_count {
            pelvis_vertical_offsets.push(read_f32_le(section_bytes, &mut cursor)?);
        }

        let track_count = read_u32_le(section_bytes, &mut cursor)? as usize;
        if track_count > 128 {
            return Err(SharedAnimError::InvalidContainer(format!(
                "implausible bone track count {track_count}"
            )));
        }
        let mut bone_rotation_deltas = BTreeMap::new();
        for _ in 0..track_count {
            let bone_id = usize::from(read_u16_le(section_bytes, &mut cursor)?);
            let bone = CanonicalRigBone::ALL.get(bone_id).copied().ok_or_else(|| {
                SharedAnimError::InvalidContainer(format!(
                    "out-of-range CanonicalRigBone id {bone_id}"
                ))
            })?;
            let encoding = *section_bytes.get(cursor).ok_or_else(|| {
                SharedAnimError::InvalidContainer("truncated track encoding byte".into())
            })?;
            cursor += 1;
            let _reserved = *section_bytes.get(cursor).ok_or_else(|| {
                SharedAnimError::InvalidContainer("truncated track reserved byte".into())
            })?;
            cursor += 1;

            let frame_count = read_u32_le(section_bytes, &mut cursor)? as usize;
            if frame_count > 16_384 {
                return Err(SharedAnimError::InvalidContainer(format!(
                    "implausible keyframe count {frame_count}"
                )));
            }
            let mut frames = Vec::with_capacity(frame_count);
            match encoding {
                0 => {
                    for _ in 0..frame_count {
                        let x = read_f32_le(section_bytes, &mut cursor)?;
                        let y = read_f32_le(section_bytes, &mut cursor)?;
                        let z = read_f32_le(section_bytes, &mut cursor)?;
                        let w = read_f32_le(section_bytes, &mut cursor)?;
                        frames.push(safe_normalize_quat(Quat::from_xyzw(x, y, z, w)));
                    }
                }
                1 => {
                    for _ in 0..frame_count {
                        let yaw = read_f32_le(section_bytes, &mut cursor)?;
                        let pitch = read_f32_le(section_bytes, &mut cursor)?;
                        let roll = read_f32_le(section_bytes, &mut cursor)?;
                        frames.push(safe_normalize_quat(Quat::from_euler(
                            bevy_math::EulerRot::YXZ,
                            yaw,
                            pitch,
                            roll,
                        )));
                    }
                }
                other => {
                    return Err(SharedAnimError::InvalidContainer(format!(
                        "unsupported FPCLIPS1 track encoding {other}"
                    )));
                }
            }
            bone_rotation_deltas.insert(bone, frames);
        }

        out.push((
            action,
            SparseActionClip {
                name,
                duration_s,
                looping: looping_byte != 0,
                authored_speed_mps,
                coord_frame,
                bone_rotation_deltas,
                pelvis_vertical_offsets,
            },
        ));
    }

    Ok(out)
}

/// Decodes a complete `.fipack` (`FPACK01` v1 or `FPACK02` v2) binary buffer, returning its
/// [`InstinctPackContainerInfo`] and all embedded `FPCLIPS1` binary keyframe tracks.
pub fn decode_instinct_fipack_bytes(bytes: &[u8]) -> Result<DecodedInstinctPack, SharedAnimError> {
    let info = InstinctPackContainerInfo::inspect_fipack_bytes(bytes)?;
    let mut cursor = 8_usize;
    let hdr_len = read_u32_le(bytes, &mut cursor)? as usize;
    cursor = cursor
        .checked_add(hdr_len)
        .ok_or_else(|| SharedAnimError::InvalidContainer("header cursor overflow".into()))?;

    let mut clips = Vec::new();
    let extra_named_clips = Vec::new();

    if info.format_version == 1 {
        let payload_len = read_u32_le(bytes, &mut cursor)? as usize;
        let payload_end = cursor
            .checked_add(payload_len)
            .ok_or_else(|| SharedAnimError::InvalidContainer("v1 payload overflow".into()))?;
        let payload_slice = bytes.get(cursor..payload_end).ok_or_else(|| {
            SharedAnimError::InvalidContainer("truncated v1 payload during decode".into())
        })?;
        if payload_slice.starts_with(FIPACK_CLIPS_SECTION_MAGIC) {
            clips.extend(decode_fipack_clips_section(payload_slice)?);
        }
    } else {
        let section_count = read_u32_le(bytes, &mut cursor)? as usize;
        for idx in 0..section_count {
            let _tag = *bytes.get(cursor).ok_or_else(|| {
                SharedAnimError::InvalidContainer(format!("truncated v2 section tag {idx}"))
            })?;
            cursor += 1;
            let sec_len = read_u32_le(bytes, &mut cursor)? as usize;
            let sec_end = cursor.checked_add(sec_len).ok_or_else(|| {
                SharedAnimError::InvalidContainer(format!("v2 section {idx} overflow"))
            })?;
            let sec_slice = bytes.get(cursor..sec_end).ok_or_else(|| {
                SharedAnimError::InvalidContainer(format!("truncated v2 section {idx} body"))
            })?;
            if sec_slice.starts_with(FIPACK_CLIPS_SECTION_MAGIC) {
                clips.extend(decode_fipack_clips_section(sec_slice)?);
            }
            cursor = sec_end;
        }
    }

    Ok(DecodedInstinctPack {
        info,
        clips,
        extra_named_clips,
    })
}

/// Escapes a string literal safely for minimal RFC-8259 JSON serialization without external crates.
fn escape_json_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                use std::fmt::Write as _;
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out
}

/// Encodes an explicit `FPACK02` Instinct pack containing a valid JSON manifest header,
/// an `FPINST02` metadata section, and an `FPCLIPS1` binary keyframe section.
#[must_use]
pub fn encode_fipack_v2(
    pack_name: &str,
    version: &str,
    clips: &[(AnimActionState, SparseActionClip)],
) -> Vec<u8> {
    let total_frames: usize = clips
        .iter()
        .map(|(_, c)| {
            c.bone_rotation_deltas
                .values()
                .map(Vec::len)
                .max()
                .unwrap_or(0)
        })
        .sum();
    let sources_json: Vec<String> = clips
        .iter()
        .map(|(_, c)| format!("\"open_instinct/{}\"", escape_json_str(&c.name)))
        .collect();

    let header_json = format!(
        "{{\"name\":\"{}\",\"author\":\"Foreplay\",\"version\":\"{}\",\"description\":\"Open deterministic FPACK02 keyframe pack\",\"license\":\"MPL-2.0\",\"shareable\":true,\"has_private_sources\":false,\"clip_count\":{},\"frame_count\":{},\"hidden_width\":64,\"holdout_err_deg\":0.0,\"rig_mode\":\"humanoid+aux\",\"aux_channel_count\":2,\"aux_channels\":[\"Jaw\",\"weapon_r\"],\"sources\":[{}]}}",
        escape_json_str(pack_name),
        escape_json_str(version),
        clips.len(),
        total_frames,
        sources_json.join(",")
    );
    let hdr_bytes = header_json.as_bytes();

    // Section 1: minimal valid FPINST02 neural header marker (12 bytes)
    let mut inst_sec = Vec::with_capacity(12);
    inst_sec.extend_from_slice(b"FPINST02");
    inst_sec.extend_from_slice(&(clips.len() as u32).to_le_bytes());

    // Section 2: full binary FPCLIPS1 keyframe tracks
    let clips_sec = encode_fipack_clips_section(clips);

    let mut out = Vec::with_capacity(64 + hdr_bytes.len() + inst_sec.len() + clips_sec.len());
    out.extend_from_slice(b"FPACK02");
    out.push(2_u8);
    out.extend_from_slice(&(hdr_bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(hdr_bytes);
    out.extend_from_slice(&2_u32.to_le_bytes()); // 2 sections

    out.push(1_u8);
    out.extend_from_slice(&(inst_sec.len() as u32).to_le_bytes());
    out.extend_from_slice(&inst_sec);

    out.push(FIPACK_CLIPS_SECTION_TAG);
    out.extend_from_slice(&(clips_sec.len() as u32).to_le_bytes());
    out.extend_from_slice(&clips_sec);

    out
}

/// Deterministic builder creating a valid open `FPACK02` binary with authored per-joint
/// quaternion/Euler keyframes for all 8 canonical gameplay clips:
/// `Idle`, `Walk`, `Run`, `Attack`, `Defend`, `Jump`, `VoltekkaCast`, and `TalkGesture`.
#[must_use]
pub fn encode_open_instinct_fipack(pack_name: &str, version: &str) -> Vec<u8> {
    let q_euler = |yaw: f32, pitch: f32, roll: f32| {
        safe_normalize_quat(Quat::from_euler(bevy_math::EulerRot::YXZ, yaw, pitch, roll))
    };

    let sample_cycle = |n: usize, f: &dyn Fn(f32) -> Quat| -> Vec<Quat> {
        (0..n)
            .map(|i| {
                let t = i as f32 / n as f32;
                f(t)
            })
            .collect()
    };

    let idle_clip = SparseActionClip {
        name: "Idle".into(),
        duration_s: 2.4,
        looping: true,
        authored_speed_mps: 0.0,
        coord_frame: CoordFrame::ForeplayYUpPlusXLeft,
        bone_rotation_deltas: BTreeMap::from([
            (
                CanonicalRigBone::Spine1,
                sample_cycle(8, &|t| q_euler(0.06 * (t * TAU).sin(), 0.12 + 0.04 * (t * TAU).cos(), 0.0)),
            ),
            (
                CanonicalRigBone::Head,
                sample_cycle(8, &|t| q_euler(0.18 * (t * TAU).sin(), -0.05, 0.04)),
            ),
            (
                CanonicalRigBone::LeftArm,
                sample_cycle(8, &|t| q_euler(0.0, -0.22 + 0.05 * (t * TAU).sin(), 0.18)),
            ),
            (
                CanonicalRigBone::RightArm,
                sample_cycle(8, &|t| q_euler(0.0, -0.24 - 0.05 * (t * TAU).sin(), -0.18)),
            ),
        ]),
        pelvis_vertical_offsets: vec![0.0, 0.012, 0.02, 0.012, 0.0, -0.01, -0.015, -0.01],
    };

    let walk_clip = SparseActionClip {
        name: "Walk".into(),
        duration_s: 0.92,
        looping: true,
        authored_speed_mps: 1.55,
        coord_frame: CoordFrame::ForeplayYUpPlusXLeft,
        bone_rotation_deltas: BTreeMap::from([
            (
                CanonicalRigBone::Spine1,
                sample_cycle(8, &|t| q_euler(0.15 * (t * TAU).sin(), 0.14, 0.0)),
            ),
            (
                CanonicalRigBone::LeftUpLeg,
                sample_cycle(8, &|t| Quat::from_rotation_x(-0.56 * (t * TAU).sin())),
            ),
            (
                CanonicalRigBone::RightUpLeg,
                sample_cycle(8, &|t| Quat::from_rotation_x(0.56 * (t * TAU).sin())),
            ),
            (
                CanonicalRigBone::LeftArm,
                sample_cycle(8, &|t| Quat::from_rotation_x(0.46 * (t * TAU).sin())),
            ),
            (
                CanonicalRigBone::RightArm,
                sample_cycle(8, &|t| Quat::from_rotation_x(-0.46 * (t * TAU).sin())),
            ),
        ]),
        pelvis_vertical_offsets: vec![0.0, 0.035, 0.0, -0.025, 0.0, 0.035, 0.0, -0.025],
    };

    let run_clip = SparseActionClip {
        name: "Run".into(),
        duration_s: 0.64,
        looping: true,
        authored_speed_mps: 4.1,
        coord_frame: CoordFrame::ForeplayYUpPlusXLeft,
        bone_rotation_deltas: BTreeMap::from([
            (
                CanonicalRigBone::Spine1,
                sample_cycle(8, &|t| q_euler(0.22 * (t * TAU).sin(), 0.28, 0.0)),
            ),
            (
                CanonicalRigBone::LeftUpLeg,
                sample_cycle(8, &|t| Quat::from_rotation_x(-0.92 * (t * TAU).sin())),
            ),
            (
                CanonicalRigBone::RightUpLeg,
                sample_cycle(8, &|t| Quat::from_rotation_x(0.92 * (t * TAU).sin())),
            ),
            (
                CanonicalRigBone::LeftArm,
                sample_cycle(8, &|t| q_euler(0.0, 0.78 * (t * TAU).sin(), 0.14)),
            ),
            (
                CanonicalRigBone::RightArm,
                sample_cycle(8, &|t| q_euler(0.0, -0.78 * (t * TAU).sin(), -0.14)),
            ),
        ]),
        pelvis_vertical_offsets: vec![-0.02, 0.06, -0.01, -0.04, -0.02, 0.06, -0.01, -0.04],
    };

    let attack_clip = SparseActionClip {
        name: "Attack".into(),
        duration_s: 0.52,
        looping: false,
        authored_speed_mps: 0.0,
        coord_frame: CoordFrame::ForeplayYUpPlusXLeft,
        bone_rotation_deltas: BTreeMap::from([
            (
                CanonicalRigBone::Spine1,
                vec![
                    q_euler(-0.45, 0.10, 0.0),
                    q_euler(0.15, 0.26, 0.0),
                    q_euler(0.68, 0.34, 0.0),
                    q_euler(0.32, 0.18, 0.0),
                ],
            ),
            (
                CanonicalRigBone::RightArm,
                vec![
                    q_euler(-0.60, -1.35, -0.35),
                    q_euler(0.25, -1.55, -0.15),
                    q_euler(1.05, -0.95, 0.10),
                    q_euler(0.35, -0.45, -0.10),
                ],
            ),
            (
                CanonicalRigBone::RightForeArm,
                vec![
                    Quat::from_rotation_x(-0.85),
                    Quat::from_rotation_x(-0.35),
                    Quat::from_rotation_x(-0.20),
                    Quat::from_rotation_x(-0.40),
                ],
            ),
        ]),
        pelvis_vertical_offsets: vec![0.0, -0.05, -0.08, -0.02],
    };

    let defend_clip = SparseActionClip {
        name: "Defend".into(),
        duration_s: 0.80,
        looping: true,
        authored_speed_mps: 0.0,
        coord_frame: CoordFrame::ForeplayYUpPlusXLeft,
        bone_rotation_deltas: BTreeMap::from([
            (
                CanonicalRigBone::Spine1,
                vec![q_euler(-0.32, 0.22, 0.0), q_euler(-0.28, 0.26, 0.0)],
            ),
            (
                CanonicalRigBone::LeftArm,
                vec![q_euler(0.45, -1.05, 0.42), q_euler(0.42, -1.08, 0.44)],
            ),
            (
                CanonicalRigBone::RightArm,
                vec![q_euler(-0.45, -1.05, -0.42), q_euler(-0.42, -1.08, -0.44)],
            ),
            (
                CanonicalRigBone::LeftForeArm,
                vec![Quat::from_rotation_x(-1.15), Quat::from_rotation_x(-1.18)],
            ),
            (
                CanonicalRigBone::RightForeArm,
                vec![Quat::from_rotation_x(-1.15), Quat::from_rotation_x(-1.18)],
            ),
        ]),
        pelvis_vertical_offsets: vec![-0.09, -0.10],
    };

    let jump_clip = SparseActionClip {
        name: "Jump".into(),
        duration_s: 0.70,
        looping: false,
        authored_speed_mps: 0.0,
        coord_frame: CoordFrame::ForeplayYUpPlusXLeft,
        bone_rotation_deltas: BTreeMap::from([
            (
                CanonicalRigBone::Spine1,
                vec![
                    Quat::from_rotation_x(0.28),
                    Quat::from_rotation_x(-0.18),
                    Quat::from_rotation_x(-0.08),
                    Quat::from_rotation_x(0.24),
                ],
            ),
            (
                CanonicalRigBone::LeftUpLeg,
                vec![
                    Quat::from_rotation_x(-0.40),
                    Quat::from_rotation_x(-1.05),
                    Quat::from_rotation_x(-0.75),
                    Quat::from_rotation_x(-0.30),
                ],
            ),
            (
                CanonicalRigBone::RightUpLeg,
                vec![
                    Quat::from_rotation_x(-0.40),
                    Quat::from_rotation_x(-0.72),
                    Quat::from_rotation_x(-0.55),
                    Quat::from_rotation_x(-0.30),
                ],
            ),
            (
                CanonicalRigBone::LeftArm,
                vec![
                    Quat::from_rotation_x(0.45),
                    Quat::from_rotation_x(-1.42),
                    Quat::from_rotation_x(-0.95),
                    Quat::from_rotation_x(-0.20),
                ],
            ),
            (
                CanonicalRigBone::RightArm,
                vec![
                    Quat::from_rotation_x(0.45),
                    Quat::from_rotation_x(-1.42),
                    Quat::from_rotation_x(-0.95),
                    Quat::from_rotation_x(-0.20),
                ],
            ),
        ]),
        pelvis_vertical_offsets: vec![-0.14, 0.22, 0.16, -0.10],
    };

    let voltekka_clip = SparseActionClip {
        name: "VoltekkaCast".into(),
        duration_s: 1.20,
        looping: true,
        authored_speed_mps: 0.0,
        coord_frame: CoordFrame::ForeplayYUpPlusXLeft,
        bone_rotation_deltas: BTreeMap::from([
            (
                CanonicalRigBone::Spine1,
                vec![
                    q_euler(0.0, -0.34, 0.0),
                    q_euler(0.0, -0.42, 0.0),
                    q_euler(0.0, -0.38, 0.0),
                    q_euler(0.0, -0.34, 0.0),
                ],
            ),
            (
                CanonicalRigBone::LeftShoulder,
                vec![
                    Quat::from_rotation_z(0.35),
                    Quat::from_rotation_z(0.48),
                    Quat::from_rotation_z(0.44),
                    Quat::from_rotation_z(0.35),
                ],
            ),
            (
                CanonicalRigBone::RightShoulder,
                vec![
                    Quat::from_rotation_z(-0.35),
                    Quat::from_rotation_z(-0.48),
                    Quat::from_rotation_z(-0.44),
                    Quat::from_rotation_z(-0.35),
                ],
            ),
            (
                CanonicalRigBone::LeftArm,
                vec![
                    q_euler(-0.35, -0.78, 0.85),
                    q_euler(-0.45, -0.92, 1.05),
                    q_euler(-0.42, -0.88, 1.00),
                    q_euler(-0.35, -0.78, 0.85),
                ],
            ),
            (
                CanonicalRigBone::RightArm,
                vec![
                    q_euler(0.35, -0.78, -0.85),
                    q_euler(0.45, -0.92, -1.05),
                    q_euler(0.42, -0.88, -1.00),
                    q_euler(0.35, -0.78, -0.85),
                ],
            ),
        ]),
        pelvis_vertical_offsets: vec![0.05, 0.14, 0.12, 0.05],
    };

    let talk_clip = SparseActionClip {
        name: "TalkGesture".into(),
        duration_s: 2.0,
        looping: true,
        authored_speed_mps: 0.0,
        coord_frame: CoordFrame::ForeplayYUpPlusXLeft,
        bone_rotation_deltas: BTreeMap::from([
            (
                CanonicalRigBone::Head,
                sample_cycle(6, &|t| q_euler(0.24 * (t * TAU).sin(), 0.10 * (t * TAU).cos(), 0.08)),
            ),
            (
                CanonicalRigBone::RightArm,
                sample_cycle(6, &|t| q_euler(-0.20, -0.72 - 0.18 * (t * TAU).sin(), -0.24)),
            ),
            (
                CanonicalRigBone::RightForeArm,
                sample_cycle(6, &|t| Quat::from_rotation_x(-0.92 - 0.16 * (t * TAU).cos())),
            ),
            (
                CanonicalRigBone::LeftArm,
                sample_cycle(6, &|t| q_euler(0.14, -0.44 + 0.12 * (t * TAU).sin(), 0.20)),
            ),
        ]),
        pelvis_vertical_offsets: vec![0.0, 0.01, 0.005, 0.0, -0.005, 0.0],
    };

    let clips = vec![
        (AnimActionState::Idle, idle_clip),
        (AnimActionState::Walk, walk_clip),
        (AnimActionState::Run, run_clip),
        (AnimActionState::MeleeSlash, attack_clip),
        (AnimActionState::TwoHandLance, defend_clip),
        (AnimActionState::Jump, jump_clip),
        (AnimActionState::HoverFlight, voltekka_clip),
        (AnimActionState::CinematicTalk, talk_clip),
    ];

    encode_fipack_v2(pack_name, version, &clips)
}

impl InstinctPackContainerInfo {
    /// Parses and validates a `.fipack` (`FPACK01` v1 or `FPACK02` v2) container from raw bytes.
    pub fn inspect_fipack_bytes(bytes: &[u8]) -> Result<Self, SharedAnimError> {
        if bytes.len() < 12 {
            return Err(SharedAnimError::InvalidContainer(
                "container shorter than 12-byte header".into(),
            ));
        }
        let magic = bytes.get(0..7).ok_or_else(|| {
            SharedAnimError::InvalidContainer("container shorter than 12-byte header".into())
        })?;
        let version = *bytes.get(7).ok_or_else(|| {
            SharedAnimError::InvalidContainer("container shorter than 12-byte header".into())
        })?;
        let expected_version = match magic {
            b"FPACK01" => 1_u8,
            b"FPACK02" => 2_u8,
            _ => {
                return Err(SharedAnimError::InvalidContainer(format!(
                    "unrecognized .fipack magic {:?}",
                    String::from_utf8_lossy(magic)
                )));
            }
        };
        if version != expected_version {
            return Err(SharedAnimError::InvalidContainer(format!(
                "version byte {version} mismatches magic {}",
                String::from_utf8_lossy(magic)
            )));
        }

        let mut cursor = 8_usize;
        let hdr_len = read_u32_le(bytes, &mut cursor)? as usize;
        let hdr_end = cursor
            .checked_add(hdr_len)
            .ok_or_else(|| SharedAnimError::InvalidContainer("header length overflow".into()))?;
        let hdr_slice = bytes.get(cursor..hdr_end).ok_or_else(|| {
            SharedAnimError::InvalidContainer(format!(
                "truncated JSON header: need {hdr_end} bytes, have {}",
                bytes.len()
            ))
        })?;

        let header_manifest = InstinctPackManifest::from_json_bytes(hdr_slice)?;
        cursor = hdr_end;
        let mut sections = Vec::new();

        if version == 1 {
            let payload_len = read_u32_le(bytes, &mut cursor).map_err(|_| {
                SharedAnimError::InvalidContainer("missing v1 payload length".into())
            })? as usize;
            let payload_end = cursor.checked_add(payload_len).ok_or_else(|| {
                SharedAnimError::InvalidContainer("v1 payload length overflow".into())
            })?;
            let payload_slice = bytes.get(cursor..payload_end).ok_or_else(|| {
                SharedAnimError::InvalidContainer("truncated v1 payload".into())
            })?;
            let magic_len = payload_slice.len().min(8);
            let sec_magic =
                String::from_utf8_lossy(payload_slice.get(..magic_len).unwrap_or_default())
                    .into_owned();
            sections.push(InstinctContainerSection {
                tag: 1,
                magic: sec_magic,
                byte_len: payload_len,
            });
            cursor = payload_end;
        } else {
            let section_count = read_u32_le(bytes, &mut cursor).map_err(|_| {
                SharedAnimError::InvalidContainer("missing v2 section count".into())
            })? as usize;
            if section_count > 64 {
                return Err(SharedAnimError::InvalidContainer(format!(
                    "implausible v2 section count {section_count}"
                )));
            }
            for idx in 0..section_count {
                let tag = *bytes.get(cursor).ok_or_else(|| {
                    SharedAnimError::InvalidContainer(format!("truncated v2 section header {idx}"))
                })?;
                cursor = cursor.checked_add(1).ok_or_else(|| {
                    SharedAnimError::InvalidContainer(format!("v2 section {idx} cursor overflow"))
                })?;
                let sec_len = read_u32_le(bytes, &mut cursor).map_err(|_| {
                    SharedAnimError::InvalidContainer(format!("truncated v2 section header {idx}"))
                })? as usize;
                let sec_end = cursor.checked_add(sec_len).ok_or_else(|| {
                    SharedAnimError::InvalidContainer(format!("v2 section {idx} length overflow"))
                })?;
                let sec_slice = bytes.get(cursor..sec_end).ok_or_else(|| {
                    SharedAnimError::InvalidContainer(format!("truncated v2 section {idx} body"))
                })?;
                let magic_len = sec_slice.len().min(8);
                let sec_magic =
                    String::from_utf8_lossy(sec_slice.get(..magic_len).unwrap_or_default())
                        .into_owned();
                sections.push(InstinctContainerSection {
                    tag,
                    magic: sec_magic,
                    byte_len: sec_len,
                });
                cursor = sec_end;
            }
        }

        Ok(Self {
            format_magic: String::from_utf8_lossy(magic).into_owned(),
            format_version: version,
            header_manifest,
            sections,
            trailer_bytes: bytes.len().saturating_sub(cursor),
        })
    }

    /// Reads and inspects a `.fipack` container file from disk.
    pub fn inspect_fipack_path(path: impl AsRef<Path>) -> Result<Self, SharedAnimError> {
        let bytes = std::fs::read(path)?;
        Self::inspect_fipack_bytes(&bytes)
    }
}

/// One row from an Instinct pack's `moves.tsv` metadata catalog.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct InstinctMoveEntry {
    pub folder: String,
    pub move_name: String,
    pub right: String,
    pub seconds: f32,
    pub beat_s: Option<f32>,
    pub speed_m_s: f32,
    pub rise_m_s: f32,
    pub lean_deg: f32,
    pub left_planted: f32,
    pub right_planted: f32,
    pub strained_joint: String,
    pub fit_off_cm: f32,
}

impl InstinctMoveEntry {
    /// Infers a coarse [`AnimActionState`] hint from move name and speed kinematics.
    #[must_use]
    pub fn inferred_action_state(&self) -> AnimActionState {
        let lower = self.move_name.to_ascii_lowercase();
        if lower.contains("swim")
            || lower.contains("crawl")
            || lower.contains("breast")
            || lower.contains("sidestroke")
            || lower.contains("float")
        {
            AnimActionState::Swim
        } else if lower.contains("dive") {
            AnimActionState::Dive
        } else if lower.contains("dance") || lower.contains("groove") {
            AnimActionState::DanceGroove
        } else if lower.contains("slash") || lower.contains("attack") || lower.contains("punch") {
            AnimActionState::MeleeSlash
        } else if lower.contains("jump") || self.rise_m_s > 2.0 {
            AnimActionState::Jump
        } else if self.speed_m_s > 5.0 {
            AnimActionState::Sprint
        } else if self.speed_m_s > 2.6 {
            AnimActionState::Run
        } else if self.speed_m_s > 0.45 {
            AnimActionState::Walk
        } else {
            AnimActionState::Idle
        }
    }
}

/// Parsed `moves.tsv` catalog from an Instinct pack directory.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct InstinctMoveCatalog {
    pub entries: Vec<InstinctMoveEntry>,
}

impl InstinctMoveCatalog {
    /// Parses an Instinct `moves.tsv` file string.
    pub fn from_tsv_str(tsv: &str) -> Result<Self, SharedAnimError> {
        let mut lines = tsv.lines().enumerate();
        let Some((_, header)) = lines.next() else {
            return Err(SharedAnimError::InvalidTsv {
                line: 1,
                message: "empty moves.tsv".into(),
            });
        };
        if !header.starts_with("folder\tmove\t") {
            return Err(SharedAnimError::InvalidTsv {
                line: 1,
                message: "unexpected moves.tsv header".into(),
            });
        }

        let mut entries = Vec::new();
        for (idx, line) in lines {
            if line.trim().is_empty() {
                continue;
            }
            let cols: Vec<&str> = line.split('\t').collect();
            if cols.len() < 22 {
                return Err(SharedAnimError::InvalidTsv {
                    line: idx + 1,
                    message: format!("expected 22 TSV columns, got {}", cols.len()),
                });
            }
            let parse_f = |col: usize| -> Result<f32, SharedAnimError> {
                cols[col]
                    .trim()
                    .parse::<f32>()
                    .map_err(|_| SharedAnimError::InvalidTsv {
                        line: idx + 1,
                        message: format!("invalid float in column {col}: {:?}", cols[col]),
                    })
            };
            let beat_s = if cols[4].trim().is_empty() {
                None
            } else {
                Some(parse_f(4)?)
            };
            entries.push(InstinctMoveEntry {
                folder: cols[0].to_string(),
                move_name: cols[1].to_string(),
                right: cols[2].to_string(),
                seconds: parse_f(3)?,
                beat_s,
                speed_m_s: parse_f(5)?,
                rise_m_s: parse_f(6)?,
                lean_deg: parse_f(10)?,
                left_planted: parse_f(16)?,
                right_planted: parse_f(17)?,
                strained_joint: cols[19].to_string(),
                fit_off_cm: parse_f(21)?,
            });
        }

        Ok(Self { entries })
    }

    /// Loads `moves.tsv` from disk.
    pub fn from_tsv_path(path: impl AsRef<Path>) -> Result<Self, SharedAnimError> {
        let text = std::fs::read_to_string(path)?;
        Self::from_tsv_str(&text)
    }
}

// ============================================================================
// 9. Minimal Strict RFC-8259 JSON Parser (Zero External Crates in foreplay-core)
// ============================================================================

#[derive(Clone, Debug, PartialEq)]
enum JsonValue {
    Null,
    Bool(bool),
    Number(f64),
    String(String),
    Array(Vec<JsonValue>),
    Object(BTreeMap<String, JsonValue>),
}

impl JsonValue {
    fn as_object(&self) -> Option<&BTreeMap<String, JsonValue>> {
        if let Self::Object(m) = self {
            Some(m)
        } else {
            None
        }
    }
    fn as_array(&self) -> Option<&[JsonValue]> {
        if let Self::Array(a) = self {
            Some(a)
        } else {
            None
        }
    }
    fn as_str(&self) -> Option<&str> {
        if let Self::String(s) = self {
            Some(s)
        } else {
            None
        }
    }
    fn as_bool(&self) -> Option<bool> {
        if let Self::Bool(b) = self {
            Some(*b)
        } else {
            None
        }
    }
    fn as_f64(&self) -> Option<f64> {
        if let Self::Number(n) = self {
            Some(*n)
        } else {
            None
        }
    }
}

fn get_required_str<'a>(
    obj: &'a BTreeMap<String, JsonValue>,
    key: &'static str,
) -> Result<&'a str, SharedAnimError> {
    obj.get(key)
        .and_then(JsonValue::as_str)
        .ok_or(SharedAnimError::MissingField(key))
}

fn get_optional_str<'a>(obj: &'a BTreeMap<String, JsonValue>, key: &str) -> Option<&'a str> {
    obj.get(key).and_then(JsonValue::as_str)
}

fn get_optional_bool(obj: &BTreeMap<String, JsonValue>, key: &str) -> Option<bool> {
    obj.get(key).and_then(JsonValue::as_bool)
}

fn get_optional_usize(obj: &BTreeMap<String, JsonValue>, key: &str) -> Option<usize> {
    let v = obj.get(key)?.as_f64()?;
    if v.is_finite() && v >= 0.0 {
        Some(v.round() as usize)
    } else {
        None
    }
}

fn get_optional_f32(obj: &BTreeMap<String, JsonValue>, key: &str) -> Option<f32> {
    let v = obj.get(key)?.as_f64()?;
    v.is_finite().then_some(v as f32)
}

fn get_string_array(obj: &BTreeMap<String, JsonValue>, key: &str) -> Vec<String> {
    obj.get(key)
        .and_then(JsonValue::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(JsonValue::as_str)
                .map(str::to_string)
                .collect()
        })
        .unwrap_or_default()
}

struct JsonParser<'a> {
    src: &'a [u8],
    pos: usize,
}

fn parse_json(input: &str) -> Result<JsonValue, SharedAnimError> {
    let mut parser = JsonParser {
        src: input.as_bytes(),
        pos: 0,
    };
    parser.skip_ws();
    let val = parser.parse_value(0)?;
    parser.skip_ws();
    if parser.pos != parser.src.len() {
        return Err(SharedAnimError::InvalidJson {
            offset: parser.pos,
            message: "trailing bytes after JSON document".into(),
        });
    }
    Ok(val)
}

impl<'a> JsonParser<'a> {
    fn err(&self, msg: impl Into<String>) -> SharedAnimError {
        SharedAnimError::InvalidJson {
            offset: self.pos,
            message: msg.into(),
        }
    }

    fn peek(&self) -> Option<u8> {
        self.src.get(self.pos).copied()
    }

    fn skip_ws(&mut self) {
        while let Some(b) = self.peek() {
            if matches!(b, b' ' | b'\t' | b'\r' | b'\n') {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    fn parse_value(&mut self, depth: usize) -> Result<JsonValue, SharedAnimError> {
        if depth > 64 {
            return Err(self.err("JSON nesting depth exceeded"));
        }
        self.skip_ws();
        match self.peek() {
            Some(b'{') => self.parse_object(depth + 1),
            Some(b'[') => self.parse_array(depth + 1),
            Some(b'"') => self.parse_string().map(JsonValue::String),
            Some(b't') => self.expect_literal(b"true", JsonValue::Bool(true)),
            Some(b'f') => self.expect_literal(b"false", JsonValue::Bool(false)),
            Some(b'n') => self.expect_literal(b"null", JsonValue::Null),
            Some(b'-' | b'0'..=b'9') => self.parse_number(),
            Some(other) => Err(self.err(format!("unexpected byte 0x{other:02x}"))),
            None => Err(self.err("unexpected end of JSON")),
        }
    }

    fn expect_literal(&mut self, lit: &[u8], val: JsonValue) -> Result<JsonValue, SharedAnimError> {
        if self.src.get(self.pos..self.pos + lit.len()) == Some(lit) {
            self.pos += lit.len();
            Ok(val)
        } else {
            Err(self.err(format!("expected {}", String::from_utf8_lossy(lit))))
        }
    }

    fn parse_object(&mut self, depth: usize) -> Result<JsonValue, SharedAnimError> {
        self.pos += 1; // '{'
        self.skip_ws();
        let mut map = BTreeMap::new();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(JsonValue::Object(map));
        }
        loop {
            self.skip_ws();
            if self.peek() != Some(b'"') {
                return Err(self.err("expected object string key"));
            }
            let key = self.parse_string()?;
            self.skip_ws();
            if self.peek() != Some(b':') {
                return Err(self.err("expected ':' after object key"));
            }
            self.pos += 1;
            let val = self.parse_value(depth)?;
            map.insert(key, val);
            self.skip_ws();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                }
                Some(b'}') => {
                    self.pos += 1;
                    break;
                }
                _ => return Err(self.err("expected ',' or '}' in object")),
            }
        }
        Ok(JsonValue::Object(map))
    }

    fn parse_array(&mut self, depth: usize) -> Result<JsonValue, SharedAnimError> {
        self.pos += 1; // '['
        self.skip_ws();
        let mut out = Vec::new();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(JsonValue::Array(out));
        }
        loop {
            let val = self.parse_value(depth)?;
            out.push(val);
            self.skip_ws();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                }
                Some(b']') => {
                    self.pos += 1;
                    break;
                }
                _ => return Err(self.err("expected ',' or ']' in array")),
            }
        }
        Ok(JsonValue::Array(out))
    }

    fn parse_string(&mut self) -> Result<String, SharedAnimError> {
        self.pos += 1; // '"'
        let mut out = String::new();
        while let Some(b) = self.peek() {
            match b {
                b'"' => {
                    self.pos += 1;
                    return Ok(out);
                }
                b'\\' => {
                    self.pos += 1;
                    let esc = self.peek().ok_or_else(|| self.err("unterminated escape"))?;
                    self.pos += 1;
                    match esc {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\u{0008}'),
                        b'f' => out.push('\u{000C}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let hex = self
                                .src
                                .get(self.pos..self.pos + 4)
                                .ok_or_else(|| self.err("truncated \\uXXXX escape"))?;
                            let hex_str = std::str::from_utf8(hex)?;
                            let code = u16::from_str_radix(hex_str, 16)
                                .map_err(|_| self.err("invalid \\uXXXX hex"))?;
                            self.pos += 4;
                            let ch = char::from_u32(u32::from(code))
                                .ok_or_else(|| self.err("unsupported surrogate code point"))?;
                            out.push(ch);
                        }
                        _ => return Err(self.err("invalid escape sequence")),
                    }
                }
                b if b < 0x20 => {
                    return Err(self.err("unescaped control character in string"));
                }
                _ => {
                    let rest = std::str::from_utf8(&self.src[self.pos..])?;
                    let ch = rest.chars().next().ok_or_else(|| self.err("invalid UTF-8"))?;
                    out.push(ch);
                    self.pos += ch.len_utf8();
                }
            }
        }
        Err(self.err("unterminated string literal"))
    }

    fn parse_number(&mut self) -> Result<JsonValue, SharedAnimError> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        while matches!(
            self.peek(),
            Some(b'0'..=b'9' | b'.' | b'e' | b'E' | b'+' | b'-')
        ) {
            self.pos += 1;
        }
        let s = std::str::from_utf8(&self.src[start..self.pos])?;
        let val = s
            .parse::<f64>()
            .map_err(|_| SharedAnimError::InvalidJson {
                offset: start,
                message: format!("invalid number '{s}'"),
            })?;
        Ok(JsonValue::Number(val))
    }
}

// ============================================================================
// 10. Comprehensive Verification Suite
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canonical_bone_aliases_resolve_all_24_joints_across_mixamo_meshy_genny_and_sasquatch() {
        let mixamo_24 = [
            ("mixamorig:Root", CanonicalRigBone::Root),
            ("mixamorig:Hips", CanonicalRigBone::Hips),
            ("mixamorig:Spine", CanonicalRigBone::Spine),
            ("mixamorig:Spine1", CanonicalRigBone::Spine1),
            ("mixamorig:Spine2", CanonicalRigBone::Spine2),
            ("mixamorig:Neck", CanonicalRigBone::Neck),
            ("mixamorig:Head", CanonicalRigBone::Head),
            ("mixamorig:HeadTop_End", CanonicalRigBone::HeadTopEnd),
            ("mixamorig:LeftShoulder", CanonicalRigBone::LeftShoulder),
            ("mixamorig:LeftArm", CanonicalRigBone::LeftArm),
            ("mixamorig:LeftForeArm", CanonicalRigBone::LeftForeArm),
            ("mixamorig:LeftHand", CanonicalRigBone::LeftHand),
            ("mixamorig:RightShoulder", CanonicalRigBone::RightShoulder),
            ("mixamorig:RightArm", CanonicalRigBone::RightArm),
            ("mixamorig:RightForeArm", CanonicalRigBone::RightForeArm),
            ("mixamorig:RightHand", CanonicalRigBone::RightHand),
            ("mixamorig:LeftUpLeg", CanonicalRigBone::LeftUpLeg),
            ("mixamorig:LeftLeg", CanonicalRigBone::LeftLeg),
            ("mixamorig:LeftFoot", CanonicalRigBone::LeftFoot),
            ("mixamorig:LeftToeBase", CanonicalRigBone::LeftToeBase),
            ("mixamorig:RightUpLeg", CanonicalRigBone::RightUpLeg),
            ("mixamorig:RightLeg", CanonicalRigBone::RightLeg),
            ("mixamorig:RightFoot", CanonicalRigBone::RightFoot),
            ("mixamorig:RightToeBase", CanonicalRigBone::RightToeBase),
        ];
        assert_eq!(mixamo_24.len(), 24);
        for (alias, expected) in mixamo_24 {
            assert_eq!(
                CanonicalRigBone::from_alias(alias),
                Some(expected),
                "Mixamo alias '{alias}' failed"
            );
            // Case-insensitivity check.
            assert_eq!(
                CanonicalRigBone::from_alias(&alias.to_ascii_uppercase()),
                Some(expected),
                "Uppercase Mixamo alias '{alias}' failed"
            );
        }

        // Genny / Persona / UE5 Mannequin dialect across all 24 core joints + Jaw & weapon sockets.
        let genny_24 = [
            ("root", CanonicalRigBone::Root),
            ("pelvis", CanonicalRigBone::Hips),
            ("spine_01", CanonicalRigBone::Spine),
            ("spine_02", CanonicalRigBone::Spine1),
            ("spine_04", CanonicalRigBone::Spine2),
            ("neck_01", CanonicalRigBone::Neck),
            ("head", CanonicalRigBone::Head),
            ("head_top", CanonicalRigBone::HeadTopEnd),
            ("clavicle_l", CanonicalRigBone::LeftShoulder),
            ("upperarm_l", CanonicalRigBone::LeftArm),
            ("lowerarm_l", CanonicalRigBone::LeftForeArm),
            ("hand_l", CanonicalRigBone::LeftHand),
            ("clavicle_r", CanonicalRigBone::RightShoulder),
            ("upperarm_r", CanonicalRigBone::RightArm),
            ("lowerarm_r", CanonicalRigBone::RightForeArm),
            ("hand_r", CanonicalRigBone::RightHand),
            ("thigh_l", CanonicalRigBone::LeftUpLeg),
            ("calf_l", CanonicalRigBone::LeftLeg),
            ("foot_l", CanonicalRigBone::LeftFoot),
            ("ball_l", CanonicalRigBone::LeftToeBase),
            ("thigh_r", CanonicalRigBone::RightUpLeg),
            ("calf_r", CanonicalRigBone::RightLeg),
            ("foot_r", CanonicalRigBone::RightFoot),
            ("ball_r", CanonicalRigBone::RightToeBase),
        ];
        for (alias, expected) in genny_24 {
            assert_eq!(
                CanonicalRigBone::from_alias(alias),
                Some(expected),
                "Genny/UE5 alias '{alias}' failed"
            );
        }
        assert_eq!(
            CanonicalRigBone::from_alias("Jaw_ref.x"),
            Some(CanonicalRigBone::Jaw)
        );
        assert_eq!(
            CanonicalRigBone::from_alias("weapon_r"),
            Some(CanonicalRigBone::RightWeaponSocket)
        );

        // Sasquatch non-humanoid preset must resolve 100% of core 24 + Jaw + TailBase.
        let sasq = RigSkeletonMap::sasquatch_preset();
        assert_eq!(sasq.unmapped_core_bones(), Vec::<CanonicalRigBone>::new());
        assert!((sasq.core_coverage_ratio() - 1.0).abs() < 1e-6);
        assert!(sasq.joint_index(CanonicalRigBone::Jaw).is_some());
        assert!(sasq.joint_index(CanonicalRigBone::TailBase).is_some());

        // Helper/twist/finger bones from real Instinct aux_channels MUST NOT hijack primary joints.
        for aux_helper in [
            "calf_twist_01_l",
            "upperarm_twist_02_r",
            "Manny_Mgear_Rig:thigh_twist_01_l",
            "index_01_l",
            "c_thumb1.r",
            "hand_ik_l",
        ] {
            assert_eq!(
                CanonicalRigBone::from_alias(aux_helper),
                None,
                "helper bone '{aux_helper}' must not map to a primary joint"
            );
        }
    }

    #[test]
    fn contralateral_arm_swing_moves_right_arm_forward_when_left_leg_strides_forward() {
        let rig = RigSkeletonMap::canonical_humanoid(CoordFrame::ForeplayYUpPlusXLeft);
        let mut rt = SharedAnimRuntime::new(rig.clone());

        // Advance until stride_phase is near 0.25 (sin(TAU * phase) ≈ +1.0 => left leg forward).
        let input = SharedAnimInput {
            action: AnimActionState::Walk,
            speed_mps: 1.45,
            ..Default::default()
        };
        let mut best_out = rt.step(&input, 1.0 / 60.0);
        for _ in 0..120 {
            let out = rt.step(&input, 1.0 / 60.0);
            if (out.stride_phase - 0.25).abs() < (best_out.stride_phase - 0.25).abs() {
                best_out = out;
            }
        }
        assert!(
            (best_out.stride_phase - 0.25).abs() < 0.04,
            "expected phase near 0.25, got {}",
            best_out.stride_phase
        );

        let lf = rig.joint_index(CanonicalRigBone::LeftFoot).unwrap();
        let rf = rig.joint_index(CanonicalRigBone::RightFoot).unwrap();
        let lh = rig.joint_index(CanonicalRigBone::LeftHand).unwrap();
        let rh = rig.joint_index(CanonicalRigBone::RightHand).unwrap();

        let cs = &best_out.canonical_component_space;
        let leg_z_diff = cs[lf].translation.z - cs[rf].translation.z;
        let hand_z_diff = cs[rh].translation.z - cs[lh].translation.z;

        // Left foot is strictly ahead of right foot (+Z), AND right hand is strictly ahead of left hand (+Z)!
        assert!(
            leg_z_diff > 0.12,
            "left foot must lead right foot at phase=0.25, got diff={leg_z_diff:.4}"
        );
        assert!(
            hand_z_diff > 0.08,
            "right hand must lead left hand (contralateral!) when left foot leads, got diff={hand_z_diff:.4}"
        );
        // Same-side foot and hand MUST move with opposite Z signs relative to hips!
        let hips_z = cs[rig.joint_index(CanonicalRigBone::Hips).unwrap()]
            .translation
            .z;
        let left_foot_rel = cs[lf].translation.z - hips_z;
        let left_hand_rel = cs[lh].translation.z - hips_z;
        let right_hand_rel = cs[rh].translation.z - hips_z;
        assert!(
            left_foot_rel * left_hand_rel < 0.0,
            "ipsilateral defect: left foot ({left_foot_rel:.4}) and left hand ({left_hand_rel:.4}) had same sign!"
        );
        assert!(
            left_foot_rel * right_hand_rel > 0.0,
            "contralateral invariant failed: left foot ({left_foot_rel:.4}) and right hand ({right_hand_rel:.4})"
        );
    }

    #[test]
    fn idle_fixes_tpose_hands_and_pelvis_kink_on_tpose_meshy_rig() {
        let rig = RigSkeletonMap::meshy_tpose_24(CoordFrame::PersonaMeshyYUpMinusXLeft);
        // Confirm the input rig truly starts in T-pose (~90 deg arm abduction).
        assert!(rig.rest_left_arm_abduction_rad > 1.35);
        assert!(rig.rest_right_arm_abduction_rad > 1.35);

        let mut rt = SharedAnimRuntime::new(rig.clone());
        let out = rt.step(&SharedAnimInput::default(), 1.0 / 60.0);

        let cs = &out.canonical_component_space;
        let l_arm = rig.joint_index(CanonicalRigBone::LeftArm).unwrap();
        let l_fore = rig.joint_index(CanonicalRigBone::LeftForeArm).unwrap();
        let l_hand = rig.joint_index(CanonicalRigBone::LeftHand).unwrap();
        let r_hand = rig.joint_index(CanonicalRigBone::RightHand).unwrap();
        let hips = rig.joint_index(CanonicalRigBone::Hips).unwrap();

        // Hands must hang well below shoulders (NOT horizontal T-pose!) and tuck well inside Rainline's broken 0.529 m bound.
        assert!(
            cs[l_hand].translation.y < cs[l_arm].translation.y - 0.35,
            "left hand still stuck near shoulder height: hand_y={:.3}, shoulder_y={:.3}",
            cs[l_hand].translation.y,
            cs[l_arm].translation.y
        );
        assert!(
            cs[l_hand].translation.x.abs() < 0.36 && cs[r_hand].translation.x.abs() < 0.36,
            "standing lateral hand bound must stay tightly relaxed (<0.36 m), got L={:.3}, R={:.3}",
            cs[l_hand].translation.x,
            cs[r_hand].translation.x
        );

        // Forearm points downward/forward rather than laterally outward along +X.
        let forearm_dir = (cs[l_hand].translation - cs[l_fore].translation).normalize();
        assert!(
            forearm_dir.y < -0.75,
            "forearm should hang downward in idle, got dir={forearm_dir:?}"
        );

        // Pelvis stays level in Idle (no pelvis/spine kink!).
        let pelvis_angle = out.canonical_local_pose.joints[hips]
            .rotation
            .angle_between(Quat::IDENTITY);
        assert!(
            pelvis_angle < 0.02,
            "idle pelvis must remain level without kink, got angle={pelvis_angle:.4} rad"
        );
    }

    #[test]
    fn crossfade_is_deterministic_and_smooth_across_all_action_state_transitions() {
        let rig = RigSkeletonMap::canonical_humanoid(CoordFrame::ForeplayYUpPlusXLeft);
        let mut rt_a = SharedAnimRuntime::new(rig.clone());
        let mut rt_b = SharedAnimRuntime::new(rig);

        let dt = 1.0 / 60.0;
        let mut prev_pose: Option<HumanoidPoseTrs> = None;

        for &state in &AnimActionState::ALL {
            let input = SharedAnimInput {
                action: state,
                speed_mps: state.nominal_speed_mps(),
                vertical_mps: if state == AnimActionState::Jump { 3.5 } else { 0.0 },
                lateral_bank: if state == AnimActionState::HoverFlight {
                    0.6
                } else {
                    0.0
                },
                dialogue_speech_energy: if state == AnimActionState::CinematicTalk {
                    0.7
                } else {
                    0.0
                },
                ..Default::default()
            };

            for step_idx in 0..18 {
                let out_a = rt_a.step(&input, dt);
                let out_b = rt_b.step(&input, dt);

                // Bit-exact determinism across two independent runtimes.
                assert_eq!(out_a.local_pose, out_b.local_pose);
                assert_eq!(out_a.stride_phase.to_bits(), out_b.stride_phase.to_bits());
                assert_eq!(out_a.facial_weights, out_b.facial_weights);

                // Finite outputs & normalized quaternions.
                for j in &out_a.local_pose.joints {
                    assert!(j.translation.is_finite());
                    assert!(j.rotation.is_finite());
                    assert!((j.rotation.length() - 1.0).abs() < 1e-4);
                }

                // On the very first tick of a state switch (step_idx == 0), inertialization
                // must prevent violent pose pops!
                if let Some(prev) = &prev_pose
                    && step_idx == 0
                {
                    let max_joint_jump_rad = prev
                        .joints
                        .iter()
                        .zip(out_a.canonical_local_pose.joints.iter())
                        .map(|(a, b)| a.rotation.angle_between(b.rotation))
                        .fold(0.0_f32, f32::max);
                    // Exclude automatic instant IK snap states on the raw boundary check by capping loosely for IK states, tightly for non-IK.
                    let limit = if matches!(
                        state,
                        AnimActionState::PlayInstrument | AnimActionState::TwoHandLance
                    ) {
                        2.5
                    } else {
                        0.45
                    };
                    assert!(
                        max_joint_jump_rad < limit,
                        "pose pop detected transitioning to {state:?}: max_jump={max_joint_jump_rad:.3} rad"
                    );
                }

                prev_pose = Some(out_a.canonical_local_pose);
            }
        }
    }

    #[test]
    fn two_hand_ik_converges_to_weapon_and_instrument_targets_within_tolerance() {
        let rig = RigSkeletonMap::canonical_humanoid(CoordFrame::ForeplayYUpPlusXLeft);
        let mut rt = SharedAnimRuntime::new(rig.clone());

        let l_arm = rig.joint_index(CanonicalRigBone::LeftArm).unwrap();
        let l_fore = rig.joint_index(CanonicalRigBone::LeftForeArm).unwrap();
        let l_hand = rig.joint_index(CanonicalRigBone::LeftHand).unwrap();
        let r_arm = rig.joint_index(CanonicalRigBone::RightArm).unwrap();
        let r_fore = rig.joint_index(CanonicalRigBone::RightForeArm).unwrap();
        let r_hand = rig.joint_index(CanonicalRigBone::RightHand).unwrap();

        let rest_cs = rig
            .canonical_rest_pose
            .evaluate_component_space(&rig.parents);
        let l_len_upper = rest_cs[l_arm].translation.distance(rest_cs[l_fore].translation);
        let l_len_fore = rest_cs[l_fore].translation.distance(rest_cs[l_hand].translation);

        for kind in [
            InstrumentKind::Keytar,
            InstrumentKind::Guitar,
            InstrumentKind::Drums,
            InstrumentKind::DualBlades,
            InstrumentKind::TwoHandLance,
        ] {
            let constraint = TwoHandIkConstraint::for_instrument(kind, rig.pelvis_height_m, 0.25);
            let input = SharedAnimInput {
                action: AnimActionState::PlayInstrument,
                instrument: kind,
                two_hand_ik: Some(constraint),
                ..Default::default()
            };
            let out = rt.step(&input, 1.0 / 60.0);
            let cs = &out.canonical_component_space;

            let left_target = constraint.left_hand.unwrap().position;
            let right_target = constraint.right_hand.unwrap().position;
            let l_err = cs[l_hand].translation.distance(left_target);
            let r_err = cs[r_hand].translation.distance(right_target);

            assert!(
                l_err < 2e-3,
                "{kind:?}: left hand IK missed target by {l_err:.5} m"
            );
            assert!(
                r_err < 2e-3,
                "{kind:?}: right hand IK missed target by {r_err:.5} m"
            );

            // Bone segment lengths must remain strictly preserved!
            let solved_upper = cs[l_arm].translation.distance(cs[l_fore].translation);
            let solved_fore = cs[l_fore].translation.distance(cs[l_hand].translation);
            assert!((solved_upper - l_len_upper).abs() < 1e-4);
            assert!((solved_fore - l_len_fore).abs() < 1e-4);

            // Sanity: right shoulder also keeps finite non-collapsed length.
            assert!(cs[r_arm].translation.distance(cs[r_fore].translation) > 0.20);
        }
    }

    #[test]
    fn coord_frame_handedness_conversion_satisfies_exact_similarity_identity() {
        let frames = [
            CoordFrame::ForeplayYUpPlusXLeft,
            CoordFrame::GennyYUpPlusXLeft,
            CoordFrame::PersonaMeshyYUpMinusXLeft,
            CoordFrame::Fpm1ZUpPlusXLeft,
        ];
        let q = Quat::from_euler(bevy_math::EulerRot::YXZ, 0.63, -0.41, 0.29);
        let v = Vec3::new(0.35, -0.72, 0.58);

        for &src in &frames {
            for &dst in &frames {
                let q_dst = src.convert_quat(dst, q);
                let lhs = q_dst * src.convert_point(dst, v);
                let rhs = src.convert_point(dst, q * v);
                assert!(
                    lhs.distance(rhs) < 1e-5,
                    "similarity failed {src:?} -> {dst:?}: lhs={lhs:?}, rhs={rhs:?}"
                );
                // Round-trip back to src must recover original point and rotation.
                let v_rt = dst.convert_point(src, src.convert_point(dst, v));
                assert!(v_rt.distance(v) < 1e-5);
                let q_rt = dst.convert_quat(src, q_dst);
                assert!(q_rt.angle_between(q) < 1e-5);
            }
        }
        assert!(CoordFrame::GennyYUpPlusXLeft.is_mirrored_relative_to(
            CoordFrame::PersonaMeshyYUpMinusXLeft
        ));
    }

    #[test]
    fn sparse_two_clip_meshy_bank_and_arkit52_dialogue_work_end_to_end() {
        let rig = RigSkeletonMap::meshy_tpose_24(CoordFrame::PersonaMeshyYUpMinusXLeft);
        let mut bank = SharedClipBank::empty();
        bank.insert(
            AnimActionState::Walk,
            SparseActionClip {
                name: "Walking".into(),
                duration_s: 1.0,
                looping: true,
                authored_speed_mps: 1.5,
                coord_frame: CoordFrame::PersonaMeshyYUpMinusXLeft,
                bone_rotation_deltas: BTreeMap::from([(
                    CanonicalRigBone::Spine1,
                    vec![Quat::from_rotation_x(0.05), Quat::from_rotation_x(0.08)],
                )]),
                pelvis_vertical_offsets: vec![0.0, 0.02, 0.0, 0.02],
            },
        );
        bank.insert(
            AnimActionState::Run,
            SparseActionClip {
                name: "Running".into(),
                duration_s: 0.65,
                looping: true,
                authored_speed_mps: 3.8,
                coord_frame: CoordFrame::PersonaMeshyYUpMinusXLeft,
                bone_rotation_deltas: BTreeMap::from([(
                    CanonicalRigBone::Spine1,
                    vec![Quat::from_rotation_x(0.14), Quat::from_rotation_x(0.18)],
                )]),
                pelvis_vertical_offsets: vec![-0.02, 0.04],
            },
        );
        assert!(bank.is_sparse_locomotion_only());

        let mut rt = SharedAnimRuntime::new(rig).with_clip_bank(bank);
        let sprint_out = rt.step(
            &SharedAnimInput {
                action: AnimActionState::Sprint,
                speed_mps: 6.2,
                ..Default::default()
            },
            1.0 / 60.0,
        );
        assert_eq!(sprint_out.action, AnimActionState::Sprint);

        let talk_out = rt.step(
            &SharedAnimInput {
                action: AnimActionState::CinematicTalk,
                dialogue_speech_energy: 0.85,
                dialogue_smile: 0.4,
                ..Default::default()
            },
            0.05,
        );
        let weights = talk_out
            .facial_weights
            .expect("CinematicTalk must emit ARKit-52 facial weights");
        assert_eq!(weights.len(), 52);
        assert!(weights[FacsControl::JawOpen.index()] > 0.15);
        assert!(weights[FacsControl::MouthSmileLeft.index()] > 0.20);
        assert!(weights.iter().all(|&w| w.is_finite() && (0.0..=1.0).contains(&w)));
    }

    #[test]
    fn instinct_manifest_embedded_v1_v2_and_fipack_container_and_tsv_parse_cleanly() {
        const FIXTURE_V2_MANIFEST: &str = r#"{
          "name": "Fixture Aux Pack",
          "slug": "fixture-aux-pack",
          "author": "Foreplay",
          "version": "1.0.0",
          "description": "Embedded v2 humanoid+aux manifest fixture",
          "created_utc": "2026-12-23T23:40:31Z",
          "license": "MPL-2.0",
          "shareable": true,
          "has_private_sources": false,
          "pack_file": "fixture-aux-pack.fipack",
          "instinct_file": "instinct.bin",
          "report_file": "report.html",
          "moves_file": "moves.tsv",
          "clip_count": 826,
          "unique_clip_count": 647,
          "train_clip_count": 555,
          "holdout_clip_count": 92,
          "frame_count": 29280,
          "hidden_width": 128,
          "holdout_err_deg": 11.81061,
          "holdout_elbows_cm": 4.9574037,
          "holdout_knees_cm": 4.5227103,
          "holdout_shoulders_cm": 3.051998,
          "baseline_elbows_cm": 14.102328,
          "baseline_knees_cm": 9.727656,
          "baseline_shoulders_cm": 15.306965,
          "rig_mode": "humanoid+aux",
          "aux_channel_count": 3,
          "aux_holdout_err_deg": 7.546463,
          "aux_channels": ["Jaw_ref.x", "calf_twist_01_l", "weapon_r"],
          "universal_tip_count": 0,
          "universal_channel_count": 0,
          "universal_holdout_err_deg": 0.0,
          "universal_tips": [],
          "buses": [
            {
              "rig_class": "biped_aux",
              "namespace": "/rig/biped/aux",
              "schema_hash": "4800ebf31b8ad19c",
              "root": "Hips",
              "tip_count": 5,
              "channel_count": 3,
              "holdout_err_deg": 7.546463,
              "tips": ["LeftHand", "RightHand", "LeftFoot", "RightFoot", "Head"],
              "channels": ["Jaw_ref.x", "calf_twist_01_l", "weapon_r"]
            }
          ],
          "warnings": [],
          "sources": ["swimming_pack/Crawl", "locomotion/Walk"]
        }"#;

        let manifest = InstinctPackManifest::from_json_str(FIXTURE_V2_MANIFEST).unwrap();
        assert_eq!(manifest.name, "Fixture Aux Pack");
        assert_eq!(manifest.slug.as_deref(), Some("fixture-aux-pack"));
        assert_eq!(manifest.clip_count, 826);
        assert_eq!(manifest.frame_count, 29280);
        assert_eq!(manifest.hidden_width, 128);
        assert!(manifest.has_aux_rig());
        assert_eq!(manifest.rig_mode.as_deref(), Some("humanoid+aux"));
        assert_eq!(manifest.aux_channels.len(), 3);
        assert_eq!(manifest.buses.len(), 1);
        assert_eq!(manifest.buses[0].namespace, "/rig/biped/aux");
        assert_eq!(manifest.buses[0].tips.len(), 5);

        // Synthetic FPACK02 binary container round-trip verification.
        let hdr = FIXTURE_V2_MANIFEST.as_bytes();
        let mut fipack = Vec::new();
        fipack.extend_from_slice(b"FPACK02");
        fipack.push(2);
        fipack.extend_from_slice(&(hdr.len() as u32).to_le_bytes());
        fipack.extend_from_slice(hdr);
        fipack.extend_from_slice(&2_u32.to_le_bytes()); // 2 sections
        fipack.push(1);
        fipack.extend_from_slice(&12_u32.to_le_bytes());
        fipack.extend_from_slice(b"FPINST01\x04\x00\x00\x00");
        fipack.push(4);
        fipack.extend_from_slice(&12_u32.to_le_bytes());
        fipack.extend_from_slice(b"FPINST02\x02\x00\x00\x00");
        fipack.extend_from_slice(&[0_u8; 8]); // 8-byte trailer

        let info = InstinctPackContainerInfo::inspect_fipack_bytes(&fipack).unwrap();
        assert_eq!(info.format_magic, "FPACK02");
        assert_eq!(info.format_version, 2);
        assert_eq!(info.sections.len(), 2);
        assert_eq!(info.sections[0].magic, "FPINST01");
        assert_eq!(info.sections[1].magic, "FPINST02");
        assert_eq!(info.trailer_bytes, 8);

        // moves.tsv fixture parsing & action inference.
        const TSV_FIXTURE: &str = "\
folder\tmove\tright\tseconds\tbeat_s\tspeed_m_s\trise_m_s\thips_low\thips_mid\thips_high\tlean_deg\tleft_hand_m_s\tright_hand_m_s\tleft_foot_m_s\tright_foot_m_s\thead_m_s\tleft_planted\tright_planted\tstrain\tstrained_joint\tnear_ours\tfit_off_cm
swim_pack\tA_MT_Swimming_Crawl\tOpen\t1.05\t\t2.10\t0.02\t0.40\t0.42\t0.44\t78\t2.1\t2.1\t1.2\t1.2\t0.6\t0.00\t0.00\t1.20\tLeftArm\t0.80\t4.2
loco_pack\tHero_Sprint_Loop\tOpen\t0.54\t0.27\t6.10\t0.05\t0.82\t0.88\t0.92\t18\t3.2\t3.2\t5.8\t5.8\t0.4\t0.32\t0.32\t0.95\tRightFoot\t0.92\t3.1
";
        let catalog = InstinctMoveCatalog::from_tsv_str(TSV_FIXTURE).unwrap();
        assert_eq!(catalog.entries.len(), 2);
        assert_eq!(
            catalog.entries[0].inferred_action_state(),
            AnimActionState::Swim
        );
        assert_eq!(
            catalog.entries[1].inferred_action_state(),
            AnimActionState::Sprint
        );
        assert_eq!(catalog.entries[1].beat_s, Some(0.27));
    }

    #[test]
    fn real_instinct_pack_inspection_from_env_var() {
        let Ok(pack_dir) = std::env::var("FOREPLAY_INSTINCT_PACK_DIR") else {
            // Gracefully skip when no local pack directory env var is supplied.
            return;
        };
        let dir = Path::new(&pack_dir);
        let manifest = InstinctPackManifest::from_pack_dir(dir)
            .expect("FOREPLAY_INSTINCT_PACK_DIR must contain a readable manifest.json");
        assert!(!manifest.name.is_empty());
        assert!(manifest.clip_count > 0);
        assert!(manifest.frame_count > 0);

        if let Some(pack_file) = &manifest.pack_file {
            let info = InstinctPackContainerInfo::inspect_fipack_path(dir.join(pack_file))
                .expect("pack_file referenced by manifest.json must parse cleanly");
            assert_eq!(info.header_manifest.name, manifest.name);
            assert!(!info.sections.is_empty());
            assert!(info.sections[0].magic.starts_with("FPINST0"));
        }

        if let Some(moves_file) = &manifest.moves_file {
            let catalog = InstinctMoveCatalog::from_tsv_path(dir.join(moves_file))
                .expect("moves_file referenced by manifest.json must parse cleanly");
            assert!(!catalog.entries.is_empty());
        }
    }

    #[test]
    fn inspect_fipack_rejects_truncated_and_corrupted_containers_without_panicking() {
        const MINIMAL_MANIFEST: &str = r#"{
            "name": "Truncation Fixture",
            "version": "1.0.0",
            "clip_count": 4,
            "frame_count": 120,
            "hidden_width": 64
        }"#;
        let hdr = MINIMAL_MANIFEST.as_bytes();

        // Build valid FPACK01 (v1) container (no trailer) and verify happy path + every truncation prefix.
        let mut v1 = Vec::new();
        v1.extend_from_slice(b"FPACK01");
        v1.push(1);
        v1.extend_from_slice(&(hdr.len() as u32).to_le_bytes());
        v1.extend_from_slice(hdr);
        v1.extend_from_slice(&12_u32.to_le_bytes());
        v1.extend_from_slice(b"FPINST01\x01\x00\x00\x00");

        let parsed_v1 = InstinctPackContainerInfo::inspect_fipack_bytes(&v1)
            .expect("valid FPACK01 container must parse");
        assert_eq!(parsed_v1.format_magic, "FPACK01");
        assert_eq!(parsed_v1.format_version, 1);
        assert_eq!(parsed_v1.sections.len(), 1);
        assert_eq!(parsed_v1.sections[0].magic, "FPINST01");
        assert_eq!(parsed_v1.sections[0].byte_len, 12);
        assert_eq!(parsed_v1.trailer_bytes, 0);

        for cut in 0..v1.len() {
            assert!(
                matches!(
                    InstinctPackContainerInfo::inspect_fipack_bytes(&v1[..cut]),
                    Err(SharedAnimError::InvalidContainer(_))
                ),
                "FPACK01 truncated at {cut}/{} must return InvalidContainer",
                v1.len()
            );
        }

        // Build valid FPACK02 (v2) container (no trailer) and verify every truncation prefix.
        let mut v2 = Vec::new();
        v2.extend_from_slice(b"FPACK02");
        v2.push(2);
        v2.extend_from_slice(&(hdr.len() as u32).to_le_bytes());
        v2.extend_from_slice(hdr);
        v2.extend_from_slice(&2_u32.to_le_bytes());
        v2.push(1);
        v2.extend_from_slice(&12_u32.to_le_bytes());
        v2.extend_from_slice(b"FPINST01\x04\x00\x00\x00");
        v2.push(4);
        v2.extend_from_slice(&10_u32.to_le_bytes());
        v2.extend_from_slice(b"FPINST02\x02\x00");

        let parsed_v2 = InstinctPackContainerInfo::inspect_fipack_bytes(&v2)
            .expect("valid FPACK02 container must parse");
        assert_eq!(parsed_v2.format_magic, "FPACK02");
        assert_eq!(parsed_v2.sections.len(), 2);

        for cut in 0..v2.len() {
            assert!(
                matches!(
                    InstinctPackContainerInfo::inspect_fipack_bytes(&v2[..cut]),
                    Err(SharedAnimError::InvalidContainer(_))
                ),
                "FPACK02 truncated at {cut}/{} must return InvalidContainer",
                v2.len()
            );
        }

        // Corrupted magic, mismatched versions, u32::MAX lengths, and implausible section counts.
        let mut bad_hdr_len = Vec::new();
        bad_hdr_len.extend_from_slice(b"FPACK01");
        bad_hdr_len.push(1);
        bad_hdr_len.extend_from_slice(&u32::MAX.to_le_bytes());
        assert!(matches!(
            InstinctPackContainerInfo::inspect_fipack_bytes(&bad_hdr_len),
            Err(SharedAnimError::InvalidContainer(_))
        ));

        let mut bad_version = v1.clone();
        bad_version[7] = 2;
        assert!(matches!(
            InstinctPackContainerInfo::inspect_fipack_bytes(&bad_version),
            Err(SharedAnimError::InvalidContainer(_))
        ));

        let mut bad_magic = v2.clone();
        bad_magic[0..7].copy_from_slice(b"FPACK99");
        assert!(matches!(
            InstinctPackContainerInfo::inspect_fipack_bytes(&bad_magic),
            Err(SharedAnimError::InvalidContainer(_))
        ));

        let mut bad_v1_payload_len = Vec::new();
        bad_v1_payload_len.extend_from_slice(b"FPACK01");
        bad_v1_payload_len.push(1);
        bad_v1_payload_len.extend_from_slice(&(hdr.len() as u32).to_le_bytes());
        bad_v1_payload_len.extend_from_slice(hdr);
        bad_v1_payload_len.extend_from_slice(&u32::MAX.to_le_bytes());
        assert!(matches!(
            InstinctPackContainerInfo::inspect_fipack_bytes(&bad_v1_payload_len),
            Err(SharedAnimError::InvalidContainer(_))
        ));

        let mut bad_v2_count = Vec::new();
        bad_v2_count.extend_from_slice(b"FPACK02");
        bad_v2_count.push(2);
        bad_v2_count.extend_from_slice(&(hdr.len() as u32).to_le_bytes());
        bad_v2_count.extend_from_slice(hdr);
        bad_v2_count.extend_from_slice(&65_u32.to_le_bytes());
        assert!(matches!(
            InstinctPackContainerInfo::inspect_fipack_bytes(&bad_v2_count),
            Err(SharedAnimError::InvalidContainer(_))
        ));

        let mut bad_v2_sec_len = Vec::new();
        bad_v2_sec_len.extend_from_slice(b"FPACK02");
        bad_v2_sec_len.push(2);
        bad_v2_sec_len.extend_from_slice(&(hdr.len() as u32).to_le_bytes());
        bad_v2_sec_len.extend_from_slice(hdr);
        bad_v2_sec_len.extend_from_slice(&1_u32.to_le_bytes());
        bad_v2_sec_len.push(1);
        bad_v2_sec_len.extend_from_slice(&u32::MAX.to_le_bytes());
        assert!(matches!(
            InstinctPackContainerInfo::inspect_fipack_bytes(&bad_v2_sec_len),
            Err(SharedAnimError::InvalidContainer(_))
        ));

        // Direct cursor overflow probe on read_u32_le itself.
        let mut overflow_cursor = usize::MAX - 2;
        assert!(matches!(
            read_u32_le(&v1, &mut overflow_cursor),
            Err(SharedAnimError::InvalidContainer(_))
        ));
    }

    #[test]
    fn open_instinct_fipack_decodes_into_clip_bank_and_step_matches_decoded_keyframes() {
        let fipack_bytes = encode_open_instinct_fipack("StarlightOpenInstinct", "1.0.0");

        let rig = RigSkeletonMap::canonical_humanoid(CoordFrame::ForeplayYUpPlusXLeft);
        let mut rt_packed = SharedAnimRuntime::new(rig.clone());
        let mut rt_procedural = SharedAnimRuntime::new(rig.clone());

        let info = rt_packed
            .load_instinct_fipack_bytes(&fipack_bytes)
            .expect("encoded FPACK02 must decode cleanly");
        assert_eq!(info.format_magic, "FPACK02");
        assert_eq!(info.format_version, 2);
        assert_eq!(info.header_manifest.name, "StarlightOpenInstinct");
        assert!(rt_packed.instinct_manifest().is_some());

        // All 8 required clips must be present by name and mapped to action states.
        for expected_name in [
            "Idle",
            "Walk",
            "Run",
            "Attack",
            "Defend",
            "Jump",
            "VoltekkaCast",
            "TalkGesture",
        ] {
            assert!(
                rt_packed.clip_bank().get_by_name(expected_name).is_some(),
                "decoded clip bank missing required clip '{expected_name}'"
            );
        }
        assert_eq!(rt_packed.clip_bank().len(), 8);

        // (b) step() must produce a pose matching the decoded keyframe within 1e-3 rad,
        // and (c) measurably differ from the synthetic procedural fallback!
        let idle_input = SharedAnimInput {
            action: AnimActionState::Idle,
            ..Default::default()
        };
        let out_packed_idle = rt_packed.step(&idle_input, 0.0);
        let out_proc_idle = rt_procedural.step(&idle_input, 0.0);

        let spine1_idx = rig.joint_index(CanonicalRigBone::Spine1).unwrap();
        let expected_spine1 = rt_packed
            .clip_bank()
            .get(AnimActionState::Idle)
            .unwrap()
            .sample_rotation_delta(CanonicalRigBone::Spine1, out_packed_idle.action_phase)
            .unwrap();
        let idle_err_rad = out_packed_idle.canonical_local_pose.joints[spine1_idx]
            .rotation
            .angle_between(expected_spine1);
        assert!(
            idle_err_rad < 1e-3,
            "decoded Idle Spine1 rotation deviated by {idle_err_rad:.6} rad (limit 1e-3)"
        );

        let diff_from_proc = out_packed_idle.canonical_local_pose.joints[spine1_idx]
            .rotation
            .angle_between(out_proc_idle.canonical_local_pose.joints[spine1_idx].rotation);
        assert!(
            diff_from_proc > 0.05,
            "decoded .fipack pose must measurably differ from procedural fallback (diff={diff_from_proc:.6} rad)"
        );

        // Transition to VoltekkaCast (HoverFlight) and settle past Bollo inertialization blend
        // to prove crossfading + exact convergence to decoded VoltekkaCast keyframes!
        let cast_input = SharedAnimInput {
            action: AnimActionState::HoverFlight,
            blend_duration_override_s: Some(0.12),
            ..Default::default()
        };
        let first_blend_out = rt_packed.step(&cast_input, 1.0 / 60.0);
        assert!(
            first_blend_out.crossfading,
            "transitioning between decoded .fipack clips must engage Bollo inertialization"
        );
        let mut out_cast = first_blend_out;
        let mut out_proc_cast = rt_procedural.step(&cast_input, 1.0 / 60.0);
        for _ in 0..24 {
            out_cast = rt_packed.step(&cast_input, 1.0 / 60.0);
            out_proc_cast = rt_procedural.step(&cast_input, 1.0 / 60.0);
        }
        assert!(!out_cast.crossfading);

        let l_arm_idx = rig.joint_index(CanonicalRigBone::LeftArm).unwrap();
        let expected_cast_arm = rt_packed
            .clip_bank()
            .get(AnimActionState::HoverFlight)
            .unwrap()
            .sample_rotation_delta(CanonicalRigBone::LeftArm, out_cast.action_phase)
            .unwrap();
        let cast_err_rad = out_cast.canonical_local_pose.joints[l_arm_idx]
            .rotation
            .angle_between(expected_cast_arm);
        assert!(
            cast_err_rad < 1e-3,
            "decoded VoltekkaCast LeftArm deviated by {cast_err_rad:.6} rad (limit 1e-3)"
        );
        let cast_diff_proc = out_cast.canonical_local_pose.joints[l_arm_idx]
            .rotation
            .angle_between(out_proc_cast.canonical_local_pose.joints[l_arm_idx].rotation);
        assert!(
            cast_diff_proc > 0.20,
            "VoltekkaCast decoded pose must differ cleanly from procedural HoverFlight (diff={cast_diff_proc:.6} rad)"
        );
    }
}
