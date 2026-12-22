//! Canonical Humanoid Mannequins, 6-Dialect Cross-Rig Retargeting, Procedural
//! Skin-Region Wardrobe Shells, and `KHR_materials_pbrSpecularGlossiness` Repair (`MPL-2.0`).
//!
//! Clean-room Rust runtime implementation informed by REA of `suprasurfer`
//! (`OwnSkin.js`, `riggedchars.js`, `wardrobe.js`) and `xtricky` (`anima-rig.js`,
//! `bone-map.js`, `retarget.js`):
//! - **54-joint canonical humanoid skeleton** (`24` core body joints including
//!   5-spine UE5 fidelity + `30` finger phalanges) and `8` standard attachment sockets.
//! - **Built-in standard male & female mannequin registry** (`AndreasXirtus`,
//!   `AndreasXirtusGraphene`, `BlondeHipsterFemale`, `IanCrossland`,
//!   `RosebudFemaleMhx`) referencing `res://characters/...` VFS assets with zero-bloat
//!   procedural anatomical bind skeletons (`TPose` & `APose45`) for headless tests,
//!   retargeting, and fallback templates.
//! - **6-dialect universal bone resolver** (`Ue5Mannequin`, `Mixamo`, `Anima44`,
//!   `MhxDaz`, `Motifect`, `RigifyDef`) that accurately disambiguates colliding
//!   names (`Mixamo` `LeftLeg` = calf vs. `Motifect` `LeftLeg` = thigh) and handles
//!   colon namespaces and Three.js-sanitized dotless identifiers.
//! - **`OwnSkinRetargeter`**: bind-time offset calibration ($O_j = W_{\text{src},b}^{-1}
//!   \cdot W_{\text{dst},j}$), spine/neck folding & splitting, preserved native local
//!   rotations for unmapped twist/accessory bones, and proportional leg-length hip
//!   stride scaling.
//! - **`prepare_anima_root_correction`**: basis-squaring quaternion correcting
//!   `-X`-facing Anima exports (left hip `+Z`) into canonical `+Z` facing (left hip
//!   `+X`), plus synthetic `toes_01.l` / `toes_01.r` helper offsets.
//! - **Procedural garment shells & SpecGloss repair**: skin-weight body-region
//!   classification, anisotropic normal-lifted garment extraction, and legacy
//!   `KHR_materials_pbrSpecularGlossiness` -> Metallic-Roughness repair.

use crate::glb::{GlbMaterial, LoadedGlbAsset};
use bevy_math::{Mat3, Mat4, Quat, Vec3};
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::f32::consts::FRAC_PI_4;

mod serde_vec3 {
    use super::*;

    pub(super) fn serialize<S: Serializer>(v: &Vec3, s: S) -> Result<S::Ok, S::Error> {
        v.to_array().serialize(s)
    }

    pub(super) fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Vec3, D::Error> {
        <[f32; 3]>::deserialize(d).map(Vec3::from_array)
    }
}

mod serde_quat {
    use super::*;

    pub(super) fn serialize<S: Serializer>(q: &Quat, s: S) -> Result<S::Ok, S::Error> {
        q.to_array().serialize(s)
    }

    pub(super) fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Quat, D::Error> {
        <[f32; 4]>::deserialize(d).map(Quat::from_array)
    }
}

mod serde_quat_vec {
    use super::*;

    pub(super) fn serialize<S: Serializer>(v: &[Quat], s: S) -> Result<S::Ok, S::Error> {
        let arrays: Vec<[f32; 4]> = v.iter().map(|q| q.to_array()).collect();
        arrays.serialize(s)
    }

    pub(super) fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Vec<Quat>, D::Error> {
        Vec::<[f32; 4]>::deserialize(d)
            .map(|arrays| arrays.into_iter().map(Quat::from_array).collect())
    }
}

/// Number of core humanoid body joints (pelvis, 4 spines, 2 necks, head, 8 arm, 8 leg).
pub const CANONICAL_CORE_BONE_COUNT: usize = 24;

/// Total number of canonical humanoid joints (24 core + 30 finger joints).
pub const CANONICAL_BONE_COUNT: usize = 54;

/// Auto-Rig Pro Anima local toe offsets (in meters inside foot local space) when
/// a source Anima rig omits explicit toe bones (`xtricky/src/characters/anima-rig.js`).
pub const ANIMA_TOE_OFFSET_LEFT: Vec3 = Vec3::new(-0.00726, 0.13251, 0.00609);
/// Right-foot Auto-Rig Pro Anima local toe offset.
pub const ANIMA_TOE_OFFSET_RIGHT: Vec3 = Vec3::new(0.00726, 0.13251, 0.00609);

/// Anatomical body region used for skin-weight garment shell extraction and limb masking.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum BodyRegion {
    Hips,
    Torso,
    Shoulder,
    UpperArm,
    ForeArm,
    Hand,
    Thigh,
    Calf,
    Foot,
    Head,
    Other,
}

/// 54-joint canonical humanoid bone taxonomy (24 core body joints + 30 finger phalanges).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum CanonicalBone {
    Pelvis = 0,
    Spine01 = 1,
    Spine02 = 2,
    Spine03 = 3,
    Spine04 = 4,
    Neck = 5,
    Neck02 = 6,
    Head = 7,
    LeftClavicle = 8,
    LeftUpperArm = 9,
    LeftLowerArm = 10,
    LeftHand = 11,
    RightClavicle = 12,
    RightUpperArm = 13,
    RightLowerArm = 14,
    RightHand = 15,
    LeftThigh = 16,
    LeftCalf = 17,
    LeftFoot = 18,
    LeftToe = 19,
    RightThigh = 20,
    RightCalf = 21,
    RightFoot = 22,
    RightToe = 23,
    LeftThumb1 = 24,
    LeftThumb2 = 25,
    LeftThumb3 = 26,
    LeftIndex1 = 27,
    LeftIndex2 = 28,
    LeftIndex3 = 29,
    LeftMiddle1 = 30,
    LeftMiddle2 = 31,
    LeftMiddle3 = 32,
    LeftRing1 = 33,
    LeftRing2 = 34,
    LeftRing3 = 35,
    LeftPinky1 = 36,
    LeftPinky2 = 37,
    LeftPinky3 = 38,
    RightThumb1 = 39,
    RightThumb2 = 40,
    RightThumb3 = 41,
    RightIndex1 = 42,
    RightIndex2 = 43,
    RightIndex3 = 44,
    RightMiddle1 = 45,
    RightMiddle2 = 46,
    RightMiddle3 = 47,
    RightRing1 = 48,
    RightRing2 = 49,
    RightRing3 = 50,
    RightPinky1 = 51,
    RightPinky2 = 52,
    RightPinky3 = 53,
}

impl CanonicalBone {
    /// All 54 canonical humanoid joints in parent-first topological order.
    pub const ALL: [Self; CANONICAL_BONE_COUNT] = [
        Self::Pelvis,
        Self::Spine01,
        Self::Spine02,
        Self::Spine03,
        Self::Spine04,
        Self::Neck,
        Self::Neck02,
        Self::Head,
        Self::LeftClavicle,
        Self::LeftUpperArm,
        Self::LeftLowerArm,
        Self::LeftHand,
        Self::RightClavicle,
        Self::RightUpperArm,
        Self::RightLowerArm,
        Self::RightHand,
        Self::LeftThigh,
        Self::LeftCalf,
        Self::LeftFoot,
        Self::LeftToe,
        Self::RightThigh,
        Self::RightCalf,
        Self::RightFoot,
        Self::RightToe,
        Self::LeftThumb1,
        Self::LeftThumb2,
        Self::LeftThumb3,
        Self::LeftIndex1,
        Self::LeftIndex2,
        Self::LeftIndex3,
        Self::LeftMiddle1,
        Self::LeftMiddle2,
        Self::LeftMiddle3,
        Self::LeftRing1,
        Self::LeftRing2,
        Self::LeftRing3,
        Self::LeftPinky1,
        Self::LeftPinky2,
        Self::LeftPinky3,
        Self::RightThumb1,
        Self::RightThumb2,
        Self::RightThumb3,
        Self::RightIndex1,
        Self::RightIndex2,
        Self::RightIndex3,
        Self::RightMiddle1,
        Self::RightMiddle2,
        Self::RightMiddle3,
        Self::RightRing1,
        Self::RightRing2,
        Self::RightRing3,
        Self::RightPinky1,
        Self::RightPinky2,
        Self::RightPinky3,
    ];

    /// Zero-based index inside [`Self::ALL`].
    #[must_use]
    pub const fn index(self) -> usize {
        self as usize
    }

    /// Canonical anatomical parent joint, or `None` for [`Self::Pelvis`].
    #[must_use]
    pub const fn parent(self) -> Option<Self> {
        match self {
            Self::Pelvis => None,
            Self::Spine01 => Some(Self::Pelvis),
            Self::Spine02 => Some(Self::Spine01),
            Self::Spine03 => Some(Self::Spine02),
            Self::Spine04 => Some(Self::Spine03),
            Self::Neck => Some(Self::Spine04),
            Self::Neck02 => Some(Self::Neck),
            Self::Head => Some(Self::Neck02),
            Self::LeftClavicle => Some(Self::Spine04),
            Self::LeftUpperArm => Some(Self::LeftClavicle),
            Self::LeftLowerArm => Some(Self::LeftUpperArm),
            Self::LeftHand => Some(Self::LeftLowerArm),
            Self::RightClavicle => Some(Self::Spine04),
            Self::RightUpperArm => Some(Self::RightClavicle),
            Self::RightLowerArm => Some(Self::RightUpperArm),
            Self::RightHand => Some(Self::RightLowerArm),
            Self::LeftThigh => Some(Self::Pelvis),
            Self::LeftCalf => Some(Self::LeftThigh),
            Self::LeftFoot => Some(Self::LeftCalf),
            Self::LeftToe => Some(Self::LeftFoot),
            Self::RightThigh => Some(Self::Pelvis),
            Self::RightCalf => Some(Self::RightThigh),
            Self::RightFoot => Some(Self::RightCalf),
            Self::RightToe => Some(Self::RightFoot),
            Self::LeftThumb1
            | Self::LeftIndex1
            | Self::LeftMiddle1
            | Self::LeftRing1
            | Self::LeftPinky1 => Some(Self::LeftHand),
            Self::LeftThumb2 => Some(Self::LeftThumb1),
            Self::LeftThumb3 => Some(Self::LeftThumb2),
            Self::LeftIndex2 => Some(Self::LeftIndex1),
            Self::LeftIndex3 => Some(Self::LeftIndex2),
            Self::LeftMiddle2 => Some(Self::LeftMiddle1),
            Self::LeftMiddle3 => Some(Self::LeftMiddle2),
            Self::LeftRing2 => Some(Self::LeftRing1),
            Self::LeftRing3 => Some(Self::LeftRing2),
            Self::LeftPinky2 => Some(Self::LeftPinky1),
            Self::LeftPinky3 => Some(Self::LeftPinky2),
            Self::RightThumb1
            | Self::RightIndex1
            | Self::RightMiddle1
            | Self::RightRing1
            | Self::RightPinky1 => Some(Self::RightHand),
            Self::RightThumb2 => Some(Self::RightThumb1),
            Self::RightThumb3 => Some(Self::RightThumb2),
            Self::RightIndex2 => Some(Self::RightIndex1),
            Self::RightIndex3 => Some(Self::RightIndex2),
            Self::RightMiddle2 => Some(Self::RightMiddle1),
            Self::RightMiddle3 => Some(Self::RightMiddle2),
            Self::RightRing2 => Some(Self::RightRing1),
            Self::RightRing3 => Some(Self::RightRing2),
            Self::RightPinky2 => Some(Self::RightPinky1),
            Self::RightPinky3 => Some(Self::RightPinky2),
        }
    }

    /// Anatomical [`BodyRegion`] associated with this joint.
    #[must_use]
    pub const fn body_region(self) -> BodyRegion {
        match self {
            Self::Pelvis => BodyRegion::Hips,
            Self::Spine01 | Self::Spine02 | Self::Spine03 | Self::Spine04 => BodyRegion::Torso,
            Self::Neck | Self::Neck02 | Self::Head => BodyRegion::Head,
            Self::LeftClavicle | Self::RightClavicle => BodyRegion::Shoulder,
            Self::LeftUpperArm | Self::RightUpperArm => BodyRegion::UpperArm,
            Self::LeftLowerArm | Self::RightLowerArm => BodyRegion::ForeArm,
            Self::LeftHand | Self::RightHand => BodyRegion::Hand,
            Self::LeftThigh | Self::RightThigh => BodyRegion::Thigh,
            Self::LeftCalf | Self::RightCalf => BodyRegion::Calf,
            Self::LeftFoot | Self::LeftToe | Self::RightFoot | Self::RightToe => BodyRegion::Foot,
            _ if self.is_finger() => BodyRegion::Hand,
            _ => BodyRegion::Other,
        }
    }

    /// True for any of the 30 finger phalanx joints.
    #[must_use]
    pub const fn is_finger(self) -> bool {
        (self as u8) >= (Self::LeftThumb1 as u8)
    }

    /// True for joints above the pelvis (spine, neck, head, clavicles, arms, hands, fingers).
    #[must_use]
    pub const fn is_upper_body(self) -> bool {
        !matches!(
            self,
            Self::Pelvis
                | Self::LeftThigh
                | Self::LeftCalf
                | Self::LeftFoot
                | Self::LeftToe
                | Self::RightThigh
                | Self::RightCalf
                | Self::RightFoot
                | Self::RightToe
        )
    }

    /// True for joints on the anatomical left side of the body.
    #[must_use]
    pub const fn is_left(self) -> bool {
        matches!(
            self,
            Self::LeftClavicle
                | Self::LeftUpperArm
                | Self::LeftLowerArm
                | Self::LeftHand
                | Self::LeftThigh
                | Self::LeftCalf
                | Self::LeftFoot
                | Self::LeftToe
                | Self::LeftThumb1
                | Self::LeftThumb2
                | Self::LeftThumb3
                | Self::LeftIndex1
                | Self::LeftIndex2
                | Self::LeftIndex3
                | Self::LeftMiddle1
                | Self::LeftMiddle2
                | Self::LeftMiddle3
                | Self::LeftRing1
                | Self::LeftRing2
                | Self::LeftRing3
                | Self::LeftPinky1
                | Self::LeftPinky2
                | Self::LeftPinky3
        )
    }

    /// True for joints on the anatomical right side of the body.
    #[must_use]
    pub const fn is_right(self) -> bool {
        matches!(
            self,
            Self::RightClavicle
                | Self::RightUpperArm
                | Self::RightLowerArm
                | Self::RightHand
                | Self::RightThigh
                | Self::RightCalf
                | Self::RightFoot
                | Self::RightToe
                | Self::RightThumb1
                | Self::RightThumb2
                | Self::RightThumb3
                | Self::RightIndex1
                | Self::RightIndex2
                | Self::RightIndex3
                | Self::RightMiddle1
                | Self::RightMiddle2
                | Self::RightMiddle3
                | Self::RightRing1
                | Self::RightRing2
                | Self::RightRing3
                | Self::RightPinky1
                | Self::RightPinky2
                | Self::RightPinky3
        )
    }

    /// True for spine segments (`Spine01..=Spine04`).
    #[must_use]
    pub const fn is_spine(self) -> bool {
        matches!(
            self,
            Self::Spine01 | Self::Spine02 | Self::Spine03 | Self::Spine04
        )
    }

    /// True for neck segments (`Neck`, `Neck02`).
    #[must_use]
    pub const fn is_neck(self) -> bool {
        matches!(self, Self::Neck | Self::Neck02)
    }
}

/// Standard character attachment socket identifiers across combat, props, look-at, and foot IK.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum StandardSocket {
    RightHandWeapon,
    LeftHandProp,
    BackScabbard,
    LeftHipHolster,
    HeadLookEyeCenter,
    ChestHarness,
    LeftFootContact,
    RightFootContact,
}

impl StandardSocket {
    /// All 8 standard humanoid attachment sockets.
    pub const ALL: [Self; 8] = [
        Self::RightHandWeapon,
        Self::LeftHandProp,
        Self::BackScabbard,
        Self::LeftHipHolster,
        Self::HeadLookEyeCenter,
        Self::ChestHarness,
        Self::LeftFootContact,
        Self::RightFootContact,
    ];

    /// Canonical parent bone this socket attaches to.
    #[must_use]
    pub const fn default_parent_bone(self) -> CanonicalBone {
        match self {
            Self::RightHandWeapon => CanonicalBone::RightHand,
            Self::LeftHandProp => CanonicalBone::LeftHand,
            Self::BackScabbard | Self::ChestHarness => CanonicalBone::Spine03,
            Self::LeftHipHolster => CanonicalBone::Pelvis,
            Self::HeadLookEyeCenter => CanonicalBone::Head,
            Self::LeftFootContact => CanonicalBone::LeftFoot,
            Self::RightFootContact => CanonicalBone::RightFoot,
        }
    }

    /// Generates the height-proportioned [`StandardSocketSpec`] in canonical `+X=Left, +Y=Up, +Z=Forward` space.
    #[must_use]
    pub fn default_spec(self, height_meters: f32) -> StandardSocketSpec {
        let s = (height_meters / 1.82).max(0.1);
        let (local_translation, local_rotation) = match self {
            Self::RightHandWeapon => (Vec3::new(-0.032 * s, -0.015 * s, 0.045 * s), Quat::IDENTITY),
            Self::LeftHandProp => (Vec3::new(0.032 * s, -0.015 * s, 0.045 * s), Quat::IDENTITY),
            Self::BackScabbard => (
                Vec3::new(0.0, 0.04 * s, -0.145 * s),
                Quat::from_rotation_z(-0.42),
            ),
            Self::LeftHipHolster => (Vec3::new(0.145 * s, -0.02 * s, 0.02 * s), Quat::IDENTITY),
            Self::HeadLookEyeCenter => (Vec3::new(0.0, 0.085 * s, 0.095 * s), Quat::IDENTITY),
            Self::ChestHarness => (Vec3::new(0.0, 0.03 * s, 0.125 * s), Quat::IDENTITY),
            Self::LeftFootContact | Self::RightFootContact => {
                (Vec3::new(0.0, -0.080 * s, 0.055 * s), Quat::IDENTITY)
            }
        };
        StandardSocketSpec {
            socket: self,
            parent_bone: self.default_parent_bone(),
            local_translation,
            local_rotation,
            local_scale: Vec3::ONE,
        }
    }
}

/// Complete bone-relative TRS placement for one [`StandardSocket`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StandardSocketSpec {
    pub socket: StandardSocket,
    pub parent_bone: CanonicalBone,
    #[serde(with = "serde_vec3")]
    pub local_translation: Vec3,
    #[serde(with = "serde_quat")]
    pub local_rotation: Quat,
    #[serde(with = "serde_vec3")]
    pub local_scale: Vec3,
}

/// Supported external & internal humanoid skeleton naming conventions.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum RigDialect {
    /// Unreal Engine 5 Mannequin (`pelvis`, `spine_01..05`, `neck_01..02`, `thigh_l`, `ball_l`).
    Ue5Mannequin,
    /// Mixamo 24-54/65-bone skeleton (`mixamorig:Hips` / `mixamorigHips`, `LeftUpLeg`, `LeftLeg`).
    Mixamo,
    /// Rosebud / Suprasurfer / Xtricky 44-bone Auto-Rig Pro Anima (`pelvis`/`root.x`, `arm_stretch.l`, `arm_stretchl`).
    Anima44,
    /// Diffeomorphic MHX / Daz Genesis (`hip`, `chest`, `upper_arm.bend.L` / `upper_armbendL`, `shin.L`).
    MhxDaz,
    /// Motifect locomotion skeleton (`Spine1`, `Spine2`, `Chest`, `Neck1`, `Neck2`, `LeftLeg` = thigh, `LeftShin` = calf).
    Motifect,
    /// Blender Rigify deform skeleton (`DEF-spine`, `DEF-spine.001..006`, `DEF-thigh.L`, `DEF-shin.L`).
    RigifyDef,
}

/// Rest arm stance of a skeleton bind pose.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BindStance {
    /// Arms horizontal along `±X` (`Mixamo` / `Anima44` rest pose).
    TPose,
    /// Arms lowered `45°` toward `-Y` (`UE5 Mannequin` / `MhxDaz` rest pose).
    APose45,
}

/// Built-in engine standard male & female mannequin identifiers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum StandardCharacterId {
    /// Primary standard male hero (`res://characters/andreas_xirtus.glb`, UE5 25-bone A-pose, `1.82 m`).
    AndreasXirtus,
    /// Graphene.movie Mixamo 54-bone variant of Andreas (`res://characters/andreas_graphene.glb`, `1.82 m`).
    AndreasXirtusGraphene,
    /// Primary standard female heroine (`res://characters/suprasurfer_blonde_hipster.glb`, `1.71 m`).
    BlondeHipsterFemale,
    /// Secondary male preset (`res://characters/ian_crossland.glb`, Mixamo 54-bone, `1.82 m`).
    IanCrossland,
    /// Secondary female MHX preset (`res://characters/white_woman_mhx.glb`, MhxDaz, `1.70 m`).
    RosebudFemaleMhx,
}

impl StandardCharacterId {
    /// All built-in standard engine character presets.
    pub const ALL: [Self; 5] = [
        Self::AndreasXirtus,
        Self::AndreasXirtusGraphene,
        Self::BlondeHipsterFemale,
        Self::IanCrossland,
        Self::RosebudFemaleMhx,
    ];

    /// Returns the complete [`StandardMannequinSpec`] for this preset.
    #[must_use]
    pub fn spec(self) -> StandardMannequinSpec {
        standard_mannequin_spec(self)
    }
}

/// Sleeve coverage for procedural skin-region top shells.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SleeveStyle {
    None,
    Short,
    Long,
}

/// Lower-body garment shell style.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BottomStyle {
    None,
    Shorts,
    Trousers,
}

/// Wardrobe appearance descriptor (`suprasurfer/src/cinema/actors/wardrobe.js`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct WardrobeLook {
    pub skin_tint: Option<[f32; 4]>,
    pub hair_tint: Option<[f32; 4]>,
    pub top_color: Option<[f32; 4]>,
    pub jacket_accent_color: Option<[f32; 4]>,
    pub sleeve_style: SleeveStyle,
    pub bottom_style: BottomStyle,
    pub bottom_color: Option<[f32; 4]>,
    pub trim_color: Option<[f32; 4]>,
}

/// Converts a `0xRRGGBB` integer literal into normalized `[r, g, b, 1.0]` RGBA floats.
#[must_use]
pub const fn rgba_from_hex_u32(rgb: u32) -> [f32; 4] {
    let r = ((rgb >> 16) & 0xFF) as f32 / 255.0;
    let g = ((rgb >> 8) & 0xFF) as f32 / 255.0;
    let b = (rgb & 0xFF) as f32 / 255.0;
    [r, g, b, 1.0]
}

/// Parses `#RRGGBB` or `#RRGGBBAA` hex color strings into `[f32; 4]` RGBA floats.
#[must_use]
pub fn parse_hex_color(hex: &str) -> Option<[f32; 4]> {
    let clean = hex.trim().strip_prefix('#').unwrap_or(hex.trim());
    match clean.len() {
        6 => {
            let v = u32::from_str_radix(clean, 16).ok()?;
            Some(rgba_from_hex_u32(v))
        }
        8 => {
            let v = u32::from_str_radix(clean, 16).ok()?;
            let r = ((v >> 24) & 0xFF) as f32 / 255.0;
            let g = ((v >> 16) & 0xFF) as f32 / 255.0;
            let b = ((v >> 8) & 0xFF) as f32 / 255.0;
            let a = (v & 0xFF) as f32 / 255.0;
            Some([r, g, b, a])
        }
        _ => None,
    }
}

impl WardrobeLook {
    /// Colorful hipster female heroine preset: blonde hair `#f3d27a`, electric coral-sunset
    /// cropped jacket `#ff5e6c`, turquoise graphic top `#26d0ce`, high-waist indigo-gold
    /// trim shorts `#2c3e75` + `#ffd166`.
    #[must_use]
    pub const fn blonde_hipster_colorful() -> Self {
        Self {
            skin_tint: Some(rgba_from_hex_u32(0xf1c8a6)),
            hair_tint: Some(rgba_from_hex_u32(0xf3d27a)),
            top_color: Some(rgba_from_hex_u32(0x26d0ce)),
            jacket_accent_color: Some(rgba_from_hex_u32(0xff5e6c)),
            sleeve_style: SleeveStyle::Short,
            bottom_style: BottomStyle::Shorts,
            bottom_color: Some(rgba_from_hex_u32(0x2c3e75)),
            trim_color: Some(rgba_from_hex_u32(0xffd166)),
        }
    }

    /// Standard male hero graphene slate & ember palette (`#20262e` + `#e04a2a`).
    #[must_use]
    pub const fn andreas_graphene_default() -> Self {
        Self {
            skin_tint: Some(rgba_from_hex_u32(0xe0ac85)),
            hair_tint: Some(rgba_from_hex_u32(0x241d19)),
            top_color: Some(rgba_from_hex_u32(0x20262e)),
            jacket_accent_color: Some(rgba_from_hex_u32(0xe04a2a)),
            sleeve_style: SleeveStyle::Long,
            bottom_style: BottomStyle::Trousers,
            bottom_color: Some(rgba_from_hex_u32(0x1b2028)),
            trim_color: Some(rgba_from_hex_u32(0xe04a2a)),
        }
    }

    /// Body regions covered by the upper garment shell according to [`Self::sleeve_style`].
    #[must_use]
    pub fn top_target_regions(&self) -> Vec<BodyRegion> {
        let mut regs = vec![BodyRegion::Torso, BodyRegion::Shoulder];
        match self.sleeve_style {
            SleeveStyle::None => {}
            SleeveStyle::Short => regs.push(BodyRegion::UpperArm),
            SleeveStyle::Long => {
                regs.push(BodyRegion::UpperArm);
                regs.push(BodyRegion::ForeArm);
            }
        }
        regs
    }

    /// Body regions covered by the lower garment shell according to [`Self::bottom_style`].
    #[must_use]
    pub fn bottom_target_regions(&self) -> Vec<BodyRegion> {
        match self.bottom_style {
            BottomStyle::None => Vec::new(),
            BottomStyle::Shorts => vec![BodyRegion::Hips, BodyRegion::Thigh],
            BottomStyle::Trousers => vec![BodyRegion::Hips, BodyRegion::Thigh, BodyRegion::Calf],
        }
    }
}

/// Complete engine metadata and anatomical specification for a standard character mannequin.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StandardMannequinSpec {
    pub id: StandardCharacterId,
    pub display_name: String,
    pub vfs_path: String,
    pub dialect: RigDialect,
    pub compatible_dialects: Vec<RigDialect>,
    pub expected_bone_count: usize,
    pub height_meters: f32,
    pub shoulder_width_ratio: f32,
    pub hip_width_ratio: f32,
    pub default_stance: BindStance,
    pub default_wardrobe: WardrobeLook,
    pub primary_hex_palette: Vec<String>,
    pub sockets: Vec<StandardSocketSpec>,
}

/// Looks up the built-in [`StandardMannequinSpec`] for `id`.
#[must_use]
pub fn standard_mannequin_spec(id: StandardCharacterId) -> StandardMannequinSpec {
    let default_sockets = |h: f32| {
        StandardSocket::ALL
            .into_iter()
            .map(|s| s.default_spec(h))
            .collect()
    };
    match id {
        StandardCharacterId::AndreasXirtus => {
            let h = 1.82;
            StandardMannequinSpec {
                id,
                display_name: "Andreas Xirtus (UE5 Mannequin)".to_owned(),
                vfs_path: "res://characters/andreas_xirtus.glb".to_owned(),
                dialect: RigDialect::Ue5Mannequin,
                compatible_dialects: vec![
                    RigDialect::Ue5Mannequin,
                    RigDialect::Mixamo,
                    RigDialect::Anima44,
                ],
                expected_bone_count: 25,
                height_meters: h,
                shoulder_width_ratio: 0.245,
                hip_width_ratio: 0.115,
                default_stance: BindStance::APose45,
                default_wardrobe: WardrobeLook::andreas_graphene_default(),
                primary_hex_palette: vec![
                    "#20262e".to_owned(),
                    "#e04a2a".to_owned(),
                    "#e0ac85".to_owned(),
                    "#1b2028".to_owned(),
                ],
                sockets: default_sockets(h),
            }
        }
        StandardCharacterId::AndreasXirtusGraphene => {
            let h = 1.82;
            StandardMannequinSpec {
                id,
                display_name: "Andreas Xirtus (Graphene Mixamo-54)".to_owned(),
                vfs_path: "res://characters/andreas_graphene.glb".to_owned(),
                dialect: RigDialect::Mixamo,
                compatible_dialects: vec![
                    RigDialect::Mixamo,
                    RigDialect::Ue5Mannequin,
                    RigDialect::Anima44,
                ],
                expected_bone_count: 54,
                height_meters: h,
                shoulder_width_ratio: 0.245,
                hip_width_ratio: 0.115,
                default_stance: BindStance::TPose,
                default_wardrobe: WardrobeLook::andreas_graphene_default(),
                primary_hex_palette: vec![
                    "#20262e".to_owned(),
                    "#e04a2a".to_owned(),
                    "#e0ac85".to_owned(),
                    "#1b2028".to_owned(),
                ],
                sockets: default_sockets(h),
            }
        }
        StandardCharacterId::BlondeHipsterFemale => {
            let h = 1.71;
            StandardMannequinSpec {
                id,
                display_name: "Blonde Hipster Heroine".to_owned(),
                vfs_path: "res://characters/suprasurfer_blonde_hipster.glb".to_owned(),
                dialect: RigDialect::Mixamo,
                compatible_dialects: vec![
                    RigDialect::Mixamo,
                    RigDialect::RigifyDef,
                    RigDialect::MhxDaz,
                ],
                expected_bone_count: 54,
                height_meters: h,
                shoulder_width_ratio: 0.215,
                hip_width_ratio: 0.132,
                default_stance: BindStance::TPose,
                default_wardrobe: WardrobeLook::blonde_hipster_colorful(),
                primary_hex_palette: vec![
                    "#f3d27a".to_owned(),
                    "#ff5e6c".to_owned(),
                    "#26d0ce".to_owned(),
                    "#2c3e75".to_owned(),
                    "#ffd166".to_owned(),
                ],
                sockets: default_sockets(h),
            }
        }
        StandardCharacterId::IanCrossland => {
            let h = 1.82;
            StandardMannequinSpec {
                id,
                display_name: "Ian Crossland (Mixamo-54)".to_owned(),
                vfs_path: "res://characters/ian_crossland.glb".to_owned(),
                dialect: RigDialect::Mixamo,
                compatible_dialects: vec![RigDialect::Mixamo, RigDialect::Anima44],
                expected_bone_count: 54,
                height_meters: h,
                shoulder_width_ratio: 0.238,
                hip_width_ratio: 0.115,
                default_stance: BindStance::TPose,
                default_wardrobe: WardrobeLook {
                    skin_tint: Some(rgba_from_hex_u32(0xe0ac85)),
                    hair_tint: Some(rgba_from_hex_u32(0x3a2a20)),
                    top_color: Some(rgba_from_hex_u32(0x2a3a2e)),
                    jacket_accent_color: Some(rgba_from_hex_u32(0xd8b060)),
                    sleeve_style: SleeveStyle::Long,
                    bottom_style: BottomStyle::Trousers,
                    bottom_color: Some(rgba_from_hex_u32(0x283038)),
                    trim_color: Some(rgba_from_hex_u32(0xd8b060)),
                },
                primary_hex_palette: vec![
                    "#2a3a2e".to_owned(),
                    "#d8b060".to_owned(),
                    "#283038".to_owned(),
                ],
                sockets: default_sockets(h),
            }
        }
        StandardCharacterId::RosebudFemaleMhx => {
            let h = 1.70;
            StandardMannequinSpec {
                id,
                display_name: "Rosebud Female (MHX/Daz)".to_owned(),
                vfs_path: "res://characters/white_woman_mhx.glb".to_owned(),
                dialect: RigDialect::MhxDaz,
                compatible_dialects: vec![
                    RigDialect::MhxDaz,
                    RigDialect::Anima44,
                    RigDialect::Mixamo,
                ],
                expected_bone_count: 54,
                height_meters: h,
                shoulder_width_ratio: 0.212,
                hip_width_ratio: 0.135,
                default_stance: BindStance::APose45,
                default_wardrobe: WardrobeLook {
                    skin_tint: Some(rgba_from_hex_u32(0xf4d8c4)),
                    hair_tint: Some(rgba_from_hex_u32(0x8c5a38)),
                    top_color: Some(rgba_from_hex_u32(0xf4f1ea)),
                    jacket_accent_color: Some(rgba_from_hex_u32(0xd2367a)),
                    sleeve_style: SleeveStyle::Short,
                    bottom_style: BottomStyle::Shorts,
                    bottom_color: Some(rgba_from_hex_u32(0x1e2a33)),
                    trim_color: Some(rgba_from_hex_u32(0xd2367a)),
                },
                primary_hex_palette: vec![
                    "#f4f1ea".to_owned(),
                    "#d2367a".to_owned(),
                    "#1e2a33".to_owned(),
                ],
                sockets: default_sockets(h),
            }
        }
    }
}

/// Single joint entry inside a [`RigSkeletonBind`] hierarchy.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BindJoint {
    pub name: String,
    pub canonical: Option<CanonicalBone>,
    pub parent: Option<usize>,
    #[serde(with = "serde_vec3")]
    pub local_translation: Vec3,
    #[serde(with = "serde_quat")]
    pub local_rotation: Quat,
}

/// Bind-pose skeleton hierarchy in parent-first (or arbitrary topological) order.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RigSkeletonBind {
    pub dialect: RigDialect,
    pub stance: BindStance,
    pub height_meters: f32,
    pub joints: Vec<BindJoint>,
}

impl RigSkeletonBind {
    /// Returns the local bind rotations for every joint in [`Self::joints`].
    #[must_use]
    pub fn local_rotations(&self) -> Vec<Quat> {
        self.joints.iter().map(|j| j.local_rotation).collect()
    }

    /// Returns the bind-pose local translation of the root/pelvis joint (or `Vec3::ZERO`).
    #[must_use]
    pub fn root_translation(&self) -> Vec3 {
        self.joints
            .iter()
            .find(|j| j.canonical == Some(CanonicalBone::Pelvis))
            .or_else(|| self.joints.iter().find(|j| j.parent.is_none()))
            .map(|j| j.local_translation)
            .unwrap_or(Vec3::ZERO)
    }

    /// Finds the first joint index mapped to `bone`.
    #[must_use]
    pub fn find_by_canonical(&self, bone: CanonicalBone) -> Option<usize> {
        self.joints.iter().position(|j| j.canonical == Some(bone))
    }

    /// Computes cycle-safe world `(position, rotation)` for every joint given `local_rotations`
    /// and an optional root translation override.
    #[must_use]
    pub fn world_transforms(
        &self,
        local_rotations: &[Quat],
        root_translation_override: Option<Vec3>,
    ) -> Vec<(Vec3, Quat)> {
        let n = self.joints.len();
        let topo = topological_joint_order(&self.joints);
        let pelvis_idx = self.find_by_canonical(CanonicalBone::Pelvis);
        let mut world = vec![(Vec3::ZERO, Quat::IDENTITY); n];

        for idx in topo {
            let joint = &self.joints[idx];
            let local_rot = local_rotations
                .get(idx)
                .copied()
                .map(safe_normalize_quat)
                .unwrap_or_else(|| safe_normalize_quat(joint.local_rotation));
            let local_pos = match (root_translation_override, joint.parent) {
                (Some(rt), None) => rt,
                (Some(rt), Some(_)) if Some(idx) == pelvis_idx => rt,
                _ => joint.local_translation,
            };
            world[idx] = match joint.parent {
                Some(p) if p < n && p != idx => {
                    let (p_pos, p_rot) = world[p];
                    (p_pos + p_rot * local_pos, (p_rot * local_rot).normalize())
                }
                _ => (local_pos, local_rot),
            };
        }
        world
    }

    /// Measures anatomical bind leg length (`|thigh - calf| + |calf - foot|`) averaged across
    /// available left/right legs.
    #[must_use]
    pub fn leg_length(&self) -> Option<f32> {
        let world = self.world_transforms(&self.local_rotations(), None);
        let mut total = 0.0_f32;
        let mut count = 0_u32;

        for (t, c, f) in [
            (
                CanonicalBone::LeftThigh,
                CanonicalBone::LeftCalf,
                CanonicalBone::LeftFoot,
            ),
            (
                CanonicalBone::RightThigh,
                CanonicalBone::RightCalf,
                CanonicalBone::RightFoot,
            ),
        ] {
            if let (Some(ti), Some(ci), Some(fi)) = (
                self.find_by_canonical(t),
                self.find_by_canonical(c),
                self.find_by_canonical(f),
            ) {
                let len =
                    (world[ti].0 - world[ci].0).length() + (world[ci].0 - world[fi].0).length();
                if len > 1e-5 {
                    total += len;
                    count += 1;
                }
            }
        }

        if count > 0 {
            Some(total / count as f32)
        } else {
            None
        }
    }
}

fn safe_normalize_quat(q: Quat) -> Quat {
    if !q.is_finite() || q.length_squared() < 1e-12 {
        Quat::IDENTITY
    } else {
        q.normalize()
    }
}

fn topological_joint_order(joints: &[BindJoint]) -> Vec<usize> {
    let n = joints.len();
    let mut children = vec![Vec::new(); n];
    let mut indegree = vec![0usize; n];
    let mut queue = VecDeque::new();

    for (idx, joint) in joints.iter().enumerate() {
        if let Some(p) = joint.parent
            && p < n
            && p != idx
        {
            children[p].push(idx);
            indegree[idx] += 1;
        }
    }
    for (idx, &deg) in indegree.iter().enumerate() {
        if deg == 0 {
            queue.push_back(idx);
        }
    }

    let mut order = Vec::with_capacity(n);
    let mut visited = vec![false; n];
    while let Some(idx) = queue.pop_front() {
        if visited[idx] {
            continue;
        }
        visited[idx] = true;
        order.push(idx);
        for &ch in &children[idx] {
            indegree[ch] = indegree[ch].saturating_sub(1);
            if indegree[ch] == 0 {
                queue.push_back(ch);
            }
        }
    }
    // Append any nodes belonging to a malformed cycle deterministically.
    for (idx, &seen) in visited.iter().enumerate() {
        if !seen {
            order.push(idx);
        }
    }
    order
}

/// Builds a procedural anatomical [`RigSkeletonBind`] for `spec` using `spec.default_stance`.
#[must_use]
pub fn build_procedural_bind_skeleton(spec: &StandardMannequinSpec) -> RigSkeletonBind {
    build_procedural_bind_skeleton_with_stance(spec, spec.default_stance)
}

/// Builds a procedural anatomical [`RigSkeletonBind`] for `spec` in an explicit `stance` (`TPose` or `APose45`).
#[must_use]
pub fn build_procedural_bind_skeleton_with_stance(
    spec: &StandardMannequinSpec,
    stance: BindStance,
) -> RigSkeletonBind {
    build_dialect_bind_skeleton_proportioned(
        spec.dialect,
        stance,
        spec.height_meters,
        spec.shoulder_width_ratio,
        spec.hip_width_ratio,
    )
}

/// Builds a procedural anatomical [`RigSkeletonBind`] for any [`RigDialect`], [`BindStance`], and height.
#[must_use]
pub fn build_dialect_bind_skeleton(
    dialect: RigDialect,
    stance: BindStance,
    height_meters: f32,
) -> RigSkeletonBind {
    build_dialect_bind_skeleton_proportioned(dialect, stance, height_meters, 0.23, 0.12)
}

fn build_dialect_bind_skeleton_proportioned(
    dialect: RigDialect,
    stance: BindStance,
    height_meters: f32,
    shoulder_width_ratio: f32,
    hip_width_ratio: f32,
) -> RigSkeletonBind {
    let h = height_meters.max(0.2);
    let mut joints: Vec<BindJoint> = Vec::with_capacity(64);

    let mut push_joint = |name: String,
                          canonical: Option<CanonicalBone>,
                          parent: Option<usize>,
                          local_translation: Vec3,
                          local_rotation: Quat|
     -> usize {
        let idx = joints.len();
        joints.push(BindJoint {
            name,
            canonical,
            parent,
            local_translation,
            local_rotation,
        });
        idx
    };

    let pelvis_name = match dialect {
        RigDialect::Ue5Mannequin | RigDialect::Anima44 => "pelvis",
        RigDialect::Mixamo => "mixamorig:Hips",
        RigDialect::MhxDaz => "hip",
        RigDialect::Motifect => "Hips",
        RigDialect::RigifyDef => "DEF-spine",
    };
    let pelvis_idx = push_joint(
        pelvis_name.to_owned(),
        Some(CanonicalBone::Pelvis),
        None,
        Vec3::new(0.0, 0.535 * h, 0.0),
        Quat::IDENTITY,
    );

    // Axial chain from pelvis (0.535 H) up to head (0.900 H)
    let (top_spine_idx, head_idx) = match dialect {
        RigDialect::Ue5Mannequin => {
            let s1 = push_joint(
                "spine_01".into(),
                Some(CanonicalBone::Spine01),
                Some(pelvis_idx),
                Vec3::new(0.0, 0.050 * h, 0.0),
                Quat::IDENTITY,
            );
            let s2 = push_joint(
                "spine_02".into(),
                Some(CanonicalBone::Spine02),
                Some(s1),
                Vec3::new(0.0, 0.050 * h, 0.0),
                Quat::IDENTITY,
            );
            let s3 = push_joint(
                "spine_03".into(),
                Some(CanonicalBone::Spine03),
                Some(s2),
                Vec3::new(0.0, 0.055 * h, 0.0),
                Quat::IDENTITY,
            );
            let s4 = push_joint(
                "spine_04".into(),
                Some(CanonicalBone::Spine04),
                Some(s3),
                Vec3::new(0.0, 0.055 * h, 0.0),
                Quat::IDENTITY,
            );
            let s5 = push_joint(
                "spine_05".into(),
                Some(CanonicalBone::Spine04),
                Some(s4),
                Vec3::new(0.0, 0.045 * h, 0.0),
                Quat::IDENTITY,
            );
            let n1 = push_joint(
                "neck_01".into(),
                Some(CanonicalBone::Neck),
                Some(s5),
                Vec3::new(0.0, 0.040 * h, 0.0),
                Quat::IDENTITY,
            );
            let n2 = push_joint(
                "neck_02".into(),
                Some(CanonicalBone::Neck02),
                Some(n1),
                Vec3::new(0.0, 0.035 * h, 0.0),
                Quat::IDENTITY,
            );
            let hd = push_joint(
                "head".into(),
                Some(CanonicalBone::Head),
                Some(n2),
                Vec3::new(0.0, 0.035 * h, 0.0),
                Quat::IDENTITY,
            );
            (s5, hd)
        }
        RigDialect::Mixamo => {
            let s1 = push_joint(
                "mixamorig:Spine".into(),
                Some(CanonicalBone::Spine01),
                Some(pelvis_idx),
                Vec3::new(0.0, 0.060 * h, 0.0),
                Quat::IDENTITY,
            );
            let s2 = push_joint(
                "mixamorig:Spine1".into(),
                Some(CanonicalBone::Spine02),
                Some(s1),
                Vec3::new(0.0, 0.095 * h, 0.0),
                Quat::IDENTITY,
            );
            let s3 = push_joint(
                "mixamorig:Spine2".into(),
                Some(CanonicalBone::Spine03),
                Some(s2),
                Vec3::new(0.0, 0.100 * h, 0.0),
                Quat::IDENTITY,
            );
            let nk = push_joint(
                "mixamorig:Neck".into(),
                Some(CanonicalBone::Neck),
                Some(s3),
                Vec3::new(0.0, 0.055 * h, 0.0),
                Quat::IDENTITY,
            );
            let hd = push_joint(
                "mixamorig:Head".into(),
                Some(CanonicalBone::Head),
                Some(nk),
                Vec3::new(0.0, 0.055 * h, 0.0),
                Quat::IDENTITY,
            );
            push_joint(
                "mixamorig:HeadTop_End".into(),
                None,
                Some(hd),
                Vec3::new(0.0, 0.100 * h, 0.0),
                Quat::IDENTITY,
            );
            push_joint(
                "mixamorig:HeadFront".into(),
                None,
                Some(hd),
                Vec3::new(0.0, 0.040 * h, 0.080 * h),
                Quat::IDENTITY,
            );
            (s3, hd)
        }
        RigDialect::Anima44 => {
            let s1 = push_joint(
                "spine_01.x".into(),
                Some(CanonicalBone::Spine01),
                Some(pelvis_idx),
                Vec3::new(0.0, 0.060 * h, 0.0),
                Quat::IDENTITY,
            );
            let s2 = push_joint(
                "spine_02.x".into(),
                Some(CanonicalBone::Spine02),
                Some(s1),
                Vec3::new(0.0, 0.095 * h, 0.0),
                Quat::IDENTITY,
            );
            let s3 = push_joint(
                "spine_03.x".into(),
                Some(CanonicalBone::Spine03),
                Some(s2),
                Vec3::new(0.0, 0.100 * h, 0.0),
                Quat::IDENTITY,
            );
            let nk = push_joint(
                "neck.x".into(),
                Some(CanonicalBone::Neck),
                Some(s3),
                Vec3::new(0.0, 0.055 * h, 0.0),
                Quat::IDENTITY,
            );
            let hd = push_joint(
                "head.x".into(),
                Some(CanonicalBone::Head),
                Some(nk),
                Vec3::new(0.0, 0.055 * h, 0.0),
                Quat::IDENTITY,
            );
            let eyes = push_joint(
                "eyes_ref.x".into(),
                None,
                Some(hd),
                Vec3::new(0.0, 0.045 * h, 0.04 * h),
                Quat::IDENTITY,
            );
            push_joint(
                "eye_ref.L".into(),
                None,
                Some(eyes),
                Vec3::new(0.018 * h, 0.0, 0.02 * h),
                Quat::IDENTITY,
            );
            push_joint(
                "eye_ref.R".into(),
                None,
                Some(eyes),
                Vec3::new(-0.018 * h, 0.0, 0.02 * h),
                Quat::IDENTITY,
            );
            push_joint(
                "Jaw_ref.x".into(),
                None,
                Some(hd),
                Vec3::new(0.0, 0.012 * h, 0.03 * h),
                Quat::IDENTITY,
            );
            (s3, hd)
        }
        RigDialect::MhxDaz => {
            let s1 = push_joint(
                "spine".into(),
                Some(CanonicalBone::Spine01),
                Some(pelvis_idx),
                Vec3::new(0.0, 0.060 * h, 0.0),
                Quat::IDENTITY,
            );
            let s2 = push_joint(
                "spine-1".into(),
                Some(CanonicalBone::Spine02),
                Some(s1),
                Vec3::new(0.0, 0.065 * h, 0.0),
                Quat::IDENTITY,
            );
            let s3 = push_joint(
                "chest".into(),
                Some(CanonicalBone::Spine03),
                Some(s2),
                Vec3::new(0.0, 0.065 * h, 0.0),
                Quat::IDENTITY,
            );
            let s4 = push_joint(
                "chest-1".into(),
                Some(CanonicalBone::Spine04),
                Some(s3),
                Vec3::new(0.0, 0.065 * h, 0.0),
                Quat::IDENTITY,
            );
            let n1 = push_joint(
                "neck".into(),
                Some(CanonicalBone::Neck),
                Some(s4),
                Vec3::new(0.0, 0.040 * h, 0.0),
                Quat::IDENTITY,
            );
            let n2 = push_joint(
                "neck-1".into(),
                Some(CanonicalBone::Neck02),
                Some(n1),
                Vec3::new(0.0, 0.035 * h, 0.0),
                Quat::IDENTITY,
            );
            let hd = push_joint(
                "head".into(),
                Some(CanonicalBone::Head),
                Some(n2),
                Vec3::new(0.0, 0.035 * h, 0.0),
                Quat::IDENTITY,
            );
            (s4, hd)
        }
        RigDialect::Motifect => {
            let s1 = push_joint(
                "Spine1".into(),
                Some(CanonicalBone::Spine01),
                Some(pelvis_idx),
                Vec3::new(0.0, 0.065 * h, 0.0),
                Quat::IDENTITY,
            );
            let s2 = push_joint(
                "Spine2".into(),
                Some(CanonicalBone::Spine02),
                Some(s1),
                Vec3::new(0.0, 0.095 * h, 0.0),
                Quat::IDENTITY,
            );
            let s3 = push_joint(
                "Chest".into(),
                Some(CanonicalBone::Spine03),
                Some(s2),
                Vec3::new(0.0, 0.095 * h, 0.0),
                Quat::IDENTITY,
            );
            let n1 = push_joint(
                "Neck1".into(),
                Some(CanonicalBone::Neck),
                Some(s3),
                Vec3::new(0.0, 0.040 * h, 0.0),
                Quat::IDENTITY,
            );
            let n2 = push_joint(
                "Neck2".into(),
                Some(CanonicalBone::Neck02),
                Some(n1),
                Vec3::new(0.0, 0.035 * h, 0.0),
                Quat::IDENTITY,
            );
            let hd = push_joint(
                "Head".into(),
                Some(CanonicalBone::Head),
                Some(n2),
                Vec3::new(0.0, 0.035 * h, 0.0),
                Quat::IDENTITY,
            );
            (s3, hd)
        }
        RigDialect::RigifyDef => {
            let s1 = push_joint(
                "DEF-spine.001".into(),
                Some(CanonicalBone::Spine01),
                Some(pelvis_idx),
                Vec3::new(0.0, 0.060 * h, 0.0),
                Quat::IDENTITY,
            );
            let s2 = push_joint(
                "DEF-spine.002".into(),
                Some(CanonicalBone::Spine02),
                Some(s1),
                Vec3::new(0.0, 0.065 * h, 0.0),
                Quat::IDENTITY,
            );
            let s3 = push_joint(
                "DEF-spine.003".into(),
                Some(CanonicalBone::Spine03),
                Some(s2),
                Vec3::new(0.0, 0.130 * h, 0.0),
                Quat::IDENTITY,
            );
            let n1 = push_joint(
                "DEF-spine.004".into(),
                Some(CanonicalBone::Neck),
                Some(s3),
                Vec3::new(0.0, 0.040 * h, 0.0),
                Quat::IDENTITY,
            );
            let n2 = push_joint(
                "DEF-spine.005".into(),
                Some(CanonicalBone::Neck02),
                Some(n1),
                Vec3::new(0.0, 0.035 * h, 0.0),
                Quat::IDENTITY,
            );
            let hd = push_joint(
                "DEF-spine.006".into(),
                Some(CanonicalBone::Head),
                Some(n2),
                Vec3::new(0.0, 0.035 * h, 0.0),
                Quat::IDENTITY,
            );
            (s3, hd)
        }
    };
    let _ = head_idx;

    let shoulder_half = 0.5 * shoulder_width_ratio * h;
    let clav_start_x = 0.025 * h;
    let clav_len = (shoulder_half - clav_start_x).max(0.04 * h);
    let upper_arm_len = 0.165 * h;
    let lower_arm_len = 0.145 * h;

    // Arms + optional finger chains
    for is_left in [true, false] {
        let sign = if is_left { 1.0 } else { -1.0 };
        let arm_rot = match stance {
            BindStance::TPose => Quat::IDENTITY,
            BindStance::APose45 => Quat::from_rotation_z(-sign * FRAC_PI_4),
        };
        let (clav_name, ua_name, la_name, hand_name) = dialect_arm_names(dialect, is_left);
        let clav_c = if is_left {
            CanonicalBone::LeftClavicle
        } else {
            CanonicalBone::RightClavicle
        };
        let ua_c = if is_left {
            CanonicalBone::LeftUpperArm
        } else {
            CanonicalBone::RightUpperArm
        };
        let la_c = if is_left {
            CanonicalBone::LeftLowerArm
        } else {
            CanonicalBone::RightLowerArm
        };
        let h_c = if is_left {
            CanonicalBone::LeftHand
        } else {
            CanonicalBone::RightHand
        };

        let clav_idx = push_joint(
            clav_name,
            Some(clav_c),
            Some(top_spine_idx),
            Vec3::new(sign * clav_start_x, 0.010 * h, 0.0),
            Quat::IDENTITY,
        );
        let ua_idx = push_joint(
            ua_name,
            Some(ua_c),
            Some(clav_idx),
            Vec3::new(sign * clav_len, 0.0, 0.0),
            arm_rot,
        );
        let la_idx = push_joint(
            la_name,
            Some(la_c),
            Some(ua_idx),
            Vec3::new(sign * upper_arm_len, 0.0, 0.0),
            Quat::IDENTITY,
        );
        let hand_idx = push_joint(
            hand_name,
            Some(h_c),
            Some(la_idx),
            Vec3::new(sign * lower_arm_len, 0.0, 0.0),
            Quat::IDENTITY,
        );

        let finger_count = match dialect {
            RigDialect::Ue5Mannequin => 0,
            RigDialect::Anima44 => 2,
            RigDialect::Mixamo
            | RigDialect::MhxDaz
            | RigDialect::Motifect
            | RigDialect::RigifyDef => 3,
        };
        if finger_count > 0 {
            let fingers = [
                (
                    "Thumb",
                    0.018,
                    -0.010,
                    0.022,
                    CanonicalBone::LeftThumb1,
                    CanonicalBone::RightThumb1,
                ),
                (
                    "Index",
                    0.046,
                    0.0,
                    0.016,
                    CanonicalBone::LeftIndex1,
                    CanonicalBone::RightIndex1,
                ),
                (
                    "Middle",
                    0.048,
                    0.0,
                    0.005,
                    CanonicalBone::LeftMiddle1,
                    CanonicalBone::RightMiddle1,
                ),
                (
                    "Ring",
                    0.046,
                    0.0,
                    -0.006,
                    CanonicalBone::LeftRing1,
                    CanonicalBone::RightRing1,
                ),
                (
                    "Pinky",
                    0.042,
                    0.0,
                    -0.016,
                    CanonicalBone::LeftPinky1,
                    CanonicalBone::RightPinky1,
                ),
            ];
            for (f_name, x0, y0, z0, lc1, rc1) in fingers {
                let base_c = if is_left { lc1 } else { rc1 };
                let mut parent = hand_idx;
                for phalanx in 1..=finger_count {
                    let offset = if phalanx == 1 {
                        Vec3::new(sign * x0 * h, y0 * h, z0 * h)
                    } else {
                        Vec3::new(sign * 0.016 * h, 0.0, 0.0)
                    };
                    let c_bone = match phalanx {
                        1 => base_c,
                        2 => CanonicalBone::ALL[base_c.index() + 1],
                        _ => CanonicalBone::ALL[base_c.index() + 2],
                    };
                    let f_bone_name = dialect_finger_name(dialect, is_left, f_name, phalanx);
                    parent = push_joint(
                        f_bone_name,
                        Some(c_bone),
                        Some(parent),
                        offset,
                        Quat::IDENTITY,
                    );
                }
            }
        }
    }

    // Legs (`thigh_len = 0.240 H`, `calf_len = 0.241 H`, total leg length `= 0.481 H`)
    let hip_half = 0.5 * hip_width_ratio * h;
    for is_left in [true, false] {
        let sign = if is_left { 1.0 } else { -1.0 };
        let (thigh_name, calf_name, foot_name, toe_name) = dialect_leg_names(dialect, is_left);
        let th_c = if is_left {
            CanonicalBone::LeftThigh
        } else {
            CanonicalBone::RightThigh
        };
        let ca_c = if is_left {
            CanonicalBone::LeftCalf
        } else {
            CanonicalBone::RightCalf
        };
        let fo_c = if is_left {
            CanonicalBone::LeftFoot
        } else {
            CanonicalBone::RightFoot
        };
        let to_c = if is_left {
            CanonicalBone::LeftToe
        } else {
            CanonicalBone::RightToe
        };

        let th_idx = push_joint(
            thigh_name,
            Some(th_c),
            Some(pelvis_idx),
            Vec3::new(sign * hip_half, -0.010 * h, 0.0),
            Quat::IDENTITY,
        );
        let ca_idx = push_joint(
            calf_name,
            Some(ca_c),
            Some(th_idx),
            Vec3::new(0.0, -0.240 * h, 0.0),
            Quat::IDENTITY,
        );
        let fo_idx = push_joint(
            foot_name,
            Some(fo_c),
            Some(ca_idx),
            Vec3::new(0.0, -0.241 * h, 0.0),
            Quat::IDENTITY,
        );
        if let Some(t_name) = toe_name {
            push_joint(
                t_name,
                Some(to_c),
                Some(fo_idx),
                Vec3::new(0.0, -0.029 * h, 0.105 * h),
                Quat::IDENTITY,
            );
        }
    }

    RigSkeletonBind {
        dialect,
        stance,
        height_meters: h,
        joints,
    }
}

fn dialect_arm_names(dialect: RigDialect, is_left: bool) -> (String, String, String, String) {
    let (s_low, s_cap, side) = if is_left {
        ("l", "L", "Left")
    } else {
        ("r", "R", "Right")
    };
    match dialect {
        RigDialect::Ue5Mannequin => (
            format!("clavicle_{s_low}"),
            format!("upperarm_{s_low}"),
            format!("lowerarm_{s_low}"),
            format!("hand_{s_low}"),
        ),
        RigDialect::Mixamo => (
            format!("mixamorig:{side}Shoulder"),
            format!("mixamorig:{side}Arm"),
            format!("mixamorig:{side}ForeArm"),
            format!("mixamorig:{side}Hand"),
        ),
        RigDialect::Anima44 => (
            format!("shoulder.{s_low}"),
            format!("arm_stretch.{s_low}"),
            format!("forearm_stretch.{s_low}"),
            format!("hand.{s_low}"),
        ),
        RigDialect::MhxDaz => (
            format!("clavicle.{s_cap}"),
            format!("upper_arm.bend.{s_cap}"),
            format!("forearm.bend.{s_cap}"),
            format!("hand0.{s_cap}"),
        ),
        RigDialect::Motifect => (
            format!("{side}Shoulder"),
            format!("{side}Arm"),
            format!("{side}ForeArm"),
            format!("{side}Hand"),
        ),
        RigDialect::RigifyDef => (
            format!("DEF-shoulder.{s_cap}"),
            format!("DEF-upper_arm.{s_cap}"),
            format!("DEF-forearm.{s_cap}"),
            format!("DEF-hand.{s_cap}"),
        ),
    }
}

fn dialect_leg_names(
    dialect: RigDialect,
    is_left: bool,
) -> (String, String, String, Option<String>) {
    let (s_low, s_cap, side) = if is_left {
        ("l", "L", "Left")
    } else {
        ("r", "R", "Right")
    };
    match dialect {
        RigDialect::Ue5Mannequin => (
            format!("thigh_{s_low}"),
            format!("calf_{s_low}"),
            format!("foot_{s_low}"),
            Some(format!("ball_{s_low}")),
        ),
        RigDialect::Mixamo => (
            format!("mixamorig:{side}UpLeg"),
            format!("mixamorig:{side}Leg"),
            format!("mixamorig:{side}Foot"),
            Some(format!("mixamorig:{side}ToeBase")),
        ),
        RigDialect::Anima44 => (
            format!("thigh_stretch.{s_low}"),
            format!("leg_stretch.{s_low}"),
            format!("foot.{s_low}"),
            None, // Anima44 omits toes until prepare_anima_root_correction synthesizes toes_01.{l,r}
        ),
        RigDialect::MhxDaz => (
            format!("thigh.bend.{s_cap}"),
            format!("shin.{s_cap}"),
            format!("foot.{s_cap}"),
            Some(format!("toe.{s_cap}")),
        ),
        RigDialect::Motifect => (
            format!("{side}Leg"),
            format!("{side}Shin"),
            format!("{side}Foot"),
            Some(format!("{side}ToeBase")),
        ),
        RigDialect::RigifyDef => (
            format!("DEF-thigh.{s_cap}"),
            format!("DEF-shin.{s_cap}"),
            format!("DEF-foot.{s_cap}"),
            Some(format!("DEF-toe.{s_cap}")),
        ),
    }
}

fn dialect_finger_name(dialect: RigDialect, is_left: bool, finger: &str, phalanx: usize) -> String {
    let (s_low, s_cap, side) = if is_left {
        ("l", "L", "Left")
    } else {
        ("r", "R", "Right")
    };
    let f_low = finger.to_ascii_lowercase();
    match dialect {
        RigDialect::Ue5Mannequin => format!("{f_low}_0{phalanx}_{s_low}"),
        RigDialect::Mixamo => format!("mixamorig:{side}Hand{finger}{phalanx}"),
        RigDialect::Anima44 => format!("c_{f_low}{phalanx}.{s_low}"),
        RigDialect::MhxDaz => {
            if f_low == "thumb" {
                format!("thumb.0{phalanx}.{s_cap}")
            } else {
                format!("f_{f_low}.0{phalanx}.{s_cap}")
            }
        }
        RigDialect::Motifect => format!("{side}Hand{finger}{phalanx}"),
        RigDialect::RigifyDef => {
            if f_low == "thumb" {
                format!("DEF-thumb.0{phalanx}.{s_cap}")
            } else {
                format!("DEF-f_{f_low}.0{phalanx}.{s_cap}")
            }
        }
    }
}

/// Extracts a [`RigSkeletonBind`] from skin `skin_index` inside a parsed [`LoadedGlbAsset`].
#[must_use]
pub fn rig_bind_from_glb(asset: &LoadedGlbAsset, skin_index: usize) -> Option<RigSkeletonBind> {
    let skin = asset.skins.get(skin_index)?;
    if skin.joints.is_empty() {
        return None;
    }

    let joint_set: BTreeSet<usize> = skin.joints.iter().copied().collect();
    let mut node_to_joint: BTreeMap<usize, usize> = BTreeMap::new();
    for (j_idx, &node_idx) in skin.joints.iter().enumerate() {
        node_to_joint.insert(node_idx, j_idx);
    }

    let raw_names: Vec<String> = skin
        .joints
        .iter()
        .map(|&n_idx| {
            asset
                .nodes
                .get(n_idx)
                .and_then(|n| n.name.clone())
                .unwrap_or_else(|| format!("Joint_{n_idx}"))
        })
        .collect();
    let name_refs: Vec<&str> = raw_names.iter().map(String::as_str).collect();
    let dialect = detect_rig_dialect(&name_refs);

    let world_mats = asset.compute_node_world_matrices();
    let mut joints = Vec::with_capacity(skin.joints.len());

    for (j_idx, &node_idx) in skin.joints.iter().enumerate() {
        let mut cursor = asset.nodes.get(node_idx).and_then(|n| n.parent);
        let mut parent_joint = None;
        let mut hops = 0usize;
        while let Some(p_node) = cursor {
            if hops >= asset.nodes.len() {
                break;
            }
            hops += 1;
            if joint_set.contains(&p_node) {
                parent_joint = node_to_joint.get(&p_node).copied();
                break;
            }
            cursor = asset.nodes.get(p_node).and_then(|n| n.parent);
        }

        let world_mat = world_mats.get(node_idx).copied().unwrap_or(Mat4::IDENTITY);
        let (_, world_rot, world_pos) = world_mat.to_scale_rotation_translation();
        let world_rot = safe_normalize_quat(world_rot);
        let (trans, rot) = match parent_joint {
            Some(pj) => {
                let p_node = skin.joints[pj];
                let p_world = world_mats.get(p_node).copied().unwrap_or(Mat4::IDENTITY);
                let (_, p_rot, p_pos) = p_world.to_scale_rotation_translation();
                let p_rot = safe_normalize_quat(p_rot);
                (
                    p_rot.inverse() * (world_pos - p_pos),
                    p_rot.inverse() * world_rot,
                )
            }
            None => (world_pos, world_rot),
        };
        let name = raw_names[j_idx].clone();
        let canonical = resolve_canonical_bone(&name, dialect);

        joints.push(BindJoint {
            name,
            canonical,
            parent: parent_joint,
            local_translation: trans,
            local_rotation: safe_normalize_quat(rot),
        });
    }

    let mut bind = RigSkeletonBind {
        dialect,
        stance: BindStance::TPose,
        height_meters: 1.75,
        joints,
    };

    // Infer stance from upper arm elevation if both shoulder and elbow are present.
    let world = bind.world_transforms(&bind.local_rotations(), None);
    if let (Some(ua), Some(la)) = (
        bind.find_by_canonical(CanonicalBone::LeftUpperArm),
        bind.find_by_canonical(CanonicalBone::LeftLowerArm),
    ) {
        let dir = (world[la].0 - world[ua].0).normalize_or_zero();
        if dir.y < -0.35 {
            bind.stance = BindStance::APose45;
        }
    }
    // Estimate height from pelvis/leg or head if present.
    if let (Some(head), Some(foot)) = (
        bind.find_by_canonical(CanonicalBone::Head),
        bind.find_by_canonical(CanonicalBone::LeftFoot),
    ) {
        let est = ((world[head].0.y - world[foot].0.y) / 0.856).max(0.5);
        if est.is_finite() {
            bind.height_meters = est;
        }
    }

    Some(bind)
}

/// Strips studio/rig namespaces (`|`, `:`, and `mixamorig` prefixes) without allocation.
///
/// Examples:
/// - `"XM3_Prod_3F_1128:LeftFoot"` -> `"LeftFoot"`
/// - `"Armature|mixamorig:Hips"` -> `"Hips"`
/// - `"mixamorigHips"` -> `"Hips"`
/// - `"mixamorig_LeftUpLeg"` -> `"LeftUpLeg"`
/// - `"DEF-thigh.L"` -> `"DEF-thigh.L"`
#[must_use]
pub fn strip_bone_namespace(raw: &str) -> &str {
    let after_pipe = match raw.rfind('|') {
        Some(idx) => &raw[idx + 1..],
        None => raw,
    };
    let after_colon = match after_pipe.rfind(':') {
        Some(idx) => &after_pipe[idx + 1..],
        None => after_pipe,
    };
    // Strip Three.js sanitized `mixamorig...` prefix while guarding against empty result.
    let bytes = after_colon.as_bytes();
    if bytes.len() > 9 && after_colon[..9].eq_ignore_ascii_case("mixamorig") {
        let mut rest = &after_colon[9..];
        if let Some(after_sep) = rest.strip_prefix('_').or_else(|| rest.strip_prefix(':')) {
            rest = after_sep;
        }
        if !rest.is_empty() {
            return rest;
        }
    }
    after_colon
}

fn strip_blender_dup_suffix(s: &str) -> &str {
    // Only strip trailing `.NNN` when it is NOT a Rigify spine/finger `.001..006` / `.01` token.
    if let Some((stem, suf)) = s.rsplit_once('.')
        && suf.len() == 3
        && suf.bytes().all(|b| b.is_ascii_digit())
        && !stem.eq_ignore_ascii_case("DEF-spine")
    {
        return stem;
    }
    s
}

/// Auto-detects the most likely [`RigDialect`] from a skeleton's bone names.
#[must_use]
pub fn detect_rig_dialect(bone_names: &[&str]) -> RigDialect {
    let mut scores = [0i32; 6]; // [Ue5, Mixamo, Anima44, MhxDaz, Motifect, RigifyDef]
    let mut saw_upleg = false;
    let mut saw_shin_motifect = false;

    for &raw in bone_names {
        let stripped = strip_bone_namespace(raw);
        let lower_raw = raw.to_ascii_lowercase();
        let lower = stripped.to_ascii_lowercase();
        let clean: String = lower
            .chars()
            .filter(|c| c.is_ascii_alphanumeric())
            .collect();

        if lower_raw.contains("mixamorig") {
            scores[1] += 4;
        }

        // Motifect distinctive cues (`LeftShin`, `RightShin`, `Chest`, `Neck1`, `Neck2`)
        if matches!(lower.as_str(), "leftshin" | "rightshin") {
            scores[4] += 15;
            saw_shin_motifect = true;
        } else if matches!(lower.as_str(), "chest" | "neck1" | "neck2") {
            scores[4] += 3;
        }

        // Rigify DEF cues (`DEF-spine`, `DEF-thigh.L`, `DEF-upper_arm.L`, etc.)
        if lower.starts_with("def-")
            || clean.starts_with("defspine")
            || clean.starts_with("defthigh")
            || clean.starts_with("defupperarm")
        {
            scores[5] += 10;
        }

        // MHX / Daz cues (`.bend.`, `hand0`, `chest-1`, `f_index`, `hip` + `shin.L`)
        if lower.contains("upper_arm.bend")
            || lower.contains("upper_armbend")
            || lower.contains("forearm.bend")
            || lower.contains("forearmbend")
            || lower.contains("thigh.bend")
            || lower.contains("thighbend")
            || lower.starts_with("hand0")
            || lower == "chest-1"
            || lower.starts_with("f_index")
            || lower.starts_with("shin.")
            || clean == "shinl"
            || clean == "shinr"
            || lower == "hip"
        {
            scores[3] += 10;
        }

        // Anima44 cues (`_stretch`, `.x`, `c_index1`, `eyes_ref`, `toes_01`)
        if lower.contains("arm_stretch")
            || lower.contains("forearm_stretch")
            || lower.contains("thigh_stretch")
            || lower.contains("leg_stretch")
            || lower.ends_with(".x")
            || matches!(
                clean.as_str(),
                "spine01x"
                    | "spine02x"
                    | "spine03x"
                    | "neckx"
                    | "headx"
                    | "rootx"
                    | "eyesrefx"
                    | "jawrefx"
            )
            || lower.starts_with("c_index")
            || lower.starts_with("c_middle")
            || lower.starts_with("c_thumb")
            || lower.starts_with("toes_01")
        {
            scores[2] += 10;
        }

        // UE5 Mannequin cues (`thigh_l`, `calf_l`, `ball_l`, `upperarm_l`, `spine_04`, `spine_05`, `neck_01`)
        if matches!(
            lower.as_str(),
            "thigh_l"
                | "thigh_r"
                | "calf_l"
                | "calf_r"
                | "ball_l"
                | "ball_r"
                | "upperarm_l"
                | "upperarm_r"
                | "lowerarm_l"
                | "lowerarm_r"
                | "clavicle_l"
                | "clavicle_r"
                | "spine_04"
                | "spine_05"
                | "neck_01"
                | "neck_02"
        ) {
            scores[0] += 10;
        }

        // Mixamo cues (`LeftUpLeg`, `LeftForeArm`, `LeftHandIndex1`, `Hips`, `LeftToeBase`)
        if matches!(lower.as_str(), "leftupleg" | "rightupleg") {
            scores[1] += 15;
            saw_upleg = true;
        } else if matches!(
            lower.as_str(),
            "hips" | "leftforearm" | "rightforearm" | "lefttoebase" | "righttoebase"
        ) || lower.starts_with("lefthandindex")
            || lower.starts_with("righthandindex")
        {
            scores[1] += 3;
        }
    }

    if saw_shin_motifect && !saw_upleg {
        return RigDialect::Motifect;
    }

    let order = [
        RigDialect::Ue5Mannequin,
        RigDialect::Mixamo,
        RigDialect::Anima44,
        RigDialect::MhxDaz,
        RigDialect::Motifect,
        RigDialect::RigifyDef,
    ];
    let mut best_idx = 1usize; // Default to Mixamo on tie/empty
    let mut best_score = i32::MIN;
    for (idx, &score) in scores.iter().enumerate() {
        if score > best_score {
            best_score = score;
            best_idx = idx;
        }
    }
    if best_score <= 0 {
        RigDialect::Mixamo
    } else {
        order[best_idx]
    }
}

/// Resolves a raw bone name under a specific [`RigDialect`] to its [`CanonicalBone`].
///
/// Prevents ambiguous suffix collisions (e.g. `LeftLeg` matching `LeftUpLeg`) and
/// distinguishes dialect-specific homonyms (`Mixamo` `LeftLeg` = `LeftCalf` vs.
/// `Motifect` `LeftLeg` = `LeftThigh`).
#[must_use]
pub fn resolve_canonical_bone(raw_name: &str, dialect: RigDialect) -> Option<CanonicalBone> {
    let stripped = strip_bone_namespace(raw_name);
    let trimmed = if dialect == RigDialect::RigifyDef {
        stripped
    } else {
        strip_blender_dup_suffix(stripped)
    };
    let lower = trimmed.to_ascii_lowercase();
    let no_punct: String = lower
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || *c == '_' || *c == '-')
        .collect();

    match dialect {
        RigDialect::Ue5Mannequin => resolve_ue5(&lower),
        RigDialect::Mixamo => resolve_mixamo(&lower),
        RigDialect::Anima44 => resolve_anima44(&lower, &no_punct),
        RigDialect::MhxDaz => resolve_mhx_daz(&no_punct),
        RigDialect::Motifect => resolve_motifect(&lower),
        RigDialect::RigifyDef => resolve_rigify_def(&no_punct),
    }
}

fn resolve_ue5(lower: &str) -> Option<CanonicalBone> {
    match lower {
        "pelvis" => Some(CanonicalBone::Pelvis),
        "spine_01" => Some(CanonicalBone::Spine01),
        "spine_02" => Some(CanonicalBone::Spine02),
        "spine_03" => Some(CanonicalBone::Spine03),
        "spine_04" | "spine_05" => Some(CanonicalBone::Spine04),
        "neck_01" => Some(CanonicalBone::Neck),
        "neck_02" => Some(CanonicalBone::Neck02),
        "head" => Some(CanonicalBone::Head),
        "clavicle_l" => Some(CanonicalBone::LeftClavicle),
        "upperarm_l" => Some(CanonicalBone::LeftUpperArm),
        "lowerarm_l" => Some(CanonicalBone::LeftLowerArm),
        "hand_l" => Some(CanonicalBone::LeftHand),
        "clavicle_r" => Some(CanonicalBone::RightClavicle),
        "upperarm_r" => Some(CanonicalBone::RightUpperArm),
        "lowerarm_r" => Some(CanonicalBone::RightLowerArm),
        "hand_r" => Some(CanonicalBone::RightHand),
        "thigh_l" => Some(CanonicalBone::LeftThigh),
        "calf_l" => Some(CanonicalBone::LeftCalf),
        "foot_l" => Some(CanonicalBone::LeftFoot),
        "ball_l" => Some(CanonicalBone::LeftToe),
        "thigh_r" => Some(CanonicalBone::RightThigh),
        "calf_r" => Some(CanonicalBone::RightCalf),
        "foot_r" => Some(CanonicalBone::RightFoot),
        "ball_r" => Some(CanonicalBone::RightToe),
        "thumb_01_l" => Some(CanonicalBone::LeftThumb1),
        "thumb_02_l" => Some(CanonicalBone::LeftThumb2),
        "thumb_03_l" => Some(CanonicalBone::LeftThumb3),
        "index_01_l" => Some(CanonicalBone::LeftIndex1),
        "index_02_l" => Some(CanonicalBone::LeftIndex2),
        "index_03_l" => Some(CanonicalBone::LeftIndex3),
        "middle_01_l" => Some(CanonicalBone::LeftMiddle1),
        "middle_02_l" => Some(CanonicalBone::LeftMiddle2),
        "middle_03_l" => Some(CanonicalBone::LeftMiddle3),
        "ring_01_l" => Some(CanonicalBone::LeftRing1),
        "ring_02_l" => Some(CanonicalBone::LeftRing2),
        "ring_03_l" => Some(CanonicalBone::LeftRing3),
        "pinky_01_l" => Some(CanonicalBone::LeftPinky1),
        "pinky_02_l" => Some(CanonicalBone::LeftPinky2),
        "pinky_03_l" => Some(CanonicalBone::LeftPinky3),
        "thumb_01_r" => Some(CanonicalBone::RightThumb1),
        "thumb_02_r" => Some(CanonicalBone::RightThumb2),
        "thumb_03_r" => Some(CanonicalBone::RightThumb3),
        "index_01_r" => Some(CanonicalBone::RightIndex1),
        "index_02_r" => Some(CanonicalBone::RightIndex2),
        "index_03_r" => Some(CanonicalBone::RightIndex3),
        "middle_01_r" => Some(CanonicalBone::RightMiddle1),
        "middle_02_r" => Some(CanonicalBone::RightMiddle2),
        "middle_03_r" => Some(CanonicalBone::RightMiddle3),
        "ring_01_r" => Some(CanonicalBone::RightRing1),
        "ring_02_r" => Some(CanonicalBone::RightRing2),
        "ring_03_r" => Some(CanonicalBone::RightRing3),
        "pinky_01_r" => Some(CanonicalBone::RightPinky1),
        "pinky_02_r" => Some(CanonicalBone::RightPinky2),
        "pinky_03_r" => Some(CanonicalBone::RightPinky3),
        _ => None,
    }
}

fn resolve_mixamo(lower: &str) -> Option<CanonicalBone> {
    match lower {
        "hips" => Some(CanonicalBone::Pelvis),
        "spine" => Some(CanonicalBone::Spine01),
        "spine1" => Some(CanonicalBone::Spine02),
        "spine2" => Some(CanonicalBone::Spine03),
        "spine3" => Some(CanonicalBone::Spine04),
        "neck" => Some(CanonicalBone::Neck),
        "neck1" => Some(CanonicalBone::Neck02),
        "head" => Some(CanonicalBone::Head),
        "leftshoulder" => Some(CanonicalBone::LeftClavicle),
        "leftarm" => Some(CanonicalBone::LeftUpperArm),
        "leftforearm" => Some(CanonicalBone::LeftLowerArm),
        "lefthand" => Some(CanonicalBone::LeftHand),
        "rightshoulder" => Some(CanonicalBone::RightClavicle),
        "rightarm" => Some(CanonicalBone::RightUpperArm),
        "rightforearm" => Some(CanonicalBone::RightLowerArm),
        "righthand" => Some(CanonicalBone::RightHand),
        "leftupleg" => Some(CanonicalBone::LeftThigh),
        "leftleg" => Some(CanonicalBone::LeftCalf),
        "leftfoot" => Some(CanonicalBone::LeftFoot),
        "lefttoebase" => Some(CanonicalBone::LeftToe),
        "rightupleg" => Some(CanonicalBone::RightThigh),
        "rightleg" => Some(CanonicalBone::RightCalf),
        "rightfoot" => Some(CanonicalBone::RightFoot),
        "righttoebase" => Some(CanonicalBone::RightToe),
        "lefthandthumb1" => Some(CanonicalBone::LeftThumb1),
        "lefthandthumb2" => Some(CanonicalBone::LeftThumb2),
        "lefthandthumb3" => Some(CanonicalBone::LeftThumb3),
        "lefthandindex1" => Some(CanonicalBone::LeftIndex1),
        "lefthandindex2" => Some(CanonicalBone::LeftIndex2),
        "lefthandindex3" => Some(CanonicalBone::LeftIndex3),
        "lefthandmiddle1" => Some(CanonicalBone::LeftMiddle1),
        "lefthandmiddle2" => Some(CanonicalBone::LeftMiddle2),
        "lefthandmiddle3" => Some(CanonicalBone::LeftMiddle3),
        "lefthandring1" => Some(CanonicalBone::LeftRing1),
        "lefthandring2" => Some(CanonicalBone::LeftRing2),
        "lefthandring3" => Some(CanonicalBone::LeftRing3),
        "lefthandpinky1" => Some(CanonicalBone::LeftPinky1),
        "lefthandpinky2" => Some(CanonicalBone::LeftPinky2),
        "lefthandpinky3" => Some(CanonicalBone::LeftPinky3),
        "righthandthumb1" => Some(CanonicalBone::RightThumb1),
        "righthandthumb2" => Some(CanonicalBone::RightThumb2),
        "righthandthumb3" => Some(CanonicalBone::RightThumb3),
        "righthandindex1" => Some(CanonicalBone::RightIndex1),
        "righthandindex2" => Some(CanonicalBone::RightIndex2),
        "righthandindex3" => Some(CanonicalBone::RightIndex3),
        "righthandmiddle1" => Some(CanonicalBone::RightMiddle1),
        "righthandmiddle2" => Some(CanonicalBone::RightMiddle2),
        "righthandmiddle3" => Some(CanonicalBone::RightMiddle3),
        "righthandring1" => Some(CanonicalBone::RightRing1),
        "righthandring2" => Some(CanonicalBone::RightRing2),
        "righthandring3" => Some(CanonicalBone::RightRing3),
        "righthandpinky1" => Some(CanonicalBone::RightPinky1),
        "righthandpinky2" => Some(CanonicalBone::RightPinky2),
        "righthandpinky3" => Some(CanonicalBone::RightPinky3),
        _ => None,
    }
}

fn resolve_anima44(lower: &str, no_punct: &str) -> Option<CanonicalBone> {
    let exact = match no_punct {
        "pelvis" | "rootx" => Some(CanonicalBone::Pelvis),
        "spine_01x" => Some(CanonicalBone::Spine01),
        "spine_02x" => Some(CanonicalBone::Spine02),
        "spine_03x" => Some(CanonicalBone::Spine03),
        "neckx" => Some(CanonicalBone::Neck),
        "headx" => Some(CanonicalBone::Head),
        "shoulderl" => Some(CanonicalBone::LeftClavicle),
        "arm_stretchl" => Some(CanonicalBone::LeftUpperArm),
        "forearm_stretchl" => Some(CanonicalBone::LeftLowerArm),
        "handl" => Some(CanonicalBone::LeftHand),
        "shoulderr" => Some(CanonicalBone::RightClavicle),
        "arm_stretchr" => Some(CanonicalBone::RightUpperArm),
        "forearm_stretchr" => Some(CanonicalBone::RightLowerArm),
        "handr" => Some(CanonicalBone::RightHand),
        "thigh_stretchl" => Some(CanonicalBone::LeftThigh),
        "leg_stretchl" => Some(CanonicalBone::LeftCalf),
        "footl" => Some(CanonicalBone::LeftFoot),
        "toes_01l" => Some(CanonicalBone::LeftToe),
        "thigh_stretchr" => Some(CanonicalBone::RightThigh),
        "leg_stretchr" => Some(CanonicalBone::RightCalf),
        "footr" => Some(CanonicalBone::RightFoot),
        "toes_01r" => Some(CanonicalBone::RightToe),
        "c_thumb1l" => Some(CanonicalBone::LeftThumb1),
        "c_thumb2l" => Some(CanonicalBone::LeftThumb2),
        "c_thumb3l" => Some(CanonicalBone::LeftThumb3),
        "c_index1l" => Some(CanonicalBone::LeftIndex1),
        "c_index2l" => Some(CanonicalBone::LeftIndex2),
        "c_index3l" => Some(CanonicalBone::LeftIndex3),
        "c_middle1l" => Some(CanonicalBone::LeftMiddle1),
        "c_middle2l" => Some(CanonicalBone::LeftMiddle2),
        "c_middle3l" => Some(CanonicalBone::LeftMiddle3),
        "c_ring1l" => Some(CanonicalBone::LeftRing1),
        "c_ring2l" => Some(CanonicalBone::LeftRing2),
        "c_ring3l" => Some(CanonicalBone::LeftRing3),
        "c_pinky1l" => Some(CanonicalBone::LeftPinky1),
        "c_pinky2l" => Some(CanonicalBone::LeftPinky2),
        "c_pinky3l" => Some(CanonicalBone::LeftPinky3),
        "c_thumb1r" => Some(CanonicalBone::RightThumb1),
        "c_thumb2r" => Some(CanonicalBone::RightThumb2),
        "c_thumb3r" => Some(CanonicalBone::RightThumb3),
        "c_index1r" => Some(CanonicalBone::RightIndex1),
        "c_index2r" => Some(CanonicalBone::RightIndex2),
        "c_index3r" => Some(CanonicalBone::RightIndex3),
        "c_middle1r" => Some(CanonicalBone::RightMiddle1),
        "c_middle2r" => Some(CanonicalBone::RightMiddle2),
        "c_middle3r" => Some(CanonicalBone::RightMiddle3),
        "c_ring1r" => Some(CanonicalBone::RightRing1),
        "c_ring2r" => Some(CanonicalBone::RightRing2),
        "c_ring3r" => Some(CanonicalBone::RightRing3),
        "c_pinky1r" => Some(CanonicalBone::RightPinky1),
        "c_pinky2r" => Some(CanonicalBone::RightPinky2),
        "c_pinky3r" => Some(CanonicalBone::RightPinky3),
        _ => None,
    };
    if exact.is_some() {
        return exact;
    }
    // Strip trailing GLB export index suffix (e.g. `arm_stretchl_014`) only if exact didn't match.
    if let Some((head, tail)) = lower.rsplit_once('_')
        && tail.len() >= 2
        && tail.bytes().all(|b| b.is_ascii_digit())
    {
        let head_clean: String = head
            .chars()
            .filter(|c| c.is_ascii_alphanumeric() || *c == '_' || *c == '-')
            .collect();
        if head_clean != no_punct {
            return resolve_anima44(head, &head_clean);
        }
    }
    None
}

fn resolve_mhx_daz(no_punct: &str) -> Option<CanonicalBone> {
    let key = no_punct.strip_prefix("def-").unwrap_or(no_punct);
    match key {
        "hip" | "pelvis" => Some(CanonicalBone::Pelvis),
        "spine" => Some(CanonicalBone::Spine01),
        "spine-1" | "spine1" => Some(CanonicalBone::Spine02),
        "chest" => Some(CanonicalBone::Spine03),
        "chest-1" | "chest1" => Some(CanonicalBone::Spine04),
        "neck" => Some(CanonicalBone::Neck),
        "neck-1" | "neck1" | "neck2" => Some(CanonicalBone::Neck02),
        "head" => Some(CanonicalBone::Head),
        "claviclel" => Some(CanonicalBone::LeftClavicle),
        "upper_armbendl" | "upper_arml" => Some(CanonicalBone::LeftUpperArm),
        "forearmbendl" | "forearml" => Some(CanonicalBone::LeftLowerArm),
        "hand0l" | "handl" => Some(CanonicalBone::LeftHand),
        "clavicler" => Some(CanonicalBone::RightClavicle),
        "upper_armbendr" | "upper_armr" => Some(CanonicalBone::RightUpperArm),
        "forearmbendr" | "forearmr" => Some(CanonicalBone::RightLowerArm),
        "hand0r" | "handr" => Some(CanonicalBone::RightHand),
        "thighbendl" | "thighl" => Some(CanonicalBone::LeftThigh),
        "shinl" | "shinbendl" => Some(CanonicalBone::LeftCalf),
        "footl" => Some(CanonicalBone::LeftFoot),
        "toel" | "l_toes" => Some(CanonicalBone::LeftToe),
        "thighbendr" | "thighr" => Some(CanonicalBone::RightThigh),
        "shinr" | "shinbendr" => Some(CanonicalBone::RightCalf),
        "footr" => Some(CanonicalBone::RightFoot),
        "toer" | "r_toes" => Some(CanonicalBone::RightToe),
        "thumb01l" => Some(CanonicalBone::LeftThumb1),
        "thumb02l" => Some(CanonicalBone::LeftThumb2),
        "thumb03l" => Some(CanonicalBone::LeftThumb3),
        "f_index01l" => Some(CanonicalBone::LeftIndex1),
        "f_index02l" => Some(CanonicalBone::LeftIndex2),
        "f_index03l" => Some(CanonicalBone::LeftIndex3),
        "f_middle01l" => Some(CanonicalBone::LeftMiddle1),
        "f_middle02l" => Some(CanonicalBone::LeftMiddle2),
        "f_middle03l" => Some(CanonicalBone::LeftMiddle3),
        "f_ring01l" => Some(CanonicalBone::LeftRing1),
        "f_ring02l" => Some(CanonicalBone::LeftRing2),
        "f_ring03l" => Some(CanonicalBone::LeftRing3),
        "f_pinky01l" => Some(CanonicalBone::LeftPinky1),
        "f_pinky02l" => Some(CanonicalBone::LeftPinky2),
        "f_pinky03l" => Some(CanonicalBone::LeftPinky3),
        "thumb01r" => Some(CanonicalBone::RightThumb1),
        "thumb02r" => Some(CanonicalBone::RightThumb2),
        "thumb03r" => Some(CanonicalBone::RightThumb3),
        "f_index01r" => Some(CanonicalBone::RightIndex1),
        "f_index02r" => Some(CanonicalBone::RightIndex2),
        "f_index03r" => Some(CanonicalBone::RightIndex3),
        "f_middle01r" => Some(CanonicalBone::RightMiddle1),
        "f_middle02r" => Some(CanonicalBone::RightMiddle2),
        "f_middle03r" => Some(CanonicalBone::RightMiddle3),
        "f_ring01r" => Some(CanonicalBone::RightRing1),
        "f_ring02r" => Some(CanonicalBone::RightRing2),
        "f_ring03r" => Some(CanonicalBone::RightRing3),
        "f_pinky01r" => Some(CanonicalBone::RightPinky1),
        "f_pinky02r" => Some(CanonicalBone::RightPinky2),
        "f_pinky03r" => Some(CanonicalBone::RightPinky3),
        // Split twist bones (`upper_arm.twist.L`, etc.) stay unmapped (`None`).
        _ => None,
    }
}

fn resolve_motifect(lower: &str) -> Option<CanonicalBone> {
    match lower {
        "hips" | "pelvis" | "root" => Some(CanonicalBone::Pelvis),
        "spine1" => Some(CanonicalBone::Spine01),
        "spine2" => Some(CanonicalBone::Spine02),
        "chest" => Some(CanonicalBone::Spine03),
        "neck1" => Some(CanonicalBone::Neck),
        "neck2" => Some(CanonicalBone::Neck02),
        "head" => Some(CanonicalBone::Head),
        "leftshoulder" => Some(CanonicalBone::LeftClavicle),
        "leftarm" => Some(CanonicalBone::LeftUpperArm),
        "leftforearm" => Some(CanonicalBone::LeftLowerArm),
        "lefthand" => Some(CanonicalBone::LeftHand),
        "rightshoulder" => Some(CanonicalBone::RightClavicle),
        "rightarm" => Some(CanonicalBone::RightUpperArm),
        "rightforearm" => Some(CanonicalBone::RightLowerArm),
        "righthand" => Some(CanonicalBone::RightHand),
        // Motifect calls the thigh `LeftLeg` and the calf `LeftShin`.
        "leftleg" => Some(CanonicalBone::LeftThigh),
        "leftshin" => Some(CanonicalBone::LeftCalf),
        "leftfoot" => Some(CanonicalBone::LeftFoot),
        "lefttoebase" => Some(CanonicalBone::LeftToe),
        "rightleg" => Some(CanonicalBone::RightThigh),
        "rightshin" => Some(CanonicalBone::RightCalf),
        "rightfoot" => Some(CanonicalBone::RightFoot),
        "righttoebase" => Some(CanonicalBone::RightToe),
        "lefthandthumb1" => Some(CanonicalBone::LeftThumb1),
        "lefthandthumb2" => Some(CanonicalBone::LeftThumb2),
        "lefthandthumb3" => Some(CanonicalBone::LeftThumb3),
        "lefthandindex1" => Some(CanonicalBone::LeftIndex1),
        "lefthandindex2" => Some(CanonicalBone::LeftIndex2),
        "lefthandindex3" => Some(CanonicalBone::LeftIndex3),
        "lefthandmiddle1" => Some(CanonicalBone::LeftMiddle1),
        "lefthandmiddle2" => Some(CanonicalBone::LeftMiddle2),
        "lefthandmiddle3" => Some(CanonicalBone::LeftMiddle3),
        "lefthandring1" => Some(CanonicalBone::LeftRing1),
        "lefthandring2" => Some(CanonicalBone::LeftRing2),
        "lefthandring3" => Some(CanonicalBone::LeftRing3),
        "lefthandpinky1" => Some(CanonicalBone::LeftPinky1),
        "lefthandpinky2" => Some(CanonicalBone::LeftPinky2),
        "lefthandpinky3" => Some(CanonicalBone::LeftPinky3),
        "righthandthumb1" => Some(CanonicalBone::RightThumb1),
        "righthandthumb2" => Some(CanonicalBone::RightThumb2),
        "righthandthumb3" => Some(CanonicalBone::RightThumb3),
        "righthandindex1" => Some(CanonicalBone::RightIndex1),
        "righthandindex2" => Some(CanonicalBone::RightIndex2),
        "righthandindex3" => Some(CanonicalBone::RightIndex3),
        "righthandmiddle1" => Some(CanonicalBone::RightMiddle1),
        "righthandmiddle2" => Some(CanonicalBone::RightMiddle2),
        "righthandmiddle3" => Some(CanonicalBone::RightMiddle3),
        "righthandring1" => Some(CanonicalBone::RightRing1),
        "righthandring2" => Some(CanonicalBone::RightRing2),
        "righthandring3" => Some(CanonicalBone::RightRing3),
        "righthandpinky1" => Some(CanonicalBone::RightPinky1),
        "righthandpinky2" => Some(CanonicalBone::RightPinky2),
        "righthandpinky3" => Some(CanonicalBone::RightPinky3),
        _ => None,
    }
}

fn resolve_rigify_def(no_punct: &str) -> Option<CanonicalBone> {
    let key = no_punct
        .strip_prefix("def-")
        .or_else(|| no_punct.strip_prefix("def"))
        .unwrap_or(no_punct);
    match key {
        "spine" => Some(CanonicalBone::Pelvis),
        "spine001" => Some(CanonicalBone::Spine01),
        "spine002" => Some(CanonicalBone::Spine02),
        "spine003" | "chest" => Some(CanonicalBone::Spine03),
        "spine004" | "neck" => Some(CanonicalBone::Neck),
        "spine005" => Some(CanonicalBone::Neck02),
        "spine006" | "head" => Some(CanonicalBone::Head),
        "shoulderl" => Some(CanonicalBone::LeftClavicle),
        "upper_arml" => Some(CanonicalBone::LeftUpperArm),
        "forearml" => Some(CanonicalBone::LeftLowerArm),
        "handl" => Some(CanonicalBone::LeftHand),
        "shoulderr" => Some(CanonicalBone::RightClavicle),
        "upper_armr" => Some(CanonicalBone::RightUpperArm),
        "forearmr" => Some(CanonicalBone::RightLowerArm),
        "handr" => Some(CanonicalBone::RightHand),
        "thighl" => Some(CanonicalBone::LeftThigh),
        "shinl" => Some(CanonicalBone::LeftCalf),
        "footl" => Some(CanonicalBone::LeftFoot),
        "toel" => Some(CanonicalBone::LeftToe),
        "thighr" => Some(CanonicalBone::RightThigh),
        "shinr" => Some(CanonicalBone::RightCalf),
        "footr" => Some(CanonicalBone::RightFoot),
        "toer" => Some(CanonicalBone::RightToe),
        "thumb01l" => Some(CanonicalBone::LeftThumb1),
        "thumb02l" => Some(CanonicalBone::LeftThumb2),
        "thumb03l" => Some(CanonicalBone::LeftThumb3),
        "f_index01l" => Some(CanonicalBone::LeftIndex1),
        "f_index02l" => Some(CanonicalBone::LeftIndex2),
        "f_index03l" => Some(CanonicalBone::LeftIndex3),
        "f_middle01l" => Some(CanonicalBone::LeftMiddle1),
        "f_middle02l" => Some(CanonicalBone::LeftMiddle2),
        "f_middle03l" => Some(CanonicalBone::LeftMiddle3),
        "f_ring01l" => Some(CanonicalBone::LeftRing1),
        "f_ring02l" => Some(CanonicalBone::LeftRing2),
        "f_ring03l" => Some(CanonicalBone::LeftRing3),
        "f_pinky01l" => Some(CanonicalBone::LeftPinky1),
        "f_pinky02l" => Some(CanonicalBone::LeftPinky2),
        "f_pinky03l" => Some(CanonicalBone::LeftPinky3),
        "thumb01r" => Some(CanonicalBone::RightThumb1),
        "thumb02r" => Some(CanonicalBone::RightThumb2),
        "thumb03r" => Some(CanonicalBone::RightThumb3),
        "f_index01r" => Some(CanonicalBone::RightIndex1),
        "f_index02r" => Some(CanonicalBone::RightIndex2),
        "f_index03r" => Some(CanonicalBone::RightIndex3),
        "f_middle01r" => Some(CanonicalBone::RightMiddle1),
        "f_middle02r" => Some(CanonicalBone::RightMiddle2),
        "f_middle03r" => Some(CanonicalBone::RightMiddle3),
        "f_ring01r" => Some(CanonicalBone::RightRing1),
        "f_ring02r" => Some(CanonicalBone::RightRing2),
        "f_ring03r" => Some(CanonicalBone::RightRing3),
        "f_pinky01r" => Some(CanonicalBone::RightPinky1),
        "f_pinky02r" => Some(CanonicalBone::RightPinky2),
        "f_pinky03r" => Some(CanonicalBone::RightPinky3),
        _ => None,
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct TargetRetargetLink {
    src_joint: usize,
    #[serde(with = "serde_quat")]
    bind_offset: Quat,
}

/// Output of [`OwnSkinRetargeter::retarget_pose`] for one frame.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RetargetedPose {
    /// Target local joint rotations in `target_bind.joints` order (all unit-length).
    #[serde(with = "serde_quat_vec")]
    pub local_rotations: Vec<Quat>,
    /// Proportionally scaled pelvis/hips translation in target space.
    #[serde(with = "serde_vec3")]
    pub hips_translation: Vec3,
    /// Composed target world rotations in `target_bind.joints` order.
    #[serde(with = "serde_quat_vec")]
    pub world_rotations: Vec<Quat>,
}

/// Clean-room bind-calibrated cross-rig retargeter (`suprasurfer/game/src/game/OwnSkin.js`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct OwnSkinRetargeter {
    src_topo: Vec<usize>,
    src_parents: Vec<Option<usize>>,
    #[serde(with = "serde_quat_vec")]
    src_bind_local_rotations: Vec<Quat>,
    dst_topo: Vec<usize>,
    dst_parents: Vec<Option<usize>>,
    #[serde(with = "serde_quat_vec")]
    dst_bind_local_rotations: Vec<Quat>,
    target_links: Vec<Option<TargetRetargetLink>>,
    #[serde(with = "serde_vec3")]
    src_hips_bind_pos: Vec3,
    #[serde(with = "serde_vec3")]
    dst_hips_bind_pos: Vec3,
    leg_length_scale: f32,
}

impl OwnSkinRetargeter {
    /// Calibrates bind-pose world rotation offsets $O_j = W_{\text{src},b}^{-1} \cdot W_{\text{dst},j}$,
    /// multi-bone spine/neck folding & splitting, and `leg_length_scale = dst_leg_len / src_leg_len`.
    #[must_use]
    pub fn calibrate(source_bind: &RigSkeletonBind, target_bind: &RigSkeletonBind) -> Self {
        let src_topo = topological_joint_order(&source_bind.joints);
        let dst_topo = topological_joint_order(&target_bind.joints);

        let src_bind_local_rotations = source_bind.local_rotations();
        let dst_bind_local_rotations = target_bind.local_rotations();

        let src_world = source_bind.world_transforms(&src_bind_local_rotations, None);
        let dst_world = target_bind.world_transforms(&dst_bind_local_rotations, None);

        let src_parents: Vec<Option<usize>> = source_bind.joints.iter().map(|j| j.parent).collect();
        let dst_parents: Vec<Option<usize>> = target_bind.joints.iter().map(|j| j.parent).collect();

        // Collect canonical -> source index (first match wins for primary joints).
        let mut src_by_canonical: BTreeMap<CanonicalBone, usize> = BTreeMap::new();
        for &idx in &src_topo {
            if let Some(c) = source_bind.joints[idx].canonical {
                src_by_canonical.entry(c).or_insert(idx);
            }
        }

        // Collect ordered spine & neck chains for multi-bone folding/splitting.
        let src_spines: Vec<usize> = src_topo
            .iter()
            .copied()
            .filter(|&i| {
                source_bind.joints[i]
                    .canonical
                    .is_some_and(CanonicalBone::is_spine)
            })
            .collect();
        let dst_spines: Vec<usize> = dst_topo
            .iter()
            .copied()
            .filter(|&i| {
                target_bind.joints[i]
                    .canonical
                    .is_some_and(CanonicalBone::is_spine)
            })
            .collect();

        let src_necks: Vec<usize> = src_topo
            .iter()
            .copied()
            .filter(|&i| {
                source_bind.joints[i]
                    .canonical
                    .is_some_and(CanonicalBone::is_neck)
            })
            .collect();
        let dst_necks: Vec<usize> = dst_topo
            .iter()
            .copied()
            .filter(|&i| {
                target_bind.joints[i]
                    .canonical
                    .is_some_and(CanonicalBone::is_neck)
            })
            .collect();

        let spine_map = map_chain_indices(&src_spines, &dst_spines);
        let neck_map = map_chain_indices(&src_necks, &dst_necks);

        let mut target_links: Vec<Option<TargetRetargetLink>> =
            vec![None; target_bind.joints.len()];
        for dst_idx in 0..target_bind.joints.len() {
            let Some(canon) = target_bind.joints[dst_idx].canonical else {
                continue;
            };
            let src_idx_opt = if canon.is_spine() {
                spine_map
                    .get(&dst_idx)
                    .copied()
                    .or_else(|| src_by_canonical.get(&canon).copied())
            } else if canon.is_neck() {
                neck_map
                    .get(&dst_idx)
                    .copied()
                    .or_else(|| src_by_canonical.get(&canon).copied())
            } else {
                src_by_canonical.get(&canon).copied()
            };

            if let Some(src_idx) = src_idx_opt {
                let w_src = src_world[src_idx].1;
                let w_dst = dst_world[dst_idx].1;
                let offset = (w_src.inverse() * w_dst).normalize();
                target_links[dst_idx] = Some(TargetRetargetLink {
                    src_joint: src_idx,
                    bind_offset: offset,
                });
            }
        }

        let leg_length_scale = match (source_bind.leg_length(), target_bind.leg_length()) {
            (Some(s), Some(d)) if s > 1e-5 => d / s,
            _ => {
                if source_bind.height_meters > 1e-5 {
                    target_bind.height_meters / source_bind.height_meters
                } else {
                    1.0
                }
            }
        };

        Self {
            src_topo,
            src_parents,
            src_bind_local_rotations,
            dst_topo,
            dst_parents,
            dst_bind_local_rotations,
            target_links,
            src_hips_bind_pos: source_bind.root_translation(),
            dst_hips_bind_pos: target_bind.root_translation(),
            leg_length_scale,
        }
    }

    /// Ratio `dst_leg_len / src_leg_len` computed at calibration time.
    #[must_use]
    pub const fn leg_length_scale(&self) -> f32 {
        self.leg_length_scale
    }

    /// Number of target joints actively driven by a source bone.
    #[must_use]
    pub fn mapped_target_joint_count(&self) -> usize {
        self.target_links.iter().filter(|l| l.is_some()).count()
    }

    /// Retargets one source pose (`src_local_rotations`, `src_hips_translation`) into target joint space.
    #[must_use]
    pub fn retarget_pose(
        &self,
        src_local_rotations: &[Quat],
        src_hips_translation: Vec3,
    ) -> RetargetedPose {
        let src_len = self.src_bind_local_rotations.len();
        let mut src_world = vec![Quat::IDENTITY; src_len];
        for &idx in &self.src_topo {
            let q_local = src_local_rotations
                .get(idx)
                .copied()
                .map(safe_normalize_quat)
                .unwrap_or_else(|| safe_normalize_quat(self.src_bind_local_rotations[idx]));
            let p_rot = match self.src_parents[idx] {
                Some(p) if p < src_len && p != idx => src_world[p],
                _ => Quat::IDENTITY,
            };
            src_world[idx] = (p_rot * q_local).normalize();
        }

        let dst_len = self.dst_bind_local_rotations.len();
        let mut dst_local = self.dst_bind_local_rotations.clone();
        let mut dst_world = vec![Quat::IDENTITY; dst_len];

        for &idx in &self.dst_topo {
            let p_rot = match self.dst_parents[idx] {
                Some(p) if p < dst_len && p != idx => dst_world[p],
                _ => Quat::IDENTITY,
            };
            if let Some(link) = &self.target_links[idx] {
                let w_dst = (src_world[link.src_joint] * link.bind_offset).normalize();
                dst_world[idx] = w_dst;
                dst_local[idx] = (p_rot.inverse() * w_dst).normalize();
            } else {
                // Keep unmapped twist/accessory/finger bones at native bind local rotation.
                let q_bind = safe_normalize_quat(self.dst_bind_local_rotations[idx]);
                dst_local[idx] = q_bind;
                dst_world[idx] = (p_rot * q_bind).normalize();
            }
        }

        let hip_delta = src_hips_translation - self.src_hips_bind_pos;
        let hips_translation = self.dst_hips_bind_pos + hip_delta * self.leg_length_scale;

        RetargetedPose {
            local_rotations: dst_local,
            hips_translation,
            world_rotations: dst_world,
        }
    }
}

fn map_chain_indices(src: &[usize], dst: &[usize]) -> BTreeMap<usize, usize> {
    let mut map = BTreeMap::new();
    let m = src.len();
    let n = dst.len();
    if m == 0 || n == 0 {
        return map;
    }
    if m == n {
        for (&d, &s) in dst.iter().zip(src.iter()) {
            map.insert(d, s);
        }
        return map;
    }
    if n == 1 {
        // Folding multi-segment source chain into a single target segment preserves distal cumulative orientation.
        map.insert(dst[0], src[m - 1]);
        return map;
    }
    if m == 3 && n == 5 {
        // Canonical OwnSkin.js UE_MAP spine folding: Spine -> [01,02], Spine1 -> [03], Spine2 -> [04,05].
        let lut = [0usize, 0, 1, 2, 2];
        for (i, &d) in dst.iter().enumerate() {
            map.insert(d, src[lut[i]]);
        }
        return map;
    }
    for (i, &d) in dst.iter().enumerate() {
        let src_pos = ((i * (m - 1) + (n - 1) / 2) / (n - 1)).min(m - 1);
        map.insert(d, src[src_pos]);
    }
    map
}

/// Summary returned by [`prepare_anima_root_correction`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct AnimaRootCorrection {
    /// Basis-squaring rotation applied to the root so the body faces `+Z` with left hip on `+X`.
    #[serde(with = "serde_quat")]
    pub correction_rotation: Quat,
    /// Whether `toes_01.l` was synthesized on `LeftFoot`.
    pub added_left_toe: bool,
    /// Whether `toes_01.r` was synthesized on `RightFoot`.
    pub added_right_toe: bool,
}

/// Computes the basis-squaring quaternion aligning an `Anima44` rig (e.g. `-X` facing with
/// left hip on `+Z`) onto canonical `+Z` facing with left hip on `+X` and `+Y` up, and
/// synthesizes `toes_01.l` / `toes_01.r` leaf joints when absent (`xtricky/src/locomotion/retarget.js`).
///
/// Idempotent: calling twice on the same [`RigSkeletonBind`] produces `Quat::IDENTITY` and adds
/// no duplicate toe leaves on the second call.
pub fn prepare_anima_root_correction(bind: &mut RigSkeletonBind) -> AnimaRootCorrection {
    let world = bind.world_transforms(&bind.local_rotations(), None);
    let mut correction_rotation = Quat::IDENTITY;

    let neck_pos = bind
        .find_by_canonical(CanonicalBone::Neck)
        .or_else(|| bind.find_by_canonical(CanonicalBone::Head))
        .map(|i| world[i].0);
    let pelvis_idx = bind
        .find_by_canonical(CanonicalBone::Pelvis)
        .or_else(|| bind.joints.iter().position(|j| j.parent.is_none()));
    let left_thigh_pos = bind
        .find_by_canonical(CanonicalBone::LeftThigh)
        .map(|i| world[i].0);
    let right_thigh_pos = bind
        .find_by_canonical(CanonicalBone::RightThigh)
        .map(|i| world[i].0);

    if let (Some(neck), Some(p_idx), Some(lt), Some(rt)) =
        (neck_pos, pelvis_idx, left_thigh_pos, right_thigh_pos)
    {
        let pelvis_pos = world[p_idx].0;
        let up = (neck - pelvis_pos).normalize_or_zero();
        let left_raw = lt - rt;
        let left = (left_raw - up * left_raw.dot(up)).normalize_or_zero();
        let forward = left.cross(up).normalize_or_zero();

        if up.length_squared() > 0.5
            && left.length_squared() > 0.5
            && forward.length_squared() > 0.5
        {
            let body_mat = Mat3::from_cols(left, up, forward);
            let q_square = Quat::from_mat3(&body_mat).inverse().normalize();
            if q_square.angle_between(Quat::IDENTITY) > 1e-4 {
                correction_rotation = q_square;
                // Rotate root joint(s) in place around pelvis origin.
                for root in bind.joints.iter_mut().filter(|j| j.parent.is_none()) {
                    root.local_rotation = (q_square * root.local_rotation).normalize();
                }
            }
        }
    }

    let mut added_left_toe = false;
    if bind.find_by_canonical(CanonicalBone::LeftToe).is_none()
        && let Some(foot_idx) = bind.find_by_canonical(CanonicalBone::LeftFoot)
    {
        bind.joints.push(BindJoint {
            name: "toes_01.l".to_owned(),
            canonical: Some(CanonicalBone::LeftToe),
            parent: Some(foot_idx),
            local_translation: ANIMA_TOE_OFFSET_LEFT,
            local_rotation: Quat::IDENTITY,
        });
        added_left_toe = true;
    }

    let mut added_right_toe = false;
    if bind.find_by_canonical(CanonicalBone::RightToe).is_none()
        && let Some(foot_idx) = bind.find_by_canonical(CanonicalBone::RightFoot)
    {
        bind.joints.push(BindJoint {
            name: "toes_01.r".to_owned(),
            canonical: Some(CanonicalBone::RightToe),
            parent: Some(foot_idx),
            local_translation: ANIMA_TOE_OFFSET_RIGHT,
            local_rotation: Quat::IDENTITY,
        });
        added_right_toe = true;
    }

    AnimaRootCorrection {
        correction_rotation,
        added_left_toe,
        added_right_toe,
    }
}

/// Maps an arbitrary raw bone name across supported rigs onto its anatomical [`BodyRegion`].
#[must_use]
pub fn body_region_from_bone_name(raw_name: &str, dialect_hint: Option<RigDialect>) -> BodyRegion {
    if let Some(dialect) = dialect_hint
        && let Some(canon) = resolve_canonical_bone(raw_name, dialect)
    {
        return canon.body_region();
    }

    let n = strip_bone_namespace(raw_name).to_ascii_lowercase();
    if n.contains("hand")
        || n.contains("finger")
        || n.contains("thumb")
        || n.contains("index")
        || n.contains("middle")
        || n.contains("ring")
        || n.contains("pinky")
        || n.starts_with("c_")
    {
        BodyRegion::Hand
    } else if n.contains("forearm")
        || n.contains("lowerarm")
        || n.contains("lower_arm")
        || n.contains("forearm_stretch")
        || n.contains("elbow")
    {
        BodyRegion::ForeArm
    } else if n.contains("shoulder") || n.contains("clavicle") {
        BodyRegion::Shoulder
    } else if n.contains("upperarm")
        || n.contains("upper_arm")
        || n.contains("arm_stretch")
        || n == "leftarm"
        || n == "rightarm"
        || n.starts_with("arm.")
        || n.starts_with("arm_")
    {
        BodyRegion::UpperArm
    } else if n.contains("foot") || n.contains("toe") || n.contains("ball") {
        BodyRegion::Foot
    } else if n.contains("upleg")
        || n.contains("thigh")
        || n.contains("upperleg")
        || n.contains("upper_leg")
        || n.contains("thigh_stretch")
    {
        BodyRegion::Thigh
    } else if n.contains("calf")
        || n.contains("shin")
        || n.contains("lowerleg")
        || n.contains("lower_leg")
        || n.contains("leg_stretch")
        || n == "leftleg"
        || n == "rightleg"
        || n.starts_with("leg.")
        || n.contains("knee")
    {
        BodyRegion::Calf
    } else if n.contains("hips") || n.contains("pelvis") || n == "hip" || n.starts_with("root") {
        BodyRegion::Hips
    } else if n.contains("spine")
        || n.contains("chest")
        || n.contains("torso")
        || n.contains("belly")
        || n.contains("breast")
        || n.contains("abdomen")
    {
        BodyRegion::Torso
    } else if n.contains("neck") || n.contains("head") || n.contains("jaw") || n.contains("eye") {
        BodyRegion::Head
    } else {
        BodyRegion::Other
    }
}

/// Classifies each skinned vertex into the [`BodyRegion`] of its strongest bone weight
/// (`suprasurfer/src/cinema/actors/wardrobe.js`).
#[must_use]
pub fn classify_skinned_vertex_regions(
    joint_indices_4: &[[u16; 4]],
    joint_weights_4: &[[f32; 4]],
    joint_regions: &[BodyRegion],
) -> Vec<BodyRegion> {
    let len = joint_indices_4.len().min(joint_weights_4.len());
    let mut out = Vec::with_capacity(len);

    for v in 0..len {
        let mut best_weight = 0.0_f32;
        let mut best_joint = None;
        for k in 0..4 {
            let w = joint_weights_4[v][k];
            if w > best_weight {
                best_weight = w;
                best_joint = Some(joint_indices_4[v][k] as usize);
            }
        }
        let region = best_joint
            .and_then(|j| joint_regions.get(j).copied())
            .unwrap_or(BodyRegion::Other);
        out.push(region);
    }

    out
}

/// Extracts a fitted garment shell mesh covering triangles whose three vertices all belong to
/// `target_regions`, lifting vertices anisotropically along normals (`1.0 * shell_offset` in XZ,
/// `0.4 * shell_offset` in Y) so garments hug the silhouette cleanly (`wardrobe.js`).
#[must_use]
pub fn extract_garment_shell_mesh(
    positions: &[[f32; 3]],
    normals: &[[f32; 3]],
    indices: &[u32],
    regions: &[BodyRegion],
    target_regions: &[BodyRegion],
    shell_offset: f32,
) -> (Vec<[f32; 3]>, Vec<u32>) {
    let v_count = positions.len().min(regions.len());
    if v_count == 0 || target_regions.is_empty() || indices.len() < 3 {
        return (Vec::new(), Vec::new());
    }

    let mut remap: Vec<Option<u32>> = vec![None; v_count];
    let mut out_positions: Vec<[f32; 3]> = Vec::new();
    let mut out_indices: Vec<u32> = Vec::new();

    for tri in indices.chunks_exact(3) {
        let (a, b, c) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        if a >= v_count || b >= v_count || c >= v_count {
            continue;
        }
        if !target_regions.contains(&regions[a])
            || !target_regions.contains(&regions[b])
            || !target_regions.contains(&regions[c])
        {
            continue;
        }

        for orig in [a, b, c] {
            let new_idx = match remap[orig] {
                Some(idx) => idx,
                None => {
                    let p = positions[orig];
                    let n = normals
                        .get(orig)
                        .copied()
                        .map(|raw| {
                            let v = Vec3::from_array(raw);
                            if v.length_squared() > 1e-12 {
                                v.normalize().to_array()
                            } else {
                                [0.0, 0.0, 0.0]
                            }
                        })
                        .unwrap_or([0.0, 0.0, 0.0]);
                    let lifted = [
                        p[0] + n[0] * shell_offset,
                        p[1] + n[1] * shell_offset * 0.4,
                        p[2] + n[2] * shell_offset,
                    ];
                    let idx = out_positions.len() as u32;
                    out_positions.push(lifted);
                    remap[orig] = Some(idx);
                    idx
                }
            };
            out_indices.push(new_idx);
        }
    }

    (out_positions, out_indices)
}

/// Converted PBR Metallic-Roughness material parameters produced by
/// [`convert_spec_gloss_to_metallic_roughness`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct PbrMetallicRoughnessConverted {
    pub base_color_factor: [f32; 4],
    pub metallic_factor: f32,
    pub roughness_factor: f32,
}

/// Converts legacy `KHR_materials_pbrSpecularGlossiness` parameters to PBR Metallic-Roughness
/// so Sketchfab/Meshy characters do not load blank white (`suprasurfer/game/src/game/riggedchars.js`).
///
/// Handles both dielectric character materials (including Sketchfab assets authored with the
/// spec default `specular_factor = [1, 1, 1]`) and dark-diffuse metallic conductors.
#[must_use]
pub fn convert_spec_gloss_to_metallic_roughness(
    diffuse_factor: [f32; 4],
    specular_factor: [f32; 3],
    glossiness: f32,
) -> PbrMetallicRoughnessConverted {
    let d = [
        diffuse_factor[0].clamp(0.0, 1.0),
        diffuse_factor[1].clamp(0.0, 1.0),
        diffuse_factor[2].clamp(0.0, 1.0),
        diffuse_factor[3].clamp(0.0, 1.0),
    ];
    let s = [
        specular_factor[0].clamp(0.0, 1.0),
        specular_factor[1].clamp(0.0, 1.0),
        specular_factor[2].clamp(0.0, 1.0),
    ];

    let roughness_factor = (1.0 - glossiness.clamp(0.0, 1.0)).clamp(0.0, 1.0);
    let diffuse_luma = 0.2126 * d[0] + 0.7152 * d[1] + 0.0722 * d[2];
    let spec_luma = 0.2126 * s[0] + 0.7152 * s[1] + 0.0722 * s[2];
    let spec_max = s[0].max(s[1]).max(s[2]);

    if spec_max > 0.25 && diffuse_luma < 0.12 {
        let metallic_factor = ((spec_luma - 0.04) / 0.96).clamp(0.0, 1.0);
        PbrMetallicRoughnessConverted {
            base_color_factor: [s[0], s[1], s[2], d[3]],
            metallic_factor,
            roughness_factor,
        }
    } else {
        PbrMetallicRoughnessConverted {
            base_color_factor: d,
            metallic_factor: 0.0,
            roughness_factor,
        }
    }
}

/// Applies a [`PbrMetallicRoughnessConverted`] repair onto a parsed [`GlbMaterial`].
pub fn apply_spec_gloss_repair(mat: &mut GlbMaterial, converted: PbrMetallicRoughnessConverted) {
    mat.base_color_factor = converted.base_color_factor;
    mat.metallic_factor = converted.metallic_factor;
    mat.roughness_factor = converted.roughness_factor;
}

/// Extracts and converts `extensions.KHR_materials_pbrSpecularGlossiness` from a raw glTF JSON
/// material object if present.
#[must_use]
pub fn repair_spec_gloss_from_gltf_json(
    material_json: &serde_json::Value,
) -> Option<PbrMetallicRoughnessConverted> {
    let sg = material_json
        .get("extensions")?
        .get("KHR_materials_pbrSpecularGlossiness")?;

    let diffuse = sg
        .get("diffuseFactor")
        .and_then(|v| v.as_array())
        .and_then(|arr| {
            if arr.len() >= 4 {
                Some([
                    arr[0].as_f64()? as f32,
                    arr[1].as_f64()? as f32,
                    arr[2].as_f64()? as f32,
                    arr[3].as_f64()? as f32,
                ])
            } else {
                None
            }
        })
        .unwrap_or([1.0, 1.0, 1.0, 1.0]);

    let specular = sg
        .get("specularFactor")
        .and_then(|v| v.as_array())
        .and_then(|arr| {
            if arr.len() >= 3 {
                Some([
                    arr[0].as_f64()? as f32,
                    arr[1].as_f64()? as f32,
                    arr[2].as_f64()? as f32,
                ])
            } else {
                None
            }
        })
        .unwrap_or([1.0, 1.0, 1.0]);

    let glossiness = sg
        .get("glossinessFactor")
        .and_then(|v| v.as_f64())
        .map(|g| g as f32)
        .unwrap_or(0.5);

    Some(convert_spec_gloss_to_metallic_roughness(
        diffuse, specular, glossiness,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::FRAC_PI_2;

    #[test]
    fn canonical_bone_count_topology_and_predicates() {
        assert_eq!(CanonicalBone::ALL.len(), CANONICAL_BONE_COUNT);
        assert_eq!(CANONICAL_BONE_COUNT, 54);
        let core_count = CanonicalBone::ALL.iter().filter(|b| !b.is_finger()).count();
        let finger_count = CanonicalBone::ALL.iter().filter(|b| b.is_finger()).count();
        assert_eq!(core_count, 24);
        assert_eq!(finger_count, 30);

        for (idx, &bone) in CanonicalBone::ALL.iter().enumerate() {
            assert_eq!(bone.index(), idx);
            if let Some(p) = bone.parent() {
                assert!(
                    p.index() < bone.index(),
                    "parent-first order violated for {bone:?}"
                );
            } else {
                assert_eq!(bone, CanonicalBone::Pelvis);
            }
            assert!(!(bone.is_left() && bone.is_right()));
        }

        assert!(!CanonicalBone::Pelvis.is_upper_body());
        assert!(!CanonicalBone::LeftThigh.is_upper_body());
        assert!(CanonicalBone::Spine01.is_upper_body());
        assert!(CanonicalBone::LeftHand.is_upper_body());
        assert!(CanonicalBone::RightPinky3.is_upper_body());
        assert_eq!(CanonicalBone::LeftCalf.body_region(), BodyRegion::Calf);
        assert_eq!(CanonicalBone::LeftIndex2.body_region(), BodyRegion::Hand);
    }

    #[test]
    fn standard_presets_and_sockets_match_engine_contract() {
        assert_eq!(StandardCharacterId::ALL.len(), 5);
        assert_eq!(StandardSocket::ALL.len(), 8);

        let andreas = StandardCharacterId::AndreasXirtus.spec();
        assert_eq!(andreas.vfs_path, "res://characters/andreas_xirtus.glb");
        assert_eq!(andreas.dialect, RigDialect::Ue5Mannequin);
        assert_eq!(andreas.expected_bone_count, 25);
        assert!((andreas.height_meters - 1.82).abs() < 1e-6);
        assert_eq!(andreas.default_stance, BindStance::APose45);

        let andreas_bind = build_procedural_bind_skeleton(&andreas);
        assert_eq!(andreas_bind.joints.len(), 25);

        let heroine = StandardCharacterId::BlondeHipsterFemale.spec();
        assert_eq!(
            heroine.vfs_path,
            "res://characters/suprasurfer_blonde_hipster.glb"
        );
        assert_eq!(heroine.dialect, RigDialect::Mixamo);
        assert_eq!(heroine.expected_bone_count, 54);
        assert!((heroine.height_meters - 1.71).abs() < 1e-6);
        assert!(heroine.compatible_dialects.contains(&RigDialect::RigifyDef));
        assert!(heroine.compatible_dialects.contains(&RigDialect::MhxDaz));
        assert_eq!(
            heroine.default_wardrobe.hair_tint,
            parse_hex_color("#f3d27a")
        );
        assert_eq!(
            heroine.default_wardrobe.jacket_accent_color,
            parse_hex_color("#ff5e6c")
        );
        assert_eq!(
            heroine.default_wardrobe.top_color,
            parse_hex_color("#26d0ce")
        );
        assert_eq!(
            heroine.default_wardrobe.bottom_color,
            parse_hex_color("#2c3e75")
        );
        assert_eq!(
            heroine.default_wardrobe.trim_color,
            parse_hex_color("#ffd166")
        );

        let heroine_bind = build_procedural_bind_skeleton(&heroine);
        assert_eq!(heroine_bind.joints.len(), 54);
        assert_eq!(heroine.sockets.len(), 8);
    }

    #[test]
    fn strip_namespace_handles_colon_pipe_and_mixamo_variants() {
        assert_eq!(strip_bone_namespace("mixamorig:Hips"), "Hips");
        assert_eq!(strip_bone_namespace("mixamorigHips"), "Hips");
        assert_eq!(strip_bone_namespace("mixamorig_LeftUpLeg"), "LeftUpLeg");
        assert_eq!(
            strip_bone_namespace("XM3_Prod_3F_1128:LeftShin"),
            "LeftShin"
        );
        assert_eq!(
            strip_bone_namespace("Armature|mixamorig:LeftFoot"),
            "LeftFoot"
        );
        assert_eq!(strip_bone_namespace("DEF-thigh.L"), "DEF-thigh.L");
    }

    #[test]
    fn detects_all_six_rig_dialects_accurately() {
        assert_eq!(
            detect_rig_dialect(&[
                "pelvis", "spine_01", "spine_05", "thigh_l", "calf_l", "ball_l"
            ]),
            RigDialect::Ue5Mannequin
        );
        assert_eq!(
            detect_rig_dialect(&[
                "mixamorig:Hips",
                "mixamorig:LeftUpLeg",
                "mixamorig:LeftLeg",
                "mixamorig:LeftFoot"
            ]),
            RigDialect::Mixamo
        );
        assert_eq!(
            detect_rig_dialect(&[
                "pelvis",
                "spine_01x",
                "arm_stretchl",
                "thigh_stretchl",
                "leg_stretchl"
            ]),
            RigDialect::Anima44
        );
        assert_eq!(
            detect_rig_dialect(&[
                "hip",
                "chest",
                "upper_armbendL",
                "thighbendL",
                "shinL",
                "f_index01L"
            ]),
            RigDialect::MhxDaz
        );
        assert_eq!(
            detect_rig_dialect(&[
                "Spine1", "Spine2", "Chest", "Neck1", "Neck2", "LeftLeg", "LeftShin", "LeftFoot"
            ]),
            RigDialect::Motifect
        );
        assert_eq!(
            detect_rig_dialect(&[
                "DEF-spine",
                "DEF-spine.001",
                "DEF-thigh.L",
                "DEF-shin.L",
                "DEF-upper_arm.L"
            ]),
            RigDialect::RigifyDef
        );
    }

    #[test]
    fn disambiguates_mixamo_vs_motifect_left_leg_and_rejects_suffix_collisions() {
        assert_eq!(
            resolve_canonical_bone("mixamorig:LeftUpLeg", RigDialect::Mixamo),
            Some(CanonicalBone::LeftThigh)
        );
        assert_eq!(
            resolve_canonical_bone("mixamorigLeftLeg", RigDialect::Mixamo),
            Some(CanonicalBone::LeftCalf)
        );
        assert_eq!(
            resolve_canonical_bone("XM3_Prod_3F_1128:LeftLeg", RigDialect::Motifect),
            Some(CanonicalBone::LeftThigh)
        );
        assert_eq!(
            resolve_canonical_bone("XM3_Prod_3F_1128:LeftShin", RigDialect::Motifect),
            Some(CanonicalBone::LeftCalf)
        );
        // Suffixes / twist / non-deforming bones must never falsely collide.
        assert_eq!(
            resolve_canonical_bone("LeftLeg_Twist", RigDialect::Mixamo),
            None
        );
        assert_eq!(
            resolve_canonical_bone("mixamorig:LeftHandThumb4", RigDialect::Mixamo),
            None
        );
        assert_eq!(
            resolve_canonical_bone("upper_arm.twist.L", RigDialect::MhxDaz),
            None
        );
        assert_eq!(
            resolve_canonical_bone("DEF-upper_arm.L.001", RigDialect::RigifyDef),
            None
        );
    }

    #[test]
    fn resolves_all_canonical_joints_across_anima_mhx_and_rigify() {
        assert_eq!(
            resolve_canonical_bone("root.x", RigDialect::Anima44),
            Some(CanonicalBone::Pelvis)
        );
        assert_eq!(
            resolve_canonical_bone("arm_stretchl", RigDialect::Anima44),
            Some(CanonicalBone::LeftUpperArm)
        );
        assert_eq!(
            resolve_canonical_bone("c_index2.r", RigDialect::Anima44),
            Some(CanonicalBone::RightIndex2)
        );
        assert_eq!(
            resolve_canonical_bone("upper_arm.bend.L", RigDialect::MhxDaz),
            Some(CanonicalBone::LeftUpperArm)
        );
        assert_eq!(
            resolve_canonical_bone("f_ring03R", RigDialect::MhxDaz),
            Some(CanonicalBone::RightRing3)
        );
        assert_eq!(
            resolve_canonical_bone("DEF-spine", RigDialect::RigifyDef),
            Some(CanonicalBone::Pelvis)
        );
        assert_eq!(
            resolve_canonical_bone("DEF-spine.006", RigDialect::RigifyDef),
            Some(CanonicalBone::Head)
        );
        assert_eq!(
            resolve_canonical_bone("DEF-shin.L", RigDialect::RigifyDef),
            Some(CanonicalBone::LeftCalf)
        );
    }

    #[test]
    fn procedural_bind_skeleton_t_pose_vs_a_pose_geometry() {
        let andreas_t = build_procedural_bind_skeleton_with_stance(
            &StandardCharacterId::AndreasXirtus.spec(),
            BindStance::TPose,
        );
        let andreas_a = build_procedural_bind_skeleton_with_stance(
            &StandardCharacterId::AndreasXirtus.spec(),
            BindStance::APose45,
        );

        let w_t = andreas_t.world_transforms(&andreas_t.local_rotations(), None);
        let w_a = andreas_a.world_transforms(&andreas_a.local_rotations(), None);
        let ua = andreas_t
            .find_by_canonical(CanonicalBone::LeftUpperArm)
            .unwrap();
        let hand = andreas_t
            .find_by_canonical(CanonicalBone::LeftHand)
            .unwrap();

        let dir_t = (w_t[hand].0 - w_t[ua].0).normalize();
        let dir_a = (w_a[hand].0 - w_a[ua].0).normalize();
        assert!((dir_t - Vec3::X).length() < 1e-5);
        let expected_a = Vec3::new(FRAC_PI_4.cos(), -FRAC_PI_4.sin(), 0.0);
        assert!((dir_a - expected_a).length() < 1e-5);
    }

    #[test]
    fn retarget_tpose_mixamo_andreas_to_apose_ue5_preserves_bind_and_folds_5_spines() {
        let src_spec = StandardCharacterId::AndreasXirtusGraphene.spec();
        let dst_spec = StandardCharacterId::AndreasXirtus.spec();
        let src_bind = build_procedural_bind_skeleton(&src_spec);
        let dst_bind = build_procedural_bind_skeleton(&dst_spec);

        let retargeter = OwnSkinRetargeter::calibrate(&src_bind, &dst_bind);
        assert!((retargeter.leg_length_scale() - 1.0).abs() < 1e-5);
        assert_eq!(retargeter.mapped_target_joint_count(), 25);

        let pose =
            retargeter.retarget_pose(&src_bind.local_rotations(), src_bind.root_translation());
        let expected = dst_bind.local_rotations();
        for (i, (&got, &want)) in pose.local_rotations.iter().zip(expected.iter()).enumerate() {
            assert!((got.length() - 1.0).abs() < 1e-5, "joint {i} non-unit");
            assert!(
                got.angle_between(want) < 1e-5,
                "joint {i} bind mismatch: got={got:?}, want={want:?}"
            );
        }

        // Raising Mixamo T-pose left arm up +45 deg brings UE5 A-pose (-45 deg) arm to horizontal T-pose (0 deg).
        let mut src_rot = src_bind.local_rotations();
        let src_la = src_bind
            .find_by_canonical(CanonicalBone::LeftUpperArm)
            .unwrap();
        src_rot[src_la] = Quat::from_rotation_z(FRAC_PI_4);
        let animated = retargeter.retarget_pose(&src_rot, src_bind.root_translation());
        let dst_ua = dst_bind
            .find_by_canonical(CanonicalBone::LeftUpperArm)
            .unwrap();
        assert!(animated.world_rotations[dst_ua].angle_between(Quat::IDENTITY) < 1e-5);
    }

    #[test]
    fn retarget_andreas_to_blonde_hipster_scales_hips_by_171_over_182() {
        let src_bind =
            build_procedural_bind_skeleton(&StandardCharacterId::AndreasXirtusGraphene.spec());
        let dst_bind =
            build_procedural_bind_skeleton(&StandardCharacterId::BlondeHipsterFemale.spec());
        let retargeter = OwnSkinRetargeter::calibrate(&src_bind, &dst_bind);

        let expected_ratio = 1.71_f32 / 1.82_f32;
        assert!(
            (retargeter.leg_length_scale() - expected_ratio).abs() < 1e-5,
            "scale {} != {}",
            retargeter.leg_length_scale(),
            expected_ratio
        );

        let stride_delta = Vec3::new(0.04, -0.10, 0.55);
        let pose = retargeter.retarget_pose(
            &src_bind.local_rotations(),
            src_bind.root_translation() + stride_delta,
        );
        let expected_hips = dst_bind.root_translation() + stride_delta * expected_ratio;
        assert!((pose.hips_translation - expected_hips).length() < 1e-5);
        for q in &pose.local_rotations {
            assert!((q.length() - 1.0).abs() < 1e-5);
        }
    }

    #[test]
    fn retarget_preserves_unmapped_twist_and_accessory_bones_at_native_bind() {
        let src_bind = build_procedural_bind_skeleton(&StandardCharacterId::AndreasXirtus.spec()); // 25 bones, no fingers
        let mut dst_bind =
            build_procedural_bind_skeleton(&StandardCharacterId::BlondeHipsterFemale.spec()); // 54 bones + accessory
        let spine_idx = dst_bind.find_by_canonical(CanonicalBone::Spine03).unwrap();
        let twist_rot = Quat::from_euler(bevy_math::EulerRot::XYZ, 0.15, -0.35, 0.2);
        dst_bind.joints.push(BindJoint {
            name: "upperarm_twist_01_l".to_owned(),
            canonical: None,
            parent: Some(spine_idx),
            local_translation: Vec3::new(0.12, 0.0, 0.0),
            local_rotation: twist_rot,
        });
        let accessory_idx = dst_bind.joints.len() - 1;

        let retargeter = OwnSkinRetargeter::calibrate(&src_bind, &dst_bind);
        let mut src_rot = src_bind.local_rotations();
        let src_s3 = src_bind.find_by_canonical(CanonicalBone::Spine03).unwrap();
        src_rot[src_s3] = Quat::from_rotation_y(0.5);

        let posed = retargeter.retarget_pose(&src_rot, src_bind.root_translation());
        assert!(posed.local_rotations[accessory_idx].angle_between(twist_rot) < 1e-5);
    }

    #[test]
    fn prepare_anima_root_correction_rotates_minus_x_facing_to_plus_z_and_adds_toes() {
        let mut anima = build_dialect_bind_skeleton(RigDialect::Anima44, BindStance::TPose, 1.71);
        assert!(anima.find_by_canonical(CanonicalBone::LeftToe).is_none());
        assert!(anima.find_by_canonical(CanonicalBone::RightToe).is_none());

        // Turn root -90 deg around Y so character faces -X with left hip on +Z.
        anima.joints[0].local_rotation = Quat::from_rotation_y(-FRAC_PI_2);
        let pre_world = anima.world_transforms(&anima.local_rotations(), None);
        let lt_idx = anima.find_by_canonical(CanonicalBone::LeftThigh).unwrap();
        assert!(pre_world[lt_idx].0.z > 0.05);

        let res = prepare_anima_root_correction(&mut anima);
        assert!(res.added_left_toe);
        assert!(res.added_right_toe);
        assert!(
            res.correction_rotation
                .angle_between(Quat::from_rotation_y(FRAC_PI_2))
                < 1e-4
        );

        let post_world = anima.world_transforms(&anima.local_rotations(), None);
        let rt_idx = anima.find_by_canonical(CanonicalBone::RightThigh).unwrap();
        assert!(post_world[lt_idx].0.x > 0.05);
        assert!(post_world[rt_idx].0.x < -0.05);
        assert!(post_world[lt_idx].0.z.abs() < 1e-5);

        // Must be idempotent on second call.
        let res2 = prepare_anima_root_correction(&mut anima);
        assert!(!res2.added_left_toe);
        assert!(!res2.added_right_toe);
        assert!(res2.correction_rotation.angle_between(Quat::IDENTITY) < 1e-5);
    }

    #[test]
    fn garment_shell_classification_and_anisotropic_normal_lift() {
        let joint_regions = [BodyRegion::Torso, BodyRegion::Thigh];
        let j_idx = [[0, 1, 0, 0]; 6];
        let j_wts = [
            [0.9, 0.1, 0.0, 0.0],
            [0.8, 0.2, 0.0, 0.0],
            [0.7, 0.3, 0.0, 0.0],
            [0.2, 0.8, 0.0, 0.0],
            [0.1, 0.9, 0.0, 0.0],
            [0.3, 0.7, 0.0, 0.0],
        ];
        let vert_regions = classify_skinned_vertex_regions(&j_idx, &j_wts, &joint_regions);
        assert_eq!(
            vert_regions,
            vec![
                BodyRegion::Torso,
                BodyRegion::Torso,
                BodyRegion::Torso,
                BodyRegion::Thigh,
                BodyRegion::Thigh,
                BodyRegion::Thigh,
            ]
        );

        let positions = [
            [0.0, 1.0, 0.1],
            [0.2, 1.0, 0.1],
            [0.1, 1.2, 0.1],
            [0.0, 0.4, 0.1],
            [0.2, 0.4, 0.1],
            [0.1, 0.6, 0.1],
        ];
        let normals = [
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0],
        ];
        let indices = [0, 1, 2, 3, 4, 5];

        let (shell_pos, shell_idx) = extract_garment_shell_mesh(
            &positions,
            &normals,
            &indices,
            &vert_regions,
            &[BodyRegion::Torso],
            0.02,
        );
        assert_eq!(shell_idx, vec![0, 1, 2]);
        assert_eq!(shell_pos.len(), 3);
        // Normal +Y lifts by 0.4 * offset, while +Z and +X lift by 1.0 * offset.
        assert!((shell_pos[0][1] - 1.008).abs() < 1e-6);
        assert!((shell_pos[1][2] - 0.12).abs() < 1e-6);
        assert!((shell_pos[2][0] - 0.12).abs() < 1e-6);
    }

    #[test]
    fn spec_gloss_repair_fixes_dielectric_and_conductor_materials() {
        // Legacy Sketchfab character with white default specularFactor=[1,1,1] must NOT turn blank white or chrome.
        let skin = convert_spec_gloss_to_metallic_roughness(
            [0.82, 0.62, 0.48, 1.0],
            [1.0, 1.0, 1.0],
            0.48,
        );
        assert!((skin.base_color_factor[0] - 0.82).abs() < 1e-6);
        assert!((skin.metallic_factor - 0.0).abs() < 1e-6);
        assert!((skin.roughness_factor - 0.52).abs() < 1e-6);

        // Dark-diffuse conductor (e.g. gold trim) maps specular tint into metallic PBR.
        let gold = convert_spec_gloss_to_metallic_roughness(
            [0.02, 0.02, 0.02, 1.0],
            [0.95, 0.78, 0.35],
            0.85,
        );
        assert!((gold.base_color_factor[0] - 0.95).abs() < 1e-6);
        assert!(gold.metallic_factor > 0.7);
        assert!((gold.roughness_factor - 0.15).abs() < 1e-6);

        let raw_json = serde_json::json!({
            "name": "RiderSkin",
            "extensions": {
                "KHR_materials_pbrSpecularGlossiness": {
                    "diffuseFactor": [0.75, 0.55, 0.42, 1.0],
                    "specularFactor": [0.04, 0.04, 0.04],
                    "glossinessFactor": 0.4
                }
            }
        });
        let repaired = repair_spec_gloss_from_gltf_json(&raw_json).unwrap();
        assert!((repaired.roughness_factor - 0.6).abs() < 1e-6);
        assert!((repaired.metallic_factor - 0.0).abs() < 1e-6);
    }

    #[test]
    fn body_region_from_bone_name_respects_motifect_vs_mixamo() {
        assert_eq!(
            body_region_from_bone_name("mixamorig:LeftLeg", Some(RigDialect::Mixamo)),
            BodyRegion::Calf
        );
        assert_eq!(
            body_region_from_bone_name("LeftLeg", Some(RigDialect::Motifect)),
            BodyRegion::Thigh
        );
        assert_eq!(
            body_region_from_bone_name("belly_soft_01", None),
            BodyRegion::Torso
        );
    }

    #[test]
    fn glb_skin_roundtrip_loads_and_retargets_via_own_skin() {
        let mut gltf_json = serde_json::json!({
            "asset": { "version": "2.0" },
            "scene": 0,
            "scenes": [{ "nodes": [0] }],
            "nodes": [
                { "name": "Armature", "scale": [0.01, 0.01, 0.01], "children": [1] },
                { "name": "mixamorig:Hips", "translation": [0.0, 97.0, 0.0], "children": [2, 3, 5] },
                { "name": "mixamorig:Spine", "translation": [0.0, 11.0, 0.0] },
                { "name": "mixamorig:LeftUpLeg", "translation": [10.0, -2.0, 0.0], "children": [4] },
                { "name": "mixamorig:LeftLeg", "translation": [0.0, -44.0, 0.0], "children": [7] },
                { "name": "mixamorig:RightUpLeg", "translation": [-10.0, -2.0, 0.0], "children": [6] },
                { "name": "mixamorig:RightLeg", "translation": [0.0, -44.0, 0.0], "children": [8] },
                { "name": "mixamorig:LeftFoot", "translation": [0.0, -44.0, 0.0] },
                { "name": "mixamorig:RightFoot", "translation": [0.0, -44.0, 0.0] }
            ],
            "skins": [{
                "joints": [1, 2, 3, 4, 5, 6, 7, 8]
            }]
        });
        let raw_bytes = serde_json::to_vec(&gltf_json).unwrap();
        let _ = gltf_json.take();
        let loaded = crate::glb::load_glb_or_gltf_bytes(&raw_bytes).unwrap();
        let glb_bind = rig_bind_from_glb(&loaded, 0).unwrap();
        assert_eq!(glb_bind.dialect, RigDialect::Mixamo);
        // 0.01 armature scale converts 44+44 cm leg into 0.88 m!
        let leg = glb_bind.leg_length().unwrap();
        assert!((leg - 0.88).abs() < 1e-4, "expected 0.88 m leg, got {leg}");

        let dst_bind = build_procedural_bind_skeleton(&StandardCharacterId::AndreasXirtus.spec());
        let retargeter = OwnSkinRetargeter::calibrate(&glb_bind, &dst_bind);
        let posed =
            retargeter.retarget_pose(&glb_bind.local_rotations(), glb_bind.root_translation());
        assert_eq!(posed.local_rotations.len(), 25);
    }

    #[test]
    fn retarget_ue5_andreas_5_spines_to_mixamo_3_spines_preserves_chest_bend() {
        let src_bind = build_procedural_bind_skeleton(&StandardCharacterId::AndreasXirtus.spec());
        let dst_bind =
            build_procedural_bind_skeleton(&StandardCharacterId::BlondeHipsterFemale.spec());
        let retargeter = OwnSkinRetargeter::calibrate(&src_bind, &dst_bind);

        let mut src_rot = src_bind.local_rotations();
        // Pitch each of the 5 UE5 spine segments forward +0.1 rad -> +0.5 rad cumulative at spine_05.
        for name in ["spine_01", "spine_02", "spine_03", "spine_04", "spine_05"] {
            let idx = src_bind.joints.iter().position(|j| j.name == name).unwrap();
            src_rot[idx] = Quat::from_rotation_x(0.1);
        }

        let posed = retargeter.retarget_pose(&src_rot, src_bind.root_translation());
        let dst_s3 = dst_bind.find_by_canonical(CanonicalBone::Spine03).unwrap();
        assert!(
            posed.world_rotations[dst_s3].angle_between(Quat::from_rotation_x(0.5)) < 1e-5,
            "3-spine target chest must absorb full 5-spine cumulative pitch"
        );
    }

    #[test]
    fn retarget_across_mhx_motifect_and_rigify_dialects_in_both_stances() {
        let motifect = build_dialect_bind_skeleton(RigDialect::Motifect, BindStance::TPose, 1.80);
        let mhx = build_procedural_bind_skeleton(&StandardCharacterId::RosebudFemaleMhx.spec());
        let rigify = build_dialect_bind_skeleton(RigDialect::RigifyDef, BindStance::APose45, 1.71);
        let anima = build_dialect_bind_skeleton(RigDialect::Anima44, BindStance::TPose, 1.71);

        let r1 = OwnSkinRetargeter::calibrate(&motifect, &mhx);
        let p1 = r1.retarget_pose(&motifect.local_rotations(), motifect.root_translation());
        for (got, want) in p1.local_rotations.iter().zip(mhx.local_rotations().iter()) {
            assert!(got.angle_between(*want) < 1e-5);
        }

        let r2 = OwnSkinRetargeter::calibrate(&rigify, &anima);
        let p2 = r2.retarget_pose(&rigify.local_rotations(), rigify.root_translation());
        for (got, want) in p2
            .local_rotations
            .iter()
            .zip(anima.local_rotations().iter())
        {
            assert!(got.angle_between(*want) < 1e-5);
        }
    }

    #[test]
    fn wardrobe_look_presets_and_socket_scaling_across_heights() {
        let hipster = WardrobeLook::blonde_hipster_colorful();
        assert_eq!(
            hipster.top_target_regions(),
            vec![
                BodyRegion::Torso,
                BodyRegion::Shoulder,
                BodyRegion::UpperArm
            ]
        );
        assert_eq!(
            hipster.bottom_target_regions(),
            vec![BodyRegion::Hips, BodyRegion::Thigh]
        );

        let graphene = WardrobeLook::andreas_graphene_default();
        assert_eq!(
            graphene.top_target_regions(),
            vec![
                BodyRegion::Torso,
                BodyRegion::Shoulder,
                BodyRegion::UpperArm,
                BodyRegion::ForeArm,
            ]
        );
        assert_eq!(
            graphene.bottom_target_regions(),
            vec![BodyRegion::Hips, BodyRegion::Thigh, BodyRegion::Calf]
        );

        let s_male = StandardSocket::HeadLookEyeCenter.default_spec(1.82);
        let s_fem = StandardSocket::HeadLookEyeCenter.default_spec(1.71);
        assert!(
            ((s_fem.local_translation.y / s_male.local_translation.y) - (1.71 / 1.82)).abs() < 1e-5
        );
    }

    #[test]
    fn serde_roundtrip_mannequin_spec_and_retargeter() {
        let spec = StandardCharacterId::BlondeHipsterFemale.spec();
        let json = serde_json::to_string(&spec).unwrap();
        let decoded: StandardMannequinSpec = serde_json::from_str(&json).unwrap();
        assert_eq!(decoded, spec);

        let src =
            build_procedural_bind_skeleton(&StandardCharacterId::AndreasXirtusGraphene.spec());
        let dst = build_procedural_bind_skeleton(&spec);
        let retargeter = OwnSkinRetargeter::calibrate(&src, &dst);
        let r_json = serde_json::to_string(&retargeter).unwrap();
        let r_decoded: OwnSkinRetargeter = serde_json::from_str(&r_json).unwrap();
        assert_eq!(r_decoded, retargeter);
    }
}
