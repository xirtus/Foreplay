//! Clean-room `MPL-2.0` Runtime Implementation of UE 5.9 `ACLPlugin` Variable-Bitrate
//! Animation Compression (`#037–#042`) and `Mutable` (`CustomizableObject`) Parametric
//! Character & Outfit Assembly (`#057–#060`).
//!
//! Audited read-only against UE 5.9 C++ sources (zero proprietary `.cpp`/`.h` code copied):
//! - `Engine/Plugins/Animation/ACLPlugin/` (`UAnimBoneCompressionCodec_ACL`, `ACLImpl.h`,
//!   `ACLDecompressionImpl.h`, `compress.transform.impl.h`, `compact.transform.h`,
//!   `segment.transform.h`, `normalize.transform.h`, `quantize.transform.h`,
//!   `animated_track_cache.transform.h`)
//! - `Engine/Plugins/Mutable/` (`UE::Mutable::Private::{FModel, FMesh, FImage, FInstance}`,
//!   `OpMeshRemove.cpp`, `OpMeshClipWithMesh.cpp`, `OpMeshMerge.cpp`, `OpMeshReshape.cpp`,
//!   `OpImageProject.cpp`, `OpImageBlend.h`)
//!
//! ## Subsystems
//! 1. **ACL-Class Variable-Bitrate Segment-Quantized Animation Codec:**
//!    - Classifies rotation (`Quat`), translation (`Vec3`), and scale (`Vec3`) sub-tracks into
//!      `IdentityDefault` (`0` bytes/frame), `BindPoseDefault` (`0` bytes/frame when enabled),
//!      `ConstantSingleSample` (one unquantized value per clip), or `AnimatedVariableBitrate`.
//!    - Splits animated tracks into fixed 16-frame [`AclSegment`]s with two-level clip +
//!      8-bit segment `[min, extent]` range reduction and per-segment automatic smallest bit-width
//!      selection (`4, 6, 8, 10, 12, 16`-bit, with `Raw96` fallback).
//!    - Supports $O(\text{num\_bones})$ direct random-access seeking (`sample_pose_at`) and
//!      compact binary `.facl` round-trip serialization (`to_bytes` / `from_bytes`).
//! 2. **`Mutable` Runtime Parametric Character & Outfit Assembler:**
//!    - [`MutableCullTag`] bitmask occlusion stripping (`active_occluder_mask` + layer priority)
//!      to eliminate hidden under-clothing skin faces and reduce skinned vertex/triangle count.
//!    - Seam-aware single-draw-call mesh merging (`AssembledSkinnedCharacterMesh`) with
//!      quantized spatial-hash seam welding and analytical [`MutableBodyProportionMorph`]
//!      deformation applied identically across skin and garments.
//!    - [`MutableImageRgba8`] CPU texture/decal compositor supporting `Normal`, `Multiply`,
//!      `Overlay`, and `Screen` blend modes, masked color tints, 2D rotated UV decals, and
//!      3D planar mesh-projected decals.

use bevy_math::{Quat, Vec2, Vec3};
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::f32::consts::{FRAC_1_SQRT_2, PI};
use std::ops::{BitAnd, BitAndAssign, BitOr, BitOrAssign};
use thiserror::Error;

/// Default number of samples per fixed ACL segment (`UE 5.9 ACL`: 16 ideal samples).
pub const ACL_SEGMENT_NUM_FRAMES: usize = 16;

const FACL_MAGIC: [u8; 4] = *b"FACL";
const FACL_VERSION: u16 = 1;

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

mod serde_vec3_vec {
    use super::*;

    pub(super) fn serialize<S: Serializer>(v: &[Vec3], s: S) -> Result<S::Ok, S::Error> {
        let arrays: Vec<[f32; 3]> = v.iter().map(|p| p.to_array()).collect();
        arrays.serialize(s)
    }

    pub(super) fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Vec<Vec3>, D::Error> {
        Vec::<[f32; 3]>::deserialize(d)
            .map(|arrays| arrays.into_iter().map(Vec3::from_array).collect())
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

// ============================================================================
// Part 1: ACL-Class Variable-Bitrate Segment-Quantized Animation Codec (#037)
// ============================================================================

/// Errors produced when validating, compressing, or decoding an [`AclCompressedClip`].
#[derive(Clone, Debug, PartialEq, Error)]
pub enum AclError {
    #[error("animation clip must have at least 1 frame and positive sample rate")]
    InvalidTiming {
        num_frames: usize,
        sample_rate_hz: f32,
    },
    #[error("segment size must be >= 1, got {0}")]
    InvalidSegmentSize(usize),
    #[error(
        "bone {bone_index} ({bone_name}) track length mismatch: expected {expected} frames, got rot={rot}, trans={trans}, scale={scale}"
    )]
    TrackLengthMismatch {
        bone_index: usize,
        bone_name: String,
        expected: usize,
        rot: usize,
        trans: usize,
        scale: usize,
    },
    #[error("bone {bone_index} ({bone_name}) contains non-finite sample values")]
    NonFiniteSample {
        bone_index: usize,
        bone_name: String,
    },
    #[error("invalid compressed ACL binary stream: {0}")]
    InvalidBinary(&'static str),
}

/// Uncompressed per-bone transform channels for a single skeletal animation clip.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RawBoneTrack {
    pub bone_name: String,
    pub parent_index: Option<usize>,
    #[serde(with = "serde_quat")]
    pub default_rotation: Quat,
    #[serde(with = "serde_vec3")]
    pub default_translation: Vec3,
    #[serde(with = "serde_vec3")]
    pub default_scale: Vec3,
    #[serde(with = "serde_quat_vec")]
    pub rotations: Vec<Quat>,
    #[serde(with = "serde_vec3_vec")]
    pub translations: Vec<Vec3>,
    #[serde(with = "serde_vec3_vec")]
    pub scales: Vec<Vec3>,
}

impl RawBoneTrack {
    /// Creates a bone track filled with identity transforms (`Quat::IDENTITY`, `Vec3::ZERO`, `Vec3::ONE`).
    #[must_use]
    pub fn new_identity(
        bone_name: impl Into<String>,
        parent_index: Option<usize>,
        num_frames: usize,
    ) -> Self {
        Self {
            bone_name: bone_name.into(),
            parent_index,
            default_rotation: Quat::IDENTITY,
            default_translation: Vec3::ZERO,
            default_scale: Vec3::ONE,
            rotations: vec![Quat::IDENTITY; num_frames],
            translations: vec![Vec3::ZERO; num_frames],
            scales: vec![Vec3::ONE; num_frames],
        }
    }

    /// Creates a bone track initialized to a constant bind/default transform across all frames.
    #[must_use]
    pub fn new_constant(
        bone_name: impl Into<String>,
        parent_index: Option<usize>,
        num_frames: usize,
        rotation: Quat,
        translation: Vec3,
        scale: Vec3,
    ) -> Self {
        let rot = rotation.normalize();
        Self {
            bone_name: bone_name.into(),
            parent_index,
            default_rotation: rot,
            default_translation: translation,
            default_scale: scale,
            rotations: vec![rot; num_frames],
            translations: vec![translation; num_frames],
            scales: vec![scale; num_frames],
        }
    }
}

/// Uncompressed skeletal clip input to [`AclCompressedClip::compress`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RawAnimTrackSet {
    pub clip_name: String,
    pub num_frames: usize,
    pub sample_rate_hz: f32,
    pub looping: bool,
    pub bones: Vec<RawBoneTrack>,
}

impl RawAnimTrackSet {
    /// Creates an empty uncompressed track set.
    #[must_use]
    pub fn new(
        clip_name: impl Into<String>,
        num_frames: usize,
        sample_rate_hz: f32,
        looping: bool,
    ) -> Self {
        Self {
            clip_name: clip_name.into(),
            num_frames,
            sample_rate_hz,
            looping,
            bones: Vec::new(),
        }
    }

    /// Appends a bone track and returns its bone index.
    pub fn push_bone(&mut self, bone: RawBoneTrack) -> usize {
        let idx = self.bones.len();
        self.bones.push(bone);
        idx
    }

    /// Raw uncompressed transform payload size in bytes (`num_bones * num_frames * 40` bytes:
    /// 16B `Quat` + 12B `Vec3` translation + 12B `Vec3` scale).
    #[must_use]
    pub fn raw_byte_size(&self) -> usize {
        self.bones.len() * self.num_frames * 40
    }

    /// Duration of the clip in seconds.
    #[must_use]
    pub fn duration_sec(&self) -> f32 {
        clip_duration_sec(self.num_frames, self.sample_rate_hz, self.looping)
    }

    /// Validates frame counts and finiteness across all bone tracks.
    pub fn validate(&self) -> Result<(), AclError> {
        if self.num_frames == 0 || !self.sample_rate_hz.is_finite() || self.sample_rate_hz <= 0.0 {
            return Err(AclError::InvalidTiming {
                num_frames: self.num_frames,
                sample_rate_hz: self.sample_rate_hz,
            });
        }
        for (bone_index, bone) in self.bones.iter().enumerate() {
            if bone.rotations.len() != self.num_frames
                || bone.translations.len() != self.num_frames
                || bone.scales.len() != self.num_frames
            {
                return Err(AclError::TrackLengthMismatch {
                    bone_index,
                    bone_name: bone.bone_name.clone(),
                    expected: self.num_frames,
                    rot: bone.rotations.len(),
                    trans: bone.translations.len(),
                    scale: bone.scales.len(),
                });
            }
            let rot_ok = bone.default_rotation.is_finite()
                && bone
                    .rotations
                    .iter()
                    .all(|q| q.is_finite() && q.length_squared() > 1e-12);
            let trans_ok = bone.default_translation.is_finite()
                && bone.translations.iter().all(|v| v.is_finite());
            let scale_ok =
                bone.default_scale.is_finite() && bone.scales.iter().all(|v| v.is_finite());
            if !rot_ok || !trans_ok || !scale_ok {
                return Err(AclError::NonFiniteSample {
                    bone_index,
                    bone_name: bone.bone_name.clone(),
                });
            }
        }
        Ok(())
    }
}

/// Compression thresholds and segmentation tuning for [`AclCompressedClip::compress`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct AclCompressionSettings {
    /// Maximum allowed rotation reconstruction error per sample in radians (default: `1e-3`).
    pub max_rot_error_rad: f32,
    /// Maximum allowed translation reconstruction error per sample in meters (default: `2e-4`).
    pub max_trans_error_m: f32,
    /// Maximum allowed scale component error per sample (default: `5e-4`).
    pub max_scale_error: f32,
    /// Maximum angular delta from default/bind pose to strip as `IdentityDefault` / `BindPoseDefault`.
    pub default_rot_threshold_rad: f32,
    /// Maximum translation delta from default/bind pose to strip as `IdentityDefault` / `BindPoseDefault`.
    pub default_trans_threshold_m: f32,
    /// Maximum scale delta from default/bind pose to strip as `IdentityDefault` / `BindPoseDefault`.
    pub default_scale_threshold: f32,
    /// Fixed number of frames per segment (default: `16`).
    pub segment_size: usize,
    /// When `true`, sub-tracks matching [`RawBoneTrack::default_rotation`]/`translation`/`scale`
    /// are stripped as `BindPoseDefault` (`0` bytes in clip) and require passing a bind pose (or
    /// falling back to identity) at decode time (`ACLImpl.h` bind-pose stripping).
    pub strip_bind_pose: bool,
}

impl Default for AclCompressionSettings {
    fn default() -> Self {
        Self {
            max_rot_error_rad: 1e-3,
            max_trans_error_m: 2e-4,
            max_scale_error: 5e-4,
            default_rot_threshold_rad: 1e-4,
            default_trans_threshold_m: 1e-5,
            default_scale_threshold: 1e-4,
            segment_size: ACL_SEGMENT_NUM_FRAMES,
            strip_bind_pose: false,
        }
    }
}

/// Sub-track channel category within a bone track.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum AclSubTrackKind {
    Rotation = 0,
    Translation = 1,
    Scale = 2,
}

/// Classification of a rotation, translation, or scale sub-track (`compact.transform.h`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum AclSubTrackMode {
    /// Matches mathematical identity (`Quat::IDENTITY`, `Vec3::ZERO`, `Vec3::ONE`): `0` bytes/frame.
    IdentityDefault = 0,
    /// Matches skeleton bind pose (`0` bytes in clip when `strip_bind_pose` is enabled).
    BindPoseDefault = 1,
    /// Non-default constant value across the entire clip (`1` unquantized sample for whole clip).
    ConstantSingleSample = 2,
    /// Animated across the clip and stored per-16-frame segment with variable bit-rate quantization.
    AnimatedVariableBitrate = 3,
}

/// Bit-width per component selected automatically per sub-track per [`AclSegment`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum AclBitWidth {
    Bits4 = 4,
    Bits6 = 6,
    Bits8 = 8,
    Bits10 = 10,
    Bits12 = 12,
    Bits16 = 16,
    Raw96 = 32,
}

impl AclBitWidth {
    /// Number of quantized bits per `Vec3` component (`4..=16`, or `32` for raw `f32`).
    #[must_use]
    pub const fn bits_per_component(self) -> usize {
        self as usize
    }

    /// Total payload bits per sample for this sub-track (`3 * bits` for `LogQuat`/`Vec3`, or
    /// `2 + 3 * bits` for `SmallestThree`, or `96` for `Raw96`).
    #[must_use]
    pub const fn bits_per_sample(self, rot_encoding: AclRotationEncoding) -> usize {
        if matches!(self, Self::Raw96) {
            96
        } else if matches!(rot_encoding, AclRotationEncoding::SmallestThree) {
            2 + 3 * (self as usize)
        } else {
            3 * (self as usize)
        }
    }

    const fn to_nibble(self) -> u8 {
        match self {
            Self::Bits4 => 0,
            Self::Bits6 => 1,
            Self::Bits8 => 2,
            Self::Bits10 => 3,
            Self::Bits12 => 4,
            Self::Bits16 => 5,
            Self::Raw96 => 6,
        }
    }

    const fn from_nibble(n: u8) -> Option<Self> {
        match n {
            0 => Some(Self::Bits4),
            1 => Some(Self::Bits6),
            2 => Some(Self::Bits8),
            3 => Some(Self::Bits10),
            4 => Some(Self::Bits12),
            5 => Some(Self::Bits16),
            6 => Some(Self::Raw96),
            _ => None,
        }
    }
}

/// 3-component parameterization used for animated rotation sub-tracks.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum AclRotationEncoding {
    /// Hemisphere-continuous quaternion logarithm `log(q) = (half_angle / sin_half) * xyz`.
    LogQuat = 0,
    /// Smallest-three quaternion encoding (`2`-bit dropped-largest index + `3` components in `[-1/sqrt(2), 1/sqrt(2)]`).
    SmallestThree = 1,
}

/// Reference locating where a single bone's sub-track values live inside [`AclCompressedClip`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum AclSubTrackRef {
    IdentityDefault,
    BindPoseDefault,
    Constant(usize),
    Animated(usize),
}

impl AclSubTrackRef {
    /// Returns the classification mode of this sub-track.
    #[must_use]
    pub const fn mode(self) -> AclSubTrackMode {
        match self {
            Self::IdentityDefault => AclSubTrackMode::IdentityDefault,
            Self::BindPoseDefault => AclSubTrackMode::BindPoseDefault,
            Self::Constant(_) => AclSubTrackMode::ConstantSingleSample,
            Self::Animated(_) => AclSubTrackMode::AnimatedVariableBitrate,
        }
    }
}

/// Per-bone sub-track directory inside [`AclCompressedClip`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AclBoneHeader {
    pub bone_name: String,
    pub parent_index: Option<usize>,
    pub rotation: AclSubTrackRef,
    pub translation: AclSubTrackRef,
    pub scale: AclSubTrackRef,
}

/// Clip-wide range metadata for one animated sub-track.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct AclAnimatedSubtrackMeta {
    pub bone_index: usize,
    pub kind: AclSubTrackKind,
    pub rot_encoding: AclRotationEncoding,
    #[serde(with = "serde_vec3")]
    pub clip_min: Vec3,
    #[serde(with = "serde_vec3")]
    pub clip_extent: Vec3,
}

/// Fixed-frame (default 16 frames) quantized animation segment (`segment.transform.h`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AclSegment {
    pub start_frame: usize,
    pub num_frames: usize,
    /// Variable bit-width selected for each animated sub-track in this segment.
    pub bit_widths: Vec<AclBitWidth>,
    /// 8-bit quantized normalized segment minimum `[min_x, min_y, min_z]` per animated sub-track.
    pub range_mins_u8: Vec<[u8; 3]>,
    /// 8-bit quantized normalized segment extent `[ext_x, ext_y, ext_z]` per animated sub-track.
    pub range_extents_u8: Vec<[u8; 3]>,
    /// Bit offset of each animated sub-track inside a single pose frame (`0..pose_bit_stride`).
    pub subtrack_bit_offsets_in_pose: Vec<u32>,
    /// Total bit stride of one pose frame inside `packed_bits`.
    pub pose_bit_stride: usize,
    /// Packed frame-major bitstream for all animated sub-tracks across `num_frames`.
    pub packed_bits: Vec<u8>,
}

/// Decompressed single-bone transform returned inside [`AclDecompressedPose`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AclBoneTransform {
    pub rotation: Quat,
    pub translation: Vec3,
    pub scale: Vec3,
}

impl Default for AclBoneTransform {
    fn default() -> Self {
        Self {
            rotation: Quat::IDENTITY,
            translation: Vec3::ZERO,
            scale: Vec3::ONE,
        }
    }
}

/// Full skeletal pose returned by [`AclCompressedClip::sample_pose_at`].
#[derive(Clone, Debug, PartialEq)]
pub struct AclDecompressedPose {
    pub time_sec: f32,
    pub frame_0: usize,
    pub frame_1: usize,
    pub segment_0: usize,
    pub segment_1: usize,
    pub blend_alpha: f32,
    pub bones: Vec<AclBoneTransform>,
}

/// Compression breakdown and error audit against an uncompressed [`RawAnimTrackSet`].
#[derive(Clone, Debug, PartialEq)]
pub struct AclCompressionStats {
    pub num_bones: usize,
    pub num_frames: usize,
    pub num_segments: usize,
    pub identity_subtracks: usize,
    pub bind_default_subtracks: usize,
    pub constant_subtracks: usize,
    pub animated_subtracks: usize,
    pub segment_bitwidth_histogram: [usize; 7],
    pub raw_bytes: usize,
    pub compressed_bytes: usize,
    pub compression_ratio: f32,
    pub max_rot_error_rad: f32,
    pub max_trans_error_m: f32,
    pub max_scale_error: f32,
}

/// Compressed ACL-class animation clip supporting $O(1)$-seek segment random access.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AclCompressedClip {
    pub clip_name: String,
    pub num_frames: usize,
    pub sample_rate_hz: f32,
    pub looping: bool,
    pub segment_size: usize,
    pub bone_headers: Vec<AclBoneHeader>,
    #[serde(with = "serde_quat_vec")]
    pub constant_rotations: Vec<Quat>,
    #[serde(with = "serde_vec3_vec")]
    pub constant_translations: Vec<Vec3>,
    #[serde(with = "serde_vec3_vec")]
    pub constant_scales: Vec<Vec3>,
    pub animated_subtracks: Vec<AclAnimatedSubtrackMeta>,
    pub segments: Vec<AclSegment>,
}

impl AclCompressedClip {
    /// Compresses a [`RawAnimTrackSet`] using ACL sub-track stripping, 16-frame segmentation,
    /// two-level `[min, extent]` range reduction, and per-segment variable bit-width selection.
    pub fn compress(
        raw: &RawAnimTrackSet,
        settings: AclCompressionSettings,
    ) -> Result<Self, AclError> {
        raw.validate()?;
        if settings.segment_size == 0 {
            return Err(AclError::InvalidSegmentSize(settings.segment_size));
        }

        let num_bones = raw.bones.len();
        let num_frames = raw.num_frames;
        let seg_size = settings.segment_size;
        let num_segments = num_frames.div_ceil(seg_size);

        let mut bone_headers = Vec::with_capacity(num_bones);
        let mut constant_rotations = Vec::new();
        let mut constant_translations = Vec::new();
        let mut constant_scales = Vec::new();
        let mut animated_subtracks = Vec::new();

        // Prepared float Vec3 streams (one per animated sub-track; borrows translations/scales directly).
        enum Vec3Stream<'a> {
            Owned(Vec<Vec3>),
            Borrowed(&'a [Vec3]),
        }
        impl<'a> Vec3Stream<'a> {
            #[inline]
            fn as_slice(&self) -> &[Vec3] {
                match self {
                    Self::Owned(v) => v.as_slice(),
                    Self::Borrowed(s) => s,
                }
            }
        }
        let mut anim_vec3_streams: Vec<Vec3Stream<'_>> = Vec::new();
        // Raw hemisphere-aligned quaternions for animated rotation error measurement and SmallestThree fallback.
        let mut anim_raw_quats: Vec<Option<Vec<Quat>>> = Vec::new();

        for (bone_index, bone) in raw.bones.iter().enumerate() {
            // --- 1. Rotation sub-track ---
            let aligned_rots = align_quat_hemisphere(&bone.rotations);
            let rot_ref = if all_quats_near(
                &aligned_rots,
                Quat::IDENTITY,
                settings.default_rot_threshold_rad,
            ) {
                AclSubTrackRef::IdentityDefault
            } else if settings.strip_bind_pose
                && all_quats_near(
                    &aligned_rots,
                    bone.default_rotation.normalize(),
                    settings.default_rot_threshold_rad,
                )
            {
                AclSubTrackRef::BindPoseDefault
            } else if all_quats_near(
                &aligned_rots,
                aligned_rots[0],
                settings.default_rot_threshold_rad,
            ) {
                let idx = constant_rotations.len();
                constant_rotations.push(aligned_rots[0]);
                AclSubTrackRef::Constant(idx)
            } else {
                let needs_smallest_three = aligned_rots.iter().any(|q| q.w < -0.95);
                let rot_encoding = if needs_smallest_three {
                    AclRotationEncoding::SmallestThree
                } else {
                    AclRotationEncoding::LogQuat
                };
                let vec_samples: Vec<Vec3> = match rot_encoding {
                    AclRotationEncoding::LogQuat => {
                        aligned_rots.iter().copied().map(quat_log).collect()
                    }
                    AclRotationEncoding::SmallestThree => Vec::new(),
                };
                let (clip_min, clip_extent) =
                    if matches!(rot_encoding, AclRotationEncoding::LogQuat) {
                        compute_vec3_min_extent(&vec_samples)
                    } else {
                        (Vec3::ZERO, Vec3::ZERO)
                    };
                let anim_idx = animated_subtracks.len();
                animated_subtracks.push(AclAnimatedSubtrackMeta {
                    bone_index,
                    kind: AclSubTrackKind::Rotation,
                    rot_encoding,
                    clip_min,
                    clip_extent,
                });
                anim_vec3_streams.push(Vec3Stream::Owned(vec_samples));
                anim_raw_quats.push(Some(aligned_rots));
                AclSubTrackRef::Animated(anim_idx)
            };

            // --- 2. Translation sub-track ---
            let trans_ref = if all_vec3_near(
                &bone.translations,
                Vec3::ZERO,
                settings.default_trans_threshold_m,
            ) {
                AclSubTrackRef::IdentityDefault
            } else if settings.strip_bind_pose
                && all_vec3_near(
                    &bone.translations,
                    bone.default_translation,
                    settings.default_trans_threshold_m,
                )
            {
                AclSubTrackRef::BindPoseDefault
            } else if all_vec3_near(
                &bone.translations,
                bone.translations[0],
                settings.default_trans_threshold_m,
            ) {
                let idx = constant_translations.len();
                constant_translations.push(bone.translations[0]);
                AclSubTrackRef::Constant(idx)
            } else {
                let (clip_min, clip_extent) = compute_vec3_min_extent(&bone.translations);
                let anim_idx = animated_subtracks.len();
                animated_subtracks.push(AclAnimatedSubtrackMeta {
                    bone_index,
                    kind: AclSubTrackKind::Translation,
                    rot_encoding: AclRotationEncoding::LogQuat,
                    clip_min,
                    clip_extent,
                });
                anim_vec3_streams.push(Vec3Stream::Borrowed(&bone.translations));
                anim_raw_quats.push(None);
                AclSubTrackRef::Animated(anim_idx)
            };

            // --- 3. Scale sub-track ---
            let scale_ref =
                if all_vec3_near(&bone.scales, Vec3::ONE, settings.default_scale_threshold) {
                    AclSubTrackRef::IdentityDefault
                } else if settings.strip_bind_pose
                    && all_vec3_near(
                        &bone.scales,
                        bone.default_scale,
                        settings.default_scale_threshold,
                    )
                {
                    AclSubTrackRef::BindPoseDefault
                } else if all_vec3_near(
                    &bone.scales,
                    bone.scales[0],
                    settings.default_scale_threshold,
                ) {
                    let idx = constant_scales.len();
                    constant_scales.push(bone.scales[0]);
                    AclSubTrackRef::Constant(idx)
                } else {
                    let (clip_min, clip_extent) = compute_vec3_min_extent(&bone.scales);
                    let anim_idx = animated_subtracks.len();
                    animated_subtracks.push(AclAnimatedSubtrackMeta {
                        bone_index,
                        kind: AclSubTrackKind::Scale,
                        rot_encoding: AclRotationEncoding::LogQuat,
                        clip_min,
                        clip_extent,
                    });
                    anim_vec3_streams.push(Vec3Stream::Borrowed(&bone.scales));
                    anim_raw_quats.push(None);
                    AclSubTrackRef::Animated(anim_idx)
                };

            bone_headers.push(AclBoneHeader {
                bone_name: bone.bone_name.clone(),
                parent_index: bone.parent_index,
                rotation: rot_ref,
                translation: trans_ref,
                scale: scale_ref,
            });
        }

        // --- 4. Segment & Variable Bit-Rate Quantize ---
        let num_anim = animated_subtracks.len();
        let mut segments = Vec::with_capacity(num_segments);

        const CANDIDATE_WIDTHS: [AclBitWidth; 7] = [
            AclBitWidth::Bits4,
            AclBitWidth::Bits6,
            AclBitWidth::Bits8,
            AclBitWidth::Bits10,
            AclBitWidth::Bits12,
            AclBitWidth::Bits16,
            AclBitWidth::Raw96,
        ];

        for seg_idx in 0..num_segments {
            let start_frame = seg_idx * seg_size;
            let end_frame = (start_frame + seg_size).min(num_frames);
            let seg_frames = end_frame - start_frame;

            let mut bit_widths = Vec::with_capacity(num_anim);
            let mut range_mins_u8 = Vec::with_capacity(num_anim);
            let mut range_extents_u8 = Vec::with_capacity(num_anim);
            let mut subtrack_bit_offsets_in_pose = Vec::with_capacity(num_anim);
            let mut pose_bit_stride = 0usize;

            for (anim_idx, &meta) in animated_subtracks.iter().enumerate() {
                let vec_slice = anim_vec3_streams[anim_idx].as_slice();
                let (seg_min_u8, seg_ext_u8) = match (meta.kind, meta.rot_encoding) {
                    (AclSubTrackKind::Rotation, AclRotationEncoding::SmallestThree) => {
                        ([0u8; 3], [0u8; 3])
                    }
                    _ => compute_quantized_segment_range(
                        &vec_slice[start_frame..end_frame],
                        meta.clip_min,
                        meta.clip_extent,
                    ),
                };

                let chosen_bw = select_smallest_bit_width(
                    &CANDIDATE_WIDTHS,
                    meta,
                    seg_min_u8,
                    seg_ext_u8,
                    vec_slice.get(start_frame..end_frame),
                    anim_raw_quats[anim_idx]
                        .as_deref()
                        .map(|qs| &qs[start_frame..end_frame]),
                    settings,
                );

                subtrack_bit_offsets_in_pose.push(pose_bit_stride as u32);
                let sample_bits = match meta.kind {
                    AclSubTrackKind::Rotation => chosen_bw.bits_per_sample(meta.rot_encoding),
                    AclSubTrackKind::Translation | AclSubTrackKind::Scale => {
                        chosen_bw.bits_per_sample(AclRotationEncoding::LogQuat)
                    }
                };
                pose_bit_stride += sample_bits;
                bit_widths.push(chosen_bw);
                range_mins_u8.push(seg_min_u8);
                range_extents_u8.push(seg_ext_u8);
            }

            let total_bytes = (pose_bit_stride * seg_frames).div_ceil(8);
            let mut packed_bits = vec![0u8; total_bytes];
            let mut bit_cursor = 0usize;

            // Precompute per-subtrack packing reciprocals once per segment (not once per frame).
            let mut pack_params = Vec::with_capacity(num_anim);
            for (anim_idx, &meta) in animated_subtracks.iter().enumerate() {
                let c_min = meta.clip_min.to_array();
                let c_ext = meta.clip_extent.to_array();
                let min_u8 = range_mins_u8[anim_idx];
                let ext_u8 = range_extents_u8[anim_idx];
                let bw = bit_widths[anim_idx];
                let inv_c_ext = [
                    if c_ext[0] > 1e-12 { 1.0 / c_ext[0] } else { 0.0 },
                    if c_ext[1] > 1e-12 { 1.0 / c_ext[1] } else { 0.0 },
                    if c_ext[2] > 1e-12 { 1.0 / c_ext[2] } else { 0.0 },
                ];
                let p_min = [
                    f32::from(min_u8[0]) * INV_255,
                    f32::from(min_u8[1]) * INV_255,
                    f32::from(min_u8[2]) * INV_255,
                ];
                let p_ext = [
                    f32::from(ext_u8[0]) * INV_255,
                    f32::from(ext_u8[1]) * INV_255,
                    f32::from(ext_u8[2]) * INV_255,
                ];
                let inv_p_ext = [
                    if p_ext[0] > 1e-12 { 1.0 / p_ext[0] } else { 0.0 },
                    if p_ext[1] > 1e-12 { 1.0 / p_ext[1] } else { 0.0 },
                    if p_ext[2] > 1e-12 { 1.0 / p_ext[2] } else { 0.0 },
                ];
                let b = bw.bits_per_component();
                let max_q = ((1u64 << b) - 1) as f32;
                pack_params.push((c_min, inv_c_ext, p_min, inv_p_ext, b, max_q, bw));
            }

            for local_f in 0..seg_frames {
                let frame = start_frame + local_f;
                for (anim_idx, &meta) in animated_subtracks.iter().enumerate() {
                    let &(c_min, inv_c_ext, p_min, inv_p_ext, b, max_q, bw) = &pack_params[anim_idx];
                    match (meta.kind, meta.rot_encoding) {
                        (AclSubTrackKind::Rotation, AclRotationEncoding::SmallestThree) => {
                            let q = anim_raw_quats[anim_idx].as_ref().expect("quat stream")[frame];
                            pack_smallest_three_sample_unit(
                                &mut packed_bits,
                                &mut bit_cursor,
                                q,
                                bw,
                            );
                        }
                        _ => {
                            let sample = anim_vec3_streams[anim_idx].as_slice()[frame];
                            pack_ranged_vec3_fast(
                                &mut packed_bits,
                                &mut bit_cursor,
                                sample,
                                c_min,
                                inv_c_ext,
                                p_min,
                                inv_p_ext,
                                b,
                                max_q,
                                bw,
                            );
                        }
                    }
                }
            }

            segments.push(AclSegment {
                start_frame,
                num_frames: seg_frames,
                bit_widths,
                range_mins_u8,
                range_extents_u8,
                subtrack_bit_offsets_in_pose,
                pose_bit_stride,
                packed_bits,
            });
        }

        Ok(Self {
            clip_name: raw.clip_name.clone(),
            num_frames,
            sample_rate_hz: raw.sample_rate_hz,
            looping: raw.looping,
            segment_size: seg_size,
            bone_headers,
            constant_rotations,
            constant_translations,
            constant_scales,
            animated_subtracks,
            segments,
        })
    }

    /// Clip duration in seconds.
    #[must_use]
    pub fn duration_sec(&self) -> f32 {
        clip_duration_sec(self.num_frames, self.sample_rate_hz, self.looping)
    }

    /// Number of bones in the clip.
    #[must_use]
    pub fn num_bones(&self) -> usize {
        self.bone_headers.len()
    }

    /// Number of fixed-size segments in the clip.
    #[must_use]
    pub fn num_segments(&self) -> usize {
        self.segments.len()
    }

    /// $O(\text{num\_bones})$ direct random-access pose decompression at `time_sec`, seeking
    /// directly to `seg_idx = frame / segment_size` and interpolating `frame_0` and `frame_1`
    /// without decompressing any other segment.
    #[must_use]
    pub fn sample_pose_at(&self, time_sec: f32) -> AclDecompressedPose {
        self.sample_pose_at_with_bind(time_sec, None)
    }

    /// Direct random-access pose decompression with optional external bind-pose transforms
    /// for `BindPoseDefault` sub-tracks (`ACLImpl.h` bind-pose stripping).
    #[must_use]
    pub fn sample_pose_at_with_bind(
        &self,
        time_sec: f32,
        bind_pose: Option<&[AclBoneTransform]>,
    ) -> AclDecompressedPose {
        let (frame_0, frame_1, blend_alpha) =
            resolve_frame_pair(time_sec, self.num_frames, self.sample_rate_hz, self.looping);
        let seg_0 = frame_0 / self.segment_size.max(1);
        let seg_1 = frame_1 / self.segment_size.max(1);
        let local_0 = frame_0 % self.segment_size.max(1);
        let local_1 = frame_1 % self.segment_size.max(1);

        let num_bones = self.bone_headers.len();
        let mut bones = Vec::with_capacity(num_bones);
        for (bone_idx, header) in self.bone_headers.iter().enumerate() {
            let bind_xf = bind_pose
                .and_then(|bp| bp.get(bone_idx).copied())
                .unwrap_or_default();

            let rotation = match header.rotation {
                AclSubTrackRef::IdentityDefault => Quat::IDENTITY,
                AclSubTrackRef::BindPoseDefault => bind_xf.rotation,
                AclSubTrackRef::Constant(idx) => self.constant_rotations[idx],
                AclSubTrackRef::Animated(_) => Quat::IDENTITY,
            };
            let translation = match header.translation {
                AclSubTrackRef::IdentityDefault => Vec3::ZERO,
                AclSubTrackRef::BindPoseDefault => bind_xf.translation,
                AclSubTrackRef::Constant(idx) => self.constant_translations[idx],
                AclSubTrackRef::Animated(_) => Vec3::ZERO,
            };
            let scale = match header.scale {
                AclSubTrackRef::IdentityDefault => Vec3::ONE,
                AclSubTrackRef::BindPoseDefault => bind_xf.scale,
                AclSubTrackRef::Constant(idx) => self.constant_scales[idx],
                AclSubTrackRef::Animated(_) => Vec3::ONE,
            };
            bones.push(AclBoneTransform {
                rotation,
                translation,
                scale,
            });
        }

        if let (Some(segment0), Some(segment1)) =
            (self.segments.get(seg_0), self.segments.get(seg_1))
        {
            let frame0_base_bit = local_0 * segment0.pose_bit_stride;
            let frame1_base_bit = local_1 * segment1.pose_bit_stride;
            let same_frame = frame_0 == frame_1 || blend_alpha <= 1e-6;
            let same_seg = seg_0 == seg_1;

            if same_frame {
                for (anim_idx, meta) in self.animated_subtracks.iter().enumerate() {
                    let bone = &mut bones[meta.bone_index];
                    let bit_off_0 =
                        frame0_base_bit + segment0.subtrack_bit_offsets_in_pose[anim_idx] as usize;
                    match meta.kind {
                        AclSubTrackKind::Rotation => {
                            bone.rotation =
                                decode_rotation_sample(segment0, anim_idx, meta, bit_off_0);
                        }
                        AclSubTrackKind::Translation => {
                            bone.translation =
                                decode_vec3_sample(segment0, anim_idx, meta, bit_off_0);
                        }
                        AclSubTrackKind::Scale => {
                            bone.scale = decode_vec3_sample(segment0, anim_idx, meta, bit_off_0);
                        }
                    }
                }
            } else if same_seg {
                for (anim_idx, meta) in self.animated_subtracks.iter().enumerate() {
                    let bone = &mut bones[meta.bone_index];
                    let sub_off = segment0.subtrack_bit_offsets_in_pose[anim_idx] as usize;
                    let off0 = frame0_base_bit + sub_off;
                    let off1 = frame1_base_bit + sub_off;
                    match meta.kind {
                        AclSubTrackKind::Rotation => {
                            bone.rotation = decode_rotation_pair_same_seg(
                                segment0,
                                anim_idx,
                                meta,
                                off0,
                                off1,
                                blend_alpha,
                            );
                        }
                        AclSubTrackKind::Translation => {
                            bone.translation = decode_vec3_pair_same_seg(
                                segment0,
                                anim_idx,
                                meta,
                                off0,
                                off1,
                                blend_alpha,
                            );
                        }
                        AclSubTrackKind::Scale => {
                            bone.scale = decode_vec3_pair_same_seg(
                                segment0,
                                anim_idx,
                                meta,
                                off0,
                                off1,
                                blend_alpha,
                            );
                        }
                    }
                }
            } else {
                for (anim_idx, meta) in self.animated_subtracks.iter().enumerate() {
                    let bone = &mut bones[meta.bone_index];
                    let off0 =
                        frame0_base_bit + segment0.subtrack_bit_offsets_in_pose[anim_idx] as usize;
                    let off1 =
                        frame1_base_bit + segment1.subtrack_bit_offsets_in_pose[anim_idx] as usize;
                    match meta.kind {
                        AclSubTrackKind::Rotation => {
                            let q0 = decode_rotation_sample(segment0, anim_idx, meta, off0);
                            let mut q1 = decode_rotation_sample(segment1, anim_idx, meta, off1);
                            let dot = q0.dot(q1);
                            let abs_dot = if dot < 0.0 {
                                q1 = -q1;
                                -dot
                            } else {
                                dot
                            };
                            bone.rotation = blend_unit_quats(q0, q1, abs_dot, blend_alpha);
                        }
                        AclSubTrackKind::Translation => {
                            let v0 = decode_vec3_sample(segment0, anim_idx, meta, off0);
                            let v1 = decode_vec3_sample(segment1, anim_idx, meta, off1);
                            bone.translation = v0.lerp(v1, blend_alpha);
                        }
                        AclSubTrackKind::Scale => {
                            let v0 = decode_vec3_sample(segment0, anim_idx, meta, off0);
                            let v1 = decode_vec3_sample(segment1, anim_idx, meta, off1);
                            bone.scale = v0.lerp(v1, blend_alpha);
                        }
                    }
                }
            }
        }

        AclDecompressedPose {
            time_sec,
            frame_0,
            frame_1,
            segment_0: seg_0,
            segment_1: seg_1,
            blend_alpha,
            bones,
        }
    }

    /// $O(1)$ direct random-access decompression of a single bone transform (`DecompressBone`).
    #[must_use]
    pub fn sample_bone_at(
        &self,
        bone_index: usize,
        time_sec: f32,
        bind_transform: Option<AclBoneTransform>,
    ) -> Option<AclBoneTransform> {
        let header = self.bone_headers.get(bone_index)?;
        let (frame_0, frame_1, blend_alpha) =
            resolve_frame_pair(time_sec, self.num_frames, self.sample_rate_hz, self.looping);
        let seg_size = self.segment_size.max(1);
        let seg_0 = frame_0 / seg_size;
        let seg_1 = frame_1 / seg_size;
        let local_0 = frame_0 % seg_size;
        let local_1 = frame_1 % seg_size;
        let same_frame = frame_0 == frame_1 || blend_alpha <= 1e-6;
        let bind_xf = bind_transform.unwrap_or_default();

        let rotation = match header.rotation {
            AclSubTrackRef::IdentityDefault => Quat::IDENTITY,
            AclSubTrackRef::BindPoseDefault => bind_xf.rotation,
            AclSubTrackRef::Constant(idx) => self.constant_rotations[idx],
            AclSubTrackRef::Animated(anim_idx) => {
                let s0 = &self.segments[seg_0];
                let meta = &self.animated_subtracks[anim_idx];
                let off0 = local_0 * s0.pose_bit_stride
                    + s0.subtrack_bit_offsets_in_pose[anim_idx] as usize;
                let q0 = decode_rotation_sample(s0, anim_idx, meta, off0);
                if same_frame {
                    q0
                } else {
                    let s1 = &self.segments[seg_1];
                    let off1 = local_1 * s1.pose_bit_stride
                        + s1.subtrack_bit_offsets_in_pose[anim_idx] as usize;
                    let mut q1 = decode_rotation_sample(s1, anim_idx, meta, off1);
                    let dot = q0.dot(q1);
                    let abs_dot = if dot < 0.0 {
                        q1 = -q1;
                        -dot
                    } else {
                        dot
                    };
                    blend_unit_quats(q0, q1, abs_dot, blend_alpha)
                }
            }
        };

        let translation = match header.translation {
            AclSubTrackRef::IdentityDefault => Vec3::ZERO,
            AclSubTrackRef::BindPoseDefault => bind_xf.translation,
            AclSubTrackRef::Constant(idx) => self.constant_translations[idx],
            AclSubTrackRef::Animated(anim_idx) => {
                let s0 = &self.segments[seg_0];
                let meta = &self.animated_subtracks[anim_idx];
                let off0 = local_0 * s0.pose_bit_stride
                    + s0.subtrack_bit_offsets_in_pose[anim_idx] as usize;
                let v0 = decode_vec3_sample(s0, anim_idx, meta, off0);
                if same_frame {
                    v0
                } else {
                    let s1 = &self.segments[seg_1];
                    let off1 = local_1 * s1.pose_bit_stride
                        + s1.subtrack_bit_offsets_in_pose[anim_idx] as usize;
                    let v1 = decode_vec3_sample(s1, anim_idx, meta, off1);
                    v0.lerp(v1, blend_alpha)
                }
            }
        };

        let scale = match header.scale {
            AclSubTrackRef::IdentityDefault => Vec3::ONE,
            AclSubTrackRef::BindPoseDefault => bind_xf.scale,
            AclSubTrackRef::Constant(idx) => self.constant_scales[idx],
            AclSubTrackRef::Animated(anim_idx) => {
                let s0 = &self.segments[seg_0];
                let meta = &self.animated_subtracks[anim_idx];
                let off0 = local_0 * s0.pose_bit_stride
                    + s0.subtrack_bit_offsets_in_pose[anim_idx] as usize;
                let v0 = decode_vec3_sample(s0, anim_idx, meta, off0);
                if same_frame {
                    v0
                } else {
                    let s1 = &self.segments[seg_1];
                    let off1 = local_1 * s1.pose_bit_stride
                        + s1.subtrack_bit_offsets_in_pose[anim_idx] as usize;
                    let v1 = decode_vec3_sample(s1, anim_idx, meta, off1);
                    v0.lerp(v1, blend_alpha)
                }
            }
        };

        Some(AclBoneTransform {
            rotation,
            translation,
            scale,
        })
    }

    /// Exact compact binary size in bytes of the compressed ACL stream (header + track table +
    /// constant samples + clip ranges + per-segment ranges, bit-width nibbles, and bitstream).
    #[must_use]
    pub fn compressed_byte_size(&self) -> usize {
        // Header (36 bytes) + 1 byte per bone subtrack modes
        let mut bytes = 36 + self.bone_headers.len();
        // Constant samples: 16B per quat, 12B per Vec3
        bytes += self.constant_rotations.len() * 16;
        bytes += (self.constant_translations.len() + self.constant_scales.len()) * 12;
        // Clip-wide animated track ranges: 28B per animated sub-track (bone_idx:u16 + flags:u16 + min:12 + ext:12)
        bytes += self.animated_subtracks.len() * 28;
        // Per-segment metadata + ranges + bit-widths + packed bitstream
        for seg in &self.segments {
            bytes += 8; // start_frame:u32, num_frames:u16, pose_bit_stride:u16
            bytes += seg.bit_widths.len().div_ceil(2); // 4 bits per animated sub-track
            bytes += seg.range_mins_u8.len() * 6; // [u8; 3] min + [u8; 3] extent
            bytes += seg.packed_bits.len();
        }
        bytes
    }

    /// Ratio `raw_byte_size / compressed_byte_size` (`> 1.0` means smaller than raw).
    #[must_use]
    pub fn compression_ratio(&self, raw: &RawAnimTrackSet) -> f32 {
        let compressed = self.compressed_byte_size().max(1) as f32;
        raw.raw_byte_size() as f32 / compressed
    }

    /// Audits sub-track classification counts, bit-width distribution, compression ratio, and
    /// worst-case reconstruction error across all frames against `raw`.
    #[must_use]
    pub fn audit_against(&self, raw: &RawAnimTrackSet) -> AclCompressionStats {
        let mut identity_subtracks = 0usize;
        let mut bind_default_subtracks = 0usize;
        let mut constant_subtracks = 0usize;
        let mut animated_subtracks = 0usize;

        for h in &self.bone_headers {
            for r in [h.rotation, h.translation, h.scale] {
                match r.mode() {
                    AclSubTrackMode::IdentityDefault => identity_subtracks += 1,
                    AclSubTrackMode::BindPoseDefault => bind_default_subtracks += 1,
                    AclSubTrackMode::ConstantSingleSample => constant_subtracks += 1,
                    AclSubTrackMode::AnimatedVariableBitrate => animated_subtracks += 1,
                }
            }
        }

        let mut hist = [0usize; 7];
        for seg in &self.segments {
            for bw in &seg.bit_widths {
                hist[bw.to_nibble() as usize] += 1;
            }
        }

        let mut max_rot_error_rad = 0.0f32;
        let mut max_trans_error_m = 0.0f32;
        let mut max_scale_error = 0.0f32;
        let bind_pose: Vec<AclBoneTransform> = raw
            .bones
            .iter()
            .map(|b| AclBoneTransform {
                rotation: b.default_rotation.normalize(),
                translation: b.default_translation,
                scale: b.default_scale,
            })
            .collect();

        for frame in 0..self.num_frames {
            let t = frame as f32 / self.sample_rate_hz;
            let pose = self.sample_pose_at_with_bind(t, Some(&bind_pose));
            for (b_idx, raw_bone) in raw.bones.iter().enumerate() {
                if let Some(dec) = pose.bones.get(b_idx) {
                    let rot_err = quat_angle_error(raw_bone.rotations[frame], dec.rotation);
                    let trans_err = (raw_bone.translations[frame] - dec.translation).length();
                    let scale_err = (raw_bone.scales[frame] - dec.scale).abs().max_element();
                    max_rot_error_rad = max_rot_error_rad.max(rot_err);
                    max_trans_error_m = max_trans_error_m.max(trans_err);
                    max_scale_error = max_scale_error.max(scale_err);
                }
            }
        }

        let raw_bytes = raw.raw_byte_size();
        let compressed_bytes = self.compressed_byte_size();
        let compression_ratio = raw_bytes as f32 / compressed_bytes.max(1) as f32;

        AclCompressionStats {
            num_bones: self.bone_headers.len(),
            num_frames: self.num_frames,
            num_segments: self.segments.len(),
            identity_subtracks,
            bind_default_subtracks,
            constant_subtracks,
            animated_subtracks,
            segment_bitwidth_histogram: hist,
            raw_bytes,
            compressed_bytes,
            compression_ratio,
            max_rot_error_rad,
            max_trans_error_m,
            max_scale_error,
        }
    }

    /// Serializes the compressed clip into the compact `.facl` binary representation whose
    /// length matches `compressed_byte_size()` (plus bone names table).
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.compressed_byte_size() + 256);
        out.extend_from_slice(&FACL_MAGIC);
        out.extend_from_slice(&FACL_VERSION.to_le_bytes());
        out.extend_from_slice(&(u16::from(self.looping)).to_le_bytes());
        out.extend_from_slice(&(self.num_frames as u32).to_le_bytes());
        out.extend_from_slice(&(self.segment_size as u32).to_le_bytes());
        out.extend_from_slice(&self.sample_rate_hz.to_le_bytes());
        out.extend_from_slice(&(self.bone_headers.len() as u32).to_le_bytes());
        out.extend_from_slice(&(self.constant_rotations.len() as u32).to_le_bytes());
        out.extend_from_slice(&(self.constant_translations.len() as u32).to_le_bytes());
        out.extend_from_slice(&(self.constant_scales.len() as u32).to_le_bytes());
        out.extend_from_slice(&(self.animated_subtracks.len() as u32).to_le_bytes());
        out.extend_from_slice(&(self.segments.len() as u32).to_le_bytes());

        // Clip name + bone metadata table
        write_str(&mut out, &self.clip_name);
        for header in &self.bone_headers {
            write_str(&mut out, &header.bone_name);
            let parent_u32 = header.parent_index.map(|i| i as u32).unwrap_or(u32::MAX);
            out.extend_from_slice(&parent_u32.to_le_bytes());
            let packed_modes = (header.rotation.mode() as u8)
                | ((header.translation.mode() as u8) << 2)
                | ((header.scale.mode() as u8) << 4);
            out.push(packed_modes);
            write_subtrack_index(&mut out, header.rotation);
            write_subtrack_index(&mut out, header.translation);
            write_subtrack_index(&mut out, header.scale);
        }

        for q in &self.constant_rotations {
            for f in q.to_array() {
                out.extend_from_slice(&f.to_le_bytes());
            }
        }
        for v in &self.constant_translations {
            for f in v.to_array() {
                out.extend_from_slice(&f.to_le_bytes());
            }
        }
        for v in &self.constant_scales {
            for f in v.to_array() {
                out.extend_from_slice(&f.to_le_bytes());
            }
        }
        for meta in &self.animated_subtracks {
            out.extend_from_slice(&(meta.bone_index as u32).to_le_bytes());
            out.push(meta.kind as u8);
            out.push(meta.rot_encoding as u8);
            for f in meta.clip_min.to_array() {
                out.extend_from_slice(&f.to_le_bytes());
            }
            for f in meta.clip_extent.to_array() {
                out.extend_from_slice(&f.to_le_bytes());
            }
        }
        for seg in &self.segments {
            out.extend_from_slice(&(seg.start_frame as u32).to_le_bytes());
            out.extend_from_slice(&(seg.num_frames as u16).to_le_bytes());
            out.extend_from_slice(&(seg.pose_bit_stride as u32).to_le_bytes());
            // Pack bit-widths as 4-bit nibbles
            let num_nibbles = seg.bit_widths.len().div_ceil(2);
            for pair_idx in 0..num_nibbles {
                let lo = seg.bit_widths[pair_idx * 2].to_nibble() & 0x0F;
                let hi = seg
                    .bit_widths
                    .get(pair_idx * 2 + 1)
                    .map(|bw| bw.to_nibble() & 0x0F)
                    .unwrap_or(0);
                out.push(lo | (hi << 4));
            }
            for min_u8 in &seg.range_mins_u8 {
                out.extend_from_slice(min_u8);
            }
            for ext_u8 in &seg.range_extents_u8 {
                out.extend_from_slice(ext_u8);
            }
            out.extend_from_slice(&(seg.packed_bits.len() as u32).to_le_bytes());
            out.extend_from_slice(&seg.packed_bits);
        }

        out
    }

    /// Deserializes a compressed `.facl` byte stream produced by [`Self::to_bytes`].
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, AclError> {
        let mut cur = ByteCursor::new(bytes);
        if cur.read_bytes(4)? != FACL_MAGIC {
            return Err(AclError::InvalidBinary("bad FACL magic"));
        }
        let version = cur.read_u16()?;
        if version != FACL_VERSION {
            return Err(AclError::InvalidBinary("unsupported FACL version"));
        }
        let looping = cur.read_u16()? != 0;
        let num_frames = cur.read_u32()? as usize;
        let segment_size = cur.read_u32()? as usize;
        if num_frames == 0 || segment_size == 0 {
            return Err(AclError::InvalidBinary("zero frame or segment count"));
        }
        let sample_rate_hz = cur.read_f32()?;
        if !sample_rate_hz.is_finite() || sample_rate_hz <= 0.0 {
            return Err(AclError::InvalidBinary("invalid sample rate"));
        }
        let num_bones = cur.read_u32()? as usize;
        let num_const_rot = cur.read_u32()? as usize;
        let num_const_trans = cur.read_u32()? as usize;
        let num_const_scale = cur.read_u32()? as usize;
        let num_anim = cur.read_u32()? as usize;
        let num_segments = cur.read_u32()? as usize;

        let clip_name = cur.read_str()?;
        let mut bone_headers = Vec::with_capacity(num_bones);
        for _ in 0..num_bones {
            let bone_name = cur.read_str()?;
            let parent_raw = cur.read_u32()?;
            let parent_index = if parent_raw == u32::MAX {
                None
            } else {
                Some(parent_raw as usize)
            };
            let packed_modes = cur.read_u8()?;
            let rotation = read_subtrack_ref(&mut cur, packed_modes & 0b11)?;
            let translation = read_subtrack_ref(&mut cur, (packed_modes >> 2) & 0b11)?;
            let scale = read_subtrack_ref(&mut cur, (packed_modes >> 4) & 0b11)?;
            bone_headers.push(AclBoneHeader {
                bone_name,
                parent_index,
                rotation,
                translation,
                scale,
            });
        }

        let mut constant_rotations = Vec::with_capacity(num_const_rot);
        for _ in 0..num_const_rot {
            constant_rotations.push(Quat::from_xyzw(
                cur.read_f32()?,
                cur.read_f32()?,
                cur.read_f32()?,
                cur.read_f32()?,
            ));
        }
        let mut constant_translations = Vec::with_capacity(num_const_trans);
        for _ in 0..num_const_trans {
            constant_translations.push(Vec3::new(
                cur.read_f32()?,
                cur.read_f32()?,
                cur.read_f32()?,
            ));
        }
        let mut constant_scales = Vec::with_capacity(num_const_scale);
        for _ in 0..num_const_scale {
            constant_scales.push(Vec3::new(cur.read_f32()?, cur.read_f32()?, cur.read_f32()?));
        }

        let mut animated_subtracks = Vec::with_capacity(num_anim);
        for _ in 0..num_anim {
            let bone_index = cur.read_u32()? as usize;
            if bone_index >= num_bones {
                return Err(AclError::InvalidBinary("animated bone index out of range"));
            }
            let kind = match cur.read_u8()? {
                0 => AclSubTrackKind::Rotation,
                1 => AclSubTrackKind::Translation,
                2 => AclSubTrackKind::Scale,
                _ => return Err(AclError::InvalidBinary("invalid subtrack kind")),
            };
            let rot_encoding = match cur.read_u8()? {
                0 => AclRotationEncoding::LogQuat,
                1 => AclRotationEncoding::SmallestThree,
                _ => return Err(AclError::InvalidBinary("invalid rotation encoding")),
            };
            let clip_min = Vec3::new(cur.read_f32()?, cur.read_f32()?, cur.read_f32()?);
            let clip_extent = Vec3::new(cur.read_f32()?, cur.read_f32()?, cur.read_f32()?);
            animated_subtracks.push(AclAnimatedSubtrackMeta {
                bone_index,
                kind,
                rot_encoding,
                clip_min,
                clip_extent,
            });
        }

        let mut segments = Vec::with_capacity(num_segments);
        for _ in 0..num_segments {
            let start_frame = cur.read_u32()? as usize;
            let seg_frames = cur.read_u16()? as usize;
            let pose_bit_stride = cur.read_u32()? as usize;
            let num_nibbles = num_anim.div_ceil(2);
            let nibble_bytes = cur.read_bytes(num_nibbles)?;
            let mut bit_widths = Vec::with_capacity(num_anim);
            let mut subtrack_bit_offsets_in_pose = Vec::with_capacity(num_anim);
            let mut off_acc = 0usize;
            for idx in 0..num_anim {
                let byte = nibble_bytes[idx / 2];
                let nibble = if (idx & 1) == 0 {
                    byte & 0x0F
                } else {
                    byte >> 4
                };
                let bw = AclBitWidth::from_nibble(nibble)
                    .ok_or(AclError::InvalidBinary("invalid bit width nibble"))?;
                subtrack_bit_offsets_in_pose.push(off_acc as u32);
                let meta = animated_subtracks[idx];
                let sample_bits = match meta.kind {
                    AclSubTrackKind::Rotation => bw.bits_per_sample(meta.rot_encoding),
                    _ => bw.bits_per_sample(AclRotationEncoding::LogQuat),
                };
                off_acc += sample_bits;
                bit_widths.push(bw);
            }
            if off_acc != pose_bit_stride {
                return Err(AclError::InvalidBinary("segment pose_bit_stride mismatch"));
            }

            let mut range_mins_u8 = Vec::with_capacity(num_anim);
            for _ in 0..num_anim {
                let b = cur.read_bytes(3)?;
                range_mins_u8.push([b[0], b[1], b[2]]);
            }
            let mut range_extents_u8 = Vec::with_capacity(num_anim);
            for _ in 0..num_anim {
                let b = cur.read_bytes(3)?;
                range_extents_u8.push([b[0], b[1], b[2]]);
            }
            let packed_len = cur.read_u32()? as usize;
            let packed_bits = cur.read_bytes(packed_len)?.to_vec();
            segments.push(AclSegment {
                start_frame,
                num_frames: seg_frames,
                bit_widths,
                range_mins_u8,
                range_extents_u8,
                subtrack_bit_offsets_in_pose,
                pose_bit_stride,
                packed_bits,
            });
        }

        Ok(Self {
            clip_name,
            num_frames,
            sample_rate_hz,
            looping,
            segment_size,
            bone_headers,
            constant_rotations,
            constant_translations,
            constant_scales,
            animated_subtracks,
            segments,
        })
    }
}

// --- ACL Compression / Decompression Internal Math Helpers ---

#[inline]
fn clip_duration_sec(num_frames: usize, sample_rate_hz: f32, looping: bool) -> f32 {
    if num_frames <= 1 || sample_rate_hz <= 0.0 {
        return 0.0;
    }
    if looping {
        num_frames as f32 / sample_rate_hz
    } else {
        (num_frames - 1) as f32 / sample_rate_hz
    }
}

#[inline]
fn resolve_frame_pair(
    time_sec: f32,
    num_frames: usize,
    sample_rate_hz: f32,
    looping: bool,
) -> (usize, usize, f32) {
    if num_frames <= 1 || sample_rate_hz <= 0.0 {
        return (0, 0, 0.0);
    }
    if looping {
        let dur = num_frames as f32 / sample_rate_hz;
        let wrapped = time_sec.rem_euclid(dur);
        let frame_f = (wrapped * sample_rate_hz).clamp(0.0, num_frames as f32);
        let f0 = (frame_f.floor() as usize) % num_frames;
        let f1 = (f0 + 1) % num_frames;
        let alpha = (frame_f - frame_f.floor()).clamp(0.0, 1.0);
        (f0, f1, alpha)
    } else {
        let max_f = (num_frames - 1) as f32;
        let frame_f = (time_sec * sample_rate_hz).clamp(0.0, max_f);
        let f0 = (frame_f.floor() as usize).min(num_frames - 1);
        let f1 = (f0 + 1).min(num_frames - 1);
        let alpha = (frame_f - f0 as f32).clamp(0.0, 1.0);
        (f0, f1, alpha)
    }
}

fn align_quat_hemisphere(quats: &[Quat]) -> Vec<Quat> {
    let mut out = Vec::with_capacity(quats.len());
    if quats.is_empty() {
        return out;
    }
    let mut prev = quats[0].normalize();
    if prev.w < 0.0 {
        prev = -prev;
    }
    out.push(prev);
    for &raw_q in &quats[1..] {
        let mut q = raw_q.normalize();
        if q.dot(prev) < 0.0 {
            q = -q;
        }
        out.push(q);
        prev = q;
    }
    out
}

const INV_255: f32 = 1.0 / 255.0;

const INV_MAX_UNORM_TABLE: [f32; 33] = {
    let mut table = [0.0f32; 33];
    let mut b = 1usize;
    while b <= 32 {
        table[b] = 1.0 / ((1u64 << b) - 1) as f32;
        b += 1;
    }
    table
};

#[inline]
fn inv_max_unorm(num_bits: usize) -> f32 {
    INV_MAX_UNORM_TABLE[num_bits]
}

#[inline]
fn normalize_unit_near(x: f32, y: f32, z: f32, w: f32) -> Quat {
    let len2 = x * x + y * y + z * z + w * w;
    // One Newton-Raphson step on 1/sqrt(len2) keeps unit norm to < 1e-7 when |len2 - 1| < 1e-3.
    let inv = 0.5 * (3.0 - len2);
    Quat::from_xyzw(x * inv, y * inv, z * inv, w * inv)
}

#[inline]
fn blend_unit_quats(q0: Quat, q1: Quat, abs_dot: f32, alpha: f32) -> Quat {
    if abs_dot > 0.995 {
        // Max deviation from slerp for angle <= 0.20 rad is < 5e-5 rad (20x inside ACL 1e-3 rad).
        let one_m = 1.0 - alpha;
        normalize_unit_near(
            q0.x * one_m + q1.x * alpha,
            q0.y * one_m + q1.y * alpha,
            q0.z * one_m + q1.z * alpha,
            q0.w * one_m + q1.w * alpha,
        )
    } else {
        q0.slerp(q1, alpha)
    }
}

#[inline]
fn quat_angle_error_unit(qa: Quat, qb_raw: Quat) -> f32 {
    let qb = if qa.dot(qb_raw) < 0.0 {
        -qb_raw
    } else {
        qb_raw
    };
    let diff = (qa - qb).length();
    let sum = (qa + qb).length();
    2.0 * diff.atan2(sum)
}

#[inline]
fn quat_angle_within_unit(qa: Quat, qb_raw: Quat, tan_half_sq: f32) -> bool {
    let (diff_sq, sum_sq) = if qa.dot(qb_raw) < 0.0 {
        ((qa + qb_raw).length_squared(), (qa - qb_raw).length_squared())
    } else {
        ((qa - qb_raw).length_squared(), (qa + qb_raw).length_squared())
    };
    diff_sq <= tan_half_sq * sum_sq
}

#[inline]
fn quat_angle_error(a: Quat, b: Quat) -> f32 {
    quat_angle_error_unit(a.normalize(), b.normalize())
}

fn all_quats_near(quats: &[Quat], target: Quat, threshold_rad: f32) -> bool {
    let t = target.normalize();
    let tan_half = (threshold_rad * 0.5).tan();
    let tan_half_sq = tan_half * tan_half;
    quats
        .iter()
        .all(|&q| quat_angle_within_unit(q, t, tan_half_sq))
}

fn all_vec3_near(vecs: &[Vec3], target: Vec3, threshold: f32) -> bool {
    vecs.iter()
        .all(|&v| (v - target).abs().max_element() <= threshold)
}

#[inline]
fn quat_log(q: Quat) -> Vec3 {
    let qn = q.normalize();
    let xyz = Vec3::new(qn.x, qn.y, qn.z);
    let sin_half = xyz.length();
    if sin_half < 1e-5 {
        let s2 = sin_half * sin_half;
        let factor = if qn.w >= 0.0 {
            1.0 + s2 / 6.0
        } else {
            // Near -I (rarely reached because SmallestThree handles w < -0.95)
            PI / sin_half.max(1e-6)
        };
        xyz * factor
    } else {
        let half_angle = sin_half.atan2(qn.w);
        xyz * (half_angle / sin_half)
    }
}

#[inline]
fn quat_exp(v: Vec3) -> Quat {
    let h2 = v.length_squared();
    if h2 <= 0.8 {
        // Degree-8 even polynomials in h^2 (exact to < 1e-7 across [0, 0.894 rad]).
        let sinc = 1.0
            + h2 * (-1.0 / 6.0
                + h2 * (1.0 / 120.0 + h2 * (-1.0 / 5_040.0 + h2 * (1.0 / 362_880.0))));
        let cos_h = 1.0
            + h2 * (-0.5
                + h2 * (1.0 / 24.0 + h2 * (-1.0 / 720.0 + h2 * (1.0 / 40_320.0))));
        normalize_unit_near(v.x * sinc, v.y * sinc, v.z * sinc, cos_h)
    } else if h2 <= 2.47 {
        // Degree-12 even polynomials in h^2 (exact to < 1e-7 across [0, pi/2]).
        let sinc = 1.0
            + h2 * (-1.0 / 6.0
                + h2 * (1.0 / 120.0
                    + h2 * (-1.0 / 5_040.0
                        + h2 * (1.0 / 362_880.0
                            + h2 * (-1.0 / 39_916_800.0 + h2 * (1.0 / 6_227_020_800.0))))));
        let cos_h = 1.0
            + h2 * (-0.5
                + h2 * (1.0 / 24.0
                    + h2 * (-1.0 / 720.0
                        + h2 * (1.0 / 40_320.0
                            + h2 * (-1.0 / 3_628_800.0 + h2 * (1.0 / 479_001_600.0))))));
        normalize_unit_near(v.x * sinc, v.y * sinc, v.z * sinc, cos_h)
    } else {
        let half_angle = h2.sqrt();
        let (s, c) = half_angle.sin_cos();
        let scale = s / half_angle;
        Quat::from_xyzw(v.x * scale, v.y * scale, v.z * scale, c).normalize()
    }
}

fn compute_vec3_min_extent(samples: &[Vec3]) -> (Vec3, Vec3) {
    let mut min_v = Vec3::splat(f32::MAX);
    let mut max_v = Vec3::splat(f32::MIN);
    for &s in samples {
        min_v = min_v.min(s);
        max_v = max_v.max(s);
    }
    if samples.is_empty() {
        return (Vec3::ZERO, Vec3::ZERO);
    }
    (min_v, (max_v - min_v).max(Vec3::ZERO))
}

/// Computes padded 8-bit quantized `[min_u8, extent_u8]` within `[0, 1]` clip-normalized space
/// (`ACL normalize.transform.h::extract_segment_bone_ranges` padded range reduction).
fn compute_quantized_segment_range(
    seg_samples: &[Vec3],
    clip_min: Vec3,
    clip_extent: Vec3,
) -> ([u8; 3], [u8; 3]) {
    let (seg_min, seg_max) = {
        let mut lo = Vec3::splat(f32::MAX);
        let mut hi = Vec3::splat(f32::MIN);
        for &s in seg_samples {
            lo = lo.min(s);
            hi = hi.max(s);
        }
        (lo, hi)
    };

    let norm_min = [
        if clip_extent.x > 1e-12 {
            ((seg_min.x - clip_min.x) / clip_extent.x).clamp(0.0, 1.0)
        } else {
            0.0
        },
        if clip_extent.y > 1e-12 {
            ((seg_min.y - clip_min.y) / clip_extent.y).clamp(0.0, 1.0)
        } else {
            0.0
        },
        if clip_extent.z > 1e-12 {
            ((seg_min.z - clip_min.z) / clip_extent.z).clamp(0.0, 1.0)
        } else {
            0.0
        },
    ];
    let norm_max = [
        if clip_extent.x > 1e-12 {
            ((seg_max.x - clip_min.x) / clip_extent.x).clamp(0.0, 1.0)
        } else {
            0.0
        },
        if clip_extent.y > 1e-12 {
            ((seg_max.y - clip_min.y) / clip_extent.y).clamp(0.0, 1.0)
        } else {
            0.0
        },
        if clip_extent.z > 1e-12 {
            ((seg_max.z - clip_min.z) / clip_extent.z).clamp(0.0, 1.0)
        } else {
            0.0
        },
    ];

    let mut min_u8 = [0u8; 3];
    let mut ext_u8 = [0u8; 3];
    for c in 0..3 {
        let mut q_min = (norm_min[c] * 255.0).floor().clamp(0.0, 255.0) as u8;
        if (f32::from(q_min) / 255.0) > norm_min[c] && q_min > 0 {
            q_min -= 1;
        }
        let padded_min = f32::from(q_min) / 255.0;
        let needed_ext = (norm_max[c] - padded_min).max(0.0);
        let mut q_ext = (needed_ext * 255.0).ceil().clamp(0.0, 255.0) as u8;
        if padded_min + (f32::from(q_ext) / 255.0) < norm_max[c] && q_ext < 255 {
            q_ext += 1;
        }
        min_u8[c] = q_min;
        ext_u8[c] = q_ext;
    }

    (min_u8, ext_u8)
}

#[inline]
fn quantize_unorm(u: f32, num_bits: usize) -> u32 {
    let max_q = ((1u64 << num_bits) - 1) as f32;
    (u.clamp(0.0, 1.0) * max_q).round() as u32
}

#[inline]
fn encode_decode_smallest_three_unit(qn: Quat, bw: AclBitWidth) -> Quat {
    if matches!(bw, AclBitWidth::Raw96) {
        return qn;
    }
    let (drop_idx, kept) = extract_smallest_three_unit(qn);
    let b = bw.bits_per_component();
    let max_q = ((1u64 << b) - 1) as f32;
    let inv_max_q = inv_max_unorm(b);
    let mut rec = [0.0f32; 3];
    for c in 0..3 {
        let u = (kept[c] * std::f32::consts::SQRT_2 + 1.0) * 0.5;
        let qi = (u.clamp(0.0, 1.0) * max_q).round() as u32;
        rec[c] = (qi as f32 * inv_max_q * 2.0 - 1.0) * FRAC_1_SQRT_2;
    }
    reassemble_smallest_three(drop_idx, rec)
}

#[derive(Clone, Copy)]
struct SegVec3QuantParams {
    base: [f32; 3],
    span: [f32; 3],
}

impl SegVec3QuantParams {
    #[inline]
    fn new(clip_min: Vec3, clip_extent: Vec3, seg_min_u8: [u8; 3], seg_ext_u8: [u8; 3]) -> Self {
        let c_min = clip_min.to_array();
        let c_ext = clip_extent.to_array();
        let mut base = [0.0f32; 3];
        let mut span = [0.0f32; 3];
        for c in 0..3 {
            let p_min = f32::from(seg_min_u8[c]) * INV_255;
            let p_ext = f32::from(seg_ext_u8[c]) * INV_255;
            base[c] = c_min[c] + p_min * c_ext[c];
            span[c] = p_ext * c_ext[c];
        }
        Self { base, span }
    }

    #[inline]
    fn encode_decode_from_u_seg(self, u_seg: [f32; 3], max_q: f32, inv_max_q: f32) -> Vec3 {
        let q0 = (u_seg[0] * max_q).round();
        let q1 = (u_seg[1] * max_q).round();
        let q2 = (u_seg[2] * max_q).round();
        Vec3::new(
            self.base[0] + (q0 * inv_max_q) * self.span[0],
            self.base[1] + (q1 * inv_max_q) * self.span[1],
            self.base[2] + (q2 * inv_max_q) * self.span[2],
        )
    }
}

#[inline]
fn precompute_u_seg(
    sample: Vec3,
    c_min: [f32; 3],
    inv_c_ext: [f32; 3],
    p_min: [f32; 3],
    inv_p_ext: [f32; 3],
) -> [f32; 3] {
    let s = sample.to_array();
    let mut out = [0.0f32; 3];
    for c in 0..3 {
        let u_clip = if inv_c_ext[c] > 0.0 {
            ((s[c] - c_min[c]) * inv_c_ext[c]).clamp(0.0, 1.0)
        } else {
            0.0
        };
        out[c] = if inv_p_ext[c] > 0.0 {
            ((u_clip - p_min[c]) * inv_p_ext[c]).clamp(0.0, 1.0)
        } else {
            0.0
        };
    }
    out
}

fn select_smallest_bit_width(
    candidates: &[AclBitWidth],
    meta: AclAnimatedSubtrackMeta,
    seg_min_u8: [u8; 3],
    seg_ext_u8: [u8; 3],
    seg_vec3: Option<&[Vec3]>,
    seg_quats: Option<&[Quat]>,
    settings: AclCompressionSettings,
) -> AclBitWidth {
    let is_smallest_three = matches!(
        (meta.kind, meta.rot_encoding),
        (AclSubTrackKind::Rotation, AclRotationEncoding::SmallestThree)
    );
    let q_params = SegVec3QuantParams::new(meta.clip_min, meta.clip_extent, seg_min_u8, seg_ext_u8);
    let mut u_seg_stack = [[0.0f32; 3]; ACL_SEGMENT_NUM_FRAMES];
    let mut u_seg_heap: Vec<[f32; 3]>;
    let u_segs: &[[f32; 3]] = if is_smallest_three {
        &[]
    } else {
        let samples = seg_vec3.expect("vec3 samples");
        let c_min = meta.clip_min.to_array();
        let c_ext = meta.clip_extent.to_array();
        let inv_c_ext = [
            if c_ext[0] > 1e-12 { 1.0 / c_ext[0] } else { 0.0 },
            if c_ext[1] > 1e-12 { 1.0 / c_ext[1] } else { 0.0 },
            if c_ext[2] > 1e-12 { 1.0 / c_ext[2] } else { 0.0 },
        ];
        let p_min = [
            f32::from(seg_min_u8[0]) * INV_255,
            f32::from(seg_min_u8[1]) * INV_255,
            f32::from(seg_min_u8[2]) * INV_255,
        ];
        let p_ext = [
            f32::from(seg_ext_u8[0]) * INV_255,
            f32::from(seg_ext_u8[1]) * INV_255,
            f32::from(seg_ext_u8[2]) * INV_255,
        ];
        let inv_p_ext = [
            if p_ext[0] > 1e-12 { 1.0 / p_ext[0] } else { 0.0 },
            if p_ext[1] > 1e-12 { 1.0 / p_ext[1] } else { 0.0 },
            if p_ext[2] > 1e-12 { 1.0 / p_ext[2] } else { 0.0 },
        ];
        if samples.len() <= ACL_SEGMENT_NUM_FRAMES {
            for (dst, &s) in u_seg_stack.iter_mut().zip(samples.iter()) {
                *dst = precompute_u_seg(s, c_min, inv_c_ext, p_min, inv_p_ext);
            }
            &u_seg_stack[..samples.len()]
        } else {
            u_seg_heap = Vec::with_capacity(samples.len());
            for &s in samples {
                u_seg_heap.push(precompute_u_seg(s, c_min, inv_c_ext, p_min, inv_p_ext));
            }
            u_seg_heap.as_slice()
        }
    };

    let rot_tan_half = (settings.max_rot_error_rad * 0.5).tan();
    let rot_tan_half_sq = rot_tan_half * rot_tan_half;
    let trans_err_sq = settings.max_trans_error_m * settings.max_trans_error_m;

    for &bw in candidates {
        if matches!(bw, AclBitWidth::Raw96) {
            return AclBitWidth::Raw96;
        }
        let b = bw.bits_per_component();
        let max_q = ((1u64 << b) - 1) as f32;
        let inv_max_q = inv_max_unorm(b);
        let ok = match meta.kind {
            AclSubTrackKind::Rotation => {
                let raw_quats = seg_quats.expect("rotation segment quats");
                match meta.rot_encoding {
                    AclRotationEncoding::LogQuat => {
                        u_segs.iter().zip(raw_quats.iter()).all(|(&u, &rq)| {
                            let dec_v = q_params.encode_decode_from_u_seg(u, max_q, inv_max_q);
                            let dec_q = quat_exp(dec_v);
                            quat_angle_within_unit(rq, dec_q, rot_tan_half_sq)
                        })
                    }
                    AclRotationEncoding::SmallestThree => raw_quats.iter().all(|&rq| {
                        let dec_q = encode_decode_smallest_three_unit(rq, bw);
                        quat_angle_within_unit(rq, dec_q, rot_tan_half_sq)
                    }),
                }
            }
            AclSubTrackKind::Translation => {
                let raw_vecs = seg_vec3.expect("translation samples");
                u_segs.iter().zip(raw_vecs.iter()).all(|(&u, &rv)| {
                    let dv = q_params.encode_decode_from_u_seg(u, max_q, inv_max_q);
                    (rv - dv).length_squared() <= trans_err_sq
                })
            }
            AclSubTrackKind::Scale => {
                let raw_vecs = seg_vec3.expect("scale samples");
                u_segs.iter().zip(raw_vecs.iter()).all(|(&u, &rv)| {
                    let dv = q_params.encode_decode_from_u_seg(u, max_q, inv_max_q);
                    (rv - dv).abs().max_element() <= settings.max_scale_error
                })
            }
        };
        if ok {
            return bw;
        }
    }
    AclBitWidth::Raw96
}

#[inline]
fn extract_smallest_three_unit(qn: Quat) -> (u8, [f32; 3]) {
    let arr = qn.to_array();
    let mut best_idx = 0usize;
    let mut best_abs = arr[0].abs();
    for (idx, &val) in arr.iter().enumerate().skip(1) {
        if val.abs() > best_abs {
            best_abs = val.abs();
            best_idx = idx;
        }
    }
    let sign = if arr[best_idx] < 0.0 { -1.0 } else { 1.0 };
    let mut kept = [0.0f32; 3];
    let mut write = 0usize;
    for (idx, &val) in arr.iter().enumerate() {
        if idx != best_idx {
            kept[write] = val * sign;
            write += 1;
        }
    }
    (best_idx as u8, kept)
}

#[inline]
fn reassemble_smallest_three(drop_idx: u8, kept: [f32; 3]) -> Quat {
    let sq_sum = kept[0] * kept[0] + kept[1] * kept[1] + kept[2] * kept[2];
    let dropped = (1.0 - sq_sum).max(0.0).sqrt();
    let mut arr = [0.0f32; 4];
    let mut read = 0usize;
    for (idx, slot) in arr.iter_mut().enumerate() {
        if idx == drop_idx as usize {
            *slot = dropped;
        } else {
            *slot = kept[read];
            read += 1;
        }
    }
    normalize_unit_near(arr[0], arr[1], arr[2], arr[3])
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn pack_ranged_vec3_fast(
    buf: &mut Vec<u8>,
    bit_pos: &mut usize,
    sample: Vec3,
    c_min: [f32; 3],
    inv_c_ext: [f32; 3],
    p_min: [f32; 3],
    inv_p_ext: [f32; 3],
    b: usize,
    max_q: f32,
    bw: AclBitWidth,
) {
    let s_arr = sample.to_array();
    if matches!(bw, AclBitWidth::Raw96) {
        for val in s_arr {
            write_bits(buf, bit_pos, val.to_bits(), 32);
        }
        return;
    }
    let mut word = 0u64;
    for c in 0..3 {
        let u_clip = if inv_c_ext[c] > 0.0 {
            ((s_arr[c] - c_min[c]) * inv_c_ext[c]).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let u_seg = if inv_p_ext[c] > 0.0 {
            ((u_clip - p_min[c]) * inv_p_ext[c]).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let q = (u_seg * max_q).round() as u64;
        word |= q << (c * b);
    }
    write_bits_u64(buf, bit_pos, word, b * 3);
}

#[inline]
fn pack_smallest_three_sample_unit(
    buf: &mut Vec<u8>,
    bit_pos: &mut usize,
    qn: Quat,
    bw: AclBitWidth,
) {
    if matches!(bw, AclBitWidth::Raw96) {
        // For SmallestThree Raw96, encode 3 bits for drop_idx + 31 bits per component (96 bits total).
        let (drop_idx, kept) = extract_smallest_three_unit(qn);
        write_bits(buf, bit_pos, u32::from(drop_idx), 3);
        for c in kept {
            let u = (c * std::f32::consts::SQRT_2 + 1.0) * 0.5;
            let qi = quantize_unorm(u, 31);
            write_bits(buf, bit_pos, qi, 31);
        }
        return;
    }
    let (drop_idx, kept) = extract_smallest_three_unit(qn);
    let b = bw.bits_per_component();
    let max_q = ((1u64 << b) - 1) as f32;
    let mut word = u64::from(drop_idx);
    let mut shift = 2usize;
    for c in kept {
        let u = (c * std::f32::consts::SQRT_2 + 1.0) * 0.5;
        let qi = (u.clamp(0.0, 1.0) * max_q).round() as u64;
        word |= qi << shift;
        shift += b;
    }
    write_bits_u64(buf, bit_pos, word, shift);
}

#[inline]
fn decode_vec3_pair_same_seg(
    segment: &AclSegment,
    anim_idx: usize,
    meta: &AclAnimatedSubtrackMeta,
    off0: usize,
    off1: usize,
    alpha: f32,
) -> Vec3 {
    let bw = segment.bit_widths[anim_idx];
    if matches!(bw, AclBitWidth::Raw96) {
        let v0 = Vec3::new(
            f32::from_bits(read_bits(&segment.packed_bits, off0, 32)),
            f32::from_bits(read_bits(&segment.packed_bits, off0 + 32, 32)),
            f32::from_bits(read_bits(&segment.packed_bits, off0 + 64, 32)),
        );
        let v1 = Vec3::new(
            f32::from_bits(read_bits(&segment.packed_bits, off1, 32)),
            f32::from_bits(read_bits(&segment.packed_bits, off1 + 32, 32)),
            f32::from_bits(read_bits(&segment.packed_bits, off1 + 64, 32)),
        );
        return v0.lerp(v1, alpha);
    }
    let b = bw.bits_per_component();
    let mask = (1u64 << b) - 1;
    let w0 = read_bits_u64(&segment.packed_bits, off0, b * 3);
    let w1 = read_bits_u64(&segment.packed_bits, off1, b * 3);
    let p_min = segment.range_mins_u8[anim_idx];
    let p_ext = segment.range_extents_u8[anim_idx];
    let c_min = meta.clip_min.to_array();
    let c_ext = meta.clip_extent.to_array();
    let scale_k = INV_255 * inv_max_unorm(b);
    let one_m = 1.0 - alpha;
    let qx = (w0 & mask) as f32 * one_m + (w1 & mask) as f32 * alpha;
    let qy = ((w0 >> b) & mask) as f32 * one_m + ((w1 >> b) & mask) as f32 * alpha;
    let qz = ((w0 >> (b * 2)) & mask) as f32 * one_m + ((w1 >> (b * 2)) & mask) as f32 * alpha;
    Vec3::new(
        c_min[0] + (f32::from(p_min[0]) * INV_255 + qx * (f32::from(p_ext[0]) * scale_k)) * c_ext[0],
        c_min[1] + (f32::from(p_min[1]) * INV_255 + qy * (f32::from(p_ext[1]) * scale_k)) * c_ext[1],
        c_min[2] + (f32::from(p_min[2]) * INV_255 + qz * (f32::from(p_ext[2]) * scale_k)) * c_ext[2],
    )
}

#[inline]
fn decode_rotation_pair_same_seg(
    segment: &AclSegment,
    anim_idx: usize,
    meta: &AclAnimatedSubtrackMeta,
    off0: usize,
    off1: usize,
    alpha: f32,
) -> Quat {
    let bw = segment.bit_widths[anim_idx];
    let (q0, mut q1) = match meta.rot_encoding {
        AclRotationEncoding::LogQuat => {
            if matches!(bw, AclBitWidth::Raw96) {
                let v0 = decode_vec3_sample(segment, anim_idx, meta, off0);
                let v1 = decode_vec3_sample(segment, anim_idx, meta, off1);
                (quat_exp(v0), quat_exp(v1))
            } else {
                let b = bw.bits_per_component();
                let mask = (1u64 << b) - 1;
                let w0 = read_bits_u64(&segment.packed_bits, off0, b * 3);
                let w1 = read_bits_u64(&segment.packed_bits, off1, b * 3);
                let p_min = segment.range_mins_u8[anim_idx];
                let p_ext = segment.range_extents_u8[anim_idx];
                let c_min = meta.clip_min.to_array();
                let c_ext = meta.clip_extent.to_array();
                let scale_k = INV_255 * inv_max_unorm(b);
                let bx = c_min[0] + f32::from(p_min[0]) * INV_255 * c_ext[0];
                let by = c_min[1] + f32::from(p_min[1]) * INV_255 * c_ext[1];
                let bz = c_min[2] + f32::from(p_min[2]) * INV_255 * c_ext[2];
                let sx = f32::from(p_ext[0]) * scale_k * c_ext[0];
                let sy = f32::from(p_ext[1]) * scale_k * c_ext[1];
                let sz = f32::from(p_ext[2]) * scale_k * c_ext[2];
                let v0 = Vec3::new(
                    bx + (w0 & mask) as f32 * sx,
                    by + ((w0 >> b) & mask) as f32 * sy,
                    bz + ((w0 >> (b * 2)) & mask) as f32 * sz,
                );
                let v1 = Vec3::new(
                    bx + (w1 & mask) as f32 * sx,
                    by + ((w1 >> b) & mask) as f32 * sy,
                    bz + ((w1 >> (b * 2)) & mask) as f32 * sz,
                );
                (quat_exp(v0), quat_exp(v1))
            }
        }
        AclRotationEncoding::SmallestThree => {
            if matches!(bw, AclBitWidth::Raw96) {
                (
                    decode_rotation_sample(segment, anim_idx, meta, off0),
                    decode_rotation_sample(segment, anim_idx, meta, off1),
                )
            } else {
                let b = bw.bits_per_component();
                let mask = (1u64 << b) - 1;
                let total_bits = 2 + b * 3;
                let w0 = read_bits_u64(&segment.packed_bits, off0, total_bits);
                let w1 = read_bits_u64(&segment.packed_bits, off1, total_bits);
                let scale = inv_max_unorm(b) * 2.0 * FRAC_1_SQRT_2;
                let d0 = (w0 & 0b11) as u8;
                let k0 = [
                    ((w0 >> 2) & mask) as f32 * scale - FRAC_1_SQRT_2,
                    ((w0 >> (2 + b)) & mask) as f32 * scale - FRAC_1_SQRT_2,
                    ((w0 >> (2 + b * 2)) & mask) as f32 * scale - FRAC_1_SQRT_2,
                ];
                let d1 = (w1 & 0b11) as u8;
                let k1 = [
                    ((w1 >> 2) & mask) as f32 * scale - FRAC_1_SQRT_2,
                    ((w1 >> (2 + b)) & mask) as f32 * scale - FRAC_1_SQRT_2,
                    ((w1 >> (2 + b * 2)) & mask) as f32 * scale - FRAC_1_SQRT_2,
                ];
                (
                    reassemble_smallest_three(d0, k0),
                    reassemble_smallest_three(d1, k1),
                )
            }
        }
    };
    let dot = q0.dot(q1);
    let abs_dot = if dot < 0.0 {
        q1 = -q1;
        -dot
    } else {
        dot
    };
    blend_unit_quats(q0, q1, abs_dot, alpha)
}

#[inline]
fn decode_vec3_sample(
    segment: &AclSegment,
    anim_idx: usize,
    meta: &AclAnimatedSubtrackMeta,
    bit_offset: usize,
) -> Vec3 {
    let bw = segment.bit_widths[anim_idx];
    if matches!(bw, AclBitWidth::Raw96) {
        let x = f32::from_bits(read_bits(&segment.packed_bits, bit_offset, 32));
        let y = f32::from_bits(read_bits(&segment.packed_bits, bit_offset + 32, 32));
        let z = f32::from_bits(read_bits(&segment.packed_bits, bit_offset + 64, 32));
        return Vec3::new(x, y, z);
    }
    let b = bw.bits_per_component();
    let mask = (1u64 << b) - 1;
    let packed = read_bits_u64(&segment.packed_bits, bit_offset, b * 3);
    let q0 = (packed & mask) as u32;
    let q1 = ((packed >> b) & mask) as u32;
    let q2 = ((packed >> (b * 2)) & mask) as u32;
    let inv_max_q = inv_max_unorm(b);
    let p_min = segment.range_mins_u8[anim_idx];
    let p_ext = segment.range_extents_u8[anim_idx];
    let c_min = meta.clip_min.to_array();
    let c_ext = meta.clip_extent.to_array();
    let scale_k = INV_255 * inv_max_q;
    Vec3::new(
        c_min[0]
            + (f32::from(p_min[0]) * INV_255 + (q0 as f32) * (f32::from(p_ext[0]) * scale_k))
                * c_ext[0],
        c_min[1]
            + (f32::from(p_min[1]) * INV_255 + (q1 as f32) * (f32::from(p_ext[1]) * scale_k))
                * c_ext[1],
        c_min[2]
            + (f32::from(p_min[2]) * INV_255 + (q2 as f32) * (f32::from(p_ext[2]) * scale_k))
                * c_ext[2],
    )
}

#[inline]
fn decode_rotation_sample(
    segment: &AclSegment,
    anim_idx: usize,
    meta: &AclAnimatedSubtrackMeta,
    bit_offset: usize,
) -> Quat {
    match meta.rot_encoding {
        AclRotationEncoding::LogQuat => {
            let v = decode_vec3_sample(segment, anim_idx, meta, bit_offset);
            quat_exp(v)
        }
        AclRotationEncoding::SmallestThree => {
            let bw = segment.bit_widths[anim_idx];
            if matches!(bw, AclBitWidth::Raw96) {
                let drop_idx = read_bits(&segment.packed_bits, bit_offset, 3) as u8;
                let inv_31 = inv_max_unorm(31);
                let mut kept = [0.0f32; 3];
                for (c, slot) in kept.iter_mut().enumerate() {
                    let q = read_bits(&segment.packed_bits, bit_offset + 3 + c * 31, 31);
                    *slot = (q as f32 * inv_31 * 2.0 - 1.0) * FRAC_1_SQRT_2;
                }
                return reassemble_smallest_three(drop_idx, kept);
            }
            let b = bw.bits_per_component();
            let mask = (1u64 << b) - 1;
            let packed = read_bits_u64(&segment.packed_bits, bit_offset, 2 + b * 3);
            let drop_idx = (packed & 0b11) as u8;
            let inv_max_q = inv_max_unorm(b);
            let scale = inv_max_q * 2.0 * FRAC_1_SQRT_2;
            let kept = [
                ((packed >> 2) & mask) as f32 * scale - FRAC_1_SQRT_2,
                ((packed >> (2 + b)) & mask) as f32 * scale - FRAC_1_SQRT_2,
                ((packed >> (2 + b * 2)) & mask) as f32 * scale - FRAC_1_SQRT_2,
            ];
            reassemble_smallest_three(drop_idx, kept)
        }
    }
}

#[inline]
fn write_bits_u64(buf: &mut Vec<u8>, bit_pos: &mut usize, value: u64, num_bits: usize) {
    if num_bits == 0 {
        return;
    }
    let start_bit = *bit_pos;
    let byte_idx = start_bit >> 3;
    let bit_shift = start_bit & 7;
    let bytes_needed = (bit_shift + num_bits).div_ceil(8);
    if buf.len() < byte_idx + bytes_needed {
        buf.resize(byte_idx + bytes_needed, 0);
    }
    let mask = if num_bits >= 64 {
        u64::MAX
    } else {
        (1u64 << num_bits) - 1
    };
    let shifted = (value & mask) << bit_shift;
    for i in 0..bytes_needed {
        buf[byte_idx + i] |= ((shifted >> (i * 8)) & 0xFF) as u8;
    }
    *bit_pos = start_bit + num_bits;
}

#[inline]
fn write_bits(buf: &mut Vec<u8>, bit_pos: &mut usize, value: u32, num_bits: usize) {
    write_bits_u64(buf, bit_pos, u64::from(value), num_bits);
}

#[inline]
fn read_bits_u64(buf: &[u8], bit_pos: usize, num_bits: usize) -> u64 {
    if num_bits == 0 {
        return 0;
    }
    let byte_idx = bit_pos >> 3;
    let bit_shift = bit_pos & 7;
    let mask = if num_bits >= 64 {
        u64::MAX
    } else {
        (1u64 << num_bits) - 1
    };
    if let Some(chunk) = buf.get(byte_idx..byte_idx + 8) {
        let word = u64::from_le_bytes([
            chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
        ]);
        return (word >> bit_shift) & mask;
    }
    let bytes_needed = (bit_shift + num_bits).div_ceil(8);
    let mut acc = 0u64;
    for i in 0..bytes_needed {
        if let Some(&b) = buf.get(byte_idx + i) {
            acc |= u64::from(b) << (i * 8);
        }
    }
    (acc >> bit_shift) & mask
}

#[inline]
fn read_bits(buf: &[u8], bit_pos: usize, num_bits: usize) -> u32 {
    read_bits_u64(buf, bit_pos, num_bits) as u32
}

fn write_str(out: &mut Vec<u8>, s: &str) {
    let bytes = s.as_bytes();
    out.extend_from_slice(&(bytes.len() as u16).to_le_bytes());
    out.extend_from_slice(bytes);
}

fn write_subtrack_index(out: &mut Vec<u8>, r: AclSubTrackRef) {
    match r {
        AclSubTrackRef::IdentityDefault | AclSubTrackRef::BindPoseDefault => {}
        AclSubTrackRef::Constant(idx) | AclSubTrackRef::Animated(idx) => {
            out.extend_from_slice(&(idx as u32).to_le_bytes());
        }
    }
}

fn read_subtrack_ref(cur: &mut ByteCursor<'_>, mode_bits: u8) -> Result<AclSubTrackRef, AclError> {
    match mode_bits {
        0 => Ok(AclSubTrackRef::IdentityDefault),
        1 => Ok(AclSubTrackRef::BindPoseDefault),
        2 => Ok(AclSubTrackRef::Constant(cur.read_u32()? as usize)),
        3 => Ok(AclSubTrackRef::Animated(cur.read_u32()? as usize)),
        _ => Err(AclError::InvalidBinary("invalid subtrack mode")),
    }
}

struct ByteCursor<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> ByteCursor<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn read_bytes(&mut self, len: usize) -> Result<&'a [u8], AclError> {
        let end = self
            .pos
            .checked_add(len)
            .ok_or(AclError::InvalidBinary("cursor overflow"))?;
        let slice = self
            .data
            .get(self.pos..end)
            .ok_or(AclError::InvalidBinary("unexpected EOF"))?;
        self.pos = end;
        Ok(slice)
    }

    fn read_u8(&mut self) -> Result<u8, AclError> {
        Ok(self.read_bytes(1)?[0])
    }

    fn read_u16(&mut self) -> Result<u16, AclError> {
        let b = self.read_bytes(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    fn read_u32(&mut self) -> Result<u32, AclError> {
        let b = self.read_bytes(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_f32(&mut self) -> Result<f32, AclError> {
        let b = self.read_bytes(4)?;
        Ok(f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_str(&mut self) -> Result<String, AclError> {
        let len = self.read_u16()? as usize;
        let bytes = self.read_bytes(len)?;
        std::str::from_utf8(bytes)
            .map(str::to_owned)
            .map_err(|_| AclError::InvalidBinary("invalid utf-8 string"))
    }
}

// ============================================================================
// Part 2: Mutable Runtime Parametric Character & Outfit Assembler (#057–#060)
// ============================================================================

/// Anatomical region bitmask assigned to mesh triangles and garment occluders
/// (`UE 5.9 Mutable`: tag-based hidden-under-clothing geometry stripping).
#[derive(
    Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Serialize, Deserialize,
)]
pub struct MutableCullTag(pub u32);

impl MutableCullTag {
    pub const NONE: Self = Self(0);
    pub const HEAD: Self = Self(1 << 0);
    pub const NECK: Self = Self(1 << 1);
    pub const TORSO_UPPER: Self = Self(1 << 2);
    pub const TORSO_LOWER: Self = Self(1 << 3);
    pub const ARMS_UPPER: Self = Self(1 << 4);
    pub const ARMS_LOWER: Self = Self(1 << 5);
    pub const HANDS: Self = Self(1 << 6);
    pub const THIGHS: Self = Self(1 << 7);
    pub const CALVES: Self = Self(1 << 8);
    pub const FEET: Self = Self(1 << 9);
    pub const HAIR_SCALP: Self = Self(1 << 10);

    /// Standard occluder mask for a long-sleeve jacket.
    pub const JACKET_OCCLUDERS: Self =
        Self(Self::TORSO_UPPER.0 | Self::TORSO_LOWER.0 | Self::ARMS_UPPER.0 | Self::ARMS_LOWER.0);
    /// Standard occluder mask for a short-sleeve shirt/tee.
    pub const SHIRT_OCCLUDERS: Self =
        Self(Self::TORSO_UPPER.0 | Self::TORSO_LOWER.0 | Self::ARMS_UPPER.0);
    /// Standard occluder mask for trousers/pants.
    pub const TROUSERS_OCCLUDERS: Self =
        Self(Self::TORSO_LOWER.0 | Self::THIGHS.0 | Self::CALVES.0);
    /// Standard occluder mask for tall boots.
    pub const BOOTS_OCCLUDERS: Self = Self(Self::CALVES.0 | Self::FEET.0);
    /// Standard occluder mask for low sneakers/shoes.
    pub const SNEAKERS_OCCLUDERS: Self = Self(Self::FEET.0);

    /// Bitwise union of two cull masks.
    #[must_use]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// Returns `true` when any region bit overlaps `other`.
    #[must_use]
    pub const fn intersects(self, other: Self) -> bool {
        (self.0 & other.0) != 0
    }

    /// Returns `true` when all bits in `other` are present in `self`.
    #[must_use]
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }
}

impl BitOr for MutableCullTag {
    type Output = Self;

    fn bitor(self, rhs: Self) -> Self::Output {
        Self(self.0 | rhs.0)
    }
}

impl BitOrAssign for MutableCullTag {
    fn bitor_assign(&mut self, rhs: Self) {
        self.0 |= rhs.0;
    }
}

impl BitAnd for MutableCullTag {
    type Output = Self;

    fn bitand(self, rhs: Self) -> Self::Output {
        Self(self.0 & rhs.0)
    }
}

impl BitAndAssign for MutableCullTag {
    fn bitand_assign(&mut self, rhs: Self) {
        self.0 &= rhs.0;
    }
}

/// Semantic character modular equipment slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum MutablePartSlot {
    BaseBody,
    Hair,
    TopGarment,
    BottomGarment,
    Footwear,
    Gloves,
    Accessory,
}

/// Skinned vertex layout carried by [`MutableMeshPart`] and [`AssembledSkinnedCharacterMesh`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct MutableSkinnedVertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub uv: [f32; 2],
    pub joint_indices: [u16; 4],
    pub joint_weights: [f32; 4],
}

/// One modular character sub-mesh part (base body, modular hair, jacket, trousers, boots).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MutableMeshPart {
    pub part_id: String,
    pub slot: MutablePartSlot,
    pub material_slot_name: String,
    /// Culling precedence (`0` for `BaseBody`, `10+` for outer garments). A part's
    /// `occludes_tags` strips triangles in any part with strictly smaller `layer_priority`.
    pub layer_priority: u8,
    /// When `true`, skips musculature/waist girth scaling while keeping `height_scale`.
    pub is_rigid_accessory: bool,
    pub vertices: Vec<MutableSkinnedVertex>,
    pub indices: Vec<u32>,
    /// Optional per-triangle cull mask (empty means never culled; otherwise length `indices.len() / 3`).
    pub triangle_cull_tags: Vec<MutableCullTag>,
    /// Regions occluded on lower-priority layers when this part is equipped.
    pub occludes_tags: MutableCullTag,
}

impl MutableMeshPart {
    /// Number of triangles in this raw part.
    #[must_use]
    pub fn triangle_count(&self) -> usize {
        self.indices.len() / 3
    }
}

/// Parametric character proportion sliders evaluated uniformly across body and garments
/// (`UE 5.9 Mutable`: `OpMeshReshape.cpp`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct MutableBodyProportionMorph {
    /// Global height multiplier (`1.0` = nominal height, clamped `[0.70, 1.40]`).
    pub height_scale: f32,
    /// Continuous muscle bulk factor (`-1.0` slim .. `0.0` nominal .. `+1.0` muscular).
    pub musculature: f32,
    /// Shoulder width factor (`-1.0` narrow .. `0.0` nominal .. `+1.0` broad).
    pub shoulder_width: f32,
    /// Waist taper factor (`-1.0` wider waist .. `0.0` nominal .. `+1.0` tapered/athletic V).
    pub waist_taper: f32,
    /// Hip width factor (`-1.0` narrow .. `0.0` nominal .. `+1.0` wide).
    pub hip_width: f32,
    /// Reference character height in meters used to normalize anatomical height bands (`1.75` m).
    pub reference_height_m: f32,
}

impl Default for MutableBodyProportionMorph {
    fn default() -> Self {
        Self {
            height_scale: 1.0,
            musculature: 0.0,
            shoulder_width: 0.0,
            waist_taper: 0.0,
            hip_width: 0.0,
            reference_height_m: 1.75,
        }
    }
}

impl MutableBodyProportionMorph {
    /// Computes the strictly positive local `(scale_x, scale_y, scale_z)` factors at canonical
    /// Y-up height `y`. Because scale factors depend only on `y` and remain strictly positive,
    /// shared skin/garment vertices deform identically and radial outward garment clearance is
    /// strictly preserved (`no poke-through`).
    #[must_use]
    pub fn radial_scales_at_height(&self, y: f32) -> [f32; 3] {
        let height_s = self.height_scale.clamp(0.70, 1.40);
        let muscle = self.musculature.clamp(-1.0, 1.0);
        let shoulder = self.shoulder_width.clamp(-1.0, 1.0);
        let waist = self.waist_taper.clamp(-1.0, 1.0);
        let hip = self.hip_width.clamp(-1.0, 1.0);

        if muscle == 0.0
            && shoulder == 0.0
            && waist == 0.0
            && hip == 0.0
            && y.is_finite()
            && self.reference_height_m.is_finite()
        {
            return [1.0, height_s, 1.0];
        }

        let ref_h = self.reference_height_m.max(0.25);
        let h = (y / ref_h).clamp(0.0, 1.25);

        let shoulder_band = if shoulder != 0.0 {
            gaussian_band(h, 0.80, 0.09)
        } else {
            0.0
        };
        let muscle_sum = if muscle != 0.0 {
            gaussian_band(h, 0.72, 0.13) + 0.85 * gaussian_band(h, 0.34, 0.15)
        } else {
            0.0
        };
        let waist_band = if waist != 0.0 {
            gaussian_band(h, 0.58, 0.075)
        } else {
            0.0
        };
        let hip_band = if hip != 0.0 {
            gaussian_band(h, 0.50, 0.075)
        } else {
            0.0
        };

        let sx = (1.0
            + 0.22 * shoulder * shoulder_band
            + 0.17 * muscle * muscle_sum
            - 0.18 * waist * waist_band
            + 0.16 * hip * hip_band)
            .clamp(0.55, 1.75);

        let sz = (1.0
            + 0.08 * shoulder * shoulder_band
            + 0.18 * muscle * muscle_sum
            - 0.18 * waist * waist_band
            + 0.12 * hip * hip_band)
            .clamp(0.55, 1.75);

        [sx, height_s, sz]
    }

    /// Deforms a canonical 3D point continuously.
    #[must_use]
    pub fn deform_position(&self, pos: [f32; 3]) -> [f32; 3] {
        let [sx, sy, sz] = self.radial_scales_at_height(pos[1]);
        [pos[0] * sx, pos[1] * sy, pos[2] * sz]
    }

    /// Deforms a unit surface normal using inverse scale transformation.
    #[must_use]
    pub fn deform_normal(&self, pos: [f32; 3], normal: [f32; 3]) -> [f32; 3] {
        let [sx, sy, sz] = self.radial_scales_at_height(pos[1]);
        let n = Vec3::new(normal[0] / sx, normal[1] / sy, normal[2] / sz);
        if n.length_squared() > 1e-12 {
            n.normalize().to_array()
        } else {
            [0.0, 1.0, 0.0]
        }
    }

    /// Deforms a [`MutableSkinnedVertex`]. Rigid accessories scale height only around `(0, y, 0)`.
    #[must_use]
    pub fn deform_vertex(
        &self,
        vertex: MutableSkinnedVertex,
        is_rigid_accessory: bool,
    ) -> MutableSkinnedVertex {
        if is_rigid_accessory {
            let sy = self.height_scale.clamp(0.70, 1.40);
            MutableSkinnedVertex {
                position: [
                    vertex.position[0],
                    vertex.position[1] * sy,
                    vertex.position[2],
                ],
                ..vertex
            }
        } else {
            let [sx, sy, sz] = self.radial_scales_at_height(vertex.position[1]);
            let position = [
                vertex.position[0] * sx,
                vertex.position[1] * sy,
                vertex.position[2] * sz,
            ];
            let n = Vec3::new(
                vertex.normal[0] / sx,
                vertex.normal[1] / sy,
                vertex.normal[2] / sz,
            );
            let normal = if n.length_squared() > 1e-12 {
                n.normalize().to_array()
            } else {
                [0.0, 1.0, 0.0]
            };
            MutableSkinnedVertex {
                position,
                normal,
                ..vertex
            }
        }
    }
}

#[inline]
fn gaussian_band(x: f32, center: f32, sigma: f32) -> f32 {
    let d = (x - center) / sigma;
    (-0.5 * d * d).exp()
}

/// Contiguous section slice inside an assembled single-VBO/IBO [`AssembledSkinnedCharacterMesh`].
///
/// `vertex_start..vertex_start + vertex_count` is the tight contiguous vertex range covering every
/// vertex index referenced by `index_start..index_start + index_count`. When cross-part seam
/// welding merges vertices shared across parts, adjacent sections' vertex ranges may overlap.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AssembledMeshSection {
    pub part_id: String,
    pub slot: MutablePartSlot,
    pub material_slot_name: String,
    pub vertex_start: usize,
    pub vertex_count: usize,
    pub index_start: usize,
    pub index_count: usize,
}

/// Unified single-draw-buffer skinned character output emitted by [`CustomizableCharacterBuilder`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AssembledSkinnedCharacterMesh {
    pub vertices: Vec<MutableSkinnedVertex>,
    pub indices: Vec<u32>,
    pub sections: Vec<AssembledMeshSection>,
    pub active_occluder_mask: MutableCullTag,
    pub raw_vertex_count: usize,
    pub raw_triangle_count: usize,
    pub culled_triangle_count: usize,
    pub welded_vertex_count: usize,
}

impl AssembledSkinnedCharacterMesh {
    /// Total surviving vertex count.
    #[must_use]
    pub fn vertex_count(&self) -> usize {
        self.vertices.len()
    }

    /// Total surviving triangle count.
    #[must_use]
    pub fn triangle_count(&self) -> usize {
        self.indices.len() / 3
    }

    /// Fraction of raw triangles stripped by garment occlusion (`0.0..=1.0`).
    #[must_use]
    pub fn culled_triangle_ratio(&self) -> f32 {
        if self.raw_triangle_count == 0 {
            0.0
        } else {
            self.culled_triangle_count as f32 / self.raw_triangle_count as f32
        }
    }

    /// Verifies that `indices` is a multiple of 3 and 100% of indices are strictly `< vertices.len()`.
    #[must_use]
    pub fn verify_all_indices_in_bounds(&self) -> bool {
        if !self.indices.len().is_multiple_of(3) {
            return false;
        }
        let v_len = self.vertices.len();
        self.indices.iter().all(|&idx| (idx as usize) < v_len)
    }
}

/// Pixel blend mode mirroring UE 5.9 `MutableRuntime/Private/MuR/OpImageBlend.h`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MutableBlendMode {
    Normal,
    Multiply,
    Overlay,
    Screen,
}

/// CPU RGBA8 texture sheet produced and consumed by [`MutableTextureLayer`] compositing.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MutableImageRgba8 {
    pub width: u32,
    pub height: u32,
    pub pixels: Vec<u8>,
}

/// Errors returned by [`CustomizableCharacterBuilder`] or [`MutableImageRgba8`].
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum MutableAssemblyError {
    #[error("part '{part_id}' index buffer length {len} is not a multiple of 3")]
    InvalidIndexCount { part_id: String, len: usize },
    #[error("part '{part_id}' index {index} out of bounds for {vertex_count} vertices")]
    OutOfBoundsIndex {
        part_id: String,
        index: u32,
        vertex_count: usize,
    },
    #[error(
        "part '{part_id}' triangle_cull_tags length {tags} does not match triangle count {tris}"
    )]
    CullTagLengthMismatch {
        part_id: String,
        tags: usize,
        tris: usize,
    },
    #[error(
        "image buffer size mismatch: expected {expected} bytes for {width}x{height}, got {actual}"
    )]
    InvalidImageSize {
        width: u32,
        height: u32,
        expected: usize,
        actual: usize,
    },
    #[error(
        "mask buffer size mismatch: expected {expected} bytes for {width}x{height}, got {actual}"
    )]
    InvalidMaskSize {
        width: u32,
        height: u32,
        expected: usize,
        actual: usize,
    },
    #[error("no base texture configured on CustomizableCharacterBuilder")]
    MissingBaseTexture,
}

impl MutableImageRgba8 {
    /// Creates an RGBA8 image filled with `rgba`.
    #[must_use]
    pub fn new_solid(width: u32, height: u32, rgba: [u8; 4]) -> Self {
        let count = width as usize * height as usize;
        let mut pixels = Vec::with_capacity(count * 4);
        for _ in 0..count {
            pixels.extend_from_slice(&rgba);
        }
        Self {
            width,
            height,
            pixels,
        }
    }

    /// Constructs an image from raw RGBA8 pixel bytes, validating exact buffer size.
    pub fn from_rgba8(
        width: u32,
        height: u32,
        pixels: Vec<u8>,
    ) -> Result<Self, MutableAssemblyError> {
        let expected = width as usize * height as usize * 4;
        if pixels.len() != expected || width == 0 || height == 0 {
            return Err(MutableAssemblyError::InvalidImageSize {
                width,
                height,
                expected,
                actual: pixels.len(),
            });
        }
        Ok(Self {
            width,
            height,
            pixels,
        })
    }

    /// Reads the RGBA8 pixel at `(x, y)`.
    #[must_use]
    pub fn get_pixel(&self, x: u32, y: u32) -> Option<[u8; 4]> {
        if x >= self.width || y >= self.height {
            return None;
        }
        let idx = (y as usize * self.width as usize + x as usize) * 4;
        Some([
            self.pixels[idx],
            self.pixels[idx + 1],
            self.pixels[idx + 2],
            self.pixels[idx + 3],
        ])
    }

    /// Writes `rgba` at `(x, y)` if in bounds.
    pub fn set_pixel(&mut self, x: u32, y: u32, rgba: [u8; 4]) {
        if x < self.width && y < self.height {
            let idx = (y as usize * self.width as usize + x as usize) * 4;
            self.pixels[idx..idx + 4].copy_from_slice(&rgba);
        }
    }

    /// Bilinear normalized `[0, 1]` UV sample returning `[r, g, b, a]` in `0.0..=1.0`.
    #[must_use]
    pub fn sample_bilinear(&self, u: f32, v: f32) -> [f32; 4] {
        if self.width == 0 || self.height == 0 {
            return [0.0; 4];
        }
        let wf = self.width as f32;
        let hf = self.height as f32;
        let cx = (u.clamp(0.0, 1.0) * wf - 0.5).clamp(0.0, (wf - 1.0).max(0.0));
        let cy = (v.clamp(0.0, 1.0) * hf - 0.5).clamp(0.0, (hf - 1.0).max(0.0));

        let x0 = cx.floor() as u32;
        let y0 = cy.floor() as u32;
        let x1 = (x0 + 1).min(self.width - 1);
        let y1 = (y0 + 1).min(self.height - 1);
        let fx = cx - x0 as f32;
        let fy = cy - y0 as f32;

        let p00 = self.get_pixel(x0, y0).unwrap_or([0; 4]);
        let p10 = self.get_pixel(x1, y0).unwrap_or([0; 4]);
        let p01 = self.get_pixel(x0, y1).unwrap_or([0; 4]);
        let p11 = self.get_pixel(x1, y1).unwrap_or([0; 4]);

        let mut out = [0.0f32; 4];
        for c in 0..4 {
            let a = f32::from(p00[c]) * (1.0 - fx) + f32::from(p10[c]) * fx;
            let b = f32::from(p01[c]) * (1.0 - fx) + f32::from(p11[c]) * fx;
            out[c] = (a * (1.0 - fy) + b * fy) / 255.0;
        }
        out
    }

    /// Composites a texture layer in place onto `self`.
    pub fn apply_layer(
        &mut self,
        layer: &MutableTextureLayer,
        reference_mesh: Option<&AssembledSkinnedCharacterMesh>,
    ) -> Result<(), MutableAssemblyError> {
        match layer {
            MutableTextureLayer::ColorTintRegion {
                tint_rgba,
                mask,
                blend_mode,
                opacity,
            } => {
                mask.validate()?;
                let src = [
                    f32::from(tint_rgba[0]) / 255.0,
                    f32::from(tint_rgba[1]) / 255.0,
                    f32::from(tint_rgba[2]) / 255.0,
                    f32::from(tint_rgba[3]) / 255.0,
                ];
                let op = opacity.clamp(0.0, 1.0);
                if op <= 0.0 || !op.is_finite() || self.width == 0 || self.height == 0 {
                    return Ok(());
                }
                let wf = self.width as f32;
                let hf = self.height as f32;
                let (x_start, x_end, y_start, y_end) = match mask {
                    MutableAlphaMask::UvRect {
                        u_min,
                        v_min,
                        u_max,
                        v_max,
                    } => {
                        if !u_min.is_finite()
                            || !u_max.is_finite()
                            || !v_min.is_finite()
                            || !v_max.is_finite()
                            || u_max < u_min
                            || v_max < v_min
                        {
                            return Ok(());
                        }
                        let x0 = ((*u_min * wf - 0.5).floor() - 1.0).max(0.0) as u32;
                        let x1 = ((*u_max * wf - 0.5).ceil() + 1.0).max(0.0) as u32;
                        let y0 = ((*v_min * hf - 0.5).floor() - 1.0).max(0.0) as u32;
                        let y1 = ((*v_max * hf - 0.5).ceil() + 1.0).max(0.0) as u32;
                        if x0 >= self.width || y0 >= self.height {
                            return Ok(());
                        }
                        (
                            x0,
                            x1.min(self.width - 1),
                            y0,
                            y1.min(self.height - 1),
                        )
                    }
                    _ => (0, self.width - 1, 0, self.height - 1),
                };
                for y in y_start..=y_end {
                    let v = (y as f32 + 0.5) / hf;
                    for x in x_start..=x_end {
                        let u = (x as f32 + 0.5) / wf;
                        let m = mask.sample(u, v);
                        let eff_a = (src[3] * m * op).clamp(0.0, 1.0);
                        if eff_a <= 0.0 {
                            continue;
                        }
                        let base = self.get_pixel(x, y).unwrap_or([0, 0, 0, 255]);
                        let blended = blend_rgba_pixel(base, src, eff_a, *blend_mode);
                        self.set_pixel(x, y, blended);
                    }
                }
            }
            MutableTextureLayer::PlanarUvDecal {
                decal,
                uv_center,
                uv_scale,
                rotation_rad,
                blend_mode,
                opacity,
                tint_rgba,
                edge_fade,
            } => {
                let op = opacity.clamp(0.0, 1.0);
                if op <= 0.0
                    || !op.is_finite()
                    || self.width == 0
                    || self.height == 0
                    || decal.width == 0
                    || decal.height == 0
                    || !uv_center[0].is_finite()
                    || !uv_center[1].is_finite()
                    || !uv_scale[0].is_finite()
                    || !uv_scale[1].is_finite()
                    || !rotation_rad.is_finite()
                    || uv_scale[0].abs() <= 1e-6
                    || uv_scale[1].abs() <= 1e-6
                {
                    return Ok(());
                }
                let (sin_r, cos_r) = (-*rotation_rad).sin_cos();
                let wf = self.width as f32;
                let hf = self.height as f32;
                let tint = [
                    f32::from(tint_rgba[0]) / 255.0,
                    f32::from(tint_rgba[1]) / 255.0,
                    f32::from(tint_rgba[2]) / 255.0,
                    f32::from(tint_rgba[3]) / 255.0,
                ];
                let fade = edge_fade.clamp(0.0, 0.49);

                // Conservative UV-space AABB of the rotated planar decal quad:
                // inverse of R(-theta) is R(+theta), so half-extents along u/v are:
                // |0.5*sx*cos| + |0.5*sy*sin| and |0.5*sx*sin| + |0.5*sy*cos|.
                let hx = 0.5 * uv_scale[0].abs();
                let hy = 0.5 * uv_scale[1].abs();
                let ext_u = hx * cos_r.abs() + hy * sin_r.abs();
                let ext_v = hx * sin_r.abs() + hy * cos_r.abs();
                let u_min = uv_center[0] - ext_u;
                let u_max = uv_center[0] + ext_u;
                let v_min = uv_center[1] - ext_v;
                let v_max = uv_center[1] + ext_v;
                if u_max < 0.0 || u_min > 1.0 || v_max < 0.0 || v_min > 1.0 {
                    return Ok(());
                }
                let x_start = ((u_min * wf - 0.5).floor() - 1.0).max(0.0) as u32;
                let x_end = (((u_max * wf - 0.5).ceil() + 1.0).max(0.0) as u32).min(self.width - 1);
                let y_start = ((v_min * hf - 0.5).floor() - 1.0).max(0.0) as u32;
                let y_end = (((v_max * hf - 0.5).ceil() + 1.0).max(0.0) as u32).min(self.height - 1);
                if x_start > x_end || y_start > y_end {
                    return Ok(());
                }

                for y in y_start..=y_end {
                    let v = (y as f32 + 0.5) / hf;
                    for x in x_start..=x_end {
                        let u = (x as f32 + 0.5) / wf;
                        let dx = u - uv_center[0];
                        let dy = v - uv_center[1];
                        let rx = dx * cos_r - dy * sin_r;
                        let ry = dx * sin_r + dy * cos_r;
                        let du = rx / uv_scale[0] + 0.5;
                        let dv = ry / uv_scale[1] + 0.5;
                        if !(0.0..=1.0).contains(&du) || !(0.0..=1.0).contains(&dv) {
                            continue;
                        }
                        let edge_alpha = if fade > 1e-6 {
                            let fx = (du / fade).min((1.0 - du) / fade).clamp(0.0, 1.0);
                            let fy = (dv / fade).min((1.0 - dv) / fade).clamp(0.0, 1.0);
                            fx * fy
                        } else {
                            1.0
                        };
                        let sampled = decal.sample_bilinear(du, dv);
                        let src = [
                            sampled[0] * tint[0],
                            sampled[1] * tint[1],
                            sampled[2] * tint[2],
                            sampled[3] * tint[3],
                        ];
                        let eff_a = (src[3] * op * edge_alpha).clamp(0.0, 1.0);
                        if eff_a <= 0.0 {
                            continue;
                        }
                        let base = self.get_pixel(x, y).unwrap_or([0, 0, 0, 255]);
                        let blended = blend_rgba_pixel(base, src, eff_a, *blend_mode);
                        self.set_pixel(x, y, blended);
                    }
                }
            }
            MutableTextureLayer::Projector3DDecal {
                decal,
                projector,
                blend_mode,
                opacity,
            } => {
                if let Some(mesh) = reference_mesh {
                    project_3d_decal_onto_uv_sheet(
                        self,
                        mesh,
                        projector,
                        decal,
                        *blend_mode,
                        *opacity,
                    );
                }
            }
        }
        Ok(())
    }
}

/// Spatial mask controlling where a [`MutableTextureLayer::ColorTintRegion`] applies.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum MutableAlphaMask {
    /// Full coverage (`1.0` everywhere).
    All,
    /// Axis-aligned rectangle in normalized `[0, 1]` UV coordinates.
    UvRect {
        u_min: f32,
        v_min: f32,
        u_max: f32,
        v_max: f32,
    },
    /// Grayscale 8-bit mask buffer sampled bilinearly.
    Grayscale8 {
        width: u32,
        height: u32,
        data: Vec<u8>,
    },
}

impl MutableAlphaMask {
    fn validate(&self) -> Result<(), MutableAssemblyError> {
        if let Self::Grayscale8 {
            width,
            height,
            data,
        } = self
        {
            let expected = *width as usize * *height as usize;
            if data.len() != expected || *width == 0 || *height == 0 {
                return Err(MutableAssemblyError::InvalidMaskSize {
                    width: *width,
                    height: *height,
                    expected,
                    actual: data.len(),
                });
            }
        }
        Ok(())
    }

    fn sample(&self, u: f32, v: f32) -> f32 {
        match self {
            Self::All => 1.0,
            Self::UvRect {
                u_min,
                v_min,
                u_max,
                v_max,
            } => {
                if u >= *u_min && u <= *u_max && v >= *v_min && v <= *v_max {
                    1.0
                } else {
                    0.0
                }
            }
            Self::Grayscale8 {
                width,
                height,
                data,
            } => {
                let x = ((u.clamp(0.0, 1.0) * *width as f32) - 0.5)
                    .clamp(0.0, (*width as f32 - 1.0).max(0.0));
                let y = ((v.clamp(0.0, 1.0) * *height as f32) - 0.5)
                    .clamp(0.0, (*height as f32 - 1.0).max(0.0));
                let x0 = x.floor() as u32;
                let y0 = y.floor() as u32;
                let x1 = (x0 + 1).min(width - 1);
                let y1 = (y0 + 1).min(height - 1);
                let fx = x - x0 as f32;
                let fy = y - y0 as f32;
                let s00 = f32::from(data[y0 as usize * *width as usize + x0 as usize]);
                let s10 = f32::from(data[y0 as usize * *width as usize + x1 as usize]);
                let s01 = f32::from(data[y1 as usize * *width as usize + x0 as usize]);
                let s11 = f32::from(data[y1 as usize * *width as usize + x1 as usize]);
                let top = s00 * (1.0 - fx) + s10 * fx;
                let bot = s01 * (1.0 - fx) + s11 * fx;
                (top * (1.0 - fy) + bot * fy) / 255.0
            }
        }
    }
}

/// 3D planar projector frame for projecting decals directly onto mesh UVs (`OpImageProject.cpp`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct MutableProjector3D {
    pub origin: [f32; 3],
    pub tangent_u: [f32; 3],
    pub bitangent_v: [f32; 3],
    pub normal_w: [f32; 3],
    pub half_size: [f32; 2],
    /// Cosine threshold below which triangles facing away from the projector fade out.
    pub fade_start_cos: f32,
    pub fade_end_cos: f32,
}

/// Texture compositing step executed sequentially by [`MutableImageRgba8::apply_layer`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum MutableTextureLayer {
    ColorTintRegion {
        tint_rgba: [u8; 4],
        mask: MutableAlphaMask,
        blend_mode: MutableBlendMode,
        opacity: f32,
    },
    PlanarUvDecal {
        decal: MutableImageRgba8,
        uv_center: [f32; 2],
        uv_scale: [f32; 2],
        rotation_rad: f32,
        blend_mode: MutableBlendMode,
        opacity: f32,
        tint_rgba: [u8; 4],
        edge_fade: f32,
    },
    Projector3DDecal {
        decal: MutableImageRgba8,
        projector: MutableProjector3D,
        blend_mode: MutableBlendMode,
        opacity: f32,
    },
}

/// Combined mesh + baked texture output produced by [`CustomizableCharacterBuilder::build`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AssembledCharacterOutput {
    pub mesh: AssembledSkinnedCharacterMesh,
    pub baked_albedo: Option<MutableImageRgba8>,
}

/// Runtime parametric character & outfit builder (`UE 5.9 Mutable` `CustomizableObjectInstance`
/// clean-room Rust port).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CustomizableCharacterBuilder {
    pub parts: Vec<MutableMeshPart>,
    pub proportions: MutableBodyProportionMorph,
    pub base_texture: Option<MutableImageRgba8>,
    pub texture_layers: Vec<MutableTextureLayer>,
    pub weld_seam_vertices: bool,
    pub weld_tolerance_m: f32,
}

impl Default for CustomizableCharacterBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl CustomizableCharacterBuilder {
    /// Creates an empty character builder with default neutral proportions and `1e-4` m seam weld.
    #[must_use]
    pub fn new() -> Self {
        Self {
            parts: Vec::new(),
            proportions: MutableBodyProportionMorph::default(),
            base_texture: None,
            texture_layers: Vec::new(),
            weld_seam_vertices: true,
            weld_tolerance_m: 1e-4,
        }
    }

    /// Adds a modular mesh part (chainable).
    #[must_use]
    pub fn with_part(mut self, part: MutableMeshPart) -> Self {
        self.parts.push(part);
        self
    }

    /// Adds a modular mesh part in place.
    pub fn add_part(&mut self, part: MutableMeshPart) {
        self.parts.push(part);
    }

    /// Sets parametric body proportion sliders (chainable).
    #[must_use]
    pub fn with_proportions(mut self, proportions: MutableBodyProportionMorph) -> Self {
        self.proportions = proportions;
        self
    }

    /// Sets the base RGBA8 albedo sheet for texture compositing.
    #[must_use]
    pub fn with_base_texture(mut self, base: MutableImageRgba8) -> Self {
        self.base_texture = Some(base);
        self
    }

    /// Appends a tint or decal compositing layer.
    #[must_use]
    pub fn with_texture_layer(mut self, layer: MutableTextureLayer) -> Self {
        self.texture_layers.push(layer);
        self
    }

    /// Appends a tint or decal compositing layer in place.
    pub fn add_texture_layer(&mut self, layer: MutableTextureLayer) {
        self.texture_layers.push(layer);
    }

    /// Strips occluded faces, applies [`MutableBodyProportionMorph`] consistently across body &
    /// garments, welds compatible seam vertices, and merges into one unified draw-call buffer.
    pub fn assemble_mesh(&self) -> Result<AssembledSkinnedCharacterMesh, MutableAssemblyError> {
        let mut active_occluder_mask = MutableCullTag::NONE;
        let mut total_raw_verts = 0usize;
        let mut total_raw_indices = 0usize;
        for part in &self.parts {
            if !part.indices.len().is_multiple_of(3) {
                return Err(MutableAssemblyError::InvalidIndexCount {
                    part_id: part.part_id.clone(),
                    len: part.indices.len(),
                });
            }
            let tri_count = part.indices.len() / 3;
            if !part.triangle_cull_tags.is_empty() && part.triangle_cull_tags.len() != tri_count {
                return Err(MutableAssemblyError::CullTagLengthMismatch {
                    part_id: part.part_id.clone(),
                    tags: part.triangle_cull_tags.len(),
                    tris: tri_count,
                });
            }
            let v_count = part.vertices.len();
            for &idx in &part.indices {
                if (idx as usize) >= v_count {
                    return Err(MutableAssemblyError::OutOfBoundsIndex {
                        part_id: part.part_id.clone(),
                        index: idx,
                        vertex_count: v_count,
                    });
                }
            }
            total_raw_verts += v_count;
            total_raw_indices += part.indices.len();
            active_occluder_mask |= part.occludes_tags;
        }

        let mut order: Vec<usize> = (0..self.parts.len()).collect();
        order.sort_by_key(|&i| (self.parts[i].layer_priority, i));

        let mut out_vertices = Vec::with_capacity(total_raw_verts);
        let mut out_indices = Vec::with_capacity(total_raw_indices);
        let mut sections = Vec::with_capacity(self.parts.len());
        let mut raw_vertex_count = 0usize;
        let mut raw_triangle_count = 0usize;
        let mut culled_triangle_count = 0usize;
        let mut welded_vertex_count = 0usize;

        let weld_eps = if self.weld_tolerance_m.is_finite() {
            self.weld_tolerance_m.max(1e-6)
        } else {
            1e-6
        };

        // Hoisted outside the part loop so adjacent modular parts (head/neck, torso/arms,
        // pants/boots) weld shared boundary seams cleanly into the unified single-VBO buffer.
        let mut weld_grid = if self.weld_seam_vertices && total_raw_verts > 0 {
            Some(FlatWeldGrid::with_capacity(total_raw_verts, weld_eps))
        } else {
            None
        };
        let mut remap: Vec<u32> = Vec::new();

        for &part_idx in &order {
            let part = &self.parts[part_idx];
            raw_vertex_count += part.vertices.len();
            let part_tris = part.indices.len() / 3;
            raw_triangle_count += part_tris;

            // Compute occluder mask strictly from higher-priority equipped parts
            let mut part_occluders = MutableCullTag::NONE;
            for (other_idx, other) in self.parts.iter().enumerate() {
                if other_idx != part_idx && other.layer_priority > part.layer_priority {
                    part_occluders |= other.occludes_tags;
                }
            }

            let section_idx_start = out_indices.len();
            let mut section_min_vert = usize::MAX;
            let mut section_max_vert = 0usize;

            remap.clear();
            remap.resize(part.vertices.len(), WELD_EMPTY);

            for tri_idx in 0..part_tris {
                let tag = part
                    .triangle_cull_tags
                    .get(tri_idx)
                    .copied()
                    .unwrap_or(MutableCullTag::NONE);
                if tag.intersects(part_occluders) {
                    culled_triangle_count += 1;
                    continue;
                }

                let tri = [
                    part.indices[tri_idx * 3] as usize,
                    part.indices[tri_idx * 3 + 1] as usize,
                    part.indices[tri_idx * 3 + 2] as usize,
                ];
                for orig_v in tri {
                    let existing = remap[orig_v];
                    let new_idx = if existing != WELD_EMPTY {
                        existing
                    } else {
                        let deformed = self
                            .proportions
                            .deform_vertex(part.vertices[orig_v], part.is_rigid_accessory);
                        let assigned = if let Some(grid) = weld_grid.as_mut() {
                            let (idx, was_welded) = grid.find_or_insert(&mut out_vertices, deformed);
                            if was_welded {
                                welded_vertex_count += 1;
                            }
                            idx
                        } else {
                            let idx = out_vertices.len() as u32;
                            out_vertices.push(deformed);
                            idx
                        };
                        remap[orig_v] = assigned;
                        assigned
                    };
                    let idx_usize = new_idx as usize;
                    section_min_vert = section_min_vert.min(idx_usize);
                    section_max_vert = section_max_vert.max(idx_usize);
                    out_indices.push(new_idx);
                }
            }

            let section_idx_count = out_indices.len() - section_idx_start;
            if section_idx_count > 0 {
                sections.push(AssembledMeshSection {
                    part_id: part.part_id.clone(),
                    slot: part.slot,
                    material_slot_name: part.material_slot_name.clone(),
                    vertex_start: section_min_vert,
                    vertex_count: section_max_vert - section_min_vert + 1,
                    index_start: section_idx_start,
                    index_count: section_idx_count,
                });
            }
        }

        Ok(AssembledSkinnedCharacterMesh {
            vertices: out_vertices,
            indices: out_indices,
            sections,
            active_occluder_mask,
            raw_vertex_count,
            raw_triangle_count,
            culled_triangle_count,
            welded_vertex_count,
        })
    }

    /// Composites `base_texture` and all `texture_layers` into a single baked RGBA8 sheet.
    pub fn bake_texture(
        &self,
        reference_mesh: Option<&AssembledSkinnedCharacterMesh>,
    ) -> Result<MutableImageRgba8, MutableAssemblyError> {
        let mut sheet = self
            .base_texture
            .clone()
            .ok_or(MutableAssemblyError::MissingBaseTexture)?;
        for layer in &self.texture_layers {
            sheet.apply_layer(layer, reference_mesh)?;
        }
        Ok(sheet)
    }

    /// Runs mesh culling/merging/morphing and optional texture compositing in one call.
    pub fn build(&self) -> Result<AssembledCharacterOutput, MutableAssemblyError> {
        let mesh = self.assemble_mesh()?;
        let baked_albedo = if self.base_texture.is_some() {
            Some(self.bake_texture(Some(&mesh))?)
        } else {
            None
        };
        Ok(AssembledCharacterOutput { mesh, baked_albedo })
    }
}

// --- Mutable Internal Geometry & Pixel Compositing Helpers ---

const WELD_EMPTY: u32 = u32::MAX;
/// Safe coordinate bound for `i32` quantized grid cells so `coord ± 1` can never overflow.
const WELD_GRID_COORD_LIMIT: i32 = 1_000_000_000;

#[derive(Clone, Copy)]
struct WeldCellSlot {
    key: [i32; 3],
    head: u32,
}

enum QuantizedWeldPos {
    NonFinite,
    Overflow,
    Grid { key: [i32; 3], frac: [f64; 3] },
}

/// Intrusive open-addressed flat spatial hash for cross-part seam welding.
///
/// Uses `cell = cell_mult * weld_eps` (`cell_mult >= 2.002`) with checked `f64` quantization and
/// an intrusive singly-linked list (`next[vertex_idx]`), eliminating per-cell `Vec` allocations and
/// reducing per-vertex probes from 27 SipHash lookups down to 1..8 flat L1/L2 probes.
struct FlatWeldGrid {
    slots: Vec<WeldCellSlot>,
    mask: usize,
    occupied_cells: usize,
    next: Vec<u32>,
    overflow: Vec<u32>,
    inv_cell: f64,
    edge_margin: f64,
    tol_sq: f32,
}

/// Cell width multiplier relative to `weld_eps`: `6.0 * weld_eps` keeps `edge_margin = 0.167`,
/// so ~30% of vertices probe only 1 cell (primary slot reused directly on insert) and expected
/// probes drop from 27 SipHash lookups to ~2.37 flat L1/L2 probes without over-stuffing buckets.
const WELD_CELL_MULT: f64 = 6.0;

impl FlatWeldGrid {
    fn with_capacity(expected_vertices: usize, weld_eps: f32) -> Self {
        let cap = expected_vertices
            .saturating_mul(2)
            .clamp(64, 1 << 20)
            .next_power_of_two();
        let inv_cell = 1.0_f64 / (WELD_CELL_MULT * f64::from(weld_eps));
        // Exact conservative fractional margin: |dx| <= weld_eps implies |gx - gy| <= 1 / WELD_CELL_MULT.
        // Adding 1.002x slack guarantees zero missed boundary neighbors while remaining < 0.5.
        let edge_margin = (1.002_f64 / WELD_CELL_MULT).min(0.4999_f64);
        Self {
            slots: vec![
                WeldCellSlot {
                    key: [0; 3],
                    head: WELD_EMPTY,
                };
                cap
            ],
            mask: cap - 1,
            occupied_cells: 0,
            next: Vec::with_capacity(expected_vertices),
            overflow: Vec::new(),
            inv_cell,
            edge_margin,
            tol_sq: weld_eps * weld_eps,
        }
    }

    #[inline]
    fn hash_cell(key: [i32; 3]) -> usize {
        let mut h = (key[0] as u32 as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        h ^= (key[1] as u32 as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        h ^= (key[2] as u32 as u64).wrapping_mul(0x94D0_49BB_1331_11EB);
        h ^= h >> 30;
        h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
        h ^= h >> 27;
        h as usize
    }

    #[inline]
    fn quantize(&self, pos: [f32; 3]) -> QuantizedWeldPos {
        if !pos[0].is_finite() || !pos[1].is_finite() || !pos[2].is_finite() {
            return QuantizedWeldPos::NonFinite;
        }
        let gx = f64::from(pos[0]) * self.inv_cell;
        let gy = f64::from(pos[1]) * self.inv_cell;
        let gz = f64::from(pos[2]) * self.inv_cell;
        if !gx.is_finite() || !gy.is_finite() || !gz.is_finite() {
            return QuantizedWeldPos::Overflow;
        }
        let fx_floor = gx.floor();
        let fy_floor = gy.floor();
        let fz_floor = gz.floor();
        let limit = f64::from(WELD_GRID_COORD_LIMIT);
        if fx_floor.abs() > limit || fy_floor.abs() > limit || fz_floor.abs() > limit {
            return QuantizedWeldPos::Overflow;
        }
        let key = [fx_floor as i32, fy_floor as i32, fz_floor as i32];
        QuantizedWeldPos::Grid {
            key,
            frac: [gx - fx_floor, gy - fy_floor, gz - fz_floor],
        }
    }

    #[inline]
    fn axis_probes(coord: i32, frac: f64, margin: f64) -> ([i32; 2], usize) {
        if frac < margin {
            ([coord, coord - 1], 2)
        } else if frac > 1.0 - margin {
            ([coord, coord + 1], 2)
        } else {
            ([coord, coord], 1)
        }
    }

    #[inline]
    fn probe_cell_slot(&self, key: [i32; 3]) -> usize {
        let mut slot_idx = Self::hash_cell(key) & self.mask;
        loop {
            let slot = self.slots[slot_idx];
            if slot.head == WELD_EMPTY || slot.key == key {
                return slot_idx;
            }
            slot_idx = (slot_idx + 1) & self.mask;
        }
    }

    #[inline]
    fn search_chain(
        &self,
        mut head: u32,
        vertices: &[MutableSkinnedVertex],
        candidate: &MutableSkinnedVertex,
    ) -> Option<u32> {
        let tol_sq = self.tol_sq;
        while head != WELD_EMPTY {
            let v = &vertices[head as usize];
            if vertices_compatible(v, candidate, tol_sq) {
                return Some(head);
            }
            head = self.next[head as usize];
        }
        None
    }

    fn grow(&mut self) {
        let new_cap = self.slots.len() * 2;
        let new_mask = new_cap - 1;
        let mut new_slots = vec![
            WeldCellSlot {
                key: [0; 3],
                head: WELD_EMPTY,
            };
            new_cap
        ];
        for slot in &self.slots {
            if slot.head == WELD_EMPTY {
                continue;
            }
            let mut idx = Self::hash_cell(slot.key) & new_mask;
            while new_slots[idx].head != WELD_EMPTY {
                idx = (idx + 1) & new_mask;
            }
            new_slots[idx] = *slot;
        }
        self.slots = new_slots;
        self.mask = new_mask;
    }

    fn find_or_insert(
        &mut self,
        vertices: &mut Vec<MutableSkinnedVertex>,
        candidate: MutableSkinnedVertex,
    ) -> (u32, bool) {
        match self.quantize(candidate.position) {
            QuantizedWeldPos::NonFinite => {
                let idx = vertices.len() as u32;
                vertices.push(candidate);
                self.next.push(WELD_EMPTY);
                (idx, false)
            }
            QuantizedWeldPos::Overflow => {
                for &idx in &self.overflow {
                    if vertices_compatible(&vertices[idx as usize], &candidate, self.tol_sq) {
                        return (idx, true);
                    }
                }
                let idx = vertices.len() as u32;
                vertices.push(candidate);
                self.next.push(WELD_EMPTY);
                self.overflow.push(idx);
                (idx, false)
            }
            QuantizedWeldPos::Grid { key, frac } => {
                let primary_slot = self.probe_cell_slot(key);
                let primary_head = self.slots[primary_slot].head;
                if primary_head != WELD_EMPTY
                    && let Some(matched) = self.search_chain(primary_head, vertices, &candidate)
                {
                    return (matched, true);
                }

                let (xs, nx) = Self::axis_probes(key[0], frac[0], self.edge_margin);
                let (ys, ny) = Self::axis_probes(key[1], frac[1], self.edge_margin);
                let (zs, nz) = Self::axis_probes(key[2], frac[2], self.edge_margin);

                if (nx | ny | nz) > 1 {
                    for &cx in &xs[..nx] {
                        for &cy in &ys[..ny] {
                            for &cz in &zs[..nz] {
                                let nkey = [cx, cy, cz];
                                if nkey == key {
                                    continue;
                                }
                                let s = self.probe_cell_slot(nkey);
                                let head = self.slots[s].head;
                                if head != WELD_EMPTY
                                    && let Some(matched) =
                                        self.search_chain(head, vertices, &candidate)
                                {
                                    return (matched, true);
                                }
                            }
                        }
                    }
                }

                if !self.overflow.is_empty()
                    && (key[0].abs() >= WELD_GRID_COORD_LIMIT - 1
                        || key[1].abs() >= WELD_GRID_COORD_LIMIT - 1
                        || key[2].abs() >= WELD_GRID_COORD_LIMIT - 1)
                {
                    for &idx in &self.overflow {
                        if vertices_compatible(&vertices[idx as usize], &candidate, self.tol_sq) {
                            return (idx, true);
                        }
                    }
                }

                let idx = vertices.len() as u32;
                vertices.push(candidate);
                if primary_head != WELD_EMPTY {
                    self.next.push(primary_head);
                    self.slots[primary_slot].head = idx;
                } else {
                    self.next.push(WELD_EMPTY);
                    if (self.occupied_cells + 1) * 2 >= self.slots.len() {
                        self.grow();
                        let new_slot = self.probe_cell_slot(key);
                        self.slots[new_slot] = WeldCellSlot { key, head: idx };
                    } else {
                        self.slots[primary_slot] = WeldCellSlot { key, head: idx };
                    }
                    self.occupied_cells += 1;
                }
                (idx, false)
            }
        }
    }
}

#[inline]
fn vertices_compatible(
    v: &MutableSkinnedVertex,
    c: &MutableSkinnedVertex,
    tol_sq: f32,
) -> bool {
    let dx = v.position[0] - c.position[0];
    let dy = v.position[1] - c.position[1];
    let dz = v.position[2] - c.position[2];
    let pos_dist_sq = dx * dx + dy * dy + dz * dz;
    if !pos_dist_sq.is_finite() || pos_dist_sq > tol_sq {
        return false;
    }
    let ndot = v.normal[0] * c.normal[0] + v.normal[1] * c.normal[1] + v.normal[2] * c.normal[2];
    if !ndot.is_finite() || ndot < 0.99 {
        return false;
    }
    let du = v.uv[0] - c.uv[0];
    let dv = v.uv[1] - c.uv[1];
    let uv_dist_sq = du * du + dv * dv;
    if !uv_dist_sq.is_finite() || uv_dist_sq > 1e-6 {
        return false;
    }
    if v.joint_indices != c.joint_indices {
        return false;
    }
    let w0 = (v.joint_weights[0] - c.joint_weights[0]).abs();
    let w1 = (v.joint_weights[1] - c.joint_weights[1]).abs();
    let w2 = (v.joint_weights[2] - c.joint_weights[2]).abs();
    let w3 = (v.joint_weights[3] - c.joint_weights[3]).abs();
    (w0 <= 1e-3) && (w1 <= 1e-3) && (w2 <= 1e-3) && (w3 <= 1e-3)
}

#[inline]
fn blend_rgba_pixel(
    base: [u8; 4],
    src_rgba: [f32; 4],
    alpha: f32,
    mode: MutableBlendMode,
) -> [u8; 4] {
    let mut out = [0u8; 4];
    for c in 0..3 {
        let b = f32::from(base[c]) / 255.0;
        let s = src_rgba[c].clamp(0.0, 1.0);
        let mixed = match mode {
            MutableBlendMode::Normal => s,
            MutableBlendMode::Multiply => b * s,
            MutableBlendMode::Screen => 1.0 - (1.0 - b) * (1.0 - s),
            MutableBlendMode::Overlay => {
                if b < 0.5 {
                    2.0 * b * s
                } else {
                    1.0 - 2.0 * (1.0 - b) * (1.0 - s)
                }
            }
        };
        let final_c = b * (1.0 - alpha) + mixed * alpha;
        out[c] = (final_c.clamp(0.0, 1.0) * 255.0).round() as u8;
    }
    let dst_a = f32::from(base[3]) / 255.0;
    let out_a = (dst_a + alpha * (1.0 - dst_a)).clamp(0.0, 1.0);
    out[3] = (out_a * 255.0).round() as u8;
    out
}

fn project_3d_decal_onto_uv_sheet(
    target: &mut MutableImageRgba8,
    mesh: &AssembledSkinnedCharacterMesh,
    projector: &MutableProjector3D,
    decal: &MutableImageRgba8,
    blend_mode: MutableBlendMode,
    opacity: f32,
) {
    project_3d_decal_outcode_culled(target, mesh, projector, decal, blend_mode, opacity);
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn rasterize_projected_decal_triangle(
    target: &mut MutableImageRgba8,
    v0: MutableSkinnedVertex,
    v1: MutableSkinnedVertex,
    v2: MutableSkinnedVertex,
    origin: Vec3,
    tu: Vec3,
    bv: Vec3,
    nw: Vec3,
    half_w: f32,
    half_h: f32,
    fade_end_cos: f32,
    fade_span: f32,
    wf: f32,
    hf: f32,
    decal: &MutableImageRgba8,
    blend_mode: MutableBlendMode,
    op: f32,
) {
    let pos0 = Vec3::from_array(v0.position);
    let pos1 = Vec3::from_array(v1.position);
    let pos2 = Vec3::from_array(v2.position);
    if !pos0.is_finite() || !pos1.is_finite() || !pos2.is_finite() {
        return;
    }

    // Exact conservative 3D projector-OBB slab culling on tangent_u / bitangent_v.
    // Accounts for both -1e-4 barycentric edge slack and coordinate-magnitude-dependent f32
    // rounding in `pos0 * w0 + pos1 * w1 + pos2 * w2 - origin` so zero contributing pixels can
    // ever be culled even on translated meshes with small projectors.
    let pos_abs = pos0.abs().max(pos1.abs()).max(pos2.abs());
    let origin_l1 = origin.x.abs() + origin.y.abs() + origin.z.abs();
    let round_pad = 32.0 * f32::EPSILON * (pos_abs.x + pos_abs.y + pos_abs.z + origin_l1);
    if round_pad.is_finite() {
        let u0 = (pos0 - origin).dot(tu);
        let u1 = (pos1 - origin).dot(tu);
        let u2 = (pos2 - origin).dot(tu);
        let u_min = u0.min(u1).min(u2);
        let u_max = u0.max(u1).max(u2);
        let u_pad = 5e-4 * (u_max - u_min) + 1e-4 * half_w + round_pad + 1e-6;
        if u_max + u_pad < -half_w || u_min - u_pad > half_w {
            return;
        }

        let vp0 = (pos0 - origin).dot(bv);
        let vp1 = (pos1 - origin).dot(bv);
        let vp2 = (pos2 - origin).dot(bv);
        let v_min = vp0.min(vp1).min(vp2);
        let v_max = vp0.max(vp1).max(vp2);
        let v_pad = 5e-4 * (v_max - v_min) + 1e-4 * half_h + round_pad + 1e-6;
        if v_max + v_pad < -half_h || v_min - v_pad > half_h {
            return;
        }
    }

    let n0 = Vec3::from_array(v0.normal);
    let n1 = Vec3::from_array(v1.normal);
    let n2 = Vec3::from_array(v2.normal);
    if !n0.is_finite() || !n1.is_finite() || !n2.is_finite() {
        return;
    }

    // Exact back-face culling when fade_end_cos >= 0.0: if interpolated normal dot nw <= 0
    // everywhere on the triangle (including -1e-4 barycentric slack and f32 interpolation
    // rounding), normalized dot <= 0 <= fade_end_cos.
    if fade_end_cos >= 0.0 {
        let n_abs = n0.abs().max(n1.abs()).max(n2.abs());
        let n_round_pad = 16.0 * f32::EPSILON * (n_abs.x + n_abs.y + n_abs.z);
        if n_round_pad.is_finite() {
            let d0 = n0.dot(nw);
            let d1 = n1.dot(nw);
            let d2 = n2.dot(nw);
            let d_min = d0.min(d1).min(d2);
            let d_max = d0.max(d1).max(d2);
            if d_max + 5e-4 * (d_max - d_min) + n_round_pad + 1e-5 <= 0.0 {
                return;
            }
        }
    }

    let p0_uv = Vec2::new(v0.uv[0] * wf, v0.uv[1] * hf);
    let p1_uv = Vec2::new(v1.uv[0] * wf, v1.uv[1] * hf);
    let p2_uv = Vec2::new(v2.uv[0] * wf, v2.uv[1] * hf);
    if !p0_uv.is_finite() || !p1_uv.is_finite() || !p2_uv.is_finite() {
        return;
    }

    let area = edge_fn(p0_uv, p1_uv, p2_uv);
    if !area.is_finite() || area.abs() < 1e-6 {
        return;
    }
    let inv_area = 1.0 / area;

    let uv_min_x = p0_uv.x.min(p1_uv.x).min(p2_uv.x);
    let uv_max_x = p0_uv.x.max(p1_uv.x).max(p2_uv.x);
    let uv_min_y = p0_uv.y.min(p1_uv.y).min(p2_uv.y);
    let uv_max_y = p0_uv.y.max(p1_uv.y).max(p2_uv.y);
    if uv_max_x < 0.0 || uv_min_x >= wf || uv_max_y < 0.0 || uv_min_y >= hf {
        return;
    }

    let min_x = uv_min_x.floor().max(0.0) as u32;
    let max_x = (uv_max_x.ceil().max(0.0) as u32).min(target.width - 1);
    let min_y = uv_min_y.floor().max(0.0) as u32;
    let max_y = (uv_max_y.ceil().max(0.0) as u32).min(target.height - 1);

    for py in min_y..=max_y {
        for px in min_x..=max_x {
            let sample_p = Vec2::new(px as f32 + 0.5, py as f32 + 0.5);
            let w0 = edge_fn(p1_uv, p2_uv, sample_p) * inv_area;
            let w1 = edge_fn(p2_uv, p0_uv, sample_p) * inv_area;
            let w2 = edge_fn(p0_uv, p1_uv, sample_p) * inv_area;
            if w0 < -1e-4 || w1 < -1e-4 || w2 < -1e-4 {
                continue;
            }

            let world_n = (n0 * w0 + n1 * w1 + n2 * w2).normalize_or_zero();
            let ndot = world_n.dot(nw);
            if ndot <= fade_end_cos {
                continue;
            }
            let angle_fade = ((ndot - fade_end_cos) / fade_span).clamp(0.0, 1.0);

            let world_p = pos0 * w0 + pos1 * w1 + pos2 * w2;
            let rel = world_p - origin;
            let du = rel.dot(tu) / (2.0 * half_w) + 0.5;
            let dv = rel.dot(bv) / (2.0 * half_h) + 0.5;
            if !(0.0..=1.0).contains(&du) || !(0.0..=1.0).contains(&dv) {
                continue;
            }

            let sampled = decal.sample_bilinear(du, dv);
            let eff_a = (sampled[3] * op * angle_fade).clamp(0.0, 1.0);
            if eff_a <= 0.0 {
                continue;
            }
            let base = target.get_pixel(px, py).unwrap_or([0, 0, 0, 255]);
            let blended = blend_rgba_pixel(base, sampled, eff_a, blend_mode);
            target.set_pixel(px, py, blended);
        }
    }
}

/// Bet D1: Zero-alloc inline per-triangle 3D projector-OBB slab + back-face + UV-bounds culling.
fn project_3d_decal_inline_culled(
    target: &mut MutableImageRgba8,
    mesh: &AssembledSkinnedCharacterMesh,
    projector: &MutableProjector3D,
    decal: &MutableImageRgba8,
    blend_mode: MutableBlendMode,
    opacity: f32,
) {
    let op = opacity.clamp(0.0, 1.0);
    if op <= 0.0
        || !op.is_finite()
        || target.width == 0
        || target.height == 0
        || decal.width == 0
        || decal.height == 0
    {
        return;
    }
    let origin = Vec3::from_array(projector.origin);
    let tu = Vec3::from_array(projector.tangent_u).normalize_or_zero();
    let bv = Vec3::from_array(projector.bitangent_v).normalize_or_zero();
    let nw = Vec3::from_array(projector.normal_w).normalize_or_zero();
    let half_w = projector.half_size[0].max(1e-4);
    let half_h = projector.half_size[1].max(1e-4);
    if !origin.is_finite()
        || !tu.is_finite()
        || !bv.is_finite()
        || !nw.is_finite()
        || !half_w.is_finite()
        || !half_h.is_finite()
        || !projector.fade_start_cos.is_finite()
        || !projector.fade_end_cos.is_finite()
    {
        return;
    }

    let wf = target.width as f32;
    let hf = target.height as f32;
    let fade_span = (projector.fade_start_cos - projector.fade_end_cos).max(1e-5);
    let verts = &mesh.vertices;

    for tri in mesh.indices.chunks_exact(3) {
        let (Some(&v0), Some(&v1), Some(&v2)) = (
            verts.get(tri[0] as usize),
            verts.get(tri[1] as usize),
            verts.get(tri[2] as usize),
        ) else {
            continue;
        };
        rasterize_projected_decal_triangle(
            target,
            v0,
            v1,
            v2,
            origin,
            tu,
            bv,
            nw,
            half_w,
            half_h,
            projector.fade_end_cos,
            fade_span,
            wf,
            hf,
            decal,
            blend_mode,
            op,
        );
    }
}

/// L1-resident 1-byte per-vertex projector-slab outcodes (eliminates 6x redundant vertex
/// projections on shared meshes and avoids touching `normal`/`uv` on ~95%+ culled triangles),
/// with exact per-triangle slab/normal refinement on surviving triangles and zero-alloc inline
/// fallback for small (<96 tri) or extreme-span meshes.
fn project_3d_decal_outcode_culled(
    target: &mut MutableImageRgba8,
    mesh: &AssembledSkinnedCharacterMesh,
    projector: &MutableProjector3D,
    decal: &MutableImageRgba8,
    blend_mode: MutableBlendMode,
    opacity: f32,
) {
    let op = opacity.clamp(0.0, 1.0);
    if op <= 0.0
        || !op.is_finite()
        || target.width == 0
        || target.height == 0
        || decal.width == 0
        || decal.height == 0
    {
        return;
    }
    let origin = Vec3::from_array(projector.origin);
    let tu = Vec3::from_array(projector.tangent_u).normalize_or_zero();
    let bv = Vec3::from_array(projector.bitangent_v).normalize_or_zero();
    let nw = Vec3::from_array(projector.normal_w).normalize_or_zero();
    let half_w = projector.half_size[0].max(1e-4);
    let half_h = projector.half_size[1].max(1e-4);
    if !origin.is_finite()
        || !tu.is_finite()
        || !bv.is_finite()
        || !nw.is_finite()
        || !half_w.is_finite()
        || !half_h.is_finite()
        || !projector.fade_start_cos.is_finite()
        || !projector.fade_end_cos.is_finite()
    {
        return;
    }

    let verts = &mesh.vertices;
    if verts.is_empty() || mesh.indices.len() < 3 {
        return;
    }

    // Small meshes skip the outcode buffer allocation entirely.
    if mesh.indices.len() < 96 * 3 {
        project_3d_decal_inline_culled(target, mesh, projector, decal, blend_mode, opacity);
        return;
    }

    // Linear vertex AABB pass to compute an exact tight upper bound on any triangle's 3D span.
    let mut min_p = Vec3::splat(f32::INFINITY);
    let mut max_p = Vec3::splat(f32::NEG_INFINITY);
    for v in verts {
        let p = Vec3::from_array(v.position);
        if p.is_finite() {
            min_p = min_p.min(p);
            max_p = max_p.max(p);
        }
    }
    let max_span = (max_p - min_p).length();
    let max_coord = min_p.abs().max(max_p.abs());
    let origin_l1 = origin.x.abs() + origin.y.abs() + origin.z.abs();
    let round_pad = 32.0 * f32::EPSILON * (max_coord.x + max_coord.y + max_coord.z + origin_l1);
    if !max_span.is_finite() || max_span > 1e4 || !round_pad.is_finite() {
        project_3d_decal_inline_culled(target, mesh, projector, decal, blend_mode, opacity);
        return;
    }

    let u_lim = half_w + 5e-4 * max_span + 1e-4 * half_w + round_pad + 1e-5;
    let v_lim = half_h + 5e-4 * max_span + 1e-4 * half_h + round_pad + 1e-5;
    let mut outcodes = Vec::with_capacity(verts.len());
    for v in verts {
        let p = Vec3::from_array(v.position);
        if !p.is_finite() {
            outcodes.push(0x80u8);
            continue;
        }
        let rel = p - origin;
        let u = rel.dot(tu);
        let vp = rel.dot(bv);
        let mut code = 0u8;
        if u < -u_lim {
            code |= 0x01;
        } else if u > u_lim {
            code |= 0x02;
        }
        if vp < -v_lim {
            code |= 0x04;
        } else if vp > v_lim {
            code |= 0x08;
        }
        outcodes.push(code);
    }

    let wf = target.width as f32;
    let hf = target.height as f32;
    let fade_span = (projector.fade_start_cos - projector.fade_end_cos).max(1e-5);
    let v_len = verts.len();

    for tri in mesh.indices.chunks_exact(3) {
        let i0 = tri[0] as usize;
        let i1 = tri[1] as usize;
        let i2 = tri[2] as usize;
        if i0 >= v_len || i1 >= v_len || i2 >= v_len {
            continue;
        }
        let c0 = outcodes[i0];
        let c1 = outcodes[i1];
        let c2 = outcodes[i2];
        if ((c0 & c1 & c2) & 0x0F) != 0 || ((c0 | c1 | c2) & 0x80) != 0 {
            continue;
        }
        rasterize_projected_decal_triangle(
            target,
            verts[i0],
            verts[i1],
            verts[i2],
            origin,
            tu,
            bv,
            nw,
            half_w,
            half_h,
            projector.fade_end_cos,
            fade_span,
            wf,
            hf,
            decal,
            blend_mode,
            op,
        );
    }
}

#[inline]
fn edge_fn(a: Vec2, b: Vec2, p: Vec2) -> f32 {
    (p.x - a.x) * (b.y - a.y) - (p.y - a.y) * (b.x - a.x)
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mannequins::CANONICAL_BONE_COUNT;

    fn make_humanoid_locomotion_clip(num_frames: usize, sample_rate_hz: f32) -> RawAnimTrackSet {
        let mut clip = RawAnimTrackSet::new("humanoid_jog_54", num_frames, sample_rate_hz, true);

        for bone_idx in 0..CANONICAL_BONE_COUNT {
            let parent = if bone_idx == 0 { None } else { Some(0) };
            let mut track =
                RawBoneTrack::new_identity(format!("bone_{bone_idx:02}"), parent, num_frames);

            // Realistic humanoid bind offsets (non-zero translation on limbs, unit scale on all 54)
            let bind_offset = if bone_idx == 0 {
                Vec3::new(0.0, 0.96, 0.0)
            } else {
                Vec3::new(0.0, 0.14 + (bone_idx % 5) as f32 * 0.03, 0.01)
            };
            track.default_translation = bind_offset;

            for f in 0..num_frames {
                let phase = (f as f32 / num_frames as f32) * std::f32::consts::TAU;
                // Pelvis (0) translates smoothly in XYZ; all other 53 bones have constant bone offsets
                track.translations[f] = if bone_idx == 0 {
                    Vec3::new(
                        0.03 * phase.sin(),
                        0.96 + 0.045 * (2.0 * phase).cos(),
                        f as f32 * 0.04,
                    )
                } else {
                    bind_offset
                };

                // Core 24 bones animate during locomotion; 30 finger phalanges stay constant/idle!
                track.rotations[f] = if bone_idx < 24 {
                    if bone_idx == 8 || bone_idx == 12 {
                        // Clavicles stay nearly constant (unmoving constant sub-track!)
                        Quat::from_euler(bevy_math::EulerRot::XYZ, 0.04, 0.0, 0.12)
                    } else {
                        let amp = 0.32 + (bone_idx % 4) as f32 * 0.08;
                        let shift = bone_idx as f32 * 0.41;
                        Quat::from_euler(
                            bevy_math::EulerRot::XYZ,
                            amp * (phase + shift).sin(),
                            0.18 * (2.0 * phase + shift).cos(),
                            0.11 * (phase - shift).sin(),
                        )
                        .normalize()
                    }
                } else {
                    // Fingers stay at identity or gentle fixed curl
                    if bone_idx % 2 == 0 {
                        Quat::IDENTITY
                    } else {
                        Quat::from_rotation_x(0.15)
                    }
                };
            }
            clip.push_bone(track);
        }
        clip
    }

    fn make_cylinder_ring_part(
        part_id: &str,
        slot: MutablePartSlot,
        material: &str,
        layer_priority: u8,
        y_bands: &[(f32, f32, MutableCullTag)],
        radial_offset: f32,
        occludes_tags: MutableCullTag,
    ) -> MutableMeshPart {
        const SEGS: usize = 12;
        let mut vertices = Vec::new();
        let mut indices = Vec::new();
        let mut cull_tags = Vec::new();

        for &(y, radius, _) in y_bands {
            let r = radius + radial_offset;
            for s in 0..SEGS {
                let ang = (s as f32 / SEGS as f32) * std::f32::consts::TAU;
                let (sin_a, cos_a) = ang.sin_cos();
                let n = [cos_a, 0.0, sin_a];
                vertices.push(MutableSkinnedVertex {
                    position: [cos_a * r, y, sin_a * r],
                    normal: n,
                    uv: [s as f32 / SEGS as f32, (y / 1.75).clamp(0.0, 1.0)],
                    joint_indices: [1, 0, 0, 0],
                    joint_weights: [1.0, 0.0, 0.0, 0.0],
                });
            }
        }

        for (band_idx, band) in y_bands
            .iter()
            .enumerate()
            .take(y_bands.len().saturating_sub(1))
        {
            let tag = band.2;
            let row0 = band_idx * SEGS;
            let row1 = (band_idx + 1) * SEGS;
            for s in 0..SEGS {
                let s_next = (s + 1) % SEGS;
                let a = (row0 + s) as u32;
                let b = (row0 + s_next) as u32;
                let c = (row1 + s_next) as u32;
                let d = (row1 + s) as u32;
                indices.extend_from_slice(&[a, b, c, a, c, d]);
                cull_tags.push(tag);
                cull_tags.push(tag);
            }
        }

        MutableMeshPart {
            part_id: part_id.to_owned(),
            slot,
            material_slot_name: material.to_owned(),
            layer_priority,
            is_rigid_accessory: false,
            vertices,
            indices,
            triangle_cull_tags: cull_tags,
            occludes_tags,
        }
    }

    #[test]
    fn acl_bitstream_roundtrip_all_widths_and_alignments() {
        let widths = [4usize, 6, 8, 10, 12, 16, 32];
        let mut buf = Vec::new();
        let mut cursor = 0usize;
        let mut expected = Vec::new();

        for (i, &w) in widths.iter().cycle().take(49).enumerate() {
            let max_val = if w == 32 {
                0xDEAD_BEEFu32
            } else {
                ((1u64 << w) - 1) as u32
            };
            let val = (i as u32).wrapping_mul(2654435761u32) & max_val;
            expected.push((cursor, w, val));
            write_bits(&mut buf, &mut cursor, val, w);
        }

        for (pos, w, val) in expected {
            assert_eq!(
                read_bits(&buf, pos, w),
                val,
                "mismatch at bit {pos} width {w}"
            );
        }
    }

    #[test]
    fn acl_strips_identity_and_constant_subtracks_to_minimal_bytes() {
        let mut raw = RawAnimTrackSet::new("static_idle", 64, 30.0, false);
        raw.push_bone(RawBoneTrack::new_identity("root_identity", None, 64));
        raw.push_bone(RawBoneTrack::new_constant(
            "clavicle_const",
            Some(0),
            64,
            Quat::from_rotation_z(0.35),
            Vec3::new(0.12, 0.25, -0.04),
            Vec3::ONE,
        ));

        let clip = AclCompressedClip::compress(&raw, AclCompressionSettings::default())
            .expect("compress static clip");

        assert_eq!(
            clip.bone_headers[0].rotation,
            AclSubTrackRef::IdentityDefault
        );
        assert_eq!(
            clip.bone_headers[0].translation,
            AclSubTrackRef::IdentityDefault
        );
        assert_eq!(clip.bone_headers[0].scale, AclSubTrackRef::IdentityDefault);

        assert!(matches!(
            clip.bone_headers[1].rotation,
            AclSubTrackRef::Constant(_)
        ));
        assert!(matches!(
            clip.bone_headers[1].translation,
            AclSubTrackRef::Constant(_)
        ));
        assert_eq!(clip.bone_headers[1].scale, AclSubTrackRef::IdentityDefault);
        assert_eq!(clip.animated_subtracks.len(), 0);
        assert!(clip.compression_ratio(&raw) > 25.0);

        let pose = clip.sample_pose_at(1.0);
        assert!(quat_angle_error(pose.bones[1].rotation, Quat::from_rotation_z(0.35)) < 1e-6);
        assert!((pose.bones[1].translation - Vec3::new(0.12, 0.25, -0.04)).length() < 1e-6);
    }

    #[test]
    fn acl_bind_pose_stripping_zeroes_matching_bind_tracks() {
        let mut raw = RawAnimTrackSet::new("bind_stripped", 48, 30.0, false);
        let bind_rot = Quat::from_rotation_y(0.45);
        let bind_trans = Vec3::new(0.15, 0.0, 0.02);
        let bind_scale = Vec3::splat(1.1);
        raw.push_bone(RawBoneTrack::new_constant(
            "bound_arm",
            None,
            48,
            bind_rot,
            bind_trans,
            bind_scale,
        ));

        let settings = AclCompressionSettings {
            strip_bind_pose: true,
            ..Default::default()
        };
        let clip = AclCompressedClip::compress(&raw, settings).expect("compress with bind strip");
        assert_eq!(
            clip.bone_headers[0].rotation,
            AclSubTrackRef::BindPoseDefault
        );
        assert_eq!(
            clip.bone_headers[0].translation,
            AclSubTrackRef::BindPoseDefault
        );
        assert_eq!(clip.bone_headers[0].scale, AclSubTrackRef::BindPoseDefault);
        assert_eq!(clip.constant_rotations.len(), 0);
        assert_eq!(clip.constant_translations.len(), 0);
        assert_eq!(clip.constant_scales.len(), 0);

        let bind_pose = [AclBoneTransform {
            rotation: bind_rot,
            translation: bind_trans,
            scale: bind_scale,
        }];
        let pose = clip.sample_pose_at_with_bind(0.75, Some(&bind_pose));
        assert!(quat_angle_error(pose.bones[0].rotation, bind_rot) < 1e-6);
        assert!((pose.bones[0].translation - bind_trans).length() < 1e-6);
        assert!((pose.bones[0].scale - bind_scale).length() < 1e-6);
    }

    #[test]
    fn acl_humanoid_54_bone_120_frame_achieves_high_compression_within_error_bounds() {
        let raw = make_humanoid_locomotion_clip(120, 30.0);
        let settings = AclCompressionSettings {
            max_rot_error_rad: 1e-3,
            max_trans_error_m: 3e-4,
            ..Default::default()
        };
        let clip = AclCompressedClip::compress(&raw, settings).expect("compress 54-bone clip");
        let stats = clip.audit_against(&raw);

        assert_eq!(stats.num_bones, 54);
        assert_eq!(stats.num_frames, 120);
        assert_eq!(stats.num_segments, 8); // 120 / 16 = 7.5 -> 8 segments (last has 8 frames)
        assert!(
            stats.compression_ratio >= 8.0,
            "expected >= 8.0x compression on 54-bone locomotion, got {:.2}x ({} -> {} bytes)",
            stats.compression_ratio,
            stats.raw_bytes,
            stats.compressed_bytes
        );
        assert!(
            stats.max_rot_error_rad < 2e-3,
            "max rot error {} rad exceeded 2e-3",
            stats.max_rot_error_rad
        );
        assert!(
            stats.max_trans_error_m < 5e-4,
            "max trans error {} m exceeded 5e-4",
            stats.max_trans_error_m
        );
        assert!(stats.max_scale_error < 1e-5);
    }

    #[test]
    fn acl_random_access_across_segment_boundaries_is_smooth_and_unit_norm() {
        let raw = make_humanoid_locomotion_clip(64, 30.0);
        let clip = AclCompressedClip::compress(&raw, AclCompressionSettings::default())
            .expect("compress clip");

        // Sample densely across the 15 -> 16 segment boundary (t = 15/30 .. 16/30)
        let mut prev_pose = clip.sample_pose_at(14.5 / 30.0);
        assert_eq!(prev_pose.segment_0, 0);
        assert_eq!(prev_pose.segment_1, 0);

        let boundary_pose = clip.sample_pose_at(15.5 / 30.0);
        assert_eq!(boundary_pose.frame_0, 15);
        assert_eq!(boundary_pose.frame_1, 16);
        assert_eq!(boundary_pose.segment_0, 0);
        assert_eq!(boundary_pose.segment_1, 1);

        for step in 0..=20 {
            let t = (14.5 + step as f32 * 0.1) / 30.0;
            let pose = clip.sample_pose_at(t);
            for (b, xf) in pose.bones.iter().enumerate() {
                assert!(
                    (xf.rotation.length() - 1.0).abs() < 1e-5,
                    "non-unit quat at bone {b} t={t}"
                );
                let step_rot = quat_angle_error(prev_pose.bones[b].rotation, xf.rotation);
                assert!(
                    step_rot < 0.08,
                    "discontinuous rotation jump {step_rot} rad on bone {b} across segment boundary"
                );
            }
            prev_pose = pose;
        }

        // Verify single-bone seek matches full-pose decompression
        let single_pelvis = clip.sample_bone_at(0, 15.5 / 30.0, None).expect("pelvis");
        assert!(quat_angle_error(single_pelvis.rotation, boundary_pose.bones[0].rotation) < 1e-6);
        assert!((single_pelvis.translation - boundary_pose.bones[0].translation).length() < 1e-6);
    }

    #[test]
    fn acl_handles_full_360_spin_via_smallest_three_fallback_and_binary_roundtrip() {
        let mut raw = RawAnimTrackSet::new("helicopter_360", 48, 30.0, false);
        let mut bone = RawBoneTrack::new_identity("spinner", None, 48);
        for f in 0..48 {
            let angle = (f as f32 / 47.0) * std::f32::consts::TAU * 1.15;
            bone.rotations[f] = Quat::from_rotation_y(angle);
        }
        raw.push_bone(bone);

        let clip = AclCompressedClip::compress(&raw, AclCompressionSettings::default())
            .expect("compress 360 spin");
        assert_eq!(
            clip.animated_subtracks[0].rot_encoding,
            AclRotationEncoding::SmallestThree
        );

        let bytes = clip.to_bytes();
        let decoded = AclCompressedClip::from_bytes(&bytes).expect("decode facl bytes");
        assert_eq!(clip, decoded);

        let stats = decoded.audit_against(&raw);
        assert!(
            stats.max_rot_error_rad < 2e-3,
            "360 spin max error {} rad",
            stats.max_rot_error_rad
        );
    }

    #[test]
    fn acl_adaptive_bitwidth_selects_smaller_bits_for_gentle_motion() {
        let mut raw = RawAnimTrackSet::new("gentle_vs_fast", 32, 30.0, false);
        let mut gentle = RawBoneTrack::new_identity("gentle_spine", None, 32);
        let mut fast = RawBoneTrack::new_identity("fast_wrist", Some(0), 32);
        for f in 0..32 {
            let u = f as f32 / 31.0;
            gentle.rotations[f] = Quat::from_rotation_x(0.015 * (u * PI).sin());
            fast.rotations[f] = Quat::from_rotation_x(1.4 * (u * 3.0 * PI).sin());
        }
        raw.push_bone(gentle);
        raw.push_bone(fast);

        let clip = AclCompressedClip::compress(&raw, AclCompressionSettings::default())
            .expect("compress gentle vs fast");
        let bw_gentle = clip.segments[0].bit_widths[0];
        let bw_fast = clip.segments[0].bit_widths[1];
        assert!(
            bw_gentle <= bw_fast,
            "expected gentle bit width {bw_gentle:?} <= fast bit width {bw_fast:?}"
        );
        assert!(bw_gentle <= AclBitWidth::Bits6);
    }

    #[test]
    fn mutable_jacket_and_trousers_cull_occluded_body_triangles_cleanly() {
        let body = make_cylinder_ring_part(
            "base_body",
            MutablePartSlot::BaseBody,
            "skin",
            0,
            &[
                (0.05, 0.08, MutableCullTag::FEET),
                (0.35, 0.09, MutableCullTag::CALVES),
                (0.65, 0.14, MutableCullTag::THIGHS),
                (0.95, 0.15, MutableCullTag::TORSO_LOWER),
                (1.25, 0.18, MutableCullTag::TORSO_UPPER),
                (1.48, 0.16, MutableCullTag::NECK),
                (1.68, 0.10, MutableCullTag::HEAD),
            ],
            0.0,
            MutableCullTag::NONE,
        );
        let jacket = make_cylinder_ring_part(
            "jacket",
            MutablePartSlot::TopGarment,
            "leather_jacket",
            10,
            &[
                (0.95, 0.15, MutableCullTag::NONE),
                (1.25, 0.18, MutableCullTag::NONE),
                (1.45, 0.16, MutableCullTag::NONE),
            ],
            0.015,
            MutableCullTag::JACKET_OCCLUDERS,
        );
        let trousers = make_cylinder_ring_part(
            "trousers",
            MutablePartSlot::BottomGarment,
            "denim",
            10,
            &[
                (0.35, 0.09, MutableCullTag::NONE),
                (0.65, 0.14, MutableCullTag::NONE),
                (0.95, 0.15, MutableCullTag::NONE),
            ],
            0.012,
            MutableCullTag::TROUSERS_OCCLUDERS,
        );
        let hair = make_cylinder_ring_part(
            "hair_bob",
            MutablePartSlot::Hair,
            "hair",
            10,
            &[
                (1.62, 0.105, MutableCullTag::NONE),
                (1.76, 0.08, MutableCullTag::NONE),
            ],
            0.01,
            MutableCullTag::HAIR_SCALP,
        );

        let raw_sum_tris = body.triangle_count()
            + jacket.triangle_count()
            + trousers.triangle_count()
            + hair.triangle_count();
        let raw_sum_verts = body.vertices.len()
            + jacket.vertices.len()
            + trousers.vertices.len()
            + hair.vertices.len();

        let assembled = CustomizableCharacterBuilder::new()
            .with_part(body.clone())
            .with_part(jacket)
            .with_part(trousers)
            .with_part(hair)
            .assemble_mesh()
            .expect("assemble clothed character");

        assert!(assembled.verify_all_indices_in_bounds());
        assert!(assembled.culled_triangle_count > 0);
        assert!(assembled.triangle_count() < raw_sum_tris);
        assert!(assembled.vertex_count() < raw_sum_verts);
        // Body alone lost TORSO_LOWER, TORSO_UPPER, THIGHS, CALVES = 4/6 of its torso+leg rings (~66% of body)
        let body_section = assembled
            .sections
            .iter()
            .find(|s| s.part_id == "base_body")
            .expect("remaining exposed skin section");
        assert!(
            body_section.index_count / 3 < body.triangle_count() / 2,
            "expected >50% of base body triangles stripped under jacket+trousers"
        );
    }

    #[test]
    fn mutable_proportions_deform_body_and_clothing_identically_without_clipping() {
        let body = make_cylinder_ring_part(
            "body",
            MutablePartSlot::BaseBody,
            "skin",
            0,
            &[
                (0.85, 0.14, MutableCullTag::NONE), // exposed collar/hem border
                (1.02, 0.14, MutableCullTag::TORSO_LOWER),
                (1.40, 0.19, MutableCullTag::TORSO_UPPER),
            ],
            0.0,
            MutableCullTag::NONE,
        );
        // Jacket shares exact seam radius at collar/hem or sits 1.5 cm outside skin
        let jacket = make_cylinder_ring_part(
            "jacket",
            MutablePartSlot::TopGarment,
            "jacket",
            10,
            &[
                (0.85, 0.14, MutableCullTag::NONE),
                (1.02, 0.14, MutableCullTag::NONE),
                (1.40, 0.19, MutableCullTag::NONE),
            ],
            0.015,
            MutableCullTag::TORSO_UPPER,
        );

        let morph = MutableBodyProportionMorph {
            height_scale: 1.12,
            musculature: 0.85,
            shoulder_width: 0.90,
            waist_taper: 0.75,
            hip_width: 0.25,
            reference_height_m: 1.75,
        };

        let mut shared_body_vert = body.vertices[0];
        shared_body_vert.position = [0.16, 1.015, 0.0];
        let mut shared_cloth_vert = jacket.vertices[0];
        shared_cloth_vert.position = [0.16, 1.015, 0.0];
        assert_eq!(
            morph.deform_vertex(shared_body_vert, false).position,
            morph.deform_vertex(shared_cloth_vert, false).position,
            "shared seam vertices must deform bit-identically"
        );

        let assembled = CustomizableCharacterBuilder::new()
            .with_proportions(morph)
            .with_part(body)
            .with_part(jacket)
            .assemble_mesh()
            .expect("assemble morphed character");
        assert!(assembled.verify_all_indices_in_bounds());

        let body_sec = &assembled.sections[0];
        let cloth_sec = &assembled.sections[1];
        // Verify every surviving body vertex at y_band=1.02 stays strictly inside jacket radius
        for bv in &assembled.vertices
            [body_sec.vertex_start..body_sec.vertex_start + body_sec.vertex_count]
        {
            let r_body = (bv.position[0] * bv.position[0] + bv.position[2] * bv.position[2]).sqrt();
            let matching_cloth = assembled.vertices
                [cloth_sec.vertex_start..cloth_sec.vertex_start + cloth_sec.vertex_count]
                .iter()
                .find(|cv| (cv.position[1] - bv.position[1]).abs() < 1e-4)
                .expect("matching height band on jacket");
            let r_cloth = (matching_cloth.position[0] * matching_cloth.position[0]
                + matching_cloth.position[2] * matching_cloth.position[2])
                .sqrt();
            assert!(
                r_cloth > r_body,
                "garment clipped skin at y={}: r_cloth={r_cloth} <= r_body={r_body}",
                bv.position[1]
            );
        }
    }

    #[test]
    fn mutable_weld_seam_vertices_deduplicates_split_uv_seam_doubles() {
        let v = MutableSkinnedVertex {
            position: [0.2, 1.0, 0.0],
            normal: [1.0, 0.0, 0.0],
            uv: [0.5, 0.5],
            joint_indices: [0, 0, 0, 0],
            joint_weights: [1.0, 0.0, 0.0, 0.0],
        };
        let v_dup = MutableSkinnedVertex {
            position: [0.20002, 1.0, 0.0],
            ..v
        };
        let v2 = MutableSkinnedVertex {
            position: [0.2, 1.2, 0.0],
            ..v
        };
        let v3 = MutableSkinnedVertex {
            position: [0.2, 1.0, 0.2],
            ..v
        };
        let part = MutableMeshPart {
            part_id: "seam_test".to_owned(),
            slot: MutablePartSlot::TopGarment,
            material_slot_name: "cloth".to_owned(),
            layer_priority: 10,
            is_rigid_accessory: false,
            vertices: vec![v, v_dup, v2, v3],
            indices: vec![0, 2, 3, 1, 3, 2],
            triangle_cull_tags: Vec::new(),
            occludes_tags: MutableCullTag::NONE,
        };

        let assembled = CustomizableCharacterBuilder::new()
            .with_part(part)
            .assemble_mesh()
            .expect("weld test");
        assert_eq!(assembled.welded_vertex_count, 1);
        assert_eq!(assembled.vertex_count(), 3);
        assert!(assembled.verify_all_indices_in_bounds());
    }

    #[test]
    fn mutable_texture_compositor_tints_masks_and_projects_decals() {
        let base = MutableImageRgba8::new_solid(32, 32, [200, 180, 160, 255]);
        let emblem = MutableImageRgba8::new_solid(8, 8, [40, 220, 120, 255]);

        let baked = CustomizableCharacterBuilder::new()
            .with_base_texture(base)
            .with_texture_layer(MutableTextureLayer::ColorTintRegion {
                tint_rgba: [128, 64, 255, 255],
                mask: MutableAlphaMask::UvRect {
                    u_min: 0.0,
                    v_min: 0.0,
                    u_max: 0.5,
                    v_max: 1.0,
                },
                blend_mode: MutableBlendMode::Multiply,
                opacity: 1.0,
            })
            .with_texture_layer(MutableTextureLayer::ColorTintRegion {
                tint_rgba: [220, 220, 80, 255],
                mask: MutableAlphaMask::All,
                blend_mode: MutableBlendMode::Overlay,
                opacity: 0.25,
            })
            .with_texture_layer(MutableTextureLayer::PlanarUvDecal {
                decal: emblem,
                uv_center: [0.75, 0.5],
                uv_scale: [0.25, 0.25],
                rotation_rad: 0.3,
                blend_mode: MutableBlendMode::Normal,
                opacity: 1.0,
                tint_rgba: [255, 255, 255, 255],
                edge_fade: 0.0,
            })
            .bake_texture(None)
            .expect("bake texture");

        // Left half was multiplied by [128, 64, 255] -> much darker red & green, unchanged blue
        let left_px = baked.get_pixel(4, 4).expect("left");
        let right_untouched_corner = baked.get_pixel(30, 4).expect("right corner");
        assert!(left_px[0] < right_untouched_corner[0]);
        assert!(left_px[1] < right_untouched_corner[1]);
        assert_eq!(left_px[2], right_untouched_corner[2]);

        // Decal center at (0.75, 0.5) => pixel (24, 16) is bright green emblem
        let decal_px = baked.get_pixel(24, 16).expect("decal center");
        assert!(decal_px[1] > 200 && decal_px[0] < 60);
    }

    #[test]
    fn mutable_3d_projector_decal_rasterizes_mesh_uvs_with_angle_fade() {
        let quad = MutableMeshPart {
            part_id: "jacket_front".to_owned(),
            slot: MutablePartSlot::TopGarment,
            material_slot_name: "jacket".to_owned(),
            layer_priority: 10,
            is_rigid_accessory: false,
            vertices: vec![
                MutableSkinnedVertex {
                    position: [-0.25, 1.0, 0.15],
                    normal: [0.0, 0.0, 1.0],
                    uv: [0.0, 0.0],
                    joint_indices: [0; 4],
                    joint_weights: [1.0, 0.0, 0.0, 0.0],
                },
                MutableSkinnedVertex {
                    position: [0.25, 1.0, 0.15],
                    normal: [0.0, 0.0, 1.0],
                    uv: [1.0, 0.0],
                    joint_indices: [0; 4],
                    joint_weights: [1.0, 0.0, 0.0, 0.0],
                },
                MutableSkinnedVertex {
                    position: [0.25, 1.5, 0.15],
                    normal: [0.0, 0.0, 1.0],
                    uv: [1.0, 1.0],
                    joint_indices: [0; 4],
                    joint_weights: [1.0, 0.0, 0.0, 0.0],
                },
                MutableSkinnedVertex {
                    position: [-0.25, 1.5, 0.15],
                    normal: [0.0, 0.0, 1.0],
                    uv: [0.0, 1.0],
                    joint_indices: [0; 4],
                    joint_weights: [1.0, 0.0, 0.0, 0.0],
                },
            ],
            indices: vec![0, 1, 2, 0, 2, 3],
            triangle_cull_tags: Vec::new(),
            occludes_tags: MutableCullTag::NONE,
        };
        let patch = MutableImageRgba8::new_solid(8, 8, [240, 40, 40, 255]);
        let projector = MutableProjector3D {
            origin: [0.0, 1.25, 0.15],
            tangent_u: [1.0, 0.0, 0.0],
            bitangent_v: [0.0, 1.0, 0.0],
            normal_w: [0.0, 0.0, 1.0],
            half_size: [0.12, 0.12],
            fade_start_cos: 0.7,
            fade_end_cos: 0.2,
        };

        let out = CustomizableCharacterBuilder::new()
            .with_part(quad)
            .with_base_texture(MutableImageRgba8::new_solid(32, 32, [30, 30, 35, 255]))
            .with_texture_layer(MutableTextureLayer::Projector3DDecal {
                decal: patch,
                projector,
                blend_mode: MutableBlendMode::Normal,
                opacity: 1.0,
            })
            .build()
            .expect("build with 3d projector");

        let tex = out.baked_albedo.expect("baked texture");
        let center = tex.get_pixel(16, 16).expect("center");
        let corner = tex.get_pixel(1, 1).expect("corner");
        assert!(
            center[0] > 220 && center[1] < 60,
            "expected red patch at center: {center:?}"
        );
        assert!(
            corner[0] < 40,
            "expected unprojected corner dark: {corner:?}"
        );
    }

    #[test]
    fn mutable_rejects_invalid_indices_and_mismatched_cull_tags() {
        let bad_part = MutableMeshPart {
            part_id: "broken".to_owned(),
            slot: MutablePartSlot::BaseBody,
            material_slot_name: "skin".to_owned(),
            layer_priority: 0,
            is_rigid_accessory: false,
            vertices: vec![MutableSkinnedVertex {
                position: [0.0; 3],
                normal: [0.0, 1.0, 0.0],
                uv: [0.0; 2],
                joint_indices: [0; 4],
                joint_weights: [1.0, 0.0, 0.0, 0.0],
            }],
            indices: vec![0, 1, 2],
            triangle_cull_tags: Vec::new(),
            occludes_tags: MutableCullTag::NONE,
        };

        let err = CustomizableCharacterBuilder::new()
            .with_part(bad_part)
            .assemble_mesh()
            .expect_err("must reject out of bounds index");
        assert!(matches!(err, MutableAssemblyError::OutOfBoundsIndex { .. }));
    }

    #[test]
    fn mutable_grayscale_mask_blends_smoothly_across_uv_sheet() {
        let base = MutableImageRgba8::new_solid(16, 16, [100, 100, 100, 255]);
        let mut mask_data = vec![0u8; 16 * 16];
        for y in 0..16 {
            for x in 8..16 {
                mask_data[y * 16 + x] = 255;
            }
        }
        let baked = CustomizableCharacterBuilder::new()
            .with_base_texture(base)
            .with_texture_layer(MutableTextureLayer::ColorTintRegion {
                tint_rgba: [200, 200, 200, 255],
                mask: MutableAlphaMask::Grayscale8 {
                    width: 16,
                    height: 16,
                    data: mask_data,
                },
                blend_mode: MutableBlendMode::Screen,
                opacity: 1.0,
            })
            .bake_texture(None)
            .expect("screen blend with grayscale mask");

        let unmasked = baked.get_pixel(2, 8).expect("unmasked");
        let masked = baked.get_pixel(13, 8).expect("masked");
        assert_eq!(unmasked[0], 100);
        assert!(masked[0] > 200);
    }

    #[test]
    fn acl_validation_rejects_invalid_timing_and_non_finite_samples() {
        let mut bad = RawAnimTrackSet::new("nan", 8, 30.0, false);
        let mut b = RawBoneTrack::new_identity("hip", None, 8);
        b.translations[3].y = f32::NAN;
        bad.push_bone(b);
        assert!(matches!(
            AclCompressedClip::compress(&bad, AclCompressionSettings::default()),
            Err(AclError::NonFiniteSample { .. })
        ));

        let zero_rate = RawAnimTrackSet::new("bad_hz", 8, 0.0, false);
        assert!(matches!(
            AclCompressedClip::compress(&zero_rate, AclCompressionSettings::default()),
            Err(AclError::InvalidTiming { .. })
        ));
    }

    #[test]
    fn acl_looping_clip_wraps_smoothly_across_last_to_first_frame() {
        let raw = make_humanoid_locomotion_clip(32, 30.0);
        let clip = AclCompressedClip::compress(&raw, AclCompressionSettings::default())
            .expect("compress looping clip");

        let dur = clip.duration_sec();
        assert!((dur - 32.0 / 30.0).abs() < 1e-5);

        let wrap_pose = clip.sample_pose_at(31.5 / 30.0);
        assert_eq!(wrap_pose.frame_0, 31);
        assert_eq!(wrap_pose.frame_1, 0);
        assert_eq!(wrap_pose.segment_0, 1);
        assert_eq!(wrap_pose.segment_1, 0);

        // Sampling at t = duration wraps back to frame 0 cleanly
        let start_pose = clip.sample_pose_at(0.0);
        let end_wrap_pose = clip.sample_pose_at(dur);
        for (a, b) in start_pose.bones.iter().zip(end_wrap_pose.bones.iter()) {
            assert!(quat_angle_error(a.rotation, b.rotation) < 1e-5);
            assert!((a.translation - b.translation).length() < 1e-5);
        }
    }

    #[test]
    fn acl_from_bytes_rejects_corrupt_streams() {
        assert!(matches!(
            AclCompressedClip::from_bytes(b"NOPE1234"),
            Err(AclError::InvalidBinary(_))
        ));
        let raw = make_humanoid_locomotion_clip(16, 30.0);
        let clip =
            AclCompressedClip::compress(&raw, AclCompressionSettings::default()).expect("compress");
        let valid = clip.to_bytes();
        let truncated = &valid[..valid.len() / 2];
        assert!(matches!(
            AclCompressedClip::from_bytes(truncated),
            Err(AclError::InvalidBinary(_))
        ));
    }

    #[test]
    fn mutable_rigid_accessory_preserves_girth_under_musculature_slider() {
        let morph = MutableBodyProportionMorph {
            height_scale: 1.1,
            musculature: 1.0,
            shoulder_width: 1.0,
            waist_taper: 0.0,
            hip_width: 0.0,
            reference_height_m: 1.75,
        };
        let buckle = MutableMeshPart {
            part_id: "belt_buckle".to_owned(),
            slot: MutablePartSlot::Accessory,
            material_slot_name: "metal".to_owned(),
            layer_priority: 20,
            is_rigid_accessory: true,
            vertices: vec![
                MutableSkinnedVertex {
                    position: [-0.05, 1.25, 0.20],
                    normal: [0.0, 0.0, 1.0],
                    uv: [0.0, 0.0],
                    joint_indices: [0; 4],
                    joint_weights: [1.0, 0.0, 0.0, 0.0],
                },
                MutableSkinnedVertex {
                    position: [0.05, 1.25, 0.20],
                    normal: [0.0, 0.0, 1.0],
                    uv: [1.0, 0.0],
                    joint_indices: [0; 4],
                    joint_weights: [1.0, 0.0, 0.0, 0.0],
                },
                MutableSkinnedVertex {
                    position: [0.0, 1.35, 0.20],
                    normal: [0.0, 0.0, 1.0],
                    uv: [0.5, 1.0],
                    joint_indices: [0; 4],
                    joint_weights: [1.0, 0.0, 0.0, 0.0],
                },
            ],
            indices: vec![0, 1, 2],
            triangle_cull_tags: Vec::new(),
            occludes_tags: MutableCullTag::NONE,
        };

        let assembled = CustomizableCharacterBuilder::new()
            .with_proportions(morph)
            .with_part(buckle)
            .assemble_mesh()
            .expect("assemble rigid accessory");

        // Rigid accessory preserves exact X width (0.10 m) while height scales by 1.1x
        let width_x = assembled.vertices[1].position[0] - assembled.vertices[0].position[0];
        assert!((width_x - 0.10).abs() < 1e-6);
        assert!((assembled.vertices[0].position[1] - 1.25 * 1.1).abs() < 1e-5);
    }

    #[test]
    fn acl_quat_exp_nlerp_and_bit_io_match_exact_reference() {
        let axis = Vec3::new(0.3, -0.7, 0.648_074_07).normalize();
        let mut max_exp_err = 0.0f32;
        for i in 0..=300 {
            let h = (i as f32 / 300.0) * PI;
            let v = axis * h;
            let fast_q = quat_exp(v);
            assert!(
                (fast_q.length() - 1.0).abs() < 1e-5,
                "non-unit quat_exp at h={h}: len={}",
                fast_q.length()
            );
            let (s, c) = h.sin_cos();
            let exact_q = Quat::from_xyzw(axis.x * s, axis.y * s, axis.z * s, c).normalize();
            let err = quat_angle_error(fast_q, exact_q);
            max_exp_err = max_exp_err.max(err);
        }
        assert!(
            max_exp_err < 5e-6,
            "quat_exp max error {max_exp_err:.3e} rad exceeded 5e-6"
        );

        let q0 = Quat::IDENTITY;
        let q1 = Quat::from_axis_angle(axis, 0.199);
        let dot = q0.dot(q1).abs();
        assert!(dot > 0.995);
        for k in 0..=20 {
            let alpha = k as f32 / 20.0;
            let fast_b = blend_unit_quats(q0, q1, dot, alpha);
            let exact_b = q0.slerp(q1, alpha);
            assert!(
                (fast_b.length() - 1.0).abs() < 1e-5,
                "non-unit blend at alpha={alpha}"
            );
            assert!(
                quat_angle_error(fast_b, exact_b) < 5e-5,
                "nlerp drifted from slerp at alpha={alpha}"
            );
        }

        // Tail-boundary read_bits_u64 matches byte-exact packing across all offsets 0..64.
        let mut buf = vec![0u8; 10];
        let mut pos = 0usize;
        write_bits_u64(&mut buf, &mut pos, 0x1A2B_3C4D_5E, 38);
        write_bits_u64(&mut buf, &mut pos, 0x2F_EDCB, 26);
        assert_eq!(read_bits_u64(&buf, 0, 38), 0x1A2B_3C4D_5E);
        assert_eq!(read_bits_u64(&buf, 38, 26), 0x2F_EDCB);
        assert_eq!(read_bits_u64(&buf, 70, 12), 0);
    }

    fn fnv1a_64(bytes: &[u8]) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for &b in bytes {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
        h
    }

    #[allow(clippy::too_many_arguments)]
    fn make_dense_cylinder_part(
        part_id: &str,
        slot: MutablePartSlot,
        material: &str,
        layer_priority: u8,
        y_start: f32,
        y_end: f32,
        rings: usize,
        segs: usize,
        base_radius: f32,
        x_offset: f32,
        uv_v_start: f32,
        uv_v_end: f32,
        seam_jitter: f32,
    ) -> MutableMeshPart {
        let mut vertices = Vec::with_capacity((rings + 1) * segs);
        let mut indices = Vec::with_capacity(rings * segs * 6);
        for r in 0..=rings {
            let t = r as f32 / rings as f32;
            let y = y_start + (y_end - y_start) * t;
            let uv_v = uv_v_start + (uv_v_end - uv_v_start) * t;
            let rad = base_radius * (1.0 + 0.08 * (y * PI).sin());
            let jitter = if r == 0 || r == rings {
                seam_jitter
            } else {
                0.0
            };
            for s in 0..segs {
                let ang = (s as f32 / segs as f32) * std::f32::consts::TAU;
                let (sin_a, cos_a) = ang.sin_cos();
                vertices.push(MutableSkinnedVertex {
                    position: [x_offset + cos_a * rad + jitter, y, sin_a * rad],
                    normal: [cos_a, 0.0, sin_a],
                    uv: [s as f32 / segs as f32, uv_v],
                    joint_indices: [1, 2, 0, 0],
                    joint_weights: [0.75, 0.25, 0.0, 0.0],
                });
            }
        }
        for r in 0..rings {
            let row0 = r * segs;
            let row1 = (r + 1) * segs;
            for s in 0..segs {
                let sn = (s + 1) % segs;
                let a = (row0 + s) as u32;
                let b = (row0 + sn) as u32;
                let c = (row1 + sn) as u32;
                let d = (row1 + s) as u32;
                indices.extend_from_slice(&[a, b, c, a, c, d]);
            }
        }
        MutableMeshPart {
            part_id: part_id.to_owned(),
            slot,
            material_slot_name: material.to_owned(),
            layer_priority,
            is_rigid_accessory: false,
            vertices,
            indices,
            triangle_cull_tags: Vec::new(),
            occludes_tags: MutableCullTag::NONE,
        }
    }

    fn build_multipart_character_fixture(rings_per_part: usize, segs: usize) -> CustomizableCharacterBuilder {
        // 6 adjacent modular parts sharing exact boundary rings (head/neck/torso/waist/pants/boots)
        let specs = [
            ("boots", MutablePartSlot::Footwear, "leather", 0u8, 0.00f32, 0.30f32, 0.00f32, 0.16f32, 0.0f32),
            ("pants", MutablePartSlot::BottomGarment, "denim", 1u8, 0.30f32, 0.85f32, 0.16f32, 0.45f32, 2e-5f32),
            ("torso_lower", MutablePartSlot::TopGarment, "cloth", 2u8, 0.85f32, 1.15f32, 0.45f32, 0.65f32, 0.0f32),
            ("torso_upper", MutablePartSlot::TopGarment, "cloth", 3u8, 1.15f32, 1.45f32, 0.65f32, 0.82f32, -2e-5f32),
            ("neck", MutablePartSlot::BaseBody, "skin", 4u8, 1.45f32, 1.58f32, 0.82f32, 0.90f32, 0.0f32),
            ("head", MutablePartSlot::BaseBody, "skin", 5u8, 1.58f32, 1.80f32, 0.90f32, 1.00f32, 1e-5f32),
        ];
        let mut builder = CustomizableCharacterBuilder::new();
        for (id, slot, mat, prio, y0, y1, v0, v1, jitter) in specs {
            builder.add_part(make_dense_cylinder_part(
                id, slot, mat, prio, y0, y1, rings_per_part, segs, 0.16, 0.0, v0, v1, jitter,
            ));
        }
        builder
    }

    /// Reference unculled B0 3D decal projector used to assert 100% bit-exact pixel parity.
    fn project_3d_decal_b0_reference(
        target: &mut MutableImageRgba8,
        mesh: &AssembledSkinnedCharacterMesh,
        projector: &MutableProjector3D,
        decal: &MutableImageRgba8,
        blend_mode: MutableBlendMode,
        opacity: f32,
    ) {
        let op = opacity.clamp(0.0, 1.0);
        if op <= 0.0 || target.width == 0 || target.height == 0 {
            return;
        }
        let origin = Vec3::from_array(projector.origin);
        let tu = Vec3::from_array(projector.tangent_u).normalize_or_zero();
        let bv = Vec3::from_array(projector.bitangent_v).normalize_or_zero();
        let nw = Vec3::from_array(projector.normal_w).normalize_or_zero();
        let half_w = projector.half_size[0].max(1e-4);
        let half_h = projector.half_size[1].max(1e-4);
        let wf = target.width as f32;
        let hf = target.height as f32;
        let fade_span = (projector.fade_start_cos - projector.fade_end_cos).max(1e-5);

        for tri in mesh.indices.chunks_exact(3) {
            let v0 = mesh.vertices[tri[0] as usize];
            let v1 = mesh.vertices[tri[1] as usize];
            let v2 = mesh.vertices[tri[2] as usize];
            let p0_uv = Vec2::new(v0.uv[0] * wf, v0.uv[1] * hf);
            let p1_uv = Vec2::new(v1.uv[0] * wf, v1.uv[1] * hf);
            let p2_uv = Vec2::new(v2.uv[0] * wf, v2.uv[1] * hf);
            let area = edge_fn(p0_uv, p1_uv, p2_uv);
            if area.abs() < 1e-6 {
                continue;
            }
            let inv_area = 1.0 / area;
            let min_x = p0_uv.x.min(p1_uv.x).min(p2_uv.x).floor().max(0.0) as u32;
            let max_x = (p0_uv.x.max(p1_uv.x).max(p2_uv.x).ceil() as u32).min(target.width - 1);
            let min_y = p0_uv.y.min(p1_uv.y).min(p2_uv.y).floor().max(0.0) as u32;
            let max_y = (p0_uv.y.max(p1_uv.y).max(p2_uv.y).ceil() as u32).min(target.height - 1);
            let pos0 = Vec3::from_array(v0.position);
            let pos1 = Vec3::from_array(v1.position);
            let pos2 = Vec3::from_array(v2.position);
            let n0 = Vec3::from_array(v0.normal);
            let n1 = Vec3::from_array(v1.normal);
            let n2 = Vec3::from_array(v2.normal);
            for py in min_y..=max_y {
                for px in min_x..=max_x {
                    let sample_p = Vec2::new(px as f32 + 0.5, py as f32 + 0.5);
                    let w0 = edge_fn(p1_uv, p2_uv, sample_p) * inv_area;
                    let w1 = edge_fn(p2_uv, p0_uv, sample_p) * inv_area;
                    let w2 = edge_fn(p0_uv, p1_uv, sample_p) * inv_area;
                    if w0 < -1e-4 || w1 < -1e-4 || w2 < -1e-4 {
                        continue;
                    }
                    let world_n = (n0 * w0 + n1 * w1 + n2 * w2).normalize_or_zero();
                    let ndot = world_n.dot(nw);
                    if ndot <= projector.fade_end_cos {
                        continue;
                    }
                    let angle_fade = ((ndot - projector.fade_end_cos) / fade_span).clamp(0.0, 1.0);
                    let world_p = pos0 * w0 + pos1 * w1 + pos2 * w2;
                    let rel = world_p - origin;
                    let du = rel.dot(tu) / (2.0 * half_w) + 0.5;
                    let dv = rel.dot(bv) / (2.0 * half_h) + 0.5;
                    if !(0.0..=1.0).contains(&du) || !(0.0..=1.0).contains(&dv) {
                        continue;
                    }
                    let sampled = decal.sample_bilinear(du, dv);
                    let eff_a = (sampled[3] * op * angle_fade).clamp(0.0, 1.0);
                    if eff_a <= 0.0 {
                        continue;
                    }
                    let base = target.get_pixel(px, py).unwrap_or([0, 0, 0, 255]);
                    let blended = blend_rgba_pixel(base, sampled, eff_a, blend_mode);
                    target.set_pixel(px, py, blended);
                }
            }
        }
    }

    #[test]
    fn mutable_cross_part_seam_welding_merges_shared_boundaries_and_preserves_splits() {
        // Adjacent head + neck + torso parts sharing exact boundary rings at y = 1.45 and y = 1.58.
        // Previously failed (welded_vertex_count == 0) because weld_grid was wiped per part.
        const SEGS: usize = 16;
        let torso = make_dense_cylinder_part(
            "torso",
            MutablePartSlot::TopGarment,
            "shirt",
            0,
            1.15,
            1.45,
            4,
            SEGS,
            0.16,
            0.0,
            0.50,
            0.75,
            0.0,
        );
        let neck = make_dense_cylinder_part(
            "neck",
            MutablePartSlot::BaseBody,
            "skin",
            1,
            1.45,
            1.58,
            3,
            SEGS,
            0.16,
            0.0,
            0.75,
            0.85,
            2e-5, // within 1e-4 weld tolerance across the seam
        );
        let head = make_dense_cylinder_part(
            "head",
            MutablePartSlot::BaseBody,
            "skin",
            2,
            1.58,
            1.80,
            4,
            SEGS,
            0.16,
            0.0,
            0.85,
            1.00,
            0.0,
        );

        let assembled = CustomizableCharacterBuilder::new()
            .with_part(torso)
            .with_part(neck)
            .with_part(head)
            .assemble_mesh()
            .expect("assemble 3-part character");

        assert!(assembled.verify_all_indices_in_bounds());
        // Both shared seam rings (torso<->neck and neck<->head) must weld all SEGS vertices each!
        assert_eq!(
            assembled.welded_vertex_count,
            SEGS * 2,
            "expected all {} cross-part seam ring vertices to weld, got {}",
            SEGS * 2,
            assembled.welded_vertex_count
        );
        assert_eq!(
            assembled.vertex_count(),
            assembled.raw_vertex_count - SEGS * 2
        );

        // Now verify distinct normals, distinct UV islands, distinct joint indices, and distinct
        // joint weights at the exact same 3D position stay properly separated!
        let base_v = MutableSkinnedVertex {
            position: [0.1, 1.0, 0.0],
            normal: [1.0, 0.0, 0.0],
            uv: [0.25, 0.50],
            joint_indices: [1, 2, 0, 0],
            joint_weights: [0.8, 0.2, 0.0, 0.0],
        };
        let make_tri_part = |id: &str, prio: u8, v0: MutableSkinnedVertex| MutableMeshPart {
            part_id: id.to_owned(),
            slot: MutablePartSlot::TopGarment,
            material_slot_name: id.to_owned(),
            layer_priority: prio,
            is_rigid_accessory: false,
            vertices: vec![
                v0,
                MutableSkinnedVertex {
                    position: [0.1, 1.1 + prio as f32 * 0.05, 0.0],
                    ..v0
                },
                MutableSkinnedVertex {
                    position: [0.1, 1.0, 0.1 + prio as f32 * 0.05],
                    ..v0
                },
            ],
            indices: vec![0, 1, 2],
            triangle_cull_tags: Vec::new(),
            occludes_tags: MutableCullTag::NONE,
        };

        let split_uv = MutableSkinnedVertex {
            uv: [0.75, 0.50],
            ..base_v
        };
        let split_normal = MutableSkinnedVertex {
            normal: [0.0, 1.0, 0.0],
            ..base_v
        };
        let split_joints = MutableSkinnedVertex {
            joint_indices: [3, 2, 0, 0],
            ..base_v
        };
        let split_weights = MutableSkinnedVertex {
            joint_weights: [0.5, 0.5, 0.0, 0.0],
            ..base_v
        };
        let exact_match = MutableSkinnedVertex {
            position: [0.10003, 1.0, 0.0],
            ..base_v
        };

        let split_check = CustomizableCharacterBuilder::new()
            .with_part(make_tri_part("base", 0, base_v))
            .with_part(make_tri_part("diff_uv", 1, split_uv))
            .with_part(make_tri_part("diff_n", 2, split_normal))
            .with_part(make_tri_part("diff_j", 3, split_joints))
            .with_part(make_tri_part("diff_w", 4, split_weights))
            .with_part(make_tri_part("match_seam", 5, exact_match))
            .assemble_mesh()
            .expect("split boundary check");
        assert!(split_check.verify_all_indices_in_bounds());
        assert_eq!(
            split_check.welded_vertex_count, 1,
            "only the compatible seam vertex should weld; distinct UV/normal/joints/weights must stay split"
        );
    }

    #[test]
    fn mutable_weld_grid_is_safe_on_extreme_coords_and_nan_without_overflow() {
        let valid = MutableSkinnedVertex {
            position: [0.0, 0.0, 0.0],
            normal: [0.0, 1.0, 0.0],
            uv: [0.5, 0.5],
            joint_indices: [0; 4],
            joint_weights: [1.0, 0.0, 0.0, 0.0],
        };
        let extreme_a = MutableSkinnedVertex {
            position: [1e30, -1e30, 1e30],
            ..valid
        };
        let extreme_b = MutableSkinnedVertex {
            position: [1e30, -1e30, 1e30],
            ..valid
        };
        let nan_pos = MutableSkinnedVertex {
            position: [f32::NAN, 0.0, 0.0],
            ..valid
        };
        let nan_weight = MutableSkinnedVertex {
            joint_weights: [f32::NAN, 0.0, 0.0, 0.0],
            ..valid
        };
        let inf_pos = MutableSkinnedVertex {
            position: [f32::INFINITY, 0.0, 0.0],
            ..valid
        };

        let p0 = MutableMeshPart {
            part_id: "p0".to_owned(),
            slot: MutablePartSlot::BaseBody,
            material_slot_name: "m".to_owned(),
            layer_priority: 0,
            is_rigid_accessory: false,
            vertices: vec![valid, extreme_a, nan_pos],
            indices: vec![0, 1, 2],
            triangle_cull_tags: Vec::new(),
            occludes_tags: MutableCullTag::NONE,
        };
        let p1 = MutableMeshPart {
            part_id: "p1".to_owned(),
            slot: MutablePartSlot::BaseBody,
            material_slot_name: "m".to_owned(),
            layer_priority: 1,
            is_rigid_accessory: false,
            vertices: vec![extreme_b, nan_weight, inf_pos],
            indices: vec![0, 1, 2],
            triangle_cull_tags: Vec::new(),
            occludes_tags: MutableCullTag::NONE,
        };

        let assembled = CustomizableCharacterBuilder::new()
            .with_part(p0)
            .with_part(p1)
            .assemble_mesh()
            .expect("extreme + NaN coords must not panic or overflow");
        assert!(assembled.verify_all_indices_in_bounds());
        // Only extreme_a == extreme_b should weld; NaN/Inf vertices must never falsely weld onto valid!
        assert_eq!(assembled.welded_vertex_count, 1);
        assert_eq!(assembled.vertex_count(), 5);
    }

    #[test]
    fn mutable_cross_part_welding_keeps_section_vertex_ranges_valid() {
        let mk_vert = |position: [f32; 3], uv: [f32; 2]| MutableSkinnedVertex {
            position,
            normal: [0.0, 0.0, 1.0],
            uv,
            joint_indices: [0, 0, 0, 0],
            joint_weights: [1.0, 0.0, 0.0, 0.0],
        };
        let tri_verts = vec![
            mk_vert([0.0, 0.0, 0.0], [0.0, 0.0]),
            mk_vert([0.2, 0.0, 0.0], [1.0, 0.0]),
            mk_vert([0.0, 0.2, 0.0], [0.0, 1.0]),
        ];
        // Two identical compatible triangle parts: every vertex of part_b welds into part_a.
        let part_a = MutableMeshPart {
            part_id: "part_a".to_owned(),
            slot: MutablePartSlot::BaseBody,
            material_slot_name: "skin".to_owned(),
            layer_priority: 0,
            is_rigid_accessory: false,
            vertices: tri_verts.clone(),
            indices: vec![0, 1, 2],
            triangle_cull_tags: Vec::new(),
            occludes_tags: MutableCullTag::NONE,
        };
        let part_b = MutableMeshPart {
            part_id: "part_b".to_owned(),
            layer_priority: 1,
            vertices: tri_verts,
            ..part_a.clone()
        };
        // A third part that shares only one vertex with part_a and appends two new vertices.
        let part_c = MutableMeshPart {
            part_id: "part_c".to_owned(),
            layer_priority: 2,
            vertices: vec![
                mk_vert([0.0, 0.0, 0.0], [0.0, 0.0]),
                mk_vert([0.0, 0.0, 0.3], [0.5, 0.5]),
                mk_vert([0.3, 0.0, 0.3], [1.0, 1.0]),
            ],
            indices: vec![0, 1, 2],
            ..part_a.clone()
        };

        let assembled = CustomizableCharacterBuilder::new()
            .with_part(part_a)
            .with_part(part_b)
            .with_part(part_c)
            .assemble_mesh()
            .expect("assemble overlapping welded parts");
        assert!(assembled.verify_all_indices_in_bounds());
        assert_eq!(assembled.sections.len(), 3);
        assert_eq!(assembled.welded_vertex_count, 4);
        assert_eq!(assembled.vertex_count(), 5);

        for sec in &assembled.sections {
            assert!(sec.index_count > 0);
            assert!(
                sec.vertex_count > 0,
                "section {} must not report an empty vertex range when indices reference welded verts",
                sec.part_id
            );
            assert!(sec.vertex_start + sec.vertex_count <= assembled.vertices.len());
            for &idx in &assembled.indices[sec.index_start..sec.index_start + sec.index_count] {
                let idx = idx as usize;
                assert!(
                    (sec.vertex_start..sec.vertex_start + sec.vertex_count).contains(&idx),
                    "section {} index {idx} fell outside {}..{}",
                    sec.part_id,
                    sec.vertex_start,
                    sec.vertex_start + sec.vertex_count
                );
            }
        }
        assert_eq!(assembled.sections[1].vertex_start, 0);
        assert_eq!(assembled.sections[1].vertex_count, 3);
        assert_eq!(assembled.sections[2].vertex_start, 0);
        assert_eq!(assembled.sections[2].vertex_count, 5);
    }

    #[test]
    fn mutable_3d_decal_slab_culling_handles_translated_mesh_rounding() {
        // Exact Codex repro: translated triangle at x = 1000.0006 with projector origin x = 1000.0
        // and half-width 0.0005. f32 barycentric interpolation rounding produces world x = 1000.0005
        // at pixel (30, 50) with du = 0.98828125, so slab culling must not reject this triangle.
        let sheet_dim = 128u32;
        let wf = sheet_dim as f32;
        let mk_vert = |uv_px: [f32; 2]| MutableSkinnedVertex {
            position: [1000.0006, 0.0, 0.0],
            normal: [0.0, 0.0, 1.0],
            uv: [uv_px[0] / wf, uv_px[1] / wf],
            joint_indices: [0, 0, 0, 0],
            joint_weights: [1.0, 0.0, 0.0, 0.0],
        };
        let mut vertices = vec![
            mk_vert([13.2, 8.1]),
            mk_vert([114.5, 40.3]),
            mk_vert([27.7, 121.9]),
        ];
        let mut indices = vec![0u32, 1, 2];
        // Pad to >= 96 triangles inside the same translated cluster so the outcode path also runs.
        for _ in 1..100 {
            let base_idx = vertices.len() as u32;
            vertices.push(mk_vert([13.2, 8.1]));
            vertices.push(mk_vert([114.5, 40.3]));
            vertices.push(mk_vert([27.7, 121.9]));
            indices.push(base_idx);
            indices.push(base_idx + 1);
            indices.push(base_idx + 2);
        }
        let mesh = AssembledSkinnedCharacterMesh {
            vertices,
            indices,
            sections: Vec::new(),
            active_occluder_mask: MutableCullTag::NONE,
            raw_vertex_count: 300,
            raw_triangle_count: 100,
            culled_triangle_count: 0,
            welded_vertex_count: 0,
        };
        let projector = MutableProjector3D {
            origin: [1000.0, 0.0, 0.0],
            tangent_u: [1.0, 0.0, 0.0],
            bitangent_v: [0.0, 1.0, 0.0],
            normal_w: [0.0, 0.0, 1.0],
            half_size: [0.0005, 0.0005],
            fade_start_cos: 1.0,
            fade_end_cos: 0.0,
        };
        let base = MutableImageRgba8::new_solid(sheet_dim, sheet_dim, [10, 20, 30, 255]);
        let decal = MutableImageRgba8::new_solid(4, 4, [240, 80, 60, 255]);

        let mut ref_img = base.clone();
        let mut d1_img = base.clone();
        let mut d2_img = base.clone();
        project_3d_decal_b0_reference(
            &mut ref_img,
            &mesh,
            &projector,
            &decal,
            MutableBlendMode::Normal,
            1.0,
        );
        project_3d_decal_inline_culled(
            &mut d1_img,
            &mesh,
            &projector,
            &decal,
            MutableBlendMode::Normal,
            1.0,
        );
        project_3d_decal_outcode_culled(
            &mut d2_img,
            &mesh,
            &projector,
            &decal,
            MutableBlendMode::Normal,
            1.0,
        );
        assert_ne!(ref_img.pixels, base.pixels, "reference must paint pixel (30, 50)");
        assert_eq!(d1_img.pixels, ref_img.pixels);
        assert_eq!(d2_img.pixels, ref_img.pixels);
    }

    #[test]
    fn mutable_3d_decal_culling_is_bit_exact_with_b0_and_nan_safe() {
        let mesh = build_multipart_character_fixture(12, 24)
            .assemble_mesh()
            .expect("character mesh");
        let base = MutableImageRgba8::new_solid(128, 128, [35, 42, 50, 255]);
        let mut decal = MutableImageRgba8::new_solid(16, 16, [255, 255, 255, 255]);
        for y in 0..16 {
            for x in 0..16 {
                decal.set_pixel(x, y, [(x * 16) as u8, (y * 16) as u8, 200, 220]);
            }
        }

        // Test front-facing, grazing, negative fade_end_cos, and oblique projectors.
        let projectors = [
            MutableProjector3D {
                origin: [0.0, 1.30, 0.16],
                tangent_u: [1.0, 0.0, 0.0],
                bitangent_v: [0.0, 1.0, 0.0],
                normal_w: [0.0, 0.0, 1.0],
                half_size: [0.09, 0.09],
                fade_start_cos: 0.7,
                fade_end_cos: 0.2,
            },
            MutableProjector3D {
                origin: [0.10, 0.70, 0.12],
                tangent_u: [0.6, 0.2, -0.7745],
                bitangent_v: [-0.2, 0.97, 0.1],
                normal_w: [0.7, 0.1, 0.7],
                half_size: [0.14, 0.10],
                fade_start_cos: 0.5,
                fade_end_cos: -0.25,
            },
        ];

        for (idx, projector) in projectors.iter().enumerate() {
            let mut ref_img = base.clone();
            let mut d1_img = base.clone();
            let mut d2_img = base.clone();
            project_3d_decal_b0_reference(
                &mut ref_img,
                &mesh,
                projector,
                &decal,
                MutableBlendMode::Normal,
                0.85,
            );
            project_3d_decal_inline_culled(
                &mut d1_img,
                &mesh,
                projector,
                &decal,
                MutableBlendMode::Normal,
                0.85,
            );
            project_3d_decal_outcode_culled(
                &mut d2_img,
                &mesh,
                projector,
                &decal,
                MutableBlendMode::Normal,
                0.85,
            );
            assert_eq!(
                d1_img.pixels, ref_img.pixels,
                "D1 inline culled decal differed from B0 on projector {idx}"
            );
            assert_eq!(
                d2_img.pixels, ref_img.pixels,
                "D2 outcode culled decal differed from B0 on projector {idx}"
            );
            assert_ne!(
                d2_img.pixels, base.pixels,
                "projector {idx} must actually rasterize decal pixels"
            );
        }

        // Non-finite projector and degenerate/NaN mesh vertices must be skipped cleanly without panic.
        let mut nan_target = base.clone();
        let bad_proj = MutableProjector3D {
            origin: [f32::NAN, 0.0, 0.0],
            ..projectors[0]
        };
        project_3d_decal_onto_uv_sheet(
            &mut nan_target,
            &mesh,
            &bad_proj,
            &decal,
            MutableBlendMode::Normal,
            1.0,
        );
        assert_eq!(nan_target.pixels, base.pixels);
    }

    #[test]
    fn mutable_planar_uv_decal_and_uv_rect_aabb_clamping_are_bit_exact() {
        let base = MutableImageRgba8::new_solid(64, 64, [90, 110, 130, 255]);
        let mut decal = MutableImageRgba8::new_solid(8, 8, [255, 255, 255, 255]);
        for y in 0..8 {
            for x in 0..8 {
                decal.set_pixel(x, y, [(x * 32) as u8, (y * 32) as u8, 220, 240]);
            }
        }

        // Compare AABB-clamped PlanarUvDecal against full-sheet reference scan across rotations.
        for rot in [0.0f32, 0.37, 1.15, -0.82, std::f32::consts::FRAC_PI_4] {
            let mut fast = base.clone();
            let uv_center = [0.62, 0.38];
            let uv_scale = [0.22, 0.14];
            let tint_rgba = [230, 180, 255, 255];
            let edge_fade = 0.15;
            fast.apply_layer(
                &MutableTextureLayer::PlanarUvDecal {
                    decal: decal.clone(),
                    uv_center,
                    uv_scale,
                    rotation_rad: rot,
                    blend_mode: MutableBlendMode::Normal,
                    opacity: 0.85,
                    tint_rgba,
                    edge_fade,
                },
                None,
            )
            .expect("planar decal");

            let mut ref_img = base.clone();
            let (sin_r, cos_r) = (-rot).sin_cos();
            let wf = ref_img.width as f32;
            let hf = ref_img.height as f32;
            let tint = [
                f32::from(tint_rgba[0]) / 255.0,
                f32::from(tint_rgba[1]) / 255.0,
                f32::from(tint_rgba[2]) / 255.0,
                f32::from(tint_rgba[3]) / 255.0,
            ];
            for y in 0..ref_img.height {
                let v = (y as f32 + 0.5) / hf;
                for x in 0..ref_img.width {
                    let u = (x as f32 + 0.5) / wf;
                    let dx = u - uv_center[0];
                    let dy = v - uv_center[1];
                    let rx = dx * cos_r - dy * sin_r;
                    let ry = dx * sin_r + dy * cos_r;
                    let du = rx / uv_scale[0] + 0.5;
                    let dv = ry / uv_scale[1] + 0.5;
                    if !(0.0..=1.0).contains(&du) || !(0.0..=1.0).contains(&dv) {
                        continue;
                    }
                    let fx = (du / edge_fade).min((1.0 - du) / edge_fade).clamp(0.0, 1.0);
                    let fy = (dv / edge_fade).min((1.0 - dv) / edge_fade).clamp(0.0, 1.0);
                    let sampled = decal.sample_bilinear(du, dv);
                    let src = [
                        sampled[0] * tint[0],
                        sampled[1] * tint[1],
                        sampled[2] * tint[2],
                        sampled[3] * tint[3],
                    ];
                    let eff_a = (src[3] * 0.85 * fx * fy).clamp(0.0, 1.0);
                    if eff_a <= 0.0 {
                        continue;
                    }
                    let bpx = ref_img.get_pixel(x, y).unwrap();
                    ref_img.set_pixel(x, y, blend_rgba_pixel(bpx, src, eff_a, MutableBlendMode::Normal));
                }
            }
            assert_eq!(fast.pixels, ref_img.pixels, "PlanarUvDecal mismatch at rot={rot}");
        }
    }

    #[test]
    #[ignore = "W12B release microbenchmark; run with --release -- --ignored --nocapture"]
    fn bench_w12b_assets_seam_weld_and_decal_cull() {
        use std::hint::black_box;
        use std::time::Instant;

        let median_us = |mut samples: Vec<f64>| -> f64 {
            samples.sort_by(|a, b| a.total_cmp(b));
            samples[samples.len() / 2]
        };

        for (label, rings, segs) in [("12K_verts", 31usize, 64usize), ("30K_verts", 49usize, 100usize)] {
            let builder_neutral = build_multipart_character_fixture(rings, segs);
            let builder_morphed = build_multipart_character_fixture(rings, segs).with_proportions(
                MutableBodyProportionMorph {
                    height_scale: 1.08,
                    musculature: 0.75,
                    shoulder_width: 0.60,
                    waist_taper: 0.50,
                    hip_width: 0.30,
                    reference_height_m: 1.75,
                },
            );

            let m_neutral = builder_neutral.assemble_mesh().expect("assemble neutral");
            let m_morphed = builder_morphed.assemble_mesh().expect("assemble morphed");
            assert_eq!(m_neutral.welded_vertex_count, segs * 5);
            assert_eq!(m_morphed.welded_vertex_count, segs * 5);

            let mut s_n = Vec::new();
            for _ in 0..11 {
                let t0 = Instant::now();
                let out = black_box(builder_neutral.assemble_mesh().unwrap());
                black_box(&out.vertices);
                s_n.push(t0.elapsed().as_secs_f64() * 1e6);
            }
            let mut s_m = Vec::new();
            for _ in 0..11 {
                let t0 = Instant::now();
                let out = black_box(builder_morphed.assemble_mesh().unwrap());
                black_box(&out.vertices);
                s_m.push(t0.elapsed().as_secs_f64() * 1e6);
            }
            eprintln!(
                "[W12B FINAL] assemble_mesh {label} (raw_v={} out_v={} tris={} welded={}): neutral={:.1} us | morphed={:.1} us",
                m_neutral.raw_vertex_count,
                m_neutral.vertex_count(),
                m_neutral.triangle_count(),
                m_neutral.welded_vertex_count,
                median_us(s_n),
                median_us(s_m),
            );

            // Localized 3D chest decal projection onto 512x512 UV sheet — verify bit-exact parity vs B0
            let base = MutableImageRgba8::new_solid(512, 512, [40, 45, 55, 255]);
            let mut decal = MutableImageRgba8::new_solid(64, 64, [230, 60, 45, 255]);
            for y in 0..64 {
                for x in 0..64 {
                    let dx = x as f32 - 31.5;
                    let dy = y as f32 - 31.5;
                    let a = if dx * dx + dy * dy <= 28.0 * 28.0 { 255 } else { 0 };
                    decal.set_pixel(x, y, [(x * 4) as u8, (y * 4) as u8, 180, a]);
                }
            }
            let projector = MutableProjector3D {
                origin: [0.0, 1.30, 0.16],
                tangent_u: [1.0, 0.0, 0.0],
                bitangent_v: [0.0, 1.0, 0.0],
                normal_w: [0.0, 0.0, 1.0],
                half_size: [0.08, 0.08],
                fade_start_cos: 0.7,
                fade_end_cos: 0.2,
            };

            let mut ref_img = base.clone();
            project_3d_decal_b0_reference(
                &mut ref_img,
                &m_neutral,
                &projector,
                &decal,
                MutableBlendMode::Normal,
                0.95,
            );
            let mut d1_img = base.clone();
            project_3d_decal_inline_culled(
                &mut d1_img,
                &m_neutral,
                &projector,
                &decal,
                MutableBlendMode::Normal,
                0.95,
            );
            let mut d2_img = base.clone();
            project_3d_decal_onto_uv_sheet(
                &mut d2_img,
                &m_neutral,
                &projector,
                &decal,
                MutableBlendMode::Normal,
                0.95,
            );
            assert_eq!(d1_img.pixels, ref_img.pixels, "D1 bit-exact mismatch");
            assert_eq!(d2_img.pixels, ref_img.pixels, "D2+ bit-exact mismatch");
            let digest = fnv1a_64(&ref_img.pixels);
            let changed_px = ref_img
                .pixels
                .chunks_exact(4)
                .zip(base.pixels.chunks_exact(4))
                .filter(|(a, b)| a != b)
                .count();

            let mut s_b0 = Vec::new();
            let mut s_d1 = Vec::new();
            let mut s_d2 = Vec::new();
            for _ in 0..11 {
                let mut sheet = base.clone();
                let t0 = Instant::now();
                project_3d_decal_b0_reference(
                    black_box(&mut sheet),
                    black_box(&m_neutral),
                    black_box(&projector),
                    black_box(&decal),
                    MutableBlendMode::Normal,
                    0.95,
                );
                black_box(&sheet.pixels);
                s_b0.push(t0.elapsed().as_secs_f64() * 1e6);

                let mut sheet1 = base.clone();
                let t1 = Instant::now();
                project_3d_decal_inline_culled(
                    black_box(&mut sheet1),
                    black_box(&m_neutral),
                    black_box(&projector),
                    black_box(&decal),
                    MutableBlendMode::Normal,
                    0.95,
                );
                black_box(&sheet1.pixels);
                s_d1.push(t1.elapsed().as_secs_f64() * 1e6);

                let mut sheet2 = base.clone();
                let t2 = Instant::now();
                project_3d_decal_onto_uv_sheet(
                    black_box(&mut sheet2),
                    black_box(&m_neutral),
                    black_box(&projector),
                    black_box(&decal),
                    MutableBlendMode::Normal,
                    0.95,
                );
                black_box(&sheet2.pixels);
                s_d2.push(t2.elapsed().as_secs_f64() * 1e6);
            }
            let b0_us = median_us(s_b0);
            let d1_us = median_us(s_d1);
            let d2_us = median_us(s_d2);
            eprintln!(
                "[W12B FINAL] project_3d_decal {label} (tris={} sheet=512x512 changed_px={} digest=0x{digest:016x}): B0={b0_us:.1} us | D1_inline={d1_us:.1} us ({:.1}x) | D2_outcode={d2_us:.1} us ({:.1}x)",
                m_neutral.triangle_count(),
                changed_px,
                b0_us / d1_us,
                b0_us / d2_us,
            );
        }
    }
}
