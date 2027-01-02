// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Zero-allocation bridge wiring [`foreplay_motion::flow_engine::FpinstRuntime`]
//! into [`JointTrs`] local-pose buffers such as `hyper_actor::Rig::animate_on`.
//!
//! All validation and scratch allocation happen once at load time
//! ([`RigBoneMap::new`], [`RigBoneMap::from_joint_names`], [`InstinctSlot::new`]).
//! Steady-state stepping performs zero heap allocations, contains zero
//! `unwrap`/`expect`/`panic!`, and validates all 22 decoded quaternions before
//! mutating caller poses so any error falls back atomically to the clip blend.

#![forbid(unsafe_code)]

use bevy_math::{Mat3, Mat4, Quat, Vec3};
use core::fmt;
use foreplay_core::locomotion_crafter::JointTrs;
use foreplay_motion::flow_engine::{
    FPINST04_AUX_OUT, FPINST04_POSE_OUT, FpinstRuntime, FpinstRuntimeError, FpinstRuntimeState,
    KIN_BASE_DIM, PhaseContactAux, StyleVector, pack_kin18,
};
use foreplay_motion::instinct::JOINTS;
use std::path::PathBuf;

/// Canonical joint count predicted by `FPINST04..10` / `FPINST5H..AH` (`22 × 6D`).
pub const INSTINCT_JOINT_COUNT: usize = JOINTS.len();

/// Minimum squared norm accepted for ortho6d basis columns and decoded quaternions.
pub const ORTHO6D_MIN_NORM_SQ: f32 = 1e-8;

/// UE Mannequin (`SKM_Manny` / `SKM_Quinn`) bone names ordered 1-to-1 with
/// [`foreplay_motion::instinct::JOINTS`].
pub const UE_MANNEQUIN_JOINTS: [&str; INSTINCT_JOINT_COUNT] = [
    "spine_01",
    "spine_02",
    "spine_03",
    "neck_01",
    "neck_02",
    "head",
    "clavicle_l",
    "upperarm_l",
    "lowerarm_l",
    "hand_l",
    "clavicle_r",
    "upperarm_r",
    "lowerarm_r",
    "hand_r",
    "thigh_l",
    "calf_l",
    "foot_l",
    "ball_l",
    "thigh_r",
    "calf_r",
    "foot_r",
    "ball_r",
];

/// Indices within [`JOINTS`] matching [`foreplay_motion::instinct::TIPS`] order:
/// `[LeftHand, RightHand, LeftFoot, RightFoot, Head]`.
const TIP_SLOTS: [usize; 5] = [9, 13, 16, 20, 5];

/// Errors returned when validating a [`RigBoneMap`] or constructing an [`InstinctSlot`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RigBoneMapError {
    /// A required Instinct joint name was absent from the rig skeleton.
    MissingJoint {
        slot: usize,
        expected: &'static str,
    },
    /// Two Instinct slots resolved to the same rig bone index.
    DuplicateBoneIndex {
        bone_index: usize,
        first_slot: usize,
        second_slot: usize,
    },
    /// A bone index was outside `0..rig_joint_count`.
    OutOfBounds {
        slot: usize,
        bone_index: usize,
        rig_joint_count: usize,
    },
    /// The caller-supplied hips/pelvis bone index was outside `0..rig_joint_count`.
    HipsOutOfBounds {
        hips_index: usize,
        rig_joint_count: usize,
    },
}

impl fmt::Display for RigBoneMapError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingJoint { slot, expected } => {
                write!(f, "missing Instinct joint slot {slot} ({expected})")
            }
            Self::DuplicateBoneIndex {
                bone_index,
                first_slot,
                second_slot,
            } => write!(
                f,
                "duplicate bone index {bone_index} for Instinct slots {first_slot} and {second_slot}"
            ),
            Self::OutOfBounds {
                slot,
                bone_index,
                rig_joint_count,
            } => write!(
                f,
                "Instinct slot {slot} bone index {bone_index} out of bounds for rig with {rig_joint_count} joints"
            ),
            Self::HipsOutOfBounds {
                hips_index,
                rig_joint_count,
            } => write!(
                f,
                "hips bone index {hips_index} out of bounds for rig with {rig_joint_count} joints"
            ),
        }
    }
}

impl std::error::Error for RigBoneMapError {}

/// Validated 1-to-1 mapping from the 22 canonical Instinct joints
/// ([`foreplay_motion::instinct::JOINTS`]) to indices in a target rig skeleton.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RigBoneMap {
    indices: [usize; INSTINCT_JOINT_COUNT],
    max_index: usize,
}

impl RigBoneMap {
    /// Validate an explicit 22-entry bone index table against `rig_joint_count`.
    ///
    /// Rejects any out-of-bounds or duplicate rig bone index.
    pub fn new(
        indices: [usize; INSTINCT_JOINT_COUNT],
        rig_joint_count: usize,
    ) -> Result<Self, RigBoneMapError> {
        let mut max_index = 0usize;
        for (slot, &bone_index) in indices.iter().enumerate() {
            if bone_index >= rig_joint_count {
                return Err(RigBoneMapError::OutOfBounds {
                    slot,
                    bone_index,
                    rig_joint_count,
                });
            }
            for (prev_slot, &prev_index) in indices[..slot].iter().enumerate() {
                if prev_index == bone_index {
                    return Err(RigBoneMapError::DuplicateBoneIndex {
                        bone_index,
                        first_slot: prev_slot,
                        second_slot: slot,
                    });
                }
            }
            if bone_index > max_index {
                max_index = bone_index;
            }
        }
        Ok(Self { indices, max_index })
    }

    /// Resolve a [`RigBoneMap`] from skeleton joint names, accepting either
    /// canonical Instinct names ([`JOINTS`]) or UE Mannequin names
    /// ([`UE_MANNEQUIN_JOINTS`]) case-insensitively.
    pub fn from_joint_names<S: AsRef<str>>(names: &[S]) -> Result<Self, RigBoneMapError> {
        let mut indices = [0usize; INSTINCT_JOINT_COUNT];
        for slot in 0..INSTINCT_JOINT_COUNT {
            let canonical = JOINTS[slot];
            let mannequin = UE_MANNEQUIN_JOINTS[slot];
            let found = names
                .iter()
                .position(|name| {
                    let s = name.as_ref();
                    s.eq_ignore_ascii_case(canonical) || s.eq_ignore_ascii_case(mannequin)
                })
                .ok_or(RigBoneMapError::MissingJoint {
                    slot,
                    expected: canonical,
                })?;
            indices[slot] = found;
        }
        Self::new(indices, names.len())
    }

    /// Borrow the validated 22-entry mapping indexed by [`JOINTS`] slot.
    #[inline]
    #[must_use]
    pub const fn indices(&self) -> &[usize; INSTINCT_JOINT_COUNT] {
        &self.indices
    }

    /// Look up the rig bone index for an Instinct slot (`0..22`).
    #[inline]
    #[must_use]
    pub fn index_of(&self, slot: usize) -> Option<usize> {
        self.indices.get(slot).copied()
    }

    /// Highest rig bone index referenced by this map.
    #[inline]
    #[must_use]
    pub const fn max_index(&self) -> usize {
        self.max_index
    }

    /// Rig bone indices for the 5 kinematic tips in [`foreplay_motion::instinct::TIPS`]
    /// order (`[LeftHand, RightHand, LeftFoot, RightFoot, Head]`).
    #[inline]
    #[must_use]
    pub const fn tip_indices(&self) -> [usize; 5] {
        [
            self.indices[TIP_SLOTS[0]],
            self.indices[TIP_SLOTS[1]],
            self.indices[TIP_SLOTS[2]],
            self.indices[TIP_SLOTS[3]],
            self.indices[TIP_SLOTS[4]],
        ]
    }
}

/// Decode a 6D ortho6d rotation `[a.x, a.y, a.z, b.x, b.y, b.z]` into a
/// finite, unit-length [`Quat`], matching `foreplay_motion::instinct::turn` on
/// well-conditioned inputs.
///
/// Returns `None` on short slices, non-finite values, zero/degenerate columns,
/// collinear columns, or non-finite/non-normalizable quaternion outputs.
#[inline]
#[must_use]
pub fn decode_ortho6d(v: &[f32]) -> Option<Quat> {
    if v.len() < 6 || !v[..6].iter().all(|x| x.is_finite()) {
        return None;
    }
    let a_raw = Vec3::new(v[0], v[1], v[2]);
    let b_raw = Vec3::new(v[3], v[4], v[5]);
    let a_sq = a_raw.length_squared();
    let b_sq = b_raw.length_squared();
    if !a_sq.is_finite()
        || !b_sq.is_finite()
        || a_sq <= ORTHO6D_MIN_NORM_SQ
        || b_sq <= ORTHO6D_MIN_NORM_SQ
    {
        return None;
    }
    let a = a_raw * a_sq.sqrt().recip();
    let b = b_raw * b_sq.sqrt().recip();
    let c_raw = a.cross(b);
    let c_sq = c_raw.length_squared();
    if !c_sq.is_finite() || c_sq <= ORTHO6D_MIN_NORM_SQ {
        return None;
    }
    let c = c_raw * c_sq.sqrt().recip();
    let col_y = c.cross(a);
    let mat = Mat3::from_cols(a, col_y, c);
    if !mat.is_finite() {
        return None;
    }
    let q = Quat::from_mat3(&mat);
    let q_sq = q.length_squared();
    if !q.is_finite() || !q_sq.is_finite() || q_sq <= ORTHO6D_MIN_NORM_SQ {
        return None;
    }
    let q = q * q_sq.sqrt().recip();
    q.is_normalized().then_some(q)
}

/// Pre-allocated neural pose driver slot holding an [`FpinstRuntime`], its
/// mutable recurrent/feature state, validated [`RigBoneMap`], and fixed scratch
/// buffers for zero steady-state heap allocations.
#[derive(Debug)]
pub struct InstinctSlot {
    runtime: FpinstRuntime,
    state: FpinstRuntimeState,
    bone_map: RigBoneMap,
    hips_index: usize,
    leg_len: f32,
    style: StyleVector,
    blend_weight: f32,
    pose_out: [f32; FPINST04_POSE_OUT],
    aux_out: [f32; FPINST04_AUX_OUT],
    kin18: [f32; KIN_BASE_DIM],
    fk_world: Vec<Mat4>,
    last_aux: Option<PhaseContactAux>,
}

impl InstinctSlot {
    /// Create a new [`InstinctSlot`] with all state and FK scratch pre-allocated once.
    pub fn new(
        runtime: FpinstRuntime,
        bone_map: RigBoneMap,
        hips_index: usize,
        rig_joint_count: usize,
        leg_len: f32,
        style: StyleVector,
    ) -> Result<Self, RigBoneMapError> {
        if bone_map.max_index() >= rig_joint_count {
            let (slot, bone_index) = bone_map
                .indices()
                .iter()
                .enumerate()
                .find(|(_, idx)| **idx >= rig_joint_count)
                .map_or((0, bone_map.max_index()), |(s, &i)| (s, i));
            return Err(RigBoneMapError::OutOfBounds {
                slot,
                bone_index,
                rig_joint_count,
            });
        }
        if hips_index >= rig_joint_count {
            return Err(RigBoneMapError::HipsOutOfBounds {
                hips_index,
                rig_joint_count,
            });
        }
        let state = runtime.new_state();
        Ok(Self {
            runtime,
            state,
            bone_map,
            hips_index,
            leg_len,
            style,
            blend_weight: 1.0,
            pose_out: [0.0; FPINST04_POSE_OUT],
            aux_out: [0.0; FPINST04_AUX_OUT],
            kin18: [0.0; KIN_BASE_DIM],
            fk_world: vec![Mat4::IDENTITY; rig_joint_count],
            last_aux: None,
        })
    }

    /// Borrow the validated [`RigBoneMap`].
    #[inline]
    #[must_use]
    pub const fn bone_map(&self) -> &RigBoneMap {
        &self.bone_map
    }

    /// Borrow the underlying [`FpinstRuntime`].
    #[inline]
    #[must_use]
    pub const fn runtime(&self) -> &FpinstRuntime {
        &self.runtime
    }

    /// Latest valid [`PhaseContactAux`] emitted by [`Self::step_into_pose`].
    #[inline]
    #[must_use]
    pub const fn last_aux(&self) -> Option<PhaseContactAux> {
        self.last_aux
    }

    /// Configured blend weight in `[0.0, 1.0]`.
    #[inline]
    #[must_use]
    pub const fn blend_weight(&self) -> f32 {
        self.blend_weight
    }

    /// Configured [`StyleVector`].
    #[inline]
    #[must_use]
    pub const fn style(&self) -> StyleVector {
        self.style
    }

    /// Configured leg length (meters).
    #[inline]
    #[must_use]
    pub const fn leg_len(&self) -> f32 {
        self.leg_len
    }

    /// Validated hips/pelvis bone index on the currently bound skeleton.
    #[inline]
    #[must_use]
    pub const fn hips_index(&self) -> usize {
        self.hips_index
    }

    /// Rebind this slot to a different skeleton in place without cloning or
    /// re-reading the runtime weights.
    ///
    /// Validates `joint_names` before mutating `self`, preserving
    /// `blend_weight`, `style`, and `leg_len`, and resets causal state and FK
    /// scratch buffers for the new body.
    pub fn rebind_for_skeleton<S: AsRef<str>>(&mut self, joint_names: &[S]) -> Result<(), String> {
        let bone_map = RigBoneMap::from_joint_names(joint_names)
            .map_err(|e| format!("failed to map Instinct joints onto actor skeleton: {e}"))?;
        let hips_index = find_hips_index(joint_names)?;
        self.bone_map = bone_map;
        self.hips_index = hips_index;
        if self.fk_world.len() != joint_names.len() {
            self.fk_world.resize(joint_names.len(), Mat4::IDENTITY);
        } else {
            self.fk_world.fill(Mat4::IDENTITY);
        }
        self.reset();
        Ok(())
    }

    /// Set the blend weight in `[0.0, 1.0]` applied over the baseline pose.
    #[inline]
    pub fn set_blend_weight(&mut self, weight: f32) {
        self.blend_weight = if weight.is_finite() {
            weight.clamp(0.0, 1.0)
        } else {
            0.0
        };
    }

    /// Update the active [`StyleVector`] without allocating.
    #[inline]
    pub fn set_style(&mut self, style: StyleVector) {
        self.style = style;
    }

    /// Reset causal feature history, recurrent state, and scratch outputs.
    #[inline]
    pub fn reset(&mut self) {
        self.state.reset();
        self.pose_out.fill(0.0);
        self.aux_out.fill(0.0);
        self.kin18.fill(0.0);
        self.last_aux = None;
    }

    /// Step [`FpinstRuntime::step_causal`] with explicit `kin18` and `hips_pos`,
    /// decoding all 22 ortho6d rotations atomically into `out_pose`.
    ///
    /// Performs zero heap allocations. On any runtime, buffer, or degenerate
    /// ortho6d error, `out_pose` is left untouched.
    pub fn step_into_pose(
        &mut self,
        kin18: &[f32; KIN_BASE_DIM],
        hips_pos: [f32; 3],
        dt: f32,
        out_pose: &mut [JointTrs],
    ) -> Result<PhaseContactAux, FpinstRuntimeError> {
        let required = self.bone_map.max_index().saturating_add(1);
        if out_pose.len() < required {
            return Err(FpinstRuntimeError::OutputTooShort {
                buffer: "out_pose",
                required,
                actual: out_pose.len(),
            });
        }
        self.kin18.copy_from_slice(kin18);
        self.runtime.step_causal(
            &mut self.state,
            &self.kin18,
            hips_pos,
            self.leg_len,
            &self.style,
            dt,
            &mut self.pose_out,
            &mut self.aux_out,
        )?;
        let mut decoded = [Quat::IDENTITY; INSTINCT_JOINT_COUNT];
        for (slot, dst) in decoded.iter_mut().enumerate() {
            let base = slot * 6;
            *dst = decode_ortho6d(&self.pose_out[base..base + 6])
                .ok_or(FpinstRuntimeError::NonFiniteOutput)?;
        }
        let w = if self.blend_weight.is_finite() {
            self.blend_weight.clamp(0.0, 1.0)
        } else {
            0.0
        };
        if w > 0.0 {
            for (slot, &bone_index) in self.bone_map.indices().iter().enumerate() {
                let target = decoded[slot];
                if w >= 1.0 {
                    out_pose[bone_index].rotation = target;
                } else {
                    let cur = out_pose[bone_index].rotation;
                    let base_q = if cur.is_finite() && cur.length_squared() > ORTHO6D_MIN_NORM_SQ {
                        cur.normalize()
                    } else {
                        target
                    };
                    let blended = base_q.slerp(target, w);
                    if blended.is_finite() && blended.length_squared() > ORTHO6D_MIN_NORM_SQ {
                        out_pose[bone_index].rotation = blended.normalize();
                    }
                }
            }
        }
        let aux = PhaseContactAux {
            sin_phase: self.aux_out[0],
            cos_phase: self.aux_out[1],
            left_foot_contact: self.aux_out[2],
            right_foot_contact: self.aux_out[3],
        };
        self.last_aux = Some(aux);
        Ok(aux)
    }

    /// Extract hip-local `kin18` from the baseline local `pose` via pre-allocated
    /// FK scratch, optionally reset on `snap`, and step the 22 mapped joints
    /// atomically in place.
    ///
    /// Performs zero heap allocations. On error, `pose` is left untouched.
    pub fn step_from_local_pose(
        &mut self,
        parents: &[i32],
        dt: f32,
        snap: bool,
        pose: &mut [JointTrs],
    ) -> Result<PhaseContactAux, FpinstRuntimeError> {
        let n = pose.len();
        let required = self
            .bone_map
            .max_index()
            .max(self.hips_index)
            .saturating_add(1);
        if n < required || n != parents.len() || n > self.fk_world.len() {
            return Err(FpinstRuntimeError::OutputTooShort {
                buffer: "pose",
                required,
                actual: n,
            });
        }
        for i in 0..n {
            let j = pose[i];
            let local = Mat4::from_scale_rotation_translation(j.scale, j.rotation, j.translation);
            if !local.is_finite() {
                return Err(FpinstRuntimeError::NonFiniteOutput);
            }
            let p = parents[i];
            let world = if p < 0 {
                local
            } else {
                let pi = p as usize;
                if pi >= i {
                    return Err(FpinstRuntimeError::NonFiniteOutput);
                }
                self.fk_world[pi] * local
            };
            if !world.is_finite() {
                return Err(FpinstRuntimeError::NonFiniteOutput);
            }
            self.fk_world[i] = world;
        }
        let hips_mat = self.fk_world[self.hips_index];
        let (_, hips_rot, hips_pos) = hips_mat.to_scale_rotation_translation();
        if !hips_pos.is_finite() || !hips_rot.is_finite() {
            return Err(FpinstRuntimeError::NonFiniteOutput);
        }
        let tips_idx = self.bone_map.tip_indices();
        let tips_world = [
            self.fk_world[tips_idx[0]].w_axis.truncate(),
            self.fk_world[tips_idx[1]].w_axis.truncate(),
            self.fk_world[tips_idx[2]].w_axis.truncate(),
            self.fk_world[tips_idx[3]].w_axis.truncate(),
            self.fk_world[tips_idx[4]].w_axis.truncate(),
        ];
        let kin18 = pack_kin18(hips_pos, hips_rot, tips_world, self.leg_len);
        if snap {
            self.state.reset();
        }
        self.step_into_pose(&kin18, hips_pos.to_array(), dt, pose)
    }
}

/// Parsed, validated CLI configuration for loading an optional
/// `.fpinst10` / `.fpinst10_f16` neural pose driver onto a player actor.
#[derive(Clone, Debug, PartialEq)]
pub struct InstinctLaunchConfig {
    pub path: PathBuf,
    pub blend: f32,
    pub style: StyleVector,
}

impl InstinctLaunchConfig {
    /// Parse `--instinct <path>`, optional `--instinct-blend <0..1>` (default
    /// `1.0`), and optional `--instinct-style <f32,...>` (1..=12 comma-separated
    /// values in `0..=1`, trailing dimensions zero-filled).
    ///
    /// Returns `Ok(None)` when none of the `--instinct*` flags are present so
    /// Track H callers remain bit-identical. Fails with an explicit error on
    /// missing values, duplicate flags, out-of-range/non-finite numbers, or
    /// `--instinct-blend`/`--instinct-style` supplied without `--instinct`.
    pub fn parse_args(args: &[String]) -> Result<Option<Self>, String> {
        let mut path: Option<PathBuf> = None;
        let mut blend: Option<f32> = None;
        let mut style: Option<StyleVector> = None;

        let mut i = 0;
        while i < args.len() {
            match args[i].as_str() {
                "--instinct" => {
                    if path.is_some() {
                        return Err("duplicate --instinct flag".into());
                    }
                    let Some(val) = args.get(i + 1).filter(|s| !s.is_empty() && !s.starts_with("--"))
                    else {
                        return Err("--instinct requires a path to a .fpinst10/.fpinst10_f16 file".into());
                    };
                    path = Some(PathBuf::from(val));
                    i += 2;
                }
                "--instinct-blend" => {
                    if blend.is_some() {
                        return Err("duplicate --instinct-blend flag".into());
                    }
                    let Some(val) = args.get(i + 1).filter(|s| !s.is_empty() && !s.starts_with("--"))
                    else {
                        return Err("--instinct-blend requires a finite number in [0.0, 1.0]".into());
                    };
                    let parsed = val.parse::<f32>().map_err(|_| {
                        format!("invalid --instinct-blend value '{val}': expected finite number in [0.0, 1.0]")
                    })?;
                    if !parsed.is_finite() || !(0.0..=1.0).contains(&parsed) {
                        return Err(format!(
                            "invalid --instinct-blend value '{val}': must be finite and in [0.0, 1.0]"
                        ));
                    }
                    blend = Some(parsed);
                    i += 2;
                }
                "--instinct-style" => {
                    if style.is_some() {
                        return Err("duplicate --instinct-style flag".into());
                    }
                    let Some(val) = args.get(i + 1).filter(|s| !s.is_empty() && !s.starts_with("--"))
                    else {
                        return Err(format!(
                            "--instinct-style requires 1..={} comma-separated finite numbers in [0.0, 1.0]",
                            StyleVector::DIM
                        ));
                    };
                    style = Some(parse_style_csv(val)?);
                    i += 2;
                }
                _ => {
                    i += 1;
                }
            }
        }

        let Some(path) = path else {
            if blend.is_some() {
                return Err("--instinct-blend requires --instinct <path>".into());
            }
            if style.is_some() {
                return Err("--instinct-style requires --instinct <path>".into());
            }
            return Ok(None);
        };

        Ok(Some(Self {
            path,
            blend: blend.unwrap_or(1.0),
            style: style.unwrap_or_default(),
        }))
    }

    /// Read, validate, and bind this `.fpinst10`/`.fpinst10_f16` artifact to
    /// `joint_names`. Never falls back silently on I/O, format, or bone errors.
    pub fn load_for_skeleton<S: AsRef<str>>(
        &self,
        joint_names: &[S],
        leg_len: f32,
    ) -> Result<InstinctSlot, String> {
        if !self.blend.is_finite() || !(0.0..=1.0).contains(&self.blend) {
            return Err(format!(
                "invalid instinct blend weight {}: must be finite and in [0.0, 1.0]",
                self.blend
            ));
        }
        let bytes = std::fs::read(&self.path).map_err(|e| {
            format!("failed to read --instinct artifact '{}': {e}", self.path.display())
        })?;
        let runtime = FpinstRuntime::from_bytes(&bytes).map_err(|e| {
            format!(
                "failed to parse --instinct artifact '{}': {e}",
                self.path.display()
            )
        })?;
        let bone_map = RigBoneMap::from_joint_names(joint_names)
            .map_err(|e| format!("failed to map Instinct joints onto actor skeleton: {e}"))?;
        let hips_index = find_hips_index(joint_names)?;
        let mut slot = InstinctSlot::new(
            runtime,
            bone_map,
            hips_index,
            joint_names.len(),
            leg_len,
            self.style,
        )
        .map_err(|e| format!("failed to create InstinctSlot: {e}"))?;
        slot.set_blend_weight(self.blend);
        Ok(slot)
    }
}

fn find_hips_index<S: AsRef<str>>(joint_names: &[S]) -> Result<usize, String> {
    joint_names
        .iter()
        .position(|name| {
            let s = name.as_ref();
            s.eq_ignore_ascii_case("pelvis") || s.eq_ignore_ascii_case("hips")
        })
        .ok_or_else(|| "missing hips/pelvis bone for Instinct slot".to_owned())
}

/// Move an optional [`InstinctSlot`] from `source` to `target`, rebinding it to
/// `target_joint_names` without re-reading or cloning the runtime weights.
///
/// Atomic on error: if `target_joint_names` is incompatible, `source` retains
/// its slot and `target` is left untouched.
pub fn transfer_instinct_slot<S: AsRef<str>>(
    source: &mut Option<InstinctSlot>,
    target: &mut Option<InstinctSlot>,
    target_joint_names: &[S],
) -> Result<(), String> {
    let Some(mut slot) = source.take() else {
        return Ok(());
    };
    if let Err(err) = slot.rebind_for_skeleton(target_joint_names) {
        *source = Some(slot);
        return Err(err);
    }
    *target = Some(slot);
    Ok(())
}

fn parse_style_csv(raw: &str) -> Result<StyleVector, String> {
    let mut values = [0.0f32; StyleVector::DIM];
    let mut count = 0usize;
    for part in raw.split(',') {
        if count >= StyleVector::DIM {
            return Err(format!(
                "invalid --instinct-style '{raw}': expected at most {} values",
                StyleVector::DIM
            ));
        }
        let trimmed = part.trim();
        if trimmed.is_empty() {
            return Err(format!(
                "invalid --instinct-style '{raw}': empty component at index {count}"
            ));
        }
        let v = trimmed.parse::<f32>().map_err(|_| {
            format!("invalid --instinct-style value '{trimmed}' at index {count}: expected finite number in [0.0, 1.0]")
        })?;
        if !v.is_finite() || !(0.0..=1.0).contains(&v) {
            return Err(format!(
                "invalid --instinct-style value '{trimmed}' at index {count}: must be finite and in [0.0, 1.0]"
            ));
        }
        values[count] = v;
        count += 1;
    }
    if count == 0 {
        return Err(format!(
            "invalid --instinct-style '{raw}': expected at least 1 value"
        ));
    }
    Ok(StyleVector::from_array(values))
}

/// Optional [`InstinctSlot`] hook for `Rig::animate_on`.
///
/// When `slot` is `None`, returns `None` immediately without touching `pose`,
/// guaranteeing bit-identical Track H parity. When `Some`, falls back silently
/// to the baseline clip blend on any error.
#[inline]
pub fn apply_optional_instinct(
    slot: Option<&mut InstinctSlot>,
    parents: &[i32],
    dt: f32,
    snap: bool,
    pose: &mut [JointTrs],
) -> Option<PhaseContactAux> {
    slot?.step_from_local_pose(parents, dt, snap, pose).ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    use foreplay_motion::flow_engine::{
        FLAG_IS_DUAL, FPINST08_IN, FPINST10_MAGIC, FPINST10_VERSION, FPINSTAH_MAGIC,
    };
    use foreplay_motion::flow_engine::style_cond::STYLE_RANK;
    use foreplay_motion::instinct::{TIPS, axes, turn};
    use std::path::Path;

    const FLAG_HAS_ADAPTERS: u32 = 1 << 0;
    const FLAG_PHASE_CONTACT_AUX: u32 = 1 << 1;
    const FLAG_F16_PAYLOAD: u32 = 1 << 2;

    fn f32_to_f16_bits(val: f32) -> u16 {
        let bits = val.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exp = ((bits >> 23) & 0xFF) as i32;
        let mant = bits & 0x007F_FFFF;
        if exp == 0xFF {
            return sign | 0x7C00 | u16::from(mant != 0);
        }
        let new_exp = exp - 127 + 15;
        if new_exp >= 31 {
            return sign | 0x7C00;
        }
        if new_exp <= 0 {
            if new_exp < -10 {
                return sign;
            }
            let shifted = (mant | 0x0080_0000) >> (1 - new_exp + 13);
            return sign | (shifted as u16);
        }
        sign | ((new_exp as u16) << 10) | ((mant >> 13) as u16)
    }

    fn build_synthetic_fpinst10(
        in_dim: usize,
        gru_h: usize,
        n_gru: usize,
        mlp_sizes: &[usize],
        f16: bool,
    ) -> Vec<u8> {
        let mut seed = 0xC750_0042u64;
        let mut next = || -> f32 {
            seed = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = seed;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            (((z >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0) * 0.05
        };
        let push_val = |buf: &mut Vec<u8>, v: f32| {
            if f16 {
                buf.extend_from_slice(&f32_to_f16_bits(v).to_le_bytes());
            } else {
                buf.extend_from_slice(&v.to_le_bytes());
            }
        };

        let mut buf = Vec::new();
        buf.extend_from_slice(if f16 { FPINSTAH_MAGIC } else { FPINST10_MAGIC });
        let flags = FLAG_HAS_ADAPTERS
            | FLAG_PHASE_CONTACT_AUX
            | FLAG_IS_DUAL
            | if f16 { FLAG_F16_PAYLOAD } else { 0 };
        for word in [
            FPINST10_VERSION,
            flags,
            in_dim as u32,
            gru_h as u32,
            n_gru as u32,
            mlp_sizes.len() as u32,
            FPINST04_POSE_OUT as u32,
            FPINST04_AUX_OUT as u32,
            144u32,
            STYLE_RANK as u32,
            StyleVector::DIM as u32,
            0u32,
        ] {
            buf.extend_from_slice(&word.to_le_bytes());
        }
        for &sz in mlp_sizes {
            buf.extend_from_slice(&(sz as u32).to_le_bytes());
        }
        let src = b"synthetic-instinct-rig";
        buf.extend_from_slice(&(src.len() as u32).to_le_bytes());
        buf.extend_from_slice(src);
        let meta = br#"{"phase_contact_aux":true,"format":"FPINST10"}"#;
        buf.extend_from_slice(&(meta.len() as u32).to_le_bytes());
        buf.extend_from_slice(meta);

        // Normalization mean/scale are always f32.
        for _ in 0..in_dim {
            buf.extend_from_slice(&0.0f32.to_le_bytes());
        }
        for _ in 0..in_dim {
            buf.extend_from_slice(&1.0f32.to_le_bytes());
        }

        // GRU branch: g_fc_in, g_fc_mid, g_fc_aux, g_fc_pose.
        // Bias g_fc_pose with valid identity ortho6d [1,0,0, 0,1,0] so decoded
        // quaternions remain well-conditioned even on random small weights.
        for (idx, (li, lo)) in [
            (in_dim, gru_h),
            (gru_h, gru_h),
            (gru_h, FPINST04_AUX_OUT),
            (gru_h, FPINST04_POSE_OUT),
        ]
        .into_iter()
        .enumerate()
        {
            for _ in 0..(lo * li) {
                push_val(&mut buf, next());
            }
            for o in 0..lo {
                let b = if idx == 3 {
                    match o % 6 {
                        0 | 4 => 1.0,
                        _ => 0.0,
                    }
                } else {
                    0.0
                };
                push_val(&mut buf, b);
            }
        }
        for _ in 0..n_gru {
            for _ in 0..(2 * 3 * gru_h * gru_h + 2 * 3 * gru_h) {
                push_val(&mut buf, next());
            }
        }
        for _ in 0..2 {
            for _ in 0..(STYLE_RANK * StyleVector::DIM + 2 * STYLE_RANK * gru_h) {
                push_val(&mut buf, next());
            }
        }
        // MLP branch: weights + identity ortho6d bias on final layer.
        for (li, win) in mlp_sizes.windows(2).enumerate() {
            let is_last = li + 1 == mlp_sizes.len() - 1;
            for _ in 0..(win[1] * win[0]) {
                push_val(&mut buf, next());
            }
            for o in 0..win[1] {
                let b = if is_last && o < FPINST04_POSE_OUT {
                    match o % 6 {
                        0 | 4 => 1.0,
                        _ => 0.0,
                    }
                } else {
                    0.0
                };
                push_val(&mut buf, b);
            }
        }
        for &h in &mlp_sizes[1..mlp_sizes.len() - 1] {
            for _ in 0..(STYLE_RANK * StyleVector::DIM + 2 * STYLE_RANK * h) {
                push_val(&mut buf, next());
            }
        }
        for _ in 0..FPINST04_POSE_OUT {
            push_val(&mut buf, 0.0);
        }
        buf
    }

    fn identity_pose(n: usize) -> Vec<JointTrs> {
        vec![
            JointTrs {
                translation: Vec3::new(0.0, 0.05, 0.0),
                rotation: Quat::IDENTITY,
                scale: Vec3::ONE,
            };
            n
        ]
    }

    fn mannequin_skeleton() -> (Vec<&'static str>, Vec<i32>) {
        let mut names = Vec::with_capacity(1 + INSTINCT_JOINT_COUNT);
        names.push("pelvis");
        names.extend_from_slice(&UE_MANNEQUIN_JOINTS);
        let mut parents = vec![-1i32; names.len()];
        for i in 1..parents.len() {
            parents[i] = 0;
        }
        (names, parents)
    }

    #[test]
    fn canonical_tip_slots_match_foreplay_motion_constants() {
        for (tip_i, &slot) in TIP_SLOTS.iter().enumerate() {
            assert_eq!(JOINTS[slot], TIPS[tip_i]);
        }
        assert_eq!(JOINTS.len(), INSTINCT_JOINT_COUNT);
        assert_eq!(UE_MANNEQUIN_JOINTS.len(), INSTINCT_JOINT_COUNT);
    }

    #[test]
    fn rig_bone_map_rejects_missing_duplicate_and_oob() {
        let (names, _) = mannequin_skeleton();
        let valid = RigBoneMap::from_joint_names(&names).expect("UE mannequin map should resolve");
        assert_eq!(valid.max_index(), INSTINCT_JOINT_COUNT);
        assert_eq!(valid.index_of(0), Some(1));
        assert_eq!(valid.index_of(INSTINCT_JOINT_COUNT), None);

        // Canonical Instinct names resolve cleanly too.
        let mut canon = vec!["Hips"];
        canon.extend_from_slice(&JOINTS);
        let canon_map = RigBoneMap::from_joint_names(&canon).expect("canonical map should resolve");
        assert_eq!(canon_map.indices(), valid.indices());

        // Missing joint.
        let short = &names[..10];
        assert!(matches!(
            RigBoneMap::from_joint_names(short),
            Err(RigBoneMapError::MissingJoint { slot: 9, .. })
        ));

        // Duplicate index.
        let mut dup = *valid.indices();
        dup[5] = dup[2];
        assert_eq!(
            RigBoneMap::new(dup, names.len()),
            Err(RigBoneMapError::DuplicateBoneIndex {
                bone_index: dup[2],
                first_slot: 2,
                second_slot: 5,
            })
        );

        // Out of bounds index.
        let mut oob = *valid.indices();
        oob[21] = names.len();
        assert_eq!(
            RigBoneMap::new(oob, names.len()),
            Err(RigBoneMapError::OutOfBounds {
                slot: 21,
                bone_index: names.len(),
                rig_joint_count: names.len(),
            })
        );
    }

    #[test]
    fn decode_ortho6d_identity_parity_and_degenerate_guards() {
        let id = [1.0f32, 0.0, 0.0, 0.0, 1.0, 0.0];
        let q_id = decode_ortho6d(&id).expect("identity must decode");
        assert!(q_id.abs_diff_eq(Quat::IDENTITY, 1e-6));
        assert!(q_id.is_normalized());

        let rot = Quat::from_euler(bevy_math::EulerRot::YXZ, 0.7, -0.3, 0.25);
        let enc = axes(rot);
        let q_dec = decode_ortho6d(&enc).expect("valid rotation must decode");
        let q_ref = turn(&enc);
        assert!(q_dec.dot(q_ref).abs() > 0.999_999);
        assert!(q_dec.dot(rot).abs() > 0.999_999);

        let bad_cases: &[&[f32]] = &[
            &[1.0, 0.0, 0.0],
            &[0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            &[1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            &[1.0, 0.0, 0.0, 2.5, 0.0, 0.0],
            &[f32::NAN, 0.0, 0.0, 0.0, 1.0, 0.0],
            &[1.0, 0.0, 0.0, 0.0, f32::INFINITY, 0.0],
            &[f32::NEG_INFINITY, 0.0, 0.0, 0.0, 1.0, 0.0],
        ];
        for bad in bad_cases {
            assert_eq!(decode_ortho6d(bad), None, "expected None for {bad:?}");
        }
    }

    #[test]
    fn instinct_slot_synthetic_fpinst10_f32_and_f16_smoke() {
        let (names, parents) = mannequin_skeleton();
        let bone_map = RigBoneMap::from_joint_names(&names).expect("map");
        let style = StyleVector::from_array([0.0; StyleVector::DIM]);

        for f16 in [false, true] {
            let bytes = build_synthetic_fpinst10(
                FPINST08_IN,
                16,
                2,
                &[FPINST08_IN, 24, 24, FPINST04_POSE_OUT],
                f16,
            );
            let runtime = FpinstRuntime::from_bytes(&bytes).expect("parse synthetic FPINST10");
            let mut slot = InstinctSlot::new(runtime, bone_map, 0, names.len(), 0.85, style)
                .expect("build slot");

            let mut pose = identity_pose(names.len());
            let initial_hips_rot = Quat::from_rotation_y(0.4);
            pose[0].rotation = initial_hips_rot;
            pose[0].translation = Vec3::new(0.0, 0.92, 0.0);

            for tick in 0..4 {
                let aux = slot
                    .step_from_local_pose(&parents, 1.0 / 60.0, tick == 0, &mut pose)
                    .expect("step_from_local_pose");
                assert!(aux.sin_phase.is_finite());
                assert!(aux.cos_phase.is_finite());
                assert!(aux.left_foot_contact.is_finite());
                assert!(aux.right_foot_contact.is_finite());
                assert_eq!(pose[0].rotation, initial_hips_rot);
                for &idx in bone_map.indices() {
                    let q = pose[idx].rotation;
                    assert!(q.is_finite() && q.is_normalized(), "bad quat at bone {idx}: {q:?}");
                }
            }

            // Short pose buffer fails cleanly without mutating.
            let mut tiny = identity_pose(4);
            let before = tiny.clone();
            assert!(matches!(
                slot.step_into_pose(&[0.0; KIN_BASE_DIM], [0.0, 0.9, 0.0], 1.0 / 60.0, &mut tiny),
                Err(FpinstRuntimeError::OutputTooShort { .. })
            ));
            assert_eq!(tiny[0].rotation, before[0].rotation);
            assert_eq!(tiny[3].rotation, before[3].rotation);
        }
    }

    #[test]
    fn none_instinct_preserves_bit_identical_pose() {
        let (_, parents) = mannequin_skeleton();
        let mut pose = identity_pose(parents.len());
        for (i, j) in pose.iter_mut().enumerate() {
            let angle = (i as f32 + 1.0) * 0.13;
            j.rotation = Quat::from_rotation_y(angle);
            j.translation = Vec3::new(-0.0, i as f32 * 0.03, -0.02);
        }
        let before: Vec<[u32; 10]> = pose
            .iter()
            .map(|j| {
                [
                    j.translation.x.to_bits(),
                    j.translation.y.to_bits(),
                    j.translation.z.to_bits(),
                    j.rotation.x.to_bits(),
                    j.rotation.y.to_bits(),
                    j.rotation.z.to_bits(),
                    j.rotation.w.to_bits(),
                    j.scale.x.to_bits(),
                    j.scale.y.to_bits(),
                    j.scale.z.to_bits(),
                ]
            })
            .collect();

        let out = apply_optional_instinct(None, &parents, 1.0 / 120.0, false, &mut pose);
        assert!(out.is_none());

        let after: Vec<[u32; 10]> = pose
            .iter()
            .map(|j| {
                [
                    j.translation.x.to_bits(),
                    j.translation.y.to_bits(),
                    j.translation.z.to_bits(),
                    j.rotation.x.to_bits(),
                    j.rotation.y.to_bits(),
                    j.rotation.z.to_bits(),
                    j.rotation.w.to_bits(),
                    j.scale.x.to_bits(),
                    j.scale.y.to_bits(),
                    j.scale.z.to_bits(),
                ]
            })
            .collect();
        assert_eq!(before, after);
    }

    #[test]
    fn host_ct50_or_ct52_fpinst10_f16_smoke_if_present() {
        let candidates = [
            "/Users/xmacbookm5/Projects/_artifacts/foreplay/instinct-ct52/instinct_ct52_fpinst10_best.fpinst10_f16",
            "/Users/xmacbookm5/Projects/_artifacts/foreplay/instinct-ct50/instinct_ct50_fpinst10_best.fpinst10_f16",
        ];
        let Some(path) = candidates.iter().map(Path::new).find(|p| p.exists()) else {
            eprintln!("skipping host ct50/ct52 fpinst10_f16 smoke test: artifact absent");
            return;
        };
        let bytes = std::fs::read(path).expect("read host fpinst10_f16");
        let runtime = FpinstRuntime::from_bytes(&bytes).expect("parse host fpinst10_f16");
        let (names, parents) = mannequin_skeleton();
        let bone_map = RigBoneMap::from_joint_names(&names).expect("map");
        let mut slot = InstinctSlot::new(
            runtime,
            bone_map,
            0,
            names.len(),
            0.85,
            StyleVector::from_array([0.0; StyleVector::DIM]),
        )
        .expect("slot");
        let mut pose = identity_pose(names.len());
        pose[0].translation = Vec3::new(0.0, 0.92, 0.0);
        let aux = slot
            .step_from_local_pose(&parents, 1.0 / 60.0, true, &mut pose)
            .expect("host step_from_local_pose");
        assert!(aux.sin_phase.is_finite() && aux.cos_phase.is_finite());
        assert!(aux.left_foot_contact.is_finite() && aux.right_foot_contact.is_finite());
        for &idx in bone_map.indices() {
            let q = pose[idx].rotation;
            assert!(q.is_finite() && q.is_normalized(), "bad quat at bone {idx}: {q:?}");
        }
    }

    #[test]
    fn instinct_launch_config_default_parse_and_validation() {
        let s = |v: &[&str]| v.iter().map(|x| (*x).to_owned()).collect::<Vec<_>>();

        // Default leaves instinct None (Track H parity).
        assert_eq!(
            InstinctLaunchConfig::parse_args(&s(&["foreplay-player", "--hyper"])).unwrap(),
            None
        );

        // Valid flags with defaults.
        let cfg = InstinctLaunchConfig::parse_args(&s(&[
            "foreplay-player",
            "--hyper",
            "--instinct",
            "/tmp/model.fpinst10_f16",
        ]))
        .unwrap()
        .expect("expected Some");
        assert_eq!(cfg.path, PathBuf::from("/tmp/model.fpinst10_f16"));
        assert_eq!(cfg.blend, 1.0);
        assert_eq!(cfg.style, StyleVector::default());

        // Valid flags with explicit blend and partial style vector.
        let cfg = InstinctLaunchConfig::parse_args(&s(&[
            "foreplay-player",
            "--instinct",
            "/tmp/model.fpinst10_f16",
            "--instinct-blend",
            "0.65",
            "--instinct-style",
            "0.25,0.5,1.0",
        ]))
        .unwrap()
        .expect("expected Some");
        assert!((cfg.blend - 0.65).abs() < 1e-6);
        assert_eq!(cfg.style.as_array()[..4], [0.25, 0.5, 1.0, 0.0]);

        // Rejected invalid cases (no silent fallbacks).
        let bad_cases: &[&[&str]] = &[
            &["foreplay-player", "--instinct"],
            &["foreplay-player", "--instinct", "--hyper"],
            &["foreplay-player", "--instinct", "a.fpinst10", "--instinct", "b.fpinst10"],
            &["foreplay-player", "--instinct-blend", "0.5"],
            &["foreplay-player", "--instinct-style", "0.5"],
            &["foreplay-player", "--instinct", "a.fpinst10", "--instinct-blend"],
            &["foreplay-player", "--instinct", "a.fpinst10", "--instinct-blend", "NaN"],
            &["foreplay-player", "--instinct", "a.fpinst10", "--instinct-blend", "inf"],
            &["foreplay-player", "--instinct", "a.fpinst10", "--instinct-blend", "-0.1"],
            &["foreplay-player", "--instinct", "a.fpinst10", "--instinct-blend", "1.01"],
            &["foreplay-player", "--instinct", "a.fpinst10", "--instinct-blend", "nope"],
            &["foreplay-player", "--instinct", "a.fpinst10", "--instinct-style", ""],
            &["foreplay-player", "--instinct", "a.fpinst10", "--instinct-style", "0.5,"],
            &["foreplay-player", "--instinct", "a.fpinst10", "--instinct-style", "NaN"],
            &["foreplay-player", "--instinct", "a.fpinst10", "--instinct-style", "1.5"],
            &[
                "foreplay-player",
                "--instinct",
                "a.fpinst10",
                "--instinct-style",
                "0,0,0,0,0,0,0,0,0,0,0,0,0",
            ],
        ];
        for bad in bad_cases {
            assert!(
                InstinctLaunchConfig::parse_args(&s(bad)).is_err(),
                "expected Err for {bad:?}"
            );
        }

        // Missing file produces an honest error (no silent fallback).
        let (names, _) = mannequin_skeleton();
        let missing = InstinctLaunchConfig {
            path: PathBuf::from("/tmp/definitely_missing_instinct_artifact_w23.fpinst10_f16"),
            blend: 1.0,
            style: StyleVector::default(),
        };
        let err = missing
            .load_for_skeleton(&names, foreplay_motion::flow_engine::DEFAULT_LEG_LEN)
            .expect_err("missing artifact must fail");
        assert!(err.contains("failed to read"), "unexpected err: {err}");
    }

    #[test]
    fn host_ct57_verified_fpinst10_f16_smoke_if_present() {
        let artifacts = [
            "/Users/xmacbookm5/Projects/_artifacts/foreplay/instinct-ct57-crowd512/ct57_crowd_512_acos025.fpinst10_f16",
            "/Users/xmacbookm5/Projects/_artifacts/foreplay/instinct-ct57-a/ct57_a_acos050_g1280_l2_m1024.fpinst10_f16",
        ];
        let (names, parents) = mannequin_skeleton();
        for artifact in artifacts {
            let path = Path::new(artifact);
            if !path.exists() {
                eprintln!("skipping absent host CT57 artifact: {artifact}");
                continue;
            }
            let cfg = InstinctLaunchConfig::parse_args(&[
                "foreplay-player".into(),
                "--instinct".into(),
                artifact.into(),
                "--instinct-blend".into(),
                "0.85".into(),
            ])
            .expect("parse CT57 args")
            .expect("Some config");
            let mut slot = cfg
                .load_for_skeleton(&names, foreplay_motion::flow_engine::DEFAULT_LEG_LEN)
                .unwrap_or_else(|e| panic!("load {artifact} failed: {e}"));
            let mut pose = identity_pose(names.len());
            pose[0].translation = Vec3::new(0.0, 0.92, 0.0);

            for tick in 0..6 {
                let aux = slot
                    .step_from_local_pose(&parents, 1.0 / 60.0, tick == 0, &mut pose)
                    .unwrap_or_else(|e| panic!("{artifact} tick {tick} step failed: {e}"));
                assert!(
                    aux.sin_phase.is_finite()
                        && aux.cos_phase.is_finite()
                        && aux.left_foot_contact.is_finite()
                        && aux.right_foot_contact.is_finite(),
                    "non-finite aux in {artifact} tick {tick}: {aux:?}"
                );
                for (bi, j) in pose.iter().enumerate() {
                    assert!(
                        j.translation.is_finite() && j.rotation.is_finite() && j.scale.is_finite(),
                        "non-finite pose at bone {bi} in {artifact} tick {tick}: {j:?}"
                    );
                }
                for &idx in slot.bone_map().indices() {
                    let q = pose[idx].rotation;
                    assert!(
                        q.is_normalized(),
                        "unnormalized quat at bone {idx} in {artifact} tick {tick}: {q:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn instinct_slot_transfer_rebinds_across_reordered_body_and_preserves_settings() {
        let (names_a, _) = mannequin_skeleton();
        let bytes = build_synthetic_fpinst10(
            FPINST08_IN,
            16,
            2,
            &[FPINST08_IN, 24, 24, FPINST04_POSE_OUT],
            true,
        );
        let runtime = FpinstRuntime::from_bytes(&bytes).expect("parse synthetic FPINST10");
        let bone_map_a = RigBoneMap::from_joint_names(&names_a).expect("map A");
        let mut style_arr = [0.0f32; StyleVector::DIM];
        style_arr[0] = 0.25;
        style_arr[5] = 0.8;
        let custom_style = StyleVector::from_array(style_arr);
        let mut slot = InstinctSlot::new(runtime, bone_map_a, 0, names_a.len(), 0.84, custom_style)
            .expect("slot A");
        slot.set_blend_weight(0.65);

        let mut source = Some(slot);
        let mut target: Option<InstinctSlot> = None;

        // Incompatible skeleton fails without dropping source or mutating target.
        let bad_names = ["pelvis", "spine_01"];
        assert!(transfer_instinct_slot(&mut source, &mut target, &bad_names).is_err());
        assert!(source.is_some());
        assert!(target.is_none());

        // Second body with extra root/helper bones, shifted pelvis, and reversed
        // mannequin joint ordering (keeping topological parent order pi < i).
        let mut names_b = vec!["root", "helper_twist", "pelvis"];
        for &n in names_a[1..].iter().rev() {
            names_b.push(n);
        }
        let mut parents_b = vec![-1i32; names_b.len()];
        let pelvis_b = 2usize;
        parents_b[1] = 0;
        parents_b[pelvis_b] = 0;
        for i in (pelvis_b + 1)..names_b.len() {
            parents_b[i] = pelvis_b as i32;
        }
        let expected_map_b = RigBoneMap::from_joint_names(&names_b).expect("map B");
        assert_ne!(expected_map_b.indices(), bone_map_a.indices());

        transfer_instinct_slot(&mut source, &mut target, &names_b).expect("transfer to body B");
        assert!(source.is_none());
        let rebound = target.as_mut().expect("target must hold rebound slot");
        assert!((rebound.blend_weight() - 0.65).abs() < 1e-6);
        assert_eq!(rebound.style(), custom_style);
        assert_eq!(rebound.leg_len(), 0.84);
        assert_eq!(rebound.hips_index(), pelvis_b);
        assert_eq!(rebound.bone_map().indices(), expected_map_b.indices());

        let mut pose_b = identity_pose(names_b.len());
        pose_b[pelvis_b].translation = Vec3::new(0.0, 0.92, 0.0);
        for tick in 0..3 {
            let aux = rebound
                .step_from_local_pose(&parents_b, 1.0 / 60.0, tick == 0, &mut pose_b)
                .expect("step rebound slot");
            assert!(
                aux.sin_phase.is_finite()
                    && aux.cos_phase.is_finite()
                    && aux.left_foot_contact.is_finite()
                    && aux.right_foot_contact.is_finite()
            );
            for &idx in rebound.bone_map().indices() {
                let q = pose_b[idx].rotation;
                assert!(q.is_finite() && q.is_normalized());
            }
        }
    }
}
