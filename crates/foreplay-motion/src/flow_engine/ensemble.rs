// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Zero-allocation N-member [`FpinstModel`] ensemble runner (`1..=8` members)
//! wired end-to-end with a single shared [`CausalFeatureState`].
//!
//! Matches the `CT38` ensemble oracle (`eval_ensemble_suite`) exactly:
//! - Kinematic prefix (`kin72 + root`) is extracted **once** per frame via
//!   [`CausalFeatureState`], never duplicated across members.
//! - Each member outputs raw `[pose(132), sin_raw, cos_raw, lc_logit, rc_logit]`.
//!   Per-member phase `(sin_raw, cos_raw)` is unit-normalized first (norm floor
//!   `1e-6`, fallback `(0, 1)`); averaged phase is re-normalized (norm floor
//!   `1e-4`, fallback member-0's unit phase).
//! - Default [`EnsembleCombineMode::IndepLogit`] keeps independent autoregressive
//!   `lag4[k]` feedback per member and averages raw contact logits **before**
//!   applying `sigmoid` (`CT38`: `19.7704 -> 17.6468 rk`, `-2.1236 rk`).
//! - Hot-path evaluation uses stack buffers only and performs zero heap
//!   allocations.

#![forbid(unsafe_code)]

use crate::flow_engine::aux_bridge::ContactHysteresis;
use crate::flow_engine::bus::{EventSink, FlowBus, StyleVector};
use crate::flow_engine::engine::FlowEngine;
use crate::flow_engine::features::{
    CausalFeatureState, DEFAULT_INIT_LAG4, KIN_BASE_DIM, LAG4_DIM, RootVariant,
};
use crate::flow_engine::flat_mlp::{
    FPINST04_FUSED_OUT, FPINST04_POSE_OUT, FPINST08_IN, FpinstModel, MlpScratch, PhaseContactAux,
    normalize_phase_pair, stable_sigmoid,
};
use crate::flow_engine::pose::PoseFrame;
use crate::instinct::SkeletonJointMap;
use core::fmt;

/// Maximum number of members supported by [`FpinstEnsemble`] without heap
/// scratch allocations.
pub const MAX_ENSEMBLE_MEMBERS: usize = 8;

/// Minimum averaged phase vector magnitude before falling back to member `0`.
const COMBINED_PHASE_NORM_FLOOR: f32 = 1e-4;

/// Combination and autoregressive feedback policy matching `CT38`'s
/// `eval_ensemble_suite`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum EnsembleCombineMode {
    /// Each member maintains its own autoregressive `lag4[k]`; contact
    /// probabilities are `sigmoid(mean(raw_logits))`.
    ///
    /// Best verified `CT38` mode (`rk=17.6468`, `FULL=16.388°`, `pose6=10.650°`).
    #[default]
    IndepLogit,
    /// All members receive the combined `lag4`; contact probabilities are
    /// `sigmoid(mean(raw_logits))` (`CT38`: `rk=17.7880`).
    ClosedLogit,
    /// All members receive the combined `lag4`; contact probabilities are
    /// `mean(sigmoid(raw_logits))` (`CT38`: `rk=17.8598`).
    ClosedProb,
}

impl EnsembleCombineMode {
    #[inline]
    #[must_use]
    pub const fn is_closed(self) -> bool {
        matches!(self, Self::ClosedLogit | Self::ClosedProb)
    }

    #[inline]
    #[must_use]
    pub const fn is_prob(self) -> bool {
        matches!(self, Self::ClosedProb)
    }
}

/// Typed validation error returned by [`FpinstEnsemble::new`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EnsembleError {
    /// Zero models were supplied.
    Empty,
    /// More than [`MAX_ENSEMBLE_MEMBERS`] models were supplied.
    TooManyMembers(usize),
    /// A model's input width is outside `[LAG4_DIM, FPINST08_IN]`.
    UnsupportedInputDim { index: usize, input_dim: usize },
    /// A model's input feature dimension differs from member `0`.
    InputDimMismatch { index: usize, expected: usize, actual: usize },
    /// A model's output dimension differs from member `0`.
    OutputDimMismatch { index: usize, expected: usize, actual: usize },
    /// A model's [`RootVariant`] differs from member `0` (for example mixing
    /// `FPINST07` `v1` and `v2`, or mixing `FPINST04` with `FPINST08`).
    RootVariantMismatch {
        index: usize,
        expected: Option<RootVariant>,
        actual: Option<RootVariant>,
    },
}

impl fmt::Display for EnsembleError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Empty => f.write_str("ensemble requires at least 1 member"),
            Self::TooManyMembers(n) => {
                write!(f, "ensemble has {n} members (max {MAX_ENSEMBLE_MEMBERS})")
            }
            Self::UnsupportedInputDim { index, input_dim } => {
                write!(
                    f,
                    "member {index} input_dim {input_dim} outside supported [{LAG4_DIM}, {FPINST08_IN}]"
                )
            }
            Self::InputDimMismatch { index, expected, actual } => {
                write!(f, "member {index} input_dim mismatch: expected {expected}, got {actual}")
            }
            Self::OutputDimMismatch { index, expected, actual } => {
                write!(f, "member {index} output_dim mismatch: expected {expected}, got {actual}")
            }
            Self::RootVariantMismatch { index, expected, actual } => {
                write!(
                    f,
                    "member {index} root_variant mismatch: expected {expected:?}, got {actual:?}"
                )
            }
        }
    }
}

impl std::error::Error for EnsembleError {}

/// Stack-only mutable rollout state for [`FpinstEnsemble`].
///
/// Holds one shared [`CausalFeatureState`] plus independent per-member `lag4`
/// buffers (`IndepLogit`) and the combined `shared_lag` (`ClosedLogit` /
/// `ClosedProb`). Call [`Self::reset`] on teleports, cuts, or respawns.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FpinstEnsembleState {
    pub feat_state: CausalFeatureState,
    member_lags: [[f32; LAG4_DIM]; MAX_ENSEMBLE_MEMBERS],
    shared_lag: [f32; LAG4_DIM],
}

impl Default for FpinstEnsembleState {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl FpinstEnsembleState {
    /// Construct a fresh uninitialized state with `lag4 = [0.0, 1.0, 0.0, 0.0]`.
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            feat_state: CausalFeatureState::new(),
            member_lags: [DEFAULT_INIT_LAG4; MAX_ENSEMBLE_MEMBERS],
            shared_lag: DEFAULT_INIT_LAG4,
        }
    }

    /// Reset kinematic history, EWMAs, floor trackers, and all member/shared
    /// `lag4` buffers.
    #[inline]
    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// Seed `feat_state`, `shared_lag`, and every member's `lag4[k]` identically
    /// (for example `[0.0, 1.0, 0.5, 0.5]`), sanitizing non-finite values and
    /// clamping contacts to `[0.0, 1.0]`.
    #[inline]
    pub fn set_lag4(&mut self, lag: [f32; LAG4_DIM]) {
        self.feat_state.set_lag4(lag);
        let sanitized = self.feat_state.lag4();
        self.shared_lag = sanitized;
        self.member_lags = [sanitized; MAX_ENSEMBLE_MEMBERS];
    }

    /// Current combined `lag4` (`[sin_phase, cos_phase, left_contact, right_contact]`).
    #[inline]
    #[must_use]
    pub const fn shared_lag(&self) -> [f32; LAG4_DIM] {
        self.shared_lag
    }

    /// Current autoregressive `lag4` for ensemble member `index`.
    #[inline]
    #[must_use]
    pub fn member_lag(&self, index: usize) -> Option<[f32; LAG4_DIM]> {
        self.member_lags.get(index).copied()
    }
}

/// Validated, zero-allocation N-member [`FpinstModel`] ensemble (`1..=8`).
///
/// Supports mixing `f32` and `f16` models sharing the same `input_dim`,
/// `output_dim`, and [`RootVariant`] (for example `CT35-A + CT36-A + CT37-A`
/// `FPINST8H` checkpoints today, or a `5`-member `CT39` ensemble tomorrow).
#[derive(Clone, Debug)]
pub struct FpinstEnsemble {
    members: Vec<FpinstModel>,
    input_dim: usize,
    output_dim: usize,
    root_variant: Option<RootVariant>,
    mode: EnsembleCombineMode,
}

impl FpinstEnsemble {
    /// Validate member compatibility and construct an ensemble.
    ///
    /// Never panics; returns a typed [`EnsembleError`] on empty input, member
    /// count exceeding [`MAX_ENSEMBLE_MEMBERS`], or mismatched input/output/
    /// [`RootVariant`] contracts.
    pub fn new(members: Vec<FpinstModel>, mode: EnsembleCombineMode) -> Result<Self, EnsembleError> {
        let count = members.len();
        if count == 0 {
            return Err(EnsembleError::Empty);
        }
        if count > MAX_ENSEMBLE_MEMBERS {
            return Err(EnsembleError::TooManyMembers(count));
        }

        let first = &members[0];
        let input_dim = first.input_dim();
        let output_dim = first.mlp().output_dim();
        let root_variant = RootVariant::from_model(first);
        debug_assert_eq!(first.schema().has_lag4(), root_variant.is_some());

        if !(LAG4_DIM..=FPINST08_IN).contains(&input_dim) {
            return Err(EnsembleError::UnsupportedInputDim { index: 0, input_dim });
        }

        for (index, model) in members.iter().enumerate().skip(1) {
            let actual_in = model.input_dim();
            if !(LAG4_DIM..=FPINST08_IN).contains(&actual_in) {
                return Err(EnsembleError::UnsupportedInputDim { index, input_dim: actual_in });
            }
            if actual_in != input_dim {
                return Err(EnsembleError::InputDimMismatch {
                    index,
                    expected: input_dim,
                    actual: actual_in,
                });
            }
            let actual_out = model.mlp().output_dim();
            if actual_out != output_dim {
                return Err(EnsembleError::OutputDimMismatch {
                    index,
                    expected: output_dim,
                    actual: actual_out,
                });
            }
            let actual_var = RootVariant::from_model(model);
            if actual_var != root_variant {
                return Err(EnsembleError::RootVariantMismatch {
                    index,
                    expected: root_variant,
                    actual: actual_var,
                });
            }
        }

        Ok(Self { members, input_dim, output_dim, root_variant, mode })
    }

    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.members.len()
    }

    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.members.is_empty()
    }

    #[inline]
    #[must_use]
    pub const fn input_dim(&self) -> usize {
        self.input_dim
    }

    #[inline]
    #[must_use]
    pub const fn output_dim(&self) -> usize {
        self.output_dim
    }

    #[inline]
    #[must_use]
    pub const fn root_variant(&self) -> Option<RootVariant> {
        self.root_variant
    }

    /// Returns `true` when members expect trailing autoregressive `lag4` inputs
    /// (`FPINST05..08` / `FPINST5H..8H`), or `false` for purely kinematic schemas
    /// (`FPINST04`).
    #[inline]
    #[must_use]
    pub const fn has_lag4(&self) -> bool {
        self.root_variant.is_some()
    }

    #[inline]
    const fn feature_prefix_len(&self) -> usize {
        if self.has_lag4() { self.input_dim - LAG4_DIM } else { self.input_dim }
    }

    #[inline]
    #[must_use]
    pub const fn mode(&self) -> EnsembleCombineMode {
        self.mode
    }

    #[inline]
    pub fn set_mode(&mut self, mode: EnsembleCombineMode) {
        self.mode = mode;
    }

    #[inline]
    #[must_use]
    pub fn member(&self, index: usize) -> Option<&FpinstModel> {
        self.members.get(index)
    }

    #[inline]
    #[must_use]
    pub fn members(&self) -> &[FpinstModel] {
        &self.members
    }

    /// Zero-allocation causal evaluation extracting features **once** via
    /// `state.feat_state` and combining all member predictions according to
    /// [`Self::mode`].
    ///
    /// Returns `None` for non-causal schemas such as `FPINST04` (`18d`).
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub fn eval_causal_raw(
        &self,
        state: &mut FpinstEnsembleState,
        kin18: &[f32; KIN_BASE_DIM],
        hips_pos: [f32; 3],
        leg_len: f32,
        dt: f32,
        style: &StyleVector,
        scratch: &mut MlpScratch,
    ) -> Option<([f32; FPINST04_POSE_OUT], PhaseContactAux)> {
        let variant = self.root_variant?;
        let mut feat_buf = [0.0f32; FPINST08_IN];
        let in_dim = state.feat_state.push_frame(variant, kin18, hips_pos, leg_len, dt, &mut feat_buf)?;
        debug_assert_eq!(in_dim, self.input_dim);
        Some(self.eval_members_with_buf(&mut feat_buf, state, style, scratch))
    }

    /// Zero-allocation evaluation from a caller-provided raw feature slice of
    /// length `>= self.input_dim()`.
    ///
    /// - For causal `lag4` schemas (`FPINST05..08` / `FPINST5H..8H`), only the
    ///   kinematic prefix `input[..in_dim - 4]` is read; the trailing `4`
    ///   `lag4` entries are filled from `state.member_lags[k]` (in
    ///   [`EnsembleCombineMode::IndepLogit`]) or `state.shared_lag` (in
    ///   `Closed*` modes).
    /// - For non-causal schemas (`FPINST04`, `18d`), all `in_dim` kinematic
    ///   inputs are preserved verbatim with no `lag4` injection.
    ///
    /// Returns `None` if `input` is shorter than `self.input_dim()`.
    #[inline]
    pub fn eval_raw_slice(
        &self,
        state: &mut FpinstEnsembleState,
        input: &[f32],
        style: &StyleVector,
        scratch: &mut MlpScratch,
    ) -> Option<([f32; FPINST04_POSE_OUT], PhaseContactAux)> {
        let in_dim = self.input_dim;
        if input.len() < in_dim {
            return None;
        }
        let prefix_len = self.feature_prefix_len();
        let mut feat_buf = [0.0f32; FPINST08_IN];
        feat_buf[..prefix_len].copy_from_slice(&input[..prefix_len]);
        Some(self.eval_members_with_buf(&mut feat_buf, state, style, scratch))
    }

    #[inline]
    fn eval_members_with_buf(
        &self,
        feat_buf: &mut [f32; FPINST08_IN],
        state: &mut FpinstEnsembleState,
        style: &StyleVector,
        scratch: &mut MlpScratch,
    ) -> ([f32; FPINST04_POSE_OUT], PhaseContactAux) {
        let in_dim = self.input_dim;
        let has_lag4 = self.has_lag4();
        let prefix_len = self.feature_prefix_len();
        let closed = self.mode.is_closed();
        let use_prob = self.mode.is_prob();

        let mut pose_acc = [0.0f32; FPINST04_POSE_OUT];
        let mut sin_acc = 0.0f32;
        let mut cos_acc = 0.0f32;
        let mut logit_acc = [0.0f32; 2];
        let mut prob_acc = [0.0f32; 2];
        let mut s0_ref = (0.0f32, 1.0f32);
        let mut fused = [0.0f32; FPINST04_FUSED_OUT];

        for (k, model) in self.members.iter().enumerate() {
            if has_lag4 {
                let lag = if closed { state.shared_lag } else { state.member_lags[k] };
                feat_buf[prefix_len..in_dim].copy_from_slice(&lag);
            }
            model.mlp().eval_conditioned_into(&feat_buf[..in_dim], style, scratch, &mut fused);

            let (sn_k, cs_k) =
                normalize_phase_pair(fused[FPINST04_POSE_OUT], fused[FPINST04_POSE_OUT + 1]);
            let lg_l = fused[FPINST04_POSE_OUT + 2];
            let lg_r = fused[FPINST04_POSE_OUT + 3];
            let pr_l = stable_sigmoid(lg_l);
            let pr_r = stable_sigmoid(lg_r);

            if k == 0 {
                s0_ref = (sn_k, cs_k);
                // Direct copy keeps single-member parity bit-exact on frame 0.
                pose_acc.copy_from_slice(&fused[..FPINST04_POSE_OUT]);
            } else {
                for (dst, &src) in pose_acc.iter_mut().zip(&fused[..FPINST04_POSE_OUT]) {
                    *dst += src;
                }
            }

            sin_acc += sn_k;
            cos_acc += cs_k;
            logit_acc[0] += lg_l;
            logit_acc[1] += lg_r;
            prob_acc[0] += pr_l;
            prob_acc[1] += pr_r;

            if has_lag4 && !closed {
                state.member_lags[k] = [sn_k, cs_k, pr_l, pr_r];
            }
        }

        let aux = combine_aux(
            self.members.len(),
            &mut pose_acc,
            sin_acc,
            cos_acc,
            logit_acc,
            prob_acc,
            s0_ref,
            use_prob,
        );

        let combined_lag =
            [aux.sin_phase, aux.cos_phase, aux.left_foot_contact, aux.right_foot_contact];
        state.shared_lag = combined_lag;
        state.feat_state.update_lag_aux(&aux);

        (pose_acc, aux)
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn combine_aux(
    count: usize,
    pose_acc: &mut [f32; FPINST04_POSE_OUT],
    sin_acc: f32,
    cos_acc: f32,
    logit_acc: [f32; 2],
    prob_acc: [f32; 2],
    s0_ref: (f32, f32),
    use_prob: bool,
) -> PhaseContactAux {
    if count == 1 {
        let (lc, rc) = if use_prob {
            (prob_acc[0], prob_acc[1])
        } else {
            (stable_sigmoid(logit_acc[0]), stable_sigmoid(logit_acc[1]))
        };
        return PhaseContactAux {
            sin_phase: s0_ref.0,
            cos_phase: s0_ref.1,
            left_foot_contact: lc,
            right_foot_contact: rc,
        };
    }

    let inv_n = 1.0 / (count as f32);
    for p in pose_acc.iter_mut() {
        *p *= inv_n;
    }

    let sr_m = sin_acc * inv_n;
    let cr_m = cos_acc * inv_n;
    let norm = sr_m.hypot(cr_m);
    let (sin_phase, cos_phase) = if norm.is_finite() && norm > COMBINED_PHASE_NORM_FLOOR {
        (sr_m / norm, cr_m / norm)
    } else {
        s0_ref
    };

    let (left_foot_contact, right_foot_contact) = if use_prob {
        (prob_acc[0] * inv_n, prob_acc[1] * inv_n)
    } else {
        (stable_sigmoid(logit_acc[0] * inv_n), stable_sigmoid(logit_acc[1] * inv_n))
    };

    PhaseContactAux { sin_phase, cos_phase, left_foot_contact, right_foot_contact }
}

/// Zero-allocation end-to-end causal ensemble step mirroring
/// [`crate::flow_engine::eval_fpinst_causal`].
///
/// Extracts causal kinematic features **once** via `state.feat_state`, evaluates
/// all `1..=8` ensemble members, combines pose/phase/contact using
/// `ensemble.mode()` (default [`EnsembleCombineMode::IndepLogit`]), and drives
/// [`FlowEngine`] through the exact same pose-decode, hysteresis, angular-velocity,
/// inertializer, and higher-tier composition path as single-model inference.
///
/// Returns `None` for non-causal schemas such as `FPINST04` (`18d`).
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn eval_fpinst_ensemble_causal(
    engine: &mut FlowEngine,
    ensemble: &FpinstEnsemble,
    state: &mut FpinstEnsembleState,
    kin18: &[f32; KIN_BASE_DIM],
    hips_pos: [f32; 3],
    leg_len: f32,
    style: &StyleVector,
    freq_hz: f32,
    dt: f32,
    joint_map: &SkeletonJointMap,
    scratch: &mut MlpScratch,
    hysteresis: &mut ContactHysteresis,
    bus: &FlowBus,
    out: &mut PoseFrame,
    events: &mut EventSink,
) -> Option<(PhaseContactAux, [bool; 2])> {
    let (pose, aux) = ensemble.eval_causal_raw(state, kin18, hips_pos, leg_len, dt, style, scratch)?;
    Some(engine.step_fpinst_pose_aux_into(
        &pose, aux, freq_hz, dt, joint_map, hysteresis, bus, out, events,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::flow_engine::features::{eval_fpinst_causal, pack_kin18};
    use crate::flow_engine::flat_mlp::{
        FPINST04_AUX_OUT, FPINST04_IN, FPINST04_MAGIC, FPINST04_TILE_ALIGN, FPINST04_VERSION,
        FPINST06_IN, FPINST06_MAGIC, FPINST07_IN, FPINST07_MAGIC, FPINST08_MAGIC,
    };
    use bevy_math::{Quat, Vec3};
    use std::path::Path;
    use std::time::Instant;

    fn next_f32(state: &mut u64) -> f32 {
        *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = *state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        ((z >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0
    }

    fn build_synth_fpinst(magic: &[u8; 8], in_dim: usize, hidden: usize, meta_json: &str, seed: u64) -> FpinstModel {
        let mut rng = seed;
        let sizes = [in_dim, hidden, FPINST04_FUSED_OUT];
        let mut buf = Vec::new();
        buf.extend_from_slice(magic);
        buf.extend_from_slice(&FPINST04_VERSION.to_le_bytes());
        // flags = FLAG_PHASE_CONTACT_AUX (bit 1), no adapters, f32 payload.
        buf.extend_from_slice(&2u32.to_le_bytes());
        buf.extend_from_slice(&(sizes.len() as u32).to_le_bytes());
        for s in sizes {
            buf.extend_from_slice(&(s as u32).to_le_bytes());
        }
        buf.extend_from_slice(&(FPINST04_POSE_OUT as u32).to_le_bytes());
        buf.extend_from_slice(&(FPINST04_AUX_OUT as u32).to_le_bytes());
        let tile_pad = FPINST04_FUSED_OUT.div_ceil(FPINST04_TILE_ALIGN) * FPINST04_TILE_ALIGN;
        buf.extend_from_slice(&(tile_pad as u32).to_le_bytes());
        let src = b"ensemble-unit-test";
        buf.extend_from_slice(&(src.len() as u32).to_le_bytes());
        buf.extend_from_slice(src);
        buf.extend_from_slice(&(meta_json.len() as u32).to_le_bytes());
        buf.extend_from_slice(meta_json.as_bytes());
        // mean, scale
        for _ in 0..in_dim {
            buf.extend_from_slice(&0.0f32.to_le_bytes());
        }
        for _ in 0..in_dim {
            buf.extend_from_slice(&1.0f32.to_le_bytes());
        }
        for pair in sizes.windows(2) {
            let (li, lo) = (pair[0], pair[1]);
            for _ in 0..(lo * li) {
                let w = next_f32(&mut rng) * 0.12;
                buf.extend_from_slice(&w.to_le_bytes());
            }
            for _ in 0..lo {
                let b = next_f32(&mut rng) * 0.35;
                buf.extend_from_slice(&b.to_le_bytes());
            }
        }
        FpinstModel::from_bytes(&buf).expect("valid synth fpinst")
    }

    fn test_joint_map() -> SkeletonJointMap {
        SkeletonJointMap {
            joints: core::array::from_fn(|k| Some(k + 1)),
            root: Some(0),
        }
    }

    #[test]
    fn rejects_empty_too_many_and_mismatched_members() {
        let meta = r#"{"phase_contact_aux":true}"#;
        let m08 = build_synth_fpinst(FPINST08_MAGIC, FPINST08_IN, 16, meta, 1);
        let m06 = build_synth_fpinst(FPINST06_MAGIC, FPINST06_IN, 16, meta, 2);
        let m04 = build_synth_fpinst(FPINST04_MAGIC, FPINST04_IN, 16, meta, 3);
        let m07_v1 = build_synth_fpinst(
            FPINST07_MAGIC,
            FPINST07_IN,
            16,
            r#"{"phase_contact_aux":true,"root_variant":"v1"}"#,
            4,
        );
        let m07_v2 = build_synth_fpinst(
            FPINST07_MAGIC,
            FPINST07_IN,
            16,
            r#"{"phase_contact_aux":true,"root_variant":"v2"}"#,
            5,
        );

        assert_eq!(
            FpinstEnsemble::new(Vec::new(), EnsembleCombineMode::IndepLogit).unwrap_err(),
            EnsembleError::Empty
        );

        let too_many = (0..=MAX_ENSEMBLE_MEMBERS).map(|_| m08.clone()).collect();
        assert_eq!(
            FpinstEnsemble::new(too_many, EnsembleCombineMode::IndepLogit).unwrap_err(),
            EnsembleError::TooManyMembers(MAX_ENSEMBLE_MEMBERS + 1)
        );

        assert_eq!(
            FpinstEnsemble::new(vec![m08.clone(), m06], EnsembleCombineMode::IndepLogit).unwrap_err(),
            EnsembleError::InputDimMismatch {
                index: 1,
                expected: FPINST08_IN,
                actual: FPINST06_IN,
            }
        );

        assert_eq!(
            FpinstEnsemble::new(vec![m08.clone(), m04.clone()], EnsembleCombineMode::IndepLogit)
                .unwrap_err(),
            EnsembleError::InputDimMismatch {
                index: 1,
                expected: FPINST08_IN,
                actual: FPINST04_IN,
            }
        );

        assert_eq!(
            FpinstEnsemble::new(vec![m07_v1, m07_v2], EnsembleCombineMode::IndepLogit).unwrap_err(),
            EnsembleError::RootVariantMismatch {
                index: 1,
                expected: Some(RootVariant::V1),
                actual: Some(RootVariant::V2),
            }
        );

        // FPINST04 ensemble constructs cleanly for raw eval, but causal eval returns None.
        let ens04 = FpinstEnsemble::new(vec![m04], EnsembleCombineMode::IndepLogit).unwrap();
        assert_eq!(ens04.root_variant(), None);
        let mut st = FpinstEnsembleState::new();
        let mut scratch = MlpScratch::new();
        assert!(
            ens04
                .eval_causal_raw(
                    &mut st,
                    &[0.1; KIN_BASE_DIM],
                    [0.0, 0.9, 0.0],
                    0.84,
                    1.0 / 30.0,
                    &StyleVector::default(),
                    &mut scratch
                )
                .is_none()
        );
        // Short slice returns None cleanly.
        assert!(ens04.eval_raw_slice(&mut st, &[0.0; 4], &StyleVector::default(), &mut scratch).is_none());
        // Valid 18d raw slice succeeds.
        assert!(
            ens04
                .eval_raw_slice(&mut st, &[0.1; FPINST04_IN], &StyleVector::default(), &mut scratch)
                .is_some()
        );

        // 8-member ensemble succeeds (supports future CT39 5-member and up to 8).
        let eight = (0..MAX_ENSEMBLE_MEMBERS).map(|_| m08.clone()).collect();
        let ens8 = FpinstEnsemble::new(eight, EnsembleCombineMode::IndepLogit).unwrap();
        assert_eq!(ens8.len(), MAX_ENSEMBLE_MEMBERS);
        assert!(ens8.has_lag4());
    }

    #[test]
    fn fpinst04_raw_eval_preserves_all_18_inputs_without_lag_injection() {
        let meta = r#"{"phase_contact_aux":true}"#;
        let m1 = build_synth_fpinst(FPINST04_MAGIC, FPINST04_IN, 24, meta, 701);
        let m2 = build_synth_fpinst(FPINST04_MAGIC, FPINST04_IN, 24, meta, 702);
        let m3 = build_synth_fpinst(FPINST04_MAGIC, FPINST04_IN, 24, meta, 703);
        let style = StyleVector::default();
        let mut scratch_ref = MlpScratch::new();
        let mut scratch_ens = MlpScratch::new();

        // Distinct values on inputs 14..18 (final head coord + hip-local +Y).
        let frames: [[f32; FPINST04_IN]; 3] = [
            core::array::from_fn(|i| if i >= 14 { 3.5 + (i as f32) } else { (i as f32) * 0.07 }),
            core::array::from_fn(|i| if i >= 14 { -4.25 + (i as f32) * 0.5 } else { -(i as f32) * 0.05 }),
            core::array::from_fn(|i| if i >= 14 { 7.0 - (i as f32) * 0.25 } else { (i as f32) * 0.03 }),
        ];

        let poison_lag = [0.6f32, 0.8f32, 0.99f32, 0.01f32];
        for mode in [
            EnsembleCombineMode::IndepLogit,
            EnsembleCombineMode::ClosedLogit,
            EnsembleCombineMode::ClosedProb,
        ] {
            let ens1 = FpinstEnsemble::new(vec![m1.clone()], mode).unwrap();
            assert!(!ens1.has_lag4());
            let mut st = FpinstEnsembleState::new();
            st.set_lag4(poison_lag);

            for (t, inp) in frames.iter().enumerate() {
                let (p_ref, a_ref) = m1.eval_pose_and_aux_slice(inp, &style, &mut scratch_ref);
                let (p_ens, a_ens) = ens1.eval_raw_slice(&mut st, inp, &style, &mut scratch_ens).unwrap();
                for i in 0..FPINST04_POSE_OUT {
                    assert_eq!(
                        p_ref[i].to_bits(),
                        p_ens[i].to_bits(),
                        "FPINST04 mode={mode:?} t={t} pose[{i}] mismatch"
                    );
                }
                assert_eq!(a_ref.sin_phase.to_bits(), a_ens.sin_phase.to_bits());
                assert_eq!(a_ref.cos_phase.to_bits(), a_ens.cos_phase.to_bits());
                assert_eq!(a_ref.left_foot_contact.to_bits(), a_ens.left_foot_contact.to_bits());
                assert_eq!(a_ref.right_foot_contact.to_bits(), a_ens.right_foot_contact.to_bits());
                // Non-lag4 schema must not mutate per-member lag buffers.
                assert_eq!(st.member_lag(0), Some(poison_lag));
            }

            // Verify 3-member FPINST04 preserves inputs 14..18 and matches direct combine.
            let models = [&m1, &m2, &m3];
            let ens3 = FpinstEnsemble::new(vec![m1.clone(), m2.clone(), m3.clone()], mode).unwrap();
            assert!(!ens3.has_lag4());
            let mut st3 = FpinstEnsembleState::new();
            st3.set_lag4(poison_lag);
            for (t, inp) in frames.iter().enumerate() {
                let (p_ens, a_ens) = ens3.eval_raw_slice(&mut st3, inp, &style, &mut scratch_ens).unwrap();
                let mut p_acc = [0.0f32; FPINST04_POSE_OUT];
                let mut s_acc = (0.0f32, 0.0f32);
                let mut lg_acc = [0.0f32; 2];
                let mut pr_acc = [0.0f32; 2];
                let mut s0 = (0.0f32, 1.0f32);
                for (k, m) in models.iter().enumerate() {
                    let mut fused = [0.0f32; FPINST04_FUSED_OUT];
                    m.mlp().eval_conditioned_into(inp, &style, &mut scratch_ref, &mut fused);
                    let (snk, csk) = normalize_phase_pair(fused[132], fused[133]);
                    if k == 0 {
                        s0 = (snk, csk);
                    }
                    for i in 0..FPINST04_POSE_OUT {
                        p_acc[i] += fused[i];
                    }
                    s_acc.0 += snk;
                    s_acc.1 += csk;
                    lg_acc[0] += fused[134];
                    lg_acc[1] += fused[135];
                    pr_acc[0] += stable_sigmoid(fused[134]);
                    pr_acc[1] += stable_sigmoid(fused[135]);
                }
                let inv = 1.0 / 3.0;
                for i in 0..FPINST04_POSE_OUT {
                    assert!(
                        (p_acc[i] * inv - p_ens[i]).abs() < 1e-6,
                        "FPINST04 3m mode={mode:?} t={t} pose[{i}] mismatch"
                    );
                }
                let (sr, cr) = (s_acc.0 * inv, s_acc.1 * inv);
                let n = sr.hypot(cr);
                let (snm, csm) = if n > COMBINED_PHASE_NORM_FLOOR { (sr / n, cr / n) } else { s0 };
                let (lc, rc) = if mode.is_prob() {
                    (pr_acc[0] * inv, pr_acc[1] * inv)
                } else {
                    (stable_sigmoid(lg_acc[0] * inv), stable_sigmoid(lg_acc[1] * inv))
                };
                assert!((snm - a_ens.sin_phase).abs() < 1e-6);
                assert!((csm - a_ens.cos_phase).abs() < 1e-6);
                assert!((lc - a_ens.left_foot_contact).abs() < 1e-6);
                assert!((rc - a_ens.right_foot_contact).abs() < 1e-6);
                assert_eq!(st3.member_lag(0), Some(poison_lag));
                assert_eq!(st3.member_lag(2), Some(poison_lag));
            }
        }
    }

    #[test]
    fn single_member_matches_direct_model_exact_and_causal_rollout() {
        let meta = r#"{"phase_contact_aux":true}"#;
        let model = build_synth_fpinst(FPINST08_MAGIC, FPINST08_IN, 32, meta, 42);
        let ens = FpinstEnsemble::new(vec![model.clone()], EnsembleCombineMode::IndepLogit).unwrap();

        let style = StyleVector::default();
        let jmap = test_joint_map();
        let bus = FlowBus::default();
        let mut scratch_a = MlpScratch::new();
        let mut scratch_b = MlpScratch::new();
        let mut eng_a = FlowEngine::new(28);
        let mut eng_b = FlowEngine::new(28);
        let mut feat_a = CausalFeatureState::new();
        let mut state_b = FpinstEnsembleState::new();
        let mut hyst_a = ContactHysteresis::default();
        let mut hyst_b = ContactHysteresis::default();
        let mut pose_a = PoseFrame::new(28);
        let mut pose_b = PoseFrame::new(28);
        let mut ev_a = EventSink::new();
        let mut ev_b = EventSink::new();

        // Direct raw frame-0 parity is bit-exact 0.0.
        let mut raw_in = [0.0f32; FPINST08_IN];
        let mut feat_tmp = CausalFeatureState::new();
        feat_tmp.push_frame(RootVariant::U20, &[0.2; KIN_BASE_DIM], [0.0, 0.9, 0.0], 0.84, 1.0 / 30.0, &mut raw_in).unwrap();
        let (p_ref, a_ref) = model.eval_pose_and_aux_slice(&raw_in, &style, &mut scratch_a);
        let mut st_tmp = FpinstEnsembleState::new();
        let (p_ens, a_ens) = ens.eval_raw_slice(&mut st_tmp, &raw_in, &style, &mut scratch_b).unwrap();
        for i in 0..FPINST04_POSE_OUT {
            assert_eq!(p_ref[i].to_bits(), p_ens[i].to_bits(), "pose[{i}] frame-0 bit mismatch");
        }
        assert_eq!(a_ref.sin_phase.to_bits(), a_ens.sin_phase.to_bits());
        assert_eq!(a_ref.cos_phase.to_bits(), a_ens.cos_phase.to_bits());
        assert_eq!(a_ref.left_foot_contact.to_bits(), a_ens.left_foot_contact.to_bits());
        assert_eq!(a_ref.right_foot_contact.to_bits(), a_ens.right_foot_contact.to_bits());

        // 30-frame end-to-end causal rollout parity against eval_fpinst_causal.
        let mut max_aux_err = 0.0f32;
        for t in 0..30 {
            let phase = (t as f32) * 0.23;
            let hips = Vec3::new(0.05 * phase.sin(), 0.92 + 0.03 * phase.cos(), t as f32 * 0.04);
            let kin = pack_kin18(
                hips,
                Quat::IDENTITY,
                [
                    hips + Vec3::new(0.25, 0.0, 0.12),
                    hips + Vec3::new(-0.25, 0.0, -0.12),
                    Vec3::new(0.1, 0.02, hips.z + 0.2 * phase.sin()),
                    Vec3::new(-0.1, 0.02, hips.z - 0.2 * phase.sin()),
                    hips + Vec3::new(0.0, 0.72, 0.0),
                ],
                0.84,
            );
            let (aa, la) = eval_fpinst_causal(
                &mut eng_a,
                &model,
                &mut feat_a,
                &kin,
                hips.to_array(),
                0.84,
                &style,
                1.5,
                1.0 / 30.0,
                &jmap,
                &mut scratch_a,
                &mut hyst_a,
                &bus,
                &mut pose_a,
                &mut ev_a,
            )
            .unwrap();
            let (ab, lb) = eval_fpinst_ensemble_causal(
                &mut eng_b,
                &ens,
                &mut state_b,
                &kin,
                hips.to_array(),
                0.84,
                &style,
                1.5,
                1.0 / 30.0,
                &jmap,
                &mut scratch_b,
                &mut hyst_b,
                &bus,
                &mut pose_b,
                &mut ev_b,
            )
            .unwrap();
            assert_eq!(la, lb);
            max_aux_err = max_aux_err
                .max((aa.sin_phase - ab.sin_phase).abs())
                .max((aa.cos_phase - ab.cos_phase).abs())
                .max((aa.left_foot_contact - ab.left_foot_contact).abs())
                .max((aa.right_foot_contact - ab.right_foot_contact).abs());
            assert!(max_aux_err < 1e-6, "t={t} aux drift {max_aux_err}");
            for j in 1..=22 {
                let d = (pose_a.rot[j] - pose_b.rot[j]).length();
                assert!(d < 1e-5, "t={t} joint {j} rot diff {d}");
            }
        }
    }

    #[test]
    fn combine_modes_match_ct38_reference_and_phase_fallback() {
        let meta = r#"{"phase_contact_aux":true}"#;
        let m1 = build_synth_fpinst(FPINST08_MAGIC, FPINST08_IN, 24, meta, 101);
        let m2 = build_synth_fpinst(FPINST08_MAGIC, FPINST08_IN, 24, meta, 202);
        let m3 = build_synth_fpinst(FPINST08_MAGIC, FPINST08_IN, 24, meta, 303);
        let models = [m1.clone(), m2.clone(), m3.clone()];
        let style = StyleVector::default();

        for mode in [
            EnsembleCombineMode::IndepLogit,
            EnsembleCombineMode::ClosedLogit,
            EnsembleCombineMode::ClosedProb,
        ] {
            let ens = FpinstEnsemble::new(models.to_vec(), mode).unwrap();
            let mut st_ens = FpinstEnsembleState::new();
            let mut feat_ref = CausalFeatureState::new();
            let mut lags_ref = [DEFAULT_INIT_LAG4; 3];
            let mut shared_ref = DEFAULT_INIT_LAG4;
            let mut scratch = MlpScratch::new();
            let mut max_err = 0.0f32;

            for t in 0..40 {
                let phase = (t as f32) * 0.19;
                let hips = [0.1 * phase.cos(), 0.9 + 0.05 * phase.sin(), t as f32 * 0.03];
                let kin = core::array::from_fn(|i| ((t * 7 + i) as f32 * 0.11).sin() * 0.4);

                let (p_ens, a_ens) = ens
                    .eval_causal_raw(&mut st_ens, &kin, hips, 0.85, 1.0 / 30.0, &style, &mut scratch)
                    .unwrap();

                let mut base_in = [0.0f32; FPINST08_IN];
                feat_ref.push_frame(RootVariant::U20, &kin, hips, 0.85, 1.0 / 30.0, &mut base_in).unwrap();

                let mut p_acc = [0.0f32; FPINST04_POSE_OUT];
                let mut s_acc = (0.0f32, 0.0f32);
                let mut lg_acc = [0.0f32; 2];
                let mut pr_acc = [0.0f32; 2];
                let mut s0 = (0.0f32, 1.0f32);
                for (k, m) in models.iter().enumerate() {
                    let mut mk_in = base_in;
                    mk_in[FPINST08_IN - 4..].copy_from_slice(if mode.is_closed() {
                        &shared_ref
                    } else {
                        &lags_ref[k]
                    });
                    let mut fused = [0.0f32; FPINST04_FUSED_OUT];
                    m.mlp().eval_conditioned_into(&mk_in, &style, &mut scratch, &mut fused);
                    let (snk, csk) = normalize_phase_pair(fused[132], fused[133]);
                    let (cpl, cpr) = (stable_sigmoid(fused[134]), stable_sigmoid(fused[135]));
                    if k == 0 {
                        s0 = (snk, csk);
                    }
                    for i in 0..FPINST04_POSE_OUT {
                        p_acc[i] += fused[i];
                    }
                    s_acc.0 += snk;
                    s_acc.1 += csk;
                    lg_acc[0] += fused[134];
                    lg_acc[1] += fused[135];
                    pr_acc[0] += cpl;
                    pr_acc[1] += cpr;
                    if !mode.is_closed() {
                        lags_ref[k] = [snk, csk, cpl, cpr];
                    }
                }
                let inv = 1.0 / 3.0;
                for v in &mut p_acc {
                    *v *= inv;
                }
                for i in 0..FPINST04_POSE_OUT {
                    max_err = max_err.max((p_acc[i] - p_ens[i]).abs());
                }
                let (sr, cr) = (s_acc.0 * inv, s_acc.1 * inv);
                let n = sr.hypot(cr);
                let (snm, csm) = if n > 1e-4 { (sr / n, cr / n) } else { s0 };
                let (lc, rc) = if mode.is_prob() {
                    (pr_acc[0] * inv, pr_acc[1] * inv)
                } else {
                    (stable_sigmoid(lg_acc[0] * inv), stable_sigmoid(lg_acc[1] * inv))
                };
                shared_ref = [snm, csm, lc, rc];

                max_err = max_err
                    .max((snm - a_ens.sin_phase).abs())
                    .max((csm - a_ens.cos_phase).abs())
                    .max((lc - a_ens.left_foot_contact).abs())
                    .max((rc - a_ens.right_foot_contact).abs());
                assert!(max_err < 1e-6, "mode={mode:?} t={t} err={max_err}");
            }
        }

        // Phase cancellation fallback: opposite unit phases cancel -> falls back to s0_ref.
        let mut p_acc = [0.0f32; FPINST04_POSE_OUT];
        let aux_cancel = combine_aux(2, &mut p_acc, 0.0, 0.0, [2.0, -2.0], [0.9, 0.1], (0.6, 0.8), false);
        assert_eq!(aux_cancel.sin_phase, 0.6);
        assert_eq!(aux_cancel.cos_phase, 0.8);
        assert!((aux_cancel.left_foot_contact - stable_sigmoid(1.0)).abs() < 1e-6);
        assert!((aux_cancel.right_foot_contact - stable_sigmoid(-1.0)).abs() < 1e-6);
    }

    #[test]
    fn strict_causality_determinism_and_reset() {
        const T: usize = 40;
        let meta = r#"{"phase_contact_aux":true}"#;
        let ens = FpinstEnsemble::new(
            vec![
                build_synth_fpinst(FPINST08_MAGIC, FPINST08_IN, 20, meta, 11),
                build_synth_fpinst(FPINST08_MAGIC, FPINST08_IN, 20, meta, 22),
                build_synth_fpinst(FPINST08_MAGIC, FPINST08_IN, 20, meta, 33),
            ],
            EnsembleCombineMode::IndepLogit,
        )
        .unwrap();

        let style = StyleVector::default();
        let mut scratch = MlpScratch::new();
        let mut rng = 0x517C_C1B7_2722_0A95u64;
        let mut kin = [[0.0f32; KIN_BASE_DIM]; T];
        let mut hips = [[0.0f32; 3]; T];
        for t in 0..T {
            for c in &mut kin[t] {
                *c = next_f32(&mut rng) * 0.4;
            }
            hips[t] = [0.1 * (t as f32 * 0.1).sin(), 0.92, t as f32 * 0.03];
        }
        let mut kin_fut = kin;
        let mut hips_fut = hips;
        for t in 20..T {
            for c in &mut kin_fut[t] {
                *c += 3.0;
            }
            hips_fut[t][1] += 2.0;
        }

        let seed = [0.0f32, 1.0, 0.5, 0.5];
        let mut s1 = FpinstEnsembleState::new();
        let mut s2 = FpinstEnsembleState::new();
        s1.set_lag4(seed);
        s2.set_lag4(seed);
        assert_eq!(s1.member_lag(0), Some(seed));
        assert_eq!(s1.member_lag(2), Some(seed));
        assert_eq!(s1.shared_lag(), seed);

        let mut diverged_after_20 = false;
        for t in 0..T {
            let (p1, a1) = ens.eval_causal_raw(&mut s1, &kin[t], hips[t], 0.85, 1.0 / 30.0, &style, &mut scratch).unwrap();
            let (p2, a2) = ens.eval_causal_raw(&mut s2, &kin_fut[t], hips_fut[t], 0.85, 1.0 / 30.0, &style, &mut scratch).unwrap();
            if t < 20 {
                for i in 0..FPINST04_POSE_OUT {
                    assert_eq!(p1[i].to_bits(), p2[i].to_bits());
                }
                assert_eq!(a1.sin_phase.to_bits(), a2.sin_phase.to_bits());
                assert_eq!(a1.cos_phase.to_bits(), a2.cos_phase.to_bits());
                assert_eq!(a1.left_foot_contact.to_bits(), a2.left_foot_contact.to_bits());
                assert_eq!(a1.right_foot_contact.to_bits(), a2.right_foot_contact.to_bits());
            } else if p1 != p2 || a1 != a2 {
                diverged_after_20 = true;
            }
        }
        assert!(diverged_after_20);

        s1.reset();
        assert!(!s1.feat_state.is_initialized());
        assert_eq!(s1.shared_lag(), DEFAULT_INIT_LAG4);
        assert_eq!(s1.member_lag(0), Some(DEFAULT_INIT_LAG4));
        assert_eq!(s1.member_lag(2), Some(DEFAULT_INIT_LAG4));
    }

    #[test]
    fn real_ct35_ct36_ct37_ensemble_and_bench() {
        const PATHS: [&str; 3] = [
            "/Users/xmacbookm5/Projects/_artifacts/foreplay/instinct-ct35/ct35_a_fpinst08_5l_ph_fresh.fpinst08_f16",
            "/Users/xmacbookm5/Projects/_artifacts/foreplay/instinct-ct36/ct36_a_fpinst08_5l_ph32.fpinst08_f16",
            "/Users/xmacbookm5/Projects/_artifacts/foreplay/instinct-ct37/ct37_a_fpinst08_5l_plain_mid.fpinst08_f16",
        ];
        if !PATHS.iter().all(|p| Path::new(p).exists()) {
            println!("[skip] real CT35/36/37 f16 artifacts absent on this host");
            return;
        }

        let mut total_bytes = 0usize;
        let mut models = Vec::with_capacity(3);
        for p in PATHS {
            let bytes = std::fs::read(p).expect("read fpinst08_f16");
            total_bytes += bytes.len();
            models.push(FpinstModel::from_bytes(&bytes).expect("parse fpinst08_f16"));
        }
        assert_eq!(total_bytes, 7_149_706);

        let ens_indep =
            FpinstEnsemble::new(models.clone(), EnsembleCombineMode::IndepLogit).unwrap();
        let ens_closed_l =
            FpinstEnsemble::new(models.clone(), EnsembleCombineMode::ClosedLogit).unwrap();
        let ens_closed_p =
            FpinstEnsemble::new(models.clone(), EnsembleCombineMode::ClosedProb).unwrap();
        assert_eq!(ens_indep.input_dim(), FPINST08_IN);
        assert_eq!(ens_indep.output_dim(), FPINST04_FUSED_OUT);
        assert_eq!(ens_indep.root_variant(), Some(RootVariant::U20));

        let style = StyleVector::default();
        let jmap = test_joint_map();
        let bus = FlowBus::default();
        let mut scratch = MlpScratch::new();
        let mut eng = FlowEngine::new(28);
        let mut st_i = FpinstEnsembleState::new();
        let mut st_cl = FpinstEnsembleState::new();
        let mut st_cp = FpinstEnsembleState::new();
        let mut hyst = ContactHysteresis::default();
        let mut pose = PoseFrame::new(28);
        let mut events = EventSink::new();

        // Reference standalone check for IndepLogit over 60 frames.
        let mut ref_feat = CausalFeatureState::new();
        let mut ref_lags = [DEFAULT_INIT_LAG4; 3];
        let mut max_ref_err = 0.0f32;
        let mut modes_differ = false;

        for t in 0..60 {
            let phase = (t as f32) * 0.21;
            let hips = Vec3::new(0.0, 0.92 + 0.04 * phase.sin(), (t as f32) * 0.045);
            let tips = [
                hips + Vec3::new(0.28, 0.05, 0.15 + 0.15 * phase.sin()),
                hips + Vec3::new(-0.28, 0.05, 0.15 - 0.15 * phase.sin()),
                Vec3::new(0.10, (0.12 * phase.sin()).max(0.0), hips.z + 0.25 * phase.cos()),
                Vec3::new(-0.10, (-0.12 * phase.sin()).max(0.0), hips.z - 0.25 * phase.cos()),
                hips + Vec3::new(0.0, 0.72, 0.02),
            ];
            let kin = pack_kin18(hips, Quat::IDENTITY, tips, 0.84);

            let (aux_i, _locks) = eval_fpinst_ensemble_causal(
                &mut eng,
                &ens_indep,
                &mut st_i,
                &kin,
                hips.to_array(),
                0.84,
                &style,
                1.5,
                1.0 / 30.0,
                &jmap,
                &mut scratch,
                &mut hyst,
                &bus,
                &mut pose,
                &mut events,
            )
            .expect("indep_logit step");

            let (_, aux_cl) = ens_closed_l
                .eval_causal_raw(&mut st_cl, &kin, hips.to_array(), 0.84, 1.0 / 30.0, &style, &mut scratch)
                .unwrap();
            let (_, aux_cp) = ens_closed_p
                .eval_causal_raw(&mut st_cp, &kin, hips.to_array(), 0.84, 1.0 / 30.0, &style, &mut scratch)
                .unwrap();

            if (aux_i.left_foot_contact - aux_cp.left_foot_contact).abs() > 1e-6
                || (aux_i.sin_phase - aux_cl.sin_phase).abs() > 1e-6
            {
                modes_differ = true;
            }

            let mut ref_in = [0.0f32; FPINST08_IN];
            ref_feat
                .push_frame(RootVariant::U20, &kin, hips.to_array(), 0.84, 1.0 / 30.0, &mut ref_in)
                .unwrap();
            let mut s_acc = (0.0f32, 0.0f32);
            let mut lg_acc = [0.0f32; 2];
            for (k, m) in models.iter().enumerate() {
                ref_in[FPINST08_IN - 4..].copy_from_slice(&ref_lags[k]);
                let mut fused = [0.0f32; FPINST04_FUSED_OUT];
                m.mlp().eval_conditioned_into(&ref_in, &style, &mut scratch, &mut fused);
                let (sn, cs) = normalize_phase_pair(fused[132], fused[133]);
                let (pl, pr) = (stable_sigmoid(fused[134]), stable_sigmoid(fused[135]));
                s_acc.0 += sn;
                s_acc.1 += cs;
                lg_acc[0] += fused[134];
                lg_acc[1] += fused[135];
                ref_lags[k] = [sn, cs, pl, pr];
            }
            let (sr, cr) = (s_acc.0 / 3.0, s_acc.1 / 3.0);
            let n = sr.hypot(cr);
            let (snm, csm) = (sr / n, cr / n);
            let lc = stable_sigmoid(lg_acc[0] / 3.0);
            let rc = stable_sigmoid(lg_acc[1] / 3.0);
            max_ref_err = max_ref_err
                .max((snm - aux_i.sin_phase).abs())
                .max((csm - aux_i.cos_phase).abs())
                .max((lc - aux_i.left_foot_contact).abs())
                .max((rc - aux_i.right_foot_contact).abs());

            assert!(aux_i.sin_phase.is_finite() && aux_i.cos_phase.is_finite());
            assert!((aux_i.sin_phase.hypot(aux_i.cos_phase) - 1.0).abs() < 1e-4);
            assert!((0.0..=1.0).contains(&aux_i.left_foot_contact));
            assert!((0.0..=1.0).contains(&aux_i.right_foot_contact));
            for j in 1..=22 {
                assert!(pose.rot[j].is_finite(), "t={t} joint {j} non-finite");
                assert!((pose.rot[j].length() - 1.0).abs() < 1e-4, "t={t} joint {j} non-unit");
            }
        }
        assert!(max_ref_err < 1e-6, "CT35/36/37 ref mismatch: {max_ref_err}");
        assert!(modes_differ, "real 3-member models should diverge across combine modes");

        // Benchmarks (Apple M5 host; meaningful under --release).
        const WARMUP: usize = 32;
        const ITERS: usize = 300;
        let kin_bench = pack_kin18(
            Vec3::new(0.0, 0.92, 0.0),
            Quat::IDENTITY,
            [
                Vec3::new(0.28, 0.97, 0.15),
                Vec3::new(-0.28, 0.97, -0.15),
                Vec3::new(0.10, 0.02, 0.20),
                Vec3::new(-0.10, 0.02, -0.20),
                Vec3::new(0.0, 1.64, 0.02),
            ],
            0.84,
        );

        let mut samples_e2e = Vec::with_capacity(ITERS);
        let mut samples_raw = Vec::with_capacity(ITERS);
        let mut samples_single = Vec::with_capacity(ITERS);
        let mut single_feat = CausalFeatureState::new();
        st_i.reset();
        hyst.reset();

        for i in 0..(WARMUP + ITERS) {
            let hp = [0.0, 0.92 + 0.03 * (i as f32 * 0.2).sin(), i as f32 * 0.04];
            let t0 = Instant::now();
            let res = eval_fpinst_ensemble_causal(
                &mut eng,
                &ens_indep,
                core::hint::black_box(&mut st_i),
                core::hint::black_box(&kin_bench),
                core::hint::black_box(hp),
                0.84,
                &style,
                1.5,
                1.0 / 30.0,
                &jmap,
                &mut scratch,
                &mut hyst,
                &bus,
                &mut pose,
                &mut events,
            );
            core::hint::black_box(res);
            let dt_ns = t0.elapsed().as_nanos() as u64;
            if i >= WARMUP {
                samples_e2e.push(dt_ns);
            }
        }

        st_i.reset();
        for i in 0..(WARMUP + ITERS) {
            let hp = [0.0, 0.92 + 0.03 * (i as f32 * 0.2).sin(), i as f32 * 0.04];
            let t0 = Instant::now();
            let res = ens_indep.eval_causal_raw(
                core::hint::black_box(&mut st_i),
                core::hint::black_box(&kin_bench),
                core::hint::black_box(hp),
                0.84,
                1.0 / 30.0,
                &style,
                &mut scratch,
            );
            core::hint::black_box(res);
            let dt_ns = t0.elapsed().as_nanos() as u64;
            if i >= WARMUP {
                samples_raw.push(dt_ns);
            }
        }

        hyst.reset();
        for i in 0..(WARMUP + ITERS) {
            let hp = [0.0, 0.92 + 0.03 * (i as f32 * 0.2).sin(), i as f32 * 0.04];
            let t0 = Instant::now();
            let res = eval_fpinst_causal(
                &mut eng,
                &models[0],
                core::hint::black_box(&mut single_feat),
                core::hint::black_box(&kin_bench),
                core::hint::black_box(hp),
                0.84,
                &style,
                1.5,
                1.0 / 30.0,
                &jmap,
                &mut scratch,
                &mut hyst,
                &bus,
                &mut pose,
                &mut events,
            );
            core::hint::black_box(res);
            let dt_ns = t0.elapsed().as_nanos() as u64;
            if i >= WARMUP {
                samples_single.push(dt_ns);
            }
        }

        samples_e2e.sort_unstable();
        samples_raw.sort_unstable();
        samples_single.sort_unstable();
        let p = |v: &[u64], q: usize| v[(v.len() * q) / 100] as f64 / 1000.0;
        println!(
            "[smoke ct35+36+37 60f] bytes={total_bytes} max_ref_err={max_ref_err:.3e} state_bytes={}B modes_differ={modes_differ}",
            core::mem::size_of::<FpinstEnsembleState>()
        );
        println!(
            "[bench 3-member eval_fpinst_ensemble_causal n={ITERS}] min={:.2}us p50={:.2}us p99={:.2}us",
            samples_e2e[0] as f64 / 1000.0,
            p(&samples_e2e, 50),
            p(&samples_e2e, 99),
        );
        println!(
            "[bench 3-member eval_causal_raw             n={ITERS}] min={:.2}us p50={:.2}us p99={:.2}us",
            samples_raw[0] as f64 / 1000.0,
            p(&samples_raw, 50),
            p(&samples_raw, 99),
        );
        println!(
            "[bench 1-member eval_fpinst_causal          n={ITERS}] min={:.2}us p50={:.2}us p99={:.2}us",
            samples_single[0] as f64 / 1000.0,
            p(&samples_single, 50),
            p(&samples_single, 99),
        );
    }
}
