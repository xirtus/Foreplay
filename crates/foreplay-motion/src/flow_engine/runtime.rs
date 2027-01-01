// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Unified zero-allocation runtime loader and stepper for all fused Instinct
//! FLOW models (`FPINST04..08` / `FPINST5H..8H`, `FPINST09` / `FPINST9H`,
//! `FPINST10` / `FPINSTAH`, and [`FpinstEnsemble`]).
//!
//! All heap allocation happens strictly at load time ([`FpinstRuntime::from_bytes`],
//! [`FpinstRuntime::from_ensemble`], [`FpinstRuntime::from_ensemble_bytes`]) and
//! state initialization ([`FpinstRuntime::new_state`]). Steady-state
//! [`FpinstRuntime::step_causal`] and [`FpinstRuntime::step_raw`] perform zero
//! heap allocations, contain zero panics/unwraps, and reject non-finite outputs
//! before writing caller buffers.

#![forbid(unsafe_code)]

use crate::flow_engine::bus::StyleVector;
use crate::flow_engine::ensemble::{
    EnsembleCombineMode, EnsembleError, FpinstEnsemble, FpinstEnsembleState,
};
use crate::flow_engine::features::{CausalFeatureState, KIN_BASE_DIM, LAG4_DIM, RootVariant};
use crate::flow_engine::flat_mlp::{
    FPINST04_AUX_OUT, FPINST04_POSE_OUT, FPINST08_IN, FlatMlpError, FpinstModel, FpinstSchema,
    MlpScratch, PhaseContactAux,
};
use crate::flow_engine::fpinst_dual::{FpinstDualModel, FpinstDualSchema, FpinstDualState};
use crate::flow_engine::fpinst_gru::{FpinstGruModel, FpinstGruSchema, FpinstGruState};
use core::fmt;

/// Family and binary precision variant held by an [`FpinstRuntime`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FpinstKind {
    /// Single flat FiLM MLP (`FPINST04..08` / `FPINST5H..8H`).
    Flat(FpinstSchema),
    /// Residual GRU + rank-4 FiLM (`FPINST09` / `FPINST9H`).
    Gru(FpinstGruSchema),
    /// Dual-branch residual GRU + FiLM MLP + pose gate (`FPINST10` / `FPINSTAH`).
    Dual(FpinstDualSchema),
    /// Validated N-member [`FpinstModel`] ensemble (`1..=8`).
    Ensemble,
}

impl FpinstKind {
    /// Returns `true` when this runtime uses IEEE-754 binary16 payload weights.
    #[inline]
    #[must_use]
    pub const fn is_f16(self) -> bool {
        match self {
            Self::Flat(s) => s.is_f16(),
            Self::Gru(s) => s.is_f16(),
            Self::Dual(s) => s.is_f16(),
            Self::Ensemble => false,
        }
    }

    /// Returns `true` when this runtime carries recurrent GRU hidden state.
    #[inline]
    #[must_use]
    pub const fn is_recurrent(self) -> bool {
        matches!(self, Self::Gru(_) | Self::Dual(_))
    }
}

/// Borrowed metadata summary for a loaded [`FpinstRuntime`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FpinstMetadata<'a> {
    pub kind: FpinstKind,
    pub in_dim: usize,
    pub pose_out: usize,
    pub aux_out: usize,
    pub sources: &'a str,
    pub metadata_json: &'a str,
    pub ensemble_members: usize,
    pub root_variant: Option<RootVariant>,
}

/// Typed errors returned by [`FpinstRuntime`] loading and stepping.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FpinstRuntimeError {
    /// Input buffer is shorter than the 8-byte magic header.
    TruncatedHeader,
    /// 8-byte magic header does not match any fused `FPINST04..10` / `5H..AH` format.
    UnknownMagic([u8; 8]),
    /// Model payload failed schema or numeric validation.
    Decode(FlatMlpError),
    /// Ensemble member list failed compatibility validation.
    Ensemble(EnsembleError),
    /// Caller passed an [`FpinstRuntimeState`] created for a different [`FpinstKind`].
    StateKindMismatch {
        expected: FpinstKind,
        actual: FpinstKind,
    },
    /// Raw input slice is shorter than the model's `in_dim`.
    InputTooShort { required: usize, actual: usize },
    /// Output slice (`out_pose` or `out_aux`) is shorter than required.
    OutputTooShort {
        buffer: &'static str,
        required: usize,
        actual: usize,
    },
    /// [`FpinstRuntime::step_causal`] was called on a non-causal schema (e.g. `FPINST04` `18d`).
    NonCausalSchema(FpinstKind),
    /// Model produced NaN or Inf in pose or auxiliary outputs; caller buffers were left intact.
    NonFiniteOutput,
}

impl From<FlatMlpError> for FpinstRuntimeError {
    #[inline]
    fn from(err: FlatMlpError) -> Self {
        Self::Decode(err)
    }
}

impl From<EnsembleError> for FpinstRuntimeError {
    #[inline]
    fn from(err: EnsembleError) -> Self {
        Self::Ensemble(err)
    }
}

impl fmt::Display for FpinstRuntimeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TruncatedHeader => f.write_str("FPINST buffer shorter than 8-byte magic header"),
            Self::UnknownMagic(m) => {
                write!(f, "unknown FPINST magic header {:02x?}", m)
            }
            Self::Decode(e) => write!(f, "FPINST decode error: {e}"),
            Self::Ensemble(e) => write!(f, "FPINST ensemble error: {e}"),
            Self::StateKindMismatch { expected, actual } => {
                write!(
                    f,
                    "FpinstRuntimeState mismatch: expected {expected:?}, got {actual:?}"
                )
            }
            Self::InputTooShort { required, actual } => {
                write!(f, "FPINST input too short: required {required}, got {actual}")
            }
            Self::OutputTooShort {
                buffer,
                required,
                actual,
            } => {
                write!(
                    f,
                    "FPINST output buffer '{buffer}' too short: required {required}, got {actual}"
                )
            }
            Self::NonCausalSchema(kind) => {
                write!(
                    f,
                    "FPINST schema {kind:?} does not support step_causal; use step_raw"
                )
            }
            Self::NonFiniteOutput => {
                f.write_str("FPINST model produced non-finite pose or auxiliary output")
            }
        }
    }
}

impl std::error::Error for FpinstRuntimeError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Decode(e) => Some(e),
            Self::Ensemble(e) => Some(e),
            _ => None,
        }
    }
}

#[derive(Clone, Debug)]
enum RuntimeScratch {
    Flat(Box<MlpScratch>),
    Gru(FpinstGruState),
    Dual(FpinstDualState),
    Ensemble {
        state: FpinstEnsembleState,
        scratch: Box<MlpScratch>,
    },
}

/// Pre-allocated mutable state and scratch buffers for [`FpinstRuntime`].
///
/// Construct once via [`FpinstRuntime::new_state`] and reuse every tick for
/// zero steady-state heap allocations. Call [`Self::reset`] on teleports,
/// scene cuts, or character spawns.
#[derive(Clone, Debug)]
pub struct FpinstRuntimeState {
    kind: FpinstKind,
    feat_state: CausalFeatureState,
    feat_buf: [f32; FPINST08_IN],
    inner: RuntimeScratch,
}

impl FpinstRuntimeState {
    /// Allocate state matching `runtime`, initialized to strict cold-start.
    #[must_use]
    pub fn for_runtime(runtime: &FpinstRuntime) -> Self {
        let kind = runtime.kind();
        let inner = match runtime {
            FpinstRuntime::Flat(_) => RuntimeScratch::Flat(Box::new(MlpScratch::new())),
            FpinstRuntime::Gru(m) => RuntimeScratch::Gru(m.new_state()),
            FpinstRuntime::Dual(m) => RuntimeScratch::Dual(m.new_state()),
            FpinstRuntime::Ensemble(_) => RuntimeScratch::Ensemble {
                state: FpinstEnsembleState::new(),
                scratch: Box::new(MlpScratch::new()),
            },
        };
        Self {
            kind,
            feat_state: CausalFeatureState::new(),
            feat_buf: [0.0; FPINST08_IN],
            inner,
        }
    }

    /// Model kind this state was allocated for.
    #[inline]
    #[must_use]
    pub const fn kind(&self) -> FpinstKind {
        self.kind
    }

    /// Reset temporal features, `lag4` feedback, and recurrent GRU hidden states
    /// without allocating or discarding valid FiLM cache entries.
    #[inline]
    pub fn reset(&mut self) {
        self.feat_state.reset();
        self.feat_buf.fill(0.0);
        match &mut self.inner {
            RuntimeScratch::Flat(_) => {}
            RuntimeScratch::Gru(s) => s.reset(),
            RuntimeScratch::Dual(s) => s.reset(),
            RuntimeScratch::Ensemble { state, .. } => state.reset(),
        }
    }

    /// Invalidate cached FiLM `(gamma, beta)` modulation vectors without allocating.
    #[inline]
    pub fn invalidate_style_cache(&mut self) {
        match &mut self.inner {
            RuntimeScratch::Flat(sc) => sc.invalidate_style_cache(),
            RuntimeScratch::Gru(s) => s.invalidate_style_cache(),
            RuntimeScratch::Dual(s) => s.invalidate_style_cache(),
            RuntimeScratch::Ensemble { scratch, .. } => scratch.invalidate_style_cache(),
        }
    }

    /// Override the initial/current autoregressive `lag4` vector
    /// (`[sin_phase, cos_phase, left_contact, right_contact]`).
    #[inline]
    pub fn set_lag4(&mut self, lag: [f32; LAG4_DIM]) {
        self.feat_state.set_lag4(lag);
        if let RuntimeScratch::Ensemble { state, .. } = &mut self.inner {
            state.set_lag4(lag);
        }
    }

    /// Current autoregressive `lag4` vector (`[sin_phase, cos_phase, left_contact, right_contact]`).
    #[inline]
    #[must_use]
    pub const fn lag4(&self) -> [f32; LAG4_DIM] {
        match &self.inner {
            RuntimeScratch::Ensemble { state, .. } => state.shared_lag(),
            _ => self.feat_state.lag4(),
        }
    }
}

/// Unified zero-allocation runtime wrapping any fused Instinct FLOW checkpoint:
/// `FPINST04..08` / `FPINST5H..8H`, `FPINST09` / `FPINST9H`, `FPINST10` /
/// `FPINSTAH`, or an N-member [`FpinstEnsemble`].
#[derive(Clone, Debug)]
pub enum FpinstRuntime {
    /// Single flat FiLM MLP (`FPINST04..08` / `FPINST5H..8H`).
    Flat(Box<FpinstModel>),
    /// Residual GRU + rank-4 FiLM (`FPINST09` / `FPINST9H`).
    Gru(Box<FpinstGruModel>),
    /// Dual-branch residual GRU + FiLM MLP + pose gate (`FPINST10` / `FPINSTAH`).
    Dual(Box<FpinstDualModel>),
    /// Validated N-member [`FpinstModel`] ensemble (`1..=8`).
    Ensemble(Box<FpinstEnsemble>),
}

impl FpinstRuntime {
    /// Parse and strictly validate any fused `FPINST04..10` / `FPINST5H..AH`
    /// binary checkpoint by dispatching on its 8-byte magic header.
    ///
    /// Never panics on truncated, unknown, malformed, or non-finite inputs.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, FpinstRuntimeError> {
        let (magic_slice, _) = bytes
            .split_at_checked(8)
            .ok_or(FpinstRuntimeError::TruncatedHeader)?;
        let magic: [u8; 8] = [
            magic_slice[0],
            magic_slice[1],
            magic_slice[2],
            magic_slice[3],
            magic_slice[4],
            magic_slice[5],
            magic_slice[6],
            magic_slice[7],
        ];
        match &magic {
            b"FPINST04" | b"FPINST05" | b"FPINST5H" | b"FPINST06" | b"FPINST6H" | b"FPINST07"
            | b"FPINST7H" | b"FPINST08" | b"FPINST8H" => {
                let model = FpinstModel::from_bytes(bytes)?;
                Ok(Self::Flat(Box::new(model)))
            }
            b"FPINST09" | b"FPINST9H" => {
                let model = FpinstGruModel::from_bytes(bytes)?;
                Ok(Self::Gru(Box::new(model)))
            }
            b"FPINST10" | b"FPINSTAH" => {
                let model = FpinstDualModel::from_bytes(bytes)?;
                Ok(Self::Dual(Box::new(model)))
            }
            _ => Err(FpinstRuntimeError::UnknownMagic(magic)),
        }
    }

    /// Construct a unified runtime from an already-parsed list of [`FpinstModel`]
    /// ensemble members (`1..=8`).
    pub fn from_ensemble(
        models: Vec<FpinstModel>,
        mode: EnsembleCombineMode,
    ) -> Result<Self, FpinstRuntimeError> {
        let ensemble = FpinstEnsemble::new(models, mode)?;
        Ok(Self::Ensemble(Box::new(ensemble)))
    }

    /// Parse `1..=8` `FPINST04..08` / `FPINST5H..8H` byte buffers and build a
    /// validated [`FpinstRuntime::Ensemble`].
    pub fn from_ensemble_bytes(
        buffers: &[&[u8]],
        mode: EnsembleCombineMode,
    ) -> Result<Self, FpinstRuntimeError> {
        let mut models = Vec::with_capacity(buffers.len());
        for buf in buffers {
            models.push(FpinstModel::from_bytes(buf)?);
        }
        Self::from_ensemble(models, mode)
    }

    /// Family and precision variant of this runtime.
    #[inline]
    #[must_use]
    pub fn kind(&self) -> FpinstKind {
        match self {
            Self::Flat(m) => FpinstKind::Flat(m.schema()),
            Self::Gru(m) => FpinstKind::Gru(m.schema()),
            Self::Dual(m) => FpinstKind::Dual(m.schema()),
            Self::Ensemble(_) => FpinstKind::Ensemble,
        }
    }

    /// Expected input feature dimension.
    #[inline]
    #[must_use]
    pub fn in_dim(&self) -> usize {
        match self {
            Self::Flat(m) => m.input_dim(),
            Self::Gru(m) => m.in_dim(),
            Self::Dual(m) => m.in_dim(),
            Self::Ensemble(e) => e.input_dim(),
        }
    }

    /// Pose head output dimension (`132` ortho6d channels).
    #[inline]
    #[must_use]
    pub const fn pose_out(&self) -> usize {
        FPINST04_POSE_OUT
    }

    /// Auxiliary head output dimension (`4`: `[sin_phase, cos_phase, left_contact, right_contact]`).
    #[inline]
    #[must_use]
    pub const fn aux_out(&self) -> usize {
        FPINST04_AUX_OUT
    }

    /// Causal [`RootVariant`] inferred from this model (`None` for non-causal `FPINST04`).
    #[inline]
    #[must_use]
    pub fn root_variant(&self) -> Option<RootVariant> {
        match self {
            Self::Flat(m) => RootVariant::from_model(m),
            Self::Gru(m) => variant_for_recurrent_in_dim(m.in_dim()),
            Self::Dual(m) => variant_for_recurrent_in_dim(m.in_dim()),
            Self::Ensemble(e) => e.root_variant(),
        }
    }

    /// Returns `true` when [`Self::step_causal`] is supported for this model.
    #[inline]
    #[must_use]
    pub fn is_causal(&self) -> bool {
        self.root_variant().is_some()
    }

    /// Borrowed metadata summary without allocating.
    #[must_use]
    pub fn metadata(&self) -> FpinstMetadata<'_> {
        match self {
            Self::Flat(m) => FpinstMetadata {
                kind: FpinstKind::Flat(m.schema()),
                in_dim: m.input_dim(),
                pose_out: FPINST04_POSE_OUT,
                aux_out: FPINST04_AUX_OUT,
                sources: &m.mlp().sources,
                metadata_json: &m.metadata_json,
                ensemble_members: 1,
                root_variant: RootVariant::from_model(m),
            },
            Self::Gru(m) => FpinstMetadata {
                kind: FpinstKind::Gru(m.schema()),
                in_dim: m.in_dim(),
                pose_out: FPINST04_POSE_OUT,
                aux_out: FPINST04_AUX_OUT,
                sources: &m.sources,
                metadata_json: &m.metadata_json,
                ensemble_members: 1,
                root_variant: variant_for_recurrent_in_dim(m.in_dim()),
            },
            Self::Dual(m) => FpinstMetadata {
                kind: FpinstKind::Dual(m.schema()),
                in_dim: m.in_dim(),
                pose_out: FPINST04_POSE_OUT,
                aux_out: FPINST04_AUX_OUT,
                sources: &m.sources,
                metadata_json: &m.metadata_json,
                ensemble_members: 1,
                root_variant: variant_for_recurrent_in_dim(m.in_dim()),
            },
            Self::Ensemble(e) => {
                let first = e.member(0);
                FpinstMetadata {
                    kind: FpinstKind::Ensemble,
                    in_dim: e.input_dim(),
                    pose_out: FPINST04_POSE_OUT,
                    aux_out: FPINST04_AUX_OUT,
                    sources: first.map_or("", |m| m.mlp().sources.as_str()),
                    metadata_json: first.map_or("", |m| m.metadata_json.as_str()),
                    ensemble_members: e.len(),
                    root_variant: e.root_variant(),
                }
            }
        }
    }

    /// Allocate pre-sized state and scratch buffers for this runtime.
    #[must_use]
    pub fn new_state(&self) -> FpinstRuntimeState {
        FpinstRuntimeState::for_runtime(self)
    }

    /// Zero-allocation forward pass consuming a raw feature slice of length `>= self.in_dim()`.
    ///
    /// Supports every schema including non-causal `FPINST04` (`18d`). Writes
    /// `132` ortho6d pose values into `out_pose[..132]` and
    /// `[sin_phase, cos_phase, left_foot_contact, right_foot_contact]` into
    /// `out_aux[..4]` only after validating finiteness.
    pub fn step_raw(
        &self,
        state: &mut FpinstRuntimeState,
        input: &[f32],
        style: &StyleVector,
        out_pose: &mut [f32],
        out_aux: &mut [f32],
    ) -> Result<(), FpinstRuntimeError> {
        validate_output_slices(out_pose, out_aux)?;
        let required_in = self.in_dim();
        if input.len() < required_in {
            return Err(FpinstRuntimeError::InputTooShort {
                required: required_in,
                actual: input.len(),
            });
        }

        let (pose, aux) = match (self, &mut state.inner) {
            (Self::Flat(m), RuntimeScratch::Flat(scratch)) => {
                m.eval_pose_and_aux_slice(input, style, scratch)
            }
            (Self::Gru(m), RuntimeScratch::Gru(gru_state)) => m.step(input, style, gru_state)?,
            (Self::Dual(m), RuntimeScratch::Dual(dual_state)) => {
                m.step(input, style, dual_state)?
            }
            (
                Self::Ensemble(ens),
                RuntimeScratch::Ensemble {
                    state: ens_state,
                    scratch,
                },
            ) => ens
                .eval_raw_slice(ens_state, input, style, scratch)
                .ok_or(FpinstRuntimeError::InputTooShort {
                    required: required_in,
                    actual: input.len(),
                })?,
            _ => {
                return Err(FpinstRuntimeError::StateKindMismatch {
                    expected: self.kind(),
                    actual: state.kind,
                });
            }
        };

        write_checked_outputs(&pose, &aux, out_pose, out_aux)
    }

    /// Zero-allocation end-to-end causal step extracting `kin72 + root + lag4`
    /// features, advancing recurrent/ensemble state, and writing finite pose
    /// and auxiliary outputs into `out_pose[..132]` and `out_aux[..4]`.
    ///
    /// Returns [`FpinstRuntimeError::NonCausalSchema`] for purely kinematic
    /// schemas such as `FPINST04` (`18d`); use [`Self::step_raw`] for those.
    #[allow(clippy::too_many_arguments)]
    pub fn step_causal(
        &self,
        state: &mut FpinstRuntimeState,
        kin18: &[f32; KIN_BASE_DIM],
        hips_pos: [f32; 3],
        leg_len: f32,
        style: &StyleVector,
        dt: f32,
        out_pose: &mut [f32],
        out_aux: &mut [f32],
    ) -> Result<(), FpinstRuntimeError> {
        validate_output_slices(out_pose, out_aux)?;

        match (self, &mut state.inner) {
            (Self::Flat(m), RuntimeScratch::Flat(scratch)) => {
                let variant = RootVariant::from_model(m)
                    .ok_or_else(|| FpinstRuntimeError::NonCausalSchema(self.kind()))?;
                let in_dim = state
                    .feat_state
                    .push_frame(variant, kin18, hips_pos, leg_len, dt, &mut state.feat_buf)
                    .ok_or_else(|| {
                        FpinstRuntimeError::Decode(FlatMlpError::InvalidDimension(
                            variant.input_dim(),
                        ))
                    })?;
                let (pose, aux) =
                    m.eval_pose_and_aux_slice(&state.feat_buf[..in_dim], style, scratch);
                write_checked_outputs(&pose, &aux, out_pose, out_aux)?;
                state.feat_state.update_lag_aux(&aux);
                Ok(())
            }
            (Self::Gru(m), RuntimeScratch::Gru(gru_state)) => {
                let (pose, aux) = m.step_causal(
                    &mut state.feat_state,
                    kin18,
                    hips_pos,
                    leg_len,
                    style,
                    dt,
                    gru_state,
                )?;
                write_checked_outputs(&pose, &aux, out_pose, out_aux)
            }
            (Self::Dual(m), RuntimeScratch::Dual(dual_state)) => {
                let (pose, aux) = m.step_causal(
                    &mut state.feat_state,
                    kin18,
                    hips_pos,
                    leg_len,
                    style,
                    dt,
                    dual_state,
                )?;
                write_checked_outputs(&pose, &aux, out_pose, out_aux)
            }
            (
                Self::Ensemble(ens),
                RuntimeScratch::Ensemble {
                    state: ens_state,
                    scratch,
                },
            ) => {
                let (pose, aux) = ens
                    .eval_causal_raw(ens_state, kin18, hips_pos, leg_len, dt, style, scratch)
                    .ok_or_else(|| FpinstRuntimeError::NonCausalSchema(self.kind()))?;
                write_checked_outputs(&pose, &aux, out_pose, out_aux)
            }
            _ => Err(FpinstRuntimeError::StateKindMismatch {
                expected: self.kind(),
                actual: state.kind,
            }),
        }
    }
}

#[inline]
const fn variant_for_recurrent_in_dim(in_dim: usize) -> Option<RootVariant> {
    match in_dim {
        76 => Some(RootVariant::R0),
        80 => Some(RootVariant::R4),
        96 => Some(RootVariant::U20),
        _ => None,
    }
}

#[inline]
fn validate_output_slices(out_pose: &[f32], out_aux: &[f32]) -> Result<(), FpinstRuntimeError> {
    if out_pose.len() < FPINST04_POSE_OUT {
        return Err(FpinstRuntimeError::OutputTooShort {
            buffer: "out_pose",
            required: FPINST04_POSE_OUT,
            actual: out_pose.len(),
        });
    }
    if out_aux.len() < FPINST04_AUX_OUT {
        return Err(FpinstRuntimeError::OutputTooShort {
            buffer: "out_aux",
            required: FPINST04_AUX_OUT,
            actual: out_aux.len(),
        });
    }
    Ok(())
}

#[inline]
fn write_checked_outputs(
    pose: &[f32; FPINST04_POSE_OUT],
    aux: &PhaseContactAux,
    out_pose: &mut [f32],
    out_aux: &mut [f32],
) -> Result<(), FpinstRuntimeError> {
    if !pose.iter().all(|v| v.is_finite())
        || !aux.sin_phase.is_finite()
        || !aux.cos_phase.is_finite()
        || !aux.left_foot_contact.is_finite()
        || !aux.right_foot_contact.is_finite()
    {
        return Err(FpinstRuntimeError::NonFiniteOutput);
    }
    out_pose[..FPINST04_POSE_OUT].copy_from_slice(pose);
    out_aux[0] = aux.sin_phase;
    out_aux[1] = aux.cos_phase;
    out_aux[2] = aux.left_foot_contact;
    out_aux[3] = aux.right_foot_contact;
    Ok(())
}
