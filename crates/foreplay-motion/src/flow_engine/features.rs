// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Zero-allocation causal feature extractor for `FPINST05..08` / `FPINST5H..8H`
//! Instinct FLOW models (`CT30–CT36`).
//!
//! Produces exact unnormalized feature vectors matching
//! `scripts/ct36_fpinst08c.py` (`build_ctx4_kin`, `extract_causal_root20`, and
//! `lag4=[sin_phase, cos_phase, left_contact, right_contact]`); normalization
//! `(x - mean) * scale` is applied inside [`crate::flow_engine::FlatMlp`].
//!
//! Feature layout (`in_dim = 72 + root_dim + 4`):
//! - `[0..72]` `kin72`: `[x(t), d1(t), d1(t-1), d1(t-2)]` where `x` is the
//!   `18`-dim hip-local tip + world-up vector and `d1(t) = x(t) - x(t-1)`.
//! - `[72..72+root_dim]` causal root kinematics (`R0` = `0`, `R4` = `4`,
//!   `V1` = `16`, `V2` = `16`, `U20` = `20`), with `f64` EWMA and floor-tracker
//!   accumulators to eliminate drift over long sessions.
//! - `[72+root_dim..in_dim]` `lag4`: previous tick's `[sin_phase, cos_phase,
//!   left_contact, right_contact]` (initialized to `[0.0, 1.0, 0.0, 0.0]`).

#![forbid(unsafe_code)]

use crate::flow_engine::aux_bridge::ContactHysteresis;
use crate::flow_engine::bus::{EventSink, FlowBus, StyleVector};
use crate::flow_engine::engine::FlowEngine;
use crate::flow_engine::flat_mlp::{
    FPINST05_IN, FPINST06_IN, FPINST07_IN, FPINST08_IN, FpinstModel, FpinstSchema, MlpScratch,
    PhaseContactAux,
};
use crate::flow_engine::pose::PoseFrame;
use crate::instinct::SkeletonJointMap;
use bevy_math::{Quat, Vec3};

/// Per-frame hip-local kinematic input dimension (`5` tips × 3 + hip-local `+Y`).
pub const KIN_BASE_DIM: usize = 18;

/// Stacked causal kinematic feature dimension (`[x, d1, d1_m1, d1_m2]`).
pub const KIN72_DIM: usize = 72;

/// `FPINST06` causal root feature dimension.
pub const ROOT4_DIM: usize = 4;

/// `FPINST07` (`v1` / `v2`) causal root feature dimension.
pub const ROOT16_DIM: usize = 16;

/// `FPINST08` (`u20`) causal root feature dimension.
pub const ROOT20_DIM: usize = 20;

/// Previous-tick auxiliary feedback dimension (`[sin_p, cos_p, lc, rc]`).
pub const LAG4_DIM: usize = 4;

/// Initial `lag4` state after creation or [`CausalFeatureState::reset`].
pub const DEFAULT_INIT_LAG4: [f32; LAG4_DIM] = [0.0, 1.0, 0.0, 0.0];

/// Minimum effective leg length (meters) matching `max(float(leg_len), 0.30)`.
pub const MIN_LEG_LEN: f32 = 0.30;

/// Fallback leg length (meters) used only when caller supplies non-finite `leg_len`.
pub const DEFAULT_LEG_LEN: f32 = 0.84;

const VY_CLAMP: f32 = 8.0;
const AY_CLAMP: f32 = 60.0;
const VXZ_CLAMP: f32 = 12.0;
const DY_CLAMP: f32 = 2.0;
const DF_CLAMP: f32 = 3.0;

const TAU_DY_05: f64 = 0.5;
const TAU_DY_25: f64 = 2.5;
const TAU_DY_60: f64 = 6.0;
const TAU_DY_120: f64 = 12.0;
const TAU_VA_025: f64 = 0.25;

const LEAK_FLOOR_004: f64 = 0.04;
const LEAK_FLOOR_008: f64 = 0.08;
const LEAK_FLOOR_020: f64 = 0.20;

/// Exact root-feature layout selector for `FPINST05..08` / `FPINST5H..8H`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RootVariant {
    /// `FPINST05` (`76d`): no root features (`kin72 + lag4`).
    R0,
    /// `FPINST06` (`80d`): `[v_y, a_y, v_xz, hip_dy_ewma_2.5s]`.
    R4,
    /// `FPINST07` `v1` (`92d`): `u20[0..16]` (base 8 + `t-1` and `t-2` lags of `root4`).
    V1,
    /// `FPINST07` `v2` (`92d` `pyr5`): base 8 + `[dy12, df04, v_xz_m1, dy25_m1, df20, ay_s, v_xz_m2, dy25_m2]`.
    V2,
    /// `FPINST08` `u20` (`96d`): full union of `v1` and the 4 unique `v2` fields.
    U20,
}

impl RootVariant {
    /// Number of causal root channels emitted between `kin72` and `lag4`.
    #[inline]
    #[must_use]
    pub const fn root_dim(self) -> usize {
        match self {
            Self::R0 => 0,
            Self::R4 => ROOT4_DIM,
            Self::V1 | Self::V2 => ROOT16_DIM,
            Self::U20 => ROOT20_DIM,
        }
    }

    /// Total model input dimension (`72 + root_dim + 4`).
    #[inline]
    #[must_use]
    pub const fn input_dim(self) -> usize {
        match self {
            Self::R0 => FPINST05_IN,
            Self::R4 => FPINST06_IN,
            Self::V1 | Self::V2 => FPINST07_IN,
            Self::U20 => FPINST08_IN,
        }
    }

    /// Default [`RootVariant`] for a binary [`FpinstSchema`] (`None` for `18d` `FPINST04`).
    ///
    /// Note that `FPINST07` / `FPINST7H` share a magic between `v1` and `v2`;
    /// prefer [`Self::from_model`] or [`Self::from_metadata_json`] when the
    /// embedded metadata JSON is available.
    #[inline]
    #[must_use]
    pub const fn from_schema(schema: FpinstSchema) -> Option<Self> {
        match schema {
            FpinstSchema::V04 => None,
            FpinstSchema::V05 | FpinstSchema::V05F16 => Some(Self::R0),
            FpinstSchema::V06 | FpinstSchema::V06F16 => Some(Self::R4),
            FpinstSchema::V07 | FpinstSchema::V07F16 => Some(Self::V1),
            FpinstSchema::V08 | FpinstSchema::V08F16 => Some(Self::U20),
        }
    }

    /// Detect [`RootVariant`] from schema + embedded `metadata_json` without allocating.
    #[inline]
    #[must_use]
    pub fn from_metadata_json(schema: FpinstSchema, metadata_json: &str) -> Option<Self> {
        match schema {
            FpinstSchema::V07 | FpinstSchema::V07F16 => match parse_root_variant_field(metadata_json)
            {
                Some("v2") => Some(Self::V2),
                _ => Some(Self::V1),
            },
            _ => Self::from_schema(schema),
        }
    }

    /// Detect [`RootVariant`] directly from a loaded [`FpinstModel`].
    #[inline]
    #[must_use]
    pub fn from_model(model: &FpinstModel) -> Option<Self> {
        Self::from_metadata_json(model.schema(), &model.metadata_json)
    }
}

/// Zero-alloc lookup for `"root_variant"` string value in compact or spaced JSON.
fn parse_root_variant_field(json: &str) -> Option<&str> {
    const KEY: &str = "\"root_variant\"";
    let start = json.find(KEY)? + KEY.len();
    let rest = json[start..].trim_start();
    let rest = rest.strip_prefix(':')?.trim_start();
    let rest = rest.strip_prefix('"')?;
    let end = rest.find('"')?;
    Some(&rest[..end])
}

/// Pack a single `18`-dim hip-local kinematic frame matching `CT30–CT36`:
/// `tips_world` order is `[LeftHand, RightHand, LeftFoot, RightFoot, Head]`,
/// followed by world `+Y` expressed in the hip-local frame.
#[inline]
#[must_use]
pub fn pack_kin18(hips_pos: Vec3, hips_rot: Quat, tips_world: [Vec3; 5], leg_len: f32) -> [f32; KIN_BASE_DIM] {
    let eff = sanitize_leg_len(leg_len);
    let inv_eff = 1.0 / eff;
    let inv_rot = if hips_rot.is_finite() && hips_rot.length_squared() > 1e-12 {
        hips_rot.normalize().inverse()
    } else {
        Quat::IDENTITY
    };
    let hp = if hips_pos.is_finite() { hips_pos } else { Vec3::ZERO };
    let mut out = [0.0f32; KIN_BASE_DIM];
    for (k, tip) in tips_world.iter().enumerate() {
        let local = if tip.is_finite() {
            (inv_rot * (*tip - hp)) * inv_eff
        } else {
            Vec3::ZERO
        };
        out[k * 3] = finite_or_zero(local.x);
        out[k * 3 + 1] = finite_or_zero(local.y);
        out[k * 3 + 2] = finite_or_zero(local.z);
    }
    let up = inv_rot * Vec3::Y;
    out[15] = finite_or_zero(up.x);
    out[16] = finite_or_zero(up.y);
    out[17] = finite_or_zero(up.z);
    out
}

/// Fixed-size, stack-only causal feature extractor for `FPINST05..08` / `FPINST5H..8H`.
///
/// Strictly causal and performs **zero heap allocations** in every method.
/// Call [`Self::reset`] on teleports, scene cuts, or character spawns so
/// lag buffers, EWMAs, and floor trackers re-anchor cleanly at the new pose.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CausalFeatureState {
    initialized: bool,
    last_kin72: [f32; KIN72_DIM],
    last_r20: [f32; ROOT20_DIM],
    prev_hips: [f32; 3],
    ew05: f64,
    ew25: f64,
    ew60: f64,
    ew12: f64,
    fl04: f64,
    fl08: f64,
    fl20: f64,
    evy: f64,
    eay: f64,
    lag4: [f32; LAG4_DIM],
}

impl Default for CausalFeatureState {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl CausalFeatureState {
    /// Construct a fresh uninitialized extractor state (`lag4 = [0, 1, 0, 0]`).
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            initialized: false,
            last_kin72: [0.0; KIN72_DIM],
            last_r20: [0.0; ROOT20_DIM],
            prev_hips: [0.0; 3],
            ew05: 0.0,
            ew25: 0.0,
            ew60: 0.0,
            ew12: 0.0,
            fl04: 0.0,
            fl08: 0.0,
            fl20: 0.0,
            evy: 0.0,
            eay: 0.0,
            lag4: DEFAULT_INIT_LAG4,
        }
    }

    /// Reset all history, EWMAs, floor trackers, and `lag4` for teleports or cuts.
    #[inline]
    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// Returns `true` after at least one frame has been pushed since creation or reset.
    #[inline]
    #[must_use]
    pub const fn is_initialized(&self) -> bool {
        self.initialized
    }

    /// Current `lag4` feedback vector (`[sin_phase, cos_phase, left_contact, right_contact]`).
    #[inline]
    #[must_use]
    pub const fn lag4(&self) -> [f32; LAG4_DIM] {
        self.lag4
    }

    /// Update `lag4` from a model's [`PhaseContactAux`] prediction.
    ///
    /// Non-finite phase components preserve the previous `(sin, cos)` pair;
    /// contact probabilities are clamped to `[0.0, 1.0]` (holding previous on NaN/Inf).
    #[inline]
    pub fn update_lag_aux(&mut self, aux: &PhaseContactAux) {
        if aux.sin_phase.is_finite() && aux.cos_phase.is_finite() {
            let n = aux.sin_phase.hypot(aux.cos_phase);
            if n > 1e-6 && n.is_finite() {
                self.lag4[0] = aux.sin_phase / n;
                self.lag4[1] = aux.cos_phase / n;
            }
        }
        if aux.left_foot_contact.is_finite() {
            self.lag4[2] = aux.left_foot_contact.clamp(0.0, 1.0);
        }
        if aux.right_foot_contact.is_finite() {
            self.lag4[3] = aux.right_foot_contact.clamp(0.0, 1.0);
        }
    }

    /// Explicitly override `lag4` (e.g., `LIN8` init `[0.0, 1.0, 0.5, 0.5]`).
    #[inline]
    pub fn set_lag4(&mut self, lag: [f32; LAG4_DIM]) {
        if lag[0].is_finite() && lag[1].is_finite() {
            self.lag4[0] = lag[0];
            self.lag4[1] = lag[1];
        }
        if lag[2].is_finite() {
            self.lag4[2] = lag[2].clamp(0.0, 1.0);
        }
        if lag[3].is_finite() {
            self.lag4[3] = lag[3].clamp(0.0, 1.0);
        }
    }

    /// Advance the causal extractor by one frame and pack raw features for `variant`
    /// into `out`.
    ///
    /// Returns `Some(variant.input_dim())` on success, or `None` if `out` is shorter
    /// than `variant.input_dim()` (without mutating state).
    ///
    /// Guards:
    /// - Non-finite entries in `kin18` or `hips_pos` are sanitized to `0.0`.
    /// - Non-finite or non-positive `leg_len` falls back to `DEFAULT_LEG_LEN` /
    ///   clamps up to `MIN_LEG_LEN` (`0.30`).
    /// - On an already-initialized state, non-finite or `<= 0.0` `dt` leaves all
    ///   filters/lags intact and re-emits the last valid finite feature vector.
    #[inline]
    pub fn push_frame(
        &mut self,
        variant: RootVariant,
        kin18: &[f32; KIN_BASE_DIM],
        hips_pos: [f32; 3],
        leg_len: f32,
        dt: f32,
        out: &mut [f32],
    ) -> Option<usize> {
        let need = variant.input_dim();
        if out.len() < need {
            return None;
        }
        self.advance_internal(kin18, hips_pos, leg_len, dt);
        self.write_features(variant, &mut out[..need]);
        Some(need)
    }

    /// Convenience zero-alloc helper advancing state and returning a full
    /// `FPINST08` (`96d` `u20`) stack array.
    #[inline]
    pub fn push_frame_u20(
        &mut self,
        kin18: &[f32; KIN_BASE_DIM],
        hips_pos: [f32; 3],
        leg_len: f32,
        dt: f32,
    ) -> [f32; FPINST08_IN] {
        let mut out = [0.0f32; FPINST08_IN];
        self.advance_internal(kin18, hips_pos, leg_len, dt);
        self.write_features(RootVariant::U20, &mut out);
        out
    }

    #[inline]
    fn advance_internal(
        &mut self,
        kin18: &[f32; KIN_BASE_DIM],
        hips_pos: [f32; 3],
        leg_len: f32,
        dt: f32,
    ) {
        let eff = sanitize_leg_len(leg_len);
        let hp = [
            finite_or_zero(hips_pos[0]),
            finite_or_zero(hips_pos[1]),
            finite_or_zero(hips_pos[2]),
        ];

        if !self.initialized {
            self.initialized = true;
            self.last_kin72 = [0.0; KIN72_DIM];
            for i in 0..KIN_BASE_DIM {
                self.last_kin72[i] = finite_or_zero(kin18[i]);
            }
            self.prev_hips = hp;
            let y0 = hp[1] as f64;
            self.ew05 = y0;
            self.ew25 = y0;
            self.ew60 = y0;
            self.ew12 = y0;
            self.fl04 = y0;
            self.fl08 = y0;
            self.fl20 = y0;
            self.evy = 0.0;
            self.eay = 0.0;
            self.last_r20 = [0.0; ROOT20_DIM];
            // Preserve `self.lag4`: `new()`/`reset()` seed `DEFAULT_INIT_LAG4`,
            // while callers may override it via `set_lag4()` before frame 0.
            return;
        }

        if !dt.is_finite() || dt <= 0.0 {
            return;
        }

        // Shift kinematic difference lags: d1_m2 <- d1_m1 <- d1.
        self.last_kin72.copy_within(36..54, 54);
        self.last_kin72.copy_within(18..36, 36);
        for i in 0..KIN_BASE_DIM {
            let cur = finite_or_zero(kin18[i]);
            let prev = self.last_kin72[i];
            self.last_kin72[18 + i] = finite_or_zero(cur - prev);
            self.last_kin72[i] = cur;
        }

        // Shift root4 lags: r_m2 <- r_m1 <- r_cur (uses already-clipped dy25!).
        self.last_r20.copy_within(8..12, 12);
        self.last_r20.copy_within(0..4, 8);
        let prev_vy = self.last_r20[8];

        let inv_dt = 1.0 / dt;
        let dx = ((hp[0] - self.prev_hips[0]) * inv_dt) / eff;
        let dy = ((hp[1] - self.prev_hips[1]) * inv_dt) / eff;
        let dz = ((hp[2] - self.prev_hips[2]) * inv_dt) / eff;
        self.prev_hips = hp;

        let vy = clamp_finite(dy, -VY_CLAMP, VY_CLAMP);
        let ay = clamp_finite((vy - prev_vy) * inv_dt, -AY_CLAMP, AY_CLAMP);
        let vxz = clamp_finite(dx.hypot(dz), 0.0, VXZ_CLAMP);

        // Exact match to `1.0 - math.exp(-1.0 / max(1.0, fps * tau))` in f64.
        let dt64 = dt as f64;
        let eff64 = eff as f64;
        let yt = hp[1] as f64;

        let a05 = ewma_alpha(dt64, TAU_DY_05);
        let a25 = ewma_alpha(dt64, TAU_DY_25);
        let a60 = ewma_alpha(dt64, TAU_DY_60);
        let a12 = ewma_alpha(dt64, TAU_DY_120);
        let av = ewma_alpha(dt64, TAU_VA_025);

        self.ew05 = (1.0 - a05) * self.ew05 + a05 * yt;
        self.ew25 = (1.0 - a25) * self.ew25 + a25 * yt;
        self.ew60 = (1.0 - a60) * self.ew60 + a60 * yt;
        self.ew12 = (1.0 - a12) * self.ew12 + a12 * yt;
        self.evy = (1.0 - av) * self.evy + av * (vy as f64);
        self.eay = (1.0 - av) * self.eay + av * (ay as f64);

        let lk04 = LEAK_FLOOR_004 * eff64 * dt64;
        let lk08 = LEAK_FLOOR_008 * eff64 * dt64;
        let lk20 = LEAK_FLOOR_020 * eff64 * dt64;
        self.fl04 = yt.min(self.fl04 + lk04);
        self.fl08 = yt.min(self.fl08 + lk08);
        self.fl20 = yt.min(self.fl20 + lk20);

        let inv_eff64 = 1.0 / eff64;
        self.last_r20[0] = vy;
        self.last_r20[1] = ay;
        self.last_r20[2] = vxz;
        self.last_r20[3] = clamp_finite(((yt - self.ew25) * inv_eff64) as f32, -DY_CLAMP, DY_CLAMP);
        self.last_r20[4] = clamp_finite(((yt - self.ew05) * inv_eff64) as f32, -DY_CLAMP, DY_CLAMP);
        self.last_r20[5] = clamp_finite(((yt - self.ew60) * inv_eff64) as f32, -DY_CLAMP, DY_CLAMP);
        self.last_r20[6] = clamp_finite(self.evy as f32, -VY_CLAMP, VY_CLAMP);
        self.last_r20[7] = clamp_finite(((yt - self.fl08) * inv_eff64) as f32, 0.0, DF_CLAMP);
        // Slots 8..16 already hold r_m1 and r_m2 from copy_within above.
        self.last_r20[16] =
            clamp_finite(((yt - self.ew12) * inv_eff64) as f32, -DY_CLAMP, DY_CLAMP);
        self.last_r20[17] = clamp_finite(((yt - self.fl04) * inv_eff64) as f32, 0.0, DF_CLAMP);
        self.last_r20[18] = clamp_finite(((yt - self.fl20) * inv_eff64) as f32, 0.0, DF_CLAMP);
        self.last_r20[19] = clamp_finite(self.eay as f32, -AY_CLAMP, AY_CLAMP);
    }

    #[inline]
    fn write_features(&self, variant: RootVariant, out: &mut [f32]) {
        out[..KIN72_DIM].copy_from_slice(&self.last_kin72);
        let r = &self.last_r20;
        let lag_off = match variant {
            RootVariant::R0 => KIN72_DIM,
            RootVariant::R4 => {
                out[KIN72_DIM..KIN72_DIM + 4].copy_from_slice(&r[..4]);
                KIN72_DIM + 4
            }
            RootVariant::V1 => {
                out[KIN72_DIM..KIN72_DIM + 16].copy_from_slice(&r[..16]);
                KIN72_DIM + 16
            }
            RootVariant::V2 => {
                out[KIN72_DIM..KIN72_DIM + 8].copy_from_slice(&r[..8]);
                out[KIN72_DIM + 8] = r[16]; // hip_dy_ewma_12.0s
                out[KIN72_DIM + 9] = r[17]; // hip_dfloor_0.04
                out[KIN72_DIM + 10] = r[10]; // v_xz_m1
                out[KIN72_DIM + 11] = r[11]; // hip_dy_ewma_2.5s_m1
                out[KIN72_DIM + 12] = r[18]; // hip_dfloor_0.20
                out[KIN72_DIM + 13] = r[19]; // a_y_ewma_0.25s
                out[KIN72_DIM + 14] = r[14]; // v_xz_m2
                out[KIN72_DIM + 15] = r[15]; // hip_dy_ewma_2.5s_m2
                KIN72_DIM + 16
            }
            RootVariant::U20 => {
                out[KIN72_DIM..KIN72_DIM + 20].copy_from_slice(&r[..20]);
                KIN72_DIM + 20
            }
        };
        out[lag_off..lag_off + LAG4_DIM].copy_from_slice(&self.lag4);
    }
}

/// Zero-allocation end-to-end causal evaluation wiring [`CausalFeatureState`]
/// directly into [`FlowEngine::step_fpinst_aux`], auto-detecting [`RootVariant`]
/// from `model` (including `FPINST07` `v1` vs `v2` via `metadata_json`) and
/// feeding the model's `(sin_phase, cos_phase, lc, rc)` prediction back into
/// `feat_state.lag4` for the next tick.
///
/// Returns `None` for `FPINST04` (`18d`) models which do not use `kin72 + root`
/// features.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn eval_fpinst_causal(
    engine: &mut FlowEngine,
    model: &FpinstModel,
    feat_state: &mut CausalFeatureState,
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
    let variant = RootVariant::from_model(model)?;
    let mut feat_buf = [0.0f32; FPINST08_IN];
    let in_dim = feat_state.push_frame(variant, kin18, hips_pos, leg_len, dt, &mut feat_buf)?;
    let (aux, locks) = engine.step_fpinst_aux(
        model,
        &feat_buf[..in_dim],
        style,
        freq_hz,
        dt,
        joint_map,
        scratch,
        hysteresis,
        bus,
        out,
        events,
    );
    feat_state.update_lag_aux(&aux);
    Some((aux, locks))
}

#[inline(always)]
fn finite_or_zero(v: f32) -> f32 {
    if v.is_finite() { v } else { 0.0 }
}

#[inline(always)]
fn clamp_finite(v: f32, lo: f32, hi: f32) -> f32 {
    if v.is_finite() { v.clamp(lo, hi) } else { 0.0 }
}

#[inline(always)]
fn sanitize_leg_len(leg_len: f32) -> f32 {
    if leg_len.is_finite() {
        leg_len.max(MIN_LEG_LEN)
    } else {
        DEFAULT_LEG_LEN
    }
}

#[inline(always)]
fn ewma_alpha(dt: f64, tau: f64) -> f64 {
    1.0 - (-dt.min(tau) / tau).exp()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;
    use std::time::Instant;

    /// Deterministic PRNG (splitmix64-style) so tests have zero external deps.
    fn next_f32(state: &mut u64) -> f32 {
        *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = *state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        ((z >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0
    }

    #[test]
    fn root_variant_metadata_detection_and_dims() {
        assert_eq!(RootVariant::R0.input_dim(), 76);
        assert_eq!(RootVariant::R4.input_dim(), 80);
        assert_eq!(RootVariant::V1.input_dim(), 92);
        assert_eq!(RootVariant::V2.input_dim(), 92);
        assert_eq!(RootVariant::U20.input_dim(), 96);

        assert_eq!(RootVariant::from_schema(FpinstSchema::V04), None);
        assert_eq!(RootVariant::from_schema(FpinstSchema::V05), Some(RootVariant::R0));
        assert_eq!(RootVariant::from_schema(FpinstSchema::V06F16), Some(RootVariant::R4));
        assert_eq!(RootVariant::from_schema(FpinstSchema::V07), Some(RootVariant::V1));
        assert_eq!(RootVariant::from_schema(FpinstSchema::V08F16), Some(RootVariant::U20));

        assert_eq!(
            RootVariant::from_metadata_json(FpinstSchema::V07, r#"{"root_variant":"v2"}"#),
            Some(RootVariant::V2)
        );
        assert_eq!(
            RootVariant::from_metadata_json(FpinstSchema::V07F16, r#"{ "root_variant" : "v2" }"#),
            Some(RootVariant::V2)
        );
        assert_eq!(
            RootVariant::from_metadata_json(FpinstSchema::V07, r#"{"root_variant":"v1"}"#),
            Some(RootVariant::V1)
        );
        assert_eq!(RootVariant::from_metadata_json(FpinstSchema::V07, "{}"), Some(RootVariant::V1));
    }

    #[test]
    fn strict_causality_and_reset_and_guards() {
        const T: usize = 50;
        let mut rng = 0xCAFE_BABE_1234_5678u64;
        let mut kin = [[0.0f32; KIN_BASE_DIM]; T];
        let mut hips = [[0.0f32; 3]; T];
        for t in 0..T {
            for c in &mut kin[t] {
                *c = next_f32(&mut rng) * 0.5;
            }
            let phase = (t as f32) * 0.18;
            hips[t] = [phase.cos() * 0.4, 0.92 + phase.sin() * 0.18, t as f32 * 0.04];
        }

        let mut kin_fut = kin;
        let mut hips_fut = hips;
        for t in 20..T {
            for c in &mut kin_fut[t] {
                *c += 9.5;
            }
            hips_fut[t] = [hips[t][0] + 5.0, hips[t][1] + 5.0, hips[t][2] - 7.0];
        }

        for variant in [
            RootVariant::R0,
            RootVariant::R4,
            RootVariant::V1,
            RootVariant::V2,
            RootVariant::U20,
        ] {
            let mut s1 = CausalFeatureState::new();
            let mut s2 = CausalFeatureState::new();
            let mut b1 = [0.0f32; FPINST08_IN];
            let mut b2 = [0.0f32; FPINST08_IN];
            let mut diff_after = false;

            for t in 0..T {
                let n1 = s1
                    .push_frame(variant, &kin[t], hips[t], 0.85, 1.0 / 30.0, &mut b1)
                    .unwrap();
                let n2 = s2
                    .push_frame(variant, &kin_fut[t], hips_fut[t], 0.85, 1.0 / 30.0, &mut b2)
                    .unwrap();
                assert_eq!(n1, variant.input_dim());
                assert_eq!(n2, n1);
                if t < 20 {
                    for i in 0..n1 {
                        assert_eq!(
                            b1[i].to_bits(),
                            b2[i].to_bits(),
                            "causality violation variant={variant:?} t={t} col={i}"
                        );
                    }
                } else if b1[..n1] != b2[..n1] {
                    diff_after = true;
                }
            }
            assert!(diff_after, "future perturbation should affect t>=20");

            // Too-small buffer must fail cleanly without mutating state.
            let snap = s1;
            let mut tiny = [0.0f32; 8];
            assert_eq!(
                s1.push_frame(variant, &kin[0], hips[0], 0.85, 1.0 / 30.0, &mut tiny),
                None
            );
            assert_eq!(s1, snap);

            // Zero / negative / NaN dt must not corrupt state or emit non-finite outputs.
            let mut ref_buf = [0.0f32; FPINST08_IN];
            s1.write_features(variant, &mut ref_buf[..variant.input_dim()]);
            for bad_dt in [0.0f32, -0.033, f32::NAN, f32::INFINITY] {
                s1.push_frame(variant, &[f32::NAN; KIN_BASE_DIM], [f32::INFINITY; 3], f32::NAN, bad_dt, &mut b1)
                    .unwrap();
                assert_eq!(s1, snap);
                assert_eq!(&b1[..variant.input_dim()], &ref_buf[..variant.input_dim()]);
            }

            // Reset returns exact fresh state and lag4=[0, 1, 0, 0].
            s1.update_lag_aux(&PhaseContactAux {
                sin_phase: 1.0,
                cos_phase: 0.0,
                left_foot_contact: 0.9,
                right_foot_contact: 0.1,
            });
            s1.reset();
            assert!(!s1.is_initialized());
            assert_eq!(s1.lag4(), DEFAULT_INIT_LAG4);
            let mut fresh = [0.0f32; FPINST08_IN];
            s1.push_frame(variant, &kin[0], hips[0], 0.85, 0.0, &mut fresh).unwrap();
            assert!(fresh[..variant.input_dim()].iter().all(|v| v.is_finite()));
        }
    }

    #[test]
    fn set_lag4_survives_first_frame_and_defaults_still_hold() {
        let seed = [0.0f32, 1.0, 0.5, 0.5];
        let kin = [0.1f32; KIN_BASE_DIM];
        let hips = [0.0f32, 0.9, 0.0];

        // Fresh default state still emits DEFAULT_INIT_LAG4 on frame 0.
        let mut st_def = CausalFeatureState::new();
        let mut buf = [0.0f32; FPINST08_IN];
        let n = st_def.push_frame(RootVariant::U20, &kin, hips, 0.85, 1.0 / 30.0, &mut buf).unwrap();
        assert_eq!(n, FPINST08_IN);
        assert_eq!(&buf[92..96], &DEFAULT_INIT_LAG4);
        assert_eq!(st_def.lag4(), DEFAULT_INIT_LAG4);

        // Fresh state with explicit `set_lag4` preserves the seed on frame 0.
        let mut st = CausalFeatureState::new();
        st.set_lag4(seed);
        st.push_frame(RootVariant::U20, &kin, hips, 0.85, 1.0 / 30.0, &mut buf).unwrap();
        assert_eq!(&buf[92..96], &seed);
        assert_eq!(st.lag4(), seed);

        // Reset restores DEFAULT_INIT_LAG4; a subsequent `set_lag4` survives frame 0.
        st.reset();
        assert_eq!(st.lag4(), DEFAULT_INIT_LAG4);
        st.push_frame(RootVariant::R4, &kin, hips, 0.85, 1.0 / 30.0, &mut buf).unwrap();
        assert_eq!(&buf[76..80], &DEFAULT_INIT_LAG4);

        st.reset();
        st.set_lag4(seed);
        st.push_frame(RootVariant::V2, &kin, hips, 0.85, 1.0 / 30.0, &mut buf).unwrap();
        assert_eq!(&buf[88..92], &seed);
        assert_eq!(st.lag4(), seed);
    }

    #[test]
    fn exact_numerical_parity_against_ct36_python_reference() {
        // Generated directly from `ct36_fpinst08c.py` (`build_ctx4_kin` +
        // `extract_causal_root20`, fps=30.0, leg_len=0.85, n=12).
        const FPS: f32 = 30.0;
        const DT: f32 = 1.0 / FPS;
        const LEG_LEN: f32 = 0.85;
        let hips: [[f32; 3]; 12] = [
            [0.0, 0.899_999_98, 0.0],
            [0.014_943_813, 1.035_051_5, 0.032],
            [0.029_552_02, 1.116_986_6, 0.068],
            [0.043_496_553, 1.120_868, 0.108],
            [0.056_464_247, 1.059_733_5, 0.152],
            [0.068_163_88, 0.970_817_9, 0.2],
            [0.078_332_69, 0.889_585_8, 0.252],
            [0.086_742_32, 0.830_684_07, 0.308],
            [0.093_203_91, 0.788_322_87, 0.368],
            [0.097_572_334, 0.752_988_46, 0.432],
            [0.099_749_5, 0.728_821_1, 0.5],
            [0.099_686_503, 0.736_015_14, 0.572],
        ];
        // Reference `root20` rows at frames t = 0, 1, 2, 5, 11 (exact Python output).
        let ref_rows: &[(usize, [f32; ROOT20_DIM])] = &[
            (
                0,
                [
                    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                    0.0, 0.0, 0.0, 0.0,
                ],
            ),
            (
                1,
                [
                    4.766_523, 60.0, 1.246_496, 0.156_779_7, 0.148_637_19, 0.158_003_85,
                    0.594_989_24, 0.156_217_43, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                    0.158_443_36, 0.157_550_77, 0.152_217_43, 7.489_600_7,
                ],
            ),
            (
                2,
                [
                    2.891_829_3, -56.240_81, 1.371_211_5, 0.249_820_77, 0.229_228_68,
                    0.252_988_76, 0.881_696_16, 0.249_945_07, 4.766_523, 60.0, 1.246_496,
                    0.156_779_7, 0.0, 0.0, 0.0, 0.0, 0.254_130_78, 0.252_611_76, 0.241_945_07,
                    -0.465_654_85,
                ],
            ),
            (
                5,
                [
                    -3.138_197_2, -29.415_314, 1.743_715_9, 0.071_161_024, 0.030_609_949,
                    0.078_142_83, -0.023_331_363, 0.069_981_895, -2.157_686_7, -60.0, 1.618_980_9,
                    0.176_722_76, 0.136_988_3, -60.0, 1.495_092_3, 0.251_017_72, 0.080_709_38,
                    0.076_648_56, 0.049_981_896, -16.275_15,
                ],
            ),
            (
                11,
                [
                    0.253_907_35, 33.206_19, 2.541_178_2, -0.193_877_61, -0.182_366_27,
                    -0.193_576_46, -0.652_281_5, 0.005_796_912, -0.852_965_6, 11.823_936,
                    2.401_229_4, -0.204_943_54, -1.247_096_8, 7.440_129_3, 2.264_079_6,
                    -0.179_262_22, -0.193_298_12, 0.007_130_245_7, 0.001_796_912_2, 2.553_397_2,
                ],
            ),
        ];

        let mut kin_seq = [[0.0f32; KIN_BASE_DIM]; 12];
        for (t, row) in kin_seq.iter_mut().enumerate() {
            for (c, v) in row.iter_mut().enumerate() {
                *v = ((t as f32) * 0.13 + (c as f32) * 0.07).sin();
            }
        }

        let mut st_u20 = CausalFeatureState::new();
        let mut st_v1 = CausalFeatureState::new();
        let mut st_v2 = CausalFeatureState::new();
        let mut st_r4 = CausalFeatureState::new();
        let mut bu20 = [0.0f32; FPINST08_IN];
        let mut bv1 = [0.0f32; FPINST07_IN];
        let mut bv2 = [0.0f32; FPINST07_IN];
        let mut br4 = [0.0f32; FPINST06_IN];

        let mut max_err = 0.0f32;
        for t in 0..12 {
            st_u20.push_frame(RootVariant::U20, &kin_seq[t], hips[t], LEG_LEN, DT, &mut bu20).unwrap();
            st_v1.push_frame(RootVariant::V1, &kin_seq[t], hips[t], LEG_LEN, DT, &mut bv1).unwrap();
            st_v2.push_frame(RootVariant::V2, &kin_seq[t], hips[t], LEG_LEN, DT, &mut bv2).unwrap();
            st_r4.push_frame(RootVariant::R4, &kin_seq[t], hips[t], LEG_LEN, DT, &mut br4).unwrap();

            // Verify exact kin72 layout [x, d1, d1_m1, d1_m2].
            for c in 0..KIN_BASE_DIM {
                assert_eq!(bu20[c], kin_seq[t][c]);
                let d1 = if t >= 1 { kin_seq[t][c] - kin_seq[t - 1][c] } else { 0.0 };
                let d1m1 = if t >= 2 { kin_seq[t - 1][c] - kin_seq[t - 2][c] } else { 0.0 };
                let d1m2 = if t >= 3 { kin_seq[t - 2][c] - kin_seq[t - 3][c] } else { 0.0 };
                assert_eq!(bu20[18 + c], d1);
                assert_eq!(bu20[36 + c], d1m1);
                assert_eq!(bu20[54 + c], d1m2);
            }

            // Cross-check R4 / V1 / V2 projections against U20.
            assert_eq!(&br4[72..76], &bu20[72..76]);
            assert_eq!(&bv1[72..88], &bu20[72..88]);
            let expected_v2 = [
                bu20[72], bu20[73], bu20[74], bu20[75], bu20[76], bu20[77], bu20[78], bu20[79],
                bu20[88], bu20[89], bu20[82], bu20[83], bu20[90], bu20[91], bu20[86], bu20[87],
            ];
            assert_eq!(&bv2[72..88], &expected_v2);
            assert_eq!(&bu20[92..96], &DEFAULT_INIT_LAG4);

            if let Some((_, ref_r)) = ref_rows.iter().find(|(rt, _)| *rt == t) {
                for i in 0..ROOT20_DIM {
                    let err = (bu20[72 + i] - ref_r[i]).abs();
                    max_err = max_err.max(err);
                    assert!(
                        err < 1e-4,
                        "parity mismatch t={t} root[{i}]: got={} ref={} err={err}",
                        bu20[72 + i],
                        ref_r[i]
                    );
                }
            }
        }
        println!("[parity ct36_root20] max_abs_err = {max_err:.3e}");
    }

    #[test]
    fn real_ct35_fpinst08_f16_end_to_end_and_bench() {
        const PATH: &str =
            "/Users/xmacbookm5/Projects/_artifacts/foreplay/instinct-ct35/instinct_ct35.fpinst08_f16";
        if !Path::new(PATH).exists() {
            println!("[skip] real CT35 artifact absent on this host: {PATH}");
            return;
        }
        let bytes = std::fs::read(PATH).expect("read ct35 f16");
        let model = FpinstModel::from_bytes(&bytes).expect("parse ct35 f16");
        assert_eq!(model.schema(), FpinstSchema::V08F16);
        assert_eq!(RootVariant::from_model(&model), Some(RootVariant::U20));

        let mut engine = FlowEngine::new(28);
        let mut feat = CausalFeatureState::new();
        let mut scratch = MlpScratch::new();
        let mut hyst = ContactHysteresis::default();
        let bus = FlowBus::default();
        let style = StyleVector::default();
        let joint_map = SkeletonJointMap {
            joints: core::array::from_fn(|k| Some(k + 1)),
            root: Some(0),
        };
        let mut pose = PoseFrame::new(28);
        let mut events = EventSink::new();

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
            let kin18 = pack_kin18(hips, Quat::IDENTITY, tips, 0.84);
            let (aux, locks) = eval_fpinst_causal(
                &mut engine,
                &model,
                &mut feat,
                &kin18,
                hips.to_array(),
                0.84,
                &style,
                1.5,
                1.0 / 30.0,
                &joint_map,
                &mut scratch,
                &mut hyst,
                &bus,
                &mut pose,
                &mut events,
            )
            .expect("u20 causal step");
            let norm = aux.sin_phase.hypot(aux.cos_phase);
            assert!(aux.sin_phase.is_finite() && aux.cos_phase.is_finite());
            assert!((norm - 1.0).abs() < 1e-4, "t={t} phase norm={norm}");
            assert!((0.0..=1.0).contains(&aux.left_foot_contact));
            assert!((0.0..=1.0).contains(&aux.right_foot_contact));
            for j in 1..=22 {
                assert!(pose.rot[j].is_finite(), "t={t} joint {j} non-finite");
                assert!((pose.rot[j].length() - 1.0).abs() < 1e-4, "t={t} joint {j} non-unit");
            }
            let _ = locks;
        }
        println!(
            "[smoke ct35_f16 60f] OK schema={:?} state_bytes={} last_lag4={:?}",
            model.schema(),
            core::mem::size_of::<CausalFeatureState>(),
            feat.lag4()
        );
    }

    #[test]
    fn bench_causal_feature_state_u20() {
        // Micro-bench: feature extraction only (10,000 frames, black_box, Apple M5 host).
        const ITERS: usize = 10_000;
        let mut samples = vec![0u64; ITERS];
        let mut st = CausalFeatureState::new();
        let mut buf = [0.0f32; FPINST08_IN];
        let kin18 = [0.15f32; KIN_BASE_DIM];
        // Warmup
        for t in 0..256 {
            let hp = [0.0, 0.9 + (t as f32 * 0.1).sin() * 0.05, t as f32 * 0.04];
            let _ = st.push_frame(
                RootVariant::U20,
                core::hint::black_box(&kin18),
                hp,
                0.85,
                1.0 / 30.0,
                &mut buf,
            );
        }
        for (t, slot) in samples.iter_mut().enumerate() {
            let hp = [0.0, 0.9 + (t as f32 * 0.1).sin() * 0.05, t as f32 * 0.04];
            let t0 = Instant::now();
            let n = st
                .push_frame(
                    RootVariant::U20,
                    core::hint::black_box(&kin18),
                    core::hint::black_box(hp),
                    core::hint::black_box(0.85),
                    core::hint::black_box(1.0 / 30.0),
                    &mut buf,
                )
                .unwrap();
            core::hint::black_box(&buf[..n]);
            *slot = t0.elapsed().as_nanos() as u64;
        }
        samples.sort_unstable();
        println!(
            "[bench CausalFeatureState::push_frame U20 host=Apple-M5 size={}B n={ITERS}] min={}ns p50={}ns p99={}ns",
            core::mem::size_of::<CausalFeatureState>(),
            samples[0],
            samples[ITERS / 2],
            samples[(ITERS * 99) / 100],
        );
    }
}
