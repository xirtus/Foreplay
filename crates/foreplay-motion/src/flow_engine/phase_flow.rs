// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Phase-conditioned online self-supervision runtime (`M4`) for Instinct FLOW.
//!
//! Combines:
//! - A caller-owned zero-alloc [`PhaseFlowScratch`] workspace allocated once at init.
//! - A sliding ring buffer of periodic phase observations fed into
//!   [`DeepPhasePae::encode_window_into`] (zero heap allocations per tick).
//! - Continuous 5-channel [`PhaseManifold`] oscillators spanning the learned
//!   `0.83–3.13 Hz` frequency bands, stepped smoothly by `dt` and lightly anchored
//!   toward live PAE updates using amplitude-gated circular deltas (no stalling or
//!   `0 / TAU` wrap snaps).
//! - Continuous, zero-clip-loop skeletal synthesis across [`AutonomicRegime`]
//!   transitions (`Walk`, `Stop`, `Talk`, `Flinch`), conditioned on
//!   `(heart_norm, fatigue, arousal)` via [`StyleVector`] and
//!   [`extract_posture_bias`].
//! - Momentum-conserving [`SpringInertializer`] transitions with per-tick peak
//!   angular velocity and steady-state ratio telemetry for C1 smoothness gating.

use crate::flow_engine::bus::StyleVector;
use crate::flow_engine::layer::own_joints;
use crate::flow_engine::phase::{
    DeepPhasePae, PaeError, PHASE_CHANNELS, PhaseChannel, PhaseManifold, wrap_phase_rad,
};
use crate::flow_engine::pose::{ContactFlags, MAX_JOINTS, PoseFrame, quat_log};
use crate::flow_engine::style_cond::extract_posture_bias;
use crate::flow_engine::transition::{FlowTransition, SpringInertializer};
use crate::skeleton::wrap_pi;
use bevy_math::{EulerRot, Quat, Vec3};

/// Default 5 learned `DeepPhase` frequency bands (`0.83–3.13 Hz`).
pub const DEFAULT_PAE_BAND_FREQS_HZ: [f32; PHASE_CHANNELS] = [0.83, 1.15, 1.48, 2.24, 3.13];

/// Default light anchoring rate toward live `DeepPhasePae` updates.
pub const DEFAULT_ANCHOR_ALPHA: f32 = 0.08;

/// Default joint count matching Foreplay's standard `own::skeleton()` rig.
pub const DEFAULT_JOINT_COUNT: usize = own_joints::COUNT;

/// Default kill-criterion ratio: peak transition angular velocity / steady walk velocity.
pub const DEFAULT_POP_KILL_RATIO: f32 = 2.5;

/// Minimum allowed oscillator frequency when anchoring to live PAE updates (Hz).
const MIN_ANCHORED_FREQ_HZ: f32 = 0.25;

/// Maximum allowed oscillator frequency when anchoring to live PAE updates (Hz).
const MAX_ANCHORED_FREQ_HZ: f32 = 3.60;

/// Maximum amplitude clamped into the internal oscillator state for safety.
const MAX_MANIFOLD_AMP: f32 = 10.0;

#[inline]
fn clamp01(v: f32) -> f32 {
    if v.is_finite() { v.clamp(0.0, 1.0) } else { 0.0 }
}

/// High-level autonomic behavioral regime driving continuous phase-conditioned synthesis.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum AutonomicRegime {
    #[default]
    Walk,
    Stop,
    Talk,
    Flinch,
}

impl AutonomicRegime {
    /// Short lowercase label for telemetry and diagnostics.
    #[inline]
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Walk => "walk",
            Self::Stop => "stop",
            Self::Talk => "talk",
            Self::Flinch => "flinch",
        }
    }

    /// Relative activation weights across the 5 learned `DeepPhase` bands (`0.83–3.13 Hz`).
    #[inline]
    #[must_use]
    pub const fn band_weights(self) -> [f32; PHASE_CHANNELS] {
        match self {
            Self::Walk => [0.35, 1.00, 0.72, 0.55, 0.30],
            Self::Stop => [0.45, 0.12, 0.08, 0.06, 0.10],
            Self::Talk => [0.55, 0.22, 0.65, 0.85, 0.60],
            Self::Flinch => [0.30, 0.25, 0.40, 0.60, 1.00],
        }
    }
}

/// Continuous autonomic physiology conditioning pose posture, cadence, and micro-tension.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AutonomicState {
    /// Normalized heart rate (`0.0` resting .. `1.0` peak exertion/startle).
    pub heart_norm: f32,
    /// Cumulative fatigue (`0.0` fresh .. `1.0` exhausted).
    pub fatigue: f32,
    /// Sympathetic arousal (`0.0` calm .. `1.0` alert/startled).
    pub arousal: f32,
}

impl Default for AutonomicState {
    #[inline]
    fn default() -> Self {
        Self { heart_norm: 0.20, fatigue: 0.10, arousal: 0.25 }
    }
}

impl AutonomicState {
    /// Construct a sanitized autonomic state with all fields clamped to `[0.0, 1.0]`.
    #[inline]
    #[must_use]
    pub fn new(heart_norm: f32, fatigue: f32, arousal: f32) -> Self {
        Self {
            heart_norm: clamp01(heart_norm),
            fatigue: clamp01(fatigue),
            arousal: clamp01(arousal),
        }
    }

    /// Map `(heart_norm, fatigue, arousal)` and active regime into a 12D [`StyleVector`].
    #[inline]
    #[must_use]
    pub fn to_style_vector(&self, regime: AutonomicRegime) -> StyleVector {
        let h = clamp01(self.heart_norm);
        let f = clamp01(self.fatigue);
        let a = clamp01(self.arousal);
        let (fear_bias, tension_bias, conf_bias, joy_bias) = match regime {
            AutonomicRegime::Walk => (0.05 * a, 0.18 * a, 0.45 * (1.0 - f), 0.10 * (1.0 - f)),
            AutonomicRegime::Stop => (0.05 * a, 0.10 * a, 0.35 * (1.0 - f), 0.05 * (1.0 - f)),
            AutonomicRegime::Talk => (0.04 * a, 0.12 * a, 0.50 * (1.0 - f), 0.28 * a),
            AutonomicRegime::Flinch => (0.65 * a + 0.25 * h, 0.70 * a + 0.20 * h, 0.0, 0.0),
        };
        StyleVector {
            fatigue: f,
            fear: fear_bias.clamp(0.0, 1.0),
            confidence: conf_bias.clamp(0.0, 1.0),
            anger: (0.15 * h * a).clamp(0.0, 1.0),
            sadness: (0.18 * f * (1.0 - a)).clamp(0.0, 1.0),
            joy: joy_bias.clamp(0.0, 1.0),
            injured_left: 0.0,
            injured_right: 0.0,
            age: 0.0,
            heaviness: (0.35 * f).clamp(0.0, 1.0),
            superhero_power: 0.0,
            martial_tension: tension_bias.clamp(0.0, 1.0),
        }
    }
}

/// Configuration parameters for [`PhaseFlowDriver`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PhaseFlowConfig {
    /// Active joint count written into [`PoseFrame`] (`1..=MAX_JOINTS`).
    pub joint_count: usize,
    /// Light anchoring factor toward live `DeepPhasePae` updates (`0.0..=1.0`).
    pub pae_anchor_alpha: f32,
    /// Run PAE encoding every `N` ticks inside [`PhaseFlowDriver::step`] (`>= 1`).
    pub pae_stride_ticks: u32,
    /// Whether to apply [`SpringInertializer`] across regime transitions.
    pub use_inertializer: bool,
    /// Spring-inertializer transition parameters.
    pub transition: FlowTransition,
    /// Initial / nominal frequencies for the 5 learned `DeepPhase` bands (Hz).
    pub band_freqs_hz: [f32; PHASE_CHANNELS],
    /// Amplitude threshold below which a channel suppresses phase pull/drift.
    pub idle_amp_eps: f32,
}

impl Default for PhaseFlowConfig {
    #[inline]
    fn default() -> Self {
        Self {
            joint_count: DEFAULT_JOINT_COUNT,
            pae_anchor_alpha: DEFAULT_ANCHOR_ALPHA,
            pae_stride_ticks: 2,
            use_inertializer: true,
            transition: FlowTransition {
                halflife_root: 0.16,
                halflife_limbs: 0.13,
                preserve_phase: true,
                preserve_momentum: true,
            },
            band_freqs_hz: DEFAULT_PAE_BAND_FREQS_HZ,
            idle_amp_eps: 1e-3,
        }
    }
}

/// Caller-owned reusable scratch buffers allocated **once** at init.
///
/// Guarantees zero heap allocations during per-tick phase encoding and pose synthesis.
#[derive(Clone, Debug)]
pub struct PhaseFlowScratch {
    /// Scratch buffer passed as `pooled` to [`DeepPhasePae::encode_window_into`].
    pub pooled: Vec<f32>,
    /// Scratch buffer passed as `x_norm` to [`DeepPhasePae::encode_window_into`].
    pub x_norm: Vec<f32>,
    /// Contiguous chronological window buffer (`window_frames * input_dim`).
    pub window: Vec<f32>,
    /// Raw synthesized pose target before inertialization.
    pub target: PoseFrame,
    /// Final output pose after optional inertialization.
    pub out: PoseFrame,
}

impl PhaseFlowScratch {
    /// Allocate reusable scratch workspace once for the given encoder and rig dimensions.
    #[must_use]
    pub fn new(
        window_frames: usize,
        input_dim: usize,
        hidden_dim: usize,
        joint_count: usize,
    ) -> Self {
        let win_len = window_frames.saturating_mul(input_dim);
        let joints = joint_count.clamp(1, MAX_JOINTS);
        Self {
            pooled: vec![0.0; hidden_dim],
            x_norm: vec![0.0; win_len],
            window: vec![0.0; win_len],
            target: PoseFrame::new(joints),
            out: PoseFrame::new(joints),
        }
    }

    /// Allocate reusable scratch workspace sized to a loaded [`DeepPhasePae`].
    #[must_use]
    pub fn for_pae(pae: &DeepPhasePae, joint_count: usize) -> Self {
        Self::new(pae.window_frames, pae.input_dim, pae.hidden_dim, joint_count)
    }

    /// Reset scratch contents in place without freeing or reallocating.
    pub fn clear(&mut self) {
        self.pooled.fill(0.0);
        self.x_norm.fill(0.0);
        self.window.fill(0.0);
        let jc = self.target.count();
        self.target = PoseFrame::new(jc);
        self.out = PoseFrame::new(jc);
    }
}

/// Per-tick kinematic & smoothness telemetry returned by [`PhaseFlowDriver`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PhaseFlowStep {
    /// Active autonomic regime for this tick.
    pub regime: AutonomicRegime,
    /// `true` if a regime change occurred on this tick.
    pub transitioned: bool,
    /// `true` if the internal 5-channel manifold was anchored by a PAE update on this tick.
    pub pae_updated: bool,
    /// Peak local joint angular velocity (rad/s) across active joints on this tick.
    pub peak_ang_vel_rad_s: f32,
    /// Joint index realizing [`Self::peak_ang_vel_rad_s`].
    pub peak_joint: usize,
    /// Reference steady-state walk peak angular velocity (rad/s).
    pub steady_state_vel_rad_s: f32,
    /// Ratio `peak_ang_vel_rad_s / steady_state_vel_rad_s` (C1 smoothness metric).
    pub velocity_ratio: f32,
    /// Remaining maximum joint angular offset inside the [`SpringInertializer`] (rad).
    pub inertializer_offset_rad: f32,
}

/// Online phase-conditioned motion driver owning a sliding observation ring buffer,
/// continuous 5-channel [`PhaseManifold`] oscillators, and a [`SpringInertializer`].
#[derive(Clone, Debug)]
pub struct PhaseFlowDriver {
    config: PhaseFlowConfig,
    window_frames: usize,
    input_dim: usize,
    ring: Vec<f32>,
    ring_head: usize,
    ring_filled: usize,
    manifold: PhaseManifold,
    inertializer: SpringInertializer,
    prev_out: PoseFrame,
    has_prev_out: bool,
    regime: AutonomicRegime,
    autonomic: AutonomicState,
    steady_walk_vel_rad_s: f32,
    tick_count: u64,
}

impl PhaseFlowDriver {
    /// Construct a driver with a pre-allocated ring buffer of `window_frames * input_dim`.
    #[must_use]
    pub fn new(mut config: PhaseFlowConfig, window_frames: usize, input_dim: usize) -> Self {
        config.joint_count = config.joint_count.clamp(1, MAX_JOINTS);
        config.pae_anchor_alpha = clamp01(config.pae_anchor_alpha);
        config.pae_stride_ticks = config.pae_stride_ticks.max(1);
        if !config.idle_amp_eps.is_finite() || config.idle_amp_eps < 0.0 {
            config.idle_amp_eps = 1e-3;
        }
        for f in &mut config.band_freqs_hz {
            if !f.is_finite() || *f <= 0.0 {
                *f = 1.0;
            } else {
                *f = f.clamp(MIN_ANCHORED_FREQ_HZ, MAX_ANCHORED_FREQ_HZ);
            }
        }
        let ring_len = window_frames.saturating_mul(input_dim);
        let init_amps = AutonomicRegime::Walk.band_weights();
        let manifold = PhaseManifold::from_arrays(init_amps, [0.0; PHASE_CHANNELS], config.band_freqs_hz);
        Self {
            inertializer: SpringInertializer::new(config.transition),
            prev_out: PoseFrame::new(config.joint_count),
            config,
            window_frames,
            input_dim,
            ring: vec![0.0; ring_len],
            ring_head: 0,
            ring_filled: 0,
            manifold,
            has_prev_out: false,
            regime: AutonomicRegime::Walk,
            autonomic: AutonomicState::default(),
            steady_walk_vel_rad_s: 0.0,
            tick_count: 0,
        }
    }

    /// Construct a driver sized directly to a loaded [`DeepPhasePae`].
    #[must_use]
    pub fn for_pae(pae: &DeepPhasePae, config: PhaseFlowConfig) -> Self {
        Self::new(config, pae.window_frames, pae.input_dim)
    }

    /// Reset oscillators, ring buffer, inertializer, and counters without reallocating.
    pub fn reset(&mut self) {
        self.ring.fill(0.0);
        self.ring_head = 0;
        self.ring_filled = 0;
        let init_amps = AutonomicRegime::Walk.band_weights();
        self.manifold =
            PhaseManifold::from_arrays(init_amps, [0.0; PHASE_CHANNELS], self.config.band_freqs_hz);
        self.inertializer.reset();
        self.prev_out = PoseFrame::new(self.config.joint_count);
        self.has_prev_out = false;
        self.regime = AutonomicRegime::Walk;
        self.autonomic = AutonomicState::default();
        self.steady_walk_vel_rad_s = 0.0;
        self.tick_count = 0;
    }

    #[inline]
    #[must_use]
    pub fn config(&self) -> &PhaseFlowConfig {
        &self.config
    }

    #[inline]
    pub fn set_use_inertializer(&mut self, enabled: bool) {
        self.config.use_inertializer = enabled;
        if !enabled {
            self.inertializer.reset();
        }
    }

    #[inline]
    #[must_use]
    pub fn manifold(&self) -> &PhaseManifold {
        &self.manifold
    }

    #[inline]
    #[must_use]
    pub fn inertializer(&self) -> &SpringInertializer {
        &self.inertializer
    }

    #[inline]
    #[must_use]
    pub fn regime(&self) -> AutonomicRegime {
        self.regime
    }

    #[inline]
    #[must_use]
    pub fn autonomic(&self) -> AutonomicState {
        self.autonomic
    }

    #[inline]
    #[must_use]
    pub fn steady_state_vel_rad_s(&self) -> f32 {
        self.steady_walk_vel_rad_s
    }

    #[inline]
    #[must_use]
    pub fn tick_count(&self) -> u64 {
        self.tick_count
    }

    #[inline]
    #[must_use]
    pub fn window_frames(&self) -> usize {
        self.window_frames
    }

    #[inline]
    #[must_use]
    pub fn input_dim(&self) -> usize {
        self.input_dim
    }

    #[inline]
    #[must_use]
    pub fn ring_filled(&self) -> usize {
        self.ring_filled
    }

    #[inline]
    #[must_use]
    pub fn is_window_full(&self) -> bool {
        self.window_frames > 0 && self.input_dim > 0 && self.ring_filled >= self.window_frames
    }

    /// Push one external observation frame (`len == input_dim`, extras ignored, missing zeroed)
    /// into the sliding ring buffer (zero allocations).
    pub fn push_observation(&mut self, frame: &[f32]) {
        if self.window_frames == 0 || self.input_dim == 0 || self.ring.is_empty() {
            return;
        }
        let start = self.ring_head * self.input_dim;
        let end = start + self.input_dim;
        let dst = &mut self.ring[start..end];
        let copy_n = frame.len().min(self.input_dim);
        for (i, slot) in dst.iter_mut().enumerate() {
            let v = if i < copy_n { frame[i] } else { 0.0 };
            *slot = if v.is_finite() { v } else { 0.0 };
        }
        self.ring_head = (self.ring_head + 1) % self.window_frames;
        if self.ring_filled < self.window_frames {
            self.ring_filled += 1;
        }
    }

    /// Synthesize a compact, finite self-supervised phase observation directly into the next
    /// ring-buffer slot from the live 5-channel oscillator and autonomic state (zero alloc).
    pub fn push_phase_observation(&mut self) {
        if self.window_frames == 0 || self.input_dim == 0 || self.ring.is_empty() {
            return;
        }
        let start = self.ring_head * self.input_dim;
        let end = start + self.input_dim;
        let weights = self.regime.band_weights();
        let energy = 0.35 + 0.65 * clamp01(self.autonomic.arousal * 0.6 + self.autonomic.heart_norm * 0.4);
        let fatigue_damp = 1.0 - 0.30 * clamp01(self.autonomic.fatigue);
        let scale = energy * fatigue_damp;

        for (c, slot) in self.ring[start..end].iter_mut().enumerate() {
            let ch_idx = c % PHASE_CHANNELS;
            let group = c / PHASE_CHANNELS;
            let ch = self.manifold.channels[ch_idx];
            let (s, cs) = ch.phase_rad.sin_cos();
            let env = weights[ch_idx] * scale;
            let val = match group {
                0 => env * s * 1.35,
                1 => env * cs * 1.25,
                2 => env * (ch.freq_hz * 0.45) * (s + 0.5 * cs),
                _ => env * 0.75 * (s * cs),
            };
            *slot = if val.is_finite() { val.clamp(-4.0, 4.0) } else { 0.0 };
        }

        self.ring_head = (self.ring_head + 1) % self.window_frames;
        if self.ring_filled < self.window_frames {
            self.ring_filled += 1;
        }
    }

    /// Copy the sliding ring buffer in chronological order (oldest -> newest) into `dst`.
    ///
    /// Returns the number of floats copied (`window_frames * input_dim` when `dst` is large enough).
    pub fn copy_window_into(&self, dst: &mut [f32]) -> usize {
        let total = self.window_frames.saturating_mul(self.input_dim);
        if total == 0 || dst.len() < total || self.ring.len() < total {
            return 0;
        }
        let split = self.ring_head * self.input_dim;
        let tail_len = total - split;
        dst[..tail_len].copy_from_slice(&self.ring[split..total]);
        if split > 0 {
            dst[tail_len..total].copy_from_slice(&self.ring[..split]);
        }
        total
    }

    /// Lightly anchor the continuous 5-channel [`PhaseManifold`] toward a live PAE estimate.
    ///
    /// Amplitudes and frequencies use bounded EMA blending; phase angles receive a gentle
    /// amplitude-gated circular pull (`wrap_pi`) so oscillators stay locked smoothly across
    /// `0 / TAU` without stalling on quasi-static windows.
    pub fn anchor_manifold(&mut self, observed: &PhaseManifold) {
        let alpha = clamp01(self.config.pae_anchor_alpha);
        if alpha <= 0.0 {
            return;
        }
        let phase_alpha = (alpha * 0.25).clamp(0.0, 0.15);
        for (dst, obs) in self.manifold.channels.iter_mut().zip(&observed.channels) {
            let obs_amp = if obs.amplitude.is_finite() {
                obs.amplitude.clamp(0.0, MAX_MANIFOLD_AMP)
            } else {
                0.0
            };
            let obs_freq = if obs.freq_hz.is_finite() && obs.freq_hz > 0.0 {
                obs.freq_hz.clamp(MIN_ANCHORED_FREQ_HZ, MAX_ANCHORED_FREQ_HZ)
            } else {
                dst.freq_hz
            };
            let new_amp = dst.amplitude + (obs_amp - dst.amplitude) * alpha;
            let new_freq = dst.freq_hz + (obs_freq - dst.freq_hz) * alpha;
            let new_phase = if obs_amp > self.config.idle_amp_eps && obs.phase_rad.is_finite() {
                let conf = obs_amp / (0.25 + obs_amp);
                let delta = wrap_pi(obs.phase_rad - dst.phase_rad);
                wrap_phase_rad(dst.phase_rad + delta * (phase_alpha * conf))
            } else {
                wrap_phase_rad(dst.phase_rad)
            };
            *dst = PhaseChannel::new(new_amp, new_phase, new_freq);
        }
    }

    /// Advance one tick using an optional live [`DeepPhasePae`] encoder (zero allocs per tick).
    ///
    /// Pushes a self-supervised observation into the sliding ring buffer, copies the window
    /// into `scratch.window`, encodes via [`DeepPhasePae::encode_window_into`] when the ring
    /// is full and `tick_count % pae_stride_ticks == 0`, lightly anchors the 5-channel
    /// oscillators, synthesizes the skeletal target, and applies [`SpringInertializer`].
    pub fn step(
        &mut self,
        regime: AutonomicRegime,
        autonomic: AutonomicState,
        dt: f32,
        pae: Option<&DeepPhasePae>,
        scratch: &mut PhaseFlowScratch,
    ) -> Result<PhaseFlowStep, PaeError> {
        self.autonomic = AutonomicState::new(autonomic.heart_norm, autonomic.fatigue, autonomic.arousal);
        self.push_phase_observation();

        let mut encoded = None;
        if let Some(model) = pae
            && self.is_window_full()
            && self.tick_count % u64::from(self.config.pae_stride_ticks) == 0
        {
            let expected = model
                .window_frames
                .checked_mul(model.input_dim)
                .ok_or(PaeError::PayloadTooLarge)?;
            let copied = self.copy_window_into(&mut scratch.window);
            if copied != expected {
                return Err(PaeError::InvalidDimension(copied));
            }
            encoded = Some(model.encode_window_into(
                &scratch.window[..expected],
                &mut scratch.pooled,
                &mut scratch.x_norm,
            )?);
        }

        Ok(self.step_with_observed(regime, self.autonomic, dt, encoded.as_ref(), scratch))
    }

    /// Advance one tick using an already-computed PAE [`PhaseManifold`] (zero allocs per tick).
    ///
    /// Useful when callers time [`DeepPhasePae::encode_window_into`] externally or share one
    /// encoding across multiple probes without double-evaluating the encoder.
    pub fn step_with_observed(
        &mut self,
        regime: AutonomicRegime,
        autonomic: AutonomicState,
        dt: f32,
        observed: Option<&PhaseManifold>,
        scratch: &mut PhaseFlowScratch,
    ) -> PhaseFlowStep {
        let safe_dt = if dt.is_finite() && dt > 0.0 {
            dt.min(0.25)
        } else {
            0.0
        };
        let clean_auto =
            AutonomicState::new(autonomic.heart_norm, autonomic.fatigue, autonomic.arousal);
        self.autonomic = clean_auto;

        let pae_updated = if let Some(obs) = observed {
            self.anchor_manifold(obs);
            true
        } else {
            false
        };

        // Lightly ease channel amplitudes toward the active regime envelope while advancing
        // phase continuously via dt and keeping wrapping strictly within [0, TAU).
        let target_amps = regime.band_weights();
        let amp_blend = if safe_dt > 0.0 { (safe_dt * 6.0).clamp(0.0, 1.0) } else { 0.0 };
        if amp_blend > 0.0 {
            for (ch, &ta) in self.manifold.channels.iter_mut().zip(&target_amps) {
                let target_a = ta * (0.55 + 0.45 * clean_auto.arousal);
                if observed.is_none() {
                    ch.amplitude += (target_a - ch.amplitude) * amp_blend;
                }
            }
        }
        // Always step with a tiny positive gate so idle channels don't drift erratically.
        let prev_manifold = self.manifold;
        if safe_dt > 0.0 {
            self.manifold.step_with_gate(safe_dt, self.config.idle_amp_eps);
        }

        let joint_count = self.config.joint_count.min(MAX_JOINTS);
        scratch.target.joint_count = joint_count as u8;
        scratch.out.joint_count = joint_count as u8;

        synthesize_pose(
            regime,
            clean_auto,
            &self.manifold,
            joint_count,
            &mut scratch.target,
        );

        let transitioned = self.has_prev_out && regime != self.regime;
        if transitioned {
            // Compute spike-free velocity of the *new* regime by comparing against the
            // new regime evaluated one step earlier (never across the regime seam).
            if safe_dt > 1e-6 {
                let mut prev_same_regime = PoseFrame::new(joint_count);
                synthesize_pose(
                    regime,
                    clean_auto,
                    &prev_manifold,
                    joint_count,
                    &mut prev_same_regime,
                );
                scratch.target.update_velocities_from(&prev_same_regime, safe_dt);
            } else {
                scratch.target.clear_velocities();
            }
            if self.config.use_inertializer {
                self.inertializer.transition(&self.prev_out, &scratch.target);
            } else {
                self.inertializer.reset();
            }
        } else if self.has_prev_out && safe_dt > 1e-6 {
            // Smooth within-regime angular velocity for momentum preservation on future switches.
            let mut prev_same_regime = PoseFrame::new(joint_count);
            synthesize_pose(
                regime,
                clean_auto,
                &prev_manifold,
                joint_count,
                &mut prev_same_regime,
            );
            scratch.target.update_velocities_from(&prev_same_regime, safe_dt);
        } else {
            scratch.target.clear_velocities();
        }

        scratch.out = scratch.target;
        if self.config.use_inertializer && safe_dt > 0.0 {
            self.inertializer.apply(&mut scratch.out, safe_dt);
        }
        // Keep embedded phase manifold synchronized with the continuous 5-channel oscillator.
        self.manifold.write_into_phase_state(&mut scratch.out.phase, 1);

        // Measure actual displayed peak joint angular velocity across active joints.
        let mut peak_ang_vel = 0.0f32;
        let mut peak_joint = 0usize;
        if self.has_prev_out && safe_dt > 1e-6 {
            let inv_dt = 1.0 / safe_dt;
            let n = scratch.out.count().min(self.prev_out.count());
            for j in 0..n {
                let d = quat_log(scratch.out.rot[j] * self.prev_out.rot[j].inverse());
                let speed = d.length() * inv_dt;
                if speed.is_finite() && speed > peak_ang_vel {
                    peak_ang_vel = speed;
                    peak_joint = j;
                }
            }
        }

        // Track steady-state walk peak angular velocity after a brief 4-tick settle.
        if regime == AutonomicRegime::Walk && !transitioned && self.tick_count >= 4 && peak_ang_vel > 0.05 {
            self.steady_walk_vel_rad_s = self.steady_walk_vel_rad_s.max(peak_ang_vel);
        }

        let velocity_ratio = if self.steady_walk_vel_rad_s > 1e-3 {
            peak_ang_vel / self.steady_walk_vel_rad_s
        } else {
            0.0
        };

        self.prev_out = scratch.out;
        self.has_prev_out = true;
        self.regime = regime;
        self.tick_count = self.tick_count.saturating_add(1);

        PhaseFlowStep {
            regime,
            transitioned,
            pae_updated,
            peak_ang_vel_rad_s: peak_ang_vel,
            peak_joint,
            steady_state_vel_rad_s: self.steady_walk_vel_rad_s,
            velocity_ratio,
            inertializer_offset_rad: self.inertializer.max_offset_rad(),
        }
    }
}

#[inline]
fn set_rot(pose: &mut PoseFrame, joint: usize, q: Quat) {
    if joint < pose.count() {
        let qn = q.normalize();
        pose.rot[joint] = if qn.is_finite() { qn } else { Quat::IDENTITY };
    }
}

#[inline]
fn euler_xyz(x: f32, y: f32, z: f32) -> Quat {
    Quat::from_euler(EulerRot::XYZ, x, y, z)
}

/// Smoothly bound arbitrary PAE channel amplitudes into a safe anatomical gain `[0.35, 1.0]`.
#[inline]
fn bounded_amp_gain(amp: f32) -> f32 {
    let a = if amp.is_finite() { amp.max(0.0) } else { 0.0 };
    (0.35 + 0.65 * (a / (0.75 + a))).clamp(0.35, 1.0)
}

/// Pure, deterministic, zero-alloc skeletal target synthesizer driven by the 5 learned
/// `DeepPhase` frequency bands (`ch0..ch4`) and autonomic physiology `(heart_norm, fatigue, arousal)`.
fn synthesize_pose(
    regime: AutonomicRegime,
    auto: AutonomicState,
    manifold: &PhaseManifold,
    joint_count: usize,
    out: &mut PoseFrame,
) {
    let jc = joint_count.clamp(1, MAX_JOINTS);
    out.joint_count = jc as u8;
    out.world_pos = Vec3::ZERO;
    out.world_yaw = 0.0;
    out.rot = [Quat::IDENTITY; MAX_JOINTS];
    out.contact = ContactFlags::NONE;
    manifold.write_into_phase_state(&mut out.phase, 1);

    let style = auto.to_style_vector(regime);
    let bias = extract_posture_bias(&style);

    let (s0, c0) = manifold.channels[0].phase_rad.sin_cos(); // ~0.83 Hz breath / weight shift
    let (s1, c1) = manifold.channels[1].phase_rad.sin_cos(); // ~1.15 Hz primary stride
    let (s2, c2) = manifold.channels[2].phase_rad.sin_cos(); // ~1.48 Hz knee / torso counter-twist
    let (s3, c3) = manifold.channels[3].phase_rad.sin_cos(); // ~2.24 Hz bounce / beat gestures
    let (s4, c4) = manifold.channels[4].phase_rad.sin_cos(); // ~3.13 Hz fine micro-motion / tremor

    let g0 = bounded_amp_gain(manifold.channels[0].amplitude);
    let g1 = bounded_amp_gain(manifold.channels[1].amplitude);
    let g2 = bounded_amp_gain(manifold.channels[2].amplitude);
    let g3 = bounded_amp_gain(manifold.channels[3].amplitude);
    let g4 = bounded_amp_gain(manifold.channels[4].amplitude);

    let heart = clamp01(auto.heart_norm);
    let fatigue = clamp01(auto.fatigue);
    let arousal = clamp01(auto.arousal);
    let breath_amp = (0.025 + 0.045 * heart) * g0;
    let tremor_amp = (0.008 + 0.032 * heart * arousal) * g4;

    match regime {
        AutonomicRegime::Walk => {
            let stride = (0.48 * bias.stride_scale).clamp(0.30, 0.58) * (0.80 + 0.20 * g1);
            let arm_swing = (0.38 * (1.0 - 0.25 * fatigue)) * (0.80 + 0.20 * g1);

            out.hips = Vec3::new(0.022 * s1 * g1, 0.94 + 0.022 * s3 * g3, 0.0);
            out.contact = if s1 <= 0.0 {
                ContactFlags::LEFT_FOOT
            } else {
                ContactFlags::RIGHT_FOOT
            };

            set_rot(out, own_joints::HIPS, euler_xyz(0.03 * c3 * g3, -0.09 * s1 * g1, 0.04 * c1 * g1));
            set_rot(
                out,
                own_joints::SPINE1,
                euler_xyz(bias.spine_lean_rad * 0.55 + breath_amp * s0, 0.07 * s1 * g1, -0.02 * c1),
            );
            set_rot(
                out,
                own_joints::SPINE2,
                euler_xyz(bias.spine_lean_rad * 0.30 + breath_amp * 0.6 * s0, 0.06 * s1 * g1, 0.0),
            );
            set_rot(out, own_joints::CHEST, euler_xyz(bias.spine_lean_rad * 0.20, 0.05 * s2 * g2, 0.0));
            set_rot(out, own_joints::NECK1, euler_xyz(bias.head_pitch_rad * 0.5, -0.04 * s1, 0.0));
            set_rot(out, own_joints::HEAD, euler_xyz(bias.head_pitch_rad * 0.5 + tremor_amp * s4, 0.03 * c0, 0.0));

            set_rot(out, own_joints::LEFT_SHOULDER, euler_xyz(0.0, 0.0, -bias.shoulder_drop * 1.6));
            set_rot(out, own_joints::RIGHT_SHOULDER, euler_xyz(0.0, 0.0, bias.shoulder_drop * 1.6));

            set_rot(out, own_joints::LEFT_ARM, euler_xyz(-arm_swing * s1, 0.0, 0.14));
            set_rot(out, own_joints::LEFT_FOREARM, euler_xyz(-0.28 - 0.14 * s1, 0.0, 0.0));
            set_rot(out, own_joints::LEFT_HAND, euler_xyz(0.05 * c4 * g4, 0.0, 0.0));

            set_rot(out, own_joints::RIGHT_ARM, euler_xyz(arm_swing * s1, 0.0, -0.14));
            set_rot(out, own_joints::RIGHT_FOREARM, euler_xyz(-0.28 + 0.14 * s1, 0.0, 0.0));
            set_rot(out, own_joints::RIGHT_HAND, euler_xyz(-0.05 * c4 * g4, 0.0, 0.0));

            set_rot(out, own_joints::LEFT_LEG, euler_xyz(stride * s1, 0.0, 0.0));
            set_rot(out, own_joints::LEFT_SHIN, euler_xyz(0.24 * (1.0 - c1) + 0.08 * s2 * g2, 0.0, 0.0));
            set_rot(out, own_joints::LEFT_FOOT, euler_xyz(-0.14 * s1 + 0.06 * c3 * g3, 0.0, 0.0));

            set_rot(out, own_joints::RIGHT_LEG, euler_xyz(-stride * s1, 0.0, 0.0));
            set_rot(out, own_joints::RIGHT_SHIN, euler_xyz(0.24 * (1.0 + c1) - 0.08 * s2 * g2, 0.0, 0.0));
            set_rot(out, own_joints::RIGHT_FOOT, euler_xyz(0.14 * s1 - 0.06 * c3 * g3, 0.0, 0.0));
        }
        AutonomicRegime::Stop => {
            out.hips = Vec3::new(0.012 * s0 * g0, 0.96 - 0.015 * fatigue + 0.006 * c0 * g0, 0.0);
            out.contact = ContactFlags::BOTH_FEET;

            set_rot(out, own_joints::HIPS, euler_xyz(0.0, 0.03 * s0 * g0, 0.015 * c0 * g0));
            set_rot(out, own_joints::SPINE1, euler_xyz(bias.spine_lean_rad * 0.6 + breath_amp * s0, 0.0, 0.0));
            set_rot(out, own_joints::SPINE2, euler_xyz(bias.spine_lean_rad * 0.3 + breath_amp * 0.8 * s0, 0.0, 0.0));
            set_rot(out, own_joints::CHEST, euler_xyz(breath_amp * 0.5 * c0, 0.02 * s0, 0.0));
            set_rot(out, own_joints::NECK1, euler_xyz(bias.head_pitch_rad * 0.5, 0.0, 0.0));
            set_rot(out, own_joints::HEAD, euler_xyz(bias.head_pitch_rad * 0.5 + 0.02 * s0 + tremor_amp * s4, 0.04 * s0, 0.0));

            set_rot(out, own_joints::LEFT_SHOULDER, euler_xyz(0.0, 0.0, -bias.shoulder_drop * 1.4));
            set_rot(out, own_joints::RIGHT_SHOULDER, euler_xyz(0.0, 0.0, bias.shoulder_drop * 1.4));

            set_rot(out, own_joints::LEFT_ARM, euler_xyz(-0.04 + 0.02 * s0, 0.0, 0.08));
            set_rot(out, own_joints::LEFT_FOREARM, euler_xyz(-0.12 - 0.02 * c0, 0.0, 0.0));
            set_rot(out, own_joints::RIGHT_ARM, euler_xyz(-0.04 + 0.02 * s0, 0.0, -0.08));
            set_rot(out, own_joints::RIGHT_FOREARM, euler_xyz(-0.12 - 0.02 * c0, 0.0, 0.0));

            set_rot(out, own_joints::LEFT_LEG, euler_xyz(-0.03, 0.0, 0.02));
            set_rot(out, own_joints::LEFT_SHIN, euler_xyz(0.06, 0.0, 0.0));
            set_rot(out, own_joints::LEFT_FOOT, euler_xyz(-0.03, 0.0, 0.0));
            set_rot(out, own_joints::RIGHT_LEG, euler_xyz(-0.03, 0.0, -0.02));
            set_rot(out, own_joints::RIGHT_SHIN, euler_xyz(0.06, 0.0, 0.0));
            set_rot(out, own_joints::RIGHT_FOOT, euler_xyz(-0.03, 0.0, 0.0));
        }
        AutonomicRegime::Talk => {
            let beat = 0.65 + 0.35 * arousal;
            out.hips = Vec3::new(0.018 * s0 * g0, 0.955 + 0.008 * c2 * g2, 0.0);
            out.contact = ContactFlags::BOTH_FEET;

            set_rot(out, own_joints::HIPS, euler_xyz(0.0, 0.06 * s0 * g0, 0.02 * c0 * g0));
            set_rot(
                out,
                own_joints::SPINE1,
                euler_xyz(0.06 + bias.spine_lean_rad * 0.4 + breath_amp * s0, 0.08 * s2 * g2 * beat, 0.0),
            );
            set_rot(out, own_joints::SPINE2, euler_xyz(0.04 + 0.04 * c3 * g3 * beat, 0.07 * s0 * g0, 0.0));
            set_rot(out, own_joints::CHEST, euler_xyz(0.03 * s3 * g3 * beat, -0.05 * c2 * g2, 0.0));
            set_rot(out, own_joints::NECK1, euler_xyz(0.06 * s3 * g3 * beat, 0.08 * s0 * g0, 0.03 * c2));
            set_rot(
                out,
                own_joints::HEAD,
                euler_xyz(0.08 * c3 * g3 * beat + 0.03 * s4 * g4, 0.12 * s0 * g0, -0.04 * s2 * g2),
            );

            set_rot(out, own_joints::LEFT_SHOULDER, euler_xyz(-0.06, 0.0, 0.05 - bias.shoulder_drop));
            set_rot(out, own_joints::RIGHT_SHOULDER, euler_xyz(-0.06, 0.0, -0.05 + bias.shoulder_drop));

            // Expressive co-speech arm & forearm beats driven by learned 1.48–3.13 Hz bands.
            set_rot(out, own_joints::LEFT_ARM, euler_xyz(-0.56 + 0.12 * s2 * g2 * beat, 0.10, 0.24 + 0.05 * c0));
            set_rot(out, own_joints::LEFT_FOREARM, euler_xyz(-0.78 + 0.16 * s3 * g3 * beat, 0.0, 0.06 * c2));
            set_rot(out, own_joints::LEFT_HAND, euler_xyz(0.10 * s4 * g4, 0.12 * c3 * g3, 0.0));

            set_rot(out, own_joints::RIGHT_ARM, euler_xyz(-0.64 + 0.14 * c2 * g2 * beat, -0.12, -0.26 - 0.05 * s0));
            set_rot(out, own_joints::RIGHT_FOREARM, euler_xyz(-0.84 + 0.16 * c3 * g3 * beat, 0.0, -0.06 * s2));
            set_rot(out, own_joints::RIGHT_HAND, euler_xyz(-0.10 * s4 * g4, -0.12 * c3 * g3, 0.0));

            set_rot(out, own_joints::LEFT_LEG, euler_xyz(-0.05, 0.05, 0.03));
            set_rot(out, own_joints::LEFT_SHIN, euler_xyz(0.10, 0.0, 0.0));
            set_rot(out, own_joints::LEFT_FOOT, euler_xyz(-0.05, 0.0, 0.0));
            set_rot(out, own_joints::RIGHT_LEG, euler_xyz(-0.04, -0.05, -0.03));
            set_rot(out, own_joints::RIGHT_SHIN, euler_xyz(0.08, 0.0, 0.0));
            set_rot(out, own_joints::RIGHT_FOOT, euler_xyz(-0.04, 0.0, 0.0));
        }
        AutonomicRegime::Flinch => {
            let recoil = 0.70 + 0.30 * arousal;
            out.hips = Vec3::new(-0.03, 0.87 - 0.02 * arousal, -0.06 * recoil);
            out.contact = ContactFlags::BOTH_FEET;

            set_rot(out, own_joints::HIPS, euler_xyz(-0.10 * recoil, -0.14 * recoil, 0.03 * s4 * g4));
            set_rot(out, own_joints::SPINE1, euler_xyz(0.24 * recoil + tremor_amp * s4, -0.12 * recoil, 0.04));
            set_rot(out, own_joints::SPINE2, euler_xyz(0.18 * recoil + breath_amp * s0, -0.08 * recoil, 0.0));
            set_rot(out, own_joints::CHEST, euler_xyz(0.12 * recoil, -0.06 * recoil, 0.0));
            set_rot(out, own_joints::NECK1, euler_xyz(0.22 * recoil, 0.16 * recoil, 0.05));
            set_rot(out, own_joints::HEAD, euler_xyz(-0.24 * recoil + tremor_amp * c4, 0.24 * recoil, -0.08));

            // Hunched protective shoulders and raised guard arms.
            set_rot(out, own_joints::LEFT_SHOULDER, euler_xyz(-0.12, 0.0, 0.20 * recoil));
            set_rot(out, own_joints::RIGHT_SHOULDER, euler_xyz(-0.12, 0.0, -0.20 * recoil));

            set_rot(out, own_joints::LEFT_ARM, euler_xyz(-0.98 * recoil + tremor_amp * s4, 0.28, 0.42));
            set_rot(out, own_joints::LEFT_FOREARM, euler_xyz(-1.38 * recoil, 0.0, -0.12));
            set_rot(out, own_joints::LEFT_HAND, euler_xyz(0.14 * s4 * g4, 0.0, 0.0));

            set_rot(out, own_joints::RIGHT_ARM, euler_xyz(-0.92 * recoil + tremor_amp * c4, -0.26, -0.40));
            set_rot(out, own_joints::RIGHT_FOREARM, euler_xyz(-1.32 * recoil, 0.0, 0.12));
            set_rot(out, own_joints::RIGHT_HAND, euler_xyz(-0.14 * s4 * g4, 0.0, 0.0));

            set_rot(out, own_joints::LEFT_LEG, euler_xyz(-0.28 * recoil, 0.0, 0.05));
            set_rot(out, own_joints::LEFT_SHIN, euler_xyz(0.46 * recoil, 0.0, 0.0));
            set_rot(out, own_joints::LEFT_FOOT, euler_xyz(-0.18 * recoil, 0.0, 0.0));
            set_rot(out, own_joints::RIGHT_LEG, euler_xyz(-0.24 * recoil, 0.0, -0.05));
            set_rot(out, own_joints::RIGHT_SHIN, euler_xyz(0.42 * recoil, 0.0, 0.0));
            set_rot(out, own_joints::RIGHT_FOOT, euler_xyz(-0.18 * recoil, 0.0, 0.0));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::f32::consts::TAU;

    fn test_pae() -> DeepPhasePae {
        let channels = PHASE_CHANNELS;
        let input_dim = 6;
        let window_frames = 12;
        let hidden_dim = 8;
        let kernel_size = 3;
        let enc_w_len = hidden_dim * input_dim * kernel_size;
        let proj_b_len = channels * 4;
        let proj_w_len = proj_b_len * hidden_dim;
        DeepPhasePae {
            channels,
            input_dim,
            window_frames,
            hidden_dim,
            kernel_size,
            sample_rate_hz: 30.0,
            metadata: "m4-test".into(),
            input_mean: vec![0.0; input_dim],
            input_std: vec![1.0; input_dim],
            enc_weight: (0..enc_w_len).map(|i| (i as f32 * 0.17).sin() * 0.15).collect(),
            enc_bias: vec![0.0; hidden_dim],
            proj_weight: (0..proj_w_len).map(|i| (i as f32 * 0.23).cos() * 0.15).collect(),
            proj_bias: vec![0.0; proj_b_len],
        }
    }

    fn regime_for_tick(tick: usize) -> (AutonomicRegime, AutonomicState) {
        if tick < 60 {
            (AutonomicRegime::Walk, AutonomicState::new(0.35, 0.15, 0.45))
        } else if tick < 100 {
            (AutonomicRegime::Stop, AutonomicState::new(0.20, 0.18, 0.20))
        } else if tick < 150 {
            (AutonomicRegime::Talk, AutonomicState::new(0.42, 0.22, 0.60))
        } else {
            (AutonomicRegime::Flinch, AutonomicState::new(0.88, 0.30, 0.95))
        }
    }

    #[test]
    fn zero_nan_over_200_tick_regime_sequence() {
        let pae = test_pae();
        let cfg = PhaseFlowConfig { pae_stride_ticks: 1, ..PhaseFlowConfig::default() };
        let mut driver = PhaseFlowDriver::for_pae(&pae, cfg);
        let mut scratch = PhaseFlowScratch::for_pae(&pae, cfg.joint_count);
        let dt = 1.0 / 60.0;

        for tick in 0..200 {
            let (regime, auto) = regime_for_tick(tick);
            let step = driver.step(regime, auto, dt, Some(&pae), &mut scratch).expect("step ok");
            assert!(step.peak_ang_vel_rad_s.is_finite());
            assert!(step.steady_state_vel_rad_s.is_finite());
            assert!(step.velocity_ratio.is_finite());
            assert!(step.inertializer_offset_rad.is_finite());
            assert!(scratch.out.hips.is_finite());
            assert!(scratch.out.hips_vel.is_finite());
            for j in 0..scratch.out.count() {
                assert!(scratch.out.rot[j].is_finite(), "NaN quat at tick={tick} j={j}");
                assert!(scratch.out.ang_vel[j].is_finite(), "NaN ang_vel at tick={tick} j={j}");
            }
            for ch in &driver.manifold().channels {
                assert!(ch.amplitude.is_finite() && ch.amplitude >= 0.0);
                assert!(ch.phase_rad.is_finite() && ch.phase_rad >= 0.0 && ch.phase_rad < TAU);
                assert!(ch.freq_hz.is_finite() && ch.freq_hz > 0.0);
            }
        }
    }

    #[test]
    fn smooth_phase_wrapping_across_two_pi() {
        let cfg = PhaseFlowConfig::default();
        let mut driver = PhaseFlowDriver::new(cfg, 8, 5);
        let mut scratch = PhaseFlowScratch::new(8, 5, 4, cfg.joint_count);
        let dt = 1.0 / 60.0;
        let auto = AutonomicState::default();

        let mut prev_xy = driver.manifold().to_manifold_2d();
        let mut wraps = 0usize;
        let mut prev_phase = driver.manifold().channels[1].phase_rad;

        for _ in 0..240 {
            let _ = driver.step_with_observed(AutonomicRegime::Walk, auto, dt, None, &mut scratch);
            let cur_phase = driver.manifold().channels[1].phase_rad;
            let cur_xy = driver.manifold().to_manifold_2d();
            assert!(cur_phase >= 0.0 && cur_phase < TAU);
            if cur_phase < prev_phase {
                wraps += 1;
            }
            // Chord distance on the 2D unit-like circle stays tiny even across the 0/TAU seam.
            let dx = cur_xy[1][0] - prev_xy[1][0];
            let dy = cur_xy[1][1] - prev_xy[1][1];
            let chord = (dx * dx + dy * dy).sqrt();
            assert!(chord < 0.20, "phase seam discontinuity detected: chord={chord}");
            prev_phase = cur_phase;
            prev_xy = cur_xy;
        }
        assert!(wraps >= 3, "expected multiple 2*PI wraps over 4s at ~1.15 Hz, got {wraps}");
    }

    #[test]
    fn deterministic_output_with_caller_owned_scratch() {
        let pae = test_pae();
        let cfg = PhaseFlowConfig { pae_stride_ticks: 1, ..PhaseFlowConfig::default() };
        let dt = 1.0 / 60.0;

        let mut d1 = PhaseFlowDriver::for_pae(&pae, cfg);
        let mut s1 = PhaseFlowScratch::for_pae(&pae, cfg.joint_count);
        let mut d2 = PhaseFlowDriver::for_pae(&pae, cfg);
        let mut s2 = PhaseFlowScratch::for_pae(&pae, cfg.joint_count);

        for tick in 0..120 {
            let (regime, auto) = regime_for_tick(tick);
            let r1 = d1.step(regime, auto, dt, Some(&pae), &mut s1).expect("run 1");
            let r2 = d2.step(regime, auto, dt, Some(&pae), &mut s2).expect("run 2");
            assert_eq!(r1, r2);
            assert_eq!(s1.out, s2.out);
        }

        // Reusing reset driver & cleared scratch matches initial run bit-for-bit.
        d1.reset();
        s1.clear();
        let mut d3 = PhaseFlowDriver::for_pae(&pae, cfg);
        let mut s3 = PhaseFlowScratch::for_pae(&pae, cfg.joint_count);
        for tick in 0..40 {
            let (regime, auto) = regime_for_tick(tick);
            let r1 = d1.step(regime, auto, dt, Some(&pae), &mut s1).expect("rerun");
            let r3 = d3.step(regime, auto, dt, Some(&pae), &mut s3).expect("fresh");
            assert_eq!(r1, r3);
            assert_eq!(s1.out, s3.out);
        }
    }

    #[test]
    fn detects_pop_when_inertializer_bypassed() {
        let dt = 1.0 / 60.0;
        let mut d_on = PhaseFlowDriver::new(
            PhaseFlowConfig { use_inertializer: true, ..PhaseFlowConfig::default() },
            8,
            5,
        );
        let mut s_on = PhaseFlowScratch::new(8, 5, 4, DEFAULT_JOINT_COUNT);

        let mut d_off = PhaseFlowDriver::new(
            PhaseFlowConfig { use_inertializer: false, ..PhaseFlowConfig::default() },
            8,
            5,
        );
        let mut s_off = PhaseFlowScratch::new(8, 5, 4, DEFAULT_JOINT_COUNT);

        let mut max_ratio_on = 0.0f32;
        let mut max_ratio_off = 0.0f32;

        for tick in 0..200 {
            let (regime, auto) = regime_for_tick(tick);
            let r_on = d_on.step_with_observed(regime, auto, dt, None, &mut s_on);
            let r_off = d_off.step_with_observed(regime, auto, dt, None, &mut s_off);
            if tick >= 60 {
                max_ratio_on = max_ratio_on.max(r_on.velocity_ratio);
                max_ratio_off = max_ratio_off.max(r_off.velocity_ratio);
            }
        }

        assert!(
            max_ratio_off > DEFAULT_POP_KILL_RATIO,
            "expected bypassed inertializer to trigger pop > {DEFAULT_POP_KILL_RATIO}x, got {max_ratio_off:.2}x"
        );
        assert!(
            max_ratio_on <= DEFAULT_POP_KILL_RATIO,
            "expected inertializer to stay <= {DEFAULT_POP_KILL_RATIO}x, got {max_ratio_on:.2}x"
        );
        assert!(
            max_ratio_on * 3.0 < max_ratio_off,
            "expected large smoothness gain: on={max_ratio_on:.2}x vs off={max_ratio_off:.2}x"
        );
    }
}
