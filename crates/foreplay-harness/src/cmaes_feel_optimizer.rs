// SPDX-License-Identifier: GPL-3.0-only
//! Real `10,000×` `(mu/mu_w, lambda)` CMA-ES `FeelSpec` Optimizer, Sensitivity Jacobians
//! & Platformer Softlock / Reachability Graph Prover (`foreplay-harness::cmaes_feel_optimizer`).
//!
//! Covers Roadmap `#283–#292` (`V2`):
//! 1. **Full Rank-$\mu$ / Diagonal `(mu/mu_w, lambda)` CMA-ES Optimizer (`CmaEsFeelOptimizer`)**:
//!    - Normalizes N-dimensional bounded parameter vectors ([`FeelParameterBound`]) into
//!      $[0, 1]^N$ box coordinates, adapts global step size $\sigma$ via cumulative step-size
//!      adaptation (CSA), updates rank-1 + rank-$\mu$ covariance matrix $C$, and maintains
//!      exact symmetric Jacobi eigendecomposition $C = B D^2 B^T$.
//!    - Tunes `gravity`, `jump_velocity`, `air_accel`, `drag`, `coyote_time_s`,
//!      `suspension_k`, `suspension_damping` over thousands of zero-allocation headless
//!      Velocity-Verlet / RK4 rollouts (`total_rollouts_evaluated`) to `< 1%` error on
//!      [`TargetJumpArcSpec`] and [`TargetVehicleStepResponse`].
//! 2. **Finite-Difference Sensitivity Jacobians (`compute_feel_jacobian`)**:
//!    - Computes central finite-difference $\partial \text{metric}_i / \partial \text{param}_j$
//!      plus normalized elasticity rankings identifying which feel knob controls each metric.
//! 3. **Automated Softlock & Impossible-Jump Prover (`prove_level_reachability_no_softlocks`)**:
//!    - Simulates deterministic jump/dash/coyote trajectories between 3D [`LevelPlatformNode`]s
//!      under a [`JumpCapabilityEnvelope`], builds the directed reachability graph, detects
//!      unreachable goals ([`ImpossibleJumpGap`]), and runs **Tarjan's Strongly Connected
//!      Components (SCC)** algorithm to catch trap/softlock sink components entering from
//!      `Spawn` with zero path to `Exit`/`Checkpoint` ([`LevelClearabilityProof`]).
//!
//! Zero `unsafe` code.

use std::collections::VecDeque;
use std::time::Instant;

use bevy_math::Vec3;
use serde::{Deserialize, Serialize};

/// Bounded N-dimensional tunable `FeelSpec` parameter.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FeelParameterBound {
    /// Parameter name (e.g., `"gravity"`, `"jump_velocity"`, `"air_accel"`, `"drag"`,
    /// `"coyote_time_s"`, `"suspension_k"`, `"suspension_damping"`).
    pub name: String,
    /// Inclusive lower bound.
    pub min: f32,
    /// Inclusive upper bound.
    pub max: f32,
    /// Initial value before CMA-ES optimization.
    pub initial: f32,
}

impl FeelParameterBound {
    /// Creates a new bounded parameter specification.
    #[must_use]
    pub fn new(name: impl Into<String>, min: f32, max: f32, initial: f32) -> Self {
        let (lo, hi) = if min <= max { (min, max) } else { (max, min) };
        let init = if initial.is_finite() {
            initial.clamp(lo, hi)
        } else {
            0.5 * (lo + hi)
        };
        Self {
            name: name.into(),
            min: lo,
            max: hi,
            initial: init,
        }
    }

    #[inline]
    fn encode_unit(&self, val: f32) -> f64 {
        let span = f64::from(self.max - self.min).max(1e-9);
        (f64::from(val - self.min) / span).clamp(0.0, 1.0)
    }

    #[inline]
    fn decode_unit(&self, u: f64) -> f32 {
        let span = f64::from(self.max - self.min);
        (f64::from(self.min) + u.clamp(0.0, 1.0) * span) as f32
    }
}

/// Covariance adaptation strategy for [`CmaEsFeelOptimizer`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum CmaEsMode {
    /// Full $(N \times N)$ rank-1 + rank-$\mu$ covariance matrix adaptation with Jacobi eigendecomposition.
    RankMuFullCovariance,
    /// Separable diagonal covariance adaptation (linear $O(N)$ scaling for high dimensions).
    DiagonalSeparable,
}

/// Configuration for [`CmaEsFeelOptimizer`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct CmaEsConfig {
    /// Maximum CMA-ES generations per solve.
    pub max_generations: usize,
    /// Population size $\lambda$; `None` selects Hansen's $4 + \lfloor 3 \ln N \rfloor$ (min `10`).
    pub population_size: Option<usize>,
    /// Initial normalized step size $\sigma_0$ in $[0, 1]^N$ box coordinates.
    pub initial_sigma: f64,
    /// Full rank-$\mu$ covariance or diagonal separable mode.
    pub mode: CmaEsMode,
    /// Number of deterministic rollouts evaluated per candidate (e.g., `1` for exact curve
    /// fitting, or `8..32` for `10,000×` multi-seed domain randomization sweeps).
    pub rollouts_per_candidate: usize,
    /// Deterministic PRNG seed.
    pub seed: u64,
    /// Early-exit objective loss threshold.
    pub target_loss_stop: f64,
    /// Fixed simulation timestep in seconds (`1/240` s by default).
    pub dt_secs: f32,
}

impl Default for CmaEsConfig {
    fn default() -> Self {
        Self {
            max_generations: 140,
            population_size: None,
            initial_sigma: 0.28,
            mode: CmaEsMode::RankMuFullCovariance,
            rollouts_per_candidate: 1,
            seed: 0xC0A3_5FEE_1000_0001,
            target_loss_stop: 1e-9,
            dt_secs: 1.0 / 240.0,
        }
    }
}

/// Designer jump trajectory specification solved by [`CmaEsFeelOptimizer::optimize_jump_arc`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct TargetJumpArcSpec {
    /// Desired peak jump apex height above takeoff plane in meters.
    pub target_apex_height_m: f32,
    /// Desired time from jump launch to peak apex in seconds.
    pub target_time_to_apex_s: f32,
    /// Desired horizontal distance covered upon landing back on takeoff plane in meters.
    pub target_horizontal_range_m: f32,
}

/// Simulated jump arc telemetry returned alongside [`FeelOptimizationResult`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct JumpArcMetrics {
    /// Achieved peak apex height in meters.
    pub apex_height_m: f32,
    /// Achieved time to apex in seconds.
    pub time_to_apex_s: f32,
    /// Achieved horizontal landing range in meters.
    pub horizontal_range_m: f32,
    /// Total airborne duration in seconds.
    pub flight_time_s: f32,
    /// Maximum relative error across `(apex_height_m, time_to_apex_s, horizontal_range_m)`.
    pub max_relative_error: f32,
    /// Simulation ticks executed.
    pub ticks_simulated: u64,
}

/// Designer vehicle suspension step-response target solved by [`CmaEsFeelOptimizer::optimize_vehicle_step`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct TargetVehicleStepResponse {
    /// Maximum tolerated fractional overshoot above unit step (`0.05` = 5%).
    pub max_overshoot: f32,
    /// Desired 2% settling time in seconds (`0.35` s).
    pub settle_time_s: f32,
}

/// Simulated 1-DOF quarter-car spring-damper telemetry.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct VehicleStepMetrics {
    /// Peak overshoot fraction `(max_y - 1.0).max(0.0)`.
    pub peak_overshoot: f32,
    /// Time after which response stays permanently within `±2%` of unit steady state.
    pub settle_time_s: f32,
    /// Final steady-state error `|y_end - 1.0|`.
    pub steady_state_error: f32,
    /// Combined relative target error (`0.0` when overshoot <= `max_overshoot` and settle time exact).
    pub relative_error: f32,
    /// Simulation ticks executed.
    pub ticks_simulated: u64,
}

/// Complete telemetry report emitted by [`CmaEsFeelOptimizer`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FeelOptimizationResult {
    /// Winning parameter vector aligned 1:1 with the input `FeelParameterBound` slice.
    pub best_params: Vec<f32>,
    /// Parameter names aligned 1:1 with `best_params`.
    pub param_names: Vec<String>,
    /// Objective loss at the initial parameter vector.
    pub initial_loss: f64,
    /// Lowest objective loss found.
    pub best_loss: f64,
    /// Generations executed.
    pub generations_run: usize,
    /// Total distinct candidate vectors evaluated.
    pub total_candidates_evaluated: usize,
    /// Total physics rollouts evaluated (`candidates * rollouts_per_candidate`).
    pub total_rollouts_evaluated: u64,
    /// Total fixed-step physics ticks simulated across all rollouts.
    pub total_ticks_simulated: u64,
    /// Simulated gameplay seconds (`total_ticks_simulated * dt_secs`).
    pub simulated_seconds: f64,
    /// Wall-clock duration in microseconds.
    pub wall_elapsed_us: u64,
    /// Achieved speedup factor relative to real-time (`simulated_seconds / wall_elapsed_secs`).
    pub speedup_vs_realtime: f64,
}

/// Finite-difference Jacobian matrix $\partial \text{metric}_i / \partial \text{param}_j$.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FeelSensitivityJacobian {
    /// Names of the input `FeelSpec` knobs (columns).
    pub param_names: Vec<String>,
    /// Names of the output gameplay metrics (rows).
    pub metric_names: Vec<String>,
    /// Raw partial derivatives `matrix[metric_idx][param_idx] = d(metric)/d(param)`.
    pub matrix: Vec<Vec<f32>>,
    /// Dimensionless normalized elasticities `(param_span / metric_scale) * d(metric)/d(param)`.
    pub normalized_matrix: Vec<Vec<f32>>,
}

impl FeelSensitivityJacobian {
    /// Looks up $\partial \text{metric} / \partial \text{param}$ by name.
    #[must_use]
    pub fn sensitivity(&self, metric_name: &str, param_name: &str) -> Option<f32> {
        let r = self.metric_names.iter().position(|m| m == metric_name)?;
        let c = self.param_names.iter().position(|p| p == param_name)?;
        self.matrix.get(r).and_then(|row| row.get(c)).copied()
    }

    /// Returns the parameter name with the largest absolute normalized elasticity for `metric_name`.
    #[must_use]
    pub fn dominant_knob_for_metric(&self, metric_name: &str) -> Option<(&str, f32)> {
        let r = self.metric_names.iter().position(|m| m == metric_name)?;
        let norm_row = self.normalized_matrix.get(r)?;
        let raw_row = self.matrix.get(r)?;
        let (best_idx, _) = norm_row
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))?;
        Some((self.param_names[best_idx].as_str(), raw_row[best_idx]))
    }
}

/// Resolved scalar physics parameters extracted from a `FeelParameterBound` slice.
#[derive(Clone, Copy, Debug)]
struct ResolvedFeelParams {
    gravity: f32,
    jump_velocity: f32,
    air_accel: f32,
    drag: f32,
    coyote_time_s: f32,
    suspension_k: f32,
    suspension_damping: f32,
}

impl Default for ResolvedFeelParams {
    fn default() -> Self {
        Self {
            gravity: 25.0,
            jump_velocity: 12.0,
            air_accel: 20.0,
            drag: 0.0,
            coyote_time_s: 0.10,
            suspension_k: 260.0,
            suspension_damping: 24.0,
        }
    }
}

impl ResolvedFeelParams {
    fn from_bounds(bounds: &[FeelParameterBound], values: &[f32]) -> Self {
        let mut p = Self::default();
        for (b, &v) in bounds.iter().zip(values.iter()) {
            let name = b.name.as_str();
            if name.contains("gravity") {
                p.gravity = v.abs().max(0.5);
            } else if name.contains("jump_vel") || name == "jump_velocity" {
                p.jump_velocity = v.max(0.1);
            } else if name.contains("air_accel") || name.contains("accel") {
                p.air_accel = v.max(0.0);
            } else if name.contains("drag") {
                p.drag = v.max(0.0);
            } else if name.contains("coyote") {
                p.coyote_time_s = v.max(0.0);
            } else if name.contains("suspension_k") || name.contains("stiffness") {
                p.suspension_k = v.max(1.0);
            } else if name.contains("suspension_damping") || name.contains("damping") {
                p.suspension_damping = v.max(0.0);
            }
        }
        p
    }
}

/// Evaluates a single deterministic jump arc rollout using exact Velocity-Verlet vertical
/// integration and sub-tick zero-crossing interpolation for smooth $C^1$ optimization.
#[must_use]
pub fn simulate_jump_arc_rollout(
    bounds: &[FeelParameterBound],
    values: &[f32],
    dt_secs: f32,
    wind_perturbation_x: f32,
) -> JumpArcMetrics {
    let p = ResolvedFeelParams::from_bounds(bounds, values);
    let dt = dt_secs.clamp(1e-4, 0.02);
    let g = p.gravity;

    let mut y = 0.0f32;
    let mut vy = p.jump_velocity;
    let mut x = 0.0f32;
    let mut vx = 0.0f32;

    let mut apex_height_m = 0.0f32;
    let mut time_to_apex_s = 0.0f32;
    let mut apex_found = false;
    let mut flight_time_s = 0.0f32;
    let mut horizontal_range_m = 0.0f32;
    let mut t = 0.0f32;
    let mut ticks = 0u64;
    let max_ticks = ((10.0 / dt).ceil() as u64).max(120);

    for _ in 0..max_ticks {
        ticks += 1;
        let prev_y = y;
        let prev_vy = vy;
        let prev_x = x;

        // Velocity-Verlet vertical step (exact for constant gravity).
        y = prev_y + prev_vy * dt - 0.5 * g * dt * dt;
        vy = prev_vy - g * dt;

        // Exponentially damped horizontal air acceleration (trapezoidal position update).
        let prev_vx = vx;
        let accel_eff = (p.air_accel + wind_perturbation_x).max(0.0);
        vx += accel_eff * dt;
        if p.drag > 0.0 {
            vx *= (-p.drag * dt).exp();
        }
        x = prev_x + 0.5 * (prev_vx + vx) * dt;

        // Interpolate exact apex crossing (prev_vy >= 0 && vy <= 0).
        if !apex_found && prev_vy >= 0.0 && vy <= 0.0 {
            let alpha = (prev_vy / (prev_vy - vy).max(1e-9)).clamp(0.0, 1.0);
            let tau = alpha * dt;
            time_to_apex_s = t + tau;
            apex_height_m = (prev_y + prev_vy * tau - 0.5 * g * tau * tau).max(0.0);
            apex_found = true;
        }

        // Interpolate exact landing crossing (y <= 0 while descending).
        if t > 0.0 && prev_y >= 0.0 && y <= 0.0 {
            let disc = (prev_vy * prev_vy + 2.0 * g * prev_y).max(0.0);
            let tau = ((prev_vy + disc.sqrt()) / g).clamp(0.0, dt);
            flight_time_s = t + tau;
            horizontal_range_m = prev_x + (x - prev_x) * (tau / dt);
            break;
        }

        t += dt;
    }

    if !apex_found {
        apex_height_m = y.max(0.0);
        time_to_apex_s = t;
    }
    if flight_time_s <= 0.0 {
        flight_time_s = t;
        horizontal_range_m = x;
    }

    JumpArcMetrics {
        apex_height_m,
        time_to_apex_s,
        horizontal_range_m,
        flight_time_s,
        max_relative_error: 0.0,
        ticks_simulated: ticks,
    }
}

/// Evaluates a 1-DOF quarter-car spring-damper unit step response $\ddot{y} = k(1 - y) - c\dot{y}$
/// using 4th-order Runge-Kutta (`RK4`) over a 2.0-second window.
#[must_use]
pub fn simulate_vehicle_step_rollout(
    bounds: &[FeelParameterBound],
    values: &[f32],
    dt_secs: f32,
    target: &TargetVehicleStepResponse,
) -> VehicleStepMetrics {
    let p = ResolvedFeelParams::from_bounds(bounds, values);
    let k = p.suspension_k;
    let c = p.suspension_damping;
    let dt = dt_secs.clamp(1e-4, 0.01);
    let total_time = 2.0f32;
    let steps = (total_time / dt).ceil() as u64;
    let band = 0.02f32;

    let mut y = 0.0f64;
    let mut v = 0.0f64;
    let k64 = f64::from(k);
    let c64 = f64::from(c);
    let dt64 = f64::from(dt);

    let deriv = |yy: f64, vv: f64| -> (f64, f64) { (vv, k64 * (1.0 - yy) - c64 * vv) };

    let mut max_y = 0.0f64;
    let mut last_outside_t = 0.0f32;

    for step in 0..steps {
        let (dy1, dv1) = deriv(y, v);
        let (dy2, dv2) = deriv(y + 0.5 * dt64 * dy1, v + 0.5 * dt64 * dv1);
        let (dy3, dv3) = deriv(y + 0.5 * dt64 * dy2, v + 0.5 * dt64 * dv2);
        let (dy4, dv4) = deriv(y + dt64 * dy3, v + dt64 * dv3);

        let prev_y = y;
        y += (dt64 / 6.0) * (dy1 + 2.0 * dy2 + 2.0 * dy3 + dy4);
        v += (dt64 / 6.0) * (dv1 + 2.0 * dv2 + 2.0 * dv3 + dv4);

        if y > max_y {
            max_y = y;
        }

        let err_prev = (prev_y - 1.0).abs();
        let err_curr = (y - 1.0).abs();
        let t_curr = ((step + 1) as f32) * dt;
        if err_curr > f64::from(band) {
            last_outside_t = t_curr;
        } else if err_prev > f64::from(band) {
            // Interpolate exact crossing of the ±2% settling band.
            let frac = ((err_prev - f64::from(band)) / (err_prev - err_curr).max(1e-12))
                .clamp(0.0, 1.0) as f32;
            last_outside_t = (step as f32) * dt + frac * dt;
        }
    }

    let peak_overshoot = (max_y - 1.0).max(0.0) as f32;
    let steady_state_error = (y - 1.0).abs() as f32;
    let overshoot_excess = (peak_overshoot - target.max_overshoot).max(0.0);
    let overshoot_rel = overshoot_excess / target.max_overshoot.max(0.01);
    let settle_rel = (last_outside_t - target.settle_time_s).abs() / target.settle_time_s.max(0.01);
    let relative_error = overshoot_rel.max(settle_rel).max(steady_state_error);

    VehicleStepMetrics {
        peak_overshoot,
        settle_time_s: last_outside_t,
        steady_state_error,
        relative_error,
        ticks_simulated: steps,
    }
}

/// Full $(\mu/\mu_w, \lambda)$ Rank-$\mu$ / Diagonal CMA-ES optimizer for continuous `FeelSpec` vectors.
#[derive(Clone, Debug)]
pub struct CmaEsFeelOptimizer {
    /// Optimizer configuration.
    pub config: CmaEsConfig,
}

impl Default for CmaEsFeelOptimizer {
    fn default() -> Self {
        Self::new(CmaEsConfig::default())
    }
}

impl CmaEsFeelOptimizer {
    /// Creates a new [`CmaEsFeelOptimizer`].
    #[must_use]
    pub fn new(config: CmaEsConfig) -> Self {
        Self { config }
    }

    /// Optimizes a bounded `FeelSpec` parameter vector against a [`TargetJumpArcSpec`]
    /// using CMA-ES over deterministic Velocity-Verlet rollouts.
    #[must_use]
    pub fn optimize_jump_arc(
        &self,
        bounds: &[FeelParameterBound],
        target: &TargetJumpArcSpec,
    ) -> (FeelOptimizationResult, JumpArcMetrics) {
        let dt = self.config.dt_secs;
        let result = self.optimize_with_rollout_batch(bounds, |params, rollout_seed| {
            // Small zero-mean wind noise when running multi-rollout robustness batches; 0 when 1 rollout.
            let wind = if self.config.rollouts_per_candidate > 1 {
                let mut s = rollout_seed;
                (next_unit_f64(&mut s) as f32 - 0.5) * 0.25
            } else {
                0.0
            };
            let m = simulate_jump_arc_rollout(bounds, params, dt, wind);
            let e_apex = f64::from(m.apex_height_m - target.target_apex_height_m)
                / f64::from(target.target_apex_height_m.abs().max(0.05));
            let e_time = f64::from(m.time_to_apex_s - target.target_time_to_apex_s)
                / f64::from(target.target_time_to_apex_s.abs().max(0.05));
            let e_range = f64::from(m.horizontal_range_m - target.target_horizontal_range_m)
                / f64::from(target.target_horizontal_range_m.abs().max(0.05));
            let loss = e_apex * e_apex + e_time * e_time + e_range * e_range;
            (loss, m.ticks_simulated)
        });

        let mut final_metrics = simulate_jump_arc_rollout(bounds, &result.best_params, dt, 0.0);
        let r_apex = (final_metrics.apex_height_m - target.target_apex_height_m).abs()
            / target.target_apex_height_m.abs().max(0.05);
        let r_time = (final_metrics.time_to_apex_s - target.target_time_to_apex_s).abs()
            / target.target_time_to_apex_s.abs().max(0.05);
        let r_range = (final_metrics.horizontal_range_m - target.target_horizontal_range_m).abs()
            / target.target_horizontal_range_m.abs().max(0.05);
        final_metrics.max_relative_error = r_apex.max(r_time).max(r_range);

        (result, final_metrics)
    }

    /// Optimizes suspension stiffness and damping against a [`TargetVehicleStepResponse`].
    #[must_use]
    pub fn optimize_vehicle_step(
        &self,
        bounds: &[FeelParameterBound],
        target: &TargetVehicleStepResponse,
    ) -> (FeelOptimizationResult, VehicleStepMetrics) {
        let dt = self.config.dt_secs;
        let result = self.optimize_with_rollout_batch(bounds, |params, _seed| {
            let m = simulate_vehicle_step_rollout(bounds, params, dt, target);
            let overshoot_excess = f64::from((m.peak_overshoot - target.max_overshoot).max(0.0))
                / f64::from(target.max_overshoot.max(0.01));
            let settle_err = f64::from(m.settle_time_s - target.settle_time_s)
                / f64::from(target.settle_time_s.max(0.01));
            let steady_err = f64::from(m.steady_state_error);
            let loss = 25.0 * overshoot_excess * overshoot_excess
                + settle_err * settle_err
                + 10.0 * steady_err * steady_err;
            (loss, m.ticks_simulated)
        });

        let metrics = simulate_vehicle_step_rollout(bounds, &result.best_params, dt, target);
        (result, metrics)
    }

    /// Core Hansen (2016) $(\mu/\mu_w, \lambda)$ CMA-ES solver over any deterministic rollout
    /// evaluation closure `eval_fn(params, rollout_seed) -> (loss, ticks_simulated)`.
    #[must_use]
    pub fn optimize_with_rollout_batch<F>(
        &self,
        bounds: &[FeelParameterBound],
        mut eval_fn: F,
    ) -> FeelOptimizationResult
    where
        F: FnMut(&[f32], u64) -> (f64, u64),
    {
        let start = Instant::now();
        let n = bounds.len();
        let param_names: Vec<String> = bounds.iter().map(|b| b.name.clone()).collect();
        let rollouts_per_cand = self.config.rollouts_per_candidate.max(1);

        let mut total_candidates_evaluated = 0usize;
        let mut total_rollouts_evaluated = 0u64;
        let mut total_ticks_simulated = 0u64;

        let mut evaluate_vec = |vals: &[f32], cand_seed: u64| -> f64 {
            let mut loss_sum = 0.0f64;
            for r in 0..rollouts_per_cand {
                let r_seed = cand_seed.wrapping_add((r as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
                    ^ 0xBF58_476D_1CE4_E5B9;
                let (loss, ticks) = eval_fn(vals, r_seed);
                loss_sum += if loss.is_finite() { loss } else { 1e12 };
                total_rollouts_evaluated += 1;
                total_ticks_simulated += ticks;
            }
            total_candidates_evaluated += 1;
            loss_sum / (rollouts_per_cand as f64)
        };

        if n == 0 {
            let init_loss = evaluate_vec(&[], self.config.seed);
            let wall_elapsed_us = start.elapsed().as_micros().max(1) as u64;
            let simulated_seconds = (total_ticks_simulated as f64) * f64::from(self.config.dt_secs);
            let speedup = simulated_seconds / ((wall_elapsed_us as f64) / 1_000_000.0);
            return FeelOptimizationResult {
                best_params: Vec::new(),
                param_names,
                initial_loss: init_loss,
                best_loss: init_loss,
                generations_run: 0,
                total_candidates_evaluated,
                total_rollouts_evaluated,
                total_ticks_simulated,
                simulated_seconds,
                wall_elapsed_us,
                speedup_vs_realtime: speedup,
            };
        }

        let init_vals: Vec<f32> = bounds
            .iter()
            .map(|b| b.initial.clamp(b.min, b.max))
            .collect();
        let initial_loss = evaluate_vec(&init_vals, self.config.seed);

        let mut mean: Vec<f64> = bounds
            .iter()
            .zip(init_vals.iter())
            .map(|(b, &v)| b.encode_unit(v))
            .collect();
        let mut best_params = init_vals;
        let mut best_loss = initial_loss;

        let n_f = n as f64;
        let lambda = self
            .config
            .population_size
            .unwrap_or_else(|| 4 + (3.0 * n_f.ln()).floor() as usize)
            .max(10);
        let mu = (lambda / 2).max(2);

        // Log-linear recombination weights.
        let raw_w: Vec<f64> = (0..mu)
            .map(|i| (mu as f64 + 0.5).ln() - ((i + 1) as f64).ln())
            .collect();
        let w_sum: f64 = raw_w.iter().sum();
        let weights: Vec<f64> = raw_w.iter().map(|&w| w / w_sum).collect();
        let mu_eff: f64 = 1.0 / weights.iter().map(|&w| w * w).sum::<f64>();

        // Hansen (2016) strategy hyperparameters.
        let c_sigma = (mu_eff + 2.0) / (n_f + mu_eff + 5.0);
        let d_sigma = 1.0 + 2.0 * (((mu_eff - 1.0) / (n_f + 1.0)).sqrt() - 1.0).max(0.0) + c_sigma;
        let c_c = (4.0 + mu_eff / n_f) / (n_f + 4.0 + 2.0 * mu_eff / n_f);
        let c_1 = 2.0 / ((n_f + 1.3).powi(2) + mu_eff);
        let c_mu =
            (1.0 - c_1).min(2.0 * (mu_eff - 2.0 + 1.0 / mu_eff) / ((n_f + 2.0).powi(2) + mu_eff));
        let chi_n = n_f.sqrt() * (1.0 - 1.0 / (4.0 * n_f) + 1.0 / (21.0 * n_f * n_f));

        let mut sigma = self.config.initial_sigma.clamp(1e-4, 1.0);
        let mut p_sigma = vec![0.0f64; n];
        let mut p_c = vec![0.0f64; n];

        // Identity covariance C = I, eigenvectors B = I, sqrt eigenvalues D = 1.
        let mut cov = vec![0.0f64; n * n];
        let mut basis = vec![0.0f64; n * n];
        let mut diag_d = vec![1.0f64; n];
        for i in 0..n {
            cov[i * n + i] = 1.0;
            basis[i * n + i] = 1.0;
        }

        let mut rng = self.config.seed ^ 0x517C_C1B7_2722_0A95;
        let mut generations_run = 0usize;

        struct SampledInd {
            x_unit: Vec<f64>,
            y_step: Vec<f64>,
            loss: f64,
        }

        for gen_idx in 0..self.config.max_generations {
            generations_run = gen_idx + 1;
            let mut pop: Vec<SampledInd> = Vec::with_capacity(lambda);

            for k in 0..lambda {
                let mut z = Vec::with_capacity(n);
                for _ in 0..n {
                    z.push(next_standard_normal_f64(&mut rng));
                }

                // y = B * (D * z)
                let mut y_raw = vec![0.0f64; n];
                for i in 0..n {
                    let mut acc = 0.0f64;
                    for j in 0..n {
                        acc += basis[i * n + j] * diag_d[j] * z[j];
                    }
                    y_raw[i] = acc;
                }

                // Clamp to unit box [0, 1]^N with gentle quadratic out-of-bounds penalty.
                let mut x_unit = vec![0.0f64; n];
                let mut y_step = vec![0.0f64; n];
                let mut box_penalty = 0.0f64;
                for i in 0..n {
                    let raw = mean[i] + sigma * y_raw[i];
                    let clamped = raw.clamp(0.0, 1.0);
                    let diff = raw - clamped;
                    box_penalty += diff * diff;
                    x_unit[i] = clamped;
                    y_step[i] = (clamped - mean[i]) / sigma.max(1e-12);
                }

                let decoded: Vec<f32> = bounds
                    .iter()
                    .zip(x_unit.iter())
                    .map(|(b, &u)| b.decode_unit(u))
                    .collect();

                let cand_seed = self.config.seed.wrapping_add(
                    ((gen_idx * lambda + k + 1) as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15),
                );
                let raw_loss = evaluate_vec(&decoded, cand_seed);
                let fitness = raw_loss + 0.05 * box_penalty;

                if raw_loss < best_loss {
                    best_loss = raw_loss;
                    best_params = decoded;
                }

                pop.push(SampledInd {
                    x_unit,
                    y_step,
                    loss: fitness,
                });
            }

            if best_loss <= self.config.target_loss_stop {
                break;
            }

            pop.sort_by(|a, b| a.loss.total_cmp(&b.loss));

            // 1. Recombine mean m_new = sum w_i x_i.
            let mut new_mean = vec![0.0f64; n];
            let mut y_w = vec![0.0f64; n];
            for (i, w) in weights.iter().enumerate() {
                for (dst, &src) in new_mean.iter_mut().zip(pop[i].x_unit.iter()) {
                    *dst += w * src;
                }
            }
            for j in 0..n {
                new_mean[j] = new_mean[j].clamp(0.0, 1.0);
                y_w[j] = (new_mean[j] - mean[j]) / sigma.max(1e-12);
            }
            mean = new_mean;

            // 2. Compute C^{-1/2} * y_w = B * D^{-1} * B^T * y_w.
            let mut bt_yw = vec![0.0f64; n];
            for j in 0..n {
                let mut acc = 0.0f64;
                for i in 0..n {
                    acc += basis[i * n + j] * y_w[i];
                }
                bt_yw[j] = acc / diag_d[j].max(1e-10);
            }
            let mut inv_sqrt_c_yw = vec![0.0f64; n];
            for i in 0..n {
                let mut acc = 0.0f64;
                for j in 0..n {
                    acc += basis[i * n + j] * bt_yw[j];
                }
                inv_sqrt_c_yw[i] = acc;
            }

            // 3. Update evolution path p_sigma and Heaviside stall guard h_sigma.
            let c_sig_factor = (c_sigma * (2.0 - c_sigma) * mu_eff).sqrt();
            let mut norm_p_sigma2 = 0.0f64;
            for i in 0..n {
                p_sigma[i] = (1.0 - c_sigma) * p_sigma[i] + c_sig_factor * inv_sqrt_c_yw[i];
                norm_p_sigma2 += p_sigma[i] * p_sigma[i];
            }
            let norm_p_sigma = norm_p_sigma2.sqrt();
            let gen_pow = 1.0 - (1.0 - c_sigma).powi((2 * (gen_idx + 1)) as i32);
            let h_sigma =
                if norm_p_sigma / gen_pow.max(1e-12).sqrt() < (1.4 + 2.0 / (n_f + 1.0)) * chi_n {
                    1.0
                } else {
                    0.0
                };

            // 4. Update evolution path p_c.
            let c_c_factor = h_sigma * (c_c * (2.0 - c_c) * mu_eff).sqrt();
            for i in 0..n {
                p_c[i] = (1.0 - c_c) * p_c[i] + c_c_factor * y_w[i];
            }

            // 5. Rank-1 + Rank-mu covariance update.
            let decay = 1.0 - c_1 - c_mu + (1.0 - h_sigma) * c_1 * c_c * (2.0 - c_c);
            for i in 0..n {
                for j in i..n {
                    let mut rank_mu_ij = 0.0f64;
                    for (m_idx, &w) in weights.iter().enumerate() {
                        rank_mu_ij += w * pop[m_idx].y_step[i] * pop[m_idx].y_step[j];
                    }
                    let updated =
                        decay * cov[i * n + j] + c_1 * p_c[i] * p_c[j] + c_mu * rank_mu_ij;
                    cov[i * n + j] = updated;
                    cov[j * n + i] = updated;
                }
            }

            if self.config.mode == CmaEsMode::DiagonalSeparable {
                for i in 0..n {
                    for j in 0..n {
                        if i != j {
                            cov[i * n + j] = 0.0;
                        }
                    }
                    diag_d[i] = cov[i * n + i].clamp(1e-16, 1e8).sqrt();
                }
            } else {
                jacobi_eigen_symmetric(&cov, n, &mut basis, &mut diag_d);
            }

            // 6. Step-size adaptation.
            sigma = (sigma * ((c_sigma / d_sigma) * (norm_p_sigma / chi_n - 1.0)).exp())
                .clamp(1e-7, 1.5);
        }

        let wall_elapsed_us = start.elapsed().as_micros().max(1) as u64;
        let simulated_seconds = (total_ticks_simulated as f64) * f64::from(self.config.dt_secs);
        let speedup_vs_realtime = simulated_seconds / ((wall_elapsed_us as f64) / 1_000_000.0);

        FeelOptimizationResult {
            best_params,
            param_names,
            initial_loss,
            best_loss,
            generations_run,
            total_candidates_evaluated,
            total_rollouts_evaluated,
            total_ticks_simulated,
            simulated_seconds,
            wall_elapsed_us,
            speedup_vs_realtime,
        }
    }
}

/// Computes symmetric Jacobi eigendecomposition $C = B D^2 B^T$ for $N \times N$ covariance matrix.
fn jacobi_eigen_symmetric(cov: &[f64], n: usize, basis: &mut [f64], diag_d: &mut [f64]) {
    let mut a = cov.to_vec();
    for i in 0..n {
        for j in 0..n {
            basis[i * n + j] = if i == j { 1.0 } else { 0.0 };
        }
    }

    let max_sweeps = (n * n * 6).max(16);
    for _ in 0..max_sweeps {
        let mut p = 0usize;
        let mut q = 0usize;
        let mut max_off = 0.0f64;
        for i in 0..n {
            for j in (i + 1)..n {
                let v = a[i * n + j].abs();
                if v > max_off {
                    max_off = v;
                    p = i;
                    q = j;
                }
            }
        }
        if max_off <= 1e-12 {
            break;
        }

        let app = a[p * n + p];
        let aqq = a[q * n + q];
        let apq = a[p * n + q];
        let tau = (aqq - app) / (2.0 * apq);
        let t = if tau >= 0.0 {
            1.0 / (tau + (1.0 + tau * tau).sqrt())
        } else {
            -1.0 / (-tau + (1.0 + tau * tau).sqrt())
        };
        let c = 1.0 / (1.0 + t * t).sqrt();
        let s = t * c;

        a[p * n + p] = app - t * apq;
        a[q * n + q] = aqq + t * apq;
        a[p * n + q] = 0.0;
        a[q * n + p] = 0.0;

        for r in 0..n {
            if r != p && r != q {
                let arp = a[r * n + p];
                let arq = a[r * n + q];
                let new_rp = c * arp - s * arq;
                let new_rq = s * arp + c * arq;
                a[r * n + p] = new_rp;
                a[p * n + r] = new_rp;
                a[r * n + q] = new_rq;
                a[q * n + r] = new_rq;
            }
        }

        for r in 0..n {
            let brp = basis[r * n + p];
            let brq = basis[r * n + q];
            basis[r * n + p] = c * brp - s * brq;
            basis[r * n + q] = s * brp + c * brq;
        }
    }

    for i in 0..n {
        diag_d[i] = a[i * n + i].clamp(1e-16, 1e8).sqrt();
    }
}

/// Computes central finite-difference sensitivity Jacobians $\partial \text{metric}_i / \partial \text{param}_j$
/// for jump-arc feel metrics (`apex_height_m`, `time_to_apex_s`, `horizontal_range_m`).
#[must_use]
pub fn compute_feel_jacobian(
    bounds: &[FeelParameterBound],
    base_params: &[f32],
    dt_secs: f32,
) -> FeelSensitivityJacobian {
    let metric_names = vec![
        "apex_height_m".to_string(),
        "time_to_apex_s".to_string(),
        "horizontal_range_m".to_string(),
    ];
    let param_names: Vec<String> = bounds.iter().map(|b| b.name.clone()).collect();
    let n = bounds.len();
    let m_count = metric_names.len();

    let eval_metrics = |vals: &[f32]| -> [f32; 3] {
        let res = simulate_jump_arc_rollout(bounds, vals, dt_secs, 0.0);
        [
            res.apex_height_m,
            res.time_to_apex_s,
            res.horizontal_range_m,
        ]
    };

    let base_vals: Vec<f32> = bounds
        .iter()
        .enumerate()
        .map(|(i, b)| {
            base_params
                .get(i)
                .copied()
                .unwrap_or(b.initial)
                .clamp(b.min, b.max)
        })
        .collect();
    let base_out = eval_metrics(&base_vals);

    let mut matrix = vec![vec![0.0f32; n]; m_count];
    let mut normalized_matrix = vec![vec![0.0f32; n]; m_count];

    for (j, bound) in bounds.iter().enumerate() {
        let span = (bound.max - bound.min).abs().max(1e-4);
        let h = (span * 1e-3).max(1e-4);
        let x0 = base_vals[j];
        let x_plus = (x0 + h).min(bound.max);
        let x_minus = (x0 - h).max(bound.min);
        let denom = x_plus - x_minus;
        if denom <= 1e-7 {
            continue;
        }

        let mut plus_vals = base_vals.clone();
        plus_vals[j] = x_plus;
        let out_plus = eval_metrics(&plus_vals);

        let mut minus_vals = base_vals.clone();
        minus_vals[j] = x_minus;
        let out_minus = eval_metrics(&minus_vals);

        for i in 0..m_count {
            let deriv = (out_plus[i] - out_minus[i]) / denom;
            matrix[i][j] = deriv;
            let metric_scale = base_out[i].abs().max(1e-3);
            normalized_matrix[i][j] = deriv * (span / metric_scale);
        }
    }

    FeelSensitivityJacobian {
        param_names,
        metric_names,
        matrix,
        normalized_matrix,
    }
}

// ============================================================================
// Automated Platformer & Level Softlock / Impossible-Jump Reachability Prover
// ============================================================================

/// Semantic role of a platform node in the level reachability graph.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum LevelPlatformKind {
    /// Player starting platform.
    Spawn,
    /// Regular traversable platform or floor.
    Standard,
    /// Safe respawn checkpoint platform.
    Checkpoint,
    /// Level clear / goal exit platform.
    Exit,
}

/// 3D axis-aligned platform geometry for level reachability verification.
///
/// The walkable top surface sits at `y = center.y + half_extents.y` spanning
/// `[center.x - half_extents.x, center.x + half_extents.x]` ×
/// `[center.z - half_extents.z, center.z + half_extents.z]`.
#[derive(Clone, Debug, PartialEq)]
pub struct LevelPlatformNode {
    /// Stable platform identifier.
    pub id: u32,
    /// Designer-friendly label.
    pub name: String,
    /// Semantic platform classification.
    pub kind: LevelPlatformKind,
    /// World-space AABB center.
    pub center: Vec3,
    /// World-space AABB half-extents.
    pub half_extents: Vec3,
}

impl LevelPlatformNode {
    /// Constructs a platform node from center, half-extents, and kind.
    #[must_use]
    pub fn new(
        id: u32,
        name: impl Into<String>,
        kind: LevelPlatformKind,
        center: Vec3,
        half_extents: Vec3,
    ) -> Self {
        Self {
            id,
            name: name.into(),
            kind,
            center,
            half_extents: half_extents.max(Vec3::splat(0.05)),
        }
    }

    /// World-space Y height of the top walkable surface.
    #[inline]
    #[must_use]
    pub fn top_y(&self) -> f32 {
        self.center.y + self.half_extents.y
    }
}

/// Deterministic character locomotion/jump capability envelope derived from `FeelSpec`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct JumpCapabilityEnvelope {
    /// Downward gravity magnitude in m/s².
    pub gravity: f32,
    /// Initial vertical launch impulse in m/s.
    pub jump_velocity: f32,
    /// Maximum horizontal traversal speed in m/s.
    pub max_horizontal_speed: f32,
    /// Horizontal air acceleration in m/s².
    pub air_accel: f32,
    /// Horizontal aerodynamic drag ($1/s$).
    pub drag: f32,
    /// Ledge coyote-jump grace duration in seconds.
    pub coyote_time_s: f32,
    /// Optional mid-air dash horizontal distance in meters (`0.0` if no dash).
    pub dash_distance_m: f32,
    /// Number of mid-air double jumps allowed (`0` for single jump).
    pub max_air_jumps: u8,
    /// Character capsule horizontal radius in meters.
    pub player_radius: f32,
    /// Automatic step-up ledge tolerance in meters.
    pub step_up_height_m: f32,
}

impl Default for JumpCapabilityEnvelope {
    fn default() -> Self {
        Self {
            gravity: 25.0,
            jump_velocity: 11.5,
            max_horizontal_speed: 8.0,
            air_accel: 32.0,
            drag: 0.15,
            coyote_time_s: 0.12,
            dash_distance_m: 0.0,
            max_air_jumps: 0,
            player_radius: 0.35,
            step_up_height_m: 0.25,
        }
    }
}

impl JumpCapabilityEnvelope {
    /// Builds a [`JumpCapabilityEnvelope`] directly from an optimized `FeelParameterBound` vector.
    #[must_use]
    pub fn from_feel_params(
        bounds: &[FeelParameterBound],
        values: &[f32],
        max_horizontal_speed: f32,
        dash_distance_m: f32,
        max_air_jumps: u8,
    ) -> Self {
        let p = ResolvedFeelParams::from_bounds(bounds, values);
        Self {
            gravity: p.gravity,
            jump_velocity: p.jump_velocity,
            max_horizontal_speed: max_horizontal_speed.max(0.5),
            air_accel: p.air_accel,
            drag: p.drag,
            coyote_time_s: p.coyote_time_s,
            dash_distance_m: dash_distance_m.max(0.0),
            max_air_jumps,
            player_radius: 0.35,
            step_up_height_m: 0.25,
        }
    }

    /// Maximum flat-ground horizontal jump reach in meters (including coyote + dash).
    #[must_use]
    pub fn max_flat_jump_distance_m(&self) -> f32 {
        let total_air_time = (2.0 * self.jump_velocity / self.gravity.max(0.5))
            * (1.0 + f32::from(self.max_air_jumps) * 0.85);
        self.max_horizontal_speed * (total_air_time + self.coyote_time_s)
            + self.dash_distance_m
            + self.player_radius * 2.0
    }
}

/// Directed traversal edge verified by deterministic physics simulation.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ReachabilityEdge {
    /// Source platform index in input slice.
    pub from_idx: usize,
    /// Destination platform index in input slice.
    pub to_idx: usize,
    /// Source platform ID.
    pub from_id: u32,
    /// Destination platform ID.
    pub to_id: u32,
    /// Simulated traversal time in seconds.
    pub flight_time_s: f32,
    /// Peak height achieved during traversal.
    pub apex_y: f32,
}

/// Diagnostic identifying an unreachable `Exit` or `Checkpoint` goal platform.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ImpossibleJumpGap {
    /// Closest reachable source platform ID (from `Spawn`), if one exists.
    pub nearest_reachable_id: Option<u32>,
    /// Unreachable goal platform ID.
    pub target_goal_id: u32,
    /// Unreachable goal platform name.
    pub target_goal_name: String,
    /// Horizontal edge-to-edge gap in meters from nearest reachable platform.
    pub horizontal_gap_m: f32,
    /// Vertical height rise (`dst.top_y - src.top_y`) in meters.
    pub vertical_delta_m: f32,
    /// Envelope maximum flat horizontal jump reach in meters.
    pub max_flat_reach_m: f32,
}

/// Trap / softlock Strongly Connected Component reachable from `Spawn` with no path to `Exit`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SoftlockSinkComponent {
    /// Platform IDs forming the sink SCC.
    pub platform_ids: Vec<u32>,
    /// Platform names in the sink SCC.
    pub platform_names: Vec<String>,
    /// Reachable non-sink platform IDs that can drop/enter into this trap.
    pub entry_from_ids: Vec<u32>,
    /// Whether this component can reach any `Exit` platform (`false` for softlocks).
    pub can_reach_exit: bool,
    /// Whether this component can reach any `Checkpoint` platform.
    pub can_reach_checkpoint: bool,
}

/// Machine-verifiable reachability and softlock proof emitted by [`prove_level_reachability_no_softlocks`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LevelClearabilityProof {
    /// Total platforms analyzed.
    pub platform_count: usize,
    /// Verified directed traversal edges.
    pub edges: Vec<ReachabilityEdge>,
    /// Platform IDs reachable from at least one `Spawn`.
    pub reachable_from_spawn_ids: Vec<u32>,
    /// Unreachable goal platforms (`Exit` / `Checkpoint`).
    pub impossible_jump_gaps: Vec<ImpossibleJumpGap>,
    /// Tarjan SCC trap/softlock sinks reachable from `Spawn` with no escape to `Exit`.
    pub softlock_sinks: Vec<SoftlockSinkComponent>,
    /// All reachable platform IDs from which no `Exit` is reachable.
    pub trapped_platform_ids: Vec<u32>,
    /// `true` iff at least one `Exit` is reachable from `Spawn`.
    pub exit_reachable_from_spawn: bool,
    /// `true` iff zero reachable softlock sink components exist.
    pub is_softlock_free: bool,
    /// `true` iff `Spawn` exists, `Exit` exists, all goals are reachable, and zero softlocks exist.
    pub is_proven_clearable_without_softlocks: bool,
}

/// Simulates deterministic jump/dash/coyote trajectories between all 3D platforms in `platforms`,
/// constructs the directed reachability graph, and runs **Tarjan's SCC** algorithm to return a
/// [`LevelClearabilityProof`] detecting both [`ImpossibleJumpGap`]s and [`SoftlockSinkComponent`]s.
#[must_use]
pub fn prove_level_reachability_no_softlocks(
    platforms: &[LevelPlatformNode],
    envelope: &JumpCapabilityEnvelope,
) -> LevelClearabilityProof {
    let n = platforms.len();
    let mut adj = vec![Vec::<usize>::new(); n];
    let mut rev_adj = vec![Vec::<usize>::new(); n];
    let mut edges = Vec::new();

    for i in 0..n {
        for j in 0..n {
            if i == j {
                continue;
            }
            if let Some((flight_time_s, apex_y)) =
                simulate_platform_transition(platforms, i, j, envelope)
            {
                adj[i].push(j);
                rev_adj[j].push(i);
                edges.push(ReachabilityEdge {
                    from_idx: i,
                    to_idx: j,
                    from_id: platforms[i].id,
                    to_id: platforms[j].id,
                    flight_time_s,
                    apex_y,
                });
            }
        }
    }

    // 1. BFS forward from all Spawn platforms.
    let mut reachable_from_spawn = vec![false; n];
    let mut queue = VecDeque::new();
    for (idx, p) in platforms.iter().enumerate() {
        if p.kind == LevelPlatformKind::Spawn {
            reachable_from_spawn[idx] = true;
            queue.push_back(idx);
        }
    }
    while let Some(u) = queue.pop_front() {
        for &v in &adj[u] {
            if !reachable_from_spawn[v] {
                reachable_from_spawn[v] = true;
                queue.push_back(v);
            }
        }
    }

    // 2. Reverse BFS from Exit platforms and Checkpoint platforms.
    let can_reach_exit = reverse_bfs(n, &rev_adj, |idx| {
        platforms[idx].kind == LevelPlatformKind::Exit
    });
    let can_reach_checkpoint = reverse_bfs(n, &rev_adj, |idx| {
        platforms[idx].kind == LevelPlatformKind::Checkpoint
    });

    // 3. Detect unreachable goal platforms (Exit / Checkpoint).
    let max_flat_reach_m = envelope.max_flat_jump_distance_m();
    let mut impossible_jump_gaps = Vec::new();
    for (g_idx, goal) in platforms.iter().enumerate() {
        if matches!(
            goal.kind,
            LevelPlatformKind::Exit | LevelPlatformKind::Checkpoint
        ) && !reachable_from_spawn[g_idx]
        {
            let mut best_src: Option<(usize, f32, f32)> = None;
            for (s_idx, src) in platforms.iter().enumerate() {
                if !reachable_from_spawn[s_idx] {
                    continue;
                }
                let (_, _, gap_xz) = closest_top_edge_points(src, goal);
                let dy = goal.top_y() - src.top_y();
                let score = gap_xz + dy.max(0.0) * 1.5;
                let replace = match best_src {
                    None => true,
                    Some((_, prev_gap, prev_dy)) => score < prev_gap + prev_dy.max(0.0) * 1.5,
                };
                if replace {
                    best_src = Some((s_idx, gap_xz, dy));
                }
            }
            let (nearest_reachable_id, horizontal_gap_m, vertical_delta_m) = match best_src {
                Some((s_idx, gap, dy)) => (Some(platforms[s_idx].id), gap, dy),
                None => (None, f32::INFINITY, 0.0),
            };
            impossible_jump_gaps.push(ImpossibleJumpGap {
                nearest_reachable_id,
                target_goal_id: goal.id,
                target_goal_name: goal.name.clone(),
                horizontal_gap_m,
                vertical_delta_m,
                max_flat_reach_m,
            });
        }
    }

    // 4. Tarjan's Strongly Connected Components to catch softlock sink traps.
    let sccs = tarjan_sccs(n, &adj);
    let mut node_to_scc = vec![0usize; n];
    for (scc_id, comp) in sccs.iter().enumerate() {
        for &u in comp {
            node_to_scc[u] = scc_id;
        }
    }

    let has_exit_nodes = platforms.iter().any(|p| p.kind == LevelPlatformKind::Exit);

    let mut softlock_sinks = Vec::new();
    for (scc_id, comp) in sccs.iter().enumerate() {
        let scc_reachable = comp.iter().any(|&u| reachable_from_spawn[u]);
        if !scc_reachable {
            continue;
        }
        let scc_reaches_exit = comp.iter().any(|&u| can_reach_exit[u]);
        let scc_reaches_checkpoint = comp.iter().any(|&u| can_reach_checkpoint[u]);

        // Check if this SCC has zero outgoing edges to any *other* SCC (a true terminal sink),
        // AND cannot reach an Exit (or Checkpoint when no Exit is defined).
        let has_outgoing_scc_edge = comp
            .iter()
            .any(|&u| adj[u].iter().any(|&v| node_to_scc[v] != scc_id));

        let is_trapped = if has_exit_nodes {
            !scc_reaches_exit && !has_outgoing_scc_edge
        } else {
            !scc_reaches_checkpoint && !has_outgoing_scc_edge
        };

        if is_trapped {
            let mut entry_from_ids = Vec::new();
            for &u in comp {
                for &pred in &rev_adj[u] {
                    if node_to_scc[pred] != scc_id && reachable_from_spawn[pred] {
                        let pid = platforms[pred].id;
                        if !entry_from_ids.contains(&pid) {
                            entry_from_ids.push(pid);
                        }
                    }
                }
            }
            softlock_sinks.push(SoftlockSinkComponent {
                platform_ids: comp.iter().map(|&u| platforms[u].id).collect(),
                platform_names: comp.iter().map(|&u| platforms[u].name.clone()).collect(),
                entry_from_ids,
                can_reach_exit: scc_reaches_exit,
                can_reach_checkpoint: scc_reaches_checkpoint,
            });
        }
    }

    let trapped_platform_ids: Vec<u32> = (0..n)
        .filter(|&u| reachable_from_spawn[u] && !can_reach_exit[u])
        .map(|u| platforms[u].id)
        .collect();

    let reachable_from_spawn_ids: Vec<u32> = (0..n)
        .filter(|&u| reachable_from_spawn[u])
        .map(|u| platforms[u].id)
        .collect();

    let has_spawn = platforms.iter().any(|p| p.kind == LevelPlatformKind::Spawn);
    let exit_reachable_from_spawn = platforms
        .iter()
        .enumerate()
        .any(|(idx, p)| p.kind == LevelPlatformKind::Exit && reachable_from_spawn[idx]);
    let is_softlock_free = softlock_sinks.is_empty();
    let is_proven_clearable_without_softlocks = has_spawn
        && has_exit_nodes
        && exit_reachable_from_spawn
        && impossible_jump_gaps.is_empty()
        && is_softlock_free;

    LevelClearabilityProof {
        platform_count: n,
        edges,
        reachable_from_spawn_ids,
        impossible_jump_gaps,
        softlock_sinks,
        trapped_platform_ids,
        exit_reachable_from_spawn,
        is_softlock_free,
        is_proven_clearable_without_softlocks,
    }
}

fn reverse_bfs(n: usize, rev_adj: &[Vec<usize>], is_seed: impl Fn(usize) -> bool) -> Vec<bool> {
    let mut visited = vec![false; n];
    let mut q = VecDeque::new();
    for (idx, flag) in visited.iter_mut().enumerate() {
        if is_seed(idx) {
            *flag = true;
            q.push_back(idx);
        }
    }
    while let Some(u) = q.pop_front() {
        for &prev in &rev_adj[u] {
            if !visited[prev] {
                visited[prev] = true;
                q.push_back(prev);
            }
        }
    }
    visited
}

fn tarjan_sccs(n: usize, adj: &[Vec<usize>]) -> Vec<Vec<usize>> {
    struct Tarjan<'a> {
        adj: &'a [Vec<usize>],
        index: usize,
        indices: Vec<Option<usize>>,
        lowlink: Vec<usize>,
        on_stack: Vec<bool>,
        stack: Vec<usize>,
        sccs: Vec<Vec<usize>>,
    }

    impl<'a> Tarjan<'a> {
        fn strongconnect(&mut self, v: usize) {
            self.indices[v] = Some(self.index);
            self.lowlink[v] = self.index;
            self.index += 1;
            self.stack.push(v);
            self.on_stack[v] = true;

            for &w in &self.adj[v] {
                if self.indices[w].is_none() {
                    self.strongconnect(w);
                    self.lowlink[v] = self.lowlink[v].min(self.lowlink[w]);
                } else if self.on_stack[w]
                    && let Some(w_idx) = self.indices[w]
                {
                    self.lowlink[v] = self.lowlink[v].min(w_idx);
                }
            }

            if Some(self.lowlink[v]) == self.indices[v] {
                let mut comp = Vec::new();
                while let Some(w) = self.stack.pop() {
                    self.on_stack[w] = false;
                    comp.push(w);
                    if w == v {
                        break;
                    }
                }
                comp.sort_unstable();
                self.sccs.push(comp);
            }
        }
    }

    let mut state = Tarjan {
        adj,
        index: 0,
        indices: vec![None; n],
        lowlink: vec![0; n],
        on_stack: vec![false; n],
        stack: Vec::new(),
        sccs: Vec::new(),
    };

    for v in 0..n {
        if state.indices[v].is_none() {
            state.strongconnect(v);
        }
    }
    state.sccs
}

fn closest_interval_points(a0: f32, a1: f32, b0: f32, b1: f32) -> (f32, f32) {
    if a1 < b0 {
        (a1, b0)
    } else if b1 < a0 {
        (a0, b1)
    } else {
        let mid = 0.5 * (a0.max(b0) + a1.min(b1));
        (mid, mid)
    }
}

fn closest_top_edge_points(src: &LevelPlatformNode, dst: &LevelPlatformNode) -> (Vec3, Vec3, f32) {
    let (sx, tx) = closest_interval_points(
        src.center.x - src.half_extents.x,
        src.center.x + src.half_extents.x,
        dst.center.x - dst.half_extents.x,
        dst.center.x + dst.half_extents.x,
    );
    let (sz, tz) = closest_interval_points(
        src.center.z - src.half_extents.z,
        src.center.z + src.half_extents.z,
        dst.center.z - dst.half_extents.z,
        dst.center.z + dst.half_extents.z,
    );
    let p_src = Vec3::new(sx, src.top_y(), sz);
    let p_dst = Vec3::new(tx, dst.top_y(), tz);
    let gap_xz = ((tx - sx) * (tx - sx) + (tz - sz) * (tz - sz)).sqrt();
    (p_src, p_dst, gap_xz)
}

fn simulate_platform_transition(
    platforms: &[LevelPlatformNode],
    src_idx: usize,
    dst_idx: usize,
    env: &JumpCapabilityEnvelope,
) -> Option<(f32, f32)> {
    let src = &platforms[src_idx];
    let dst = &platforms[dst_idx];
    let (p_src, p_dst, gap_xz) = closest_top_edge_points(src, dst);
    let dst_top_y = dst.top_y();

    // Quick step-up / directly overlapping top-down drop check when XZ footprints touch/overlap.
    if gap_xz <= env.player_radius && src.top_y() + env.step_up_height_m >= dst_top_y {
        return Some((0.05, src.top_y().max(dst_top_y)));
    }

    // Aim slightly past the nearest edge into `dst`'s walkable interior so short jumps never
    // clip on the very lip, while still using `p_src` as the closest launch edge.
    let aim_x = 0.5 * (p_dst.x + dst.center.x);
    let aim_z = 0.5 * (p_dst.z + dst.center.z);
    let aim_vec = Vec3::new(aim_x - p_src.x, 0.0, aim_z - p_src.z);
    let aim_dist = aim_vec.length();
    let dir_xz = Vec3::new(p_dst.x - p_src.x, 0.0, p_dst.z - p_src.z);
    let u_xz = if aim_dist > 1e-5 {
        aim_vec / aim_dist
    } else if gap_xz > 1e-5 {
        dir_xz / gap_xz
    } else {
        Vec3::X
    };

    let dst_min_x = dst.center.x - dst.half_extents.x - env.player_radius;
    let dst_max_x = dst.center.x + dst.half_extents.x + env.player_radius;
    let dst_min_z = dst.center.z - dst.half_extents.z - env.player_radius;
    let dst_max_z = dst.center.z + dst.half_extents.z + env.player_radius;

    let dt = 1.0 / 120.0f32;
    let g = env.gravity.max(0.5);
    let dy = dst_top_y - src.top_y();

    // Estimate analytical flight time to compute an exact target speed so short/medium gaps do
    // not overshoot due to forcing 100% top speed.
    let disc = env.jump_velocity * env.jump_velocity - 2.0 * g * dy;
    let est_jump_time = if disc >= 0.0 {
        (env.jump_velocity + disc.sqrt()) / g
    } else {
        (2.0 * env.jump_velocity / g).max(0.2)
    };
    let opt_speed = (aim_dist / est_jump_time.max(0.08)).clamp(0.25, env.max_horizontal_speed);

    let max_coyote = (env.max_horizontal_speed * env.coyote_time_s).min(gap_xz);
    let has_abilities = env.dash_distance_m > 0.0 || env.max_air_jumps > 0;

    // Candidate trajectory profiles: (takeoff_coyote_ext, init_vy, speed_cap, allow_abilities)
    let mut profiles = [
        (0.0, env.jump_velocity, opt_speed, false),
        (
            max_coyote,
            env.jump_velocity,
            env.max_horizontal_speed,
            false,
        ),
        (0.0, env.jump_velocity, env.max_horizontal_speed, false),
        (
            0.0,
            env.jump_velocity,
            env.max_horizontal_speed * 0.5,
            false,
        ),
        (
            0.0,
            env.jump_velocity,
            env.max_horizontal_speed * 0.2,
            false,
        ),
        (
            max_coyote,
            env.jump_velocity,
            env.max_horizontal_speed,
            has_abilities,
        ),
        (0.0, 0.0, opt_speed.min(env.max_horizontal_speed), false),
    ];
    if dy > env.step_up_height_m {
        // Cannot walk-off drop to a higher platform without jumping.
        profiles[6].2 = 0.0;
    }

    for &(coyote_ext, vy0, speed_cap, use_abilities) in &profiles {
        if speed_cap <= 0.0 {
            continue;
        }
        if use_abilities && !has_abilities {
            continue;
        }
        let mut pos = Vec3::new(
            p_src.x + u_xz.x * coyote_ext,
            src.top_y(),
            p_src.z + u_xz.z * coyote_ext,
        );
        let mut vy = vy0;
        let mut vx_horiz = speed_cap;
        let mut air_jumps_left = if use_abilities { env.max_air_jumps } else { 0 };
        let mut dash_available = use_abilities && env.dash_distance_m > 0.0;
        let mut apex_y = pos.y;
        let mut t = 0.0f32;

        for _ in 0..960 {
            let prev_pos = pos;
            let prev_vy = vy;

            if dash_available && vy <= 0.0 {
                dash_available = false;
                pos += u_xz * env.dash_distance_m;
                vy = 0.0;
            } else if air_jumps_left > 0 && vy <= 0.0 {
                air_jumps_left -= 1;
                vy = env.jump_velocity;
            }

            vx_horiz = (vx_horiz + env.air_accel * dt).min(speed_cap);
            if env.drag > 0.0 {
                vx_horiz *= (-env.drag * dt).exp();
            }

            pos.x += u_xz.x * vx_horiz * dt;
            pos.z += u_xz.z * vx_horiz * dt;
            pos.y = prev_pos.y + vy * dt - 0.5 * g * dt * dt;
            vy -= g * dt;
            t += dt;
            apex_y = apex_y.max(pos.y);

            // Reject if trajectory collides inside a non-source, non-destination blocking platform.
            let blocked = platforms.iter().enumerate().any(|(idx, obs)| {
                if idx == src_idx || idx == dst_idx {
                    return false;
                }
                let in_x = pos.x > obs.center.x - obs.half_extents.x + 0.05
                    && pos.x < obs.center.x + obs.half_extents.x - 0.05;
                let in_z = pos.z > obs.center.z - obs.half_extents.z + 0.05
                    && pos.z < obs.center.z + obs.half_extents.z - 0.05;
                let in_y = pos.y >= obs.center.y - obs.half_extents.y && pos.y < obs.top_y() - 0.05;
                in_x && in_z && in_y
            });
            if blocked {
                break;
            }

            // Check landing on dst's top walkable slab while descending (or stepping onto top).
            let descending_hit = prev_vy <= 0.0 || vy <= 0.0;
            if descending_hit
                && prev_pos.y >= dst_top_y - 0.10
                && pos.y <= dst_top_y + env.step_up_height_m
            {
                let in_x = pos.x >= dst_min_x && pos.x <= dst_max_x;
                let in_z = pos.z >= dst_min_z && pos.z <= dst_max_z;
                if in_x && in_z {
                    return Some((t, apex_y));
                }
            }

            if pos.y < dst_top_y - 0.5 && vy < 0.0 && air_jumps_left == 0 && !dash_available {
                break;
            }
        }
    }

    None
}

#[inline]
fn xorshift64_star(state: &mut u64) -> u64 {
    let mut x = *state;
    if x == 0 {
        x = 0x9E37_79B9_7F4A_7C15;
    }
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    x.wrapping_mul(0x2545_F491_4F6C_DD1D)
}

#[inline]
fn next_unit_f64(state: &mut u64) -> f64 {
    let bits = xorshift64_star(state) >> 11;
    ((bits as f64) + 0.5) / ((1u64 << 53) as f64)
}

#[inline]
fn next_standard_normal_f64(state: &mut u64) -> f64 {
    let u1 = next_unit_f64(state).max(1e-12);
    let u2 = next_unit_f64(state);
    (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn jump_arc_bounds() -> Vec<FeelParameterBound> {
        vec![
            FeelParameterBound::new("gravity", 8.0, 60.0, 14.0),
            FeelParameterBound::new("jump_velocity", 4.0, 28.0, 8.0),
            FeelParameterBound::new("air_accel", 4.0, 80.0, 10.0),
            FeelParameterBound::new("drag", 0.0, 3.0, 0.8),
        ]
    }

    #[test]
    fn cmaes_converges_jump_arc_within_one_percent_error() {
        let bounds = jump_arc_bounds();
        let target = TargetJumpArcSpec {
            target_apex_height_m: 3.2,
            target_time_to_apex_s: 0.42,
            target_horizontal_range_m: 7.5,
        };
        let cfg = CmaEsConfig {
            max_generations: 160,
            population_size: Some(16),
            rollouts_per_candidate: 1,
            ..CmaEsConfig::default()
        };
        let optimizer = CmaEsFeelOptimizer::new(cfg);
        let (result, metrics) = optimizer.optimize_jump_arc(&bounds, &target);

        assert!(
            result.best_loss < result.initial_loss * 0.001,
            "CMA-ES must reduce loss >1000x: init={}, best={}",
            result.initial_loss,
            result.best_loss
        );
        assert!(
            metrics.max_relative_error < 0.01,
            "expected < 1% relative error on jump arc, got {:.4}% ({metrics:?})",
            metrics.max_relative_error * 100.0
        );
        assert!((metrics.apex_height_m - 3.2).abs() < 0.032);
        assert!((metrics.time_to_apex_s - 0.42).abs() < 0.0042);
        assert!((metrics.horizontal_range_m - 7.5).abs() < 0.075);
    }

    #[test]
    fn cmaes_exceeds_10000x_realtime_over_thousands_of_rollouts() {
        let bounds = jump_arc_bounds();
        let target = TargetJumpArcSpec {
            target_apex_height_m: 2.8,
            target_time_to_apex_s: 0.38,
            target_horizontal_range_m: 6.4,
        };
        let cfg = CmaEsConfig {
            max_generations: 100,
            population_size: Some(12),
            rollouts_per_candidate: 4, // 100 * 12 * 4 = 4,800 rollouts!
            target_loss_stop: 0.0,     // run full rollout sweep
            ..CmaEsConfig::default()
        };
        let optimizer = CmaEsFeelOptimizer::new(cfg);
        let (result, metrics) = optimizer.optimize_jump_arc(&bounds, &target);

        assert_eq!(result.total_rollouts_evaluated, 4_800 + 4);
        assert!(result.total_ticks_simulated > 500_000);
        assert!(
            result.speedup_vs_realtime > 10_000.0,
            "expected >10,000x real-time speedup, got {:.1}x",
            result.speedup_vs_realtime
        );
        assert!(metrics.max_relative_error < 0.05);
    }

    #[test]
    fn cmaes_diagonal_separable_mode_also_converges_cleanly() {
        let bounds = jump_arc_bounds();
        let target = TargetJumpArcSpec {
            target_apex_height_m: 3.2,
            target_time_to_apex_s: 0.42,
            target_horizontal_range_m: 7.5,
        };
        let cfg = CmaEsConfig {
            max_generations: 180,
            population_size: Some(16),
            mode: CmaEsMode::DiagonalSeparable,
            ..CmaEsConfig::default()
        };
        let optimizer = CmaEsFeelOptimizer::new(cfg);
        let (_, metrics) = optimizer.optimize_jump_arc(&bounds, &target);
        assert!(
            metrics.max_relative_error < 0.01,
            "diagonal CMA-ES expected <1% error, got {:.4}%",
            metrics.max_relative_error * 100.0
        );
    }

    #[test]
    fn cmaes_solves_vehicle_suspension_step_response_within_one_percent() {
        let bounds = vec![
            FeelParameterBound::new("suspension_k", 40.0, 500.0, 80.0),
            FeelParameterBound::new("suspension_damping", 2.0, 60.0, 5.0),
        ];
        let target = TargetVehicleStepResponse {
            max_overshoot: 0.05,
            settle_time_s: 0.35,
        };
        let cfg = CmaEsConfig {
            max_generations: 120,
            population_size: Some(14),
            ..CmaEsConfig::default()
        };
        let optimizer = CmaEsFeelOptimizer::new(cfg);
        let (_, metrics) = optimizer.optimize_vehicle_step(&bounds, &target);

        assert!(
            metrics.peak_overshoot <= target.max_overshoot + 1e-4,
            "overshoot exceeded cap: {}",
            metrics.peak_overshoot
        );
        assert!(
            (metrics.settle_time_s - target.settle_time_s).abs() / target.settle_time_s < 0.01,
            "settle_time_s missed target 0.35s: got {}",
            metrics.settle_time_s
        );
    }

    #[test]
    fn cmaes_is_bit_deterministic_for_identical_seed() {
        let bounds = jump_arc_bounds();
        let target = TargetJumpArcSpec {
            target_apex_height_m: 3.0,
            target_time_to_apex_s: 0.40,
            target_horizontal_range_m: 6.5,
        };
        let opt = CmaEsFeelOptimizer::default();
        let (a, ma) = opt.optimize_jump_arc(&bounds, &target);
        let (b, mb) = opt.optimize_jump_arc(&bounds, &target);
        assert_eq!(a.best_params, b.best_params);
        assert_eq!(a.best_loss, b.best_loss);
        assert_eq!(a.total_rollouts_evaluated, b.total_rollouts_evaluated);
        assert_eq!(ma, mb);
    }

    #[test]
    fn finite_difference_jacobian_matches_analytical_jump_derivatives() {
        let bounds = jump_arc_bounds();
        // g = 25, v0 = 15, air_accel = 20, drag = 0
        // Analytical: apex = v0^2 / (2g) = 4.5, d(apex)/d(v0) = v0/g = 0.6, d(apex)/d(g) = -v0^2/(2g^2) = -0.18
        let params = [25.0f32, 15.0, 20.0, 0.0];
        let jac = compute_feel_jacobian(&bounds, &params, 1.0 / 240.0);

        let d_apex_dv0 = jac.sensitivity("apex_height_m", "jump_velocity").unwrap();
        let d_apex_dg = jac.sensitivity("apex_height_m", "gravity").unwrap();
        let d_range_ddrag = jac.sensitivity("horizontal_range_m", "drag").unwrap();
        let d_range_da = jac.sensitivity("horizontal_range_m", "air_accel").unwrap();

        assert!(
            (d_apex_dv0 - 0.6).abs() < 0.02,
            "expected d(apex)/d(jump_vel) ~ 0.6, got {d_apex_dv0}"
        );
        assert!(
            (d_apex_dg + 0.18).abs() < 0.02,
            "expected d(apex)/d(gravity) ~ -0.18, got {d_apex_dg}"
        );
        assert!(
            d_range_ddrag < -0.5,
            "drag must strictly shrink horizontal range: {d_range_ddrag}"
        );
        assert!(
            d_range_da > 0.1,
            "air_accel must increase horizontal range: {d_range_da}"
        );

        let (dom_knob, _) = jac.dominant_knob_for_metric("horizontal_range_m").unwrap();
        assert!(!dom_knob.is_empty());
    }

    #[test]
    fn reachability_prover_certifies_clean_parkour_level() {
        let platforms = vec![
            LevelPlatformNode::new(
                0,
                "SpawnPad",
                LevelPlatformKind::Spawn,
                Vec3::new(0.0, 0.0, 0.0),
                Vec3::new(2.0, 0.5, 2.0),
            ),
            LevelPlatformNode::new(
                1,
                "Step1",
                LevelPlatformKind::Standard,
                Vec3::new(6.0, 1.0, 0.0),
                Vec3::new(1.5, 0.5, 2.0),
            ),
            LevelPlatformNode::new(
                2,
                "Checkpoint",
                LevelPlatformKind::Checkpoint,
                Vec3::new(12.0, 1.5, 0.0),
                Vec3::new(2.0, 0.5, 2.0),
            ),
            LevelPlatformNode::new(
                3,
                "ExitGoal",
                LevelPlatformKind::Exit,
                Vec3::new(18.0, 2.0, 0.0),
                Vec3::new(2.0, 0.5, 2.0),
            ),
        ];
        let env = JumpCapabilityEnvelope::default();
        let proof = prove_level_reachability_no_softlocks(&platforms, &env);

        assert!(proof.exit_reachable_from_spawn);
        assert!(proof.is_softlock_free);
        assert!(proof.is_proven_clearable_without_softlocks);
        assert!(proof.impossible_jump_gaps.is_empty());
        assert!(proof.softlock_sinks.is_empty());
        assert!(proof.trapped_platform_ids.is_empty());
    }

    #[test]
    fn reachability_prover_catches_impossible_20m_gap() {
        let platforms = vec![
            LevelPlatformNode::new(
                0,
                "SpawnPad",
                LevelPlatformKind::Spawn,
                Vec3::new(0.0, 0.0, 0.0),
                Vec3::new(2.0, 0.5, 2.0),
            ),
            LevelPlatformNode::new(
                1,
                "MidIsland",
                LevelPlatformKind::Standard,
                Vec3::new(6.0, 0.0, 0.0),
                Vec3::new(1.5, 0.5, 2.0),
            ),
            // Edge at x = 7.5 -> next edge at x = 27.5 => 20m impossible gap!
            LevelPlatformNode::new(
                2,
                "ImpossibleExit",
                LevelPlatformKind::Exit,
                Vec3::new(29.5, 0.0, 0.0),
                Vec3::new(2.0, 0.5, 2.0),
            ),
        ];
        let env = JumpCapabilityEnvelope::default();
        let proof = prove_level_reachability_no_softlocks(&platforms, &env);

        assert!(!proof.exit_reachable_from_spawn);
        assert!(!proof.is_proven_clearable_without_softlocks);
        assert_eq!(proof.impossible_jump_gaps.len(), 1);
        let gap = &proof.impossible_jump_gaps[0];
        assert_eq!(gap.target_goal_id, 2);
        assert_eq!(gap.nearest_reachable_id, Some(1));
        assert!((gap.horizontal_gap_m - 20.0).abs() < 1e-3);
        assert!(gap.horizontal_gap_m > gap.max_flat_reach_m);
    }

    #[test]
    fn reachability_prover_catches_deep_pit_softlock_sink_even_when_exit_exists() {
        let platforms = vec![
            LevelPlatformNode::new(
                0,
                "SpawnPad",
                LevelPlatformKind::Spawn,
                Vec3::new(0.0, 0.0, 0.0),
                Vec3::new(2.0, 0.5, 2.0),
            ),
            LevelPlatformNode::new(
                1,
                "Bridge",
                LevelPlatformKind::Standard,
                Vec3::new(5.5, 0.0, 0.0),
                Vec3::new(1.5, 0.5, 2.0),
            ),
            LevelPlatformNode::new(
                2,
                "GoalExit",
                LevelPlatformKind::Exit,
                Vec3::new(11.0, 0.0, 0.0),
                Vec3::new(2.0, 0.5, 2.0),
            ),
            // Deep pit below Bridge: player can jump down 20m into it, but cannot climb 20m back out!
            LevelPlatformNode::new(
                3,
                "DeepPitTrap",
                LevelPlatformKind::Standard,
                Vec3::new(5.5, -20.0, 4.0),
                Vec3::new(2.0, 0.5, 2.0),
            ),
        ];
        let env = JumpCapabilityEnvelope::default();
        let proof = prove_level_reachability_no_softlocks(&platforms, &env);

        assert!(
            proof.exit_reachable_from_spawn,
            "exit is reachable via bridge"
        );
        assert!(proof.impossible_jump_gaps.is_empty());
        assert!(
            !proof.is_softlock_free,
            "deep pit trap must be flagged as softlock"
        );
        assert!(!proof.is_proven_clearable_without_softlocks);
        assert_eq!(proof.softlock_sinks.len(), 1);
        assert_eq!(proof.softlock_sinks[0].platform_ids, vec![3]);
        assert!(!proof.softlock_sinks[0].can_reach_exit);
        assert!(proof.trapped_platform_ids.contains(&3));
    }

    #[test]
    fn reachability_prover_catches_multi_node_softlock_scc_cycle() {
        // PitA <-> PitB cycle 25m below Spawn: player can traverse between PitA and PitB forever,
        // yet has zero escape back up to Exit!
        let platforms = vec![
            LevelPlatformNode::new(
                0,
                "Spawn",
                LevelPlatformKind::Spawn,
                Vec3::new(0.0, 0.0, 0.0),
                Vec3::new(2.0, 0.5, 2.0),
            ),
            LevelPlatformNode::new(
                1,
                "Exit",
                LevelPlatformKind::Exit,
                Vec3::new(6.0, 0.0, 0.0),
                Vec3::new(2.0, 0.5, 2.0),
            ),
            LevelPlatformNode::new(
                10,
                "PitA",
                LevelPlatformKind::Standard,
                Vec3::new(0.0, -25.0, 4.0),
                Vec3::new(1.5, 0.5, 1.5),
            ),
            LevelPlatformNode::new(
                11,
                "PitB",
                LevelPlatformKind::Standard,
                Vec3::new(5.0, -25.0, 4.0),
                Vec3::new(1.5, 0.5, 1.5),
            ),
        ];
        let env = JumpCapabilityEnvelope::default();
        let proof = prove_level_reachability_no_softlocks(&platforms, &env);

        assert!(proof.exit_reachable_from_spawn);
        assert!(!proof.is_softlock_free);
        assert_eq!(proof.softlock_sinks.len(), 1);
        assert_eq!(proof.softlock_sinks[0].platform_ids, vec![10, 11]);
    }

    #[test]
    fn reachability_prover_dash_and_coyote_unlock_chasm_traversal() {
        let platforms = vec![
            LevelPlatformNode::new(
                0,
                "Spawn",
                LevelPlatformKind::Spawn,
                Vec3::new(0.0, 0.0, 0.0),
                Vec3::new(2.0, 0.5, 2.0),
            ),
            // Edge-to-edge gap is 11.0m: too wide for normal jump (~8.8m), clearable with 3.5m dash!
            LevelPlatformNode::new(
                1,
                "FarExit",
                LevelPlatformKind::Exit,
                Vec3::new(15.0, 0.0, 0.0),
                Vec3::new(2.0, 0.5, 2.0),
            ),
        ];
        let base_env = JumpCapabilityEnvelope::default();
        let proof_no_dash = prove_level_reachability_no_softlocks(&platforms, &base_env);
        assert!(!proof_no_dash.exit_reachable_from_spawn);

        let dash_env = JumpCapabilityEnvelope {
            dash_distance_m: 3.5,
            ..base_env
        };
        let proof_with_dash = prove_level_reachability_no_softlocks(&platforms, &dash_env);
        assert!(proof_with_dash.is_proven_clearable_without_softlocks);
    }
}
