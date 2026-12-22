// SPDX-License-Identifier: MPL-2.0
#![forbid(unsafe_code)]
//! Wildbet Moonshot #2: Differentiable Physics-to-Keyframe `Chebyshev-KAN` Reflex Policy (`< 16 KB`).
//!
//! Pure-Rust, zero-allocation, `O(1)` runtime reflex controller distilling [`KoopmanLqrBalance`]
//! active-ragdoll balance rollouts and [`VehicleImpactReflex`] collision/brace trajectories into
//! a compact `[6 -> 8 -> 6]` degree-4 Chebyshev Kolmogorov-Arnold Network (`1,976` bytes total,
//! well within the `16,384`-byte Wildbet Moonshot #2 budget).
//!
//! ## Architecture (`[6 -> 8 -> 6]`, degree `4`, `T_0..T_4`)
//! - **Input vector (`6D`):** `[com_offset_x, com_offset_z, com_vel_x, com_vel_z, torso_pitch_rad, torso_roll_rad]`
//! - **Layer 1 (`6 -> 8`):** `6 * 8 * 5 = 240` `f32` edge coeffs + `8` bias `f32`s (`248` `f32`s)
//! - **Layer 2 (`8 -> 6`):** `8 * 6 * 5 = 240` `f32` edge coeffs + `6` bias `f32`s (`246` `f32`s)
//! - **Output vector (`6D`):** `[hip_pitch_torque, hip_roll_torque, knee_stiffness, ankle_torque, arm_brace_gain, step_urgency]`
//! - **Total parameter footprint:** `494 * 4 = 1,976` bytes (`<= 16,384` bytes).
//!
//! Forward evaluation runs purely in Clenshaw's backward 3-term FMA recurrence (`T_0..T_4`) with
//! smooth algebraic squashing `sigma(s) = s / sqrt(1 + s^2)` (zero trig, zero `exp`, zero heap
//! allocations). Offline/online distillation uses exact closed-form Chebyshev derivatives
//! `dT_k(x)/dx = k * U_{k-1}(x)` via second-kind Clenshaw recurrence with monotonic backtracking
//! line search.

use bevy_math::Vec3;
use serde::{Deserialize, Serialize};

use crate::persona_anim_rig::{KoopmanBalanceStatus, KoopmanLqrBalance};
use crate::ragdoll_reflex_motion::{
    IncomingVehicleSensor, VehicleImpactInput, VehicleImpactOutput, VehicleImpactReflex,
    VehicleReflexStepInput,
};

/// Input state dimension (`[com_offset_x, com_offset_z, com_vel_x, com_vel_z, torso_pitch_rad, torso_roll_rad]`).
pub const KAN_REFLEX_INPUT_DIM: usize = 6;

/// Hidden layer width in the `[6 -> 8 -> 6]` Chebyshev-KAN policy.
pub const KAN_REFLEX_HIDDEN_DIM: usize = 8;

/// Output action dimension (`[hip_pitch_torque, hip_roll_torque, knee_stiffness, ankle_torque, arm_brace_gain, step_urgency]`).
pub const KAN_REFLEX_OUTPUT_DIM: usize = 6;

/// Maximum Chebyshev polynomial degree (`T_0..T_4`).
pub const KAN_REFLEX_DEGREE: usize = 4;

/// Number of Chebyshev coefficients per edge (`T_0, T_1, T_2, T_3, T_4`).
pub const KAN_REFLEX_TERMS: usize = KAN_REFLEX_DEGREE + 1;

/// Exact scalar parameter count: `(6*8*5 + 8) + (8*6*5 + 6) = 494` `f32`s.
pub const KAN_REFLEX_PARAM_COUNT: usize =
    (KAN_REFLEX_INPUT_DIM * KAN_REFLEX_HIDDEN_DIM * KAN_REFLEX_TERMS + KAN_REFLEX_HIDDEN_DIM)
        + (KAN_REFLEX_HIDDEN_DIM * KAN_REFLEX_OUTPUT_DIM * KAN_REFLEX_TERMS
            + KAN_REFLEX_OUTPUT_DIM);

/// Wildbet Moonshot #2 maximum reflex policy memory budget (`16 KiB`).
pub const KAN_REFLEX_MAX_BYTES: usize = 16_384;

/// Named view of the `6D` state input vector consumed by [`ChebyshevKanReflexPolicy::evaluate`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ReflexPolicyState {
    pub com_offset_x: f32,
    pub com_offset_z: f32,
    pub com_vel_x: f32,
    pub com_vel_z: f32,
    pub torso_pitch_rad: f32,
    pub torso_roll_rad: f32,
}

impl ReflexPolicyState {
    /// Packs the state into canonical `[f32; 6]` order.
    #[inline]
    #[must_use]
    pub const fn to_array(self) -> [f32; KAN_REFLEX_INPUT_DIM] {
        [
            self.com_offset_x,
            self.com_offset_z,
            self.com_vel_x,
            self.com_vel_z,
            self.torso_pitch_rad,
            self.torso_roll_rad,
        ]
    }

    /// Unpacks canonical `[f32; 6]` into a named [`ReflexPolicyState`].
    #[inline]
    #[must_use]
    pub const fn from_array(v: [f32; KAN_REFLEX_INPUT_DIM]) -> Self {
        Self {
            com_offset_x: v[0],
            com_offset_z: v[1],
            com_vel_x: v[2],
            com_vel_z: v[3],
            torso_pitch_rad: v[4],
            torso_roll_rad: v[5],
        }
    }
}

/// Named view of the `6D` action output vector emitted by [`ChebyshevKanReflexPolicy::evaluate`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ReflexPolicyAction {
    pub hip_pitch_torque: f32,
    pub hip_roll_torque: f32,
    pub knee_stiffness: f32,
    pub ankle_torque: f32,
    pub arm_brace_gain: f32,
    pub step_urgency: f32,
}

impl ReflexPolicyAction {
    /// Packs the action into canonical `[f32; 6]` order.
    #[inline]
    #[must_use]
    pub const fn to_array(self) -> [f32; KAN_REFLEX_OUTPUT_DIM] {
        [
            self.hip_pitch_torque,
            self.hip_roll_torque,
            self.knee_stiffness,
            self.ankle_torque,
            self.arm_brace_gain,
            self.step_urgency,
        ]
    }

    /// Unpacks canonical `[f32; 6]` into a named [`ReflexPolicyAction`].
    #[inline]
    #[must_use]
    pub const fn from_array(v: [f32; KAN_REFLEX_OUTPUT_DIM]) -> Self {
        Self {
            hip_pitch_torque: v[0],
            hip_roll_torque: v[1],
            knee_stiffness: v[2],
            ankle_torque: v[3],
            arm_brace_gain: v[4],
            step_urgency: v[5],
        }
    }
}

/// Smooth algebraic squash `\sigma(s) = s / \sqrt{1 + s^2} \in (-1, 1)` (zero `exp`, zero trig).
#[inline]
#[must_use]
fn algebraic_squash(s: f32) -> f32 {
    s * s.mul_add(s, 1.0).sqrt().recip()
}

/// Returns `(\sigma(s), \sigma'(s))` where `\sigma'(s) = (1 + s^2)^{-3/2}`.
#[inline]
#[must_use]
fn algebraic_squash_with_deriv(s: f32) -> (f32, f32) {
    let r2 = s.mul_add(s, 1.0);
    let inv = r2.sqrt().recip();
    (s * inv, inv / r2)
}

/// Evaluates `[T_0(x), T_1(x), T_2(x), T_3(x), T_4(x)]` via the 3-term FMA recurrence.
#[inline]
#[must_use]
pub fn chebyshev_t_deg4_basis(x: f32) -> [f32; KAN_REFLEX_TERMS] {
    let two_x = 2.0 * x;
    let t0 = 1.0_f32;
    let t1 = x;
    let t2 = two_x.mul_add(t1, -t0);
    let t3 = two_x.mul_add(t2, -t1);
    let t4 = two_x.mul_add(t3, -t2);
    [t0, t1, t2, t3, t4]
}

/// Evaluates `\sum_{k=0}^{4} c_k T_k(x)` in `O(1)` using Clenshaw's backward 3-term FMA recurrence.
#[inline]
#[must_use]
pub fn eval_clenshaw_deg4(coeffs: &[f32; KAN_REFLEX_TERMS], x: f32) -> f32 {
    let two_x = 2.0 * x;
    let b4 = coeffs[4];
    let b3 = two_x.mul_add(b4, coeffs[3]);
    let b2 = two_x.mul_add(b3, coeffs[2] - b4);
    let b1 = two_x.mul_add(b2, coeffs[1] - b3);
    x.mul_add(b1, coeffs[0] - b2)
}

/// Evaluates `(value, d/dx value)` for `\sum_{k=0}^{4} c_k T_k(x)` using Clenshaw recurrences
/// for `T_0..T_4` and exact analytical derivative `\sum_{k=1}^{4} k c_k U_{k-1}(x)`.
#[inline]
#[must_use]
pub fn eval_clenshaw_deg4_with_deriv(coeffs: &[f32; KAN_REFLEX_TERMS], x: f32) -> (f32, f32) {
    let two_x = 2.0 * x;

    let b4 = coeffs[4];
    let b3 = two_x.mul_add(b4, coeffs[3]);
    let b2 = two_x.mul_add(b3, coeffs[2] - b4);
    let b1 = two_x.mul_add(b2, coeffs[1] - b3);
    let value = x.mul_add(b1, coeffs[0] - b2);

    // Exact Chebyshev derivative identity: dT_k(x)/dx = k * U_{k-1}(x).
    let u3 = 4.0 * coeffs[4];
    let u2 = two_x.mul_add(u3, 3.0 * coeffs[3]);
    let u1 = two_x.mul_add(u2, 2.0 * coeffs[2] - u3);
    let deriv = two_x.mul_add(u1, coeffs[1] - u2);

    (value, deriv)
}

/// Compact `[6 -> 8 -> 6]` degree-4 Chebyshev-KAN reflex policy (`1,976` bytes `< 16 KB`).
///
/// Maps the 6D centroidal balance/impact state
/// `[com_offset_x, com_offset_z, com_vel_x, com_vel_z, torso_pitch_rad, torso_roll_rad]`
/// to `[hip_pitch_torque, hip_roll_torque, knee_stiffness, ankle_torque, arm_brace_gain, step_urgency]`
/// via `O(1)` allocation-free Clenshaw recurrence.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ChebyshevKanReflexPolicy {
    /// Layer 1 (`6 -> 8`) Chebyshev `T_0..T_4` edge coefficients (`8 * 6 * 5 = 240` `f32`s).
    pub layer1_coeffs: [[[f32; KAN_REFLEX_TERMS]; KAN_REFLEX_INPUT_DIM]; KAN_REFLEX_HIDDEN_DIM],
    /// Layer 1 hidden biases (`8` `f32`s).
    pub layer1_bias: [f32; KAN_REFLEX_HIDDEN_DIM],
    /// Layer 2 (`8 -> 6`) Chebyshev `T_0..T_4` edge coefficients (`6 * 8 * 5 = 240` `f32`s).
    pub layer2_coeffs: [[[f32; KAN_REFLEX_TERMS]; KAN_REFLEX_HIDDEN_DIM]; KAN_REFLEX_OUTPUT_DIM],
    /// Layer 2 output biases (`6` `f32`s).
    pub layer2_bias: [f32; KAN_REFLEX_OUTPUT_DIM],
}

const _: () =
    assert!(std::mem::size_of::<ChebyshevKanReflexPolicy>() == KAN_REFLEX_PARAM_COUNT * 4);
const _: () = assert!(std::mem::size_of::<ChebyshevKanReflexPolicy>() == 1_976);
const _: () = assert!(std::mem::size_of::<ChebyshevKanReflexPolicy>() <= KAN_REFLEX_MAX_BYTES);

/// Stack-only analytical gradient and per-parameter diagonal Gauss-Newton curvature accumulator.
#[derive(Clone, Copy, Debug)]
struct PolicyGradients {
    grad_l1_coeffs: [[[f32; KAN_REFLEX_TERMS]; KAN_REFLEX_INPUT_DIM]; KAN_REFLEX_HIDDEN_DIM],
    grad_l1_bias: [f32; KAN_REFLEX_HIDDEN_DIM],
    grad_l2_coeffs: [[[f32; KAN_REFLEX_TERMS]; KAN_REFLEX_HIDDEN_DIM]; KAN_REFLEX_OUTPUT_DIM],
    grad_l2_bias: [f32; KAN_REFLEX_OUTPUT_DIM],
    curv_l1_coeffs: [[[f32; KAN_REFLEX_TERMS]; KAN_REFLEX_INPUT_DIM]; KAN_REFLEX_HIDDEN_DIM],
    curv_l1_bias: [f32; KAN_REFLEX_HIDDEN_DIM],
    curv_l2_coeffs: [[[f32; KAN_REFLEX_TERMS]; KAN_REFLEX_HIDDEN_DIM]; KAN_REFLEX_OUTPUT_DIM],
    curv_l2_bias: [f32; KAN_REFLEX_OUTPUT_DIM],
}

impl PolicyGradients {
    fn zeroed() -> Self {
        Self {
            grad_l1_coeffs: [[[0.0; KAN_REFLEX_TERMS]; KAN_REFLEX_INPUT_DIM];
                KAN_REFLEX_HIDDEN_DIM],
            grad_l1_bias: [0.0; KAN_REFLEX_HIDDEN_DIM],
            grad_l2_coeffs: [[[0.0; KAN_REFLEX_TERMS]; KAN_REFLEX_HIDDEN_DIM];
                KAN_REFLEX_OUTPUT_DIM],
            grad_l2_bias: [0.0; KAN_REFLEX_OUTPUT_DIM],
            curv_l1_coeffs: [[[0.0; KAN_REFLEX_TERMS]; KAN_REFLEX_INPUT_DIM];
                KAN_REFLEX_HIDDEN_DIM],
            curv_l1_bias: [0.0; KAN_REFLEX_HIDDEN_DIM],
            curv_l2_coeffs: [[[0.0; KAN_REFLEX_TERMS]; KAN_REFLEX_HIDDEN_DIM];
                KAN_REFLEX_OUTPUT_DIM],
            curv_l2_bias: [0.0; KAN_REFLEX_OUTPUT_DIM],
        }
    }
}

#[inline]
fn walsh_hadamard_sign(row: usize, col: usize) -> f32 {
    if (row & col).count_ones().is_multiple_of(2) {
        1.0
    } else {
        -1.0
    }
}

impl Default for ChebyshevKanReflexPolicy {
    fn default() -> Self {
        Self::new()
    }
}

impl ChebyshevKanReflexPolicy {
    /// Creates a deterministic, full-rank Walsh-Hadamard symmetry-broken `[6 -> 8 -> 6]` policy.
    #[must_use]
    pub fn new() -> Self {
        let mut policy = Self::zeroed();
        for j in 0..KAN_REFLEX_HIDDEN_DIM {
            policy.layer1_bias[j] = ((j as f32) - 3.5) * 0.06;
            for i in 0..KAN_REFLEX_INPUT_DIM {
                // Orthogonal Walsh-Hadamard columns 1..=6 give full-rank input projections.
                policy.layer1_coeffs[j][i][1] = 0.65 * walsh_hadamard_sign(j, i + 1);
                policy.layer1_coeffs[j][i][2] = 0.08 * walsh_hadamard_sign(j, ((i + 2) % 7) + 1);
            }
        }
        for o in 0..KAN_REFLEX_OUTPUT_DIM {
            for j in 0..KAN_REFLEX_HIDDEN_DIM {
                policy.layer2_coeffs[o][j][1] = 0.05 * walsh_hadamard_sign(j, o + 1);
            }
        }
        policy
    }

    /// Creates an all-zero [`ChebyshevKanReflexPolicy`] (`0.0` for all `494` parameters).
    #[must_use]
    pub const fn zeroed() -> Self {
        Self {
            layer1_coeffs: [[[0.0; KAN_REFLEX_TERMS]; KAN_REFLEX_INPUT_DIM]; KAN_REFLEX_HIDDEN_DIM],
            layer1_bias: [0.0; KAN_REFLEX_HIDDEN_DIM],
            layer2_coeffs: [[[0.0; KAN_REFLEX_TERMS]; KAN_REFLEX_HIDDEN_DIM];
                KAN_REFLEX_OUTPUT_DIM],
            layer2_bias: [0.0; KAN_REFLEX_OUTPUT_DIM],
        }
    }

    /// Exact in-memory byte footprint of this policy (`1,976` bytes, asserted `<= 16,384`).
    #[inline]
    #[must_use]
    pub const fn byte_footprint(&self) -> usize {
        std::mem::size_of::<Self>()
    }

    /// Evaluates the `[6 -> 8 -> 6]` degree-4 Chebyshev-KAN policy using `O(1)` Clenshaw recurrence.
    ///
    /// Performs zero heap allocations and zero trig/`exp` calls. Non-finite inputs return `[0.0; 6]`.
    #[inline]
    #[must_use]
    pub fn evaluate(&self, state: [f32; KAN_REFLEX_INPUT_DIM]) -> [f32; KAN_REFLEX_OUTPUT_DIM] {
        if !state.iter().all(|v| v.is_finite()) {
            return [0.0; KAN_REFLEX_OUTPUT_DIM];
        }

        let mut x_in = [0.0_f32; KAN_REFLEX_INPUT_DIM];
        for (dst, &src) in x_in.iter_mut().zip(state.iter()) {
            *dst = algebraic_squash(src);
        }

        let mut hidden = [0.0_f32; KAN_REFLEX_HIDDEN_DIM];
        for (j, h_slot) in hidden.iter_mut().enumerate() {
            let mut s = self.layer1_bias[j];
            for (i, &xi) in x_in.iter().enumerate() {
                s += eval_clenshaw_deg4(&self.layer1_coeffs[j][i], xi);
            }
            *h_slot = algebraic_squash(s);
        }

        let mut output = [0.0_f32; KAN_REFLEX_OUTPUT_DIM];
        for (o, out_slot) in output.iter_mut().enumerate() {
            let mut y = self.layer2_bias[o];
            for (j, &hj) in hidden.iter().enumerate() {
                y += eval_clenshaw_deg4(&self.layer2_coeffs[o][j], hj);
            }
            *out_slot = y;
        }

        output
    }

    /// Typed convenience wrapper around [`Self::evaluate`].
    #[inline]
    #[must_use]
    pub fn evaluate_action(&self, state: ReflexPolicyState) -> ReflexPolicyAction {
        ReflexPolicyAction::from_array(self.evaluate(state.to_array()))
    }

    /// Computes mean squared error across finite `(state, target_action)` samples.
    #[must_use]
    pub fn mse_loss(
        &self,
        samples: &[([f32; KAN_REFLEX_INPUT_DIM], [f32; KAN_REFLEX_OUTPUT_DIM])],
    ) -> f32 {
        self.mse_loss_f64(samples) as f32
    }

    fn mse_loss_f64(
        &self,
        samples: &[([f32; KAN_REFLEX_INPUT_DIM], [f32; KAN_REFLEX_OUTPUT_DIM])],
    ) -> f64 {
        let mut total_sq = 0.0_f64;
        let mut valid = 0usize;
        for (state, target) in samples {
            if !state.iter().all(|v| v.is_finite()) || !target.iter().all(|v| v.is_finite()) {
                continue;
            }
            let pred = self.evaluate(*state);
            for (p, t) in pred.iter().zip(target.iter()) {
                let diff = f64::from(*p) - f64::from(*t);
                total_sq += diff * diff;
            }
            valid += 1;
        }
        if valid == 0 {
            0.0
        } else {
            total_sq / ((valid * KAN_REFLEX_OUTPUT_DIM) as f64)
        }
    }

    fn accumulate_gradients(
        &self,
        samples: &[([f32; KAN_REFLEX_INPUT_DIM], [f32; KAN_REFLEX_OUTPUT_DIM])],
    ) -> (f64, PolicyGradients, usize) {
        let valid_count = samples
            .iter()
            .filter(|(s, t)| s.iter().all(|v| v.is_finite()) && t.iter().all(|v| v.is_finite()))
            .count();
        if valid_count == 0 {
            return (0.0, PolicyGradients::zeroed(), 0);
        }

        let inv_n = 1.0_f32 / (valid_count as f32);
        let mse_scale = 2.0 * inv_n / (KAN_REFLEX_OUTPUT_DIM as f32);
        let gn_scale = (2.0 / (KAN_REFLEX_OUTPUT_DIM as f32)) * inv_n;

        let mut grads = PolicyGradients::zeroed();
        let mut total_sq = 0.0_f64;

        for (state, target) in samples {
            if !state.iter().all(|v| v.is_finite()) || !target.iter().all(|v| v.is_finite()) {
                continue;
            }

            let mut x_in = [0.0_f32; KAN_REFLEX_INPUT_DIM];
            let mut t_x = [[0.0_f32; KAN_REFLEX_TERMS]; KAN_REFLEX_INPUT_DIM];
            for (&s_val, (x_slot, tx_slot)) in state.iter().zip(x_in.iter_mut().zip(t_x.iter_mut()))
            {
                let xi = algebraic_squash(s_val);
                *x_slot = xi;
                *tx_slot = chebyshev_t_deg4_basis(xi);
            }

            let mut hidden = [0.0_f32; KAN_REFLEX_HIDDEN_DIM];
            let mut dh_ds = [0.0_f32; KAN_REFLEX_HIDDEN_DIM];
            let mut t_h = [[0.0_f32; KAN_REFLEX_TERMS]; KAN_REFLEX_HIDDEN_DIM];
            for j in 0..KAN_REFLEX_HIDDEN_DIM {
                let mut s = self.layer1_bias[j];
                for (i, &xi) in x_in.iter().enumerate() {
                    s += eval_clenshaw_deg4(&self.layer1_coeffs[j][i], xi);
                }
                let (hj, deriv_j) = algebraic_squash_with_deriv(s);
                hidden[j] = hj;
                dh_ds[j] = deriv_j;
                t_h[j] = chebyshev_t_deg4_basis(hj);
            }

            let mut d_edge_dh = [[0.0_f32; KAN_REFLEX_HIDDEN_DIM]; KAN_REFLEX_OUTPUT_DIM];
            let mut dy = [0.0_f32; KAN_REFLEX_OUTPUT_DIM];
            for o in 0..KAN_REFLEX_OUTPUT_DIM {
                let mut y = self.layer2_bias[o];
                for (j, &hj) in hidden.iter().enumerate() {
                    let (val, dval) = eval_clenshaw_deg4_with_deriv(&self.layer2_coeffs[o][j], hj);
                    y += val;
                    d_edge_dh[o][j] = dval;
                }
                let diff = f64::from(y) - f64::from(target[o]);
                total_sq += diff * diff;
                dy[o] = mse_scale * (y - target[o]);

                grads.grad_l2_bias[o] += dy[o];
                grads.curv_l2_bias[o] += gn_scale;
                for (j, th_row) in t_h.iter().enumerate() {
                    for (k, &tk) in th_row.iter().enumerate() {
                        grads.grad_l2_coeffs[o][j][k] += dy[o] * tk;
                        grads.curv_l2_coeffs[o][j][k] += gn_scale * tk * tk;
                    }
                }
            }

            for j in 0..KAN_REFLEX_HIDDEN_DIM {
                let mut d_loss_d_hj = 0.0_f32;
                let mut sum_d_edge_sq = 0.0_f32;
                for d_edge_row in &d_edge_dh {
                    let d_edge = d_edge_row[j];
                    sum_d_edge_sq += d_edge * d_edge;
                }
                for (o, &dy_o) in dy.iter().enumerate() {
                    d_loss_d_hj += dy_o * d_edge_dh[o][j];
                }
                let d_loss_d_sj = d_loss_d_hj * dh_ds[j];
                let gn_sj = gn_scale * sum_d_edge_sq * (dh_ds[j] * dh_ds[j]);
                grads.grad_l1_bias[j] += d_loss_d_sj;
                grads.curv_l1_bias[j] += gn_sj;
                for (i, tx_row) in t_x.iter().enumerate() {
                    for (k, &tk) in tx_row.iter().enumerate() {
                        grads.grad_l1_coeffs[j][i][k] += d_loss_d_sj * tk;
                        grads.curv_l1_coeffs[j][i][k] += gn_sj * tk * tk;
                    }
                }
            }
        }

        let mse = total_sq / ((valid_count * KAN_REFLEX_OUTPUT_DIM) as f64);
        (mse, grads, valid_count)
    }

    fn apply_scaled_gradient_step(&self, grads: &PolicyGradients, step: f32) -> Self {
        let mut next = *self;
        let damping = 0.02_f32;

        for o in 0..KAN_REFLEX_OUTPUT_DIM {
            next.layer2_bias[o] -= step * grads.grad_l2_bias[o] / (damping + grads.curv_l2_bias[o]);
            for j in 0..KAN_REFLEX_HIDDEN_DIM {
                for k in 0..KAN_REFLEX_TERMS {
                    next.layer2_coeffs[o][j][k] -= step * grads.grad_l2_coeffs[o][j][k]
                        / (damping + grads.curv_l2_coeffs[o][j][k]);
                }
            }
        }

        for j in 0..KAN_REFLEX_HIDDEN_DIM {
            next.layer1_bias[j] -= step * grads.grad_l1_bias[j] / (damping + grads.curv_l1_bias[j]);
            for i in 0..KAN_REFLEX_INPUT_DIM {
                for k in 0..KAN_REFLEX_TERMS {
                    next.layer1_coeffs[j][i][k] -= step * grads.grad_l1_coeffs[j][i][k]
                        / (damping + grads.curv_l1_coeffs[j][i][k]);
                }
            }
        }

        next
    }

    /// Trains the `[6 -> 8 -> 6]` Chebyshev-KAN policy to imitate `(state, target_action)`
    /// rollouts using analytical gradient descent (`dT_k/dx = k * U_{k-1}(x)`) and returns the
    /// final MSE loss.
    ///
    /// Uses positive-definite Gauss-Newton curvature preconditioning paired with monotonic
    /// backtracking line search so MSE loss never increases across epochs.
    pub fn distill_from_pd_samples(
        &mut self,
        samples: &[([f32; KAN_REFLEX_INPUT_DIM], [f32; KAN_REFLEX_OUTPUT_DIM])],
        epochs: usize,
        lr: f32,
    ) -> f32 {
        if samples.is_empty() {
            return 0.0;
        }
        if !lr.is_finite() || lr <= 0.0 || epochs == 0 {
            return self.mse_loss(samples);
        }

        let mut last_mse = self.mse_loss_f64(samples);
        for _ in 0..epochs {
            let (cur_mse, grads, valid_count) = self.accumulate_gradients(samples);
            if valid_count == 0 {
                return 0.0;
            }
            last_mse = cur_mse;

            let mut step = lr;
            let mut accepted = false;
            for _ in 0..20 {
                let candidate = self.apply_scaled_gradient_step(&grads, step);
                let cand_mse = candidate.mse_loss_f64(samples);
                if cand_mse.is_finite() && cand_mse <= cur_mse {
                    *self = candidate;
                    last_mse = cand_mse;
                    accepted = true;
                    break;
                }
                step *= 0.5;
                if step < 1e-10 {
                    break;
                }
            }
            if !accepted {
                break;
            }
        }

        last_mse as f32
    }

    /// Maps a [`KoopmanLqrBalance`] state evaluation into canonical `6D` reflex action space:
    /// `[hip_pitch_torque, hip_roll_torque, knee_stiffness, ankle_torque, arm_brace_gain, step_urgency]`.
    #[must_use]
    pub fn action_from_koopman_lqr(
        state: [f32; KAN_REFLEX_INPUT_DIM],
        lqr: &KoopmanLqrBalance,
    ) -> [f32; KAN_REFLEX_OUTPUT_DIM] {
        let out = lqr.evaluate_balance(state);
        let com_offset = state[0].hypot(state[1]);
        let com_speed = state[2].hypot(state[3]);
        let tilt_mag = state[4].hypot(state[5]);
        let hip_pitch_torque = out.torques[2];
        let hip_roll_torque = out.torques[3];
        let knee_stiffness = (1.0 + 0.85 * tilt_mag + 0.45 * com_offset).clamp(0.4, 2.5);
        let ankle_torque = 0.5 * (out.torques[0] + out.torques[1]);
        let arm_brace_gain = match out.status {
            KoopmanBalanceStatus::Balanced => 0.05,
            KoopmanBalanceStatus::Recovering => (0.20 + 0.35 * tilt_mag).clamp(0.0, 1.0),
            KoopmanBalanceStatus::Stumbling => (0.55 + 0.40 * tilt_mag).clamp(0.0, 1.0),
            KoopmanBalanceStatus::Fallen => 1.0,
        };
        let step_urgency = if out.recovery_step_offset.length_squared() > 1e-6 {
            (out.recovery_step_offset.length() / 0.85).clamp(0.25, 1.0)
        } else {
            (com_offset / lqr.support_radius_m.max(0.05) * 0.35 + com_speed * 0.15).clamp(0.0, 1.0)
        };
        [
            hip_pitch_torque,
            hip_roll_torque,
            knee_stiffness,
            ankle_torque,
            arm_brace_gain,
            step_urgency,
        ]
    }

    /// Generates `(state, target_action)` imitation samples by rolling out `60 Hz`
    /// [`KoopmanLqrBalance`] closed-loop centroidal pendulum trajectories.
    #[must_use]
    pub fn sample_from_koopman_lqr(
        lqr: &KoopmanLqrBalance,
        initial_states: &[[f32; KAN_REFLEX_INPUT_DIM]],
        ticks_per_rollout: usize,
    ) -> Vec<([f32; KAN_REFLEX_INPUT_DIM], [f32; KAN_REFLEX_OUTPUT_DIM])> {
        let (a, b) = KoopmanLqrBalance::canonical_humanoid_dynamics(1.0 / 60.0);
        let mut samples = Vec::with_capacity(initial_states.len() * ticks_per_rollout);
        for &init_state in initial_states {
            let mut x = init_state;
            for _ in 0..ticks_per_rollout {
                let target_action = Self::action_from_koopman_lqr(x, lqr);
                samples.push((x, target_action));

                let u = lqr.compute_torques(x);
                let mut x_next = [0.0_f32; 6];
                for i in 0..6 {
                    for j in 0..6 {
                        x_next[i] += a[i][j] * x[j] + b[i][j] * u[j];
                    }
                }
                x = x_next;
            }
        }
        samples
    }

    /// Maps a [`VehicleImpactOutput`] into canonical `6D` reflex action space:
    /// `[hip_pitch_torque, hip_roll_torque, knee_stiffness, ankle_torque, arm_brace_gain, step_urgency]`.
    #[must_use]
    pub fn action_from_vehicle_reflex(out: &VehicleImpactOutput) -> [f32; KAN_REFLEX_OUTPUT_DIM] {
        let hip_pitch_torque = out.hip_whip_torque.x.clamp(-180.0, 180.0);
        let hip_roll_torque = out.hip_whip_torque.z.clamp(-180.0, 180.0);
        let knee_stiffness = out.muscle_stiffness_scale.clamp(0.2, 2.5);
        let ankle_torque = out.leg_sweep_torque.x.clamp(-180.0, 180.0);
        let arm_brace_gain = out.brace_alpha.clamp(0.0, 1.0);
        let step_urgency = (out.standup_capture_target_xz.length().min(1.0) * 0.5
            + out.anticipation_tense * 0.5)
            .clamp(0.0, 1.0);
        [
            hip_pitch_torque,
            hip_roll_torque,
            knee_stiffness,
            ankle_torque,
            arm_brace_gain,
            step_urgency,
        ]
    }

    /// Generates `(state, target_action)` imitation samples across anticipation, impact brace,
    /// hood-slide, and adaptive stand-up from [`VehicleImpactReflex`].
    #[must_use]
    pub fn sample_from_vehicle_reflex(
        impact: VehicleImpactInput,
        steps: usize,
        dt: f32,
    ) -> Vec<([f32; KAN_REFLEX_INPUT_DIM], [f32; KAN_REFLEX_OUTPUT_DIM])> {
        let safe_dt = if dt.is_finite() && dt > 1e-4 {
            dt
        } else {
            1.0 / 60.0
        };
        let mut reflex = VehicleImpactReflex::default();
        let mut samples = Vec::with_capacity(steps.saturating_add(12));

        // Pre-impact anticipation phase.
        for k in 0..8 {
            let ttc = 0.60 - (k as f32) * 0.07;
            let out = reflex.update_anticipation(
                IncomingVehicleSensor {
                    detected: true,
                    time_to_collision_s: ttc.max(0.02),
                    approach_speed_mps: impact.vehicle_velocity.length().max(4.0),
                    incoming_direction: -impact.hit_normal,
                },
                safe_dt,
            );
            let state = [0.0, 0.0, 0.0, 0.0, -0.04 * out.anticipation_tense, 0.0];
            samples.push((state, Self::action_from_vehicle_reflex(&out)));
        }

        // Vehicle collision impulse + hood-slide + stand-up rollout.
        let impact_out = reflex.trigger_impact(impact);
        let mut com_pos = Vec3::new(0.0, 0.95, 0.0);
        let mut com_vel = impact.vehicle_velocity * 0.35;
        let mut torso_pitch = impact_out.torso_pitch_toward_hood_rad * 0.25;
        let mut torso_roll = 0.08_f32;
        samples.push((
            [
                com_pos.x,
                com_pos.z,
                com_vel.x,
                com_vel.z,
                torso_pitch,
                torso_roll,
            ],
            Self::action_from_vehicle_reflex(&impact_out),
        ));

        for step_idx in 0..steps {
            let in_hood = step_idx < steps / 3;
            let is_grounded = !in_hood && step_idx >= (steps / 2);
            let torso_forward = if step_idx % 2 == 0 {
                Vec3::new(0.0, -0.4, 0.9).normalize()
            } else {
                Vec3::new(0.0, 0.5, 0.85).normalize()
            };
            let out = reflex.step(
                VehicleReflexStepInput {
                    character_vel: com_vel,
                    vehicle_vel: impact.vehicle_velocity,
                    hood_normal: Vec3::new(0.0, 0.96, -0.28).normalize(),
                    in_hood_contact: in_hood,
                    is_grounded,
                    torso_forward,
                    com_pos,
                    com_vel,
                    ground_y: 0.0,
                },
                safe_dt,
            );
            let state = [
                (com_pos.x * 0.1).clamp(-1.0, 1.0),
                (com_pos.z * 0.1).clamp(-1.0, 1.0),
                com_vel.x,
                com_vel.z,
                torso_pitch,
                torso_roll,
            ];
            samples.push((state, Self::action_from_vehicle_reflex(&out)));

            com_pos += com_vel * safe_dt;
            com_vel *= (1.0 - 1.8 * safe_dt).max(0.0);
            torso_pitch = out.torso_pitch_toward_hood_rad * (1.0 - out.standup_progress);
            torso_roll *= 0.94;
        }

        samples
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::console_symbolic_math::{chebyshev_t, chebyshev_u};

    fn naive_direct_chebyshev_deg4(coeffs: &[f32; KAN_REFLEX_TERMS], x: f32) -> f32 {
        let t0 = 1.0_f32;
        let t1 = x;
        let t2 = 2.0 * x * x - 1.0;
        let t3 = 4.0 * x * x * x - 3.0 * x;
        let t4 = 8.0 * x * x * x * x - 8.0 * x * x + 1.0;
        coeffs[0] * t0 + coeffs[1] * t1 + coeffs[2] * t2 + coeffs[3] * t3 + coeffs[4] * t4
    }

    fn naive_direct_chebyshev_deg4_deriv(coeffs: &[f32; KAN_REFLEX_TERMS], x: f32) -> f32 {
        let u0 = 1.0_f32;
        let u1 = 2.0 * x;
        let u2 = 4.0 * x * x - 1.0;
        let u3 = 8.0 * x * x * x - 4.0 * x;
        coeffs[1] * u0 + 2.0 * coeffs[2] * u1 + 3.0 * coeffs[3] * u2 + 4.0 * coeffs[4] * u3
    }

    #[test]
    fn byte_footprint_is_exact_1976_and_under_16kb() {
        let policy = ChebyshevKanReflexPolicy::default();
        assert_eq!(policy.byte_footprint(), 1_976);
        assert_eq!(policy.byte_footprint(), KAN_REFLEX_PARAM_COUNT * 4);
        assert!(policy.byte_footprint() <= 16_384);
        assert_eq!(
            std::mem::size_of::<ChebyshevKanReflexPolicy>(),
            policy.byte_footprint()
        );
    }

    #[test]
    fn clenshaw_deg4_matches_exact_t0_to_t4_and_u_derivatives() {
        // Test each basis polynomial T_0..T_4 individually across [-1, 1].
        for deg in 0..KAN_REFLEX_TERMS {
            let mut coeffs = [0.0_f32; KAN_REFLEX_TERMS];
            coeffs[deg] = 1.0;
            for step in -20..=20 {
                let x = (step as f32) * 0.05;
                let (val, deriv) = eval_clenshaw_deg4_with_deriv(&coeffs, x);
                let val_only = eval_clenshaw_deg4(&coeffs, x);
                let expected_val = chebyshev_t(deg, x);
                let expected_deriv = if deg == 0 {
                    0.0
                } else {
                    (deg as f32) * chebyshev_u(deg - 1, x)
                };
                assert!(
                    (val - expected_val).abs() < 1e-5,
                    "T_{deg} value mismatch at x={x}: {val} vs {expected_val}"
                );
                assert!(
                    (val_only - expected_val).abs() < 1e-5,
                    "T_{deg} eval_only mismatch at x={x}: {val_only} vs {expected_val}"
                );
                assert!(
                    (deriv - expected_deriv).abs() < 1e-4,
                    "d/dx T_{deg} mismatch at x={x}: {deriv} vs {expected_deriv}"
                );
            }
        }

        // Test arbitrary linear combination against closed-form polynomials and finite differences.
        let coeffs = [0.45, -1.25, 0.72, -0.38, 0.91];
        let eps = 1e-3_f32;
        for step in -19..=19 {
            let x = (step as f32) * 0.05;
            let (val, deriv) = eval_clenshaw_deg4_with_deriv(&coeffs, x);
            let direct = naive_direct_chebyshev_deg4(&coeffs, x);
            let direct_deriv = naive_direct_chebyshev_deg4_deriv(&coeffs, x);
            assert!(
                (val - direct).abs() < 1e-5,
                "Clenshaw combination mismatch at x={x}: {val} vs {direct}"
            );
            assert!(
                (deriv - direct_deriv).abs() < 1e-4,
                "Clenshaw derivative mismatch at x={x}: {deriv} vs {direct_deriv}"
            );

            let fd = (eval_clenshaw_deg4(&coeffs, x + eps) - eval_clenshaw_deg4(&coeffs, x - eps))
                / (2.0 * eps);
            assert!(
                (deriv - fd).abs() < 5e-3,
                "Finite-diff derivative mismatch at x={x}: analytical={deriv}, fd={fd}"
            );
        }

        // Basis helper matches individual T_0..T_4 values.
        let basis = chebyshev_t_deg4_basis(-0.625);
        for (k, &bk) in basis.iter().enumerate() {
            assert!((bk - chebyshev_t(k, -0.625)).abs() < 1e-6);
        }
    }

    #[test]
    fn evaluate_matches_direct_polynomial_and_is_nan_safe() {
        let mut policy = ChebyshevKanReflexPolicy::default();
        policy.layer1_coeffs[2][4][4] = 0.75;
        policy.layer2_coeffs[5][2][3] = -0.60;
        policy.layer2_bias[1] = 1.25;

        let state = [0.22, -0.31, 0.85, -0.45, 0.19, -0.27];
        let pred = policy.evaluate(state);

        // Independent direct polynomial evaluation (without Clenshaw recurrence).
        let x_in = state.map(algebraic_squash);
        let mut hidden = [0.0_f32; KAN_REFLEX_HIDDEN_DIM];
        for (j, hj) in hidden.iter_mut().enumerate() {
            let mut s = policy.layer1_bias[j];
            for (i, &xi) in x_in.iter().enumerate() {
                s += naive_direct_chebyshev_deg4(&policy.layer1_coeffs[j][i], xi);
            }
            *hj = algebraic_squash(s);
        }
        let mut expected = [0.0_f32; KAN_REFLEX_OUTPUT_DIM];
        for (o, yo) in expected.iter_mut().enumerate() {
            let mut y = policy.layer2_bias[o];
            for (j, &hj) in hidden.iter().enumerate() {
                y += naive_direct_chebyshev_deg4(&policy.layer2_coeffs[o][j], hj);
            }
            *yo = y;
        }

        for o in 0..KAN_REFLEX_OUTPUT_DIM {
            assert!(
                (pred[o] - expected[o]).abs() < 1e-5,
                "output[{o}] mismatch: {} vs {}",
                pred[o],
                expected[o]
            );
        }

        // Typed wrapper parity.
        let typed = policy.evaluate_action(ReflexPolicyState::from_array(state));
        assert_eq!(typed.to_array(), pred);

        // NaN / Inf safety.
        assert_eq!(
            policy.evaluate([f32::NAN, 0.0, 0.0, 0.0, 0.0, 0.0]),
            [0.0; 6]
        );
        assert_eq!(
            policy.evaluate([0.0, 0.0, f32::INFINITY, 0.0, 0.0, 0.0]),
            [0.0; 6]
        );
    }

    #[test]
    fn analytical_gradients_match_central_finite_differences() {
        let mut policy = ChebyshevKanReflexPolicy::default();
        policy.layer1_coeffs[1][2][3] = 0.25;
        policy.layer1_coeffs[0][4][4] = -0.18;
        policy.layer2_coeffs[2][1][4] = 0.55;
        policy.layer2_coeffs[0][3][2] = -0.40;

        let samples = vec![
            (
                [0.18, -0.12, 0.40, -0.30, 0.15, -0.09],
                [12.5, -8.2, 1.35, 6.4, 0.42, 0.31],
            ),
            (
                [-0.25, 0.30, -0.55, 0.65, -0.22, 0.18],
                [-16.0, 11.0, 1.65, -9.8, 0.68, 0.74],
            ),
        ];

        let (_mse, grads, valid) = policy.accumulate_gradients(&samples);
        assert_eq!(valid, 2);

        let eps = 1e-3_f32;
        let check_param = |p: &mut ChebyshevKanReflexPolicy,
                           analytical: f32,
                           accessor: fn(&mut ChebyshevKanReflexPolicy) -> &mut f32,
                           label: &str| {
            let orig = *accessor(p);
            *accessor(p) = orig + eps;
            let loss_plus = p.mse_loss(&samples);
            *accessor(p) = orig - eps;
            let loss_minus = p.mse_loss(&samples);
            *accessor(p) = orig;
            let fd = (loss_plus - loss_minus) / (2.0 * eps);
            let tol = 2e-2_f32.max(0.05 * fd.abs());
            assert!(
                (analytical - fd).abs() <= tol,
                "{label} gradient mismatch: analytical={analytical}, fd={fd}"
            );
        };

        check_param(
            &mut policy,
            grads.grad_l2_bias[2],
            |p| &mut p.layer2_bias[2],
            "l2_bias[2]",
        );
        check_param(
            &mut policy,
            grads.grad_l2_coeffs[2][1][4],
            |p| &mut p.layer2_coeffs[2][1][4],
            "l2_coeffs[2][1][4]",
        );
        check_param(
            &mut policy,
            grads.grad_l1_bias[1],
            |p| &mut p.layer1_bias[1],
            "l1_bias[1]",
        );
        check_param(
            &mut policy,
            grads.grad_l1_coeffs[1][2][4],
            |p| &mut p.layer1_coeffs[1][2][4],
            "l1_coeffs[1][2][4]",
        );
        check_param(
            &mut policy,
            grads.grad_l1_coeffs[0][4][3],
            |p| &mut p.layer1_coeffs[0][4][3],
            "l1_coeffs[0][4][3]",
        );
    }

    #[test]
    fn distill_from_pd_samples_monotonically_reduces_mse_on_koopman_lqr() {
        let lqr = KoopmanLqrBalance::default_humanoid_lqr();
        let initial_states = [
            [0.16, -0.12, 0.35, -0.25, 0.14, -0.10],
            [-0.20, 0.15, -0.45, 0.30, -0.18, 0.12],
            [0.08, 0.10, 0.18, 0.22, 0.06, 0.08],
            [-0.12, -0.14, -0.28, -0.32, -0.11, -0.09],
        ];
        let samples = ChebyshevKanReflexPolicy::sample_from_koopman_lqr(&lqr, &initial_states, 30);
        assert_eq!(samples.len(), 120);

        let mut policy = ChebyshevKanReflexPolicy::default();
        let initial_mse = policy.mse_loss(&samples);
        assert!(
            initial_mse > 10.0,
            "expected nontrivial initial LQR error: {initial_mse}"
        );

        // Verify strict/monotonic decrease per epoch across 40 single-epoch distillation steps.
        let mut prev_loss = initial_mse;
        for epoch in 0..40 {
            let loss = policy.distill_from_pd_samples(&samples, 1, 0.08);
            assert!(
                loss <= prev_loss,
                "MSE increased at epoch {epoch}: prev={prev_loss}, curr={loss}"
            );
            prev_loss = loss;
        }
        assert!(
            prev_loss < initial_mse * 0.25,
            "40-epoch distillation should substantially cut MSE: initial={initial_mse}, after40={prev_loss}"
        );

        // Continue batch distillation and verify deep convergence.
        let final_mse = policy.distill_from_pd_samples(&samples, 220, 0.08);
        assert!(final_mse <= prev_loss);
        assert!(
            final_mse < initial_mse * 0.03,
            "distilled KAN policy did not converge tightly to KoopmanLqrBalance: initial={initial_mse}, final={final_mse}"
        );

        // Verify no heap allocation surprises and valid finite reflex actions on a live probe state.
        let probe = [0.16, -0.12, 0.35, -0.25, 0.14, -0.10];
        let pred = policy.evaluate(probe);
        assert!(pred.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn distill_from_pd_samples_imitates_vehicle_impact_reflex_rollout() {
        let samples = ChebyshevKanReflexPolicy::sample_from_vehicle_reflex(
            VehicleImpactInput::default(),
            48,
            1.0 / 60.0,
        );
        assert!(samples.len() >= 50);

        let mut policy = ChebyshevKanReflexPolicy::default();
        let initial_mse = policy.mse_loss(&samples);
        let mid_mse = policy.distill_from_pd_samples(&samples, 40, 0.06);
        let final_mse = policy.distill_from_pd_samples(&samples, 160, 0.06);

        assert!(mid_mse < initial_mse);
        assert!(final_mse <= mid_mse);
        assert!(
            final_mse < initial_mse * 0.10,
            "VehicleImpactReflex distillation failed to converge: initial={initial_mse}, mid={mid_mse}, final={final_mse}"
        );
    }
}
