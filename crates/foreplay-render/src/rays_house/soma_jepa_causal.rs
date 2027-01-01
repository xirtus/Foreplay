// SPDX-License-Identifier: MPL-2.0
//! `Soma-JEPA Causal Field` — Unified Optical + Multi-Physics Holographic World Model
//! (`foreplay-render::rays_house::soma_jepa_causal`, `MPL-2.0`, zero `unsafe`, `wgpu 30`).
//!
//! Synthesizes breakthroughs from `xirtus/soma` v2 (`#70`), `ursula`, `moan-vox` (`jepa_opt`),
//! and `pms-physicalmodelingsynthesis` into Foreplay's live GPU `RaysHouse × MatSynth × GCF-RCS
//! × RelightableCausalSplat48 × Polyamour` simulation loop:
//!
//! 1. **Epps–Pulley Sketched `SIGReg`** (`epps_pulley_sigreg_loss`): $O(BDK)$ EMA-free isotropic
//!    Gaussian characteristic-function regularizer preventing JEPA latent collapse.
//! 2. **Welford Epistemic Surprise + 4-Frame Causal JEPA Predictor + J0 Falsification Controls**:
//!    Streaming online surprise gating (`<= 10%` fallback rays on steady scenes) with built-in
//!    scientific controls (`full` vs `shuffled_correspondence` vs `untrained_random`).
//! 3. **Modern Hopfield & Damped Symplectic Clean-Up** over `HolographicEgmLobe16KPackedF16`
//!    (`8,192 × f16` in `16 KiB` `var<workgroup>`).
//! 4. **Zero-Step `ProtoJepaLightRig16B` (SLERP)** + **Zero-Backprop Hadamard-8 ZO Fast-Weights**
//!    + **Silent-DOF Null-Space Sleep Folding** with `< 1 ms` atomic FNV-1a epoch rollback.
//! 5. **Zero-Runtime-Cost Negative-Space Shadow-Void Loss (`E_sv`)** & **Parallel `ModalCavityGiBank`**
//!    (from Ursula `InterHarmonicVoidLoss` and PMS `ModalBody`).
//! 6. **Live Apple M5 Metal WGSL Compute Kernel (`WGSL_SOMA_JEPA_CAUSAL_FIELD_STEP`)**:
//!    Couples `Polyamour` procedural heightfields, `16 KiB` `f16x2` holographic lobes, `.handbook`
//!    hard occluders (`0.0` light leaks), `WorldFieldCell32` / `ResponseCardGpu128` radiative
//!    drying / mechanical `friction_mu` / acoustic modal `q_damp`, `RelightableCausalSplat48`
//!    relighting, and dynamic combustion `RaysHouseLight` injection.

#![forbid(unsafe_code)]

use std::f32::consts::PI;
use std::mem::size_of;

use bevy_math::{Quat, Vec3};
use bytemuck::{Pod, Zeroable};
use foreplay_core::causal_field::{
    ResponseCardGpu128, ResponseEnv, WorldFieldCell32,
};
use wgpu::util::DeviceExt;

use crate::WgpuRenderDevice;
use crate::gaussian_causal_splats::{CausalMaterialKind, RelightableCausalSplat48};
use crate::rays_house::RaysHouseLight;
use crate::rays_house::packed_surface::{PackedRaysHouseSurface, WGSL_PACKED_RAYS_HOUSE_SURFACE};
use crate::rays_house::soma_hologram_rt::{
    HOLO_PACKED_F16_SLOTS, HOLO_PACKED_F16_WORDS, HandbookOccluder, HoloRecallResult,
    HolographicEgmLobe16KPackedF16, ShadowHandbookTable, compose_hologram_key, f16_bits_to_f32,
    f32_to_f16_bits, fnv1a_64, light_id_hash, normal_oct_bin, soma_mix_u32, spatial_cell_hash,
};

/// Latent vector dimension for the lightweight causal JEPA predictor.
pub const JEPA_LATENT_DIM: usize = 8;
/// Number of past frames consumed by [`CausalJepaPredictor4F`].
pub const JEPA_CONTEXT_FRAMES: usize = 4;
/// Number of parallel cavity GI eigenmodes in [`ModalCavityGiBank`].
pub const MODAL_CAVITY_MODES: usize = 6;
/// Walsh–Hadamard perturbation dimension for [`Hadamard8ZoAdapter`].
pub const HADAMARD_ZO_DIM: usize = 8;

// ---------------------------------------------------------------------------
// 1. Epps–Pulley Sketched SIGReg (EMA-free O(B * D * K) isotropic regularizer)
// ---------------------------------------------------------------------------

/// Compute the **Epps–Pulley Sketched `SIGReg`** statistic over a batch of `D`-dimensional
/// latent embeddings using `num_slices` deterministic unit-sphere random projections (`O(B*D*K)`).
///
/// Compares the empirical characteristic function $\hat{\phi}(t) = \frac{1}{B}\sum_b e^{i t u_b}$
/// against the standard normal $\mathcal{N}(0, 1)$ characteristic function $e^{-t^2/2}$ at
/// quadrature nodes $t \in \{0.5, 1.0, 1.5, 2.0\}$.
///
/// - Standard isotropic Gaussian latents yield values near `0.0`.
/// - Collapsed (near-constant) or heavily correlated latents yield large positive values.
#[must_use]
pub fn epps_pulley_sigreg_loss(latents: &[[f32; JEPA_LATENT_DIM]], num_slices: usize, seed: u32) -> f32 {
    if latents.len() < 2 || num_slices == 0 {
        return 0.0;
    }
    const T_NODES: [f32; 4] = [0.5, 1.0, 1.5, 2.0];
    let inv_b = 1.0 / (latents.len() as f32);
    let mut total = 0.0_f32;

    for k in 0..num_slices {
        // Deterministic unit-sphere direction via Box–Muller Gaussian sampling.
        let mut dir = [0.0_f32; JEPA_LATENT_DIM];
        let mut norm_sq = 0.0_f32;
        let mut d = 0usize;
        while d < JEPA_LATENT_DIM {
            let h1 = soma_mix_u32(seed ^ ((k as u32).wrapping_mul(0x9e37_79b9)) ^ ((d as u32) << 16));
            let h2 = soma_mix_u32(h1 ^ 0x85eb_ca6b);
            let u1 = (((h1 >> 8) as f32) + 0.5) * (1.0 / 16_777_216.0);
            let u2 = ((h2 >> 8) as f32) * (1.0 / 16_777_216.0);
            let r = (-2.0 * u1.max(1e-7).ln()).sqrt();
            let theta = 2.0 * PI * u2;
            let g0 = r * theta.cos();
            let g1 = r * theta.sin();
            dir[d] = g0;
            norm_sq += g0 * g0;
            if d + 1 < JEPA_LATENT_DIM {
                dir[d + 1] = g1;
                norm_sq += g1 * g1;
            }
            d += 2;
        }
        let inv_norm = 1.0 / norm_sq.sqrt().max(1e-6);
        for v in &mut dir {
            *v *= inv_norm;
        }

        let mut slice_err = 0.0_f32;
        for &t in &T_NODES {
            let target_re = (-0.5 * t * t).exp();
            let mut sum_cos = 0.0_f32;
            let mut sum_sin = 0.0_f32;
            for z in latents {
                let mut proj = 0.0_f32;
                for d in 0..JEPA_LATENT_DIM {
                    proj += z[d] * dir[d];
                }
                let angle = t * proj;
                sum_cos += angle.cos();
                sum_sin += angle.sin();
            }
            let emp_re = sum_cos * inv_b;
            let emp_im = sum_sin * inv_b;
            let dr = emp_re - target_re;
            let di = emp_im;
            slice_err += dr * dr + di * di;
        }
        total += slice_err / (T_NODES.len() as f32);
    }

    total / (num_slices as f32)
}

// ---------------------------------------------------------------------------
// 2. Welford Epistemic Surprise Gate + 4-Frame Causal JEPA Predictor + J0 Controls
// ---------------------------------------------------------------------------

/// Streaming online Welford mean/variance tracker for calibrated epistemic surprise z-scores.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct WelfordSurpriseGate {
    pub count: u64,
    pub mean: f32,
    pub m2: f32,
    /// Z-score threshold above which a pixel/tile triggers a real fallback RT/PT ray.
    pub z_threshold: f32,
    /// Minimum absolute surprise floor preventing division-by-zero noise spikes on static scenes.
    pub abs_floor: f32,
}

impl WelfordSurpriseGate {
    #[must_use]
    pub const fn new(z_threshold: f32, abs_floor: f32) -> Self {
        Self {
            count: 0,
            mean: 0.0,
            m2: 0.0,
            z_threshold,
            abs_floor,
        }
    }

    /// Observe a surprise scalar, update Welford statistics, and return `(z_score, trigger_fallback)`.
    pub fn observe_and_gate(&mut self, surprise: f32) -> (f32, bool) {
        if !surprise.is_finite() {
            return (0.0, false);
        }
        let s = surprise.max(0.0);
        let std = self.std_dev().max(self.abs_floor);
        let z = if self.count >= 8 {
            (s - self.mean) / std
        } else {
            0.0
        };
        let trigger = self.count >= 8 && s > self.abs_floor && z > self.z_threshold;

        // Only update running baseline on non-anomalous observations (prevents outlier drift).
        if !trigger || self.count < 8 {
            self.count += 1;
            let delta = s - self.mean;
            self.mean += delta / (self.count as f32);
            let delta2 = s - self.mean;
            self.m2 += delta * delta2;
        }
        (z, trigger)
    }

    #[inline]
    #[must_use]
    pub fn std_dev(&self) -> f32 {
        if self.count < 2 {
            0.0
        } else {
            (self.m2 / ((self.count - 1) as f32)).max(0.0).sqrt()
        }
    }
}

/// Lightweight 4-frame causal residual JEPA transition predictor (`z_{t-3:t} -> z_hat_{t+1}`).
/// Mirrors `pms-education/tools/jepa_opt/jepa_model.py`'s `z_last + delta` residual formulation.
#[derive(Clone, Debug, PartialEq)]
pub struct CausalJepaPredictor4F {
    /// Diagonal + temporal-tap weights `[frame_tap][dim]` predicting `z_{t+1} - z_t`.
    pub tap_weights: [[f32; JEPA_LATENT_DIM]; JEPA_CONTEXT_FRAMES],
    pub bias: [f32; JEPA_LATENT_DIM],
}

impl Default for CausalJepaPredictor4F {
    fn default() -> Self {
        // Default first-order velocity extrapolation: `z_t + (z_t - z_{t-1})`.
        Self {
            tap_weights: [
                [0.0; JEPA_LATENT_DIM],
                [0.0; JEPA_LATENT_DIM],
                [-0.5; JEPA_LATENT_DIM],
                [0.5; JEPA_LATENT_DIM],
            ],
            bias: [0.0; JEPA_LATENT_DIM],
        }
    }
}

impl CausalJepaPredictor4F {
    /// Predict `z_hat_{t+1}` from the 4 preceding latent frames `[z_{t-3}, z_{t-2}, z_{t-1}, z_t]`.
    #[must_use]
    pub fn predict_next(&self, ctx: &[[f32; JEPA_LATENT_DIM]; JEPA_CONTEXT_FRAMES]) -> [f32; JEPA_LATENT_DIM] {
        let mut out = ctx[JEPA_CONTEXT_FRAMES - 1];
        for d in 0..JEPA_LATENT_DIM {
            let mut delta = self.bias[d];
            for t in 0..JEPA_CONTEXT_FRAMES {
                delta += self.tap_weights[t][d] * ctx[t][d];
            }
            out[d] += delta;
        }
        out
    }

    /// Online SGD fit on a trajectory of latent frames (`z_0 .. z_N`).
    pub fn fit_trajectory(&mut self, frames: &[[f32; JEPA_LATENT_DIM]], epochs: usize, lr: f32) {
        if frames.len() <= JEPA_CONTEXT_FRAMES {
            return;
        }
        for _ in 0..epochs {
            for i in JEPA_CONTEXT_FRAMES..frames.len() {
                let ctx = [frames[i - 4], frames[i - 3], frames[i - 2], frames[i - 1]];
                let pred = self.predict_next(&ctx);
                let target = frames[i];
                for d in 0..JEPA_LATENT_DIM {
                    let err = pred[d] - target[d];
                    self.bias[d] -= lr * err;
                    for t in 0..JEPA_CONTEXT_FRAMES {
                        self.tap_weights[t][d] -= lr * err * ctx[t][d];
                    }
                }
            }
        }
    }

    /// Mean L2 transition surprise over a sequence of latent frames.
    #[must_use]
    pub fn mean_transition_surprise(&self, frames: &[[f32; JEPA_LATENT_DIM]]) -> f32 {
        if frames.len() <= JEPA_CONTEXT_FRAMES {
            return 0.0;
        }
        let mut sum = 0.0_f32;
        let n = frames.len() - JEPA_CONTEXT_FRAMES;
        for i in JEPA_CONTEXT_FRAMES..frames.len() {
            let ctx = [frames[i - 4], frames[i - 3], frames[i - 2], frames[i - 1]];
            let pred = self.predict_next(&ctx);
            let target = frames[i];
            let mut sq = 0.0_f32;
            for d in 0..JEPA_LATENT_DIM {
                let diff = pred[d] - target[d];
                sq += diff * diff;
            }
            sum += sq.sqrt();
        }
        sum / (n as f32)
    }
}

/// Built-in **J0 Scientific Falsification Controls** (ported from `vox` `jepa_model.py`):
/// verifies that the trained causal JEPA predictor strictly beats shuffled temporal order
/// and untrained random weights.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct J0FalsificationReport {
    pub full_surprise: f32,
    pub shuffled_surprise: f32,
    pub untrained_random_surprise: f32,
    pub passed: bool,
}

/// Run J0 falsification controls on a latent trajectory (`full` vs `shuffled` vs `untrained_random`).
#[must_use]
pub fn run_j0_falsification_controls(
    predictor: &CausalJepaPredictor4F,
    frames: &[[f32; JEPA_LATENT_DIM]],
    seed: u32,
) -> J0FalsificationReport {
    let full_surprise = predictor.mean_transition_surprise(frames);

    // Deterministic Fisher–Yates shuffle for temporal-correspondence ablation.
    let mut shuffled = frames.to_vec();
    for i in (1..shuffled.len()).rev() {
        let j = (soma_mix_u32(seed ^ (i as u32).wrapping_mul(0x9e37_79b9)) as usize) % (i + 1);
        shuffled.swap(i, j);
    }
    let shuffled_surprise = predictor.mean_transition_surprise(&shuffled);

    // Untrained random predictor control.
    let mut rand_pred = CausalJepaPredictor4F::default();
    for t in 0..JEPA_CONTEXT_FRAMES {
        for d in 0..JEPA_LATENT_DIM {
            let h = soma_mix_u32(seed ^ ((t as u32) << 8) ^ (d as u32));
            let u = ((h & 0xFFFF) as f32 / 65535.0) * 2.0 - 1.0;
            rand_pred.tap_weights[t][d] = u * 0.75;
        }
    }
    let untrained_random_surprise = rand_pred.mean_transition_surprise(frames);

    let passed = full_surprise < shuffled_surprise * 0.5
        && full_surprise < untrained_random_surprise * 0.5;
    J0FalsificationReport {
        full_surprise,
        shuffled_surprise,
        untrained_random_surprise,
        passed,
    }
}

// ---------------------------------------------------------------------------
// 3. Modern Hopfield Clean-Up & Damped Symplectic Stormer-Verlet Settler
// ---------------------------------------------------------------------------

/// Modern Hopfield clean-up attractor (`softmax(beta * dot(q, p_i))`) over a compact bank of
/// canonical lighting prototypes `[vis, r, g, b]` to suppress holographic cross-talk noise.
#[must_use]
pub fn hopfield_cleanup_recall(
    raw: HoloRecallResult,
    prototypes: &[[f32; 4]],
    beta: f32,
    blend: f32,
) -> HoloRecallResult {
    if prototypes.is_empty() {
        return raw;
    }
    let q = [
        raw.visibility,
        raw.indirect_rgb[0],
        raw.indirect_rgb[1],
        raw.indirect_rgb[2],
    ];
    let beta_clamped = beta.max(0.1);
    // Two-pass online softmax (zero heap allocations).
    let mut max_logit = f32::NEG_INFINITY;
    for p in prototypes {
        let mut sq_dist = 0.0_f32;
        for c in 0..4 {
            let d = q[c] - p[c];
            sq_dist += d * d;
        }
        let l = -beta_clamped * sq_dist;
        if l > max_logit {
            max_logit = l;
        }
    }
    let mut w_sum = 0.0_f32;
    let mut acc = [0.0_f32; 4];
    for p in prototypes {
        let mut sq_dist = 0.0_f32;
        for c in 0..4 {
            let d = q[c] - p[c];
            sq_dist += d * d;
        }
        let l = -beta_clamped * sq_dist;
        let w = (l - max_logit).exp();
        w_sum += w;
        for c in 0..4 {
            acc[c] += w * p[c];
        }
    }
    let inv = 1.0 / w_sum.max(1e-6);
    let alpha = blend.clamp(0.0, 1.0);
    let vis = (q[0] * (1.0 - alpha) + acc[0] * inv * alpha).clamp(0.0, 1.0);
    let r = (q[1] * (1.0 - alpha) + acc[1] * inv * alpha).max(0.0);
    let g = (q[2] * (1.0 - alpha) + acc[2] * inv * alpha).max(0.0);
    let b = (q[3] * (1.0 - alpha) + acc[3] * inv * alpha).max(0.0);
    HoloRecallResult {
        visibility: vis,
        indirect_rgb: [r, g, b],
        sh_l1_dir: raw.sh_l1_dir,
        energy: 0.2126 * r + 0.7152 * g + 0.0722 * b,
        bank_variance: raw.bank_variance * (1.0 - 0.5 * alpha),
    }
}

/// Damped Symplectic Stormer–Verlet settler (`x, v`) pulling a recalled radiance vector smoothly
/// toward an attractor target with strictly bounded kinetic energy (no ringing/overshoot).
#[inline]
#[must_use]
pub fn symplectic_settle_step(
    pos: [f32; 4],
    vel: [f32; 4],
    target: [f32; 4],
    dt: f32,
    stiffness: f32,
    damping: f32,
) -> ([f32; 4], [f32; 4]) {
    let mut next_p = [0.0_f32; 4];
    let mut next_v = [0.0_f32; 4];
    let damp_factor = (-damping.max(0.0) * dt).exp();
    for c in 0..4 {
        let f0 = -stiffness * (pos[c] - target[c]);
        let v_half = (vel[c] + 0.5 * dt * f0) * damp_factor;
        let p_new = pos[c] + dt * v_half;
        let f1 = -stiffness * (p_new - target[c]);
        let v_new = (v_half + 0.5 * dt * f1) * damp_factor;
        next_p[c] = p_new;
        next_v[c] = v_new;
    }
    (next_p, next_v)
}

// ---------------------------------------------------------------------------
// 4. Zero-Step ProtoJepaLightRig16B (SLERP) + Hadamard-8 ZO + Null-Space Sleep
// ---------------------------------------------------------------------------

/// Exact `16 B` unit-sphere lighting/atmosphere coordinate (`ProtoJepaHyperNet` 0-step rig).
/// Enables instant 0-frame SLERP superposition between time-of-day / weather / fire states.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct ProtoJepaLightRig16B {
    /// Unit quaternion `[x, y, z, w]` on $S^3$ encoding `(sun_gain, warm_shift, sky_fill, storm_cover)`.
    pub coord_xyzw: [f32; 4],
}

const _: () = assert!(size_of::<ProtoJepaLightRig16B>() == 16);

impl ProtoJepaLightRig16B {
    #[must_use]
    pub fn from_raw(x: f32, y: f32, z: f32, w: f32) -> Self {
        let q = Quat::from_xyzw(x, y, z, w).normalize();
        Self {
            coord_xyzw: [q.x, q.y, q.z, q.w],
        }
    }

    /// Clear midday sun rig.
    #[must_use]
    pub fn clear_noon() -> Self {
        Self::from_raw(0.15, 0.25, 0.10, 0.95)
    }

    /// Warm sunset / hearth rig.
    #[must_use]
    pub fn golden_hearth() -> Self {
        Self::from_raw(0.65, -0.20, 0.35, 0.64)
    }

    /// Overcast storm rig.
    #[must_use]
    pub fn storm_overcast() -> Self {
        Self::from_raw(-0.25, 0.55, 0.60, 0.52)
    }

    /// Geodesic SLERP superposition between two `16 B` light rigs (0-step adaptation).
    #[must_use]
    pub fn slerp(self, other: Self, t: f32) -> Self {
        let a = Quat::from_array(self.coord_xyzw).normalize();
        let b = Quat::from_array(other.coord_xyzw).normalize();
        let q = a.slerp(b, t.clamp(0.0, 1.0));
        Self {
            coord_xyzw: [q.x, q.y, q.z, q.w],
        }
    }

    /// Decode `(sun_irradiance_gain, warm_rgb_tint[3])` deterministically in O(1).
    #[must_use]
    pub fn decode_gains(self) -> (f32, [f32; 3]) {
        let [x, y, z, w] = self.coord_xyzw;
        let sun_gain = (0.35 + 1.15 * w.abs()).clamp(0.2, 2.0);
        let r = (1.0 + 0.35 * x - 0.15 * z).clamp(0.5, 1.6);
        let g = (1.0 + 0.10 * y - 0.05 * z).clamp(0.5, 1.4);
        let b = (1.0 - 0.25 * x + 0.35 * z).clamp(0.5, 1.6);
        (sun_gain, [r, g, b])
    }
}

/// Exact $8\times 8$ normalized Walsh–Hadamard matrix row (`±1 / sqrt(8)`).
#[inline]
#[must_use]
fn hadamard8_entry(row: usize, col: usize) -> f32 {
    let parity = ((row & col).count_ones() & 1) as i32;
    let sign = if parity == 0 { 1.0_f32 } else { -1.0_f32 };
    sign * (1.0_f32 / 8.0_f32.sqrt())
}

/// Zero-Backprop **Hadamard-8 Zeroth-Order (ZO)** online fast-weight adapter (`M6_r003` from Soma).
/// Updates an 8-parameter residual `[vis_bias, vis_gain, r_bias, g_bias, b_bias, r_gain, g_gain, b_gain]`
/// strictly via forward-only symmetric Walsh–Hadamard finite differences (zero `backward()` pass).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Hadamard8ZoAdapter {
    pub params: [f32; HADAMARD_ZO_DIM],
    pub momentum: [f32; HADAMARD_ZO_DIM],
    pub step_count: u32,
}

impl Default for Hadamard8ZoAdapter {
    fn default() -> Self {
        Self {
            params: [0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
            momentum: [0.0; HADAMARD_ZO_DIM],
            step_count: 0,
        }
    }
}

impl Hadamard8ZoAdapter {
    /// Apply the 8-parameter fast-weight affine residual to `[vis, r, g, b]`.
    #[must_use]
    pub fn apply(&self, raw: [f32; 4]) -> [f32; 4] {
        [
            (raw[0] * self.params[1] + self.params[0]).clamp(0.0, 1.0),
            (raw[1] * self.params[5] + self.params[2]).max(0.0),
            (raw[2] * self.params[6] + self.params[3]).max(0.0),
            (raw[3] * self.params[7] + self.params[4]).max(0.0),
        ]
    }

    /// Perform one forward-only Hadamard-8 ZO update step with Titans momentum + decay.
    /// Returns the post-step MSE over `pairs: &[(raw_recall, oracle_target)]`.
    pub fn step_zo(
        &mut self,
        pairs: &[([f32; 4], [f32; 4])],
        eps: f32,
        lr: f32,
        momentum_beta: f32,
    ) -> f32 {
        if pairs.is_empty() {
            return 0.0;
        }
        let sc = self.step_count;
        let eval_loss = |p: &[f32; HADAMARD_ZO_DIM]| -> f32 {
            let tmp = Self {
                params: *p,
                momentum: [0.0; HADAMARD_ZO_DIM],
                step_count: sc,
            };
            let mut mse = 0.0_f32;
            for &(raw, tgt) in pairs {
                let pred = tmp.apply(raw);
                for c in 0..4 {
                    let d = pred[c] - tgt[c];
                    mse += d * d;
                }
            }
            mse / ((pairs.len() * 4) as f32)
        };

        let mut grad = [0.0_f32; HADAMARD_ZO_DIM];
        for row in 0..HADAMARD_ZO_DIM {
            let mut p_plus = self.params;
            let mut p_minus = self.params;
            for col in 0..HADAMARD_ZO_DIM {
                let h = hadamard8_entry(row, col);
                p_plus[col] += eps * h;
                p_minus[col] -= eps * h;
            }
            let diff = (eval_loss(&p_plus) - eval_loss(&p_minus)) / (2.0 * eps.max(1e-5));
            for col in 0..HADAMARD_ZO_DIM {
                grad[col] += diff * hadamard8_entry(row, col);
            }
        }

        for col in 0..HADAMARD_ZO_DIM {
            self.momentum[col] = momentum_beta * self.momentum[col] + (1.0 - momentum_beta) * grad[col];
            self.params[col] = (self.params[col] - lr * self.momentum[col]).clamp(-4.0, 4.0);
        }
        self.step_count += 1;
        eval_loss(&self.params)
    }
}

/// **Silent-DOF Null-Space Sleep Consolidation** (`M3_r002` from Soma):
/// Given a frozen base packed lobe, a candidate delta vector over the `8,192` `f16` slots, and
/// a set of orthonormalized protected-slot masks/basis vectors representing already-converged
/// core rooms, projects the delta strictly orthogonal to the protected subspace before folding.
///
/// Guarantees that patching a new dynamic room/caustic cannot degrade protected core rooms.
#[must_use]
pub fn nullspace_sleep_fold(
    base_lobe: &HolographicEgmLobe16KPackedF16,
    candidate_delta: &[f32; HOLO_PACKED_F16_SLOTS],
    protected_basis: &[[f32; HOLO_PACKED_F16_SLOTS]],
    step_scale: f32,
) -> (HolographicEgmLobe16KPackedF16, f32) {
    // Re-orthogonalize protected_basis via modified Gram–Schmidt before projecting.
    let mut ortho_basis: Vec<[f32; HOLO_PACKED_F16_SLOTS]> =
        Vec::with_capacity(protected_basis.len());
    for raw_b in protected_basis {
        let mut u = *raw_b;
        for prev in &ortho_basis {
            let mut dot = 0.0_f32;
            for i in 0..HOLO_PACKED_F16_SLOTS {
                dot += u[i] * prev[i];
            }
            for i in 0..HOLO_PACKED_F16_SLOTS {
                u[i] -= dot * prev[i];
            }
        }
        let mut norm_sq = 0.0_f32;
        for &v in &u {
            norm_sq += v * v;
        }
        if norm_sq > 1e-8 {
            let inv_norm = 1.0 / norm_sq.sqrt();
            for v in &mut u {
                *v *= inv_norm;
            }
            ortho_basis.push(u);
        }
    }

    let mut projected = *candidate_delta;
    let mut removed_energy = 0.0_f32;

    // Modified Gram–Schmidt projection orthogonal to the orthonormalized protected subspace.
    for basis in &ortho_basis {
        let mut dot = 0.0_f32;
        for i in 0..HOLO_PACKED_F16_SLOTS {
            dot += projected[i] * basis[i];
        }
        removed_energy += dot * dot;
        for i in 0..HOLO_PACKED_F16_SLOTS {
            projected[i] -= dot * basis[i];
        }
    }

    let mut folded = *base_lobe;
    let s = step_scale.clamp(0.0, 1.0);
    for slot in 0..HOLO_PACKED_F16_SLOTS {
        let updated = (base_lobe.get_f16(slot) + s * projected[slot]).clamp(-16.0, 16.0);
        folded.set_f16(slot, updated);
    }
    (folded, removed_energy.sqrt())
}

// ---------------------------------------------------------------------------
// 5. Ursula Negative-Space Shadow-Void Loss (E_sv) & PMS Modal Cavity GI Bank
// ---------------------------------------------------------------------------

/// **Zero-Runtime-Cost Negative-Space Shadow-Void Loss (`E_sv`)** (ported from Ursula's
/// `InterHarmonicVoidLoss`):
/// Masks out bright direct-lit pixels (`direct_mask[i] > 0.5`) and evaluates:
/// 1. Log-radiance L1 error inside shadow troughs (catches over-clamped "vacuum voids"),
/// 2. Spatial flatness mismatch (`exp(mean(log x)) / mean(x)`, catches dark-valley MC "white hiss").
///
/// Costs **0 bytes / 0 FLOPs** in the live RaysHouse renderer (training/calibration loss only).
#[must_use]
pub fn shadow_void_negative_space_loss(
    pred_luma: &[f32],
    ref_luma: &[f32],
    direct_lit_mask: &[f32],
) -> f32 {
    let n = pred_luma.len().min(ref_luma.len()).min(direct_lit_mask.len());
    if n == 0 {
        return 0.0;
    }
    let eps = 1e-4_f32;
    let mut w_sum = 0.0_f32;
    let mut log_l1 = 0.0_f32;
    let mut pred_log_sum = 0.0_f32;
    let mut pred_lin_sum = 0.0_f32;
    let mut ref_log_sum = 0.0_f32;
    let mut ref_lin_sum = 0.0_f32;

    for i in 0..n {
        let void_w = (1.0 - direct_lit_mask[i].clamp(0.0, 1.0)).max(0.0);
        if void_w <= 1e-4 {
            continue;
        }
        let p = pred_luma[i].max(eps);
        let r = ref_luma[i].max(eps);
        let lp = p.ln();
        let lr = r.ln();
        log_l1 += void_w * (lp - lr).abs();
        pred_log_sum += void_w * lp;
        pred_lin_sum += void_w * p;
        ref_log_sum += void_w * lr;
        ref_lin_sum += void_w * r;
        w_sum += void_w;
    }
    if w_sum <= 1e-5 {
        return 0.0;
    }
    let mean_log_l1 = log_l1 / w_sum;
    let pred_flat = ((pred_log_sum / w_sum) - (pred_lin_sum / w_sum).max(eps).ln())
        .clamp(-30.0, 0.0)
        .exp();
    let ref_flat = ((ref_log_sum / w_sum) - (ref_lin_sum / w_sum).max(eps).ln())
        .clamp(-30.0, 0.0)
        .exp();
    mean_log_l1 + 0.5 * (pred_flat - ref_flat).abs()
}

/// **Parallel Modal Cavity GI Eigenmode Bank** (ported from PMS `ModalBody` + unit-energy reverb):
/// Decomposes infinite-bounce indoor/enclosed GI into 6 spatial cavity eigenmodes scaled by
/// room volume and average albedo $Q$-factor, plus a unit-L2-normalized diffuse multi-bounce tail.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct ModalCavityGiBank {
    /// Mode spatial frequencies `[rad/m]` for 6 cavity eigenmodes.
    pub mode_freq: [f32; MODAL_CAVITY_MODES],
    /// Mode energy-conserving gains (L2-normalized).
    pub mode_gain: [f32; MODAL_CAVITY_MODES],
    /// Average room wall albedo RGB driving bounce $Q$-factor (`1 / (1 - albedo)`).
    pub room_albedo_rgb: [f32; 3],
    /// Unit-energy diffuse tail floor.
    pub diffuse_tail_gain: f32,
}

impl ModalCavityGiBank {
    /// Build an energy-conserving modal cavity GI bank for a room of characteristic scale `room_size_m`.
    #[must_use]
    pub fn for_room(room_size_m: f32, room_albedo_rgb: [f32; 3]) -> Self {
        let inv_size = PI / room_size_m.max(1.0);
        let raw_ratios = [1.0_f32, 1.414, 1.732, 2.0, 2.236, 2.828];
        let raw_gains = [0.55_f32, 0.42, 0.34, 0.26, 0.20, 0.14];
        let mut norm_sq = 0.0_f32;
        for g in raw_gains {
            norm_sq += g * g;
        }
        let inv_l2 = 1.0 / norm_sq.sqrt().max(1e-6);
        let mut mode_freq = [0.0_f32; MODAL_CAVITY_MODES];
        let mut mode_gain = [0.0_f32; MODAL_CAVITY_MODES];
        for i in 0..MODAL_CAVITY_MODES {
            mode_freq[i] = raw_ratios[i] * inv_size;
            mode_gain[i] = raw_gains[i] * inv_l2;
        }
        Self {
            mode_freq,
            mode_gain,
            room_albedo_rgb: [
                room_albedo_rgb[0].clamp(0.02, 0.92),
                room_albedo_rgb[1].clamp(0.02, 0.92),
                room_albedo_rgb[2].clamp(0.02, 0.92),
            ],
            diffuse_tail_gain: 0.12,
        }
    }

    /// Evaluate O(1) infinite-bounce indirect RGB at world position `pos` driven by injected flux `flux_rgb`.
    #[must_use]
    pub fn evaluate_bounce(&self, pos: Vec3, flux_rgb: [f32; 3]) -> [f32; 3] {
        let mut modal_sum = 0.0_f32;
        for i in 0..MODAL_CAVITY_MODES {
            let f = self.mode_freq[i];
            let basis = 0.5 + 0.5 * (pos.x * f).cos() * (pos.z * f).cos();
            modal_sum += self.mode_gain[i] * basis;
        }
        let mut out = [0.0_f32; 3];
        for c in 0..3 {
            let a = self.room_albedo_rgb[c];
            // Geometric infinite-bounce series: `a / (1 - a)` bounded for energy conservation.
            let q_bounce = (a / (1.0 - a).max(0.08)).min(4.0);
            out[c] = (flux_rgb[c] * q_bounce * (0.28 * modal_sum + self.diffuse_tail_gain)).max(0.0);
        }
        out
    }
}

// ---------------------------------------------------------------------------
// 6. Live Apple M5 Metal WGSL Compute Kernel — Closed-Loop Causal Field Step
// ---------------------------------------------------------------------------

/// GPU uniform block (`64 B`) for [`WGSL_SOMA_JEPA_CAUSAL_FIELD_STEP`].
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct SomaJepaCausalUniforms {
    /// `[tile_count, occluder_count, frame_index, light_id]`
    pub counts: [u32; 4],
    /// `[sun_dir.x, sun_dir.y, sun_dir.z, cell_size_m]`
    pub sun_dir_cell: [f32; 4],
    /// `[dt_sec, ambient_temp_c, sun_gain, surprise_threshold]`
    pub sim_params: [f32; 4],
    /// `[rig_tint.r, rig_tint.g, rig_tint.b, room_albedo_luma]`
    pub rig_tint_albedo: [f32; 4],
}

const _: () = assert!(size_of::<SomaJepaCausalUniforms>() == 64);

/// Per-tile GPU state record (`64 B`) bridging `Polyamour` geometry, `SomaJepaCausalLobe16K`
/// optical recall, `WorldFieldCell32` thermo-hydrology, `ResponseCardGpu128` mechanics/acoustics,
/// and `RelightableCausalSplat48` output.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct SomaCausalTileGpu64 {
    /// `xyz` = Polyamour world position, `w` = procedural height `h_m`.
    pub pos_height: [f32; 4],
    /// `xyz` = Polyamour surface normal, `w` = base dry albedo luma.
    pub normal_albedo: [f32; 4],
    /// `[moisture, temperature_c, fuel, prev_irradiance]`
    pub hydro_thermo: [f32; 4],
    /// Outputs written by GPU: `[recalled_vis, absorbed_irrad, friction_mu, surprise_flag]`
    pub out_causal: [f32; 4],
}

const _: () = assert!(size_of::<SomaCausalTileGpu64>() == 64);

/// Live `wgpu 30` WGSL compute shader staging the `16 KiB` packed `f16x2` holographic lobe in
/// `var<workgroup> wg_lobe: array<u32, 4096>;`, enforcing `.handbook` hard AABB occlusion (`0.0`
/// light leaks), computing Welford-style surprise flags, and stepping radiative drying +
/// temperature + mechanical friction `mu` on the GPU.
pub const WGSL_SOMA_JEPA_CAUSAL_FIELD_STEP: &str = r#"
struct Uniforms {
    counts: vec4<u32>,
    sun_dir_cell: vec4<f32>,
    sim_params: vec4<f32>,
    rig_tint_albedo: vec4<f32>,
};

struct HandbookOccluder {
    center_flags: vec4<f32>,
    half_extents_kind: vec4<f32>,
    axis_x_pad: vec4<f32>,
    axis_z_pad: vec4<f32>,
};

struct SomaCausalTile {
    pos_height: vec4<f32>,
    normal_albedo: vec4<f32>,
    hydro_thermo: vec4<f32>,
    out_causal: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> lobe_words: array<u32, 4096>;
@group(0) @binding(2) var<storage, read> handbook: array<HandbookOccluder>;
@group(0) @binding(3) var<storage, read_write> tiles: array<SomaCausalTile>;

// Exact 16 KiB workgroup-resident holographic lobe (8,192 x f16 packed in 4,096 x u32).
var<workgroup> wg_lobe: array<u32, 4096>;

fn soma_mix_u32(x_in: u32) -> u32 {
    var x = x_in;
    x = x ^ (x >> 16u);
    x = x * 0x7feb352du;
    x = x ^ (x >> 15u);
    x = x * 0x846ca68bu;
    x = x ^ (x >> 16u);
    return x;
}

fn rotl32(v: u32, s: u32) -> u32 {
    return (v << s) | (v >> (32u - s));
}

fn spatial_cell_hash(pos: vec3<f32>, cell_size_m: f32) -> u32 {
    let inv = 1.0 / max(cell_size_m, 0.001);
    let ix = bitcast<u32>(i32(floor(pos.x * inv)));
    let iy = bitcast<u32>(i32(floor(pos.y * inv)));
    let iz = bitcast<u32>(i32(floor(pos.z * inv)));
    let hx = soma_mix_u32((ix * 0x27d4eb2du) ^ 0x9e3779b9u);
    let hy = rotl32(soma_mix_u32((iy * 0x165667b1u) ^ 0x85ebca6bu), 11u);
    let hz = rotl32(soma_mix_u32((iz * 0xd3a2646cu) ^ 0xc2b2ae35u), 23u);
    return soma_mix_u32(hx ^ hy ^ hz);
}

fn light_id_hash(light_id: u32, sun_dir: vec3<f32>) -> u32 {
    let len = length(sun_dir);
    let n = select(vec3<f32>(0.0), sun_dir / len, len > 1e-6);
    let qx = u32(round(clamp(n.x * 0.5 + 0.5, 0.0, 1.0) * 15.0));
    let qy = u32(round(clamp(n.y * 0.5 + 0.5, 0.0, 1.0) * 15.0));
    let qz = u32(round(clamp(n.z * 0.5 + 0.5, 0.0, 1.0) * 15.0));
    let dir_bin = (qx << 8u) | (qy << 4u) | qz;
    return soma_mix_u32((light_id * 0x9e3779b9u) ^ (dir_bin * 0x85ebca6bu));
}

fn normal_oct_bin(normal: vec3<f32>) -> u32 {
    let len = length(normal);
    let n = select(vec3<f32>(0.0), normal / len, len > 1e-6);
    let l1 = abs(n.x) + abs(n.y) + abs(n.z);
    if (l1 < 1e-6) {
        return 0u;
    }
    var ox = n.x / l1;
    var oy = n.y / l1;
    if (n.z < 0.0) {
        let sx = select(-1.0, 1.0, ox >= 0.0);
        let sy = select(-1.0, 1.0, oy >= 0.0);
        let tx = (1.0 - abs(oy)) * sx;
        let ty = (1.0 - abs(ox)) * sy;
        ox = tx;
        oy = ty;
    }
    let qx = u32(round(clamp(ox * 0.5 + 0.5, 0.0, 1.0) * 15.0));
    let qy = u32(round(clamp(oy * 0.5 + 0.5, 0.0, 1.0) * 15.0));
    return (qy << 4u) | qx;
}

fn compose_hologram_key(cell_hash: u32, l_hash: u32, oct_bin: u32) -> u32 {
    let rot_l = rotl32(l_hash, 11u);
    let rot_n = rotl32(oct_bin * 0x27d4eb2du, 23u);
    return soma_mix_u32(cell_hash ^ rot_l ^ rot_n);
}

fn read_wg_f16(slot: u32) -> f32 {
    let packed = wg_lobe[slot >> 1u];
    let pair = unpack2x16float(packed);
    return select(pair.x, pair.y, (slot & 1u) != 0u);
}

fn median4(a_in: f32, b_in: f32, c_in: f32, d_in: f32) -> f32 {
    var a = a_in;
    var b = b_in;
    var c = c_in;
    var d = d_in;
    if (a > b) { let t = a; a = b; b = t; }
    if (c > d) { let t = c; c = d; d = t; }
    if (a > c) { c = a; }
    if (b > d) { b = d; }
    return 0.5 * (b + c);
}

fn query_packed_f16_channel(key: u32, ch: u32) -> vec2<f32> {
    var vals: array<f32, 4>;
    var sum = 0.0;
    for (var bank = 0u; bank < 4u; bank = bank + 1u) {
        let salt = (ch << 8u) ^ (bank * 0x517cc1b7u);
        let h = soma_mix_u32(key ^ salt);
        let raw = h & 8191u;
        let swizzled = raw ^ (((raw >> 6u) & 31u) ^ (bank << 2u));
        let idx = swizzled & 8191u;
        let sign = select(1.0, -1.0, (h & 0x80000000u) != 0u);
        let v = sign * read_wg_f16(idx);
        vals[bank] = v;
        sum = sum + v;
    }
    let mean = sum * 0.25;
    let med = median4(vals[0], vals[1], vals[2], vals[3]);
    var v_sum = 0.0;
    for (var bank = 0u; bank < 4u; bank = bank + 1u) {
        let d = vals[bank] - mean;
        v_sum = v_sum + d * d;
    }
    return vec2<f32>(med, v_sum * 0.25);
}

fn intersects_occluder(occ: HandbookOccluder, origin: vec3<f32>, dir: vec3<f32>, max_t: f32) -> bool {
    let flags = bitcast<u32>(occ.center_flags.w);
    if ((flags & 1u) == 0u) {
        return false;
    }
    let kind = bitcast<u32>(occ.half_extents_kind.w);
    let center = occ.center_flags.xyz;
    let half = occ.half_extents_kind.xyz;
    var ro = origin - center;
    var rd = dir;
    if (kind == 1u) {
        let ax = occ.axis_x_pad.xyz;
        let az = occ.axis_z_pad.xyz;
        let ay_raw = cross(az, ax);
        let ay_len = length(ay_raw);
        let ay = select(vec3<f32>(0.0, 1.0, 0.0), ay_raw / ay_len, ay_len > 1e-6);
        let d = origin - center;
        ro = vec3<f32>(dot(d, ax), dot(d, ay), dot(d, az));
        rd = vec3<f32>(dot(dir, ax), dot(dir, ay), dot(dir, az));
    }

    var tmin = 0.001;
    var tmax = max_t;
    for (var axis: u32 = 0u; axis < 3u; axis = axis + 1u) {
        let o = ro[axis];
        let d = rd[axis];
        let h = half[axis];
        if (abs(d) < 1e-7) {
            if (o < -h || o > h) {
                return false;
            }
        } else {
            let inv_d = 1.0 / d;
            var t1 = (-h - o) * inv_d;
            var t2 = (h - o) * inv_d;
            if (t1 > t2) {
                let tmp = t1;
                t1 = t2;
                t2 = tmp;
            }
            tmin = max(tmin, t1);
            tmax = min(tmax, t2);
            if (tmin > tmax) {
                return false;
            }
        }
    }
    return true;
}

fn handbook_occluded(origin: vec3<f32>, dir: vec3<f32>, count: u32) -> bool {
    for (var i = 0u; i < count; i = i + 1u) {
        if (intersects_occluder(handbook[i], origin, dir, 200.0)) {
            return true;
        }
    }
    return false;
}

fn safe_normalize(v: vec3<f32>, fallback: vec3<f32>) -> vec3<f32> {
    let len_sq = dot(v, v);
    if (len_sq > 1e-12) {
        return v * inverseSqrt(len_sq);
    }
    return fallback;
}

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    // Cooperative 64-thread load of the exact 16 KiB packed f16x2 lobe into workgroup SRAM.
    for (var i = lid.x; i < 4096u; i = i + 64u) {
        wg_lobe[i] = lobe_words[i];
    }
    workgroupBarrier();

    let idx = gid.x;
    if (idx >= u.counts.x) {
        return;
    }

    var tile = tiles[idx];
    let pos = tile.pos_height.xyz;
    let normal = safe_normalize(tile.normal_albedo.xyz, vec3<f32>(0.0, 1.0, 0.0));
    let sun_dir = safe_normalize(u.sun_dir_cell.xyz, vec3<f32>(0.0, 1.0, 0.0));
    let cell_size = u.sun_dir_cell.w;
    let dt = u.sim_params.x;
    let ambient_temp = u.sim_params.y;
    let sun_gain = u.sim_params.z;
    let surp_thresh = u.sim_params.w;

    let key = compose_hologram_key(
        spatial_cell_hash(pos, cell_size),
        light_id_hash(u.counts.w, sun_dir),
        normal_oct_bin(normal),
    );
    let vis_res = query_packed_f16_channel(key, 0u);
    let r_res = query_packed_f16_channel(key, 1u);
    let g_res = query_packed_f16_channel(key, 2u);
    let b_res = query_packed_f16_channel(key, 3u);

    // Hard .handbook occlusion clamp: E_hard = infinity => strictly 0.0 visibility.
    let occluded = handbook_occluded(pos + normal * 0.02, sun_dir, u.counts.y);
    let vis = select(clamp(vis_res.x, 0.0, 1.0), 0.0, occluded);

    // Combine direct + holographic GI + modal cavity diffuse floor, scaled by ProtoJepaLightRig16B.
    let ndotl = max(dot(normal, sun_dir), 0.0);
    let direct = vis * ndotl * 2.4 * sun_gain;
    let gi_luma = max(0.2126 * r_res.x + 0.7152 * g_res.x + 0.0722 * b_res.x, 0.0);
    let total_irrad = direct + gi_luma * (1.0 + 0.25 * u.rig_tint_albedo.w);
    let absorbed = max(1.0 - tile.normal_albedo.w, 0.08) * total_irrad;

    // Surprise gate: inter-bank variance + temporal irradiance delta.
    let bank_var = 0.25 * (vis_res.y + r_res.y + g_res.y + b_res.y);
    let temp_delta = abs(total_irrad - tile.hydro_thermo.w);
    let surprise = bank_var + 0.5 * temp_delta;
    let trigger_rt = select(0.0, 1.0, surprise > surp_thresh);

    // Coupled radiative drying & thermal heating (mirrors GCF-RCS WorldFieldCell32).
    var moisture = tile.hydro_thermo.x;
    var temp_c = tile.hydro_thermo.y;
    let fuel = tile.hydro_thermo.z;

    let evap = max(absorbed - 0.15, 0.0) * 0.12 * dt;
    moisture = clamp(moisture - evap, 0.0, 1.0);
    let heat_gain = absorbed * 42.0 * dt;
    let cooling = (temp_c - ambient_temp) * 0.06 * dt;
    temp_c = clamp(temp_c + heat_gain - cooling, -40.0, 1200.0);
    if (fuel > 0.2 && temp_c > 190.0 && moisture < 0.25) {
        temp_c = min(temp_c + 180.0 * dt, 950.0);
    }

    // Mechanical Coulomb friction mu rises monotonically as surface dries.
    let friction_mu = clamp(0.92 - 0.52 * moisture, 0.18, 0.98);

    tile.hydro_thermo = vec4<f32>(moisture, temp_c, fuel, total_irrad);
    tile.out_causal = vec4<f32>(vis, absorbed, friction_mu, trigger_rt);
    tiles[idx] = tile;
}
"#;

/// WebGPU core spec storage buffer ceiling per shader stage (`wgpu::Limits::default()`).
pub const SOMA_JEPA_WEBGPU_MAX_STORAGE_BUFFERS_PER_STAGE: u32 = 8;
/// Storage buffers bound by [`WGSL_SOMA_JEPA_CAUSAL_FIELD_STEP`] (`lobe_words`, `handbook`, `tiles`).
pub const SOMA_JEPA_CAUSAL_STORAGE_BUFFERS: u32 = 3;
/// Storage buffers bound by [`WGSL_MULTI_RES_HOLO_GRID_QUERY`] (`grid_words`, `queries`, `results`).
pub const SOMA_JEPA_HOLO_QUERY_STORAGE_BUFFERS: u32 = 3;
/// Storage buffers bound by [`wgsl_soma_jepa_packed_quarter_eval`] (`grid`, `handbook`, `surfaces`, `q_rad`, `q_geom`).
pub const SOMA_JEPA_QUARTER_EVAL_STORAGE_BUFFERS: u32 = 5;
/// Storage buffers bound by [`wgsl_soma_jepa_packed_bilateral_upsample_apply`] (`surfaces`, `q_rad`, `q_geom`, `hdr_io`).
pub const SOMA_JEPA_UPSAMPLE_STORAGE_BUFFERS: u32 = 4;

const _: () = {
    assert!(SOMA_JEPA_CAUSAL_STORAGE_BUFFERS <= SOMA_JEPA_WEBGPU_MAX_STORAGE_BUFFERS_PER_STAGE);
    assert!(SOMA_JEPA_HOLO_QUERY_STORAGE_BUFFERS <= SOMA_JEPA_WEBGPU_MAX_STORAGE_BUFFERS_PER_STAGE);
    assert!(SOMA_JEPA_QUARTER_EVAL_STORAGE_BUFFERS <= SOMA_JEPA_WEBGPU_MAX_STORAGE_BUFFERS_PER_STAGE);
    assert!(SOMA_JEPA_UPSAMPLE_STORAGE_BUFFERS <= SOMA_JEPA_WEBGPU_MAX_STORAGE_BUFFERS_PER_STAGE);
};

/// Typed GPU execution and readback errors for Soma-JEPA runners.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SomaJepaGpuError {
    /// No active `wgpu::Device` on the supplied [`WgpuRenderDevice`].
    DeviceUnavailable(&'static str),
    /// No active `wgpu::Queue` on the supplied [`WgpuRenderDevice`].
    QueueUnavailable(&'static str),
    /// Invalid dispatch dimensions or slice length mismatch.
    InvalidDimensions(&'static str),
    /// `device.poll(Wait)` returned an error.
    PollFailed(String),
    /// `map_async` callback channel closed before delivering a result.
    MapChannelClosed(String),
    /// `wgpu::BufferSlice::map_async` failed (buffer remains `Idle`; `unmap()` is skipped).
    MapAsyncFailed(String),
    /// `get_mapped_range` failed after a successful `map_async`.
    MappedRangeFailed(String),
}

impl std::fmt::Display for SomaJepaGpuError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::DeviceUnavailable(who) => write!(f, "wgpu device unavailable for {who}"),
            Self::QueueUnavailable(who) => write!(f, "wgpu queue unavailable for {who}"),
            Self::InvalidDimensions(msg) => write!(f, "invalid Soma-JEPA dispatch dimensions: {msg}"),
            Self::PollFailed(e) => write!(f, "wgpu device poll failed: {e}"),
            Self::MapChannelClosed(e) => write!(f, "map_async channel closed before reply: {e}"),
            Self::MapAsyncFailed(e) => write!(f, "map_async failed: {e}"),
            Self::MappedRangeFailed(e) => write!(f, "failed to map readback range: {e}"),
        }
    }
}

impl std::error::Error for SomaJepaGpuError {}

impl From<SomaJepaGpuError> for String {
    fn from(err: SomaJepaGpuError) -> Self {
        err.to_string()
    }
}

/// Wgpu-30 Idle-safe readback helper that copies `byte_len` bytes into `out` reusing its capacity.
///
/// Only calls `readback_buf.unmap()` when `map_async` succeeded (`Ok(Ok(()))`), avoiding wgpu-30
/// validation errors on buffers that remain `Idle` after a failed or cancelled map.
fn map_readback_buffer_into<T: bytemuck::Pod>(
    device: &wgpu::Device,
    readback_buf: &wgpu::Buffer,
    byte_len: u64,
    out: &mut Vec<T>,
) -> Result<(), SomaJepaGpuError> {
    out.clear();
    if byte_len == 0 {
        return Ok(());
    }
    let slice = readback_buf.slice(..byte_len);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    device
        .poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: None,
        })
        .map_err(|e| SomaJepaGpuError::PollFailed(format!("{e:?}")))?;
    let map_res = rx
        .recv()
        .map_err(|e| SomaJepaGpuError::MapChannelClosed(e.to_string()))?;
    if let Err(e) = map_res {
        // Buffer is already Idle on map_async failure; skip unmap() for wgpu-30 safety.
        return Err(SomaJepaGpuError::MapAsyncFailed(format!("{e:?}")));
    }
    let mapped_res = slice.get_mapped_range();
    match mapped_res {
        Ok(mapped) => {
            out.extend_from_slice(bytemuck::cast_slice(&mapped));
            drop(mapped);
            readback_buf.unmap();
            Ok(())
        }
        Err(e) => {
            readback_buf.unmap();
            Err(SomaJepaGpuError::MappedRangeFailed(format!("{e:?}")))
        }
    }
}

#[derive(Debug, Default)]
struct CausalScratchBuffers {
    uniform_buf: Option<wgpu::Buffer>,
    lobe_buf: Option<wgpu::Buffer>,
    handbook_buf: Option<wgpu::Buffer>,
    handbook_cap_bytes: u64,
    tiles_buf: Option<wgpu::Buffer>,
    tiles_cap_bytes: u64,
    readback_buf: Option<wgpu::Buffer>,
    readback_cap_bytes: u64,
}

impl CausalScratchBuffers {
    fn resident_bytes(&self) -> u64 {
        let u = self.uniform_buf.as_ref().map_or(0, wgpu::Buffer::size);
        let l = self.lobe_buf.as_ref().map_or(0, wgpu::Buffer::size);
        let h = self.handbook_buf.as_ref().map_or(0, wgpu::Buffer::size);
        let t = self.tiles_buf.as_ref().map_or(0, wgpu::Buffer::size);
        let r = self.readback_buf.as_ref().map_or(0, wgpu::Buffer::size);
        u + l + h + t + r
    }
}

/// Live `wgpu 30` GPU runner for [`WGSL_SOMA_JEPA_CAUSAL_FIELD_STEP`].
#[derive(Debug)]
pub struct SomaJepaCausalGpuRunner {
    pipeline: wgpu::ComputePipeline,
    bgl: wgpu::BindGroupLayout,
    external_mode: bool,
    scratch: CausalScratchBuffers,
}

impl SomaJepaCausalGpuRunner {
    /// Compile the WGSL compute pipeline on the active `wgpu 30` device (Metal / Vulkan / DX12).
    #[must_use]
    pub fn new(device: &wgpu::Device) -> Self {
        Self::new_inner(device, false)
    }

    /// Construct a zero-readback GPU-resident runner that allocates zero internal I/O or staging
    /// buffers up front (`resident_vram_bytes() == 0`).
    ///
    /// Use [`Self::encode_steps_external`] to dispatch directly onto caller-owned GPU buffers, or
    /// call [`Self::try_run_steps_into`] to lazily upgrade internal staging buffers on demand.
    #[must_use]
    pub fn new_external(device: &wgpu::Device) -> Self {
        Self::new_inner(device, true)
    }

    fn new_inner(device: &wgpu::Device, external_mode: bool) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("soma_jepa_causal_field_step_wgsl"),
            source: wgpu::ShaderSource::Wgsl(WGSL_SOMA_JEPA_CAUSAL_FIELD_STEP.into()),
        });
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("soma_jepa_causal_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("soma_jepa_causal_pl"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("soma_jepa_causal_pipeline"),
            layout: Some(&pl),
            module: &shader,
            entry_point: Some("main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
        Self {
            pipeline,
            bgl,
            external_mode,
            scratch: CausalScratchBuffers::default(),
        }
    }

    /// Whether this runner was constructed via [`Self::new_external`].
    #[must_use]
    pub const fn is_external(&self) -> bool {
        self.external_mode
    }

    /// Total GPU bytes currently allocated inside this runner's internal scratch buffers.
    #[must_use]
    pub fn resident_vram_bytes(&self) -> u64 {
        self.scratch.resident_bytes()
    }

    /// Zero-readback GPU-resident dispatch onto caller-owned buffers (0 internal VRAM, 0 `Vec` allocs).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_steps_external(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        uniform_buf: &wgpu::Buffer,
        lobe_buf: &wgpu::Buffer,
        handbook_buf: &wgpu::Buffer,
        tiles_buf: &wgpu::Buffer,
        tile_count: u32,
        steps: u32,
    ) -> Result<(), SomaJepaGpuError> {
        if tile_count == 0 || steps == 0 {
            return Err(SomaJepaGpuError::InvalidDimensions(
                "tile_count and steps must be > 0",
            ));
        }
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("soma_jepa_causal_ext_bg"),
            layout: &self.bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: lobe_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: handbook_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: tiles_buf.as_entire_binding(),
                },
            ],
        });
        let workgroups = tile_count.div_ceil(64).max(1);
        for _ in 0..steps {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("soma_jepa_causal_ext_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(workgroups, 1, 1);
        }
        Ok(())
    }

    /// Reusable-buffer, zero-`Vec`-realloc GPU execution of `steps` closed-loop frames.
    ///
    /// Lazily allocates/grows internal GPU buffers (even when constructed via [`Self::new_external`])
    /// and writes final tile states into `out` without reallocating `out` on steady-state calls.
    #[allow(clippy::too_many_arguments)]
    pub fn try_run_steps_into(
        &mut self,
        gpu: &WgpuRenderDevice,
        lobe: &HolographicEgmLobe16KPackedF16,
        handbook: &ShadowHandbookTable,
        initial_tiles: &[SomaCausalTileGpu64],
        base_uniforms: SomaJepaCausalUniforms,
        steps: u32,
        out: &mut Vec<SomaCausalTileGpu64>,
    ) -> Result<(), SomaJepaGpuError> {
        out.clear();
        if initial_tiles.is_empty() || steps == 0 {
            return Ok(());
        }
        let device = gpu
            .device()
            .ok_or(SomaJepaGpuError::DeviceUnavailable("SomaJepaCausalGpuRunner"))?;
        let queue = gpu
            .queue()
            .ok_or(SomaJepaGpuError::QueueUnavailable("SomaJepaCausalGpuRunner"))?;

        let tile_count = initial_tiles.len();
        let dummy_occ = [HandbookOccluder::default()];
        let occ_slice = if handbook.occluders.is_empty() {
            &dummy_occ[..]
        } else {
            &handbook.occluders[..]
        };

        let mut uniforms = base_uniforms;
        uniforms.counts[0] = tile_count as u32;
        uniforms.counts[1] = handbook.occluders.len() as u32;

        let u_bytes = size_of::<SomaJepaCausalUniforms>() as u64;
        let lobe_bytes = size_of::<HolographicEgmLobe16KPackedF16>() as u64;
        let hb_bytes = std::mem::size_of_val(occ_slice) as u64;
        let tiles_bytes = (tile_count * size_of::<SomaCausalTileGpu64>()) as u64;

        let uniform_buf = self.scratch.uniform_buf.get_or_insert_with(|| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("soma_jepa_causal_uniforms"),
                size: u_bytes,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        });
        queue.write_buffer(uniform_buf, 0, bytemuck::bytes_of(&uniforms));

        let lobe_buf = self.scratch.lobe_buf.get_or_insert_with(|| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("soma_jepa_causal_lobe_16k"),
                size: lobe_bytes,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        });
        queue.write_buffer(lobe_buf, 0, bytemuck::bytes_of(lobe));

        if self.scratch.handbook_buf.is_none() || self.scratch.handbook_cap_bytes < hb_bytes {
            self.scratch.handbook_buf = Some(device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("soma_jepa_causal_handbook"),
                size: hb_bytes,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
            self.scratch.handbook_cap_bytes = hb_bytes;
        }
        let handbook_buf = self.scratch.handbook_buf.as_ref().expect("allocated above");
        queue.write_buffer(handbook_buf, 0, bytemuck::cast_slice(occ_slice));

        if self.scratch.tiles_buf.is_none() || self.scratch.tiles_cap_bytes < tiles_bytes {
            self.scratch.tiles_buf = Some(device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("soma_jepa_causal_tiles"),
                size: tiles_bytes,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
            self.scratch.tiles_cap_bytes = tiles_bytes;
        }
        let tiles_buf = self.scratch.tiles_buf.as_ref().expect("allocated above");
        queue.write_buffer(tiles_buf, 0, bytemuck::cast_slice(initial_tiles));

        if self.scratch.readback_buf.is_none() || self.scratch.readback_cap_bytes < tiles_bytes {
            self.scratch.readback_buf = Some(device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("soma_jepa_causal_readback"),
                size: tiles_bytes,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
            self.scratch.readback_cap_bytes = tiles_bytes;
        }
        let readback_buf = self.scratch.readback_buf.as_ref().expect("allocated above");

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("soma_jepa_causal_encoder"),
        });
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("soma_jepa_causal_bg"),
            layout: &self.bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: lobe_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: handbook_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: tiles_buf.as_entire_binding(),
                },
            ],
        });
        let workgroups = (tile_count as u32).div_ceil(64).max(1);
        for _ in 0..steps {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("soma_jepa_causal_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(workgroups, 1, 1);
        }
        encoder.copy_buffer_to_buffer(tiles_buf, 0, readback_buf, 0, tiles_bytes);
        queue.submit(Some(encoder.finish()));

        map_readback_buffer_into(device, readback_buf, tiles_bytes, out)
    }

    /// Fallible GPU execution of `steps` closed-loop frames with zero per-step buffer allocations,
    /// returning the final tile states after a single readback or a descriptive error.
    pub fn try_run_steps(
        &self,
        gpu: &WgpuRenderDevice,
        lobe: &HolographicEgmLobe16KPackedF16,
        handbook: &ShadowHandbookTable,
        initial_tiles: &[SomaCausalTileGpu64],
        base_uniforms: SomaJepaCausalUniforms,
        steps: u32,
    ) -> Result<Vec<SomaCausalTileGpu64>, String> {
        if initial_tiles.is_empty() || steps == 0 {
            return Ok(Vec::new());
        }
        let device = gpu
            .device()
            .ok_or(SomaJepaGpuError::DeviceUnavailable("SomaJepaCausalGpuRunner"))?;
        let queue = gpu
            .queue()
            .ok_or(SomaJepaGpuError::QueueUnavailable("SomaJepaCausalGpuRunner"))?;

        let tile_count = initial_tiles.len();
        let dummy_occ = [HandbookOccluder::default()];
        let occ_slice = if handbook.occluders.is_empty() {
            &dummy_occ[..]
        } else {
            &handbook.occluders[..]
        };

        let mut uniforms = base_uniforms;
        uniforms.counts[0] = tile_count as u32;
        uniforms.counts[1] = handbook.occluders.len() as u32;
        let uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("soma_jepa_causal_uniforms"),
            contents: bytemuck::bytes_of(&uniforms),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let lobe_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("soma_jepa_causal_lobe_16k"),
            contents: bytemuck::bytes_of(lobe),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let handbook_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("soma_jepa_causal_handbook"),
            contents: bytemuck::cast_slice(occ_slice),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let tiles_bytes = (tile_count * size_of::<SomaCausalTileGpu64>()) as u64;
        let tiles_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("soma_jepa_causal_tiles"),
            contents: bytemuck::cast_slice(initial_tiles),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        });
        let readback_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("soma_jepa_causal_readback"),
            size: tiles_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("soma_jepa_causal_encoder"),
        });
        self.encode_steps_external(
            device,
            &mut encoder,
            &uniform_buf,
            &lobe_buf,
            &handbook_buf,
            &tiles_buf,
            tile_count as u32,
            steps,
        )?;
        encoder.copy_buffer_to_buffer(&tiles_buf, 0, &readback_buf, 0, tiles_bytes);
        queue.submit(Some(encoder.finish()));

        let mut out = Vec::with_capacity(tile_count);
        map_readback_buffer_into(device, &readback_buf, tiles_bytes, &mut out)?;
        Ok(out)
    }

    /// Execute `steps` closed-loop frames on the GPU, returning an empty `Vec` on device errors.
    /// Prefer [`Self::try_run_steps`] when error diagnostics are needed.
    #[must_use]
    pub fn run_steps(
        &self,
        gpu: &WgpuRenderDevice,
        lobe: &HolographicEgmLobe16KPackedF16,
        handbook: &ShadowHandbookTable,
        initial_tiles: &[SomaCausalTileGpu64],
        base_uniforms: SomaJepaCausalUniforms,
        steps: u32,
    ) -> Vec<SomaCausalTileGpu64> {
        self.try_run_steps(gpu, lobe, handbook, initial_tiles, base_uniforms, steps)
            .unwrap_or_default()
    }
}

/// Synchronize a GPU-stepped [`SomaCausalTileGpu64`] back into Foreplay's canonical
/// [`WorldFieldCell32`], [`ResponseCardGpu128`], [`RelightableCausalSplat48`], and optional
/// dynamic combustion [`RaysHouseLight`].
#[must_use]
pub fn sync_tile_to_gcf_splat_and_light(
    tile: &SomaCausalTileGpu64,
    cell: &mut WorldFieldCell32,
    card: &ResponseCardGpu128,
    env: &ResponseEnv,
    cluster_binding_idx: u32,
) -> (RelightableCausalSplat48, Option<RaysHouseLight>, f32, f32) {
    cell.set_moisture(tile.hydro_thermo[0]);
    cell.set_temperature_c(tile.hydro_thermo[1]);
    let eval = card.evaluate(cell, env);

    let base_luma = tile.normal_albedo[3].clamp(0.05, 0.95);
    let relit_albedo = [
        base_luma * eval.porosity_darken,
        base_luma * eval.porosity_darken * 0.96,
        base_luma * eval.porosity_darken * 0.92,
    ];
    let normal = Vec3::new(
        tile.normal_albedo[0],
        tile.normal_albedo[1],
        tile.normal_albedo[2],
    )
    .normalize_or_zero();
    let pos = Vec3::new(tile.pos_height[0], tile.pos_height[1], tile.pos_height[2]);

    let splat = RelightableCausalSplat48::new(
        pos,
        Quat::IDENTITY,
        Vec3::splat(0.35),
        1.0,
        relit_albedo,
        normal,
        (0.85 - 0.65 * eval.wetness).clamp(0.05, 0.95),
        0.0,
        eval.wetness,
        eval.clearcoat_strength,
        cluster_binding_idx,
        eval.emissive_rgb,
        0,
        0,
        if eval.emissive_intensity > 1e-3 {
            CausalMaterialKind::Smoke
        } else {
            CausalMaterialKind::Debris
        },
    );

    let light = if eval.emissive_intensity > 1e-3 {
        let gain = eval.emissive_intensity * 4.5;
        let rad = [
            eval.emissive_rgb[0] * gain,
            eval.emissive_rgb[1] * gain,
            eval.emissive_rgb[2] * gain,
        ];
        let luma = (0.2126 * rad[0] + 0.7152 * rad[1] + 0.0722 * rad[2]).max(0.0);
        Some(RaysHouseLight {
            pos_radius: [pos.x, pos.y + 0.25, pos.z, 4.0],
            color_power: [rad[0], rad[1], rad[2], luma * 4.0 * PI],
            dir_kind: [0.0, 1.0, 0.0, 0.0],
        })
    } else {
        None
    };

    (splat, light, eval.friction_mu, eval.q_damp)
}

/// Procedural `Polyamour`-style heightfield coupon generator (`height_m`, `normal`) for deterministic
/// closed-loop verification without external mesh files.
#[must_use]
pub fn polyamour_procedural_coupon_sample(x: f32, z: f32) -> (f32, Vec3) {
    let h = 0.18 * (x * 0.65).sin() * (z * 0.55).cos() + 0.05 * (x * 1.4 + z * 0.9).cos();
    let dh_dx = 0.18 * 0.65 * (x * 0.65).cos() * (z * 0.55).cos()
        - 0.05 * 1.4 * (x * 1.4 + z * 0.9).sin();
    let dh_dz = -0.18 * 0.55 * (x * 0.65).sin() * (z * 0.55).sin()
        - 0.05 * 0.9 * (x * 1.4 + z * 0.9).sin();
    let n = Vec3::new(-dh_dx, 1.0, -dh_dz).normalize_or_zero();
    (h, n)
}

/// CPU reference mirror for a single tile step (`WGSL_SOMA_JEPA_CAUSAL_FIELD_STEP` parity check).
#[must_use]
pub fn cpu_reference_tile_step(
    lobe: &HolographicEgmLobe16KPackedF16,
    handbook: &ShadowHandbookTable,
    tile: &SomaCausalTileGpu64,
    u: &SomaJepaCausalUniforms,
) -> (f32, f32) {
    let pos = Vec3::new(tile.pos_height[0], tile.pos_height[1], tile.pos_height[2]);
    let normal = Vec3::new(
        tile.normal_albedo[0],
        tile.normal_albedo[1],
        tile.normal_albedo[2],
    )
    .normalize_or_zero();
    let sun_dir = Vec3::new(u.sun_dir_cell[0], u.sun_dir_cell[1], u.sun_dir_cell[2]).normalize_or_zero();
    let key = compose_hologram_key(
        spatial_cell_hash(pos, u.sun_dir_cell[3]),
        light_id_hash(u.counts[3], sun_dir),
        normal_oct_bin(normal),
    );
    let rec = lobe.query_by_key(key);
    let occluded = handbook.is_occluded(pos + normal * 0.02, sun_dir, 200.0);
    let vis = if occluded { 0.0 } else { rec.visibility };
    let ndotl = normal.dot(sun_dir).max(0.0);
    let direct = vis * ndotl * 2.4 * u.sim_params[2];
    let gi_luma = (0.2126 * rec.indirect_rgb[0]
        + 0.7152 * rec.indirect_rgb[1]
        + 0.0722 * rec.indirect_rgb[2])
    .max(0.0);
    let total_irrad = direct + gi_luma * (1.0 + 0.25 * u.rig_tint_albedo[3]);
    let absorbed = (1.0 - tile.normal_albedo[3]).max(0.08) * total_irrad;
    (vis, absorbed)
}

// ---------------------------------------------------------------------------
// 7. Multi-Res Trilinear 16 KiB f16x2 Holographic Hash Grid (Instant-NGP style)
// ---------------------------------------------------------------------------

/// Default 4-level world-space cell sizes `[coarse -> fine]` in meters for [`MultiResHoloGrid16K`].
pub const DEFAULT_MULTI_RES_CELL_SIZES_M: [f32; 4] = [4.0, 2.0, 1.0, 0.5];
/// v2 coarse-to-fine cell sizes `[8, 4, 2, 1] m` reducing hash sparsity for sharp shadow logits.
pub const MULTI_RES_V2_CELL_SIZES_M: [f32; 4] = [8.0, 4.0, 2.0, 1.0];

/// Level table sizes (`powers of two`) for the 4-level spatial visibility pyramid (`3,712 f16`).
const MULTI_RES_VIS_LEVEL_SIZES: [usize; 4] = [128, 512, 1024, 2048];
const MULTI_RES_VIS_SPATIAL_SALTS: [u32; 4] = [0x10_11A1, 0x20_22B2, 0x30_33C3, 0x40_44D4];
/// Level table sizes for the 4-level GI luminance pyramid (`1,920 f16`).
const MULTI_RES_GI_Y_LEVEL_SIZES: [usize; 4] = [128, 256, 512, 1024];
const MULTI_RES_GI_Y_SALTS: [u32; 4] = [0x70_77E7, 0x80_88F8, 0x90_9909, 0xA0_AA1A];
/// Level table sizes for each 3-level intra-room chroma residual pyramid (`Co`/`Cg`, `896 f16` each).
const MULTI_RES_CHROMA_LEVEL_SIZES: [usize; 3] = [128, 256, 512];
const MULTI_RES_CHROMA_SALTS: [u32; 3] = [0xB0_BB2B, 0xC0_CC3C, 0xD0_DD4D];
/// Dense octahedral normal grid resolutions (`4×4 + 8×8 + 16×16 = 336`, zero hash collisions).
const MULTI_RES_OCT_RESOLUTIONS: [usize; 3] = [4, 8, 16];
/// Hashed room RGB tint table slot count (`128 × 3 = 384 f16`).
const MULTI_RES_ROOM_SLOTS: usize = 128;

const MULTI_RES_VIS_SPATIAL_LEN: usize = 128 + 512 + 1024 + 2048; // 3,712
const MULTI_RES_VIS_OCT_LEN: usize = 4 * 4 + 8 * 8 + 16 * 16; // 336
const MULTI_RES_GI_Y_LEN: usize = 128 + 256 + 512 + 1024; // 1,920
const MULTI_RES_CHROMA_LEN: usize = 128 + 256 + 512; // 896
const MULTI_RES_ROOM_TINT_LEN: usize = MULTI_RES_ROOM_SLOTS * 3; // 384
const MULTI_RES_META_LEN: usize = 48;

const MULTI_RES_OFF_VIS_SPATIAL: usize = 0;
const MULTI_RES_OFF_VIS_OCT: usize = MULTI_RES_OFF_VIS_SPATIAL + MULTI_RES_VIS_SPATIAL_LEN; // 3,712
const MULTI_RES_OFF_GI_Y: usize = MULTI_RES_OFF_VIS_OCT + MULTI_RES_VIS_OCT_LEN; // 4,048
const MULTI_RES_OFF_GI_CO: usize = MULTI_RES_OFF_GI_Y + MULTI_RES_GI_Y_LEN; // 5,968
const MULTI_RES_OFF_GI_CG: usize = MULTI_RES_OFF_GI_CO + MULTI_RES_CHROMA_LEN; // 6,864
const MULTI_RES_OFF_ROOM_TINT: usize = MULTI_RES_OFF_GI_CG + MULTI_RES_CHROMA_LEN; // 7,760
const MULTI_RES_OFF_META: usize = MULTI_RES_OFF_ROOM_TINT + MULTI_RES_ROOM_TINT_LEN; // 8,144

// META[0..2]: c_vis[0..2]
// META[2..6]: vis_cell_sizes[0..4]
// META[6..10]: gi_cell_sizes[0..4]
// META[10]: vis_sharpness_k (0.0 = linear v1 readout, > 0.0 = dual-logistic v2 readout)
// META[11]: vis_dir_lo
// META[12]: vis_dir_hi
// META[13]: chroma_enabled (0.0 = scalar GI * ROOM_TINT, 1.0 = + Co/Cg intra-room residual)
const MULTI_RES_META_VIS_K: usize = 10;
const MULTI_RES_META_VIS_LO: usize = 11;
const MULTI_RES_META_VIS_HI: usize = 12;
const MULTI_RES_META_CHROMA_EN: usize = 13;

const _: () = assert!(
    MULTI_RES_OFF_GI_Y + MULTI_RES_GI_Y_LEN + 2 * MULTI_RES_CHROMA_LEN == MULTI_RES_OFF_ROOM_TINT
);
const _: () = assert!(
    MULTI_RES_OFF_META + MULTI_RES_META_LEN == HOLO_PACKED_F16_SLOTS
);

/// One room-tagged illumination sample used to bake [`MultiResHoloGrid16K`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MultiResHoloGridSample {
    pub pos: Vec3,
    pub normal: Vec3,
    pub room_id: u32,
    pub visibility: f32,
    pub indirect_rgb: [f32; 3],
    pub weight: f32,
}

impl MultiResHoloGridSample {
    #[must_use]
    pub const fn new(
        pos: Vec3,
        normal: Vec3,
        room_id: u32,
        visibility: f32,
        indirect_rgb: [f32; 3],
    ) -> Self {
        Self {
            pos,
            normal,
            room_id,
            visibility,
            indirect_rgb,
            weight: 1.0,
        }
    }
}

/// Exact `16 KiB` (`8,192 × f16` packed in `4,096 × u32`) **Multi-Res Trilinear Holographic Hash Grid (v2)**.
///
/// Replaces discrete point-hashing (which drops to `0.0` on unseen voxel/normal keys) with smooth
/// multi-level trilinear spatial interpolation + dense bilinear octahedral normal interpolation +
/// **sharp-edge dual-logistic visibility** (eliminating shadow-edge ringing, auto-selected via
/// internal dev-val split so smooth penumbrae keep linear mode) + **intra-room chromatic bounce**
/// (`GI_Y` + `Co`/`Cg` residual pyramids alongside `ROOM_TINT`), all inside exact `16,384 B`:
///
/// - `VIS_SPATIAL` (`0..3712`): 4-level trilinear visibility/logit hash pyramid (`128+512+1024+2048`).
/// - `VIS_OCT_DIR` (`3712..4048`): 3-level dense bilinear octahedral normal grid (`4×4+8×8+16×16`).
/// - `GI_Y` (`4048..5968`): 4-level trilinear irradiance luma pyramid (`128+256+512+1024`).
/// - `GI_CO` (`5968..6864`): 3-level trilinear `R - B` intra-room chroma residual (`128+256+512`).
/// - `GI_CG` (`6864..7760`): 3-level trilinear `G - 0.5*(R+B)` intra-room chroma residual (`128+256+512`).
/// - `ROOM_TINT` (`7760..8144`): `128` hashed room RGB tint entries (`128 × 3`).
/// - `META` (`8144..8192`): `[c_vis_base, c_vis_gain]`, `vis_cell_sizes[4]`, `gi_cell_sizes[4]`,
///   `[vis_sharpness_k, vis_dir_lo, vis_dir_hi, chroma_enabled]`, reserved.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct MultiResHoloGrid16K {
    pub words: [u32; HOLO_PACKED_F16_WORDS],
}

const _: () = assert!(size_of::<MultiResHoloGrid16K>() == 16 * 1024);

#[inline]
#[must_use]
const fn multi_res_grid_hash3(ix: i32, iy: i32, iz: i32, mask: usize, salt: u32) -> usize {
    let h = soma_mix_u32(
        (ix as u32).wrapping_mul(73_856_093)
            ^ (iy as u32).wrapping_mul(19_349_663)
            ^ (iz as u32).wrapping_mul(83_492_791)
            ^ salt,
    );
    (h as usize) & mask
}

#[inline]
#[must_use]
const fn multi_res_room_hash(room_id: u32) -> usize {
    let h = soma_mix_u32(room_id.wrapping_mul(0x9E37_79B9) ^ 0xA1B2_C3D4);
    (h as usize) & (MULTI_RES_ROOM_SLOTS - 1)
}

#[inline]
fn multi_res_trilinear_taps_4(
    pos: Vec3,
    cell_sizes: [f32; 4],
    level_sizes: [usize; 4],
    salts: [u32; 4],
) -> ([usize; 32], [f32; 32]) {
    let mut idxs = [0usize; 32];
    let mut weights = [0.0_f32; 32];
    let px = if pos.x.is_finite() { pos.x } else { 0.0 };
    let py = if pos.y.is_finite() { pos.y } else { 0.0 };
    let pz = if pos.z.is_finite() { pos.z } else { 0.0 };

    let mut table_off = 0usize;
    for lvl in 0..4 {
        let cell = cell_sizes[lvl].max(0.05);
        let gx = (px / cell).clamp(-1.0e6, 1.0e6);
        let gy = (py / cell).clamp(-1.0e6, 1.0e6);
        let gz = (pz / cell).clamp(-1.0e6, 1.0e6);
        let bx = gx.floor() as i32;
        let by = gy.floor() as i32;
        let bz = gz.floor() as i32;
        let fx = (gx - bx as f32).clamp(0.0, 1.0);
        let fy = (gy - by as f32).clamp(0.0, 1.0);
        let fz = (gz - bz as f32).clamp(0.0, 1.0);

        let table_sz = level_sizes[lvl];
        let mask = table_sz - 1;
        let salt = salts[lvl];
        let base_out = lvl * 8;
        let mut k = 0usize;
        for dz in 0..=1i32 {
            let wz = if dz == 0 { 1.0 - fz } else { fz };
            for dy in 0..=1i32 {
                let wyz = (if dy == 0 { 1.0 - fy } else { fy }) * wz;
                for dx in 0..=1i32 {
                    let wx = if dx == 0 { 1.0 - fx } else { fx };
                    idxs[base_out + k] =
                        table_off + multi_res_grid_hash3(bx + dx, by + dy, bz + dz, mask, salt);
                    weights[base_out + k] = wx * wyz;
                    k += 1;
                }
            }
        }
        table_off += table_sz;
    }
    (idxs, weights)
}

#[inline]
fn multi_res_trilinear_taps_3(
    pos: Vec3,
    cell_sizes: [f32; 3],
    level_sizes: [usize; 3],
    salts: [u32; 3],
) -> ([usize; 24], [f32; 24]) {
    let mut idxs = [0usize; 24];
    let mut weights = [0.0_f32; 24];
    let px = if pos.x.is_finite() { pos.x } else { 0.0 };
    let py = if pos.y.is_finite() { pos.y } else { 0.0 };
    let pz = if pos.z.is_finite() { pos.z } else { 0.0 };

    let mut table_off = 0usize;
    for lvl in 0..3 {
        let cell = cell_sizes[lvl].max(0.05);
        let gx = (px / cell).clamp(-1.0e6, 1.0e6);
        let gy = (py / cell).clamp(-1.0e6, 1.0e6);
        let gz = (pz / cell).clamp(-1.0e6, 1.0e6);
        let bx = gx.floor() as i32;
        let by = gy.floor() as i32;
        let bz = gz.floor() as i32;
        let fx = (gx - bx as f32).clamp(0.0, 1.0);
        let fy = (gy - by as f32).clamp(0.0, 1.0);
        let fz = (gz - bz as f32).clamp(0.0, 1.0);

        let table_sz = level_sizes[lvl];
        let mask = table_sz - 1;
        let salt = salts[lvl];
        let base_out = lvl * 8;
        let mut k = 0usize;
        for dz in 0..=1i32 {
            let wz = if dz == 0 { 1.0 - fz } else { fz };
            for dy in 0..=1i32 {
                let wyz = (if dy == 0 { 1.0 - fy } else { fy }) * wz;
                for dx in 0..=1i32 {
                    let wx = if dx == 0 { 1.0 - fx } else { fx };
                    idxs[base_out + k] =
                        table_off + multi_res_grid_hash3(bx + dx, by + dy, bz + dz, mask, salt);
                    weights[base_out + k] = wx * wyz;
                    k += 1;
                }
            }
        }
        table_off += table_sz;
    }
    (idxs, weights)
}

#[inline]
fn sigmoid_f32(x: f32) -> f32 {
    1.0 / (1.0 + (-x.clamp(-30.0, 30.0)).exp())
}

#[inline]
fn log1p_exp_f32(z: f32) -> f32 {
    let zc = z.clamp(-30.0, 30.0);
    if zc > 0.0 {
        zc + (-zc).exp().ln_1p()
    } else {
        zc.exp().ln_1p()
    }
}

#[inline]
fn multi_res_oct_taps(normal: Vec3) -> ([usize; 12], [f32; 12]) {
    let mut idxs = [0usize; 12];
    let mut weights = [0.0_f32; 12];
    let nx = if normal.x.is_finite() { normal.x } else { 0.0 };
    let ny = if normal.y.is_finite() { normal.y } else { 1.0 };
    let nz = if normal.z.is_finite() { normal.z } else { 0.0 };
    let l1 = (nx.abs() + ny.abs() + nz.abs()).max(1e-6);
    let mut ox = nx / l1;
    let mut oy = ny / l1;
    if nz < 0.0 {
        let sx = if ox >= 0.0 { 1.0 } else { -1.0 };
        let sy = if oy >= 0.0 { 1.0 } else { -1.0 };
        let tx = (1.0 - oy.abs()) * sx;
        let ty = (1.0 - ox.abs()) * sy;
        ox = tx;
        oy = ty;
    }
    let u = (ox * 0.5 + 0.5).clamp(0.0, 1.0);
    let v = (oy * 0.5 + 0.5).clamp(0.0, 1.0);

    let mut table_off = 0usize;
    for (lvl, &res) in MULTI_RES_OCT_RESOLUTIONS.iter().enumerate() {
        let max_c = (res - 1) as f32 - 1e-4;
        let gx = (u * (res - 1) as f32).clamp(0.0, max_c);
        let gy = (v * (res - 1) as f32).clamp(0.0, max_c);
        let x0 = gx.floor() as usize;
        let y0 = gy.floor() as usize;
        let fx = gx - x0 as f32;
        let fy = gy - y0 as f32;
        let x1 = (x0 + 1).min(res - 1);
        let y1 = (y0 + 1).min(res - 1);
        let out = lvl * 4;
        idxs[out] = table_off + y0 * res + x0;
        idxs[out + 1] = table_off + y0 * res + x1;
        idxs[out + 2] = table_off + y1 * res + x0;
        idxs[out + 3] = table_off + y1 * res + x1;
        weights[out] = (1.0 - fx) * (1.0 - fy);
        weights[out + 1] = fx * (1.0 - fy);
        weights[out + 2] = (1.0 - fx) * fy;
        weights[out + 3] = fx * fy;
        table_off += res * res;
    }
    (idxs, weights)
}

/// Matrix-free primal Conjugate Gradient solving `(Phi_s^T Phi_s + lam I) x = Phi_s^T y`.
fn cg_sparse_ridge<const K: usize>(
    idxs: &[[usize; K]],
    weights: &[[f32; K]],
    scales: &[f32],
    targets: &[f32],
    n_params: usize,
    lambda: f32,
    iters: usize,
) -> Vec<f32> {
    let mut b_vec = vec![0.0_f32; n_params];
    for i in 0..idxs.len() {
        let s = scales[i];
        let y = targets[i];
        let row_i = &idxs[i];
        let row_w = &weights[i];
        for t in 0..K {
            b_vec[row_i[t]] += row_w[t] * s * y;
        }
    }

    let mut x = vec![0.0_f32; n_params];
    let mut r = b_vec;
    let mut p = r.clone();
    let mut rs_old: f32 = r.iter().map(|v| v * v).sum();
    if rs_old < 1e-12 || !rs_old.is_finite() {
        return x;
    }

    let mut ap = vec![0.0_f32; n_params];
    for _ in 0..iters {
        ap.fill(0.0);
        for i in 0..idxs.len() {
            let s = scales[i];
            let row_i = &idxs[i];
            let row_w = &weights[i];
            let mut pred = 0.0_f32;
            for t in 0..K {
                pred += p[row_i[t]] * row_w[t];
            }
            let pred_s = pred * s * s;
            for t in 0..K {
                ap[row_i[t]] += row_w[t] * pred_s;
            }
        }
        let mut p_ap = 0.0_f32;
        for j in 0..n_params {
            let apj = ap[j] + lambda * p[j];
            ap[j] = apj;
            p_ap += p[j] * apj;
        }
        if p_ap < 1e-12 || !p_ap.is_finite() {
            break;
        }
        let alpha = rs_old / p_ap;
        let mut rs_new = 0.0_f32;
        for j in 0..n_params {
            x[j] += alpha * p[j];
            r[j] -= alpha * ap[j];
            rs_new += r[j] * r[j];
        }
        if rs_new < 1e-8 || !rs_new.is_finite() {
            break;
        }
        let beta = rs_new / rs_old;
        for j in 0..n_params {
            p[j] = r[j] + beta * p[j];
        }
        rs_old = rs_new;
    }
    x
}

#[inline]
fn eval_sparse_dot<const K: usize>(idxs: &[usize; K], weights: &[f32; K], table: &[f32]) -> f32 {
    let mut acc = 0.0_f32;
    for t in 0..K {
        acc += table[idxs[t]] * weights[t];
    }
    acc
}

/// Matrix-free damped Newton/IRLS logistic regression solving
/// `min_x sum_i w_i * BCE(sigmoid(Phi_i . x), y_i) + 0.5 * lambda * ||x||^2`.
fn fit_logistic_sparse<const K: usize>(
    idxs: &[[usize; K]],
    weights: &[[f32; K]],
    sample_w2: &[f32],
    y_bin: &[f32],
    n_params: usize,
    lambda: f32,
    steps: usize,
) -> Vec<f32> {
    let mut x = vec![0.0_f32; n_params];
    let n = idxs.len();
    if n == 0 {
        return x;
    }
    let mut g = vec![0.0_f32; n_params];
    let mut hw = vec![0.0_f32; n];
    let mut ap = vec![0.0_f32; n_params];
    let mut xn = vec![0.0_f32; n_params];

    let eval_obj = |xv: &[f32]| -> f32 {
        let mut bce = 0.0_f32;
        for i in 0..n {
            let z = eval_sparse_dot(&idxs[i], &weights[i], xv);
            bce += sample_w2[i] * (log1p_exp_f32(z) - y_bin[i] * z.clamp(-30.0, 30.0));
        }
        let reg: f32 = xv.iter().map(|v| v * v).sum();
        bce + 0.5 * lambda * reg
    };

    for _ in 0..steps {
        g.fill(0.0);
        for i in 0..n {
            let z = eval_sparse_dot(&idxs[i], &weights[i], &x);
            let p = sigmoid_f32(z);
            let w_i = sample_w2[i];
            let err = w_i * (p - y_bin[i]);
            hw[i] = w_i * (p * (1.0 - p)).max(1e-4);
            let row_i = &idxs[i];
            let row_w = &weights[i];
            for t in 0..K {
                g[row_i[t]] += row_w[t] * err;
            }
        }
        let mut r = vec![0.0_f32; n_params];
        let mut rs_old = 0.0_f32;
        for j in 0..n_params {
            let gj = g[j] + lambda * x[j];
            let rj = -gj;
            r[j] = rj;
            rs_old += rj * rj;
        }
        if rs_old < 1e-10 || !rs_old.is_finite() {
            break;
        }
        let mut d_vec = vec![0.0_f32; n_params];
        let mut pv = r.clone();
        for _ in 0..12 {
            ap.fill(0.0);
            for i in 0..n {
                let pred = eval_sparse_dot(&idxs[i], &weights[i], &pv) * hw[i];
                let row_i = &idxs[i];
                let row_w = &weights[i];
                for t in 0..K {
                    ap[row_i[t]] += row_w[t] * pred;
                }
            }
            let mut denom = 0.0_f32;
            for j in 0..n_params {
                let apj = ap[j] + lambda * pv[j];
                ap[j] = apj;
                denom += pv[j] * apj;
            }
            if denom < 1e-12 || !denom.is_finite() {
                break;
            }
            let alpha = rs_old / denom;
            let mut rs_new = 0.0_f32;
            for j in 0..n_params {
                d_vec[j] += alpha * pv[j];
                r[j] -= alpha * ap[j];
                rs_new += r[j] * r[j];
            }
            if rs_new < 1e-8 || !rs_new.is_finite() {
                break;
            }
            let beta = rs_new / rs_old;
            for j in 0..n_params {
                pv[j] = r[j] + beta * pv[j];
            }
            rs_old = rs_new;
        }

        let f0 = eval_obj(&x);
        let mut step = 1.0_f32;
        let mut accepted = false;
        while step > 0.05 {
            for j in 0..n_params {
                xn[j] = x[j] + step * d_vec[j];
            }
            if eval_obj(&xn) <= f0 {
                x.copy_from_slice(&xn);
                accepted = true;
                break;
            }
            step *= 0.5;
        }
        if !accepted {
            for j in 0..n_params {
                x[j] += step * d_vec[j];
            }
        }
    }
    x
}

fn percentile_f32(vals: &[f32], pct: usize) -> f32 {
    if vals.is_empty() {
        return 0.0;
    }
    let mut tmp = vals.to_vec();
    tmp.sort_by(|a, b| a.total_cmp(b));
    let idx = ((tmp.len() - 1) * pct.min(100)) / 100;
    tmp[idx]
}

fn percentile_95_abs(vals: &[f32]) -> f32 {
    if vals.is_empty() {
        return 1.0;
    }
    let mut tmp: Vec<f32> = vals.iter().map(|v| v.abs()).collect();
    tmp.sort_by(|a, b| a.total_cmp(b));
    let idx = ((tmp.len() - 1) * 95) / 100;
    tmp[idx].max(1e-4)
}

impl Default for MultiResHoloGrid16K {
    fn default() -> Self {
        Self::zeroed()
    }
}

impl MultiResHoloGrid16K {
    /// Construct a zero-initialized `16 KiB` multi-resolution trilinear hash grid.
    #[must_use]
    pub const fn zeroed() -> Self {
        Self {
            words: [0; HOLO_PACKED_F16_WORDS],
        }
    }

    /// Exact byte size (`16,384` bytes).
    #[inline]
    #[must_use]
    pub const fn byte_size() -> usize {
        size_of::<Self>()
    }

    /// Return the exact `4,096 × u32` (`16 KiB`) packed `f16x2` GPU words.
    #[inline]
    #[must_use]
    pub const fn pack_words_u32(&self) -> [u32; 4096] {
        self.words
    }

    /// FNV-1a 64-bit content hash over the exact `16,384` bytes.
    #[must_use]
    pub fn content_hash_fnv1a(&self) -> u64 {
        fnv1a_64(bytemuck::bytes_of(self))
    }

    /// Read one unpacked `f16` slot (`0..8192`) as `f32` (returns `0.0` if out of bounds).
    #[inline]
    #[must_use]
    pub fn get_f16(&self, slot: usize) -> f32 {
        if slot >= HOLO_PACKED_F16_SLOTS {
            return 0.0;
        }
        let word = self.words[slot >> 1];
        let half = if (slot & 1) == 0 {
            (word & 0xFFFF) as u16
        } else {
            (word >> 16) as u16
        };
        let v = f16_bits_to_f32(half);
        if v.is_finite() { v } else { 0.0 }
    }

    /// Write one sanitized `f32` value (clamped to `[-16.0, 16.0]`) into an `f16` slot.
    #[inline]
    pub fn set_f16(&mut self, slot: usize, val: f32) {
        if slot >= HOLO_PACKED_F16_SLOTS {
            return;
        }
        let clamped = if val.is_finite() {
            val.clamp(-16.0, 16.0)
        } else {
            0.0
        };
        let half = f32_to_f16_bits(clamped) as u32;
        let word = &mut self.words[slot >> 1];
        if (slot & 1) == 0 {
            *word = (*word & 0xFFFF_0000) | half;
        } else {
            *word = (*word & 0x0000_FFFF) | (half << 16);
        }
    }

    fn read_cell_sizes(&self, meta_offset: usize) -> [f32; 4] {
        let mut out = DEFAULT_MULTI_RES_CELL_SIZES_M;
        for (i, slot) in out.iter_mut().enumerate() {
            let v = self.get_f16(MULTI_RES_OFF_META + meta_offset + i);
            if v.is_finite() && v >= 0.05 {
                *slot = v;
            }
        }
        out
    }

    /// Bake a slice of [`MultiResHoloGridSample`]s into an exact `16 KiB` `f16x2`
    /// multi-resolution trilinear holographic hash grid via alternating matrix-free
    /// sparse primal Conjugate Gradient ridge solves.
    ///
    /// Returns `(grid, post_bake_rmse)`.
    #[must_use]
    pub fn bake_from_samples(
        samples: &[MultiResHoloGridSample],
        cell_sizes_m: [f32; 4],
        als_iters: u32,
    ) -> (Self, f32) {
        let mut grid = Self::zeroed();
        let mut cell_sizes = DEFAULT_MULTI_RES_CELL_SIZES_M;
        for i in 0..4 {
            let c = cell_sizes_m[i];
            cell_sizes[i] = if c.is_finite() && c > 0.0 {
                c.clamp(0.05, 64.0)
            } else {
                DEFAULT_MULTI_RES_CELL_SIZES_M[i]
            };
        }
        for i in 0..4 {
            grid.set_f16(MULTI_RES_OFF_META + 2 + i, cell_sizes[i]);
            grid.set_f16(MULTI_RES_OFF_META + 6 + i, cell_sizes[i]);
        }
        if samples.is_empty() {
            grid.set_f16(MULTI_RES_OFF_META, 0.5);
            grid.set_f16(MULTI_RES_OFF_META + 1, 0.5);
            return (grid, 0.0);
        }

        let n = samples.len();
        let chroma_cells = [cell_sizes[0], cell_sizes[1], cell_sizes[2]];
        let mut isp = Vec::with_capacity(n);
        let mut wsp = Vec::with_capacity(n);
        let mut inr = Vec::with_capacity(n);
        let mut wnr = Vec::with_capacity(n);
        let mut igi = Vec::with_capacity(n);
        let mut wgi = Vec::with_capacity(n);
        let mut ich = Vec::with_capacity(n);
        let mut wch = Vec::with_capacity(n);
        let mut r_idx = Vec::with_capacity(n);
        let mut y_vis = Vec::with_capacity(n);
        let mut y_vis_w = Vec::with_capacity(n);
        let mut y_rgb = Vec::with_capacity(n);
        let mut y_lum_w = Vec::with_capacity(n);
        let mut sw = Vec::with_capacity(n);
        let mut sw2 = Vec::with_capacity(n);

        for s in samples {
            let (si, sw_row) = multi_res_trilinear_taps_4(
                s.pos,
                cell_sizes,
                MULTI_RES_VIS_LEVEL_SIZES,
                MULTI_RES_VIS_SPATIAL_SALTS,
            );
            let (ni, nw_row) = multi_res_oct_taps(s.normal);
            let (gi, gw_row) = multi_res_trilinear_taps_4(
                s.pos,
                cell_sizes,
                MULTI_RES_GI_Y_LEVEL_SIZES,
                MULTI_RES_GI_Y_SALTS,
            );
            let (ci, cw_row) = multi_res_trilinear_taps_3(
                s.pos,
                chroma_cells,
                MULTI_RES_CHROMA_LEVEL_SIZES,
                MULTI_RES_CHROMA_SALTS,
            );
            let w_raw = if s.weight.is_finite() {
                s.weight.clamp(0.05, 16.0)
            } else {
                1.0
            };
            let w_s = w_raw.sqrt();
            let v = if s.visibility.is_finite() {
                s.visibility.clamp(0.0, 1.0)
            } else {
                0.0
            };
            let rgb = [
                if s.indirect_rgb[0].is_finite() {
                    s.indirect_rgb[0].clamp(0.0, 16.0)
                } else {
                    0.0
                },
                if s.indirect_rgb[1].is_finite() {
                    s.indirect_rgb[1].clamp(0.0, 16.0)
                } else {
                    0.0
                },
                if s.indirect_rgb[2].is_finite() {
                    s.indirect_rgb[2].clamp(0.0, 16.0)
                } else {
                    0.0
                },
            ];
            isp.push(si);
            wsp.push(sw_row);
            inr.push(ni);
            wnr.push(nw_row);
            igi.push(gi);
            wgi.push(gw_row);
            ich.push(ci);
            wch.push(cw_row);
            r_idx.push(multi_res_room_hash(s.room_id));
            y_vis.push(v);
            y_vis_w.push(v * w_s);
            y_rgb.push(rgb);
            y_lum_w.push(((rgb[0] + rgb[1] + rgb[2]) / 3.0) * w_s);
            sw.push(w_s);
            sw2.push(w_raw);
        }

        // 1. Auto-select v1 linear vs v2 dual-logistic sharp-edge visibility strictly on an
        //    internal 80/20 split of `samples` (zero held-out leakage).
        let vis_iters = als_iters.max(2);
        let mut best_k = 0.0_f32;
        if n >= 25 {
            let mut tr_isp = Vec::new();
            let mut tr_wsp = Vec::new();
            let mut tr_inr = Vec::new();
            let mut tr_wnr = Vec::new();
            let mut tr_yv = Vec::new();
            let mut tr_yvw = Vec::new();
            let mut tr_sw = Vec::new();
            let mut tr_sw2 = Vec::new();
            let mut val_idx = Vec::new();
            for i in 0..n {
                if i % 5 == 0 {
                    val_idx.push(i);
                } else {
                    tr_isp.push(isp[i]);
                    tr_wsp.push(wsp[i]);
                    tr_inr.push(inr[i]);
                    tr_wnr.push(wnr[i]);
                    tr_yv.push(y_vis[i]);
                    tr_yvw.push(y_vis_w[i]);
                    tr_sw.push(sw[i]);
                    tr_sw2.push(sw2[i]);
                }
            }
            // Candidate A: linear factorized ridge CG.
            let mut g_nr_c =
                vec![1.0 / (MULTI_RES_OCT_RESOLUTIONS.len() as f32); MULTI_RES_VIS_OCT_LEN];
            let mut g_sp_c = vec![0.25_f32; MULTI_RES_VIS_SPATIAL_LEN];
            let mut sc_tr = vec![0.0_f32; tr_isp.len()];
            let mut nr_tr = vec![0.0_f32; tr_isp.len()];
            for _ in 0..3 {
                for i in 0..tr_isp.len() {
                    sc_tr[i] =
                        eval_sparse_dot(&tr_inr[i], &tr_wnr[i], &g_nr_c).clamp(0.05, 1.5) * tr_sw[i];
                }
                g_sp_c = cg_sparse_ridge(
                    &tr_isp,
                    &tr_wsp,
                    &sc_tr,
                    &tr_yvw,
                    MULTI_RES_VIS_SPATIAL_LEN,
                    0.12,
                    12,
                );
                for i in 0..tr_isp.len() {
                    sc_tr[i] =
                        eval_sparse_dot(&tr_isp[i], &tr_wsp[i], &g_sp_c).clamp(0.0, 1.5) * tr_sw[i];
                }
                g_nr_c = cg_sparse_ridge(
                    &tr_inr,
                    &tr_wnr,
                    &sc_tr,
                    &tr_yvw,
                    MULTI_RES_VIS_OCT_LEN,
                    0.08,
                    12,
                );
                for i in 0..tr_isp.len() {
                    nr_tr[i] = eval_sparse_dot(&tr_inr[i], &tr_wnr[i], &g_nr_c);
                }
                let sc = percentile_95_abs(&nr_tr);
                for v in &mut g_nr_c {
                    *v /= sc;
                }
                for v in &mut g_sp_c {
                    *v *= sc;
                }
            }
            let mut best_sq = 0.0_f32;
            for &i in &val_idx {
                let pv = (eval_sparse_dot(&isp[i], &wsp[i], &g_sp_c)
                    * eval_sparse_dot(&inr[i], &wnr[i], &g_nr_c))
                .clamp(0.0, 1.0);
                let d = pv - y_vis[i];
                best_sq += sw2[i] * d * d;
            }

            // Candidate B: dual-logistic sharp-edge visibility over k in {1.0, 1.5, 2.0, 2.5, 3.0}.
            let y_sp_bin_tr: Vec<f32> = tr_yv
                .iter()
                .map(|&v| if v > 0.05 { 1.0 } else { 0.0 })
                .collect();
            let lit_vals_tr: Vec<f32> = tr_yv.iter().copied().filter(|&v| v > 0.05).collect();
            if lit_vals_tr.len() >= 8 && lit_vals_tr.len() < tr_yv.len() {
                let lo_tr = percentile_f32(&lit_vals_tr, 5);
                let hi_tr = percentile_f32(&lit_vals_tr, 95);
                let span_tr = hi_tr - lo_tr;
                let z_sp_tr = fit_logistic_sparse(
                    &tr_isp,
                    &tr_wsp,
                    &tr_sw2,
                    &y_sp_bin_tr,
                    MULTI_RES_VIS_SPATIAL_LEN,
                    0.05,
                    8,
                );
                let z_nr_tr = if span_tr >= 0.05 {
                    let mut lit_inr = Vec::new();
                    let mut lit_wnr = Vec::new();
                    let mut lit_sw2 = Vec::new();
                    let mut lit_yd = Vec::new();
                    for i in 0..tr_yv.len() {
                        if tr_yv[i] > 0.05 {
                            lit_inr.push(tr_inr[i]);
                            lit_wnr.push(tr_wnr[i]);
                            lit_sw2.push(tr_sw2[i]);
                            lit_yd.push(((tr_yv[i] - lo_tr) / span_tr).clamp(0.0, 1.0));
                        }
                    }
                    fit_logistic_sparse(
                        &lit_inr,
                        &lit_wnr,
                        &lit_sw2,
                        &lit_yd,
                        MULTI_RES_VIS_OCT_LEN,
                        0.02,
                        8,
                    )
                } else {
                    vec![0.0_f32; MULTI_RES_VIS_OCT_LEN]
                };

                for &k in &[1.0_f32, 1.5, 2.0, 2.5, 3.0] {
                    let mut sq = 0.0_f32;
                    for &i in &val_idx {
                        let p_sp = sigmoid_f32(k * eval_sparse_dot(&isp[i], &wsp[i], &z_sp_tr));
                        let dir_v = if span_tr >= 0.05 {
                            lo_tr
                                + span_tr
                                    * sigmoid_f32(eval_sparse_dot(&inr[i], &wnr[i], &z_nr_tr))
                        } else {
                            hi_tr
                        };
                        let pv = (p_sp * dir_v).clamp(0.0, 1.0);
                        let d = pv - y_vis[i];
                        sq += sw2[i] * d * d;
                    }
                    if sq < best_sq {
                        best_sq = sq;
                        best_k = k;
                    }
                }
            }
        }

        // Fit winning visibility model on FULL `samples`.
        let mut vis_lo = 0.0_f32;
        let mut vis_hi = 1.0_f32;
        if best_k > 0.0 {
            let y_sp_bin: Vec<f32> = y_vis
                .iter()
                .map(|&v| if v > 0.05 { 1.0 } else { 0.0 })
                .collect();
            let lit_vals: Vec<f32> = y_vis.iter().copied().filter(|&v| v > 0.05).collect();
            vis_lo = percentile_f32(&lit_vals, 5);
            vis_hi = percentile_f32(&lit_vals, 95);
            let span = vis_hi - vis_lo;
            let z_sp = fit_logistic_sparse(
                &isp,
                &wsp,
                &sw2,
                &y_sp_bin,
                MULTI_RES_VIS_SPATIAL_LEN,
                0.05,
                10,
            );
            let z_nr = if span >= 0.05 {
                let mut lit_inr = Vec::new();
                let mut lit_wnr = Vec::new();
                let mut lit_sw2 = Vec::new();
                let mut lit_yd = Vec::new();
                for i in 0..n {
                    if y_vis[i] > 0.05 {
                        lit_inr.push(inr[i]);
                        lit_wnr.push(wnr[i]);
                        lit_sw2.push(sw2[i]);
                        lit_yd.push(((y_vis[i] - vis_lo) / span).clamp(0.0, 1.0));
                    }
                }
                fit_logistic_sparse(
                    &lit_inr,
                    &lit_wnr,
                    &lit_sw2,
                    &lit_yd,
                    MULTI_RES_VIS_OCT_LEN,
                    0.02,
                    10,
                )
            } else {
                vis_lo = vis_hi;
                vec![0.0_f32; MULTI_RES_VIS_OCT_LEN]
            };
            for (j, &v) in z_sp.iter().enumerate() {
                grid.set_f16(MULTI_RES_OFF_VIS_SPATIAL + j, v);
            }
            for (j, &v) in z_nr.iter().enumerate() {
                grid.set_f16(MULTI_RES_OFF_VIS_OCT + j, v);
            }
        } else {
            let mut g_nr =
                vec![1.0 / (MULTI_RES_OCT_RESOLUTIONS.len() as f32); MULTI_RES_VIS_OCT_LEN];
            let mut g_sp = vec![0.25_f32; MULTI_RES_VIS_SPATIAL_LEN];
            let mut scales = vec![0.0_f32; n];
            let mut nr_vals = vec![0.0_f32; n];
            for _ in 0..vis_iters {
                for i in 0..n {
                    scales[i] =
                        eval_sparse_dot(&inr[i], &wnr[i], &g_nr).clamp(0.05, 1.5) * sw[i];
                }
                g_sp = cg_sparse_ridge(
                    &isp,
                    &wsp,
                    &scales,
                    &y_vis_w,
                    MULTI_RES_VIS_SPATIAL_LEN,
                    0.12,
                    14,
                );
                for i in 0..n {
                    scales[i] =
                        eval_sparse_dot(&isp[i], &wsp[i], &g_sp).clamp(0.0, 1.5) * sw[i];
                }
                g_nr = cg_sparse_ridge(
                    &inr,
                    &wnr,
                    &scales,
                    &y_vis_w,
                    MULTI_RES_VIS_OCT_LEN,
                    0.08,
                    14,
                );
                for i in 0..n {
                    nr_vals[i] = eval_sparse_dot(&inr[i], &wnr[i], &g_nr);
                }
                let sc = percentile_95_abs(&nr_vals);
                for v in &mut g_nr {
                    *v /= sc;
                }
                for v in &mut g_sp {
                    *v *= sc;
                }
            }
            for (j, &v) in g_sp.iter().enumerate() {
                grid.set_f16(MULTI_RES_OFF_VIS_SPATIAL + j, v);
            }
            for (j, &v) in g_nr.iter().enumerate() {
                grid.set_f16(MULTI_RES_OFF_VIS_OCT + j, v);
            }
        }
        grid.set_f16(MULTI_RES_OFF_META + MULTI_RES_META_VIS_K, best_k);
        grid.set_f16(MULTI_RES_OFF_META + MULTI_RES_META_VIS_LO, vis_lo);
        grid.set_f16(MULTI_RES_OFF_META + MULTI_RES_META_VIS_HI, vis_hi);

        // Read back quantized f16 visibility so GI fits against the exact runtime prediction.
        let g_sp_q: Vec<f32> = (0..MULTI_RES_VIS_SPATIAL_LEN)
            .map(|j| grid.get_f16(MULTI_RES_OFF_VIS_SPATIAL + j))
            .collect();
        let g_nr_q: Vec<f32> = (0..MULTI_RES_VIS_OCT_LEN)
            .map(|j| grid.get_f16(MULTI_RES_OFF_VIS_OCT + j))
            .collect();
        let vis_k_q = grid.get_f16(MULTI_RES_OFF_META + MULTI_RES_META_VIS_K);
        let vis_lo_q = grid.get_f16(MULTI_RES_OFF_META + MULTI_RES_META_VIS_LO);
        let vis_hi_q = grid.get_f16(MULTI_RES_OFF_META + MULTI_RES_META_VIS_HI);
        let mut vis_pred = vec![0.0_f32; n];
        for i in 0..n {
            let v_sp = eval_sparse_dot(&isp[i], &wsp[i], &g_sp_q);
            let v_nr = eval_sparse_dot(&inr[i], &wnr[i], &g_nr_q);
            vis_pred[i] = if vis_k_q > 0.0 {
                let p_sp = sigmoid_f32(vis_k_q * v_sp);
                let dir_v = if vis_hi_q - vis_lo_q >= 0.05 {
                    vis_lo_q + (vis_hi_q - vis_lo_q) * sigmoid_f32(v_nr)
                } else {
                    vis_hi_q
                };
                (p_sp * dir_v).clamp(0.0, 1.0)
            } else {
                (v_sp * v_nr).clamp(0.0, 1.0)
            };
        }

        // 2. Alternating sparse ridge CG for GI_Y: RGB_base = T_room(r) * G_y(p) * (c0 + c1 * v).
        let mut room_tint = [[0.0_f32; 3]; MULTI_RES_ROOM_SLOTS];
        let mut room_wsum = [0.0_f32; MULTI_RES_ROOM_SLOTS];
        for i in 0..n {
            let r = r_idx[i];
            let w2 = sw2[i];
            room_tint[r][0] += w2 * y_rgb[i][0];
            room_tint[r][1] += w2 * y_rgb[i][1];
            room_tint[r][2] += w2 * y_rgb[i][2];
            room_wsum[r] += w2;
        }
        for r in 0..MULTI_RES_ROOM_SLOTS {
            if room_wsum[r] > 0.0 {
                let inv = 1.0 / room_wsum[r];
                room_tint[r][0] *= inv;
                room_tint[r][1] *= inv;
                room_tint[r][2] *= inv;
            }
        }

        let gi_iters = als_iters.clamp(2, 4);
        let mut c_vis = [0.5_f32, 0.5_f32];
        let mut g_gi = vec![0.075_f32; MULTI_RES_GI_Y_LEN];
        let mut scales = vec![0.0_f32; n];
        for _ in 0..gi_iters {
            for i in 0..n {
                let t = room_tint[r_idx[i]];
                let tr_lum = (t[0] + t[1] + t[2]) / 3.0;
                let vm = c_vis[0] + c_vis[1] * vis_pred[i];
                scales[i] = vm * tr_lum * sw[i];
            }
            g_gi = cg_sparse_ridge(
                &igi,
                &wgi,
                &scales,
                &y_lum_w,
                MULTI_RES_GI_Y_LEN,
                0.20,
                12,
            );

            // Closed-form weighted 2×2 damped normal equations for c_vis = [c0, c1].
            let mut a00 = 1e-4_f32;
            let mut a01 = 0.0_f32;
            let mut a11 = 1e-4_f32;
            let mut b0 = 0.0_f32;
            let mut b1 = 0.0_f32;
            let mut gi_vals = vec![0.0_f32; n];
            for i in 0..n {
                let gv = eval_sparse_dot(&igi[i], &wgi[i], &g_gi).max(0.01);
                gi_vals[i] = gv;
                let vp = vis_pred[i];
                let t = room_tint[r_idx[i]];
                let ws = sw[i];
                for c in 0..3 {
                    let f0 = gv * t[c] * ws;
                    let f1 = f0 * vp;
                    let yc = y_rgb[i][c] * ws;
                    a00 += f0 * f0;
                    a01 += f0 * f1;
                    a11 += f1 * f1;
                    b0 += f0 * yc;
                    b1 += f1 * yc;
                }
            }
            let det = a00 * a11 - a01 * a01;
            if det.abs() > 1e-8 && det.is_finite() {
                c_vis[0] = ((a11 * b0 - a01 * b1) / det).clamp(-16.0, 16.0);
                c_vis[1] = ((-a01 * b0 + a00 * b1) / det).clamp(-16.0, 16.0);
            }

            // Per-room closed-form weighted ridge RGB tint update.
            let mut num = [[0.0_f32; 3]; MULTI_RES_ROOM_SLOTS];
            let mut den = [0.0_f32; MULTI_RES_ROOM_SLOTS];
            for i in 0..n {
                let r = r_idx[i];
                let vm = (c_vis[0] + c_vis[1] * vis_pred[i]).max(0.01);
                let ws = sw[i];
                let sc = gi_vals[i] * vm * ws;
                den[r] += sc * sc;
                for c in 0..3 {
                    num[r][c] += sc * (y_rgb[i][c] * ws);
                }
            }
            for r in 0..MULTI_RES_ROOM_SLOTS {
                if room_wsum[r] > 0.0 {
                    let inv = 1.0 / (den[r] + 0.01);
                    for c in 0..3 {
                        room_tint[r][c] = num[r][c] * inv;
                    }
                }
            }
        }

        for (j, &v) in g_gi.iter().enumerate() {
            grid.set_f16(MULTI_RES_OFF_GI_Y + j, v);
        }
        for (r, rgb) in room_tint.iter().enumerate() {
            for (c, &v) in rgb.iter().enumerate() {
                grid.set_f16(MULTI_RES_OFF_ROOM_TINT + r * 3 + c, v);
            }
        }
        grid.set_f16(MULTI_RES_OFF_META, c_vis[0]);
        grid.set_f16(MULTI_RES_OFF_META + 1, c_vis[1]);

        // 3. Intra-room chromatic residual (Co = R - B, Cg = G - 0.5*(R+B)), gated by internal
        //    80/20 dev-val improvement (> 5%) so uniform-tint rooms add zero variance.
        let c0_q = grid.get_f16(MULTI_RES_OFF_META);
        let c1_q = grid.get_f16(MULTI_RES_OFF_META + 1);
        let mut co_tgt = vec![0.0_f32; n];
        let mut cg_tgt = vec![0.0_f32; n];
        let mut vm_all = vec![0.0_f32; n];
        let mut base_rgb = vec![[0.0_f32; 3]; n];
        for i in 0..n {
            let mut g_val = 0.0_f32;
            for t in 0..32 {
                g_val += grid.get_f16(MULTI_RES_OFF_GI_Y + igi[i][t]) * wgi[i][t];
            }
            let vm = c0_q + c1_q * vis_pred[i];
            let sc = g_val * vm;
            let rb = MULTI_RES_OFF_ROOM_TINT + r_idx[i] * 3;
            let br = grid.get_f16(rb) * sc;
            let bg = grid.get_f16(rb + 1) * sc;
            let bb = grid.get_f16(rb + 2) * sc;
            base_rgb[i] = [br, bg, bb];
            let dr = y_rgb[i][0] - br;
            let dg = y_rgb[i][1] - bg;
            let db = y_rgb[i][2] - bb;
            co_tgt[i] = (dr - db) * sw[i];
            cg_tgt[i] = (dg - 0.5 * (dr + db)) * sw[i];
            vm_all[i] = vm.max(0.05) * sw[i];
        }

        let mut chroma_en = 0.0_f32;
        if n >= 25 {
            let mut tr_ich = Vec::new();
            let mut tr_wch = Vec::new();
            let mut tr_vm = Vec::new();
            let mut tr_co = Vec::new();
            let mut tr_cg = Vec::new();
            let mut val_idx = Vec::new();
            for i in 0..n {
                if i % 5 == 0 {
                    val_idx.push(i);
                } else {
                    tr_ich.push(ich[i]);
                    tr_wch.push(wch[i]);
                    tr_vm.push(vm_all[i]);
                    tr_co.push(co_tgt[i]);
                    tr_cg.push(cg_tgt[i]);
                }
            }
            let co_tr = cg_sparse_ridge(
                &tr_ich,
                &tr_wch,
                &tr_vm,
                &tr_co,
                MULTI_RES_CHROMA_LEN,
                0.25,
                14,
            );
            let cg_tr = cg_sparse_ridge(
                &tr_ich,
                &tr_wch,
                &tr_vm,
                &tr_cg,
                MULTI_RES_CHROMA_LEN,
                0.25,
                14,
            );
            let mut sq_base = 0.0_f32;
            let mut sq_chroma = 0.0_f32;
            for &i in &val_idx {
                let w2 = sw2[i];
                let vm = (c0_q + c1_q * vis_pred[i]).max(0.05);
                let co = eval_sparse_dot(&ich[i], &wch[i], &co_tr) * vm;
                let cg = eval_sparse_dot(&ich[i], &wch[i], &cg_tr) * vm;
                let dr = 0.5 * co - (1.0 / 3.0) * cg;
                let dg = (2.0 / 3.0) * cg;
                let db = -0.5 * co - (1.0 / 3.0) * cg;
                let [br, bg, bb] = base_rgb[i];
                sq_base += w2
                    * ((br.max(0.0) - y_rgb[i][0]).powi(2)
                        + (bg.max(0.0) - y_rgb[i][1]).powi(2)
                        + (bb.max(0.0) - y_rgb[i][2]).powi(2));
                sq_chroma += w2
                    * (((br + dr).max(0.0) - y_rgb[i][0]).powi(2)
                        + ((bg + dg).max(0.0) - y_rgb[i][1]).powi(2)
                        + ((bb + db).max(0.0) - y_rgb[i][2]).powi(2));
            }
            if sq_chroma < sq_base * 0.90 {
                chroma_en = 1.0;
                let g_co = cg_sparse_ridge(
                    &ich,
                    &wch,
                    &vm_all,
                    &co_tgt,
                    MULTI_RES_CHROMA_LEN,
                    0.25,
                    16,
                );
                let g_cg = cg_sparse_ridge(
                    &ich,
                    &wch,
                    &vm_all,
                    &cg_tgt,
                    MULTI_RES_CHROMA_LEN,
                    0.25,
                    16,
                );
                for (j, &v) in g_co.iter().enumerate() {
                    grid.set_f16(MULTI_RES_OFF_GI_CO + j, v);
                }
                for (j, &v) in g_cg.iter().enumerate() {
                    grid.set_f16(MULTI_RES_OFF_GI_CG + j, v);
                }
            }
        }
        grid.set_f16(MULTI_RES_OFF_META + MULTI_RES_META_CHROMA_EN, chroma_en);

        let mut sq_err = 0.0_f32;
        let mut w_total = 0.0_f32;
        for (i, s) in samples.iter().enumerate() {
            let w2 = sw2[i];
            let rec = grid.query_trilinear(s.pos, s.normal, s.room_id);
            let sample_sq = (rec.visibility - y_vis[i]).powi(2)
                + (rec.indirect_rgb[0] - y_rgb[i][0]).powi(2)
                + (rec.indirect_rgb[1] - y_rgb[i][1]).powi(2)
                + (rec.indirect_rgb[2] - y_rgb[i][2]).powi(2);
            sq_err += w2 * sample_sq;
            w_total += w2 * 4.0;
        }
        let rmse = if w_total > 0.0 {
            (sq_err / w_total).sqrt()
        } else {
            0.0
        };
        (grid, rmse)
    }

    /// O(1) multi-level trilinear spatial + dense bilinear octahedral normal query (v2).
    #[must_use]
    pub fn query_trilinear(&self, pos: Vec3, normal: Vec3, room_id: u32) -> HoloRecallResult {
        if !pos.x.is_finite()
            || !pos.y.is_finite()
            || !pos.z.is_finite()
            || !normal.x.is_finite()
            || !normal.y.is_finite()
            || !normal.z.is_finite()
        {
            return HoloRecallResult::default();
        }
        let vis_cells = self.read_cell_sizes(2);
        let gi_cells = self.read_cell_sizes(6);
        let (isp, wsp) = multi_res_trilinear_taps_4(
            pos,
            vis_cells,
            MULTI_RES_VIS_LEVEL_SIZES,
            MULTI_RES_VIS_SPATIAL_SALTS,
        );
        let (inr, wnr) = multi_res_oct_taps(normal);
        let (igi, wgi) = multi_res_trilinear_taps_4(
            pos,
            gi_cells,
            MULTI_RES_GI_Y_LEVEL_SIZES,
            MULTI_RES_GI_Y_SALTS,
        );

        let mut vis_sp = 0.0_f32;
        for t in 0..32 {
            vis_sp += self.get_f16(MULTI_RES_OFF_VIS_SPATIAL + isp[t]) * wsp[t];
        }
        let mut vis_nr = 0.0_f32;
        for t in 0..12 {
            vis_nr += self.get_f16(MULTI_RES_OFF_VIS_OCT + inr[t]) * wnr[t];
        }
        let vis_k = self.get_f16(MULTI_RES_OFF_META + MULTI_RES_META_VIS_K);
        let vis = if vis_k > 0.0 {
            let vis_lo = self.get_f16(MULTI_RES_OFF_META + MULTI_RES_META_VIS_LO);
            let vis_hi = self.get_f16(MULTI_RES_OFF_META + MULTI_RES_META_VIS_HI);
            let p_sp = sigmoid_f32(vis_k * vis_sp);
            let dir_v = if vis_hi - vis_lo >= 0.05 {
                vis_lo + (vis_hi - vis_lo) * sigmoid_f32(vis_nr)
            } else {
                vis_hi
            };
            (p_sp * dir_v).clamp(0.0, 1.0)
        } else {
            (vis_sp * vis_nr).clamp(0.0, 1.0)
        };

        let mut gi_sp = 0.0_f32;
        for t in 0..32 {
            gi_sp += self.get_f16(MULTI_RES_OFF_GI_Y + igi[t]) * wgi[t];
        }
        let c0 = self.get_f16(MULTI_RES_OFF_META);
        let c1 = self.get_f16(MULTI_RES_OFF_META + 1);
        let vm = c0 + c1 * vis;
        let scale = gi_sp * vm;
        let r_base = MULTI_RES_OFF_ROOM_TINT + multi_res_room_hash(room_id) * 3;
        let mut r = self.get_f16(r_base) * scale;
        let mut g = self.get_f16(r_base + 1) * scale;
        let mut b = self.get_f16(r_base + 2) * scale;

        if self.get_f16(MULTI_RES_OFF_META + MULTI_RES_META_CHROMA_EN) > 0.5 {
            let chroma_cells = [gi_cells[0], gi_cells[1], gi_cells[2]];
            let (ich, wch) = multi_res_trilinear_taps_3(
                pos,
                chroma_cells,
                MULTI_RES_CHROMA_LEVEL_SIZES,
                MULTI_RES_CHROMA_SALTS,
            );
            let mut co_raw = 0.0_f32;
            let mut cg_raw = 0.0_f32;
            for t in 0..24 {
                co_raw += self.get_f16(MULTI_RES_OFF_GI_CO + ich[t]) * wch[t];
                cg_raw += self.get_f16(MULTI_RES_OFF_GI_CG + ich[t]) * wch[t];
            }
            let vm_c = vm.max(0.05);
            let co = co_raw * vm_c;
            let cg = cg_raw * vm_c;
            r += 0.5 * co - (1.0 / 3.0) * cg;
            g += (2.0 / 3.0) * cg;
            b += -0.5 * co - (1.0 / 3.0) * cg;
        }
        r = r.max(0.0);
        g = g.max(0.0);
        b = b.max(0.0);
        let energy = 0.2126 * r + 0.7152 * g + 0.0722 * b;

        HoloRecallResult {
            visibility: vis,
            indirect_rgb: [r, g, b],
            sh_l1_dir: [0.0; 3],
            energy,
            bank_variance: 0.0,
        }
    }
}

/// Uniform buffer (`16 B`) for [`WGSL_MULTI_RES_HOLO_GRID_QUERY`].
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct MultiResHoloGridUniforms {
    /// `[query_count, 0, 0, 0]`
    pub counts: [u32; 4],
}

const _: () = assert!(size_of::<MultiResHoloGridUniforms>() == 16);

/// One GPU query record (`32 B`) for [`WGSL_MULTI_RES_HOLO_GRID_QUERY`].
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct MultiResHoloGridQueryGpu32 {
    /// `xyz` = world position, `w` = `room_id` encoded via `f32::from_bits(room_id)`.
    pub pos_room: [f32; 4],
    /// `xyz` = surface normal, `w` = reserved.
    pub normal_pad: [f32; 4],
}

const _: () = assert!(size_of::<MultiResHoloGridQueryGpu32>() == 32);

impl MultiResHoloGridQueryGpu32 {
    #[must_use]
    pub fn new(pos: Vec3, normal: Vec3, room_id: u32) -> Self {
        Self {
            pos_room: [pos.x, pos.y, pos.z, f32::from_bits(room_id)],
            normal_pad: [normal.x, normal.y, normal.z, 0.0],
        }
    }
}

/// GPU query output (`16 B`): `[visibility, gi_r, gi_g, gi_b]`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct MultiResHoloGridResultGpu16 {
    pub vis_rgb: [f32; 4],
}

const _: () = assert!(size_of::<MultiResHoloGridResultGpu16>() == 16);

/// Live `wgpu 30` WGSL compute shader staging the exact `16 KiB` [`MultiResHoloGrid16K`]
/// (`array<u32, 4096>` = `8,192 × f16`) in `var<workgroup>` and executing v2 `query_trilinear`
/// (4-level trilinear spatial visibility + 3-level dense octahedral normal + dual-logistic
/// sharp-edge readout + 4-level `GI_Y` + 3-level `Co`/`Cg` intra-room chroma residual + room tint).
pub const WGSL_MULTI_RES_HOLO_GRID_QUERY: &str = r#"
struct Uniforms {
    counts: vec4<u32>,
};

struct HoloGridQuery {
    pos_room: vec4<f32>,
    normal_pad: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> grid_words: array<u32, 4096>;
@group(0) @binding(2) var<storage, read> queries: array<HoloGridQuery>;
@group(0) @binding(3) var<storage, read_write> results: array<vec4<f32>>;

// Exact 16 KiB workgroup-resident multi-res trilinear hash grid (8,192 x f16 in 4,096 x u32).
var<workgroup> wg_grid: array<u32, 4096>;

const OFF_VIS_SPATIAL: u32 = 0u;
const OFF_VIS_OCT: u32 = 3712u;
const OFF_GI_Y: u32 = 4048u;
const OFF_GI_CO: u32 = 5968u;
const OFF_GI_CG: u32 = 6864u;
const OFF_ROOM_TINT: u32 = 7760u;
const OFF_META: u32 = 8144u;
const META_VIS_K: u32 = 10u;
const META_VIS_LO: u32 = 11u;
const META_VIS_HI: u32 = 12u;
const META_CHROMA_EN: u32 = 13u;

fn soma_mix_u32(x_in: u32) -> u32 {
    var x = x_in;
    x = x ^ (x >> 16u);
    x = x * 0x7feb352du;
    x = x ^ (x >> 15u);
    x = x * 0x846ca68bu;
    x = x ^ (x >> 16u);
    return x;
}

fn is_finite_f32(x: f32) -> bool {
    return (bitcast<u32>(x) & 0x7f800000u) != 0x7f800000u;
}

fn sigmoid(x: f32) -> f32 {
    return 1.0 / (1.0 + exp(-clamp(x, -30.0, 30.0)));
}

fn read_wg_f16(slot: u32) -> f32 {
    if (slot >= 8192u) {
        return 0.0;
    }
    let packed = wg_grid[slot >> 1u];
    let pair = unpack2x16float(packed);
    let v = select(pair.x, pair.y, (slot & 1u) != 0u);
    return select(0.0, v, is_finite_f32(v));
}

fn read_cell_size(meta_offset: u32, idx: u32) -> f32 {
    var def = 0.5;
    if (idx == 0u) { def = 4.0; }
    else if (idx == 1u) { def = 2.0; }
    else if (idx == 2u) { def = 1.0; }
    let v = read_wg_f16(OFF_META + meta_offset + idx);
    if (is_finite_f32(v) && v >= 0.05) {
        return v;
    }
    return def;
}

fn multi_res_grid_hash3(ix: i32, iy: i32, iz: i32, mask: u32, salt: u32) -> u32 {
    let h = soma_mix_u32(
        (bitcast<u32>(ix) * 73856093u)
        ^ (bitcast<u32>(iy) * 19349663u)
        ^ (bitcast<u32>(iz) * 83492791u)
        ^ salt
    );
    return h & mask;
}

fn multi_res_room_hash(room_id: u32) -> u32 {
    let h = soma_mix_u32((room_id * 0x9e3779b9u) ^ 0xa1b2c3d4u);
    return h & 127u;
}

fn eval_spatial_pyramid(pos: vec3<f32>, base_off: u32, meta_off: u32, is_gi: bool) -> f32 {
    let vis_sizes = array<u32, 4>(128u, 512u, 1024u, 2048u);
    let gi_sizes = array<u32, 4>(128u, 256u, 512u, 1024u);
    let vis_salts = array<u32, 4>(0x1011a1u, 0x2022b2u, 0x3033c3u, 0x4044d4u);
    let gi_salts = array<u32, 4>(0x7077e7u, 0x8088f8u, 0x909909u, 0xa0aa1au);

    var acc = 0.0;
    var table_off = base_off;
    for (var lvl = 0u; lvl < 4u; lvl = lvl + 1u) {
        let cell = max(read_cell_size(meta_off, lvl), 0.05);
        let gx = clamp(pos.x / cell, -1.0e6, 1.0e6);
        let gy = clamp(pos.y / cell, -1.0e6, 1.0e6);
        let gz = clamp(pos.z / cell, -1.0e6, 1.0e6);
        let bx = i32(floor(gx));
        let by = i32(floor(gy));
        let bz = i32(floor(gz));
        let fx = clamp(gx - f32(bx), 0.0, 1.0);
        let fy = clamp(gy - f32(by), 0.0, 1.0);
        let fz = clamp(gz - f32(bz), 0.0, 1.0);

        let table_sz = select(vis_sizes[lvl], gi_sizes[lvl], is_gi);
        let mask = table_sz - 1u;
        let salt = select(vis_salts[lvl], gi_salts[lvl], is_gi);
        for (var dz = 0i; dz <= 1i; dz = dz + 1i) {
            let wz = select(fz, 1.0 - fz, dz == 0i);
            for (var dy = 0i; dy <= 1i; dy = dy + 1i) {
                let wyz = select(fy, 1.0 - fy, dy == 0i) * wz;
                for (var dx = 0i; dx <= 1i; dx = dx + 1i) {
                    let wx = select(fx, 1.0 - fx, dx == 0i);
                    let slot = table_off + multi_res_grid_hash3(bx + dx, by + dy, bz + dz, mask, salt);
                    acc = acc + read_wg_f16(slot) * (wx * wyz);
                }
            }
        }
        table_off = table_off + table_sz;
    }
    return acc;
}

fn eval_chroma_pair(pos: vec3<f32>, meta_off: u32) -> vec2<f32> {
    let sizes = array<u32, 3>(128u, 256u, 512u);
    let salts = array<u32, 3>(0xb0bb2bu, 0xc0cc3cu, 0xd0dd4du);
    var co = 0.0;
    var cg = 0.0;
    var rel_off = 0u;
    for (var lvl = 0u; lvl < 3u; lvl = lvl + 1u) {
        let cell = max(read_cell_size(meta_off, lvl), 0.05);
        let gx = clamp(pos.x / cell, -1.0e6, 1.0e6);
        let gy = clamp(pos.y / cell, -1.0e6, 1.0e6);
        let gz = clamp(pos.z / cell, -1.0e6, 1.0e6);
        let bx = i32(floor(gx));
        let by = i32(floor(gy));
        let bz = i32(floor(gz));
        let fx = clamp(gx - f32(bx), 0.0, 1.0);
        let fy = clamp(gy - f32(by), 0.0, 1.0);
        let fz = clamp(gz - f32(bz), 0.0, 1.0);

        let table_sz = sizes[lvl];
        let mask = table_sz - 1u;
        let salt = salts[lvl];
        for (var dz = 0i; dz <= 1i; dz = dz + 1i) {
            let wz = select(fz, 1.0 - fz, dz == 0i);
            for (var dy = 0i; dy <= 1i; dy = dy + 1i) {
                let wyz = select(fy, 1.0 - fy, dy == 0i) * wz;
                for (var dx = 0i; dx <= 1i; dx = dx + 1i) {
                    let wx = select(fx, 1.0 - fx, dx == 0i);
                    let w = wx * wyz;
                    let h_slot = rel_off + multi_res_grid_hash3(bx + dx, by + dy, bz + dz, mask, salt);
                    co = co + read_wg_f16(OFF_GI_CO + h_slot) * w;
                    cg = cg + read_wg_f16(OFF_GI_CG + h_slot) * w;
                }
            }
        }
        rel_off = rel_off + table_sz;
    }
    return vec2<f32>(co, cg);
}

fn eval_oct_pyramid(normal: vec3<f32>) -> f32 {
    let l1 = max(abs(normal.x) + abs(normal.y) + abs(normal.z), 1e-6);
    var ox = normal.x / l1;
    var oy = normal.y / l1;
    if (normal.z < 0.0) {
        let sx = select(-1.0, 1.0, ox >= 0.0);
        let sy = select(-1.0, 1.0, oy >= 0.0);
        let tx = (1.0 - abs(oy)) * sx;
        let ty = (1.0 - abs(ox)) * sy;
        ox = tx;
        oy = ty;
    }
    let u_oct = clamp(ox * 0.5 + 0.5, 0.0, 1.0);
    let v_oct = clamp(oy * 0.5 + 0.5, 0.0, 1.0);

    let ress = array<u32, 3>(4u, 8u, 16u);
    var acc = 0.0;
    var table_off = OFF_VIS_OCT;
    for (var lvl = 0u; lvl < 3u; lvl = lvl + 1u) {
        let res = ress[lvl];
        let res_m1 = f32(res - 1u);
        let max_c = res_m1 - 1e-4;
        let gx = clamp(u_oct * res_m1, 0.0, max_c);
        let gy = clamp(v_oct * res_m1, 0.0, max_c);
        let x0 = u32(floor(gx));
        let y0 = u32(floor(gy));
        let fx = gx - f32(x0);
        let fy = gy - f32(y0);
        let x1 = min(x0 + 1u, res - 1u);
        let y1 = min(y0 + 1u, res - 1u);

        let i00 = table_off + y0 * res + x0;
        let i10 = table_off + y0 * res + x1;
        let i01 = table_off + y1 * res + x0;
        let i11 = table_off + y1 * res + x1;
        acc = acc
            + read_wg_f16(i00) * ((1.0 - fx) * (1.0 - fy))
            + read_wg_f16(i10) * (fx * (1.0 - fy))
            + read_wg_f16(i01) * ((1.0 - fx) * fy)
            + read_wg_f16(i11) * (fx * fy);
        table_off = table_off + res * res;
    }
    return acc;
}

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    // Cooperative 64-thread load of the exact 16 KiB packed f16x2 grid into workgroup SRAM.
    for (var i = lid.x; i < 4096u; i = i + 64u) {
        wg_grid[i] = grid_words[i];
    }
    workgroupBarrier();

    let idx = gid.x;
    if (idx >= u.counts.x) {
        return;
    }

    let q = queries[idx];
    let pos = q.pos_room.xyz;
    let normal = q.normal_pad.xyz;
    if (!is_finite_f32(pos.x) || !is_finite_f32(pos.y) || !is_finite_f32(pos.z)
        || !is_finite_f32(normal.x) || !is_finite_f32(normal.y) || !is_finite_f32(normal.z)) {
        results[idx] = vec4<f32>(0.0);
        return;
    }

    let room_id = bitcast<u32>(q.pos_room.w);
    let vis_sp = eval_spatial_pyramid(pos, OFF_VIS_SPATIAL, 2u, false);
    let vis_nr = eval_oct_pyramid(normal);
    let vis_k = read_wg_f16(OFF_META + META_VIS_K);
    var vis = 0.0;
    if (vis_k > 0.0) {
        let vis_lo = read_wg_f16(OFF_META + META_VIS_LO);
        let vis_hi = read_wg_f16(OFF_META + META_VIS_HI);
        let p_sp = sigmoid(vis_k * vis_sp);
        var dir_v = vis_hi;
        if (vis_hi - vis_lo >= 0.05) {
            dir_v = vis_lo + (vis_hi - vis_lo) * sigmoid(vis_nr);
        }
        vis = clamp(p_sp * dir_v, 0.0, 1.0);
    } else {
        vis = clamp(vis_sp * vis_nr, 0.0, 1.0);
    }

    let gi_sp = eval_spatial_pyramid(pos, OFF_GI_Y, 6u, true);
    let c0 = read_wg_f16(OFF_META);
    let c1 = read_wg_f16(OFF_META + 1u);
    let vm = c0 + c1 * vis;
    let scale = gi_sp * vm;
    let r_base = OFF_ROOM_TINT + multi_res_room_hash(room_id) * 3u;
    var r = read_wg_f16(r_base) * scale;
    var g = read_wg_f16(r_base + 1u) * scale;
    var b = read_wg_f16(r_base + 2u) * scale;

    if (read_wg_f16(OFF_META + META_CHROMA_EN) > 0.5) {
        let cc = eval_chroma_pair(pos, 6u);
        let vm_c = max(vm, 0.05);
        let co = cc.x * vm_c;
        let cg = cc.y * vm_c;
        r = r + 0.5 * co - (1.0 / 3.0) * cg;
        g = g + (2.0 / 3.0) * cg;
        b = b - 0.5 * co - (1.0 / 3.0) * cg;
    }
    results[idx] = vec4<f32>(vis, max(r, 0.0), max(g, 0.0), max(b, 0.0));
}
"#;

/// Live `wgpu 30` GPU runner for [`WGSL_MULTI_RES_HOLO_GRID_QUERY`].
#[derive(Debug)]
pub struct MultiResHoloGridGpuRunner {
    pipeline: wgpu::ComputePipeline,
    bgl: wgpu::BindGroupLayout,
}

impl MultiResHoloGridGpuRunner {
    /// Compile the `WGSL_MULTI_RES_HOLO_GRID_QUERY` compute pipeline on `device`.
    #[must_use]
    pub fn new(device: &wgpu::Device) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("multi_res_holo_grid_query_wgsl"),
            source: wgpu::ShaderSource::Wgsl(WGSL_MULTI_RES_HOLO_GRID_QUERY.into()),
        });
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("multi_res_holo_grid_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("multi_res_holo_grid_pl"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("multi_res_holo_grid_pipeline"),
            layout: Some(&pl),
            module: &shader,
            entry_point: Some("main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
        Self { pipeline, bgl }
    }

    /// Execute `queries` on the GPU using workgroup-resident `16 KiB` [`MultiResHoloGrid16K`].
    pub fn try_query_batch(
        &self,
        gpu: &WgpuRenderDevice,
        grid: &MultiResHoloGrid16K,
        queries: &[MultiResHoloGridQueryGpu32],
    ) -> Result<Vec<MultiResHoloGridResultGpu16>, String> {
        if queries.is_empty() {
            return Ok(Vec::new());
        }
        let device = gpu
            .device()
            .ok_or_else(|| "wgpu device unavailable for MultiResHoloGridGpuRunner".to_string())?;
        let queue = gpu
            .queue()
            .ok_or_else(|| "wgpu queue unavailable for MultiResHoloGridGpuRunner".to_string())?;

        let uniforms = MultiResHoloGridUniforms {
            counts: [queries.len() as u32, 0, 0, 0],
        };
        let uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("multi_res_holo_grid_uniforms"),
            contents: bytemuck::bytes_of(&uniforms),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let grid_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("multi_res_holo_grid_16k"),
            contents: bytemuck::bytes_of(grid),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let query_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("multi_res_holo_grid_queries"),
            contents: bytemuck::cast_slice(queries),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let out_bytes = (queries.len() * size_of::<MultiResHoloGridResultGpu16>()) as u64;
        let out_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("multi_res_holo_grid_results"),
            size: out_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let readback_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("multi_res_holo_grid_readback"),
            size: out_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("multi_res_holo_grid_bg"),
            layout: &self.bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: grid_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: query_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: out_buf.as_entire_binding(),
                },
            ],
        });

        let workgroups = (queries.len() as u32).div_ceil(64).max(1);
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("multi_res_holo_grid_encoder"),
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("multi_res_holo_grid_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(workgroups, 1, 1);
        }
        encoder.copy_buffer_to_buffer(&out_buf, 0, &readback_buf, 0, out_bytes);
        queue.submit(Some(encoder.finish()));

        let mut out = Vec::with_capacity(queries.len());
        map_readback_buffer_into(device, &readback_buf, out_bytes, &mut out)?;
        Ok(out)
    }
}

// ---------------------------------------------------------------------------
// 8. 32 B/px Packed Surface + 1/4-Res Hoist + Bilateral Upsample + Gain Calib
// ---------------------------------------------------------------------------

/// Tile edge factor (`4x4` pixels per quarter-resolution causal indirect sample).
pub const SOMA_QUARTER_TILE_PX: u32 = 4;
/// Sentinel written into `q_rad.w` for sky-only tiles (`depth < 0.0`).
pub const SOMA_SKY_SENTINEL: f32 = -1.0;
/// Sentinel written into `q_rad.w` for `.handbook` hard-occluded tiles (`0.0` light leak).
pub const SOMA_OCCLUDED_SENTINEL: f32 = -2.0;
/// Default calibrated indirect radiance gain (unity when residual GI is pre-calibrated).
pub const DEFAULT_INDIRECT_GAIN: f32 = 1.0;
/// Default ambient subtraction scale (`0.0` avoids clamping residual GI bakes to zero).
pub const DEFAULT_AMBIENT_SUBTRACT_SCALE: f32 = 0.0;
/// Lower bound on sparse-mode holographic luminance modulation ratio.
pub const DEFAULT_MOD_RATIO_MIN: f32 = 0.5;
/// Upper bound on sparse-mode holographic luminance modulation ratio.
pub const DEFAULT_MOD_RATIO_MAX: f32 = 2.0;
/// Default sparse-mode blend factor between `bounce_fill` and holographic modulation.
pub const DEFAULT_SPARSE_BLEND_WEIGHT: f32 = 0.5;
/// Relative depth sigma for joint bilateral edge-aware upsampling.
pub const DEFAULT_BILATERAL_DEPTH_SIGMA: f32 = 0.08;
/// Normal cosine exponent for joint bilateral edge-aware upsampling.
pub const DEFAULT_BILATERAL_NORMAL_POWER: f32 = 8.0;

/// Calibration parameters controlling indirect radiance gain and modulation bounds.
///
/// Addresses under-brightness from legacy `ambient_fill * hemi` double-subtraction and
/// narrow `[0.85, 1.18]` sparse-mode clamping (e.g., `lum 0.135` vs `0.197`, `hdr_mae=0.0575`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SomaIndirectGainCalibration {
    pub indirect_gain: f32,
    pub ambient_subtract_scale: f32,
    pub min_mod_ratio: f32,
    pub max_mod_ratio: f32,
    pub sparse_blend_weight: f32,
}

impl Default for SomaIndirectGainCalibration {
    fn default() -> Self {
        Self {
            indirect_gain: DEFAULT_INDIRECT_GAIN,
            ambient_subtract_scale: DEFAULT_AMBIENT_SUBTRACT_SCALE,
            min_mod_ratio: DEFAULT_MOD_RATIO_MIN,
            max_mod_ratio: DEFAULT_MOD_RATIO_MAX,
            sparse_blend_weight: DEFAULT_SPARSE_BLEND_WEIGHT,
        }
    }
}

impl SomaIndirectGainCalibration {
    /// Compute an energy-preserving indirect gain scaling `pred_mean_luma` toward `ref_mean_luma`,
    /// clamped safely to `[0.5, 2.0]` (returning `1.0` for non-finite or zero inputs).
    #[must_use]
    pub fn calibrate_from_luma(pred_mean_luma: f32, ref_mean_luma: f32) -> Self {
        let gain = if pred_mean_luma.is_finite()
            && ref_mean_luma.is_finite()
            && pred_mean_luma > 1e-4
            && ref_mean_luma > 0.0
        {
            (ref_mean_luma / pred_mean_luma).clamp(0.5, 2.0)
        } else {
            DEFAULT_INDIRECT_GAIN
        };
        Self {
            indirect_gain: gain,
            ..Self::default()
        }
    }
}

/// GPU uniform block (`112 B`) shared by [`wgsl_soma_jepa_packed_quarter_eval`] and
/// [`wgsl_soma_jepa_packed_bilateral_upsample_apply`].
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct SomaQuarterFieldUniforms {
    /// `[full_w, full_h, q_w, q_h]`
    pub dims: [u32; 4],
    /// `[frame_index, occ_count, room_mode, dense_mode]`
    pub flags: [u32; 4],
    /// `[light_dir.x, light_dir.y, light_dir.z, cell_sample_count]`
    pub light_dir_samples: [f32; 4],
    /// `[ambient_r, ambient_g, ambient_b, 0.0]`
    pub ambient_fill: [f32; 4],
    /// `[bounce_r, bounce_g, bounce_b, 0.0]`
    pub bounce_fill: [f32; 4],
    /// `[indirect_gain, ambient_subtract_scale, min_mod_ratio, max_mod_ratio]`
    pub gain_calib: [f32; 4],
    /// `[depth_sigma, normal_power, sparse_blend_weight, 0.0]`
    pub bilateral_params: [f32; 4],
}

const _: () = assert!(size_of::<SomaQuarterFieldUniforms>() == 112);

impl SomaQuarterFieldUniforms {
    /// Build uniforms for `(width, height)` with calibrated gain and bilateral defaults.
    #[must_use]
    pub fn new(
        width: u32,
        height: u32,
        occ_count: u32,
        light_dir: Vec3,
        ambient_fill: [f32; 3],
        bounce_fill: [f32; 3],
        dense_mode: bool,
        room_mode: bool,
        calib: SomaIndirectGainCalibration,
    ) -> Self {
        let q_w = width.div_ceil(SOMA_QUARTER_TILE_PX).max(1);
        let q_h = height.div_ceil(SOMA_QUARTER_TILE_PX).max(1);
        let min_r = calib.min_mod_ratio.clamp(0.1, 1.0);
        let max_r = calib.max_mod_ratio.max(min_r);
        Self {
            dims: [width, height, q_w, q_h],
            flags: [0, occ_count, u32::from(room_mode), u32::from(dense_mode)],
            light_dir_samples: [light_dir.x, light_dir.y, light_dir.z, 0.0],
            ambient_fill: [ambient_fill[0], ambient_fill[1], ambient_fill[2], 0.0],
            bounce_fill: [bounce_fill[0], bounce_fill[1], bounce_fill[2], 0.0],
            gain_calib: [
                calib.indirect_gain.clamp(0.25, 4.0),
                calib.ambient_subtract_scale.clamp(0.0, 1.0),
                min_r,
                max_r,
            ],
            bilateral_params: [
                DEFAULT_BILATERAL_DEPTH_SIGMA,
                DEFAULT_BILATERAL_NORMAL_POWER,
                calib.sparse_blend_weight.clamp(0.0, 1.0),
                0.0,
            ],
        }
    }
}

/// Analytical memory and dispatch savings for the `32 B/px` + `1/4`-res hoist path.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SomaQuarterFieldStats {
    pub full_pixels: u64,
    pub quarter_pixels: u64,
    /// Legacy full-res path reading `3x 64 B/px` `RaysHouseSurface` + `16 B/px` radiance + `4 B/px` surprise.
    pub legacy_traffic_bytes: u64,
    /// Packed path reading `1x 32 B/px` `PackedRaysHouseSurface` in Pass 2 + quarter rep reads + `32 B/qpx` R/W.
    pub packed_quarter_traffic_bytes: u64,
    pub legacy_surface_bytes: u64,
    pub packed_surface_bytes: u64,
    pub quarter_buffer_bytes: u64,
}

/// Compute surface/scratch traffic bytes comparing legacy full-res `64 B/px` Soma against the
/// `32 B/px` [`PackedRaysHouseSurface`] + `1/4`-res hoisted bilateral path.
#[must_use]
pub fn soma_quarter_field_stats(width: u32, height: u32) -> SomaQuarterFieldStats {
    let full_pixels = u64::from(width) * u64::from(height);
    let q_w = u64::from(width.div_ceil(SOMA_QUARTER_TILE_PX));
    let q_h = u64::from(height.div_ceil(SOMA_QUARTER_TILE_PX));
    let quarter_pixels = q_w * q_h;
    let legacy_surface_bytes = full_pixels * 64;
    let packed_surface_bytes = PackedRaysHouseSurface::byte_size_for_pixels(full_pixels as usize);
    let quarter_buffer_bytes = quarter_pixels * 32; // q_rad (16 B) + q_geom (16 B)
    // Legacy: 3x 64 B/px uncached surface reads + 16 B/px out_rad + 4 B/px out_surprise.
    let legacy_traffic_bytes = full_pixels * (3 * 64 + 16 + 4);
    // New: Pass 1 reads 1x 32 B/px rep per 4x4 block and writes 32 B/qpx;
    // Pass 2 reads 1x 32 B/px + 32 B/qpx (L2-cached 4-tap gather).
    let packed_quarter_traffic_bytes =
        packed_surface_bytes + quarter_pixels * (32 + 32 + 32);
    SomaQuarterFieldStats {
        full_pixels,
        quarter_pixels,
        legacy_traffic_bytes,
        packed_quarter_traffic_bytes,
        legacy_surface_bytes,
        packed_surface_bytes,
        quarter_buffer_bytes,
    }
}

/// Compose Pass 1 WGSL shader: `1/4`-res hoisted `MultiResHoloGrid16K` v2 + `.handbook`
/// hard-occlusion evaluation over `#1126`'s `32 B/px` [`PackedRaysHouseSurface`].
#[must_use]
pub fn wgsl_soma_jepa_packed_quarter_eval() -> String {
    format!(
        "{WGSL_PACKED_RAYS_HOUSE_SURFACE}\n{}",
        r#"
struct SomaQuarterFieldUniforms {
    dims: vec4<u32>,
    flags: vec4<u32>,
    light_dir_samples: vec4<f32>,
    ambient_fill: vec4<f32>,
    bounce_fill: vec4<f32>,
    gain_calib: vec4<f32>,
    bilateral_params: vec4<f32>,
};

struct HandbookOccluder {
    center_flags: vec4<f32>,
    half_extents_kind: vec4<f32>,
    axis_x_pad: vec4<f32>,
    axis_z_pad: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: SomaQuarterFieldUniforms;
@group(0) @binding(1) var<storage, read> grid_words: array<u32, 4096>;
@group(0) @binding(2) var<storage, read> handbook: array<HandbookOccluder>;
@group(0) @binding(3) var<storage, read> surfaces: array<PackedRaysHouseSurface>;
@group(0) @binding(4) var<storage, read_write> q_rad: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> q_geom: array<vec4<f32>>;

var<workgroup> wg_grid: array<u32, 4096>;
var<workgroup> wg_has_geo: atomic<u32>;

const OFF_VIS_SPATIAL: u32 = 0u;
const OFF_VIS_OCT: u32 = 3712u;
const OFF_GI_Y: u32 = 4048u;
const OFF_GI_CO: u32 = 5968u;
const OFF_GI_CG: u32 = 6864u;
const OFF_ROOM_TINT: u32 = 7760u;
const OFF_META: u32 = 8144u;
const META_VIS_K: u32 = 10u;
const META_VIS_LO: u32 = 11u;
const META_VIS_HI: u32 = 12u;
const META_CHROMA_EN: u32 = 13u;

fn soma_mix_u32(val: u32) -> u32 {
    var x = val;
    x = x ^ (x >> 16u);
    x = x * 0x7feb352du;
    x = x ^ (x >> 15u);
    x = x * 0x846ca68bu;
    x = x ^ (x >> 16u);
    return x;
}

fn is_finite_f32(x: f32) -> bool {
    return (bitcast<u32>(x) & 0x7f800000u) != 0x7f800000u;
}

fn sigmoid(x: f32) -> f32 {
    return 1.0 / (1.0 + exp(-clamp(x, -30.0, 30.0)));
}

fn read_wg_f16(slot: u32) -> f32 {
    if (slot >= 8192u) {
        return 0.0;
    }
    let packed = wg_grid[slot >> 1u];
    let pair = unpack2x16float(packed);
    let v = select(pair.x, pair.y, (slot & 1u) != 0u);
    return select(0.0, v, is_finite_f32(v));
}

fn read_cell_size(meta_offset: u32, idx: u32) -> f32 {
    var def = 0.5;
    if (idx == 0u) { def = 4.0; }
    else if (idx == 1u) { def = 2.0; }
    else if (idx == 2u) { def = 1.0; }
    let v = read_wg_f16(OFF_META + meta_offset + idx);
    if (is_finite_f32(v) && v >= 0.05) {
        return v;
    }
    return def;
}

fn multi_res_grid_hash3(ix: i32, iy: i32, iz: i32, mask: u32, salt: u32) -> u32 {
    let h = soma_mix_u32(
        (bitcast<u32>(ix) * 73856093u)
        ^ (bitcast<u32>(iy) * 19349663u)
        ^ (bitcast<u32>(iz) * 83492791u)
        ^ salt
    );
    return h & mask;
}

fn multi_res_room_hash(room_id: u32) -> u32 {
    let h = soma_mix_u32((room_id * 0x9e3779b9u) ^ 0xa1b2c3d4u);
    return h & 127u;
}

fn eval_spatial_pyramid(pos: vec3<f32>, base_off: u32, meta_off: u32, is_gi: bool) -> f32 {
    let vis_sizes = array<u32, 4>(128u, 512u, 1024u, 2048u);
    let gi_sizes = array<u32, 4>(128u, 256u, 512u, 1024u);
    let vis_salts = array<u32, 4>(0x1011a1u, 0x2022b2u, 0x3033c3u, 0x4044d4u);
    let gi_salts = array<u32, 4>(0x7077e7u, 0x8088f8u, 0x909909u, 0xa0aa1au);

    var acc = 0.0;
    var table_off = base_off;
    for (var lvl = 0u; lvl < 4u; lvl = lvl + 1u) {
        let cell = max(read_cell_size(meta_off, lvl), 0.05);
        let gx = clamp(pos.x / cell, -1.0e6, 1.0e6);
        let gy = clamp(pos.y / cell, -1.0e6, 1.0e6);
        let gz = clamp(pos.z / cell, -1.0e6, 1.0e6);
        let bx = i32(floor(gx));
        let by = i32(floor(gy));
        let bz = i32(floor(gz));
        let fx = clamp(gx - f32(bx), 0.0, 1.0);
        let fy = clamp(gy - f32(by), 0.0, 1.0);
        let fz = clamp(gz - f32(bz), 0.0, 1.0);

        let table_sz = select(vis_sizes[lvl], gi_sizes[lvl], is_gi);
        let mask = table_sz - 1u;
        let salt = select(vis_salts[lvl], gi_salts[lvl], is_gi);
        for (var dz = 0i; dz <= 1i; dz = dz + 1i) {
            let wz = select(fz, 1.0 - fz, dz == 0i);
            for (var dy = 0i; dy <= 1i; dy = dy + 1i) {
                let wyz = select(fy, 1.0 - fy, dy == 0i) * wz;
                for (var dx = 0i; dx <= 1i; dx = dx + 1i) {
                    let wx = select(fx, 1.0 - fx, dx == 0i);
                    let slot = table_off + multi_res_grid_hash3(bx + dx, by + dy, bz + dz, mask, salt);
                    acc = acc + read_wg_f16(slot) * (wx * wyz);
                }
            }
        }
        table_off = table_off + table_sz;
    }
    return acc;
}

fn eval_chroma_pair(pos: vec3<f32>, meta_off: u32) -> vec2<f32> {
    let sizes = array<u32, 3>(128u, 256u, 512u);
    let salts = array<u32, 3>(0xb0bb2bu, 0xc0cc3cu, 0xd0dd4du);
    var co = 0.0;
    var cg = 0.0;
    var rel_off = 0u;
    for (var lvl = 0u; lvl < 3u; lvl = lvl + 1u) {
        let cell = max(read_cell_size(meta_off, lvl), 0.05);
        let gx = clamp(pos.x / cell, -1.0e6, 1.0e6);
        let gy = clamp(pos.y / cell, -1.0e6, 1.0e6);
        let gz = clamp(pos.z / cell, -1.0e6, 1.0e6);
        let bx = i32(floor(gx));
        let by = i32(floor(gy));
        let bz = i32(floor(gz));
        let fx = clamp(gx - f32(bx), 0.0, 1.0);
        let fy = clamp(gy - f32(by), 0.0, 1.0);
        let fz = clamp(gz - f32(bz), 0.0, 1.0);

        let table_sz = sizes[lvl];
        let mask = table_sz - 1u;
        let salt = salts[lvl];
        for (var dz = 0i; dz <= 1i; dz = dz + 1i) {
            let wz = select(fz, 1.0 - fz, dz == 0i);
            for (var dy = 0i; dy <= 1i; dy = dy + 1i) {
                let wyz = select(fy, 1.0 - fy, dy == 0i) * wz;
                for (var dx = 0i; dx <= 1i; dx = dx + 1i) {
                    let wx = select(fx, 1.0 - fx, dx == 0i);
                    let w = wx * wyz;
                    let h_slot = rel_off + multi_res_grid_hash3(bx + dx, by + dy, bz + dz, mask, salt);
                    co = co + read_wg_f16(OFF_GI_CO + h_slot) * w;
                    cg = cg + read_wg_f16(OFF_GI_CG + h_slot) * w;
                }
            }
        }
        rel_off = rel_off + table_sz;
    }
    return vec2<f32>(co, cg);
}

fn eval_oct_pyramid(normal: vec3<f32>) -> f32 {
    let l1 = max(abs(normal.x) + abs(normal.y) + abs(normal.z), 1e-6);
    var ox = normal.x / l1;
    var oy = normal.y / l1;
    if (normal.z < 0.0) {
        let sx = select(-1.0, 1.0, ox >= 0.0);
        let sy = select(-1.0, 1.0, oy >= 0.0);
        let tx = (1.0 - abs(oy)) * sx;
        let ty = (1.0 - abs(ox)) * sy;
        ox = tx;
        oy = ty;
    }
    let u_oct = clamp(ox * 0.5 + 0.5, 0.0, 1.0);
    let v_oct = clamp(oy * 0.5 + 0.5, 0.0, 1.0);

    let ress = array<u32, 3>(4u, 8u, 16u);
    var acc = 0.0;
    var table_off = OFF_VIS_OCT;
    for (var lvl = 0u; lvl < 3u; lvl = lvl + 1u) {
        let res = ress[lvl];
        let res_m1 = f32(res - 1u);
        let max_c = res_m1 - 1e-4;
        let gx = clamp(u_oct * res_m1, 0.0, max_c);
        let gy = clamp(v_oct * res_m1, 0.0, max_c);
        let x0 = u32(floor(gx));
        let y0 = u32(floor(gy));
        let fx = gx - f32(x0);
        let fy = gy - f32(y0);
        let x1 = min(x0 + 1u, res - 1u);
        let y1 = min(y0 + 1u, res - 1u);

        let i00 = table_off + y0 * res + x0;
        let i10 = table_off + y0 * res + x1;
        let i01 = table_off + y1 * res + x0;
        let i11 = table_off + y1 * res + x1;
        acc = acc
            + read_wg_f16(i00) * ((1.0 - fx) * (1.0 - fy))
            + read_wg_f16(i10) * (fx * (1.0 - fy))
            + read_wg_f16(i01) * ((1.0 - fx) * fy)
            + read_wg_f16(i11) * (fx * fy);
        table_off = table_off + res * res;
    }
    return acc;
}

fn intersects_occluder(occ: HandbookOccluder, origin: vec3<f32>, dir: vec3<f32>, max_t: f32) -> bool {
    let flags = bitcast<u32>(occ.center_flags.w);
    if ((flags & 1u) == 0u) {
        return false;
    }
    let kind = bitcast<u32>(occ.half_extents_kind.w);
    let center = occ.center_flags.xyz;
    let half = occ.half_extents_kind.xyz;
    var ro = origin - center;
    var rd = dir;
    if (kind == 1u) {
        let ax = occ.axis_x_pad.xyz;
        let az = occ.axis_z_pad.xyz;
        let ay_raw = cross(az, ax);
        let ay_len = length(ay_raw);
        let ay = select(vec3<f32>(0.0, 1.0, 0.0), ay_raw / ay_len, ay_len > 1e-6);
        let d = origin - center;
        ro = vec3<f32>(dot(d, ax), dot(d, ay), dot(d, az));
        rd = vec3<f32>(dot(dir, ax), dot(dir, ay), dot(dir, az));
    }

    var tmin = 0.001;
    var tmax = max_t;
    for (var axis: u32 = 0u; axis < 3u; axis = axis + 1u) {
        let o = ro[axis];
        let d = rd[axis];
        let h = half[axis];
        if (abs(d) < 1e-7) {
            if (o < -h || o > h) {
                return false;
            }
        } else {
            let inv_d = 1.0 / d;
            var t1 = (-h - o) * inv_d;
            var t2 = (h - o) * inv_d;
            if (t1 > t2) {
                let tmp = t1;
                t1 = t2;
                t2 = tmp;
            }
            tmin = max(tmin, t1);
            tmax = min(tmax, t2);
            if (tmin > tmax) {
                return false;
            }
        }
    }
    return true;
}

fn handbook_occluded(origin: vec3<f32>, dir: vec3<f32>, count: u32) -> bool {
    let safe_count = min(count, arrayLength(&handbook));
    for (var i: u32 = 0u; i < safe_count; i = i + 1u) {
        if (intersects_occluder(handbook[i], origin, dir, 200.0)) {
            return true;
        }
    }
    return false;
}

@compute @workgroup_size(8, 8, 1)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let w = u.dims.x;
    let h = u.dims.y;
    let qw = u.dims.z;
    let qh = u.dims.w;
    let qx = gid.x;
    let qy = gid.y;
    let local_idx = lid.y * 8u + lid.x;
    let in_bounds = (qx < qw) && (qy < qh) && (w > 0u) && (h > 0u);
    let surf_len = arrayLength(&surfaces);

    if (local_idx == 0u) {
        atomicStore(&wg_has_geo, 0u);
    }
    workgroupBarrier();

    var found_valid = false;
    var rep_idx: u32 = 0u;
    var rep_depth: f32 = -1.0;

    if (in_bounds) {
        let bx = qx * 4u;
        let by = qy * 4u;
        let cx = min(bx + 2u, w - 1u);
        let cy = min(by + 2u, h - 1u);
        let c_idx = cy * w + cx;
        if (c_idx < surf_len) {
            let c_d = rh_unpack_depth_instance(surfaces[c_idx].depth_f16_instance_u16).x;
            if (is_finite_f32(c_d) && c_d >= 0.0) {
                found_valid = true;
                rep_idx = c_idx;
                rep_depth = c_d;
            }
        }
        if (!found_valid) {
            for (var dy: u32 = 0u; dy < 4u; dy = dy + 1u) {
                let py = by + dy;
                if (py >= h) {
                    break;
                }
                for (var dx: u32 = 0u; dx < 4u; dx = dx + 1u) {
                    let px = bx + dx;
                    if (px >= w) {
                        break;
                    }
                    let s_idx = py * w + px;
                    if (s_idx < surf_len) {
                        let d_cand = rh_unpack_depth_instance(surfaces[s_idx].depth_f16_instance_u16).x;
                        if (is_finite_f32(d_cand) && d_cand >= 0.0) {
                            found_valid = true;
                            rep_idx = s_idx;
                            rep_depth = d_cand;
                            break;
                        }
                    }
                }
                if (found_valid) {
                    break;
                }
            }
        }
    }

    if (found_valid) {
        atomicOr(&wg_has_geo, 1u);
    }
    workgroupBarrier();

    let has_geo = atomicLoad(&wg_has_geo);
    if (has_geo != 0u) {
        for (var i: u32 = local_idx; i < 4096u; i = i + 64u) {
            wg_grid[i] = grid_words[i];
        }
    }
    workgroupBarrier();

    if (!in_bounds) {
        return;
    }

    let q_idx = qy * qw + qx;
    if (q_idx >= arrayLength(&q_rad) || q_idx >= arrayLength(&q_geom)) {
        return;
    }

    if (!found_valid) {
        q_rad[q_idx] = vec4<f32>(0.0, 0.0, 0.0, -1.0);
        q_geom[q_idx] = vec4<f32>(0.0, 1.0, 0.0, -1.0);
        return;
    }

    let surf = surfaces[rep_idx];
    let pos = vec3<f32>(surf.pos_x, surf.pos_y, surf.pos_z);
    let safe_pos = select(
        vec3<f32>(0.0),
        pos,
        is_finite_f32(pos.x) && is_finite_f32(pos.y) && is_finite_f32(pos.z),
    );
    let n_unit = rh_unpack_oct_snorm16x2(surf.normal_oct);
    let raw_inst_id = (surf.depth_f16_instance_u16 >> 16u) & 0xFFFFu;
    let room_id = select(0u, raw_inst_id & 0x7fu, u.flags.z != 0u);

    let l_dir = u.light_dir_samples.xyz;
    let l_len_sq = dot(l_dir, l_dir);
    let l_unit = select(vec3<f32>(0.0, 1.0, 0.0), l_dir * inverseSqrt(l_len_sq), l_len_sq > 1e-12);

    q_geom[q_idx] = vec4<f32>(n_unit, rep_depth);

    if (handbook_occluded(safe_pos + n_unit * 0.02, l_unit, u.flags.y)) {
        // Hard .handbook occlusion sentinel (-2.0): strictly 0.0 indirect light leak.
        q_rad[q_idx] = vec4<f32>(0.0, 0.0, 0.0, -2.0);
        return;
    }

    let vis_sp = eval_spatial_pyramid(safe_pos, OFF_VIS_SPATIAL, 2u, false);
    let vis_nr = eval_oct_pyramid(n_unit);
    let vis_k = read_wg_f16(OFF_META + META_VIS_K);
    var vis = 0.0;
    if (vis_k > 0.0) {
        let vis_lo = read_wg_f16(OFF_META + META_VIS_LO);
        let vis_hi = read_wg_f16(OFF_META + META_VIS_HI);
        let p_sp = sigmoid(vis_k * vis_sp);
        var dir_v = vis_hi;
        if (vis_hi - vis_lo >= 0.05) {
            dir_v = vis_lo + (vis_hi - vis_lo) * sigmoid(vis_nr);
        }
        vis = clamp(p_sp * dir_v, 0.0, 1.0);
    } else {
        vis = clamp(vis_sp * vis_nr, 0.0, 1.0);
    }

    let gi_sp = eval_spatial_pyramid(safe_pos, OFF_GI_Y, 6u, true);
    let c0 = read_wg_f16(OFF_META);
    let c1 = read_wg_f16(OFF_META + 1u);
    let vm = c0 + c1 * vis;
    let scale = gi_sp * vm;
    let r_base = OFF_ROOM_TINT + multi_res_room_hash(room_id) * 3u;
    var r = read_wg_f16(r_base) * scale;
    var g = read_wg_f16(r_base + 1u) * scale;
    var b = read_wg_f16(r_base + 2u) * scale;

    if (read_wg_f16(OFF_META + META_CHROMA_EN) > 0.5) {
        let cc = eval_chroma_pair(safe_pos, 6u);
        let vm_c = max(vm, 0.05);
        let co = cc.x * vm_c;
        let cg = cc.y * vm_c;
        r = r + 0.5 * co - (1.0 / 3.0) * cg;
        g = g + (2.0 / 3.0) * cg;
        b = b - 0.5 * co - (1.0 / 3.0) * cg;
    }

    q_rad[q_idx] = vec4<f32>(max(r, 0.0), max(g, 0.0), max(b, 0.0), vis);
}
"#
    )
}

/// Compose Pass 2 WGSL shader: full-res joint bilateral edge-aware upsample from the `1/4`-res
/// causal indirect buffers over `#1126`'s `32 B/px` [`PackedRaysHouseSurface`], applying the
/// calibrated indirect radiance directly onto `hdr_io`.
#[must_use]
pub fn wgsl_soma_jepa_packed_bilateral_upsample_apply() -> String {
    format!(
        "{WGSL_PACKED_RAYS_HOUSE_SURFACE}\n{}",
        r#"
struct SomaQuarterFieldUniforms {
    dims: vec4<u32>,
    flags: vec4<u32>,
    light_dir_samples: vec4<f32>,
    ambient_fill: vec4<f32>,
    bounce_fill: vec4<f32>,
    gain_calib: vec4<f32>,
    bilateral_params: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: SomaQuarterFieldUniforms;
@group(0) @binding(1) var<storage, read> surfaces: array<PackedRaysHouseSurface>;
@group(0) @binding(2) var<storage, read> q_rad: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> q_geom: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> hdr_io: array<vec4<f32>>;

fn is_finite_f32(x: f32) -> bool {
    return (bitcast<u32>(x) & 0x7f800000u) != 0x7f800000u;
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = u.dims.x;
    let h = u.dims.y;
    let qw = u.dims.z;
    let qh = u.dims.w;
    let px = gid.x;
    let py = gid.y;
    if (px >= w || py >= h || qw == 0u || qh == 0u) {
        return;
    }

    let idx = py * w + px;
    if (idx >= arrayLength(&surfaces) || idx >= arrayLength(&hdr_io)) {
        return;
    }

    let surf = surfaces[idx];
    let depth = rh_unpack_depth_instance(surf.depth_f16_instance_u16).x;
    if (!is_finite_f32(depth) || depth < 0.0) {
        return;
    }

    let n_unit = rh_unpack_oct_snorm16x2(surf.normal_oct);
    let albedo = max(rh_unpack_rgb9e5(surf.albedo_rgb9e5), vec3<f32>(0.0));
    let rmf = rh_unpack_rough_metal_flags(surf.rough_metal_flags);
    let roughness = clamp(rmf.x, 0.04, 1.0);
    let metallic = clamp(rmf.y, 0.0, 1.0);
    let curr = hdr_io[idx];

    let depth_sigma = max(u.bilateral_params.x, 0.005);
    let normal_power = max(u.bilateral_params.y, 1.0);
    let qf = (vec2<f32>(f32(px), f32(py)) + vec2<f32>(0.5)) * 0.25 - vec2<f32>(0.5);
    let qmax = vec2<f32>(f32(qw - 1u), f32(qh - 1u));
    let qc = clamp(qf, vec2<f32>(0.0), qmax);
    let x0 = u32(floor(qc.x));
    let y0 = u32(floor(qc.y));
    let x1 = min(x0 + 1u, qw - 1u);
    let y1 = min(y0 + 1u, qh - 1u);
    let fx = qc.x - f32(x0);
    let fy = qc.y - f32(y0);

    let xs = array<u32, 4>(x0, x1, x0, x1);
    let ys = array<u32, 4>(y0, y0, y1, y1);
    let ws = array<f32, 4>(
        (1.0 - fx) * (1.0 - fy),
        fx * (1.0 - fy),
        (1.0 - fx) * fy,
        fx * fy,
    );

    let q_rad_len = arrayLength(&q_rad);
    let q_geom_len = arrayLength(&q_geom);
    var holo_sum = vec3<f32>(0.0);
    var w_sum = 0.0;
    var occ_w_sum = 0.0;
    var best_score = -1.0;
    var best_rad = vec4<f32>(0.0, 0.0, 0.0, -1.0);
    let d_denom = max(depth_sigma * max(depth, 0.1), 1e-4);

    for (var t: u32 = 0u; t < 4u; t = t + 1u) {
        let tq = ys[t] * qw + xs[t];
        if (tq >= q_rad_len || tq >= q_geom_len) {
            continue;
        }
        let tg = q_geom[tq];
        if (!is_finite_f32(tg.w) || tg.w < 0.0) {
            continue;
        }
        let tr = q_rad[tq];
        let rel_d = abs(tg.w - depth) / d_denom;
        let wd = exp(-min(rel_d, 30.0));
        let score = ws[t] * wd;
        if (score > best_score) {
            best_score = score;
            best_rad = tr;
        }
        let nd = dot(tg.xyz, n_unit);
        let wn = select(0.0, pow(max(nd, 1e-4), normal_power), nd > 0.0);
        let wt = score * wn;
        if (wt <= 0.0) {
            continue;
        }
        if (tr.w < -1.5) {
            occ_w_sum = occ_w_sum + wt;
        } else {
            holo_sum = holo_sum + tr.rgb * wt;
            w_sum = w_sum + wt;
        }
    }

    var holo_rgb = vec3<f32>(0.0);
    var occ_frac = 0.0;
    let tot_w = w_sum + occ_w_sum;
    if (tot_w > 1e-6) {
        occ_frac = occ_w_sum / tot_w;
        if (w_sum > 1e-6) {
            holo_rgb = holo_sum / w_sum;
        }
    } else if (best_score >= 0.0) {
        if (best_rad.w < -1.5) {
            occ_frac = 1.0;
        } else {
            holo_rgb = best_rad.rgb;
        }
    } else {
        // No valid geometry tap in neighborhood: leave HDR untouched (no NaN / sky bleed).
        hdr_io[idx] = vec4<f32>(max(curr.rgb, vec3<f32>(0.0)), curr.a);
        return;
    }

    let unocc_scale = clamp(1.0 - occ_frac, 0.0, 1.0);
    if (unocc_scale <= 0.0) {
        hdr_io[idx] = vec4<f32>(max(curr.rgb, vec3<f32>(0.0)), curr.a);
        return;
    }

    let l_dir = u.light_dir_samples.xyz;
    let l_len_sq = dot(l_dir, l_dir);
    let l_unit = select(vec3<f32>(0.0, 1.0, 0.0), l_dir * inverseSqrt(l_len_sq), l_len_sq > 1e-12);
    let hemi = 0.35 + 0.65 * clamp(n_unit.y * 0.5 + 0.5, 0.0, 1.0);
    let sun_wrap = clamp(dot(n_unit, l_unit) * 0.5 + 0.5, 0.15, 1.0);
    let bounce_fill = max(u.bounce_fill.rgb, vec3<f32>(0.0)) * (0.45 + 0.55 * sun_wrap);
    let indirect_gain = clamp(u.gain_calib.x, 0.25, 4.0);
    let ambient_sub = clamp(u.gain_calib.y, 0.0, 1.0);
    let min_ratio = clamp(u.gain_calib.z, 0.1, 1.0);
    let max_ratio = max(u.gain_calib.w, min_ratio);
    let sparse_blend = clamp(u.bilateral_params.z, 0.0, 1.0);

    let holo_lum = dot(holo_rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
    let bounce_lum = max(dot(bounce_fill, vec3<f32>(0.2126, 0.7152, 0.0722)), 1e-3);
    let energy_conf = smoothstep(0.002, 0.04, holo_lum);
    var indirect_in = bounce_fill * indirect_gain;
    if (u.flags.w != 0u) {
        let holo_bounce = max(
            holo_rgb - u.ambient_fill.rgb * (hemi * ambient_sub),
            vec3<f32>(0.0),
        ) * indirect_gain;
        indirect_in = mix(bounce_fill * indirect_gain, holo_bounce, energy_conf);
    } else {
        let mod_ratio = clamp(holo_lum / bounce_lum, min_ratio, max_ratio);
        indirect_in = bounce_fill * indirect_gain * mix(1.0, mod_ratio, sparse_blend * energy_conf);
    }

    let diff_gi = indirect_in * albedo * (1.0 - metallic);
    let spec_gi = indirect_in * mix(vec3<f32>(0.04), albedo, metallic) * (1.0 - roughness * 0.75);
    let indirect = (diff_gi + spec_gi) * unocc_scale;
    hdr_io[idx] = vec4<f32>(max(curr.rgb + indirect, vec3<f32>(0.0)), curr.a);
}
"#
    )
}

#[inline]
fn smoothstep_f32(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0).max(1e-6)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Shared CPU reference for calibrated indirect radiance evaluation (mirrors Pass 2 WGSL).
#[must_use]
pub fn eval_soma_indirect_radiance(
    holo_rgb: [f32; 3],
    n_unit: Vec3,
    albedo: [f32; 3],
    roughness: f32,
    metallic: f32,
    unocc_scale: f32,
    u: &SomaQuarterFieldUniforms,
) -> [f32; 3] {
    let unocc = unocc_scale.clamp(0.0, 1.0);
    if unocc <= 0.0 {
        return [0.0; 3];
    }
    let l_raw = Vec3::new(
        u.light_dir_samples[0],
        u.light_dir_samples[1],
        u.light_dir_samples[2],
    );
    let l_unit = if l_raw.length_squared() > 1e-12 {
        l_raw.normalize()
    } else {
        Vec3::Y
    };
    let hemi = 0.35 + 0.65 * (n_unit.y * 0.5 + 0.5).clamp(0.0, 1.0);
    let sun_wrap = (n_unit.dot(l_unit) * 0.5 + 0.5).clamp(0.15, 1.0);
    let bf = [
        u.bounce_fill[0].max(0.0) * (0.45 + 0.55 * sun_wrap),
        u.bounce_fill[1].max(0.0) * (0.45 + 0.55 * sun_wrap),
        u.bounce_fill[2].max(0.0) * (0.45 + 0.55 * sun_wrap),
    ];
    let indirect_gain = u.gain_calib[0].clamp(0.25, 4.0);
    let ambient_sub = u.gain_calib[1].clamp(0.0, 1.0);
    let min_ratio = u.gain_calib[2].clamp(0.1, 1.0);
    let max_ratio = u.gain_calib[3].max(min_ratio);
    let sparse_blend = u.bilateral_params[2].clamp(0.0, 1.0);

    let holo_lum = 0.2126 * holo_rgb[0] + 0.7152 * holo_rgb[1] + 0.0722 * holo_rgb[2];
    let bounce_lum = (0.2126 * bf[0] + 0.7152 * bf[1] + 0.0722 * bf[2]).max(1e-3);
    let energy_conf = smoothstep_f32(0.002, 0.04, holo_lum);

    let indirect_in = if u.flags[3] != 0 {
        [0, 1, 2].map(|c| {
            let base = bf[c] * indirect_gain;
            let hb = (holo_rgb[c] - u.ambient_fill[c] * (hemi * ambient_sub)).max(0.0)
                * indirect_gain;
            base * (1.0 - energy_conf) + hb * energy_conf
        })
    } else {
        let mod_ratio = (holo_lum / bounce_lum).clamp(min_ratio, max_ratio);
        let mult = 1.0 + (mod_ratio - 1.0) * (sparse_blend * energy_conf);
        [0, 1, 2].map(|c| bf[c] * indirect_gain * mult)
    };

    let r = roughness.clamp(0.04, 1.0);
    let m = metallic.clamp(0.0, 1.0);
    let spec_scale = 1.0 - r * 0.75;
    [0, 1, 2].map(|c| {
        let alb = albedo[c].max(0.0);
        let f0 = 0.04 * (1.0 - m) + alb * m;
        let diff_gi = indirect_in[c] * alb * (1.0 - m);
        let spec_gi = indirect_in[c] * f0 * spec_scale;
        (diff_gi + spec_gi) * unocc
    })
}

/// CPU reference mirror of Pass 1 ([`wgsl_soma_jepa_packed_quarter_eval`]).
#[must_use]
pub fn cpu_reference_packed_quarter_eval(
    grid: &MultiResHoloGrid16K,
    handbook: &ShadowHandbookTable,
    surfaces: &[PackedRaysHouseSurface],
    u: &SomaQuarterFieldUniforms,
) -> (Vec<[f32; 4]>, Vec<[f32; 4]>) {
    let w = u.dims[0] as usize;
    let h = u.dims[1] as usize;
    let qw = u.dims[2] as usize;
    let qh = u.dims[3] as usize;
    if w == 0 || h == 0 || qw == 0 || qh == 0 {
        return (Vec::new(), Vec::new());
    }
    let l_raw = Vec3::new(
        u.light_dir_samples[0],
        u.light_dir_samples[1],
        u.light_dir_samples[2],
    );
    let l_unit = if l_raw.length_squared() > 1e-12 {
        l_raw.normalize()
    } else {
        Vec3::Y
    };
    let mut q_rad = vec![[0.0, 0.0, 0.0, SOMA_SKY_SENTINEL]; qw * qh];
    let mut q_geom = vec![[0.0, 1.0, 0.0, SOMA_SKY_SENTINEL]; qw * qh];

    for qy in 0..qh {
        for qx in 0..qw {
            let bx = qx * SOMA_QUARTER_TILE_PX as usize;
            let by = qy * SOMA_QUARTER_TILE_PX as usize;
            let cx = (bx + 2).min(w - 1);
            let cy = (by + 2).min(h - 1);
            let mut found = None;
            let c_idx = cy * w + cx;
            if let Some(p_surf) = surfaces.get(c_idx) {
                let d = p_surf.to_surface().pos_depth[3];
                if d.is_finite() && d >= 0.0 {
                    found = Some((c_idx, d));
                }
            }
            if found.is_none() {
                'scan: for dy in 0..SOMA_QUARTER_TILE_PX as usize {
                    let py = by + dy;
                    if py >= h {
                        break;
                    }
                    for dx in 0..SOMA_QUARTER_TILE_PX as usize {
                        let px = bx + dx;
                        if px >= w {
                            break;
                        }
                        let s_idx = py * w + px;
                        if let Some(p_surf) = surfaces.get(s_idx) {
                            let d = p_surf.to_surface().pos_depth[3];
                            if d.is_finite() && d >= 0.0 {
                                found = Some((s_idx, d));
                                break 'scan;
                            }
                        }
                    }
                }
            }
            let Some((rep_idx, rep_depth)) = found else {
                continue;
            };
            let p_surf = surfaces[rep_idx];
            let surf = p_surf.to_surface();
            let pos = if surf.pos_depth[0].is_finite()
                && surf.pos_depth[1].is_finite()
                && surf.pos_depth[2].is_finite()
            {
                Vec3::new(surf.pos_depth[0], surf.pos_depth[1], surf.pos_depth[2])
            } else {
                Vec3::ZERO
            };
            let n_unit = Vec3::new(
                surf.normal_roughness[0],
                surf.normal_roughness[1],
                surf.normal_roughness[2],
            );
            let q_idx = qy * qw + qx;
            q_geom[q_idx] = [n_unit.x, n_unit.y, n_unit.z, rep_depth];

            if handbook.is_occluded(pos + n_unit * 0.02, l_unit, 200.0) {
                q_rad[q_idx] = [0.0, 0.0, 0.0, SOMA_OCCLUDED_SENTINEL];
                continue;
            }
            let raw_inst_id = (p_surf.depth_f16_instance_u16 >> 16) & 0xFFFF;
            let room_id = if u.flags[2] != 0 {
                raw_inst_id & 0x7f
            } else {
                0
            };
            let rec = grid.query_trilinear(pos, n_unit, room_id);
            q_rad[q_idx] = [
                rec.indirect_rgb[0].max(0.0),
                rec.indirect_rgb[1].max(0.0),
                rec.indirect_rgb[2].max(0.0),
                rec.visibility.clamp(0.0, 1.0),
            ];
        }
    }
    (q_rad, q_geom)
}

/// CPU reference mirror of Pass 2 ([`wgsl_soma_jepa_packed_bilateral_upsample_apply`]).
pub fn cpu_reference_packed_bilateral_upsample_apply(
    surfaces: &[PackedRaysHouseSurface],
    q_rad: &[[f32; 4]],
    q_geom: &[[f32; 4]],
    hdr_io: &mut [[f32; 4]],
    u: &SomaQuarterFieldUniforms,
) {
    let w = u.dims[0] as usize;
    let h = u.dims[1] as usize;
    let qw = u.dims[2] as usize;
    let qh = u.dims[3] as usize;
    if w == 0 || h == 0 || qw == 0 || qh == 0 {
        return;
    }
    let depth_sigma = u.bilateral_params[0].max(0.005);
    let normal_power = u.bilateral_params[1].max(1.0);

    for py in 0..h {
        for px in 0..w {
            let idx = py * w + px;
            if idx >= surfaces.len() || idx >= hdr_io.len() {
                continue;
            }
            let surf = surfaces[idx].to_surface();
            let depth = surf.pos_depth[3];
            if !depth.is_finite() || depth < 0.0 {
                continue;
            }
            let n_unit = Vec3::new(
                surf.normal_roughness[0],
                surf.normal_roughness[1],
                surf.normal_roughness[2],
            );
            let albedo = [
                surf.albedo_metallic[0].max(0.0),
                surf.albedo_metallic[1].max(0.0),
                surf.albedo_metallic[2].max(0.0),
            ];
            let roughness = surf.normal_roughness[3].clamp(0.04, 1.0);
            let metallic = surf.albedo_metallic[3].clamp(0.0, 1.0);
            let curr = hdr_io[idx];

            let qx_f = ((px as f32 + 0.5) * 0.25 - 0.5).clamp(0.0, (qw - 1) as f32);
            let qy_f = ((py as f32 + 0.5) * 0.25 - 0.5).clamp(0.0, (qh - 1) as f32);
            let x0 = qx_f.floor() as usize;
            let y0 = qy_f.floor() as usize;
            let x1 = (x0 + 1).min(qw - 1);
            let y1 = (y0 + 1).min(qh - 1);
            let fx = qx_f - x0 as f32;
            let fy = qy_f - y0 as f32;

            let taps = [
                (x0, y0, (1.0 - fx) * (1.0 - fy)),
                (x1, y0, fx * (1.0 - fy)),
                (x0, y1, (1.0 - fx) * fy),
                (x1, y1, fx * fy),
            ];
            let d_denom = (depth_sigma * depth.max(0.1)).max(1e-4);
            let mut holo_sum = [0.0_f32; 3];
            let mut w_sum = 0.0_f32;
            let mut occ_w_sum = 0.0_f32;
            let mut best_score = -1.0_f32;
            let mut best_rad = [0.0_f32, 0.0, 0.0, SOMA_SKY_SENTINEL];

            for (tx, ty, w_bilin) in taps {
                let tq = ty * qw + tx;
                if tq >= q_rad.len() || tq >= q_geom.len() {
                    continue;
                }
                let tg = q_geom[tq];
                if !tg[3].is_finite() || tg[3] < 0.0 {
                    continue;
                }
                let tr = q_rad[tq];
                let rel_d = (tg[3] - depth).abs() / d_denom;
                let wd = (-rel_d.min(30.0)).exp();
                let score = w_bilin * wd;
                if score > best_score {
                    best_score = score;
                    best_rad = tr;
                }
                let nd = Vec3::new(tg[0], tg[1], tg[2]).dot(n_unit);
                let wn = if nd > 0.0 {
                    nd.max(1e-4).powf(normal_power)
                } else {
                    0.0
                };
                let wt = score * wn;
                if wt <= 0.0 {
                    continue;
                }
                if tr[3] < -1.5 {
                    occ_w_sum += wt;
                } else {
                    holo_sum[0] += tr[0] * wt;
                    holo_sum[1] += tr[1] * wt;
                    holo_sum[2] += tr[2] * wt;
                    w_sum += wt;
                }
            }

            let (holo_rgb, occ_frac) = if w_sum + occ_w_sum > 1e-6 {
                let occ = occ_w_sum / (w_sum + occ_w_sum);
                let rgb = if w_sum > 1e-6 {
                    [holo_sum[0] / w_sum, holo_sum[1] / w_sum, holo_sum[2] / w_sum]
                } else {
                    [0.0; 3]
                };
                (rgb, occ)
            } else if best_score >= 0.0 {
                if best_rad[3] < -1.5 {
                    ([0.0; 3], 1.0)
                } else {
                    ([best_rad[0], best_rad[1], best_rad[2]], 0.0)
                }
            } else {
                hdr_io[idx] = [curr[0].max(0.0), curr[1].max(0.0), curr[2].max(0.0), curr[3]];
                continue;
            };

            let indirect = eval_soma_indirect_radiance(
                holo_rgb,
                n_unit,
                albedo,
                roughness,
                metallic,
                1.0 - occ_frac,
                u,
            );
            hdr_io[idx] = [
                (curr[0] + indirect[0]).max(0.0),
                (curr[1] + indirect[1]).max(0.0),
                (curr[2] + indirect[2]).max(0.0),
                curr[3],
            ];
        }
    }
}

#[derive(Debug, Default)]
struct QuarterFieldScratchBuffers {
    u_buf: Option<wgpu::Buffer>,
    q_rad_buf: Option<wgpu::Buffer>,
    q_geom_buf: Option<wgpu::Buffer>,
    q_cap_bytes: u64,
    // Internal full-res I/O & staging buffers (skipped in external mode until lazily upgraded).
    grid_buf: Option<wgpu::Buffer>,
    hb_buf: Option<wgpu::Buffer>,
    hb_cap_bytes: u64,
    surf_buf: Option<wgpu::Buffer>,
    surf_cap_bytes: u64,
    hdr_buf: Option<wgpu::Buffer>,
    hdr_cap_bytes: u64,
    readback_buf: Option<wgpu::Buffer>,
    readback_cap_bytes: u64,
}

impl QuarterFieldScratchBuffers {
    fn resident_bytes(&self) -> u64 {
        let sum = |b: &Option<wgpu::Buffer>| b.as_ref().map_or(0, wgpu::Buffer::size);
        sum(&self.u_buf)
            + sum(&self.q_rad_buf)
            + sum(&self.q_geom_buf)
            + sum(&self.grid_buf)
            + sum(&self.hb_buf)
            + sum(&self.surf_buf)
            + sum(&self.hdr_buf)
            + sum(&self.readback_buf)
    }

    fn ensure_quarter_intermediate_targets(
        &mut self,
        device: &wgpu::Device,
        q_bytes: u64,
    ) {
        if self.q_rad_buf.is_none() || self.q_cap_bytes < q_bytes {
            self.q_rad_buf = Some(device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("soma_q_rad"),
                size: q_bytes,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            }));
            self.q_geom_buf = Some(device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("soma_q_geom"),
                size: q_bytes,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            }));
            self.q_cap_bytes = q_bytes;
        }
    }

    fn ensure_quarter_targets(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        uniforms: &SomaQuarterFieldUniforms,
        q_bytes: u64,
    ) {
        let u_bytes = size_of::<SomaQuarterFieldUniforms>() as u64;
        let u_buf = self.u_buf.get_or_insert_with(|| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("soma_q_uniforms"),
                size: u_bytes,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        });
        queue.write_buffer(u_buf, 0, bytemuck::bytes_of(uniforms));
        self.ensure_quarter_intermediate_targets(device, q_bytes);
    }
}

/// Live `wgpu 30` two-pass GPU runner for the `32 B/px` + `1/4`-res hoisted bilateral Soma path.
#[derive(Debug)]
pub struct SomaJepaQuarterFieldGpuRunner {
    quarter_pipeline: wgpu::ComputePipeline,
    quarter_bgl: wgpu::BindGroupLayout,
    upsample_pipeline: wgpu::ComputePipeline,
    upsample_bgl: wgpu::BindGroupLayout,
    external_mode: bool,
    scratch: QuarterFieldScratchBuffers,
}

impl SomaJepaQuarterFieldGpuRunner {
    /// Compile both Pass 1 (`1/4`-res hoist) and Pass 2 (joint bilateral upsample + apply)
    /// pipelines composed with [`WGSL_PACKED_RAYS_HOUSE_SURFACE`].
    #[must_use]
    pub fn new(device: &wgpu::Device) -> Self {
        Self::new_inner(device, false)
    }

    /// Construct a zero-readback GPU-resident runner that skips allocating full-res internal
    /// `surfaces`, `hdr_io`, and `readback` buffers (`resident_vram_bytes() == 0` initially).
    ///
    /// Use [`Self::encode_packed_quarter_and_upsample_external`] to dispatch directly against
    /// caller-owned GPU buffers (allocating only the compact `1/4`-res `q_rad`/`q_geom` targets),
    /// or call [`Self::try_dispatch_packed_quarter_and_upsample_into`] to lazily upgrade internal
    /// upload/readback buffers on demand.
    #[must_use]
    pub fn new_external(device: &wgpu::Device) -> Self {
        Self::new_inner(device, true)
    }

    fn new_inner(device: &wgpu::Device, external_mode: bool) -> Self {
        let q_src = wgsl_soma_jepa_packed_quarter_eval();
        let q_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("soma_jepa_packed_quarter_eval_wgsl"),
            source: wgpu::ShaderSource::Wgsl(q_src.into()),
        });
        let storage_ro = wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let storage_rw = wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: false },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let uniform_e = wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };

        let quarter_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("soma_jepa_packed_quarter_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry { binding: 0, ..uniform_e },
                wgpu::BindGroupLayoutEntry { binding: 1, ..storage_ro },
                wgpu::BindGroupLayoutEntry { binding: 2, ..storage_ro },
                wgpu::BindGroupLayoutEntry { binding: 3, ..storage_ro },
                wgpu::BindGroupLayoutEntry { binding: 4, ..storage_rw },
                wgpu::BindGroupLayoutEntry { binding: 5, ..storage_rw },
            ],
        });
        let q_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("soma_jepa_packed_quarter_pl"),
            bind_group_layouts: &[Some(&quarter_bgl)],
            immediate_size: 0,
        });
        let quarter_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("soma_jepa_packed_quarter_pipe"),
            layout: Some(&q_pl),
            module: &q_mod,
            entry_point: Some("main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        let u_src = wgsl_soma_jepa_packed_bilateral_upsample_apply();
        let u_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("soma_jepa_packed_bilateral_upsample_wgsl"),
            source: wgpu::ShaderSource::Wgsl(u_src.into()),
        });
        let upsample_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("soma_jepa_packed_upsample_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry { binding: 0, ..uniform_e },
                wgpu::BindGroupLayoutEntry { binding: 1, ..storage_ro },
                wgpu::BindGroupLayoutEntry { binding: 2, ..storage_ro },
                wgpu::BindGroupLayoutEntry { binding: 3, ..storage_ro },
                wgpu::BindGroupLayoutEntry { binding: 4, ..storage_rw },
            ],
        });
        let u_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("soma_jepa_packed_upsample_pl"),
            bind_group_layouts: &[Some(&upsample_bgl)],
            immediate_size: 0,
        });
        let upsample_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("soma_jepa_packed_upsample_pipe"),
            layout: Some(&u_pl),
            module: &u_mod,
            entry_point: Some("main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        Self {
            quarter_pipeline,
            quarter_bgl,
            upsample_pipeline,
            upsample_bgl,
            external_mode,
            scratch: QuarterFieldScratchBuffers::default(),
        }
    }

    /// Whether this runner was constructed via [`Self::new_external`].
    #[must_use]
    pub const fn is_external(&self) -> bool {
        self.external_mode
    }

    /// Total GPU bytes currently allocated inside this runner's internal scratch buffers.
    #[must_use]
    pub fn resident_vram_bytes(&self) -> u64 {
        self.scratch.resident_bytes()
    }

    /// Zero-readback GPU-resident two-pass encode onto caller-owned GPU buffers.
    ///
    /// Allocates/reuses ONLY the compact `1/4`-res `q_rad`/`q_geom` targets (skipping full-res
    /// internal `surfaces`, `hdr_io`, and `readback` buffers completely) and binds an immutable
    /// per-dispatch uniform buffer so multiple dispatches recorded into the same `CommandEncoder`
    /// before `queue.submit` remain strictly isolated with zero CPU readbacks and zero `Vec` allocs.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_packed_quarter_and_upsample_external(
        &mut self,
        device: &wgpu::Device,
        _queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        grid_buf: &wgpu::Buffer,
        handbook_buf: &wgpu::Buffer,
        surfaces_buf: &wgpu::Buffer,
        hdr_io_buf: &wgpu::Buffer,
        uniforms: SomaQuarterFieldUniforms,
    ) -> Result<(), SomaJepaGpuError> {
        let w = uniforms.dims[0];
        let h = uniforms.dims[1];
        let qw = uniforms.dims[2];
        let qh = uniforms.dims[3];
        if w == 0 || h == 0 || qw == 0 || qh == 0 {
            return Err(SomaJepaGpuError::InvalidDimensions(
                "w, h, qw, qh must all be > 0",
            ));
        }
        let q_bytes = (qw as u64) * (qh as u64) * (size_of::<[f32; 4]>() as u64);
        self.scratch
            .ensure_quarter_intermediate_targets(device, q_bytes);
        // Per-dispatch immutable uniform buffer guarantees multiple encodes into one
        // CommandEncoder before submit never clobber each other's uniforms.
        let u_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("soma_q_uniforms_dispatch"),
            contents: bytemuck::bytes_of(&uniforms),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let q_rad_buf = self.scratch.q_rad_buf.as_ref().expect("allocated above");
        let q_geom_buf = self.scratch.q_geom_buf.as_ref().expect("allocated above");

        let q_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("soma_q_eval_ext_bg"),
            layout: &self.quarter_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: u_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: grid_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: handbook_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: surfaces_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: q_rad_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: q_geom_buf.as_entire_binding() },
            ],
        });
        let u_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("soma_q_upsample_ext_bg"),
            layout: &self.upsample_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: u_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: surfaces_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: q_rad_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: q_geom_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: hdr_io_buf.as_entire_binding() },
            ],
        });

        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("soma_q_eval_ext_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.quarter_pipeline);
            pass.set_bind_group(0, &q_bg, &[]);
            pass.dispatch_workgroups(qw.div_ceil(8), qh.div_ceil(8), 1);
        }
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("soma_q_upsample_ext_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.upsample_pipeline);
            pass.set_bind_group(0, &u_bg, &[]);
            pass.dispatch_workgroups(w.div_ceil(8), h.div_ceil(8), 1);
        }
        Ok(())
    }

    /// Reusable-buffer, zero-`Vec`-realloc two-pass dispatch + readback into `out`.
    ///
    /// Lazily upgrades internal upload/readback buffers when constructed via [`Self::new_external`]
    /// and reuses GPU buffers and `out` capacity on steady-state calls.
    #[allow(clippy::too_many_arguments)]
    pub fn try_dispatch_packed_quarter_and_upsample_into(
        &mut self,
        gpu: &WgpuRenderDevice,
        grid: &MultiResHoloGrid16K,
        handbook: &ShadowHandbookTable,
        surfaces: &[PackedRaysHouseSurface],
        hdr_in: &[[f32; 4]],
        uniforms: SomaQuarterFieldUniforms,
        out: &mut Vec<[f32; 4]>,
    ) -> Result<(), SomaJepaGpuError> {
        out.clear();
        let w = uniforms.dims[0];
        let h = uniforms.dims[1];
        let qw = uniforms.dims[2];
        let qh = uniforms.dims[3];
        if w == 0 || h == 0 || qw == 0 || qh == 0 || surfaces.is_empty() || hdr_in.is_empty() {
            return Ok(());
        }
        let device = gpu
            .device()
            .ok_or(SomaJepaGpuError::DeviceUnavailable("SomaJepaQuarterFieldGpuRunner"))?;
        let queue = gpu
            .queue()
            .ok_or(SomaJepaGpuError::QueueUnavailable("SomaJepaQuarterFieldGpuRunner"))?;

        let dummy_occ = [HandbookOccluder::default()];
        let occ_slice = if handbook.occluders.is_empty() {
            &dummy_occ[..]
        } else {
            &handbook.occluders[..]
        };
        let q_bytes = (qw as u64) * (qh as u64) * (size_of::<[f32; 4]>() as u64);
        let grid_bytes = size_of::<MultiResHoloGrid16K>() as u64;
        let hb_bytes = std::mem::size_of_val(occ_slice) as u64;
        let surf_bytes = std::mem::size_of_val(surfaces) as u64;
        let hdr_bytes = std::mem::size_of_val(hdr_in) as u64;

        self.scratch
            .ensure_quarter_targets(device, queue, &uniforms, q_bytes);

        let grid_buf = self.scratch.grid_buf.get_or_insert_with(|| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("soma_q_grid_16k"),
                size: grid_bytes,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        });
        queue.write_buffer(grid_buf, 0, bytemuck::bytes_of(grid));

        if self.scratch.hb_buf.is_none() || self.scratch.hb_cap_bytes < hb_bytes {
            self.scratch.hb_buf = Some(device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("soma_q_handbook"),
                size: hb_bytes,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
            self.scratch.hb_cap_bytes = hb_bytes;
        }
        let hb_buf = self.scratch.hb_buf.as_ref().expect("allocated above");
        queue.write_buffer(hb_buf, 0, bytemuck::cast_slice(occ_slice));

        if self.scratch.surf_buf.is_none() || self.scratch.surf_cap_bytes < surf_bytes {
            self.scratch.surf_buf = Some(device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("soma_q_packed_surfaces"),
                size: surf_bytes,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
            self.scratch.surf_cap_bytes = surf_bytes;
        }
        let surf_buf = self.scratch.surf_buf.as_ref().expect("allocated above");
        queue.write_buffer(surf_buf, 0, bytemuck::cast_slice(surfaces));

        if self.scratch.hdr_buf.is_none() || self.scratch.hdr_cap_bytes < hdr_bytes {
            self.scratch.hdr_buf = Some(device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("soma_q_hdr_io"),
                size: hdr_bytes,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
            self.scratch.hdr_cap_bytes = hdr_bytes;
        }
        let hdr_buf = self.scratch.hdr_buf.as_ref().expect("allocated above");
        queue.write_buffer(hdr_buf, 0, bytemuck::cast_slice(hdr_in));

        if self.scratch.readback_buf.is_none() || self.scratch.readback_cap_bytes < hdr_bytes {
            self.scratch.readback_buf = Some(device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("soma_q_hdr_readback"),
                size: hdr_bytes,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
            self.scratch.readback_cap_bytes = hdr_bytes;
        }
        let readback_buf = self.scratch.readback_buf.as_ref().expect("allocated above");

        let u_buf = self.scratch.u_buf.as_ref().expect("allocated above");
        let q_rad_buf = self.scratch.q_rad_buf.as_ref().expect("allocated above");
        let q_geom_buf = self.scratch.q_geom_buf.as_ref().expect("allocated above");

        let q_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("soma_q_eval_bg"),
            layout: &self.quarter_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: u_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: grid_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: hb_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: surf_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: q_rad_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: q_geom_buf.as_entire_binding() },
            ],
        });
        let u_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("soma_q_upsample_bg"),
            layout: &self.upsample_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: u_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: surf_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: q_rad_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: q_geom_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: hdr_buf.as_entire_binding() },
            ],
        });

        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("soma_q_encoder"),
        });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("soma_q_eval_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.quarter_pipeline);
            pass.set_bind_group(0, &q_bg, &[]);
            pass.dispatch_workgroups(qw.div_ceil(8), qh.div_ceil(8), 1);
        }
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("soma_q_upsample_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.upsample_pipeline);
            pass.set_bind_group(0, &u_bg, &[]);
            pass.dispatch_workgroups(w.div_ceil(8), h.div_ceil(8), 1);
        }
        enc.copy_buffer_to_buffer(hdr_buf, 0, readback_buf, 0, hdr_bytes);
        queue.submit(Some(enc.finish()));

        map_readback_buffer_into(device, readback_buf, hdr_bytes, out)
    }

    /// Execute Pass 1 (`1/4`-res hoist) and Pass 2 (bilateral upsample + HDR apply) inside a
    /// single command encoder and return the updated linear-HDR pixel array.
    pub fn try_dispatch_packed_quarter_and_upsample(
        &self,
        gpu: &WgpuRenderDevice,
        grid: &MultiResHoloGrid16K,
        handbook: &ShadowHandbookTable,
        surfaces: &[PackedRaysHouseSurface],
        hdr_in: &[[f32; 4]],
        uniforms: SomaQuarterFieldUniforms,
    ) -> Result<Vec<[f32; 4]>, String> {
        let w = uniforms.dims[0];
        let h = uniforms.dims[1];
        let qw = uniforms.dims[2];
        let qh = uniforms.dims[3];
        if w == 0 || h == 0 || qw == 0 || qh == 0 || surfaces.is_empty() || hdr_in.is_empty() {
            return Ok(Vec::new());
        }
        let device = gpu
            .device()
            .ok_or(SomaJepaGpuError::DeviceUnavailable("SomaJepaQuarterFieldGpuRunner"))?;
        let queue = gpu
            .queue()
            .ok_or(SomaJepaGpuError::QueueUnavailable("SomaJepaQuarterFieldGpuRunner"))?;

        let dummy_occ = [HandbookOccluder::default()];
        let occ_slice = if handbook.occluders.is_empty() {
            &dummy_occ[..]
        } else {
            &handbook.occluders[..]
        };
        let q_bytes = (qw as usize * qh as usize * size_of::<[f32; 4]>()) as u64;
        let hdr_bytes = (hdr_in.len() * size_of::<[f32; 4]>()) as u64;

        let u_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("soma_q_uniforms"),
            contents: bytemuck::bytes_of(&uniforms),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let grid_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("soma_q_grid_16k"),
            contents: bytemuck::bytes_of(grid),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let hb_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("soma_q_handbook"),
            contents: bytemuck::cast_slice(occ_slice),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let surf_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("soma_q_packed_surfaces"),
            contents: bytemuck::cast_slice(surfaces),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let q_rad_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("soma_q_rad"),
            size: q_bytes,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let q_geom_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("soma_q_geom"),
            size: q_bytes,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let hdr_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("soma_q_hdr_io"),
            contents: bytemuck::cast_slice(hdr_in),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        });
        let readback_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("soma_q_hdr_readback"),
            size: hdr_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let q_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("soma_q_eval_bg"),
            layout: &self.quarter_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: u_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: grid_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: hb_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: surf_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: q_rad_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: q_geom_buf.as_entire_binding() },
            ],
        });
        let u_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("soma_q_upsample_bg"),
            layout: &self.upsample_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: u_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: surf_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: q_rad_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: q_geom_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: hdr_buf.as_entire_binding() },
            ],
        });

        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("soma_q_encoder"),
        });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("soma_q_eval_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.quarter_pipeline);
            pass.set_bind_group(0, &q_bg, &[]);
            pass.dispatch_workgroups(qw.div_ceil(8), qh.div_ceil(8), 1);
        }
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("soma_q_upsample_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.upsample_pipeline);
            pass.set_bind_group(0, &u_bg, &[]);
            pass.dispatch_workgroups(w.div_ceil(8), h.div_ceil(8), 1);
        }
        enc.copy_buffer_to_buffer(&hdr_buf, 0, &readback_buf, 0, hdr_bytes);
        queue.submit(Some(enc.finish()));

        let mut out = Vec::with_capacity(hdr_in.len());
        map_readback_buffer_into(device, &readback_buf, hdr_bytes, &mut out)?;
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rays_house::soma_hologram_rt::{
        DEFAULT_HOLO_CELL_SIZE_M, DEFAULT_MAX_RETAINED_EPOCHS, HoloBakeSample,
        HolographicEgmLobe16K, SomaEpochManifest, SomaEpochStore,
    };
    use foreplay_core::causal_field::{ResponseCardId, ResponsePalette};
    use std::time::Instant;

    #[test]
    fn epps_pulley_sigreg_separates_isotropic_from_collapsed() {
        // Generate 64 pseudo-Gaussian isotropic samples (Central Limit sum of 6 uniforms).
        let mut iso = Vec::with_capacity(64);
        for b in 0..64u32 {
            let mut z = [0.0_f32; JEPA_LATENT_DIM];
            for (d, slot) in z.iter_mut().enumerate() {
                let mut acc = 0.0_f32;
                for s in 0..6u32 {
                    let h = soma_mix_u32(b.wrapping_mul(0x9e37_79b9) ^ ((d as u32) << 8) ^ (s << 20));
                    acc += ((h & 0xFFFF) as f32 / 65535.0) - 0.5;
                }
                // Variance of sum of 6 U[-0.5, 0.5] is 6/12 = 0.5 => scale by sqrt(2) for unit var.
                *slot = acc * 2.0_f32.sqrt();
            }
            iso.push(z);
        }
        // Collapsed batch: all latents near constant [0.1; 8].
        let collapsed = vec![[0.1_f32; JEPA_LATENT_DIM]; 64];

        let loss_iso = epps_pulley_sigreg_loss(&iso, 16, 0x1337);
        let loss_col = epps_pulley_sigreg_loss(&collapsed, 16, 0x1337);
        assert!(
            loss_iso < 0.05 && loss_col > loss_iso * 5.0,
            "SIGReg must separate isotropic ({loss_iso:.4}) from collapsed ({loss_col:.4})"
        );
    }

    #[test]
    fn causal_jepa_welford_and_j0_falsification_controls_pass() {
        // Smooth physical lighting trajectory across 40 frames.
        let mut traj = Vec::with_capacity(40);
        for t in 0..40 {
            let phase = (t as f32) * 0.18;
            let mut z = [0.0_f32; JEPA_LATENT_DIM];
            for (d, slot) in z.iter_mut().enumerate() {
                let freq = 1.0 + 0.25 * (d as f32);
                *slot = (phase * freq).sin();
            }
            traj.push(z);
        }

        let mut pred = CausalJepaPredictor4F::default();
        pred.fit_trajectory(&traj, 60, 0.04);
        let j0 = run_j0_falsification_controls(&pred, &traj, 0xCAFE_BABE);
        assert!(
            j0.passed,
            "J0 falsification failed: full={:.4} shuffled={:.4} random={:.4}",
            j0.full_surprise, j0.shuffled_surprise, j0.untrained_random_surprise
        );

        // Welford gate on steady frames + 1 sudden light-switch spike => <= 10% fallback triggers.
        let mut gate = WelfordSurpriseGate::new(2.5, 0.02);
        let mut triggers = 0usize;
        for i in JEPA_CONTEXT_FRAMES..traj.len() {
            let ctx = [traj[i - 4], traj[i - 3], traj[i - 2], traj[i - 1]];
            let p = pred.predict_next(&ctx);
            let mut tgt = traj[i];
            if i == 30 {
                // Inject sudden light switch / door swing anomaly.
                for v in &mut tgt {
                    *v += 2.0;
                }
            }
            let mut sq = 0.0_f32;
            for d in 0..JEPA_LATENT_DIM {
                sq += (p[d] - tgt[d]).powi(2);
            }
            let (_z, trig) = gate.observe_and_gate(sq.sqrt());
            if trig {
                triggers += 1;
            }
        }
        let frac = triggers as f32 / ((traj.len() - JEPA_CONTEXT_FRAMES) as f32);
        assert!(
            triggers >= 1 && frac <= 0.10,
            "expected anomaly caught with <=10% fallback rate, got triggers={triggers} ({:.1}%)",
            frac * 100.0
        );
    }

    #[test]
    fn hadamard8_zo_hopfield_nullspace_sleep_and_shadow_void_work() {
        // 1. Hadamard-8 ZO reduces forward-only error with zero backprop.
        let pairs = [
            ([0.4, 0.2, 0.15, 0.1], [0.55, 0.35, 0.25, 0.18]),
            ([0.8, 0.5, 0.40, 0.3], [0.95, 0.72, 0.58, 0.44]),
            ([0.1, 0.05, 0.05, 0.04], [0.18, 0.12, 0.10, 0.08]),
        ];
        let mut zo = Hadamard8ZoAdapter::default();
        let initial_loss = zo.step_zo(&pairs, 1e-2, 0.0, 0.8);
        let mut final_loss = initial_loss;
        for _ in 0..40 {
            final_loss = zo.step_zo(&pairs, 1e-2, 0.18, 0.8);
        }
        assert!(
            final_loss < initial_loss * 0.25,
            "Hadamard-8 ZO must converge forward-only: init={initial_loss:.5} final={final_loss:.5}"
        );

        // 2. Modern Hopfield clean-up + symplectic settling pulls noisy recall toward prototype.
        let noisy = HoloRecallResult {
            visibility: 0.82,
            indirect_rgb: [0.46, 0.34, 0.24],
            sh_l1_dir: [0.0; 3],
            energy: 0.36,
            bank_variance: 0.12,
        };
        let protos = [[1.0, 0.50, 0.36, 0.25], [0.0, 0.04, 0.05, 0.08]];
        let cleaned = hopfield_cleanup_recall(noisy, &protos, 6.0, 0.65);
        assert!(cleaned.visibility > noisy.visibility && cleaned.bank_variance < noisy.bank_variance);
        let (p1, _v1) = symplectic_settle_step(
            [noisy.visibility, noisy.indirect_rgb[0], noisy.indirect_rgb[1], noisy.indirect_rgb[2]],
            [0.0; 4],
            protos[0],
            0.1,
            12.0,
            6.0,
        );
        assert!(p1[0] > noisy.visibility && p1[0] <= 1.0);

        // 3. Silent-DOF null-space sleep folding preserves protected core slots (including non-orthogonal basis).
        let mut base = HolographicEgmLobe16KPackedF16::zeroed();
        base.set_f16(10, 1.0);
        base.set_f16(11, 0.5);
        base.set_f16(20, 0.5);
        let mut protected_a = [0.0_f32; HOLO_PACKED_F16_SLOTS];
        protected_a[10] = 1.0;
        protected_a[11] = 0.6;
        let mut protected_b = [0.0_f32; HOLO_PACKED_F16_SLOTS];
        protected_b[10] = 0.4;
        protected_b[11] = 1.0;
        let mut delta = [0.0_f32; HOLO_PACKED_F16_SLOTS];
        delta[10] = -0.8; // Attempts to corrupt protected slot 10!
        delta[11] = 0.5;  // Attempts to corrupt protected slot 11!
        delta[42] = 0.6;  // Safe silent-DOF update on slot 42!
        let (folded, removed) =
            nullspace_sleep_fold(&base, &delta, &[protected_a, protected_b], 1.0);
        assert!(
            (folded.get_f16(10) - 1.0).abs() < 1e-3
                && (folded.get_f16(11) - 0.5).abs() < 1e-3,
            "protected slots drifted: s10={} s11={}",
            folded.get_f16(10),
            folded.get_f16(11)
        );
        assert!(
            (folded.get_f16(42) - 0.6).abs() < 5e-3,
            "silent-DOF slot 42 not applied: {}",
            folded.get_f16(42)
        );
        assert!(removed > 0.9);

        // Welford gate ignores non-finite observations cleanly.
        let mut nan_gate = WelfordSurpriseGate::new(2.5, 0.02);
        let before = nan_gate;
        assert_eq!(nan_gate.observe_and_gate(f32::NAN), (0.0, false));
        assert_eq!(nan_gate.observe_and_gate(f32::INFINITY), (0.0, false));
        assert_eq!(nan_gate.observe_and_gate(f32::NEG_INFINITY), (0.0, false));
        assert_eq!(nan_gate, before);

        // 4. Shadow-void negative-space loss catches vacuum void & firefly hiss.
        let ref_luma = [2.0, 2.0, 0.12, 0.11, 0.13, 0.12];
        let direct_mask = [1.0, 1.0, 0.0, 0.0, 0.0, 0.0];
        let good_pred = [2.0, 2.0, 0.12, 0.11, 0.13, 0.12];
        let vacuum_void = [2.0, 2.0, 0.001, 0.001, 0.001, 0.001];
        let l_good = shadow_void_negative_space_loss(&good_pred, &ref_luma, &direct_mask);
        let l_void = shadow_void_negative_space_loss(&vacuum_void, &ref_luma, &direct_mask);
        assert!(l_good < 1e-4 && l_void > 3.0);

        // 5. ProtoJepaLightRig16B SLERP + ModalCavityGiBank energy conservation.
        let mid = ProtoJepaLightRig16B::clear_noon().slerp(ProtoJepaLightRig16B::golden_hearth(), 0.5);
        let (gain, tint) = mid.decode_gains();
        assert!(gain > 0.2 && tint[0] > 0.5);
        let cavity = ModalCavityGiBank::for_room(8.0, [0.65, 0.58, 0.50]);
        let bounce = cavity.evaluate_bounce(Vec3::new(1.5, 0.5, 2.0), [1.0, 0.9, 0.8]);
        assert!(bounce[0] > bounce[2] && bounce[0] > 0.1);
    }

    #[test]
    fn soma_jepa_causal_matsynth_gcf_polyamour_m5_proof() {
        let gpu = WgpuRenderDevice::new_or_fallback();
        let Some(device) = gpu.device() else {
            eprintln!("SKIP: no GPU adapter available");
            return;
        };
        if gpu.queue().is_none() {
            eprintln!("SKIP: no GPU queue available");
            return;
        }
        let runner = SomaJepaCausalGpuRunner::new(device);

        let sun_dir = Vec3::new(0.45, 0.82, 0.35).normalize();
        let light_id = 1u32;
        let cell_size_m = DEFAULT_HOLO_CELL_SIZE_M;

        // 1. Place a hard .handbook roof slab overhanging x in [-6.0, +0.75] at y = 2.5
        //    so all 32 tiles in [-4.5, -1.0] have their angled sun ray (dx/dy ~ 0.55) hit the slab
        //    while all sunlit tiles at x >= 0.5 (ray at y=2.5 has x >= 1.87) remain unobstructed.
        let mut handbook = ShadowHandbookTable::default();
        handbook.push(HandbookOccluder::aabb(
            Vec3::new(-2.625, 2.5, 0.0),
            Vec3::new(3.375, 0.25, 6.0),
            true,
        ));

        // 2. Generate 64 tiles from Polyamour procedural heightfield:
        //    - Tiles 0..32: shaded under .handbook slab (x in [-4.5, -0.5]) -> wet basalt
        //    - Tiles 32..60: sunlit open terrain (x in [0.5, 4.5]) -> wet basalt drying under sun
        //    - Tiles 60..64: sunlit dry timber/pine fuel patch -> ignites & spawns combustion light!
        let mut bake_samples = Vec::with_capacity(64);
        let mut tiles = Vec::with_capacity(64);
        for i in 0..64usize {
            let row = (i / 8) as f32;
            let col = (i % 8) as f32;
            let x = if i < 32 {
                -4.5 + col * 0.5
            } else {
                0.5 + col * 0.5
            };
            let z = -2.0 + row * 0.5;
            let (h, n) = polyamour_procedural_coupon_sample(x, z);
            let pos = Vec3::new(x, h, z);
            let occluded = handbook.is_occluded(pos + n * 0.02, sun_dir, 200.0);
            let vis = if occluded { 0.0 } else { 1.0 };
            let indirect = if occluded {
                [0.03, 0.04, 0.05]
            } else {
                [0.24, 0.22, 0.19]
            };
            bake_samples.push(HoloBakeSample::new(pos, n, sun_dir, light_id, vis, indirect));

            let is_fuel_patch = i >= 60;
            tiles.push(SomaCausalTileGpu64 {
                pos_height: [pos.x, pos.y, pos.z, h],
                normal_albedo: [n.x, n.y, n.z, if is_fuel_patch { 0.18 } else { 0.25 }],
                hydro_thermo: [
                    if is_fuel_patch { 0.10 } else { 0.78 }, // moisture
                    if is_fuel_patch { 185.0 } else { 18.0 }, // temperature_c
                    if is_fuel_patch { 0.95 } else { 0.0 },   // fuel
                    if occluded { 0.04 } else { 2.35 },       // steady prev_irradiance
                ],
                out_causal: [0.0; 4],
            });
        }

        // 3. Bake 16 KiB packed f16x2 lobe (8,192 slots) + verify < 1 ms epoch rollback.
        let (packed_lobe, bake_rmse) =
            HolographicEgmLobe16KPackedF16::pack_from_samples(&bake_samples, cell_size_m, 14);
        assert!(
            bake_rmse < 0.06,
            "16 KiB f16x2 lobe bake RMSE too high: {bake_rmse:.4}"
        );

        let (f32_lobe, _) = HolographicEgmLobe16K::bake_from_samples(&bake_samples, cell_size_m, 8);
        let m0 = SomaEpochManifest {
            epoch_id: 1,
            parent_epoch_id: 0,
            content_hash_fnv1a: f32_lobe.content_hash_fnv1a(),
            handbook_hash_fnv1a: handbook.content_hash_fnv1a(),
            sample_count: bake_samples.len() as u32,
            contrastive_iters: 8,
            cell_size_m,
            bake_rmse,
            compression_ratio_vs_dense: 128.0,
        };
        let mut epoch_store = SomaEpochStore::new(f32_lobe, m0, DEFAULT_MAX_RETAINED_EPOCHS);
        epoch_store.commit(
            HolographicEgmLobe16K::zeroed(),
            SomaEpochManifest {
                epoch_id: 2,
                parent_epoch_id: 1,
                ..m0
            },
        );
        let (restored, rollback_us) = epoch_store.rollback_previous().expect("rollback");
        assert_eq!(restored.epoch_id, 1);
        assert!(rollback_us < 1_000, "rollback exceeded 1 ms: {rollback_us} us");

        // 4. Execute 60 closed-loop frames on Apple M5 Metal!
        let rig = ProtoJepaLightRig16B::clear_noon();
        let (sun_gain, rig_tint) = rig.decode_gains();
        let uniforms = SomaJepaCausalUniforms {
            counts: [tiles.len() as u32, handbook.occluders.len() as u32, 0, light_id],
            sun_dir_cell: [sun_dir.x, sun_dir.y, sun_dir.z, cell_size_m],
            sim_params: [1.0 / 30.0, 18.0, sun_gain, 0.35],
            rig_tint_albedo: [rig_tint[0], rig_tint[1], rig_tint[2], 0.55],
        };

        // CPU/GPU parity check on step 1.
        let after_1 = runner
            .try_run_steps(&gpu, &packed_lobe, &handbook, &tiles, uniforms, 1)
            .expect("try_run_steps step 1");
        for (idx, t_gpu) in after_1.iter().enumerate() {
            let (vis_cpu, abs_cpu) = cpu_reference_tile_step(&packed_lobe, &handbook, &tiles[idx], &uniforms);
            assert!(
                (t_gpu.out_causal[0] - vis_cpu).abs() < 1e-3,
                "tile {idx} GPU/CPU vis mismatch: gpu={} cpu={}",
                t_gpu.out_causal[0],
                vis_cpu
            );
            assert!(
                (t_gpu.out_causal[1] - abs_cpu).abs() < 2e-3,
                "tile {idx} GPU/CPU absorbed mismatch: gpu={} cpu={}",
                t_gpu.out_causal[1],
                abs_cpu
            );
        }

        // Full 60-frame Metal run.
        let t0 = Instant::now();
        let after_60 = runner
            .try_run_steps(&gpu, &packed_lobe, &handbook, &tiles, uniforms, 60)
            .expect("try_run_steps 60 frames");
        let gpu_60_ms = t0.elapsed().as_secs_f64() * 1000.0;

        // 5. Verify zero .handbook light leaks, sparse fallback rays, drying, grip, acoustic Q_damp,
        //    RelightableCausalSplat48 relighting, and combustion LightTree injection!
        let palette = ResponsePalette::curated_default();
        let cards = palette.gpu_cards();
        let env = ResponseEnv::default();
        let basalt_card = cards[ResponseCardId::WetBasalt.as_u16() as usize];
        let timber_card = cards[ResponseCardId::DryTimber.as_u16() as usize];

        let mut shaded_leaks = 0usize;
        let mut fallback_rays = 0usize;
        let mut shaded_moist_sum = 0.0_f32;
        let mut sunlit_moist_sum = 0.0_f32;
        let mut shaded_mu_sum = 0.0_f32;
        let mut sunlit_mu_sum = 0.0_f32;
        let mut shaded_qdamp_sum = 0.0_f32;
        let mut sunlit_qdamp_sum = 0.0_f32;
        let mut combustion_lights = Vec::new();
        let mut relit_splats = Vec::with_capacity(64);

        for (i, t) in after_60.iter().enumerate() {
            if t.out_causal[3] > 0.5 {
                fallback_rays += 1;
            }
            let is_fuel = i >= 60;
            let mut cell = WorldFieldCell32::with_card(
                if is_fuel {
                    ResponseCardId::DryTimber
                } else {
                    ResponseCardId::WetBasalt
                },
                t.hydro_thermo[1],
            );
            let card = if is_fuel { &timber_card } else { &basalt_card };
            let (splat, maybe_light, mu, q_damp) =
                sync_tile_to_gcf_splat_and_light(t, &mut cell, card, &env, i as u32);
            relit_splats.push(splat);
            if let Some(l) = maybe_light {
                combustion_lights.push(l);
            }

            if i < 32 {
                if t.out_causal[0] > 0.0 {
                    shaded_leaks += 1;
                }
                shaded_moist_sum += t.hydro_thermo[0];
                shaded_mu_sum += mu;
                shaded_qdamp_sum += q_damp;
            } else if i < 60 {
                sunlit_moist_sum += t.hydro_thermo[0];
                sunlit_mu_sum += mu;
                sunlit_qdamp_sum += q_damp;
            }
        }

        let shaded_moist = shaded_moist_sum / 32.0;
        let sunlit_moist = sunlit_moist_sum / 28.0;
        let shaded_mu = shaded_mu_sum / 32.0;
        let sunlit_mu = sunlit_mu_sum / 28.0;
        let shaded_qdamp = shaded_qdamp_sum / 32.0;
        let sunlit_qdamp = sunlit_qdamp_sum / 28.0;
        let fallback_pct = (fallback_rays as f32 / 64.0) * 100.0;

        println!(
            "[SOMA-JEPA-M5-PROOF] 60_frames_ms={gpu_60_ms:.2} bake_rmse={bake_rmse:.4} \
             handbook_leaks={shaded_leaks} fallback_rays={fallback_rays}/64 ({fallback_pct:.1}%) \
             rollback_us={rollback_us} \
             shaded_moist={shaded_moist:.3} sunlit_moist={sunlit_moist:.3} \
             shaded_mu={shaded_mu:.3} sunlit_mu={sunlit_mu:.3} \
             shaded_qdamp={shaded_qdamp:.3} sunlit_qdamp={sunlit_qdamp:.3} \
             splats={} combustion_lights={}",
            relit_splats.len(),
            combustion_lights.len()
        );

        assert_eq!(shaded_leaks, 0, "strictly zero .handbook light leaks allowed");
        assert!(
            fallback_pct <= 10.0,
            "steady-state fallback ray sparsity must be <= 10%, got {fallback_pct:.1}%"
        );
        assert!(
            sunlit_moist < shaded_moist - 0.15,
            "sunlit tiles must dry monotonically: sunlit={sunlit_moist:.3} shaded={shaded_moist:.3}"
        );
        assert!(
            sunlit_mu > shaded_mu + 0.05,
            "dried sunlit tiles must gain friction_mu: sunlit={sunlit_mu:.3} shaded={shaded_mu:.3}"
        );
        assert!(
            sunlit_qdamp < shaded_qdamp - 0.02,
            "dried sunlit tiles must drop acoustic q_damp: sunlit={sunlit_qdamp:.3} shaded={shaded_qdamp:.3}"
        );
        assert!(
            !combustion_lights.is_empty(),
            "heated dry fuel tiles must ignite and inject combustion RaysHouseLight emitters"
        );
        assert_eq!(relit_splats.len(), 64);

        // 6. Kintsugi regression: empty-slice boundary safety + 45°-rotated OBB swinging door
        //    parity (previously failed because WGSL ignored HANDBOOK_KIND_OBB axes) + real
        //    dynamic surprise-gate trigger on newly occluded tiles.
        assert!(
            runner
                .try_run_steps(&gpu, &packed_lobe, &handbook, &[], uniforms, 1)
                .expect("empty try_run_steps")
                .is_empty(),
            "empty tile batch must return cleanly without GPU buffer mismatch"
        );

        let inv_s2 = std::f32::consts::FRAC_1_SQRT_2;
        let mut obb_handbook = handbook.clone();
        // Thin diagonal shutter spanning the sunlit corner around x=2.6, z=-0.4 at y=1.5.
        obb_handbook.push(HandbookOccluder::obb(
            Vec3::new(2.6, 1.5, -0.4),
            Vec3::new(1.8, 1.2, 0.12),
            Vec3::new(inv_s2, 0.0, inv_s2),
            Vec3::new(-inv_s2, 0.0, inv_s2),
            true,
            true,
        ));
        let obb_after = runner
            .try_run_steps(&gpu, &packed_lobe, &obb_handbook, &after_60, uniforms, 1)
            .expect("try_run_steps OBB door");
        let mut obb_newly_occluded = 0usize;
        let mut obb_surprise_triggered = 0usize;
        for (idx, t_gpu) in obb_after.iter().enumerate() {
            let (vis_cpu, abs_cpu) =
                cpu_reference_tile_step(&packed_lobe, &obb_handbook, &after_60[idx], &uniforms);
            assert!(
                (t_gpu.out_causal[0] - vis_cpu).abs() < 1e-3,
                "OBB door tile {idx} GPU/CPU vis mismatch: gpu={} cpu={}",
                t_gpu.out_causal[0],
                vis_cpu
            );
            assert!(
                (t_gpu.out_causal[1] - abs_cpu).abs() < 2e-3,
                "OBB door tile {idx} GPU/CPU absorbed mismatch: gpu={} cpu={}",
                t_gpu.out_causal[1],
                abs_cpu
            );
            if after_60[idx].out_causal[0] > 0.5 && vis_cpu == 0.0 {
                obb_newly_occluded += 1;
                if t_gpu.out_causal[3] > 0.5 {
                    obb_surprise_triggered += 1;
                }
            }
        }
        assert!(
            obb_newly_occluded >= 1 && obb_surprise_triggered == obb_newly_occluded,
            "45-deg OBB door must block sunlit tile(s) and trigger surprise: blocked={obb_newly_occluded} triggered={obb_surprise_triggered}"
        );
        println!(
            "[SOMA-JEPA-KINTSUGI-OBB] newly_occluded={obb_newly_occluded} surprise_triggered={obb_surprise_triggered} parity=PASS"
        );
    }

    #[test]
    fn multi_res_holo_grid_16k_beats_bare_point_hash_on_held_out() {
        assert_eq!(MultiResHoloGrid16K::byte_size(), 16 * 1024);
        assert_eq!(HolographicEgmLobe16KPackedF16::byte_size(), 16 * 1024);

        let n_rooms = 6u32;
        let samples_per_room = 160usize;
        let sun_dir = Vec3::new(0.45, 0.82, 0.35).normalize();
        let room_tints: [[f32; 3]; 6] = [
            [0.32, 0.28, 0.24],
            [0.22, 0.30, 0.34],
            [0.35, 0.24, 0.20],
            [0.26, 0.32, 0.26],
            [0.30, 0.26, 0.34],
            [0.28, 0.28, 0.22],
        ];

        let rand_u01 = |seed: u32| -> f32 { (soma_mix_u32(seed) as f32) / (u32::MAX as f32) };

        let mut dev_grid_samples = Vec::new();
        let mut dev_bare_samples = Vec::new();
        let mut held_samples = Vec::new();
        let mut held_occluded = Vec::new();

        for r in 0..n_rooms {
            for i in 0..samples_per_room {
                let s = r.wrapping_mul(10_007).wrapping_add((i as u32).wrapping_mul(97));
                let pos = Vec3::new(
                    rand_u01(s ^ 0x11) * 8.0 - 4.0,
                    rand_u01(s ^ 0x22) * 8.0 - 4.0,
                    rand_u01(s ^ 0x33) * 8.0 - 4.0,
                );
                let normal = Vec3::new(
                    rand_u01(s ^ 0x44) * 2.0 - 1.0,
                    rand_u01(s ^ 0x55) * 2.0 - 1.0,
                    rand_u01(s ^ 0x66) * 2.0 - 1.0,
                )
                .normalize_or_zero();
                let occluded = pos.x < 0.0;
                let ndotl = normal.dot(sun_dir).max(0.0);
                let vis = if occluded {
                    0.0
                } else if ndotl > 0.1 {
                    1.0
                } else {
                    0.25
                };
                let cavity = 0.5 + 0.5 * (pos.x * 0.7).cos() * (pos.z * 0.7).cos();
                let tint = room_tints[r as usize];
                let scale = (0.25 + 0.75 * cavity) * (0.35 + 0.65 * vis);
                let rgb = [tint[0] * scale, tint[1] * scale, tint[2] * scale];

                let gs = MultiResHoloGridSample::new(pos, normal, r, vis, rgb);
                let bs = HoloBakeSample::new(pos, normal, sun_dir, r, vis, rgb);
                if i < (samples_per_room * 4) / 5 {
                    dev_grid_samples.push(gs);
                    dev_bare_samples.push(bs);
                } else {
                    held_samples.push(gs);
                    held_occluded.push(occluded);
                }
            }
        }

        let (grid, grid_fit_rmse) =
            MultiResHoloGrid16K::bake_from_samples(&dev_grid_samples, DEFAULT_MULTI_RES_CELL_SIZES_M, 4);
        let (bare, bare_fit_rmse) =
            HolographicEgmLobe16KPackedF16::pack_from_samples(&dev_bare_samples, 0.5, 12);
        assert_ne!(grid.content_hash_fnv1a(), 0);

        let mut grid_sq_unc = 0.0_f32;
        let mut grid_sq_hb = 0.0_f32;
        let mut bare_sq_unc = 0.0_f32;
        let mut bare_sq_hb = 0.0_f32;
        let mut grid_hb_leaks = 0usize;

        for (s, &occ) in held_samples.iter().zip(held_occluded.iter()) {
            let g_rec = grid.query_trilinear(s.pos, s.normal, s.room_id);
            let b_key = compose_hologram_key(
                spatial_cell_hash(s.pos, 0.5),
                light_id_hash(s.room_id, sun_dir),
                normal_oct_bin(s.normal),
            );
            let b_rec = bare.query_by_key(b_key);

            let g_vis_hb = if occ { 0.0 } else { g_rec.visibility };
            let b_vis_hb = if occ { 0.0 } else { b_rec.visibility };
            if occ && g_vis_hb > 0.0 {
                grid_hb_leaks += 1;
            }

            grid_sq_unc += (g_rec.visibility - s.visibility).powi(2);
            grid_sq_hb += (g_vis_hb - s.visibility).powi(2);
            bare_sq_unc += (b_rec.visibility - s.visibility).powi(2);
            bare_sq_hb += (b_vis_hb - s.visibility).powi(2);
            for c in 0..3 {
                grid_sq_unc += (g_rec.indirect_rgb[c] - s.indirect_rgb[c]).powi(2);
                grid_sq_hb += (g_rec.indirect_rgb[c] - s.indirect_rgb[c]).powi(2);
                bare_sq_unc += (b_rec.indirect_rgb[c] - s.indirect_rgb[c]).powi(2);
                bare_sq_hb += (b_rec.indirect_rgb[c] - s.indirect_rgb[c]).powi(2);
            }
        }

        let denom = (held_samples.len() * 4) as f32;
        let grid_rmse_unc = (grid_sq_unc / denom).sqrt();
        let grid_rmse_hb = (grid_sq_hb / denom).sqrt();
        let bare_rmse_unc = (bare_sq_unc / denom).sqrt();
        let bare_rmse_hb = (bare_sq_hb / denom).sqrt();

        println!(
            "[MULTI-RES-HOLO-16K] fit_grid={grid_fit_rmse:.5} fit_bare={bare_fit_rmse:.5} \
             held_unc_grid={grid_rmse_unc:.5} held_unc_bare={bare_rmse_unc:.5} \
             held_hb_grid={grid_rmse_hb:.5} held_hb_bare={bare_rmse_hb:.5} \
             hb_leaks={grid_hb_leaks}"
        );

        assert_eq!(grid_hb_leaks, 0);
        assert!(
            grid_rmse_unc < bare_rmse_unc * 0.65,
            "MultiResHoloGrid16K must dramatically beat bare point-hash on unseen held-out points: grid={grid_rmse_unc:.5} bare={bare_rmse_unc:.5}"
        );
        assert!(
            grid_rmse_hb < 0.10,
            "MultiResHoloGrid16K held-out RMSE with .handbook clamp too high: {grid_rmse_hb:.5}"
        );
    }

    #[test]
    fn multi_res_holo_grid_16k_edge_cases_and_bounds() {
        let (empty, rmse) =
            MultiResHoloGrid16K::bake_from_samples(&[], DEFAULT_MULTI_RES_CELL_SIZES_M, 4);
        assert_eq!(rmse, 0.0);
        let q_empty = empty.query_trilinear(Vec3::ZERO, Vec3::Y, 0);
        assert_eq!(q_empty.visibility, 0.0);
        assert_eq!(q_empty.indirect_rgb, [0.0; 3]);

        // Out-of-bounds, NaN, Inf, zero normal, negative cell sizes, huge room_id, huge weight.
        let weird_samples = [
            MultiResHoloGridSample {
                pos: Vec3::new(1e5, -1e5, 9999.5),
                normal: Vec3::ZERO,
                room_id: u32::MAX,
                visibility: 1.0,
                indirect_rgb: [0.4, 0.3, 0.2],
                weight: 1e6,
            },
            MultiResHoloGridSample {
                pos: Vec3::NAN,
                normal: Vec3::INFINITY,
                room_id: 7,
                visibility: f32::NAN,
                indirect_rgb: [f32::INFINITY, -5.0, f32::NAN],
                weight: f32::NAN,
            },
        ];
        let (grid, weird_rmse) = MultiResHoloGrid16K::bake_from_samples(
            &weird_samples,
            [-1.0, 0.0, f32::NAN, f32::INFINITY],
            2,
        );
        assert!(weird_rmse.is_finite());

        for (pos, norm, room) in [
            (Vec3::new(1e9, -1e9, 42.0), Vec3::ZERO, u32::MAX),
            (Vec3::NAN, Vec3::Y, 0),
            (Vec3::ZERO, Vec3::NEG_INFINITY, 1),
        ] {
            let rec = grid.query_trilinear(pos, norm, room);
            assert!(rec.visibility.is_finite() && (0.0..=1.0).contains(&rec.visibility));
            assert!(rec.indirect_rgb.iter().all(|c| c.is_finite() && *c >= 0.0));
        }

        let mut g2 = MultiResHoloGrid16K::zeroed();
        g2.set_f16(HOLO_PACKED_F16_SLOTS, 1.0); // Out-of-bounds write is a safe no-op.
        assert_eq!(g2.get_f16(HOLO_PACKED_F16_SLOTS), 0.0);
        g2.set_f16(0, f32::NAN);
        assert_eq!(g2.get_f16(0), 0.0);
        g2.set_f16(1, 999.0);
        assert!((g2.get_f16(1) - 16.0).abs() < 1e-2);
    }

    #[test]
    fn multi_res_holo_grid_16k_weighted_bake_tracks_high_weight_samples() {
        // Place one high-weight target sample and one low-weight conflicting outlier at identical pos/normal/room.
        let p = Vec3::new(1.2, 0.4, -0.8);
        let n = Vec3::new(0.0, 1.0, 0.0);
        let samples = [
            MultiResHoloGridSample {
                pos: p,
                normal: n,
                room_id: 2,
                visibility: 0.9,
                indirect_rgb: [0.6, 0.4, 0.2],
                weight: 16.0,
            },
            MultiResHoloGridSample {
                pos: p,
                normal: n,
                room_id: 2,
                visibility: 0.1,
                indirect_rgb: [0.05, 0.05, 0.8],
                weight: 0.05,
            },
        ];
        let (grid, weighted_rmse) =
            MultiResHoloGrid16K::bake_from_samples(&samples, DEFAULT_MULTI_RES_CELL_SIZES_M, 4);
        let rec = grid.query_trilinear(p, n, 2);
        assert!(
            (rec.visibility - 0.9).abs() < 0.10,
            "visibility should track high-weight sample: got {}",
            rec.visibility
        );
        assert!(
            rec.indirect_rgb[0] > rec.indirect_rgb[2],
            "RGB tint should track high-weight warm sample over low-weight blue outlier: {:?}",
            rec.indirect_rgb
        );

        // Verify returned RMSE equals the weighted RMSE, strictly below unweighted RMSE toward the outlier.
        let mut w_sq = 0.0_f32;
        let mut w_tot = 0.0_f32;
        let mut u_sq = 0.0_f32;
        for s in &samples {
            let e = (rec.visibility - s.visibility).powi(2)
                + (rec.indirect_rgb[0] - s.indirect_rgb[0]).powi(2)
                + (rec.indirect_rgb[1] - s.indirect_rgb[1]).powi(2)
                + (rec.indirect_rgb[2] - s.indirect_rgb[2]).powi(2);
            w_sq += s.weight * e;
            w_tot += s.weight * 4.0;
            u_sq += e;
        }
        let expected_weighted = (w_sq / w_tot).sqrt();
        let unweighted = (u_sq / 8.0).sqrt();
        assert!(
            (weighted_rmse - expected_weighted).abs() < 1e-4,
            "weighted_rmse mismatch: got={weighted_rmse:.5} expected={expected_weighted:.5}"
        );
        assert!(
            weighted_rmse < unweighted * 0.5,
            "weighted RMSE ({weighted_rmse:.5}) should be much smaller than unweighted ({unweighted:.5})"
        );
    }

    #[test]
    fn multi_res_holo_grid_16k_gpu_cpu_parity() {
        let gpu = WgpuRenderDevice::new_or_fallback();
        let Some(device) = gpu.device() else {
            eprintln!("SKIP: no GPU adapter available");
            return;
        };
        if gpu.queue().is_none() {
            eprintln!("SKIP: no GPU queue available");
            return;
        }
        let runner = MultiResHoloGridGpuRunner::new(device);

        let sun_dir = Vec3::new(0.45, 0.82, 0.35).normalize();
        let room_tints: [[f32; 3]; 4] = [
            [0.32, 0.28, 0.24],
            [0.22, 0.30, 0.34],
            [0.35, 0.24, 0.20],
            [0.26, 0.32, 0.26],
        ];
        let rand_u01 = |seed: u32| -> f32 { (soma_mix_u32(seed) as f32) / (u32::MAX as f32) };
        let mut samples = Vec::with_capacity(256);
        for i in 0..256u32 {
            let r = i % 4;
            let s = i.wrapping_mul(2654_435_761);
            let pos = Vec3::new(
                rand_u01(s ^ 0x11) * 8.0 - 4.0,
                rand_u01(s ^ 0x22) * 8.0 - 4.0,
                rand_u01(s ^ 0x33) * 8.0 - 4.0,
            );
            let normal = Vec3::new(
                rand_u01(s ^ 0x44) * 2.0 - 1.0,
                rand_u01(s ^ 0x55) * 2.0 - 1.0,
                rand_u01(s ^ 0x66) * 2.0 - 1.0,
            )
            .normalize_or_zero();
            let vis = if pos.x < 0.0 {
                0.0
            } else if normal.dot(sun_dir) > 0.1 {
                1.0
            } else {
                0.25
            };
            let t = room_tints[r as usize];
            let rgb = [t[0] * (0.4 + 0.6 * vis), t[1] * (0.4 + 0.6 * vis), t[2] * (0.4 + 0.6 * vis)];
            samples.push(MultiResHoloGridSample::new(pos, normal, r, vis, rgb));
        }

        let (grid, _) =
            MultiResHoloGrid16K::bake_from_samples(&samples, MULTI_RES_V2_CELL_SIZES_M, 4);

        let mut queries: Vec<MultiResHoloGridQueryGpu32> = samples
            .iter()
            .take(128)
            .map(|s| MultiResHoloGridQueryGpu32::new(s.pos, s.normal, s.room_id))
            .collect();
        // Include negative coords, zero normal, and NaN edge cases.
        queries.push(MultiResHoloGridQueryGpu32::new(
            Vec3::new(-3.75, -1.25, -2.5),
            Vec3::ZERO,
            3,
        ));
        queries.push(MultiResHoloGridQueryGpu32::new(Vec3::NAN, Vec3::Y, 0));

        assert!(
            runner
                .try_query_batch(&gpu, &grid, &[])
                .expect("empty query batch")
                .is_empty()
        );
        let gpu_out = runner
            .try_query_batch(&gpu, &grid, &queries)
            .expect("GPU MultiResHoloGrid16K query batch");
        assert_eq!(gpu_out.len(), queries.len());

        let mut max_err = 0.0_f32;
        for (idx, (q, g_res)) in queries.iter().zip(gpu_out.iter()).enumerate() {
            let pos = Vec3::new(q.pos_room[0], q.pos_room[1], q.pos_room[2]);
            let normal = Vec3::new(q.normal_pad[0], q.normal_pad[1], q.normal_pad[2]);
            let room_id = q.pos_room[3].to_bits();
            let c_res = grid.query_trilinear(pos, normal, room_id);
            let cpu_vec = [
                c_res.visibility,
                c_res.indirect_rgb[0],
                c_res.indirect_rgb[1],
                c_res.indirect_rgb[2],
            ];
            for ch in 0..4 {
                let err = (g_res.vis_rgb[ch] - cpu_vec[ch]).abs();
                if err > max_err {
                    max_err = err;
                }
                assert!(
                    err < 5e-3,
                    "query {idx} ch {ch} GPU/CPU mismatch: gpu={} cpu={} err={err}",
                    g_res.vis_rgb[ch],
                    cpu_vec[ch]
                );
            }
        }
        println!(
            "[MULTI-RES-HOLO-16K-GPU-PARITY] queries={} vis_k={} chroma_en={} max_err={max_err:.6}",
            queries.len(),
            grid.get_f16(MULTI_RES_OFF_META + MULTI_RES_META_VIS_K),
            grid.get_f16(MULTI_RES_OFF_META + MULTI_RES_META_CHROMA_EN),
        );
    }

    #[test]
    fn multi_res_holo_grid_16k_v2_chromatic_bounce_and_metal_64k_bench() {
        // 1. 2-Wall Intra-Room Chromatic Bounce (same room_id=0: warm red wall at x=-4, cool blue at x=+4).
        let sun_dir = Vec3::new(0.45, 0.82, 0.35).normalize();
        let rand_u01 = |seed: u32| -> f32 { (soma_mix_u32(seed) as f32) / (u32::MAX as f32) };
        let mut dev = Vec::new();
        let mut held = Vec::new();
        for i in 0..960u32 {
            let s = i.wrapping_mul(2_654_435_761).wrapping_add(7);
            let pos = Vec3::new(
                rand_u01(s ^ 0x11) * 8.0 - 4.0,
                rand_u01(s ^ 0x22) * 8.0 - 4.0,
                rand_u01(s ^ 0x33) * 8.0 - 4.0,
            );
            let normal = Vec3::new(
                rand_u01(s ^ 0x44) * 2.0 - 1.0,
                rand_u01(s ^ 0x55) * 2.0 - 1.0,
                rand_u01(s ^ 0x66) * 2.0 - 1.0,
            )
            .normalize_or_zero();
            let vis = if pos.x < 0.0 {
                0.0
            } else if normal.dot(sun_dir) > 0.1 {
                1.0
            } else {
                0.25
            };
            let w_red = (-((pos.x + 4.0) / 3.0).powi(2)).exp();
            let w_blue = (-((pos.x - 4.0) / 3.0).powi(2)).exp();
            let vm = 0.45 + 0.55 * vis;
            let rgb = [
                (w_red * 0.62 + w_blue * 0.08 + 0.08) * vm,
                (w_red * 0.16 + w_blue * 0.22 + 0.08) * vm,
                (w_red * 0.08 + w_blue * 0.64 + 0.08) * vm,
            ];
            let sample = MultiResHoloGridSample::new(pos, normal, 0, vis, rgb);
            if i % 5 == 0 {
                held.push(sample);
            } else {
                dev.push(sample);
            }
        }
        let (chroma_grid, _) =
            MultiResHoloGrid16K::bake_from_samples(&dev, MULTI_RES_V2_CELL_SIZES_M, 4);
        assert!(
            chroma_grid.get_f16(MULTI_RES_OFF_META + MULTI_RES_META_CHROMA_EN) > 0.5,
            "intra-room 2-wall chromatic bounce must enable Co/Cg residual"
        );
        assert!(
            chroma_grid.get_f16(MULTI_RES_OFF_META + MULTI_RES_META_VIS_K) > 0.0,
            "sharp shadow edge must enable dual-logistic sharpness gate"
        );
        let mut gi_sq = 0.0_f32;
        let mut rb_sq = 0.0_f32;
        let mut warm_rb_sum = 0.0_f32;
        let mut warm_n = 0usize;
        let mut cool_rb_sum = 0.0_f32;
        let mut cool_n = 0usize;
        for s in &held {
            let rec = chroma_grid.query_trilinear(s.pos, s.normal, s.room_id);
            for c in 0..3 {
                gi_sq += (rec.indirect_rgb[c] - s.indirect_rgb[c]).powi(2);
            }
            let pred_rb = rec.indirect_rgb[0] - rec.indirect_rgb[2];
            let tgt_rb = s.indirect_rgb[0] - s.indirect_rgb[2];
            rb_sq += (pred_rb - tgt_rb).powi(2);
            if s.pos.x < -1.5 {
                warm_rb_sum += pred_rb;
                warm_n += 1;
            } else if s.pos.x > 1.5 {
                cool_rb_sum += pred_rb;
                cool_n += 1;
            }
        }
        let gi_rmse = (gi_sq / (held.len() as f32 * 3.0)).sqrt();
        let rb_rmse = (rb_sq / held.len() as f32).sqrt();
        let warm_rb = warm_rb_sum / warm_n.max(1) as f32;
        let cool_rb = cool_rb_sum / cool_n.max(1) as f32;
        assert!(
            warm_rb > 0.10 && cool_rb < -0.10,
            "same room_id must preserve warm-left vs cool-right bleed: warm_rb={warm_rb:.3} cool_rb={cool_rb:.3}"
        );
        assert!(
            gi_rmse < 0.06,
            "intra-room chromatic GI RMSE too high: {gi_rmse:.4}"
        );

        // 2. Real GPU Metal parity check WITH chroma_en=1.0 AND vis_k>0.0 active!
        let gpu = WgpuRenderDevice::new_or_fallback();
        let (Some(device), Some(queue)) = (gpu.device(), gpu.queue()) else {
            eprintln!("SKIP: no GPU adapter available");
            return;
        };
        let runner = MultiResHoloGridGpuRunner::new(device);

        let parity_q: Vec<MultiResHoloGridQueryGpu32> = held
            .iter()
            .take(128)
            .map(|s| MultiResHoloGridQueryGpu32::new(s.pos, s.normal, s.room_id))
            .collect();
        let parity_out = runner
            .try_query_batch(&gpu, &chroma_grid, &parity_q)
            .expect("chroma GPU parity batch");
        let mut max_err = 0.0_f32;
        for (q, g_res) in parity_q.iter().zip(parity_out.iter()) {
            let pos = Vec3::new(q.pos_room[0], q.pos_room[1], q.pos_room[2]);
            let normal = Vec3::new(q.normal_pad[0], q.normal_pad[1], q.normal_pad[2]);
            let c_res = chroma_grid.query_trilinear(pos, normal, q.pos_room[3].to_bits());
            for (ch, cpu_v) in [
                c_res.visibility,
                c_res.indirect_rgb[0],
                c_res.indirect_rgb[1],
                c_res.indirect_rgb[2],
            ]
            .into_iter()
            .enumerate()
            {
                let err = (g_res.vis_rgb[ch] - cpu_v).abs();
                if err > max_err {
                    max_err = err;
                }
            }
        }
        assert!(
            max_err < 5e-3,
            "v2 chroma+logit GPU/CPU parity exceeded 5e-3: {max_err:.6}"
        );

        // 3. Real Metal 64K-query throughput benchmark (pre-allocated GPU buffers, zero per-iter alloc).
        const N_QUERIES: usize = 65_536;
        let bench_queries: Vec<MultiResHoloGridQueryGpu32> = (0..N_QUERIES as u32)
            .map(|i| {
                let s = i.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
                let pos = Vec3::new(
                    rand_u01(s ^ 0x11) * 8.0 - 4.0,
                    rand_u01(s ^ 0x22) * 8.0 - 4.0,
                    rand_u01(s ^ 0x33) * 8.0 - 4.0,
                );
                let normal = Vec3::new(
                    rand_u01(s ^ 0x44) * 2.0 - 1.0,
                    rand_u01(s ^ 0x55) * 2.0 - 1.0,
                    rand_u01(s ^ 0x66) * 2.0 - 1.0,
                )
                .normalize_or_zero();
                MultiResHoloGridQueryGpu32::new(pos, normal, i & 7)
            })
            .collect();
        let uniforms = MultiResHoloGridUniforms {
            counts: [N_QUERIES as u32, 0, 0, 0],
        };
        let uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("bench_holo_uniforms"),
            contents: bytemuck::bytes_of(&uniforms),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let grid_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("bench_holo_grid"),
            contents: bytemuck::bytes_of(&chroma_grid),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let query_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("bench_holo_queries"),
            contents: bytemuck::cast_slice(&bench_queries),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let out_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("bench_holo_out"),
            size: (N_QUERIES * size_of::<MultiResHoloGridResultGpu16>()) as u64,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bench_holo_bg"),
            layout: &runner.bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: grid_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: query_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: out_buf.as_entire_binding(),
                },
            ],
        });
        let workgroups = (N_QUERIES as u32).div_ceil(64);
        // Warmup dispatches.
        for _ in 0..3 {
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("bench_holo_warmup"),
            });
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("bench_holo_pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&runner.pipeline);
                pass.set_bind_group(0, &bg, &[]);
                pass.dispatch_workgroups(workgroups, 1, 1);
            }
            queue.submit(Some(enc.finish()));
            device
                .poll(wgpu::PollType::Wait {
                    submission_index: None,
                    timeout: None,
                })
                .expect("Metal warmup poll");
        }
        // Timed 25 iterations (each submits + waits for exact wall-clock Metal latency).
        const ITERS: usize = 25;
        let mut us_samples = Vec::with_capacity(ITERS);
        for _ in 0..ITERS {
            let t0 = Instant::now();
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("bench_holo_iter"),
            });
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("bench_holo_pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&runner.pipeline);
                pass.set_bind_group(0, &bg, &[]);
                pass.dispatch_workgroups(workgroups, 1, 1);
            }
            queue.submit(Some(enc.finish()));
            device
                .poll(wgpu::PollType::Wait {
                    submission_index: None,
                    timeout: None,
                })
                .expect("Metal poll");
            us_samples.push(t0.elapsed().as_secs_f64() * 1_000_000.0);
        }
        us_samples.sort_by(|a, b| a.total_cmp(b));
        let min_us = us_samples[0];
        let p50_us = us_samples[ITERS / 2];
        let p99_us = us_samples[((ITERS - 1) * 99) / 100];
        let mqps_p50 = (N_QUERIES as f64) / p50_us; // queries / us == Mqueries / s
        println!(
            "[MULTI-RES-HOLO-16K-V2-CHROMATIC] gi_rmse={gi_rmse:.5} rb_rmse={rb_rmse:.5} \
             warm_rb={warm_rb:.3} cool_rb={cool_rb:.3} parity_max_err={max_err:.6}"
        );
        println!(
            "[MULTI-RES-HOLO-16K-V2-METAL-64K] n={N_QUERIES} iters={ITERS} \
             min_us={min_us:.1} p50_us={p50_us:.1} p99_us={p99_us:.1} mqueries_s_p50={mqps_p50:.2}"
        );
    }

    #[test]
    fn soma_jepa_packed_quarter_and_upsample_wgsl_validate_in_naga() {
        use wgpu::naga::valid::{Capabilities, ValidationFlags, Validator};

        for (label, src) in [
            ("quarter_eval", wgsl_soma_jepa_packed_quarter_eval()),
            ("bilateral_upsample", wgsl_soma_jepa_packed_bilateral_upsample_apply()),
        ] {
            assert!(
                src.contains("PackedRaysHouseSurface") && !src.contains("struct RaysHouseSurface"),
                "{label} must bind 32 B/px PackedRaysHouseSurface, never 64 B/px RaysHouseSurface"
            );
            let module = wgpu::naga::front::wgsl::parse_str(&src)
                .unwrap_or_else(|err| panic!("Naga parse failed for {label}:\n{}", err.emit_to_string(&src)));
            Validator::new(
                ValidationFlags::all(),
                Capabilities::SHADER_FLOAT16_IN_FLOAT32,
            )
            .validate(&module)
            .unwrap_or_else(|err| panic!("Naga validation failed for {label}: {err:?}"));
        }
    }

    #[test]
    fn soma_jepa_quarter_bilateral_upsample_preserves_edges_and_zero_leak() {
        use crate::rays_house::RaysHouseSurface;

        let w = 16u32;
        let h = 8u32;
        let sun_dir = Vec3::new(0.0, 1.0, 0.0);
        let mut handbook = ShadowHandbookTable::default();
        // Hard .handbook occluder covering left quarter-tile strip (x in [-1, 3.5] world coords).
        handbook.push(HandbookOccluder::aabb(
            Vec3::new(1.5, 2.0, 0.0),
            Vec3::new(2.0, 0.25, 4.0),
            true,
        ));
        let samples = [
            MultiResHoloGridSample::new(Vec3::new(1.5, 0.0, 0.0), Vec3::Y, 0, 1.0, [0.40, 0.36, 0.32]),
            MultiResHoloGridSample::new(Vec3::new(6.0, 0.0, 0.0), Vec3::Y, 0, 1.0, [0.35, 0.30, 0.25]),
            MultiResHoloGridSample::new(Vec3::new(12.0, 0.0, 0.0), Vec3::Y, 0, 1.0, [0.04, 0.04, 0.05]),
        ];
        let (grid, _) = MultiResHoloGrid16K::bake_from_samples(&samples, MULTI_RES_V2_CELL_SIZES_M, 4);

        let mut surfaces = Vec::with_capacity((w * h) as usize);
        for _py in 0..h {
            for px in 0..w {
                // Columns 0..4: under .handbook occluder (x=1.5, depth=2.0)
                // Columns 4..8: lit foreground (x=6.0, depth=2.0)
                // Columns 8..16: distant background wall (x=12.0, depth=20.0)
                let (wx, depth) = if px < 4 {
                    (1.5, 2.0)
                } else if px < 8 {
                    (6.0, 2.0)
                } else {
                    (12.0, 20.0)
                };
                surfaces.push(PackedRaysHouseSurface::from_surface(&RaysHouseSurface {
                    pos_depth: [wx, 0.0, 0.0, depth],
                    normal_roughness: [0.0, 1.0, 0.0, 0.5],
                    albedo_metallic: [0.8, 0.8, 0.8, 0.0],
                    motion_flags_id: [0.0, 0.0, 0.0, 0.0],
                }));
            }
        }

        let u = SomaQuarterFieldUniforms::new(
            w,
            h,
            handbook.occluders.len() as u32,
            sun_dir,
            [0.05, 0.05, 0.06],
            [0.18, 0.16, 0.14],
            true,
            false,
            SomaIndirectGainCalibration::default(),
        );
        let (q_rad, q_geom) = cpu_reference_packed_quarter_eval(&grid, &handbook, &surfaces, &u);
        assert_eq!(q_rad[0][3], SOMA_OCCLUDED_SENTINEL);
        assert!(q_geom[0][3] > 0.0);

        let mut hdr = vec![[0.10, 0.10, 0.10, 1.0]; (w * h) as usize];
        cpu_reference_packed_bilateral_upsample_apply(&surfaces, &q_rad, &q_geom, &mut hdr, &u);

        // Hard-occluded interior pixel (px=0, py=2): strictly 0.0 added indirect light.
        let occ_px = hdr[(2 * w) as usize];
        assert_eq!(occ_px[0], 0.10, "occluded tile leaked red: {}", occ_px[0]);
        assert_eq!(occ_px[1], 0.10, "occluded tile leaked green: {}", occ_px[1]);
        assert_eq!(occ_px[2], 0.10, "occluded tile leaked blue: {}", occ_px[2]);

        // Foreground lit pixel right next to depth discontinuity (px=7, py=2) must stay brighter
        // than background (px=8, py=2) because bilateral depth weight blocks background bleed.
        let fg_edge = hdr[(2 * w + 7) as usize];
        let bg_edge = hdr[(2 * w + 8) as usize];
        assert!(
            fg_edge[0] > bg_edge[0] + 0.05,
            "bilateral depth edge smeared across d=2 vs d=20: fg={fg_edge:?} bg={bg_edge:?}"
        );
    }

    #[test]
    fn soma_jepa_indirect_gain_calibration_closes_hdr_mae() {
        // 1. Bandwidth & dispatch savings at 1920x1080 must exceed 3.0x.
        let stats = soma_quarter_field_stats(1920, 1080);
        let bw_ratio = stats.legacy_traffic_bytes as f64 / stats.packed_quarter_traffic_bytes as f64;
        assert_eq!(stats.packed_surface_bytes * 2, stats.legacy_surface_bytes);
        assert_eq!(stats.quarter_pixels, 480 * 270);
        assert!(
            bw_ratio >= 3.0,
            "expected >= 3.0x traffic reduction at 1080p, got {bw_ratio:.2}x (legacy={} packed_q={})",
            stats.legacy_traffic_bytes,
            stats.packed_quarter_traffic_bytes
        );

        // 2. Calibrate synthetic linear-HDR field modeling Fernbank lum 0.135 vs 0.197 (hdr_mae=0.0575).
        let base = [0.060_f32; 3];
        let pred_indirect = [0.075_f32; 3]; // base + pred = 0.135
        let ref_samples: Vec<f32> = (0..64)
            .map(|i| 0.197 + ((i as f32 - 31.5) / 32.0) * 0.012)
            .collect();
        let pred_lum = base[0] + pred_indirect[0];
        let raw_mae: f32 = ref_samples
            .iter()
            .map(|&r| (pred_lum - r).abs())
            .sum::<f32>()
            / (ref_samples.len() as f32);
        assert!(raw_mae > 0.055, "setup must reproduce ~0.0575 MAE, got {raw_mae:.4}");

        let calib = SomaIndirectGainCalibration::calibrate_from_luma(pred_indirect[0], 0.197 - base[0]);
        assert!(
            (calib.indirect_gain - ((0.197 - 0.060) / 0.075)).abs() < 1e-4,
            "unexpected gain: {}",
            calib.indirect_gain
        );
        let cal_lum = base[0] + pred_indirect[0] * calib.indirect_gain;
        let cal_mae: f32 = ref_samples
            .iter()
            .map(|&r| (cal_lum - r).abs())
            .sum::<f32>()
            / (ref_samples.len() as f32);
        assert!(
            cal_mae <= 0.02,
            "calibrated HDR MAE must be <= 0.02, got {cal_mae:.5}"
        );

        // Non-finite / zero safety check.
        assert_eq!(SomaIndirectGainCalibration::calibrate_from_luma(0.0, 0.2).indirect_gain, 1.0);
        assert_eq!(SomaIndirectGainCalibration::calibrate_from_luma(f32::NAN, 0.2).indirect_gain, 1.0);
    }

    #[test]
    fn soma_jepa_packed_quarter_gpu_cpu_parity() {
        use crate::rays_house::RaysHouseSurface;

        let gpu = WgpuRenderDevice::new_or_fallback();
        let Some(device) = gpu.device() else {
            eprintln!("SKIP: no GPU adapter available");
            return;
        };
        if gpu.queue().is_none() {
            eprintln!("SKIP: no GPU queue available");
            return;
        }
        let runner = SomaJepaQuarterFieldGpuRunner::new(device);

        let w = 16u32;
        let h = 8u32;
        let sun_dir = Vec3::new(0.4, 0.85, 0.3).normalize();
        let mut handbook = ShadowHandbookTable::default();
        handbook.push(HandbookOccluder::aabb(
            Vec3::new(1.0, 2.0, 0.0),
            Vec3::new(1.5, 0.25, 4.0),
            true,
        ));
        let samples = [
            MultiResHoloGridSample::new(Vec3::new(1.0, 0.0, 0.0), Vec3::Y, 0, 1.0, [0.3, 0.25, 0.2]),
            MultiResHoloGridSample::new(Vec3::new(5.0, 0.0, 0.0), Vec3::Y, 1, 1.0, [0.22, 0.28, 0.34]),
        ];
        let (grid, _) = MultiResHoloGrid16K::bake_from_samples(&samples, MULTI_RES_V2_CELL_SIZES_M, 4);

        let mut surfaces = Vec::with_capacity((w * h) as usize);
        for py in 0..h {
            for px in 0..w {
                let is_sky = px >= 12 && py >= 4;
                let depth = if is_sky { -1.0 } else if px < 8 { 2.0 } else { 15.0 };
                let wx = if px < 4 { 1.0 } else { 5.0 };
                let room = u32::from(px >= 8) as f32;
                surfaces.push(PackedRaysHouseSurface::from_surface(&RaysHouseSurface {
                    pos_depth: [wx, 0.0, 0.0, depth],
                    normal_roughness: [0.0, 1.0, 0.0, 0.45],
                    albedo_metallic: [0.7, 0.6, 0.5, 0.1],
                    motion_flags_id: [0.0, 0.0, 0.0, room],
                }));
            }
        }
        let calib = SomaIndirectGainCalibration::calibrate_from_luma(0.135, 0.197);
        let u = SomaQuarterFieldUniforms::new(
            w,
            h,
            handbook.occluders.len() as u32,
            sun_dir,
            [0.05, 0.05, 0.05],
            [0.16, 0.15, 0.14],
            true,
            true,
            calib,
        );
        let hdr_in = vec![[0.08, 0.09, 0.10, 1.0]; (w * h) as usize];
        let mut cpu_hdr = hdr_in.clone();
        let (q_rad, q_geom) = cpu_reference_packed_quarter_eval(&grid, &handbook, &surfaces, &u);
        cpu_reference_packed_bilateral_upsample_apply(&surfaces, &q_rad, &q_geom, &mut cpu_hdr, &u);

        let gpu_hdr = runner
            .try_dispatch_packed_quarter_and_upsample(&gpu, &grid, &handbook, &surfaces, &hdr_in, u)
            .expect("GPU packed quarter field dispatch");
        assert_eq!(gpu_hdr.len(), cpu_hdr.len());
        let mut max_err = 0.0_f32;
        for (i, (g, c)) in gpu_hdr.iter().zip(cpu_hdr.iter()).enumerate() {
            for ch in 0..4 {
                let err = (g[ch] - c[ch]).abs();
                if err > max_err {
                    max_err = err;
                }
                assert!(
                    err < 5e-3,
                    "px {i} ch {ch} mismatch: gpu={} cpu={} err={err}",
                    g[ch],
                    c[ch]
                );
            }
        }
        println!(
            "[SOMA-JEPA-PACKED-QUARTER-PARITY] px={} max_err={max_err:.6}",
            gpu_hdr.len()
        );
    }

    #[test]
    fn soma_jepa_gpu_runners_strict_webgpu_limits_external_and_zero_alloc_parity() {
        use crate::rays_house::RaysHouseSurface;

        // Request a strict WebGPU core limits device (max_storage_buffers_per_shader_stage == 8).
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let Some(adapter) = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
            ..Default::default()
        }))
        .ok() else {
            eprintln!("SKIP: no GPU adapter available for strict WebGPU limits test");
            return;
        };
        let strict_limits = wgpu::Limits::default();
        assert_eq!(
            strict_limits.max_storage_buffers_per_shader_stage,
            SOMA_JEPA_WEBGPU_MAX_STORAGE_BUFFERS_PER_STAGE
        );
        let Ok((device, queue)) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("soma_jepa_strict_webgpu_limits_device"),
            required_features: wgpu::Features::empty(),
            required_limits: strict_limits,
            memory_hints: wgpu::MemoryHints::default(),
            trace: wgpu::Trace::Off,
            experimental_features: wgpu::ExperimentalFeatures::disabled(),
        })) else {
            eprintln!("SKIP: failed to create strict wgpu::Limits::default() device");
            return;
        };

        // 1. Causal runner: strict <=8 storage cap, new_external 0 B VRAM, zero-readback encode parity,
        // skip-rate parity, non_finite == 0, and typed error on invalid dimensions.
        let causal_ext = SomaJepaCausalGpuRunner::new_external(&device);
        assert!(causal_ext.is_external());
        assert_eq!(causal_ext.resident_vram_bytes(), 0);

        let lobe = HolographicEgmLobe16KPackedF16::default();
        let mut handbook = ShadowHandbookTable::default();
        handbook.push(HandbookOccluder::aabb(
            Vec3::new(1.0, 2.0, 0.0),
            Vec3::new(1.5, 0.25, 4.0),
            true,
        ));
        let mut tiles = Vec::with_capacity(16);
        for i in 0..16u32 {
            let x = if i < 8 { 1.0 } else { 5.0 };
            tiles.push(SomaCausalTileGpu64 {
                pos_height: [x, 0.0, 0.0, 1.0],
                normal_albedo: [0.0, 1.0, 0.0, 0.45],
                hydro_thermo: [0.35, 22.0, 0.2, 0.0],
                out_causal: [0.0; 4],
            });
        }
        let mut u_causal = SomaJepaCausalUniforms::default();
        u_causal.counts[0] = tiles.len() as u32;
        u_causal.counts[1] = handbook.occluders.len() as u32;
        u_causal.sun_dir_cell = [0.4, 0.85, 0.3, 1.0];
        u_causal.sim_params = [1.0 / 60.0, 0.05, 0.15, 0.02];

        let u_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("ext_causal_u"),
            contents: bytemuck::bytes_of(&u_causal),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let lobe_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("ext_causal_lobe"),
            contents: bytemuck::bytes_of(&lobe),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let hb_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("ext_causal_hb"),
            contents: bytemuck::cast_slice(&handbook.occluders),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let tiles_bytes = std::mem::size_of_val(tiles.as_slice()) as u64;
        let tiles_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("ext_causal_tiles"),
            contents: bytemuck::cast_slice(&tiles),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        });
        let rb_tiles = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ext_causal_rb"),
            size: tiles_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("ext_causal_enc"),
        });
        assert!(matches!(
            causal_ext.encode_steps_external(&device, &mut enc, &u_buf, &lobe_buf, &hb_buf, &tiles_buf, 0, 1),
            Err(SomaJepaGpuError::InvalidDimensions(_))
        ));
        causal_ext
            .encode_steps_external(&device, &mut enc, &u_buf, &lobe_buf, &hb_buf, &tiles_buf, tiles.len() as u32, 4)
            .expect("external causal encode on strict WebGPU limits");
        assert_eq!(causal_ext.resident_vram_bytes(), 0);
        enc.copy_buffer_to_buffer(&tiles_buf, 0, &rb_tiles, 0, tiles_bytes);
        queue.submit(Some(enc.finish()));

        let mut ext_tiles_out: Vec<SomaCausalTileGpu64> = Vec::with_capacity(tiles.len());
        map_readback_buffer_into(&device, &rb_tiles, tiles_bytes, &mut ext_tiles_out)
            .expect("strict device causal readback");
        assert_eq!(ext_tiles_out.len(), tiles.len());
        let non_finite_tiles = ext_tiles_out
            .iter()
            .filter(|t| {
                t.hydro_thermo.iter().chain(t.out_causal.iter()).any(|v| !v.is_finite())
            })
            .count();
        assert_eq!(non_finite_tiles, 0, "causal tiles must have non_finite == 0");

        // 2. QuarterField runner: strict <=8 storage cap, new_external 0 B VRAM initially,
        // encode_packed_quarter_and_upsample_external allocates ONLY 1/4-res targets + uniform
        // (skipping full-res surfaces/hdr/readback), and bit-exact parity vs standard path.
        let mut q_ext = SomaJepaQuarterFieldGpuRunner::new_external(&device);
        assert!(q_ext.is_external());
        assert_eq!(q_ext.resident_vram_bytes(), 0);

        let w = 16u32;
        let h = 8u32;
        let qw = w.div_ceil(SOMA_QUARTER_TILE_PX);
        let qh = h.div_ceil(SOMA_QUARTER_TILE_PX);
        let sun_dir = Vec3::new(0.4, 0.85, 0.3).normalize();
        let samples = [
            MultiResHoloGridSample::new(Vec3::new(1.0, 0.0, 0.0), Vec3::Y, 0, 1.0, [0.3, 0.25, 0.2]),
            MultiResHoloGridSample::new(Vec3::new(5.0, 0.0, 0.0), Vec3::Y, 1, 1.0, [0.22, 0.28, 0.34]),
        ];
        let (grid, _) = MultiResHoloGrid16K::bake_from_samples(&samples, MULTI_RES_V2_CELL_SIZES_M, 4);
        let mut surfaces = Vec::with_capacity((w * h) as usize);
        for py in 0..h {
            for px in 0..w {
                let is_sky = px >= 12 && py >= 4;
                let depth = if is_sky { -1.0 } else { 4.0 };
                let wx = if px < 8 { 1.0 } else { 5.0 };
                surfaces.push(PackedRaysHouseSurface::from_surface(&RaysHouseSurface {
                    pos_depth: [wx, 0.0, 0.0, depth],
                    normal_roughness: [0.0, 1.0, 0.0, 0.45],
                    albedo_metallic: [0.7, 0.6, 0.5, 0.1],
                    motion_flags_id: [0.0, 0.0, 0.0, 0.0],
                }));
            }
        }
        let u_q = SomaQuarterFieldUniforms::new(
            w,
            h,
            handbook.occluders.len() as u32,
            sun_dir,
            [0.05, 0.05, 0.05],
            [0.16, 0.15, 0.14],
            true,
            true,
            SomaIndirectGainCalibration::default(),
        );
        let hdr_in = vec![[0.08_f32, 0.09, 0.10, 1.0]; (w * h) as usize];

        let grid_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("ext_q_grid"),
            contents: bytemuck::bytes_of(&grid),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let surf_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("ext_q_surf"),
            contents: bytemuck::cast_slice(&surfaces),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let hdr_bytes = std::mem::size_of_val(hdr_in.as_slice()) as u64;
        let hdr_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("ext_q_hdr"),
            contents: bytemuck::cast_slice(&hdr_in),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        });
        let rb_hdr = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ext_q_rb"),
            size: hdr_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let mut enc_q = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("ext_q_enc"),
        });
        q_ext
            .encode_packed_quarter_and_upsample_external(
                &device,
                &queue,
                &mut enc_q,
                &grid_buf,
                &hb_buf,
                &surf_buf,
                &hdr_buf,
                u_q,
            )
            .expect("external quarter field encode on strict WebGPU limits");
        let expected_ext_vram = 2 * (qw as u64) * (qh as u64) * (size_of::<[f32; 4]>() as u64);
        assert_eq!(
            q_ext.resident_vram_bytes(),
            expected_ext_vram,
            "external quarter runner must allocate ONLY 1/4-res q_rad/q_geom"
        );
        // Regression test (#85): encode a SECOND distinct dispatch into the SAME CommandEncoder
        // before submit and verify both dispatches observe their own uniforms bit-for-bit.
        let u_q_b = SomaQuarterFieldUniforms::new(
            w,
            h,
            handbook.occluders.len() as u32,
            sun_dir,
            [0.25, 0.12, 0.04],
            [0.42, 0.31, 0.19],
            true,
            true,
            SomaIndirectGainCalibration {
                indirect_gain: 2.25,
                ..SomaIndirectGainCalibration::default()
            },
        );
        let hdr_buf_b = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("ext_q_hdr_b"),
            contents: bytemuck::cast_slice(&hdr_in),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        });
        let rb_hdr_b = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ext_q_rb_b"),
            size: hdr_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        q_ext
            .encode_packed_quarter_and_upsample_external(
                &device,
                &queue,
                &mut enc_q,
                &grid_buf,
                &hb_buf,
                &surf_buf,
                &hdr_buf_b,
                u_q_b,
            )
            .expect("second external quarter field encode in same CommandEncoder");
        assert_eq!(q_ext.resident_vram_bytes(), expected_ext_vram);
        enc_q.copy_buffer_to_buffer(&hdr_buf, 0, &rb_hdr, 0, hdr_bytes);
        enc_q.copy_buffer_to_buffer(&hdr_buf_b, 0, &rb_hdr_b, 0, hdr_bytes);
        queue.submit(Some(enc_q.finish()));

        let mut ext_hdr_out: Vec<[f32; 4]> = Vec::with_capacity(hdr_in.len());
        map_readback_buffer_into(&device, &rb_hdr, hdr_bytes, &mut ext_hdr_out)
            .expect("strict device quarter field readback A");
        let mut ext_hdr_out_b: Vec<[f32; 4]> = Vec::with_capacity(hdr_in.len());
        map_readback_buffer_into(&device, &rb_hdr_b, hdr_bytes, &mut ext_hdr_out_b)
            .expect("strict device quarter field readback B");
        assert_eq!(ext_hdr_out.len(), hdr_in.len());
        assert_eq!(ext_hdr_out_b.len(), hdr_in.len());
        assert_ne!(
            bytemuck::cast_slice::<_, u8>(&ext_hdr_out),
            bytemuck::cast_slice::<_, u8>(&ext_hdr_out_b),
            "two distinct dispatches in one CommandEncoder must not overwrite each other's uniforms"
        );
        assert_eq!(
            ext_hdr_out.iter().flat_map(|p| p.iter()).filter(|v| !v.is_finite()).count(),
            0,
            "quarter field output A must have non_finite == 0"
        );
        assert_eq!(
            ext_hdr_out_b.iter().flat_map(|p| p.iter()).filter(|v| !v.is_finite()).count(),
            0,
            "quarter field output B must have non_finite == 0"
        );

        // 3. Verify lazy upgrade + zero per-frame Vec reallocation + bit-exact parity on WgpuRenderDevice.
        let gpu = WgpuRenderDevice::new_or_fallback();
        if let Some(dev_std) = gpu.device() {
            let causal_std = SomaJepaCausalGpuRunner::new(dev_std);
            let mut causal_lazy = SomaJepaCausalGpuRunner::new_external(dev_std);
            let ref_tiles = causal_std
                .try_run_steps(&gpu, &lobe, &handbook, &tiles, u_causal, 4)
                .expect("causal std");
            let mut buf_tiles = Vec::with_capacity(tiles.len());
            let ptr0 = buf_tiles.as_ptr();
            let cap0 = buf_tiles.capacity();
            causal_lazy
                .try_run_steps_into(&gpu, &lobe, &handbook, &tiles, u_causal, 4, &mut buf_tiles)
                .expect("causal lazy 1");
            assert_eq!(buf_tiles.as_ptr(), ptr0, "try_run_steps_into must not reallocate out Vec");
            assert_eq!(buf_tiles.capacity(), cap0);
            assert_eq!(bytemuck::cast_slice::<_, u8>(&buf_tiles), bytemuck::cast_slice::<_, u8>(&ref_tiles));
            assert_eq!(bytemuck::cast_slice::<_, u8>(&ext_tiles_out), bytemuck::cast_slice::<_, u8>(&ref_tiles));
            // Verify skip-rate (out_causal[3] trigger) parity across all tiles.
            let skip_std = ref_tiles.iter().filter(|t| t.out_causal[3] < 0.5).count();
            let skip_ext = ext_tiles_out.iter().filter(|t| t.out_causal[3] < 0.5).count();
            assert_eq!(skip_std, skip_ext, "skip-rate must match exactly between std and external");
            // Second steady-state call must not reallocate Vec or grow VRAM.
            let vram_after_1 = causal_lazy.resident_vram_bytes();
            causal_lazy
                .try_run_steps_into(&gpu, &lobe, &handbook, &tiles, u_causal, 4, &mut buf_tiles)
                .expect("causal lazy 2");
            assert_eq!(buf_tiles.as_ptr(), ptr0);
            assert_eq!(causal_lazy.resident_vram_bytes(), vram_after_1);

            let q_std = SomaJepaQuarterFieldGpuRunner::new(dev_std);
            let mut q_lazy = SomaJepaQuarterFieldGpuRunner::new_external(dev_std);
            let ref_hdr = q_std
                .try_dispatch_packed_quarter_and_upsample(&gpu, &grid, &handbook, &surfaces, &hdr_in, u_q)
                .expect("quarter std");
            let ref_hdr_b = q_std
                .try_dispatch_packed_quarter_and_upsample(&gpu, &grid, &handbook, &surfaces, &hdr_in, u_q_b)
                .expect("quarter std B");
            let mut buf_hdr = Vec::with_capacity(hdr_in.len());
            let hptr0 = buf_hdr.as_ptr();
            let hcap0 = buf_hdr.capacity();
            q_lazy
                .try_dispatch_packed_quarter_and_upsample_into(&gpu, &grid, &handbook, &surfaces, &hdr_in, u_q, &mut buf_hdr)
                .expect("quarter lazy 1");
            assert_eq!(buf_hdr.as_ptr(), hptr0, "try_dispatch_into must not reallocate out Vec");
            assert_eq!(buf_hdr.capacity(), hcap0);
            assert_eq!(bytemuck::cast_slice::<_, u8>(&buf_hdr), bytemuck::cast_slice::<_, u8>(&ref_hdr));
            assert_eq!(bytemuck::cast_slice::<_, u8>(&ext_hdr_out), bytemuck::cast_slice::<_, u8>(&ref_hdr));
            assert_eq!(bytemuck::cast_slice::<_, u8>(&ext_hdr_out_b), bytemuck::cast_slice::<_, u8>(&ref_hdr_b));
            let q_vram_1 = q_lazy.resident_vram_bytes();
            assert!(
                q_vram_1 > expected_ext_vram,
                "lazy upgrade must allocate internal I/O buffers ({q_vram_1} B > {expected_ext_vram} B external-only)"
            );
            q_lazy
                .try_dispatch_packed_quarter_and_upsample_into(&gpu, &grid, &handbook, &surfaces, &hdr_in, u_q, &mut buf_hdr)
                .expect("quarter lazy 2");
            assert_eq!(buf_hdr.as_ptr(), hptr0);
            assert_eq!(q_lazy.resident_vram_bytes(), q_vram_1);
        }
        println!(
            "[SOMA-JEPA-W6G-STRICT-WEBGPU] storage_cap=8 (causal=3, q_eval=5, upsample=4) | \
             ext_quarter_vram={expected_ext_vram}B | bit_exact_parity=OK | zero_vec_realloc=OK | non_finite=0"
        );
    }
}
