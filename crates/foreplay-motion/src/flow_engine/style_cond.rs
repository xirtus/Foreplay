// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Style conditioning (`StyleAdapter` rank-4 FiLM) and biomechanical priors for
//! Instinct FLOW.
//!
//! `StyleAdapter` maps a 12D [`StyleVector`] through a compact rank-4 bottleneck
//! into per-neuron affine modulation `(gamma, beta)` for a hidden MLP layer:
//!
//! ```text
//! z      = proj_in * style               (4D latent)
//! dgamma = z^T * gamma_basis             (per-neuron scale delta)
//! beta   = z^T * beta_basis              (per-neuron additive shift)
//! out[j] = pre[j] * (1.0 + dgamma[j]) + beta[j]
//! ```
//!
//! Zero-initialized weights yield `dgamma = 0`, `beta = 0` (`gamma = 1`),
//! preserving exact identity when upgrading legacy `FPINST01` networks.

use crate::flow_engine::bus::StyleVector;

/// Rank of the low-rank FiLM style bottleneck.
pub const STYLE_RANK: usize = 4;

/// Compact rank-4 FiLM linear adapter for one hidden MLP layer.
///
/// Basis matrices are stored in row-major `(STYLE_RANK, out_dim)` layout so
/// applying FiLM across `out_dim` neurons is a contiguous SIMD vector multiply-add.
#[derive(Clone, Debug, PartialEq)]
pub struct StyleAdapter {
    pub out_dim: usize,
    /// Rank-4 projection from `StyleVector::DIM` (12) into 4D latent space.
    pub proj_in: [[f32; StyleVector::DIM]; STYLE_RANK],
    /// Multiplicative residual basis `(STYLE_RANK * out_dim)`.
    /// Effective scale is `1.0 + sum_r z[r] * gamma_basis[r * out_dim + j]`.
    pub gamma_basis: Vec<f32>,
    /// Additive shift basis `(STYLE_RANK * out_dim)`.
    /// Effective shift is `sum_r z[r] * beta_basis[r * out_dim + j]`.
    pub beta_basis: Vec<f32>,
}

impl StyleAdapter {
    /// Zero-residual identity adapter (`gamma = 1.0`, `beta = 0.0` for all styles).
    ///
    /// Upgrading an unconditioned `FPINST01` network with identity adapters keeps
    /// outputs bit-identical until neural fine-tuning or priors are applied.
    #[must_use]
    pub fn identity(out_dim: usize) -> Self {
        Self {
            out_dim,
            proj_in: [[0.0; StyleVector::DIM]; STYLE_RANK],
            gamma_basis: vec![0.0; STYLE_RANK * out_dim],
            beta_basis: vec![0.0; STYLE_RANK * out_dim],
        }
    }

    /// Construct a validated `StyleAdapter` from explicit rank-4 parameters.
    ///
    /// Returns `None` if basis lengths do not match `STYLE_RANK * out_dim` or
    /// any parameter is non-finite.
    #[must_use]
    pub fn new(
        out_dim: usize,
        proj_in: [[f32; StyleVector::DIM]; STYLE_RANK],
        gamma_basis: Vec<f32>,
        beta_basis: Vec<f32>,
    ) -> Option<Self> {
        let expected = STYLE_RANK.checked_mul(out_dim)?;
        if out_dim == 0 || gamma_basis.len() != expected || beta_basis.len() != expected {
            return None;
        }
        if !proj_in.iter().flatten().all(|v| v.is_finite())
            || !gamma_basis.iter().all(|v| v.is_finite())
            || !beta_basis.iter().all(|v| v.is_finite())
        {
            return None;
        }
        Some(Self { out_dim, proj_in, gamma_basis, beta_basis })
    }

    /// Deterministic biomechanical prior adapter for immediate Eris conditioning
    /// before neural fine-tuning.
    ///
    /// Maps the 12D [`StyleVector`] onto 4 orthogonal affective/mechanical axes:
    /// - Axis 0 (Arousal / Drive): `+confidence, +joy, +superhero_power, +anger, -fatigue, -sadness`
    /// - Axis 1 (Tension / Guard): `+fear, +martial_tension, +anger, -joy`
    /// - Axis 2 (Load / Gravity): `+heaviness, +fatigue, +age, -superhero_power`
    /// - Axis 3 (Lateral Asymmetry): `+injured_left, -injured_right`
    ///
    /// `strength` controls modulation amplitude (recommended `0.05..=0.20`).
    #[must_use]
    pub fn from_prior(out_dim: usize, strength: f32) -> Self {
        let s = if strength.is_finite() { strength.clamp(0.0, 1.0) } else { 0.0 };
        // StyleVector array order:
        // [0:fatigue, 1:fear, 2:confidence, 3:anger, 4:sadness, 5:joy,
        //  6:injured_left, 7:injured_right, 8:age, 9:heaviness,
        //  10:superhero_power, 11:martial_tension]
        let proj_in = [
            [-0.45, -0.15, 0.55, 0.35, -0.40, 0.45, -0.20, -0.20, -0.20, -0.25, 0.65, 0.20],
            [0.10, 0.70, -0.15, 0.50, 0.15, -0.35, 0.30, 0.30, 0.05, 0.15, 0.10, 0.75],
            [0.65, 0.10, -0.30, 0.10, 0.35, -0.25, 0.25, 0.25, 0.55, 0.75, -0.55, 0.10],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.85, -0.85, 0.0, 0.0, 0.0, 0.0],
        ];
        let mut gamma_basis = vec![0.0; STYLE_RANK * out_dim];
        let mut beta_basis = vec![0.0; STYLE_RANK * out_dim];
        let inv_n = 1.0 / (out_dim.max(1) as f32);
        for r in 0..STYLE_RANK {
            let freq = (r as f32 + 1.0) * core::f32::consts::TAU;
            let phase = (r as f32) * 1.13;
            let row = r * out_dim;
            for j in 0..out_dim {
                let t = (j as f32 + 0.5) * inv_n;
                gamma_basis[row + j] = s * (freq * t + phase).sin();
                beta_basis[row + j] = (0.5 * s) * (freq * t + phase + 0.7).cos();
            }
        }
        Self { out_dim, proj_in, gamma_basis, beta_basis }
    }

    #[inline]
    #[must_use]
    pub fn out_dim(&self) -> usize {
        self.out_dim
    }

    /// Returns `true` if all weights are zero (exact identity modulation).
    #[must_use]
    pub fn is_identity(&self) -> bool {
        self.proj_in.iter().flatten().all(|&v| v == 0.0)
            || (self.gamma_basis.iter().all(|&v| v == 0.0)
                && self.beta_basis.iter().all(|&v| v == 0.0))
    }

    /// Project a 12D [`StyleVector`] into the 4D FiLM latent vector.
    #[inline]
    #[must_use]
    pub fn latent(&self, style: &StyleVector) -> [f32; STYLE_RANK] {
        let s = style.as_array();
        let mut z = [0.0f32; STYLE_RANK];
        for r in 0..STYLE_RANK {
            let p = &self.proj_in[r];
            let a0 = p[0].mul_add(s[0], p[1].mul_add(s[1], p[2].mul_add(s[2], p[3] * s[3])));
            let a1 = p[4].mul_add(s[4], p[5].mul_add(s[5], p[6].mul_add(s[6], p[7] * s[7])));
            let a2 = p[8].mul_add(s[8], p[9].mul_add(s[9], p[10].mul_add(s[10], p[11] * s[11])));
            z[r] = (a0 + a1) + a2;
        }
        z
    }

    /// Compute per-neuron `(gamma, beta)` into caller-owned slices (zero alloc).
    ///
    /// Both `gamma_out` and `beta_out` must have length `>= self.out_dim`.
    #[inline]
    pub fn compute_film(&self, style: &StyleVector, gamma_out: &mut [f32], beta_out: &mut [f32]) {
        let n = self.out_dim.min(gamma_out.len()).min(beta_out.len());
        let z = self.latent(style);
        let (z0, z1, z2, z3) = (z[0], z[1], z[2], z[3]);
        let stride = self.out_dim;
        let g0 = &self.gamma_basis[..n];
        let g1 = &self.gamma_basis[stride..stride + n];
        let g2 = &self.gamma_basis[2 * stride..2 * stride + n];
        let g3 = &self.gamma_basis[3 * stride..3 * stride + n];
        let b0 = &self.beta_basis[..n];
        let b1 = &self.beta_basis[stride..stride + n];
        let b2 = &self.beta_basis[2 * stride..2 * stride + n];
        let b3 = &self.beta_basis[3 * stride..3 * stride + n];
        let go = &mut gamma_out[..n];
        let bo = &mut beta_out[..n];
        for j in 0..n {
            go[j] = z3.mul_add(g3[j], z2.mul_add(g2[j], z1.mul_add(g1[j], z0.mul_add(g0[j], 1.0))));
            bo[j] = z3.mul_add(b3[j], z2.mul_add(b2[j], z1.mul_add(b1[j], z0 * b0[j])));
        }
    }

    /// Apply FiLM modulation in-place: `values[j] = values[j] * (1 + dg[j]) + beta[j]`.
    #[inline]
    pub fn modulate_slice(&self, style: &StyleVector, values: &mut [f32]) {
        let n = self.out_dim.min(values.len());
        let z = self.latent(style);
        let (z0, z1, z2, z3) = (z[0], z[1], z[2], z[3]);
        let stride = self.out_dim;
        let g0 = &self.gamma_basis[..n];
        let g1 = &self.gamma_basis[stride..stride + n];
        let g2 = &self.gamma_basis[2 * stride..2 * stride + n];
        let g3 = &self.gamma_basis[3 * stride..3 * stride + n];
        let b0 = &self.beta_basis[..n];
        let b1 = &self.beta_basis[stride..stride + n];
        let b2 = &self.beta_basis[2 * stride..2 * stride + n];
        let b3 = &self.beta_basis[3 * stride..3 * stride + n];
        let v = &mut values[..n];
        for j in 0..n {
            let gamma =
                z3.mul_add(g3[j], z2.mul_add(g2[j], z1.mul_add(g1[j], z0.mul_add(g0[j], 1.0))));
            let beta = z3.mul_add(b3[j], z2.mul_add(b2[j], z1.mul_add(b1[j], z0 * b0[j])));
            v[j] = v[j].mul_add(gamma, beta);
        }
    }

    /// Fused FiLM modulation + activation in a single cache pass (zero alloc).
    ///
    /// Processes 4 neurons per iteration via `as_chunks::<4>()` so LLVM emits
    /// clean 128-bit NEON/SSE `fmla` + vectorized activation with zero bounds checks.
    #[inline]
    pub fn modulate_and_activate<F>(&self, style: &StyleVector, values: &mut [f32], act: F)
    where
        F: Fn(f32) -> f32,
    {
        let n = self.out_dim.min(values.len());
        let z = self.latent(style);
        let (z0, z1, z2, z3) = (z[0], z[1], z[2], z[3]);
        let stride = self.out_dim;
        let (g0, g0_r) = self.gamma_basis[..n].as_chunks::<4>();
        let (g1, g1_r) = self.gamma_basis[stride..stride + n].as_chunks::<4>();
        let (g2, g2_r) = self.gamma_basis[2 * stride..2 * stride + n].as_chunks::<4>();
        let (g3, g3_r) = self.gamma_basis[3 * stride..3 * stride + n].as_chunks::<4>();
        let (b0, b0_r) = self.beta_basis[..n].as_chunks::<4>();
        let (b1, b1_r) = self.beta_basis[stride..stride + n].as_chunks::<4>();
        let (b2, b2_r) = self.beta_basis[2 * stride..2 * stride + n].as_chunks::<4>();
        let (b3, b3_r) = self.beta_basis[3 * stride..3 * stride + n].as_chunks::<4>();
        let (vc, v_r) = values[..n].as_chunks_mut::<4>();

        let n4 = vc
            .len()
            .min(g0.len())
            .min(g1.len())
            .min(g2.len())
            .min(g3.len())
            .min(b0.len())
            .min(b1.len())
            .min(b2.len())
            .min(b3.len());
        for i in 0..n4 {
            let v = &mut vc[i];
            let (cg0, cg1, cg2, cg3) = (g0[i], g1[i], g2[i], g3[i]);
            let (cb0, cb1, cb2, cb3) = (b0[i], b1[i], b2[i], b3[i]);
            for k in 0..4 {
                let gamma = z3.mul_add(
                    cg3[k],
                    z2.mul_add(cg2[k], z1.mul_add(cg1[k], z0.mul_add(cg0[k], 1.0))),
                );
                let beta = z3.mul_add(
                    cb3[k],
                    z2.mul_add(cb2[k], z1.mul_add(cb1[k], z0 * cb0[k])),
                );
                v[k] = act(v[k].mul_add(gamma, beta));
            }
        }
        let rem = v_r
            .len()
            .min(g0_r.len())
            .min(g1_r.len())
            .min(g2_r.len())
            .min(g3_r.len())
            .min(b0_r.len())
            .min(b1_r.len())
            .min(b2_r.len())
            .min(b3_r.len());
        for j in 0..rem {
            let gamma = z3.mul_add(
                g3_r[j],
                z2.mul_add(g2_r[j], z1.mul_add(g1_r[j], z0.mul_add(g0_r[j], 1.0))),
            );
            let beta = z3.mul_add(
                b3_r[j],
                z2.mul_add(b2_r[j], z1.mul_add(b1_r[j], z0 * b0_r[j])),
            );
            v_r[j] = act(v_r[j].mul_add(gamma, beta));
        }
    }
}

// ---------------------------------------------------------------------------
// Biomechanical StyleVector presets (hand-authored Eris priors)
// ---------------------------------------------------------------------------

/// Baseline neutral state (all zeros -> zero FiLM residual, unity posture bias).
#[inline]
#[must_use]
pub const fn neutral() -> StyleVector {
    StyleVector {
        fatigue: 0.0,
        fear: 0.0,
        confidence: 0.0,
        anger: 0.0,
        sadness: 0.0,
        joy: 0.0,
        injured_left: 0.0,
        injured_right: 0.0,
        age: 0.0,
        heaviness: 0.0,
        superhero_power: 0.0,
        martial_tension: 0.0,
    }
}

/// Exhausted / depleted prior: slumped torso, heavy limbs, shortened slow stride.
#[inline]
#[must_use]
pub const fn fatigued() -> StyleVector {
    StyleVector {
        fatigue: 0.90,
        sadness: 0.15,
        heaviness: 0.45,
        ..neutral()
    }
}

/// Terrified / startled recoil prior: guarded hunch, elevated tense shoulders,
/// quick short choppy steps.
#[inline]
#[must_use]
pub const fn terrified() -> StyleVector {
    StyleVector {
        fatigue: 0.15,
        fear: 0.95,
        martial_tension: 0.35,
        ..neutral()
    }
}

/// Confident / assured prior: upright open chest, lifted shoulders, measured long stride.
#[inline]
#[must_use]
pub const fn confident() -> StyleVector {
    StyleVector {
        confidence: 0.90,
        joy: 0.25,
        ..neutral()
    }
}

/// Enraged / aggressive drive prior: forward lean, coiled tension, heavy driving stride,
/// lowered chin glare.
#[inline]
#[must_use]
pub const fn enraged() -> StyleVector {
    StyleVector {
        confidence: 0.45,
        anger: 0.95,
        heaviness: 0.25,
        martial_tension: 0.65,
        ..neutral()
    }
}

/// Left-side injury guarding prior: unloads left leg/arm, leans slightly right,
/// shorter slower cadence.
#[inline]
#[must_use]
pub const fn injured_left() -> StyleVector {
    StyleVector {
        fatigue: 0.35,
        fear: 0.20,
        injured_left: 0.90,
        heaviness: 0.30,
        ..neutral()
    }
}

/// Right-side injury guarding prior: unloads right leg/arm, leans slightly left,
/// shorter slower cadence.
#[inline]
#[must_use]
pub const fn injured_right() -> StyleVector {
    StyleVector {
        fatigue: 0.35,
        fear: 0.20,
        injured_right: 0.90,
        heaviness: 0.30,
        ..neutral()
    }
}

/// Apex cinematic superhero prior: commanding chest-out upright stance, lifted frame,
/// long powerful stride, elevated gaze.
#[inline]
#[must_use]
pub const fn superhero() -> StyleVector {
    StyleVector {
        confidence: 0.85,
        superhero_power: 0.95,
        martial_tension: 0.40,
        ..neutral()
    }
}

/// Coiled martial-arts combat stance prior: athletic lowered forward readiness,
/// packed shoulders, fast reactive cadence.
#[inline]
#[must_use]
pub const fn martial_coiled() -> StyleVector {
    StyleVector {
        confidence: 0.55,
        heaviness: 0.20,
        martial_tension: 0.95,
        ..neutral()
    }
}

// ---------------------------------------------------------------------------
// StyleVector -> biomechanical posture bias extractor
// ---------------------------------------------------------------------------

/// Low-dimensional kinematic posture & locomotion bias derived from a [`StyleVector`].
///
/// Designed for immediate procedural conditioning (spine pitch, shoulder height,
/// head pitch, stride length, step cadence) both standalone and alongside neural FiLM.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PostureBias {
    /// Sagittal torso pitch bias in radians (`+` forward slump/drive, `-` proud upright).
    pub spine_lean_rad: f32,
    /// Vertical shoulder depression in metres (`+` drooped/slumped, `-` raised/lifted).
    pub shoulder_drop: f32,
    /// Multiplicative stride-length factor (`1.0` neutral, `< 1.0` shorter, `> 1.0` longer).
    pub stride_scale: f32,
    /// Sagittal head pitch in radians (`+` chin down/tucked, `-` chin lifted/proud).
    pub head_pitch_rad: f32,
    /// Multiplicative step-cadence factor (`1.0` neutral, `< 1.0` slower, `> 1.0` quicker).
    pub cadence_scale: f32,
    /// Coronal trunk lean in radians (`+` leaning right to guard injured left,
    /// `-` leaning left to guard injured right).
    pub lateral_lean_rad: f32,
}

impl Default for PostureBias {
    #[inline]
    fn default() -> Self {
        Self {
            spine_lean_rad: 0.0,
            shoulder_drop: 0.0,
            stride_scale: 1.0,
            head_pitch_rad: 0.0,
            cadence_scale: 1.0,
            lateral_lean_rad: 0.0,
        }
    }
}

impl PostureBias {
    /// Extract continuous biomechanical posture biases from a [`StyleVector`].
    ///
    /// Guarantees exact identity values (`0.0` angles/drops, `1.0` scales) at
    /// [`neutral()`] and smooth clamped outputs across all combinations.
    #[inline]
    #[must_use]
    pub fn from_style(s: &StyleVector) -> Self {
        let injury = s.injured_left.max(s.injured_right);

        // Sagittal spine lean (+ forward slump/drive, - proud chest-out).
        let spine_lean_rad = (0.24 * s.fatigue
            + 0.16 * s.fear
            + 0.14 * s.sadness
            + 0.18 * s.age
            + 0.12 * s.heaviness
            + 0.15 * s.anger
            + 0.12 * s.martial_tension
            + 0.10 * injury
            - 0.10 * s.confidence
            - 0.06 * s.joy
            - 0.12 * s.superhero_power)
            .clamp(-0.25, 0.45);

        // Vertical shoulder depression in metres (+ drooped, - hunched/lifted).
        let shoulder_drop = (0.045 * s.fatigue
            + 0.032 * s.sadness
            + 0.025 * s.heaviness
            + 0.020 * s.age
            + 0.015 * injury
            - 0.035 * s.fear
            - 0.018 * s.anger
            - 0.014 * s.martial_tension
            - 0.015 * s.confidence
            - 0.024 * s.superhero_power)
            .clamp(-0.045, 0.080);

        // Stride length multiplier.
        let stride_scale = (1.0
            - 0.28 * s.fatigue
            - 0.22 * s.fear
            - 0.14 * s.sadness
            - 0.20 * s.age
            - 0.16 * s.heaviness
            - 0.30 * injury
            - 0.06 * s.martial_tension
            + 0.14 * s.confidence
            + 0.08 * s.joy
            + 0.12 * s.anger
            + 0.20 * s.superhero_power)
            .clamp(0.55, 1.35);

        // Head pitch in radians (+ chin down/tucked, - chin lifted).
        let head_pitch_rad = (0.24 * s.fatigue
            + 0.22 * s.sadness
            + 0.18 * s.fear
            + 0.14 * s.anger
            + 0.10 * s.age
            + 0.08 * injury
            + 0.06 * s.martial_tension
            - 0.12 * s.confidence
            - 0.10 * s.joy
            - 0.14 * s.superhero_power)
            .clamp(-0.35, 0.45);

        // Step cadence multiplier.
        let cadence_scale = (1.0
            - 0.25 * s.fatigue
            - 0.16 * s.sadness
            - 0.20 * s.age
            - 0.18 * s.heaviness
            - 0.24 * injury
            + 0.22 * s.fear
            + 0.18 * s.anger
            + 0.12 * s.joy
            + 0.14 * s.martial_tension
            + 0.06 * s.superhero_power)
            .clamp(0.60, 1.35);

        // Lateral guard lean away from the injured side.
        let lateral_lean_rad = (0.18 * (s.injured_left - s.injured_right)).clamp(-0.22, 0.22);

        Self {
            spine_lean_rad,
            shoulder_drop,
            stride_scale,
            head_pitch_rad,
            cadence_scale,
            lateral_lean_rad,
        }
    }
}

/// Extract kinematic [`PostureBias`] from a [`StyleVector`].
#[inline]
#[must_use]
pub fn extract_posture_bias(style: &StyleVector) -> PostureBias {
    PostureBias::from_style(style)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identity_adapter_is_exact_no_op() {
        let adapter = StyleAdapter::identity(32);
        assert!(adapter.is_identity());
        let mut gamma = [0.0f32; 32];
        let mut beta = [1.0f32; 32];
        adapter.compute_film(&enraged(), &mut gamma, &mut beta);
        assert!(gamma.iter().all(|&g| g == 1.0));
        assert!(beta.iter().all(|&b| b == 0.0));

        let orig: Vec<f32> = (0..32).map(|i| (i as f32) * 0.25 - 3.5).collect();
        let mut modulated = orig.clone();
        adapter.modulate_slice(&superhero(), &mut modulated);
        assert_eq!(orig, modulated);
    }

    #[test]
    fn prior_adapter_modulates_distinct_styles_smoothly() {
        let adapter = StyleAdapter::from_prior(64, 0.12);
        assert!(!adapter.is_identity());

        // Neutral style still yields exact identity even with non-zero adapter weights.
        let mut g_neu = [0.0f32; 64];
        let mut b_neu = [0.0f32; 64];
        adapter.compute_film(&neutral(), &mut g_neu, &mut b_neu);
        assert!(g_neu.iter().all(|&g| (g - 1.0).abs() < 1e-6));
        assert!(b_neu.iter().all(|&b| b.abs() < 1e-6));

        // Distinct presets yield distinct modulations.
        let mut g_fat = [0.0f32; 64];
        let mut b_fat = [0.0f32; 64];
        let mut g_sup = [0.0f32; 64];
        let mut b_sup = [0.0f32; 64];
        adapter.compute_film(&fatigued(), &mut g_fat, &mut b_fat);
        adapter.compute_film(&superhero(), &mut g_sup, &mut b_sup);
        let diff: f32 = g_fat
            .iter()
            .zip(&g_sup)
            .map(|(a, b)| (a - b).abs())
            .sum::<f32>();
        assert!(diff > 1.0, "expected distinct FiLM modulations, diff={diff}");

        // Smoothness under lerp: midpoint lies between endpoints.
        let mid_style = fatigued().lerp(superhero(), 0.5);
        let mut g_mid = [0.0f32; 64];
        let mut b_mid = [0.0f32; 64];
        adapter.compute_film(&mid_style, &mut g_mid, &mut b_mid);
        for j in 0..64 {
            let expected = 0.5 * (g_fat[j] + g_sup[j]);
            assert!((g_mid[j] - expected).abs() < 1e-5);
        }
    }

    #[test]
    fn posture_bias_matches_biomechanical_priors() {
        let n = extract_posture_bias(&neutral());
        assert_eq!(n, PostureBias::default());

        let fat = extract_posture_bias(&fatigued());
        assert!(fat.spine_lean_rad > 0.15);
        assert!(fat.shoulder_drop > 0.03);
        assert!(fat.stride_scale < 0.8);
        assert!(fat.head_pitch_rad > 0.15);
        assert!(fat.cadence_scale < 0.8);

        let sup = extract_posture_bias(&superhero());
        assert!(sup.spine_lean_rad < 0.0);
        assert!(sup.shoulder_drop < 0.0);
        assert!(sup.stride_scale > 1.15);
        assert!(sup.head_pitch_rad < 0.0);

        let ter = extract_posture_bias(&terrified());
        assert!(ter.shoulder_drop < 0.0, "terrified hunches shoulders up");
        assert!(ter.cadence_scale > 1.05, "terrified takes quick choppy steps");
        assert!(ter.stride_scale < 0.85);

        let il = extract_posture_bias(&injured_left());
        let ir = extract_posture_bias(&injured_right());
        assert!(il.lateral_lean_rad > 0.1);
        assert!((il.lateral_lean_rad + ir.lateral_lean_rad).abs() < 1e-6);

        let conf = extract_posture_bias(&confident());
        let enr = extract_posture_bias(&enraged());
        let coil = extract_posture_bias(&martial_coiled());
        assert!(conf.stride_scale > 1.05);
        assert!(enr.spine_lean_rad > 0.1 && enr.cadence_scale > 1.1);
        assert!(coil.spine_lean_rad > 0.05 && coil.cadence_scale > 1.05);
    }

    #[test]
    fn adapter_new_rejects_bad_lengths_and_non_finite() {
        assert!(StyleAdapter::new(0, [[0.0; 12]; 4], vec![], vec![]).is_none());
        assert!(StyleAdapter::new(8, [[0.0; 12]; 4], vec![0.0; 10], vec![0.0; 32]).is_none());
        let mut bad_g = vec![0.0; 32];
        bad_g[3] = f32::NAN;
        assert!(StyleAdapter::new(8, [[0.0; 12]; 4], bad_g, vec![0.0; 32]).is_none());
    }
}
