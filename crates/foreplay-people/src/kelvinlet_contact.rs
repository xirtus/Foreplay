// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Analytic + residual regularized Kelvinlet volumetric soft-tissue indentation.
//!
//! Implements closed-form regularized elastostatic Kelvinlets (*Grab*, *Press*,
//! *Pinch*, *Twist*) with an optional compact nonlinear residual correction
//! inspired by *Neural-Augmented Kelvinlet* (arXiv:2506.08043, AAAI-26), plus
//! hyperelastic large-strain saturation and per-vertex shear-modulus modulation.
//!
//! All evaluation paths (`sample_displacement`, `sample_displacement_with_modulus`,
//! and `deform_positions_into`) perform zero heap allocations in steady state.

#![forbid(unsafe_code)]

use bevy_math::{Mat3, Vec3};

const INV_4_PI: f32 = 1.0 / (4.0 * std::f32::consts::PI);
const MIN_SHEAR_KPA: f32 = 0.05;
const MAX_POISSON_RATIO: f32 = 0.494_9;
const MIN_EPS_M: f32 = 0.002;
const DEFAULT_EPS_M: f32 = 0.015;
const DEFAULT_POISSON: f32 = 0.47;
const MIN_VEC_LEN: f32 = 1.0e-9;
const MIN_VEC_LEN_SQ: f32 = MIN_VEC_LEN * MIN_VEC_LEN;

/// Ratio between the wider rebound Kelvinlet radius and the core press radius.
const PRESS_REBOUND_ALPHA: f32 = 1.5;
/// Gain on the exact directional-derivative radial bulge ring for `Press`.
const PRESS_BULGE_GAIN: f32 = 0.25;
/// Saturation cap multiplier relative to each active contact's regularization radius.
const HYPERELASTIC_DISP_FACTOR: f32 = 2.0;

/// Linear and hyperelastic soft-tissue material parameters.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TissueElasticity {
    /// Shear modulus in kilopascals (`kPa`). Lower values are softer.
    pub shear_modulus_kpa: f32,
    /// Poisson's ratio, clamped strictly below `0.495` to preserve stability.
    pub poisson_ratio: f32,
    /// Minimum Kelvinlet regularization radius in meters (`>= 0.002`).
    pub eps_m: f32,
    /// Large-strain hyperelastic saturation blend in `0.0..=1.0`.
    pub nonlinearity: f32,
}

impl TissueElasticity {
    /// Soft subcutaneous adipose tissue preset.
    #[inline]
    pub fn adipose() -> Self {
        Self {
            shear_modulus_kpa: 2.0,
            poisson_ratio: 0.48,
            eps_m: DEFAULT_EPS_M,
            nonlinearity: 0.30,
        }
    }

    /// Relaxed-to-moderate skeletal muscle tissue preset.
    #[inline]
    pub fn muscle() -> Self {
        Self {
            shear_modulus_kpa: 12.0,
            poisson_ratio: 0.47,
            eps_m: DEFAULT_EPS_M,
            nonlinearity: 0.25,
        }
    }

    /// Dermal skin layer preset.
    #[inline]
    pub fn dermis() -> Self {
        Self {
            shear_modulus_kpa: 80.0,
            poisson_ratio: 0.45,
            eps_m: DEFAULT_EPS_M,
            nonlinearity: 0.20,
        }
    }

    /// Stiff hyaline/elastic cartilage preset.
    #[inline]
    pub fn cartilage() -> Self {
        Self {
            shear_modulus_kpa: 500.0,
            poisson_ratio: 0.42,
            eps_m: DEFAULT_EPS_M,
            nonlinearity: 0.15,
        }
    }

    /// Returns a sanitized copy with finite, in-range elastic constants.
    #[inline]
    pub fn sanitized(self) -> Self {
        let shear_modulus_kpa = if self.shear_modulus_kpa.is_finite() {
            self.shear_modulus_kpa.max(MIN_SHEAR_KPA)
        } else {
            Self::muscle().shear_modulus_kpa
        };
        let poisson_ratio = if self.poisson_ratio.is_finite() {
            self.poisson_ratio.clamp(0.0, MAX_POISSON_RATIO)
        } else {
            DEFAULT_POISSON
        };
        let eps_m = if self.eps_m.is_finite() && self.eps_m > 0.0 {
            self.eps_m.max(MIN_EPS_M)
        } else {
            DEFAULT_EPS_M
        };
        let nonlinearity = if self.nonlinearity.is_finite() {
            self.nonlinearity.clamp(0.0, 1.0)
        } else {
            0.0
        };
        Self {
            shear_modulus_kpa,
            poisson_ratio,
            eps_m,
            nonlinearity,
        }
    }
}

impl Default for TissueElasticity {
    #[inline]
    fn default() -> Self {
        Self::muscle()
    }
}

/// Fundamental regularized Kelvinlet brush type.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum KelvinletBrush {
    /// Localized point force pulling tissue in the force direction.
    Grab,
    /// Normal indentation producing a central depression and bulge ring.
    Press,
    /// Traceless symmetric dipole pulling radially inward around the contact axis.
    Pinch,
    /// Divergence-free torsional curl field around the contact axis.
    Twist,
}

/// Single localized contact load driving the Kelvinlet deformer.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KelvinletContact {
    /// Brush kernel used to evaluate this contact.
    pub brush: KelvinletBrush,
    /// World/local contact center in meters.
    pub center: Vec3,
    /// Force vector (`N`) for `Grab`/`Press`, strength carrier for `Pinch`,
    /// or torque/twist axis vector (`N·m`) for `Twist`.
    pub force_or_axis: Vec3,
    /// Contact footprint radius in meters; effective `eps = max(eps_m, radius_m)`.
    pub radius_m: f32,
    /// Multiplicative stiffness factor on shear modulus (`1.0` = neutral).
    pub stiffness_scale: f32,
}

/// Compact optional 3D nonlinear residual correction layered on analytic Kelvinlets.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct KelvinletResidualWeights {
    /// Global scalar multiplier on the residual correction (`0.0` disables it).
    pub scale: f32,
    /// Isotropic radial bias concentrated near the contact core.
    pub radial_bias: f32,
    /// Additional gain on the peripheral bulge-ring profile (`r / eps ≈ 1.8`).
    pub bulge_ring_gain: f32,
}

/// Summary metrics returned by [`KelvinletDeformer::deform_positions_into`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct KelvinletReport {
    /// Maximum displacement magnitude across all output vertices in meters.
    pub max_disp_m: f32,
    /// Finite-difference Jacobian volume ratio estimate around active contacts.
    pub volume_ratio_est: f32,
    /// Number of active contacts applied to the mesh.
    pub contacts_applied: usize,
}

/// Volumetric soft-tissue deformer combining analytic regularized Kelvinlets
/// with an optional compact nonlinear residual and hyperelastic saturation.
#[derive(Clone, Debug, Default)]
pub struct KelvinletDeformer {
    elasticity: TissueElasticity,
    contacts: Vec<KelvinletContact>,
    residual: KelvinletResidualWeights,
}

impl KelvinletDeformer {
    /// Creates a new deformer configured with sanitized tissue elasticity.
    #[inline]
    pub fn new(elasticity: TissueElasticity) -> Self {
        Self {
            elasticity: elasticity.sanitized(),
            contacts: Vec::new(),
            residual: KelvinletResidualWeights::default(),
        }
    }

    /// Attaches optional residual correction weights to this deformer.
    #[inline]
    pub fn with_residual(mut self, r: KelvinletResidualWeights) -> Self {
        self.residual = KelvinletResidualWeights {
            scale: finite_or(r.scale, 0.0),
            radial_bias: finite_or(r.radial_bias, 0.0),
            bulge_ring_gain: finite_or(r.bulge_ring_gain, 0.0),
        };
        self
    }

    /// Removes all active contacts while retaining capacity.
    #[inline]
    pub fn clear(&mut self) {
        self.contacts.clear();
    }

    /// Appends a contact after sanitizing non-finite or non-positive parameters.
    pub fn push_contact(&mut self, c: KelvinletContact) {
        let center = if c.center.is_finite() {
            c.center
        } else {
            Vec3::ZERO
        };
        let force_or_axis = if c.force_or_axis.is_finite() {
            c.force_or_axis
        } else {
            Vec3::ZERO
        };
        let radius_m = if c.radius_m.is_finite() && c.radius_m > 0.0 {
            c.radius_m
        } else {
            0.0
        };
        let stiffness_scale = if c.stiffness_scale.is_finite() && c.stiffness_scale > 0.0 {
            c.stiffness_scale
        } else {
            1.0
        };
        self.contacts.push(KelvinletContact {
            brush: c.brush,
            center,
            force_or_axis,
            radius_m,
            stiffness_scale,
        });
    }

    /// Returns the slice of currently queued contacts.
    #[inline]
    pub fn contacts(&self) -> &[KelvinletContact] {
        &self.contacts
    }

    /// Returns the active sanitized tissue elasticity.
    #[inline]
    pub fn elasticity(&self) -> TissueElasticity {
        self.elasticity
    }

    /// Replaces the tissue elasticity after sanitizing its fields.
    #[inline]
    pub fn set_elasticity(&mut self, e: TissueElasticity) {
        self.elasticity = e.sanitized();
    }

    /// Samples the total displacement at `p` using the deformer's base shear modulus.
    #[inline]
    pub fn sample_displacement(&self, p: Vec3) -> Vec3 {
        self.sample_displacement_with_modulus(p, self.elasticity.shear_modulus_kpa)
    }

    /// Samples the total displacement at `p` using a per-vertex local shear modulus
    /// in kilopascals (`kPa`), enabling heterogeneous fascia/muscle/fat modulation.
    pub fn sample_displacement_with_modulus(&self, p: Vec3, local_shear_kpa: f32) -> Vec3 {
        if !p.is_finite() || self.contacts.is_empty() {
            return Vec3::ZERO;
        }

        let base_e = self.elasticity.sanitized();
        let base_shear_kpa = if local_shear_kpa.is_finite() && local_shear_kpa > 0.0 {
            local_shear_kpa.max(MIN_SHEAR_KPA)
        } else {
            base_e.shear_modulus_kpa
        };
        let nu = base_e.poisson_ratio;
        let b_over_a = 0.25 / (1.0 - nu);
        let res_scale = finite_or(self.residual.scale, 0.0);
        let has_residual = res_scale != 0.0;

        let mut total = Vec3::ZERO;

        for c in &self.contacts {
            if !c.center.is_finite() || !c.force_or_axis.is_finite() {
                continue;
            }
            let f = c.force_or_axis;
            let f_sq = f.length_squared();
            if !f_sq.is_finite() || f_sq <= MIN_VEC_LEN_SQ {
                continue;
            }
            let f_mag = f_sq.sqrt();

            let stiffness_scale = if c.stiffness_scale.is_finite() && c.stiffness_scale > 0.0 {
                c.stiffness_scale
            } else {
                1.0
            };
            let mu_pa = base_shear_kpa * 1000.0 * stiffness_scale;
            if !mu_pa.is_finite() || mu_pa <= 0.0 {
                continue;
            }

            let radius_m = if c.radius_m.is_finite() && c.radius_m > 0.0 {
                c.radius_m
            } else {
                0.0
            };
            let eps = base_e.eps_m.max(radius_m).max(MIN_EPS_M);
            let eps_sq = eps * eps;

            let a = INV_4_PI / mu_pa;
            let b = a * b_over_a;
            let r = p - c.center;

            let mut u = match c.brush {
                KelvinletBrush::Grab => eval_grab(r, f, eps_sq, a, b),
                KelvinletBrush::Press => {
                    let f_dir = f / f_mag;
                    let eps2 = PRESS_REBOUND_ALPHA * eps;
                    let eps2_sq = eps2 * eps2;
                    // Subtracting a tighter Kelvinlet from a wider one yields a central
                    // depression plus a localized upward rim rebound; adding the scaled
                    // directional derivative creates the outward radial bulge ring while
                    // keeping divergence proportional to (2b - a) -> 0 as ν -> 0.5.
                    let axial = eval_grab(r, f, eps2_sq, a, b) - eval_grab(r, f, eps_sq, a, b);
                    let bulge = eval_grab_directional_deriv(r, f, f_dir, eps_sq, a, b)
                        * (PRESS_BULGE_GAIN * eps);
                    axial + bulge
                }
                KelvinletBrush::Pinch => eval_pinch(r, f / f_mag, f_mag, eps_sq, a, b),
                KelvinletBrush::Twist => {
                    let r_eps_sq = r.length_squared() + eps_sq;
                    let inv_r = 1.0 / r_eps_sq.sqrt();
                    let inv_r3 = inv_r / r_eps_sq;
                    f.cross(r) * (0.5 * a * inv_r3)
                }
            };

            if has_residual {
                let r_len = r.length();
                if r_len.is_finite() {
                    let q = r_len / eps;
                    let ring_arg = q - 1.5;
                    let ring_env = (-0.5 * ring_arg * ring_arg).exp();
                    let radial_core = finite_or(self.residual.radial_bias, 0.0) / (1.0 + q * q);
                    let radial_ring = finite_or(self.residual.bulge_ring_gain, 0.0) * ring_env;
                    let amp = a * f_mag / eps;
                    // Multiplying by (r / eps) = q * (r / r_len) keeps the radial bias
                    // C-infinity smooth through r = 0 with zero strain singularity.
                    let res_coeff = res_scale * (radial_core + radial_ring) * (amp / eps);
                    if res_coeff.is_finite() {
                        u += r * res_coeff;
                    }
                }
            }

            if u.is_finite() {
                let max_disp = HYPERELASTIC_DISP_FACTOR * eps;
                let u_sat = saturate_displacement(u, max_disp, base_e.nonlinearity);
                if u_sat.is_finite() {
                    total += u_sat;
                }
            }
        }

        if total.is_finite() {
            total
        } else {
            Vec3::ZERO
        }
    }

    /// Deforms `rest_pos` into `out_pos` in place with zero heap allocations and
    /// estimates the local Jacobian volume ratio around active contacts.
    pub fn deform_positions_into(
        &self,
        rest_pos: &[Vec3],
        out_pos: &mut [Vec3],
    ) -> KelvinletReport {
        let count = rest_pos.len().min(out_pos.len());
        let mut active_contacts = 0_usize;
        for c in &self.contacts {
            if c.center.is_finite()
                && c.force_or_axis.is_finite()
                && c.force_or_axis.length_squared() > MIN_VEC_LEN_SQ
            {
                active_contacts += 1;
            }
        }

        if active_contacts == 0 {
            for i in 0..count {
                let p = rest_pos[i];
                out_pos[i] = if p.is_finite() { p } else { Vec3::ZERO };
            }
            return KelvinletReport {
                max_disp_m: 0.0,
                volume_ratio_est: 1.0,
                contacts_applied: 0,
            };
        }

        let mut max_disp_sq = 0.0_f32;
        for i in 0..count {
            let p = rest_pos[i];
            if !p.is_finite() {
                out_pos[i] = Vec3::ZERO;
                continue;
            }
            let disp = self.sample_displacement(p);
            if disp.is_finite() {
                let d_sq = disp.length_squared();
                if d_sq.is_finite() && d_sq > max_disp_sq {
                    max_disp_sq = d_sq;
                }
                let deformed = p + disp;
                out_pos[i] = if deformed.is_finite() { deformed } else { p };
            } else {
                out_pos[i] = p;
            }
        }

        let volume_ratio_est = self.estimate_volume_ratio();
        KelvinletReport {
            max_disp_m: max_disp_sq.sqrt(),
            volume_ratio_est,
            contacts_applied: active_contacts,
        }
    }

    fn estimate_volume_ratio(&self) -> f32 {
        let base_e = self.elasticity.sanitized();
        let mut det_sum = 0.0_f32;
        let mut det_count = 0_usize;

        for c in &self.contacts {
            if !c.center.is_finite() || !c.force_or_axis.is_finite() {
                continue;
            }
            let f_sq = c.force_or_axis.length_squared();
            if !f_sq.is_finite() || f_sq <= MIN_VEC_LEN_SQ {
                continue;
            }
            let radius_m = if c.radius_m.is_finite() && c.radius_m > 0.0 {
                c.radius_m
            } else {
                0.0
            };
            let eps = base_e.eps_m.max(radius_m).max(MIN_EPS_M);
            let dir = c.force_or_axis / f_sq.sqrt();
            let perp = orthogonal_unit(dir);
            let h = (eps * 0.05).max(1.0e-4);

            let samples = [c.center + dir * eps, c.center + perp * eps];
            for sample in samples {
                let det = self.jacobian_det_at(sample, h);
                if det.is_finite() {
                    det_sum += det;
                    det_count += 1;
                }
            }
        }

        if det_count == 0 {
            1.0
        } else {
            det_sum / (det_count as f32)
        }
    }

    #[inline]
    fn jacobian_det_at(&self, p: Vec3, h: f32) -> f32 {
        let inv_2h = 0.5 / h;
        let jx = (self.sample_displacement(p + Vec3::X * h)
            - self.sample_displacement(p - Vec3::X * h))
            * inv_2h;
        let jy = (self.sample_displacement(p + Vec3::Y * h)
            - self.sample_displacement(p - Vec3::Y * h))
            * inv_2h;
        let jz = (self.sample_displacement(p + Vec3::Z * h)
            - self.sample_displacement(p - Vec3::Z * h))
            * inv_2h;
        let grad = Mat3::from_cols(Vec3::X + jx, Vec3::Y + jy, Vec3::Z + jz);
        grad.determinant()
    }
}

#[inline]
fn eval_grab(r: Vec3, f: Vec3, eps_sq: f32, a: f32, b: f32) -> Vec3 {
    let r_eps_sq = r.length_squared() + eps_sq;
    let inv_r = 1.0 / r_eps_sq.sqrt();
    let inv_r3 = inv_r / r_eps_sq;
    let f_dot_r = f.dot(r);
    let coeff_f = (a - b) * inv_r + 0.5 * a * eps_sq * inv_r3;
    let coeff_r = b * f_dot_r * inv_r3;
    f * coeff_f + r * coeff_r
}

#[inline]
fn eval_grab_directional_deriv(r: Vec3, f: Vec3, dir: Vec3, eps_sq: f32, a: f32, b: f32) -> Vec3 {
    let r_eps_sq = r.length_squared() + eps_sq;
    let inv_r = 1.0 / r_eps_sq.sqrt();
    let inv_r3 = inv_r / r_eps_sq;
    let inv_r5 = inv_r3 / r_eps_sq;
    let f_dot_r = f.dot(r);
    let d_dot_r = dir.dot(r);
    let f_dot_d = f.dot(dir);

    let f_coeff = -((a - b) * d_dot_r * inv_r3 + 1.5 * a * eps_sq * d_dot_r * inv_r5);
    let r_coeff = b * (f_dot_d * inv_r3 - 3.0 * f_dot_r * d_dot_r * inv_r5);
    let d_coeff = b * f_dot_r * inv_r3;
    f * f_coeff + r * r_coeff + dir * d_coeff
}

#[inline]
fn eval_pinch(r: Vec3, axis: Vec3, f_mag: f32, eps_sq: f32, a: f32, b: f32) -> Vec3 {
    let r_len_sq = r.length_squared();
    let r_eps_sq = r_len_sq + eps_sq;
    let inv_r = 1.0 / r_eps_sq.sqrt();
    let inv_r3 = inv_r / r_eps_sq;
    let axis_sq = axis.length_squared();
    if axis_sq.is_finite() && axis_sq > MIN_VEC_LEN_SQ {
        // Exact de Goes & James (2017) traceless symmetric Pinch dipole:
        // F = f_mag * (3 n n^T - I), so tr(F) = 0, div(u) is proportional to (a - 2b) -> 0
        // as ν -> 0.5, and displacement magnitude stays strong in the incompressible limit.
        let n = axis / axis_sq.sqrt();
        let n_dot_r = n.dot(r);
        let f_r = (n * (3.0 * n_dot_r) - r) * f_mag;
        let r_f_r = (3.0 * n_dot_r * n_dot_r - r_len_sq) * f_mag;
        let inv_r5 = inv_r3 / r_eps_sq;
        f_r * ((a - 2.0 * b) * inv_r3 + 1.5 * a * eps_sq * inv_r5) + r * (3.0 * b * r_f_r * inv_r5)
    } else {
        let reg = inv_r3 * (1.0 + 1.5 * eps_sq / r_eps_sq);
        r * ((2.0 * b - a) * f_mag * reg)
    }
}

#[inline]
fn saturate_displacement(disp: Vec3, max_disp: f32, nonlinearity: f32) -> Vec3 {
    if !nonlinearity.is_finite()
        || nonlinearity <= 1.0e-5
        || !max_disp.is_finite()
        || max_disp <= 0.0
    {
        return disp;
    }
    let mag_sq = disp.length_squared();
    if !mag_sq.is_finite() {
        return Vec3::ZERO;
    }
    if mag_sq <= MIN_VEC_LEN_SQ {
        return disp;
    }
    let mag = mag_sq.sqrt();
    // Scaling the cap inversely with nonlinearity preserves a smooth C-infinity
    // limit to exact linear response as nonlinearity -> 0 while strictly bounding
    // arbitrarily large forces for every nonlinearity > 0.
    let effective_cap = max_disp / nonlinearity;
    if !effective_cap.is_finite() || effective_cap <= 0.0 {
        return disp;
    }
    let sat_mag = effective_cap * (mag / effective_cap).tanh();
    disp * (sat_mag / mag)
}

#[inline]
fn orthogonal_unit(unit: Vec3) -> Vec3 {
    let ref_axis = if unit.y.abs() < 0.9 {
        Vec3::Y
    } else {
        Vec3::X
    };
    let perp = unit.cross(ref_axis);
    let len_sq = perp.length_squared();
    if len_sq > 1.0e-12 {
        perp / len_sq.sqrt()
    } else {
        Vec3::Z
    }
}

#[inline]
fn finite_or(value: f32, fallback: f32) -> f32 {
    if value.is_finite() {
        value
    } else {
        fallback
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn linear_elasticity(shear_kpa: f32, poisson: f32) -> TissueElasticity {
        TissueElasticity {
            shear_modulus_kpa: shear_kpa,
            poisson_ratio: poisson,
            eps_m: 0.03,
            nonlinearity: 0.0,
        }
    }

    #[test]
    fn grab_closed_form_decay_and_symmetry() {
        let mut deformer = KelvinletDeformer::new(linear_elasticity(12.0, 0.45));
        let center = Vec3::new(0.1, 0.2, -0.1);
        deformer.push_contact(KelvinletContact {
            brush: KelvinletBrush::Grab,
            center,
            force_or_axis: Vec3::new(0.0, 4.0, 0.0),
            radius_m: 0.03,
            stiffness_scale: 1.0,
        });

        let r_pos = Vec3::new(0.04, 0.02, -0.03);
        let u_pos = deformer.sample_displacement(center + r_pos);
        let u_neg = deformer.sample_displacement(center - r_pos);
        assert!(
            (u_pos - u_neg).length() < 1.0e-6,
            "grab kernel must be even around center: {u_pos:?} vs {u_neg:?}"
        );

        let d0 = deformer.sample_displacement(center).length();
        let d1 = deformer.sample_displacement(center + Vec3::X * 0.04).length();
        let d2 = deformer.sample_displacement(center + Vec3::X * 0.10).length();
        let d3 = deformer.sample_displacement(center + Vec3::X * 0.25).length();
        assert!(d0 > d1 && d1 > d2 && d2 > d3 && d3 > 0.0);
    }

    #[test]
    fn near_incompressible_volume_ratio_close_to_one() {
        let mut deformer = KelvinletDeformer::new(linear_elasticity(12.0, 0.48));
        deformer.push_contact(KelvinletContact {
            brush: KelvinletBrush::Grab,
            center: Vec3::ZERO,
            force_or_axis: Vec3::new(0.0, 2.0, 0.0),
            radius_m: 0.03,
            stiffness_scale: 1.0,
        });

        let rest = [
            Vec3::ZERO,
            Vec3::new(0.02, 0.0, 0.0),
            Vec3::new(0.0, 0.03, 0.0),
            Vec3::new(0.0, -0.03, 0.02),
        ];
        let mut out = [Vec3::ZERO; 4];
        let report = deformer.deform_positions_into(&rest, &mut out);
        assert_eq!(report.contacts_applied, 1);
        assert!(
            (0.98..=1.02).contains(&report.volume_ratio_est),
            "expected near-incompressible ratio in 0.98..=1.02, got {}",
            report.volume_ratio_est
        );
    }

    #[test]
    fn press_creates_central_depression_and_peripheral_bulge_ring() {
        let eps = 0.03;
        let mut deformer = KelvinletDeformer::new(linear_elasticity(8.0, 0.48));
        let normal = Vec3::Y;
        deformer.push_contact(KelvinletContact {
            brush: KelvinletBrush::Press,
            center: Vec3::ZERO,
            force_or_axis: normal * 3.0,
            radius_m: eps,
            stiffness_scale: 1.0,
        });

        let u_center = deformer.sample_displacement(Vec3::ZERO);
        assert!(
            u_center.dot(normal) < 0.0,
            "press center must depress negatively along force dir, got {u_center:?}"
        );

        let rim_r = Vec3::new(2.5 * eps, 0.0, 0.0);
        let u_rim = deformer.sample_displacement(rim_r);
        assert!(
            u_rim.dot(rim_r.normalize()) > 0.0,
            "press rim must bulge radially outward, got {u_rim:?}"
        );
        assert!(
            u_rim.dot(normal) > 0.0,
            "press rim must rebound positively along force dir, got {u_rim:?}"
        );
    }

    #[test]
    fn twist_curl_strictly_orthogonal_to_r_and_omega() {
        let mut deformer = KelvinletDeformer::new(linear_elasticity(10.0, 0.47));
        let center = Vec3::new(-0.05, 0.12, 0.08);
        let omega = Vec3::new(0.3, 1.0, -0.5);
        deformer.push_contact(KelvinletContact {
            brush: KelvinletBrush::Twist,
            center,
            force_or_axis: omega,
            radius_m: 0.03,
            stiffness_scale: 1.0,
        });

        let offsets = [
            Vec3::new(0.04, 0.01, 0.02),
            Vec3::new(-0.02, 0.05, -0.01),
            Vec3::new(0.01, -0.03, 0.06),
        ];
        for r in offsets {
            let u = deformer.sample_displacement(center + r);
            let u_len = u.length();
            assert!(u_len > 1.0e-7, "twist displacement should be non-zero");
            assert!(
                u.dot(r).abs() < 1.0e-5 * u_len * r.length(),
                "twist must be orthogonal to r: dot={}",
                u.dot(r)
            );
            assert!(
                u.dot(omega).abs() < 1.0e-5 * u_len * omega.length(),
                "twist must be orthogonal to omega: dot={}",
                u.dot(omega)
            );
        }

        let det = deformer.jacobian_det_at(center + offsets[0], 0.0015);
        assert!(
            (det - 1.0).abs() < 1.0e-3,
            "twist curl field should be divergence-free, got det={det}"
        );
    }

    #[test]
    fn pinch_symmetric_radial_pull_toward_center() {
        let mut deformer = KelvinletDeformer::new(linear_elasticity(20.0, 0.49));
        let center = Vec3::new(0.2, -0.1, 0.05);
        deformer.push_contact(KelvinletContact {
            brush: KelvinletBrush::Pinch,
            center,
            force_or_axis: Vec3::new(0.0, 0.5, 0.0),
            radius_m: 0.03,
            stiffness_scale: 1.0,
        });

        let r = Vec3::new(0.04, 0.01, -0.02);
        let u_pos = deformer.sample_displacement(center + r);
        let u_neg = deformer.sample_displacement(center - r);
        let u_len = u_pos.length();
        assert!(u_len > 1.0e-7, "pinch displacement should be non-zero");
        assert!(
            (u_pos + u_neg).length() < 1.0e-5 * u_len,
            "pinch must be odd-symmetric around center"
        );
        assert!(
            u_pos.dot(r) < 0.0,
            "pinch must pull inward toward center, got {u_pos:?}"
        );

        let r_eq = Vec3::new(0.04, 0.0, -0.02);
        let u_eq = deformer.sample_displacement(center + r_eq);
        assert!(u_eq.dot(r_eq) < 0.0, "equatorial pinch must pull inward");
        assert!(
            u_eq.cross(r_eq).length() < 1.0e-5 * u_eq.length() * r_eq.length(),
            "equatorial pinch displacement must be strictly radial"
        );

        let r_ax = Vec3::new(0.0, 0.04, 0.0);
        let u_ax = deformer.sample_displacement(center + r_ax);
        assert!(
            u_ax.dot(r_ax) > 0.0,
            "traceless pinch must extend along the pinch axis, got {u_ax:?}"
        );
        assert!(
            u_ax.cross(r_ax).length() < 1.0e-5 * u_ax.length() * r_ax.length(),
            "axial pinch displacement must be aligned with the pinch axis"
        );

        let det = deformer.jacobian_det_at(center + r_eq, 0.0015);
        assert!(
            (0.98..=1.02).contains(&det),
            "traceless pinch should preserve volume near nu = 0.49, got det={det}"
        );
    }

    #[test]
    fn pinch_near_incompressible_strength_and_volume_ratio() {
        let contact = KelvinletContact {
            brush: KelvinletBrush::Pinch,
            center: Vec3::ZERO,
            force_or_axis: Vec3::new(0.0, 0.5, 0.0),
            radius_m: 0.03,
            stiffness_scale: 1.0,
        };
        let mut d_45 = KelvinletDeformer::new(linear_elasticity(20.0, 0.45));
        d_45.push_contact(contact);
        let mut d_49 = KelvinletDeformer::new(linear_elasticity(20.0, 0.49));
        d_49.push_contact(contact);

        let p = Vec3::new(0.04, 0.0, -0.02);
        let u_45 = d_45.sample_displacement(p).length();
        let u_49 = d_49.sample_displacement(p).length();
        assert!(u_45 > 1.0e-5 && u_49 > 1.0e-5);
        assert!(
            u_49 > 0.9 * u_45,
            "pinch must not collapse as nu -> 0.5: u_45={u_45}, u_49={u_49}"
        );

        let rest = [
            Vec3::ZERO,
            Vec3::new(0.02, 0.0, 0.0),
            Vec3::new(0.0, 0.03, 0.0),
        ];
        let mut out = [Vec3::ZERO; 3];
        let report = d_49.deform_positions_into(&rest, &mut out);
        assert!(
            (0.98..=1.02).contains(&report.volume_ratio_est),
            "expected near-incompressible pinch volume ratio in 0.98..=1.02, got {}",
            report.volume_ratio_est
        );
    }

    #[test]
    fn multi_contact_linear_superposition_when_linear() {
        let e = linear_elasticity(12.0, 0.46);
        let c1 = KelvinletContact {
            brush: KelvinletBrush::Grab,
            center: Vec3::new(-0.04, 0.0, 0.0),
            force_or_axis: Vec3::new(1.5, 2.0, -0.5),
            radius_m: 0.03,
            stiffness_scale: 1.0,
        };
        let c2 = KelvinletContact {
            brush: KelvinletBrush::Press,
            center: Vec3::new(0.05, 0.02, 0.01),
            force_or_axis: Vec3::new(0.0, 3.0, 0.0),
            radius_m: 0.03,
            stiffness_scale: 1.2,
        };

        let mut d1 = KelvinletDeformer::new(e);
        d1.push_contact(c1);
        let mut d2 = KelvinletDeformer::new(e);
        d2.push_contact(c2);
        let mut d12 = KelvinletDeformer::new(e);
        d12.push_contact(c1);
        d12.push_contact(c2);

        for p in [
            Vec3::ZERO,
            Vec3::new(0.02, 0.04, -0.02),
            Vec3::new(-0.06, -0.03, 0.05),
        ] {
            let sum = d1.sample_displacement(p) + d2.sample_displacement(p);
            let combined = d12.sample_displacement(p);
            assert!(
                (combined - sum).length() < 1.0e-6,
                "linear superposition failed at {p:?}: {combined:?} vs {sum:?}"
            );
        }
    }

    #[test]
    fn elasticity_preset_ordering() {
        let contact = KelvinletContact {
            brush: KelvinletBrush::Grab,
            center: Vec3::ZERO,
            force_or_axis: Vec3::new(0.0, 2.0, 0.0),
            radius_m: 0.03,
            stiffness_scale: 1.0,
        };
        let sample = |e: TissueElasticity| {
            let mut d = KelvinletDeformer::new(e);
            d.push_contact(contact);
            d.sample_displacement(Vec3::new(0.01, 0.0, 0.0)).length()
        };

        let adipose = sample(TissueElasticity::adipose());
        let muscle = sample(TissueElasticity::muscle());
        let dermis = sample(TissueElasticity::dermis());
        let cartilage = sample(TissueElasticity::cartilage());
        assert!(
            adipose > muscle && muscle > dermis && dermis > cartilage && cartilage > 0.0,
            "expected adipose > muscle > dermis > cartilage, got {adipose}, {muscle}, {dermis}, {cartilage}"
        );
    }

    #[test]
    fn nonlinear_saturation_bounds_huge_forces() {
        let radius = 0.03;
        let mut full = KelvinletDeformer::new(TissueElasticity {
            shear_modulus_kpa: 2.0,
            poisson_ratio: 0.48,
            eps_m: radius,
            nonlinearity: 1.0,
        });
        full.push_contact(KelvinletContact {
            brush: KelvinletBrush::Grab,
            center: Vec3::ZERO,
            force_or_axis: Vec3::new(0.0, 1.0e9, 0.0),
            radius_m: radius,
            stiffness_scale: 1.0,
        });

        let u_full = full.sample_displacement(Vec3::ZERO);
        let cap = HYPERELASTIC_DISP_FACTOR * radius;
        assert!(u_full.is_finite());
        assert!(
            u_full.length() <= cap + 1.0e-5,
            "saturated displacement {} exceeded cap {cap}",
            u_full.length()
        );
        assert!(u_full.length() > 0.95 * cap);

        full.set_elasticity(TissueElasticity {
            shear_modulus_kpa: 2.0,
            poisson_ratio: 0.48,
            eps_m: radius,
            nonlinearity: 0.5,
        });
        let u_half = full.sample_displacement(Vec3::ZERO);
        assert!(u_half.is_finite());
        assert!(u_half.length() <= cap * 2.0 + 1.0e-5);
    }

    #[test]
    fn sanitizes_nan_inf_and_non_positive_parameters() {
        let bad_e = TissueElasticity {
            shear_modulus_kpa: f32::NAN,
            poisson_ratio: 0.99,
            eps_m: -5.0,
            nonlinearity: f32::INFINITY,
        };
        let mut deformer = KelvinletDeformer::new(bad_e);
        assert!(deformer.elasticity().poisson_ratio < 0.495);
        assert!(deformer.elasticity().eps_m >= MIN_EPS_M);
        assert!(deformer.elasticity().shear_modulus_kpa >= MIN_SHEAR_KPA);
        assert_eq!(deformer.elasticity().nonlinearity, 0.0);

        deformer.push_contact(KelvinletContact {
            brush: KelvinletBrush::Press,
            center: Vec3::new(f32::NAN, 0.0, 0.0),
            force_or_axis: Vec3::new(0.0, f32::INFINITY, 0.0),
            radius_m: -1.0,
            stiffness_scale: 0.0,
        });
        deformer.push_contact(KelvinletContact {
            brush: KelvinletBrush::Grab,
            center: Vec3::ZERO,
            force_or_axis: Vec3::new(0.0, 2.0, 0.0),
            radius_m: 0.0,
            stiffness_scale: -2.0,
        });

        assert!(deformer.sample_displacement(Vec3::NAN).is_finite());
        assert!(deformer.sample_displacement(Vec3::INFINITY).is_finite());
        assert!(
            deformer
                .sample_displacement_with_modulus(Vec3::ZERO, f32::NAN)
                .is_finite()
        );
        assert!(
            deformer
                .sample_displacement_with_modulus(Vec3::ZERO, -10.0)
                .is_finite()
        );

        let rest = [Vec3::ZERO, Vec3::NAN, Vec3::new(0.02, 0.01, -0.01)];
        let mut out = [Vec3::ZERO; 3];
        let report = deformer.deform_positions_into(&rest, &mut out);
        assert_eq!(report.contacts_applied, 1);
        assert!(report.max_disp_m.is_finite());
        assert!(report.volume_ratio_est.is_finite());
        for p in out {
            assert!(p.is_finite());
        }
    }

    #[test]
    fn ten_thousand_vertices_and_local_modulus_scaling() {
        let mut deformer = KelvinletDeformer::new(linear_elasticity(10.0, 0.48));
        deformer.push_contact(KelvinletContact {
            brush: KelvinletBrush::Grab,
            center: Vec3::new(0.0, 0.0, 0.0),
            force_or_axis: Vec3::new(0.0, 2.5, 0.0),
            radius_m: 0.04,
            stiffness_scale: 1.0,
        });
        deformer.push_contact(KelvinletContact {
            brush: KelvinletBrush::Twist,
            center: Vec3::new(0.08, 0.02, -0.04),
            force_or_axis: Vec3::new(0.0, 1.5, 0.0),
            radius_m: 0.03,
            stiffness_scale: 1.0,
        });

        let mut rest = Vec::with_capacity(10_000);
        for i in 0..10_000_usize {
            let x = ((i % 100) as f32 - 50.0) * 0.005;
            let z = ((i / 100) as f32 - 50.0) * 0.005;
            rest.push(Vec3::new(x, 0.0, z));
        }
        let mut out = vec![Vec3::ZERO; 10_000];

        let report = deformer.deform_positions_into(&rest, &mut out);
        assert_eq!(report.contacts_applied, 2);
        assert!(report.max_disp_m > 0.0 && report.max_disp_m.is_finite());
        assert!(report.volume_ratio_est.is_finite());
        assert!(out.iter().all(|p| p.is_finite()));

        let p = Vec3::new(0.02, 0.01, -0.01);
        let soft = deformer.sample_displacement_with_modulus(p, 10.0);
        let stiff = deformer.sample_displacement_with_modulus(p, 20.0);
        assert!(
            (soft - stiff * 2.0).length() < 1.0e-6,
            "doubling local shear modulus must halve linear displacement: {soft:?} vs {stiff:?}"
        );
    }

    #[test]
    fn residual_weights_layer_cleanly_on_analytic_field() {
        let contact = KelvinletContact {
            brush: KelvinletBrush::Press,
            center: Vec3::ZERO,
            force_or_axis: Vec3::new(0.0, 3.0, 0.0),
            radius_m: 0.03,
            stiffness_scale: 1.0,
        };
        let mut analytic = KelvinletDeformer::new(linear_elasticity(10.0, 0.48));
        analytic.push_contact(contact);

        let mut with_res = KelvinletDeformer::new(linear_elasticity(10.0, 0.48)).with_residual(
            KelvinletResidualWeights {
                scale: 1.0,
                radial_bias: 0.0,
                bulge_ring_gain: 0.15,
            },
        );
        with_res.push_contact(contact);

        assert_eq!(
            analytic.sample_displacement(Vec3::ZERO),
            with_res.sample_displacement(Vec3::ZERO)
        );
        let rim = Vec3::new(0.05, 0.0, 0.0);
        let delta = with_res.sample_displacement(rim) - analytic.sample_displacement(rim);
        assert!(
            delta.dot(Vec3::X) > 0.0,
            "positive bulge_ring_gain should add outward radial displacement, got {delta:?}"
        );
    }

    #[test]
    fn tiny_nonlinearity_does_not_produce_nan() {
        let contact = KelvinletContact {
            brush: KelvinletBrush::Grab,
            center: Vec3::ZERO,
            force_or_axis: Vec3::new(0.0, 5.0, 0.0),
            radius_m: 0.03,
            stiffness_scale: 1.0,
        };
        let mut linear = KelvinletDeformer::new(linear_elasticity(10.0, 0.48));
        linear.push_contact(contact);
        let u_lin = linear.sample_displacement(Vec3::new(0.01, 0.0, 0.0));

        for nonlinearity in [1.0e-36, 1.0e-40, 1.0e-6] {
            let mut deformer = KelvinletDeformer::new(TissueElasticity {
                shear_modulus_kpa: 10.0,
                poisson_ratio: 0.48,
                eps_m: 0.03,
                nonlinearity,
            });
            deformer.push_contact(contact);
            let u = deformer.sample_displacement(Vec3::new(0.01, 0.0, 0.0));
            assert!(
                u.is_finite(),
                "nonlinearity={nonlinearity} produced non-finite displacement: {u:?}"
            );
            assert!(
                (u - u_lin).length() < 1.0e-6,
                "tiny nonlinearity={nonlinearity} must match linear response: {u:?} vs {u_lin:?}"
            );
        }

        let huge_cap_sat = saturate_displacement(u_lin, 1.0e38, 0.1);
        assert!(huge_cap_sat.is_finite());
        assert_eq!(huge_cap_sat, u_lin);
    }

    #[test]
    fn residual_radial_bias_is_smooth_through_origin() {
        let eps = 0.03;
        let contact = KelvinletContact {
            brush: KelvinletBrush::Press,
            center: Vec3::ZERO,
            force_or_axis: Vec3::new(0.0, 3.0, 0.0),
            radius_m: eps,
            stiffness_scale: 1.0,
        };
        let mut analytic = KelvinletDeformer::new(linear_elasticity(10.0, 0.48));
        analytic.push_contact(contact);

        let mut with_res = KelvinletDeformer::new(linear_elasticity(10.0, 0.48)).with_residual(
            KelvinletResidualWeights {
                scale: 1.0,
                radial_bias: 0.5,
                bulge_ring_gain: 0.0,
            },
        );
        with_res.push_contact(contact);

        assert_eq!(
            analytic.sample_displacement(Vec3::ZERO),
            with_res.sample_displacement(Vec3::ZERO)
        );

        let d1 = Vec3::X * (1.0e-3 * eps);
        let d2 = Vec3::X * (2.0e-3 * eps);
        let res_pos = with_res.sample_displacement(d1) - analytic.sample_displacement(d1);
        let res_neg = with_res.sample_displacement(-d1) - analytic.sample_displacement(-d1);
        let res_2 = with_res.sample_displacement(d2) - analytic.sample_displacement(d2);

        assert!(res_pos.is_finite() && res_neg.is_finite() && res_2.is_finite());
        assert!(
            res_pos.length() < 3.0e-3 * analytic.sample_displacement(Vec3::ZERO).length(),
            "residual radial bias must vanish smoothly near r = 0, got {res_pos:?}"
        );
        assert!(
            (res_pos + res_neg).length() < 1.0e-3 * res_pos.length(),
            "residual must be odd-symmetric across r = 0: {res_pos:?} vs {res_neg:?}"
        );
        assert!(
            (res_2.length() - 2.0 * res_pos.length()).abs() < 1.0e-2 * res_pos.length(),
            "residual near r = 0 must scale linearly with |r|: {res_pos:?} vs {res_2:?}"
        );
    }

    #[test]
    fn per_contact_saturation_isolates_small_radius_from_large_contact() {
        let small_radius = 0.005;
        let e = TissueElasticity {
            shear_modulus_kpa: 2.0,
            poisson_ratio: 0.48,
            eps_m: MIN_EPS_M,
            nonlinearity: 1.0,
        };
        let small_contact = KelvinletContact {
            brush: KelvinletBrush::Grab,
            center: Vec3::ZERO,
            force_or_axis: Vec3::new(0.0, 1.0e9, 0.0),
            radius_m: small_radius,
            stiffness_scale: 1.0,
        };
        let large_distant_contact = KelvinletContact {
            brush: KelvinletBrush::Grab,
            center: Vec3::new(10.0, 0.0, 0.0),
            force_or_axis: Vec3::new(0.0, 1.0, 0.0),
            radius_m: 0.50,
            stiffness_scale: 1.0,
        };

        let mut alone = KelvinletDeformer::new(e);
        alone.push_contact(small_contact);
        let mut combined = KelvinletDeformer::new(e);
        combined.push_contact(small_contact);
        combined.push_contact(large_distant_contact);

        let u_alone = alone.sample_displacement(Vec3::ZERO);
        let u_combined = combined.sample_displacement(Vec3::ZERO);
        let small_cap = HYPERELASTIC_DISP_FACTOR * small_radius;
        assert!(u_combined.is_finite());
        assert!(
            u_combined.length() <= small_cap + 1.0e-3,
            "small contact saturation cap {} was inflated by unrelated large contact: {}",
            small_cap,
            u_combined.length()
        );
        assert!(
            (u_combined - u_alone).length() < 1.0e-3,
            "distant large contact must not alter small contact saturation: {u_alone:?} vs {u_combined:?}"
        );
    }
}
