// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Coupled soft-tissue and outer garment layer solver.
//!
//! Pairs [`SoftTissueStrapSolver`] with a symplectic Velocity-Verlet outer
//! garment patch (`cloth_pos`, `cloth_vel`) coupled via unilateral
//! skin-barrier contact along the outward chest dome normal (`+Z` forward with
//! subtle lateral curvature), Coulomb tangential friction, Newton's 3rd-law
//! tissue reaction, and post-constraint unilateral projection so poke-through
//! remains strictly bounded (`< 0.5 mm`) even under intense cyclic run drives.
//!
//! Every step runs completely on the stack with zero heap allocations.

use crate::strap_tissue::{
    GRAVITY, MAX_SUBSTEP_S, SoftTissueStrapSolver, StrapTissueParams, ThoraxDrive,
    non_inertial_specific_force,
};
use bevy_math::Vec3;
use std::f32::consts::PI;

/// Maximum substeps executed in a single [`CoupledClothTissueSolver::step`] call.
const MAX_SUBSTEPS_PER_CALL: usize = 64;

/// Strictly enforced post-constraint poke-through ceiling (meters, 0.35 mm < 0.5 mm).
const MAX_POKE_THROUGH_M: f32 = 0.00035;

/// Minimum safety clamp for garment patch displacement magnitude (meters).
const MIN_CLOTH_OFFSET_M: f32 = 0.25;

/// Safety clamp for garment patch speed magnitude (m/s).
const MAX_CLOTH_SPEED_MPS: f32 = 15.0;

/// Maximum physically valid Coulomb skin-to-fabric friction coefficient.
const MAX_FRICTION_MU: f32 = 2.5;

/// Rest clearance below which a snug garment develops circumferential wrap compression (m).
const WRAP_MAX_CLEARANCE_M: f32 = 0.012;

/// Physical specification of an outer garment layer covering the soft-tissue dome.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GarmentLayerSpec {
    /// Human-readable garment preset name.
    pub name: &'static str,
    /// Rest clearance between tissue apex and garment inner surface along the outward normal (m).
    pub rest_clearance_m: f32,
    /// Fabric areal mass density (kg/m^2).
    pub areal_mass_kg_m2: f32,
    /// Effective in-plane membrane restoring stiffness of the garment patch (N/m).
    pub membrane_stiffness: f32,
    /// Effective viscous membrane damping of the garment patch (N*s/m).
    pub membrane_damping: f32,
    /// Coulomb skin-to-fabric friction coefficient (`0.0..=2.5`).
    pub friction_mu: f32,
    /// Unilateral skin-barrier contact stiffness (N/m).
    pub barrier_stiffness: f32,
}

impl GarmentLayerSpec {
    /// Snug high-compression athletic top: tight clearance, high stiffness, high damping.
    #[must_use]
    pub const fn sports_compression_top() -> Self {
        Self {
            name: "sports_compression_top",
            rest_clearance_m: 0.0005,
            areal_mass_kg_m2: 0.24,
            membrane_stiffness: 900.0,
            membrane_damping: 22.0,
            friction_mu: 0.50,
            barrier_stiffness: 9000.0,
        }
    }

    /// Everyday fitted cotton jersey t-shirt: moderate ease, balanced stiffness and damping.
    #[must_use]
    pub const fn fitted_cotton_tee() -> Self {
        Self {
            name: "fitted_cotton_tee",
            rest_clearance_m: 0.0050,
            areal_mass_kg_m2: 0.17,
            membrane_stiffness: 220.0,
            membrane_damping: 6.5,
            friction_mu: 0.35,
            barrier_stiffness: 6500.0,
        }
    }

    /// Loose lightweight silk blouse: larger clearance, low areal mass, soft membrane.
    #[must_use]
    pub const fn loose_silk_blouse() -> Self {
        Self {
            name: "loose_silk_blouse",
            rest_clearance_m: 0.0140,
            areal_mass_kg_m2: 0.085,
            membrane_stiffness: 65.0,
            membrane_damping: 2.2,
            friction_mu: 0.18,
            barrier_stiffness: 5500.0,
        }
    }

    /// Heavy tailored wool coat: heavier areal mass, generous clearance, high damping.
    #[must_use]
    pub const fn heavy_wool_coat() -> Self {
        Self {
            name: "heavy_wool_coat",
            rest_clearance_m: 0.0180,
            areal_mass_kg_m2: 0.58,
            membrane_stiffness: 340.0,
            membrane_damping: 14.0,
            friction_mu: 0.50,
            barrier_stiffness: 7500.0,
        }
    }
}

impl Default for GarmentLayerSpec {
    fn default() -> Self {
        Self::fitted_cotton_tee()
    }
}

/// Output sample returned by [`CoupledClothTissueSolver::step`] and [`CoupledClothTissueSolver::sample`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CoupledStepResult {
    /// Tissue apex displacement in thorax local frame (m).
    pub tissue_offset_m: Vec3,
    /// Outer garment patch displacement relative to its rest drape in thorax local frame (m).
    pub cloth_offset_m: Vec3,
    /// Signed normal clearance between garment and tissue apex (m); negative indicates penetration.
    pub clearance_m: f32,
    /// Non-negative skin-through-cloth penetration depth (mm).
    pub poke_through_mm: f32,
    /// Peak unilateral contact force magnitude during the step (N).
    pub contact_force_n: f32,
    /// Instantaneous mechanical energy estimate (kinetic + elastic membrane +
    /// elastic wrap-shear + diagonal-modal tissue + unilateral barrier) in Joules.
    pub total_energy_j: f32,
}

/// Stack-only coupled 5-DOF soft-tissue and Velocity-Verlet outer garment solver.
#[derive(Clone, Debug)]
pub struct CoupledClothTissueSolver {
    tissue_solver: SoftTissueStrapSolver,
    garment: GarmentLayerSpec,
    cloth_pos: Vec3,
    cloth_vel: Vec3,
    cloth_acc: Vec3,
    cloth_mass_kg: f32,
    tissue_mass_kg: f32,
    normal: Vec3,
    side_sign: f32,
    prev_drive: ThoraxDrive,
    last_contact_force_n: f32,
    max_cloth_offset_m: f32,
    tissue_stiffness_diag: [f32; 5],
}

impl CoupledClothTissueSolver {
    /// Constructs a validated coupled tissue + garment solver.
    ///
    /// Returns `Err` if `tissue_params` fails [`SoftTissueStrapSolver::new`] validation
    /// or if any numeric field in `garment` is non-finite or out of physical bounds.
    pub fn new(
        tissue_params: StrapTissueParams,
        garment: GarmentLayerSpec,
    ) -> Result<Self, &'static str> {
        validate_garment(&garment)?;
        let tissue_solver = SoftTissueStrapSolver::new(tissue_params)?;
        let clean_params = tissue_solver.params();
        let side_sign = clean_params.side.lateral_sign();
        let tissue_mass_kg = clean_params.mass_kg();

        // Effective chest panel patch area scaled smoothly with dome surface area.
        let vol_scale = (clean_params.volume_ml / 300.0).powf(2.0 / 3.0);
        let patch_area_m2 = (0.045 * vol_scale).clamp(0.025, 0.090);
        let cloth_mass_kg = (garment.areal_mass_kg_m2 * patch_area_m2).max(1.0e-4);
        let max_cloth_offset_m =
            MIN_CLOTH_OFFSET_M.max(0.32 * vol_scale + garment.rest_clearance_m);

        // Outward dome normal: predominantly +Z forward with subtle lateral curvature and inferior slope.
        let normal = Vec3::new(0.24 * side_sign, -0.06, 0.9689).normalize();

        let tissue_stiffness_diag = estimate_tissue_stiffness_diag(clean_params, tissue_mass_kg);

        Ok(Self {
            tissue_solver,
            garment,
            cloth_pos: Vec3::ZERO,
            cloth_vel: Vec3::ZERO,
            cloth_acc: Vec3::ZERO,
            cloth_mass_kg,
            tissue_mass_kg,
            normal,
            side_sign,
            prev_drive: ThoraxDrive::standing(),
            last_contact_force_n: 0.0,
            max_cloth_offset_m,
            tissue_stiffness_diag,
        })
    }

    /// Resets both tissue and garment state back to static upright standing equilibrium.
    pub fn reset(&mut self) {
        self.tissue_solver.reset();
        self.cloth_pos = Vec3::ZERO;
        self.cloth_vel = Vec3::ZERO;
        self.cloth_acc = Vec3::ZERO;
        self.prev_drive = ThoraxDrive::standing();
        self.last_contact_force_n = 0.0;
    }

    /// Returns the garment specification used by this solver.
    #[must_use]
    pub const fn garment(&self) -> GarmentLayerSpec {
        self.garment
    }

    /// Returns the validated soft-tissue parameters.
    #[must_use]
    pub const fn tissue_params(&self) -> StrapTissueParams {
        self.tissue_solver.params()
    }

    /// Returns the unit outward contact normal in the thorax frame.
    #[must_use]
    pub const fn outward_normal(&self) -> Vec3 {
        self.normal
    }

    /// Returns the effective garment patch mass in kilograms.
    #[must_use]
    pub const fn cloth_mass_kg(&self) -> f32 {
        self.cloth_mass_kg
    }

    /// Samples the current coupled state without advancing time.
    #[must_use]
    pub fn sample(&self) -> CoupledStepResult {
        let tissue_sample = self.tissue_solver.sample();
        let clearance_m = self.garment.rest_clearance_m
            + (self.cloth_pos - tissue_sample.tip_offset_m).dot(self.normal);
        let poke_through_mm = (-clearance_m).max(0.0) * 1000.0;
        CoupledStepResult {
            tissue_offset_m: tissue_sample.tip_offset_m,
            cloth_offset_m: self.cloth_pos,
            clearance_m,
            poke_through_mm,
            contact_force_n: self.last_contact_force_n,
            total_energy_j: self.compute_total_energy_j(clearance_m, tissue_sample.tip_offset_m),
        }
    }

    /// Advances the coupled tissue + garment system by `dt_s` seconds under `drive`.
    ///
    /// Uses linearly interpolated substeps `<= 0.002 s` (capped at 64 substeps per call),
    /// micro-stepped symplectic Velocity-Verlet for the lightweight outer garment layer,
    /// Newton's 3rd-law contact feedback into the tissue solver, and a post-constraint
    /// unilateral projection guaranteeing `poke_through_mm < 0.5 mm`.
    pub fn step(&mut self, dt_s: f32, drive: ThoraxDrive) -> CoupledStepResult {
        let clean_drive = sanitize_drive(drive);
        if !dt_s.is_finite() || dt_s <= 0.0 {
            self.prev_drive = clean_drive;
            return self.sample();
        }

        let dt_capped = dt_s.min(MAX_SUBSTEPS_PER_CALL as f32 * MAX_SUBSTEP_S);
        let substeps = ((dt_capped / 0.00199).ceil() as usize).clamp(1, MAX_SUBSTEPS_PER_CALL);
        let sub_dt = dt_capped / substeps as f32;
        let start_drive = self.prev_drive;

        let (k_wrap, c_wrap) = self.wrap_params();
        let m_c = self.cloth_mass_kg;
        let m_t = self.tissue_mass_kg;
        let m_eff = (m_c * m_t) / (m_c + m_t);
        let c_barrier = 2.0 * 0.75 * (self.garment.barrier_stiffness * m_eff).sqrt();
        let k_max = self.garment.membrane_stiffness + self.garment.barrier_stiffness.max(k_wrap);
        let omega_max = (k_max / m_c).sqrt();
        let damp_rate = (self.garment.membrane_damping + c_barrier + c_wrap) / m_c;
        let micro_dt_limit = (0.35 / omega_max.max(1.0)).min(0.40 / damp_rate.max(1.0));
        let micro_steps = ((sub_dt / micro_dt_limit).ceil() as usize).clamp(4, 64);
        let micro_dt = sub_dt / micro_steps as f32;

        let mut step_max_contact_n = 0.0f32;

        for step_idx in 1..=substeps {
            let alpha_t = step_idx as f32 / substeps as f32;
            let sub_drive = lerp_drive(start_drive, clean_drive, alpha_t);

            let (_, z_dot_0) = self.tissue_solver.state();
            let tip_pos_0 = self.tissue_solver.sample().tip_offset_m;
            let tip_vel_0 = self.tip_vel_from_z_dot(z_dot_0);

            let mut tip_pos_est = tip_pos_0;
            let mut tip_vel_est = tip_vel_0;
            let mut f_reaction_sum = Vec3::ZERO;
            let mut substep_peak_contact_n = 0.0f32;

            for _ in 0..micro_steps {
                // Symplectic Velocity-Verlet half-step velocity & full-step position.
                let vel_half = self.cloth_vel + 0.5 * self.cloth_acc * micro_dt;
                self.cloth_pos += vel_half * micro_dt;
                tip_pos_est += tip_vel_est * micro_dt;

                let r_cloth = self.tissue_solver.center()
                    + self.garment.rest_clearance_m * self.normal
                    + self.cloth_pos;
                let u_cloth = non_inertial_specific_force(&sub_drive, r_cloth, vel_half);
                let f_cloth_ext = m_c * u_cloth
                    - self.garment.membrane_stiffness * self.cloth_pos
                    - self.garment.membrane_damping * vel_half;

                let clearance =
                    self.garment.rest_clearance_m + (self.cloth_pos - tip_pos_est).dot(self.normal);
                let mut f_wrap_damp_mag = 0.0f32;
                let mut f_contact_cloth = Vec3::ZERO;
                let mut f_contact_mag = 0.0f32;

                // Circumferential hoop/wrap-compression shear for snug garments
                // (strictly zero for loose silk/wool presets and zero at rest).
                if k_wrap > 0.0 || c_wrap > 0.0 {
                    let d_rel = tip_pos_est - self.cloth_pos;
                    let d_t = d_rel - d_rel.dot(self.normal) * self.normal;
                    let v_rel = tip_vel_est - vel_half;
                    let v_t = v_rel - v_rel.dot(self.normal) * self.normal;
                    let v_t_len = v_t.length();
                    if d_t.length_squared() > 1.0e-12 || v_t_len > 1.0e-7 {
                        let f_wrap_el = k_wrap * d_t;
                        let f_wrap_damp = if v_t_len > 1.0e-7 && c_wrap > 0.0 {
                            let max_passive = m_eff * v_t_len / micro_dt;
                            f_wrap_damp_mag = (c_wrap * v_t_len).min(max_passive);
                            v_t * (f_wrap_damp_mag / v_t_len)
                        } else {
                            Vec3::ZERO
                        };
                        f_contact_cloth += f_wrap_el + f_wrap_damp;
                    }
                }

                if clearance < 0.0 {
                    let penetration = -clearance;
                    let rel_vel = tip_vel_est - vel_half;
                    let closing_speed = rel_vel.dot(self.normal);
                    let f_n = (self.garment.barrier_stiffness * penetration
                        + c_barrier * closing_speed)
                        .max(0.0);

                    let v_rel_t = rel_vel - closing_speed * self.normal;
                    let v_t_len = v_rel_t.length();
                    let f_t = if v_t_len > 1.0e-7 && f_n > 0.0 {
                        let max_passive = (m_eff * v_t_len / micro_dt - f_wrap_damp_mag).max(0.0);
                        let f_t_mag = (self.garment.friction_mu * f_n).min(max_passive);
                        v_rel_t * (f_t_mag / v_t_len)
                    } else {
                        Vec3::ZERO
                    };

                    f_contact_cloth += f_n * self.normal + f_t;
                    f_contact_mag = f_contact_cloth.length();
                } else if k_wrap > 0.0 || c_wrap > 0.0 {
                    f_contact_mag = f_contact_cloth.length();
                }

                let new_acc = (f_cloth_ext + f_contact_cloth) / m_c;
                self.cloth_vel = vel_half + 0.5 * new_acc * micro_dt;
                self.cloth_acc = new_acc;

                f_reaction_sum -= f_contact_cloth;
                if f_contact_mag > substep_peak_contact_n {
                    substep_peak_contact_n = f_contact_mag;
                }
                tip_vel_est += (-f_contact_cloth / m_t) * micro_dt;
            }

            let f_reaction_avg =
                (f_reaction_sum / micro_steps as f32).clamp_length_max(400.0 * m_t);
            let modified_drive = ThoraxDrive {
                specific_force: sub_drive.specific_force + f_reaction_avg / m_t,
                ..sub_drive
            };
            let tissue_sample = self.tissue_solver.step(sub_dt, modified_drive);

            // Sanitize before unilateral projection so clamping can never push
            // the garment back inside a large-volume tissue dome.
            self.sanitize_state();

            // Post-constraint unilateral projection keeping poke-through strictly < 0.5 mm.
            let (_, z_dot_1) = self.tissue_solver.state();
            let tip_pos_1 = tissue_sample.tip_offset_m;
            let tip_vel_1 = self.tip_vel_from_z_dot(z_dot_1);
            let post_clearance =
                self.garment.rest_clearance_m + (self.cloth_pos - tip_pos_1).dot(self.normal);
            if post_clearance.is_finite() && post_clearance < -MAX_POKE_THROUGH_M {
                let excess = (-post_clearance) - MAX_POKE_THROUGH_M;
                self.cloth_pos += excess * self.normal;
                let rel_n = (tip_vel_1 - self.cloth_vel).dot(self.normal);
                if rel_n.is_finite() && rel_n > 0.0 {
                    self.cloth_vel += rel_n * self.normal;
                    let proj_force = m_c * rel_n / sub_dt;
                    if proj_force > substep_peak_contact_n {
                        substep_peak_contact_n = proj_force;
                    }
                }
            }

            if substep_peak_contact_n > step_max_contact_n {
                step_max_contact_n = substep_peak_contact_n;
            }
        }

        self.prev_drive = clean_drive;
        self.last_contact_force_n = if step_max_contact_n.is_finite() {
            step_max_contact_n
        } else {
            0.0
        };

        self.sample()
    }

    #[inline]
    fn wrap_params(&self) -> (f32, f32) {
        let tightness = ((WRAP_MAX_CLEARANCE_M - self.garment.rest_clearance_m)
            / WRAP_MAX_CLEARANCE_M)
            .clamp(0.0, 1.0);
        let wrap_engage = tightness * tightness;
        if wrap_engage <= 0.0 {
            return (0.0, 0.0);
        }
        let k_wrap = wrap_engage
            * (0.25 + 0.50 * self.garment.friction_mu)
            * self.garment.membrane_stiffness;
        let c_wrap = wrap_engage
            * (0.35 + 0.50 * self.garment.friction_mu)
            * self.garment.membrane_damping;
        (k_wrap, c_wrap)
    }

    #[inline]
    fn tip_vel_from_z_dot(&self, v: [f32; 5]) -> Vec3 {
        Vec3::new(
            1.25 * v[0] + 0.55 * v[4],
            1.25 * v[1] + 0.55 * v[3],
            1.20 * v[2] - 0.25 * v[3] - 0.15 * self.side_sign * v[4],
        )
    }

    /// Estimates total instantaneous mechanical energy in Joules.
    ///
    /// The tissue term is a diagonal-modal estimate using uncoupled modal
    /// masses and linearized `tissue_stiffness_diag` (omitting nonlinear strap
    /// potentials and off-diagonal modal coupling inside `SoftTissueStrapSolver`).
    fn compute_total_energy_j(&self, clearance_m: f32, tip_offset_m: Vec3) -> f32 {
        let (z, z_dot) = self.tissue_solver.state();
        let modal_mass = [
            self.tissue_mass_kg,
            self.tissue_mass_kg,
            self.tissue_mass_kg,
            0.45 * self.tissue_mass_kg,
            0.45 * self.tissue_mass_kg,
        ];
        let mut e_tissue = 0.0f32;
        for i in 0..5 {
            e_tissue += 0.5 * modal_mass[i] * z_dot[i] * z_dot[i]
                + 0.5 * self.tissue_stiffness_diag[i] * z[i] * z[i];
        }
        let e_k_cloth = 0.5 * self.cloth_mass_kg * self.cloth_vel.length_squared();
        let e_p_cloth = 0.5 * self.garment.membrane_stiffness * self.cloth_pos.length_squared();
        let (k_wrap, _) = self.wrap_params();
        let e_p_wrap = if k_wrap > 0.0 {
            let d_rel = tip_offset_m - self.cloth_pos;
            let d_t = d_rel - d_rel.dot(self.normal) * self.normal;
            0.5 * k_wrap * d_t.length_squared()
        } else {
            0.0
        };
        let pen = (-clearance_m).max(0.0);
        let e_p_barrier = 0.5 * self.garment.barrier_stiffness * pen * pen;
        let total = e_tissue + e_k_cloth + e_p_cloth + e_p_wrap + e_p_barrier;
        if total.is_finite() { total } else { 0.0 }
    }

    fn sanitize_state(&mut self) {
        if !self.cloth_pos.is_finite()
            || !self.cloth_vel.is_finite()
            || !self.cloth_acc.is_finite()
        {
            self.cloth_pos = Vec3::ZERO;
            self.cloth_vel = Vec3::ZERO;
            self.cloth_acc = Vec3::ZERO;
            return;
        }
        self.cloth_pos = self.cloth_pos.clamp_length_max(self.max_cloth_offset_m);
        self.cloth_vel = self.cloth_vel.clamp_length_max(MAX_CLOTH_SPEED_MPS);
        self.cloth_acc = self.cloth_acc.clamp_length_max(2000.0);
    }
}

fn validate_garment(g: &GarmentLayerSpec) -> Result<(), &'static str> {
    if !g.rest_clearance_m.is_finite() || !(0.0..=0.25).contains(&g.rest_clearance_m) {
        return Err("rest_clearance_m must be finite and within 0.0..=0.25");
    }
    if !g.areal_mass_kg_m2.is_finite() || g.areal_mass_kg_m2 <= 0.0 {
        return Err("areal_mass_kg_m2 must be finite and positive");
    }
    if !g.membrane_stiffness.is_finite() || g.membrane_stiffness < 0.0 {
        return Err("membrane_stiffness must be finite and non-negative");
    }
    if !g.membrane_damping.is_finite() || g.membrane_damping < 0.0 {
        return Err("membrane_damping must be finite and non-negative");
    }
    if !g.friction_mu.is_finite() || !(0.0..=MAX_FRICTION_MU).contains(&g.friction_mu) {
        return Err("friction_mu must be finite and within 0.0..=2.5");
    }
    if !g.barrier_stiffness.is_finite() || g.barrier_stiffness <= 0.0 {
        return Err("barrier_stiffness must be finite and positive");
    }
    Ok(())
}

fn estimate_tissue_stiffness_diag(params: StrapTissueParams, mass_kg: f32) -> [f32; 5] {
    let modal_mass = [mass_kg, mass_kg, mass_kg, 0.45 * mass_kg, 0.45 * mass_kg];
    let vol_ratio = (params.volume_ml / 300.0).clamp(0.3, 3.5);
    let f_bare_y = 3.8 * vol_ratio.powf(-0.30);
    let freqs_hz = [
        0.92 * f_bare_y,
        f_bare_y,
        1.35 * f_bare_y,
        1.55 * f_bare_y,
        1.65 * f_bare_y,
    ];
    let reg_k = params.regime.stiffness_scale();
    let inv_s = 1.0 / params.softness.clamp(1.0, 2.0);
    let mut diag = [0.0f32; 5];
    for i in 0..5 {
        let omega_n = 2.0 * PI * freqs_hz[i];
        diag[i] = modal_mass[i] * omega_n * omega_n * reg_k * inv_s;
    }
    diag
}

fn sanitize_drive(drive: ThoraxDrive) -> ThoraxDrive {
    let specific_force = if drive.specific_force.is_finite() {
        drive.specific_force.clamp_length_max(500.0)
    } else {
        Vec3::new(0.0, -GRAVITY, 0.0)
    };
    let omega = if drive.omega.is_finite() {
        drive.omega.clamp_length_max(50.0)
    } else {
        Vec3::ZERO
    };
    let alpha = if drive.alpha.is_finite() {
        drive.alpha.clamp_length_max(500.0)
    } else {
        Vec3::ZERO
    };
    let arm_swing = if drive.arm_swing.is_finite() {
        drive.arm_swing.clamp(-1.0, 1.0)
    } else {
        0.0
    };
    ThoraxDrive {
        specific_force,
        omega,
        alpha,
        arm_swing,
    }
}

fn lerp_drive(a: ThoraxDrive, b: ThoraxDrive, t: f32) -> ThoraxDrive {
    ThoraxDrive {
        specific_force: a.specific_force.lerp(b.specific_force, t),
        omega: a.omega.lerp(b.omega, t),
        alpha: a.alpha.lerp(b.alpha, t),
        arm_swing: a.arm_swing + (b.arm_swing - a.arm_swing) * t,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::strap_tissue::{SupportRegime, TissueSide};

    fn all_presets() -> [GarmentLayerSpec; 4] {
        [
            GarmentLayerSpec::sports_compression_top(),
            GarmentLayerSpec::fitted_cotton_tee(),
            GarmentLayerSpec::loose_silk_blouse(),
            GarmentLayerSpec::heavy_wool_coat(),
        ]
    }

    fn intense_run_drive(t: f32) -> ThoraxDrive {
        let run_hz = 2.9f32;
        let phase = 2.0 * PI * run_hz * t;
        ThoraxDrive {
            specific_force: Vec3::new(
                0.35 * GRAVITY * (0.5 * phase).sin(),
                -GRAVITY - 1.65 * GRAVITY * phase.sin(),
                0.75 * GRAVITY * (2.0 * phase).cos(),
            ),
            omega: Vec3::new(0.0, 2.2 * (0.5 * phase).cos(), 0.0),
            alpha: Vec3::new(0.0, -9.0 * (0.5 * phase).sin(), 0.0),
            arm_swing: 0.85 * (0.5 * phase).sin(),
        }
    }

    #[test]
    fn standing_equilibrium_has_zero_poke_through() {
        let tissue = StrapTissueParams::new(400.0, SupportRegime::Bare, TissueSide::Left);
        for garment in all_presets() {
            let mut solver =
                CoupledClothTissueSolver::new(tissue, garment).expect("valid coupled solver");
            for _ in 0..120 {
                let res = solver.step(1.0 / 60.0, ThoraxDrive::standing());
                assert_eq!(res.poke_through_mm, 0.0);
                assert!(res.clearance_m > 0.0);
                assert!(res.contact_force_n == 0.0);
                assert!(res.tissue_offset_m.length() < 1.0e-6);
                assert!(res.cloth_offset_m.length() < 1.0e-6);
                assert!(res.total_energy_j < 1.0e-8);
            }
        }
    }

    #[test]
    fn all_four_garment_presets_keep_poke_through_under_half_mm_during_run() {
        let tissue = StrapTissueParams::new(534.21, SupportRegime::Bare, TissueSide::Left);
        let dt = 1.0 / 120.0;
        for garment in all_presets() {
            let mut solver =
                CoupledClothTissueSolver::new(tissue, garment).expect("valid coupled solver");
            let mut max_poke_mm = 0.0f32;
            for frame in 0..360 {
                let t = frame as f32 * dt;
                let res = solver.step(dt, intense_run_drive(t));
                assert!(res.poke_through_mm.is_finite());
                assert!(
                    res.poke_through_mm < 0.5,
                    "preset {} exceeded 0.5 mm poke-through at frame {frame}: {} mm",
                    garment.name,
                    res.poke_through_mm
                );
                max_poke_mm = max_poke_mm.max(res.poke_through_mm);
            }
            assert!(max_poke_mm >= 0.0);
        }
    }

    #[test]
    fn sports_compression_reduces_bounce_vs_loose_silk() {
        let tissue = StrapTissueParams::new(534.21, SupportRegime::Bare, TissueSide::Left);
        let dt = 1.0 / 120.0;

        let measure_peak_to_peak = |garment: GarmentLayerSpec| {
            let mut solver =
                CoupledClothTissueSolver::new(tissue, garment).expect("valid coupled solver");
            let mut min_y = f32::INFINITY;
            let mut max_y = f32::NEG_INFINITY;
            let mut max_mag = 0.0f32;
            for frame in 0..360 {
                let t = frame as f32 * dt;
                let res = solver.step(dt, intense_run_drive(t));
                if frame >= 120 {
                    min_y = min_y.min(res.tissue_offset_m.y);
                    max_y = max_y.max(res.tissue_offset_m.y);
                    max_mag = max_mag.max(res.tissue_offset_m.length());
                }
            }
            (max_y - min_y, max_mag)
        };

        let (sports_y, sports_mag) = measure_peak_to_peak(GarmentLayerSpec::sports_compression_top());
        let (silk_y, silk_mag) = measure_peak_to_peak(GarmentLayerSpec::loose_silk_blouse());

        assert!(
            sports_y < silk_y,
            "expected sports compression vertical bounce ({sports_y}) < loose silk ({silk_y})"
        );
        assert!(
            sports_mag < silk_mag,
            "expected sports compression peak excursion ({sports_mag}) < loose silk ({silk_mag})"
        );
    }

    #[test]
    fn thousand_steps_remain_finite_with_bounded_energy() {
        let tissue = StrapTissueParams::new(400.0, SupportRegime::EverydayBra, TissueSide::Right);
        let dt = 1.0 / 120.0;
        for garment in all_presets() {
            let mut solver =
                CoupledClothTissueSolver::new(tissue, garment).expect("valid coupled solver");
            let mut peak_energy_j = 0.0f32;
            for i in 0..1000 {
                let t = i as f32 * dt;
                let res = solver.step(dt, intense_run_drive(t));
                assert!(res.tissue_offset_m.is_finite());
                assert!(res.cloth_offset_m.is_finite());
                assert!(res.clearance_m.is_finite());
                assert!(res.poke_through_mm.is_finite());
                assert!(res.contact_force_n.is_finite());
                assert!(res.total_energy_j.is_finite());
                assert!(res.total_energy_j >= 0.0);
                peak_energy_j = peak_energy_j.max(res.total_energy_j);
            }
            assert!(
                peak_energy_j < 5.0,
                "preset {} peak energy exceeded 5.0 J: {peak_energy_j}",
                garment.name
            );
        }
    }

    #[test]
    fn nan_and_huge_dt_safety() {
        let tissue = StrapTissueParams::default();
        let mut solver =
            CoupledClothTissueSolver::new(tissue, GarmentLayerSpec::fitted_cotton_tee())
                .expect("valid coupled solver");

        let bad_drive = ThoraxDrive {
            specific_force: Vec3::new(f32::NAN, f32::INFINITY, f32::NEG_INFINITY),
            omega: Vec3::NAN,
            alpha: Vec3::INFINITY,
            arm_swing: f32::NAN,
        };

        for bad_dt in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -0.5, 0.0, 500.0] {
            let res = solver.step(bad_dt, bad_drive);
            assert!(res.tissue_offset_m.is_finite());
            assert!(res.cloth_offset_m.is_finite());
            assert!(res.clearance_m.is_finite());
            assert!(res.poke_through_mm.is_finite());
            assert!(res.contact_force_n.is_finite());
            assert!(res.total_energy_j.is_finite());
            assert!(res.poke_through_mm < 0.5);
        }

        let shock = ThoraxDrive {
            specific_force: Vec3::new(150.0, -250.0, 200.0),
            omega: Vec3::new(15.0, 15.0, 15.0),
            alpha: Vec3::new(80.0, 80.0, 80.0),
            arm_swing: 1.0,
        };
        let huge_res = solver.step(100.0, shock);
        assert!(huge_res.tissue_offset_m.is_finite());
        assert!(huge_res.cloth_offset_m.is_finite());
        assert!(huge_res.poke_through_mm < 0.5);
        assert!(huge_res.total_energy_j.is_finite());

        solver.reset();
        let after_reset = solver.sample();
        assert_eq!(after_reset.tissue_offset_m, Vec3::ZERO);
        assert_eq!(after_reset.cloth_offset_m, Vec3::ZERO);
        assert_eq!(after_reset.poke_through_mm, 0.0);
        assert_eq!(after_reset.contact_force_n, 0.0);
        assert_eq!(after_reset.total_energy_j, 0.0);

        let mut bad_garment = GarmentLayerSpec::fitted_cotton_tee();
        bad_garment.areal_mass_kg_m2 = 0.0;
        assert!(CoupledClothTissueSolver::new(tissue, bad_garment).is_err());

        let mut nan_garment = GarmentLayerSpec::fitted_cotton_tee();
        nan_garment.rest_clearance_m = f32::NAN;
        assert!(CoupledClothTissueSolver::new(tissue, nan_garment).is_err());

        let mut high_mu_garment = GarmentLayerSpec::sports_compression_top();
        high_mu_garment.friction_mu = 2.51;
        assert!(CoupledClothTissueSolver::new(tissue, high_mu_garment).is_err());
    }

    #[test]
    fn large_volume_and_high_valid_friction_stay_stable_without_poke_through() {
        let tissue = StrapTissueParams::new(1000.0, SupportRegime::Bare, TissueSide::Left);

        let mut max_valid = GarmentLayerSpec::sports_compression_top();
        max_valid.friction_mu = MAX_FRICTION_MU;
        assert!(CoupledClothTissueSolver::new(tissue, max_valid).is_ok());

        let mut high_friction = GarmentLayerSpec::sports_compression_top();
        high_friction.friction_mu = 2.0;
        let mut solver =
            CoupledClothTissueSolver::new(tissue, high_friction).expect("valid coupled solver");
        let vol_scale = (1000.0_f32 / 300.0).powf(2.0 / 3.0);
        assert!(solver.max_cloth_offset_m >= 0.32 * vol_scale + high_friction.rest_clearance_m);

        let dt = 1.0 / 120.0;
        let mut peak_energy_j = 0.0f32;
        for frame in 0..360 {
            let t = frame as f32 * dt;
            let res = solver.step(dt, intense_run_drive(t));
            assert!(res.tissue_offset_m.is_finite());
            assert!(res.cloth_offset_m.is_finite());
            assert!(res.clearance_m.is_finite());
            assert!(res.poke_through_mm.is_finite());
            assert!(res.contact_force_n.is_finite());
            assert!(res.total_energy_j.is_finite());
            assert!(res.total_energy_j >= 0.0);
            assert!(
                res.poke_through_mm < 0.5,
                "1000 mL mu=2.0 exceeded 0.5 mm poke-through at frame {frame}: {} mm",
                res.poke_through_mm
            );
            peak_energy_j = peak_energy_j.max(res.total_energy_j);
        }
        assert!(
            peak_energy_j < 10.0,
            "1000 mL mu=2.0 peak energy exceeded 10.0 J: {peak_energy_j}"
        );

        let shock = ThoraxDrive {
            specific_force: Vec3::new(150.0, -250.0, 200.0),
            omega: Vec3::new(15.0, 15.0, 15.0),
            alpha: Vec3::new(80.0, 80.0, 80.0),
            arm_swing: 1.0,
        };
        let shock_res = solver.step(100.0, shock);
        assert!(shock_res.tissue_offset_m.is_finite());
        assert!(shock_res.cloth_offset_m.is_finite());
        assert!(shock_res.poke_through_mm < 0.5);
        assert!(shock_res.total_energy_j.is_finite());
    }
}
