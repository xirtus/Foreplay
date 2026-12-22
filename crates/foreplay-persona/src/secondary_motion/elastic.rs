// SPDX-License-Identifier: MPL-2.0
//! Projected implicit integration for an isochoric Neo-Hookean cage material.

use bevy_math::{DMat3, DVec3, Vec3};
use serde::{Deserialize, Serialize};

use super::{ActiveContact, CONTACT_TANGENT_SLOP_M, MIN_VOLUME_RATIO, record_contact};

/// Compressible Neo-Hookean constitutive coefficients in pascals.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TetrahedralElasticMaterial {
    pub shear_pa: f32,
    pub bulk_pa: f32,
    /// Whole-cage internal pressure in pascals. Zero (the default) disables the
    /// term and leaves the material bit-for-bit unchanged.
    ///
    /// The energy is `p * V0 * (x - 1 - ln x)` with `x = V / V0` the current
    /// over the rest cage volume. It is zero at rest, convex in `V`, and its
    /// vertex force is the opposite of the summed per-tetrahedron volume
    /// gradient, so momentum is conserved and the force vanishes at `V = V0`.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub volume_pressure_pa: f32,
    /// Relaxation time of the Maxwell branch in seconds. Zero (the default)
    /// disables viscoelasticity entirely: no history is stepped and the
    /// material is the original single-branch Neo-Hookean.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub viscoelastic_relaxation_s: f32,
    /// Fraction of the instantaneous stress that remains at equilibrium
    /// (`t -> infinity`). The Maxwell branch starts at `1 - k` and relaxes to
    /// zero with `viscoelastic_relaxation_s`.
    #[serde(
        default = "default_equilibrium_fraction",
        skip_serializing_if = "is_default_equilibrium_fraction"
    )]
    pub viscoelastic_equilibrium_fraction: f32,
}

fn is_zero(value: &f32) -> bool {
    *value == 0.0
}

fn default_equilibrium_fraction() -> f32 {
    0.35
}

fn is_default_equilibrium_fraction(value: &f32) -> bool {
    *value == 0.35
}

impl TetrahedralElasticMaterial {
    pub(super) fn valid(self) -> bool {
        (1.0..=1e7).contains(&self.shear_pa)
            && (1.0..=1e8).contains(&self.bulk_pa)
            && self.volume_pressure_pa.is_finite()
            && (0.0..=1e6).contains(&self.volume_pressure_pa)
            && self.viscoelastic_relaxation_s.is_finite()
            && (0.0..=60.0).contains(&self.viscoelastic_relaxation_s)
            && self.viscoelastic_equilibrium_fraction.is_finite()
            && (self.viscoelastic_relaxation_s == 0.0
                || (self.viscoelastic_equilibrium_fraction > 0.0
                    && self.viscoelastic_equilibrium_fraction < 1.0))
    }
}

#[derive(Debug)]
struct Element {
    vertices: [usize; 4],
    inverse_rest: DMat3,
    rest_volume: f64,
    /// Multiplicative Maxwell internal variable in the reference frame.
    viscous: DMat3,
    viscous_inverse: DMat3,
}

impl Element {
    fn new(vertices: [usize; 4], inverse_rest: DMat3, rest_volume: f64) -> Self {
        Self {
            vertices,
            inverse_rest,
            rest_volume,
            viscous: DMat3::IDENTITY,
            viscous_inverse: DMat3::IDENTITY,
        }
    }
}

#[derive(Debug)]
pub(super) struct ElasticCage {
    material: TetrahedralElasticMaterial,
    elements: Vec<Element>,
    rest_volume: f64,
    mass: Vec<f64>,
    elastic_diagonal: Vec<f64>,
    inertial_weight: Vec<f64>,
    inverse_diagonal: Vec<f64>,
    pub(super) prediction: Vec<Vec3>,
    direction: Vec<DVec3>,
    gradient: Vec<DVec3>,
    volume_gradient: Vec<DVec3>,
    projected_gradient: Vec<DVec3>,
    previous_gradient: Vec<DVec3>,
    previous_direction: Vec<DVec3>,
    previous_energy_gradient_norm_sq: f64,
    candidate: Vec<Vec3>,
    candidate_contacts: Vec<Option<ActiveContact>>,
}

impl ElasticCage {
    pub(super) fn new(
        rest: &[Vec3],
        tetrahedra: impl Iterator<Item = [usize; 4]>,
        inverse_mass: &[f32],
        material: TetrahedralElasticMaterial,
    ) -> Self {
        let count = rest.len();
        let mut elastic_diagonal = vec![0.0; count];
        let stiffness = f64::from(material.bulk_pa) + 4.0 / 3.0 * f64::from(material.shear_pa);
        let elements: Vec<Element> = tetrahedra
            .map(|vertices| {
                let [a, b, c, d] = vertices.map(|i| rest[i].as_dvec3());
                let rest_edges = DMat3::from_cols(b - a, c - a, d - a);
                let inverse_rest = rest_edges.inverse();
                let rest_volume = rest_edges.determinant() / 6.0;
                let gradients = corner_gradients(inverse_rest.transpose());
                for (index, gradient) in vertices.into_iter().zip(gradients) {
                    // The trace of a nodal stiffness block is invariant under a rigid
                    // frame change. A per-axis diagonal biases the projected solution.
                    elastic_diagonal[index] +=
                        gradient.length_squared() * (stiffness * rest_volume / 3.0);
                }
                Element::new(vertices, inverse_rest, rest_volume)
            })
            .collect();
        let rest_volume: f64 = elements.iter().map(|element| element.rest_volume).sum();
        let mass = inverse_mass
            .iter()
            .map(|&value| {
                if value > 0.0 {
                    1.0 / f64::from(value)
                } else {
                    0.0
                }
            })
            .collect();
        Self {
            material,
            elements,
            rest_volume,
            mass,
            elastic_diagonal,
            inertial_weight: vec![0.0; count],
            inverse_diagonal: vec![0.0; count],
            prediction: rest.to_vec(),
            direction: vec![DVec3::ZERO; count],
            gradient: vec![DVec3::ZERO; count],
            volume_gradient: vec![DVec3::ZERO; count],
            projected_gradient: vec![DVec3::ZERO; count],
            previous_gradient: vec![DVec3::ZERO; count],
            previous_direction: vec![DVec3::ZERO; count],
            previous_energy_gradient_norm_sq: 0.0,
            candidate: rest.to_vec(),
            candidate_contacts: vec![None; count],
        }
    }

    pub(super) fn begin_substep(&mut self, dt_s: f32) {
        self.previous_energy_gradient_norm_sq = 0.0;
        let inv_dt_sq = f64::from(dt_s).powi(-2);
        for (i, weight) in self.inertial_weight.iter_mut().enumerate() {
            *weight = self.mass[i] * inv_dt_sq;
            if *weight > 0.0 {
                self.inverse_diagonal[i] = (self.elastic_diagonal[i] + *weight).recip();
            }
        }
    }

    /// Forget the Maxwell history: used when the cage is re-seeded after a
    /// seek / rollback so a stale internal variable can never leak across.
    pub(super) fn reset_history(&mut self) {
        for element in &mut self.elements {
            element.viscous = DMat3::IDENTITY;
            element.viscous_inverse = DMat3::IDENTITY;
        }
        self.previous_energy_gradient_norm_sq = 0.0;
        self.previous_gradient.fill(DVec3::ZERO);
        self.previous_direction.fill(DVec3::ZERO);
    }

    /// Advance each tetrahedron's Maxwell internal variable toward the current
    /// deformation gradient. The geometric update is the exact exponential
    /// relaxation of `F_v` for a constant `F`, so the step is frame-rate
    /// independent: `F_v <- F_v + (1 - exp(-dt/tau)) (F - F_v)`.
    pub(super) fn relax(&mut self, dt_s: f32, positions: &[Vec3]) {
        let tau = f64::from(self.material.viscoelastic_relaxation_s);
        if !(tau > 0.0) {
            return;
        }
        let alpha = 1.0 - (-f64::from(dt_s) / tau).exp();
        for element in &mut self.elements {
            let [a, b, c, d] = element.vertices.map(|index| positions[index].as_dvec3());
            let f = DMat3::from_cols(b - a, c - a, d - a) * element.inverse_rest;
            let next = element.viscous * (1.0 - alpha) + f * alpha;
            let determinant = next.determinant();
            if determinant.is_finite() && determinant > 1.0e-9 {
                element.viscous = next;
                element.viscous_inverse = next.inverse();
            }
        }
    }

    /// Minimize elastic plus incremental inertial energy from the current feasible pose.
    /// Projection is applied to every trial so the line search judges accepted contact motion.
    pub(super) fn iterate(
        &mut self,
        positions: &mut [Vec3],
        targets: &[Vec3],
        active_contacts: &mut [Option<ActiveContact>],
        max_displacement_m: f32,
        mut project: impl FnMut(usize, Vec3) -> Vec3,
    ) {
        // An external garment correction changes the accepted iterate. Its
        // displacement cannot be used as part of the elastic search history.
        if positions != self.candidate.as_slice() {
            self.previous_energy_gradient_norm_sq = 0.0;
        }
        let Some(energy) = evaluate(
            &self.elements,
            self.material,
            self.rest_volume,
            &self.inertial_weight,
            &self.prediction,
            positions,
            Some(&mut self.gradient),
            Some(&mut self.volume_gradient),
        ) else {
            self.previous_energy_gradient_norm_sq = 0.0;
            return;
        };
        let mut norm_sq = 0.0;
        let mut projected_norm_sq = 0.0;
        let mut gradient_change = 0.0;
        for (index, gradient) in self.projected_gradient.iter_mut().enumerate() {
            *gradient = DVec3::ZERO;
            if self.inertial_weight[index] == 0.0 {
                continue;
            }
            *gradient = self.gradient[index];
            if let Some(contact) = active_contacts[index] {
                let normal = contact.normal.as_dvec3();
                let along = gradient.dot(normal);
                if along > 0.0
                    && contact.normal.dot(positions[index] - contact.point)
                        <= CONTACT_TANGENT_SLOP_M
                {
                    *gradient -= normal * along;
                }
            }
            let preconditioned = *gradient * self.inverse_diagonal[index];
            projected_norm_sq += gradient.length_squared();
            norm_sq += gradient.dot(preconditioned);
            gradient_change += preconditioned.dot(*gradient - self.previous_gradient[index]);
        }
        if projected_norm_sq < 1e-14 {
            self.previous_energy_gradient_norm_sq = 0.0;
            return;
        }
        // Preconditioned Polak–Ribière history is local to one substep. Restart
        // when the constraint projection invalidates a descent direction.
        let mut beta = if self.previous_energy_gradient_norm_sq > 0.0 {
            (gradient_change / self.previous_energy_gradient_norm_sq).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let previous_slope: f64 = self
            .projected_gradient
            .iter()
            .zip(&self.previous_direction)
            .map(|(gradient, direction)| gradient.dot(*direction))
            .sum();
        if beta * previous_slope > 0.8 * norm_sq {
            beta = 0.0;
        }
        for attempt in 0..=usize::from(beta > 0.0) {
            let beta = if attempt == 0 { beta } else { 0.0 };
            for (index, direction) in self.direction.iter_mut().enumerate() {
                *direction = -self.projected_gradient[index] * self.inverse_diagonal[index]
                    + self.previous_direction[index] * beta;
            }
            let backtracks = if beta > 0.0 { 8 } else { 18 };
            if self.try_step(
                positions,
                targets,
                active_contacts,
                max_displacement_m,
                energy,
                backtracks,
                &mut project,
            ) {
                self.previous_gradient
                    .copy_from_slice(&self.projected_gradient);
                self.previous_direction.copy_from_slice(&self.direction);
                self.previous_energy_gradient_norm_sq = norm_sq;
                return;
            }
        }
        self.previous_energy_gradient_norm_sq = 0.0;
    }

    fn try_step(
        &mut self,
        positions: &mut [Vec3],
        targets: &[Vec3],
        active_contacts: &mut [Option<ActiveContact>],
        max_displacement_m: f32,
        energy: f64,
        backtracks: usize,
        mut project: impl FnMut(usize, Vec3) -> Vec3,
    ) -> bool {
        let mut scale = 2.0;
        for _ in 0..backtracks {
            let mut directional_change = 0.0;
            self.candidate_contacts.copy_from_slice(active_contacts);
            for (index, &position) in positions.iter().enumerate() {
                self.candidate[index] = position;
                if self.inertial_weight[index] > 0.0 {
                    let trial = (position.as_dvec3() + self.direction[index] * scale).as_vec3();
                    let target = targets[index];
                    let bounded = target + (trial - target).clamp_length_max(max_displacement_m);
                    let projected = project(index, bounded);
                    record_contact(&mut self.candidate_contacts[index], bounded, projected);
                    self.candidate[index] = projected;
                    directional_change +=
                        self.gradient[index].dot((projected - position).as_dvec3());
                }
            }
            if directional_change < 0.0
                && evaluate(
                    &self.elements,
                    self.material,
                    self.rest_volume,
                    &self.inertial_weight,
                    &self.prediction,
                    &self.candidate,
                    None,
                    None,
                )
                .is_some_and(|candidate_energy| {
                    candidate_energy <= energy + directional_change * 1e-4
                })
            {
                positions.copy_from_slice(&self.candidate);
                active_contacts.copy_from_slice(&self.candidate_contacts);
                return true;
            }
            scale *= 0.5;
        }
        false
    }
}

fn corner_gradients(columns: DMat3) -> [DVec3; 4] {
    let [b, c, d] = [columns.x_axis, columns.y_axis, columns.z_axis];
    [-(b + c + d), b, c, d]
}

fn evaluate(
    elements: &[Element],
    material: TetrahedralElasticMaterial,
    rest_volume: f64,
    inertial_weight: &[f64],
    prediction: &[Vec3],
    positions: &[Vec3],
    mut gradient: Option<&mut [DVec3]>,
    mut volume_gradient: Option<&mut [DVec3]>,
) -> Option<f64> {
    let mut energy = 0.0;
    let shear = f64::from(material.shear_pa);
    let bulk = f64::from(material.bulk_pa);
    let pressure = f64::from(material.volume_pressure_pa);
    let viscoelastic = material.viscoelastic_relaxation_s > 0.0;
    let equilibrium = f64::from(material.viscoelastic_equilibrium_fraction);
    let mut total_volume = 0.0;
    if let Some(gradient) = gradient.as_deref_mut() {
        gradient.fill(DVec3::ZERO);
    }
    if pressure > 0.0 {
        if let Some(volume_gradient) = volume_gradient.as_deref_mut() {
            volume_gradient.fill(DVec3::ZERO);
        }
    }
    for element in elements {
        let [a, b, c, d] = element.vertices.map(|i| positions[i].as_dvec3());
        let f = DMat3::from_cols(b - a, c - a, d - a) * element.inverse_rest;
        let invariant =
            f.x_axis.length_squared() + f.y_axis.length_squared() + f.z_axis.length_squared();
        let cofactor = DMat3::from_cols(
            f.y_axis.cross(f.z_axis),
            f.z_axis.cross(f.x_axis),
            f.x_axis.cross(f.y_axis),
        );
        let jacobian = f.x_axis.dot(cofactor.x_axis);
        if !jacobian.is_finite() || jacobian <= f64::from(MIN_VOLUME_RATIO) {
            return None;
        }
        let isochoric = jacobian.powf(-2.0 / 3.0);
        let dilatation = jacobian - 1.0;
        if pressure > 0.0 {
            total_volume += element.rest_volume * jacobian;
        }
        // Equilibrium branch: the whole material at default (viscoelastic off),
        // or the `k_inf` fraction of a generalized Maxwell solid.
        let equilibrium_weight = if viscoelastic { equilibrium } else { 1.0 };
        energy += element.rest_volume
            * (equilibrium_weight * 0.5 * shear * (isochoric * invariant - 3.0)
                + 0.5 * bulk * dilatation.powi(2));
        if let Some(gradient) = gradient.as_deref_mut() {
            let stress = (f - cofactor * (invariant / (3.0 * jacobian)))
                * (shear * isochoric * equilibrium_weight)
                + cofactor * (bulk * dilatation);
            let columns = (stress * element.inverse_rest.transpose()) * element.rest_volume;
            for (index, value) in element.vertices.into_iter().zip(corner_gradients(columns)) {
                gradient[index] += value;
            }
        }
        if viscoelastic {
            // Maxwell branch: Neo-Hookean stress of F_e = F * F_v^-1. The
            // per-tet history matrix F_v relaxes toward F after each substep,
            // so a held strain decays to the equilibrium fraction.
            let f_e = f * element.viscous_inverse;
            let invariant_e = f_e.x_axis.length_squared()
                + f_e.y_axis.length_squared()
                + f_e.z_axis.length_squared();
            let cofactor_e = DMat3::from_cols(
                f_e.y_axis.cross(f_e.z_axis),
                f_e.z_axis.cross(f_e.x_axis),
                f_e.x_axis.cross(f_e.y_axis),
            );
            let jacobian_e = f_e.x_axis.dot(cofactor_e.x_axis);
            if !jacobian_e.is_finite() || jacobian_e <= f64::from(MIN_VOLUME_RATIO) {
                return None;
            }
            let isochoric_e = jacobian_e.powf(-2.0 / 3.0);
            let branch_weight = 1.0 - equilibrium;
            energy += branch_weight
                * element.rest_volume
                * (0.5 * shear * (isochoric_e * invariant_e - 3.0));
            if let Some(gradient) = gradient.as_deref_mut() {
                let stress_e =
                    (f_e - cofactor_e * (invariant_e / (3.0 * jacobian_e))) * (shear * isochoric_e);
                let columns = (stress_e
                    * element.viscous_inverse.transpose()
                    * element.inverse_rest.transpose())
                    * (element.rest_volume * branch_weight);
                for (index, value) in element.vertices.into_iter().zip(corner_gradients(columns)) {
                    gradient[index] += value;
                }
            }
        }
        if pressure > 0.0 {
            if let Some(volume_gradient) = volume_gradient.as_deref_mut() {
                let columns = (cofactor * element.inverse_rest.transpose()) * element.rest_volume;
                for (index, value) in element.vertices.into_iter().zip(corner_gradients(columns)) {
                    volume_gradient[index] += value;
                }
            }
        }
    }
    if pressure > 0.0 {
        let ratio = total_volume / rest_volume;
        if !ratio.is_finite() || ratio <= 0.0 {
            return None;
        }
        // p * V0 * (x - 1 - ln x): zero and stationary at the rest volume,
        // dE/dV = p (1 - V0/V) so compressed cages push out and inflated cages
        // pull in. The energy is convex in V.
        energy += pressure * rest_volume * (ratio - 1.0 - ratio.ln());
        if let Some(gradient) = gradient.as_deref_mut() {
            if let Some(volume_gradient) = volume_gradient.as_deref() {
                let derivative = pressure * (1.0 - 1.0 / ratio);
                for (index, value) in volume_gradient.iter().enumerate() {
                    gradient[index] += *value * derivative;
                }
            }
        }
    }
    for (index, &weight) in inertial_weight.iter().enumerate() {
        if weight > 0.0 {
            let displacement = positions[index].as_dvec3() - prediction[index].as_dvec3();
            energy += 0.5 * weight * displacement.length_squared();
            if let Some(gradient) = gradient.as_deref_mut() {
                gradient[index] += displacement * weight;
            }
        }
    }
    energy.is_finite().then_some(energy)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cube_cage() -> (Vec<Vec3>, Vec<[usize; 4]>) {
        let mut rest = (0..8)
            .map(|i| {
                Vec3::new(
                    ((i >> 2) & 1) as f32 * 0.12,
                    if i & 2 == 0 { -0.09 } else { 0.09 },
                    if i & 1 == 0 { -0.09 } else { 0.09 },
                )
            })
            .collect::<Vec<_>>();
        rest.push(Vec3::X * 0.06);
        let faces = [
            [0, 1, 3, 2],
            [4, 6, 7, 5],
            [0, 4, 5, 1],
            [2, 3, 7, 6],
            [0, 2, 6, 4],
            [1, 5, 7, 3],
        ];
        let tetrahedra: Vec<_> = faces
            .into_iter()
            .flat_map(|[a, b, c, d]| [[8, a, b, c], [8, a, c, d]])
            .collect();
        (rest, tetrahedra)
    }

    fn default_material() -> TetrahedralElasticMaterial {
        TetrahedralElasticMaterial {
            shear_pa: 1000.0,
            bulk_pa: 100_000.0,
            volume_pressure_pa: 0.0,
            viscoelastic_relaxation_s: 0.0,
            viscoelastic_equilibrium_fraction: 0.35,
        }
    }

    fn cage_with(material: TetrahedralElasticMaterial) -> ElasticCage {
        let (rest, tetrahedra) = cube_cage();
        let inverse_mass = vec![0.0_f32; rest.len()];
        ElasticCage::new(&rest, tetrahedra.into_iter(), &inverse_mass, material)
    }

    fn gradient_of(cage: &ElasticCage, positions: &[Vec3]) -> Vec<DVec3> {
        let count = positions.len();
        let inertial_weight = vec![0.0_f64; count];
        let mut gradient = vec![DVec3::ZERO; count];
        let energy = evaluate(
            &cage.elements,
            cage.material,
            cage.rest_volume,
            &inertial_weight,
            positions,
            positions,
            Some(&mut gradient),
            None,
        )
        .expect("finite energy");
        assert!(energy.is_finite());
        gradient
    }

    /// Derivative of the energy for a uniform scaling of the deformation
    /// about the centre: positive means the cage pushes outward.
    fn radial_force_proxy(gradient: &[DVec3], positions: &[Vec3], center: Vec3) -> f64 {
        -gradient
            .iter()
            .enumerate()
            .map(|(i, g)| g.dot((positions[i] - center).as_dvec3()))
            .sum::<f64>()
    }

    #[test]
    fn volume_pressure_is_zero_at_rest_and_restores_the_rest_volume() {
        let (rest, _) = cube_cage();
        let center = Vec3::new(0.06, 0.0, 0.0);
        let mut material = default_material();
        material.volume_pressure_pa = 50_000.0;
        let cage = cage_with(material);

        let rest_gradient = gradient_of(&cage, &rest);
        let momentum: DVec3 = rest_gradient.iter().copied().sum();
        assert!(
            momentum.length() < 1e-9,
            "pressure gradient momentum {momentum:?}"
        );
        assert!(
            rest_gradient.iter().all(|g| g.length() < 1e-9),
            "pressure is zero at rest"
        );

        let scaled = |linear: f32| -> Vec<Vec3> {
            rest.iter()
                .map(|&p| center + (p - center) * linear)
                .collect()
        };
        for (ratio, expected_sign) in [(0.8_f32, 1.0), (1.2_f32, -1.0)] {
            let positions = scaled(ratio.cbrt());
            let gradient = gradient_of(&cage, &positions);
            let momentum: DVec3 = gradient.iter().copied().sum();
            assert!(
                momentum.length() < 1e-9,
                "pressure conserves momentum at {ratio}: {momentum:?}"
            );
            let force = radial_force_proxy(&gradient, &positions, center);
            assert!(
                force * expected_sign > 0.0,
                "pressure force at {ratio} V0 has the wrong sign: {force}"
            );
        }
    }

    #[test]
    fn maxwell_step_hold_relaxes_to_the_equilibrium_fraction() {
        let (rest, _) = cube_cage();
        let center = Vec3::new(0.06, 0.0, 0.0);
        let mut material = default_material();
        material.viscoelastic_relaxation_s = 1.5;
        material.viscoelastic_equilibrium_fraction = 0.35;
        let mut cage = cage_with(material);

        // A held 2 % simple shear: J = 1, so this is a pure deviatoric step;
        // the volumetric response stays elastic. The shear reaction is the
        // full instantaneous material at t=0 and relaxes toward k_inf.
        let gamma = 0.02_f32;
        let positions: Vec<Vec3> = rest
            .iter()
            .map(|&p| {
                let q = p - center;
                center + Vec3::new(q.x + gamma * q.y, q.y, q.z)
            })
            .collect();
        let reaction = |cage: &ElasticCage| -> f64 {
            gradient_of(cage, &positions)
                .iter()
                .enumerate()
                .map(|(i, g)| g.x * f64::from((rest[i] - center).y))
                .sum::<f64>()
        };
        let initial = reaction(&cage);
        assert!(initial > 0.0);

        let mut last = initial;
        for _ in 0..720 {
            cage.relax(1.0 / 120.0, &positions);
            last = reaction(&cage);
        }
        let normalized = last / initial;
        let analytic = 0.35 + 0.65 * (-6.0_f64 / 1.5).exp();
        println!("step-hold 6 s normalized shear force {normalized:.4} (analytic {analytic:.4})");
        assert!(
            (normalized - analytic).abs() < 0.02,
            "6 s normalized force {normalized:.4}, analytic {analytic:.4}"
        );
        assert!(
            (normalized - 0.35).abs() <= 0.05,
            "6 s normalized force {normalized:.4} is outside 0.35 ± 0.05"
        );

        // Frame-rate independence: the exponential geometric update reaches
        // the same internal state whatever the substep size.
        let mut coarse = cage_with(material);
        for _ in 0..360 {
            coarse.relax(1.0 / 60.0, &positions);
        }
        let coarse_force = reaction(&coarse);
        println!(
            "relaxation at 6 s: 60 Hz {} vs 120 Hz {normalized}",
            coarse_force / initial
        );
        assert!(
            (coarse_force / initial - normalized).abs() < 1e-3,
            "60 Hz relaxation {} vs 120 Hz {normalized}",
            coarse_force / initial
        );

        cage.reset_history();
        let reset = reaction(&cage);
        assert!(
            (reset - initial).abs() < 1e-6,
            "reset restores the instantaneous state"
        );
    }
}
