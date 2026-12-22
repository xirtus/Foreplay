// SPDX-License-Identifier: MPL-2.0
//! Test-only XPBD prototype for cage-point/garment contact.
//!
//! Contact discovery and entering/leaving manifold management belong to the caller.
//! The cached sample weights and normal must describe the same material points
//! during the constraint iteration. Reselect them between substeps.

use bevy_math::Vec3;

#[path = "cloth_experiment/patch.rs"]
mod patch;

struct SurfaceSample<const N: usize> {
    positions: [Vec3; N],
    inverse_mass: [f32; N],
    barycentric: [f32; N],
}

impl<const N: usize> SurfaceSample<N> {
    fn point(&self) -> Vec3 {
        (0..N)
            .map(|i| self.positions[i] * self.barycentric[i])
            .sum()
    }

    fn inverse_effective_mass(&self) -> f32 {
        (0..N)
            .map(|i| self.inverse_mass[i] * self.barycentric[i].powi(2))
            .sum()
    }

    fn project(&mut self, correction: Vec3) {
        for (i, position) in self.positions.iter_mut().enumerate() {
            *position += correction * (self.inverse_mass[i] * self.barycentric[i]);
        }
    }
}

struct BarycentricContact {
    outward: Vec3,
    clearance_m: f32,
    compliance_m_per_n: f32,
    multiplier: f32,
}

impl BarycentricContact {
    fn gap(&self, tissue: &SurfaceSample<4>, garment: &SurfaceSample<3>) -> f32 {
        (garment.point() - tissue.point()).dot(self.outward) - self.clearance_m
    }

    fn project(
        &mut self,
        tissue: &mut SurfaceSample<4>,
        garment: &mut SurfaceSample<3>,
        dt_s: f32,
    ) {
        let inverse_effective_mass =
            tissue.inverse_effective_mass() + garment.inverse_effective_mass();
        if inverse_effective_mass == 0.0 {
            return;
        }
        let gap = self.gap(tissue, garment);
        let alpha = self.compliance_m_per_n / (dt_s * dt_s);
        let previous = self.multiplier;
        self.multiplier =
            (previous - (gap + alpha * previous) / (inverse_effective_mass + alpha)).max(0.0);
        let correction = self.outward * (self.multiplier - previous);
        tissue.project(-correction);
        garment.project(correction);
    }
}

fn samples() -> (SurfaceSample<4>, SurfaceSample<3>) {
    (
        SurfaceSample {
            positions: [
                Vec3::new(0.12, 0.0, 0.0),
                Vec3::new(0.12, 0.04, 0.0),
                Vec3::new(0.12, 0.0, 0.04),
                Vec3::new(0.08, 0.0, 0.0),
            ],
            inverse_mass: [4.0, 6.0, 3.0, 8.0],
            barycentric: [0.25, 0.35, 0.30, 0.10],
        },
        SurfaceSample {
            positions: [
                Vec3::new(0.108, -0.02, -0.02),
                Vec3::new(0.108, 0.06, -0.02),
                Vec3::new(0.108, -0.02, 0.06),
            ],
            inverse_mass: [15.0, 20.0, 20.0],
            barycentric: [0.30, 0.35, 0.35],
        },
    )
}

fn mass_moment<const N: usize>(sample: &SurfaceSample<N>) -> Vec3 {
    (0..N)
        .map(|i| sample.positions[i] / sample.inverse_mass[i])
        .sum()
}

#[test]
fn secondary_motion_contact_experiment_pushes_cloth_and_tissue_in_opposite_directions() {
    let (mut tissue, mut garment) = samples();
    let mut contact = BarycentricContact {
        outward: Vec3::X,
        clearance_m: 0.002,
        compliance_m_per_n: 0.0,
        multiplier: 0.0,
    };
    let initial_moment = mass_moment(&tissue) + mass_moment(&garment);
    let (tissue_start, garment_start) = (tissue.point(), garment.point());
    assert!(contact.gap(&tissue, &garment) < -0.009);
    contact.project(&mut tissue, &mut garment, 1.0 / 120.0);
    assert!(contact.gap(&tissue, &garment).abs() < 3.0e-8);
    assert!(contact.multiplier > 0.0);
    assert!(tissue.point().x < tissue_start.x);
    assert!(garment.point().x > garment_start.x);
    assert!((garment.point().x - garment_start.x) > (tissue_start.x - tissue.point().x));
    assert!((mass_moment(&tissue) + mass_moment(&garment)).distance(initial_moment) < 3.0e-8);
    eprintln!(
        "two-way hard contact: tissue {:+.4} mm, garment {:+.4} mm, terminal gap {:.6} mm",
        (tissue.point().x - tissue_start.x) * 1_000.0,
        (garment.point().x - garment_start.x) * 1_000.0,
        (contact.clearance_m + contact.gap(&tissue, &garment)) * 1_000.0,
    );
}

#[test]
fn secondary_motion_contact_experiment_compliance_obeys_xpbd_and_never_pulls_separated_surfaces() {
    let (mut tissue, mut garment) = samples();
    let dt_s = 1.0 / 120.0;
    let mut contact = BarycentricContact {
        outward: Vec3::X,
        clearance_m: 0.002,
        compliance_m_per_n: 0.000_3,
        multiplier: 0.0,
    };
    contact.project(&mut tissue, &mut garment, dt_s);
    let gap = contact.gap(&tissue, &garment);
    assert!(gap < 0.0 && contact.multiplier > 0.0);
    assert!((gap + contact.compliance_m_per_n / (dt_s * dt_s) * contact.multiplier).abs() < 3.0e-8);

    contact.multiplier = 0.0;
    garment.positions.iter_mut().for_each(|p| p.x += 0.01);
    let before = (tissue.positions, garment.positions);
    contact.project(&mut tissue, &mut garment, dt_s);
    assert_eq!(contact.multiplier, 0.0);
    assert_eq!(before, (tissue.positions, garment.positions));
}
