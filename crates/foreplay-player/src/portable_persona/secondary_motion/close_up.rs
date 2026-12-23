// SPDX-License-Identifier: MPL-2.0

use bevy_math::{Affine3A, Mat3, Mat4, Quat, Vec3};
use foreplay_persona::secondary_motion::{
    CloseUpTissue, SecondaryMotionRegionId,
    contact::{SecondaryMotionCollider, project_secondary_motion_contact},
    tetrahedral::{TetrahedralSurfaceBinding, TetrahedralTissueState, TetrahedralTissueStep},
};

use crate::portable_persona::PersonaTissueMetrics;

use super::garment::{CoupledGarment, GarmentPose};

#[derive(Clone, Copy, Debug)]
struct JointFrame {
    origin: Vec3,
    rotation: Quat,
}

impl JointFrame {
    fn from_matrix(matrix: Mat4) -> Option<Self> {
        let origin = matrix.w_axis.truncate();
        let x = matrix.x_axis.truncate().try_normalize()?;
        let input_y = matrix.y_axis.truncate().try_normalize()?;
        let input_z = matrix.z_axis.truncate().try_normalize()?;
        let z = x.cross(input_y).try_normalize()?;
        if x.dot(input_y).abs() > 1e-3 || z.dot(input_z) < 0.999 {
            return None;
        }
        let y = z.cross(x);
        let rotation = Quat::from_mat3(&Mat3::from_cols(x, y, z));
        (origin.is_finite() && rotation.is_finite()).then_some(Self { origin, rotation })
    }

    fn transform(self, local: Vec3) -> Vec3 {
        self.origin + self.rotation * local
    }

    fn inverse_transform(self, model: Vec3) -> Vec3 {
        self.rotation.inverse() * (model - self.origin)
    }

    fn lerp(self, next: Self, alpha: f32) -> Self {
        Self {
            origin: self.origin.lerp(next.origin, alpha),
            rotation: self.rotation.slerp(next.rotation, alpha),
        }
    }

    fn rebase(self, transform: Affine3A) -> Option<Self> {
        Self::from_matrix(
            Mat4::from(transform) * Mat4::from_rotation_translation(self.rotation, self.origin),
        )
    }
}

#[derive(Debug)]
struct Contact {
    collider: SecondaryMotionCollider,
    joint: usize,
    particles: Vec<usize>,
    frame: Option<JointFrame>,
    substeps: Vec<(JointFrame, JointFrame)>,
}

fn project_contacts(
    contacts: &[Contact],
    indices: &[usize],
    substep: usize,
    previous: Vec3,
    proposed: Vec3,
) -> Vec3 {
    let mut point = proposed;
    for _ in 0..6 {
        for &index in indices {
            let contact = &contacts[index];
            let (old, new) = contact.substeps[substep];
            let projected = project_secondary_motion_contact(
                old.inverse_transform(previous),
                new.inverse_transform(point),
                &contact.collider,
            );
            if projected.safe_normal.is_some() {
                point = new.transform(projected.position_m);
            }
        }
        if indices.len() <= 1
            || indices.iter().all(|&index| {
                let contact = &contacts[index];
                let new = contact.substeps[substep].1;
                contact
                    .collider
                    .signed_clearance_m(new.inverse_transform(point))
                    >= -1e-5
            })
        {
            break;
        }
    }
    point
}

#[derive(Debug)]
pub(super) struct CloseUpRegion {
    id: SecondaryMotionRegionId,
    rest_local: Vec<Vec3>,
    targets_m: Vec<Vec3>,
    state: TetrahedralTissueState,
    contacts: Vec<Contact>,
    contacts_by_particle: Vec<Vec<usize>>,
    tetrahedra: usize,
    substeps: u8,
    valid: bool,
    failed_ticks: u64,
    unsatisfied_contact_ticks: u64,
    max_clearance_violation_m: f32,
    garment: Option<CoupledGarment>,
}

impl CloseUpRegion {
    pub(super) fn new(
        id: SecondaryMotionRegionId,
        anchor: usize,
        cage: CloseUpTissue,
        garment: Option<CoupledGarment>,
    ) -> Result<Self, String> {
        let rest_local: Vec<_> = cage
            .rest_points_m
            .into_iter()
            .map(Vec3::from_array)
            .collect();
        let state = TetrahedralTissueState::new(
            &rest_local,
            &cage.tetrahedra,
            &cage.pinned_points,
            cage.config,
        )?;
        let mut contacts_by_particle = vec![Vec::new(); rest_local.len()];
        let contacts = cage
            .contacts
            .into_iter()
            .enumerate()
            .map(|(index, binding)| {
                for &particle in &binding.particles {
                    contacts_by_particle[particle].push(index);
                }
                Contact {
                    collider: binding.collider,
                    joint: binding.joint_node.unwrap_or(anchor),
                    particles: binding.particles,
                    frame: None,
                    substeps: Vec::with_capacity(cage.config.substeps as usize),
                }
            })
            .collect();
        Ok(Self {
            id,
            targets_m: rest_local.clone(),
            rest_local,
            state,
            contacts,
            contacts_by_particle,
            tetrahedra: cage.tetrahedra.len(),
            substeps: cage.config.substeps,
            valid: false,
            failed_ticks: 0,
            unsatisfied_contact_ticks: 0,
            max_clearance_violation_m: 0.0,
            garment,
        })
    }

    pub(super) fn reset(&mut self) {
        self.valid = false;
        self.max_clearance_violation_m = 0.0;
    }

    pub(super) fn update(
        &mut self,
        anchor: Mat4,
        pose: GarmentPose<'_>,
        dt: f32,
        reset: bool,
        previous_to_current: Option<Affine3A>,
    ) {
        if self
            .update_inner(anchor, pose, dt, reset, previous_to_current)
            .is_err()
        {
            self.reset();
            self.failed_ticks += 1;
        }
    }

    fn update_inner(
        &mut self,
        anchor: Mat4,
        pose: GarmentPose<'_>,
        dt: f32,
        reset: bool,
        previous_to_current: Option<Affine3A>,
    ) -> Result<(), String> {
        let frame = JointFrame::from_matrix(anchor).ok_or("invalid cage anchor frame")?;
        for (target, &rest) in self.targets_m.iter_mut().zip(&self.rest_local) {
            *target = frame.transform(rest);
        }
        let reset = reset || !self.valid;
        for contact in &mut self.contacts {
            let current = JointFrame::from_matrix(pose.world[contact.joint])
                .ok_or("invalid contact joint frame")?;
            let previous = if reset {
                current
            } else {
                let previous = contact.frame.unwrap_or(current);
                match previous_to_current {
                    Some(transform) => previous
                        .rebase(transform)
                        .ok_or("invalid rebased contact joint frame")?,
                    None => previous,
                }
            };
            contact.frame = Some(current);
            contact.substeps.clear();
            for i in 0..self.substeps {
                let count = f32::from(self.substeps);
                contact.substeps.push((
                    previous.lerp(current, f32::from(i) / count),
                    previous.lerp(current, f32::from(i + 1) / count),
                ));
            }
        }
        if let Some(garment) = &mut self.garment {
            garment.prepare(pose, &self.targets_m, reset, previous_to_current)?;
        }
        if reset {
            self.state.reset(&self.targets_m)?;
        } else {
            if let Some(transform) = previous_to_current {
                self.state.change_frame(transform)?;
            }
            let contacts = &self.contacts;
            let contacts_by_particle = &self.contacts_by_particle;
            let substeps = self.substeps;
            let project = |particle: usize, previous, proposed, alpha: f32| {
                let index = ((alpha * f32::from(substeps)).round() as usize)
                    .saturating_sub(1)
                    .min(usize::from(substeps - 1));
                project_contacts(
                    contacts,
                    &contacts_by_particle[particle],
                    index,
                    previous,
                    proposed,
                )
            };
            if let Some(garment) = &mut self.garment {
                let result =
                    self.state
                        .step_with_coupling(&self.targets_m, dt, project, garment)?;
                if let Err(error) = garment.validate_step(self.state.positions()) {
                    self.state.reset(&self.targets_m)?;
                    return Err(error);
                }
                if matches!(
                    result,
                    TetrahedralTissueStep::InversionRollback
                        | TetrahedralTissueStep::DisplacementRollback
                ) {
                    garment.prepare(pose, &self.targets_m, true, None)?;
                }
            } else {
                self.state.step_with_contact(&self.targets_m, dt, project)?;
            }
        }
        self.valid = true;
        self.max_clearance_violation_m = 0.0;
        for contact in &self.contacts {
            let current = contact.frame.expect("all contacts were evaluated");
            for &particle in &contact.particles {
                let point = current.inverse_transform(self.state.positions()[particle]);
                self.max_clearance_violation_m = self
                    .max_clearance_violation_m
                    .max(-contact.collider.signed_clearance_m(point));
            }
        }
        if let Some(garment) = &self.garment {
            self.max_clearance_violation_m = self
                .max_clearance_violation_m
                .max(garment.clearance_violation_m());
        }
        self.unsatisfied_contact_ticks += u64::from(self.max_clearance_violation_m > 1e-4);
        Ok(())
    }

    pub(super) fn residual(&self, binding: TetrahedralSurfaceBinding) -> Vec3 {
        if self.valid {
            self.state.surface_residual(binding).unwrap_or(Vec3::ZERO)
        } else {
            Vec3::ZERO
        }
    }

    pub(super) fn garment_residual(&self, particle: usize) -> Vec3 {
        if self.valid {
            self.garment
                .as_ref()
                .map_or(Vec3::ZERO, |garment| garment.residual(particle))
        } else {
            Vec3::ZERO
        }
    }

    pub(super) fn metrics(&self) -> PersonaTissueMetrics {
        let metrics = self.state.metrics();
        PersonaTissueMetrics {
            region: self.id,
            cage_points: self.rest_local.len(),
            tetrahedra: self.tetrahedra,
            max_relative_volume_error: metrics.max_relative_volume_error,
            minimum_volume_ratio: metrics.min_volume_ratio,
            max_clearance_violation_m: self.max_clearance_violation_m,
            inversion_rollbacks: metrics.inversion_rollbacks,
            displacement_rollbacks: metrics.displacement_rollbacks,
            failed_ticks: self.failed_ticks,
            unsatisfied_contact_ticks: self.unsatisfied_contact_ticks,
            garment: self.garment.as_ref().map(CoupledGarment::metrics),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn secondary_motion_cage_rechecks_earlier_contacts_after_projecting_an_angled_plane() {
        let frame = JointFrame {
            origin: Vec3::ZERO,
            rotation: Quat::IDENTITY,
        };
        let contacts = [[1.0, 0.0, 0.0], [-0.6, 0.8, 0.0]].map(|outward| Contact {
            collider: SecondaryMotionCollider::GarmentPlane {
                point_m: [0.0; 3],
                outward,
                clearance_m: 0.0,
            },
            joint: 0,
            particles: vec![0],
            frame: Some(frame),
            substeps: vec![(frame, frame)],
        });
        for order in [[0, 1], [1, 0]] {
            let point = project_contacts(
                &contacts,
                &order,
                0,
                Vec3::new(-0.005, -0.01, 0.0),
                Vec3::new(0.01, 0.01, 0.0),
            );
            assert!(
                contacts
                    .iter()
                    .all(|contact| contact.collider.signed_clearance_m(point) > -5e-5)
            );
        }
    }
}
