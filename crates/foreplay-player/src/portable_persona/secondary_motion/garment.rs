// SPDX-License-Identifier: MPL-2.0

use std::collections::BTreeMap;

use bevy_math::{Affine3A, Mat4, Vec3};
use foreplay_persona::secondary_motion::{
    TissueGarment,
    garment::{GarmentCageProbe, GarmentContactMetrics, GarmentContactState},
    tetrahedral::TetrahedralContactCoupling,
};

use crate::portable_persona::glb::normalize_position;

#[derive(Debug, PartialEq)]
pub(in crate::portable_persona) struct GarmentMorph {
    pub name: String,
    pub baseline: f32,
    pub min: f32,
    pub max: f32,
    pub delta: Vec3,
}

#[derive(Debug, PartialEq)]
pub(in crate::portable_persona) struct GarmentSkinVertex {
    pub node: usize,
    pub local: Vec3,
    pub influences: Vec<(usize, Mat4, f32)>,
    pub morphs: Vec<GarmentMorph>,
}

impl GarmentSkinVertex {
    fn sample(&self, world: &[Mat4], controls: Option<&BTreeMap<String, f32>>) -> Vec3 {
        let mut local = self.local;
        if let Some(controls) = controls {
            for morph in &self.morphs {
                if let Some(&weight) = controls.get(&morph.name) {
                    local += morph.delta * (weight.clamp(morph.min, morph.max) - morph.baseline);
                }
            }
        }
        let transform = if self.influences.is_empty() {
            world[self.node]
        } else {
            self.influences
                .iter()
                .fold(Mat4::ZERO, |matrix, &(joint, inverse, weight)| {
                    matrix + (world[joint] * inverse) * weight
                })
        };
        transform.transform_point3(local)
    }
}

#[derive(Debug)]
pub(super) struct CoupledGarment {
    state: GarmentContactState,
    drivers: Vec<GarmentSkinVertex>,
    skin_drivers: Vec<Option<GarmentSkinVertex>>,
    probes: Vec<GarmentCageProbe>,
    skin_offsets: Vec<Option<Vec3>>,
    probe_offsets: Vec<Vec3>,
    previous_probe_offsets: Vec<Vec3>,
    substep_probe_offsets: Vec<Vec3>,
    targets: Vec<Vec3>,
    previous_targets: Vec<Vec3>,
    substep_targets: Vec<Vec3>,
    error: Option<String>,
    clearance_m: f32,
    layer_clearance_m: f32,
}

#[derive(Clone, Copy)]
pub(super) struct GarmentPose<'a> {
    pub world: &'a [Mat4],
    pub controls: Option<&'a BTreeMap<String, f32>>,
    pub center: Vec3,
    pub height: f32,
    pub waist: f32,
}

impl CoupledGarment {
    pub(super) fn new(
        asset: TissueGarment,
        drivers: Vec<GarmentSkinVertex>,
        skin_drivers: Vec<Option<GarmentSkinVertex>>,
        rest_world: &[Mat4],
    ) -> Result<Self, String> {
        let clearance_m = asset.config.clearance_m;
        let layer_config = asset.layer_contact.unwrap_or_default();
        let rest = drivers
            .iter()
            .map(|driver| driver.sample(rest_world, None))
            .collect::<Vec<_>>();
        let state = GarmentContactState::new_with_layers(
            &rest,
            &asset.triangles,
            &asset.pinned,
            &asset.probes,
            asset.config,
            &asset.layer_starts,
            layer_config,
        )?;
        let probe_offsets = vec![Vec3::ZERO; asset.probes.len()];
        Ok(Self {
            state,
            drivers,
            skin_offsets: vec![None; skin_drivers.len()],
            skin_drivers,
            probes: asset.probes,
            previous_probe_offsets: probe_offsets.clone(),
            substep_probe_offsets: probe_offsets.clone(),
            probe_offsets,
            targets: rest.clone(),
            previous_targets: rest.clone(),
            substep_targets: rest,
            error: None,
            clearance_m,
            layer_clearance_m: layer_config.clearance_m,
        })
    }

    pub(super) fn prepare(
        &mut self,
        pose: GarmentPose<'_>,
        cage_targets: &[Vec3],
        reset: bool,
        previous_to_current: Option<Affine3A>,
    ) -> Result<(), String> {
        self.error = None;
        self.previous_targets.copy_from_slice(&self.targets);
        self.previous_probe_offsets
            .copy_from_slice(&self.probe_offsets);
        if !reset && let Some(transform) = previous_to_current {
            self.state.change_frame(transform)?;
            for point in &mut self.previous_targets {
                *point = transform.transform_point3(*point);
            }
            for offset in &mut self.previous_probe_offsets {
                *offset = transform.transform_vector3(*offset);
            }
        }
        let GarmentPose {
            world,
            controls,
            center,
            height,
            waist,
        } = pose;
        let sample = |driver: &GarmentSkinVertex| {
            let model = driver.sample(world, controls);
            if waist == 0.0 {
                model
            } else {
                Vec3::from_array(normalize_position(model, center, height, waist)) * height + center
            }
        };
        for (target, driver) in self.targets.iter_mut().zip(&self.drivers) {
            *target = sample(driver);
        }
        for ((offset, driver), &target) in self
            .skin_offsets
            .iter_mut()
            .zip(&self.skin_drivers)
            .zip(cage_targets)
        {
            *offset = driver.as_ref().map(|driver| sample(driver) - target);
        }
        for (offset, probe) in self.probe_offsets.iter_mut().zip(&self.probes) {
            *offset = probe
                .particles
                .iter()
                .zip(probe.weights)
                .filter(|&(_, weight)| weight > 0.0)
                .try_fold(Vec3::ZERO, |sum, (&particle, weight)| {
                    self.skin_offsets[particle].map(|delta| sum + weight * delta)
                })
                .unwrap_or(Vec3::ZERO);
        }
        if reset {
            self.state.reset(&self.targets)?;
            self.state.set_probe_offsets(&self.probe_offsets)?;
        }
        Ok(())
    }

    pub(super) fn validate_step(&mut self, cage: &[Vec3]) -> Result<(), String> {
        if let Some(error) = self.error.take() {
            return Err(error);
        }
        self.state.measure_gaps(cage)?;
        Ok(())
    }

    pub(super) fn residual(&self, particle: usize) -> Vec3 {
        self.state.positions()[particle] - self.targets[particle]
    }

    pub(super) fn metrics(&self) -> GarmentContactMetrics {
        self.state.metrics()
    }

    pub(super) fn clearance_violation_m(&self) -> f32 {
        let metrics = self.state.metrics();
        metrics
            .minimum_gap_m
            .map_or(0.0, |gap| self.clearance_m - gap)
            .max(
                metrics
                    .minimum_layer_gap_m
                    .map_or(0.0, |gap| self.layer_clearance_m - gap),
            )
    }
}

impl TetrahedralContactCoupling for CoupledGarment {
    fn begin_step(&mut self) {
        self.state.begin_step();
    }

    fn begin_substep(&mut self, alpha: f32, dt_s: f32) {
        if self.error.is_some() {
            return;
        }
        for ((substep, old), next) in self
            .substep_targets
            .iter_mut()
            .zip(&self.previous_targets)
            .zip(&self.targets)
        {
            *substep = old.lerp(*next, alpha);
        }
        for ((substep, old), next) in self
            .substep_probe_offsets
            .iter_mut()
            .zip(&self.previous_probe_offsets)
            .zip(&self.probe_offsets)
        {
            *substep = old.lerp(*next, alpha);
        }
        if let Err(error) = self
            .state
            .begin_substep(&self.substep_targets, dt_s)
            .and_then(|()| self.state.set_probe_offsets(&self.substep_probe_offsets))
        {
            self.error = Some(error);
        }
    }

    fn solve_iteration(&mut self, cage: &mut [Vec3], inverse_mass: &[f32]) {
        if self.error.is_none()
            && let Err(error) = self.state.solve_iteration(cage, inverse_mass)
        {
            self.error = Some(error);
        }
    }

    fn finish_substep(&mut self) {
        if self.error.is_none()
            && let Err(error) = self.state.finish_substep()
        {
            self.error = Some(error);
        }
    }

    fn finish_step(&mut self, accepted: bool) {
        self.state.finish_step(accepted && self.error.is_none());
    }
}
