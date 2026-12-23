// SPDX-License-Identifier: MPL-2.0

use std::collections::{BTreeMap, BTreeSet};

mod close_up;
mod garment;

use bevy_math::{Affine3A, Mat3, Mat4, Quat, Vec3};
use foreplay_persona::secondary_motion::{
    GarmentSourceVertex, SecondaryMotionProfile, SecondaryMotionState, SecondaryMotionWeight,
    tetrahedral::TetrahedralSurfaceBinding,
};
use foreplay_render::HardwareDrawItem3D;

use super::{
    PersonaTissueMetrics, PortableTake,
    animation::PoseClip,
    glb::PlaybackPose,
    regional_normals::RegionalNormals,
    tissue_quality::{PersonaTissueQuality, QualityHandoff},
};
use close_up::CloseUpRegion;
use garment::{CoupledGarment, GarmentPose};
pub(super) use garment::{GarmentMorph, GarmentSkinVertex};

const TICK_HZ: f64 = 120.0;
const TICK_DT: f64 = 1.0 / TICK_HZ;
const DISCONTINUITY_M: f32 = 0.25;
const LOOP_TOLERANCE_M: f32 = 0.005;
const DISCONTINUITY_ROTATION_DOT: f32 = 0.642_787_6; // Cosine of half a 100-degree turn.

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct ActorPlacement {
    pub(super) origin: Vec3,
    pub(super) rotation: Quat,
    pub(super) scale: Vec3,
}

impl ActorPlacement {
    pub(super) fn matrix(self) -> Mat4 {
        Mat4::from_scale_rotation_translation(self.scale, self.rotation, self.origin)
    }

    fn valid(self) -> bool {
        self.origin.is_finite()
            && self.rotation.is_finite()
            && self.scale.is_finite()
            && self.scale.abs().min_element() > 1e-6
    }

    fn discontinuous_from(self, previous: Self) -> bool {
        self.origin.distance(previous.origin) > DISCONTINUITY_M
            || self.rotation.dot(previous.rotation).abs() < DISCONTINUITY_ROTATION_DOT
            || self.scale.signum() != previous.scale.signum()
    }

    fn lerp(self, next: Self, alpha: f32) -> Self {
        Self {
            origin: self.origin.lerp(next.origin, alpha),
            rotation: self.rotation.slerp(next.rotation, alpha),
            scale: self.scale.lerp(next.scale, alpha),
        }
    }

    fn previous_vector_basis(self, previous: Self) -> Mat3 {
        if self.rotation == previous.rotation && self.scale == previous.scale {
            return Mat3::IDENTITY;
        }
        Mat3::from_diagonal(self.scale.recip())
            * Mat3::from_quat(self.rotation.inverse() * previous.rotation)
            * Mat3::from_diagonal(previous.scale)
    }

    // Convert the previous source-metre frame to the current one. Rotating the
    // inertial state itself keeps damping and stiffness in the current rig axes.
    fn previous_to_current(self, previous: Self, center: Vec3, height: f32) -> Affine3A {
        let linear = self.previous_vector_basis(previous);
        let travel =
            (self.rotation.inverse() * (previous.origin - self.origin)) / self.scale * height;
        Affine3A::from_mat3_translation(linear, center - linear * center + travel)
    }
}

#[derive(Debug)]
struct RegionMotion {
    anchor_node: usize,
    anchor_offset_m: Vec3,
    frequency_hz: [f32; 3],
    damping_ratio: [f32; 3],
    max_offset_m: f32,
    reset_on_wrap: bool,
    last_anchor: Option<Vec3>,
    state: SecondaryMotionState,
    residual_m: Vec3,
    close_up: Option<CloseUpRegion>,
}

#[derive(Clone, Copy)]
struct RegionQualityTick {
    simulate_close_up: bool,
    reseed_close_up: bool,
}

impl RegionMotion {
    fn update(
        &mut self,
        pose: GarmentPose<'_>,
        wrapped: bool,
        reset: bool,
        previous_to_current: Option<Affine3A>,
        quality: RegionQualityTick,
    ) {
        let anchor = anchor_point(pose.world[self.anchor_node], self.anchor_offset_m);
        let reset = reset
            || (wrapped && self.reset_on_wrap)
            || self
                .last_anchor
                .is_some_and(|last| last.distance(anchor) > DISCONTINUITY_M);
        self.last_anchor = Some(anchor);
        if let Some(close_up) = &mut self.close_up {
            if quality.simulate_close_up {
                close_up.update(
                    pose.world[self.anchor_node],
                    pose,
                    TICK_DT as f32,
                    reset || quality.reseed_close_up,
                    previous_to_current,
                );
            } else if reset || quality.reseed_close_up {
                close_up.reset();
            }
        }
        if reset {
            self.state.reset();
        } else if let Some(transform) = previous_to_current {
            self.state.change_frame(transform);
        }
        self.residual_m = self.state.step(
            anchor,
            TICK_DT as f32,
            self.frequency_hz,
            self.damping_ratio,
            self.max_offset_m,
        );
    }
}

fn anchor_point(world: Mat4, offset_m: Vec3) -> Vec3 {
    // The offset is authored in metres even when a source rig's joint hierarchy
    // carries a centimetre-to-metre scale.
    world.w_axis.truncate()
        + world.x_axis.truncate().normalize_or(Vec3::X) * offset_m.x
        + world.y_axis.truncate().normalize_or(Vec3::Y) * offset_m.y
        + world.z_axis.truncate().normalize_or(Vec3::Z) * offset_m.z
}

#[derive(Debug)]
struct DrawWeights {
    region: usize,
    weights: Vec<SecondaryMotionWeight>,
    cage_bindings: Option<Vec<Option<TetrahedralSurfaceBinding>>>,
}

#[derive(Debug)]
struct GarmentDrawVertex {
    region: usize,
    particle: usize,
    vertex: usize,
}

#[derive(Debug)]
pub(super) struct SecondaryMotion {
    regions: Vec<RegionMotion>,
    draws: Vec<Vec<DrawWeights>>,
    garment_draws: Vec<Vec<GarmentDrawVertex>>,
    affected_normals: Vec<RegionalNormals>,
    spring_normals: Vec<RegionalNormals>,
    last_tick: Option<(u64, ActorPlacement)>,
    last_frame: Option<(f64, ActorPlacement)>,
    last_cage_placement: Option<ActorPlacement>,
    quality_request: Option<bool>,
    camera_cut: bool,
    handoff: QualityHandoff,
    close_up_work: u32,
    source_center: Vec3,
    source_height_m: f32,
    baseline_waist: f32,
}

impl SecondaryMotion {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new<'a>(
        profile: SecondaryMotionProfile,
        clip: Option<&PoseClip>,
        source_center: Vec3,
        source_height_m: f32,
        draw_indices: impl ExactSizeIterator<Item = &'a [u32]>,
        draw_index: impl Fn(usize, usize) -> usize,
        use_close_up: bool,
        rest_world: &[Mat4],
        baseline_waist: f32,
        garment_driver: impl Fn(GarmentSourceVertex) -> Result<GarmentSkinVertex, String>,
    ) -> Result<Self, String> {
        let mut draws: Vec<Vec<DrawWeights>> =
            (0..draw_indices.len()).map(|_| Vec::new()).collect();
        let mut garment_draws: Vec<Vec<GarmentDrawVertex>> =
            (0..draw_indices.len()).map(|_| Vec::new()).collect();
        let endpoints = clip.and_then(PoseClip::loop_endpoints);
        let mut close_up_work = 0_u32;
        let regions = profile
            .regions
            .into_iter()
            .enumerate()
            .map(|(index, mut region)| {
                let mut close_up = region.close_up.take().filter(|_| use_close_up);
                if let Some(cage) = &close_up {
                    let material_work = if cage.config.elastic_material.is_some() {
                        16
                    } else {
                        1
                    };
                    let garment_work = cage.garment.as_ref().map_or(0, |garment| {
                        let particle_work = garment.particles.len() as u32 * 2;
                        if garment.layer_starts.is_empty() {
                            particle_work
                        } else {
                            particle_work * 4
                        }
                    });
                    close_up_work = close_up_work.saturating_add(
                        (cage.tetrahedra.len() as u32 * material_work + garment_work)
                            * u32::from(cage.config.substeps)
                            * u32::from(cage.config.iterations),
                    );
                }
                let mut skin_keys = close_up
                    .as_ref()
                    .filter(|cage| cage.garment.is_some())
                    .map(|cage| vec![None; cage.rest_points_m.len()]);
                for target in region.targets {
                    let cage_bindings = if let Some(cage) = &close_up {
                        let surface = cage.surfaces.iter().find(|surface| {
                            (surface.node, surface.primitive) == (target.node, target.primitive)
                        });
                        let bindings: BTreeMap<_, _> = surface
                            .into_iter()
                            .flat_map(|surface| {
                                surface
                                    .bindings
                                    .iter()
                                    .map(|binding| (binding.vertex, binding.cage))
                            })
                            .collect();
                        let weights: BTreeMap<_, _> = target
                            .weights
                            .iter()
                            .map(|entry| (entry.vertex, entry.weight))
                            .collect();
                        if let Some(skin_keys) = &mut skin_keys {
                            for (&vertex, binding) in &bindings {
                                if weights[&vertex] == 1.0
                                    && let Some(corner) =
                                        binding.weights.iter().position(|&weight| weight == 1.0)
                                {
                                    let particle = cage.tetrahedra[binding.tetrahedron][corner];
                                    skin_keys[particle].get_or_insert(GarmentSourceVertex {
                                        node: target.node,
                                        primitive: target.primitive,
                                        vertex,
                                    });
                                }
                            }
                        }
                        Some(
                            target
                                .weights
                                .iter()
                                .map(|entry| bindings.get(&entry.vertex).copied())
                                .collect(),
                        )
                    } else {
                        None
                    };
                    draws[draw_index(target.node, target.primitive)].push(DrawWeights {
                        region: index,
                        weights: target.weights,
                        cage_bindings,
                    });
                }
                let garment =
                    if let Some(garment) = close_up.as_mut().and_then(|cage| cage.garment.take()) {
                        let drivers = garment
                            .particles
                            .iter()
                            .copied()
                            .map(&garment_driver)
                            .collect::<Result<Vec<_>, _>>()?;
                        let skin_drivers = skin_keys
                            .unwrap_or_default()
                            .into_iter()
                            .map(|source| source.map(&garment_driver).transpose())
                            .collect::<Result<Vec<_>, _>>()?;
                        for (particle, source) in garment.draw_vertices() {
                            if garment.particles[particle] != source
                                && garment_driver(source)? != drivers[particle]
                            {
                                return Err(
                                    "garment seam aliases require the same skin and morph anchors"
                                        .into(),
                                );
                            }
                            garment_draws[draw_index(source.node, source.primitive)].push(
                                GarmentDrawVertex {
                                    region: index,
                                    particle,
                                    vertex: source.vertex,
                                },
                            );
                        }
                        Some(CoupledGarment::new(
                            garment,
                            drivers,
                            skin_drivers,
                            rest_world,
                        )?)
                    } else {
                        None
                    };
                let pivot = Vec3::from_array(region.anchor_offset_m);
                let reset_on_wrap = endpoints.as_ref().is_some_and(|(start, end)| {
                    anchor_point(start[region.anchor_node], pivot)
                        .distance(anchor_point(end[region.anchor_node], pivot))
                        > LOOP_TOLERANCE_M
                });
                Ok::<_, String>(RegionMotion {
                    anchor_node: region.anchor_node,
                    anchor_offset_m: pivot,
                    frequency_hz: region.frequency_hz,
                    damping_ratio: region.damping_ratio,
                    max_offset_m: region.max_offset_m,
                    reset_on_wrap,
                    last_anchor: None,
                    state: SecondaryMotionState::default(),
                    residual_m: Vec3::ZERO,
                    close_up: close_up
                        .map(|cage| {
                            CloseUpRegion::new(region.id, region.anchor_node, cage, garment)
                        })
                        .transpose()?,
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        let (affected_normals, spring_normals) = draw_indices
            .zip(draws.iter().zip(&garment_draws))
            .map(|(indices, (targets, garment))| {
                let spring: BTreeSet<_> = targets
                    .iter()
                    .flat_map(|target| target.weights.iter().map(|entry| entry.vertex as u32))
                    .chain(garment.iter().map(|entry| entry.vertex as u32))
                    .collect();
                let close_up: BTreeSet<_> = targets
                    .iter()
                    .flat_map(|target| {
                        target.weights.iter().enumerate().filter_map(|(i, entry)| {
                            target
                                .cage_bindings
                                .as_ref()
                                .is_none_or(|bindings| bindings[i].is_some())
                                .then_some(entry.vertex as u32)
                        })
                    })
                    .chain(garment.iter().map(|entry| entry.vertex as u32))
                    .collect();
                (
                    RegionalNormals::new(indices, &close_up),
                    RegionalNormals::new(indices, &spring),
                )
            })
            .unzip();
        Ok(Self {
            regions,
            draws,
            garment_draws,
            affected_normals,
            spring_normals,
            last_tick: None,
            last_frame: None,
            last_cage_placement: None,
            quality_request: None,
            camera_cut: false,
            handoff: QualityHandoff::default(),
            close_up_work,
            source_center,
            source_height_m,
            baseline_waist,
        })
    }

    pub(super) fn reset(&mut self) {
        self.last_tick = None;
        self.last_frame = None;
        self.last_cage_placement = None;
        if self.quality_request.is_some() {
            self.handoff.tick(false, true);
        }
        for region in &mut self.regions {
            region.state.reset();
            if let Some(close_up) = &mut region.close_up {
                close_up.reset();
            }
            region.last_anchor = None;
            region.residual_m = Vec3::ZERO;
        }
    }

    pub(super) fn close_up_work(&self) -> u32 {
        self.close_up_work
    }

    pub(super) fn quality(&self) -> PersonaTissueQuality {
        let available = self.close_up_work > 0;
        PersonaTissueQuality {
            close_up_weight: if !available {
                0.0
            } else if self.quality_request.is_none() {
                1.0
            } else {
                self.handoff.blend()
            },
            simulating_close_up: available
                && (self.quality_request.is_none() || self.handoff.active()),
            close_up_work_units: self.close_up_work,
        }
    }

    pub(super) fn set_quality(&mut self, request: Option<bool>, camera_cut: bool) {
        let was_adaptive = self.quality_request.is_some();
        self.quality_request = request;
        if request.is_none() && was_adaptive {
            self.handoff = QualityHandoff::default();
            self.reset();
        }
        self.camera_cut |= camera_cut;
    }

    pub(super) fn tissue_metrics(&self) -> Vec<PersonaTissueMetrics> {
        self.regions
            .iter()
            .filter_map(|region| region.close_up.as_ref().map(CloseUpRegion::metrics))
            .collect()
    }

    pub(super) fn advance(
        &mut self,
        pose: &PlaybackPose,
        elapsed: f64,
        placement: ActorPlacement,
        take: Option<&PortableTake>,
    ) {
        if !placement.valid() || !elapsed.is_finite() || elapsed < 0.0 {
            self.reset();
            return;
        }
        let tick = (elapsed * TICK_HZ).floor() as u64;
        let previous_frame = self.last_frame.replace((elapsed, placement));
        let (Some((previous_time, previous_placement)), Some((last, _))) =
            (previous_frame, self.last_tick)
        else {
            self.sample_tick(pose, tick, placement, true, take);
            return;
        };
        if elapsed < previous_time
            || tick.saturating_sub(last) > 12
            || placement.discontinuous_from(previous_placement)
        {
            self.sample_tick(pose, tick, placement, true, take);
            return;
        }
        for step in last + 1..=tick {
            let fraction = ((step as f64 * TICK_DT - previous_time) / (elapsed - previous_time))
                .clamp(0.0, 1.0) as f32;
            let actor = if placement == previous_placement {
                placement
            } else {
                previous_placement.lerp(placement, fraction)
            };
            self.sample_tick(pose, step, actor, false, take);
        }
    }

    fn sample_tick(
        &mut self,
        pose: &PlaybackPose,
        tick: u64,
        placement: ActorPlacement,
        reset: bool,
        take: Option<&PortableTake>,
    ) {
        let time = tick as f64 * TICK_DT;
        let clip_world;
        let (world, wrapped) = match pose {
            PlaybackPose::Clip(clip) => {
                clip_world = clip.sample_world(time);
                let wrapped = clip.loop_index(time) != clip.loop_index(time - TICK_DT);
                (clip_world.as_slice(), wrapped)
            }
            PlaybackPose::Rest(rest) => (rest.world.as_slice(), false),
        };
        let previous = self.last_tick.map(|(_, previous)| previous);
        let cage_frame_changed = previous.is_some_and(|previous| {
            let nonuniform =
                placement.scale.abs().max_element() - placement.scale.abs().min_element() > 1e-5;
            previous.scale.distance(placement.scale) > 1e-5
                || (nonuniform && previous.rotation.dot(placement.rotation).abs() < 1.0 - 1e-6)
        });
        let previous_to_current =
            previous
                .filter(|&previous| previous != placement)
                .map(|previous| {
                    placement.previous_to_current(
                        previous,
                        self.source_center,
                        self.source_height_m,
                    )
                });
        let controls = take.map(|take| take.take.sample_at(time, take.looping));
        let waist = controls
            .and_then(|controls| controls.get("body/waist"))
            .map_or(self.baseline_waist, |weight| weight.clamp(-1.0, 1.0));
        let garment = GarmentPose {
            world,
            controls,
            center: self.source_center,
            height: self.source_height_m,
            waist,
        };
        let camera_cut = std::mem::take(&mut self.camera_cut);
        let (run_cage, reseed) = self.quality_request.map_or((true, false), |requested| {
            self.handoff
                .tick(requested, reset || cage_frame_changed || camera_cut)
        });
        let quality = RegionQualityTick {
            simulate_close_up: run_cage,
            reseed_close_up: reseed || cage_frame_changed,
        };
        for region in &mut self.regions {
            region.update(garment, wrapped, reset, previous_to_current, quality);
        }
        if run_cage {
            self.last_cage_placement = Some(placement);
        } else if reset || cage_frame_changed || camera_cut {
            self.last_cage_placement = None;
        }
        self.last_tick = Some((tick, placement));
    }

    /// Adds the (source metre) residual in the player's normalized draw space.
    pub(super) fn apply_to_draw(
        &self,
        index: usize,
        item: &mut HardwareDrawItem3D,
    ) -> Option<&RegionalNormals> {
        let (_, sampled) = self.last_tick?;
        let (_, current) = self.last_frame?;
        let sampled_to_current = current.previous_vector_basis(sampled);
        let cage_to_current = self.last_cage_placement.map_or(sampled_to_current, |cage| {
            current.previous_vector_basis(cage)
        });
        let close_up_weight = if self.quality_request.is_none() {
            1.0
        } else {
            self.handoff.blend()
        };
        let mut moved = false;
        for target in &self.draws[index] {
            let region = &self.regions[target.region];
            let mut transfer = |entry: &SecondaryMotionWeight, residual_m: Vec3| {
                let displacement: Vec3 = residual_m / self.source_height_m * entry.weight;
                if displacement == Vec3::ZERO {
                    return false;
                }
                let vertex = &mut item.vertices[entry.vertex];
                vertex.position = (Vec3::from_array(vertex.position) + displacement).to_array();
                true
            };
            if let (Some(cage), Some(bindings)) = (&region.close_up, &target.cage_bindings) {
                let spring = sampled_to_current * region.residual_m;
                for (entry, &binding) in target.weights.iter().zip(bindings) {
                    let tissue = binding.map_or(Vec3::ZERO, |binding| {
                        cage_to_current * cage.residual(binding)
                    });
                    let blended = if close_up_weight == 1.0 {
                        tissue
                    } else {
                        spring.lerp(tissue, close_up_weight)
                    };
                    moved |= transfer(entry, blended);
                }
            } else if region.residual_m != Vec3::ZERO {
                for entry in &target.weights {
                    moved |= transfer(entry, sampled_to_current * region.residual_m);
                }
            }
        }
        for entry in &self.garment_draws[index] {
            if let Some(cage) = &self.regions[entry.region].close_up {
                let displacement = (cage_to_current * cage.garment_residual(entry.particle)
                    / self.source_height_m)
                    * close_up_weight;
                if displacement != Vec3::ZERO {
                    let vertex = &mut item.vertices[entry.vertex];
                    vertex.position = (Vec3::from_array(vertex.position) + displacement).to_array();
                    moved = true;
                }
            }
        }
        moved.then_some(if close_up_weight == 1.0 {
            &self.affected_normals[index]
        } else {
            &self.spring_normals[index]
        })
    }
}
