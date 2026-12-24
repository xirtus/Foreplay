// SPDX-License-Identifier: MPL-2.0
//! Localized tetrahedral XPBD for skinned character cages.

use std::collections::{BTreeMap, BTreeSet};

use bevy_math::{Affine3A, Vec3};
use serde::{Deserialize, Serialize};

#[path = "elastic.rs"]
mod elastic;

use elastic::ElasticCage;
pub use elastic::TetrahedralElasticMaterial;

const MIN_REST_VOLUME_M3: f32 = 1e-10;
const MIN_REST_QUALITY: f32 = 0.005;
const MIN_VOLUME_RATIO: f32 = 0.02;
const CONTACT_TANGENT_SLOP_M: f32 = 2e-6;
const MAX_PARTICLES: usize = 2_048;
const MAX_TETRAHEDRA: usize = 4_096;
const EDGE_CORNERS: [[usize; 2]; 6] = [[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]];
const FACE_CORNERS: [[usize; 3]; 4] = [[1, 2, 3], [0, 3, 2], [0, 1, 3], [0, 2, 1]];

/// Cage material parameters in SI units. Authored edge lengths and volumes define the rest shape.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TetrahedralTissueConfig {
    pub density_kg_m3: f32,
    /// Compliance in meters per newton for the edge-length constraints.
    pub edge_compliance: f32,
    /// Compliance in meters to the fifth per newton for the signed volume constraints.
    pub volume_compliance: f32,
    /// Local volume compliance floor under contact, in meters to the fifth per newton.
    /// Component volume pressure allows local compression and expansion to balance.
    #[serde(default = "default_contact_local_volume_compliance")]
    pub contact_local_volume_compliance: f32,
    pub damping_per_second: f32,
    pub max_displacement_m: f32,
    pub substeps: u8,
    pub iterations: u8,
    /// Use projected implicit elasticity when this constitutive material is authored.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub elastic_material: Option<TetrahedralElasticMaterial>,
}

impl Default for TetrahedralTissueConfig {
    fn default() -> Self {
        Self {
            density_kg_m3: 1_000.0,
            edge_compliance: 4e-3,
            volume_compliance: 5e-13,
            contact_local_volume_compliance: default_contact_local_volume_compliance(),
            damping_per_second: 11.0,
            max_displacement_m: 0.045,
            substeps: 2,
            iterations: 6,
            elastic_material: None,
        }
    }
}

fn default_contact_local_volume_compliance() -> f32 {
    1e-8
}

impl TetrahedralTissueConfig {
    pub fn validate(self) -> Result<(), String> {
        if !(1.0..=10_000.0).contains(&self.density_kg_m3)
            || !(0.0..=1.0).contains(&self.edge_compliance)
            || !(0.0..=1e-3).contains(&self.volume_compliance)
            || !(0.0..=1e-3).contains(&self.contact_local_volume_compliance)
            || !(0.0..=100.0).contains(&self.damping_per_second)
            || !(0.0 < self.max_displacement_m && self.max_displacement_m <= 0.25)
            || !(1..=8).contains(&self.substeps)
            || !(1..=24).contains(&self.iterations)
            || self
                .elastic_material
                .is_some_and(|material| !material.valid())
        {
            return Err("invalid tetrahedral tissue material or iteration limits".into());
        }
        Ok(())
    }
}

/// Convex embedding in one tetrahedron. Weights use the tetrahedron's authored corner order.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TetrahedralSurfaceBinding {
    pub tetrahedron: usize,
    pub weights: [f32; 4],
}

impl TetrahedralSurfaceBinding {
    pub fn validate(self, tetrahedron_count: usize) -> Result<(), String> {
        if self.tetrahedron >= tetrahedron_count
            || self.weights.iter().any(|w| !(0.0..=1.0).contains(w))
            || (self.weights.iter().sum::<f32>() - 1.0).abs() > 1e-4
        {
            return Err("invalid tetrahedral tissue surface binding".into());
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TetrahedralTissueStep {
    Initialized,
    Advanced,
    /// An inversion, collapsed element, or non-finite solve restored the validated targets.
    InversionRollback,
    /// The contact projection and displacement limit were incompatible.
    DisplacementRollback,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TetrahedralTissueMetrics {
    pub max_relative_volume_error: f32,
    pub min_volume_ratio: f32,
    pub max_displacement_m: f32,
    pub inversion_rollbacks: u64,
    pub displacement_rollbacks: u64,
}

/// A position-level constraint partner, such as a skinned garment surface. A rejected
/// tissue step calls `finish_step(false)` so the partner can restore its own snapshot.
pub trait TetrahedralContactCoupling {
    fn begin_step(&mut self) {}
    fn begin_substep(&mut self, _alpha: f32, _dt_s: f32) {}
    fn solve_iteration(&mut self, _positions: &mut [Vec3], _inverse_masses: &[f32]) {}
    fn finish_substep(&mut self) {}
    fn finish_step(&mut self, _accepted: bool) {}
}

impl TetrahedralContactCoupling for () {}

#[derive(Debug)]
struct Edge {
    vertices: [usize; 2],
    rest_length: f32,
    lambda: f32,
}

#[derive(Debug)]
struct Tetrahedron {
    vertices: [usize; 4],
    component: usize,
    rest_volume: f32,
    lambda: f32,
}

#[derive(Clone, Copy, Debug)]
struct ActiveContact {
    point: Vec3,
    normal: Vec3,
}

#[derive(Debug, Default)]
struct CageComponent {
    vertices: Vec<usize>,
    tetrahedra: Vec<usize>,
    has_contact: bool,
}

/// One live cage with deterministic constraint order and preallocated step scratch.
#[derive(Debug)]
pub struct TetrahedralTissueState {
    config: TetrahedralTissueConfig,
    edges: Vec<Edge>,
    tetrahedra: Vec<Tetrahedron>,
    constraint_order: Vec<usize>,
    components: Vec<CageComponent>,
    inv_mass: Vec<f32>,
    positions: Vec<Vec3>,
    velocities: Vec<Vec3>,
    targets: Vec<Vec3>,
    previous_positions: Vec<Vec3>,
    substep_targets: Vec<Vec3>,
    active_contacts: Vec<Option<ActiveContact>>,
    pressure_gradients: Vec<Vec3>,
    before_coupling: Vec<Vec3>,
    elastic: Option<ElasticCage>,
    initialized: bool,
    inversion_rollbacks: u64,
    displacement_rollbacks: u64,
}

impl TetrahedralTissueState {
    /// Construct an anchored cage from positively oriented tetrahedra and hard pin indices.
    pub fn new(
        rest_positions: &[Vec3],
        tetrahedra: &[[usize; 4]],
        pinned: &[usize],
        config: TetrahedralTissueConfig,
    ) -> Result<Self, String> {
        config.validate()?;
        let count = rest_positions.len();
        if !(4..=MAX_PARTICLES).contains(&count)
            || !(1..=MAX_TETRAHEDRA).contains(&tetrahedra.len())
            || rest_positions.iter().any(|position| !position.is_finite())
        {
            return Err("invalid tetrahedral tissue cage positions or element count".into());
        }
        let pin_set: BTreeSet<_> = pinned.iter().copied().collect();
        if pinned.is_empty()
            || pinned.len() >= count
            || pinned.len() != pin_set.len()
            || pinned.iter().any(|&pin| pin >= count)
        {
            return Err("tetrahedral tissue needs unique in-range pins and free particles".into());
        }
        let mut volumes = Vec::with_capacity(tetrahedra.len());
        let mut edges = BTreeMap::new();
        let mut tetrahedra_by_vertices = BTreeMap::new();
        let mut faces = BTreeMap::new();
        for (index, &vertices) in tetrahedra.iter().enumerate() {
            let mut key = vertices;
            key.sort_unstable();
            if key[3] >= count
                || key.windows(2).any(|pair| pair[0] == pair[1])
                || tetrahedra_by_vertices.insert(key, index).is_some()
            {
                return Err(format!("invalid or duplicate tissue tetrahedron {index}"));
            }
            let points = vertices.map(|vertex| rest_positions[vertex]);
            let rest_volume = signed_volume(points);
            let max_edge = EDGE_CORNERS
                .iter()
                .map(|&[a, b]| points[a].distance(points[b]))
                .fold(0.0_f32, f32::max);
            if !rest_volume.is_finite()
                || rest_volume < MIN_REST_VOLUME_M3
                || 6.0 * rest_volume < MIN_REST_QUALITY * max_edge.powi(3)
            {
                return Err(format!("degenerate or inverted tissue tetrahedron {index}"));
            }
            for corners in FACE_CORNERS {
                let face = corners.map(|corner| vertices[corner]);
                let mut key = face;
                key.sort_unstable();
                let reversed = ((face[0] > face[1]) as u8
                    + (face[0] > face[2]) as u8
                    + (face[1] > face[2]) as u8)
                    % 2
                    != 0;
                match faces.entry(key) {
                    std::collections::btree_map::Entry::Vacant(entry) => {
                        entry.insert(Some(reversed));
                    }
                    std::collections::btree_map::Entry::Occupied(mut entry)
                        if *entry.get() == Some(!reversed) =>
                    {
                        entry.insert(None);
                    }
                    _ => return Err(format!("incompatible tissue cage face {key:?}")),
                }
            }
            for [a, b] in EDGE_CORNERS {
                let mut key = [vertices[a], vertices[b]];
                key.sort_unstable();
                edges
                    .entry(key)
                    .or_insert_with(|| points[a].distance(points[b]));
            }
            volumes.push(Tetrahedron {
                vertices,
                component: 0,
                rest_volume,
                lambda: 0.0,
            });
        }
        // Barycentric bindings keep their authored indices and corners. Canonicalize
        // solver and mass accumulation separately so reordering the file cannot bias motion.
        let constraint_order: Vec<_> = tetrahedra_by_vertices.into_values().collect();
        let mut inv_mass = vec![0.0; count];
        for &index in &constraint_order {
            let tet = &volumes[index];
            let vertex_mass = tet.rest_volume * config.density_kg_m3 * 0.25;
            for vertex in tet.vertices {
                inv_mass[vertex] += vertex_mass;
            }
        }
        if inv_mass
            .iter()
            .any(|&mass| mass <= 0.0 || !mass.is_finite())
        {
            return Err("tetrahedral tissue cage has unused or invalid particles".into());
        }
        let mut adjacency = vec![Vec::new(); count];
        for &[a, b] in edges.keys() {
            adjacency[a].push(b);
            adjacency[b].push(a);
        }
        let components =
            anchored_components(&adjacency, &pin_set, &mut volumes, &constraint_order)?;
        for (index, mass) in inv_mass.iter_mut().enumerate() {
            *mass = if pin_set.contains(&index) {
                0.0
            } else {
                mass.recip()
            };
        }
        let edges = edges
            .into_iter()
            .map(|(vertices, rest_length)| Edge {
                vertices,
                rest_length,
                lambda: 0.0,
            })
            .collect();
        let elastic = config.elastic_material.map(|material| {
            ElasticCage::new(
                rest_positions,
                constraint_order
                    .iter()
                    .map(|&index| volumes[index].vertices),
                &inv_mass,
                material,
            )
        });
        Ok(Self {
            config,
            edges,
            tetrahedra: volumes,
            constraint_order,
            components,
            inv_mass,
            positions: rest_positions.to_vec(),
            velocities: vec![Vec3::ZERO; count],
            targets: rest_positions.to_vec(),
            previous_positions: rest_positions.to_vec(),
            substep_targets: rest_positions.to_vec(),
            active_contacts: vec![None; count],
            pressure_gradients: vec![Vec3::ZERO; count],
            before_coupling: Vec::new(),
            elastic,
            initialized: false,
            inversion_rollbacks: 0,
            displacement_rollbacks: 0,
        })
    }

    pub fn positions(&self) -> &[Vec3] {
        &self.positions
    }

    /// Reset to a valid skinned cage after a seek, teleport, or authored pose discontinuity.
    pub fn reset(&mut self, targets: &[Vec3]) -> Result<(), String> {
        self.validate_targets(targets)?;
        self.seed(targets);
        Ok(())
    }

    /// Rebase the live cage and its trajectory history into another solver coordinate frame.
    /// The authored rest material remains in cage space.
    pub fn change_frame(&mut self, transform: Affine3A) -> Result<(), String> {
        if transform == Affine3A::IDENTITY {
            return Ok(());
        }
        let det = transform.matrix3.determinant();
        if !det.is_finite()
            || det <= 1e-6
            || self
                .positions
                .iter()
                .chain(&self.targets)
                .any(|&p| !transform.transform_point3(p).is_finite())
            || self
                .velocities
                .iter()
                .any(|&v| !transform.transform_vector3(v).is_finite())
        {
            return Err("invalid tetrahedral tissue frame transform".into());
        }
        for (position, target) in self.positions.iter_mut().zip(&mut self.targets) {
            *position = transform.transform_point3(*position);
            *target = transform.transform_point3(*target);
        }
        for velocity in &mut self.velocities {
            *velocity = transform.transform_vector3(*velocity);
        }
        Ok(())
    }

    /// Add an external per-particle velocity increment in metres per second.
    ///
    /// This is a driver hook for offline labs and tests: it injects an external
    /// disturbance without touching the elastic rest shape, the targets, the
    /// contacts or any constitutive math. The next step's normal inertial
    /// prediction and damping consume the velocity as they would any other
    /// motion. Pinned particles ignore it (`inv_mass == 0`).
    ///
    /// `increment` must have one entry per particle.
    pub fn add_velocity_increment(&mut self, increment: &[Vec3]) {
        debug_assert_eq!(increment.len(), self.velocities.len());
        for (velocity, &delta) in self.velocities.iter_mut().zip(increment) {
            *velocity += delta;
        }
    }

    /// Advance one bounded tick. Use a fixed caller timestep for reproducible motion.
    pub fn step(&mut self, targets: &[Vec3], dt_s: f32) -> Result<TetrahedralTissueStep, String> {
        self.step_with_contact(targets, dt_s, |_, _, position, _| position)
    }

    /// Project each dynamic vertex after prediction and each constraint iteration.
    /// The callback gets the particle index, previous substep position, proposed position,
    /// and interpolation fraction in the current tick. Projected points are in cage space.
    pub fn step_with_contact(
        &mut self,
        targets: &[Vec3],
        dt_s: f32,
        project: impl FnMut(usize, Vec3, Vec3, f32) -> Vec3,
    ) -> Result<TetrahedralTissueStep, String> {
        self.step_internal::<()>(targets, dt_s, project, None)
    }

    /// Interleave material, kinematic contact and reciprocal coupling in each iteration.
    /// The partner may change dynamic points. Hard pin positions remain driven by the cage.
    /// Initialization only seeds the cage and runs no coupling hooks.
    pub fn step_with_coupling(
        &mut self,
        targets: &[Vec3],
        dt_s: f32,
        project: impl FnMut(usize, Vec3, Vec3, f32) -> Vec3,
        coupling: &mut impl TetrahedralContactCoupling,
    ) -> Result<TetrahedralTissueStep, String> {
        self.step_internal(targets, dt_s, project, Some(coupling))
    }

    fn step_internal<C: TetrahedralContactCoupling>(
        &mut self,
        targets: &[Vec3],
        dt_s: f32,
        mut project: impl FnMut(usize, Vec3, Vec3, f32) -> Vec3,
        mut coupling: Option<&mut C>,
    ) -> Result<TetrahedralTissueStep, String> {
        if !(1e-4..=1.0 / 30.0).contains(&dt_s) {
            return Err("tetrahedral tissue timestep must be within 0.1 to 33.33 ms".into());
        }
        self.validate_targets(targets)?;
        if !self.initialized {
            self.seed(targets);
            return Ok(TetrahedralTissueStep::Initialized);
        }
        if let Some(coupling) = coupling.as_deref_mut() {
            self.before_coupling
                .resize(self.positions.len(), Vec3::ZERO);
            coupling.begin_step();
        }
        let config = self.config;
        let sub_dt = dt_s / f32::from(config.substeps);
        let inv_dt2 = (sub_dt * sub_dt).recip();
        let damping = (-config.damping_per_second * sub_dt).exp();
        for substep in 1..=config.substeps {
            let fraction = f32::from(substep) / f32::from(config.substeps);
            if let Some(elastic) = &mut self.elastic {
                elastic.begin_substep(sub_dt);
            }
            if let Some(coupling) = coupling.as_deref_mut() {
                coupling.begin_substep(fraction, sub_dt);
            }
            self.active_contacts.fill(None);
            for (index, &target) in targets.iter().enumerate() {
                let sub_target = if substep == config.substeps {
                    target
                } else {
                    self.targets[index].lerp(target, fraction)
                };
                self.substep_targets[index] = sub_target;
                self.previous_positions[index] = self.positions[index];
                if self.inv_mass[index] == 0.0 {
                    self.positions[index] = sub_target;
                    if let Some(elastic) = &mut self.elastic {
                        elastic.prediction[index] = sub_target;
                    }
                } else {
                    let target_velocity = (target - self.targets[index]) / dt_s;
                    let velocity =
                        target_velocity + (self.velocities[index] - target_velocity) * damping;
                    let predicted = self.positions[index] + velocity * sub_dt;
                    if let Some(elastic) = &mut self.elastic {
                        elastic.prediction[index] = predicted;
                    }
                    let projected =
                        project(index, self.previous_positions[index], predicted, fraction);
                    record_contact(&mut self.active_contacts[index], predicted, projected);
                    self.positions[index] = projected;
                }
            }
            for edge in &mut self.edges {
                edge.lambda = 0.0;
            }
            for tet in &mut self.tetrahedra {
                tet.lambda = 0.0;
            }
            for _ in 0..config.iterations {
                if let Some(elastic) = &mut self.elastic {
                    elastic.iterate(
                        &mut self.positions,
                        &self.substep_targets,
                        &mut self.active_contacts,
                        config.max_displacement_m,
                        |index, point| {
                            project(index, self.previous_positions[index], point, fraction)
                        },
                    );
                } else {
                    for edge in &mut self.edges {
                        solve_edge(
                            edge,
                            &mut self.positions,
                            &self.inv_mass,
                            config.edge_compliance * inv_dt2,
                        );
                    }
                    for component in &mut self.components {
                        component.has_contact = component
                            .vertices
                            .iter()
                            .any(|&i| self.active_contacts[i].is_some());
                    }
                    for &index in &self.constraint_order {
                        let tet = &mut self.tetrahedra[index];
                        let compliance = if self.components[tet.component].has_contact {
                            config
                                .volume_compliance
                                .max(config.contact_local_volume_compliance)
                        } else {
                            config.volume_compliance
                        };
                        solve_volume(
                            tet,
                            &mut self.positions,
                            &self.inv_mass,
                            compliance * inv_dt2,
                            &self.active_contacts,
                        );
                    }
                    for component in &self.components {
                        if component.has_contact {
                            solve_contact_pressure(
                                component,
                                &self.tetrahedra,
                                &mut self.positions,
                                &self.inv_mass,
                                &self.active_contacts,
                                &mut self.pressure_gradients,
                            );
                        }
                    }
                    for (index, position) in self.positions.iter_mut().enumerate() {
                        if self.inv_mass[index] > 0.0 {
                            let target = self.substep_targets[index];
                            let bounded = target
                                + (*position - target).clamp_length_max(config.max_displacement_m);
                            let projected =
                                project(index, self.previous_positions[index], bounded, fraction);
                            record_contact(&mut self.active_contacts[index], bounded, projected);
                            *position = projected;
                        }
                    }
                }
                if let Some(coupling) = coupling.as_deref_mut() {
                    self.before_coupling.copy_from_slice(&self.positions);
                    coupling.solve_iteration(&mut self.positions, &self.inv_mass);
                    for (index, position) in self.positions.iter_mut().enumerate() {
                        if self.inv_mass[index] == 0.0 {
                            *position = self.substep_targets[index];
                        } else if *position != self.before_coupling[index] {
                            record_contact(
                                &mut self.active_contacts[index],
                                self.before_coupling[index],
                                *position,
                            );
                            let projected =
                                project(index, self.previous_positions[index], *position, fraction);
                            record_contact(&mut self.active_contacts[index], *position, projected);
                            *position = projected;
                        }
                    }
                }
            }
            if !self.cage_has_positive_volume(&self.positions) {
                self.inversion_rollbacks = self.inversion_rollbacks.saturating_add(1);
                self.seed(targets);
                if let Some(coupling) = coupling {
                    coupling.finish_step(false);
                }
                return Ok(TetrahedralTissueStep::InversionRollback);
            }
            for (index, velocity) in self.velocities.iter_mut().enumerate() {
                *velocity = (self.positions[index] - self.previous_positions[index]) / sub_dt;
            }
            if let Some(coupling) = coupling.as_deref_mut() {
                coupling.finish_substep();
            }
            // Maxwell history advances after the substep has found its final
            // positions, so the elastic solve of the next substep sees the
            // relaxed overstress. No-op when viscoelasticity is disabled.
            if let Some(elastic) = &mut self.elastic {
                elastic.relax(sub_dt, &self.positions);
            }
        }
        if self
            .positions
            .iter()
            .zip(targets)
            .any(|(&p, &target)| p.distance(target) > config.max_displacement_m + 1e-6)
        {
            self.displacement_rollbacks = self.displacement_rollbacks.saturating_add(1);
            self.seed(targets);
            if let Some(coupling) = coupling {
                coupling.finish_step(false);
            }
            return Ok(TetrahedralTissueStep::DisplacementRollback);
        }
        self.targets.copy_from_slice(targets);
        if let Some(coupling) = coupling {
            coupling.finish_step(true);
        }
        Ok(TetrahedralTissueStep::Advanced)
    }

    /// Interpolate solved minus skinned displacement in the source cage frame.
    pub fn surface_residual(&self, binding: TetrahedralSurfaceBinding) -> Option<Vec3> {
        binding.validate(self.tetrahedra.len()).ok()?;
        let tet = &self.tetrahedra[binding.tetrahedron];
        let sum = binding.weights.iter().sum::<f32>();
        Some(tet.vertices.into_iter().zip(binding.weights).fold(
            Vec3::ZERO,
            |offset, (vertex, weight)| {
                offset + (self.positions[vertex] - self.targets[vertex]) * (weight / sum)
            },
        ))
    }

    pub fn metrics(&self) -> TetrahedralTissueMetrics {
        let mut metrics = TetrahedralTissueMetrics {
            max_relative_volume_error: 0.0,
            min_volume_ratio: f32::INFINITY,
            max_displacement_m: 0.0,
            inversion_rollbacks: self.inversion_rollbacks,
            displacement_rollbacks: self.displacement_rollbacks,
        };
        for tet in &self.tetrahedra {
            let ratio =
                signed_volume(tet.vertices.map(|index| self.positions[index])) / tet.rest_volume;
            metrics.max_relative_volume_error =
                metrics.max_relative_volume_error.max((ratio - 1.0).abs());
            metrics.min_volume_ratio = metrics.min_volume_ratio.min(ratio);
        }
        for (&position, &target) in self.positions.iter().zip(&self.targets) {
            metrics.max_displacement_m = metrics.max_displacement_m.max(position.distance(target));
        }
        metrics
    }

    fn validate_targets(&self, targets: &[Vec3]) -> Result<(), String> {
        if targets.len() != self.positions.len() || !self.cage_has_positive_volume(targets) {
            return Err(
                "skinned tetrahedral tissue cage is incomplete, collapsed, or inverted".into(),
            );
        }
        Ok(())
    }

    fn cage_has_positive_volume(&self, positions: &[Vec3]) -> bool {
        self.tetrahedra.iter().all(|tet| {
            let volume = signed_volume(tet.vertices.map(|index| positions[index]));
            volume.is_finite() && volume > tet.rest_volume * MIN_VOLUME_RATIO
        })
    }

    fn seed(&mut self, targets: &[Vec3]) {
        self.positions.copy_from_slice(targets);
        self.targets.copy_from_slice(targets);
        self.velocities.fill(Vec3::ZERO);
        if let Some(elastic) = &mut self.elastic {
            elastic.reset_history();
        }
        self.initialized = true;
    }
}

fn signed_volume([a, b, c, d]: [Vec3; 4]) -> f32 {
    (b - a).dot((c - a).cross(d - a)) / 6.0
}

fn anchored_components(
    adjacency: &[Vec<usize>],
    pins: &BTreeSet<usize>,
    tetrahedra: &mut [Tetrahedron],
    constraint_order: &[usize],
) -> Result<Vec<CageComponent>, String> {
    let mut membership = vec![None; adjacency.len()];
    let mut components = Vec::new();
    let mut pending = Vec::new();
    for &pin in pins {
        if membership[pin].is_some() {
            continue;
        }
        pending.push(pin);
        let mut component = CageComponent::default();
        let index = components.len();
        while let Some(vertex) = pending.pop() {
            if membership[vertex].is_none() {
                membership[vertex] = Some(index);
                component.vertices.push(vertex);
                pending.extend(adjacency[vertex].iter().copied());
            }
        }
        component.vertices.sort_unstable();
        components.push(component);
    }
    if membership.iter().any(Option::is_none) {
        return Err("tetrahedral tissue contains an unanchored cage component".into());
    }
    for &index in constraint_order {
        let tet = &mut tetrahedra[index];
        let component = membership[tet.vertices[0]].expect("all vertices are anchored");
        tet.component = component;
        components[component].tetrahedra.push(index);
    }
    Ok(components)
}

fn record_contact(active: &mut Option<ActiveContact>, proposed: Vec3, projected: Vec3) {
    if projected != proposed
        && let Some(normal) = (projected - proposed).try_normalize()
    {
        *active = Some(ActiveContact {
            point: projected,
            normal,
        });
    }
}

fn contact_tangent(
    gradient: Vec3,
    force: f32,
    position: Vec3,
    active: Option<ActiveContact>,
) -> Vec3 {
    // Allow corrections that leave contact. Redirect a blocked volume correction along
    // the contact tangent so the cage can bulge without moving through the collider.
    if let Some(contact) = active {
        let along = gradient.dot(contact.normal);
        if along * force < 0.0
            && contact.normal.dot(position - contact.point) <= CONTACT_TANGENT_SLOP_M
        {
            return gradient - contact.normal * along;
        }
    }
    gradient
}

fn volume_gradients([a, b, c, d]: [Vec3; 4]) -> (f32, [Vec3; 4]) {
    let x = b - a;
    let y = c - a;
    let z = d - a;
    let db = y.cross(z) / 6.0;
    let dc = z.cross(x) / 6.0;
    let dd = x.cross(y) / 6.0;
    (x.dot(db), [-(db + dc + dd), db, dc, dd])
}

fn solve_contact_pressure(
    component: &CageComponent,
    tetrahedra: &[Tetrahedron],
    positions: &mut [Vec3],
    inv_mass: &[f32],
    contacts: &[Option<ActiveContact>],
    gradients: &mut [Vec3],
) {
    // Summing the volume gradients cancels internal faces. Pressure can redistribute
    // material around a contact without demanding that every coarse element stay rigid.
    for &index in &component.vertices {
        gradients[index] = Vec3::ZERO;
    }
    let mut force = 0.0;
    for &index in &component.tetrahedra {
        let tet = &tetrahedra[index];
        let (volume, grads) = volume_gradients(tet.vertices.map(|vertex| positions[vertex]));
        force += tet.rest_volume - volume;
        for (vertex, gradient) in tet.vertices.into_iter().zip(grads) {
            gradients[vertex] += gradient;
        }
    }
    let mut weight = 0.0;
    for &index in &component.vertices {
        let gradient = contact_tangent(gradients[index], force, positions[index], contacts[index]);
        gradients[index] = gradient;
        weight += inv_mass[index] * gradient.length_squared();
    }
    if weight > 1e-16 {
        let change = force / weight;
        for &index in &component.vertices {
            positions[index] += gradients[index] * (change * inv_mass[index]);
        }
    }
}

fn solve_edge(edge: &mut Edge, positions: &mut [Vec3], inv_mass: &[f32], compliance: f32) {
    let [a, b] = edge.vertices;
    let weight = inv_mass[a] + inv_mass[b];
    let delta = positions[a] - positions[b];
    let length = delta.length();
    if weight == 0.0 || length <= 1e-8 {
        return;
    }
    let change = (edge.rest_length - length - compliance * edge.lambda) / (weight + compliance);
    edge.lambda += change;
    let correction = delta * (change / length);
    positions[a] += correction * inv_mass[a];
    positions[b] -= correction * inv_mass[b];
}

fn solve_volume(
    tet: &mut Tetrahedron,
    positions: &mut [Vec3],
    inv_mass: &[f32],
    compliance: f32,
    contacts: &[Option<ActiveContact>],
) {
    let (volume, mut grads) = volume_gradients(tet.vertices.map(|index| positions[index]));
    let force = tet.rest_volume - volume - compliance * tet.lambda;
    for (index, grad) in tet.vertices.into_iter().zip(&mut grads) {
        *grad = contact_tangent(*grad, force, positions[index], contacts[index]);
    }
    let weight: f32 = tet
        .vertices
        .iter()
        .zip(grads)
        .map(|(&i, grad)| inv_mass[i] * grad.length_squared())
        .sum();
    if weight <= 1e-16 {
        return;
    }
    let change = force / (weight + compliance);
    tet.lambda += change;
    for (i, grad) in tet.vertices.into_iter().zip(grads) {
        positions[i] += grad * (change * inv_mass[i]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TETS: [[usize; 4]; 6] = [
        [0, 1, 3, 7],
        [0, 3, 2, 7],
        [0, 2, 6, 7],
        [0, 6, 4, 7],
        [0, 4, 5, 7],
        [0, 5, 1, 7],
    ];
    const PINS: [usize; 4] = [0, 1, 2, 3];
    const DT: f32 = 1.0 / 120.0;

    fn cube() -> [Vec3; 8] {
        std::array::from_fn(|i| {
            Vec3::new((i & 1) as f32, ((i >> 1) & 1) as f32, (i >> 2) as f32) * 0.05
        })
    }

    fn state() -> TetrahedralTissueState {
        TetrahedralTissueState::new(&cube(), &TETS, &PINS, TetrahedralTissueConfig::default())
            .unwrap()
    }

    #[test]
    fn invalid_topology_and_bindings_fail_before_simulation() {
        let config = TetrahedralTissueConfig::default();
        let rest = cube();
        assert!(TetrahedralTissueState::new(&rest, &[[0, 3, 1, 7]], &PINS, config).is_err());
        assert!(TetrahedralTissueState::new(&rest, &[[0, 1, 2, 3]], &PINS, config).is_err());
        assert!(TetrahedralTissueState::new(&rest, &TETS, &[0, 0], config).is_err());
        assert!(
            TetrahedralTissueState::new(&rest, &TETS, &[0, 1, 2, 3, 4, 5, 6, 7], config).is_err()
        );
        let mut disconnected = rest.to_vec();
        disconnected.extend(rest.map(|p| p + Vec3::X));
        let mut tets = TETS.to_vec();
        tets.extend(TETS.map(|tet| tet.map(|index| index + 8)));
        assert!(
            TetrahedralTissueState::new(&disconnected, &tets, &PINS, config)
                .unwrap_err()
                .contains("unanchored")
        );
        let invalid = TetrahedralSurfaceBinding {
            tetrahedron: 0,
            weights: [0.5; 4],
        };
        assert!(state().surface_residual(invalid).is_none());
    }

    #[test]
    fn pinned_pulse_preserves_volume_and_moves_only_weighted_surface() {
        let rest = cube();
        let mut solver = state();
        let mut replay = state();
        let surface = TetrahedralSurfaceBinding {
            tetrahedron: 0,
            weights: [0.25, 0.0, 0.0, 0.75],
        };
        let pin = TetrahedralSurfaceBinding {
            tetrahedron: 0,
            weights: [1.0, 0.0, 0.0, 0.0],
        };
        let mut peak_residual = 0.0_f32;
        let mut peak_volume_error = 0.0_f32;
        for tick in 0..241 {
            let elapsed = (tick as f32 * DT).min(0.5);
            let travel = (std::f32::consts::TAU * elapsed).sin() * 0.06;
            let targets = rest.map(|p| p + Vec3::new(travel, travel * 0.3, 0.0));
            let status = solver.step(&targets, DT).unwrap();
            assert!(matches!(
                status,
                TetrahedralTissueStep::Initialized | TetrahedralTissueStep::Advanced
            ));
            assert_eq!(replay.step(&targets, DT).unwrap(), status);
            assert_eq!(solver.positions(), replay.positions());
            for i in PINS {
                assert_eq!(solver.positions()[i], targets[i]);
            }
            let metrics = solver.metrics();
            peak_volume_error = peak_volume_error.max(metrics.max_relative_volume_error);
            let offset = solver.surface_residual(surface).unwrap();
            assert!(
                offset.length() <= TetrahedralTissueConfig::default().max_displacement_m + 1e-6
            );
            assert!(offset.distance((solver.positions()[7] - targets[7]) * 0.75) < 1e-7);
            assert_eq!(solver.surface_residual(pin), Some(Vec3::ZERO));
            peak_residual = peak_residual.max(offset.length());
        }
        assert!(peak_residual > 0.001, "peak residual {peak_residual} m");
        assert!(
            peak_volume_error <= 0.03,
            "peak volume error {peak_volume_error}"
        );
        assert!(solver.surface_residual(surface).unwrap().length() < 0.0002);
    }

    #[test]
    fn frame_change_rebases_live_and_previous_points_and_failed_inputs_preserve_state() {
        let rest = cube();
        let delta = Vec3::new(0.01, 0.005, -0.002);
        let mut in_world = state();
        let mut local = state();
        in_world.reset(&rest).unwrap();
        local.reset(&rest).unwrap();
        in_world.step(&rest.map(|p| p + delta), DT).unwrap();
        local
            .change_frame(Affine3A::from_translation(-delta))
            .unwrap();
        local.step(&rest, DT).unwrap();
        for (&world, &local) in in_world.positions().iter().zip(local.positions()) {
            assert!((world - delta).distance(local) < 1e-6);
        }
        let before = local.positions().to_vec();
        let mut invalid = rest;
        invalid.swap(0, 7);
        assert!(local.step(&invalid, DT).is_err());
        assert!(local.step(&rest, 0.5).is_err());
        assert_eq!(local.positions(), before);
    }

    #[test]
    fn contact_receives_previous_positions_and_inversion_rolls_back() {
        let rest = cube();
        let mut solver = state();
        solver.reset(&rest).unwrap();
        let mut fractions = Vec::new();
        let status = solver
            .step_with_contact(&rest, DT, |i, previous, point, fraction| {
                assert!(i >= 4);
                assert_eq!(previous, rest[i]);
                fractions.push(fraction);
                Vec3::new(point.x, point.y, -0.01)
            })
            .unwrap();
        assert_eq!(status, TetrahedralTissueStep::InversionRollback);
        assert!(fractions.iter().all(|&f| f == 0.5));
        assert_eq!(solver.positions(), rest);
        assert_eq!(solver.metrics().inversion_rollbacks, 1);
        assert_eq!(
            solver.step(&rest, DT).unwrap(),
            TetrahedralTissueStep::Advanced
        );
        assert_eq!(solver.positions(), rest);
    }

    #[test]
    fn shallow_contact_advances_and_conflicting_bound_rolls_back() {
        let rest = cube();
        let mut solver = state();
        solver.reset(&rest).unwrap();
        let project_plane = |_, _, p: Vec3, _| p.with_z(p.z.max(0.0505));
        assert_eq!(
            solver.step_with_contact(&rest, DT, project_plane).unwrap(),
            TetrahedralTissueStep::Advanced
        );
        assert!(solver.positions()[4..].iter().all(|p| p.z >= 0.0505));
        assert!(solver.metrics().max_relative_volume_error < 0.03);
        let over_limit = |_, _, p: Vec3, _| p.with_z(p.z.max(0.105));
        assert_eq!(
            solver.step_with_contact(&rest, DT, over_limit).unwrap(),
            TetrahedralTissueStep::DisplacementRollback
        );
        assert_eq!(solver.positions(), rest);
        assert_eq!(solver.metrics().displacement_rollbacks, 1);
    }

    #[test]
    fn reciprocal_hook_preserves_pins_and_finishes_transaction_on_rollback() {
        #[derive(Default)]
        struct Partner {
            phases: Vec<&'static str>,
            invert: bool,
        }

        impl TetrahedralContactCoupling for Partner {
            fn begin_step(&mut self) {
                self.phases.push("begin");
            }

            fn begin_substep(&mut self, alpha: f32, dt_s: f32) {
                assert!(alpha == 0.5 || alpha == 1.0);
                assert_eq!(dt_s, DT * 0.5);
                self.phases.push("substep");
            }

            fn solve_iteration(&mut self, points: &mut [Vec3], weights: &[f32]) {
                assert_eq!(weights[0], 0.0);
                points[0].z = 1.0;
                if self.invert {
                    for point in &mut points[4..] {
                        point.z = -0.01;
                    }
                }
                self.phases.push("solve");
            }

            fn finish_substep(&mut self) {
                self.phases.push("finish substep");
            }

            fn finish_step(&mut self, accepted: bool) {
                self.phases
                    .push(if accepted { "accepted" } else { "rolled back" });
            }
        }

        let rest = cube();
        let mut solver = state();
        let mut partner = Partner::default();
        let projection = |_, _, point, _| point;
        assert_eq!(
            solver
                .step_with_coupling(&rest, DT, projection, &mut partner)
                .unwrap(),
            TetrahedralTissueStep::Initialized
        );
        assert!(partner.phases.is_empty());
        assert_eq!(
            solver
                .step_with_coupling(&rest, DT, projection, &mut partner)
                .unwrap(),
            TetrahedralTissueStep::Advanced
        );
        assert_eq!(solver.positions(), rest);
        assert_eq!(partner.phases.first(), Some(&"begin"));
        assert_eq!(
            partner
                .phases
                .iter()
                .filter(|&&phase| phase == "solve")
                .count(),
            12
        );
        assert_eq!(partner.phases.last(), Some(&"accepted"));
        partner.phases.clear();
        partner.invert = true;
        assert_eq!(
            solver
                .step_with_coupling(&rest, DT, projection, &mut partner)
                .unwrap(),
            TetrahedralTissueStep::InversionRollback
        );
        assert!(!partner.phases.contains(&"finish substep"));
        assert_eq!(partner.phases.last(), Some(&"rolled back"));
        assert_eq!(solver.positions(), rest);
    }

    #[test]
    fn reordered_tetrahedra_preserve_motion_and_barycentric_bindings() {
        let rest = cube();
        let mut original = state();
        let mut reversed_tets = TETS;
        reversed_tets.reverse();
        let mut reversed = TetrahedralTissueState::new(
            &rest,
            &reversed_tets,
            &PINS,
            TetrahedralTissueConfig::default(),
        )
        .unwrap();
        let binding = TetrahedralSurfaceBinding {
            tetrahedron: 0,
            weights: [0.25, 0.0, 0.0, 0.75],
        };
        let remapped = TetrahedralSurfaceBinding {
            tetrahedron: TETS.len() - 1,
            ..binding
        };
        let mut contacted = false;
        for tick in 0..240 {
            let phase = tick as f32 * DT * std::f32::consts::TAU;
            let targets = rest.map(|p| p + Vec3::Y * (0.025 * phase.sin()));
            let plane_z = 0.052 - 0.006 * phase.sin().powi(2);
            let mut project = |_, _, p: Vec3, _| {
                if p.z > plane_z {
                    contacted = true;
                    p.with_z(plane_z)
                } else {
                    p
                }
            };
            let status = original
                .step_with_contact(&targets, DT, &mut project)
                .unwrap();
            assert!(matches!(
                status,
                TetrahedralTissueStep::Initialized | TetrahedralTissueStep::Advanced
            ));
            assert_eq!(
                reversed
                    .step_with_contact(&targets, DT, &mut project)
                    .unwrap(),
                status
            );
            assert_eq!(original.positions(), reversed.positions());
            assert_eq!(
                original.surface_residual(binding),
                reversed.surface_residual(remapped)
            );
        }
        assert!(contacted);
    }

    fn compression_cage() -> (Vec<Vec3>, Vec<[usize; 4]>) {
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

    #[test]
    fn elastic_material_matches_independent_compression_in_rotated_frames() {
        use bevy_math::Quat;

        let (rest, tets) = compression_cage();
        let config = TetrahedralTissueConfig {
            damping_per_second: 24.0,
            max_displacement_m: 0.07,
            substeps: 1,
            iterations: 4,
            elastic_material: Some(TetrahedralElasticMaterial {
                shear_pa: 1000.0,
                bulk_pa: 100_000.0,
                volume_pressure_pa: 0.0,
                viscoelastic_relaxation_s: 0.0,
                viscoelastic_equilibrium_fraction: 0.35,
            }),
            ..TetrahedralTissueConfig::default()
        };
        // Rim landmarks from persona_tissue_fem_reference.py, μ = 1 kPa and K = 100 kPa.
        let oracle = [
            (
                0.054,
                [
                    [0.096, -0.10585991, -0.10585991],
                    [0.09163796, -0.11633345, 0.08974563],
                    [0.09163796, 0.08974563, -0.11633345],
                    [0.096, 0.11395808, 0.11395808],
                ],
            ),
            (
                0.042,
                [
                    [0.108, -0.09753009, -0.09753009],
                    [0.108, -0.09906169, 0.09337595],
                    [0.108, 0.09337595, -0.09906169],
                    [0.108, 0.10007881, 0.10007881],
                ],
            ),
        ];
        for (rotation, origin) in [
            (Quat::IDENTITY, Vec3::ZERO),
            (
                Quat::from_rotation_z(0.61) * Quat::from_rotation_y(0.53),
                Vec3::new(0.38, -0.27, 0.46),
            ),
        ] {
            for (advance, landmarks) in oracle {
                let mut solver = TetrahedralTissueState::new(&rest, &tets, &PINS, config).unwrap();
                let inverse = rotation.inverse();
                let mut errors = Vec::new();
                let mut targets = rest.clone();
                let mut previous_plane = 0.15;
                for tick in 0..=480 {
                    let ramp = |start: i32, end: i32| {
                        let u = ((tick - start) as f64 / f64::from(end - start)).clamp(0.0, 1.0);
                        (u.powi(3) * (10.0 + u * (-15.0 + 6.0 * u))) as f32
                    };
                    let plane = 0.15 - advance * (ramp(240, 300) - ramp(360, 420));
                    let anchor_y = 0.08 * (ramp(30, 96) - ramp(120, 180));
                    for (target, &point) in targets.iter_mut().zip(&rest) {
                        *target = origin + rotation * (point + Vec3::Y * anchor_y);
                    }
                    let status = solver
                        .step_with_contact(&targets, DT, |_, _, point, alpha| {
                            let local = inverse * (point - origin);
                            let limit = previous_plane + (plane - previous_plane) * alpha;
                            if local.x > limit {
                                origin + rotation * local.with_x(limit - 1e-6)
                            } else {
                                point
                            }
                        })
                        .unwrap();
                    assert!(matches!(
                        status,
                        TetrahedralTissueStep::Initialized | TetrahedralTissueStep::Advanced
                    ));
                    previous_plane = plane;
                    for &index in &PINS {
                        assert_eq!(solver.positions()[index], targets[index]);
                    }
                    for (i, goal) in landmarks.into_iter().enumerate() {
                        let local = inverse * (solver.positions()[4 + i] - origin);
                        assert!(local.x <= plane + 2e-6);
                        if (300..=360).contains(&tick) {
                            errors.push(
                                (local - Vec3::Y * anchor_y).distance(Vec3::from_array(goal)),
                            );
                        }
                    }
                }
                errors.sort_by(f32::total_cmp);
                let p95 = errors[(errors.len() * 95).div_ceil(100) - 1];
                assert!(p95 < 0.002, "compression landmark p95 {p95:.6} m");
            }
        }
    }

    #[test]
    fn moving_contact_bulges_and_preserves_component_volume() {
        let (rest, tetrahedra) = compression_cage();
        let mut points = rest.clone();
        points.extend(rest.iter().map(|&point| point + Vec3::Z));
        let mut all_tets = tetrahedra.clone();
        all_tets.extend(tetrahedra.iter().map(|tet| tet.map(|i| i + 9)));
        let config = TetrahedralTissueConfig {
            edge_compliance: 0.002,
            volume_compliance: 1e-15,
            max_displacement_m: 0.07,
            substeps: 1,
            iterations: 4,
            ..TetrahedralTissueConfig::default()
        };
        let pins = [0, 1, 2, 3, 9, 10, 11, 12];
        let mut solver = TetrahedralTissueState::new(&points, &all_tets, &pins, config).unwrap();
        let component_volume = |positions: &[Vec3]| {
            tetrahedra
                .iter()
                .map(|tet| signed_volume(tet.map(|i| positions[i])))
                .sum::<f32>()
        };
        let rest_volume = component_volume(&rest);
        let mut peak_bulge = 0.0_f32;
        let mut drift = Vec::with_capacity(481);
        for tick in 0..=480 {
            let ramp = |start: i32, end: i32| {
                let u = ((tick - start) as f32 / (end - start) as f32).clamp(0.0, 1.0);
                u.powi(3) * (10.0 + u * (-15.0 + 6.0 * u))
            };
            let plane_x = 0.15 - 0.054 * (ramp(240, 300) - ramp(360, 420));
            let anchor_y = 0.08 * (ramp(30, 96) - ramp(120, 180));
            let mut targets = points.clone();
            for point in &mut targets[..9] {
                point.y += anchor_y;
            }
            let status = solver
                .step_with_contact(&targets, DT, |i, _, p, _| {
                    if (4..9).contains(&i) && p.x >= plane_x {
                        p.with_x(plane_x - 1e-6)
                    } else {
                        p
                    }
                })
                .unwrap();
            assert!(matches!(
                status,
                TetrahedralTissueStep::Initialized | TetrahedralTissueStep::Advanced
            ));
            let solved = solver.positions();
            assert!(
                solved
                    .iter()
                    .zip(&targets)
                    .skip(9)
                    .all(|(p, target)| p.distance(*target) < 1e-6)
            );
            assert!(solved[..9].iter().all(|p| p.x <= plane_x + 0.002));
            assert!(pins.iter().all(|&i| solved[i] == targets[i]));
            drift.push((component_volume(solved) / rest_volume - 1.0).abs());
            let top = &solved[4..8];
            let left = top.iter().map(|p| p.z).fold(f32::INFINITY, f32::min);
            let right = top.iter().map(|p| p.z).fold(f32::NEG_INFINITY, f32::max);
            peak_bulge = peak_bulge.max((right - left) * 0.5 - 0.09);
        }
        drift.sort_by(f32::total_cmp);
        assert!(drift[456] < 0.03, "p95 volume drift {}", drift[456]);
        // The volume-preserving square frustum gives a 20.9 mm rim bulge at 20% compression.
        let reference_bulge = ((12.0_f32 / 0.8 - 3.0).sqrt() - 3.0) * 0.045;
        assert!(
            (peak_bulge - reference_bulge).abs() < 0.006,
            "peak bulge {peak_bulge} m"
        );
    }
}
