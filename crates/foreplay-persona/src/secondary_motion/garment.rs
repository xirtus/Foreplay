// SPDX-License-Identifier: MPL-2.0
//! Reciprocal tissue contact for a bounded patch cut from a skinned garment.

use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;

use bevy_math::{Affine3A, Vec3};
use serde::{Deserialize, Serialize};

pub const MAX_GARMENT_PARTICLES: usize = 512;
pub const MAX_GARMENT_TRIANGLES: usize = 1_024;
pub const MAX_GARMENT_PROBES: usize = 128;
const MAX_GARMENT_LAYERS: usize = 4;

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct GarmentContactConfig {
    pub clearance_m: f32,
    pub capture_distance_m: f32,
    pub edge_capture_m: f32,
    pub contact_compliance_m_per_n: f32,
    pub stretch_compliance_m_per_n: f32,
    pub surface_density_kg_m2: f32,
    pub follow_rate_per_second: f32,
    pub damping_per_second: f32,
    pub max_displacement_m: f32,
}

impl Default for GarmentContactConfig {
    fn default() -> Self {
        Self {
            clearance_m: 0.002,
            capture_distance_m: 0.025,
            edge_capture_m: 0.000_2,
            contact_compliance_m_per_n: 2e-7,
            stretch_compliance_m_per_n: 0.001,
            surface_density_kg_m2: 0.35,
            follow_rate_per_second: 24.0,
            damping_per_second: 18.0,
            max_displacement_m: 0.030,
        }
    }
}

impl GarmentContactConfig {
    pub fn validate(self) -> Result<(), String> {
        if !(0.0..=0.05).contains(&self.clearance_m)
            || !(self.clearance_m + 0.000_1..=0.20).contains(&self.capture_distance_m)
            || !(0.0..=0.003).contains(&self.edge_capture_m)
            || !(0.0..=0.1).contains(&self.contact_compliance_m_per_n)
            || !(0.0..=1.0).contains(&self.stretch_compliance_m_per_n)
            || !(0.01..=10.0).contains(&self.surface_density_kg_m2)
            || !(0.0..=80.0).contains(&self.follow_rate_per_second)
            || !(0.0..=100.0).contains(&self.damping_per_second)
            || !(0.000_1..=0.25).contains(&self.max_displacement_m)
        {
            return Err("invalid garment contact material or distance limits".into());
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct GarmentLayerContactConfig {
    pub clearance_m: f32,
    pub capture_distance_m: f32,
    pub edge_capture_m: f32,
    pub compliance_m_per_n: f32,
}

impl Default for GarmentLayerContactConfig {
    fn default() -> Self {
        Self {
            clearance_m: 0.002,
            capture_distance_m: 0.025,
            edge_capture_m: 0.0005,
            compliance_m_per_n: 2e-7,
        }
    }
}

impl GarmentLayerContactConfig {
    pub fn validate(self) -> Result<(), String> {
        if !(0.0..=0.05).contains(&self.clearance_m)
            || !(self.clearance_m + 0.000_1..=0.20).contains(&self.capture_distance_m)
            || !(0.0..=0.003).contains(&self.edge_capture_m)
            || !(0.0..=0.1).contains(&self.compliance_m_per_n)
        {
            return Err("invalid interlayer garment contact material or distance limits".into());
        }
        Ok(())
    }
}

pub(super) fn validate_layer_layout(
    count: usize,
    triangles: &[[usize; 3]],
    pinned: &[usize],
    starts: &[usize],
) -> Result<Vec<Range<usize>>, String> {
    if starts.len() >= MAX_GARMENT_LAYERS {
        return Err("garment stack exceeds its layer count limit".into());
    }
    let boundaries: Vec<_> = std::iter::once(0)
        .chain(starts.iter().copied())
        .chain(std::iter::once(count))
        .collect();
    let layers: Vec<_> = boundaries.windows(2).map(|pair| pair[0]..pair[1]).collect();
    if starts.is_empty() {
        return Ok(layers);
    }
    if layers.iter().any(|layer| {
        layer.len() < 3
            || layer.end > count
            || !pinned.iter().any(|vertex| layer.contains(vertex))
            || (layer.clone().all(|vertex| pinned.contains(&vertex)))
    }) {
        return Err("layer boundaries must partition cloth into pinned and mobile shells".into());
    }
    if triangles.iter().any(|triangle| {
        !layers
            .iter()
            .any(|layer| triangle.iter().all(|index| layer.contains(index)))
    }) {
        return Err("an authored garment triangle crosses layered shell boundaries".into());
    }
    Ok(layers)
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GarmentCageProbe {
    pub particles: [usize; 4],
    pub weights: [f32; 4],
}

impl GarmentCageProbe {
    pub fn validate(self, cage_particle_count: usize) -> Result<(), String> {
        let mut indices = self.particles;
        indices.sort_unstable();
        if indices[3] >= cage_particle_count
            || indices.windows(2).any(|pair| pair[0] == pair[1])
            || self
                .weights
                .iter()
                .any(|weight| !(0.0..=1.0).contains(weight))
            || (self.weights.iter().sum::<f32>() - 1.0).abs() > 1e-5
        {
            return Err("invalid garment cage probe indices or barycentric weights".into());
        }
        Ok(())
    }

    fn point(self, cage: &[Vec3]) -> Vec3 {
        weighted(self.particles.map(|index| cage[index]), self.weights)
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize)]
pub struct GarmentContactMetrics {
    /// Physical gap sampled between the authored cage probes and posed garment faces.
    pub minimum_gap_m: Option<f32>,
    pub active_contacts: usize,
    pub normal_impulse_n_s: f32,
    pub max_garment_displacement_m: f32,
    pub max_pin_error_m: f32,
    /// Minimum separation between adjacent garment layers at sampled contacts.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub minimum_layer_gap_m: Option<f32>,
    pub active_layer_contacts: usize,
    pub normal_layer_impulse_n_s: f32,
}

#[derive(Clone, Debug)]
struct Edge {
    vertices: [usize; 2],
    rest_length_m: f32,
    lambda: f32,
}

#[derive(Clone, Copy, Debug)]
struct TriangleHit {
    vertices: [usize; 3],
    weights: [f32; 3],
    outward: Vec3,
    gap_m: f32,
    distance_squared: f32,
}

#[derive(Clone, Copy, Debug)]
struct ContactFace {
    vertices: [usize; 3],
    triangle: [Vec3; 3],
    outward: Vec3,
    bounds_min: Vec3,
    bounds_max: Vec3,
}

#[derive(Clone, Copy, Debug)]
struct Pair {
    probe: GarmentCageProbe,
    skin_offset_m: Vec3,
    hit: TriangleHit,
    lambda: f32,
}

#[derive(Clone, Copy, Debug)]
struct LayerPair {
    sample: usize,
    face: TriangleHit,
    /// Positive when the sample is on the inner shell, negative in the reverse query.
    sign: f32,
    lambda: f32,
}

#[derive(Clone, Debug)]
struct Snapshot {
    positions: Vec<Vec3>,
    velocities: Vec<Vec3>,
    targets: Vec<Vec3>,
    probe_offsets_m: Vec<Vec3>,
    metrics: GarmentContactMetrics,
}

/// One material and one position per authored particle. A render host may copy
/// the resulting displacement to duplicate render vertices at material seams.
#[derive(Clone, Debug)]
pub struct GarmentContactState {
    config: GarmentContactConfig,
    triangles: Vec<[usize; 3]>,
    probes: Vec<GarmentCageProbe>,
    probe_offsets_m: Vec<Vec3>,
    edges: Vec<Edge>,
    inv_mass: Vec<f32>,
    positions: Vec<Vec3>,
    previous_positions: Vec<Vec3>,
    velocities: Vec<Vec3>,
    targets: Vec<Vec3>,
    snapshot: Snapshot,
    pairs: Vec<Pair>,
    layers: Vec<Range<usize>>,
    layer_config: GarmentLayerContactConfig,
    layer_pairs: Vec<LayerPair>,
    layer_faces: Vec<Vec<ContactFace>>,
    dt_s: f32,
    needs_pairs: bool,
    metrics: GarmentContactMetrics,
}

impl GarmentContactState {
    pub fn new(
        rest: &[Vec3],
        triangles: &[[usize; 3]],
        pinned: &[usize],
        probes: &[GarmentCageProbe],
        config: GarmentContactConfig,
    ) -> Result<Self, String> {
        Self::new_with_layers(
            rest,
            triangles,
            pinned,
            probes,
            config,
            &[],
            Default::default(),
        )
    }

    /// Build an ordered stack. Every shell owns a disjoint range of authored vertices.
    pub fn new_with_layers(
        rest: &[Vec3],
        triangles: &[[usize; 3]],
        pinned: &[usize],
        probes: &[GarmentCageProbe],
        config: GarmentContactConfig,
        layer_starts: &[usize],
        layer_config: GarmentLayerContactConfig,
    ) -> Result<Self, String> {
        config.validate()?;
        layer_config.validate()?;
        let count = rest.len();
        let layer_count = layer_starts.len().saturating_add(1).min(MAX_GARMENT_LAYERS);
        if !(3..=MAX_GARMENT_PARTICLES * layer_count).contains(&count)
            || !(1..=MAX_GARMENT_TRIANGLES * layer_count).contains(&triangles.len())
            || !(1..=MAX_GARMENT_PROBES).contains(&probes.len())
            || rest.iter().any(|point| !point.is_finite())
        {
            return Err("garment contact mesh or probe count exceeds limits".into());
        }
        let pins: BTreeSet<_> = pinned.iter().copied().collect();
        if pins.is_empty()
            || pins.len() >= count
            || pins.len() != pinned.len()
            || pins.iter().any(|&pin| pin >= count)
        {
            return Err("garment patch needs unique pins and free particles".into());
        }
        let layers = validate_layer_layout(count, triangles, pinned, layer_starts)?;
        for &probe in probes {
            probe.validate(usize::MAX)?;
        }

        let mut faces = BTreeSet::new();
        let mut edge_directions = BTreeMap::new();
        let mut mass = vec![0.0; count];
        let mut neighbors = vec![Vec::new(); count];
        for &triangle in triangles {
            let mut sorted = triangle;
            sorted.sort_unstable();
            if sorted[2] >= count
                || sorted[0] == sorted[1]
                || sorted[1] == sorted[2]
                || !faces.insert(sorted)
            {
                return Err("invalid or duplicated garment contact triangle".into());
            }
            let [a, b, c] = triangle.map(|vertex| rest[vertex]);
            let area_m2 = (b - a).cross(c - a).length() * 0.5;
            if !area_m2.is_finite() || area_m2 < 1e-9 {
                return Err("garment contact triangle is degenerate".into());
            }
            for vertex in triangle {
                mass[vertex] += area_m2 * config.surface_density_kg_m2 / 3.0;
            }
            for (from, to) in triangle
                .into_iter()
                .zip([triangle[1], triangle[2], triangle[0]])
            {
                let same_direction = from < to;
                let edge = [from.min(to), from.max(to)];
                match edge_directions.entry(edge) {
                    std::collections::btree_map::Entry::Vacant(entry) => {
                        entry.insert(Some(same_direction));
                        neighbors[from].push(to);
                        neighbors[to].push(from);
                    }
                    std::collections::btree_map::Entry::Occupied(mut entry)
                        if *entry.get() == Some(!same_direction) =>
                    {
                        entry.insert(None);
                    }
                    _ => {
                        return Err(
                            "non-manifold or inconsistently wound garment contact patch".into()
                        );
                    }
                }
            }
        }
        let mut pending = pinned.to_vec();
        let mut reachable = BTreeSet::new();
        while let Some(index) = pending.pop() {
            if reachable.insert(index) {
                pending.extend(neighbors[index].iter().copied());
            }
        }
        if reachable.len() != count || mass.iter().any(|&value| value <= 0.0 || !value.is_finite())
        {
            return Err("garment patch has unused or unattached particles".into());
        }
        let inv_mass = mass
            .into_iter()
            .enumerate()
            .map(|(i, mass)| if pins.contains(&i) { 0.0 } else { mass.recip() })
            .collect();
        let zero = vec![Vec3::ZERO; count];
        Ok(Self {
            config,
            triangles: triangles.to_vec(),
            probes: probes.to_vec(),
            probe_offsets_m: vec![Vec3::ZERO; probes.len()],
            edges: edge_directions
                .into_keys()
                .map(|vertices @ [a, b]| Edge {
                    vertices,
                    rest_length_m: rest[a].distance(rest[b]),
                    lambda: 0.0,
                })
                .collect(),
            inv_mass,
            positions: rest.to_vec(),
            previous_positions: rest.to_vec(),
            velocities: zero.clone(),
            targets: rest.to_vec(),
            snapshot: Snapshot {
                positions: rest.to_vec(),
                velocities: zero,
                targets: rest.to_vec(),
                probe_offsets_m: vec![Vec3::ZERO; probes.len()],
                metrics: GarmentContactMetrics::default(),
            },
            pairs: Vec::with_capacity(probes.len()),
            layer_config,
            layer_pairs: Vec::new(),
            layer_faces: layers.iter().map(|_| Vec::new()).collect(),
            layers,
            dt_s: 0.0,
            needs_pairs: true,
            metrics: GarmentContactMetrics::default(),
        })
    }

    pub fn positions(&self) -> &[Vec3] {
        &self.positions
    }

    pub fn metrics(&self) -> GarmentContactMetrics {
        self.metrics
    }

    /// Offset each cage sample to the actual animated skin surface, in solver metres.
    /// Supply updated offsets before discovering a new substep's material pairs.
    pub fn set_probe_offsets(&mut self, offsets_m: &[Vec3]) -> Result<(), String> {
        if offsets_m.len() != self.probes.len()
            || offsets_m.iter().any(|offset| !offset.is_finite())
            || (self.dt_s != 0.0 && !self.needs_pairs)
        {
            return Err("invalid or late garment probe offsets".into());
        }
        self.probe_offsets_m.copy_from_slice(offsets_m);
        Ok(())
    }

    pub fn reset(&mut self, skinned_targets: &[Vec3]) -> Result<(), String> {
        self.validate_targets(skinned_targets)?;
        self.positions.copy_from_slice(skinned_targets);
        self.previous_positions.copy_from_slice(skinned_targets);
        self.targets.copy_from_slice(skinned_targets);
        self.velocities.fill(Vec3::ZERO);
        self.metrics = GarmentContactMetrics::default();
        self.pairs.clear();
        self.layer_pairs.clear();
        self.dt_s = 0.0;
        Ok(())
    }

    pub fn change_frame(&mut self, transform: Affine3A) -> Result<(), String> {
        let determinant = transform.matrix3.determinant();
        if self.dt_s != 0.0
            || !determinant.is_finite()
            || determinant <= 1e-6
            || self
                .positions
                .iter()
                .chain(&self.targets)
                .any(|&point| !transform.transform_point3(point).is_finite())
            || self
                .velocities
                .iter()
                .chain(&self.probe_offsets_m)
                .any(|&velocity| !transform.transform_vector3(velocity).is_finite())
        {
            return Err("invalid garment contact frame transform".into());
        }
        for (position, target) in self.positions.iter_mut().zip(&mut self.targets) {
            *position = transform.transform_point3(*position);
            *target = transform.transform_point3(*target);
        }
        for velocity in &mut self.velocities {
            *velocity = transform.transform_vector3(*velocity);
        }
        for offset in &mut self.probe_offsets_m {
            *offset = transform.transform_vector3(*offset);
        }
        Ok(())
    }

    /// A coupled step has one transaction, even if the cage uses several substeps.
    pub fn begin_step(&mut self) {
        self.snapshot.positions.copy_from_slice(&self.positions);
        self.snapshot.velocities.copy_from_slice(&self.velocities);
        self.snapshot.targets.copy_from_slice(&self.targets);
        self.snapshot
            .probe_offsets_m
            .copy_from_slice(&self.probe_offsets_m);
        self.snapshot.metrics = self.metrics;
    }

    pub fn finish_step(&mut self, accepted: bool) {
        if !accepted {
            self.positions.copy_from_slice(&self.snapshot.positions);
            self.velocities.copy_from_slice(&self.snapshot.velocities);
            self.targets.copy_from_slice(&self.snapshot.targets);
            self.probe_offsets_m
                .copy_from_slice(&self.snapshot.probe_offsets_m);
            self.metrics = self.snapshot.metrics;
        }
        self.pairs.clear();
        self.layer_pairs.clear();
        self.dt_s = 0.0;
    }

    pub fn begin_substep(&mut self, skinned_targets: &[Vec3], dt_s: f32) -> Result<(), String> {
        self.validate_targets(skinned_targets)?;
        if self.dt_s != 0.0 || !(1e-5..=1.0 / 30.0).contains(&dt_s) {
            return Err("invalid or nested garment contact substep".into());
        }
        self.previous_positions.copy_from_slice(&self.positions);
        let velocity_damping = (-self.config.damping_per_second * dt_s).exp();
        let target_stiffness = self.config.follow_rate_per_second.powi(2);
        for (i, &target) in skinned_targets.iter().enumerate() {
            if self.inv_mass[i] == 0.0 {
                self.positions[i] = target;
            } else {
                let target_velocity = (target - self.targets[i]) / dt_s;
                let velocity =
                    target_velocity + (self.velocities[i] - target_velocity) * velocity_damping;
                let follow = (target - self.positions[i]) * target_stiffness;
                self.positions[i] += (velocity + follow * dt_s) * dt_s;
            }
        }
        self.targets.copy_from_slice(skinned_targets);
        self.dt_s = dt_s;
        self.pairs.clear();
        self.layer_pairs.clear();
        self.needs_pairs = true;
        self.metrics = GarmentContactMetrics::default();
        for edge in &mut self.edges {
            edge.lambda = 0.0;
        }
        Ok(())
    }

    /// Solve stretch and then simultaneous tissue/garment position constraints.
    /// The first iteration discovers a pair for each eligible probe. Repeated
    /// iterations keep fixed material points and clamp the multiplier to compression.
    pub fn solve_iteration(
        &mut self,
        cage: &mut [Vec3],
        cage_inv_mass: &[f32],
    ) -> Result<(), String> {
        if self.dt_s == 0.0 || cage.len() != cage_inv_mass.len() {
            return Err(
                "garment contact iteration needs an active substep and aligned cage masses".into(),
            );
        }
        if self.needs_pairs {
            self.refresh_contact_faces();
            for &probe in &self.probes {
                probe.validate(cage.len())?;
            }
            for (&probe, &skin_offset_m) in self.probes.iter().zip(&self.probe_offsets_m) {
                let candidates = triangle_hits(
                    &self.layer_faces[0],
                    probe.point(cage) + skin_offset_m,
                    self.config.capture_distance_m,
                    self.config.edge_capture_m,
                );
                if let Some(hit) =
                    candidates.min_by(|a, b| a.distance_squared.total_cmp(&b.distance_squared))
                {
                    if hit.gap_m <= self.config.clearance_m + 0.003 {
                        self.pairs.push(Pair {
                            probe,
                            skin_offset_m,
                            hit,
                            lambda: 0.0,
                        });
                    }
                }
            }
            for outer in 1..self.layers.len() {
                let inner = outer - 1;
                self.layer_pairs.extend(layer_hits(
                    self.layers[inner].clone(),
                    &self.layer_faces[outer],
                    &self.positions,
                    self.layer_config,
                    1.0,
                ));
                self.layer_pairs.extend(layer_hits(
                    self.layers[outer].clone(),
                    &self.layer_faces[inner],
                    &self.positions,
                    self.layer_config,
                    -1.0,
                ));
            }
            self.needs_pairs = false;
        }
        let inv_dt2 = (self.dt_s * self.dt_s).recip();
        for edge in &mut self.edges {
            let [a, b] = edge.vertices;
            let delta = self.positions[b] - self.positions[a];
            let length = delta.length();
            let [wa, wb] = [self.inv_mass[a], self.inv_mass[b]];
            if wa + wb > 0.0 && length > 1e-8 {
                let alpha = self.config.stretch_compliance_m_per_n * inv_dt2;
                let step_lambda =
                    (edge.rest_length_m - length - alpha * edge.lambda) / (wa + wb + alpha);
                edge.lambda += step_lambda;
                let correction = delta * (step_lambda / length);
                self.positions[a] -= correction * wa;
                self.positions[b] += correction * wb;
            }
        }
        for (i, position) in self.positions.iter_mut().enumerate() {
            let target = self.targets[i];
            *position =
                target + (*position - target).clamp_length_max(self.config.max_displacement_m);
        }
        for pair in &mut self.pairs {
            let hit = pair.hit;
            let probe = pair.probe;
            let garment_point =
                weighted(hit.vertices.map(|index| self.positions[index]), hit.weights);
            let skin = probe.point(cage) + pair.skin_offset_m;
            let gap = (garment_point - skin).dot(hit.outward) - self.config.clearance_m;
            let garment_mass = effective_mass(hit.vertices, hit.weights, &self.inv_mass);
            let tissue_mass = effective_mass(probe.particles, probe.weights, cage_inv_mass);
            if garment_mass + tissue_mass == 0.0 {
                continue;
            }
            let alpha = self.config.contact_compliance_m_per_n * inv_dt2;
            let previous = pair.lambda;
            pair.lambda = (previous
                - (gap + alpha * previous) / (garment_mass + tissue_mass + alpha))
                .max(0.0);
            let correction = hit.outward * (pair.lambda - previous);
            distribute(
                &mut self.positions,
                &self.inv_mass,
                hit.vertices,
                hit.weights,
                correction,
            );
            distribute(
                cage,
                cage_inv_mass,
                probe.particles,
                probe.weights,
                -correction,
            );
        }
        for pair in &mut self.layer_pairs {
            let hit = pair.face;
            let point = weighted(hit.vertices.map(|index| self.positions[index]), hit.weights);
            let outward = hit.outward * pair.sign;
            let gap =
                (point - self.positions[pair.sample]).dot(outward) - self.layer_config.clearance_m;
            let sample_mass = self.inv_mass[pair.sample];
            let total_mass =
                sample_mass + effective_mass(hit.vertices, hit.weights, &self.inv_mass);
            if total_mass == 0.0 {
                continue;
            }
            let alpha = self.layer_config.compliance_m_per_n * inv_dt2;
            let previous = pair.lambda;
            pair.lambda = (previous - (gap + alpha * previous) / (total_mass + alpha)).max(0.0);
            let correction = outward * (pair.lambda - previous);
            self.positions[pair.sample] -= sample_mass * correction;
            distribute(
                &mut self.positions,
                &self.inv_mass,
                hit.vertices,
                hit.weights,
                correction,
            );
        }
        Ok(())
    }

    pub fn finish_substep(&mut self) -> Result<(), String> {
        if self.dt_s == 0.0 {
            return Err("garment finish needs an active substep".into());
        }
        let dt = self.dt_s;
        self.dt_s = 0.0;
        for (i, position) in self.positions.iter().enumerate() {
            let displacement = position.distance(self.targets[i]);
            if !displacement.is_finite() || displacement > self.config.max_displacement_m + 1e-6 {
                return Err("contact and garment displacement bounds are incompatible".into());
            }
            self.velocities[i] = (*position - self.previous_positions[i]) / dt;
            self.metrics.max_garment_displacement_m =
                self.metrics.max_garment_displacement_m.max(displacement);
            if self.inv_mass[i] == 0.0 {
                self.metrics.max_pin_error_m = self.metrics.max_pin_error_m.max(displacement);
            }
        }
        self.metrics.active_contacts = self.pairs.iter().filter(|pair| pair.lambda > 0.0).count();
        self.metrics.normal_impulse_n_s = self.pairs.iter().map(|pair| pair.lambda / dt).sum();
        self.metrics.active_layer_contacts = self
            .layer_pairs
            .iter()
            .filter(|pair| pair.lambda > 0.0)
            .count();
        self.metrics.normal_layer_impulse_n_s =
            self.layer_pairs.iter().map(|pair| pair.lambda / dt).sum();
        Ok(())
    }

    /// Report the smallest actual signed gap across sampled posed garment faces.
    pub fn measure_gaps(&mut self, cage: &[Vec3]) -> Result<Option<f32>, String> {
        for &probe in &self.probes {
            probe.validate(cage.len())?;
        }
        self.refresh_contact_faces();
        self.metrics.minimum_gap_m = self
            .probes
            .iter()
            .copied()
            .zip(&self.probe_offsets_m)
            .flat_map(|(probe, &offset)| {
                triangle_hits(
                    &self.layer_faces[0],
                    probe.point(cage) + offset,
                    self.config.capture_distance_m,
                    self.config.edge_capture_m,
                )
                .map(|hit| hit.gap_m)
            })
            .min_by(f32::total_cmp);
        self.metrics.minimum_layer_gap_m = (1..self.layers.len())
            .flat_map(|outer| {
                let inner = outer - 1;
                layer_hits(
                    self.layers[inner].clone(),
                    &self.layer_faces[outer],
                    &self.positions,
                    self.layer_config,
                    1.0,
                )
                .chain(layer_hits(
                    self.layers[outer].clone(),
                    &self.layer_faces[inner],
                    &self.positions,
                    self.layer_config,
                    -1.0,
                ))
            })
            .map(|pair| pair.face.gap_m * pair.sign)
            .min_by(f32::total_cmp);
        Ok(self.metrics.minimum_gap_m)
    }

    fn validate_targets(&self, targets: &[Vec3]) -> Result<(), String> {
        if targets.len() != self.positions.len() || targets.iter().any(|target| !target.is_finite())
        {
            return Err(
                "garment target positions differ from authored particle count or are invalid"
                    .into(),
            );
        }
        Ok(())
    }

    fn refresh_contact_faces(&mut self) {
        let mut padding = self.config.capture_distance_m + self.config.edge_capture_m;
        if self.layers.len() > 1 {
            padding = padding
                .max(self.layer_config.capture_distance_m + self.layer_config.edge_capture_m);
        }
        let padding = Vec3::splat(padding);
        for faces in &mut self.layer_faces {
            faces.clear();
        }
        for &vertices in &self.triangles {
            let triangle @ [a, b, c] = vertices.map(|index| self.positions[index]);
            if let Some(outward) = (b - a).cross(c - a).try_normalize() {
                let layer = self
                    .layers
                    .partition_point(|range| range.end <= vertices[0]);
                self.layer_faces[layer].push(ContactFace {
                    vertices,
                    triangle,
                    outward,
                    bounds_min: a.min(b).min(c) - padding,
                    bounds_max: a.max(b).max(c) + padding,
                });
            }
        }
    }
}

fn layer_hits<'a>(
    vertices: Range<usize>,
    opposite: &'a [ContactFace],
    positions: &'a [Vec3],
    config: GarmentLayerContactConfig,
    sign: f32,
) -> impl Iterator<Item = LayerPair> + 'a {
    vertices.filter_map(move |sample| {
        triangle_hits(
            opposite,
            positions[sample],
            config.capture_distance_m,
            config.edge_capture_m,
        )
        .min_by(|a, b| a.distance_squared.total_cmp(&b.distance_squared))
        .map(|face| LayerPair {
            sample,
            face,
            sign,
            lambda: 0.0,
        })
    })
}

fn triangle_hits(
    faces: &[ContactFace],
    skin: Vec3,
    capture_distance_m: f32,
    edge_capture_m: f32,
) -> impl Iterator<Item = TriangleHit> + '_ {
    faces.iter().filter_map(move |face| {
        if !skin.cmpge(face.bounds_min).all() || !skin.cmple(face.bounds_max).all() {
            return None;
        }
        let gap_m = (face.triangle[0] - skin).dot(face.outward);
        if gap_m.abs() > capture_distance_m {
            return None;
        }
        let projection = skin + face.outward * gap_m;
        let weights = closest_barycentric(face.triangle, projection)?;
        let lateral_squared = weighted(face.triangle, weights).distance_squared(projection);
        (lateral_squared <= edge_capture_m.powi(2)).then_some(TriangleHit {
            vertices: face.vertices,
            weights,
            outward: face.outward,
            gap_m,
            distance_squared: gap_m * gap_m + lateral_squared,
        })
    })
}

fn weighted<const N: usize>(positions: [Vec3; N], weights: [f32; N]) -> Vec3 {
    positions
        .into_iter()
        .zip(weights)
        .map(|(p, weight)| p * weight)
        .sum()
}

fn effective_mass<const N: usize>(
    indices: [usize; N],
    weights: [f32; N],
    inverse_mass: &[f32],
) -> f32 {
    indices
        .into_iter()
        .zip(weights)
        .map(|(i, weight)| inverse_mass[i] * weight * weight)
        .sum()
}

fn distribute<const N: usize>(
    positions: &mut [Vec3],
    inverse_mass: &[f32],
    indices: [usize; N],
    weights: [f32; N],
    correction: Vec3,
) {
    for (index, weight) in indices.into_iter().zip(weights) {
        positions[index] += correction * (inverse_mass[index] * weight);
    }
}

fn closest_barycentric(triangle: [Vec3; 3], point: Vec3) -> Option<[f32; 3]> {
    let [a, b, c] = triangle;
    let ab = b - a;
    let ac = c - a;
    let difference = point - a;
    let ab2 = ab.length_squared();
    let ac2 = ac.length_squared();
    let mixed = ab.dot(ac);
    let determinant = ab2 * ac2 - mixed * mixed;
    if determinant <= 0.0 {
        return None;
    }
    let ab_p = ab.dot(difference);
    let ac_p = ac.dot(difference);
    let v = (ac2 * ab_p - mixed * ac_p) / determinant;
    let w = (ab2 * ac_p - mixed * ab_p) / determinant;
    let u = 1.0 - v - w;
    if u >= 0.0 && v >= 0.0 && w >= 0.0 {
        return Some([u, v, w]);
    }
    [(0, 1), (1, 2), (2, 0)]
        .into_iter()
        .map(|(a, b)| {
            let start = triangle[a];
            let axis = triangle[b] - start;
            let t = ((point - start).dot(axis) / axis.length_squared()).clamp(0.0, 1.0);
            let mut weights = [0.0; 3];
            weights[a] = 1.0 - t;
            weights[b] = t;
            ((start + axis * t).distance_squared(point), weights)
        })
        .min_by(|a, b| a.0.total_cmp(&b.0))
        .map(|(_, weights)| weights)
}

#[cfg(test)]
mod tests {
    use super::*;

    const GARMENT: [Vec3; 4] = [
        Vec3::new(0.108, -0.04, -0.04),
        Vec3::new(0.108, 0.04, -0.04),
        Vec3::new(0.108, 0.04, 0.04),
        Vec3::new(0.108, -0.04, 0.04),
    ];
    const CAGE: [Vec3; 4] = [
        Vec3::new(0.116, -0.02, -0.02),
        Vec3::new(0.116, 0.04, -0.02),
        Vec3::new(0.116, 0.04, 0.04),
        Vec3::new(0.07, 0.0, 0.0),
    ];
    const PROBE: GarmentCageProbe = GarmentCageProbe {
        particles: [0, 1, 2, 3],
        weights: [0.25, 0.5, 0.25, 0.0],
    };
    const DT: f32 = 1.0 / 240.0;

    fn patch(config: GarmentContactConfig) -> GarmentContactState {
        GarmentContactState::new(&GARMENT, &[[0, 1, 2], [0, 2, 3]], &[3], &[PROBE], config).unwrap()
    }

    #[test]
    fn reciprocal_garment_contact_preserves_pins_and_mass_response() {
        let mut garment = patch(GarmentContactConfig {
            contact_compliance_m_per_n: 0.0,
            ..GarmentContactConfig::default()
        });
        let mass = [900.0, 950.0, 1_000.0, 700.0];
        let mut cage = CAGE;
        garment.begin_step();
        garment.begin_substep(&GARMENT, DT).unwrap();
        garment.solve_iteration(&mut cage, &mass).unwrap();
        garment.finish_substep().unwrap();
        garment.finish_step(true);
        let gap = garment.measure_gaps(&cage).unwrap().unwrap();
        assert!((gap - 0.002).abs() < 0.000_2);
        assert!(PROBE.point(&cage).x < PROBE.point(&CAGE).x);
        assert!(garment.positions()[1].x > GARMENT[1].x);
        assert_eq!(garment.positions()[3], GARMENT[3]);
        assert_eq!(garment.metrics().max_pin_error_m, 0.0);
        assert_eq!(garment.metrics().active_contacts, 1);
        let tissue_delta: Vec3 = cage
            .into_iter()
            .zip(CAGE)
            .zip(mass)
            .map(|((p, old), inverse)| (p - old) / inverse)
            .sum();
        let cloth_delta: Vec3 = (0..3)
            .map(|index| (garment.positions()[index] - GARMENT[index]) / garment.inv_mass[index])
            .sum();
        assert!((tissue_delta + cloth_delta).length() < 1e-8);
    }

    #[test]
    fn reciprocal_garment_step_can_rollback_and_separation_does_not_attach() {
        let mut garment = patch(GarmentContactConfig {
            max_displacement_m: 0.000_5,
            contact_compliance_m_per_n: 0.0,
            ..GarmentContactConfig::default()
        });
        let mut cage = CAGE;
        garment.begin_step();
        garment.begin_substep(&GARMENT, DT).unwrap();
        garment.solve_iteration(&mut cage, &[0.0; 4]).unwrap();
        assert!(garment.finish_substep().is_err());
        garment.finish_step(false);
        assert_eq!(garment.positions(), &GARMENT);
        assert_eq!(garment.metrics(), GarmentContactMetrics::default());

        let target = GARMENT.map(|position| position + Vec3::X * 0.002);
        garment.reset(&target).unwrap();
        let mut cage = CAGE.map(|position| position - Vec3::X * 0.018);
        let previous = cage;
        for _ in 0..8 {
            garment.begin_step();
            garment.begin_substep(&target, DT).unwrap();
            garment.solve_iteration(&mut cage, &[950.0; 4]).unwrap();
            garment.finish_substep().unwrap();
            garment.finish_step(true);
            assert_eq!(garment.positions(), &target);
            assert_eq!(cage, previous);
            assert_eq!(garment.metrics().active_contacts, 0);
        }
        assert!(garment.measure_gaps(&cage).unwrap().unwrap() > 0.010);
    }

    #[test]
    fn reciprocal_garment_requires_coherent_triangle_winding() {
        let invalid = GarmentContactState::new(
            &GARMENT,
            &[[0, 1, 2], [0, 3, 2]],
            &[3],
            &[PROBE],
            GarmentContactConfig::default(),
        );
        assert!(invalid.unwrap_err().contains("inconsistently wound"));
    }

    #[test]
    fn reciprocal_garment_uses_animated_skin_offsets_at_a_pinned_cage_probe() {
        let mut garment = patch(GarmentContactConfig {
            contact_compliance_m_per_n: 0.0,
            ..GarmentContactConfig::default()
        });
        let mut cage = CAGE;
        garment.set_probe_offsets(&[-Vec3::X * 0.015]).unwrap();
        assert!((garment.measure_gaps(&cage).unwrap().unwrap() - 0.007).abs() < 1e-6);
        garment.begin_step();
        garment.begin_substep(&GARMENT, DT).unwrap();
        garment.solve_iteration(&mut cage, &[0.0; 4]).unwrap();
        garment.finish_substep().unwrap();
        garment.finish_step(true);
        assert_eq!(garment.metrics().active_contacts, 0);
        assert_eq!(garment.positions(), &GARMENT);

        garment.set_probe_offsets(&[Vec3::X * 0.002]).unwrap();
        garment.begin_step();
        garment.begin_substep(&GARMENT, DT).unwrap();
        garment.solve_iteration(&mut cage, &[0.0; 4]).unwrap();
        garment.finish_substep().unwrap();
        garment.finish_step(true);
        assert_eq!(garment.metrics().active_contacts, 1);
        assert_eq!(garment.metrics().max_pin_error_m, 0.0);
        assert_eq!(cage, CAGE);
        assert!((garment.measure_gaps(&cage).unwrap().unwrap() - 0.002).abs() < 0.000_2);
    }

    #[test]
    fn layered_garment_moves_both_shells_and_preserves_pins() {
        let mut rest = GARMENT.to_vec();
        rest.extend(GARMENT.map(|point| point + Vec3::X * 0.008));
        // An outer mobile patch passes the inner surface, while its hem stays outside.
        let mut initial = rest.clone();
        for point in &mut initial[4..7] {
            point.x -= 0.009;
        }
        let mut garment = GarmentContactState::new_with_layers(
            &rest,
            &[[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]],
            &[3, 7],
            &[PROBE],
            GarmentContactConfig::default(),
            &[4],
            GarmentLayerContactConfig {
                compliance_m_per_n: 0.0,
                ..Default::default()
            },
        )
        .unwrap();
        garment.reset(&initial).unwrap();
        let mut cage = CAGE.map(|point| point - Vec3::X * 0.022);
        let initial_cage = cage;
        let before_gap = {
            garment.measure_gaps(&cage).unwrap();
            garment.metrics().minimum_layer_gap_m.unwrap()
        };
        assert!(before_gap < 0.0);
        garment.begin_step();
        garment.begin_substep(&initial, DT).unwrap();
        for _ in 0..10 {
            garment.solve_iteration(&mut cage, &[950.0; 4]).unwrap();
        }
        garment.finish_substep().unwrap();
        garment.finish_step(true);
        garment.measure_gaps(&cage).unwrap();
        let metrics = garment.metrics();
        assert_eq!(metrics.active_contacts, 0);
        assert!(metrics.active_layer_contacts > 0);
        assert!(metrics.normal_layer_impulse_n_s > 0.0);
        let after_gap = metrics.minimum_layer_gap_m.unwrap();
        assert!(after_gap > 0.0017, "final minimum gap {after_gap}");
        assert_eq!(cage, initial_cage);
        assert_eq!(garment.positions()[3], initial[3]);
        assert_eq!(garment.positions()[7], initial[7]);
        assert!(garment.positions()[1].x < initial[1].x);
        assert!(garment.positions()[5].x > initial[5].x);
    }

    #[test]
    fn layered_garment_transmits_from_tissue_through_the_inner_shell() {
        let mut rest = GARMENT.to_vec();
        rest.extend(GARMENT.map(|point| point + Vec3::X * 0.003));
        let mut garment = GarmentContactState::new_with_layers(
            &rest,
            &[[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]],
            &[3, 7],
            &[PROBE],
            GarmentContactConfig::default(),
            &[4],
            GarmentLayerContactConfig::default(),
        )
        .unwrap();
        let mut cage = CAGE;
        garment.begin_step();
        garment.begin_substep(&rest, DT).unwrap();
        for _ in 0..10 {
            garment.solve_iteration(&mut cage, &[950.0; 4]).unwrap();
        }
        garment.finish_substep().unwrap();
        assert!(garment.metrics().active_contacts > 0);
        assert!(garment.metrics().active_layer_contacts > 0);
        assert!(garment.positions()[1].x > rest[1].x);
        assert!(garment.positions()[5].x > rest[5].x);
        assert!(PROBE.point(&cage).x < PROBE.point(&CAGE).x);
        garment.finish_step(false);
        assert_eq!(garment.positions(), rest);
        assert_eq!(garment.metrics(), GarmentContactMetrics::default());
    }

    #[test]
    fn layered_garment_rejects_faces_crossing_shells() {
        assert!(validate_layer_layout(8, &[[0, 1, 5]], &[3, 7], &[4]).is_err());
        assert!(validate_layer_layout(8, &[[0, 1, 2], [4, 5, 6]], &[3, 7], &[6, 2]).is_err());
        assert!(validate_layer_layout(8, &[[0, 1, 2], [4, 5, 6]], &[3], &[4]).is_err());
    }
}
