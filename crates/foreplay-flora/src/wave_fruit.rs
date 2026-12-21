// SPDX-License-Identifier: MPL-2.0
//! Procedural orchard specimens and persistent attached and detached fruit states.

use std::f32::consts::{PI, TAU};

use bevy_math::Vec3;

use crate::{plant_lod::PlantSurfaceVertex, rng::Rng};

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum WaveFruitSpecies {
    Apple,
    Raspberry,
    Jackfruit,
}

impl WaveFruitSpecies {
    pub const ALL: [Self; 3] = [Self::Apple, Self::Raspberry, Self::Jackfruit];

    pub const fn name(self) -> &'static str {
        match self {
            Self::Apple => "Apple",
            Self::Raspberry => "Red raspberry",
            Self::Jackfruit => "Jackfruit",
        }
    }

    pub const fn slug(self) -> &'static str {
        match self {
            Self::Apple => "apple",
            Self::Raspberry => "raspberry",
            Self::Jackfruit => "jackfruit",
        }
    }

    pub const fn scientific_name(self) -> &'static str {
        match self {
            Self::Apple => "Malus domestica",
            Self::Raspberry => "Rubus idaeus",
            Self::Jackfruit => "Artocarpus heterophyllus",
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum WaveFruitLod {
    Near,
    Middle,
    Far,
}

impl WaveFruitLod {
    fn skin(self) -> (usize, usize) {
        match self {
            Self::Near => (28, 48),
            Self::Middle => (16, 24),
            Self::Far => (10, 16),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum WaveFruitState {
    #[default]
    Attached,
    /// Detachment is derived from a saved release time, so resampling a restored state
    /// yields the same fruit without allocating a fresh identity.
    Detached { released_at_s: f32, ground_y_m: f32 },
}

#[derive(Clone, Copy, Debug)]
pub struct WaveFruitPose {
    /// Fixed spur, pedicel or trunk socket in world-space metres.
    pub origin_m: Vec3,
    pub time_s: f32,
    pub wind_mps: Vec3,
    pub ripeness: f32,
    pub state: WaveFruitState,
}

impl Default for WaveFruitPose {
    fn default() -> Self {
        Self {
            origin_m: Vec3::ZERO,
            time_s: 0.0,
            wind_mps: Vec3::ZERO,
            ripeness: 1.0,
            state: WaveFruitState::Attached,
        }
    }
}

#[derive(Debug, Default)]
pub struct WaveFruitMesh {
    pub vertices: Vec<PlantSurfaceVertex>,
    pub indices: Vec<u32>,
    /// One stable local organ ID per vertex. IDs distinguish the attached socket,
    /// principal fruit, and each detail such as calyx lobes or drupelets.
    pub organ_ids: Vec<u32>,
}

#[derive(Clone, Copy, Debug)]
pub struct WaveFruitPatch {
    species: WaveFruitSpecies,
    seed: u64,
}

/// Value record for world state. A runtime serializer can store it without mesh data.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WaveFruitSnapshot {
    pub species: WaveFruitSpecies,
    pub seed: u64,
    pub state: WaveFruitState,
}

impl WaveFruitPatch {
    pub const fn grow(species: WaveFruitSpecies, seed: u64) -> Self {
        Self { species, seed }
    }

    /// Stable plant-instance identity for a recipe seed, independent of pose and LOD.
    pub const fn identity(self) -> (WaveFruitSpecies, u64) {
        (self.species, self.seed)
    }

    pub const fn snapshot(self, state: WaveFruitState) -> WaveFruitSnapshot {
        WaveFruitSnapshot {
            species: self.species,
            seed: self.seed,
            state,
        }
    }

    pub const fn restore(saved: WaveFruitSnapshot) -> (Self, WaveFruitState) {
        (Self::grow(saved.species, saved.seed), saved.state)
    }

    pub fn mesh(self, lod: WaveFruitLod, pose: WaveFruitPose) -> WaveFruitMesh {
        let mut rng = Rng::new(self.seed);
        let origin = if pose.origin_m.is_finite() {
            pose.origin_m
        } else {
            Vec3::ZERO
        };
        let wind = if pose.wind_mps.is_finite() {
            pose.wind_mps.clamp_length_max(18.0)
        } else {
            Vec3::ZERO
        };
        let time = if pose.time_s.is_finite() {
            pose.time_s
        } else {
            0.0
        };
        let ripe = if pose.ripeness.is_finite() {
            pose.ripeness.clamp(0.0, 1.0)
        } else {
            1.0
        };
        let scale = rng.range(0.88, 1.12) * (0.67 + 0.33 * ripe);
        let phase = rng.range(0.0, TAU);
        let (drop, half_height, lever, mass) = match self.species {
            WaveFruitSpecies::Apple => (0.093, 0.043, 0.023, 0.67),
            WaveFruitSpecies::Raspberry => (0.044, 0.017, 0.021, 0.15),
            WaveFruitSpecies::Jackfruit => (0.322, 0.204, 0.026, 0.94),
        };
        let sway = |at: f32| {
            let travel =
                at * (4.5 - 3.2 * mass) + phase - origin.dot(wind.normalize_or_zero()) * 3.2;
            let lateral = Vec3::new(wind.x, 0.0, wind.z) * (lever * (0.055 + 0.11 * (1.0 - mass)));
            lateral * (0.73 + 0.27 * travel.sin())
        };
        let attached_center =
            |at: f32| origin + sway(at) - Vec3::Y * (drop * scale * (0.91 + ripe * 0.09 * mass));
        let (center, attached) = match pose.state {
            WaveFruitState::Detached {
                released_at_s,
                ground_y_m,
            } if released_at_s.is_finite() && time >= released_at_s => {
                let age = (time - released_at_s).clamp(0.0, 8.0);
                let start = attached_center(released_at_s);
                let velocity = (sway(released_at_s) - sway(released_at_s - 0.015)) / 0.015;
                let floor = if ground_y_m.is_finite() {
                    ground_y_m + half_height * scale
                } else {
                    origin.y - 4.0
                };
                let travel = ((start.y - floor).max(0.0) / 4.905).sqrt().min(age);
                let horizontal = velocity * travel;
                (
                    Vec3::new(
                        start.x + horizontal.x,
                        (start.y - 4.905 * age * age).max(floor.min(start.y)),
                        start.z + horizontal.z,
                    ),
                    false,
                )
            }
            _ => (attached_center(time), true),
        };
        let mut mesh = WaveFruitMesh::default();
        let fruit = FruitPose {
            origin,
            center,
            ripe,
            scale,
            phase,
            attached,
        };
        match self.species {
            WaveFruitSpecies::Apple => apple(&mut mesh, lod, fruit),
            WaveFruitSpecies::Raspberry => raspberry(&mut mesh, lod, fruit, &mut rng),
            WaveFruitSpecies::Jackfruit => jackfruit(&mut mesh, lod, fruit, &mut rng),
        }
        mesh
    }
}

#[derive(Clone, Copy)]
struct FruitPose {
    origin: Vec3,
    center: Vec3,
    ripe: f32,
    scale: f32,
    phase: f32,
    attached: bool,
}

impl WaveFruitMesh {
    fn vertex(
        &mut self,
        id: u32,
        position: Vec3,
        normal: Vec3,
        color: Vec3,
        transmission: f32,
    ) -> u32 {
        let index = self.vertices.len() as u32;
        self.vertices.push(PlantSurfaceVertex {
            position: position.to_array(),
            normal: normal.to_array(),
            color: color.to_array(),
            transmission,
        });
        self.organ_ids.push(id);
        index
    }

    fn revolved(
        &mut self,
        id: u32,
        rings: usize,
        sectors: usize,
        transmission: f32,
        surface: impl Fn(f32, f32) -> Vec3,
        color: impl Fn(f32, f32) -> Vec3,
    ) {
        let top = self.vertex(
            id,
            surface(0.0, 0.0),
            Vec3::Y,
            color(0.0, 0.0),
            transmission,
        );
        for layer in 1..rings {
            let t = layer as f32 / rings as f32;
            for sector in 0..sectors {
                let phi = sector as f32 / sectors as f32 * TAU;
                let across = surface(t, phi + 0.008) - surface(t, phi - 0.008);
                let down = surface(t + 0.003, phi) - surface(t - 0.003, phi);
                let normal = across.cross(down).normalize_or(radial(phi));
                self.vertex(id, surface(t, phi), normal, color(t, phi), transmission);
            }
        }
        let bottom = self.vertex(
            id,
            surface(1.0, 0.0),
            -Vec3::Y,
            color(1.0, 0.0),
            transmission,
        );
        let sectors = sectors as u32;
        for i in 0..sectors {
            let next = (i + 1) % sectors;
            self.indices.extend([top, top + 1 + next, top + 1 + i]);
            for band in 0..rings as u32 - 2 {
                let row = top + 1 + band * sectors;
                let (a, b) = (row + i, row + next);
                self.indices
                    .extend([a, b, a + sectors, b, b + sectors, a + sectors]);
            }
            self.indices
                .extend([bottom - sectors + i, bottom - sectors + next, bottom]);
        }
    }

    fn stem(
        &mut self,
        id: u32,
        start: Vec3,
        end: Vec3,
        bow: Vec3,
        width: f32,
        color: Vec3,
        rings: usize,
    ) {
        let interval = end - start;
        let axis = interval.normalize_or(-Vec3::Y);
        let side = axis.any_orthonormal_vector();
        let sectors = 6_u32;
        let base = self.vertices.len() as u32;
        for row in 0..=rings {
            let t = row as f32 / rings as f32;
            let center = start.lerp(end, t) + bow * (4.0 * t * (1.0 - t));
            let tangent = (interval + bow * (4.0 - 8.0 * t)).normalize_or(axis);
            let across = tangent.cross(side).normalize();
            let side = across.cross(tangent);
            for i in 0..sectors {
                let phi = i as f32 * TAU / sectors as f32;
                let normal = side * phi.cos() + across * phi.sin();
                let radius = width * (1.0 - 0.43 * t) * (1.0 + 0.075 * (phi * 3.0).cos());
                self.vertex(
                    id,
                    center + normal * radius,
                    normal,
                    color * (1.04 - 0.08 * t + 0.07 * phi.sin()),
                    0.12,
                );
            }
            if row == 0 {
                continue;
            }
            let lower = base + (row as u32 - 1) * sectors;
            for i in 0..sectors {
                let a = lower + i;
                let b = lower + (i + 1) % sectors;
                self.indices
                    .extend([a, b, a + sectors, b, b + sectors, a + sectors]);
            }
        }
    }
}

fn radial(phi: f32) -> Vec3 {
    Vec3::new(phi.cos(), 0.0, phi.sin())
}

fn apple(mesh: &mut WaveFruitMesh, lod: WaveFruitLod, fruit: FruitPose) {
    let (rings, sectors) = lod.skin();
    let radius = 0.041 * fruit.scale;
    let height = 0.043 * fruit.scale;
    let shape = |t: f32, phi: f32| {
        let (s, c) = (PI * t).sin_cos();
        let shoulders = 0.99 + 0.17 * c;
        let lobes = 1.0 + (0.008 + 0.055 * c.abs().powi(6)) * (phi * 5.0 + fruit.phase).cos();
        let belly = radius * s * shoulders * lobes;
        let dimple = 0.24 * (-45.0 * t * t).exp() - 0.16 * (-66.0 * (1.0 - t).powi(2)).exp();
        let offset = radius * 0.092 * s * s * c;
        fruit.center + radial(phi) * belly + Vec3::new(offset, height * (c - dimple), 0.0)
    };
    let color = |t: f32, phi: f32| {
        let blotch = (0.76
            + 0.25 * (phi + fruit.phase - 0.7 * t).cos()
            + 0.11 * (3.0 * phi - 6.0 * t).sin()
            + 0.07 * (12.0 * phi + 6.5 * t).sin())
        .clamp(0.0, 1.0);
        let mottled =
            Vec3::new(0.32, 0.284, 0.059).lerp(Vec3::new(0.52, 0.027, 0.014), blotch * fruit.ripe);
        let seam = 0.97 + 0.03 * (23.0 * phi + 6.0 * t).cos();
        let lenticels = (0.5 + 0.5 * (phi * 58.0 + t * 29.0).sin() * (t * 136.0).cos()).powi(18);
        let notch = 0.77 + 0.23 * (60.0 * t * (1.0 - t)).min(1.0);
        mottled * (seam * notch) + Vec3::splat(0.06 * lenticels)
    };
    mesh.revolved(1, rings, sectors, 0.19, shape, color);
    let stem = shape(0.0, 0.0);
    let tannin = Vec3::new(0.152, 0.084, 0.026);
    let branch = if fruit.attached {
        fruit.origin
    } else {
        stem + Vec3::Y * (0.029 * fruit.scale)
    };
    mesh.stem(
        2,
        branch,
        stem - Vec3::Y * 0.002,
        radial(fruit.phase) * radius * 0.16,
        0.0022 * fruit.scale,
        tannin,
        5,
    );
    for sepal in 0..5_u32 {
        let phi = fruit.phase + sepal as f32 / 5.0 * TAU;
        let base = shape(1.0, 0.0) - Vec3::Y * 0.001;
        let mid = shape(0.967, phi) - Vec3::Y * 0.0018;
        let tip = shape(0.945, phi) - Vec3::Y * 0.0016;
        let along = (mid - base).normalize_or(radial(phi));
        let across = Vec3::Y.cross(along) * (0.0025 * fruit.scale);
        let a = mesh.vertex(10 + sepal, base, -Vec3::Y, tannin * 0.54, 0.13);
        mesh.vertex(10 + sepal, mid + across, -Vec3::Y, tannin * 0.71, 0.16);
        mesh.vertex(10 + sepal, tip, -Vec3::Y, tannin * 0.54, 0.13);
        mesh.vertex(10 + sepal, mid - across, -Vec3::Y, tannin * 0.66, 0.13);
        mesh.indices.extend([a, a + 1, a + 2, a, a + 2, a + 3]);
    }
}

fn raspberry(mesh: &mut WaveFruitMesh, lod: WaveFruitLod, fruit: FruitPose, rng: &mut Rng) {
    let fresh = Vec3::new(0.49, 0.023, 0.043);
    let unripe = Vec3::new(0.39, 0.174, 0.083);
    let ripe_color = unripe.lerp(fresh, fruit.ripe);
    let calyx = Vec3::new(0.136, 0.205, 0.049);
    let receptacle = if fruit.attached {
        fruit.center + Vec3::Y * (0.014 * fruit.scale)
    } else {
        fruit.origin - Vec3::Y * (0.029 * fruit.scale)
    };
    mesh.stem(
        2,
        fruit.origin,
        receptacle,
        radial(fruit.phase) * 0.004,
        0.0015 * fruit.scale,
        calyx,
        4,
    );
    mesh.revolved(
        3,
        7,
        12,
        0.26,
        |t, p| {
            receptacle
                + radial(p) * ((PI * t).sin() * 0.0063 * fruit.scale)
                + Vec3::Y * ((0.001 - 0.013 * t) * fruit.scale)
        },
        |t, _| calyx.lerp(Vec3::new(0.52, 0.477, 0.215), t * 0.8),
    );
    // An open rim and tapering cavity remain underneath the outer drupelets.
    let cap_color = ripe_color * 0.66;
    let inner = |t: f32, p: f32| {
        let rad = 0.0091 * (1.0 - t.powi(2)).max(0.0).sqrt() * fruit.scale;
        fruit.center + radial(p) * rad + Vec3::Y * ((0.010 - t * 0.020) * fruit.scale)
    };
    let sides = 16_u32;
    let first = mesh.vertices.len() as u32;
    for row in 0..4_u32 {
        let t = row as f32 / 4.0;
        for side in 0..sides {
            let p = side as f32 / sides as f32 * TAU;
            let normal = (-radial(p) + Vec3::Y * t).normalize();
            mesh.vertex(1, inner(t, p), normal, cap_color * (0.94 + 0.12 * t), 0.34);
        }
        if row == 0 {
            continue;
        }
        for side in 0..sides {
            let a = first + (row - 1) * sides + side;
            let b = first + (row - 1) * sides + (side + 1) % sides;
            mesh.indices
                .extend([a, a + sides, b, b, a + sides, b + sides]);
        }
    }
    let tip = mesh.vertex(1, inner(1.0, 0.0), Vec3::Y, cap_color * 0.80, 0.34);
    for side in 0..sides {
        let a = tip - sides + side;
        mesh.indices
            .extend([a, tip, tip - sides + (side + 1) % sides]);
    }
    let (rings, sectors, keep_each) = match lod {
        WaveFruitLod::Near => (6, 8, 1),
        WaveFruitLod::Middle => (4, 6, 1),
        WaveFruitLod::Far => (3, 5, 2),
    };
    let mut organ = 4;
    for (row, count) in [13, 16, 15, 13, 11, 7, 3].into_iter().enumerate() {
        let t = row as f32 / 6.0;
        let (s, c) = (0.70 + 2.29 * t).sin_cos();
        for sector in 0..count {
            let phi = fruit.phase
                + (sector as f32 + 0.47 * (row % 2) as f32) / count as f32 * TAU
                + rng.range(-0.09, 0.09);
            let shape = rng.range(0.91, 1.13);
            let tone = rng.range(0.77, 1.18);
            let sideways = radial(phi);
            let origin =
                fruit.center + fruit.scale * (sideways * (0.0118 * s) + Vec3::Y * (0.0146 * c));
            let radius = fruit.scale * (0.0035 - 0.00014 * (row as f32 - 2.0).abs()) * shape;
            let color = ripe_color * tone;
            let id = organ;
            organ += 1;
            if sector % keep_each != 0 {
                continue;
            }
            mesh.revolved(
                id,
                rings,
                sectors,
                0.46,
                |u, angle| {
                    let (s, c) = (PI * u).sin_cos();
                    origin + radius * (s * radial(angle) + Vec3::Y * (0.94 * c))
                },
                |u, _| color * (0.72 + 0.35 * (PI * u).sin() + 0.19 * (1.0 - u)),
            );
        }
    }
}

fn jackfruit(mesh: &mut WaveFruitMesh, lod: WaveFruitLod, fruit: FruitPose, rng: &mut Rng) {
    let (rings, sectors) = lod.skin();
    let radius = 0.119 * fruit.scale;
    let length = 0.204 * fruit.scale;
    let shape = |t: f32, phi: f32| {
        let (s, c) = (PI * t).sin_cos();
        let bulge = 1.0 + 0.13 * c + 0.085 * (phi + fruit.phase).sin() * s;
        let asymmetry = radius * 0.14 * s * (t + 0.25);
        fruit.center
            + (radial(phi) * (radius * s.max(0.0).powf(0.79) * bulge))
            + Vec3::new(asymmetry, length * c, 0.0)
    };
    let ground_color =
        Vec3::new(0.144, 0.203, 0.042).lerp(Vec3::new(0.339, 0.259, 0.054), fruit.ripe);
    mesh.revolved(1, rings, sectors, 0.17, shape, |t, phi| {
        ground_color * (0.91 + 0.11 * (phi * 7.0 + t * 9.0).cos() + 0.08 * (t * 57.0).sin())
    });
    let top = shape(0.0, 0.0);
    let peduncle = if fruit.attached {
        fruit.origin
    } else {
        top + Vec3::Y * (0.049 * fruit.scale)
    };
    mesh.stem(
        2,
        peduncle,
        top - Vec3::Y * 0.004,
        radial(fruit.phase) * 0.018 * fruit.scale,
        fruit.scale * 0.017,
        Vec3::new(0.153, 0.115, 0.052),
        7,
    );
    let stride = match lod {
        WaveFruitLod::Near => 1,
        WaveFruitLod::Middle => 2,
        WaveFruitLod::Far => 3,
    };
    let layers = 21;
    let mut id = 8_u32;
    for layer in 0..layers {
        let t = (layer as f32 + 0.53) / layers as f32;
        let n = (10.0 + 37.0 * (PI * t).sin()).round() as usize;
        for i in 0..n {
            let phi = (i as f32 + 0.5 * (layer % 2) as f32) / n as f32 * TAU
                + fruit.phase
                + rng.range(-0.033, 0.033);
            let variation = rng.range(0.87, 1.17);
            let tint = rng.range(0.73, 1.14);
            let id_here = id;
            id += 1;
            if (layer * n + i) % stride != 0
                || (lod == WaveFruitLod::Far && (layer * n + i) % 2 != 0)
            {
                continue;
            }
            let center = shape(t, phi);
            let across = shape(t, phi + 0.015) - shape(t, phi - 0.015);
            let down = shape(t + 0.003, phi) - shape(t - 0.003, phi);
            let normal = across.cross(down).normalize_or(radial(phi));
            let left = across.normalize_or(Vec3::X);
            let vertical = normal.cross(left);
            let width = (0.0068 + 0.0027 * (PI * t).sin()) * fruit.scale;
            let ring = mesh.vertices.len() as u32;
            for k in 0..6_u32 {
                let angle = (k as f32 / 6.0) * TAU;
                let rim = left * (angle.cos() * width * 0.82) + vertical * (angle.sin() * width);
                let point = center + rim * variation - normal * (0.0011 * fruit.scale);
                mesh.vertex(
                    id_here,
                    point,
                    (normal + rim.normalize() * 0.53).normalize(),
                    ground_color * (0.70 * tint),
                    0.15,
                );
            }
            let tip = center + normal * ((0.0024 + 0.0015 * variation) * fruit.scale);
            let spike = mesh.vertex(id_here, tip, normal, ground_color * (1.02 * tint), 0.16);
            for side in 0..6_u32 {
                mesh.indices
                    .extend([ring + side, ring + (side + 1) % 6, spike]);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use super::*;

    fn bounds(mesh: &WaveFruitMesh, id: u32) -> (Vec3, Vec3) {
        let mut low = Vec3::splat(f32::INFINITY);
        let mut high = Vec3::splat(f32::NEG_INFINITY);
        for (current, v) in mesh.organ_ids.iter().zip(&mesh.vertices) {
            if *current == id {
                let p = Vec3::from(v.position);
                low = low.min(p);
                high = high.max(p);
            }
        }
        (low, high)
    }

    #[test]
    fn fruit_samples_have_finite_surfaces_expected_scale_and_nested_ids() {
        for species in WaveFruitSpecies::ALL {
            let patch = WaveFruitPatch::grow(species, 73);
            let pose = WaveFruitPose {
                origin_m: Vec3::new(-0.5, 1.1, 0.25),
                ..WaveFruitPose::default()
            };
            let near = patch.mesh(WaveFruitLod::Near, pose);
            let middle = patch.mesh(WaveFruitLod::Middle, pose);
            let far = patch.mesh(WaveFruitLod::Far, pose);
            let (low, high) = bounds(&near, 1);
            let span = (high - low).max_element();
            let expected = match species {
                WaveFruitSpecies::Apple => 0.055..0.105,
                WaveFruitSpecies::Raspberry => 0.015..0.023,
                WaveFruitSpecies::Jackfruit => 0.35..0.50,
            };
            assert!(expected.contains(&span), "{species:?} {span}");
            let ids =
                |mesh: &WaveFruitMesh| mesh.organ_ids.iter().copied().collect::<BTreeSet<_>>();
            assert!(ids(&far).is_subset(&ids(&middle)) && ids(&middle).is_subset(&ids(&near)));
            assert!(
                near.indices.len() > middle.indices.len()
                    && middle.indices.len() > far.indices.len()
            );
            for mesh in [near, middle, far] {
                for v in &mesh.vertices {
                    assert!(Vec3::from(v.position).is_finite(), "{species:?}");
                    assert!(
                        (Vec3::from(v.normal).length() - 1.0).abs() < 0.001,
                        "{species:?}"
                    );
                }
                for [a, b, c] in mesh.indices.as_chunks::<3>().0.iter().copied() {
                    let [a, b, c] = [a as usize, b as usize, c as usize];
                    assert_eq!(mesh.organ_ids[a], mesh.organ_ids[b]);
                    assert_eq!(mesh.organ_ids[a], mesh.organ_ids[c]);
                    let [a, b, c] = [mesh.vertices[a], mesh.vertices[b], mesh.vertices[c]];
                    let ab = Vec3::from(b.position) - Vec3::from(a.position);
                    let ac = Vec3::from(c.position) - Vec3::from(a.position);
                    let normal = Vec3::from(a.normal) + Vec3::from(b.normal) + Vec3::from(c.normal);
                    let face = ab.cross(ac);
                    assert!(face.dot(normal) > 0.0, "{species:?} {a:?} {b:?} {c:?}");
                }
            }
        }
    }

    #[test]
    fn release_reloads_under_the_same_identity_with_a_separate_raspberry_receptacle() {
        let patch = WaveFruitPatch::grow(WaveFruitSpecies::Raspberry, 12);
        let attached_pose = WaveFruitPose {
            origin_m: Vec3::Y * 1.2,
            time_s: 1.0,
            ..WaveFruitPose::default()
        };
        let attached = patch.mesh(WaveFruitLod::Near, attached_pose);
        let state = WaveFruitState::Detached {
            released_at_s: 1.0,
            ground_y_m: 0.0,
        };
        let saved = patch.snapshot(state);
        let (loaded, loaded_state) = WaveFruitPatch::restore(saved);
        assert_eq!(loaded.identity(), patch.identity());
        assert_eq!(loaded_state, state);
        let release = patch.mesh(
            WaveFruitLod::Near,
            WaveFruitPose {
                state,
                ..attached_pose
            },
        );
        assert_eq!(bounds(&release, 1), bounds(&attached, 1));
        let late = WaveFruitPose {
            time_s: 3.0,
            state,
            ..attached_pose
        };
        let fallen = patch.mesh(WaveFruitLod::Near, late);
        let restored = loaded.mesh(
            WaveFruitLod::Near,
            WaveFruitPose {
                state: loaded_state,
                ..late
            },
        );
        assert_eq!(fallen.indices, restored.indices);
        assert_eq!(fallen.organ_ids, restored.organ_ids);
        assert!(
            fallen
                .vertices
                .iter()
                .zip(&restored.vertices)
                .all(|(a, b)| a.position == b.position)
        );
        assert_eq!(release.organ_ids, fallen.organ_ids);
        let (low, high) = bounds(&fallen, 1);
        assert!(low.y >= -0.003 && high.y < 0.050);
        assert_eq!(bounds(&fallen, 3), bounds(&release, 3));
        assert!(bounds(&fallen, 3).0.y > 1.0);
    }
}
