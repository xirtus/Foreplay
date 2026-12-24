// SPDX-License-Identifier: MPL-2.0
//! Seeded understory anatomy with grounded, hierarchically posed fronds.

use crate::rng::Rng;
use bevy_math::{Quat, Vec3};
use std::f32::consts::{PI, TAU};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UnderstorySpecies {
    SwordFern,
    LadyFern,
    HartsTongue,
    Maidenhair,
    WoodSorrel,
    RibwortPlantain,
}

impl UnderstorySpecies {
    pub const ALL: [Self; 6] = [
        Self::SwordFern,
        Self::LadyFern,
        Self::HartsTongue,
        Self::Maidenhair,
        Self::WoodSorrel,
        Self::RibwortPlantain,
    ];

    pub const fn names(self) -> (&'static str, &'static str, &'static str) {
        match self {
            Self::SwordFern => ("sword-fern", "Western sword fern", "Polystichum munitum"),
            Self::LadyFern => ("lady-fern", "Lady fern", "Athyrium filix-femina"),
            Self::HartsTongue => (
                "harts-tongue",
                "Hart’s-tongue fern",
                "Asplenium scolopendrium",
            ),
            Self::Maidenhair => ("maidenhair", "Northern maidenhair", "Adiantum pedatum"),
            Self::WoodSorrel => ("wood-sorrel", "Wood sorrel", "Oxalis acetosella"),
            Self::RibwortPlantain => ("ribwort", "Ribwort plantain", "Plantago lanceolata"),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UnderstoryLod {
    Close,
    Medium,
    Far,
}

impl UnderstoryLod {
    fn organ_stride(self) -> usize {
        match self {
            Self::Close | Self::Medium => 1,
            Self::Far => 2,
        }
    }

    fn segments(self) -> (usize, usize) {
        match self {
            Self::Close => (20, 6),
            Self::Medium => (10, 4),
            Self::Far => (5, 2),
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct UnderstoryWind {
    pub origin_m: Vec3,
    pub velocity_mps: Vec3,
    pub time_s: f32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct UnderstoryVertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub color: [f32; 3],
    pub uv: [f32; 2],
    pub transmission: f32,
}

#[derive(Debug, Default)]
pub struct UnderstoryMesh {
    pub vertices: Vec<UnderstoryVertex>,
    pub indices: Vec<u32>,
}

#[derive(Clone, Copy, Debug)]
struct Shoot {
    heading: Vec3,
    length: f32,
    rise: f32,
    tint: f32,
    phase: f32,
}

#[derive(Debug)]
pub struct UnderstoryPlant {
    species: UnderstorySpecies,
    shoots: Vec<Shoot>,
}

impl UnderstoryPlant {
    #[must_use]
    pub fn grow(species: UnderstorySpecies, seed: u64) -> Self {
        Self::grow_shaped(species, seed, 1.0, 1.0)
    }

    /// `fronds` times as many fronds as usual, the first of them where they always are, that rise
    /// `upright` times as steeply.
    #[must_use]
    pub fn grow_shaped(
        species: UnderstorySpecies,
        seed: u64,
        fronds: f32,
        upright: f32,
    ) -> Self {
        use UnderstorySpecies::*;
        let mut rng = Rng::new(seed);
        let (count, size) = match species {
            SwordFern => (12, 0.72),
            LadyFern => (9, 0.61),
            HartsTongue => (9, 0.38),
            Maidenhair => (8, 0.33),
            WoodSorrel => (11, 0.14),
            RibwortPlantain => (11, 0.24),
        };
        let rotation = rng.range(0.0, TAU);
        let many = ((count as f32 * fronds).round() as usize).max(1);
        let shoots = (0..many)
            .map(|i| {
                let angle = rotation + i as f32 * 2.3999631 + rng.range(-0.22, 0.22);
                let tier = (i as f32 / (count - 1) as f32).min(1.0);
                Shoot {
                    heading: Vec3::new(angle.cos(), 0.0, angle.sin()),
                    length: size * (1.1 - 0.39 * tier) * rng.range(0.84, 1.12),
                    rise: (0.44 + 0.50 * tier) * rng.range(0.87, 1.13) * upright,
                    tint: rng.range(0.74, 1.20),
                    phase: rng.range(0.0, TAU),
                }
            })
            .collect();
        Self { species, shoots }
    }

    #[must_use]
    pub fn mesh(&self, lod: UnderstoryLod, wind: UnderstoryWind) -> UnderstoryMesh {
        use UnderstorySpecies::*;
        let mut mesh = UnderstoryMesh::default();
        for shoot in &self.shoots {
            let pose = PosedShoot::new(*shoot, self.species, wind);
            match self.species {
                SwordFern | LadyFern => pose.pinnate(&mut mesh, lod),
                HartsTongue | RibwortPlantain => pose.simple(&mut mesh, lod),
                Maidenhair | WoodSorrel => pose.fans(&mut mesh, lod),
            }
        }
        mesh
    }
}

#[derive(Clone, Copy, Debug)]
struct PosedShoot {
    shoot: Shoot,
    species: UnderstorySpecies,
    breeze: Vec3,
    flutter: f32,
}

impl PosedShoot {
    fn new(shoot: Shoot, species: UnderstorySpecies, wind: UnderstoryWind) -> Self {
        let speed = wind.velocity_mps.length().min(14.0);
        let direction = wind.velocity_mps.normalize_or_zero();
        let field = wind.time_s * 3.4 - wind.origin_m.dot(direction) * 2.1;
        let gust = 0.62 + 0.24 * field.sin() + 0.14 * (field * 1.67 + shoot.phase * 0.25).sin();
        let compliance = match species {
            UnderstorySpecies::SwordFern | UnderstorySpecies::RibwortPlantain => 0.68,
            UnderstorySpecies::HartsTongue => 0.85,
            _ => 1.20,
        };
        Self {
            shoot,
            species,
            breeze: direction * (speed * 0.038 * gust * compliance),
            flutter: speed * 0.035 * (wind.time_s * 15.0 + shoot.phase + field * 0.56).sin(),
        }
    }

    fn axis(self, t: f32) -> Vec3 {
        use UnderstorySpecies::*;
        let rise = self.shoot.rise;
        let out = match self.species {
            Maidenhair | WoodSorrel => t.powf(2.25) * (1.03 - 0.8 * rise),
            _ => t.powf(1.43) * (1.20 - 0.52 * rise),
        };
        let height = match self.species {
            Maidenhair | WoodSorrel => t * rise,
            RibwortPlantain => rise * (1.66 * t - 1.22 * t * t),
            _ => rise * (2.02 * t - 1.34 * t * t),
        };
        (self.shoot.heading * out + Vec3::Y * height + self.breeze * t.powi(3)) * self.shoot.length
    }

    fn frame(self, t: f32) -> (Vec3, Vec3, Vec3) {
        let forward = (self.axis((t + 0.002).min(1.0)) - self.axis((t - 0.002).max(0.0)))
            .normalize_or(Vec3::Y);
        let side = self.shoot.heading.cross(Vec3::Y).normalize();
        let normal = side.cross(forward).normalize_or(Vec3::Y);
        (forward, side, normal)
    }

    fn color(self) -> Vec3 {
        use UnderstorySpecies::*;
        let base = match self.species {
            SwordFern => Vec3::new(0.084, 0.225, 0.039),
            LadyFern => Vec3::new(0.166, 0.354, 0.059),
            HartsTongue => Vec3::new(0.106, 0.282, 0.044),
            Maidenhair => Vec3::new(0.157, 0.320, 0.077),
            WoodSorrel => Vec3::new(0.148, 0.322, 0.055),
            RibwortPlantain => Vec3::new(0.124, 0.270, 0.057),
        };
        base * self.shoot.tint
    }

    fn stem(self, mesh: &mut UnderstoryMesh, lobes: usize, end: f32, shade: Vec3) {
        tube(mesh, lobes, self.shoot.length * 0.011, shade, |t| {
            self.axis(t * end)
        });
    }

    fn simple(self, mesh: &mut UnderstoryMesh, lod: UnderstoryLod) {
        let tongue = self.species == UnderstorySpecies::HartsTongue;
        let (length, width) = lod.segments();
        let start = if tongue { 0.23 } else { 0.28 };
        self.stem(mesh, length / 2, start + 0.02, self.color() * 0.66);
        lamina(
            mesh,
            length,
            width,
            self.color(),
            if tongue { 0.22 } else { 0.32 },
            |u, v| {
                let t = start + (1.0 - start) * u;
                let (_, side, up) = self.frame(t);
                let envelope = (PI * u)
                    .sin()
                    .max(0.0)
                    .powf(if tongue { 0.68 } else { 1.12 });
                let w = self.shoot.length * if tongue { 0.118 } else { 0.080 };
                let ripple = if tongue {
                    0.028 * (u * TAU * 4.0 + v).sin() * v.powi(4)
                } else {
                    0.0
                };
                let ridges = if tongue {
                    0.0
                } else {
                    (v * TAU * 1.5).cos() * 0.009
                };
                self.axis(t)
                    + side * (v * w * envelope + 0.001 * v)
                    + up * (self.shoot.length
                        * (ripple + ridges - 0.052 * v * v + self.flutter * v * 0.11)
                        * envelope)
            },
        );
    }

    fn pinnate(self, mesh: &mut UnderstoryMesh, lod: UnderstoryLod) {
        let lady = self.species == UnderstorySpecies::LadyFern;
        let (n, w) = lod.segments();
        self.stem(mesh, n, 1.0, self.color() * Vec3::new(0.92, 0.72, 0.50));
        let count = if lady { 17 } else { 20 };
        for i in 0..count * 2 {
            if (i / 2) % lod.organ_stride() != 0 && i / 2 != count - 1 {
                continue;
            }
            let t = 0.24 + 0.746 * i as f32 / (count * 2 - 1) as f32;
            let sign = if i % 2 == 0 { 1.0 } else { -1.0 };
            let (forward, side, up) = self.frame(t);
            let heading = (side * sign + forward * (0.16 + 0.60 * t)).normalize();
            let cross = up.cross(heading).normalize();
            let shape = (PI * (t - 0.12) / 0.89).sin().max(0.0).powf(0.89);
            let length = self.shoot.length * shape * if lady { 0.22 } else { 0.17 };
            let start = self.axis(t);
            let lateral = |u: f32| {
                start
                    + heading * length * u
                    + forward * length * 0.14 * u * u
                    + up * (length * (0.23 * u - (0.37 - self.flutter * 0.28) * u * u))
            };
            let color = self.color() * (0.89 + 0.17 * (i as f32 * 2.39 + self.shoot.phase).cos());
            if lady {
                tube(mesh, n / 3, length * 0.014, color * 0.64, lateral);
                for k in 0..13 {
                    if (k / 2) % lod.organ_stride() != 0 && k != 12 {
                        continue;
                    }
                    let u = 0.10 + 0.86 * k as f32 / 12.0;
                    let direction = (heading * (0.44 + u * 0.42)
                        + cross * if k % 2 == 0 { 1.0 } else { -1.0 })
                    .normalize();
                    let span = length * (1.09 - u) * 0.30;
                    let base = lateral(u);
                    lamina(mesh, (n / 3).max(3), (w / 2).max(2), color, 0.40, |x, y| {
                        let envelope = (PI * x).sin().max(0.0).powf(0.84);
                        let side = up.cross(direction);
                        base + direction * x * span
                            + side * ((0.31 * envelope + 0.008) * span * y)
                            + up * (span * (0.16 * x - 0.19 * x * x - 0.11 * envelope * y * y))
                    });
                }
            } else {
                lamina(mesh, n, w, color, 0.28, |u, v| {
                    let tip = (1.0 - u).powf(0.63) * (0.53 + 0.47 * (u * PI).sin());
                    let teeth = 1.0 + (u * TAU * 8.0 + sign).sin() * 0.12;
                    let basal_lobe = if v > 0.0 {
                        (-((u - 0.15) / 0.10).powi(2)).exp() * 0.11
                    } else {
                        0.0
                    };
                    lateral(u)
                        + cross * length * v * (0.017 + 0.135 * tip * teeth + basal_lobe)
                        + up * length * (-0.14 * v * v + 0.035 * v * (u * TAU).sin()) * tip
                });
            }
        }
        let (direction, side, up) = self.frame(0.96);
        let tip = self.axis(0.96);
        lamina(mesh, n / 2, w, self.color(), 0.30, |u, v| {
            let envelope = (PI * u).sin().max(0.0);
            tip + self.shoot.length
                * (direction * u * 0.084 + side * v * (0.001 + envelope * 0.016)
                    - up * v * v * envelope * 0.004)
        });
    }

    fn fans(self, mesh: &mut UnderstoryMesh, lod: UnderstoryLod) {
        let maidenhair = self.species == UnderstorySpecies::Maidenhair;
        let (n, w) = lod.segments();
        let fork = if maidenhair { 0.76 } else { 1.0 };
        let stem_color = if maidenhair {
            Vec3::new(0.043, 0.024, 0.021)
        } else {
            self.color() * 0.72
        };
        self.stem(mesh, n, fork, stem_color);
        let origin = self.axis(fork);
        let (forward, side, _) = self.frame(fork);
        let horizontal = (self.shoot.heading + self.breeze * 0.45).normalize_or(self.shoot.heading);
        if maidenhair {
            for sign in [-1.0, 1.0] {
                let arc = |t: f32| {
                    origin
                        + self.shoot.length
                            * (side * sign * 0.53 * (t * 1.75).sin()
                                + horizontal * (0.05 * t + 0.46 * t * t)
                                + Vec3::Y * (0.17 * t - 0.30 * t * t)
                                + self.breeze * t * t * 0.32)
                };
                tube(mesh, n, self.shoot.length * 0.0046, stem_color, arc);
                for i in (0..6).step_by(lod.organ_stride()) {
                    let t = (i as f32 + 0.64) / 6.2;
                    let stem = arc(t);
                    let direction = (horizontal * (0.84 - 0.46 * t)
                        + side * sign * (0.22 + 0.67 * t))
                        .normalize();
                    let pinna_length = self.shoot.length * (0.46 - 0.18 * t);
                    let rachis = |s: f32| {
                        stem + direction * pinna_length * s
                            + Vec3::Y * pinna_length * (0.22 * s - 0.33 * s * s)
                    };
                    tube(mesh, n / 2, pinna_length * 0.010, stem_color, rachis);
                    for j in 0..8 {
                        if (j / 2) % lod.organ_stride() != 0 {
                            continue;
                        }
                        let u = (j as f32 + 0.4) / 8.0;
                        let cross = Vec3::Y.cross(direction) * if j % 2 == 0 { 1.0 } else { -1.0 };
                        let d = (direction * 0.34 + cross).normalize();
                        self.fan(
                            mesh,
                            n / 2,
                            w,
                            rachis(u),
                            d,
                            pinna_length * (0.24 - 0.11 * u),
                            false,
                        );
                    }
                }
            }
        } else {
            for i in 0..3 {
                let direction =
                    Quat::from_axis_angle(Vec3::Y, (i as f32 - 1.0) * 2.07) * horizontal;
                let tip = origin
                    + direction * self.shoot.length * 0.075
                    + forward * self.shoot.length * 0.019;
                tube(mesh, 3, self.shoot.length * 0.005, stem_color, |t| {
                    origin.lerp(tip, t)
                });
                self.fan(mesh, n, w, tip, direction, self.shoot.length * 0.31, true);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn fan(
        self,
        mesh: &mut UnderstoryMesh,
        n: usize,
        w: usize,
        start: Vec3,
        direction: Vec3,
        length: f32,
        heart: bool,
    ) {
        let side = Vec3::Y.cross(direction).normalize();
        let normal = (Vec3::Y - side * self.flutter * 0.8 + direction * 0.12).normalize();
        lamina(
            mesh,
            n,
            w,
            self.color(),
            if heart { 0.40 } else { 0.46 },
            |u, v| {
                let radial = if heart {
                    1.0 - 0.27 * (-v.abs() * 6.0).exp() - 0.20 * v.abs().powi(4)
                } else {
                    0.86 + 0.14 * (v * TAU * 2.0).cos() - 0.12 * v * v
                };
                let wid = if heart {
                    u.powf(0.86) * (1.0 - 0.44 * u.powi(10))
                } else {
                    u
                };
                start
                    + direction * length * radial * u
                    + side * length * v * (wid * 0.52 + 0.012)
                    + normal
                        * length
                        * (0.28 * u - 0.36 * u * u - 0.18 * u * v * v + self.flutter * u * v * 0.43)
            },
        );
    }
}

fn lamina(
    mesh: &mut UnderstoryMesh,
    rows: usize,
    columns: usize,
    color: Vec3,
    transmission: f32,
    sample: impl Fn(f32, f32) -> Vec3,
) {
    let base = mesh.vertices.len() as u32;
    for i in 0..=rows {
        let u = i as f32 / rows as f32;
        for j in 0..=columns {
            let v = j as f32 * 2.0 / columns as f32 - 1.0;
            let da = sample((u + 0.001).min(1.0), v) - sample((u - 0.001).max(0.0), v);
            let db = sample(u, (v + 0.002).min(1.0)) - sample(u, (v - 0.002).max(-1.0));
            let midrib = (-v.abs() * 12.0).exp() * 0.26;
            let veins = (TAU * (u * 9.0 - v.abs() * 0.74)).cos().max(0.0).powi(9) * 0.064;
            let variation = 0.94 + 0.13 * u - 0.15 * v * v + midrib + veins;
            mesh.vertices.push(UnderstoryVertex {
                position: sample(u, v).to_array(),
                normal: db.cross(da).normalize_or(Vec3::Y).to_array(),
                color: (color * variation).to_array(),
                uv: [(v + 1.0) * 0.5, u],
                transmission,
            });
        }
    }
    for i in 0..rows as u32 {
        let stride = columns as u32 + 1;
        for j in 0..columns as u32 {
            let a = base + i * stride + j;
            mesh.indices
                .extend([a, a + 1, a + stride, a + 1, a + stride + 1, a + stride]);
        }
    }
}

fn tube(
    mesh: &mut UnderstoryMesh,
    steps: usize,
    radius: f32,
    color: Vec3,
    center: impl Fn(f32) -> Vec3,
) {
    const SIDES: u32 = 5;
    let steps = steps.max(2);
    let base = mesh.vertices.len() as u32;
    for i in 0..=steps {
        let t = i as f32 / steps as f32;
        let tangent =
            (center((t + 0.01).min(1.0)) - center((t - 0.01).max(0.0))).normalize_or(Vec3::Y);
        let outward = tangent
            .cross(Vec3::new(0.81, 0.11, 0.38))
            .normalize_or(tangent.any_orthonormal_vector());
        let side = tangent.cross(outward);
        for j in 0..SIDES {
            let angle = TAU * j as f32 / SIDES as f32;
            let normal = outward * angle.cos() + side * angle.sin();
            let thickness = radius * (0.17 + 0.83 * (1.0 - t).powf(1.18));
            mesh.vertices.push(UnderstoryVertex {
                position: (center(t) + normal * thickness).to_array(),
                normal: normal.to_array(),
                color: (color * (0.85 + 0.16 * angle.cos() + 0.21 * t)).to_array(),
                uv: [j as f32 / SIDES as f32, t],
                transmission: 0.04,
            });
        }
    }
    for i in 0..steps as u32 {
        for j in 0..SIDES {
            let a = base + i * SIDES + j;
            let b = base + i * SIDES + (j + 1) % SIDES;
            mesh.indices
                .extend([a, b, a + SIDES, b, b + SIDES, a + SIDES]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn understory_lods_are_finite_deterministic_and_increasingly_cheaper() {
        for species in UnderstorySpecies::ALL {
            let plant = UnderstoryPlant::grow(species, 198);
            let near = plant.mesh(UnderstoryLod::Close, UnderstoryWind::default());
            let same = UnderstoryPlant::grow(species, 198)
                .mesh(UnderstoryLod::Close, UnderstoryWind::default());
            let medium = plant.mesh(UnderstoryLod::Medium, UnderstoryWind::default());
            let far = plant.mesh(UnderstoryLod::Far, UnderstoryWind::default());
            assert_eq!(near.vertices, same.vertices);
            assert!(
                near.indices.len() > medium.indices.len()
                    && medium.indices.len() > far.indices.len()
            );
            assert!(
                near.indices
                    .iter()
                    .all(|i| (*i as usize) < near.vertices.len())
            );
            assert!(
                near.vertices
                    .iter()
                    .all(|v| Vec3::from(v.position).is_finite()
                        && (Vec3::from(v.normal).length_squared() - 1.0).abs() < 1e-3)
            );
        }
    }

    #[test]
    fn wind_moves_the_frond_and_preserves_its_crown_anchor() {
        for species in UnderstorySpecies::ALL {
            let plant = UnderstoryPlant::grow(species, 7);
            let still = plant.mesh(UnderstoryLod::Medium, UnderstoryWind::default());
            let windy = plant.mesh(
                UnderstoryLod::Medium,
                UnderstoryWind {
                    velocity_mps: Vec3::new(4.4, 0.35, 1.8),
                    time_s: 0.87,
                    ..Default::default()
                },
            );
            let center = |m: &UnderstoryMesh| {
                m.vertices[..5]
                    .iter()
                    .map(|v| Vec3::from(v.position))
                    .sum::<Vec3>()
                    / 5.0
            };
            assert!(center(&still).distance(center(&windy)) < 1e-6);
            assert_eq!(still.indices, windy.indices);
            assert!(
                still
                    .vertices
                    .iter()
                    .zip(windy.vertices)
                    .any(|(a, b)| Vec3::from(a.position).distance(Vec3::from(b.position)) > 0.002)
            );
        }
    }
}
