// SPDX-License-Identifier: MPL-2.0
//! Deterministic, terrain-embedded outcrops. Local +Y is up, +X is the
//! optional contact face. All five exposed faces share vertices. The
//! underside below -0.74 * height is open and should be buried in soil.
use crate::seed_tree_pcg::{SeedTreeRng, splitmix64};
use bevy_math::{Vec2, Vec3, Vec3Swizzles};
use std::f32::consts::TAU;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WeatheredRock {
    pub seed: u64,
    /// Horizontal clearance radius in metres.
    pub radius: f32,
    /// Maximum height above the base datum in metres.
    pub height: f32,
    /// Even count in 2..=64. Mesh has 10 * subdivisions² triangles.
    pub subdivisions: u8,
    /// Retain an inward contact along +X at the given radius.
    pub pin_front: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RockError {
    InvalidDimensions,
    InvalidSubdivisions,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RockVertex {
    pub position: Vec3,
    pub normal: Vec3,
    /// Local mineral variation in [0,1].
    pub mineral: f32,
    /// Accumulation on upward-facing sheltered ledges in [0,1].
    pub deposition: f32,
}

#[derive(Debug, PartialEq)]
pub struct RockMesh {
    pub vertices: Vec<RockVertex>,
    pub indices: Vec<u32>,
}

fn mix(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}
fn ease(t: f32) -> f32 {
    let t = t.clamp(0., 1.);
    t * t * (3. - 2. * t)
}
fn ramp(a: f32, b: f32, t: f32) -> f32 {
    ease((t - a) / (b - a))
}

fn noise(p: Vec2) -> f32 {
    let ij = p.floor().as_ivec2();
    let u = p - p.floor();
    let point = |x: i32, z: i32| {
        let h = ((ij.x + x) as u64) << 32 | (ij.y + z) as u32 as u64;
        (splitmix64(h) >> 40) as f32 * (1. / 8_388_608.) - 1.
    };
    mix(
        mix(point(0, 0), point(1, 0), ease(u.x)),
        mix(point(0, 1), point(1, 1), ease(u.x)),
        ease(u.y),
    )
}

impl WeatheredRock {
    /// Clip a column by six sloping joints, weather its bedding and
    /// triangulate its exposed sides without a singularity on the roof.
    pub fn build(self) -> Result<RockMesh, RockError> {
        if ![self.radius, self.height]
            .into_iter()
            .all(|v| (0.001..=10000.).contains(&v))
        {
            return Err(RockError::InvalidDimensions);
        }
        let n = self.subdivisions as usize;
        if !(2..=64).contains(&n) || !n.is_multiple_of(2) {
            return Err(RockError::InvalidSubdivisions);
        }
        let mut rng = SeedTreeRng::from_seed(self.seed);
        let mineral = rng.range_f32(0.0, 1.0);
        let phase = rng.next_f32() * TAU;
        let seed = Vec2::splat(rng.next_f32() * 89.);
        let roof = Vec2::from_angle(phase);
        let tilt = rng.range_f32(0.15, 0.31);

        let cuts: [(Vec2, f32, f32); 6] = std::array::from_fn(|i| {
            let a = phase + TAU * i as f32 / 6. + rng.range_f32(-0.19, 0.19);
            (
                Vec2::from_angle(a),
                rng.range_f32(0.68, 0.89),
                rng.range_f32(-0.18, 0.13),
            )
        });
        let mut points = Vec::with_capacity(5 * n * n + 2 * n + 1);
        let roof_count = (n + 1) * (n + 1);
        let mut index = vec![u32::MAX; roof_count + 4 * n * n];
        let mut sample = |x: usize, y: usize, z: usize| {
            // Only the perimeter of a layer below the roof is exposed.
            let key = if y == n {
                x * (n + 1) + z
            } else {
                let perimeter = if z == 0 {
                    x
                } else if x == n {
                    n + z
                } else if z == n {
                    3 * n - x
                } else {
                    4 * n - z
                };
                roof_count + y * 4 * n + perimeter
            };
            let slot = &mut index[key];
            if *slot != u32::MAX {
                return *slot;
            }
            let uv = Vec2::new(x as f32, z as f32) * 2. / n as f32 - Vec2::ONE;
            let t = y as f32 / n as f32;
            let edge = uv.abs().max_element();
            let dir = uv.normalize_or_zero();
            let mut r = 1.0f32;
            for &(axis, width, lean) in &cuts {
                let dot = dir.dot(axis);
                if dot > 0.1 {
                    r = r.min((width + (t - 0.7) * lean) / dot);
                }
            }
            let joints = uv.dot(roof);
            let across = uv.perp_dot(roof);
            // Tilted strata break up the face. Small erosion stays below the
            // survey envelope, preserving the gap at the inward contact patch.
            let field = seed + uv + Vec2::new(t * 0.6, t * 2.9);
            let wear = noise(field * 3.7);
            let strata = (t * 5.3 + joints * 0.27 + 0.12 * wear).fract();
            r -= 0.048 * ramp(0.18, 0., (strata - 0.51).abs()) + 0.045 * wear;
            let shoulder = ramp(0.76, 1., t);
            r -= shoulder * (0.08 + 0.12 * (1. + across));
            if self.pin_front {
                let contact = ramp(0.80, 0.998, dir.x) * ramp(1., 0.88, t);
                r = mix(r, 1., contact);
            }
            let delta = dir * edge * r.clamp(0.36, 1.);
            let p2 = seed + delta;
            let facet = (0.87 + tilt * joints)
                .min(0.98 - across * 0.22)
                .min(1.13 + joints * 0.46 + across * 0.12);
            let bedding = noise(p2 * 2.6) * 0.076 + noise(p2 * 7.4) * 0.027;
            let mut top = (facet + bedding).min(1.);
            if self.pin_front {
                top = mix(top, 0.91, ramp(0.64, 1., dir.x) * edge);
            }
            let level = if t < 0.3 {
                mix(-0.74, 0., t / 0.3)
            } else {
                top * (t - 0.3) / 0.7
            };
            let p = Vec3::new(
                delta.x * self.radius,
                level * self.height,
                delta.y * self.radius,
            );
            *slot = points.len() as u32;
            points.push(p);
            *slot
        };
        let mut indices = Vec::with_capacity(n * n * 30);
        let mut quad = |a, b, c, d| indices.extend_from_slice(&[a, b, c, a, c, d]);
        for i in 0..n {
            for j in 0..n {
                for face in 0..5 {
                    let mut at = |u, v| match face {
                        0 => sample(v, n, u),
                        1 => sample(n, u, v),
                        2 => sample(0, v, u),
                        3 => sample(u, v, n),
                        _ => sample(v, u, 0),
                    };
                    let [a, b, c, d] = [at(i, j), at(i + 1, j), at(i + 1, j + 1), at(i, j + 1)];
                    if (i + j) % 2 == 0 {
                        quad(a, b, c, d);
                    } else {
                        quad(b, c, d, a);
                    }
                }
            }
        }
        let mut normals = vec![Vec3::ZERO; points.len()];
        for tri in indices.chunks_exact(3) {
            let [a, b, c] = [tri[0], tri[1], tri[2]].map(|i| points[i as usize]);
            let n = (b - a).cross(c - a).normalize_or_zero();
            for &i in tri {
                normals[i as usize] += n;
            }
        }
        let vertices = points
            .into_iter()
            .zip(normals)
            .map(|(position, n)| {
                let normal = n.normalize_or(Vec3::Y);
                let q = seed + position.xz() + Vec2::new(0.55 * position.y, position.y);
                let patch = noise(q * 3.45) + 0.53 * noise(q * 11.);
                let deposition = ramp(0.39, 0.96, normal.y * 0.72 + patch * 0.8);
                let mineral = (0.22 + mineral * 0.47 + 0.31 * patch).clamp(0., 1.);
                RockVertex {
                    position,
                    normal,
                    mineral,
                    deposition,
                }
            })
            .collect();
        Ok(RockMesh { vertices, indices })
    }
}
