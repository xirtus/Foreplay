//! Boxes, logs and boards merged into one mesh. The two spare numbers per vertex are material and occlusion.
use crate::volume::Mesh;
use bevy_math::{Quat, Vec3};
use std::f32::consts::{PI, TAU};

/// The browser version's random numbers, so the forest and the cabin come out the same.
#[derive(Debug)]
pub struct Dice(pub u32);
impl Dice {
    pub fn r(&mut self) -> f32 {
        let s = &mut self.0;
        *s ^= *s << 13;
        *s ^= *s >> 17;
        *s ^= *s << 5;
        (*s as f64 / 4294967296.0) as f32
    }
}

#[derive(Debug, Default)]
pub struct Build {
    pub m: Mesh,
}
impl Build {
    fn vert(&mut self, p: Vec3, n: Vec3, kind: f32, ao: f32) -> u32 {
        self.m
            .v
            .extend_from_slice(&[p.x, p.y, p.z, n.x, n.y, n.z, kind, ao]);
        self.m.v.len() as u32 / 8 - 1
    }
    pub fn cuboid(&mut self, c: Vec3, size: Vec3, q: Quat, kind: f32, ao: f32) {
        for (n, u) in [(Vec3::X, Vec3::Y), (Vec3::Y, Vec3::Z), (Vec3::Z, Vec3::X)] {
            for s in [1.0, -1.0] {
                let (n, w) = (n * s, n.cross(u));
                let k = [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)].map(|(a, b)| {
                    let p = (n + u * a * s + w * b) * size * 0.5;
                    self.vert(c + q * p, q * n, kind, ao)
                });
                self.m.i.extend([k[0], k[1], k[2], k[0], k[2], k[3]]);
            }
        }
    }
    /// A tapered round from `a` to `b` with closed ends; `shape` may move each point (metres along, position).
    pub fn round(
        &mut self,
        a: Vec3,
        b: Vec3,
        (ra, rb): (f32, f32),
        seg: usize,
        rows: usize,
        (kind, ao): (f32, f32),
        shape: impl Fn(f32, Vec3) -> Vec3,
    ) {
        let (axis, len) = ((b - a).normalize_or(Vec3::Y), a.distance(b));
        let q = Quat::from_rotation_arc(Vec3::Y, axis);
        let slope = (ra - rb) / len;
        let first = self.m.v.len() as u32 / 8;
        for j in 0..=rows {
            let t = j as f32 / rows as f32;
            let r = ra + (rb - ra) * t;
            for i in 0..=seg {
                let (s, c) = (i as f32 / seg as f32 * TAU).sin_cos();
                let p = shape(t, a + q * Vec3::new(s * r, len * t, c * r));
                self.vert(p, q * Vec3::new(s, slope, c).normalize(), kind, ao);
            }
        }
        let w = seg as u32 + 1;
        for j in 0..rows as u32 {
            for i in 0..seg as u32 {
                let k = first + j * w + i;
                self.m.i.extend([k, k + 1, k + w, k + 1, k + w + 1, k + w]);
            }
        }
        for (end, r, n) in [(a, ra, -Vec3::Y), (b, rb, Vec3::Y)] {
            if r < 1e-4 {
                continue;
            }
            let mid = self.vert(end, q * n, kind, ao);
            for i in 0..=seg {
                let (s, c) = (i as f32 / seg as f32 * TAU).sin_cos();
                let k = self.vert(end + q * Vec3::new(s * r, 0.0, c * r), q * n, kind, ao);
                if i > 0 {
                    self.m.i.extend(if n.y > 0.0 {
                        [mid, k - 1, k]
                    } else {
                        [mid, k, k - 1]
                    });
                }
            }
        }
    }
    pub fn log(&mut self, a: Vec3, b: Vec3, r: f32, kind: f32, ao: f32) {
        self.round(a, b, (r, r), 10, 1, (kind, ao), |_, p| p);
    }
}
/// A leaf-shaped card, bent and slightly cupped; the needles are cut by its shader.
pub fn spray(n: usize) -> Mesh {
    let mut m = Mesh::default();
    for j in 0..=n {
        for i in -1..=1 {
            let (v, x) = (j as f32 / n as f32, i as f32);
            m.v.extend_from_slice(&[
                x,
                v,
                -0.16 * v * v - 0.13 * x.abs() * (0.4 + v),
                0.0,
                0.0,
                1.0,
                0.0,
                0.0,
            ]);
        }
    }
    for j in 0..n as u32 {
        for i in 0..2 {
            let a = j * 3 + i;
            m.i.extend([a, a + 1, a + 3, a + 1, a + 4, a + 3]);
        }
    }
    m
}
/// The shortest way round from one heading to another.
pub fn turn(a: f32) -> f32 {
    (a + PI).rem_euclid(TAU) - PI
}
