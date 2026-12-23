//! Airbags of a car made of parts: white cloth out of the steering wheel, and out of the dash in
//! front of the passenger. Full in 30 ms, pressed flat where a head goes into it, then the gas
//! leaves through the vents and the cloth hangs down.

use crate::mesh::{Mesh, Vertex, mat};
use bevy_math::{Quat, Vec2, Vec3};
use foreplay_crumple::live::Pattern;
use std::f32::consts::TAU;

/// From the bang until the bag stands (s).
const FILLS: f32 = 0.030;
/// When the gas starts to leave, and how long most of it takes (s).
const HOLDS: f32 = 0.11;
const SINKS: f32 = 0.45;
/// Nothing moves any more after this (s).
pub const LIES: f32 = 4.0;

/// One bag, in the frame of the car.
#[derive(Clone, Copy, Debug)]
pub struct Bag {
    /// Where it comes out, and the way it goes there.
    pub from: Vec3,
    pub out: Vec3,
    /// Half its width, half its height and how deep it is when full (m).
    pub size: Vec3,
}

/// The bags of a car, with its skin's points as they are now (see `Shell::skin`).
#[must_use]
pub fn bags(pat: &Pattern, points: &[Vec3], column: Vec3) -> Vec<Bag> {
    let one = |name: &str, out: Vec3, size: Vec3| {
        let p = pat.parts.iter().find(|p| p.name == name)?;
        let r = &points[p.points.start as usize..p.points.end as usize];
        Some(Bag { from: r.iter().sum::<Vec3>() / r.len().max(1) as f32, out, size })
    };
    let driver = one("driver airbag", -column, Vec3::new(0.32, 0.32, 0.24));
    let passenger = one("front passenger airbag", Vec3::new(0.0, 0.42, -0.90).normalize(), Vec3::new(0.30, 0.34, 0.42));
    driver.into_iter().chain(passenger).collect()
}

/// How full a bag is `t` seconds after the bang, 0 to 1.
#[must_use]
pub fn full(t: f32) -> f32 {
    let up = (t / FILLS).clamp(0.0, 1.0);
    let left = (-(t - HOLDS).max(0.0) / SINKS).exp();
    up * (2.0 - up) * (0.10 + 0.90 * left)
}

impl Bag {
    /// The cloth, `t` seconds after the bang. A `head` in front of it (frame of the car) presses it in.
    #[must_use]
    pub fn mesh(&self, t: f32, head: Option<Vec3>) -> Mesh {
        const ROUND: usize = 72;
        const RINGS: usize = 22;
        let full = full(t);
        let open = (t / FILLS).clamp(0.0, 1.0).sqrt();
        let slack = (1.0 - full) * open;
        let q = Quat::from_rotation_arc(Vec3::Z, self.out);
        // upright, however the bag lies
        let up = (q.inverse() * Vec3::Y).truncate().normalize_or(Vec2::Y);
        let across = Vec2::new(up.y, -up.x);
        let head = head.map(|h| q.inverse() * (h - self.from));
        let cloth = |r: f32, a: f32, front: bool| {
            let (s, c) = a.sin_cos();
            // folds run in from the seam, deeper the slacker the cloth is
            let folds = (a * 11.0 + 1.7 * (a * 3.0).sin()).sin() * 0.6 + (a * 19.0 + 2.0 * (a * 2.0).cos()).sin() * 0.4;
            let crease = folds * r.powi(4) * (0.010 + 0.035 * slack);
            let rim = open * (1.0 - 0.10 * full - 0.14 * slack) + 0.4 * crease;
            let mut p = (across * c * self.size.x + up * s * self.size.y) * r * rim;
            let dome = (1.0 - r * r).max(0.0).powf(0.62);
            let deep = self.size.z * (0.06 * open + 0.94 * full);
            let mut z = if front { deep * (0.42 + 0.58 * dome) } else { deep * 0.42 * (1.0 - dome) };
            z += crease * if front { 1.0 } else { 0.6 };
            if let Some(h) = head.filter(|_| front) {
                // a face is as wide as a hand is long, and the cloth goes round it
                let near = (-(p - h.truncate()).length_squared() / 0.022).exp();
                let room = (h.z - 0.10).max(0.03);
                z = z.min(room + (1.0 - near) * 0.35);
            }
            // empty cloth hangs
            let sag = slack * slack * r;
            p -= up * sag * (0.10 + 0.06 * (1.0 - s));
            z *= 1.0 - 0.35 * sag;
            self.from + q * p.extend(z)
        };
        let mut m = Mesh::default();
        for front in [true, false] {
            let base = m.vertices.len() as u32;
            for i in 0..=RINGS {
                for k in 0..=ROUND {
                    let r = (i as f32 / RINGS as f32).powf(0.8);
                    let a = k as f32 / ROUND as f32 * TAU;
                    let at = cloth(r, a, front);
                    let e = 0.012;
                    let r1 = r.clamp(0.02, 1.0 - e);
                    let n = (cloth(r1 + e, a, front) - cloth(r1 - e, a, front)).cross(cloth(r1, a + e, front) - cloth(r1, a - e, front)).normalize_or(self.out);
                    let n = if front { n } else { -n };
                    m.vertices.push(Vertex { pos: at.to_array(), normal: n.to_array(), uv: [0.0; 2], color: [0.70, 0.69, 0.66, 1.0], mat: mat::METAL, aux: 0.0, wind: 0.88, ao: 0.9 });
                    if i < RINGS && k < ROUND {
                        let p = base + (i * (ROUND + 1) + k) as u32;
                        let o = p + ROUND as u32 + 1;
                        let quad = [p, o, o + 1, p, o + 1, p + 1];
                        m.indices.extend(if front { quad } else { [quad[0], quad[2], quad[1], quad[3], quad[5], quad[4]] });
                    }
                }
            }
        }
        m
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_bag_stands_at_once_gives_way_to_a_head_and_goes_down() {
        let bag = Bag { from: Vec3::ZERO, out: Vec3::NEG_Z, size: Vec3::new(0.32, 0.32, 0.24) };
        let depth = |t: f32, head| bag.mesh(t, head).vertices.iter().map(|v| -v.pos[2]).fold(0.0, f32::max);
        assert!(depth(0.005, None) < 0.6 * depth(0.04, None));
        assert!((0.22..0.27).contains(&depth(0.05, None)));
        assert!(depth(3.0, None) < 0.10);
        let at_the_face = |head: Option<Vec3>| bag.mesh(0.05, head).vertices.iter().filter(|v| v.pos[0].hypot(v.pos[1]) < 0.05).map(|v| -v.pos[2]).fold(0.0, f32::max);
        let near = Vec3::new(0.0, 0.0, -0.22);
        assert!(at_the_face(Some(near)) < 0.15, "{}", at_the_face(Some(near)));
        // its outside faces out: towards the driver in front
        let m = bag.mesh(0.05, None);
        assert!(m.vertices[0].normal[2] < -0.9);
        let [a, b, c] = [0, 1, 2].map(|k| Vec3::from(m.vertices[m.indices[6 * 400 + k] as usize].pos));
        assert!((b - a).cross(c - a).z < 0.0);
        assert!(m.vertices.iter().all(|v| Vec3::from(v.pos).is_finite() && Vec3::from(v.normal).is_finite()));
    }
}
