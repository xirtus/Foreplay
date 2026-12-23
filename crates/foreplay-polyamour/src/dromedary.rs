// SPDX-License-Identifier: MPL-2.0
//! A dromedary to load, lead and ride: the animal of [`foreplay_fauna::Plan::camel`], with its bones,
//! muscles and coat, and on it a saddle cloth and packs or the saddle of a racer.
//!
//! Metres, Y up, it looks along +Z and stands on y = 0.

pub mod ridden;

use bevy_math::{IVec3, Vec3};
use foreplay_fauna::{Intent, bone};
use ridden::Ridden;

/// What a corner of the mesh belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Part {
    Fur,
    Eye,
    /// Saddle cloth and packs: woven, with cloth coordinates in metres.
    Woven,
    Rope,
    /// Painted wood of a saddle.
    Wood,
}

#[derive(Clone, Debug, Default)]
pub struct Camel {
    pub points: Vec<Vec3>,
    pub normals: Vec<Vec3>,
    /// Linear light. Only fur has its own.
    pub colors: Vec<[f32; 3]>,
    pub uv: Vec<[f32; 2]>,
    pub parts: Vec<Part>,
    pub triangles: Vec<[u32; 3]>,
    /// Where a lead rope is tied under the chin.
    pub chin: Vec3,
    /// Where the next one's rope is tied, at the back of the saddle.
    pub back: Vec3,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CamelSpec {
    /// 0 to 1: where in the stride it is.
    pub stride: f32,
    /// 0 stands still, 1 walks out.
    pub walking: f32,
    pub loaded: bool,
    /// A racer's saddle in front of the hump, no packs. Goes before `loaded`.
    pub racing: bool,
    /// Another number, another coat and size.
    pub seed: u32,
    /// Side of the cells the skin is built from, metres.
    pub cell: f32,
}

impl Default for CamelSpec {
    fn default() -> Self {
        Self {
            stride: 0.0,
            walking: 0.0,
            loaded: true,
            racing: false,
            seed: 1,
            cell: 0.02,
        }
    }
}

/// Metres it goes in one stride.
pub const STRIDE: f32 = 2.3;

fn unit(seed: u32, k: u32) -> f32 {
    let mut v = seed.wrapping_mul(0x9E37_79B9) ^ k.wrapping_mul(0x85EB_CA6B);
    v = (v ^ (v >> 15)).wrapping_mul(0x2C1B_3C6D);
    v = (v ^ (v >> 12)).wrapping_mul(0x297A_2D39);
    (v ^ (v >> 15)) as f32 / u32::MAX as f32
}

fn noise(p: Vec3) -> f32 {
    let (c, f) = (p.floor().as_ivec3(), p - p.floor());
    let f = f * f * (3.0 - 2.0 * f);
    let v = |x, y, z| {
        unit(
            (c.x + x) as u32 ^ ((c.y + y) as u32).wrapping_mul(7919),
            (c.z + z) as u32,
        )
    };
    let m = |a: f32, b: f32, t: f32| a + (b - a) * t;
    let x = |y, z| m(v(0, y, z), v(1, y, z), f.x);
    m(m(x(0, 0), x(1, 0), f.y), m(x(0, 1), x(1, 1), f.y), f.z)
}

/// Builds one camel.
pub fn camel(spec: &CamelSpec) -> Camel {
    let r = Ridden::new(spec);
    let mut c = r.camel.clone();
    if spec.walking <= 0.0 {
        return c;
    }
    // it walks until its stride is where it was asked to be
    let mut w = r.walker(Vec3::ZERO, 0.0);
    let go = Intent::go(1.15 * spec.walking);
    let step = 1.0 / 120.0;
    (0..600).for_each(|_| w.step(step, &go, |_| 0.0));
    for _ in 0..600 {
        let was = w.phase;
        w.step(step, &go, |_| 0.0);
        let to = (spec.stride - was).rem_euclid(1.0);
        if to <= (w.phase - was).rem_euclid(1.0) {
            break;
        }
    }
    let pose = w.pose();
    let on = Vec3::new(w.at.x, 0.0, w.at.z);
    r.posed(&pose, |i, p, n| (c.points[i], c.normals[i]) = (p - on, n));
    let rides =
        |b: usize, p: Vec3| pose.joints[b].1 + pose.joints[b].0 * (p - r.plan.bones[b].head) - on;
    (c.chin, c.back) = (rides(bone::HEAD, c.chin), rides(bone::LOIN, c.back));
    c
}

/// How far a point is outside the camel, at size 1.
type Outside<'a> = &'a (dyn Fn(Vec3) -> f32 + Sync);

/// Saddle cloth, two packs, a girth and a halter.
fn load(c: &mut Camel, trunk: Outside, spec: &CamelSpec) {
    let v = Vec3::new;
    let from = c.points.len();
    // the cloth lies on the back like a second skin, a thumb thick, with a soft edge
    net(
        c,
        v(-0.52, 1.15, -0.68),
        v(0.52, 2.40, 0.56),
        spec.cell,
        &|p| {
            let d = trunk(p);
            let wave =
                0.012 * (p.z * 21.0).sin() * (p.y * 9.0).cos() + 0.010 * (noise(p * 7.0) - 0.5);
            let shell = (d - 0.052 - wave).max(0.022 - 1.9 * spec.cell - d);
            let edge = (1.30 - p.y + 0.03 * (p.z * 5.0).cos()).max((p.z + 0.06).abs() - 0.46);
            shell.max(edge)
        },
    );
    let edge = c.points.len();
    let pack = |p: Vec3, s: f32| {
        // stuffed bags: a box with round corners that bulges and hangs a little askew
        let q = p - v(0.415 * s, 1.50, -0.07 + 0.03 * s);
        let r = v(0.105, 0.235, 0.30)
            + 0.02 * v((q.y * 9.0).cos(), (q.z * 8.0).cos(), (q.y * 7.0).cos());
        let e = q.abs() - r + 0.09;
        e.max(Vec3::ZERO).length() + e.max_element().min(0.0) - 0.09 + 0.016 * noise(p * 11.0)
    };
    for s in [-1.0, 1.0] {
        net(
            c,
            v(0.415 * s - 0.20, 1.17, -0.46),
            v(0.415 * s + 0.20, 1.83, 0.32),
            spec.cell,
            &|p| pack(p, s),
        );
    }
    for i in from..c.points.len() {
        let p = c.points[i];
        // cloth coordinates run along the back and round it
        let round = if i < edge {
            p.x.atan2(p.y - 1.45) * 0.45
        } else {
            p.y
        };
        c.uv.push([p.z + 0.5, round + 1.0]);
        c.parts.push(Part::Woven);
        c.colors.push([0.3, 0.05, 0.04]);
    }
    straps(c, trunk);
}

/// The girth goes round the chest, the halter round the muzzle, both by feeling for the skin.
fn straps(c: &mut Camel, skin: Outside) {
    let v = Vec3::new;
    let round = |mid: Vec3, tilt: f32, far: f32| -> Vec<Vec3> {
        (0..=40)
            .map(|k| {
                let (s, cs) = (k as f32 / 40.0 * std::f32::consts::TAU).sin_cos();
                let d = v(s, cs, -cs * tilt).normalize();
                let mut r = 0.02;
                while r < 0.8 && skin(mid + d * r) < far {
                    r += 0.004;
                }
                mid + d * r
            })
            .collect()
    };
    let head = c.chin - v(0.0, 2.02, 1.80);
    for line in [
        round(v(0.0, 1.45, 0.26), 0.0, 0.012),
        round(v(0.0, 1.55, -0.40), 0.0, 0.012),
        round(head + v(0.0, 2.10, 1.83), -0.2, 0.004),
        round(head + v(0.0, 2.14, 1.60), 0.9, 0.004),
    ] {
        let thick = if line[0].z > 1.0 { 0.007 } else { 0.012 };
        rope(c, &line, thick);
    }
}

/// Adds a rope through some points.
pub fn rope(c: &mut Camel, line: &[Vec3], thick: f32) {
    let base = c.points.len() as u32;
    let mut run = 0.0;
    for (k, p) in line.iter().enumerate() {
        let along =
            (line[(k + 1).min(line.len() - 1)] - line[k.saturating_sub(1)]).normalize_or(Vec3::Z);
        let a = along.any_orthonormal_vector();
        let b = along.cross(a);
        run += p.distance(line[k.saturating_sub(1)]);
        for i in 0..6 {
            let (s, cs) = (i as f32 / 6.0 * std::f32::consts::TAU).sin_cos();
            let n = a * cs + b * s;
            c.points.push(*p + n * thick);
            c.normals.push(n);
            c.colors.push([0.4, 0.3, 0.2]);
            c.uv.push([i as f32 / 6.0 * 0.05, run]);
            c.parts.push(Part::Rope);
        }
    }
    for k in 0..line.len() as u32 - 1 {
        for i in 0..6 {
            let q = |k: u32, i: u32| base + k * 6 + i % 6;
            c.triangles.push([q(k, i), q(k, i + 1), q(k + 1, i)]);
            c.triangles
                .push([q(k, i + 1), q(k + 1, i + 1), q(k + 1, i)]);
        }
    }
}

/// The surface where `far` is 0, as a net with one point in every cell that it crosses.
fn net(c: &mut Camel, lo: Vec3, hi: Vec3, cell: f32, far: &(dyn Fn(Vec3) -> f32 + Sync)) {
    let n = ((hi - lo) / cell).ceil().as_ivec3() + 1;
    let at = |p: IVec3| (p.x + n.x * (p.y + n.y * p.z)) as usize;
    let layer = (n.x * n.y) as usize;
    let mut d = vec![0.0f32; layer * n.z as usize];
    let each = (n.z as usize).div_ceil(
        std::thread::available_parallelism()
            .map_or(1, |v| v.get())
            .min(8),
    );
    std::thread::scope(|s| {
        for (k, part) in d.chunks_mut(each * layer).enumerate() {
            s.spawn(move || {
                for (i, v) in part.iter_mut().enumerate() {
                    let i = (i + k * each * layer) as i32;
                    *v = far(
                        lo + IVec3::new(i % n.x, i / n.x % n.y, i / n.x / n.y).as_vec3() * cell
                    );
                }
            });
        }
    });
    let mut id = vec![u32::MAX; d.len()];
    let corners: [IVec3; 8] =
        std::array::from_fn(|k| IVec3::new(k as i32 & 1, k as i32 >> 1 & 1, k as i32 >> 2));
    for z in 0..n.z - 1 {
        for y in 0..n.y - 1 {
            for x in 0..n.x - 1 {
                let p = IVec3::new(x, y, z);
                let v = corners.map(|k| d[at(p + k)]);
                if v.iter().all(|v| *v > 0.0) || v.iter().all(|v| *v <= 0.0) {
                    continue;
                }
                let (mut sum, mut count) = (Vec3::ZERO, 0.0);
                for a in 0..8usize {
                    for bit in [1usize, 2, 4] {
                        let b = a | bit;
                        if b != a && (v[a] > 0.0) != (v[b] > 0.0) {
                            sum += corners[a]
                                .as_vec3()
                                .lerp(corners[b].as_vec3(), v[a] / (v[a] - v[b]));
                            count += 1.0;
                        }
                    }
                }
                let q = lo + (p.as_vec3() + sum / count) * cell;
                let e = cell * 0.4;
                let g = |a: Vec3| far(q + a * e) - far(q - a * e);
                id[at(p)] = c.points.len() as u32;
                c.points.push(q);
                c.normals
                    .push(Vec3::new(g(Vec3::X), g(Vec3::Y), g(Vec3::Z)).normalize_or(Vec3::Y));
            }
        }
    }
    for z in 1..n.z - 1 {
        for y in 1..n.y - 1 {
            for x in 1..n.x - 1 {
                let p = IVec3::new(x, y, z);
                for (a, b, e) in [
                    (IVec3::Y, IVec3::Z, IVec3::X),
                    (IVec3::Z, IVec3::X, IVec3::Y),
                    (IVec3::X, IVec3::Y, IVec3::Z),
                ] {
                    let (s, t) = (d[at(p)], d[at(p + e)]);
                    if (s > 0.0) == (t > 0.0) {
                        continue;
                    }
                    let q = [p - a - b, p - b, p, p - a].map(|k| id[at(k)]);
                    if q.contains(&u32::MAX) {
                        continue;
                    }
                    let q = if s > 0.0 { [q[3], q[2], q[1], q[0]] } else { q };
                    c.triangles.push([q[0], q[1], q[2]]);
                    c.triangles.push([q[0], q[2], q[3]]);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn it_has_a_camels_measures_and_stands_on_the_ground() {
        for k in 0..4 {
            let c = camel(&CamelSpec {
                stride: k as f32 / 4.0,
                walking: 1.0,
                cell: 0.04,
                ..Default::default()
            });
            let (lo, hi) = c
                .points
                .iter()
                .fold((Vec3::MAX, Vec3::MIN), |(a, b), p| (a.min(*p), b.max(*p)));
            assert!(lo.y.abs() < 0.03, "feet at {}", lo.y);
            // top of the head or the hump 2.1 to 2.6 m, nose to tail about three metres
            assert!(
                (2.1..2.6).contains(&hi.y) && (2.6..3.4).contains(&(hi.z - lo.z)),
                "{lo} {hi}"
            );
            assert!(
                c.triangles
                    .iter()
                    .flatten()
                    .all(|&i| (i as usize) < c.points.len())
            );
            assert!(
                [c.normals.len(), c.colors.len(), c.uv.len(), c.parts.len()]
                    .iter()
                    .all(|&n| n == c.points.len())
            );
        }
    }

    #[test]
    fn the_skin_is_closed_and_faces_out() {
        let c = camel(&CamelSpec {
            loaded: false,
            cell: 0.04,
            ..Default::default()
        });
        // the volume of a closed skin that faces out is positive: a camel weighs about half a ton
        let v: f32 = c
            .triangles
            .iter()
            .map(|t| {
                let [a, b, d] = t.map(|i| c.points[i as usize]);
                a.dot(b.cross(d)) / 6.0
            })
            .sum();
        assert!((0.35..0.75).contains(&v), "{v} m3");
    }
}
