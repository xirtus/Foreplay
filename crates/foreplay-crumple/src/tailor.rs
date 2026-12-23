// SPDX-License-Identifier: MPL-2.0
//! Coachwork for low fast cars: a skin cast from one signed distance whatever its shape, seats,
//! dials, helms, wheels, legs, and the two shells they stand on, engine ahead of the people or
//! behind them.

use crate::kit::{Bench, Finish, Piece, Tyre, at, blob, boxed, bullet, coil, ellipse, metal, rod, turned};
use crate::rig::Role;
use crate::shape::{Curve, Mesh, ease, path, polygon, rounded};
use crate::vehicle::Matter;
use crate::works::{bead, rim_of, vee_eight};
use bevy_math::{Quat, Vec2, Vec3};
use rayon::prelude::*;
use std::f32::consts::{PI, TAU};

/// The whole outside of a car as one signed distance. It is asked with x behind the nose, the
/// distance from the middle, and the height above the road.
#[derive(Clone, Copy)]
pub(crate) struct Form {
    pub skin: fn(Vec3) -> f32,
    /// Behind the nose: front axle, rear axle and tail.
    pub axle: f32,
    pub rear: f32,
    pub tail: f32,
}

impl Form {
    /// `x` behind the nose, `y` left of the middle, `z` above the road.
    pub fn c(&self, x: f32, y: f32, z: f32) -> Vec3 {
        at(x - self.axle, y, z)
    }

    /// The same place read back: x, distance from the middle, z.
    pub fn r(&self, p: Vec3) -> Vec3 {
        Vec3::new(self.axle - p.z, p.x.abs(), p.y)
    }

    fn far(&self, p: Vec3) -> f32 {
        (self.skin)(self.r(p))
    }

    fn slope(&self, p: Vec3) -> Vec3 {
        let e = 6e-4;
        Vec3::from([Vec3::X, Vec3::Y, Vec3::Z].map(|a| self.far(p + a * e) - self.far(p - a * e))) / (2.0 * e)
    }

    /// Which way the skin faces.
    pub fn out(&self, p: Vec3) -> Vec3 {
        self.slope(p).normalize_or(Vec3::Y)
    }

    /// The first skin met from `o` along `d`, `off` above it.
    fn meet(&self, o: Vec3, d: Vec3, off: f32) -> Vec3 {
        let mut b = 0.0;
        while self.far(o + d * b) > 0.0 && b < 3.0 {
            b += 0.008;
        }
        let mut a = (b - 0.008).max(0.0);
        for _ in 0..22 {
            let m = (a + b) * 0.5;
            if self.far(o + d * m) > 0.0 { a = m } else { b = m }
        }
        let p = o + d * a;
        if off == 0.0 { p } else { p + self.out(p) * off }
    }

    /// The skin seen square from the left, from above, from ahead and from behind.
    pub fn side(&self, x: f32, z: f32, off: f32) -> Vec3 {
        self.meet(self.c(x, 1.25, z), Vec3::NEG_X, off)
    }
    pub fn top(&self, x: f32, y: f32, off: f32) -> Vec3 {
        self.meet(self.c(x, y, 1.65), Vec3::NEG_Y, off)
    }
    pub fn front(&self, y: f32, z: f32, off: f32) -> Vec3 {
        self.meet(self.c(-0.25, y, z), Vec3::NEG_Z, off)
    }
    pub fn back(&self, y: f32, z: f32, off: f32) -> Vec3 {
        self.meet(self.c(self.tail + 0.25, y, z), Vec3::Z, off)
    }

    /// The skin seen from inside, looking out along `d`.
    pub fn from(&self, o: Vec3, d: Vec3) -> Vec3 {
        let (mut a, mut b) = (0.0, 3.0);
        for _ in 0..24 {
            let m = (a + b) * 0.5;
            if self.far(o + d * m) < 0.0 { a = m } else { b = m }
        }
        o + d * a
    }

    /// The nearest place at least `deep` under the skin.
    pub fn tuck(&self, mut p: Vec3, deep: f32) -> Vec3 {
        for _ in 0..60 {
            let d = self.far(p) + deep;
            if d <= 1e-4 {
                break;
            }
            let mut g = self.slope(p);
            if p.x.abs() < 1e-4 {
                g.x = 0.0;
            }
            p -= g * (d * 0.8 / g.length_squared().max(0.2));
        }
        p
    }

    fn settle(&self, mut p: Vec3, n: usize) -> Vec3 {
        for _ in 0..n {
            let g = self.slope(p);
            p -= g * (self.far(p) / g.length_squared().max(0.1)).clamp(-0.01, 0.01);
        }
        p
    }

    /// The left half of the skin above `low`, in even cells whatever its shape: every cell of a
    /// grid that the skin passes through gets one point, which is then drawn onto it.
    pub fn half(&self, cell: f32, low: f32, high: f32, wide: f32) -> Mesh {
        const B: usize = 8;
        let lo = Vec3::new(-2.5 * cell, low - 2.0 * cell, self.axle - self.tail - 0.06);
        let hi = Vec3::new(wide + 0.03, high + 0.03, self.axle + 0.06);
        let blocks = ((hi - lo) / (cell * B as f32)).ceil().as_uvec3().to_array().map(|k| k as usize);
        let n = blocks.map(|k| k * B + 1);
        let id = move |i: usize, j: usize, k: usize| (i * n[1] + j) * n[2] + k;
        let place = |i: usize, j: usize, k: usize| lo + Vec3::new(i as f32, j as f32, k as f32) * cell;
        let mut d = vec![1.0f32; n[0] * n[1] * n[2]];
        let reach = cell * B as f32 * 0.5 * 3f32.sqrt() * 2.4;
        let full: Vec<(usize, usize, usize)> = (0..blocks[0]).flat_map(|i| (0..blocks[1]).flat_map(move |j| (0..blocks[2]).map(move |k| (i, j, k)))).collect();
        let near: Vec<_> = full.into_par_iter().map(|(i, j, k)| {
            let mid = self.far(place(i * B, j * B, k * B) + Vec3::splat(cell * B as f32 * 0.5));
            let mut v = vec![];
            if mid.abs() < reach {
                for a in 0..=B {
                    for b in 0..=B {
                        for c in 0..=B {
                            v.push(self.far(place(i * B + a, j * B + b, k * B + c)));
                        }
                    }
                }
            }
            (i, j, k, mid, v)
        }).collect();
        // plain blocks first: a shared face belongs to the block that was looked at closely
        for (i, j, k, mid, v) in near.iter().filter(|n| n.4.is_empty()).chain(near.iter().filter(|n| !n.4.is_empty())) {
            for a in 0..=B {
                for b in 0..=B {
                    for c in 0..=B {
                        d[id(i * B + a, j * B + b, k * B + c)] = v.get((a * (B + 1) + b) * (B + 1) + c).copied().unwrap_or(*mid);
                    }
                }
            }
        }
        let mut point = vec![u32::MAX; d.len()];
        let mut m = Mesh::default();
        for (i, j, k, _, _) in near.iter().filter(|n| !n.4.is_empty()) {
            for a in i * B..(i + 1) * B {
                for b in j * B..(j + 1) * B {
                    for c in k * B..(k + 1) * B {
                        let v: [f32; 8] = std::array::from_fn(|q| d[id(a + (q & 1), b + (q >> 1 & 1), c + (q >> 2))]);
                        let inside = v.iter().filter(|x| **x < 0.0).count();
                        if inside == 0 || inside == 8 {
                            continue;
                        }
                        let (mut sum, mut count) = (Vec3::ZERO, 0.0);
                        for (s, t) in [(0, 1), (2, 3), (4, 5), (6, 7), (0, 2), (1, 3), (4, 6), (5, 7), (0, 4), (1, 5), (2, 6), (3, 7)] {
                            if (v[s] < 0.0) != (v[t] < 0.0) {
                                let corner = |q: usize| Vec3::new((q & 1) as f32, (q >> 1 & 1) as f32, (q >> 2) as f32);
                                sum += corner(s).lerp(corner(t), v[s] / (v[s] - v[t]));
                                count += 1.0;
                            }
                        }
                        point[id(a, b, c)] = m.points.len() as u32;
                        m.points.push(place(a, b, c) + sum / count * cell);
                    }
                }
            }
        }
        for a in 1..n[0] - 1 {
            for b in 1..n[1] - 1 {
                for c in 1..n[2] - 1 {
                    let here = d[id(a, b, c)] < 0.0;
                    for (there, q) in [
                        (d[id(a + 1, b, c)], [(a, b - 1, c - 1), (a, b, c - 1), (a, b, c), (a, b - 1, c)]),
                        (d[id(a, b + 1, c)], [(a - 1, b, c - 1), (a - 1, b, c), (a, b, c), (a, b, c - 1)]),
                        (d[id(a, b, c + 1)], [(a - 1, b - 1, c), (a, b - 1, c), (a, b, c), (a - 1, b, c)]),
                    ] {
                        if here == (there < 0.0) {
                            continue;
                        }
                        let mut q = q.map(|(i, j, k)| point[id(i, j, k)]);
                        if q.contains(&u32::MAX) {
                            continue;
                        }
                        if !here {
                            q.reverse();
                        }
                        let l = |i: usize, k: usize| m.points[q[i] as usize].distance_squared(m.points[q[k] as usize]);
                        if l(0, 2) <= l(1, 3) {
                            m.tris.extend([[q[0], q[1], q[2]], [q[0], q[2], q[3]]]);
                        } else {
                            m.tris.extend([[q[0], q[1], q[3]], [q[1], q[2], q[3]]]);
                        }
                    }
                }
            }
        }
        let mut m = m.tidy();
        m.points.par_iter_mut().for_each(|p| *p = self.settle(*p, 4));
        // even the points out along the skin
        let mut next = vec![(Vec3::ZERO, 0.0f32); m.points.len()];
        let mut rim = vec![false; m.points.len()];
        for [a, b] in m.edges() {
            rim[a as usize] = true;
            rim[b as usize] = true;
        }
        for _ in 0..5 {
            next.fill((Vec3::ZERO, 0.0));
            for t in &m.tris {
                for k in 0..3 {
                    let e = &mut next[t[k] as usize];
                    e.0 += m.points[t[(k + 1) % 3] as usize] + m.points[t[(k + 2) % 3] as usize];
                    e.1 += 2.0;
                }
            }
            m.points.par_iter_mut().zip(&next).zip(&rim).for_each(|((p, (s, w)), rim)| {
                if !rim {
                    *p = self.settle(p.lerp(*s / *w, 0.6), 2);
                }
            });
        }
        let mut m = m.keep(|p| -p.x).keep(|p| low - p.y);
        for p in &mut m.points {
            if p.x.abs() < 2e-4 {
                p.x = 0.0;
            }
        }
        m.weld(2e-5)
    }
}

pub(crate) fn smin(a: f32, b: f32, r: f32) -> f32 {
    -crate::works::smooth_max(-a, -b, r)
}

/// Distance to a rounded box given by its low and high corner.
pub(crate) fn square(a: f32, b: f32, lo: [f32; 2], hi: [f32; 2], round: f32) -> f32 {
    rounded(Vec2::new(a - 0.5 * (lo[0] + hi[0]), b - 0.5 * (lo[1] + hi[1])), Vec2::new(0.5 * (hi[0] - lo[0]), 0.5 * (hi[1] - lo[1])), round)
}

/// Distance to an outline of up to 24 corners.
pub(crate) fn poly(a: f32, b: f32, v: &[[f32; 2]], round: f32) -> f32 {
    let mut k = [Vec2::ZERO; 24];
    for (a, b) in k.iter_mut().zip(v) {
        *a = Vec2::from(*b);
    }
    polygon(Vec2::new(a, b), &k[..v.len()], round)
}

pub(crate) fn mild() -> Matter { metal(1.9e8, 3.2e8, 0.75) }
pub(crate) fn hot() -> Matter { metal(2.8e8, 4.2e8, 0.52) }
pub(crate) fn alloy() -> Matter { Matter { density: 2700.0, young: 7.0e10, poisson: 0.33, rate_c: 0.0, ..metal(1.3e8, 2.4e8, 0.35) } }
/// Stainless: stiffer to work than mild sheet, and stretches further.
pub(crate) fn stainless() -> Matter { metal(2.6e8, 6.2e8, 0.85) }
pub(crate) fn plastic() -> Matter { Matter { density: 1050.0, young: 1.6e9, poisson: 0.4, yield_curve: vec![[0.0, 2.4e7], [0.5, 3.8e7]], fail_strain: 0.85, ..metal(1.0, 1.0, 1.0) } }
/// Glass mat in resin: springs back until it cracks.
pub(crate) fn grp() -> Matter { Matter { density: 1700.0, young: 9.0e9, poisson: 0.32, yield_curve: vec![[0.0, 9.0e7], [0.02, 9.5e7]], fail_strain: 0.025, ..metal(1.0, 1.0, 1.0) } }
/// Carbon cloth in resin: stiff, strong, and then it splinters.
pub(crate) fn carbon() -> Matter { Matter { density: 1550.0, young: 5.5e10, poisson: 0.12, yield_curve: vec![[0.0, 4.6e8], [0.01, 4.8e8]], fail_strain: 0.018, ..metal(1.0, 1.0, 1.0) } }

/// Fold every edge but the one down the middle.
pub(crate) fn fold(m: Mesh, r: f32, d: f32) -> Mesh {
    m.hem(r, d, |p| p.x.abs() > 1e-4)
}

/// A pane in its rubber.
#[allow(clippy::too_many_arguments)]
pub(crate) fn glaze(b: &mut Bench, n: &str, m: Mesh, on: &str, mm: f32, kg: f32, of: &Matter, trim: (Finish, f32)) {
    let rim = rim_of(&m, 300);
    b.sheet(n, m.offset(-0.004), if mm > 5.5 { Finish::Glass } else { Finish::Pane }, mm, kg, of);
    b.rides(&format!("{n} seal"), bead(&rim, trim.1, trim.1 * 0.8, true), trim.0, 0.4, on);
}

/// Slats across an opening, each a leaning strip; `f` gives the skin from place along and across.
pub(crate) fn slats(n: usize, lean: f32, f: impl Fn(f32, f32) -> Vec3, up: Vec3) -> Mesh {
    let mut m = Mesh::default();
    for i in 0..n {
        let (a, z) = ((i as f32 + 0.12) / n as f32, (i as f32 + 0.88) / n as f32);
        m.add(&Mesh::grid(6, 60, |s, t| f(a + (z - a) * s, t) + up * (lean * (s - 0.5))).thick(0.0016));
    }
    m
}

/// How the padding of a seat is sewn.
#[derive(Clone, Copy, PartialEq)]
pub(crate) enum Sewn {
    Across,
    Along,
    Quilt,
}

/// What is above the shoulders of a seat.
#[derive(Clone, Copy, PartialEq)]
pub(crate) enum Rest {
    None,
    /// In one with the back.
    Whole,
    OnPosts,
}

/// A bucket seat: where the front of its cushion is, how wide and tall it is.
#[derive(Clone, Copy)]
pub(crate) struct Bucket {
    pub front: Vec3,
    pub wide: f32,
    pub tall: f32,
    /// How far the back leans, metres at the shoulders.
    pub lean: f32,
    pub sewn: Sewn,
    pub rest: Rest,
    /// How much the edges stand up round the person.
    pub hug: f32,
    pub kg: f32,
}

pub(crate) fn bucket(b: &mut Bench, s: &Bucket, floor: f32) {
    bucket_in(b, s, floor, None);
}

/// The same seat with padding of the car's own, in place of the sewn one.
pub(crate) fn bucket_in(b: &mut Bench, s: &Bucket, floor: f32, own: Option<Mesh>) {
    let k = s.tall / 0.55;
    let mut line = vec![[0.0, -0.075], [0.004, -0.020], [0.040, 0.008], [0.180, -0.004], [0.340, -0.028], [0.440, -0.008]];
    line.extend([[0.18f32, 0.08f32], [0.44, 0.24], [0.78, 0.42], [0.92, 0.50]].map(|[a, h]| [0.455 + s.lean * a, h * k]));
    if s.rest == Rest::Whole {
        line.extend([[1.05f32, 0.60f32], [1.14, 0.70], [1.24, 0.735], [1.36, 0.715]].map(|[a, h]| [0.455 + s.lean * a, h * k]));
    } else {
        line.extend([[1.02f32, 0.545f32], [1.16, 0.560], [1.28, 0.535]].map(|[a, h]| [0.455 + s.lean * a, h * k]));
    }
    let spine = Curve::new(&line);
    let len = spine.len();
    let neck = if s.rest == Rest::Whole { 0.80 } else { 2.0 };
    let shape = |t: f32, q: f32| {
        let u = len * t;
        let ([x0, z0], [x1, z1], [x, z]) = (spine.at((u - 0.004).max(0.0)), spine.at((u + 0.004).min(len)), spine.at(u));
        let d = Vec2::new(x1 - x0, z1 - z0).normalize_or_zero();
        let wide = s.wide * (1.0 - 0.06 * ease(0.45, 0.75, t) - 0.48 * ease(neck - 0.03, neck + 0.05, t) - 0.10 * ease(0.93, 1.0, t));
        let mid = ease(0.66, 0.58, q.abs()) * ease(0.05, 0.10, t) * ease(neck.min(0.94), neck.min(0.94) - 0.05, t);
        let sewn = match s.sewn {
            Sewn::Across => 0.0060 * (u * PI / 0.055).sin().abs().sqrt(),
            Sewn::Along => 0.0055 * (q * wide * PI / 0.040).cos().abs().sqrt(),
            Sewn::Quilt => {
                let (p, r) = ((u + q * wide) / 0.062, (u - q * wide) / 0.062);
                0.0080 * ((p * PI).sin().abs() * (r * PI).sin().abs()).powf(0.40)
            }
        };
        let seam = -0.007 * (1.0 - ease(0.0, 0.035, (q.abs() - 0.655).abs())) * ease(0.03, 0.08, t);
        let roll = s.hug * ease(0.56, 0.86, q.abs()) * ease(neck, neck - 0.10, t) * ease(0.02, 0.14, t);
        let edge = 0.075 * (1.0 - (1.0 - q.abs().powf(6.0)).max(0.0).sqrt());
        (Vec2::new(x, z) + Vec2::new(-d.y, d.x) * (roll + sewn * mid + seam - edge), wide * q)
    };
    let c = |x: f32, y: f32, z: f32| s.front + Vec3::new(y, z, -x);
    let pad = Mesh::grid(210, 90, |t, q| { let (p, y) = shape(t, q * 2.0 - 1.0); c(p.x, y, p.y) });
    let low = floor + 0.02 - s.front.y;
    let shell = Mesh::grid(60, 30, |t, q| {
        let (p, y) = shape(0.02 + 0.97 * t, (q * 2.0 - 1.0) * 0.985);
        c(p.x + 0.085 * ease(0.30, 0.55, t), y, (p.y - 0.105 * ease(0.60, 0.30, t)).max(low))
    }).flipped();
    b.lump("seat ~", own.unwrap_or(pad), Finish::Leather, s.kg * 0.6, "seat ~");
    b.lump("seat shell ~", shell, Finish::Black, s.kg * 0.4, "seat ~");
    if s.rest == Rest::OnPosts {
        let top = c(0.455 + s.lean * 1.16, 0.0, 0.585 * k);
        let rest = Mesh::grid(24, 44, |a, t| {
            let (sa, ca) = ((a * PI).sin().max(0.0), (a * PI).cos());
            let (p, q) = (t * TAU).sin_cos();
            let e = |v: f32, n: f32| v.signum() * v.abs().powf(n);
            top + Vec3::new(0.128 * e(q, 0.5) * sa.powf(0.4), 0.062 + 0.060 * e(ca, 0.6), 0.038 * e(p, 0.7) * sa.powf(0.4))
        });
        b.inner("head rest ~", rest, Finish::Leather, 1.2, "seat ~");
        b.inner("head rest post ~", rod(top - Vec3::Y * 0.08, top + Vec3::Y * 0.03, 0.007), Finish::Chrome, 0.3, "seat ~");
    }
    let run = |y: f32| boxed(Vec3::new(s.front.x + y, floor + 0.014, s.front.z - 0.23), [0.013, 0.012, 0.20], 0.004);
    b.inner("seat runner ~", run(s.wide * 0.72).with(&run(-s.wide * 0.72)), Finish::Steel, 1.5, "seat ~");
    // belt: buckle by the tunnel, strap up over the shoulder
    let buckle = c(0.43, -s.wide - 0.030, -0.02);
    b.inner("belt buckle ~", boxed(buckle, [0.010, 0.040, 0.018], 0.006).with(&rod(buckle - Vec3::Y * 0.03, Vec3::new(buckle.x, floor + 0.02, buckle.z - 0.03), 0.006)), Finish::Black, 0.4, "seat ~");
}

/// One round dial: rim, face, marks and needle.
pub(crate) struct Dial {
    pub at: Vec3,
    pub r: f32,
    /// How far round the needle stands, 0 to 1.
    pub reads: f32,
}

pub(crate) fn dials(b: &mut Bench, name: &str, list: &[Dial], toward: Vec3, rim: Finish, deep: f32, on: &str) {
    let (mut rims, mut faces, mut marks, mut hands) = (Mesh::default(), Mesh::default(), Mesh::default(), Mesh::default());
    let side = toward.cross(Vec3::Y).normalize();
    let up = side.cross(toward);
    for d in list {
        let (k, q) = (d.at, d.r);
        rims.add(&turned(k - toward * deep, toward, &[[0.0, q * 1.02], [deep + 0.004, q * 1.02], [deep + 0.008, q], [deep + 0.006, q * 0.93], [deep, q * 0.90]], 56));
        faces.add(&turned(k, toward, &[[0.0, q * 0.92], [0.0, 0.0]], 56));
        let ray = |a: f32| { let (s, c) = ((a - 0.5) * 4.7).sin_cos(); side * -s + up * c };
        let n = if q > 0.035 { 25 } else { 9 };
        for i in 0..n {
            let e = ray(i as f32 / (n - 1) as f32);
            let long = if i % 4 == 0 { 0.17 } else { 0.09 };
            let w = toward.cross(e) * q * if i % 4 == 0 { 0.022 } else { 0.013 };
            let (p, o) = (k + toward * 0.0008 + e * q * (0.84 - long), k + toward * 0.0008 + e * q * 0.84);
            marks.add(&Mesh { points: vec![p - w, p + w, o + w, o - w], tris: vec![[0, 2, 1], [0, 3, 2]] });
        }
        let e = ray(d.reads);
        hands.add(&rod(k + toward * 0.002 - e * q * 0.12, k + toward * 0.002 + e * q * 0.70, (q * 0.022).max(0.0007))).add(&turned(k, toward, &[[0.0, q * 0.10], [0.004, q * 0.09], [0.004, 0.0]], 20));
    }
    b.rides(&format!("{name} rims"), rims, rim, 0.3, on);
    b.rides(name, faces, Finish::Dial, 0.9, on);
    b.rides(&format!("{name} marks"), marks, Finish::White, 0.02, on);
    b.rides(&format!("{name} hands"), hands, Finish::Red, 0.03, on);
}

/// A steering wheel: middle, axis toward the driver, radius, half the thickness of its rim,
/// spokes as angles from straight down, and how the spokes are cut.
pub(crate) struct Helm<'a> {
    pub at: Vec3,
    pub axis: Vec3,
    pub r: f32,
    pub grip: f32,
    pub spokes: &'a [f32],
    pub broad: f32,
    pub slot: bool,
    /// How much the bottom of the rim is cut off.
    pub flat: f32,
    pub rim: Finish,
    pub arms: Finish,
    /// Radius of the pad in the middle.
    pub pad: f32,
}

/// The column goes on to `foot` at the bulkhead and `toe` at the rack.
pub(crate) fn helm(b: &mut Bench, h: &Helm, foot: Vec3, toe: Vec3) {
    let (m, axis) = (h.at, h.axis.normalize());
    let down = (Vec3::NEG_Y - axis * axis.dot(Vec3::NEG_Y)).normalize();
    let out = axis.cross(down).normalize();
    let ray = |a: f32| down * a.cos() + out * a.sin();
    let edge = |a: f32| h.r * (1.0 - h.flat * ease(0.95, 0.35, a.abs()) * (1.0 - 0.35 * a * a).max(0.0));
    let ring: Vec<Vec3> = (0..140).map(|i| { let a = (i as f32 / 140.0 - 0.5) * TAU; m + ray(a) * edge(a) }).collect();
    b.lump("steering wheel", Mesh::sweep(&ring, &ellipse(h.grip, h.grip * 1.08, 18), true, true, |_| axis, |_| 1.0), h.rim, 1.4, "steering wheel");
    let mut arms = Mesh::default();
    for a in h.spokes {
        let (d, end) = (ray(*a), edge(*a));
        let w = axis.cross(d).normalize();
        arms.add(&Mesh::grid(44, 14, |s, t| {
            let k = h.pad * 0.6 + (end - h.pad * 0.6) * s;
            m - axis * (0.030 * (1.0 - s).powf(1.3)) + d * k + w * ((t * 2.0 - 1.0) * h.broad * (1.0 - 0.30 * (s * PI).sin()))
        }).drop(|p| {
            if !h.slot { return 1.0; }
            let (k, v) = ((p - m).dot(d), (p - m).dot(w));
            ((k - 0.56 * (h.pad + end)).abs() - 0.30 * (end - h.pad)).max(v.abs() - h.broad * 0.34)
        }).thick(0.004));
    }
    b.inner("steering wheel spokes", arms, h.arms, 0.9, "steering wheel");
    b.inner("horn pad", turned(m - axis * 0.050, axis, &[[0.0, 0.0], [0.0, h.pad * 0.9], [0.020, h.pad], [0.034, h.pad * 0.93], [0.040, h.pad * 0.6], [0.042, 0.0]], 48), Finish::Black, 0.6, "steering wheel");
    let stalk = |s: f32| rod(m - axis * 0.10 + out * s * 0.03, m - axis * 0.075 + out * s * 0.155, 0.0055);
    b.lump("steering column", rod(m - axis * 0.045, foot, 0.026).with(&rod(foot, toe, 0.011)).with(&stalk(1.0)).with(&stalk(-1.0)), Finish::Black, 5.5, "steering wheel");
}

/// `n` pedals hung from the bulkhead, the last to the left; `at` is the middle of the first pad.
pub(crate) fn pedals(b: &mut Bench, at: Vec3, n: usize, step: f32, on: &str) {
    let mut m = Mesh::default();
    for i in 0..n {
        let p = at + Vec3::X * step * i as f32;
        let tall = if i == 0 { 0.075 } else { 0.030 };
        m.add(&boxed(Vec3::ZERO, [0.026, tall, 0.005], 0.004).turned(Quat::from_rotation_x(-0.45)).moved(p));
        for k in -2..=2 {
            m.add(&boxed(Vec3::new(0.0, tall * 0.33 * k as f32, 0.0), [0.022, 0.0025, 0.007], 0.002).turned(Quat::from_rotation_x(-0.45)).moved(p));
        }
        m.add(&rod(p, p + Vec3::new(0.0, 0.215, 0.075), 0.006));
    }
    b.rides("pedals", m, Finish::Black, 2.4, on);
}

/// Gear stick with its boot and knob, standing at `foot`.
pub(crate) fn stick(b: &mut Bench, foot: Vec3, tall: f32, knob: (f32, Finish), boot: bool, on: &str) {
    let top = foot + Vec3::new(0.0, tall, -0.012);
    if boot {
        b.rides("gear boot", Mesh::grid(40, 48, |a, t| {
            let (s, c) = (t * TAU).sin_cos();
            let e = |v: f32| v.signum() * v.abs().powf(0.6);
            let r = 0.052 * (1.0 - a).powf(1.5) + 0.008 + 0.0022 * (a * 34.0).sin() * (1.0 - a);
            foot.lerp(top, 0.62 * a) + Vec3::new(e(c) * r, 0.0, e(s) * r * 1.2)
        }).flipped(), Finish::Leather, 0.2, on);
    }
    b.rides("gear lever", rod(foot, top, 0.0055), Finish::Chrome, 0.5, on);
    b.rides("gear knob", blob(Vec3::new(knob.0, knob.0 * 1.12, knob.0)).moved(top + Vec3::Y * knob.0 * 0.8), knob.1, 0.15, on);
}

/// Two wiper arms lying on the screen: pairs of pivot and tip as (y, along the screen from its
/// foot) read through `on`.
pub(crate) fn wipers(b: &mut Bench, sweep: &[[[f32; 2]; 2]], on: impl Fn(f32, f32) -> Vec3, ride: &str) {
    let mut w = Mesh::default();
    for [p, q] in sweep {
        let (a, z) = (on(p[0], p[1]), on(q[0], q[1]));
        let mid = |t: f32| on(p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t);
        w.add(&Mesh::tube(&path(&[a + Vec3::Y * 0.010, mid(0.25) + Vec3::Y * 0.020, mid(0.50) + Vec3::Y * 0.014], 0.01), 0.0045, 10));
        w.add(&turned(a - Vec3::Y * 0.012, Vec3::Y, &[[0.0, 0.013], [0.020, 0.012], [0.026, 0.008], [0.027, 0.0]], 20));
        w.add(&Mesh::tube(&(0..=24).map(|i| mid(0.08 + 0.94 * i as f32 / 24.0) + Vec3::Y * 0.004).collect::<Vec<_>>(), 0.0042, 8));
        let _ = z;
    }
    b.rides("wipers", w, Finish::Black, 1.1, ride);
}

/// A round lamp let into the body: bowl, bulb, ring and glass, looking along `d`.
pub(crate) fn round_lamp(b: &mut Bench, name: &str, p: Vec3, d: Vec3, r: f32, ring: Finish, on: &str) {
    b.rides(&format!("{name} bowl ~"), turned(p - d * 0.062, d, &[[0.0, 0.0], [0.004, r * 0.30], [0.022, r * 0.66], [0.046, r * 0.90], [0.060, r * 0.97]], 60).flipped(), Finish::Mirror, 0.3, on);
    b.rides(&format!("{name} bulb ~"), turned(p - d * 0.058, d, &[[0.0, 0.010], [0.022, 0.010], [0.028, 0.006], [0.029, 0.0]], 20), Finish::White, 0.05, on);
    let q = Quat::from_rotation_arc(Vec3::X, d);
    b.rides(&format!("{name} glass ~"), Mesh::grid(24, 90, |a, t| {
        let (s, c) = (t * TAU).sin_cos();
        let k = r * 0.97 * a;
        p + q * Vec3::new(0.012 * (1.0 - a * a) - 0.0012 * ((k * c * 420.0).sin() * 0.5 + 0.5) * ease(1.0, 0.9, a), k * c, k * s)
    }), Finish::LampGlass, 0.5, on);
    b.rides(&format!("{name} ring ~"), turned(p - d * 0.006, d, &[[0.0, r * 1.09], [0.008, r * 1.08], [0.012, r * 1.02], [0.009, r * 0.965], [0.0, r * 0.955]], 72), ring, 0.2, on);
}

/// The barrel every wheel here shares: `r` is where the bead sits, `half` half the width.
pub(crate) fn barrel(r: f32, half: f32) -> Mesh {
    let v = [
        [1.00, 0.0095], [1.04, 0.0125], [1.03, 0.0155], [0.98, 0.0165], [0.93, 0.0130], [0.90, 0.0050], [0.85, -0.0020], [0.62, -0.0050], [0.50, -0.0110], [0.40, -0.0220], [0.28, -0.0260],
        [-0.36, -0.0260], [-0.50, -0.0130], [-0.64, -0.0045], [-0.90, -0.0020], [-0.93, 0.0060], [-0.96, 0.0140], [-1.00, 0.0165], [-1.04, 0.0145], [-1.03, 0.0105],
        [-0.92, -0.0050], [-0.66, -0.0075], [-0.52, -0.0160], [-0.38, -0.0290], [0.28, -0.0290], [0.44, -0.0250], [0.52, -0.0150], [0.62, -0.0080], [0.90, -0.0050], [1.00, 0.0095],
    ];
    Mesh::lathe(&v.map(|p: [f32; 2]| Vec2::new(p[0] * half, r + p[1])), 160)
}

/// The face of a cast or pressed wheel: `line` runs from the middle to the rim as (out, radius),
/// and `hole` is negative where it is open, asked with radius and the way round in radians.
pub(crate) fn dish(line: &[[f32; 2]], thick: f32, hole: impl Fn(f32, f32) -> f32) -> Mesh {
    let l = Curve::new(line);
    let (len, n) = (l.len(), 360);
    let mut m = Mesh::grid(54, n, |s, t| {
        let [x, r] = l.at(len * s);
        let (sin, cos) = (t * TAU).sin_cos();
        Vec3::new(x, r * cos, r * sin)
    });
    m = m.drop(|p| { let r = Vec2::new(p.y, p.z).length(); hole(r, p.z.atan2(p.y)) });
    m.hem(0.003, thick, |p| Vec2::new(p.y, p.z).length() > 0.02 && p.z.abs() + (p.y.min(0.0)).abs() > 1e-4)
}


/// `n` nuts and a cap: how far out they stand, the circle they stand on, and the cap's size.
pub(crate) fn lugs(n: usize, x: f32, on: f32, cap: f32) -> Mesh {
    let mut m = turned(Vec3::X * x, Vec3::X, &[[-0.02, cap], [0.010, cap], [0.016, cap * 0.92], [0.019, cap * 0.7], [0.020, 0.0]], 48);
    for i in 0..n {
        let (s, c) = (i as f32 / n as f32 * TAU).sin_cos();
        m.add(&turned(Vec3::new(x - 0.004, on * c, on * s), Vec3::X, &[[0.0, 0.0115], [0.016, 0.0110], [0.022, 0.0080], [0.024, 0.0]], 6));
    }
    m
}

/// What stands on one corner of an axle.
pub(crate) struct Leg<'a> {
    pub axle: &'a str,
    /// Middle of the wheel.
    pub hub: Vec3,
    /// Where the arms are hung: distance from the middle, heights of upper and lower, half the
    /// space between their feet.
    pub inner: f32,
    pub high: f32,
    pub low: f32,
    pub span: f32,
    pub disc: f32,
    pub spring: Vec3,
    pub kg: f32,
}

/// Two wishbones, upright, disc, caliper, coil and damper as the lump "`axle` ~ corner".
pub(crate) fn wishbones(b: &mut Bench, l: &Leg) {
    let (axle, hub, g) = (l.axle, l.hub - Vec3::X * 0.075, format!("{} ~ corner", l.axle));
    let (up, lo) = (hub + Vec3::new(-0.030, 0.115, 0.0), hub + Vec3::new(-0.022, -0.115, 0.0));
    for (n, z, tip, w, m) in [("upper", l.high, up, 0.012f32, 2.2), ("lower", l.low, lo, 0.016, 3.6)] {
        let s = if n == "upper" { l.span * 0.7 } else { l.span };
        let foot = |s: f32| Vec3::new(l.inner, z, hub.z + s);
        b.lump(&format!("{axle} {n} wishbone ~"), rod(foot(s), tip, w).with(&rod(foot(-s), tip, w)).with(&blob(Vec3::splat(0.023)).moved(tip)).with(&rod(foot(s) + Vec3::Z * 0.03, foot(s) - Vec3::Z * 0.03, 0.019)).with(&rod(foot(-s) + Vec3::Z * 0.03, foot(-s) - Vec3::Z * 0.03, 0.019)), Finish::Black, m * l.kg, &g);
    }
    b.inner(&format!("{axle} upright ~"), Mesh::tube(&path(&[lo, hub - Vec3::X * 0.018, up], 0.01), 0.025, 16).with(&rod(hub - Vec3::X * 0.05, hub + Vec3::X * 0.075, 0.034)), Finish::Iron, 7.5 * l.kg, &g);
    let d = l.disc;
    let mut disc = turned(hub + Vec3::X * 0.004, Vec3::X, &[[0.0, d * 0.45], [0.0, d], [0.008, d], [0.008, d * 0.94], [0.016, d * 0.94], [0.016, d], [0.024, d], [0.024, d * 0.52], [0.050, d * 0.49], [0.050, 0.0]], 90);
    for i in 0..40 {
        let (s, c) = (i as f32 / 40.0 * TAU).sin_cos();
        disc.add(&boxed(hub + Vec3::new(0.016, d * 0.93 * c, d * 0.93 * s), [0.004, 0.003, 0.003], 0.001));
    }
    b.inner(&format!("{axle} brake disc ~"), disc, Finish::Steel, 7.5 * l.kg, &g);
    let back = if axle == "front" { -1.0 } else { 1.0 };
    b.inner(&format!("{axle} caliper ~"), boxed(hub + Vec3::new(0.016, d * 0.28, back * d * 0.78), [0.042, d * 0.42, d * 0.22], 0.012), Finish::Iron, 4.0 * l.kg, &g);
    let (p, q) = (lo + Vec3::new(-0.055, 0.020, 0.0), l.spring);
    b.inner(&format!("{axle} damper ~"), rod(p, p.lerp(q, 0.60), 0.023).with(&rod(p, q, 0.008)), Finish::Black, 2.2, &g);
    b.inner(&format!("{axle} spring ~"), coil(p.lerp(q, 0.25), q, 0.048, 0.0062, 7.0), Finish::Black, 2.6 * l.kg, &g);
    b.inner(&format!("{axle} roll bar ~"), Mesh::tube(&path(&[lo + Vec3::new(-0.06, 0.02, 0.05), Vec3::new(l.inner + 0.03, l.low + 0.05, hub.z + 0.18), Vec3::new(0.0, l.low + 0.05, hub.z + 0.20)], 0.012), 0.010, 10), Finish::Black, 1.9, &g);
}

/// Tyre, wheel and what sits in its middle, on both ends of an axle.
#[allow(clippy::too_many_arguments)]
pub(crate) fn shoe(b: &mut Bench, axle: &str, group: &str, hub: Vec3, size: Tyre, wheel: (Mesh, Finish), more: Vec<(&str, Mesh, Finish)>, kg: [f32; 2]) {
    b.lump(&format!("{axle} tyre ~"), size.mesh().moved(hub), Finish::Tyre, kg[0], group);
    b.inner(&format!("{axle} wheel ~"), wheel.0.moved(hub), wheel.1, kg[1], group);
    for (n, m, f) in more {
        b.inner(&format!("{axle} wheel {n} ~"), m.moved(hub), f, 0.6, group);
    }
}

/// The shared vee-eight, turned end for end or moved with `place`, `lighter` of its iron weight.
pub(crate) fn motor(b: &mut Bench, place: impl Fn(Vec3) -> Vec3, lighter: f32, skip: &[&str], paint: impl Fn(&str, Finish) -> Finish) {
    let mut e = Bench::default();
    vee_eight(&mut e, Vec3::ZERO);
    let middle = at(0.03, 0.0, 0.44);
    for mut p in e.parts {
        if skip.contains(&p.name.as_str()) {
            continue;
        }
        p.stage = b.stage;
        p.mass *= lighter;
        p.mesh = p.mesh.map(|q| place(q - middle));
        p.finish = paint(&p.name, p.finish);
        b.parts.push(p);
    }
}

/// Core of fins between two tanks, standing across the car and leaning.
pub(crate) fn radiator(b: &mut Bench, mid: Vec3, half: [f32; 2], lean: f32, kg: f32) {
    let [w, h] = half;
    let mut fins = boxed(mid, [w - 0.035, h - 0.004, 0.018], 0.004);
    let n = (h * 2.0 / 0.0066) as usize;
    for i in 0..n {
        fins.add(&boxed(mid + Vec3::Y * (-h + 0.0066 * (i as f32 + 0.5)), [w - 0.04, 0.0006, 0.025], 0.0003));
    }
    for s in [1.0, -1.0] {
        fins.add(&boxed(mid + Vec3::X * s * (w - 0.022), [0.022, h, 0.028], 0.010));
    }
    let tip = move |p: Vec3| p + Vec3::Z * (p.y - mid.y) * lean;
    b.caged("radiator", fins.map(tip), boxed(mid, [w, h, 0.020], 0.015).map(tip), Finish::Black, 1.2, kg, &metal(1.0e8, 2.0e8, 0.4));
}

/// Servo and master cylinder on the bulkhead at `p`, looking forward.
pub(crate) fn servo(b: &mut Bench, p: Vec3) {
    b.lump("brake servo", turned(p, Vec3::Z, &[[0.0, 0.0], [0.0, 0.110], [0.05, 0.118], [0.056, 0.118], [0.10, 0.090], [0.12, 0.036], [0.26, 0.034], [0.26, 0.0]], 44).with(&boxed(p + Vec3::new(0.0, 0.062, 0.19), [0.030, 0.026, 0.060], 0.008)), Finish::Black, 8.0, "brake servo");
}

pub(crate) fn battery(b: &mut Bench, p: Vec3, kg: f32) {
    b.lump("battery", boxed(p, [0.087, 0.095, 0.130], 0.008).with(&rod(p + Vec3::new(0.045, 0.09, 0.08), p + Vec3::new(0.045, 0.112, 0.08), 0.009)).with(&rod(p + Vec3::new(0.045, 0.09, -0.08), p + Vec3::new(0.045, 0.112, -0.08), 0.009)), Finish::Black, kg, "battery");
}

/// Silencer with rounded ends.
pub(crate) fn silencer(a: Vec3, z: Vec3, wide: f32, tall: f32) -> Mesh {
    Mesh::sweep(&path(&[a, z], 0.015), &ellipse(wide, tall, 40), true, false, |_| Vec3::Y, bullet)
}

/// A pipe one can look into.
pub(crate) fn tip(l: &[Vec3], r: f32) -> Mesh {
    let l = path(l, 0.012);
    let n = l.len();
    let open = |l: &[Vec3], r: f32, lids: usize| {
        let mut m = Mesh::tube(l, r, 30);
        // the lids come last, that of the far end behind that of the near one
        m.tris.truncate(m.tris.len() - 28 * lids);
        m
    };
    let lip = turned(l[n - 1], l[n - 1] - l[n - 2], &[[0.0, r], [r * 0.06, r * 0.97], [r * 0.06, r * 0.92], [0.0, r * 0.90]], 30);
    open(&l, r, 1).with(&open(&l[n / 8..], r * 0.90, 2).flipped()).with(&lip)
}

/// A closed ring of points along a cut edge, for a bright or black line.
pub(crate) fn line(l: &[Vec3], a: f32, b: f32) -> Mesh {
    bead(l, a, b, false)
}

/// A tapering wall from the edge of an opening inward: `rim` round it, shrunk toward `mid` and
/// set back between `from` and `to` along `d`.
pub(crate) fn funnel(rim: &[Vec3], mid: Vec3, shrink: [f32; 2], d: Vec3, from: f32, to: f32) -> Mesh {
    let n = rim.len();
    Mesh::grid(12, n, |s, t| {
        let p = rim[((t * n as f32).round() as usize) % n];
        let q = Vec3::new(mid.x + (p.x - mid.x) * (1.0 - shrink[0] * s), mid.y + (p.y - mid.y) * (1.0 - shrink[1] * s), p.z);
        q + d * (from + (to - from) * s)
    }).weld(1e-5)
}

/// Which parts swing when `--open` is asked for, and about what: a place, an axis, an angle.
/// Doors with nothing said about them turn on a post at their front edge.
#[must_use]
pub fn opened(car: &str, parts: &[Piece]) -> Vec<Option<(Vec3, Quat)>> {
    let is_door = |n: &str| (n.starts_with("door") || n.starts_with("front door")) && (n.ends_with("left") || n.ends_with("right"));
    parts.iter().map(|p| {
        let n = match &p.role {
            Role::Rides(on) if is_door(on) => on.as_str(),
            _ if is_door(&p.name) => p.name.as_str(),
            _ => return None,
        };
        let s = if n.ends_with("left") { 1.0f32 } else { -1.0 };
        // the painted leaf decides where the front edge is
        let leaf = parts.iter().filter(|q| is_door(&q.name) && q.name.ends_with(if s > 0.0 { "left" } else { "right" })).max_by(|a, b| a.mesh.area().total_cmp(&b.mesh.area()))?;
        let fore = leaf.mesh.points.iter().map(|q| q.z).fold(f32::MIN, f32::max);
        let wide = leaf.mesh.points.iter().map(|q| q.x.abs()).fold(0.0, f32::max);
        Some(match car {
            // on the backbone of the roof, up like wings
            "damask" | "damask-v2" | "damask-time" => (Vec3::new(0.215 * s, 1.118, 0.0), Quat::from_axis_angle(Vec3::NEG_Z, -s * 1.42)),
            // forward, up and out, on one strut
            "charmeuse" | "charmeuse-v2" => (Vec3::new(0.80 * s, 0.52, fore - 0.02), Quat::from_axis_angle(Vec3::new(0.93, -0.30 * s, -0.22 * s).normalize(), 1.18)),
            _ => (Vec3::new((wide - 0.045) * s, 0.0, fore - 0.012), Quat::from_rotation_y(-s * 1.10)),
        })
    }).collect()
}
