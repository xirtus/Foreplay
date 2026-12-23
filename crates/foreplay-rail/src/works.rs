// SPDX-License-Identifier: MPL-2.0
//! What it takes to bring a line across country: finding the way, cuttings and banks, and stone
//! viaducts where a bank would be too high.

use crate::alignment::{Alignment, Survey, toil};
use crate::look::{Finish, Kind, finish};
use crate::model::{Model, v};
use crate::track::TrackSpec;
use bevy_math::{Affine3A, Vec2, Vec3};
use foreplay_crumple::shape::Mesh;
use std::collections::HashMap;
use std::f32::consts::PI;

pub const ASHLAR: Finish = finish(Kind::Masonry, 0.330, 0.285, 0.215);
const DRESSED: Finish = finish(Kind::Masonry, 0.420, 0.370, 0.290);

/// Finds a way from one place to another that needs little digging: bends points of the straight
/// line aside, a little less each round, as long as the earthworks shrink. No curve gets much
/// tighter than `radius`.
#[must_use]
pub fn seek(from: Vec2, to: Vec2, ground: &dyn Fn(f32, f32) -> f32, s: &Survey, radius: f32) -> Vec<[f32; 2]> {
    let n = ((from.distance(to) / 170.0) as usize).clamp(4, 40);
    let side = (to - from).normalize_or(Vec2::Y).perp();
    let mut p: Vec<Vec2> = (0..=n).map(|i| from.lerp(to, i as f32 / n as f32)).collect();
    let cost = |p: &[Vec2]| -> f32 {
        let line = Alignment::over(&p.iter().map(|q| q.to_array()).collect::<Vec<_>>(), ground, s);
        let m = (line.len() / 10.0) as usize;
        let mut sum = 0.0;
        for i in 0..m {
            let q = line.point(i as f32 * 10.0);
            let off = q.y - s.above - ground(q.x, q.z);
            let (a, b, c) = (line.point(i as f32 * 10.0 - 30.0), q, line.point(i as f32 * 10.0 + 30.0));
            let bend = (c - b).normalize_or_zero().distance((b - a).normalize_or_zero()) / 30.0 * radius;
            sum += toil(off) + 60.0 * (bend - 0.85).max(0.0).powi(2) + 0.05;
        }
        sum
    };
    let mut best = cost(&p);
    let mut reach = 190.0f32;
    while reach > 12.0 {
        for i in 1..n {
            // neighbours come along part of the way, so the line stays supple
            for (d, wide) in [(reach, 3.0f32), (-reach, 3.0), (reach, 1.6), (-reach, 1.6)] {
                let mut q = p.clone();
                for (k, q) in q.iter_mut().enumerate().take(n).skip(1) {
                    let u = (k as f32 - i as f32) / wide;
                    if u.abs() < 1.0 {
                        *q += side * (d * 0.5 * (1.0 + (PI * u).cos()));
                    }
                }
                let c = cost(&q);
                if c < best {
                    (best, p) = (c, q);
                }
            }
        }
        reach *= 0.62;
    }
    p.into_iter().map(|q| q.to_array()).collect()
}

/// A line dug into and built up on the land.
#[derive(Clone, Debug)]
pub struct Works {
    /// Level of the ground under the ballast, station by station.
    level: Vec<Vec3>,
    ahead: Vec<Vec2>,
    /// 1 where a viaduct carries the line.
    air: Vec<f32>,
    near: HashMap<(i32, i32), Vec<u32>>,
    /// Stretches on arches, in metres along the line.
    pub viaducts: Vec<[f32; 2]>,
    /// Half of the level strip.
    pub half: f32,
}

const TILE: f32 = 40.0;

/// The land by the line.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Formed {
    pub height: f32,
    /// Ash and gravel of the strip itself, 0 to 1.
    pub bed: f32,
    /// Freshly shaped slopes, 0 to 1.
    pub slope: f32,
    /// Metres from the middle of the line; large when it is far.
    pub off: f32,
    /// Metres along it.
    pub along: f32,
}

impl Works {
    /// `high` is the bank height from which a viaduct takes over.
    #[must_use]
    pub fn new(line: &Alignment, t: &TrackSpec, ground: &dyn Fn(f32, f32) -> f32, high: f32) -> Self {
        let n = line.len() as usize + 1;
        let level: Vec<Vec3> = (0..n).map(|i| line.point(i as f32) + Vec3::Y * t.formation()).collect();
        let ahead = (0..n).map(|i| { let d = line.point(i as f32 + 0.5) - line.point(i as f32 - 0.5); Vec2::new(d.x, d.z).normalize_or(Vec2::Y) }).collect();
        let fill: Vec<f32> = level.iter().map(|p| p.y - ground(p.x, p.z)).collect();
        let mut viaducts: Vec<[f32; 2]> = vec![];
        let mut i = 0;
        while i < n {
            if fill[i] < high {
                i += 1;
                continue;
            }
            // the arches begin where the bank is about half as high
            let low = high * 0.5;
            let a = (0..i).rev().find(|&k| fill[k] < low).unwrap_or(0);
            let b = (i..n).find(|&k| fill[k] < low).unwrap_or(n - 1);
            if b - a >= 40 {
                match viaducts.last_mut() {
                    Some(l) if a as f32 - l[1] < 25.0 => l[1] = b as f32,
                    _ => viaducts.push([a as f32, b as f32]),
                }
            }
            i = b + 1;
        }
        let air = (0..n).map(|i| viaducts.iter().map(|w| ((i as f32 - w[0]) / 3.0).min((w[1] - i as f32) / 3.0).clamp(0.0, 1.0)).fold(0.0, f32::max)).collect();
        let mut near: HashMap<(i32, i32), Vec<u32>> = HashMap::new();
        for (i, p) in level.iter().enumerate().step_by(2) {
            let (x, z) = ((p.x / TILE).floor() as i32, (p.z / TILE).floor() as i32);
            for dx in -1..=1 {
                for dz in -1..=1 {
                    near.entry((x + dx, z + dz)).or_default().push(i as u32);
                }
            }
        }
        Self { level, ahead, air, near, viaducts, half: t.half_width() + 0.75 }
    }

    /// Where a place lies from the line: station and metres to the left. `None` when far off.
    #[must_use]
    pub fn beside(&self, x: f32, z: f32) -> Option<(f32, f32)> {
        let c = self.near.get(&((x / TILE).floor() as i32, (z / TILE).floor() as i32))?;
        let q = Vec2::new(x, z);
        let at = |i: u32| { let p = self.level[i as usize]; Vec2::new(p.x, p.z) };
        let i = *c.iter().min_by(|a, b| at(**a).distance_squared(q).total_cmp(&at(**b).distance_squared(q)))?;
        let (d, w) = (q - at(i), self.ahead[i as usize]);
        Some(((i as f32 + d.dot(w)).clamp(0.0, (self.level.len() - 1) as f32), d.x * w.y - d.y * w.x))
    }

    /// The ground after the work is done; `was` is the wild land there, `rough` a small unevenness
    /// in metres.
    #[must_use]
    pub fn form(&self, x: f32, z: f32, was: f32, rough: f32) -> Formed {
        let Some((s, off)) = self.beside(x, z) else { return Formed { height: was, bed: 0.0, slope: 0.0, off: 1e3, along: 0.0 } };
        let i = (s as usize).min(self.level.len() - 2);
        let f = s - i as f32;
        let y = self.level[i].y + (self.level[i + 1].y - self.level[i].y) * f;
        let air = self.air[i] + (self.air[i + 1] - self.air[i]) * f;
        let d = (off.abs() - self.half).max(0.0);
        // a drain on both sides, lost where the line runs on a bank
        let cut = ((was - y) / 0.6).clamp(0.0, 1.0);
        let drain = 0.38 * cut * (1.0 - ((d - 0.55) / 0.55).abs()).max(0.0);
        let top = y + (d - 1.1 * cut).max(0.0) * 0.95 + rough * (d * 0.5).min(1.0);
        let foot = y - d / 1.55 + rough * (d * 0.5).min(1.0);
        let made = was.clamp(foot.min(top), top.max(foot)) - drain;
        // feet and rims are rounded by the weather
        let k = 0.9 * d.min(1.5);
        let soft = |a: f32, b: f32, k: f32| if k <= 0.0 { a.min(b) } else { let h = (k - (a - b).abs()).max(0.0) / k; a.min(b) - h * h * k * 0.25 };
        let made = if was > y { soft(was, top, k) - drain } else { let q = -soft(-was, -foot, k); if d > 0.0 { q } else { made } };
        let made = if d <= 0.0 { y + rough * 0.15 } else { made };
        let height = made + (was - made) * air;
        let bed = (1.0 - d / 0.8).clamp(0.0, 1.0) * (1.0 - air);
        let slope = ((height - was).abs() / 0.8).clamp(0.0, 1.0) * (1.0 - bed) * (1.0 - air);
        Formed { height, bed, slope, off, along: s }
    }
}

/// Span of one arch and its pier, metres.
const PITCH: f32 = 11.5;
/// Pier along the line at its top.
const PIER: f32 = 1.9;
const WIDE: f32 = 2.55;

/// A stone viaduct from `a` to `b` along the line, its piers standing on `ground`.
#[must_use]
pub fn viaduct(line: &Alignment, t: &TrackSpec, a: f32, b: f32, ground: &dyn Fn(f32, f32) -> f32) -> Model {
    let mut m = Model::default();
    let n = ((b - a) / PITCH).round().max(1.0);
    let pitch = (b - a) / n;
    let r = (pitch - PIER) * 0.5;
    // heights measured from the level of the ballast's underside
    let crown = -0.75;
    let spring = crown - r;
    for k in 0..n as usize {
        let mid = a + (k as f32 + 0.5) * pitch;
        let frame = line.at(mid);
        let frame = crate::model::facing(Vec3::from(frame.translation), Vec3::from(frame.matrix3.z_axis) * v(1.0, 0.0, 1.0), Vec3::Y);
        let back = frame.inverse();
        // x across, y from the formation, s along from the middle of the arch
        let place = |x: f32, y: f32, s: f32| {
            let at = mid + s;
            let p = line.point(at);
            let d = line.point(at + 0.5) - line.point(at - 0.5);
            let left = Vec3::Y.cross(d).normalize_or(Vec3::X);
            back.transform_point3(p + left * x + Vec3::Y * (t.formation() + y))
        };
        let soffit = |s: f32| if s.abs() >= r { spring } else { spring + (r * r - s * s).sqrt() };
        let half = pitch * 0.5;
        // stations crowd where the arch is steep
        let stations: Vec<f32> = {
            let mut q: Vec<f32> = (0..=40).map(|i| -r * (PI * i as f32 / 40.0).cos()).collect();
            q.insert(0, -half);
            q.push(half);
            q
        };
        let mut faces = Mesh::default();
        for side in [-1.0f32, 1.0] {
            let g = Mesh::grid(stations.len() - 1, 14, |u, w| {
                let s = stations[(u * (stations.len() - 1) as f32).round() as usize];
                let lo = soffit(s);
                place(side * WIDE, lo + (0.0 - lo) * w, s)
            });
            faces.add(&if side > 0.0 { g } else { g.flipped() });
        }
        m.many("viaduct wall", faces, ASHLAR, [frame]);
        let vault = Mesh::grid(40, 8, |u, w| { let s = -r * (PI * u).cos(); place(-WIDE + 2.0 * WIDE * w, soffit(s), s) });
        m.many("viaduct vault", vault, ASHLAR, [frame]);
        // ring of wedge stones, a little proud of the wall
        let stones = 25;
        let mut ring = Mesh::default();
        for side in [-1.0f32, 1.0] {
            for i in 0..stones {
                let (g0, g1) = (PI * (i as f32 + 0.02) / stones as f32, PI * (i as f32 + 0.98) / stones as f32);
                let deep = if i == stones / 2 { 0.82 } else { 0.58 + 0.10 * (i % 2) as f32 };
                let at = |g: f32, r: f32, x: f32| place(x, spring + g.sin() * r, -g.cos() * r);
                let (xi, xo) = (side * (WIDE - 0.02), side * (WIDE + 0.045));
                let c = [at(g0, r - 0.004, xo), at(g1, r - 0.004, xo), at(g1, r + deep, xo), at(g0, r + deep, xo), at(g0, r - 0.004, xi), at(g1, r - 0.004, xi), at(g1, r + deep, xi), at(g0, r + deep, xi)];
                let q = Mesh { points: c.to_vec(), tris: vec![[0, 1, 2], [0, 2, 3], [4, 6, 5], [4, 7, 6], [0, 4, 5], [0, 5, 1], [3, 2, 6], [3, 6, 7], [0, 3, 7], [0, 7, 4], [1, 5, 6], [1, 6, 2]] };
                let out = (c[1] - c[0]).cross(c[2] - c[0]).x * side > 0.0;
                ring.add(&if out { q } else { q.flipped() });
            }
        }
        m.many("arch stones", ring, DRESSED, [frame]);
        // band under the parapet, parapet and coping, both sides
        let run = |sec: &[[f32; 2]]| {
            let mut all = Mesh::default();
            for side in [-1.0f32, 1.0] {
                let c = sec.len();
                let g = Mesh::grid(8, c, |u, w| { let q = sec[(w * c as f32).round() as usize % c]; place(side * (WIDE + q[0]), q[1], -half + pitch * u) });
                all.add(&if side > 0.0 { g } else { g.flipped() });
            }
            all
        };
        m.many("viaduct band", run(&[[-0.05, -0.30], [-0.05, 0.02], [0.20, 0.02], [0.20, -0.12], [0.10, -0.22], [0.0, -0.30]]), DRESSED, [frame]);
        m.many("viaduct parapet", run(&[[-0.30, 0.0], [-0.30, 0.92], [0.08, 0.92], [0.08, 0.0]]), ASHLAR, [frame]);
        m.many("viaduct coping", run(&[[-0.36, 0.92], [-0.36, 1.05], [-0.11, 1.11], [0.14, 1.05], [0.14, 0.92]]), DRESSED, [frame]);
        let deck = Mesh::grid(6, 1, |u, w| place(WIDE - 2.0 * WIDE * w, -0.01, -half + pitch * u));
        m.many("viaduct deck", if deck.normals().first().is_some_and(|n| n.y < 0.0) { deck.flipped() } else { deck }, crate::look::of::SLEEPER, [frame]);
        // corbels carry the band
        for side in [-1.0f32, 1.0] {
            let c = Mesh::default();
            let c = (0..12).fold(c, |c, i| { let s = -half + pitch * (i as f32 + 0.5) / 12.0; let p = place(side * WIDE, -0.42, s); c.with(&crate::model::boxed(p - v(0.17, 0.12, 0.11), p + v(0.17, 0.12, 0.11), 0.0)) });
            m.many("corbel", c, DRESSED, [frame]);
        }
        // the pier at the far end of this arch; the last one is the abutment's
        for (e, s) in [(k == 0, -half), (true, half)] {
            if !e {
                continue;
            }
            let end = (k == 0 && s < 0.0) || k + 1 == n as usize && s > 0.0;
            let foot = [(-WIDE, -1.0f32), (WIDE, -1.0), (-WIDE, 1.0), (WIDE, 1.0)].iter().map(|c| { let p = frame.transform_point3(place(c.0, 0.0, s + c.1)); ground(p.x, p.z) }).fold(f32::MAX, f32::min) - 1.2;
            let top = line.point(mid + s).y + t.formation() + spring;
            let high = (top - foot).max(0.5);
            let batter = 1.0 / 34.0;
            let (hz, reach) = (PIER * 0.5 + if end { 0.9 } else { 0.0 }, WIDE);
            let rings = (high / 0.5).ceil() as usize;
            let body = Mesh::grid(rings, 16, |u, w| {
                let y = -high * u;
                let grow = -y * batter;
                let (x, z) = around(w, reach + grow + 0.0, hz + grow);
                place(x, spring + y, s + z)
            });
            m.many("pier", outward(body, place(0.0, spring - high * 0.5, s)), ASHLAR, [frame]);
            // impost under the springing and a plinth on the ground
            for (y0, y1, out) in [(spring - 0.34, spring + 0.02, 0.14), (spring - high, spring - high + 2.1, 0.30)] {
                let grow = |y: f32| (spring - y) * batter + out;
                let q = Mesh::grid(5, 16, |u, w| {
                    let (y, k) = [(y0, -0.2), (y0, 0.0), (y0, 0.0), (y1 - 0.06, 0.0), (y1, -0.05), (y1, -out - 0.02)][(u * 5.0).round() as usize];
                    let (x, z) = around(w, reach + grow(y) + k, hz + grow(y) + k);
                    place(x, y, s + z)
                });
                m.many("pier course", outward(q, place(0.0, (y0 + y1) * 0.5, s)), DRESSED, [frame]);
            }
        }
    }
    m
}

/// Round a rectangle of these half sizes as `w` goes from 0 to 1, with corners at every fourth.
fn around(w: f32, x: f32, z: f32) -> (f32, f32) {
    let q = (w * 4.0) % 4.0;
    let f = q.fract() * 2.0 - 1.0;
    match q as u32 { 0 => (x, -z * f), 1 => (-x * f, -z), 2 => (-x, z * f), _ => (x * f, z) }
}

/// Turns a ring-shaped skin so that it faces away from `mid`.
fn outward(m: Mesh, mid: Vec3) -> Mesh {
    let sum: f32 = m.tris.iter().map(|t| { let [a, b, c] = t.map(|i| m.points[i as usize]); let d = (a + b + c) / 3.0 - mid; (b - a).cross(c - a).dot(v(d.x, 0.0, d.z)) }).sum();
    if sum < 0.0 { m.flipped() } else { m }
}

/// Where a viaduct's model stands: its shapes already know their places.
pub const HERE: Affine3A = Affine3A::IDENTITY;

#[cfg(test)]
mod tests {
    use super::*;

    fn valley(x: f32, z: f32) -> f32 {
        -28.0 * (-((z - 500.0) / 90.0).powi(2)).exp() + 14.0 * (-((z - 850.0).powi(2) + x * x) / 90.0f32.powi(2)).exp()
    }

    #[test]
    fn a_way_is_found_round_the_hill_and_over_the_valley() {
        let s = Survey { grade: 0.012, ..Survey::default() };
        let t = TrackSpec::express();
        let plan = seek(Vec2::ZERO, Vec2::new(0.0, 1200.0), &valley, &s, 350.0);
        assert!(plan.iter().map(|p| p[0].abs()).fold(0.0, f32::max) > 30.0, "went straight through the hill");
        let line = Alignment::over(&plan, valley, &s);
        let w = Works::new(&line, &t, &valley, 8.0);
        assert_eq!(w.viaducts.len(), 1, "{:?}", w.viaducts);
        // level under the track, wild land far away, no step anywhere on a bank
        let p = line.point(60.0);
        assert!((w.form(p.x, p.z, valley(p.x, p.z), 0.0).height - p.y - t.formation()).abs() < 0.05);
        let q = p + v(60.0, 0.0, 0.0);
        assert!((w.form(q.x, q.z, 5.0, 0.0).height - 5.0).abs() < 1e-3 || w.beside(q.x, q.z).is_some());
        let mid = (w.viaducts[0][0] + w.viaducts[0][1]) * 0.5;
        let p = line.point(mid);
        assert!((w.form(p.x, p.z, valley(p.x, p.z), 0.0).height - valley(p.x, p.z)).abs() < 1e-3, "the valley stays open");
        let m = viaduct(&line, &t, w.viaducts[0][0], w.viaducts[0][1], &valley);
        assert_eq!(m.faults(), Vec::<String>::new());
        let (lo, hi) = m.bounds("");
        assert!(lo.y < -20.0 && hi.y < p.y + 4.0, "{lo} {hi}");
    }
}
