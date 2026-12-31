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

/// Build a rectangular `(nu, nv)` grid without `Mesh::weld`'s 27-cell HashMap probe.
/// When `wrap_v` is true, column `nv` shares column `0`'s indices directly.
fn grid_fast(nu: usize, nv: usize, wrap_v: bool, f: impl Fn(f32, f32) -> Vec3) -> Mesh {
    let cols = if wrap_v { nv } else { nv + 1 };
    let mut points = Vec::with_capacity((nu + 1) * cols);
    for i in 0..=nu {
        let u = i as f32 / nu as f32;
        for j in 0..cols {
            points.push(f(u, j as f32 / nv as f32));
        }
    }
    let mut tris = Vec::with_capacity(nu * nv * 2);
    for i in 0..nu as u32 {
        let row = i * cols as u32;
        let next_row = (i + 1) * cols as u32;
        for j in 0..nv as u32 {
            let j1 = if wrap_v && j + 1 == nv as u32 { 0 } else { j + 1 };
            let q = [row + j, row + j1, next_row + j1, next_row + j];
            if points[q[0] as usize].distance_squared(points[q[2] as usize])
                <= points[q[1] as usize].distance_squared(points[q[3] as usize])
            {
                tris.push([q[0], q[1], q[2]]);
                tris.push([q[0], q[2], q[3]]);
            } else {
                tris.push([q[0], q[1], q[3]]);
                tris.push([q[1], q[2], q[3]]);
            }
        }
    }
    Mesh { points, tris }
}

/// A stone viaduct from `a` to `b` along the line, its piers standing on `ground`.
#[must_use]
pub fn viaduct(line: &Alignment, t: &TrackSpec, a: f32, b: f32, ground: &dyn Fn(f32, f32) -> f32) -> Model {
    let mut m = Model::default();
    let n = ((b - a) / PITCH).round().max(1.0);
    let pitch = (b - a) / n;
    let r = (pitch - PIER) * 0.5;
    let form = t.formation();
    // heights measured from the level of the ballast's underside
    let crown = -0.75;
    let spring = crown - r;
    let half = pitch * 0.5;
    // stations crowd where the arch is steep
    let mut stations: Vec<f32> = Vec::with_capacity(43);
    stations.push(-half);
    for i in 0..=40 {
        stations.push(-r * (PI * i as f32 / 40.0).cos());
    }
    stations.push(half);
    let soffit = |s: f32| if s.abs() >= r { spring } else { spring + (r * r - s * s).sqrt() };
    let soffits: Vec<f32> = stations.iter().map(|&s| soffit(s)).collect();
    let vault_s: Vec<f32> = (0..=40).map(|i| -r * (PI * i as f32 / 40.0).cos()).collect();
    let vault_y: Vec<f32> = vault_s.iter().map(|&s| soffit(s)).collect();
    let run_s: [f32; 9] = std::array::from_fn(|i| -half + pitch * i as f32 / 8.0);
    let deck_s: [f32; 7] = std::array::from_fn(|i| -half + pitch * i as f32 / 6.0);
    let corbel_s: [f32; 12] = std::array::from_fn(|i| -half + pitch * (i as f32 + 0.5) / 12.0);
    let band_sec = [[-0.05, -0.30], [-0.05, 0.02], [0.20, 0.02], [0.20, -0.12], [0.10, -0.22], [0.0, -0.30]];
    let parapet_sec = [[-0.30, 0.0], [-0.30, 0.92], [0.08, 0.92], [0.08, 0.0]];
    let coping_sec = [[-0.36, 0.92], [-0.36, 1.05], [-0.11, 1.11], [0.14, 1.05], [0.14, 0.92]];
    let stones = 25;
    let ring_angles: Vec<(f32, f32, f32, f32, f32)> = (0..stones)
        .map(|i| {
            let (g0, g1) = (PI * (i as f32 + 0.02) / stones as f32, PI * (i as f32 + 0.98) / stones as f32);
            let deep = if i == stones / 2 { 0.82 } else { 0.58 + 0.10 * (i % 2) as f32 };
            let (s0, c0) = g0.sin_cos();
            let (s1, c1) = g1.sin_cos();
            (s0, c0, s1, c1, deep)
        })
        .collect();
    let ring_tris = [[0, 1, 2], [0, 2, 3], [4, 6, 5], [4, 7, 6], [0, 4, 5], [0, 5, 1], [3, 2, 6], [3, 6, 7], [0, 3, 7], [0, 7, 4], [1, 5, 6], [1, 6, 2]];
    for k in 0..n as usize {
        let mid = a + (k as f32 + 0.5) * pitch;
        let frame = line.at(mid);
        let frame = crate::model::facing(Vec3::from(frame.translation), Vec3::from(frame.matrix3.z_axis) * v(1.0, 0.0, 1.0), Vec3::Y);
        let back = frame.inverse();
        // `back` is yaw + translation, so transforming `(p, left)` once per unique `s` makes
        // `place(x, y, s) == pl + ll * x + Vec3::Y * y` exact with zero spline calls per vertex.
        let sample = |s: f32| -> (Vec3, Vec3) {
            let at = mid + s;
            let p = line.point(at);
            let d = line.point(at + 0.5) - line.point(at - 0.5);
            let left = Vec3::Y.cross(d).normalize_or(Vec3::X);
            (back.transform_point3(p + Vec3::Y * form), back.transform_vector3(left))
        };
        let place_at = |st: (Vec3, Vec3), x: f32, y: f32| st.0 + st.1 * x + Vec3::Y * y;
        let wall_samples: Vec<(Vec3, Vec3)> = stations.iter().map(|&s| sample(s)).collect();
        // Each vertical slice between `soffit(s)` and `0` is strictly linear in `y`, so `nv = 1`
        // produces the exact same surface without 13 coplanar subdivisions per station.
        let mut faces = Mesh::default();
        for side in [-1.0f32, 1.0] {
            let g = grid_fast(wall_samples.len() - 1, 1, false, |u, w| {
                let idx = (u * (wall_samples.len() - 1) as f32).round() as usize;
                let lo = soffits[idx];
                place_at(wall_samples[idx], side * WIDE, lo + (0.0 - lo) * w)
            });
            faces.add(&if side > 0.0 { g } else { g.flipped() });
        }
        m.many("viaduct wall", faces, ASHLAR, [frame]);
        let vault_samples: Vec<(Vec3, Vec3)> = vault_s.iter().map(|&s| sample(s)).collect();
        // `place` is strictly linear across the vault width `x`, so `nv = 1` is exact.
        let vault = grid_fast(40, 1, false, |u, w| {
            let idx = (u * 40.0).round() as usize;
            place_at(vault_samples[idx], -WIDE + 2.0 * WIDE * w, vault_y[idx])
        });
        m.many("viaduct vault", vault, ASHLAR, [frame]);
        // ring of wedge stones, a little proud of the wall
        let mut ring = Mesh { points: Vec::with_capacity(2 * stones * 8), tris: Vec::with_capacity(2 * stones * 12) };
        let inner_r = r - 0.004;
        for &(s0, c0, s1, c1, deep) in &ring_angles {
            let outer_r = r + deep;
            let (st0i, st1i) = (sample(-c0 * inner_r), sample(-c1 * inner_r));
            let (st0o, st1o) = (sample(-c0 * outer_r), sample(-c1 * outer_r));
            let (y0i, y1i, y0o, y1o) = (spring + s0 * inner_r, spring + s1 * inner_r, spring + s0 * outer_r, spring + s1 * outer_r);
            for side in [-1.0f32, 1.0] {
                let (xi, xo) = (side * (WIDE - 0.02), side * (WIDE + 0.045));
                let c = [
                    place_at(st0i, xo, y0i),
                    place_at(st1i, xo, y1i),
                    place_at(st1o, xo, y1o),
                    place_at(st0o, xo, y0o),
                    place_at(st0i, xi, y0i),
                    place_at(st1i, xi, y1i),
                    place_at(st1o, xi, y1o),
                    place_at(st0o, xi, y0o),
                ];
                let out = (c[1] - c[0]).cross(c[2] - c[0]).x * side > 0.0;
                let base = ring.points.len() as u32;
                ring.points.extend_from_slice(&c);
                for tri in &ring_tris {
                    if out {
                        ring.tris.push([base + tri[0], base + tri[1], base + tri[2]]);
                    } else {
                        ring.tris.push([base + tri[0], base + tri[2], base + tri[1]]);
                    }
                }
            }
        }
        m.many("arch stones", ring, DRESSED, [frame]);
        // band under the parapet, parapet and coping, both sides
        let run_samples: Vec<(Vec3, Vec3)> = run_s.iter().map(|&s| sample(s)).collect();
        let run = |sec: &[[f32; 2]]| {
            let mut all = Mesh::default();
            for side in [-1.0f32, 1.0] {
                let c = sec.len();
                let g = grid_fast(8, c, true, |u, w| {
                    let ui = (u * 8.0).round() as usize;
                    let q = sec[(w * c as f32).round() as usize % c];
                    place_at(run_samples[ui], side * (WIDE + q[0]), q[1])
                });
                all.add(&if side > 0.0 { g } else { g.flipped() });
            }
            all
        };
        m.many("viaduct band", run(&band_sec), DRESSED, [frame]);
        m.many("viaduct parapet", run(&parapet_sec), ASHLAR, [frame]);
        m.many("viaduct coping", run(&coping_sec), DRESSED, [frame]);
        let deck_samples: Vec<(Vec3, Vec3)> = deck_s.iter().map(|&s| sample(s)).collect();
        let deck = grid_fast(6, 1, false, |u, w| {
            let ui = (u * 6.0).round() as usize;
            place_at(deck_samples[ui], WIDE - 2.0 * WIDE * w, -0.01)
        });
        m.many("viaduct deck", if deck.normals().first().is_some_and(|n| n.y < 0.0) { deck.flipped() } else { deck }, crate::look::of::SLEEPER, [frame]);
        // corbels carry the band
        let corbel_samples: Vec<(Vec3, Vec3)> = corbel_s.iter().map(|&s| sample(s)).collect();
        for side in [-1.0f32, 1.0] {
            let mut c = Mesh { points: Vec::with_capacity(12 * 24), tris: Vec::with_capacity(12 * 12) };
            for &st in &corbel_samples {
                let p = place_at(st, side * WIDE, -0.42);
                c.add(&crate::model::boxed(p - v(0.17, 0.12, 0.11), p + v(0.17, 0.12, 0.11), 0.0));
            }
            m.many("corbel", c, DRESSED, [frame]);
        }
        // the pier at the far end of this arch; the last one is the abutment's
        for (e, s) in [(k == 0, -half), (true, half)] {
            if !e {
                continue;
            }
            let end = (k == 0 && s < 0.0) || k + 1 == n as usize && s > 0.0;
            let foot = [(-WIDE, -1.0f32), (WIDE, -1.0), (-WIDE, 1.0), (WIDE, 1.0)]
                .iter()
                .map(|c| {
                    let st = sample(s + c.1);
                    let p = frame.transform_point3(place_at(st, c.0, 0.0));
                    ground(p.x, p.z)
                })
                .fold(f32::MAX, f32::min)
                - 1.2;
            let top = line.point(mid + s).y + form + spring;
            let high = (top - foot).max(0.5);
            let batter = 1.0 / 34.0;
            let (hz, reach) = (PIER * 0.5 + if end { 0.9 } else { 0.0 }, WIDE);
            let pier_st = sample(s);
            let mid_pier = place_at(pier_st, 0.0, spring - high * 0.5);
            // Each face of the battered rectangular pier is planar from springing to plinth,
            // so 1 vertical span and 4 corner columns match the geometry exactly.
            let body = grid_fast(1, 4, true, |u, w| {
                let y = -high * u;
                let grow = -y * batter;
                let (x, z) = around(w, reach + grow, hz + grow);
                let st = sample(s + z);
                place_at(st, x, spring + y)
            });
            m.many("pier", outward(body, mid_pier), ASHLAR, [frame]);
            // impost under the springing and a plinth on the ground
            for (y0, y1, out) in [(spring - 0.34, spring + 0.02, 0.14), (spring - high, spring - high + 2.1, 0.30)] {
                let grow = |y: f32| (spring - y) * batter + out;
                let profile = [(y0, -0.2), (y0, 0.0), (y0, 0.0), (y1 - 0.06, 0.0), (y1, -0.05), (y1, -out - 0.02)];
                let q = grid_fast(5, 4, true, |u, w| {
                    let (y, dk) = profile[(u * 5.0).round() as usize];
                    let (x, z) = around(w, reach + grow(y) + dk, hz + grow(y) + dk);
                    let st = sample(s + z);
                    place_at(st, x, y)
                });
                m.many("pier course", outward(q, place_at(pier_st, 0.0, (y0 + y1) * 0.5)), DRESSED, [frame]);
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
        // Verify seam-wrapped grids (piers, courses, parapet/band/coping) stay watertight with unit normals.
        for p in &m.placed {
            let s = &m.shapes[p.shape as usize];
            if s.name == "pier" || s.name == "pier course" {
                assert!(s.mesh.clone().weld(1e-5).edges().len() <= 8, "{}: open side seam", s.name);
            }
            let ns = crate::model::corner_normals(&s.mesh, 40.0);
            assert_eq!(ns.len(), s.mesh.tris.len());
            assert!(ns.iter().flatten().all(|n| n.is_finite() && (n.length() - 1.0).abs() < 1e-3));
        }
    }
}
