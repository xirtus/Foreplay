// SPDX-License-Identifier: MPL-2.0
//! The street over the station: granite setts, kerbs, flagged pavements, the way down to the
//! trains, and what stands on a New York pavement.
//!
//! Same axes as the station. The main street runs along X over the tracks. Nothing is level: the
//! street climbs and dips with a [`Grade`], which can be taken from any land.

use crate::building::{BuildingSpec, Side, building, far_building};
use crate::letters::{cut, width};
use crate::station::{COVER, StairPlan, StationSpec};
use crate::works::{Coat, Finish as F, Lamp, Works, coat, face, luck, moved, vert};
use bevy_math::{DMat3, DVec2, DVec3, Vec3};
use foreplay_polyamour::building_pieces::PieceMesh;
use foreplay_polyamour::building_trim::{join, lathe, plate, soft_box, tube};
use std::f64::consts::{FRAC_PI_2, PI, TAU};

fn v(x: f64, y: f64, z: f64) -> DVec3 {
    DVec3::new(x, y, z)
}
fn p2(x: f64, y: f64) -> DVec2 {
    DVec2::new(x, y)
}

/// Height of the kerb along the main street.
#[derive(Clone, Debug, PartialEq)]
pub struct Grade {
    from: f64,
    step: f64,
    high: Vec<f64>,
}

impl Grade {
    /// Follows `land` along the street as a street would: smoothed, no steeper than `steepest`,
    /// and lifted so that the stairs of `s`, one at each end of the station, come out on it.
    pub fn over(s: &StationSpec, half: f64, steepest: f64, land: impl Fn(f64) -> f64) -> Self {
        let step = 2.0;
        let n = (half / step).ceil() as usize * 2 + 1;
        let from = -(n as f64 - 1.0) * 0.5 * step;
        let raw: Vec<f64> = (0..n).map(|i| land(from + i as f64 * step)).collect();
        let reach = 9i64;
        let mut high: Vec<f64> = (0..n as i64).map(|i| {
            let (mut sum, mut all) = (0.0, 0.0);
            for k in -reach..=reach {
                let w = 1.0 - (k as f64 / (reach as f64 + 1.0)).powi(2);
                sum += w * raw[(i + k).clamp(0, n as i64 - 1) as usize];
                all += w;
            }
            sum / all
        }).collect();
        let most = high.windows(2).map(|p| (p[1] - p[0]).abs() / step).fold(0.0, f64::max);
        if most > steepest {
            high.iter_mut().for_each(|h| *h *= steepest / most);
        }
        let mut g = Self { from, step, high };
        let x = s.stairs().top();
        let (a, b) = (g.at(-x), g.at(x));
        // below the pavement's fall of a few centimetres from the houses to the kerb
        for i in 0..n {
            let t = (from + i as f64 * step + x) / (2.0 * x);
            g.high[i] += s.street - 0.04 - (a + (b - a) * t);
            g.high[i] = g.high[i].max(COVER + 0.55);
        }
        g
    }

    /// Slow swells, for when there is no land to follow.
    #[must_use]
    pub fn rolling(s: &StationSpec, half: f64) -> Self {
        Self::over(s, half, 0.035, |x| 1.3 * (x / 61.0 + 0.4).sin() + 0.35 * (x / 19.0).cos())
    }

    #[must_use]
    pub fn at(&self, x: f64) -> f64 {
        let q = ((x - self.from) / self.step).clamp(0.0, self.high.len() as f64 - 1.001);
        let i = q as usize;
        let t = q - i as f64;
        self.high[i] * (1.0 - t) + self.high[i + 1] * t
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct CitySpec {
    /// Kerb from the middle of the main street, and the houses behind it.
    pub kerb: f64,
    pub line: f64,
    /// Middles of the cross streets.
    pub crosses: Vec<f64>,
    /// Kerb and houses from the middle of a cross street.
    pub cross_kerb: f64,
    pub cross_line: f64,
    /// Main street ends this far out; cross streets run this far from it.
    pub half: f64,
    pub cross_half: f64,
    pub depth: f64,
    pub name: String,
    pub cross_names: Vec<String>,
    pub seed: u32,
}

impl Default for CitySpec {
    fn default() -> Self {
        Self {
            kerb: 5.4,
            line: 10.7,
            crosses: vec![-46.0, 46.0],
            cross_kerb: 4.4,
            cross_line: 8.0,
            half: 104.0,
            cross_half: 62.0,
            depth: 21.0,
            name: "MERCER ST".into(),
            cross_names: vec!["LANTERN ST".into(), "COOPER ST".into()],
            seed: 7,
        }
    }
}

/// Where things made elsewhere go: vehicles and trees.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Spot {
    pub at: DVec3,
    /// Turn about the vertical; a parked car's nose points along +X at 0.
    pub yaw: f64,
}

/// One of the houses, front left corner at the origin before it is placed.
#[derive(Clone, Debug)]
pub struct House {
    pub spec: BuildingSpec,
    pub at: DVec3,
    pub yaw: f64,
    /// Its pieces among those of the city.
    pub pieces: std::ops::Range<usize>,
}

/// The street with its houses.
#[derive(Clone, Debug, Default)]
pub struct City {
    pub works: Works,
    pub houses: Vec<House>,
    pub parking: Vec<Spot>,
    pub trees: Vec<Spot>,
}

/// The shape of the ground.
struct Ground<'a> {
    c: &'a CitySpec,
    g: &'a Grade,
}

impl Ground<'_> {
    /// Kerb height anywhere: along a side street the ground goes on falling or climbing.
    fn kerb(&self, x: f64, z: f64) -> f64 {
        let out = (z.abs() - self.c.line).max(0.0);
        let k = self.c.crosses.iter().enumerate().map(|(i, m)| ((x - m).abs(), i)).min_by(|a, b| a.0.total_cmp(&b.0)).map_or(0, |k| k.1);
        // each arm of a side street has its own slope
        let s = (luck(self.c.seed + k as u32 * 2 + u32::from(z > 0.0), 700) - 0.45) * 0.05;
        self.g.at(x) + s * out * out / (out + 8.0)
    }
    fn walk(&self, x: f64, z: f64) -> f64 {
        let main = (z.abs() - self.c.kerb).clamp(0.0, self.c.line - self.c.kerb);
        self.kerb(x, z) + 0.012 * main
    }
    /// Crowned between its gutters.
    fn road(&self, x: f64, z: f64) -> f64 {
        let t = (z / self.c.kerb).abs().min(1.0);
        let side = self.c.crosses.iter().map(|m| ((x - m) / self.c.cross_kerb).abs()).fold(9.0, f64::min).min(1.0);
        self.kerb(x, z) - 0.15 + 0.10 * (1.0 - (t * side).powi(2)) * if z.abs() < self.c.kerb && side >= 1.0 { 1.0 - t * t } else { 1.0 - side * side * t * t }
    }
}

/// Keeps what lies to the left of the line from `a` along `d`.
fn half_plane(p: &[DVec2], a: DVec2, d: DVec2) -> Vec<DVec2> {
    let side = |q: DVec2| d.perp_dot(q - a);
    let mut out = Vec::new();
    for i in 0..p.len() {
        let (q, r) = (p[i], p[(i + 1) % p.len()]);
        let (s, t) = (side(q), side(r));
        if s >= 0.0 {
            out.push(q);
        }
        if (s > 0.0) != (t > 0.0) && (s - t).abs() > 1e-12 {
            out.push(q.lerp(r, s / (s - t)));
        }
    }
    out.dedup_by(|a, b| a.distance(*b) < 1e-6);
    out
}

fn clip(p: &[DVec2], convex: &[DVec2]) -> Vec<DVec2> {
    let mut p = p.to_vec();
    for i in 0..convex.len() {
        let (a, b) = (convex[i], convex[(i + 1) % convex.len()]);
        p = half_plane(&p, a, b - a);
        if p.len() < 3 {
            return vec![];
        }
    }
    p
}

type Rect = (DVec2, DVec2);

fn corners(r: Rect) -> Vec<DVec2> {
    vec![r.0, p2(r.1.x, r.0.y), r.1, p2(r.0.x, r.1.y)]
}

/// What is left of a piece round a hole.
fn without(p: Vec<DVec2>, h: Rect) -> Vec<Vec<DVec2>> {
    let q = corners(h);
    let mut rest = p;
    let mut out = Vec::new();
    for i in 0..4 {
        let (a, d) = (q[i], q[(i + 1) % 4] - q[i]);
        let off = half_plane(&rest, a, -d);
        if off.len() >= 3 {
            out.push(off);
        }
        rest = half_plane(&rest, a, d);
        if rest.len() < 3 {
            break;
        }
    }
    out
}

fn size_of(p: &[DVec2]) -> f64 {
    (0..p.len()).map(|i| p[i].perp_dot(p[(i + 1) % p.len()])).sum::<f64>() * 0.5
}

/// Slab with this outline in (x, z), its top following `top`.
fn slab(p: &[DVec2], thick: f64, top: impl Fn(DVec2) -> f64) -> PieceMesh {
    // drawn a joint smaller, edges eased
    let mid = p.iter().sum::<DVec2>() / p.len() as f64;
    let shrink = |q: DVec2, by: f64| q + (mid - q).normalize_or_zero() * by;
    let mut m = PieceMesh::default();
    let n = p.len();
    let (rim, low) = (0.004, 0.010);
    let slope = {
        let e = 0.5;
        v(top(mid - DVec2::X * e) - top(mid + DVec2::X * e), 2.0 * e, top(mid - DVec2::Y * e) - top(mid + DVec2::Y * e)).normalize()
    };
    let flat = |q: DVec2| top(mid) - (slope.x * (q.x - mid.x) + slope.z * (q.y - mid.y)) / slope.y;
    let at = |q: DVec2, down: f64| v(q.x, flat(q) - down, q.y);
    let ids: Vec<u32> = p.iter().map(|q| { let q = shrink(*q, low); vert(&mut m, at(q, 0.0), slope, q) }).collect();
    for i in 1..n - 1 {
        face(&mut m, [ids[0], ids[i], ids[i + 1]]);
    }
    for i in 0..n {
        let (a, b) = (p[i], p[(i + 1) % n]);
        let o = (b - a).perp();
        let o = -v(o.x, 0.0, o.y).normalize_or(DVec3::X);
        let (a0, b0, a1, b1) = (shrink(a, low), shrink(b, low), shrink(a, rim), shrink(b, rim));
        let q = [vert(&mut m, at(a0, 0.0), slope, a), vert(&mut m, at(b0, 0.0), slope, b), vert(&mut m, at(b1, 0.007), o, b), vert(&mut m, at(a1, 0.007), o, a)];
        face(&mut m, [q[0], q[1], q[2]]);
        face(&mut m, [q[0], q[2], q[3]]);
        let r = [vert(&mut m, at(a1, 0.007), o, a), vert(&mut m, at(b1, 0.007), o, b), vert(&mut m, at(b1, thick), o, b), vert(&mut m, at(a1, thick), o, a)];
        face(&mut m, [r[0], r[1], r[2]]);
        face(&mut m, [r[0], r[2], r[3]]);
    }
    m
}

/// Turns so that +Y follows the slope.
fn lie(slope: DVec3) -> DMat3 {
    let y = slope.normalize();
    let z = DVec3::X.cross(y).normalize();
    DMat3::from_cols(y.cross(z), y, z)
}

fn setts(w: &mut Works, g: &Ground) {
    let c = g.c;
    // eight hand-split stones
    let kinds: Vec<u32> = (0..10u32).map(|k| {
        let r = |i: u32| luck(k, 800 + i) - 0.5;
        let (a, b) = (0.054 + 0.006 * r(0), 0.118 + 0.022 * r(1));
        let shape = crate::works::sheet(8, 8, |p, q| {
            let (x, z) = (2.0 * p - 1.0, 2.0 * q - 1.0);
            // a pillow with worn shoulders, a little out of square
            let d = (x.abs().powi(5) + z.abs().powi(5)).powf(0.4);
            let edge = 1.0 - 0.05 * (x * z).abs();
            v((x + r(2) * 0.12 * z) * a * edge, -0.030 * d.min(2.0) + 0.004 * r(3) * x + 0.006 * r(4) * z + 0.002 * (7.0 * p + 9.0 * q + 6.0 * r(5)).sin(), -z * b * edge)
        });
        w.shape(shape, F::Granite)
    }).collect();
    let (dx, dz) = (0.117, 0.249);
    let courses = (c.half * 2.0 / dx) as usize;
    let across = (c.kerb * 2.0 / dz) as usize;
    let gap = c.kerb * 2.0 / across as f64;
    let sand = coat(F::Earth, 0.075, 0.066, 0.055);
    for i in 0..courses {
        let x = -c.half + (i as f64 + 0.5) * dx;
        for j in 0..across {
            let k = (i * 97 + j) as u32;
            let l = |q: u32| luck(k, 810 + q) - 0.5;
            let z = -c.kerb + (j as f64 + if i % 2 == 0 { 0.5 } else { 0.0 }) * gap;
            if z < -c.kerb + 0.06 {
                continue;
            }
            // wheels have pressed two lanes a little
            let rut = 0.010 * ((z.abs() - 2.4) / 0.5).powi(2).min(1.0) - 0.010;
            let e = 0.1;
            let s = v((g.road(x - e, z) - g.road(x + e, z)) / (2.0 * e) + l(0) * 0.07, 1.0, (g.road(x, z - e) - g.road(x, z + e)) / (2.0 * e) + l(1) * 0.05);
            let q = l(2) as f32;
            let warm = l(3) as f32;
            let grey = 0.21 + 0.13 * q;
            let turn = lie(s) * DMat3::from_rotation_y(if k.is_multiple_of(2) { 0.0 } else { PI } + l(4) * 0.05);
            w.put(kinds[(luck(k, 820) * 9.99) as usize], coat(F::Granite, grey * (1.06 + 0.12 * warm), grey, grey * (0.94 - 0.10 * warm)), v(x + l(5) * 0.008, g.road(x, z) + rut + l(6) * 0.011, z + l(7) * 0.012), turn);
        }
    }
    // sand between them
    let long = 1.0;
    for i in 0..(c.half * 2.0 / long) as usize {
        let x = -c.half + i as f64 * long;
        let m = crate::works::sheet(2, 16, |p, q| { let (x, z) = (x + long * p, c.kerb - 2.0 * c.kerb * q); v(x, g.road(x, z) - 0.024, z) });
        w.add(m, sand);
    }
}

/// Asphalt side streets, patched, with a sunk trench or two.
fn side_streets(w: &mut Works, g: &Ground) {
    let c = g.c;
    for (k, &m) in c.crosses.iter().enumerate() {
        for s in [-1.0, 1.0] {
            let (a, b) = (c.kerb, c.cross_half);
            let half = c.cross_kerb + 3.4;
            // the mouth of the street apart: it lies in the light of the other one
            for (a, b, n) in [(a, c.line + 0.4, 8), (c.line + 0.4, b, 82)] {
                let sheet = crate::works::sheet(24, n, |p, q| {
                    let (x, z) = (m - s * half * (2.0 * p - 1.0), s * (a + (b - a) * q));
                    let sag = 0.018 * ((x * 1.3 + z * 0.37).sin() * (z * 0.61 + f64::from(k as u32)).sin());
                    v(x, g.road(x, z) + sag - 0.004, z)
                });
                w.add(sheet, coat(F::Asphalt, 0.085, 0.085, 0.088));
            }
            // patches where the road was opened
            for i in 0..5u32 {
                let r = |q: u32| luck(i * 7 + k as u32 * 100 + u32::from(s > 0.0) * 50, 830 + q);
                let (x, z) = (m + (r(0) - 0.5) * 5.0, s * (a + 5.0 + (b - a - 10.0) * r(1)));
                let (hx, hz) = (0.5 + 1.0 * r(2), 0.6 + 2.4 * r(3));
                let t = 0.05 + 0.05 * r(4) as f32;
                let patch = crate::works::sheet(6, 8, |p, q| {
                    let (x, z) = (x + hx * (2.0 * p - 1.0), z - hz * (2.0 * q - 1.0));
                    let edge = (1.0 - (2.0 * p - 1.0).powi(8)) * (1.0 - (2.0 * q - 1.0).powi(8));
                    let sag = 0.018 * ((x * 1.3 + z * 0.37).sin() * (z * 0.61 + f64::from(k as u32)).sin());
                    v(x, g.road(x, z) + sag - 0.012 + 0.018 * edge, z)
                });
                w.add(patch, coat(F::Asphalt, t, t, t * 1.04));
            }
            // crossing stripes
            for i in 0..9 {
                let x = m - c.cross_kerb + 0.5 + f64::from(i) * 0.98;
                let z = s * (c.kerb + 2.7);
                let stripe = crate::works::sheet(2, 8, |p, q| { let (x, z) = (x + 0.42 * p, z - 2.6 * (q - 0.5)); v(x, g.road(x, z) + 0.022, z) });
                w.add(stripe, coat(F::Platform, 0.62, 0.61, 0.57));
            }
        }
    }
}

/// A stretch of pavement: `out` is its convex outline seen from above, anticlockwise in (x, z).
fn pavement(w: &mut Works, g: &Ground, out: &[DVec2], holes: &[Rect], seed: u32) {
    let (mut lo, mut hi) = (DVec2::MAX, DVec2::MIN);
    for p in out {
        (lo, hi) = (lo.min(*p), hi.max(*p));
    }
    let (dx, dz) = (1.52, 1.24);
    let nx = ((hi.x - lo.x) / dx).ceil() as usize;
    let nz = ((hi.y - lo.y) / dz).ceil() as usize;
    for i in 0..nx {
        for j in 0..nz {
            let k = (i * 211 + j) as u32 + seed * 7919;
            let a = lo + p2(i as f64 * dx, j as f64 * dz);
            let mut parts = vec![clip(&corners((a, a + p2(dx, dz))), out)];
            for h in holes {
                parts = parts.into_iter().filter(|p| p.len() >= 3).flat_map(|p| {
                    let apart = p.iter().all(|q| q.x <= h.0.x) || p.iter().all(|q| q.x >= h.1.x) || p.iter().all(|q| q.y <= h.0.y) || p.iter().all(|q| q.y >= h.1.y);
                    if apart { vec![p] } else { without(p, *h) }
                }).collect();
            }
            let q = luck(k, 1) as f32;
            // most is concrete, some of it old bluestone
            let c = if luck(k / 7, 5) > 0.72 { coat(F::Bluestone, 0.20 + 0.05 * q, 0.215 + 0.05 * q, 0.225 + 0.05 * q) } else { coat(F::Platform, 0.36 + 0.09 * q, 0.35 + 0.085 * q, 0.325 + 0.08 * q) };
            // heaved by roots and frost
            let (up, lean) = ((luck(k, 2) - 0.5) * 0.012, (luck(k, 3) - 0.5) * 0.006);
            for p in parts.iter().filter(|p| p.len() >= 3 && size_of(p) > 0.004) {
                w.add(slab(p, 0.22, |q| g.walk(q.x, q.y) + up + lean * (q.x - a.x)), c);
            }
        }
    }
}

/// Granite kerb stones along a line in (x, z), the road on its right.
fn kerb(w: &mut Works, g: &Ground, line: &[DVec2], seed: u32) {
    let mut k = seed;
    for s in line.windows(2) {
        let long = s[0].distance(s[1]);
        let n = (long / 1.5).round().max(1.0) as usize;
        for i in 0..n {
            let (a, b) = (s[0].lerp(s[1], i as f64 / n as f64), s[0].lerp(s[1], (i + 1) as f64 / n as f64));
            let d = (b - a).normalize();
            let inward = d.perp();
            let q = luck(k, 4) as f32 * 0.08;
            let o = [a, b, b + inward * 0.17, a + inward * 0.17];
            w.add(slab(&o, 0.34, |q| g.walk(q.x, q.y) + 0.004), coat(F::Granite, 0.36 + q, 0.355 + q, 0.35 + q));
            k += 1;
        }
    }
}

/// Fence of square pickets with rails and ball-topped posts, along the ground from `a` to `b`.
fn fence(w: &mut Works, a: DVec3, b: DVec3, high: f64, c: Coat) {
    let mut m = PieceMesh::default();
    let long = a.distance(b);
    let d = (b - a) / long;
    let bays = (long / 1.35).round().max(1.0) as usize;
    let post = [p2(0.0, 0.0), p2(0.055, 0.0), p2(0.055, 0.10), p2(0.036, 0.13), p2(0.032, 0.16), p2(0.030, high - 0.04), p2(0.044, high - 0.02), p2(0.044, high + 0.01), p2(0.022, high + 0.03), p2(0.040, high + 0.07), p2(0.046, high + 0.10), p2(0.036, high + 0.14), p2(0.0, high + 0.165)];
    for i in 0..=bays {
        join(&mut m, &lathe(&post, a + d * (long * i as f64 / bays as f64), 18));
    }
    let turn = DMat3::from_cols(d, DVec3::Y, d.cross(DVec3::Y));
    for (y, t) in [(0.13, 0.014), (high - 0.17, 0.012), (high - 0.03, 0.020)] {
        join(&mut m, &moved(soft_box(v(0.0, y - t, -0.018), v(long, y + t, 0.018), 0.003), turn, a));
    }
    let n = (long / 0.118).round() as usize;
    for i in 1..n {
        let p = a + d * (long * i as f64 / n as f64);
        join(&mut m, &moved(soft_box(v(-0.008, 0.12, -0.008), v(0.008, high - 0.03, 0.008), 0.0015), turn, p));
        // rings between the two upper rails
        if i % 2 == 0 {
            let ring: Vec<DVec3> = (0..=16).map(|k| { let t = f64::from(k) / 16.0 * TAU; p + d * (0.059 + 0.046 * t.cos()) + DVec3::Y * (high - 0.105 + 0.046 * t.sin()) }).collect();
            join(&mut m, &tube(&ring, 0.006, 6));
        }
    }
    w.add(m, c);
}

/// Railings, lamps and sign round the stairs of the +Z side. The other side is this turned.
fn way_down(w: &mut Works, s: &StationSpec, name: &str) {
    let st: StairPlan = s.stairs();
    let y = s.street;
    let green = Coat { finish: F::OldPaint, color: Vec3::new(0.022, 0.085, 0.060) };
    let (x0, x1) = (st.open_from() - 0.10, st.top() - 0.12);
    let (z0, z1) = (st.near - 0.10, st.far + 0.12);
    let stone = coat(F::Granite, 0.40, 0.39, 0.38);
    for (a, b) in [(v(x0 - 0.16, y - 0.6, z0 - 0.14), v(x1, y + 0.17, z0 + 0.12)), (v(x0 - 0.16, y - 0.6, z1 - 0.12), v(x1, y + 0.17, z1 + 0.14)), (v(x0 - 0.16, y - 0.6, z0), v(x0 + 0.08, y + 0.17, z1))] {
        w.block(a, b, 0.012, stone);
    }
    let up = DVec3::Y * (y + 0.17);
    for (a, b) in [(v(x0, 0.0, z0), v(x1 - 0.12, 0.0, z0)), (v(x0, 0.0, z1), v(x1 - 0.12, 0.0, z1)), (v(x0, 0.0, z0), v(x0, 0.0, z1))] {
        fence(w, a + up, b + up, 0.98, green);
    }
    // lamp posts either side of the top step
    for z in [z0, z1] {
        let at = v(x1 - 0.06, y + 0.17, z);
        let post = [p2(0.0, 0.0), p2(0.12, 0.0), p2(0.12, 0.20), p2(0.095, 0.24), p2(0.080, 0.34), p2(0.062, 0.40), p2(0.050, 1.0), p2(0.062, 1.04), p2(0.062, 1.10), p2(0.045, 1.15), p2(0.038, 2.10), p2(0.055, 2.16), p2(0.085, 2.24), p2(0.090, 2.28), p2(0.0, 2.28)];
        w.add(moved(lathe(&post, DVec3::ZERO, 28), DMat3::IDENTITY, at), green);
        let globe: Vec<DVec2> = (0..=16).map(|i| { let a = PI * (f64::from(i) / 16.0) * 0.93; p2(0.175 * a.sin(), 2.46 - 0.175 * a.cos()) }).rev().collect();
        // the upper half milk glass, the lower half green
        let (top, low): (Vec<DVec2>, Vec<DVec2>) = (globe.iter().copied().filter(|p| p.y >= 2.455).collect(), globe.iter().copied().filter(|p| p.y <= 2.475).collect());
        w.add(moved(lathe(&low.into_iter().rev().collect::<Vec<_>>(), DVec3::ZERO, 32), DMat3::IDENTITY, at), coat(F::Lamp, 0.10, 0.95, 0.50));
        w.add(moved(lathe(&top.into_iter().rev().collect::<Vec<_>>(), DVec3::ZERO, 32), DMat3::IDENTITY, at), coat(F::Lamp, 1.5, 1.42, 1.2));
        for (a, light) in [(0.0, Vec3::new(1.2, 2.6, 1.8)), (FRAC_PI_2, Vec3::new(1.2, 2.6, 1.8)), (PI, Vec3::new(1.2, 2.6, 1.8)), (-FRAC_PI_2, Vec3::new(1.2, 2.6, 1.8))] {
            let turn = DMat3::from_rotation_y(a);
            w.lamps.push(Lamp { center: at + v(0.0, 2.44, 0.0) + turn * v(0.0, 0.0, 0.18), half_u: turn * v(0.14, 0.0, 0.0), half_v: v(0.0, 0.14, 0.0), light });
        }
        w.add(moved(lathe(&[p2(0.06, 2.61), p2(0.045, 2.66), p2(0.015, 2.70), p2(0.0, 2.76)], DVec3::ZERO, 16), DMat3::IDENTITY, at), green);
    }
    // the sign between them, read from the pavement and from the stairs
    let (yb, zc) = (y + 2.05, (z0 + z1) * 0.5);
    let half = (z1 - z0) * 0.5 - 0.02;
    w.block(v(x1 - 0.085, yb, zc - half), v(x1 - 0.035, yb + 0.36, zc + half), 0.006, coat(F::Enamel, 0.012, 0.03, 0.028));
    for (turn, out) in [(FRAC_PI_2, 0.0), (-FRAC_PI_2, -0.12)] {
        let turn = DMat3::from_rotation_y(turn);
        let white = coat(F::Enamel, 0.84, 0.83, 0.78);
        let tall = 0.135f64.min(half * 1.84 / width(name, 1.0));
        w.add(moved(cut(name, tall, 0.004), turn, v(x1 - 0.060 + out + if out < 0.0 { 0.095 } else { 0.025 }, yb + 0.17, zc)), white);
        w.add(moved(cut("DOWNTOWN & UPTOWN TRAINS", 0.055, 0.003), turn, v(x1 - 0.060 + out + if out < 0.0 { 0.095 } else { 0.025 }, yb + 0.065, zc)), coat(F::Enamel, 0.80, 0.60, 0.24));
    }
}

/// Street lamp whose arm curls over like a shepherd's crook; the road is towards -Z.
fn crook_lamp() -> Works {
    let mut w = Works::default();
    let c = coat(F::OldPaint, 0.018, 0.020, 0.019);
    let post = [p2(0.0, 0.0), p2(0.23, 0.0), p2(0.23, 0.08), p2(0.20, 0.13), p2(0.185, 0.50), p2(0.20, 0.54), p2(0.165, 0.60), p2(0.13, 0.95), p2(0.15, 1.0), p2(0.105, 1.08), p2(0.088, 1.3), p2(0.072, 4.0), p2(0.09, 4.04), p2(0.09, 4.12), p2(0.064, 4.18), p2(0.055, 5.9), p2(0.0, 5.9)];
    w.add(lathe(&post, DVec3::ZERO, 24), c);
    let crook: Vec<DVec3> = (0..=40).map(|i| {
        let t = f64::from(i) / 40.0;
        let a = PI * 1.12 * t;
        v(0.0, 5.85 + 1.02 * a.sin(), -0.92 + 0.92 * a.cos())
    }).collect();
    w.add(tube(&crook, 0.036, 14), c);
    // scroll inside the bend
    let scroll: Vec<DVec3> = (0..=50).map(|i| { let t = f64::from(i) / 50.0; let (a, r) = (t * TAU * 1.35 + 0.4, 0.42 * (1.0 - 0.80 * t)); v(0.0, 5.95 + r * a.sin(), -0.50 + r * a.cos()) }).collect();
    w.add(tube(&scroll, 0.018, 10), c);
    let end = crook[40];
    w.add(moved(lathe(&[p2(0.03, 0.06), p2(0.05, 0.0), p2(0.07, -0.05), p2(0.20, -0.14), p2(0.235, -0.22), p2(0.225, -0.24), p2(0.0, -0.22)], DVec3::ZERO, 28), DMat3::IDENTITY, end), c);
    w.add(moved(lathe(&[p2(0.19, -0.23), p2(0.185, -0.33), p2(0.13, -0.43), p2(0.0, -0.48)], DVec3::ZERO, 28), DMat3::IDENTITY, end), coat(F::Lamp, 4.0, 3.1, 1.9));
    w.lamps.push(Lamp { center: end - DVec3::Y * 0.50, half_u: v(0.16, 0.0, 0.0), half_v: v(0.0, 0.0, 0.16), light: Vec3::new(40.0, 31.0, 19.0) });
    w
}

fn hydrant() -> PieceMesh {
    let mut m = lathe(&[p2(0.0, 0.0), p2(0.17, 0.0), p2(0.17, 0.035), p2(0.115, 0.045), p2(0.105, 0.42), p2(0.14, 0.44), p2(0.14, 0.475), p2(0.115, 0.49), p2(0.112, 0.60), p2(0.13, 0.62), p2(0.12, 0.68), p2(0.075, 0.74), p2(0.03, 0.765), p2(0.028, 0.81), p2(0.0, 0.81)], DVec3::ZERO, 32);
    let cap = lathe(&[p2(0.0, 0.0), p2(0.052, 0.0), p2(0.052, 0.05), p2(0.066, 0.055), p2(0.066, 0.095), p2(0.022, 0.105), p2(0.020, 0.135), p2(0.0, 0.135)], DVec3::ZERO, 20);
    for (a, s) in [(0.0, 1.0), (FRAC_PI_2, 1.35), (PI, 1.0)] {
        let turn = DMat3::from_rotation_y(a) * DMat3::from_rotation_z(-FRAC_PI_2);
        let mut c = cap.clone();
        c.vertices.iter_mut().for_each(|q| { q.pos[0] *= s as f32; q.pos[2] *= s as f32 });
        join(&mut m, &moved(c, turn, DMat3::from_rotation_y(a) * v(0.09, 0.54, 0.0)));
    }
    for i in 0..8 {
        let a = f64::from(i) / 8.0 * TAU;
        join(&mut m, &lathe(&[p2(0.0, 0.05), p2(0.013, 0.05), p2(0.013, 0.03), p2(0.0, 0.03)], v(a.cos() * 0.143, 0.0, a.sin() * 0.143), 6));
    }
    m
}

/// Three-light signal box of yellow castings on a pole, facing +X; a street sign on top.
fn signal_post(red: bool, names: [&str; 2]) -> Works {
    let mut w = Works::default();
    let steel = coat(F::OldPaint, 0.10, 0.105, 0.10);
    let gold = coat(F::OldPaint, 0.62, 0.36, 0.02);
    w.add(lathe(&[p2(0.0, 0.0), p2(0.20, 0.0), p2(0.20, 0.05), p2(0.14, 0.12), p2(0.12, 0.45), p2(0.075, 0.52), p2(0.058, 3.95), p2(0.075, 3.97), p2(0.03, 4.08), p2(0.0, 4.10)], DVec3::ZERO, 24), steel);
    for (turn, on) in [(0.0, red), (FRAC_PI_2, !red)] {
        let t = DMat3::from_rotation_y(turn);
        let base = t * v(0.25, 2.55, 0.0);
        w.block_turned(base + DVec3::Y * 0.52, v(0.20, 1.04, 0.34), 0.02, gold, t);
        w.add(tube(&[v(0.0, 2.75, 0.0), t * v(0.16, 2.75, 0.0)], 0.022, 10), gold);
        w.add(tube(&[v(0.0, 3.42, 0.0), t * v(0.16, 3.42, 0.0)], 0.022, 10), gold);
        for (k, c) in [Vec3::new(4.0, 0.16, 0.06), Vec3::new(3.4, 1.7, 0.05), Vec3::new(0.10, 3.0, 1.1)].into_iter().enumerate() {
            let at = base + t * v(0.10, 0.87 - k as f64 * 0.33, 0.0);
            let lit = (k == 0) == on && k != 1;
            let lens = lathe(&[p2(0.102, 0.0), p2(0.07, 0.022), p2(0.0, 0.032)], DVec3::ZERO, 24);
            w.add(moved(lens, t * DMat3::from_rotation_z(-FRAC_PI_2), at), if lit { Coat { finish: F::Lamp, color: c } } else { Coat { finish: F::Enamel, color: c * 0.045 } });
            // hood
            let hood = crate::works::sheet(20, 3, |p, q| { let a = -0.35 + (PI + 0.70) * p; v(0.19 * q * (0.55 + 0.45 * a.sin().max(0.0)), 0.115 * a.sin(), 0.115 * a.cos()) });
            w.add(moved(hood, t, at), gold);
        }
    }
    for (k, n) in names.into_iter().enumerate() {
        // plates one over the other, each along its own street
        let y = 3.62 + 0.24 * k as f64;
        let long = width(n, 0.125) + 0.16;
        for s in [0.0, PI] {
            let t = DMat3::from_rotation_y(s + if k == 0 { 0.0 } else { FRAC_PI_2 });
            w.add(moved(plate(&crate::works::round_rect(p2(-long * 0.5, -0.10), p2(long * 0.5, 0.10), 0.02), 0.0, 0.006, 0.001), t, v(0.0, y, 0.0) + t * v(0.0, 0.0, 0.066)), coat(F::Enamel, 0.012, 0.11, 0.055));
            w.add(moved(cut(n, 0.125, 0.001), t, v(0.0, y - 0.0625, 0.0) + t * v(0.0, 0.0, 0.0725)), coat(F::Enamel, 0.85, 0.85, 0.82));
        }
    }
    w
}

/// Iron cover with raised squares and a ring.
fn cover() -> PieceMesh {
    let mut m = lathe(&[p2(0.0, 0.0), p2(0.40, 0.0), p2(0.41, -0.004), p2(0.41, -0.03)].iter().rev().copied().collect::<Vec<_>>(), DVec3::ZERO, 48);
    join(&mut m, &lathe(&[p2(0.47, -0.03), p2(0.47, 0.004), p2(0.425, 0.004), p2(0.42, -0.03)], DVec3::ZERO, 48));
    for i in -7i32..=7 {
        for j in -7i32..=7 {
            let (x, z) = (f64::from(i) * 0.052, f64::from(j) * 0.052);
            if x.hypot(z) < 0.375 {
                join(&mut m, &soft_box(v(x - 0.018, -0.002, z - 0.018), v(x + 0.018, 0.007, z + 0.018), 0.003));
            }
        }
    }
    m
}

/// Iron plate with round lenses that light the cellar, 0.9 by 0.6.
fn vault_light(w: &mut Works) -> [u32; 2] {
    let mut iron = soft_box(v(0.003, -0.05, 0.003), v(0.897, 0.0, 0.597), 0.003);
    let mut glass = PieceMesh::default();
    for i in 0..10 {
        for j in 0..6 {
            let at = v(0.063 + 0.086 * f64::from(i), 0.0, 0.075 + 0.090 * f64::from(j) + if i % 2 == 0 { 0.0 } else { 0.02 } - 0.01);
            join(&mut glass, &lathe(&[p2(0.030, -0.01), p2(0.029, 0.003), p2(0.016, 0.0055), p2(0.0, 0.006)], at, 14));
            join(&mut iron, &lathe(&[p2(0.038, -0.004), p2(0.036, 0.004), p2(0.031, 0.004), p2(0.030, -0.004)], at, 14));
        }
    }
    [w.shape(iron, F::CastIron), w.shape(glass, F::Enamel)]
}

/// Everything on the pavements, given the stretches of kerb between the side streets.
fn furniture(city: &mut City, g: &Ground, s: &StationSpec, blocks: &[(f64, f64)]) {
    let c = g.c;
    let w = &mut city.works;
    let lamp = crook_lamp();
    let hyd = w.shape(hydrant(), F::OldPaint);
    let lid = w.shape(cover(), F::CastIron);
    let vault = vault_light(w);
    let st = s.stairs();
    for (b, &(x0, x1)) in blocks.iter().enumerate() {
        for side in [-1.0f64, 1.0] {
            let seed = b as u32 * 10 + u32::from(side > 0.0);
            let stair = |x: f64, more: f64| { let x = x * side; x0 < 0.0 && x1 > 0.0 && x > st.open_from() - 0.6 - more && x < st.top() + 0.4 + more };
            let z = side * (c.kerb + 0.62);
            let n = ((x1 - x0) / 23.0).round().max(1.0) as usize;
            for i in 0..n {
                let mut x = x0 + (x1 - x0) * (i as f64 + 0.5) / n as f64;
                if stair(x, 0.0) {
                    x += 2.0;
                }
                w.append(&lamp, v(x, g.walk(x, z), z), if side > 0.0 { 0.0 } else { PI });
            }
            let x = x0 + (x1 - x0) * 0.30;
            w.stand(hyd, coat(F::OldPaint, 0.022, 0.024, 0.023), v(x, g.walk(x, z), z), if side > 0.0 { 0.0 } else { PI });
            // trees in pits
            let n = ((x1 - x0) / 11.5).round().max(1.0) as usize;
            for i in 0..n {
                let x = x0 + (x1 - x0) * (i as f64 + 0.22) / n as f64;
                if !stair(x, 1.4) && x - x0 > 5.0 {
                    city.trees.push(Spot { at: v(x, g.walk(x, z), side * (c.kerb + 0.95)), yaw: luck(seed, i as u32) * TAU });
                }
            }
            // cars along the kerb
            let mut x = x0 + 8.0;
            let mut k = 0;
            while x < x1 - 9.0 {
                if luck(seed * 31 + k, 850) > 0.30 && !stair(x, 3.5) {
                    city.parking.push(Spot { at: v(x, g.road(x, side * (c.kerb - 1.15)), side * (c.kerb - 1.15)), yaw: if side > 0.0 { 0.0 } else { PI } });
                }
                x += 6.6;
                k += 1;
            }
            // glass set in iron over the cellars, along the shops
            let (a, zb) = (x0 + 9.0, c.line - 1.25);
            for i in 0..((x1 - x0 - 18.0) / 0.9) as usize {
                let x = a + i as f64 * 0.9;
                if luck((x / 7.6).floor() as i32 as u32 ^ seed, 860) < 0.55 || stair(x, 1.0) {
                    continue;
                }
                for j in 0..2 {
                    let z = if side > 0.0 { zb + f64::from(j) * 0.6 } else { -zb - 0.6 - f64::from(j) * 0.6 };
                    let slope = v(g.walk(x - 0.5, z) - g.walk(x + 0.5, z), 1.0, 0.0);
                    let at = v(x, g.walk(x, z + 0.3) + 0.016, z);
                    w.put(vault[0], coat(F::CastIron, 0.07, 0.06, 0.055), at, lie(slope));
                    let q = luck(i as u32, j as u32 + seed) as f32;
                    w.put(vault[1], coat(F::Enamel, 0.26 + 0.10 * q, 0.22 + 0.08 * q, 0.34 + 0.12 * q), at, lie(slope));
                }
            }
        }
    }
    for i in 0..14 {
        let x = -c.half + 9.0 + 14.6 * f64::from(i) + 5.0 * luck(i as u32, 870);
        let z = (luck(i as u32, 871) - 0.5) * 6.0;
        if x < c.half - 4.0 {
            w.stand(lid, coat(F::CastIron, 0.075, 0.066, 0.060), v(x, g.road(x, z) + 0.016, z), luck(i as u32, 872));
        }
    }
    for (k, &m) in c.crosses.iter().enumerate() {
        for sz in [-1.0f64, 1.0] {
            for sx in [-1.0f64, 1.0] {
                let (x, z) = (m + sx * (c.cross_kerb + 1.15), sz * (c.kerb + 1.15));
                let p = signal_post(sx * sz > 0.0, [&c.name, &c.cross_names[k % c.cross_names.len()]]);
                w.append(&p, v(x, g.walk(x, z), z), if sx > 0.0 { if sz > 0.0 { 0.0 } else { FRAC_PI_2 } } else if sz > 0.0 { -FRAC_PI_2 } else { PI });
            }
        }
    }
}

/// The street, its corners and houses, over the station, with the city round it.
#[must_use]
pub fn city(c: &CitySpec, s: &StationSpec, grade: &Grade) -> City {
    let mut t = town(c, s, grade);
    t.works.append(&beyond(c.seed, &[Town { spec: c, grade, at: DVec3::ZERO, yaw: 0.0 }]), DVec3::ZERO, 0.0);
    t.works.tidy();
    t
}

/// The street, its corners and houses alone.
#[must_use]
pub fn town(c: &CitySpec, s: &StationSpec, grade: &Grade) -> City {
    let g = Ground { c, g: grade };
    let mut out = City::default();
    let st = s.stairs();
    let mut blocks = Vec::new();
    let mut at = -c.half;
    for &m in &c.crosses {
        blocks.push((at, m - c.cross_kerb));
        at = m + c.cross_kerb;
    }
    blocks.push((at, c.half));
    let w = &mut out.works;
    setts(w, &g);
    side_streets(w, &g);
    let hole = (p2(st.open_from() - 0.27, st.near - 0.25), p2(st.top() - 0.12, st.far + 0.27));
    for (b, &(x0, x1)) in blocks.iter().enumerate() {
        let (first, last) = (b == 0, b + 1 == blocks.len());
        for side in [-1.0f64, 1.0] {
            let r = 3.0;
            // outline in (x, |z|), corners rounded where a side street meets it
            let mut o = Vec::new();
            let arc = |from: f64, mid: DVec2, o: &mut Vec<DVec2>| o.extend((0..=8).map(|i| mid + DVec2::from_angle(from + FRAC_PI_2 * f64::from(i) / 8.0) * r));
            if first { o.push(p2(x0, c.kerb)) } else { arc(PI, p2(x0 + r, c.kerb + r), &mut o) }
            if last { o.push(p2(x1, c.kerb)) } else { arc(-FRAC_PI_2, p2(x1 - r, c.kerb + r), &mut o) }
            let edge = o.clone();
            o.push(p2(x1, c.line + 0.4));
            o.push(p2(x0, c.line + 0.4));
            let flip = |p: &[DVec2]| -> Vec<DVec2> { if side > 0.0 { p.to_vec() } else { p.iter().rev().map(|q| p2(q.x, -q.y)).collect() } };
            let holes: Vec<Rect> = if x0 < 0.0 && x1 > 0.0 { vec![if side > 0.0 { hole } else { (-hole.1, -hole.0) }] } else { vec![] };
            pavement(w, &g, &flip(&o), &holes, b as u32 * 2 + u32::from(side > 0.0));
            kerb(w, &g, &flip(&edge), b as u32 * 1000);
            // along the side streets
            for (is, x, sx) in [(!first, x0, 1.0), (!last, x1, -1.0)] {
                if !is {
                    continue;
                }
                let deep = c.cross_line - c.cross_kerb;
                let q = (p2(if sx > 0.0 { x } else { x - deep - 0.4 }, c.line + 0.4), p2(if sx > 0.0 { x + deep + 0.4 } else { x }, c.cross_half));
                pavement(w, &g, &flip(&corners(q)), &[], b as u32 * 2 + 50 + u32::from(side > 0.0));
                let l = if sx > 0.0 { vec![p2(x, c.cross_half), p2(x, c.line - 2.4)] } else { vec![p2(x, c.line - 2.4), p2(x, c.cross_half)] };
                kerb(w, &g, &flip(&l), b as u32 * 1000 + 500);
            }
        }
    }
    for turn in [0.0, PI] {
        let mut e = Works::default();
        way_down(&mut e, s, &format!("{} STATION", s.name));
        w.append(&e, DVec3::ZERO, turn);
    }
    houses(&mut out, &g, &blocks);
    furniture(&mut out, &g, s, &blocks);
    out.works.tidy();
    out
}

/// Fills the blocks with houses, corner houses dressed on both streets, and closes the far ends.
fn houses(out: &mut City, g: &Ground, blocks: &[(f64, f64)]) {
    let c = g.c;
    let City { works: w, houses, .. } = out;
    let mut stand = |w: &mut Works, spec: BuildingSpec, at: DVec3, yaw: f64| {
        let first = w.model.pieces.len();
        w.append(&building(&spec), at, yaw);
        houses.push(House { spec, at, yaw, pieces: first..w.model.pieces.len() });
    };
    let mut seed = c.seed * 101;
    let deep = c.cross_line - c.cross_kerb;
    for (b, &(x0, x1)) in blocks.iter().enumerate() {
        let (a, e) = (if b == 0 { x0 } else { x0 + deep }, if b + 1 == blocks.len() { x1 } else { x1 - deep });
        for side in [-1.0f64, 1.0] {
            // 25 ft lots, taken singly, one and a half or two at a time
            let mut lots = Vec::new();
            let mut left = e - a;
            while left > 0.1 {
                seed += 1;
                let want = [7.6, 7.6, 11.4, 15.2][(luck(seed, 3) * 3.99) as usize];
                let wide = if left - want < 7.0 { if left > 16.0 { left * 0.5 } else { left } } else { want };
                lots.push((wide, seed));
                left -= wide;
            }
            let mut x = a;
            let n = lots.len();
            for (i, (wide, seed)) in lots.into_iter().enumerate() {
                let mut s = BuildingSpec::pick(seed, wide, c.depth - 3.0 * luck(seed, 9) * f64::from(u8::from(i > 0 && i + 1 < n)));
                let (low, high) = (i == 0 && b > 0, i + 1 == n && b + 1 < blocks.len());
                // seen from the street, left and right swap on the far side
                (s.left, s.right) = match side > 0.0 {
                    true => (if high { Side::Street } else { Side::Party }, if low { Side::Street } else { Side::Party }),
                    false => (if low { Side::Street } else { Side::Party }, if high { Side::Street } else { Side::Party }),
                };
                let y = g.walk(x, c.line).max(g.walk(x + wide, c.line)) - 0.02;
                if side > 0.0 {
                    stand(w, s, v(x + wide, y, c.line), PI);
                } else {
                    stand(w, s, v(x, y, -c.line), 0.0);
                }
                x += wide;
            }
        }
    }
    // houses on the side streets, behind the corner ones
    for &m in &c.crosses {
        for sz in [-1.0f64, 1.0] {
            for sx in [-1.0f64, 1.0] {
                let (from, to) = (c.line + c.depth, c.cross_half);
                let n = ((to - from) / 8.6).round().max(1.0) as usize;
                let wide = (to - from) / n as f64;
                for i in 0..n {
                    seed += 1;
                    let h = BuildingSpec::pick(seed, wide, 15.0);
                    let (z0, z1) = (sz * (from + i as f64 * wide), sz * (from + (i + 1) as f64 * wide));
                    let (lo, hi) = (z0.min(z1), z0.max(z1));
                    let y = g.walk(m, lo).max(g.walk(m, hi)) - 0.02;
                    // the front looks towards the side street
                    if sx > 0.0 { stand(w, h, v(m + c.cross_line, y, lo), -FRAC_PI_2) } else { stand(w, h, v(m - c.cross_line, y, hi), FRAC_PI_2) }
                }
            }
        }
    }
    // rows across the ends of the streets
    let mut row = |from: f64, to: f64, put: &mut dyn FnMut(BuildingSpec, f64, f64)| {
        let n = ((to - from) / 11.0).round().max(1.0) as usize;
        let wide = (to - from) / n as f64;
        for i in 0..n {
            seed += 1;
            put(BuildingSpec::pick(seed, wide, 14.0), from + i as f64 * wide, wide);
        }
    };
    for s in [-1.0f64, 1.0] {
        let x = s * (c.half + 0.2);
        row(-c.line - 8.0, c.line + 8.0, &mut |h, a, wide| {
            let y = g.walk(x, 0.0);
            stand(w, h, v(x, y, if s > 0.0 { a } else { a + wide }), -s * FRAC_PI_2);
        });
        for &m in &c.crosses {
            row(m - 17.0, m + 17.0, &mut |h, a, wide| {
                let z = s * (c.cross_half + 0.2);
                stand(w, h, v(if s > 0.0 { a + wide } else { a }, g.walk(m, z), z), if s > 0.0 { PI } else { 0.0 });
            });
        }
    }
    // yards
    w.block(v(-c.half - 30.0, 0.0, c.line + 0.4), v(c.half + 30.0, 5.0, c.cross_half + 30.0), 0.0, coat(F::Earth, 0.14, 0.11, 0.08));
    w.block(v(-c.half - 30.0, 0.0, -c.cross_half - 30.0), v(c.half + 30.0, 5.0, -c.line - 0.4), 0.0, coat(F::Earth, 0.14, 0.11, 0.08));
}

/// A finished neighbourhood, for the city beyond to leave room for.
#[derive(Clone, Copy, Debug)]
pub struct Town<'a> {
    pub spec: &'a CitySpec,
    pub grade: &'a Grade,
    pub at: DVec3,
    pub yaw: f64,
}

impl Town<'_> {
    /// Half its reach along the world's X and Z.
    fn reach(&self, more: f64) -> DVec2 {
        let (a, b) = (self.spec.half + more, self.spec.cross_half + more);
        if self.yaw.sin().abs() > 0.5 { p2(b, a) } else { p2(a, b) }
    }
    fn height(&self) -> f64 {
        self.at.y + Ground { c: self.spec, g: self.grade }.walk(0.0, 0.0)
    }
}

/// The city going on: blocks of simpler houses to the edge of sight round all the towns.
///
/// # Panics
/// Without a town.
#[must_use]
pub fn beyond(seed: u32, towns: &[Town]) -> Works {
    let mut w = Works::default();
    let kinds: Vec<(f64, Works)> = (0..14u32).map(|k| {
        let s = BuildingSpec::pick(seed * 977 + k * 13, [7.6, 11.4, 15.2][k as usize % 3], 17.0);
        (s.width, far_building(&BuildingSpec { storeys: s.storeys + if k % 5 == 4 { 4 } else { 0 }, ..s }))
    }).collect();
    let mut places: Vec<Vec<(DVec3, f64)>> = vec![vec![]; kinds.len()];
    let (first, last) = (&towns[0], &towns[towns.len() - 1]);
    // the land rises evenly from one town to the other
    let across = p2(last.at.x - first.at.x, last.at.z - first.at.z);
    let height = |x: f64, z: f64| {
        let t = if towns.len() > 1 { (p2(x - first.at.x, z - first.at.z).dot(across) / across.length_squared()).clamp(0.0, 1.0) } else { 0.0 };
        first.height() + (last.height() - first.height()) * t
    };
    let (mut lo, mut hi) = (p2(f64::MAX, f64::MAX), p2(f64::MIN, f64::MIN));
    for t in towns {
        lo = lo.min(p2(t.at.x, t.at.z));
        hi = hi.max(p2(t.at.x, t.at.z));
    }
    let taken = |a: DVec2, b: DVec2, more: f64| towns.iter().any(|t| {
        let (m, r) = (p2(t.at.x, t.at.z), t.reach(more));
        a.x < m.x + r.x && b.x > m.x - r.x && a.y < m.y + r.y && b.y > m.y - r.y
    });
    let mut seed = seed * 3001;
    let pitch = 52.0;
    let avenues: Vec<f64> = first.spec.crosses.iter().copied().chain([-350.0, -250.0, -150.0, 150.0, 250.0, 350.0, 450.0, 550.0, 650.0, 750.0]).collect();
    for r in (lo.y / pitch).round() as i32 - 9..=(hi.y / pitch).round() as i32 + 9 {
        let z = f64::from(r) * pitch;
        // two rows back to back, one looking each way
        for (z, yaw) in [(z + 17.5, 0.0), (z - 17.5, PI)] {
            let mut x = lo.x - 470.0;
            while x < hi.x + 470.0 {
                seed += 1;
                let k = (luck(seed, 1) * kinds.len() as f64 * 0.9999) as usize;
                let wide = kinds[k].0;
                let (z0, z1) = if yaw == 0.0 { (z - 17.0, z) } else { (z, z + 17.0) };
                let street = avenues.iter().any(|m| x < m + 8.0 && x + wide > m - 8.0);
                if !street && !taken(p2(x, z0), p2(x + wide, z1), 16.0) {
                    let y = height(x, z);
                    places[k].push(if yaw == 0.0 { (v(x, y, z), 0.0) } else { (v(x + wide, y, z), PI) });
                }
                x += if street { 1.5 } else { wide };
            }
        }
    }
    for ((_, h), p) in kinds.iter().zip(places) {
        w.many(h, p);
    }
    // the ground between them, in squares that follow the land and leave the towns out
    let ground = coat(F::Asphalt, 0.11, 0.11, 0.11);
    let mut xs = vec![lo.x - 600.0, hi.x + 600.0];
    let mut zs = vec![lo.y - 600.0, hi.y + 600.0];
    for t in towns {
        let r = t.reach(14.5);
        xs.extend([t.at.x - r.x, t.at.x + r.x]);
        zs.extend([t.at.z - r.y, t.at.z + r.y]);
    }
    for v in [&mut xs, &mut zs] {
        v.sort_by(f64::total_cmp);
        let whole = v.clone();
        for p in whole.windows(2) {
            let n = ((p[1] - p[0]) / 60.0).ceil() as usize;
            v.extend((1..n).map(|i| p[0] + (p[1] - p[0]) * i as f64 / n as f64));
        }
        v.sort_by(f64::total_cmp);
        v.dedup_by(|a, b| (*a - *b).abs() < 0.01);
    }
    for x in xs.windows(2) {
        for z in zs.windows(2) {
            let m = p2((x[0] + x[1]) * 0.5, (z[0] + z[1]) * 0.5);
            if !taken(m, m, 14.5) {
                let y = height(m.x, m.y) - 0.6;
                w.block(v(x[0], y - 2.0, z[0]), v(x[1], y, z[1]), 0.0, ground);
            }
        }
    }
    w
}

/// What lies between the street and the line: made ground, sand and rock. Nobody sees it but in a
/// section; it leaves the station, its stairs and the tunnel free.
#[must_use]
pub fn earth(c: &CitySpec, s: &StationSpec, grade: &Grade) -> Works {
    use crate::station::INVERT;
    let mut w = Works::default();
    let st = s.stairs();
    let l = s.half_length() + 0.3;
    let layers = [(9.0, [0.10, 0.075, 0.055]), (4.3, [0.17, 0.125, 0.080]), (1.4, [0.21, 0.165, 0.11]), (-2.4, [0.13, 0.135, 0.145]), (-9.0, [0.0; 3])];
    let bed = |i: usize, x: f64| layers[i].0 + 0.35 * (x * 0.11 + i as f64 * 1.7).sin() + 0.12 * (x * 0.37 + i as f64).sin();
    // one long piece for each layer, between two heights that may follow the street
    let mut lay = |x0: f64, x1: f64, z0: f64, z1: f64, low: &dyn Fn(f64) -> f64, high: &dyn Fn(f64) -> f64| {
        let n = ((x1 - x0) / 1.5).ceil().max(1.0) as usize;
        for (i, (_, c)) in layers.iter().enumerate().take(layers.len() - 1) {
            let mut run: Vec<(f64, f64, f64)> = Vec::new();
            for k in 0..=n + 1 {
                let x = x0 + (x1 - x0) * k as f64 / n as f64;
                let (a, b) = (bed(i + 1, x).max(low(x)), bed(i, x).min(high(x)));
                if k <= n && b - a > 0.02 {
                    run.push((x, a, b));
                    continue;
                }
                if run.len() > 1 {
                    let mut o: Vec<DVec2> = run.iter().map(|q| p2(q.0, q.1)).collect();
                    o.extend(run.iter().rev().map(|q| p2(q.0, q.2)));
                    w.add(crate::works::pierced(&o, &[], z0, z1), coat(F::Earth, c[0], c[1], c[2]));
                }
                run.clear();
            }
        }
    };
    let far = c.line + 0.3;
    let top = |x: f64| grade.at(x) - 0.26;
    let flat = |y: f64| move |_: f64| y;
    let (a, b) = (st.open_from() - 0.6, st.top() + 0.6);
    lay(-c.half, c.half, -far, far, &flat(-7.0), &flat(INVERT - 0.47));
    for (x0, x1) in [(-c.half, -l), (l, c.half)] {
        lay(x0, x1, -far, far, &flat(COVER + 0.01), &top);
        for s in [-1.0, 1.0] {
            let z = (s * (crate::station::TUNNEL_WALL + 0.5), s * far);
            lay(x0, x1, z.0.min(z.1), z.0.max(z.1), &flat(INVERT - 0.47), &flat(COVER + 0.01));
        }
    }
    for side in [-1.0, 1.0] {
        let span = |z0: f64, z1: f64| ((side * z0).min(side * z1), (side * z0).max(side * z1));
        let (z0, z1) = span(s.wall() + 0.51, far);
        lay(-l, l, z0, z1, &flat(INVERT - 0.47), &flat(COVER + 0.01));
        for (x0, x1, deep) in [(-l, a, far), (a, b, st.near - 0.3), (b, l, far)] {
            let (z0, z1) = span(0.0, deep);
            let (x0, x1) = if side > 0.0 { (x0, x1) } else { (-x1, -x0) };
            lay(x0, x1, z0, z1, &flat(COVER + 0.01), &top);
        }
    }
    w
}
