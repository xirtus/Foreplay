// SPDX-License-Identifier: MPL-2.0
//! What low wedges share. A skin hung on fold lines that run the length of the car, so that a
//! sharp edge is one clean line from nose to tail; a cage of tubes under it; legs, engines of any
//! number of cylinders, and the shells one lies in rather than sits on.

use crate::kit::{Bench, Finish, Tyre, at, blob, boxed, bullet, coil, ellipse, metal, rod, turned};
use crate::shape::{Curve, Mesh, ease, path, polygon, rounded};
use crate::vehicle::{Matter, MatterKind};
use crate::works::beam;
use bevy_math::{Quat, Vec2, Vec3};
use std::f32::consts::{PI, TAU};

/// One fold line: rows of x behind the nose, y out from the middle, z above the road, and 1 where
/// the line itself has a corner, 0 where it bends gently.
pub(crate) type Line = [[f32; 4]];

/// A smooth curve through the rows, broken at its corners.
fn run(k: &Line, x: f32, c: usize) -> f32 {
    let n = k.len();
    let i = k.partition_point(|p| p[0] <= x).clamp(1, n - 1);
    let (a, b) = (k[i - 1], k[i]);
    let h = b[0] - a[0];
    let chord = |i: usize| (k[i][c] - k[i - 1][c]) / (k[i][0] - k[i - 1][0]);
    let slope = |j: usize, other: usize| if j == 0 || j == n - 1 || k[j][3] > 0.5 { 1.5 * chord(i) - 0.5 * inner(k, other, c, chord(i)) } else { (k[j + 1][c] - k[j - 1][c]) / (k[j + 1][0] - k[j - 1][0]) };
    let (p, q) = (slope(i - 1, i), slope(i, i - 1));
    let t = (x - a[0]) / h;
    let (t2, t3) = (t * t, t * t * t);
    (2.0 * t3 - 3.0 * t2 + 1.0) * a[c] + (t3 - 2.0 * t2 + t) * h * p + (3.0 * t2 - 2.0 * t3) * b[c] + (t3 - t2) * h * q
}

/// The slope at the far end of a piece, for a piece that starts at a corner.
fn inner(k: &Line, j: usize, c: usize, chord: f32) -> f32 {
    if j == 0 || j == k.len() - 1 || k[j][3] > 0.5 { chord } else { (k[j + 1][c] - k[j - 1][c]) / (k[j + 1][0] - k[j - 1][0]) }
}

/// A body hung on its fold lines, from the middle of the car outward and down.
pub(crate) struct Drape {
    pub lines: &'static [&'static Line],
    /// Radius of the fold at each line; the first is the middle and has none.
    pub round: &'static [f32],
    /// How far each strip between two lines stands out in its middle, metres. A first value below nought makes the middle of the car level, without a ridge.
    pub crown: &'static [f32],
    /// Rows of cells across each strip.
    pub cells: &'static [usize],
    pub from: f32,
    pub to: f32,
    /// Corners along the lines are eased over this much.
    pub soft: f32,
    /// How far the face of nose and tail stands behind `from` and before `to`, at (y, z).
    pub nose: fn(f32, f32) -> f32,
    pub tail: fn(f32, f32) -> f32,
    /// Over what length the sides follow the shape of nose and tail.
    pub fade: [f32; 2],
    /// Radius where the skin turns into the faces of nose and tail.
    pub brim: [f32; 2],
}

const TURN: usize = 7;

impl Drape {
    /// Where line `j` runs at a station.
    pub fn line(&self, j: usize, x: f32) -> Vec2 {
        let k = self.lines[j];
        let one = |x: f32| {
            let (a, b) = (k[0][0], k[k.len() - 1][0]);
            if x < a {
                Vec2::new(2.0 * k[0][1] - run(k, 2.0 * a - x, 1), 2.0 * k[0][2] - run(k, 2.0 * a - x, 2))
            } else if x > b {
                Vec2::new(2.0 * k[k.len() - 1][1] - run(k, 2.0 * b - x, 1), 2.0 * k[k.len() - 1][2] - run(k, 2.0 * b - x, 2))
            } else {
                Vec2::new(run(k, x, 1), run(k, x, 2))
            }
        };
        if !k.iter().any(|p| p[3] > 0.5 && (p[0] - x).abs() < self.soft) {
            return one(x);
        }
        let d = self.soft / 3.0;
        (one(x - 2.0 * d) + one(x + 2.0 * d)) / 9.0 + (one(x - d) + one(x + d)) * 2.0 / 9.0 + one(x) / 3.0
    }

    /// Half of the section at a station, from the middle of the top to the lower edge.
    pub fn section(&self, x: f32) -> Vec<Vec2> {
        let p: Vec<Vec2> = (0..self.lines.len()).map(|j| self.line(j, x)).collect();
        let n = p.len();
        let cut = |j: usize| if j == 0 || j == n - 1 { 0.0 } else { self.round[j].min(0.42 * p[j].distance(p[j - 1])).min(0.42 * p[j].distance(p[j + 1])) };
        let strip = |j: usize, t: f32| {
            let (a, b) = (p[j], p[j + 1]);
            let d = (b - a).normalize_or_zero();
            let out = if self.crown[j] < 0.0 { 0.25 * (a.y - b.y) } else { self.crown[j] };
            a.lerp(b, t) + Vec2::new(-d.y, d.x) * (out * 4.0 * t * (1.0 - t))
        };
        let mut out = vec![];
        for j in 0..n - 1 {
            let len = p[j].distance(p[j + 1]).max(1e-6);
            let (a, b) = (cut(j) / len, 1.0 - cut(j + 1) / len);
            let m = self.cells[j];
            for i in 0..=m {
                out.push(strip(j, a + (b - a) * i as f32 / m as f32));
            }
            if j + 2 < n {
                let (s, e) = (strip(j, b), strip(j + 1, cut(j + 1) / p[j + 1].distance(p[j + 2]).max(1e-6)));
                let c = strip(j, 1.0);
                for i in 1..TURN {
                    let t = i as f32 / TURN as f32;
                    out.push(s * (1.0 - t) * (1.0 - t) + c * 2.0 * t * (1.0 - t) + e * t * t);
                }
            }
        }
        out[0].x = 0.0;
        out
    }

    fn shift(&self, x: f32, y: f32, z: f32) -> f32 {
        (self.nose)(y, z) * ease(self.from + self.fade[0], self.from, x) - (self.tail)(y, z) * ease(self.to - self.fade[1], self.to, x)
    }

    /// The station whose section passes through a place.
    fn station(&self, x: f32, y: f32, z: f32) -> f32 {
        let mut s = x;
        for _ in 0..12 {
            s += 0.8 * (x - s - self.shift(s, y, z));
        }
        s.clamp(self.from, self.to)
    }

    /// Height of the skin at a place seen from above.
    pub fn top(&self, x: f32, y: f32) -> f32 {
        let y = y.abs();
        let mut z = self.line(0, x.clamp(self.from, self.to)).y;
        for _ in 0..4 {
            let s = self.section(self.station(x, y, z));
            z = s.windows(2).find(|w| w[0].x <= y && w[1].x > y).map_or(s[s.len() / 2].y, |w| w[0].y + (w[1].y - w[0].y) * (y - w[0].x) / (w[1].x - w[0].x).max(1e-6));
        }
        z
    }

    /// How far out the skin stands at a place seen from the side.
    pub fn side(&self, x: f32, z: f32) -> f32 {
        let mut y = 0.8;
        for _ in 0..4 {
            let s = self.section(self.station(x, y, z));
            let low = s[s.len() - 1].y;
            y = s.windows(2).filter(|w| (w[0].y - z) * (w[1].y - z) <= 0.0 && w[0].y != w[1].y).map(|w| w[0].x + (w[1].x - w[0].x) * (z - w[0].y) / (w[1].y - w[0].y)).fold(if z < low { s[s.len() - 1].x } else { 0.0 }, f32::max);
        }
        y
    }

    /// The left half in cells of about `cell`; `put` places x, y, z on the car.
    pub fn half(&self, cell: f32, put: impl Fn(f32, f32, f32) -> Vec3) -> Mesh {
        let (a, b) = (self.from + self.brim[0], self.to - self.brim[1]);
        let n = ((b - a) / cell) as usize;
        let mut rows: Vec<f32> = (0..=n).map(|i| a + (b - a) * i as f32 / n as f32).collect();
        for k in self.lines.iter().flat_map(|l| l.iter()).filter(|k| k[3] > 0.5) {
            rows.extend([-1.0f32, -0.66, -0.33, 0.0, 0.33, 0.66, 1.0].map(|d| k[0] + d * self.soft));
        }
        rows.retain(|x| (a..=b).contains(x));
        rows.sort_by(f32::total_cmp);
        rows.dedup_by(|x, y| (*x - *y).abs() < 0.0012);
        let place = |x: f32, p: Vec2| put(x + self.shift(x, p.x, p.y), p.x, p.y);
        let net: Vec<Vec<Vec3>> = rows.iter().map(|&x| self.section(x).into_iter().map(|p| place(x, p)).collect()).collect();
        let sheet = |net: &[Vec<Vec3>]| {
            let (nu, nv) = (net.len() - 1, net[0].len() - 1);
            Mesh::grid(nu, nv, |s, t| net[(s * nu as f32).round() as usize][(t * nv as f32).round() as usize])
        };
        let mut m = sheet(&net);
        // both faces: the brim rolls over, then rows draw in to a line across the middle
        for tail in [false, true] {
            let (end, r) = if tail { (self.to, self.brim[1]) } else { (self.from, self.brim[0]) };
            let near = self.section(if tail { b } else { a });
            let rim = self.section(end);
            let low = rim[rim.len() - 1];
            let wide = rim.iter().map(|p| p.x).fold(0.0, f32::max);
            let high = rim[rim.len() / 3].y;
            let half = 0.5 * (high - low.y).abs();
            let heart = |p: Vec2| Vec2::new(p.x.min(wide - half), low.y + half);
            let mut all: Vec<Vec<Vec3>> = vec![];
            let mut edge: Vec<(Vec2, Option<Vec2>)> = rim.iter().zip(&near).map(|(p, q)| (*p, Some(*q))).collect();
            let under = (low.x / cell) as usize;
            edge.extend((1..=under).map(|i| (Vec2::new(low.x * (1.0 - i as f32 / under as f32), low.y), None)));
            for (p, q) in edge {
                let h = heart(p);
                let start = p.lerp(h, (r / p.distance(h).max(1e-4)).min(0.6));
                let mut col = vec![];
                let from = q.map_or_else(|| place(end, p), |q| place(if tail { b } else { a }, q));
                let (mid, to) = (if q.is_some() { place(end, p) } else { place(end, p.lerp(start, 0.5)) }, place(end, start));
                for i in 0..=TURN {
                    let t = i as f32 / TURN as f32;
                    col.push(from * (1.0 - t) * (1.0 - t) + mid * 2.0 * t * (1.0 - t) + to * t * t);
                }
                for i in 1..=12 {
                    col.push(place(end, start.lerp(h, i as f32 / 12.0)));
                }
                all.push(col);
            }
            let deep = all[0].len();
            let net: Vec<Vec<Vec3>> = (0..deep).map(|i| all.iter().map(|c| c[if tail { i } else { deep - 1 - i }]).collect()).collect();
            m.add(&sheet(&net));
        }
        m.weld(5e-5)
    }

    /// The face of the nose (or tail) at (y, z), as an x.
    pub fn end(&self, y: f32, z: f32, tail: bool) -> f32 {
        if tail { self.to - (self.tail)(y.abs(), z) } else { self.from + (self.nose)(y.abs(), z) }
    }
}

/// Distance to an outline of any length; negative inside.
pub(crate) fn poly(q: Vec2, v: &[[f32; 2]], round: f32) -> f32 {
    let mut k = [Vec2::ZERO; 32];
    for (a, b) in k.iter_mut().zip(v) {
        *a = Vec2::from(*b);
    }
    polygon(q, &k[..v.len()], round)
}

/// Distance to an upright rounded box given by its corners.
pub(crate) fn square(q: Vec2, lo: [f32; 2], hi: [f32; 2], round: f32) -> f32 {
    let (lo, hi) = (Vec2::from(lo), Vec2::from(hi));
    rounded(q - (lo + hi) * 0.5, (hi - lo) * 0.5, round)
}

pub(crate) fn mild() -> Matter {
    metal(1.9e8, 3.2e8, 0.75)
}
pub(crate) fn hot() -> Matter {
    metal(2.8e8, 4.3e8, 0.52)
}
pub(crate) fn alloy() -> Matter {
    Matter { density: 2700.0, young: 7.0e10, poisson: 0.33, rate_c: 0.0, ..metal(1.3e8, 2.4e8, 0.35) }
}
pub(crate) fn grp() -> Matter {
    // glass mat in resin: springs back until it cracks
    Matter { kind: MatterKind::Metal, density: 1700.0, young: 9.0e9, poisson: 0.32, yield_curve: vec![[0.0, 9.0e7], [0.02, 9.5e7]], fail_strain: 0.025, ..Matter::default() }
}
pub(crate) fn plastic() -> Matter {
    Matter { density: 1050.0, young: 1.5e9, poisson: 0.4, yield_curve: vec![[0.0, 2.2e7], [0.5, 3.4e7]], fail_strain: 0.8, ..metal(1.0, 1.0, 1.0) }
}

/// The cage under a wedge: stations and heights its tubes run between, x behind the nose.
#[derive(Clone, Copy)]
pub(crate) struct Cage {
    pub axle: f32,
    pub rear: f32,
    /// Where the rails begin and end.
    pub nose: f32,
    pub tail: f32,
    /// Upper rail heights: at the nose, over the front axle, over the rear axle, at the tail.
    pub high: [f32; 4],
    /// Lower rail heights at the same places.
    pub low: [f32; 4],
    /// Half the distance between the front rails, and between the rear.
    pub rail: [f32; 2],
    /// Feet of the walls before and behind the people.
    pub scuttle: f32,
    pub wall: f32,
    /// Upper tubes of the two walls: x, half width, height.
    pub scuttle_top: [f32; 3],
    pub wall_top: [f32; 3],
    /// The sill: how far out, how high, half its height.
    pub sill: [f32; 3],
    pub floor: f32,
    /// Radius of the wheel housings, front and rear, and their height above the road.
    pub tub: [f32; 2],
    pub hub: [f32; 2],
    /// Kilograms of tube, all told.
    pub mass: f32,
}

/// Name, course, half width, half height and wall in millimetres.
type Tube = (&'static str, Vec<[f32; 3]>, f32, f32, f32);

impl Cage {
    /// Tubes, floor, walls and wheel housings; `side` tells how far out the skin stands.
    pub fn build(&self, b: &mut Bench, side: impl Fn(f32, f32) -> f32, top: impl Fn(f32, f32) -> f32) {
        let k = *self;
        let c = |x: f32, y: f32, z: f32| at(x - k.axle, y, z);
        let steel = metal(2.9e8, 4.3e8, 0.45);
        let [n1, a1, r1, t1] = k.high;
        let [n0, a0, r0, t0] = k.low;
        let [yf, yr] = k.rail;
        let [ys, zs, hs] = k.sill;
        let (sx, sy, sz) = (k.scuttle_top[0], k.scuttle_top[1], k.scuttle_top[2]);
        let (wx, wy, wz) = (k.wall_top[0], k.wall_top[1], k.wall_top[2]);
        let kick = 0.5 * (k.nose + k.axle);
        b.stage = 0;
        let mut tubes: Vec<Tube> = vec![
            ("front lower tube ~", vec![[k.nose, yf - 0.02, n0], [kick, yf + 0.012, 0.5 * (n0 + a0) + 0.012], [k.axle, yf, a0], [k.scuttle, yf + 0.02, zs]], 0.030, 0.034, 2.2),
            ("front upper tube ~", vec![[k.nose + 0.10, yf - 0.02, n1], [k.axle, yf, a1], [0.5 * (k.axle + sx) + 0.05, yf + 0.01, 0.5 * (a1 + sz) - 0.01], [sx - 0.01, yf + 0.03, sz - 0.03]], 0.022, 0.024, 1.8),
            ("front post ~", vec![[k.nose + 0.11, yf - 0.014, n0 + 0.02], [k.nose + 0.115, yf - 0.014, n1 - 0.01]], 0.018, 0.018, 1.6),
            ("front brace ~", vec![[k.axle - 0.12, yf, a0 + 0.02], [k.axle - 0.12, yf, 0.5 * (a0 + a1)], [k.axle - 0.10, yf, a1 - 0.012]], 0.018, 0.022, 1.8),
            ("front lower crossmember", vec![[k.nose + 0.02, -yf, n0], [k.nose + 0.02, yf, n0]], 0.018, 0.018, 1.6),
            ("front upper crossmember", vec![[k.nose + 0.13, -yf, n1], [k.nose + 0.13, yf, n1]], 0.018, 0.018, 1.6),
            ("front axle crossmember", vec![[k.axle, -yf, a0], [k.axle, yf, a0]], 0.028, 0.024, 2.0),
            ("sill tube ~", vec![[k.scuttle - 0.03, ys, zs], [0.5 * (k.scuttle + k.wall), ys + 0.004, zs], [k.wall + 0.06, ys, zs]], 0.032, hs, 2.4),
            ("scuttle lower tube", vec![[k.scuttle, -ys + 0.01, zs], [k.scuttle, 0.0, zs], [k.scuttle, ys - 0.01, zs]], 0.024, 0.030, 2.0),
            ("scuttle upper tube", vec![[sx + 0.05, -sy, sz - 0.02], [sx, -0.5 * sy, sz], [sx - 0.01, 0.0, sz + 0.004], [sx, 0.5 * sy, sz], [sx + 0.05, sy, sz - 0.02]], 0.024, 0.022, 1.8),
            ("scuttle leg ~", vec![[k.scuttle, yf + 0.03, zs + 0.01], [0.5 * (k.scuttle + sx), yf + 0.03, 0.5 * (zs + sz)], [sx, yf + 0.03, sz - 0.01]], 0.020, 0.020, 1.8),
            ("hinge post ~", vec![[k.scuttle + 0.02, ys - 0.005, zs + 0.02], [0.5 * (k.scuttle + sx) + 0.03, 0.5 * (ys + sy), 0.5 * (zs + sz)], [sx + 0.05, sy, sz - 0.02]], 0.026, 0.030, 2.0),
            ("floor cross tube front", vec![[k.scuttle + 0.36, -ys, k.floor - 0.005], [k.scuttle + 0.36, 0.0, k.floor - 0.005], [k.scuttle + 0.36, ys, k.floor - 0.005]], 0.018, 0.014, 1.8),
            ("floor cross tube rear", vec![[k.wall - 0.38, -ys, k.floor - 0.005], [k.wall - 0.38, 0.0, k.floor - 0.005], [k.wall - 0.38, ys, k.floor - 0.005]], 0.018, 0.014, 1.8),
            ("tunnel tube ~", vec![[k.scuttle, 0.085, k.floor + 0.012], [0.5 * (k.scuttle + k.wall), 0.085, k.floor + 0.012], [k.wall, 0.085, k.floor + 0.012]], 0.014, 0.014, 1.8),
            ("rear wall lower tube", vec![[k.wall, -ys + 0.01, zs], [k.wall, 0.0, zs], [k.wall, ys - 0.01, zs]], 0.024, 0.030, 2.0),
            ("rear wall upper tube", vec![[wx, -wy, wz], [wx, 0.0, wz], [wx, wy, wz]], 0.022, 0.022, 1.8),
            ("lock post ~", vec![[k.wall + 0.02, ys - 0.005, zs + 0.02], [0.5 * (k.wall + wx) + 0.01, 0.5 * (ys + wy), 0.5 * (zs + wz)], [wx, wy, wz]], 0.026, 0.028, 2.0),
            ("rear lower tube ~", vec![[k.wall, yr, zs], [0.5 * (k.wall + k.rear), yr, 0.5 * (zs + r0)], [k.rear, yr, r0], [k.tail, yr - 0.02, t0]], 0.024, 0.028, 2.0),
            ("rear upper tube ~", vec![[wx, yr, wz - 0.02], [k.rear, yr, r1], [k.tail, yr - 0.02, t1]], 0.022, 0.022, 1.8),
            ("rear brace ~", vec![[k.rear, yr, r0 + 0.02], [k.rear, yr, 0.5 * (r0 + r1)], [k.rear, yr, r1 - 0.01]], 0.020, 0.022, 1.8),
            ("tail crossmember", vec![[k.tail, -yr, t1], [k.tail, 0.0, t1], [k.tail, yr, t1]], 0.020, 0.020, 1.8),
            ("tail lower crossmember", vec![[k.tail - 0.01, -yr, t0], [k.tail - 0.01, 0.0, t0], [k.tail - 0.01, yr, t0]], 0.020, 0.020, 1.8),
            ("tail post ~", vec![[k.tail, yr - 0.02, t0 + 0.01], [k.tail, yr - 0.02, t1 - 0.005]], 0.018, 0.016, 1.6),
        ];
        let mass: Vec<f32> = tubes.iter().map(|(n, l, w, h, mm)| {
            let long: f32 = l.windows(2).map(|p| Vec3::from(p[0]).distance(Vec3::from(p[1]))).sum();
            long * (w + h) * mm * if n.contains('~') { 2.0 } else { 1.0 }
        }).collect();
        let all: f32 = mass.iter().sum();
        for ((n, l, w, h, mm), m) in tubes.drain(..).zip(mass) {
            let l: Vec<Vec3> = l.iter().map(|p| c(p[0], p[1], p[2])).collect();
            b.sheet(n, beam(&l, w, h), Finish::Under, mm, k.mass * m / all / if n.contains('~') { 2.0 } else { 1.0 }, &steel);
        }
        // floor and walls
        b.stage = 1;
        b.sheet("floor", Mesh::grid(66, 70, |s, t| {
            let (x, y) = (k.scuttle + 0.010 + (k.wall - k.scuttle - 0.02) * s, (t * 2.0 - 1.0) * (ys - 0.02));
            let hump = 0.110 * ease(0.150, 0.085, y.abs());
            c(x, y, k.floor + 0.014 + hump + 0.004 * ((x * 70.0).sin() * 3.0).clamp(-1.0, 1.0) * ease(0.17, 0.20, y.abs()) * ease(ys - 0.04, ys - 0.09, y.abs()))
        }), Finish::Under, 1.0, 13.0, &mild());
        let wall = |x: [f32; 2], z: [f32; 2], y: [f32; 2]| Mesh::grid(34, 60, move |s, t| {
            let wide = y[0] + (y[1] - y[0]) * s;
            let bead = 0.006 * ((s * 24.0).sin() * 3.0).clamp(-1.0, 1.0) * ease(0.04, 0.10, s) * ease(0.96, 0.9, s);
            c(x[0] + (x[1] - x[0]) * s + bead, (t * 2.0 - 1.0) * wide, z[0] + (z[1] - z[0]) * s)
        });
        b.sheet("front bulkhead", wall([k.scuttle - 0.004, sx - 0.026], [k.floor + 0.02, sz - 0.004], [ys - 0.03, sy - 0.01]), Finish::Under, 0.9, 6.0, &mild());
        b.sheet("engine bulkhead", wall([k.wall + 0.004, wx + 0.026], [k.floor + 0.02, wz + 0.004], [ys - 0.03, wy - 0.01]), Finish::Alloy, 1.6, 5.5, &alloy());
        for (i, (n, x)) in [("front wheel tub ~", k.axle), ("rear wheel tub ~", k.rear)].into_iter().enumerate() {
            let (q, hub, inside) = (k.tub[i], k.hub[i], k.rail[i] + 0.040);
            b.sheet(n, Mesh::grid(52, 22, |s, t| {
                let w = PI * s;
                let x = x - q * w.cos();
                let y = |z: f32| inside + (side(x, z.max(0.3)) - 0.022 - inside).max(0.02) * t;
                let z = hub + q * w.sin();
                // never through the skin above it
                let z = z.min(top(x, y(z)) - 0.030).max(hub);
                c(x, y(z), z)
            }), Finish::Black, 1.0, 2.6, &mild());
        }
        b.stage = 7;
        b.sheet("undertray", Mesh::grid(30, 40, |s, t| c(k.nose + 0.04 + (k.axle - 0.22 - k.nose) * s, (t * 2.0 - 1.0) * yf, n0 + (a0 - n0) * s - 0.040)), Finish::Black, 1.2, 1.8, &alloy());
        for (x, y, reach, kn) in [
            ("front lower crossmember", "front lower tube ~", 0.06, 24.0), ("front upper crossmember", "front upper tube ~", 0.06, 24.0), ("front axle crossmember", "front lower tube ~", 0.06, 32.0),
            ("front post ~", "front lower tube ~", 0.05, 18.0), ("front post ~", "front upper tube ~", 0.05, 18.0), ("front brace ~", "front lower tube ~", 0.05, 25.0), ("front brace ~", "front upper tube ~", 0.05, 25.0),
            ("front lower tube ~", "scuttle lower tube", 0.06, 42.0), ("front upper tube ~", "scuttle upper tube", 0.08, 34.0), ("scuttle leg ~", "scuttle lower tube", 0.05, 28.0), ("scuttle leg ~", "scuttle upper tube", 0.06, 28.0),
            ("scuttle lower tube", "sill tube ~", 0.06, 46.0), ("hinge post ~", "sill tube ~", 0.06, 36.0), ("hinge post ~", "scuttle upper tube", 0.06, 34.0),
            ("floor cross tube front", "sill tube ~", 0.09, 25.0), ("floor cross tube rear", "sill tube ~", 0.09, 25.0), ("tunnel tube ~", "scuttle lower tube", 0.07, 21.0), ("tunnel tube ~", "rear wall lower tube", 0.07, 21.0),
            ("rear wall lower tube", "sill tube ~", 0.06, 46.0), ("lock post ~", "sill tube ~", 0.06, 36.0), ("lock post ~", "rear wall upper tube", 0.06, 32.0),
            ("rear lower tube ~", "rear wall lower tube", 0.06, 42.0), ("rear upper tube ~", "rear wall upper tube", 0.07, 34.0), ("rear brace ~", "rear lower tube ~", 0.07, 25.0), ("rear brace ~", "rear upper tube ~", 0.05, 25.0),
            ("tail crossmember", "rear upper tube ~", 0.06, 24.0), ("tail lower crossmember", "rear lower tube ~", 0.06, 24.0), ("tail post ~", "rear lower tube ~", 0.05, 20.0), ("tail post ~", "rear upper tube ~", 0.05, 20.0),
            ("floor", "sill tube ~", 0.09, 7.0), ("floor", "floor cross tube front", 0.05, 6.0), ("floor", "floor cross tube rear", 0.05, 6.0), ("floor", "scuttle lower tube", 0.08, 7.0), ("floor", "rear wall lower tube", 0.08, 7.0),
            ("front bulkhead", "scuttle lower tube", 0.06, 6.0), ("front bulkhead", "scuttle upper tube", 0.06, 6.0), ("front bulkhead", "scuttle leg ~", 0.06, 6.0), ("engine bulkhead", "rear wall lower tube", 0.06, 6.0), ("engine bulkhead", "rear wall upper tube", 0.06, 6.0), ("engine bulkhead", "lock post ~", 0.09, 6.0),
            ("front wheel tub ~", "front upper tube ~", 0.13, 5.0), ("rear wheel tub ~", "rear upper tube ~", 0.13, 5.0), ("undertray", "front lower tube ~", 0.06, 3.0),
        ] {
            b.weld(x, y, reach, if kn < 10.0 { 0.06 } else { 0.022 }, kn);
        }
    }
}

/// One axle: wishbones, upright, disc, caliper, spring and damper, bar, tyre and wheel.
pub(crate) struct Legs<'a> {
    pub axle: &'a str,
    /// Its middle, on the ground plane of the hub.
    pub place: Vec3,
    pub track: f32,
    pub tyre: Tyre,
    /// Where the arms begin, and the heights of the upper and lower ones there.
    pub inner: f32,
    pub arms: [f32; 2],
    /// Top of the damper.
    pub top: f32,
    /// Gas spheres instead of coil springs.
    pub gas: bool,
    pub wheel: &'a Mesh,
    pub nuts: &'a Mesh,
    pub rim: Finish,
    pub cap: Finish,
}

impl Legs<'_> {
    pub fn build(&self, b: &mut Bench) {
        let front = self.axle == "front";
        let o = |u: f32, y: f32, z: f32| Vec3::new(y, z, self.place.z - u);
        let g = format!("{} ~ corner", self.axle);
        let name = |n: &str| format!("{} {n} ~", self.axle);
        let hub = o(0.0, self.track * 0.5 - 0.075, self.tyre.hub);
        let k = self.tyre.bead / 0.181;
        let (up, lo) = (hub + Vec3::new(-0.030, 0.112 * k, 0.0), hub + Vec3::new(-0.020, -0.108 * k, 0.0));
        b.stage = 2;
        for (n, z, tip, w, m, s) in [("upper wishbone", self.arms[0], up, 0.011f32, 1.7, 0.10), ("lower wishbone", self.arms[1], lo, 0.014, 2.6, 0.15)] {
            b.lump(&name(n), rod(o(-s, self.inner, z), tip, w).with(&rod(o(s, self.inner, z), tip, w)).with(&blob(Vec3::splat(0.022)).moved(tip)), Finish::Black, m, &g);
        }
        b.inner(&name("upright"), Mesh::tube(&path(&[lo, hub - Vec3::X * 0.018, up], 0.01), 0.024, 16).with(&rod(hub - Vec3::X * 0.05, hub + Vec3::X * 0.075, 0.034)), Finish::Iron, 7.0, &g);
        let q = 0.136 * k;
        b.inner(&name("brake disc"), turned(hub + Vec3::X * 0.004, Vec3::X, &[[0.0, 0.060], [0.0, q], [0.007, q], [0.007, q - 0.01], [0.014, q - 0.01], [0.014, q], [0.021, q], [0.021, 0.070], [0.050, 0.066], [0.050, 0.0]], 80), Finish::Steel, 6.0, &g);
        b.inner(&name("caliper"), boxed(hub + Vec3::new(0.014, 0.040, if front { -0.80 * q } else { 0.80 * q }), [0.040, 0.060, 0.030], 0.012), Finish::Iron, 3.2, &g);
        let (p, t) = (lo + Vec3::new(-0.055, 0.020, 0.0), o(0.0, self.inner + 0.020, self.top));
        if self.gas {
            b.inner(&name("suspension cylinder"), rod(p, p.lerp(t, 0.80), 0.021).with(&rod(p, t, 0.009)), Finish::Black, 3.0, &g);
            b.inner(&name("gas sphere"), blob(Vec3::splat(0.052)).moved(t).with(&turned(t, (t - p).normalize(), &[[-0.006, 0.0], [-0.006, 0.0545], [0.006, 0.0545], [0.006, 0.0]], 40)), Finish::Second, 2.4, &g);
        } else {
            b.inner(&name("damper"), rod(p, p.lerp(t, 0.60), 0.022).with(&rod(p, t, 0.008)), Finish::Amber, 2.0, &g);
            b.inner(&name("spring"), coil(p.lerp(t, 0.25), t, 0.040, 0.0055, 7.0), Finish::Black, 1.8, &g);
        }
        let s = if front { 1.0 } else { -1.0 };
        b.inner(&name("roll bar"), Mesh::tube(&path(&[lo + Vec3::new(-0.06, 0.02, 0.05 * s), o(0.16 * -s, self.inner + 0.03, self.arms[1] + 0.05), o(0.18 * -s, 0.0, self.arms[1] + 0.05)], 0.012), 0.009, 10), Finish::Black, 1.8, &g);
        b.inner(&name("brake hose"), Mesh::tube(&path(&[hub + Vec3::new(0.0, 0.08, 0.02), hub + Vec3::new(-0.09, 0.05, 0.05), o(-0.05, self.inner, self.arms[1] + 0.09)], 0.01), 0.005, 8), Finish::Rubber, 0.2, &g);
        b.stage = 10;
        let to = o(0.0, self.track * 0.5, self.tyre.hub);
        b.lump(&name("tyre"), self.tyre.mesh().moved(to), Finish::Tyre, 38.0 * self.tyre.r * self.tyre.wide + 6.5, &g);
        b.inner(&name("wheel"), self.wheel.clone().moved(to), self.rim, 7.5, &g);
        b.inner(&name("wheel nuts"), self.nuts.clone().moved(to), self.cap, 0.6, &g);
    }

    /// Bolts that hold the arms to the rails of a [`Cage`].
    pub fn hold(&self, b: &mut Bench) {
        let o = |u: f32, z: f32| Vec3::new(self.inner, z, self.place.z - u);
        for s in [-1.0f32, 1.0] {
            b.bolt(&format!("{} lower wishbone ~", self.axle), &format!("{} lower tube ~", self.axle), o(0.13 * s, self.arms[1]), 26.0);
            b.bolt(&format!("{} upper wishbone ~", self.axle), &format!("{} upper tube ~", self.axle), o(0.09 * s, self.arms[0]), 24.0);
        }
    }
}

/// An engine with one or two rows of cylinders, as the lump "engine".
pub(crate) struct Mill {
    /// The crank's middle, and how the engine lies: its own axes are x along the crank toward the
    /// pulleys, y up, z to its right.
    pub place: Vec3,
    pub turn: Quat,
    /// Cylinders in a row, their spacing, and how far each row leans.
    pub row: usize,
    pub pitch: f32,
    pub lean: &'static [f32],
    /// Crank to the top of the block.
    pub tall: f32,
    /// Open trumpets on top, or a filter box beside.
    pub trumpets: bool,
    pub covers: Finish,
    pub mass: f32,
}

impl Mill {
    pub fn build(&self, b: &mut Bench) {
        let w = |p: Vec3| self.place + self.turn * p;
        let to = |m: Mesh| m.turned(self.turn).moved(self.place);
        let half = 0.5 * self.row as f32 * self.pitch + 0.03;
        let bore = 0.42 * self.pitch;
        let m = self.mass;
        let v = self.lean.len() > 1;
        let mut block = Mesh::block(Vec3::new(half, 0.080, 0.110), 0.02).with(&Mesh::block(Vec3::new(half, 0.045, 0.095), 0.02).moved(-Vec3::Y * 0.095));
        for &a in self.lean {
            let q = Quat::from_rotation_x(a);
            block.add(&Mesh::block(Vec3::new(half - 0.004, 0.5 * self.tall, bore + 0.012), 0.012).moved(Vec3::Y * 0.5 * self.tall).turned(q));
            for i in 0..=self.row {
                // ribs between the cylinders
                block.add(&Mesh::block(Vec3::new(0.004, 0.42 * self.tall, bore + 0.018), 0.003).moved(Vec3::new((i as f32 - 0.5 * self.row as f32) * self.pitch, 0.52 * self.tall, 0.0)).turned(q));
            }
        }
        b.lump("engine block", to(block), Finish::Iron, 0.52 * m, "engine");
        let mut fins = Mesh::block(Vec3::new(half - 0.02, 0.022, 0.085), 0.01).moved(-Vec3::Y * 0.158);
        for i in 0..9 {
            fins.add(&Mesh::block(Vec3::new(half - 0.03, 0.028, 0.0015), 0.001).moved(Vec3::new(0.0, -0.160, -0.07 + 0.0175 * i as f32)));
        }
        b.lump("oil pan", to(fins), Finish::Alloy, 0.035 * m, "engine");
        for (i, &a) in self.lean.iter().enumerate() {
            let n = |n: &str| if v { format!("{n} {}", ["left", "right"][i]) } else { n.to_string() };
            let q = Quat::from_rotation_x(a);
            let k = |x: f32, up: f32, out: f32| q * Vec3::new(x, self.tall + up, out);
            // which way its exhaust goes
            let s = if v { a.signum() } else { 1.0 };
            let share = 1.0 / self.lean.len() as f32;
            b.lump(&n("cylinder head"), to(Mesh::block(Vec3::new(half, 0.045, bore + 0.030), 0.012).moved(Vec3::Y * (self.tall + 0.045)).turned(q)), Finish::Alloy, 0.12 * m * share, "engine");
            // a cover for each camshaft, crackled, with its nuts
            let mut lid = Mesh::default();
            let mut nuts = Mesh::default();
            for c in [-1.0f32, 1.0] {
                let z = c * (bore * 0.62 + 0.004);
                lid.add(&Mesh::grid(60, 18, |p, t| {
                    let (p, g) = (p * 2.0 - 1.0, (t * PI).sin_cos());
                    let e = (1.0 - p.abs().powi(14)).max(0.0).powf(0.5);
                    let rib = 1.0 + 0.045 * ((g.1 * 22.0).sin() * 3.0).clamp(-1.0, 1.0) * ease(0.96, 0.90, p.abs());
                    k(half * p, 0.088 + 0.040 * g.0 * e * rib, z - 0.036 * g.1 * e)
                }));
                for i in 0..=self.row {
                    let x = (i as f32 / self.row as f32 * 2.0 - 1.0) * (half - 0.022);
                    nuts.add(&turned(k(x, 0.126, z), q * Vec3::Y, &[[0.0, 0.009], [0.007, 0.0085], [0.009, 0.0]], 6));
                }
            }
            b.lump(&n("cam cover"), to(lid), self.covers, 0.016 * m * share, "engine");
            b.inner(&n("cover nuts"), to(nuts), Finish::Steel, 0.2, "engine");
            let mut leads = Mesh::default();
            let mut pipes = Mesh::default();
            let mut horns = Mesh::default();
            let mut bodies = Mesh::default();
            for i in 0..self.row {
                let x = (i as f32 - 0.5 * (self.row as f32 - 1.0)) * self.pitch;
                leads.add(&Mesh::tube(&path(&[k(x, 0.085, 0.0), k(x + 0.01, 0.150, 0.0), k(x + 0.05, 0.158, 0.006 * (i as f32 - 1.0)), k(half * 0.98, 0.152, 0.006 * (i as f32 - 1.0))], 0.012), 0.0035, 7));
                pipes.add(&Mesh::tube(&path(&[k(x, 0.035, s * (bore + 0.028)), k(x, 0.028, s * (bore + 0.075)), k(x * 0.9 - 0.02, -0.075, s * (bore + 0.098)), k(x * 0.35 - 0.10, -0.75 * self.tall, s * (bore + 0.095)), k(-half + 0.05, -self.tall * 0.92, s * (bore + 0.085))], 0.012), 0.019, 14));
                let out = -s;
                let (p, e) = (k(x, 0.042, out * (bore + 0.026)), if v { k(x, 0.150, out * (bore + 0.055)) } else { k(x, 0.070, out * (bore + 0.122)) });
                let d = (e - p).normalize();
                bodies.add(&rod(p, p.lerp(e, 0.75), 0.024)).add(&Mesh::block(Vec3::splat(0.028), 0.006).moved(p.lerp(e, 0.72)));
                horns.add(&turned(p.lerp(e, 0.9), d, &[[0.0, 0.021], [0.030, 0.022], [0.048, 0.027], [0.056, 0.036], [0.0565, 0.0335], [0.046, 0.024], [0.0, 0.019]], 28));
            }
            b.inner(&n("ignition leads"), to(leads), Finish::Black, 0.4, "engine");
            b.lump(&n("exhaust manifold"), to(pipes), Finish::Iron, 0.045 * m * share, "engine");
            b.lump(&n("carburettors"), to(bodies), Finish::Alloy, 0.045 * m * share, "engine");
            if self.trumpets {
                b.lump(&n("intake trumpets"), to(horns), Finish::Alloy, 0.8, "engine");
            } else {
                let (y, z) = if v { (0.205, -s * (bore + 0.07)) } else { (0.080, -s * (bore + 0.168)) };
                b.lump(&n("air box"), to(Mesh::block(Vec3::new(half * 0.94, 0.045, 0.050), 0.018).moved(Vec3::new(0.0, self.tall + y, z)).turned(q)), Finish::Black, 2.0, "engine");
            }
        }
        // the end with the pulleys
        let e = |x: f32, y: f32, z: f32| w(Vec3::new(half + x, y, z));
        let along = self.turn * Vec3::X;
        let pulley = |x: f32, y: f32, z: f32, r: f32| turned(e(x, y, z), along, &[[0.0, 0.0], [0.0, r], [0.004, r], [0.008, r - 0.008], [0.012, r - 0.008], [0.016, r], [0.020, r], [0.020, r * 0.6], [0.014, r * 0.55], [0.014, 0.0]], 44);
        b.lump("timing cover", to(Mesh::block(Vec3::new(0.018, 0.5 * self.tall + 0.02, 0.085), 0.012).moved(Vec3::new(half + 0.012, 0.36 * self.tall, 0.0))), Finish::Alloy, 0.02 * m, "engine");
        b.inner("pulleys", pulley(0.034, 0.0, 0.0, 0.070).with(&pulley(0.034, 0.17, 0.02, 0.052)).with(&pulley(0.034, 0.12, -0.165, 0.032)), Finish::Steel, 3.0, "engine");
        let round: Vec<Vec3> = {
            let k = [Vec3::new(0.0, 0.0, 0.070), Vec3::new(0.17, 0.02, 0.052), Vec3::new(0.12, -0.165, 0.032)];
            let mut l = vec![];
            for (i, p) in k.iter().enumerate() {
                let (a, c) = (k[(i + 2) % 3], k[(i + 1) % 3]);
                let out = |q: Vec3| { let d = Vec2::new(q.x - p.x, q.y - p.y).normalize(); Vec2::new(d.y, -d.x) };
                let (n0, n1) = (-out(a), out(c));
                for j in 0..12 {
                    let n = n0.lerp(n1, j as f32 / 11.0).normalize();
                    l.push(e(0.044, p.x + n.x * (p.z - 0.004), p.y + n.y * (p.z - 0.004)));
                }
            }
            crate::kit::resample(&l, 120)
        };
        b.inner("belt", Mesh::sweep(&round, &ellipse(0.004, 0.006, 8), true, true, |_| along, |_| 1.0), Finish::Rubber, 0.3, "engine");
        b.lump("alternator", turned(e(0.020, 0.12, -0.165), -along, &[[0.0, 0.0], [0.0, 0.040], [0.015, 0.058], [0.10, 0.058], [0.12, 0.04], [0.12, 0.0]], 32), Finish::Alloy, 6.0, "engine");
        b.lump("water pump", turned(e(0.030, 0.17, 0.02), -along, &[[0.0, 0.0], [0.0, 0.040], [0.05, 0.048], [0.05, 0.0]], 28), Finish::Alloy, 2.5, "engine");
        b.lump("starter", turned(w(Vec3::new(-half + 0.02, -0.03, 0.135)), along, &[[0.0, 0.0], [0.0, 0.035], [0.05, 0.035], [0.055, 0.045], [0.20, 0.045], [0.21, 0.03], [0.21, 0.0]], 28), Finish::Black, 7.0, "engine");
        b.lump("oil filter", turned(w(Vec3::new(0.35 * half, -0.03, -0.115)), self.turn * -Vec3::Z, &[[0.0, 0.0], [0.0, 0.036], [0.075, 0.036], [0.085, 0.025], [0.085, 0.0]], 28), Finish::Paint, 0.7, "engine");
        b.lump("clutch housing", turned(w(-Vec3::X * half), -along, &[[0.0, 0.0], [0.0, 0.145], [0.02, 0.150], [0.05, 0.145], [0.12, 0.095], [0.13, 0.0]], 44), Finish::Alloy, 0.05 * m, "engine");
        b.inner("distributor", turned(w(Vec3::new(half - 0.05, 0.10, 0.125)), self.turn * Vec3::new(0.0, 0.8, 0.6), &[[0.0, 0.0], [0.0, 0.022], [0.05, 0.026], [0.055, 0.038], [0.09, 0.036], [0.10, 0.02], [0.10, 0.0]], 28), Finish::Black, 1.6, "engine");
        b.inner("dip stick", Mesh::tube(&path(&[w(Vec3::new(0.0, -0.08, 0.112)), w(Vec3::new(0.02, 0.08, 0.150)), w(Vec3::new(0.02, self.tall, 0.165))], 0.02), 0.003, 8), Finish::Steel, 0.2, "engine");
    }
}

/// A half shaft with a joint at each end.
pub(crate) fn half_shaft(a: Vec3, z: Vec3) -> Mesh {
    let d = (z - a).normalize();
    let boot = [[0.0, 0.046], [0.05, 0.046], [0.056, 0.040], [0.062, 0.044], [0.070, 0.034], [0.076, 0.037], [0.084, 0.026], [0.090, 0.028], [0.11, 0.016], [0.11, 0.0]];
    rod(a, z, 0.014).with(&turned(a, d, &boot, 28)).with(&turned(z, -d, &boot, 28))
}

/// A one-piece seat to lie in. The spine runs from the front of the cushion over the hips to the
/// top as (x, z); `wide` gives half the width along it, 0 to 1; `relief` how far the padding
/// stands up at (along, across). Returned as the padding and the shell behind it.
pub(crate) fn shell_seat(spine: &[[f32; 2]], wide: impl Fn(f32) -> f32, relief: impl Fn(f32, f32) -> f32, put: impl Fn(f32, f32, f32) -> Vec3) -> (Mesh, Mesh) {
    let spine = Curve::new(spine);
    let shape = |s: f32, q: f32, up: f32| {
        let t = spine.len() * s;
        let [x, z] = spine.at(t);
        let ([x0, z0], [x1, z1]) = (spine.at((t - 0.004).max(0.0)), spine.at((t + 0.004).min(spine.len())));
        let d = Vec2::new(x1 - x0, z1 - z0).normalize_or_zero();
        let p = Vec2::new(x, z) + Vec2::new(-d.y, d.x) * up;
        put(p.x, wide(s) * q, p.y)
    };
    let ends = |s: f32| 0.045 * (1.0 - (1.0 - (2.0 * s - 1.0).abs().powf(30.0)).max(0.0).powf(0.5));
    let hide = |s: f32, q: f32| relief(s, q) - 0.055 * (1.0 - (1.0 - q.abs().powf(7.0)).max(0.0).powf(0.5)) - ends(s);
    // columns crowd toward the edges, where the hide rolls over
    let across = |t: f32| { let u = t * 2.0 - 1.0; if u.abs() > 0.999 { u.signum() } else { u.signum() * (1.0 - (1.0 - u.abs()).powf(1.7)) } };
    let pad = Mesh::grid(180, 90, |s, t| shape(s, across(t), hide(s, across(t))));
    // the shell meets the hide along both sides
    let back = Mesh::grid(180, 60, |s, t| {
        let q = across(t);
        let rim = q.abs().powi(8).max((2.0 * s - 1.0).abs().powi(30));
        shape(s, q, hide(s, q.signum()) * rim - (0.062 + 0.020 * (s * PI).sin()) * (1.0 - 0.85 * ease(0.84, 0.97, s)) * (1.0 - rim))
    }).flipped();
    (pad, back)
}

/// A steering wheel with flat spokes at the given angles from straight down, and its column.
#[allow(clippy::too_many_arguments)]
pub(crate) fn helm(b: &mut Bench, m: Vec3, axis: Vec3, r: f32, thick: f32, spokes: &[(f32, f32)], hub: f32, rim: Finish, arm: Finish, foot: Vec3, toe: Vec3) {
    let axis = axis.normalize();
    let q = Quat::from_rotation_arc(Vec3::X, axis);
    let ring: Vec<Vec3> = (0..120).map(|i| { let a = i as f32 / 120.0 * TAU; m + q * Vec3::new(0.0, r * a.cos(), r * a.sin()) }).collect();
    b.lump("steering wheel", Mesh::sweep(&ring, &ellipse(thick, thick * 1.12, 16), true, true, |_| axis, |_| 1.0), rim, 1.2, "steering wheel");
    let down = (Vec3::NEG_Y - axis * axis.dot(Vec3::NEG_Y)).normalize();
    let out = axis.cross(down).normalize();
    let mut s = Mesh::default();
    for &(a, w) in spokes {
        let d = down * a.cos() + out * a.sin();
        let e = axis.cross(d).normalize();
        s.add(&Mesh::grid(40, 10, |k, t| { let g = 0.5 * hub + (r - 0.5 * hub) * k; m - axis * (0.026 * (1.0 - k).powf(1.4)) + d * g + e * ((t - 0.5) * w * (1.0 - 0.25 * (k * PI).sin())) }).thick(0.004));
    }
    b.inner("steering wheel spokes", s, arm, 0.8, "steering wheel");
    b.inner("steering wheel boss", turned(m - axis * 0.045, axis, &[[0.0, 0.0], [0.0, hub], [0.020, hub], [0.034, hub * 0.92], [0.042, hub * 0.6], [0.044, 0.0]], 48), rim, 0.8, "steering wheel");
    b.lump("steering column", rod(m - axis * 0.04, foot, 0.022).with(&rod(foot, toe, 0.010)), Finish::Black, 4.5, "steering wheel");
}

/// Round dials facing `-axis`: rims with needles, and faces.
pub(crate) fn dials(at: &[(Vec3, f32)], toward: Vec3) -> (Mesh, Mesh) {
    let d = toward.normalize();
    let up = (Vec3::Y - d * d.y).normalize();
    let side = d.cross(up);
    let (mut bright, mut face) = (Mesh::default(), Mesh::default());
    for (i, &(k, q)) in at.iter().enumerate() {
        bright.add(&turned(k, d, &[[0.0, q], [0.009, q], [0.011, q * 0.95], [0.009, q * 0.90]], 44));
        let a = 0.7 + 1.1 * i as f32;
        bright.add(&rod(k + d * 0.007, k + d * 0.007 + (up * a.cos() + side * a.sin()) * q * 0.78, 0.0009));
        for j in 0..11 {
            let a = -2.3 + 0.46 * j as f32;
            let e = up * a.cos() + side * a.sin();
            bright.add(&rod(k + d * 0.0055 + e * q * 0.72, k + d * 0.0055 + e * q * 0.86, 0.0007));
        }
        face.add(&turned(k, d, &[[0.004, q * 0.92], [0.004, 0.0]], 44));
    }
    (bright, face)
}

/// A core of thin fins between two tanks, and the plain slab that crashes for it. Its middle, half
/// its width, half its height, and how far it leans forward.
pub(crate) fn radiator(mid: Vec3, wide: f32, tall: f32, lean: f32) -> (Mesh, Mesh) {
    let q = Quat::from_rotation_x(lean);
    let mut fins = Mesh::block(Vec3::new(wide - 0.04, tall - 0.004, 0.017), 0.004);
    let n = (tall / 0.0032) as usize;
    for i in 0..n {
        fins.add(&Mesh::block(Vec3::new(wide - 0.043, 0.0006, 0.023), 0.0003).moved(Vec3::Y * (tall - 0.006) * (i as f32 / (n - 1) as f32 * 2.0 - 1.0)));
    }
    for s in [-1.0f32, 1.0] {
        fins.add(&Mesh::block(Vec3::new(0.022, tall, 0.027), 0.010).moved(Vec3::X * s * (wide - 0.022)));
    }
    (fins.turned(q).moved(mid), Mesh::block(Vec3::new(wide, tall, 0.020), 0.015).turned(q).moved(mid))
}

/// A silencer lying across the car, and its tail pipes.
pub(crate) fn silencer(b: &mut Bench, mid: Vec3, long: f32, r: [f32; 2], pipes: &[(f32, f32)], out: Vec3) {
    b.lump("silencer", Mesh::sweep(&path(&[mid - Vec3::X * long, mid + Vec3::X * long], 0.02), &ellipse(r[0], r[1], 40), true, false, |_| Vec3::Y, bullet), Finish::Steel, 12.0, "exhaust");
    let mut tips = Mesh::default();
    for &(y, q) in pipes {
        let e = Vec3::new(y, out.y, out.z);
        let l = path(&[Vec3::new(y * 0.95, mid.y - 0.02, mid.z), Vec3::new(y, 0.5 * (mid.y + out.y), 0.5 * (mid.z + out.z)), e], 0.012);
        tips.add(&Mesh::tube(&l, q, 32)).add(&Mesh::tube(&l[l.len() / 2..], q * 0.90, 32).flipped());
    }
    b.lump("tail pipes", tips, Finish::Steel, 2.5, "exhaust");
}

/// Move a sheet along its own normals by `f`, metres.
pub(crate) fn pressed(m: Mesh, f: impl Fn(Vec3) -> f32) -> Mesh {
    let n = m.normals();
    let mut m = m;
    for (p, n) in m.points.iter_mut().zip(n) {
        *p += n * f(*p);
    }
    m
}

/// A pane let in a little below the skin, with a black line of rubber round it.
#[allow(clippy::too_many_arguments)]
pub(crate) fn glaze(b: &mut Bench, n: &str, m: Mesh, on: &str, mm: f32, kg: f32, seal: f32, of: &Matter) {
    let rim = crate::works::rim_of(&m, 300);
    b.sheet(n, m.offset(-0.0015), if of.kind == MatterKind::Glass { Finish::Pane } else { Finish::Glass }, mm, kg, of);
    b.rides(&format!("{n} seal"), crate::works::bead(&rim, seal, 0.0040, true), Finish::Rubber, 0.3, on);
}

/// Bring the car to its curb weight: what the drawing leaves out (fluids, wires, sound deadening)
/// is spread over what it has.
pub(crate) fn settle(parts: &mut [crate::kit::Piece], kg: f32) {
    let k = kg / parts.iter().map(|p| p.mass).sum::<f32>();
    for p in parts {
        p.mass *= k;
    }
}

/// Small letters made of dots, five wide and seven tall, for signs that light up. Each letter is
/// seven rows of five bits.
pub(crate) fn dots(word: &[[u8; 7]], pitch: f32, size: f32, put: impl Fn(f32, f32) -> Vec3) -> Mesh {
    let mut m = Mesh::default();
    let all = word.len() as f32 * 6.0 - 1.0;
    for (i, l) in word.iter().enumerate() {
        for (j, row) in l.iter().enumerate() {
            for k in 0..5 {
                if row >> (4 - k) & 1 == 1 {
                    let p = put((i as f32 * 6.0 + k as f32 - 0.5 * (all - 1.0)) * pitch, (3.0 - j as f32) * pitch);
                    m.add(&Mesh::block(Vec3::new(size, size, 0.0015), 0.0010).moved(p));
                }
            }
        }
    }
    m
}
