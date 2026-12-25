// SPDX-License-Identifier: MPL-2.0
//! Boats of a small Mediterranean harbour, plank by plank: a pointed rowing boat with a tall stem
//! post, a fishing boat with lamps for the night, a varnished runabout, a wooden sloop with her
//! sail furled, and a motor yacht of the 1930s. The water is height 0, the bow looks along +z.

use crate::church::SEEN;
use crate::house::{block, face_marked};
use crate::kinds::LAMP;
use crate::sculpt::{grid, smooth, v2, v3};
use bevy_math::{DMat3, DVec2, DVec3};
use foreplay_polyamour::building_model::{BuildingModel, Stuff};
use foreplay_polyamour::building_pieces::PieceMesh;
use foreplay_polyamour::building_trim::{join, lathe, tube};
use foreplay_polyamour::handmade_kit::Rng;
use std::f64::consts::{PI, TAU};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Sort {
    Rowing,
    Fishing,
    Runabout,
    Sloop,
    Yacht,
}

impl Sort {
    pub const ALL: [Self; 5] = [Self::Rowing, Self::Fishing, Self::Runabout, Self::Sloop, Self::Yacht];
    /// Its usual length (m).
    #[must_use]
    pub const fn long(self) -> f64 {
        match self {
            Self::Rowing => 4.6,
            Self::Fishing => 9.5,
            Self::Runabout => 7.4,
            Self::Sloop => 11.0,
            Self::Yacht => 28.0,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BoatSpec {
    pub sort: Sort,
    /// Against the usual length.
    pub size: f64,
    /// Which paints: the body and the top strake.
    pub paint: u32,
    pub seed: u64,
}

impl BoatSpec {
    #[must_use]
    pub const fn new(sort: Sort) -> Self {
        Self { sort, size: 1.0, paint: 0, seed: 1 }
    }
}

/// Colours of boat paint; a piece of `PaintedSteel` picks one by its tint.
const PAINTS: [[f32; 3]; 10] = [
    [0.74, 0.73, 0.68],  // white, a little chalky
    [0.018, 0.060, 0.165], // deep blue
    [0.050, 0.310, 0.330], // turquoise
    [0.400, 0.040, 0.026], // red
    [0.620, 0.330, 0.050], // ochre yellow
    [0.200, 0.036, 0.022], // red lead under water
    [0.016, 0.018, 0.020], // black
    [0.035, 0.150, 0.085], // green
    [0.120, 0.300, 0.480], // sky blue
    [0.230, 0.085, 0.030], // varnished mahogany
];
pub(crate) const WHITE: usize = 0;
const BLACK: usize = 6;
const RED_LEAD: usize = 5;
const VARNISH: usize = 9;

#[must_use]
pub(crate) fn paint(tint: f32) -> [f32; 3] {
    PAINTS[((tint * PAINTS.len() as f32) as usize).min(PAINTS.len() - 1)]
}

pub(crate) const COAT: Stuff = Stuff::PaintedSteel;

pub(crate) fn coat(i: usize) -> f32 {
    (i as f32 + 0.5) / PAINTS.len() as f32
}

/// The shape of a hull. `u` runs from the stern (0) to the bow (1), `v` up the side from the keel
/// (0) to the top strake (1).
#[derive(Clone, Copy, Debug)]
struct Hull {
    long: f64,
    /// Half its beam.
    beam: f64,
    draft: f64,
    /// Height of the side amidships, and how much more at the stern and the bow.
    side: f64,
    rise: [f64; 2],
    /// Width of the stern against the beam; 0 is pointed like the bow.
    stern: f64,
    /// How far the bow and the stern lean out over the water (m).
    lean: [f64; 2],
    /// How soon it widens behind the bow: higher is fuller.
    full: f64,
    strakes: usize,
    /// How far each strake laps over the one under it (m).
    lap: f64,
}

impl Hull {
    fn top(&self, u: f64) -> f64 {
        let t = (u - 0.42) / if u > 0.42 { 0.58 } else { 0.42 };
        self.side + t * t * if u > 0.42 { self.rise[1] } else { self.rise[0] }
    }
    fn keel(&self, u: f64) -> f64 {
        let t = 2.0 * u - 1.0;
        -self.draft * (1.0 - t.abs().powi(5) * if t > 0.0 || self.stern == 0.0 { 0.85 } else { 0.35 })
    }
    /// Half its width at the top strake.
    fn half(&self, u: f64) -> f64 {
        let mid = 0.45;
        let f = if u > mid {
            (1.0 - ((u - mid) / (1.0 - mid)).powf(self.full)).max(0.0).powf(0.80)
        } else {
            let t = (mid - u) / mid;
            if self.stern > 0.0 { 1.0 - (1.0 - self.stern) * t * t } else { (1.0 - t.powf(self.full + 0.2)).max(0.0).powf(0.75) }
        };
        self.beam * f
    }
    /// The side for x > 0.
    fn at(&self, u: f64, v: f64) -> DVec3 {
        // round amidships, sharp at the ends
        let end = if u > 0.45 { smooth(0.55, 1.0, u) } else if self.stern > 0.0 { 0.25 * smooth(0.4, 0.0, u) } else { smooth(0.45, 0.0, u) };
        let (lo, hi) = (self.keel(u), self.top(u));
        let x = self.half(u) * v.powf(0.36 + 0.55 * end) * (1.0 + 0.05 * (1.0 - end) * (PI * v).sin());
        let y = lo + (hi - lo) * v.powf(1.55 - 0.5 * end);
        let lean = self.lean[1] * smooth(0.6, 1.0, u) - self.lean[0] * smooth(0.4, 0.0, u);
        v3(x, y, (u - 0.5) * self.long + lean * ((y - lo) / (hi - lo)).powf(1.4))
    }
    fn out(&self, u: f64, v: f64) -> DVec3 {
        let e = 0.01;
        let a = self.at((u + e).min(0.995), v) - self.at((u - e).max(0.005), v);
        let b = self.at(u, (v + e).min(1.0)) - self.at(u, (v - e).max(0.001));
        let n = b.cross(a).normalize_or(DVec3::X);
        if n.x < 0.0 { -n } else { n }
    }
    /// How high up the side a height is.
    fn up(&self, u: f64, y: f64) -> f64 {
        let (mut a, mut b) = (0.0, 1.0);
        for _ in 0..24 {
            let m = 0.5 * (a + b);
            if self.at(u, m).y < y { a = m } else { b = m }
        }
        0.5 * (a + b)
    }
    /// Half the width inside the planks at a height.
    fn inside(&self, u: f64, y: f64) -> f64 {
        (self.at(u, self.up(u, y)).x - 0.035).max(0.0)
    }
    fn u(&self, z: f64) -> f64 {
        z / self.long + 0.5
    }
}

fn mirror(p: DVec3, side: f64) -> DVec3 {
    v3(p.x * side, p.y, p.z)
}

/// A solid bar through sections of the same number of corners: hard edges along it, smooth
/// lengthwise, closed ends, always facing out.
pub(crate) fn bar(sections: &[Vec<DVec3>]) -> PieceMesh {
    let k = sections[0].len();
    let mut m = PieceMesh::default();
    for j in 0..k {
        let rows: Vec<Vec<DVec3>> = sections.iter().map(|s| vec![s[j], s[(j + 1) % k]]).collect();
        join(&mut m, &grid(&rows, false));
    }
    let last = sections.len() - 1;
    face_marked(&mut m, &sections[0].iter().rev().copied().collect::<Vec<_>>(), SEEN);
    face_marked(&mut m, &sections[last], SEEN);
    faced(m)
}

/// Turns it inside out if it is.
fn faced(mut m: PieceMesh) -> PieceMesh {
    let at = |i: u32| DVec3::from(m.vertices[i as usize].pos.map(f64::from));
    let mid = m.vertices.iter().map(|v| DVec3::from(v.pos.map(f64::from))).sum::<DVec3>() / m.vertices.len().max(1) as f64;
    let volume: f64 = m.indices.chunks_exact(3).map(|t| (at(t[0]) - mid).dot((at(t[1]) - mid).cross(at(t[2]) - mid))).sum();
    if volume < 0.0 {
        m.indices.chunks_exact_mut(3).for_each(|t| t.swap(1, 2));
        m.vertices.iter_mut().for_each(|v| v.normal = v.normal.map(|n| -n));
    }
    m.vertices.iter_mut().for_each(|v| v.edge = SEEN);
    m
}

pub(crate) fn seen(mut m: PieceMesh) -> PieceMesh {
    m.vertices.iter_mut().for_each(|v| v.edge = SEEN);
    m
}

/// A round pole that gets thinner.
pub(crate) fn spar(a: DVec3, b: DVec3, r: [f64; 2]) -> PieceMesh {
    let d = (b - a).normalize();
    let x = d.cross(if d.y.abs() > 0.9 { DVec3::X } else { DVec3::Y }).normalize();
    let y = d.cross(x);
    let rows: Vec<Vec<DVec3>> = [0.0, 0.35, 0.7, 1.0].iter().map(|t| { let q = r[0] + (r[1] - r[0]) * t * t; (0..10).map(|i| { let a = TAU * f64::from(i) / 10.0; a_at(a, x, y) * q }).map(|o| a.lerp(b, *t) + o).collect() }).collect();
    let mut m = grid(&rows, true);
    face_marked(&mut m, &rows[0].iter().rev().copied().collect::<Vec<_>>(), SEEN);
    face_marked(&mut m, &rows[3], SEEN);
    faced(m)
}

fn a_at(a: f64, x: DVec3, y: DVec3) -> DVec3 {
    x * a.cos() + y * a.sin()
}

/// What ropes, rings and boards are laid into; the harbour's jetties use it too.
pub(crate) struct Gear<'a> {
    pub(crate) m: &'a mut BuildingModel,
    pub(crate) r: Rng,
}

impl Gear<'_> {
    pub(crate) fn put(&mut self, mesh: PieceMesh, stuff: Stuff, tint: f32) {
        self.m.tint = tint;
        self.m.once(mesh, stuff);
        self.m.tint = 0.0;
    }

    pub(crate) fn rope(&mut self, a: DVec3, b: DVec3, sag: f64, thick: f64) {
        let line: Vec<DVec3> = (0..=8).map(|i| { let t = f64::from(i) / 8.0; a.lerp(b, t) - DVec3::Y * sag * 4.0 * t * (1.0 - t) }).collect();
        self.put(seen(tube(&line, thick, 5)), Stuff::Rope, 0.0);
    }

    /// A coil of rope lying on `at`.
    pub(crate) fn coil(&mut self, at: DVec3, size: f64) {
        let turns = 4.0;
        let n = 60;
        let phase = self.r.next() * TAU;
        let line: Vec<DVec3> = (0..=n).map(|i| {
            let t = f64::from(i) / f64::from(n);
            let a = phase + t * turns * TAU;
            let q = size * (1.0 - 0.16 * (t * turns).fract() - 0.10 * t);
            at + v3(a.cos() * q, 0.014 + 0.05 * size * (t * turns).floor() * 0.9, a.sin() * q)
        }).collect();
        self.put(seen(tube(&line, 0.013, 5)), Stuff::Rope, 0.0);
    }

    /// Life ring on a wall that looks along `out`.
    pub(crate) fn ring(&mut self, at: DVec3, yaw: f64) {
        let turn = DMat3::from_rotation_y(yaw);
        let line = |from: f64, to: f64| -> Vec<DVec3> { (0..=8).map(|i| { let a = from + (to - from) * f64::from(i) / 8.0; at + turn * v3(a.cos() * 0.29, a.sin() * 0.29, 0.06) }).collect() };
        for k in 0..8 {
            let a = TAU * f64::from(k) / 8.0;
            let white = k % 2 == 0;
            self.put(seen(tube(&line(a, a + TAU / 8.0), if white { 0.058 } else { 0.062 }, 8)), COAT, coat(if white { WHITE } else { 3 }));
        }
    }
}

struct Yard<'a> {
    g: Gear<'a>,
    h: Hull,
}

impl<'a> std::ops::Deref for Yard<'a> {
    type Target = Gear<'a>;
    fn deref(&self) -> &Gear<'a> {
        &self.g
    }
}

impl std::ops::DerefMut for Yard<'_> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.g
    }
}

impl Yard<'_> {
    fn both(&mut self, stuff: Stuff, tint: f32, f: impl Fn(&Hull, f64) -> PieceMesh) {
        for side in [1.0, -1.0] {
            let p = f(&self.h, side);
            self.put(p, stuff, tint);
        }
    }

    /// The planks of both sides. `colour` answers for the height of a plank's middle, 0 at the
    /// water, and for how far down from the top strake it is.
    fn planks(&mut self, colour: &dyn Fn(f64, usize) -> (Stuff, f32)) {
        let h = self.h;
        let n = h.strakes;
        let along = (h.long / 0.42).clamp(16.0, 44.0) as usize;
        let thick = if h.long > 12.0 { 0.05 } else { 0.024 };
        for s in 0..n {
            // narrower towards the top, where they show
            let v = [s, s + 1].map(|k| (k as f64 / n as f64).powf(0.82));
            let (stuff, tint) = colour(h.at(0.45, (v[0] + v[1]) * 0.5).y, n - 1 - s);
            self.both(stuff, tint, |h, side| {
                bar(&(0..=along)
                    .map(|i| {
                        let t = i as f64 / along as f64;
                        // closer together where it bends in at the ends
                        let u = 0.004 + 0.992 * (t + 0.06 * (TAU * t).sin() * -1.0);
                        let (a, b) = (h.at(u, v[0].max(0.0005)), h.at(u, v[1]));
                        let (na, nb) = (h.out(u, v[0].max(0.02)), h.out(u, v[1]));
                        [a + na * h.lap - DVec3::Y * h.lap * 0.6, b, b - nb * thick, a - na * thick].map(|p| mirror(v3(p.x.max(0.0), p.y, p.z), side)).to_vec()
                    })
                    .collect::<Vec<_>>())
            });
        }
    }

    /// The flat stern, planked across.
    fn transom(&mut self, stuff: Stuff, tint: f32) {
        let h = self.h;
        let rows = 7;
        for k in 0..rows {
            let v = [k, k + 1].map(|k| (0.02 + 0.98 * f64::from(k) / f64::from(rows)).powf(0.8));
            let (a, b) = (h.at(0.004, v[0]), h.at(0.004, v[1]));
            let gap = 0.004;
            let q = [v3(-a.x, a.y + gap, a.z), v3(a.x, a.y + gap, a.z), v3(b.x, b.y, b.z), v3(-b.x, b.y, b.z)];
            let bow = |p: DVec3, z: f64| { p + DVec3::Z * z };
            // it is a little rounded, seen from above
            let sections: Vec<Vec<DVec3>> = (0..=8)
                .map(|i| {
                    let t = f64::from(i) / 8.0;
                    let round = -0.10 * h.beam * (1.0 - (2.0 * t - 1.0).powi(2));
                    let (lo, hi) = (q[0].lerp(q[1], t), q[3].lerp(q[2], t));
                    vec![bow(lo, round), bow(hi, round), bow(hi, round + 0.05), bow(lo, round + 0.05)]
                })
                .collect();
            self.put(bar(&sections), stuff, tint);
        }
    }

    /// A rail on the top strake: how wide, how high, and how far out it stands.
    fn rail(&mut self, v: f64, size: DVec2, stuff: Stuff, tint: f32) {
        let n = 40;
        self.both(stuff, tint, |h, side| {
            bar(&(0..=n)
                .map(|i| {
                    let u = 0.003 + 0.994 * f64::from(i) / f64::from(n);
                    let p = h.at(u, v);
                    let o = h.out(u, v).with_y(0.0).normalize_or(DVec3::X);
                    let (a, b) = (p + o * size.x * 0.55, p - o * size.x * 0.45);
                    let b = if b.x < 0.0 { b.with_x(0.0) } else { b };
                    [a, a + DVec3::Y * size.y * 0.8, a.lerp(b, 0.2) + DVec3::Y * size.y, b.lerp(a, 0.2) + DVec3::Y * size.y, b + DVec3::Y * size.y * 0.8, b].map(|p| mirror(p, side)).to_vec()
                })
                .collect::<Vec<_>>())
        });
    }

    /// The post at an end, as much higher than the side as `over`.
    fn post(&mut self, bow: bool, over: f64, wide: f64, stuff: Stuff, tint: f32) {
        let h = self.h;
        let u = if bow { 0.996 } else { 0.004 };
        let s = if bow { 1.0 } else { -1.0 };
        let n = 12;
        let sections: Vec<Vec<DVec3>> = (0..=n)
            .map(|i| {
                let t = f64::from(i) / f64::from(n);
                let p = if t < 0.8 { h.at(u, (t / 0.8).max(0.001)) } else { h.at(u, 1.0) + v3(0.0, over, s * over * 0.22) * ((t - 0.8) / 0.2) };
                let p = p.with_x(0.0);
                let w = wide * (0.5 - 0.12 * t);
                let deep = wide * (1.5 - 0.35 * t);
                let back = -s * deep * 0.65;
                let front = s * deep * 0.45;
                vec![p + v3(-w, 0.0, back), p + v3(w, 0.0, back), p + v3(w * 0.75, 0.0, front), p + v3(-w * 0.75, 0.0, front)]
            })
            .collect();
        self.put(bar(&sections), stuff, tint);
    }

    /// Bent ribs inside, from `y0` up to just under the rail.
    fn ribs(&mut self, step: f64, stuff: Stuff, tint: f32) {
        let h = self.h;
        let n = (h.long * 0.86 / step) as i32;
        for k in 0..=n {
            let u = 0.07 + 0.86 * f64::from(k) / f64::from(n);
            self.both(stuff, tint, |h, side| {
                bar(&(0..=7)
                    .map(|i| {
                        let v = (0.04 + 0.90 * f64::from(i) / 7.0f64).powf(0.8);
                        let (p, o) = (h.at(u, v), h.out(u, v));
                        let (a, b) = (p - o * 0.02, p - o * 0.05);
                        [a - DVec3::Z * 0.016, a + DVec3::Z * 0.016, b + DVec3::Z * 0.013, b - DVec3::Z * 0.013].map(|p| mirror(v3(p.x.max(0.0), p.y, p.z), side)).to_vec()
                    })
                    .collect::<Vec<_>>())
            });
        }
    }

    /// Boards that follow the sides, from `u0` to `u1`, `y(u)` high, `inset` in from the planks,
    /// without the holes (from z to z, half as wide as x). `wide` is about the width of a board.
    fn deck(&mut self, us: [f64; 2], y: &dyn Fn(f64) -> f64, wide: f64, holes: &[[f64; 3]], stuff: Stuff, tint: f32) {
        let h = self.h;
        let n = (2.0 * h.half(0.45) / wide).round().max(4.0) as i32 | 1;
        let steps = ((us[1] - us[0]) * h.long / 0.30).ceil() as i32;
        let at = |u: f64, f: f64, y: f64| {
            let w = h.inside(u, y);
            v3(w * f, y + 0.03 * h.beam * (1.0 - f * f), (u - 0.5) * h.long + h.lean[1] * smooth(0.6, 1.0, u) * 0.9 - h.lean[0] * smooth(0.4, 0.0, u) * 0.9)
        };
        let gap = 0.0035;
        for j in 0..n {
            let f = [j, j + 1].map(|j| 2.0 * f64::from(j) / f64::from(n) - 1.0);
            let mut run: Vec<Vec<DVec3>> = Vec::new();
            let lift = self.r.pm(0.0015);
            let tone = tint + self.r.pm(0.03) as f32 * f32::from(u8::from(stuff == Stuff::Timber));
            for i in 0..=steps {
                let u = us[0] + (us[1] - us[0]) * f64::from(i) / f64::from(steps);
                let yy = y(u) + lift;
                let (a, b) = (at(u, f[0], yy), at(u, f[1], yy));
                let mid = (a + b) * 0.5;
                let open = holes.iter().any(|h| mid.z > h[0] && mid.z < h[1] && mid.x.abs() < h[2]);
                if !open && b.x - a.x > gap * 3.0 {
                    let (a, b) = (a + DVec3::X * gap, b - DVec3::X * gap);
                    let d = DVec3::Y * 0.022;
                    run.push(vec![a, a - d, b - d, b]);
                }
                if (open || i == steps) && run.len() > 1 {
                    self.put(bar(&run), stuff, tone);
                }
                if open {
                    run.clear();
                }
            }
        }
        // the boards end on a solid piece that fills the bow
        if us[1] > 0.9 {
            let rows: Vec<Vec<DVec3>> = (0..=8)
                .map(|i| {
                    let u = us[1] - 0.006 + (0.992 - us[1]) * f64::from(i) / 8.0;
                    let edge = |f: f64| {
                        let p = at(u, f, y(u) + 0.004);
                        p.with_x(p.x + f * 0.03)
                    };
                    let (a, b) = (edge(-1.0), edge(1.0));
                    vec![a, a - DVec3::Y * 0.03, b - DVec3::Y * 0.03, b]
                })
                .collect();
            self.put(bar(&rows), stuff, tint);
        }
        // what the seams are filled with
        let rows: Vec<Vec<DVec3>> = (0..=steps).map(|i| { let u = us[0] + (us[1] - us[0]) * f64::from(i) / f64::from(steps); [-1.0, 0.0, 1.0].map(|f| at(u, f, y(u) - 0.006)).to_vec() }).collect();
        for w in rows.windows(2) {
            let z = (w[0][1].z + w[1][1].z) * 0.5;
            if holes.iter().any(|h| z > h[0] - 0.2 && z < h[1] + 0.2) {
                continue;
            }
            let mut p = PieceMesh::default();
            for k in 0..2 {
                face_marked(&mut p, &[w[0][k], w[1][k], w[1][k + 1], w[0][k + 1]], SEEN);
            }
            self.put(p, Stuff::Dark, 0.0);
        }
    }

    /// A board across from side to side.
    fn thwart(&mut self, z: f64, y: f64, deep: f64, stuff: Stuff, tint: f32) {
        let w = self.h.inside(self.h.u(z), y - 0.02) - 0.01;
        self.put(block(v3(-w, y - 0.03, z - deep * 0.5), v3(w, y, z + deep * 0.5), 0.008), stuff, tint);
    }

    /// A fat rope fender on its lanyard, hung from the rail.
    fn fender(&mut self, u: f64, side: f64) {
        let top = mirror(self.h.at(u, 1.0) + self.h.out(u, 1.0) * 0.07, side);
        let p = lathe(&[v2(0.0, -0.62), v2(0.05, -0.60), v2(0.085, -0.52), v2(0.085, -0.26), v2(0.05, -0.18), v2(0.0, -0.16)], top, 10);
        self.put(p, COAT, coat(WHITE));
        self.rope(top + DVec3::Y * 0.05, top - DVec3::Y * 0.18, 0.0, 0.008);
    }

    /// Two wires with uprights along the edge of a deck.
    fn railing(&mut self, us: [f64; 2], y: &dyn Fn(f64) -> f64, inset: f64, high: f64, step: f64) {
        let n = ((us[1] - us[0]) * self.h.long / step).ceil() as i32;
        for side in [1.0, -1.0] {
            let feet: Vec<DVec3> = (0..=n).map(|i| {
                let u = us[0] + (us[1] - us[0]) * f64::from(i) / f64::from(n);
                let yy = y(u);
                mirror(v3((self.h.half(u) - inset).max(0.03), yy, self.h.at(u, 1.0).z), side)
            }).collect();
            for f in &feet {
                self.put(seen(tube(&[*f, *f + DVec3::Y * high], 0.014, 6)), Stuff::Steel, 0.0);
            }
            for t in [0.55, 1.0] {
                let line: Vec<DVec3> = feet.iter().map(|f| *f + DVec3::Y * high * t).collect();
                self.put(seen(tube(&line, if t == 1.0 { 0.017 } else { 0.007 }, 6)), Stuff::Steel, 0.0);
            }
        }
    }

    /// A house on deck with rounded front corners: outline half `wide`, from z0 to z1, with a
    /// row of windows, a sill, posts and a cambered roof that hangs over.
    fn cabin(&mut self, c: &Cabin) {
        let round = c.round.min(c.wide * 0.9);
        let mut line = vec![v2(-c.wide, c.z[0]), v2(-c.wide, c.z[1] - round)];
        for i in 1..=6 {
            let a = PI * 0.5 * f64::from(i) / 6.0;
            line.push(v2(-c.wide + round * (1.0 - a.cos()), c.z[1] - round + round * a.sin()));
        }
        let left: Vec<DVec2> = line.iter().rev().map(|p| v2(-p.x, p.y)).collect();
        line.extend(left);
        // z0 side closes it
        let n = line.len();
        let side = |a: DVec2, b: DVec2, y: [f64; 2], out: f64, thick: f64| {
            let d = (b - a).normalize_or(DVec2::X);
            // the line runs clockwise seen from above
            let o = v2(-d.y, d.x) * -1.0;
            let o = if o.dot((a + b) * 0.5 - v2(0.0, (c.z[0] + c.z[1]) * 0.5)) < 0.0 { -o } else { o };
            let q = |p: DVec2, k: f64, y: f64| v3(p.x + o.x * k, y, p.y + o.y * k);
            bar(&[a, b].map(|p| vec![q(p, out, y[0]), q(p, out, y[1]), q(p, out - thick, y[1]), q(p, out - thick, y[0])]))
        };
        let (y0, y1) = (c.y, c.y + c.high);
        let (sill, head) = (y0 + c.high * c.glass[0], y0 + c.high * c.glass[1]);
        for i in 0..n {
            let (a, b) = (line[i], line[(i + 1) % n]);
            let long = a.distance(b);
            if long < 0.01 {
                continue;
            }
            // boards below and above the glass
            for (y, out) in [([y0, sill], 0.0), ([head, y1], 0.0), ([sill - 0.03, sill], 0.025), ([head, head + 0.03], 0.02), ([y0, y0 + 0.05], 0.02)] {
                self.put(side(a, b, y, out, 0.045), c.stuff.0, c.stuff.1);
            }
            let panes = (long / c.pane).round().max(1.0) as i32;
            for k in 0..panes {
                let t = [k, k + 1].map(|k| f64::from(k) / f64::from(panes));
                let (p, q) = (a.lerp(b, t[0]), a.lerp(b, t[1]));
                let l = p.distance(q);
                // round corners are glazed in one sweep between two posts
                let curved = l < 0.3;
                let post = if curved { 0.0 } else { 0.045 / l };
                self.put(side(p.lerp(q, post * 0.8), p.lerp(q, 1.0 - post * 0.8), [sill, head], -0.03, 0.01), Stuff::Glass, 0.0);
                for (s, e) in [(0.0, post), (1.0 - post, 1.0)].into_iter().filter(|_| !curved) {
                    self.put(side(p.lerp(q, s), p.lerp(q, e), [sill, head], 0.004, 0.05), c.stuff.0, c.stuff.1);
                }
            }
        }
        // the roof: cambered, with a rounded edge
        let over = c.over;
        let mid = (c.z[0] + c.z[1]) * 0.5;
        let ring = |k: f64, y: f64, camber: f64| -> Vec<DVec3> {
            line.iter().map(|p| {
                let q = v2(p.x * (c.wide + k) / c.wide, mid + (p.y - mid) * ((c.z[1] - c.z[0]) * 0.5 + k) / ((c.z[1] - c.z[0]) * 0.5));
                v3(q.x, y + camber * (1.0 - (q.x / (c.wide + over)).powi(2)), q.y)
            }).collect()
        };
        let rows = [ring(over - 0.02, y1 - 0.01, 0.0), ring(over, y1 + 0.015, 0.0), ring(over, y1 + 0.045, 0.0), ring(over - 0.03, y1 + 0.065, 0.06), ring(-c.wide * 0.5, y1 + 0.065, 0.06), ring(-c.wide * 0.97, y1 + 0.065, 0.06)];
        let mut roof = grid(&rows, true);
        face_marked(&mut roof, &rows[0].iter().rev().copied().collect::<Vec<_>>(), SEEN);
        face_marked(&mut roof, &rows[5], SEEN);
        self.put(faced(roof), c.roof.0, c.roof.1);
    }

    fn lamp(&mut self, at: DVec3, size: f64) {
        let l = |p: &[[f64; 2]]| lathe(&p.iter().map(|q| v2(q[0] * size, q[1] * size)).collect::<Vec<_>>(), at, 10);
        let (shell, glass) = (l(&[[0.0, 0.20], [0.10, 0.19], [0.16, 0.10], [0.17, 0.08], [0.0, 0.08]]), l(&[[0.0, -0.10], [0.05, -0.08], [0.085, 0.0], [0.075, 0.08], [0.0, 0.08]]));
        self.put(shell, Stuff::Zinc, 0.0);
        self.put(glass, Stuff::Glass, LAMP);
    }

}

struct Cabin {
    wide: f64,
    z: [f64; 2],
    y: f64,
    high: f64,
    round: f64,
    /// Where the glass begins and ends, against the height.
    glass: [f64; 2],
    pane: f64,
    over: f64,
    stuff: (Stuff, f32),
    roof: (Stuff, f32),
}

/// Builds a boat.
#[must_use]
pub fn boat(s: &BoatSpec) -> BuildingModel {
    let mut m = BuildingModel::default();
    // body and top strake
    const PAIRS: [[usize; 2]; 6] = [[0, 1], [2, 0], [1, 4], [0, 3], [8, 0], [7, 4]];
    let p = PAIRS[s.paint as usize % PAIRS.len()];
    let r = Rng::new(s.seed ^ 0xB0A7);
    match s.sort {
        Sort::Rowing => rowing(&mut m, r, p),
        Sort::Fishing => fishing(&mut m, r, p),
        Sort::Runabout => runabout(&mut m, r, p),
        Sort::Sloop => sloop(&mut m, r, p),
        Sort::Yacht => yacht(&mut m, r),
    }
    if (s.size - 1.0).abs() > 1e-6 {
        for p in &mut m.pieces {
            p.m.iter_mut().flatten().for_each(|x| *x *= s.size as f32);
        }
    }
    m
}

const OAK: f32 = 0.5;

fn rowing(m: &mut BuildingModel, r: Rng, p: [usize; 2]) {
    let h = Hull { long: 4.6, beam: 0.84, draft: 0.22, side: 0.42, rise: [0.20, 0.30], stern: 0.0, lean: [0.10, 0.16], full: 2.3, strakes: 8, lap: 0.011 };
    let mut y = Yard { g: Gear { m, r }, h };
    y.planks(&|at, from_top| if at < 0.03 { (COAT, coat(RED_LEAD)) } else if from_top == 0 { (COAT, coat(p[1])) } else { (COAT, coat(p[0])) });
    y.rail(0.995, v2(0.055, 0.032), COAT, coat(p[1]));
    y.post(true, 0.30, 0.075, COAT, coat(p[0]));
    y.post(false, 0.12, 0.070, COAT, coat(p[0]));
    y.ribs(0.27, COAT, coat(p[0]));
    // floor boards, benches, and small decks at both ends
    y.deck([0.16, 0.84], &|_| -0.06, 0.15, &[], Stuff::Timber, OAK);
    for z in [-1.15, -0.10, 0.95] {
        y.thwart(z, 0.23, 0.20, Stuff::Timber, OAK);
    }
    y.deck([0.80, 0.965], &|u| 0.36 + 0.24 * smooth(0.7, 1.0, u), 0.10, &[], COAT, coat(p[1]));
    y.deck([0.03, 0.16], &|_| 0.38, 0.10, &[], COAT, coat(p[1]));
    // tholes with their rope rings
    for side in [1.0, -1.0] {
        for z in [-0.55, 0.52] {
            let e = mirror(h.at(h.u(z), 1.0), side);
            y.put(block(e + v3(-0.03, 0.02, -0.14), e + v3(0.03, 0.06, 0.14), 0.008), Stuff::Timber, OAK);
            y.put(spar(e + v3(0.0, 0.03, 0.0), e + v3(0.0, 0.20, 0.0), [0.014, 0.010]), Stuff::Timber, OAK);
        }
    }
    // the oars lie on the benches
    for (x, z) in [(0.22, -1.55), (-0.27, -1.40)] {
        let (a, b) = (v3(x, 0.26, z), v3(x * 0.5, 0.31, z + 2.9));
        y.put(spar(a, b, [0.019, 0.022]), Stuff::Timber, 0.7);
        let blade: Vec<Vec<DVec3>> = [(0.0, 0.022), (0.2, 0.05), (0.5, 0.066), (0.62, 0.060)].iter().map(|(t, w)| { let q = b + (b - a).normalize() * *t; vec![q + v3(-w, 0.010, 0.0), q + v3(*w, 0.010, 0.0), q + v3(*w, -0.004, 0.0), q + v3(-w, -0.004, 0.0)] }).collect();
        y.put(bar(&blade), COAT, coat(p[1]));
    }
    y.coil(v3(0.02, 0.56, 1.72), 0.15);
    let stem = h.at(0.996, 1.0).with_x(0.0);
    y.rope(stem + v3(0.05, 0.12, -0.05), v3(0.14, 0.60, 1.75), 0.06, 0.011);
    // an eye on each bow, to find the way home
    for side in [1.0, -1.0] {
        let u = 0.885;
        let v = 0.70;
        let (c, o) = (mirror(h.at(u, v), side), mirror(h.out(u, v), side));
        let x = DVec3::Y.cross(o).normalize();
        let up = o.cross(x);
        for (size, off, col) in [(1.0, 0.016, WHITE), (0.62, 0.020, 8), (0.30, 0.024, BLACK)] {
            let ring: Vec<DVec3> = (0..14).map(|i| { let a = TAU * f64::from(i) / 14.0; c + o * off + (x * a.cos() * if col == WHITE { 1.5 } else { 1.0 } + up * a.sin()) * 0.058 * size }).collect();
            let mut e = PieceMesh::default();
            face_marked(&mut e, &ring, SEEN);
            y.put(e, COAT, coat(col));
        }
    }
}

fn fishing(m: &mut BuildingModel, r: Rng, p: [usize; 2]) {
    let h = Hull { long: 9.5, beam: 1.62, draft: 0.72, side: 0.86, rise: [0.34, 0.92], stern: 0.0, lean: [0.18, 0.55], full: 2.5, strakes: 12, lap: 0.010 };
    let mut y = Yard { g: Gear { m, r }, h };
    y.planks(&|at, t| if at < 0.06 { (COAT, coat(RED_LEAD)) } else if at < 0.20 { (COAT, coat(WHITE)) } else if t == 0 || t == 2 { (COAT, coat(p[1])) } else { (COAT, coat(p[0])) });
    y.rail(0.997, v2(0.13, 0.055), COAT, coat(p[1]));
    y.rail(0.86, v2(0.07, 0.05), Stuff::Timber, OAK);
    y.post(true, 0.42, 0.15, COAT, coat(p[1]));
    y.post(false, 0.18, 0.14, COAT, coat(p[1]));
    let deck = move |u: f64| h.top(u) - 0.42 + 0.10 * smooth(0.6, 1.0, u);
    y.deck([0.03, 0.965], &deck, 0.14, &[[-2.6, -1.3, 0.55]], Stuff::Timber, OAK);
    y.ribs(0.55, COAT, coat(p[0]));
    // the fish hold: a coaming and its hatch, half slid open
    let f = deck(0.3);
    for q in [[v3(-0.62, f - 0.1, -2.68), v3(0.62, f + 0.20, -2.60)], [v3(-0.62, f - 0.1, -1.30), v3(0.62, f + 0.20, -1.22)], [v3(-0.62, f - 0.1, -2.60), v3(-0.54, f + 0.20, -1.30)], [v3(0.54, f - 0.1, -2.60), v3(0.62, f + 0.20, -1.30)]] {
        y.put(block(q[0], q[1], 0.01), COAT, coat(WHITE));
    }
    y.put(block(v3(-0.56, f - 0.5, -2.62), v3(0.56, f - 0.45, -1.28), 0.0), Stuff::Dark, 0.0);
    for k in 0..5 {
        let z = -2.95 + 0.17 * f64::from(k);
        y.put(block(v3(-0.66, f + 0.20, z), v3(0.66, f + 0.235, z + 0.16), 0.006), Stuff::Timber, OAK);
    }
    // wheelhouse
    let w = deck(0.55);
    y.cabin(&Cabin { wide: 0.86, z: [-0.55, 1.35], y: w, high: 1.95, round: 0.42, glass: [0.55, 0.86], pane: 0.52, over: 0.13, stuff: (COAT, coat(WHITE)), roof: (COAT, coat(p[1])) });
    y.ring(v3(0.89, w + 0.70, 0.15), PI * 0.5);
    // door in its back, ajar
    y.put(block(v3(-0.32, w + 0.05, -0.62), v3(0.32, w + 1.75, -0.585), 0.008), COAT, coat(p[0]));
    let roof = w + 2.03;
    // mast, derrick and stays
    let (foot, head) = (v3(0.0, roof - 0.1, 0.2), v3(0.0, roof + 3.4, 0.05));
    y.put(spar(foot, head, [0.065, 0.040]), Stuff::Timber, 0.7);
    let boom = [foot + v3(0.0, 0.5, -0.05), v3(0.10, roof + 1.7, -3.3)];
    y.put(spar(boom[0], boom[1], [0.045, 0.030]), Stuff::Timber, 0.7);
    y.rope(head - DVec3::Y * 0.15, boom[1], 0.02, 0.009);
    y.rope(boom[1], v3(0.08, f + 0.65, -3.2), 0.0, 0.009);
    y.rope(head - DVec3::Y * 0.05, h.at(0.99, 1.0).with_x(0.0) + DVec3::Y * 0.4, 0.05, 0.008);
    for side in [1.0, -1.0] {
        y.rope(head - DVec3::Y * 0.2, mirror(h.at(0.47, 1.0), side), 0.01, 0.007);
    }
    // the big lamps that call the fish at night, on an arm over the stern
    let arm = [v3(-0.95, f + 1.85, -3.5), v3(0.95, f + 1.85, -3.5)];
    for a in arm {
        y.put(seen(tube(&[a.with_y(f - 0.05), a + v3(0.0, -0.1, 0.0), a + v3(-a.x.signum() * 0.1, 0.0, 0.0)], 0.028, 7)), Stuff::Zinc, 0.0);
    }
    y.put(seen(tube(&arm, 0.028, 7)), Stuff::Zinc, 0.0);
    for x in [-0.62, 0.0, 0.62] {
        y.lamp(v3(x, f + 1.62, -3.5), 1.35);
    }
    y.lamp(head + v3(0.0, 0.05, 0.0), 0.8);
    // a winch and nets with cork floats
    y.put(lathe(&[v2(0.0, 0.0), v2(0.17, 0.0), v2(0.15, 0.05), v2(0.075, 0.12), v2(0.065, 0.34), v2(0.13, 0.44), v2(0.13, 0.48), v2(0.0, 0.50)], v3(0.0, deck(0.82), 3.05), 14), Stuff::CastIron, 0.0);
    net(&mut y, v3(-0.55, deck(0.72) + 0.02, 2.1), 0.62, 0.34);
    net(&mut y, v3(0.42, deck(0.17) + 0.02, -3.0), 0.50, 0.28);
    y.coil(v3(0.55, deck(0.74) + 0.03, 2.35), 0.24);
    for (z, x) in [(-0.95, 0.95), (-0.95, -1.02)] {
        fish_box(&mut y, v3(x, f + 0.02, z), 0.2);
    }
    for (u, s) in [(0.30, 1.0), (0.55, 1.0), (0.32, -1.0), (0.58, -1.0)] {
        y.fender(u, s);
    }
}

/// A heap of net with floats along its rope.
pub(crate) fn net(y: &mut Gear, at: DVec3, size: f64, high: f64) {
    let k = y.r.next() * TAU;
    let top = |a: f64, t: f64| {
        let q = size * t * (1.0 + 0.10 * (a * 3.0 + k).sin() + 0.05 * (a * 7.0 - k).sin());
        let fold = 0.10 * (a * 9.0 + t * 8.0 + k).sin() + 0.07 * (a * 17.0 - t * 13.0).sin();
        at + v3(a.cos() * q, high * ((1.0 - t * t).max(0.0).sqrt() * (1.0 + fold) - 0.02), a.sin() * q)
    };
    let rows: Vec<Vec<DVec3>> = (0..=9).map(|i| (0..40).map(|j| top(TAU * f64::from(j) / 40.0, 0.02 + 0.98 * f64::from(i) / 9.0)).collect()).collect();
    y.put(faced(grid(&rows, true)), Stuff::Rope, 0.0);
    // the float line winds over the heap
    for i in 0..13 {
        let t = 0.35 + 0.5 * (f64::from(i) * 0.37).fract();
        let c = top(k + f64::from(i) * 0.83, t) + DVec3::Y * 0.02;
        let f = lathe(&[v2(0.0, -0.045), v2(0.045, -0.035), v2(0.055, 0.0), v2(0.045, 0.035), v2(0.0, 0.045)], c, 8);
        y.put(f, COAT, coat(4));
    }
}

/// An open box of slats.
pub(crate) fn fish_box(y: &mut Gear, at: DVec3, turn: f64) {
    let t = DMat3::from_rotation_y(turn);
    let mut b = PieceMesh::default();
    for k in 0..3 {
        let h = 0.02 + 0.085 * f64::from(k);
        for s in [-1.0, 1.0] {
            join(&mut b, &block(v3(-0.28, h, s * 0.18 - 0.008), v3(0.28, h + 0.07, s * 0.18 + 0.008), 0.003));
            join(&mut b, &block(v3(s * 0.28 - 0.008, h, -0.18), v3(s * 0.28 + 0.008, h + 0.07, 0.18), 0.003));
        }
    }
    join(&mut b, &block(v3(-0.28, 0.0, -0.18), v3(0.28, 0.018, 0.18), 0.003));
    for v in &mut b.vertices {
        v.pos = (at + t * DVec3::from(v.pos.map(f64::from))).as_vec3().to_array();
        v.normal = (t * DVec3::from(v.normal.map(f64::from))).as_vec3().to_array();
    }
    y.put(seen(b), COAT, coat(2));
}

fn runabout(m: &mut BuildingModel, r: Rng, p: [usize; 2]) {
    let h = Hull { long: 7.4, beam: 1.16, draft: 0.34, side: 0.62, rise: [-0.12, 0.30], stern: 0.80, lean: [0.10, 0.75], full: 2.1, strakes: 11, lap: 0.0025 };
    let mut y = Yard { g: Gear { m, r }, h };
    y.planks(&|at, t| if at < 0.02 { (COAT, coat(RED_LEAD)) } else if at < 0.09 { (COAT, coat(WHITE)) } else if t == 0 { (COAT, coat(p[1])) } else { (COAT, coat(VARNISH)) });
    y.transom(COAT, coat(VARNISH));
    y.rail(0.998, v2(0.045, 0.022), Stuff::Steel, 0.0);
    y.post(true, 0.02, 0.05, Stuff::Steel, 0.0);
    let deck = move |u: f64| h.top(u) - 0.015;
    // two cockpits
    let holes = [[-0.55, 0.95, 0.80], [-2.35, -1.15, 0.78]];
    y.deck([0.012, 0.955], &deck, 0.085, &holes, COAT, coat(VARNISH));
    for c in holes {
        let top = |z: f64| deck(h.u(z)) + 0.065;
        // coaming
        for (a, b) in [(v2(-c[2], c[0]), v2(c[2], c[0])), (v2(c[2], c[0]), v2(c[2], c[1])), (v2(c[2], c[1]), v2(-c[2], c[1])), (v2(-c[2], c[1]), v2(-c[2], c[0]))] {
            let (lo, hi) = (a.min(b) - v2(0.02, 0.02), a.max(b) + v2(0.02, 0.02));
            y.put(block(v3(lo.x, 0.12, lo.y), v3(hi.x, top((lo.y + hi.y) * 0.5), hi.y), 0.008), COAT, coat(VARNISH));
        }
        y.put(block(v3(-c[2], 0.06, c[0]), v3(c[2], 0.12, c[1]), 0.0), Stuff::Timber, OAK);
        // a bench in pleats of cream leather
        let z = c[0] + 0.12;
        for k in 0..8 {
            let x = -c[2] + 0.05 + (2.0 * c[2] - 0.1) * f64::from(k) / 8.0;
            let w = (2.0 * c[2] - 0.1) / 8.0 - 0.004;
            y.put(block(v3(x, 0.12, z), v3(x + w, 0.38, z + 0.52), 0.045), Stuff::Cloth, 0.0);
            y.put(block(v3(x, 0.36, z - 0.10), v3(x + w, 0.80, z + 0.05), 0.045), Stuff::Cloth, 0.0);
        }
    }
    // dashboard, wheel and a raked windscreen in a bright frame
    let d = deck(h.u(0.95));
    let hub = v3(0.36, d - 0.05, 0.72);
    let tilt = v3(0.0, 0.55, -0.83);
    let (a, b) = (DVec3::X, tilt.cross(DVec3::X));
    let rim: Vec<DVec3> = (0..=20).map(|i| hub + a_at(TAU * f64::from(i) / 20.0, a, b) * 0.185).collect();
    y.put(seen(tube(&rim, 0.013, 6)), COAT, coat(WHITE));
    for k in 0..3 {
        let e = hub + a_at(TAU * f64::from(k) / 3.0 + 0.5, a, b) * 0.18;
        y.put(seen(tube(&[hub, e], 0.008, 5)), Stuff::Steel, 0.0);
    }
    y.put(seen(tube(&[hub, hub - tilt * 0.3], 0.018, 6)), Stuff::Steel, 0.0);
    let screen = |t: f64, up: f64| v3(1.62 * (t - 0.5) * (1.0 - 0.08 * up), d + 0.07 + 0.36 * up, 1.22 - 0.42 * (2.0 * t - 1.0).powi(2) - 0.24 * up);
    for w in 0..10 {
        let t = [w, w + 1].map(|k| f64::from(k) / 10.0);
        let q = [screen(t[0], 0.0), screen(t[1], 0.0), screen(t[1], 1.0), screen(t[0], 1.0)];
        y.put(bar(&[vec![q[0], q[1], q[1] - DVec3::Z * 0.008, q[0] - DVec3::Z * 0.008], vec![q[3], q[2], q[2] - DVec3::Z * 0.008, q[3] - DVec3::Z * 0.008]]), Stuff::Glass, 0.0);
    }
    for up in [0.0, 1.0] {
        let line: Vec<DVec3> = (0..=16).map(|i| screen(f64::from(i) / 16.0, up)).collect();
        y.put(seen(tube(&line, 0.012, 6)), Stuff::Steel, 0.0);
    }
    for t in [0.0, 0.5, 1.0] {
        y.put(seen(tube(&[screen(t, 0.0), screen(t, 1.0)], 0.010, 6)), Stuff::Steel, 0.0);
    }
    // engine hatch with its louvres, cleats, bow light and a flag at the stern
    let e = deck(0.1) + 0.02;
    y.put(block(v3(-0.60, e - 0.03, -3.35), v3(0.60, e + 0.05, -2.50), 0.02), COAT, coat(VARNISH));
    for s in [-1.0, 1.0] {
        for k in 0..5 {
            let z = -3.2 + 0.12 * f64::from(k);
            y.put(block(v3(s * 0.32 - 0.13, e + 0.05, z), v3(s * 0.32 + 0.13, e + 0.068, z + 0.05), 0.006), Stuff::Steel, 0.0);
        }
    }
    let bow = v3(0.0, deck(0.92) + 0.03, 3.45);
    y.put(lathe(&[v2(0.0, 0.0), v2(0.05, 0.0), v2(0.06, 0.03), v2(0.045, 0.08), v2(0.0, 0.10)], bow, 12), Stuff::Steel, 0.0);
    cleat(&mut y, v3(0.0, deck(0.86) + 0.03, 2.95));
    for x in [-0.72, 0.72] {
        cleat(&mut y, v3(x, deck(0.04) + 0.02, -3.45));
    }
    flag(&mut y, v3(0.0, deck(0.01), -3.62), 0.75);
    y.fender(0.35, 1.0);
    y.fender(0.62, 1.0);
}

fn cleat(y: &mut Yard, at: DVec3) {
    y.put(seen(tube(&[at + v3(0.0, 0.05, -0.11), at + v3(0.0, 0.045, 0.0), at + v3(0.0, 0.05, 0.11)], 0.012, 6)), Stuff::Steel, 0.0);
    y.put(block(at + v3(-0.012, 0.0, -0.04), at + v3(0.012, 0.045, 0.04), 0.004), Stuff::Steel, 0.0);
}

/// A small flag on a staff that leans back; it hangs in folds.
fn flag(y: &mut Yard, at: DVec3, high: f64) {
    let top = at + v3(0.0, high, -high * 0.32);
    y.put(spar(at, top, [0.014, 0.009]), Stuff::Timber, 0.7);
    let k = y.r.next() * TAU;
    let sheet = |z: f64| -> Vec<Vec<DVec3>> {
        (0..=5).map(|i| (0..=10).map(|j| {
            let (u, v) = (f64::from(j) / 10.0, f64::from(i) / 5.0);
            top + v3(0.05 * (u * 7.0 + k).sin() * u + z, -0.03 - high * 0.42 * v - 0.13 * u * u, -0.02 - high * 0.60 * u * (0.9 - 0.1 * v))
        }).collect()).collect()
    };
    let (a, b) = (sheet(0.004), sheet(-0.004));
    let mut p = faced(grid(&a, false));
    let mut q = grid(&b, false);
    q.indices.chunks_exact_mut(3).for_each(|t| t.swap(1, 2));
    q.vertices.iter_mut().for_each(|v| v.normal = v.normal.map(|n| -n));
    join(&mut p, &q);
    y.put(seen(p), COAT, coat(1));
}

fn sloop(m: &mut BuildingModel, r: Rng, p: [usize; 2]) {
    let h = Hull { long: 11.0, beam: 1.52, draft: 0.62, side: 0.66, rise: [0.12, 0.34], stern: 0.42, lean: [1.10, 1.25], full: 1.8, strakes: 12, lap: 0.003 };
    let mut y = Yard { g: Gear { m, r }, h };
    y.planks(&|at, t| if at < 0.03 { (COAT, coat(RED_LEAD)) } else if at < 0.12 { (COAT, coat(WHITE)) } else if t == 0 { (COAT, coat(VARNISH)) } else { (COAT, coat(p[if p[0] == 0 { 0 } else { 1 }])) });
    y.transom(COAT, coat(VARNISH));
    y.rail(0.998, v2(0.075, 0.05), COAT, coat(VARNISH));
    // keel and rudder
    let fin = |z: [f64; 2], y0: f64, y1: f64, w: f64| bar(&[y0, y1].map(|yy| { let k = 0.35 * (y1 - yy); vec![v3(0.0, yy, z[1] - k), v3(w, yy, z[1] - 0.5 - k), v3(w * 0.5, yy, z[0] + k * 0.2), v3(-w * 0.5, yy, z[0] + k * 0.2), v3(-w, yy, z[1] - 0.5 - k)] }));
    y.put(fin([-1.6, 1.5], -1.75, -0.45, 0.09), COAT, coat(RED_LEAD));
    y.put(fin([-3.9, -3.2], -1.25, 0.1, 0.03), COAT, coat(RED_LEAD));
    let deck = move |u: f64| h.top(u) - 0.05;
    let well = [-2.9, -1.25, 0.70];
    y.deck([0.012, 0.965], &deck, 0.075, &[well, [-1.2, 2.1, 0.80]], Stuff::Timber, 0.7);
    let d = deck(0.3);
    // the well, with slatted seats and a tiller
    y.put(block(v3(-well[2], d - 0.60, well[0]), v3(well[2], d - 0.55, well[1]), 0.0), Stuff::Timber, OAK);
    for s in [-1.0, 1.0] {
        y.put(block(v3(s * well[2] - 0.022, d - 0.6, well[0] - 0.04), v3(s * well[2] + 0.022, d + 0.20, well[1] + 0.04), 0.008), COAT, coat(VARNISH));
        for k in 0..5 {
            let x = s * (well[2] - 0.06 - 0.085 * f64::from(k));
            y.put(block(v3(x - 0.036, d - 0.19, well[0]), v3(x + 0.036, d - 0.165, well[1]), 0.005), Stuff::Timber, OAK);
        }
    }
    y.put(block(v3(-well[2], d - 0.6, well[0] - 0.04), v3(well[2], d + 0.17, well[0]), 0.008), COAT, coat(VARNISH));
    let tiller = [v3(0.0, d + 0.12, -3.35), v3(0.0, d + 0.22, -2.7), v3(0.0, d + 0.25, -2.1)];
    y.put(seen(tube(&tiller, 0.024, 8)), Stuff::Timber, 0.7);
    // cabin
    y.cabin(&Cabin { wide: 0.80, z: [-1.22, 2.12], y: d - 0.03, high: 0.50, round: 0.5, glass: [0.38, 0.72], pane: 0.62, over: 0.03, stuff: (COAT, coat(VARNISH)), roof: (COAT, coat(WHITE)) });
    y.put(block(v3(-0.30, d - 0.4, -1.31), v3(0.30, d + 0.42, -1.255), 0.008), COAT, coat(VARNISH));
    let roof = d + 0.60;
    y.put(block(v3(-0.33, roof - 0.04, -1.24), v3(0.33, roof + 0.05, -0.45), 0.02), COAT, coat(VARNISH));
    // mast, boom, the furled sail in its ties
    let (foot, head) = (v3(0.0, roof - 0.15, 0.95), v3(0.0, roof + 12.6, 0.65));
    y.put(spar(foot, head, [0.085, 0.045]), COAT, coat(VARNISH));
    let (a, b) = (foot + v3(0.0, 0.95, -0.10), v3(0.0, roof + 0.98, -3.75));
    y.put(spar(a, b, [0.055, 0.045]), COAT, coat(VARNISH));
    let k = y.r.next() * TAU;
    let rows: Vec<Vec<DVec3>> = (0..=44).map(|i| {
        let t = f64::from(i) / 44.0;
        let c = a.lerp(b, 0.02 + 0.95 * t);
        // it is drawn in at every tie
        let tie = 1.0 - 0.32 * (-((t * 7.0).fract() - 0.5).powi(2) * 90.0).exp();
        let q = (0.18 - 0.09 * t) * tie * smooth(-0.04, 0.05, t) * smooth(1.03, 0.96, t) + 0.004;
        (0..18).map(|j| { let g = TAU * f64::from(j) / 18.0; let fold = 1.0 + 0.09 * (g * 5.0 + t * 9.0 + k).sin() + 0.05 * (g * 8.0 - t * 21.0).sin(); c + v3(g.cos() * q * 0.75 * fold, 0.06 + q * 0.9 + g.sin() * q * 1.15 * fold, 0.0) }).collect()
    }).collect();
    y.put(faced(grid(&rows, true)), Stuff::Cloth, 0.0);
    for i in 0..7 {
        let t = (f64::from(i) + 0.5) / 7.0;
        let c = a.lerp(b, 0.02 + 0.95 * t);
        let q = (0.18 - 0.09 * t) * 0.72;
        let line: Vec<DVec3> = (0..=12).map(|j| { let g = TAU * f64::from(j) / 12.0; c + v3(g.cos() * q * 0.8, q * 0.75 + g.sin() * q * 1.45, 0.0) }).collect();
        y.put(seen(tube(&line, 0.010, 5)), Stuff::Rope, 0.0);
    }
    // wires, spreaders, jib rolled on its stay
    let (bow, stern) = (h.at(0.985, 1.0).with_x(0.0), h.at(0.01, 1.0).with_x(0.0));
    let wire = |y: &mut Yard, a: DVec3, b: DVec3| y.put(seen(tube(&[a, b], 0.0065, 4)), Stuff::Steel, 0.0);
    wire(&mut y, head, stern);
    wire(&mut y, head, bow);
    let spread = foot.lerp(head, 0.55);
    for s in [1.0, -1.0] {
        let e = spread + v3(s * 0.72, 0.06, 0.0);
        y.put(spar(spread, e, [0.024, 0.016]), COAT, coat(VARNISH));
        let chain = mirror(h.at(h.u(0.75), 1.0), s);
        wire(&mut y, head, e);
        wire(&mut y, e, chain);
        wire(&mut y, spread, mirror(h.at(h.u(0.35), 1.0), s));
    }
    y.put(spar(bow.lerp(head, 0.06), bow.lerp(head, 0.80), [0.055, 0.022]), Stuff::Cloth, 0.0);
    y.railing([0.93, 0.985], &deck, 0.04, 0.55, 0.3);
    y.rope(b, v3(0.12, d + 0.2, -3.2), 0.0, 0.010);
    y.coil(v3(0.45, deck(0.78) + 0.05, 3.0), 0.17);
    for z in [-1.0, 1.0] {
        let u = h.u(z * 3.6);
        cleat(&mut y, v3(0.0, deck(u) + 0.03, z * 3.6));
    }
    flag(&mut y, v3(0.0, deck(0.02), -5.6), 0.95);
    for (u, s) in [(0.35, 1.0), (0.5, 1.0), (0.65, 1.0), (0.35, -1.0), (0.5, -1.0), (0.65, -1.0)] {
        y.fender(u, s);
    }
}

fn yacht(m: &mut BuildingModel, r: Rng) {
    let h = Hull { long: 27.0, beam: 2.75, draft: 1.35, side: 1.75, rise: [0.25, 1.35], stern: 0.62, lean: [1.4, 1.1], full: 2.4, strakes: 14, lap: 0.004 };
    let mut y = Yard { g: Gear { m, r }, h };
    y.planks(&|at, t| if at < 0.06 { (COAT, coat(RED_LEAD)) } else if at < 0.24 { (COAT, coat(1)) } else if t == 0 { (COAT, coat(VARNISH)) } else { (COAT, coat(WHITE)) });
    y.transom(COAT, coat(WHITE));
    y.rail(0.998, v2(0.13, 0.07), COAT, coat(VARNISH));
    y.rail(0.80, v2(0.07, 0.07), COAT, coat(4));
    y.post(true, 0.05, 0.13, COAT, coat(WHITE));
    let deck = move |u: f64| h.top(u) - 0.10;
    let main = deck(0.42);
    y.deck([0.012, 0.965], &deck, 0.12, &[], Stuff::Timber, 0.7);
    // portholes in brass
    for side in [1.0, -1.0] {
        for k in 0..11 {
            let u = 0.24 + 0.055 * f64::from(k);
            let v = h.up(u, 0.95);
            let (c, o) = (mirror(h.at(u, v), side), mirror(h.out(u, v), side));
            let x = DVec3::Y.cross(o).normalize();
            let up = o.cross(x);
            let ring: Vec<DVec3> = (0..=16).map(|i| c + o * 0.012 + a_at(TAU * f64::from(i) / 16.0, x, up) * 0.16).collect();
            y.put(seen(tube(&ring, 0.022, 6)), Stuff::Bronze, 0.0);
            let mut g = PieceMesh::default();
            face_marked(&mut g, &ring[..16].iter().map(|p| *p - o * 0.004).collect::<Vec<_>>(), SEEN);
            y.put(g, Stuff::Glass, 0.0);
        }
    }
    let wood = (COAT, coat(VARNISH));
    let white = (COAT, coat(WHITE));
    // saloon, wheelhouse on top of it, and the owner's cabin aft
    y.cabin(&Cabin { wide: 1.72, z: [-4.6, 5.4], y: main - 0.05, high: 2.20, round: 1.2, glass: [0.42, 0.84], pane: 0.86, over: 0.42, stuff: wood, roof: white });
    let up = main + 2.28;
    y.cabin(&Cabin { wide: 1.30, z: [1.4, 4.3], y: up, high: 1.98, round: 0.9, glass: [0.46, 0.86], pane: 0.62, over: 0.22, stuff: wood, roof: white });
    // doors
    for (x, z) in [(1.745, -2.2), (-1.745, -2.2)] {
        y.put(block(v3(x - 0.02, main, z - 0.40), v3(x + 0.02, main + 1.9, z + 0.40), 0.01), COAT, coat(WHITE));
    }
    // funnel with its band
    let f = v3(0.0, up + 0.05, -0.9);
    let oval = |k: f64, h: f64| -> Vec<DVec3> { (0..24).map(|i| { let a = TAU * f64::from(i) / 24.0; f + v3(a.cos() * 0.46 * k, h, a.sin() * 0.78 * k - 0.16 * h) }).collect() };
    for (a, b, k, c) in [(0.0, 1.25, 1.0, 4), (1.25, 1.62, 1.015, 1), (1.62, 1.85, 1.0, BLACK)] {
        let rows = [oval(k, a), oval(k, b), oval(k * 0.90, b), oval(k * 0.90, b - 0.2)];
        y.put(faced(grid(&rows, true)), COAT, coat(c));
    }
    // two masts
    for (z, high) in [(5.9, 7.4), (-5.4, 6.0)] {
        let foot = v3(0.0, deck(h.u(z)), z);
        let head = foot + v3(0.0, high, -0.35);
        y.put(spar(foot, head, [0.085, 0.045]), COAT, coat(VARNISH));
        y.lamp(head + DVec3::Y * 0.02, 1.0);
        for s in [1.0, -1.0] {
            let e = mirror(h.at(h.u(z - 0.5), 1.0), s);
            y.put(seen(tube(&[head, e], 0.008, 4)), Stuff::Steel, 0.0);
        }
    }
    let a = v3(0.0, deck(h.u(5.9)) + 7.3, 5.55);
    y.put(seen(tube(&[a, h.at(0.985, 1.0).with_x(0.0)], 0.009, 4)), Stuff::Steel, 0.0);
    y.put(seen(tube(&[a, v3(0.0, deck(h.u(-5.4)) + 5.9, -5.75)], 0.007, 4)), Stuff::Steel, 0.0);
    // the awning over the after deck, scalloped, on brass posts
    let (z0, z1) = (-11.2, -5.1);
    let cloth = main + 2.35;
    let half = 1.75;
    let bays = 5;
    for k in 0..bays * 6 {
        let t = [k, k + 1].map(|k| f64::from(k) / f64::from(bays * 6));
        let at = |t: f64, x: f64| { let sag = 0.07 * (PI * (t * f64::from(bays)).fract()).sin(); v3(x * half, cloth + 0.16 * (1.0 - x * x) - sag, z0 + (z1 - z0) * t) };
        let mut p = PieceMesh::default();
        for j in 0..6 {
            let x = [j, j + 1].map(|j| f64::from(j) / 3.0 - 1.0);
            let q = [at(t[0], x[0]), at(t[1], x[0]), at(t[1], x[1]), at(t[0], x[1])];
            face_marked(&mut p, &q, SEEN);
            face_marked(&mut p, &q.map(|p| p - DVec3::Y * 0.006).iter().rev().copied().collect::<Vec<_>>(), SEEN);
        }
        // valance
        for s in [-1.0, 1.0] {
            let q = [at(t[0], s), at(t[1], s)];
            let cut = |t: f64| 0.16 + 0.06 * (PI * (t * f64::from(bays) * 6.0)).sin().abs();
            let m = q[0].lerp(q[1], 0.5) - DVec3::Y * 0.21;
            let f = [q[0], q[0] - DVec3::Y * cut(t[0]).min(0.14), m, q[1] - DVec3::Y * 0.14, q[1]];
            face_marked(&mut p, &f, SEEN);
            face_marked(&mut p, &f.map(|p| p - DVec3::X * 0.006 * s).iter().rev().copied().collect::<Vec<_>>(), SEEN);
        }
        y.put(p, Stuff::Cloth, 0.0);
    }
    for k in 0..=bays {
        let z = z0 + (z1 - z0) * f64::from(k) / f64::from(bays);
        for s in [-1.0, 1.0] {
            let u = h.u(z);
            y.put(seen(tube(&[v3(s * half, deck(u) - 0.02, z), v3(s * half, cloth, z)], 0.022, 8)), Stuff::Bronze, 0.0);
        }
    }
    // table and wicker chairs under it
    y.put(lathe(&[v2(0.0, 0.0), v2(0.28, 0.0), v2(0.06, 0.06), v2(0.05, 0.66), v2(0.66, 0.70), v2(0.68, 0.72), v2(0.66, 0.74), v2(0.0, 0.74)], v3(0.0, deck(h.u(-8.0)), -8.0), 22), COAT, coat(VARNISH));
    for k in 0..5 {
        let a = TAU * f64::from(k) / 5.0 + 0.3;
        let c = v3(a.cos() * 1.05, deck(h.u(-8.0)), -8.0 + a.sin() * 1.05);
        let seat = lathe(&[v2(0.0, 0.0), v2(0.22, 0.0), v2(0.20, 0.36), v2(0.27, 0.42), v2(0.27, 0.48), v2(0.0, 0.46)], c, 14);
        y.put(seat, Stuff::Rope, 0.0);
        let back: Vec<DVec3> = (0..=8).map(|i| { let b = a - 1.25 + 2.5 * f64::from(i) / 8.0; c + v3(b.cos() * 0.27, 0.48, b.sin() * 0.27) }).collect();
        let sections: Vec<Vec<DVec3>> = back.iter().map(|p| { let o = (*p - c).with_y(0.0).normalize() * 0.035; vec![*p, *p + DVec3::Y * 0.36 + o, *p + DVec3::Y * 0.36 + o * 2.0, *p + o] }).collect();
        y.put(bar(&sections), Stuff::Rope, 0.0);
    }
    // her boat, in chocks beside the funnel; rails; anchor winch
    y.railing([0.62, 0.965], &deck, 0.10, 0.95, 1.1);
    y.railing([0.015, 0.33], &deck, 0.10, 0.95, 1.1);
    for z in [-0.28, 0.28] {
        y.put(lathe(&[v2(0.0, 0.0), v2(0.24, 0.0), v2(0.20, 0.08), v2(0.11, 0.18), v2(0.10, 0.42), v2(0.17, 0.52), v2(0.17, 0.58), v2(0.0, 0.62)], v3(z, deck(0.86), 9.6), 16), Stuff::Bronze, 0.0);
    }
    y.ring(v3(1.76, main + 0.55, 3.0), PI * 0.5);
    y.ring(v3(-1.76, main + 0.55, 3.0), -PI * 0.5);
    flag(&mut y, v3(0.0, deck(0.01), -14.2), 1.9);
    let mut small = BuildingModel::default();
    let r2 = Rng::new(9);
    rowing(&mut small, r2, [0, 9]);
    y.m.append(&small, v3(0.0, up + 0.32, -3.0), 0.0);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_boat_floats_level_and_is_closed() {
        for sort in Sort::ALL {
            for paint in 0..3 {
                let m = boat(&BoatSpec { paint, ..BoatSpec::new(sort) });
                let (lo, hi) = m.bounds().unwrap();
                assert!(lo.y < -0.15 && hi.y > 0.7, "{sort:?} {lo} {hi}");
                assert!((hi.z - lo.z - sort.long()).abs() < 0.32 * sort.long(), "{sort:?} {lo} {hi}");
                assert!((hi.x + lo.x).abs() < 0.3, "{sort:?} {lo} {hi}");
                assert!(m.shapes.iter().all(|s| s.lods[0].mesh.vertices.iter().all(|v| v.pos.iter().chain(&v.normal).all(|x| x.is_finite()))));
                assert!(m.triangles(0) < 160_000, "{sort:?} {}", m.triangles(0));
            }
        }
    }
}
