// SPDX-License-Identifier: MPL-2.0
//! A lookout tower of round poles on stone feet: braces crossed and bolted, a stair that turns at
//! every landing, and a cabin of boards with windows all round under a shingled roof.
//!
//! The lowest ground is height 0. The stair and the deck lie where [`Climb`] says, so that a level
//! can let people walk on them.

use crate::church::{GREEN, PALE, SEEN, Site, Structure, side};
use crate::house::{self, block, face_marked};
use crate::sculpt::{v2, v3};
use bevy_math::{DMat3, DVec2, DVec3};
use foreplay_polyamour::building_model::Stuff;
use foreplay_polyamour::building_pieces::PieceMesh;
use foreplay_polyamour::building_trim::{join, lathe, plate, tube};
use std::f64::consts::{FRAC_PI_2, TAU};

#[derive(Clone, Debug, PartialEq)]
pub struct LookoutSpec {
    /// From the lowest ground to the deck of the cabin.
    pub high: f64,
    /// Height of the ground at the four feet: left and right behind, right and left in front.
    pub ground: [f64; 4],
    pub seed: u64,
}

impl Default for LookoutSpec {
    fn default() -> Self {
        Self { high: 18.2, ground: [0.0; 4], seed: 1 }
    }
}

/// Where one walks. Every flight is a slope along z.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Climb {
    pub flights: u32,
    /// Height of the foot of the stair, and how far a flight climbs and goes.
    pub foot: f64,
    pub rise: f64,
    pub run: f64,
    /// Middle of a flight to the left or right, and its width.
    pub aside: f64,
    pub wide: f64,
    /// Depth of a landing, and half the size of the deck.
    pub landing: f64,
    pub deck: f64,
}

impl Climb {
    #[must_use]
    pub fn new(high: f64) -> Self {
        let foot = 0.6;
        let flights = (((high - 0.2 - foot) / 2.175).round() as u32).max(2) / 2 * 2;
        Self { flights, foot, rise: (high - 0.2 - foot) / f64::from(flights), run: 2.4, aside: 0.45, wide: 0.85, landing: 0.9, deck: 2.7 }
    }
    /// Foot and head of a flight.
    #[must_use]
    pub fn flight(&self, k: u32) -> [DVec3; 2] {
        let d = if k % 2 == 0 { 1.0 } else { -1.0 };
        let y = self.foot + self.rise * f64::from(k);
        [v3(d * self.aside, y, -d * self.run * 0.5), v3(d * self.aside, y + self.rise, d * self.run * 0.5)]
    }
}

const FEET: [[f64; 2]; 4] = [[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]];
/// Half the distance of the legs at the ground and under the deck.
const SPREAD: [f64; 2] = [3.6, 2.0];

/// Builds the tower.
#[must_use]
pub fn lookout(s: &LookoutSpec) -> Structure {
    let mut y = Site::new(s.seed ^ 0x100C, true);
    let c = Climb::new(s.high);
    frame(&mut y, s);
    stair(&mut y, &c);
    deck(&mut y, s.high, &c);
    cabin(&mut y, s.high);
    Structure { model: y.m, roofs: Vec::new(), eave: s.high + 2.5 }
}

/// A squared timber from `a` to `b`, `w` wide and `h` high, a little twisted as wood gets.
fn beam(y: &mut Site, a: DVec3, b: DVec3, w: f64, h: f64) {
    let z = (b - a).normalize();
    let x = DVec3::Y.cross(z).normalize_or(DVec3::X);
    let turn = DMat3::from_cols(x, z.cross(x), z) * DMat3::from_rotation_z(y.r.pm(0.02));
    y.m.tint = (0.45 + 0.4 * y.r.next()) as f32;
    let long = a.distance(b) * 0.5;
    let mut m = block(v3(-w * 0.5, -h * 0.5, -long), v3(w * 0.5, h * 0.5, long), 0.012);
    // its ends lie hidden in others, but it is seen between them
    m.vertices.iter_mut().for_each(|v| v.edge = SEEN);
    let id = y.m.shape(m, Stuff::Timber);
    y.m.place(id, (a + b) * 0.5, turn, DVec3::ONE);
    y.m.tint = 0.0;
}

/// Planks side by side over a rectangle, their tops at `top`; they run along x, or along z.
fn planks(y: &mut Site, lo: DVec2, hi: DVec2, top: f64, thick: f64, along_x: bool) {
    let (from, to) = if along_x { (lo.y, hi.y) } else { (lo.x, hi.x) };
    let n = ((to - from) / 0.17).round().max(1.0);
    for k in 0..n as usize {
        let e = [k, k + 1].map(|k| from + (to - from) * k as f64 / n);
        let (e0, e1) = (e[0] + 0.004, e[1] - 0.004);
        let (o0, o1) = (y.r.next() * 0.03, y.r.next() * 0.03);
        let t = top + y.r.pm(0.004);
        y.m.tint = (0.5 + 0.5 * y.r.next()) as f32;
        let (a, b) = if along_x { (v3(lo.x - o0, t - thick, e0), v3(hi.x + o1, t, e1)) } else { (v3(e0, t - thick, lo.y - o0), v3(e1, t, hi.y + o1)) };
        y.m.once(block(a, b, 0.006), Stuff::Timber);
    }
    y.m.tint = 0.0;
}

fn frame(y: &mut Site, s: &LookoutSpec) {
    let top = s.high - 0.45;
    let half = |h: f64| SPREAD[0] + (SPREAD[1] - SPREAD[0]) * (h / top);
    let at = |k: usize, h: f64| v3(FEET[k % 4][0] * half(h), h, FEET[k % 4][1] * half(h));
    let bolt = y.m.shape(lathe(&[v2(0.0, 0.0), v2(0.05, 0.0), v2(0.05, 0.010), v2(0.024, 0.012), v2(0.024, 0.032), v2(0.0, 0.034)], DVec3::ZERO, 8), Stuff::WroughtIron);
    for (k, ground) in s.ground.iter().enumerate() {
        // a foot of three courses of stone, smaller towards the top
        let p = at(k, *ground);
        for (i, (half, lo, hi)) in [(0.66, -0.9, 0.12), (0.56, 0.12, 0.36), (0.46, 0.36, 0.52)].into_iter().enumerate() {
            let g = v3(p.x, *ground, p.z);
            let cut = y.r.pm(0.2);
            for (a, b) in if i == 2 { vec![(-half, half)] } else { vec![(-half, cut), (cut, half)] } {
                let (lo3, hi3) = if i == 0 { (v3(a + 0.004, lo, -half), v3(b - 0.004, hi, half)) } else { (v3(-half, lo, a + 0.004), v3(half, hi, b - 0.004)) };
                y.m.once(block(g + lo3, g + hi3, 0.03), if i == 1 { GREEN } else { PALE });
            }
        }
        // the pole: a trunk, thinner upwards and never quite straight
        let n = 14;
        let line: Vec<DVec3> = (0..=n).map(|i| {
            let t = f64::from(i) / f64::from(n);
            let h = ground + 0.50 + (top - ground - 0.50) * t;
            at(k, h) + v3((t * 7.0 + k as f64).sin(), 0.0, (t * 5.0 + 2.0 * k as f64).cos()) * 0.025 * (t * 3.1).sin()
        }).collect();
        y.m.tint = (0.35 + 0.3 * y.r.next()) as f32;
        let mut m = PieceMesh::default();
        for (i, w) in line.windows(2).enumerate() {
            let r = |i: usize| 0.205 - 0.055 * i as f64 / f64::from(n);
            let up = (w[1] - w[0]).normalize();
            let x = up.cross(DVec3::Z).normalize();
            let z = x.cross(up);
            let dir = |j: usize| { let a = TAU * j as f64 / 12.0; x * a.cos() + z * a.sin() };
            for j in 0..12 {
                let first = m.vertices.len();
                face_marked(&mut m, &[w[0] + dir(j + 1) * r(i), w[0] + dir(j) * r(i), w[1] + dir(j) * r(i + 1), w[1] + dir(j + 1) * r(i + 1)], 0.3);
                for (v, j) in m.vertices[first..].iter_mut().zip([j + 1, j, j, j + 1]) {
                    v.normal = dir(j).as_vec3().to_array();
                }
            }
        }
        y.m.once(foreplay_polyamour::roman_arch::outward(m), Stuff::Timber);
        y.m.tint = 0.0;
        // iron shoe and bands
        for h in [ground + 0.62, top * 0.5] {
            let (a, b) = (at(k, h), at(k, h + 0.10));
            y.m.once(tube(&[a, b], 0.215, 12), Stuff::WroughtIron);
        }
    }
    let base = s.ground.iter().fold(0.0f64, |a, b| a.max(*b)) + 0.75;
    let n = ((top - base) / 4.3).round().max(1.0) as usize;
    let levels: Vec<f64> = (0..=n).map(|i| base + (top - base) * i as f64 / n as f64).collect();
    for k in 0..4 {
        let out = v3((FEET[k][0] + FEET[(k + 1) % 4][0]) * 0.5, 0.0, (FEET[k][1] + FEET[(k + 1) % 4][1]) * 0.5);
        for (i, h) in levels.iter().enumerate() {
            let (a, b) = (at(k, *h), at(k + 1, *h));
            let long = (b - a).normalize();
            // two rails hold the poles between them
            for e in [-0.20, 0.20] {
                beam(y, a - long * 0.42 + out * e, b + long * 0.42 + out * e, 0.075, 0.24);
            }
            for p in [a, b] {
                let turn = DMat3::from_cols(DVec3::Y.cross(out), out, DVec3::Y.cross(out).cross(out));
                y.m.place(bolt, p + out * 0.238, turn, DVec3::splat(1.3));
            }
            if let Some(h1) = levels.get(i + 1) {
                for (p, q, e) in [(at(k, h + 0.12), at(k + 1, h1 - 0.12), 0.275), (at(k + 1, h + 0.12), at(k, h1 - 0.12), 0.345)] {
                    beam(y, p + out * e, q + out * e, 0.065, 0.17);
                }
                let mid = (at(k, (h + h1) * 0.5) + at(k + 1, (h + h1) * 0.5)) * 0.5;
                let turn = DMat3::from_cols(DVec3::Y.cross(out), out, DVec3::Y.cross(out).cross(out));
                y.m.place(bolt, mid + out * 0.378, turn, DVec3::splat(1.4));
            }
        }
    }
}

fn stair(y: &mut Site, c: &Climb) {
    let half = c.wide * 0.5;
    for k in 0..c.flights {
        let [a, b] = c.flight(k);
        let d = (b.z - a.z).signum();
        let steps = (c.rise / 0.198).round();
        for i in 0..steps as usize {
            let t = (i as f64 + 0.5) / steps;
            let p = a.lerp(b, t);
            // hollowed by feet
            y.m.tint = (0.5 + 0.4 * y.r.next()) as f32;
            y.m.once(block(p + v3(-half, -0.045, -0.145), p + v3(half, 0.003 + y.r.pm(0.003), 0.145), 0.010), Stuff::Timber);
        }
        y.m.tint = 0.0;
        for e in [-1.0, 1.0] {
            let x = DVec3::X * e * (half + 0.03);
            beam(y, a + x - DVec3::Y * 0.10 - DVec3::Z * d * 0.10, b + x - DVec3::Y * 0.10 + DVec3::Z * d * 0.04, 0.06, 0.26);
            // posts and rails
            let up = |t: f64, h: f64| a.lerp(b, t) + x + DVec3::Y * h;
            for t in [0.03, 0.5, 0.97] {
                beam(y, up(t, -0.05), up(t, 0.98) + DVec3::Z * 1e-3, 0.06, 0.06);
            }
            for (h, w, t) in [(0.98, 0.09, 0.05), (0.52, 0.04, 0.07)] {
                beam(y, up(-0.02, h), up(1.02, h), w, t);
            }
        }
        // the landing hangs on beams that reach the poles
        if k + 1 < c.flights {
            let (z0, z1) = (b.z, b.z + d * c.landing);
            planks(y, v2(-0.95, z0.min(z1)), v2(0.95, z0.max(z1)), b.y, 0.05, true);
            let reach = SPREAD[0] + (SPREAD[1] - SPREAD[0]) * (b.y / (c.foot + c.rise * f64::from(c.flights)));
            for z in [z0 + d * 0.06, z1 - d * 0.06] {
                beam(y, v3(-reach, b.y - 0.13, z), v3(reach, b.y - 0.13, z), 0.09, 0.16);
            }
            for e in [-1.0, 1.0] {
                let p = v3(e * 0.93, b.y, z1);
                beam(y, p, p + v3(0.0, 1.0, 1e-3), 0.07, 0.07);
                beam(y, p + DVec3::Y * 0.98, v3(e * 0.93, b.y + 0.98, z0), 0.07, 0.05);
            }
            for h in [0.52, 0.98] {
                beam(y, v3(-0.96, b.y + h, z1), v3(0.96, b.y + h, z1), 0.05, 0.07);
            }
        }
    }
    // a stone to step up from
    let a = c.flight(0)[0];
    for (i, z) in [0.10, 0.42].into_iter().enumerate() {
        y.m.once(block(v3(a.x - 0.62, -0.8, a.z - z - 0.34), v3(a.x + 0.62, a.y - 0.18 * (i as f64 + 1.0), a.z - z), 0.03), PALE);
    }
}

fn deck(y: &mut Site, top: f64, c: &Climb) {
    let d = c.deck;
    for k in -3..=3 {
        let x = f64::from(k) * (d - 0.1) / 3.0;
        beam(y, v3(x, top - 0.17, -d + 0.05), v3(x, top - 0.17, d - 0.05), 0.09, 0.22);
    }
    planks(y, v2(-d, -d), v2(d, d), top, 0.055, true);
    // struts from the poles to the edge
    for f in FEET {
        for out in [v3(f[0], 0.0, 0.0), v3(0.0, 0.0, f[1])] {
            let p = v3(f[0], 0.0, f[1]) * 2.02;
            beam(y, p + DVec3::Y * (top - 1.35) + out * 0.08, p + DVec3::Y * (top - 0.30) + out * 0.62, 0.09, 0.12);
        }
    }
    // the railing with crossed rods
    for k in 0..4 {
        let (a, b) = (FEET[k], FEET[(k + 1) % 4]);
        let q = |t: f64, h: f64| v3(a[0] + (b[0] - a[0]) * t, 0.0, a[1] + (b[1] - a[1]) * t) * (d - 0.06) + DVec3::Y * (top + h);
        let n = 4;
        for i in 0..n {
            let t = [i, i + 1].map(|i| f64::from(i) / f64::from(n));
            beam(y, q(t[0], -0.02), q(t[0], 1.04) + DVec3::Z * 1e-3, 0.085, 0.085);
            for (h0, h1) in [(0.10, 0.92), (0.92, 0.10)] {
                beam(y, q(t[0], h0), q(t[1], h1), 0.035, 0.05);
            }
        }
        beam(y, q(-0.02, 1.05), q(1.02, 1.05), 0.12, 0.05);
        beam(y, q(0.0, 0.93), q(1.0, 0.93), 0.05, 0.07);
        beam(y, q(0.0, 0.10), q(1.0, 0.10), 0.05, 0.07);
    }
}

const CABIN: f64 = 1.9;

fn cabin(y: &mut Site, floor: f64) {
    let (w, sill, head, eave) = (CABIN, 1.0, 2.12, 2.5);
    for k in 0..4 {
        let yaw = FRAC_PI_2 * f64::from(k);
        let c = side(DMat3::from_rotation_y(yaw) * v3(0.0, floor, w), yaw, w);
        // the way in lies over the last flight
        let door = k == 3;
        let n = 22;
        for i in 0..n {
            let u = [i, i + 1].map(|i| w * 2.0 * f64::from(i) / f64::from(n));
            let mid = (u[0] + u[1]) * 0.5;
            let open = door && (mid - w).abs() < 0.46;
            let proud = y.r.pm(0.004);
            y.m.tint = house::SHUTTER;
            if !open {
                y.m.once(c.bend(block(v3(u[0] + 0.003, -0.10 + y.r.next() * 0.03, -0.03), v3(u[1] - 0.003, sill, proud), 0.006)), Stuff::PaintedWood);
            }
            y.m.once(c.bend(block(v3(u[0] + 0.003, head, -0.03), v3(u[1] - 0.003, eave, proud), 0.006)), Stuff::PaintedWood);
        }
        // posts, sill and head of the windows
        let mut f = PieceMesh::default();
        let mut bar = |lo: [f64; 3], hi: [f64; 3]| join(&mut f, &block(DVec3::from_array(lo), DVec3::from_array(hi), 0.006));
        for u in [0.0, w * 2.0] {
            bar([u - 0.07, -0.10, -0.07], [u + 0.07, eave, 0.07]);
        }
        let gap = [w - 0.50, w + 0.50];
        if door {
            bar([0.07, sill - 0.05, -0.05], [gap[0], sill + 0.03, 0.09]);
            bar([gap[1], sill - 0.05, -0.05], [w * 2.0 - 0.07, sill + 0.03, 0.09]);
            for u in gap {
                bar([u - 0.045, 0.0, -0.05], [u + 0.045, head, 0.05]);
            }
        } else {
            bar([0.07, sill - 0.05, -0.05], [w * 2.0 - 0.07, sill + 0.03, 0.09]);
        }
        bar([0.07, head - 0.05, -0.05], [w * 2.0 - 0.07, head + 0.05, 0.06]);
        let panes = 6;
        for i in 1..panes {
            let u = w * 2.0 * f64::from(i) / f64::from(panes);
            if !door || (u - w).abs() > 0.52 {
                bar([u - 0.028, sill, -0.04], [u + 0.028, head, 0.03]);
            }
        }
        for (a, b) in if door { vec![(0.07, gap[0]), (gap[1], w * 2.0 - 0.07)] } else { vec![(0.07, w * 2.0 - 0.07)] } {
            bar([a, sill + 0.70, -0.03], [b, sill + 0.73, 0.02]);
            let mut glass = PieceMesh::default();
            face_marked(&mut glass, &[v3(a, sill, -0.01), v3(b, sill, -0.01), v3(b, head, -0.01), v3(a, head, -0.01)], 0.3);
            y.m.tint = 0.0;
            y.m.once(c.bend(glass), Stuff::Glass);
        }
        y.m.tint = house::FRAME;
        y.m.once(c.bend(f), Stuff::PaintedWood);
        if door {
            // a door of boards, with a brace
            y.m.tint = house::DOOR;
            let mut d = PieceMesh::default();
            for i in 0..6 {
                let u = w - 0.45 + 0.15 * f64::from(i);
                join(&mut d, &block(v3(u + 0.003, 0.01, -0.05), v3(u + 0.147, head - 0.05, -0.015), 0.006));
            }
            for h in [0.25, 1.0, 1.75] {
                join(&mut d, &block(v3(w - 0.43, h, -0.016), v3(w + 0.43, h + 0.11, 0.008), 0.006));
            }
            y.m.once(c.bend(d), Stuff::PaintedWood);
            y.m.tint = 0.0;
            y.m.once(tube(&[c.at(w + 0.33, 1.02, 0.01), c.at(w + 0.33, 1.05, 0.05), c.at(w + 0.33, 1.20, 0.05), c.at(w + 0.33, 1.23, 0.01)], 0.010, 6), Stuff::Bronze);
        }
        y.m.tint = 0.0;
        // rafters show under the eave
        for i in 0..7 {
            let u = w * 2.0 * (f64::from(i) + 0.5) / 7.0;
            beam(y, c.at(u, eave + 0.10, -0.5), c.at(u, eave - 0.14, 0.58), 0.06, 0.10);
        }
        roof_side(y, k, floor + eave - 0.12);
    }
    let peak = floor + 2.5 - 0.12 + ROOF;
    let vane = [v2(0.0, -0.10), v2(0.16, -0.10), v2(0.12, 0.02), v2(0.05, 0.08), v2(0.05, 0.16), v2(0.10, 0.22), v2(0.11, 0.29), v2(0.07, 0.37), v2(0.02, 0.40), v2(0.018, 1.30), v2(0.0, 1.32)];
    y.m.once(lathe(&vane, DVec3::Y * peak, 12), Stuff::Verdigris);
    // a bird that turns with the wind
    let c = side(v3(0.0, peak + 1.05, 0.0), 0.5, 0.5);
    let bird = [[-0.42, 0.02], [-0.18, -0.04], [0.10, -0.06], [0.28, 0.02], [0.42, 0.03], [0.30, 0.09], [0.12, 0.10], [-0.02, 0.30], [-0.10, 0.08], [-0.40, 0.10]];
    let bird: Vec<DVec2> = bird.iter().map(|q| v2(q[0] + 0.5, q[1])).collect();
    y.m.once(c.bend(foreplay_polyamour::roman_arch::outward(plate(&bird, -0.008, 0.008, 0.0))), Stuff::WroughtIron);
}

/// Rise of the roof, and how far its eave stands out from the middle.
const ROOF: f64 = 1.75;
const EAVE: f64 = CABIN + 0.58;

/// One side of the roof in rows of shingles.
fn roof_side(y: &mut Site, k: i32, foot: f64) {
    let turn = DMat3::from_rotation_y(FRAC_PI_2 * f64::from(k));
    let long = v2(EAVE, ROOF).length();
    let up = v3(0.0, ROOF, -EAVE) / long;
    let out = v3(0.0, EAVE, ROOF) / long;
    let at = |u: f64, t: f64, z: f64| turn * (v3(u, foot, EAVE) + up * (t * long) + out * z);
    y.m.tint = 0.4;
    let mut under = PieceMesh::default();
    face_marked(&mut under, &[at(-EAVE, 0.0, 0.0), at(EAVE, 0.0, 0.0), at(0.0, 1.0, 0.0)], 0.3);
    face_marked(&mut under, &[at(EAVE, 0.0, -0.05), at(-EAVE, 0.0, -0.05), at(0.0, 1.0, -0.05)], 0.3);
    face_marked(&mut under, &[at(-EAVE, 0.0, -0.05), at(EAVE, 0.0, -0.05), at(EAVE, 0.0, 0.0), at(-EAVE, 0.0, 0.0)], 0.3);
    y.m.once(under, Stuff::Timber);
    let rows = 15;
    for i in 0..rows {
        let t = [f64::from(i) / f64::from(rows) - 0.012, ((f64::from(i) + 1.35) / f64::from(rows)).min(0.995)];
        let half = [EAVE * (1.0 - t[0]), EAVE * (1.0 - t[1])];
        let mut u = -half[0];
        while u < half[0] - 0.02 {
            let mut w = 0.13 + 0.12 * y.r.next();
            if half[0] - u - w < 0.09 {
                w = half[0] - u;
            }
            let (a, b) = (u + 0.004, u + w - 0.004);
            let sag = y.r.pm(0.006);
            let lift = 0.026 + y.r.next() * 0.010;
            let head = |x: f64| x.clamp(-half[1], half[1]);
            let p = [at(a, t[0] + sag, lift), at(b, t[0] + sag, lift), at(head(b), t[1], 0.006), at(head(a), t[1], 0.006)];
            let q = [at(a, t[0] + sag, 0.0), at(b, t[0] + sag, 0.0)];
            let mut m = PieceMesh::default();
            if head(b) - head(a) > 0.01 {
                face_marked(&mut m, &p, 0.3);
            } else {
                face_marked(&mut m, &p[..3], 0.3);
            }
            face_marked(&mut m, &[q[0], q[1], p[1], p[0]], 0.3);
            face_marked(&mut m, &[q[1], p[2], p[1]], 0.3);
            face_marked(&mut m, &[p[3], q[0], p[0]], 0.3);
            y.m.tint = (0.35 + 0.65 * y.r.next()) as f32;
            y.m.once(m, Stuff::Timber);
            u += w;
        }
    }
    // boards over the hip
    let (a, b) = (at(EAVE, -0.01, 0.045), at(0.0, 0.99, 0.045));
    beam(y, a, b, 0.16, 0.035);
    y.m.tint = 0.0;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn it_stands_on_a_slope_and_its_stair_reaches_the_deck() {
        let s = LookoutSpec { ground: [0.0, 0.7, 1.2, 0.3], ..LookoutSpec::default() };
        let m = lookout(&s).model;
        let (lo, hi) = m.bounds().unwrap();
        assert!((lo.y + 0.9).abs() < 0.1 && (22.0..26.0).contains(&hi.y), "{lo} {hi}");
        assert!(lo.x > -4.6 && hi.x < 4.6);
        let c = Climb::new(s.high);
        assert_eq!(c.flights, 8);
        assert!((c.flight(c.flights - 1)[1].y - s.high).abs() < 0.21);
    }
}
