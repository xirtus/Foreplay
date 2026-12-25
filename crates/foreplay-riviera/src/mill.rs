// SPDX-License-Identifier: MPL-2.0
//! A windmill of the white village: a limewashed tower that leans in a little, a cap of wooden
//! shingles, and three-cornered sails that belly in the wind, tied from spar to spar.
//!
//! The ground is height 0. The sails look along +z, into the wind, and the door lies behind.

use crate::chapel::{BLUE, WHITE};
use crate::church::{GREEN, PALE, SEEN, Site, Structure, side};
use crate::house::{block, face_marked, wall_panel};
use crate::sculpt::{v2, v3};
use bevy_math::{DMat3, DVec2, DVec3};
use foreplay_polyamour::building_model::Stuff;
use foreplay_polyamour::building_openings::{OpeningHead, opening_outline};
use foreplay_polyamour::building_pieces::PieceMesh;
use foreplay_polyamour::building_trim::{TrimPart, join, lathe, panel_door, sweep, tube};
use foreplay_polyamour::roman_arch::{Cell, outward};
use std::f64::consts::{FRAC_PI_2, PI, TAU};

#[derive(Clone, Debug, PartialEq)]
pub struct MillSpec {
    /// From the ground to the foot of the cap, and the radius at the foot.
    pub high: f64,
    pub radius: f64,
    /// How many spars, and how long one is.
    pub sails: u32,
    pub reach: f64,
    /// Share of the sails that are set; the others are rolled round their spars.
    pub set: f64,
    /// How far the wall goes on under the ground.
    pub sunk: f64,
    pub seed: u64,
}

impl Default for MillSpec {
    fn default() -> Self {
        Self { high: 7.2, radius: 2.6, sails: 10, reach: 5.6, set: 0.7, sunk: 1.2, seed: 1 }
    }
}

/// An opening in the round wall: its middle, half its width in metres, its foot and its head.
struct Hole {
    a: f64,
    half: f64,
    y: [f64; 2],
}

struct Tower {
    foot: f64,
    high: f64,
}

impl Tower {
    fn radius(&self, y: f64) -> f64 {
        let t = (y / self.high).clamp(-0.3, 1.0);
        self.foot * (1.0 - 0.17 * t) + 0.10 * (1.0 - t).max(0.0).powi(4)
    }
    fn cell(&self, a: f64, y: f64, half: f64, out: f64) -> Cell {
        side(v3(a.sin(), 0.0, a.cos()) * (self.radius(y) + out), a, half)
    }
}

/// Builds the windmill.
#[must_use]
pub fn mill(s: &MillSpec) -> Structure {
    let mut y = Site::new(s.seed ^ 0x311_1, true);
    let w = Tower { foot: s.radius, high: s.high };
    let mut holes = vec![Hole { a: PI, half: 0.66, y: [0.0, 2.45] }];
    for (a, h) in [(PI - 0.9, 0.52), (PI + 0.75, 0.74), (FRAC_PI_2 * 0.8, 0.40), (-FRAC_PI_2 * 0.9, 0.66)] {
        let foot = (s.high * h).max(2.6);
        holes.push(Hole { a, half: 0.42, y: [foot, foot + 1.06] });
    }
    wall(&mut y, s, &w, &holes);
    door(&mut y, &w, &holes[0]);
    for h in &holes[1..] {
        window(&mut y, &w, h);
    }
    foot(&mut y, s, &w);
    cap(&mut y, s, w.radius(s.high));
    sails(&mut y, s, w.radius(s.high));
    Structure { model: y.m, roofs: Vec::new(), eave: s.high }
}

/// The limewashed wall: many coats have made it round and a little uneven.
fn wall(y: &mut Site, s: &MillSpec, w: &Tower, holes: &[Hole]) {
    let mut turns: Vec<f64> = (0..56).map(|k| TAU * f64::from(k) / 56.0).collect();
    let mut rows: Vec<f64> = vec![-s.sunk];
    rows.extend((0..=(s.high / 0.42).ceil() as usize).map(|k| s.high * k as f64 / (s.high / 0.42).ceil()));
    // lines of the net that lie near the edge of an opening move to it
    let snap = |line: &mut Vec<f64>, at: f64, near: f64| {
        line.retain(|v| (v - at).abs() > near);
        line.push(at);
    };
    for h in holes {
        let half = h.half / w.radius((h.y[0] + h.y[1]) * 0.5);
        for e in [-1.0, 1.0] {
            snap(&mut turns, (h.a + e * half).rem_euclid(TAU), 0.035);
        }
        snap(&mut rows, h.y[0], 0.10);
        snap(&mut rows, h.y[1], 0.10);
    }
    turns.sort_by(f64::total_cmp);
    rows.sort_by(f64::total_cmp);
    let lump = |a: f64, h: f64| 0.016 * (a * 3.0 + h * 0.9 + s.seed as f64).sin() + 0.010 * (a * 8.0 - h * 2.3).sin() + 0.006 * (a * 17.0 + h * 5.1).sin();
    let at = |a: f64, h: f64| v3(a.sin(), 0.0, a.cos()) * (w.radius(h) + lump(a, h)) + DVec3::Y * h;
    let normal = |a: f64, h: f64| {
        let d = 0.02;
        (at(a + d, h) - at(a - d, h)).cross(at(a, h - d) - at(a, h + d)).normalize() * -1.0
    };
    let mut m = PieceMesh::default();
    for (i, a) in turns.iter().enumerate() {
        let b = if i + 1 == turns.len() { turns[0] + TAU } else { turns[i + 1] };
        for h in rows.windows(2) {
            let (ma, mh) = ((a + b) * 0.5, (h[0] + h[1]) * 0.5);
            let open = holes.iter().any(|q| {
                let d = (ma - q.a + PI).rem_euclid(TAU) - PI;
                d.abs() < q.half / w.radius((q.y[0] + q.y[1]) * 0.5) && mh > q.y[0] && mh < q.y[1]
            });
            if open {
                continue;
            }
            let c = [(*a, h[0]), (b, h[0]), (b, h[1]), (*a, h[1])];
            let first = m.vertices.len();
            face_marked(&mut m, &c.map(|(a, h)| at(a, h)), 0.3);
            for v in &mut m.vertices[first..] {
                let p = DVec3::from_array(v.pos.map(f64::from));
                let n = normal(p.x.atan2(p.z), p.y);
                v.normal = (if n.dot(p.with_y(0.0)) < 0.0 { -n } else { n }).as_vec3().to_array();
            }
        }
    }
    y.m.tint = WHITE;
    y.m.once(m, Stuff::Stucco);
    // a soft roll where the cap sits
    let r = w.radius(s.high);
    let roll: Vec<DVec2> = (0..=8).map(|i| { let a = -FRAC_PI_2 + PI * f64::from(i) / 8.0; v2(r - 0.06 + 0.16 * a.cos(), s.high - 0.16 + 0.15 * a.sin()) }).collect();
    y.m.once(lathe(&roll, DVec3::ZERO, 48), Stuff::Stucco);
    y.m.tint = 0.0;
}

/// A course of rough stone round the foot, with some green ones.
fn foot(y: &mut Site, s: &MillSpec, w: &Tower) {
    let r = w.radius(0.0) + 0.05;
    let clear = 0.70 / r;
    let mut a = PI + clear;
    let end = PI - clear + TAU;
    while a < end - 0.01 {
        let mut b = a + (0.42 + 0.34 * y.r.next()) / r;
        if end - b < 0.22 / r {
            b = end;
        }
        let half = (b - a) * r * 0.5;
        let c = side(v3(((a + b) * 0.5).sin(), 0.0, ((a + b) * 0.5).cos()) * (r + 0.12), (a + b) * 0.5, half);
        let top = 0.30 + y.r.pm(0.07);
        let green = y.r.next() < 0.2;
        let out = y.r.pm(0.025);
        y.m.once(c.bend(block(v3(0.006, -s.sunk, -0.34), v3(half * 2.0 - 0.006, top, out), 0.045)), if green { GREEN } else { PALE });
        a = b;
    }
}

fn frame(y: &mut Site, w: &Tower, h: &Hole, hole: &[DVec2], deep: f64) -> Cell {
    // the frame stands as far out as the wall at its foot
    let c = w.cell(h.a, h.y[0], h.half + 0.03, 0.035);
    y.m.tint = WHITE;
    let mut panel = wall_panel([0.0, h.half * 2.0 + 0.06], h.y, deep, Some(hole), true);
    // it leans in with the wall, and curves with it
    for v in &mut panel.vertices {
        let u = f64::from(v.pos[0]) - h.half - 0.03;
        let r = w.radius(f64::from(v.pos[1]));
        v.pos[2] += (r - w.radius(h.y[0]) - u * u * 0.5 / r) as f32;
    }
    y.m.once(c.bend(panel), Stuff::Stucco);
    y.m.tint = 0.0;
    c
}

fn door(y: &mut Site, w: &Tower, h: &Hole) {
    let mid = h.half + 0.03;
    let (wide, tall) = (0.92, 2.08);
    let c = frame(y, w, h, &opening_outline(mid, 0.0, wide, tall, OpeningHead::Round, 14), 0.5);
    for (part, mesh) in panel_door(wide + 0.04, tall + 0.02, OpeningHead::Round, tall - wide * 0.5 - 0.05, 0.0) {
        let (stuff, tint) = match part {
            TrimPart::Glass => (Stuff::Glass, 0.0),
            TrimPart::Brass => (Stuff::Bronze, 0.0),
            TrimPart::Stone => (PALE, 0.0),
            TrimPart::Joinery | TrimPart::DoorLeaf => (Stuff::Stucco, BLUE),
        };
        y.m.tint = tint;
        let id = y.m.shape(mesh, stuff);
        y.m.place(id, c.at(mid, 0.0, -0.20), DMat3::from_rotation_y(c.yaw()), DVec3::ONE);
    }
    y.m.tint = 0.0;
    // two worn steps
    for (k, out) in [(0.0, 0.42), (1.0, 0.80)] {
        let half = 0.72 + 0.16 * k;
        let p: Vec<DVec2> = (0..=12).map(|i| { let a = PI * f64::from(i) / 12.0; v2(a.cos() * half, a.sin() * (out + 0.12)) }).collect();
        let mut slab = foreplay_polyamour::building_trim::plate(&p, -0.5 - 0.17 * k, 0.03 - 0.17 * k, 0.025);
        for v in &mut slab.vertices {
            let (q, n) = (v.pos, v.normal);
            v.pos = [-q[0], q[2], q[1]];
            v.normal = [-n[0], n[2], n[1]];
        }
        y.m.once(c.bend(shifted(outward(slab), v3(mid, 0.0, -0.10))), PALE);
    }
}

fn shifted(mut m: PieceMesh, by: DVec3) -> PieceMesh {
    for v in &mut m.vertices {
        v.pos = (DVec3::from_array(v.pos.map(f64::from)) + by).as_vec3().to_array();
    }
    m
}

fn window(y: &mut Site, w: &Tower, h: &Hole) {
    let mid = h.half + 0.03;
    let (wide, tall, foot) = (0.46, 0.66, h.y[0] + 0.20);
    let c = frame(y, w, h, &opening_outline(mid, foot, wide, tall, OpeningHead::Flat, 4), 0.42);
    y.m.once(c.bend(block(v3(mid - 0.22, foot + 0.01, -0.36), v3(mid + 0.22, foot + tall - 0.01, -0.32), 0.0)), Stuff::Glass);
    // blue frame, cross bar, and a shutter folded back
    y.m.tint = BLUE;
    let mut f = PieceMesh::default();
    for (lo, hi) in [([-0.23, 0.0], [-0.185, tall]), ([0.185, 0.0], [0.23, tall]), ([-0.23, 0.0], [0.23, 0.045]), ([-0.23, tall - 0.045], [0.23, tall]), ([-0.02, 0.0], [0.02, tall]), ([-0.23, tall * 0.55], [0.23, tall * 0.55 + 0.03])] {
        join(&mut f, &block(v3(mid + lo[0], foot + lo[1], -0.32), v3(mid + hi[0], foot + hi[1], -0.26), 0.005));
    }
    for k in 0..4 {
        let x = mid - 0.25 - 0.115 * f64::from(k);
        join(&mut f, &block(v3(x - 0.112, foot - 0.02, 0.012), v3(x - 0.003, foot + tall + 0.02, 0.040), 0.005));
    }
    for q in [0.12, tall - 0.14] {
        join(&mut f, &block(v3(mid - 0.70, foot + q, 0.036), v3(mid - 0.27, foot + q + 0.07, 0.058), 0.005));
    }
    y.m.once(c.bend(f), Stuff::Stucco);
    y.m.tint = WHITE;
    let sill = [v2(-0.36, 0.02), v2(-0.36, -0.08), v2(0.07, -0.08), v2(0.085, -0.05), v2(0.075, -0.02), v2(0.04, 0.0)];
    y.m.once(outward(sweep(&sill, &[c.at(mid - 0.32, foot, 0.0), c.at(mid + 0.32, foot, 0.0)], DVec3::Y, false)), Stuff::Stucco);
    y.m.tint = 0.0;
}

/// Height of the axle over the foot of the cap.
const AXLE: f64 = 0.95;

fn cap(y: &mut Site, s: &MillSpec, r: f64) {
    let foot = s.high - 0.02;
    // the ring the cap turns on
    y.m.tint = 0.5;
    y.m.once(lathe(&[v2(r - 0.4, 0.0), v2(r + 0.06, 0.0), v2(r + 0.10, 0.03), v2(r + 0.10, 0.15), v2(r + 0.06, 0.18), v2(r - 0.4, 0.18)], v3(0.0, foot, 0.0), 40), Stuff::Timber);
    // shingles in rows, each with a rounded foot
    let (out, tall) = (r + 0.30, r * 0.98);
    let slope = v2(-out, tall).normalize();
    let long = v2(out, tall).length();
    let rows = 11;
    for i in 0..rows {
        let t = f64::from(i) / f64::from(rows);
        let from = v2(out, 0.10) + slope * long * t;
        let n = ((TAU * from.x / 0.24).round() as usize).max(6);
        let len = long / f64::from(rows) * 1.45;
        for k in 0..n {
            let a = TAU * (k as f64 + 0.5 * f64::from(i % 2) + y.r.pm(0.06)) / n as f64;
            let half = PI * from.x / n as f64 * 0.95;
            let head = half * (1.0 - len / long * 0.8 / (1.0 - t).max(0.12)).clamp(0.1, 1.0);
            let p = [v2(-half, 0.02), v2(-half * 0.5, -0.02), v2(half * 0.5, -0.02), v2(half, 0.02), v2(head, len), v2(-head, len)];
            let lift = 0.030 + y.r.next() * 0.012;
            let mut m = PieceMesh::default();
            let (dir, x) = (v3(a.sin(), 0.0, a.cos()), v3(a.cos(), 0.0, -a.sin()));
            let up = dir * slope.x + DVec3::Y * slope.y;
            let n = x.cross(up);
            let n = if n.dot(dir) < 0.0 { -n } else { n };
            let at = |q: DVec2, z: f64| dir * from.x + DVec3::Y * (foot + from.y) + x * q.x + up * q.y + n * z;
            // thick at the foot, thin at the head
            let top = |q: &DVec2| at(*q, lift * (1.0 - q.y / len) + 0.012);
            face_marked(&mut m, &p.iter().map(&top).collect::<Vec<_>>(), 0.3);
            for j in [5, 0, 1, 2, 3] {
                let (b, c) = (p[j], p[(j + 1) % 6]);
                face_marked(&mut m, &[at(b, 0.0), at(c, 0.0), top(&c), top(&b)], 0.3);
            }
            y.m.tint = (0.35 + 0.6 * y.r.next()) as f32;
            y.m.once(m, Stuff::Timber);
        }
    }
    // what they are nailed on
    y.m.tint = 0.3;
    y.m.once(lathe(&[v2(0.0, 0.06), v2(out - 0.04, 0.06), v2(out - 0.03, 0.09), v2(0.0, tall + 0.09)], v3(0.0, foot, 0.0), 32), Stuff::Timber);
    y.m.tint = 0.0;
    y.m.once(lathe(&[v2(0.0, -0.2), v2(0.17, -0.2), v2(0.13, -0.02), v2(0.06, 0.06), v2(0.05, 0.14), v2(0.11, 0.20), v2(0.13, 0.28), v2(0.10, 0.37), v2(0.03, 0.42), v2(0.015, 0.75), v2(0.0, 0.78)], v3(0.0, foot + tall + 0.08, 0.0), 14), Stuff::Verdigris);
    // the dormer the axle comes out of
    let z = r + 0.34;
    y.m.tint = 0.55;
    let mut d = PieceMesh::default();
    for e in [-1.0, 1.0] {
        join(&mut d, &block(v3(e * 0.36 - 0.07, foot + 0.15, 0.6), v3(e * 0.36 + 0.07, foot + AXLE + 0.18, z), 0.012));
    }
    join(&mut d, &block(v3(-0.50, foot + 0.12, z - 0.24), v3(0.50, foot + 0.32, z + 0.04), 0.014));
    y.m.once(d, Stuff::Timber);
    let roof = [v2(0.62, AXLE + 0.10), v2(0.62, AXLE + 0.15), v2(0.0, AXLE + 0.62), v2(-0.62, AXLE + 0.15), v2(-0.62, AXLE + 0.10), v2(0.0, AXLE + 0.56)];
    for e in [0, 1] {
        let p = if e == 0 { [roof[0], roof[1], roof[2], roof[5]] } else { [roof[5], roof[2], roof[3], roof[4]] };
        let q: Vec<DVec2> = p.iter().map(|q| v2(q.x, q.y + foot)).collect();
        y.m.once(outward(foreplay_polyamour::building_trim::plate(&q, 0.3, z + 0.12, 0.0)), Stuff::Timber);
    }
    y.m.once(outward(foreplay_polyamour::building_trim::plate(&[v2(-0.42, foot + 0.30), v2(0.42, foot + 0.30), v2(0.42, foot + AXLE + 0.22), v2(0.0, foot + AXLE + 0.54), v2(-0.42, foot + AXLE + 0.22)], z - 0.16, z - 0.10, 0.0)), Stuff::Timber);
    y.m.tint = 0.0;
}

fn sails(y: &mut Site, s: &MillSpec, r: f64) {
    let hub = v3(0.0, s.high + AXLE, r + 0.95);
    let along = |a: f64| v3(a.sin(), a.cos(), 0.0);
    let round = |y: &mut Site, p: &[DVec2], tint: f32, stuff: Stuff, sides: usize| {
        // a lathe stands upright; the axle lies along z
        let mut m = lathe(p, DVec3::ZERO, sides);
        for v in &mut m.vertices {
            let (q, n) = (v.pos, v.normal);
            v.pos = [q[0] + hub.x as f32, -q[2] + hub.y as f32, q[1] + hub.z as f32];
            v.normal = [n[0], -n[2], n[1]];
        }
        y.m.tint = tint;
        y.m.once(m, stuff);
        y.m.tint = 0.0;
    };
    round(y, &[v2(0.0, -r - 1.2), v2(0.13, -r - 1.2), v2(0.13, -0.32), v2(0.24, -0.26), v2(0.26, 0.26), v2(0.15, 0.32), v2(0.09, 0.50), v2(0.06, 2.0), v2(0.0, 2.02)], 0.5, Stuff::Timber, 14);
    for z in [-0.24, 0.20] {
        round(y, &[v2(0.2, z), v2(0.275, z), v2(0.275, z + 0.06), v2(0.2, z + 0.06)], 0.0, Stuff::WroughtIron, 16);
    }
    let n = s.sails.max(4);
    let spin = y.r.next() * TAU;
    let tip = hub + DVec3::Z * 1.96;
    let bend = |a: f64, t: f64| hub + along(a) * (s.reach * t) + DVec3::Z * (0.05 + 0.22 * t * t);
    for k in 0..n {
        let a = spin + TAU * f64::from(k) / f64::from(n);
        let step = TAU / f64::from(n);
        let line: Vec<DVec3> = (0..=6).map(|i| bend(a, f64::from(i) / 6.0)).collect();
        // two poles bound to each other
        y.m.tint = (0.3 + 0.4 * y.r.next()) as f32;
        y.m.once(tube(&line[..4], 0.058, 7), Stuff::Timber);
        y.m.once(tube(&line[2..].iter().map(|p| *p - DVec3::Z * 0.055).collect::<Vec<_>>(), 0.042, 7), Stuff::Timber);
        y.m.tint = 0.0;
        for t in [0.36, 0.47] {
            let p = bend(a, t) - DVec3::Z * 0.03;
            y.m.once(tube(&[p - along(a) * 0.05, p + along(a) * 0.05], 0.088, 8), Stuff::Rope);
        }
        // ropes to the bowsprit and round from tip to tip
        let end = bend(a, 0.99);
        y.m.once(tube(&[end, tip], 0.010, 4), Stuff::Rope);
        let next = bend(a + step, 0.99);
        let sag: Vec<DVec3> = (0..=4).map(|i| { let t = f64::from(i) / 4.0; end.lerp(next, t) - DVec3::Y * 0.10 * (PI * t).sin() }).collect();
        y.m.once(tube(&sag, 0.010, 4), Stuff::Rope);
        y.m.tint = if y.r.next() < 0.25 { 0.35 } else { 0.1 };
        if y.r.next() < s.set {
            sail(y, &bend, a, step, s.reach);
        } else {
            // rolled up, with the cloth bulging between its ties
            let roll: Vec<DVec3> = (0..=20).map(|i| bend(a, 0.20 + 0.74 * f64::from(i) / 20.0) + DVec3::Z * 0.05).collect();
            for (i, p) in roll.windows(2).enumerate() {
                let fat = |i: usize| 0.075 + 0.045 * (i as f64 / 20.0 * PI * 5.0).sin().abs() * (1.0 - i as f64 / 34.0);
                let (r0, r1) = (fat(i), fat(i + 1));
                let up = (p[1] - p[0]).normalize();
                let x = up.cross(DVec3::Z).normalize();
                let mut m = PieceMesh::default();
                let at = |c: DVec3, r: f64, j: usize| { let t = TAU * j as f64 / 8.0; c + (x * t.cos() + DVec3::Z * t.sin()) * r };
                for j in 0..8 {
                    face_marked(&mut m, &[at(p[0], r0, j), at(p[0], r0, j + 1), at(p[1], r1, j + 1), at(p[1], r1, j)], 0.3);
                }
                y.m.once(outward(m), Stuff::Cloth);
            }
        }
        y.m.tint = 0.0;
    }
}

/// A jib: one edge laced to its spar, its free corner sheeted to the next spar, full of wind.
fn sail(y: &mut Site, bend: &impl Fn(f64, f64) -> DVec3, a: f64, step: f64, reach: f64) {
    let (low, high) = (bend(a, 0.20), bend(a, 0.95));
    let clew = bend(a + step * 0.90, 0.62) + DVec3::Z * 0.10;
    let tie = bend(a + step, 0.66);
    y.m.once(tube(&[clew, tie], 0.009, 4), Stuff::Rope);
    let n = 7usize;
    let belly = reach * 0.075;
    // u along the spar, v towards the free corner; the free edges are cut hollow
    let at = |u: f64, v: f64| {
        let hollow = 0.12 * v * (1.0 - v) * (2.0 * u - 1.0);
        let u = u - hollow;
        let edge = low.lerp(high, u);
        let p = edge.lerp(clew, v);
        // wind comes from +z and presses the cloth back
        let full = (PI * v).sin() * (PI * (u * 0.86 + 0.07)).sin();
        let seam = 0.012 * (u * PI * 7.0).sin() * v * (1.0 - v) * 4.0;
        p - DVec3::Z * (belly * full + seam)
    };
    let mut m = PieceMesh::default();
    for front in [true, false] {
        for i in 0..n {
            for j in 0..n {
                let f = |i: usize| i as f64 / n as f64;
                let c = [(f(i), f(j)), (f(i + 1), f(j)), (f(i + 1), f(j + 1)), (f(i), f(j + 1))];
                // flat pieces only: the cloth is curved, and its two sides lie close together
                for q in if j + 1 == n { vec![[c[0], c[1], c[2]]] } else { vec![[c[0], c[1], c[2]], [c[0], c[2], c[3]]] } {
                    let mut q = q.to_vec();
                    let off = if front { 0.004 } else { -0.004 };
                    let mut p: Vec<DVec3> = q.iter().map(|(u, v)| at(*u, *v) + DVec3::Z * off).collect();
                    let turn = (p[1] - p[0]).cross(p[2] - p[0]).z > 0.0;
                    if turn != front {
                        p.reverse();
                        q.reverse();
                    }
                    let first = m.vertices.len();
                    face_marked(&mut m, &p, SEEN);
                    // smooth, as cloth is
                    for (v, (a, b)) in m.vertices[first..].iter_mut().zip(&q) {
                        let d = 0.03;
                        let b = b.min(0.95);
                        let k = (at(a + d, b) - at(a - d, b)).cross(at(*a, b + d) - at(*a, b - d)).normalize();
                        v.normal = (if (k.z > 0.0) == front { k } else { -k }).as_vec3().to_array();
                    }
                }
            }
        }
    }
    y.m.once(m, Stuff::Cloth);
    // lacing round the spar, and a rope sewn into the edge
    for i in 0..9 {
        let p = bend(a, 0.24 + 0.68 * f64::from(i) / 8.0);
        let d = (high - low).normalize();
        y.m.once(tube(&[p - d * 0.012, p + d * 0.012], 0.074, 7), Stuff::Rope);
    }
    for u in [0.0, 1.0] {
        y.m.once(tube(&(0..=6).map(|j| at(u, f64::from(j) / 6.0)).collect::<Vec<_>>(), 0.012, 4), Stuff::Rope);
    }
}


#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn it_stands_on_the_ground_and_its_sails_clear_it() {
        for sails in [6, 10, 12] {
            let s = MillSpec { sails, ..MillSpec::default() };
            let m = mill(&s).model;
            let (lo, hi) = m.bounds().unwrap();
            assert!((lo.y + s.sunk).abs() < 0.05, "{lo}");
            assert!(lo.x > -s.reach - 0.3 && hi.x < s.reach + 0.3 && hi.z < 7.0, "{lo} {hi}");
            assert!(m.shapes.iter().all(|s| s.lods[0].mesh.vertices.iter().all(|v| v.pos.iter().chain(&v.normal).all(|x| x.is_finite()))));
        }
    }
}
