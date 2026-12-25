// SPDX-License-Identifier: MPL-2.0
//! A lighthouse of cut stone. Bands of green stone wind up it like the stripes of a barber's pole,
//! an arched gallery carries the lantern house, and its lens throws the light out over the sea.
//!
//! The ground is height 0, the door looks along +z.

use crate::church::{GREEN, PALE, Site, Structure, Wall, ashlar, ledge, side};
use crate::house::{self, block, face_marked, wall_panel};
use crate::kinds::{CLEAR, GLOW};
use crate::sculpt::{v2, v3};
use bevy_math::{DMat3, DVec2, DVec3};
use foreplay_polyamour::building_model::Stuff;
use foreplay_polyamour::building_openings::{OpeningHead, opening_outline};
use foreplay_polyamour::building_pieces::PieceMesh;
use foreplay_polyamour::building_trim::{TrimPart, join, lathe, panel_door, plate, sweep, tube};
use foreplay_polyamour::roman_arch::{Cell, outward, ring_cells};
use std::f64::consts::{FRAC_PI_2, PI, TAU};

#[derive(Clone, Debug, PartialEq)]
pub struct LighthouseSpec {
    /// From the plinth to the gallery.
    pub shaft: f64,
    /// Green bands side by side, and how often each goes round.
    pub bands: u32,
    pub turns: f64,
    /// How far the plinth goes on under the ground.
    pub sunk: f64,
    pub seed: u64,
}

impl Default for LighthouseSpec {
    fn default() -> Self {
        Self { shaft: 14.0, bands: 2, turns: 1.25, sunk: 2.5, seed: 1 }
    }
}

const PLINTH: f64 = 1.32;
const COURSE: f64 = 0.42;

/// A round wall that leans in a little.
struct Shaft {
    foot: f64,
    high: f64,
}

impl Shaft {
    fn radius(&self, y: f64) -> f64 {
        let t = ((y - self.foot) / self.high).clamp(0.0, 1.0);
        // a hollow curve, as a tree trunk leaves the ground
        3.15 - 0.72 * (t * (1.7 - 0.7 * t))
    }
    fn at(&self, a: f64, y: f64, z: f64) -> DVec3 {
        let r = self.radius(y) + z;
        v3(a.sin() * r, y, a.cos() * r)
    }
    /// A flat cell that touches the wall at an angle and a height, leaning with it.
    fn cell(&self, a: f64, y: f64, half: f64, out: f64) -> Cell {
        side(v3(a.sin(), 0.0, a.cos()) * (self.radius(y) + out), a, half)
    }
}

/// An opening in the shaft: the angle of its middle, half its width, the courses it takes.
struct Hole {
    a: f64,
    half: f64,
    from: usize,
    to: usize,
}

/// Builds the lighthouse.
#[must_use]
pub fn lighthouse(s: &LighthouseSpec) -> Structure {
    let mut y = Site::new(s.seed ^ 0x11_6847, true);
    let rows = (s.shaft / COURSE).round().max(12.0) as usize;
    let w = Shaft { foot: PLINTH, high: rows as f64 * COURSE };
    let turn = |v: f64| s.turns * TAU * v / w.high;

    // small windows follow the stair inside, which climbs with the bands
    let mut holes = vec![Hole { a: 0.0, half: 0.80, from: 0, to: 7 }];
    let n = ((rows as f64 - 14.0) / 7.0).max(1.0) as usize;
    for k in 0..n {
        let from = 11 + k * (rows - 14) / n;
        holes.push(Hole { a: turn((from as f64 + 1.5) * COURSE) + PI / f64::from(s.bands.max(1)) + 0.10, half: 0.46, from, to: from + 4 });
    }
    plinth(&mut y, s);
    shaft(&mut y, s, &w, rows, &holes);
    for (k, h) in holes.iter().enumerate() {
        if k == 0 {
            doorway(&mut y, &w, h);
        } else {
            window(&mut y, &w, h);
        }
    }
    let top = w.foot + w.high;
    gallery(&mut y, &w, top);
    lantern(&mut y, top + 0.92);
    Structure { model: y.m, roofs: Vec::new(), eave: top, ..Structure::default() }
}

fn ring(r: f64, h: f64, n: usize, off: f64) -> Vec<DVec3> {
    (0..n).map(|k| { let a = TAU * (k as f64 + off) / n as f64; v3(a.sin() * r, h, a.cos() * r) }).collect()
}

fn plinth(y: &mut Site, s: &LighthouseSpec) {
    let foot = ring(4.25, 0.0, 8, -0.5);
    for c in &ring_cells(&foot) {
        let w = c.width();
        y.bands = false;
        y.wall(c, &Wall { u: [0.0, w], y: [-s.sunk, PLINTH - 0.26], ends: true, ..Wall::default() });
        y.bands = true;
    }
    let up = ring(4.25, PLINTH - 0.26, 8, -0.5);
    y.m.once(outward(sweep(&ledge(0.16, 0.26, 0.5), &up, DVec3::Y, true)), PALE);
    // flags on it, cut like the pieces of a cake
    for (r0, r1, n) in [(2.7, 3.5, 20), (3.5, 4.05, 24)] {
        for k in 0..n {
            let a = [k, k + 1].map(|k| TAU * (f64::from(k) + 0.3 * r0) / f64::from(n));
            // the outer edge follows the eight sides
            let reach = |a: f64| if r1 > 4.0 { 4.0 * (PI / 8.0).cos() / ((a + PI / 8.0).rem_euclid(PI / 4.0) - PI / 8.0).cos() } else { r1 };
            let gap = 0.004;
            let p = [(a[0] + gap, r0 + gap), (a[1] - gap, r0 + gap), (a[1] - gap, reach(a[1]) - gap), (a[0] + gap, reach(a[0]) - gap)].map(|(a, r)| v2(a.sin(), -a.cos()) * r);
            let lift = y.r.pm(0.004);
            let mut slab = plate(&p, -0.06, 0.0, 0.010);
            for v in &mut slab.vertices {
                let (q, n) = (v.pos, v.normal);
                v.pos = [q[0], q[2] + (PLINTH + lift) as f32, -q[1]];
                v.normal = [n[0], n[2], -n[1]];
            }
            y.m.once(outward(slab), PALE);
        }
    }
    // steps up to the door between two cheeks with balls
    let face = 4.25 * (PI / 8.0).cos();
    let n = 7;
    for k in 0..n {
        let top = PLINTH - PLINTH * f64::from(k) / f64::from(n) - if k == 0 { 0.0 } else { 0.002 };
        let z = face - 0.05 + 0.33 * f64::from(k);
        let split = y.r.pm(0.45);
        for (a, b) in [(-0.95, split), (split, 0.95)] {
            let sag = y.r.pm(0.004);
            y.m.once(block(v3(a + 0.002, -s.sunk.min(0.8), z - 0.4), v3(b - 0.002, top + sag - 0.004, z + 0.36), 0.024), PALE);
        }
    }
    for e in [-1.0, 1.0] {
        let x: [f64; 2] = [e * 0.96, e * 1.32];
        let (a, b) = (x[0].min(x[1]), x[0].max(x[1]));
        let long = face + 0.33 * f64::from(n) - 0.15;
        // the cheek slopes with the steps
        let p = [v2(-long, -s.sunk.min(0.8)), v2(-face + 0.2, -s.sunk.min(0.8)), v2(-face + 0.2, PLINTH + 0.16), v2(-face - 0.25, PLINTH + 0.16), v2(-long + 0.42, 0.46), v2(-long, 0.46)];
        let q: Vec<DVec2> = p.iter().map(|q| v2(-q.x, q.y)).rev().collect();
        let mut cheek = plate(&q, a, b, 0.016);
        for v in &mut cheek.vertices {
            let (q, n) = (v.pos, v.normal);
            v.pos = [q[2], q[1], q[0]];
            v.normal = [n[2], n[1], n[0]];
        }
        y.m.once(outward(cheek), PALE);
        let at = v3((a + b) * 0.5, 0.46, long - 0.21);
        y.m.once(lathe(&[v2(0.0, -0.02), v2(0.15, -0.02), v2(0.15, 0.03), v2(0.08, 0.06), v2(0.08, 0.09), v2(0.15, 0.17), v2(0.175, 0.25), v2(0.15, 0.34), v2(0.08, 0.40), v2(0.0, 0.42)], at, 16), PALE);
    }
}

fn shaft(y: &mut Site, s: &LighthouseSpec, w: &Shaft, rows: usize, holes: &[Hole]) {
    for i in 0..rows {
        let h = [i, i + 1].map(|k| w.foot + k as f64 * COURSE);
        let mid = (h[0] + h[1]) * 0.5;
        let r = w.radius(mid);
        let start = y.r.next() * TAU;
        // openings cut the ring into runs
        let mut free: Vec<[f64; 2]> = Vec::new();
        let mut cut: Vec<[f64; 2]> = holes.iter().filter(|q| (q.from..q.to).contains(&i)).map(|q| { let a = (q.a - q.half / r).rem_euclid(TAU); [a, a + 2.0 * q.half / r] }).collect();
        cut.sort_by(|a, b| a[0].total_cmp(&b[0]));
        if cut.is_empty() {
            free.push([start, start + TAU]);
        }
        for (k, c) in cut.iter().enumerate() {
            let next = cut.get(k + 1).map_or(cut[0][0] + TAU, |c| c[0]);
            free.push([c[1], next]);
        }
        for f in free {
            let n = ((f[1] - f[0]) * r / 0.62).round().max(1.0) as usize;
            let mut at = f[0];
            for k in 0..n {
                let left = f[1] - at;
                let end = if k + 1 == n { f[1] } else { at + left / (n - k) as f64 * (1.0 + y.r.pm(0.22)) };
                let a = (at + end) * 0.5;
                let long = (end - at) * r;
                // which band this stone lies in
                let spin = (a / TAU - s.turns * (mid - w.foot) / w.high) * f64::from(s.bands);
                let green = s.bands > 0 && spin.rem_euclid(1.0) < 0.26;
                let p = [v2(-long * 0.5, 0.0), v2(long * 0.5, 0.0), v2(long * 0.5, COURSE), v2(-long * 0.5, COURSE)];
                let proud = y.r.pm(0.008);
                let mut stone = ashlar(&p, [-0.30, proud], 0.014, false, |_| false);
                bend(&mut stone, w, a, h[0]);
                y.m.once(stone, if green { GREEN } else { PALE });
                at = end;
            }
        }
    }
}

/// Lays a flat board against the shaft round the angle `a`, its foot at the height `h`.
fn bend(m: &mut PieceMesh, w: &Shaft, a: f64, h: f64) {
    for v in &mut m.vertices {
        let q = v.pos.map(f64::from);
        let k = a + q[0] / w.radius(h + q[1]);
        v.pos = w.at(k, h + q[1], q[2]).as_vec3().to_array();
        v.normal = (DMat3::from_rotation_y(k) * DVec3::from_array(v.normal.map(f64::from))).as_vec3().to_array();
    }
}

fn window(y: &mut Site, w: &Shaft, h: &Hole) {
    let foot = w.foot + h.from as f64 * COURSE;
    let high = (h.to - h.from) as f64 * COURSE;
    let half = h.half + 0.07;
    let c = w.cell(h.a, foot, half, 0.075);
    let hole = opening_outline(half, foot + 0.30, 0.42, 1.02, OpeningHead::Round, 14);
    y.m.once(c.bend(wall_panel([0.0, half * 2.0], [foot, foot + high], 0.42, Some(&hole), true)), PALE);
    y.run(&c, [-0.04, half * 2.0 + 0.04], foot, &[v2(-0.2, 0.0), v2(0.08, 0.0), v2(0.12, 0.04), v2(0.12, 0.11), v2(0.09, 0.14), v2(-0.2, 0.17)], 9.0, PALE);
    y.run(&c, [-0.05, half * 2.0 + 0.05], foot + high - 0.02, &ledge(0.13, 0.15, 0.25), 9.0, PALE);
    y.m.once(c.bend(block(v3(half - 0.24, foot + 0.26, -0.36), v3(half + 0.24, foot + 1.36, -0.32), 0.0)), Stuff::Glass);
    let mut bars = PieceMesh::default();
    join(&mut bars, &block(v3(half - 0.018, foot + 0.30, -0.32), v3(half + 0.018, foot + 1.32, -0.27), 0.004));
    for v in [0.62, 0.94] {
        join(&mut bars, &block(v3(half - 0.22, foot + v, -0.32), v3(half + 0.22, foot + v + 0.03, -0.275), 0.004));
    }
    y.m.tint = house::FRAME;
    y.m.once(c.bend(bars), Stuff::PaintedWood);
    y.m.tint = 0.0;
}

fn doorway(y: &mut Site, w: &Shaft, h: &Hole) {
    let high = (h.to - h.from) as f64 * COURSE;
    let half = h.half + 0.10;
    let c = w.cell(h.a, w.foot, half, 0.13);
    let (wide, tall) = (1.02, 2.26);
    let hole = opening_outline(half, w.foot, wide, tall, OpeningHead::Round, 16);
    y.m.once(c.bend(wall_panel([0.0, half * 2.0], [w.foot, w.foot + high], 0.6, Some(&hole), true)), PALE);
    y.arch(&c, half, [w.foot, w.foot + tall - wide * 0.5], wide * 0.5, 0.24, [-0.10, 0.05]);
    for (part, mesh) in panel_door(wide + 0.04, tall + 0.02, OpeningHead::Round, tall - wide * 0.5 - 0.05, 0.0) {
        let (stuff, tint) = match part {
            TrimPart::Glass => (Stuff::Glass, 0.0),
            TrimPart::Brass => (Stuff::Bronze, 0.0),
            TrimPart::Stone => (PALE, 0.0),
            TrimPart::Joinery | TrimPart::DoorLeaf => (Stuff::PaintedWood, house::SHUTTER),
        };
        y.m.tint = tint;
        let id = y.m.shape(mesh, stuff);
        y.m.place(id, c.at(half, w.foot, -0.26), DMat3::from_rotation_y(c.yaw()), DVec3::ONE);
    }
    y.m.tint = 0.0;
    let top = w.foot + high;
    y.m.once(c.bend(plate(&[v2(-0.10, top - 0.02), v2(half * 2.0 + 0.10, top - 0.02), v2(half, top + 0.42)], -0.5, 0.05, 0.012)), PALE);
    y.path(&[c.at(-0.18, top - 0.06, 0.05), c.at(half, top + 0.42, 0.05), c.at(half * 2.0 + 0.18, top - 0.06, 0.05)], &ledge(0.12, 0.15, 0.4), 0.8, PALE);
}

fn gallery(y: &mut Site, w: &Shaft, top: f64) {
    let r = w.radius(top);
    // a ring, brackets with arches between them, and a floor that stands far out
    y.m.once(outward(sweep(&ledge(0.10, 0.16, 0.25), &ring(r, top - 0.90, 40, 0.0), DVec3::Y, true)), PALE);
    let n = 20;
    for c in &ring_cells(&ring(r - 0.02, 0.0, n, 0.5)) {
        let half = c.width() * 0.5;
        let mut p = vec![v2(0.0, 0.0), v2(0.10, 0.0)];
        p.extend((0..=5).map(|i| { let a = FRAC_PI_2 * f64::from(i) / 5.0; v2(0.10 + 0.24 * a.sin(), 0.30 - 0.24 * a.cos()) }));
        p.extend((0..=5).map(|i| { let a = FRAC_PI_2 * f64::from(i) / 5.0; v2(0.36 + 0.30 * a.sin(), 0.62 - 0.26 * a.cos()) }));
        p.extend([v2(0.68, 0.74), v2(0.0, 0.74)]);
        y.m.once(outward(sweep(&p, &[c.at(half - 0.11, top - 0.74, 0.0), c.at(half + 0.11, top - 0.74, 0.0)], DVec3::Y, false)), PALE);
    }
    // little arches from bracket to bracket, their face just inside the edge
    let face = r + 0.56;
    for c in &ring_cells(&ring(face, 0.0, n, 0.0)) {
        let w = c.width();
        let half = w * 0.5 - 0.10;
        let mut p = vec![v2(0.0, top + 0.02), v2(0.0, top - 0.42)];
        p.extend((0..=10).map(|i| { let a = PI * (1.0 - f64::from(i) / 10.0); v2(w * 0.5 + a.cos() * half, top - 0.42 + a.sin() * half * 0.88) }));
        p.extend([v2(w, top - 0.42), v2(w, top + 0.02)]);
        y.m.once(c.bend(plate(&p, -0.16, 0.0, 0.010)), PALE);
    }
    let edge = ring(r + 0.55, top, 40, 0.0);
    y.m.once(outward(sweep(&[v2(-2.4, 0.0), v2(0.05, 0.0), v2(0.10, 0.03), v2(0.13, 0.09), v2(0.22, 0.12), v2(0.25, 0.16), v2(0.25, 0.27), v2(0.22, 0.30), v2(-2.4, 0.34)], &edge, DVec3::Y, true)), PALE);

    // the railing: posts, two rails and crossed bars
    let (floor, rr, n) = (top + 0.30, r + 0.62, 20);
    let at = |k: f64, h: f64| { let a = TAU * k / f64::from(n); v3(a.sin() * rr, floor + h, a.cos() * rr) };
    let post = y.m.shape(lathe(&[v2(0.0, 0.0), v2(0.05, 0.0), v2(0.05, 0.03), v2(0.024, 0.06), v2(0.022, 1.06), v2(0.034, 1.08), v2(0.045, 1.13), v2(0.030, 1.18), v2(0.0, 1.195)], DVec3::ZERO, 8), Stuff::WroughtIron);
    for k in 0..n {
        let k = f64::from(k);
        y.m.stand(post, at(k, 0.0), 0.0);
        for (a, b) in [(0.14, 0.92), (0.92, 0.14)] {
            y.m.once(tube(&[at(k, a), at(k + 1.0, b)], 0.010, 5), Stuff::WroughtIron);
        }
        let mid = at(k + 0.5, 0.53);
        y.m.once(tube(&(0..=10).map(|i| { let a = TAU * f64::from(i) / 10.0; let t = TAU * (k + 0.5) / f64::from(n); mid + v3(t.cos() * a.cos(), a.sin(), -t.sin() * a.cos()) * 0.13 }).collect::<Vec<_>>(), 0.010, 5), Stuff::WroughtIron);
    }
    for (h, t) in [(0.14, 0.014), (0.92, 0.014), (1.04, 0.024)] {
        let line: Vec<DVec3> = (0..=40).map(|i| at(f64::from(i) * 0.5, h)).collect();
        y.m.once(tube(&line, t, 6), Stuff::WroughtIron);
    }
}

fn lantern(y: &mut Site, floor: f64) {
    let floor = floor - 0.60;
    let r = 1.62;
    // a low round wall with panels
    let sides = ring_cells(&ring(r, 0.0, 12, 0.5));
    for (k, c) in sides.iter().enumerate() {
        let w = c.width();
        let hole = [v2(0.13, floor + 0.24), v2(w - 0.13, floor + 0.24), v2(w - 0.13, floor + 0.80), v2(0.13, floor + 0.80)];
        y.m.once(c.bend(wall_panel([0.0, w], [floor, floor + 1.0], 0.07, Some(&hole), false)), PALE);
        y.m.once(c.bend(block(v3(0.05, floor + 0.1, -0.30), v3(w - 0.05, floor + 0.95, -0.05), 0.0)), if k % 2 == 0 { GREEN } else { PALE });
    }
    y.m.once(outward(sweep(&ledge(0.09, 0.14, 0.05), &ring(r, floor, 12, 0.5), DVec3::Y, true)), PALE);
    y.m.once(outward(sweep(&ledge(0.12, 0.14, 0.40), &ring(r, floor + 0.96, 12, 0.5), DVec3::Y, true)), PALE);
    let (foot, high) = (floor + 1.10, 2.10);
    let rg = 1.52;
    // the glass, held by bars that cross like a net
    let mut glass = PieceMesh::default();
    for c in &ring_cells(&ring(rg, 0.0, 24, 0.0)) {
        face_marked(&mut glass, &[c.at(0.0, foot, 0.0), c.at(c.width(), foot, 0.0), c.at(c.width(), foot + high, 0.0), c.at(0.0, foot + high, 0.0)], 0.3);
    }
    y.m.tint = CLEAR;
    y.m.once(glass, Stuff::Glass);
    y.m.tint = 0.0;
    for k in 0..12 {
        for e in [-1.0, 1.0] {
            let line: Vec<DVec3> = (0..=8).map(|i| { let t = f64::from(i) / 8.0; let a = TAU * (f64::from(k) + e * t * 2.0) / 12.0; v3(a.sin() * (rg + 0.012), foot + high * t, a.cos() * (rg + 0.012)) }).collect();
            y.m.once(tube(&line, 0.022, 6), Stuff::Bronze);
        }
    }
    for h in [0.0, high * 0.5, high] {
        y.m.once(outward(sweep(&[v2(-0.04, -0.035), v2(0.045, -0.035), v2(0.045, 0.035), v2(-0.04, 0.035)], &ring(rg, foot + h, 24, 0.0), DVec3::Y, true)), Stuff::Bronze);
    }
    // the lens: rings of glass prisms round the flame, in a bronze frame on a foot
    y.m.once(lathe(&[v2(0.0, 0.0), v2(0.50, 0.0), v2(0.50, 0.06), v2(0.20, 0.12), v2(0.16, 0.30), v2(0.24, 0.36), v2(0.60, 0.40), v2(0.60, 0.45), v2(0.0, 0.45)], v3(0.0, foot - 0.12, 0.0), 20), Stuff::Bronze);
    let low = foot + 0.34;
    let tall = 1.44;
    let belly = |t: f64| 0.34 + 0.30 * (PI * t).sin().sqrt();
    let mut p = vec![v2(0.0, 0.0)];
    let n = 15;
    for k in 0..n {
        let (a, b) = (f64::from(k) / f64::from(n), f64::from(k + 1) / f64::from(n));
        let out = belly((a + b) * 0.5);
        p.extend([v2(out - 0.055, tall * a + 0.004), v2(out, tall * (a + b) * 0.5), v2(out - 0.055, tall * b - 0.004)]);
    }
    p.push(v2(0.0, tall));
    y.m.tint = GLOW;
    y.m.once(lathe(&p, v3(0.0, low, 0.0), 24), Stuff::Glass);
    y.m.tint = 0.0;
    for k in 0..8 {
        let a = TAU * f64::from(k) / 8.0;
        let line: Vec<DVec3> = (0..=12).map(|i| { let t = f64::from(i) / 12.0; let r = belly(t.clamp(0.02, 0.98)) + 0.02; v3(a.sin() * r, low + tall * t, a.cos() * r) }).collect();
        y.m.once(tube(&line, 0.016, 5), Stuff::Bronze);
    }
    // the copper roof with its ribs and gutter heads
    let eave = foot + high;
    y.m.once(outward(sweep(&[v2(-0.4, 0.0), v2(0.16, 0.0), v2(0.22, 0.03), v2(0.25, 0.09), v2(0.25, 0.17), v2(0.20, 0.20), v2(-0.4, 0.24)], &ring(rg, eave, 24, 0.0), DVec3::Y, true)), Stuff::Verdigris);
    let dome = |t: f64| { let a = FRAC_PI_2 * t; v2((rg + 0.10) * a.cos().powf(0.9), 0.20 + 1.12 * a.sin()) };
    let mut p: Vec<DVec2> = (0..=14).map(|i| dome(f64::from(i) / 14.0 * 0.90)).collect();
    let neck = p[p.len() - 1];
    p.extend([v2(0.20, neck.y + 0.03), v2(0.20, neck.y + 0.24), v2(0.32, neck.y + 0.27), v2(0.32, neck.y + 0.31), v2(0.12, neck.y + 0.44), v2(0.10, neck.y + 0.50), v2(0.20, neck.y + 0.60), v2(0.23, neck.y + 0.70), v2(0.19, neck.y + 0.81), v2(0.08, neck.y + 0.88), v2(0.0, neck.y + 0.90)]);
    y.m.once(lathe(&p, v3(0.0, eave, 0.0), 32), Stuff::Verdigris);
    for k in 0..12 {
        let a = TAU * f64::from(k) / 12.0;
        let at = |t: f64| { let q = dome(t); v3(a.sin() * q.x, eave + q.y, a.cos() * q.x) };
        y.m.once(tube(&(0..=10).map(|i| at(f64::from(i) / 10.0 * 0.90)).collect::<Vec<_>>(), 0.026, 6), Stuff::Verdigris);
        let head = v3(a.sin() * (rg + 0.27), eave + 0.09, a.cos() * (rg + 0.27));
        y.m.once(lathe(&[v2(0.0, -0.09), v2(0.045, -0.075), v2(0.075, 0.0), v2(0.045, 0.075), v2(0.0, 0.09)], head, 8), Stuff::Verdigris);
    }
    vane(y, eave + neck.y + 0.86);
}

/// A rod with the four winds and a small ship that turns with them.
fn vane(y: &mut Site, foot: f64) {
    let iron = Stuff::WroughtIron;
    y.m.once(tube(&[v3(0.0, foot, 0.0), v3(0.0, foot + 1.95, 0.0)], 0.018, 6), iron);
    for k in 0..4 {
        let t = DMat3::from_rotation_y(FRAC_PI_2 * f64::from(k));
        let at = |x: f64, h: f64| v3(0.0, foot + 0.45, 0.0) + t * v3(x, h, 0.0);
        y.m.once(tube(&[at(0.0, 0.0), at(0.42, 0.0)], 0.010, 5), iron);
        y.m.once(lathe(&[v2(0.0, -0.04), v2(0.035, 0.0), v2(0.0, 0.04)], at(0.45, 0.0), 8), iron);
    }
    let c = side(v3(0.0, foot + 1.0, 0.0), 0.7, 0.5);
    let flat = |y: &mut Site, p: &[[f64; 2]]| {
        let p: Vec<DVec2> = p.iter().map(|q| v2(q[0] + 0.5, q[1])).collect();
        y.m.once(c.bend(outward(plate(&p, -0.008, 0.008, 0.002))), iron);
    };
    flat(y, &[[-0.46, 0.10], [-0.34, 0.0], [0.30, 0.0], [0.52, 0.16], [0.30, 0.10]]);
    flat(y, &[[-0.32, 0.16], [-0.04, 0.13], [-0.03, 0.62]]);
    flat(y, &[[0.02, 0.13], [0.40, 0.17], [0.20, 0.40], [0.02, 0.76]]);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn it_stands_and_carries_its_light() {
        let c = lighthouse(&LighthouseSpec::default());
        let (lo, hi) = c.model.bounds().unwrap();
        assert!((-2.6..-2.3).contains(&lo.y) && (20.0..25.0).contains(&hi.y), "{lo} {hi}");
        assert!(lo.x > -4.6 && hi.x < 4.6 && hi.z < 7.0, "{lo} {hi}");
        let glows = c.model.pieces.iter().filter(|p| p.tint == GLOW && c.model.shapes[p.shape as usize].stuff == Stuff::Glass).count();
        assert_eq!(glows, 1);
    }
}
