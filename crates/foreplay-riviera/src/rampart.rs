// SPDX-License-Identifier: MPL-2.0
//! The wall round a hill town, in three parts that fit together: a bay of wall, a tower and a
//! gatehouse. Cut stone in courses with green bands, a foot that leans out, a walk on top that
//! stands out over rows of little arches, and round-headed merlons.
//!
//! Height 0 is the ground inside the town, and the field lies along +z.

use crate::church::{GREEN, PALE, SEEN, Site, Structure, Wall, ashlar, ledge, side};
use crate::house::{block, face_marked, wall_panel};
use crate::sculpt::{dolphin, v2, v3};
use bevy_math::{DMat3, DVec2, DVec3};
use foreplay_polyamour::building_model::Stuff;
use foreplay_polyamour::building_pieces::PieceMesh;
use foreplay_polyamour::building_trim::{join, lathe, plate, sweep};
use foreplay_polyamour::dome_kit::{Finial, finial};
use foreplay_polyamour::gothic::{Gap, cell_turn, round_ring};
use foreplay_polyamour::roman_arch::{Cell, outward, ring_cells};
use std::f64::consts::{FRAC_PI_2, PI, TAU};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Bit {
    /// A bay of wall; its pilaster stands at its left end and hides the joint with the next bay.
    Bay,
    Tower,
    Gate,
}

#[derive(Clone, Debug, PartialEq)]
pub struct RampartSpec {
    pub bit: Bit,
    /// Length of a bay.
    pub long: f64,
    /// From the ground inside to the walk on top.
    pub high: f64,
    /// How much lower the ground lies in the field, and how far the walls go on under it.
    pub drop: f64,
    pub sunk: f64,
    /// Corners of a tower, and from its middle to its faces.
    pub sides: u32,
    pub radius: f64,
    /// A tower with a tiled roof.
    pub roof: bool,
    pub seed: u64,
}

impl RampartSpec {
    #[must_use]
    pub fn new(bit: Bit) -> Self {
        let high = match bit {
            Bit::Bay => 9.0,
            _ => 12.0,
        };
        Self { bit, long: 7.0, high, drop: 1.5, sunk: 1.5, sides: 12, radius: 4.2, roof: false, seed: 1 }
    }
}

/// Faces of a bay: the field side, how far the parapet stands out over it, and the town side.
const FIELD: f64 = 1.0;
const OVER: f64 = 0.32;
const TOWN: f64 = -1.3;
/// Parapet over the walk, and its thickness.
const BREAST: f64 = 1.0;
const THICK: f64 = 0.55;
/// Half the clear width of the gate, height where its arch springs, half its size.
pub const GATE_HALF: f64 = 3.0;
const GATE_SPRING: f64 = 4.4;
const GATE: [f64; 2] = [5.6, 4.3];
/// How much the foot leans out for every metre down.
const LEAN: f64 = 0.24;

/// Builds one part of the wall.
#[must_use]
pub fn rampart(s: &RampartSpec) -> Structure {
    let mut y = Site::new(s.seed ^ 0x7A11, true);
    match s.bit {
        Bit::Bay => bay(&mut y, s),
        Bit::Tower => tower(&mut y, s),
        Bit::Gate => gate(&mut y, s),
    }
    Structure { model: y.m, roofs: y.roofs, eave: s.high }
}

/// Height of the string course; the foot leans out below it.
fn belt(s: &RampartSpec) -> f64 {
    (3.6 - s.drop).min(s.high - 3.2).max(1.0 - s.drop)
}

/// Moves the points of the stones laid since `from`; each stands once and is not turned.
fn shift(y: &mut Site, from: usize, f: impl Fn(DVec3) -> DVec3) {
    for q in &y.m.pieces[from..] {
        let at = DVec3::from_array(std::array::from_fn(|r| f64::from(q.m[r][3])));
        for v in y.m.shapes[q.shape as usize].lods.iter_mut().flat_map(|l| &mut l.mesh.vertices) {
            v.pos = (f(at + DVec3::from_array(v.pos.map(f64::from))) - at).as_vec3().to_array();
        }
    }
}

const STRING: [[f64; 2]; 8] = [[-0.25, -0.12], [0.02, -0.12], [0.09, -0.05], [0.13, 0.0], [0.13, 0.12], [0.09, 0.19], [0.0, 0.24], [-0.25, 0.24]];

fn string() -> Vec<DVec2> {
    STRING.iter().map(|p| v2(p[0], p[1])).collect()
}

/// A merlon with a round head, `w` wide, its foot in the middle of its depth. Pale and green.
fn merlon(y: &mut Site, w: f64, deep: f64, high: f64) -> [u32; 2] {
    let (h, d) = (w * 0.5, deep * 0.5);
    let mut pale = PieceMesh::default();
    let c = high * 0.34;
    let cut = y.r.pm(0.22) * w;
    let j = 0.003;
    let mut lay = |a: f64, b: f64, y0: f64, y1: f64, out: f64| join(&mut pale, &block(v3(a + j, y0, -d), v3(b - j, y1 - j, d + out), 0.018));
    lay(-h, cut, 0.0, c, y.r.pm(0.006));
    lay(cut, h, 0.0, c, y.r.pm(0.006));
    lay(-h, h, c, c * 2.0, y.r.pm(0.006));
    // the head
    let foot = c * 2.0 + 0.13;
    let mut p = vec![v2(-h - 0.03, foot), v2(h + 0.03, foot)];
    p.extend((1..=9).map(|i| { let a = PI * f64::from(i) / 10.0; v2(a.cos() * (h + 0.03), foot + 0.05 + a.sin() * (high - foot - 0.05)) }));
    join(&mut pale, &plate(&p, -d - 0.03, d + 0.03, 0.022));
    let band = block(v3(-h + 0.012, c * 2.0, -d + 0.012), v3(h - 0.012, foot, d - 0.012), 0.010);
    [y.m.shape(pale, PALE), y.m.shape(band, GREEN)]
}

/// Parapet with merlons along the outer face of a cell from `x[0]` to `x[1]`, `n` merlons with an
/// opening at both ends; the walk lies at `top`.
fn breast(y: &mut Site, c: &Cell, x: [f64; 2], top: f64, n: usize, ends: bool) {
    y.wall(c, &Wall { u: x, y: [top - 0.10, top + BREAST - 0.10], ends, back: Some(THICK), ..Wall::default() });
    // mortar between both faces, so that no light falls through the joints
    let mut core = PieceMesh::default();
    let at = |u: f64, h: f64, z: f64| v3(u, top + h, -z);
    let (a, b, h) = (x[0] + 0.03, x[1] - 0.03, BREAST - 0.12);
    face_marked(&mut core, &[at(a, -0.1, 0.04), at(b, -0.1, 0.04), at(b, h, 0.04), at(a, h, 0.04)], SEEN);
    let d = THICK - 0.04;
    face_marked(&mut core, &[at(b, -0.1, d), at(a, -0.1, d), at(a, h, d), at(b, h, d)], SEEN);
    y.m.once(c.bend(core), Stuff::Mortar);
    // a sloping sill between the merlons throws off the rain
    let sill = [v2(-THICK - 0.04, 0.0), v2(0.03, 0.0), v2(0.07, 0.03), v2(0.07, 0.07), v2(0.03, 0.10), v2(-THICK * 0.5, 0.135), v2(-THICK - 0.04, 0.10)];
    y.run(c, x, top + BREAST - 0.10, &sill, 1.2, PALE);
    if n == 0 {
        return;
    }
    let pitch = (x[1] - x[0]) / n as f64;
    let kinds = [merlon(y, pitch * 0.56, THICK - 0.05, 1.02), merlon(y, pitch * 0.56, THICK - 0.05, 1.02)];
    for i in 0..n {
        let k = kinds[(y.r.next() * 2.0) as usize % 2];
        let at = c.at(x[0] + pitch * (i as f64 + 0.5), top + BREAST + 0.02, -THICK * 0.5);
        for id in k {
            y.m.stand(id, at, c.yaw() + y.r.pm(0.008));
        }
    }
}

/// An arrow slit in a frame of one stone.
const SLIT: [f64; 2] = [0.36, 1.70];

fn slit_gap(u: f64, foot: f64) -> Gap {
    Gap::Box { u: [u - SLIT[0], u + SLIT[0]], y: [foot, foot + SLIT[1]] }
}

fn slit(y: &mut Site, c: &Cell, u: f64, foot: f64) {
    // a tall slit with a round eye at its foot
    let (w, low, high) = (0.055, foot + 0.38, foot + SLIT[1] - 0.24);
    let mut hole: Vec<DVec2> = (0..=10).map(|i| { let a = FRAC_PI_2 + 0.42 + (TAU - 0.84) * f64::from(i) / 10.0; v2(u, low) + v2(a.cos(), a.sin()) * 0.135 }).collect();
    hole.extend([v2(u + w, high), v2(u - w, high)]);
    y.m.once(c.bend(wall_panel([u - SLIT[0], u + SLIT[0]], [foot, foot + SLIT[1]], 0.34, Some(&hole), true)), PALE);
    y.m.once(c.bend(block(v3(u - 0.3, foot + 0.1, -0.40), v3(u + 0.3, foot + SLIT[1] - 0.1, -0.33), 0.0)), Stuff::Dark);
}

/// Flags of a walk from `lo` to `hi`, and the mass of the wall under them.
fn walk(y: &mut Site, lo: DVec2, hi: DVec2, top: f64) {
    y.m.once(block(v3(lo.x, top - 1.0, lo.y), v3(hi.x, top - 0.12, hi.y), 0.0), PALE);
    let rows = ((hi.y - lo.y) / 0.62).round().max(1.0);
    for k in 0..rows as usize {
        let z = [k, k + 1].map(|k| lo.y + (hi.y - lo.y) * k as f64 / rows);
        let mut x = lo.x;
        while x < hi.x - 0.02 {
            let mut long = 0.65 + 0.6 * y.r.next();
            if hi.x - x - long < 0.4 {
                long = hi.x - x;
            }
            let lift = y.r.pm(0.006);
            y.m.once(block(v3(x + 0.004, top - 0.14, z[0] + 0.004), v3(x + long - 0.004, top + lift, z[1] - 0.004), 0.016), PALE);
            x += long;
        }
    }
}

fn bay(y: &mut Site, s: &RampartSpec) {
    let half = s.long * 0.5;
    let (low, belt) = (-s.drop - s.sunk, belt(s));
    let field = side(v3(0.0, 0.0, FIELD), 0.0, half);
    let town = side(v3(0.0, 0.0, TOWN), PI, half);
    let hang = s.high - 0.34;
    // the field side, leaning out at its foot
    let from = y.m.pieces.len();
    y.wall(&field, &Wall { u: [0.0, s.long], y: [low, belt], ..Wall::default() });
    y.strip(&field, [-0.50, 0.50], [low, belt], OVER);
    shift(y, from, |p| p + DVec3::Z * (belt - p.y).max(0.0) * LEAN);
    y.wall(&field, &Wall { u: [0.0, s.long], y: [belt, s.high - 0.1], ..Wall::default() });
    y.strip(&field, [-0.50, 0.50], [belt, s.high - 0.1], OVER);
    y.run(&field, [0.30, s.long - 0.30], belt, &string(), 1.4, PALE);
    y.run(&field.moved(-OVER, 0.0), [-0.56, 0.56], belt, &string(), 9.0, PALE);
    y.arches(&field, [0.52, s.long - 0.48], |_| hang, OVER);
    y.run(&field, [-0.03, s.long + 0.03], hang - 0.01, &ledge(OVER + 0.10, 0.26, 0.2), 1.3, PALE);
    // the parapet, with a merlon over the joint
    let front = field.moved(-OVER, 0.0);
    let n = ((s.long - 1.1) / 2.0).round().max(1.0);
    let gap = (s.long - 1.1) / (n + 0.44) * 0.44;
    breast(y, &front, [0.55 + gap * 0.5, s.long - 0.55 - gap * 0.5], s.high, n as usize, true);
    for x in [[0.55, 0.55 + gap * 0.5], [s.long - 0.55 - gap * 0.5, s.long]] {
        breast(y, &front, x, s.high, 0, false);
    }
    let post = front.moved(-0.04, 0.0);
    y.wall(&post, &Wall { u: [-0.55, 0.55], y: [s.high - 0.10, s.high + BREAST + 0.02], ends: true, back: Some(THICK + 0.10), ..Wall::default() });
    let k = merlon(y, 1.14, THICK + 0.10, 1.12);
    for id in k {
        y.m.stand(id, post.at(0.0, s.high + BREAST + 0.02, -(THICK + 0.10) * 0.5), post.yaw());
    }
    // the town side
    y.wall(&town, &Wall { u: [0.0, s.long], y: [-s.sunk, s.high - 0.16], ..Wall::default() });
    y.run(&town, [0.0, s.long], s.high - 0.16, &ledge(0.13, 0.18, 0.3), 1.3, PALE);
    walk(y, v2(-half, TOWN + 0.02), v2(half, FIELD + OVER - THICK + 0.02), s.high);
}

/// Corners of an even figure whose faces lie at `r` from the middle, one face along +z.
fn corners(n: u32, r: f64, h: f64) -> Vec<DVec3> {
    let out = r / (PI / f64::from(n)).cos();
    (0..n).map(|k| { let a = TAU * (f64::from(k) - 0.5) / f64::from(n); v3(a.sin() * out, h, a.cos() * out) }).collect()
}

fn tower(y: &mut Site, s: &RampartSpec) {
    let (n, r) = (s.sides.max(4), s.radius);
    let (low, belt, hang) = (-s.drop - s.sunk, belt(s), s.high - 0.34);
    let foot = y.m.pieces.len();
    for c in &ring_cells(&corners(n, r, 0.0)) {
        y.wall(c, &Wall { u: [0.0, c.width()], y: [low, belt], ends: true, ..Wall::default() });
    }
    shift(y, foot, |p| { let k = 1.0 + (belt - p.y).max(0.0) * LEAN / r; v3(p.x * k, p.y, p.z * k) });
    let upper = ring_cells(&corners(n, r, 0.0));
    let wide = upper[0].width();
    // what stands out over the wall is longer round the corner
    let turn = OVER * (PI / f64::from(n)).tan() - 0.012;
    // slits wind up the tower, or stand in pairs over each other
    let room = hang - 1.0 - belt - 0.5 - SLIT[1];
    for (i, c) in upper.iter().enumerate() {
        let mut slits: Vec<DVec2> = Vec::new();
        if n > 6 && i % 2 == 0 && room > 0.0 {
            slits.push(v2(wide * 0.5, belt + 0.5 + room * ((i / 2) as f64 * 0.618).fract()));
        } else if n <= 6 && room > 0.0 {
            slits.extend([0.28, 0.72].iter().enumerate().map(|(k, u)| v2(wide * u, belt + 0.5 + room * if k == 0 { 0.25 } else { 0.7 })));
        }
        let gaps: Vec<Gap> = slits.iter().map(|p| slit_gap(p.x, p.y)).collect();
        y.wall(c, &Wall { u: [0.0, wide], y: [belt, s.high - 0.1], gaps: &gaps, ends: true, ..Wall::default() });
        for p in slits {
            slit(y, c, p.x, p.y);
        }
        y.arches(c, [-turn, wide + turn], |_| hang, OVER);
    }
    y.m.once(outward(sweep(&string(), &corners(n, r, belt), DVec3::Y, true)), PALE);
    y.m.once(outward(sweep(&ledge(OVER + 0.10, 0.26, 0.2), &corners(n, r, hang - 0.01), DVec3::Y, true)), PALE);
    let per = if n > 6 { 1 } else { ((wide + OVER * 2.0) / 2.0).round().max(1.0) as usize };
    let top = ring_cells(&corners(n, r + OVER, 0.0));
    // the walk: flags cut to the figure
    let floor: Vec<DVec2> = corners(n, r + OVER - 0.1, 0.0).iter().map(|p| v2(p.x, -p.z)).collect();
    let mut slab = plate(&floor, -0.5, 0.0, 0.0);
    for v in &mut slab.vertices {
        let (q, m) = (v.pos, v.normal);
        v.pos = [q[0], q[2] + s.high as f32, -q[1]];
        v.normal = [m[0], m[2], -m[1]];
    }
    y.m.once(outward(slab), PALE);
    if !s.roof {
        for c in &top {
            breast(y, c, [0.0, c.width()], s.high, per, true);
        }
        return;
    }
    // an open storey of piers and round arches under a tiled roof
    let (sill, spring, head) = (s.high + 0.95, s.high + 1.85, s.high + 3.1);
    for c in &top {
        let w = c.width();
        let k = if n > 6 { 1 } else { 2 };
        let bays: Vec<f64> = (0..k).map(|i| w * (f64::from(i) + 0.5) / f64::from(k)).collect();
        let r = if n > 6 { (w * 0.5 - 0.46).max(0.3) } else { 0.72 };
        let gaps: Vec<Gap> = bays.iter().map(|u| crate::church::round_arch(*u, sill, spring, r, 0.24)).collect();
        y.wall(c, &Wall { u: [0.0, w], y: [s.high - 0.1, head], gaps: &gaps, ends: true, back: Some(0.5), ..Wall::default() });
        for u in bays {
            y.arch(c, u, [sill, spring], r, 0.24, [-0.52, 0.035]);
            let p = [v2(-0.56, 0.0), v2(0.06, 0.0), v2(0.09, 0.04), v2(0.09, 0.10), v2(0.04, 0.13), v2(-0.56, 0.13)];
            y.run(c, [u - r - 0.2, u + r + 0.2], sill - 0.13, &p, 9.0, PALE);
        }
    }
    y.m.once(outward(sweep(&ledge(0.30, 0.28, 0.3), &corners(n, r + OVER, head), DVec3::Y, true)), PALE);
    let peak = v3(0.0, head + 0.26 + (r + 0.9) * 0.62, 0.0);
    let eave = corners(n, r + OVER + 0.55, head + 0.24);
    for i in 0..eave.len() {
        let (a, b) = (eave[i], eave[(i + 1) % eave.len()]);
        y.slope(vec![a, b, peak]);
        y.ridge(b, peak);
    }
    finial(&mut y.m, peak + DVec3::Y * 0.02, 1.25, Finial::Ball, Stuff::Verdigris);
}

fn gate(y: &mut Site, s: &RampartSpec) {
    let ([w, d], a) = (GATE, GATE_HALF);
    let (low, hang) = (-s.drop - s.sunk, s.high - 0.34);
    let spring = GATE_SPRING;
    let crown = spring + a;
    for (yaw, z) in [(0.0, d), (PI, d)] {
        let c = side(DMat3::from_rotation_y(yaw) * v3(0.0, 0.0, z), yaw, w);
        let gap = crate::church::round_arch(w, low - 1.0, spring, a, 0.62);
        let mut gaps = vec![gap];
        let mut slits = Vec::new();
        if yaw == 0.0 {
            slits = vec![v2(1.12, 1.9), v2(w * 2.0 - 1.12, 1.9)];
            gaps.extend(slits.iter().map(|p| slit_gap(p.x, p.y)));
        }
        y.wall(&c, &Wall { u: [0.0, w * 2.0], y: [low, s.high - 0.1], gaps: &gaps, ends: true, ..Wall::default() });
        for p in slits {
            slit(y, &c, p.x, p.y);
        }
        y.arch(&c, w, [low, spring], a, 0.62, [-0.55, 0.06]);
        // a moulding round the arch, on two leafy corbels
        let ring = [v2(a + 0.60, -0.1), v2(a + 0.60, 0.09), v2(a + 0.66, 0.15), v2(a + 0.74, 0.16), v2(a + 0.80, 0.11), v2(a + 0.80, -0.1)];
        let line: Vec<DVec3> = (0..=28).map(|i| { let t = PI * f64::from(i) / 28.0; c.at(w + t.cos() * a, spring + t.sin() * a, 0.0) }).collect();
        let flat: Vec<DVec2> = ring.iter().map(|q| v2(q.x - a, q.y)).collect();
        y.m.once(outward(sweep(&flat, &line, c.out(), false)), PALE);
        for e in [-1.0, 1.0] {
            y.m.once(c.bend(block(v3(w + e * (a + 0.70) - 0.16, spring - 0.26, -0.05), v3(w + e * (a + 0.70) + 0.16, spring, 0.20), 0.03)), PALE);
        }
        y.arches(&c, [0.012 - OVER, w * 2.0 + OVER - 0.012], |_| hang, OVER);
        if yaw == 0.0 {
            medallion(y, &c, v2(w, (crown + 0.9 + hang - 0.6) * 0.5), ((hang - 0.7 - crown - 0.9) * 0.5).clamp(0.5, 1.1));
        }
    }
    for e in [-1.0, 1.0] {
        // outer side, and the side of the passage
        let c = side(v3(e * w, 0.0, 0.0), e * FRAC_PI_2, d);
        y.wall(&c, &Wall { u: [0.0, d * 2.0], y: [low, s.high - 0.1], ends: true, ..Wall::default() });
        y.arches(&c, [0.012 - OVER, d * 2.0 + OVER - 0.012], |_| hang, OVER);
        let c = side(v3(e * a, 0.0, 0.0), -e * FRAC_PI_2, d - 0.5);
        y.wall(&c, &Wall { u: [0.0, d * 2.0 - 1.0], y: [low, spring], ..Wall::default() });
        y.run(&c, [0.0, d * 2.0 - 1.0], spring - 0.12, &ledge(0.10, 0.16, 0.2), 1.3, PALE);
        leaf(y, e, spring + 0.2);
    }
    vault(y, a, spring, [-d + 0.5, d - 0.5]);
    // belt round the outside, walk and parapet
    let rect = |o: f64, h: f64| vec![v3(-w - o, h, d + o), v3(w + o, h, d + o), v3(w + o, h, -d - o), v3(-w - o, h, -d - o)];
    y.m.once(outward(sweep(&ledge(OVER + 0.10, 0.26, 0.2), &rect(0.0, hang - 0.01), DVec3::Y, true)), PALE);
    walk(y, v2(-w - OVER + 0.5, -d - OVER + 0.5), v2(w + OVER - 0.5, d + OVER - 0.5), s.high);
    for c in &ring_cells(&rect(OVER, 0.0)) {
        let long = c.width();
        breast(y, c, [0.0, long], s.high, (long / 1.9).round() as usize, true);
    }
}

/// The stones of a round vault along z, seen from below. Every fifth ring is green.
pub(crate) fn vault(y: &mut Site, a: f64, spring: f64, z: [f64; 2]) {
    let n = (std::f64::consts::PI * a / 0.44).round() as u32 | 1;
    let mut k = 0;
    let mut at_z = z[0];
    while at_z < z[1] - 0.05 {
        let end = if z[1] - at_z < 0.8 { z[1] } else { at_z + 0.62 };
        for i in 0..n {
            let t = [i, i + 1].map(|i| PI * f64::from(i) / f64::from(n));
            let at = |t: f64, r: f64| v2(t.cos() * r, spring + t.sin() * r);
            let low = a + y.r.pm(0.006);
            // the face that shows looks inwards, so the stone lies on its side
            let long = low * (t[1] - t[0]);
            let deep = end - at_z;
            let mut m = ashlar(&[v2(0.0, 0.0), v2(deep, 0.0), v2(deep, long), v2(0.0, long)], [-0.2, 0.0], 0.012, false, |_| false);
            let (p, q) = (at(t[0], low), at(t[1], low));
            let up = (q - p).normalize();
            let turn = DMat3::from_cols(DVec3::Z, up.extend(0.0), DVec3::Z.cross(up.extend(0.0)));
            for v in &mut m.vertices {
                v.pos = (v3(p.x, p.y, at_z) + turn * DVec3::from_array(v.pos.map(f64::from))).as_vec3().to_array();
                v.normal = (turn * DVec3::from_array(v.normal.map(f64::from))).as_vec3().to_array();
            }
            y.m.once(m, if k % 5 == 4 { GREEN } else { PALE });
        }
        at_z = end;
        k += 1;
    }
}

/// Two dolphins round a star in a ring of stone, the sign of the town.
fn medallion(y: &mut Site, c: &Cell, at: DVec2, r: f64) {
    let ring = [v2(r * 0.78, -0.1), v2(r * 0.78, 0.04), v2(r * 0.84, 0.10), v2(r * 0.92, 0.12), v2(r, 0.06), v2(r, -0.1)];
    round_ring(&mut y.m, c, at.x, at.y, 0.0, &ring, 16, PALE);
    let disc: Vec<DVec2> = (0..28).map(|i| at + DVec2::from_angle(TAU * f64::from(i) / 28.0) * r * 0.80).collect();
    y.m.once(c.bend(ashlar(&disc, [-0.05, 0.03], 0.004, false, |_| false)), GREEN);
    let fish = y.m.shape(dolphin(0.055), PALE);
    let turn = cell_turn(c);
    let k = r * 0.86;
    for e in [-1.0, 1.0] {
        let t = turn * if e > 0.0 { DMat3::from_rotation_y(FRAC_PI_2) } else { DMat3::from_rotation_y(-FRAC_PI_2) };
        y.m.place(fish, c.at(at.x + e * r * 0.33, at.y - r * 0.56, 0.03), t, v3(k * 0.6, k, k * 0.8));
    }
    let star: Vec<DVec2> = (0..16).map(|i| at + v2(0.0, r * 0.42) + DVec2::from_angle(FRAC_PI_2 + TAU * f64::from(i) / 16.0) * r * if i % 2 == 0 { 0.24 } else { 0.10 }).collect();
    y.m.once(c.bend(plate(&star, 0.0, 0.10, 0.02)), PALE);
}

/// A leaf of the gate, open against the passage wall on the side `e`.
fn leaf(y: &mut Site, e: f64, high: f64) {
    let x = e * (GATE_HALF - 0.16);
    let (z0, long, n) = (0.55, 2.86, 9);
    let on = |a: f64, b: f64| (x + e * a, x + e * b);
    let span = |p: (f64, f64)| (p.0.min(p.1), p.0.max(p.1));
    for k in 0..n {
        let z = [k, k + 1].map(|k| z0 + long * f64::from(k) / f64::from(n));
        // the head follows the arch it closes
        let up = |z: f64| { let u = (z - z0 - 0.05).clamp(0.0, 2.8); high - 0.45 + (GATE_HALF.powi(2) - (GATE_HALF - u - 0.1).powi(2)).max(0.0).sqrt() * 0.62 };
        let (a, b) = span(on(-0.02, 0.07));
        y.m.tint = (0.45 + 0.35 * y.r.next()) as f32;
        let top = up((z[0] + z[1]) * 0.5);
        y.m.once(block(v3(a, 0.06, z[0] + 0.004), v3(b, top, z[1] - 0.004), 0.010), Stuff::Timber);
    }
    y.m.tint = 0.0;
    let stud = y.m.shape(lathe(&[v2(0.0, 0.0), v2(0.045, 0.0), v2(0.036, 0.022), v2(0.0, 0.035)], DVec3::ZERO, 8), Stuff::WroughtIron);
    let turn = DMat3::from_rotation_z(e * FRAC_PI_2);
    for h in [0.65, 1.75, 2.85, 3.95] {
        let (a, b) = span(on(-0.035, -0.015));
        y.m.once(block(v3(a, h - 0.055, z0 + 0.02), v3(b, h + 0.055, z0 + long - 0.05), 0.004), Stuff::WroughtIron);
        for k in 0..n {
            y.m.place(stud, v3(x - e * 0.034, h, z0 + long * (f64::from(k) + 0.5) / f64::from(n)), turn, DVec3::ONE);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_parts_meet_the_ground_and_the_walk() {
        for bit in [Bit::Bay, Bit::Tower, Bit::Gate] {
            for (sides, roof) in [(12, false), (4, true)] {
                let s = RampartSpec { sides, roof, ..RampartSpec::new(bit) };
                let r = rampart(&s);
                let (lo, hi) = r.model.bounds().unwrap();
                assert!((lo.y + s.drop + s.sunk).abs() < 0.1, "{bit:?} {lo}");
                assert!(hi.y > s.high + 1.9 && hi.y < s.high + 9.0, "{bit:?} {hi}");
                assert_eq!(!r.roofs.is_empty(), bit == Bit::Tower && roof);
            }
        }
    }

    #[test]
    fn nobody_walks_into_the_gate() {
        let g = rampart(&RampartSpec::new(Bit::Gate));
        // a coach fits through
        for p in &g.model.pieces {
            let s = &g.model.shapes[p.shape as usize];
            for v in &s.lods[0].mesh.vertices {
                let q: [f32; 3] = std::array::from_fn(|r| p.m[r][3] + (0..3).map(|c| p.m[r][c] * v.pos[c]).sum::<f32>());
                assert!(!(q[0].abs() < 2.6 && (0.0..4.0).contains(&q[1])), "{:?} {q:?}", s.stuff);
            }
        }
    }
}
