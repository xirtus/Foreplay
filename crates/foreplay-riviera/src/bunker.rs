// SPDX-License-Identifier: MPL-2.0
//! A great steel door in a cliff: a front of banded stone between stepped buttresses, a round
//! arch, and in it two leaves held by bolts that run out from one lock like rays.
//!
//! The front lies at z = 0, the forecourt before it at height 0.12, the rock behind it.

use crate::church::{GREEN, PALE, SEEN, Site, Structure, Wall, ashlar, round_arch, side, top_cornice};
use crate::house::block;
use crate::kinds::{LAMP, RED, TEAL};
use crate::rampart::vault;
use crate::sculpt::{v2, v3};
use bevy_math::{DMat3, DVec2, DVec3};
use foreplay_polyamour::building_model::Stuff;
use foreplay_polyamour::building_pieces::PieceMesh;
use foreplay_polyamour::building_trim::{join, lathe, plate, sweep, tube};
use foreplay_polyamour::roman_arch::outward;
use std::f64::consts::{FRAC_PI_2, PI, TAU};

#[derive(Clone, Debug, PartialEq)]
pub struct BunkerSpec {
    /// Half the width of the door.
    pub half: f64,
    /// Height of the wall.
    pub high: f64,
    /// How far the walls run back into the rock.
    pub deep: f64,
    /// Depth of the forecourt, 0 for none.
    pub court: f64,
    /// How far the forecourt's edge goes on under the ground.
    pub sunk: f64,
    pub seed: u64,
}

impl Default for BunkerSpec {
    fn default() -> Self {
        Self { half: 4.8, high: 12.0, deep: 12.0, court: 12.4, sunk: 1.5, seed: 1 }
    }
}

const RECESS: f64 = 2.4;
/// Buttresses, out from the wall, by storey from below.
const STEPS: [(f64, f64); 3] = [(0.38, 2.8), (0.71, 1.9), (0.93, 1.0)];
const BUTT: f64 = 2.1;

/// Builds the front and its door.
#[must_use]
pub fn bunker(s: &BunkerSpec) -> Structure {
    let mut y = Site::new(s.seed ^ 0xB0_4C, true);
    let a = s.half;
    let w = a + 2.6;
    let spring = (s.high - a - 2.3).max(1.0);
    front(&mut y, s, w, spring);
    for e in [-1.0, 1.0] {
        buttress(&mut y, s, e, w);
        // the lower sides of the recess
        let c = side(v3(e * a, 0.0, -RECESS * 0.5), -e * FRAC_PI_2, RECESS * 0.5);
        y.wall(&c, &Wall { u: [0.0, RECESS], y: [-0.4, spring], ..Wall::default() });
    }
    vault(&mut y, a, spring, [-RECESS, -0.02]);
    door(&mut y, a, spring);
    if s.court > 1.0 {
        court(&mut y, s, w);
    }
    Structure { model: y.m, roofs: Vec::new(), eave: s.high }
}

fn front(y: &mut Site, s: &BunkerSpec, w: f64, spring: f64) {
    let a = s.half;
    let c = side(DVec3::ZERO, 0.0, w);
    let gap = round_arch(w, -0.8, spring, a, 0.80);
    y.wall(&c, &Wall { u: [0.0, w * 2.0], y: [-0.6, s.high], gaps: &[gap], ..Wall::default() });
    y.arch(&c, w, [-0.6, spring], a, 0.80, [-0.55, 0.08]);
    // a moulding round the arch
    let ring = [v2(0.78, -0.1), v2(0.78, 0.10), v2(0.86, 0.19), v2(0.96, 0.20), v2(1.04, 0.12), v2(1.04, -0.1)];
    let line: Vec<DVec3> = (0..=36).map(|i| { let t = PI * f64::from(i) / 36.0; c.at(w + t.cos() * a, spring + t.sin() * a, 0.0) }).collect();
    y.m.once(outward(sweep(&ring, &line, c.out(), false)), PALE);
    // lamps in the ring of wedge stones
    for i in 0..=8 {
        let t = PI * f64::from(i) / 8.0;
        bulkhead(y, v3(t.cos() * (a + 0.42), spring + t.sin() * (a + 0.42), 0.08), DMat3::IDENTITY);
    }
    // a star of bronze over it, between two slotted vents
    let mid = v2(0.0, (spring + a + 1.04 + s.high - 0.55) * 0.5);
    let r = ((s.high - 0.55 - spring - a - 1.04) * 0.46).clamp(0.2, 0.9);
    let star: Vec<DVec2> = (0..16).map(|i| mid + DVec2::from_angle(FRAC_PI_2 + TAU * f64::from(i) / 16.0) * r * if i % 2 == 0 { 1.0 } else { 0.42 }).collect();
    y.m.once(plate(&star, -0.03, 0.09, 0.03), Stuff::Bronze);
    for e in [-1.0, 1.0] {
        vent(y, v2(e * (a * 0.80 + 0.9), s.high - 1.45), 0.95, 0.42);
    }
    // cornice, sides into the rock and the flat top
    let rect = [v3(-w, s.high, -s.deep), v3(-w, s.high, 0.0), v3(w, s.high, 0.0), v3(w, s.high, -s.deep)];
    y.path(&rect, &top_cornice(0.34, 0.42), 1.5, PALE);
    y.arches(&c, [0.0, w * 2.0], |_| s.high - 0.02, 0.16);
    for e in [-1.0, 1.0] {
        let c = side(v3(e * w, 0.0, -s.deep * 0.5), e * FRAC_PI_2, s.deep * 0.5);
        y.wall(&c, &Wall { u: [0.0, s.deep], y: [-0.6, s.high], ..Wall::default() });
    }
    slabs(y, v2(-w, -s.deep), v2(w, 0.05), s.high + 0.42, 0.3, 1.7);
}

/// Uneven slabs in rows between two corners (x, z), tops at about `h`.
fn slabs(y: &mut Site, lo: DVec2, hi: DVec2, h: f64, thick: f64, size: f64) {
    let rows = ((hi.y - lo.y) / size).round().max(1.0) as u32;
    let deep = (hi.y - lo.y) / f64::from(rows);
    for k in 0..rows {
        let z = lo.y + deep * f64::from(k);
        let n = ((hi.x - lo.x) / size / 1.25).round().max(1.0) as usize;
        // joints wander, but every slab keeps most of its length
        let step = (hi.x - lo.x) / (n as f64 + 0.5);
        let mut cuts = vec![lo.x];
        for i in 1..=n {
            let shift = if k % 2 == 0 { 0.0 } else { -0.5 };
            cuts.push(lo.x + step * (i as f64 + shift) + y.r.pm(step * 0.12));
        }
        if hi.x - cuts[n] < step * 0.3 {
            cuts.pop();
        }
        cuts.push(hi.x);
        for x in cuts.windows(2) {
            let top = h + y.r.pm(0.006);
            y.m.once(block(v3(x[0] + 0.005, h - thick, z + 0.005), v3(x[1] - 0.005, top, z + deep - 0.005), 0.018), PALE);
        }
    }
}

fn vent(y: &mut Site, at: DVec2, half: f64, up: f64) {
    y.m.once(block(v3(at.x - half, at.y - up, -0.02), v3(at.x + half, at.y + up, 0.02), 0.0), Stuff::Dark);
    let b = 0.13;
    for (lo, hi) in [(v2(-half - b, up), v2(half + b, up + b)), (v2(-half - b, -up - b), v2(half + b, -up)), (v2(-half - b, -up), v2(-half, up)), (v2(half, -up), v2(half + b, up))] {
        y.m.once(block(v3(at.x + lo.x, at.y + lo.y, -0.05), v3(at.x + hi.x, at.y + hi.y, 0.10), 0.02), PALE);
    }
    let mut slats = PieceMesh::default();
    for i in 0..5 {
        let h = at.y - up + 0.09 + (up * 2.0 - 0.18) * f64::from(i) / 4.0;
        let p = [v3(0.0, h - 0.06, 0.09), v3(0.0, h + 0.05, 0.02)];
        let mut m = PieceMesh::default();
        let v = [p[0].with_x(at.x - half), p[0].with_x(at.x + half), p[1].with_x(at.x + half), p[1].with_x(at.x - half)];
        crate::house::face_marked(&mut m, &v, SEEN);
        crate::house::face_marked(&mut m, &[v[3], v[2], v[1], v[0]].map(|q| q - DVec3::Z * 0.008), SEEN);
        join(&mut slats, &m);
    }
    y.m.once(slats, Stuff::Zinc);
}

/// A round ship's lamp with a cage; `turn` takes +z to where it looks.
fn bulkhead(y: &mut Site, at: DVec3, turn: DMat3) {
    let tip = turn * DMat3::from_rotation_x(FRAC_PI_2);
    let rim = y.m.shape(lathe(&[v2(0.0, -0.02), v2(0.17, -0.02), v2(0.17, 0.05), v2(0.13, 0.07), v2(0.13, 0.03), v2(0.0, 0.03)], DVec3::ZERO, 16), Stuff::Bronze);
    y.m.place(rim, at, tip, DVec3::ONE);
    let glass = y.m.shape(lathe(&[v2(0.0, 0.02), v2(0.12, 0.03), v2(0.10, 0.09), v2(0.05, 0.12), v2(0.0, 0.125)], DVec3::ZERO, 12), Stuff::Glass);
    y.m.tint = LAMP;
    y.m.place(glass, at, tip, DVec3::ONE);
    y.m.tint = 0.0;
    let bar: Vec<DVec3> = (0..=6).map(|i| { let t = PI * f64::from(i) / 6.0; v3(t.cos() * 0.145, 0.0, 0.05 + t.sin() * 0.10) }).collect();
    let mut m = tube(&bar, 0.008, 4);
    m.vertices.iter_mut().for_each(|v| v.edge = SEEN);
    let cage = y.m.shape(m, Stuff::Bronze);
    for r in [0.0, FRAC_PI_2] {
        y.m.place(cage, at, turn * DMat3::from_rotation_z(r + 0.4), DVec3::ONE);
    }
}

fn buttress(y: &mut Site, s: &BunkerSpec, e: f64, w: f64) {
    let mid = e * (w + BUTT * 0.5 - 0.35);
    let half = BUTT * 0.5;
    let mut low = -s.sunk.max(0.6);
    for (k, (up, out)) in STEPS.iter().enumerate() {
        let top = s.high * up;
        let c = side(v3(mid, 0.0, *out), 0.0, half);
        y.wall(&c, &Wall { u: [0.0, BUTT], y: [low, top], ends: true, ..Wall::default() });
        for f in [-1.0, 1.0] {
            let c = side(v3(mid + f * half, 0.0, out * 0.5 - 0.3), f * FRAC_PI_2, out * 0.5 + 0.3);
            y.wall(&c, &Wall { u: [0.0, out + 0.6], y: [low, top], ends: true, ..Wall::default() });
        }
        let next = STEPS.get(k + 1).map_or(-0.3, |n| n.1);
        // a sloping cap sheds the rain
        let o = 0.09;
        let (x0, x1, h) = (mid - half - o, mid + half + o, (out - next) * 0.55);
        let p = [v2(-(out + o), 0.0), v2(-(out + o), 0.12), v2(-next, 0.12 + h), v2(-next + 0.2, 0.12 + h), v2(-next + 0.2, 0.0)];
        let cut = (x0 + x1) * 0.5 + y.r.pm(0.15);
        for x in [[x0, cut - 0.004], [cut + 0.004, x1]] {
            let mut m = plate(&p, x[0], x[1], 0.018);
            for v in &mut m.vertices {
                let (q, n) = (v.pos, v.normal);
                v.pos = [q[2], q[1] + top as f32, -q[0]];
                v.normal = [n[2], n[1], -n[0]];
            }
            y.m.once(outward(m), if k == 0 { GREEN } else { PALE });
        }
        low = top;
    }
    // a lamp on the lowest storey, and a tall lit slot over it
    bulkhead(y, v3(mid, s.high * 0.27, STEPS[0].1), DMat3::IDENTITY);
}

fn rivets(y: &mut Site, line: &[DVec3]) {
    let id = y.m.shape(lathe(&[v2(0.0, 0.0), v2(0.034, 0.0), v2(0.024, 0.016), v2(0.0, 0.022)], DVec3::ZERO, 7), Stuff::Steel);
    let turn = DMat3::from_rotation_x(FRAC_PI_2);
    for w in line.windows(2) {
        let long = w[0].distance(w[1]);
        let n = (long / 0.21).round().max(1.0) as u32;
        for i in 0..n {
            y.m.place(id, w[0].lerp(w[1], (f64::from(i) + 0.5) / f64::from(n)), turn, DVec3::ONE);
        }
    }
}

/// Two leaves of riveted plates that meet in the middle of the arch.
fn door(y: &mut Site, a: f64, spring: f64) {
    let z = -RECESS + 0.5;
    let r = a + 0.05;
    let head = |x: f64| spring + (r * r - x * x).max(0.0).sqrt();
    let steel = Stuff::Steel;
    // nothing shines through the joints
    let dark: Vec<DVec2> = [v2(-r, -0.3), v2(r, -0.3)].into_iter().chain((0..=24).map(|i| v2(0.0, spring) + DVec2::from_angle(PI * f64::from(i) / 24.0) * r)).collect();
    y.m.once(plate(&dark, z - 0.6, z - 0.12, 0.0), Stuff::Dark);
    let hub = v2(0.0, spring + 0.1);
    let hub_r = (a * 0.26).min(1.35);
    for e in [-1.0, 1.0] {
        y.m.tint = TEAL;
        // plates: rows below the spring, a fan of wedges over it
        let edge = 0.03;
        let rows = ((spring - 0.1) / 1.45).round().max(1.0) as u32;
        for k in 0..rows {
            let h = [k, k + 1].map(|k| 0.14 + (spring - 0.14) * f64::from(k) / f64::from(rows));
            for x in [[edge, a * 0.5], [a * 0.5, r]] {
                let b = 0.006 + y.r.next() * 0.006;
                let mut p = vec![v2(x[0] + 0.004, h[0] + 0.004), v2(x[1] - 0.004, h[0] + 0.004), v2(x[1] - 0.004, h[1] - 0.004), v2(x[0] + 0.004, h[1] - 0.004)];
                if e < 0.0 {
                    p.iter_mut().for_each(|q| q.x = -q.x);
                    p.reverse();
                }
                y.m.once(plate(&p, z - 0.12, z + b, 0.008), steel);
                let i = 0.075;
                let q = [v2(x[0] + i, h[0] + i), v2(x[1] - i, h[0] + i), v2(x[1] - i, h[1] - i), v2(x[0] + i, h[1] - i), v2(x[0] + i, h[0] + i)].map(|q| v3(e * q.x, q.y, z + b));
                rivets(y, &q);
            }
        }
        for k in 0..4 {
            let t = [k, k + 1].map(|k| FRAC_PI_2 * f64::from(k) / 4.0);
            let at = |t: f64, r: f64| { let q = v2(t.cos() * r, spring + t.sin() * r); v2(q.x.max(edge), q.y + 0.004) };
            let mut p: Vec<DVec2> = (0..=5).map(|i| at(t[0] + 0.001 + (t[1] - t[0] - 0.002) * f64::from(i) / 5.0, r)).collect();
            p.extend([at(t[1], 0.6), at(t[0], 0.6)]);
            if e < 0.0 {
                p.iter_mut().for_each(|q| q.x = -q.x);
                p.reverse();
            }
            y.m.once(plate(&p, z - 0.12, z + 0.006 + y.r.next() * 0.006, 0.008), steel);
            for t in [t[0] + 0.03, t[1] - 0.03] {
                let on = |r: f64| v3(e * (t.cos() * r).max(edge + 0.06), spring + t.sin() * r, z + 0.010);
                rivets(y, &[on(hub_r + 0.15), on(a - 0.25)]);
            }
        }
        // a heavy rim, a stile in the middle and rails
        let mut rim: Vec<DVec3> = vec![v3(e * a, 0.10, z)];
        rim.extend((0..=16).map(|i| { let t = FRAC_PI_2 * f64::from(i) / 16.0; v3(e * (t.cos() * a).max(0.0), spring + t.sin() * a, z) }));
        let b = [v2(-0.24, -0.02), v2(0.06, -0.02), v2(0.06, 0.13), v2(0.02, 0.17), v2(-0.20, 0.17), v2(-0.24, 0.13)];
        let b: Vec<DVec2> = b.iter().map(|q| v2(q.x * e, q.y)).collect();
        y.m.once(outward(sweep(&b, &rim, DVec3::Z, false)), steel);
        let stile = |x: f64| if e > 0.0 { [x, x + 0.26] } else { [-x - 0.26, -x] };
        let x = stile(0.012);
        y.m.once(block(v3(x[0], 0.10, z - 0.02), v3(x[1], head(0.3) - 0.05, z + 0.19), 0.02), steel);
        for h in [0.42, spring * 0.52, spring - 0.12] {
            let (p, q) = (0.27 * e, (a - 0.2) * e);
            y.m.once(block(v3(p.min(q), h - 0.13, z - 0.02), v3(p.max(q), h + 0.13, z + 0.13), 0.02), steel);
            rivets(y, &[v3(p, h + 0.075, z + 0.13), v3(q, h + 0.075, z + 0.13)]);
            rivets(y, &[v3(p, h - 0.075, z + 0.13), v3(q, h - 0.075, z + 0.13)]);
        }
        // hinges
        y.m.tint = 0.0;
        for h in [0.95, spring * 0.52, spring - 0.6] {
            y.m.once(lathe(&[v2(0.0, -0.36), v2(0.11, -0.36), v2(0.15, -0.32), v2(0.15, -0.12), v2(0.13, -0.11), v2(0.13, 0.11), v2(0.15, 0.12), v2(0.15, 0.32), v2(0.11, 0.36), v2(0.0, 0.40)], v3(e * (a - 0.16), h, z + 0.24), 14), Stuff::Zinc);
        }
        // bolts run out from the lock
        for k in 0..6 {
            let t = -0.52 + (FRAC_PI_2 + 0.52 - 0.14) * f64::from(k) / 5.0;
            let d = v2(e * t.cos(), t.sin());
            let reach = if t < 0.0 { (a - 0.05) / t.cos() } else { a - 0.03 };
            let at = |r: f64, up: f64| v3(hub.x + d.x * r, hub.y + d.y * r - 0.1 * (r / a), z + up);
            y.m.once(tube(&[at(hub_r * 0.7, 0.235), at(reach * 0.6, 0.235), at(reach, 0.235)], 0.072, 12), Stuff::Zinc);
            for g in [0.45, 0.78] {
                let c = at(reach * g, 0.17);
                let turn = DMat3::from_rotation_z(d.y.atan2(d.x));
                let guide = y.m.shape(block(v3(-0.13, -0.15, -0.17), v3(0.13, 0.15, 0.16), 0.03), Stuff::Bronze);
                y.m.place(guide, c, turn, DVec3::ONE);
            }
        }
    }
    y.m.tint = 0.0;
    lock(y, hub.extend(z), hub_r);
    wicket(y, v3(a * 0.5, 0.12, z));
}

/// The round lock with its wheel.
fn lock(y: &mut Site, c: DVec3, r: f64) {
    let face = |m: PieceMesh| { let mut m = m; for v in &mut m.vertices { let (p, n) = (v.pos, v.normal); v.pos = [p[0] + c.x as f32, -p[2] + c.y as f32, p[1] + c.z as f32]; v.normal = [n[0], -n[2], n[1]]; } outward(m) };
    let drum = [v2(0.0, 0.10), v2(r, 0.10), v2(r, 0.30), v2(r * 0.93, 0.36), v2(r * 0.84, 0.36), v2(r * 0.80, 0.31), v2(r * 0.40, 0.31), v2(r * 0.36, 0.38), v2(r * 0.18, 0.40), v2(0.0, 0.40)];
    y.m.tint = RED;
    y.m.once(face(lathe(&drum, DVec3::ZERO, 40)), Stuff::Steel);
    y.m.tint = 0.0;
    let id = y.m.shape(lathe(&[v2(0.0, 0.0), v2(0.05, 0.0), v2(0.05, 0.035), v2(0.0, 0.042)], DVec3::ZERO, 6), Stuff::Zinc);
    for k in 0..16 {
        let d = DVec2::from_angle(TAU * f64::from(k) / 16.0) * r * 0.885;
        y.m.place(id, c + v3(d.x, d.y, 0.36), DMat3::from_rotation_x(FRAC_PI_2), DVec3::ONE);
    }
    let hub = [v2(0.0, 0.38), v2(0.10, 0.38), v2(0.10, 0.62), v2(0.17, 0.64), v2(0.17, 0.76), v2(0.09, 0.80), v2(0.0, 0.81)];
    y.m.once(face(lathe(&hub, DVec3::ZERO, 16)), Stuff::Bronze);
    let wheel = r * 0.66;
    let line: Vec<DVec3> = (0..36).map(|i| { let q = DVec2::from_angle(TAU * f64::from(i) / 36.0) * wheel; c + v3(q.x, q.y, 0.74) }).collect();
    let ring: Vec<DVec2> = (0..8).map(|i| DVec2::from_angle(TAU * f64::from(i) / 8.0) * 0.040).collect();
    y.m.once(outward(sweep(&ring, &line, DVec3::Z, true)), Stuff::Bronze);
    for k in 0..6 {
        let d = DVec2::from_angle(TAU * f64::from(k) / 6.0 + 0.2);
        let at = |r: f64, z: f64| c + v3(d.x * r, d.y * r, z);
        let mut m = tube(&[at(0.1, 0.70), at(wheel * 0.55, 0.69), at(wheel, 0.74), at(wheel + 0.16, 0.74)], 0.026, 7);
        m.vertices.iter_mut().for_each(|v| v.edge = SEEN);
        y.m.once(m, Stuff::Bronze);
    }
}

/// The small door in the big one, for people.
fn wicket(y: &mut Site, at: DVec3) {
    let (w, h) = (0.52, 2.12);
    let line = [v3(-w, 0.0, 0.0), v3(-w, h - 0.25, 0.0), v3(-w + 0.25, h, 0.0), v3(w - 0.25, h, 0.0), v3(w, h - 0.25, 0.0), v3(w, 0.0, 0.0)].map(|p| p + at);
    let p = [v2(-0.09, -0.02), v2(0.09, -0.02), v2(0.09, 0.15), v2(-0.09, 0.15)];
    y.m.tint = RED;
    y.m.once(outward(sweep(&p, &line, DVec3::Z, false)), Stuff::Steel);
    let leaf: Vec<DVec2> = line.iter().map(|p| p.truncate()).rev().collect();
    let mut leaf = plate(&leaf, at.z - 0.02, at.z + 0.10, 0.01);
    leaf.vertices.iter_mut().for_each(|v| v.edge = SEEN);
    y.m.once(leaf, Stuff::Steel);
    y.m.tint = 0.0;
    let eye = at + v3(0.0, 1.55, 0.10);
    y.m.tint = LAMP;
    y.m.once(ashlar(&(0..20).map(|i| eye.truncate() + DVec2::from_angle(TAU * f64::from(i) / 20.0) * 0.17).collect::<Vec<_>>(), [eye.z - 0.05, eye.z + 0.01], 0.002, false, |_| true), Stuff::Glass);
    y.m.tint = 0.0;
    let ring: Vec<DVec3> = (0..24).map(|i| { let q = DVec2::from_angle(TAU * f64::from(i) / 24.0) * 0.19; eye + v3(q.x, q.y, 0.0) }).collect();
    y.m.once(outward(sweep(&[v2(-0.03, -0.02), v2(0.05, -0.02), v2(0.04, 0.04), v2(-0.02, 0.05)], &ring, DVec3::Z, true)), Stuff::Bronze);
    y.m.once(tube(&[at + v3(-0.36, 0.95, 0.10), at + v3(-0.36, 0.95, 0.18), at + v3(-0.36, 1.25, 0.18), at + v3(-0.36, 1.25, 0.10)], 0.018, 7), Stuff::Bronze);
}

/// Slabs before the door, with the rails of the trolleys.
fn court(y: &mut Site, s: &BunkerSpec, w: f64) {
    let (x, top) = (w + BUTT + 1.4, 0.12);
    let gauge = 0.72;
    let z0 = -RECESS + 0.3;
    // between and beside the rails
    for (a, b) in [(-x + 0.4, -gauge - 0.10), (gauge + 0.10, x - 0.4)] {
        slabs(y, v2(a, 0.0), v2(b, s.court - 0.4), top, 0.25, 1.35);
        let (a, b) = (a.max(-s.half), b.min(s.half));
        slabs(y, v2(a, z0), v2(b, 0.0), top, 0.25, 1.2);
    }
    slabs(y, v2(-gauge + 0.06, z0), v2(gauge - 0.06, s.court - 0.4), top, 0.25, 0.75);
    y.m.once(block(v3(-gauge - 0.12, top - 0.24, z0), v3(gauge + 0.12, top - 0.07, s.court - 0.4), 0.0), Stuff::Dark);
    for e in [-1.0, 1.0] {
        let p = [v2(-0.028, -0.08), v2(0.028, -0.08), v2(0.034, -0.012), v2(0.022, 0.0), v2(-0.022, 0.0), v2(-0.034, -0.012)];
        let line = [v3(e * (gauge + 0.02), top + 0.012, z0), v3(e * (gauge + 0.02), top + 0.012, s.court + 0.02)];
        y.m.once(outward(sweep(&p, &line, DVec3::Y, false)), Stuff::Zinc);
    }
    // the kerb goes down as far as the ground may fall
    let rect = [v3(-x, 0.0, 0.6), v3(-x, 0.0, s.court), v3(x, 0.0, s.court), v3(x, 0.0, 0.6)];
    for w in rect.windows(2) {
        let d = w[1] - w[0];
        let n = (d.length() / 1.35).round() as u32;
        let yaw = (-d.z).atan2(d.x);
        let c = side((w[0] + w[1]) * 0.5, yaw, d.length() * 0.5);
        for k in 0..n {
            let u = [k, k + 1].map(|k| d.length() * f64::from(k) / f64::from(n));
            y.m.once(c.bend(block(v3(u[0] + 0.004, -s.sunk, -0.42), v3(u[1] - 0.004, top + 0.05 + y.r.pm(0.004), 0.0), 0.03)), if k % 6 == 5 { GREEN } else { PALE });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn it_keeps_to_its_place() {
        for (half, court) in [(4.8, 12.4), (2.0, 0.0)] {
            let s = BunkerSpec { half, court, ..BunkerSpec::default() };
            let (lo, hi) = bunker(&s).model.bounds().unwrap();
            assert!(hi.y < s.high + 0.6 && lo.y > -s.sunk - 0.1, "{lo} {hi}");
            assert!(hi.x < half + 6.3 && lo.z > -s.deep - 0.5 && hi.z < court.max(3.1) + 0.1, "{lo} {hi}");
        }
    }
}
