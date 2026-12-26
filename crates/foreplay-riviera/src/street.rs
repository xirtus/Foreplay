// SPDX-License-Identifier: MPL-2.0
//! Small things of streets and quays: lamps, benches, café sets, parasols, barrels, crates,
//! bollards and lifebuoys. Each stands on height 0 with its front along +z.

use crate::church::PALE;
use crate::house::{self, block, face_marked};
use crate::kinds::LAMP;
use crate::sculpt::{v2, v3};
use bevy_math::{DMat3, DVec2, DVec3};
use foreplay_polyamour::building_model::{BuildingModel, Stuff};
use foreplay_polyamour::building_pieces::PieceMesh;
use foreplay_polyamour::building_trim::{join, lathe, plate, sweep, tube};
use foreplay_polyamour::handmade_kit::Rng;
use foreplay_polyamour::roman_arch::outward;
use std::f64::consts::{FRAC_PI_2, PI, TAU};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Thing {
    /// A lamp on a post, and one on a wall whose wall is z = 0 and whose arm is height 0.
    Lamp,
    WallLamp,
    /// Slats on scrolled iron, and a slab of stone.
    Bench,
    StoneBench,
    /// A table with its chairs, with or without a parasol.
    Cafe,
    ShadedCafe,
    /// A parasol for the beach.
    Parasol,
    Barrel,
    Crate,
    Bollard,
    /// Hangs on a wall at z = 0, its middle at height 0.
    Lifebuoy,
    /// Of a station: a frame that carries its canopy, a lantern that hangs from height 0, two
    /// benches back to back (see [`crate::station`]).
    CanopyFrame,
    HangingLamp,
    Settle,
}

impl Thing {
    pub const ALL: [Self; 14] = [Self::Lamp, Self::WallLamp, Self::Bench, Self::StoneBench, Self::Cafe, Self::ShadedCafe, Self::Parasol, Self::Barrel, Self::Crate, Self::Bollard, Self::Lifebuoy, Self::CanopyFrame, Self::HangingLamp, Self::Settle];
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StreetSpec {
    pub thing: Thing,
    /// Height of a lamp's light over the street, or of a barrel.
    pub high: f64,
    /// Chairs round a table.
    pub chairs: u32,
    pub seed: u64,
}

impl StreetSpec {
    #[must_use]
    pub const fn new(thing: Thing) -> Self {
        let high = match thing {
            Thing::Lamp => 3.6,
            Thing::Barrel => 0.85,
            _ => 1.0,
        };
        Self { thing, high, chairs: 4, seed: 1 }
    }
}

pub(crate) const IRON: Stuff = Stuff::CastIron;

/// Builds one thing.
#[must_use]
pub fn street(s: &StreetSpec) -> BuildingModel {
    let mut m = BuildingModel::default();
    let r = &mut dice(s);
    match s.thing {
        Thing::Lamp => lamp(&mut m, s.high),
        Thing::WallLamp => wall_lamp(&mut m),
        Thing::Bench => bench(&mut m, r),
        Thing::StoneBench => stone_bench(&mut m, r),
        Thing::Cafe | Thing::ShadedCafe => cafe(&mut m, r, s.chairs, s.thing == Thing::ShadedCafe),
        Thing::Parasol => parasol(&mut m, r, &Shade { wide: 1.2, eave: 1.98, peak: 2.42, ribs: 8, striped: true, foot: false }),
        Thing::Barrel => barrel(&mut m, r, s.high),
        Thing::Crate => crate_box(&mut m, r),
        Thing::Bollard => bollard(&mut m),
        Thing::Lifebuoy => lifebuoy(&mut m),
        Thing::CanopyFrame => crate::station::column(&mut m),
        Thing::HangingLamp => crate::station::hanging_lamp(&mut m),
        Thing::Settle => crate::station::settle(&mut m, r),
    }
    m
}

pub(crate) fn ring(r: f64, h: f64, n: usize, off: f64) -> Vec<DVec3> {
    (0..n).map(|k| { let a = TAU * (k as f64 + off) / n as f64; v3(a.sin() * r, h, a.cos() * r) }).collect()
}

/// A round post whose radius swells and shrinks round it `n` times by `deep`.
pub(crate) fn fluted(p: &[DVec2], n: usize, deep: f64, sides: usize) -> PieceMesh {
    let at = |q: DVec2, i: usize| {
        let a = TAU * i as f64 / sides as f64;
        let r = q.x * (1.0 - deep * (0.5 + 0.5 * (a * n as f64).cos()));
        v3(a.sin() * r, q.y, a.cos() * r)
    };
    let mut m = PieceMesh::default();
    for w in p.windows(2) {
        for i in 0..sides {
            face_marked(&mut m, &[at(w[0], i), at(w[0], i + 1), at(w[1], i + 1), at(w[1], i)], 0.3);
        }
    }
    m
}

/// A flat spiral bar in the plane of `x` and `y`: from `from` outwards to `to` by `turns`.
pub(crate) fn scroll(mid: DVec3, x: DVec3, y: DVec3, r: [f64; 2], a: [f64; 2], thick: f64) -> PieceMesh {
    let n = ((a[1] - a[0]).abs() / 0.38).ceil() as usize;
    let line: Vec<DVec3> = (0..=n).map(|i| { let t = i as f64 / n as f64; let (w, q) = (a[0] + (a[1] - a[0]) * t, r[0] + (r[1] - r[0]) * t); mid + (x * w.cos() + y * w.sin()) * q }).collect();
    tube(&line, thick, 6)
}

/// The four-sided lantern of the island, its foot at `at`.
pub(crate) fn lantern(m: &mut BuildingModel, at: DVec3, size: f64) {
    let (foot, head, high) = (0.115 * size, 0.19 * size, 0.42 * size);
    let corner = |k: usize, r: f64, h: f64| { let a = PI * 0.25 + FRAC_PI_2 * k as f64; at + v3(a.sin() * r * 1.414, h, a.cos() * r * 1.414) };
    let mut glass = PieceMesh::default();
    let mut frame = PieceMesh::default();
    for k in 0..4 {
        let q = [corner(k, foot, 0.03), corner(k + 1, foot, 0.03), corner(k + 1, head, high), corner(k, head, high)];
        face_marked(&mut glass, &q, 0.3);
        join(&mut frame, &tube(&[q[0], q[3]], 0.012 * size, 6));
        join(&mut frame, &tube(&[q[0], q[1]], 0.013 * size, 6));
        join(&mut frame, &tube(&[q[3], q[2]], 0.015 * size, 6));
        // a thin bar across each pane, and an arch of iron at its head
        let mid = |t: f64| (q[0].lerp(q[3], t), q[1].lerp(q[2], t));
        let (a, b) = mid(0.72);
        join(&mut frame, &tube(&(0..=8).map(|i| { let t = f64::from(i) / 8.0; a.lerp(b, t) + (q[3] - q[0]) * 0.20 * (PI * t).sin() }).collect::<Vec<_>>(), 0.007 * size, 5));
    }
    m.tint = LAMP;
    m.once(glass, Stuff::Glass);
    m.tint = 0.0;
    m.once(frame, IRON);
    m.once(lathe(&[v2(0.0, -0.05), v2(0.05, -0.05), v2(0.06, -0.02), v2(0.13, 0.0), v2(0.15, 0.02), v2(0.15, 0.04), v2(0.0, 0.04)].map(|q| q * size), at, 12), IRON);
    // a hollow roof of four sides, a chimney with slits, a tip
    let rows: Vec<DVec2> = (0..=5).map(|i| { let t = f64::from(i) / 5.0; v2((head * 1.32) * (1.0 - t).powf(1.35) + 0.055 * size * t, high + 0.24 * size * t) }).collect();
    let mut roof = PieceMesh::default();
    for w in rows.windows(2) {
        for k in 0..4 {
            face_marked(&mut roof, &[corner(k, w[0].x, w[0].y), corner(k + 1, w[0].x, w[0].y), corner(k + 1, w[1].x, w[1].y), corner(k, w[1].x, w[1].y)], 0.3);
        }
    }
    let under: Vec<DVec3> = (0..4).rev().map(|k| corner(k, head * 1.32, high)).collect();
    face_marked(&mut roof, &under, 0.3);
    m.once(roof, IRON);
    for k in 0..4 {
        m.once(lathe(&[v2(0.0, -0.01), v2(0.018, 0.0), v2(0.022, 0.02), v2(0.012, 0.045), v2(0.0, 0.065)].map(|q| q * size), corner(k, head * 1.28, high), 8), IRON);
    }
    m.once(lathe(&[v2(0.075, 0.23), v2(0.075, 0.26), v2(0.05, 0.27), v2(0.05, 0.33), v2(0.085, 0.34), v2(0.085, 0.355), v2(0.03, 0.40), v2(0.02, 0.43), v2(0.035, 0.455), v2(0.03, 0.485), v2(0.0, 0.52)].map(|q| q * size + v2(0.0, high)), at, 12), IRON);
}

fn lamp(m: &mut BuildingModel, high: f64) {
    // an eight-sided foot, a leafy bulb, a fluted shaft with rings
    m.once(lathe(&[v2(0.0, -0.12), v2(0.21, -0.12), v2(0.21, 0.07), v2(0.19, 0.10), v2(0.165, 0.12), v2(0.15, 0.36), v2(0.165, 0.38), v2(0.165, 0.41), v2(0.12, 0.44)], DVec3::ZERO, 8), IRON);
    m.once(fluted(&[v2(0.10, 0.43), v2(0.135, 0.49), v2(0.14, 0.56), v2(0.115, 0.66), v2(0.075, 0.76), v2(0.066, 0.80)], 8, 0.22, 32), IRON);
    m.once(lathe(&[v2(0.05, 0.79), v2(0.085, 0.80), v2(0.095, 0.82), v2(0.085, 0.845), v2(0.05, 0.86)], DVec3::ZERO, 14), IRON);
    let shaft: Vec<DVec2> = (0..=6).map(|i| v2(0.066, 0.85).lerp(v2(0.050, high - 0.72), [0.0, 0.05, 0.25, 0.5, 0.75, 0.95, 1.0][i])).collect();
    m.once(fluted(&shaft, 10, 0.16, 40), IRON);
    m.once(lathe(&[v2(0.03, high - 0.73), v2(0.068, high - 0.72), v2(0.078, high - 0.69), v2(0.068, high - 0.66), v2(0.045, high - 0.65), v2(0.040, high - 0.40), v2(0.058, high - 0.38), v2(0.062, high - 0.35), v2(0.040, high - 0.31), v2(0.032, high - 0.10), v2(0.05, high - 0.05), v2(0.0, high - 0.03)], DVec3::ZERO, 14), IRON);
    // the bar for the lamplighter's ladder
    let bar = high - 0.52;
    for e in [-1.0, 1.0] {
        m.once(tube(&[v3(0.0, bar, 0.0), v3(e * 0.27, bar, 0.0)], 0.013, 6), IRON);
        m.once(lathe(&[v2(0.0, -0.028), v2(0.026, 0.0), v2(0.0, 0.028)], v3(e * 0.285, bar, 0.0), 8), IRON);
    }
    // four scrolls hold the lantern up
    for k in 0..4 {
        let x = DMat3::from_rotation_y(FRAC_PI_2 * f64::from(k)) * DVec3::X;
        m.once(scroll(v3(0.0, high - 0.13, 0.0) + x * 0.105, x, DVec3::Y, [0.018, 0.075], [PI * 2.6, PI * 0.55], 0.009), IRON);
        m.once(tube(&[v3(0.0, high - 0.33, 0.0) + x * 0.035, v3(0.0, high - 0.26, 0.0) + x * 0.09, v3(0.0, high - 0.18, 0.0) + x * 0.165, v3(0.0, high - 0.08, 0.0) + x * 0.155, v3(0.0, high, 0.0) + x * 0.11], 0.010, 6), IRON);
    }
    lantern(m, v3(0.0, high, 0.0), 1.0);
}

pub(crate) fn wall_lamp(m: &mut BuildingModel) {
    let shield: Vec<DVec2> = [[-0.075, 0.13], [-0.09, 0.0], [-0.06, -0.20], [0.0, -0.27], [0.06, -0.20], [0.09, 0.0], [0.075, 0.13], [0.0, 0.18]].map(|q| v2(q[0], q[1])).into();
    m.once(outward(plate(&shield, 0.0, 0.022, 0.005)), IRON);
    for (x, y) in [(0.0, 0.10), (0.0, -0.18)] {
        m.once(lathe(&[v2(0.0, -0.012), v2(0.012, 0.0), v2(0.0, 0.012)], v3(x, y, 0.024), 6), IRON);
    }
    let arm: Vec<DVec3> = (0..=10).map(|i| { let t = f64::from(i) / 10.0; v3(0.0, 0.02 + 0.10 * (PI * t).sin(), 0.42 * t + 0.01) }).collect();
    m.once(tube(&arm, 0.014, 7), IRON);
    m.once(scroll(v3(0.0, -0.045, 0.135), DVec3::Z, DVec3::Y, [0.02, 0.105], [PI * 2.9, PI * 0.72], 0.009), IRON);
    m.once(tube(&[v3(0.0, -0.19, 0.02), v3(0.0, -0.15, 0.13), v3(0.0, -0.05, 0.25), v3(0.0, 0.09, 0.30)], 0.010, 6), IRON);
    m.once(tube(&ring(0.022, 0.0, 9, 0.0).iter().chain([&v3(0.0, 0.0, 0.022)]).map(|p| v3(0.0, p.x - 0.01, 0.43 + p.z)).collect::<Vec<_>>(), 0.006, 5), IRON);
    // it hangs by its tip
    lantern(m, v3(0.0, -0.80, 0.43), 0.80);
}

/// A plank with worn edges from `a` to `b`, `wide` across `side` and `thick` along `up`.
pub(crate) fn slat(a: DVec3, b: DVec3, side: DVec3, wide: f64, thick: f64) -> PieceMesh {
    let (w, t) = (wide * 0.5, thick * 0.5);
    let e = t * 0.55;
    let p = [v2(-w + e, -t), v2(w - e, -t), v2(w, -t + e), v2(w, t - e), v2(w - e, t), v2(-w + e, t), v2(-w, t - e), v2(-w, -t + e)];
    let up = (b - a).cross(side).normalize();
    let at = |q: DVec2, c: DVec3| c + side.normalize() * q.x + up * q.y;
    let mut m = PieceMesh::default();
    for i in 0..8 {
        let j = (i + 1) % 8;
        face_marked(&mut m, &[at(p[i], a), at(p[i], b), at(p[j], b), at(p[j], a)], 0.3);
    }
    face_marked(&mut m, &p.map(|q| at(q, a)), 0.3);
    face_marked(&mut m, &p.map(|q| at(q, b)).into_iter().rev().collect::<Vec<_>>(), 0.3);
    outward(m)
}

fn bench(m: &mut BuildingModel, r: &mut Rng) {
    // the line a sitter follows, from the front edge back and up
    let line = [v2(0.27, 0.415), v2(0.20, 0.445), v2(0.09, 0.44), v2(-0.03, 0.425), v2(-0.14, 0.425), v2(-0.215, 0.50), v2(-0.245, 0.60), v2(-0.275, 0.70), v2(-0.31, 0.80), v2(-0.36, 0.875)];
    let half = 0.92;
    for (i, q) in line.iter().enumerate() {
        let before = line[i.max(1) - 1];
        let after = line[(i + 1).min(line.len() - 1)];
        let d = (after - before).normalize();
        let long = half + r.pm(0.006);
        let c = v3(0.0, q.y, q.x);
        m.tint = r.next() as f32;
        m.once(slat(c - DVec3::X * long, c + DVec3::X * long, v3(0.0, d.y, d.x), 0.088, 0.028), Stuff::Timber);
    }
    m.tint = 0.0;
    for x in [-0.74, 0.74] {
        let p = |z: f64, y: f64| v3(x, y, z);
        let back: Vec<DVec3> = line.iter().rev().map(|q| p(q.x - 0.012, q.y - 0.026)).collect();
        m.once(tube(&back, 0.017, 7), IRON);
        // legs curl at foot and arm
        m.once(tube(&[p(0.255, 0.39), p(0.215, 0.27), p(0.215, 0.13), p(0.26, 0.04), p(0.31, 0.015), p(0.345, 0.035), p(0.335, 0.065)], 0.019, 7), IRON);
        m.once(tube(&[p(-0.18, 0.41), p(-0.17, 0.27), p(-0.22, 0.12), p(-0.30, 0.04), p(-0.36, 0.015), p(-0.395, 0.035), p(-0.385, 0.065)], 0.019, 7), IRON);
        m.once(tube(&[p(-0.18, 0.24), p(-0.07, 0.30), p(0.08, 0.30), p(0.215, 0.22)], 0.012, 6), IRON);
        m.once(scroll(v3(x, 0.355, 0.02), DVec3::Z, DVec3::Y, [0.012, 0.052], [0.0, PI * 2.4], 0.008), IRON);
        m.once(tube(&[p(0.21, 0.43), p(0.235, 0.53), p(0.255, 0.62), p(0.19, 0.665), p(0.02, 0.66), p(-0.16, 0.645), p(-0.265, 0.66)], 0.017, 7), IRON);
        m.once(scroll(v3(x, 0.605, 0.225), DVec3::Z, DVec3::Y, [0.012, 0.055], [PI * 2.6, PI * 0.5], 0.009), IRON);
    }
}

pub(crate) fn stone_bench(m: &mut BuildingModel, r: &mut Rng) {
    // a seat with a rolled edge, 2 m long, on two carved feet
    let seat = v3(1.0, 0.0, 0.25);
    let edge = [v2(-0.12, 0.385), v2(-0.02, 0.385), v2(-0.015, 0.40), v2(-0.03, 0.415), v2(0.0, 0.43), v2(0.012, 0.455), v2(0.005, 0.485), v2(-0.02, 0.50), v2(-0.12, 0.502)];
    let path = [v3(-seat.x, 0.0, seat.z), v3(seat.x, 0.0, seat.z), v3(seat.x, 0.0, -seat.z), v3(-seat.x, 0.0, -seat.z)];
    let mut top = outward(sweep(&edge, &path, DVec3::Y, true));
    join(&mut top, &block(v3(-0.9, 0.39, -0.15), v3(0.9, 0.5015, 0.15), 0.0));
    m.once(top, PALE);
    for x in [-0.66, 0.66] {
        // a foot like a lyre, seen from the end
        let half = [v2(0.20, -0.05), v2(0.20, 0.06), v2(0.17, 0.085), v2(0.115, 0.11), v2(0.10, 0.17), v2(0.115, 0.23), v2(0.155, 0.27), v2(0.185, 0.31), v2(0.185, 0.355), v2(0.165, 0.39)];
        let mut p: Vec<DVec2> = half.into();
        p.extend(half.iter().rev().map(|q| v2(-q.x, q.y)));
        let mut foot = plate(&p, -0.085, 0.085, 0.012);
        for v in &mut foot.vertices {
            (v.pos, v.normal) = ([v.pos[2], v.pos[1], -v.pos[0]], [v.normal[2], v.normal[1], -v.normal[0]]);
        }
        let id = m.shape(foot, PALE);
        m.place(id, v3(x + r.pm(0.01), 0.0, 0.0), DMat3::IDENTITY, DVec3::ONE);
        for e in [-1.0, 1.0] {
            let id = m.shape(lathe(&[v2(0.05, -0.02), v2(0.05, 0.0), v2(0.035, 0.012), v2(0.0, 0.02)], DVec3::ZERO, 14), PALE);
            m.place(id, v3(x + e * 0.085, 0.25, 0.0), DMat3::from_rotation_z(-e * FRAC_PI_2), DVec3::ONE);
        }
    }
}

fn cafe(m: &mut BuildingModel, r: &mut Rng, chairs: u32, shaded: bool) {
    // marble on a cast foot
    m.once(lathe(&[v2(0.0, 0.725), v2(0.385, 0.725), v2(0.398, 0.732), v2(0.40, 0.742), v2(0.396, 0.752), v2(0.38, 0.757), v2(0.0, 0.757)], DVec3::ZERO, 32), Stuff::Marble);
    m.once(lathe(&[v2(0.365, 0.70), v2(0.375, 0.70), v2(0.375, 0.727), v2(0.365, 0.727), v2(0.365, 0.70)], DVec3::ZERO, 28), IRON);
    m.once(lathe(&[v2(0.05, 0.10), v2(0.052, 0.14), v2(0.036, 0.17), v2(0.030, 0.30), v2(0.050, 0.34), v2(0.052, 0.38), v2(0.030, 0.42), v2(0.026, 0.62), v2(0.045, 0.66), v2(0.060, 0.70), v2(0.0, 0.70)], DVec3::ZERO, 14), IRON);
    for k in 0..3 {
        let t = DMat3::from_rotation_y(TAU * (f64::from(k) + 0.25) / 3.0);
        let line = [[0.03, 0.17], [0.09, 0.19], [0.16, 0.15], [0.21, 0.08], [0.26, 0.03], [0.31, 0.015], [0.335, 0.035], [0.32, 0.055]].map(|q| t * v3(q[0], q[1], 0.0));
        m.once(tube(&line, 0.017, 7), IRON);
        let up = [[0.03, 0.62], [0.10, 0.63], [0.20, 0.665], [0.34, 0.71]].map(|q| t * v3(q[0], q[1], 0.0));
        m.once(tube(&up, 0.010, 6), IRON);
    }
    let (paint, start, places) = chairs_round(r, chairs);
    let id = chair(m, paint);
    for c in places {
        for (id, tint) in &id {
            m.tint = *tint;
            m.place(*id, c.at, DMat3::from_rotation_y(c.yaw), DVec3::ONE);
        }
    }
    m.tint = 0.0;
    // what was left on the table
    for k in 0..2 {
        let a = start + 1.1 + PI * f64::from(k) + r.pm(0.3);
        let at = v3(a.sin() * 0.24, 0.757, a.cos() * 0.24);
        m.once(lathe(&[v2(0.0, 0.002), v2(0.04, 0.002), v2(0.068, 0.014), v2(0.070, 0.018), v2(0.04, 0.009), v2(0.0, 0.009)], at, 18), Stuff::Marble);
        m.once(lathe(&[v2(0.018, 0.009), v2(0.028, 0.022), v2(0.034, 0.06), v2(0.031, 0.06), v2(0.024, 0.024), v2(0.0, 0.018)], at, 14), Stuff::Marble);
        let side = v3(a.cos(), 0.0, -a.sin());
        m.once(tube(&[at + side * 0.031 + DVec3::Y * 0.052, at + side * 0.050 + DVec3::Y * 0.048, at + side * 0.050 + DVec3::Y * 0.030, at + side * 0.027 + DVec3::Y * 0.024], 0.0035, 5), Stuff::Marble);
    }
    if shaded {
        parasol(m, r, &Shade { wide: 1.62, eave: 2.12, peak: 2.72, ribs: 8, striped: false, foot: true });
    }
}

/// A chair at a table, from the table's middle; whoever sits on it looks along `yaw`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Chair {
    pub at: DVec3,
    pub yaw: f64,
}

/// Where the chairs of [`Thing::Cafe`] and [`Thing::ShadedCafe`] stand.
#[must_use]
pub fn cafe_chairs(s: &StreetSpec) -> Vec<Chair> {
    chairs_round(&mut dice(s), s.chairs).2
}

fn dice(s: &StreetSpec) -> Rng {
    Rng::new(s.seed ^ 0x57_4EE7)
}

/// Their paint, where the first one stands, and all their places.
fn chairs_round(r: &mut Rng, chairs: u32) -> (f32, f64, Vec<Chair>) {
    let paint = 0.25 + 0.28 * r.next() as f32;
    let start = r.next() * TAU;
    let places = (0..chairs).map(|k| {
        let a = start + TAU * f64::from(k) / f64::from(chairs.max(1)) + r.pm(0.16);
        let far = 0.66 + 0.13 * r.next();
        Chair { at: v3(a.sin() * far, 0.0, a.cos() * far), yaw: a + PI + r.pm(0.14) }
    });
    (paint, start, places.collect())
}

/// A bistro chair of bent iron with wooden slats, facing +z: its shapes and their tints.
pub(crate) fn chair(m: &mut BuildingModel, paint: f32) -> Vec<(u32, f32)> {
    let mut iron = PieceMesh::default();
    for e in [-1.0, 1.0] {
        let p = |z: f64, y: f64| v3(e * 0.185, y, z);
        // front leg runs up into the back, the other crosses it: it folds
        join(&mut iron, &tube(&[p(0.20, 0.008), p(0.02, 0.27), p(-0.115, 0.46), p(-0.185, 0.66), p(-0.215, 0.86)], 0.0095, 6));
        join(&mut iron, &tube(&[v3(e * 0.165, 0.008, -0.20), v3(e * 0.165, 0.20, -0.03), v3(e * 0.165, 0.43, 0.175)], 0.0095, 6));
        join(&mut iron, &tube(&[p(-0.17, 0.432), p(0.20, 0.440)], 0.009, 6));
    }
    for (y, z, x) in [(0.12, 0.123, 0.185), (0.11, -0.112, 0.165)] {
        join(&mut iron, &tube(&[v3(-x, y, z), v3(x, y, z)], 0.007, 5));
    }
    let head: Vec<DVec3> = (0..=10).map(|i| { let a = PI * f64::from(i) / 10.0; v3(-a.cos() * 0.185, 0.86 + 0.055 * a.sin(), -0.215 - 0.012 * a.sin()) }).collect();
    join(&mut iron, &tube(&head, 0.0095, 6));
    let mut wood = PieceMesh::default();
    for k in 0..6 {
        let z = 0.185 - 0.066 * f64::from(k);
        join(&mut wood, &slat(v3(-0.205, 0.452, z), v3(0.205, 0.452, z), DVec3::Z, 0.050, 0.017));
    }
    for (y, z) in [(0.665, -0.179), (0.74, -0.192), (0.815, -0.202)] {
        // slats of the back are bent to the sitter
        let line: Vec<DVec3> = (0..=6).map(|i| { let t = f64::from(i) / 3.0 - 1.0; v3(t * 0.19, y, z - 0.018 * (1.0 - t * t)) }).collect();
        join(&mut wood, &outward(sweep(&[v2(-0.006, -0.026), v2(0.006, -0.026), v2(0.008, 0.0), v2(0.006, 0.026), v2(-0.006, 0.026)], &line, DVec3::Y, false)));
    }
    vec![(m.shape(iron, Stuff::WroughtIron), 0.0), (m.shape(wood, Stuff::PaintedWood), paint)]
}

struct Shade {
    wide: f64,
    eave: f64,
    peak: f64,
    ribs: usize,
    striped: bool,
    /// Stands in a stone foot; else in the sand.
    foot: bool,
}

/// Canvas over ribs: it hangs in a little between them, and its hem is cut in scallops.
fn parasol(m: &mut BuildingModel, r: &mut Rng, s: &Shade) {
    let pole = if s.striped { 0.017 } else { 0.022 };
    m.once(lathe(&[v2(pole, if s.foot { 0.12 } else { -0.4 }), v2(pole, s.peak + 0.02), v2(pole + 0.018, s.peak + 0.03), v2(pole + 0.022, s.peak + 0.06), v2(0.012, s.peak + 0.10), v2(0.018, s.peak + 0.125), v2(0.0, s.peak + 0.15)], DVec3::ZERO, 12), Stuff::Timber);
    if s.foot {
        m.once(lathe(&[v2(0.0, 0.0), v2(0.27, 0.0), v2(0.275, 0.05), v2(0.25, 0.085), v2(0.08, 0.10), v2(0.055, 0.12), v2(0.05, 0.34), v2(0.035, 0.36), v2(0.0, 0.36)], DVec3::ZERO, 20), PALE);
    }
    let cloth = r.next() as f32;
    let n = s.ribs;
    let (across, down) = (6usize, 5usize);
    let lean = [r.pm(0.02), r.pm(0.02)];
    let at = |rib: f64, t: f64, over: f64| {
        let a = TAU * rib / n as f64;
        let f = rib.fract();
        let sag = (PI * f).sin();
        // chords between the ribs, not a circle
        let chord = (PI / n as f64).cos() / ((f - 0.5) * TAU / n as f64).cos();
        let q = s.wide * t * chord * (1.0 - 0.03 * sag * t);
        let y = s.peak - (s.peak - s.eave) * (0.80 * t + 0.20 * t * t) - 0.055 * sag * t * (1.4 - t) + over;
        v3(a.sin() * q, y + (a.sin() * lean[0] + a.cos() * lean[1]) * q, a.cos() * q)
    };
    for k in 0..n {
        let mut top = PieceMesh::default();
        let mut under = PieceMesh::default();
        for i in 0..across {
            for j in 0..down {
                let q = |i: usize, j: usize, o: f64| at(k as f64 + (i as f64 / across as f64).min(0.9999), j as f64 / down as f64, o);
                let f = [q(i, j + 1, 0.0), q(i + 1, j + 1, 0.0), q(i + 1, j, 0.0), q(i, j, 0.0)];
                let f = if j == 0 { f[..3].to_vec() } else { f.to_vec() };
                face_marked(&mut top, &f, 0.3);
                face_marked(&mut under, &f.iter().rev().map(|p| *p - DVec3::Y * 0.004).collect::<Vec<_>>(), 0.3);
            }
            // the hem
            let e = [i, i + 1].map(|i| { let t = (i as f64 / across as f64).min(0.9999); let p = at(k as f64 + t, 1.0, 0.0); (p, p - DVec3::Y * (0.10 + 0.055 * (PI * 2.0 * t).sin().abs())) });
            face_marked(&mut top, &[e[0].1, e[1].1, e[1].0, e[0].0], 0.3);
            let inn = |p: DVec3| p * v3(0.997, 1.0, 0.997);
            face_marked(&mut under, &[inn(e[0].0), inn(e[1].0), inn(e[1].1), inn(e[0].1)], 0.3);
        }
        m.tint = if s.striped && k % 2 == 1 { 0.0 } else { 0.3 + 0.7 * cloth };
        m.once(top, Stuff::Cloth);
        m.once(under, Stuff::Cloth);
        m.tint = 0.0;
        // ribs and the struts that spread them
        let rib: Vec<DVec3> = (0..=5).map(|i| at(k as f64, f64::from(i) / 5.0, -0.014)).collect();
        m.once(tube(&rib, 0.007, 5), Stuff::Timber);
        let ring = v3(0.0, s.peak - (s.peak - s.eave) * 1.12, 0.0);
        m.once(tube(&[ring + (rib[2] - rib[0]).with_y(0.0).normalize() * 0.03, rib[3]], 0.0055, 5), Stuff::Timber);
    }
    m.once(lathe(&[v2(pole, -0.035), v2(0.045, -0.03), v2(0.048, 0.02), v2(pole, 0.03)], v3(0.0, s.peak - (s.peak - s.eave) * 1.12, 0.0), 12), Stuff::Bronze);
}

fn barrel(m: &mut BuildingModel, r: &mut Rng, high: f64) {
    let wide = high * 0.355;
    let belly = |t: f64| wide * (1.0 - 0.17 * (2.0 * t - 1.0).powi(2));
    let n = 18;
    let mut a = 0.0;
    for k in 0..n {
        let left = TAU - a;
        let end = if k + 1 == n { TAU } else { a + left / f64::from(n - k) * (1.0 + r.pm(0.16)) };
        let gap = 0.0016 / wide;
        let (a0, a1) = (a + gap, end - gap);
        let mut stave = PieceMesh::default();
        let proud = r.pm(0.0018);
        let p = |a: f64, i: usize, inn: f64| { let t = i as f64 / 8.0; let q = belly(t) + proud - inn; v3(a.sin() * q, t * high, a.cos() * q) };
        let (e, mid) = (0.12 * (a1 - a0), (a0 + a1) * 0.5);
        for i in 0..8 {
            let row = [(a0, 0.0035), (a0 + e, 0.0), (mid, -0.001), (a1 - e, 0.0), (a1, 0.0035)];
            for w in row.windows(2) {
                face_marked(&mut stave, &[p(w[0].0, i, w[0].1), p(w[1].0, i, w[1].1), p(w[1].0, i + 1, w[1].1), p(w[0].0, i + 1, w[0].1)], 0.3);
            }
        }
        // the rim, and the inside down to the lid
        face_marked(&mut stave, &[p(a0, 8, 0.0035), p(a1, 8, 0.0035), p(a1, 8, 0.022), p(a0, 8, 0.022)], 0.3);
        let low = |a: f64| { let q = p(a, 8, 0.022); q - DVec3::Y * 0.045 };
        face_marked(&mut stave, &[p(a0, 8, 0.022), p(a1, 8, 0.022), low(a1), low(a0)], 0.3);
        m.tint = r.next() as f32;
        m.once(stave, Stuff::Timber);
        a = end;
    }
    // boards of the lid
    let (rl, y) = (belly(1.0) - 0.022, high - 0.032);
    let n = 5;
    for k in 0..n {
        let x = [k, k + 1].map(|k| -rl + 2.0 * rl * f64::from(k) / f64::from(n));
        let half = |x: f64| (rl * rl - x * x).max(0.0).sqrt();
        let mut p: Vec<DVec3> = (0..=4).map(|i| { let q = x[0] + 0.002 + (x[1] - x[0] - 0.004) * f64::from(i) / 4.0; v3(q, y, half(q)) }).collect();
        p.extend((0..=4).rev().map(|i| { let q = x[0] + 0.002 + (x[1] - x[0] - 0.004) * f64::from(i) / 4.0; v3(q, y, -half(q)) }));
        p.dedup_by(|a, b| a.distance(*b) < 1e-3);
        let mut f = PieceMesh::default();
        face_marked(&mut f, &p, 0.3);
        m.tint = r.next() as f32;
        m.once(f, Stuff::Timber);
    }
    m.tint = 0.0;
    for t in [0.05, 0.27, 0.73, 0.95] {
        let y = t * high;
        let q = |d: f64| belly((t + d).clamp(0.0, 1.0));
        let d = 0.022 / high;
        let band = [v2(q(-d) - 0.004, y - 0.022), v2(q(-d) + 0.003, y - 0.022), v2(q(0.0) + 0.0045, y), v2(q(d) + 0.003, y + 0.022), v2(q(d) - 0.004, y + 0.022)];
        m.once(lathe(&band, DVec3::ZERO, 28), Stuff::WroughtIron);
        let a = 1.0 + 3.0 * t;
        for e in [-0.045, 0.045] {
            let a = a + e;
            m.once(lathe(&[v2(0.0, -0.006), v2(0.006, 0.0), v2(0.0, 0.006)], v3(a.sin(), 0.0, a.cos()) * (q(0.0) + 0.005) + DVec3::Y * y, 6), Stuff::WroughtIron);
        }
    }
}

fn crate_box(m: &mut BuildingModel, r: &mut Rng) {
    let (x, y, z) = (0.33, 0.29, 0.235);
    let mut plank = |m: &mut BuildingModel, a: DVec3, b: DVec3, side: DVec3, wide: f64| {
        let j = v3(r.pm(0.002), r.pm(0.002), r.pm(0.002));
        m.tint = r.next() as f32;
        m.once(slat(a + j, b + j, side, wide, 0.011), Stuff::Timber);
    };
    for e in [-1.0, 1.0] {
        for (k, w) in [(0.045, 0.078), (0.135, 0.082), (0.228, 0.080)] {
            plank(m, v3(-x, k, e * z), v3(x, k, e * z), DVec3::Y, w);
        }
        for (k, w) in [(0.055, 0.10), (0.165, 0.10)] {
            plank(m, v3(e * (x - 0.008), k, -z + 0.007), v3(e * (x - 0.008), k, z - 0.007), DVec3::Y, w);
        }
        // the end board has a hand hole, so it is two pieces round it
        for s in [-1.0, 1.0] {
            plank(m, v3(e * (x - 0.008), 0.255, s * 0.055), v3(e * (x - 0.008), 0.255, s * (z - 0.007)), DVec3::Y, 0.068);
            // corner posts
            plank(m, v3(e * (x - 0.034), 0.004, s * (z - 0.012)), v3(e * (x - 0.034), y, s * (z - 0.012)), DVec3::X, 0.040);
        }
        plank(m, v3(e * (x - 0.008), 0.279, -0.06), v3(e * (x - 0.008), 0.279, 0.06), DVec3::Y, 0.020);
    }
    for k in 0..5 {
        let q = -z + 0.05 + 0.092 * f64::from(k);
        plank(m, v3(-x + 0.012, 0.012, q), v3(x - 0.012, 0.012, q), DVec3::Z, 0.080);
    }
    m.tint = 0.0;
    let nail = m.shape(lathe(&[v2(0.005, -0.001), v2(0.004, 0.0015), v2(0.0, 0.002)], DVec3::ZERO, 6), Stuff::WroughtIron);
    for e in [-1.0, 1.0] {
        for s in [-1.0, 1.0] {
            for k in [0.035, 0.057, 0.124, 0.148, 0.217, 0.241] {
                m.place(nail, v3(s * (x - 0.034), k, e * (z + 0.0065)), DMat3::from_rotation_x(e * FRAC_PI_2), DVec3::ONE);
            }
        }
    }
}

fn bollard(m: &mut BuildingModel) {
    m.once(lathe(&[v2(0.0, -0.05), v2(0.215, -0.05), v2(0.215, 0.022), v2(0.205, 0.032), v2(0.15, 0.040), v2(0.132, 0.065), v2(0.118, 0.12), v2(0.110, 0.24), v2(0.108, 0.36), v2(0.116, 0.44), v2(0.138, 0.50), v2(0.168, 0.54), v2(0.180, 0.58), v2(0.172, 0.625), v2(0.135, 0.665), v2(0.07, 0.69), v2(0.0, 0.695)], DVec3::ZERO, 28), IRON);
    // arms for the rope to cross on, and the bolts of its foot
    let arm = m.shape(lathe(&[v2(0.034, 0.0), v2(0.030, 0.10), v2(0.036, 0.135), v2(0.030, 0.165), v2(0.0, 0.175)], DVec3::ZERO, 12), IRON);
    for e in [-1.0, 1.0] {
        m.place(arm, v3(e * 0.09, 0.43, 0.0), DMat3::from_rotation_z(-e * FRAC_PI_2), DVec3::ONE);
    }
    let bolt = m.shape(lathe(&[v2(0.022, 0.0), v2(0.022, 0.014), v2(0.018, 0.018), v2(0.0, 0.018)], DVec3::ZERO, 6), IRON);
    for p in ring(0.178, 0.030, 6, 0.5) {
        m.place(bolt, p, DMat3::IDENTITY, DVec3::ONE);
    }
}

fn lifebuoy(m: &mut BuildingModel) {
    let (big, small) = (0.295, 0.068);
    let mid = v3(0.0, 0.0, small * 0.8 + 0.015);
    let on = |a: f64, b: f64, r: f64| mid + v3(a.sin() * (big + r * b.cos()), a.cos() * (big + r * b.cos()), r * b.sin() * 0.8);
    // four white and four red parts, with a band where they meet
    let n = 40;
    let mut skin = [PieceMesh::default(), PieceMesh::default()];
    for i in 0..n {
        let red = usize::from((i + 2) % 10 < 4);
        for j in 0..12 {
            let a = [i, i + 1].map(|i| TAU * f64::from(i) / f64::from(n));
            let b = [j, j + 1].map(|j| TAU * f64::from(j) / 12.0);
            face_marked(&mut skin[red], &[on(a[0], b[0], small), on(a[0], b[1], small), on(a[1], b[1], small), on(a[1], b[0], small)], 0.3);
        }
    }
    let [white, red] = skin;
    m.once(outward(white), Stuff::Cloth);
    m.tint = 1.0;
    m.once(outward(red), Stuff::Cloth);
    m.tint = 0.0;
    // the grab line, slack between its four ties
    let line: Vec<DVec3> = (0..=48).map(|i| { let t = f64::from(i) / 48.0; let sag = (PI * (t * 4.0).fract()).sin(); on(TAU * (t + 0.125), 0.0, small + 0.010 + 0.055 * sag) }).collect();
    m.once(tube(&line, 0.0085, 6), Stuff::Rope);
    for k in 0..4 {
        let a = TAU * (f64::from(k) + 0.5) / 4.0;
        for d in [-0.035, 0.0, 0.035] {
            let tie: Vec<DVec3> = (0..=14).map(|j| on(a + d, TAU * f64::from(j) / 14.0, small + 0.006)).collect();
            m.once(tube(&tie, 0.008, 6), Stuff::Rope);
        }
    }
    // the hook it hangs from
    m.once(tube(&[v3(0.0, big - small - 0.03, 0.0), v3(0.0, big - small - 0.035, 0.09), v3(0.0, big - small - 0.02, 0.125), v3(0.0, big - small + 0.015, 0.13)], 0.008, 6), Stuff::WroughtIron);
}

/// Linear colours of what is dyed or weathered, by the tint of its piece.
#[must_use]
pub fn cloth(tint: f32) -> [f32; 3] {
    match tint {
        t if t < 0.25 => [0.78, 0.75, 0.66],
        t if t < 0.45 => [0.70, 0.62, 0.44],
        t if t < 0.65 => [0.05, 0.16, 0.12],
        t if t < 0.82 => [0.03, 0.12, 0.28],
        _ => [0.42, 0.035, 0.025],
    }
}

/// Wood of a plank: from fresh brown (0) to grey (1); above 1 it is wet and overgrown.
#[must_use]
pub fn wood(tint: f32) -> [f32; 3] {
    if tint > 1.0 {
        return [0.040, 0.046, 0.022];
    }
    let (a, b) = ([0.23, 0.135, 0.07], [0.30, 0.255, 0.20]);
    std::array::from_fn(|k| a[k] + (b[k] - a[k]) * tint)
}

/// The usual paints of chairs and slats.
pub const PAINT: f32 = house::DOOR;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_stand_on_the_street_and_stay_small() {
        for thing in Thing::ALL {
            let m = street(&StreetSpec::new(thing));
            let (lo, hi) = m.bounds().unwrap();
            let tris: usize = m.pieces.iter().map(|p| m.shapes[p.shape as usize].lods[0].mesh.indices.len() / 3).sum();
            assert!(hi.y < 5.0 && lo.y > -1.2 && (hi - lo).x < if thing == Thing::CanopyFrame { 5.6 } else { 4.0 }, "{thing:?} {lo} {hi}");
            assert!((200..12_000).contains(&tris), "{thing:?} {tris}");
            assert!(m.shapes.iter().all(|s| s.lods[0].mesh.vertices.iter().all(|v| v.pos.iter().chain(&v.normal).all(|x| x.is_finite()))), "{thing:?}");
        }
    }
}
