// SPDX-License-Identifier: MPL-2.0
//! A weather mast. Straight steel pipes, each leaning past the next, make a waist of rings that
//! narrows storey by storey; on top a small gallery with the instruments, dishes on the way up.
//!
//! The ground is height 0 at its highest point round the plinth.

use crate::church::{GREEN, PALE, SEEN, Site, Structure, side};
use crate::house::{self, block};
use crate::kinds::{RED, SIGNAL};
use crate::sculpt::{v2, v3};
use bevy_math::{DMat3, DVec2, DVec3};
use foreplay_polyamour::building_model::Stuff;
use foreplay_polyamour::building_pieces::PieceMesh;
use foreplay_polyamour::building_trim::{join, lathe, plate, sweep, tube};
use foreplay_polyamour::roman_arch::outward;
use std::f64::consts::{FRAC_PI_2, TAU};

#[derive(Clone, Debug, PartialEq)]
pub struct SpireSpec {
    /// From the plinth to the gallery.
    pub high: f64,
    /// Radius at the foot.
    pub radius: f64,
    pub storeys: u32,
    /// How many dishes hang on it.
    pub dishes: u32,
    /// How far the plinth goes on under the ground.
    pub sunk: f64,
    pub seed: u64,
}

impl Default for SpireSpec {
    fn default() -> Self {
        Self { high: 34.0, radius: 2.4, storeys: 4, dishes: 3, sunk: 1.5, seed: 1 }
    }
}

const PLINTH: f64 = 0.55;

/// Builds the mast.
#[must_use]
pub fn spire(s: &SpireSpec) -> Structure {
    let mut y = Site::new(s.seed ^ 0x5B1E, true);
    plinth(&mut y, s);
    let n = s.storeys.max(1);
    // storeys get lower and slimmer on the way up
    let share: Vec<f64> = (0..n).map(|k| 1.25 - 0.5 * f64::from(k) / f64::from(n)).collect();
    let sum: f64 = share.iter().sum();
    // rounding may carry the top a hair past 1
    let radius = |t: f64| 0.52 + (s.radius - 0.52) * (1.0 - t).max(0.0).powf(1.35);
    let mut foot = PLINTH;
    for (k, q) in share.iter().enumerate() {
        let top = foot + s.high * q / sum;
        let t = |h: f64| (h - PLINTH) / s.high;
        storey(&mut y, [foot, top], [radius(t(foot)), radius(t(top))], 14 - 2 * (k as u32).min(3), k % 2 == 0);
        foot = top;
    }
    ladder(&mut y, foot);
    gallery(&mut y, foot, radius(1.0));
    let turns = [0.4, 2.9, 4.7, 1.7, 3.8, 5.6];
    for k in 0..s.dishes.min(6) {
        let t = 0.42 + 0.44 * f64::from(k) / f64::from(s.dishes.max(2) - 1);
        let h = PLINTH + s.high * t;
        dish(&mut y, turns[k as usize], h, radius(t), if k == 0 { 0.85 } else { 0.55 });
    }
    Structure { model: y.m, roofs: Vec::new(), eave: foot }
}

fn round(a: f64, r: f64, h: f64) -> DVec3 {
    v3(a.sin() * r, h, a.cos() * r)
}

/// Pipes start and end in rings, but are seen between them.
fn pipe(y: &mut Site, line: &[DVec3], r: f64, sides: usize, stuff: Stuff) {
    let mut m = tube(line, r, sides);
    m.vertices.iter_mut().for_each(|v| v.edge = SEEN);
    y.m.once(m, stuff);
}

fn hoop(y: &mut Site, r: f64, h: f64, wide: f64, high: f64, stuff: Stuff) {
    let line: Vec<DVec3> = (0..28).map(|i| round(TAU * f64::from(i) / 28.0, r, h)).collect();
    let p = [v2(-wide, -high), v2(wide, -high), v2(wide, high), v2(-wide, high)];
    y.m.once(outward(sweep(&p, &line, DVec3::Y, true)), stuff);
}

fn storey(y: &mut Site, h: [f64; 2], r: [f64; 2], n: u32, red: bool) {
    let paint = if red { RED } else { 0.0 };
    y.m.tint = paint;
    let twist = TAU / f64::from(n) * 2.0;
    let thick = 0.030 + 0.012 * r[0];
    let at = |k: f64, t: f64, e: f64| {
        let (a, b) = (round(TAU * k / f64::from(n), r[0], h[0]), round(TAU * k / f64::from(n) + e * twist, r[1], h[1]));
        a.lerp(b, t)
    };
    for k in 0..n {
        for e in [-1.0, 1.0] {
            // the two families pass each other
            let out = |p: DVec3| p + p.with_y(0.0).normalize_or_zero() * e * thick * 0.95;
            pipe(y, &[out(at(f64::from(k), 0.0, e)), out(at(f64::from(k), 0.5, e)), out(at(f64::from(k), 1.0, e))], thick, 7, Stuff::Steel);
        }
    }
    // hoops where the pipes cross, and clamps on the crossings
    let clamp = y.m.shape(lathe(&[v2(0.0, -0.05), v2(0.075, -0.05), v2(0.075, 0.05), v2(0.0, 0.05)], DVec3::ZERO, 8), Stuff::Steel);
    for i in 1..4 {
        let t = f64::from(i) / 4.0;
        let p = at(0.0, t, 1.0);
        let ring = p.with_y(0.0).length();
        hoop(y, ring, p.y, 0.028, 0.045, Stuff::Steel);
        for k in 0..n {
            let q = at(f64::from(k), t, 1.0);
            y.m.place(clamp, q, DMat3::from_rotation_y(q.x.atan2(q.z)) * DMat3::from_rotation_x(FRAC_PI_2), DVec3::splat(thick * 14.0));
        }
    }
    y.m.tint = 0.0;
    // a flanged ring joins the storeys
    for (ring, high) in [(r[1], h[1]), (r[0], h[0])] {
        hoop(y, ring, high, 0.10, 0.05, Stuff::Steel);
    }
    let bolt = y.m.shape(lathe(&[v2(0.0, 0.0), v2(0.022, 0.0), v2(0.022, 0.03), v2(0.0, 0.034)], DVec3::ZERO, 6), Stuff::WroughtIron);
    for k in 0..n * 2 {
        y.m.stand(bolt, round(TAU * (f64::from(k) + 0.5) / f64::from(n * 2), r[0], h[0] + 0.05), 0.0);
    }
    // a lamp for flyers on every second ring
    if red {
        for k in 0..3 {
            let a = TAU * f64::from(k) / 3.0 + 0.3;
            lamp(y, round(a, r[1] + 0.16, h[1] + 0.05));
            pipe(y, &[round(a, r[1], h[1]), round(a, r[1] + 0.18, h[1])], 0.025, 5, Stuff::Steel);
        }
    }
}

fn lamp(y: &mut Site, at: DVec3) {
    y.m.once(lathe(&[v2(0.0, 0.0), v2(0.075, 0.0), v2(0.075, 0.04), v2(0.0, 0.05)], at, 12), Stuff::WroughtIron);
    y.m.tint = SIGNAL;
    y.m.once(lathe(&[v2(0.0, 0.04), v2(0.060, 0.045), v2(0.064, 0.10), v2(0.050, 0.155), v2(0.0, 0.175)], at, 12), Stuff::Glass);
    y.m.tint = 0.0;
}

fn plinth(y: &mut Site, s: &SpireSpec) {
    // two rings of cut stone with a green one between, flags on top
    let r = s.radius + 1.05;
    for (lo, hi, out, stuff) in [(-s.sunk, 0.16, 0.10, PALE), (0.16, 0.30, 0.0, GREEN), (0.30, PLINTH - 0.02, 0.05, PALE)] {
        let n = 26;
        let turn = y.r.next();
        for k in 0..n {
            let a = TAU * (f64::from(k) + turn) / f64::from(n);
            let half = std::f64::consts::PI / f64::from(n) * (r + out);
            let c = side(round(a, r + out + y.r.pm(0.005), 0.0), a, half);
            y.m.once(c.bend(block(v3(0.003, lo, -0.5), v3(half * 2.0 - 0.003, hi - 0.003, 0.0), 0.022)), stuff);
        }
    }
    for (r0, r1, n) in [(0.0, 0.9, 6), (0.9, 1.9, 12), (1.9, r - 0.02, 20)] {
        for k in 0..n {
            let a = [k, k + 1].map(|k| TAU * (f64::from(k) + 0.4 * r0) / f64::from(n));
            let g = 0.004;
            let mut p: Vec<DVec2> = Vec::new();
            for i in 0..=3 {
                p.push(DVec2::from_angle(a[0] + (a[1] - a[0]) * f64::from(i) / 3.0) * (r1 - g));
            }
            if r0 > 0.0 {
                p.extend((0..=3).rev().map(|i| DVec2::from_angle(a[0] + (a[1] - a[0]) * f64::from(i) / 3.0) * (r0 + g)));
            } else {
                p.push(DVec2::ZERO);
            }
            let mut slab = plate(&p, -0.12, y.r.pm(0.004), 0.010);
            for v in &mut slab.vertices {
                let (q, m) = (v.pos, v.normal);
                v.pos = [q[0], q[2] + PLINTH as f32, -q[1]];
                v.normal = [m[0], m[2], -m[1]];
            }
            y.m.once(outward(slab), PALE);
        }
    }
    // a white box with slats keeps the thermometers in the shade
    let at = v3(0.0, PLINTH, s.radius + 0.62);
    let mut wood = PieceMesh::default();
    for (x, z) in [(-0.25, -0.2), (0.25, -0.2), (0.25, 0.2), (-0.25, 0.2)] {
        join(&mut wood, &block(at + v3(x - 0.03, 0.0, z - 0.03), at + v3(x + 0.03, 1.72, z + 0.03), 0.005));
    }
    join(&mut wood, &block(at + v3(-0.30, 1.06, -0.25), at + v3(0.30, 1.11, 0.25), 0.008));
    for i in 0..9 {
        let h = 1.14 + 0.062 * f64::from(i);
        for e in [-1.0, 1.0] {
            join(&mut wood, &slat(at + v3(0.0, h, e * 0.215), 0.24, e, false));
            join(&mut wood, &slat(at + v3(e * 0.265, h, 0.0), 0.19, e, true));
        }
    }
    y.m.tint = house::FRAME;
    y.m.once(wood, Stuff::PaintedWood);
    y.m.once(block(at + v3(-0.36, 1.73, -0.31), at + v3(0.36, 1.77, 0.31), 0.012), Stuff::PaintedWood);
    y.m.tint = 0.0;
    // a rain gauge
    y.m.once(lathe(&[v2(0.0, 0.0), v2(0.10, 0.0), v2(0.10, 0.42), v2(0.115, 0.44), v2(0.115, 0.52), v2(0.095, 0.52), v2(0.02, 0.40), v2(0.0, 0.40)], at + v3(1.1, 0.0, -0.45), 14), Stuff::Bronze);
}

fn slat(mid: DVec3, half: f64, e: f64, along_z: bool) -> PieceMesh {
    let mut m = block(v3(-half, -0.006, -0.032), v3(half, 0.006, 0.032), 0.0);
    let turn = DMat3::from_rotation_y(if along_z { FRAC_PI_2 * e } else if e > 0.0 { 0.0 } else { std::f64::consts::PI }) * DMat3::from_rotation_x(0.75);
    for v in &mut m.vertices {
        v.pos = (mid + turn * DVec3::from_array(v.pos.map(f64::from))).as_vec3().to_array();
        v.normal = (turn * DVec3::from_array(v.normal.map(f64::from))).as_vec3().to_array();
        v.edge = SEEN;
    }
    m
}

/// A ladder up the middle, in hoops that catch who slips.
fn ladder(y: &mut Site, top: f64) {
    let (z, half) = (-0.12, 0.20);
    for e in [-1.0, 1.0] {
        pipe(y, &[v3(e * half, PLINTH, z), v3(e * half, top + 1.0, z)], 0.022, 6, Stuff::Zinc);
    }
    let mut rungs = PieceMesh::default();
    let n = ((top - PLINTH) / 0.30) as usize;
    for i in 1..n {
        let h = PLINTH + 0.30 * i as f64;
        let mut m = tube(&[v3(-half, h, z), v3(half, h, z)], 0.012, 5);
        m.vertices.iter_mut().for_each(|v| v.edge = SEEN);
        join(&mut rungs, &m);
    }
    y.m.once(rungs, Stuff::Zinc);
    let mut h = PLINTH + 2.4;
    while h < top - 0.4 {
        let line: Vec<DVec3> = (0..=10).map(|i| { let a = -FRAC_PI_2 * 1.15 + FRAC_PI_2 * 2.3 * f64::from(i) / 10.0; v3(a.sin() * 0.34, h, z + 0.14 + a.cos() * 0.34) }).collect();
        pipe(y, &line, 0.012, 5, Stuff::Zinc);
        h += 1.1;
    }
    for a in [-0.9f64, 0.0, 0.9] {
        pipe(y, &[v3(a.sin() * 0.34, PLINTH + 2.4, z + 0.14 + a.cos() * 0.34), v3(a.sin() * 0.34, top - 0.4, z + 0.14 + a.cos() * 0.34)], 0.010, 5, Stuff::Zinc);
    }
}

fn gallery(y: &mut Site, h: f64, r: f64) {
    let out = r + 0.62;
    let steel = Stuff::Steel;
    // struts, a grated floor, a railing
    for k in 0..8 {
        let a = TAU * f64::from(k) / 8.0;
        pipe(y, &[round(a, r, h - 0.75), round(a, out - 0.06, h)], 0.028, 6, steel);
        pipe(y, &[round(a, out - 0.03, h), round(a, out - 0.03, h + 1.08)], 0.022, 6, steel);
        pipe(y, &[round(a, 0.42, h + 0.02), round(a, out, h + 0.02)], 0.026, 5, steel);
    }
    for i in 0..7 {
        hoop(y, 0.44 + (out - 0.48) * f64::from(i) / 6.0, h + 0.05, 0.008, 0.022, Stuff::Zinc);
    }
    for (up, thick) in [(0.05, 0.07), (0.55, 0.016), (1.08, 0.024)] {
        hoop(y, out, h + up, 0.014, thick, steel);
    }
    // the rod in the middle with the instruments
    let foot = h - 0.4;
    pipe(y, &[v3(0.0, foot, 0.32), v3(0.0, h + 2.0, 0.32), v3(0.0, h + 4.6, 0.32)], 0.045, 8, steel);
    let c = v3(0.0, h, 0.32);
    // cups that catch the wind
    let hub = c + DVec3::Y * 3.3 + DVec3::X * 0.75;
    pipe(y, &[c + DVec3::Y * 3.05, hub - DVec3::Y * 0.25, hub], 0.018, 6, steel);
    y.m.once(lathe(&[v2(0.0, -0.04), v2(0.05, -0.03), v2(0.05, 0.05), v2(0.0, 0.08)], hub, 10), Stuff::Zinc);
    let cup = {
        // a half ball, open to the side
        let mut p: Vec<DVec2> = (0..=6).map(|i| { let a = -FRAC_PI_2 + FRAC_PI_2 * f64::from(i) / 6.0; v2(a.cos() * 0.09, a.sin() * 0.09) }).collect();
        p.extend((0..=6).rev().map(|i| { let a = -FRAC_PI_2 + FRAC_PI_2 * f64::from(i) / 6.0; v2(a.cos() * 0.080, a.sin() * 0.080) }));
        y.m.shape(lathe(&p, DVec3::ZERO, 14), Stuff::Zinc)
    };
    for k in 0..3 {
        let a = TAU * f64::from(k) / 3.0 + 0.5;
        let d = round(a, 1.0, 0.0);
        pipe(y, &[hub + DVec3::Y * 0.02, hub + d * 0.36 + DVec3::Y * 0.02], 0.009, 5, Stuff::Zinc);
        let up = DVec3::Y.cross(d);
        y.m.place(cup, hub + d * 0.44 + DVec3::Y * 0.02, DMat3::from_cols(DVec3::Y, up, DVec3::Y.cross(up)), DVec3::ONE);
    }
    // the vane
    let v = c + DVec3::Y * 3.5 - DVec3::X * 0.75;
    pipe(y, &[c + DVec3::Y * 3.05, v - DVec3::Y * 0.4, v], 0.018, 6, steel);
    pipe(y, &[v - DVec3::X * 0.42, v + DVec3::X * 0.40], 0.012, 6, Stuff::Zinc);
    y.m.once(lathe(&[v2(0.0, -0.05), v2(0.04, 0.0), v2(0.0, 0.05)], v + DVec3::X * 0.42, 10), Stuff::Bronze);
    let tail = [v2(0.0, -0.03), v2(-0.10, -0.15), v2(-0.32, -0.17), v2(-0.24, 0.0), v2(-0.32, 0.17), v2(-0.10, 0.15), v2(0.0, 0.03)];
    let mut m = outward(plate(&tail, -0.004, 0.004, 0.0));
    m.vertices.iter_mut().for_each(|q| { q.edge = SEEN; q.pos = (DVec3::from_array(q.pos.map(f64::from)) + v - DVec3::X * 0.26).as_vec3().to_array(); });
    y.m.tint = RED;
    y.m.once(m, steel);
    y.m.tint = 0.0;
    // a ball of copper, a rod for lightning and whips for the radio
    y.m.once(lathe(&[v2(0.0, -0.12), v2(0.07, -0.10), v2(0.12, 0.0), v2(0.07, 0.10), v2(0.022, 0.13), v2(0.014, 1.3), v2(0.0, 1.45)], c + DVec3::Y * 4.65, 14), Stuff::Verdigris);
    for (a, long) in [(0.9, 2.4), (2.6, 1.9), (4.4, 2.8)] {
        let p = round(a, out, h + 0.9);
        pipe(y, &[p, p + DVec3::Y * long * 0.5, p + DVec3::Y * long], 0.013, 5, Stuff::Zinc);
    }
    for a in [0.0, 3.1] {
        lamp(y, round(a, out - 0.03, h + 1.10));
    }
}

/// A dish on an arm, looking out along `a`.
fn dish(y: &mut Site, a: f64, h: f64, r: f64, size: f64) {
    let steel = Stuff::Steel;
    let mid = round(a, r + 0.40, h);
    for e in [-0.35, 0.35] {
        pipe(y, &[round(a, r - 0.02, h + e), mid + DVec3::Y * e * 0.5], 0.028, 6, steel);
    }
    pipe(y, &[mid - DVec3::Y * 0.30, mid + DVec3::Y * 0.30], 0.055, 8, steel);
    let bowl = |t: f64| v2(size * t, size * 0.30 * t * t);
    let mut p: Vec<DVec2> = (0..=8).map(|i| bowl(f64::from(i) / 8.0)).collect();
    p.push(v2(size * 1.03, size * 0.31));
    p.push(v2(size * 1.03, size * 0.33));
    p.extend((0..=8).rev().map(|i| bowl(f64::from(i) / 8.0) + v2(0.0, 0.022)));
    // the lathe stands upright; tip it to look out and a little up
    let turn = DMat3::from_rotation_y(a) * DMat3::from_rotation_x(FRAC_PI_2 - 0.12);
    let id = y.m.shape(lathe(&p, DVec3::ZERO, 28), Stuff::Steel);
    let foot = mid + turn * v3(0.0, 0.10, 0.0);
    y.m.place(id, foot, turn, DVec3::ONE);
    let focus = foot + turn * v3(0.0, size * 0.86, 0.0);
    for k in 0..3 {
        let b = TAU * f64::from(k) / 3.0;
        pipe(y, &[foot + turn * v3(b.sin() * size * 0.92, size * 0.27, b.cos() * size * 0.92), focus], 0.011, 5, steel);
    }
    let horn = y.m.shape(lathe(&[v2(0.0, -0.10), v2(0.075, -0.10), v2(0.045, 0.02), v2(0.045, 0.12), v2(0.0, 0.12)], DVec3::ZERO, 12), Stuff::Zinc);
    y.m.place(horn, focus, turn, DVec3::ONE);
    // the cable goes home
    let low = round(a + 0.3, r * 0.6, h - 1.4);
    pipe(y, &[mid - DVec3::Y * 0.2, mid - DVec3::Y * 0.8, low], 0.014, 5, Stuff::WroughtIron);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn it_is_slim_and_tall() {
        for storeys in [1, 4, 6] {
            let s = SpireSpec { storeys, ..SpireSpec::default() };
            let m = spire(&s).model;
            let (lo, hi) = m.bounds().unwrap();
            assert!((lo.y + s.sunk).abs() < 0.05 && (38.0..43.0).contains(&hi.y), "{lo} {hi}");
            assert!(lo.x > -3.9 && hi.x < 3.9, "{lo} {hi}");
        }
    }
}
