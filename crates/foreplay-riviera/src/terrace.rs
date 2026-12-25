// SPDX-License-Identifier: MPL-2.0
//! The terrace of a taverna: washed flagstones round a star of pebbles, white pillars that
//! carry chestnut poles for a vine, a grill, amphorae and strings of lamps. And the low white
//! wall of a path along the sea.

use crate::church::{PALE, SEEN};
use crate::house::{block, face_marked};
use crate::kinds::LAMP;
use crate::sculpt::{v2, v3};
use bevy_math::{DMat3, DVec2, DVec3};
use foreplay_polyamour::building_model::{BuildingModel, Stuff};
use foreplay_polyamour::building_pieces::PieceMesh;
use foreplay_polyamour::building_trim::{join, lathe, plate, tube};
use foreplay_polyamour::handmade_kit::Rng;
use foreplay_polyamour::roman_arch::outward;
use std::f64::consts::{FRAC_PI_2, TAU};

/// Height of the lattice the vine lies on, over the floor.
pub const LATTICE: f64 = 2.75;

#[derive(Clone, Debug, PartialEq)]
pub struct TerraceSpec {
    pub wide: f64,
    pub deep: f64,
    pub pillars: u32,
    /// How far the terrace's walls go down from its floor.
    pub sunk: f64,
    pub lamps: bool,
    pub seed: u64,
}

impl Default for TerraceSpec {
    fn default() -> Self {
        Self { wide: 8.4, deep: 4.6, pillars: 4, sunk: 1.0, lamps: true, seed: 1 }
    }
}

/// Plaster laid by hand: a tube with soft, slightly uneven sides.
const WHITE: Stuff = Stuff::Stucco;

/// Takes a flat plate to the floor: its x stays, its y looks to -z, its front up.
fn laid(mut m: PieceMesh, h: f64) -> PieceMesh {
    for v in &mut m.vertices {
        let (p, n) = (v.pos, v.normal);
        v.pos = [p[0], p[2] + h as f32, -p[1]];
        v.normal = [n[0], n[2], -n[1]];
    }
    m
}

/// Builds the terrace. The house wall is z = 0, the floor height 0, the sea towards +z.
#[must_use]
pub fn terrace(s: &TerraceSpec) -> BuildingModel {
    let mut m = BuildingModel::default();
    let r = &mut Rng::new(s.seed ^ 0x7E44);
    let half = s.wide * 0.5;
    let star = v2(0.0, -s.deep * 0.52);
    let round = (s.deep * 0.25).min(1.15);
    flags(&mut m, r, s, star, round);
    pebbles(&mut m, r, star, round);
    // white walls under the edge, with a rounded nosing of stone
    m.tint = 1.0;
    for (a, b) in [(v2(-half, 0.0), v2(-half, s.deep)), (v2(-half, s.deep), v2(half, s.deep)), (v2(half, s.deep), v2(half, 0.0))] {
        low_wall(&mut m, r, [a, b], [0.0; 2], -0.09, s.sunk, 0.34, false);
    }
    m.tint = 0.0;
    let kerb = 0.36;
    for (a, d, long) in [(v3(-half - 0.05, 0.0, 0.0), DVec3::Z, s.deep + 0.05), (v3(-half - 0.05 + kerb, 0.0, s.deep + 0.05 - kerb), DVec3::X, s.wide + 0.1 - kerb * 2.0), (v3(half + 0.05 - kerb, 0.0, 0.0), DVec3::Z, s.deep + 0.05)] {
        let n = (long / 0.8).round().max(1.0) as u32;
        for k in 0..n {
            let t = [k, k + 1].map(|k| long * f64::from(k) / f64::from(n));
            let w = if d == DVec3::Z { DVec3::X } else { DVec3::Z } * kerb;
            let (p, q) = (a + d * (t[0] + 0.004), a + d * (t[1] - 0.004) + w);
            m.once(block(p.with_y(-0.11), q.with_y(0.012 + r.pm(0.005)), 0.03), PALE);
        }
    }
    // pillars, each a little out of true
    let n = s.pillars.max(2);
    let z = s.deep - 0.24;
    let tops: Vec<DVec3> = (0..n).map(|k| v3((half - 0.24) * (2.0 * f64::from(k) / f64::from(n - 1) - 1.0), LATTICE - 0.24, z)).collect();
    m.tint = 1.0;
    for t in &tops {
        pillar(&mut m, r, t.with_y(0.0), t.y);
    }
    m.tint = 0.0;
    timbers(&mut m, r, s, &tops);
    if s.lamps {
        for w in tops.windows(2) {
            string(&mut m, w[0] + v3(0.0, -0.10, 0.17), w[1] + v3(0.0, -0.10, 0.17), 0.32);
        }
        for (k, e) in [(0usize, 1.0), (n as usize - 1, -1.0)] {
            string(&mut m, tops[k] + v3(0.17 * e, -0.10, 0.0), v3(tops[k].x + 0.17 * e, LATTICE - 0.35, 0.05), 0.36);
        }
    }
    grill(&mut m, r, v3(half - 0.75, 0.0, 0.42));
    for (k, (x, z, size)) in [(-half + 0.52, 0.42, 1.0), (-half + 1.12, 0.36, 0.82), (-half + 0.62, 0.98, 0.70)].into_iter().enumerate() {
        amphora(&mut m, r, v3(x, 0.0, z), size, k == 1);
    }
    m
}

/// Uneven slabs whose corners wander, cut round the star.
fn flags(m: &mut BuildingModel, r: &mut Rng, s: &TerraceSpec, star: DVec2, round: f64) {
    let (x0, x1, y0, y1) = (-s.wide * 0.5 + 0.31, s.wide * 0.5 - 0.31, -s.deep + 0.31, 0.0);
    // the bed shows in the joints, whitewashed like the walls
    m.tint = 1.0;
    m.once(laid(plate(&[v2(x0 - 0.1, y0 - 0.1), v2(x1 + 0.1, y0 - 0.1), v2(x1 + 0.1, y1), v2(x0 - 0.1, y1)], -0.2, -0.012, 0.0), 0.0), WHITE);
    m.tint = 0.0;
    let (nx, ny) = (((x1 - x0) / 0.72).round() as usize, ((y1 - y0) / 0.56).round() as usize);
    let mut at = vec![DVec2::ZERO; (nx + 1) * (ny + 1)];
    for j in 0..=ny {
        for i in 0..=nx {
            let free = |k: usize, n: usize| if k == 0 || k == n { 0.0 } else { 1.0 };
            let p = v2(x0 + (x1 - x0) * i as f64 / nx as f64, y0 + (y1 - y0) * j as f64 / ny as f64);
            at[j * (nx + 1) + i] = p + v2(r.pm(0.17) * free(i, nx), r.pm(0.13) * free(j, ny));
        }
    }
    let g = 0.014;
    for j in 0..ny {
        for i in 0..nx {
            let q = [at[j * (nx + 1) + i], at[j * (nx + 1) + i + 1], at[(j + 1) * (nx + 1) + i + 1], at[(j + 1) * (nx + 1) + i]];
            // corners are knocked off, and the joint is wide
            let mid = (q[0] + q[1] + q[2] + q[3]) * 0.25;
            let mut p: Vec<DVec2> = Vec::new();
            for k in 0..4 {
                let (a, c, b) = (q[(k + 3) % 4], q[k], q[(k + 1) % 4]);
                let cut = 0.05 + 0.10 * r.next();
                let c = c + (mid - c).normalize() * g * 1.5;
                p.extend([c + (a - c).normalize() * cut, c + (mid - c).normalize() * cut * 0.25, c + (b - c).normalize() * cut]);
            }
            for v in &mut p {
                let d = *v - star;
                if d.length() < round + 0.03 {
                    *v = star + d.normalize_or(DVec2::Y) * (round + 0.03);
                }
            }
            if q.iter().filter(|c| c.distance(star) < round + 0.05).count() == 4 || area(&p) < 0.02 {
                continue;
            }
            m.once(laid(plate(&p, -0.05, r.pm(0.004), 0.012), 0.0), PALE);
        }
    }
}

fn area(p: &[DVec2]) -> f64 {
    (0..p.len()).map(|i| p[i].perp_dot(p[(i + 1) % p.len()])).sum::<f64>() * 0.5
}

/// Black and white pebbles on edge: a star with eight rays in a ring of waves.
fn pebbles(m: &mut BuildingModel, r: &mut Rng, star: DVec2, round: f64) {
    let one = {
        // a flat-bottomed drop of seven sides
        let mut p = PieceMesh::default();
        let ring = |q: f64, h: f64| (0..6).map(move |k| { let a = TAU * f64::from(k) / 6.0; v3(a.cos() * q, h, -a.sin() * q) }).collect::<Vec<_>>();
        let (lo, hi) = (ring(1.0, 0.0), ring(0.62, 0.52));
        for k in 0..6 {
            let j = (k + 1) % 6;
            face_marked(&mut p, &[lo[k], lo[j], hi[j], hi[k]], 0.4);
        }
        face_marked(&mut p, &hi, 0.4);
        p
    };
    let light = m.shape(one.clone(), Stuff::Marble);
    let dark = m.shape(one, Stuff::Slate);
    let step = 0.052;
    let rings = (round / step) as u32;
    for k in 1..rings {
        let q = step * f64::from(k);
        let n = (TAU * q / step).round() as u32;
        for i in 0..n {
            let a = TAU * (f64::from(i) + 0.5 * f64::from(k % 2)) / f64::from(n);
            let t = q / round;
            // rays bend as if the star turned
            let ray = ((a + t * 0.9) * 8.0).cos();
            let black = if t < 0.66 { ray > t * 2.6 - 0.95 } else if t < 0.73 { true } else if t < 0.93 { (a * 20.0).sin() * 0.075 + 0.83 > t } else { true };
            let p = star + DVec2::from_angle(a) * q + v2(r.pm(0.005), r.pm(0.005));
            let turn = DMat3::from_rotation_y(a + FRAC_PI_2 + r.pm(0.3));
            m.place(if black { dark } else { light }, v3(p.x, -0.013, -p.y), turn, v3(0.0285, 0.026 + r.pm(0.006), 0.0235 + r.pm(0.002)));
        }
    }
}

fn pillar(m: &mut BuildingModel, r: &mut Rng, foot: DVec3, high: f64) {
    let (n, rings) = (16, 14);
    let lean = v3(r.pm(0.02), 0.0, r.pm(0.02));
    let phase = r.next() * TAU;
    let at = |k: usize, i: usize| {
        let t = k as f64 / rings as f64;
        let h = if k == 0 { -0.05 } else { high * t };
        // a wide foot, a waist, a square-ish head
        let mut q = 0.158 + 0.030 * (1.0 - t).powi(6) + 0.018 * (t * 4.0 + phase).sin() * 0.4;
        if k >= rings - 1 {
            q += 0.05;
        }
        let a = TAU * i as f64 / n as f64;
        let soft = (a.cos().powi(4) + a.sin().powi(4)).powf(-0.18);
        foot + lean * t + v3(a.cos() * q * soft, h, -a.sin() * q * soft)
    };
    let mut p = PieceMesh::default();
    for k in 0..rings {
        for i in 0..n {
            face_marked(&mut p, &[at(k, i), at(k, i + 1), at(k + 1, i + 1), at(k + 1, i)], 0.6);
        }
    }
    let top: Vec<DVec3> = (0..n).map(|i| at(rings, i)).collect();
    face_marked(&mut p, &top, 0.6);
    smooth(&mut p);
    m.once(p, WHITE);
}

/// Shares the normals of corners that lie together, unless they fold sharply.
fn smooth(p: &mut PieceMesh) {
    let key = |q: [f32; 3]| q.map(|x| (x * 2000.0).round() as i32);
    let mut sum: std::collections::BTreeMap<[i32; 3], Vec<DVec3>> = std::collections::BTreeMap::new();
    for v in &p.vertices {
        sum.entry(key(v.pos)).or_default().push(DVec3::from_array(v.normal.map(f64::from)));
    }
    for v in &mut p.vertices {
        let own = DVec3::from_array(v.normal.map(f64::from));
        let n: DVec3 = sum[&key(v.pos)].iter().filter(|n| n.dot(own) > 0.6).sum();
        v.normal = n.normalize_or(own).as_vec3().to_array();
    }
}

/// A round pole that is not quite straight.
fn pole(m: &mut BuildingModel, r: &mut Rng, a: DVec3, b: DVec3, thick: f64) {
    let side = (b - a).cross(DVec3::Y).normalize_or(DVec3::X);
    let bend = [r.pm(0.03), r.pm(0.03)];
    let line: Vec<DVec3> = (0..=6).map(|i| { let t = f64::from(i) / 6.0; a.lerp(b, t) + side * bend[0] * (t * 5.0).sin() + DVec3::Y * bend[1] * (t * 4.0 + 1.0).sin() * 0.6 }).collect();
    let mut p = tube(&line, thick, 9);
    p.vertices.iter_mut().for_each(|v| v.edge = SEEN);
    m.tint = (0.25 + 0.45 * r.next()) as f32;
    m.once(p, Stuff::Timber);
    m.tint = 0.0;
}

fn timbers(m: &mut BuildingModel, r: &mut Rng, s: &TerraceSpec, tops: &[DVec3]) {
    let half = s.wide * 0.5;
    let h = LATTICE - 0.16;
    // main beam in lengths that meet over the pillars, and one along the house
    for w in tops.windows(2) {
        let (a, b) = (w[0].with_y(h), w[1].with_y(h));
        let d = (b - a).normalize();
        pole(m, r, a - d * 0.30, b + d * 0.30 + v3(0.0, 0.0, 0.03), 0.082);
    }
    pole(m, r, v3(-half + 0.05, h, 0.16), v3(half - 0.05, h, 0.16), 0.075);
    let n = (s.wide / 0.95).round() as u32;
    for k in 0..=n {
        let x = -half + 0.22 + (s.wide - 0.44) * f64::from(k) / f64::from(n) + r.pm(0.05);
        let end = v3(x + r.pm(0.06), h + 0.13, s.deep + 0.22 + r.pm(0.10));
        pole(m, r, v3(x, h + 0.13, 0.03), end, 0.052);
        // rope round the crossing
        let mut rope = PieceMesh::default();
        for t in 0..3 {
            let o = 0.022 * (f64::from(t) - 1.0);
            let ring: Vec<DVec3> = (0..=8).map(|i| { let a = TAU * f64::from(i) / 8.0; v3(x + o + a.cos() * 0.085 * 0.8, h + 0.065 + a.sin() * 0.155, s.deep - 0.24 + o * 2.0 + a.cos() * 0.05) }).collect();
            join(&mut rope, &tube(&ring, 0.010, 4));
        }
        rope.vertices.iter_mut().for_each(|v| v.edge = SEEN);
        m.once(rope, Stuff::Rope);
    }
    let rows = (s.deep / 0.62).round() as u32;
    for k in 0..rows {
        let z = 0.35 + (s.deep - 0.45) * f64::from(k) / f64::from(rows - 1);
        let z = [z + r.pm(0.04), z + r.pm(0.04)];
        pole(m, r, v3(-half - 0.06, h + 0.20, z[0]), v3(half + 0.06, h + 0.20, z[1]), 0.021);
    }
}

/// Lamps on a hanging wire.
fn string(m: &mut BuildingModel, a: DVec3, b: DVec3, sag: f64) {
    let at = |t: f64| a.lerp(b, t) - DVec3::Y * sag * (4.0 * t * (1.0 - t));
    let mut wire = tube(&(0..=12).map(|i| at(f64::from(i) / 12.0)).collect::<Vec<_>>(), 0.006, 4);
    wire.vertices.iter_mut().for_each(|v| v.edge = SEEN);
    m.once(wire, Stuff::WroughtIron);
    let cap = m.shape(lathe(&[v2(0.0, -0.045), v2(0.018, -0.045), v2(0.018, 0.0), v2(0.0, 0.006)], DVec3::ZERO, 8), Stuff::Bronze);
    let bulb = m.shape(lathe(&[v2(0.0, -0.125), v2(0.022, -0.118), v2(0.034, -0.092), v2(0.028, -0.062), v2(0.014, -0.044), v2(0.0, -0.044)], DVec3::ZERO, 10), Stuff::Glass);
    let n = (a.distance(b) / 0.42).round().max(2.0) as u32;
    for i in 1..n {
        let p = at(f64::from(i) / f64::from(n));
        m.stand(cap, p, 0.0);
        m.tint = LAMP;
        m.stand(bulb, p, 0.0);
        m.tint = 0.0;
    }
}

/// A clay jar with two handles; some have fallen over and lie where they are.
fn amphora(m: &mut BuildingModel, r: &mut Rng, at: DVec3, size: f64, lies: bool) {
    let out = [(0.0, 0.0), (0.055, 0.0), (0.075, 0.04), (0.14, 0.16), (0.205, 0.34), (0.225, 0.50), (0.20, 0.64), (0.135, 0.75), (0.080, 0.81), (0.066, 0.88), (0.070, 0.95), (0.098, 0.98), (0.098, 1.01), (0.070, 1.01), (0.050, 0.94), (0.0, 0.90)];
    let p: Vec<DVec2> = out.iter().map(|q| v2(q.0, q.1)).collect();
    let mut body = lathe(&p, DVec3::ZERO, 20);
    smooth(&mut body);
    for e in [-1.0, 1.0] {
        let line: Vec<DVec3> = [(0.075, 0.93), (0.15, 0.955), (0.20, 0.90), (0.20, 0.79), (0.175, 0.70)].iter().map(|q| v3(e * q.0, q.1, 0.0)).collect();
        join(&mut body, &tube(&line, 0.018, 7));
    }
    let turn = DMat3::from_rotation_y(r.next() * TAU);
    let (turn, at) = if lies { (DMat3::from_rotation_y(-0.5) * DMat3::from_rotation_x(FRAC_PI_2 - 0.12), at + DVec3::Y * 0.20 * size + v3(0.0, 0.0, -0.25)) } else { (turn, at) };
    m.tint = (0.5 + 0.3 * r.next()) as f32;
    let id = m.shape(outward(body), Stuff::Terracotta);
    m.place(id, at, turn, DVec3::splat(size));
    m.tint = 0.0;
}

/// A whitewashed hearth with an iron grate, wood under it.
fn grill(m: &mut BuildingModel, r: &mut Rng, at: DVec3) {
    m.tint = 1.0;
    for e in [-1.0, 1.0] {
        let x = at.x + e * 0.48;
        m.once(block(v3(x - 0.09, -0.02, 0.02), v3(x + 0.09, 0.80, 0.80), 0.045), WHITE);
    }
    m.once(block(v3(at.x - 0.42, -0.02, 0.0), v3(at.x + 0.42, 1.12, 0.10), 0.03), WHITE);
    m.tint = 0.0;
    m.once(block(v3(at.x - 0.62, 0.79, 0.0), v3(at.x + 0.62, 0.86, 0.86), 0.025), PALE);
    let mut iron = PieceMesh::default();
    for i in 0..11 {
        let x = at.x - 0.36 + 0.072 * f64::from(i);
        join(&mut iron, &tube(&[v3(x, 0.965, 0.14), v3(x, 0.965, 0.76)], 0.007, 5));
    }
    for z in [0.14, 0.76] {
        join(&mut iron, &tube(&[v3(at.x - 0.40, 0.955, z), v3(at.x + 0.40, 0.955, z)], 0.011, 6));
        for e in [-1.0, 1.0] {
            join(&mut iron, &tube(&[v3(at.x + e * 0.38, 0.85, z), v3(at.x + e * 0.38, 0.955, z)], 0.011, 6));
        }
    }
    iron.vertices.iter_mut().for_each(|v| v.edge = SEEN);
    m.once(iron, Stuff::WroughtIron);
    for i in 0..9 {
        let (k, row) = (i % 5, i / 5);
        let x = at.x - 0.26 + 0.13 * f64::from(k) + 0.06 * f64::from(row);
        let h = 0.065 + 0.115 * f64::from(row);
        let end = v3(x + r.pm(0.02), h, 0.74 + r.pm(0.05));
        pole(m, r, v3(x, h, 0.16), end, 0.055);
    }
}

/// A plastered wall between two points (x, z), its top `rise` over height 0 at both ends plus
/// `high`. Hands made it: the top is round and wanders.
#[allow(clippy::too_many_arguments)]
fn low_wall(m: &mut BuildingModel, r: &mut Rng, [a, b]: [DVec2; 2], rise: [f64; 2], high: f64, sunk: f64, thick: f64, round: bool) {
    let d = b - a;
    let long = d.length();
    let (t, n) = (d / long, v2(-d.y, d.x) / long);
    let steps = (long / 0.35).ceil().max(1.0) as usize;
    let phase = [r.next() * TAU, r.next() * TAU];
    let h = thick * 0.5;
    let shape: Vec<DVec2> = if round {
        let mut p = vec![v2(-h * 1.25, f64::NEG_INFINITY), v2(-h * 1.08, -high * 0.45), v2(-h, -h * 0.9)];
        p.extend((1..8).map(|i| { let a = std::f64::consts::PI * (1.0 - f64::from(i) / 8.0); v2(a.cos() * h, (a.sin() - 1.0) * h * 0.9) }));
        p.extend([v2(h, -h * 0.9), v2(h * 1.08, -high * 0.45), v2(h * 1.25, f64::NEG_INFINITY)]);
        p
    } else {
        vec![v2(-h * 1.1, f64::NEG_INFINITY), v2(-h, 0.0), v2(h, 0.0), v2(h * 1.1, f64::NEG_INFINITY)]
    };
    let at = |i: usize, k: usize| {
        let u = i as f64 / steps as f64;
        // ends keep to the line, so walls meet
        let free = (u * (1.0 - u) * 6.0).min(1.0);
        let s = u * long;
        let base = rise[0] + (rise[1] - rise[0]) * u;
        let q = shape[k];
        let wob = 0.014 * ((s * 1.7 + phase[0]).sin() + (s * 4.1 + phase[1]).sin() * 0.5) * free;
        let y = if q.y == f64::NEG_INFINITY { -sunk + rise[0].min(rise[1]) } else { base + high + q.y + if round { wob } else { 0.0 } };
        let p = a + t * s + n * (q.x + wob * 0.8);
        v3(p.x, y, p.y)
    };
    let mut p = PieceMesh::default();
    for i in 0..steps {
        for k in 0..shape.len() - 1 {
            face_marked(&mut p, &[at(i, k), at(i, k + 1), at(i + 1, k + 1), at(i + 1, k)], 0.6);
        }
    }
    for (i, back) in [(0, true), (steps, false)] {
        let mut end: Vec<DVec3> = (0..shape.len()).map(|k| at(i, k)).collect();
        if back {
            end.reverse();
        }
        face_marked(&mut p, &end, 0.6);
    }
    let mut p = outward(p);
    smooth(&mut p);
    m.once(p, WHITE);
}

/// The low wall of a path: `long` along +x from the middle, its foot climbing by `climb`.
#[must_use]
pub fn path_wall(long: f64, climb: f64, high: f64, sunk: f64, seed: u64) -> BuildingModel {
    let mut m = BuildingModel::default();
    let r = &mut Rng::new(seed ^ 0x10_3A11);
    m.tint = 1.0;
    let h = long * 0.5;
    low_wall(&mut m, r, [v2(-h, 0.0), v2(h, 0.0)], [-climb * 0.5, climb * 0.5], high, sunk, 0.36, true);
    m.tint = 0.0;
    m
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn terrace_and_wall_keep_their_measures() {
        for s in [TerraceSpec::default(), TerraceSpec { wide: 5.0, deep: 3.0, pillars: 2, ..TerraceSpec::default() }] {
            let (lo, hi) = terrace(&s).bounds().unwrap();
            assert!((lo.y + s.sunk).abs() < 0.05 && hi.y < LATTICE + 0.3, "{lo} {hi}");
            assert!(hi.x < s.wide * 0.5 + 0.5 && lo.z > -0.1, "{lo} {hi}");
        }
        let (lo, hi) = path_wall(6.0, 1.0, 0.7, 0.5, 1).bounds().unwrap();
        assert!((hi.y - 1.2).abs() < 0.05 && (lo.y + 1.0).abs() < 0.01, "{lo} {hi}");
    }
}
