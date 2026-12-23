// SPDX-License-Identifier: MPL-2.0
//! A wooden car of about 1900, as it left the works: carved and inlaid mahogany, arched lights of
//! coloured glass, a raised clerestory, cane seats and brass everywhere a hand goes.
//!
//! The model is the wooden elevated and first subway stock of New York: 51 ft long, about 9 ft
//! wide and 12 ft high, doors only in the closed platforms at its ends, a row along the sides and
//! seats across in the middle, cane seats, leather straps (nycsubway.org, "The IRT Subway" and "The
//! Manhattan Elevated Fleet"). The finish is that of the private cars of the same years. Window
//! spacing, mouldings, ornament and name are ours.
//!
//! X runs along the car, Y up from the top of the rail, Z across; the car looks the same turned by
//! half a circle, so it is built as one half placed twice.

use crate::car::CarParts;
use crate::cartoon::Cartoon;
use crate::grand::{BULB, OPAL, leaf, tulip};
use crate::laying::{Bed, Cut, came, patch, relief, run};
use crate::letters::cut;
use crate::rails::{WHEEL, WHEELBASE, truck_parts};
use crate::works::{Coat, Finish as F, Works, luck, moved, pierced, round_rect};
use bevy_math::{DMat3, DVec2, DVec3, Vec3};
use foreplay_polyamour::building_pieces::PieceMesh;
use foreplay_polyamour::building_trim::{join, lathe, tube};
use std::f64::consts::{FRAC_PI_2, PI, TAU};

pub const LENGTH: f64 = 15.6;
pub const WIDTH: f64 = 2.80;
pub const FLOOR: f64 = 1.146;
/// Between the middles of the trucks.
pub const TRUCKS: f64 = 10.4;
/// Middle and width of a doorway, from the middle of the car.
pub const DOOR: f64 = 7.02;
pub const DOOR_WIDE: f64 = 0.86;

/// On its sides in gold.
const NAME: &str = "DAHLIA";

/// Windows on a side, and from one to the next.
const BAYS: usize = 8;
const PITCH: f64 = 1.42;
const SALOON: f64 = PITCH * BAYS as f64 * 0.5;
/// Wall between the saloon and the closed platform.
const BULKHEAD: f64 = 6.46;
const IN: f64 = 1.295;
const OUT: f64 = WIDTH * 0.5;
const SILL: f64 = FLOOR + 0.84;
const LIGHT: f64 = FLOOR + 1.50;
const HEAD: f64 = FLOOR + 1.90;
const EAVE: f64 = FLOOR + 2.03;
/// Side of the clerestory, and its heights.
const DECK: f64 = 0.66;
const DECK_LOW: f64 = 3.335;
const DECK_HIGH: f64 = 3.505;

fn v(x: f64, y: f64, z: f64) -> DVec3 {
    DVec3::new(x, y, z)
}
fn p2(x: f64, y: f64) -> DVec2 {
    DVec2::new(x, y)
}
const fn ware(finish: F, r: f32, g: f32, b: f32) -> Coat {
    Coat { finish, color: Vec3::new(r, g, b) }
}
const RED: Vec3 = Vec3::new(0.265, 0.066, 0.027);
const WOOD: Coat = Coat { finish: F::Varnish, color: RED };
const POST: Coat = Coat { finish: F::VarnishUp, color: RED };
const DARK: Coat = ware(F::Varnish, 0.13, 0.036, 0.017);
const SATIN: Coat = ware(F::Varnish, 0.68, 0.40, 0.15);
const BRASS: Coat = ware(F::Brass, 0.88, 0.60, 0.24);
const GILT: Coat = ware(F::Gilt, 0.95, 0.64, 0.22);
const GLASS: Coat = ware(F::Glass, 1.0, 1.0, 1.0);
const CREAM: Coat = ware(F::Enamel, 0.70, 0.62, 0.43);
const SAGE: Coat = ware(F::Enamel, 0.20, 0.32, 0.22);
const LAKE: Coat = ware(F::Enamel, 0.135, 0.010, 0.012);
const INK: Coat = ware(F::Enamel, 0.012, 0.010, 0.010);
const IRON: Coat = ware(F::CastIron, 0.030, 0.034, 0.030);
const CANE: Coat = ware(F::Cane, 0.66, 0.43, 0.17);
const HIDE: Coat = ware(F::Leather, 0.13, 0.055, 0.022);

fn stop(p: DVec3, out: DVec3, up: DVec3) -> [DVec3; 3] {
    [p, out, up]
}
/// Moulding with the section (out, up) from `a` to `b`.
fn strip(w: &mut Works, a: DVec3, b: DVec3, out: DVec3, up: DVec3, section: &[(f64, f64)], c: Coat) {
    let s: Vec<DVec2> = section.iter().map(|q| p2(q.0, q.1)).collect();
    w.add(run(&[stop(a, out, up), stop(b, out, up)], &s, false), c);
}
/// Mitred frame of a moulding round a rectangle in a wall: `x` and `y` span it, `out` looks at us.
pub(crate) fn ring(w: &mut Works, mid: DVec3, x: DVec3, y: DVec3, out: DVec3, section: &[(f64, f64)], c: Coat) {
    let s: Vec<DVec2> = section.iter().map(|q| p2(q.0, q.1)).collect();
    let line: Vec<_> = [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)].iter().map(|(a, b)| stop(mid + x * *a + y * *b, x.normalize() * *a + y.normalize() * *b, out)).collect();
    w.add(run(&line, &s, true), c);
}
pub(crate) const COVE: [(f64, f64); 9] = [(0.0, 0.0), (0.012, 0.0), (0.012, 0.008), (0.020, 0.012), (0.032, 0.030), (0.046, 0.038), (0.050, 0.044), (0.050, 0.056), (0.0, 0.056)];
/// Frame round a panel: (away from its middle, out of the wall).
pub(crate) const BOLT: [(f64, f64); 8] = [(-0.012, 0.0), (0.012, 0.0), (0.012, 0.006), (0.006, 0.013), (0.0, 0.015), (-0.005, 0.011), (-0.009, 0.004), (-0.012, 0.003)];
pub(crate) const LINE: [(f64, f64); 4] = [(-0.0035, 0.0), (0.0035, 0.0), (0.0035, 0.0012), (-0.0035, 0.0012)];

/// A running stem that rolls itself up on both sides of a flower, for a board that reaches `x`
/// and `y` from its middle: leaves on the outside of each scroll, a flower in its heart.
pub(crate) fn arabesque(x: f64, y: f64) -> Cartoon {
    let mut c = Cartoon::default();
    let from = y * 0.34;
    let n = ((x - from) / (2.0 * y * 0.84)).round().max(1.0) as usize;
    let rx = (x - from) / (2 * n) as f64 / 1.04;
    let ry = (y * 0.80).min(rx * 1.12);
    let u = rx.min(ry);
    for s in [-1.0, 1.0] {
        for i in 0..n {
            let up = if i % 2 == 0 { 1.0 } else { -1.0 };
            let mid = p2(s * (from + rx * (2 * i + 1) as f64), 0.0);
            let m = 64_u32;
            // half a turn at full width hands over to the next scroll, the rest winds inwards
            let line: Vec<DVec2> = (0..=m).map(|k| {
                let turn = 1.62 * f64::from(k) / f64::from(m);
                let r = 1.0 - 0.74 * ((turn - 0.5).max(0.0) / 1.12).powf(0.8);
                let a = PI + turn * TAU;
                mid + p2(s * a.cos() * rx * r, a.sin() * ry * r * up)
            }).collect();
            c.stroke(line.clone(), (0..=m).map(|k| u * (0.060 - 0.030 * f64::from(k) / f64::from(m))).collect(), GILT);
            for (j, k) in (3..56).step_by(6).enumerate() {
                let q = line[k];
                let d = (line[k + 1] - line[k - 1]).normalize_or(DVec2::X);
                let o = (q - mid).normalize_or(DVec2::Y);
                let bend = 0.20 * d.perp_dot(o).signum();
                let long = u * if j % 2 == 0 { 0.52 } else { 0.70 } * (1.0 - 0.45 * k as f64 / 64.0);
                if k < 44 {
                    let tip = (q + (d * 0.86 + o * 0.42) * long).clamp(p2(-x, -y), p2(x, y));
                    c.leaf(q, tip, long * 0.40, -bend, GILT);
                }
                if k < 34 {
                    c.leaf(q, q + (d * 0.80 - o * 0.55) * long * 0.80, long * 0.28, bend, GILT);
                }
            }
            c.flower(line[64], u * 0.34, 7, up * 0.3, GILT, GILT);
        }
        c.leaf(p2(0.0, s * y * 0.40), p2(0.0, s * y * 0.98), y * 0.22, 0.0, GILT);
    }
    c.flower(DVec2::ZERO, y * 0.36, 8, 0.2, GILT, GILT);
    c
}

/// A carved board let into a frame: middle, half sizes along two directions, and the way out.
pub(crate) fn carved(w: &mut Works, mid: DVec3, x: DVec3, y: DVec3, out: DVec3, c: Coat, much: f64) {
    let (hx, hy) = (x.length(), y.length());
    let (dx, dy) = (x / hx, y / hy);
    let d = arabesque(hx - 0.02, hy - 0.02);
    let at = |p: DVec2| (mid + dx * p.x + dy * p.y, out);
    let step = (hy * 0.022).clamp(0.0028, 0.007);
    w.add(relief(&at, p2(-hx, -hy), p2(hx, hy), step, 0.008, &|p| d.height(p, much)), c);
    ring(w, mid, x, y, out, &BOLT, c);
    ring(w, mid, x - dx * 0.014, y - dy * 0.014, out, &LINE.map(|(a, b)| (a, b + 0.0015)), GILT);
}

/// Opening of an arched light: half width, half height below the spring, rise.
fn arched(hx: f64, y0: f64, y1: f64, rise: f64) -> Vec<DVec2> {
    let mut o = vec![p2(-hx, y0), p2(hx, y0)];
    o.extend((0..=20).map(|i| { let a = PI * f64::from(i) / 20.0; p2(hx * a.cos(), y1 - rise + rise * a.sin()) }));
    o
}

/// Coloured glass in lead for an arched light: a rising sun over a border.
fn fan_light(w: &mut Works, z: f64, hx: f64, y0: f64, y1: f64, rise: f64, x: f64, seed: u32) {
    let at = |p: DVec2| (v(x + p.x, p.y, z), DVec3::NEG_Z);
    let mut b = Bed::new(&at, 0.4);
    let pane = Cut { joint: 0.002, thick: 0.003, bevel: 0.0, lean: 0.006 };
    let glow = |c: [f32; 3], i: u32| { let q = 0.24 * (0.8 + 0.4 * luck(i, seed) as f32); ware(F::Jewel, c[0] * q, c[1] * q, c[2] * q) };
    let rim = |a: f64| { // from the foot of the sun to the frame
        let d = DVec2::from_angle(a);
        let mut t = 0.0;
        while t < 2.0 {
            let q = p2(0.0, y0) + d * (t + 0.004);
            let top = y1 - rise + rise * (1.0 - (q.x / hx).powi(2)).max(0.0).sqrt();
            if q.x.abs() > hx || q.y > top { break; }
            t += 0.004;
        }
        p2(0.0, y0) + d * t
    };
    let foot = p2(0.0, y0);
    let n = 12;
    let mut lines = Vec::new();
    for i in 0..n {
        let (a, c) = (PI * f64::from(i) / f64::from(n), PI * f64::from(i + 1) / f64::from(n));
        let m = (a + c) * 0.5;
        let q = |a: f64, t: f64| foot + (rim(a) - foot) * t;
        let r = |a: f64| foot + DVec2::from_angle(a) * 0.052;
        // rays by turns, a scallop over each, leaves between the scallops
        let ray: Vec<DVec2> = [r(a), r(c), q(c, 0.70)].into_iter().chain((1..6).map(|j| { let t = f64::from(j) / 6.0; q(c + (a - c) * t, 0.70 + 0.14 * (PI * t).sin()) })).chain([q(a, 0.70)]).collect();
        let top: Vec<DVec2> = ray[2..].to_vec();
        b.tile(w, &ray, pane, glow(if i % 2 == 0 { [1.0, 0.50, 0.08] } else { [0.95, 0.80, 0.46] }, i));
        let gap: Vec<DVec2> = top.iter().copied().chain([q(a, 1.0), q(m, 1.0), q(c, 1.0)]).collect();
        b.tile(w, &gap, pane, glow(if i % 2 == 0 { [0.05, 0.34, 0.16] } else { [0.62, 0.030, 0.022] }, i + 60));
        lines.extend([top, vec![r(a), q(a, 1.0)]]);
    }
    let sun: Vec<DVec2> = (0..=16).map(|i| foot + DVec2::from_angle(PI * f64::from(i) / 16.0) * 0.052).collect();
    b.tile(w, &sun, pane, glow([1.0, 0.82, 0.40], 99));
    lines.push(sun);
    b.done(w);
    let mut lead = PieceMesh::default();
    for l in &lines {
        join(&mut lead, &came(&at, l, 0.0055, 0.006, false));
    }
    w.add(lead, ware(F::Brass, 0.16, 0.15, 0.13));
}

/// One window with what is round it; its middle is at x = 0, on the +Z side.
fn window(seed: u32) -> Works {
    let mut w = Works::default();
    let hp = PITCH * 0.5;
    let (hx, post) = (hp - 0.105, 0.105);
    // ---- inside ----
    // boards below the sill, a moulded rail, a carved frieze over the lights
    carved(&mut w, v(0.0, FLOOR + 0.52, IN + 0.010), DVec3::X * (hx - 0.03), DVec3::Y * 0.20, DVec3::NEG_Z, WOOD, 0.012);
    w.block(v(-hp, FLOOR, IN + 0.004), v(hp, SILL, IN + 0.040), 0.0, DARK);
    w.block(v(-hp, FLOOR, IN - 0.020), v(hp, FLOOR + 0.17, IN + 0.006), 0.005, WOOD);
    strip(&mut w, v(-hp, FLOOR + 0.17, IN + 0.006), v(hp, FLOOR + 0.17, IN + 0.006), DVec3::NEG_Z, DVec3::Y, &[(0.0, 0.0), (0.026, 0.0), (0.024, 0.010), (0.012, 0.018), (0.008, 0.030), (0.0, 0.030)], WOOD);
    strip(&mut w, v(-hp, SILL - 0.050, IN + 0.010), v(hp, SILL - 0.050, IN + 0.010), DVec3::NEG_Z, DVec3::Y, &[(0.0, 0.0), (0.016, 0.004), (0.022, 0.018), (0.046, 0.026), (0.058, 0.034), (0.060, 0.046), (0.054, 0.052), (0.0, 0.052)], WOOD);
    // half a post on either side, fluted, with a carved head
    for s in [-1.0, 1.0] {
        let (a, b) = (s * (hp - post), s * hp);
        w.block(v(a.min(b), SILL, IN - 0.006), v(a.max(b), EAVE, IN + 0.06), 0.0, POST);
    }
    // sash of the big light with its brass lifts
    let (gx, y0) = (hx - 0.042, SILL + 0.045);
    let hole = round_rect(p2(-gx, y0), p2(gx, LIGHT - 0.030), 0.018);
    let sash = pierced(&[p2(-hx, SILL), p2(hx, SILL), p2(hx, LIGHT), p2(-hx, LIGHT)], &[hole], 0.0, 0.034);
    w.add(moved(sash, DMat3::IDENTITY, v(0.0, 0.0, IN + 0.020)), WOOD);
    w.block(v(-gx - 0.01, y0 - 0.01, IN + 0.034), v(gx + 0.01, LIGHT - 0.020, IN + 0.040), 0.0, GLASS);
    ring(&mut w, v(0.0, (y0 + LIGHT - 0.030) * 0.5, IN + 0.020), DVec3::X * (gx + 0.006), DVec3::Y * ((LIGHT - 0.030 - y0) * 0.5 + 0.006), DVec3::NEG_Z, &LINE.map(|(a, b)| (a * 1.2, b * 2.0)), SATIN);
    for x in [-gx * 0.55, gx * 0.55] {
        let m = lathe(&[p2(0.0, 0.0), p2(0.020, 0.0), p2(0.020, 0.003), p2(0.012, 0.006), p2(0.0, 0.007)], DVec3::ZERO, 16);
        w.add(moved(m, DMat3::from_rotation_x(-FRAC_PI_2), v(x, SILL + 0.022, IN + 0.020)), BRASS);
        w.add(tube(&[v(x - 0.032, SILL + 0.020, IN + 0.018), v(x - 0.030, SILL + 0.022, IN - 0.004), v(x + 0.030, SILL + 0.022, IN - 0.004), v(x + 0.032, SILL + 0.020, IN + 0.018)], 0.0042, 8), BRASS);
    }
    // coloured light over it, under a flat arch
    let (ax, ay) = (hx - 0.040, LIGHT + 0.050);
    let frame = pierced(&[p2(-hx, LIGHT), p2(hx, LIGHT), p2(hx, HEAD), p2(-hx, HEAD)], &[arched(ax, ay, HEAD - 0.028, 0.20)], 0.0, 0.045);
    w.add(moved(frame, DMat3::IDENTITY, v(0.0, 0.0, IN + 0.010)), WOOD);
    fan_light(&mut w, IN + 0.034, ax + 0.006, ay - 0.006, HEAD - 0.022, 0.20, 0.0, seed);
    let edge: Vec<_> = (0..=24).map(|i| { let a = PI * f64::from(i) / 24.0; let p = p2(ax * a.cos(), HEAD - 0.228 + 0.20 * a.sin()); stop(v(p.x, p.y, IN + 0.010), v(a.cos() * 0.2, a.sin() * ax, 0.0).normalize(), DVec3::NEG_Z) }).collect();
    w.add(run(&edge, &BOLT.map(|(a, b)| p2(a, b)), false), WOOD);
    for s in [-1.0, 1.0] {
        // leaves in the corners over the arch
        let mut c = Cartoon::default();
        let o = p2(hx - 0.020, HEAD - 0.020);
        for (i, (a, l)) in [(0.12, 0.17), (0.42, 0.135), (0.80, 0.105), (1.20, 0.085)].iter().enumerate() {
            c.leaf(o, o - DVec2::from_angle(*a) * *l, l * 0.34, if i % 2 == 0 { 0.10 } else { -0.10 }, GILT);
        }
        c.dot(o - p2(0.012, 0.012), 0.016, GILT);
        let at = |p: DVec2| (v(p.x * s, p.y, IN + 0.010), DVec3::NEG_Z);
        w.add(relief(&at, p2(hx - 0.205, HEAD - 0.115), p2(hx - 0.004, HEAD - 0.004), 0.0030, 0.001, &|p| { let h = c.height(p, 0.009); if h < 0.0002 { -0.0008 } else { h } }), GILT);
    }
    strip(&mut w, v(-hp, LIGHT + 0.002, IN + 0.010), v(hp, LIGHT + 0.002, IN + 0.010), DVec3::NEG_Z, DVec3::Y, &[(0.0, 0.0), (0.014, 0.004), (0.020, 0.018), (0.014, 0.032), (0.0, 0.036)], WOOD);
    w.block(v(-hx, HEAD, IN + 0.004), v(hx, EAVE, IN + 0.05), 0.0, WOOD);
    carved(&mut w, v(0.0, (HEAD + EAVE) * 0.5, IN + 0.004), DVec3::X * (hx - 0.02), DVec3::Y * 0.043, DVec3::NEG_Z, SATIN, 0.006);
    strip(&mut w, v(-hp, EAVE - 0.020, IN + 0.004), v(hp, EAVE - 0.020, IN + 0.004), DVec3::NEG_Z, DVec3::Y, &COVE, WOOD);
    let dent = 24;
    for i in 0..dent {
        let x = -hp + (f64::from(i) + 0.5) * PITCH / f64::from(dent);
        w.block(v(x - 0.016, EAVE - 0.012, IN - 0.030), v(x + 0.016, EAVE + 0.008, IN - 0.008), 0.002, GILT);
    }
    // ---- outside ----
    // narrow upright boards below the belt, panels between the lights
    let n = 18;
    for i in 0..n {
        let x = -hp + PITCH * f64::from(i) / f64::from(n);
        w.block(v(x + 0.0004, FLOOR - 0.09, OUT - 0.030), v(x + PITCH / f64::from(n) - 0.0004, SILL - 0.050, OUT - 0.004), 0.0035, LAKE);
    }
    for s in [-1.0, 1.0] {
        let (a, b) = (s * (hp - post), s * hp);
        w.block(v(a.min(b), SILL - 0.050, OUT - 0.045), v(a.max(b), EAVE, OUT - 0.002), 0.002, LAKE);
        w.block(v((a.min(b)).max(-hp + 0.04).min(hp - 0.07), SILL + 0.06, OUT - 0.0025), v((a.min(b)).max(-hp + 0.04).min(hp - 0.07) + 0.030, HEAD - 0.08, OUT - 0.0008), 0.0, GILT);
    }
    let holes = [round_rect(p2(-gx, y0), p2(gx, LIGHT - 0.030), 0.018), arched(ax, ay, HEAD - 0.028, 0.20)];
    let skin = pierced(&[p2(-hx, SILL - 0.050), p2(hx, SILL - 0.050), p2(hx, EAVE), p2(-hx, EAVE)], &holes, 0.0, 0.030);
    w.add(moved(skin, DMat3::IDENTITY, v(0.0, 0.0, OUT - 0.040)), LAKE);
    ring(&mut w, v(0.0, (y0 + LIGHT - 0.030) * 0.5, OUT - 0.010), DVec3::X * (gx + 0.018), DVec3::Y * ((LIGHT - 0.030 - y0) * 0.5 + 0.018), DVec3::Z, &LINE, GILT);
    let edge: Vec<_> = (0..=24).map(|i| { let a = PI * f64::from(i) / 24.0; let p = p2((ax + 0.018) * a.cos(), HEAD - 0.228 + 0.218 * a.sin()); stop(v(p.x, p.y, OUT - 0.010), v(a.cos() * 0.2, a.sin() * ax, 0.0).normalize(), DVec3::Z) }).collect();
    w.add(run(&edge, &LINE.map(|(a, b)| p2(a, b)), false), GILT);
    strip(&mut w, v(-hp, SILL - 0.062, OUT - 0.006), v(hp, SILL - 0.062, OUT - 0.006), DVec3::Z, DVec3::Y, &[(0.0, 0.0), (0.010, 0.0), (0.016, 0.008), (0.030, 0.014), (0.032, 0.022), (0.004, 0.034), (0.0, 0.034)], LAKE);
    strip(&mut w, v(-hp, SILL - 0.076, OUT - 0.005), v(hp, SILL - 0.076, OUT - 0.005), DVec3::Z, DVec3::Y, &[(0.0, 0.0), (0.0025, 0.0), (0.0025, 0.007), (0.0, 0.007)], GILT);
    strip(&mut w, v(-hp, FLOOR - 0.045, OUT - 0.005), v(hp, FLOOR - 0.045, OUT - 0.005), DVec3::Z, DVec3::Y, &[(0.0, 0.0), (0.0025, 0.0), (0.0025, 0.007), (0.0, 0.007)], GILT);
    w
}

/// Post between two windows: flutes, inlay and a head of leaves, standing before the wall.
fn post() -> Works {
    let mut w = Works::default();
    let z = IN - 0.006;
    let at = |p: DVec2| (v(p.x, p.y, z), DVec3::NEG_Z);
    let flute = |p: DVec2| {
        let u = (p.x / 0.0225 + 0.5).rem_euclid(1.0) - 0.5;
        let end = ((p.y - SILL - 0.20) / 0.02).min((LIGHT + 0.13 - p.y) / 0.02).clamp(0.0, 1.0);
        0.016 - if p.x.abs() < 0.056 { 0.0065 * (1.0 - (u * 2.3).powi(2)).max(0.0).sqrt() * end } else { 0.0 }
    };
    w.add(relief(&at, p2(-0.068, SILL + 0.17), p2(0.068, LIGHT + 0.16), 0.0032, 0.001, &flute), POST);
    w.block(v(-0.076, SILL, z - 0.024), v(0.076, SILL + 0.17, z + 0.001), 0.004, POST);
    ring(&mut w, v(0.0, SILL + 0.085, z - 0.024), DVec3::X * 0.050, DVec3::Y * 0.058, DVec3::NEG_Z, &LINE, SATIN);
    let mut c = Cartoon::default();
    c.flower(p2(0.0, SILL + 0.085), 0.036, 8, 0.0, SATIN, SATIN);
    let on = |p: DVec2| (v(p.x, p.y, z - 0.0235), DVec3::NEG_Z);
    w.add(relief(&on, p2(-0.040, SILL + 0.045), p2(0.040, SILL + 0.125), 0.0022, 0.001, &|p| c.height(p, 0.006)), SATIN);
    // head: three rows of leaves curling outwards, under a small slab
    let y = LIGHT + 0.16;
    let top = EAVE - 0.012;
    w.block(v(-0.060, y - 0.004, z - 0.016), v(0.060, top - 0.03, z + 0.001), 0.003, POST);
    for (row, (k, lift)) in [(5, 0.0), (4, 0.055), (3, 0.110)].into_iter().enumerate() {
        for i in 0..k {
            let x = (f64::from(i) - f64::from(k - 1) * 0.5) * 0.030;
            let m = leaf(0.105, 0.040, 0.034);
            let turn = DMat3::from_cols(DVec3::Y, DVec3::NEG_Z, DVec3::NEG_X);
            w.add(moved(m, turn, v(x, y + lift - 0.002, z - 0.016)), if row == 1 { GILT } else { WOOD });
        }
    }
    w.add(lathe(&[p2(0.0, -0.005), p2(0.012, -0.004), p2(0.016, 0.004), p2(0.012, 0.012), p2(0.0, 0.013)], v(0.0, y - 0.010, z - 0.018), 14), GILT);
    w.block(v(-0.082, top - 0.03, z - 0.052), v(0.082, top, z + 0.001), 0.005, WOOD);
    w
}

// ---- roof ----
/// Lower deck from the wall to the clerestory: 0 at the wall, 1 at its side.
fn lower(t: f64) -> DVec2 {
    let a = FRAC_PI_2 * t;
    p2(IN - 0.02 - (IN - 0.02 - DECK) * (1.0 - a.cos()).powf(0.80), EAVE + 0.035 + (DECK_LOW - EAVE - 0.035) * a.sin().powf(0.90))
}
fn upper(z: f64) -> f64 {
    DECK_HIGH + 0.075 * (1.0 - (z / DECK).powi(2))
}

/// Ceiling over one bay on the +Z side, with its two coloured lights in the clerestory.
fn ceiling(seed: u32) -> Works {
    let mut w = Works::default();
    let hp = PITCH * 0.5;
    let low = |p: DVec2| {
        let q = |t: f64| lower(t.clamp(0.0, 1.0));
        let d = (q(p.y + 0.01) - q(p.y - 0.01)).normalize_or_zero();
        let o = q(p.y);
        (v(p.x, o.y, o.x), v(0.0, -d.x.abs(), -d.y.abs()))
    };
    let high = |p: DVec2| (v(p.x, upper(p.y), p.y), v(0.0, -1.0, -0.23 * p.y / DECK));
    w.add(patch(&low, p2(-hp, 0.0), p2(hp, 1.0), [-0.012, 0.0], [1, 18]), CREAM);
    w.add(patch(&high, p2(-hp, 0.0), p2(hp, DECK), [-0.012, 0.0], [1, 10]), CREAM);
    // painted panel with a gilt vine, raised a hair's breadth
    let vine = arabesque(0.50, 0.20);
    let long = 0.86;
    let on = |p: DVec2| { let (o, n) = low(p2(p.x, 0.5 + p.y / long)); (o + n * 0.0002, n) };
    w.add(patch(&on, p2(-hp + 0.085, -0.31), p2(hp - 0.085, 0.31), [-0.001, 0.0035], [1, 72]), SAGE);
    let face = |p: DVec2| { let (o, n) = on(p); (o + n * 0.0035, n) };
    for (a, b) in [((-1.0, -1.0), (1.0, -1.0)), ((1.0, -1.0), (1.0, 1.0)), ((1.0, 1.0), (-1.0, 1.0)), ((-1.0, 1.0), (-1.0, -1.0))] {
        for (x, y, wide) in [(hp - 0.085, 0.31, 0.010), (hp - 0.115, 0.280, 0.004)] {
            let l: Vec<DVec2> = (0..=14).map(|i| p2(a.0, a.1).lerp(p2(b.0, b.1), f64::from(i) / 14.0) * p2(x, y)).collect();
            w.add(came(&face, &l, wide, 0.0030, false), GILT);
        }
    }
    w.add(relief(&face, p2(-hp + 0.13, -0.225), p2(hp - 0.13, 0.225), 0.0030, 0.0012, &|p| { let h = vine.height(p, 0.0045); if h < 0.0002 { -0.0010 } else { h } }), GILT);
    // upper deck: three gilt lines round a panel
    for (z0, z1, m) in [(0.06, DECK - 0.07, 0.085), (0.10, DECK - 0.11, 0.125)] {
        let l = |a: DVec2, b: DVec2| -> Vec<DVec2> { (0..=8).map(|i| a.lerp(b, f64::from(i) / 8.0)).collect() };
        for q in [l(p2(-hp + m, z0), p2(hp - m, z0)), l(p2(hp - m, z0), p2(hp - m, z1)), l(p2(hp - m, z1), p2(-hp + m, z1)), l(p2(-hp + m, z1), p2(-hp + m, z0))] {
            w.add(came(&high, &q, 0.006, 0.0025, false), GILT);
        }
    }
    // clerestory: posts, sashes, coloured glass
    let (y0, y1) = (DECK_LOW, DECK_HIGH);
    w.block(v(-hp, y0 - 0.030, DECK - 0.012), v(hp, y0 + 0.014, DECK + 0.034), 0.004, WOOD);
    strip(&mut w, v(-hp, y0 - 0.034, DECK - 0.010), v(hp, y0 - 0.034, DECK - 0.010), DVec3::NEG_Z, DVec3::Y, &[(0.0, 0.0), (0.010, 0.0), (0.020, 0.012), (0.018, 0.026), (0.026, 0.034), (0.026, 0.044), (0.0, 0.044)], WOOD);
    w.block(v(-hp, y1 - 0.020, DECK - 0.012), v(hp, y1 + 0.020, DECK + 0.034), 0.004, WOOD);
    for s in [-1.0, 1.0] {
        let mid = s * hp * 0.5;
        for x in [mid - hp * 0.5 + 0.018, mid + hp * 0.5 - 0.018] {
            w.block(v(x - 0.018, y0, DECK - 0.010), v(x + 0.018, y1, DECK + 0.032), 0.003, POST);
        }
        let hx = hp * 0.5 - 0.036;
        let glass = |p: DVec2| (v(mid + p.x, p.y, DECK + 0.014), DVec3::NEG_Z);
        let mut b = Bed::new(&glass, 0.4);
        let pane = Cut { joint: 0.002, thick: 0.003, bevel: 0.0, lean: 0.006 };
        let (a0, a1) = (y0 + 0.014, y1 - 0.020);
        let n = 5;
        let mut lead = PieceMesh::default();
        for i in 0..n {
            let (x0, x1) = (-hx + 2.0 * hx * f64::from(i) / f64::from(n), -hx + 2.0 * hx * f64::from(i + 1) / f64::from(n));
            let (m, ym) = ((x0 + x1) * 0.5, (a0 + a1) * 0.5);
            let g = |c: [f32; 3], k: u32| { let q = 0.34 * (0.8 + 0.4 * luck(k + i as u32 * 9, seed + 77) as f32); ware(F::Jewel, c[0] * q, c[1] * q, c[2] * q) };
            let d = [p2(m, a0), p2(x1, ym), p2(m, a1), p2(x0, ym)];
            b.tile(&mut w, &d, pane, g(if i % 2 == 0 { [1.0, 0.62, 0.16] } else { [0.95, 0.14, 0.10] }, 1));
            for (k, (c, q0, q1)) in [(p2(x1, a0), d[0], d[1]), (p2(x1, a1), d[1], d[2]), (p2(x0, a1), d[2], d[3]), (p2(x0, a0), d[3], d[0])].into_iter().enumerate() {
                b.tile(&mut w, &[q0, c, q1], pane, g([0.14, 0.44, 0.36], k as u32 + 2));
            }
            for q in [vec![d[0], d[1], d[2], d[3], d[0]], vec![p2(x1, a0), p2(x1, a1)]] {
                join(&mut lead, &came(&glass, &q, 0.0050, 0.0055, false));
            }
        }
        b.done(&mut w);
        w.add(lead, ware(F::Brass, 0.16, 0.15, 0.13));
    }
    // ---- outside: canvas on boards, painted dark ----
    let roof = ware(F::Plaster, 0.060, 0.030, 0.026);
    let over = |p: DVec2| { let (o, n) = low(p); (o, -n) };
    let _ = over;
    w.add(patch(&low, p2(-hp, 0.0), p2(hp, 0.985), [-0.050, -0.014], [1, 12]), roof);
    w.add(patch(&high, p2(-hp, 0.0), p2(hp, DECK + 0.075), [-0.050, -0.014], [1, 8]), roof);
    w.block(v(-hp, y0 - 0.02, DECK + 0.030), v(hp, y0 + 0.014, DECK + 0.050), 0.004, LAKE);
    w.block(v(-hp, EAVE - 0.010, OUT - 0.085), v(hp, EAVE + 0.040, OUT + 0.020), 0.012, LAKE);
    strip(&mut w, v(-hp, EAVE - 0.030, OUT - 0.004), v(hp, EAVE - 0.030, OUT - 0.004), DVec3::Z, DVec3::Y, &[(0.0, 0.0), (0.006, 0.0), (0.012, 0.010), (0.020, 0.018), (0.020, 0.022), (0.0, 0.022)], GILT);
    w
}

/// Bent rib of the ceiling at a post.
fn rib() -> Works {
    let mut w = Works::default();
    let line: Vec<_> = (0..=20).map(|i| {
        let t = f64::from(i) / 20.0;
        let (a, b) = (lower((t - 0.01).max(0.0)), lower((t + 0.01).min(1.0)));
        let d = (b - a).normalize();
        let o = lower(t);
        stop(v(0.0, o.y, o.x), DVec3::X, v(0.0, -d.x.abs(), -d.y.abs()))
    }).collect();
    let s = [(-0.040, 0.0), (0.040, 0.0), (0.040, 0.010), (0.030, 0.016), (0.026, 0.028), (0.014, 0.034), (-0.014, 0.034), (-0.026, 0.028), (-0.030, 0.016), (-0.040, 0.010)].map(|(x, y)| p2(x, y));
    w.add(run(&line, &s, false), DARK);
    let line: Vec<_> = (0..=12).map(|i| { let z = DECK * f64::from(i) / 12.0; stop(v(0.0, upper(z), z), DVec3::X, v(0.0, -1.0, -0.23 * z / DECK).normalize()) }).collect();
    w.add(run(&line, &s.map(|p| p * p2(1.0, 0.75)), false), DARK);
    w
}

// ---- seats ----
/// A cane cushion `long` along X and `deep` along +Z, its top about y = 0.
fn cushion(long: f64, deep: f64, thick: f64) -> PieceMesh {
    let at = |p: DVec2| (v(p.x, 0.0, p.y), DVec3::Y);
    relief(&at, p2(-long * 0.5, 0.0), p2(long * 0.5, deep), 0.022, thick, &|p| {
        let e = |d: f64| 1.0 - (1.0 - (d / 0.06).clamp(0.0, 1.0)).powi(3);
        0.030 * e(p.x + long * 0.5) * e(long * 0.5 - p.x) * e(p.y) * e(deep - p.y)
    })
}

/// Two seats across the car for the +Z side, looking towards +X; the back is at x = 0.
fn cross_seat() -> Works {
    let mut w = Works::default();
    let (z0, z1) = (0.37, IN - 0.022);
    let (mid, wide) = ((z0 + z1) * 0.5, z1 - z0);
    let y = FLOOR + 0.445;
    let side = DMat3::from_cols(DVec3::Z, DVec3::Y, DVec3::NEG_X);
    let half = wide * 0.5 - 0.022;
    for (z, long) in [(z0 + 0.018 + half * 0.5, half), (z1 - 0.018 - half * 0.5, half)] {
        // seat rises a little to the front, the back leans
        w.add(moved(cushion(long - 0.010, 0.445, 0.075), side * DMat3::from_rotation_x(-0.0) * DMat3::from_diagonal(DVec3::new(1.0, 1.0, -1.0)) * DMat3::IDENTITY, v(0.050, y, z)), CANE);
        let lean = DMat3::from_rotation_z(0.16);
        let up = lean * DMat3::from_cols(DVec3::Z, DVec3::X, DVec3::Y);
        w.add(moved(cushion(long - 0.030, 0.44, 0.030), up, v(0.020, y + 0.075, z)), CANE);
    }
    // mahogany frame of the back with a carved crest
    let lean = |p: DVec3| v(0.010, y + 0.06, 0.0) + DMat3::from_rotation_z(0.16) * p;
    let plate = pierced(&round_rect(p2(z0, 0.0), p2(z1, 0.585), 0.05), &[round_rect(p2(z0 + 0.030, 0.030), p2(mid - 0.012, 0.485), 0.03), round_rect(p2(mid + 0.012, 0.030), p2(z1 - 0.030, 0.485), 0.03)], -0.017, 0.017);
    let up = DMat3::from_rotation_z(0.16) * DMat3::from_cols(DVec3::Z, DVec3::Y, DVec3::NEG_X);
    w.add(moved(plate, up, v(0.010, y + 0.06, 0.0)), WOOD);
    let c = arabesque(wide * 0.5 - 0.06, 0.036);
    let crest = |p: DVec2| (lean(v(0.0165, 0.533 + p.y, mid + p.x)), DMat3::from_rotation_z(0.16) * DVec3::X);
    w.add(relief(&crest, p2(-wide * 0.5 + 0.045, -0.040), p2(wide * 0.5 - 0.045, 0.040), 0.0026, 0.001, &|p| c.height(p, 0.006)), SATIN);
    // brass grip on the corner by the gangway
    let grip: Vec<DVec3> = (0..=14).map(|i| { let a = -0.4 + 2.4 * f64::from(i) / 14.0; lean(v(0.0, 0.565, z0 + 0.075) + v(0.0, 0.060 * a.sin(), -0.085 * a.cos())) }).collect();
    w.add(tube(&grip, 0.011, 12), BRASS);
    // rail under the seat, cast iron stand with scrolls
    w.block(v(0.040, y - 0.095, z0), v(0.500, y - 0.055, z1), 0.006, WOOD);
    w.block(v(0.486, y - 0.090, z0), v(0.508, y - 0.004, z1), 0.008, WOOD);
    for z in [z0 + 0.02, z1 - 0.05] {
        let mut m = tube(&[v(0.08, FLOOR, z), v(0.15, FLOOR + 0.15, z), v(0.10, y - 0.095, z)], 0.013, 8);
        join(&mut m, &tube(&[v(0.46, FLOOR, z), v(0.39, FLOOR + 0.15, z), v(0.45, y - 0.095, z)], 0.013, 8));
        join(&mut m, &tube(&[v(0.15, FLOOR + 0.15, z), v(0.39, FLOOR + 0.15, z)], 0.010, 8));
        for s in [-1.0, 1.0] {
            let l: Vec<DVec3> = (0..=28).map(|i| { let t = f64::from(i) / 28.0; let (r, a) = (0.055 * (1.0 - 0.82 * t), t * 8.5); v(0.27 + s * (0.058 - r * a.cos() * 0.0 - 0.0) + s * r * a.cos(), FLOOR + 0.225 + r * a.sin(), z) }).collect();
            join(&mut m, &tube(&l, 0.0065, 6));
        }
        join(&mut m, &foreplay_polyamour::building_trim::soft_box(v(0.05, FLOOR, z - 0.018), v(0.49, FLOOR + 0.010, z + 0.018), 0.003));
        w.add(m, IRON);
    }
    w
}

/// Bench along the wall over three windows: cushions, carved ends, brass dividers.
fn long_bench(x0: f64, x1: f64) -> Works {
    let mut w = Works::default();
    let y = FLOOR + 0.445;
    let n = ((x1 - x0 - 0.10) / 0.50).round();
    let wide = (x1 - x0 - 0.10) / n;
    let back = IN - 0.026;
    let seat = w.shape(cushion(wide - 0.008, 0.46, 0.075), F::Cane);
    let up = DMat3::from_rotation_x(0.15) * DMat3::from_cols(DVec3::NEG_X, DVec3::NEG_Z, DVec3::Y);
    let rest = w.shape(cushion(wide - 0.012, 0.36, 0.030), F::Cane);
    for i in 0..n as i32 {
        let x = x0 + 0.05 + (f64::from(i) + 0.5) * wide;
        w.put(seat, CANE, v(x, y, back - 0.52), DMat3::IDENTITY);
        w.put(rest, CANE, v(x, y + 0.045, back - 0.075), up);
    }
    w.block(v(x0, y - 0.095, back - 0.52), v(x1, y - 0.070, back), 0.004, WOOD);
    w.block(v(x0, y - 0.100, back - 0.535), v(x1, y - 0.004, back - 0.512), 0.008, WOOD);
    // front below: panels of brass lattice for the heaters
    w.block(v(x0, FLOOR, back - 0.43), v(x1, y - 0.095, back - 0.41), 0.003, DARK);
    for i in 0..3 {
        let l = (x1 - x0) / 3.0;
        let m = v(x0 + l * (f64::from(i) + 0.5), FLOOR + 0.175, back - 0.430);
        ring(&mut w, m, DVec3::X * (l * 0.5 - 0.06), DVec3::Y * 0.105, DVec3::NEG_Z, &BOLT, WOOD);
        let holes: Vec<Vec<DVec2>> = (0..38).flat_map(|i| (0..6).map(move |j| (i, j))).map(|(i, j)| { let c = p2((f64::from(i) - 18.5) * (l - 0.16) / 38.0, (f64::from(j) - 2.5) * 0.032); [(1.0, 0.0), (0.0, 1.0), (-1.0, 0.0), (0.0, -1.0)].iter().map(|(a, b)| c + p2(a * 0.0135, b * 0.0125)).collect() }).collect();
        w.add(moved(pierced(&[p2(-l * 0.5 + 0.07, -0.100), p2(l * 0.5 - 0.07, -0.100), p2(l * 0.5 - 0.07, 0.100), p2(-l * 0.5 + 0.07, 0.100)], &holes, 0.0, 0.003), DMat3::IDENTITY, m - DVec3::Z * 0.0035), BRASS);
    }
    // scrolled arms
    for (x, s) in [(x0, 1.0), (x1, -1.0)] {
        let mut o = vec![p2(0.0, -0.44), p2(0.52, -0.44), p2(0.545, -0.10), p2(0.560, 0.02)];
        o.extend((0..=14).map(|i| { let a = -0.4 + 3.6 * f64::from(i) / 14.0; p2(0.510, 0.115) + DVec2::from_angle(a) * 0.062 }));
        o.extend([p2(0.40, 0.130), p2(0.28, 0.165), p2(0.16, 0.245), p2(0.08, 0.345), p2(0.0, 0.385)]);
        let turn = DMat3::from_cols(DVec3::NEG_Z, DVec3::Y, DVec3::X);
        let m = foreplay_polyamour::building_trim::plate(&o, -0.019, 0.019, 0.006);
        w.add(moved(m, turn, v(x, y, back)), POST);
        for t in [-1.0, 1.0] {
            let b = lathe(&[p2(0.0, 0.0), p2(0.040, 0.0), p2(0.036, 0.006), p2(0.020, 0.008), p2(0.014, 0.014), p2(0.0, 0.016)], DVec3::ZERO, 20);
            w.add(moved(b, DMat3::from_rotation_z(-t * FRAC_PI_2), v(x + t * 0.019, y + 0.115, back - 0.510)), GILT);
        }
        // a brass post from the arm to the rail over it
        w.add(tube(&[v(x, y + 0.17, back - 0.510), v(x, FLOOR + 1.84, 0.785)], 0.0125, 14), BRASS);
        let _ = s;
    }
    w
}

/// Rail with straps over the gangway's side, from `x0` to `x1`.
fn straps(w: &mut Works, x0: f64, x1: f64) {
    let (y, z) = (FLOOR + 1.84, 0.785);
    w.add(tube(&[v(x0, y, z), v(x1, y, z)], 0.0135, 14), BRASS);
    let mut strap = PieceMesh::default();
    let line: Vec<_> = (0..=30).map(|i| {
        // over the rail, down, round the hand and back
        let t = f64::from(i) / 30.0;
        let (z, y) = if t < 0.2 { let a = PI * t / 0.2; (0.017 * a.cos(), 0.017 * a.sin()) } else { let q = (t - 0.2) / 0.8; let a = PI * (q * 2.0 - 1.0); (-0.017 * (1.0 - q) + 0.017 * q - 0.040 * (a.sin()) * if a.cos() < -1.0 { 0.0 } else { 1.0 } * smooth(1.0 - (a / PI).abs()), -0.24 * smooth(1.0 - (a / PI).abs())) };
        (y, z)
    }).collect();
    let n = line.len();
    let stops: Vec<_> = (0..n).map(|i| {
        let (a, b) = (line[(i + n - 1) % n], line[(i + 1) % n]);
        let d = p2(b.1 - a.1, b.0 - a.0).normalize_or_zero().perp();
        stop(v(0.0, line[i].0, line[i].1), DVec3::X, v(0.0, d.y, d.x))
    }).collect();
    join(&mut strap, &run(&stops, &[p2(-0.0125, -0.0016), p2(0.0125, -0.0016), p2(0.0125, 0.0016), p2(-0.0125, 0.0016)], true));
    let strap = w.shape(strap, F::Leather);
    let bracket = w.shape({
        let mut m = tube(&[v(0.0, 0.0, 0.0), v(0.0, 0.10, 0.02), v(0.0, DECK_LOW - y - 0.02, DECK + 0.03 - z)], 0.0075, 10);
        join(&mut m, &lathe(&[p2(0.0, -0.022), p2(0.016, -0.018), p2(0.022, 0.0), p2(0.016, 0.018), p2(0.0, 0.022)], DVec3::ZERO, 14));
        m
    }, F::Brass);
    let k = ((x1 - x0) / PITCH).round() as i32;
    for i in 0..=k {
        w.stand(bracket, BRASS, v(x0 + (x1 - x0) * f64::from(i) / f64::from(k), y, z), 0.0);
    }
    let m = ((x1 - x0) / 0.355).floor() as i32;
    for i in 0..m {
        let x = x0 + (x1 - x0) * (f64::from(i) + 0.5) / f64::from(m);
        if (((x - x0) / (x1 - x0) * f64::from(k)).fract() - 0.5).abs() < 0.46 {
            // no two hang alike
            w.put(strap, HIDE, v(x, y, z), DMat3::from_rotation_x((luck(i as u32, 3) - 0.5) * 0.10) * DMat3::from_rotation_y((luck(i as u32, 4) - 0.5) * 0.5));
        }
    }
}
fn smooth(t: f64) -> f64 {
    let t = t.clamp(0.0, 1.0);
    (t * t * (3.0 - 2.0 * t)).powf(0.75)
}

/// Brass stem with four tulips, from the ceiling at x.
fn electrolier(w: &mut Works, x: f64) {
    let top = upper(0.0);
    let at = v(x, top, 0.0);
    let mut m = lathe(&[p2(0.0, 0.0), p2(0.0, -0.030), p2(0.030, -0.028), p2(0.050, -0.018), p2(0.090, -0.014), p2(0.110, 0.0), p2(0.0, 0.0)].into_iter().rev().collect::<Vec<_>>(), DVec3::ZERO, 32);
    join(&mut m, &lathe(&[p2(0.0, -0.215), p2(0.010, -0.212), p2(0.014, -0.200), p2(0.007, -0.192), p2(0.030, -0.172), p2(0.040, -0.150), p2(0.028, -0.128), p2(0.013, -0.115), p2(0.012, -0.060), p2(0.022, -0.045), p2(0.012, -0.030), p2(0.0, -0.028)], DVec3::ZERO, 28));
    let mut tips = Vec::new();
    for i in 0..4 {
        let turn = DMat3::from_rotation_y(FRAC_PI_2 * f64::from(i) + 0.785);
        let l: Vec<DVec3> = (0..=16).map(|k| { let t = f64::from(k) / 16.0; turn * v(0.02 + 0.150 * t, -0.150 - 0.030 * (PI * t * 1.2).sin() + 0.075 * t * t, 0.0) }).collect();
        join(&mut m, &tube(&l, 0.0058, 10));
        for (t, a, s) in [(0.35, 0.9, 0.060), (0.7, -0.6, 0.045)] {
            join(&mut m, &moved(leaf(s, s * 0.45, s * 0.3), turn * DMat3::from_rotation_z(a), l[(t * 16.0) as usize]));
        }
        tips.push((l[16], turn));
    }
    w.add(moved(m, DMat3::IDENTITY, at), BRASS);
    let small = DMat3::from_diagonal(DVec3::splat(0.80));
    let parts = tulip();
    for (o, turn) in tips {
        for (p, c) in parts.iter().zip([BRASS, OPAL, BULB]) {
            w.add(moved(p.clone(), turn * small, at + o - DVec3::Y * 0.004), c);
        }
    }
    w.lamps.push(crate::works::Lamp { center: at - DVec3::Y * 0.225, half_u: v(0.16, 0.0, 0.0), half_v: v(0.0, 0.0, 0.16), light: Vec3::new(19.0, 14.0, 8.3) });
    w.lamps.push(crate::works::Lamp { center: at - DVec3::Y * 0.105, half_u: v(0.0, 0.0, 0.15), half_v: v(0.15, 0.0, 0.0), light: Vec3::new(6.4, 4.8, 2.8) });
}

// ---- ends ----
/// The end towards `e` (+1 or -1) of the +Z half: bulkhead, closed platform and front.
fn end(w: &mut Works, e: f64) {
    let along = |x: f64| e * x;
    let b = |w: &mut Works, x: [f64; 2], y: [f64; 2], z: [f64; 2], r: f64, c: Coat| {
        let (p, q) = (v(along(x[0]), y[0], z[0]), v(along(x[1]), y[1], z[1]));
        w.block(p.min(q), p.max(q), r, c);
    };
    // the wall beside the last window: a mirror in a carved frame inside, a panel outside
    let (x0, x1) = (SALOON, BULKHEAD);
    let (xm, hx) = (along((x0 + x1) * 0.5), (x1 - x0) * 0.5);
    b(w, [x0, x1], [FLOOR, EAVE], [IN + 0.004, IN + 0.030], 0.0, POST);
    w.block(v(xm - hx * 0.62, SILL + 0.10, IN - 0.004), v(xm + hx * 0.62, LIGHT + 0.12, IN + 0.0035), 0.002, ware(F::Polished, 0.93, 0.93, 0.91));
    ring(w, v(xm, (SILL + LIGHT + 0.22) * 0.5, IN + 0.004), DVec3::X * hx * 0.66, DVec3::Y * ((LIGHT + 0.02 - SILL) * 0.5 + 0.012), DVec3::NEG_Z, &BOLT.map(|(a, b)| (a * 2.2, b * 2.0)), GILT);
    carved(w, v(xm, HEAD - 0.03, IN + 0.004), DVec3::X * hx * 0.80, DVec3::Y * 0.10, DVec3::NEG_Z, WOOD, 0.012);
    carved(w, v(xm, FLOOR + 0.52, IN + 0.004), DVec3::X * hx * 0.80, DVec3::Y * 0.21, DVec3::NEG_Z, WOOD, 0.012);
    b(w, [x0, x1], [FLOOR, FLOOR + 0.17], [IN - 0.020, IN + 0.006], 0.005, WOOD);
    let (xa, xb) = (v(along(x0), EAVE - 0.020, IN + 0.004), v(along(x1), EAVE - 0.020, IN + 0.004));
    strip(w, xa, xb, DVec3::NEG_Z, DVec3::Y, &COVE, WOOD);
    // outside skin from the last window to the doorway and round it
    let skin = |w: &mut Works, x: [f64; 2], y: [f64; 2]| b(w, x, y, [OUT - 0.030, OUT - 0.003], 0.003, LAKE);
    let (d0, d1) = (DOOR - DOOR_WIDE * 0.5, DOOR + DOOR_WIDE * 0.5);
    skin(w, [x0, d0], [FLOOR - 0.09, EAVE]);
    skin(w, [d0, d1], [HEAD + 0.02, EAVE]);
    skin(w, [d1, LENGTH * 0.5 - 0.08], [FLOOR - 0.09, EAVE]);
    skin(w, [d0, d1], [FLOOR - 0.09, FLOOR - 0.012]);
    b(w, [d1, LENGTH * 0.5 - 0.08], [FLOOR, EAVE], [IN - 0.02, OUT - 0.031], 0.0, POST);
    b(w, [d0 - 0.05, d0], [FLOOR, EAVE], [IN - 0.02, IN + 0.02], 0.004, POST);
    b(w, [d0, d1], [HEAD + 0.02, EAVE], [IN - 0.02, OUT - 0.031], 0.0, WOOD);
    ring(w, v(along((x0 + d0) * 0.5), (FLOOR + EAVE) * 0.5 - 0.05, OUT - 0.003), DVec3::X * ((d0 - x0) * 0.5 - 0.06), DVec3::Y * 0.90, DVec3::Z, &LINE.map(|(a, b)| (a * 1.4, b)), GILT);
    let turn = DMat3::IDENTITY;
    w.add(moved(cut("7", 0.20, 0.0015), turn, v(along((x0 + d0) * 0.5), FLOOR + 1.02, OUT - 0.0032)), GILT);
    let vine = arabesque(0.26, 0.10);
    let on = |p: DVec2| (v(along((x0 + d0) * 0.5) + p.x, FLOOR + 0.55 + p.y, OUT - 0.003), DVec3::Z);
    w.add(relief(&on, p2(-0.28, -0.12), p2(0.28, 0.12), 0.0030, 0.0008, &|p| { let h = vine.height(p, 0.0016); if h < 0.0001 { -0.0007 } else { h } }), GILT);
    // brass sill, and a grab rail beside the doorway
    b(w, [d0, d1], [FLOOR - 0.012, FLOOR + 0.006], [IN - 0.04, OUT + 0.055], 0.003, BRASS);
    let gx = along(d0 - 0.06);
    w.add(tube(&[v(gx, FLOOR + 0.72, OUT - 0.004), v(gx, FLOOR + 0.74, OUT + 0.034), v(gx, FLOOR + 1.46, OUT + 0.034), v(gx, FLOOR + 1.48, OUT - 0.004)], 0.0105, 12), BRASS);
    // bulkhead: half a doorway with a carved head and a light of etched glass
    let hx = 0.42;
    let y1 = FLOOR + 1.93;
    let holes = [round_rect(p2(hx + 0.14, SILL + 0.06), p2(IN - 0.12, LIGHT + 0.16), 0.03)];
    let mut o = vec![p2(hx, FLOOR), p2(IN, FLOOR), p2(IN, EAVE + 0.02)];
    o.extend((1..=14).map(|i| { let q = lower(f64::from(i) / 14.0); p2(q.x, q.y) }));
    o.extend([p2(DECK, DECK_HIGH), p2(0.34, upper(0.34)), p2(0.0, upper(0.0)), p2(0.0, y1)]);
    o.extend((1..=10).map(|i| { let a = FRAC_PI_2 * (1.0 - f64::from(i) / 10.0); p2(hx * a.cos(), y1 - 0.16 + 0.16 * a.sin()) }));
    let turn = DMat3::from_cols(DVec3::Z, DVec3::Y, DVec3::NEG_X);
    w.add(moved(pierced(&o, &holes, -0.022, 0.022), turn, v(along(BULKHEAD), 0.0, 0.0)), POST);
    let (m0, m1) = (hx + 0.14, IN - 0.12);
    b(w, [BULKHEAD - 0.003, BULKHEAD + 0.003], [SILL + 0.05, LIGHT + 0.17], [m0 - 0.01, m1 + 0.01], 0.0, GLASS);
    for t in [-1.0, 1.0] {
        let x = along(BULKHEAD) + t * 0.022;
        let out = DVec3::X * t;
        ring(w, v(x, (SILL + LIGHT + 0.22) * 0.5, (m0 + m1) * 0.5), DVec3::Z * ((m1 - m0) * 0.5 + 0.004), DVec3::Y * ((LIGHT + 0.10 - SILL) * 0.5 + 0.004), out, &BOLT, WOOD);
        carved(w, v(x, FLOOR + 0.48, (m0 + m1) * 0.5), DVec3::Z * 0.27, DVec3::Y * 0.24, out, WOOD, 0.014);
        carved(w, v(x, LIGHT + 0.345, (m0 + m1) * 0.5), DVec3::Z * 0.27, DVec3::Y * 0.090, out, SATIN, 0.012);
        // the arch over the way through
        let line: Vec<_> = [stop(v(x, FLOOR, hx + 0.012), DVec3::Z, out)].into_iter().chain((0..=14).map(|i| { let a = FRAC_PI_2 * f64::from(i) / 14.0; stop(v(x, y1 - 0.16 + 0.172 * a.sin(), (hx + 0.012) * a.cos()), v(0.0, a.sin() * 2.0, a.cos()).normalize(), out) })).collect();
        w.add(run(&line, &[p2(-0.012, 0.0), p2(0.060, 0.0), p2(0.060, 0.008), p2(0.046, 0.016), p2(0.030, 0.014), p2(0.018, 0.024), p2(0.0, 0.026), p2(-0.012, 0.014)], false), WOOD);
        carved(w, v(x, y1 + 0.165, 0.29), DVec3::Z * 0.27, DVec3::Y * 0.085, out, SATIN, 0.012);
    }
    // front of the car: half of it, with a window and half a door
    let xe = LENGTH * 0.5 - 0.055;
    let holes = [round_rect(p2(hx + 0.12, SILL + 0.04), p2(OUT - 0.22, LIGHT + 0.20), 0.04)];
    let mut o = vec![p2(hx, FLOOR - 0.09), p2(OUT - 0.02, FLOOR - 0.09), p2(OUT - 0.02, EAVE + 0.02)];
    o.extend((1..=14).map(|i| { let q = lower(f64::from(i) / 14.0); p2(q.x, q.y + 0.03) }));
    o.extend([p2(DECK, DECK_HIGH), p2(0.34, upper(0.34) + 0.02), p2(0.0, upper(0.0) + 0.02), p2(0.0, HEAD), p2(hx, HEAD)]);
    w.add(moved(pierced(&o, &holes, -0.020, 0.020), turn, v(along(xe), 0.0, 0.0)), LAKE);
    b(w, [xe - 0.003, xe + 0.003], [SILL + 0.03, LIGHT + 0.21], [hx + 0.11, OUT - 0.21], 0.0, GLASS);
    let x = along(xe) + e * 0.020;
    let out = DVec3::X * e;
    ring(w, v(x, (SILL + LIGHT + 0.24) * 0.5, (hx + OUT - 0.10) * 0.5), DVec3::Z * ((OUT - 0.34 - hx) * 0.5 + 0.02), DVec3::Y * ((LIGHT + 0.16 - SILL) * 0.5 + 0.02), out, &LINE.map(|(a, b)| (a * 1.4, b)), GILT);
    ring(w, v(x, FLOOR + 0.36, (hx + OUT) * 0.5), DVec3::Z * 0.36, DVec3::Y * 0.30, out, &LINE.map(|(a, b)| (a * 1.4, b)), GILT);
    // the door between cars: the half on this side
    let leafs = pierced(&[p2(0.0, FLOOR), p2(hx + 0.01, FLOOR), p2(hx + 0.01, HEAD + 0.01), p2(0.0, HEAD + 0.01)], &[vec![p2(0.0005, SILL + 0.04), p2(hx - 0.10, SILL + 0.04), p2(hx - 0.10, LIGHT + 0.20), p2(0.0005, LIGHT + 0.20)]], -0.016, 0.016);
    w.add(moved(leafs, turn, v(along(xe - 0.012), 0.0, 0.0)), POST);
    b(w, [xe - 0.014, xe - 0.009], [SILL + 0.03, LIGHT + 0.21], [0.0, hx - 0.09], 0.0, GLASS);
    // inside of the front: boards of its own, framed and carved like the rest of the car
    let inner = if e > 0.0 { [0.0205, 0.0320] } else { [-0.0320, -0.0205] };
    w.add(moved(pierced(&o, &holes, inner[0], inner[1]), turn, v(along(xe), 0.0, 0.0)), POST);
    let (xi, back) = (along(xe - 0.032), DVec3::X * -e);
    let zm = (hx + OUT - 0.10) * 0.5;
    ring(w, v(xi, (SILL + LIGHT + 0.24) * 0.5, zm), DVec3::Z * ((OUT - 0.34 - hx) * 0.5 + 0.004), DVec3::Y * ((LIGHT + 0.16 - SILL) * 0.5 + 0.004), back, &BOLT, WOOD);
    carved(w, v(xi, FLOOR + 0.40, zm), DVec3::Z * 0.28, DVec3::Y * 0.24, back, WOOD, 0.014);
    carved(w, v(xi, LIGHT + 0.345, zm - 0.02), DVec3::Z * 0.26, DVec3::Y * 0.080, back, SATIN, 0.012);
    for (x, out) in [(x, out), (along(xe - 0.028), back)] {
        ring(w, v(x + if out.x * e > 0.0 { -e * 0.016 } else { 0.0 }, FLOOR + 0.42, hx * 0.5), DVec3::Z * (hx * 0.5 - 0.055), DVec3::Y * 0.26, out, &BOLT, WOOD);
    }
    carved(w, v(xi, HEAD + 0.105, 0.215), DVec3::Z * 0.200, DVec3::Y * 0.075, back, SATIN, 0.012);
    // a gilt spray on the panel outside
    let spray = arabesque(0.30, 0.13);
    let on = |p: DVec2| (v(x, FLOOR + 0.36 + p.y, (hx + OUT) * 0.5 + p.x), out);
    w.add(relief(&on, p2(-0.31, -0.14), p2(0.31, 0.14), 0.0030, 0.0008, &|p| { let h = spray.height(p, 0.0016); if h < 0.0001 { -0.0007 } else { h } }), GILT);
    // hood, buffer beam, marker lamp
    b(w, [LENGTH * 0.5 - 0.10, LENGTH * 0.5 + 0.10], [DECK_HIGH + 0.045, DECK_HIGH + 0.085], [0.0, DECK + 0.05], 0.012, LAKE);
    b(w, [LENGTH * 0.5 - 0.12, LENGTH * 0.5 + 0.04], [FLOOR - 0.30, FLOOR - 0.092], [0.0, OUT - 0.12], 0.012, INK);
    let q = v(x, EAVE - 0.06, OUT - 0.17);
    let lamp = moved(lathe(&[p2(0.0, 0.0), p2(0.075, 0.0), p2(0.078, 0.05), p2(0.066, 0.070), p2(0.058, 0.070), p2(0.054, 0.052), p2(0.0, 0.052)], DVec3::ZERO, 28), DMat3::from_rotation_z(-e * FRAC_PI_2), q);
    w.add(lamp, BRASS);
    let lens = moved(lathe(&[p2(0.0, 0.050), p2(0.054, 0.050), p2(0.040, 0.066), p2(0.0, 0.074)], DVec3::ZERO, 24), DMat3::from_rotation_z(-e * FRAC_PI_2), q);
    w.add(lens, if e > 0.0 { ware(F::Lamp, 0.25, 2.4, 1.0) } else { ware(F::Lamp, 2.8, 0.10, 0.05) });
    // ceiling and lamp of the closed platform
    let xs = [BULKHEAD + 0.022, xe - 0.02];
    let low = |p: DVec2| { let o = lower(p.y.clamp(0.0, 1.0)); let d = (lower((p.y + 0.01).min(1.0)) - lower((p.y - 0.01).max(0.0))).normalize_or_zero(); (v(p.x, o.y, o.x), v(0.0, -d.x.abs(), -d.y.abs())) };
    let (lo, hi) = (along(xs[0]).min(along(xs[1])), along(xs[0]).max(along(xs[1])));
    let roof = ware(F::Plaster, 0.060, 0.030, 0.026);
    let high = |p: DVec2| (v(p.x, upper(p.y), p.y), v(0.0, -1.0, -0.23 * p.y / DECK));
    w.add(patch(&low, p2(lo, 0.0), p2(hi, 1.0), [-0.012, 0.0], [1, 14]), CREAM);
    w.add(patch(&high, p2(lo, 0.0), p2(hi, DECK), [-0.012, 0.0], [1, 8]), CREAM);
    let (lo, hi) = (along(SALOON).min(along(LENGTH * 0.5 + 0.02)), along(SALOON).max(along(LENGTH * 0.5 + 0.02)));
    w.add(patch(&low, p2(lo, 0.0), p2(hi, 0.985), [-0.050, -0.014], [1, 12]), roof);
    w.add(patch(&high, p2(lo, 0.0), p2(hi, DECK + 0.075), [-0.050, -0.014], [1, 8]), roof);
    b(w, [SALOON, LENGTH * 0.5], [DECK_LOW - 0.03, DECK_HIGH + 0.02], [DECK - 0.010, DECK + 0.045], 0.004, LAKE);
    b(w, [SALOON, LENGTH * 0.5 + 0.02], [EAVE - 0.010, EAVE + 0.040], [OUT - 0.085, OUT + 0.020], 0.012, LAKE);
    // the saloon's ceiling runs on to the bulkhead
    let (lo, hi) = (along(SALOON).min(along(BULKHEAD - 0.022)), along(SALOON).max(along(BULKHEAD - 0.022)));
    w.add(patch(&low, p2(lo, 0.0), p2(hi, 1.0), [-0.012, 0.0], [1, 14]), CREAM);
    w.add(patch(&high, p2(lo, 0.0), p2(hi, DECK), [-0.012, 0.0], [1, 8]), CREAM);
}

/// The sliding door at +X on the +Z side, shut.
fn door() -> Works {
    let mut w = Works::default();
    let (hx, z) = (DOOR_WIDE * 0.5 + 0.02, IN + 0.052);
    let o = [p2(-hx, FLOOR + 0.008), p2(hx, FLOOR + 0.008), p2(hx, HEAD + 0.04), p2(-hx, HEAD + 0.04)];
    let hole = round_rect(p2(-hx + 0.13, SILL + 0.03), p2(hx - 0.13, LIGHT + 0.24), 0.03);
    w.add(moved(pierced(&o, std::slice::from_ref(&hole), -0.016, 0.016), DMat3::IDENTITY, v(DOOR, 0.0, z)), POST);
    w.block(v(DOOR - hx + 0.12, SILL + 0.02, z - 0.003), v(DOOR + hx - 0.12, LIGHT + 0.25, z + 0.003), 0.0, GLASS);
    let mid = (SILL + LIGHT + 0.27) * 0.5;
    for (s, c) in [(-1.0, WOOD), (1.0, WOOD)] {
        ring(&mut w, v(DOOR, mid, z + s * 0.016), DVec3::X * (hx - 0.126), DVec3::Y * ((LIGHT + 0.21 - SILL) * 0.5 + 0.004), DVec3::Z * s, &BOLT.map(|(a, b)| (a, b * 0.45)), c);
        ring(&mut w, v(DOOR, FLOOR + 0.42, z + s * 0.016), DVec3::X * (hx - 0.13), DVec3::Y * 0.30, DVec3::Z * s, &BOLT.map(|(a, b)| (a, b * 0.45)), c);
    }
    w.block(v(DOOR - hx + 0.03, FLOOR + 0.90, z - 0.024), v(DOOR - hx + 0.075, FLOOR + 1.12, z - 0.015), 0.004, BRASS);
    w
}

/// Everything of the car but its trucks.
#[must_use]
pub fn coach_parts() -> CarParts {
    let mut half = Works::default();
    let mid = |i: usize| (i as f64 - (BAYS as f64 - 1.0) * 0.5) * PITCH;
    for (k, seed) in [3u32, 11].into_iter().enumerate() {
        let at = |i: &usize| i % 2 == k;
        half.many(&window(seed), (0..BAYS).filter(at).map(|i| (v(mid(i), 0.0, 0.0), 0.0)));
        half.many(&ceiling(seed), (0..BAYS).filter(at).map(|i| (v(mid(i), 0.0, 0.0), 0.0)));
    }
    half.many(&post(), (0..=BAYS).map(|i| (v(mid(i) - PITCH * 0.5, 0.0, 0.0), 0.0)));
    half.many(&rib(), (0..=BAYS).map(|i| (v(mid(i) - PITCH * 0.5, 0.0, 0.0), 0.0)));
    // seats across under the two middle windows, benches towards the ends
    let seat = cross_seat();
    let turned = |x: f64, yaw: f64| (v(x, 0.0, 0.0), yaw);
    half.many(&seat, [turned(-PITCH + 0.03, 0.0), turned(0.03, 0.0)]);
    // those that look the other way are drawn mirrored on this side: built for -Z and turned round
    let other = mirrored_x(&seat);
    half.many(&other, [turned(PITCH - 0.03, 0.0), turned(-0.03, 0.0)]);
    let (a, b) = (PITCH + 0.06, SALOON - 0.03);
    let bench = long_bench(a, b);
    half.append(&bench, DVec3::ZERO, 0.0);
    half.append(&long_bench(-b, -a), DVec3::ZERO, 0.0);
    straps(&mut half, a, b);
    straps(&mut half, -b, -a);
    for e in [1.0, -1.0] {
        end(&mut half, e);
    }
    // floor: strips of maple with walnut lines, on boards, on a frame of steel
    let n = 24;
    let l = LENGTH * 0.5 - 0.075;
    for i in 0..n {
        let (z0, z1) = (IN * f64::from(i) / f64::from(n), IN * f64::from(i + 1) / f64::from(n));
        let c = if i == 6 || i == 8 { ware(F::Wood, 0.10, 0.045, 0.020) } else { ware(F::Wood, 0.46, 0.27, 0.115) };
        let cut = [-l, -l * 0.55 + luck(i as u32, 8) * 2.0, 1.2 + luck(i as u32, 9) * 3.0, l];
        for q in cut.windows(2) {
            half.block(v(q[0] + 0.0004, FLOOR - 0.022, z0 + 0.0004), v(q[1] - 0.0004, FLOOR, z1 - 0.0004), 0.0015, c);
        }
    }
    half.block(v(-l, FLOOR - 0.060, 0.0), v(l, FLOOR - 0.022, OUT - 0.032), 0.0, INK);
    half.block(v(-l, FLOOR - 0.26, OUT - 0.17), v(l, FLOOR - 0.061, OUT - 0.09), 0.006, INK);
    half.block(v(-l, FLOOR - 0.24, 0.16), v(l, FLOOR - 0.061, 0.26), 0.006, INK);
    // truss rod with its two posts and turnbuckle
    let rod = [v(-6.6, FLOOR - 0.22, 0.80), v(-1.6, FLOOR - 0.62, 0.80), v(1.6, FLOOR - 0.62, 0.80), v(6.6, FLOOR - 0.22, 0.80)];
    half.add(tube(&rod, 0.016, 10), IRON);
    let nut = lathe(&[p2(0.0, -0.13), p2(0.026, -0.12), p2(0.030, 0.0), p2(0.026, 0.12), p2(0.0, 0.13)], DVec3::ZERO, 6);
    half.add(moved(nut, DMat3::from_rotation_z(FRAC_PI_2), v(0.0, FLOOR - 0.62, 0.80)), IRON);
    // the car's name in gold under the middle lights, shaded black, among scrolls
    let y = FLOOR + 0.22;
    half.add(moved(cut(NAME, 0.215, 0.0010), DMat3::IDENTITY, v(0.006, y - 0.007, OUT - 0.0042)), INK);
    half.add(moved(cut(NAME, 0.215, 0.0018), DMat3::IDENTITY, v(0.0, y, OUT - 0.0042)), GILT);
    for s in [-1.0, 1.0] {
        let d = arabesque(0.95, 0.15);
        let on = |p: DVec2| (v(s * 2.10 + p.x, y + 0.105 + p.y, OUT - 0.0042), DVec3::Z);
        half.add(relief(&on, p2(-0.98, -0.17), p2(0.98, 0.17), 0.0030, 0.0008, &|p| { let h = d.height(p, 0.0018); if h < 0.0001 { -0.0007 } else { h } }), GILT);
    }
    for (x, l) in [(0.0, 3.35), (-4.45, 1.0), (4.45, 1.0)] {
        for (d, k) in [(0.0, 1.5), (0.018, 0.8)] {
            ring(&mut half, v(x, FLOOR + 0.335, OUT - 0.0042), DVec3::X * (l - d), DVec3::Y * (0.30 - d), DVec3::Z, &LINE.map(|(a, b)| (a * k, b)), GILT);
        }
    }
    for x in [-1.6, 1.6] {
        half.block(v(x - 0.05, FLOOR - 0.61, 0.77), v(x + 0.05, FLOOR - 0.24, 0.83), 0.008, IRON);
    }
    let mut body = Works::default();
    body.append(&half, DVec3::ZERO, 0.0);
    body.append(&half, DVec3::ZERO, PI);
    // along the middle: lamps, their roses, a moulded line, the name over the ways through
    for i in 0..5 {
        electrolier(&mut body, (f64::from(i) - 2.0) * PITCH * 1.72);
    }
    for e in [-1.0, 1.0] {
        electrolier(&mut body, e * (DOOR + 0.05));
    }
    body.tidy();
    let mut right = door();
    right.tidy();
    let left = {
        let mut w = Works::default();
        w.append(&mirrored_x(&right), DVec3::ZERO, 0.0);
        w
    };
    // leaves slide towards the middle of the car, into the wall
    CarParts { body, leaves: [left, right], slide: -(DOOR_WIDE - 0.05) }
}

/// The same thing as seen in a mirror across x = 0.
fn mirrored_x(w: &Works) -> Works {
    let mut out = Works::default();
    for (p, c) in w.model.pieces.iter().zip(&w.coats) {
        let mut m = w.model.shapes[p.shape as usize].lods[0].mesh.clone();
        for q in &mut m.vertices {
            let (a, n) = (Vec3::from(q.pos), Vec3::from(q.normal));
            let row = |r: usize, a: Vec3, w: f32| p.m[r][0] * a.x + p.m[r][1] * a.y + p.m[r][2] * a.z + p.m[r][3] * w;
            q.pos = [-row(0, a, 1.0), row(1, a, 1.0), row(2, a, 1.0)];
            q.normal = [-row(0, n, 0.0), row(1, n, 0.0), row(2, n, 0.0)];
        }
        m.indices.chunks_exact_mut(3).for_each(|t| t.swap(1, 2));
        out.add(m, *c);
    }
    out
}

/// The whole car on its trucks, the doors of the +Z and -Z side open by so much.
#[must_use]
pub fn coach(open: [f64; 2]) -> Works {
    let p = coach_parts();
    let mut w = p.body;
    for (yaw, open) in [(0.0, open[0]), (PI, open[1])] {
        let turn = DMat3::from_rotation_y(yaw);
        for (leaf, h) in p.leaves.iter().zip([-1.0, 1.0]) {
            w.append(leaf, turn * v(h * open * p.slide, 0.0, 0.0), yaw);
        }
    }
    let [truck, axle] = truck_parts();
    let mids = [-TRUCKS * 0.5, TRUCKS * 0.5];
    w.set(&truck, mids.map(|x| (v(x, 0.0, 0.0), DMat3::IDENTITY)));
    let half = f64::from(WHEELBASE) * 0.5;
    w.set(&axle, mids.iter().flat_map(|x| [-half, half].map(|a| (v(x + a, WHEEL, 0.0), DMat3::IDENTITY))));
    w
}
