// SPDX-License-Identifier: MPL-2.0
//! Gloved hands closed round a handle, and sleeves, for a first-person view.
//!
//! A hand lies round a stick through the origin along +Y, `x` to the right, `z` away from the
//! palm. That is a mirrored frame, like the view it is made for, so its triangles run the other
//! way round than those of the guns.

use crate::guns::{Bench, LEATHER};
use crate::solid::{lofted, ring, v3};
use bevy_math::DVec3;
use foreplay_polyamour::building_model::{BuildingModel, Stuff};
use std::f64::consts::TAU;

/// Where the wrist of a right hand is.
pub const WRIST: DVec3 = DVec3::new(0.020, -0.014, -0.088);

/// A tube along points with a radius each, eased between them, with a round end.
fn tube(p: &[(DVec3, f64)], flat: f64) -> foreplay_polyamour::building_pieces::PieceMesh {
    let g = |i: isize| p[i.clamp(0, p.len() as isize - 1) as usize];
    let mut line: Vec<(DVec3, f64)> = Vec::new();
    for i in 0..p.len() as isize - 1 {
        let (a, b, c, d) = (g(i - 1), g(i), g(i + 1), g(i + 2));
        for k in 0..5 {
            let t = f64::from(k) / 5.0;
            let mix = |a: DVec3, b: DVec3, c: DVec3, d: DVec3| 0.5 * (2.0 * b + (c - a) * t + (2.0 * a - 5.0 * b + 4.0 * c - d) * t * t + (3.0 * b - a - 3.0 * c + d) * t * t * t);
            line.push((mix(a.0, b.0, c.0, d.0), b.1 + (c.1 - b.1) * t));
        }
    }
    let end = p[p.len() - 1];
    let on = (end.0 - line[line.len() - 1].0).normalize_or(DVec3::Y);
    line.push(end);
    for k in 1..=4 {
        let a = f64::from(k) / 4.0 * 1.45;
        line.push((end.0 + on * end.1 * a.sin(), end.1 * a.cos()));
    }
    let n = line.len();
    let mut side = DVec3::Y;
    let rings: Vec<Vec<DVec3>> = (0..n)
        .map(|i| {
            let d = (line[(i + 1).min(n - 1)].0 - line[i.saturating_sub(1)].0).normalize_or(DVec3::Z);
            side = (side - d * side.dot(d)).normalize_or(side);
            ring(line[i].0, side, d.cross(side), line[i].1, line[i].1 * flat, 2.2, 16)
        })
        .collect();
    lofted(&rings)
}

/// A right hand in a leather glove round a stick of radius `r`; with `trigger` its first finger
/// lies along a trigger.
#[must_use]
pub fn right_hand(r: f64, trigger: bool) -> BuildingModel {
    let mut b = Bench::default();
    let start = -0.62f64;
    // the hand's back, from the wrist to the knuckles
    let reach = r + 0.013;
    let knuckles = v3(start.cos() * reach, 0.0, start.sin() * reach);
    let rings: Vec<Vec<DVec3>> = (0..=16)
        .map(|i| {
            let t = f64::from(i) / 16.0;
            let bow = v3(0.010, 0.0, -0.006) * (t * std::f64::consts::PI).sin();
            let at = WRIST.lerp(knuckles, t) + bow;
            let on = (knuckles - WRIST).with_y(0.0).normalize();
            let out = v3(-on.z, 0.0, on.x);
            let end = if i == 16 { 0.80 } else { 1.0 };
            let tall = (0.0245 + 0.0165 * (t * 1.35).min(1.0).powf(0.8)) * end;
            let thick = (0.0185 - 0.0035 * t) * end;
            ring(at, DVec3::Y, out, tall, thick, 2.7, 26)
        })
        .collect();
    b.put(lofted(&rings), LEATHER);
    // heel of the thumb
    b.put(tube(&[(WRIST + v3(-0.006, 0.010, 0.012), 0.0165), (v3(0.002, 0.012, -r - 0.024), 0.0175), (v3(-0.012, 0.028, -r - 0.012), 0.0145)], 0.9), LEATHER);
    let thumb = r + 0.010;
    b.put(tube(&[(v3(-0.006, 0.022, -r - 0.017), 0.0135), (v3(-thumb * 0.72, 0.037, -thumb * 0.72), 0.0118), (v3(-thumb, 0.043, 0.002), 0.0116), (v3(-thumb * 0.92, 0.043, 0.016), 0.0108), (v3(-thumb * 0.78, 0.041, 0.028), 0.0098)], 0.92), LEATHER);
    for (k, (y, long, thick)) in [(0.0300, 0.083, 0.0098), (0.0098, 0.094, 0.0102), (-0.0108, 0.087, 0.0098), (-0.0300, 0.069, 0.0088)].into_iter().enumerate() {
        let far = r + thick * 0.92;
        // three bones, a little thicker at each joint
        let line: Vec<(DVec3, f64)> = if k == 0 && trigger {
            [(v3(knuckles.x, y - 0.002, knuckles.z), 1.12), (v3(r + 0.011, y + 0.001, 0.006), 1.0), (v3(r + 0.007, y, 0.030), 1.06), (v3(r * 0.62, y - 0.003, 0.046), 0.96), (v3(-0.002, y - 0.005, 0.050), 0.88)].map(|(p, w)| (p, thick * w)).to_vec()
        } else {
            let turn = long / far;
            [(0.0, 1.14), (0.16, 1.0), (0.42, 1.07), (0.58, 0.95), (0.74, 1.0), (0.88, 0.92), (1.0, 0.84)]
                .map(|(t, w)| {
                    let a = start + turn * t;
                    let lie = far + if t < 0.1 { 0.004 } else { 0.0 };
                    (v3(a.cos() * lie, y * (1.0 - 0.06 * t), a.sin() * lie), thick * w)
                })
                .to_vec()
        };
        b.put(tube(&line, 0.96), LEATHER);
        // a pad on the knuckle
        let k = line[0].0;
        let out = k.with_y(0.0).normalize();
        b.put(tube(&[(k + out * 0.0062 - v3(-out.z, 0.0, out.x) * 0.007, 0.0062), (k + out * 0.0072, 0.0080), (k + out * 0.0055 + v3(-out.z, 0.0, out.x) * 0.008, 0.0060)], 0.8), (Stuff::Dark, 0.0));
    }
    // the cuff, with its strap
    let on = (WRIST - knuckles.lerp(WRIST, 0.6)).normalize();
    let side = v3(-on.z, 0.0, on.x).normalize();
    let round = |d: f64, w: f64| ring(WRIST + on * d, DVec3::Y, side, 0.0275 * w, 0.0235 * w, 2.3, 26);
    b.put(lofted(&[round(-0.012, 0.93), round(-0.004, 1.02), round(0.012, 1.10), round(0.030, 1.20), round(0.034, 1.22), round(0.036, 1.18)]), LEATHER);
    b.put(lofted(&[round(-0.006, 1.02), round(-0.005, 1.08), round(0.009, 1.15), round(0.010, 1.08)]), (Stuff::Dark, 0.0));
    b.finish()
}

/// A sleeve from the origin to `long` along +Z, in folds that crowd towards its end.
#[must_use]
pub fn sleeve(long: f64) -> BuildingModel {
    let mut b = Bench::default();
    let (n, sides) = (72, 30);
    let rings: Vec<Vec<DVec3>> = (0..=n)
        .map(|i| {
            let t = f64::from(i) / f64::from(n);
            (0..sides)
                .map(|k| {
                    let a = TAU * f64::from(k) / f64::from(sides);
                    let crowd = 0.35 + 0.65 * t * t;
                    let fold = (t * 46.0 + 1.9 * (a + 0.6).sin() + 1.1 * (2.0 * a + t * 9.0).cos()).sin();
                    let slack = (3.0 * a + 5.0 * t).sin() * 0.0016;
                    let r = 0.052 - 0.012 * t + slack + 0.0026 * crowd * fold + 0.0012 * (t * 97.0 + 3.0 * a.cos()).sin() * crowd;
                    v3(a.cos() * r, a.sin() * r * 0.94, t * long)
                })
                .collect()
        })
        .collect();
    b.put(lofted(&rings), (Stuff::Cloth, 1.0));
    let hem = |z: f64, r: f64| ring(v3(0.0, 0.0, long + z), DVec3::X, DVec3::Y, r, r * 0.95, 2.0, 30);
    b.put(lofted(&[hem(-0.026, 0.0400), hem(-0.024, 0.0425), hem(-0.002, 0.0425), hem(0.0, 0.0405)]), (Stuff::Cloth, 1.0));
    b.finish()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_hand_closes_round_the_stick() {
        for (r, trigger) in [(0.019, true), (0.030, false), (0.0175, false)] {
            let m = right_hand(r, trigger);
            let all: Vec<DVec3> = m.pieces.iter().flat_map(|q| m.shapes[q.shape as usize].lods[0].mesh.vertices.iter().map(move |v| DVec3::from(q.m.map(|r| f64::from(r[0] * v.pos[0] + r[1] * v.pos[1] + r[2] * v.pos[2] + r[3]))))).collect();
            assert!(all.iter().all(|p| p.is_finite()));
            let inside = all.iter().filter(|p| p.x.hypot(p.z) < r * 0.80 && p.y.abs() < 0.03).count();
            assert!(inside * 50 < all.len(), "{r}: {inside} of {}", all.len());
            // there are fingers before it and a thumb on the left
            assert!(all.iter().any(|p| p.z > r && p.y < 0.0) && all.iter().any(|p| p.x < -r));
            assert!(all.iter().all(|p| p.length() < 0.15));
            println!("{} triangles", m.triangles(0));
        }
        assert!(sleeve(0.8).triangles(0) < 6_000);
    }
}
