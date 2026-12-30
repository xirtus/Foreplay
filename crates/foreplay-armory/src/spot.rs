// SPDX-License-Identifier: MPL-2.0
//! What skaters bring to a square: a cast ledge with steel edges, a flat bar and a plywood kicker.
//! Metres, about the middle of its foot, +Y up, ridden towards +Z.

use crate::drone::tube;
use crate::guns::{BRIGHT, Bench, Look, STEEL};
use crate::solid::{Way, block, lofted, milled, ring, soft, turned, v2, v3};
use bevy_math::{DVec2, DVec3};
use foreplay_polyamour::building_model::{BuildingModel, Stuff};

const CAST: Look = (Stuff::Concrete, 0.0);
const YELLOW: Look = (Stuff::WroughtIron, 1.0);
/// Painted plywood and the bare layers of its edges, grain along the run.
const PAINTED: Look = (Stuff::Slate, 1.0);
const PLIES: [Look; 2] = [(Stuff::Bark, 1.0), (Stuff::Bark, 0.0)];

fn bolt(b: &mut Bench, at: DVec3, up: DVec3, r: f64) {
    b.put(turned(&[[-0.001, r * 1.7], [r * 0.25, r * 1.7], [r * 0.25, r * 1.1], [r * 1.0, r * 1.0], [r * 1.15, r * 0.7], [r * 1.15, 0.0]], at, up, 12), STEEL);
}

/// Three castings end to end, `wide` by `long` by `high`, with an angle of steel let into both edges.
#[must_use]
pub fn ledge(wide: f64, long: f64, high: f64) -> BuildingModel {
    let mut b = Bench::default();
    let w = wide * 0.5;
    let third = long / 3.0;
    for k in 0..3 {
        let z = -long * 0.5 + third * f64::from(k);
        let (lo, hi) = (z + if k > 0 { 0.003 } else { 0.0 }, z + third - if k < 2 { 0.003 } else { 0.0 });
        // the foot stands back, and is cut out so that a fork can lift it
        b.put(milled(&[v2(-w, 0.055), v2(w, 0.055), v2(w, high - 0.052), v2(w - 0.007, high - 0.052), v2(w - 0.007, high - 0.007), v2(w - 0.052, high - 0.007), v2(w - 0.052, high), v2(-w + 0.052, high), v2(-w + 0.052, high - 0.007), v2(-w + 0.007, high - 0.007), v2(-w + 0.007, high - 0.052), v2(-w, high - 0.052)], Way::Along, lo, hi, 0.0), CAST);
        for (a, c) in [(lo + 0.05, lo + 0.62), (hi - 0.62, hi - 0.05)] {
            b.put(block(v3(-w + 0.030, -0.06, a), v3(w - 0.030, 0.056, c), 0.0), CAST);
        }
        for s in [-1.0, 1.0] {
            // the angle, 5 cm on either side, 6 mm thick, rounded where trucks run over it
            let r = 0.004;
            let line: Vec<DVec2> = [[w - 0.050, high + 0.0015], [w - r, high + 0.0015], [w - r * 0.3, high + 0.0015 - r * 0.3], [w, high - r], [w, high - 0.050], [w - 0.0075, high - 0.050], [w - 0.0075, high - 0.0075], [w - 0.050, high - 0.0075]].iter().map(|p| v2(p[0] * s, p[1])).collect();
            let line = if s > 0.0 { line.into_iter().rev().collect() } else { line };
            b.put(milled(&line, Way::Along, lo + 0.001, hi - 0.001, 0.0), BRIGHT);
            // screws sunk in its side
            for t in [0.12, 0.5, 0.88] {
                b.put(turned(&[[-0.001, 0.0075], [0.0012, 0.0070], [0.0014, 0.0035], [0.0004, 0.0030], [0.0004, 0.0]], v3(s * w, high - 0.028, lo + (hi - lo) * t), DVec3::X * s, 14), STEEL);
            }
            // the holes of the form's ties
            for t in [0.25, 0.75] {
                b.put(turned(&[[-0.002, 0.015], [0.0006, 0.014], [0.0006, 0.0]], v3(s * w, high * 0.45, lo + (hi - lo) * t), DVec3::X * s, 16), (Stuff::Dark, 0.0));
            }
        }
    }
    b.finish()
}

/// A round bar whose top is at `high`, on two legs with feet.
#[must_use]
pub fn flat_bar(long: f64, high: f64, r: f64) -> BuildingModel {
    let mut b = Bench::default();
    let (l, y) = (long * 0.5, high - r);
    b.put(turned(&[[-l, 0.0], [-l, r - 0.003], [-l + 0.003, r], [-l + 0.10, r], [0.0, r], [l - 0.10, r], [l - 0.003, r], [l, r - 0.003], [l, 0.0]], v3(0.0, y, 0.0), DVec3::Z, 28), YELLOW);
    for z in [-l + 0.4, 0.0, l - 0.4] {
        // rings between its ends, or the shade of foot and bar would run over all of it
        let post: Vec<_> = [0.008, 0.030, 0.110, 0.150, high * 0.6, y - r - 0.045, y - r - 0.012, y - r * 0.6].iter().map(|h| ring(v3(0.0, *h, z), DVec3::Z, DVec3::X, 0.020, 0.020, 8.0, 20)).collect();
        b.put(lofted(&post), YELLOW);
        // weld at the bar, gussets and plate at the foot
        b.put(turned(&[[-0.006, 0.034], [0.0, 0.031], [0.008, 0.026], [0.010, 0.0]], v3(0.0, y - r - 0.004, z), DVec3::Y, 16), STEEL);
        let foot = soft(&[[-0.26, z - 0.050], [0.26, z - 0.050], [0.26, z + 0.050], [-0.26, z + 0.050]], 0.022);
        b.put(milled(&foot, Way::Up, 0.0, 0.008, 0.0015), YELLOW);
        for s in [-1.0, 1.0] {
            let rib = [v2(s * 0.019, 0.007), v2(s * 0.130, 0.007), v2(s * 0.130, 0.014), v2(s * 0.026, 0.105), v2(s * 0.019, 0.105)];
            let rib: Vec<DVec2> = if s > 0.0 { rib.to_vec() } else { rib.into_iter().rev().collect() };
            b.put(milled(&rib, Way::Along, z - 0.003, z + 0.003, 0.0), YELLOW);
            bolt(&mut b, v3(s * 0.215, 0.008, z), DVec3::Y, 0.009);
        }
    }
    b.finish()
}

/// A curved jump: its foot at the origin, curving up along +Z with radius `r` through `angle`.
#[must_use]
pub fn kicker(r: f64, angle: f64, half_wide: f64) -> BuildingModel {
    let mut b = Bench::default();
    let n = 14;
    // a point `off` below the ridden face
    let face = |k: usize, off: f64| { let a = angle * k as f64 / n as f64; v2((r + off) * a.sin(), r - (r + off) * a.cos()) };
    let across = |line: &[DVec2], lo: f64, hi: f64| milled(&line.iter().map(|p| v2(p.x, p.y)).collect::<Vec<_>>(), Way::Across, lo, hi, 0.0);
    let (end, w) = (face(n, 0.0), half_wide);
    // the sheet, bent over the ribs: paint, and five layers that show at its edges
    let sheet = |top: f64, low: f64| (1..=n).map(|k| face(k, top)).chain((1..=n).rev().map(|k| face(k, low))).collect::<Vec<_>>();
    b.put(across(&sheet(0.0, 0.0012), -w, w), PAINTED);
    for k in 0..5 {
        let t = 0.0012 + 0.0032 * k as f64;
        let j = if k % 2 == 0 { 0.0 } else { 0.0008 };
        b.put(across(&sheet(t, t + 0.0032), -w + j, w - j), PLIES[k % 2]);
    }
    // three ribs sawn to the curve
    for x in [-w + 0.004, -0.009, w - 0.022] {
        let mut line: Vec<DVec2> = (2..=n).map(|k| face(k, 0.0174)).filter(|p| p.y > 0.004).collect();
        line.push(v2(end.x + 0.004, 0.0));
        line.push(v2(line[0].x, 0.0));
        b.put(across(&line, x, x + 0.018), PLIES[0]);
    }
    // battens between them, seen from behind
    for k in [5, 9, n] {
        let p = face(k, 0.0174);
        b.put(block(v3(-w + 0.022, p.y - 0.090, p.x - 0.040), v3(w - 0.022, p.y - 0.010, p.x - 0.004), 0.002), (Stuff::Bark, 0.0));
    }
    b.put(block(v3(-w + 0.022, 0.0, end.x - 0.040), v3(w - 0.022, 0.070, end.x - 0.004), 0.002), (Stuff::Bark, 0.0));
    // a thin steel tongue down to the ground
    let tongue = [v2(-0.055, -0.003), v2(-0.055, 0.0005), v2(face(2, -0.0022).x, face(2, -0.0022).y), v2(face(2, 0.0).x, face(2, 0.0).y)];
    b.put(across(&tongue, -w + 0.005, w - 0.005), BRIGHT);
    // the lip: a tube, let into the edge
    let y = end.y - 0.013;
    b.put(tube(&[v3(-w - 0.004, y, end.x + 0.006), v3(w + 0.004, y, end.x + 0.006)], 1, 0.0150, 18), BRIGHT);
    let lean = |k: usize| { let a = angle * k as f64 / n as f64; v3(0.0, a.cos(), -a.sin()) };
    for k in [4, 7, 10, 13] {
        for x in [-w + 0.013, 0.0, w - 0.013] {
            let p = face(k, 0.0);
            b.put(turned(&[[-0.001, 0.0045], [0.0006, 0.0040], [0.0006, 0.0]], v3(x, p.y, p.x), lean(k), 10), STEEL);
        }
    }
    b.finish()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn what_wheels_and_trucks_touch_is_where_they_look_for_it() {
        for (m, high, long) in [(ledge(0.5, 6.4, 0.42), 0.42, 6.4), (flat_bar(6.0, 0.41, 0.03), 0.41, 6.0), (kicker(2.6, 0.5, 0.65), 2.6 * (1.0 - 0.5_f64.cos()), 0.0)] {
            let (mut lo, mut hi) = (DVec3::MAX, DVec3::MIN);
            for q in &m.pieces {
                for v in &m.shapes[q.shape as usize].lods[0].mesh.vertices {
                    let p = DVec3::from(q.m.map(|r| f64::from(r[0] * v.pos[0] + r[1] * v.pos[1] + r[2] * v.pos[2] + r[3])));
                    (lo, hi) = (lo.min(p), hi.max(p));
                }
            }
            println!("{lo:.3} to {hi:.3}");
            assert!((hi.y - high).abs() < 0.004, "{hi} for {high}");
            assert!(long == 0.0 || (hi.z - lo.z - long).abs() < 0.001);
        }
    }
}
