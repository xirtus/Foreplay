// SPDX-License-Identifier: MPL-2.0
//! Harbour buoys: a welded steel float with a lattice tower, a lantern with its sun panels, and the
//! mark on top that says which side to pass. Water is height 0. Sizes are those of a usual two
//! metre harbour buoy, scaled to the island's narrow channel.

use crate::boat::{COAT, Gear, bar, coat, seen, spar};
use crate::jetty::WEED;
use crate::kinds::{GLOW, SIGNAL};
use crate::sculpt::{turned, v2, v3};
use bevy_math::{DQuat, DVec3};
use foreplay_polyamour::building_model::{BuildingModel, Stuff};
use foreplay_polyamour::building_pieces::PieceMesh;
use foreplay_polyamour::handmade_kit::Rng;
use std::f64::consts::TAU;

/// Which side one passes it on: red cans to port and green cones to starboard when coming in, a
/// yellow cross over what one keeps away from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mark {
    Port,
    Starboard,
    Special,
}

const DECK: f64 = 0.52;
const WIDE: f64 = 0.62;
const TOP: f64 = 1.78;

/// A ring or drum about the y axis at `at`.
fn drum(g: &mut Gear, at: DVec3, line: &[[f64; 2]], sides: usize, stuff: Stuff, tint: f32) {
    let line: Vec<_> = line.iter().map(|p| v2(p[0], p[1])).collect();
    let mut m = seen(turned(&line, sides, 0, &|_| 0.0));
    m.vertices.iter_mut().for_each(|v| v.pos = (DVec3::from(v.pos.map(f64::from)) + at).as_vec3().to_array());
    g.put(m, stuff, tint);
}

/// A plate with the outline `p`, `thick` through along `n`.
fn plate(p: &[DVec3], n: DVec3, thick: f64) -> PieceMesh {
    bar(&[p.iter().map(|q| *q - n * thick * 0.5).collect(), p.iter().map(|q| *q + n * thick * 0.5).collect()])
}

/// How far the tower's legs stand from the middle at a height.
fn leg(y: f64) -> f64 {
    0.40 + (0.13 - 0.40) * (y - DECK) / (TOP - DECK)
}

#[must_use]
pub fn buoy(mark: Mark, seed: u64) -> BuildingModel {
    let mut m = BuildingModel::default();
    let mut g = Gear { m: &mut m, r: Rng::new(seed ^ 0xB0E1) };
    let body = coat(match mark { Mark::Port => 3, Mark::Starboard => 7, Mark::Special => 4 });
    let (dark, red_lead) = (coat(6), coat(5));
    // the float: dished ends, a rubbing band, and a skirt with its counterweight in the dark below
    drum(&mut g, DVec3::ZERO, &[[0.30, -0.62], [0.50, -0.55], [0.60, -0.44], [WIDE, -0.32], [WIDE, -0.055]], 40, COAT, red_lead);
    drum(&mut g, DVec3::ZERO, &[[WIDE, -0.055], [WIDE, 0.36], [0.60, 0.44], [0.54, 0.485], [0.44, 0.505], [0.20, DECK]], 40, COAT, body);
    drum(&mut g, DVec3::ZERO, &[[WIDE - 0.01, 0.13], [WIDE + 0.028, 0.14], [WIDE + 0.040, 0.165], [WIDE + 0.040, 0.215], [WIDE + 0.028, 0.24], [WIDE - 0.01, 0.25]], 40, COAT, dark);
    drum(&mut g, DVec3::ZERO, &[[0.12, -1.5], [0.12, -0.60]], 16, COAT, red_lead);
    drum(&mut g, DVec3::ZERO, &[[0.24, -1.62], [0.27, -1.58], [0.27, -1.44], [0.24, -1.40]], 20, COAT, red_lead);
    // weld seams, and weed where the water licks it
    for y in [-0.30, 0.02, 0.355] {
        drum(&mut g, DVec3::ZERO, &[[WIDE - 0.004, y - 0.007], [WIDE + 0.004, y], [WIDE - 0.004, y + 0.007]], 40, COAT, if y < -0.1 { red_lead } else { body });
    }
    let slime: Vec<Vec<DVec3>> = (0..=120)
        .map(|i| {
            let a = TAU * f64::from(i % 120) / 120.0;
            let o = v3(a.cos(), 0.0, a.sin());
            let high = 0.035 + 0.016 * (a * 5.0 + 1.0).sin() * (a * 9.0).cos() + 0.007 * (a * 17.0).sin();
            [(WIDE - 0.004, -0.10), (WIDE + 0.013, -0.09), (WIDE + 0.010, high - 0.03), (WIDE - 0.004, high)].map(|(r, y)| o * r + DVec3::Y * y).to_vec()
        })
        .collect();
    g.put(bar(&slime), Stuff::Timber, WEED);
    // two eyes to lift it by and a hatch with its bolts
    for s in [-1.0, 1.0] {
        let ring: Vec<Vec<DVec3>> = (0..=14)
            .map(|i| { let a = TAU * 0.5 * f64::from(i) / 14.0; let (o, c) = (v3(0.0, a.sin(), a.cos()), v3(s * 0.50, 0.47, 0.0)); (0..8).map(|k| { let b = TAU * f64::from(k) / 8.0; c + o * (0.060 + 0.013 * b.cos()) + DVec3::X * 0.013 * b.sin() }).collect() })
            .collect();
        g.put(bar(&ring), COAT, body);
    }
    drum(&mut g, v3(0.0, DECK - 0.012, 0.0), &[[0.21, 0.0], [0.21, 0.022], [0.20, 0.028], [0.02, 0.030]], 28, COAT, body);
    for i in 0..10 {
        let a = TAU * f64::from(i) / 10.0;
        drum(&mut g, v3(a.cos() * 0.178, DECK + 0.012, a.sin() * 0.178), &[[0.013, 0.0], [0.013, 0.012], [0.009, 0.015]], 6, Stuff::Zinc, 0.0);
    }
    // the tower: four legs, rings and crossed stays between them
    let corner = |k: i32, y: f64| { let a = TAU * (f64::from(k) + 0.5) / 4.0; v3(a.cos(), 0.0, a.sin()) * leg(y) + DVec3::Y * y };
    let floors = [DECK - 0.02, 0.96, 1.38, TOP];
    for k in 0..4 {
        g.put(spar(corner(k, floors[0]), corner(k, TOP), [0.024, 0.020]), COAT, body);
        let foot = corner(k, DECK - 0.012);
        drum(&mut g, foot, &[[0.062, -0.01], [0.062, 0.006], [0.030, 0.012]], 12, COAT, body);
        for (i, w) in floors.windows(2).enumerate() {
            g.put(spar(corner(k, w[1]), corner(k + 1, w[1]), [0.014, 0.014]), COAT, body);
            let (a, b) = if (k + i as i32) % 2 == 0 { (w[0] + 0.03, w[1]) } else { (w[1], w[0] + 0.03) };
            g.put(spar(corner(k, a), corner(k + 1, b), [0.0095, 0.0095]), COAT, body);
        }
    }
    // rungs up one side
    for i in 0..4 {
        let y = 0.70 + 0.26 * f64::from(i);
        let (a, b) = (corner(0, y), corner(1, y));
        g.put(spar(a.lerp(b, 0.02), a.lerp(b, 0.98), [0.011, 0.011]), Stuff::Zinc, 0.0);
    }
    // sheets that echo a ship's radar, corner to corner, inside the tower
    let mid = v3(0.0, 1.13, 0.0);
    let r = 0.165;
    let turn = DQuat::from_rotation_y(0.4 + g.r.pm(0.2)) * DQuat::from_rotation_x(0.6);
    for (a, b) in [(DVec3::X, DVec3::Y), (DVec3::Y, DVec3::Z), (DVec3::Z, DVec3::X)] {
        let p = [a, b, -a, -b].map(|q| mid + turn * q * r * 1.35);
        g.put(plate(&p, turn * a.cross(b), 0.004), Stuff::Zinc, 0.0);
    }
    // the number board
    let (a, b) = (corner(2, 0.99), corner(3, 0.99));
    let out = v3((a.x + b.x) * 0.5, 0.0, (a.z + b.z) * 0.5).normalize();
    let up = DVec3::Y * 0.27 - out * 0.055;
    let (a, b) = (a.lerp(b, 0.12) + out * 0.03, a.lerp(b, 0.88) + out * 0.03);
    g.put(plate(&[a, b, b + up, a + up], out, 0.006), COAT, coat(0));
    // the platform and the lantern
    drum(&mut g, v3(0.0, TOP - 0.01, 0.0), &[[0.20, 0.0], [0.215, 0.006], [0.215, 0.020], [0.20, 0.026], [0.05, 0.027]], 24, COAT, body);
    let lamp = TOP + 0.015;
    drum(&mut g, v3(0.0, lamp, 0.0), &[[0.075, 0.0], [0.080, 0.012], [0.080, 0.055], [0.066, 0.070]], 24, COAT, dark);
    let lens: Vec<[f64; 2]> = (0..=6).flat_map(|i| { let y = 0.070 + 0.095 * f64::from(i) / 6.0; [[0.058, y], [0.0635, y + 0.006]] }).collect();
    drum(&mut g, v3(0.0, lamp, 0.0), &lens, 24, Stuff::Glass, if mark == Mark::Port { SIGNAL } else { GLOW });
    drum(&mut g, v3(0.0, lamp, 0.0), &[[0.070, 0.170], [0.074, 0.180], [0.060, 0.196], [0.012, 0.204]], 24, COAT, dark);
    for i in 0..5 {
        // against gulls
        let a = TAU * f64::from(i) / 5.0;
        let o = v3(a.cos(), 0.0, a.sin());
        g.put(spar(v3(0.0, lamp + 0.198, 0.0) + o * 0.03, v3(0.0, lamp + 0.30, 0.0) + o * 0.085, [0.0022, 0.0012]), Stuff::Zinc, 0.0);
    }
    for i in 0..3 {
        let a = TAU * (f64::from(i) / 3.0 + 0.1);
        let (o, side) = (v3(a.cos(), 0.0, a.sin()), v3(-a.sin(), 0.0, a.cos()));
        let (lo, hi) = (v3(0.0, TOP - 0.20, 0.0) + o * 0.285, v3(0.0, TOP + 0.005, 0.0) + o * 0.20);
        let n = side.cross(hi - lo).normalize();
        let n = if n.dot(o) < 0.0 { -n } else { n };
        let at = |x: f64, y: f64, d: f64| lo.lerp(hi, y) + side * x + n * d;
        g.put(plate(&[at(-0.135, 0.0, 0.0), at(0.135, 0.0, 0.0), at(0.135, 1.0, 0.0), at(-0.135, 1.0, 0.0)], n, 0.018), Stuff::Zinc, 0.0);
        g.put(plate(&[at(-0.123, 0.05, 0.010), at(0.123, 0.05, 0.010), at(0.123, 0.95, 0.010), at(-0.123, 0.95, 0.010)], n, 0.003), Stuff::Glass, 0.0);
    }
    // the mark stands on a pole beside the lantern, over it
    let (foot, high) = (v3(0.13, TOP, 0.0), 2.24);
    g.put(spar(foot, v3(0.13, high, 0.0), [0.014, 0.012]), COAT, body);
    let on = v3(0.13, high, 0.0);
    match mark {
        Mark::Port => drum(&mut g, on, &[[0.135, 0.0], [0.140, 0.006], [0.140, 0.264], [0.135, 0.270]], 28, COAT, body),
        Mark::Starboard => drum(&mut g, on, &[[0.160, 0.0], [0.165, 0.006], [0.160, 0.016], [0.006, 0.300]], 28, COAT, body),
        Mark::Special => {
            for (s, n) in [(1.0, DVec3::Z), (-1.0, DVec3::Z), (1.0, DVec3::X), (-1.0, DVec3::X)] {
                let side = n.cross(DVec3::Y);
                let (d, w) = ((side * s + DVec3::Y) * 0.115, (side * s - DVec3::Y) * 0.026);
                let c = on + DVec3::Y * 0.14 + n * 0.003 * s;
                g.put(plate(&[c - d - w, c - d + w, c + d + w, c + d - w], n, 0.006), COAT, body);
            }
        }
    }
    m
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn buoys_are_whole_and_float_upright() {
        for (mark, seed) in [(Mark::Port, 1), (Mark::Starboard, 2), (Mark::Special, 3)] {
            let m = buoy(mark, seed);
            let (lo, hi) = m.bounds().unwrap();
            assert!(lo.y < -1.5 && (2.4..2.7).contains(&hi.y), "{lo} {hi}");
            assert!(hi.x < 0.75 && lo.x > -0.75, "{lo} {hi}");
            assert!((4_000..40_000).contains(&m.triangles(0)), "{}", m.triangles(0));
            for s in &m.shapes {
                assert!(s.lods[0].mesh.vertices.iter().all(|v| v.pos.iter().chain(&v.normal).all(|x| x.is_finite())));
            }
        }
    }
}
