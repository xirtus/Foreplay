// SPDX-License-Identifier: MPL-2.0
//! Two-track tunnel in the flat-roofed manner: a steel frame every five feet with concrete arched
//! between, columns in the middle, cable benches along the walls.

use crate::station::{BENT, COVER, INVERT, ROOF, TUNNEL_WALL};
use crate::works::{Finish as F, Works, coat, extrude, luck, moved};
use bevy_math::{DMat3, DVec2, DVec3, Vec3};
use foreplay_polyamour::building_trim::{lathe, tube};
use foreplay_polyamour::iron_glass::{Rolled, bar};
use std::f64::consts::{FRAC_PI_2, PI};

fn v(x: f64, y: f64, z: f64) -> DVec3 {
    DVec3::new(x, y, z)
}
fn p2(x: f64, y: f64) -> DVec2 {
    DVec2::new(x, y)
}

/// Length of a unit: two steel frames.
pub const UNIT: f64 = BENT * 2.0;
/// Kinds of unit; they follow one another, and the first has the lamps.
pub const UNITS: usize = 4;

/// Straight tunnel from x = 0 to `bents` times five feet.
#[must_use]
pub fn tunnel(bents: usize) -> Works {
    let mut w = Works::default();
    for k in 0..UNITS {
        w.many(&unit(k), (k..bents.div_ceil(2)).step_by(UNITS).map(|i| (v(i as f64 * UNIT, 0.0, 0.0), 0.0)));
    }
    w
}

/// Ten feet of tunnel from x = 0, a little longer than that where solid so that units placed round
/// a bend leave no gap.
#[must_use]
pub fn unit(kind: usize) -> Works {
    let bents = 2;
    let lap = 0.07;
    let mut w = Works::default();
    let long = UNIT;
    let sooty = coat(F::Concrete, 0.13, 0.12, 0.105);
    let steel = coat(F::Rust, 0.10, 0.065, 0.045);
    let joist = Rolled::Joist(0.16, 0.38, 0.016);
    let post = Rolled::Joist(0.16, 0.30, 0.016);
    let beam = w.shape(bar(joist, v(0.0, ROOF + 0.19, -TUNNEL_WALL - 0.3), v(0.0, ROOF + 0.19, TUNNEL_WALL + 0.3), DVec3::Y), F::Rust);
    let side = w.shape(bar(post, v(0.0, INVERT, 0.15), v(0.0, ROOF, 0.15), DVec3::Z), F::Rust);
    let mid = w.shape(bar(Rolled::Joist(0.20, 0.20, 0.018), v(0.0, INVERT, 0.0), v(0.0, ROOF, 0.0), DVec3::Z), F::OldPaint);
    // shallow arch, used for roof and walls
    let arc: Vec<DVec2> = (0..=14).rev().map(|i| {
        let t = f64::from(i) / 7.0 - 1.0;
        p2(t * (BENT * 0.5 + 0.03), 0.04 + 0.17 * (1.0 - t * t).sqrt())
    }).collect();
    let over = w.shape(moved(extrude(&arc, -TUNNEL_WALL - 0.3, TUNNEL_WALL + 0.3), DMat3::from_rotation_y(FRAC_PI_2), DVec3::ZERO), F::Concrete);
    // standing up: the arch's crown points away from the track
    let stand = DMat3::from_cols(DVec3::Y, DVec3::Z, DVec3::X);
    let beside = w.shape(moved(extrude(&arc, INVERT, ROOF + 0.1), stand, DVec3::ZERO), F::Concrete);
    for i in 0..bents {
        let x = i as f64 * BENT;
        w.stand(beam, steel, v(x, 0.0, 0.0), 0.0);
        w.stand(mid, coat(F::OldPaint, 0.16, 0.15, 0.12), v(x, 0.0, 0.0), 0.0);
        w.stand(over, sooty, v(x + BENT * 0.5, ROOF, 0.0), 0.0);
        for (z, yaw) in [(TUNNEL_WALL, 0.0), (-TUNNEL_WALL, PI)] {
            w.stand(side, steel, v(x, 0.0, z), yaw);
            w.stand(beside, sooty, v(x + BENT * 0.5, 0.0, z), yaw);
        }
    }
    for z in [-1.0, 1.0] {
        let (a, b) = (z * (TUNNEL_WALL - 0.62), z * (TUNNEL_WALL + 0.3));
        w.block(v(-lap, INVERT, a.min(b)), v(long + lap, 0.62, a.max(b)), 0.004, coat(F::Concrete, 0.17, 0.16, 0.14));
        // cables on brackets
        for k in 0..4 {
            let y = 1.55 + f64::from(k) * 0.17;
            let line: Vec<DVec3> = (0..=bents * 2).map(|i| {
                let sag = if i % 2 == 1 { 0.022 + 0.02 * luck((i + kind * 4) as u32, k) } else { 0.0 };
                v(i as f64 * BENT * 0.5, y - sag, z * (TUNNEL_WALL - 0.09))
            }).collect();
            w.add(tube(&line, 0.024, 8), coat(F::Rubber, 0.02, 0.02, 0.02));
        }
        if kind == 0 {
            let at = v(0.12, 2.75, z * (TUNNEL_WALL - 0.12));
            w.add(moved(lathe(&[p2(0.0, -0.09), p2(0.032, -0.07), p2(0.036, -0.035), p2(0.018, 0.0), p2(0.018, 0.04)], DVec3::ZERO, 14), DMat3::IDENTITY, at), coat(F::Lamp, 34.0, 23.0, 11.0));
            w.block(at + v(-0.03, 0.03, -0.03), at + v(0.03, 0.10, 0.03), 0.006, steel);
            // the bulb's light, asked for directly: a small patch facing the track
            w.lamps.push(crate::works::Lamp { center: at + v(0.0, -0.05, -z * 0.045), half_u: v(0.05, 0.0, 0.0), half_v: v(0.0, z * 0.05, 0.0), light: Vec3::new(34.0, 23.0, 11.0) });
        }
    }
    w.block(v(-lap, INVERT - 0.45, -TUNNEL_WALL - 0.3), v(long + lap, INVERT, TUNNEL_WALL + 0.3), 0.01, sooty);
    w.block(v(-lap, ROOF + 0.30, -TUNNEL_WALL - 0.3), v(long + lap, COVER, TUNNEL_WALL + 0.3), 0.01, sooty);
    for z in [-TUNNEL_WALL - 0.45, TUNNEL_WALL + 0.25] {
        w.block(v(-lap, INVERT, z), v(long + lap, COVER, z + 0.2), 0.01, sooty);
    }
    w
}

/// [`tunnel`] in the pieces it is built of, for when it is about to be broken.
#[must_use]
pub fn tunnel_whole(bents: usize) -> Works {
    let mut w = tunnel(bents);
    let (l, z) = (bents as f64 * BENT, TUNNEL_WALL);
    crate::solid::dismantle(&mut w, vec![p2(0.0, -z), p2(l, -z), p2(l, z), p2(0.0, z)], INVERT, ROOF - INVERT);
    w
}

/// Signal with three lights on a post, facing -X, showing `on` (0 green, 1 yellow, 2 red).
#[must_use]
pub fn signal(on: usize) -> Works {
    let mut w = Works::default();
    let black = coat(F::OldPaint, 0.02, 0.02, 0.02);
    w.block(v(-0.02, -0.40, -0.12), v(0.16, 0.42, 0.12), 0.012, black);
    for (k, c) in [Vec3::new(0.3, 9.0, 3.4), Vec3::new(9.5, 5.6, 0.3), Vec3::new(10.0, 0.35, 0.15)].into_iter().enumerate() {
        let y = 0.26 - k as f64 * 0.26;
        let turn = DMat3::from_rotation_z(FRAC_PI_2);
        let hood: Vec<DVec3> = (0..=1).map(|i| v(-0.02 - 0.15 * f64::from(i), y, 0.0)).collect();
        w.add(tube(&hood, 0.088, 20), black);
        let lens = if k == on { crate::works::Coat { finish: F::Lamp, color: c } } else { crate::works::Coat { finish: F::Enamel, color: c * 0.012 } };
        w.add(moved(lathe(&[p2(0.080, 0.0), p2(0.05, 0.018), p2(0.0, 0.024)], DVec3::ZERO, 24), turn, v(-0.172, y, 0.0)), lens);
    }
    w.add(tube(&[v(0.08, -0.4, 0.0), v(0.08, -1.7, 0.0)], 0.035, 12), black);
    w
}
