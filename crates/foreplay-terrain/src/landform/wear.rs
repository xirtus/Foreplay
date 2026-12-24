// SPDX-License-Identifier: MPL-2.0
//! What traffic and rain do to an unpaved road.
//!
//! The line of the wheels, the stone windrows and the trench outside them
//! follow Causeway's first gravel approach. `rough` takes them from a kept road
//! to one that is hard work to drive.

use super::{fractal, smoothstep};
use crate::noise::hash2_unit;

/// The ground a worn road leaves at one place.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Worn {
    pub relief_m: f32,
    /// How far this is from the middle of the nearer wheel rut, outward positive (m). Tyre
    /// prints follow it.
    pub from_wheel_m: f32,
    /// Ground packed by wheels, `0..=1`.
    pub packed: f32,
    /// Bed of a rain channel or pothole, `0..=1`.
    pub washed: f32,
}

/// Where on the road, and how worn it is.
#[derive(Clone, Copy, Debug)]
pub struct WearAt {
    pub along_m: f32,
    pub lateral_m: f32,
    pub half_width_m: f32,
    pub grade: f32,
    /// `0` is freshly graded, `1` is hard to drive.
    pub rough: f32,
    pub seed: u32,
    pub cell_m: f32,
}

/// A line of its own for each side of the road, `-1..=1`.
fn wander(along_m: f32, lateral_m: f32, period: f32, seed: u32) -> f32 {
    let side = if lateral_m < 0.0 { 0.0 } else { 211.0 };
    fractal(along_m, side, period, 3, seed)
}

/// Where the middle of a car runs, off the middle of the road (m). Both its wheels follow, so ruts
/// swerve together. `car` 0 is the usual line, 1 the one drivers take when that is full of water.
fn swerve(at: &WearAt, car: u32) -> f32 {
    let line = |period, n: u32| fractal(at.along_m, 53.0 * car as f32, period, 2, at.seed ^ n);
    let reach = at.half_width_m * at.rough;
    let wide = [0.62, 0.95][car.min(1) as usize];
    (reach * (wide * line(15.0, 0x71) + 0.16 * line(5.2, 0x72)))
        .clamp(-0.42 * at.half_width_m, 0.42 * at.half_width_m)
}

/// Distance from the middle of the nearer wheel rut of `car`, outward positive (m).
fn from_wheel_of(at: &WearAt, car: u32) -> f32 {
    let x = at.lateral_m - swerve(at, car);
    let slack = wander(at.along_m, x, 7.0, at.seed ^ 0x63);
    x.abs() - at.half_width_m * 0.47 - 0.05 * slack
}

/// Distance from the middle of the nearer wheel rut on the usual line, outward positive (m).
pub(super) fn from_wheel(at: &WearAt) -> f32 {
    from_wheel_of(at, 0)
}

/// Ruts, potholes, rain channels, humps and lean of an unpaved road. The same call gives the shape
/// to draw and the shape to drive on.
#[must_use]
pub fn wear(at: WearAt) -> Worn {
    let WearAt {
        along_m: s,
        lateral_m: x,
        half_width_m: half,
        grade,
        rough,
        seed,
        cell_m: cell,
    } = at;
    let away = x.abs();
    let line = |period, n: u32| wander(s, x, period, seed ^ n);
    // A feature narrower than the grid can hold would only alias.
    let fits = |width: f32| 1.0 - smoothstep(0.45, 1.1, cell / width);
    let inside = 1.0 - smoothstep(half * 0.95, half * 1.2, away);

    // Some stretches are beaten to pieces, others lie nearly smooth for a few metres.
    let shaken = 0.22 + 1.1 * smoothstep(-0.30, 0.35, fractal(s, 0.0, 19.0, 2, seed ^ 0x73));

    // The road leans one way and then the other, and heaves under the wheels.
    let lean = 0.13 * rough * fractal(s, 0.0, 23.0, 2, seed ^ 0x61);
    let heave = 0.46 * rough * shaken * fractal(s, x, 4.6, 3, seed ^ 0x62) * fits(1.2);
    let mut relief = x * lean + heave;

    // Wheels wander, and the rut is deepest where the ground stays wet.
    let from_wheel_m = from_wheel(&at);
    let from_wheel = from_wheel_m.abs();
    let rut_width = (0.17 + 0.10 * rough) * (1.0 + 0.45 * rough * line(6.0, 0x74));
    let pressed = |d: f32| (1.0 - smoothstep(rut_width * 0.35, rut_width * 1.5, d)) * fits(0.4);
    // Deep in soft ground, hardly there where the road is stony.
    let soft = (0.50 + 2.3 * line(12.0, 0x64)).clamp(0.05, 1.7);
    let mut rut = pressed(from_wheel);
    let mut depth = rut * (0.02 + 0.20 * rough * soft);
    // Where the usual line got too deep, drivers made a second one beside it.
    let split = rough * smoothstep(-0.05, 0.30, fractal(s, 0.0, 17.0, 2, seed ^ 0x75));
    let second = pressed(from_wheel_of(&at, 1).abs()) * split;
    depth = depth.max(second * 0.15);
    rut = rut.max(second * 0.8);
    relief -= depth;
    // Mud squeezed out beside the rut.
    let lip = 1.0 - smoothstep(0.0, 0.16, (from_wheel - rut_width * 1.7).abs());
    relief += lip * 0.05 * rough * soft * fits(0.4);

    // Loose stone thrown to the edges, with a small trench beyond it.
    let crest = half * (0.90 + 0.10 * line(5.0, 0x65));
    let ridge = 1.0 - smoothstep(0.0, 0.34, (away - crest).abs());
    let stones = (0.04 + 0.07 * (1.0 + line(2.3, 0x66)) + 0.04 * line(0.9, 0x67)).max(0.0);
    relief += ridge * stones * (0.6 + 0.6 * rough) * fits(0.5);
    relief -= 0.03 * (1.0 - smoothstep(0.0, 0.2, (away - half * 1.14).abs())) * fits(0.4);

    let mut washed = 0.0_f32;
    // Potholes: bowls with a small raised rim.
    let hole_step = 2.4;
    let (column, row) = (
        libm::floorf(s / hole_step) as i32,
        libm::floorf(x / hole_step) as i32,
    );
    for i in column - 1..=column + 1 {
        for j in row - 1..=row + 1 {
            let chance = |n: i32| hash2_unit(i * 7 + n, j * 13 - n, seed ^ 0x68);
            if chance(0) > 0.42 * rough {
                continue;
            }
            let centre = [
                (i as f32 + chance(1)) * hole_step,
                (j as f32 + chance(2)) * hole_step,
            ];
            let radius = 0.28 + 0.50 * chance(3);
            // Never quite round.
            let squash = 0.7 + 0.6 * chance(4);
            let d = libm::hypotf((s - centre[0]) * squash, (x - centre[1]) / squash) / radius;
            let bowl = (1.0 - d * d).max(0.0) * fits(radius) * inside;
            relief -= bowl * (0.09 + 0.16 * chance(5));
            washed = washed.max(bowl);
        }
    }
    // Rain runs across the road at a slant and cuts deeper on steep pitches.
    let steep = smoothstep(0.02, 0.14, grade.abs());
    let apart = 15.0 - 5.0 * rough;
    let slot = libm::floorf(s / apart) as i32;
    for i in slot - 1..=slot + 1 {
        let chance = |n: i32| hash2_unit(i, 31 * n, seed ^ 0x69);
        if chance(0) > 0.25 + 0.65 * steep {
            continue;
        }
        let skew = (chance(1) - 0.5) * 2.4;
        let bend = 0.5 * fractal(x, i as f32 * 9.0, 2.6, 2, seed ^ 0x6A);
        let centre = (i as f32 + 0.2 + 0.6 * chance(2)) * apart + skew * x + bend;
        let width = 0.18 + 0.30 * chance(3);
        let cut = 1.0 - smoothstep(width * 0.3, width * 1.6, (s - centre).abs());
        let depth = rough * (0.05 + 0.26 * steep) * (0.5 + chance(4));
        relief -= cut * depth * fits(0.5) * inside;
        washed = washed.max(cut * smoothstep(0.03, 0.2, depth));
    }
    Worn {
        relief_m: relief,
        from_wheel_m,
        packed: (rut * 0.9 + 0.35 * inside * (1.0 - ridge)).min(1.0) * (1.0 - 0.5 * washed),
        washed: washed * 0.8,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_rough_road_shakes_a_car_far_more_than_a_kept_one() {
        // Height change of the wheel line over half a metre, which is what the axle feels.
        let shake = |rough| {
            let at = |s: f32, x: f32| {
                wear(WearAt {
                    along_m: s,
                    lateral_m: x,
                    half_width_m: 2.0,
                    grade: 0.08,
                    rough,
                    seed: 5,
                    cell_m: 0.15,
                })
                .relief_m
            };
            let sum: f32 = (0..800)
                .map(|i| i as f32 * 0.25)
                .map(|s| (at(s + 0.5, 0.98) - at(s, 0.98)).abs())
                .sum();
            sum / 800.0
        };
        let (kept, rough) = (shake(0.0), shake(1.0));
        assert!(kept < 0.01 && rough > 0.03, "{kept} {rough}");
    }
}
