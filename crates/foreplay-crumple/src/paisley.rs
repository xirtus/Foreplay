// SPDX-License-Identifier: MPL-2.0
//! Paisley: a long-nosed fastback of 1970. Two nostrils in a soft painted beak, round lamps at
//! the corners, two scoops on the hood, hips over the rear wheels and a lip across the tail.

use crate::chassis::Coupe;
use crate::hardtop::{Cabin, Cut};
use crate::kit::{Bench, Car, Drives, Finish, Piece, Trim, Tyre, boxed, turned};
use crate::rig::Fix;
use crate::shape::{Curve, Mesh, ease};
use crate::tailor::*;
use crate::works::{bead, beam, cast_wheel, glide, rim_of, smooth_max};
use bevy_math::{Vec2, Vec3};
use std::f32::consts::TAU;

pub const CAR: Car = Car {
    name: "paisley",
    trim: Trim { paint: [0.720, 0.085, 0.010], second: [0.02, 0.10, 0.30], metal: 0.10, seats: [0.045, 0.045, 0.048], carpet: [0.035, 0.035, 0.036] },
    weighs: 1620.0,
    drives: Drives { low: true, top_speed: 56.0, to_sixty: 6.2, grip: 0.86, front_drive: 0.0, redline_rpm: 5500.0, drag_area: 0.88, spring: 28_000.0 },
    make,
};

const FORM: Form = Form { skin: body, axle: 0.985, rear: 3.728, tail: 4.860 };
pub(crate) const TYRE: Tyre = Tyre { r: 0.338, wide: 0.222, bead: 0.1955, hub: 0.329, blocks: false };

fn c(x: f32, y: f32, z: f32) -> Vec3 { FORM.c(x, y, z) }
fn r(p: Vec3) -> Vec3 { FORM.r(p) }

fn sweep(y: f32) -> f32 {
    // a rounded prow between the nostrils, which lie back to the lamps; then the corner
    glide(&[[0.0, -0.014], [0.035, -0.008], [0.075, 0.010], [0.30, 0.044], [0.50, 0.088], [0.60, 0.118], [0.70, 0.142], [0.80, 0.188], [0.90, 0.285]], y)
}
fn nose(y: f32, z: f32) -> f32 {
    let mid = glide(&[[0.17, 0.420], [0.22, 0.300], [0.27, 0.215], [0.33, 0.130], [0.40, 0.066], [0.47, 0.022], [0.55, 0.002], [0.62, 0.000], [0.68, 0.014], [0.715, 0.040], [0.745, 0.095], [0.775, 0.185], [0.810, 0.280], [0.860, 0.400], [0.950, 0.600]], z);
    let low = ease(0.44, 0.34, z);
    mid + sweep(y) * (1.0 - 0.45 * low) + 0.05 * low * (y / 0.9).powi(4)
}
fn tail(y: f32, z: f32) -> f32 {
    glide(&[[0.28, 4.48], [0.38, 4.660], [0.46, 4.745], [0.56, 4.795], [0.66, 4.808], [0.78, 4.810], [0.86, 4.800], [0.905, 4.775], [0.935, 4.700]], z) - 0.190 * (y / 0.93).abs().powf(3.0)
}
fn shoulder(x: f32) -> f32 {
    glide(&[[0.10, 0.735], [0.25, 0.780], [0.45, 0.822], [0.70, 0.858], [0.95, 0.878], [1.30, 0.892], [1.70, 0.900], [2.30, 0.902], [2.80, 0.914], [3.10, 0.934], [3.45, 0.956], [3.75, 0.960], [4.10, 0.945], [4.45, 0.918], [4.80, 0.895]], x)
}
fn deck(x: f32, y: f32) -> f32 {
    let ridge = 0.026 * ease(0.52, 0.30, y) * ease(0.10, 0.50, x) * ease(1.55, 1.25, x);
    shoulder(x) + ridge - 0.012 * ease(0.92, 0.60, y) * ease(0.2, 0.5, x) * ease(1.6, 1.3, x) - 0.014 * ease(3.4, 3.8, x) * ease(0.80, 0.5, y)
}
fn flank(x: f32, z: f32) -> f32 {
    let plan = glide(&[[0.05, 0.780], [0.25, 0.835], [0.50, 0.878], [0.95, 0.915], [1.35, 0.908], [1.80, 0.894], [2.40, 0.890], [2.90, 0.902], [3.35, 0.923], [3.75, 0.930], [4.15, 0.915], [4.50, 0.880], [4.80, 0.835]], x);
    let fall = glide(&[[0.14, -0.120], [0.20, -0.084], [0.30, -0.048], [0.42, -0.018], [0.55, 0.0], [0.64, 0.002], [0.72, -0.008], [0.80, -0.034], [0.87, -0.076], [0.93, -0.130], [1.00, -0.210]], z);
    let lip = |a: f32, h: f32, k: f32| { let d = Vec2::new(x - a, z - 0.30).length(); k * ease(h + 0.17, h + 0.01, d) };
    plan + fall + lip(FORM.axle, 0.375, 0.016).max(lip(FORM.rear, 0.385, 0.020))
}
fn cabin(x: f32, y: f32, z: f32) -> f32 {
    let k = (y / 0.70).abs();
    let screen = (z - 0.905 - (x - 1.560 - 0.170 * k.powf(2.2)) * 0.555) * 0.87;
    let line = glide(&[[2.10, 1.205], [2.25, 1.246], [2.45, 1.271], [2.65, 1.280], [2.85, 1.274], [3.05, 1.250], [3.30, 1.196], [3.55, 1.122], [3.80, 1.034], [4.02, 0.945], [4.2, 0.865]], x);
    let over = (z - line + 0.036 * k.powf(2.6)) * 0.94;
    let side = (y - 0.782 + (z - 0.92) * 0.555 + 0.045 * ((z - 1.06) / 0.2).powi(2) - 0.050 * ease(3.0, 3.9, x)) * 0.88;
    smooth_max(smooth_max(over, screen, 0.024), side, 0.060)
}
fn body(q: Vec3) -> f32 {
    let ends = (nose(q.y, q.z) - q.x).max(q.x - tail(q.y, q.z)) * 0.80;
    let shell = smooth_max(q.y - flank(q.x, q.z), (q.z - deck(q.x, q.y)) * 0.97, 0.062);
    let shell = smooth_max(shell, ends, 0.030);
    if q.z < 0.75 || q.x < 1.35 || q.x > 4.4 { shell } else { smin(shell, cabin(q.x, q.y, q.z), 0.034) }
}

fn arch(q: Vec3) -> f32 {
    if q.y < 0.60 { return 0.3; }
    square(q.x, q.z, [0.603, -0.40], [1.367, 0.674], 0.376).min(square(q.x, q.z, [3.350, -0.40], [4.106, 0.690], 0.374))
}
fn low(x: f32) -> f32 {
    glide(&[[0.0, 0.235], [0.40, 0.225], [0.65, 0.222], [1.36, 0.190], [2.2, 0.196], [3.35, 0.212], [4.10, 0.312], [4.45, 0.352], [4.9, 0.385]], x)
}
fn front(q: Vec3) -> f32 {
    if q.x > 0.8 { return 1.0; }
    (q.x - 0.205 - 0.130 * ease(0.40, 0.90, q.y)).max(q.z - 0.86)
}
fn stern(q: Vec3) -> f32 {
    if q.x < 4.2 { return 1.0; }
    4.690 - 0.190 * (q.y / 0.93).abs().powf(3.0) - q.x
}
fn hood(q: Vec3) -> f32 {
    if q.z < 0.60 || q.x > 1.9 { return 1.0; }
    (0.205 + 0.130 * ease(0.40, 0.90, q.y) - q.x).max(q.x - 1.445 - 0.160 * (q.y / 0.72).powi(2)).max(q.y - 0.735 + 0.012 * q.x)
}
fn scuttle(q: Vec3) -> f32 {
    if q.z < 0.60 || q.x > 2.2 { return 1.0; }
    (1.445 + 0.160 * (q.y / 0.72).powi(2) - q.x).max(q.y - 0.714).max(q.x - 1.84)
}
fn door(q: Vec3) -> f32 {
    if q.y < 0.55 { return 1.0; }
    poly(q.x, q.z, &[[1.700, 0.278], [1.660, 0.50], [1.640, 0.80], [1.660, 0.916], [3.000, 0.928], [3.085, 0.900], [3.090, 0.700], [3.020, 0.450], [2.950, 0.278]], 0.012)
}
fn sill(q: Vec3) -> f32 {
    if q.y < 0.55 { return 1.0; }
    (1.690 - q.x).max(q.x - 2.958).max(q.z - 0.380)
}
fn roof(q: Vec3) -> f32 {
    if q.x < 1.70 || q.x > 4.1 { return 0.3; }
    // the leaded joint runs across the pillar behind the glass
    let line = glide(&[[1.70, 0.916], [3.00, 0.928], [3.12, 0.965], [3.25, 1.030], [3.50, 1.045], [3.75, 1.020], [4.10, 0.995]], q.x);
    (line - q.z).min((q.x - 3.905).max(q.y - 0.55).max(0.93 - q.z))
}
fn shelf(q: Vec3) -> f32 {
    if q.x < 3.6 || q.x > 4.3 || q.z < 0.8 { return 1.0; }
    square(q.x, q.y, [3.780, -0.7], [4.060, 0.655], 0.004).max(-roof(q) + 0.001)
}
fn boot(q: Vec3) -> f32 {
    if q.x < 3.9 || q.z < 0.8 { return 1.0; }
    poly(q.x, q.y, &[[4.060, -0.1], [4.060, 0.655], [4.500, 0.690], [4.625, 0.655], [4.686, 0.30], [4.688, -0.1]], 0.012)
}
fn screen(q: Vec3) -> f32 {
    if q.z < 0.86 || q.x > 2.6 || q.x < 1.4 { return 1.0; }
    poly(q.x - 0.170 * (q.y / 0.70).abs().powf(2.2), q.y, &[[1.600, -0.1], [1.600, 0.710], [2.120, 0.560], [2.120, -0.1]], 0.040)
}
fn rear(q: Vec3) -> f32 {
    if q.z < 0.90 || q.x < 2.9 { return 1.0; }
    // it wraps a little round the corners
    poly(q.x + 0.05 * (q.y / 0.6).powi(2), q.y, &[[3.210, -0.1], [3.210, 0.520], [3.850, 0.640], [3.850, -0.1]], 0.060)
}
fn glass(q: Vec3) -> f32 {
    if q.y < 0.40 || q.z < 0.8 { return 1.0; }
    poly(q.x, q.z, &[[1.960, 0.938], [2.330, 1.158], [2.440, 1.192], [2.800, 1.196], [2.960, 1.165], [3.090, 1.020], [3.070, 0.950]], 0.030)
}
fn none(_: Vec3) -> f32 { 1.0 }

fn cut() -> Cut {
    Cut {
        coupe: Coupe {
            form: FORM, front: 0.470, wall: 1.560, post: 3.060, seat: 3.340, back: 4.600, floor: 0.200, cowl: 0.870, belt: 0.915, boot: 0.480,
            pillar: [[1.860, 0.740, 0.940], [2.080, 0.660, 1.080], [2.320, 0.560, 1.190]], quarter: [[3.080, 0.570, 1.190], [3.360, 0.660, 1.080], [3.660, 0.730, 0.960]],
            rails: 0.400, track: [1.530, 1.520], tyre: TYRE, kg: 0.98, brow: 0.715, bumpers: [[0.130, 0.400, 0.430], [4.755, 0.430, 0.560]],
        },
        cell: 0.0095, wide: 0.97, arch, low, nose: front, hood, scuttle, door, sill, roof, deck: shelf, boot, tail: stern, screen, rear, glass, quarter: none,
        vent: None, over: Finish::Paint, cloth: (mild, 0.9), bright: true, behind: None, bed: None,
    }
}

const NOSTRIL: [[f32; 2]; 15] = [
    [0.066, 0.520], [0.076, 0.500], [0.098, 0.490], [0.270, 0.496], [0.380, 0.506], [0.440, 0.522], [0.486, 0.548], [0.516, 0.582], [0.530, 0.622], [0.526, 0.660], [0.508, 0.684], [0.478, 0.694], [0.098, 0.702],
    [0.076, 0.694], [0.066, 0.674],
];

fn face(b: &mut Bench, nose: &Mesh) {
    let steel = mild();
    let nostril = |p: Vec3| { let q = r(p); poly(q.y, q.z, &NOSTRIL, 0.006) };
    let eye = |p: Vec3| { let q = r(p); square(q.y, q.z, [0.592, 0.512], [0.786, 0.706], 0.066) };
    let turn = |p: Vec3| { let q = r(p); square(q.y, q.z, [0.600, 0.396], [0.742, 0.454], 0.012) };
    let vent = |p: Vec3| { let q = r(p); square(q.y, q.z - 0.020 * (q.y - 0.09), [0.090, 0.398], [0.470, 0.428], 0.012) };
    // a soft nose painted with the car, bumper and all
    b.stage = 8;
    let soft = plastic();
    b.sheet("front bumper cover", fold(nose.keep(|p| 0.372 - p.y).drop(nostril).drop(eye).drop(turn).drop(vent), 0.003, 0.016).both(), Finish::Paint, 5.0, 15.0, &soft);
    b.sheet("front valance", fold(nose.keep(|p| p.y - 0.3695), 0.002, 0.012).both(), Finish::Paint, 1.0, 5.0, &steel);
    let hole = rim_of(&nose.keep(nostril), 240);
    let mid = hole.iter().sum::<Vec3>() / 240.0;
    b.sheet("nostril ~", funnel(&hole, mid, [0.16, 0.18], Vec3::NEG_Z, 0.006, 0.105), Finish::Silver, 1.5, 0.6, &soft);
    b.rides("nostril lip ~", bead(&hole, 0.0040, 0.0040, true), Finish::Chrome, 0.2, "front bumper cover");
    // black mesh in the depth of each
    let deep = 0.118;
    b.sheet("grille ~", Mesh::grid(10, 24, |s, t| { let y = 0.078 + 0.420 * t; c(deep + 0.018 + sweep(y), y, 0.502 + 0.190 * s) }), Finish::Black, 2.0, 0.5, &soft);
    let mut comb = Mesh::default();
    let cell = 0.0110f32;
    for i in 0..23 {
        for j in 0..11 {
            let m = [0.090 + i as f32 * cell * 1.732 + if j % 2 == 0 { 0.0 } else { cell * 0.866 }, 0.514 + j as f32 * cell * 1.5];
            if poly(m[0], m[1], &NOSTRIL, 0.006) > -0.020 { continue; }
            let ring: Vec<Vec3> = (0..=6).map(|k| { let a = (k as f32 + 0.5) / 6.0 * TAU; c(deep + sweep(m[0]), m[0] + cell * 0.95 * a.cos(), m[1] + cell * 0.95 * a.sin()) }).collect();
            comb.add(&bead(&ring, 0.0010, 0.0010, false));
        }
    }
    b.rides("grille comb ~", comb, Finish::Black, 0.4, "grille ~");
    let hole = rim_of(&nose.keep(eye), 200);
    let p = hole.iter().sum::<Vec3>() / 200.0;
    b.rides("lamp bucket ~", funnel(&hole, p, [0.10, 0.10], Vec3::NEG_Z, 0.004, 0.050), Finish::Black, 0.3, "front bumper cover");
    round_lamp(b, "headlamp", Vec3::new(p.x, p.y, p.z - 0.024), Vec3::new(0.08, 0.03, 1.0).normalize(), 0.086, Finish::Chrome, "front bumper cover");
    let lens = nose.keep(turn);
    b.rides("turn lamp ~", lens.clone().map(|p| p - Vec3::Z * (0.010 + 0.0015 * ((p.y * 420.0).sin() * 0.5 + 0.5))).hem(0.002, 0.012, |_| true), Finish::Amber, 0.2, "front bumper cover");
    b.rides("turn lamp frame ~", bead(&rim_of(&lens, 160), 0.0035, 0.0035, true), Finish::Chrome, 0.1, "front bumper cover");
    b.rides("chin intake", nose.keep(|p| vent(p) - 0.002).both().offset(-0.030), Finish::Black, 0.3, "front bumper cover");
    b.sheet("front bumper bar", beam(&[c(0.330, -0.66, 0.455), c(0.215, -0.40, 0.455), c(0.180, 0.0, 0.455), c(0.215, 0.40, 0.455), c(0.330, 0.66, 0.455)], 0.018, 0.036), Finish::Under, 2.4, 10.0, &hot());
    b.rides("front plate", boxed(FORM.front(0.0, 0.330, 0.022), [0.152, 0.076, 0.0015], 0.001), Finish::White, 0.3, "front bumper cover");
    b.sheet("radiator cover", Mesh::grid(20, 70, |s, t| {
        let y = 0.66 * (2.0 * t - 1.0);
        let x = 0.165 + sweep(y.abs());
        c(x + (0.482 - x) * s, y, 0.700 + 0.004 * s)
    }), Finish::Black, 1.0, 3.5, &steel);
    for (x, y, reach, kn) in [("front bumper bar", "front bumper bracket ~", 0.10, 14.0), ("front bumper cover", "front bumper bar", 0.22, 4.0), ("front bumper cover", "front wing ~", 0.04, 4.0), ("front valance", "front bumper cover", 0.04, 4.0), ("front valance", "front wing ~", 0.04, 5.0), ("nostril ~", "front bumper cover", 0.05, 3.0), ("grille ~", "nostril ~", 0.06, 3.0), ("radiator cover", "radiator support", 0.05, 6.0), ("radiator cover", "front bumper cover", 0.10, 3.0)] {
        b.weld(x, y, reach, 0.05, kn);
    }
}

fn stern_parts(b: &mut Bench, k: &Cut, tail: &Mesh, all: &Mesh) {
    let steel = mild();
    let lamp = |p: Vec3| { let q = r(p); poly(q.y, q.z, &[[0.395, 0.672], [0.745, 0.672], [0.770, 0.700], [0.735, 0.778], [0.395, 0.778]], 0.012).max(4.3 - q.x) };
    b.stage = 5;
    b.sheet("tail panel", fold(tail.keep(|p| 0.602 - p.y).drop(lamp), 0.002, 0.012).both(), Finish::Paint, 0.9, 6.0, &steel);
    b.sheet("rear valance", fold(tail.keep(|p| p.y - 0.600), 0.002, 0.012).both(), Finish::Paint, 0.9, 5.0, &steel);
    b.stage = 8;
    let pan = all.keep(lamp);
    b.sheet("tail lamp housing ~", pan.clone().offset(-0.022).hem(0.002, 0.003, |_| true), Finish::Black, 1.5, 0.8, &plastic());
    // two long slim lenses one above the other, a white one inboard
    let lens = |y0: f32, y1: f32, z0: f32, z1: f32| pan.keep(|p| { let q = r(p); square(q.y, q.z, [y0, z0], [y1, z1], 0.006).max(lamp(p) + 0.007) }).map(|p| p + Vec3::Z * 0.0015 * ((p.y * 480.0).sin() * 0.5 + 0.5)).offset(-0.006).hem(0.002, 0.012, |_| true);
    b.rides("tail lamp ~", lens(0.462, 0.800, 0.680, 0.7215).with(&lens(0.462, 0.800, 0.7285, 0.770)), Finish::Red, 0.4, "tail lamp housing ~");
    b.rides("reversing lamp ~", lens(0.402, 0.455, 0.680, 0.7215).with(&lens(0.402, 0.455, 0.7285, 0.770)), Finish::White, 0.1, "tail lamp housing ~");
    b.rides("tail lamp frame ~", bead(&rim_of(&pan.offset(0.001), 240), 0.0045, 0.0045, true), Finish::Chrome, 0.2, "tail panel");
    b.sheet("rear bumper", k.bumper(all, [0.520, 0.618], |q| 4.330 - q.x, 0.022, 0.022), Finish::Chrome, 2.4, 11.0, &hot());
    b.rides("rear plate", boxed(FORM.back(0.0, 0.725, 0.012), [0.152, 0.076, 0.0015], 0.001), Finish::White, 0.3, "tail panel");
    // a lip across the edge of the boot lid
    b.stage = 9;
    let lip = Mesh::grid(12, 110, |s, t| {
        let y = 0.640 * (2.0 * t - 1.0);
        let a = y.abs();
        let x = 4.560 - 0.190 * (a / 0.93).powf(3.0);
        let e = ease(0.0, 0.05, 1.0 - a / 0.640).max(0.05);
        let p = FORM.top((x + 0.115 * s).min(4.675 - 0.190 * (a / 0.93).powf(3.0)), a, 0.001);
        Vec3::new(y, p.y + e * 0.052 * s.powf(1.7), p.z - 0.018 * s * e)
    });
    b.rides("tail lip", lip.thick(0.010), Finish::Paint, 3.0, "boot lid");
    for (x, y, reach, kn) in [("rear bumper", "rear bumper bracket ~", 0.13, 14.0), ("tail panel", "quarter panel ~", 0.04, 7.0), ("rear valance", "quarter panel ~", 0.04, 6.0), ("tail panel", "lower back", 0.26, 6.0), ("rear valance", "lower back", 0.20, 6.0), ("tail lamp housing ~", "tail panel", 0.04, 3.0), ("rear valance", "tail panel", 0.03, 4.0)] {
        b.weld(x, y, reach, 0.05, kn);
    }
}

fn trim(b: &mut Bench, k: &Cut, all: &Mesh) {
    // two scoops with open mouths, fading into the hood
    b.stage = 9;
    let scoop = Mesh::grid(70, 50, |s, t| {
        let x = 0.420 + 0.720 * s;
        let q = 2.0 * t - 1.0;
        let y = 0.250 - 0.030 * s + 0.105 * (1.0 - 0.25 * s) * q;
        let up = 0.046 * (1.0 - s).powf(0.8) * (1.0 - q.abs().powf(5.0)).max(0.0).sqrt();
        FORM.top(x, y, -0.0015) + Vec3::Y * up
    });
    b.rides("hood scoop ~", scoop.clone().with(&scoop.keep(|p| r(p).x - 0.52).offset(-0.006).flipped()), Finish::Paint, 1.2, "hood");
    b.rides("hood scoop mouth ~", Mesh::grid(10, 40, |s, t| {
        let q = 2.0 * t - 1.0;
        let p = FORM.top(0.455, 0.250 + 0.102 * q, 0.0);
        p + Vec3::Y * 0.043 * s * (1.0 - q.abs().powf(5.0)).max(0.0).sqrt()
    }), Finish::Black, 0.2, "hood");
    b.stage = 6;
    k.handle(b, 2.950, 0.800);
    k.mirror(b, 2.080, 0.905, Finish::Paint, false);
    b.stage = 8;
    let chip = |x: f32, z: f32, w: f32, h: f32, off: f32| k.plate(all, move |q| square(q.x, q.z, [x - w, z - h], [x + w, z + h], 0.004).max(0.6 - q.y), off);
    for (n, x, z, f, on) in [("front side marker", 0.490f32, 0.470f32, Finish::Amber, "front wing ~"), ("rear side marker", 4.460, 0.560, Finish::Red, "quarter panel ~")] {
        b.rides(&format!("{n} upper ~"), chip(x, z + 0.0165, 0.062, 0.012, 0.004), f, 0.05, on);
        b.rides(&format!("{n} lower ~"), chip(x, z - 0.0165, 0.062, 0.012, 0.004), f, 0.05, on);
    }
    b.stage = 7;
    let mut vents = Mesh::default();
    for i in 0..30 {
        let y = 0.05 + 0.019 * i as f32;
        let x = 1.485 + 0.160 * (y / 0.72).powi(2);
        vents.add(&beam(&[FORM.top(x, y, 0.0005), FORM.top(x + 0.050, y, 0.0005)], 0.0038, 0.0008));
    }
    b.rides("scuttle vents ~", vents, Finish::Black, 0.1, "scuttle panel");
    wipers(b, &[[[0.42, 0.010], [-0.10, 0.060]], [[-0.14, 0.010], [-0.60, 0.090]]], |y, h| {
        let p = FORM.top(1.590 + 0.170 * (y / 0.70f32).abs().powf(2.2) + 0.87 * h, y.abs(), 0.010);
        Vec3::new(y, p.y, p.z)
    }, "scuttle panel");
    b.stage = 5;
    b.rides("sill strip ~", bead(&k.along(&[[1.44, 0.228], [2.4, 0.230], [3.28, 0.240]], 0.001), 0.0035, 0.010, false), Finish::Chrome, 0.6, "sill panel ~");
}

pub(crate) fn wheels(b: &mut Bench, form: &Form) {
    // five blunt spokes in grey, a slot between each pair, a bright ring round them
    let face = Curve::new(&[[0.044, 0.0], [0.044, 0.0330], [0.047, 0.0420], [0.052, 0.0580], [0.058, 0.0800], [0.058, 0.1050], [0.052, 0.1300], [0.044, 0.1480], [0.038, 0.1610]]);
    let grow = TYRE.bead / 0.1812;
    b.stage = 10;
    for (axle, x, track) in [("front", form.axle, 1.530f32), ("rear", form.rear, 1.520)] {
        let (star, nuts) = cast_wheel(5, [0.0370, 0.0310], &face, grow);
        let ring = Mesh::lathe(&[[0.0960, 0.1950 * grow], [0.1000, 0.1920 * grow], [0.0950, 0.1860 * grow], [0.0880, 0.1790 * grow], [0.0720, 0.1690 * grow], [0.0560, 0.1600 * grow]].map(Vec2::from), 140);
        let cap = turned(Vec3::X * 0.040, Vec3::X, &[[0.0, 0.034], [0.022, 0.032], [0.026, 0.026], [0.027, 0.0]], 48);
        let hub = form.c(x, track * 0.5, TYRE.hub);
        let lump = if axle == "front" { "front ~ corner" } else { "rear axle" };
        shoe(b, axle, lump, hub, TYRE, (star, Finish::Silver), vec![("trim ring", ring, Finish::Steel), ("nuts", nuts, Finish::Chrome), ("cap", cap, Finish::Black)], [11.0, 9.5]);
        b.inner(&format!("{axle} tyre line ~"), TYRE.band(0.2560, 0.2590).moved(hub), Finish::White, 0.02, lump);
    }
}

/// The cabin, `back` behind where this car has it, its dash and wheel `down` below.
pub(crate) fn cabin_parts(b: &mut Bench, k: &Cut, back: f32, down: f32) {
    let c = |x: f32, y: f32, z: f32| k.coupe.form.c(x + back, y, z - down);
    let line = |l: &[[f32; 2]], down: f32| l.iter().map(|p| [p[0] + back, p[1] - down]).collect::<Vec<_>>();
    let axis = Vec3::new(0.0, 0.36, -0.93).normalize();
    k.furnish(b, &Cabin {
        seat: [2.220 + back, 0.365, 0.378],
        bucket: Bucket { front: Vec3::ZERO, wide: 0.258, tall: 0.500, lean: 0.215, sewn: Sewn::Across, rest: Rest::Whole, hug: 0.034, kg: 15.0 },
        back: [2.960 + back, 0.440],
        dash: &line(&[[1.700, 0.880], [1.800, 0.905], [1.900, 0.912], [1.955, 0.902], [1.972, 0.882], [1.955, 0.862], [1.925, 0.850], [1.905, 0.750], [1.905, 0.730], [1.935, 0.705], [1.930, 0.660], [1.870, 0.610], [1.780, 0.580]], down),
        dash_wide: 0.655, dash_finish: Finish::Leather,
        helm: Helm { at: c(2.110, 0.365, 0.795), axis, r: 0.185, grip: 0.0150, spokes: &[0.0, 1.85, -1.85], broad: 0.026, slot: true, flat: 0.0, rim: Finish::Leather, arms: Finish::Silver, pad: 0.048 },
        pedals: 3,
    });
    // turned metal behind six dials
    let on = |y: f32, z: f32, d: f32| c(1.926 - (0.850 - z) * 0.20 + 0.035 * (y / 0.655f32).powi(4) + d, y, z);
    let panel = |y0: f32, y1: f32, d: f32| Mesh::grid(10, 60, |s, t| on(y0 + (y1 - y0) * t, 0.752 + 0.092 * s, d)).hem(0.002, 0.012, |_| true);
    b.rides("instrument panel", panel(-0.060, 0.610, 0.010), Finish::Brushed, 0.9, "dash");
    b.rides("instrument frame", bead(&rim_of(&panel(-0.062, 0.612, 0.012), 300), 0.0035, 0.0035, true), Finish::Black, 0.2, "dash");
    b.rides("glove box lid", panel(-0.590, -0.130, 0.006), Finish::Leather, 1.0, "dash");
    b.rides("glove box latch", turned(on(-0.360, 0.828, 0.008), Vec3::NEG_Z, &[[0.0, 0.012], [0.010, 0.011], [0.012, 0.0]], 28), Finish::Chrome, 0.1, "dash");
    let dial = |y: f32, z: f32, r: f32, reads: f32| Dial { at: on(y, z, 0.018), r, reads };
    dials(b, "dials", &[dial(0.470, 0.800, 0.045, 0.12), dial(0.260, 0.800, 0.045, 0.05), dial(0.365, 0.822, 0.023, 0.55), dial(0.365, 0.772, 0.023, 0.45), dial(0.165, 0.822, 0.023, 0.62), dial(0.165, 0.772, 0.023, 0.70)], Vec3::new(0.0, 0.18, -0.98).normalize(), Finish::Black, 0.010, "dash");
    let mut air = Mesh::default();
    for y in [0.565f32, 0.030] {
        for i in 0..6 {
            air.add(&boxed(on(y, 0.776 + 0.010 * i as f32, 0.016), [0.032, 0.0016, 0.010], 0.001));
        }
    }
    b.rides("air vents", air, Finish::Black, 0.4, "dash");
    b.rides("radio", boxed(on(0.020, 0.690, 0.034), [0.100, 0.024, 0.008], 0.004).with(&boxed(on(0.020, 0.690, 0.043), [0.052, 0.011, 0.001], 0.001)), Finish::Black, 1.4, "dash");
    let mut knobs = Mesh::default();
    for (y, z) in [(0.100f32, 0.690f32), (-0.060, 0.690), (0.560, 0.690), (0.500, 0.690)] {
        knobs.add(&turned(on(y, z, 0.040), Vec3::NEG_Z, &[[0.0, 0.010], [0.014, 0.0095], [0.017, 0.0080], [0.018, 0.0]], 24));
    }
    b.rides("knobs", knobs, Finish::Chrome, 0.2, "dash");
    k.console(b, &line(&[[1.940, 0.480], [2.000, 0.495], [2.120, 0.485], [2.350, 0.450], [2.650, 0.450], [2.880, 0.465], [2.900, 0.420]], 0.0), 0.092, 2.200 + back, Finish::Black);
}

/// Engine and gearbox, in their colours.
pub(crate) fn power(k: &Cut, b: &mut Bench) {
    k.coupe.works(b, 0.100, 1.0, |n, f| match n { "engine block" | "cylinder head left" | "cylinder head right" | "inlet manifold" => Finish::Second, "rocker cover left" | "rocker cover right" => Finish::Chrome, "air cleaner" => Finish::Black, _ => f }, true);
}

fn make() -> (Vec<Piece>, Vec<Fix>) {
    let mut b = Bench::default();
    let k = cut();
    k.coupe.build(&mut b);
    power(&k, &mut b);
    wheels(&mut b, &FORM);
    let s = k.dress(&mut b);
    face(&mut b, &s.nose);
    stern_parts(&mut b, &k, &s.tail, &s.all);
    trim(&mut b, &k, &s.all);
    cabin_parts(&mut b, &k, 0.0, 0.0);
    k.hang(&mut b);
    b.done()
}
