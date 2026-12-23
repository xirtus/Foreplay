// SPDX-License-Identifier: MPL-2.0
//! Jacquard: a small open two-seater of 1963, a light aluminium skin over two round tubes with far
//! too much engine in it. An oval mouth full of egg crate, round wings with a rolled lip over wire
//! wheels, doors cut low, a flat board of round dials and a wooden wheel. Its proportions are read
//! off photographs taken square from the side.

use crate::damask_cabin::Board as Face;
use crate::damask_v2::ring;
use crate::fascia::{Board, Dial};
use crate::kit::{Bench, Car, Drives, Finish, Piece, Trim, Tyre, boxed, bullet, ellipse, rod, turned};
use crate::rig::Fix;
use crate::roadster::wire_wheel;
use crate::shape::{Curve, Mesh, ease, path};
use crate::spider::{Coat, Screen, Spider, seat_back};
use crate::tailor::*;
use crate::works::{bead, glide, rim_of, smooth_max};
use bevy_math::{Vec2, Vec3};
use std::f32::consts::{PI, TAU};

pub const CAR: Car = Car {
    name: "jacquard",
    trim: Trim { paint: [0.004, 0.062, 0.092], second: [0.80, 0.80, 0.78], metal: 0.50, seats: [0.210, 0.030, 0.018], carpet: [0.095, 0.012, 0.010] },
    weighs: 1010.0,
    drives: Drives { low: true, top_speed: 61.0, to_sixty: 5.5, grip: 0.86, front_drive: 0.0, redline_rpm: 6200.0, drag_area: 0.78, spring: 22_000.0 },
    make,
};

const FORM: Form = Form { skin: body, axle: 0.700, rear: 2.986, tail: 3.760 };
const TYRE: Tyre = Tyre { r: 0.335, wide: 0.176, bead: 0.1905, hub: 0.326, blocks: false };

fn c(x: f32, y: f32, z: f32) -> Vec3 { FORM.c(x, y, z) }
fn r(p: Vec3) -> Vec3 { FORM.r(p) }

/// Half the width where the car is widest, half way up.
fn plan(x: f32) -> f32 {
    glide(&[[0.0, 0.640], [0.10, 0.682], [0.25, 0.728], [0.45, 0.762], [0.70, 0.775], [1.00, 0.766], [1.40, 0.734], [1.85, 0.712], [2.20, 0.713], [2.50, 0.738], [2.75, 0.765], [3.00, 0.775], [3.25, 0.760], [3.45, 0.724], [3.62, 0.670], [3.76, 0.600]], x)
}
fn nose(y: f32, z: f32) -> f32 {
    glide(&[[0.22, 0.370], [0.28, 0.255], [0.34, 0.150], [0.40, 0.068], [0.46, 0.020], [0.52, 0.0], [0.58, 0.004], [0.66, 0.045], [0.74, 0.130], [0.84, 0.30]], z) + 0.065 * (y / 0.55).abs().powf(2.2) + 0.12 * ease(0.60, 0.76, y)
}
fn tail(y: f32, z: f32) -> f32 {
    glide(&[[0.22, 3.170], [0.28, 3.310], [0.36, 3.475], [0.44, 3.605], [0.52, 3.700], [0.60, 3.752], [0.65, 3.760], [0.71, 3.742], [0.80, 3.660], [0.90, 3.50]], z) - 0.150 * (y / 0.68).abs().powf(2.8)
}
/// The middle of the car seen from the side, and the tops of the wings.
fn middle(x: f32) -> f32 {
    glide(&[[0.0, 0.545], [0.05, 0.598], [0.13, 0.648], [0.28, 0.708], [0.50, 0.765], [0.84, 0.828], [1.20, 0.882], [1.50, 0.916], [1.72, 0.932], [2.30, 0.930], [2.68, 0.930], [2.90, 0.922], [3.10, 0.894], [3.30, 0.840], [3.48, 0.772], [3.62, 0.705], [3.72, 0.645], [3.78, 0.590]], x)
}
fn crest(x: f32) -> f32 {
    glide(&[[0.0, 0.640], [0.06, 0.690], [0.16, 0.735], [0.35, 0.785], [0.60, 0.812], [0.85, 0.812], [1.20, 0.798], [1.60, 0.792], [1.90, 0.786], [2.30, 0.788], [2.55, 0.808], [2.75, 0.838], [2.95, 0.852], [3.15, 0.842], [3.35, 0.802], [3.52, 0.742], [3.66, 0.672], [3.78, 0.590]], x)
}
fn deck(x: f32, y: f32) -> f32 {
    // a dome over the engine and the tail, a rounded wing each side of it
    let fall = glide(&[[0.0, 0.090], [0.5, 0.100], [1.0, 0.092], [1.6, 0.066], [2.6, 0.066], [2.9, 0.078], [3.2, 0.095], [3.7, 0.070]], x);
    let dome = middle(x) - fall * (y / 0.42).powi(2);
    let out = glide(&[[0.0, 0.540], [0.7, 0.575], [1.6, 0.560], [2.2, 0.560], [3.0, 0.585], [3.7, 0.500]], x);
    let wing = crest(x) - 2.0 * (y - out).powi(2);
    smooth_max(dome, wing, 0.055)
}
fn side(x: f32, z: f32) -> f32 {
    let d = z - 0.500;
    let waist = ease(1.10, 1.70, x) * ease(2.75, 2.30, x);
    let lean = if d > 0.0 { (0.26 - 0.17 * waist) * d + (1.25 - 0.45 * waist) * d * d } else { (0.95 - 0.35 * waist) * d * d };
    // the rolled lip round each wheel
    let lip = |a: f32| { let q = Vec2::new(x - a, (z - 0.320).max(0.0)).length(); 0.017 * ease(0.422, 0.392, q) };
    plan(x) - lean + lip(FORM.axle).max(lip(FORM.rear))
}
fn body(q: Vec3) -> f32 {
    let soft = glide(&[[0.0, 0.10], [0.3, 0.16], [0.7, 0.19], [1.5, 0.15], [2.1, 0.085], [2.5, 0.100], [2.9, 0.18], [3.4, 0.17], [3.76, 0.10]], q.x);
    let shell = smooth_max((q.y - side(q.x, q.z)) * 0.90, (q.z - deck(q.x, q.y)) * 0.90, soft);
    let ends = (nose(q.y, q.z) - q.x).max(q.x - tail(q.y, q.z)) * 0.72;
    smooth_max(shell, ends, 0.070)
}

fn arch(q: Vec3) -> f32 {
    if q.y < 0.50 { return 0.3; }
    let one = |x: f32, a: f32| {
        let d = Vec2::new(q.x - x, q.z - 0.316);
        if d.y > 0.0 { d.length() - a } else { d.x.abs() - a - 0.12 * d.y.abs() }
    };
    one(FORM.axle, 0.374).min(one(FORM.rear, 0.370))
}
fn low(x: f32) -> f32 {
    glide(&[[0.0, 0.340], [0.20, 0.325], [0.33, 0.305], [1.10, 0.262], [2.60, 0.262], [3.36, 0.318], [3.55, 0.350], [3.76, 0.40]], x)
}
fn none(_: Vec3) -> f32 { 1.0 }
fn hood(q: Vec3) -> f32 {
    if q.z < 0.66 || q.x > 1.9 { return 1.0; }
    poly(q.x, q.y, &[[0.845, -0.2], [0.852, 0.310], [0.900, 0.372], [1.560, 0.440], [1.640, 0.385], [1.668, 0.200], [1.675, -0.2]], 0.030)
}
fn scuttle(q: Vec3) -> f32 {
    if q.z < 0.66 || !(1.3..2.1).contains(&q.x) { return 1.0; }
    square(q.x, q.y, [1.575, -0.6], [2.05, 0.560], 0.010)
}
fn cockpit(q: Vec3) -> f32 {
    if q.z < 0.66 || !(1.5..3.0).contains(&q.x) { return 1.0; }
    poly(q.x, q.y, &[[1.872, -0.2], [1.874, 0.20], [1.884, 0.38], [1.912, 0.515], [1.985, 0.594], [2.20, 0.612], [2.46, 0.604], [2.610, 0.545], [2.680, 0.420], [2.690, 0.200], [2.690, -0.2]], 0.030)
}
fn door(q: Vec3) -> f32 {
    if q.y < 0.45 { return 1.0; }
    poly(q.x, q.z, &[[1.932, 0.460], [1.908, 0.600], [1.905, 0.980], [2.645, 0.980], [2.642, 0.680], [2.600, 0.540], [2.480, 0.430], [2.270, 0.374], [2.040, 0.366], [1.958, 0.396]], 0.020)
}
fn boot(q: Vec3) -> f32 {
    if q.x < 2.8 { return 1.0; }
    poly(q.x, q.y, &[[2.925, -0.2], [2.930, 0.300], [2.985, 0.375], [3.30, 0.415], [3.95, 0.400], [3.95, -0.2]], 0.030).max(0.430 - q.z)
}
fn deck_panel(q: Vec3) -> f32 {
    if q.z < 0.70 { return 1.0; }
    square(q.x, q.y, [2.55, -0.6], [3.02, 0.505], 0.010)
}
fn front(q: Vec3) -> f32 {
    if q.x > 1.2 { return 1.0; }
    (q.x - 0.300).min((q.y - 0.420).max(q.x - 0.960))
}
fn stern(q: Vec3) -> f32 {
    if q.x < 3.0 { return 1.0; }
    3.480 - q.x
}
/// A long map pocket with a rolled edge.
fn casing(q: Vec3) -> f32 {
    let along = ease(2.00, 2.03, q.x) * ease(2.54, 2.51, q.x);
    0.010 * along * ease(0.600, 0.590, q.z) + 0.012 * along * ease(0.576, 0.586, q.z) * ease(0.608, 0.598, q.z)
}

fn coat() -> Coat {
    Coat {
        on: Spider {
            form: FORM, front: 0.265, wall: 1.420, hinge: 1.870, post: 2.565, seat: 2.590, back: 3.480, floor: 0.285, cowl: 0.900, belt: 0.800, boot: 0.470, brow: 0.590,
            rails: [[0.290, 0.360], [0.330, 0.240], [0.330, 0.410]], rail: [0.038, 0.038], round: true, rail_mm: 3.2, tunnel: 0.135, track: [1.308, 1.334], tyre: TYRE,
            inner: (alloy, 1.4), kg: 0.72, bumpers: [[-0.010, 0.375, 0.440], [3.700, 0.395, 0.460]],
        },
        cell: 0.0078, wide: 0.86, high: 1.00, arch, low, nose: front, hood, scuttle, cockpit, door, boot, deck: deck_panel, tail: stern, cloth: (alloy, 1.4), kg: 0.60, casing, flush: true, winds: false,
    }
}

fn screen() -> Screen<'static> {
    static LINES: std::sync::LazyLock<[Vec<Vec3>; 2]> = std::sync::LazyLock::new(|| [
        [[1.690, 0.0], [1.702, 0.18], [1.738, 0.36], [1.790, 0.500], [1.840, 0.585]].map(|[x, y]| { let p = FORM.top(x, y, 0.0); Vec3::new(p.x, p.y + 0.010, p.z) }).to_vec(),
        [[1.965, 0.0, 1.238], [1.972, 0.18, 1.234], [1.992, 0.34, 1.220], [2.018, 0.450, 1.196], [2.038, 0.510, 1.166], [2.052, 0.540, 1.120]].map(|[x, y, z]| c(x, y, z)).to_vec(),
    ]);
    Screen { foot: &LINES[0], head: &LINES[1], swell: 0.010, bars: [0.0080, 0.0085, 0.0095], frame: Finish::Chrome }
}

/// Half width and half height of the mouth, and its middle.
const MOUTH: [f32; 3] = [0.335, 0.098, 0.452];
const LAMP: [f32; 2] = [0.552, 0.602];

fn face(b: &mut Bench, nose: &Mesh) {
    let skin = alloy();
    let oval = |q: Vec3, by: f32| { let (u, v) = (q.y / (MOUTH[0] + by), (q.z - MOUTH[2]) / (MOUTH[1] + by)); ((u.abs().powf(2.5) + v.abs().powf(2.2)).powf(0.42) - 1.0) * MOUTH[1] };
    let mouth = |p: Vec3| { let q = r(p); oval(q, 0.0).max(q.x - 0.25) };
    let lamp = |p: Vec3| { let q = r(p); (Vec2::new(q.y - LAMP[0], q.z - LAMP[1]).length() - 0.092).max(q.x - 0.40) };
    let turn = |p: Vec3| { let q = r(p); (Vec2::new(q.y - 0.492, q.z - 0.428).length() - 0.031).max(q.x - 0.40) };
    b.stage = 7;
    b.sheet("nose panel", nose.drop(mouth).drop(lamp).drop(turn).both(), Finish::Paint, 1.4, 6.5, &skin);

    // round lamps standing upright in rims of their own
    let p = c(0.050, LAMP[0], LAMP[1]);
    let d = Vec3::new(0.02, 0.0, 1.0).normalize();
    b.rides("headlamp shell ~", turned(p, d, &[[-0.150, 0.093], [-0.040, 0.1000], [-0.006, 0.1010], [0.002, 0.0990]], 90), Finish::Paint, 0.5, "nose panel");
    b.rides("headlamp bowl ~", turned(p - d * 0.075, d, &[[0.0, 0.0], [0.004, 0.030], [0.030, 0.064], [0.070, 0.086], [0.078, 0.088]], 72).flipped(), Finish::Mirror, 0.8, "nose panel");
    b.rides("headlamp bulb ~", turned(p - d * 0.060, d, &[[0.0, 0.010], [0.030, 0.012], [0.042, 0.008], [0.045, 0.0]], 24), Finish::White, 0.1, "nose panel");
    let glass = Mesh::grid(50, 120, |s, t| {
        let (sn, cs) = (t * TAU).sin_cos();
        let q = 0.0865 * s;
        // upright flutes in the glass
        let flute = 0.0007 * (q * cs * TAU / 0.0085).sin() * ease(0.0865, 0.078, q);
        Vec3::new(0.024 - 2.6 * q * q + flute, q * cs, q * sn)
    }).turned(bevy_math::Quat::from_rotation_z(PI * 0.5)).turned(bevy_math::Quat::from_rotation_arc(Vec3::Y, d)).moved(p);
    b.rides("headlamp lens ~", glass, Finish::LampGlass, 0.5, "nose panel");
    b.rides("headlamp ring ~", turned(p, d, &[[-0.012, 0.1015], [0.004, 0.1010], [0.012, 0.0970], [0.015, 0.0915], [0.010, 0.0870], [0.002, 0.0860]], 90), Finish::Chrome, 0.3, "nose panel");
    let p = FORM.front(0.492, 0.428, 0.0);
    b.rides("turn lamp bowl ~", turned(p - d * 0.022, d, &[[0.0, 0.0], [0.004, 0.018], [0.024, 0.030]], 40).flipped(), Finish::Mirror, 0.05, "nose panel");
    b.rides("turn lamp lens ~", turned(p, d, &[[0.0, 0.0300], [0.012, 0.0275], [0.019, 0.0190], [0.022, 0.0]], 48), Finish::LampGlass, 0.05, "nose panel");
    b.rides("turn lamp ring ~", turned(p - d * 0.010, d, &[[0.0, 0.0370], [0.012, 0.0365], [0.016, 0.0330], [0.010, 0.0295]], 48), Finish::Chrome, 0.05, "nose panel");

    // the mouth: egg crate bent to the shape of the nose, in a bright oval
    b.stage = 8;
    let rim = rim_of(&nose.keep(mouth).both(), 420);
    b.sheet("grille box", funnel(&rim, c(0.0, 0.0, MOUTH[2]), [0.04, 0.06], Vec3::NEG_Z, 0.003, 0.090), Finish::Black, 1.2, 1.0, &alloy());
    let deep = |y: f32, z: f32| nose_at(y, z) + 0.030;
    b.sheet("grille back", Mesh::grid(16, 60, |s, t| { let y = 0.31 * (2.0 * t - 1.0); let z = MOUTH[2] + 0.080 * (2.0 * s - 1.0) * (1.0 - (y / 0.335).abs().powf(2.5)).max(0.05).powf(0.45); c(deep(y, z) + 0.050, y, z) }), Finish::Black, 1.2, 0.6, &alloy());
    let mut bars = Mesh::default();
    for i in 0..15 {
        let y = 0.0435 * (i as f32 - 7.0);
        let h = 0.094 * (1.0 - (y / 0.332).abs().powf(2.5)).max(0.0).powf(1.0 / 2.2);
        if h < 0.010 { continue; }
        bars.add(&bead(&(0..=16).map(|k| { let z = MOUTH[2] + h * (k as f32 / 8.0 - 1.0); c(deep(y, z), y, z) }).collect::<Vec<_>>(), 0.0022, 0.0070, false));
    }
    for i in 0..5 {
        let dz = 0.0330 * (i as f32 - 2.0);
        let w = 0.330 * (1.0 - (dz / 0.096).abs().powf(2.2)).max(0.0).powf(1.0 / 2.5);
        bars.add(&Mesh::sweep(&(0..=50).map(|k| { let y = w * (k as f32 / 25.0 - 1.0); c(deep(y, MOUTH[2] + dz) - 0.003, y, MOUTH[2] + dz) }).collect::<Vec<_>>(), &ellipse(0.0024, 0.0075, 12), true, false, |_| Vec3::Y, bullet));
    }
    b.rides("grille bars", bars, Finish::Brushed, 1.4, "grille back");
    b.rides("grille moulding", bead(&rim.iter().map(|p| *p + Vec3::Z * 0.002).collect::<Vec<_>>(), 0.0065, 0.0065, true), Finish::Chrome, 0.5, "nose panel");
    for (x, y, reach, kn) in [("nose panel", "front wing ~", 0.03, 7.0), ("nose panel", "radiator support", 0.24, 7.0), ("nose panel", "inner wing ~", 0.10, 5.0), ("grille box", "nose panel", 0.04, 3.0), ("grille back", "grille box", 0.07, 3.0)] {
        b.weld(x, y, reach, 0.05, kn);
    }
    // a small round badge of nobody's
    let p = FORM.top(0.330, 0.0, 0.0);
    b.rides("nose badge", turned(p, FORM.out(p), &[[0.0, 0.027], [0.003, 0.026], [0.005, 0.021], [0.0035, 0.018], [0.0045, 0.0]], 40), Finish::Chrome, 0.05, "nose panel");

    // two upright horns ahead of the mouth
    let horn = [[0.020f32, 0.318f32], [-0.012, 0.330], [-0.034, 0.362], [-0.044, 0.420], [-0.040, 0.500], [-0.018, 0.560], [0.020, 0.590]].map(|[x, z]| c(x + 0.012, 0.372, z));
    b.sheet("front overrider ~", horn_of(&horn), Finish::Chrome, 2.0, 1.6, &hot());
    b.weld("front overrider ~", "front bumper bracket ~", 0.06, 0.03, 12.0);
    b.weld("front overrider ~", "nose panel", 0.07, 0.05, 4.0);
}

fn nose_at(y: f32, z: f32) -> f32 { r(FORM.front(y.abs(), z, 0.0)).x }

/// A bright tube, rounded off at both ends.
fn horn_of(l: &[Vec3]) -> Mesh {
    Mesh::sweep(&path(l, 0.008), &ellipse(0.0270, 0.0300, 28), true, false, |_| Vec3::X, |t| { let e = (t.min(1.0 - t) / 0.085).min(1.0); (1.0 - (1.0 - e).powi(2)).max(0.01).sqrt() })
}

fn stern_parts(b: &mut Bench, tail: &Mesh) {
    let pipe = |p: Vec3| { let q = r(p); (Vec2::new(q.y - 0.430, q.z - 0.335).length() - 0.046).max(3.2 - q.x) };
    b.stage = 7;
    b.sheet("tail panel", tail.drop(pipe).both(), Finish::Paint, 1.4, 5.0, &alloy());
    // upright red lamps in bright frames
    let o = FORM.back(0.560, 0.585, 0.0);
    let n = FORM.out(o);
    let n = Vec3::new(n.x * 0.8, n.y * 0.4, n.z).normalize();
    let (e, up) = (Vec3::Y.cross(n).normalize(), Vec3::Y);
    let up = (up - n * n.dot(up)).normalize();
    let lay = |u: f32, v: f32, d: f32| o + e * u + up * v + n * d;
    let line = |k: f32| ring(&[[-0.034 * k, -0.066 * k], [0.034 * k, -0.066 * k], [0.034 * k, 0.066 * k], [-0.034 * k, 0.066 * k]], 0.012, 0.006);
    let pod = |k: f32, d0: f32, d1: f32| { let l = line(k); let m = l.len(); Mesh::grid(8, m, |s, t| { let p = l[((t * m as f32).round() as usize) % m]; let q = p * (1.0 - 0.04 * s); lay(q.x, q.y, d0 + (d1 - d0) * s) }).weld(1e-5) };
    b.rides("tail lamp foot ~", pod(1.10, -0.045, 0.014), Finish::Chrome, 0.2, "tail panel");
    b.rides("tail lamp bowl ~", Mesh::grid(20, 12, |s, t| lay(0.032 * (2.0 * t - 1.0), 0.063 * (2.0 * s - 1.0), 0.002)).both(), Finish::Mirror, 0.05, "tail panel");
    b.rides("tail lamp lens ~", Mesh::grid(60, 30, |s, t| {
        let (u, v) = (2.0 * t - 1.0, 2.0 * s - 1.0);
        let bulge = (1.0 - u.abs().powi(4)).max(0.0).sqrt() * (1.0 - v.abs().powi(6)).max(0.0).sqrt();
        lay(0.0335 * u, 0.0655 * v, 0.008 + 0.016 * bulge + 0.0006 * (v * 70.0).sin() * bulge - 0.004 * ease(0.035, 0.0, (v + 0.15).abs()))
    }).both(), Finish::RedLens, 0.1, "tail panel");
    b.rides("tail lamp frame ~", bead(&line(1.06).iter().map(|p| lay(p.x, p.y, 0.013)).collect::<Vec<_>>(), 0.0050, 0.0050, true), Finish::Chrome, 0.1, "tail panel");
    // plate, its lamp and the handle of the lid, all on the lid
    let p = FORM.back(0.0, 0.530, 0.0);
    let tilt = |u: f32, v: f32, d: f32| p + Vec3::new(u, v, -0.026 - d - v * 0.10);
    b.rides("rear plate", Mesh::grid(8, 12, |s, t| tilt(0.152 * (2.0 * t - 1.0), 0.076 * (2.0 * s - 1.0), 0.004)).both(), Finish::White, 0.3, "boot lid");
    b.rides("rear plate frame", bead(&ring(&[[-0.158, -0.082], [0.158, -0.082], [0.158, 0.082], [-0.158, 0.082]], 0.010, 0.010).iter().map(|q| tilt(q.x, q.y, 0.004)).collect::<Vec<_>>(), 0.0045, 0.0045, true), Finish::Chrome, 0.2, "boot lid");
    let q = FORM.back(0.0, 0.650, 0.0);
    b.rides("plate lamp", Mesh::block(Vec3::new(0.052, 0.019, 0.026), 0.016).moved(q + Vec3::new(0.0, 0.004, -0.014)), Finish::Chrome, 0.2, "boot lid");
    // over-riders and the pipes
    let horn = [[3.600f32, 0.330f32], [3.690, 0.340], [3.742, 0.385], [3.768, 0.450], [3.772, 0.530], [3.752, 0.590], [3.715, 0.618]].map(|[x, z]| c(x + 0.012, 0.398, z));
    b.sheet("rear overrider ~", horn_of(&horn), Finish::Chrome, 2.0, 1.6, &hot());
    b.weld("rear overrider ~", "rear bumper bracket ~", 0.07, 0.03, 12.0);
    b.weld("rear overrider ~", "tail panel", 0.09, 0.05, 4.0);
    // the quick filler on the deck: a lid on a hinge with a lever across it
    let p = FORM.top(2.840, 0.150, 0.0);
    let n = FORM.out(p);
    b.rides("fuel cap", turned(p - n * 0.004, n, &[[0.0, 0.052], [0.012, 0.050], [0.014, 0.043], [0.026, 0.043], [0.030, 0.046], [0.036, 0.045], [0.041, 0.036], [0.043, 0.0]], 60).with(&boxed(p + n * 0.044, [0.052, 0.005, 0.009], 0.004)).with(&boxed(p + n * 0.030 + Vec3::X * 0.050, [0.010, 0.010, 0.012], 0.004)), Finish::Chrome, 0.6, "deck panel");
    b.weld("tail panel", "rear wing ~", 0.03, 0.05, 7.0);
    b.weld("tail panel", "boot floor", 0.24, 0.05, 6.0);
}

fn trim(b: &mut Bench) {
    let s = screen();
    s.fit(b, "scuttle panel", 8.0);
    b.stage = 6;
    // a clear wing each side of the screen, on two clips
    let edge = |h: f32| s.at(1.0, h);
    let (lo, hi) = (edge(0.18), edge(0.86));
    let pane: Vec<Vec3> = [lo, hi, hi + Vec3::new(0.060, -0.030, -0.120), lo.lerp(hi, 0.45) + Vec3::new(0.085, -0.02, -0.205), lo + Vec3::new(0.075, 0.0, -0.150)].map(|p| p + Vec3::new(0.012, 0.0, -0.014)).to_vec();
    let mid = pane.iter().sum::<Vec3>() / 5.0;
    let line: Vec<Vec3> = (0..5).flat_map(|i| { let (a, m, z) = (pane[(i + 4) % 5], pane[i], pane[(i + 1) % 5]); let (p, q) = (m + (a - m).normalize() * 0.022, m + (z - m).normalize() * 0.022); (0..6).map(move |k| { let t = k as f32 / 5.0; p.lerp(m, t).lerp(m.lerp(q, t), t) }) }).collect();
    let n = line.len();
    b.rides("wind wing ~", Mesh::grid(6, n, |a, t| mid.lerp(line[((t * n as f32).round() as usize) % n], a)).weld(1e-5).both(), Finish::Pane, 0.7, "screen pillar ~");
    b.rides("wind wing clip ~", boxed(lo.lerp(hi, 0.22) + Vec3::new(0.008, 0.0, -0.010), [0.010, 0.012, 0.016], 0.003).with(&boxed(lo.lerp(hi, 0.80) + Vec3::new(0.008, 0.0, -0.010), [0.010, 0.012, 0.016], 0.003)), Finish::Chrome, 0.1, "screen pillar ~");
    wipers(b, &[[[0.30, -0.03], [-0.06, 0.10]], [[-0.14, -0.03], [-0.50, 0.14]]], |y, h| if h < 0.0 { let p = FORM.top(1.655 + 0.12 * y * y, y.abs(), 0.004); Vec3::new(y, p.y, p.z) } else { s.at(y / 0.56, h) + Vec3::new(0.0, 0.004, 0.010) }, "scuttle panel");
    // five slats in an opening behind the front wheel
    b.stage = 7;
    let at = |x: f32, z: f32, d: f32| FORM.side(x, z, d);
    b.rides("side vent ~", Mesh::grid(14, 14, |s, t| at(1.340 + 0.150 * t, 0.485 + 0.125 * s, 0.0012)).flipped().both(), Finish::Black, 0.1, "front wing ~");
    let mut slats = Mesh::default();
    for i in 0..6 {
        let x = 1.346 + 0.0276 * i as f32;
        slats.add(&bead(&(0..=10).map(|k| at(x + 0.004, 0.485 + 0.0125 * k as f32, 0.004)).collect::<Vec<_>>(), 0.0065, 0.0045, false));
    }
    b.rides("side vent slats ~", slats, Finish::Paint, 0.2, "front wing ~");
    // hinges and a lock on the hood
    b.rides("hood lock ~", { let p = FORM.top(1.560, 0.330, 0.0); turned(p, FORM.out(p), &[[0.0, 0.017], [0.004, 0.016], [0.006, 0.0]], 28).with(&boxed(p + Vec3::Y * 0.010, [0.018, 0.005, 0.004], 0.003)) }, Finish::Chrome, 0.1, "hood");
}

fn wheels(b: &mut Bench, s: &Spider) {
    b.stage = 6;
    let (rim, wires, nut) = wire_wheel();
    for (axle, group, x, track) in [("front", "front ~ corner", FORM.axle, s.track[0]), ("rear", "rear axle", FORM.rear, s.track[1])] {
        shoe(b, axle, group, c(x, track * 0.5, TYRE.hub), TYRE, (rim.clone(), Finish::Silver), vec![("wires", wires.clone(), Finish::Brushed), ("spinner", nut.clone(), Finish::Chrome)], [9.0, 7.5]);
    }
    let lie = bevy_math::Quat::from_rotation_z(PI * 0.5);
    b.lump("spare wheel", Tyre { hub: 0.330, ..TYRE }.mesh().with(&rim).with(&wires).turned(lie).map(|p| Vec3::new(p.x * 0.92, p.y * 0.85, p.z * 0.92)).moved(c(3.300, 0.0, 0.560)), Finish::Rubber, 13.0, "spare wheel");
    b.bolt("spare wheel", "boot floor", c(3.300, 0.18, 0.490), 7.0);
}

const HOOD_AT: f32 = 0.325;

fn cabin(b: &mut Bench, s: &Spider, toe: Vec3) {
    b.stage = 5;
    let fl = s.floor;
    let seat = Bucket { front: c(1.790, HOOD_AT, 0.415), wide: 0.222, tall: 0.455, lean: 0.200, sewn: Sewn::Along, rest: Rest::None, hug: 0.044, kg: 11.0 };
    bucket(b, &seat, fl + 0.012);
    seat_back(b, &seat);
    for x in [1.90, 2.16] {
        for y in [0.21, 0.44] {
            b.bolt("seat shell ~", "floor", c(x, y, fl + 0.02), 8.0);
        }
    }
    let on = |x: f32, y: f32, up: f32| c(x, y, s.floor_at(x, y) + up);
    b.rides("carpet", Mesh::grid(60, 80, |a, t| { let x = 1.450 + 1.110 * a; let y = (s.edge(x.max(1.6), fl + 0.06, 0.110).x) * (2.0 * t - 1.0); on(x, y, 0.014) }), Finish::Carpet, 5.0, "floor");
    b.rides("toe board", Mesh::grid(20, 60, |a, t| { let y = 0.56 * (2.0 * t - 1.0); c(1.450 - 0.012 * a, y, s.floor_at(1.45, y) + 0.014 + 0.30 * a) }), Finish::Carpet, 1.5, "bulkhead");
    b.rides("rear carpet", Mesh::grid(30, 60, |a, t| { let z = fl + 0.02 + 0.440 * a; let y = 0.560 * (2.0 * t - 1.0); c(2.575 + 0.080 * a, y, z.max(s.floor_at(2.58, y) + 0.01)) }), Finish::Carpet, 2.0, "seat wall");
    b.rides("sill plate ~", Mesh::grid(50, 8, |a, t| { let x = 1.930 + 0.620 * a; let y = s.edge(x, fl + 0.12, 0.030).x; c(x, y - 0.085 * (1.0 - t), fl + 0.118 + 0.0015 * (t * 40.0).sin()) }).flipped(), Finish::Brushed, 0.5, "sill ~");
    b.rides("kick panel ~", Mesh::grid(20, 24, |a, t| s.edge(1.460 + 0.370 * a, fl + 0.05 + 0.40 * t, 0.115)).flipped(), Finish::Leather, 0.7, "hinge post ~");
    b.rides("wiring loom", bead(&path(&[c(1.480, -0.48, 0.74), c(1.480, 0.0, 0.76), c(1.480, 0.48, 0.74)], 0.02), 0.010, 0.010, false), Finish::Black, 4.0, "scuttle beam");
    // a padded edge all round the back of the cockpit
    let roll: Vec<Vec3> = [[2.470f32, 0.600f32], [2.610, 0.544], [2.678, 0.420], [2.690, 0.20], [2.690, 0.0], [2.690, -0.20], [2.678, -0.420], [2.610, -0.544], [2.470, -0.600]].iter().map(|q| { let p = FORM.top(q[0] + 0.012, q[1].abs() + 0.006, 0.0); c(q[0] - 0.004, q[1], p.y - 0.006) }).collect();
    b.rides("cockpit roll", bead(&path(&roll, 0.02), 0.012, 0.012, false), Finish::Black, 0.6, "deck beam");

    // dash: a flat board from side to side under a padded roll
    let low = |y: f32| 0.640 + 0.030 * (y / 0.58f32).powi(2);
    let face_x = |y: f32| 1.930 - 0.050 * (y.abs() / 0.58f32).powf(3.0);
    let dash = Mesh::grid(70, 130, |a, t| {
        let y = 0.585 * (2.0 * t - 1.0);
        let h = FORM.top(1.880, y.abs(), 0.0).y - 0.014;
        let x = face_x(y);
        let bend = Curve::new(&[[1.780, h - 0.030], [x - 0.080, h - 0.012], [x - 0.030, h - 0.002], [x - 0.008, h - 0.004], [x, h - 0.018], [x, h - 0.045], [x, 0.5 * (h + low(y))], [x, low(y) + 0.020], [x - 0.012, low(y)], [x - 0.090, low(y) - 0.004]]);
        let [q, z] = bend.at(bend.len() * a);
        c(q, y, z)
    });
    b.sheet("dash", dash, Finish::Rubber, 1.4, 5.0, &alloy());
    b.weld("dash", "scuttle panel", 0.05, 0.06, 6.0);
    b.weld("dash", "hinge post ~", 0.22, 0.05, 7.0);
    let lip: Vec<Vec3> = (0..=60).map(|i| { let y = 0.560 * (i as f32 / 30.0 - 1.0); let x = 1.876 + 0.030 * (y.abs() / 0.56).powi(4); let p = FORM.top(x - 0.006, y.abs(), 0.0); c(x + 0.002, y, p.y - 0.005) }).collect();
    b.rides("scuttle roll", bead(&lip, 0.011, 0.011, false), Finish::Rubber, 0.4, "scuttle panel");
    // every dial at its own place, u to the right of x = HOOD_AT
    let on = Face { o: c(1.9335, HOOD_AT, 0.735), lean: 0.0 };
    let mut k = Board::default();
    let turn = 2.30;
    let speeds: Vec<String> = (0..=8).map(|i| (i * 20).to_string()).collect();
    let says: Vec<&str> = speeds.iter().map(String::as_str).collect();
    let big = [[-0.112f32, 0.008f32], [0.100, 0.008]];
    let small = [[0.205f32, 0.052f32], [0.276, 0.056], [0.347, 0.056], [0.240, -0.014], [0.311, -0.014], [0.276, -0.074]];
    k.dial(&Dial { x: big[0][0], y: big[0][1], r: 0.049, sweep: [-turn, turn], marks: 9, steps: 5, says: &["0", "10", "20", "30", "40", "50", "60", "70", "80"], needle: 0.0, red: 0.81 });
    k.dial(&Dial { x: big[1][0], y: big[1][1], r: 0.049, sweep: [-turn, turn], marks: 9, steps: 4, says: &says, needle: 0.0, red: 2.0 });
    let says = [(["40", "", "110"], 0.3f32), (["0", "", "100"], 0.05), (["E", "", "F"], 0.6), (["30", "", "110"], 0.3), (["-", "", "+"], 0.5)];
    for ([x, y], (text, at)) in small.into_iter().zip(says) {
        k.dial(&Dial { x, y, r: 0.0255, sweep: [-1.5, 1.5], marks: 3, steps: 3, says: &text, needle: at, red: 2.0 });
    }
    k.dial(&Dial { x: small[5][0], y: small[5][1], r: 0.0225, sweep: [0.0, TAU * 0.9999], marks: 13, steps: 1, says: &["12", "", "", "3", "", "", "6", "", "", "9", "", ""], needle: 0.36, red: 2.0 });
    k.fit(b, "instruments", on.at(0.0, 0.0, 0.0012), on.out(), "dash");
    let mut rims = Mesh::default();
    for ([x, y], q) in big.iter().map(|p| (*p, 0.0535f32)).chain(small.iter().map(|p| (*p, 0.0295))) {
        rims.add(&turned(on.at(x, y, 0.0), on.out(), &[[0.0, q * 1.07], [0.009, q * 1.06], [0.013, q * 1.0], [0.008, q * 0.955], [0.002, q * 0.945]], 56));
    }
    b.rides("instrument rims", rims, Finish::Chrome, 0.4, "dash");
    let knob = |p: Vec3, q: f32| turned(p, on.out(), &[[0.0, q * 1.35], [0.003, q * 1.3], [0.004, q * 0.55], [0.014, q * 0.5], [0.016, q * 0.95], [0.022, q], [0.027, q * 0.9], [0.028, 0.0]], 28);
    let knobs = [[0.205f32, -0.074f32], [0.345, -0.074], [0.392, -0.020], [0.392, 0.020], [0.170, -0.050]].iter().fold(Mesh::default(), |m, q| m.with(&knob(on.at(q[0], q[1], 0.0), 0.0085)));
    let flips = [-0.035f32, -0.006, 0.023].iter().fold(Mesh::default(), |m, u| m.with(&turned(on.at(*u, 0.045, 0.0), on.out(), &[[0.0, 0.0085], [0.004, 0.0075], [0.005, 0.0]], 20)).with(&rod(on.at(*u, 0.045, 0.004), on.at(*u, 0.036, 0.020), 0.0028)));
    b.rides("dash knobs", knobs.with(&flips), Finish::Chrome, 0.3, "dash");
    // the lid of the glove box, its lock, and a rail to hold on to
    let o = Face { o: c(1.9335, -0.310, 0.735), lean: 0.0 };
    let lid = ring(&[[-0.180, -0.066], [0.180, -0.062], [0.182, 0.020], [0.120, 0.052], [-0.140, 0.066], [-0.180, 0.050]], 0.030, 0.008);
    let bend = |q: &Vec2, d: f32| { let p = o.at(q.x, q.y, d); Vec3::new(p.x, p.y, p.z + (1.930 - face_x(p.x))) };
    let mid = lid.iter().sum::<Vec2>() / lid.len() as f32;
    let m = lid.len();
    b.rides("glove box lid", Mesh::grid(20, m, |a, t| { let q = mid.lerp(lid[((t * m as f32).round() as usize) % m], a); bend(&q, 0.0065 - 0.004 * a.powi(8)) }).weld(1e-5).both(), Finish::Black, 0.6, "dash");
    b.rides("glove box edge", bead(&lid.iter().map(|q| bend(q, 0.002)).collect::<Vec<_>>(), 0.0026, 0.0026, true), Finish::Rubber, 0.1, "dash");
    b.rides("glove box lock", turned(bend(&Vec2::new(-0.130, 0.0), 0.006), on.out(), &[[0.0, 0.013], [0.006, 0.012], [0.008, 0.0]], 28), Finish::Chrome, 0.1, "dash");
    let hold: Vec<Vec3> = [[0.110f32, 0.080f32, 0.004f32], [0.112, 0.078, 0.034], [0.150, 0.066, 0.044], [0.215, 0.036, 0.040], [0.232, 0.026, 0.004]].iter().map(|q| bend(&Vec2::new(q[0], q[1]), q[2])).collect();
    b.rides("grab handle", Mesh::tube(&path(&hold, 0.006), 0.0065, 16), Finish::Chrome, 0.2, "dash");

    // the tunnel, the lever in its boot under a round plate, and the brake beside it
    b.rides("tunnel cover", Mesh::grid(60, 60, |a, t| {
        let x = 1.470 + 1.100 * a;
        let u = (2.0 * t - 1.0) * 2.0;
        let h = 0.500 - 0.040 * ease(1.9, 2.5, x);
        if u.abs() < 1.0 { c(x, 0.095 * u, h - 0.010 * u * u) } else { let v = u.abs() - 1.0; let y = 0.095 + 0.085 * v; c(x, y * u.signum(), h - 0.010 + (s.floor_at(x, y) + 0.016 - h + 0.010) * v.powf(0.7)) }
    }), Finish::Carpet, 2.5, "floor");
    let foot = c(1.960, 0.0, 0.500);
    b.rides("gear plate", turned(foot, Vec3::Y, &[[0.0, 0.074], [0.004, 0.073], [0.006, 0.066], [0.006, 0.050]], 60).with(&(0..6).fold(Mesh::default(), |m, i| { let (sn, cs) = (i as f32 / 6.0 * TAU).sin_cos(); m.with(&turned(foot + Vec3::new(0.062 * cs, 0.005, 0.062 * sn), Vec3::Y, &[[0.0, 0.005], [0.003, 0.004], [0.004, 0.0]], 12)) })), Finish::Chrome, 0.3, "floor");
    stick(b, foot + Vec3::Y * 0.004, 0.190, (0.022, Finish::Black), true, "floor");
    let p = c(2.080, -0.118, 0.470);
    b.rides("hand brake", rod(p, p + Vec3::new(0.0, 0.170, -0.045), 0.0085).with(&rod(p + Vec3::new(0.0, 0.085, -0.0225), p + Vec3::new(0.0, 0.172, -0.0455), 0.0115)).with(&turned(p + Vec3::new(0.0, 0.170, -0.045), Vec3::new(0.0, 1.0, -0.26), &[[0.0, 0.0115], [0.004, 0.006], [0.010, 0.006], [0.013, 0.0]], 20)), Finish::Chrome, 0.6, "floor");

    // the wheel: a riveted wooden rim on three slotted arms
    let axis = Vec3::new(0.0, 0.24, -1.0).normalize();
    let hub = c(2.080, HOOD_AT, 0.800);
    let foot = c(1.435, HOOD_AT - 0.01, 0.640);
    helm(b, &Helm { at: hub, axis, r: 0.196, grip: 0.0118, spokes: &[0.0, 1.72, -1.72], broad: 0.030, slot: true, flat: 0.0, rim: Finish::Wood, arms: Finish::Brushed, pad: 0.042 }, foot, toe);
    b.inner("horn ring", turned(hub - axis * 0.018, axis, &[[0.0, 0.0480], [0.012, 0.0475], [0.016, 0.0445], [0.013, 0.0405], [0.009, 0.0400]], 56), Finish::Chrome, 0.1, "steering wheel");
    let (dn, sd) = ((Vec3::NEG_Y - axis * axis.dot(Vec3::NEG_Y)).normalize(), Vec3::X);
    b.inner("wheel rivets", (0..15).fold(Mesh::default(), |m, i| { let (sn, cs) = ((i as f32 + 0.5) / 15.0 * TAU).sin_cos(); m.with(&turned(hub + (dn * cs + sd * sn) * 0.196 + axis * 0.0114, axis, &[[0.0, 0.0044], [0.0012, 0.0036], [0.0016, 0.0]], 14)) }), Finish::Brushed, 0.05, "steering wheel");
    b.bolt_once("steering column", "bulkhead", foot, 9.0);
    b.bolt_once("steering column", "dash", hub - axis * 0.17, 9.0);
    pedals(b, c(1.580, HOOD_AT - 0.105, fl + 0.120), 3, 0.105, "bulkhead");
    // latch and pull inside the doors
    let inner = |x: f32, z: f32, d: f32| FORM.side(x, z, -0.050) - Vec3::X * (casing(Vec3::new(x, 0.8, z)) + d);
    let w = inner(2.440, 0.665, 0.002);
    b.rides("inner door handle ~", turned(w, Vec3::NEG_X, &[[0.0, 0.017], [0.010, 0.015], [0.013, 0.0]], 24).with(&rod(w - Vec3::X * 0.012, w + Vec3::new(-0.020, 0.004, 0.075), 0.0055)), Finish::Chrome, 0.2, "door casing ~");
    b.rides("door pull ~", bead(&path(&[inner(2.090, 0.650, 0.001), inner(2.115, 0.652, 0.012), inner(2.200, 0.654, 0.016), inner(2.285, 0.654, 0.012), inner(2.310, 0.654, 0.001)], 0.008), 0.0035, 0.0110, false), Finish::Leather, 0.1, "door casing ~");
    // the mirror stands on the scuttle
    let foot = FORM.top(1.775, 0.0, 0.0) + Vec3::Y * 0.002;
    let m = foot + Vec3::new(0.0, 0.110, -0.030);
    b.rides("mirror", boxed(m, [0.078, 0.024, 0.009], 0.010).with(&rod(foot - Vec3::Y * 0.02, m + Vec3::Z * 0.008, 0.005)), Finish::Chrome, 0.3, "dash");
    b.rides("mirror face", boxed(m - Vec3::Z * 0.0092, [0.073, 0.019, 0.001], 0.001), Finish::Mirror, 0.05, "dash");
}

fn make() -> (Vec<Piece>, Vec<Fix>) {
    let mut b = Bench::default();
    let k = coat();
    let s = &k.on;
    s.build(&mut b);
    let crank = [0.330, 0.410];
    s.power(&mut b, crank, 0.86, 0.90, &["cooling compressor", "steering pump"], |n, f| if n.contains("rocker cover") { Finish::Alloy } else if n.contains("air cleaner") { Finish::Chrome } else if f == Finish::Paint { Finish::Black } else { f });
    s.bay(&mut b, 0.230);
    let toe = s.front_legs(&mut b, 0.145);
    s.free_axle(&mut b, crank[1], 0.140);
    s.exhausts(&mut b, crank, 0.225, [3.790, 0.430, 0.318]);
    s.tank(&mut b, c(2.880, 0.0, 0.660), [0.300, 0.085, 0.120], FORM.top(2.840, 0.150, -0.02), 58.0, "boot floor");
    wheels(&mut b, s);
    let m = k.dress(&mut b);
    face(&mut b, &m.nose);
    stern_parts(&mut b, &m.tail);
    trim(&mut b);
    cabin(&mut b, s, toe);
    // hood hinged at the nose, boot lid under the filler
    b.bolt("hood frame", "nose panel", FORM.top(0.870, 0.20, -0.020), 12.0);
    b.bolt("hood frame", "scuttle panel", FORM.top(1.655, 0.25, -0.020), 10.0);
    b.bolt("boot lid frame", "deck panel", FORM.top(2.940, 0.22, -0.020), 12.0);
    b.bolt("boot lid frame", "tail panel", FORM.back(0.20, 0.440, -0.020), 9.0);
    b.done()
}
