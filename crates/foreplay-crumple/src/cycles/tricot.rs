// SPDX-License-Identifier: MPL-2.0
//! Tricot: a Japanese scooter of 1986, all wedges and flat planes. A lamp that stands up out of its
//! nose, a dash of glowing segments, slats, vents, and a saddle on two levels.

use super::{Cycle, Stand, Ways};
use super::kit::{Cover, bent, Fit, Guard, slab, Head, Tread, Tubes, Tyre, cable, casting, disc, fins, grip, hex, hexes, lever, outward, pipe, plastic, pod, rim, shock, tube_steel};
use super::moto::{cast, panel};
use crate::kit::{Bench, Car, Drives, Finish, Piece, Trim, at, blob, boxed, rod, turned};
use crate::rig::Fix;
use crate::shape::{Mesh, ease, path};
use crate::works::glide;
use bevy_math::{Vec2, Vec3};
use std::f32::consts::TAU;

const HEAD: Head = Head::new(26.0, 0.078, -0.022);
const BASE: f32 = 1.199;
const TYRE: Tyre = Tyre { r: 0.216, wide: 0.092, bead: 0.1290, sag: 0.004, tread: Tread::Sport };

pub const CYCLE: Cycle = Cycle {
    car: Car {
        name: "tricot",
        trim: Trim { paint: [0.250, 0.350, 0.490], second: [0.045, 0.050, 0.058], metal: 0.65, seats: [0.02; 3], carpet: [0.02; 3] },
        weighs: 116.0,
        drives: Drives { low: false, top_speed: 28.5, to_sixty: 19.0, grip: 0.8, front_drive: 0.0, redline_rpm: 8000.0, drag_area: 0.58, spring: 15_000.0 },
        make,
    },
    fit: Fit {
        seat: Vec3::new(0.0, 0.767, -0.860),
        grip: Vec3::new(0.272, 0.985, -0.432),
        peg: Vec3::new(0.130, 0.252, -0.440),
        head: Vec3::new(0.0, 0.80, -0.312_19),
        up: Vec3::new(0.0, 0.898_794, -0.438_371),
        cranks: None,
        springs: [0.070, 0.080],
    },
    ways: Ways { stand: Stand::Centre, dirt: false, turns: None, fixed: false },
};

/// The nose: rows from the bumper up to the deck, each from its rear edge on the left to the middle.
fn nose() -> Cover {
    Cover::both(&[
        &[[-0.050, 0.202, 0.330], [-0.160, 0.158, 0.330], [-0.278, 0.078, 0.330], [-0.292, 0.0, 0.330]],
        &[[-0.060, 0.208, 0.404], [-0.180, 0.164, 0.404], [-0.304, 0.084, 0.404], [-0.322, 0.0, 0.404]],
        &[[-0.030, 0.206, 0.440], [-0.152, 0.164, 0.440], [-0.268, 0.088, 0.444], [-0.290, 0.0, 0.446]],
        &[[0.090, 0.206, 0.586], [0.004, 0.166, 0.586], [-0.082, 0.102, 0.588], [-0.108, 0.0, 0.590]],
        &[[0.198, 0.194, 0.720], [0.134, 0.158, 0.722], [0.066, 0.098, 0.728], [0.038, 0.0, 0.734]],
        &[[0.271, 0.168, 0.810], [0.222, 0.136, 0.816], [0.170, 0.084, 0.824], [0.146, 0.0, 0.830]],
        &[[0.300, 0.140, 0.846], [0.262, 0.112, 0.850], [0.222, 0.070, 0.856], [0.200, 0.0, 0.862]],
    ], [0.16, 0.30], at(0.300, 0.0, 0.450))
}

/// The dark slab behind it that faces the rider's knees: from its outer edge inwards.
fn shield() -> Cover {
    Cover::both(&[
        &[[-0.048, 0.204, 0.336], [-0.020, 0.212, 0.334], [0.060, 0.208, 0.330], [0.072, 0.130, 0.330], [0.076, 0.0, 0.330]],
        &[[-0.026, 0.204, 0.442], [0.006, 0.214, 0.440], [0.112, 0.211, 0.430], [0.126, 0.132, 0.430], [0.130, 0.0, 0.430]],
        &[[0.092, 0.204, 0.586], [0.120, 0.214, 0.584], [0.206, 0.211, 0.580], [0.228, 0.120, 0.580], [0.262, 0.0, 0.580]],
        &[[0.200, 0.192, 0.720], [0.222, 0.202, 0.718], [0.280, 0.198, 0.714], [0.304, 0.114, 0.714], [0.342, 0.0, 0.714]],
        &[[0.273, 0.166, 0.810], [0.288, 0.174, 0.808], [0.322, 0.168, 0.804], [0.346, 0.100, 0.806], [0.384, 0.0, 0.806]],
    ], [0.14, 0.22], at(0.0, 0.0, 0.560))
}

/// The painted tail over the band, from the louvres round to the lamps.
fn tail() -> Cover {
    Cover::both(&[
        &[[0.800, 0.182, 0.346], [0.960, 0.190, 0.378], [1.200, 0.186, 0.424], [1.400, 0.164, 0.462], [1.496, 0.120, 0.480], [1.520, 0.0, 0.484]],
        &[[0.872, 0.176, 0.460], [1.000, 0.182, 0.490], [1.200, 0.176, 0.526], [1.370, 0.152, 0.560], [1.458, 0.110, 0.572], [1.476, 0.0, 0.574]],
        &[[0.945, 0.154, 0.572], [1.060, 0.158, 0.600], [1.216, 0.150, 0.652], [1.352, 0.126, 0.712], [1.412, 0.090, 0.730], [1.424, 0.0, 0.732]],
        &[[0.952, 0.146, 0.584], [1.070, 0.146, 0.634], [1.226, 0.136, 0.708], [1.344, 0.114, 0.776], [1.400, 0.080, 0.806], [1.412, 0.0, 0.810]],
    ], [0.14, 0.24], at(1.150, 0.0, 0.450))
}

/// The slanting painted strip with the louvres, just ahead of the tail; left side.
fn louvres() -> Cover {
    Cover::new(vec![
        vec![at(0.805, 0.190, 0.232), at(0.752, 0.186, 0.232), at(0.738, 0.168, 0.232)],
        vec![at(0.872, 0.182, 0.400), at(0.818, 0.180, 0.400), at(0.804, 0.162, 0.400)],
        vec![at(0.954, 0.156, 0.586), at(0.900, 0.154, 0.590), at(0.886, 0.138, 0.592)],
    ], [0.12, 0.20], at(1.000, 0.0, 0.400))
}

/// Dark covers under the saddle, from the louvres forward to the middle.
fn middle() -> Cover {
    Cover::both(&[
        &[[0.752, 0.174, 0.236], [0.690, 0.134, 0.238], [0.632, 0.112, 0.240], [0.622, 0.0, 0.240]],
        &[[0.772, 0.172, 0.316], [0.706, 0.128, 0.316], [0.644, 0.104, 0.316], [0.634, 0.0, 0.316]],
        &[[0.866, 0.152, 0.540], [0.790, 0.120, 0.540], [0.726, 0.096, 0.540], [0.716, 0.0, 0.540]],
        &[[0.900, 0.142, 0.612], [0.790, 0.124, 0.612], [0.690, 0.104, 0.612], [0.672, 0.0, 0.612]],
        &[[0.920, 0.136, 0.660], [0.790, 0.124, 0.650], [0.684, 0.104, 0.640], [0.664, 0.0, 0.640]],
    ], [0.12, 0.26], at(0.900, 0.0, 0.420))
}

fn make() -> (Vec<Piece>, Vec<Fix>) {
    let mut b = Bench::default();
    let x = Vec3::X;
    let (front, rear) = (at(0.0, 0.0, TYRE.hub()), at(BASE, 0.0, TYRE.hub()));
    // hidden under the plastic: one tube down from the head, two back under the floor and up
    let mut t = Tubes::new(Finish::Black, tube_steel());
    t.put(&mut b, "head tube", &[HEAD.axis(0.620), HEAD.axis(0.850)], 0.0270, 3.0);
    t.put(&mut b, "frame down tube", &[HEAD.axis(0.760) + at(0.010, 0.0, 0.0), at(0.265, 0.0, 0.420), at(0.290, 0.0, 0.265), at(0.360, 0.0, 0.215), at(0.440, 0.0, 0.210)], 0.0240, 2.4);
    t.put(&mut b, "frame rail ~", &[at(0.400, 0.010, 0.212), at(0.460, 0.090, 0.210), at(0.660, 0.110, 0.214), at(0.780, 0.116, 0.330), at(0.880, 0.120, 0.520), at(1.050, 0.110, 0.600), at(1.300, 0.090, 0.636), at(1.385, 0.076, 0.645)], 0.0150, 2.2);
    t.put(&mut b, "frame cross tube", &[at(0.800, -0.118, 0.368), at(0.800, 0.118, 0.368)], 0.0140, 2.2);
    t.put(&mut b, "frame tail tube", &[at(1.370, -0.080, 0.643), at(1.370, 0.080, 0.643)], 0.0120, 2.0);
    t.braze(&mut b, 26.0);
    b.stage = 1;
    engine(&mut b, rear);
    b.stage = 2;
    steering(&mut b, front);
    b.stage = 3;
    for (end, c) in [("front", front), ("rear", rear)] {
        let g = format!("{end} wheel");
        b.lump(&format!("{end} tyre"), TYRE.mesh().moved(c), Finish::Rubber, 2.8, &g);
        b.lump(&format!("{end} wheel casting"), rim(TYRE.bead, 0.0340, 0.020).with(&cast(5, [0.052, 0.034], TYRE.bead - 0.012, [0.0210, 0.0150], 0.0150, 0.1)).moved(c), Finish::Silver, 3.0, &g);
        b.inner(&format!("{end} wheel drum"), turned(c - x * 0.052, x, &[[0.0, 0.0], [0.0, 0.066], [0.006, 0.070], [0.030, 0.070], [0.034, 0.060], [0.034, 0.0]], 60).with(&hexes(&(0..5).map(|i| { let (s, k) = ((i as f32 + 0.1) / 5.0 * TAU).sin_cos(); c + Vec3::new(0.034, 0.036 * k, 0.036 * s) }).collect::<Vec<_>>(), x, 0.0058)), Finish::Black, 1.6, &g);
        b.inner(&format!("{end} axle"), rod(c - x * 0.098, c + x * 0.098, 0.0075).with(&hex(c + x * 0.092, x, 0.0100)).with(&hex(c - x * 0.092, -x, 0.0100)), Finish::Steel, 0.4, &g);
    }
    front_body(&mut b, front);
    floor(&mut b);
    rear_body(&mut b);
    seat(&mut b);
    b.done()
}

fn front_body(b: &mut Bench, front: Vec3) {
    let hard = plastic();
    b.stage = 4;
    let (n, s) = (nose(), shield());
    b.sheet("nose", n.all([90, 120], -0.0026, 0.0026), Finish::Paint, 2.6, 3.0, &hard);
    // two rubber bands round the front with a groove of paint between them
    let band = |a: [f32; 2], lift: f32, thick: f32| n.part(a, [0.03, 5.97], [6, 140], lift, thick);
    b.rides("nose bumper", band([1.02, 1.30], 0.0005, 0.0120).with(&band([0.68, 0.98], 0.0005, 0.0140)), Finish::Black, 0.8, "nose");
    b.rides("nose bumper line", band([0.99, 1.01], 0.0010, 0.0080), Finish::Silver, 0.1, "nose");
    b.rides("nose side markers ~", n.part([0.66, 1.34], [0.10, 0.62], [10, 16], 0.0060, 0.0170), Finish::Black, 0.1, "nose");
    b.rides("nose side marker lamps ~", n.part([0.76, 1.24], [0.16, 0.50], [8, 14], 0.0215, 0.0040), Finish::Amber, 0.05, "nose");
    // five deep slats between the ridges, each bent down in the middle
    let across = |y: f32| 2.10 + 1.80 * y;
    let slat = |k: f32, lift: f32, deep: f32, from: f32, to: f32| n.piece([6, 60], lift, deep, |x, y| [2.16 + 0.150 * (k + from + (to - from) * x) + 0.16 * (2.0 * y - 1.0).powi(2) * (1.0 - k / 7.0), across(y)]);
    b.rides("nose grille back", n.piece([20, 60], 0.0004, 0.0008, |x, y| [2.12 + 0.82 * x, across(y)]), Finish::Under, 0.05, "nose");
    b.rides("nose grille", (0..5).fold(Mesh::default(), |m, i| { let k = i as f32; m.with(&n.piece([8, 60], 0.0, 0.0024, |x, y| [2.17 + 0.150 * (k + 0.88 * x) + 0.12 * (2.0 * y - 1.0).powi(2) * (1.0 - k / 5.0), across(y)]).map(|p| p)).with(&slat(k, 0.0024, 0.0100, 0.56, 0.86)) }), Finish::Black, 0.4, "nose");
    // the seam under the hood, and vents of fine black slats in each flank
    b.rides("nose seam", n.part([2.975, 2.995], [0.02, 5.98], [2, 140], 0.0002, 0.0008), Finish::Under, 0.02, "nose");
    let vent = |x: f32, y: f32| [2.18 + 0.70 * x, 0.10 + (0.62 + 0.42 * (1.0 - x)) * y];
    b.rides("nose vent back ~", n.piece([16, 20], 0.0004, 0.0010, vent), Finish::Under, 0.05, "nose");
    b.rides("nose vents ~", (0..9).fold(Mesh::default(), |m, i| m.with(&n.piece([3, 20], 0.0012, 0.0036, |x, y| vent((i as f32 + 0.25 + 0.5 * x) / 9.0, 0.03 + 0.94 * y)))), Finish::Black, 0.1, "nose");
    b.rides("nose pane ~", n.piece([16, 16], 0.0002, 0.0030, |x, y| [2.14 + 0.78 * x, 0.76 + 0.42 * (1.0 - x) + 0.62 * y]), Finish::Paint, 0.1, "nose");
    // the lamp: a rounded square of glass that has come up out of the hood with its lid
    let lamp = |u: f32, y: f32, h: f32| at(u + 0.12 * (h - 0.770), y, h);
    let box_ = |half: f32, lo: f32, hi: f32, r: f32| -> Vec<Vec3> {
        (0..64).map(|i| { let (s, c) = (i as f32 / 64.0 * TAU).sin_cos(); let e = |v: f32| v.abs().powf(r).copysign(v); Vec3::new(half * e(c), 0.5 * (lo + hi) + 0.5 * (hi - lo) * e(s), 0.0) }).collect()
    };
    let ring = |half: f32, lo: f32, hi: f32, u0: f32, u1: f32, wall: f32| {
        let (o, i) = (box_(half, lo, hi, 0.34), box_(half - wall, lo + wall, hi - wall, 0.34));
        outward(Mesh::grid(4, 64, |a, t| { let j = (t * 64.0).round() as usize % 64; let k = (a * 4.0).round() as usize; let p = if k == 1 || k == 2 { o[j] } else { i[j] }; lamp(if k == 2 || k == 3 { u1 } else { u0 }, p.x, p.y) }).weld(1e-6))
    };
    b.rides("nose lamp frame", ring(0.082, 0.700, 0.830, 0.002, 0.040, 0.0095), Finish::Black, 0.4, "nose");
    let face = |u: f32, half: f32, lo: f32, hi: f32, deep: f32| outward(Mesh::grid(20, 64, |a, t| { let q = box_(half * a, 0.5 * (lo + hi) - 0.5 * (hi - lo) * a, 0.5 * (lo + hi) + 0.5 * (hi - lo) * a, 0.34)[(t * 64.0).round() as usize % 64]; lamp(u + deep * (1.0 - a * a), q.x, q.y) }).weld(1e-6).thick(0.0015));
    b.rides("nose lamp bowl", face(0.012, 0.073, 0.709, 0.821, 0.046).with(&turned(at(0.056, 0.0, 0.765), at(-1.0, 0.0, 0.0), &[[0.0, 0.012], [0.020, 0.012], [0.028, 0.007], [0.030, 0.0]], 24)), Finish::Chrome, 0.2, "nose");
    let glass = outward(Mesh::grid(40, 80, |a, t| { let (y, h) = (0.0735 * (2.0 * t - 1.0), 0.765 + 0.0565 * (2.0 * a - 1.0)); let e = ((y / 0.0735).abs().powi(6) + ((h - 0.765) / 0.0565).abs().powi(6)).powf(1.0 / 6.0).max(1.0); let (y, h) = (y / e, 0.765 + (h - 0.765) / e); lamp(0.003 - 0.0009 * (y * 520.0).sin().abs() - 0.004 * (1.0 - (y / 0.074).powi(2)), y, h) }).thick(0.0025));
    b.rides("nose lamp glass", glass, Finish::LampGlass, 0.35, "nose");
    // its lid: black brow in front, painted cheeks and roof falling back into the hood
    let lid = Cover::both(&[
        &[[0.012, 0.090, 0.690], [0.006, 0.092, 0.760], [0.004, 0.090, 0.838], [-0.004, 0.072, 0.852], [-0.010, 0.0, 0.858]],
        &[[0.034, 0.090, 0.700], [0.034, 0.092, 0.770], [0.034, 0.090, 0.840], [0.032, 0.072, 0.853], [0.030, 0.0, 0.859]],
        &[[0.150, 0.086, 0.790], [0.160, 0.086, 0.812], [0.170, 0.084, 0.838], [0.172, 0.068, 0.852], [0.172, 0.0, 0.860]],
    ], [0.10, 0.22], at(0.100, 0.0, 0.740));
    b.rides("nose lamp hood", lid.part([0.36, 2.0], [0.0, 8.0], [40, 80], -0.002, 0.002), Finish::Silver, 0.6, "nose");
    b.rides("nose lamp brow", lid.part([0.0, 0.40], [0.0, 8.0], [10, 80], -0.002, 0.005), Finish::Black, 0.2, "nose");
    // deck up to the column, dark
    let deck = Cover::both(&[&[[0.298, 0.139, 0.845], [0.222, 0.070, 0.855], [0.200, 0.0, 0.861]], &[[0.330, 0.132, 0.826], [0.300, 0.066, 0.868], [0.296, 0.0, 0.872]], &[[0.338, 0.120, 0.806], [0.376, 0.060, 0.832], [0.392, 0.0, 0.834]]], [0.2, 0.3], at(0.280, 0.0, 0.740));
    b.sheet("nose deck", deck.all([30, 50], -0.0026, 0.0026), Finish::Second, 2.6, 0.9, &hard);
    b.weld("nose deck", "nose", 0.03, 0.03, 2.5);
    b.bolt_once("nose deck", "head tube", at(0.300, 0.0, 0.850), 9.0);
    // the slab at the knees with its glove box, lock and hook
    b.sheet("leg shield panel", s.all([80, 130], -0.0028, 0.0028), Finish::Second, 2.8, 2.6, &hard);
    b.weld("leg shield panel", "nose", 0.05, 0.04, 2.5);
    b.weld("leg shield panel", "nose deck", 0.05, 0.04, 2.5);
    b.bolt_once("leg shield panel", "head tube", at(0.290, 0.0, 0.720), 9.0);
    b.bolt_once("leg shield panel", "frame down tube", at(0.140, 0.0, 0.430), 9.0);
    b.rides("leg shield locker", s.part([2.55, 3.72], [2.75, 5.25], [30, 50], 0.0004, 0.0050), Finish::Second, 0.4, "leg shield panel");
    let lock = s.p(3.50, 4.0) + s.out(3.50, 4.0) * 0.005;
    b.rides("leg shield lock", turned(lock, s.out(3.5, 4.0), &[[0.0, 0.0], [0.0, 0.0120], [0.005, 0.0110], [0.006, 0.0]], 28).with(&boxed(lock + s.out(3.5, 4.0) * 0.014, [0.0012, 0.010, 0.012], 0.001)), Finish::Chrome, 0.05, "leg shield panel");
    let hook = s.p(3.86, 3.4);
    b.rides("leg shield hook", cable(&[hook, hook + at(0.022, 0.0, -0.004), hook + at(0.034, 0.0, 0.010), hook + at(0.028, 0.0, 0.026)], 0.0036), Finish::Black, 0.05, "leg shield panel");
    // the hump over the frame and the water hoses, between the feet
    let hump = Cover::both(&[
        &[[0.080, 0.150, 0.262], [0.320, 0.128, 0.254], [0.392, 0.086, 0.254], [0.404, 0.0, 0.254]],
        &[[0.120, 0.132, 0.420], [0.262, 0.112, 0.420], [0.326, 0.076, 0.420], [0.338, 0.0, 0.420]],
        &[[0.206, 0.112, 0.560], [0.246, 0.100, 0.562], [0.282, 0.072, 0.566], [0.292, 0.0, 0.566]],
        &[[0.226, 0.104, 0.590], [0.234, 0.096, 0.606], [0.240, 0.070, 0.622], [0.244, 0.0, 0.626]],
    ], [0.10, 0.28], at(0.180, 0.0, 0.340));
    b.sheet("leg shield tunnel", hump.all([60, 60], -0.0026, 0.0026), Finish::Second, 2.6, 1.0, &hard);
    b.weld("leg shield tunnel", "leg shield panel", 0.05, 0.04, 2.5);
    // brake pedal by the right foot
    b.rides("brake pedal", cable(&[at(0.240, -0.120, 0.246), at(0.226, -0.134, 0.290), at(0.232, -0.140, 0.322)], 0.0060).with(&turned(at(0.232, -0.140, 0.320), at(0.5, 0.0, 0.86), &[[0.0, 0.0], [0.0, 0.026], [0.006, 0.027], [0.009, 0.022], [0.009, 0.0]], 40)), Finish::Black, 0.4, "leg shield tunnel");
    // black mudguard hung under the nose
    let g = Guard { hub: front, from: 6.0, to: 190.0, rows: &[[6.0, 0.246, 0.060, 0.205], [40.0, 0.252, 0.068, 0.180], [90.0, 0.258, 0.070, 0.165], [140.0, 0.254, 0.070, 0.170], [190.0, 0.246, 0.062, 0.200]], crown: 0.024 };
    b.sheet("front mudguard", g.mesh().thick(0.0024), Finish::Black, 2.4, 1.0, &hard);
}

fn floor(b: &mut Bench) {
    let hard = plastic();
    // flat under the feet, then up into the nose
    let board = Cover::both(&[
        &[[0.075, 0.196, 0.336], [0.075, 0.120, 0.334], [0.075, 0.0, 0.334]],
        &[[0.315, 0.196, 0.214], [0.305, 0.120, 0.236], [0.305, 0.0, 0.236]],
        &[[0.500, 0.196, 0.218], [0.500, 0.120, 0.240], [0.500, 0.0, 0.240]],
        &[[0.760, 0.186, 0.228], [0.700, 0.120, 0.244], [0.690, 0.0, 0.244]],
    ], [0.18, 0.2], at(0.400, 0.0, 0.100));
    b.sheet("floor", board.all([60, 60], -0.003, 0.003), Finish::Second, 3.0, 2.4, &hard);
    b.bolt("floor", "frame rail ~", at(0.500, 0.094, 0.226), 9.0);
    b.bolt("floor", "frame rail ~", at(0.640, 0.105, 0.226), 9.0);
    b.weld("floor", "leg shield panel", 0.06, 0.04, 2.5);
    b.weld("floor", "leg shield tunnel", 0.05, 0.04, 2.5);
    // mats: ribs across on the slope and in chevrons on the flat
    let ribs = (0..26).fold(Mesh::default(), |m, i| { let a = 0.35 + 0.098 * i as f32; m.with(&board.piece([2, 16], 0.0002, 0.0032, |x, y| [a + 0.050 * x + 0.05 * (2.0 * y - 1.0).abs(), 0.14 + 0.80 * y])) });
    b.rides("floor ribs", ribs.clone().with(&ribs.mirrored()), Finish::Rubber, 0.8, "floor");
    // the painted rail below: level under the feet, then up to the bumper
    let line = bent(&[at(-0.070, 0.194, 0.366), at(0.010, 0.206, 0.352), at(0.300, 0.206, 0.182), at(0.640, 0.206, 0.192), at(0.870, 0.188, 0.206)], 0.030);
    b.sheet("sill ~", Mesh::sweep(&line, &slab(0.0290, 0.0125, 28), true, false, |_| Vec3::X, |_| 1.0), Finish::Paint, 2.6, 0.8, &hard);
    b.weld("sill ~", "floor", 0.035, 0.03, 2.5);
    b.weld("sill ~", "nose", 0.05, 0.03, 2.5);
    b.rides("floor belly", casting(&[[0.340, 0.172], [0.350, 0.226], [0.660, 0.230], [0.680, 0.186], [0.640, 0.164], [0.380, 0.158]], -0.170, 0.170, 0.012, 0.0), Finish::Black, 1.0, "floor");
}

fn rear_body(b: &mut Bench) {
    let hard = plastic();
    let (t, l, m) = (tail(), louvres(), middle());
    b.sheet("body", t.all([70, 150], -0.0028, 0.0028), Finish::Paint, 2.8, 5.2, &hard);
    b.sheet("body middle", m.all([80, 90], -0.0028, 0.0028), Finish::Second, 2.8, 2.6, &hard);
    b.sheet("body louvre ~", l.all([60, 24], -0.0028, 0.0028), Finish::Paint, 2.8, 0.5, &hard);
    b.weld("body louvre ~", "body", 0.05, 0.03, 2.5);
    b.weld("body louvre ~", "body middle", 0.05, 0.03, 2.5);
    b.weld("body middle", "floor", 0.06, 0.04, 2.5);
    b.bolt("body", "frame rail ~", at(1.000, 0.140, 0.560), 9.0);
    b.bolt("body", "frame rail ~", at(1.200, 0.130, 0.610), 9.0);
    b.bolt("body", "frame rail ~", at(1.340, 0.110, 0.640), 9.0);
    b.bolt("body middle", "frame rail ~", at(0.800, 0.116, 0.400), 9.0);
    // ten slots in the strip, one above the other
    b.rides("body vents ~", (0..10).fold(Mesh::default(), |k, i| { let a = 0.52 + 0.128 * i as f32; k.with(&l.piece([3, 8], 0.0003, 0.0010, |x, y| [a + 0.066 * x - 0.05 * y, 0.16 + 0.68 * y])) }), Finish::Under, 0.03, "body louvre ~");
    // the lid over the motor, the side of the saddle, and its lock
    b.rides("body door", m.part([1.20, 2.90], [2.24, 3.76], [30, 24], 0.0004, 0.0050), Finish::Second, 0.4, "body middle");
    let k = m.p(2.55, 0.75);
    b.rides("body lock", turned(k, m.out(2.55, 0.75), &[[-0.002, 0.0], [-0.002, 0.0100], [0.004, 0.0090], [0.005, 0.0]], 24), Finish::Chrome, 0.03, "body middle");
    // rubber band right round the tail with two bright lines
    let round = |lift: f32, up: f32| -> Vec<Vec3> { (0..=160).map(|i| { let s = 10.0 * i as f32 / 160.0; let p = t.p(0.0, s); let o = t.out(0.02, s).with_y(0.0).normalize_or_zero(); p + o * lift + Vec3::Y * (up - 0.012) }).collect() };
    let bar = |line: Vec<Vec3>, high: f32, deep: f32| { let n = line.len(); let around: Vec<Vec3> = (0..n).map(|i| { let a = line[i.saturating_sub(1)]; let c = line[(i + 1).min(n - 1)]; (c - a).normalize_or_zero().cross(Vec3::Y).normalize_or_zero() }).collect(); Mesh::sweep(&line, &slab(high, deep, 24), true, false, move |i| around[i], |_| 1.0) };
    b.rides("body band", bar(round(0.004, 0.0), 0.0270, 0.0130), Finish::Black, 0.9, "body");
    b.rides("body band lines", bar(round(0.0165, 0.007), 0.0016, 0.0012).with(&bar(round(0.0165, -0.007), 0.0016, 0.0012)), Finish::Silver, 0.05, "body");
    // painted skirt under it, with its slanted slots, and the block at its front end
    let skirt = Cover::both(&[
        &[[0.900, 0.176, 0.252], [1.200, 0.170, 0.330], [1.396, 0.148, 0.376], [1.470, 0.104, 0.392], [1.486, 0.0, 0.394]],
        &[[0.900, 0.182, 0.330], [1.200, 0.178, 0.392], [1.400, 0.156, 0.432], [1.482, 0.112, 0.450], [1.502, 0.0, 0.452]],
    ], [0.10, 0.22], at(1.150, 0.0, 0.350));
    b.rides("body skirt", skirt.all([12, 130], -0.0026, 0.0026), Finish::Paint, 1.0, "body");
    b.rides("body skirt slots ~", (0..5).fold(Mesh::default(), |k, i| { let s = 1.25 + 0.14 * i as f32; k.with(&skirt.piece([6, 4], 0.0002, 0.0010, |x, y| [0.24 + 0.52 * x, s + 0.075 * y + 0.05 * x])) }), Finish::Under, 0.02, "body");
    b.rides("body corner ~", panel(&[[0.758, 0.212], [0.792, 0.312], [0.930, 0.322], [0.944, 0.262], [0.920, 0.212]], |u, _| 0.188 - 0.02 * ease(0.86, 0.95, u), 0.010), Finish::Paint, 0.2, "body");
    b.rides("body side lamps ~", boxed(at(1.424, 0.160, 0.396), [0.010, 0.0145, 0.030], 0.003), Finish::Red, 0.05, "body");
    // lamps across the back and round the corners in a black triangle
    b.rides("tail lamp frame", t.piece([24, 100], 0.0004, 0.0040, |x, y| { let s = 2.0 * y - 1.0; [0.12 + 1.60 * x * (1.0 - 0.55 * ease(0.55, 1.0, s.abs())), 5.0 + s * 2.35] }), Finish::Black, 0.4, "body");
    b.rides("tail lamp lens", t.piece([24, 70], 0.0048, 0.0060, |x, y| [0.24 + 1.34 * x, 5.0 + (2.0 * y - 1.0) * 1.10]), Finish::RedLens, 0.4, "body");
    b.rides("tail lamp glow", t.piece([12, 60], 0.0042, 0.0004, |x, y| [0.26 + 1.30 * x, 5.0 + (2.0 * y - 1.0) * 1.08]), Finish::Red, 0.05, "body");
    b.rides("tail turn lamp glow ~", t.piece([12, 16], 0.0042, 0.0004, |x, y| [0.26 + (1.30 - 0.24 * y) * x, 3.84 - 0.58 * y]), Finish::Amber, 0.03, "body");
    b.rides("tail turn lamps ~", t.piece([24, 16], 0.0048, 0.0060, |x, y| [0.24 + (1.34 - 0.24 * y) * x, 3.86 - 0.62 * y]), Finish::AmberLens, 0.1, "body");
    b.rides("tail lamp bars", (0..7).fold(Mesh::default(), |k, i| { let a = 0.40 + 0.165 * i as f32; k.with(&t.part([a, a + 0.018], [3.95, 6.05], [2, 50], 0.0108, 0.0008)) }), Finish::Red, 0.03, "body");
    // flap with the plate
    let flap = Cover::both(&[&[[1.482, 0.098, 0.404], [1.500, 0.082, 0.404], [1.504, 0.0, 0.404]], &[[1.520, 0.092, 0.330], [1.544, 0.078, 0.326], [1.548, 0.0, 0.326]], &[[1.560, 0.070, 0.236], [1.584, 0.062, 0.230], [1.588, 0.0, 0.230]]], [0.2, 0.3], at(1.400, 0.0, 0.300));
    b.rides("rear flap", flap.all([24, 30], -0.003, 0.003), Finish::Paint, 0.6, "body");
    b.rides("number plate", flap.part([0.15, 1.35], [0.9, 3.1], [10, 20], 0.006, 0.0014), Finish::White, 0.15, "body");
    // bright rail behind the saddle, and the carrier on it
    let half = [at(1.296, 0.128, 0.724), at(1.350, 0.134, 0.800), at(1.392, 0.128, 0.852), at(1.418, 0.096, 0.872), at(1.428, 0.040, 0.878), at(1.429, 0.0, 0.878)];
    let mut keys = half.to_vec();
    keys.extend(half.iter().rev().skip(1).map(|p| Vec3::new(-p.x, p.y, p.z)));
    b.rides("grab rail", Mesh::tube(&path(&keys, 0.006), 0.0095, 18), Finish::Silver, 0.9, "body");
    b.rides("rear carrier arms ~", boxed(at(1.424, 0.092, 0.800), [0.013, 0.016, 0.064], 0.006), Finish::Black, 0.3, "body");
    let side = [at(1.440, 0.090, 0.806), at(1.560, 0.090, 0.812), at(1.640, 0.084, 0.816), at(1.662, 0.062, 0.817), at(1.664, 0.0, 0.817)];
    let mut keys = side.to_vec();
    keys.extend(side.iter().rev().skip(1).map(|p| Vec3::new(-p.x, p.y, p.z)));
    let mut rack = Mesh::tube(&path(&keys, 0.006), 0.0070, 14);
    for u in [1.500, 1.590f32] {
        rack.add(&rod(at(u, -0.088, 0.812), at(u, 0.088, 0.812), 0.0050));
    }
    for y in [-0.030, 0.030f32] {
        rack.add(&rod(at(1.500, y, 0.812), at(1.660, y, 0.817), 0.0050));
    }
    b.rides("rear carrier", rack, Finish::Silver, 0.8, "body");
}

fn seat(b: &mut Bench) {
    // a long pad with a step up to the pillion, falling at the front, its pleats just behind the step
    let rows = [[0.590, 0.0, 0.676, 0.012, 0.006, 0.006, 2.0], [0.594, 0.0, 0.678, 0.056, 0.022, 0.020, 2.2], [0.606, 0.0, 0.682, 0.086, 0.042, 0.036, 2.4], [0.632, 0.0, 0.687, 0.112, 0.060, 0.050, 2.8], [0.680, 0.0, 0.690, 0.136, 0.071, 0.060, 3.2], [0.760, 0.0, 0.690, 0.150, 0.074, 0.064, 3.4], [0.880, 0.0, 0.692, 0.156, 0.070, 0.074, 3.4], [0.980, 0.0, 0.700, 0.156, 0.068, 0.084, 3.4], [1.060, 0.0, 0.724, 0.152, 0.068, 0.086, 3.4], [1.140, 0.0, 0.756, 0.146, 0.066, 0.086, 3.4], [1.240, 0.0, 0.784, 0.136, 0.058, 0.080, 3.4], [1.320, 0.0, 0.806, 0.120, 0.044, 0.050, 3.2], [1.352, 0.0, 0.812, 0.090, 0.030, 0.030, 3.0], [1.360, 0.0, 0.812, 0.030, 0.012, 0.014, 2.6]];
    let pad = pod(&rows, 240, 90).map(|p| {
        let u = -p.z;
        let mid = glide(&rows.map(|r| [r[0], r[2]]), u);
        let on = ease(0.010, 0.030, p.y - mid) * ease(0.870, 0.895, u) * ease(1.300, 1.275, u) * ease(0.112, 0.100, p.x.abs());
        let v = u + 0.16 * p.x.abs();
        let k = ((v / 0.040).rem_euclid(1.0) - 0.5).abs() * 2.0;
        // a line sewn along each side as well
        let seam = ease(0.0035, 0.0, (p.x.abs() - 0.108).abs()) * ease(0.010, 0.030, p.y - mid) * ease(0.850, 0.880, u);
        p - Vec3::Y * (0.0065 * on * ease(0.62, 1.0, k) + 0.0035 * seam)
    });
    b.sheet("seat", pad, Finish::Leather, 4.0, 5.2, &plastic());
    b.bolt("seat", "body middle", at(0.780, 0.110, 0.645), 7.0);
    b.bolt("seat", "body", at(1.250, 0.090, 0.710), 7.0);
    let hem = |k: f32| (0..=50).map(|i| { let u = 0.624 + 0.690 * i as f32 / 50.0; at(u, (glide(&rows.map(|r| [r[0], r[3]]), u) + 0.0004) * k, glide(&rows.map(|r| [r[0], r[2]]), u) - 0.022) }).collect::<Vec<_>>();
    // the dark tray it is made on closes the gap down to the bodywork
    b.rides("seat tray ~", Mesh::grid(60, 6, |a, t| { let u = 0.860 + 0.470 * a; let top = glide(&rows.map(|r| [r[0], r[2] - 0.55 * r[5]]), u); at(u, glide(&rows.map(|r| [r[0], r[3]]), u) - 0.014 - 0.008 * t, top - (0.070 + 0.030 * a) * t) }).thick(0.0025), Finish::Black, 0.3, "seat");
    b.rides("seat piping ~", Mesh::tube(&hem(1.0), 0.0030, 8), Finish::Black, 0.05, "seat");
}

/// Steering column, a leading link each side under dark covers, and the bars in their own cowl.
fn steering(b: &mut Bench, front: Vec3) {
    let x = Vec3::X;
    let mut t = Tubes::new(Finish::Black, tube_steel());
    let pin = at(0.070, 0.084, 0.252);
    t.put(b, "fork column", &[HEAD.axis(0.930), HEAD.axis(0.700), HEAD.axis(0.520)], 0.0150, 3.2);
    t.put(b, "fork bridge", &[at(0.150, -0.084, 0.470), at(0.158, -0.050, 0.492), at(0.160, 0.050, 0.492), at(0.150, 0.084, 0.470)], 0.0165, 3.2);
    t.shaped(b, "fork leg ~", &[at(0.150, 0.084, 0.470), at(0.118, 0.085, 0.380), pin], [0.0170, 0.0190], 2.6);
    t.braze(b, 32.0);
    b.weld("fork column", "fork bridge", 0.06, 0.02, 24.0);
    b.weld("fork bridge", "fork leg ~", 0.05, 0.02, 24.0);
    b.bolt_once("head tube", "fork column", HEAD.axis(0.640), 40.0);
    b.bolt_once("head tube", "fork column", HEAD.axis(0.830), 40.0);
    let arm = casting(&[[-0.030, 0.196], [-0.030, 0.228], [-0.008, 0.244], [0.050, 0.276], [0.090, 0.280], [0.098, 0.240], [0.070, 0.216], [0.004, 0.188]], 0.070, 0.084, 0.006, 0.0);
    b.lump("front links", arm.both().with(&rod(pin - x * 0.010, pin + x * 0.022, 0.012).both()), Finish::Black, 1.4, "front links");
    b.bolt("fork leg ~", "front links", pin, 30.0);
    b.bolt_once("front links", "front wheel casting", front + x * 0.052, 34.0);
    b.bolt_once("front links", "front wheel casting", front - x * 0.052, 34.0);
    // long black covers over the links
    let cover = casting(&[[0.150, 0.246], [0.142, 0.176], [0.110, 0.150], [-0.060, 0.142], [-0.092, 0.160], [-0.090, 0.186], [-0.060, 0.204], [0.030, 0.226], [0.080, 0.262], [0.126, 0.270]], 0.098, 0.116, 0.008, 0.003);
    b.rides("fork covers ~", cover.with(&hexes(&[at(-0.060, 0.118, 0.176)], x, 0.0070)), Finish::Black, 0.6, "fork leg ~");
    b.rides("fork cover plates ~", boxed(at(0.050, 0.1165, 0.196), [0.0010, 0.014, 0.036], 0.0008), Finish::Silver, 0.05, "fork leg ~");
    b.bolt("front mudguard", "fork leg ~", at(0.110, 0.074, 0.380), 6.0);
    b.rides("front brake cable", cable(&[HEAD.axis(0.600) + at(0.0, 0.040, 0.0), at(0.170, 0.110, 0.480), at(0.120, 0.122, 0.340), at(0.070, 0.104, 0.180), at(0.034, 0.080, 0.170)], 0.0035), Finish::Black, 0.08, "fork leg left");
    // the bars, and the cowl over them
    let top = HEAD.axis(0.930);
    let g = |y: f32, h: f32, u: f32| at(-top.z + u, y, top.y + h);
    b.lump("stem", turned(HEAD.axis(0.905), HEAD.up(), &[[0.0, 0.0], [0.0, 0.022], [0.050, 0.022], [0.056, 0.014], [0.058, 0.0]], 32), Finish::Black, 0.8, "stem");
    b.bolt_once("fork column", "stem", HEAD.axis(0.918), 26.0);
    let mut bar = Tubes::new(Finish::Black, tube_steel());
    let half = [g(0.050, 0.018, 0.0), g(0.110, 0.034, -0.004), g(0.190, 0.056, 0.012), g(0.325, 0.054, 0.078)];
    bar.put(b, "handlebar middle", &[g(-0.054, 0.016, 0.0), g(0.054, 0.016, 0.0)], 0.0111, 2.4);
    bar.put(b, "handlebar ~", &half, 0.0111, 2.4);
    bar.braze(b, 16.0);
    b.bolt_once("handlebar middle", "stem", g(0.0, 0.016, 0.0), 22.0);
    let (i, o) = (half[2].lerp(half[3], 0.22), half[3]);
    let along = (o - i).normalize();
    b.rides("bar grip ~", grip(i, o, 0.0165).with(&turned(o, along, &[[0.0, 0.0], [0.0, 0.0165], [0.012, 0.0160], [0.015, 0.011], [0.015, 0.0]], 28)), Finish::Rubber, 0.12, "handlebar ~");
    let ahead = at(-0.94, 0.10, -0.24).normalize();
    let perch = i - along * 0.030;
    let foot = perch + ahead * 0.036;
    b.rides("bar lever ~", lever(foot, foot + along * 0.145 + ahead * 0.030, ahead, 0.0080), Finish::Silver, 0.12, "handlebar ~");
    b.rides("bar perch ~", rod(perch, foot, 0.0085).with(&boxed(perch, [0.020, 0.0185, 0.0170], 0.006)), Finish::Black, 0.2, "handlebar ~");
    let knob = perch + at(0.018, 0.0, 0.0);
    b.rides("bar buttons ~", blob(Vec3::new(0.0075, 0.0040, 0.0035)).moved(knob + Vec3::Y * 0.009).with(&blob(Vec3::new(0.0050, 0.0050, 0.0035)).moved(knob - Vec3::Y * 0.006)), Finish::Amber, 0.01, "handlebar ~");
    // the cover on the bars: a wedge that points forward and down, wide as the shoulders, with the
    // lamps wrapped round its corners and a smoked screen lying in its top
    let keys: [(f32, [[f32; 2]; 8]); 4] = [
        (0.0, [[0.176, 0.922], [0.128, 0.950], [0.150, 0.986], [0.238, 1.062], [0.352, 1.090], [0.452, 1.006], [0.436, 0.958], [0.310, 0.914]]),
        (0.085, [[0.182, 0.924], [0.136, 0.951], [0.158, 0.987], [0.244, 1.064], [0.354, 1.092], [0.450, 1.008], [0.434, 0.960], [0.312, 0.916]]),
        (0.160, [[0.226, 0.932], [0.190, 0.956], [0.210, 0.990], [0.292, 1.086], [0.372, 1.094], [0.428, 1.016], [0.414, 0.966], [0.3185, 0.924]]),
        (0.214, [[0.272, 0.946], [0.246, 0.964], [0.262, 0.994], [0.346, 1.108], [0.386, 1.106], [0.408, 1.030], [0.394, 0.978], [0.326, 0.940]]),
    ];
    let edge = |y: f32, k: usize| -> [f32; 2] {
        let a = y.abs().min(0.214);
        let i = keys.iter().rposition(|q| q.0 <= a).unwrap_or(0).min(2);
        let t = (a - keys[i].0) / (keys[i + 1].0 - keys[i].0);
        let (p, q) = (keys[i].1[k % 8], keys[i + 1].1[k % 8]);
        [p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t]
    };
    let ease_y = |y: f32, k: usize| { let mut s = [0.0f32; 2]; for i in -2..=2 { let e = edge(y + 0.006 * i as f32, k); s = [s[0] + 0.2 * e[0], s[1] + 0.2 * e[1]]; } s };
    let section = |y: f32| -> Vec<Vec3> { (0..8).flat_map(|k| { let (p, q) = (ease_y(y, k), ease_y(y, k + 1)); [0.07, 0.36, 0.64, 0.93].map(|t| at(p[0] + (q[0] - p[0]) * t, y, p[1] + (q[1] - p[1]) * t)) }).collect() };
    let hull = |y0: f32, y1: f32| {
        let n = 60;
        let rings: Vec<Vec<Vec3>> = (0..=n).map(|i| section(y0 + (y1 - y0) * i as f32 / n as f32)).collect();
        let m = rings[0].len();
        let mid = |r: &Vec<Vec3>| r.iter().sum::<Vec3>() / r.len() as f32;
        outward(Mesh::grid(n + 4, m, |a, t| {
            let i = (a * (n + 4) as f32).round() as usize;
            let j = (t * m as f32).round() as usize % m;
            match i {
                0 => mid(&rings[0]),
                1 => { let c = mid(&rings[0]); c + (rings[0][j] - c) * 0.96 - Vec3::X * 0.003 * (y1 - y0).signum() }
                i if i == n + 3 => { let c = mid(&rings[n]); c + (rings[n][j] - c) * 0.96 + Vec3::X * 0.003 * (y1 - y0).signum() }
                i if i == n + 4 => mid(&rings[n]),
                i => rings[i - 2][j],
            }
        }).weld(1e-6))
    };
    b.lump("bar cowl", hull(-0.214, 0.214), Finish::Paint, 1.1, "stem");
    // its front face, as a cover to hang lamps and lines on
    let row = |k: usize| -> Vec<Vec3> { (0..=24).map(|i| { let y = 0.214 - 0.428 * i as f32 / 24.0; let e = ease_y(y, k); at(e[0], y, e[1]) }).collect() };
    let face = Cover::new(vec![row(1), row(2), row(3)], [0.08, 0.2], at(0.330, 0.0, 0.990));
    // columns run from the left end, 0, to the right end, 24
    let lens = |x: f32, y: f32, g: f32| [1.16 + 0.10 * g + (0.74 - 0.20 * g) * x * (0.55 + 0.45 * (1.0 - y)), 0.35 + g + (5.7 - 2.0 * g - 2.1 * x) * y];
    b.rides("bar turn lamp back ~", face.piece([12, 24], 0.0004, 0.0016, |x, y| lens(x, y, 0.0)), Finish::Black, 0.05, "bar cowl");
    b.rides("bar turn lamp ~", face.piece([12, 24], 0.0020, 0.0040, |x, y| lens(x, y, 0.28)), Finish::Amber, 0.2, "bar cowl");
    b.rides("bar cowl line", face.part([0.965, 0.99], [0.2, 23.8], [2, 100], 0.0002, 0.0006), Finish::Under, 0.02, "bar cowl");
    // everything behind the edge of the paint is dark
    let back = Cover::new((3..7).map(row).collect(), [0.08, 0.2], at(0.330, 0.0, 0.990));
    b.rides("bar hood", back.part([0.12, 2.96], [0.7, 23.3], [40, 90], 0.0004, 0.0040), Finish::Second, 0.4, "bar cowl");
    let screen = Mesh::grid(30, 70, |a, t| { let s = 2.0 * t - 1.0; let y = (0.158 - 0.030 * a * a) * s; at(0.246 + 0.050 * s * s + 0.112 * a, y, 1.066 + 0.024 * s * s + (0.104 - 0.030 * s * s) * (a * (2.0 - a)).sqrt() * (1.0 - 0.55 * s.abs().powi(4))) });
    b.inner("bar screen", outward(screen.thick(0.003)), Finish::Dial, 0.4, "stem");
    let rim: Vec<Vec3> = (0..=60).map(|i| { let s = i as f32 / 30.0 - 1.0; at(0.358 + 0.050 * s * s, 0.128 * s, 1.067 + 0.024 * s * s + (0.104 - 0.030 * s * s) * (1.0 - 0.55 * s.abs().powi(4))) }).collect();
    b.inner("bar screen edge", Mesh::tube(&rim, 0.0030, 8), Finish::Black, 0.05, "stem");
    b.inner("bar column cover", turned(HEAD.axis(0.836), HEAD.up(), &[[0.0, 0.0], [0.0, 0.060], [0.030, 0.056], [0.060, 0.048], [0.110, 0.052], [0.118, 0.050], [0.118, 0.0]], 48), Finish::Second, 0.3, "stem");
    dash(b);
    // square mirrors on stalks
    let stalk = [half[1].lerp(half[2], 0.7) + Vec3::Y * 0.010, at(0.360, 0.232, 1.050), at(0.366, 0.276, 1.130)];
    b.rides("bar mirror ~", cable(&stalk, 0.0050).with(&super::kit::column(stalk[2] + at(-0.026, 0.024, 0.020), at(1.0, 0.0, 0.0), x, &[[0.0, 0.0], [0.0, 0.45], [0.010, 0.82], [0.028, 1.0], [0.033, 0.97], [0.033, 0.90], [0.031, 0.0]], [0.0, 0.0, 4.0], [0.068, 0.044, 5.0])), Finish::Black, 0.35, "handlebar ~");
    b.rides("bar mirror glass ~", boxed(stalk[2] + at(0.0082, 0.024, 0.020), [0.060, 0.037, 0.0010], 0.0008), Finish::Mirror, 0.05, "handlebar ~");
    b.rides("bar cables", cable(&[foot, foot - along * 0.060 + at(-0.020, 0.0, -0.010), at(0.300, 0.130, 0.930), at(0.280, 0.070, 0.900)], 0.0035).both(), Finish::Black, 0.1, "handlebar middle");
}

/// The dash: a dark glass with speed in digits, a fan of bars for the engine, and three gauges.
fn dash(b: &mut Bench) {
    let n = at(0.62, 0.0, 1.0).normalize();
    let up = at(-1.0, 0.0, 0.62).normalize();
    let c = at(0.412, 0.0, 1.050);
    let turn = bevy_math::Quat::from_mat3(&bevy_math::Mat3::from_cols(Vec3::NEG_X, up, Vec3::NEG_X.cross(up)));
    let place = |m: Mesh, lift: f32| m.map(move |p| c + turn * p + n * lift);
    b.inner("dash box", place(boxed(Vec3::ZERO, [0.124, 0.034, 0.014], 0.006), -0.010), Finish::Black, 0.6, "stem");
    b.inner("dash glass", place(boxed(Vec3::ZERO, [0.112, 0.0265, 0.0008], 0.0006), 0.0045), Finish::Dial, 0.1, "stem");
    let bar = |p: Vec2, half: [f32; 2], lean: f32| boxed(Vec3::ZERO, [half[0], half[1], 0.0005], 0.0004).turned(bevy_math::Quat::from_rotation_z(lean)).moved(Vec3::new(p.x, p.y, 0.0));
    // seven strokes to a digit
    let strokes = |o: Vec2, on: &str| {
        let (w, h) = (0.0066, 0.0080);
        on.chars().fold(Mesh::default(), |m, k| m.with(&match k {
            'a' => bar(o + Vec2::new(0.0, 2.0 * h), [w * 0.8, 0.0012], 0.0),
            'g' => bar(o, [w * 0.8, 0.0012], 0.0),
            'd' => bar(o - Vec2::new(0.0, 2.0 * h), [w * 0.8, 0.0012], 0.0),
            'b' => bar(o + Vec2::new(w, h), [0.0012, h * 0.82], 0.0),
            'c' => bar(o + Vec2::new(w, -h), [0.0012, h * 0.82], 0.0),
            'f' => bar(o + Vec2::new(-w, h), [0.0012, h * 0.82], 0.0),
            _ => bar(o + Vec2::new(-w, -h), [0.0012, h * 0.82], 0.0),
        }))
    };
    let mut lit = strokes(Vec2::new(-0.012, 0.0), "abged").with(&strokes(Vec2::new(0.010, 0.0), "afgcd"));
    // a rising fan
    for i in 0..12 {
        let k = i as f32;
        lit.add(&bar(Vec2::new(-0.098 + 0.0052 * k, -0.014 + 0.0011 * k), [0.0018, 0.0040 + 0.0011 * k], 0.0));
    }
    let mut warm = Mesh::default();
    for (j, u) in [0.040f32, 0.064, 0.088].iter().enumerate() {
        for i in 0..(5 - j) {
            warm.add(&bar(Vec2::new(*u, -0.016 + 0.0070 * i as f32), [0.0024 + 0.0016 * i as f32, 0.0022], 0.0));
        }
    }
    b.inner("dash digits", place(lit, 0.0062), Finish::White, 0.01, "stem");
    b.inner("dash gauges", place(warm, 0.0062), Finish::Amber, 0.01, "stem");
}

/// Motor, belt drive and rear wheel swing as one on a pin; water-cooled, with its pipe on the right.
fn engine(b: &mut Bench, rear: Vec3) {
    let x = Vec3::X;
    let g = "engine";
    let c = [0.930f32, 0.236];
    b.lump("engine case", casting(&[[0.850, 0.180], [0.846, 0.296], [0.900, 0.330], [1.010, 0.326], [1.050, 0.270], [1.040, 0.180], [0.990, 0.146], [0.890, 0.146]], -0.092, 0.086, 0.016, 0.0), Finish::Alloy, 12.0, g);
    b.lump("engine belt case", casting(&[[0.836, 0.214], [0.842, 0.300], [0.900, 0.336], [1.010, 0.328], [1.150, 0.292], [1.230, 0.286], [1.272, 0.240], [1.262, 0.180], [1.206, 0.148], [1.080, 0.160], [0.930, 0.148], [0.866, 0.160]], 0.086, 0.150, 0.018, 0.005), Finish::Second, 8.0, g);
    b.inner("engine belt cover", turned(at(c[0], 0.150, c[1]), x, &[[0.0, 0.0], [0.0, 0.070], [0.006, 0.072], [0.016, 0.068], [0.020, 0.056], [0.017, 0.050], [0.020, 0.030], [0.024, 0.026], [0.025, 0.0]], 64).with(&turned(at(1.192, 0.150, 0.216), x, &[[0.0, 0.0], [0.0, 0.050], [0.006, 0.050], [0.012, 0.044], [0.011, 0.020], [0.015, 0.016], [0.016, 0.0]], 56)), Finish::Second, 0.8, g);
    let mut trim = (0..6).fold(Mesh::default(), |m, i| m.with(&boxed(at(1.066, 0.153, 0.198 + 0.0155 * i as f32), [0.0035, 0.0028, 0.044 - 0.002 * i as f32], 0.002)));
    trim.add(&hexes(&[[0.852, 0.240], [0.880, 0.308], [1.000, 0.312], [1.120, 0.284], [1.244, 0.262], [1.246, 0.186], [1.140, 0.166], [1.000, 0.164], [0.884, 0.170]].map(|p| at(p[0], 0.152, p[1])), x, 0.0040));
    b.inner("engine cover ribs", trim, Finish::Steel, 0.2, g);
    // barrel lying forward, with a water hose each way
    let mut rows = vec![[0.0, 1.0], [0.010, 1.0], [0.012, 0.6]];
    rows.extend(fins(0.014, 0.060, 4, 0.0040));
    rows.extend([[0.064, 1.0], [0.110, 0.95], [0.122, 0.80], [0.126, 0.0]]);
    b.lump("engine barrel", super::kit::column(at(0.850, -0.012, 0.250), at(-1.0, 0.0, 0.16), x, &rows, [0.050, 0.048, 2.6], [0.062, 0.060, 3.0]), Finish::Alloy, 5.6, g);
    b.inner("engine hoses", cable(&[at(0.760, -0.050, 0.310), at(0.720, -0.090, 0.330), at(0.640, -0.080, 0.226), at(0.420, -0.060, 0.226)], 0.0110).with(&cable(&[at(0.880, -0.092, 0.290), at(0.820, -0.120, 0.300), at(0.700, -0.070, 0.236), at(0.440, -0.030, 0.232)], 0.0110)), Finish::Rubber, 0.6, g);
    b.lump("engine air box", pod(&[[1.052, 0.128, 0.372, 0.020, 0.030, 0.026, 3.0], [1.062, 0.128, 0.372, 0.040, 0.050, 0.044, 4.0], [1.160, 0.128, 0.366, 0.044, 0.052, 0.048, 4.4], [1.262, 0.126, 0.354, 0.040, 0.044, 0.042, 4.0], [1.272, 0.126, 0.354, 0.020, 0.024, 0.024, 3.0]], 30, 64), Finish::Black, 1.6, g);
    b.lump("engine swing arm", casting(&[[0.786, 0.340], [0.784, 0.380], [0.830, 0.392], [0.900, 0.330], [0.880, 0.296], [0.840, 0.316]], -0.096, 0.096, 0.008, 0.0), Finish::Black, 2.0, g);
    b.bolt("frame rail ~", "engine swing arm", at(0.800, 0.106, 0.366), 34.0);
    b.bolt_once("frame cross tube", "engine swing arm", at(0.800, 0.0, 0.368), 34.0);
    b.bolt_once("engine belt case", "rear wheel casting", rear + x * 0.062, 60.0);
    b.bolt_once("engine belt case", "rear wheel casting", rear + x * 0.062 + at(0.0, 0.0, 0.030), 40.0);
    shock(b, "shock", at(1.226, 0.166, 0.270), at(1.190, 0.140, 0.580), 0.027, 0.0056, 7.0, Finish::Black, 1.8);
    b.bolt_once("engine belt case", "shock damper", at(1.226, 0.158, 0.270), 20.0);
    b.bolt_once("frame rail left", "shock damper", at(1.190, 0.122, 0.590), 20.0);
    // the pipe, and a flat-sided box of a silencer with a slotted shield
    b.inner("silencer pipe", pipe(&[at(0.775, -0.040, 0.215), at(0.790, -0.070, 0.176), at(0.880, -0.118, 0.158), at(1.010, -0.134, 0.176)], 0.0150), Finish::Steel, 0.8, "silencer");
    b.lump("silencer", pod(&[[0.990, -0.134, 0.184, 0.020, 0.026, 0.026, 2.4], [1.010, -0.136, 0.188, 0.036, 0.044, 0.042, 3.0], [1.080, -0.140, 0.208, 0.044, 0.062, 0.058, 3.8], [1.280, -0.144, 0.250, 0.046, 0.066, 0.062, 4.0], [1.420, -0.144, 0.280, 0.042, 0.058, 0.056, 3.8], [1.436, -0.144, 0.284, 0.028, 0.040, 0.040, 3.0], [1.440, -0.144, 0.285, 0.010, 0.014, 0.014, 2.4]], 50, 72), Finish::Black, 4.4, "silencer");
    // a black guard of plastic over it, ribbed, with long slots
    let guard = panel(&[[1.040, 0.150], [1.030, 0.300], [1.080, 0.322], [1.380, 0.338], [1.404, 0.300], [1.360, 0.176], [1.300, 0.140]], |u, h| 0.196 + 0.010 * ease(0.0, 0.04, (u - 1.035).min(h - 0.140).max(0.0)), 0.004).mirrored();
    b.inner("silencer guard", guard, Finish::Black, 0.5, "silencer");
    b.inner("silencer guard ribs", (0..4).fold(Mesh::default(), |m, i| m.with(&boxed(at(1.215 - 0.010 * i as f32, -0.2085, 0.182 + 0.036 * i as f32), [0.0022, 0.0100, 0.140], 0.002))), Finish::Second, 0.1, "silencer");
    b.inner("silencer slots", (0..10).fold(Mesh::default(), |m, i| { let u = 1.110 + 0.050 * (i % 5) as f32; m.with(&boxed(at(u, -0.2110, 0.218 + 0.072 * (i / 5) as f32), [0.0004, 0.0042, 0.017], 0.0003)) }), Finish::Under, 0.02, "silencer");
    b.inner("silencer end", turned(at(1.434, -0.140, 0.276), at(1.0, 0.0, -0.1), &[[0.0, 0.0], [0.0, 0.0130], [0.024, 0.0130], [0.024, 0.0105], [0.004, 0.0105], [0.004, 0.0]], 28), Finish::Steel, 0.1, "silencer");
    b.bolt_once("engine case", "silencer", at(1.030, -0.110, 0.200), 14.0);
    b.bolt_once("engine case", "silencer", at(1.020, -0.110, 0.230), 14.0);
    b.inner("engine disc", disc(0.070, 0.030, 0.004, false).moved(at(1.000, -0.096, 0.236)), Finish::Steel, 0.4, g);
    b.rides("centre stand", pipe(&[at(0.842, 0.060, 0.150), at(0.930, 0.106, 0.104), at(1.030, 0.146, 0.098), at(1.052, 0.156, 0.102)], 0.0105).both().with(&rod(at(0.842, -0.070, 0.150), at(0.842, 0.070, 0.150), 0.0110)), Finish::Black, 1.6, "frame rail left");
    b.lump("radiator", boxed(at(0.300, 0.0, 0.330), [0.110, 0.060, 0.014], 0.004), Finish::Alloy, 1.6, "radiator");
    b.bolt_once("frame down tube", "radiator", at(0.284, 0.0, 0.330), 9.0);
}
