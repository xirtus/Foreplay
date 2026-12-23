// SPDX-License-Identifier: MPL-2.0
//! Percale: an Italian scooter of 1965. There is no frame: the pressed steel skin carries
//! everything. The engine swings with the rear wheel, and the spare stands behind the leg shield.

use super::kit::{Fit, Head, Tread, Tubes, Tyre, cable, casting, headlamp, hexes, hollow, light_alloy, outward, pipe, plastic, pod, tube_steel};
use super::moto::{Hands, mirror, panel};
use super::{Cycle, Stand, Ways};
use crate::kit::{Bench, Car, Drives, Finish, Piece, Trim, at, boxed, coil, ellipse, metal, rod, turned};
use crate::rig::Fix;
use crate::shape::{Mesh, ease, path, rounded};
use crate::works::glide;
use bevy_math::{Vec2, Vec3};
use std::f32::consts::{PI, TAU};

const HEAD: Head = Head::new(20.0, 0.085, -0.010);
const BASE: f32 = 1.200;
const TYRE: Tyre = Tyre { r: 0.214, wide: 0.092, bead: 0.1290, sag: 0.004, tread: Tread::Ribs };

pub const CYCLE: Cycle = Cycle {
    car: Car {
        name: "percale",
        trim: Trim { paint: [0.36, 0.58, 0.52], second: [0.86, 0.85, 0.80], metal: 0.0, seats: [0.055, 0.020, 0.012], carpet: [0.02; 3] },
        weighs: 96.0,
        drives: Drives { low: false, top_speed: 26.0, to_sixty: 40.0, grip: 0.8, front_drive: 0.0, redline_rpm: 6000.0, drag_area: 0.60, spring: 14_000.0 },
        make,
    },
    fit: Fit {
        seat: Vec3::new(0.0, 0.838, -0.860),
        grip: Vec3::new(0.283, 1.008, -0.388),
        peg: Vec3::new(0.130, 0.285, -0.470),
        head: Vec3::new(0.0, 0.80, -0.2062),
        up: Vec3::new(0.0, 0.939_693, -0.342_020),
        cranks: None,
        springs: [0.070, 0.080],
    },
    ways: Ways { stand: Stand::Centre, dirt: false, turns: None, fixed: false },
};

/// Where the leg shield stands at a height, seen from the side, and half its width.
fn shield(h: f32) -> [f32; 2] {
    [glide(&[[0.250, 0.300], [0.300, 0.235], [0.380, 0.172], [0.530, 0.128], [0.700, 0.136], [0.830, 0.160], [0.930, 0.186]], h), glide(&[[0.250, 0.205], [0.350, 0.225], [0.520, 0.240], [0.700, 0.238], [0.820, 0.218], [0.890, 0.176], [0.922, 0.110], [0.930, 0.040]], h)]
}

fn make() -> (Vec<Piece>, Vec<Fix>) {
    let mut b = Bench::default();
    let x = Vec3::X;
    let (front, rear) = (at(0.0, 0.0, TYRE.hub()), at(BASE, 0.0, TYRE.hub()));
    let steel = metal(1.9e8, 3.2e8, 0.35);
    // skin: shield, floor, and the body under the seat
    let skin = Mesh::grid(64, 72, |a, t| {
        let h = 0.252 + 0.677 * (1.0 - (1.0 - a).powf(1.25));
        let [u, w] = shield(h);
        let s = t * 2.0 - 1.0;
        let y = w * s;
        // bowed, and lipped back round the edge
        at(u + 0.34 * y * y / 0.24 + 0.012 * ease(0.93, 1.0, s.abs()), y, h)
    });
    b.sheet("leg shield", outward(skin.thick(0.0013)), Finish::Paint, 1.3, 6.4, &steel);
    let edge: Vec<Vec3> = {
        let half = |s: f32| (0..=30).map(move |i| { let h = 0.262 + 0.668 * (1.0 - (1.0 - i as f32 / 30.0f32).powf(1.6)); let [u, w] = shield(h); at(u + 0.34 * w * w / 0.24 + 0.012, w * s, h) });
        half(1.0).chain(half(-1.0).rev()).collect()
    };
    b.rides("leg shield edge", Mesh::sweep(&edge, &ellipse(0.0050, 0.0068, 10), true, false, |_| Vec3::Z, |_| 1.0), Finish::Silver, 0.4, "leg shield");
    let hump = |y: f32| 0.055 * ease(0.075, 0.040, y.abs());
    let floor = |u: f32, y: f32| 0.250 + hump(y) - 0.030 * ease(0.215, 0.232, y.abs()) + 0.030 * ease(0.36, 0.28, u);
    b.sheet("floor", outward(Mesh::grid(40, 72, |a, t| { let u = 0.290 + 0.570 * a; let y = (t * 2.0 - 1.0) * 0.232; at(u, y, floor(u, y)) }).thick(0.0013)), Finish::Paint, 1.3, 5.6, &steel);
    b.weld("floor", "leg shield", 0.05, 0.03, 9.0);
    for (i, y) in [0.095f32, 0.125, 0.155, 0.185, 0.212].iter().enumerate() {
        b.rides(&format!("floor strip {} ~", ["one", "two", "three", "four", "five"][i]), boxed(at(0.585, *y, 0.253), [0.0065, 0.0050, 0.215], 0.003).with(&boxed(at(0.367, *y, 0.253), [0.0080, 0.0060, 0.006], 0.003)).with(&boxed(at(0.803, *y, 0.253), [0.0080, 0.0060, 0.006], 0.003)), Finish::Rubber, 0.06, "floor");
    }
    // a box beam along the middle, from the steering head to the engine
    let mut t = Tubes::new(Finish::Under, tube_steel());
    t.put(&mut b, "head tube", &[HEAD.axis(0.540), HEAD.axis(0.905)], 0.0260, 2.2);
    t.shaped(&mut b, "frame beam", &[HEAD.axis(0.620) + at(0.018, 0.0, 0.0), at(0.215, 0.0, 0.400), at(0.300, 0.0, 0.268), at(0.420, 0.0, 0.230), at(0.700, 0.0, 0.228), at(0.860, 0.0, 0.262)], [0.042, 0.026], 1.6);
    t.braze(&mut b, 26.0);
    b.weld("frame beam", "floor", 0.06, 0.05, 9.0);
    b.weld("head tube", "leg shield", 0.09, 0.05, 9.0);
    let body = pod(&[[0.606, 0.0, 0.620, 0.040, 0.070, 0.050, 2.4], [0.628, 0.0, 0.600, 0.098, 0.112, 0.140, 2.8], [0.700, 0.0, 0.520, 0.138, 0.196, 0.260, 3.2], [0.820, 0.0, 0.510, 0.150, 0.208, 0.262, 3.4], [1.000, 0.0, 0.510, 0.150, 0.206, 0.200, 3.4], [1.200, 0.0, 0.512, 0.146, 0.186, 0.180, 3.2], [1.350, 0.0, 0.490, 0.124, 0.160, 0.180, 2.9], [1.460, 0.0, 0.440, 0.096, 0.130, 0.170, 2.7], [1.540, 0.0, 0.380, 0.064, 0.080, 0.130, 2.5], [1.560, 0.0, 0.360, 0.022, 0.030, 0.050, 2.2]], 110, 96)
        // open below for wheel and engine
        .drop(|p| { let (u, y) = (-p.z, p.y); ((u - BASE).hypot(y - 0.215) - 0.262).max(p.x.abs() - 0.6).min((y - 0.268).max(0.86 - u)).clamp(-0.02, 0.02) });
    b.sheet("body", outward(body.thick(0.0013)), Finish::Paint, 1.3, 9.0, &steel);
    b.weld("body", "floor", 0.05, 0.03, 9.0);
    b.bolt_once("body", "frame beam", at(0.830, 0.0, 0.258), 20.0);
    // the two cheeks
    let cheek = pod(&[[0.822, 0.140, 0.420, 0.040, 0.050, 0.060, 2.2], [0.836, 0.140, 0.420, 0.096, 0.118, 0.140, 2.4], [0.910, 0.140, 0.428, 0.134, 0.168, 0.182, 2.6], [1.050, 0.140, 0.430, 0.150, 0.186, 0.186, 2.7], [1.200, 0.140, 0.418, 0.150, 0.180, 0.176, 2.6], [1.350, 0.134, 0.388, 0.130, 0.150, 0.150, 2.5], [1.470, 0.120, 0.342, 0.090, 0.104, 0.110, 2.4], [1.556, 0.104, 0.296, 0.040, 0.048, 0.060, 2.2], [1.570, 0.100, 0.288, 0.012, 0.014, 0.020, 2.0]], 100, 96)
        .keep(|p| (0.112 - p.x).max(0.243 - p.y).clamp(-0.02, 0.02))
        .map(|p| {
            // a crease along the flank
            let u = -p.z;
            let line = 0.486 - 0.10 * (u - 0.95).powi(2);
            p + Vec3::X * (0.006 * ease(0.020, 0.0, (p.y - line).abs()) * ease(0.88, 1.0, u) * ease(1.50, 1.36, u) * ease(0.20, 0.25, p.x))
        });
    b.sheet("side cheek ~", outward(cheek.thick(0.0012)), Finish::Paint, 1.2, 2.3, &steel);
    b.bolt("side cheek ~", "body", at(0.930, 0.140, 0.560), 4.0);
    b.bolt("side cheek ~", "body", at(1.400, 0.115, 0.480), 4.0);
    b.rides("side cheek trims ~", Mesh::sweep(&path(&[at(0.850, 0.236, 0.247), at(1.000, 0.268, 0.247), at(1.200, 0.262, 0.247), at(1.400, 0.206, 0.247), at(1.530, 0.142, 0.250)], 0.01), &ellipse(0.0055, 0.0045, 10), true, false, |_| Vec3::Y, |_| 1.0), Finish::Silver, 0.1, "side cheek ~");
    // the slots that let the engine breathe on the right, and the door to the locker on the left
    let mut slots = Mesh::default();
    for i in 0..4 {
        let h = 0.420 - 0.026 * i as f32;
        slots.add(&boxed(at(1.110, -0.2905, h), [0.0025, 0.0045, 0.085], 0.002));
    }
    b.rides("side cheek slots", slots, Finish::Black, 0.05, "side cheek right");
    b.rides("side cheek door", outward(Mesh::grid(40, 24, |a, t| { let (u, h) = (0.955 + 0.245 * a, 0.500 + 0.080 * t); at(u, 0.0, h) }).keep(|p| rounded(Vec2::new(-p.z - 1.0775, p.y - 0.540), Vec2::new(0.118, 0.036), 0.018)).map(|p| { let y = (1.0f32 - ((p.y - 0.430) / 0.186).abs().powf(2.7)).max(0.0).powf(1.0 / 2.7) * 0.150; Vec3::new(0.1435 + y, p.y, p.z) }).thick(0.0015)), Finish::Paint, 0.3, "side cheek left");
    b.rides("side cheek lock", turned(at(1.077, 0.272, 0.566), (x + Vec3::Y * 0.6).normalize(), &[[0.0, 0.0], [0.0, 0.0085], [0.006, 0.0080], [0.007, 0.0]], 24), Finish::Chrome, 0.05, "side cheek left");
    b.stage = 1;
    engine(&mut b, rear);
    b.stage = 2;
    steering(&mut b, front);
    b.stage = 3;
    for (end, c, s) in [("front", front, 1.0f32), ("rear", rear, 1.0)] {
        let g = format!("{end} wheel");
        b.lump(&format!("{end} tyre"), TYRE.mesh().moved(c), Finish::Tyre, 2.6, &g);
        let (rim, nuts) = split_rim();
        b.lump(&format!("{end} wheel rim"), rim.map(|p| Vec3::new(p.x * s, p.y, p.z)).moved(c), Finish::Silver, 2.2, &g);
        b.inner(&format!("{end} wheel nuts"), nuts.moved(c), Finish::Steel, 0.1, &g);
        b.lump(&format!("{end} wheel hub"), turned(c - x * 0.050, x, &[[0.0, 0.0], [0.0, 0.080], [0.006, 0.086], [0.058, 0.086], [0.066, 0.078], [0.072, 0.030], [0.086, 0.026], [0.088, 0.0]], 60), Finish::Alloy, 2.4, &g);
        b.inner(&format!("{end} wheel cap"), turned(c + x * 0.036, x, &[[0.0, 0.026], [0.006, 0.026], [0.014, 0.020], [0.018, 0.0]], 40), Finish::Chrome, 0.1, &g);
    }
    let spare = at(0.385, 0.0, 0.560);
    b.lump("spare tyre", TYRE.mesh().turned(bevy_math::Quat::from_rotation_y(-PI * 0.5)).turned(bevy_math::Quat::from_rotation_x(0.10)).moved(spare), Finish::Tyre, 2.6, "spare wheel");
    let (rim, nuts) = split_rim();
    b.lump("spare rim", rim.with(&nuts).turned(bevy_math::Quat::from_rotation_y(PI * 0.5)).turned(bevy_math::Quat::from_rotation_x(0.10)).moved(spare), Finish::Silver, 2.3, "spare wheel");
    b.lump("spare bracket", rod(at(0.200, 0.0, 0.560), at(0.440, 0.0, 0.572), 0.011).with(&turned(at(0.425, 0.0, 0.571), at(1.0, 0.0, 0.05), &[[0.0, 0.0], [0.0, 0.040], [0.006, 0.038], [0.012, 0.016], [0.026, 0.014], [0.028, 0.0]], 6)), Finish::Black, 0.7, "spare wheel");
    b.bolt_once("head tube", "spare bracket", at(0.170, 0.0, 0.565), 14.0);
    bodywork(&mut b);
    b.done()
}

/// Two pressings bolted together round the tyre, on five studs.
fn split_rim() -> (Mesh, Mesh) {
    let p = [[-0.040, 0.142], [-0.036, 0.146], [-0.031, 0.141], [-0.029, 0.130], [-0.024, 0.126], [-0.004, 0.123], [0.020, 0.124], [0.026, 0.128], [0.030, 0.140], [0.036, 0.146], [0.041, 0.142], [0.037, 0.134], [0.034, 0.122], [0.030, 0.112], [0.034, 0.100], [0.040, 0.090], [0.038, 0.078], [0.026, 0.066], [0.022, 0.050], [0.022, 0.026], [0.018, 0.026], [0.018, 0.052], [0.022, 0.070], [0.033, 0.080], [0.035, 0.090], [0.028, 0.102], [0.024, 0.114], [-0.004, 0.117], [-0.028, 0.121], [-0.034, 0.128], [-0.040, 0.142]];
    let m = outward(Mesh::lathe(&p.map(Vec2::from), 120));
    // holes round the dish, one can see the drum through
    let m = m.drop(|q| {
        let step = TAU / 10.0;
        let a = ((q.z.atan2(q.y) / step).rem_euclid(1.0) - 0.5) * step;
        let r = q.y.hypot(q.z);
        rounded(Vec2::new(r * a.sin(), r * a.cos() - 0.090), Vec2::new(0.0140, 0.0062), 0.006).max(0.012 - q.x).clamp(-0.01, 0.01)
    });
    let at_r = |n: usize, r: f32, x: f32, o: f32| -> Vec<Vec3> { (0..n).map(|i| { let (s, c) = ((i as f32 + o) / n as f32 * TAU).sin_cos(); Vec3::new(x, r * c, r * s) }).collect() };
    (m, hexes(&at_r(5, 0.052, 0.022, 0.0), Vec3::X, 0.0075).with(&hexes(&at_r(5, 0.108, 0.030, 0.5), Vec3::X, 0.0055)))
}

fn steering(b: &mut Bench, front: Vec3) {
    let x = Vec3::X;
    // one bent tube goes down past the wheel to a link that trails to the axle
    let mut t = Tubes::new(Finish::Silver, tube_steel());
    let pin = front + at(-0.072, 0.082, 0.028);
    t.put(b, "fork column", &[HEAD.axis(0.985), HEAD.axis(0.700), HEAD.axis(0.490)], 0.0165, 3.0);
    t.put(b, "fork arm", &[HEAD.axis(0.490), at(0.072, 0.034, 0.450), at(0.040, 0.082, 0.400), at(-0.030, 0.092, 0.300), pin], 0.0175, 3.2);
    t.braze(b, 34.0);
    b.weld("fork column", "fork arm", 0.05, 0.01, 24.0);
    b.bolt_once("head tube", "fork column", HEAD.axis(0.560), 40.0);
    b.bolt_once("head tube", "fork column", HEAD.axis(0.890), 40.0);
    b.lump("front link", casting(&[[-0.098, 0.238], [-0.072, 0.264], [-0.030, 0.252], [0.030, 0.238], [0.040, 0.205], [0.015, 0.178], [-0.040, 0.200], [-0.090, 0.214]], 0.052, 0.074, 0.007, 0.0).with(&rod(pin - x * 0.034, pin + x * 0.016, 0.012)).with(&rod(front, front + x * 0.080, 0.012)), Finish::Alloy, 1.0, "front link");
    b.bolt_once("fork arm", "front link", pin, 30.0);
    b.bolt_once("front link", "front wheel hub", front + x * 0.040, 34.0);
    let (lo, hi) = (front + at(0.022, 0.090, 0.030), at(0.070, 0.092, 0.405));
    let d = (hi - lo).normalize();
    b.rides("fork spring", coil(lo + d * 0.020, hi - d * 0.030, 0.0190, 0.0040, 9.0), Finish::Steel, 0.5, "fork arm");
    b.rides("fork damper", turned(lo, d, &[[0.0, 0.0], [0.0, 0.013], [0.020, 0.013], [0.022, 0.0115], [lo.distance(hi), 0.0115], [lo.distance(hi), 0.0]], 24), Finish::Black, 0.5, "fork arm");
    // mudguard: a deep shell that turns with the wheel
    let guard = pod(&[[-0.262, 0.0, 0.330, 0.028, 0.030, 0.030, 2.2], [-0.248, 0.0, 0.335, 0.076, 0.066, 0.060, 2.3], [-0.170, 0.0, 0.372, 0.112, 0.102, 0.110, 2.4], [-0.050, 0.0, 0.402, 0.126, 0.112, 0.150, 2.5], [0.080, 0.0, 0.396, 0.124, 0.106, 0.160, 2.5], [0.180, 0.0, 0.362, 0.106, 0.096, 0.150, 2.4], [0.236, 0.0, 0.320, 0.070, 0.066, 0.100, 2.3], [0.248, 0.0, 0.312, 0.022, 0.022, 0.030, 2.1]], 90, 80)
        .keep(|p| (glide(&[[-0.27, 0.330], [-0.12, 0.338], [0.0, 0.322], [0.12, 0.268], [0.25, 0.205]], -p.z) - p.y).clamp(-0.02, 0.02));
    b.sheet("front mudguard", outward(guard.thick(0.0012)), Finish::Paint, 1.2, 2.0, &metal(1.9e8, 3.2e8, 0.35));
    b.bolt_once("front mudguard", "fork arm", at(0.070, 0.050, 0.455), 6.0);
    b.rides("front mudguard crest", pod(&[[-0.215, 0.0, 0.452, 0.002, 0.003, 0.004, 2.0], [-0.170, 0.0, 0.476, 0.006, 0.010, 0.010, 2.0], [-0.050, 0.0, 0.516, 0.007, 0.012, 0.010, 2.0], [0.030, 0.0, 0.512, 0.002, 0.004, 0.008, 2.0]], 30, 20), Finish::Silver, 0.1, "front mudguard");
    // headset: bars, lamp and clock in one casting
    let set = pod(&[[0.118, 0.0, 1.052, 0.068, 0.068, 0.068, 2.0], [0.150, 0.0, 1.054, 0.077, 0.074, 0.074, 2.1], [0.215, 0.0, 1.052, 0.082, 0.068, 0.072, 2.3], [0.290, 0.0, 1.040, 0.076, 0.052, 0.056, 2.4], [0.345, 0.0, 1.026, 0.046, 0.026, 0.028, 2.3], [0.352, 0.0, 1.024, 0.016, 0.010, 0.010, 2.0]], 60, 72);
    b.lump("stem", set, Finish::Paint, 1.6, "stem");
    b.lump("stem neck", rod(HEAD.axis(0.905), HEAD.axis(1.020), 0.0300), Finish::Paint, 0.5, "stem");
    b.bolt_once("fork column", "stem neck", HEAD.axis(0.960), 26.0);
    let mut bar = Tubes::new(Finish::Paint, light_alloy());
    let (root, end) = (at(0.262, 0.060, 1.040), at(0.420, 0.340, 1.000));
    let d = (end - root).normalize();
    bar.shaped(b, "handlebar ~", &[root, root.lerp(end, 0.5) + Vec3::Y * 0.004, end], [0.0145, 0.0165], 3.2);
    b.bolt("handlebar ~", "stem", root, 16.0);
    let hands = Hands { inner: root + d * 0.190, outer: end + d * 0.004, ahead: (at(-0.88, 0.45, -0.30)).normalize(), r: 0.0185, long: 0.135, finish: Finish::Silver, fluid: [false, false], switches: false };
    hands.build(b, "handlebar ~");
    headlamp(b, at(0.112, 0.0, 1.052), at(-1.0, 0.0, -0.05).normalize(), 0.0640, Finish::Paint, "stem");
    let look = at(0.62, 0.0, 1.0).normalize();
    let c = at(0.258, 0.0, 1.117);
    b.rides("clock ring", turned(c, look, &[[-0.012, 0.037], [0.002, 0.039], [0.006, 0.036], [0.006, 0.033], [0.002, 0.032]], 48), Finish::Chrome, 0.1, "stem");
    b.rides("clock face", turned(c, look, &[[0.001, 0.033], [0.002, 0.032], [0.0022, 0.0]], 48), Finish::Dial, 0.2, "stem");
    mirror(b, "bar mirror", &[root + d * 0.12 + Vec3::Y * 0.014, at(0.330, 0.205, 1.080), at(0.340, 0.250, 1.150)], 0.046, "handlebar left");
    b.rides("front brake cable", cable(&[at(0.095, 0.045, 0.460), at(0.040, 0.104, 0.390), at(0.010, 0.100, 0.260), front + at(0.030, 0.060, 0.040)], 0.0030), Finish::Black, 0.05, "fork arm");
}

/// Motor, gears and rear wheel are one lump on a pin across the body.
fn engine(b: &mut Bench, rear: Vec3) {
    let x = Vec3::X;
    let g = "engine";
    b.lump("engine case", casting(&[[0.870, 0.215], [0.890, 0.275], [1.020, 0.292], [1.150, 0.285], [1.260, 0.262], [1.275, 0.170], [1.220, 0.128], [1.060, 0.132], [0.930, 0.165]], -0.058, -0.104, 0.014, 0.003), Finish::Alloy, 10.0, g);
    b.lump("engine fan housing", turned(at(1.035, -0.098, 0.262), -x, &[[0.0, 0.0], [0.0, 0.098], [0.010, 0.106], [0.044, 0.106], [0.056, 0.096], [0.060, 0.058], [0.052, 0.052], [0.052, 0.0]], 64), Finish::Alloy, 2.6, g);
    let mut fan = Mesh::default();
    for i in 0..18 {
        let (s, c) = (i as f32 / 18.0 * TAU).sin_cos();
        fan.add(&boxed(Vec3::ZERO, [0.004, 0.017, 0.0012], 0.0005).turned(bevy_math::Quat::from_rotation_x(i as f32 / 18.0 * TAU + 0.4)).moved(at(1.035, -0.153, 0.262) + Vec3::new(0.0, 0.034 * c, 0.034 * s)));
    }
    b.inner("engine fan", fan, Finish::Steel, 0.3, g);
    b.lump("engine shroud", pod(&[[0.985, -0.150, 0.420, 0.030, 0.020, 0.050, 2.6], [1.000, -0.150, 0.420, 0.062, 0.072, 0.080, 3.0], [1.060, -0.150, 0.425, 0.068, 0.084, 0.090, 3.2], [1.125, -0.150, 0.420, 0.062, 0.072, 0.080, 3.0], [1.140, -0.150, 0.420, 0.030, 0.020, 0.050, 2.6]], 24, 48), Finish::Black, 4.6, g);
    b.lump("engine carburettor box", boxed(at(0.955, -0.120, 0.345), [0.050, 0.036, 0.062], 0.012), Finish::Alloy, 1.6, g);
    b.lump("engine swing arm", casting(&[[0.850, 0.232], [0.856, 0.262], [0.940, 0.268], [0.950, 0.200], [0.900, 0.196]], -0.110, 0.085, 0.010, 0.0).with(&rod(at(0.874, -0.118, 0.236), at(0.874, 0.118, 0.236), 0.0130)), Finish::Alloy, 2.4, g);
    b.bolt("body", "engine swing arm", at(0.874, 0.118, 0.280), 30.0);
    b.bolt_once("frame beam", "engine swing arm", at(0.866, 0.0, 0.245), 30.0);
    b.bolt_once("engine case", "rear wheel hub", rear - x * 0.052, 60.0);
    let (lo, hi) = (at(1.255, -0.072, 0.262), at(1.215, -0.050, 0.575));
    super::kit::shock(b, "shock", lo, hi, 0.030, 0.0058, 6.5, Finish::Black, 1.9);
    b.bolt_once("engine case", "shock damper", lo, 20.0);
    b.bolt_once("body", "shock damper", at(1.215, -0.050, 0.640), 20.0);
    let k = at(1.160, -0.112, 0.205);
    b.inner("engine kick starter", Mesh::sweep(&path(&[k, at(1.140, -0.190, 0.215), at(1.080, -0.262, 0.240), at(0.985, -0.282, 0.268)], 0.007), &ellipse(0.0060, 0.0100, 14), true, false, |_| Vec3::Y, |t| 1.2 - 0.3 * t).with(&turned(at(0.985, -0.276, 0.268), -x, &[[0.0, 0.0], [0.0, 0.013], [0.004, 0.014], [0.038, 0.014], [0.040, 0.0]], 24)), Finish::Silver, 0.6, g);
    b.lump("silencer", pod(&[[0.860, -0.030, 0.150, 0.030, 0.014, 0.014, 2.6], [0.872, -0.030, 0.150, 0.088, 0.034, 0.036, 3.0], [0.960, -0.030, 0.146, 0.098, 0.040, 0.042, 3.2], [1.040, -0.030, 0.146, 0.088, 0.030, 0.034, 3.0], [1.050, -0.030, 0.146, 0.030, 0.012, 0.012, 2.6]], 30, 48), Finish::Black, 3.0, "silencer");
    b.inner("silencer pipes", pipe(&[at(1.050, -0.150, 0.345), at(0.985, -0.170, 0.270), at(0.940, -0.130, 0.180), at(0.930, -0.080, 0.152)], 0.0150).with(&hollow(&[at(1.020, 0.030, 0.140), at(1.100, 0.076, 0.118), at(1.300, 0.082, 0.108), at(1.420, 0.080, 0.102)], 0.0115)), Finish::Black, 0.7, "silencer");
    b.bolt_once("engine case", "silencer", at(0.980, -0.075, 0.170), 12.0);
}

fn bodywork(b: &mut Bench) {
    b.stage = 4;
    let seat = pod(&[[0.612, 0.0, 0.752, 0.050, 0.040, 0.036, 2.6], [0.626, 0.0, 0.756, 0.098, 0.070, 0.046, 3.0], [0.720, 0.0, 0.756, 0.126, 0.082, 0.046, 3.4], [0.860, 0.0, 0.752, 0.140, 0.080, 0.046, 3.6], [0.985, 0.0, 0.752, 0.142, 0.080, 0.050, 3.6], [1.120, 0.0, 0.748, 0.138, 0.094, 0.056, 3.6], [1.260, 0.0, 0.740, 0.124, 0.098, 0.064, 3.4], [1.312, 0.0, 0.736, 0.096, 0.076, 0.058, 3.0], [1.322, 0.0, 0.734, 0.044, 0.036, 0.034, 2.6]], 130, 88)
        // ribs across the top
        .map(|p| { let u = -p.z; let t = ease(0.80, 0.815, p.y) * ease(0.10, 0.08, p.x.abs()) * ease(0.66, 0.70, u) * ease(1.27, 1.23, u); p - Vec3::Y * (0.004 * t * (1.0 - ((u / 0.030).fract() - 0.5).abs().min(0.3) / 0.3)) });
    b.sheet("seat", seat, Finish::Leather, 4.0, 5.0, &plastic());
    b.bolt("seat", "body", at(0.720, 0.080, 0.712), 6.0);
    b.bolt("seat", "body", at(1.180, 0.080, 0.695), 6.0);
    b.rides("seat strap", Mesh::sweep(&(0..=30).map(|i| { let a = PI * i as f32 / 30.0; let (s, c) = a.sin_cos(); at(0.985, 0.146 * c.signum() * c.abs().powf(0.55), 0.752 + 0.084 * s.abs().powf(0.55)) }).collect::<Vec<_>>(), &ellipse(0.0025, 0.0130, 12), true, false, |_| Vec3::Z, |_| 1.0), Finish::Black, 0.15, "seat");
    b.rides("seat trim ~", Mesh::sweep(&path(&[at(0.640, 0.098, 0.718), at(0.800, 0.136, 0.713), at(1.000, 0.141, 0.710), at(1.180, 0.131, 0.697), at(1.290, 0.108, 0.688)], 0.012), &ellipse(0.0035, 0.0055, 10), true, false, |_| Vec3::Y, |_| 1.0), Finish::Chrome, 0.1, "seat");
    b.rides("fuel tap", rod(at(0.735, -0.136, 0.560), at(0.735, -0.170, 0.560), 0.0070).with(&boxed(at(0.735, -0.172, 0.560), [0.005, 0.016, 0.005], 0.003)), Finish::Chrome, 0.1, "body");
    // horn cover down the front of the shield
    let horn = Mesh::grid(50, 24, |a, t| {
        let h = 0.450 + 0.390 * a;
        let f = (t - 0.5) * PI;
        let w = 0.050 * (0.35 + 0.65 * (a * PI).sin().max(0.0).powf(0.6)) * (1.0 - 0.25 * a);
        at(shield(h)[0] + 0.004 - 0.060 * f.cos().max(0.0).powf(0.7) * (a * PI).sin().max(0.0).powf(0.45), w * f.sin(), h)
    });
    b.rides("horn cover", outward(horn.thick(0.0012)), Finish::Paint, 0.4, "leg shield");
    b.rides("horn grille", (0..7).fold(Mesh::default(), |m, i| { let h = 0.640 + 0.014 * i as f32; m.with(&boxed(at(shield(h)[0] - 0.055, 0.0, h), [0.022, 0.0026, 0.004], 0.0015)) }), Finish::Silver, 0.1, "leg shield");
    // tail
    b.rides("tail lamp shell", pod(&[[1.450, 0.0, 0.510, 0.012, 0.010, 0.010, 2.2], [1.470, 0.0, 0.505, 0.040, 0.026, 0.030, 2.6], [1.545, 0.0, 0.490, 0.046, 0.030, 0.034, 2.8], [1.552, 0.0, 0.489, 0.044, 0.028, 0.032, 2.8]], 24, 40), Finish::Silver, 0.3, "body");
    b.rides("tail lamp lens", pod(&[[1.548, 0.0, 0.489, 0.042, 0.026, 0.030, 2.8], [1.568, 0.0, 0.487, 0.040, 0.024, 0.028, 2.8], [1.576, 0.0, 0.486, 0.030, 0.016, 0.020, 2.6]], 10, 40), Finish::RedLens, 0.1, "body");
    b.rides("number plate", boxed(at(1.560, 0.0, 0.385), [0.083, 0.055, 0.0015], 0.001).turned(bevy_math::Quat::IDENTITY), Finish::White, 0.2, "body");
    b.rides("rear flap", panel(&[[-0.055, 0.0], [0.055, 0.0], [0.060, -0.170], [-0.060, -0.170]], |_, _| 0.0, 0.004).map(|p| Vec3::new(p.z, 0.285 + p.y, -1.548 - 0.25 * -p.y - p.x)), Finish::Rubber, 0.3, "body");
    // brake pedal through the floor, stand under it, a hook for the shopping
    b.rides("brake pedal", rod(at(0.440, -0.110, 0.250), at(0.425, -0.110, 0.292), 0.0070).with(&boxed(at(0.418, -0.112, 0.298), [0.024, 0.0065, 0.036], 0.004).turned(bevy_math::Quat::IDENTITY)), Finish::Rubber, 0.3, "floor");
    b.rides("centre stand", pipe(&[at(0.800, 0.070, 0.210), at(0.900, 0.110, 0.128), at(1.000, 0.150, 0.110)], 0.0095).both().with(&rod(at(0.800, -0.070, 0.210), at(0.800, 0.070, 0.210), 0.0095)), Finish::Silver, 1.3, "frame beam");
    b.rides("bag hook", cable(&[at(0.612, 0.0, 0.660), at(0.590, 0.0, 0.655), at(0.578, 0.0, 0.632), at(0.588, 0.0, 0.612), at(0.602, 0.0, 0.620)], 0.0035), Finish::Chrome, 0.05, "body");
}
