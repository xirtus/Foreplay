// SPDX-License-Identifier: MPL-2.0
//! Ottoman: a racer for the road of 1989, built by hand around a V of four. Two alloy beams, one
//! arm on the left so that the rear wheel stands free on the right, white wheels, two round lamps
//! and three colours with a thin gold line between them.

use super::kit::{Cover, Fit, Guard, Head, Hull, Tread, Tubes, Tyre, cable, chain, casting, column, hex, hexes, hollow, light_alloy, outward, pipe, pitch_r, plastic, loft, shock, sprocket, tube_steel};
use super::moto::{Fork, blinker, brake_disc, calliper, cast, clip_ons, panel, peg, rolling, screws, seen, stripe};
use super::shantung::{CRANK, vee};
use super::{Cycle, Stand, Ways};
use crate::kit::{Bench, Car, Drives, Finish, Piece, Trim, at, boxed, rod, turned};
use crate::rig::Fix;
use crate::shape::{Mesh, polygon};
use bevy_math::{Quat, Vec2, Vec3};

const HEAD: Head = Head::new(26.0, 0.100, 0.042);
const BASE: f32 = 1.470;
const FRONT: Tyre = Tyre { r: 0.300, wide: 0.120, bead: 0.2185, sag: 0.004, tread: Tread::Sport };
const REAR: Tyre = Tyre { r: 0.3305, wide: 0.170, bead: 0.2310, sag: 0.005, tread: Tread::Sport };
const PITCH: f32 = 0.015_875;
const PIVOT: [f32; 2] = [0.965, 0.400];

pub const CYCLE: Cycle = Cycle {
    car: Car {
        name: "ottoman",
        trim: Trim { paint: [0.60, 0.030, 0.018], second: [0.80, 0.80, 0.79], metal: 0.0, seats: [0.025; 3], carpet: [0.022, 0.060, 0.42] },
        weighs: 216.0,
        drives: Drives { low: true, top_speed: 68.0, to_sixty: 3.4, grip: 1.05, front_drive: 0.0, redline_rpm: 12_500.0, drag_area: 0.32, spring: 24_000.0 },
        make,
    },
    fit: Fit {
        seat: Vec3::new(0.0, 0.803, -1.120),
        grip: Vec3::new(0.255, 0.880, -0.425),
        peg: Vec3::new(0.205, 0.375, -1.090),
        head: Vec3::new(0.0, 0.83, -0.304_8),
        up: Vec3::new(0.0, 0.898_794, -0.438_371),
        cranks: None,
        springs: [0.140, 0.130],
    },
    ways: Ways { stand: Stand::Side, dirt: false, turns: None, fixed: false },
};

/// The flanks: open to the wheel in front, to the engine behind, with a belly pan.
const SHELL: Hull = Hull(&[
    [0.130, 0.440, 1.010, 0.050, 4.0, 0.20], [0.142, 0.390, 1.040, 0.105, 4.4, 0.18], [0.200, 0.334, 1.050, 0.148, 5.0, 0.14], [0.262, 0.330, 1.035, 0.168, 6.0, 0.12], [0.285, 0.328, 0.900, 0.174, 6.0, 0.12], [0.320, 0.326, 0.835, 0.182, 7.0, 0.11], [0.390, 0.321, 0.800, 0.194, 7.0, 0.10], [0.420, 0.317, 0.803, 0.199, 7.0, 0.10], [0.500, 0.284, 0.836, 0.208, 7.0, 0.09], [0.545, 0.248, 0.875, 0.212, 7.0, 0.08], [0.590, 0.212, 0.835, 0.214, 7.0, 0.07], [0.655, 0.160, 0.720, 0.214, 7.0, 0.05], [0.700, 0.250, 0.650, 0.210, 7.0, 0.04], [0.740, 0.400, 0.600, 0.200, 7.0, 0.0],
]);

/// Everything behind the tank in one shell.
const TAIL: &[[f32; 7]] = &[
    [0.665, 0.0, 0.722, 0.090, 0.012, 0.012, 3.0], [0.680, 0.0, 0.718, 0.140, 0.030, 0.024, 4.0], [0.760, 0.0, 0.692, 0.150, 0.058, 0.056, 4.4], [0.900, 0.0, 0.665, 0.158, 0.088, 0.092, 4.6], [1.000, 0.0, 0.660, 0.158, 0.100, 0.118, 4.8], [1.100, 0.0, 0.690, 0.150, 0.080, 0.112, 4.8], [1.220, 0.0, 0.735, 0.140, 0.052, 0.104, 4.8], [1.280, 0.0, 0.755, 0.134, 0.062, 0.096, 4.6], [1.310, 0.0, 0.780, 0.130, 0.142, 0.106, 4.4], [1.335, 0.0, 0.788, 0.129, 0.150, 0.102, 4.6], [1.375, 0.0, 0.800, 0.126, 0.152, 0.092, 4.8], [1.440, 0.0, 0.822, 0.122, 0.132, 0.083, 4.8], [1.500, 0.0, 0.840, 0.118, 0.115, 0.076, 4.6], [1.570, 0.0, 0.858, 0.111, 0.096, 0.063, 4.4], [1.640, 0.0, 0.875, 0.104, 0.078, 0.050, 4.0], [1.700, 0.0, 0.880, 0.094, 0.052, 0.036, 3.6], [1.745, 0.0, 0.876, 0.078, 0.022, 0.018, 3.2], [1.766, 0.0, 0.868, 0.046, 0.008, 0.010, 2.6],
];

fn make() -> (Vec<Piece>, Vec<Fix>) {
    let mut b = Bench::default();
    let x = Vec3::X;
    let (front, rear) = (at(0.0, 0.0, FRONT.hub()), at(BASE, 0.0, REAR.hub()));
    let pivot = at(PIVOT[0], 0.0, PIVOT[1]);
    let mut t = Tubes::new(Finish::Second, light_alloy());
    t.put(&mut b, "head tube", &[HEAD.axis(0.752), HEAD.axis(0.862)], 0.0340, 4.5);
    t.shaped(&mut b, "frame beam ~", &[at(0.345, 0.040, 0.835), at(0.420, 0.094, 0.800), at(0.560, 0.136, 0.722), at(0.720, 0.146, 0.622), at(0.850, 0.134, 0.545), at(0.925, 0.124, 0.500)], [0.0140, 0.0370], 3.6);
    t.braze(&mut b, 60.0);
    let mut t = Tubes::new(Finish::Black, tube_steel());
    t.put(&mut b, "seat frame ~", &[at(0.905, 0.114, 0.560), at(1.060, 0.104, 0.660), at(1.300, 0.088, 0.745), at(1.600, 0.062, 0.845)], 0.0105, 2.0);
    t.put(&mut b, "seat frame strut ~", &[at(0.985, 0.110, 0.440), at(1.120, 0.102, 0.570), at(1.290, 0.090, 0.740)], 0.0095, 2.0);
    t.put(&mut b, "seat frame cross tube", &[at(1.120, -0.100, 0.684), at(1.120, 0.100, 0.684)], 0.0100, 2.0);
    t.braze(&mut b, 18.0);
    // cast plates carry the arm, joined across above and below it
    let plate = [[0.845, 0.585], [0.905, 0.560], [0.990, 0.520], [1.015, 0.455], [1.005, 0.305], [0.960, 0.262], [0.895, 0.275], [0.905, 0.350], [0.880, 0.430], [0.850, 0.500]];
    b.lump("frame pivot plate ~", casting(&plate, 0.104, 0.140, 0.008, 0.002), Finish::Silver, 2.6, "frame pivot plate ~");
    b.inner("frame pivot plate bolts ~", hexes(&[at(0.915, 0.142, 0.530), at(0.930, 0.142, 0.300)], x, 0.0090).with(&turned(pivot + x * 0.140, x, &[[0.0, 0.0], [0.0, 0.022], [0.006, 0.020], [0.007, 0.012], [0.002, 0.010], [0.002, 0.0]], 40)), Finish::Steel, 0.2, "frame pivot plate ~");
    b.lump("frame bridge", rod(at(0.975, -0.112, 0.490), at(0.975, 0.112, 0.490), 0.0200).with(&rod(at(0.955, -0.112, 0.295), at(0.955, 0.112, 0.295), 0.0160)), Finish::Silver, 1.8, "frame bridge");
    b.bolt("frame pivot plate ~", "frame bridge", at(0.975, 0.108, 0.490), 60.0);
    b.bolt("frame pivot plate ~", "frame bridge", at(0.955, 0.108, 0.295), 60.0);
    b.bolt("frame beam ~", "frame pivot plate ~", at(0.915, 0.126, 0.508), 70.0);
    b.bolt("frame beam ~", "frame pivot plate ~", at(0.860, 0.130, 0.542), 70.0);
    b.bolt("seat frame ~", "frame pivot plate ~", at(0.905, 0.112, 0.555), 24.0);
    b.bolt("seat frame strut ~", "frame pivot plate ~", at(0.985, 0.110, 0.445), 24.0);
    b.stage = 1;
    let n = b.count();
    vee(&mut b);
    let shift = at(0.720, 0.0, 0.375) - at(CRANK[0], 0.0, CRANK[1]);
    b.shift(n, |p| p + shift);
    // the crank, and the gears a road engine carries behind it
    let bar = |u: f32, h: f32, r: f32| rod(at(u, -0.110, h), at(u, 0.110, h), r);
    b.inner("engine shafts", bar(0.720, 0.375, 0.040).with(&bar(0.805, 0.405, 0.036)).with(&bar(0.820, 0.330, 0.032)), Finish::Steel, 16.0, "engine");
    b.bolt("frame pivot plate ~", "engine crankcase", at(0.925, 0.106, 0.400), 45.0);
    b.bolt("frame beam ~", "engine rear head", at(0.760, 0.120, 0.590), 40.0);
    let core = |h: f32, tall: f32, u: f32| Mesh::grid(30, 14, |a, v| { let y = (a * 2.0 - 1.0) * 0.150; at(u + 2.0 * y * y, y, h + (v * 2.0 - 1.0) * tall) }).thick(0.024);
    b.lump("radiator", outward(core(0.560, 0.085, 0.372)), Finish::Black, 3.2, "radiator");
    b.lump("lower radiator", outward(core(0.290, 0.070, 0.385)), Finish::Black, 2.0, "radiator");
    b.bolt("frame beam ~", "radiator", at(0.420, 0.110, 0.640), 8.0);
    b.bolt_once("engine crankcase", "lower radiator", at(0.560, 0.0, 0.300), 8.0);
    b.lump("battery", boxed(at(1.200, 0.0, 0.725), [0.060, 0.050, 0.045], 0.006), Finish::Black, 3.8, "battery");
    b.bolt("seat frame ~", "battery", at(1.200, 0.078, 0.712), 6.0);
    b.stage = 2;
    arm(&mut b, rear, pivot);
    b.stage = 3;
    front_end(&mut b, front);
    b.stage = 4;
    wheels(&mut b, front, rear);
    exhaust(&mut b);
    b.stage = 5;
    cowl(&mut b);
    flanks(&mut b);
    top(&mut b);
    b.done()
}

/// One arm on the left, thick as a thigh, with the hub's bearing in a big ring at its end.
fn arm(b: &mut Bench, rear: Vec3, pivot: Vec3) {
    let x = Vec3::X;
    let mut a = Tubes::new(Finish::Silver, light_alloy());
    a.put(b, "swing arm pivot tube", &[pivot - x * 0.098, pivot + x * 0.098], 0.0300, 5.0);
    a.shaped(b, "swing arm", &[pivot + at(0.010, 0.020, 0.004), at(1.110, 0.078, 0.402), at(1.220, 0.124, 0.385), at(1.330, 0.134, 0.358), rear + at(-0.030, 0.126, 0.004)], [0.0290, 0.0520], 5.5);
    a.shaped(b, "swing arm brace", &[pivot + at(0.010, -0.070, 0.002), at(1.080, -0.030, 0.402), at(1.180, 0.090, 0.396)], [0.0200, 0.0380], 5.0);
    a.braze(b, 70.0);
    b.weld("swing arm", "swing arm brace", 0.075, 0.02, 60.0);
    b.weld("swing arm", "swing arm pivot tube", 0.075, 0.02, 60.0);
    b.rides("swing arm hub ring", turned(rear + x * 0.092, x, &[[0.0, 0.046], [0.0, 0.074], [0.006, 0.080], [0.062, 0.080], [0.068, 0.074], [0.068, 0.046]], 72).with(&hexes(&(0..5).map(|i| { let (s, c) = (i as f32 * 1.2566).sin_cos(); rear + Vec3::new(0.161, 0.062 * c, 0.062 * s) }).collect::<Vec<_>>(), x, 0.0055)), Finish::Silver, 1.4, "swing arm");
    b.lump("swing arm axle", rod(pivot - x * 0.138, pivot + x * 0.138, 0.0110), Finish::Steel, 0.9, "swing arm axle");
    b.bolt("swing arm pivot tube", "swing arm axle", pivot + x * 0.080, 60.0);
    b.bolt("frame pivot plate ~", "swing arm axle", pivot + x * 0.120, 60.0);
    let (low, up) = (at(1.120, 0.0, 0.360), at(1.030, 0.0, 0.610));
    shock(b, "strut rear", low, up, 0.034, 0.0070, 6.0, Finish::Second, 3.0);
    b.bolt_once("swing arm brace", "strut rear damper", at(1.110, 0.0, 0.385), 40.0);
    b.bolt_once("frame bridge", "strut rear damper", at(1.000, 0.0, 0.530), 40.0);
    b.rides("swing arm guard", casting(&[[1.140, 0.470], [1.200, 0.640], [1.330, 0.690], [1.330, 0.680], [1.215, 0.625], [1.160, 0.465]], -0.070, 0.078, 0.002, 0.0), Finish::Black, 0.4, "swing arm");
}

fn front_end(b: &mut Bench, front: Vec3) {
    let x = Vec3::X;
    let fork = Fork { head: HEAD, y: 0.100, upper: [0.430, 0.945, 0.0215], lower: [0.285, 0.640, 0.0275], mm: [3.0, 4.0], finish: [Finish::Chrome, Finish::Silver], yokes: [0.742, 0.872], thick: [0.040, 0.028], yoke: Finish::Black, neck: [0.765, 0.850] };
    fork.build(b, &tube_steel(), &light_alloy());
    b.rides("fork foot ~", casting(&[[-0.034, 0.266], [-0.036, 0.326], [0.012, 0.368], [0.066, 0.416], [0.106, 0.386], [0.078, 0.318], [0.026, 0.264]], 0.080, 0.122, 0.010, 0.0).with(&hex(front + x * 0.121, x, 0.017)).with(&hexes(&[at(0.050, 0.122, 0.378), at(0.082, 0.122, 0.368)], x, 0.0055)), Finish::Silver, 0.9, "fork slider ~");
    b.bolt("fork slider ~", "front wheel casting", front + x * 0.086 + at(0.020, 0.0, 0.035), 70.0);
    clip_ons(b, HEAD, 0.100, 0.0215, 0.922, at(0.475, 0.306, 0.868), Finish::Black, [true, true]);
    let g = Guard { hub: front, from: 56.0, to: 150.0, rows: &[[56.0, 0.352, 0.026, 0.330], [63.0, 0.344, 0.052, 0.305], [78.0, 0.335, 0.066, 0.272], [95.0, 0.331, 0.069, 0.250], [120.0, 0.331, 0.069, 0.245], [140.0, 0.333, 0.066, 0.270], [150.0, 0.335, 0.060, 0.300]], crown: 0.024 };
    b.sheet("front mudguard", g.mesh().thick(0.0022), Finish::Second, 2.2, 0.8, &plastic());
    b.bolt("front mudguard", "fork slider ~", HEAD.leg(0.590, 0.074), 4.0);
    b.rides("fork hoses ~", cable(&[HEAD.leg(0.760, 0.140), at(0.215, 0.152, 0.600), at(0.165, 0.142, 0.480), at(0.115, 0.096, 0.420)], 0.0045), Finish::Black, 0.1, "fork slider ~");
}

fn wheels(b: &mut Bench, front: Vec3, rear: Vec3) {
    let x = Vec3::X;
    rolling(b, "front", front, FRONT, 0.0455, &cast(6, [0.044, 0.052], FRONT.bead - 0.015, [0.014, 0.017], 0.0140, 0.05), Finish::Second, [4.4, 4.0], 0.116);
    let g = "rear wheel";
    b.lump("rear tyre", REAR.mesh().moved(rear), Finish::Tyre, 6.2, g);
    // eight spokes from the outer lip in to one big nut
    let mut star = cast(8, [0.056, 0.030], REAR.bead - 0.015, [0.015, 0.017], 0.0140, 0.03).moved(-x * 0.034);
    star.add(&turned(-x * 0.040, x, &[[0.0, 0.0], [0.0, 0.052], [0.050, 0.058], [0.110, 0.050], [0.110, 0.0]], 60));
    b.lump("rear wheel casting", super::kit::rim(REAR.bead, 0.0700, 0.024).with(&star).moved(rear), Finish::Second, 5.4, g);
    b.inner("rear wheel nut", turned(rear - x * 0.062, -x, &[[0.0, 0.0], [0.0, 0.040], [0.006, 0.040], [0.008, 0.034], [0.022, 0.032], [0.024, 0.016], [0.018, 0.014], [0.018, 0.0]], 8).with(&hexes(&(0..8).map(|i| { let (s, c) = ((i as f32 + 0.5) * 0.7854).sin_cos(); rear + Vec3::new(-0.068, 0.046 * c, 0.046 * s) }).collect::<Vec<_>>(), -x, 0.0040)), Finish::Gold, 0.5, g);
    b.inner("rear wheel valve", rod(rear + Vec3::Y * 0.212, rear + Vec3::Y * 0.180, 0.0034), Finish::Black, 0.02, g);
    b.inner("rear axle", turned(rear + x * 0.055, x, &[[0.0, 0.0], [0.0, 0.044], [0.120, 0.044], [0.124, 0.030], [0.140, 0.028], [0.140, 0.0]], 48), Finish::Steel, 1.8, g);
    b.bolt_once("swing arm", "rear wheel casting", rear + at(-0.030, 0.085, 0.040), 90.0);
    b.bolt_once("swing arm", "rear wheel casting", rear + at(-0.030, 0.085, -0.040), 90.0);
    for s in [1.0f32, -1.0] {
        let side = if s > 0.0 { "left" } else { "right" };
        brake_disc(b, "front", side, front, s * 0.066, [0.155, 0.112], Finish::Gold, 10);
        let c = at(0.104, s * 0.066, 0.068);
        calliper(b, &format!("front brake {side}"), front + c, c.with_x(0.0), 0.052, 2, Finish::Silver, &format!("fork slider {side}"));
    }
    brake_disc(b, "rear", "left", rear, 0.076, [0.128, 0.088], Finish::Steel, 8);
    calliper(b, "rear brake", rear + at(-0.085, 0.076, 0.070), at(-0.085, 0.0, 0.070), 0.038, 1, Finish::Silver, "swing arm");
    let line = 0.178;
    b.lump("rear sprocket", sprocket(40, PITCH, 0.030, 0.006, 6).moved(rear + x * line), Finish::Steel, 1.0, g);
    let gear = at(0.900, 0.150, 0.420);
    b.inner("engine sprocket", sprocket(16, PITCH, 0.0, 0.006, 0).moved(gear), Finish::Steel, 0.4, "engine");
    let run = chain(&[[BASE, rear.y, pitch_r(40, PITCH)], [-gear.z, gear.y, pitch_r(16, PITCH)]], line, PITCH, 0.0078).map(|p| Vec3::new(p.x - 0.026 * ((BASE + p.z) / (BASE + gear.z)).clamp(0.0, 1.0), p.y, p.z));
    b.inner("chain", run, Finish::Iron, 1.7, g);
}

fn exhaust(b: &mut Bench) {
    let steel = tube_steel();
    for (s, name) in [(0.045f32, "one"), (-0.045, "two")] {
        b.sheet(&format!("exhaust front pipe {name}"), pipe(&[at(0.440, s, 0.420), at(0.425, s, 0.330), at(0.455, s, 0.230), at(0.560, s, 0.182), at(0.760, s * 0.9, 0.176), at(0.960, s * 0.6, 0.186)], 0.0180), Finish::Steel, 1.2, 1.1, &steel);
        b.bolt_once(&format!("exhaust front pipe {name}"), "engine front head", at(0.440, s, 0.425), 9.0);
        b.bolt_once(&format!("exhaust front pipe {name}"), "exhaust collector", at(0.950, s * 0.6, 0.186), 9.0);
    }
    b.lump("exhaust collector", casting(&[[0.930, 0.150], [0.930, 0.222], [1.020, 0.236], [1.090, 0.220], [1.085, 0.155]], -0.070, 0.090, 0.020, 0.0), Finish::Steel, 2.6, "exhaust collector");
    b.bolt_once("engine crankcase", "exhaust collector", at(0.940, 0.0, 0.236), 12.0);
    let up = [at(1.060, 0.085, 0.190), at(1.130, 0.130, 0.225), at(1.190, 0.180, 0.330), at(1.215, 0.200, 0.440), at(1.290, 0.200, 0.500)];
    b.sheet("exhaust riser", pipe(&up, 0.0240), Finish::Steel, 1.2, 1.5, &steel);
    b.bolt_once("exhaust riser", "exhaust collector", up[0], 9.0);
    let (a, z) = (at(1.262, 0.200, 0.482), at(1.740, 0.176, 0.700));
    let d = (z - a).normalize();
    let l = a.distance(z);
    let o = |k: f32| [0.052 * k, 0.052 * k, 2.0];
    b.lump("silencer", column(a, d, Vec3::X, &[[0.0, 0.0], [0.003, 0.50], [0.028, 0.94], [0.032, 1.0], [l - 0.030, 1.0], [l - 0.026, 0.92], [l - 0.003, 0.66], [l, 0.56]], [0.024, 0.024, 2.0], o(1.0)), Finish::Brushed, 4.2, "silencer");
    let band = |s: f32| column(a + d * s, d, Vec3::X, &[[-0.001, 0.0], [0.0, 1.0], [0.014, 1.0], [0.015, 0.0]], o(1.0), o(1.030));
    b.inner("silencer bands", band(0.034).with(&band(0.55 * l)).with(&band(l - 0.050)), Finish::Alloy, 0.2, "silencer");
    b.inner("silencer tip", hollow(&[z - d * 0.012, z + d * 0.012, z + d * 0.038], 0.0270), Finish::Steel, 0.2, "silencer");
    b.bolt_once("exhaust riser", "silencer", a, 9.0);
    b.bolt_once("seat frame left", "silencer", at(1.520, 0.120, 0.720), 10.0);
    b.rides("silencer strap", rod(at(1.500, 0.082, 0.800), at(1.530, 0.160, 0.650), 0.0060), Finish::Black, 0.1, "seat frame left");
}

/// The white bubble with its two lamps, on a blue chin.
fn cowl(b: &mut Bench) {
    let hide = plastic();
    let c = Cover::both(&[
        &[[0.062, 0.202, 0.848], [0.028, 0.172, 0.850], [0.000, 0.092, 0.850], [-0.012, 0.0, 0.850]],
        &[[0.078, 0.201, 0.900], [0.042, 0.172, 0.912], [0.006, 0.092, 0.918], [-0.007, 0.0, 0.920]],
        &[[0.120, 0.197, 0.955], [0.084, 0.166, 0.974], [0.044, 0.092, 0.985], [0.030, 0.0, 0.988]],
        &[[0.250, 0.182, 1.008], [0.190, 0.158, 1.030], [0.130, 0.090, 1.036], [0.108, 0.0, 1.038]],
        &[[0.392, 0.166, 1.022], [0.310, 0.156, 1.056], [0.200, 0.094, 1.066], [0.160, 0.0, 1.068]],
    ], [0.9, 0.9], at(0.26, 0.0, 0.92));
    let skin = |lift: f32| Mesh::grid(110, 170, |a, t| { let (a, t) = (4.0 * a, 6.0 * t); c.p(a, t) + c.out(a, t) * lift });
    let lamp = |p: Vec3, more: f32| if -p.z > 0.09 { 0.02 } else { (Vec2::new(p.x.abs() - 0.074, p.y - 0.924).length() - 0.052 - more).clamp(-0.02, 0.02) };
    b.sheet("cowl", outward(skin(0.0).drop(|p| lamp(p, 0.0)).thick(0.0025)), Finish::Second, 2.5, 1.9, &hide);
    b.rides("cowl lamp glass", outward(skin(-0.003).keep(|p| lamp(p, 0.001)).thick(0.003)), Finish::LampGlass, 0.5, "cowl");
    b.rides("cowl lamp ring", outward(skin(0.0004).drop(|p| lamp(p, -0.004)).keep(|p| lamp(p, 0.002)).thick(0.004)), Finish::Black, 0.05, "cowl");
    let look = at(-1.0, 0.0, 0.05).normalize();
    let (mut bowls, mut bulbs) = (Mesh::default(), Mesh::default());
    for y in [-0.074f32, 0.074] {
        let m = at(0.040, y, 0.922);
        bowls.add(&turned(m, -look, &[[-0.018, 0.0510], [0.0, 0.0485], [0.018, 0.0400], [0.034, 0.0240], [0.040, 0.0]], 60).thick(0.0012));
        bulbs.add(&turned(m - look * 0.030, look, &[[0.0, 0.0], [0.0, 0.010], [0.022, 0.010], [0.034, 0.006], [0.035, 0.0]], 24));
    }
    b.rides("cowl lamp bowls", bowls, Finish::Chrome, 0.4, "cowl");
    b.rides("cowl lamp bulbs", bulbs, Finish::LampGlass, 0.05, "cowl");
    let k = Cover::both(&[
        &[[0.440, 0.205, 0.748], [0.300, 0.218, 0.704], [0.158, 0.216, 0.658], [0.108, 0.172, 0.668], [0.068, 0.092, 0.690], [0.056, 0.0, 0.696]],
        &[[0.440, 0.206, 0.756], [0.300, 0.222, 0.750], [0.140, 0.224, 0.738], [0.062, 0.182, 0.748], [0.016, 0.094, 0.768], [0.004, 0.0, 0.774]],
        &[[0.440, 0.204, 0.764], [0.300, 0.210, 0.782], [0.140, 0.206, 0.818], [0.050, 0.180, 0.849], [0.001, 0.092, 0.851], [-0.012, 0.0, 0.851]],
    ], [0.8, 0.9], at(0.30, 0.0, 0.76));
    b.sheet("cowl chin", k.all([50, 220], 0.0, 0.0025), Finish::Third, 2.5, 1.6, &hide);
    b.weld("cowl", "cowl chin", 0.020, 0.04, 1.2);
    b.rides("cowl line", k.part([1.93, 2.0], [3.0, 7.0], [3, 110], 0.0010, 0.0006), Finish::Gold, 0.01, "cowl chin");
    let mut stay = Tubes::new(Finish::Black, tube_steel());
    stay.put(b, "cowl stay ~", &[at(0.300, 0.024, 0.800), at(0.200, 0.090, 0.812), at(0.100, 0.162, 0.836)], 0.0065, 1.4);
    b.bolt("cowl stay ~", "head tube", at(0.300, 0.026, 0.800), 9.0);
    b.bolt("cowl stay ~", "cowl chin", at(0.092, 0.176, 0.838), 5.0);
    // a clear bubble
    let s = Cover::both(&[
        &[[0.396, 0.158, 1.026], [0.320, 0.148, 1.056], [0.206, 0.088, 1.066], [0.166, 0.0, 1.068]],
        &[[0.402, 0.132, 1.090], [0.340, 0.120, 1.110], [0.258, 0.068, 1.120], [0.226, 0.0, 1.122]],
        &[[0.410, 0.092, 1.138], [0.376, 0.080, 1.156], [0.326, 0.044, 1.168], [0.306, 0.0, 1.171]],
    ], [0.9, 0.9], at(0.42, 0.0, 1.0));
    b.sheet("cowl screen", s.all([56, 80], 0.0, 0.0025), Finish::Glass, 2.5, 0.5, &hide);
    b.weld("cowl screen", "cowl", 0.03, 0.05, 0.9);
    let look = at(0.88, 0.0, 0.47).normalize();
    let turn = Quat::from_rotation_arc(Vec3::Y, look);
    let c = at(0.215, 0.0, 0.985);
    b.rides("dash", boxed(-Vec3::Y * 0.016, [0.125, 0.018, 0.050], 0.014).turned(turn).moved(c), Finish::Black, 0.8, "cowl stay left");
    let (mut faces, mut rings, mut hands) = (Mesh::default(), Mesh::default(), Mesh::default());
    for (y, r, a) in [(0.0f32, 0.044f32, -1.4f32), (0.084, 0.036, 0.4), (-0.084, 0.030, -0.5)] {
        let f = c + turn * Vec3::new(y, 0.0030, 0.0);
        faces.add(&turned(f, look, &[[0.0, 0.0], [0.0, r], [0.0012, r], [0.0014, 0.0]], 48));
        rings.add(&turned(f, look, &[[0.0, r], [0.005, r + 0.003], [0.008, r + 0.001], [0.004, r - 0.002]], 48));
        let d = turn * Vec3::new(a.sin(), 0.0, -a.cos());
        hands.add(&rod(f + look * 0.003 - d * 0.2 * r, f + look * 0.003 + d * 0.8 * r, 0.0011));
    }
    b.rides("dash faces", faces, Finish::White, 0.1, "cowl stay left");
    b.rides("dash rings", rings, Finish::Black, 0.05, "cowl stay left");
    b.rides("dash hands", hands, Finish::Red, 0.01, "cowl stay left");
    b.rides("mirror shell ~", loft(&[[0.226, 0.262, 1.105, 0.030, 0.020, 0.020, 3.0], [0.236, 0.262, 1.106, 0.050, 0.032, 0.030, 3.6], [0.290, 0.262, 1.108, 0.058, 0.037, 0.034, 4.0], [0.312, 0.262, 1.108, 0.060, 0.038, 0.035, 4.0]], 40, 60), Finish::Second, 0.4, "cowl");
    b.rides("mirror glass ~", boxed(at(0.312, 0.262, 1.109), [0.053, 0.032, 0.001], 0.001), Finish::Mirror, 0.05, "cowl");
    b.rides("mirror stalk ~", Mesh::sweep(&crate::shape::path(&[at(0.255, 0.160, 1.018), at(0.262, 0.196, 1.040), at(0.270, 0.222, 1.080)], 0.006), &crate::kit::ellipse(0.008, 0.017, 18), true, false, |_| Vec3::Z, |_| 1.0), Finish::Second, 0.1, "cowl");
    for (side, s) in [("left", 1.0f32), ("right", -1.0)] {
        let p = at(0.138, s * 0.236, 0.728);
        b.rides(&format!("cowl blinker {side}"), boxed(p, [0.026, 0.026, 0.020], 0.008), Finish::Amber, 0.1, "cowl chin");
        b.rides(&format!("cowl blinker cup {side}"), boxed(p + at(0.016, -s * 0.004, 0.0), [0.027, 0.028, 0.012], 0.007), Finish::Black, 0.1, "cowl chin");
    }
}

fn flanks(b: &mut Bench) {
    let hide = plastic();
    let gap = |p: Vec3| {
        let (u, h, y) = (-p.z, p.y, p.x.abs());
        let wheel = (y - 0.130).max(u - 0.460).max(0.160 - h);
        let engine = (y - 0.150).max(0.700 - u).max(0.262 - h);
        let duct = polygon(Vec2::new(u, h), &[Vec2::new(0.352, 0.738), Vec2::new(0.440, 0.576), Vec2::new(0.482, 0.604), Vec2::new(0.405, 0.745)], 0.0).max(0.10 - y);
        let slot = polygon(Vec2::new(u, h), &[Vec2::new(0.512, 0.452), Vec2::new(0.474, 0.452), Vec2::new(0.466, 0.276), Vec2::new(0.498, 0.290)], 0.0).max(0.10 - y);
        wheel.min(engine).min(duct).min(slot).min(0.728 - h).clamp(-0.02, 0.02)
    };
    b.sheet("fairing", outward(SHELL.mesh(170, 380).drop(gap).thick(0.0025)), Finish::Second, 2.5, 5.0, &hide);
    let on = |lift: f32| move |u: f32, h: f32| SHELL.flank(u, h) + lift;
    let cut = |p: Vec3| { let g = Vec2::new(-p.z, p.y); polygon(g, &[Vec2::new(0.352, 0.738), Vec2::new(0.440, 0.576), Vec2::new(0.482, 0.604), Vec2::new(0.405, 0.745)], 0.0).min(polygon(g, &[Vec2::new(0.512, 0.452), Vec2::new(0.474, 0.452), Vec2::new(0.466, 0.276), Vec2::new(0.498, 0.290)], 0.0)).clamp(-0.02, 0.02) };
    let red = [[0.708, 0.652], [0.492, 0.586], [0.284, 0.518], [0.306, 0.455], [0.328, 0.400], [0.338, 0.160], [0.350, 0.142], [0.392, 0.142], [0.521, 0.335], [0.690, 0.470], [0.850, 0.545], [0.856, 0.556], [0.800, 0.602]];
    b.rides("fairing red ~", panel(&red, on(0.0008), 0.0010).drop(cut), Finish::Paint, 0.4, "fairing");
    let blue = [[0.600, 0.722], [0.440, 0.722], [0.300, 0.700], [0.176, 0.654], [0.284, 0.524], [0.492, 0.592], [0.704, 0.658]];
    b.rides("fairing blue ~", panel(&blue, on(0.0008), 0.0010).drop(cut), Finish::Third, 0.2, "fairing");
    let holes = panel(&[[0.340, 0.742], [0.436, 0.566], [0.494, 0.602], [0.412, 0.748]], on(-0.016), 0.001).with(&panel(&[[0.522, 0.462], [0.464, 0.462], [0.456, 0.266], [0.508, 0.282]], on(-0.016), 0.001));
    b.rides("fairing ducts ~", holes, Finish::Black, 0.05, "fairing");
    let lines = stripe(&[[0.284, 0.521], [0.390, 0.555]], 0.0020, on(0.0022)).with(&stripe(&[[0.500, 0.591], [0.706, 0.655]], 0.0020, on(0.0022))).with(&stripe(&[[0.394, 0.144], [0.521, 0.336], [0.690, 0.471], [0.848, 0.545]], 0.0020, on(0.0022))).with(&stripe(&[[0.182, 0.651], [0.300, 0.692], [0.345, 0.704]], 0.0020, on(0.0022)));
    b.rides("fairing lines ~", lines, Finish::Gold, 0.02, "fairing");
    b.rides("fairing screws ~", screws(&[[0.655, 0.655], [0.760, 0.600], [0.560, 0.560], [0.345, 0.500], [0.850, 0.240], [0.960, 0.180], [0.460, 0.170]], 0.0085, on(0.0014)), Finish::Steel, 0.04, "fairing");
    b.rides("fairing slot ~", panel(&[[0.792, 0.190], [0.804, 0.248], [0.822, 0.244], [0.822, 0.180]], on(0.0010), 0.001), Finish::Black, 0.02, "fairing");
    b.weld("fairing", "cowl chin", 0.026, 0.05, 1.2);
    b.bolt("fairing", "frame beam ~", at(0.600, 0.175, 0.690), 6.0);
    b.bolt("fairing", "frame beam ~", at(0.780, 0.170, 0.590), 6.0);
    b.bolt("fairing", "engine crankcase", at(0.760, 0.140, 0.260), 6.0);
}

fn top(b: &mut Bench) {
    let hide = plastic();
    let tank = loft(&[[0.398, 0.0, 0.850, 0.050, 0.030, 0.040, 2.6], [0.410, 0.0, 0.850, 0.090, 0.070, 0.070, 3.0], [0.450, 0.0, 0.850, 0.118, 0.104, 0.090, 3.2], [0.520, 0.0, 0.848, 0.140, 0.134, 0.095, 3.0], [0.650, 0.0, 0.842, 0.156, 0.142, 0.098, 2.9], [0.770, 0.0, 0.838, 0.154, 0.140, 0.092, 2.9], [0.880, 0.0, 0.828, 0.138, 0.122, 0.078, 2.9], [0.950, 0.0, 0.818, 0.116, 0.084, 0.062, 2.9], [0.990, 0.0, 0.805, 0.088, 0.036, 0.040, 2.8], [1.000, 0.0, 0.800, 0.050, 0.014, 0.020, 2.5]], 120, 170);
    b.sheet("tank", tank.clone(), Finish::Second, 2.0, 12.0, &light_alloy());
    let edge = |u: f32| crate::works::glide(&[[0.40, 0.850], [0.464, 0.859], [0.650, 0.888], [0.800, 0.896], [0.954, 0.894], [1.00, 0.89]], u);
    let fine = tank.refine(0.008);
    b.rides("tank blue", outward(fine.clone().offset(0.0008).keep(|p| (p.y - edge(-p.z)).clamp(-0.02, 0.02)).thick(0.0008)), Finish::Third, 0.2, "tank");
    b.rides("tank line", outward(fine.offset(0.0014).keep(|p| ((p.y - edge(-p.z) - 0.0015).abs() - 0.0022).clamp(-0.02, 0.02)).thick(0.0008)), Finish::Gold, 0.02, "tank");
    let cap = at(0.545, 0.0, 0.984);
    b.rides("tank cap", turned(cap, Vec3::Y, &[[-0.006, 0.0], [-0.006, 0.034], [0.010, 0.034], [0.014, 0.030], [0.016, 0.012], [0.024, 0.010], [0.024, 0.0]], 44), Finish::Alloy, 0.3, "tank");
    b.rides("tank breather", cable(&[cap + Vec3::Y * 0.022, at(0.520, 0.010, 1.030), at(0.460, 0.040, 1.020), at(0.430, 0.070, 0.920), at(0.425, 0.090, 0.840)], 0.0045), Finish::Tape, 0.05, "tank");
    b.bolt("tank", "frame beam ~", at(0.560, 0.130, 0.758), 10.0);
    b.bolt("tank", "frame beam ~", at(0.780, 0.130, 0.740), 10.0);
    let skin = loft(TAIL, 190, 170);
    let open = |p: Vec3| {
        let (u, y) = (-p.z, p.x.abs());
        let floor = crate::works::glide(&[[0.80, 0.640], [1.0, 0.600], [1.10, 0.625], [1.28, 0.690], [1.50, 0.790], [1.64, 0.850]], u);
        (y - 0.100).max(p.y - floor).max(u - 1.62).clamp(-0.02, 0.02)
    };
    b.sheet("tail", outward(skin.clone().drop(open).thick(0.0025)), Finish::Paint, 2.5, 3.6, &hide);
    let fine = skin.refine(0.010);
    let some = |k: &[[f32; 2]], lift: f32| { let k: Vec<Vec2> = k.iter().map(|q| Vec2::from(*q)).collect(); outward(fine.clone().drop(open).offset(lift).keep(|p| polygon(seen(p), &k, 0.0).clamp(-0.02, 0.02)).thick(0.0008)) };
    b.rides("tail white", some(&[[0.80, 0.500], [0.80, 0.590], [1.000, 0.588], [1.300, 0.712], [1.480, 0.795], [1.800, 0.872], [1.85, 0.800], [1.400, 0.640], [1.050, 0.480]], 0.0008), Finish::Second, 0.2, "tail");
    b.rides("tail blue", some(&[[0.600, 0.560], [0.720, 0.640], [0.800, 0.668], [1.000, 0.712], [1.250, 0.780], [1.362, 0.806], [1.362, 1.000], [0.600, 1.000]], 0.0008), Finish::Third, 0.2, "tail");
    b.rides("tail line", some(&[[0.800, 0.665], [1.000, 0.709], [1.250, 0.777], [1.362, 0.803], [1.362, 0.807], [1.250, 0.781], [1.000, 0.713], [0.800, 0.669]], 0.0016), Finish::Gold, 0.01, "tail");
    b.rides("tail window", some(&[[0.846, 0.700], [0.850, 0.722], [0.905, 0.735], [0.985, 0.735], [0.985, 0.700], [0.960, 0.680], [0.860, 0.682]], 0.0018), Finish::Black, 0.02, "tail");
    b.bolt("tail", "seat frame ~", at(1.060, 0.130, 0.660), 5.0);
    b.bolt("tail", "seat frame ~", at(1.450, 0.095, 0.800), 5.0);
    let seat = loft(&[[0.985, 0.0, 0.772, 0.070, 0.012, 0.020, 2.8], [1.000, 0.0, 0.774, 0.122, 0.022, 0.026, 3.6], [1.080, 0.0, 0.776, 0.138, 0.028, 0.030, 4.0], [1.180, 0.0, 0.792, 0.134, 0.030, 0.030, 4.0], [1.255, 0.0, 0.806, 0.120, 0.026, 0.026, 3.6], [1.270, 0.0, 0.808, 0.070, 0.012, 0.016, 2.8]], 70, 90);
    b.sheet("seat", seat, Finish::Leather, 4.0, 1.4, &hide);
    b.weld("seat", "tail", 0.05, 0.08, 1.0);
    b.rides("seat pad", loft(&[[1.262, 0.0, 0.880, 0.060, 0.026, 0.026, 2.8], [1.270, 0.0, 0.882, 0.100, 0.038, 0.040, 3.4], [1.300, 0.0, 0.886, 0.108, 0.040, 0.042, 3.6], [1.322, 0.0, 0.888, 0.100, 0.034, 0.036, 3.2]], 26, 64), Finish::Leather, 0.3, "tail");
    b.rides("tail lamp", boxed(at(1.700, 0.0, 0.832), [0.052, 0.018, 0.020], 0.006), Finish::RedLens, 0.2, "tail");
    b.rides("tail lamp box", boxed(at(1.672, 0.0, 0.834), [0.058, 0.022, 0.018], 0.006), Finish::Black, 0.2, "tail");
    b.rides("number plate holder", casting(&[[1.640, 0.830], [1.700, 0.812], [1.742, 0.700], [1.790, 0.672], [1.782, 0.660], [1.722, 0.690], [1.680, 0.780], [1.630, 0.800]], -0.062, 0.062, 0.004, 0.0), Finish::Black, 0.4, "tail");
    blinker(b, "rear blinker", at(1.700, 0.125, 0.772), at(1.0, 0.0, 0.0), 0.021, Finish::Black, "tail");
    b.rides("rear blinker stalk", rod(at(1.690, -0.120, 0.772), at(1.690, 0.120, 0.772), 0.0060), Finish::Black, 0.03, "tail");
    let base = at(1.090, 0.164, 0.366);
    b.rides("foot peg ~", peg(base, 0.080, 0.0105).with(&casting(&[[0.985, 0.440], [1.040, 0.540], [1.140, 0.525], [1.150, 0.490], [1.115, 0.360], [1.075, 0.345]], 0.148, 0.156, 0.003, 0.0)), Finish::Silver, 0.5, "frame pivot plate ~");
    b.rides("foot pedal ~", pipe(&[at(1.060, 0.178, 0.345), at(0.990, 0.192, 0.330), at(0.930, 0.196, 0.345)], 0.0060).with(&peg(at(0.930, 0.196, 0.345), 0.034, 0.0068)), Finish::Silver, 0.2, "frame pivot plate ~");
    b.rides("side stand", rod(at(0.880, 0.120, 0.240), at(1.100, 0.182, 0.210), 0.0090), Finish::Black, 0.7, "engine crankcase");
}
