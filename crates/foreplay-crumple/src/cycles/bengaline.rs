// SPDX-License-Identifier: MPL-2.0
//! Bengaline: a street bike of 2014 drawn like a record breaker. One black shell from the road to
//! the tank swallows engine, frame and radiator; gold lines run round its edges, the nose is a
//! drop over the bars, and two bare struts hold up the tail.

use super::dupioni::{CRANK, motor};
use super::kit::{Cover, Fit, Head, Hull, Tread, Tubes, Tyre, chain, casting, hex, hexes, hollow, light_alloy, outward, pipe, pitch_r, plastic, pod, shock, sprocket, tube_steel};
use super::moto::{Fork, blinker, brake_disc, calliper, cast, clip_ons, panel, peg, rolling, screws, stripe};
use super::{Cycle, Stand, Ways};
use crate::kit::{Bench, Car, Drives, Finish, Piece, Trim, at, boxed, ellipse, rod, turned};
use crate::rig::Fix;
use crate::shape::{Mesh, ease, path, rounded};
use crate::works::glide;
use bevy_math::{Quat, Vec2, Vec3};

const HEAD: Head = Head::new(36.0, 0.140, 0.063);
const BASE: f32 = 1.640;
const FRONT: Tyre = Tyre { r: 0.300, wide: 0.120, bead: 0.2185, sag: 0.004, tread: Tread::Sport };
const REAR: Tyre = Tyre { r: 0.320, wide: 0.190, bead: 0.2185, sag: 0.005, tread: Tread::Sport };
const PITCH: f32 = 0.015_875;
const PIVOT: [f32; 2] = [1.165, 0.345];

pub const CYCLE: Cycle = Cycle {
    car: Car {
        name: "bengaline",
        trim: Trim { paint: [0.010, 0.010, 0.011], second: [0.62, 0.36, 0.09], metal: 0.15, seats: [0.02; 3], carpet: [0.02; 3] },
        weighs: 198.0,
        drives: Drives { low: true, top_speed: 78.0, to_sixty: 2.9, grip: 1.1, front_drive: 0.0, redline_rpm: 10_500.0, drag_area: 0.38, spring: 25_000.0 },
        make,
    },
    fit: Fit {
        seat: Vec3::new(0.0, 0.722, -1.180),
        grip: Vec3::new(0.262, 0.777, -0.440),
        peg: Vec3::new(0.218, 0.300, -1.090),
        head: Vec3::new(0.0, 0.75, -0.404_91),
        up: Vec3::new(0.0, 0.809_017, -0.587_785),
        cranks: None,
        springs: [0.080, 0.070],
    },
    ways: Ways { stand: Stand::Side, dirt: false, turns: None, fixed: false },
};

/// The shell: a tall narrow box with a round front edge, cut back over the radiator for the bars,
/// then the tank.
const SHELL: Hull = Hull(&[
    [0.090, 0.450, 1.215, 0.070, 5.0, 0.30], [0.100, 0.415, 1.245, 0.118, 5.5, 0.28], [0.130, 0.396, 1.268, 0.146, 6.0, 0.25], [0.200, 0.386, 1.278, 0.164, 6.0, 0.24], [0.320, 0.382, 1.262, 0.178, 6.0, 0.24], [0.440, 0.380, 1.238, 0.181, 6.0, 0.24], [0.515, 0.380, 1.205, 0.180, 6.0, 0.24], [0.560, 0.392, 1.172, 0.177, 5.6, 0.24],
    [0.592, 0.425, 1.150, 0.170, 5.0, 0.24], [0.620, 0.480, 1.130, 0.160, 4.4, 0.22], [0.645, 0.535, 1.114, 0.153, 4.0, 0.18], [0.680, 0.562, 1.090, 0.151, 3.8, 0.14], [0.730, 0.572, 1.050, 0.153, 3.6, 0.12], [0.775, 0.578, 1.005, 0.147, 3.4, 0.10], [0.810, 0.585, 0.940, 0.130, 3.2, 0.10], [0.838, 0.600, 0.865, 0.102, 3.0, 0.08], [0.856, 0.630, 0.795, 0.066, 2.8, 0.0], [0.863, 0.665, 0.745, 0.028, 2.5, 0.0],
]);

fn make() -> (Vec<Piece>, Vec<Fix>) {
    let mut b = Bench::default();
    let x = Vec3::X;
    let (front, rear) = (at(0.0, 0.0, FRONT.hub()), at(BASE, 0.0, REAR.hub()));
    let pivot = at(PIVOT[0], 0.0, PIVOT[1]);
    // a backbone, two legs down to the pivot, and thin rails under the seat
    let mut t = Tubes::new(Finish::Black, tube_steel());
    t.put(&mut b, "head tube", &[HEAD.axis(0.690), HEAD.axis(0.812)], 0.0340, 4.0);
    t.put(&mut b, "frame spine ~", &[at(0.440, 0.028, 0.752), at(0.610, 0.085, 0.752), at(0.850, 0.108, 0.725), at(1.030, 0.110, 0.630), at(1.130, 0.112, 0.480), at(PIVOT[0], 0.112, 0.345)], 0.0170, 2.4);
    t.put(&mut b, "frame down tube ~", &[at(0.410, 0.028, 0.705), at(0.560, 0.080, 0.640), at(0.720, 0.110, 0.580)], 0.0140, 2.0);
    t.put(&mut b, "frame strut ~", &[at(0.720, 0.110, 0.580), at(0.850, 0.108, 0.720)], 0.0125, 2.0);
    t.put(&mut b, "frame cross tube", &[at(1.030, -0.108, 0.630), at(1.030, 0.108, 0.630)], 0.0140, 2.0);
    t.put(&mut b, "frame front cross tube", &[at(0.640, -0.084, 0.752), at(0.640, 0.084, 0.752)], 0.0120, 2.0);
    t.braze(&mut b, 34.0);
    let mut s = Tubes::new(Finish::Black, tube_steel());
    s.put(&mut b, "seat frame ~", &[at(1.030, 0.110, 0.640), at(1.200, 0.098, 0.672), at(1.360, 0.094, 0.678), at(1.440, 0.070, 0.690)], 0.0110, 2.0);
    s.put(&mut b, "seat frame cross tube", &[at(1.365, -0.092, 0.678), at(1.365, 0.092, 0.678)], 0.0110, 2.0);
    s.braze(&mut b, 18.0);
    b.weld("seat frame ~", "frame spine ~", 0.05, 0.02, 20.0);
    b.stage = 1;
    // the twin stands with its V upright, filling the shell from side to side
    let n = b.count();
    motor(&mut b);
    let turn = Quat::from_rotation_x(-0.42);
    let (from, to) = (at(CRANK[0], 0.0, CRANK[1]), at(0.863, 0.0, 0.318));
    b.shift(n, |p| { let q = to + turn * (p - from); Vec3::new(q.x * 0.86, q.y, q.z) });
    b.bolt("frame down tube ~", "engine front cylinder", at(0.715, 0.085, 0.545), 36.0);
    b.bolt("frame spine ~", "engine crankcase", at(PIVOT[0] - 0.040, 0.090, 0.420), 40.0);
    b.bolt("frame cross tube", "engine rear head", at(1.010, 0.060, 0.610), 30.0);
    b.lump("oil tank", boxed(at(1.110, 0.0, 0.240), [0.110, 0.080, 0.040], 0.02), Finish::Alloy, 4.0, "oil tank");
    b.bolt_once("engine crankcase", "oil tank", at(1.080, 0.0, 0.270), 14.0);
    b.lump("battery", boxed(at(0.930, 0.0, 0.700), [0.060, 0.040, 0.060], 0.006), Finish::Black, 3.0, "battery");
    b.bolt("frame spine ~", "battery", at(0.930, 0.062, 0.700), 6.0);
    let core = Mesh::grid(30, 30, |a, v| at(0.455, (a * 2.0 - 1.0) * 0.105, 0.150 + 0.370 * v)).thick(0.030);
    b.lump("radiator", outward(core), Finish::Black, 3.8, "radiator");
    b.bolt("radiator", "frame down tube ~", at(0.480, 0.055, 0.600), 8.0);
    b.bolt_once("radiator", "engine crankcase", at(0.560, 0.0, 0.260), 8.0);
    b.stage = 2;
    // a slab of black alloy on each side, and a strut standing on its tail
    let mut a = Tubes::new(Finish::Black, light_alloy());
    let line = [pivot + x * 0.090, at(1.240, 0.112, 0.342), at(1.330, 0.120, 0.338), at(1.480, 0.128, 0.330), rear + at(0.020, 0.128, 0.0)];
    a.shaped(&mut b, "swing arm ~", &line, [0.0125, 0.0520], 5.0);
    a.put(&mut b, "swing arm cross tube", &[pivot - x * 0.092, pivot + x * 0.092], 0.032, 4.5);
    a.braze(&mut b, 40.0);
    b.rides("swing arm skin ~", panel(&[[1.225, 0.438], [1.300, 0.424], [1.480, 0.374], [1.660, 0.352], [1.682, 0.330], [1.676, 0.300], [1.640, 0.284], [1.440, 0.268], [1.290, 0.246], [1.235, 0.246], [1.215, 0.300]], |u, h| glide(&[[1.215, 0.126], [1.330, 0.134], [1.480, 0.142], [1.660, 0.142]], u) - 0.010 * ease(0.030, 0.0, (h - 0.246 - 0.10 * (u - 1.23)).abs()), 0.010).with(&screws(&[[1.275, 0.330], [1.275, 0.290], [1.600, 0.318]], 0.008, |_, _| 0.136)), Finish::Black, 1.6, "swing arm ~");
    b.rides("swing arm eye ~", casting(&[[1.590, 0.352], [1.690, 0.352], [1.705, 0.315], [1.690, 0.282], [1.590, 0.285]], 0.118, 0.148, 0.006, 0.0).with(&hex(rear + x * 0.146, x, 0.019)).with(&hex(at(1.700, 0.134, 0.316), at(1.0, 0.0, 0.0), 0.007)), Finish::Alloy, 0.5, "swing arm ~");
    b.lump("swing arm axle", rod(pivot - x * 0.128, pivot + x * 0.128, 0.0110).with(&hex(pivot + x * 0.126, x, 0.013)).with(&hex(pivot - x * 0.126, -x, 0.013)), Finish::Steel, 0.8, "swing arm axle");
    b.bolt("swing arm cross tube", "swing arm axle", pivot + x * 0.075, 55.0);
    b.bolt("frame spine ~", "swing arm axle", pivot + x * 0.112, 55.0);
    for (side, y) in [("left", 0.112f32), ("right", -0.112)] {
        let (low, top) = (at(1.468, y * 1.12, 0.400), at(1.366, y, 0.652));
        let name = format!("strut {side}");
        shock(&mut b, &name, low, top, 0.031, 0.0052, 7.5, Finish::Iron, 2.0);
        let d = (top - low).normalize();
        b.inner(&format!("{name} bottle"), rod(low + d * 0.165 + at(0.045, 0.0, 0.020), low + d * 0.265 + at(0.045, 0.0, 0.020), 0.0165).with(&rod(low + d * 0.240, low + d * 0.250 + at(0.045, 0.0, 0.020), 0.008)), Finish::Black, 0.4, &name);
        b.bolt_once("seat frame cross tube", &format!("{name} damper"), at(1.366, y * 0.90, 0.672), 30.0);
        b.bolt_once(&format!("swing arm {side}"), &format!("{name} damper"), at(1.470, y * 1.13, 0.375), 30.0);
    }
    b.stage = 3;
    steering(&mut b, front);
    b.stage = 4;
    wheels(&mut b, front, rear);
    b.stage = 5;
    shell(&mut b);
    nose(&mut b);
    saddle(&mut b);
    b.done()
}

fn steering(b: &mut Bench, front: Vec3) {
    let x = Vec3::X;
    let fork = Fork { head: HEAD, y: 0.100, upper: [0.432, 0.822, 0.0275], lower: [0.318, 0.560, 0.0215], mm: [3.0, 3.0], finish: [Finish::Black, Finish::Steel], yokes: [0.682, 0.806], thick: [0.044, 0.028], yoke: Finish::Black, neck: [0.705, 0.795] };
    fork.build(b, &light_alloy(), &tube_steel());
    b.rides("fork foot ~", casting(&[[-0.034, 0.262], [-0.038, 0.322], [0.012, 0.372], [0.060, 0.392], [0.105, 0.352], [0.060, 0.296], [0.022, 0.262]], 0.076, 0.124, 0.010, 0.0).with(&hex(front + x * 0.123, x, 0.017)).with(&hexes(&[at(0.020, 0.124, 0.345), at(0.045, 0.124, 0.362)], x, 0.0050)), Finish::Black, 0.9, "fork slider ~");
    b.bolt("fork slider ~", "front wheel casting", front + x * 0.090 + at(0.030, 0.0, 0.048), 70.0);
    clip_ons(b, HEAD, 0.100, 0.0275, 0.770, at(0.462, 0.318, 0.776), Finish::Alloy, [true, true]);
}

fn wheels(b: &mut Bench, front: Vec3, rear: Vec3) {
    let x = Vec3::X;
    // seven broad blades
    rolling(b, "front", front, FRONT, 0.0455, &cast(6, [0.044, 0.050], FRONT.bead - 0.016, [0.017, 0.030], 0.0110, 0.05), Finish::Black, [4.4, 3.6], 0.108);
    rolling(b, "rear", rear, REAR, 0.0760, &cast(6, [0.052, 0.072], REAR.bead - 0.018, [0.020, 0.036], 0.0160, 0.02), Finish::Black, [6.4, 4.8], 0.142);
    for s in [1.0f32, -1.0] {
        let side = if s > 0.0 { "left" } else { "right" };
        brake_disc(b, "front", side, front, s * 0.064, [0.160, 0.126], Finish::Black, 10);
        let c = Vec3::new(s * 0.064, 0.062, -0.127);
        calliper(b, &format!("front brake {side}"), front + c, c - x * c.x, 0.054, 2, Finish::Black, &format!("fork slider {side}"));
    }
    let bolt = |y: f32| rear + at(-0.045, y, 0.010);
    b.bolt("swing arm ~", "rear wheel casting", bolt(0.110), 80.0);
    brake_disc(b, "rear", "right", rear, -0.092, [0.110, 0.080], Finish::Black, 8);
    calliper(b, "rear brake", rear + at(-0.070, -0.092, 0.075), at(-0.070, 0.0, 0.075), 0.034, 1, Finish::Black, "swing arm right");
    let line = 0.096;
    b.lump("rear sprocket", sprocket(42, PITCH, 0.050, 0.006, 6).moved(rear + x * line), Finish::Iron, 1.1, "rear wheel");
    let gear = at(1.045, line, 0.348);
    b.inner("engine sprocket", sprocket(16, PITCH, 0.0, 0.006, 0).moved(gear), Finish::Steel, 0.4, "engine");
    b.inner("chain", chain(&[[BASE, rear.y, pitch_r(42, PITCH)], [-gear.z, gear.y, pitch_r(16, PITCH)]], line, PITCH, 0.0078), Finish::Iron, 1.8, "rear wheel");
    // fine gold writing on the rims
    for (end, c, t, half) in [("front", front, FRONT, 0.0455f32), ("rear", rear, REAR, 0.0760)] {
        let arc = |from: f32| Mesh::grid(24, 2, |a, v| { let (p, q) = (from + 0.42 * a).sin_cos(); let r = t.bead - 0.008 + 0.006 * v; Vec3::new(half + 0.0032, r * q, r * p) }).thick(0.0004);
        b.inner(&format!("{end} wheel marks"), outward(arc(0.6).with(&arc(3.74))).both().moved(c), Finish::Second, 0.01, &format!("{end} wheel"));
    }
}

fn shell(b: &mut Bench) {
    let x = Vec3::X;
    let hide = plastic();
    // the mouth in front is a tall rounded window
    let mouth = |p: Vec3, more: f32| if -p.z > 0.440 { 0.02 } else { (rounded(Vec2::new(p.x, p.y - 0.325), Vec2::new(0.084, 0.180), 0.070) - more).clamp(-0.02, 0.02) };
    let slot = |p: Vec3| rounded(Vec2::new(-p.z - 0.618, p.y - 0.372), Vec2::new(0.0075, 0.158), 0.006).max(0.10 - p.x.abs()).clamp(-0.02, 0.02);
    let skin = SHELL.mesh(200, 420);
    b.sheet("fairing shell", outward(skin.clone().drop(|p| mouth(p, 0.0)).drop(slot).thick(0.0028)), Finish::Paint, 2.8, 14.0, &hide);
    let on = |lift: f32| move |u: f32, h: f32| SHELL.flank(u, h) + lift;
    // woven carbon where the knees and the engine are, lacquer on the edges
    b.rides("fairing carbon ~", panel(&[[0.470, 0.112], [0.470, 0.505], [0.495, 0.545], [0.590, 0.582], [0.720, 0.600], [0.905, 0.610], [1.045, 0.585], [1.180, 0.440], [1.180, 0.112]], on(0.0008), 0.0010).drop(slot), Finish::Carbon, 0.30, "fairing shell");
    let grille = (0..34).fold(Mesh::default(), |mut m, i| { let h = 0.160 + 0.0100 * i as f32; m.add(&boxed(at(0.408, 0.0, h), [0.086, 0.0012, 0.010], 0.0008)); m });
    b.rides("fairing grille", grille, Finish::Black, 0.3, "fairing shell");
    let lip = |lo: f32, hi: f32, l: f32| outward(skin.clone().offset(l).keep(|p| mouth(p, hi).max(-mouth(p, lo))).thick(0.0008));
    b.rides("fairing mouth lip", lip(0.0, 0.007, 0.0006), Finish::Second, 0.02, "fairing shell");
    // twin gold lines: up the front edge and in over the scoop, and down behind the knee
    let ahead = [[0.447, 0.106], [0.447, 0.300], [0.447, 0.490], [0.462, 0.532], [0.520, 0.572], [0.588, 0.606], [0.618, 0.650], [0.624, 0.720], [0.632, 0.790], [0.648, 0.834]];
    let behind = [[1.200, 0.106], [1.202, 0.300], [1.202, 0.450], [1.180, 0.490], [1.080, 0.600], [0.985, 0.700], [0.920, 0.780], [0.880, 0.824]];
    let mut gold = Mesh::default();
    for l in [&ahead[..], &behind[..]] {
        for off in [-0.0050f32, 0.0050] {
            let l: Vec<[f32; 2]> = l.iter().map(|p| [p[0] + off, p[1]]).collect();
            gold.add(&stripe(&l, if off < 0.0 { 0.0034 } else { 0.0018 }, on(0.0012)));
        }
    }
    b.rides("fairing lines ~", gold, Finish::Second, 0.03, "fairing shell");
    b.rides("fairing slot ~", panel(&[[0.612, 0.216], [0.612, 0.528], [0.625, 0.528], [0.625, 0.216]], on(-0.022), 0.002), Finish::Black, 0.05, "fairing shell");
    b.rides("fairing slot foil ~", Mesh::sweep(&[at(0.600, SHELL.flank(0.600, 0.220) + 0.002, 0.216), at(0.600, SHELL.flank(0.600, 0.370) + 0.002, 0.372), at(0.600, SHELL.flank(0.600, 0.520) + 0.002, 0.528)], &ellipse(0.0020, 0.0060, 12), true, false, |_| x, |_| 1.0), Finish::Brushed, 0.05, "fairing shell");
    // the lid over the crank on both sides
    let c = at(0.863, SHELL.flank(0.863, 0.318) - 0.012, 0.318);
    b.rides("fairing crank ring ~", turned(c, x, &[[0.0, 0.066], [0.0, 0.096], [0.012, 0.097], [0.026, 0.090], [0.033, 0.080], [0.033, 0.070], [0.020, 0.064]], 90), Finish::Paint, 0.6, "fairing shell");
    b.rides("fairing crank rim ~", turned(c, x, &[[0.030, 0.0695], [0.0345, 0.0715], [0.0350, 0.0735], [0.0325, 0.0755]], 90).thick(0.001), Finish::Steel, 0.05, "fairing shell");
    b.rides("fairing crank lid ~", turned(c, x, &[[0.0, 0.0], [0.0, 0.066], [0.022, 0.065], [0.026, 0.060], [0.026, 0.044], [0.024, 0.042], [0.024, 0.0]], 90), Finish::Carbon, 0.4, "fairing shell");
    b.rides("fairing screws ~", screws(&[[0.500, 0.200], [0.500, 0.480], [0.560, 0.555], [0.740, 0.585], [0.930, 0.590], [1.090, 0.530], [1.160, 0.430], [1.165, 0.250], [1.150, 0.140], [0.900, 0.128], [0.660, 0.128]], 0.0052, on(0.0012)), Finish::Steel, 0.03, "fairing shell");
    b.bolt("fairing shell", "frame spine ~", at(0.900, 0.128, 0.690), 7.0);
    b.bolt("fairing shell", "frame down tube ~", at(0.600, 0.120, 0.630), 7.0);
    b.bolt("fairing shell", "engine crankcase", at(0.880, 0.135, 0.260), 7.0);
    b.bolt("fairing shell", "radiator", at(0.450, 0.110, 0.300), 5.0);
    // pipes run under the engine to a flat mouth low on each side
    let steel = tube_steel();
    b.sheet("exhaust front pipe", pipe(&[at(0.640, 0.0, 0.455), at(0.575, 0.0, 0.400), at(0.560, 0.0, 0.270), at(0.610, 0.0, 0.190), at(0.720, 0.0, 0.172), at(0.860, 0.0, 0.168)], 0.0230), Finish::Titanium, 1.2, 1.5, &steel);
    b.lump("exhaust box", casting(&[[0.850, 0.125], [0.850, 0.200], [1.000, 0.205], [1.040, 0.190], [1.040, 0.120]], -0.120, 0.120, 0.020, 0.0), Finish::Steel, 4.6, "exhaust box");
    b.bolt_once("exhaust front pipe", "exhaust box", at(0.855, 0.0, 0.168), 9.0);
    b.bolt_once("exhaust front pipe", "engine front head", at(0.650, 0.0, 0.465), 9.0);
    b.bolt_once("engine crankcase", "exhaust box", at(0.900, 0.0, 0.215), 12.0);
    let d = at(0.90, 0.34, -0.16).normalize();
    let m = at(1.080, 0.176, 0.158);
    let tip = hollow(&[m - d * 0.070, m, m + d * 0.034], 0.031).map(|p| { let q = p - m; m + Vec3::new(q.x, q.y * 0.74, q.z) });
    b.rides("exhaust mouth ~", tip, Finish::Chrome, 0.3, "exhaust box");
}

fn nose(b: &mut Bench) {
    let hide = plastic();
    let c = Cover::both(&[
        &[[0.292, 0.060, 0.690], [0.236, 0.056, 0.684], [0.196, 0.034, 0.682], [0.186, 0.0, 0.682]],
        &[[0.334, 0.112, 0.712], [0.240, 0.106, 0.706], [0.170, 0.066, 0.702], [0.151, 0.0, 0.700]],
        &[[0.346, 0.140, 0.754], [0.240, 0.132, 0.752], [0.163, 0.083, 0.748], [0.141, 0.0, 0.745]],
        &[[0.318, 0.148, 0.800], [0.242, 0.139, 0.802], [0.178, 0.089, 0.800], [0.157, 0.0, 0.798]],
        &[[0.336, 0.140, 0.842], [0.276, 0.127, 0.848], [0.222, 0.080, 0.850], [0.204, 0.0, 0.850]],
        &[[0.422, 0.121, 0.878], [0.370, 0.108, 0.886], [0.320, 0.066, 0.893], [0.304, 0.0, 0.896]],
        &[[0.548, 0.082, 0.908], [0.500, 0.074, 0.918], [0.456, 0.045, 0.924], [0.444, 0.0, 0.926]],
    ], [0.8, 0.8], at(0.330, 0.0, 0.780));
    let skin = |lift: f32| Mesh::grid(110, 150, |a, t| { let (a, t) = (6.0 * a, 6.0 * t); c.p(a, t) + c.out(a, t) * lift });
    let lamp = |p: Vec3, more: f32| if -p.z > 0.205 { 0.02 } else { (rounded(Vec2::new(p.x, p.y - 0.746), Vec2::new(0.066, 0.034), 0.033) - more).clamp(-0.02, 0.02) };
    b.sheet("cowl", outward(skin(0.0).drop(|p| lamp(p, 0.0)).thick(0.0025)), Finish::Paint, 2.5, 1.5, &hide);
    b.rides("cowl lamp ring", outward(skin(0.0004).drop(|p| lamp(p, -0.004)).keep(|p| lamp(p, 0.003)).thick(0.003)), Finish::Steel, 0.05, "cowl");
    b.rides("cowl lamp glass", outward(skin(-0.001).keep(|p| lamp(p, 0.001)).thick(0.0025)), Finish::LampGlass, 0.3, "cowl");
    let look = at(-1.0, 0.0, -0.05).normalize();
    let mut bowls = Mesh::default();
    for y in [-0.034f32, 0.034] {
        bowls.add(&turned(at(0.196, y, 0.746), -look, &[[-0.010, 0.0290], [0.004, 0.0265], [0.020, 0.0170], [0.026, 0.0]], 48).thick(0.0012)).add(&turned(at(0.216, y, 0.746), look, &[[0.0, 0.0], [0.0, 0.010], [0.012, 0.010], [0.020, 0.006], [0.021, 0.0]], 24));
    }
    b.rides("cowl lamp bowls", bowls, Finish::Chrome, 0.3, "cowl");
    b.rides("cowl lamp box", boxed(at(0.236, 0.0, 0.746), [0.070, 0.032, 0.012], 0.008), Finish::Black, 0.4, "cowl");
    // the last hand's breadth of the blade is smoked glass
    b.rides("cowl screen", c.part([4.55, 5.9], [0.75, 5.25], [40, 60], 0.0012, 0.0018), Finish::Smoked, 0.12, "cowl");
    b.rides("cowl line", c.part([4.46, 4.52], [0.0, 6.0], [3, 80], 0.0026, 0.0006), Finish::Second, 0.01, "cowl");
    // a dark neck between tank and nose
    b.rides("fairing neck", pod(&[[0.420, 0.0, 0.752, 0.040, 0.050, 0.060, 3.0], [0.440, 0.0, 0.754, 0.068, 0.066, 0.076, 3.4], [0.500, 0.0, 0.762, 0.098, 0.076, 0.088, 3.6], [0.570, 0.0, 0.766, 0.126, 0.076, 0.094, 3.6], [0.620, 0.0, 0.766, 0.128, 0.074, 0.090, 3.4], [0.640, 0.0, 0.766, 0.080, 0.050, 0.060, 3.0]], 50, 72), Finish::Black, 0.8, "fairing shell");
    let mut stay = Tubes::new(Finish::Black, tube_steel());
    stay.put(b, "cowl stay ~", &[at(0.380, 0.024, 0.770), at(0.320, 0.070, 0.785), at(0.268, 0.122, 0.785)], 0.0065, 1.4);
    b.bolt("cowl stay ~", "head tube", at(0.390, 0.026, 0.768), 8.0);
    b.bolt("cowl stay ~", "cowl", at(0.262, 0.134, 0.786), 4.0);
    let look = at(0.70, 0.0, 0.70).normalize();
    b.rides("dash", boxed(Vec3::ZERO, [0.055, 0.009, 0.036], 0.007).turned(Quat::from_rotation_arc(Vec3::Y, look)).moved(at(0.346, 0.0, 0.838)), Finish::Black, 0.4, "cowl stay left");
    b.rides("dash face", boxed(Vec3::Y * 0.0092, [0.050, 0.0006, 0.031], 0.0005).turned(Quat::from_rotation_arc(Vec3::Y, look)).moved(at(0.346, 0.0, 0.838)), Finish::Dial, 0.05, "cowl stay left");
    blinker(b, "cowl blinker", at(0.300, 0.158, 0.790), at(-1.0, 0.0, 0.0), 0.013, Finish::Black, "cowl");
}

fn saddle(b: &mut Bench) {
    let hide = plastic();
    // a thin tongue of a tail, with a hump that stops the rider
    let tail = pod(&[[1.300, 0.0, 0.690, 0.060, 0.010, 0.014, 2.4], [1.312, 0.0, 0.692, 0.094, 0.052, 0.020, 3.0], [1.345, 0.0, 0.696, 0.103, 0.080, 0.022, 3.0], [1.400, 0.0, 0.698, 0.098, 0.070, 0.022, 2.8], [1.500, 0.0, 0.698, 0.078, 0.042, 0.018, 2.6], [1.600, 0.0, 0.698, 0.050, 0.018, 0.012, 2.4], [1.655, 0.0, 0.698, 0.022, 0.006, 0.006, 2.2]], 90, 80);
    b.sheet("tail", tail.clone(), Finish::Paint, 2.5, 1.2, &hide);
    let edge = |p: Vec3| { let u = -p.z; (0.7015 + 0.004 * ease(1.62, 1.33, u) - p.y).abs() - 0.0026 };
    b.rides("tail line", outward(tail.offset(0.0006).refine(0.006).keep(|p| edge(p).max(1.325 + p.z).clamp(-0.02, 0.02)).thick(0.0006)), Finish::Second, 0.01, "tail");
    let seat = pod(&[[1.052, 0.0, 0.742, 0.040, 0.014, 0.030, 2.4], [1.072, 0.0, 0.722, 0.090, 0.024, 0.040, 3.0], [1.120, 0.0, 0.704, 0.112, 0.022, 0.034, 3.4], [1.200, 0.0, 0.700, 0.122, 0.022, 0.030, 3.6], [1.280, 0.0, 0.704, 0.114, 0.024, 0.030, 3.4], [1.306, 0.0, 0.710, 0.096, 0.024, 0.030, 3.0], [1.318, 0.0, 0.714, 0.050, 0.014, 0.020, 2.4]], 70, 72);
    b.sheet("seat", seat, Finish::Leather, 4.0, 1.6, &hide);
    b.weld("seat", "tail", 0.05, 0.08, 0.9);
    b.bolt("seat", "seat frame ~", at(1.150, 0.095, 0.672), 5.0);
    b.bolt("tail", "seat frame ~", at(1.400, 0.075, 0.688), 5.0);
    b.rides("tail lamp", boxed(at(1.648, 0.0, 0.699), [0.030, 0.0045, 0.010], 0.003), Finish::RedLens, 0.05, "tail");
    b.rides("number plate holder", Mesh::sweep(&path(&[at(1.590, 0.0, 0.692), at(1.640, 0.0, 0.660), at(1.672, 0.0, 0.600)], 0.008), &ellipse(0.030, 0.003, 14), true, false, |_| Vec3::Y, |_| 1.0).with(&boxed(Vec3::ZERO, [0.078, 0.052, 0.0015], 0.001).turned(Quat::from_rotation_x(0.42)).moved(at(1.684, 0.0, 0.568))), Finish::Black, 0.3, "tail");
    blinker(b, "rear blinker", at(1.676, 0.070, 0.640), at(1.0, 0.0, 0.0), 0.012, Finish::Black, "tail");
    b.rides("rear blinker stalk", rod(at(1.660, -0.070, 0.640), at(1.660, 0.070, 0.640), 0.004), Finish::Black, 0.02, "tail");
    b.rides("tail lamp shade", boxed(at(1.480, 0.0, 0.676), [0.050, 0.004, 0.090], 0.003), Finish::Black, 0.05, "tail");
    // pegs reach out through the shell, with a pedal ahead of each
    let base = at(1.090, 0.166, 0.300);
    b.rides("foot peg ~", peg(base, 0.090, 0.0100).with(&turned(base - Vec3::X * 0.012, Vec3::X, &[[0.0, 0.0], [0.0, 0.022], [0.014, 0.020], [0.016, 0.0]], 32)), Finish::Alloy, 0.4, "fairing shell");
    let pedal = Mesh::sweep(&path(&[at(1.050, 0.176, 0.268), at(0.985, 0.194, 0.262), at(0.930, 0.200, 0.286)], 0.006), &ellipse(0.0045, 0.0085, 14), true, false, |_| Vec3::Y, |_| 1.0).with(&peg(at(0.930, 0.200, 0.286), 0.036, 0.0068));
    b.rides("foot pedal ~", pedal, Finish::Alloy, 0.2, "fairing shell");
    b.rides("side stand", rod(at(1.000, 0.070, 0.110), at(1.165, 0.150, 0.094), 0.0090).with(&boxed(at(1.168, 0.154, 0.094), [0.018, 0.004, 0.020], 0.002)), Finish::Black, 0.6, "engine crankcase");
}
