// SPDX-License-Identifier: MPL-2.0
//! Marquisette: a hub-steered sports bike of 1990. No fork: two alloy boxes reach forward to the
//! front axle, red rods keep the hub upright and turn it, and two milled arches hold the engine
//! and both arms. A red and white shell hides the rest.

use super::dupioni::{CRANK, motor};
use super::kit::{Cover, Fit, Guard, Head, Hull, Tread, Tubes, Tyre, chain, casting, column, hex, hexes, hollow, light_alloy, outward, pipe, pitch_r, plastic, loft, shock, sprocket, tube_steel};
use super::moto::{blinker, brake_disc, calliper, cast, clip_ons, panel, peg, post, rolling, screws, seen, stripe};
use super::{Cycle, Stand, Ways};
use crate::kit::{Bench, Car, Drives, Finish, Piece, Trim, at, boxed, rod, turned};
use crate::rig::Fix;
use crate::shape::{Mesh, polygon, rounded};
use bevy_math::{Vec2, Vec3};

/// The line through the hub that it turns about; the bars stand on the same one.
const HEAD: Head = Head::new(20.0, 0.109, 0.0);
const BASE: f32 = 1.410;
const FRONT: Tyre = Tyre { r: 0.300, wide: 0.120, bead: 0.2185, sag: 0.004, tread: Tread::Sport };
const REAR: Tyre = Tyre { r: 0.315, wide: 0.180, bead: 0.2185, sag: 0.005, tread: Tread::Sport };
const PITCH: f32 = 0.015_875;
const PIVOT: [f32; 2] = [1.100, 0.360];
const FORE: [f32; 2] = [0.500, 0.370];

pub const CYCLE: Cycle = Cycle {
    car: Car {
        name: "marquisette",
        trim: Trim { paint: [0.56, 0.018, 0.012], second: [0.80, 0.80, 0.78], metal: 0.0, seats: [0.025; 3], carpet: [0.02; 3] },
        weighs: 206.0,
        drives: Drives { low: true, top_speed: 69.4, to_sixty: 3.3, grip: 1.05, front_drive: 0.0, redline_rpm: 9_500.0, drag_area: 0.31, spring: 24_000.0 },
        make,
    },
    fit: Fit {
        seat: Vec3::new(0.0, 0.760, -1.060),
        grip: Vec3::new(0.255, 0.855, -0.300),
        peg: Vec3::new(0.200, 0.385, -1.120),
        head: Vec3::new(0.0, 0.83, -0.193_1),
        up: Vec3::new(0.0, 0.939_693, -0.342_020),
        cranks: None,
        springs: [0.110, 0.120],
    },
    ways: Ways { stand: Stand::Side, dirt: false, turns: None, fixed: false },
};

/// The upper shell from the nose to under the seat.
const UPPER: &[[f32; 7]] = &[
    [-0.085, 0.0, 0.772, 0.040, 0.018, 0.018, 2.4], [-0.070, 0.0, 0.780, 0.092, 0.060, 0.046, 3.0], [-0.030, 0.0, 0.785, 0.135, 0.105, 0.085, 3.4], [0.030, 0.0, 0.780, 0.170, 0.132, 0.134, 3.8], [0.120, 0.0, 0.775, 0.198, 0.140, 0.137, 4.2], [0.260, 0.0, 0.765, 0.214, 0.110, 0.126, 4.6], [0.400, 0.0, 0.740, 0.212, 0.070, 0.098, 4.8], [0.525, 0.0, 0.735, 0.202, 0.070, 0.093, 4.8], [0.625, 0.0, 0.705, 0.192, 0.100, 0.135, 4.8], [0.750, 0.0, 0.640, 0.182, 0.160, 0.175, 4.8], [0.860, 0.0, 0.585, 0.172, 0.175, 0.195, 4.6], [0.940, 0.0, 0.565, 0.162, 0.150, 0.158, 4.4], [1.000, 0.0, 0.565, 0.154, 0.125, 0.140, 4.2], [1.100, 0.0, 0.595, 0.144, 0.110, 0.130, 4.0], [1.250, 0.0, 0.645, 0.134, 0.095, 0.105, 4.0], [1.360, 0.0, 0.680, 0.124, 0.070, 0.080, 3.6], [1.400, 0.0, 0.700, 0.060, 0.030, 0.030, 3.0],
];
/// The lower one: open in front for the wheel, closed under the engine.
const LOWER: Hull = Hull(&[
    [0.112, 0.480, 0.880, 0.050, 4.0, 0.30], [0.122, 0.440, 0.905, 0.098, 4.4, 0.25], [0.160, 0.350, 0.930, 0.138, 5.0, 0.20], [0.230, 0.322, 0.945, 0.168, 6.0, 0.12], [0.310, 0.310, 0.942, 0.184, 7.0, 0.10], [0.400, 0.232, 0.915, 0.193, 7.0, 0.10], [0.480, 0.160, 0.880, 0.200, 7.0, 0.10], [0.560, 0.090, 0.780, 0.206, 7.0, 0.10], [0.660, 0.010, 0.680, 0.208, 7.0, 0.12],
]);

fn make() -> (Vec<Piece>, Vec<Fix>) {
    let mut b = Bench::default();
    let x = Vec3::X;
    let (front, rear) = (at(0.0, 0.0, FRONT.hub()), at(BASE, 0.0, REAR.hub()));
    let pivot = at(PIVOT[0], 0.0, PIVOT[1]);
    let alloy = light_alloy();
    // two arches milled from the solid, bolted together through the engine
    let arch = [[0.455, 0.405], [0.480, 0.515], [0.620, 0.560], [0.800, 0.603], [0.950, 0.585], [1.070, 0.505], [1.140, 0.405], [1.135, 0.320], [1.070, 0.245], [1.005, 0.245], [1.000, 0.400], [0.950, 0.480], [0.880, 0.510], [0.680, 0.505], [0.585, 0.430], [0.545, 0.330], [0.470, 0.330]];
    b.sheet("frame plate ~", panel(&arch, |_, _| 0.138, 0.016), Finish::Brushed, 14.0, 5.6, &alloy);
    b.rides("frame plate bolts ~", hexes(&[at(0.620, 0.139, 0.530), at(0.800, 0.139, 0.565), at(0.960, 0.139, 0.555), at(1.035, 0.139, 0.280), at(1.035, 0.139, 0.460), at(0.520, 0.139, 0.480)], x, 0.0085), Finish::Steel, 0.2, "frame plate ~");
    let mut t = Tubes::new(Finish::Black, tube_steel());
    t.put(&mut b, "frame cross tube", &[at(1.045, -0.124, 0.520), at(1.045, 0.124, 0.520)], 0.0150, 2.4);
    t.put(&mut b, "frame top cross tube", &[at(0.760, -0.124, 0.640), at(0.760, 0.124, 0.640)], 0.0150, 2.4);
    t.put(&mut b, "head tube", &[HEAD.axis(0.775), HEAD.axis(0.850)], 0.0270, 3.0);
    t.put(&mut b, "frame head stay ~", &[at(0.212, 0.022, 0.795), at(0.360, 0.110, 0.760), at(0.600, 0.124, 0.690), at(0.760, 0.122, 0.640), at(0.820, 0.122, 0.590)], 0.0120, 2.0);
    t.put(&mut b, "frame head brace ~", &[at(0.360, 0.110, 0.760), at(0.440, 0.122, 0.620), at(0.500, 0.122, 0.500)], 0.0100, 2.0);
    t.put(&mut b, "seat frame ~", &[at(1.045, 0.118, 0.520), at(1.120, 0.104, 0.650), at(1.300, 0.086, 0.715), at(1.560, 0.070, 0.775)], 0.0110, 2.0);
    t.put(&mut b, "seat frame cross tube", &[at(1.180, -0.098, 0.676), at(1.180, 0.098, 0.676)], 0.0110, 2.0);
    t.braze(&mut b, 30.0);
    for (p, kn) in [(at(1.045, 0.124, 0.520), 55.0), (at(0.820, 0.126, 0.590), 45.0), (at(0.500, 0.124, 0.500), 35.0)] {
        let tube = if p.z < -1.0 { "frame cross tube" } else if p.z < -0.7 { "frame head stay ~" } else { "frame head brace ~" };
        b.bolt("frame plate ~", tube, p, kn);
    }
    b.stage = 1;
    let n = b.count();
    motor(&mut b);
    let shift = at(0.780, 0.0, 0.372) - at(CRANK[0], 0.0, CRANK[1]);
    b.shift(n, |p| p + shift);
    b.bolt("frame plate ~", "engine crankcase", at(1.040, 0.100, 0.420), 45.0);
    b.bolt("frame plate ~", "engine rear cylinder", at(0.760, 0.100, 0.555), 40.0);
    b.bolt("frame plate ~", "engine front cylinder", at(0.600, 0.100, 0.420), 40.0);
    let core = Mesh::grid(20, 20, |a, v| at(0.400 + 0.05 * v, (a * 2.0 - 1.0) * 0.150, 0.520 + 0.130 * v)).thick(0.030);
    b.lump("radiator", outward(core), Finish::Black, 3.6, "radiator");
    b.bolt("frame head brace ~", "radiator", at(0.440, 0.120, 0.620), 8.0);
    b.lump("battery", boxed(at(1.240, 0.0, 0.700), [0.060, 0.050, 0.065], 0.006), Finish::Black, 4.0, "battery");
    b.bolt("seat frame ~", "battery", at(1.240, 0.080, 0.700), 6.0);
    b.stage = 2;
    arms(&mut b, front, rear, pivot);
    b.stage = 3;
    bars(&mut b);
    b.stage = 4;
    wheels(&mut b, front, rear);
    pipes(&mut b);
    b.stage = 5;
    shell(&mut b, front);
    top(&mut b);
    b.done()
}

fn arms(b: &mut Bench, front: Vec3, rear: Vec3, pivot: Vec3) {
    let x = Vec3::X;
    let mut a = Tubes::new(Finish::Brushed, light_alloy());
    // the front pair stands well clear of the turning wheel
    let fore = at(FORE[0], 0.0, FORE[1]);
    a.shaped(b, "front swing arm ~", &[fore + x * 0.166, at(0.400, 0.170, 0.360), at(0.220, 0.168, 0.332), front + at(0.050, 0.152, 0.006), front + at(-0.012, 0.150, 0.0)], [0.0150, 0.0430], 4.0);
    a.shaped(b, "swing arm ~", &[pivot + x * 0.150, at(1.200, 0.150, 0.352), at(1.330, 0.146, 0.330), rear + at(0.025, 0.144, 0.002)], [0.0150, 0.0470], 4.0);
    a.put(b, "swing arm cross tube", &[at(1.170, -0.140, 0.362), at(1.170, 0.140, 0.362)], 0.030, 4.5);
    a.braze(b, 42.0);
    let pin = |c: Vec3, k: f32| turned(c, x, &[[0.0, 0.0], [0.0, 0.024], [k, 0.024], [k + 0.003, 0.020], [k + 0.003, 0.011], [k + 0.008, 0.011], [k + 0.009, 0.0]], 36);
    b.lump("front swing arm pin ~", pin(fore + x * 0.128, 0.056), Finish::Steel, 0.5, "front swing arm pin ~");
    b.bolt("frame plate ~", "front swing arm pin ~", fore + x * 0.134, 55.0);
    b.bolt("front swing arm ~", "front swing arm pin ~", fore + x * 0.160, 55.0);
    b.lump("swing arm pin ~", pin(pivot + x * 0.112, 0.056), Finish::Steel, 0.5, "swing arm pin ~");
    b.bolt("frame plate ~", "swing arm pin ~", pivot + x * 0.134, 55.0);
    b.bolt("swing arm ~", "swing arm pin ~", pivot + x * 0.146, 55.0);
    b.rides("front swing arm eye ~", turned(front + x * 0.146, x, &[[0.0, 0.0], [0.0, 0.037], [0.024, 0.037], [0.028, 0.032], [0.028, 0.020], [0.024, 0.018], [0.024, 0.0]], 48).with(&hex(front + x * 0.170, x, 0.013)), Finish::Alloy, 0.4, "front swing arm ~");
    b.rides("swing arm eye ~", casting(&[[1.350, 0.376], [1.440, 0.372], [1.462, 0.312], [1.440, 0.262], [1.350, 0.272]], 0.140, 0.164, 0.006, 0.0).with(&hex(rear + x * 0.163, x, 0.018)).with(&hexes(&[at(1.375, 0.164, 0.345), at(1.375, 0.164, 0.285)], x, 0.0055)), Finish::Alloy, 0.6, "swing arm ~");
    // red rods hold the upright and turn it
    for (name, u, h) in [("upper", 0.028f32, 0.466f32), ("lower", 0.036, 0.392)] {
        let (p, q) = (at(u, 0.112, h), at(0.500, 0.152, h + 0.030));
        b.rides(&format!("front rod {name} ~"), rod(p, q, 0.0085), Finish::Red, 0.3, "front swing arm ~");
        b.rides(&format!("front rod {name} ends ~"), rod(p - x * 0.012, p + x * 0.012, 0.0125).with(&rod(q - x * 0.012, q + x * 0.012, 0.0125)).with(&rod(p, p.lerp(q, 0.06), 0.0062)).with(&hexes(&[p + x * 0.012, q + x * 0.012], x, 0.0065)), Finish::Steel, 0.1, "front swing arm ~");
    }
    // a damper lying forward, another behind the engine
    let (low, up) = (at(0.360, 0.128, 0.392), at(0.520, 0.100, 0.640));
    shock(b, "strut front", low, up, 0.030, 0.0060, 6.0, Finish::Red, 2.4);
    b.bolt_once("front swing arm left", "strut front damper", at(0.360, 0.150, 0.380), 30.0);
    b.bolt_once("frame head stay left", "strut front damper", at(0.520, 0.112, 0.670), 30.0);
    let (low, up) = (at(1.172, -0.050, 0.400), at(1.090, -0.050, 0.640));
    shock(b, "strut rear", low, up, 0.032, 0.0065, 6.0, Finish::Red, 2.6);
    b.bolt_once("swing arm cross tube", "strut rear damper", at(1.172, -0.050, 0.392), 34.0);
    b.bolt_once("frame cross tube", "strut rear damper", at(1.060, -0.050, 0.560), 34.0);
}

fn bars(b: &mut Bench) {
    post(b, HEAD, 0.100, 0.740, 0.835);
    clip_ons(b, HEAD, 0.100, 0.0215, 0.856, at(0.318, 0.312, 0.848), Finish::Black, [true, true]);
    let look = at(0.80, 0.0, 0.60).normalize();
    let turn = bevy_math::Quat::from_rotation_arc(Vec3::Y, look);
    let c = at(0.110, 0.0, 0.925);
    b.rides("dash", boxed(Vec3::ZERO, [0.120, 0.018, 0.050], 0.014).turned(turn).moved(c), Finish::Black, 0.8, "frame head stay left");
    let (mut faces, mut rings, mut needles) = (Mesh::default(), Mesh::default(), Mesh::default());
    for (y, r, a) in [(-0.066f32, 0.036f32, 0.6f32), (0.010, 0.042, -0.9), (0.084, 0.026, 0.2)] {
        let f = c + turn * Vec3::new(y, 0.0185, 0.0);
        faces.add(&turned(f, look, &[[0.0, 0.0], [0.0, r], [0.0012, r], [0.0014, 0.0]], 48));
        rings.add(&turned(f, look, &[[0.0, r], [0.004, r + 0.003], [0.007, r + 0.001], [0.004, r - 0.002]], 48));
        let d = turn * Vec3::new(a.sin(), 0.0, -a.cos());
        needles.add(&rod(f + look * 0.003 - d * 0.2 * r, f + look * 0.003 + d * 0.8 * r, 0.0011));
    }
    b.rides("dash faces", faces, Finish::Dial, 0.1, "frame head stay left");
    b.rides("dash rings", rings, Finish::Steel, 0.05, "frame head stay left");
    b.rides("dash needles", needles, Finish::White, 0.01, "frame head stay left");
}

fn wheels(b: &mut Bench, front: Vec3, rear: Vec3) {
    let x = Vec3::X;
    rolling(b, "front", front, FRONT, 0.0455, &cast(3, [0.060, 0.060], FRONT.bead - 0.016, [0.024, 0.030], 0.0130, 0.05), Finish::Second, [4.4, 3.9], 0.098);
    rolling(b, "rear", rear, REAR, 0.0700, &cast(3, [0.055, 0.075], REAR.bead - 0.018, [0.026, 0.034], 0.0180, 0.10), Finish::Second, [6.0, 5.0], 0.138);
    // the upright on each side: a lever up to the rods and a carrier down to the calliper
    let lever = casting(&[[-0.040, 0.300], [-0.012, 0.345], [0.008, 0.470], [0.022, 0.482], [0.040, 0.474], [0.052, 0.388], [0.044, 0.320], [0.050, 0.270], [0.085, 0.170], [0.060, 0.150], [0.020, 0.170], [-0.022, 0.262]], 0.082, 0.100, 0.006, 0.0);
    b.rides("front axle upright ~", lever, Finish::Alloy, 0.9, "front swing arm ~");
    b.bolt("front swing arm ~", "front wheel casting", front + at(0.020, 0.110, 0.0), 80.0);
    for s in [1.0f32, -1.0] {
        let side = if s > 0.0 { "left" } else { "right" };
        brake_disc(b, "front", side, front, s * 0.070, [0.160, 0.122], Finish::Gold, 12);
        let c = at(0.068, s * 0.070, -0.124);
        calliper(b, &format!("front brake {side}"), front + c, c.with_x(0.0), 0.050, 2, Finish::Black, &format!("front swing arm {side}"));
    }
    b.bolt("swing arm ~", "rear wheel casting", rear + at(-0.040, 0.118, 0.010), 80.0);
    brake_disc(b, "rear", "right", rear, -0.098, [0.115, 0.078], Finish::Steel, 8);
    calliper(b, "rear brake", rear + at(0.030, -0.098, -0.085), at(0.030, 0.0, -0.085), 0.036, 1, Finish::Black, "swing arm right");
    let line = 0.106;
    b.lump("rear sprocket", sprocket(38, PITCH, 0.050, 0.006, 6).moved(rear + x * line), Finish::Steel, 0.9, "rear wheel");
    let gear = at(0.950, line, 0.400);
    b.inner("engine sprocket", sprocket(15, PITCH, 0.0, 0.006, 0).moved(gear), Finish::Steel, 0.4, "engine");
    b.inner("chain", chain(&[[BASE, rear.y, pitch_r(38, PITCH)], [-gear.z, gear.y, pitch_r(15, PITCH)]], line, PITCH, 0.0078), Finish::Iron, 1.6, "rear wheel");
}

fn pipes(b: &mut Bench) {
    let steel = tube_steel();
    b.sheet("exhaust front pipe", pipe(&[at(0.500, 0.0, 0.360), at(0.490, 0.0, 0.270), at(0.545, 0.0, 0.192), at(0.700, 0.0, 0.172), at(0.900, 0.0, 0.172), at(1.010, 0.0, 0.190)], 0.0220), Finish::Titanium, 1.2, 1.5, &steel);
    b.lump("exhaust collector", casting(&[[0.985, 0.160], [0.985, 0.230], [1.050, 0.236], [1.075, 0.200], [1.060, 0.160]], -0.120, 0.120, 0.022, 0.0), Finish::Titanium, 2.2, "exhaust collector");
    b.bolt_once("exhaust front pipe", "engine front head", at(0.500, 0.0, 0.365), 9.0);
    b.bolt_once("exhaust front pipe", "exhaust collector", at(1.000, 0.0, 0.190), 9.0);
    b.bolt_once("engine crankcase", "exhaust collector", at(1.010, 0.0, 0.250), 12.0);
    let up = [at(1.040, 0.105, 0.198), at(1.110, 0.150, 0.235), at(1.180, 0.182, 0.330), at(1.225, 0.186, 0.425), at(1.290, 0.180, 0.462)];
    b.sheet("exhaust riser ~", pipe(&up, 0.0230), Finish::Titanium, 1.2, 1.1, &steel);
    let (a, z) = (at(1.262, 0.180, 0.448), at(1.715, 0.172, 0.655));
    let d = (z - a).normalize();
    let l = a.distance(z);
    let o = |k: f32| [0.050 * k, 0.050 * k, 2.0];
    b.lump("silencer ~", column(a, d, Vec3::X, &[[0.0, 0.0], [0.003, 0.50], [0.022, 0.92], [0.026, 1.0], [l - 0.024, 1.0], [l - 0.020, 0.92], [l - 0.003, 0.60], [l, 0.52]], [0.024, 0.024, 2.0], o(1.0)), Finish::Brushed, 2.8, "silencer ~");
    let band = |s: f32, w: f32| column(a + d * s, d, Vec3::X, &[[-0.001, 0.0], [0.0, 1.0], [w, 1.0], [w + 0.001, 0.0]], o(1.0), o(1.030));
    b.inner("silencer bands ~", band(0.024, 0.014).with(&band(0.5 * l, 0.018)).with(&band(l - 0.040, 0.014)), Finish::Alloy, 0.2, "silencer ~");
    b.inner("silencer tip ~", hollow(&[z - d * 0.012, z + d * 0.02, z + d * 0.055], 0.0260), Finish::Chrome, 0.2, "silencer ~");
    b.bolt("exhaust riser ~", "silencer ~", a, 9.0);
    b.bolt("exhaust riser ~", "exhaust collector", up[0], 9.0);
    b.bolt("seat frame ~", "silencer ~", at(1.480, 0.110, 0.660), 9.0);
}

fn shell(b: &mut Bench, front: Vec3) {
    let hide = plastic();
    let skin = loft(UPPER, 230, 200);
    let poly = |k: &'static [[f32; 2]]| move |p: Vec3| polygon(seen(p), &k.iter().map(|q| Vec2::from(*q)).collect::<Vec<_>>(), 0.0);
    // open at the bars, over the wheel and under the tank
    let cut = |p: Vec3| {
        let (u, h, y) = (-p.z, p.y, p.x.abs());
        let bars = (0.075 - u).max(u - 0.640).max(0.838 - 0.10 * (u - 0.1).max(0.0) - h).max(y - 0.200);
        let wheel = (y - 0.125).max(u - 0.460).max(-0.030 - u).max(h - 0.70);
        let below = (y - 0.140).max(0.30 - u).max(u - 0.960).max(h - 0.62);
        bars.min(wheel).min(below).clamp(-0.02, 0.02)
    };
    let lamp = |p: Vec3, more: f32| if -p.z > 0.02 { 0.02 } else { (rounded(Vec2::new(p.x, p.y - 0.795), Vec2::new(0.098, 0.040), 0.016) - more).clamp(-0.02, 0.02) };
    b.sheet("fairing upper", outward(skin.clone().drop(cut).drop(|p| lamp(p, 0.0)).thick(0.0025)), Finish::Paint, 2.5, 5.0, &hide);
    b.rides("fairing lamp glass", outward(skin.clone().offset(-0.001).keep(|p| lamp(p, 0.001)).thick(0.0025)), Finish::LampGlass, 0.4, "fairing upper");
    b.rides("fairing lamp ring", outward(skin.clone().offset(-0.0015).keep(|p| lamp(p, 0.004).max(-lamp(p, -0.005))).thick(0.002)), Finish::Black, 0.05, "fairing upper");
    let bowl = Mesh::grid(30, 40, |a, t| { let (y, h) = ((t * 2.0 - 1.0) * 0.092, (a * 2.0 - 1.0) * 0.038); at(0.034 - 0.9 * y * y * 6.0 - 14.0 * h * h, y, 0.795 + h) });
    b.rides("fairing lamp bowl", outward(bowl.thick(0.0015)), Finish::Chrome, 0.3, "fairing upper");
    b.rides("fairing lamp bulb", turned(at(0.030, 0.0, 0.795), at(-1.0, 0.0, 0.0), &[[0.0, 0.0], [0.0, 0.011], [0.018, 0.011], [0.030, 0.006], [0.031, 0.0]], 24), Finish::LampGlass, 0.05, "fairing upper");
    let side = |p: Vec3| rounded(seen(p) - Vec2::new(-0.008, 0.806), Vec2::new(0.034, 0.030), 0.014).max(0.09 - p.x.abs()).clamp(-0.02, 0.02);
    b.rides("fairing blinkers", outward(skin.clone().offset(0.0010).keep(side).thick(0.002)), Finish::Amber, 0.1, "fairing upper");
    // white flashes
    let on = |k: &'static [[f32; 2]], lift: f32| { let f = poly(k); outward(skin.clone().refine(0.010).offset(lift).keep(|p| f(p).max(0.05 - p.x.abs()).clamp(-0.02, 0.02)).thick(0.0008)) };
    b.rides("fairing flash", on(&[[0.300, 0.812], [0.330, 0.812], [0.520, 0.706], [0.510, 0.694]], 0.0008), Finish::Second, 0.03, "fairing upper");
    let flank = |u: f32, h: f32| LOWER.flank(u, h);
    // the front third is only the two sides
    let gap = |p: Vec3| { let u = -p.z; (p.x.abs() - 0.128).max(u - 0.440).max(p.y - 0.645).clamp(-0.02, 0.02) };
    b.sheet("fairing lower", outward(LOWER.mesh(130, 300).drop(gap).thick(0.0025)), Finish::Paint, 2.5, 4.6, &hide);
    b.rides("fairing panel ~", panel(&[[0.060, 0.636], [0.526, 0.640], [0.842, 0.388], [0.554, 0.236], [0.330, 0.460], [0.308, 0.476], [0.190, 0.470]], |u, h| flank(u, h) + 0.0008, 0.0012), Finish::Second, 0.3, "fairing lower");
    b.rides("fairing flag ~", panel(&[[0.590, 0.222], [0.785, 0.222], [0.850, 0.352]], |u, h| flank(u, h) + 0.0008, 0.0012), Finish::Second, 0.05, "fairing lower");
    b.rides("fairing flag bars ~", [[0.650f32, 0.700f32], [0.690, 0.740], [0.730, 0.780]].iter().fold(Mesh::default(), |m, k| m.with(&stripe(&[[k[0], 0.226], [k[1] + 0.01, 0.226 + 0.72 * (k[1] - 0.600)]], 0.0085, |u, h| flank(u, h) + 0.0022))), Finish::Iron, 0.02, "fairing lower");
    b.rides("fairing duct ~", panel(&[[0.185, 0.600], [0.290, 0.606], [0.318, 0.500], [0.268, 0.470]], |u, h| flank(u, h) + 0.0022, 0.001), Finish::Black, 0.05, "fairing lower");
    b.rides("fairing duct lip ~", stripe(&[[0.290, 0.606], [0.318, 0.500], [0.268, 0.470]], 0.0035, |u, h| flank(u, h) + 0.005).with(&stripe(&[[0.210, 0.565], [0.300, 0.568]], 0.003, |u, h| flank(u, h) + 0.004)).with(&stripe(&[[0.238, 0.525], [0.311, 0.528]], 0.003, |u, h| flank(u, h) + 0.004)), Finish::Second, 0.03, "fairing lower");
    b.rides("fairing screws ~", screws(&[[0.270, 0.440], [0.550, 0.180], [0.850, 0.180], [0.900, 0.300], [0.385, 0.290]], 0.0065, |u, h| flank(u, h) + 0.0012), Finish::Steel, 0.03, "fairing lower");
    b.weld("fairing upper", "fairing lower", 0.022, 0.05, 1.2);
    b.bolt("fairing upper", "frame head stay ~", at(0.600, 0.160, 0.720), 6.0);
    b.bolt("fairing upper", "seat frame ~", at(1.180, 0.120, 0.660), 6.0);
    b.bolt("fairing upper", "frame head stay ~", at(0.330, 0.150, 0.775), 6.0);
    b.bolt("fairing lower", "engine crankcase", at(0.800, 0.130, 0.250), 6.0);
    // a deep guard that turns with the wheel
    let g = Guard { hub: front, from: 48.0, to: 142.0, rows: &[[48.0, 0.330, 0.030, 0.300], [56.0, 0.326, 0.062, 0.262], [75.0, 0.322, 0.074, 0.215], [100.0, 0.322, 0.076, 0.190], [125.0, 0.324, 0.076, 0.200], [142.0, 0.328, 0.070, 0.235]], crown: 0.026 };
    b.sheet("front mudguard", g.mesh().thick(0.0025), Finish::Second, 2.5, 1.0, &hide);
    b.bolt("front mudguard", "front swing arm ~", front + at(0.040, 0.100, 0.200), 4.0);
}

fn top(b: &mut Bench) {
    let hide = plastic();
    // the tank with a flat back for the chin, white over red
    let tank = loft(&[[0.350, 0.0, 0.805, 0.070, 0.050, 0.060, 3.0], [0.372, 0.0, 0.812, 0.118, 0.090, 0.090, 3.6], [0.440, 0.0, 0.815, 0.150, 0.112, 0.110, 3.6], [0.540, 0.0, 0.815, 0.170, 0.131, 0.120, 3.4], [0.640, 0.0, 0.810, 0.174, 0.146, 0.130, 3.2], [0.740, 0.0, 0.795, 0.168, 0.160, 0.130, 3.0], [0.830, 0.0, 0.770, 0.152, 0.166, 0.120, 2.9], [0.900, 0.0, 0.740, 0.132, 0.148, 0.100, 2.8], [0.955, 0.0, 0.715, 0.118, 0.105, 0.070, 2.8], [0.985, 0.0, 0.700, 0.080, 0.050, 0.050, 2.6]], 110, 160);
    b.sheet("tank", tank.clone(), Finish::Second, 2.5, 4.4, &hide);
    let red = |p: Vec3| polygon(seen(p), &[Vec2::new(0.505, 0.700), Vec2::new(0.505, 0.905), Vec2::new(0.610, 0.918), Vec2::new(0.700, 0.880), Vec2::new(0.880, 0.735), Vec2::new(0.880, 0.660)], 0.0).max(0.03 - p.x.abs()).clamp(-0.02, 0.02);
    b.rides("tank side", outward(tank.clone().refine(0.008).offset(0.0008).keep(red).thick(0.0008)), Finish::Paint, 0.2, "tank");
    let cap = at(0.600, 0.0, 0.954);
    b.rides("tank cap", turned(cap, Vec3::Y, &[[-0.004, 0.0], [-0.004, 0.040], [0.004, 0.040], [0.007, 0.036], [0.007, 0.0]], 48).with(&hexes(&(0..6).map(|i| { let (s, c) = (i as f32 * 1.0472).sin_cos(); cap + Vec3::new(0.031 * c, 0.007, 0.031 * s) }).collect::<Vec<_>>(), Vec3::Y, 0.0034)), Finish::Alloy, 0.3, "tank");
    b.bolt("tank", "frame head stay ~", at(0.600, 0.140, 0.710), 9.0);
    b.bolt("tank", "frame top cross tube", at(0.760, 0.080, 0.655), 9.0);
    let seat = loft(&[[0.872, 0.0, 0.772, 0.060, 0.030, 0.050, 2.6], [0.890, 0.0, 0.775, 0.120, 0.056, 0.080, 3.0], [0.930, 0.0, 0.757, 0.140, 0.068, 0.080, 3.4], [0.980, 0.0, 0.726, 0.148, 0.050, 0.060, 3.8], [1.060, 0.0, 0.712, 0.150, 0.046, 0.040, 4.0], [1.160, 0.0, 0.722, 0.140, 0.050, 0.034, 4.0], [1.240, 0.0, 0.732, 0.124, 0.050, 0.030, 3.6], [1.268, 0.0, 0.738, 0.080, 0.034, 0.024, 3.0]], 90, 90);
    b.sheet("seat", seat, Finish::Leather, 4.0, 2.0, &hide);
    let tail = loft(&[[1.248, 0.0, 0.745, 0.050, 0.016, 0.030, 2.6], [1.256, 0.0, 0.748, 0.104, 0.046, 0.090, 3.2], [1.290, 0.0, 0.760, 0.124, 0.120, 0.130, 3.6], [1.330, 0.0, 0.772, 0.128, 0.145, 0.130, 3.6], [1.440, 0.0, 0.780, 0.125, 0.142, 0.110, 3.6], [1.580, 0.0, 0.790, 0.112, 0.114, 0.096, 3.4], [1.690, 0.0, 0.795, 0.096, 0.076, 0.076, 3.2], [1.745, 0.0, 0.785, 0.080, 0.036, 0.052, 3.0], [1.768, 0.0, 0.770, 0.050, 0.014, 0.030, 2.6]], 120, 130);
    b.sheet("tail", tail.clone(), Finish::Paint, 2.5, 1.9, &hide);
    let some = |k: &[[f32; 2]], lift: f32| { let k: Vec<Vec2> = k.iter().map(|q| Vec2::from(*q)).collect(); outward(tail.clone().refine(0.008).offset(lift).keep(|p| polygon(seen(p), &k, 0.0).clamp(-0.02, 0.02)).thick(0.0008)) };
    b.rides("tail white", some(&[[1.200, 0.752], [1.200, 1.0], [1.430, 1.0], [1.560, 0.868], [1.500, 0.808]], 0.0008), Finish::Second, 0.1, "tail");
    b.rides("tail pad", some(&[[1.200, 0.800], [1.200, 1.0], [1.345, 1.0], [1.352, 0.812]], 0.0040), Finish::Leather, 0.2, "tail");
    b.rides("tail flash", some(&[[1.575, 0.756], [1.590, 0.768], [1.730, 0.778], [1.700, 0.764]], 0.0008), Finish::Second, 0.02, "tail");
    b.rides("tail lamp", outward(tail.clone().refine(0.006).offset(0.0010).keep(|p| (1.742 + p.z).max((p.y - 0.785).abs() - 0.022).clamp(-0.02, 0.02)).thick(0.002)), Finish::RedLens, 0.1, "tail");
    b.weld("seat", "fairing upper", 0.05, 0.08, 1.0);
    b.weld("tail", "fairing upper", 0.05, 0.05, 1.0);
    b.bolt("seat", "seat frame ~", at(1.100, 0.110, 0.670), 5.0);
    b.bolt("tail", "seat frame ~", at(1.480, 0.095, 0.740), 5.0);
    b.rides("number plate holder", boxed(at(1.735, 0.0, 0.655), [0.050, 0.075, 0.004], 0.003).turned(bevy_math::Quat::IDENTITY).with(&boxed(at(1.752, 0.0, 0.560), [0.085, 0.060, 0.002], 0.002)), Finish::Black, 0.4, "tail");
    blinker(b, "rear blinker", at(1.735, 0.115, 0.690), at(1.0, 0.0, 0.0), 0.020, Finish::Black, "tail");
    b.rides("rear blinker stalk", rod(at(1.722, -0.110, 0.690), at(1.722, 0.110, 0.690), 0.005), Finish::Black, 0.03, "tail");
    // screen with a white border, and mirrors like two drops
    let c = Cover::both(&[
        &[[0.120, 0.172, 0.898], [0.050, 0.140, 0.904], [-0.002, 0.075, 0.906], [-0.020, 0.0, 0.906]],
        &[[0.170, 0.166, 0.965], [0.105, 0.134, 0.978], [0.055, 0.072, 0.984], [0.038, 0.0, 0.986]],
        &[[0.228, 0.146, 1.030], [0.170, 0.116, 1.050], [0.128, 0.062, 1.060], [0.112, 0.0, 1.062]],
        &[[0.290, 0.112, 1.086], [0.248, 0.088, 1.112], [0.214, 0.048, 1.128], [0.202, 0.0, 1.132]],
    ], [0.9, 0.9], at(0.30, 0.0, 0.90));
    b.sheet("cowl screen border", c.part([0.0, 0.42], [0.0, 6.0], [10, 80], 0.0, 0.0024).with(&c.part([0.42, 3.0], [0.0, 0.42], [40, 10], 0.0, 0.0024)).with(&c.part([0.42, 3.0], [5.58, 6.0], [40, 10], 0.0, 0.0024)).weld(1e-5), Finish::Second, 2.5, 0.6, &hide);
    b.rides("cowl screen", c.part([0.40, 3.0], [0.40, 5.60], [50, 70], -0.0010, 0.0022), Finish::Smoked, 0.5, "cowl screen border");
    b.weld("cowl screen border", "fairing upper", 0.03, 0.05, 0.8);
    b.rides("mirror shell ~", loft(&[[-0.072, 0.235, 0.950, 0.020, 0.016, 0.016, 2.2], [-0.060, 0.235, 0.952, 0.046, 0.032, 0.030, 2.4], [-0.020, 0.235, 0.956, 0.068, 0.050, 0.044, 2.5], [0.010, 0.235, 0.958, 0.072, 0.054, 0.046, 2.5]], 40, 60), Finish::Second, 0.4, "fairing upper");
    b.rides("mirror glass ~", loft(&[[0.009, 0.235, 0.958, 0.064, 0.046, 0.040, 2.5], [0.012, 0.235, 0.958, 0.064, 0.046, 0.040, 2.5]], 3, 60), Finish::Mirror, 0.05, "fairing upper");
    b.rides("mirror stalk ~", rod(at(0.012, 0.150, 0.885), at(-0.015, 0.205, 0.925), 0.0120), Finish::Black, 0.1, "fairing upper");
    let base = at(1.120, 0.168, 0.385);
    b.rides("foot peg ~", peg(base + Vec3::X * 0.004, 0.075, 0.0105).with(&casting(&[[1.040, 0.300], [1.050, 0.330], [1.100, 0.405], [1.140, 0.400], [1.135, 0.365], [1.075, 0.290]], 0.156, 0.170, 0.003, 0.0)), Finish::Alloy, 0.5, "frame plate ~");
    let pedal = pipe(&[at(1.090, 0.182, 0.350), at(1.020, 0.192, 0.335), at(0.960, 0.196, 0.352)], 0.0060).with(&peg(at(0.960, 0.196, 0.352), 0.034, 0.0068));
    b.rides("foot pedal ~", pedal, Finish::Alloy, 0.2, "frame plate ~");
    b.rides("side stand", rod(at(0.780, 0.150, 0.150), at(1.000, 0.176, 0.170), 0.0090), Finish::Black, 0.7, "engine crankcase");
}
