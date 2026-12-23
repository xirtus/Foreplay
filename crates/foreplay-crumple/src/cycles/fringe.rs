// SPDX-License-Identifier: MPL-2.0
//! Fringe: a chopper of 1969. A big forty-five degree twin in a frame with no rear springs, a fork
//! as long as the rider's legs, bars up high and a rail behind the seat to lean on.

use super::kit::{Fit, Guard, Head, Laced, Tread, Tubes, Tyre, cable, casting, chain, column, fins, headlamp, hex, hexes, hollow, laced, lace, light_alloy, plastic, pod, sprocket, pitch_r, tube_steel};
use super::moto::{Fork, Hands, bars, mirror, peg};
use super::{Cycle, Stand, Ways};
use crate::kit::{Bench, Car, Drives, Finish, Piece, Trim, at, boxed, ellipse, metal, rod, turned};
use crate::rig::Fix;
use crate::shape::{Mesh, ease, path};
use bevy_math::Vec3;
use std::f32::consts::{PI, TAU};

const HEAD: Head = Head::new(45.0, 0.2743, 0.050);
const BASE: f32 = 2.200;
const FRONT: Tyre = Tyre { r: 0.350, wide: 0.082, bead: 0.2725, sag: 0.005, tread: Tread::Ribs };
const REAR: Tyre = Tyre { r: 0.336, wide: 0.134, bead: 0.2050, sag: 0.006, tread: Tread::Ribs };
const PITCH: f32 = 0.015_875;
const CRANK: [f32; 2] = [1.240, 0.315];

pub const CYCLE: Cycle = Cycle {
    car: Car {
        name: "fringe",
        trim: Trim { paint: [0.44, 0.075, 0.008], second: [0.86, 0.78, 0.58], metal: 0.8, seats: [0.02; 3], carpet: [0.02; 3] },
        weighs: 262.0,
        drives: Drives { low: false, top_speed: 42.0, to_sixty: 7.0, grip: 0.8, front_drive: 0.0, redline_rpm: 4800.0, drag_area: 0.62, spring: 30_000.0 },
        make,
    },
    fit: Fit {
        seat: Vec3::new(0.0, 0.672, -1.660),
        grip: Vec3::new(0.351, 1.308, -1.228),
        peg: Vec3::new(0.235, 0.300, -0.985),
        head: Vec3::new(0.0, 1.05, -0.7757),
        up: Vec3::new(0.0, std::f32::consts::FRAC_1_SQRT_2, -std::f32::consts::FRAC_1_SQRT_2),
        cranks: None,
        springs: [0.130, 0.0],
    },
    ways: Ways { stand: Stand::Side, dirt: false, turns: None, fixed: false },
};

fn make() -> (Vec<Piece>, Vec<Fix>) {
    let mut b = Bench::default();
    let x = Vec3::X;
    let (front, rear) = (at(0.0, 0.0, FRONT.hub()), at(BASE, 0.0, REAR.hub()));
    // rigid frame: one spine, two rails round the engine and straight on to the axle
    let mut t = Tubes::new(Finish::Paint, tube_steel());
    t.put(&mut b, "head tube", &[HEAD.axis(0.995), HEAD.axis(1.100)], 0.0300, 4.0);
    t.put(&mut b, "frame spine", &[HEAD.axis(1.050), at(1.05, 0.0, 0.940), at(1.440, 0.0, 0.800)], 0.0190, 2.6);
    t.put(&mut b, "frame post", &[at(1.440, 0.0, 0.800), at(1.520, 0.0, 0.480), at(1.560, 0.0, 0.140)], 0.0170, 2.6);
    t.put(&mut b, "frame rail ~", &[HEAD.axis(1.005) + x * 0.018, at(0.870, 0.066, 0.720), at(0.965, 0.092, 0.360), at(1.010, 0.098, 0.190), at(1.100, 0.100, 0.135), at(1.35, 0.102, 0.130)], 0.0160, 2.6);
    t.put(&mut b, "frame lower stay ~", &[at(1.35, 0.102, 0.130), at(1.640, 0.108, 0.145), at(1.92, 0.116, 0.230), rear + x * 0.118 + at(-0.030, 0.0, -0.006)], 0.0160, 2.6);
    t.put(&mut b, "frame upper stay ~", &[at(1.452, 0.014, 0.768), at(1.56, 0.066, 0.705), at(1.78, 0.108, 0.575), rear + x * 0.118 + at(-0.026, 0.0, 0.014)], 0.0145, 2.4);
    t.put(&mut b, "frame cross tube", &[at(1.558, -0.106, 0.140), at(1.558, 0.106, 0.140)], 0.0150, 2.4);
    t.braze(&mut b, 34.0);
    b.rides("rear axle plates ~", casting(&[[BASE - 0.060, 0.350], [BASE - 0.020, 0.372], [BASE + 0.050, 0.352], [BASE + 0.050, 0.308], [BASE - 0.020, 0.300], [BASE - 0.060, 0.312]], 0.112, 0.121, 0.002, 0.0), Finish::Paint, 0.5, "frame upper stay ~");
    b.stage = 1;
    engine(&mut b);
    gearbox(&mut b);
    // front end
    b.stage = 2;
    let fork = Fork { head: HEAD, y: 0.098, upper: [0.560, 1.175, 0.0206], lower: [0.342, 0.690, 0.0268], mm: [4.0, 4.0], finish: [Finish::Chrome, Finish::Alloy], yokes: [0.985, 1.130], thick: [0.034, 0.030], yoke: Finish::Paint, neck: [1.010, 1.085] };
    fork.build(&mut b, &tube_steel(), &light_alloy());
    b.bolt("fork slider ~", "front wheel hub", front + x * 0.080 + at(0.010, 0.0, 0.020), 60.0);
    let clamp = HEAD.axis(1.150) + HEAD.ahead() * 0.010;
    let g = |y: f32, h: f32, u: f32| at(-clamp.z + u, y, clamp.y + h);
    b.lump("stem bar clamps", [0.046f32, -0.046].iter().fold(Mesh::default(), |m, y| m.with(&turned(clamp + x * *y - Vec3::Y * 0.028, Vec3::Y, &[[0.0, 0.0], [0.0, 0.017], [0.012, 0.012], [0.016, 0.021], [0.040, 0.021], [0.046, 0.012], [0.046, 0.0]], 32))), Finish::Chrome, 0.6, "stem");
    bars(&mut b, &[g(0.082, 0.0, 0.0), g(0.115, 0.018, 0.002), g(0.150, 0.150, 0.030), g(0.200, 0.270, 0.066), g(0.250, 0.310, 0.110), g(0.312, 0.270, 0.200), g(0.352, 0.140, 0.372), g(0.362, 0.110, 0.412)], 0.0127, 2.4, Finish::Chrome, &tube_steel(), "stem");
    let hands = Hands { inner: g(0.340, 0.192, 0.300), outer: g(0.363, 0.108, 0.420), ahead: at(-0.30, 0.42, -0.60).normalize(), r: 0.0175, long: 0.150, finish: Finish::Alloy, fluid: [false, false], switches: false };
    hands.build(&mut b, "handlebar ~");
    b.rides("bar cables", cable(&[g(0.325, 0.250, 0.230), g(0.215, 0.250, 0.040), g(0.120, 0.080, -0.030), at(0.82, 0.050, 1.000), at(0.92, 0.080, 0.720), at(1.02, 0.104, 0.40), at(1.45, 0.150, 0.180)], 0.0032).with(&cable(&[g(-0.325, 0.250, 0.230), g(-0.215, 0.250, 0.040), g(-0.120, 0.080, -0.030), at(0.85, -0.040, 0.985), at(1.10, -0.055, 0.86), at(1.225, -0.060, 0.600)], 0.0032)), Finish::Black, 0.25, "handlebar middle");
    mirror(&mut b, "bar mirror", &[g(0.262, 0.312, 0.120), g(0.300, 0.370, 0.105), g(0.3185, 0.420, 0.120)], 0.043, "handlebar left");
    let lamp = HEAD.axis(1.060) + HEAD.ahead() * 0.165;
    headlamp(&mut b, lamp, at(-1.0, 0.0, -0.04).normalize(), 0.0720, Finish::Chrome, "stem lower yoke");
    b.rides("headlamp bracket", rod(HEAD.axis(0.995) + HEAD.ahead() * 0.060, lamp + at(0.035, 0.0, -0.070), 0.0085), Finish::Chrome, 0.3, "stem lower yoke");
    // wheels, both on forty spokes
    b.stage = 3;
    let laces = |tyre: Tyre, rim: [f32; 2], out: [f32; 2], flange: f32, wire: f32, kg: [f32; 3]| Laced { tyre, rim, spokes: 40, wire, flange, out, cross: 0.50, rim_in: Finish::Chrome, wire_in: Finish::Steel, kg, strong: 7.0e8 };
    let wf = laces(FRONT, [0.0290, 0.019], [0.034, 0.034], 0.040, 0.0020, [5.6, 3.0, 1.0]);
    let wr = laces(REAR, [0.0480, 0.024], [0.040, 0.044], 0.078, 0.0023, [9.0, 4.6, 1.3]);
    laced(&mut b, "front", front, &wf);
    super::pedal::hub(&mut b, "front", front, wf.flange, wf.out, 0.075, 0.026, Finish::Alloy, 2.6);
    lace(&mut b, "front", front, &wf, 14.0);
    laced(&mut b, "rear", rear, &wr);
    b.lump("rear wheel hub", turned(rear - x * 0.060, x, &[[0.0, 0.0], [0.0, 0.034], [0.012, 0.038], [0.014, 0.084], [0.019, 0.084], [0.022, 0.044], [0.094, 0.044], [0.097, 0.084], [0.102, 0.084], [0.104, 0.106], [0.140, 0.108], [0.144, 0.104], [0.147, 0.060], [0.150, 0.0]], 72), Finish::Black, 7.5, "rear wheel hub");
    lace(&mut b, "rear", rear, &wr, 16.0);
    b.inner("rear axle", rod(rear - x * 0.135, rear + x * 0.135, 0.0100).with(&hex(rear + x * 0.122, x, 0.014)).with(&hex(rear - x * 0.122, -x, 0.014)), Finish::Steel, 0.8, "rear wheel hub");
    let line = 0.088;
    b.inner("rear sprocket", sprocket(51, PITCH, 0.104, 0.007, 0).moved(rear + x * line), Finish::Steel, 1.4, "rear wheel hub");
    let gear = at(1.600, line, 0.350);
    b.inner("gearbox sprocket", sprocket(23, PITCH, 0.0, 0.007, 5).moved(gear), Finish::Steel, 0.6, "gearbox");
    b.inner("chain", chain(&[[BASE, rear.y, pitch_r(51, PITCH)], [-gear.z, gear.y, pitch_r(23, PITCH)]], line, PITCH, 0.0095), Finish::Steel, 2.6, "rear wheel hub");
    b.bolt("frame upper stay ~", "rear wheel hub", rear + x * 0.110, 60.0);
    b.bolt("frame lower stay ~", "rear wheel hub", rear + x * 0.110, 60.0);
    let fender = Guard { hub: rear, from: 34.0, to: 152.0, rows: &[[34.0, 0.360, 0.074, 0.326], [70.0, 0.360, 0.076, 0.3185], [120.0, 0.360, 0.076, 0.3185], [152.0, 0.362, 0.066, 0.334]], crown: 0.040 };
    b.sheet("rear mudguard", fender.mesh().thick(0.0015), Finish::Paint, 1.5, 3.2, &metal(1.9e8, 3.2e8, 0.35));
    b.bolt("rear mudguard", "frame upper stay ~", at(1.870, 0.080, 0.545), 9.0);
    bodywork(&mut b, rear);
    b.done()
}

fn bodywork(b: &mut Bench, rear: Vec3) {
    let x = Vec3::X;
    b.stage = 4;
    // the tank is a teardrop astride the spine, with a scallop in the second colour
    let rows = [[0.792, 0.0, 1.050, 0.016, 0.016, 0.016, 2.0], [0.812, 0.0, 1.054, 0.066, 0.046, 0.046, 2.2], [0.880, 0.0, 1.048, 0.113, 0.074, 0.070, 2.3], [0.980, 0.0, 1.018, 0.126, 0.082, 0.072, 2.3], [1.110, 0.0, 0.972, 0.106, 0.068, 0.058, 2.2], [1.240, 0.0, 0.922, 0.068, 0.044, 0.038, 2.1], [1.350, 0.0, 0.878, 0.032, 0.022, 0.020, 2.0], [1.402, 0.0, 0.856, 0.010, 0.008, 0.008, 2.0]];
    let tank = pod(&rows, 110, 96);
    let mid = |u: f32| 1.064 - 0.10 * (u - 0.80) - 0.27 * (u - 0.80).powi(2);
    let scallop = |p: Vec3| { let u = -p.z; ((p.y - mid(u)).abs() - 0.036 * ease(1.33, 0.86, u) * ease(0.800, 0.86, u)).max(0.035 - p.x.abs()) };
    b.sheet("tank", tank.clone(), Finish::Paint, 1.1, 14.0, &metal(1.9e8, 3.2e8, 0.35));
    b.rides("tank scallop", tank.offset(0.0009).keep(|p| scallop(p).clamp(-0.02, 0.02)), Finish::Second, 0.05, "tank");
    b.rides("tank cap", turned(at(0.905, 0.0, 1.112), at(0.20, 0.0, 1.0), &[[0.0, 0.0], [0.0, 0.030], [0.010, 0.032], [0.016, 0.030], [0.022, 0.020], [0.024, 0.0]], 40), Finish::Chrome, 0.2, "tank");
    b.bolt("tank", "frame spine", at(0.930, 0.0, 0.985), 9.0);
    b.bolt("tank", "frame spine", at(1.290, 0.0, 0.862), 9.0);
    b.rides("tank tap", rod(at(1.130, 0.055, 0.930), at(1.130, 0.055, 0.880), 0.0075).with(&rod(at(1.115, 0.055, 0.900), at(1.150, 0.055, 0.900), 0.0045)).with(&cable(&[at(1.130, 0.055, 0.880), at(1.160, 0.045, 0.800), at(1.215, -0.040, 0.660), at(1.235, -0.070, 0.610)], 0.0040)), Finish::Black, 0.15, "tank");
    // seat with tuck and roll, a tall pad on the rail behind
    let seat = pod(&[[1.430, 0.0, 0.812, 0.012, 0.008, 0.010, 2.0], [1.455, 0.0, 0.800, 0.062, 0.022, 0.030, 2.4], [1.530, 0.0, 0.738, 0.112, 0.028, 0.042, 2.8], [1.640, 0.0, 0.690, 0.146, 0.028, 0.040, 3.0], [1.750, 0.0, 0.696, 0.150, 0.032, 0.040, 3.0], [1.825, 0.0, 0.738, 0.132, 0.042, 0.050, 2.8], [1.880, 0.0, 0.772, 0.112, 0.034, 0.050, 2.8], [2.060, 0.0, 0.768, 0.104, 0.028, 0.046, 2.8], [2.190, 0.0, 0.750, 0.090, 0.022, 0.034, 2.6], [2.215, 0.0, 0.744, 0.040, 0.008, 0.016, 2.2]], 220, 64)
        .map(|p| { let u = -p.z; let top = ease(0.0, 0.02, p.y - 0.67) * ease(1.48, 1.55, u) * ease(2.18, 2.12, u); p - Vec3::Y * (0.0055 * top * (1.0 - ((u / 0.034).fract() - 0.5).abs().min(0.32) / 0.32)) });
    b.sheet("seat", seat, Finish::Black, 4.0, 4.6, &plastic());
    b.bolt("seat", "frame upper stay ~", at(1.600, 0.080, 0.680), 6.0);
    b.bolt_once("seat", "rear mudguard", at(1.980, 0.0, 0.690), 6.0);
    let mut s = Tubes::new(Finish::Chrome, tube_steel());
    s.put(b, "sissy bar ~", &[rear + x * 0.130 + at(0.006, 0.0, 0.030), at(2.265, 0.126, 0.560), at(2.330, 0.112, 0.820), at(2.400, 0.092, 1.120), at(2.430, 0.052, 1.225), at(2.434, 0.0, 1.240)], 0.0068, 3.0);
    s.braze(b, 12.0);
    b.weld("sissy bar left", "sissy bar right", 0.03, 0.01, 12.0);
    b.bolt("sissy bar ~", "rear wheel hub", rear + x * 0.128 + at(0.0, 0.0, 0.030), 18.0);
    b.bolt("sissy bar ~", "rear mudguard", at(2.310, 0.095, 0.690), 6.0);
    let d = at(0.24, 0.0, 1.0).normalize();
    let from = at(2.305, 0.0, 0.800);
    let rows: Vec<[f32; 2]> = std::iter::once([0.0, 0.0]).chain((0..=60).map(|i| { let t = i as f32 / 60.0; let e = (1.0 - (2.0 * t - 1.0).abs().powi(6)).max(0.0).sqrt(); [0.003 + 0.360 * t, e * (1.0 - 0.07 * (1.0 - ((t * 9.0).fract() - 0.5).abs().min(0.3) / 0.3))] })).chain([[0.366, 0.0]]).collect();
    b.rides("back pad", column(from, d, x, &rows, [0.004, 0.004, 2.0], [0.086, 0.030, 3.0]), Finish::Black, 1.4, "sissy bar left");
    b.rides("tail lamp", turned(at(2.352, 0.0, 0.735), at(1.0, 0.0, 0.05), &[[-0.030, 0.0], [-0.030, 0.026], [0.0, 0.034], [0.004, 0.036], [0.006, 0.032]], 40), Finish::Chrome, 0.25, "sissy bar left");
    b.rides("tail lamp lens", turned(at(2.352, 0.0, 0.735), at(1.0, 0.0, 0.05), &[[0.004, 0.032], [0.014, 0.030], [0.022, 0.020], [0.025, 0.0]], 40), Finish::RedLens, 0.05, "sissy bar left");
    b.rides("tail lamp bracket", boxed(at(2.330, 0.0, 0.735), [0.112, 0.012, 0.0025], 0.002), Finish::Chrome, 0.2, "sissy bar left");
    // forward pegs and levers
    b.rides("foot peg ~", peg(at(0.985, 0.128, 0.290), 0.135, 0.0150).with(&rod(at(0.975, 0.092, 0.290), at(0.985, 0.132, 0.290), 0.0100)), Finish::Chrome, 0.5, "frame rail ~");
    let pedal = |y: f32| Mesh::sweep(&path(&[at(1.030, y * 0.94, 0.258), at(0.960, y, 0.262), at(0.880, y, 0.330), at(0.862, y, 0.352)], 0.006), &ellipse(0.0055, 0.0095, 14), true, false, |_| Vec3::X, |_| 1.0);
    b.rides("shift pedal", pedal(0.152).with(&peg(at(0.862, 0.150, 0.352), 0.052, 0.0095)), Finish::Chrome, 0.4, "frame rail left");
    b.rides("brake pedal", pedal(-0.152).with(&boxed(at(0.862, -0.172, 0.356), [0.028, 0.005, 0.024], 0.003)), Finish::Chrome, 0.4, "frame rail right");
    b.rides("shift rod", rod(at(1.020, 0.146, 0.245), at(1.520, 0.142, 0.262), 0.0045), Finish::Chrome, 0.2, "frame rail left");
    b.rides("side stand", rod(at(1.080, 0.112, 0.128), at(1.390, 0.168, 0.105), 0.0100).with(&crate::kit::coil(at(1.10, 0.128, 0.140), at(1.20, 0.142, 0.130), 0.006, 0.0012, 14.0)), Finish::Black, 1.0, "frame rail left");
}

/// Two iron barrels at forty-five degrees under round-lidded alloy heads.
fn engine(b: &mut Bench) {
    let x = Vec3::X;
    let g = "engine";
    let c = at(CRANK[0], 0.0, CRANK[1]);
    // seen from the side the case is round below and flat where the barrels stand
    let case: Vec<[f32; 2]> = (0..20).map(|i| { let a = (-28.0 + 236.0 * i as f32 / 19.0).to_radians(); [CRANK[0] + 0.142 * a.cos(), CRANK[1] - 0.142 * a.sin()] }).chain([[CRANK[0] - 0.090, CRANK[1] + 0.128], [CRANK[0] + 0.090, CRANK[1] + 0.128]]).collect();
    b.lump("engine crankcase", casting(&case, -0.066, 0.066, 0.016, 0.004), Finish::Alloy, 40.0, g);
    for (name, a) in [("front", -22.5f32), ("rear", 22.5)] {
        let (s, k) = a.to_radians().sin_cos();
        let d = at(s, 0.0, k);
        let q = d.cross(x);
        let foot = c + d * 0.128;
        let mut rows = vec![[0.0, 1.0], [0.012, 1.0], [0.014, 0.0]];
        rows.extend(fins(0.016, 0.165, 12, 0.0032));
        b.lump(&format!("engine {name} barrel"), column(foot, d, x, &rows, [0.052, 0.052, 2.0], [0.080, 0.078, 2.5]), Finish::Black, 11.5, g);
        let head = foot + d * 0.165;
        let mut rows = vec![[0.0, 0.6], [0.006, 1.0], [0.012, 1.0], [0.014, 0.2]];
        rows.extend(fins(0.016, 0.078, 5, 0.0036));
        b.lump(&format!("engine {name} head"), column(head, d, x, &rows, [0.064, 0.058, 2.4], [0.086, 0.080, 2.8]), Finish::Alloy, 6.0, g);
        // the pan, with its ring of screws
        let lid = head + d * 0.078;
        b.lump(&format!("engine {name} pan"), column(lid, d, x, &[[0.0, 0.0], [0.0, 1.0], [0.005, 1.0], [0.007, 0.90], [0.022, 0.885], [0.036, 0.80], [0.046, 0.62], [0.052, 0.34], [0.054, 0.0]], [0.0, 0.0, 2.4], [0.088, 0.072, 2.8]), Finish::Chrome, 1.0, g);
        let screws: Vec<Vec3> = (0..12).map(|i| { let (p, r) = (i as f32 / 12.0 * TAU).sin_cos(); lid + x * (0.0835 * r.signum() * r.abs().powf(0.75)) + q * (0.0675 * p.signum() * p.abs().powf(0.75)) + d * 0.004 }).collect();
        b.inner(&format!("engine {name} pan screws"), hexes(&screws, d, 0.0030), Finish::Steel, 0.06, g);
        // pushrod tubes on the right, a plug on the left
        let mut tubes = Mesh::default();
        for k in [0.020f32, -0.020] {
            let lo = c + d * 0.118 + q * (k * 1.7) - x * 0.088;
            let hi = head + d * 0.030 + q * k - x * 0.080;
            tubes.add(&turned(lo, hi - lo, &[[0.0, 0.0], [0.0, 0.0145], [0.012, 0.0145], [0.014, 0.0100], [0.075, 0.0100], [0.077, 0.0075], [lo.distance(hi), 0.0075], [lo.distance(hi), 0.0]], 20));
        }
        b.inner(&format!("engine {name} pushrod tubes"), tubes, Finish::Chrome, 0.4, g);
        let plug = head + d * 0.040 + x * 0.080 + q * (0.03 * s.signum());
        b.inner(&format!("engine {name} plug lead"), turned(plug, x + d * 0.3, &[[0.0, 0.0], [0.0, 0.0095], [0.012, 0.0095], [0.014, 0.0070], [0.036, 0.0075], [0.040, 0.0]], 16).with(&cable(&[plug + (x + d * 0.3) * 0.034, plug + x * 0.045 + d * 0.030, at(1.24, 0.070, 0.790), at(1.24, 0.020, 0.795)], 0.0038)), Finish::Black, 0.12, g);
        // exhaust stub nut
        let port = head + d * 0.030 + q * (-0.072 * s.signum());
        let port = Vec3::new(-0.020, port.y, port.z);
        b.inner(&format!("engine {name} port"), turned(port, q * -s.signum(), &[[0.0, 0.0], [0.0, 0.030], [0.018, 0.030], [0.020, 0.026], [0.020, 0.0]], 30), Finish::Alloy, 0.3, g);
    }
    // timing case with its round cover, and the generator across the front
    b.lump("engine cam cover", casting(&[[1.105, 0.315], [1.110, 0.400], [1.180, 0.455], [1.300, 0.460], [1.372, 0.425], [1.380, 0.345], [1.330, 0.270], [1.220, 0.235], [1.140, 0.255]], -0.062, -0.104, 0.012, 0.004), Finish::Alloy, 3.4, g);
    b.lump("engine timer", turned(at(1.165, -0.100, 0.440), at(-0.10, -0.12, 1.0), &[[0.0, 0.0], [0.0, 0.022], [0.050, 0.022], [0.052, 0.036], [0.082, 0.036], [0.088, 0.030], [0.090, 0.0]], 36), Finish::Black, 0.9, g);
    b.lump("engine generator", turned(at(1.052, -0.090, 0.400), x, &[[0.0, 0.0], [0.0, 0.032], [0.004, 0.036], [0.170, 0.036], [0.176, 0.030], [0.176, 0.0]], 44), Finish::Black, 5.0, g);
    b.inner("engine cover screws", hexes(&(0..9).map(|i| { let (s, k) = (i as f32 / 9.0 * TAU).sin_cos(); at(1.243 + 0.118 * k, -0.103, 0.350 + 0.090 * s) }).collect::<Vec<_>>(), -x, 0.0036), Finish::Steel, 0.06, g);
    b.lump("engine oil pump", casting(&[[1.330, 0.215], [1.330, 0.290], [1.392, 0.295], [1.398, 0.220]], -0.050, -0.110, 0.006, 0.0), Finish::Iron, 1.8, g);
    // carburettor between the barrels, with a round air cleaner on the right
    let k = at(1.240, -0.055, 0.600);
    b.inner("engine manifold", rod(at(1.150, -0.015, 0.625), at(1.330, -0.015, 0.625), 0.0210).with(&rod(at(1.240, -0.010, 0.622), k, 0.0220)).with(&boxed(k - x * 0.028 - Vec3::Y * 0.020, [0.028, 0.042, 0.026], 0.010)), Finish::Alloy, 1.8, g);
    b.lump("engine air cleaner", turned(k - x * 0.055, -x, &[[0.0, 0.0], [0.0, 0.076], [0.003, 0.082], [0.036, 0.082], [0.042, 0.078], [0.046, 0.066], [0.047, 0.0]], 72), Finish::Chrome, 0.8, g);
    b.inner("engine coil", boxed(at(1.240, 0.0, 0.822), [0.026, 0.034, 0.036], 0.008), Finish::Black, 1.4, g);
    // straight pipes, swept down the right side and kicked up at the end
    let steel = tube_steel();
    for (name, keys) in [("front", vec![at(1.003, -0.022, 0.616), at(0.950, -0.045, 0.575), at(0.948, -0.115, 0.420), at(0.990, -0.160, 0.245), at(1.130, -0.176, 0.175), at(1.60, -0.182, 0.175), at(2.02, -0.186, 0.205), at(2.360, -0.190, 0.300)]), ("rear", vec![at(1.481, -0.022, 0.616), at(1.516, -0.060, 0.592), at(1.488, -0.140, 0.480), at(1.500, -0.172, 0.345), at(1.62, -0.184, 0.268), at(2.02, -0.188, 0.290), at(2.330, -0.190, 0.385)])] {
        b.sheet(&format!("exhaust {name} pipe"), hollow(&keys, 0.0222), Finish::Chrome, 1.5, if name == "front" { 2.9 } else { 2.0 }, &steel);
    }
    b.bolt_once("exhaust front pipe", "engine front head", at(1.003, -0.022, 0.616), 9.0);
    b.bolt_once("exhaust rear pipe", "engine rear head", at(1.481, -0.022, 0.616), 9.0);
    b.bolt_once("exhaust front pipe", "exhaust rear pipe", at(1.90, -0.186, 0.245), 6.0);
    b.bolt_once("exhaust rear pipe", "frame lower stay right", at(1.88, -0.155, 0.250), 6.0);
    b.rides("exhaust bracket", boxed(at(1.880, -0.152, 0.236), [0.032, 0.024, 0.002], 0.0015), Finish::Chrome, 0.2, "exhaust rear pipe");
    b.bolt("frame rail ~", "engine crankcase", at(1.120, 0.082, 0.200), 40.0);
    b.bolt("frame rail ~", "engine crankcase", at(1.330, 0.084, 0.170), 40.0);
    b.bolt_once("frame spine", "engine rear pan", at(1.300, 0.0, 0.800), 20.0);
}

/// Four-speed box behind the engine, the case over the first chain on the left, oil in a
/// horseshoe tank round the post.
fn gearbox(b: &mut Bench) {
    let x = Vec3::X;
    let g = "gearbox";
    b.lump("gearbox case", casting(&[[1.500, 0.200], [1.490, 0.390], [1.540, 0.430], [1.690, 0.430], [1.730, 0.380], [1.725, 0.220], [1.680, 0.190]], -0.090, 0.062, 0.018, 0.0), Finish::Alloy, 26.0, g);
    b.lump("gearbox lid", boxed(at(1.612, -0.014, 0.434), [0.064, 0.012, 0.080], 0.006), Finish::Alloy, 1.6, g);
    b.lump("gearbox kick cover", turned(at(1.640, -0.085, 0.330), -x, &[[0.0, 0.0], [0.0, 0.082], [0.022, 0.080], [0.034, 0.066], [0.040, 0.030], [0.044, 0.0]], 60), Finish::Alloy, 2.0, g);
    let k = at(1.660, -0.140, 0.345);
    b.inner("gearbox kick starter", rod(k + x * 0.040, k - x * 0.016, 0.015).with(&Mesh::sweep(&path(&[k, at(1.740, -0.150, 0.440), at(1.835, -0.152, 0.520)], 0.008), &ellipse(0.0075, 0.0125, 14), true, false, |_| Vec3::X, |t| 1.15 - 0.3 * t)).with(&rod(at(1.835, -0.142, 0.520), at(1.838, -0.235, 0.522), 0.0060)), Finish::Chrome, 1.4, g);
    b.inner("gearbox kick rubber", turned(at(1.836, -0.160, 0.521), -x, &[[0.0, 0.0], [0.0, 0.017], [0.004, 0.019], [0.072, 0.019], [0.076, 0.017], [0.076, 0.0]], 24), Finish::Rubber, 0.2, g);
    // tin case for the first chain: two rounds joined
    let (p, q) = (at(CRANK[0], 0.0, 0.310), at(1.600, 0.0, 0.330));
    let mut ring = vec![];
    for i in 0..=12 {
        let a = PI * 0.5 + PI * i as f32 / 12.0;
        ring.push([-p.z + 0.092 * a.cos(), p.y + 0.092 * a.sin()]);
    }
    for i in 0..=12 {
        let a = -PI * 0.5 + PI * i as f32 / 12.0;
        ring.push([-q.z + 0.122 * a.cos(), q.y + 0.122 * a.sin()]);
    }
    b.lump("primary case", casting(&ring, 0.092, 0.150, 0.022, 0.006), Finish::Alloy, 8.5, g);
    b.lump("primary clutch dome", turned(at(1.600, 0.146, 0.330), x, &[[0.0, 0.0], [0.0, 0.072], [0.008, 0.070], [0.016, 0.058], [0.020, 0.030], [0.021, 0.0]], 56), Finish::Chrome, 0.8, g);
    let rim: Vec<Vec3> = ring.iter().step_by(2).map(|r| { let m = if r[0] < 1.42 { p } else { q }; let v = at(r[0], 0.0, r[1]); m + (v - m) * 0.90 + x * 0.148 }).collect();
    b.inner("primary screws", hexes(&rim, x, 0.0038), Finish::Steel, 0.1, g);
    b.bolt_once("primary case", "engine crankcase", at(CRANK[0], 0.070, 0.310), 30.0);
    b.bolt_once("gearbox case", "frame cross tube", at(1.560, 0.0, 0.165), 40.0);
    b.bolt("frame lower stay ~", "gearbox case", at(1.640, 0.090, 0.180), 20.0);
    b.lump("oil tank", casting(&[[1.500, 0.470], [1.485, 0.590], [1.520, 0.655], [1.590, 0.655], [1.660, 0.600], [1.670, 0.500], [1.600, 0.455]], -0.128, 0.128, 0.036, 0.0), Finish::Paint, 6.0, "oil tank");
    b.inner("oil tank cap", turned(at(1.560, -0.095, 0.655), Vec3::Y, &[[0.0, 0.0], [0.0, 0.022], [0.012, 0.024], [0.016, 0.018], [0.017, 0.0]], 32), Finish::Chrome, 0.1, "oil tank");
    b.rides("oil lines", cable(&[at(1.520, -0.080, 0.470), at(1.470, -0.090, 0.400), at(1.395, -0.080, 0.285)], 0.0060).with(&cable(&[at(1.545, -0.060, 0.470), at(1.490, -0.065, 0.380), at(1.395, -0.060, 0.255)], 0.0060)), Finish::Rubber, 0.3, "oil tank");
    b.bolt_once("frame post", "oil tank", at(1.505, 0.0, 0.540), 14.0);
}
