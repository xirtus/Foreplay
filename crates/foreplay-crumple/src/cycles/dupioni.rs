// SPDX-License-Identifier: MPL-2.0
//! Dupioni: a red sport twin of 1994. An L of two cylinders hangs in a ladder of thin bronze
//! tubes; one arm carries the rear wheel, and both silencers sit under the seat.

use super::kit::{Fit, Guard, Head, Tread, Tubes, Tyre, cable, casting, chain, column, disc, fins, hex, hexes, hollow, light_alloy, outward, pipe, plastic, pod, rim, shock, spider, sprocket, pitch_r, tube_steel};
use super::moto::{Fork, Hands, calliper, cast, panel, peg};
use super::{Cycle, Stand, Ways};
use crate::kit::{Bench, Car, Drives, Finish, Piece, Trim, at, boxed, ellipse, rod, turned};
use crate::rig::Fix;
use crate::shape::{Mesh, ease, path, polygon};
use crate::works::glide;
use bevy_math::{Vec2, Vec3};
use std::f32::consts::{PI, TAU};

pub(super) const HEAD: Head = Head::new(24.5, 0.097, 0.036);
const BASE: f32 = 1.41;
const FRONT: Tyre = Tyre { r: 0.300, wide: 0.120, bead: 0.2185, sag: 0.004, tread: Tread::Sport };
const REAR: Tyre = Tyre { r: 0.313, wide: 0.188, bead: 0.2185, sag: 0.005, tread: Tread::Sport };
pub(super) const PITCH: f32 = 0.015_875;
pub(super) const PIVOT: [f32; 2] = [0.950, 0.400];
pub(super) const CRANK: [f32; 2] = [0.705, 0.365];

pub const CYCLE: Cycle = Cycle {
    car: Car {
        name: "dupioni",
        trim: Trim { paint: [0.60, 0.008, 0.008], second: [0.40, 0.31, 0.19], metal: 0.0, seats: [0.02; 3], carpet: [0.02; 3] },
        weighs: 204.0,
        drives: Drives { low: true, top_speed: 71.0, to_sixty: 3.2, grip: 1.15, front_drive: 0.0, redline_rpm: 10_000.0, drag_area: 0.33, spring: 24_000.0 },
        make,
    },
    fit: Fit {
        seat: Vec3::new(0.0, 0.792, -1.065),
        grip: Vec3::new(0.269, 0.885, -0.332),
        peg: Vec3::new(0.200, 0.400, -1.090),
        head: Vec3::new(0.0, 0.86, -0.294_92),
        up: Vec3::new(0.0, 0.909_961, -0.414_693),
        cranks: None,
        springs: [0.127, 0.130],
    },
    ways: Ways { stand: Stand::Side, dirt: false, turns: None, fixed: false },
};

/// How far out the fairing stands beside a place.
fn flank(u: f32, h: f32) -> f32 {
    let w = glide(&[[0.12, 0.060], [0.15, 0.105], [0.20, 0.142], [0.28, 0.165], [0.42, 0.190], [0.58, 0.214], [0.70, 0.220], [0.78, 0.212]], h);
    w * (1.0 - 0.16 * ease(0.46, 0.06, u)) - 0.030 * ease(0.74, 1.0, u) + 0.010 * ease(0.03, 0.0, (h - 0.545 - 0.10 * (u - 0.5)).abs()) * ease(0.30, 0.42, u) * ease(0.80, 0.70, u)
}

/// The cowl in level slices: height, how far ahead it reaches, half its width, where it ends.
const COWL: [[f32; 4]; 7] = [[0.690, -0.040, 0.176, 0.370], [0.722, -0.050, 0.196, 0.340], [0.780, -0.012, 0.205, 0.285], [0.850, 0.038, 0.202, 0.250], [0.920, 0.090, 0.186, 0.255], [0.980, 0.134, 0.164, 0.275], [1.092, 0.246, 0.074, 0.335]];

fn cowl(h: f32, s: f32) -> Vec3 {
    let c = |i: usize| glide(&COWL.map(|r| [r[0], r[i]]), h);
    let (sn, cs) = (s * PI * 0.5).sin_cos();
    at(c(1) + (c(3) - c(1)) * (1.0 - cs.max(0.0).powf(0.80)), c(2) * sn.max(0.0).powf(0.86), h)
}

fn make() -> (Vec<Piece>, Vec<Fix>) {
    let mut b = Bench::default();
    let x = Vec3::X;
    let (front, rear) = (at(0.0, 0.0, FRONT.hub()), at(BASE, 0.0, REAR.hub()));
    let pivot = at(PIVOT[0], 0.0, PIVOT[1]);
    // the ladder
    let mut t = Tubes::new(Finish::Second, tube_steel());
    t.put(&mut b, "head tube", &[HEAD.axis(0.770), HEAD.axis(0.905)], 0.0330, 3.0);
    t.put(&mut b, "frame rail ~", &[at(0.330, 0.030, 0.850), at(0.420, 0.088, 0.803), at(0.60, 0.128, 0.695), at(0.950, 0.138, 0.486)], 0.0140, 1.8);
    t.put(&mut b, "frame lower rail ~", &[at(0.290, 0.030, 0.775), at(0.400, 0.092, 0.690), at(0.660, 0.132, 0.520)], 0.0125, 1.6);
    t.put(&mut b, "frame rung ~", &[at(0.400, 0.092, 0.690), at(0.500, 0.108, 0.755)], 0.0110, 1.5);
    t.put(&mut b, "frame rung two ~", &[at(0.500, 0.108, 0.755), at(0.530, 0.112, 0.605)], 0.0110, 1.5);
    t.put(&mut b, "frame rung three ~", &[at(0.530, 0.112, 0.605), at(0.670, 0.131, 0.653)], 0.0110, 1.5);
    t.put(&mut b, "frame rung four ~", &[at(0.670, 0.131, 0.653), at(0.660, 0.132, 0.520)], 0.0110, 1.5);
    t.put(&mut b, "frame post ~", &[at(0.950, 0.138, 0.672), at(0.950, 0.138, 0.376)], 0.0140, 1.8);
    t.put(&mut b, "frame stay ~", &[at(0.735, 0.133, 0.615), at(0.950, 0.138, 0.660)], 0.0115, 1.5);
    t.put(&mut b, "frame cross tube", &[at(0.950, -0.134, 0.640), at(0.950, 0.134, 0.640)], 0.0130, 1.8);
    t.put(&mut b, "frame front cross tube", &[at(0.500, -0.104, 0.755), at(0.500, 0.104, 0.755)], 0.0110, 1.5);
    t.braze(&mut b, 26.0);
    let mut s = Tubes::new(Finish::Second, tube_steel());
    s.put(&mut b, "seat frame ~", &[at(0.955, 0.130, 0.672), at(1.15, 0.090, 0.735), at(1.440, 0.060, 0.862)], 0.0100, 1.5);
    s.put(&mut b, "seat stay ~", &[at(0.955, 0.136, 0.545), at(1.200, 0.084, 0.752)], 0.0095, 1.5);
    s.braze(&mut b, 9.0);
    b.weld("seat frame ~", "frame post ~", 0.05, 0.02, 9.0);
    b.weld("seat stay ~", "frame post ~", 0.05, 0.02, 9.0);
    b.stage = 1;
    engine(&mut b);
    b.stage = 2;
    // one arm, on the left, cast round the wheel; the hub turns in its eye
    let mut a = Tubes::new(Finish::Silver, light_alloy());
    a.shaped(&mut b, "swing arm", &[pivot + at(0.0, 0.020, 0.0), at(1.02, 0.060, 0.425), at(1.115, 0.108, 0.425), at(1.250, 0.128, 0.375), rear + at(-0.045, 0.128, 0.012)], [0.024, 0.052], 4.0);
    a.put(&mut b, "swing arm cross tube", &[pivot - x * 0.115, pivot + x * 0.115], 0.034, 4.5);
    a.braze(&mut b, 40.0);
    b.weld("swing arm", "swing arm cross tube", 0.10, 0.02, 14.0);
    b.rides("swing arm eye", turned(rear + x * 0.102, x, &[[0.0, 0.050], [0.0, 0.072], [0.004, 0.076], [0.046, 0.076], [0.050, 0.072], [0.050, 0.050]], 56).with(&casting(&[[1.345, 0.390], [1.410, 0.408], [1.500, 0.385], [1.512, 0.300], [1.440, 0.224], [1.345, 0.250]], 0.110, 0.146, 0.008, 0.0)), Finish::Silver, 1.4, "swing arm");
    b.lump("swing arm axle", rod(pivot - x * 0.150, pivot + x * 0.150, 0.0110).with(&hex(pivot + x * 0.150, x, 0.013)).with(&hex(pivot - x * 0.150, -x, 0.013)), Finish::Steel, 0.8, "swing arm axle");
    b.bolt("swing arm cross tube", "swing arm axle", pivot + x * 0.100, 55.0);
    b.bolt("frame post ~", "swing arm axle", pivot + x * 0.138, 55.0);
    let (low, top) = (at(1.010, 0.0, 0.330), at(0.885, 0.0, 0.625));
    shock(&mut b, "shock", low, top, 0.036, 0.0055, 7.5, Finish::Amber, 3.6);
    b.lump("shock rocker", casting(&[[0.835, 0.640], [0.905, 0.655], [0.990, 0.625], [0.980, 0.600], [0.890, 0.600]], -0.022, 0.022, 0.005, 0.0), Finish::Silver, 0.8, "shock");
    b.lump("shock pushrod", rod(at(0.975, 0.052, 0.612), at(1.055, 0.052, 0.452), 0.0065), Finish::Steel, 0.3, "shock");
    b.bolt_once("frame cross tube", "shock rocker", at(0.945, 0.02, 0.630), 22.0);
    b.bolt_once("swing arm cross tube", "shock damper", at(0.990, 0.0, 0.365), 30.0);
    b.stage = 3;
    let guard = Guard { hub: front, from: -8.0, to: 158.0, rows: &[[-8.0, 0.332, 0.040, 0.310], [15.0, 0.328, 0.066, 0.300], [70.0, 0.326, 0.072, 0.282], [92.0, 0.326, 0.074, 0.240], [118.0, 0.326, 0.072, 0.275], [158.0, 0.328, 0.060, 0.300]], crown: 0.026 };
    front_end(&mut b, front, &guard);
    b.stage = 4;
    wheels(&mut b, front, rear);
    b.stage = 5;
    exhaust(&mut b);
    body(&mut b);
    b.done()
}

/// Fork, bars and what hangs on them, under a mudguard.
pub(super) fn front_end(b: &mut Bench, front: Vec3, guard: &Guard) {
    let x = Vec3::X;
    let fork = Fork { head: HEAD, y: 0.104, upper: [0.500, 0.952, 0.0275], lower: [0.322, 0.640, 0.0215], mm: [3.0, 3.0], finish: [Finish::Silver, Finish::Chrome], yokes: [0.752, 0.925], thick: [0.046, 0.030], yoke: Finish::Silver, neck: [0.785, 0.890] };
    fork.build(b, &light_alloy(), &tube_steel());
    b.rides("fork foot ~", casting(&[[-0.034, 0.262], [-0.036, 0.3185], [0.000, 0.382], [0.052, 0.392], [0.092, 0.345], [0.050, 0.300], [0.022, 0.264]], 0.078, 0.128, 0.010, 0.0), Finish::Silver, 0.9, "fork slider ~");
    b.bolt("fork slider ~", "front wheel casting", front + x * 0.092 + at(0.012, 0.0, 0.045), 70.0);
    let c = HEAD.leg(0.893, 0.104);
    let end = at(-c.z + 0.075, 0.330, 0.876);
    let d = (end - c).normalize();
    let mut t = Tubes::new(Finish::Black, light_alloy());
    t.put(b, "handlebar ~", &[c + d * 0.024, end], 0.0112, 4.0);
    let up = HEAD.up();
    b.rides("bar clamp ~", turned(c - up * 0.016, up, &[[0.0, 0.0270], [0.0, 0.0360], [0.032, 0.0360], [0.032, 0.0270]], 40).with(&rod(c + d * 0.030, c + d * 0.060, 0.0155)), Finish::Black, 0.25, "handlebar ~");
    b.bolt("handlebar ~", "stem upper yoke", c + d * 0.030, 14.0);
    let hands = Hands { inner: c + d * 0.112, outer: end, ahead: (HEAD.ahead() * 0.9 - Vec3::Y * 0.55).normalize(), r: 0.0160, long: 0.150, finish: Finish::Silver, fluid: [true, true], switches: true };
    hands.build(b, "handlebar ~");
    let hose = |s: f32| cable(&[c + d * 0.05 + HEAD.ahead() * 0.035, HEAD.leg(0.80, 0.070) + HEAD.ahead() * 0.040, HEAD.leg(0.62, 0.080) + HEAD.ahead() * 0.040, at(0.095, 0.120, 0.440), at(0.120, 0.098, 0.360)], 0.0036).map(|p| Vec3::new(p.x * s, p.y, p.z));
    b.rides("fork hoses", hose(1.0).with(&outward(hose(-1.0))), Finish::Black, 0.25, "fork tube left");
    b.sheet("front mudguard", guard.mesh().thick(0.0025), Finish::Paint, 2.5, 0.9, &plastic());
    b.bolt("front mudguard", "fork slider ~", HEAD.leg(0.540, 0.080), 3.0);
}

fn wheels(b: &mut Bench, front: Vec3, rear: Vec3) {
    let x = Vec3::X;
    let g = "front wheel";
    b.lump("front tyre", FRONT.mesh().moved(front), Finish::Tyre, 4.4, g);
    let star = |half: f32, deep: f32| rim(FRONT.bead, half, 0.022).with(&cast(3, [0.040, 0.050], FRONT.bead - 0.018, [0.026, 0.019], deep, 0.08));
    b.lump("front wheel casting", star(0.0455, 0.0125).moved(front), Finish::Second, 4.0, g);
    for s in [1.0f32, -1.0] {
        let side = if s > 0.0 { "left" } else { "right" };
        b.lump(&format!("front wheel disc {side}"), disc(0.160, 0.127, 0.005, true).moved(front + x * (s * 0.066)), Finish::Steel, 1.1, g);
        let buttons: Vec<Vec3> = (0..9).map(|i| { let (p, q) = (i as f32 / 9.0 * TAU).sin_cos(); front + Vec3::new(s * 0.063, 0.1265 * q, 0.1265 * p) }).collect();
        b.inner(&format!("front wheel disc spider {side}"), buttons.iter().fold(spider(0.052, 0.124, 0.005, 9, 0.0085).moved(front + x * (s * 0.066)), |m, p| m.with(&rod(*p, *p + x * (s * 0.0075), 0.0072))), Finish::Second, 0.4, g);
        let c = Vec3::new(s * 0.066, 0.058, -0.128);
        let on = format!("fork slider {side}");
        calliper(b, &format!("front brake {side}"), front + c, c - x * c.x, 0.052, 2, Finish::Second, &on);
    }
    b.inner("front axle", rod(front - x * 0.128, front + x * 0.128, 0.0125).with(&hex(front + x * 0.128, x, 0.014)).with(&hex(front - x * 0.128, -x, 0.014)), Finish::Steel, 0.7, g);
    let g = "rear wheel";
    b.lump("rear tyre", REAR.mesh().moved(rear), Finish::Tyre, 6.2, g);
    b.lump("rear wheel casting", rim(REAR.bead, 0.0720, 0.024).with(&cast(3, [0.052, 0.070], REAR.bead - 0.020, [0.030, 0.022], 0.0165, 0.22)).moved(rear), Finish::Second, 5.4, g);
    b.lump("rear wheel nut", hex(rear - x * 0.068, -x, 0.026).with(&rod(rear - x * 0.066, rear + x * 0.170, 0.024)), Finish::Steel, 1.3, g);
    b.inner("rear wheel disc", disc(0.110, 0.070, 0.005, true).with(&spider(0.040, 0.074, 0.005, 5, 0.012)).moved(rear + x * 0.092), Finish::Steel, 1.1, g);
    calliper(b, "rear brake", rear + x * 0.092 + at(0.030, 0.0, -0.098), at(0.030, 0.0, -0.098), 0.032, 1, Finish::Second, "swing arm");
    let line = 0.162;
    b.lump("rear sprocket", sprocket(36, PITCH, 0.050, 0.006, 6).with(&spider(0.030, 0.062, 0.010, 6, 0.012)).moved(rear + x * line), Finish::Steel, 1.0, g);
    let gear = at(0.862, line, 0.402);
    b.inner("engine sprocket", sprocket(15, PITCH, 0.0, 0.006, 0).moved(gear).with(&rod(gear - x * 0.06, gear + x * 0.006, 0.014)), Finish::Steel, 0.4, "engine");
    b.inner("chain", chain(&[[BASE, rear.y, pitch_r(36, PITCH)], [-gear.z, gear.y, pitch_r(15, PITCH)]], line, PITCH, 0.0078), Finish::Steel, 1.7, g);
    b.bolt_once("swing arm", "rear wheel casting", rear + at(-0.045, 0.110, 0.012), 90.0);
    b.bolt_once("swing arm", "rear wheel casting", rear + at(-0.050, 0.120, -0.030), 90.0);
    let hugger = Guard { hub: rear, from: 22.0, to: 112.0, rows: &[[22.0, 0.336, 0.098, 0.300], [50.0, 0.332, 0.105, 0.285], [85.0, 0.332, 0.104, 0.292], [112.0, 0.336, 0.080, 0.322]], crown: 0.040 };
    b.sheet("rear mudguard", hugger.mesh().thick(0.0025), Finish::Black, 2.5, 0.7, &plastic());
    b.bolt_once("rear mudguard", "swing arm", at(1.130, 0.105, 0.450), 2.0);
    b.bolt_once("rear mudguard", "swing arm", at(1.180, 0.112, 0.480), 2.0);
}

/// Crankcase, one cylinder nearly level ahead and one nearly upright, their toothed belts under
/// covers on the right, the dry clutch behind them.
/// The motor by itself, with nothing that ties it to a frame: its crank turns at [`CRANK`].
pub(super) fn motor(b: &mut Bench) {
    let x = Vec3::X;
    let g = "engine";
    let c = at(CRANK[0], 0.0, CRANK[1]);
    let case = [[0.590, 0.300], [0.585, 0.440], [0.640, 0.500], [0.790, 0.505], [0.900, 0.490], [0.975, 0.440], [0.985, 0.345], [0.940, 0.265], [0.820, 0.205], [0.680, 0.205], [0.610, 0.245]];
    b.lump("engine crankcase", casting(&case, -0.092, 0.092, 0.016, 0.0), Finish::Alloy, 40.0, g);
    let cap = |m: Vec3, s: f32, r: f32, from: f32, deep: f32| turned(m + x * (s * from), x * s, &[[0.0, 0.0], [0.0, r], [0.55 * deep, r], [0.82 * deep, 0.965 * r], [deep, 0.88 * r], [deep + 0.003, 0.45 * r], [deep + 0.003, 0.0]], 72);
    let ring = |m: Vec3, s: f32, r: f32, y: f32, n: usize| -> Vec<Vec3> { (0..n).map(|i| { let (p, q) = (i as f32 / n as f32 * TAU).sin_cos(); m + Vec3::new(s * y, r * q, r * p) }).collect() };
    b.lump("engine generator cover", cap(c, 1.0, 0.088, 0.088, 0.046), Finish::Alloy, 3.0, g);
    b.lump("engine sprocket cover", casting(&[[0.800, 0.330], [0.800, 0.470], [0.870, 0.500], [0.930, 0.470], [0.935, 0.350], [0.870, 0.310]], 0.170, 0.186, 0.006, 0.002), Finish::Black, 0.3, g);
    let clutch = at(0.838, 0.0, 0.410);
    b.lump("engine clutch cover", cap(clutch, -1.0, 0.080, 0.088, 0.060), Finish::Black, 1.4, g);
    b.lump("engine side cover", casting(&[[0.612, 0.270], [0.608, 0.420], [0.68, 0.475], [0.90, 0.500], [0.930, 0.400], [0.890, 0.300], [0.78, 0.245], [0.68, 0.235]], -0.086, -0.116, 0.010, 0.003), Finish::Alloy, 2.6, g);
    b.inner("engine cover bolts", hexes(&ring(c, 1.0, 0.081, 0.126, 8), x, 0.0045).with(&hexes(&ring(clutch, -1.0, 0.073, 0.145, 6), -x, 0.0040)), Finish::Steel, 0.2, g);
    b.lump("engine oil filter", turned(at(0.700, 0.050, 0.212), at(-0.2, 0.0, -1.0), &[[0.0, 0.0], [0.0, 0.034], [0.050, 0.036], [0.056, 0.030], [0.056, 0.0]], 40), Finish::Black, 0.6, g);
    // two cylinders, a right angle apart
    for (name, lean) in [("front", at(-1.0, 0.0, 0.14)), ("rear", at(0.14, 0.0, 1.0))] {
        let d = lean.normalize();
        let foot = c + d * 0.100;
        let mut rows = vec![[0.0, 1.0], [0.016, 1.0], [0.018, 0.0]];
        rows.extend(fins(0.020, 0.112, 8, 0.0030));
        b.lump(&format!("engine {name} cylinder"), column(foot, d, x, &rows, [0.056, 0.056, 2.3], [0.070, 0.070, 3.4]), Finish::Alloy, 6.0, g);
        let head = foot + d * 0.112;
        b.lump(&format!("engine {name} head"), column(head, d, x, &[[0.0, 1.0], [0.030, 1.0], [0.036, 0.8], [0.060, 0.75], [0.066, 1.0], [0.090, 1.0], [0.104, 0.7], [0.112, 0.0]], [0.045, 0.050, 3.0], [0.076, 0.094, 4.2]), Finish::Alloy, 6.6, g);
        // two round covers over the cam bearings on each side
        let q = d.cross(x);
        let mut lids = Mesh::default();
        for s in [1.0f32, -1.0] {
            for k in [0.045f32, -0.045] {
                lids.add(&turned(head + d * 0.074 + q * k + x * (s * 0.070), x * s, &[[0.0, 0.0], [0.0, 0.026], [0.008, 0.026], [0.011, 0.022], [0.011, 0.0]], 36));
            }
        }
        b.inner(&format!("engine {name} cam covers"), lids, Finish::Silver, 0.5, g);
        // belt cover, from the crank to the cams
        let p = |l: f32, k: f32| { let v = c + d * l + q * k; [-v.z, v.y] };
        b.lump(&format!("engine {name} belt cover"), casting(&[p(0.030, -0.052), p(0.030, 0.052), p(0.190, 0.050), p(0.265, 0.082), p(0.320, 0.070), p(0.332, 0.0), p(0.320, -0.070), p(0.265, -0.082), p(0.190, -0.050)], -0.084, -0.112, 0.010, 0.003), Finish::Black, 0.35, g);
        let plug = foot + d * 0.150 - x * 0.078;
        b.inner(&format!("engine {name} plug lead"), cable(&[plug + x * 0.02, plug - x * 0.020, plug - x * 0.030 + d * 0.05 + at(0.03, 0.0, 0.03), at(0.62, -0.06, 0.700)], 0.0038), Finish::Black, 0.1, g);
    }
    // throttle bodies and airbox in the crook of the L
    let mut bodies = Mesh::default();
    for (a, z) in [(at(0.585, 0.0, 0.520), at(0.560, 0.0, 0.645)), (at(0.665, 0.0, 0.590), at(0.625, 0.0, 0.655))] {
        bodies.add(&turned(a, z - a, &[[0.0, 0.0], [0.0, 0.029], [0.04, 0.030], [0.045, 0.034], [a.distance(z), 0.040], [a.distance(z), 0.0]], 36));
    }
    b.lump("engine throttle bodies", bodies, Finish::Alloy, 2.0, g);
}

pub(super) fn engine(b: &mut Bench) {
    motor(b);
    b.lump("airbox", casting(&[[0.445, 0.700], [0.440, 0.745], [0.900, 0.745], [0.905, 0.690], [0.840, 0.655], [0.560, 0.640]], -0.098, 0.098, 0.020, 0.0), Finish::Black, 2.6, "airbox");
    b.bolt("airbox", "frame rung three ~", at(0.62, 0.105, 0.640), 4.0);
    b.lump("battery", boxed(at(0.560, 0.160, 0.440), [0.022, 0.060, 0.055], 0.006), Finish::Black, 4.2, "battery");
    b.bolt_once("frame lower rail left", "battery", at(0.600, 0.150, 0.520), 6.0);
    // water, oil
    let core = |h: f32, tall: f32, wide: f32, u: f32| Mesh::grid(48, 12, move |a, v| {
        let y = (a * 2.0 - 1.0) * wide;
        at(u + 0.045 * (y / wide).powi(2), y, h + (v * 2.0 - 1.0) * tall)
    }).refine(0.02).thick(0.022);
    let r = outward(core(0.590, 0.080, 0.150, 0.330));
    let slats = (0..22).fold(Mesh::default(), |mut m, i| { let h = 0.516 + 0.0068 * i as f32; m.add(&cable(&(0..=8).map(|k| { let y = (k as f32 / 4.0 - 1.0) * 0.146; at(0.3185 + 0.045 * (y / 0.15).powi(2), y, h) }).collect::<Vec<_>>(), 0.0010)); m });
    b.lump("radiator", r.with(&boxed(at(0.375, 0.160, 0.590), [0.012, 0.084, 0.018], 0.005)).with(&boxed(at(0.375, -0.160, 0.590), [0.012, 0.084, 0.018], 0.005)), Finish::Black, 3.4, "radiator");
    b.inner("radiator fins", slats, Finish::Alloy, 0.3, "radiator");
    b.lump("oil cooler", outward(core(0.300, 0.034, 0.110, 0.360)), Finish::Black, 1.2, "oil cooler");
    b.bolt("frame lower rail ~", "radiator", at(0.385, 0.098, 0.650), 6.0);
    b.bolt_once("engine crankcase", "oil cooler", at(0.585, 0.0, 0.300), 6.0);
    b.rides("radiator hoses", pipe(&[at(0.385, 0.158, 0.525), at(0.470, 0.150, 0.470), at(0.600, 0.120, 0.330), at(0.660, 0.095, 0.290)], 0.0135).with(&pipe(&[at(0.385, -0.150, 0.650), at(0.46, -0.110, 0.620), at(0.55, -0.06, 0.560)], 0.0135)), Finish::Rubber, 0.5, "engine crankcase");
    b.bolt("frame post ~", "engine crankcase", at(0.950, 0.115, 0.440), 40.0);
    b.bolt("frame rung four ~", "engine rear cylinder", at(0.680, 0.110, 0.560), 34.0);
    b.bolt_once("engine crankcase", "swing arm axle", at(PIVOT[0], 0.0, PIVOT[1]), 50.0);
}

/// Two header pipes meet under the engine, part again and climb to two silencers under the seat.
fn exhaust(b: &mut Bench) {
    let steel = tube_steel();
    b.sheet("exhaust front pipe", pipe(&[at(0.420, 0.0, 0.355), at(0.415, 0.0, 0.270), at(0.470, 0.010, 0.190), at(0.620, 0.025, 0.170), at(0.860, 0.020, 0.170), at(0.985, 0.0, 0.200)], 0.0225), Finish::Steel, 1.2, 1.7, &steel);
    b.sheet("exhaust rear pipe", pipe(&[at(0.835, 0.0, 0.630), at(0.905, -0.030, 0.580), at(0.900, -0.118, 0.480), at(0.985, -0.110, 0.330), at(1.000, -0.030, 0.215)], 0.0215), Finish::Steel, 1.2, 1.5, &steel);
    b.lump("exhaust collector", casting(&[[0.960, 0.165], [0.955, 0.235], [1.020, 0.262], [1.062, 0.250], [1.060, 0.190], [1.020, 0.160]], -0.105, 0.105, 0.022, 0.0), Finish::Steel, 1.8, "exhaust collector");
    let up = [at(1.040, 0.085, 0.215), at(1.074, 0.120, 0.300), at(1.040, 0.150, 0.420), at(1.010, 0.156, 0.530), at(1.052, 0.142, 0.625), at(1.160, 0.112, 0.680), at(1.300, 0.100, 0.722)];
    b.sheet("exhaust riser ~", pipe(&up, 0.0230), Finish::Steel, 1.2, 1.5, &steel);
    let (a, z) = (at(1.265, 0.098, 0.712), at(1.655, 0.092, 0.850));
    let d = (z - a).normalize();
    let l = a.distance(z);
    let o = |k: f32| [0.050 * k, 0.058 * k, 2.4];
    b.lump("silencer ~", column(a, d, Vec3::X, &[[0.0, 0.0], [0.004, 0.50], [0.030, 0.90], [0.034, 1.0], [l - 0.034, 1.0], [l - 0.030, 0.94], [l - 0.004, 0.66], [l, 0.56]], [0.024, 0.024, 2.0], o(1.0)), Finish::Black, 2.4, "silencer ~");
    let band = |s: f32| column(a + d * s, d, Vec3::X, &[[-0.001, 0.0], [0.0, 1.0], [0.018, 1.0], [0.019, 0.0]], o(1.0), o(1.025));
    b.inner("silencer bands ~", band(0.036).with(&band(l - 0.054)), Finish::Alloy, 0.2, "silencer ~");
    b.inner("silencer tip ~", hollow(&[z - d * 0.012, z + d * 0.012, z + d * 0.040], 0.0260), Finish::Chrome, 0.2, "silencer ~");
    b.bolt_once("exhaust front pipe", "engine front head", at(0.420, 0.0, 0.350), 9.0);
    b.bolt_once("exhaust rear pipe", "engine rear head", at(0.835, 0.0, 0.625), 9.0);
    b.bolt_once("exhaust front pipe", "exhaust collector", at(0.980, 0.0, 0.200), 9.0);
    b.bolt_once("exhaust rear pipe", "exhaust collector", at(1.000, -0.030, 0.215), 9.0);
    b.bolt("exhaust riser ~", "exhaust collector", up[0], 9.0);
    b.bolt("exhaust riser ~", "silencer ~", a, 9.0);
    b.bolt("seat frame ~", "silencer ~", at(1.42, 0.075, 0.820), 9.0);
    b.rides("exhaust springs", [at(0.955, -0.045, 0.240), at(0.955, 0.045, 0.205)].iter().fold(Mesh::default(), |m, p| m.with(&crate::kit::coil(*p, *p + at(0.045, 0.0, 0.012), 0.0045, 0.0011, 9.0))), Finish::Steel, 0.02, "exhaust front pipe");
}

fn body(b: &mut Bench) {
    let x = Vec3::X;
    let shell = plastic();
    // fairing sides, with the big vent and the slot under it
    let side = panel(&[[0.100, 0.712], [0.120, 0.752], [0.380, 0.742], [0.590, 0.708], [0.829, 0.560], [0.797, 0.449], [0.790, 0.370], [0.855, 0.317], [0.972, 0.252], [0.935, 0.185], [0.660, 0.150], [0.362, 0.127], [0.342, 0.317], [0.285, 0.449], [0.195, 0.590]], flank, 0.0025);
    let vent = [Vec2::new(0.535, 0.682), Vec2::new(0.400, 0.668), Vec2::new(0.462, 0.578), Vec2::new(0.632, 0.606)];
    let slot = [Vec2::new(0.700, 0.545), Vec2::new(0.600, 0.560), Vec2::new(0.500, 0.532), Vec2::new(0.540, 0.520), Vec2::new(0.620, 0.532)];
    let side = side.drop(|p| polygon(Vec2::new(-p.z, p.y), &vent, 0.010)).drop(|p| polygon(Vec2::new(-p.z, p.y), &slot, 0.004));
    b.sheet("fairing side ~", side, Finish::Paint, 2.5, 1.7, &shell);
    b.rides("fairing duct ~", panel(&[[0.660, 0.612], [0.540, 0.700], [0.380, 0.690], [0.445, 0.560]], |u, h| flank(u, h) - 0.016 - 0.070 * ease(0.60, 0.42, u), 0.002), Finish::Black, 0.15, "fairing side ~");
    let screws = [[0.150, 0.735], [0.390, 0.722], [0.780, 0.560], [0.760, 0.330], [0.900, 0.230], [0.400, 0.170], [0.375, 0.330]];
    b.rides("fairing screws ~", screws.iter().fold(Mesh::default(), |m, p| m.with(&turned(at(p[0], flank(p[0], p[1]), p[1]), x, &[[0.0, 0.0], [0.0, 0.0075], [0.0022, 0.0062], [0.0026, 0.0]], 18))), Finish::Steel, 0.02, "fairing side ~");
    b.bolt("fairing side ~", "frame lower rail ~", at(0.530, 0.165, 0.605), 2.5);
    b.bolt("fairing side ~", "engine crankcase", at(0.760, 0.135, 0.330), 2.5);
    b.bolt("fairing side ~", "radiator", at(0.370, 0.170, 0.600), 2.5);
    b.weld("fairing side left", "fairing side right", 0.19, 0.10, 0.6);
    // cowl: a bow round the lamps
    let (ha, hz) = (0.690, 0.982);
    let skin = |out: f32| Mesh::grid(70, 90, move |t, s| {
        let h = ha + (hz - ha) * t;
        let y = s * 2.0 - 1.0;
        let p = cowl(h, y.abs());
        let e = 1e-3;
        let (p1, p2) = (cowl(h + e, y.abs()), cowl(h, (y.abs() + e).min(1.0)));
        let n = (p1 - p).cross(p2 - p).normalize_or_zero();
        let n = if n.z < 0.0 { -n } else { n };
        let q = p + n * out;
        Vec3::new(if y == 0.0 { 0.0 } else { q.x * y.signum() }, q.y, q.z)
    });
    let lamp = |p: Vec3| {
        let y = p.x.abs();
        let v = [Vec2::new(0.012, 0.752), Vec2::new(0.012, 0.806), Vec2::new(0.080, 0.822), Vec2::new(0.150, 0.838), Vec2::new(0.156, 0.812), Vec2::new(0.090, 0.768)];
        // only the front, not the flanks
        polygon(Vec2::new(y, p.y), &v, 0.004)
    };
    b.sheet("cowl", outward(skin(0.0).drop(lamp).thick(0.0025)), Finish::Paint, 2.5, 1.9, &shell);
    b.rides("cowl lamp glass", outward(skin(-0.0015).keep(|p| lamp(p) - 0.004).thick(0.003)), Finish::LampGlass, 0.5, "cowl");
    let mut bowls = Mesh::default();
    let mut box_ = Mesh::default();
    for s in [1.0f32, -1.0] {
        for (y, h, r) in [(0.046f32, 0.788f32, 0.030f32), (0.108, 0.806, 0.026)] {
            let c = cowl(h, (y / 0.20f32).asin() / (PI * 0.5)) * Vec3::new(0.0, 1.0, 1.0) + Vec3::new(s * y, 0.0, -0.022);
            bowls.add(&turned(c, Vec3::NEG_Z, &[[-0.004, r], [0.012, 0.94 * r], [0.030, 0.70 * r], [0.040, 0.34 * r], [0.042, 0.0]], 40)).add(&turned(c - Vec3::Z * 0.036, Vec3::Z, &[[0.0, 0.007], [0.018, 0.008], [0.026, 0.005], [0.028, 0.0]], 16));
        }
        box_.add(&boxed(at(0.105, s * 0.082, 0.795), [0.074, 0.040, 0.030], 0.012));
    }
    b.rides("cowl lamp bowls", bowls, Finish::Chrome, 0.4, "cowl");
    b.rides("cowl lamp box", box_, Finish::Black, 1.0, "cowl");
    let pane = Mesh::grid(40, 70, |t, s| {
        let h = 0.976 + 0.114 * t;
        let y = s * 2.0 - 1.0;
        let p = cowl(h, y.abs());
        Vec3::new(if y == 0.0 { 0.0 } else { p.x * y.signum() }, p.y, p.z)
    });
    b.sheet("windscreen", outward(pane.thick(0.0025)), Finish::Glass, 2.5, 0.5, &shell);
    b.weld("windscreen", "cowl", 0.05, 0.05, 0.4);
    b.weld("cowl", "fairing side ~", 0.07, 0.06, 0.8);
    let mut stay = Tubes::new(Finish::Black, tube_steel());
    stay.put(b, "cowl stay ~", &[at(0.275, 0.022, 0.845), at(0.215, 0.050, 0.868), at(0.180, 0.120, 0.900)], 0.0060, 1.2);
    b.bolt("cowl stay ~", "head tube", at(0.285, 0.026, 0.845), 8.0);
    b.bolt("cowl stay ~", "cowl", at(0.180, 0.150, 0.900), 3.0);
    // clocks
    let look = at(0.75, 0.0, 0.66).normalize();
    let mut faces = Mesh::default();
    let mut cans = Mesh::default();
    let mut rings = Mesh::default();
    for (y, r) in [(0.004f32, 0.040f32), (0.088, 0.036), (-0.076, 0.030)] {
        let c = at(0.208, y, 0.935);
        cans.add(&turned(c, -look, &[[0.0, r], [0.034, 0.96 * r], [0.042, 0.8 * r], [0.042, 0.0]], 48));
        rings.add(&turned(c, look, &[[-0.004, 1.02 * r], [0.002, 1.06 * r], [0.005, 1.02 * r], [0.004, 0.94 * r], [0.0, 0.94 * r]], 48));
        faces.add(&turned(c, look, &[[-0.002, 0.95 * r], [0.0, 0.94 * r], [0.0002, 0.0]], 48));
    }
    b.rides("clock cans", cans, Finish::Black, 0.8, "cowl stay left");
    b.rides("clock rings", rings, Finish::Black, 0.05, "cowl stay left");
    b.rides("clock faces", faces, Finish::Dial, 0.05, "cowl stay left");
    // mirrors, each with a turn lamp in its shell
    let m = |c: [f32; 3]| at(c[0], c[1], c[2]);
    b.rides("mirror arm ~", Mesh::sweep(&path(&[m([0.180, 0.168, 0.935]), m([0.165, 0.215, 0.955]), m([0.170, 0.262, 0.975])], 0.006), &ellipse(0.008, 0.016, 18), true, false, |_| Vec3::Y, |_| 1.0), Finish::Paint, 0.12, "cowl");
    b.rides("mirror shell ~", pod(&[[0.110, 0.290, 0.985, 0.004, 0.004, 0.004, 2.0], [0.125, 0.290, 0.985, 0.036, 0.022, 0.022, 2.4], [0.160, 0.290, 0.988, 0.058, 0.034, 0.032, 2.8], [0.196, 0.290, 0.990, 0.062, 0.037, 0.035, 3.0]], 30, 48), Finish::Paint, 0.25, "cowl");
    b.rides("mirror glass ~", pod(&[[0.1965, 0.290, 0.990, 0.057, 0.033, 0.031, 3.0], [0.1985, 0.290, 0.990, 0.056, 0.032, 0.030, 3.0]], 4, 48), Finish::Mirror, 0.05, "cowl");
    b.rides("mirror lamp ~", pod(&[[0.114, 0.300, 0.978, 0.030, 0.011, 0.011, 2.4], [0.128, 0.300, 0.978, 0.040, 0.013, 0.013, 2.4], [0.150, 0.302, 0.978, 0.051, 0.016, 0.016, 2.4]], 16, 40), Finish::AmberLens, 0.04, "cowl");
    // tank
    let tank = pod(&[[0.378, 0.0, 0.800, 0.020, 0.024, 0.030, 2.0], [0.405, 0.0, 0.800, 0.082, 0.062, 0.046, 2.4], [0.480, 0.0, 0.790, 0.142, 0.112, 0.046, 2.8], [0.590, 0.0, 0.784, 0.160, 0.147, 0.042, 3.0], [0.720, 0.0, 0.780, 0.154, 0.165, 0.040, 3.0], [0.822, 0.0, 0.778, 0.118, 0.158, 0.038, 2.9], [0.885, 0.0, 0.776, 0.094, 0.108, 0.036, 2.7], [0.918, 0.0, 0.770, 0.072, 0.036, 0.030, 2.4], [0.926, 0.0, 0.766, 0.030, 0.010, 0.012, 2.0]], 100, 96)
        .map(|p| {
            // hollowed for the knees
            let k = ease(0.54, 0.80, -p.z) * ease(0.900, 0.855, p.y) * ease(0.755, 0.79, p.y);
            Vec3::new(p.x * (1.0 - 0.24 * k), p.y, p.z)
        });
    b.sheet("tank", tank, Finish::Paint, 1.0, 16.5, &crate::kit::metal(1.9e8, 3.2e8, 0.35));
    b.rides("tank cap", turned(at(0.590, 0.0, 0.928), at(-0.06, 0.0, 1.0), &[[0.0, 0.0], [0.0, 0.050], [0.004, 0.049], [0.006, 0.040], [0.006, 0.030], [0.008, 0.028], [0.008, 0.0]], 48).with(&hexes(&(0..6).map(|i| { let (s, c) = (i as f32 / 6.0 * TAU).sin_cos(); at(0.590 + 0.043 * s, 0.043 * c, 0.9335 - 0.0026 * s) }).collect::<Vec<_>>(), Vec3::Y, 0.0025)), Finish::Silver, 0.3, "tank");
    b.bolt("tank", "frame rail ~", at(0.440, 0.100, 0.770), 8.0);
    b.bolt_once("tank", "frame cross tube", at(0.900, 0.0, 0.735), 8.0);
    b.rides("side cover ~", panel(&[[0.600, 0.712], [0.640, 0.742], [0.925, 0.738], [0.935, 0.690], [0.800, 0.590], [0.740, 0.622]], |u, _| 0.146 - 0.020 * ease(0.80, 0.93, u), 0.0025), Finish::Black, 0.25, "airbox");
    // tail and seat
    let tail = pod(&[[0.930, 0.0, 0.722, 0.070, 0.012, 0.012, 2.4], [0.960, 0.0, 0.722, 0.112, 0.030, 0.040, 3.0], [1.060, 0.0, 0.745, 0.134, 0.030, 0.042, 3.4], [1.150, 0.0, 0.775, 0.136, 0.034, 0.048, 3.6], [1.205, 0.0, 0.800, 0.134, 0.070, 0.058, 3.4], [1.262, 0.0, 0.830, 0.132, 0.118, 0.068, 3.0], [1.400, 0.0, 0.872, 0.122, 0.096, 0.062, 2.8], [1.560, 0.0, 0.918, 0.098, 0.052, 0.052, 2.7], [1.640, 0.0, 0.930, 0.070, 0.020, 0.040, 2.6], [1.655, 0.0, 0.926, 0.052, 0.008, 0.026, 2.4]], 110, 80)
        // open underneath, where the silencers lie
        .drop(|p| { let u = -p.z; let low = glide(&[[0.93, 0.70], [1.06, 0.712], [1.25, 0.772], [1.45, 0.832], [1.66, 0.900]], u); (p.y - low).max(0.955 - u).clamp(-0.02, 0.02) });
    b.sheet("tail", outward(tail.thick(0.0025)), Finish::Paint, 2.5, 2.2, &shell);
    b.bolt("tail", "seat frame ~", at(1.200, 0.110, 0.755), 3.0);
    b.bolt("tail", "seat frame ~", at(1.430, 0.085, 0.850), 3.0);
    b.bolt("tail", "frame post ~", at(0.975, 0.115, 0.700), 3.0);
    let pad = pod(&[[0.912, 0.0, 0.748, 0.030, 0.008, 0.010, 2.2], [0.940, 0.0, 0.752, 0.096, 0.018, 0.018, 2.8], [1.030, 0.0, 0.770, 0.130, 0.022, 0.022, 3.4], [1.130, 0.0, 0.794, 0.132, 0.022, 0.024, 3.4], [1.180, 0.0, 0.822, 0.122, 0.028, 0.030, 3.0], [1.212, 0.0, 0.862, 0.104, 0.034, 0.034, 2.6], [1.236, 0.0, 0.900, 0.070, 0.020, 0.030, 2.4], [1.246, 0.0, 0.915, 0.020, 0.006, 0.010, 2.0]], 70, 64);
    b.sheet("seat", pad, Finish::Black, 4.0, 1.4, &shell);
    b.weld("seat", "tail", 0.05, 0.12, 0.8);
    b.rides("tail lamp", pod(&[[1.600, 0.0, 0.908, 0.046, 0.013, 0.015, 3.4], [1.640, 0.0, 0.908, 0.046, 0.013, 0.015, 3.4], [1.654, 0.0, 0.908, 0.043, 0.012, 0.014, 3.0]], 8, 48), Finish::RedLens, 0.15, "tail");
    let plate = |m: Mesh| m.moved(at(1.605, 0.0, 0.800));
    b.rides("number plate holder", plate(boxed(Vec3::ZERO, [0.060, 0.075, 0.003], 0.002).turned(bevy_math::Quat::from_rotation_x(-0.42))).with(&Mesh::sweep(&[at(1.52, 0.0, 0.852), at(1.590, 0.0, 0.850), at(1.603, 0.0, 0.800)], &ellipse(0.045, 0.004, 14), true, false, |_| Vec3::Y, |_| 1.0)), Finish::Black, 0.3, "tail");
    super::moto::blinker(b, "rear blinker", at(1.622, 0.110, 0.842), at(1.0, 0.0, 0.0), 0.019, Finish::Black, "tail");
    b.rides("rear blinker stalk ~", rod(at(1.612, 0.050, 0.835), at(1.612, 0.112, 0.842), 0.0055), Finish::Black, 0.03, "tail");
    // pegs with their plates, pedals, stand
    let base = at(1.090, 0.142, 0.400);
    b.rides("foot peg ~", peg(base, 0.092, 0.0105).with(&casting(&[[0.955, 0.440], [0.950, 0.390], [1.075, 0.382], [1.115, 0.395], [1.105, 0.425], [1.040, 0.450]], 0.136, 0.146, 0.003, 0.0)), Finish::Silver, 0.45, "frame post ~");
    b.rides("heel plate ~", casting(&[[1.050, 0.440], [1.120, 0.436], [1.135, 0.500], [1.085, 0.545], [1.045, 0.510]], 0.140, 0.143, 0.001, 0.0), Finish::Silver, 0.10, "frame post ~");
    let pedal = |y: f32| Mesh::sweep(&path(&[at(1.075, y, 0.385), at(1.000, y * 1.06, 0.372), at(0.925, y * 1.08, 0.392)], 0.006), &ellipse(0.0045, 0.0085, 14), true, false, |_| Vec3::Y, |_| 1.0).with(&if y > 0.0 { peg(at(0.925, y * 1.05, 0.392), 0.034, 0.0070) } else { peg(at(0.925, -y * 1.05, 0.392), 0.034, 0.0070).mirrored() });
    b.rides("shift pedal", pedal(0.158), Finish::Silver, 0.2, "frame post left");
    b.rides("brake pedal", pedal(-0.158), Finish::Silver, 0.2, "frame post right");
    b.rides("side stand", rod(at(0.840, 0.085, 0.225), at(1.060, 0.145, 0.190), 0.0095).with(&boxed(at(1.062, 0.150, 0.190), [0.018, 0.004, 0.022], 0.002)), Finish::Black, 0.6, "engine crankcase");
}
