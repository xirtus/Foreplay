// SPDX-License-Identifier: MPL-2.0
//! Cheviot: a big American cruiser of 1948. Side valves, a fork of two girders, a rear axle on
//! sliding posts, a sprung leather saddle, and mudguards that come down over the wheels.

use super::kit::{Fit, Guard, Head, Laced, Tread, Tubes, Tyre, cable, casting, chain, column, fins, headlamp, hex, hexes, hollow, laced, lace, pod, sprocket, pitch_r, tube_steel};
use super::moto::{Hands, bars, panel};
use super::{Cycle, Stand, Ways};
use crate::kit::{Bench, Car, Drives, Finish, Piece, Trim, at, boxed, coil, ellipse, metal, rod, turned};
use crate::rig::Fix;
use crate::shape::{Mesh, ease, path};
use bevy_math::Vec3;
use std::f32::consts::{PI, TAU};

const HEAD: Head = Head::new(29.5, 0.156, 0.024);
const BASE: f32 = 1.540;
const TYRE: Tyre = Tyre { r: 0.333, wide: 0.130, bead: 0.2050, sag: 0.006, tread: Tread::Ribs };
const PITCH: f32 = 0.015_875;
const CRANK: [f32; 2] = [0.735, 0.262];

pub const CYCLE: Cycle = Cycle {
    car: Car {
        name: "cheviot",
        trim: Trim { paint: [0.012, 0.130, 0.135], second: [0.80, 0.74, 0.58], metal: 0.0, seats: [0.150, 0.060, 0.022], carpet: [0.02; 3] },
        weighs: 249.0,
        drives: Drives { low: false, top_speed: 38.0, to_sixty: 9.0, grip: 0.8, front_drive: 0.0, redline_rpm: 4500.0, drag_area: 0.62, spring: 18_000.0 },
        make,
    },
    fit: Fit {
        seat: Vec3::new(0.0, 0.735, -1.080),
        grip: Vec3::new(0.369, 0.953, -0.678),
        peg: Vec3::new(0.225, 0.222, -0.800),
        head: Vec3::new(0.0, 0.80, -0.2966),
        up: Vec3::new(0.0, 0.870_356, -0.492_424),
        cranks: None,
        springs: [0.050, 0.045],
    },
    ways: Ways { stand: Stand::Side, dirt: false, turns: None, fixed: false },
};

fn make() -> (Vec<Piece>, Vec<Fix>) {
    let mut b = Bench::default();
    let x = Vec3::X;
    let (front, rear) = (at(0.0, 0.0, TYRE.hub()), at(BASE, 0.0, TYRE.hub()));
    let mut t = Tubes::new(Finish::Black, tube_steel());
    t.put(&mut b, "head tube", &[HEAD.axis(0.700), HEAD.axis(0.870)], 0.0310, 4.5);
    t.put(&mut b, "frame spine", &[HEAD.axis(0.820), at(0.560, 0.0, 0.725), at(0.900, 0.0, 0.610)], 0.0175, 2.8);
    t.put(&mut b, "frame rail ~", &[HEAD.axis(0.715) + x * 0.018, at(0.410, 0.050, 0.500), at(0.465, 0.086, 0.240), at(0.530, 0.094, 0.165), at(0.700, 0.096, 0.148), at(1.100, 0.100, 0.152), at(1.360, 0.118, 0.160), at(1.512, 0.128, 0.165)], 0.0160, 2.8);
    t.put(&mut b, "frame upper stay ~", &[at(0.900, 0.010, 0.610), at(1.050, 0.070, 0.575), at(1.260, 0.116, 0.480), at(1.420, 0.128, 0.432), at(1.512, 0.128, 0.425)], 0.0150, 2.6);
    t.put(&mut b, "frame post", &[at(0.900, 0.0, 0.610), at(0.960, 0.0, 0.158)], 0.0165, 2.8);
    t.put(&mut b, "frame cross tube", &[at(0.960, -0.098, 0.156), at(0.960, 0.098, 0.156)], 0.0145, 2.6);
    // the posts the rear axle slides on
    t.put(&mut b, "frame slide post ~", &[at(BASE, 0.128, 0.140), at(BASE, 0.128, 0.470)], 0.0135, 6.0);
    t.braze(&mut b, 34.0);
    b.weld("frame slide post ~", "frame rail ~", 0.05, 0.02, 24.0);
    b.weld("frame slide post ~", "frame upper stay ~", 0.05, 0.02, 24.0);
    let post = at(BASE, 0.128, 0.140);
    b.rides("rear spring shrouds ~", turned(post, Vec3::Y, &[[0.0, 0.0], [0.0, 0.020], [0.010, 0.031], [0.085, 0.031], [0.088, 0.027], [0.090, 0.0]], 36).with(&turned(post + Vec3::Y * 0.236, Vec3::Y, &[[0.0, 0.0], [0.002, 0.027], [0.005, 0.031], [0.085, 0.031], [0.094, 0.020], [0.096, 0.0]], 36)), Finish::Chrome, 0.9, "frame slide post ~");
    b.rides("rear springs ~", coil(post + Vec3::Y * 0.085, post + Vec3::Y * 0.240, 0.023, 0.0042, 9.0), Finish::Steel, 0.9, "frame slide post ~");
    b.rides("rear axle lugs ~", turned(at(BASE, 0.128, TYRE.hub() - 0.024), Vec3::Y, &[[0.0, 0.0], [0.0, 0.026], [0.048, 0.026], [0.048, 0.0]], 32).with(&rod(at(BASE, 0.110, TYRE.hub()), at(BASE, 0.165, TYRE.hub()), 0.020)), Finish::Black, 0.8, "frame slide post ~");
    b.stage = 1;
    engine(&mut b);
    b.stage = 2;
    girder(&mut b, front);
    b.stage = 3;
    let w = |rim_in| Laced { tyre: TYRE, rim: [0.0470, 0.024], spokes: 40, wire: 0.0022, flange: 0.074, out: [0.040, 0.040], cross: 0.45, rim_in, wire_in: Finish::Steel, kg: [8.4, 4.4, 1.2], strong: 7.0e8 };
    let (wf, wr) = (w(Finish::Chrome), w(Finish::Chrome));
    laced(&mut b, "front", front, &wf);
    laced(&mut b, "rear", rear, &wr);
    for (end, c) in [("front", front), ("rear", rear)] {
        b.lump(&format!("{end} wheel hub"), turned(c - x * 0.064, x, &[[0.0, 0.0], [0.0, 0.034], [0.012, 0.038], [0.022, 0.080], [0.027, 0.080], [0.030, 0.042], [0.098, 0.042], [0.101, 0.082], [0.106, 0.090], [0.112, 0.096], [0.132, 0.094], [0.138, 0.080], [0.140, 0.0]], 72), Finish::Black, 6.4, &format!("{end} wheel hub"));
        lace(&mut b, end, c, w_ref(&wf, &wr, end), 16.0);
        b.inner(&format!("{end} axle"), rod(c - x * 0.165, c + x * 0.165, 0.0100).with(&hex(c + x * if end == "front" { 0.104 } else { 0.166 }, x, 0.013)).with(&hex(c - x * if end == "front" { 0.104 } else { 0.166 }, -x, 0.013)), Finish::Steel, 0.9, &format!("{end} wheel hub"));
    }
    b.bolt("frame slide post ~", "rear wheel hub", rear + x * 0.110, 55.0);
    let line = 0.084;
    b.inner("rear sprocket", sprocket(38, PITCH, 0.070, 0.007, 0).moved(rear + x * line), Finish::Steel, 1.0, "rear wheel hub");
    let gear = at(1.040, line, 0.270);
    b.inner("gearbox sprocket", sprocket(23, PITCH, 0.0, 0.007, 0).moved(gear), Finish::Steel, 0.5, "engine");
    b.inner("chain", chain(&[[BASE, rear.y, pitch_r(38, PITCH)], [-gear.z, gear.y, pitch_r(23, PITCH)]], line, PITCH, 0.0095), Finish::Steel, 2.0, "rear wheel hub");
    bodywork(&mut b, front, rear);
    b.done()
}

fn w_ref<'a>(f: &'a Laced, r: &'a Laced, end: &str) -> &'a Laced {
    if end == "front" { f } else { r }
}

/// Two girders, joined to the head by links above and below, with two springs between.
fn girder(b: &mut Bench, front: Vec3) {
    let x = Vec3::X;
    let up = HEAD.up();
    let steel = tube_steel();
    let mut t = Tubes::new(Finish::Black, steel.clone());
    let leg = |h: f32, y: f32, out: f32| HEAD.leg(h, y) + HEAD.ahead() * out;
    t.shaped(b, "fork girder ~", &[front + x * 0.092 + at(0.010, 0.0, 0.016), leg(0.520, 0.096, 0.026), leg(0.700, 0.092, 0.036), leg(0.905, 0.080, 0.036)], [0.0125, 0.0225], 3.2);
    t.put(b, "fork brace", &[leg(0.720, -0.090, 0.036), leg(0.720, 0.090, 0.036)], 0.0110, 2.6);
    t.braze(b, 26.0);
    for (name, h) in [("stem lower yoke", 0.705f32), ("stem upper yoke", 0.868)] {
        let (p, q) = (HEAD.axis(h), leg(h, 0.082, 0.034));
        let mut m = turned(p - up * 0.022, up, &[[0.0, 0.0], [0.0, 0.034], [0.003, 0.036], [0.041, 0.036], [0.044, 0.034], [0.044, 0.0]], 40);
        for s in [1.0f32, -1.0] {
            let q = Vec3::new(q.x * s, q.y, q.z);
            m.add(&Mesh::sweep(&path(&[p + x * (0.030 * s), p.lerp(q, 0.6) + x * (0.016 * s), q], 0.006), &ellipse(0.009, 0.017, 16), true, false, |_| up, |_| 1.0));
            m.add(&hex(q + x * (0.012 * s), x * s, 0.010));
        }
        b.lump(name, m, Finish::Black, 2.0, "stem");
        b.bolt("fork girder ~", name, q, 45.0);
        b.bolt_once("head tube", name, p, 60.0);
    }
    b.lump("stem", rod(HEAD.axis(0.690), HEAD.axis(0.915), 0.0150).with(&turned(HEAD.axis(0.900), up, &[[0.0, 0.0], [0.0, 0.040], [0.008, 0.042], [0.014, 0.034], [0.018, 0.012], [0.024, 0.0]], 40)), Finish::Chrome, 1.4, "stem");
    let (lo, hi) = (leg(0.735, 0.034, 0.052), leg(0.920, 0.034, 0.046));
    b.rides("fork springs ~", coil(lo + up * 0.02, hi - up * 0.055, 0.0200, 0.0040, 8.0).with(&rod(lo, hi, 0.0085)), Finish::Steel, 0.8, "fork brace");
    b.rides("fork spring cans ~", turned(hi - up * 0.075, up, &[[0.0, 0.0], [0.0, 0.0255], [0.066, 0.0260], [0.076, 0.020], [0.080, 0.0]], 32), Finish::Chrome, 0.4, "fork brace");
    b.bolt("fork girder ~", "front wheel hub", front + x * 0.080 + at(0.008, 0.0, 0.012), 55.0);
    b.rides("fork foot ~", turned(front + x * 0.084, x, &[[0.0, 0.0], [0.0, 0.025], [0.020, 0.025], [0.020, 0.0]], 32), Finish::Black, 0.4, "fork girder ~");
    let clamp = HEAD.axis(0.925) + at(0.0, 0.0, 0.020);
    let g = |y: f32, h: f32, u: f32| at(-clamp.z + u, y, clamp.y + h);
    bars(b, &[g(0.060, 0.0, 0.0), g(0.100, 0.014, 0.004), g(0.180, 0.072, 0.040), g(0.270, 0.082, 0.110), g(0.340, 0.040, 0.225), g(0.388, -0.012, 0.370)], 0.0127, 2.6, Finish::Chrome, &steel, "stem");
    b.lump("stem bar clamp", boxed(clamp, [0.030, 0.020, 0.020], 0.008), Finish::Chrome, 0.5, "stem");
    let hands = Hands { inner: g(0.350, 0.029, 0.250), outer: g(0.389, -0.014, 0.374), ahead: at(-0.35, 0.75, -0.20).normalize(), r: 0.0170, long: 0.140, finish: Finish::Chrome, fluid: [false, false], switches: false };
    hands.build(b, "handlebar ~");
    b.rides("bar cables", cable(&[g(-0.330, 0.045, 0.200), g(-0.200, 0.050, 0.030), g(-0.080, -0.030, 0.010), at(0.400, -0.045, 0.760), at(0.600, 0.050, 0.600), at(0.700, 0.080, 0.500)], 0.0035).with(&cable(&[g(0.330, 0.045, 0.200), g(0.200, 0.050, 0.030), g(0.100, -0.050, -0.030), leg(0.600, 0.104, 0.050), front + at(0.020, 0.105, 0.120)], 0.0035)), Finish::Black, 0.25, "handlebar middle");
    headlamp(b, at(0.118, 0.0, 0.850), at(-1.0, 0.0, -0.03).normalize(), 0.0920, Finish::Chrome, "stem upper yoke");
    b.rides("headlamp bracket", rod(at(0.165, -0.060, 0.800), leg(0.800, -0.070, 0.040), 0.0080).with(&rod(at(0.165, 0.060, 0.800), leg(0.800, 0.070, 0.040), 0.0080)).with(&rod(at(0.165, -0.060, 0.800), at(0.165, 0.060, 0.800), 0.0080)), Finish::Chrome, 0.4, "stem upper yoke");
    b.rides("fork horn", turned(at(0.080, 0.0, 0.705), at(-1.0, 0.0, 0.0), &[[-0.050, 0.0], [-0.048, 0.030], [-0.020, 0.034], [-0.012, 0.050], [0.0, 0.054], [0.004, 0.050], [0.002, 0.044], [-0.004, 0.030], [-0.002, 0.012], [0.004, 0.0]], 48), Finish::Chrome, 0.8, "fork brace");
}

fn bodywork(b: &mut Bench, front: Vec3, rear: Vec3) {
    let x = Vec3::X;
    let steel = metal(1.9e8, 3.2e8, 0.35);
    b.stage = 4;
    // mudguards down over the wheels, with a band of the main colour round the crown
    let f = Guard { hub: front, from: 24.0, to: 206.0, rows: &[[24.0, 0.352, 0.066, 0.338], [36.0, 0.358, 0.080, 0.3185], [60.0, 0.362, 0.088, 0.262], [90.0, 0.366, 0.090, 0.185], [120.0, 0.370, 0.090, 0.130], [150.0, 0.384, 0.090, 0.130], [180.0, 0.412, 0.088, 0.210], [206.0, 0.444, 0.080, 0.330]], crown: 0.034 };
    let low = |p: Vec3| 0.150 - p.y;
    b.sheet("front mudguard", f.mesh().keep(low).thick(0.0014), Finish::Paint, 1.4, 5.6, &steel);
    b.rides("front mudguard sides", f.sides(0.058).keep(low), Finish::Second, 0.1, "front mudguard");
    b.bolt("front mudguard", "fork girder ~", HEAD.leg(0.520, 0.094) + HEAD.ahead() * 0.026, 7.0);
    b.bolt("front mudguard", "fork girder ~", HEAD.leg(0.430, 0.094) + HEAD.ahead() * 0.020, 7.0);
    b.rides("front mudguard lamp", pod(&[[-0.190, 0.0, 0.668, 0.006, 0.006, 0.006, 2.0], [-0.175, 0.0, 0.672, 0.026, 0.024, 0.020, 2.2], [-0.120, 0.0, 0.690, 0.030, 0.026, 0.026, 2.2], [-0.030, 0.0, 0.700, 0.018, 0.014, 0.020, 2.0], [0.040, 0.0, 0.700, 0.004, 0.004, 0.008, 2.0]], 40, 36), Finish::Chrome, 0.4, "front mudguard");
    let r = Guard { hub: rear, from: 14.0, to: 172.0, rows: &[[14.0, 0.360, 0.084, 0.070], [50.0, 0.364, 0.090, 0.070], [90.0, 0.368, 0.092, 0.070], [130.0, 0.366, 0.090, 0.070], [172.0, 0.366, 0.082, 0.070]], crown: 0.036 };
    let low = |p: Vec3| 0.392 - p.y;
    b.sheet("rear mudguard", r.mesh().keep(low).thick(0.0014), Finish::Paint, 1.4, 6.4, &steel);
    b.rides("rear mudguard sides", r.sides(0.058).keep(low), Finish::Second, 0.1, "rear mudguard");
    b.bolt("rear mudguard", "frame upper stay ~", at(1.330, 0.092, 0.450), 9.0);
    b.bolt("rear mudguard", "frame slide post ~", at(BASE, 0.110, 0.440), 9.0);
    let rail = [at(1.330, 0.060, 0.680), at(1.360, 0.066, 0.724), at(1.440, 0.070, 0.738), at(1.660, 0.070, 0.734), at(1.735, 0.066, 0.704), at(1.752, 0.062, 0.650)];
    b.rides("rear rack ~", cable(&rail, 0.0060).with(&rod(at(1.440, 0.0, 0.737), at(1.440, 0.070, 0.737), 0.0048)).with(&rod(at(1.560, 0.0, 0.738), at(1.560, 0.070, 0.737), 0.0048)).with(&rod(at(1.660, 0.0, 0.734), at(1.660, 0.070, 0.734), 0.0048)), Finish::Chrome, 0.5, "rear mudguard");
    b.rides("tail lamp", turned(at(1.900, 0.0, 0.520), at(1.0, 0.0, 0.10), &[[-0.070, 0.0], [-0.062, 0.014], [-0.030, 0.028], [0.0, 0.032], [0.005, 0.033], [0.007, 0.029]], 40), Finish::Chrome, 0.3, "rear mudguard");
    b.rides("tail lamp lens", turned(at(1.900, 0.0, 0.520), at(1.0, 0.0, 0.10), &[[0.004, 0.029], [0.012, 0.026], [0.018, 0.016], [0.020, 0.0]], 40), Finish::RedLens, 0.05, "rear mudguard");
    b.rides("number plate", boxed(at(1.912, 0.0, 0.612), [0.090, 0.052, 0.0015], 0.001).with(&rod(at(1.900, 0.0, 0.530), at(1.909, 0.0, 0.640), 0.0060)).with(&rod(at(1.840, 0.0, 0.545), at(1.905, 0.0, 0.590), 0.0060)), Finish::Black, 0.2, "rear mudguard");
    // tank: two halves over the spine, a dash with the clock between
    let rows = [[0.372, 0.0, 0.730, 0.020, 0.024, 0.024, 2.0], [0.395, 0.0, 0.732, 0.076, 0.066, 0.066, 2.3], [0.460, 0.0, 0.728, 0.122, 0.098, 0.096, 2.6], [0.560, 0.0, 0.718, 0.132, 0.092, 0.090, 2.7], [0.700, 0.0, 0.690, 0.118, 0.062, 0.062, 2.5], [0.830, 0.0, 0.660, 0.086, 0.034, 0.032, 2.3], [0.920, 0.0, 0.638, 0.046, 0.016, 0.014, 2.1], [0.940, 0.0, 0.634, 0.014, 0.005, 0.005, 2.0]];
    let tank = pod(&rows, 100, 96);
    b.sheet("tank", tank.clone(), Finish::Paint, 1.1, 17.0, &steel);
    let flash = |p: Vec3| { let u = -p.z; let m = 0.742 - 0.245 * (u - 0.45); ((p.y - m).abs() - 0.040 * ease(0.90, 0.46, u) * ease(0.392, 0.425, u)).max(0.03 - p.x.abs()) };
    b.rides("tank panels", tank.offset(0.0009).keep(|p| flash(p).clamp(-0.02, 0.02)), Finish::Second, 0.05, "tank");
    b.rides("tank caps", [1.0f32, -1.0].iter().fold(Mesh::default(), |m, s| m.with(&turned(at(0.500, 0.078 * s, 0.800), at(0.10, 0.25 * s, 1.0), &[[0.0, 0.0], [0.0, 0.030], [0.010, 0.032], [0.015, 0.026], [0.017, 0.0]], 40))), Finish::Chrome, 0.4, "tank");
    let dash = at(0.560, 0.0, 0.812);
    let n = at(0.20, 0.0, 1.0).normalize();
    b.rides("dash", pod(&[[0.440, 0.0, 0.812, 0.010, 0.006, 0.020, 2.0], [0.470, 0.0, 0.814, 0.036, 0.014, 0.024, 2.3], [0.560, 0.0, 0.802, 0.056, 0.016, 0.026, 2.4], [0.660, 0.0, 0.764, 0.040, 0.014, 0.026, 2.3], [0.760, 0.0, 0.722, 0.010, 0.006, 0.016, 2.0]], 50, 48), Finish::Chrome, 0.7, "tank");
    b.rides("clock ring", turned(dash, n, &[[-0.004, 0.042], [0.005, 0.043], [0.009, 0.040], [0.009, 0.037], [0.005, 0.036]], 56), Finish::Chrome, 0.1, "tank");
    b.rides("clock face", turned(dash, n, &[[0.004, 0.037], [0.005, 0.036], [0.0052, 0.0]], 56), Finish::Dial, 0.3, "tank");
    b.bolt("tank", "frame spine", at(0.480, 0.0, 0.740), 12.0);
    b.bolt("tank", "frame spine", at(0.840, 0.0, 0.632), 12.0);
    // the hand change on the right, foot clutch on the left
    b.rides("shift lever", Mesh::sweep(&path(&[at(0.690, -0.150, 0.300), at(0.660, -0.152, 0.520), at(0.655, -0.158, 0.740), at(0.668, -0.176, 0.830)], 0.008), &ellipse(0.0050, 0.0080, 14), true, false, |_| Vec3::X, |t| 1.2 - 0.35 * t).with(&crate::kit::blob(Vec3::splat(0.0190)).moved(at(0.670, -0.178, 0.846))), Finish::Black, 0.7, "tank");
    // saddle on its own post, with springs and a skirt
    let hide = super::kit::plastic();
    let seat = pod(&[[0.775, 0.0, 0.708, 0.014, 0.006, 0.008, 2.0], [0.795, 0.0, 0.713, 0.042, 0.014, 0.018, 2.4], [0.890, 0.0, 0.714, 0.070, 0.016, 0.026, 2.6], [0.990, 0.0, 0.708, 0.118, 0.018, 0.032, 2.8], [1.090, 0.0, 0.716, 0.168, 0.020, 0.036, 2.9], [1.180, 0.0, 0.752, 0.178, 0.022, 0.044, 2.8], [1.232, 0.0, 0.800, 0.150, 0.020, 0.044, 2.6], [1.250, 0.0, 0.820, 0.070, 0.008, 0.020, 2.3]], 90, 72)
        // dished for the rider
        .map(|p| { let u = -p.z; p + Vec3::Y * (0.028 * ease(0.03, 0.17, p.x.abs()) * ease(0.96, 1.08, u) - 0.010 * ease(0.99, 1.09, u) * ease(1.22, 1.14, u)) });
    b.sheet("saddle", seat, Finish::Leather, 4.0, 4.2, &hide);
    b.rides("saddle skirt ~", panel(&[[0.985, 0.712], [1.100, 0.740], [1.225, 0.800], [1.275, 0.745], [1.255, 0.640], [1.170, 0.585], [1.080, 0.610], [1.010, 0.660]], |u, h| 0.108 + 0.082 * ease(0.96, 1.12, u) - 0.055 * ease(1.16, 1.30, u) + 0.020 * ease(0.74, 0.62, h), 0.004), Finish::Leather, 0.5, "saddle");
    let studs: Vec<Vec3> = (0..11).map(|i| { let a = i as f32 / 10.0; let u = 1.02 + 0.215 * a; at(u, 0.119 + 0.082 * ease(0.96, 1.12, u) - 0.055 * ease(1.16, 1.30, u), 0.664 - 0.052 * (a * PI).sin() + 0.030 * a) }).collect();
    b.rides("saddle studs ~", studs.iter().fold(Mesh::default(), |m, p| m.with(&turned(*p, x, &[[-0.004, 0.0070], [0.0, 0.0070], [0.003, 0.0045], [0.004, 0.0]], 14))), Finish::Chrome, 0.05, "saddle");
    b.rides("saddle springs ~", coil(at(1.150, 0.095, 0.585), at(1.165, 0.105, 0.712), 0.024, 0.0042, 6.0).with(&rod(at(1.060, 0.060, 0.580), at(1.180, 0.100, 0.584), 0.0085)), Finish::Chrome, 0.8, "saddle");
    b.lump("seat post", rod(at(0.915, 0.0, 0.560), at(0.902, 0.0, 0.690), 0.0125).with(&boxed(at(0.900, 0.0, 0.692), [0.032, 0.008, 0.050], 0.004)), Finish::Black, 1.0, "seat post");
    b.bolt_once("frame post", "seat post", at(0.910, 0.0, 0.590), 22.0);
    b.bolt_once("saddle", "seat post", at(0.900, 0.0, 0.698), 10.0);
    b.bolt("saddle", "frame upper stay ~", at(1.080, 0.080, 0.660), 7.0);
    // boards for the feet
    let board = |s: f32| {
        let c = at(0.790, 0.220 * s, 0.205);
        let mut m = boxed(c, [0.056, 0.004, 0.145], 0.003);
        for i in 0..9 {
            m.add(&boxed(c + Vec3::new(-0.044 + 0.011 * i as f32, 0.006, 0.0), [0.0035, 0.003, 0.132], 0.002));
        }
        m
    };
    b.rides("foot board ~", board(1.0), Finish::Rubber, 1.6, "frame rail ~");
    b.rides("foot board arms ~", rod(at(0.690, 0.096, 0.170), at(0.690, 0.250, 0.196), 0.0085).with(&rod(at(0.890, 0.098, 0.170), at(0.890, 0.250, 0.196), 0.0085)), Finish::Black, 0.7, "frame rail ~");
    b.rides("brake pedal", Mesh::sweep(&path(&[at(0.700, -0.150, 0.185), at(0.620, -0.200, 0.215), at(0.575, -0.215, 0.275)], 0.006), &ellipse(0.0055, 0.0100, 14), true, false, |_| Vec3::X, |_| 1.0).with(&boxed(at(0.572, -0.222, 0.282), [0.034, 0.006, 0.026], 0.004)), Finish::Black, 0.6, "frame rail right");
    b.rides("clutch pedal", Mesh::sweep(&path(&[at(0.700, 0.150, 0.185), at(0.620, 0.200, 0.215), at(0.575, 0.215, 0.275)], 0.006), &ellipse(0.0055, 0.0100, 14), true, false, |_| Vec3::X, |_| 1.0).with(&boxed(at(0.572, 0.222, 0.282), [0.034, 0.006, 0.026], 0.004)), Finish::Black, 0.6, "frame rail left");
    // rail to keep the bike off the rider's legs, and the chain's cover
    let mut c = Tubes::new(Finish::Chrome, tube_steel());
    c.put(b, "crash bar ~", &[at(0.395, 0.050, 0.585), at(0.392, 0.170, 0.560), at(0.405, 0.268, 0.450), at(0.440, 0.262, 0.300), at(0.490, 0.110, 0.205)], 0.0125, 2.0);
    b.bolt("crash bar ~", "frame rail ~", at(0.395, 0.050, 0.570), 12.0);
    b.bolt("crash bar ~", "frame rail ~", at(0.485, 0.095, 0.205), 12.0);
    b.sheet("chain guard", panel(&[[1.000, 0.345], [1.010, 0.370], [1.250, 0.418], [1.480, 0.445], [1.500, 0.415], [1.360, 0.375], [1.200, 0.340], [1.080, 0.320]], |_, _| 0.106, 0.0014), Finish::Paint, 1.4, 0.6, &steel);
    b.bolt_once("chain guard", "frame upper stay left", at(1.400, 0.118, 0.425), 3.0);
    b.bolt_once("chain guard", "engine", at(1.040, 0.090, 0.350), 3.0);
    b.lump("tool box", pod(&[[1.075, -0.128, 0.330, 0.004, 0.040, 0.040, 3.0], [1.085, -0.130, 0.330, 0.030, 0.070, 0.070, 3.4], [1.200, -0.132, 0.335, 0.036, 0.082, 0.080, 3.6], [1.320, -0.132, 0.340, 0.030, 0.070, 0.066, 3.4], [1.330, -0.130, 0.340, 0.004, 0.040, 0.040, 3.0]], 24, 56), Finish::Paint, 2.4, "tool box");
    b.bolt_once("frame upper stay right", "tool box", at(1.220, -0.118, 0.430), 7.0);
}

/// Forty-two degrees between two iron barrels whose valves stand beside them, one casting with
/// the gearbox.
fn engine(b: &mut Bench) {
    let x = Vec3::X;
    let g = "engine";
    let c = at(CRANK[0], 0.0, CRANK[1]);
    let case: Vec<[f32; 2]> = (0..18).map(|i| { let a = (-20.0 + 220.0 * i as f32 / 17.0).to_radians(); [CRANK[0] + 0.128 * a.cos(), CRANK[1] - 0.105 * a.sin()] }).chain([[CRANK[0] - 0.100, CRANK[1] + 0.108], [CRANK[0] + 0.100, CRANK[1] + 0.108]]).collect();
    b.lump("engine crankcase", casting(&case, -0.066, 0.066, 0.016, 0.003), Finish::Alloy, 34.0, g);
    b.lump("engine", casting(&[[0.850, 0.180], [0.860, 0.330], [0.930, 0.368], [1.070, 0.362], [1.110, 0.310], [1.105, 0.210], [1.050, 0.170]], -0.092, 0.066, 0.018, 0.002), Finish::Alloy, 26.0, g);
    b.lump("engine gearbox lid", turned(at(0.985, -0.088, 0.268), -x, &[[0.0, 0.0], [0.0, 0.076], [0.016, 0.074], [0.026, 0.060], [0.030, 0.0]], 56), Finish::Alloy, 1.8, g);
    for (name, a) in [("front", -21.0f32), ("rear", 21.0)] {
        let (s, k) = a.to_radians().sin_cos();
        let d = at(s, 0.0, k);
        let q = d.cross(x);
        let foot = c + d * 0.108;
        let mut rows = vec![[0.0, 1.0], [0.012, 1.0], [0.014, 0.0]];
        rows.extend(fins(0.016, 0.150, 9, 0.0038));
        // the barrel, and the valve chest on its right
        let m = column(foot, d, x, &rows, [0.052, 0.052, 2.0], [0.076, 0.076, 2.6]).with(&column(foot - x * 0.058, d, x, &rows, [0.030, 0.044, 2.4], [0.050, 0.070, 3.0]));
        b.lump(&format!("engine {name} barrel"), m, Finish::Black, 12.0, g);
        let head = foot + d * 0.150;
        let mut rows = vec![[0.0, 0.7], [0.0, 1.0], [0.007, 1.0], [0.009, 0.4]];
        rows.extend(fins(0.010, 0.056, 4, 0.0042));
        b.lump(&format!("engine {name} head"), column(head - x * 0.024, d, x, &rows, [0.082, 0.056, 3.0], [0.108, 0.080, 3.2]), Finish::Alloy, 3.6, g);
        let studs: Vec<Vec3> = (0..10).map(|i| { let (p, r) = (i as f32 / 10.0 * TAU).sin_cos(); head - x * 0.024 + x * (0.090 * r.signum() * r.abs().powf(0.7)) + q * (0.062 * p.signum() * p.abs().powf(0.7)) + d * 0.044 }).collect();
        b.inner(&format!("engine {name} head nuts"), hexes(&studs, d, 0.0058), Finish::Steel, 0.2, g);
        let plug = head + d * 0.050 - x * 0.020;
        b.inner(&format!("engine {name} plug lead"), turned(plug, d, &[[0.0, 0.0], [0.0, 0.0105], [0.012, 0.0105], [0.014, 0.0075], [0.036, 0.0080], [0.040, 0.0]], 16).with(&cable(&[plug + d * 0.036, plug + d * 0.045 - x * 0.05, at(0.735, -0.110, 0.560), at(0.700, -0.112, 0.420)], 0.0040)), Finish::Black, 0.12, g);
        // covers over the valve springs
        let mut lids = Mesh::default();
        for k in [0.026f32, -0.026] {
            lids.add(&turned(foot - x * 0.088 + q * k - d * 0.018, d, &[[0.0, 0.0], [0.0, 0.0165], [0.048, 0.0165], [0.050, 0.0185], [0.058, 0.0185], [0.060, 0.0]], 24));
        }
        b.inner(&format!("engine {name} valve covers"), lids, Finish::Chrome, 0.4, g);
    }
    b.lump("engine cam cover", casting(&[[0.605, 0.250], [0.612, 0.330], [0.680, 0.372], [0.800, 0.372], [0.868, 0.330], [0.870, 0.245], [0.800, 0.190], [0.680, 0.186]], -0.062, -0.100, 0.012, 0.004), Finish::Alloy, 3.2, g);
    b.lump("engine magneto", turned(at(0.655, -0.095, 0.350), at(-0.05, -0.10, 1.0), &[[0.0, 0.0], [0.0, 0.025], [0.040, 0.025], [0.042, 0.037], [0.078, 0.037], [0.088, 0.028], [0.090, 0.0]], 36), Finish::Black, 1.6, g);
    b.inner("engine cover screws", hexes(&(0..9).map(|i| { let (s, k) = (i as f32 / 9.0 * TAU).sin_cos(); at(0.738 + 0.112 * k, -0.099, 0.280 + 0.076 * s) }).collect::<Vec<_>>(), -x, 0.0036), Finish::Steel, 0.06, g);
    b.lump("engine generator", turned(at(0.880, -0.080, 0.430), x, &[[0.0, 0.0], [0.0, 0.034], [0.004, 0.038], [0.160, 0.038], [0.166, 0.032], [0.166, 0.0]], 44), Finish::Black, 5.0, g);
    // carburettor and its horn on the left
    b.inner("engine manifold", rod(at(0.660, 0.020, 0.480), at(0.810, 0.020, 0.480), 0.0190).with(&rod(at(0.735, 0.020, 0.480), at(0.735, 0.110, 0.480), 0.0210)).with(&boxed(at(0.735, 0.105, 0.462), [0.024, 0.044, 0.026], 0.010)), Finish::Alloy, 2.0, g);
    b.lump("engine air cleaner", turned(at(0.735, 0.126, 0.480), x, &[[0.0, 0.0], [0.0, 0.062], [0.003, 0.068], [0.030, 0.068], [0.038, 0.060], [0.044, 0.030], [0.046, 0.0]], 64), Finish::Chrome, 0.8, g);
    // the first drive, in an alloy case on the left
    let mut ring = vec![];
    for (u, h, r, from) in [(CRANK[0], CRANK[1], 0.090f32, PI * 0.5), (0.985, 0.268, 0.108, -PI * 0.5)] {
        for i in 0..=12 {
            let a = from + PI * i as f32 / 12.0;
            ring.push([u + r * a.cos(), h + r * a.sin()]);
        }
    }
    b.lump("primary case", casting(&ring, 0.092, 0.142, 0.022, 0.006), Finish::Alloy, 7.5, g);
    let screws: Vec<Vec3> = ring.iter().step_by(2).map(|r| { let m = if r[0] < 0.86 { [CRANK[0], CRANK[1]] } else { [0.985, 0.268] }; at(m[0] + 0.90 * (r[0] - m[0]), 0.141, m[1] + 0.90 * (r[1] - m[1])) }).collect();
    b.inner("primary screws", hexes(&screws, x, 0.0038), Finish::Steel, 0.1, g);
    // kick starter and exhaust on the right
    let k = at(1.020, -0.122, 0.290);
    b.inner("engine kick starter", rod(k + x * 0.04, k - x * 0.014, 0.014).with(&Mesh::sweep(&path(&[k, at(1.100, -0.150, 0.375), at(1.185, -0.176, 0.460)], 0.008), &ellipse(0.0070, 0.0120, 14), true, false, |_| Vec3::X, |t| 1.15 - 0.3 * t)).with(&rod(at(1.185, -0.168, 0.460), at(1.186, -0.262, 0.460), 0.0065)), Finish::Chrome, 1.2, g);
    b.inner("engine kick rubber", turned(at(1.186, -0.188, 0.460), -x, &[[0.0, 0.0], [0.0, 0.016], [0.004, 0.018], [0.070, 0.018], [0.074, 0.016], [0.074, 0.0]], 24), Finish::Rubber, 0.2, g);
    let steel = tube_steel();
    b.sheet("exhaust front pipe", hollow(&[at(0.625, -0.100, 0.435), at(0.600, -0.140, 0.420), at(0.596, -0.162, 0.330), at(0.622, -0.160, 0.215), at(0.720, -0.152, 0.172), at(0.900, -0.152, 0.168)], 0.0205), Finish::Chrome, 1.5, 1.6, &steel);
    b.sheet("exhaust rear pipe", hollow(&[at(0.840, -0.100, 0.435), at(0.872, -0.140, 0.410), at(0.870, -0.158, 0.300), at(0.900, -0.154, 0.200), at(0.955, -0.152, 0.172)], 0.0205), Finish::Chrome, 1.5, 1.1, &steel);
    let (a, z) = (at(0.900, -0.152, 0.168), at(1.900, -0.184, 0.268));
    let d = (z - a).normalize();
    b.lump("silencer", column(a, d, x, &[[0.0, 0.0], [0.002, 0.32], [0.080, 0.42], [0.200, 0.96], [0.240, 1.0], [0.720, 1.0], [0.770, 0.93], [0.900, 0.50], [1.000, 0.42], [1.002, 0.0]], [0.0, 0.0, 2.0], [0.042, 0.042, 2.0]), Finish::Chrome, 5.0, "silencer");
    b.bolt_once("exhaust front pipe", "engine front barrel", at(0.625, -0.098, 0.435), 9.0);
    b.bolt_once("exhaust rear pipe", "engine rear barrel", at(0.840, -0.098, 0.435), 9.0);
    b.bolt_once("exhaust front pipe", "silencer", at(0.905, -0.152, 0.170), 9.0);
    b.bolt_once("exhaust rear pipe", "silencer", at(0.950, -0.152, 0.174), 9.0);
    b.bolt_once("frame slide post right", "silencer", at(BASE, -0.150, 0.210), 12.0);
    b.bolt("frame rail ~", "engine crankcase", at(0.640, 0.082, 0.175), 40.0);
    b.bolt("frame rail ~", "engine", at(1.060, 0.082, 0.175), 40.0);
    b.bolt_once("frame spine", "engine rear head", at(0.840, 0.0, 0.590), 18.0);
}
