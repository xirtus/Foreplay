// SPDX-License-Identifier: MPL-2.0
//! Barathea: the grandest American tourer of 1941. Four cylinders in line, a leaf spring over the
//! front wheel, mudguards with deep skirts, a fringed saddle with bags to match, and three lamps.

use super::{Cycle, Stand, Ways};
use super::kit::{Fit, Guard, Head, Laced, Tread, Tubes, Tyre, cable, casting, chain, column, fins, grip, headlamp, hex, hexes, hollow, lace, laced, lever, pitch_r, plastic, pod, sprocket, tube_steel};
use super::moto::{bars, mirror, panel};
use crate::kit::{Bench, Car, Drives, Finish, Piece, Trim, at, blob, boxed, coil, ellipse, metal, rod, turned};
use crate::rig::Fix;
use crate::shape::{Mesh, ease, path};
use bevy_math::Vec3;
use std::f32::consts::{PI, TAU};

const HEAD: Head = Head::new(29.5, 0.156, 0.024);
const BASE: f32 = 1.549;
const TYRE: Tyre = Tyre { r: 0.330, wide: 0.127, bead: 0.2050, sag: 0.006, tread: Tread::Ribs };
const PITCH: f32 = 0.015_875;
/// Where the four cylinders stand, front to back.
const HOLES: [f32; 4] = [0.560, 0.658, 0.762, 0.860];

pub const CYCLE: Cycle = Cycle {
    car: Car {
        name: "barathea",
        trim: Trim { paint: [0.80, 0.72, 0.53], second: [0.050, 0.110, 0.072], metal: 0.0, seats: [0.185, 0.072, 0.024], carpet: [0.02; 3] },
        weighs: 264.0,
        drives: Drives { low: false, top_speed: 42.5, to_sixty: 9.5, grip: 0.8, front_drive: 0.0, redline_rpm: 5000.0, drag_area: 0.65, spring: 18_000.0 },
        make,
    },
    fit: Fit {
        seat: Vec3::new(0.0, 0.735, -1.090),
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
    t.put(&mut b, "head tube", &[HEAD.axis(0.700), HEAD.axis(0.870)], 0.0320, 4.5);
    t.put(&mut b, "frame spine", &[HEAD.axis(0.820), at(0.560, 0.0, 0.730), at(0.905, 0.0, 0.632)], 0.0170, 2.8);
    t.put(&mut b, "frame rail ~", &[HEAD.axis(0.715) + x * 0.018, at(0.405, 0.050, 0.500), at(0.445, 0.090, 0.240), at(0.510, 0.112, 0.160), at(0.700, 0.114, 0.143), at(1.100, 0.110, 0.150), at(1.360, 0.120, 0.158), at(1.521, 0.128, 0.162)], 0.0160, 2.8);
    t.put(&mut b, "frame upper stay ~", &[at(0.905, 0.010, 0.632), at(1.050, 0.070, 0.590), at(1.260, 0.116, 0.490), at(1.420, 0.128, 0.436), at(1.521, 0.128, 0.425)], 0.0150, 2.6);
    t.put(&mut b, "frame post", &[at(0.905, 0.0, 0.632), at(0.960, 0.0, 0.400)], 0.0165, 2.8);
    t.put(&mut b, "frame cross tube", &[at(1.180, -0.112, 0.153), at(1.180, 0.112, 0.153)], 0.0145, 2.6);
    t.put(&mut b, "frame slide post ~", &[at(BASE, 0.128, 0.140), at(BASE, 0.128, 0.470)], 0.0135, 6.0);
    t.braze(&mut b, 34.0);
    b.weld("frame slide post ~", "frame rail ~", 0.05, 0.02, 24.0);
    b.weld("frame slide post ~", "frame upper stay ~", 0.05, 0.02, 24.0);
    let post = at(BASE, 0.128, 0.140);
    let bell = [[0.0, 0.0], [0.0, 0.018], [0.004, 0.024], [0.012, 0.031], [0.030, 0.032], [0.034, 0.0305], [0.038, 0.032], [0.090, 0.032], [0.094, 0.028], [0.096, 0.0]];
    b.rides("rear spring shrouds ~", turned(post, Vec3::Y, &bell, 40).with(&turned(post + Vec3::Y * 0.340, -Vec3::Y, &bell, 40)), Finish::Chrome, 1.0, "frame slide post ~");
    b.rides("rear springs ~", coil(post + Vec3::Y * 0.085, post + Vec3::Y * 0.250, 0.023, 0.0042, 9.0), Finish::Steel, 0.9, "frame slide post ~");
    b.rides("rear axle lugs ~", turned(at(BASE, 0.128, TYRE.hub() - 0.024), Vec3::Y, &[[0.0, 0.0], [0.0, 0.027], [0.048, 0.027], [0.048, 0.0]], 32).with(&rod(at(BASE, 0.110, TYRE.hub()), at(BASE, 0.165, TYRE.hub()), 0.020)), Finish::Black, 0.8, "frame slide post ~");
    b.stage = 1;
    engine(&mut b);
    left_side(&mut b);
    exhaust(&mut b);
    b.stage = 2;
    leaf_fork(&mut b, front);
    controls(&mut b, front);
    b.stage = 3;
    let w = Laced { tyre: TYRE, rim: [0.0470, 0.024], spokes: 40, wire: 0.0022, flange: 0.074, out: [0.040, 0.040], cross: 0.45, rim_in: Finish::Chrome, wire_in: Finish::Chrome, kg: [8.4, 4.4, 1.2], strong: 7.0e8 };
    for (end, c) in [("front", front), ("rear", rear)] {
        laced(&mut b, end, c, &w);
        let wall = TYRE.mesh().map(|p| p + x * (0.0009 * p.x.signum())).keep(|p| { let r = p.y.hypot(p.z); (0.238 - r).max(r - 0.291).clamp(-0.02, 0.02) });
        b.rides(&format!("{end} white wall"), wall.moved(c), Finish::White, 0.05, &format!("{end} tyre"));
        b.lump(&format!("{end} wheel hub"), turned(c - x * 0.064, x, &[[0.0, 0.0], [0.0, 0.034], [0.012, 0.038], [0.022, 0.080], [0.027, 0.080], [0.030, 0.042], [0.098, 0.042], [0.101, 0.082], [0.106, 0.096], [0.110, 0.102], [0.118, 0.102], [0.120, 0.096], [0.132, 0.092], [0.140, 0.060], [0.142, 0.0]], 80), Finish::Black, 6.8, &format!("{end} wheel hub"));
        lace(&mut b, end, c, &w, 16.0);
        b.rides(&format!("{end} hub ring"), turned(c + x * 0.0785, x, &[[-0.022, 0.044], [-0.010, 0.0435], [0.0, 0.046], [0.002, 0.030]], 60).with(&turned(c - x * 0.066, -x, &[[0.0, 0.036], [0.002, 0.040], [0.008, 0.038], [0.010, 0.020]], 60)), Finish::Chrome, 0.1, &format!("{end} wheel hub"));
        let far = if end == "front" { 0.112 } else { 0.166 };
        b.inner(&format!("{end} axle"), rod(c - x * far, c + x * far, 0.0100).with(&hex(c + x * far, x, 0.013)).with(&hex(c - x * far, -x, 0.013)), Finish::Chrome, 0.9, &format!("{end} wheel hub"));
    }
    b.bolt("frame slide post ~", "rear wheel hub", rear + x * 0.110, 55.0);
    let line = 0.084;
    b.inner("rear sprocket", sprocket(38, PITCH, 0.070, 0.007, 0).moved(rear + x * line), Finish::Steel, 1.0, "rear wheel hub");
    let gear = at(1.090, line, 0.262);
    b.inner("gearbox sprocket", sprocket(21, PITCH, 0.0, 0.007, 0).moved(gear), Finish::Steel, 0.5, "engine gearbox");
    b.inner("chain", chain(&[[BASE, rear.y, pitch_r(38, PITCH)], [-gear.z, gear.y, pitch_r(21, PITCH)]], line, PITCH, 0.0095), Finish::Steel, 2.0, "rear wheel hub");
    guards(&mut b, front, rear);
    tank(&mut b);
    saddle(&mut b);
    luggage(&mut b);
    boards(&mut b);
    b.done()
}

/// Two legs from the head to a rocker each side; the wheel hangs on the rockers' tails, and rods go
/// up from there to a stack of leaves reaching out over the mudguard.
fn leaf_fork(b: &mut Bench, front: Vec3) {
    let x = Vec3::X;
    let up = HEAD.up();
    let mut t = Tubes::new(Finish::Black, tube_steel());
    let pivot = at(-0.078, 0.100, 0.350);
    t.shaped(b, "fork leg ~", &[pivot, at(-0.052, 0.101, 0.420), at(0.060, 0.101, 0.560), at(0.185, 0.095, 0.690), HEAD.leg(0.800, 0.086), HEAD.leg(0.880, 0.080)], [0.0130, 0.0205], 3.2);
    t.put(b, "fork brace", &[at(0.150, -0.094, 0.732), at(0.150, 0.094, 0.732)], 0.0120, 2.8);
    b.weld("fork leg ~", "fork brace", 0.06, 0.02, 24.0);
    t.braze(b, 26.0);
    for (name, h) in [("stem lower yoke", 0.708f32), ("stem upper yoke", 0.876)] {
        let p = HEAD.axis(h);
        let mut m = turned(p - up * 0.022, up, &[[0.0, 0.0], [0.0, 0.035], [0.003, 0.038], [0.041, 0.038], [0.044, 0.035], [0.044, 0.0]], 44);
        for s in [1.0f32, -1.0] {
            let q = HEAD.leg(h, 0.086 * s);
            m.add(&Mesh::sweep(&path(&[p + x * (0.030 * s), p.lerp(q, 0.6), q], 0.006), &ellipse(0.010, 0.020, 18), true, false, |_| up, |_| 1.0));
            m.add(&turned(q - up * 0.020, up, &[[0.0, 0.0], [0.0, 0.026], [0.003, 0.028], [0.037, 0.028], [0.040, 0.026], [0.040, 0.0]], 32));
            m.add(&hex(q + x * (0.026 * s), x * s, 0.009));
        }
        b.lump(name, m, Finish::Black, 2.2, "stem");
        b.bolt("fork leg ~", name, HEAD.leg(h, 0.086), 45.0);
        b.bolt_once("head tube", name, p, 60.0);
    }
    b.lump("stem", rod(HEAD.axis(0.690), HEAD.axis(0.915), 0.0150).with(&turned(HEAD.axis(0.900), up, &[[0.0, 0.0], [0.0, 0.040], [0.008, 0.042], [0.014, 0.034], [0.018, 0.012], [0.024, 0.0]], 40)), Finish::Chrome, 1.4, "stem");
    // nine leaves, each shorter than the one above
    let leaf = |k: f32| at(0.190 - 0.205 * k, 0.0, 0.752 + 0.050 * k - 0.030 * k * k);
    for i in 0..9 {
        let end = 1.0 - 0.092 * i as f32;
        let line: Vec<Vec3> = (0..=24).map(|j| leaf(end * j as f32 / 24.0 - 0.10) - Vec3::Y * (0.0047 * i as f32)).collect();
        let m = Mesh::sweep(&line, &ellipse(0.0024, 0.0210, 16), true, false, |_| x, |_| 1.0);
        b.rides(&format!("fork leaf {i}"), m, if i == 0 { Finish::Chrome } else { Finish::Steel }, 0.35, "fork brace");
    }
    let clip = |k: f32, deep: f32| boxed(leaf(k) - Vec3::Y * deep, [0.0255, 0.004 + deep, 0.0075], 0.003);
    b.rides("fork leaf clamp", boxed(at(0.180, 0.0, 0.732), [0.034, 0.026, 0.030], 0.006).with(&clip(0.33, 0.013)).with(&clip(0.62, 0.008)).with(&hexes(&[at(0.165, 0.020, 0.758), at(0.165, -0.020, 0.758), at(0.196, 0.020, 0.758), at(0.196, -0.020, 0.758)], Vec3::Y, 0.0060)), Finish::Black, 1.0, "fork brace");
    let tip = leaf(0.90) - Vec3::Y * 0.004;
    b.rides("fork leaf eye", rod(tip - x * 0.108, tip + x * 0.108, 0.0095).with(&turned(tip - x * 0.024, x, &[[0.0, 0.0], [0.0, 0.015], [0.048, 0.015], [0.048, 0.0]], 28)), Finish::Chrome, 0.6, "fork brace");
    let foot = front + x * 0.108 + at(-0.010, 0.0, 0.032);
    let head = tip + x * 0.108;
    let d = (head - foot).normalize();
    let l = head.distance(foot);
    b.rides("fork rod ~", turned(foot, d, &[[-0.014, 0.0], [-0.012, 0.012], [0.012, 0.012], [0.016, 0.0075], [0.10 * l, 0.0070], [0.5 * l, 0.0085], [0.9 * l, 0.0070], [l - 0.016, 0.0075], [l - 0.012, 0.013], [l + 0.012, 0.013], [l + 0.016, 0.0]], 24).with(&hex(head + x * 0.004, x, 0.0085)).with(&hex(foot + x * 0.008, x, 0.0085)), Finish::Chrome, 0.6, "fork leg ~");
    // the rocker, with the axle in its tail
    let back = front + x * 0.100;
    let rock = Mesh::sweep(&path(&[pivot + at(-0.018, 0.0, 0.004), pivot, back.lerp(pivot, 0.5) - Vec3::Y * 0.004, back, back + at(0.022, 0.0, -0.004)], 0.006), &ellipse(0.0230, 0.0080, 22), true, false, |_| x, |t| 0.80 + 0.35 * t).with(&turned(pivot - x * 0.012, x, &[[0.0, 0.0], [0.0, 0.021], [0.024, 0.021], [0.026, 0.017], [0.026, 0.0]], 32)).with(&turned(back - x * 0.012, x, &[[0.0, 0.0], [0.0, 0.027], [0.022, 0.027], [0.024, 0.022], [0.024, 0.0]], 32));
    b.rides("fork rocker ~", rock.with(&hex(pivot + x * 0.014, x, 0.0095)), Finish::Black, 0.9, "fork leg ~");
    b.bolt("fork leg ~", "front wheel hub", front + x * 0.085 + at(-0.055, 0.0, 0.020), 55.0);
}

/// Wide bars, the three lamps, horn and mirrors.
fn controls(b: &mut Bench, front: Vec3) {
    let steel = tube_steel();
    let clamp = HEAD.axis(0.925) + at(0.0, 0.0, 0.020);
    let g = |y: f32, h: f32, u: f32| at(-clamp.z + u, y, clamp.y + h);
    bars(b, &[g(0.060, 0.0, 0.0), g(0.100, 0.014, 0.004), g(0.180, 0.072, 0.040), g(0.270, 0.082, 0.110), g(0.340, 0.040, 0.225), g(0.388, -0.012, 0.370)], 0.0127, 2.6, Finish::Chrome, &steel, "stem");
    b.lump("stem bar clamp", boxed(clamp, [0.034, 0.020, 0.020], 0.008).with(&hexes(&[clamp + at(-0.012, 0.022, 0.018), clamp + at(0.012, 0.022, 0.018), clamp + at(-0.012, -0.022, 0.018), clamp + at(0.012, -0.022, 0.018)], Vec3::Y, 0.0050)), Finish::Chrome, 0.6, "stem");
    let (a, z) = (g(0.350, 0.029, 0.250), g(0.389, -0.014, 0.374));
    let along = (z - a).normalize();
    b.rides("bar grip ~", grip(a, z, 0.0170), Finish::White, 0.10, "handlebar ~");
    let ahead = at(-0.35, 0.75, -0.20).normalize();
    let perch = a - along * 0.034 + ahead * 0.026;
    b.rides("bar lever ~", lever(perch, perch + along * 0.150 + ahead * 0.028, ahead, 0.0090).with(&turned(a - along * 0.044, along, &[[0.0, 0.0], [0.0, 0.0165], [0.002, 0.0185], [0.020, 0.0185], [0.022, 0.0165], [0.022, 0.0]], 28)).with(&rod(a - along * 0.034 + ahead * 0.012, perch, 0.0070)), Finish::Chrome, 0.27, "handlebar ~");
    b.rides("bar tassel ~", (0..9).fold(blob(Vec3::splat(0.0105)).moved(z + along * 0.010), |m, i| {
        let (s, k) = (i as f32 / 9.0 * TAU).sin_cos();
        let p = z + along * 0.016;
        m.with(&strap(&[p, p + along * 0.030 + Vec3::new(0.010 * k, -0.018, 0.010 * s), p + along * 0.040 + Vec3::new(0.018 * k, -0.150 - 0.012 * (i % 3) as f32, 0.018 * s)], 0.0035, 0.0012))
    }), Finish::Leather, 0.05, "handlebar ~");
    b.rides("bar cables", cable(&[g(-0.330, 0.045, 0.200), g(-0.200, 0.050, 0.030), g(-0.080, -0.030, 0.010), at(0.400, -0.045, 0.760), at(0.600, 0.040, 0.640), at(0.700, 0.080, 0.560)], 0.0035).with(&cable(&[g(0.330, 0.045, 0.200), g(0.200, 0.050, 0.030), g(0.110, -0.050, -0.030), HEAD.leg(0.600, 0.118), front + at(0.030, 0.118, 0.110)], 0.0035)), Finish::Black, 0.25, "handlebar middle");
    headlamp(b, at(0.090, 0.0, 0.868), at(-1.0, 0.0, -0.03).normalize(), 0.0980, Finish::Chrome, "stem upper yoke");
    // two lamps at its sides, on one bar
    let c = at(0.118, 0.176, 0.838);
    let d = at(-1.0, 0.06, -0.03).normalize();
    let r = 0.0600f32;
    b.rides("headlamp spot ~", turned(c, -d, &[[-0.004, r * 0.97], [0.004, r * 1.02], [0.30 * r, r], [0.70 * r, r * 0.86], [1.10 * r, r * 0.58], [1.36 * r, r * 0.24], [1.42 * r, 0.0]], 60).with(&turned(c, d, &[[-0.006, r * 0.99], [-0.004, r * 1.08], [0.006, r * 1.09], [0.012, r * 1.03], [0.013, r * 0.94], [0.007, r * 0.92]], 64)).with(&turned(c, -d, &[[-0.006, r * 0.94], [0.10 * r, r * 0.90], [0.40 * r, r * 0.62], [0.55 * r, r * 0.25], [0.57 * r, 0.0]], 48)), Finish::Chrome, 0.6, "stem upper yoke");
    b.rides("headlamp spot glass ~", turned(c, d, &[[0.004, r * 0.95], [0.010, r * 0.80], [0.015, r * 0.40], [0.016, 0.0]], 56).thick(0.002), Finish::LampGlass, 0.1, "stem upper yoke");
    let arm = [at(0.165, -0.176, 0.782), at(0.170, -0.100, 0.772), at(0.170, 0.0, 0.770), at(0.170, 0.100, 0.772), at(0.165, 0.176, 0.782)];
    b.rides("headlamp bar", Mesh::tube(&path(&arm, 0.008), 0.0085, 16).with(&rod(at(0.170, 0.0, 0.770), at(0.150, 0.0, 0.790), 0.0130)).with(&[1.0f32, -1.0].iter().fold(Mesh::default(), |m, s| m.with(&rod(at(0.165, 0.176 * s, 0.776), at(0.150, 0.176 * s, 0.802), 0.0110)).with(&rod(at(0.170, 0.080 * s, 0.772), HEAD.leg(0.790, 0.080 * s), 0.0080)))), Finish::Chrome, 0.9, "stem upper yoke");
    let n = at(-1.0, 0.0, -0.05);
    b.rides("fork horn", turned(at(0.050, 0.128, 0.735), n, &[[-0.075, 0.0], [-0.073, 0.026], [-0.040, 0.030], [-0.030, 0.018], [-0.015, 0.020], [0.0, 0.030], [0.012, 0.044], [0.016, 0.046], [0.017, 0.043], [0.004, 0.026], [-0.004, 0.008], [-0.004, 0.0]], 48).with(&rod(at(0.095, 0.128, 0.735), at(0.150, 0.094, 0.732), 0.0060)), Finish::Chrome, 0.7, "fork brace");
    mirror(b, "bar mirror left", &[g(0.300, 0.075, 0.140), g(0.325, 0.110, 0.115), g(0.345, 0.150, 0.110)], 0.0480, "handlebar left");
    mirror(b, "bar mirror right", &[g(-0.300, 0.075, 0.140), g(-0.325, 0.110, 0.115), g(-0.345, 0.150, 0.110)], 0.0480, "handlebar right");
}

/// A thin strip of hide.
fn strap(keys: &[Vec3], half: f32, thick: f32) -> Mesh {
    Mesh::sweep(&path(keys, 0.010), &ellipse(half, thick, 8), true, false, |_| Vec3::X, |_| 1.0)
}

fn guards(b: &mut Bench, front: Vec3, rear: Vec3) {
    let steel = metal(1.9e8, 3.2e8, 0.35);
    b.stage = 4;
    let f = Guard { hub: front, from: 14.0, to: 212.0, rows: &[[14.0, 0.356, 0.070, 0.280], [30.0, 0.359, 0.084, 0.235], [55.0, 0.363, 0.089, 0.150], [90.0, 0.367, 0.090, 0.110], [120.0, 0.371, 0.090, 0.110], [150.0, 0.384, 0.090, 0.130], [180.0, 0.408, 0.088, 0.170], [212.0, 0.440, 0.080, 0.280]], crown: 0.036 };
    // the hem: level ahead of the axle, arched over it, then sweeping low behind
    let low = |p: Vec3| { let u = -p.z; 0.345 + 0.050 * (-(u / 0.075).powi(2)).exp() - 0.215 * ease(0.070, 0.300, u) - p.y };
    b.sheet("front mudguard", f.mesh().keep(low).thick(0.0014), Finish::Paint, 1.4, 7.0, &steel);
    b.rides("front mudguard sides", f.strip(0.074, 9.0, 0.0014).keep(low), Finish::Second, 0.1, "front mudguard");
    b.rides("front mudguard trim", f.strip(0.065, 0.075, 0.0034).keep(low), Finish::Chrome, 0.3, "front mudguard");
    b.bolt("front mudguard", "fork leg ~", at(0.060, 0.092, 0.560), 7.0);
    b.bolt("front mudguard", "fork leg ~", at(-0.040, 0.092, 0.430), 7.0);
    b.rides("front mudguard lamp", pod(&[[-0.235, 0.0, 0.630, 0.006, 0.006, 0.006, 2.0], [-0.215, 0.0, 0.640, 0.025, 0.024, 0.022, 2.2], [-0.150, 0.0, 0.672, 0.031, 0.030, 0.026, 2.2], [-0.050, 0.0, 0.694, 0.017, 0.018, 0.020, 2.0], [0.040, 0.0, 0.697, 0.004, 0.004, 0.008, 2.0]], 44, 40), Finish::Chrome, 0.4, "front mudguard");
    b.rides("front mudguard lamp glass", turned(at(-0.226, 0.0, 0.638), at(-1.0, 0.0, -0.25), &[[0.0, 0.0215], [0.008, 0.019], [0.014, 0.010], [0.016, 0.0]], 36), Finish::LampGlass, 0.05, "front mudguard");
    bumper(b, "front mudguard", front, 24.0, 0.3575);
    let r = Guard { hub: rear, from: 8.0, to: 178.0, rows: &[[8.0, 0.362, 0.084, 0.080], [50.0, 0.366, 0.090, 0.080], [90.0, 0.369, 0.092, 0.080], [130.0, 0.370, 0.091, 0.080], [160.0, 0.378, 0.088, 0.080], [178.0, 0.394, 0.082, 0.120]], crown: 0.036 };
    let low = |p: Vec3| { let u = -p.z - BASE; 0.392 - 0.075 * ease(0.050, 0.280, u) - p.y };
    b.sheet("rear mudguard", r.mesh().keep(low).thick(0.0014), Finish::Paint, 1.4, 7.4, &steel);
    b.rides("rear mudguard sides", r.strip(0.074, 9.0, 0.0014).keep(low), Finish::Second, 0.1, "rear mudguard");
    b.rides("rear mudguard trim", r.strip(0.065, 0.075, 0.0034).keep(low), Finish::Chrome, 0.3, "rear mudguard");
    b.bolt("rear mudguard", "frame upper stay ~", at(1.330, 0.092, 0.460), 9.0);
    b.bolt("rear mudguard", "frame slide post ~", at(BASE, 0.110, 0.440), 9.0);
    bumper(b, "rear mudguard", rear, 166.0, 0.3830);
    // rack
    let rail = [at(1.325, 0.074, 0.680), at(1.350, 0.082, 0.728), at(1.430, 0.088, 0.744), at(1.680, 0.088, 0.742), at(1.765, 0.082, 0.712), at(1.785, 0.074, 0.640)];
    let mut rack = Mesh::tube(&path(&rail, 0.008), 0.0070, 16);
    for i in 0..6 {
        let u = 1.425 + 0.052 * i as f32;
        rack.add(&boxed(at(u, 0.043, 0.746), [0.044, 0.0022, 0.0100], 0.0015));
    }
    b.rides("rear rack ~", rack, Finish::Chrome, 0.9, "rear mudguard");
    let (c, d) = (at(1.905, 0.0, 0.540), at(1.0, 0.0, 0.06));
    b.rides("tail lamp", turned(c, d, &[[-0.110, 0.0], [-0.100, 0.012], [-0.060, 0.027], [-0.010, 0.036], [0.004, 0.038], [0.008, 0.038], [0.010, 0.033]], 48), Finish::Chrome, 0.35, "rear mudguard");
    b.rides("tail lamp lens", turned(c, d, &[[0.006, 0.0335], [0.016, 0.030], [0.022, 0.018], [0.024, 0.0]], 48), Finish::RedLens, 0.05, "rear mudguard");
    b.rides("number plate", boxed(at(1.918, 0.0, 0.640), [0.092, 0.054, 0.0015], 0.001).with(&rod(at(1.905, 0.0, 0.560), at(1.915, 0.0, 0.670), 0.0060)), Finish::Black, 0.2, "rear mudguard");
    b.rides("number plate rim", cable(&[at(1.920, -0.093, 0.586), at(1.920, -0.093, 0.690), at(1.920, 0.093, 0.690), at(1.920, 0.093, 0.586), at(1.920, -0.093, 0.586)], 0.0028), Finish::Chrome, 0.1, "rear mudguard");
}

/// A chrome bar round the tip of a mudguard, on two short legs.
fn bumper(b: &mut Bench, on: &str, hub: Vec3, deg: f32, r: f32) {
    let out = if deg < 90.0 { -1.0 } else { 1.0 };
    let (s, k) = deg.to_radians().sin_cos();
    let c = hub + Vec3::new(0.0, r * s, r * k) + at(0.016 * out, 0.0, 0.0);
    let l = |y: f32, back: f32| c + at(-back * out, y, 0.0);
    b.rides(&format!("{on} bumper"), Mesh::tube(&path(&[l(-0.098, 0.125), l(-0.097, 0.060), l(-0.070, 0.006), l(0.0, -0.006), l(0.070, 0.006), l(0.097, 0.060), l(0.098, 0.125)], 0.006), 0.0065, 16), Finish::Chrome, 0.35, on);
}

fn tank(b: &mut Bench) {
    let steel = metal(1.9e8, 3.2e8, 0.35);
    let rows = [[0.352, 0.0, 0.742, 0.020, 0.022, 0.024, 2.0], [0.375, 0.0, 0.744, 0.080, 0.064, 0.060, 2.3], [0.440, 0.0, 0.740, 0.130, 0.100, 0.094, 2.6], [0.545, 0.0, 0.732, 0.146, 0.100, 0.096, 2.7], [0.690, 0.0, 0.712, 0.134, 0.076, 0.082, 2.6], [0.820, 0.0, 0.690, 0.104, 0.046, 0.064, 2.4], [0.930, 0.0, 0.670, 0.058, 0.022, 0.034, 2.2], [0.965, 0.0, 0.664, 0.014, 0.006, 0.010, 2.0]];
    let tank = pod(&rows, 110, 100);
    b.sheet("tank", tank.clone(), Finish::Paint, 1.1, 17.0, &steel);
    // a flash of the second colour along each side, narrowing to the saddle, in a chrome line
    let flash = |p: Vec3, more: f32| { let u = -p.z; let m = 0.736 - 0.155 * (u - 0.45); ((p.y - m).abs() - more - 0.046 * ease(0.94, 0.42, u) * ease(0.366, 0.420, u)).max(0.03 - p.x.abs()) };
    b.rides("tank panels", tank.clone().offset(0.0010).keep(|p| flash(p, 0.0).clamp(-0.02, 0.02)), Finish::Second, 0.05, "tank");
    b.rides("tank line", pod(&rows, 260, 240).offset(0.0018).keep(|p| flash(p, 0.0040).max(-flash(p, -0.0005)).clamp(-0.02, 0.02)), Finish::Chrome, 0.05, "tank");
    b.rides("tank seam", tank.offset(0.0022).keep(|p| (p.x.abs() - 0.0045).max(0.700 - p.y).clamp(-0.02, 0.02)), Finish::Chrome, 0.05, "tank");
    b.rides("tank caps", [1.0f32, -1.0].iter().fold(Mesh::default(), |m, s| m.with(&turned(at(0.475, 0.086 * s, 0.812), at(-0.05, 0.28 * s, 1.0), &[[0.0, 0.0], [0.0, 0.033], [0.004, 0.034], [0.010, 0.032], [0.012, 0.026], [0.016, 0.024], [0.019, 0.010], [0.020, 0.0]], 44))), Finish::Chrome, 0.4, "tank");
    let dash = at(0.575, 0.0, 0.838);
    let n = at(0.24, 0.0, 1.0).normalize();
    b.rides("dash", pod(&[[0.405, 0.0, 0.822, 0.010, 0.008, 0.024, 2.0], [0.440, 0.0, 0.826, 0.040, 0.016, 0.030, 2.3], [0.575, 0.0, 0.818, 0.063, 0.020, 0.030, 2.4], [0.700, 0.0, 0.780, 0.044, 0.016, 0.028, 2.3], [0.820, 0.0, 0.732, 0.010, 0.006, 0.018, 2.0]], 60, 56), Finish::Chrome, 0.9, "tank");
    b.rides("clock ring", turned(dash, n, &[[-0.006, 0.047], [0.006, 0.048], [0.011, 0.045], [0.011, 0.041], [0.006, 0.040]], 60), Finish::Chrome, 0.1, "tank");
    b.rides("clock face", turned(dash, n, &[[0.005, 0.042], [0.006, 0.040], [0.0062, 0.0]], 60), Finish::Dial, 0.3, "tank");
    b.rides("clock hand", rod(dash + n * 0.0085, dash + n * 0.0085 + at(-0.022, 0.018, 0.005), 0.0011).with(&turned(dash + n * 0.006, n, &[[0.0, 0.0], [0.0, 0.004], [0.004, 0.003], [0.004, 0.0]], 16)), Finish::Red, 0.01, "tank");
    let small = at(0.480, 0.0, 0.842);
    b.rides("dash ammeter", turned(small, Vec3::Y, &[[-0.004, 0.022], [0.003, 0.023], [0.006, 0.020], [0.006, 0.018], [0.003, 0.017]], 40).with(&turned(at(0.668, 0.0, 0.806), n, &[[-0.004, 0.0], [-0.002, 0.016], [0.004, 0.015], [0.006, 0.010], [0.014, 0.009], [0.016, 0.0]], 28)), Finish::Chrome, 0.1, "tank");
    b.rides("dash ammeter face", turned(small, Vec3::Y, &[[0.003, 0.0185], [0.0035, 0.0]], 40), Finish::Dial, 0.05, "tank");
    b.bolt("tank", "frame spine", at(0.480, 0.0, 0.745), 12.0);
    b.bolt("tank", "frame spine", at(0.840, 0.0, 0.650), 12.0);
    // the hand change on the left, in its gate, with a ball
    b.rides("shift lever", Mesh::sweep(&path(&[at(0.900, 0.128, 0.300), at(0.800, 0.158, 0.480), at(0.735, 0.166, 0.640), at(0.715, 0.180, 0.760)], 0.008), &ellipse(0.0050, 0.0080, 14), true, false, |_| Vec3::X, |t| 1.2 - 0.35 * t), Finish::Chrome, 0.6, "tank");
    b.rides("shift ball", blob(Vec3::splat(0.0205)).moved(at(0.712, 0.182, 0.778)), Finish::White, 0.1, "tank");
}

fn saddle(b: &mut Bench) {
    let x = Vec3::X;
    let hide = plastic();
    let seat = pod(&[[0.775, 0.0, 0.708, 0.014, 0.006, 0.008, 2.0], [0.795, 0.0, 0.713, 0.044, 0.014, 0.018, 2.4], [0.890, 0.0, 0.714, 0.074, 0.016, 0.026, 2.6], [0.990, 0.0, 0.708, 0.126, 0.018, 0.034, 2.8], [1.090, 0.0, 0.716, 0.182, 0.022, 0.040, 2.9], [1.190, 0.0, 0.752, 0.196, 0.024, 0.048, 2.8], [1.250, 0.0, 0.802, 0.166, 0.022, 0.048, 2.6], [1.270, 0.0, 0.822, 0.076, 0.008, 0.022, 2.3]], 100, 80)
        .map(|p| { let u = -p.z; p + Vec3::Y * (0.028 * ease(0.03, 0.18, p.x.abs()) * ease(0.96, 1.08, u) - 0.010 * ease(0.99, 1.09, u) * ease(1.23, 1.15, u)) });
    b.sheet("saddle", seat, Finish::Leather, 4.0, 4.6, &hide);
    let out = |u: f32| 0.112 + 0.092 * ease(0.96, 1.12, u) - 0.055 * ease(1.18, 1.32, u);
    b.rides("saddle skirt ~", panel(&[[0.975, 0.708], [1.100, 0.742], [1.225, 0.800], [1.290, 0.750], [1.275, 0.660], [1.190, 0.612], [1.090, 0.620], [1.000, 0.655]], |u, h| out(u) + 0.016 * ease(0.74, 0.62, h), 0.004), Finish::Leather, 0.5, "saddle");
    // the fringe hangs from the hem of the skirt
    let hem = |a: f32| { let u = 0.990 + 0.290 * a; at(u, out(u) + 0.022, 0.660 - 0.046 * (a * PI).sin() + 0.012 * a) };
    let mut fringe = Mesh::default();
    for i in 0..38 {
        let a = i as f32 / 37.0;
        let p = hem(a);
        let sway = (i as f32 * 2.4).sin();
        fringe.add(&strap(&[p + Vec3::Y * 0.010, p - Vec3::Y * 0.030 + x * 0.004, p + at(0.003 * sway, 0.004 * (i as f32 * 1.7).cos(), -0.098 - 0.006 * sway)], 0.0031, 0.0011));
    }
    b.rides("saddle fringe ~", fringe, Finish::Leather, 0.2, "saddle");
    let mut studs = Mesh::default();
    for i in 0..26 {
        let p = hem(i as f32 / 25.0) + Vec3::Y * 0.014;
        studs.add(&turned(p, x, &[[-0.004, 0.0044], [0.0, 0.0044], [0.002, 0.0028], [0.0026, 0.0]], 12));
    }
    // three big rosettes
    for (u, h) in [(1.045f32, 0.690f32), (1.130, 0.692), (1.215, 0.722)] {
        let p = at(u, out(u) + 0.013, h);
        studs.add(&turned(p, x, &[[-0.006, 0.0190], [0.0, 0.0190], [0.002, 0.0165], [0.0015, 0.0130], [0.005, 0.0100], [0.007, 0.0]], 32));
        for k in 0..10 {
            let (s, c) = (k as f32 / 10.0 * TAU).sin_cos();
            studs.add(&blob(Vec3::splat(0.0026)).moved(p + Vec3::new(0.001, 0.0205 * s, 0.0205 * c)));
        }
    }
    b.rides("saddle studs ~", studs, Finish::Chrome, 0.1, "saddle");
    b.rides("saddle springs ~", coil(at(1.160, 0.105, 0.590), at(1.175, 0.115, 0.712), 0.026, 0.0044, 6.0).with(&rod(at(1.060, 0.060, 0.590), at(1.190, 0.108, 0.588), 0.0085)), Finish::Chrome, 0.8, "saddle");
    b.lump("seat post", rod(at(0.920, 0.0, 0.575), at(0.902, 0.0, 0.690), 0.0125).with(&boxed(at(0.900, 0.0, 0.692), [0.032, 0.008, 0.050], 0.004)), Finish::Black, 1.0, "seat post");
    b.bolt_once("frame post", "seat post", at(0.915, 0.0, 0.595), 22.0);
    b.bolt_once("saddle", "seat post", at(0.900, 0.0, 0.698), 10.0);
    b.bolt("saddle", "frame upper stay ~", at(1.090, 0.080, 0.660), 7.0);
}

/// Bags over the rear wheel, of the saddle's hide, buckled and fringed.
fn luggage(b: &mut Bench) {
    let x = Vec3::X;
    let g = "bag ~";
    let row = |u: f32, k: f32, s: f32| [u, 0.222, 0.535 + 0.004 * k, 0.058 * k, 0.102 * k.sqrt(), 0.128 * k.sqrt(), s];
    b.lump("bag ~", pod(&[row(1.392, 0.10, 2.4), row(1.400, 0.70, 3.0), row(1.430, 0.98, 3.6), row(1.560, 1.06, 3.8), row(1.690, 0.98, 3.6), row(1.720, 0.70, 3.0), row(1.728, 0.10, 2.4)], 60, 72), Finish::Leather, 2.6, g);
    let out = |u: f32| 0.2840 - 0.006 * ((u - 1.56) / 0.15).powi(2);
    b.inner("bag flap ~", panel(&[[1.408, 0.632], [1.712, 0.632], [1.714, 0.560], [1.690, 0.505], [1.625, 0.478], [1.560, 0.468], [1.495, 0.478], [1.430, 0.505], [1.406, 0.560]], |u, h| out(u) - 0.030 * ease(0.590, 0.640, h), 0.0036), Finish::Leather, 0.4, g);
    let hem = |a: f32| { let u = 1.414 + 0.292 * a; at(u, out(u) + 0.003, 0.545 - 0.072 * (a * PI).sin().max(0.0).powf(0.8)) };
    let mut fringe = Mesh::default();
    for i in 0..36 {
        let p = hem(i as f32 / 35.0);
        let sway = (i as f32 * 2.1).sin();
        fringe.add(&strap(&[p, p - Vec3::Y * 0.030 + x * 0.004, p + at(0.003 * sway, 0.002, -0.086 - 0.005 * sway)], 0.0031, 0.0011));
    }
    b.inner("bag fringe ~", fringe, Finish::Leather, 0.15, g);
    let mut bright = Mesh::default();
    for i in 0..24 {
        bright.add(&turned(hem(i as f32 / 23.0) + Vec3::Y * 0.012, x, &[[-0.003, 0.0042], [0.001, 0.0042], [0.003, 0.0026], [0.0036, 0.0]], 12));
    }
    for u in [1.490f32, 1.630] {
        let p = at(u, out(u) + 0.007, 0.452);
        bright.add(&cable(&[p + at(-0.016, 0.0, -0.012), p + at(0.016, 0.0, -0.012), p + at(0.016, 0.0, 0.012), p + at(-0.016, 0.0, 0.012), p + at(-0.016, 0.0, -0.012)], 0.0024));
        bright.add(&rod(p + at(0.0, 0.0, -0.012), p + at(0.0, 0.002, 0.014), 0.0018));
    }
    let p = at(1.560, out(1.56) + 0.002, 0.555);
    bright.add(&turned(p, x, &[[-0.004, 0.030], [0.0, 0.030], [0.003, 0.026], [0.002, 0.021], [0.006, 0.016], [0.009, 0.0]], 40));
    for k in 0..14 {
        let (s, c) = (k as f32 / 14.0 * TAU).sin_cos();
        bright.add(&blob(Vec3::splat(0.0032)).moved(p + Vec3::new(0.002, 0.0320 * s, 0.0320 * c)));
    }
    b.inner("bag buckles ~", bright, Finish::Chrome, 0.15, g);
    let belts = [1.490f32, 1.630].iter().fold(Mesh::default(), |m, u| m.with(&strap(&[at(*u, out(*u) - 0.022, 0.628), at(*u, out(*u) + 0.003, 0.580), at(*u, out(*u) + 0.005, 0.480), at(*u, out(*u) + 0.004, 0.425)], 0.0105, 0.0020)));
    b.inner("bag belts ~", belts, Finish::Leather, 0.1, g);
    b.bolt("bag ~", "frame slide post ~", at(BASE, 0.165, 0.455), 9.0);
    b.bolt("bag ~", "rear mudguard", at(1.480, 0.130, 0.600), 7.0);
    b.bolt("bag ~", "rear mudguard", at(1.640, 0.130, 0.600), 7.0);
}

/// Boards for the feet, the pedals on them, rails in front of the legs, stand and chain cover.
fn boards(b: &mut Bench) {
    let steel = metal(1.9e8, 3.2e8, 0.35);
    let c = at(0.790, 0.226, 0.203);
    let plate = |k: f32, lift: f32, half: f32| column(c + Vec3::Y * (lift - half), Vec3::Y, Vec3::X, &[[0.0, 0.9], [0.002, 1.0], [2.0 * half - 0.002, 1.0], [2.0 * half, 0.9]], [0.0, 0.0, 3.2], [0.060 * k, 0.158 * k, 3.2]);
    let mut mat = plate(0.94, 0.005, 0.005);
    for i in 0..9 {
        let y = -0.044 + 0.011 * i as f32;
        let l = 0.140 * (1.0 - (y / 0.060).abs().powf(2.6)).max(0.0).powf(0.35);
        mat.add(&boxed(c + at(0.0, y, 0.009), [0.0032, 0.0026, l], 0.0018));
    }
    b.rides("foot board ~", mat, Finish::Rubber, 1.0, "frame rail ~");
    b.rides("foot board edge ~", plate(1.0, 0.0, 0.006), Finish::Chrome, 0.8, "frame rail ~");
    b.rides("foot board arms ~", rod(at(0.690, 0.112, 0.160), at(0.690, 0.250, 0.194), 0.0085).with(&rod(at(0.890, 0.112, 0.160), at(0.890, 0.250, 0.194), 0.0085)), Finish::Black, 0.7, "frame rail ~");
    b.rides("foot pedal ~", Mesh::sweep(&path(&[at(0.690, 0.150, 0.180), at(0.615, 0.200, 0.212), at(0.565, 0.222, 0.280)], 0.006), &ellipse(0.0055, 0.0100, 14), true, false, |_| Vec3::X, |_| 1.0), Finish::Chrome, 0.5, "frame rail ~");
    b.rides("foot pedal pad ~", boxed(at(0.562, 0.226, 0.288), [0.036, 0.007, 0.028], 0.004), Finish::Rubber, 0.15, "frame rail ~");
    let mut c = Tubes::new(Finish::Chrome, tube_steel());
    c.put(b, "crash bar ~", &[at(0.390, 0.050, 0.590), at(0.388, 0.180, 0.566), at(0.402, 0.284, 0.450), at(0.440, 0.276, 0.290), at(0.480, 0.118, 0.198)], 0.0135, 2.0);
    b.bolt("crash bar ~", "frame rail ~", at(0.390, 0.050, 0.570), 12.0);
    b.bolt("crash bar ~", "frame rail ~", at(0.475, 0.103, 0.198), 12.0);
    b.sheet("chain guard", panel(&[[1.030, 0.350], [1.045, 0.378], [1.250, 0.422], [1.480, 0.450], [1.505, 0.420], [1.360, 0.380], [1.200, 0.345], [1.110, 0.325]], |_, _| 0.108, 0.0014), Finish::Paint, 1.4, 0.6, &steel);
    b.bolt_once("chain guard", "frame upper stay left", at(1.400, 0.120, 0.432), 3.0);
    b.bolt_once("chain guard", "engine gearbox", at(1.060, 0.090, 0.350), 3.0);
    // battery box between gearbox and wheel on the right, with a hasp
    b.lump("tool box", pod(&[[1.180, -0.126, 0.400, 0.004, 0.040, 0.040, 3.0], [1.190, -0.128, 0.400, 0.032, 0.066, 0.072, 3.6], [1.265, -0.130, 0.402, 0.038, 0.074, 0.080, 3.8], [1.345, -0.130, 0.404, 0.032, 0.064, 0.070, 3.6], [1.355, -0.128, 0.404, 0.004, 0.036, 0.036, 3.0]], 30, 64), Finish::Paint, 3.0, "tool box");
    b.inner("tool box hasp", boxed(at(1.268, -0.169, 0.450), [0.003, 0.018, 0.012], 0.002).with(&turned(at(1.268, -0.168, 0.402), -Vec3::X, &[[0.0, 0.026], [0.002, 0.026], [0.004, 0.022], [0.003, 0.017], [0.007, 0.010], [0.008, 0.0]], 36)), Finish::Chrome, 0.1, "tool box");
    b.bolt_once("frame upper stay right", "tool box", at(1.270, -0.118, 0.480), 7.0);
    b.bolt_once("frame upper stay right", "tool box", at(1.330, -0.120, 0.460), 7.0);
    b.rides("side stand", Mesh::sweep(&path(&[at(1.000, 0.120, 0.146), at(1.120, 0.142, 0.126), at(1.260, 0.150, 0.118)], 0.008), &ellipse(0.0080, 0.0100, 14), true, false, |_| Vec3::X, |_| 1.0).with(&boxed(at(1.272, 0.150, 0.117), [0.014, 0.004, 0.022], 0.003)), Finish::Chrome, 0.9, "frame rail left");
}

/// Four in line: one long crankcase, barrels in two pairs, an alloy head on each and the rockers
/// under two bright covers; clutch and gearbox bolted on behind.
fn engine(b: &mut Bench) {
    let x = Vec3::X;
    let g = "engine";
    b.lump("engine crankcase", casting(&[[0.505, 0.215], [0.500, 0.300], [0.520, 0.352], [0.900, 0.352], [0.925, 0.300], [0.920, 0.200], [0.880, 0.166], [0.560, 0.166]], -0.092, 0.092, 0.026, 0.004), Finish::Alloy, 20.0, g);
    // ribs, a parting line and a finned sump
    let mut ribs = Mesh::default();
    for u in [0.609f32, 0.710, 0.811] {
        ribs.add(&boxed(at(u, 0.0, 0.268), [0.0965, 0.076, 0.0055], 0.004));
    }
    for i in 0..5 {
        ribs.add(&boxed(at(0.715, 0.0, 0.176 + 0.011 * i as f32), [0.0980, 0.0018, 0.150], 0.0012));
    }
    ribs.add(&boxed(at(0.713, 0.0, 0.244), [0.1010, 0.0045, 0.196], 0.003));
    b.inner("engine ribs", ribs, Finish::Alloy, 1.5, g);
    let mut bolts = vec![];
    for i in 0..9 {
        bolts.push(at(0.535 + 0.0445 * i as f32, 0.0985, 0.2490));
    }
    let row = hexes(&bolts, Vec3::Y, 0.0036);
    b.inner("engine case bolts", row.clone().with(&row.mirrored()), Finish::Steel, 0.2, g);
    b.lump("engine timing case", turned(at(0.512, 0.0, 0.268), at(-1.0, 0.0, 0.0), &[[0.0, 0.0], [0.0, 0.072], [0.012, 0.070], [0.022, 0.056], [0.026, 0.020], [0.030, 0.0]], 56), Finish::Alloy, 2.0, g);
    b.inner("engine timing screws", hexes(&(0..8).map(|i| { let (s, k) = (i as f32 / 8.0 * TAU).sin_cos(); at(0.499, 0.062 * k, 0.268 + 0.062 * s) }).collect::<Vec<_>>(), at(-1.0, 0.0, 0.0), 0.0034), Finish::Steel, 0.05, g);
    for (i, u) in HOLES.iter().enumerate() {
        let foot = at(*u, 0.0, 0.350);
        let mut rows = vec![[0.0, 0.9], [0.010, 0.9], [0.012, 0.0]];
        rows.extend(fins(0.015, 0.136, 10, 0.0036));
        b.lump(&format!("engine barrel {i}"), column(foot, Vec3::Y, x, &rows, [0.054, 0.040, 2.2], [0.074, 0.0475, 3.2]), Finish::Black, 3.8, g);
        // the exhaust valve stands in its own little chest on the right, the inlet rod before it
        b.inner(&format!("engine valve {i}"), turned(at(*u, -0.080, 0.350), Vec3::Y, &[[0.0, 0.0], [0.0, 0.0150], [0.008, 0.0150], [0.010, 0.0115], [0.040, 0.0115], [0.042, 0.0140], [0.050, 0.0140], [0.052, 0.0]], 24).with(&rod(at(*u - 0.027, -0.084, 0.350), at(*u - 0.027, -0.076, 0.565), 0.0046)), Finish::Chrome, 0.35, g);
        let plug = at(*u + 0.012, 0.046, 0.556);
        let d = at(0.0, 0.62, 0.78).normalize();
        b.inner(&format!("engine plug {i}"), turned(plug, d, &[[0.0, 0.0], [0.0, 0.0105], [0.010, 0.0105], [0.011, 0.0065], [0.030, 0.0060], [0.032, 0.0040], [0.038, 0.0040], [0.040, 0.0]], 18), Finish::White, 0.06, g);
        let k = i as f32;
        b.inner(&format!("engine plug lead {i}"), cable(&[plug + d * 0.038, plug + d * 0.052 + x * 0.012, at(0.800 + 0.020 * k, 0.122 + 0.004 * k, 0.560 - 0.006 * k), at(0.905 + 0.008 * k, 0.112, 0.500), at(0.912 + 0.010 * k, 0.108 - 0.008 * k, 0.448)], 0.0036), Finish::Black, 0.05, g);
    }
    for (i, u) in [0.609f32, 0.811].iter().enumerate() {
        let mut rows = vec![[0.0, 0.8], [0.0, 1.0], [0.008, 1.0], [0.010, 0.5]];
        rows.extend(fins(0.012, 0.066, 6, 0.0040));
        b.lump(&format!("engine head {i}"), column(at(*u, 0.0, 0.487), Vec3::Y, x, &rows, [0.064, 0.082, 3.4], [0.080, 0.097, 4.5]), Finish::Alloy, 4.2, g);
        let row = |h: f32, k: f32| [h, k];
        b.lump(&format!("engine rocker cover {i}"), column(at(*u, -0.024, 0.552), Vec3::Y, x, &[row(0.0, 1.0), row(0.022, 1.0), row(0.032, 0.90), row(0.038, 0.60), row(0.040, 0.0)], [0.004, 0.006, 3.0], [0.036, 0.086, 4.0]), Finish::Chrome, 1.0, g);
        let nuts: Vec<Vec3> = [-0.082f32, 0.0, 0.082].iter().flat_map(|k| [at(*u + k, 0.066, 0.553), at(*u + k, -0.070, 0.553)]).collect();
        b.inner(&format!("engine head nuts {i}"), hexes(&nuts, Vec3::Y, 0.0056).with(&hexes(&[at(*u - 0.045, -0.024, 0.590), at(*u + 0.045, -0.024, 0.590)], Vec3::Y, 0.0056)), Finish::Steel, 0.2, g);
    }
    b.lump("engine clutch housing", turned(at(0.915, 0.0, 0.262), at(1.0, 0.0, 0.0), &[[0.0, 0.0], [0.0, 0.104], [0.012, 0.106], [0.040, 0.102], [0.062, 0.082], [0.070, 0.0]], 64), Finish::Alloy, 7.0, "engine gearbox");
    b.lump("engine gearbox", casting(&[[0.965, 0.190], [0.965, 0.330], [1.010, 0.356], [1.120, 0.350], [1.160, 0.312], [1.158, 0.215], [1.110, 0.178], [1.000, 0.172]], -0.088, 0.066, 0.020, 0.004), Finish::Alloy, 14.0, "engine gearbox");
    b.lump("engine gearbox lid", turned(at(1.065, -0.086, 0.262), -x, &[[0.0, 0.0], [0.0, 0.066], [0.010, 0.066], [0.018, 0.056], [0.022, 0.030], [0.028, 0.028], [0.030, 0.0]], 56), Finish::Alloy, 1.8, "engine gearbox");
    b.inner("engine gearbox screws", hexes(&(0..8).map(|i| { let (s, k) = (i as f32 / 8.0 * TAU).sin_cos(); at(1.065 + 0.059 * k, -0.096, 0.262 + 0.059 * s) }).collect::<Vec<_>>(), -x, 0.0036), Finish::Steel, 0.06, "engine gearbox");
    b.bolt_once("engine crankcase", "engine clutch housing", at(0.918, 0.0, 0.330), 70.0);
    b.bolt("engine crankcase", "engine clutch housing", at(0.918, 0.070, 0.220), 50.0);
    b.bolt("frame rail ~", "engine crankcase", at(0.580, 0.098, 0.168), 40.0);
    b.bolt("frame rail ~", "engine crankcase", at(0.860, 0.098, 0.168), 40.0);
    b.bolt("frame rail ~", "engine gearbox", at(1.100, 0.080, 0.185), 40.0);
    b.bolt_once("frame post", "engine gearbox", at(0.980, 0.0, 0.375), 24.0);
    b.bolt_once("frame spine", "engine head 1", at(0.840, 0.0, 0.600), 18.0);
}

/// Carburettor with its air cleaner, generator, and the distributor.
fn left_side(b: &mut Bench) {
    let x = Vec3::X;
    let g = "engine";
    let log = |y: f32, h: f32| [at(0.560, 0.066, 0.530), at(0.572, y, h), at(0.640, y, h), at(0.780, y, h), at(0.848, y, h), at(0.860, 0.066, 0.530)];
    b.inner("engine inlet pipe", Mesh::tube(&path(&log(0.108, 0.500), 0.006), 0.0165, 28).with(&rod(at(0.658, 0.066, 0.520), at(0.664, 0.108, 0.500), 0.0165)).with(&rod(at(0.762, 0.066, 0.520), at(0.756, 0.108, 0.500), 0.0165)), Finish::Alloy, 1.8, g);
    b.inner("engine carburettor", turned(at(0.710, 0.120, 0.392), Vec3::Y, &[[0.0, 0.0], [0.0, 0.026], [0.006, 0.030], [0.040, 0.030], [0.046, 0.022], [0.066, 0.020], [0.080, 0.024], [0.094, 0.024], [0.100, 0.0]], 40).with(&boxed(at(0.742, 0.122, 0.424), [0.020, 0.022, 0.018], 0.006)).with(&hex(at(0.710, 0.120, 0.392), -Vec3::Y, 0.008)), Finish::Alloy, 1.6, g);
    let c = at(0.700, 0.142, 0.452);
    let mut rows = vec![[0.0, 0.0], [0.0, 0.060], [0.003, 0.074], [0.007, 0.077], [0.012, 0.074]];
    for i in 0..5 {
        let y = 0.013 + 0.0042 * i as f32;
        rows.extend([[y, 0.0690], [y + 0.0020, 0.0690], [y + 0.0022, 0.0735], [y + 0.0040, 0.0735]]);
    }
    rows.extend([[0.035, 0.077], [0.040, 0.075], [0.044, 0.062], [0.045, 0.052], [0.043, 0.046], [0.047, 0.034], [0.050, 0.012], [0.050, 0.0]]);
    b.lump("engine air cleaner", turned(c, x, &rows, 72), Finish::Chrome, 1.0, g);
    b.inner("engine air cleaner nut", hex(c + x * 0.050, x, 0.0085), Finish::Chrome, 0.05, g);
    let d = at(1.0, 0.0, 0.0);
    b.lump("engine generator", turned(at(0.560, 0.136, 0.3185), d, &[[0.0, 0.0], [0.0, 0.030], [0.004, 0.036], [0.016, 0.038], [0.018, 0.036], [0.170, 0.036], [0.172, 0.038], [0.188, 0.038], [0.194, 0.030], [0.200, 0.0]], 48), Finish::Black, 6.0, g);
    b.inner("engine generator bands", [0.600f32, 0.700].iter().fold(Mesh::default(), |m, u| m.with(&turned(at(*u, 0.136, 0.3185), d, &[[0.0, 0.034], [0.0, 0.0385], [0.012, 0.0385], [0.012, 0.034]], 48))).with(&turned(at(0.756, 0.136, 0.3185), d, &[[0.0, 0.0], [0.002, 0.026], [0.012, 0.024], [0.016, 0.010], [0.018, 0.0]], 32)), Finish::Chrome, 0.2, g);
    b.inner("engine generator leads", cable(&[at(0.640, 0.150, 0.354), at(0.630, 0.150, 0.385), at(0.560, 0.120, 0.420), at(0.480, 0.040, 0.560), at(0.470, 0.030, 0.650)], 0.0040), Finish::Black, 0.05, g);
    let p = at(0.930, 0.092, 0.330);
    b.lump("engine distributor", turned(p, Vec3::Y, &[[0.0, 0.0], [0.0, 0.017], [0.030, 0.017], [0.034, 0.030], [0.064, 0.032], [0.066, 0.034], [0.074, 0.034], [0.078, 0.032]], 40), Finish::Alloy, 1.0, g);
    b.inner("engine distributor cap", (0..5).fold(turned(p + Vec3::Y * 0.078, Vec3::Y, &[[0.0, 0.0], [0.0, 0.033], [0.012, 0.031], [0.022, 0.022], [0.024, 0.0]], 40), |m, i| {
        let (s, k) = (i as f32 / 4.0 * TAU).sin_cos();
        let q = if i == 4 { p } else { p + Vec3::new(0.018 * s, 0.0, 0.018 * k) };
        m.with(&rod(q + Vec3::Y * 0.090, q + Vec3::Y * 0.120, 0.0062))
    }), Finish::Black, 0.2, g);
    b.inner("engine oil lines", cable(&[at(0.900, 0.100, 0.300), at(0.950, 0.106, 0.420), at(0.930, 0.070, 0.560), at(0.880, 0.050, 0.630)], 0.0042).with(&cable(&[at(0.540, -0.098, 0.300), at(0.505, -0.104, 0.400), at(0.500, -0.070, 0.560), at(0.520, -0.040, 0.590)], 0.0042)), Finish::Chrome, 0.2, g);
}

fn exhaust(b: &mut Bench) {
    let x = Vec3::X;
    let steel = tube_steel();
    let y = -0.142;
    for (i, u) in HOLES.iter().enumerate() {
        b.inner(&format!("engine exhaust stub {i}"), Mesh::tube(&path(&[at(*u, -0.070, 0.470), at(*u + 0.002, -0.104, 0.472), at(*u + 0.014, y + 0.008, 0.452), at(*u + 0.030, y, 0.420)], 0.005), 0.0170, 28).with(&turned(at(*u, -0.074, 0.470), -x, &[[0.0, 0.0], [0.0, 0.0235], [0.012, 0.0235], [0.014, 0.018]], 36)), Finish::Chrome, 0.5, "engine");
    }
    b.sheet("exhaust log", hollow(&[at(0.548, y, 0.424), at(0.700, y, 0.418), at(0.900, y, 0.408), at(0.985, y - 0.004, 0.375), at(1.030, y - 0.010, 0.290), at(1.075, y - 0.012, 0.215), at(1.170, y - 0.010, 0.186), at(1.270, y - 0.010, 0.184)], 0.0250), Finish::Chrome, 1.6, 3.6, &steel);
    // a pierced cover over the log
    let mut slots = Mesh::default();
    for i in 0..13 {
        let u = 0.575 + 0.027 * i as f32;
        slots.add(&boxed(at(u, y - 0.0262, 0.4215 - 0.045 * (u - 0.55)), [0.0016, 0.0120, 0.0040], 0.0014));
    }
    b.rides("exhaust log slots", slots, Finish::Black, 0.05, "exhaust log");
    b.rides("exhaust log cap", turned(at(0.552, y, 0.424), at(-1.0, 0.0, 0.0), &[[0.0, 0.026], [0.004, 0.028], [0.010, 0.026], [0.016, 0.014], [0.018, 0.0]], 40), Finish::Chrome, 0.1, "exhaust log");
    let (a, z) = (at(1.230, y - 0.010, 0.184), at(1.860, -0.176, 0.222));
    let d = (z - a).normalize();
    let l = a.distance(z);
    b.lump("silencer", column(a, d, x, &[[0.0, 0.0], [0.002, 0.52], [0.030, 0.58], [0.110, 0.97], [0.130, 1.0], [0.134, 1.05], [0.142, 1.05], [0.146, 1.0], [l - 0.120, 1.0], [l - 0.116, 1.05], [l - 0.108, 1.05], [l - 0.104, 0.98], [l - 0.030, 0.62], [l, 0.56], [l + 0.002, 0.0]], [0.0, 0.0, 2.0], [0.046, 0.046, 2.0]), Finish::Chrome, 5.0, "silencer");
    // the fish's tail
    b.inner("silencer tail", Mesh::grid(24, 64, |s, v| {
        let k = ease(0.0, 1.0, s);
        let (p, q) = (v * TAU).sin_cos();
        let e = 2.0 + 2.0 * k;
        let r = |c: f32| c.signum() * c.abs().powf(2.0 / e);
        z - d * 0.010 + d * (0.200 * s) + x * ((0.026 - 0.012 * k) * r(q)) + Vec3::Y * ((0.026 + 0.034 * k) * r(p) + 0.018 * k)
    }).thick(0.0016), Finish::Chrome, 0.6, "silencer");
    b.bolt_once("exhaust log", "engine head 0", at(0.590, -0.112, 0.460), 9.0);
    b.bolt_once("exhaust log", "engine head 1", at(0.840, -0.112, 0.455), 9.0);
    b.bolt_once("exhaust log", "silencer", at(1.240, y - 0.010, 0.184), 9.0);
    b.bolt_once("frame slide post right", "silencer", at(BASE, -0.146, 0.205), 12.0);
    b.bolt_once("frame rail right", "silencer", at(1.300, -0.130, 0.170), 12.0);
    let k = at(1.075, -0.112, 0.300);
    b.inner("engine kick starter", rod(k + x * 0.04, k - x * 0.014, 0.014).with(&Mesh::sweep(&path(&[k, at(1.105, -0.182, 0.390), at(1.140, -0.200, 0.485)], 0.008), &ellipse(0.0070, 0.0120, 14), true, false, |_| Vec3::X, |t| 1.15 - 0.3 * t)).with(&rod(at(1.140, -0.194, 0.485), at(1.141, -0.286, 0.485), 0.0065)), Finish::Chrome, 1.2, "engine gearbox");
    b.inner("engine kick rubber", turned(at(1.141, -0.212, 0.485), -x, &[[0.0, 0.0], [0.0, 0.016], [0.004, 0.018], [0.070, 0.018], [0.074, 0.016], [0.074, 0.0]], 24), Finish::Rubber, 0.2, "engine gearbox");
}
