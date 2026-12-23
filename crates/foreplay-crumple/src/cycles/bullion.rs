// SPDX-License-Identifier: MPL-2.0
//! Bullion: a chopper built to pull. A blown twin of a litre and a half with its belts in the open,
//! a tank that runs from the head to the saddle in one line, a rear tyre as wide as a car's and
//! wheels cut from the solid.

use super::Cycle;
use super::kit::{Fit, Guard, Head, Tread, Tubes, Tyre, cable, casting, chain, column, disc, fins, grip, headlamp, hex, hexes, hollow, lever, light_alloy, outward, pitch_r, plastic, pod, rim, sprocket, tube_steel};
use super::moto::{Fork, bars, calliper, peg};
use crate::kit::{Bench, Car, Drives, Finish, Piece, Trim, at, blob, boxed, ellipse, metal, rod, turned};
use crate::rig::Fix;
use crate::shape::{Mesh, ease, path};
use bevy_math::Vec3;
use std::f32::consts::{PI, TAU};

const HEAD: Head = Head::new(40.0, 0.1743, 0.085);
const BASE: f32 = 2.050;
const FRONT: Tyre = Tyre { r: 0.346, wide: 0.120, bead: 0.2665, sag: 0.006, tread: Tread::Ribs };
const REAR: Tyre = Tyre { r: 0.344, wide: 0.296, bead: 0.2285, sag: 0.006, tread: Tread::Sport };
const PITCH: f32 = 0.015_875;
const CRANK: [f32; 2] = [0.985, 0.320];
const CLUTCH: [f32; 2] = [1.312, 0.352];
/// The line of the chain and of the open belt.
const CHAIN: f32 = -0.176;
const BELT: f32 = 0.165;

pub const CYCLE: Cycle = Cycle {
    car: Car {
        name: "bullion",
        trim: Trim { paint: [0.006, 0.006, 0.009], second: [0.085, 0.012, 0.330], metal: 0.6, seats: [0.02; 3], carpet: [0.02; 3] },
        weighs: 312.0,
        drives: Drives { low: false, top_speed: 58.0, to_sixty: 3.9, grip: 0.9, front_drive: 0.0, redline_rpm: 6200.0, drag_area: 0.58, spring: 32_000.0 },
        make,
    },
    fit: Fit {
        seat: Vec3::new(0.0, 0.594, -1.500),
        grip: Vec3::new(0.363, 1.012, -1.010),
        peg: Vec3::new(0.235, 0.318, -0.735),
        head: Vec3::new(0.0, 0.87, -0.5557),
        up: Vec3::new(0.0, 0.766_044, -0.642_788),
        cranks: None,
        springs: [0.120, 0.0],
    },
};

fn make() -> (Vec<Piece>, Vec<Fix>) {
    let mut b = Bench::default();
    let x = Vec3::X;
    let (front, rear) = (at(0.0, 0.0, FRONT.hub()), at(BASE, 0.0, REAR.hub()));
    // one great spine, one down tube, two rails under the engine and round the tyre
    let mut t = Tubes::new(Finish::Paint, tube_steel());
    t.put(&mut b, "head tube", &[HEAD.axis(0.800), HEAD.axis(0.932)], 0.0360, 5.0);
    t.put(&mut b, "frame spine", &[HEAD.axis(0.880), at(0.760, 0.0, 0.900), at(1.000, 0.0, 0.856), at(1.240, 0.0, 0.720), at(1.420, 0.0, 0.545)], 0.0270, 3.0);
    t.put(&mut b, "frame down tube", &[HEAD.axis(0.815), at(0.615, 0.0, 0.560), at(0.690, 0.0, 0.260), at(0.760, 0.0, 0.140), at(0.850, 0.0, 0.112)], 0.0210, 3.0);
    t.put(&mut b, "frame rail ~", &[at(0.835, 0.012, 0.113), at(0.930, 0.090, 0.110), at(1.060, 0.118, 0.110), at(1.460, 0.124, 0.116), at(1.700, 0.178, 0.160), at(1.900, 0.194, 0.262), rear + x * 0.196 + at(-0.030, 0.0, -0.014)], 0.0170, 2.8);
    t.put(&mut b, "frame upper stay ~", &[at(1.412, 0.014, 0.552), at(1.520, 0.110, 0.540), at(1.660, 0.184, 0.506), at(1.860, 0.196, 0.420), rear + x * 0.196 + at(-0.030, 0.0, 0.018)], 0.0170, 2.8);
    t.put(&mut b, "frame post", &[at(1.415, 0.0, 0.550), at(1.505, 0.0, 0.330), at(1.520, 0.0, 0.118)], 0.0180, 2.6);
    t.put(&mut b, "frame cross tube", &[at(1.520, -0.132, 0.119), at(1.520, 0.132, 0.119)], 0.0160, 2.6);
    t.braze(&mut b, 36.0);
    let plate = casting(&[[BASE - 0.085, 0.322], [BASE - 0.030, 0.384], [BASE + 0.045, 0.378], [BASE + 0.066, 0.338], [BASE + 0.045, 0.300], [BASE - 0.030, 0.292]], 0.186, 0.204, 0.004, 0.0);
    b.rides("rear axle plates ~", plate.with(&turned(rear + x * 0.204, x, &[[0.0, 0.0], [0.0, 0.024], [0.004, 0.026], [0.012, 0.020], [0.014, 0.0]], 36)), Finish::Chrome, 0.9, "frame upper stay ~");
    b.stage = 1;
    engine(&mut b);
    blower(&mut b);
    drive(&mut b, rear);
    exhaust(&mut b);
    b.stage = 2;
    front_end(&mut b, front);
    b.stage = 3;
    wheels(&mut b, front, rear);
    bodywork(&mut b, front, rear);
    b.done()
}

/// A wheel cut from the solid: `n` leaves, each of two arms that part at the hub, bow and meet
/// again at the rim, leaning the way it rolls, with a thin rib up the middle.
fn billet(n: usize, hub: [f32; 2], reach: f32, wide: [f32; 2], deep: f32) -> (Mesh, Mesh) {
    let mut m = turned(Vec3::X * -hub[1], Vec3::X, &[[0.0, 0.0], [0.0, hub[0] * 0.70], [0.006, hub[0] * 0.78], [0.012, hub[0] * 0.70], [hub[1] - deep * 1.5, hub[0] * 0.92], [hub[1] - deep, hub[0]], [hub[1] + deep, hub[0]], [hub[1] + deep * 1.5, hub[0] * 0.92], [2.0 * hub[1] - 0.012, hub[0] * 0.70], [2.0 * hub[1] - 0.006, hub[0] * 0.78], [2.0 * hub[1], hub[0] * 0.70], [2.0 * hub[1], 0.0]], 72);
    let mut ribs = Mesh::default();
    let step = TAU / n as f32;
    for i in 0..n {
        let turn = i as f32 * step;
        let arm = |bow: f32, r0: f32, r1: f32, w: [f32; 2], d: f32| {
            let l: Vec<Vec3> = (0..=30).map(|j| {
                let k = j as f32 / 30.0;
                let r = r0 + (r1 - r0) * k;
                let a = turn + 0.62 * k * k + bow * step * (k.powf(0.8) * PI).sin().max(0.0);
                Vec3::new(0.0, r * a.cos(), r * a.sin())
            }).collect();
            Mesh::sweep(&l, &ellipse(d, w[0], 20), true, false, |_| Vec3::X, |k| 1.0 + (w[1] / w[0] - 1.0) * k)
        };
        m.add(&arm(0.30, hub[0] * 0.8, reach, wide, deep));
        m.add(&arm(-0.30, hub[0] * 0.8, reach, wide, deep));
        ribs.add(&arm(0.0, hub[0] * 0.9, reach * 0.80, [wide[0] * 0.45, wide[1] * 0.30], deep * 0.70));
    }
    (m, ribs)
}

fn wheels(b: &mut Bench, front: Vec3, rear: Vec3) {
    let x = Vec3::X;
    let g = "front wheel";
    b.lump("front tyre", FRONT.mesh().moved(front), Finish::Rubber, 7.0, g);
    let (m, ribs) = billet(5, [0.052, 0.062], FRONT.bead - 0.016, [0.0110, 0.0130], 0.0170);
    b.lump("front wheel casting", rim(FRONT.bead, 0.0430, 0.026).with(&m).moved(front), Finish::Chrome, 8.0, g);
    b.inner("front wheel leaves", ribs.moved(front), Finish::Gold, 0.6, g);
    b.inner("front disc", disc(0.150, 0.112, 0.0055, true).moved(front + x * 0.0735), Finish::Steel, 1.4, g);
    let arms = (0..5).fold(Mesh::default(), |m, i| { let (s, c) = (i as f32 / 5.0 * TAU).sin_cos(); let d = Vec3::new(0.0, c, s); m.with(&rod(front + x * 0.066 + d * 0.034, front + x * 0.073 + d * 0.118, 0.0065)).with(&hex(front + x * 0.0765 + d * 0.118, x, 0.0058)) });
    b.inner("front disc carrier", arms, Finish::Chrome, 0.4, g);
    b.inner("front axle", rod(front - x * 0.142, front + x * 0.142, 0.0125).with(&hex(front + x * 0.142, x, 0.0140)).with(&hex(front - x * 0.142, -x, 0.0140)), Finish::Chrome, 1.0, g);
    calliper(b, "fork calliper", front + x * 0.0735 + at(0.122, 0.0, 0.052), at(0.122, 0.0, 0.052), 0.046, 2, Finish::Chrome, "fork slider left");
    b.rides("fork calliper arm", casting(&[[-0.012, 0.330], [-0.010, 0.366], [0.110, 0.440], [0.150, 0.420], [0.130, 0.372], [0.040, 0.322]], 0.094, 0.104, 0.004, 0.0), Finish::Chrome, 0.4, "fork slider left");
    b.bolt("fork slider ~", "front wheel casting", front + x * 0.086 + at(0.010, 0.0, 0.020), 60.0);

    let g = "rear wheel";
    b.lump("rear tyre", REAR.mesh().moved(rear), Finish::Rubber, 14.0, g);
    let (m, ribs) = billet(5, [0.060, 0.118], REAR.bead - 0.016, [0.0135, 0.0160], 0.0210);
    // one set of leaves near each side of so wide a rim
    let both = m.clone().moved(x * 0.072).with(&m.moved(x * -0.072));
    b.lump("rear wheel casting", rim(REAR.bead, 0.1290, 0.026).with(&both).moved(rear), Finish::Chrome, 15.0, g);
    b.inner("rear wheel leaves", ribs.clone().moved(rear + x * 0.072).with(&ribs.moved(rear - x * 0.072)), Finish::Gold, 1.0, g);
    b.inner("rear axle", rod(rear - x * 0.224, rear + x * 0.224, 0.0140).with(&hex(rear + x * 0.218, x, 0.0160)).with(&hex(rear - x * 0.206, -x, 0.0160)), Finish::Chrome, 1.4, g);
    b.bolt("rear axle plates ~", "rear wheel casting", rear + x * 0.170, 90.0);
    b.bolt("frame rail ~", "rear wheel casting", rear + x * 0.170 + at(-0.030, 0.0, -0.010), 70.0);
    b.bolt("frame upper stay ~", "rear wheel casting", rear + x * 0.170 + at(-0.030, 0.0, 0.014), 70.0);
}

fn front_end(b: &mut Bench, front: Vec3) {
    let x = Vec3::X;
    let up = HEAD.up();
    let fork = Fork { head: HEAD, y: 0.118, upper: [0.500, 0.972, 0.0275], lower: [0.316, 0.660, 0.0335], mm: [4.5, 4.5], finish: [Finish::Chrome, Finish::Chrome], yokes: [0.790, 0.946], thick: [0.046, 0.034], yoke: Finish::Chrome, neck: [0.812, 0.920] };
    fork.build(b, &tube_steel(), &light_alloy());
    // smooth covers from the lower yoke to the sliders, with gold rings
    let leg = |h: f32| HEAD.leg(h, 0.118);
    let (a, z) = (leg(0.655), leg(0.765));
    let l = a.distance(z);
    b.rides("fork cover ~", turned(a, up, &[[0.0, 0.0290], [0.0, 0.0390], [0.006, 0.0405], [0.012, 0.0390], [0.5 * l, 0.0370], [l - 0.010, 0.0380], [l, 0.0360], [l, 0.0290]], 48), Finish::Chrome, 0.7, "fork tube ~");
    b.rides("fork rings ~", [0.640f32, 0.420].iter().fold(Mesh::default(), |m, h| m.with(&turned(leg(*h), up, &[[0.0, 0.0320], [0.0, 0.0362], [0.003, 0.0370], [0.008, 0.0362], [0.008, 0.0320]], 44))), Finish::Gold, 0.1, "fork slider ~");
    b.rides("fork foot ~", turned(front + x * 0.090, x, &[[0.0, 0.0], [0.0, 0.029], [0.004, 0.033], [0.050, 0.033], [0.054, 0.029], [0.054, 0.0]], 44), Finish::Chrome, 0.7, "fork slider ~");
    let clamp = HEAD.axis(0.968) + at(0.020, 0.0, 0.0);
    let g = |y: f32, h: f32, u: f32| at(-clamp.z + u, y, clamp.y + h);
    b.lump("stem risers", [0.055f32, -0.055].iter().fold(Mesh::default(), |m, y| m.with(&Mesh::tube(&path(&[clamp + x * *y - Vec3::Y * 0.020, clamp + x * *y + at(0.012, 0.0, 0.030), g(*y, 0.075, 0.052)], 0.005), 0.0185, 24)).with(&turned(g(*y, 0.075, 0.052) - x * 0.022, x, &[[0.0, 0.0], [0.0, 0.026], [0.003, 0.028], [0.041, 0.028], [0.044, 0.026], [0.044, 0.0]], 36))), Finish::Chrome, 1.6, "stem");
    bars(b, &[g(0.080, 0.075, 0.052), g(0.150, 0.078, 0.060), g(0.240, 0.078, 0.118), g(0.310, 0.066, 0.230), g(0.372, 0.036, 0.408)], 0.0160, 2.8, Finish::Chrome, &tube_steel(), "stem");
    let (i, o) = (g(0.340, 0.052, 0.316), g(0.3835, 0.030, 0.440));
    let along = (o - i).normalize();
    b.rides("bar grip ~", grip(i, o, 0.0195), Finish::Rubber, 0.14, "handlebar ~");
    b.rides("bar grip rings ~", [0.004f32, 0.127].iter().fold(turned(o, along, &[[0.0, 0.0], [0.0, 0.0215], [0.006, 0.0220], [0.012, 0.017], [0.014, 0.0]], 36), |m, d| m.with(&turned(i + along * *d, along, &[[-0.004, 0.018], [-0.004, 0.0224], [0.004, 0.0224], [0.004, 0.018]], 36))), Finish::Gold, 0.08, "handlebar ~");
    let ahead = at(-0.62, 0.55, -0.10).normalize();
    let perch = i - along * 0.030;
    let foot = perch + ahead * 0.036;
    b.rides("bar lever ~", lever(foot, foot + along * 0.150 + ahead * 0.026, ahead, 0.0085).with(&turned(perch - along * 0.013, along, &[[0.0, 0.0], [0.0, 0.0205], [0.003, 0.0225], [0.023, 0.0225], [0.026, 0.0205], [0.026, 0.0]], 32)).with(&rod(perch, foot, 0.0095)).with(&turned(foot - along * 0.046, along, &[[0.0, 0.0], [0.0, 0.0110], [0.004, 0.0135], [0.040, 0.0135], [0.044, 0.0]], 28)), Finish::Chrome, 0.5, "handlebar ~");
    // blade mirrors hung under the bar ends
    let stalk = perch + Vec3::Y * 0.016;
    let c = stalk + at(-0.030, 0.062, 0.096);
    b.rides("bar mirror ~", Mesh::sweep(&path(&[stalk, stalk + at(-0.020, 0.020, 0.050), c], 0.005), &ellipse(0.0045, 0.0085, 14), true, false, |_| x, |_| 1.0).with(&pod(&[[-0.010, 0.0, 0.0, 0.040, 0.010, 0.010, 2.2], [-0.004, 0.0, 0.0, 0.066, 0.020, 0.020, 2.6], [0.006, 0.0, 0.0, 0.070, 0.022, 0.022, 2.8], [0.008, 0.0, 0.0, 0.066, 0.020, 0.020, 2.8]], 10, 56).moved(c + x * 0.030)), Finish::Chrome, 0.35, "handlebar ~");
    b.rides("bar mirror glass ~", boxed(c + x * 0.030 + at(0.0092, 0.0, 0.0), [0.060, 0.016, 0.0010], 0.0008), Finish::Mirror, 0.04, "handlebar ~");
    b.rides("bar hoses", cable(&[foot - along * 0.046, foot - along * 0.100 + at(0.0, 0.0, 0.004), g(0.100, 0.040, 0.030), HEAD.leg(0.880, 0.070), HEAD.leg(0.760, 0.150), at(0.190, 0.158, 0.560), at(0.130, 0.105, 0.440)], 0.0040).with(&cable(&[(foot - along * 0.046) * Vec3::new(-1.0, 1.0, 1.0), g(-0.200, 0.070, 0.070), g(-0.070, 0.020, 0.040), at(0.660, -0.050, 0.850), at(0.780, -0.080, 0.740), at(0.840, -0.140, 0.680)], 0.0040)), Finish::Steel, 0.3, "handlebar middle");
    let lamp = at(0.392, 0.0, 0.812);
    headlamp(b, lamp, at(-1.0, 0.0, -0.05).normalize(), 0.0720, Finish::Chrome, "stem lower yoke");
    b.rides("headlamp peak", turned(lamp + at(-0.008, 0.0, 0.0), at(-1.0, 0.0, -0.05), &[[0.0, 0.0775], [0.034, 0.0765], [0.034, 0.0745], [0.0, 0.0755]], 60).keep(|p| 0.836 - p.y), Finish::Gold, 0.1, "stem lower yoke");
    b.rides("headlamp bracket", rod(lamp + at(0.040, 0.0, -0.066), HEAD.leg(0.788, 0.0) - HEAD.ahead() * 0.020, 0.0110).with(&blob(Vec3::splat(0.019)).moved(lamp + at(0.040, 0.0, -0.066))), Finish::Chrome, 0.4, "stem lower yoke");
}

/// The big twin: polished cases, black finned barrels at forty-five degrees, gold rod tubes and
/// ribbed covers over the valves.
fn engine(b: &mut Bench) {
    let x = Vec3::X;
    let g = "engine";
    let c = at(CRANK[0], 0.0, CRANK[1]);
    let round = |r: f32, k: f32| -> Vec<[f32; 2]> { (0..20).map(|i| { let a = (-28.0 + 236.0 * i as f32 / 19.0).to_radians(); [CRANK[0] + r * a.cos(), CRANK[1] - r * 0.92 * a.sin()] }).chain([[CRANK[0] - 0.118 * k, CRANK[1] + 0.112 * k], [CRANK[0], CRANK[1] + 0.128 * k], [CRANK[0] + 0.118 * k, CRANK[1] + 0.112 * k]]).collect() };
    b.lump("engine crankcase", casting(&round(0.150, 1.0), -0.074, 0.074, 0.020, 0.004), Finish::Alloy, 44.0, g);
    b.inner("engine case ribs", (0..9).fold(Mesh::default(), |m, i| { let a = (200.0 + 17.5 * i as f32).to_radians(); let d = Vec3::new(0.0, a.sin(), a.cos()); m.with(&Mesh::sweep(&[c + d * 0.070, c + d * 0.146], &ellipse(0.0790, 0.0036, 24), true, false, |_| x, |_| 1.0)) }), Finish::Alloy, 1.5, g);
    b.lump("engine cam cover", casting(&[[0.868, 0.300], [0.872, 0.372], [0.910, 0.418], [0.985, 0.440], [1.060, 0.418], [1.098, 0.372], [1.102, 0.300], [1.062, 0.236], [0.985, 0.212], [0.908, 0.236]], -0.070, -0.108, 0.014, 0.006), Finish::Chrome, 4.0, g);
    let ring: Vec<Vec3> = (0..10).map(|i| { let (s, k) = (i as f32 / 10.0 * TAU).sin_cos(); at(0.985 + 0.104 * k, -0.110, 0.327 + 0.098 * s) }).collect();
    b.inner("engine cover screws", hexes(&ring, -x, 0.0042), Finish::Gold, 0.1, g);
    for (name, a) in [("front", -22.5f32), ("rear", 22.5)] {
        let (s, k) = a.to_radians().sin_cos();
        let d = at(s, 0.0, k);
        let q = d.cross(x);
        let foot = c + d * 0.122;
        let mut rows = vec![[0.0, 1.0], [0.012, 1.0], [0.014, 0.0]];
        rows.extend(fins(0.018, 0.128, 9, 0.0044));
        b.lump(&format!("engine {name} barrel"), column(foot, d, x, &rows, [0.060, 0.060, 2.0], [0.084, 0.088, 3.2]), Finish::Black, 11.0, g);
        // the edges of the fins are cut bright
        let bright: Vec<[f32; 2]> = fins(0.018, 0.128, 9, 0.0044);
        b.inner(&format!("engine {name} bright edges"), column(foot, d, x, &bright.iter().map(|r| [r[0], if r[1] > 0.5 { 1.0 } else { 0.90 }]).collect::<Vec<_>>(), [0.060, 0.060, 2.0], [0.0846, 0.0886, 3.2]).keep(|p| { let e = p - foot; let (i, j) = (e.dot(x).abs() / 0.0846, e.dot(q).abs() / 0.0886); 0.965 - (i.powf(3.2) + j.powf(3.2)).powf(1.0 / 3.2) }), Finish::Steel, 0.1, g);
        let head = foot + d * 0.130;
        let mut rows = vec![[0.0, 0.7], [0.0, 1.0], [0.010, 1.0], [0.012, 0.35]];
        rows.extend(fins(0.014, 0.074, 5, 0.0050));
        rows.extend([[0.074, 0.8], [0.080, 0.8]]);
        b.lump(&format!("engine {name} head"), column(head, d, x, &rows, [0.070, 0.066, 2.4], [0.092, 0.096, 3.4]), Finish::Black, 7.0, g);
        // valve cover in two tiers, ribbed along
        let top = head + d * 0.080;
        let tier = column(top, d, x, &[[0.0, 1.0], [0.020, 1.0], [0.024, 0.96], [0.025, 0.80], [0.044, 0.78], [0.056, 0.66], [0.060, 0.40], [0.061, 0.0]], [0.0, 0.0, 3.6], [0.090, 0.078, 3.6]);
        let ribs = (-3..=3).fold(Mesh::default(), |m, i| m.with(&Mesh::sweep(&[top + d * 0.055 + q * (0.0135 * i as f32) - x * 0.052, top + d * 0.055 + q * (0.0135 * i as f32) + x * 0.052], &ellipse(0.0034, 0.0085, 10), true, false, |_| q, |_| 1.0)));
        b.lump(&format!("engine {name} valve cover"), tier.with(&ribs), Finish::Chrome, 3.2, g);
        b.inner(&format!("engine {name} cover bolts"), hexes(&[(-1.0f32, -1.0f32), (1.0, -1.0), (-1.0, 1.0), (1.0, 1.0), (0.0, 1.0), (0.0, -1.0)].map(|(i, j)| top + d * 0.024 + x * (0.079 * i) + q * (0.066 * j)), d, 0.0048), Finish::Gold, 0.1, g);
        // rods in gold tubes on the right
        let mut tubes = Mesh::default();
        for j in [-0.021f32, 0.021] {
            let from = c + at(s * 0.10, -0.088, 0.106 * k) + q * (j * 0.75);
            let to = top + q * j - x * 0.078;
            tubes.add(&turned(from, to - from, &[[0.0, 0.0], [0.0, 0.0135], [0.012, 0.0135], [0.014, 0.0090], [0.080, 0.0088], [0.082, 0.0120], [0.100, 0.0120], [0.102, 0.0088], [from.distance(to), 0.0088]], 24));
        }
        b.inner(&format!("engine {name} rod tubes"), tubes, Finish::Gold, 0.5, g);
        let plug = head + d * 0.036 + x * 0.084 + q * 0.028;
        b.inner(&format!("engine {name} plug lead"), turned(plug, x, &[[0.0, 0.0], [0.0, 0.0100], [0.014, 0.0100], [0.016, 0.0080], [0.036, 0.0080], [0.040, 0.0]], 18).with(&cable(&[plug + x * 0.036, plug + x * 0.050 - Vec3::Y * 0.010, at(CRANK[0] + 0.10 * s, 0.130, 0.560), at(CRANK[0] + 0.05 * s, 0.108, 0.520)], 0.0042)), Finish::Second, 0.12, g);
    }
    // coil in the notch on the left, a finned oil filter ahead of the cases
    b.inner("engine coil", boxed(at(0.985, 0.090, 0.530), [0.024, 0.030, 0.038], 0.008).with(&hexes(&[at(0.965, 0.116, 0.548), at(1.005, 0.116, 0.548)], x, 0.0050)), Finish::Chrome, 1.0, g);
    let mut rows = vec![[0.0, 0.0], [0.0, 0.032], [0.006, 0.036]];
    for i in 0..7 {
        let l = 0.008 + 0.010 * i as f32;
        rows.extend([[l, 0.030], [l + 0.004, 0.030], [l + 0.0045, 0.0375], [l + 0.0095, 0.0375]]);
    }
    rows.extend([[0.082, 0.032], [0.088, 0.018], [0.089, 0.0]]);
    b.lump("engine oil filter", turned(at(0.842, 0.0, 0.250), at(-1.0, 0.0, 0.10), &rows, 48), Finish::Chrome, 1.0, g);
    b.bolt_once("frame down tube", "engine crankcase", at(0.800, 0.0, 0.180), 40.0);
    b.bolt("frame rail ~", "engine crankcase", at(1.000, 0.096, 0.130), 45.0);
    b.bolt_once("frame spine", "engine rear valve cover", at(1.110, 0.0, 0.765), 26.0);
    b.bolt_once("frame spine", "engine front valve cover", at(0.850, 0.0, 0.790), 26.0);
}

/// The blower stands on the right of the engine, driven by a toothed belt from the crank, with its
/// carburettor and a long filter reaching forward and a fat pipe back into the notch.
fn blower(b: &mut Bench) {
    let x = Vec3::X;
    let g = "engine";
    let c = at(1.000, -0.160, 0.485);
    let mut rows = vec![[0.0, 0.7], [0.0, 1.0], [0.012, 1.0], [0.014, 0.2]];
    rows.extend(fins(0.016, 0.158, 13, 0.0048));
    rows.extend([[0.160, 1.0], [0.172, 1.0], [0.174, 0.7]]);
    b.lump("engine blower", column(c, Vec3::Y, x, &rows, [0.044, 0.060, 3.0], [0.054, 0.074, 3.4]), Finish::Black, 9.0, g);
    let posts: Vec<Vec3> = [(-1.0f32, -1.0f32), (1.0, -1.0), (-1.0, 1.0), (1.0, 1.0)].iter().map(|(i, j)| c + at(0.060 * i, 0.043 * j, 0.0)).collect();
    b.inner("engine blower ribs", posts.iter().fold(Mesh::default(), |m, p| m.with(&rod(*p, *p + Vec3::Y * 0.174, 0.0062)).with(&hex(*p + Vec3::Y * 0.186, Vec3::Y, 0.0062))).with(&[-0.026f32, 0.0, 0.026].iter().fold(Mesh::default(), |m, u| m.with(&boxed(c + at(*u, -0.053, 0.087), [0.0042, 0.080, 0.0045], 0.002)))), Finish::Chrome, 0.9, g);
    b.lump("engine blower lid", column(c + Vec3::Y * 0.174, Vec3::Y, x, &[[0.0, 1.0], [0.010, 1.0], [0.014, 0.95], [0.024, 0.78], [0.034, 0.44], [0.037, 0.0]], [0.0, 0.0, 3.0], [0.054, 0.074, 3.4]), Finish::Chrome, 1.0, g);
    // the pipe from its lid over into the V
    b.inner("engine blower pipe", Mesh::tube(&path(&[c + at(0.0, 0.020, 0.150), at(0.992, -0.095, 0.640), at(0.985, -0.040, 0.600), at(0.985, 0.0, 0.540)], 0.005), 0.0270, 30).with(&rod(at(0.915, 0.0, 0.555), at(1.055, 0.0, 0.555), 0.0230)), Finish::Chrome, 1.4, g);
    // belt from the crank up to the blower
    let line = -0.2060;
    let (lo, hi) = ([-0.985, 0.327, 0.0560f32], [-1.000, 0.500, 0.0330f32]);
    let pulley = |p: [f32; 3], n: usize| {
        let mut m = Mesh::grid(8, n * 8, |a, t| {
            let k = t * n as f32;
            let r = p[2] - 0.0030 * ease(0.35, 0.60, (k.rem_euclid(1.0) - 0.5).abs() * 2.0);
            let (s, q) = (t * TAU).sin_cos();
            Vec3::new(0.034 * (a - 0.5), p[1] + r * s, p[0] + r * q)
        }).weld(1e-6);
        for s in [1.0f32, -1.0] {
            m.add(&turned(Vec3::new(0.017 * s, p[1], p[0]), x * s, &[[0.0, 0.0], [0.0, p[2] + 0.004], [0.003, p[2] + 0.004], [0.003, 0.0]], 60));
        }
        m.moved(x * line)
    };
    b.inner("engine blower pulleys", pulley(lo, 34).with(&pulley(hi, 20)), Finish::Gold, 1.6, g);
    b.inner("engine blower belt", belt(&[lo, hi], line, 0.0145, 0.0038), Finish::Rubber, 0.3, g);
    b.inner("engine blower shafts", rod(Vec3::new(-0.10, lo[1], lo[0]), Vec3::new(-0.236, lo[1], lo[0]), 0.012).with(&rod(Vec3::new(-0.15, hi[1], hi[0]), Vec3::new(-0.234, hi[1], hi[0]), 0.010)), Finish::Steel, 0.8, g);
    let star = |p: [f32; 3], r: f32| {
        let o = Vec3::new(line - 0.021, p[1], p[0]);
        (0..6).fold(turned(o, -x, &[[0.0, r], [0.006, r], [0.009, r * 0.90], [0.005, r * 0.80], [0.0, r * 0.78]], 60).with(&turned(o, -x, &[[0.0, 0.0], [0.0, r * 0.40], [0.010, r * 0.36], [0.015, r * 0.18], [0.016, 0.0]], 40)), |m, i| {
            let (s, k) = (i as f32 / 6.0 * TAU).sin_cos();
            m.with(&hex(o - x * 0.006 + Vec3::new(0.0, r * 0.60 * k, r * 0.60 * s), -x, 0.0046))
        })
    };
    b.inner("engine blower caps", star(lo, 0.0560).with(&star(hi, 0.0330)), Finish::Chrome, 0.5, g);
    // carburettor and the pierced cone
    let k = at(0.918, -0.160, 0.606);
    let d = at(-1.0, -0.10, 0.04).normalize();
    b.inner("engine carburettor", turned(k + at(0.030, 0.0, 0.0), d, &[[0.0, 0.0], [0.0, 0.034], [0.010, 0.034], [0.012, 0.026], [0.028, 0.026], [0.030, 0.032], [0.066, 0.032], [0.070, 0.038], [0.080, 0.038], [0.080, 0.0]], 44).with(&turned(k + at(-0.018, -0.006, -0.066), Vec3::Y, &[[0.0, 0.0], [0.0, 0.020], [0.004, 0.026], [0.040, 0.027], [0.044, 0.022], [0.050, 0.0]], 36)).with(&boxed(k + at(-0.020, -0.010, 0.034), [0.020, 0.014, 0.024], 0.006)), Finish::Chrome, 2.4, g);
    let n = k + d * 0.050;
    let r = |a: f32| 0.046 - 0.019 * a.powf(1.5);
    let long = 0.190;
    b.inner("engine filter gauze", turned(n, d, &(0..=20).map(|i| { let a = i as f32 / 20.0; [long * a, r(a) - 0.0040] }).chain([[long, 0.0]]).collect::<Vec<_>>(), 48), Finish::Red, 0.2, g);
    let skin = Mesh::grid(120, 240, |a, t| { let (s, q) = (t * TAU).sin_cos(); Vec3::new(r(a) * s, r(a) * q, long * a) }).weld(1e-6).keep(|p| {
        // three rings of long slots
        let a = p.z / long;
        let ring = ((a - 0.08) / 0.29).floor().clamp(0.0, 2.0);
        let mid = 0.08 + 0.29 * (ring + 0.5);
        let t = (p.x.atan2(p.y) / TAU * 12.0 + 0.5 * ring).rem_euclid(1.0) - 0.5;
        let w = 0.19 - (t * t + ((a - mid) / 0.62).powi(2)).sqrt() * 0.9;
        (w * 0.05).clamp(-0.02, 0.02)
    });
    let turn = bevy_math::Quat::from_rotation_arc(Vec3::Z, d);
    b.inner("engine filter", outward(skin.thick(0.0018)).turned(turn).moved(n).with(&turned(n + d * long, d, &[[-0.004, 0.0], [-0.004, r(1.0) + 0.002], [0.004, r(1.0) + 0.003], [0.012, r(1.0) * 0.8], [0.018, r(1.0) * 0.4], [0.020, 0.0]], 44)).with(&turned(n, d, &[[-0.006, 0.0], [-0.006, 0.047], [0.004, 0.049], [0.008, 0.047], [0.008, 0.0]], 48)), Finish::Chrome, 0.6, g);
    b.inner("engine blower hoses", cable(&[c + at(0.060, -0.020, 0.020), at(1.110, -0.170, 0.470), at(1.180, -0.120, 0.440), at(1.260, -0.090, 0.420)], 0.0060).with(&cable(&[k + at(-0.020, 0.010, -0.070), at(0.880, -0.110, 0.500), at(0.900, -0.050, 0.640), at(0.930, -0.030, 0.800)], 0.0052)), Finish::Steel, 0.3, g);
}

/// A toothed or flat belt round two wheels (u is negative z): z, height, radius.
fn belt(w: &[[f32; 3]; 2], y: f32, half: f32, thick: f32) -> Mesh {
    let [a, b] = w.map(|p| Vec3::new(0.0, p[1], p[0]));
    let (ra, rb) = (w[0][2] + 0.5 * thick, w[1][2] + 0.5 * thick);
    let d = (b - a).normalize();
    let q = Vec3::X.cross(d);
    // where the straight runs leave the wheels
    let t = ((ra - rb) / a.distance(b)).asin();
    let arc = |c: Vec3, r: f32, from: f32, to: f32| (0..=24).map(move |i| { let g = from + (to - from) * i as f32 / 24.0; c + (q * g.cos() + d * g.sin()) * r });
    let mut l: Vec<Vec3> = arc(b, rb, t, PI - t).collect();
    l.extend(arc(a, ra, PI - t, TAU + t));
    let n = l.len();
    let run: Vec<Vec3> = (0..n).flat_map(|i| { let (p, r) = (l[i], l[(i + 1) % n]); let k = (p.distance(r) / 0.008).ceil().max(1.0) as usize; (0..k).map(move |j| p.lerp(r, j as f32 / k as f32)) }).collect();
    let m = run.len();
    let mid = (a + b) * 0.5;
    outward(Mesh::grid(m, 4, |s, v| {
        let i = (s * m as f32).round() as usize % m;
        let (p, e) = (run[i], run[(i + 1) % m] - run[(i + m - 1) % m]);
        let mut out = e.cross(Vec3::X).normalize();
        if out.dot(p - mid) < 0.0 && out.dot(p - a) < 0.0 && out.dot(p - b) < 0.0 {
            out = -out;
        }
        let j = (v * 4.0).round() as usize % 4;
        let (o, h) = [(0.5, -1.0), (0.5, 1.0), (-0.5, 1.0), (-0.5, -1.0)][j];
        p + out * (o * thick) + Vec3::X * (y + h * half)
    }).weld(1e-6))
}

/// Open belt to the clutch on the left under a pierced cover, six speeds, chain on the right.
fn drive(b: &mut Bench, rear: Vec3) {
    let x = Vec3::X;
    let g = "gearbox";
    b.lump("gearbox", casting(&[[1.215, 0.235], [1.210, 0.420], [1.250, 0.452], [1.390, 0.446], [1.420, 0.400], [1.415, 0.240], [1.380, 0.212], [1.250, 0.212]], -0.096, 0.090, 0.022, 0.006), Finish::Alloy, 26.0, g);
    b.lump("gearbox lid", casting(&[[1.232, 0.262], [1.232, 0.396], [1.270, 0.426], [1.360, 0.424], [1.396, 0.390], [1.396, 0.262], [1.360, 0.234], [1.270, 0.234]], -0.094, -0.118, 0.010, 0.004), Finish::Chrome, 2.0, g);
    b.inner("gearbox screws", hexes(&[[1.244, 0.290], [1.244, 0.372], [1.286, 0.412], [1.346, 0.410], [1.384, 0.372], [1.384, 0.286], [1.346, 0.246], [1.282, 0.246]].map(|p| at(p[0], -0.120, p[1])), -x, 0.0042), Finish::Gold, 0.1, g);
    b.bolt("frame rail ~", "gearbox", at(1.260, 0.100, 0.180), 40.0);
    b.bolt("frame rail ~", "gearbox", at(1.400, 0.104, 0.180), 40.0);
    b.bolt_once("engine crankcase", "gearbox", at(1.170, 0.0, 0.330), 60.0);
    let wheels = [[-CRANK[0], CRANK[1], 0.0640f32], [-CLUTCH[0], CLUTCH[1], 0.1040]];
    let drum = |p: [f32; 3], teeth: usize| {
        Mesh::grid(6, teeth * 8, |a, t| {
            let k = t * teeth as f32;
            let r = p[2] - 0.0034 * ease(0.35, 0.60, (k.rem_euclid(1.0) - 0.5).abs() * 2.0);
            let (s, q) = (t * TAU).sin_cos();
            Vec3::new(BELT + 0.078 * (a - 0.5), p[1] + r * s, p[0] + r * q)
        }).weld(1e-6)
    };
    let face = |p: [f32; 3], inn: f32| [1.0f32, -1.0].iter().fold(Mesh::default(), |m, s| m.with(&turned(Vec3::new(BELT + 0.039 * s, p[1], p[0]), x * *s, &[[0.0, inn], [0.0, p[2] + 0.004], [0.003, p[2] + 0.004], [0.003, inn]], 72)));
    b.lump("primary pulleys", drum(wheels[0], 40).with(&drum(wheels[1], 66)).with(&face(wheels[0], 0.0)).with(&face(wheels[1], 0.060)), Finish::Gold, 5.0, "primary");
    b.inner("primary belt", belt(&wheels, BELT, 0.0370, 0.0046), Finish::Rubber, 0.6, "primary");
    let c = at(CLUTCH[0], BELT, CLUTCH[1]);
    let mut plates = turned(c, x, &[[-0.030, 0.0], [-0.030, 0.092], [0.030, 0.092], [0.034, 0.088], [0.040, 0.088], [0.044, 0.082], [0.044, 0.050], [0.054, 0.046], [0.056, 0.020], [0.062, 0.018], [0.064, 0.0]], 72);
    for i in 0..6 {
        let (s, k) = (i as f32 / 6.0 * TAU).sin_cos();
        let p = c + Vec3::new(0.044, 0.066 * k, 0.066 * s);
        plates.add(&crate::kit::coil(p, p + x * 0.016, 0.0095, 0.0022, 3.0));
        plates.add(&hex(p + x * 0.014, x, 0.0062));
    }
    b.inner("primary clutch", plates.with(&turned(at(CRANK[0], BELT + 0.040, CRANK[1]), x, &[[0.0, 0.0], [0.0, 0.040], [0.008, 0.038], [0.012, 0.022], [0.022, 0.020], [0.024, 0.0]], 6)), Finish::Chrome, 5.0, "primary");
    // back plate and the cover, a ring of polished plate with leaves cut out of it
    let hull = |grow: f32| -> Vec<[f32; 2]> {
        let mut v = vec![];
        for (p, r, from) in [(CRANK, 0.0720 + grow, PI * 0.5), (CLUTCH, 0.1130 + grow, -PI * 0.5)] {
            for i in 0..=14 {
                let a = from + PI * i as f32 / 14.0;
                v.push([p[0] + r * a.cos(), p[1] + r * a.sin()]);
            }
        }
        v
    };
    b.lump("primary plate", casting(&hull(0.012), 0.096, 0.112, 0.004, 0.0), Finish::Black, 3.6, "primary");
    let y = 0.2310;
    let mut cover = Mesh::default();
    let edge = hull(0.0);
    let m = edge.len();
    let l: Vec<Vec3> = (0..=m).map(|i| at(edge[i % m][0], y, edge[i % m][1])).collect();
    cover.add(&Mesh::sweep(&path(&l, 0.006), &ellipse(0.0060, 0.0200, 22), true, false, |_| Vec3::X, |_| 1.0));
    let bow = |keys: &[[f32; 2]], w: f32| Mesh::sweep(&path(&keys.iter().map(|p| at(p[0], y + 0.001, p[1])).collect::<Vec<_>>(), 0.005), &ellipse(0.0055, w * 1.9, 20), true, false, |_| Vec3::X, |t| 1.0 - 0.45 * (t * PI).sin());
    cover.add(&bow(&[[0.918, 0.345], [1.000, 0.362], [1.090, 0.330], [1.180, 0.262], [1.250, 0.258]], 0.0130));
    cover.add(&bow(&[[0.960, 0.253], [1.010, 0.300], [1.090, 0.370], [1.170, 0.424], [1.240, 0.442]], 0.0130));
    cover.add(&bow(&[[1.205, 0.310], [1.262, 0.332], [1.312, 0.352], [1.370, 0.372], [1.420, 0.390]], 0.0120));
    cover.add(&bow(&[[1.290, 0.460], [1.300, 0.400], [1.312, 0.352], [1.326, 0.300], [1.340, 0.244]], 0.0120));
    cover.add(&turned(at(CLUTCH[0], y - 0.004, CLUTCH[1]), x, &[[0.0, 0.0], [0.0, 0.036], [0.008, 0.036], [0.013, 0.028], [0.011, 0.020], [0.017, 0.010], [0.018, 0.0]], 52));
    b.inner("primary cover", cover, Finish::Chrome, 2.4, "primary");
    b.inner("primary cover posts", [[0.915, 0.320], [0.985, 0.250], [1.312, 0.236], [1.424, 0.352], [1.312, 0.466], [0.985, 0.393]].iter().fold(Mesh::default(), |m, p| m.with(&rod(at(p[0], 0.104, p[1]), at(p[0], y, p[1]), 0.0060)).with(&hex(at(p[0], y + 0.006, p[1]), x, 0.0062))), Finish::Gold, 0.5, "primary");
    b.bolt_once("engine crankcase", "primary plate", at(CRANK[0], 0.086, CRANK[1]), 60.0);
    b.bolt_once("engine crankcase", "primary plate", at(CRANK[0] + 0.080, 0.086, CRANK[1]), 60.0);
    b.bolt_once("gearbox", "primary plate", at(CLUTCH[0], 0.092, CLUTCH[1]), 60.0);
    b.bolt_once("gearbox", "primary plate", at(CLUTCH[0], 0.092, CLUTCH[1] - 0.080), 60.0);
    // chain, and the sprocket that is a brake as well
    let gear = at(1.345, CHAIN, 0.336);
    b.inner("gearbox sprocket", sprocket(24, PITCH, 0.0, 0.008, 0).moved(gear).with(&rod(gear, gear + x * 0.090, 0.018)), Finish::Steel, 1.0, g);
    b.inner("rear sprocket", sprocket(48, PITCH, 0.088, 0.008, 12).moved(rear + x * CHAIN), Finish::Steel, 2.4, "rear wheel");
    let arms = (0..5).fold(turned(rear + x * (CHAIN + 0.052), -x, &[[0.0, 0.0], [0.0, 0.050], [0.044, 0.044], [0.050, 0.0]], 48), |m, i| { let (s, c) = (i as f32 / 5.0 * TAU).sin_cos(); m.with(&rod(rear + Vec3::new(CHAIN + 0.018, 0.034 * c, 0.034 * s), rear + Vec3::new(CHAIN + 0.006, 0.097 * c, 0.097 * s), 0.0085)) });
    b.inner("rear sprocket carrier", arms, Finish::Chrome, 0.8, "rear wheel");
    b.inner("chain", chain(&[[BASE, rear.y, pitch_r(48, PITCH)], [1.345, 0.336, pitch_r(24, PITCH)]], CHAIN, PITCH, 0.0110), Finish::Gold, 2.8, "rear wheel");
    calliper(b, "rear calliper", rear + x * CHAIN + at(0.086, 0.0, 0.058), at(0.086, 0.0, 0.058), 0.042, 2, Finish::Chrome, "rear axle plates right");
}

fn exhaust(b: &mut Bench) {
    let x = Vec3::X;
    let steel = tube_steel();
    // two great pipes that dip and rise side by side, tanned where they leave the heads
    let front = [at(0.852, -0.086, 0.606), at(0.805, -0.120, 0.596), at(0.772, -0.168, 0.530), at(0.772, -0.196, 0.400), at(0.806, -0.204, 0.270), at(0.900, -0.262, 0.196), at(1.060, -0.266, 0.178), at(1.260, -0.250, 0.200), at(1.480, -0.248, 0.196), at(1.700, -0.258, 0.168), at(1.900, -0.262, 0.180), at(2.060, -0.262, 0.222)];
    let rear = [at(1.118, -0.086, 0.606), at(1.170, -0.120, 0.596), at(1.200, -0.168, 0.530), at(1.186, -0.196, 0.430), at(1.200, -0.222, 0.330), at(1.300, -0.246, 0.290), at(1.480, -0.248, 0.292), at(1.700, -0.258, 0.262), at(1.900, -0.262, 0.272), at(2.090, -0.262, 0.318)];
    for (name, keys, kg, cyl) in [("exhaust front pipe", &front[..], 4.6f32, "engine front head"), ("exhaust rear pipe", &rear[..], 3.6, "engine rear head")] {
        let l = path(keys, 0.008);
        // small at the port, swelling where they lie side by side
        let m = Mesh::sweep(&l, &ellipse(1.0, 1.0, 32), false, false, |_| x, |t| 0.0245 + 0.0205 * ease(0.26, 0.52, t));
        b.sheet(name, outward(m.thick(0.0016)), Finish::Chrome, 1.6, kg, &steel);
        let n = l.len();
        let hot: Vec<Vec3> = l[1..n * 3 / 10].to_vec();
        b.rides(&format!("{name} heat"), Mesh::sweep(&hot, &ellipse(1.0, 1.0, 32), false, false, |_| x, |_| 0.0254).thick(0.0004), Finish::Titanium, 0.05, name);
        b.rides(&format!("{name} flange"), turned(keys[0] + (keys[1] - keys[0]).normalize() * 0.010, keys[1] - keys[0], &[[0.0, 0.0], [0.0, 0.036], [0.008, 0.036], [0.010, 0.030], [0.016, 0.028]], 40), Finish::Chrome, 0.2, name);
        let end = l[n - 1];
        let d = (l[n - 1] - l[n - 4]).normalize();
        b.rides(&format!("{name} lip"), turned(end, d, &[[-0.020, 0.0452], [-0.020, 0.0485], [0.002, 0.0490], [0.006, 0.0460], [0.002, 0.0425], [-0.020, 0.0420]], 48), Finish::Gold, 0.2, name);
        b.rides(&format!("{name} inside"), turned(end - d * 0.030, d, &[[0.0, 0.0], [0.001, 0.0430]], 40), Finish::Black, 0.02, name);
        b.bolt_once(name, cyl, keys[0], 12.0);
        b.bolt_once(name, "gearbox", at(1.330, -0.200, keys[keys.len() / 2].y.min(0.25)), 12.0);
        b.bolt_once(name, "frame rail right", at(1.860, -0.210, 0.240), 14.0);
    }
    b.rides("exhaust hanger", casting(&[[1.830, 0.200], [1.835, 0.262], [1.900, 0.280], [1.925, 0.230], [1.900, 0.190]], -0.196, -0.216, 0.004, 0.0), Finish::Chrome, 0.4, "frame rail right");
}

fn bodywork(b: &mut Bench, front: Vec3, rear: Vec3) {
    let x = Vec3::X;
    let steel = metal(1.9e8, 3.2e8, 0.35);
    b.stage = 4;
    // the tank: thick at the head, one long falling line, hollowed for the knees
    let rows = [[0.606, 0.0, 0.905, 0.018, 0.020, 0.018, 2.0], [0.625, 0.0, 0.912, 0.076, 0.062, 0.046, 2.3], [0.690, 0.0, 0.914, 0.156, 0.110, 0.098, 2.6], [0.800, 0.0, 0.898, 0.190, 0.122, 0.112, 2.7], [0.930, 0.0, 0.862, 0.182, 0.110, 0.094, 2.6], [1.070, 0.0, 0.802, 0.140, 0.082, 0.068, 2.4], [1.210, 0.0, 0.718, 0.092, 0.056, 0.048, 2.3], [1.330, 0.0, 0.634, 0.074, 0.040, 0.036, 2.2], [1.415, 0.0, 0.572, 0.050, 0.024, 0.024, 2.1], [1.440, 0.0, 0.556, 0.012, 0.006, 0.008, 2.0]];
    let shell = pod(&rows, 120, 100);
    // the crown of the tank above a place
    let crown = |u: f32| shell.points.iter().filter(|p| p.x.abs() < 0.02 && (p.z + u).abs() < 0.012).map(|p| p.y).fold(0.0, f32::max);
    let (cap, clock) = (at(0.752, 0.0, crown(0.752) + 0.002), at(0.900, 0.0, crown(0.900) + 0.002));
    b.sheet("tank", shell, Finish::Paint, 1.4, 19.0, &steel);
    // colour that streams back from the head in three tongues, each in a gold line
    let fine = pod(&rows, 380, 300);
    let mid = |u: f32| 0.918 - 0.05 * (u - 0.63) - 0.62 * (u - 0.63).max(0.0).powf(1.55);
    let tongue = move |p: Vec3, k: f32| {
        let (u, side) = (-p.z, p.x.abs());
        let one = |off: f32, from: f32, to: f32, half: f32, wave: f32| {
            let t = ((u - from) / (to - from)).clamp(0.0, 1.0);
            let c = mid(u) + off * (1.0 - 0.55 * t) + wave * (t * TAU * 1.1).sin();
            let h = half * ease(0.0, 0.10, t) * (1.0 - t).powf(0.85);
            (p.y - c).abs() - h + if u < from || u > to { 0.02 } else { 0.0 }
        };
        let d = one(0.036, 0.640, 1.330, 0.0200, 0.010).min(one(-0.010, 0.625, 1.400, 0.0170, -0.009)).min(one(-0.052, 0.660, 1.180, 0.0150, 0.008));
        (d - k).max(0.020 - side)
    };
    b.rides("tank flames", fine.clone().offset(0.0008).keep(move |p| tongue(p, 0.0).clamp(-0.01, 0.01)), Finish::Second, 0.05, "tank");
    b.rides("tank flame lines", fine.offset(0.0012).keep(move |p| tongue(p, 0.0022).max(-tongue(p, 0.0)).clamp(-0.01, 0.01)), Finish::Gold, 0.02, "tank");
    let n = at(0.13, 0.0, 1.0).normalize();
    b.rides("tank cap", turned(cap, n, &[[-0.010, 0.0], [-0.008, 0.044], [0.002, 0.045], [0.006, 0.040], [0.006, 0.034], [0.014, 0.030], [0.016, 0.018], [0.013, 0.012], [0.018, 0.0]], 60).with(&hexes(&(0..6).map(|i| { let (s, c) = (i as f32 / 6.0 * TAU).sin_cos(); cap + n * 0.005 + Vec3::new(0.037 * s, 0.0, 0.037 * c) }).collect::<Vec<_>>(), n, 0.0030)), Finish::Chrome, 0.4, "tank");
    // a clock let into the tank behind the cap
    let q = at(0.30, 0.0, 1.0).normalize();
    b.rides("tank clock ring", turned(clock, q, &[[-0.012, 0.038], [0.006, 0.039], [0.010, 0.036], [0.010, 0.033], [0.005, 0.032]], 56), Finish::Gold, 0.1, "tank");
    b.rides("tank clock face", turned(clock, q, &[[0.004, 0.034], [0.005, 0.032], [0.0052, 0.0]], 56), Finish::Dial, 0.2, "tank");
    b.rides("tank clock hand", rod(clock + q * 0.0068, clock + q * 0.0068 + at(-0.014, 0.018, 0.004), 0.0010), Finish::Red, 0.01, "tank");
    b.bolt("tank", "frame spine", at(0.740, 0.0, 0.905), 14.0);
    b.bolt("tank", "frame spine", at(1.200, 0.0, 0.745), 14.0);
    b.bolt("tank", "frame spine", at(1.390, 0.0, 0.575), 10.0);
    // saddle: a thin pad in the hollow, rising up the mudguard, stitched in ribs
    let seat = pod(&[[1.350, 0.0, 0.612, 0.030, 0.006, 0.008, 2.2], [1.370, 0.0, 0.604, 0.070, 0.014, 0.016, 2.6], [1.440, 0.0, 0.572, 0.118, 0.022, 0.022, 3.0], [1.520, 0.0, 0.572, 0.146, 0.024, 0.024, 3.2], [1.600, 0.0, 0.606, 0.146, 0.026, 0.026, 3.2], [1.680, 0.0, 0.664, 0.118, 0.022, 0.024, 3.0], [1.728, 0.0, 0.703, 0.060, 0.010, 0.014, 2.6], [1.738, 0.0, 0.712, 0.014, 0.004, 0.006, 2.2]], 160, 80)
        .map(|p| { let u = -p.z; let up = ease(-0.004, 0.010, p.y - (0.590 + 0.55 * (u - 1.52).max(0.0))); p - Vec3::Y * (0.0055 * up * ((u * TAU / 0.036).cos() * 0.5 + 0.5).powi(6) * ease(1.36, 1.42, u) * ease(1.72, 1.66, u)) });
    b.sheet("saddle", seat, Finish::Leather, 4.0, 3.6, &plastic());
    b.bolt_once("saddle", "frame spine", at(1.420, 0.0, 0.552), 10.0);
    b.bolt("saddle", "frame upper stay ~", at(1.560, 0.110, 0.560), 9.0);
    // oil tank wrapped round the post
    b.lump("oil tank", pod(&[[1.430, 0.0, 0.450, 0.020, 0.050, 0.030, 2.4], [1.442, 0.0, 0.450, 0.090, 0.072, 0.066, 2.8], [1.500, 0.0, 0.446, 0.126, 0.080, 0.092, 3.0], [1.580, 0.0, 0.440, 0.140, 0.070, 0.096, 3.0], [1.640, 0.0, 0.430, 0.136, 0.054, 0.080, 2.8], [1.660, 0.0, 0.428, 0.060, 0.030, 0.040, 2.4]], 60, 90), Finish::Paint, 8.0, "oil tank");
    b.inner("oil tank cap", turned(at(1.520, -0.130, 0.460), -x, &[[0.0, 0.0], [0.0, 0.024], [0.006, 0.024], [0.010, 0.018], [0.014, 0.016], [0.016, 0.0]], 40).both(), Finish::Gold, 0.2, "oil tank");
    b.bolt_once("frame post", "oil tank", at(1.475, 0.0, 0.420), 14.0);
    b.bolt("frame upper stay ~", "oil tank", at(1.560, 0.126, 0.500), 14.0);
    // mudguards hug the tyres
    let r = Guard { hub: rear, from: 24.0, to: 158.0, rows: &[[24.0, 0.366, 0.150, 0.300], [45.0, 0.366, 0.166, 0.255], [80.0, 0.367, 0.168, 0.235], [115.0, 0.368, 0.168, 0.240], [140.0, 0.374, 0.160, 0.275], [158.0, 0.392, 0.128, 0.335]], crown: 0.052 };
    b.sheet("rear mudguard", r.mesh().thick(0.0018), Finish::Paint, 1.8, 9.0, &steel);
    b.bolt("rear mudguard", "frame upper stay ~", at(1.780, 0.178, 0.470), 16.0);
    b.bolt("rear mudguard", "frame upper stay ~", at(1.900, 0.180, 0.420), 16.0);
    let fly = |p: Vec3, k: f32| {
        let d = p - rear;
        let t = d.y.atan2(-d.z).to_degrees();
        let a = ((t + 0.0) / 150.0).clamp(0.0, 1.0);
        let e = d.y.hypot(d.z);
        let c = 0.300 + 0.014 * (a * TAU * 1.2).sin();
        let one = |off: f32, h: f32, end: f32| (e - c - off).abs() - h * ease(0.05, 0.22, a) * ease(end, end - 0.45, a);
        (one(0.014, 0.0150, 0.98).min(one(-0.026, 0.0110, 0.80)) - k).max(0.100 - p.x.abs())
    };
    let skin = Guard { hub: rear, from: 24.0, to: 158.0, rows: r.rows, crown: r.crown }.mesh().refine(0.006);
    let lift = |o: f32| skin.clone().map(move |p| p + x * (o * p.x.signum()));
    b.rides("rear mudguard flames", lift(0.0018).keep(move |p| fly(p, 0.0).clamp(-0.01, 0.01)), Finish::Second, 0.05, "rear mudguard");
    b.rides("rear mudguard flame lines", lift(0.0023).keep(move |p| fly(p, 0.0022).max(-fly(p, 0.0)).clamp(-0.01, 0.01)), Finish::Gold, 0.02, "rear mudguard");
    b.rides("rear mudguard struts ~", Mesh::sweep(&path(&[at(1.960, 0.196, 0.390), at(2.010, 0.186, 0.520), at(2.050, 0.176, 0.625)], 0.006), &ellipse(0.0050, 0.0130, 16), true, false, |_| x, |t| 1.2 - 0.3 * t), Finish::Chrome, 0.6, "frame upper stay ~");
    // tail lamp let into the edge of the guard, plate on the left axle
    let (s, c) = 150.0f32.to_radians().sin_cos();
    let tail = rear + Vec3::new(0.0, 0.384 * s, 0.384 * c);
    let out = Vec3::new(0.0, s, c);
    b.rides("tail lamp", turned(tail, out, &[[-0.010, 0.0], [-0.010, 0.036], [0.008, 0.035], [0.014, 0.030], [0.014, 0.026]], 44), Finish::Chrome, 0.2, "rear mudguard");
    b.rides("tail lamp lens", turned(tail, out, &[[0.011, 0.028], [0.018, 0.022], [0.022, 0.012], [0.023, 0.0]], 40), Finish::RedLens, 0.05, "rear mudguard");
    b.rides("number plate", boxed(at(2.190, 0.232, 0.330), [0.0020, 0.052, 0.088], 0.0015).with(&Mesh::sweep(&path(&[at(2.080, 0.214, 0.336), at(2.110, 0.228, 0.334), at(2.140, 0.229, 0.332)], 0.004), &ellipse(0.0040, 0.014, 14), true, false, |_| x, |_| 1.0)), Finish::Black, 0.5, "rear axle plates left");
    let f = Guard { hub: front, from: 48.0, to: 196.0, rows: &[[48.0, 0.360, 0.052, 0.326], [70.0, 0.363, 0.067, 0.305], [110.0, 0.364, 0.070, 0.292], [150.0, 0.366, 0.070, 0.292], [180.0, 0.370, 0.066, 0.305], [196.0, 0.380, 0.052, 0.335]], crown: 0.032 };
    b.sheet("front mudguard", f.mesh().thick(0.0016), Finish::Paint, 1.6, 2.8, &steel);
    b.rides("front mudguard line", f.strip(0.0420, 0.0465, 0.0024), Finish::Gold, 0.02, "front mudguard");
    b.rides("front mudguard flash", f.strip(0.0465, 9.0, 0.0016), Finish::Second, 0.03, "front mudguard");
    b.rides("front mudguard stays ~", rod(HEAD.leg(0.520, 0.086), at(0.060, 0.068, 0.660), 0.0070).with(&rod(HEAD.leg(0.400, 0.086), at(0.190, 0.068, 0.560), 0.0070)), Finish::Chrome, 0.3, "fork slider ~");
    b.bolt("front mudguard", "fork slider ~", HEAD.leg(0.560, 0.082), 9.0);
    b.bolt("front mudguard", "fork slider ~", HEAD.leg(0.440, 0.082), 9.0);
    controls(b);
}

/// Pegs and levers far forward, the stand, and the hoses to the oil tank.
fn controls(b: &mut Bench) {
    let x = Vec3::X;
    let arm = casting(&[[0.688, 0.170], [0.660, 0.300], [0.690, 0.334], [0.760, 0.342], [0.790, 0.312], [0.752, 0.270], [0.736, 0.160]], 0.024, 0.040, 0.005, 0.0);
    b.rides("foot control plates ~", arm.with(&rod(at(0.735, 0.030, 0.300), at(0.735, 0.140, 0.300), 0.0140)).with(&hexes(&[at(0.700, 0.042, 0.205), at(0.704, 0.042, 0.260)], x, 0.0062)), Finish::Chrome, 1.2, "frame down tube");
    b.rides("foot peg ~", peg(at(0.735, 0.140, 0.300), 0.125, 0.0190), Finish::Rubber, 0.4, "frame down tube");
    b.rides("foot peg ends ~", turned(at(0.735, 0.264, 0.300), x, &[[0.0, 0.0], [0.0, 0.021], [0.006, 0.022], [0.012, 0.016], [0.014, 0.0]], 36).with(&turned(at(0.735, 0.132, 0.300), x, &[[0.0, 0.0], [0.0, 0.021], [0.008, 0.021], [0.008, 0.0]], 36)), Finish::Gold, 0.2, "frame down tube");
    let lever = Mesh::sweep(&path(&[at(0.740, 0.112, 0.268), at(0.680, 0.128, 0.290), at(0.620, 0.150, 0.360), at(0.600, 0.160, 0.400)], 0.006), &ellipse(0.0055, 0.0120, 16), true, false, |_| x, |t| 1.2 - 0.4 * t);
    b.rides("foot lever ~", lever.with(&turned(at(0.740, 0.100, 0.268), x, &[[0.0, 0.0], [0.0, 0.017], [0.024, 0.017], [0.026, 0.012], [0.026, 0.0]], 32)), Finish::Chrome, 0.5, "frame down tube");
    b.rides("foot lever toe ~", turned(at(0.600, 0.152, 0.402), x, &[[0.0, 0.0], [0.0, 0.012], [0.004, 0.015], [0.058, 0.015], [0.062, 0.012], [0.062, 0.0]], 28), Finish::Rubber, 0.15, "frame down tube");
    b.rides("foot shift rod", rod(at(0.750, 0.120, 0.240), at(1.225, 0.120, 0.226), 0.0058).with(&blob(Vec3::splat(0.010)).moved(at(0.750, 0.120, 0.240))), Finish::Chrome, 0.4, "frame rail left");
    b.rides("side stand", Mesh::sweep(&path(&[at(1.060, 0.136, 0.112), at(1.180, 0.150, 0.110), at(1.340, 0.156, 0.108)], 0.008), &ellipse(0.0085, 0.0120, 16), true, false, |_| x, |t| 1.1 - 0.2 * t).with(&boxed(at(1.350, 0.158, 0.107), [0.020, 0.004, 0.020], 0.003)), Finish::Chrome, 1.0, "frame rail left");
    b.inner("oil tank hoses", hollow(&[at(1.460, -0.060, 0.376), at(1.440, -0.070, 0.240), at(1.300, -0.080, 0.170), at(1.120, -0.070, 0.170)], 0.0075).with(&cable(&[at(1.480, -0.090, 0.372), at(1.450, -0.110, 0.220), at(1.300, -0.110, 0.158), at(1.090, -0.090, 0.180)], 0.0075)), Finish::Steel, 0.5, "oil tank");
}
