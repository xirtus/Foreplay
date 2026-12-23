// SPDX-License-Identifier: MPL-2.0
//! Cambric: a Dutch town bicycle with a low step. Upright bars, a sprung leather saddle, mudguards,
//! a closed chain case, drum brakes, a rack, and a lamp fed by a dynamo on the tyre.

use super::kit::{Fit, Guard, Head, Laced, Tread, Tubes, Tyre, cable, casting, grip, headlamp, laced, lace, lever, pitch_r, sprocket, tube_steel};
use super::pedal::{Cranks, PITCH, Pedal, drive, headset, hub, rigid_fork, saddle, seat_post};
use super::{Cycle, Stand, Ways};
use crate::kit::{Bench, Car, Drives, Finish, Piece, Trim, at, boxed, metal, rod, turned};
use crate::rig::Fix;
use crate::shape::Mesh;
use bevy_math::Vec3;
use std::f32::consts::PI;

const HEAD: Head = Head::new(24.0, 0.0765, 0.070);
const BASE: f32 = 1.130;
const TYRE: Tyre = Tyre { r: 0.348, wide: 0.040, bead: 0.3130, sag: 0.002, tread: Tread::Ribs };
const BB: [f32; 2] = [0.655, 0.292];

pub const CYCLE: Cycle = Cycle {
    car: Car {
        name: "cambric",
        trim: Trim { paint: [0.012, 0.014, 0.016], second: [0.80, 0.74, 0.60], metal: 0.0, seats: [0.150, 0.060, 0.022], carpet: [0.02; 3] },
        weighs: 19.0,
        drives: Drives { low: false, top_speed: 9.0, to_sixty: 90.0, grip: 0.8, front_drive: 0.0, redline_rpm: 100.0, drag_area: 0.55, spring: 60_000.0 },
        make,
    },
    fit: Fit {
        seat: Vec3::new(0.0, 0.950, -0.945),
        grip: Vec3::new(0.260, 1.115, -0.528),
        peg: Vec3::new(0.128, 0.300, -0.485),
        head: Vec3::new(0.0, 0.80, -0.2797),
        up: Vec3::new(0.0, 0.913_545, -0.406_737),
        cranks: Some((Vec3::new(0.0, 0.292, -0.655), 0.170)),
        springs: [0.0, 0.0],
    },
    ways: Ways { stand: Stand::Side, dirt: false, turns: Some(2.0), fixed: false },
};

fn make() -> (Vec<Piece>, Vec<Fix>) {
    let mut b = Bench::default();
    let x = Vec3::X;
    let (front, rear) = (at(0.0, 0.0, TYRE.hub()), at(BASE, 0.0, TYRE.hub()));
    let bb = at(BB[0], 0.0, BB[1]);
    let tilt = at(0.390, 0.0, 0.921).normalize();
    let seat_top = bb + tilt * 0.565;
    let (low, high) = (HEAD.axis(0.705), HEAD.axis(0.905));
    let mut t = Tubes::new(Finish::Paint, tube_steel());
    t.put(&mut b, "head tube", &[low, high], 0.0175, 1.5);
    // two tubes sweep down together, to leave room to step through
    t.put(&mut b, "top tube", &[HEAD.axis(0.850), at(0.350, 0.0, 0.680), at(0.430, 0.0, 0.535), at(0.560, 0.0, 0.445), bb + tilt * 0.150], 0.0143, 1.2);
    t.put(&mut b, "down tube", &[HEAD.axis(0.735), at(0.3185, 0.0, 0.590), at(0.400, 0.0, 0.440), at(0.520, 0.0, 0.340), bb], 0.0159, 1.2);
    t.put(&mut b, "seat tube", &[bb, seat_top], 0.0143, 1.2);
    t.put(&mut b, "chain stay ~", &[bb + at(0.018, 0.020, 0.0), at(0.790, 0.042, 0.304), rear + x * 0.066 + at(-0.020, 0.0, -0.002)], 0.0100, 1.1);
    t.put(&mut b, "seat stay ~", &[at(0.868, 0.013, 0.780), at(0.915, 0.036, 0.700), rear + x * 0.066 + at(-0.008, 0.0, 0.014)], 0.0078, 1.0);
    b.rides("frame bridge", rod(at(0.385, 0.0, 0.612), at(0.372, 0.0, 0.485), 0.0085), Finish::Paint, 0.08, "down tube");
    b.lump("bottom bracket shell", turned(bb - x * 0.036, x, &[[0.0, 0.012], [0.0, 0.0215], [0.072, 0.0215], [0.072, 0.012]], 40), Finish::Paint, 0.30, "bottom bracket");
    let plate = |s: f32| casting(&[[-0.034, 0.010], [0.0, 0.024], [0.032, 0.012], [0.032, -0.010], [-0.034, -0.012]], -0.0025, 0.0025, 0.001, 0.0).moved(rear + x * (0.066 * s));
    b.rides("rear dropouts", plate(1.0).with(&plate(-1.0)), Finish::Paint, 0.16, "chain stay left");
    b.stage = 1;
    let crown = HEAD.axis(0.690);
    rigid_fork(&mut b, &mut t, crown, front, HEAD.ahead() * -0.018, 0.052, 0.0112, HEAD.axis(0.930));
    t.braze(&mut b, 9.0);
    headset(&mut b, low, high, 0.0175, Finish::Chrome);
    // bars up and round to the rider
    let clamp = HEAD.axis(1.010) + HEAD.ahead() * 0.050;
    let steer = HEAD.axis(1.000);
    b.lump("stem", rod(HEAD.axis(0.920), steer + HEAD.up() * 0.010, 0.0111).with(&rod(steer, clamp, 0.0125)).with(&rod(clamp - x * 0.022, clamp + x * 0.022, 0.0165)), Finish::Chrome, 0.50, "stem");
    let g = |y: f32, h: f32, u: f32| clamp + at(u, y, h);
    let mut bars = Tubes::new(Finish::Chrome, tube_steel());
    bars.put(&mut b, "handlebar middle", &[g(-0.055, 0.0, 0.0), g(0.055, 0.0, 0.0)], 0.0111, 1.5);
    bars.put(&mut b, "handlebar ~", &[g(0.052, 0.0, 0.0), g(0.110, 0.028, -0.018), g(0.190, 0.078, -0.014), g(0.250, 0.098, 0.040), g(0.268, 0.096, 0.115), g(0.262, 0.086, 0.190), g(0.256, 0.078, 0.250)], 0.0111, 1.4);
    bars.braze(&mut b, 9.0);
    let (a, c) = (g(0.266, 0.092, 0.140), g(0.254, 0.077, 0.264));
    b.rides("bar grip ~", grip(a, c, 0.0165), Finish::Leather, 0.07, "handlebar ~");
    let perch = g(0.264, 0.097, 0.090);
    b.rides("bar brake lever ~", lever(perch - Vec3::Y * 0.024 - x * 0.004, g(0.245, 0.050, 0.225), Vec3::NEG_Y, 0.0050).with(&boxed(perch - Vec3::Y * 0.012, [0.010, 0.016, 0.013], 0.005)), Finish::Chrome, 0.12, "handlebar ~");
    let bell = g(0.150, 0.060, -0.014);
    b.rides("bar bell", turned(bell + Vec3::Y * 0.008, Vec3::Y, &[[0.0, 0.0], [0.002, 0.026], [0.010, 0.0285], [0.020, 0.024], [0.027, 0.013], [0.030, 0.0]], 40).with(&rod(bell, bell + Vec3::Y * 0.010, 0.008)), Finish::Chrome, 0.10, "handlebar left");
    b.rides("bar cables", cable(&[perch - Vec3::Y * 0.015, g(0.250, 0.060, 0.0), g(0.120, -0.010, -0.050), HEAD.axis(0.860) + HEAD.ahead() * 0.060 + x * 0.030, HEAD.axis(0.700) + HEAD.ahead() * 0.030 + x * 0.058, front + at(0.030, 0.066, 0.160), front + at(0.024, 0.060, 0.055)], 0.0027).with(&cable(&[Vec3::new(-perch.x, perch.y, perch.z) - Vec3::Y * 0.015, g(-0.250, 0.060, 0.0), g(-0.120, -0.020, -0.045), HEAD.axis(0.880) + HEAD.ahead() * 0.040 - x * 0.028, at(0.330, -0.020, 0.690), at(0.420, -0.018, 0.520)], 0.0027)), Finish::Black, 0.10, "handlebar middle");
    b.rides("rear brake cable", cable(&[at(0.420, -0.018, 0.520), at(0.560, -0.018, 0.432), at(0.690, -0.022, 0.345), at(0.860, 0.054, 0.325), rear + at(-0.060, 0.070, 0.020)], 0.0027), Finish::Black, 0.05, "top tube");
    // saddle on two springs
    b.stage = 2;
    let post = bb + tilt * 0.655;
    seat_post(&mut b, bb + tilt * 0.460, post, 0.0136, Finish::Chrome);
    saddle(&mut b, at(0.985, 0.0, 0.952), 0.270, 0.104, Finish::Leather, true, post);
    b.rides("seat clamp", turned(seat_top - tilt * 0.012, tilt, &[[0.0, 0.0145], [0.0, 0.0190], [0.018, 0.0190], [0.018, 0.0135]], 32), Finish::Chrome, 0.06, "seat tube");
    // wheels with drums in their hubs
    b.stage = 3;
    let w = |out: [f32; 2]| Laced { tyre: TYRE, rim: [0.0150, 0.0145], spokes: 36, wire: 0.0010, flange: 0.044, out, cross: 0.75, rim_in: Finish::Chrome, wire_in: Finish::Steel, kg: [1.10, 0.85, 0.28], strong: 2.0e8 };
    let (wf, wr) = (w([0.028, 0.032]), w([0.028, 0.030]));
    for (end, c, w, half) in [("front", front, &wf, 0.050), ("rear", rear, &wr, 0.060)] {
        laced(&mut b, end, c, w);
        hub(&mut b, end, c, w.flange, w.out, half, 0.0380, Finish::Alloy, 1.05);
        lace(&mut b, end, c, w, 2.6);
    }
    let line = 0.045;
    let cranks = Cranks { bb, arm: 0.170, at: 0.0, out: 0.066, rings: &[38], line, finish: Finish::Chrome, pedal: Pedal::Block, kg: 1.60 };
    cranks.build(&mut b);
    b.inner("rear cog", sprocket(19, PITCH, 0.0, 0.0026, 0).moved(rear - x * line), Finish::Steel, 0.12, "rear wheel hub");
    drive(&mut b, bb, 38, rear, 19, line, 0.34);
    // the case closed round the chain, open round the cranks
    let mut ring = vec![];
    for (p, r, from) in [(bb, pitch_r(38, PITCH) + 0.017, PI * 0.5), (rear, pitch_r(19, PITCH) + 0.021, -PI * 0.5)] {
        for i in 0..=14 {
            let a = from + PI * i as f32 / 14.0;
            ring.push([-p.z + r * a.cos(), p.y + r * a.sin()]);
        }
    }
    let case = casting(&ring, -line - 0.013, -line + 0.013, 0.008, 0.0).refine(0.012).drop(|p| (p - bb).with_x(0.0).length() - 0.019).drop(|p| (p - rear).with_x(0.0).length() - 0.017);
    b.rides("chain case", case, Finish::Paint, 0.45, "chain stay right");
    b.rides("chain case line", { let l: Vec<Vec3> = ring.iter().map(|r| { let q = at(r[0], 0.0, r[1]); let m = if r[0] < 0.9 { bb } else { rear }; m + (q - m) * 0.86 - x * (line + 0.0133) }).collect(); let l = crate::kit::resample(&l, 160); Mesh::tube(&l.iter().copied().chain([l[0]]).collect::<Vec<_>>(), 0.0009, 6) }, Finish::Second, 0.01, "chain stay right");
    fittings(&mut b, front, rear);
    // held together
    b.bolt("fork blade ~", "front wheel hub", front + x * 0.050, 12.0);
    b.bolt("chain stay ~", "rear wheel hub", rear + x * 0.062, 14.0);
    b.bolt("seat stay ~", "rear wheel hub", rear + x * 0.062 + at(-0.008, 0.0, 0.014), 9.0);
    for n in ["down tube", "seat tube"] {
        b.bolt_once(n, "bottom bracket shell", bb, 26.0);
    }
    b.bolt("chain stay ~", "bottom bracket shell", bb + at(0.018, 0.02, 0.0), 20.0);
    b.bolt_once("bottom bracket shell", "cranks", bb + x * 0.02, 26.0);
    b.bolt_once("fork steerer", "head tube", HEAD.axis(0.72), 24.0);
    b.bolt_once("fork steerer", "head tube", HEAD.axis(0.89), 24.0);
    b.bolt_once("fork steerer", "stem", HEAD.axis(0.925), 10.0);
    b.bolt_once("handlebar middle", "stem", clamp, 9.0);
    b.bolt_once("seat tube", "seat post", seat_top, 8.0);
    b.bolt_once("saddle", "seat post", post + Vec3::Y * 0.02, 4.0);
    b.done()
}

fn fittings(b: &mut Bench, front: Vec3, rear: Vec3) {
    let x = Vec3::X;
    b.stage = 4;
    let steel = metal(1.9e8, 3.2e8, 0.35);
    let f = Guard { hub: front, from: 52.0, to: 196.0, rows: &[[52.0, 0.366, 0.024, 0.354], [120.0, 0.368, 0.026, 0.352], [196.0, 0.372, 0.024, 0.358]], crown: 0.011 };
    b.sheet("front mudguard", f.mesh().thick(0.0009), Finish::Paint, 0.9, 0.45, &steel);
    b.bolt_once("front mudguard", "fork steerer", HEAD.axis(0.692), 3.0);
    let r = Guard { hub: rear, from: -4.0, to: 172.0, rows: &[[-4.0, 0.366, 0.024, 0.354], [90.0, 0.368, 0.026, 0.352], [172.0, 0.370, 0.024, 0.358]], crown: 0.011 };
    b.sheet("rear mudguard", r.mesh().thick(0.0009), Finish::Paint, 0.9, 0.55, &steel);
    b.bolt("rear mudguard", "seat stay ~", at(0.930, 0.034, 0.676), 3.0);
    b.bolt_once("rear mudguard", "chain stay left", at(0.768, 0.030, 0.310), 3.0);
    let stay = |c: Vec3, a: f32, r: f32| { let (s, k) = a.to_radians().sin_cos(); let p = c + Vec3::new(0.024, r * s, r * k); rod(c + x * 0.058, p, 0.0020) };
    b.rides("front mudguard stays ~", stay(front, 150.0, 0.360).with(&stay(front, 190.0, 0.362)), Finish::Steel, 0.04, "fork blade ~");
    b.rides("rear mudguard stays ~", stay(rear, 112.0, 0.360).with(&stay(rear, 164.0, 0.362)), Finish::Steel, 0.04, "seat stay ~");
    b.rides("rear mudguard tail", boxed(rear + Vec3::new(0.0, 0.158, -0.340), [0.021, 0.052, 0.0016], 0.0012).turned(bevy_math::Quat::IDENTITY), Finish::Second, 0.03, "rear mudguard");
    // rack
    let h = 0.742;
    let mut t = Tubes::new(Finish::Paint, tube_steel());
    t.put(b, "rack rail ~", &[at(0.940, 0.030, h - 0.030), at(0.975, 0.060, h), at(1.150, 0.066, h), at(1.330, 0.064, h), at(1.375, 0.034, h), at(1.380, 0.0, h)], 0.0055, 1.2);
    t.put(b, "rack leg ~", &[rear + x * 0.072 + at(0.010, 0.0, 0.020), at(1.180, 0.074, 0.560), at(1.215, 0.066, h - 0.002)], 0.0050, 1.2);
    t.braze(b, 5.0);
    b.weld("rack rail left", "rack rail right", 0.045, 0.02, 5.0);
    b.weld("rack rail ~", "seat stay ~", 0.055, 0.02, 4.0);
    b.bolt("rack leg ~", "rear wheel hub", rear + x * 0.068 + at(0.008, 0.0, 0.018), 5.0);
    let mut slats = Mesh::default();
    for u in [1.02f32, 1.10, 1.18, 1.26, 1.34] {
        slats.add(&rod(at(u, -0.064, h), at(u, 0.064, h), 0.0042));
    }
    b.rides("rack slats", slats.with(&rod(at(0.990, 0.022, h + 0.010), at(1.340, 0.022, h + 0.010), 0.0030)).with(&rod(at(0.990, -0.022, h + 0.010), at(1.340, -0.022, h + 0.010), 0.0030)).with(&rod(at(1.340, -0.022, h + 0.010), at(1.340, 0.022, h + 0.010), 0.0030)), Finish::Paint, 0.35, "rack rail left");
    // lamps and their dynamo
    let lamp = HEAD.axis(0.800) + HEAD.ahead() * 0.110;
    headlamp(b, lamp, at(-1.0, 0.0, -0.06).normalize(), 0.0420, Finish::Paint, "stem");
    // a bicycle lamp is lighter than a motorcycle's
    for p in b.parts.iter_mut().filter(|p| p.name.starts_with("headlamp")) {
        p.mass *= 0.25;
    }
    b.rides("headlamp bracket", rod(HEAD.axis(0.915) + HEAD.ahead() * 0.016, HEAD.axis(0.850) + HEAD.ahead() * 0.075, 0.0045).with(&rod(HEAD.axis(0.850) + HEAD.ahead() * 0.075, lamp + at(0.022, 0.0, 0.030), 0.0045)), Finish::Paint, 0.05, "stem");
    let foot = front + at(0.215, 0.040, 0.225);
    b.rides("fork dynamo", turned(foot, at(0.45, -0.20, 1.0), &[[0.0, 0.0], [0.0, 0.018], [0.040, 0.020], [0.046, 0.012], [0.058, 0.012], [0.058, 0.0095], [0.076, 0.0095], [0.078, 0.0]], 28).with(&rod(foot + Vec3::Y * 0.02, HEAD.leg(0.560, 0.048) - HEAD.ahead() * 0.010, 0.0045)), Finish::Chrome, 0.20, "fork blade left");
    b.rides("tail lamp", turned(rear + Vec3::new(0.0, 0.262, -0.268), at(1.0, 0.0, 0.10), &[[-0.030, 0.0], [-0.028, 0.012], [-0.006, 0.020], [0.0, 0.021], [0.002, 0.018]], 32), Finish::Paint, 0.05, "rear mudguard");
    b.rides("tail lamp lens", turned(rear + Vec3::new(0.0, 0.262, -0.268), at(1.0, 0.0, 0.10), &[[0.001, 0.0195], [0.012, 0.017], [0.018, 0.010], [0.020, 0.0]], 32), Finish::RedLens, 0.02, "rear mudguard");
    // net to keep a coat out of the spokes, the lock round the wheel, and the stand
    let mut net = Mesh::default();
    for i in 0..13 {
        let a = (28.0 + 9.5 * i as f32).to_radians();
        net.add(&rod(rear + x * 0.056, rear + Vec3::new(0.026, 0.356 * a.sin(), 0.356 * a.cos()), 0.0007));
    }
    b.rides("coat net ~", net, Finish::Second, 0.02, "rear mudguard");
    let c = at(0.925, 0.0, 0.625);
    let ring: Vec<Vec3> = (0..=30).map(|i| { let (s, k) = ((-60.0 + 300.0 * i as f32 / 30.0f32).to_radians()).sin_cos(); c + Vec3::new(0.046 * k, 0.046 * s + 0.010, 0.012 * s) }).collect();
    b.rides("wheel lock", Mesh::tube(&ring, 0.0065, 14).with(&boxed(c + Vec3::new(0.046, 0.0, 0.004), [0.013, 0.028, 0.012], 0.005)), Finish::Black, 0.35, "seat stay left");
    b.rides("side stand", rod(at(0.735, 0.030, 0.285), at(0.905, 0.085, 0.215), 0.0075).with(&boxed(at(0.735, 0.0, 0.292), [0.030, 0.008, 0.016], 0.004)), Finish::Steel, 0.35, "chain stay left");
}
