// SPDX-License-Identifier: MPL-2.0
//! Voile: a road racing bicycle of the nineteen-seventies. Thin steel tubes in chromed lugs, drop
//! bars, two chain wheels and six cogs, toe clips and straps.

use super::kit::{Fit, Head, Laced, Tread, Tubes, Tyre, cable, casting, chain, laced, lace, light_alloy, outward, pitch_r, sprocket, tube_steel};
use super::pedal::{Cranks, PITCH, Pedal, headset, hub, rim_brake, saddle, seat_post};
use super::{Cycle, Stand, Ways};
use crate::kit::{Bench, Car, Drives, Finish, Piece, Trim, at, boxed, ellipse, rod, turned};
use crate::rig::Fix;
use crate::shape::{Mesh, path};
use bevy_math::Vec3;

const HEAD: Head = Head::new(17.0, 0.0555, 0.045);
const BASE: f32 = 0.990;
const TYRE: Tyre = Tyre { r: 0.336, wide: 0.0255, bead: 0.3130, sag: 0.001, tread: Tread::File };
const BB: [f32; 2] = [0.586, 0.266];
const COGS: [usize; 6] = [13, 15, 17, 19, 21, 24];

pub const CYCLE: Cycle = Cycle {
    car: Car {
        name: "voile",
        trim: Trim { paint: [0.72, 0.36, 0.01], second: [0.88, 0.87, 0.83], metal: 0.0, seats: [0.10, 0.035, 0.012], carpet: [0.02; 3] },
        weighs: 10.8,
        drives: Drives { low: true, top_speed: 18.0, to_sixty: 60.0, grip: 0.85, front_drive: 0.0, redline_rpm: 130.0, drag_area: 0.34, spring: 90_000.0 },
        make,
    },
    fit: Fit {
        seat: Vec3::new(0.0, 0.968, -0.805),
        grip: Vec3::new(0.205, 0.876, -0.052),
        peg: Vec3::new(0.128, 0.275, -0.416),
        head: Vec3::new(0.0, 0.74, -0.170_74),
        up: Vec3::new(0.0, 0.956_305, -0.292_372),
        cranks: Some((Vec3::new(0.0, 0.266, -0.586), 0.170)),
        springs: [0.0, 0.0],
    },
    ways: Ways { stand: Stand::None, dirt: false, turns: Some(2.0), fixed: false },
};

fn make() -> (Vec<Piece>, Vec<Fix>) {
    let mut b = Bench::default();
    let x = Vec3::X;
    let (front, rear) = (at(0.0, 0.0, TYRE.hub()), at(BASE, 0.0, TYRE.hub()));
    let bb = at(BB[0], 0.0, BB[1]);
    let up_seat = at(0.284, 0.0, 0.9588);
    let seat_top = bb + up_seat * 0.572;
    let (low, high) = (HEAD.axis(0.668), HEAD.axis(0.822));
    let mut t = Tubes::new(Finish::Paint, tube_steel());
    let top = [HEAD.axis(0.798), at(0.738, 0.0, 0.798)];
    let down = [HEAD.axis(0.692), bb];
    t.put(&mut b, "head tube", &[low, high], 0.0160, 1.0);
    t.put(&mut b, "top tube", &top, 0.0127, 0.65);
    t.put(&mut b, "down tube", &down, 0.0143, 0.70);
    t.put(&mut b, "seat tube", &[bb, seat_top], 0.0143, 0.70);
    t.put(&mut b, "chain stay ~", &[bb + at(0.016, 0.018, 0.0), at(0.730, 0.034, 0.290), rear + x * 0.060 + at(-0.016, 0.0, -0.002)], 0.0098, 0.7);
    t.put(&mut b, "seat stay ~", &[at(0.742, 0.012, 0.788), at(0.800, 0.024, 0.670), rear + x * 0.060 + at(-0.008, 0.0, 0.012)], 0.0072, 0.7);
    b.lump("bottom bracket shell", turned(bb - x * 0.034, x, &[[0.0, 0.012], [0.0, 0.0200], [0.068, 0.0200], [0.068, 0.012]], 40), Finish::Paint, 0.22, "bottom bracket");
    // lugs with a chromed edge, where the tubes meet
    let sleeve = |a: Vec3, c: Vec3, l: f32, r: f32| { let d = (c - a).normalize(); turned(a, d, &[[0.0, r + 0.0022], [l * 0.86, r + 0.0022], [l, r + 0.0012], [l, r - 0.0005]], 32) };
    let lugs = sleeve(top[0], top[1], 0.046, 0.0127).with(&sleeve(down[0], down[1], 0.048, 0.0143)).with(&sleeve(top[1], top[0], 0.040, 0.0127)).with(&sleeve(HEAD.axis(0.782), HEAD.axis(0.9), 0.034, 0.0160)).with(&sleeve(HEAD.axis(0.704), HEAD.axis(0.6), 0.034, 0.0160));
    b.rides("lugs", lugs, Finish::Chrome, 0.12, "head tube");
    b.rides("seat lug", sleeve(seat_top, bb, 0.050, 0.0143).with(&rod(seat_top + at(0.017, -0.012, -0.012), seat_top + at(0.017, 0.012, -0.012), 0.0045)), Finish::Chrome, 0.06, "seat tube");
    let plate = |s: f32| casting(&[[-0.030, 0.010], [-0.008, 0.022], [0.016, 0.010], [0.016, -0.012], [0.004, -0.032], [-0.008, -0.028], [-0.012, -0.010], [-0.030, -0.008]], -0.002, 0.002, 0.001, 0.0).moved(rear + x * (0.061 * s));
    b.rides("rear dropouts", plate(1.0).with(&plate(-1.0)), Finish::Chrome, 0.10, "chain stay left");
    // fork, stem, bars
    b.stage = 1;
    let crown = HEAD.axis(0.652);
    let along = HEAD.up();
    let ahead = HEAD.ahead();
    t.shaped(&mut b, "fork blade ~", &[crown + x * 0.034, HEAD.axis(0.52) + x * 0.041 + ahead * 0.002, HEAD.axis(0.42) + x * 0.045 + ahead * 0.010, front + x * 0.048], [0.0078, 0.0125], 0.9);
    t.put(&mut b, "fork steerer", &[crown, HEAD.axis(0.835)], 0.0127, 1.6);
    b.rides("fork crown", Mesh::sweep(&path(&[crown - x * 0.044 - along * 0.010, crown - x * 0.030 + along * 0.004, crown + along * 0.006, crown + x * 0.030 + along * 0.004, crown + x * 0.044 - along * 0.010], 0.004), &ellipse(0.0135, 0.0095, 18), true, false, |_| Vec3::Z, |_| 1.0), Finish::Chrome, 0.10, "fork steerer");
    b.rides("fork ends", boxed(front, [0.0022, 0.012, 0.010], 0.002).moved(x * 0.048).with(&boxed(front, [0.0022, 0.012, 0.010], 0.002).moved(x * -0.048)), Finish::Chrome, 0.05, "fork blade left");
    t.braze(&mut b, 8.0);
    headset(&mut b, low, high, 0.0160, Finish::Alloy);
    let steer = HEAD.axis(0.868);
    let clamp = at(-steer.z - 0.100, 0.0, 0.872);
    b.lump("stem", rod(HEAD.axis(0.835), steer + along * 0.004, 0.0110).with(&Mesh::sweep(&[steer, steer.lerp(clamp, 0.5), clamp], &ellipse(0.0105, 0.0130, 22), true, false, |_| Vec3::Y, |_| 1.0)).with(&turned(clamp - x * 0.021, x, &[[0.0, 0.0], [0.0, 0.0165], [0.002, 0.0175], [0.040, 0.0175], [0.042, 0.0165], [0.042, 0.0]], 36)).with(&rod(steer + along * 0.004, steer + along * 0.016, 0.0055)), Finish::Alloy, 0.28, "stem");
    let g = |y: f32, h: f32, u: f32| clamp + at(u, y, h);
    let mut bars = Tubes::new(Finish::Alloy, light_alloy());
    bars.put(&mut b, "handlebar middle", &[g(-0.060, 0.0, 0.0), g(0.060, 0.0, 0.0)], 0.0128, 1.8);
    let drop = [g(0.058, 0.0, 0.0), g(0.130, 0.0, 0.0), g(0.178, 0.0, -0.012), g(0.200, -0.002, -0.050), g(0.204, -0.030, -0.082), g(0.206, -0.076, -0.086), g(0.208, -0.124, -0.056), g(0.210, -0.138, 0.0), g(0.211, -0.142, 0.050)];
    bars.put(&mut b, "handlebar ~", &drop, 0.0119, 1.8);
    bars.braze(&mut b, 6.0);
    // cloth tape wound round, each turn over the last
    let line = path(&drop[1..], 0.0016);
    let n = line.len() as f32;
    b.rides("bar tape ~", outward(Mesh::sweep(&line, &ellipse(0.0136, 0.0136, 18), true, false, |_| Vec3::X * 0.3 + Vec3::Z, |t| 1.0 + 0.055 * (t * n * 0.0016 / 0.016).fract())), Finish::White, 0.05, "handlebar ~");
    b.rides("bar plug ~", rod(drop[8], drop[8] + at(0.007, 0.0, 0.0), 0.0135), Finish::Chrome, 0.01, "handlebar ~");
    let hood = g(0.205, -0.012, -0.078);
    b.rides("bar brake hood ~", Mesh::sweep(&path(&[hood, hood + at(-0.028, 0.0, 0.022), hood + at(-0.046, 0.0, 0.046)], 0.004), &ellipse(0.0125, 0.0165, 20), true, false, |_| Vec3::Y, |t| 1.0 - 0.28 * t), Finish::Rubber, 0.07, "handlebar ~");
    b.rides("bar brake lever ~", Mesh::sweep(&path(&[hood + at(-0.040, 0.0, 0.030), hood + at(-0.058, 0.0, -0.010), hood + at(-0.052, 0.0, -0.070), hood + at(-0.026, 0.0, -0.118)], 0.004), &ellipse(0.0065, 0.0032, 14), true, false, |_| Vec3::Z, |t| 1.0 + 0.25 * t), Finish::Alloy, 0.07, "handlebar ~");
    // seat
    b.stage = 2;
    let post = bb + up_seat * 0.700;
    seat_post(&mut b, bb + up_seat * 0.480, post, 0.0136, Finish::Alloy);
    saddle(&mut b, at(0.838, 0.0, 0.970), 0.280, 0.072, Finish::Leather, false, post);
    // wheels: thirty-six spokes laced over three
    b.stage = 3;
    let w = |out: [f32; 2]| Laced { tyre: TYRE, rim: [0.0105, 0.0130], spokes: 36, wire: 0.0009, flange: 0.0225, out, cross: 1.00, rim_in: Finish::Alloy, wire_in: Finish::Steel, kg: [0.42, 0.46, 0.22], strong: 1.7e8 };
    let (wf, wr) = (w([0.034, 0.034]), w([0.036, 0.022]));
    for (end, c, w, half, kg) in [("front", front, &wf, 0.044, 0.26), ("rear", rear, &wr, 0.056, 0.40)] {
        laced(&mut b, end, c, w);
        hub(&mut b, end, c, w.flange, w.out, half, 0.0120, Finish::Alloy, kg);
        lace(&mut b, end, c, w, 2.0);
        let q = c + x * (half + 0.012);
        b.rides(&format!("{end} quick release"), turned(q, x, &[[0.0, 0.0], [0.0, 0.009], [0.012, 0.010], [0.016, 0.006], [0.016, 0.0]], 24).with(&Mesh::sweep(&path(&[q + x * 0.010, q + x * 0.018 + at(0.020, 0.0, 0.016), q + x * 0.016 + at(0.044, 0.0, 0.030)], 0.004), &ellipse(0.0026, 0.0062, 14), true, false, |_| x, |_| 1.0)).with(&turned(c - x * (half + 0.012), -x, &[[0.0, 0.0], [0.0, 0.0085], [0.010, 0.0080], [0.012, 0.0]], 20)), Finish::Chrome, 0.06, if end == "front" { "fork blade left" } else { "chain stay left" });
    }
    // drive: the chain runs from the big ring to the third cog, back over two little wheels
    let line = 0.044;
    let cranks = Cranks { bb, arm: 0.170, at: -4.0, out: 0.062, rings: &[42, 52], line, finish: Finish::Alloy, pedal: Pedal::Cage, kg: 1.25 };
    cranks.build(&mut b);
    let cogs = COGS.iter().enumerate().fold(Mesh::default(), |m, (i, n)| m.with(&sprocket(*n, PITCH, 0.0, 0.0021, 0).moved(rear - x * (0.0505 - 0.0053 * i as f32))));
    b.inner("rear cogs", cogs, Finish::Steel, 0.28, "rear wheel hub");
    let (guide, idler) = (rear + at(0.010, 0.0, -0.072), rear + at(-0.030, 0.0, -0.122));
    let j = pitch_r(11, PITCH);
    let out = 0.0465;
    b.inner("chain", chain(&[[BASE, rear.y, pitch_r(17, PITCH)], [BB[0], BB[1], pitch_r(52, PITCH)], [-idler.z, idler.y, j], [-guide.z, guide.y, -j]], -out, PITCH, 0.0026), Finish::Steel, 0.30, "cranks");
    let little = |p: Vec3| sprocket(11, PITCH, 0.0, 0.0022, 0).moved(p - x * out);
    let cage = |y: f32| { let mut k = vec![]; for (p, from) in [(guide, 0.0f32), (idler, 180.0)] { for i in 0..5 { let a = (from - 30.0 + 45.0 * i as f32).to_radians(); k.push([-p.z + 0.0125 * a.cos(), p.y + 0.0125 * a.sin()]); } } casting(&k, y - 0.0008, y + 0.0008, 0.0005, 0.0) };
    b.rides("rear derailleur", cage(-out - 0.0062).with(&cage(-out + 0.0062)).with(&Mesh::sweep(&path(&[rear + at(0.012, -0.060, -0.026), rear + at(0.030, -0.066, -0.050), guide - x * (out + 0.012)], 0.004), &ellipse(0.0070, 0.0105, 16), true, false, |_| x, |_| 1.0)), Finish::Alloy, 0.20, "chain stay right");
    b.rides("derailleur wheels", little(guide).with(&little(idler)), Finish::Black, 0.02, "chain stay right");
    let over = bb + at(0.050, 0.0, 0.106);
    b.rides("front derailleur", [-0.0072f32, 0.0072].iter().fold(Mesh::default(), |m, y| m.with(&casting(&[[-over.z - 0.045, over.y + 0.006], [-over.z + 0.012, over.y + 0.010], [-over.z + 0.046, over.y - 0.020], [-over.z + 0.040, over.y - 0.030], [-over.z + 0.006, over.y - 0.010], [-over.z - 0.045, over.y - 0.008]], -0.0475 + y - 0.0006, -0.0475 + y + 0.0006, 0.0004, 0.0))).with(&boxed(bb + up_seat * 0.128 - x * 0.022, [0.014, 0.010, 0.008], 0.003)), Finish::Alloy, 0.10, "seat tube");
    // brakes, their cables, and the two shift levers on the down tube
    rim_brake(&mut b, "front brake", HEAD.axis(0.655) + ahead * 0.030, Vec3::new(0.0165, 0.012, 0.012), "fork steerer", Finish::Alloy);
    rim_brake(&mut b, "rear brake", at(0.785, 0.0, 0.642), Vec3::new(0.0165, 0.016, -0.036), "seat stay left", Finish::Alloy);
    b.rides("rear brake bridge", rod(at(0.810, -0.026, 0.648), at(0.810, 0.026, 0.648), 0.0050), Finish::Paint, 0.03, "seat stay left");
    b.rides("bar brake cables", cable(&[hood + at(-0.040, 0.0, 0.050), hood + at(-0.050, -0.020, 0.120), at(0.060, 0.070, 0.960), HEAD.axis(0.760) + ahead * 0.060 + x * 0.010, HEAD.axis(0.690) + ahead * 0.036 + x * 0.004], 0.0024).with(&cable(&[Vec3::new(-hood.x, hood.y, hood.z) + at(-0.040, 0.0, 0.050), at(-hood.z - 0.050, -0.185, hood.y + 0.120), at(0.080, -0.060, 0.950), at(0.190, -0.022, 0.845), at(0.270, -0.006, 0.814)], 0.0024)), Finish::Black, 0.06, "handlebar middle");
    b.rides("rear brake cable", cable(&[at(0.270, -0.006, 0.814), at(0.450, 0.0, 0.814), at(0.660, 0.0, 0.814), at(0.755, 0.006, 0.755), at(0.785, 0.004, 0.668)], 0.0022), Finish::Black, 0.03, "top tube");
    let p = down[0].lerp(down[1], 0.30);
    let d = (down[1] - down[0]).normalize();
    b.rides("shift levers ~", turned(p + x * 0.013, x, &[[0.0, 0.0], [0.0, 0.0105], [0.010, 0.0105], [0.014, 0.007], [0.015, 0.0]], 28).with(&Mesh::sweep(&path(&[p + x * 0.020, p + x * 0.022 - d * 0.022 + at(0.0, 0.0, 0.012), p + x * 0.026 - d * 0.046 + at(0.0, 0.0, 0.020)], 0.004), &ellipse(0.0025, 0.0055, 14), true, false, |_| x, |t| 1.0 + 0.3 * t)), Finish::Alloy, 0.05, "down tube");
    b.rides("shift cables", rod(p - x * 0.017, down[0].lerp(down[1], 0.97) - x * 0.010 - Vec3::Y * 0.014, 0.0008).with(&cable(&[bb + at(0.020, -0.016, -0.018), at(0.720, -0.036, 0.276), at(0.900, -0.056, 0.310), rear + at(0.020, -0.064, 0.010), rear + at(0.045, -0.066, -0.025), rear + at(0.030, -0.066, -0.052)], 0.0016)), Finish::Steel, 0.02, "down tube");
    // a bottle in its wire cage
    let (lo, hi) = (down[1].lerp(down[0], 0.22), down[1].lerp(down[0], 0.62));
    let n = at(0.80, 0.0, 0.60).normalize();
    let n = (n - d * n.dot(d)).normalize() * 0.053;
    let dir = (hi - lo).normalize();
    b.rides("bottle", turned(lo + n, dir, &[[0.0, 0.0], [0.0, 0.034], [0.004, 0.0365], [0.092, 0.0365], [0.098, 0.033], [0.106, 0.033], [0.112, 0.0365], [0.140, 0.0365], [0.156, 0.026], [0.170, 0.024], [0.172, 0.014], [0.178, 0.010], [0.190, 0.010], [0.192, 0.0]], 48), Finish::Second, 0.10, "down tube");
    let ring = |s: f32| { let q = dir.cross(x); (0..=40).map(|i| { let (k, c) = (i as f32 / 40.0 * std::f32::consts::TAU).sin_cos(); lo + n + dir * s + x * (0.0385 * c) + q * (0.0385 * k) }).collect::<Vec<_>>() };
    b.rides("bottle cage", Mesh::tube(&ring(0.055), 0.0022, 8).with(&Mesh::tube(&ring(0.102), 0.0022, 8)).with(&rod(lo + n * 0.30 - dir * 0.002, lo + n * 0.30 + dir * 0.110, 0.0030)).with(&rod(lo + n * 0.30 - dir * 0.002, lo + n * 1.4 - dir * 0.002, 0.0024)), Finish::Alloy, 0.05, "down tube");
    // held together
    b.bolt("fork blade ~", "front wheel hub", front + x * 0.046, 10.0);
    b.bolt("chain stay ~", "rear wheel hub", rear + x * 0.058, 12.0);
    b.bolt("seat stay ~", "rear wheel hub", rear + x * 0.058 + at(-0.008, 0.0, 0.012), 8.0);
    for n in ["down tube", "seat tube"] {
        b.bolt_once(n, "bottom bracket shell", bb, 24.0);
    }
    b.bolt("chain stay ~", "bottom bracket shell", bb + at(0.016, 0.018, 0.0), 18.0);
    b.bolt_once("bottom bracket shell", "cranks", bb + x * 0.02, 24.0);
    b.bolt_once("fork steerer", "head tube", HEAD.axis(0.68), 20.0);
    b.bolt_once("fork steerer", "head tube", HEAD.axis(0.81), 20.0);
    b.bolt_once("fork steerer", "stem", HEAD.axis(0.832), 9.0);
    b.bolt_once("handlebar middle", "stem", clamp, 8.0);
    b.bolt_once("seat tube", "seat post", seat_top, 7.0);
    b.bolt_once("saddle", "seat post", post + Vec3::Y * 0.02, 3.5);
    b.done()
}
