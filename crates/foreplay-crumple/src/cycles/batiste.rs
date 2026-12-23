// SPDX-License-Identifier: MPL-2.0
//! Batiste: a tall bike with one fixed gear. Two old frames welded one on top of the other, the
//! cranks a metre up, a chain as long as two, pegs to climb by and nothing that would stop it but
//! the rider's legs.

use super::{Cycle, Stand, Ways};
use super::kit::{Fit, Head, Laced, Tread, Tubes, Tyre, cable, casting, chain, grip, hexes, lace, laced, light_alloy, pitch_r, sprocket, tube_steel};
use super::pedal::{Cranks, PITCH, Pedal, headset, hub, saddle, seat_post};
use crate::kit::{Bench, Car, Drives, Finish, Piece, Trim, at, blob, boxed, ellipse, rod, turned};
use crate::rig::Fix;
use crate::shape::{Mesh, path};
use bevy_math::Vec3;
use std::f32::consts::TAU;

const HEAD: Head = Head::new(17.0, 0.0555, 0.045);
const BASE: f32 = 1.030;
const TYRE: Tyre = Tyre { r: 0.340, wide: 0.0300, bead: 0.3130, sag: 0.001, tread: Tread::File };
/// Where the lower frame's cranks used to be, and where the rider's are.
const LOW: [f32; 2] = [0.590, 0.272];
const HIGH: [f32; 2] = [0.668, 0.985];

pub const CYCLE: Cycle = Cycle {
    car: Car {
        name: "batiste",
        trim: Trim { paint: [0.78, 0.012, 0.150], second: [0.005, 0.420, 0.400], metal: 0.25, seats: [0.02; 3], carpet: [0.02; 3] },
        weighs: 17.0,
        drives: Drives { low: false, top_speed: 12.0, to_sixty: 90.0, grip: 0.85, front_drive: 0.0, redline_rpm: 130.0, drag_area: 0.50, spring: 90_000.0 },
        make,
    },
    fit: Fit {
        seat: Vec3::new(0.0, 1.610, -0.830),
        grip: Vec3::new(0.285, 1.553, -0.392),
        peg: Vec3::new(0.126, 0.994, -0.498),
        head: Vec3::new(0.0, 1.05, -0.265_51),
        up: Vec3::new(0.0, 0.956_305, -0.292_372),
        cranks: Some((Vec3::new(0.0, 0.985, -0.668), 0.170)),
        springs: [0.0, 0.0],
    },
    ways: Ways { stand: Stand::None, dirt: false, turns: Some(2.6), fixed: true },
};

/// The seam a torch leaves round a tube of radius `r` that ends at `p` going `d`: a stack of coins.
fn seam(p: Vec3, d: Vec3, r: f32, sink: f32) -> Mesh {
    let d = d.normalize();
    let x = Vec3::X;
    let q = d.cross(x).normalize();
    (0..22).fold(Mesh::default(), |m, i| {
        let (s, c) = (i as f32 / 22.0 * TAU).sin_cos();
        // it climbs the other tube at its sides
        m.with(&blob(Vec3::new(0.0030, 0.0030, 0.0030)).moved(p + x * (c * r) + q * (s * r) + d * (sink * s * s)))
    })
}

fn make() -> (Vec<Piece>, Vec<Fix>) {
    let mut b = Bench::default();
    let x = Vec3::X;
    let (front, rear) = (at(0.0, 0.0, TYRE.hub()), at(BASE, 0.0, TYRE.hub()));
    let (low, high) = (at(LOW[0], 0.0, LOW[1]), at(HIGH[0], 0.0, HIGH[1]));
    let mast = at(0.2126, 0.0, 0.9771);
    let seat_top = high + mast * 0.500;
    let (foot, top) = (HEAD.axis(0.668), HEAD.axis(1.442));
    // the lower frame in one colour
    let mut t = Tubes::new(Finish::Second, tube_steel());
    let beam = [HEAD.axis(0.800), at(0.648, 0.0, 0.806)];
    let down = [HEAD.axis(0.700), low];
    t.put(&mut b, "lower top tube", &beam, 0.0143, 0.9);
    t.put(&mut b, "lower down tube", &down, 0.0159, 0.9);
    t.put(&mut b, "lower seat tube", &[low, high - at(0.004, 0.0, 0.022)], 0.0143, 1.0);
    let axle = rear + x * 0.062;
    t.put(&mut b, "chain stay ~", &[low + at(0.016, 0.018, 0.0), at(0.730, 0.036, 0.292), axle + at(-0.016, 0.0, -0.002)], 0.0098, 0.9);
    t.put(&mut b, "seat stay ~", &[at(0.668, 0.062, 0.850), at(0.850, 0.063, 0.590), axle + at(-0.012, 0.0, 0.012)], 0.0080, 0.9);
    t.put(&mut b, "lower bridge", &[at(0.660, -0.066, 0.858), at(0.660, 0.066, 0.858)], 0.0090, 1.2);
    // the upper one in the other, on the same long head
    let mut u = Tubes::new(Finish::Paint, tube_steel());
    let over = [HEAD.axis(1.402), at(0.775, 0.0, 1.452)];
    let under = [HEAD.axis(1.100), high];
    u.put(&mut b, "head tube", &[foot, top], 0.0170, 1.4);
    u.put(&mut b, "top tube", &over, 0.0143, 0.9);
    u.put(&mut b, "down tube", &under, 0.0159, 0.9);
    u.put(&mut b, "seat tube", &[high, seat_top], 0.0143, 1.0);
    u.put(&mut b, "tall stay ~", &[at(0.782, 0.013, 1.446), at(0.830, 0.030, 1.200), at(0.940, 0.056, 0.720), axle + at(-0.002, 0.0, 0.014)], 0.0080, 0.9);
    // a strut between the two, bent from a third bicycle
    u.put(&mut b, "strut", &[HEAD.axis(0.960), at(0.420, 0.0, 0.870), at(0.500, 0.0, 0.812)], 0.0095, 1.0);
    t.join(u);
    t.braze(&mut b, 14.0);
    for (name, c, finish) in [("lower bracket shell", low, Finish::Second), ("bottom bracket shell", high, Finish::Paint)] {
        b.lump(name, turned(c - x * 0.035, x, &[[0.0, 0.012], [0.0, 0.0200], [0.070, 0.0200], [0.070, 0.012]], 40), finish, 0.24, name);
    }
    let coins = seam(beam[0], beam[1] - beam[0], 0.0150, 0.0).with(&seam(down[0], down[1] - down[0], 0.0166, 0.0)).with(&seam(over[0], over[1] - over[0], 0.0150, 0.0)).with(&seam(under[0], under[1] - under[0], 0.0166, 0.0));
    let shift = |m: Mesh, by: Vec3| m.moved(by);
    let away = |a: Vec3, c: Vec3, r: f32| (c - a).normalize() * r;
    let coins = shift(coins, at(0.0165, 0.0, 0.0)).with(&seam(high - at(0.004, 0.0, 0.020), mast, 0.0150, 0.0)).with(&seam(high + away(high, seat_top, 0.0195), mast, 0.0150, 0.0)).with(&seam(low + away(low, high, 0.0195), high - low, 0.0150, 0.0)).with(&seam(beam[1] - at(0.0145, 0.0, 0.0), beam[0] - beam[1], 0.0150, 0.0)).with(&seam(over[1] - at(0.0145, 0.0, 0.0), over[0] - over[1], 0.0150, 0.0));
    b.rides("frame seams", coins, Finish::Steel, 0.08, "head tube");
    // slotted ends with screws that pull the chain tight
    let plate = |s: f32| casting(&[[-0.034, 0.012], [-0.006, 0.026], [0.012, 0.022], [0.034, 0.010], [0.034, -0.010], [-0.012, -0.014], [-0.034, -0.010]], -0.0025, 0.0025, 0.001, 0.0).moved(rear + x * (0.062 * s));
    b.rides("rear dropouts", plate(1.0).with(&plate(-1.0)), Finish::Steel, 0.14, "chain stay left");
    let tug = |s: f32| { let c = rear + x * (0.070 * s); turned(c - x * 0.0015, x, &[[0.0, 0.0055], [0.0, 0.0115], [0.003, 0.0115], [0.003, 0.0055]], 30).with(&rod(c + at(0.010, 0.0, 0.0), c + at(0.046, 0.0, 0.0), 0.0022)).with(&boxed(c + at(0.036, 0.0, 0.0), [0.0060, 0.0085, 0.0018], 0.001)).with(&hexes(&[c + at(0.038, 0.0, 0.0)], at(1.0, 0.0, 0.0), 0.0042)) };
    b.rides("rear chain tugs", tug(1.0).with(&tug(-1.0)), Finish::Gold, 0.06, "chain stay left");
    // pegs where the lower cranks were, and one more up the mast
    let step = |c: Vec3, from: f32, to: f32| { let l = to - from; let mut p = vec![[0.0, 0.0], [0.0, 0.0150], [0.004, 0.0165]]; for i in 0..((l - 0.012) / 0.0085) as usize { let k = 0.006 + 0.0085 * i as f32; p.extend([[k, 0.0165], [k + 0.001, 0.0150], [k + 0.003, 0.0150], [k + 0.004, 0.0165]]); } p.extend([[l - 0.003, 0.0165], [l, 0.0150], [l, 0.0]]); turned(c + x * from, x, &p, 32) };
    b.inner("climbing pegs", step(low, 0.040, 0.140).with(&step(low, 0.040, 0.140).mirrored()).with(&rod(low - x * 0.136, low + x * 0.136, 0.0060)), Finish::Alloy, 0.45, "lower bracket shell");
    let p = low.lerp(high, 0.44);
    b.rides("climbing step", step(p, 0.018, 0.112).with(&turned(p - x * 0.016, x, &[[0.0, 0.0145], [0.0, 0.0185], [0.034, 0.0185], [0.034, 0.0145]], 36)), Finish::Alloy, 0.25, "lower seat tube");
    // fork, stem and a short riser bar
    b.stage = 1;
    let crown = HEAD.axis(0.655);
    let along = HEAD.up();
    let ahead = HEAD.ahead();
    t = Tubes::new(Finish::Chrome, tube_steel());
    t.shaped(&mut b, "fork blade ~", &[crown + x * 0.036, HEAD.axis(0.52) + x * 0.043 + ahead * 0.002, HEAD.axis(0.42) + x * 0.047 + ahead * 0.010, front + x * 0.050], [0.0085, 0.0135], 1.2);
    t.put(&mut b, "fork steerer", &[crown, HEAD.axis(1.470)], 0.0140, 2.4);
    b.rides("fork crown", Mesh::sweep(&path(&[crown - x * 0.047 - along * 0.010, crown - x * 0.032 + along * 0.004, crown + along * 0.006, crown + x * 0.032 + along * 0.004, crown + x * 0.047 - along * 0.010], 0.004), &ellipse(0.0145, 0.0100, 18), true, false, |_| Vec3::Z, |_| 1.0), Finish::Chrome, 0.14, "fork steerer");
    b.rides("fork ends", boxed(front, [0.0024, 0.013, 0.011], 0.002).moved(x * 0.050).with(&boxed(front, [0.0024, 0.013, 0.011], 0.002).moved(x * -0.050)), Finish::Chrome, 0.06, "fork blade left");
    t.braze(&mut b, 9.0);
    headset(&mut b, foot, top, 0.0170, Finish::Gold);
    let steer = HEAD.axis(1.482);
    let clamp = steer + at(-0.052, 0.0, 0.012);
    let post = turned(HEAD.axis(1.458), along, &[[0.0, 0.0], [0.0, 0.0175], [0.003, 0.0185], [0.038, 0.0185], [0.041, 0.0175], [0.044, 0.010], [0.045, 0.0]], 36);
    b.lump("stem", post.with(&Mesh::sweep(&[steer, steer.lerp(clamp, 0.5), clamp], &ellipse(0.0150, 0.0150, 22), true, false, |_| Vec3::Y, |t| 1.05 - 0.15 * t)).with(&turned(clamp - x * 0.024, x, &[[0.0, 0.0], [0.0, 0.0190], [0.002, 0.0205], [0.046, 0.0205], [0.048, 0.0190], [0.048, 0.0]], 40)), Finish::Black, 0.32, "stem");
    b.inner("stem bolts", hexes(&[clamp + at(-0.021, 0.014, 0.010), clamp + at(-0.021, -0.014, 0.010), clamp + at(-0.021, 0.014, -0.010), clamp + at(-0.021, -0.014, -0.010)], at(-1.0, 0.0, 0.0), 0.0032), Finish::Gold, 0.02, "stem");
    let g = |y: f32, h: f32, u: f32| clamp + at(u, y, h);
    let mut bars = Tubes::new(Finish::Chrome, light_alloy());
    bars.put(&mut b, "handlebar middle", &[g(-0.050, 0.0, 0.0), g(0.050, 0.0, 0.0)], 0.0145, 2.4);
    let half = [g(0.048, 0.0, 0.0), g(0.085, 0.002, 0.0), g(0.135, 0.046, 0.006), g(0.180, 0.056, 0.012), g(0.350, 0.050, 0.052)];
    bars.put(&mut b, "handlebar ~", &half, 0.0112, 2.0);
    bars.braze(&mut b, 7.0);
    let (i, o) = (half[3].lerp(half[4], 0.28), half[4]);
    b.rides("bar grip ~", grip(i, o, 0.0150), Finish::Second, 0.05, "handlebar ~");
    b.rides("bar plug ~", turned(o, o - i, &[[0.0, 0.0], [0.0, 0.0165], [0.006, 0.0160], [0.010, 0.010], [0.011, 0.0]], 28), Finish::Paint, 0.02, "handlebar ~");
    let bell = half[2].lerp(half[3], 0.7);
    b.rides("bar bell", turned(bell + Vec3::Y * 0.018, at(0.10, 0.0, 1.0), &[[0.0, 0.0], [0.0, 0.0245], [0.004, 0.0250], [0.012, 0.0225], [0.019, 0.0150], [0.022, 0.0050], [0.026, 0.0045], [0.027, 0.0]], 44).with(&boxed(bell + Vec3::Y * 0.010, [0.010, 0.014, 0.0135], 0.004)), Finish::Gold, 0.08, "handlebar left");
    let lamp = clamp + at(-0.040, 0.0, -0.030);
    b.rides("bar lamp", turned(lamp, at(-1.0, 0.0, -0.08), &[[-0.030, 0.0], [-0.028, 0.013], [-0.004, 0.0170], [0.006, 0.0190], [0.010, 0.0190], [0.010, 0.0160]], 36).with(&boxed(lamp + at(0.018, 0.0, 0.014), [0.007, 0.010, 0.010], 0.003)), Finish::Black, 0.08, "handlebar middle");
    b.rides("bar lamp glass", turned(lamp, at(-1.0, 0.0, -0.08), &[[0.007, 0.0165], [0.011, 0.0140], [0.013, 0.0070], [0.0135, 0.0]], 32), Finish::LampGlass, 0.01, "handlebar middle");
    // seat, with a lamp on its post
    b.stage = 2;
    let post = high + mast * 0.598;
    seat_post(&mut b, high + mast * 0.410, post, 0.0136, Finish::Gold);
    b.lump("seat clamp", turned(seat_top - mast * 0.012, mast, &[[0.0, 0.0], [0.0, 0.0165], [0.002, 0.0180], [0.013, 0.0180], [0.015, 0.0165], [0.015, 0.0]], 36).with(&rod(seat_top + at(0.018, -0.011, -0.004), seat_top + at(0.018, 0.011, -0.004), 0.0040)), Finish::Black, 0.05, "seat post");
    saddle(&mut b, at(0.858, 0.0, 1.612), 0.280, 0.070, Finish::Leather, false, post);
    let tail = high + mast * 0.545 + at(0.022, 0.0, 0.0);
    b.rides("tail lamp", turned(tail, at(1.0, 0.0, -0.05), &[[-0.008, 0.0], [-0.008, 0.0150], [0.010, 0.0165], [0.012, 0.0160]], 32), Finish::Black, 0.03, "seat post");
    b.rides("tail lamp lens", turned(tail, at(1.0, 0.0, -0.05), &[[0.010, 0.0158], [0.018, 0.0120], [0.021, 0.0050], [0.0215, 0.0]], 32), Finish::RedLens, 0.02, "seat post");
    // a shackle lock hung in the upper frame
    let c = HEAD.axis(1.300) + at(0.180, 0.0, 0.020);
    let ring = [c + at(0.0, 0.0, -0.050), c + at(0.0, 0.0, 0.040), c + at(0.018, 0.0, 0.082), c + at(0.050, 0.0, 0.098), c + at(0.082, 0.0, 0.082), c + at(0.100, 0.0, 0.040), c + at(0.100, 0.0, -0.050)];
    b.rides("lock", Mesh::tube(&path(&ring, 0.004), 0.0070, 16).with(&turned(c + at(-0.022, 0.0, -0.056), at(1.0, 0.0, 0.0), &[[0.0, 0.0], [0.0, 0.0140], [0.004, 0.0160], [0.140, 0.0160], [0.144, 0.0140], [0.144, 0.0]], 32)), Finish::Black, 1.0, "top tube");
    // wheels: a deep gold rim behind, a plain one in front, with beads on the spokes
    b.stage = 3;
    let w = |rim_in, out: [f32; 2], kg| Laced { tyre: TYRE, rim: [0.0115, 0.0270], spokes: 32, wire: 0.0010, flange: 0.0270, out, cross: 1.00, rim_in, wire_in: Finish::Steel, kg, strong: 1.7e8 };
    let (wf, wr) = (w(Finish::Second, [0.034, 0.034], [0.45, 0.60, 0.22]), w(Finish::Gold, [0.036, 0.034], [0.45, 0.62, 0.22]));
    for (end, c, w, half, kg) in [("front", front, &wf, 0.046, 0.30), ("rear", rear, &wr, 0.058, 0.42)] {
        laced(&mut b, end, c, w);
        hub(&mut b, end, c, w.flange, w.out, half, 0.0130, if end == "front" { Finish::Chrome } else { Finish::Paint }, kg);
        lace(&mut b, end, c, w, 2.4);
        let mut beads = [Mesh::default(), Mesh::default(), Mesh::default()];
        for i in 0..14 {
            let k = i as f32 * 2.399;
            let r = 0.075 + 0.165 * ((i * 7 % 14) as f32 / 13.0);
            let (s, q) = k.sin_cos();
            let side = if i % 2 == 0 { 1.0 } else { -1.0 };
            let place = c + Vec3::new(side * 0.034 * (1.0 - r / 0.300), r * q, r * s);
            beads[i % 3].add(&blob(Vec3::splat(0.0070)).moved(place));
        }
        for (i, (m, f)) in beads.into_iter().zip([Finish::Paint, Finish::Second, Finish::Amber]).enumerate() {
            b.inner(&format!("{end} beads {i}"), m, f, 0.01, &format!("{end} wheel hub"));
        }
    }
    // the long chain, tight, down to one cog that never lets go
    let line = 0.0450;
    let cranks = Cranks { bb: high, arm: 0.170, at: -3.0, out: 0.062, rings: &[46], line, finish: Finish::Alloy, pedal: Pedal::Cage, kg: 1.20 };
    cranks.build(&mut b);
    b.inner("chain", chain(&[[BASE, rear.y, pitch_r(16, PITCH)], [HIGH[0], HIGH[1], pitch_r(46, PITCH)]], -line, PITCH, 0.0040), Finish::Gold, 0.62, "cranks");
    b.inner("rear cog", sprocket(16, PITCH, 0.0, 0.0030, 0).moved(rear - x * line).with(&turned(rear - x * (line - 0.002), -x, &[[0.0, 0.0], [0.0, 0.0200], [0.008, 0.0200], [0.008, 0.0]], 12)), Finish::Steel, 0.14, "rear wheel hub");
    // stickers' ghosts: bands of the other colour round the tubes
    let band = |a: Vec3, c: Vec3, k: f32, long: f32, r: f32| { let d = (c - a).normalize(); turned(a.lerp(c, k), d, &[[0.0, r - 0.001], [0.0, r + 0.0006], [long, r + 0.0006], [long, r - 0.001]], 36) };
    b.rides("frame bands lower", band(down[0], down[1], 0.40, 0.060, 0.0159).with(&band(down[0], down[1], 0.54, 0.012, 0.0159)), Finish::Paint, 0.01, "lower down tube");
    b.rides("frame bands upper", band(under[0], under[1], 0.40, 0.060, 0.0159).with(&band(under[0], under[1], 0.56, 0.012, 0.0159)), Finish::Second, 0.01, "down tube");
    b.rides("lock strap", cable(&[c + at(0.050, 0.0, 0.092), c + at(0.050, 0.010, 0.104), c + at(0.050, 0.018, 0.112)], 0.0040), Finish::Rubber, 0.02, "top tube");
    b.bolt("fork blade ~", "front wheel hub", front + x * 0.048, 12.0);
    b.bolt("chain stay ~", "rear wheel hub", rear + x * 0.060, 14.0);
    b.bolt("seat stay ~", "rear wheel hub", rear + x * 0.060 + at(-0.010, 0.0, 0.012), 10.0);
    b.bolt("tall stay ~", "rear wheel hub", rear + x * 0.060 + at(0.0, 0.0, 0.014), 10.0);
    for n in ["lower down tube", "lower seat tube"] {
        b.bolt_once(n, "lower bracket shell", low, 26.0);
    }
    b.bolt("chain stay ~", "lower bracket shell", low + at(0.016, 0.018, 0.0), 20.0);
    for (n, p) in [("down tube", high), ("seat tube", high), ("lower seat tube", high - at(0.004, 0.0, 0.022))] {
        b.bolt_once(n, "bottom bracket shell", p, 26.0);
    }
    b.bolt_once("bottom bracket shell", "cranks", high + x * 0.02, 26.0);
    for h in [0.690, 1.050, 1.420] {
        b.bolt_once("fork steerer", "head tube", HEAD.axis(h), 22.0);
    }
    b.bolt_once("fork steerer", "stem", HEAD.axis(1.465), 9.0);
    b.bolt_once("handlebar middle", "stem", clamp, 8.0);
    b.bolt_once("seat tube", "seat post", seat_top, 8.0);
    b.bolt_once("saddle", "seat post", post + Vec3::Y * 0.02, 3.5);
    b.done()
}
