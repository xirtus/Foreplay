// SPDX-License-Identifier: MPL-2.0
//! Jersey: a twenty-inch BMX bicycle. Short stays, high bars with a cross brace, one gear.

use super::kit::{Fit, Head, Laced, Tread, Tubes, Tyre, cable, casting, grip, laced, lace, lever, tube_steel};
use super::pedal::{Cranks, Pedal, PITCH, drive, headset, hub, rigid_fork, rim_brake, saddle, seat_post};
use super::Cycle;
use crate::kit::{Bench, Car, Drives, Finish, Piece, Trim, at, boxed, rod, turned};
use crate::rig::Fix;
use crate::shape::Mesh;
use bevy_math::Vec3;

const HEAD: Head = Head::new(15.0, 0.035, 0.032);
const BASE: f32 = 0.955;
const TYRE: Tyre = Tyre { r: 0.255, wide: 0.053, bead: 0.206, sag: 0.003, tread: Tread::Blocks };
const BB: [f32; 2] = [0.602, 0.292];

pub const CYCLE: Cycle = Cycle {
    car: Car {
        name: "jersey",
        trim: Trim { paint: [0.02, 0.30, 0.62], second: [0.9, 0.9, 0.88], metal: 0.5, seats: [0.02; 3], carpet: [0.02; 3] },
        weighs: 11.8,
        drives: Drives { low: true, top_speed: 11.0, to_sixty: 60.0, grip: 0.95, front_drive: 0.0, redline_rpm: 140.0, drag_area: 0.45, spring: 60_000.0 },
        make,
    },
    fit: Fit {
        seat: Vec3::new(0.0, 0.655, -0.735),
        grip: Vec3::new(0.310, 0.984, -0.213),
        peg: Vec3::new(0.128, 0.300, -0.427),
        head: Vec3::new(0.0, 0.62, -0.131),
        up: Vec3::new(0.0, 0.965_925_8, -0.258_819_04),
        cranks: Some((Vec3::new(0.0, 0.292, -0.602), 0.175)),
        springs: [0.0, 0.0],
    },
};

fn wheel(out: [f32; 2]) -> Laced {
    Laced { tyre: TYRE, rim: [0.0175, 0.016], spokes: 36, wire: 0.0010, flange: 0.026, out, cross: 0.62, rim_in: Finish::Black, wire_in: Finish::Steel, kg: [0.72, 0.50, 0.20], strong: 1.6e8 }
}

fn make() -> (Vec<Piece>, Vec<Fix>) {
    let mut b = Bench::default();
    let (front, rear) = (at(0.0, 0.0, TYRE.hub()), at(BASE, 0.0, TYRE.hub()));
    let bb = at(BB[0], 0.0, BB[1]);
    // frame
    let (low, high) = (HEAD.axis(0.572), HEAD.axis(0.690));
    let seat_top = at(0.676, 0.0, 0.512);
    let mut t = Tubes::new(Finish::Paint, tube_steel());
    t.put(&mut b, "head tube", &[low, high], 0.0205, 2.0);
    t.put(&mut b, "top tube", &[HEAD.axis(0.668), at(0.672, 0.0, 0.498)], 0.0175, 0.95);
    t.put(&mut b, "down tube", &[HEAD.axis(0.600), bb], 0.0191, 0.95);
    t.put(&mut b, "seat tube", &[bb, seat_top], 0.0159, 1.1);
    let x = Vec3::X;
    let drop = rear - at(0.012, 0.0, 0.0) * -1.0;
    t.put(&mut b, "chain stay ~", &[bb + at(0.022, 0.020, 0.0), at(BB[0] + 0.12, 0.046, 0.283), rear + x * 0.062 + at(-0.02, 0.0, 0.003)], 0.0105, 1.1);
    t.put(&mut b, "seat stay ~", &[at(0.676, 0.012, 0.484), at(0.735, 0.044, 0.432), rear + x * 0.062 + at(-0.012, 0.0, 0.012)], 0.0085, 1.0);
    b.lump("bottom bracket shell", turned(bb - x * 0.036, x, &[[0.0, 0.012], [0.0, 0.0245], [0.072, 0.0245], [0.072, 0.012]], 40), Finish::Paint, 0.30, "bottom bracket");
    let plate = |s: f32| casting(&[[-0.030, 0.012], [0.004, 0.024], [0.024, 0.010], [0.024, -0.010], [-0.030, -0.010]], -0.003, 0.003, 0.0012, 0.0).moved(drop + x * (0.062 * s) + at(-0.012, 0.0, 0.0));
    b.rides("rear dropouts", plate(1.0).with(&plate(-1.0)), Finish::Paint, 0.22, "chain stay left");
    // fork and bars
    b.stage = 1;
    let crown = HEAD.axis(0.555);
    rigid_fork(&mut b, &mut t, crown, front, Vec3::ZERO, 0.054, 0.0145, HEAD.axis(0.742));
    t.braze(&mut b, 9.0);
    headset(&mut b, low, high, 0.0205, Finish::Black);
    let clamp = HEAD.axis(0.752) + HEAD.ahead() * 0.050;
    let steer = HEAD.axis(0.728);
    b.lump("stem", boxed(Vec3::ZERO, [0.0245, 0.021, 0.036], 0.007).turned(bevy_math::Quat::from_rotation_arc(Vec3::Y, HEAD.up())).moved(steer.lerp(clamp, 0.45) + HEAD.up() * 0.002).with(&rod(clamp - x * 0.027, clamp + x * 0.027, 0.0195)), Finish::Black, 0.32, "stem");
    b.inner("stem bolts", [(0.018, 0.012), (-0.018, 0.012), (0.018, -0.012), (-0.018, -0.012)].iter().fold(Mesh::default(), |m, (p, q)| m.with(&rod(clamp + x * *p + HEAD.up() * *q, clamp + x * *p + HEAD.up() * *q + HEAD.ahead() * 0.0215, 0.0032))), Finish::Steel, 0.04, "stem");
    let up = HEAD.up();
    let bend = |y: f32, h: f32, back: f32| clamp + x * y + up * h - HEAD.ahead() * back;
    let mut bars = Tubes::new(Finish::Chrome, tube_steel());
    bars.put(&mut b, "handlebar middle", &[bend(-0.062, 0.0, 0.0), bend(0.062, 0.0, 0.0)], 0.0111, 1.4);
    bars.put(&mut b, "handlebar rise ~", &[bend(0.060, 0.0, 0.0), bend(0.094, 0.018, 0.0), bend(0.140, 0.125, 0.002), bend(0.180, 0.213, 0.006), bend(0.215, 0.232, 0.013), bend(0.300, 0.236, 0.032), bend(0.375, 0.239, 0.049)], 0.0111, 1.2);
    bars.put(&mut b, "handlebar brace", &[bend(-0.150, 0.150, 0.003), bend(0.150, 0.150, 0.003)], 0.0080, 1.0);
    bars.braze(&mut b, 9.0);
    b.rides("bar grip ~", grip(bend(0.245, 0.233, 0.020), bend(0.378, 0.239, 0.050), 0.0155), Finish::Rubber, 0.07, "handlebar rise ~");
    let perch = bend(-0.205, 0.230, 0.010);
    b.rides("bar brake lever", lever(perch + HEAD.ahead() * 0.026, bend(-0.300, 0.224, -0.018), HEAD.ahead(), 0.0055).with(&boxed(perch + HEAD.ahead() * 0.012, [0.014, 0.010, 0.022], 0.005)), Finish::Black, 0.09, "handlebar rise right");
    // seat
    b.stage = 2;
    let clamp_at = at(0.7265, 0.0, 0.610);
    seat_post(&mut b, at(0.655, 0.0, 0.445), clamp_at, 0.0127, Finish::Black);
    let d = (seat_top - bb).normalize();
    b.lump("seat clamp", turned(seat_top - d * 0.010, d, &[[0.0, 0.0150], [0.0, 0.0205], [0.016, 0.0205], [0.016, 0.0130]], 32), Finish::Black, 0.05, "seat post");
    saddle(&mut b, at(0.775, 0.0, 0.660), 0.235, 0.066, Finish::Black, false, clamp_at);
    // wheels
    b.stage = 3;
    let (wf, wr) = (wheel([0.033, 0.033]), wheel([0.036, 0.030]));
    for (end, c, w, half) in [("front", front, &wf, 0.050), ("rear", rear, &wr, 0.055)] {
        laced(&mut b, end, c, w);
        hub(&mut b, end, c, w.flange, w.out, half, 0.0165, Finish::Black, if end == "front" { 0.32 } else { 0.50 });
        lace(&mut b, end, c, w, 2.6);
    }
    // drive
    let line = 0.042;
    let cranks = Cranks { bb, arm: 0.175, at: 0.0, out: 0.066, rings: &[25], line, finish: Finish::Black, pedal: Pedal::Platform, kg: 1.45 };
    cranks.build(&mut b);
    b.inner("rear cog", super::kit::sprocket(9, PITCH, 0.0, 0.0026, 0).moved(rear - x * line), Finish::Steel, 0.06, "rear wheel hub");
    drive(&mut b, bb, 25, rear, 9, line, 0.32);
    // the one brake
    let bridge = at(0.742, 0.0, 0.446);
    rim_brake(&mut b, "rear brake", bridge, Vec3::new(0.0235, 0.018, -0.030), "seat stay left", Finish::Black);
    b.rides("bar brake cable", cable(&[perch + HEAD.ahead() * 0.015, bend(-0.10, 0.17, -0.055), HEAD.axis(0.735) + HEAD.ahead() * 0.075 + x * 0.01], 0.0025), Finish::Black, 0.02, "handlebar middle");
    b.rides("brake cable", cable(&[HEAD.axis(0.712) + HEAD.ahead() * 0.028 + x * 0.018, HEAD.axis(0.690) + x * 0.030, at(0.20, 0.021, 0.655), at(0.42, 0.021, 0.579), at(0.62, 0.019, 0.508), at(0.700, 0.017, 0.482), bridge + Vec3::Y * 0.020], 0.0025), Finish::Black, 0.03, "top tube");
    // held together
    b.bolt("fork blade ~", "front wheel hub", front + x * 0.052, 14.0);
    b.bolt("chain stay ~", "rear wheel hub", rear + x * 0.060, 16.0);
    b.bolt("seat stay ~", "rear wheel hub", rear + x * 0.060 + at(-0.012, 0.0, 0.014), 10.0);
    for n in ["down tube", "seat tube"] {
        b.bolt_once(n, "bottom bracket shell", bb, 30.0);
    }
    b.bolt("chain stay ~", "bottom bracket shell", bb + at(0.022, 0.02, 0.0), 24.0);
    b.bolt_once("bottom bracket shell", "cranks", bb + x * 0.02, 30.0);
    b.bolt_once("fork steerer", "head tube", HEAD.axis(0.585), 26.0);
    b.bolt_once("fork steerer", "head tube", HEAD.axis(0.68), 26.0);
    b.bolt_once("fork steerer", "stem", HEAD.axis(0.735), 14.0);
    b.bolt_once("handlebar middle", "stem", clamp, 12.0);
    b.bolt_once("seat tube", "seat post", seat_top, 9.0);
    b.bolt_once("saddle", "seat post", clamp_at + Vec3::Y * 0.03, 4.0);
    b.done()
}
