// SPDX-License-Identifier: MPL-2.0
//! Jersey: a twenty-inch BMX bicycle as the professionals ride it. Short stays, nine-inch bars,
//! hollow three-piece cranks, a fat seat on a stub of a post, tan-walled tyres, one gear.

use super::kit::{Fit, Head, Laced, Tread, Tubes, Tyre, cable, casting, grip, hex, laced, lace, lever, pod, tube_steel};
use super::pedal::{Cranks, PITCH, Pedal, drive, headset, hub, rigid_fork};
use super::{Cycle, Stand, Ways};
use crate::kit::{Bench, Car, Drives, Finish, Piece, Trim, at, boxed, coil, ellipse, rod, turned};
use crate::rig::Fix;
use crate::shape::{Mesh, ease, path};
use bevy_math::Vec3;

const HEAD: Head = Head::new(14.5, 0.0285, 0.037);
const BASE: f32 = 0.921;
const TYRE: Tyre = Tyre { r: 0.262, wide: 0.060, bead: 0.2070, sag: 0.003, tread: Tread::Blocks };
const BB: [f32; 2] = [0.591, 0.305];

pub const CYCLE: Cycle = Cycle {
    car: Car {
        name: "jersey",
        trim: Trim { paint: [0.010, 0.085, 0.400], second: [0.9, 0.9, 0.88], metal: 0.75, seats: [0.330, 0.175, 0.075], carpet: [0.02; 3] },
        weighs: 11.4,
        drives: Drives { low: true, top_speed: 11.0, to_sixty: 60.0, grip: 0.95, front_drive: 0.0, redline_rpm: 140.0, drag_area: 0.45, spring: 60_000.0 },
        make,
    },
    fit: Fit {
        seat: Vec3::new(0.0, 0.711, -0.755),
        grip: Vec3::new(0.310, 0.990, -0.215),
        peg: Vec3::new(0.128, 0.3185, -0.421),
        head: Vec3::new(0.0, 0.62, -0.1318),
        up: Vec3::new(0.0, 0.968_148, -0.250_380),
        cranks: Some((Vec3::new(0.0, 0.305, -0.591), 0.170)),
        springs: [0.0, 0.0],
    },
    ways: Ways { stand: Stand::None, dirt: true, turns: Some(2.6), fixed: false },
};

fn wheel(out: [f32; 2]) -> Laced {
    Laced { tyre: TYRE, rim: [0.0200, 0.017], spokes: 36, wire: 0.0010, flange: 0.027, out, cross: 0.62, rim_in: Finish::Black, wire_in: Finish::Black, kg: [0.72, 0.50, 0.20], strong: 1.6e8 }
}

/// A weld: a row of overlapping ripples round the end of a tube.
fn bead(c: Vec3, along: Vec3, r: f32) -> Mesh {
    let d = along.normalize();
    let a = d.any_orthonormal_vector();
    let e = d.cross(a);
    let ring: Vec<Vec3> = (0..96).map(|i| { let (s, k) = (i as f32 / 96.0 * std::f32::consts::TAU).sin_cos(); c + (a * k + e * s) * r }).collect();
    Mesh::sweep(&ring, &ellipse(0.0022, 0.0030, 8), false, true, |_| d, |t| 1.0 + 0.16 * (t * std::f32::consts::TAU * 24.0).sin())
}

fn make() -> (Vec<Piece>, Vec<Fix>) {
    let mut b = Bench::default();
    let x = Vec3::X;
    let (front, rear) = (at(0.0, 0.0, TYRE.hub()), at(BASE, 0.0, TYRE.hub()));
    let bb = at(BB[0], 0.0, BB[1]);
    // frame: fat main tubes, one-piece seat stays, plates at the head, thick ends
    let (low, high) = (HEAD.axis(0.582), HEAD.axis(0.692));
    let seat_top = at(0.661, 0.0, 0.544);
    let (nose, back) = (HEAD.axis(0.668), at(0.6535, 0.0, 0.520));
    let chin = HEAD.axis(0.606);
    let mut t = Tubes::new(Finish::Paint, tube_steel());
    t.put(&mut b, "head tube", &[low, high], 0.0225, 1.8);
    t.put(&mut b, "top tube", &[nose, back], 0.0160, 0.9);
    t.put(&mut b, "down tube", &[chin, bb], 0.0190, 0.9);
    t.put(&mut b, "seat tube", &[bb, seat_top], 0.0160, 1.0);
    t.put(&mut b, "chain stay ~", &[bb + at(0.022, 0.020, 0.0), at(BB[0] + 0.085, 0.041, 0.294), at(BB[0] + 0.17, 0.052, 0.284), rear + x * 0.060 + at(-0.036, 0.0, 0.004)], 0.0100, 1.1);
    t.put(&mut b, "seat stay ~", &[at(0.668, 0.010, 0.506), at(0.712, 0.042, 0.468), at(0.775, 0.052, 0.408), rear + x * 0.060 + at(-0.026, 0.0, 0.030)], 0.0088, 1.0);
    b.lump("bottom bracket shell", turned(bb - x * 0.036, x, &[[0.0, 0.012], [0.0, 0.0255], [0.003, 0.0270], [0.069, 0.0270], [0.072, 0.0255], [0.072, 0.012]], 48), Finish::Paint, 0.30, "bottom bracket");
    let plate = casting(&[[-0.048, -0.004], [-0.036, 0.026], [-0.006, 0.026], [0.020, 0.018], [0.034, 0.013], [0.034, -0.013], [0.010, -0.018], [-0.020, -0.012]], -0.0032, 0.0032, 0.0014, 0.0).moved(rear);
    b.rides("rear dropouts", plate.clone().moved(x * 0.060).with(&plate.moved(x * -0.060)), Finish::Paint, 0.22, "chain stay left");
    let gusset = |l: &[[f32; 2]]| casting(l, -0.0100, 0.0100, 0.0030, 0.0);
    b.rides("frame gussets", gusset(&[[0.143, 0.592], [0.150, 0.576], [0.200, 0.552], [0.228, 0.536], [0.206, 0.560]]), Finish::Paint, 0.08, "down tube");
    let run = |a: Vec3, c: Vec3, k: f32| (a + (c - a).normalize() * k, c - a);
    let welds = [(run(nose, back, 0.0235), 0.0166), (run(back, nose, 0.0175), 0.0166), (run(chin, bb, 0.0265), 0.0196), (run(bb, chin, 0.0275), 0.0196), (run(bb, seat_top, 0.0275), 0.0166)];
    b.rides("frame welds", welds.iter().fold(Mesh::default(), |m, ((p, d), r)| m.with(&bead(*p, *d, *r))), Finish::Paint, 0.03, "down tube");
    // fork and bars
    b.stage = 1;
    let up = HEAD.up();
    let crown = HEAD.axis(0.560);
    rigid_fork(&mut b, &mut t, crown, front, Vec3::ZERO, 0.056, 0.0155, HEAD.axis(0.748));
    t.braze(&mut b, 9.0);
    headset(&mut b, low, high, 0.0215, Finish::Black);
    b.rides("headset spacer", turned(high + HEAD.up() * 0.012, HEAD.up(), &[[0.0, 0.0140], [0.0, 0.0175], [0.012, 0.0175], [0.012, 0.0140]], 32), Finish::Black, 0.02, "fork steerer");
    let clamp = HEAD.axis(0.752) + HEAD.ahead() * 0.052;
    let steer = HEAD.axis(0.728);
    let q = bevy_math::Quat::from_rotation_arc(Vec3::Y, up);
    let block = casting(&[[-0.064, -0.012], [-0.066, 0.012], [-0.050, 0.030], [-0.020, 0.024], [0.004, 0.021], [0.022, 0.014], [0.022, -0.016], [0.000, -0.023], [-0.040, -0.020]], -0.0255, 0.0255, 0.004, 0.0015);
    b.lump("stem", block.turned(q).moved(steer + up * 0.004), Finish::Black, 0.32, "stem");
    let face = |p: f32, h: f32| clamp + x * p + up * h + HEAD.ahead() * 0.014;
    let bolts = [(0.018, 0.016), (-0.018, 0.016), (0.018, -0.016), (-0.018, -0.016)].iter().fold(Mesh::default(), |m, (p, h)| m.with(&turned(face(*p, *h - 0.004), HEAD.ahead(), &[[-0.008, 0.0], [-0.008, 0.0045], [0.003, 0.0045], [0.004, 0.0036], [0.004, 0.0020], [0.001, 0.0018], [0.001, 0.0]], 18)));
    let cap = turned(HEAD.axis(0.748), up, &[[0.0, 0.0], [0.0, 0.0165], [0.005, 0.0165], [0.008, 0.013], [0.008, 0.005], [0.005, 0.004], [0.005, 0.0]], 36);
    b.inner("stem bolts", bolts.with(&cap), Finish::Steel, 0.04, "stem");
    let bend = |y: f32, h: f32, back: f32| clamp + x * y + up * h - HEAD.ahead() * back;
    let mut bars = Tubes::new(Finish::Black, tube_steel());
    bars.put(&mut b, "handlebar middle", &[bend(-0.062, 0.0, 0.0), bend(0.062, 0.0, 0.0)], 0.0111, 1.4);
    bars.put(&mut b, "handlebar rise ~", &[bend(0.060, 0.0, 0.0), bend(0.086, 0.012, 0.0), bend(0.128, 0.110, 0.001), bend(0.168, 0.205, 0.004), bend(0.198, 0.226, 0.010), bend(0.280, 0.232, 0.028), bend(0.368, 0.237, 0.048)], 0.0111, 1.2);
    bars.put(&mut b, "handlebar brace", &[bend(-0.140, 0.140, 0.002), bend(0.140, 0.140, 0.002)], 0.0095, 1.0);
    bars.braze(&mut b, 9.0);
    let (g0, g1) = (bend(0.218, 0.228, 0.014), bend(0.366, 0.237, 0.0475));
    let plug = turned(g1, g1 - g0, &[[0.0, 0.0], [0.0, 0.0165], [0.005, 0.0175], [0.010, 0.0165], [0.013, 0.010], [0.013, 0.0]], 28);
    b.rides("bar grip ~", grip(g0, g1, 0.0152).with(&plug), Finish::Rubber, 0.07, "handlebar rise ~");
    let perch = bend(-0.196, 0.222, 0.010);
    let ring = turned(perch - x * 0.008, x, &[[0.0, 0.0112], [0.0, 0.0150], [0.016, 0.0150], [0.016, 0.0112]], 28);
    b.rides("bar brake lever", lever(perch + HEAD.ahead() * 0.028, bend(-0.292, 0.216, -0.022), HEAD.ahead(), 0.0060).with(&boxed(perch + HEAD.ahead() * 0.016, [0.012, 0.008, 0.014], 0.004)).with(&ring), Finish::Black, 0.09, "handlebar rise right");
    // seat: a fat pad on a short post
    b.stage = 2;
    let d = (seat_top - bb).normalize();
    b.lump("seat post", rod(seat_top - d * 0.090, seat_top + d * 0.125, 0.0127), Finish::Black, 0.30, "seat post");
    b.lump("seat clamp", turned(seat_top - d * 0.010, d, &[[0.0, 0.0162], [0.0, 0.0208], [0.018, 0.0208], [0.018, 0.0130]], 36).with(&rod(seat_top + at(0.022, -0.014, -0.002), seat_top + at(0.022, 0.014, -0.002), 0.0048)), Finish::Black, 0.05, "seat post");
    let rows = [[0.586, 0.0, 0.700, 0.008, 0.007, 0.007, 2.2], [0.594, 0.0, 0.698, 0.019, 0.015, 0.016, 2.4], [0.640, 0.0, 0.690, 0.024, 0.019, 0.021, 2.6], [0.700, 0.0, 0.683, 0.034, 0.022, 0.024, 2.6], [0.755, 0.0, 0.685, 0.057, 0.026, 0.025, 2.6], [0.800, 0.0, 0.693, 0.070, 0.028, 0.026, 2.6], [0.830, 0.0, 0.700, 0.062, 0.024, 0.023, 2.5], [0.846, 0.0, 0.704, 0.026, 0.010, 0.010, 2.2]];
    let pad = pod(&rows, 120, 72).map(|p| {
        let line = (p.x.abs() - 0.44 * crate::works::glide(&rows.map(|r| [r[0], r[3]]), -p.z)).abs();
        p - Vec3::Y * (0.0016 * ease(0.0032, 0.0008, line) * ease(0.690, 0.700, p.y) * ease(0.600, 0.615, -p.z))
    });
    b.lump("saddle", pad, Finish::Black, 0.32, "saddle");
    b.inner("saddle bolt", turned(at(0.7005, 0.0, 0.7035), at(0.2, 0.0, 1.0), &[[0.0, 0.0], [0.0, 0.0085], [0.0022, 0.0080], [0.0022, 0.0045], [0.0, 0.0040], [0.0, 0.0]], 24), Finish::Steel, 0.02, "saddle");
    // wheels
    b.stage = 3;
    let (wf, wr) = (wheel([0.033, 0.033]), wheel([0.036, 0.030]));
    for (end, c, w, half) in [("front", front, &wf, 0.050), ("rear", rear, &wr, 0.055)] {
        laced(&mut b, end, c, w);
        hub(&mut b, end, c, w.flange, w.out, half, 0.0185, Finish::Black, if end == "front" { 0.32 } else { 0.50 });
        lace(&mut b, end, c, w, 2.6);
        // the tan wall, from the rim to the edge of the tread
        let rise = TYRE.r - TYRE.bead;
        let l: Vec<[f32; 2]> = [[0.70f32, 0.055], [0.80, 0.11], [0.92, 0.30], [0.998, 0.54], [0.980, 0.69]].iter().map(|p| [0.5 * TYRE.wide * p[0] + 0.0010, TYRE.bead + rise * p[1]]).collect();
        let wall = Mesh::grid(14, 180, |a, t| { let i = (a * 4.0).min(3.999); let (j, f) = (i as usize, i.fract()); let (s, k) = (t * std::f32::consts::TAU).sin_cos(); let r = l[j][1] + (l[j + 1][1] - l[j][1]) * f; let mut p = Vec3::new(l[j][0] + (l[j + 1][0] - l[j][0]) * f, r * k, r * s); p.y = p.y.max(-TYRE.hub()); p });
        let wall = super::kit::outward(wall.thick(0.0006));
        b.rides(&format!("{end} wheel tyre wall"), wall.both().moved(c), Finish::Leather, 0.04, &format!("{end} tyre"));
    }
    let nut = |c: Vec3, y: f32| turned(c + x * y, x * y.signum(), &[[-0.003, 0.0], [-0.003, 0.0125], [0.003, 0.0125], [0.004, 0.0100], [0.009, 0.0095], [0.010, 0.0085], [0.010, 0.0]], 32).with(&hex(c + x * (y + 0.010 * y.signum()), x * y.signum(), 0.0070));
    b.inner("front wheel axle bolts", nut(front, 0.062).with(&nut(front, -0.062)), Finish::Black, 0.06, "front wheel hub");
    b.inner("rear wheel axle bolts", nut(rear, 0.067).with(&nut(rear, -0.067)), Finish::Black, 0.06, "rear wheel hub");
    // drive
    let line = 0.042;
    let cranks = Cranks { bb, arm: 0.170, at: 0.0, out: 0.066, rings: &[25], line, finish: Finish::Black, pedal: Pedal::Moulded, kg: 1.45 };
    cranks.build(&mut b);
    b.inner("rear cog", super::kit::sprocket(9, PITCH, 0.0, 0.0026, 0).moved(rear - x * line), Finish::Steel, 0.06, "rear wheel hub");
    drive(&mut b, bb, 25, rear, 9, line, 0.32);
    // the one brake: two arms crossed over the tyre, pivoting under the seat stays
    let e = (at(0.712, 0.0, 0.468) - rear).normalize();
    let under = e.cross(x).normalize();
    let under = if under.y > 0.0 { -under } else { under };
    let spot = |r: f32, y: f32, off: f32| rear + e * r + x * y + under * off;
    let (mut arms, mut pads, mut bits) = (Mesh::default(), Mesh::default(), Mesh::default());
    for s in [1.0f32, -1.0] {
        let z = 0.017 + 0.004 * s;
        let l = path(&[spot(0.196, 0.036 * s, z), spot(0.222, 0.043 * s, z), spot(0.250, 0.043 * s, z), spot(0.276, 0.026 * s, z), spot(0.288, -0.004 * s, z), spot(0.292, -0.030 * s, z)], 0.004);
        arms.add(&Mesh::sweep(&l, &ellipse(0.0085, 0.0048, 16), true, false, |_| under, |t| 1.15 - 0.40 * t));
        pads.add(&boxed(Vec3::ZERO, [0.0050, 0.0055, 0.025], 0.002).turned(bevy_math::Quat::from_rotation_arc(Vec3::Z, under)).moved(spot(0.199, 0.0265 * s, 0.012)));
        bits.add(&rod(spot(0.238, 0.043 * s, 0.002), spot(0.238, 0.043 * s, 0.027), 0.0055)).add(&hex(spot(0.238, 0.043 * s, 0.027), under, 0.0060));
        bits.add(&coil(spot(0.238, 0.043 * s, 0.006), spot(0.238, 0.043 * s, 0.013), 0.0085, 0.0009, 3.0));
        bits.add(&rod(spot(0.292, -0.030 * s, z), spot(0.330, 0.0, 0.010), 0.0009));
    }
    b.rides("rear brake", arms, Finish::Black, 0.30, "seat stay left");
    b.rides("rear brake shoes", pads, Finish::Rubber, 0.04, "seat stay left");
    b.rides("rear brake springs", bits, Finish::Steel, 0.04, "seat stay left");
    b.rides("bar brake cable", cable(&[perch + HEAD.ahead() * 0.016 + x * 0.012, bend(-0.105, 0.180, -0.075), bend(0.010, 0.060, -0.085), HEAD.axis(0.690) + HEAD.ahead() * 0.062 + x * 0.036], 0.0025), Finish::Black, 0.02, "handlebar middle");
    b.rides("brake cable", cable(&[HEAD.axis(0.690) + HEAD.ahead() * 0.062 + x * 0.036, HEAD.axis(0.655) + x * 0.036, at(0.250, 0.014, 0.622), at(0.42, 0.012, 0.575), at(0.60, 0.012, 0.522), at(0.664, 0.022, 0.492), spot(0.330, 0.0, 0.010)], 0.0025), Finish::Black, 0.03, "top tube");
    // held together
    b.bolt("fork blade ~", "front wheel hub", front + x * 0.054, 14.0);
    b.bolt("chain stay ~", "rear wheel hub", rear + x * 0.058 + at(-0.020, 0.0, 0.0), 16.0);
    b.bolt("seat stay ~", "rear wheel hub", rear + x * 0.058 + at(-0.014, 0.0, 0.016), 10.0);
    for n in ["down tube", "seat tube"] {
        b.bolt_once(n, "bottom bracket shell", bb, 30.0);
    }
    b.bolt("chain stay ~", "bottom bracket shell", bb + at(0.022, 0.02, 0.0), 24.0);
    b.bolt_once("bottom bracket shell", "cranks", bb + x * 0.02, 30.0);
    b.bolt_once("fork steerer", "head tube", HEAD.axis(0.595), 26.0);
    b.bolt_once("fork steerer", "head tube", HEAD.axis(0.68), 26.0);
    b.bolt_once("fork steerer", "stem", HEAD.axis(0.732), 14.0);
    b.bolt_once("handlebar middle", "stem", clamp, 12.0);
    b.bolt_once("seat tube", "seat post", seat_top, 9.0);
    b.bolt_once("saddle", "seat post", seat_top + d * 0.120, 4.0);
    b.done()
}
