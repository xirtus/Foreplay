// SPDX-License-Identifier: MPL-2.0
//! Burlap: a two-stroke dirt bike of 2004. A quarter-litre single hung in a frame of two alloy
//! beams, long soft suspension, knobbly tyres and red plastic that bends before it breaks.

use super::kit::{Fit, Head, Laced, Tread, Tubes, Tyre, cable, casting, chain, column, disc, hexes, hollow, laced, lace, light_alloy, plastic, pod, shock, spider, sprocket, pitch_r, tube_steel};
use super::moto::{Fork, Hands, bars, calliper, panel, peg};
use super::Cycle;
use crate::kit::{Bench, Car, Drives, Finish, Piece, Trim, at, boxed, ellipse, rod, turned};
use crate::rig::Fix;
use crate::shape::{Mesh, ease, path};
use bevy_math::Vec3;

const HEAD: Head = Head::new(26.5, 0.107, 0.026);
const BASE: f32 = 1.481;
const FRONT: Tyre = Tyre { r: 0.340, wide: 0.076, bead: 0.268, sag: -0.008, tread: Tread::Knobs };
const REAR: Tyre = Tyre { r: 0.330, wide: 0.098, bead: 0.244, sag: -0.008, tread: Tread::Knobs };
const PITCH: f32 = 0.015_875;
const PIVOT: [f32; 2] = [0.900, 0.408];

pub const CYCLE: Cycle = Cycle {
    car: Car {
        name: "burlap",
        trim: Trim { paint: [0.62, 0.012, 0.010], second: [0.82, 0.82, 0.80], metal: 0.0, seats: [0.02; 3], carpet: [0.02; 3] },
        weighs: 105.0,
        drives: Drives { low: false, top_speed: 33.0, to_sixty: 4.0, grip: 0.95, front_drive: 0.0, redline_rpm: 9000.0, drag_area: 0.50, spring: 9_000.0 },
        make,
    },
    fit: Fit {
        seat: Vec3::new(0.0, 0.940, -0.860),
        grip: Vec3::new(0.343, 1.183, -0.444),
        peg: Vec3::new(0.205, 0.415, -0.905),
        head: Vec3::new(0.0, 0.88, -0.3317),
        up: Vec3::new(0.0, 0.894_934, -0.446_198),
        cranks: None,
        springs: [0.305, 0.320],
    },
};

fn wheel(tyre: Tyre, rim: [f32; 2], out: [f32; 2], flange: f32, kg: [f32; 3]) -> Laced {
    Laced { tyre, rim, spokes: 36, wire: 0.0019, flange, out, cross: 0.45, rim_in: Finish::Silver, wire_in: Finish::Steel, kg, strong: 5.0e8 }
}

fn make() -> (Vec<Piece>, Vec<Fix>) {
    let mut b = Bench::default();
    let x = Vec3::X;
    let (front, rear) = (at(0.0, 0.0, FRONT.hub()), at(BASE, 0.0, REAR.hub()));
    let pivot = at(PIVOT[0], 0.0, PIVOT[1]);
    // two alloy beams, a cradle under the engine, and a light frame for the seat
    let mut t = Tubes::new(Finish::Silver, light_alloy());
    t.put(&mut b, "head tube", &[HEAD.axis(0.815), HEAD.axis(0.945)], 0.030, 5.0);
    t.shaped(&mut b, "frame beam ~", &[at(0.345, 0.022, 0.870), at(0.42, 0.062, 0.838), at(0.56, 0.104, 0.772), at(0.74, 0.112, 0.680), at(0.855, 0.108, 0.580), at(0.893, 0.106, 0.480), at(0.890, 0.104, 0.385)], [0.0125, 0.034], 3.4);
    t.shaped(&mut b, "frame down tube", &[at(0.352, 0.0, 0.815), at(0.425, 0.0, 0.640), at(0.500, 0.0, 0.440)], [0.019, 0.026], 3.0);
    t.put(&mut b, "frame cradle ~", &[at(0.492, 0.014, 0.460), at(0.520, 0.050, 0.385), at(0.575, 0.070, 0.345), at(0.76, 0.080, 0.335), at(0.885, 0.098, 0.375)], 0.0150, 2.6);
    t.braze(&mut b, 26.0);
    let mut s = Tubes::new(Finish::Silver, light_alloy());
    s.put(&mut b, "seat frame ~", &[at(0.775, 0.088, 0.715), at(0.92, 0.075, 0.795), at(1.10, 0.070, 0.850), at(1.300, 0.060, 0.885)], 0.0105, 2.0);
    s.put(&mut b, "seat stay ~", &[at(0.880, 0.098, 0.585), at(1.02, 0.085, 0.705), at(1.190, 0.069, 0.858)], 0.0095, 2.0);
    s.braze(&mut b, 9.0);
    b.weld("seat frame ~", "frame beam ~", 0.055, 0.02, 9.0);
    b.weld("seat stay ~", "frame beam ~", 0.055, 0.02, 9.0);
    b.rides("frame gussets", panel(&[[0.36, 0.905], [0.37, 0.80], [0.47, 0.775], [0.50, 0.825]], |u, _| 0.020 + 0.42 * (u - 0.35), 0.004).both(), Finish::Silver, 0.4, "head tube");
    // engine
    b.stage = 1;
    engine(&mut b);
    // swinging arm, shock and its link
    b.stage = 2;
    let mut a = Tubes::new(Finish::Silver, light_alloy());
    a.shaped(&mut b, "swing arm ~", &[pivot + x * 0.080, at(1.03, 0.092, 0.402), at(1.25, 0.098, 0.366), rear + x * 0.098 + at(0.030, 0.0, 0.0)], [0.0150, 0.031], 3.0);
    a.put(&mut b, "swing arm bridge", &[at(1.045, -0.092, 0.402), at(1.045, 0.092, 0.402)], 0.026, 3.0);
    a.braze(&mut b, 30.0);
    b.lump("swing arm axle", rod(pivot - x * 0.125, pivot + x * 0.125, 0.0085).with(&hexes(&[pivot + x * 0.125], x, 0.012)).with(&hexes(&[pivot - x * 0.125], -x, 0.012)), Finish::Steel, 0.6, "swing arm axle");
    b.bolt("swing arm ~", "swing arm axle", pivot + x * 0.080, 45.0);
    b.bolt("frame beam ~", "swing arm axle", pivot + x * 0.106, 45.0);
    let foot = at(1.000, 0.0, 0.345);
    shock(&mut b, "shock", foot, at(0.845, 0.0, 0.725), 0.043, 0.0068, 7.5, Finish::White, 4.6);
    b.lump("shock reservoir", turned(at(0.80, -0.045, 0.700), at(0.35, -0.2, 0.9), &[[0.0, 0.0], [0.0, 0.024], [0.004, 0.026], [0.110, 0.026], [0.116, 0.022], [0.116, 0.0]], 36), Finish::Silver, 0.5, "shock");
    b.lump("shock link", casting(&[[0.965, 0.372], [1.035, 0.352], [1.055, 0.3185], [1.020, 0.306], [0.955, 0.325]], -0.026, 0.026, 0.004, 0.0).with(&rod(at(0.975, 0.034, 0.330), at(0.840, 0.034, 0.348), 0.0075)).with(&rod(at(0.975, -0.034, 0.330), at(0.840, -0.034, 0.348), 0.0075)), Finish::Silver, 1.0, "shock");
    b.bolt("frame beam ~", "shock damper", at(0.845, 0.075, 0.655), 18.0);
    b.bolt_once("swing arm bridge", "shock damper", foot + at(0.02, 0.0, 0.03), 24.0);
    // fork and bars
    b.stage = 3;
    let up = HEAD.up();
    let fork = Fork { head: HEAD, y: 0.106, upper: [0.565, 0.992, 0.0270], lower: [0.372, 0.700, 0.0235], mm: [2.6, 2.4], finish: [Finish::Silver, Finish::Steel], yokes: [0.792, 0.962], thick: [0.042, 0.032], yoke: Finish::Silver, neck: [0.825, 0.935] };
    fork.build(&mut b, &light_alloy(), &tube_steel());
    let lug = casting(&[[-0.024, FRONT.hub() - 0.028], [-0.028, FRONT.hub() + 0.020], [0.020, FRONT.hub() + 0.105], [0.066, FRONT.hub() + 0.085], [0.048, FRONT.hub() + 0.010], [0.024, FRONT.hub() - 0.024]], 0.076, 0.128, 0.010, 0.0);
    b.rides("fork lug ~", lug, Finish::Silver, 0.65, "fork slider ~");
    let mid = |h: f32| h * 0.4986 - 0.134;
    let side = |h: f32, w: f32| [mid(h) + w, h];
    b.rides("fork guard ~", panel(&[side(0.350, -0.050), side(0.500, -0.036), side(0.655, -0.030), side(0.672, 0.0), side(0.655, 0.032), side(0.500, 0.034), side(0.380, 0.040), side(0.345, 0.0)], |u, h| 0.137 - 9.0 * (u - mid(h)).powi(2), 0.0025), Finish::Second, 0.10, "fork slider ~");
    let clamp = HEAD.axis(0.995) + HEAD.ahead() * 0.030 + up * 0.012;
    b.lump("stem bar clamps", boxed(clamp - up * 0.020, [0.016, 0.026, 0.020], 0.006).moved(x * 0.052).with(&boxed(clamp - up * 0.020, [0.016, 0.026, 0.020], 0.006).moved(x * -0.052)), Finish::Silver, 0.4, "stem");
    let g = |y: f32, h: f32, back: f32| at(-clamp.z + back, y, clamp.y + h);
    bars(&mut b, &[g(0.075, 0.0, 0.0), g(0.105, 0.012, 0.002), g(0.190, 0.120, 0.028), g(0.225, 0.150, 0.040), g(0.300, 0.160, 0.062), g(0.402, 0.170, 0.096)], 0.0111, 2.8, Finish::Alloy, &tube_steel(), "stem");
    b.rides("bar pad", turned(g(-0.125, 0.098, 0.015), x, &[[0.0, 0.0], [0.0, 0.020], [0.006, 0.026], [0.244, 0.026], [0.250, 0.020], [0.250, 0.0]], 24), Finish::Red, 0.12, "handlebar middle");
    b.rides("bar brace", rod(g(-0.166, 0.092, 0.018), g(0.166, 0.092, 0.018), 0.0065), Finish::Alloy, 0.14, "handlebar middle");
    let hands = Hands { inner: g(0.283, 0.158, 0.056), outer: g(0.405, 0.170, 0.097), ahead: at(-0.93, 0.0, -0.28).normalize(), r: 0.0160, long: 0.125, finish: Finish::Silver, fluid: [false, true], switches: false };
    hands.build(&mut b, "handlebar ~");
    b.rides("bar throttle", turned(g(-0.283, 0.158, 0.056), x, &[[0.0, 0.0], [0.0, 0.024], [0.032, 0.026], [0.036, 0.020], [0.036, 0.0]], 24), Finish::Black, 0.10, "handlebar right");
    b.rides("bar cables", cable(&[g(-0.250, 0.150, 0.030), g(-0.170, 0.110, -0.050), g(-0.07, 0.03, -0.075), at(0.40, -0.05, 0.93), at(0.53, -0.03, 0.80)], 0.0030).with(&cable(&[g(0.235, 0.160, 0.010), g(0.160, 0.110, -0.060), g(0.07, 0.02, -0.080), at(0.40, 0.055, 0.90), at(0.56, 0.095, 0.66), at(0.66, 0.085, 0.545)], 0.0030)), Finish::Black, 0.12, "handlebar middle");
    // wheels
    b.stage = 4;
    let (wf, wr) = (wheel(FRONT, [0.0205, 0.020], [0.026, 0.028], 0.036, [4.0, 1.9, 0.75]), wheel(REAR, [0.0270, 0.021], [0.030, 0.028], 0.044, [5.6, 2.3, 0.95]));
    for (end, c, w, half, r, kg) in [("front", front, &wf, 0.062, 0.021, 1.2), ("rear", rear, &wr, 0.076, 0.026, 2.0)] {
        laced(&mut b, end, c, w);
        super::pedal::hub(&mut b, end, c, w.flange, w.out, half, r, Finish::Silver, kg);
        lace(&mut b, end, c, w, 9.0);
    }
    b.inner("front wheel disc", disc(0.120, 0.093, 0.003, true).with(&spider(0.034, 0.096, 0.003, 6, 0.007)).moved(front + x * 0.056), Finish::Steel, 0.9, "front wheel hub");
    b.inner("rear wheel disc", disc(0.120, 0.092, 0.004, true).with(&spider(0.040, 0.095, 0.004, 6, 0.007)).moved(rear - x * 0.062), Finish::Steel, 0.9, "rear wheel hub");
    let line = 0.066;
    b.inner("rear sprocket", sprocket(48, PITCH, 0.072, 0.006, 6).with(&spider(0.044, 0.090, 0.006, 6, 0.009)).moved(rear + x * line), Finish::Silver, 0.5, "rear wheel hub");
    calliper(&mut b, "front brake", front + x * 0.056 + at(0.098, 0.0, 0.052), at(0.098, 0.0, 0.052), 0.038, 2, Finish::Silver, "fork slider left");
    calliper(&mut b, "rear brake", rear - x * 0.062 + at(-0.110, 0.0, 0.024), at(-0.110, 0.0, 0.024), 0.030, 1, Finish::Silver, "swing arm right");
    b.rides("front brake hose", cable(&[front + at(0.13, 0.075, 0.09), at(0.17, 0.135, 0.52), at(0.20, 0.135, 0.68), at(0.235, 0.05, 0.86), at(0.27, -0.12, 1.02), g(-0.215, 0.155, -0.010)], 0.0035), Finish::Black, 0.12, "fork slider left");
    let gear = at(0.832, line, 0.415);
    b.inner("engine sprocket", sprocket(13, PITCH, 0.0, 0.006, 0).moved(gear), Finish::Steel, 0.2, "engine");
    b.inner("chain", chain(&[[BASE, REAR.hub(), pitch_r(48, PITCH)], [-gear.z, gear.y, pitch_r(13, PITCH)]], line, PITCH, 0.0064), Finish::Steel, 1.5, "rear wheel hub");
    b.rides("chain guide", casting(&[[1.27, 0.285], [1.265, 0.250], [1.30, 0.226], [1.36, 0.226], [1.385, 0.262], [1.36, 0.330], [1.30, 0.345]], 0.050, 0.086, 0.004, 0.0), Finish::Black, 0.2, "swing arm left");
    b.rides("chain slider", casting(&[[0.880, 0.455], [0.895, 0.470], [1.04, 0.452], [1.10, 0.430], [1.10, 0.420], [1.02, 0.436], [0.905, 0.448]], 0.052, 0.094, 0.003, 0.0), Finish::Black, 0.12, "swing arm left");
    b.bolt("fork slider ~", "front wheel hub", front + x * 0.090 + at(0.02, 0.0, 0.03), 45.0);
    b.bolt("swing arm ~", "rear wheel hub", rear + x * 0.092, 45.0);
    let blocks = boxed(rear + x * 0.116, [0.004, 0.020, 0.028], 0.003).with(&hexes(&[rear + x * 0.120], x, 0.013));
    b.rides("rear axle blocks ~", blocks, Finish::Alloy, 0.15, "swing arm ~");
    // pegs, pedal, shifter, starter
    b.stage = 5;
    b.rides("foot peg ~", {
        let c = at(0.905, 0.205, 0.402);
        let mut m = boxed(c, [0.050, 0.007, 0.024], 0.003).drop(|p| crate::shape::rounded(bevy_math::Vec2::new(((p.x - c.x) / 0.030).fract() * 0.030 - 0.008 * (p.x - c.x).signum(), p.z - c.z), bevy_math::Vec2::new(0.009, 0.014), 0.003).clamp(-0.01, 0.01));
        for i in 0..7 {
            for z in [0.021f32, -0.021] {
                m.add(&turned(c + Vec3::new(-0.045 + 0.015 * i as f32, 0.005, z), Vec3::Y, &[[0.0, 0.004], [0.007, 0.0015], [0.0072, 0.0]], 6));
            }
        }
        m.with(&boxed(at(0.905, 0.138, 0.398), [0.022, 0.012, 0.016], 0.004))
    }, Finish::Steel, 0.35, "frame beam ~");
    b.rides("brake pedal", Mesh::sweep(&path(&[at(0.90, -0.128, 0.375), at(0.83, -0.150, 0.362), at(0.76, -0.158, 0.385), at(0.735, -0.158, 0.398)], 0.006), &ellipse(0.0055, 0.0095, 14), true, false, |_| Vec3::Y, |_| 1.0).with(&boxed(at(0.725, -0.165, 0.402), [0.016, 0.005, 0.016], 0.003)), Finish::Steel, 0.35, "frame beam right");
    b.rides("shift pedal", Mesh::sweep(&path(&[at(0.835, 0.108, 0.372), at(0.79, 0.135, 0.380), at(0.725, 0.142, 0.395), at(0.690, 0.142, 0.402)], 0.006), &ellipse(0.0050, 0.0085, 14), true, false, |_| Vec3::Y, |_| 1.0).with(&peg(at(0.688, 0.140, 0.402), 0.030, 0.0065)), Finish::Silver, 0.2, "engine crankcase");
    // fuel, water, bodywork and seat
    let tank = pod(&[[0.415, 0.0, 0.905, 0.020, 0.030, 0.030, 2.2], [0.445, 0.0, 0.915, 0.075, 0.068, 0.070, 2.4], [0.53, 0.0, 0.915, 0.112, 0.078, 0.110, 2.6], [0.62, 0.0, 0.895, 0.108, 0.070, 0.115, 2.6], [0.72, 0.0, 0.870, 0.080, 0.045, 0.085, 2.4], [0.79, 0.0, 0.850, 0.045, 0.028, 0.045, 2.2], [0.815, 0.0, 0.845, 0.012, 0.010, 0.012, 2.0]], 60, 64);
    b.sheet("tank", tank, Finish::Black, 3.0, 7.4, &plastic());
    b.rides("tank cap", turned(at(0.495, 0.0, 0.985), at(-0.06, 0.0, 1.0), &[[0.0, 0.0], [0.0, 0.033], [0.018, 0.031], [0.021, 0.024], [0.021, 0.0]], 12), Finish::Black, 0.12, "tank");
    b.bolt_once("tank", "seat frame left", at(0.79, 0.06, 0.80), 4.0);
    b.bolt("tank", "frame beam ~", at(0.50, 0.085, 0.845), 4.0);
    // a radiator on each side, with its louvres
    let core = boxed(at(0.462, 0.142, 0.745), [0.050, 0.110, 0.015], 0.004);
    b.lump("radiator ~", core, Finish::Black, 1.1, "radiator ~");
    let mut slats = Mesh::default();
    for i in 0..8 {
        slats.add(&boxed(at(0.432, 0.142, 0.650 + 0.027 * i as f32), [0.054, 0.0018, 0.011], 0.0015).turned(bevy_math::Quat::IDENTITY));
    }
    b.inner("radiator louvres ~", slats.with(&boxed(at(0.432, 0.196, 0.745), [0.003, 0.112, 0.012], 0.002)).with(&boxed(at(0.432, 0.088, 0.745), [0.003, 0.112, 0.012], 0.002)), Finish::Black, 0.12, "radiator ~");
    b.bolt("frame beam ~", "radiator ~", at(0.50, 0.104, 0.770), 5.0);
    b.rides("radiator hose ~", cable(&[at(0.478, 0.125, 0.640), at(0.51, 0.110, 0.585), at(0.585, 0.055, 0.515)], 0.0105), Finish::Rubber, 0.12, "frame down tube");
    let red = plastic();
    b.sheet("shroud ~", panel(&[[0.372, 0.835], [0.400, 0.955], [0.470, 0.985], [0.66, 0.925], [0.845, 0.845], [0.82, 0.800], [0.62, 0.775], [0.525, 0.660], [0.455, 0.620], [0.410, 0.690]], |u, h| 0.105 + 0.108 * ease(0.70, 0.43, u) - 0.35 * (h - 0.80).powi(2) - 0.030 * ease(0.90, 0.99, h) - 0.028 * ease(0.70, 0.85, u), 0.0025), Finish::Paint, 2.5, 0.55, &red);
    b.bolt("shroud ~", "radiator ~", at(0.445, 0.195, 0.72), 1.2);
    b.bolt("shroud ~", "tank", at(0.64, 0.105, 0.88), 1.2);
    b.rides("shroud stripe ~", panel(&[[0.435, 0.915], [0.62, 0.905], [0.795, 0.838], [0.62, 0.852], [0.450, 0.872]], |u, h| 0.1078 + 0.108 * ease(0.70, 0.43, u) - 0.35 * (h - 0.80).powi(2) - 0.030 * ease(0.90, 0.99, h) - 0.028 * ease(0.70, 0.85, u), 0.0012), Finish::Second, 0.02, "shroud ~");
    b.sheet("side plate ~", panel(&[[0.900, 0.800], [1.12, 0.876], [1.335, 0.905], [1.385, 0.870], [1.33, 0.745], [1.22, 0.655], [1.10, 0.665], [0.97, 0.700]], |u, h| 0.094 + 0.040 * ease(0.90, 1.12, u) - 0.050 * ease(1.18, 1.42, u) - 0.018 * ease(0.82, 0.92, h), 0.0025), Finish::Second, 2.5, 0.45, &red);
    b.bolt("side plate ~", "seat frame ~", at(1.18, 0.10, 0.850), 1.2);
    b.bolt("side plate ~", "seat stay ~", at(0.99, 0.095, 0.72), 1.2);
    let seat = pod(&[[0.560, 0.0, 0.955, 0.014, 0.010, 0.015, 2.2], [0.585, 0.0, 0.948, 0.050, 0.030, 0.035, 2.6], [0.70, 0.0, 0.925, 0.076, 0.026, 0.052, 3.0], [0.86, 0.0, 0.905, 0.096, 0.035, 0.066, 3.2], [1.02, 0.0, 0.912, 0.106, 0.033, 0.054, 3.4], [1.20, 0.0, 0.925, 0.106, 0.026, 0.034, 3.4], [1.315, 0.0, 0.932, 0.092, 0.020, 0.020, 3.0], [1.345, 0.0, 0.930, 0.040, 0.008, 0.010, 2.4]], 90, 72);
    b.sheet("seat", seat, Finish::Black, 4.0, 2.2, &plastic());
    b.bolt("seat", "seat frame ~", at(1.10, 0.075, 0.875), 3.0);
    b.bolt_once("seat", "tank", at(0.68, 0.0, 0.92), 3.0);
    // mudguards: a channel over the rear wheel, a beak over the front one
    let channel = |rows: &'static [[f32; 5]], n: usize| {
        let c = crate::shape::Curve::new(rows);
        Mesh::grid(n, 40, move |a, v| {
            let [u, h, w, side, crown] = c.at(c.len() * a);
            let s = v * 2.0 - 1.0;
            // flat over the top, then turned down at both edges
            let k = s.abs();
            let y = w * (k / 0.78).min(1.0) + 0.006 * ease(0.78, 1.0, k);
            let drop = crown * (k / 0.78).min(1.0).powi(2) + side * ((k - 0.78) / 0.22).max(0.0) - 0.007 * (1.0 - ((k - 0.42) / 0.09).abs()).max(0.0);
            at(u, y * s.signum(), h - drop)
        }).thick(0.0025)
    };
    b.sheet("rear mudguard", channel(&[[1.150, 0.860, 0.085, 0.030, 0.004], [1.30, 0.905, 0.092, 0.036, 0.008], [1.45, 0.955, 0.090, 0.032, 0.012], [1.60, 0.995, 0.078, 0.024, 0.016], [1.72, 1.012, 0.055, 0.012, 0.014], [1.765, 1.012, 0.020, 0.004, 0.006]], 80), Finish::Paint, 2.5, 0.8, &red);
    b.bolt("rear mudguard", "seat frame ~", at(1.25, 0.062, 0.885), 2.0);
    b.sheet("front mudguard", channel(&[[0.410, 0.735, 0.030, 0.014, 0.004], [0.350, 0.768, 0.056, 0.022, 0.006], [0.250, 0.800, 0.074, 0.030, 0.012], [0.10, 0.820, 0.076, 0.030, 0.018], [-0.05, 0.808, 0.070, 0.026, 0.020], [-0.19, 0.765, 0.052, 0.016, 0.016], [-0.265, 0.728, 0.020, 0.005, 0.006]], 80), Finish::Paint, 2.5, 0.7, &red);
    b.bolt_once("front mudguard", "stem", at(0.262, 0.0, 0.792), 2.5);
    let board = panel(&[[-0.105, -0.105], [-0.118, 0.030], [-0.088, 0.120], [0.0, 0.132], [0.088, 0.120], [0.118, 0.030], [0.105, -0.105], [0.045, -0.150], [-0.045, -0.150]], |u, _| 0.030 * (1.0 - (u / 0.118).powi(2)), 0.0025).map(|p| HEAD.axis(1.030) + HEAD.ahead() * (0.122 + p.x) + up * p.y + x * p.z);
    b.rides("front number plate", board, Finish::Second, 0.25, "handlebar middle");
    exhaust(&mut b);
    b.done()
}

/// A water-cooled two-stroke single, its barrel leaning a little ahead.
fn engine(b: &mut Bench) {
    let x = Vec3::X;
    let g = "engine";
    let case = [[0.560, 0.360], [0.545, 0.440], [0.575, 0.515], [0.690, 0.530], [0.800, 0.515], [0.880, 0.470], [0.885, 0.400], [0.850, 0.350], [0.700, 0.332], [0.600, 0.335]];
    b.lump("engine crankcase", casting(&case, -0.070, 0.070, 0.012, 0.0), Finish::Alloy, 18.0, g);
    let (crank, clutch) = (at(0.650, 0.0, 0.432), at(0.772, 0.0, 0.440));
    let cover = |c: Vec3, s: f32, r: f32, from: f32, deep: f32| turned(c + x * (s * from), x * s, &[[0.0, 0.0], [0.0, r], [deep * 0.6, r], [deep * 0.85, r * 0.96], [deep, r * 0.86], [deep + 0.002, r * 0.4], [deep + 0.002, 0.0]], 64);
    b.lump("engine ignition cover", cover(crank, 1.0, 0.066, 0.066, 0.034), Finish::Black, 0.9, g);
    b.lump("engine clutch cover", cover(clutch, -1.0, 0.078, 0.066, 0.046).with(&casting(&[[0.585, 0.385], [0.590, 0.470], [0.66, 0.498], [0.80, 0.535], [0.865, 0.470], [0.855, 0.380], [0.76, 0.345], [0.63, 0.350]], -0.066, -0.092, 0.008, 0.003)), Finish::Black, 1.6, g);
    let ring = |c: Vec3, s: f32, r: f32, y: f32, n: usize| -> Vec<Vec3> { (0..n).map(|i| { let (q, p) = (i as f32 / n as f32 * std::f32::consts::TAU).sin_cos(); c + x * (s * y) + Vec3::new(0.0, r * p, r * q) }).collect() };
    b.inner("engine cover bolts", hexes(&ring(crank, 1.0, 0.060, 0.096, 5), x, 0.0042).with(&hexes(&ring(clutch, -1.0, 0.071, 0.108, 7), -x, 0.0042)), Finish::Steel, 0.1, g);
    // barrel and head
    let (foot, lean) = (at(0.660, 0.0, 0.505), at(-0.27, 0.0, 1.0).normalize());
    b.lump("engine cylinder", column(foot, lean, x, &[[0.0, 1.0], [0.012, 1.0], [0.014, 0.3], [0.030, 0.0], [0.105, 0.0], [0.112, 0.6], [0.118, 0.6]], [0.054, 0.056, 3.2], [0.066, 0.068, 3.6]), Finish::Alloy, 3.4, g);
    b.lump("engine head", column(foot + lean * 0.118, lean, x, &[[0.0, 1.0], [0.020, 1.0], [0.030, 0.8], [0.040, 0.3], [0.046, 0.0]], [0.030, 0.030, 2.4], [0.063, 0.064, 3.2]), Finish::Alloy, 1.5, g);
    let top = foot + lean * 0.160;
    b.inner("engine spark plug", rod(top - lean * 0.01, top + lean * 0.018, 0.010).with(&rod(top + lean * 0.018, top + lean * 0.046, 0.0085)).with(&cable(&[top + lean * 0.044, top + lean * 0.075 + at(0.02, 0.0, 0.0), at(0.68, 0.03, 0.735), at(0.72, 0.045, 0.72)], 0.0035)), Finish::Black, 0.15, g);
    b.inner("engine head nuts", hexes(&ring(Vec3::ZERO, 0.0, 0.052, 0.0, 6).iter().map(|p| { let q = lean.cross(x); foot + lean * 0.136 + x * p.y + q * p.z }).collect::<Vec<_>>(), lean, 0.0050), Finish::Steel, 0.1, g);
    // carburettor, reeds and the boot to the filter
    let c = at(0.775, 0.0, 0.600);
    b.lump("engine reed block", casting(&[[0.690, 0.545], [0.690, 0.605], [0.735, 0.630], [0.745, 0.570]], -0.038, 0.038, 0.006, 0.0), Finish::Alloy, 0.5, g);
    b.inner("engine carburettor", rod(c - at(0.050, 0.0, -0.004), c + at(0.045, 0.0, 0.014), 0.025).with(&turned(c + at(-0.002, 0.0, -0.060), at(-0.1, 0.0, 1.0), &[[0.0, 0.0], [0.0, 0.020], [0.006, 0.026], [0.034, 0.028], [0.040, 0.021], [0.110, 0.021], [0.112, 0.024], [0.130, 0.024], [0.134, 0.010], [0.134, 0.0]], 28)), Finish::Alloy, 1.0, g);
    b.inner("engine filter boot", Mesh::sweep(&path(&[at(0.815, 0.0, 0.612), at(0.88, 0.0, 0.640), at(0.955, 0.0, 0.690)], 0.008), &ellipse(0.030, 0.030, 24), true, false, |_| Vec3::X, |t| 1.0 + 0.9 * t), Finish::Rubber, 0.3, g);
    // kick starter folded against the case
    let k = at(0.845, -0.105, 0.455);
    b.inner("engine kick starter", rod(k + x * 0.03, k - x * 0.018, 0.013).with(&Mesh::sweep(&path(&[k - x * 0.010, at(0.875, -0.125, 0.54), at(0.905, -0.130, 0.632)], 0.006), &ellipse(0.007, 0.0115, 14), true, false, |_| Vec3::X, |t| 1.1 - 0.25 * t)).with(&rod(at(0.905, -0.122, 0.632), at(0.890, -0.190, 0.630), 0.0085)), Finish::Silver, 0.6, g);
    b.lump("engine skid plate", panel(&[[0.500, 0.415], [0.515, 0.360], [0.560, 0.326], [0.76, 0.314], [0.760, 0.332], [0.575, 0.345], [0.530, 0.390]], |_, _| 0.072, 0.003).both().with(&boxed(at(0.665, 0.0, 0.319), [0.070, 0.0025, 0.095], 0.002)), Finish::Black, 0.5, g);
    b.bolt("frame cradle ~", "engine crankcase", at(0.60, 0.062, 0.352), 22.0);
    b.bolt("frame beam ~", "engine crankcase", at(0.880, 0.085, 0.44), 30.0);
    b.bolt("frame beam ~", "engine head", at(0.600, 0.060, 0.690), 14.0);
    b.bolt_once("engine crankcase", "swing arm axle", at(0.885, 0.0, 0.415), 30.0);
}

/// Out of the front of the barrel, swelling into the belly, round the right side and back into the
/// silencer.
fn exhaust(b: &mut Bench) {
    let line = path(&[at(0.560, 0.0, 0.590), at(0.515, -0.022, 0.560), at(0.462, -0.070, 0.500), at(0.458, -0.118, 0.420), at(0.520, -0.145, 0.375), at(0.610, -0.158, 0.440), at(0.670, -0.158, 0.565), at(0.755, -0.146, 0.685), at(0.875, -0.128, 0.752), at(0.990, -0.118, 0.790)], 0.007);
    let size = crate::shape::Curve::new(&[[0.0, 0.021], [0.08, 0.023], [0.22, 0.036], [0.36, 0.054], [0.48, 0.060], [0.60, 0.056], [0.72, 0.036], [0.82, 0.018], [1.0, 0.0145]]);
    let r = |t: f32| {
        let (mut a, mut c) = (0.0, size.len());
        for _ in 0..24 {
            let m = 0.5 * (a + c);
            if size.at(m)[0] < t { a = m } else { c = m }
        }
        size.at(a)[1]
    };
    // rolled from cones welded end to end
    let pipe = Mesh::sweep(&line, &ellipse(1.0, 1.0, 40), true, false, |_| Vec3::X * 0.3 + Vec3::Y, |t| r(t) + 0.0011 * (1.0 - ease(0.02, 0.07, ((t * 17.0).fract() - 0.5).abs() * 0.4)));
    b.sheet("exhaust pipe", pipe, Finish::Steel, 1.2, 2.6, &tube_steel());
    let (a, c) = (at(0.975, -0.120, 0.785), at(1.365, -0.128, 0.868));
    let d = (c - a).normalize();
    let l = a.distance(c);
    b.lump("silencer", column(a, d, Vec3::X, &[[0.0, 0.0], [0.004, 0.55], [0.040, 0.96], [0.046, 1.0], [l - 0.036, 1.0], [l - 0.030, 0.95], [l - 0.006, 0.60], [l, 0.5]], [0.012, 0.012, 2.0], [0.036, 0.043, 2.3]), Finish::Alloy, 1.6, "silencer");
    b.inner("silencer tip", hollow(&[c - d * 0.010, c + d * 0.022, c + d * 0.050 + at(0.0, -0.004, -0.008)], 0.0165), Finish::Steel, 0.1, "silencer");
    b.bolt_once("exhaust pipe", "engine cylinder", at(0.575, -0.005, 0.590), 8.0);
    b.bolt_once("exhaust pipe", "silencer", at(0.985, -0.119, 0.790), 4.0);
    b.bolt_once("exhaust pipe", "frame beam right", at(0.735, -0.13, 0.675), 5.0);
    b.bolt_once("seat frame right", "silencer", at(1.16, -0.095, 0.845), 6.0);
}
