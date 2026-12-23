// SPDX-License-Identifier: MPL-2.0
//! Burlap: a four-stroke motocross racer of 2026. A single of 450 cc between two alloy spars, long
//! upside-down forks with bronze tubes, knobbly tyres on black rims, and red plastic in layers that
//! bends before it breaks.

use super::kit::{Fit, Head, Laced, Tread, Tubes, Tyre, cable, casting, chain, column, disc, hexes, hollow, laced, lace, light_alloy, plastic, pod, shock, spider, sprocket, pitch_r, tube_steel};
use super::moto::{Fork, Hands, bars, calliper, panel, peg};
use super::{Cycle, Stand, Ways};
use crate::kit::{Bench, Car, Drives, Finish, Piece, Trim, at, boxed, ellipse, rod, turned};
use crate::rig::Fix;
use crate::shape::{Mesh, ease, path};
use bevy_math::Vec3;

const HEAD: Head = Head::new(27.3, 0.114, 0.022);
const BASE: f32 = 1.481;
const FRONT: Tyre = Tyre { r: 0.340, wide: 0.076, bead: 0.268, sag: -0.008, tread: Tread::Knobs };
const REAR: Tyre = Tyre { r: 0.334, wide: 0.106, bead: 0.244, sag: -0.008, tread: Tread::Knobs };
const PITCH: f32 = 0.0127 * 1.25;
const PIVOT: [f32; 2] = [0.900, 0.408];

pub const CYCLE: Cycle = Cycle {
    car: Car {
        name: "burlap",
        trim: Trim { paint: [0.62, 0.012, 0.010], second: [0.82, 0.82, 0.80], metal: 0.0, seats: [0.40, 0.010, 0.009], carpet: [0.02; 3] },
        weighs: 113.0,
        drives: Drives { low: false, top_speed: 38.0, to_sixty: 3.4, grip: 0.95, front_drive: 0.0, redline_rpm: 11_200.0, drag_area: 0.50, spring: 9_000.0 },
        make,
    },
    fit: Fit {
        seat: Vec3::new(0.0, 0.958, -0.880),
        grip: Vec3::new(0.343, 1.203, -0.452),
        peg: Vec3::new(0.205, 0.415, -0.905),
        head: Vec3::new(0.0, 0.90, -0.3505),
        up: Vec3::new(0.0, 0.888_617, -0.458_650),
        cranks: None,
        springs: [0.310, 0.310],
    },
    ways: Ways { stand: Stand::Side, dirt: true, turns: None, fixed: false },
};

fn wheel(tyre: Tyre, rim: [f32; 2], out: [f32; 2], flange: f32, kg: [f32; 3]) -> Laced {
    Laced { tyre, rim, spokes: 36, wire: 0.0019, flange, out, cross: 0.45, rim_in: Finish::Black, wire_in: Finish::Silver, kg, strong: 5.0e8 }
}

fn make() -> (Vec<Piece>, Vec<Fix>) {
    let mut b = Bench::default();
    let x = Vec3::X;
    let (front, rear) = (at(0.0, 0.0, FRONT.hub()), at(BASE, 0.0, REAR.hub()));
    let pivot = at(PIVOT[0], 0.0, PIVOT[1]);
    // two alloy beams, a cradle under the engine, and a light frame for the seat
    let mut t = Tubes::new(Finish::Silver, light_alloy());
    t.put(&mut b, "head tube", &[HEAD.axis(0.825), HEAD.axis(0.955)], 0.0310, 5.0);
    let beam = [at(0.345, 0.026, 0.880), at(0.42, 0.060, 0.852), at(0.56, 0.104, 0.795), at(0.72, 0.114, 0.712), at(0.835, 0.112, 0.605), at(0.880, 0.108, 0.490), at(0.880, 0.104, 0.385)];
    t.shaped(&mut b, "frame beam ~", &beam, [0.0105, 0.036], 3.0);
    t.shaped(&mut b, "frame down tube", &[at(0.352, 0.0, 0.830), at(0.420, 0.0, 0.650), at(0.492, 0.0, 0.440)], [0.020, 0.024], 3.0);
    t.put(&mut b, "frame cradle ~", &[at(0.486, 0.014, 0.460), at(0.512, 0.050, 0.385), at(0.565, 0.070, 0.345), at(0.76, 0.080, 0.335), at(0.875, 0.098, 0.375)], 0.0140, 2.4);
    t.braze(&mut b, 26.0);
    let mut s = Tubes::new(Finish::Silver, light_alloy());
    s.put(&mut b, "seat frame ~", &[at(0.775, 0.090, 0.730), at(0.92, 0.075, 0.815), at(1.10, 0.068, 0.872), at(1.300, 0.056, 0.905)], 0.0100, 2.0);
    s.put(&mut b, "seat stay ~", &[at(0.870, 0.098, 0.590), at(1.02, 0.082, 0.725), at(1.190, 0.064, 0.882)], 0.0090, 2.0);
    s.braze(&mut b, 9.0);
    b.weld("seat frame ~", "frame beam ~", 0.055, 0.02, 9.0);
    b.weld("seat stay ~", "frame beam ~", 0.055, 0.02, 9.0);
    // the spar's drawn face: a hollow down its middle, the forged knuckle behind the engine
    let face = |out: f32| Mesh::sweep(&path(&beam.map(|p| p + x * out), 0.008), &ellipse(0.0150, 0.0030, 20), true, false, |_| Vec3::X, |t| 1.0 - 0.45 * ease(0.75, 1.0, t) - 0.45 * ease(0.18, 0.0, t));
    b.rides("frame beam groove ~", face(0.0098), Finish::Alloy, 0.15, "frame beam ~");
    let knuckle = casting(&[[0.838, 0.350], [0.832, 0.430], [0.846, 0.520], [0.872, 0.560], [0.905, 0.535], [0.926, 0.440], [0.930, 0.385], [0.905, 0.345]], 0.108, 0.122, 0.008, 0.004);
    b.rides("frame knuckle ~", knuckle.with(&hexes(&[at(0.856, 0.123, 0.372), at(0.862, 0.123, 0.515)], x, 0.0062)), Finish::Silver, 0.5, "frame beam ~");
    b.rides("frame gussets", panel(&[[0.330, 0.915], [0.350, 0.815], [0.44, 0.790], [0.50, 0.835], [0.42, 0.885]], |u, _| 0.031 + 0.40 * (u - 0.33), 0.004).both(), Finish::Silver, 0.4, "head tube");
    let hanger = panel(&[[0.560, 0.760], [0.640, 0.735], [0.625, 0.690], [0.600, 0.678], [0.575, 0.700]], |_, h| 0.070 + 0.35 * (h - 0.690).max(0.0), 0.006);
    b.rides("frame head hanger ~", hanger.with(&hexes(&[at(0.602, 0.075, 0.694)], x, 0.0062)), Finish::Silver, 0.12, "frame beam ~");
    // engine
    b.stage = 1;
    engine(&mut b);
    // swinging arm, shock and its link
    b.stage = 2;
    let mut a = Tubes::new(Finish::Silver, light_alloy());
    a.shaped(&mut b, "swing arm ~", &[pivot + x * 0.080, at(1.03, 0.092, 0.402), at(1.25, 0.098, 0.366), rear + x * 0.098 + at(0.030, 0.0, 0.0)], [0.0145, 0.033], 3.0);
    a.put(&mut b, "swing arm bridge", &[at(1.045, -0.092, 0.402), at(1.045, 0.092, 0.402)], 0.026, 3.0);
    a.braze(&mut b, 30.0);
    b.lump("swing arm axle", rod(pivot - x * 0.125, pivot + x * 0.125, 0.0085).with(&hexes(&[pivot + x * 0.125], x, 0.012)).with(&hexes(&[pivot - x * 0.125], -x, 0.012)), Finish::Steel, 0.6, "swing arm axle");
    b.bolt("swing arm ~", "swing arm axle", pivot + x * 0.080, 45.0);
    b.bolt("frame beam ~", "swing arm axle", pivot + x * 0.106, 45.0);
    let sculpt = Mesh::sweep(&path(&[at(0.965, 0.1000, 0.405), at(1.03, 0.1062, 0.402), at(1.25, 0.1122, 0.366), at(1.40, 0.1122, 0.340)], 0.008), &ellipse(0.0165, 0.0028, 20), true, false, |_| Vec3::X, |t| (1.0 - 0.45 * t) * ease(0.0, 0.05, t).max(0.2));
    b.rides("swing arm hollow ~", sculpt, Finish::Alloy, 0.12, "swing arm ~");
    let foot = at(1.000, 0.0, 0.345);
    shock(&mut b, "shock", foot, at(0.845, 0.0, 0.725), 0.041, 0.0066, 7.5, Finish::Red, 4.4);
    b.lump("shock reservoir", turned(at(0.80, -0.045, 0.700), at(0.35, -0.2, 0.9), &[[0.0, 0.0], [0.0, 0.024], [0.004, 0.026], [0.110, 0.026], [0.116, 0.022], [0.116, 0.0]], 36), Finish::Silver, 0.5, "shock");
    b.lump("shock link", casting(&[[0.965, 0.372], [1.035, 0.352], [1.055, 0.3185], [1.020, 0.306], [0.955, 0.325]], -0.026, 0.026, 0.004, 0.0).with(&rod(at(0.975, 0.034, 0.330), at(0.840, 0.034, 0.348), 0.0075)).with(&rod(at(0.975, -0.034, 0.330), at(0.840, -0.034, 0.348), 0.0075)), Finish::Silver, 1.0, "shock");
    b.bolt("frame beam ~", "shock damper", at(0.845, 0.075, 0.655), 18.0);
    b.bolt_once("swing arm bridge", "shock damper", foot + at(0.02, 0.0, 0.03), 24.0);
    // fork and bars
    b.stage = 3;
    let up = HEAD.up();
    let fork = Fork { head: HEAD, y: 0.106, upper: [0.590, 1.004, 0.0285], lower: [0.372, 0.720, 0.0245], mm: [2.6, 2.4], finish: [Finish::Gold, Finish::Steel], yokes: [0.802, 0.976], thick: [0.042, 0.032], yoke: Finish::Silver, neck: [0.835, 0.946] };
    fork.build(&mut b, &light_alloy(), &tube_steel());
    let hub = FRONT.hub();
    let lug = casting(&[[-0.024, hub - 0.030], [-0.030, hub + 0.018], [0.006, hub + 0.072], [0.024, hub + 0.120], [0.078, hub + 0.108], [0.056, hub + 0.020], [0.028, hub - 0.026]], 0.078, 0.128, 0.010, 0.0);
    b.rides("fork lug ~", lug.with(&hexes(&[at(-0.016, 0.129, hub - 0.018), at(0.020, 0.129, hub - 0.022)], x, 0.0052)), Finish::Black, 0.65, "fork slider ~");
    b.rides("fork top cap ~", turned(HEAD.leg(1.004, 0.106), up, &[[-0.004, 0.0], [-0.004, 0.0265], [0.004, 0.0265], [0.008, 0.021], [0.010, 0.012], [0.017, 0.011], [0.019, 0.006], [0.019, 0.0]], 36).with(&hexes(&[HEAD.leg(1.004, 0.106) + up * 0.018], up, 0.0060)), Finish::Red, 0.12, "fork tube ~");
    b.rides("fork wiper ~", turned(HEAD.leg(0.588, 0.106), -up, &[[-0.012, 0.0290], [-0.012, 0.0318], [0.008, 0.0318], [0.014, 0.0285], [0.016, 0.0250]], 40), Finish::Black, 0.08, "fork tube ~");
    let mid = |h: f32| HEAD.leg(h, 0.0).z * -1.0;
    let side = |h: f32, w: f32| [mid(h) + w, h];
    b.rides("fork guard ~", panel(&[side(0.335, -0.066), side(0.420, -0.052), side(0.500, -0.038), side(0.655, -0.034), side(0.682, -0.010), side(0.682, 0.016), side(0.655, 0.036), side(0.500, 0.038), side(0.400, 0.036), side(0.330, 0.0)], |u, h| 0.142 - 10.0 * (u - mid(h)).powi(2) + 0.004 * ease(0.010, 0.0, (u - mid(h)).abs()), 0.0028), Finish::Paint, 0.10, "fork slider ~");
    let clamp = HEAD.axis(1.010) + HEAD.ahead() * 0.018 + up * 0.012;
    b.lump("stem bar clamps", boxed(clamp - up * 0.020, [0.016, 0.026, 0.020], 0.006).moved(x * 0.052).with(&boxed(clamp - up * 0.020, [0.016, 0.026, 0.020], 0.006).moved(x * -0.052)), Finish::Silver, 0.4, "stem");
    let g = |y: f32, h: f32, back: f32| at(-clamp.z + back, y, clamp.y + h);
    bars(&mut b, &[g(0.075, 0.0, 0.0), g(0.105, 0.012, 0.002), g(0.190, 0.120, 0.028), g(0.225, 0.150, 0.040), g(0.300, 0.160, 0.062), g(0.402, 0.170, 0.096)], 0.0130, 2.4, Finish::Black, &tube_steel(), "stem");
    let pad = casting(&[[-0.020, -0.026], [-0.026, 0.004], [-0.014, 0.022], [0.014, 0.022], [0.026, 0.004], [0.020, -0.026]], -0.100, 0.100, 0.012, 0.004);
    b.rides("bar pad", pad.moved(g(0.0, 0.026, 0.004)), Finish::Red, 0.12, "handlebar middle");
    let hands = Hands { inner: g(0.283, 0.158, 0.056), outer: g(0.405, 0.170, 0.097), ahead: at(-0.93, 0.0, -0.28).normalize(), r: 0.0160, long: 0.125, finish: Finish::Black, fluid: [true, true], switches: false };
    hands.build(&mut b, "handlebar ~");
    b.rides("bar throttle", turned(g(-0.283, 0.158, 0.056), x, &[[0.0, 0.0], [0.0, 0.024], [0.032, 0.026], [0.036, 0.020], [0.036, 0.0]], 24), Finish::Black, 0.10, "handlebar right");
    b.rides("bar cables", cable(&[g(-0.250, 0.150, 0.030), g(-0.170, 0.110, -0.050), g(-0.07, 0.03, -0.075), at(0.40, -0.05, 0.93), at(0.53, -0.03, 0.80)], 0.0030).with(&cable(&[g(-0.250, 0.142, 0.036), g(-0.165, 0.100, -0.046), g(-0.06, 0.02, -0.070), at(0.41, -0.042, 0.94), at(0.54, -0.024, 0.81)], 0.0030)).with(&cable(&[g(0.235, 0.160, 0.010), g(0.160, 0.110, -0.060), g(0.07, 0.02, -0.080), at(0.40, 0.055, 0.91), at(0.56, 0.085, 0.70), at(0.70, 0.098, 0.500)], 0.0034)), Finish::Black, 0.12, "handlebar middle");
    // wheels
    b.stage = 4;
    let (wf, wr) = (wheel(FRONT, [0.0205, 0.020], [0.026, 0.028], 0.036, [4.0, 1.9, 0.75]), wheel(REAR, [0.0270, 0.021], [0.030, 0.028], 0.044, [5.6, 2.3, 0.95]));
    for (end, c, w, half, r, kg) in [("front", front, &wf, 0.062, 0.021, 1.2), ("rear", rear, &wr, 0.076, 0.026, 2.0)] {
        laced(&mut b, end, c, w);
        super::pedal::hub(&mut b, end, c, w.flange, w.out, half, r, Finish::Silver, kg);
        lace(&mut b, end, c, w, 9.0);
    }
    b.inner("front wheel disc", disc(0.130, 0.105, 0.003, true).with(&spider(0.034, 0.108, 0.003, 6, 0.007)).moved(front + x * 0.056), Finish::Steel, 0.9, "front wheel hub");
    b.inner("rear wheel disc", disc(0.120, 0.094, 0.004, true).with(&spider(0.040, 0.097, 0.004, 6, 0.007)).moved(rear - x * 0.062), Finish::Steel, 0.9, "rear wheel hub");
    let shell = turned(front + x * 0.066, x, &[[0.0, 0.132], [0.008, 0.136], [0.014, 0.126], [0.016, 0.092], [0.013, 0.088], [0.011, 0.124], [0.004, 0.131], [0.0, 0.132]], 96);
    b.rides("fork disc cover", shell.with(&(0..3).fold(Mesh::default(), |m, i| { let (s, c) = (i as f32 * 2.094 + 0.7).sin_cos(); m.with(&rod(front + Vec3::new(0.078, 0.094 * c, 0.094 * s), front + Vec3::new(0.078, 0.026 * c, 0.026 * s), 0.0045)) })), Finish::Black, 0.15, "fork slider left");
    let line = 0.066;
    b.inner("rear sprocket", sprocket(49, PITCH, 0.072, 0.006, 6).with(&spider(0.044, 0.090, 0.006, 6, 0.009)).moved(rear + x * line), Finish::Silver, 0.5, "rear wheel hub");
    calliper(&mut b, "front brake", front + x * 0.056 + at(0.098, 0.0, 0.052), at(0.098, 0.0, 0.052), 0.038, 2, Finish::Silver, "fork slider left");
    calliper(&mut b, "rear brake", rear - x * 0.062 + at(-0.110, 0.0, 0.024), at(-0.110, 0.0, 0.024), 0.030, 1, Finish::Silver, "swing arm right");
    b.rides("front brake hose", cable(&[front + at(0.13, 0.075, 0.09), at(0.17, 0.135, 0.52), at(0.20, 0.135, 0.68), at(0.235, 0.05, 0.86), at(0.27, -0.12, 1.02), g(-0.215, 0.155, -0.010)], 0.0035), Finish::Black, 0.12, "fork slider left");
    let gear = at(0.832, line, 0.420);
    b.inner("engine sprocket", sprocket(13, PITCH, 0.0, 0.006, 0).moved(gear), Finish::Steel, 0.2, "engine");
    b.inner("chain", chain(&[[BASE, REAR.hub(), pitch_r(49, PITCH)], [-gear.z, gear.y, pitch_r(13, PITCH)]], line, PITCH, 0.0064), Finish::Steel, 1.5, "rear wheel hub");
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
    // fuel in titanium with its black cap, hidden by the plastic but for the top
    let tank = pod(&[[0.425, 0.0, 0.920, 0.020, 0.030, 0.030, 2.2], [0.445, 0.0, 0.925, 0.070, 0.056, 0.070, 2.6], [0.53, 0.0, 0.925, 0.098, 0.058, 0.100, 2.8], [0.62, 0.0, 0.915, 0.096, 0.050, 0.110, 2.8], [0.72, 0.0, 0.890, 0.078, 0.040, 0.080, 2.4], [0.79, 0.0, 0.868, 0.045, 0.026, 0.045, 2.2], [0.815, 0.0, 0.862, 0.012, 0.010, 0.012, 2.0]], 60, 64);
    b.sheet("tank", tank, Finish::Titanium, 2.0, 6.2, &light_alloy());
    let cap = turned(at(0.490, 0.0, 0.982), at(-0.05, 0.0, 1.0), &[[-0.006, 0.0], [-0.006, 0.040], [0.0, 0.042], [0.004, 0.034], [0.020, 0.032], [0.023, 0.025], [0.021, 0.0]], 12);
    b.rides("tank cap", cap.with(&cable(&[at(0.490, 0.0, 1.000), at(0.470, 0.0, 1.030), at(0.420, 0.010, 1.040), at(0.372, 0.014, 1.020)], 0.0040)), Finish::Black, 0.12, "tank");
    b.bolt_once("tank", "seat frame left", at(0.79, 0.06, 0.815), 4.0);
    b.bolt("tank", "frame beam ~", at(0.50, 0.080, 0.860), 4.0);
    // a radiator on each side, its fins, louvres and hoses
    let core = boxed(at(0.462, 0.142, 0.755), [0.050, 0.115, 0.014], 0.004);
    b.lump("radiator ~", core.with(&boxed(at(0.462, 0.142, 0.876), [0.046, 0.010, 0.016], 0.006)).with(&boxed(at(0.462, 0.142, 0.634), [0.046, 0.010, 0.016], 0.006)), Finish::Alloy, 1.1, "radiator ~");
    let fin = (0..34).fold(Mesh::default(), |m, i| m.with(&boxed(at(0.4475, 0.142, 0.650 + 0.0064 * i as f32), [0.046, 0.0007, 0.0012], 0.0004)));
    b.inner("radiator fins ~", fin, Finish::Black, 0.05, "radiator ~");
    let mut slats = Mesh::default();
    for i in 0..9 {
        slats.add(&boxed(Vec3::ZERO, [0.054, 0.0016, 0.013], 0.0012).turned(bevy_math::Quat::from_rotation_x(0.55)).moved(at(0.430, 0.142, 0.648 + 0.027 * i as f32)));
    }
    b.inner("radiator louvres ~", slats.with(&boxed(at(0.430, 0.196, 0.755), [0.003, 0.120, 0.013], 0.002)).with(&boxed(at(0.430, 0.088, 0.755), [0.003, 0.120, 0.013], 0.002)), Finish::Black, 0.12, "radiator ~");
    b.bolt("frame beam ~", "radiator ~", at(0.50, 0.104, 0.790), 5.0);
    b.rides("radiator hose ~", cable(&[at(0.478, 0.125, 0.630), at(0.500, 0.106, 0.585), at(0.565, 0.070, 0.500)], 0.0110).with(&turned(at(0.4805, 0.123, 0.622), at(0.3, -0.25, -0.6), &[[0.0, 0.0112], [0.0, 0.0126], [0.010, 0.0126], [0.010, 0.0112]], 28)), Finish::Rubber, 0.12, "frame down tube");
    // plastic in layers: a shroud with slots through it, and a wing standing off it
    let red = plastic();
    let out = |u: f32, h: f32| 0.106 + 0.112 * ease(0.76, 0.42, u) - 0.55 * (h - 0.80).powi(2) - 0.036 * ease(0.90, 1.00, h) - 0.016 * ease(0.74, 0.90, u) + 0.010 * ease(0.012, -0.012, h - (0.905 - 0.16 * (u - 0.40)));
    let shroud = [[0.424, 0.640], [0.388, 0.800], [0.392, 0.905], [0.446, 0.984], [0.560, 0.996], [0.720, 0.962], [0.905, 0.900], [0.862, 0.868], [0.740, 0.832], [0.650, 0.768], [0.592, 0.668], [0.548, 0.574], [0.500, 0.560]];
    b.sheet("shroud ~", panel(&shroud, out, 0.0026), Finish::Paint, 2.6, 0.62, &red);
    b.bolt("shroud ~", "radiator ~", at(0.445, 0.195, 0.72), 1.2);
    b.bolt("shroud ~", "tank", at(0.64, 0.100, 0.90), 1.2);
    let slot = |u: f32, lo: f32, hi: f32, w: f32, g: f32| [[u - w * 0.5 - g, lo - g], [u - w * 0.2 - g, hi + g], [u + w * 0.8 + g, hi - 0.012 + g], [u + w * 0.7 + g, lo + 0.030 - g], [u + w * 0.3 + g, lo - g]];
    let slots = |g: f32, lift: f32| panel(&slot(0.468, 0.668, 0.846, 0.034, g), |u, h| out(u, h) + lift, 0.0010).with(&panel(&slot(0.534, 0.690, 0.836, 0.034, g), |u, h| out(u, h) + lift, 0.0010));
    b.rides("shroud slot lips ~", slots(0.0045, 0.0022), Finish::Red, 0.02, "shroud ~");
    b.rides("shroud slots ~", slots(0.0, 0.0036), Finish::Black, 0.02, "shroud ~");
    let wing = panel(&[[0.396, 0.872], [0.410, 0.918], [0.452, 0.972], [0.545, 0.980], [0.700, 0.950], [0.855, 0.903], [0.700, 0.902], [0.560, 0.896], [0.470, 0.884]], |u, h| out(u, h) + 0.0065 * ease(0.86, 0.80, u), 0.0030);
    b.rides("shroud wing ~", wing, Finish::Paint, 0.14, "shroud ~");
    b.rides("shroud stripe ~", panel(&[[0.560, 0.722], [0.592, 0.846], [0.700, 0.866], [0.836, 0.884], [0.740, 0.846], [0.650, 0.786], [0.590, 0.710]], |u, h| out(u, h) + 0.0026, 0.0008), Finish::Second, 0.02, "shroud ~");
    b.rides("shroud stripe edge ~", panel(&[[0.598, 0.705], [0.656, 0.782], [0.744, 0.841], [0.822, 0.866], [0.740, 0.834], [0.650, 0.768], [0.606, 0.704]], |u, h| out(u, h) + 0.0026, 0.0008), Finish::Black, 0.02, "shroud ~");
    b.rides("shroud screws ~", hexes(&[at(0.418, out(0.418, 0.860) + 0.003, 0.860), at(0.500, out(0.500, 0.590) + 0.003, 0.590), at(0.690, out(0.690, 0.936) + 0.010, 0.936)], x, 0.0060), Finish::Steel, 0.03, "shroud ~");
    // side plates, and the black box they close
    let plate = |u: f32, h: f32| 0.098 + 0.030 * ease(0.90, 1.10, u) - 0.056 * ease(1.18, 1.50, u) - 0.020 * ease(0.86, 0.95, h) + 0.007 * ease(0.010, -0.010, h - (0.800 + 0.22 * (u - 0.90)));
    b.sheet("side plate ~", panel(&[[0.862, 0.850], [1.00, 0.902], [1.18, 0.930], [1.40, 0.944], [1.500, 0.945], [1.410, 0.880], [1.300, 0.812], [1.180, 0.766], [1.05, 0.772], [0.94, 0.796]], plate, 0.0026), Finish::Paint, 2.6, 0.45, &red);
    b.bolt("side plate ~", "seat frame ~", at(1.18, 0.10, 0.872), 1.2);
    b.bolt("side plate ~", "seat stay ~", at(1.02, 0.095, 0.780), 1.2);
    b.rides("side plate line ~", panel(&[[1.00, 0.872], [1.18, 0.906], [1.39, 0.931], [1.47, 0.937], [1.38, 0.916], [1.19, 0.888]], |u, h| plate(u, h) + 0.0026, 0.0008), Finish::Second, 0.02, "side plate ~");
    let low = |u: f32, _: f32| 0.092 + 0.026 * ease(0.90, 1.05, u) - 0.022 * ease(1.10, 1.24, u);
    b.rides("side box ~", panel(&[[0.905, 0.600], [0.880, 0.720], [0.878, 0.832], [0.945, 0.790], [1.055, 0.764], [1.180, 0.758], [1.235, 0.742], [1.160, 0.672], [1.050, 0.622], [0.960, 0.596]], low, 0.0026), Finish::Black, 0.35, "seat stay ~");
    let holes = [[0.925, 0.735], [0.960, 0.715], [0.995, 0.700], [0.930, 0.690], [0.965, 0.670], [1.000, 0.655], [1.035, 0.690]];
    b.rides("side box vents ~", holes.iter().fold(Mesh::default(), |m, p| m.with(&turned(at(p[0], low(p[0], 0.0) + 0.0014, p[1]), x, &[[0.0, 0.0145], [0.0026, 0.0135], [0.0026, 0.0105], [-0.0006, 0.0098], [-0.0006, 0.0]], 6))), Finish::Black, 0.03, "seat stay ~");
    let rows = [[0.520, 0.0, 0.982, 0.014, 0.010, 0.015, 2.2], [0.545, 0.0, 0.974, 0.048, 0.024, 0.034, 2.8], [0.66, 0.0, 0.946, 0.076, 0.026, 0.056, 3.2], [0.84, 0.0, 0.924, 0.098, 0.034, 0.072, 3.6], [1.00, 0.0, 0.924, 0.110, 0.036, 0.062, 3.8], [1.20, 0.0, 0.936, 0.106, 0.031, 0.044, 3.8], [1.335, 0.0, 0.948, 0.084, 0.022, 0.026, 3.2], [1.375, 0.0, 0.953, 0.034, 0.008, 0.012, 2.4]];
    let pad = pod(&rows, 200, 80).map(|p| {
        let u = -p.z;
        let mid = crate::works::glide(&rows.map(|r| [r[0], r[2]]), u);
        let on = ease(0.004, 0.012, p.y - mid) * ease(0.60, 0.64, u) * ease(1.32, 1.28, u);
        let k = ((u + 0.25 * p.x.abs()) / 0.030).rem_euclid(1.0);
        p + Vec3::Y * (0.0032 * on * ease(0.10, 0.20, k) * ease(0.50, 0.40, k))
    });
    b.sheet("seat", pad, Finish::Leather, 4.0, 2.2, &plastic());
    b.bolt("seat", "seat frame ~", at(1.10, 0.075, 0.892), 3.0);
    b.bolt_once("seat", "tank", at(0.66, 0.0, 0.94), 3.0);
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
    b.sheet("rear mudguard", channel(&[[1.180, 0.868, 0.076, 0.030, 0.004], [1.32, 0.918, 0.086, 0.036, 0.006], [1.46, 0.954, 0.084, 0.030, 0.008], [1.60, 0.990, 0.072, 0.020, 0.010], [1.74, 1.022, 0.050, 0.010, 0.010], [1.815, 1.036, 0.026, 0.004, 0.006]], 90), Finish::Paint, 2.5, 0.8, &red);
    b.bolt("rear mudguard", "seat frame ~", at(1.25, 0.060, 0.900), 2.0);
    b.sheet("front mudguard", channel(&[[0.418, 0.742, 0.026, 0.014, 0.004], [0.350, 0.776, 0.054, 0.024, 0.006], [0.250, 0.808, 0.072, 0.034, 0.010], [0.10, 0.828, 0.074, 0.034, 0.014], [-0.05, 0.815, 0.070, 0.028, 0.016], [-0.20, 0.768, 0.058, 0.018, 0.014], [-0.300, 0.716, 0.034, 0.008, 0.008], [-0.335, 0.694, 0.012, 0.002, 0.003]], 100), Finish::Paint, 2.5, 0.7, &red);
    b.bolt_once("front mudguard", "stem", at(0.272, 0.0, 0.802), 2.5);
    let board = panel(&[[-0.100, -0.120], [-0.112, -0.030], [-0.132, 0.050], [-0.112, 0.104], [-0.050, 0.112], [-0.034, 0.096], [0.034, 0.096], [0.050, 0.112], [0.112, 0.104], [0.132, 0.050], [0.112, -0.030], [0.100, -0.120], [0.050, -0.146], [-0.050, -0.146]], |u, h| 0.040 * (1.0 - (u / 0.132).powi(2)) + 0.012 * ease(0.050, 0.020, u.abs()) * ease(-0.02, -0.08, h), 0.0028).map(|p| HEAD.axis(1.052) + HEAD.ahead() * (0.108 + p.x) + up * p.y + x * p.z);
    b.rides("front number plate", board, Finish::Paint, 0.25, "handlebar middle");
    exhaust(&mut b);
    b.done()
}

/// A water-cooled four-stroke single with one camshaft: a short barrel, a tall black head, and dry
/// round covers low down.
fn engine(b: &mut Bench) {
    let x = Vec3::X;
    let g = "engine";
    let case = [[0.552, 0.362], [0.538, 0.430], [0.560, 0.505], [0.640, 0.535], [0.760, 0.540], [0.850, 0.505], [0.872, 0.440], [0.868, 0.380], [0.835, 0.345], [0.700, 0.330], [0.595, 0.335]];
    b.lump("engine crankcase", casting(&case, -0.068, 0.068, 0.012, 0.0), Finish::Alloy, 17.0, g);
    let (crank, clutch) = (at(0.640, 0.0, 0.430), at(0.762, 0.0, 0.442));
    let ring = |c: Vec3, s: f32, r: f32, y: f32, n: usize| -> Vec<Vec3> { (0..n).map(|i| { let (q, p) = ((i as f32 + 0.3) / n as f32 * std::f32::consts::TAU).sin_cos(); c + x * (s * y) + Vec3::new(0.0, r * p, r * q) }).collect() };
    // left: ignition, and a skeleton guard over the sprocket
    let ignition = turned(crank + x * 0.066, x, &[[0.0, 0.0], [0.0, 0.074], [0.018, 0.074], [0.026, 0.070], [0.030, 0.060], [0.027, 0.054], [0.030, 0.048], [0.033, 0.030], [0.031, 0.024], [0.033, 0.018], [0.034, 0.0]], 72);
    b.lump("engine ignition cover", ignition.with(&casting(&[[0.560, 0.380], [0.566, 0.490], [0.640, 0.520], [0.730, 0.500], [0.750, 0.430], [0.700, 0.355], [0.600, 0.345]], 0.066, 0.078, 0.008, 0.002)), Finish::Black, 0.9, g);
    b.inner("engine sprocket guard", casting(&[[0.775, 0.395], [0.768, 0.470], [0.800, 0.488], [0.812, 0.474], [0.790, 0.452], [0.792, 0.402]], 0.066, 0.092, 0.005, 0.0), Finish::Black, 0.1, g);
    // right: clutch under a ribbed round lid, the water pump ahead of it
    b.lump("engine clutch cover", casting(&[[0.572, 0.385], [0.570, 0.470], [0.630, 0.505], [0.70, 0.535], [0.80, 0.540], [0.858, 0.480], [0.852, 0.385], [0.775, 0.345], [0.63, 0.348]], -0.066, -0.088, 0.010, 0.003), Finish::Alloy, 1.2, g);
    let lid = turned(clutch - x * 0.086, -x, &[[0.0, 0.0], [0.0, 0.080], [0.012, 0.080], [0.018, 0.076], [0.020, 0.066], [0.016, 0.060], [0.017, 0.030], [0.022, 0.024], [0.023, 0.0]], 80);
    let ribs = (0..12).fold(Mesh::default(), |m, i| { let (s, c) = (i as f32 / 12.0 * std::f32::consts::TAU).sin_cos(); m.with(&rod(clutch + Vec3::new(-0.1025, 0.026 * c, 0.026 * s), clutch + Vec3::new(-0.1025, 0.063 * c, 0.063 * s), 0.0030)) });
    b.lump("engine clutch lid", lid.with(&ribs), Finish::Black, 0.7, g);
    let pump = turned(at(0.600, -0.084, 0.440), -x, &[[0.0, 0.0], [0.0, 0.036], [0.014, 0.036], [0.020, 0.030], [0.022, 0.014], [0.028, 0.012], [0.028, 0.0]], 48);
    b.inner("engine water pump", pump.with(&cable(&[at(0.600, -0.100, 0.440), at(0.574, -0.112, 0.446), at(0.545, -0.110, 0.490), at(0.500, -0.112, 0.590)], 0.0105)), Finish::Black, 0.4, g);
    b.inner("engine cover bolts", hexes(&ring(crank, 1.0, 0.067, 0.091, 5), x, 0.0040).with(&hexes(&ring(clutch, -1.0, 0.072, 0.105, 6), -x, 0.0040)).with(&hexes(&[[0.584, 0.395], [0.582, 0.470], [0.690, 0.522], [0.842, 0.480], [0.840, 0.395], [0.640, 0.358]].map(|p| at(p[0], -0.089, p[1])), -x, 0.0040)), Finish::Steel, 0.1, g);
    // barrel, head, and the magnesium lid over the cam
    let (foot, lean) = (at(0.655, 0.0, 0.525), at(-0.12, 0.0, 1.0).normalize());
    b.lump("engine cylinder", column(foot, lean, x, &[[0.0, 1.0], [0.010, 1.0], [0.012, 0.4], [0.020, 0.2], [0.070, 0.2], [0.076, 0.9], [0.084, 0.9]], [0.054, 0.056, 3.2], [0.066, 0.064, 3.6]), Finish::Alloy, 3.2, g);
    b.lump("engine head", column(foot + lean * 0.085, lean, x, &[[0.0, 1.0], [0.012, 1.0], [0.016, 0.8], [0.060, 0.8], [0.066, 1.0], [0.076, 1.0]], [0.040, 0.040, 3.0], [0.070, 0.062, 4.0]), Finish::Alloy, 2.6, g);
    b.inner("engine cam cover", column(foot + lean * 0.161, lean, x, &[[0.0, 1.0], [0.006, 1.0], [0.008, 0.9], [0.022, 0.84], [0.032, 0.6], [0.036, 0.0]], [0.020, 0.024, 3.0], [0.070, 0.056, 4.0]), Finish::Black, 0.5, g);
    let q = lean.cross(x);
    b.inner("engine head nuts", hexes(&[[0.052, 0.040], [-0.052, 0.040], [0.052, -0.040], [-0.052, -0.040]].map(|p| foot + lean * 0.180 + x * p[0] + q * p[1]), lean, 0.0050), Finish::Steel, 0.1, g);
    let plug = foot + lean * 0.125 - x * 0.056;
    b.inner("engine spark plug", rod(plug, plug - x * 0.026 + lean * 0.010, 0.0100).with(&cable(&[plug - x * 0.024 + lean * 0.009, plug - x * 0.040 + lean * 0.030, at(0.660, -0.080, 0.735), at(0.690, -0.060, 0.780)], 0.0040)), Finish::Black, 0.15, g);
    // starter motor behind the barrel, throttle body and the boot to the filter
    b.inner("engine starter", turned(at(0.765, -0.045, 0.562), x, &[[0.0, 0.0], [0.0, 0.020], [0.004, 0.024], [0.086, 0.024], [0.092, 0.019], [0.092, 0.0]], 40), Finish::Black, 1.0, g);
    let c = at(0.765, 0.0, 0.668);
    b.inner("engine throttle body", rod(c - at(0.055, 0.0, 0.004), c + at(0.040, 0.0, 0.012), 0.027).with(&turned(c + x * 0.028, x, &[[0.0, 0.0], [0.0, 0.020], [0.014, 0.020], [0.017, 0.015], [0.017, 0.0]], 32)).with(&rod(c + at(-0.020, 0.0, 0.020), c + at(0.004, 0.0, 0.062), 0.0085)), Finish::Alloy, 1.0, g);
    b.inner("engine filter boot", Mesh::sweep(&path(&[at(0.800, 0.0, 0.680), at(0.87, 0.0, 0.700), at(0.955, 0.0, 0.735)], 0.008), &ellipse(0.032, 0.032, 24), true, false, |_| Vec3::X, |t| 1.0 + 0.9 * t), Finish::Rubber, 0.3, g);
    let skid = panel(&[[0.486, 0.420], [0.500, 0.362], [0.545, 0.322], [0.80, 0.312], [0.830, 0.345], [0.800, 0.352], [0.575, 0.350], [0.530, 0.400]], |u, _| 0.074 + 0.016 * ease(0.52, 0.70, u), 0.003).both();
    b.lump("engine skid plate", skid.with(&boxed(at(0.670, 0.0, 0.315), [0.082, 0.0025, 0.122], 0.002)), Finish::Black, 0.5, g);
    b.bolt("frame cradle ~", "engine crankcase", at(0.60, 0.062, 0.352), 22.0);
    b.bolt("frame beam ~", "engine crankcase", at(0.865, 0.085, 0.44), 30.0);
    b.bolt("frame beam ~", "engine head", at(0.615, 0.075, 0.710), 14.0);
    b.bolt_once("engine crankcase", "swing arm axle", at(0.880, 0.0, 0.415), 30.0);
}

/// Out of the front of the head, tight round to the right with a small chamber on it, back along
/// the engine and into a short six-sided can.
fn exhaust(b: &mut Bench) {
    let line = path(&[at(0.585, -0.004, 0.660), at(0.535, -0.012, 0.660), at(0.487, -0.040, 0.640), at(0.478, -0.092, 0.606), at(0.512, -0.134, 0.580), at(0.600, -0.146, 0.590), at(0.720, -0.148, 0.632), at(0.850, -0.142, 0.690), at(0.970, -0.128, 0.750), at(1.060, -0.128, 0.788)], 0.006);
    let r = |t: f32| 0.0205 + 0.0025 * ease(0.60, 0.70, t) + 0.0022 * ease(0.012, 0.006, (t - 0.66).abs()) + 0.0022 * ease(0.012, 0.006, (t - 0.98).abs());
    let pipe = Mesh::sweep(&line, &ellipse(1.0, 1.0, 40), true, false, |_| Vec3::X * 0.3 + Vec3::Y, r);
    b.sheet("exhaust pipe", pipe, Finish::Titanium, 1.2, 1.5, &tube_steel());
    b.rides("exhaust chamber", pod(&[[0.560, -0.150, 0.617, 0.008, 0.012, 0.012, 2.2], [0.575, -0.150, 0.620, 0.018, 0.026, 0.024, 2.6], [0.620, -0.151, 0.632, 0.021, 0.031, 0.029, 3.0], [0.672, -0.151, 0.650, 0.018, 0.026, 0.024, 2.6], [0.688, -0.151, 0.655, 0.008, 0.012, 0.012, 2.2]], 30, 48), Finish::Titanium, 0.3, "exhaust pipe");
    let shield = Mesh::sweep(&path(&[at(0.735, -0.1665, 0.640), at(0.790, -0.1655, 0.664), at(0.860, -0.1610, 0.697)], 0.006), &ellipse(0.0230, 0.0035, 24), true, false, |_| Vec3::X, |t| (4.0 * t * (1.0 - t)).max(0.0).powf(0.25).max(0.3));
    b.rides("exhaust shield", shield, Finish::Black, 0.1, "exhaust pipe");
    let springs = [0.010f32, -0.012].iter().fold(Mesh::default(), |m, h| m.with(&crate::kit::coil(at(1.030, -0.152, 0.772 + h), at(1.078, -0.156, 0.792 + h), 0.0040, 0.0010, 12.0)));
    b.rides("exhaust springs", springs, Finish::Steel, 0.02, "exhaust pipe");
    let (a, c) = (at(1.052, -0.132, 0.784), at(1.372, -0.122, 0.868));
    let d = (c - a).normalize();
    let l = a.distance(c);
    // six flat sides
    let ring = |k: f32, s: f32| -> Vec<Vec3> { let v = d.cross(Vec3::X).normalize(); let v = if v.y < 0.0 { -v } else { v }; (0..60).map(|i| { let t = i as f32 / 60.0 * 6.0; let (j, f) = (t.floor(), t.fract()); let q = |n: f32| { let w = n / 6.0 * std::f32::consts::TAU; (w.sin() * 0.043, w.cos() * 0.058) }; let (p0, p1) = (q(j), q(j + 1.0)); let f = 0.04 + 0.92 * f; a + d * k + (Vec3::X * (p0.0 + (p1.0 - p0.0) * f) + v * (p0.1 + (p1.1 - p0.1) * f)) * s }).collect() };
    let stations = [[0.0, 0.40], [0.004, 0.46], [0.050, 0.96], [0.056, 1.0], [0.062, 1.0], [0.0625, 0.985], [l - 0.056, 0.985], [l - 0.0555, 1.0], [l - 0.046, 1.0], [l - 0.004, 0.62], [l, 0.55], [l, 0.0]];
    let rings: Vec<Vec<Vec3>> = stations.iter().map(|s| ring(s[0], s[1])).collect();
    let can = Mesh::grid(stations.len() - 1, 60, |p, t| rings[(p * (stations.len() - 1) as f32).round() as usize][(t * 60.0).round() as usize % 60]);
    b.lump("silencer", super::kit::outward(can.weld(1e-6)), Finish::Alloy, 1.9, "silencer");
    b.inner("silencer tip", hollow(&[c - d * 0.012, c + d * 0.016, c + d * 0.034], 0.0200), Finish::Titanium, 0.1, "silencer");
    b.inner("silencer rivets", [0.068f32, l - 0.062].iter().fold(Mesh::default(), |m, k| ring(*k, 1.0).iter().skip(5).step_by(10).fold(m, |m, p| m.with(&crate::kit::blob(Vec3::splat(0.0030)).moved(*p)))), Finish::Steel, 0.02, "silencer");
    b.bolt_once("exhaust pipe", "engine head", at(0.590, -0.005, 0.660), 8.0);
    b.bolt_once("exhaust pipe", "silencer", at(1.058, -0.128, 0.787), 4.0);
    b.bolt_once("exhaust pipe", "frame beam right", at(0.800, -0.13, 0.665), 5.0);
    b.bolt_once("seat frame right", "silencer", at(1.18, -0.095, 0.850), 6.0);
}
