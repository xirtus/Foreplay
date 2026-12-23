// SPDX-License-Identifier: MPL-2.0
//! Zibeline: an electric street bike of 2022. A carbon shell carries the cells and is the frame;
//! one olive band runs from the tail over the rider's knees to the lamp and closes in a loop round
//! the bars. Steered in the hub, with copper wherever a hand or a foot goes.

use super::kit::{Fit, Guard, Head, Hull, Tread, Tubes, Tyre, cable, chain, hex, hexes, light_alloy, loft, outward, pitch_r, plastic, shock, sprocket};
use super::moto::{brake_disc, calliper, cast, clip_ons, panel, peg, post, rolling, screws, seen, stripe};
use super::shantung::carbon;
use super::{Cycle, Stand, Ways};
use crate::kit::{Bench, Car, Drives, Finish, Piece, Trim, at, boxed, rod, turned};
use crate::rig::Fix;
use crate::shape::{Mesh, ease, polygon};
use bevy_math::{Vec2, Vec3};

const HEAD: Head = Head::new(20.0, 0.105, 0.004);
const BASE: f32 = 1.450;
const FRONT: Tyre = Tyre { r: 0.300, wide: 0.120, bead: 0.2185, sag: 0.004, tread: Tread::Sport };
const REAR: Tyre = Tyre { r: 0.316, wide: 0.180, bead: 0.2185, sag: 0.005, tread: Tread::Sport };
const PITCH: f32 = 0.015_875;
const PIVOT: [f32; 2] = [1.035, 0.400];
const FORE: [f32; 2] = [0.440, 0.120];

pub const CYCLE: Cycle = Cycle {
    car: Car {
        name: "zibeline",
        trim: Trim { paint: [0.150, 0.132, 0.085], second: [0.050, 0.051, 0.050], metal: 0.55, seats: [0.095, 0.048, 0.030], carpet: [0.03; 3] },
        weighs: 240.0,
        drives: Drives { low: true, top_speed: 55.4, to_sixty: 3.1, grip: 1.1, front_drive: 0.0, redline_rpm: 12_000.0, drag_area: 0.38, spring: 26_000.0 },
        make,
    },
    fit: Fit {
        seat: Vec3::new(0.0, 0.818, -1.090),
        grip: Vec3::new(0.300, 0.805, -0.235),
        peg: Vec3::new(0.215, 0.262, -1.120),
        head: Vec3::new(0.0, 0.80, -0.182),
        up: Vec3::new(0.0, 0.939_693, -0.342_020),
        cranks: None,
        springs: [0.115, 0.120],
    },
    ways: Ways { stand: Stand::Side, dirt: false, turns: None, fixed: false },
};

/// The shell with the cells in it.
const SHELL: Hull = Hull(&[
    [0.076, 0.560, 1.060, 0.050, 4.0, 0.2], [0.086, 0.480, 1.125, 0.110, 5.0, 0.2], [0.150, 0.430, 1.125, 0.142, 5.0, 0.2], [0.260, 0.404, 1.092, 0.152, 5.0, 0.18], [0.330, 0.400, 1.056, 0.156, 5.0, 0.18], [0.420, 0.372, 1.036, 0.174, 5.0, 0.20], [0.505, 0.286, 1.022, 0.186, 5.0, 0.24], [0.600, 0.212, 0.972, 0.186, 4.6, 0.26], [0.665, 0.166, 0.928, 0.176, 4.2, 0.28], [0.735, 0.160, 0.868, 0.156, 3.8, 0.28], [0.800, 0.182, 0.768, 0.132, 3.4, 0.26], [0.840, 0.214, 0.692, 0.104, 3.0, 0.22], [0.866, 0.270, 0.612, 0.066, 2.6, 0.15], [0.876, 0.350, 0.530, 0.026, 2.4, 0.0],
]);

/// The band, from the tail to the lamp.
const BAND: &[[f32; 7]] = &[
    [1.480, 0.0, 0.846, 0.020, 0.006, 0.006, 2.4], [1.460, 0.0, 0.840, 0.044, 0.018, 0.018, 2.8], [1.360, 0.0, 0.808, 0.076, 0.062, 0.064, 3.2], [1.280, 0.0, 0.786, 0.094, 0.070, 0.074, 3.4], [1.160, 0.0, 0.758, 0.110, 0.068, 0.070, 3.6], [1.080, 0.0, 0.740, 0.116, 0.064, 0.050, 3.8], [1.010, 0.0, 0.740, 0.120, 0.064, 0.044, 3.8], [0.905, 0.0, 0.790, 0.128, 0.112, 0.090, 3.8], [0.810, 0.0, 0.830, 0.134, 0.154, 0.140, 3.8], [0.700, 0.0, 0.860, 0.136, 0.176, 0.160, 3.8], [0.600, 0.0, 0.875, 0.134, 0.180, 0.160, 3.8], [0.480, 0.0, 0.885, 0.128, 0.182, 0.160, 3.8], [0.360, 0.0, 0.880, 0.126, 0.180, 0.150, 3.8], [0.230, 0.0, 0.870, 0.130, 0.176, 0.130, 3.8], [0.090, 0.0, 0.846, 0.134, 0.160, 0.146, 3.8], [-0.015, 0.0, 0.826, 0.126, 0.144, 0.146, 3.8], [-0.110, 0.0, 0.806, 0.108, 0.112, 0.108, 3.6], [-0.165, 0.0, 0.776, 0.086, 0.056, 0.056, 3.4], [-0.176, 0.0, 0.770, 0.060, 0.030, 0.034, 3.0],
];

fn make() -> (Vec<Piece>, Vec<Fix>) {
    let mut b = Bench::default();
    let x = Vec3::X;
    let (front, rear) = (at(0.0, 0.0, FRONT.hub()), at(BASE, 0.0, REAR.hub()));
    // the shell is the frame
    b.sheet("frame shell", outward(SHELL.mesh(150, 320).thick(0.0040)), Finish::Moulded, 5.0, 20.0, &carbon());
    b.lump("battery", loft(&[[0.450, 0.0, 0.420, 0.080, 0.150, 0.150, 5.0], [0.470, 0.0, 0.420, 0.120, 0.230, 0.260, 6.0], [0.800, 0.0, 0.420, 0.126, 0.240, 0.280, 6.0], [0.840, 0.0, 0.410, 0.090, 0.180, 0.220, 5.0]], 30, 60), Finish::Black, 112.0, "battery");
    for (u, h) in [(0.500f32, 0.560f32), (0.780, 0.560), (0.500, 0.200), (0.780, 0.200)] {
        b.bolt("frame shell", "battery", at(u, 0.140, h), 40.0);
        b.bolt("frame shell", "battery", at(u, -0.140, h), 40.0);
    }
    let m = at(0.955, 0.0, 0.315);
    b.lump("motor", turned(m - x * 0.110, x, &[[0.0, 0.0], [0.0, 0.090], [0.010, 0.100], [0.210, 0.100], [0.220, 0.090], [0.220, 0.0]], 64), Finish::Alloy, 27.0, "motor");
    b.bolt("frame shell", "motor", at(0.960, 0.130, 0.360), 45.0);
    b.bolt("frame shell", "motor", at(0.900, 0.130, 0.270), 45.0);
    b.bolt_once("battery", "motor", at(0.850, 0.0, 0.330), 30.0);
    let mut t = Tubes::new(Finish::Black, light_alloy());
    t.put(&mut b, "head tube", &[HEAD.axis(0.735), HEAD.axis(0.825)], 0.0280, 4.5);
    t.put(&mut b, "frame head stay ~", &[HEAD.axis(0.780) + at(0.026, 0.012, 0.0), at(0.260, 0.050, 0.800), at(0.360, 0.080, 0.820)], 0.0160, 3.0);
    t.braze(&mut b, 50.0);
    b.bolt("frame head stay ~", "frame shell", at(0.350, 0.080, 0.825), 45.0);
    b.bolt("frame head stay ~", "frame shell", at(0.270, 0.060, 0.820), 45.0);
    b.stage = 1;
    dress(&mut b);
    b.stage = 2;
    arms(&mut b, front, rear);
    b.stage = 3;
    post(&mut b, HEAD, 0.100, 0.710, 0.812);
    clip_ons(&mut b, HEAD, 0.100, 0.0215, 0.836, at(0.292, 0.352, 0.770), Finish::Black, [false, false]);
    let along = (at(0.292, 0.352, 0.770) - HEAD.leg(0.836, 0.100)).normalize();
    // hide sewn round the grips
    b.rides("bar grip hide ~", turned(at(0.292, 0.352, 0.770) - along * 0.116, along, &[[0.0, 0.0150], [0.003, 0.0178], [0.020, 0.0182], [0.058, 0.0190], [0.096, 0.0182], [0.112, 0.0178], [0.115, 0.0150]], 40), Finish::Leather, 0.05, "handlebar ~");
    b.rides("bar grip cap ~", turned(at(0.292, 0.352, 0.770) - along * 0.002, along, &[[0.0, 0.0], [0.0, 0.0165], [0.010, 0.0165], [0.013, 0.013], [0.013, 0.0]], 36), Finish::Copper, 0.05, "handlebar ~");
    b.stage = 4;
    wheels(&mut b, front, rear);
    b.stage = 5;
    band(&mut b);
    b.done()
}

/// What lies on the shell: woven panels, copper inlays, the round lid over the motor.
fn dress(b: &mut Bench) {
    let x = Vec3::X;
    let on = |lift: f32| move |u: f32, h: f32| SHELL.flank(u, h) + lift;
    let weave = [[0.505, 0.694], [0.690, 0.606], [0.863, 0.517], [1.018, 0.424], [1.018, 0.352], [0.424, 0.352], [0.402, 0.450], [0.310, 0.505], [0.215, 0.615], [0.196, 0.660], [0.330, 0.690]];
    b.rides("shell weave ~", panel(&weave, on(0.0010), 0.0012), Finish::Carbon, 0.5, "frame shell");
    b.rides("shell copper ~", panel(&[[0.548, 0.682], [0.500, 0.696], [0.360, 0.672], [0.226, 0.640], [0.240, 0.624], [0.380, 0.652], [0.500, 0.674]], on(0.0034), 0.0014), Finish::Copper, 0.1, "frame shell");
    // a blade standing off the flank ahead of the knee
    let blade = [[0.620, 0.596], [0.500, 0.580], [0.330, 0.560], [0.268, 0.545], [0.300, 0.510], [0.390, 0.522], [0.520, 0.556]];
    b.rides("shell blade ~", panel(&blade, |u, h| SHELL.flank(u, h) + 0.004 + 0.016 * ease(0.62, 0.34, u), 0.004), Finish::Moulded, 0.2, "frame shell");
    // the sill below, and the dark bay between
    b.rides("shell bay ~", panel(&[[0.940, 0.340], [0.420, 0.340], [0.440, 0.170], [0.720, 0.150], [0.850, 0.215]], on(0.0010), 0.0012), Finish::Black, 0.1, "frame shell");
    b.rides("shell sill ~", panel(&[[1.128, 0.100], [1.090, 0.262], [1.052, 0.324], [0.955, 0.280], [0.880, 0.206], [0.760, 0.130], [0.640, 0.092]], |u, h| SHELL.flank(u, h) + 0.022 * ease(0.70, 0.90, u) * ease(0.08, 0.16, h) + 0.002, 0.004), Finish::Moulded, 0.5, "frame shell");
    let c = at(0.955, 0.166, 0.330);
    b.rides("motor lid", turned(c, x, &[[-0.020, 0.0], [-0.020, 0.112], [0.012, 0.110], [0.024, 0.098], [0.026, 0.070], [0.020, 0.066], [0.020, 0.0]], 90), Finish::Moulded, 0.8, "frame shell");
    b.rides("motor lid ring", turned(c, x, &[[0.0205, 0.052], [0.0245, 0.054], [0.0260, 0.060], [0.0245, 0.066], [0.0205, 0.067]], 90), Finish::Copper, 0.1, "frame shell");
    b.rides("motor lid face", turned(c + x * 0.020, x, &[[0.0, 0.0], [0.0, 0.050], [0.004, 0.046], [0.004, 0.0]], 60), Finish::Carbon, 0.1, "frame shell");
    b.rides("shell screws ~", screws(&[[1.000, 0.480], [0.600, 0.372], [0.900, 0.380], [0.450, 0.480]], 0.0070, on(0.0024)), Finish::Black, 0.05, "frame shell");
}

fn arms(b: &mut Bench, front: Vec3, rear: Vec3) {
    let x = Vec3::X;
    let alloy = light_alloy();
    let fore = at(FORE[0], 0.0, FORE[1]);
    let pivot = at(PIVOT[0], 0.0, PIVOT[1]);
    let pin = |c: Vec3, k: f32| turned(c, x, &[[0.0, 0.0], [0.0, 0.022], [k, 0.022], [k + 0.003, 0.018], [k + 0.003, 0.010], [k + 0.009, 0.010], [k + 0.010, 0.0]], 36);
    // cranked like a dog's leg, from low in the shell up and over to the hub
    let leg = [[0.470, 0.092], [0.462, 0.180], [0.430, 0.290], [0.380, 0.336], [0.280, 0.362], [0.170, 0.368], [0.050, 0.345], [-0.026, 0.330], [-0.040, 0.290], [-0.022, 0.258], [0.050, 0.256], [0.180, 0.284], [0.290, 0.268], [0.352, 0.220], [0.396, 0.110], [0.430, 0.086]];
    let ridge = |k: &'static [[f32; 2]], base: f32, high: f32| move |u: f32, h: f32| { let d = polygon(Vec2::new(u, h), &k.iter().map(|q| Vec2::from(*q)).collect::<Vec<_>>(), 0.0); base + (-d * 0.5).clamp(0.0, high) };
    const LEG: [[f32; 2]; 16] = [[0.470, 0.092], [0.462, 0.180], [0.430, 0.290], [0.380, 0.336], [0.280, 0.362], [0.170, 0.368], [0.050, 0.345], [-0.026, 0.330], [-0.040, 0.290], [-0.022, 0.258], [0.050, 0.256], [0.180, 0.284], [0.290, 0.268], [0.352, 0.220], [0.396, 0.110], [0.430, 0.086]];
    b.sheet("front swing arm ~", panel(&leg, ridge(&LEG, 0.168, 0.012), 0.024), Finish::Moulded, 9.0, 2.6, &alloy);
    b.lump("front swing arm pin ~", pin(fore + x * 0.100, 0.080), Finish::Steel, 0.8, "front swing arm pin ~");
    b.bolt("frame shell", "front swing arm pin ~", fore + x * 0.125, 60.0);
    b.bolt("frame shell", "front swing arm pin ~", fore + at(0.030, 0.125, 0.0), 60.0);
    b.bolt("front swing arm ~", "front swing arm pin ~", fore + x * 0.158, 60.0);
    b.rides("front swing arm eye ~", turned(front + x * 0.150, x, &[[0.0, 0.0], [0.0, 0.034], [0.026, 0.034], [0.030, 0.029], [0.030, 0.018], [0.026, 0.016], [0.026, 0.0]], 44), Finish::Black, 0.3, "front swing arm ~");
    const TAIL: [[f32; 2]; 13] = [[1.010, 0.450], [1.060, 0.462], [1.160, 0.436], [1.280, 0.424], [1.360, 0.390], [1.488, 0.344], [1.500, 0.312], [1.480, 0.282], [1.400, 0.284], [1.280, 0.318], [1.160, 0.318], [1.060, 0.336], [1.010, 0.360]];
    b.sheet("swing arm ~", panel(&TAIL, ridge(&TAIL, 0.146, 0.014), 0.026), Finish::Moulded, 8.0, 2.8, &alloy);
    let mut a = Tubes::new(Finish::Black, alloy.clone());
    a.put(b, "swing arm cross tube", &[at(1.150, -0.130, 0.385), at(1.150, 0.130, 0.385)], 0.032, 4.5);
    b.weld("swing arm ~", "swing arm cross tube", 0.050, 0.02, 60.0);
    b.lump("swing arm pin ~", pin(pivot + x * 0.090, 0.066), Finish::Steel, 0.6, "swing arm pin ~");
    b.bolt("frame shell", "swing arm pin ~", pivot + at(-0.012, 0.100, 0.0), 60.0);
    b.bolt("frame shell", "swing arm pin ~", pivot + at(-0.012, 0.100, 0.012), 60.0);
    b.bolt("swing arm ~", "swing arm pin ~", pivot + x * 0.140, 60.0);
    b.rides("swing arm eye ~", rod(rear + x * 0.146, rear + x * 0.166, 0.026).with(&hex(rear + x * 0.165, x, 0.017)).with(&hexes(&[at(1.405, 0.156, 0.335), at(1.405, 0.156, 0.300)], x, 0.0055)), Finish::Black, 0.4, "swing arm ~");
    // one damper lies along the right side, one stands under the seat
    let (low, up) = (at(0.372, -0.190, 0.246), at(0.770, -0.186, 0.262));
    shock(b, "damper front", low, up, 0.034, 0.0068, 6.0, Finish::Iron, 3.0);
    let d = (up - low).normalize();
    b.inner("damper front can", rod(low + d * 0.250 + at(0.0, -0.004, -0.004), low + d * 0.350, 0.0270).with(&rod(low + d * 0.270, low + d * 0.270 - Vec3::Y * 0.050, 0.012)), Finish::Black, 0.5, "damper front");
    b.inner("damper front knob", turned(low + d * 0.270 - Vec3::Y * 0.046, -Vec3::Y, &[[0.0, 0.0], [0.0, 0.014], [0.012, 0.014], [0.014, 0.0]], 20), Finish::Gold, 0.05, "damper front");
    b.bolt_once("front swing arm right", "damper front damper", at(0.374, -0.182, 0.248), 40.0);
    b.bolt_once("frame shell", "damper front damper", at(0.770, -0.170, 0.262), 40.0);
    let (low, up) = (at(1.186, 0.0, 0.470), at(0.965, 0.0, 0.668));
    shock(b, "strut rear", low, up, 0.036, 0.0072, 7.0, Finish::Iron, 3.2);
    let d = (up - low).normalize();
    b.inner("strut rear can", rod(low + d * 0.080 + at(0.030, 0.0, 0.050), low + d * 0.200 + at(0.030, 0.0, 0.050), 0.0210), Finish::Black, 0.5, "strut rear");
    b.bolt_once("swing arm cross tube", "strut rear damper", at(1.175, 0.0, 0.440), 40.0);
    b.bolt_once("frame shell", "strut rear damper", at(0.935, 0.0, 0.672), 40.0);
    // the link from the bars down to the hub
    b.rides("fork link ~", cable(&[HEAD.leg(0.760, 0.080), at(0.180, 0.150, 0.640), at(0.200, 0.168, 0.560), at(0.120, 0.150, 0.470), at(0.040, 0.128, 0.400)], 0.0085), Finish::Black, 0.3, "stem upper yoke");
}

fn wheels(b: &mut Bench, front: Vec3, rear: Vec3) {
    let x = Vec3::X;
    let hide = plastic();
    rolling(b, "front", front, FRONT, 0.0455, &cast(7, [0.050, 0.052], FRONT.bead - 0.015, [0.010, 0.016], 0.0130, 0.05), Finish::Carbon, [4.4, 2.6], 0.120);
    rolling(b, "rear", rear, REAR, 0.0700, &cast(7, [0.052, 0.072], REAR.bead - 0.016, [0.012, 0.018], 0.0170, 0.02), Finish::Carbon, [6.2, 3.6], 0.145);
    b.bolt("front swing arm ~", "front wheel casting", front + at(0.020, 0.116, 0.0), 85.0);
    b.bolt("swing arm ~", "rear wheel casting", rear + at(-0.040, 0.112, 0.006), 85.0);
    for s in [1.0f32, -1.0] {
        let side = if s > 0.0 { "left" } else { "right" };
        brake_disc(b, "front", side, front, s * 0.072, [0.160, 0.112], Finish::Black, 10);
        let c = at(0.040, s * 0.072, -0.136);
        calliper(b, &format!("front brake {side}"), front + c, c.with_x(0.0), 0.054, 2, Finish::Black, &format!("front swing arm {side}"));
    }
    b.rides("front upright ~", panel(&[[0.060, 0.395], [-0.040, 0.405], [-0.054, 0.330], [-0.040, 0.250], [0.000, 0.180], [0.072, 0.160], [0.080, 0.190], [0.048, 0.260]], |_, _| 0.106, 0.012), Finish::Black, 0.7, "front swing arm ~");
    brake_disc(b, "rear", "right", rear, -0.100, [0.120, 0.080], Finish::Black, 8);
    calliper(b, "rear brake", rear + at(-0.090, -0.100, -0.045), at(-0.090, 0.0, -0.045), 0.036, 1, Finish::Black, "swing arm right");
    let line = 0.106;
    b.lump("rear sprocket", sprocket(45, PITCH, 0.052, 0.006, 8).moved(rear + x * line), Finish::Gold, 1.0, "rear wheel");
    let gear = at(0.985, line, 0.375);
    b.inner("motor sprocket", sprocket(16, PITCH, 0.0, 0.006, 0).moved(gear), Finish::Steel, 0.4, "motor");
    b.inner("chain", chain(&[[BASE, rear.y, pitch_r(45, PITCH)], [-gear.z, gear.y, pitch_r(16, PITCH)]], line, PITCH, 0.0078), Finish::Gold, 1.6, "rear wheel");
    // a beaked guard whose sides reach down to the hub, and a hugger behind the seat
    let g = Guard { hub: front, from: 50.0, to: 146.0, rows: &[[50.0, 0.386, 0.030, 0.350], [58.0, 0.370, 0.058, 0.322], [75.0, 0.350, 0.072, 0.280], [92.0, 0.342, 0.078, 0.240], [115.0, 0.338, 0.080, 0.238], [135.0, 0.336, 0.078, 0.262], [146.0, 0.336, 0.070, 0.296]], crown: 0.030 };
    b.sheet("front mudguard", g.mesh().thick(0.0025), Finish::Moulded, 2.5, 1.0, &hide);
    b.rides("front mudguard leg ~", panel(&[[0.095, 0.545], [-0.070, 0.560], [-0.052, 0.470], [-0.036, 0.350], [0.036, 0.350], [0.044, 0.460]], |_, h| 0.086 + 0.018 * ease(0.52, 0.40, h), 0.0035), Finish::Moulded, 0.3, "front mudguard");
    b.bolt("front mudguard", "front swing arm ~", front + at(0.020, 0.110, 0.190), 6.0);
    let g = Guard { hub: rear, from: 22.0, to: 78.0, rows: &[[22.0, 0.348, 0.080, 0.300], [40.0, 0.345, 0.092, 0.275], [60.0, 0.346, 0.092, 0.290], [78.0, 0.352, 0.066, 0.324]], crown: 0.026 };
    b.rides("swing arm hugger", g.mesh().thick(0.0025), Finish::Moulded, 0.6, "swing arm cross tube");
    // pegs on copper wedges
    b.rides("foot peg wedge ~", panel(&[[1.082, 0.300], [1.225, 0.292], [1.150, 0.242]], |_, _| 0.176, 0.012).with(&rod(at(1.080, 0.140, 0.290), at(1.120, 0.172, 0.280), 0.012)), Finish::Copper, 0.3, "frame shell");
    b.rides("foot peg ~", peg(at(1.120, 0.180, 0.252), 0.082, 0.0115), Finish::Black, 0.3, "frame shell");
    b.rides("foot pedal ~", cable(&[at(1.090, 0.182, 0.240), at(1.020, 0.198, 0.222), at(0.960, 0.202, 0.236)], 0.0060).with(&peg(at(0.960, 0.202, 0.236), 0.036, 0.0072)), Finish::Black, 0.2, "frame shell");
    b.rides("side stand", rod(at(0.900, 0.110, 0.092), at(1.090, 0.150, 0.098), 0.0095), Finish::Black, 0.7, "frame shell");
}

fn band(b: &mut Bench) {
    let skin = loft(BAND, 320, 190);
    let window: Vec<Vec2> = [[0.735, 0.936], [0.700, 0.956], [0.600, 0.976], [0.480, 0.994], [0.360, 0.992], [0.220, 0.978], [0.090, 0.950], [-0.016, 0.918], [-0.026, 0.860], [-0.004, 0.778], [0.050, 0.744], [0.115, 0.730], [0.236, 0.744], [0.262, 0.690], [0.600, 0.680], [0.606, 0.774]].iter().map(|q| Vec2::from(*q)).collect();
    // the loop round the bars is open to both sides and below
    let cut = |p: Vec3| polygon(seen(p), &window, 0.007).clamp(-0.02, 0.02);
    let lamp = |p: Vec3, more: f32| {
        let (u, h) = (-p.z, p.y);
        if u > -0.020 { 0.02 } else { ((p.x.abs() - 0.078 + 0.30 * (h - 0.80).abs()).max(0.730 - h).max(h - 0.904) - more).clamp(-0.02, 0.02) }
    };
    b.sheet("band", outward(skin.clone().drop(cut).drop(|p| lamp(p, 0.0)).thick(0.0035)), Finish::Paint, 3.5, 5.2, &carbon());
    b.rides("band lamp glass", outward(skin.clone().offset(-0.001).keep(|p| lamp(p, 0.001)).thick(0.0028)), Finish::LampGlass, 0.5, "band");
    b.rides("band lamp line", outward(skin.clone().offset(-0.004).keep(|p| lamp(p, -0.003).max(-lamp(p, -0.011))).thick(0.003)), Finish::White, 0.05, "band");
    b.rides("band spine", loft(&[[0.210, 0.0, 0.985, 0.020, 0.010, 0.012, 4.0], [0.225, 0.0, 0.986, 0.050, 0.020, 0.026, 4.0], [0.450, 0.0, 0.998, 0.056, 0.024, 0.034, 4.0], [0.680, 0.0, 0.972, 0.060, 0.024, 0.046, 4.0], [0.800, 0.0, 0.900, 0.060, 0.030, 0.050, 4.0], [0.815, 0.0, 0.890, 0.020, 0.010, 0.012, 4.0]], 60, 48), Finish::Black, 0.8, "band");
    let look = at(-1.0, 0.0, 0.12).normalize();
    b.rides("band lamp shell", boxed(at(-0.066, 0.0, 0.810), [0.066, 0.076, 0.012], 0.010), Finish::Black, 0.3, "band");
    let (mut rings, mut eyes) = (Mesh::default(), Mesh::default());
    for (h, u) in [(0.862f32, -0.082f32), (0.812, -0.098), (0.762, -0.108)] {
        let c = at(u, 0.0, h);
        rings.add(&turned(c, look, &[[-0.020, 0.024], [0.006, 0.025], [0.010, 0.023], [0.008, 0.020], [-0.004, 0.018]], 48));
        eyes.add(&turned(c, look, &[[-0.004, 0.0], [-0.004, 0.019], [0.004, 0.017], [0.012, 0.010], [0.014, 0.0]], 48));
    }
    b.rides("band lamp rings", rings, Finish::Chrome, 0.2, "band");
    b.rides("band lamp eyes", eyes, Finish::LampGlass, 0.1, "band");
    b.rides("band blinkers ~", stripe(&[[-0.110, 0.708], [-0.060, 0.694], [0.020, 0.690], [0.070, 0.700]], 0.0075, |u, _| 0.112 + 0.10 * ease(-0.12, 0.06, u) * 0.14), Finish::Amber, 0.05, "band");
    // hide: the seat, and a strip of it along the top to the lamp
    let soft = skin.clone().refine(0.008);
    let pad: Vec<Vec2> = [[1.352, 0.960], [1.312, 0.850], [1.282, 0.770], [1.200, 0.712], [1.060, 0.698], [0.975, 0.712], [0.985, 0.770], [1.010, 0.840], [1.010, 0.960]].iter().map(|q| Vec2::from(*q)).collect();
    let on = |p: Vec3| polygon(seen(p), &pad, 0.0);
    let swell = |p: Vec3| 0.013 * ease(0.0, 0.030, -on(p));
    let n = soft.normals();
    let mut puffed = soft.clone();
    for (p, n) in puffed.points.iter_mut().zip(&n) {
        *p += *n * (swell(*p) + 0.001);
    }
    b.sheet("seat", outward(puffed.keep(|p| on(p).clamp(-0.02, 0.02)).thick(0.003)), Finish::Leather, 4.0, 1.0, &plastic());
    b.bolt("seat", "band", at(1.080, 0.080, 0.800), 5.0);
    b.bolt("seat", "band", at(1.240, 0.070, 0.840), 5.0);
    b.weld("seat", "band", 0.03, 0.06, 0.8);
    let strip = |p: Vec3| (p.x.abs() - 0.036).max(-p.z - 0.395).max(-0.060 + p.z).max(0.900 - p.y).clamp(-0.02, 0.02);
    b.rides("band strip", outward(soft.clone().offset(0.0012).keep(strip).thick(0.0018)), Finish::Leather, 0.1, "band");
    let c = at(0.455, 0.0, 1.064);
    let n = at(-0.02, 0.0, 1.0).normalize();
    b.rides("dash", turned(c, n, &[[-0.010, 0.0], [-0.010, 0.058], [0.006, 0.058], [0.010, 0.054], [0.010, 0.0]], 72), Finish::Black, 0.4, "band");
    b.rides("dash ring", turned(c + n * 0.010, n, &[[0.0, 0.044], [0.003, 0.046], [0.004, 0.050], [0.0, 0.053]], 72).thick(0.0012), Finish::Copper, 0.05, "band");
    b.rides("dash face", turned(c + n * 0.0104, n, &[[0.0, 0.0], [0.0, 0.043], [0.0012, 0.042], [0.0014, 0.0]], 60), Finish::Dial, 0.05, "band");
    b.rides("tail lamp", outward(soft.offset(0.0010).keep(|p| (1.446 + p.z).max((p.y - 0.846).abs() - 0.0075).clamp(-0.02, 0.02)).thick(0.002)), Finish::RedLens, 0.05, "band");
    b.weld("band", "frame shell", 0.050, 0.05, 4.0);
    b.bolt("band", "frame shell", at(0.860, 0.130, 0.720), 20.0);
    b.bolt("band", "frame shell", at(0.700, 0.130, 0.740), 20.0);
    b.bolt("band", "frame head stay ~", at(0.200, 0.110, 0.745), 14.0);
    for (side, s) in [("left", 1.0f32), ("right", -1.0)] {
        let on = format!("handlebar {side}");
        let c = at(0.130, s * 0.215, 0.985);
        b.rides(&format!("bar camera {side}"), boxed(c, [0.040, 0.030, 0.034], 0.007).with(&rod(c - Vec3::Y * 0.02, at(0.215, s * 0.205, 0.830), 0.0070)), Finish::Black, 0.2, &on);
        b.rides(&format!("bar camera glass {side}"), boxed(c + at(0.0342, 0.0, 0.002), [0.034, 0.024, 0.0008], 0.0006), Finish::Mirror, 0.05, &on);
    }
}
