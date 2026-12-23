// SPDX-License-Identifier: MPL-2.0
//! Habotai: the same red Italian twin as `dupioni`, gone over again panel by panel. Its bronze top
//! rail runs in one line from the bars to the pegs with the tank above and the fairing below it;
//! two flat lamps under a thin beak, three hollow spokes to a wheel, one arm at the back.

use super::kit::{Cover, Fit, Guard, Tread, Tubes, Tyre, casting, chain, column, disc, hex, hexes, hollow, light_alloy, outward, pipe, plastic, pod, rim, shock, spider, sprocket, pitch_r, tube_steel};
use super::dupioni::{HEAD, PITCH, PIVOT, engine, front_end};
use super::moto::{calliper, cast, panel, peg};
use super::{Cycle, Stand, Ways};
use crate::kit::{Bench, Car, Drives, Finish, Piece, Trim, at, boxed, ellipse, rod, turned};
use crate::rig::Fix;
use crate::shape::{Mesh, ease, path, polygon};
use crate::works::glide;
use bevy_math::{Vec2, Vec3};
use std::f32::consts::TAU;

const BASE: f32 = 1.41;
const FRONT: Tyre = Tyre { r: 0.300, wide: 0.120, bead: 0.2185, sag: 0.004, tread: Tread::Sport };
const REAR: Tyre = Tyre { r: 0.313, wide: 0.188, bead: 0.2185, sag: 0.005, tread: Tread::Sport };

pub const CYCLE: Cycle = Cycle {
    car: Car {
        name: "habotai",
        trim: Trim { paint: [0.60, 0.008, 0.008], second: [0.40, 0.31, 0.19], metal: 0.0, seats: [0.02; 3], carpet: [0.02; 3] },
        weighs: 204.0,
        drives: Drives { low: true, top_speed: 71.0, to_sixty: 3.2, grip: 1.15, front_drive: 0.0, redline_rpm: 10_000.0, drag_area: 0.33, spring: 24_000.0 },
        make,
    },
    fit: Fit {
        seat: Vec3::new(0.0, 0.790, -1.090),
        grip: Vec3::new(0.269, 0.885, -0.332),
        peg: Vec3::new(0.200, 0.400, -1.090),
        head: Vec3::new(0.0, 0.86, -0.294_92),
        up: Vec3::new(0.0, 0.909_961, -0.414_693),
        cranks: None,
        springs: [0.127, 0.130],
    },
    ways: Ways { stand: Stand::Side, dirt: false, turns: None, fixed: false },
};

/// How far out the fairing stands beside a place: drawn in at the bottom and behind, hollow under
/// its upper edge, with a soft edge running back from the lamps and a scoop low in front.
fn flank(u: f32, h: f32) -> f32 {
    let w = glide(&[[0.12, 0.060], [0.15, 0.108], [0.20, 0.146], [0.28, 0.170], [0.42, 0.194], [0.56, 0.214], [0.66, 0.224], [0.72, 0.216], [0.80, 0.190]], h);
    let ridge = 0.665 - 0.26 * (u - 0.30);
    let crease = 0.011 * ease(0.050, 0.0, (h - ridge).max(0.0)) * ease(0.120, 0.0, (ridge - h).max(0.0)) * ease(0.26, 0.40, u) * ease(0.88, 0.76, u);
    let low = 0.016 * ease(0.60, 0.37, u) * ease(0.245, 0.262, h) * ease(0.345, 0.328, h);
    w * (1.0 - 0.15 * ease(0.46, 0.06, u)) - 0.034 * ease(0.74, 1.0, u) + crease - low
}

/// The cowl: rows from the chin up to the foot of the screen, each from its rear edge on the left
/// to the middle.
fn cowl() -> Cover {
    Cover::both(&[
        &[[0.205, 0.180, 0.676], [0.110, 0.148, 0.684], [0.022, 0.088, 0.690], [0.000, 0.0, 0.690]],
        &[[0.190, 0.196, 0.722], [0.076, 0.170, 0.726], [-0.016, 0.106, 0.730], [-0.034, 0.0, 0.730]],
        &[[0.088, 0.182, 0.782], [0.044, 0.164, 0.794], [-0.010, 0.106, 0.804], [-0.026, 0.0, 0.806]],
        &[[0.086, 0.178, 0.846], [0.054, 0.162, 0.856], [0.020, 0.102, 0.864], [0.008, 0.0, 0.866]],
        &[[0.142, 0.174, 0.916], [0.108, 0.160, 0.916], [0.056, 0.100, 0.903], [0.044, 0.0, 0.898]],
        &[[0.300, 0.164, 0.990], [0.212, 0.150, 0.972], [0.088, 0.090, 0.930], [0.062, 0.0, 0.918]],
        &[[0.385, 0.150, 1.050], [0.262, 0.138, 1.022], [0.106, 0.080, 0.950], [0.071, 0.0, 0.928]],
    ], [0.34, 0.46], at(0.260, 0.0, 0.840))
}

fn make() -> (Vec<Piece>, Vec<Fix>) {
    let mut b = Bench::default();
    let x = Vec3::X;
    let (front, rear) = (at(0.0, 0.0, FRONT.hub()), at(BASE, 0.0, REAR.hub()));
    let pivot = at(PIVOT[0], 0.0, PIVOT[1]);
    // the ladder
    let mut t = Tubes::new(Finish::Second, tube_steel());
    t.put(&mut b, "head tube", &[HEAD.axis(0.770), HEAD.axis(0.905)], 0.0330, 3.0);
    t.put(&mut b, "frame rail ~", &[at(0.322, 0.030, 0.876), at(0.420, 0.108, 0.846), at(0.600, 0.150, 0.738), at(0.780, 0.156, 0.622), at(0.975, 0.146, 0.500)], 0.0145, 1.8);
    t.put(&mut b, "frame lower rail ~", &[at(0.290, 0.030, 0.775), at(0.400, 0.092, 0.690), at(0.660, 0.132, 0.520)], 0.0125, 1.6);
    t.put(&mut b, "frame rung ~", &[at(0.400, 0.092, 0.690), at(0.500, 0.128, 0.798)], 0.0110, 1.5);
    t.put(&mut b, "frame rung two ~", &[at(0.500, 0.128, 0.798), at(0.530, 0.112, 0.605)], 0.0110, 1.5);
    t.put(&mut b, "frame rung three ~", &[at(0.530, 0.112, 0.605), at(0.670, 0.151, 0.693)], 0.0110, 1.5);
    t.put(&mut b, "frame rung four ~", &[at(0.670, 0.151, 0.693), at(0.660, 0.132, 0.520)], 0.0110, 1.5);
    t.put(&mut b, "frame post ~", &[at(0.990, 0.138, 0.704), at(0.965, 0.140, 0.500), at(0.950, 0.138, 0.376)], 0.0140, 1.8);
    t.put(&mut b, "frame stay ~", &[at(0.800, 0.153, 0.609), at(0.985, 0.142, 0.690)], 0.0115, 1.5);
    t.put(&mut b, "frame cross tube", &[at(0.982, -0.136, 0.640), at(0.982, 0.136, 0.640)], 0.0130, 1.8);
    t.put(&mut b, "frame front cross tube", &[at(0.470, -0.094, 0.760), at(0.470, 0.094, 0.760)], 0.0110, 1.5);
    t.braze(&mut b, 26.0);
    let mut s = Tubes::new(Finish::Second, tube_steel());
    s.put(&mut b, "seat frame ~", &[at(0.990, 0.130, 0.690), at(1.15, 0.090, 0.735), at(1.440, 0.060, 0.862)], 0.0100, 1.5);
    s.put(&mut b, "seat stay ~", &[at(0.968, 0.138, 0.545), at(1.200, 0.084, 0.752)], 0.0095, 1.5);
    s.braze(&mut b, 9.0);
    b.weld("seat frame ~", "frame post ~", 0.05, 0.02, 9.0);
    b.weld("seat stay ~", "frame post ~", 0.05, 0.02, 9.0);
    b.stage = 1;
    engine(&mut b);
    b.stage = 2;
    // one arm, on the left, cast round the wheel; the hub turns in its eye
    let mut a = Tubes::new(Finish::Silver, light_alloy());
    a.shaped(&mut b, "swing arm", &[pivot + at(0.0, 0.020, 0.0), at(1.02, 0.060, 0.412), at(1.115, 0.110, 0.402), at(1.240, 0.130, 0.360), rear + at(-0.045, 0.130, 0.010)], [0.026, 0.066], 4.0);
    a.put(&mut b, "swing arm cross tube", &[pivot - x * 0.115, pivot + x * 0.115], 0.034, 4.5);
    a.braze(&mut b, 40.0);
    b.weld("swing arm", "swing arm cross tube", 0.10, 0.02, 14.0);
    b.rides("swing arm eye", turned(rear + x * 0.102, x, &[[0.0, 0.050], [0.0, 0.072], [0.004, 0.076], [0.046, 0.076], [0.050, 0.072], [0.050, 0.050]], 56).with(&casting(&[[1.345, 0.390], [1.410, 0.408], [1.500, 0.385], [1.512, 0.300], [1.440, 0.224], [1.345, 0.250]], 0.110, 0.146, 0.008, 0.0)), Finish::Silver, 1.4, "swing arm");
    b.lump("swing arm axle", rod(pivot - x * 0.150, pivot + x * 0.150, 0.0110).with(&hex(pivot + x * 0.150, x, 0.013)).with(&hex(pivot - x * 0.150, -x, 0.013)), Finish::Steel, 0.8, "swing arm axle");
    b.bolt("swing arm cross tube", "swing arm axle", pivot + x * 0.100, 55.0);
    b.bolt("frame post ~", "swing arm axle", pivot + x * 0.138, 55.0);
    let (low, top) = (at(1.010, 0.0, 0.330), at(0.885, 0.0, 0.625));
    shock(&mut b, "shock", low, top, 0.036, 0.0055, 7.5, Finish::Gold, 3.6);
    b.lump("shock rocker", casting(&[[0.835, 0.640], [0.905, 0.655], [0.990, 0.625], [0.980, 0.600], [0.890, 0.600]], -0.022, 0.022, 0.005, 0.0), Finish::Silver, 0.8, "shock");
    b.lump("shock pushrod", rod(at(0.975, 0.052, 0.612), at(1.055, 0.052, 0.452), 0.0065), Finish::Steel, 0.3, "shock");
    b.bolt_once("frame cross tube", "shock rocker", at(0.970, 0.02, 0.632), 22.0);
    b.bolt_once("swing arm cross tube", "shock damper", at(0.990, 0.0, 0.365), 30.0);
    b.stage = 3;
    let guard = Guard { hub: front, from: 62.0, to: 146.0, rows: &[[62.0, 0.334, 0.034, 0.324], [69.0, 0.330, 0.062, 0.290], [77.0, 0.328, 0.075, 0.165], [90.0, 0.328, 0.077, 0.110], [101.0, 0.328, 0.077, 0.190], [114.0, 0.328, 0.074, 0.264], [146.0, 0.330, 0.056, 0.304]], crown: 0.026 };
    front_end(&mut b, front, &guard);
    b.stage = 4;
    wheels(&mut b, front, rear);
    b.stage = 5;
    exhaust(&mut b);
    body(&mut b);
    b.done()
}

fn wheels(b: &mut Bench, front: Vec3, rear: Vec3) {
    let x = Vec3::X;
    let g = "front wheel";
    b.lump("front tyre", FRONT.mesh().moved(front), Finish::Tyre, 4.4, g);
    let star = |half: f32, deep: f32| rim(FRONT.bead, half, 0.022).with(&cast(3, [0.040, 0.050], FRONT.bead - 0.016, [0.034, 0.024], deep, 0.08));
    b.lump("front wheel casting", star(0.0455, 0.0125).moved(front), Finish::Second, 4.0, g);
    for s in [1.0f32, -1.0] {
        let side = if s > 0.0 { "left" } else { "right" };
        b.lump(&format!("front wheel disc {side}"), disc(0.160, 0.127, 0.005, true).moved(front + x * (s * 0.066)), Finish::Steel, 1.1, g);
        let buttons: Vec<Vec3> = (0..9).map(|i| { let (p, q) = (i as f32 / 9.0 * TAU).sin_cos(); front + Vec3::new(s * 0.063, 0.1265 * q, 0.1265 * p) }).collect();
        let bell = Mesh::grid(40, 180, |a, t| { let (p, q) = (t * TAU).sin_cos(); let r = 0.050 + 0.076 * a; Vec3::new(s * (0.066 + 0.010 * ease(0.074, 0.056, r)), r * q, r * p) }).weld(1e-6)
            .drop(|p| (0..9).map(|i| { let (a, b) = ((i as f32 + 0.5) / 9.0 * TAU).sin_cos(); 0.0150 - (p.z - 0.095 * a).hypot(p.y - 0.095 * b) }).fold(f32::MIN, f32::max).clamp(-0.02, 0.02) * -1.0);
        b.inner(&format!("front wheel disc bell {side}"), outward(bell.thick(0.0050)).moved(front), Finish::Gold, 0.4, g);
        b.inner(&format!("front wheel disc buttons {side}"), buttons.iter().fold(Mesh::default(), |m, p| m.with(&turned(*p - x * (s * 0.002), x * s, &[[0.0, 0.0], [0.0, 0.0086], [0.0090, 0.0086], [0.0100, 0.0070], [0.0100, 0.0036], [0.0085, 0.0]], 20))), Finish::Steel, 0.1, g);
        let c = Vec3::new(s * 0.066, 0.058, -0.128);
        let on = format!("fork slider {side}");
        calliper(b, &format!("front brake {side}"), front + c, c - x * c.x, 0.052, 2, Finish::Gold, &on);
    }
    b.inner("front axle", rod(front - x * 0.128, front + x * 0.128, 0.0125).with(&hex(front + x * 0.128, x, 0.014)).with(&hex(front - x * 0.128, -x, 0.014)), Finish::Steel, 0.7, g);
    let g = "rear wheel";
    b.lump("rear tyre", REAR.mesh().moved(rear), Finish::Tyre, 6.2, g);
    b.lump("rear wheel casting", rim(REAR.bead, 0.0720, 0.024).with(&cast(3, [0.060, 0.072], REAR.bead - 0.018, [0.044, 0.031], 0.0210, 0.22)).moved(rear), Finish::Second, 5.4, g);
    b.lump("rear wheel nut", hex(rear - x * 0.068, -x, 0.026).with(&rod(rear - x * 0.066, rear + x * 0.170, 0.024)), Finish::Steel, 1.3, g);
    b.inner("rear wheel disc", disc(0.110, 0.070, 0.005, true).with(&spider(0.040, 0.074, 0.005, 5, 0.012)).moved(rear + x * 0.092), Finish::Steel, 1.1, g);
    calliper(b, "rear brake", rear + x * 0.092 + at(0.030, 0.0, -0.098), at(0.030, 0.0, -0.098), 0.032, 1, Finish::Second, "swing arm");
    let line = 0.162;
    b.lump("rear sprocket", sprocket(36, PITCH, 0.050, 0.006, 6).with(&spider(0.030, 0.062, 0.010, 6, 0.012)).moved(rear + x * line), Finish::Steel, 1.0, g);
    let gear = at(0.862, line, 0.402);
    b.inner("engine sprocket", sprocket(15, PITCH, 0.0, 0.006, 0).moved(gear).with(&rod(gear - x * 0.06, gear + x * 0.006, 0.014)), Finish::Steel, 0.4, "engine");
    b.inner("chain", chain(&[[BASE, rear.y, pitch_r(36, PITCH)], [-gear.z, gear.y, pitch_r(15, PITCH)]], line, PITCH, 0.0078), Finish::Steel, 1.7, g);
    b.bolt_once("swing arm", "rear wheel casting", rear + at(-0.045, 0.110, 0.012), 90.0);
    b.bolt_once("swing arm", "rear wheel casting", rear + at(-0.050, 0.120, -0.030), 90.0);
    let hugger = Guard { hub: rear, from: 22.0, to: 112.0, rows: &[[22.0, 0.336, 0.098, 0.300], [50.0, 0.332, 0.105, 0.285], [85.0, 0.332, 0.104, 0.292], [112.0, 0.336, 0.080, 0.322]], crown: 0.040 };
    b.sheet("rear mudguard", hugger.mesh().thick(0.0025), Finish::Black, 2.5, 0.7, &plastic());
    b.bolt_once("rear mudguard", "swing arm", at(1.130, 0.105, 0.450), 2.0);
    b.bolt_once("rear mudguard", "swing arm", at(1.180, 0.112, 0.480), 2.0);
}

/// Two header pipes meet under the engine, part again and climb to two silencers under the seat.
fn exhaust(b: &mut Bench) {
    let steel = tube_steel();
    b.sheet("exhaust front pipe", pipe(&[at(0.420, 0.0, 0.355), at(0.415, 0.0, 0.270), at(0.470, 0.010, 0.190), at(0.620, 0.025, 0.170), at(0.860, 0.020, 0.170), at(0.985, 0.0, 0.200)], 0.0225), Finish::Steel, 1.2, 1.7, &steel);
    b.sheet("exhaust rear pipe", pipe(&[at(0.835, 0.0, 0.630), at(0.905, -0.030, 0.580), at(0.900, -0.118, 0.480), at(0.985, -0.110, 0.330), at(1.000, -0.030, 0.215)], 0.0215), Finish::Steel, 1.2, 1.5, &steel);
    b.lump("exhaust collector", casting(&[[0.960, 0.165], [0.955, 0.235], [1.020, 0.262], [1.062, 0.250], [1.060, 0.190], [1.020, 0.160]], -0.105, 0.105, 0.022, 0.0), Finish::Steel, 1.8, "exhaust collector");
    let up = [at(1.040, 0.085, 0.215), at(1.074, 0.120, 0.300), at(1.040, 0.150, 0.420), at(1.010, 0.156, 0.530), at(1.052, 0.142, 0.625), at(1.160, 0.112, 0.664), at(1.300, 0.100, 0.702)];
    b.sheet("exhaust riser ~", pipe(&up, 0.0230), Finish::Steel, 1.2, 1.5, &steel);
    let (a, z) = (at(1.262, 0.098, 0.690), at(1.672, 0.094, 0.812));
    let d = (z - a).normalize();
    let l = a.distance(z);
    let o = |k: f32| [0.050 * k, 0.058 * k, 2.4];
    b.lump("silencer ~", column(a, d, Vec3::X, &[[0.0, 0.0], [0.004, 0.50], [0.030, 0.90], [0.034, 1.0], [l - 0.034, 1.0], [l - 0.030, 0.94], [l - 0.004, 0.66], [l, 0.56]], [0.024, 0.024, 2.0], o(1.0)), Finish::Brushed, 2.4, "silencer ~");
    let band = |s: f32| column(a + d * s, d, Vec3::X, &[[-0.001, 0.0], [0.0, 1.0], [0.018, 1.0], [0.019, 0.0]], o(1.0), o(1.025));
    b.inner("silencer bands ~", band(0.036).with(&band(l - 0.054)), Finish::Alloy, 0.2, "silencer ~");
    b.inner("silencer tip ~", hollow(&[z - d * 0.012, z + d * 0.012, z + d * 0.040], 0.0260), Finish::Chrome, 0.2, "silencer ~");
    b.bolt_once("exhaust front pipe", "engine front head", at(0.420, 0.0, 0.350), 9.0);
    b.bolt_once("exhaust rear pipe", "engine rear head", at(0.835, 0.0, 0.625), 9.0);
    b.bolt_once("exhaust front pipe", "exhaust collector", at(0.980, 0.0, 0.200), 9.0);
    b.bolt_once("exhaust rear pipe", "exhaust collector", at(1.000, -0.030, 0.215), 9.0);
    b.bolt("exhaust riser ~", "exhaust collector", up[0], 9.0);
    b.bolt("exhaust riser ~", "silencer ~", a, 9.0);
    b.bolt("seat frame ~", "silencer ~", at(1.42, 0.075, 0.790), 9.0);
    b.rides("exhaust guard", panel(&[[1.000, 0.390], [0.982, 0.440], [0.985, 0.590], [1.010, 0.622], [1.066, 0.624], [1.090, 0.590], [1.086, 0.440], [1.060, 0.390]], |u, h| 0.184 - 0.010 * ease(0.03, 0.0, (u - 0.982).min(1.090 - u).min(h - 0.390).min(0.624 - h).max(0.0)), 0.0022).mirrored().with(&hexes(&[at(1.035, -0.186, 0.560), at(1.035, -0.186, 0.430)], -Vec3::X, 0.0075)), Finish::Brushed, 0.3, "exhaust riser right");
    b.rides("exhaust springs", [at(0.955, -0.045, 0.240), at(0.955, 0.045, 0.205)].iter().fold(Mesh::default(), |m, p| m.with(&crate::kit::coil(*p, *p + at(0.045, 0.0, 0.012), 0.0045, 0.0011, 9.0))), Finish::Steel, 0.02, "exhaust front pipe");
}

fn body(b: &mut Bench) {
    let x = Vec3::X;
    let shell = plastic();
    // fairing sides, with the big vent and the slot under it
    let side = panel(&[[0.112, 0.696], [0.158, 0.758], [0.300, 0.782], [0.440, 0.772], [0.560, 0.728], [0.720, 0.628], [0.880, 0.524], [0.862, 0.470], [0.800, 0.420], [0.800, 0.350], [0.850, 0.300], [0.990, 0.262], [0.990, 0.222], [0.940, 0.196], [0.660, 0.158], [0.362, 0.134], [0.342, 0.3185], [0.280, 0.489], [0.180, 0.625]], flank, 0.0025);
    let vent = [Vec2::new(0.388, 0.668), Vec2::new(0.512, 0.676), Vec2::new(0.514, 0.552), Vec2::new(0.496, 0.552)];
    let slot = [Vec2::new(0.712, 0.592), Vec2::new(0.728, 0.598), Vec2::new(0.790, 0.500), Vec2::new(0.776, 0.496)];
    let side = side.drop(|p| polygon(Vec2::new(-p.z, p.y), &vent, 0.010)).drop(|p| polygon(Vec2::new(-p.z, p.y), &slot, 0.004));
    b.sheet("fairing side ~", side, Finish::Paint, 2.5, 1.7, &shell);
    b.rides("fairing duct ~", panel(&[[0.545, 0.530], [0.545, 0.700], [0.365, 0.692], [0.470, 0.530]], |u, h| flank(u, h) - 0.012 - 0.080 * ease(0.60, 0.42, u), 0.002), Finish::Black, 0.15, "fairing side ~");
    let dark = panel(&[[0.270, 0.772], [0.330, 0.850], [0.420, 0.836], [0.540, 0.758], [0.560, 0.722], [0.440, 0.764]], |u, h| 0.196 - 0.55 * (h - 0.760).max(0.0) - 0.05 * ease(0.40, 0.27, u), 0.002);
    b.rides("fairing cheek ~", dark, Finish::Black, 0.15, "fairing side ~");
    // the seam between upper and lower half, and the hem of the scoop
    b.rides("fairing seam ~", panel(&[[0.292, 0.468], [0.294, 0.472], [0.560, 0.412], [0.800, 0.372], [0.800, 0.3685], [0.560, 0.408]], |u, h| flank(u, h) + 0.0003, 0.0006), Finish::Under, 0.01, "fairing side ~");
    let screws = [[0.170, 0.700], [0.470, 0.738], [0.330, 0.448], [0.560, 0.424], [0.780, 0.560], [0.780, 0.385], [0.930, 0.236], [0.400, 0.165], [0.660, 0.176]];
    b.rides("fairing screws ~", screws.iter().fold(Mesh::default(), |m, p| m.with(&turned(at(p[0], flank(p[0], p[1]), p[1]), x, &[[0.0, 0.0], [0.0, 0.0075], [0.0022, 0.0062], [0.0026, 0.0]], 18))), Finish::Steel, 0.02, "fairing side ~");
    b.bolt("fairing side ~", "frame lower rail ~", at(0.530, 0.165, 0.625), 2.5);
    b.bolt("fairing side ~", "engine crankcase", at(0.760, 0.135, 0.330), 2.5);
    b.bolt("fairing side ~", "radiator", at(0.370, 0.170, 0.600), 2.5);
    // the two halves meet in a pan under the motor, open behind for the pipe
    let pan = Mesh::grid(40, 24, |a, v| { let u = 0.376 + 0.540 * a; let low = glide(&[[0.36, 0.136], [0.66, 0.160], [0.94, 0.198]], u); let y = (2.0 * v - 1.0) * (flank(u, low) - 0.004); at(u, y, low - 0.026 * (1.0 - (y / 0.1).powi(2)).max(0.0)) });
    b.sheet("fairing pan", outward(pan.thick(0.0025)), Finish::Paint, 2.5, 0.8, &shell);
    b.weld("fairing pan", "fairing side ~", 0.035, 0.06, 0.6);
    // cowl: a thin beak, with two flat lamps let into it side by side
    let c = cowl();
    let lamp = |p: Vec3| {
        let v = [Vec2::new(0.020, 0.752), Vec2::new(0.020, 0.800), Vec2::new(0.110, 0.811), Vec2::new(0.156, 0.811), Vec2::new(0.163, 0.790), Vec2::new(0.104, 0.752)];
        polygon(Vec2::new(p.x.abs(), p.y), &v, 0.008).min(if p.z < -0.11 { -0.02 } else { 1.0 })
    };
    let skin = |lift: f32| Mesh::grid(110, 170, |a, t| { let (a, t) = (6.0 * a, 6.0 * t); c.p(a, t) + c.out(a, t) * lift });
    b.sheet("cowl", outward(skin(0.0).drop(lamp).thick(0.0025)), Finish::Paint, 2.5, 1.9, &shell);
    b.rides("cowl lamp rim", outward(skin(-0.0045).drop(lamp).keep(|p| lamp(p) - 0.0075).thick(0.0030)), Finish::Black, 0.1, "cowl");
    b.rides("cowl lamp glass", outward(skin(-0.0020).keep(|p| lamp(p) - 0.0015).thick(0.0030)), Finish::LampGlass, 0.5, "cowl");
    let mut bowls = Mesh::default();
    let mut box_ = Mesh::default();
    for s in [1.0f32, -1.0] {
        // an oblong mirror to each lamp, deepest at its bulb
        let q = at(0.016, 0.0, 0.776);
        let bowl = Mesh::grid(24, 40, |a, t| {
            let (y, h) = (0.016 + 0.146 * t, 0.750 + 0.054 * a);
            let (dy, dh) = ((y - 0.082) / 0.074, (h - q.y) / 0.029);
            let back = 0.052 * (1.0 - (dy * dy).min(1.0)) * (1.0 - (dh * dh).min(1.0)).sqrt();
            at(0.004 + 0.010 * t + 0.058 * t * t + back, s * y, h)
        });
        bowls.add(&outward(bowl.thick(0.0012))).add(&turned(at(0.060, s * 0.082, 0.776), at(-1.0, 0.0, 0.0), &[[-0.012, 0.0], [-0.012, 0.0110], [0.012, 0.0110], [0.018, 0.0070], [0.030, 0.0060], [0.032, 0.0]], 24));
        box_.add(&boxed(at(0.112, s * 0.088, 0.776), [0.070, 0.032, 0.030], 0.010));
    }
    b.rides("cowl lamp bowls", bowls, Finish::Chrome, 0.4, "cowl");
    b.rides("cowl lamp box", box_, Finish::Black, 1.0, "cowl");
    // turn lamps on the lower edge at the sides
    b.rides("cowl blinker ~", pod(&[[0.150, 0.212, 0.726, 0.006, 0.008, 0.008, 2.0], [0.158, 0.222, 0.727, 0.018, 0.018, 0.018, 2.6], [0.196, 0.228, 0.730, 0.022, 0.020, 0.020, 3.0], [0.200, 0.228, 0.730, 0.014, 0.014, 0.014, 2.6]], 16, 32), Finish::Amber, 0.05, "cowl");
    b.rides("cowl air intake", boxed(at(0.090, 0.0, 0.706), [0.066, 0.009, 0.040], 0.006), Finish::Black, 0.1, "cowl");
    // the screen stands on the upper edge and leans far back
    let glass = Cover::both(&[
        &[[0.387, 0.149, 1.048], [0.263, 0.137, 1.020], [0.107, 0.079, 0.948], [0.072, 0.0, 0.926]],
        &[[0.392, 0.137, 1.070], [0.305, 0.121, 1.066], [0.195, 0.071, 1.038], [0.172, 0.0, 1.032]],
        &[[0.398, 0.120, 1.086], [0.346, 0.104, 1.104], [0.288, 0.060, 1.118], [0.276, 0.0, 1.122]],
    ], [0.5, 0.6], at(0.330, 0.0, 0.980));
    b.sheet("windscreen", glass.all([40, 90], -0.0025, 0.0025), Finish::Glass, 2.5, 0.5, &shell);
    b.rides("windscreen edge", glass.part([1.955, 2.0], [0.0, 6.0], [3, 90], -0.0032, 0.0040), Finish::Black, 0.03, "windscreen");
    let studs = [0.7f32, 1.6, 2.4, 3.6, 4.4, 5.3].iter().fold(Mesh::default(), |m, t| m.with(&turned(glass.p(0.07, *t), glass.out(0.07, *t), &[[0.0, 0.0], [0.0, 0.0062], [0.0020, 0.0052], [0.0026, 0.0]], 18)));
    b.rides("windscreen studs", studs, Finish::Black, 0.02, "windscreen");
    b.weld("windscreen", "cowl", 0.05, 0.05, 0.4);
    b.weld("cowl", "fairing side ~", 0.07, 0.06, 0.8);
    let mut stay = Tubes::new(Finish::Black, tube_steel());
    stay.put(b, "cowl stay ~", &[at(0.275, 0.022, 0.845), at(0.215, 0.060, 0.900), at(0.180, 0.160, 0.915)], 0.0060, 1.2);
    b.bolt("cowl stay ~", "head tube", at(0.285, 0.026, 0.845), 8.0);
    b.bolt("cowl stay ~", "cowl", at(0.176, 0.176, 0.918), 3.0);
    // clocks
    let look = at(0.75, 0.0, 0.66).normalize();
    let mut faces = Mesh::default();
    let mut cans = Mesh::default();
    let mut rings = Mesh::default();
    for (y, r) in [(0.004f32, 0.040f32), (0.088, 0.036), (-0.076, 0.030)] {
        let c = at(0.208, y, 0.935);
        cans.add(&turned(c, -look, &[[0.0, r], [0.034, 0.96 * r], [0.042, 0.8 * r], [0.042, 0.0]], 48));
        rings.add(&turned(c, look, &[[-0.004, 1.02 * r], [0.002, 1.06 * r], [0.005, 1.02 * r], [0.004, 0.94 * r], [0.0, 0.94 * r]], 48));
        faces.add(&turned(c, look, &[[-0.002, 0.95 * r], [0.0, 0.94 * r], [0.0002, 0.0]], 48));
    }
    b.rides("clock cans", cans, Finish::Black, 0.8, "cowl stay left");
    b.rides("clock rings", rings, Finish::Black, 0.05, "cowl stay left");
    b.rides("clock faces", faces, Finish::Dial, 0.05, "cowl stay left");
    // mirrors, each with a turn lamp in its shell
    let paddle = |u0: f32, k: f32| pod(&[[u0, 0.262, 1.032, 0.006, 0.006, 0.006, 2.0], [u0 + 0.012, 0.262, 1.034, 0.044 * k, 0.026 * k, 0.026 * k, 2.4], [u0 + 0.042, 0.264, 1.040, 0.068 * k, 0.039 * k, 0.040 * k, 2.6], [u0 + 0.074, 0.266, 1.046, 0.074 * k, 0.043 * k, 0.044 * k, 2.8]], 40, 64);
    b.rides("mirror arm ~", Mesh::sweep(&path(&[at(0.225, 0.146, 0.988), at(0.205, 0.180, 1.010), at(0.196, 0.226, 1.030)], 0.006), &ellipse(0.010, 0.022, 20), true, false, |_| Vec3::Y, |_| 1.0), Finish::Paint, 0.12, "cowl");
    b.rides("mirror shell ~", paddle(0.150, 1.0), Finish::Paint, 0.25, "cowl");
    b.rides("mirror glass ~", pod(&[[0.2244, 0.266, 1.046, 0.068, 0.038, 0.039, 2.8], [0.2262, 0.266, 1.046, 0.067, 0.037, 0.038, 2.8]], 4, 64), Finish::Mirror, 0.05, "cowl");
    // tank
    let tank = pod(&[[0.402, 0.0, 0.850, 0.012, 0.014, 0.014, 2.0], [0.410, 0.0, 0.850, 0.060, 0.046, 0.034, 2.4], [0.436, 0.0, 0.846, 0.100, 0.066, 0.042, 2.5], [0.480, 0.0, 0.838, 0.130, 0.092, 0.046, 2.6], [0.560, 0.0, 0.822, 0.150, 0.130, 0.044, 2.7], [0.640, 0.0, 0.812, 0.158, 0.153, 0.040, 2.8], [0.760, 0.0, 0.808, 0.148, 0.160, 0.036, 2.8], [0.860, 0.0, 0.808, 0.118, 0.152, 0.034, 2.8], [0.920, 0.0, 0.808, 0.098, 0.128, 0.034, 2.7], [0.948, 0.0, 0.806, 0.086, 0.104, 0.032, 3.0], [0.966, 0.0, 0.802, 0.070, 0.058, 0.028, 2.8], [0.974, 0.0, 0.798, 0.040, 0.020, 0.018, 2.4], [0.976, 0.0, 0.796, 0.010, 0.006, 0.006, 2.0]], 130, 110)
        .map(|p| {
            // pressed in for the knees, under an edge that dies out towards the front
            let u = -p.z;
            let top = 0.930 - 0.30 * (0.70 - u).max(0.0);
            let k = ease(0.540, 0.740, u) * ease(0.965, 0.850, u) * ease(top, top - 0.055, p.y) * ease(0.776, 0.800, p.y);
            Vec3::new(p.x * (1.0 - 0.15 * k), p.y, p.z)
        });
    b.sheet("tank", tank, Finish::Paint, 1.0, 16.5, &crate::kit::metal(1.9e8, 3.2e8, 0.35));
    b.rides("tank cap", turned(at(0.640, 0.0, 0.9625), at(-0.06, 0.0, 1.0), &[[0.0, 0.0], [0.0, 0.050], [0.004, 0.049], [0.006, 0.040], [0.006, 0.030], [0.008, 0.028], [0.008, 0.0]], 48).with(&hexes(&(0..6).map(|i| { let (s, c) = (i as f32 / 6.0 * TAU).sin_cos(); at(0.640 + 0.043 * s, 0.043 * c, 0.9680 + 0.0026 * s) }).collect::<Vec<_>>(), Vec3::Y, 0.0025)), Finish::Silver, 0.3, "tank");
    b.bolt("tank", "frame rail ~", at(0.520, 0.132, 0.784), 8.0);
    b.bolt_once("tank", "tail", at(0.950, 0.0, 0.770), 8.0);
    // tail: from two pointed cheeks under the tank, past the saddle, to a sharp end over the pipes
    let t = Cover::new([
        [[0.600, 0.166, 0.768], [0.720, 0.164, 0.690], [0.850, 0.158, 0.614], [0.880, 0.146, 0.606], [0.880, 0.100, 0.606]],
        [[0.700, 0.164, 0.772], [0.800, 0.166, 0.708], [0.900, 0.158, 0.640], [0.925, 0.146, 0.632], [0.925, 0.100, 0.632]],
        [[0.960, 0.138, 0.768], [0.970, 0.160, 0.746], [0.985, 0.158, 0.690], [0.990, 0.146, 0.680], [0.990, 0.100, 0.680]],
        [[1.090, 0.120, 0.784], [1.085, 0.150, 0.768], [1.080, 0.150, 0.706], [1.080, 0.138, 0.694], [1.080, 0.100, 0.694]],
        [[1.220, 0.100, 0.830], [1.210, 0.146, 0.800], [1.200, 0.150, 0.718], [1.200, 0.140, 0.704], [1.200, 0.100, 0.704]],
        [[1.256, 0.040, 0.950], [1.290, 0.128, 0.872], [1.330, 0.148, 0.738], [1.330, 0.138, 0.722], [1.330, 0.100, 0.722]],
        [[1.420, 0.034, 0.956], [1.440, 0.114, 0.900], [1.470, 0.130, 0.802], [1.470, 0.120, 0.786], [1.470, 0.090, 0.786]],
        [[1.600, 0.030, 0.954], [1.605, 0.092, 0.926], [1.612, 0.104, 0.872], [1.612, 0.096, 0.858], [1.612, 0.070, 0.858]],
        [[1.668, 0.026, 0.930], [1.668, 0.074, 0.918], [1.664, 0.084, 0.892], [1.660, 0.076, 0.882], [1.650, 0.056, 0.882]],
    ].iter().map(|r| r.iter().map(|q| at(q[0], q[1], q[2])).collect()).collect(), [0.34, 0.34], at(1.200, 0.0, 0.760));
    // the two cheeks belong to one skin; ahead of the hump the saddle lies between them
    let tail = Mesh::grid(150, 34, |a, v| t.p(8.0 * a, 4.0 * v)).with(&Mesh::grid(150, 34, |a, v| t.p(8.0 * a, 4.0 * v)).mirrored());
    let roof = Mesh::grid(70, 12, |a, v| { let l = t.p(4.72 + 3.28 * a, 0.0); Vec3::new(l.x * (1.0 - 2.0 * v), l.y + 0.006 * (1.0 - (1.0 - 2.0 * v).powi(2)), l.z) });
    let back = Mesh::grid(8, 12, |a, v| { let l = t.p(8.0, 0.0); let m = t.p(8.0, 2.4); let p = l.lerp(m, a); Vec3::new(p.x * (1.0 - 2.0 * v), p.y, p.z) });
    let tail = tail.with(&roof).with(&back).weld(3e-4);
    b.sheet("tail", outward(tail.thick(0.0025)), Finish::Paint, 2.5, 2.2, &shell);
    b.bolt("tail", "seat frame ~", at(1.200, 0.110, 0.745), 3.0);
    b.bolt("tail", "seat frame ~", at(1.430, 0.085, 0.850), 3.0);
    b.bolt("tail", "frame post ~", at(0.988, 0.148, 0.700), 3.0);
    let pad = pod(&[[0.962, 0.0, 0.782, 0.020, 0.008, 0.012, 2.2], [0.976, 0.0, 0.780, 0.084, 0.018, 0.030, 2.8], [1.040, 0.0, 0.774, 0.128, 0.020, 0.036, 3.2], [1.110, 0.0, 0.784, 0.140, 0.024, 0.034, 3.2], [1.170, 0.0, 0.810, 0.136, 0.032, 0.040, 3.0], [1.214, 0.0, 0.856, 0.122, 0.042, 0.050, 2.7], [1.244, 0.0, 0.906, 0.098, 0.044, 0.054, 2.5], [1.264, 0.0, 0.936, 0.060, 0.028, 0.040, 2.3], [1.272, 0.0, 0.944, 0.014, 0.008, 0.012, 2.0]], 90, 72);
    b.sheet("seat", pad, Finish::Black, 4.0, 1.4, &shell);
    b.weld("seat", "tail", 0.05, 0.12, 0.8);
    b.rides("tail lamp", boxed(at(1.655, 0.0, 0.906), [0.058, 0.012, 0.017], 0.005), Finish::RedLens, 0.15, "tail");
    let plate = |m: Mesh| m.moved(at(1.640, 0.0, 0.700));
    b.rides("number plate holder", plate(boxed(Vec3::ZERO, [0.060, 0.075, 0.003], 0.002).turned(bevy_math::Quat::from_rotation_x(-0.42))).with(&Mesh::sweep(&[at(1.52, 0.0, 0.840), at(1.600, 0.0, 0.800), at(1.625, 0.0, 0.740)], &ellipse(0.045, 0.004, 14), true, false, |_| Vec3::Y, |_| 1.0)), Finish::Black, 0.3, "tail");
    super::moto::blinker(b, "rear blinker", at(1.650, 0.120, 0.752), at(1.0, 0.0, 0.0), 0.019, Finish::Black, "tail");
    b.rides("rear blinker stalk ~", rod(at(1.625, 0.040, 0.752), at(1.642, 0.122, 0.752), 0.0055), Finish::Black, 0.03, "tail");
    // pegs with their plates, pedals, stand
    let base = at(1.090, 0.142, 0.400);
    b.rides("foot peg ~", peg(base, 0.092, 0.0105).with(&casting(&[[0.955, 0.440], [0.950, 0.390], [1.075, 0.382], [1.115, 0.395], [1.105, 0.425], [1.040, 0.450]], 0.136, 0.146, 0.003, 0.0)), Finish::Silver, 0.45, "frame post ~");
    b.rides("heel plate ~", casting(&[[1.050, 0.440], [1.120, 0.436], [1.135, 0.500], [1.085, 0.545], [1.045, 0.510]], 0.140, 0.143, 0.001, 0.0), Finish::Silver, 0.10, "frame post ~");
    let pedal = |y: f32| Mesh::sweep(&path(&[at(1.075, y, 0.385), at(1.000, y * 1.06, 0.372), at(0.925, y * 1.08, 0.392)], 0.006), &ellipse(0.0045, 0.0085, 14), true, false, |_| Vec3::Y, |_| 1.0).with(&if y > 0.0 { peg(at(0.925, y * 1.05, 0.392), 0.034, 0.0070) } else { peg(at(0.925, -y * 1.05, 0.392), 0.034, 0.0070).mirrored() });
    b.rides("shift pedal", pedal(0.158), Finish::Silver, 0.2, "frame post left");
    b.rides("brake pedal", pedal(-0.158), Finish::Silver, 0.2, "frame post right");
    b.rides("side stand", rod(at(0.840, 0.085, 0.225), at(1.060, 0.145, 0.190), 0.0095).with(&boxed(at(1.062, 0.150, 0.190), [0.018, 0.004, 0.022], 0.002)), Finish::Black, 0.6, "engine crankcase");
}
