// SPDX-License-Identifier: MPL-2.0
//! Moire: a long, low road ship of our own from a few years ahead. The rider sits down between
//! the wheels behind a smoked canopy; both wheels run behind domed covers, a line of light goes
//! back along each shoulder, and a round window in the flank leaves the big V-twin in plain view.

use super::dupioni::{PITCH, motor};
use super::kit::{Cover, Fit, Guard, Head, Tread, Tubes, Tyre, cable, casting, chain, column, disc, hex, hexes, hollow, light_alloy, outward, pipe, pitch_r, plastic, pod, rim, shock, spider, sprocket, tube_steel};
use super::moto::{Fork, Hands, bars, blinker, calliper, cast, mirror, panel, peg};
use super::{Cycle, Stand, Ways};
use crate::kit::{Bench, Car, Drives, Finish, Piece, Trim, at, boxed, rod, turned};
use crate::rig::Fix;
use crate::shape::{Mesh, ease, path};
use crate::works::glide;
use bevy_math::Vec3;
use std::f32::consts::TAU;

const HEAD: Head = Head::new(36.0, 0.160, 0.059);
const BASE: f32 = 1.98;
const FRONT: Tyre = Tyre { r: 0.325, wide: 0.150, bead: 0.2285, sag: 0.005, tread: Tread::Sport };
const REAR: Tyre = Tyre { r: 0.335, wide: 0.240, bead: 0.2285, sag: 0.006, tread: Tread::Sport };
const PIVOT: [f32; 2] = [1.360, 0.350];
/// How far the motor stands behind its place in the short bike it comes from, and above it.
const MOTOR: [f32; 2] = [0.220, -0.030];
/// The middle of the round window, and how wide it is.
const WINDOW: [f32; 3] = [0.930, 0.350, 0.222];

pub const CYCLE: Cycle = Cycle {
    car: Car {
        name: "moire",
        trim: Trim { paint: [0.56, 0.010, 0.010], second: [0.80, 0.72, 0.55], metal: 0.25, seats: [0.02; 3], carpet: [0.02; 3] },
        weighs: 236.0,
        drives: Drives { low: true, top_speed: 68.0, to_sixty: 3.0, grip: 1.15, front_drive: 0.0, redline_rpm: 11_000.0, drag_area: 0.30, spring: 26_000.0 },
        make,
    },
    fit: Fit {
        seat: Vec3::new(0.0, 0.520, -1.370),
        grip: Vec3::new(0.286, 0.850, -0.716),
        peg: Vec3::new(0.245, 0.262, -0.900),
        head: Vec3::new(0.0, 0.76, -0.392_17),
        up: Vec3::new(0.0, 0.809_017, -0.587_785),
        cranks: None,
        springs: [0.100, 0.100],
    },
    ways: Ways { stand: Stand::Side, dirt: false, turns: None, fixed: false },
};

/// How far out the flank stands beside a place.
fn flank(u: f32, h: f32) -> f32 {
    glide(&[[0.090, 0.110], [0.120, 0.150], [0.180, 0.182], [0.300, 0.202], [0.460, 0.218], [0.640, 0.232]], h) * (1.0 - 0.16 * ease(0.62, 0.40, u) - 0.12 * ease(1.20, 1.50, u))
}

/// The prow: sections from its tip back to the open cockpit, each from its lower edge on the left
/// to the middle.
fn prow() -> Cover {
    Cover::both(&[
        &[[-0.205, 0.078, 0.672], [-0.236, 0.096, 0.694], [-0.256, 0.066, 0.738], [-0.258, 0.0, 0.748]],
        &[[-0.040, 0.140, 0.666], [-0.070, 0.170, 0.696], [-0.070, 0.118, 0.792], [-0.070, 0.0, 0.814]],
        &[[0.200, 0.205, 0.640], [0.160, 0.238, 0.694], [0.150, 0.165, 0.838], [0.150, 0.0, 0.866]],
        &[[0.460, 0.245, 0.560], [0.420, 0.278, 0.684], [0.380, 0.200, 0.856], [0.370, 0.0, 0.884]],
        &[[0.740, 0.240, 0.540], [0.700, 0.270, 0.664], [0.540, 0.204, 0.846], [0.455, 0.0, 0.890]],
        &[[1.020, 0.196, 0.590], [0.960, 0.222, 0.664], [0.660, 0.206, 0.808], [0.480, 0.0, 0.886]],
    ], [0.62, 0.34], at(0.300, 0.0, 0.660))
}

fn canopy() -> Cover {
    Cover::both(&[
        &[[0.640, 0.200, 0.826], [0.340, 0.186, 0.864], [0.090, 0.118, 0.846], [0.010, 0.0, 0.834]],
        &[[0.664, 0.198, 0.900], [0.380, 0.176, 0.934], [0.165, 0.106, 0.906], [0.100, 0.0, 0.896]],
        &[[0.660, 0.164, 0.984], [0.440, 0.140, 0.990], [0.270, 0.080, 0.970], [0.225, 0.0, 0.964]],
        &[[0.644, 0.100, 1.030], [0.520, 0.085, 1.026], [0.410, 0.046, 1.014], [0.385, 0.0, 1.010]],
        &[[0.640, 0.0, 1.046], [0.560, 0.0, 1.043], [0.505, 0.0, 1.039], [0.495, 0.0, 1.038]],
    ], [0.60, 0.70], at(0.420, 0.0, 0.860))
}

fn make() -> (Vec<Piece>, Vec<Fix>) {
    let mut b = Bench::default();
    let x = Vec3::X;
    let (front, rear) = (at(0.0, 0.0, FRONT.hub()), at(BASE, 0.0, REAR.hub()));
    let pivot = at(PIVOT[0], 0.0, PIVOT[1]);
    let mut t = Tubes::new(Finish::Black, light_alloy());
    t.put(&mut b, "head tube", &[HEAD.axis(0.700), HEAD.axis(0.795)], 0.0360, 5.0);
    t.shaped(&mut b, "frame beam ~", &[at(0.385, 0.038, 0.752), at(0.520, 0.120, 0.712), at(0.800, 0.158, 0.630), at(1.100, 0.164, 0.545), at(1.310, 0.160, 0.455), at(1.360, 0.156, 0.350), at(1.350, 0.150, 0.270)], [0.0130, 0.042], 3.6);
    t.put(&mut b, "frame lower rail ~", &[at(0.355, 0.036, 0.715), at(0.440, 0.104, 0.560), at(0.500, 0.122, 0.300), at(0.560, 0.122, 0.175), at(0.720, 0.122, 0.142), at(1.150, 0.126, 0.142), at(1.345, 0.146, 0.285)], 0.0150, 2.6);
    t.put(&mut b, "frame cross tube", &[at(1.315, -0.152, 0.450), at(1.315, 0.152, 0.450)], 0.0200, 3.0);
    t.put(&mut b, "frame front cross tube", &[at(0.520, -0.112, 0.712), at(0.520, 0.112, 0.712)], 0.0160, 2.5);
    t.braze(&mut b, 34.0);
    let mut s = Tubes::new(Finish::Black, tube_steel());
    s.put(&mut b, "seat frame ~", &[at(1.320, 0.140, 0.455), at(1.480, 0.118, 0.452), at(1.580, 0.106, 0.580), at(1.680, 0.092, 0.716), at(2.020, 0.062, 0.752)], 0.0130, 1.8);
    s.put(&mut b, "seat stay ~", &[at(1.360, 0.150, 0.330), at(1.480, 0.118, 0.452)], 0.0110, 1.6);
    s.put(&mut b, "seat cross tube", &[at(1.580, -0.106, 0.580), at(1.580, 0.106, 0.580)], 0.0110, 1.6);
    s.braze(&mut b, 12.0);
    b.weld("seat frame ~", "frame beam ~", 0.06, 0.02, 12.0);
    b.weld("seat frame ~", "frame cross tube", 0.06, 0.02, 12.0);
    b.weld("seat stay ~", "frame beam ~", 0.06, 0.02, 12.0);
    b.stage = 1;
    engine(&mut b);
    b.stage = 2;
    let mut a = Tubes::new(Finish::Black, light_alloy());
    a.shaped(&mut b, "swing arm ~", &[pivot + x * 0.118, at(1.480, 0.150, 0.356), at(1.640, 0.186, 0.356), at(1.940, 0.186, 0.334), rear + at(0.030, 0.186, 0.0)], [0.0130, 0.042], 3.6);
    a.put(&mut b, "swing arm cross tube", &[at(1.480, -0.146, 0.356), at(1.480, 0.146, 0.356)], 0.0240, 3.6);
    a.braze(&mut b, 40.0);
    b.lump("swing arm axle", rod(pivot - x * 0.180, pivot + x * 0.180, 0.0120).with(&hex(pivot + x * 0.178, x, 0.015)).with(&hex(pivot - x * 0.178, -x, 0.015)), Finish::Steel, 1.0, "swing arm axle");
    b.bolt("swing arm ~", "swing arm axle", pivot + x * 0.118, 55.0);
    b.bolt("frame beam ~", "swing arm axle", pivot + x * 0.156, 55.0);
    shock(&mut b, "shock", at(1.545, 0.0, 0.392), at(1.330, 0.0, 0.492), 0.030, 0.0055, 7.0, Finish::Second, 3.6);
    b.lump("shock lug", casting(&[[1.470, 0.345], [1.480, 0.385], [1.545, 0.412], [1.565, 0.392], [1.530, 0.355]], -0.030, 0.030, 0.006, 0.0), Finish::Brushed, 0.6, "shock");
    b.lump("shock hanger", casting(&[[1.296, 0.440], [1.300, 0.500], [1.330, 0.512], [1.350, 0.492], [1.335, 0.440]], -0.026, 0.026, 0.006, 0.0), Finish::Brushed, 0.6, "shock");
    b.bolt_once("swing arm cross tube", "shock lug", at(1.480, 0.0, 0.365), 30.0);
    b.bolt_once("frame cross tube", "shock hanger", at(1.315, 0.0, 0.460), 30.0);
    b.stage = 3;
    front_end(&mut b, front);
    b.stage = 4;
    wheels(&mut b, front, rear);
    b.stage = 5;
    exhaust(&mut b);
    flanks(&mut b);
    prow_and_canopy(&mut b);
    tail(&mut b);
    b.done()
}

fn engine(b: &mut Bench) {
    let first = b.parts.len();
    motor(b);
    let by = at(MOTOR[0], 0.0, MOTOR[1]);
    for p in &mut b.parts[first..] {
        p.mesh = std::mem::take(&mut p.mesh).moved(by);
    }
    b.bolt("frame beam ~", "engine rear cylinder", at(0.980, 0.120, 0.560), 34.0);
    b.bolt("frame lower rail ~", "engine crankcase", at(0.960, 0.110, 0.165), 40.0);
    b.bolt("frame lower rail ~", "engine crankcase", at(1.120, 0.110, 0.200), 40.0);
    b.bolt_once("engine crankcase", "swing arm axle", at(1.280, 0.0, 0.340), 50.0);
    // water in front, behind the wheel; the battery low beside the front cylinder
    let core = Mesh::grid(12, 48, |a, v| { let y = (2.0 * v - 1.0) * 0.096; at(0.452 + 0.10 * (0.5 - a) + 2.0 * y * y, y, 0.330 + 0.250 * a) }).refine(0.02).thick(0.026);
    b.lump("radiator", outward(core), Finish::Black, 3.6, "radiator");
    let fins = (0..24).fold(Mesh::default(), |mut m, i| { let a = (i as f32 + 0.5) / 24.0; m.add(&cable(&(0..=6).map(|k| { let y = (k as f32 / 3.0 - 1.0) * 0.092; at(0.436 + 0.10 * (0.5 - a) + 2.0 * y * y, y, 0.330 + 0.250 * a) }).collect::<Vec<_>>(), 0.0011)); m });
    b.inner("radiator fins", fins, Finish::Alloy, 0.3, "radiator");
    b.bolt("frame lower rail ~", "radiator", at(0.462, 0.108, 0.460), 8.0);
    b.rides("radiator hoses", pipe(&[at(0.480, 0.070, 0.345), at(0.540, 0.080, 0.270), at(0.720, 0.110, 0.225), at(0.850, 0.095, 0.240)], 0.0135).with(&pipe(&[at(0.420, -0.060, 0.575), at(0.560, -0.080, 0.560), at(0.760, -0.060, 0.520)], 0.0135)), Finish::Rubber, 0.5, "engine crankcase");
    b.lump("battery", boxed(at(0.660, 0.0, 0.560), [0.070, 0.050, 0.060], 0.006), Finish::Black, 4.4, "battery");
    b.bolt("frame beam ~", "battery", at(0.680, 0.110, 0.600), 6.0);
}

fn front_end(b: &mut Bench, front: Vec3) {
    let x = Vec3::X;
    let fork = Fork { head: HEAD, y: 0.124, upper: [0.500, 0.838, 0.0265], lower: [0.336, 0.610, 0.0310], mm: [3.2, 4.0], finish: [Finish::Black, Finish::Brushed], yokes: [0.678, 0.816], thick: [0.042, 0.032], yoke: Finish::Brushed, neck: [0.700, 0.795] };
    fork.build(b, &tube_steel(), &light_alloy());
    b.rides("fork foot ~", turned(front + x * 0.094, x, &[[0.0, 0.0], [0.0, 0.034], [0.006, 0.040], [0.056, 0.040], [0.062, 0.034], [0.062, 0.0]], 48).with(&hexes(&(0..5).map(|i| { let (s, c) = (i as f32 / 5.0 * TAU).sin_cos(); front + Vec3::new(0.156, 0.024 * c, 0.024 * s) }).collect::<Vec<_>>(), x, 0.0050)), Finish::Brushed, 0.9, "fork slider ~");
    b.bolt("fork slider ~", "front wheel casting", front + x * 0.100, 80.0);
    // painted blades in front of the sliders, with a slit of light down each
    let blade = [[-0.052, 0.330], [-0.040, 0.400], [0.100, 0.625], [0.190, 0.640], [0.215, 0.610], [0.120, 0.440], [0.066, 0.330], [0.040, 0.268], [-0.006, 0.252], [-0.040, 0.280]];
    b.rides("fork blade ~", casting(&blade, 0.160, 0.172, 0.005, 0.006), Finish::Paint, 1.0, "fork slider ~");
    let along = |k: f32| at(-0.004 + 0.136 * k, 0.1795, 0.380 + 0.220 * k);
    b.rides("fork blade slot ~", Mesh::sweep(&path(&[along(0.0), along(0.5), along(1.0)], 0.01), &crate::kit::ellipse(0.0030, 0.0090, 16), true, false, |_| x, |_| 1.0), Finish::Black, 0.05, "fork slider ~");
    b.rides("fork blade line ~", Mesh::sweep(&path(&[along(0.04) + x * 0.0016, along(0.5) + x * 0.0016, along(0.96) + x * 0.0016], 0.01), &crate::kit::ellipse(0.0024, 0.0050, 16), true, false, |_| x, |_| 1.0), Finish::White, 0.03, "fork slider ~");
    // bars that come back to the rider over the edge of the cockpit
    let half = [at(0.462, 0.060, 0.852), at(0.500, 0.110, 0.866), at(0.570, 0.216, 0.880), at(0.660, 0.264, 0.866), at(0.790, 0.306, 0.832)];
    bars(b, &half, 0.0125, 2.6, Finish::Black, &tube_steel(), "stem upper yoke");
    b.rides("bar clamps ~", rod(HEAD.leg(0.812, 0.060), half[0] + at(0.0, 0.0, 0.004), 0.0150).with(&turned(half[0] - x * 0.016, x, &[[0.0, 0.0], [0.0, 0.021], [0.003, 0.023], [0.029, 0.023], [0.032, 0.021], [0.032, 0.0]], 36)), Finish::Brushed, 0.4, "stem upper yoke");
    let d = (half[4] - half[3]).normalize();
    let hands = Hands { inner: half[3] + d * 0.004, outer: half[4], ahead: (HEAD.ahead() * 0.9 - Vec3::Y * 0.35).normalize(), r: 0.0165, long: 0.132, finish: Finish::Brushed, fluid: [true, true], switches: true };
    hands.build(b, "handlebar ~");
    mirror(b, "bar mirror ~", &[at(0.640, 0.262, 0.884), at(0.625, 0.300, 0.930), at(0.650, 0.345, 0.965)], 0.040, "handlebar ~");
    let hose = |s: f32| cable(&[at(0.540, 0.180, 0.890), at(0.450, 0.090, 0.850), HEAD.leg(0.740, 0.085) + HEAD.ahead() * 0.040, HEAD.leg(0.560, 0.096) + HEAD.ahead() * 0.040, at(0.110, 0.128, 0.450)], 0.0038).map(|p| Vec3::new(p.x * s, p.y, p.z));
    b.rides("fork hoses", hose(1.0).with(&outward(hose(-1.0))), Finish::Black, 0.25, "fork tube left");
    let guard = Guard { hub: front, from: 40.0, to: 150.0, rows: &[[40.0, 0.342, 0.050, 0.330], [60.0, 0.338, 0.084, 0.312], [100.0, 0.338, 0.088, 0.300], [130.0, 0.338, 0.086, 0.306], [150.0, 0.340, 0.066, 0.326]], crown: 0.020 };
    b.sheet("front mudguard", guard.mesh().thick(0.0025), Finish::Carbon, 2.5, 0.8, &plastic());
    b.bolt("front mudguard", "fork slider ~", HEAD.leg(0.570, 0.094), 3.0);
}

/// A domed cover over a wheel, `s` the side: paint, a pale ring, a crown of slits and a hub cap.
fn cover(b: &mut Bench, end: &str, hub: Vec3, s: f32, y: f32, dome: f32) {
    let side = if s > 0.0 { "left" } else { "right" };
    let g = format!("{end} wheel");
    let x = Vec3::X * s;
    let c = hub + x * y;
    let shape = [[0.000, 0.2215], [0.10, 0.215], [0.52, 0.180], [0.86, 0.130], [1.0, 0.080], [1.0, 0.044]];
    let out = |r: f32| glide(&shape.iter().rev().map(|p| [p[1], p[0] * dome]).collect::<Vec<_>>(), r);
    let mut line: Vec<[f32; 2]> = (0..=30).map(|i| { let r = 0.044 + 0.1775 * i as f32 / 30.0; [out(r), r] }).collect();
    line.extend(line.clone().iter().rev().map(|p| [p[0] - 0.0030, p[1]]));
    b.inner(&format!("{end} wheel cover {side}"), outward(turned(c, x, &line, 120)), Finish::Paint, 0.9, &g);
    let band = |r0: f32, r1: f32| { let n = 6; let mut l: Vec<[f32; 2]> = (0..=n).map(|i| { let r = r0 + (r1 - r0) * i as f32 / n as f32; [out(r) + 0.0009, r] }).collect(); l.extend(l.clone().iter().rev().map(|p| [p[0] - 0.0012, p[1]])); outward(turned(c, x, &l, 120)) };
    b.inner(&format!("{end} wheel cover ring {side}"), band(0.196, 0.207), Finish::Second, 0.05, &g);
    // the slits lean with the way it rolls
    let slits = (0..30).fold(Mesh::default(), |m, i| {
        let k = i as f32 / 30.0 * TAU;
        let strip = Mesh::grid(8, 3, |a, v| {
            let r = 0.118 + 0.056 * a;
            let t = k - 0.55 * a + (v - 0.5) * 0.0062 / r * (0.6 + 0.8 * a) * 1.6;
            let (p, q) = t.sin_cos();
            c + x * (out(r) + 0.0007) + Vec3::new(0.0, r * q, r * p)
        });
        m.with(&strip.thick(0.0008))
    });
    b.inner(&format!("{end} wheel cover slits {side}"), slits, Finish::Black, 0.04, &g);
    b.inner(&format!("{end} wheel cap {side}"), turned(c, x, &[[dome - 0.012, 0.0], [dome - 0.012, 0.048], [dome + 0.0005, 0.050], [dome + 0.0040, 0.047], [dome + 0.0052, 0.036], [dome + 0.0030, 0.033], [dome + 0.0030, 0.0]], 72), Finish::Brushed, 0.3, &g);
}

fn wheels(b: &mut Bench, front: Vec3, rear: Vec3) {
    let x = Vec3::X;
    let g = "front wheel";
    b.lump("front tyre", FRONT.mesh().moved(front), Finish::Tyre, 6.4, g);
    b.lump("front wheel casting", rim(FRONT.bead, 0.056, 0.022).with(&cast(6, [0.036, 0.050], FRONT.bead - 0.016, [0.026, 0.020], 0.014, 0.0)).moved(front), Finish::Brushed, 5.0, g);
    for s in [1.0f32, -1.0] {
        let side = if s > 0.0 { "left" } else { "right" };
        cover(b, "front", front, s, 0.058, 0.026);
        b.inner(&format!("front wheel disc {side}"), disc(0.160, 0.127, 0.005, true).with(&spider(0.040, 0.130, 0.005, 6, 0.012)).moved(front + x * (s * 0.046)), Finish::Steel, 1.6, g);
    }
    // its brakes sit behind the covers, on arms from the sliders
    for s in [1.0f32, -1.0] {
        let side = if s > 0.0 { "left" } else { "right" };
        let c = Vec3::new(s * 0.046, 0.100, -0.105);
        calliper(b, &format!("front brake {side}"), front + c, c - x * c.x, 0.044, 2, Finish::Gold, &format!("fork slider {side}"));
    }
    b.inner("front axle", rod(front - x * 0.150, front + x * 0.150, 0.0130), Finish::Steel, 0.9, g);
    let g = "rear wheel";
    b.lump("rear tyre", REAR.mesh().moved(rear), Finish::Tyre, 9.2, g);
    b.lump("rear wheel casting", rim(REAR.bead, 0.0960, 0.026).with(&cast(6, [0.046, 0.070], REAR.bead - 0.018, [0.030, 0.024], 0.018, 0.0)).moved(rear), Finish::Brushed, 7.4, g);
    for s in [1.0f32, -1.0] {
        cover(b, "rear", rear, s, 0.098, 0.028);
    }
    b.inner("rear axle", rod(rear - x * 0.208, rear + x * 0.208, 0.0130).with(&hex(rear + x * 0.204, x, 0.018)).with(&hex(rear - x * 0.204, -x, 0.018)), Finish::Steel, 1.4, g);
    b.inner("rear wheel disc", disc(0.120, 0.086, 0.005, true).with(&spider(0.030, 0.090, 0.005, 5, 0.012)).moved(rear - x * 0.146), Finish::Steel, 1.4, g);
    calliper(b, "rear brake", rear - x * 0.146 + at(-0.098, 0.0, 0.046), at(-0.098, 0.0, 0.046), 0.034, 1, Finish::Gold, "swing arm right");
    let line = 0.150;
    b.lump("rear sprocket", sprocket(38, PITCH, 0.056, 0.006, 6).with(&spider(0.030, 0.066, 0.010, 6, 0.012)).moved(rear + x * line), Finish::Steel, 1.1, g);
    let gear = at(0.862 + MOTOR[0], line, 0.402 + MOTOR[1]);
    b.inner("engine sprocket", sprocket(15, PITCH, 0.0, 0.006, 0).moved(gear).with(&rod(gear - x * 0.06, gear + x * 0.006, 0.014)), Finish::Steel, 0.4, "engine");
    b.inner("chain", chain(&[[BASE, rear.y, pitch_r(38, PITCH)], [-gear.z, gear.y, pitch_r(15, PITCH)]], line, PITCH, 0.0078), Finish::Steel, 2.3, g);
    b.bolt("swing arm ~", "rear wheel casting", rear + x * 0.150, 90.0);
    b.rides("swing arm eye ~", turned(rear + x * 0.170, x, &[[0.0, 0.014], [0.0, 0.050], [0.004, 0.054], [0.030, 0.054], [0.034, 0.050], [0.034, 0.014]], 56), Finish::Brushed, 0.6, "swing arm ~");
    let hugger = Guard { hub: rear, from: 30.0, to: 172.0, rows: &[[30.0, 0.358, 0.090, 0.344], [50.0, 0.352, 0.128, 0.322], [110.0, 0.352, 0.132, 0.316], [150.0, 0.352, 0.130, 0.318], [172.0, 0.356, 0.100, 0.340]], crown: 0.030 };
    b.sheet("rear mudguard", hugger.mesh().thick(0.0025), Finish::Carbon, 2.5, 1.1, &plastic());
    b.bolt("rear mudguard", "swing arm ~", at(1.660, 0.150, 0.390), 3.0);
}

fn exhaust(b: &mut Bench) {
    let steel = tube_steel();
    let by = at(MOTOR[0], 0.0, MOTOR[1]);
    b.sheet("exhaust front pipe", pipe(&[at(0.420, 0.0, 0.355) + by, at(0.392, 0.0, 0.300) + by, at(0.400, 0.0, 0.215) + by, at(0.500, 0.010, 0.158) + by, at(0.860, 0.020, 0.158) + by, at(1.200, 0.0, 0.160)], 0.0240), Finish::Titanium, 1.2, 2.0, &steel);
    b.sheet("exhaust rear pipe", pipe(&[at(0.835, 0.0, 0.630) + by, at(0.905, -0.030, 0.580) + by, at(0.925, -0.112, 0.480) + by, at(0.985, -0.120, 0.330) + by, at(1.225, -0.050, 0.200)], 0.0230), Finish::Titanium, 1.2, 1.8, &steel);
    b.lump("exhaust collector", casting(&[[1.170, 0.120], [1.170, 0.196], [1.240, 0.222], [1.310, 0.206], [1.316, 0.146], [1.270, 0.118]], -0.128, 0.128, 0.022, 0.0), Finish::Titanium, 2.4, "exhaust collector");
    let (a, z) = (at(1.300, 0.150, 0.176), at(1.690, 0.212, 0.232));
    let d = (z - a).normalize();
    let l = a.distance(z);
    let o = |k: f32| [0.050 * k, 0.040 * k, 3.0];
    b.lump("silencer ~", column(a, d, Vec3::X, &[[0.0, 0.0], [0.004, 0.42], [0.080, 0.78], [0.180, 1.0], [l - 0.020, 1.0], [l - 0.012, 0.96], [l, 0.90]], [0.026, 0.026, 2.0], o(1.0)), Finish::Titanium, 2.6, "silencer ~");
    let band = |s: f32, w: f32| column(a + d * s, d, Vec3::X, &[[-0.001, 0.0], [0.0, 1.0], [w, 1.0], [w + 0.001, 0.0]], o(1.0), o(1.030));
    b.inner("silencer bands ~", band(0.200, 0.014).with(&band(l - 0.050, 0.030)), Finish::Black, 0.2, "silencer ~");
    b.inner("silencer tip ~", hollow(&[z - d * 0.020 + x_of(0.020), z + d * 0.004 + x_of(0.020), z + d * 0.022 + x_of(0.020)], 0.0170).with(&hollow(&[z - d * 0.020 - x_of(0.020), z + d * 0.004 - x_of(0.020), z + d * 0.022 - x_of(0.020)], 0.0170)), Finish::Black, 0.2, "silencer ~");
    b.bolt_once("exhaust front pipe", "engine front head", at(0.420, 0.0, 0.350) + by, 9.0);
    b.bolt_once("exhaust rear pipe", "engine rear head", at(0.835, 0.0, 0.625) + by, 9.0);
    b.bolt_once("exhaust front pipe", "exhaust collector", at(1.195, 0.0, 0.160), 9.0);
    b.bolt_once("exhaust rear pipe", "exhaust collector", at(1.225, -0.050, 0.200), 9.0);
    b.bolt("exhaust collector", "silencer ~", at(1.306, 0.140, 0.176), 14.0);
    b.bolt("frame beam ~", "silencer ~", at(1.380, 0.158, 0.225), 14.0);
}

fn x_of(y: f32) -> Vec3 {
    Vec3::X * y
}

/// The flank with its round window, the pan between them, and what the feet use.
fn flanks(b: &mut Bench) {
    let shell = plastic();
    let [cu, ch, r] = WINDOW;
    let ring = |r: f32, from: f32, to: f32, n: usize| (0..=n).map(move |i| { let (s, c) = (from + (to - from) * i as f32 / n as f32).to_radians().sin_cos(); [cu + r * c, ch + r * s] }).collect::<Vec<[f32; 2]>>();
    let edge = [[0.474, 0.640], [0.428, 0.520], [0.414, 0.380], [0.446, 0.220], [0.520, 0.108], [0.700, 0.092], [1.200, 0.092], [1.480, 0.112], [1.540, 0.150], [1.400, 0.222], [1.250, 0.262], [1.080, 0.320], [0.880, 0.500], [0.770, 0.590], [0.700, 0.640]];
    b.sheet("belly side ~", panel(&edge, flank, 0.0028).drop(|p| ((-p.z - cu).hypot(p.y - ch) - r).clamp(-0.02, 0.02)), Finish::Paint, 2.8, 2.6, &shell);
    let lip: Vec<Vec3> = ring(r + 0.004, -20.0, -234.0, 70).iter().map(|p| at(p[0], flank(p[0], p[1]) + 0.001, p[1])).collect();
    b.rides("belly window ~", Mesh::tube(&lip, 0.0075, 14), Finish::Brushed, 0.25, "belly side ~");
    // dark keel, pale line over it, and three gills behind the wheel
    let keel = [[0.496, 0.106], [0.486, 0.150], [0.700, 0.128], [1.200, 0.124], [1.500, 0.146], [1.530, 0.146], [1.478, 0.116], [1.200, 0.096], [0.700, 0.096]];
    b.rides("belly keel ~", panel(&keel, |u, h| flank(u, h) + 0.0032, 0.0012), Finish::Carbon, 0.2, "belly side ~");
    let gill = |k: f32| { let (u, h) = (0.500 + 0.036 * k, 0.560 - 0.010 * k); panel(&[[u, h], [u + 0.018, h - 0.004], [u + 0.052 - 0.010 * k, h - 0.230 + 0.030 * k], [u + 0.036 - 0.010 * k, h - 0.226 + 0.030 * k]], |u, h| flank(u, h) + 0.0030, 0.0010) };
    b.rides("belly gills ~", gill(0.0).with(&gill(1.0)).with(&gill(2.0)), Finish::Black, 0.05, "belly side ~");
    let pan = Mesh::grid(60, 24, |a, v| { let u = 0.500 + 0.960 * a; let y = (2.0 * v - 1.0) * (flank(u, 0.094) - 0.002); at(u, y, 0.090 + 0.006 * (y / 0.1).powi(2)) });
    b.sheet("belly pan", outward(pan.thick(0.0025)), Finish::Carbon, 2.5, 1.6, &shell);
    b.weld("belly pan", "belly side ~", 0.035, 0.06, 1.5);
    b.bolt("belly side ~", "frame lower rail ~", at(0.560, 0.150, 0.190), 4.0);
    b.bolt("belly side ~", "frame lower rail ~", at(1.250, 0.150, 0.200), 4.0);
    b.bolt("belly side ~", "frame beam ~", at(0.680, 0.180, 0.640), 4.0);
    let base = at(0.900, 0.190, 0.250);
    b.rides("foot peg ~", peg(base, 0.100, 0.0125).with(&casting(&[[0.880, 0.262], [0.920, 0.262], [0.960, 0.150], [0.850, 0.150]], 0.132, 0.144, 0.004, 0.0)).with(&rod(at(0.900, 0.136, 0.250), base, 0.0120)), Finish::Brushed, 0.7, "frame lower rail ~");
    let pedal = |s: f32| rod(at(0.900, 0.160 * s, 0.250), at(0.755, 0.172 * s, 0.290), 0.0065).with(&rod(at(0.755, 0.166 * s, 0.290), at(0.755, 0.232 * s, 0.290), 0.0085));
    b.rides("shift pedal", pedal(1.0), Finish::Brushed, 0.3, "frame lower rail left");
    b.rides("brake pedal", pedal(-1.0), Finish::Brushed, 0.3, "frame lower rail right");
    b.rides("side stand", rod(at(1.180, 0.120, 0.140), at(1.420, 0.166, 0.128), 0.0110).with(&boxed(at(1.424, 0.170, 0.126), [0.020, 0.004, 0.024], 0.002)), Finish::Black, 0.9, "frame lower rail left");
}

fn prow_and_canopy(b: &mut Bench) {
    let shell = plastic();
    let c = prow();
    b.sheet("cowl", c.all([150, 130], -0.0030, 0.0030), Finish::Paint, 3.0, 5.6, &shell);
    b.rides("cowl edge", c.part([4.97, 5.0], [0.0, 6.0], [3, 130], -0.0045, 0.0060), Finish::Black, 0.15, "cowl");
    // lamps: a dark band round the tip, a cell on each side of it, and the line along the shoulder
    b.rides("cowl lamp band", c.piece([16, 90], 0.0002, 0.0014, |p, q| { let s = (2.0 * q - 1.0).abs(); [0.03 + (0.66 - 0.22 * s) * p, 0.95 + 4.10 * q] }), Finish::Black, 0.1, "cowl");
    b.rides("cowl lamp cells ~", (0..4).fold(Mesh::default(), |m, i| { let t = 1.22 + 0.36 * i as f32; m.with(&c.piece([8, 10], 0.0018, 0.0010, |p, q| [0.14 + (0.42 - 0.05 * (4 - i) as f32 * 0.5) * p, t + 0.27 * q])) }), Finish::Chrome, 0.05, "cowl");
    b.rides("cowl lamp glass", c.piece([14, 80], 0.0034, 0.0012, |p, q| { let s = (2.0 * q - 1.0).abs(); [0.06 + (0.60 - 0.22 * s) * p, 1.02 + 3.96 * q] }), Finish::LampGlass, 0.2, "cowl");
    b.rides("cowl light slot ~", c.piece([120, 6], 0.0002, 0.0012, |p, q| [0.58 + 3.80 * p, 0.90 + 0.17 * q * (1.0 - 0.5 * p)]), Finish::Black, 0.08, "cowl");
    b.rides("cowl light line ~", c.piece([120, 4], 0.0014, 0.0014, |p, q| [0.62 + 3.70 * p, 0.945 + 0.080 * q * (1.0 - 0.5 * p)]), Finish::White, 0.05, "cowl");
    b.rides("cowl stripe ~", c.piece([130, 5], 0.0001, 0.0007, |p, q| [0.95 + 4.0 * p, 1.34 + 0.13 * q]), Finish::Second, 0.05, "cowl");
    b.rides("cowl stripe thin ~", c.piece([130, 3], 0.0001, 0.0007, |p, q| [0.95 + 4.0 * p, 1.53 + 0.030 * q]), Finish::Second, 0.02, "cowl");
    blinker(b, "cowl blinker", c.p(2.5, 0.62) + c.out(2.5, 0.62) * 0.006, c.out(2.5, 0.62), 0.016, Finish::Black, "cowl");
    b.weld("cowl", "belly side ~", 0.060, 0.06, 1.4);
    b.bolt("cowl", "frame beam ~", at(0.780, 0.200, 0.640), 5.0);
    let mut stay = Tubes::new(Finish::Black, tube_steel());
    stay.put(b, "cowl stay ~", &[at(0.400, 0.034, 0.780), at(0.300, 0.090, 0.810), at(0.160, 0.130, 0.800)], 0.0090, 1.6);
    b.bolt("cowl stay ~", "head tube", at(0.398, 0.036, 0.780), 9.0);
    b.bolt("cowl stay ~", "cowl", at(0.170, 0.150, 0.810), 4.0);
    let g = canopy();
    b.sheet("canopy", g.all([70, 120], -0.0030, 0.0030), Finish::Dial, 3.0, 2.2, &shell);
    b.weld("canopy", "cowl", 0.055, 0.05, 0.8);
    b.rides("canopy frame", g.part([0.0, 0.10], [0.0, 6.0], [4, 120], 0.0002, 0.0016), Finish::Black, 0.1, "canopy");
    let back = |s: f32| (0..=40).map(|i| { let p = g.p(4.0 * i as f32 / 40.0, 0.0); Vec3::new(p.x * s, p.y, p.z) }).collect::<Vec<_>>();
    b.rides("canopy edge", Mesh::tube(&back(1.0), 0.0045, 10).with(&Mesh::tube(&back(-1.0), 0.0045, 10)), Finish::Brushed, 0.15, "canopy");
    // one round dial and a row of tell-tales under it
    let (p, n) = (at(0.462, 0.0, 0.925), at(0.75, 0.0, 0.66).normalize());
    b.rides("dash case", turned(p - n * 0.030, n, &[[0.0, 0.0], [0.0, 0.052], [0.030, 0.062], [0.036, 0.062], [0.036, 0.055], [0.030, 0.054], [0.030, 0.0]], 64), Finish::Brushed, 0.6, "cowl");
    b.rides("dash dial", turned(p, n, &[[0.0005, 0.0], [0.0005, 0.0535], [0.0015, 0.0535], [0.0015, 0.0]], 64), Finish::Dial, 0.1, "cowl");
    let q = n.cross(Vec3::X);
    b.rides("dash marks", (0..=24).fold(Mesh::default(), |m, i| { let (s, k) = ((-130.0 + 260.0 * i as f32 / 24.0) as f32).to_radians().sin_cos(); let d = Vec3::X * -s - q * k; let long = if i % 4 == 0 { 0.012 } else { 0.006 }; m.with(&rod(p + n * 0.002 + d * (0.049 - long), p + n * 0.002 + d * 0.049, 0.0009)) }), Finish::White, 0.01, "cowl");
}

/// Tank, seat and the high tail that holds the rider's back.
fn tail(b: &mut Bench) {
    let shell = plastic();
    let tank = pod(&[[0.500, 0.0, 0.800, 0.020, 0.012, 0.012, 2.0], [0.520, 0.0, 0.798, 0.110, 0.036, 0.040, 2.6], [0.620, 0.0, 0.782, 0.168, 0.060, 0.070, 2.8], [0.760, 0.0, 0.762, 0.180, 0.076, 0.060, 2.8], [0.900, 0.0, 0.742, 0.166, 0.074, 0.044, 2.7], [1.020, 0.0, 0.712, 0.142, 0.064, 0.050, 2.7], [1.120, 0.0, 0.660, 0.120, 0.056, 0.080, 2.6], [1.200, 0.0, 0.600, 0.098, 0.044, 0.080, 2.5], [1.260, 0.0, 0.550, 0.070, 0.024, 0.050, 2.3], [1.275, 0.0, 0.536, 0.020, 0.008, 0.012, 2.0]], 130, 100);
    let tank_skin = tank.clone();
    b.sheet("tank", tank, Finish::Paint, 1.6, 17.0, &tube_steel());
    b.bolt("tank", "frame beam ~", at(0.700, 0.150, 0.700), 9.0);
    b.bolt("tank", "frame cross tube", at(1.250, 0.060, 0.505), 9.0);
    // the stripes of the prow run on over it
    let band = |p: Vec3| {
        let (y, u) = (p.x.abs(), -p.z);
        let k = 1.0 - 0.45 * ease(0.60, 1.20, u);
        let one = |a: f32, w: f32| w * k - (y - a * k).abs();
        one(0.074, 0.011).max(one(0.094, 0.003)).min(u - 0.52).min(1.21 - u).min(if p.y > 0.60 - 0.3 * (u - 1.0).max(0.0) + 0.09 * ease(1.05, 0.95, u) { 1.0 } else { -0.02 }).clamp(-0.02, 0.02) * -1.0
    };
    b.rides("tank stripes", outward(tank_skin.refine(0.006).keep(band).thick(0.0012)).moved(Vec3::Y * 0.0008), Finish::Second, 0.05, "tank");
    b.rides("tank cap", turned(at(0.700, 0.0, 0.838), at(-0.02, 0.0, 1.0), &[[0.0, 0.0], [0.0, 0.040], [0.004, 0.044], [0.008, 0.042], [0.009, 0.034], [0.007, 0.030], [0.007, 0.0]], 64), Finish::Brushed, 0.3, "tank");
    let rows = [[1.215, 0.0, 0.496, 0.020, 0.008, 0.010, 2.2], [1.225, 0.0, 0.496, 0.084, 0.024, 0.024, 2.8], [1.290, 0.0, 0.492, 0.136, 0.029, 0.030, 3.2], [1.380, 0.0, 0.490, 0.154, 0.030, 0.030, 3.4], [1.460, 0.0, 0.502, 0.152, 0.036, 0.036, 3.4], [1.515, 0.0, 0.545, 0.144, 0.058, 0.062, 3.2], [1.548, 0.0, 0.615, 0.132, 0.070, 0.076, 3.0], [1.572, 0.0, 0.690, 0.116, 0.066, 0.080, 2.8], [1.592, 0.0, 0.745, 0.086, 0.044, 0.060, 2.6], [1.600, 0.0, 0.765, 0.020, 0.010, 0.014, 2.0]];
    let pad = pod(&rows, 150, 90).map(|p| {
        // ribs across the seat and up the back
        let u = -p.z;
        let v = (u + 0.9 * (p.y - 0.52).max(0.0)) / 0.036;
        let k = (v.rem_euclid(1.0) - 0.5).abs() * 2.0;
        let on = ease(1.270, 1.300, u) * ease(0.112, 0.100, p.x.abs()) * ease(0.480, 0.505, p.y);
        p - Vec3::new(0.0, 0.55, 0.45) * (0.006 * on * ease(0.70, 1.0, k))
    });
    b.sheet("seat", pad, Finish::Leather, 4.0, 4.6, &shell);
    b.bolt("seat", "seat frame ~", at(1.440, 0.120, 0.470), 6.0);
    b.bolt("seat", "seat cross tube", at(1.560, 0.060, 0.580), 6.0);
    let hump = pod(&[[1.560, 0.0, 0.735, 0.040, 0.040, 0.040, 2.2], [1.568, 0.0, 0.738, 0.120, 0.100, 0.090, 2.6], [1.610, 0.0, 0.752, 0.158, 0.122, 0.094, 2.9], [1.720, 0.0, 0.764, 0.170, 0.124, 0.070, 3.0], [1.880, 0.0, 0.774, 0.160, 0.100, 0.056, 2.9], [2.050, 0.0, 0.788, 0.130, 0.066, 0.046, 2.8], [2.200, 0.0, 0.806, 0.096, 0.034, 0.034, 2.7], [2.280, 0.0, 0.820, 0.074, 0.014, 0.020, 2.6], [2.296, 0.0, 0.823, 0.060, 0.006, 0.010, 2.4]], 120, 90);
    b.sheet("tail", hump, Finish::Paint, 2.8, 3.4, &shell);
    b.bolt("tail", "seat frame ~", at(1.700, 0.092, 0.720), 6.0);
    b.bolt("tail", "seat frame ~", at(1.980, 0.064, 0.748), 6.0);
    let cheek = |u: f32, h: f32| 0.172 - 0.030 * ease(0.560, 0.720, h) + 0.012 * ease(1.62, 1.36, u);
    b.sheet("tail side ~", panel(&[[1.300, 0.452], [1.360, 0.392], [1.520, 0.408], [1.640, 0.520], [1.760, 0.660], [1.900, 0.716], [1.860, 0.742], [1.640, 0.735], [1.560, 0.660], [1.500, 0.540], [1.420, 0.480]], cheek, 0.0028), Finish::Paint, 2.8, 1.0, &shell);
    b.bolt("tail side ~", "seat frame ~", at(1.500, 0.145, 0.470), 4.0);
    b.bolt("tail side ~", "seat frame ~", at(1.660, 0.120, 0.690), 4.0);
    let slit = |k: f32| { let (u, h) = (1.560 + 0.030 * k, 0.510 + 0.034 * k); panel(&[[u, h], [u + 0.012, h - 0.004], [u + 0.050, h + 0.072], [u + 0.038, h + 0.076]], |u, h| cheek(u, h) + 0.0030, 0.0008) };
    b.rides("tail side slits ~", slit(0.0).with(&slit(1.0)).with(&slit(2.0)), Finish::Black, 0.03, "tail side ~");
    b.rides("tail lamp", boxed(at(2.288, 0.0, 0.822), [0.062, 0.0060, 0.014], 0.004), Finish::RedLens, 0.15, "tail");
    b.rides("tail plate", boxed(Vec3::ZERO, [0.085, 0.055, 0.0015], 0.001).turned(bevy_math::Quat::from_rotation_x(-0.55)).moved(at(2.205, 0.0, 0.690)).with(&rod(at(2.190, 0.0, 0.700), at(2.120, 0.0, 0.765), 0.0090)), Finish::Black, 0.3, "tail");
    blinker(b, "rear blinker", at(2.170, 0.108, 0.790), at(1.0, 0.0, 0.0), 0.015, Finish::Black, "tail");
}
