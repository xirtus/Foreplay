// SPDX-License-Identifier: MPL-2.0
//! Grosgrain: a study for an electric roadster. A finned battery stands where the engine was, with
//! a cooler sticking out each side like a cylinder; an open beam floats over it from the bars to
//! the tail, on struts, and a shaft in a single arm turns the rear wheel.

use super::kit::{Fit, Head, Hull, Tread, Tubes, Tyre, cable, casting, hex, hexes, light_alloy, loft, outward, plastic};
use super::moto::{brake_disc, calliper, cast, clip_ons, panel, peg, post, rolling, screws, seen, stripe};
use super::shantung::carbon;
use super::{Cycle, Stand, Ways};
use crate::kit::{Bench, Car, Drives, Finish, Piece, Trim, at, blob, boxed, ellipse, rod, turned};
use crate::rig::Fix;
use crate::shape::{Mesh, ease, path, polygon, rounded};
use crate::works::glide;
use bevy_math::{Quat, Vec2, Vec3};
use std::f32::consts::TAU;

const HEAD: Head = Head::new(24.0, 0.100, 0.031);
const BASE: f32 = 1.500;
const FRONT: Tyre = Tyre { r: 0.300, wide: 0.120, bead: 0.2185, sag: 0.004, tread: Tread::Slick };
const REAR: Tyre = Tyre { r: 0.3275, wide: 0.200, bead: 0.2185, sag: 0.005, tread: Tread::Slick };
const PIVOT: [f32; 2] = [1.030, 0.345];

pub const CYCLE: Cycle = Cycle {
    car: Car {
        name: "grosgrain",
        trim: Trim { paint: [0.115, 0.115, 0.120], second: [0.74, 0.75, 0.76], metal: 0.90, seats: [0.030, 0.031, 0.034], carpet: [0.060, 0.063, 0.067] },
        weighs: 215.0,
        drives: Drives { low: true, top_speed: 60.0, to_sixty: 3.0, grip: 1.1, front_drive: 0.0, redline_rpm: 12_000.0, drag_area: 0.42, spring: 25_000.0 },
        make,
    },
    fit: Fit {
        seat: Vec3::new(0.0, 0.800, -1.055),
        grip: Vec3::new(0.300, 0.885, -0.330),
        peg: Vec3::new(0.215, 0.292, -1.120),
        head: Vec3::new(0.0, 0.80, -0.256),
        up: Vec3::new(0.0, 0.913_545, -0.406_737),
        cranks: None,
        springs: [0.110, 0.115],
    },
    ways: Ways { stand: Stand::Side, dirt: false, turns: None, fixed: false },
};

/// The battery's housing.
const CELLS: Hull = Hull(&[
    [0.100, 0.540, 0.940, 0.050, 5.0, 0.1], [0.112, 0.470, 0.980, 0.120, 7.0, 0.1], [0.165, 0.366, 0.990, 0.170, 9.0, 0.1], [0.250, 0.332, 0.980, 0.192, 10.0, 0.1], [0.330, 0.306, 0.950, 0.194, 10.0, 0.1], [0.420, 0.274, 0.900, 0.194, 10.0, 0.1], [0.500, 0.250, 0.878, 0.194, 10.0, 0.1], [0.550, 0.252, 0.890, 0.194, 10.0, 0.1], [0.600, 0.288, 0.930, 0.194, 10.0, 0.1], [0.650, 0.334, 0.962, 0.190, 10.0, 0.1], [0.700, 0.402, 0.890, 0.176, 9.0, 0.1], [0.735, 0.500, 0.826, 0.150, 8.0, 0.1], [0.758, 0.610, 0.790, 0.110, 6.0, 0.0], [0.764, 0.680, 0.760, 0.040, 4.0, 0.0],
]);

/// The beam: where, middle height, half width, up, down, squareness.
const BEAM: &[[f32; 7]] = &[
    [0.402, 0.000, 0.790, 0.050, 0.013, 0.016, 4.0], [0.414, 0.000, 0.793, 0.084, 0.030, 0.030, 4.4], [0.500, 0.000, 0.814, 0.100, 0.037, 0.035, 4.6], [0.600, 0.000, 0.842, 0.110, 0.037, 0.035, 4.6], [0.700, 0.000, 0.868, 0.116, 0.035, 0.035, 4.6], [0.755, 0.000, 0.876, 0.117, 0.035, 0.035, 4.6], [0.810, 0.000, 0.862, 0.117, 0.040, 0.041, 4.6], [0.900, 0.000, 0.812, 0.120, 0.045, 0.043, 4.6], [0.980, 0.000, 0.774, 0.126, 0.043, 0.041, 4.6], [1.050, 0.000, 0.762, 0.128, 0.037, 0.038, 4.6], [1.120, 0.000, 0.776, 0.126, 0.037, 0.038, 4.6], [1.200, 0.000, 0.814, 0.120, 0.037, 0.043, 4.6], [1.250, 0.000, 0.858, 0.114, 0.045, 0.054, 4.6], [1.300, 0.000, 0.886, 0.108, 0.048, 0.057, 4.6], [1.400, 0.000, 0.912, 0.092, 0.037, 0.046, 4.6], [1.470, 0.000, 0.932, 0.070, 0.022, 0.024, 4.4], [1.500, 0.000, 0.938, 0.050, 0.010, 0.011, 4.0],
];

fn make() -> (Vec<Piece>, Vec<Fix>) {
    let mut b = Bench::default();
    let x = Vec3::X;
    let (front, rear) = (at(0.0, 0.0, FRONT.hub()), at(BASE, 0.0, REAR.hub()));
    cells(&mut b);
    // head, struts and the knot where they meet
    let mut t = Tubes::new(Finish::Black, light_alloy());
    t.put(&mut b, "head tube", &[HEAD.axis(0.690), HEAD.axis(0.785)], 0.0300, 4.5);
    t.put(&mut b, "frame head stay ~", &[HEAD.axis(0.740) + at(0.028, 0.014, 0.0), at(0.330, 0.050, 0.715), at(0.420, 0.080, 0.690)], 0.0170, 3.4);
    t.braze(&mut b, 50.0);
    b.bolt("frame head stay ~", "battery housing", at(0.410, 0.090, 0.695), 45.0);
    b.bolt("frame head stay ~", "battery housing", at(0.345, 0.070, 0.690), 45.0);
    let knot = at(1.026, 0.118, 0.634);
    b.lump("frame knot ~", blob(Vec3::splat(0.026)).moved(knot).with(&rod(knot - x * 0.030, knot + x * 0.030, 0.015)).with(&hex(knot + x * 0.029, x, 0.010)).with(&rod(knot, at(0.930, 0.110, 0.625), 0.016)), Finish::Silver, 0.7, "frame knot ~");
    b.bolt("battery housing", "frame knot ~", at(0.932, 0.115, 0.625), 45.0);
    b.bolt("battery housing", "frame knot ~", at(0.955, 0.110, 0.630), 45.0);
    let mut s = Tubes::new(Finish::Carbon, carbon());
    s.put(&mut b, "frame strut fore ~", &[knot + at(-0.018, 0.0, 0.018), at(0.800, 0.100, 0.838)], 0.0090, 2.5);
    s.put(&mut b, "frame strut mid ~", &[knot + at(-0.004, -0.024, 0.024), at(0.850, 0.080, 0.812)], 0.0075, 2.5);
    s.put(&mut b, "frame strut aft ~", &[knot + at(0.018, 0.0, 0.016), at(1.290, 0.076, 0.846)], 0.0095, 2.5);
    for n in ["fore", "mid", "aft"] {
        b.weld(&format!("frame strut {n} ~"), "frame knot ~", 0.040, 0.01, 40.0);
        b.weld(&format!("frame strut {n} ~"), "seat beam", 0.050, 0.01, 30.0);
    }
    beam(&mut b);
    b.stage = 2;
    arm(&mut b, rear);
    b.stage = 3;
    fork(&mut b, front);
    b.stage = 4;
    wheels(&mut b, front, rear);
    b.stage = 5;
    coolers(&mut b);
    b.done()
}

fn cells(b: &mut Bench) {
    let x = Vec3::X;
    // flat faces meet in creases, as folded from sheet
    let mut skin = CELLS.mesh(200, 420);
    for p in &mut skin.points {
        let (u, h) = (-p.z, p.y);
        let face = [0.0, 0.52 * (h - 0.575 - 0.35 * (u - 0.72).abs()), 0.80 * (0.365 - u), 0.50 * (u - 0.800), 0.90 * (0.210 - h)].into_iter().fold(0.0, f32::max);
        p.x = p.x.clamp(face - 0.182, 0.182 - face);
    }
    b.sheet("battery housing", outward(skin.clone().thick(0.0040)), Finish::Paint, 5.0, 19.0, &light_alloy());
    b.lump("battery", loft(&[[0.420, 0.0, 0.400, 0.070, 0.120, 0.140, 5.0], [0.440, 0.0, 0.400, 0.108, 0.200, 0.250, 6.0], [0.800, 0.0, 0.400, 0.124, 0.240, 0.260, 6.0], [0.840, 0.0, 0.400, 0.090, 0.180, 0.200, 5.0]], 30, 60), Finish::Black, 84.0, "battery");
    for (u, h) in [(0.500f32, 0.540f32), (0.780, 0.560), (0.520, 0.200), (0.780, 0.200)] {
        b.bolt("battery housing", "battery", at(u, 0.140, h), 40.0);
        b.bolt("battery housing", "battery", at(u, -0.140, h), 40.0);
    }
    // upright ribs all round the front
    let edge = |h: f32| { let k: Vec<[f32; 2]> = CELLS.0.iter().map(|r| [r[0], r[1]]).collect(); glide(&k, h) };
    let rib = |p: Vec3| { let k = (-p.z - edge(p.y) - 0.006) / 0.021; let near = k.round().clamp(0.0, 6.0); (((k - near).abs() - 0.17) * 0.021).max(p.y - 0.700).max(0.140 - p.y).clamp(-0.02, 0.02) };
    b.rides("battery ribs", outward(skin.refine(0.006).offset(0.0080).keep(rib).thick(0.008)), Finish::Paint, 1.6, "battery housing");
    // the pack behind it, forged carbon between cooling plates
    b.lump("cell pack", casting(&[[0.850, 0.412], [0.850, 0.545], [0.985, 0.622], [1.080, 0.592], [1.165, 0.570], [1.172, 0.445], [1.080, 0.414]], -0.134, 0.134, 0.008, 0.0), Finish::Carbon, 12.0, "cell pack");
    let top = |u: f32| glide(&[[0.850, 0.545], [0.985, 0.622], [1.080, 0.592], [1.165, 0.570]], u);
    let plates = (0..5).fold(Mesh::default(), |m, i| { let u = 1.000 + 0.022 * i as f32; let (lo, hi) = (0.408, top(u) + 0.007); m.with(&boxed(at(u, 0.0, 0.5 * (lo + hi)), [0.146, 0.5 * (hi - lo), 0.0036], 0.002)) });
    b.inner("cell pack plates", plates, Finish::Iron, 1.0, "cell pack");
    b.inner("cell pack rim ~", cable(&[at(0.866, 0.138, 0.420), at(0.866, 0.138, 0.548), at(0.985, 0.138, 0.614)], 0.0050), Finish::Silver, 0.1, "cell pack");
    b.bolt("battery housing", "cell pack", at(0.875, 0.130, 0.460), 40.0);
    b.bolt("battery housing", "cell pack", at(0.875, 0.130, 0.530), 40.0);
    b.lump("motor", turned(at(0.985, 0.0, 0.270) - x * 0.120, x, &[[0.0, 0.0], [0.0, 0.098], [0.012, 0.106], [0.228, 0.106], [0.240, 0.098], [0.240, 0.0]], 64), Finish::Alloy, 24.0, "motor");
    b.bolt("battery housing", "motor", at(0.930, 0.110, 0.240), 45.0);
    b.bolt("battery housing", "motor", at(0.930, 0.110, 0.310), 45.0);
    b.bolt_once("motor", "cell pack", at(1.000, 0.0, 0.395), 30.0);
    // white shells wrap the motor below
    let out = |u: f32, h: f32| 0.189 - 0.045 * ease(0.230, 0.095, h) - 0.034 * ease(0.96, 1.08, u) + 0.010 * ease(0.62, 0.80, u) * ease(0.36, 0.22, h);
    b.sheet("shell ~", panel(&[[0.965, 0.404], [0.872, 0.406], [0.684, 0.300], [0.500, 0.286], [0.474, 0.268], [0.610, 0.098], [0.680, 0.092], [0.960, 0.108], [1.012, 0.155], [1.090, 0.254], [1.070, 0.290], [1.000, 0.300]], out, 0.0035), Finish::Second, 3.0, 1.2, &plastic());
    b.bolt("shell ~", "battery housing", at(0.720, 0.170, 0.250), 8.0);
    b.bolt("shell ~", "motor", at(0.960, 0.140, 0.250), 8.0);
    b.rides("shell slot ~", panel(&[[0.955, 0.290], [0.978, 0.290], [1.010, 0.180], [0.990, 0.176]], |u, h| out(u, h) + 0.001, 0.0012), Finish::Black, 0.02, "shell ~");
    b.rides("shell screws ~", screws(&[[0.560, 0.250], [0.900, 0.380], [0.700, 0.120], [0.920, 0.130]], 0.0060, out), Finish::Steel, 0.03, "shell ~");
    b.rides("shell belly", boxed(at(0.790, 0.0, 0.098), [0.120, 0.004, 0.170], 0.003), Finish::Black, 0.6, "battery housing");
}

/// A red block on each flank, and over it a white cooler cut like a gem, with a fan in its face.
fn coolers(b: &mut Bench) {
    let x = Vec3::X;
    b.sheet("cooler block ~", panel(&[[0.722, 0.490], [0.575, 0.556], [0.440, 0.500], [0.363, 0.330], [0.405, 0.278], [0.677, 0.296], [0.725, 0.338]], |u, h| { let k = [[0.722, 0.490], [0.575, 0.556], [0.440, 0.500], [0.363, 0.330], [0.405, 0.278], [0.677, 0.296], [0.725, 0.338]].map(Vec2::from); 0.180 + (-polygon(Vec2::new(u, h), &k, 0.0) * 0.9).clamp(0.0, 0.022) }, 0.004), Finish::Red, 3.0, 0.7, &plastic());
    b.bolt("cooler block ~", "battery housing", at(0.600, 0.182, 0.420), 14.0);
    b.bolt("cooler block ~", "battery housing", at(0.450, 0.182, 0.360), 14.0);
    let gem = [[0.592, 0.508], [0.412, 0.592], [0.286, 0.546], [0.236, 0.454], [0.348, 0.336], [0.515, 0.344], [0.575, 0.440]].map(Vec2::from);
    let edge = |u: f32, h: f32| -polygon(Vec2::new(u, h), &gem, 0.0);
    let c = Vec2::new(0.424, 0.452);
    // it leans out from the edge to a flat face round the fan
    let face = |u: f32, h: f32| 0.196 + (edge(u, h) * 1.05).clamp(0.0, 0.058);
    let hole = |p: Vec3, r: f32| (seen(p).distance(c) - r).clamp(-0.02, 0.02);
    let outline: Vec<[f32; 2]> = gem.iter().map(|p| p.to_array()).collect();
    b.sheet("cooler ~", panel(&outline, face, 0.0040).drop(|p| hole(p, 0.060)), Finish::Second, 3.0, 0.9, &plastic());
    b.bolt("cooler ~", "cooler block ~", at(0.540, 0.200, 0.440), 12.0);
    b.bolt("cooler ~", "cooler block ~", at(0.420, 0.200, 0.350), 12.0);
    b.rides("cooler neck ~", casting(&gem.iter().map(|p| (c + (*p - c) * 0.90).to_array()).collect::<Vec<_>>(), 0.160, 0.194, 0.006, 0.0), Finish::Black, 0.6, "cooler block ~");
    let f = at(c.x, 0.0, c.y);
    b.rides("cooler fan ring ~", turned(f + x * 0.226, x, &[[-0.014, 0.060], [0.024, 0.061], [0.029, 0.058], [0.024, 0.055], [-0.014, 0.055]], 80), Finish::Black, 0.1, "cooler ~");
    let mut fan = turned(f + x * 0.216, x, &[[0.0, 0.0], [0.0, 0.054], [0.002, 0.054], [0.003, 0.0]], 60);
    for i in 0..11 {
        let (s, k) = (i as f32 / 11.0 * TAU).sin_cos();
        let blade = boxed(Vec3::new(0.0, 0.034, 0.0), [0.0014, 0.018, 0.011], 0.001).turned(Quat::from_rotation_y(0.7));
        fan.add(&blade.map(|p| Vec3::new(p.x, p.y * k - p.z * s, p.y * s + p.z * k)).moved(f + x * 0.232));
    }
    b.rides("cooler fan ~", fan, Finish::Black, 0.2, "cooler ~");
    let hub = f + x * 0.246;
    let arms = turned(hub - x * 0.012, x, &[[0.0, 0.0], [0.0, 0.020], [0.014, 0.020], [0.018, 0.016], [0.018, 0.0]], 40)
        .with(&boxed(hub + at(-0.034, 0.0, -0.008), [0.005, 0.005, 0.032], 0.003))
        .with(&Mesh::sweep(&path(&[hub, hub + at(-0.032, 0.002, 0.012), hub + at(-0.070, 0.004, 0.006)], 0.006), &ellipse(0.006, 0.007, 16), true, false, |_| x, |_| 1.0));
    b.rides("cooler fan arms ~", arms, Finish::Second, 0.1, "cooler ~");
    b.rides("cooler fan nut ~", turned(hub + x * 0.005, x, &[[0.0, 0.0], [0.0, 0.0115], [0.004, 0.011], [0.004, 0.005], [0.001, 0.004], [0.001, 0.0]], 30), Finish::Black, 0.02, "cooler ~");
    b.rides("cooler vents ~", (0..2).fold(Mesh::default(), |m, i| { let k = i as f32 * 0.052; m.with(&stripe(&[[0.448 - k, 0.566 + 0.014 * i as f32 * 0.3], [0.410 - k * 0.9, 0.576 - 0.012 * i as f32]], 0.0065, |u, h| face(u, h) + 0.0012)) }), Finish::Black, 0.02, "cooler ~");
}

fn beam(b: &mut Bench) {
    let skin = loft(BEAM, 320, 200);
    // two windows from above: between the knees, and through the tail
    let hole = |p: Vec3| {
        let k = |a: f32, z: f32, half: f32, r: f32| rounded(Vec2::new(-p.z - 0.5 * (a + z), p.x), Vec2::new(0.5 * (z - a), half), r);
        k(0.480, 0.800, 0.066, 0.030).min(k(1.285, 1.410, 0.046, 0.022)).clamp(-0.02, 0.02)
    };
    let tip = |p: Vec3| (1.452 + 0.5 * (p.y - 0.93) + p.z).clamp(-0.02, 0.02);
    b.sheet("seat beam", outward(skin.clone().drop(hole).thick(0.0040)), Finish::Third, 4.0, 5.0, &carbon());
    let mid = |u: f32| { let k: Vec<[f32; 2]> = BEAM.iter().map(|r| [r[0], r[2]]).collect(); glide(&k, u) };
    let fine = skin.clone().refine(0.008).drop(hole);
    let under = |p: Vec3| (p.y - mid(-p.z) + 0.006).max(-tip(p) - 0.0).clamp(-0.02, 0.02);
    b.rides("seat beam edge", outward(fine.clone().offset(0.0010).keep(under).thick(0.0012)), Finish::Second, 0.3, "seat beam");
    b.rides("tail lamp", outward(fine.clone().offset(0.0020).keep(tip).thick(0.003)), Finish::RedLens, 0.2, "seat beam");
    // the pad is a thin skin that swells a little
    let pad = |p: Vec3| { let u = -p.z; (0.930 - u).max(u - 1.225).max(p.x.abs() - 0.106).max(mid(u) + 0.010 - p.y).clamp(-0.03, 0.03) };
    let n = fine.normals();
    let mut soft = fine;
    for (p, n) in soft.points.iter_mut().zip(&n) {
        *p += *n * (0.001 + 0.011 * ease(0.0, 0.024, -pad(*p)));
    }
    b.sheet("seat", outward(soft.keep(pad).thick(0.003)), Finish::Leather, 4.0, 0.9, &plastic());
    b.weld("seat", "seat beam", 0.030, 0.05, 1.0);
    let c = at(0.450, 0.0, 0.8335);
    let up = at(-0.27, 0.0, 1.0).normalize();
    b.rides("dash", boxed(Vec3::ZERO, [0.050, 0.004, 0.028], 0.004).turned(Quat::from_rotation_arc(Vec3::Y, up)).moved(c), Finish::Black, 0.3, "seat beam");
    b.rides("dash face", boxed(Vec3::Y * 0.0042, [0.044, 0.0006, 0.022], 0.0005).turned(Quat::from_rotation_arc(Vec3::Y, up)).moved(c), Finish::Dial, 0.05, "seat beam");
    // the beam's front end rests on the housing
    b.lump("frame beam foot ~", casting(&[[0.440, 0.690], [0.425, 0.790], [0.500, 0.800], [0.540, 0.715]], 0.060, 0.086, 0.006, 0.0), Finish::Silver, 0.5, "frame beam foot ~");
    b.bolt("frame beam foot ~", "battery housing", at(0.500, 0.085, 0.715), 40.0);
    b.bolt("frame beam foot ~", "battery housing", at(0.460, 0.085, 0.705), 40.0);
    b.bolt("frame beam foot ~", "seat beam", at(0.470, 0.076, 0.790), 40.0);
    b.bolt("frame beam foot ~", "seat beam", at(0.440, 0.072, 0.788), 40.0);
    b.rides("tail bracket ~", panel(&[[1.170, 0.774], [1.290, 0.842], [1.400, 0.884], [1.392, 0.872], [1.300, 0.812], [1.180, 0.752]], |_, _| 0.060, 0.012), Finish::Silver, 0.2, "seat beam");
}

/// The shaft runs in one arm on the left.
fn arm(b: &mut Bench, rear: Vec3) {
    let x = Vec3::X;
    let pivot = at(PIVOT[0], 0.0, PIVOT[1]);
    let mut a = Tubes::new(Finish::Paint, light_alloy());
    a.put(b, "swing arm pivot tube", &[pivot - x * 0.128, pivot + x * 0.128], 0.0340, 5.5);
    a.shaped(b, "swing arm", &[pivot + at(0.020, 0.105, 0.0), at(1.140, 0.134, 0.345), at(1.300, 0.142, 0.338), rear + at(-0.040, 0.140, 0.002)], [0.0360, 0.0600], 5.5);
    b.weld("swing arm", "swing arm pivot tube", 0.090, 0.02, 80.0);
    b.rides("swing arm drive case", turned(rear + x * 0.096, x, &[[0.0, 0.050], [0.0, 0.092], [0.010, 0.100], [0.070, 0.098], [0.084, 0.088], [0.086, 0.064], [0.076, 0.060], [0.066, 0.0]], 90), Finish::Paint, 3.4, "swing arm");
    // light falls through a wheel of slanted vanes in its middle
    let vanes = (0..34).fold(turned(rear + x * 0.166, x, &[[0.0, 0.018], [0.012, 0.019], [0.015, 0.022], [0.0, 0.024]], 40), |m, i| {
        let (s, k) = (i as f32 / 34.0 * TAU).sin_cos();
        let v = boxed(Vec3::new(0.0, 0.041, 0.0), [0.0060, 0.0185, 0.0009], 0.0006).turned(Quat::from_rotation_y(0.45)).turned(Quat::from_rotation_x(0.0)).map(|p| Vec3::new(p.x, p.y, p.z + 0.35 * (p.y - 0.022)));
        m.with(&v.map(|p| Vec3::new(p.x, p.y * k - p.z * s, p.y * s + p.z * k)).moved(rear + x * 0.172))
    });
    b.rides("swing arm vanes", vanes, Finish::Brushed, 0.3, "swing arm");
    b.rides("swing arm bolts", hexes(&(0..6).map(|i| { let (s, k) = ((i as f32 + 0.5) / 6.0 * TAU).sin_cos(); rear + Vec3::new(0.180, 0.078 * k, 0.078 * s) }).collect::<Vec<_>>(), x, 0.0050), Finish::Steel, 0.1, "swing arm");
    b.rides("swing arm inlay", panel(&[[1.130, 0.366], [1.320, 0.362], [1.385, 0.352], [1.385, 0.334], [1.320, 0.326], [1.130, 0.322]], |_, _| 0.178, 0.003), Finish::Black, 0.1, "swing arm");
    b.rides("swing arm rod", rod(at(1.180, 0.181, 0.344), at(1.390, 0.181, 0.342), 0.0085), Finish::Silver, 0.2, "swing arm");
    b.lump("swing arm axle", rod(pivot - x * 0.160, pivot + x * 0.160, 0.0130), Finish::Steel, 1.2, "swing arm axle");
    b.bolt("swing arm pivot tube", "swing arm axle", pivot + x * 0.110, 70.0);
    // the ears it turns in, with a silver ring round a black bore
    let ear = panel(&[[0.930, 0.300], [0.950, 0.400], [1.020, 0.408], [1.120, 0.446], [1.140, 0.430], [1.086, 0.350], [1.060, 0.290], [1.000, 0.270]], |_, _| 0.150, 0.016);
    b.sheet("frame ear ~", ear, Finish::Silver, 14.0, 1.0, &light_alloy());
    b.rides("frame ear ring ~", turned(pivot + x * 0.150, x, &[[0.0, 0.0], [0.0, 0.048], [0.012, 0.047], [0.016, 0.042], [0.014, 0.030], [0.008, 0.028], [0.008, 0.012], [0.012, 0.010], [0.012, 0.0]], 64), Finish::Alloy, 0.4, "frame ear ~");
    b.bolt("frame ear ~", "swing arm axle", pivot + x * 0.145, 70.0);
    b.bolt("frame ear ~", "motor", at(0.970, 0.130, 0.320), 60.0);
    b.bolt("frame ear ~", "motor", at(1.030, 0.130, 0.300), 60.0);
    b.bolt("frame ear ~", "cell pack", at(0.980, 0.138, 0.415), 40.0);
    let (low, up) = (at(1.160, 0.060, 0.375), at(1.060, 0.060, 0.560));
    b.lump("strut rear", rod(low, up, 0.018).with(&rod(low.lerp(up, 0.35), up, 0.027)), Finish::Black, 2.4, "strut rear");
    b.bolt_once("swing arm", "strut rear", at(1.160, 0.090, 0.370), 40.0);
    b.bolt_once("cell pack", "strut rear", at(1.070, 0.060, 0.540), 40.0);
}

/// Two broad blades that rise from the axle and meet over the wheel; links hold them to the head.
fn fork(b: &mut Bench, front: Vec3) {
    let x = Vec3::X;
    let blade = [[-0.026, 0.262], [-0.034, 0.306], [0.010, 0.420], [0.052, 0.560], [0.110, 0.650], [0.185, 0.735], [0.270, 0.790], [0.335, 0.780], [0.316, 0.710], [0.230, 0.640], [0.165, 0.570], [0.110, 0.470], [0.060, 0.350], [0.026, 0.266]];
    let out = |_: f32, h: f32| 0.112 + 0.024 * ease(0.42, 0.62, h) - 0.012 * ease(0.66, 0.79, h);
    b.lump("fork leg ~", panel(&blade, out, 0.022), Finish::Paint, 2.6, "fork leg ~");
    b.rides("fork leg line ~", stripe(&[[0.024, 0.420], [0.060, 0.540], [0.098, 0.590], [0.110, 0.560], [0.040, 0.380]], 0.0022, |u, h| out(u, h) + 0.0015), Finish::Red, 0.02, "fork leg ~");
    b.rides("fork leg edge ~", stripe(&[[0.034, 0.310], [0.066, 0.350], [0.112, 0.462], [0.170, 0.562], [0.232, 0.630], [0.290, 0.680]], 0.0075, |u, h| out(u, h) + 0.0012), Finish::Silver, 0.05, "fork leg ~");
    b.rides("fork leg eye ~", turned(front + x * 0.108, x, &[[0.0, 0.0], [0.0, 0.034], [0.014, 0.034], [0.018, 0.029], [0.018, 0.017], [0.012, 0.015], [0.012, 0.0]], 48), Finish::Silver, 0.3, "fork leg ~");
    b.lump("fork leg bridge", rod(at(0.225, -0.118, 0.700), at(0.225, 0.118, 0.700), 0.0200).with(&rod(at(0.300, -0.118, 0.752), at(0.300, 0.118, 0.752), 0.0160)), Finish::Black, 2.0, "fork leg bridge");
    for (u, h) in [(0.225f32, 0.700f32), (0.300, 0.752)] {
        b.bolt("fork leg ~", "fork leg bridge", at(u, 0.112, h), 60.0);
        b.bolt("fork leg ~", "fork leg bridge", at(u, 0.112, h - 0.012), 60.0);
    }
    post(b, HEAD, 0.076, 0.660, 0.800);
    b.lump("stem lower yoke", casting(&[[0.150, 0.690], [0.150, 0.716], [0.215, 0.730], [0.270, 0.705], [0.270, 0.670], [0.215, 0.670]], -0.070, 0.070, 0.006, 0.0), Finish::Black, 1.8, "stem lower yoke");
    b.bolt_once("stem lower yoke", "stem", HEAD.axis(0.690), 60.0);
    b.bolt_once("stem lower yoke", "stem", HEAD.axis(0.705), 60.0);
    b.bolt("stem lower yoke", "fork leg bridge", at(0.225, 0.060, 0.695), 60.0);
    b.bolt("stem upper yoke", "fork leg bridge", at(0.270, 0.070, 0.785), 50.0);
    clip_ons(b, HEAD, 0.076, 0.0215, 0.832, at(0.372, 0.362, 0.862), Finish::Black, [true, true]);
    b.rides("bar bracket ~", casting(&[[0.262, 0.800], [0.270, 0.852], [0.296, 0.862], [0.330, 0.800], [0.310, 0.790]], 0.100, 0.112, 0.004, 0.0), Finish::Silver, 0.2, "handlebar ~");
    // the lamp: a bright U, and ribs behind it that keep it cool
    let turn = [at(0.190, 0.088, 0.716), at(0.110, 0.084, 0.690), at(0.062, 0.062, 0.660), at(0.044, 0.030, 0.640), at(0.040, 0.0, 0.636)];
    let all: Vec<Vec3> = turn.iter().copied().chain(turn[..4].iter().rev().map(|p| Vec3::new(-p.x, p.y, p.z))).collect();
    b.rides("headlamp shell", Mesh::sweep(&path(&all, 0.005), &ellipse(0.013, 0.019, 24), true, false, |_| at(-0.55, 0.0, 0.85).normalize(), |t| 0.72 + 0.35 * (t * std::f32::consts::PI).sin()), Finish::Second, 0.5, "stem lower yoke");
    let lit: Vec<Vec3> = all.iter().map(|p| *p + at(-0.010, 0.0, 0.0125)).collect();
    b.rides("headlamp line", Mesh::sweep(&path(&lit, 0.005), &ellipse(0.0065, 0.0040, 18), true, false, |_| at(-0.55, 0.0, 0.85).normalize(), |_| 1.0), Finish::LampGlass, 0.1, "stem lower yoke");
    b.rides("headlamp ribs", (0..6).fold(boxed(at(0.135, 0.0, 0.664), [0.050, 0.012, 0.055], 0.006), |m, i| { let k = i as f32; m.with(&boxed(at(0.076 + 0.019 * k, 0.0, 0.672 + 0.0065 * k), [0.058, 0.016, 0.0036], 0.002)) }), Finish::Iron, 0.6, "stem lower yoke");
}

fn wheels(b: &mut Bench, front: Vec3, rear: Vec3) {
    let x = Vec3::X;
    let twin = |hub: [f32; 2], reach: f32, wide: [f32; 2], deep: f32| cast(5, hub, reach, wide, deep, 0.05).with(&cast(5, hub, reach, wide, deep, 0.115));
    rolling(b, "front", front, FRONT, 0.0455, &twin([0.046, 0.050], FRONT.bead - 0.015, [0.009, 0.007], 0.0130), Finish::Carbon, [4.4, 3.0], 0.110);
    rolling(b, "rear", rear, REAR, 0.0760, &twin([0.050, 0.070], REAR.bead - 0.016, [0.011, 0.008], 0.0170), Finish::Carbon, [6.6, 4.0], 0.092);
    // small white squares on the shoulders of the tyres
    for (end, c, t) in [("front", front, FRONT), ("rear", rear, REAR)] {
        let marks = (0..6).fold(Mesh::default(), |m, i| {
            let (s, k) = ((i as f32 + 0.3) / 6.0 * TAU).sin_cos();
            let r = 0.5 * (t.bead + t.r) + 0.006;
            m.with(&boxed(Vec3::ZERO, [0.0006, 0.0085, 0.0060], 0.0004).map(|p| Vec3::new(p.x, p.y * k - p.z * s, p.y * s + p.z * k)).moved(Vec3::new(0.0, r * k, r * s)))
        });
        // laid on the tyre: each corner goes out as far as the wall does there
        let wall: Vec<Vec3> = t.mesh().points;
        let side = |p: Vec3| { let r = p.y.hypot(p.z); wall.iter().filter(|q| (q.y.hypot(q.z) - r).abs() < 0.006).map(|q| q.x).fold(0.0f32, f32::max) };
        let mut marks = marks;
        let out: Vec<f32> = marks.points.iter().map(|p| side(*p)).collect();
        for (p, o) in marks.points.iter_mut().zip(out) {
            p.x += o + 0.0006;
        }
        b.inner(&format!("{end} wheel marks"), marks.both().moved(c), Finish::White, 0.01, &format!("{end} wheel"));
    }
    b.bolt("fork leg ~", "front wheel casting", front + x * 0.094, 80.0);
    b.bolt_once("swing arm", "rear wheel casting", rear + at(-0.040, 0.095, 0.040), 90.0);
    b.bolt_once("swing arm", "rear wheel casting", rear + at(-0.040, 0.095, -0.040), 90.0);
    for s in [1.0f32, -1.0] {
        let side = if s > 0.0 { "left" } else { "right" };
        brake_disc(b, "front", side, front, s * 0.072, [0.165, 0.120], Finish::Black, 8);
        let c = at(0.118, s * 0.072, 0.076);
        calliper(b, &format!("front brake {side}"), front + c, c.with_x(0.0), 0.052, 2, Finish::Black, &format!("fork leg {side}"));
    }
    brake_disc(b, "rear", "right", rear, -0.092, [0.130, 0.088], Finish::Black, 8);
    b.rides("rear brake arm", rod(at(1.060, -0.150, 0.345), rear + at(-0.120, -0.110, 0.030), 0.0090), Finish::Black, 0.4, "swing arm pivot tube");
    calliper(b, "rear brake", rear + at(-0.108, -0.092, 0.010), at(-0.108, 0.0, 0.010), 0.038, 1, Finish::Black, "swing arm pivot tube");
    b.rides("foot peg ~", peg(at(1.120, 0.172, 0.282), 0.082, 0.0110).with(&rod(at(1.055, 0.160, 0.300), at(1.120, 0.176, 0.282), 0.0085)), Finish::Black, 0.4, "frame ear ~");
    b.rides("foot pedal ~", cable(&[at(1.090, 0.180, 0.262), at(1.030, 0.200, 0.240), at(0.970, 0.206, 0.252)], 0.0060).with(&peg(at(0.970, 0.206, 0.252), 0.036, 0.0070)), Finish::Black, 0.2, "frame ear ~");
    b.rides("side stand", rod(at(0.700, 0.120, 0.100), at(0.930, 0.166, 0.098), 0.0100).with(&boxed(at(0.935, 0.168, 0.098), [0.018, 0.004, 0.014], 0.002)), Finish::Silver, 0.7, "battery housing");
}
