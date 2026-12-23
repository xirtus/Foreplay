// SPDX-License-Identifier: MPL-2.0
//! Houndstooth: a small upright saloon of the eighties with two doors, built to race: boxed-out
//! arches, four round lamps in a black band, a tall tail with a wing, a slanted four with four
//! throttles, struts in front and trailing arms behind.

use crate::chassis::Coupe;
use crate::hardtop::{Cabin, Cut, GAP};
use crate::kit::{Bench, Car, Drives, Finish, Piece, Trim, Tyre, boxed, rod, turned};
use crate::rig::Fix;
use crate::running::slant_four;
use crate::shape::{Mesh, ease, path};
use crate::tailor::*;
use crate::works::{bead, beam, glide, rim_of, smooth_max};
use bevy_math::{Quat, Vec2, Vec3};
use std::f32::consts::TAU;

pub const CAR: Car = Car {
    name: "houndstooth",
    trim: Trim { paint: [0.480, 0.012, 0.016], second: [0.03, 0.03, 0.03], metal: 0.0, seats: [0.050, 0.050, 0.054], carpet: [0.032, 0.032, 0.035] },
    weighs: 1200.0,
    drives: Drives { low: false, top_speed: 65.3, to_sixty: 6.7, grip: 0.92, front_drive: 0.0, redline_rpm: 7250.0, drag_area: 0.61, spring: 27_000.0 },
    make,
};

const FORM: Form = Form { skin: body, axle: 0.785, rear: 3.350, tail: 4.345 };
const TYRE: Tyre = Tyre { r: 0.3035, wide: 0.205, bead: 0.1905, hub: 0.296, blocks: false };

fn c(x: f32, y: f32, z: f32) -> Vec3 { FORM.c(x, y, z) }
fn r(p: Vec3) -> Vec3 { FORM.r(p) }

fn bow(y: f32) -> f32 { 0.040 * (y / 0.6).powi(2) + 0.045 * ease(0.62, 0.84, y) }
fn nose(y: f32, z: f32) -> f32 {
    // spoiler, bumper, then a step back to the lamps, which lean out toward the hood
    glide(&[[0.08, 0.120], [0.112, 0.020], [0.125, 0.012], [0.165, 0.030], [0.235, 0.034], [0.330, 0.020], [0.400, 0.004], [0.500, 0.002], [0.520, 0.010], [0.530, 0.072], [0.545, 0.088], [0.620, 0.078], [0.690, 0.060], [0.712, 0.058], [0.728, 0.075], [0.75, 0.13]], z) + bow(y)
}
fn tail(y: f32, z: f32) -> f32 {
    glide(&[[0.17, 4.18], [0.215, 4.285], [0.300, 4.325], [0.440, 4.344], [0.525, 4.342], [0.545, 4.325], [0.557, 4.275], [0.580, 4.262], [0.750, 4.250], [0.880, 4.236], [0.925, 4.222], [0.955, 4.185], [0.98, 4.09]], z) - 0.030 * (y / 0.6).powi(2) - 0.045 * ease(0.62, 0.83, y)
}
/// The crisp edge along the side, and the top of the wings above it.
fn crease(x: f32) -> f32 {
    glide(&[[0.0, 0.660], [0.30, 0.690], [1.00, 0.725], [2.00, 0.742], [3.00, 0.752], [4.30, 0.765]], x)
}
fn shoulder(x: f32) -> f32 {
    glide(&[[0.05, 0.722], [0.15, 0.738], [0.40, 0.768], [0.75, 0.805], [1.10, 0.846], [1.30, 0.864], [2.00, 0.872], [2.60, 0.877], [3.00, 0.884], [3.30, 0.900], [3.60, 0.925], [3.90, 0.930], [4.20, 0.928], [4.30, 0.922]], x)
}
fn deck(x: f32, y: f32) -> f32 {
    let hood = 0.016 * ease(0.50, 0.30, y) * ease(0.10, 0.60, x) * ease(1.25, 1.05, x) + 0.010 * ease(0.66, 0.5, y) * ease(1.25, 1.05, x);
    let lid = 0.022 * ease(0.70, 0.655, y) * ease(3.62, 3.80, x);
    shoulder(x) + hood + lid
}
fn flank(x: f32, z: f32) -> f32 {
    let plan = glide(&[[0.0, 0.755], [0.20, 0.782], [0.45, 0.796], [0.80, 0.803], [1.30, 0.806], [2.00, 0.808], [2.80, 0.808], [3.35, 0.804], [3.90, 0.792], [4.35, 0.765]], x);
    let k = crease(x);
    let fall = if z > k { -0.52 * (z - k) - 0.9 * (z - k).powi(2) } else { glide(&[[0.06, -0.060], [0.13, -0.034], [0.20, -0.028], [0.285, -0.026], [0.30, -0.014], [0.42, -0.004], [0.56, 0.0], [0.68, -0.002], [0.78, -0.006]], z) };
    // boxed arches: they step out of the side under the edge and run on into the bumpers
    let box_out = |a: f32, w: f32, far: f32| {
        let side = (x - a) * w;
        let along = if side > 0.0 { ease(far, 0.375, side) } else { ease(0.95, 0.80, -side) };
        along * ease(k - 0.004, k - 0.062, z) * (0.75 + 0.25 * ease(0.30, 0.55, z)) * if side > 0.31 { ease(0.272, 0.300, z) } else { 1.0 }
    };
    let out = 0.045 * box_out(FORM.axle, 1.0, 0.56).max(box_out(FORM.rear, -1.0, 0.60));
    // the bumpers stand a little proud of it, the skirts run between the wheels
    let bump = 0.008 * ease(0.528, 0.518, z) * ease(0.50, 0.44, x) + 0.008 * ease(0.556, 0.546, z) * ease(3.64, 3.72, x);
    let skirt = 0.012 * ease(0.292, 0.278, z) * ease(1.05, 1.12, x) * ease(3.05, 2.98, x);
    plan - 0.007 + fall + out + bump + skirt
}
fn roof_line(x: f32) -> f32 {
    glide(&[[1.60, 1.270], [1.75, 1.318], [1.95, 1.350], [2.20, 1.366], [2.50, 1.370], [2.80, 1.364], [3.05, 1.350], [3.20, 1.335], [3.4, 1.30]], x)
}
fn cabin(x: f32, y: f32, z: f32) -> f32 {
    let k = (y / 0.64).abs();
    let screen = (z - 0.872 - (x - 1.120 - 0.115 * k.powf(2.2)) * 0.700) * 0.82;
    let over = (z - roof_line(x) + 0.026 * k.powi(3)) * 0.98;
    let back = (z - 1.338 + (x - 3.150 - 0.020 * k.powi(2)) * 0.655) * 0.835;
    let side = (y - 0.737 + (z - 0.872) * 0.400 + 0.020 * ((z - 1.08) / 0.2).powi(2)) * 0.925;
    smooth_max(smooth_max(smooth_max(over, back, 0.022), screen, 0.020), side, 0.028)
}
fn body(q: Vec3) -> f32 {
    let ends = (nose(q.y, q.z) - q.x).max(q.x - tail(q.y, q.z)) * 0.80;
    let shell = smooth_max(q.y - flank(q.x, q.z), (q.z - deck(q.x, q.y)) * 0.97, 0.022);
    let shell = smooth_max(shell, ends, 0.018);
    if q.z < 0.75 || q.x < 1.0 || q.x > 3.95 { shell } else { smin(shell, cabin(q.x, q.y, q.z), 0.012) }
}

fn arch(q: Vec3) -> f32 {
    if q.y < 0.50 { return 0.3; }
    let hole = |a: f32| square(q.x, q.z, [a - 0.348, -0.40], [a + 0.348, 0.640], 0.330);
    hole(FORM.axle).min(hole(FORM.rear))
}
fn low(x: f32) -> f32 {
    glide(&[[0.0, 0.108], [0.44, 0.125], [1.10, 0.158], [2.0, 0.160], [3.05, 0.165], [3.68, 0.200], [4.1, 0.205], [4.4, 0.205]], x)
}
fn front(q: Vec3) -> f32 {
    if q.x > 0.8 { return 1.0; }
    (q.x - 0.55).max(q.z - 0.5265).min((q.x - 0.118 - bow(q.y)).max(q.z - 0.7125))
}
fn stern(q: Vec3) -> f32 {
    if q.x < 3.5 { return 1.0; }
    let face = 4.130 - 0.030 * (q.y / 0.6).powi(2) - 0.045 * ease(0.62, 0.83, q.y) - q.x;
    (3.60 - q.x).max(q.z - 0.5545).min(face.max(-boot(q) + GAP)).max(-0.3)
}
fn hood(q: Vec3) -> f32 {
    if q.z < 0.60 || q.x > 1.5 { return 1.0; }
    (q.x - 1.045 - 0.110 * (q.y / 0.64).powi(2)).max(q.y - 0.690 - 0.012 * q.x).max(0.7140 - q.z)
}
fn scuttle(q: Vec3) -> f32 {
    if q.z < 0.60 || q.x > 1.6 { return 1.0; }
    (1.045 + 0.110 * (q.y / 0.64).powi(2) - q.x).max(q.y - 0.690).max(q.x - 1.36)
}
fn door(q: Vec3) -> f32 {
    if q.y < 0.50 { return 1.0; }
    poly(q.x, q.z, &[[1.300, 0.292], [1.262, 0.50], [1.258, 0.80], [1.290, 0.876], [2.505, 0.884], [2.505, 0.292]], 0.008)
}
fn sill(q: Vec3) -> f32 {
    if q.y < 0.50 { return 1.0; }
    (1.120 - q.x).max(q.x - 3.010).max(q.z - 0.288)
}
fn roof(q: Vec3) -> f32 {
    if q.x < 1.25 || q.x > 3.90 { return 0.3; }
    let line = glide(&[[1.25, 0.880], [2.505, 0.886], [3.10, 0.894], [3.30, 0.912], [3.45, 0.946], [3.60, 0.975], [3.9, 0.990]], q.x);
    (line - q.z).min((q.x - 3.640).max(q.y - 0.60).max(0.90 - q.z))
}
fn shelf(q: Vec3) -> f32 {
    if q.x < 3.4 || q.x > 3.9 || q.z < 0.8 { return 1.0; }
    square(q.x, q.y, [3.50, -0.7], [3.735, 0.662], 0.004).max(-roof(q) + 0.001)
}
fn boot(q: Vec3) -> f32 {
    if q.x < 3.6 || q.z < 0.56 { return 1.0; }
    // the lid runs over the edge and down between the lamps
    let top = square(q.x, q.y, [3.735, -0.7], [4.60, 0.662], 0.010).max(0.785 - q.z);
    let face = (q.y - 0.432).max(0.600 - q.z).max(4.10 - q.x);
    top.min(face)
}
fn screen(q: Vec3) -> f32 {
    if q.z < 0.84 || q.x > 2.0 || q.x < 1.0 { return 1.0; }
    poly(q.x - 0.115 * (q.y / 0.64).abs().powf(2.2), q.y, &[[1.150, -0.1], [1.150, 0.668], [1.640, 0.522], [1.640, -0.1]], 0.030)
}
fn rear(q: Vec3) -> f32 {
    if q.z < 0.90 || q.x < 2.9 { return 1.0; }
    poly(q.x - 0.020 * (q.y / 0.64).powi(2), q.y, &[[3.190, -0.1], [3.190, 0.490], [3.635, 0.592], [3.635, -0.1]], 0.030)
}
fn glass(q: Vec3) -> f32 {
    if q.y < 0.40 || q.z < 0.8 { return 1.0; }
    poly(q.x, q.z, &[[1.430, 0.902], [1.760, 1.242], [1.810, 1.262], [2.462, 1.276], [2.470, 0.908]], 0.014)
}
fn quarter(q: Vec3) -> f32 {
    if q.y < 0.40 || q.z < 0.8 { return 1.0; }
    poly(q.x, q.z, &[[2.548, 1.276], [2.950, 1.264], [3.262, 0.948], [3.240, 0.916], [2.548, 0.908]], 0.018)
}

fn cut() -> Cut {
    Cut {
        coupe: Coupe {
            form: FORM, front: 0.255, wall: 1.150, post: 2.490, seat: 2.900, back: 4.130, floor: 0.215, cowl: 0.832, belt: 0.872, boot: 0.420,
            pillar: [[1.360, 0.690, 0.905], [1.560, 0.620, 1.090], [1.740, 0.555, 1.262]], quarter: [[3.010, 0.555, 1.290], [3.230, 0.610, 1.120], [3.550, 0.650, 0.950]],
            rails: 0.385, track: [1.412, 1.434], tyre: TYRE, kg: 0.70, brow: 0.655, bumpers: [[0.085, 0.380, 0.420], [4.300, 0.400, 0.430]],
        },
        cell: 0.0088, wide: 0.88, arch, low, nose: front, hood, scuttle, door, sill, roof, deck: shelf, boot, tail: stern, screen, rear, glass, quarter,
        vent: None, over: Finish::Paint, bright: false, behind: None, bed: None, cloth: (mild, 0.8),
    }
}

const LAMPS: [[f32; 3]; 2] = [[0.572, 0.617, 0.0715], [0.404, 0.617, 0.0660]];

fn face(b: &mut Bench, k: &Cut, nose: &Mesh, all: &Mesh) {
    let steel = mild();
    let mouth = |p: Vec3| { let q = r(p); poly(q.y, q.z, &[[-0.1, 0.5480], [0.648, 0.5480], [0.662, 0.6860], [-0.1, 0.6860]], 0.010) };
    b.stage = 7;
    b.sheet("nose panel", fold(nose.keep(|p| 0.5285 - p.y).drop(mouth), 0.002, 0.012).both(), Finish::Paint, 0.9, 4.0, &steel);
    // the bumper: one skin from arch to arch, spoiler and all
    let intake = |p: Vec3| { let q = r(p); poly(q.y, q.z, &[[-0.1, 0.185], [0.300, 0.185], [0.330, 0.268], [-0.1, 0.268]], 0.012).max(q.x - 0.4) };
    let fog = |p: Vec3| { let q = r(p); square(q.y, q.z, [0.440, 0.232], [0.600, 0.302], 0.008).max(q.x - 0.4) };
    let turn = |p: Vec3| { let q = r(p); square(q.y, q.z, [0.450, 0.352], [0.592, 0.402], 0.008).max(q.x - 0.4) };
    let skin = nose.keep(|p| p.y - 0.5245).drop(intake).drop(fog).drop(turn);
    b.sheet("front bumper", fold(skin, 0.002, 0.016).both(), Finish::Paint, 3.0, 6.5, &plastic());
    let hole = |z: &dyn Fn(Vec3) -> f32, both: bool| { let m = nose.keep(z); if both { rim_of(&m.both(), 320) } else { rim_of(&m, 140) } };
    b.rides("intake", funnel(&hole(&intake, true), c(0.0, 0.0, 0.226), [0.02, 0.06], Vec3::NEG_Z, 0.004, 0.110), Finish::Black, 0.4, "front bumper");
    b.rides("intake back", Mesh::grid(4, 40, |s, t| { let y = 0.36 * (2.0 * t - 1.0); c(0.165 + bow(y.abs()), y, 0.170 + 0.110 * s) }), Finish::Black, 0.3, "front bumper");
    let mut bars = Mesh::default();
    for z in [0.206f32, 0.226, 0.246] {
        bars.add(&bead(&(0..=30).map(|i| { let y = 0.31 * (i as f32 / 15.0 - 1.0); c(0.080 + bow(y.abs()), y, z) }).collect::<Vec<_>>(), 0.004, 0.003, false));
    }
    b.rides("intake bars", bars, Finish::Black, 0.2, "front bumper");
    for (n, z, y0, z0, hy, hz, f) in [("fog lamp", &fog as &dyn Fn(Vec3) -> f32, 0.520f32, 0.267f32, 0.080f32, 0.035f32, Finish::LampGlass), ("turn lamp", &turn, 0.521, 0.377, 0.071, 0.025, Finish::AmberLens)] {
        let at = FORM.front(y0, z0, 0.0);
        let d = Vec3::NEG_Z;
        b.rides(&format!("{n} bowl ~"), funnel(&hole(z, false), at, [0.05, 0.55], d, 0.006, 0.050), if n == "fog lamp" { Finish::Mirror } else { Finish::Silver }, 0.2, "front bumper");
        b.rides(&format!("{n} back ~"), boxed(at - Vec3::Z * 0.050, [hy * 0.5, hz * 0.5, 0.002], 0.001), Finish::Mirror, 0.1, "front bumper");
        let lens = nose.keep(z).map(|p| p - Vec3::Z * (0.006 + 0.0012 * ((p.x * 700.0).sin() * 0.5 + 0.5)));
        b.rides(&format!("{n} glass ~"), lens, f, 0.2, "front bumper");
        b.rides(&format!("{n} frame ~"), bead(&hole(z, false), 0.0030, 0.0030, true), Finish::Black, 0.05, "front bumper");
    }
    let strip = |z0: f32, z1: f32, from: f32, to: f32| all.keep(move |p| { let q = r(p); (z0 - q.z).max(q.z - z1).max(from - q.x).max(q.x - to) });
    b.rides("front bumper strip", strip(0.432, 0.464, -0.5, 0.415).offset(0.003).hem(0.002, 0.006, |p| p.x > 1e-4).both(), Finish::Black, 0.6, "front bumper");
    b.rides("front plate", boxed(c(-0.010, 0.0, 0.392), [0.260, 0.055, 0.0015], 0.002), Finish::White, 0.3, "front bumper");
    // the black band: a deep funnel, slats, and lamps standing in it
    b.stage = 8;
    let deep = |y: f32| 0.108 + bow(y.abs());
    b.sheet("grille surround", funnel(&hole(&mouth, true), c(0.0, 0.0, 0.617), [0.006, 0.02], Vec3::NEG_Z, 0.002, 0.048), Finish::Black, 1.5, 1.2, &plastic());
    b.sheet("grille", Mesh::grid(14, 100, |s, t| { let y = 0.652 * (2.0 * t - 1.0); c(deep(y) + 0.018, y, 0.545 + 0.145 * s) }), Finish::Black, 2.0, 1.4, &plastic());
    let mut fins = Mesh::default();
    for i in 0..9 {
        let z = 0.558 + 0.0148 * i as f32;
        for s in [1.0f32, -1.0] {
            fins.add(&bead(&(0..=16).map(|j| { let y = 0.095 + 0.240 * j as f32 / 16.0; c(deep(y) - 0.010, y * s, z) }).collect::<Vec<_>>(), 0.007, 0.0016, false));
        }
    }
    b.rides("grille slats", fins, Finish::Black, 0.6, "grille");
    for (n, l) in ["outer headlamp", "inner headlamp"].iter().zip(LAMPS) {
        round_lamp(b, n, c(deep(l[0]) - 0.014, l[0], l[1]), Vec3::new(0.02, 0.02, 1.0).normalize(), l[2], Finish::Black, "grille");
    }
    // two upright mouths with bright rings
    let mut rings = Mesh::default();
    let mut bars = Mesh::default();
    let mut walls = Mesh::default();
    for s in [1.0f32, -1.0] {
        let ring = |grow: f32, x: f32| (0..90).map(|i| {
            let (sn, cs) = (i as f32 / 90.0 * TAU).sin_cos();
            let e = |v: f32| v.signum() * v.abs().powf(0.26);
            let z = 0.6210 + (0.0745 + grow) * e(sn);
            c(x - 0.12 * (z - 0.62), s * (0.0455 + (0.0335 + grow) * e(cs)), z)
        }).collect::<Vec<_>>();
        rings.add(&bead(&ring(0.0, 0.050), 0.0055, 0.0042, true));
        let (a, z) = (ring(0.0, 0.052), ring(-0.002, 0.112));
        let w = Mesh::grid(3, 90, |u, t| { let i = (t * 90.0).round() as usize % 90; a[i].lerp(z[i], u) });
        walls.add(&if s > 0.0 { w } else { w.flipped() });
        for i in 0..6 {
            let y = s * (0.0455 + 0.0105 * (i as f32 - 2.5));
            bars.add(&beam(&[c(0.066, y, 0.553), c(0.058, y, 0.62), c(0.050, y, 0.688)], 0.0012, 0.008));
        }
    }
    b.rides("kidney rings", rings, Finish::Chrome, 0.4, "nose panel");
    b.rides("kidney walls", walls, Finish::Black, 0.3, "nose panel");
    b.rides("kidney bars", bars, Finish::Black, 0.3, "nose panel");
    b.sheet("bumper beam", beam(&[c(0.170, -0.60, 0.420), c(0.095, 0.0, 0.420), c(0.170, 0.60, 0.420)], 0.018, 0.040), Finish::Under, 2.0, 7.5, &hot());
    for (x, y, reach, kn) in [("bumper beam", "front bumper bracket ~", 0.10, 16.0), ("front bumper", "bumper beam", 0.12, 3.0), ("front bumper", "front wing ~", 0.03, 2.5), ("front bumper", "nose panel", 0.05, 2.5), ("nose panel", "front wing ~", 0.03, 5.0), ("nose panel", "radiator support", 0.16, 6.0), ("grille surround", "nose panel", 0.03, 2.5), ("grille", "grille surround", 0.05, 2.5)] {
        b.weld(x, y, reach, 0.05, kn);
    }
    let _ = k;
}

fn stern_parts(b: &mut Bench, k: &Cut, tail: &Mesh, all: &Mesh) {
    let steel = mild();
    let lamp = |p: Vec3| { let q = r(p); square(q.y, q.z, [0.440, 0.612], [1.0, 0.766], 0.006).max(4.128 - q.x) };
    b.stage = 5;
    b.sheet("tail panel", fold(tail.keep(|p| 0.5570 - p.y).drop(lamp), 0.002, 0.012).both(), Finish::Paint, 0.9, 5.0, &steel);
    b.stage = 8;
    b.sheet("rear bumper", fold(tail.keep(|p| p.y - 0.5525), 0.002, 0.016).both(), Finish::Paint, 3.0, 7.0, &plastic());
    let strip = all.keep(|p| { let q = r(p); (0.452 - q.z).max(q.z - 0.484).max(3.735 - q.x) });
    b.rides("rear bumper strip", strip.offset(0.003).hem(0.002, 0.006, |p| p.x > 1e-4).both(), Finish::Black, 0.6, "rear bumper");
    b.sheet("rear bumper beam", beam(&[c(4.180, -0.58, 0.430), c(4.270, 0.0, 0.430), c(4.180, 0.58, 0.430)], 0.018, 0.040), Finish::Under, 2.0, 7.0, &hot());
    // a lip hanging under the bumper
    b.rides("rear lip", bead(&(0..=60).map(|i| { let y = 0.70 * (i as f32 / 30.0 - 1.0); c(4.268 - 0.030 * (y / 0.6f32).powi(2) - 0.045 * ease(0.62, 0.83, y.abs()), y, 0.190) }).collect::<Vec<_>>(), 0.030, 0.006, false), Finish::Paint, 0.5, "rear bumper");
    // lamps wrapped round the corners: amber, red, and a clear piece by the lid
    let glow = all.keep(lamp);
    b.sheet("tail lamp housing ~", glow.clone().offset(-0.028).hem(0.002, 0.003, |_| true), Finish::Silver, 2.0, 1.2, &plastic());
    let edge = |p: &Vec3| { let q = r(*p); q.y + (4.232 - q.x).max(0.0) };
    let ribs = |m: Mesh| m.map(|p| p - FORM.out(p) * (0.0012 * ((p.y * 560.0).sin() * 0.5 + 0.5)));
    for (n, a, z, f) in [("reversing lamp ~", 0.4455f32, 0.505f32, Finish::LampGlass), ("tail lamp ~", 0.508, 0.650, Finish::RedLens), ("rear turn lamp ~", 0.653, 1.2, Finish::AmberLens)] {
        let piece = glow.keep(|p| { let u = edge(&p); let q = r(p); (a - u).max(u - z).max(0.6165 - q.z).max(q.z - 0.7615).max(4.133 - q.x) });
        b.rides(n, ribs(piece).offset(0.002).hem(0.0025, 0.012, |_| true), f, 0.3, "tail lamp housing ~");
    }
    b.rides("tail lamp gasket ~", bead(&rim_of(&all.keep(|p| lamp(p) - 0.001), 300), 0.0028, 0.0028, true), Finish::Rubber, 0.1, "tail panel");
    let plate = FORM.back(0.0, 0.690, 0.006);
    b.rides("rear plate", boxed(plate, [0.260, 0.055, 0.0015], 0.002), Finish::White, 0.3, "boot lid");
    b.rides("plate lamps", boxed(FORM.back(0.12, 0.772, 0.004), [0.030, 0.008, 0.010], 0.004).both(), Finish::Black, 0.1, "boot lid");
    b.rides("boot lock", turned(FORM.back(0.0, 0.800, 0.0), Vec3::NEG_Z, &[[0.0, 0.012], [0.006, 0.011], [0.008, 0.0]], 28), Finish::Black, 0.1, "boot lid");
    // the wing: a blade across with its ends turned down onto the lid
    let line = path(&[[0.628, 0.930], [0.624, 0.985], [0.612, 1.030], [0.580, 1.052], [0.45, 1.062], [0.0, 1.066], [-0.45, 1.062], [-0.580, 1.052], [-0.612, 1.030], [-0.624, 0.985], [-0.628, 0.930]].map(|p| c(4.190, p[0], p[1])), 0.014);
    let foil: Vec<Vec2> = (0..36).map(|i| {
        let (s, k) = (i as f32 / 36.0 * TAU).sin_cos();
        // round ahead, sharp behind
        Vec2::new(0.0125 * s * (0.62 + 0.38 * k), 0.090 * k)
    }).collect();
    let wing = Mesh::sweep(&line, &foil, true, false, |_| Vec3::Z, |_| 1.0).map(|p| {
        // it climbs toward the back, and its feet reach forward along the lid
        let up = ease(0.95, 1.05, p.y);
        Vec3::new(p.x, p.y + up * (4.190 - 4.10 - 0.09 - (p.z - (FORM.axle - 4.190))) * 0.07, p.z)
    });
    b.rides("tail wing", wing, Finish::Paint, 3.2, "boot lid");
    for (x, y, reach, kn) in [("rear bumper beam", "rear bumper bracket ~", 0.12, 16.0), ("rear bumper", "rear bumper beam", 0.14, 3.0), ("rear bumper", "quarter panel ~", 0.03, 2.5), ("rear bumper", "tail panel", 0.05, 2.5), ("tail panel", "quarter panel ~", 0.03, 6.0), ("tail panel", "lower back", 0.20, 6.0), ("tail lamp housing ~", "tail panel", 0.05, 2.5)] {
        b.weld(x, y, reach, 0.05, kn);
    }
    let _ = k;
}

fn trim(b: &mut Bench, k: &Cut, all: &Mesh) {
    b.stage = 6;
    // flat black pull in a tray
    let at = |x: f32, z: f32, o: f32| FORM.side(x, z, o);
    b.rides("door handle ~", beam(&[at(2.330, 0.782, 0.010), at(2.400, 0.783, 0.013), at(2.462, 0.784, 0.010)], 0.006, 0.013).with(&turned(at(2.440, 0.735, 0.0), Vec3::X, &[[0.0, 0.010], [0.003, 0.009], [0.004, 0.0]], 24)), Finish::Black, 0.4, "front door ~");
    k.mirror(b, 1.455, 0.892, Finish::Paint, false);
    // black sail between mirror and pillar, black post between the panes
    let chip = |z: &dyn Fn(Vec3) -> f32, off: f32| k.plate(all, z, off);
    b.rides("mirror sail ~", chip(&|q| poly(q.x, q.z, &[[1.372, 0.893], [1.430, 0.948], [1.436, 0.893]], 0.002).max(0.4 - q.y), 0.0015), Finish::Black, 0.1, "roof");
    b.rides("window post ~", chip(&|q| square(q.x, q.z, [2.466, 0.898], [2.552, 1.276], 0.004).max(0.4 - q.y), 0.0010), Finish::Black, 0.2, "roof");
    b.rides("repeater ~", chip(&|q| square(q.x, q.z, [1.140, 0.600], [1.200, 0.622], 0.005).max(0.6 - q.y), 0.004), Finish::Amber, 0.05, "front wing ~");
    let m = at(3.700, 0.690, 0.0);
    let hatch: Vec<Vec3> = (0..72).map(|i| { let (s, c) = (i as f32 / 72.0 * TAU).sin_cos(); let e = |v: f32| v.signum() * v.abs().powf(0.35); let r = r(m); at(r.x + 0.078 * e(c), r.z + 0.072 * e(s), 0.0004) }).map(flip).collect();
    b.rides("fuel flap gap", bead(&hatch, 0.0014, 0.0010, true), Finish::Black, 0.05, "quarter panel right");
    let mut vents = Mesh::default();
    for s in [1.0f32, -1.0] {
        for i in 0..30 {
            let y = 0.06 + 0.0165 * i as f32;
            let x = 1.075 + 0.110 * (y / 0.64).powi(2);
            let (p, q) = (FORM.top(x, y, 0.0005), FORM.top(x + 0.034, y, 0.0005));
            vents.add(&beam(&[Vec3::new(p.x * s, p.y, p.z), Vec3::new(q.x * s, q.y, q.z)], 0.0045, 0.0008));
        }
    }
    b.stage = 7;
    b.rides("scuttle vents", vents, Finish::Black, 0.1, "scuttle panel");
    wipers(b, &[[[0.46, 0.012], [-0.08, 0.075]], [[-0.06, 0.012], [-0.56, 0.100]]], |y, h| {
        let p = FORM.top(1.125 + 0.115 * (y / 0.64f32).abs().powf(2.2) + 0.82 * h, y.abs(), 0.010);
        Vec3::new(y, p.y, p.z)
    }, "scuttle panel");
    let a = FORM.top(3.950, 0.705, 0.0);
    b.rides("aerial", turned(Vec3::new(a.x, a.y - 0.004, a.z), Vec3::Y, &[[0.0, 0.012], [0.010, 0.009], [0.018, 0.003], [0.30, 0.0016], [0.52, 0.0010], [0.53, 0.0]], 16), Finish::Black, 0.1, "quarter panel left");
}

fn flip(p: Vec3) -> Vec3 { Vec3::new(-p.x, p.y, p.z) }

/// A net of thin spokes, half leaning one way and half the other, on a deep barrel.
fn net_wheel(half: f32) -> (Mesh, Mesh) {
    let mut m = barrel(TYRE.bead, half);
    let (r0, r1) = (0.046, 0.1660);
    let n = 20;
    for i in 0..n {
        for s in [1.0f32, -1.0] {
            let a0 = (i as f32 + 0.5 * (s * 0.5 + 0.5)) / n as f32 * TAU;
            let l: Vec<Vec3> = (0..=22).map(|j| {
                let t = j as f32 / 22.0;
                let q = r0 + (r1 - r0) * t;
                let a = a0 + s * 0.42 * (t - 0.5) * (1.0 - 0.25 * t);
                let out = glide(&[[0.0, 0.034], [0.25, 0.041], [0.6, 0.043], [0.9, 0.036], [1.0, 0.030]], t);
                Vec3::new(half - 0.040 + out + 0.0008 * s, q * a.cos(), q * a.sin())
            }).collect();
            m.add(&Mesh::sweep(&l, &[[-0.0030, 0.0010], [-0.0018, 0.0028], [0.0018, 0.0028], [0.0030, 0.0010], [0.0036, -0.0110], [-0.0036, -0.0110]].map(Vec2::from), true, false, |_| Vec3::X, |_| 1.0));
        }
    }
    // hub dish with five sunk nuts, ring where the spokes meet the barrel
    m.add(&turned(Vec3::X * (half - 0.040), Vec3::X, &[[-0.010, 0.060], [0.026, 0.058], [0.034, 0.050], [0.028, 0.044], [0.026, 0.0]], 72));
    m.add(&Mesh::lathe(&[[half - 0.026, 0.1610], [half - 0.008, 0.1625], [half - 0.004, 0.1660], [half - 0.010, 0.1705], [half - 0.030, 0.1720]].map(Vec2::from), 140));
    let mut nuts = turned(Vec3::X * (half - 0.014), Vec3::X, &[[0.0, 0.026], [0.012, 0.025], [0.016, 0.018], [0.017, 0.0]], 40);
    for i in 0..5 {
        let (s, k) = (i as f32 / 5.0 * TAU).sin_cos();
        nuts.add(&turned(Vec3::new(half - 0.016, 0.0355 * k, 0.0355 * s), Vec3::X, &[[0.0, 0.0070], [0.010, 0.0068], [0.012, 0.0]], 6));
    }
    (m, nuts)
}

pub(crate) fn wheels(b: &mut Bench) {
    let (net, nuts) = net_wheel(0.089);
    b.stage = 10;
    for (axle, x, track) in [("front", FORM.axle, 1.412f32), ("rear", FORM.rear, 1.434)] {
        shoe(b, axle, &format!("{axle} ~ corner"), c(x, track * 0.5, TYRE.hub), TYRE, (net.clone(), Finish::Silver), vec![("nuts", nuts.clone(), Finish::Steel)], [9.0, 7.5]);
    }
}

fn cabin_parts(b: &mut Bench, k: &Cut) {
    let axis = Vec3::new(0.0, 0.40, -0.92).normalize();
    k.furnish(b, &Cabin {
        seat: [1.700, 0.345, 0.480],
        bucket: Bucket { front: Vec3::ZERO, wide: 0.250, tall: 0.560, lean: 0.190, sewn: Sewn::Across, rest: Rest::OnPosts, hug: 0.050, kg: 18.0 },
        back: [2.440, 0.480],
        dash: &[[1.260, 0.848], [1.340, 0.872], [1.430, 0.880], [1.490, 0.872], [1.512, 0.852], [1.500, 0.825], [1.478, 0.790], [1.468, 0.700], [1.480, 0.660], [1.500, 0.630], [1.490, 0.590], [1.430, 0.555], [1.340, 0.540]],
        dash_wide: 0.655, dash_finish: Finish::Black,
        helm: Helm { at: c(1.640, 0.345, 0.790), axis, r: 0.190, grip: 0.0150, spokes: &[0.0, 2.05, -2.05], broad: 0.030, slot: false, flat: 0.0, rim: Finish::Leather, arms: Finish::Leather, pad: 0.075 },
        pedals: 3,
    });
    let on = |y: f32, z: f32, d: f32| c(1.478 - (0.79 - z) * 0.05 + 0.035 * (y / 0.655f32).powi(4) + d, y, z);
    // hood over the dials, open toward the driver
    let brow = |t: f32| { let u = 2.0 * t - 1.0; [0.345 + 0.225 * u, 0.905 - 0.030 * u.powi(4) - 0.075 * ease(0.86, 1.0, u.abs())] };
    let cowl = Mesh::grid(22, 70, |s, t| { let [y, z] = brow(t); let u = (2.0 * t - 1.0f32).abs(); c(1.380 + 0.165 * s, y, 0.862 + (z - 0.862) * ease(0.0, 0.6, s) - 0.006 * ease(0.85, 1.0, s) - 0.012 * u.powi(6)) });
    b.rides("dial hood", cowl.hem(0.004, 0.018, |_| true), Finish::Black, 1.0, "dash");
    let cluster = Mesh::grid(10, 40, |s, t| on(0.345 + 0.205 * (2.0 * t - 1.0), 0.742 + 0.136 * s, 0.006 + 0.030 * (1.0 - s)));
    b.rides("dial panel", cluster.hem(0.002, 0.010, |_| true), Finish::Black, 0.8, "dash");
    let face = |y: f32, z: f32, r: f32, reads: f32| Dial { at: on(y, z, 0.022), r, reads };
    dials(b, "dials", &[face(0.410, 0.820, 0.048, 0.08), face(0.292, 0.820, 0.048, 0.12), face(0.495, 0.806, 0.027, 0.60), face(0.208, 0.806, 0.027, 0.45)], Vec3::new(0.0, 0.22, -0.97).normalize(), Finish::Black, 0.008, "dash");
    // middle of the dash, turned a little to the driver: vents, heater, radio
    let q = Quat::from_rotation_y(-0.16);
    let mid = on(0.010, 0.735, 0.020);
    let block = |x: f32, z: f32, d: f32, half: [f32; 3], r: f32| boxed(Vec3::ZERO, half, r).moved(Vec3::new(x, z, -d)).turned(q).moved(mid);
    b.rides("centre stack", block(0.0, 0.0, 0.0, [0.112, 0.120, 0.030], 0.010), Finish::Black, 2.0, "dash");
    let mut slats = Mesh::default();
    for s in [0.054f32, -0.054] {
        for i in 0..6 { slats.add(&block(s, 0.064 + 0.0082 * i as f32, 0.031, [0.046, 0.0014, 0.005], 0.001)); }
    }
    b.rides("vents", slats, Finish::Rubber, 0.2, "dash");
    b.rides("radio", block(0.0, 0.012, 0.031, [0.090, 0.024, 0.003], 0.002).with(&block(0.0, -0.045, 0.031, [0.090, 0.024, 0.003], 0.002)), Finish::Dial, 1.4, "dash");
    let mut keys = Mesh::default();
    for i in 0..6 { keys.add(&block(-0.060 + 0.022 * i as f32, 0.004, 0.035, [0.008, 0.005, 0.002], 0.001)); }
    for i in 0..3 { let p = mid + q * Vec3::new(-0.062 + 0.062 * i as f32, -0.045, -0.033); keys.add(&turned(p, q * Vec3::NEG_Z, &[[0.0, 0.016], [0.012, 0.014], [0.014, 0.0]], 28)); }
    b.rides("radio keys", keys, Finish::Rubber, 0.1, "dash");
    b.rides("radio lines", block(0.030, 0.022, 0.0348, [0.034, 0.0055, 0.0005], 0.0004), Finish::Amber, 0.02, "dash");
    b.rides("glove box lid", Mesh::grid(10, 50, |s, t| on(-0.590 + 0.440 * t, 0.655 + 0.110 * s, 0.006)).hem(0.003, 0.010, |_| true), Finish::Black, 1.0, "dash");
    let mut out = Mesh::default();
    for s in [1.0f32, -1.0] {
        for i in 0..6 { out.add(&boxed(on(0.605 * s, 0.800 + 0.0078 * i as f32, 0.008), [0.036, 0.0013, 0.006], 0.001)); }
    }
    b.rides("side vents", out, Finish::Rubber, 0.1, "dash");
    k.console(b, &[[1.480, 0.560], [1.560, 0.500], [1.660, 0.462], [1.900, 0.446], [2.150, 0.446], [2.330, 0.452], [2.350, 0.410]], 0.092, 1.700, Finish::Black);
    let h = c(1.980, 0.030, 0.480);
    b.rides("handbrake", rod(h, h + Vec3::new(0.0, 0.030, 0.0), 0.012).with(&beam(&[c(2.130, 0.030, 0.462), c(1.960, 0.030, 0.500)], 0.011, 0.012)).with(&turned(c(1.965, 0.030, 0.499), Vec3::new(0.0, 0.22, 0.97).normalize(), &[[0.0, 0.0125], [0.012, 0.008], [0.020, 0.007], [0.022, 0.0]], 20)), Finish::Black, 0.8, "front floor");
}

fn make() -> (Vec<Piece>, Vec<Fix>) {
    let mut b = Bench::default();
    let k = cut();
    k.coupe.build(&mut b);
    k.coupe.stiffen(&mut b, 1.4);
    b.stage = 4;
    let manifold = slant_four(&mut b, &FORM, [0.830, k.coupe.floor + 0.155], 0.50);
    k.coupe.gearbox(&mut b, 1.055, 0.92, 38.0);
    k.coupe.bay(&mut b, 0.045);
    k.coupe.struts(&mut b, 0.140);
    k.coupe.trailing(&mut b, 0.141, 0.85);
    k.coupe.mounts(&mut b);
    k.coupe.single_exhaust(&mut b, manifold, 1.0, 0.027);
    k.coupe.tank(&mut b);
    wheels(&mut b);
    let s = k.dress(&mut b);
    face(&mut b, &k, &s.nose, &s.all);
    stern_parts(&mut b, &k, &s.tail, &s.all);
    trim(&mut b, &k, &s.all);
    cabin_parts(&mut b, &k);
    k.hang(&mut b);
    k.coupe.firm_doors(&mut b, "front door ~", ("hinge post ~", k.coupe.wall + 0.215), ("lock post ~", k.coupe.post - 0.005));
    b.done()
}
