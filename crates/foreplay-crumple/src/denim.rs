// SPDX-License-Identifier: MPL-2.0
//! Denim: a big two-door of 1970 with a bright loop for a face, a roof that runs out into two
//! sails, hips like a bottle, and a white band round its tail.

use crate::chassis::Coupe;
use crate::hardtop::{Cabin, Cut, GAP};
use crate::kit::{Bench, Car, Drives, Finish, Piece, Trim, Tyre, boxed, turned};
use crate::rig::Fix;
use crate::shape::{Curve, Mesh, ease};
use crate::tailor::*;
use crate::works::{bead, beam, cast_wheel, glide, rim_of, smooth_max};
use bevy_math::{Vec2, Vec3};

pub const CAR: Car = Car {
    name: "denim",
    trim: Trim { paint: [0.012, 0.085, 0.300], second: [0.78, 0.78, 0.75], metal: 0.55, seats: [0.62, 0.60, 0.55], carpet: [0.035, 0.045, 0.080] },
    weighs: 1750.0,
    drives: Drives { low: false, top_speed: 58.0, to_sixty: 6.4, grip: 0.82, front_drive: 0.0, redline_rpm: 5200.0, drag_area: 0.98, spring: 27_000.0 },
    make,
};

const FORM: Form = Form { skin: body, axle: 0.955, rear: 3.927, tail: 5.300 };
const TYRE: Tyre = Tyre { r: 0.342, wide: 0.205, bead: 0.1830, hub: 0.332, blocks: false };

fn c(x: f32, y: f32, z: f32) -> Vec3 { FORM.c(x, y, z) }
fn r(p: Vec3) -> Vec3 { FORM.r(p) }

fn nose(y: f32, z: f32) -> f32 {
    glide(&[[0.24, 0.420], [0.29, 0.300], [0.34, 0.200], [0.40, 0.120], [0.445, 0.080], [0.50, 0.052], [0.62, 0.036], [0.72, 0.042], [0.750, 0.062], [0.80, 0.160]], z) + 0.085 * (y / 0.93).powi(4)
}
fn tail(y: f32, z: f32) -> f32 {
    glide(&[[0.34, 5.05], [0.44, 5.165], [0.50, 5.225], [0.56, 5.262], [0.68, 5.282], [0.72, 5.272], [0.86, 5.222], [0.93, 5.192], [0.965, 5.150], [1.0, 5.05]], z) - 0.075 * (y / 0.93).abs().powf(3.2)
}

/// The edge along the top of the side, nose to tail.
fn shoulder(x: f32) -> f32 {
    glide(&[[0.03, 0.735], [0.10, 0.752], [0.30, 0.783], [0.60, 0.828], [1.00, 0.872], [1.50, 0.900], [1.80, 0.922], [2.30, 0.940], [2.80, 0.957], [3.20, 0.985], [3.60, 1.008], [4.00, 1.014], [4.40, 1.006], [5.00, 0.985], [5.20, 0.970], [5.30, 0.960]], x)
}
fn deck(x: f32, y: f32) -> f32 {
    let hood = 0.014 * ease(1.62, 1.35, x) * (ease(0.47, 0.36, y) * ease(0.20, 0.70, x) * 1.5 - ease(0.80, 0.66, y));
    shoulder(x) + hood + 0.012 * ease(1.4, 1.7, x) * ease(2.4, 1.9, x) * ease(0.7, 0.2, y) - 0.022 * ease(3.6, 4.2, x) * ease(0.86, 0.60, y)
}
fn flank(x: f32, z: f32) -> f32 {
    let plan = glide(&[[0.0, 0.900], [0.30, 0.930], [0.60, 0.948], [0.95, 0.957], [1.35, 0.952], [1.80, 0.938], [2.30, 0.931], [2.80, 0.940], [3.30, 0.962], [3.75, 0.973], [4.30, 0.968], [4.80, 0.944], [5.30, 0.905]], x);
    let fall = glide(&[[0.16, -0.110], [0.24, -0.068], [0.32, -0.040], [0.42, -0.018], [0.56, 0.0], [0.66, 0.002], [0.76, -0.008], [0.84, -0.026], [0.92, -0.056], [1.00, -0.100], [1.08, -0.160]], z);
    let lip = |a: f32, h: f32| { let d = Vec2::new(x - a, z - 0.28).length(); 0.012 * ease(h + 0.13, h + 0.01, d) };
    plan + fall + lip(FORM.axle, 0.375).max(lip(FORM.rear, 0.44))
}

fn roof_line(x: f32) -> f32 {
    glide(&[[1.90, 1.235], [2.05, 1.292], [2.25, 1.326], [2.50, 1.342], [2.75, 1.346], [3.00, 1.336], [3.30, 1.304], [3.60, 1.250], [3.90, 1.184], [4.20, 1.113], [4.45, 1.050], [4.70, 0.985], [5.0, 0.90]], x)
}
fn cabin(x: f32, y: f32, z: f32) -> f32 {
    let k = (y / 0.72).abs();
    let screen = (z - 0.918 - (x - 1.625 - 0.120 * k.powf(2.2)) * 0.960) * 0.72;
    let over = (z - roof_line(x) + 0.030 * k.powi(3)) * 0.97;
    // the window lies in a valley between the sails
    let valley = (z - 1.338 + (x - 3.040) * 0.440 + 0.012 * k.powi(2)) * 0.915;
    let sail = smooth_max(over, 0.575 + 0.05 * (x - 3.0) - y, 0.020);
    let side = (y - 0.835 + (z - 0.93) * 0.455 + 0.030 * ((z - 1.10) / 0.2).powi(2) - 0.045 * ease(3.3, 4.3, x)) * 0.91;
    let top = smin(smooth_max(over, valley, 0.030), sail, 0.012);
    smooth_max(smooth_max(top, screen, 0.022), side, 0.034)
}
fn body(q: Vec3) -> f32 {
    let ends = (nose(q.y, q.z) - q.x).max(q.x - tail(q.y, q.z)) * 0.86;
    let shell = smooth_max(q.y - flank(q.x, q.z), (q.z - deck(q.x, q.y)) * 0.97, 0.040);
    let shell = smooth_max(shell, ends, 0.026);
    if q.z < 0.75 || q.x < 1.4 || q.x > 4.9 { shell } else { smin(shell, cabin(q.x, q.y, q.z), 0.020) }
}

fn arch(q: Vec3) -> f32 {
    if q.y < 0.60 { return 0.3; }
    square(q.x, q.z, [0.570, -0.40], [1.340, 0.628], 0.370).min(square(q.x, q.z, [3.475, -0.40], [4.385, 0.672], 0.300))
}
fn low(x: f32) -> f32 {
    glide(&[[0.0, 0.300], [0.40, 0.268], [0.60, 0.262], [1.25, 0.215], [2.0, 0.222], [3.5, 0.232], [4.30, 0.330], [4.60, 0.372], [5.0, 0.405], [5.3, 0.425]], x)
}
fn front(q: Vec3) -> f32 {
    if q.x > 0.7 { return 1.0; }
    let bow = 0.080 * (q.y / 0.93).powi(4);
    (q.x - 0.118 - bow).max(0.449 - q.z).min((q.x - 0.330 - bow * 0.4).max(q.z - 0.449))
}
fn stern(q: Vec3) -> f32 {
    if q.x < 4.8 { return 1.0; }
    5.170 - 0.075 * (q.y / 0.93).abs().powf(3.2) - q.x
}
fn hood(q: Vec3) -> f32 {
    if q.z < 0.60 || q.x > 1.9 { return 1.0; }
    let bow = 0.080 * (q.y / 0.93).powi(4);
    (0.121 + bow - q.x).max(q.x - 1.500 - 0.110 * (q.y / 0.74).powi(2)).max(q.y - 0.795 + 0.030 * q.x)
}
fn scuttle(q: Vec3) -> f32 {
    if q.z < 0.60 || q.x > 2.1 { return 1.0; }
    (1.500 + 0.110 * (q.y / 0.74).powi(2) - q.x).max(q.y - 0.772).max(q.x - 1.86)
}
fn door(q: Vec3) -> f32 {
    if q.y < 0.60 { return 1.0; }
    poly(q.x, q.z, &[[1.600, 0.300], [1.555, 0.55], [1.538, 0.80], [1.560, 0.930], [1.700, 0.946], [2.880, 0.986], [2.880, 0.300]], 0.010)
}
fn sill(q: Vec3) -> f32 {
    if q.y < 0.60 { return 1.0; }
    (1.585 - q.x).max(q.x - 2.880).max(q.z - 0.400)
}
fn belt(x: f32) -> f32 {
    glide(&[[1.60, 0.945], [2.88, 0.988], [3.20, 1.004], [3.45, 1.026], [3.70, 1.038], [4.10, 1.038], [4.40, 1.030], [4.70, 1.02]], x)
}
fn roof(q: Vec3) -> f32 {
    if q.x < 1.66 || q.x > 4.62 { return 0.3; }
    // down the inside of the sails, and to the foot of the window between them
    (belt(q.x) - q.z).min((1.006 - q.z).max(0.55 - q.y)).min((q.x - 3.752).max(q.y - 0.62).max(0.95 - q.z))
}
fn shelf(q: Vec3) -> f32 {
    if q.x < 3.5 || q.x > 4.6 || q.z < 0.8 { return 1.0; }
    square(q.x, q.y, [3.600, -0.7], [4.170, 0.680], 0.004).max(-roof(q) + 0.001)
}
fn boot(q: Vec3) -> f32 {
    if q.x < 3.9 || q.z < 0.8 { return 1.0; }
    poly(q.x, q.y, &[[4.170, -0.1], [4.170, 0.622], [4.560, 0.690], [5.090, 0.735], [5.166, 0.700], [5.166, -0.1]], 0.012)
}
fn screen(q: Vec3) -> f32 {
    if q.z < 0.90 || q.x > 2.5 || q.x < 1.5 { return 1.0; }
    poly(q.x - 0.120 * (q.y / 0.72).abs().powf(2.2), q.y, &[[1.660, -0.1], [1.660, 0.755], [1.980, 0.625], [1.980, -0.1]], 0.030)
}
fn rear(q: Vec3) -> f32 {
    if q.z < 0.90 || q.x < 2.8 { return 1.0; }
    poly(q.x, q.y, &[[3.110, -0.1], [3.110, 0.520], [3.720, 0.552], [3.720, -0.1]], 0.040)
}
fn glass(q: Vec3) -> f32 {
    if q.y < 0.45 || q.z < 0.8 { return 1.0; }
    poly(q.x, q.z, &[[1.800, 0.962], [2.110, 1.262], [2.150, 1.274], [2.820, 1.284], [2.856, 0.990]], 0.012)
}
fn quarter(q: Vec3) -> f32 {
    if q.y < 0.45 || q.z < 0.8 { return 1.0; }
    poly(q.x, q.z, &[[2.838, 1.284], [2.980, 1.277], [3.440, 1.075], [3.450, 1.045], [3.400, 1.028], [2.874, 0.990]], 0.014)
}

fn cut() -> Cut {
    Cut {
        coupe: Coupe {
            form: FORM, front: 0.440, wall: 1.610, post: 2.880, seat: 3.490, back: 5.120, floor: 0.232, cowl: 0.900, belt: 0.955, boot: 0.480,
            pillar: [[1.800, 0.780, 0.970], [1.990, 0.680, 1.150], [2.125, 0.600, 1.272]], quarter: [[3.080, 0.600, 1.290], [3.520, 0.690, 1.140], [3.980, 0.740, 1.020]],
            rails: 0.420, track: [1.516, 1.504], tyre: TYRE, kg: 1.08, brow: 0.735, bumpers: [[0.105, 0.420, 0.480], [5.230, 0.440, 0.610]],
        },
        cell: 0.0095, wide: 1.0, arch, low, nose: front, hood, scuttle, door, sill, roof, deck: shelf, boot, tail: stern, screen, rear, glass, quarter,
        vent: Some([[2.095, 0.970], [2.165, 1.274]]), over: Finish::Second, bright: true,
    }
}

fn face(b: &mut Bench, nose: &Mesh) {
    let steel = mild();
    b.stage = 8;
    // the loop: one bright ring round the whole front
    let mouth = |p: Vec3| { let q = r(p); square(q.y, q.z, [-0.838, 0.512], [0.838, 0.694], 0.050) };
    let ring = nose.keep(|p| 0.452 - p.y).drop(mouth).offset(0.007);
    b.sheet("front bumper", ring.hem(0.007, 0.040, |p| p.x > 1e-4).both(), Finish::Chrome, 2.4, 15.0, &hot());
    // argent funnel, and in its depth the black grille with its two bright frames
    let hole: Vec<Vec3> = rim_of(&nose.keep(mouth).both(), 480);
    let funnel = Mesh::grid(12, 480, |s, t| {
        let p = hole[((t * 480.0) as usize) % 480];
        let q = Vec3::new(p.x * (1.0 - 0.045 * s), 0.603 + (p.y - 0.603) * (1.0 - 0.16 * s), p.z);
        q + Vec3::new(0.0, 0.0, -0.028 - 0.090 * s)
    }).weld(1e-5);
    b.sheet("grille surround", funnel, Finish::Silver, 1.2, 2.0, &plastic());
    let deep = |y: f32| 0.170 + 0.055 * (y / 0.93).powi(4);
    b.sheet("grille", Mesh::grid(16, 120, |s, t| { let y = 0.800 * (2.0 * t - 1.0); c(deep(y) + 0.012, y, 0.528 + 0.150 * s) }), Finish::Black, 2.0, 2.0, &plastic());
    let mut fins = Mesh::default();
    for i in 0..150 {
        let y = 0.795 * (2.0 * (i as f32 + 0.5) / 150.0 - 1.0);
        for z in [0.565f32, 0.641] {
            fins.add(&boxed(c(deep(y) + 0.002, y, z), [0.0011, 0.030, 0.008], 0.0005));
        }
    }
    b.rides("grille fins", fins, Finish::Black, 1.5, "grille");
    let mut frames = Mesh::default();
    for (z0, z1) in [(0.532f32, 0.597f32), (0.609, 0.674)] {
        let corners = [[-0.800, z0], [-0.42, z0], [0.0, z0], [0.42, z0], [0.800, z0], [0.806, 0.5 * (z0 + z1)], [0.800, z1], [0.42, z1], [0.0, z1], [-0.42, z1], [-0.800, z1], [-0.806, 0.5 * (z0 + z1)]];
        let mut l = vec![];
        for k in 0..12 {
            let (a, z) = (Vec2::from(corners[k]), Vec2::from(corners[(k + 1) % 12]));
            for i in 0..20 { let p = a.lerp(z, i as f32 / 20.0); l.push(c(deep(p.x) - 0.007, p.x, p.y)); }
        }
        frames.add(&bead(&l, 0.0035, 0.0030, true));
    }
    // the seams of the doors that hide the lamps
    for y in [-0.400f32, 0.400] {
        frames.add(&boxed(c(deep(y) - 0.006, y, 0.603), [0.0016, 0.072, 0.004], 0.001));
    }
    b.rides("grille frames", frames, Finish::Steel, 0.8, "grille");
    // valance with its round lamps
    let lamp = |p: Vec3| { let q = r(p); Vec2::new(q.y - 0.690, q.z - 0.392).length() - 0.040 };
    b.stage = 7;
    b.sheet("front valance", fold(nose.keep(|p| p.y - 0.448).drop(lamp), 0.002, 0.012).both(), Finish::Paint, 0.9, 5.0, &steel);
    let p = FORM.front(0.690, 0.392, 0.0);
    round_lamp(b, "turn lamp", p, FORM.out(p), 0.037, Finish::Chrome, "front valance");
    b.sheet("nose brace", beam(&[c(0.210, -0.66, 0.475), c(0.165, 0.0, 0.475), c(0.210, 0.66, 0.475)], 0.020, 0.018), Finish::Under, 1.6, 5.0, &hot());
    b.sheet("radiator cover", Mesh::grid(20, 80, |s, t| {
        let y = 0.80 * (2.0 * t - 1.0);
        let x = 0.150 + 0.085 * (y / 0.93f32).powi(4);
        let x = x + (0.452 - x) * s;
        c(x, y, 0.705 + 0.020 * s - 0.006 * ((s * 5.0).fract() - 0.5).abs())
    }), Finish::Black, 1.2, 4.0, &steel);
    let plate = c(0.050, 0.0, 0.415);
    b.rides("front plate", boxed(plate, [0.152, 0.076, 0.0015], 0.001), Finish::White, 0.3, "front valance");
    for (x, y, reach, kn) in [("front bumper", "front bumper bracket ~", 0.11, 16.0), ("front bumper", "nose brace", 0.13, 8.0), ("nose brace", "front bumper bracket ~", 0.12, 12.0), ("grille surround", "front bumper", 0.06, 3.0), ("grille", "grille surround", 0.07, 3.0), ("front valance", "front bumper", 0.06, 4.0), ("front valance", "front wing ~", 0.03, 5.0), ("front valance", "nose brace", 0.12, 5.0), ("radiator cover", "radiator support", 0.05, 6.0), ("radiator cover", "front bumper", 0.10, 4.0), ("front bumper", "front wing ~", 0.04, 3.0)] {
        b.weld(x, y, reach, 0.05, kn);
    }
}

fn stern_parts(b: &mut Bench, k: &Cut, tail: &Mesh, all: &Mesh) {
    let steel = mild();
    let y = |p: Vec3| r(p).y;
    let lamp = |p: Vec3| { let q = r(p); square(q.y, q.z, [-0.800, 0.712], [0.800, 0.862], 0.030).max(5.05 - q.x) };
    let bar = |p: Vec3| (0.556 - p.y).max(p.y - 0.688);
    b.stage = 5;
    b.sheet("tail panel", fold(tail.keep(|p| 0.694 - p.y).drop(lamp), 0.002, 0.012).both(), Finish::Paint, 0.9, 6.0, &steel);
    b.sheet("rear valance", fold(tail.keep(|p| p.y - 0.700), 0.002, 0.012).both(), Finish::Paint, 0.9, 6.0, &steel);
    b.stage = 8;
    // bumper: a bright band right across, wrapped round the corners
    let band = all.keep(bar).keep(|p| 5.020 - r(p).x).map(|p| { let s = (p.y - 0.622) / 0.066; p + FORM.out(p) * (0.012 + 0.014 * (1.0 - s * s).max(0.0).sqrt()) });
    b.sheet("rear bumper", band.hem(0.006, 0.018, |p| p.x > 1e-4).both(), Finish::Chrome, 2.4, 13.0, &hot());
    let glow = all.keep(lamp);
    let ribs = |m: Mesh| m.map(|p| p - Vec3::Z * (0.0012 * ((p.y * 520.0).sin() * 0.5 + 0.5)));
    b.sheet("tail lamp panel", glow.clone().offset(-0.030).hem(0.002, 0.004, |p| p.x > 1e-4).both(), Finish::Black, 2.0, 3.0, &plastic());
    let lens = |z0: f32, z1: f32| glow.keep(|p| square(y(p), p.y, [-0.770, z0], [0.770, z1], 0.012));
    let red = lens(0.735, 0.840);
    b.rides("tail lamp ~", ribs(red.keep(|p| 0.150 - y(p))).offset(-0.012).hem(0.002, 0.010, |_| true), Finish::Red, 1.0, "tail lamp panel");
    b.rides("tail lamp middle", ribs(red.keep(|p| y(p) - 0.147)).offset(-0.013).hem(0.002, 0.008, |p| p.x > 1e-4).both(), Finish::Red, 0.4, "tail lamp panel");
    let frame = rim_of(&glow.both(), 520);
    b.rides("tail lamp frame", bead(&frame, 0.0060, 0.0060, true), Finish::Chrome, 0.8, "tail panel");
    b.rides("tail lamp bars", (0..2).fold(Mesh::default(), |m, i| m.with(&bead(&(0..=90).map(|k| { let y = 0.785 * (k as f32 / 45.0 - 1.0); let p = FORM.back(y.abs(), 0.770 + 0.034 * i as f32, -0.009); Vec3::new(y, p.y, p.z) }).collect::<Vec<_>>(), 0.002, 0.002, false))), Finish::Steel, 0.2, "tail lamp panel");
    b.rides("reversing lamp ~", boxed(FORM.back(0.330, 0.500, -0.002), [0.055, 0.020, 0.008], 0.008), Finish::White, 0.2, "rear valance");
    b.rides("rear plate", boxed(FORM.back(0.0, 0.490, 0.018), [0.152, 0.076, 0.0015], 0.001), Finish::White, 0.3, "rear valance");
    b.weld("rear bumper", "rear bumper bracket ~", 0.13, 0.05, 16.0);
    for (x, y, reach, kn) in [("tail panel", "quarter panel ~", 0.03, 7.0), ("rear valance", "quarter panel ~", 0.03, 6.0), ("tail panel", "lower back", 0.24, 6.0), ("rear valance", "lower back", 0.17, 6.0), ("tail lamp panel", "tail panel", 0.05, 3.0), ("rear bumper", "rear valance", 0.05, 4.0)] {
        b.weld(x, y, reach, 0.05, kn);
    }
    // the white band over quarters and boot lid, a thin line at each side of it
    for (n, on, z) in [("tail band ~", "quarter panel ~", [4.955f32, 5.120f32]), ("tail band edge ~", "quarter panel ~", [4.925, 4.937])] {
        b.rides(n, k.plate(all, |q| (z[0] - q.x).max(q.x - z[1]).max(0.700 - q.y).max(-boot(q) + GAP), 0.0006), Finish::Second, 0.2, on);
    }
    b.rides("tail band lid", k.plate(all, |q| (4.955 - q.x).max(q.x - 5.120).max(boot(q) + 0.004), 0.0006).both(), Finish::Second, 0.2, "boot lid");
}

fn trim(b: &mut Bench, k: &Cut, all: &Mesh) {
    k.lips(b, Finish::Chrome);
    b.stage = 6;
    // the bright-edged scoop that points the wrong way
    let l = k.along(&[[1.590, 0.815], [1.700, 0.828], [1.782, 0.815], [1.790, 0.760], [1.786, 0.560], [1.780, 0.440], [1.700, 0.418], [1.610, 0.415]], 0.004);
    b.rides("door scoop ~", bead(&l, 0.007, 0.007, false), Finish::Paint, 0.4, "front door ~");
    let hollow = all.keep(|p| { let q = r(p); poly(q.x, q.z, &[[1.600, 0.430], [1.776, 0.450], [1.782, 0.800], [1.600, 0.806]], 0.02).max(0.6 - q.y) });
    b.rides("door scoop shade ~", hollow.offset(0.0006), Finish::Paint, 0.2, "front door ~");
    k.handle(b, 2.720, 0.835);
    k.mirror(b, 1.950, 0.935, Finish::Chrome, true);
    let chip = |x: f32, z: f32, w: f32, h: f32, off: f32| k.plate(all, move |q| square(q.x, q.z, [x - w, z - h], [x + w, z + h], 0.004).max(0.7 - q.y), off);
    for (n, x, z, f, on) in [("front side marker ~", 0.440f32, 0.445f32, Finish::Amber, "front wing ~"), ("rear side marker ~", 5.040, 0.560, Finish::Red, "quarter panel ~")] {
        b.stage = 8;
        b.rides(&format!("{n} frame").replace(" ~ frame", " frame ~"), chip(x, z, 0.074, 0.030, 0.002), Finish::Chrome, 0.1, on);
        b.rides(n, chip(x, z, 0.062, 0.019, 0.005), f, 0.1, on);
    }
    b.rides("sill strip ~", bead(&k.along(&[[1.40, 0.262], [2.40, 0.262], [3.44, 0.268]], 0.001), 0.004, 0.011, false), Finish::Chrome, 0.8, "sill panel ~");
    // hood pins and the vents before the screen
    b.stage = 9;
    let pin = FORM.top(0.330, 0.560, 0.0);
    b.rides("hood pin ~", turned(pin, Vec3::Y, &[[0.0, 0.030], [0.003, 0.029], [0.004, 0.010], [0.022, 0.007], [0.024, 0.0]], 32), Finish::Chrome, 0.1, "hood");
    let mut vents = Mesh::default();
    for i in 0..26 {
        let y = 0.12 + 0.019 * i as f32;
        let x = 1.555 + 0.110 * (y / 0.74).powi(2);
        vents.add(&beam(&[FORM.top(x, y, 0.0005), FORM.top(x + 0.045, y, 0.0005)], 0.0040, 0.0008));
    }
    b.stage = 7;
    b.rides("scuttle vents ~", vents, Finish::Black, 0.1, "scuttle panel");
    wipers(b, &[[[0.42, 0.030], [-0.10, 0.080]], [[-0.16, 0.030], [-0.62, 0.110]]], |y, h| {
        let p = FORM.top(1.620 + 0.120 * (y / 0.72f32).abs().powf(2.2) + 0.72 * h, y.abs(), 0.010);
        Vec3::new(y, p.y, p.z)
    }, "scuttle panel");
    let a = FORM.top(1.480, 0.850, 0.0);
    b.rides("aerial", turned(Vec3::new(-a.x, a.y - 0.004, a.z), Vec3::Y, &[[0.0, 0.016], [0.012, 0.010], [0.020, 0.003], [0.40, 0.0018], [0.78, 0.0010], [0.79, 0.0]], 16), Finish::Steel, 0.1, "front wing right");
    let g = FORM.side(4.60, 0.945, 0.0);
    b.rides("fuel cap", turned(g - FORM.out(g) * 0.002, FORM.out(g), &[[0.0, 0.052], [0.006, 0.050], [0.010, 0.044], [0.010, 0.030], [0.020, 0.026], [0.021, 0.0]], 48), Finish::Chrome, 0.4, "quarter panel left");
}

fn wheels(b: &mut Bench) {
    let face = Curve::new(&[[0.030, 0.0], [0.030, 0.0330], [0.034, 0.0420], [0.042, 0.0580], [0.052, 0.0800], [0.054, 0.1050], [0.048, 0.1300], [0.040, 0.1480], [0.036, 0.1610]]);
    let grow = TYRE.bead / 0.1812;
    b.stage = 10;
    for (axle, x, track) in [("front", FORM.axle, 1.516f32), ("rear", FORM.rear, 1.504)] {
        let (star, nuts) = cast_wheel(5, [0.0300, 0.0190], &face, grow);
        let trim = Mesh::lathe(&[[0.0930, 0.1950 * grow], [0.0960, 0.1920 * grow], [0.0900, 0.1860 * grow], [0.0820, 0.1800 * grow], [0.0640, 0.1700 * grow], [0.0520, 0.1610 * grow]].map(Vec2::from), 140);
        let hub = c(x, track * 0.5, TYRE.hub);
        let lump = if axle == "front" { "front ~ corner" } else { "rear axle" };
        shoe(b, axle, lump, hub, TYRE, (star, Finish::Silver), vec![("trim ring", trim, Finish::Steel), ("nuts", nuts, Finish::Chrome)], [10.5, 9.0]);
        b.inner(&format!("{axle} tyre letters ~"), letters().moved(hub), Finish::White, 0.02, lump);
    }
}

/// A thin white line round the wall.
fn letters() -> Mesh {
    TYRE.band(0.2560, 0.2590)
}

fn cabin_parts(b: &mut Bench, k: &Cut) {
    let axis = Vec3::new(0.0, 0.42, -0.90).normalize();
    let helm_at = c(2.045, 0.370, 0.835);
    k.furnish(b, &Cabin {
        seat: [2.125, 0.370, 0.495],
        bucket: Bucket { front: Vec3::ZERO, wide: 0.262, tall: 0.500, lean: 0.200, sewn: Sewn::Across, whole: false, hug: 0.026, kg: 17.0 },
        back: [2.960, 0.500],
        dash: &[[1.735, 0.915], [1.800, 0.938], [1.880, 0.945], [1.925, 0.936], [1.940, 0.915], [1.920, 0.895], [1.905, 0.870], [1.880, 0.770], [1.880, 0.740], [1.905, 0.720], [1.905, 0.690], [1.860, 0.640], [1.780, 0.600]],
        dash_wide: 0.690, dash_finish: Finish::Leather,
        helm: Helm { at: helm_at, axis, r: 0.195, grip: 0.0125, spokes: &[0.0, 1.95, -1.95], broad: 0.024, slot: true, flat: 0.0, rim: Finish::Wood, arms: Finish::Steel, pad: 0.036 },
        pedals: 3,
    });
    // a long panel with two big dials, four small ones and a clock
    let on = |y: f32, z: f32, d: f32| c(1.905 - (0.870 - z) * 0.25 + 0.035 * (y / 0.69f32).powi(4) + d, y, z);
    let panel = |y0: f32, y1: f32| Mesh::grid(10, 60, |s, t| on(y0 + (y1 - y0) * t, 0.775 + 0.098 * s, 0.010)).hem(0.002, 0.012, |_| true);
    b.rides("instrument panel", panel(-0.020, 0.620), Finish::Wood, 0.9, "dash");
    b.rides("glove box lid", panel(-0.590, -0.080), Finish::Leather, 1.2, "dash");
    b.rides("glove box strip", panel(-0.585, -0.085).keep(|p| (p.y - 0.836).abs() - 0.008).offset(0.0015), Finish::Wood, 0.2, "dash");
    let dial = |y: f32, z: f32, r: f32, reads: f32| Dial { at: on(y, z, 0.018), r, reads };
    dials(b, "dials", &[dial(0.545, 0.824, 0.046, 0.05), dial(0.435, 0.824, 0.046, 0.10), dial(0.345, 0.838, 0.026, 0.55), dial(0.283, 0.838, 0.026, 0.40), dial(0.221, 0.838, 0.026, 0.62), dial(0.159, 0.838, 0.026, 0.70)], Vec3::new(0.0, 0.24, -0.97).normalize(), Finish::Steel, 0.010, "dash");
    b.rides("radio", boxed(on(0.070, 0.828, 0.012), [0.062, 0.022, 0.006], 0.003), Finish::Black, 1.2, "dash");
    let mut knobs = Mesh::default();
    for (y, z) in [(0.018f32, 0.828f32), (0.122, 0.828), (0.345, 0.795), (0.300, 0.795), (0.250, 0.795), (0.200, 0.795), (0.600, 0.795)] {
        knobs.add(&turned(on(y, z, 0.012), Vec3::NEG_Z, &[[0.0, 0.010], [0.014, 0.0085], [0.016, 0.0]], 24));
    }
    b.rides("knobs", knobs, Finish::Chrome, 0.2, "dash");
    b.rides("dash strip", bead(&(0..=70).map(|i| { let y = 0.655 * (i as f32 / 35.0 - 1.0); c(1.908 + 0.035 * (y / 0.69).powi(4), y, 0.705) }).collect::<Vec<_>>(), 0.004, 0.009, false), Finish::Chrome, 0.3, "dash");
    // console and the shift lever
    let ridge = Curve::new(&[[1.900, 0.500], [1.960, 0.525], [2.060, 0.520], [2.300, 0.500], [2.560, 0.500], [2.780, 0.515], [2.800, 0.470]]);
    b.rides("console", Mesh::grid(60, 40, |s, t| {
        let [x, z] = ridge.at(ridge.len() * s);
        let q = t * 2.0 - 1.0;
        c(x, 0.092 * (q.abs() / 0.72).min(1.0) * q.signum(), z - 0.150 * ease(0.72, 1.0, q.abs()))
    }), Finish::Black, 4.0, "front floor");
    b.rides("console plate", Mesh::grid(40, 6, |s, t| { let x = 1.970 + 0.560 * s; let [_, z] = ridge.at(ridge.len() * (0.10 + 0.62 * s)); c(x, 0.060 * (2.0 * t - 1.0), z.max(0.5) + 0.004) }), Finish::Steel, 0.4, "front floor");
    stick(b, c(2.150, 0.0, 0.520), 0.170, (0.021, Finish::Wood), true, "front floor");
    b.rides("console lid", boxed(c(2.660, 0.0, 0.512), [0.080, 0.012, 0.100], 0.010), Finish::Leather, 0.5, "front floor");
}

fn make() -> (Vec<Piece>, Vec<Fix>) {
    let mut b = Bench::default();
    let k = cut();
    k.coupe.build(&mut b);
    k.coupe.works(&mut b, 0.090, 1.03, |n, f| match (n, f) { ("engine block" | "cylinder head left" | "cylinder head right" | "inlet manifold", _) => Finish::Second, _ => f }, true);
    wheels(&mut b);
    let s = k.dress(&mut b);
    face(&mut b, &s.nose);
    stern_parts(&mut b, &k, &s.tail, &s.all);
    trim(&mut b, &k, &s.all);
    cabin_parts(&mut b, &k);
    k.hang(&mut b);
    b.done()
}

#[cfg(test)]
mod probe {
    use super::*;
    #[test]
    fn probe() {
        let k = cut();
        let t = std::time::Instant::now();
        let mut b = Bench::default();
        let s = k.dress(&mut b);
        println!("{:?}", t.elapsed());
        for (n, m) in [("all", &s.all), ("tail", &s.tail)] {
            let mut v: Vec<Vec3> = m.points.iter().map(|p| r(*p)).filter(|q| q.x > 5.285).collect();
            v.sort_by(|a, b| b.x.total_cmp(&a.x));
            println!("{n} {} {:?}", v.len(), &v[..v.len().min(5)]);
        }
        for y in [0.0f32, 0.5, 0.7, 0.8, 0.85, 0.9] { println!("{y} {:?} {}", r(FORM.back(y, 0.78, 0.0)), tail(y, 0.78)); }
        let mut p: Vec<(f32, String)> = (k.coupe).kg.to_string().chars().map(|_| (0.0, String::new())).collect();
        p.clear();
        for q in make().0 { p.push((q.mass, q.name)); }
        p.sort_by(|a, b| b.0.total_cmp(&a.0));
        println!("{} {:?}", p.iter().map(|q| q.0).sum::<f32>(), p.iter().take(70).collect::<Vec<_>>());
    }
}
