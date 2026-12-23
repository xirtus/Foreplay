// SPDX-License-Identifier: MPL-2.0
//! Gingham: a small coupe of 1964 with a long hood and a short tail, a wide mouth between two
//! round lamps, a hollow pressed along its sides, and three upright lamps at each rear corner.

use crate::chassis::Coupe;
use crate::hardtop::{Cabin, Cut};
use crate::kit::{Bench, Car, Drives, Finish, Piece, Trim, Tyre, boxed, turned};
use crate::rig::Fix;
use crate::shape::{Mesh, ease};
use crate::tailor::*;
use crate::works::{bead, beam, glide, rim_of, smooth_max};
use bevy_math::{Vec2, Vec3};
use std::f32::consts::TAU;

pub const CAR: Car = Car {
    name: "gingham",
    trim: Trim { paint: [0.030, 0.270, 0.285], second: [0.02, 0.05, 0.16], metal: 0.45, seats: [0.62, 0.60, 0.53], carpet: [0.020, 0.110, 0.120] },
    weighs: 1330.0,
    drives: Drives { low: false, top_speed: 51.0, to_sixty: 8.2, grip: 0.80, front_drive: 0.0, redline_rpm: 5000.0, drag_area: 0.92, spring: 24_000.0 },
    make,
};

const FORM: Form = Form { skin: body, axle: 0.800, rear: 3.543, tail: 4.590 };
pub(crate) const TYRE: Tyre = Tyre { r: 0.325, wide: 0.178, bead: 0.1830, hub: 0.316, blocks: false };

fn c(x: f32, y: f32, z: f32) -> Vec3 { FORM.c(x, y, z) }
fn r(p: Vec3) -> Vec3 { FORM.r(p) }

fn nose(y: f32, z: f32) -> f32 {
    let face = glide(&[[0.22, 0.400], [0.27, 0.250], [0.33, 0.165], [0.42, 0.120], [0.52, 0.105], [0.60, 0.098], [0.70, 0.074], [0.745, 0.050], [0.775, 0.050], [0.795, 0.062], [0.820, 0.088], [0.860, 0.150], [0.950, 0.340]], z);
    // the lamps stand back beside the mouth, under the hood's lip
    let back = 0.048 * ease(0.500, 0.572, y) * ease(0.840, 0.800, y) * ease(0.560, 0.588, z) * ease(0.780, 0.755, z);
    face + bow(y) + back
}
fn tail(y: f32, z: f32) -> f32 {
    glide(&[[0.32, 4.28], [0.42, 4.420], [0.50, 4.470], [0.60, 4.500], [0.72, 4.522], [0.85, 4.520], [0.895, 4.500], [0.925, 4.455], [0.96, 4.35]], z) - 0.085 * (y / 0.86).abs().powf(2.6)
}
fn shoulder(x: f32) -> f32 {
    glide(&[[0.05, 0.800], [0.12, 0.815], [0.30, 0.838], [0.80, 0.868], [1.20, 0.885], [1.60, 0.900], [2.20, 0.910], [2.75, 0.916], [2.95, 0.927], [3.15, 0.946], [3.40, 0.955], [3.80, 0.955], [4.10, 0.948], [4.36, 0.935], [4.50, 0.920]], x)
}
fn deck(x: f32, y: f32) -> f32 {
    // a hood that swells in the middle, and a boot lid lying a little low between the wings
    shoulder(x) + 0.018 * ease(0.62, 0.10, y) * ease(1.55, 1.3, x) + 0.010 * ease(1.3, 1.6, x) * ease(2.6, 2.0, x) * ease(0.7, 0.2, y) - 0.014 * ease(3.3, 3.7, x) * ease(0.80, 0.60, y)
}
fn crease(x: f32) -> f32 {
    glide(&[[0.10, 0.690], [0.60, 0.700], [1.60, 0.706], [2.80, 0.716], [3.12, 0.728], [3.40, 0.735]], x)
}
fn flank(x: f32, z: f32) -> f32 {
    let plan = glide(&[[0.05, 0.800], [0.25, 0.826], [0.50, 0.846], [0.85, 0.862], [1.50, 0.864], [2.30, 0.862], [3.00, 0.864], [3.55, 0.866], [4.00, 0.852], [4.35, 0.822], [4.55, 0.795]], x);
    let k = crease(x);
    let fall = glide(&[[0.16, -0.095], [0.23, -0.056], [0.32, -0.032], [0.45, -0.014], [0.60, -0.003], [0.70, 0.0], [0.78, -0.012], [0.85, -0.032], [0.92, -0.066], [1.0, -0.130]], z);
    // the hollow: open to the front wheel, closed by the hip behind the door
    let end = 3.115 - (0.72 - z) * 0.33;
    let floor = 0.415 + 0.02 * ease(1.3, 2.8, x);
    let hollow = 0.015 * ease(k + 0.001, k - 0.012, z) * ease(floor, floor + 0.035, z) * ease(end, end - 0.022, x) * ease(1.05, 1.60, x);
    let ridge = 0.005 * ease(k - 0.020, k - 0.002, z) * ease(k + 0.030, k, z) * ease(3.4, 3.1, x) * ease(0.1, 0.4, x);
    let lip = |a: f32, h: f32| { let d = Vec2::new(x - a, z - 0.28).length(); 0.012 * ease(h + 0.11, h + 0.01, d) };
    plan + fall - hollow + ridge + lip(FORM.axle, 0.375).max(lip(FORM.rear, 0.400))
}
fn cabin(x: f32, y: f32, z: f32) -> f32 {
    let k = (y / 0.68).abs();
    let screen = (z - 0.905 - (x - 1.500 - 0.120 * k.powf(2.2)) * 0.735) * 0.80;
    let line = glide(&[[1.90, 1.205], [2.05, 1.258], [2.25, 1.286], [2.55, 1.298], [2.85, 1.294], [3.10, 1.280], [3.25, 1.262], [3.5, 1.21]], x);
    let over = (z - line + 0.024 * k.powi(3)) * 0.98;
    let back = (z - 1.262 + (x - 3.165 - 0.040 * k.powi(2)) * 0.740) * 0.80;
    let side = (y - 0.752 + (z - 0.92) * 0.455 + 0.030 * ((z - 1.08) / 0.2).powi(2) - 0.030 * ease(3.0, 3.6, x)) * 0.91;
    smooth_max(smooth_max(smooth_max(over, back, 0.026), screen, 0.022), side, 0.034)
}
fn body(q: Vec3) -> f32 {
    let ends = (nose(q.y, q.z) - q.x).max(q.x - tail(q.y, q.z)) * 0.72;
    let shell = smooth_max(q.y - flank(q.x, q.z), (q.z - deck(q.x, q.y)) * 0.97, 0.038);
    let shell = smooth_max(shell, ends, 0.024);
    if q.z < 0.75 || q.x < 1.3 || q.x > 4.2 { shell } else { smin(shell, cabin(q.x, q.y, q.z), 0.016) }
}

fn arch(q: Vec3) -> f32 {
    if q.y < 0.55 { return 0.3; }
    square(q.x, q.z, [0.425, -0.40], [1.178, 0.648], 0.368).min(square(q.x, q.z, [3.180, -0.40], [3.915, 0.682], 0.362))
}
fn low(x: f32) -> f32 {
    glide(&[[0.0, 0.290], [0.30, 0.262], [0.45, 0.256], [1.15, 0.218], [2.0, 0.222], [3.2, 0.232], [3.92, 0.360], [4.2, 0.395], [4.6, 0.420]], x)
}
/// The nose seen from above: a blunt arrow that turns the corners early.
fn bow(y: f32) -> f32 { 0.150 * (y / 0.86).abs().powf(1.4) + 0.055 * ease(0.58, 0.88, y.abs()) }
fn front(q: Vec3) -> f32 {
    if q.x > 0.6 { return 1.0; }
    // lamp surrounds and mouth, up to the hood's lip; the valance under the bumper goes further back
    let up = (q.x - 0.200 - bow(q.y) * 0.8).max(q.z - 0.872).max(-lid(q));
    up.max(0.520 - q.z).min((q.x - 0.300 - bow(q.y)).max(q.z - 0.520))
}
fn stern(q: Vec3) -> f32 {
    if q.x < 4.0 { return 1.0; }
    4.405 - 0.085 * (q.y / 0.86).abs().powf(2.6) - q.x
}
fn hood(q: Vec3) -> f32 {
    if q.z < 0.70 || q.x > 1.8 { return 1.0; }
    (q.x - 1.415 - 0.105 * (q.y / 0.70).powi(2)).max(lid(q))
}
/// Between the hood's sides and above its lip.
fn lid(q: Vec3) -> f32 { (q.y - 0.655 - 0.020 * q.x).max(0.7735 - q.z) }
fn scuttle(q: Vec3) -> f32 {
    if q.z < 0.60 || q.x > 2.0 { return 1.0; }
    (1.415 + 0.105 * (q.y / 0.70).powi(2) - q.x).max(q.y - 0.686).max(q.x - 1.72)
}
fn door(q: Vec3) -> f32 {
    if q.y < 0.55 { return 1.0; }
    poly(q.x, q.z, &[[1.628, 0.332], [1.604, 0.60], [1.598, 0.880], [1.625, 0.922], [2.862, 0.930], [2.852, 0.720], [2.790, 0.332]], 0.010)
}
fn sill(q: Vec3) -> f32 {
    if q.y < 0.55 { return 1.0; }
    (1.620 - q.x).max(q.x - 2.800).max(q.z - 0.420)
}
fn roof(q: Vec3) -> f32 {
    if q.x < 1.60 || q.x > 3.75 { return 0.3; }
    let line = glide(&[[1.60, 0.922], [2.86, 0.930], [3.05, 0.950], [3.20, 0.972], [3.75, 0.976]], q.x);
    (line - q.z).min((q.x - 3.555).max(q.y - 0.60).max(0.93 - q.z))
}
fn shelf(q: Vec3) -> f32 {
    if q.x < 3.4 || q.x > 4.0 || q.z < 0.8 { return 1.0; }
    square(q.x, q.y, [3.440, -0.7], [3.745, 0.660], 0.004).max(-roof(q) + 0.001)
}
fn boot(q: Vec3) -> f32 {
    if q.x < 3.6 || q.z < 0.8 { return 1.0; }
    poly(q.x, q.y, &[[3.745, -0.1], [3.745, 0.660], [4.300, 0.690], [4.402, 0.670], [4.402, -0.1]], 0.012)
}
fn screen(q: Vec3) -> f32 {
    if q.z < 0.88 || q.x > 2.3 || q.x < 1.4 { return 1.0; }
    poly(q.x - 0.120 * (q.y / 0.68).abs().powf(2.2), q.y, &[[1.532, -0.1], [1.532, 0.680], [1.930, 0.560], [1.930, -0.1]], 0.030)
}
fn rear(q: Vec3) -> f32 {
    if q.z < 0.90 || q.x < 2.9 { return 1.0; }
    poly(q.x - 0.040 * (q.y / 0.68).powi(2), q.y, &[[3.215, -0.1], [3.215, 0.500], [3.505, 0.570], [3.505, -0.1]], 0.030)
}
fn glass(q: Vec3) -> f32 {
    if q.y < 0.40 || q.z < 0.8 { return 1.0; }
    poly(q.x, q.z, &[[1.800, 0.940], [2.060, 1.196], [2.095, 1.212], [2.852, 1.222], [2.862, 0.944]], 0.012)
}
fn quarter(q: Vec3) -> f32 {
    if q.y < 0.40 || q.z < 0.8 { return 1.0; }
    poly(q.x, q.z, &[[2.846, 1.222], [2.915, 1.220], [3.115, 0.990], [3.095, 0.966], [2.850, 0.944]], 0.014)
}

fn cut() -> Cut {
    Cut {
        coupe: Coupe {
            form: FORM, front: 0.330, wall: 1.500, post: 2.840, seat: 3.130, back: 4.350, floor: 0.232, cowl: 0.880, belt: 0.915, boot: 0.490,
            pillar: [[1.720, 0.720, 0.945], [1.880, 0.650, 1.090], [2.050, 0.560, 1.210]], quarter: [[2.990, 0.560, 1.232], [3.210, 0.630, 1.090], [3.400, 0.680, 0.960]],
            rails: 0.380, track: [1.420, 1.420], tyre: TYRE, kg: 0.76, brow: 0.735, bumpers: [[0.150, 0.420, 0.490], [4.475, 0.420, 0.590]],
        },
        cell: 0.0092, wide: 0.90, arch, low, nose: front, hood, scuttle, door, sill, roof, deck: shelf, boot, tail: stern, screen, rear, glass, quarter,
        vent: Some([[2.010, 0.950], [2.085, 1.204]]), over: Finish::Paint, cloth: (mild, 0.9), bright: true, behind: None, bed: None,
    }
}

const LAMP: [f32; 2] = [0.686, 0.655];

fn face(b: &mut Bench, nose: &Mesh) {
    let steel = mild();
    let mouth = |p: Vec3| { let q = r(p); poly(q.y, q.z + 0.020 * ease(0.44, 0.0, q.y) * ease(0.70, 0.58, q.z), &[[-0.1, 0.574], [0.430, 0.574], [0.492, 0.738], [-0.1, 0.738]], 0.026) };
    let eye = |p: Vec3| { let q = r(p); Vec2::new(q.y - LAMP[0], q.z - LAMP[1]).length() - 0.094 };
    let turn = |p: Vec3| { let q = r(p); Vec2::new(q.y - 0.600, q.z - 0.392).length() - 0.041 };
    b.stage = 7;
    b.sheet("nose panel", fold(nose.keep(|p| 0.5225 - p.y).drop(mouth).drop(eye), 0.002, 0.014).both(), Finish::Paint, 0.9, 6.0, &steel);
    b.sheet("front valance", fold(nose.keep(|p| p.y - 0.5180).drop(turn), 0.002, 0.012).both(), Finish::Paint, 0.9, 5.0, &steel);
    let p = FORM.front(0.600, 0.392, 0.0);
    round_lamp(b, "turn lamp", p, FORM.out(p), 0.037, Finish::Chrome, "front valance");
    // each lamp stands in a bucket behind its opening
    let p = FORM.front(LAMP[0], LAMP[1], 0.0);
    let look = Vec3::new(0.10, 0.04, 1.0).normalize();
    let hole = rim_of(&nose.keep(eye), 160);
    b.rides("lamp bucket ~", funnel(&hole, p, [0.04, 0.04], Vec3::NEG_Z, 0.004, 0.060), Finish::Paint, 0.3, "nose panel");
    round_lamp(b, "headlamp", p - Vec3::Z * 0.034, look, 0.082, Finish::Chrome, "nose panel");
    // gills between lamp and mouth
    let mut gills = Mesh::default();
    for i in 0..3 {
        let z = 0.605 + 0.047 * i as f32;
        gills.add(&bead(&(0..=10).map(|j| FORM.front(0.524 + 0.0056 * j as f32, z, 0.0005)).collect::<Vec<_>>(), 0.0030, 0.0085, false));
    }
    b.rides("gills ~", gills, Finish::Paint, 0.2, "nose panel");
    // mouth: a funnel, a honeycomb, one bright bar with an empty frame in the middle
    b.stage = 8;
    let hole = rim_of(&nose.keep(mouth).both(), 400);
    b.sheet("grille surround", funnel(&hole, c(0.0, 0.0, 0.652), [0.03, 0.10], Vec3::NEG_Z, 0.006, 0.075), Finish::Black, 1.2, 1.5, &plastic());
    let deep = |y: f32| 0.152 + bow(y);
    b.sheet("grille", Mesh::grid(16, 90, |s, t| { let y = 0.468 * (2.0 * t - 1.0); c(deep(y) + 0.022, y, 0.566 + 0.164 * s) }), Finish::Black, 2.0, 1.5, &plastic());
    let mut comb = Mesh::default();
    let cell = 0.0115f32;
    for i in -24..=24 {
        for j in 0..9 {
            let m = [i as f32 * cell * 1.732 + if j % 2 == 0 { 0.0 } else { cell * 0.866 }, 0.576 + j as f32 * cell * 1.5];
            if m[0].abs() > 0.420 + 0.34 * (m[1] - 0.58) { continue; }
            let ring: Vec<Vec3> = (0..=6).map(|k| { let a = (k as f32 + 0.5) / 6.0 * TAU; let y = m[0] + cell * 0.95 * a.cos(); c(deep(y), y, m[1] + cell * 0.95 * a.sin()) }).collect();
            comb.add(&bead(&ring, 0.0011, 0.0011, false));
        }
    }
    b.rides("grille comb", comb, Finish::Iron, 1.0, "grille");
    let bar = |y0: f32, y1: f32| bead(&(0..=20).map(|i| { let y = y0 + (y1 - y0) * i as f32 / 20.0; c(deep(y) - 0.012, y, 0.652) }).collect::<Vec<_>>(), 0.005, 0.0065, false);
    let ring = |half: [f32; 2], x: f32, a: f32| {
        let l: Vec<Vec3> = (0..80).map(|i| { let (s, k) = (i as f32 / 80.0 * TAU).sin_cos(); let e = |v: f32| v.signum() * v.abs().powf(0.45); c(x, half[0] * e(k), 0.652 + half[1] * e(s)) }).collect();
        bead(&l, a, a, true)
    };
    b.rides("grille bar", bar(-0.440, -0.088).with(&bar(0.088, 0.440)).with(&ring([0.088, 0.045], deep(0.0) - 0.014, 0.0050)).with(&(0..2).fold(Mesh::default(), |m, i| { let s = 1.0 - 2.0 * i as f32; m.with(&beam(&[c(deep(0.0) - 0.012, 0.0, 0.652 + s * 0.045), c(deep(0.0) - 0.008, 0.0, 0.652 + s * 0.074)], 0.004, 0.004)) })), Finish::Chrome, 0.8, "grille");
    b.rides("mouth lip", bead(&rim_of(&nose.keep(|p| mouth(p) - 0.004).both().offset(0.001), 400), 0.0035, 0.0035, true), Finish::Chrome, 0.3, "nose panel");
    // a slim bumper with two overriders
    // it dips under the mouth, rises under the lamps and goes round the corners to the wheels
    let lift = |y: f32| glide(&[[0.0, -0.022], [0.12, -0.019], [0.30, 0.002], [0.44, 0.016], [0.62, 0.014], [0.86, 0.004]], y.abs());
    let bar = Mesh::grid(20, 150, |s, t| {
        // looking out from between the wheels, from dead ahead round to the arch
        let round = 1.215 * (2.0 * t - 1.0);
        let d = Vec3::new(round.sin(), 0.0, round.cos());
        let p = FORM.from(c(0.720, 0.0, 0.505), d);
        let n = FORM.out(p);
        let n = Vec3::new(n.x, 0.0, n.z).normalize();
        let a = (s - 0.5) * 2.0;
        let end = ease(1.215, 1.150, round.abs());
        p + n * (0.010 + (0.036 + 0.024 * (1.0 - a.abs().powf(2.6))) * (0.45 + 0.55 * end) - 0.030 * a.abs().powi(14)) + Vec3::Y * (lift(p.x) + 0.036 * a * (0.55 + 0.45 * end))
    });
    b.sheet("front bumper", bar, Finish::Chrome, 2.4, 8.5, &hot());
    let guard = |y: f32| { let p = FORM.front(y, 0.500 + lift(y), 0.066); beam(&[p + Vec3::new(0.0, 0.055, -0.010), p + Vec3::Z * 0.012, p + Vec3::new(0.004, -0.060, -0.004), p + Vec3::new(0.008, -0.120, -0.050)], 0.013, 0.012) };
    b.rides("front overrider ~", guard(0.320), Finish::Chrome, 0.8, "front bumper");
    b.rides("front plate", boxed(c(0.055, 0.0, 0.405), [0.152, 0.076, 0.0015], 0.001), Finish::White, 0.3, "front valance");
    b.sheet("radiator cover", Mesh::grid(16, 70, |s, t| {
        let y = 0.60 * (2.0 * t - 1.0);
        let x = 0.120 + bow(y);
        c(x + (0.342 - x) * s, y, 0.752 - 0.020 * s)
    }), Finish::Paint, 1.0, 3.0, &steel);
    for (x, y, reach, kn) in [("front bumper", "front bumper bracket ~", 0.10, 14.0), ("nose panel", "front wing ~", 0.04, 6.0), ("front valance", "front wing ~", 0.04, 6.0), ("nose panel", "front valance", 0.03, 4.0), ("radiator cover", "radiator support", 0.05, 6.0), ("radiator cover", "nose panel", 0.06, 5.0), ("grille surround", "nose panel", 0.04, 3.0), ("grille", "grille surround", 0.07, 3.0)] {
        b.weld(x, y, reach, 0.05, kn);
    }
}

fn stern_parts(b: &mut Bench, k: &Cut, tail: &Mesh, all: &Mesh) {
    let steel = mild();
    let lamp = |p: Vec3| { let q = r(p); poly(q.y, q.z, &[[0.560, 0.690], [0.716, 0.690], [0.700, 0.850], [0.548, 0.850]], 0.012).max(4.2 - q.x) };
    let lamps = |p: Vec3| { let q = r(p); Vec2::new(q.y - 0.560, q.z - 0.470).length() - 0.040 };
    b.stage = 5;
    b.sheet("tail panel", fold(tail.keep(|p| 0.600 - p.y).drop(lamp), 0.002, 0.012).both(), Finish::Paint, 0.9, 5.0, &steel);
    b.sheet("rear valance", fold(tail.keep(|p| p.y - 0.600 + 0.002).drop(lamps), 0.002, 0.012).both(), Finish::Paint, 0.9, 4.0, &steel);
    let p = FORM.back(0.560, 0.470, 0.0);
    round_lamp(b, "reversing lamp", p, FORM.out(p), 0.036, Finish::Chrome, "rear valance");
    b.stage = 8;
    let pan = all.keep(lamp);
    b.sheet("tail lamp housing ~", pan.clone().offset(-0.020).hem(0.002, 0.003, |_| true), Finish::Chrome, 1.5, 0.8, &plastic());
    for i in 0..3 {
        let strip = |grow: f32| pan.keep(|p| { let q = r(p); let u = q.y + (q.z - 0.77) * 0.085; square(u, q.z, [0.563 + 0.0505 * i as f32 - grow, 0.702 - grow], [0.603 + 0.0505 * i as f32 + grow, 0.838 + grow], 0.007) });
        b.rides(&format!("tail lamp {} ~", i + 1), strip(0.0).map(|p| p + Vec3::NEG_Z * 0.0015 * ((p.y * 480.0).sin() * 0.5 + 0.5)).offset(0.004).hem(0.003, 0.018, |_| true), Finish::Red, 0.2, "tail lamp housing ~");
        b.rides(&format!("tail lamp frame {} ~", i + 1), bead(&rim_of(&strip(0.003).offset(0.002), 120), 0.0032, 0.0040, true), Finish::Chrome, 0.1, "tail lamp housing ~");
    }
    // filler cap in the middle
    let p = FORM.back(0.0, 0.765, 0.0);
    b.rides("fuel cap", turned(p, Vec3::NEG_Z, &[[0.0, 0.062], [0.010, 0.060], [0.013, 0.050], [0.010, 0.046], [0.012, 0.036], [0.024, 0.030], [0.026, 0.020], [0.024, 0.0]], 64), Finish::Chrome, 0.5, "tail panel");
    b.sheet("rear bumper", k.bumper(all, [0.560, 0.648], |q| 4.210 - q.x, 0.036, 0.018), Finish::Chrome, 2.4, 8.5, &hot());
    let guard = |y: f32| { let p = FORM.back(y, 0.600, 0.056); beam(&[p + Vec3::new(0.0, 0.052, 0.006), p - Vec3::Z * 0.010, p + Vec3::new(0.0, -0.060, 0.002), p + Vec3::new(0.0, -0.120, 0.040)], 0.013, 0.012) };
    b.rides("rear overrider ~", guard(0.300), Finish::Chrome, 0.8, "rear bumper");
    b.rides("rear plate", boxed(FORM.back(0.0, 0.485, 0.020), [0.152, 0.076, 0.0015], 0.001), Finish::White, 0.3, "rear valance");
    for (x, y, reach, kn) in [("rear bumper", "rear bumper bracket ~", 0.13, 14.0), ("tail panel", "quarter panel ~", 0.04, 7.0), ("rear valance", "quarter panel ~", 0.04, 6.0), ("tail panel", "lower back", 0.26, 6.0), ("rear valance", "lower back", 0.20, 6.0), ("tail lamp housing ~", "tail panel", 0.04, 3.0), ("rear valance", "tail panel", 0.03, 4.0)] {
        b.weld(x, y, reach, 0.05, kn);
    }
}

fn trim(b: &mut Bench, k: &Cut) {
    b.stage = 5;
    // the bright mock scoop that ends the hollow
    let l = k.along(&[[3.106, 0.690], [3.082, 0.615], [3.056, 0.540], [3.036, 0.480]], 0.004);
    let mut scoop = bead(&l, 0.006, 0.013, false);
    for i in 0..4 {
        let t = 0.12 + 0.25 * i as f32;
        let (x, z) = (3.106 - 0.070 * t, 0.690 - 0.210 * t);
        scoop.add(&beam(&[FORM.side(x + 0.004, z, 0.006), FORM.side(x - 0.034, z - 0.004, 0.007)], 0.0035, 0.007));
    }
    b.rides("mock scoop ~", scoop, Finish::Chrome, 0.4, "quarter panel ~");
    b.stage = 6;
    k.handle(b, 2.740, 0.835);
    k.mirror(b, 1.965, 0.905, Finish::Chrome, true);
    b.stage = 7;
    let mut vents = Mesh::default();
    for s in [1.0f32, -1.0] {
        for i in 0..24 {
            let y = 0.10 + 0.0185 * i as f32;
            let x = 1.455 + 0.105 * (y / 0.70).powi(2);
            let (p, q) = (FORM.top(x, y, 0.0005), FORM.top(x + 0.040, y, 0.0005));
            let f = |p: Vec3| Vec3::new(p.x * s, p.y, p.z);
            vents.add(&beam(&[f(p), f(q)], 0.0038, 0.0008));
        }
    }
    b.rides("scuttle vents", vents, Finish::Black, 0.1, "scuttle panel");
    wipers(b, &[[[0.40, 0.030], [-0.10, 0.080]], [[-0.14, 0.030], [-0.58, 0.110]]], |y, h| {
        let p = FORM.top(1.490 + 0.120 * (y / 0.68f32).abs().powf(2.2) + 0.80 * h, y.abs(), 0.010);
        Vec3::new(y, p.y, p.z)
    }, "scuttle panel");
    let a = FORM.top(1.380, 0.770, 0.0);
    b.rides("aerial", turned(Vec3::new(-a.x, a.y - 0.004, a.z), Vec3::Y, &[[0.0, 0.016], [0.012, 0.010], [0.020, 0.003], [0.40, 0.0018], [0.76, 0.0010], [0.77, 0.0]], 16), Finish::Steel, 0.1, "front wing right");
    b.stage = 5;
    b.rides("sill strip ~", bead(&k.along(&[[1.24, 0.288], [2.2, 0.288], [3.139, 0.294]], 0.001), 0.0035, 0.010, false), Finish::Chrome, 0.6, "sill panel ~");
    let p = FORM.back(0.0, 0.868, 0.0);
    b.rides("boot lock", turned(p, Vec3::NEG_Z, &[[0.0, 0.014], [0.006, 0.013], [0.008, 0.0]], 28), Finish::Chrome, 0.1, "tail panel");
}

pub(crate) fn wheels(b: &mut Bench) {
    // a full cover: fine rings, twelve pressed vanes, a cap with three ears left off
    let half = 0.072;
    let grow = TYRE.bead / 0.190;
    let mut cover = Mesh::grid(70, 360, |a, t| {
        let q = 0.186 * grow * (1.0 - a);
        let (s, k) = (t * TAU).sin_cos();
        let rings = 0.0022 * (q * TAU / 0.0088).sin() * ease(0.060, 0.070, q) * ease(0.150, 0.140, q);
        let x = glide(&[[0.0, 0.034], [0.040, 0.034], [0.055, 0.028], [0.075, 0.032], [0.130, 0.043], [0.155, 0.046], [0.170, 0.050], [0.182, 0.046], [0.190, 0.034]], q / grow);
        // spokes over the rings
        let u = ((t * 5.0).fract() - 0.5).abs() * 2.0;
        let vane = 0.0085 * ease(0.86, 0.94, u) * ease(0.050, 0.062, q) * ease(0.155, 0.140, q);
        Vec3::new(half - 0.040 + x + rings * (1.0 - ease(0.84, 0.90, u)) + vane, q * k, q * s)
    }).weld(1e-6);
    cover.add(&turned(Vec3::X * (half - 0.006), Vec3::X, &[[0.0, 0.040], [0.016, 0.038], [0.022, 0.030], [0.020, 0.026], [0.024, 0.014], [0.026, 0.0]], 56));
    let rim = barrel(TYRE.bead, half);
    b.stage = 10;
    for (axle, x) in [("front", FORM.axle), ("rear", FORM.rear)] {
        let hub = c(x, 0.710, TYRE.hub);
        let lump = if axle == "front" { "front ~ corner" } else { "rear axle" };
        shoe(b, axle, lump, hub, TYRE, (rim.clone(), Finish::Black), vec![("cover", cover.clone(), Finish::Steel)], [8.0, 7.0]);
        b.inner(&format!("{axle} tyre band ~"), TYRE.band(0.2400, 0.2520).moved(hub), Finish::White, 0.05, lump);
    }
}

pub(crate) fn cabin_parts(b: &mut Bench, k: &Cut) {
    let axis = Vec3::new(0.0, 0.40, -0.92).normalize();
    k.furnish(b, &Cabin {
        seat: [2.060, 0.345, 0.415],
        bucket: Bucket { front: Vec3::ZERO, wide: 0.250, tall: 0.500, lean: 0.170, sewn: Sewn::Along, rest: Rest::None, hug: 0.022, kg: 14.0 },
        back: [2.760, 0.480],
        dash: &[[1.600, 0.890], [1.680, 0.912], [1.780, 0.918], [1.835, 0.910], [1.852, 0.892], [1.838, 0.874], [1.808, 0.862], [1.800, 0.790], [1.805, 0.758], [1.835, 0.742], [1.838, 0.715], [1.790, 0.670], [1.700, 0.640]],
        dash_wide: 0.630, dash_finish: Finish::Leather,
        helm: Helm { at: c(1.960, 0.345, 0.815), axis, r: 0.200, grip: 0.0100, spokes: &[0.0, 1.95, -1.95], broad: 0.020, slot: true, flat: 0.0, rim: Finish::Leather, arms: Finish::Chrome, pad: 0.040 },
        pedals: 3,
    });
    // two hooded hollows: a strip of figures between two round dials, and the glove box
    let on = |y: f32, z: f32, d: f32| c(1.808 - (0.862 - z) * 0.10 + 0.035 * (y / 0.63f32).powi(4) + d, y, z);
    let panel = |y0: f32, y1: f32, d: f32| Mesh::grid(10, 60, |s, t| {
        let round = 0.036 * (1.0 - (1.0 - (2.0 * s - 1.0).powi(2)).max(0.0).sqrt());
        let (a, z) = (y0 + round, y1 - round);
        on(a + (z - a) * t, 0.778 + 0.078 * s, d)
    }).hem(0.0015, 0.010, |_| true);
    b.rides("instrument panel", panel(0.105, 0.580, 0.008), Finish::Black, 0.7, "dash");
    b.rides("instrument frame", bead(&rim_of(&panel(0.103, 0.582, 0.010), 260), 0.003, 0.003, true), Finish::Chrome, 0.2, "dash");
    b.rides("glove box lid", panel(-0.580, -0.140, 0.008), Finish::Black, 1.0, "dash");
    b.rides("glove box frame", bead(&rim_of(&panel(-0.582, -0.138, 0.010), 260), 0.003, 0.003, true), Finish::Chrome, 0.2, "dash");
    let look = Vec3::new(0.0, 0.10, -0.99).normalize();
    dials(b, "dials", &[Dial { at: on(0.532, 0.817, 0.018), r: 0.034, reads: 0.6 }, Dial { at: on(0.153, 0.817, 0.018), r: 0.034, reads: 0.4 }], look, Finish::Chrome, 0.010, "dash");
    b.rides("speed strip", Mesh::grid(4, 30, |s, t| on(0.205 + 0.275 * t, 0.812 + 0.030 * s, 0.0145)), Finish::Dial, 0.1, "dash");
    let mut marks = Mesh::default();
    for i in 0..25 {
        let y = 0.215 + 0.0106 * i as f32;
        let tall = if i % 2 == 0 { 0.0075 } else { 0.004 };
        marks.add(&boxed(on(y, 0.838 - tall, 0.0155), [0.0011, tall, 0.0004], 0.0002));
        marks.add(&boxed(on(0.3425 + (y - 0.3425) * 0.55, 0.796, 0.0145), [0.0006, 0.007, 0.0004], 0.0002));
    }
    b.rides("speed marks", marks, Finish::White, 0.02, "dash");
    b.rides("speed needle", boxed(on(0.455, 0.823, 0.0165), [0.0012, 0.010, 0.0004], 0.0002), Finish::Red, 0.01, "dash");
    b.rides("radio", boxed(on(-0.018, 0.822, 0.010), [0.085, 0.024, 0.008], 0.004), Finish::Chrome, 1.4, "dash");
    b.rides("radio face", boxed(on(-0.018, 0.826, 0.0185), [0.046, 0.011, 0.001], 0.001), Finish::Dial, 0.1, "dash");
    let mut knobs = Mesh::default();
    for (y, z) in [(0.050f32, 0.822f32), (-0.086, 0.822), (0.560, 0.752), (0.500, 0.752), (0.180, 0.752), (0.130, 0.752), (0.045, 0.752), (-0.080, 0.752)] {
        knobs.add(&turned(on(y, z, if z > 0.8 { 0.018 } else { 0.020 }), Vec3::NEG_Z, &[[0.0, 0.009], [0.014, 0.0095], [0.018, 0.0080], [0.019, 0.0]], 24));
    }
    b.rides("knobs", knobs, Finish::Chrome, 0.2, "dash");
    k.console(b, &[[1.850, 0.470], [1.900, 0.488], [2.000, 0.480], [2.250, 0.462], [2.500, 0.462], [2.680, 0.470], [2.700, 0.430]], 0.080, 2.070, Finish::Black);
}

/// The engine and all that turns with it, black with coloured covers.
pub(crate) fn power(k: &Cut, b: &mut Bench) {
    k.coupe.works(b, 0.060, 0.88, |n, f| match n { "engine block" | "cylinder head left" | "cylinder head right" | "inlet manifold" => Finish::Black, "rocker cover left" | "rocker cover right" | "air cleaner" => Finish::Second, _ => f }, false);
}

fn make() -> (Vec<Piece>, Vec<Fix>) {
    let mut b = Bench::default();
    let k = cut();
    k.coupe.build(&mut b);
    power(&k, &mut b);
    wheels(&mut b);
    let s = k.dress(&mut b);
    face(&mut b, &s.nose);
    stern_parts(&mut b, &k, &s.tail, &s.all);
    trim(&mut b, &k);
    cabin_parts(&mut b, &k);
    k.hang(&mut b);
    b.done()
}
