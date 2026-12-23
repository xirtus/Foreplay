// SPDX-License-Identifier: MPL-2.0
//! Paisley, second drawing: the same fastback with its skin, face and tail measured off the
//! factory's own side views and photographs of the parts. Shell, engine and wheels are those of the
//! first (`paisley`), the cabin is in `muscle`. The belt lies lower, the doors sit further back, the roof falls in one
//! line to a low tail, and the soft nose carries square lamp frames and two deep nostrils.

use crate::chassis::Coupe;
use crate::damask_v2::{cut_of, walls};
use crate::hardtop::Cut;
use crate::kit::{Bench, Car, Finish, Piece, boxed, turned};
use crate::paisley;
use crate::rig::Fix;
use crate::shape::{Mesh, ease};
use crate::tailor::*;
use crate::works::{bead, beam, glide, rim_of, smooth_max};
use bevy_math::{Vec2, Vec3};

pub const CAR: Car = Car { name: "paisley-v2", make, ..paisley::CAR };

const FORM: Form = Form { skin: body, axle: 0.965, rear: 3.708, tail: 4.850 };

fn c(x: f32, y: f32, z: f32) -> Vec3 { FORM.c(x, y, z) }
fn r(p: Vec3) -> Vec3 { FORM.r(p) }

/// Middle of a headlamp: out from the middle, and up.
const LAMP: [f32; 2] = [0.655, 0.655];

fn sweep(y: f32) -> f32 {
    // a prow between the nostrils, which lie back to the lamps; then the corner
    glide(&[[0.0, -0.016], [0.030, -0.010], [0.065, 0.008], [0.30, 0.040], [0.50, 0.086], [0.60, 0.116], [0.70, 0.146], [0.80, 0.196], [0.90, 0.300]], y)
}
fn nose(y: f32, z: f32) -> f32 {
    // upright down to the foot of the nostrils, then well back to the chin
    let mid = glide(&[[0.22, 0.420], [0.28, 0.320], [0.33, 0.236], [0.38, 0.186], [0.43, 0.146], [0.455, 0.108], [0.475, 0.062], [0.50, 0.022], [0.53, 0.005], [0.58, 0.000], [0.68, 0.000], [0.72, 0.006], [0.745, 0.020], [0.770, 0.044], [0.795, 0.078], [0.822, 0.130], [0.860, 0.215], [0.920, 0.340], [1.000, 0.500]], z);
    // the corners with the turn lamps stand upright
    let corner = glide(&[[0.22, 0.300], [0.28, 0.215], [0.33, 0.165], [0.40, 0.122], [0.46, 0.104], [0.495, 0.092], [0.515, 0.050], [0.53, 0.010]], z);
    let mid = if z < 0.53 { mid + (corner - mid) * ease(0.44, 0.55, y) } else { mid };
    let low = ease(0.48, 0.40, z);
    mid + sweep(y) * (1.0 - 0.40 * low) + 0.04 * low * (y / 0.9).powi(4)
}
fn tail(y: f32, z: f32) -> f32 {
    glide(&[[0.24, 4.55], [0.285, 4.700], [0.34, 4.790], [0.40, 4.825], [0.47, 4.838], [0.54, 4.845], [0.62, 4.850], [0.68, 4.842], [0.713, 4.826], [0.738, 4.790], [0.765, 4.700], [0.80, 4.540], [0.90, 4.20]], z) - 0.185 * (y / 0.93).abs().powf(3.0)
}
fn shoulder(x: f32) -> f32 {
    glide(&[[0.05, 0.748], [0.12, 0.768], [0.25, 0.790], [0.45, 0.822], [0.70, 0.848], [0.965, 0.862], [1.30, 0.872], [1.70, 0.875], [1.95, 0.872], [2.40, 0.862], [2.90, 0.850], [3.15, 0.850], [3.45, 0.862], [3.75, 0.870], [4.05, 0.862], [4.30, 0.838], [4.55, 0.795], [4.80, 0.722], [4.95, 0.670]], x)
}
fn deck(x: f32, y: f32) -> f32 {
    let crown = glide(&[[0.0, 0.020], [0.28, 0.033], [0.60, 0.036], [0.92, 0.034], [1.25, 0.044], [1.60, 0.052], [1.80, 0.055], [3.80, 0.050], [4.05, 0.072], [4.22, 0.068], [4.44, 0.030], [4.60, 0.008], [4.83, -0.002]], x);
    // the hood stands up between two creases, with a ridge down its middle
    let ahead = ease(1.75, 1.50, x) * ease(0.10, 0.40, x);
    let across = ease(0.82, 0.30, y);
    shoulder(x) + crown * across + ahead * (0.010 * ease(0.47, 0.42, y) + 0.012 * ease(0.055, 0.0, y))
}
fn flank(x: f32, z: f32) -> f32 {
    let plan = glide(&[[0.05, 0.780], [0.25, 0.835], [0.50, 0.878], [0.95, 0.915], [1.35, 0.908], [1.80, 0.894], [2.40, 0.890], [2.90, 0.902], [3.35, 0.923], [3.75, 0.930], [4.15, 0.915], [4.50, 0.882], [4.80, 0.842]], x);
    let fall = glide(&[[0.14, -0.120], [0.20, -0.084], [0.30, -0.048], [0.42, -0.018], [0.54, 0.0], [0.61, 0.002], [0.69, -0.008], [0.76, -0.030], [0.82, -0.062], [0.88, -0.110], [0.95, -0.190]], z);
    let lip = |a: f32, h: f32, k: f32| { let d = Vec2::new(x - a, z - 0.30).length(); k * ease(h + 0.17, h + 0.01, d) };
    plan + fall + lip(FORM.axle, 0.392, 0.016).max(lip(FORM.rear, 0.392, 0.020))
}
fn cabin(x: f32, y: f32, z: f32) -> f32 {
    let k = (y / 0.70).abs();
    let screen = (z - 0.905 - (x - 1.742 - 0.200 * k.powf(2.2)) * 0.577) * 0.866;
    let line = glide(&[[2.10, 1.150], [2.277, 1.213], [2.361, 1.255], [2.529, 1.279], [2.763, 1.280], [3.099, 1.267], [3.367, 1.230], [3.592, 1.166], [3.90, 1.048], [4.223, 0.921], [4.441, 0.838], [4.60, 0.765]], x);
    let over = (z - line + 0.036 * k.powf(2.6)) * 0.93;
    let side = (y - 0.782 + (z - 0.92) * 0.555 + 0.045 * ((z - 1.06) / 0.2).powi(2) - 0.040 * ease(3.1, 3.9, x) + 0.10 * ease(4.0, 4.5, x)) * 0.88;
    smooth_max(smooth_max(over, screen, 0.024), side, 0.060)
}
fn body(q: Vec3) -> f32 {
    let ends = (nose(q.y, q.z) - q.x).max(q.x - tail(q.y, q.z)) * 0.80;
    let shell = smooth_max(q.y - flank(q.x, q.z), (q.z - deck(q.x, q.y)) * 0.95, 0.062);
    let shell = smooth_max(shell, ends, 0.026);
    if q.z < 0.72 || q.x < 1.50 || q.x > 4.6 { shell } else { smin(shell, cabin(q.x, q.y, q.z), 0.034) }
}

fn arch(q: Vec3) -> f32 {
    if q.y < 0.60 { return 0.3; }
    square(q.x, q.z, [0.575, -0.40], [1.355, 0.700], 0.385).min(square(q.x, q.z, [3.318, -0.40], [4.098, 0.688], 0.385))
}
fn low(x: f32) -> f32 {
    glide(&[[0.0, 0.335], [0.25, 0.330], [0.50, 0.306], [0.62, 0.296], [1.35, 0.205], [2.2, 0.207], [3.32, 0.212], [4.10, 0.256], [4.55, 0.268], [4.70, 0.310], [4.90, 0.370]], x)
}
fn front(q: Vec3) -> f32 {
    if q.x > 0.8 { return 1.0; }
    (q.x - 0.215 - 0.130 * ease(0.40, 0.90, q.y)).max(q.z - 0.92)
}
fn stern(q: Vec3) -> f32 {
    if q.x < 4.2 { return 1.0; }
    (4.735 - 0.185 * (q.y / 0.93).abs().powf(3.0) - q.x).max(-boot(q))
}
/// Rear edge of the hood, over the foot of the screen.
fn cowl(y: f32) -> f32 { 1.655 + 0.150 * (y / 0.72).powi(2) }
fn hood(q: Vec3) -> f32 {
    if q.z < 0.60 || q.x > 2.0 { return 1.0; }
    (0.215 + 0.130 * ease(0.40, 0.90, q.y) - q.x).max(q.x - cowl(q.y)).max(q.y - 0.690 + 0.020 * q.x)
}
fn scuttle(q: Vec3) -> f32 {
    if q.z < 0.60 || q.x > 2.3 { return 1.0; }
    (cowl(q.y) - q.x).max(q.y - 0.660).max(q.x - 2.02)
}
fn door(q: Vec3) -> f32 {
    if q.y < 0.55 { return 1.0; }
    poly(q.x, q.z, &[[1.741, 0.262], [1.741, 0.57], [1.757, 0.684], [1.823, 0.800], [1.893, 0.874], [2.60, 0.862], [3.222, 0.846], [3.197, 0.553], [3.135, 0.262]], 0.010)
}
fn sill(q: Vec3) -> f32 {
    if q.y < 0.55 { return 1.0; }
    (1.735 - q.x).max(q.x - 3.140).max(q.z - 0.370)
}
fn roof(q: Vec3) -> f32 {
    if q.x < 1.80 || q.x > 4.5 { return 0.3; }
    // the leaded joint runs across the pillar behind the glass
    let line = glide(&[[1.80, 0.875], [2.60, 0.862], [3.23, 0.846], [3.36, 0.890], [3.52, 0.945], [3.80, 0.945], [4.05, 0.915], [4.40, 0.900]], q.x);
    (line - q.z).min((q.x - 4.225).max(q.y - 0.560).max(0.84 - q.z))
}
fn shelf(q: Vec3) -> f32 {
    if q.x < 3.9 || q.x > 4.5 || q.z < 0.7 { return 1.0; }
    square(q.x, q.y, [4.080, -0.7], [4.285, 0.560], 0.004).max(-roof(q) + 0.001)
}
/// The lid turns down over the tail as far as the lamps.
fn boot(q: Vec3) -> f32 {
    if q.x < 4.1 || q.z < 0.6 { return 1.0; }
    poly(q.x, q.y, &[[4.285, -0.1], [4.285, 0.622], [4.620, 0.606], [5.000, 0.590], [5.000, -0.1]], 0.004).max(0.676 - q.z)
}
fn screen(q: Vec3) -> f32 {
    if q.z < 0.84 || q.x > 2.7 || q.x < 1.5 { return 1.0; }
    poly(q.x - 0.200 * (q.y / 0.70).abs().powf(2.2), q.y, &[[1.785, -0.1], [1.785, 0.710], [2.262, 0.560], [2.262, -0.1]], 0.040)
}
fn rear(q: Vec3) -> f32 {
    if q.z < 0.85 || q.x < 3.3 { return 1.0; }
    // it wraps round the corners
    poly(q.x + 0.120 * (q.y / 0.66).powi(2), q.y, &[[3.625, -0.1], [3.640, 0.570], [3.860, 0.665], [4.165, 0.700], [4.190, -0.1]], 0.050)
}
fn glass(q: Vec3) -> f32 {
    if q.y < 0.40 || q.z < 0.8 { return 1.0; }
    poly(q.x, q.z, &[[2.075, 0.892], [2.342, 1.130], [2.430, 1.174], [2.760, 1.176], [3.214, 1.122], [3.252, 1.085], [3.200, 0.905], [3.150, 0.874]], 0.022).max(0.745 - (q.z - 0.92) * 0.555 - 0.045 * ((q.z - 1.06) / 0.2).powi(2) - q.y)
}
fn none(_: Vec3) -> f32 { 1.0 }

fn cut() -> Cut {
    Cut {
        coupe: Coupe {
            form: FORM, front: 0.470, wall: 1.640, post: 3.190, seat: 3.450, back: 4.610, floor: 0.240, cowl: 0.835, belt: 0.850, boot: 0.440,
            pillar: [[1.965, 0.740, 0.905], [2.180, 0.660, 1.050], [2.400, 0.560, 1.190]], quarter: [[3.260, 0.570, 1.180], [3.540, 0.660, 1.050], [3.880, 0.730, 0.890]],
            rails: 0.400, track: [1.530, 1.520], tyre: paisley::TYRE, kg: 0.98, brow: 0.715, bumpers: [[0.300, 0.400, 0.430], [4.790, 0.430, 0.455]],
        },
        cell: 0.0092, wide: 0.97, arch, low, nose: front, hood, scuttle, door, sill, roof, deck: shelf, boot, tail: stern, screen, rear, glass, quarter: none,
        vent: None, over: Finish::Paint, cloth: (mild, 0.9), bright: true, behind: None, bed: None,
    }
}

/// One nostril, seen from ahead.
const NOSTRIL: [[f32; 2]; 14] = [
    [0.052, 0.534], [0.064, 0.518], [0.200, 0.521], [0.400, 0.538], [0.465, 0.552], [0.500, 0.584], [0.514, 0.630], [0.511, 0.682], [0.494, 0.712], [0.455, 0.727], [0.300, 0.737], [0.110, 0.737],
    [0.062, 0.734], [0.052, 0.718],
];

fn face(b: &mut Bench, nose: &Mesh) {
    let steel = mild();
    let soft = plastic();
    let hole_of = cut_of(&NOSTRIL, 0.022);
    let nostril = |p: Vec3| { let q = r(p); hole_of(q.y, q.z) };
    let eye = |p: Vec3| { let q = r(p); square(q.y, q.z, [LAMP[0] - 0.100, LAMP[1] - 0.099], [LAMP[0] + 0.100, LAMP[1] + 0.099], 0.074) };
    let turn = |p: Vec3| { let q = r(p); square(q.y, q.z, [0.548, 0.412], [0.700, 0.500], 0.024) };
    // under the soft nose, a slot; the seam climbs over the turn lamps
    let seam = |y: f32| 0.458 + 0.058 * ease(0.47, 0.55, y);
    let slot = |p: Vec3| { let q = r(p); square(q.y, q.z, [-0.460, 0.443], [0.460, 0.474], 0.010) };
    b.stage = 8;
    b.sheet("front bumper cover", fold(nose.keep(|p| seam(r(p).y) + 0.0015 - p.y).drop(nostril).drop(eye).drop(slot), 0.003, 0.016).both(), Finish::Paint, 5.0, 15.0, &soft);
    b.sheet("front valance", fold(nose.keep(|p| p.y - seam(r(p).y) + 0.0015).drop(turn).drop(slot), 0.002, 0.012).both(), Finish::Paint, 1.0, 5.0, &steel);
    let hole = rim_of(&nose.keep(nostril), 260);
    // bright rim, then a grey throat to a fine square mesh
    b.rides("nostril lip ~", bead(&hole, 0.0060, 0.0060, true), Finish::Chrome, 0.2, "front bumper cover");
    let mid = Vec3::new(0.285, 0.640, 0.0);
    b.sheet("nostril ~", walls(&hole, |p| Vec3::new(mid.x + (p.x - mid.x) * 0.92, mid.y + (p.y - mid.y) * 0.84, c(0.125 + sweep(p.x), 0.0, 0.0).z)), Finish::Silver, 1.5, 0.6, &soft);
    let inside = |y: f32, z: f32| hole_of(mid.x + (y - mid.x) / 0.92, mid.y + (z - mid.y) / 0.84);
    let at = |y: f32, z: f32, d: f32| c(0.112 + d + sweep(y), y, z);
    let backing = Mesh::grid(20, 50, |s, t| at(0.040 + 0.490 * t, 0.505 + 0.245 * s, 0.020));
    b.sheet("grille ~", backing, Finish::Black, 2.0, 0.5, &soft);
    let mut comb = Mesh::default();
    let mut run = |a: [f32; 2], d: [f32; 2], n: usize| {
        let l: Vec<[f32; 2]> = (0..=n).map(|i| [a[0] + d[0] * i as f32, a[1] + d[1] * i as f32]).filter(|p| inside(p[0], p[1]) < -0.001).collect();
        if let (Some(p), Some(q)) = (l.first(), l.last()) {
            let l: Vec<Vec3> = (0..=6).map(|i| { let t = i as f32 / 6.0; at(p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t, 0.0) }).collect();
            comb.add(&Mesh::tube(&l, 0.0014, 6));
        }
    };
    for i in 0..30 { run([0.066 + 0.0155 * i as f32, 0.500], [0.0, 0.002], 130); }
    for j in 0..18 { run([0.040, 0.522 + 0.0125 * j as f32], [0.004, 0.0], 124); }
    b.rides("grille mesh ~", comb, Finish::Iron, 0.4, "grille ~");
    // square frames with round corners, a silver throat, the lamp at its end
    let hole = rim_of(&nose.keep(eye), 220);
    let p = hole.iter().sum::<Vec3>() / 220.0;
    b.rides("lamp bezel ~", bead(&hole, 0.0055, 0.0055, true), Finish::Chrome, 0.2, "front bumper cover");
    let lamp = Vec3::new(p.x, p.y, p.z - 0.030);
    let d = Vec3::new(0.05, 0.02, 1.0).normalize();
    b.rides("lamp bucket ~", walls(&hole, |q| { let k = Vec3::new(q.x - lamp.x, q.y - lamp.y, 0.0).normalize_or_zero() * 0.0900; lamp + k - d * 0.012 }), Finish::Silver, 0.3, "front bumper cover");
    round_lamp(b, "headlamp", lamp, d, 0.0840, Finish::Chrome, "front bumper cover");
    // turn lamps: clear, with a bright cross
    let lens = nose.keep(turn);
    let rim = rim_of(&lens, 160);
    b.rides("turn lamp bowl ~", walls(&rim, |q| Vec3::new(0.624 + (q.x - 0.624) * 0.6, 0.456 + (q.y - 0.456) * 0.6, q.z - 0.040)).with(&lens.clone().map(|p| Vec3::new(0.624 + (p.x - 0.624) * 0.62, 0.456 + (p.y - 0.456) * 0.62, p.z - 0.040))), Finish::Mirror, 0.2, "front valance");
    b.rides("turn lamp ~", lens.clone().map(|p| p - Vec3::Z * (0.006 + 0.0015 * ((p.y * 420.0).sin() * 0.5 + 0.5))).hem(0.002, 0.008, |_| true), Finish::LampGlass, 0.2, "front valance");
    let across = |a: [f32; 2], z: [f32; 2]| beam(&(0..=8).map(|i| { let t = i as f32 / 8.0; FORM.front(a[0] + (z[0] - a[0]) * t, a[1] + (z[1] - a[1]) * t, 0.001) }).collect::<Vec<_>>(), 0.0028, 0.0028);
    b.rides("turn lamp frame ~", bead(&rim, 0.0040, 0.0040, true).with(&across([0.550, 0.456], [0.698, 0.456])).with(&across([0.624, 0.414], [0.6241, 0.498])), Finish::Chrome, 0.1, "front valance");
    b.sheet("front bumper bar", beam(&[c(0.420, -0.66, 0.455), c(0.330, -0.40, 0.455), c(0.300, 0.0, 0.455), c(0.330, 0.40, 0.455), c(0.420, 0.66, 0.455)], 0.018, 0.036), Finish::Under, 2.4, 10.0, &hot());
    b.rides("front plate", boxed(c(0.072, 0.0, 0.384), [0.152, 0.076, 0.0015], 0.001), Finish::White, 0.3, "front valance");
    b.sheet("radiator cover", Mesh::grid(20, 70, |s, t| {
        let y = 0.60 * (2.0 * t - 1.0);
        let x = 0.165 + sweep(y.abs());
        c(x + (0.482 - x) * s, y, 0.744 - 0.012 * s)
    }), Finish::Black, 1.0, 3.5, &steel);
    for (x, y, reach, kn) in [("front bumper bar", "front bumper bracket ~", 0.10, 14.0), ("front bumper cover", "front bumper bar", 0.30, 4.0), ("front bumper cover", "front wing ~", 0.04, 4.0), ("front valance", "front bumper cover", 0.04, 4.0), ("front valance", "front wing ~", 0.04, 5.0), ("nostril ~", "front bumper cover", 0.05, 3.0), ("grille ~", "nostril ~", 0.06, 3.0), ("radiator cover", "radiator support", 0.06, 6.0), ("radiator cover", "front bumper cover", 0.12, 3.0)] {
        b.weld(x, y, reach, 0.05, kn);
    }
}

/// One tail lamp, seen from behind: square inboard, rounded off along the top outboard.
const TAIL_LAMP: [[f32; 2]; 9] = [[0.392, 0.553], [0.782, 0.553], [0.788, 0.566], [0.776, 0.596], [0.752, 0.626], [0.716, 0.650], [0.670, 0.663], [0.620, 0.667], [0.392, 0.667]];

fn stern_parts(b: &mut Bench, tail: &Mesh, all: &Mesh) {
    let steel = mild();
    let lamp = |p: Vec3| { let q = r(p); poly(q.y, q.z, &TAIL_LAMP, 0.004).max(4.3 - q.x) };
    b.stage = 5;
    b.sheet("tail panel", fold(tail.keep(|p| 0.488 - p.y).drop(lamp), 0.002, 0.012).both(), Finish::Paint, 0.9, 6.0, &steel);
    b.sheet("rear valance", fold(tail.keep(|p| p.y - 0.486), 0.002, 0.012).both(), Finish::Paint, 0.9, 5.0, &steel);
    b.stage = 8;
    let pan = all.keep(lamp);
    let rim = rim_of(&pan, 260);
    b.sheet("tail lamp housing ~", pan.clone().map(|p| p + Vec3::Z * 0.024).with(&walls(&rim, |p| p + Vec3::Z * 0.024)), Finish::Black, 1.5, 0.8, &plastic());
    // two long lenses one above the other, each with a white square inboard
    let lens = |y0: f32, y1: f32, z0: f32, z1: f32| pan.keep(|p| { let q = r(p); square(q.y, q.z, [y0, z0], [y1, z1], 0.004).max(lamp(p) + 0.012) })
        .map(|p| p + Vec3::Z * 0.008).hem(0.002, 0.014, |_| true);
    let (lo, hi) = ([0.560, 0.6065], [0.6135, 0.660]);
    b.rides("tail lamp ~", lens(0.463, 0.800, lo[0], lo[1]).with(&lens(0.463, 0.800, hi[0], hi[1])), Finish::Red, 0.4, "tail lamp housing ~");
    b.rides("reversing lamp ~", lens(0.402, 0.457, lo[0], lo[1]).with(&lens(0.402, 0.457, hi[0], hi[1])), Finish::White, 0.1, "tail lamp housing ~");
    b.rides("tail lamp frame ~", bead(&rim, 0.0045, 0.0045, true), Finish::Chrome, 0.2, "tail panel");
    // the bumper steps down under the plate and wraps round to the sides
    let blade = |s: f32, t: f32| {
        let round = 0.960 * (2.0 * t - 1.0);
        let d = Vec3::new(round.sin(), 0.0, -round.cos());
        let y = FORM.from(c(3.960, 0.0, 0.455), d).x.abs();
        let dip = ease(0.250, 0.185, y);
        let (lo, hi) = (0.396 + 0.004 * dip, 0.512 - 0.062 * dip);
        let z = lo + (hi - lo) * s;
        let p = FORM.from(c(3.960, 0.0, z), d);
        let n = FORM.out(p);
        let n = Vec3::new(n.x, 0.0, n.z).normalize();
        let a = (s - 0.5) * 2.0;
        p + n * (0.012 + 0.030 * (1.0 - a.abs().powf(2.6)) + 0.010 * ease(0.95, 0.5, y) - 0.020 * a.abs().powi(12))
    };
    b.sheet("rear bumper", Mesh::grid(20, 190, |s, t| blade(1.0 - s, t)), Finish::Chrome, 2.4, 11.0, &hot());
    b.rides("rear plate", boxed(FORM.back(0.0, 0.542, 0.014), [0.152, 0.076, 0.0015], 0.001), Finish::White, 0.3, "tail panel");
    let p = FORM.back(0.0, 0.692, 0.0);
    b.rides("boot lock", turned(p, Vec3::NEG_Z, &[[0.0, 0.013], [0.006, 0.012], [0.008, 0.008], [0.007, 0.0]], 28), Finish::Chrome, 0.1, "boot lid");
    for (x, y, reach, kn) in [("rear bumper", "rear bumper bracket ~", 0.13, 14.0), ("tail panel", "quarter panel ~", 0.04, 7.0), ("rear valance", "quarter panel ~", 0.04, 6.0), ("tail panel", "lower back", 0.28, 6.0), ("rear valance", "lower back", 0.24, 6.0), ("tail lamp housing ~", "tail panel", 0.04, 3.0), ("rear valance", "tail panel", 0.03, 4.0)] {
        b.weld(x, y, reach, 0.05, kn);
    }
}

fn trim(b: &mut Bench, k: &Cut, all: &Mesh) {
    // two scoops just behind the nostrils, open to the front, fading into the hood
    b.stage = 9;
    let tall = |q: f32| (1.0 - q.abs().powf(6.0)).max(0.0).sqrt();
    let scoop = Mesh::grid(70, 60, |s, t| {
        let q = 2.0 * t - 1.0;
        FORM.top(0.300 + 0.700 * s, 0.257 + 0.131 * (1.0 - 0.18 * s) * q, -0.0015) + Vec3::Y * 0.050 * (1.0 - s).powf(0.85) * tall(q)
    });
    b.rides("hood scoop ~", scoop.clone().with(&scoop.keep(|p| r(p).x - 0.42).offset(-0.006).flipped()), Finish::Paint, 1.2, "hood");
    b.rides("hood scoop mouth ~", Mesh::grid(10, 50, |s, t| {
        let q = 2.0 * t - 1.0;
        FORM.top(0.350, 0.257 + 0.127 * q, 0.0) + Vec3::Y * 0.045 * s * tall(q)
    }), Finish::Black, 0.2, "hood");
    // louvres along the rear edge of the hood
    let mut vents = Mesh::default();
    for i in 0..25 {
        let y = 0.045 + 0.0165 * i as f32;
        let x = cowl(y) - 0.085;
        vents.add(&beam(&[FORM.top(x, y, 0.0005), FORM.top(x + 0.052, y, 0.0005)], 0.0042, 0.0008));
    }
    b.rides("hood louvres ~", vents, Finish::Black, 0.1, "hood");
    b.stage = 6;
    k.handle(b, 3.092, 0.717);
    k.mirror(b, 2.170, 0.858, Finish::Paint, false);
    b.stage = 8;
    let chip = |x: f32, z: f32, w: f32, h: f32, off: f32| k.plate(all, move |q| square(q.x, q.z, [x - w, z - h], [x + w, z + h], 0.004).max(0.6 - q.y), off);
    for (n, x, z, f, on) in [("front side marker", 0.373f32, 0.550f32, Finish::Amber, "front wing ~"), ("rear side marker", 4.376, 0.481, Finish::Red, "quarter panel ~")] {
        b.rides(&format!("{n} upper ~"), chip(x, z + 0.0150, 0.064, 0.011, 0.004), f, 0.05, on);
        b.rides(&format!("{n} lower ~"), chip(x, z - 0.0150, 0.064, 0.011, 0.004), f, 0.05, on);
    }
    b.stage = 7;
    // the blades park low, just behind the hood
    wipers(b, &[[[0.42, 0.006], [-0.10, 0.030]], [[-0.14, 0.006], [-0.60, 0.040]]], |y, h| {
        let p = FORM.top(1.770 + 0.200 * (y / 0.70f32).abs().powf(2.2) + 0.87 * h, y.abs(), 0.010);
        Vec3::new(y, p.y, p.z)
    }, "scuttle panel");
    b.stage = 5;
    b.rides("sill strip ~", bead(&k.along(&[[1.43, 0.232], [2.4, 0.234], [3.27, 0.240]], 0.001), 0.0035, 0.010, false), Finish::Chrome, 0.6, "sill panel ~");
}

fn make() -> (Vec<Piece>, Vec<Fix>) {
    let mut b = Bench::default();
    let k = cut();
    k.coupe.build(&mut b);
    // the haunch swells just behind the sill: keep its inner beam inside the skin
    for p in b.parts.iter_mut().filter(|p| p.name.starts_with("sill ") || p.name.starts_with("rear torque box")) {
        p.mesh = std::mem::take(&mut p.mesh).map(|v| {
            let q = r(v);
            Vec3::new(v.x.signum() * v.x.abs().min(FORM.side(q.x, q.z, -0.014).x), v.y, v.z)
        });
    }
    // the shelf climbs to the foot of the long rear window
    if let Some(p) = b.parts.iter_mut().find(|p| p.name == "parcel shelf") {
        p.mesh.add(&Mesh::grid(10, 60, |s, t| FORM.c(3.980 + 0.150 * s, (0.69 - 0.10 * s) * (2.0 * t - 1.0), 0.820 + 0.115 * s)));
        p.mesh = std::mem::take(&mut p.mesh).weld(6e-3);
    }
    paisley::power(&k, &mut b);
    paisley::wheels(&mut b, &FORM);
    let s = k.dress(&mut b);
    face(&mut b, &s.nose);
    stern_parts(&mut b, &s.tail, &s.all);
    trim(&mut b, &k, &s.all);
    crate::muscle::paisley(&mut b, &k);
    k.hang(&mut b);
    // the beam inside the door is carried by the hinges and the latch, not by the skin
    b.weld("door beam ~", "hinge post ~", 0.16, 0.05, 14.0);
    b.weld("door beam ~", "lock post ~", 0.16, 0.05, 11.0);
    b.done()
}
