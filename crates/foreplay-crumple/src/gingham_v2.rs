// SPDX-License-Identifier: MPL-2.0
//! Gingham, second drawing: the same coupe with its skin, face and tail measured off photographs
//! of the parts it was built from. Shell, engine and wheels are those of the first
//! (`gingham`), the cabin is in `muscle`. The lamps stand back in hooded surrounds with three gills beside each, the hood
//! itself is the upper lip of the mouth, and the tail sits in a frame of lid, corners and bumper.

use crate::chassis::Coupe;
use crate::damask_v2::{cut_of, ring, walls};
use crate::gingham;
use crate::hardtop::Cut;
use crate::kit::{Bench, Car, Finish, Piece, boxed, turned};
use crate::rig::Fix;
use crate::shape::{Mesh, ease};
use crate::tailor::*;
use crate::works::{bead, beam, glide, rim_of, smooth_max};
use bevy_math::{Vec2, Vec3};
use std::f32::consts::TAU;

pub const CAR: Car = Car { name: "gingham-v2", make, ..gingham::CAR };

const FORM: Form = Form { skin: body, axle: 0.800, rear: 3.543, tail: 4.562 };

fn c(x: f32, y: f32, z: f32) -> Vec3 { FORM.c(x, y, z) }
fn r(p: Vec3) -> Vec3 { FORM.r(p) }

/// Middle of a headlamp: out from the middle, and up.
const LAMP: [f32; 2] = [0.716, 0.672];
/// Where the hood ends over the mouth.
const LIP: f32 = 0.7475;
/// The mouth: a flat vee below, leaning ends, the hood above.
const MOUTH: &[[f32; 2]] = &[[-0.498, 0.580], [0.0, 0.562], [0.498, 0.580], [0.530, LIP], [-0.530, LIP]];

/// How far the face falls back from the middle.
fn bow(y: f32) -> f32 { 0.075 * (y.abs() / 0.86).powf(1.6) + 0.022 * ease(0.62, 0.88, y.abs()) }

fn nose(y: f32, z: f32) -> f32 {
    // leaning forward from the bumper up to the brow, then over
    glide(&[[0.22, 0.330], [0.27, 0.200], [0.305, 0.160], [0.35, 0.122], [0.41, 0.102], [0.50, 0.104], [0.55, 0.122], [0.59, 0.112], [0.636, 0.090], [0.695, 0.066], [0.742, 0.050], [0.764, 0.052], [0.785, 0.068], [0.806, 0.105], [0.830, 0.190], [0.900, 0.400]], z) + bow(y)
}
/// How far back the plate stands that carries the lamp and its gills.
fn plate(y: f32) -> f32 { 0.116 + 0.060 * ease(0.552, 0.640, y) }
/// The opening under the brow where the face lies ahead of that plate.
fn hollow(q: Vec3) -> f32 {
    let round = Vec2::new(q.y - LAMP[0], q.z - LAMP[1]).length() - 0.101;
    round.min(square(q.y, q.z, [0.552, 0.540], [LAMP[0], LAMP[1] + 0.101], 0.012)).max(nose(q.y, q.z) + 0.004 - plate(q.y))
}
fn tail(y: f32, z: f32) -> f32 {
    let k = 0.070 * (y / 0.86).abs().powf(2.6);
    glide(&[[0.32, 4.250], [0.41, 4.345], [0.497, 4.425], [0.556, 4.472], [0.66, 4.532], [0.738, 4.560], [0.802, 4.546], [0.862, 4.522], [0.900, 4.496], [0.928, 4.455], [0.96, 4.34]], z) - k
}
fn shoulder(x: f32) -> f32 {
    glide(&[[0.05, 0.795], [0.18, 0.812], [0.30, 0.830], [0.46, 0.846], [0.80, 0.864], [1.20, 0.876], [1.60, 0.887], [2.20, 0.899], [2.75, 0.910], [2.88, 0.918], [3.00, 0.940], [3.13, 0.956], [3.40, 0.960], [3.70, 0.959], [4.10, 0.949], [4.36, 0.936], [4.50, 0.918]], x)
}
fn deck(x: f32, y: f32) -> f32 {
    // the hood swells between two soft edges; the boot lid lies a little low between the wings
    shoulder(x) + 0.020 * ease(0.60, 0.40, y) * ease(1.55, 1.3, x) * ease(0.05, 0.45, x) + 0.010 * ease(0.40, 0.0, y) * ease(1.55, 1.3, x)
        + 0.010 * ease(1.3, 1.6, x) * ease(2.6, 2.0, x) * ease(0.7, 0.2, y) - 0.016 * ease(3.3, 3.7, x) * ease(0.80, 0.62, y)
}
fn crease(x: f32) -> f32 {
    glide(&[[0.10, 0.696], [0.60, 0.704], [1.60, 0.716], [2.80, 0.722], [3.12, 0.728], [3.40, 0.735]], x)
}
fn flank(x: f32, z: f32) -> f32 {
    let plan = glide(&[[0.05, 0.818], [0.25, 0.838], [0.50, 0.852], [0.85, 0.863], [1.50, 0.864], [2.30, 0.862], [3.00, 0.864], [3.55, 0.866], [4.00, 0.854], [4.35, 0.828], [4.55, 0.800]], x);
    let k = crease(x);
    let fall = glide(&[[0.16, -0.095], [0.23, -0.056], [0.32, -0.032], [0.45, -0.014], [0.60, -0.003], [0.70, 0.0], [0.78, -0.013], [0.85, -0.036], [0.92, -0.074], [1.0, -0.140]], z);
    // the hollow fades in behind the front wheel and is shut by the hip
    let end = 3.115 - (0.72 - z) * 0.33;
    let floor = 0.424 + 0.016 * ease(1.3, 2.8, x);
    let hollow = 0.016 * ease(k + 0.001, k - 0.012, z) * ease(floor, floor + 0.035, z) * ease(end, end - 0.022, x) * ease(1.05, 1.60, x);
    let ridge = 0.006 * ease(k - 0.020, k - 0.002, z) * ease(k + 0.030, k, z) * ease(3.4, 3.1, x) * ease(0.1, 0.4, x);
    let lip = |a: f32, h: f32| { let d = Vec2::new(x - a, z - 0.28).length(); 0.012 * ease(h + 0.11, h + 0.01, d) };
    plan + fall - hollow + ridge + lip(0.815, 0.375).max(lip(3.555, 0.405))
}
fn cabin(x: f32, y: f32, z: f32) -> f32 {
    let k = (y / 0.68).abs();
    let screen = (z - 0.905 - (x - 1.500 - 0.120 * k.powf(2.2)) * 0.735) * 0.80;
    let line = glide(&[[1.90, 1.205], [2.05, 1.260], [2.25, 1.287], [2.55, 1.298], [2.85, 1.297], [3.05, 1.288], [3.22, 1.264], [3.5, 1.20]], x);
    let over = (z - line + 0.024 * k.powi(3)) * 0.98;
    let back = (z - 1.262 + (x - 3.235 - 0.040 * k.powi(2)) * 0.800) * 0.78;
    let side = (y - 0.752 + (z - 0.92) * 0.455 + 0.030 * ((z - 1.08) / 0.2).powi(2) - 0.030 * ease(3.0, 3.6, x)) * 0.91;
    smooth_max(smooth_max(smooth_max(over, back, 0.034), screen, 0.022), side, 0.040)
}
fn body(q: Vec3) -> f32 {
    let ends = (nose(q.y, q.z) - q.x).max(q.x - tail(q.y, q.z)) * 0.72;
    let shell = smooth_max(q.y - flank(q.x, q.z), (q.z - deck(q.x, q.y)) * 0.97, 0.050);
    let shell = smooth_max(shell, ends, 0.020);
    if q.z < 0.75 || q.x < 1.3 || q.x > 4.2 { shell } else { smin(shell, cabin(q.x, q.y, q.z), 0.016) }
}

fn arch(q: Vec3) -> f32 {
    if q.y < 0.55 { return 0.3; }
    square(q.x, q.z, [0.446, -0.40], [1.188, 0.646], 0.366).min(square(q.x, q.z, [3.202, -0.40], [3.912, 0.696], 0.350))
}
fn low(x: f32) -> f32 {
    glide(&[[0.0, 0.290], [0.30, 0.264], [0.45, 0.256], [1.15, 0.218], [2.0, 0.222], [3.2, 0.232], [3.92, 0.360], [4.2, 0.392], [4.42, 0.432], [4.6, 0.450]], x)
}
/// Lamp surrounds and the strip under the mouth; below the bumper, the valance.
fn front(q: Vec3) -> f32 {
    if q.x > 0.6 { return 1.0; }
    let up = (q.x - 0.196 - bow(q.y) * 0.5).max(q.z - 0.900).max(-lid(q));
    up.max(0.520 - q.z).min((q.x - 0.216 - bow(q.y) * 0.5).max(q.z - 0.520))
}
/// Corners, lamp panel and valance: all behind the seam that runs down the corner.
fn stern(q: Vec3) -> f32 {
    if q.x < 4.0 { return 1.0; }
    (glide(&[[0.36, 4.270], [0.55, 4.350], [0.72, 4.398], [0.95, 4.364]], q.z) - 0.6 * bow(q.y) + 0.052 - q.x).max(-boot(q))
}
fn hood(q: Vec3) -> f32 {
    if q.z < 0.70 || q.x > 1.8 { return 1.0; }
    (q.x - 1.415 - 0.105 * (q.y / 0.70).powi(2)).max(lid(q))
}
/// Between the hood's sides, which spread toward the screen, and above its lip.
fn lid(q: Vec3) -> f32 { (q.y - glide(&[[0.06, 0.548], [0.14, 0.562], [0.24, 0.594], [0.40, 0.622], [1.45, 0.686]], q.x)).max(LIP - q.z) }
fn scuttle(q: Vec3) -> f32 {
    if q.z < 0.60 || q.x > 2.0 { return 1.0; }
    (1.415 + 0.105 * (q.y / 0.70).powi(2) - q.x).max(q.y - 0.686).max(q.x - 1.72)
}
fn door(q: Vec3) -> f32 {
    if q.y < 0.55 { return 1.0; }
    poly(q.x, q.z, &[[1.640, 0.328], [1.632, 0.60], [1.628, 0.862], [1.645, 0.922], [2.866, 0.930], [2.860, 0.720], [2.792, 0.328]], 0.008)
}
fn sill(q: Vec3) -> f32 {
    if q.y < 0.55 { return 1.0; }
    (1.620 - q.x).max(q.x - 2.800).max(q.z - 0.420)
}
fn roof(q: Vec3) -> f32 {
    if q.x < 1.60 || q.x > 3.85 { return 0.3; }
    let line = glide(&[[1.60, 0.922], [2.86, 0.930], [3.05, 0.955], [3.20, 0.978], [3.85, 0.980]], q.x);
    (line - q.z).min((q.x - 3.605).max(q.y - 0.60).max(0.93 - q.z))
}
fn shelf(q: Vec3) -> f32 {
    if q.x < 3.4 || q.x > 4.0 || q.z < 0.8 { return 1.0; }
    square(q.x, q.y, [3.490, -0.7], [3.745, 0.600], 0.004).max(-roof(q) + 0.001)
}
/// The lid turns down over the tail as far as the lamp panel.
fn boot(q: Vec3) -> f32 {
    if q.x < 3.6 || q.z < 0.8 { return 1.0; }
    poly(q.x, q.y, &[[3.745, -0.1], [3.745, 0.660], [4.300, 0.692], [4.700, 0.700], [4.700, -0.1]], 0.004).max(0.8690 - q.z)
}
fn screen(q: Vec3) -> f32 {
    if q.z < 0.88 || q.x > 2.3 || q.x < 1.4 { return 1.0; }
    poly(q.x - 0.120 * (q.y / 0.68).abs().powf(2.2), q.y, &[[1.532, -0.1], [1.532, 0.680], [1.930, 0.560], [1.930, -0.1]], 0.030)
}
fn rear(q: Vec3) -> f32 {
    if q.z < 0.90 || q.x < 2.9 { return 1.0; }
    poly(q.x - 0.040 * (q.y / 0.68).powi(2), q.y, &[[3.280, -0.1], [3.280, 0.500], [3.560, 0.572], [3.560, -0.1]], 0.030)
}
fn glass(q: Vec3) -> f32 {
    if q.y < 0.40 || q.z < 0.8 { return 1.0; }
    poly(q.x, q.z, &[[1.800, 0.940], [2.060, 1.196], [2.095, 1.212], [2.852, 1.222], [2.862, 0.944]], 0.012)
}
fn quarter(q: Vec3) -> f32 {
    if q.y < 0.40 || q.z < 0.8 { return 1.0; }
    poly(q.x, q.z, &[[2.846, 1.222], [2.930, 1.222], [3.132, 0.988], [3.110, 0.964], [2.850, 0.944]], 0.014)
}

fn cut() -> Cut {
    Cut {
        coupe: Coupe {
            form: FORM, front: 0.330, wall: 1.500, post: 2.840, seat: 3.130, back: 4.350, floor: 0.232, cowl: 0.880, belt: 0.915, boot: 0.490,
            pillar: [[1.720, 0.720, 0.945], [1.880, 0.650, 1.090], [2.050, 0.560, 1.210]], quarter: [[3.030, 0.560, 1.232], [3.255, 0.630, 1.090], [3.450, 0.680, 0.960]],
            rails: 0.380, track: [1.420, 1.420], tyre: gingham::TYRE, kg: 0.76, brow: 0.735, bumpers: [[0.120, 0.420, 0.490], [4.500, 0.420, 0.600]],
        },
        cell: 0.0088, wide: 0.90, arch, low, nose: front, hood, scuttle, door, sill, roof, deck: shelf, boot, tail: stern, screen, rear, glass, quarter,
        vent: Some([[2.010, 0.950], [2.085, 1.204]]), over: Finish::Paint, cloth: (mild, 0.9), bright: true, behind: None, bed: None,
    }
}

/// Across a bumper guard: flat behind, round ahead.
fn round(w: f32) -> [Vec2; 13] {
    std::array::from_fn(|i| {
        let (s, k) = (i as f32 / 12.0 * TAU / 2.0).sin_cos();
        Vec2::new(-w * k.signum() * k.abs().powf(0.7), 0.021 * s.max(0.0).powf(0.7) - 0.010)
    })
}

fn face(b: &mut Bench, nose: &Mesh) {
    let steel = mild();
    let y = |p: Vec3| r(p).y;
    let hole = cut_of(MOUTH, 0.018);
    let mouth = |p: Vec3| hole(p.x, p.y).min(square(p.x, p.y, [-0.525, 0.70], [0.525, 0.80], 0.001));
    let eye = |p: Vec3| Vec2::new(y(p) - LAMP[0], p.y - LAMP[1]).length() - 0.0915;
    let turn = |p: Vec3| Vec2::new(y(p) - 0.690, p.y - 0.403).length() - 0.041;
    let upper = nose.keep(|p| 0.5220 - p.y);
    b.stage = 7;
    b.sheet("nose panel", fold(upper.keep(|p| y(p) - 0.5450).drop(mouth), 0.002, 0.014).both(), Finish::Paint, 0.9, 3.0, &steel);
    b.sheet("headlamp surround ~", upper.keep(|p| 0.5470 - y(p)).drop(|p| hollow(r(p))).hem(0.0018, 0.012, |_| true), Finish::Paint, 2.5, 1.6, &alloy());
    b.sheet("front valance", fold(nose.keep(|p| p.y - 0.5180).drop(turn), 0.002, 0.012).both(), Finish::Paint, 0.9, 4.5, &steel);
    let p = FORM.front(0.690, 0.403, 0.0);
    let d = FORM.out(p);
    b.rides("turn lamp bowl ~", turned(p - d * 0.030, d, &[[0.0, 0.0], [0.004, 0.022], [0.028, 0.036]], 48).flipped(), Finish::Mirror, 0.1, "front valance");
    b.rides("turn lamp lens ~", turned(p - d * 0.002, d, &[[0.0, 0.0355], [0.008, 0.033], [0.0125, 0.026], [0.0115, 0.021], [0.0145, 0.014], [0.0150, 0.0]], 60), Finish::AmberLens, 0.1, "front valance");
    b.rides("turn lamp ring ~", turned(p - d * 0.006, d, &[[0.0, 0.0425], [0.010, 0.0420], [0.015, 0.0390], [0.012, 0.0360], [0.0, 0.0345]], 60), Finish::Chrome, 0.1, "front valance");
    // walls run back from the opening to the plate the lamp stands on
    let on = |y: f32, z: f32| c(plate(y).max(self::nose(y, z) + 0.003), y, z);
    let rim = rim_of(&nose.keep(|p| hollow(r(p))), 260);
    b.sheet("headlamp bucket ~", walls(&rim.iter().map(|p| *p - Vec3::Z * 0.0015).collect::<Vec<_>>(), |p| on(p.x, p.y) - Vec3::Z * 0.002), Finish::Paint, 1.5, 0.4, &alloy());
    let back = Mesh::grid(80, 100, |s, t| on(0.545 + 0.280 * t, 0.530 + 0.250 * s));
    b.sheet("headlamp plate ~", back.keep(|p| hollow(r(p)) - 0.002).drop(eye), Finish::Paint, 1.5, 0.5, &alloy());
    round_lamp(b, "headlamp", on(LAMP[0], LAMP[1]) + Vec3::Z * 0.004, Vec3::Z, 0.0835, Finish::Chrome, "headlamp plate ~");
    // three upright gills, deepest beside the mouth
    let gills = (0..3).fold(Mesh::default(), |m, i| {
        let y = 0.570 + 0.0175 * i as f32;
        m.with(&Mesh::tube(&(0..=14).map(|k| on(y, 0.606 + 0.0088 * k as f32)).collect::<Vec<_>>(), 0.0052, 12))
    });
    b.rides("gills ~", gills, Finish::Paint, 0.1, "headlamp plate ~");

    b.stage = 8;
    let rim: Vec<Vec3> = ring(MOUTH, 0.018, 0.010).iter().map(|p| FORM.front(p.x, p.y, 0.0)).collect();
    let deep = |y: f32| 0.112 + bow(y);
    b.sheet("grille surround", walls(&rim.iter().map(|p| *p - Vec3::Z * 0.004).collect::<Vec<_>>(), |p| Vec3::new(p.x * 0.955, 0.655 + (p.y - 0.655) * 0.86, c(deep(p.x) + 0.012, 0.0, 0.0).z)), Finish::Iron, 1.2, 1.5, &plastic());
    b.sheet("grille", Mesh::grid(16, 90, |s, t| { let y = 0.505 * (2.0 * t - 1.0); c(deep(y) + 0.020, y, 0.570 + 0.170 * s) }), Finish::Black, 2.0, 1.5, &plastic());
    let mut comb = Mesh::default();
    let cell = 0.0105f32;
    for i in -28..=28 {
        for j in 0..11 {
            let m = [i as f32 * cell * 1.732 + if j % 2 == 0 { 0.0 } else { cell * 0.866 }, 0.576 + j as f32 * cell * 1.5];
            if hole(m[0] * 1.045, 0.655 + (m[1] - 0.655) * 1.14) > -0.006 { continue; }
            let ring: Vec<Vec3> = (0..=6).map(|k| { let a = (k as f32 + 0.5) / 6.0 * TAU; let y = m[0] + cell * 0.95 * a.cos(); c(deep(y), y, m[1] + cell * 0.95 * a.sin()) }).collect();
            comb.add(&bead(&ring, 0.0012, 0.0012, false));
        }
    }
    b.rides("grille comb", comb, Finish::Iron, 1.0, "grille");
    // one bar across, thicker toward the empty frame in the middle, and two short posts
    let z0 = 0.654;
    let bar = |s: f32| Mesh::grid(8, 30, |a, t| {
        let y = 0.128 + 0.362 * t;
        let (u, v) = (a * TAU).sin_cos();
        let k = 1.0 - 0.45 * t;
        c(deep(y) - 0.012 - 0.006 * v, y * s, z0 + 0.0085 * k * u)
    }).weld(1e-6);
    let frame = |half: [f32; 2], x: f32, a: f32| {
        let l: Vec<Vec3> = (0..96).map(|i| { let (s, k) = (i as f32 / 96.0 * TAU).sin_cos(); let e = |v: f32| v.signum() * v.abs().powf(0.38); c(x + bow(half[0] * e(k)), half[0] * e(k), z0 + half[1] * e(s)) }).collect();
        bead(&l, a, a, true)
    };
    let posts = [-1.0f32, 1.0].iter().fold(Mesh::default(), |m, s| m.with(&Mesh::tube(&[c(deep(0.0) - 0.014, 0.0, z0 + s * 0.046), c(deep(0.0) - 0.010, 0.0, z0 + s * 0.082)], 0.0032, 10)));
    b.rides("grille bar", bar(1.0).with(&bar(-1.0)).with(&frame([0.127, 0.0385], deep(0.0) - 0.036, 0.0030)).with(&posts), Finish::Chrome, 0.8, "grille");
    b.rides("grille frame", frame([0.134, 0.0445], deep(0.0) - 0.024, 0.0090).with(&Mesh::grid(10, 40, |s, t| { let y = 0.126 * (2.0 * t - 1.0); c(deep(0.0) - 0.014 + bow(y), y, z0 + 0.040 * (2.0 * s - 1.0)) })), Finish::Iron, 0.4, "grille");
    // bright along the foot and the ends of the mouth, never under the hood
    let n = rim.len();
    let high = |i: usize| rim[i % n].y > LIP - 0.006;
    let first = (0..n).find(|&i| high(i) && !high(i + 1)).unwrap_or(0) + 1;
    let foot: Vec<Vec3> = (first..first + n).take_while(|&i| !high(i)).map(|i| rim[i % n] + Vec3::Z * 0.001).collect();
    b.rides("grille moulding", bead(&foot, 0.0042, 0.0042, false), Finish::Chrome, 0.3, "nose panel");

    // the bumper dips in the middle, rises under the lamps, and goes round to the wheels
    let lift = |y: f32| glide(&[[0.0, -0.030], [0.12, -0.027], [0.32, -0.012], [0.50, 0.003], [0.66, 0.006], [0.86, -0.002]], y.abs());
    let blade = |s: f32, t: f32| {
        // looking out from between the wheels, from dead ahead round to the arch
        let round = 1.205 * (2.0 * t - 1.0);
        let p = FORM.from(c(0.720, 0.0, 0.500), Vec3::new(round.sin(), 0.0, round.cos()));
        let n = FORM.out(p);
        let n = Vec3::new(n.x, 0.0, n.z).normalize();
        let a = (s - 0.5) * 2.0;
        let end = ease(1.205, 1.110, round.abs());
        let tall = 0.030 + 0.009 * ease(0.30, 0.70, p.x.abs());
        let ahead = 0.036 * ease(0.80, 0.0, p.x.abs());
        p + n * (0.010 + (0.030 + ahead + 0.026 * (1.0 - a.abs().powf(2.4))) * (0.40 + 0.60 * end) - 0.030 * a.abs().powi(14)) + Vec3::Y * (lift(p.x) + tall * a * (0.50 + 0.50 * end))
    };
    b.sheet("front bumper", Mesh::grid(22, 170, blade), Finish::Chrome, 2.4, 8.5, &hot());
    // painted filler between the blade and the face
    b.sheet("stone deflector", Mesh::grid(10, 140, |s, t| {
        let t = 0.5 + 0.84 * (t - 0.5);
        let p = blade(0.90, t) - Vec3::Z * 0.012;
        let q = FORM.front(p.x * 0.985, 0.536, 0.001);
        p.lerp(q, s) - Vec3::Y * 0.010 * (s * std::f32::consts::PI).sin()
    }), Finish::Paint, 0.9, 1.8, &steel);
    let guard = |y: f32| {
        let k = blade(0.5, 0.5 + y * 0.40);
        let k = Vec3::new(y, k.y, k.z);
        Mesh::sweep(&crate::shape::path(&[k + Vec3::new(0.0, 0.010, 0.004), k + Vec3::new(0.004, -0.050, 0.006), k + Vec3::new(0.012, -0.115, -0.040), k + Vec3::new(0.018, -0.185, -0.110)], 0.008), &round(0.020), true, false, |_| Vec3::Z, |t| 0.75 + 0.35 * t)
    };
    b.rides("front bumper guard ~", guard(0.400), Finish::Chrome, 0.8, "front bumper");
    b.rides("front plate", boxed(c(0.052, 0.0, 0.392), [0.152, 0.076, 0.0015], 0.001), Finish::White, 0.3, "front valance");
    b.sheet("radiator cover", Mesh::grid(16, 70, |s, t| {
        let y = 0.60 * (2.0 * t - 1.0);
        let x = 0.128 + bow(y);
        c(x + (0.342 - x) * s, y, 0.744 - 0.012 * s)
    }), Finish::Paint, 1.0, 3.0, &steel);
    for (x, y, reach, kn) in [("front bumper", "front bumper bracket ~", 0.12, 14.0), ("headlamp surround ~", "front wing ~", 0.04, 6.0), ("headlamp bucket ~", "headlamp surround ~", 0.02, 4.0), ("headlamp plate ~", "headlamp bucket ~", 0.02, 4.0), ("headlamp surround ~", "nose panel", 0.03, 4.0), ("headlamp surround ~", "front valance", 0.04, 4.0), ("front valance", "front wing ~", 0.04, 6.0), ("nose panel", "front valance", 0.03, 4.0), ("stone deflector", "nose panel", 0.04, 3.0), ("stone deflector", "front bumper", 0.04, 3.0), ("radiator cover", "radiator support", 0.05, 6.0), ("radiator cover", "headlamp surround ~", 0.08, 5.0), ("grille surround", "nose panel", 0.05, 3.0), ("grille", "grille surround", 0.07, 3.0)] {
        b.weld(x, y, reach, 0.05, kn);
    }
}

/// Each corner has three upright lamps, every one in a frame of its own.
const TAIL_LAMPS: [f32; 3] = [0.587, 0.661, 0.735];

fn stern_parts(b: &mut Bench, tail: &Mesh, all: &Mesh) {
    let steel = mild();
    let one = |p: Vec3, i: usize| square(r(p).y, p.y, [TAIL_LAMPS[i] - 0.0305, 0.6830], [TAIL_LAMPS[i] + 0.0305, 0.8290], 0.013);
    let any = |p: Vec3| if r(p).x < 4.2 { 1.0 } else { (0..3).map(|i| one(p, i)).fold(1.0, f32::min) };
    let back_up = |p: Vec3| Vec2::new(r(p).y - 0.645, p.y - 0.500).length() - 0.038;
    let corner = |p: Vec3| (0.788 - r(p).y).min(0.868 - p.y);
    b.stage = 5;
    let upper = tail.keep(|p| 0.600 - p.y);
    // the panel with the lamps lies back in its frame of lid, corners and bumper
    let back = |m: Mesh| m.map(|p| p + Vec3::Z * 0.022);
    b.sheet("tail panel", fold(back(upper.drop(corner).drop(any)), 0.002, 0.012).both(), Finish::Paint, 0.9, 5.0, &steel);
    b.sheet("quarter extension ~", upper.keep(|p| corner(p) + 0.002).hem(0.0018, 0.012, |_| true), Finish::Paint, 2.5, 1.3, &alloy());
    b.sheet("rear valance", fold(tail.keep(|p| p.y - 0.598).drop(back_up), 0.002, 0.012).both(), Finish::Paint, 0.9, 4.0, &steel);
    let p = FORM.back(0.645, 0.500, 0.0);
    round_lamp(b, "reversing lamp", p, FORM.out(p), 0.034, Finish::Chrome, "rear valance");
    b.stage = 8;
    let behind = back(all.keep(|p| if r(p).x < 4.2 { 1.0 } else { square(r(p).y, p.y, [0.545, 0.672], [0.776, 0.840], 0.010) }));
    b.sheet("tail lamp housing ~", behind.offset(-0.016), Finish::Black, 1.5, 0.8, &plastic());
    for i in 0..3 {
        let patch = |grow: f32| back(all.keep(|p| if r(p).x < 4.2 { 1.0 } else { one(p, i) - grow }));
        // the lens breaks outward along its middle
        let lens = patch(-0.005).map(|p| p + Vec3::NEG_Z * (0.007 + 0.013 * (1.0 - (p.y - 0.752).abs() / 0.073).clamp(0.0, 1.0) + 0.0008 * (p.y * 900.0).sin()));
        b.rides(&format!("tail lamp {} ~", i + 1), lens.hem(0.002, 0.016, |_| true), Finish::Red, 0.2, "tail lamp housing ~");
        let l = rim_of(&patch(-0.0005), 140);
        let bezel = |off: f32, a: f32| bead(&l.iter().map(|p| *p + Vec3::NEG_Z * (off + 0.012 * (1.0 - (p.y - 0.752).abs() / 0.073).clamp(0.0, 1.0))).collect::<Vec<_>>(), a, a, true);
        b.rides(&format!("tail lamp frame {} ~", i + 1), bezel(0.002, 0.0046).with(&bezel(0.009, 0.0038)), Finish::Chrome, 0.1, "tail panel");
    }
    let p = FORM.back(0.0, 0.752, -0.022);
    b.rides("fuel cap", turned(p, Vec3::NEG_Z, &[[0.0, 0.060], [0.014, 0.060], [0.022, 0.057], [0.024, 0.050], [0.020, 0.045], [0.019, 0.038], [0.024, 0.035], [0.028, 0.026], [0.030, 0.0]], 72), Finish::Chrome, 0.5, "tail panel");
    let notches = (0..24).fold(Mesh::default(), |m, i| { let (s, k) = (i as f32 / 24.0 * TAU).sin_cos(); m.with(&boxed(p + Vec3::new(0.0605 * k, 0.0605 * s, -0.012), [0.0022, 0.0022, 0.009], 0.0008)) });
    b.rides("fuel cap grip", notches, Finish::Chrome, 0.05, "tail panel");
    // the bumper stands well off in the middle and turns up at its ends
    let blade = |s: f32, t: f32| {
        let round = 0.905 * (2.0 * t - 1.0);
        let p = FORM.from(c(3.750, 0.0, 0.620), Vec3::new(round.sin(), 0.0, -round.cos()));
        let n = FORM.out(p);
        let n = Vec3::new(n.x, 0.0, n.z).normalize();
        let a = (s - 0.5) * 2.0;
        let y = p.x.abs();
        let (lo, hi) = (0.584 - 0.010 * ease(0.60, 0.84, y), 0.654 + 0.062 * ease(0.62, 0.85, y));
        let z = lo + (hi - lo) * s;
        let near = FORM.from(c(3.750, 0.0, z), Vec3::new(round.sin(), 0.0, -round.cos()));
        let near = if (z - 0.620).abs() < 1e-3 { p } else { near };
        let edge = near + n * (0.016 + 0.030 * ease(0.86, 0.0, y) + 0.026 * (1.0 - a.abs().powf(2.4)) - 0.024 * a.abs().powi(14));
        Vec3::new(edge.x, z, edge.z)
    };
    b.sheet("rear bumper", Mesh::grid(22, 160, |s, t| blade(1.0 - s, t)), Finish::Chrome, 2.4, 8.5, &hot());
    let guard = |y: f32| {
        let k = blade(0.3, 0.5 + 0.44 * y);
        let k = Vec3::new(y, k.y, k.z);
        Mesh::sweep(&crate::shape::path(&[k + Vec3::new(0.0, 0.010, -0.004), k + Vec3::new(0.002, -0.050, -0.002), k + Vec3::new(0.006, -0.105, 0.034), k + Vec3::new(0.010, -0.160, 0.085)], 0.008), &round(0.018), true, false, |_| Vec3::NEG_Z, |t| 0.8 + 0.3 * t)
    };
    b.rides("rear bumper guard ~", guard(0.330), Finish::Chrome, 0.8, "rear bumper");
    b.rides("rear plate", boxed(FORM.back(0.0, 0.500, 0.020), [0.152, 0.076, 0.0015], 0.001), Finish::White, 0.3, "rear valance");
    for (x, y, reach, kn) in [("rear bumper", "rear bumper bracket ~", 0.13, 14.0), ("tail panel", "quarter extension ~", 0.04, 5.0), ("quarter extension ~", "quarter panel ~", 0.04, 7.0), ("quarter extension ~", "rear valance", 0.05, 4.0), ("rear valance", "quarter panel ~", 0.04, 6.0), ("tail panel", "lower back", 0.26, 6.0), ("rear valance", "lower back", 0.20, 6.0), ("tail lamp housing ~", "tail panel", 0.04, 3.0), ("rear valance", "tail panel", 0.03, 4.0)] {
        b.weld(x, y, reach, 0.05, kn);
    }
}

fn trim(b: &mut Bench, k: &Cut) {
    b.stage = 5;
    // the bright bracket that ends the hollow, with five little louvres in it
    let l = k.along(&[[3.052, 0.699], [3.098, 0.692], [3.093, 0.640], [3.064, 0.550], [3.042, 0.482], [3.004, 0.470]], 0.003);
    let mut scoop = Mesh::sweep(&l, &[[-0.004, -0.009], [0.004, -0.009], [0.004, 0.009], [-0.004, 0.009]].map(Vec2::from), true, false, |_| Vec3::X, |_| 1.0);
    for i in 0..5 {
        let t = 0.14 + 0.18 * i as f32;
        let (x, z) = (3.095 - 0.053 * t, 0.690 - 0.205 * t);
        scoop.add(&beam(&[FORM.side(x, z, 0.006), FORM.side(x - 0.024, z - 0.003, 0.006)], 0.0030, 0.006));
    }
    b.rides("quarter panel ornament ~", scoop, Finish::Chrome, 0.4, "quarter panel ~");
    b.stage = 6;
    k.handle(b, 2.752, 0.826);
    k.mirror(b, 1.985, 0.900, Finish::Chrome, true);
    b.stage = 7;
    // six groups of slots in the scuttle
    let mut vents = Mesh::default();
    for i in 0..36 {
        let y = (i as f32 - 17.5) * 0.0165;
        if i % 6 == 5 { continue; }
        let x = 1.455 + 0.105 * (y / 0.70).powi(2);
        let f = |p: Vec3| Vec3::new(p.x * y.signum(), p.y, p.z);
        vents.add(&beam(&[f(FORM.top(x, y.abs(), 0.0005)), f(FORM.top(x + 0.038, y.abs(), 0.0005))], 0.0042, 0.0008));
    }
    b.rides("scuttle vents", vents, Finish::Black, 0.1, "scuttle panel");
    wipers(b, &[[[0.40, 0.030], [-0.10, 0.080]], [[-0.14, 0.030], [-0.58, 0.110]]], |y, h| {
        let p = FORM.top(1.490 + 0.120 * (y / 0.68f32).abs().powf(2.2) + 0.80 * h, y.abs(), 0.010);
        Vec3::new(y, p.y, p.z)
    }, "scuttle panel");
    let a = FORM.top(1.380, 0.760, 0.0);
    b.rides("aerial", turned(Vec3::new(-a.x, a.y - 0.004, a.z), Vec3::Y, &[[0.0, 0.016], [0.012, 0.010], [0.020, 0.003], [0.40, 0.0018], [0.76, 0.0010], [0.77, 0.0]], 16), Finish::Steel, 0.1, "front wing right");
    b.stage = 5;
    b.rides("sill moulding ~", bead(&k.along(&[[1.24, 0.290], [2.2, 0.290], [3.150, 0.296]], 0.001), 0.0035, 0.012, false), Finish::Chrome, 0.6, "sill panel ~");
    b.stage = 9;
    let p = FORM.back(0.0, 0.893, 0.0);
    b.rides("boot lock", turned(p, Vec3::NEG_Z, &[[0.0, 0.015], [0.010, 0.014], [0.012, 0.009], [0.010, 0.0]], 28), Finish::Chrome, 0.1, "boot lid");
}

fn make() -> (Vec<Piece>, Vec<Fix>) {
    let mut b = Bench::default();
    let k = cut();
    k.coupe.build(&mut b);
    gingham::power(&k, &mut b);
    gingham::wheels(&mut b);
    let s = k.dress(&mut b);
    face(&mut b, &s.nose);
    stern_parts(&mut b, &s.tail, &s.all);
    trim(&mut b, &k);
    crate::muscle::gingham(&mut b, &k);
    k.hang(&mut b);
    // the beam inside the door is carried by the hinges and the latch, not by the skin
    b.weld("door beam ~", "hinge post ~", 0.16, 0.05, 14.0);
    b.weld("door beam ~", "lock post ~", 0.16, 0.05, 11.0);
    b.done()
}
