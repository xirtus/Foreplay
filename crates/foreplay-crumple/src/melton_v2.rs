// SPDX-License-Identifier: MPL-2.0
//! Melton v2: the long saloon again, drawn from measured pictures and the maker's own data page:
//! 5.060 m long, 1.870 m wide, 1.430 m high, 2.960 m between the axles. Wider grille, lamps with
//! their wipers, double bumpers with rubber, a brow over each arch, pleated velour, a wheel with
//! a wide flat pad, and a dash in black with one band of wood.

use crate::chassis::Coupe;
use crate::fascia::{Board, Dial};
use crate::hardtop::{Behind, Cabin, Cut, GAP};
use crate::kit::{Bench, Car, Finish, Piece, Trim, Tyre, blob, boxed, rod, turned};
use crate::rig::Fix;
use crate::running::{round_face, wrap};
use crate::shape::{Curve, Mesh, ease, path};
use crate::tailor::{Bucket, Form, Helm, Rest, Sewn, barrel, dish, fold, hot, lugs, mild, plastic, poly, shoe, smin, square, wipers};
use crate::works::{bead, beam, glide, rim_of, smooth_max};
use bevy_math::{Vec2, Vec3};
use std::f32::consts::TAU;
use std::sync::LazyLock;

pub const CAR: Car = Car {
    name: "melton-v2",
    trim: Trim { paint: [0.560, 0.290, 0.050], second: [0.03, 0.03, 0.03], metal: 0.45, seats: [0.330, 0.190, 0.085], carpet: [0.175, 0.095, 0.045] },
    make,
    ..crate::melton::CAR
};

const FORM: Form = Form { skin: body, axle: 0.800, rear: 3.760, tail: 5.060 };
const TYRE: Tyre = Tyre { r: 0.3285, wide: 0.215, bead: 0.1778, hub: 0.319, blocks: false };

fn c(x: f32, y: f32, z: f32) -> Vec3 { FORM.c(x, y, z) }
fn r(p: Vec3) -> Vec3 { FORM.r(p) }

fn bow(y: f32) -> f32 { 0.030 * (y / 0.6).powi(2) + 0.090 * ease(0.60, 0.90, y).powi(2) }
fn nose(y: f32, z: f32) -> f32 {
    glide(&[[0.24, 0.350], [0.29, 0.262], [0.34, 0.210], [0.42, 0.185], [0.55, 0.168], [0.60, 0.156], [0.78, 0.146], [0.800, 0.149], [0.825, 0.170], [0.850, 0.195], [0.87, 0.215], [0.89, 0.30]], z) + bow(y)
}
fn stern_bow(y: f32) -> f32 { 0.022 * (y / 0.6).powi(2) + 0.130 * ease(0.58, 0.92, y).powi(2) }
fn tail(y: f32, z: f32) -> f32 {
    glide(&[[0.28, 4.740], [0.34, 4.850], [0.42, 4.915], [0.52, 4.955], [0.60, 4.982], [0.76, 4.990], [0.80, 4.985], [0.84, 4.976], [0.877, 4.963], [0.905, 4.945], [0.927, 4.915], [0.95, 4.80]], z) - stern_bow(y)
}
/// Top of the wings, nose to tail.
fn shoulder(x: f32) -> f32 {
    glide(&[[0.10, 0.795], [0.20, 0.815], [0.45, 0.850], [0.80, 0.885], [1.20, 0.915], [1.60, 0.935], [2.20, 0.942], [3.00, 0.948], [3.60, 0.952], [4.00, 0.950], [4.40, 0.935], [4.80, 0.905], [5.00, 0.875]], x)
}
fn deck(x: f32, y: f32) -> f32 {
    // the hood swells in the middle and carries the width of the grille back to the screen
    let hood = ease(1.75, 1.35, x) * (0.036 * ease(0.80, 0.25, y) + 0.018 * ease(0.46 + 0.08 * x, 0.36 + 0.08 * x, y));
    let lid = ease(3.9, 4.15, x) * (0.038 * ease(0.80, 0.30, y) + 0.020 * ease(4.50, 4.15, x) * ease(0.62, 0.20, y));
    shoulder(x) + hood + lid
}
/// The wheel openings as they are cut, x and z.
const FRONT_ARCH: [[f32; 2]; 9] = [[0.494, 0.417], [0.507, 0.468], [0.571, 0.595], [0.685, 0.666], [0.813, 0.690], [0.940, 0.675], [1.054, 0.618], [1.142, 0.516], [1.243, 0.350]];
const REAR_ARCH: [[f32; 2]; 9] = [[3.403, 0.430], [3.429, 0.535], [3.506, 0.625], [3.634, 0.670], [3.761, 0.675], [3.914, 0.660], [4.041, 0.577], [4.142, 0.437], [4.218, 0.340]];
static ROUND: LazyLock<[Vec<[f32; 2]>; 2]> = LazyLock::new(|| [&FRONT_ARCH, &REAR_ARCH].map(|k| {
    let l = Curve::new(k);
    let mut v = vec![[k[0][0], -0.3]];
    v.extend((0..=20).map(|i| l.at(l.len() * i as f32 / 20.0)));
    v.push([k[8][0] + 0.06, -0.3]);
    v
}));
fn opening(x: f32, z: f32) -> f32 {
    if z > 0.95 { return 0.3; }
    let near = |i: usize, a: f32| if (x - a).abs() < 0.62 { poly(x, z, &ROUND[i], 0.0) } else { 0.3 };
    near(0, 0.86).min(near(1, 3.80))
}
fn flank(x: f32, z: f32) -> f32 {
    let plan = glide(&[[0.0, 0.836], [0.25, 0.862], [0.60, 0.878], [1.10, 0.888], [1.80, 0.893], [2.60, 0.895], [3.40, 0.894], [3.90, 0.888], [4.40, 0.870], [4.80, 0.845], [5.06, 0.815]], x);
    let fall = glide(&[[0.18, -0.100], [0.26, -0.052], [0.32, -0.028], [0.36, -0.017], [0.46, -0.005], [0.60, 0.0], [0.72, -0.004], [0.80, -0.014], [0.87, -0.032], [0.93, -0.058], [1.00, -0.105]], z);
    // the wings step in a little above a line that runs the whole length
    let line = -0.0060 * ease(0.022, 0.0, (z - 0.782).abs()) * ease(0.36, 0.48, x) * ease(4.92, 4.80, x);
    // a brow over each arch, dying out down its sides
    let a = if x < 2.3 { 0.840 } else { 3.785 };
    let brow = 0.0200 * ease(0.080, 0.036, opening(x, z)) * ease(0.46, 0.17, (x - a).abs()) * ease(0.42, 0.60, z);
    plan + fall + line + brow
}
fn roof_line(x: f32) -> f32 {
    glide(&[[1.65, 1.235], [1.80, 1.330], [1.95, 1.392], [2.05, 1.408], [2.30, 1.422], [2.70, 1.428], [3.05, 1.424], [3.35, 1.406], [3.60, 1.370], [3.75, 1.345], [3.95, 1.29]], x)
}
fn screen_bow(y: f32) -> f32 { 0.100 * (y / 0.74).abs().powf(2.2) }
fn rear_bow(y: f32) -> f32 { 0.200 * (y / 0.74).powi(2) }
fn cabin(x: f32, y: f32, z: f32) -> f32 {
    let k = (y / 0.74).abs();
    let screen = (z - 0.985 - (x - 1.374 - screen_bow(y)) * 0.765) * 0.794;
    let over = (z - roof_line(x) + 0.028 * k.powi(3)) * 0.98;
    let back = (z - 1.362 + (x - 3.660 + rear_bow(y)) * 0.700) * 0.800;
    let side = (y - 0.810 + (z - 0.945) * 0.405 + 0.014 * ((z - 1.13) / 0.2).powi(2)) * 0.925;
    smooth_max(smooth_max(smooth_max(over, back, 0.040), screen, 0.024), side, 0.036)
}
fn body(q: Vec3) -> f32 {
    let ends = (nose(q.y, q.z) - q.x).max(q.x - tail(q.y, q.z)) * 0.86;
    let shell = smooth_max(q.y - flank(q.x, q.z), (q.z - deck(q.x, q.y)) * 0.98, 0.036);
    let shell = smooth_max(shell, ends, 0.028);
    if q.z < 0.80 || q.x < 1.15 || q.x > 4.5 { shell } else { smin(shell, cabin(q.x, q.y, q.z), 0.018) }
}

fn arch(q: Vec3) -> f32 { if q.y < 0.60 { 0.3 } else { opening(q.x, q.z) } }
fn low(x: f32) -> f32 {
    glide(&[[0.0, 0.330], [0.30, 0.318], [0.48, 0.325], [1.20, 0.343], [3.35, 0.343], [4.10, 0.285], [4.47, 0.310], [4.74, 0.335], [4.93, 0.410], [5.06, 0.460]], x)
}
fn front(q: Vec3) -> f32 {
    if q.x > 0.8 { return 1.0; }
    // face with its lamps, and the apron under it back to the wheels
    (q.x - 0.205 - bow(q.y) * 1.02).max(q.z - 0.7980).min((q.x - 0.408).max(q.z - 0.5700))
}
fn stern(q: Vec3) -> f32 {
    if q.x < 4.0 { return 1.0; }
    (4.895 - stern_bow(q.y) - q.x).max(q.z - 0.7960).max(-boot(q) + GAP)
}
fn hood(q: Vec3) -> f32 {
    if q.z < 0.70 || q.x > 1.8 { return 1.0; }
    (q.x - 1.275 - 0.105 * (q.y / 0.74).powi(2)).max(q.y - 0.700 - 0.050 * ease(0.2, 1.4, q.x)).max(0.8005 - q.z)
}
fn scuttle(q: Vec3) -> f32 {
    if q.z < 0.70 || q.x > 2.0 { return 1.0; }
    (1.275 + 0.105 * (q.y / 0.74).powi(2) - q.x).max(q.y - 0.755).max(q.x - 1.60)
}
/// The line under the gutter, over both doors.
const FRAME: [[f32; 2]; 7] = [[1.700, 0.950], [1.990, 1.325], [2.070, 1.345], [2.572, 1.352], [3.250, 1.345], [3.360, 1.300], [3.510, 1.130]];
fn door(q: Vec3) -> f32 {
    if q.y < 0.45 { return 1.0; }
    poly(q.x, q.z, &[[1.536, 0.376], [1.511, 0.463], [1.504, 0.641], [1.512, 0.807], [1.538, 0.883], [1.589, 0.926], FRAME[0], FRAME[1], FRAME[2], FRAME[3], [2.543, 0.940], [2.516, 0.637], [2.514, 0.376]], 0.004)
}
fn door2(q: Vec3) -> f32 {
    if q.y < 0.45 { return 1.0; }
    poly(q.x, q.z, &[[2.514, 0.376], [2.516, 0.637], [2.543, 0.940], FRAME[3], FRAME[4], FRAME[5], FRAME[6], [3.606, 0.965], [3.604, 0.920], [3.584, 0.810], [3.546, 0.720], [3.431, 0.655], [3.367, 0.570], [3.328, 0.455], [3.251, 0.376]], 0.004).max(0.026 - arch(q))
}
fn sill(q: Vec3) -> f32 {
    if q.y < 0.60 { return 1.0; }
    (1.255 - q.x).max(q.x - 3.350).max(q.z - 0.3730)
}
fn roof(q: Vec3) -> f32 {
    if q.x < 1.45 || q.x > 4.40 { return 0.3; }
    let line = glide(&[[1.45, 0.940], [3.60, 0.962], [3.80, 0.972], [4.00, 0.984], [4.40, 1.03]], q.x);
    (line - q.z).min((q.x - 4.205).max(q.y - 0.655).max(0.92 - q.z))
}
fn shelf(q: Vec3) -> f32 {
    if q.x < 3.8 || q.x > 4.5 || q.z < 0.8 { return 1.0; }
    square(q.x, q.y, [3.98, -0.7], [4.262, 0.725], 0.004).max(-roof(q) + 0.001)
}
fn boot(q: Vec3) -> f32 {
    if q.x < 4.0 || q.z < 0.55 { return 1.0; }
    // over the edge and down between the lamps, where the plate sits
    let top = poly(q.x, q.y, &[[4.262, -0.1], [4.262, 0.712], [4.600, 0.712], [5.20, 0.700], [5.20, -0.1]], 0.010).max(0.7980 - q.z);
    top.min((q.y - 0.291).max(0.612 - q.z).max(4.80 - q.x))
}
fn screen(q: Vec3) -> f32 {
    if q.z < 0.90 || q.x > 2.3 || q.x < 1.25 { return 1.0; }
    poly(q.x - screen_bow(q.y), q.y, &[[1.412, -0.1], [1.405, 0.35], [1.372, 0.705], [1.762, 0.580], [1.775, -0.1]], 0.030)
}
fn rear(q: Vec3) -> f32 {
    if q.z < 0.94 || q.x < 3.3 { return 1.0; }
    poly(q.x + rear_bow(q.y), q.y, &[[3.745, -0.1], [3.745, 0.558], [4.148, 0.662], [4.152, -0.1]], 0.036)
}
fn glass(q: Vec3) -> f32 {
    if q.y < 0.40 || q.z < 0.8 { return 1.0; }
    poly(q.x, q.z, &[[1.734, 0.977], [2.024, 1.281], [2.092, 1.302], [2.516, 1.308], [2.483, 0.977]], 0.010)
}
fn glass2(q: Vec3) -> f32 {
    if q.y < 0.40 || q.z < 0.8 { return 1.0; }
    poly(q.x, q.z, &[[2.612, 0.977], [2.634, 1.308], [3.236, 1.300], [3.325, 1.264], [3.532, 0.977]], 0.010)
}

fn cut() -> Cut {
    Cut {
        coupe: Coupe {
            form: FORM, front: 0.350, wall: 1.420, post: 2.514, seat: 3.470, back: 4.810, floor: 0.265, cowl: 0.920, belt: 0.945, boot: 0.470,
            pillar: [[1.640, 0.745, 0.985], [1.850, 0.670, 1.160], [2.030, 0.595, 1.310]], quarter: [[3.420, 0.565, 1.330], [3.670, 0.625, 1.160], [3.880, 0.695, 1.010]],
            rails: 0.430, track: [1.521, 1.505], tyre: TYRE, kg: 1.02, brow: 0.750, bumpers: [[0.100, 0.430, 0.485], [4.965, 0.440, 0.500]],
        },
        cell: 0.0080, wide: 0.96, arch, low, nose: front, hood, scuttle, door, sill, roof, deck: shelf, boot, tail: stern, screen, rear, glass, quarter: |_| 1.0,
        vent: None, over: Finish::Paint, cloth: (mild, 0.95), bright: true, behind: Some(Behind { door: door2, glass: glass2, lock: 3.590 }), bed: None,
    }
}

/// Edge of the bright grille as (y, z), left half, foot to top.
fn grille_half(grow: f32) -> Vec<[f32; 2]> {
    let (w, lo, hi) = (0.396 + grow, 0.500 - grow, 0.829 + grow);
    let mut l = vec![[0.0, lo], [w - 0.02, lo], [w, lo + 0.02], [w, hi - 0.034]];
    l.extend((1..6).map(|i| { let (s, k) = (i as f32 / 6.0 * TAU / 4.0).sin_cos(); [w - 0.034 * (1.0 - k), hi - 0.034 + 0.034 * s] }));
    l.extend([[w * 0.6, hi + 0.013], [w * 0.3, hi + 0.020], [0.0, hi + 0.022]]);
    l
}
fn grille_x(y: f32, z: f32) -> f32 { 0.088 + 0.030 * (y.abs() / 0.39).powf(1.8) + (z - 0.50) * 0.090 }

fn face(b: &mut Bench, nose: &Mesh, all: &Mesh) {
    let steel = mild();
    // the lamp runs round the corner and ends on a slant
    let lamp = |p: Vec3| { let q = r(p); square(q.y, q.z, [0.412, 0.609], [1.5, 0.775], 0.010).max(q.x - 0.300 - 0.40 * (q.z - 0.61)) };
    let mouth = |p: Vec3| { let q = r(p); square(q.y, q.z, [-0.384, 0.40], [0.384, 0.90], 0.004).max(q.x - 0.5).max(0.560 - q.z) };
    let scoop = |p: Vec3| { let q = r(p); square(q.y, q.z, [-0.610, 0.345], [0.610, 0.432], 0.016).max(q.x - 0.5) };
    b.stage = 7;
    b.sheet("nose panel", fold(nose.keep(|p| 0.5715 - p.y).drop(lamp).drop(mouth), 0.002, 0.012).both(), Finish::Paint, 0.9, 5.0, &steel);
    b.sheet("front valance", fold(nose.keep(|p| p.y - 0.5685).drop(scoop), 0.002, 0.012).both(), Finish::Paint, 0.9, 6.0, &steel);
    let mut bars = Mesh::default();
    for i in 0..4 {
        let z = 0.359 + 0.0195 * i as f32;
        bars.add(&bead(&(0..=60).map(|i| { let y = 0.602 * (i as f32 / 30.0 - 1.0); let p = FORM.front(y.abs(), z, -0.008); Vec3::new(y, p.y, p.z) }).collect::<Vec<_>>(), 0.009, 0.0030, false));
    }
    b.rides("valance bars", bars, Finish::Steel, 0.4, "front valance");
    b.rides("valance shade", nose.keep(scoop).offset(-0.030).both(), Finish::Black, 0.3, "front valance");
    b.rides("valance frame", bead(&rim_of(&nose.keep(|p| scoop(p) - 0.001).both(), 500), 0.0035, 0.0030, true), Finish::Chrome, 0.2, "front valance");
    b.stage = 8;
    let glow = all.keep(lamp);
    b.sheet("lamp housing ~", glow.clone().offset(-0.045).hem(0.002, 0.040, |_| true), Finish::Silver, 2.0, 1.8, &plastic());
    let ribs = |m: Mesh, step: f32| m.map(|p| p - FORM.out(p) * (0.0020 * ((p.x * step).sin() * 0.5 + 0.5)));
    let edge = |z: f32| 0.750 + 0.13 * (z - 0.609);
    let fine = glow.clone().refine(0.004);
    let glass_ = |a: f32, z: f32, amber: bool| fine.keep(|p| {
        let q = r(p);
        let split = if amber { edge(q.z) + 0.0035 - q.y } else { q.y - edge(q.z) };
        (a - q.y).max(q.y - z).max(split).max(0.6135 - q.z).max(q.z - 0.7705).max(q.x - 0.2955 - 0.40 * (q.z - 0.61))
    });
    b.rides("headlamp glass ~", ribs(glass_(0.4165, 2.0, false), 480.0).offset(0.001).hem(0.002, 0.020, |_| true), Finish::LampGlass, 1.0, "lamp housing ~");
    // the amber end is ribbed along the car
    let amber = glass_(0.0, 2.0, true).map(|p| p - FORM.out(p) * (0.0022 * ((p.y * 400.0).sin() * 0.5 + 0.5)));
    b.rides("turn lamp ~", amber.offset(0.001).hem(0.002, 0.014, |_| true), Finish::AmberLens, 0.4, "lamp housing ~");
    // a deep bowl for the main lamp and a smaller one inboard, each with its bulb
    for (n, y, w) in [("headlamp bowl ~", 0.632f32, 0.106f32), ("fog lamp bowl ~", 0.468, 0.050)] {
        let p = FORM.front(y, 0.692, -0.024);
        let bowl = Mesh::grid(24, 90, |s, t| { let (sn, cs) = (t * TAU).sin_cos(); let e = |v: f32| v.signum() * v.abs().powf(0.45); p + Vec3::new(w * s * e(cs), 0.074 * s * e(sn), -0.058 * (1.0 - s * s)) });
        b.rides(n, bowl, Finish::Mirror, 0.3, "lamp housing ~");
        b.rides(&n.replace("bowl", "bulb"), blob(Vec3::new(0.010, 0.010, 0.016)).moved(p - Vec3::Z * 0.034), Finish::White, 0.05, "lamp housing ~");
    }
    b.rides("lamp frame ~", bead(&rim_of(&all.keep(|p| lamp(p) - 0.001), 420), 0.0035, 0.0030, true), Finish::Chrome, 0.2, "nose panel");
    // a small wiper parked along the foot of the lamp
    let on = |y: f32, z: f32, o: f32| FORM.front(y, z, o);
    let w = on(0.640, 0.603, 0.016);
    b.rides("headlamp wiper ~", rod(on(0.640, 0.590, 0.0), w, 0.006).with(&beam(&[w, on(0.600, 0.622, 0.014), on(0.560, 0.630, 0.012)], 0.0025, 0.004)).with(&beam(&[on(0.470, 0.622, 0.009), on(0.560, 0.627, 0.009), on(0.655, 0.632, 0.009)], 0.0030, 0.006)), Finish::Black, 0.2, "nose panel");
    // the grille goes up with the hood: a bright arch, three heavier bars, a net and a post
    b.stage = 9;
    let ring = |grow: f32, d: f32| {
        let h = grille_half(grow);
        let k: Vec<Vec3> = h.iter().map(|p| c(grille_x(p[0], p[1]) + d, p[0], p[1])).chain(h.iter().rev().skip(1).take(h.len() - 2).map(|p| c(grille_x(p[0], p[1]) + d, -p[0], p[1]))).collect();
        crate::kit::resample(&k, 360)
    };
    let rows = [ring(-0.030, 0.034), ring(-0.026, 0.006), ring(-0.017, -0.004), ring(-0.007, 0.0), ring(0.0, 0.010), ring(0.002, 0.030), ring(0.002, 0.075)];
    let shell = Mesh::grid(6, 360, |s, t| rows[(s * 6.0).round() as usize][(t * 360.0).round() as usize % 360]).weld(1e-5);
    b.sheet("grille shell", shell, Finish::Chrome, 1.0, 4.5, &hot());
    // from the crown of the arch back to the hood
    let lid = Mesh::grid(10, 70, |s, t| {
        let y = 0.372 * (2.0 * t - 1.0);
        let from = c(grille_x(y, 0.85) + 0.012, y, 0.8515 - 0.016 * (y / 0.372).powi(4));
        let to = { let p = FORM.top(0.262 + bow(y.abs()), y.abs(), 0.001); Vec3::new(y, p.y, p.z) };
        from.lerp(to, s) + Vec3::Y * 0.004 * (s * 3.14).sin()
    });
    b.sheet("grille crown", lid.hem(0.002, 0.012, |_| true), Finish::Chrome, 1.0, 1.2, &hot());
    let deep = |y: f32, z: f32| grille_x(y, z) + 0.016;
    let (mut net, mut bold) = (Mesh::default(), Mesh::default());
    for i in 0..13 {
        let z = 0.545 + 0.0210 * i as f32;
        let thick = i % 4 == 2;
        let line = bead(&(0..=60).map(|j| { let y = 0.370 * (j as f32 / 30.0 - 1.0); c(deep(y, z) - if thick { 0.007 } else { 0.0 }, y, z) }).collect::<Vec<_>>(), if thick { 0.010 } else { 0.007 }, if thick { 0.0052 } else { 0.0022 }, false);
        if thick { bold.add(&line); } else { net.add(&line); }
    }
    for i in 0..=30 {
        let y = 0.360 * (i as f32 / 15.0 - 1.0);
        let l = [c(deep(y, 0.52) + 0.006, y, 0.520), c(deep(y, 0.69) + 0.006, y, 0.69), c(deep(y, 0.83) + 0.006, y, 0.828)];
        if i == 15 { bold.add(&beam(&l.map(|p| p + Vec3::Z * 0.014), 0.0055, 0.008)); } else { net.add(&beam(&l, 0.0012, 0.006)); }
    }
    b.rides("grille net", net, Finish::Steel, 1.2, "grille shell");
    b.rides("grille bars", bold, Finish::Chrome, 0.8, "grille shell");
    b.sheet("grille back", Mesh::grid(20, 60, |s, t| { let y = 0.372 * (2.0 * t - 1.0); let z = 0.520 + 0.310 * s; c(deep(y, z) + 0.026, y, z) }), Finish::Black, 1.5, 0.8, &plastic());
    // the double bumper: a deep bar below, a blade under each lamp, rubber along both
    b.stage = 8;
    b.sheet("front bumper", wrap(&FORM, 0.485, 0.465, 0.0, &round_face(0.443, 0.527, 0.090, 0.034), 0.44), Finish::Chrome, 2.4, 13.0, &hot());
    b.rides("front bumper rubber", wrap(&FORM, 0.485, 0.460, 0.0, &round_face(0.474, 0.498, 0.122, 0.008), 0.44), Finish::Rubber, 2.0, "front bumper");
    b.sheet("front bumper blade ~", wrap(&FORM, 0.558, 0.498, 0.400, &round_face(0.538, 0.578, 0.058, 0.018), 0.44), Finish::Chrome, 1.8, 2.6, &hot());
    b.rides("front blade rubber ~", wrap(&FORM, 0.558, 0.492, 0.410, &round_face(0.551, 0.565, 0.075, 0.006), 0.44), Finish::Rubber, 0.4, "front bumper blade ~");
    b.sheet("bumper beam", beam(&[c(0.225, -0.64, 0.480), c(0.130, 0.0, 0.480), c(0.225, 0.64, 0.480)], 0.016, 0.032), Finish::Under, 2.4, 8.0, &hot());
    b.rides("front plate", boxed(c(0.024, 0.0, 0.482), [0.260, 0.055, 0.0015], 0.002), Finish::White, 0.3, "front bumper");
    for (x, y, reach, kn) in [("bumper beam", "front bumper bracket ~", 0.12, 16.0), ("front bumper", "bumper beam", 0.13, 9.0), ("front bumper", "front valance", 0.10, 4.0), ("front bumper blade ~", "front bumper", 0.06, 5.0), ("front bumper blade ~", "nose panel", 0.07, 3.0),
        ("nose panel", "front wing ~", 0.03, 6.0), ("nose panel", "radiator support", 0.24, 6.0), ("nose panel", "front valance", 0.03, 5.0), ("front valance", "front wing ~", 0.03, 5.0), ("lamp housing ~", "nose panel", 0.05, 3.0),
        ("grille shell", "grille crown", 0.05, 5.0), ("grille crown", "hood", 0.06, 6.0), ("grille shell", "hood frame", 0.18, 6.0), ("grille back", "grille shell", 0.06, 2.0)] {
        b.weld(x, y, reach, 0.05, kn);
    }
}

fn stern_parts(b: &mut Bench, tail: &Mesh, all: &Mesh) {
    let steel = mild();
    // foot and top of the lamp end on a slant round the corner
    let end = |z: f32| 4.720 + 0.066 * (z - 0.625) / 0.155;
    let lamp = |p: Vec3| { let q = r(p); square(q.y, q.z, [0.299, 0.625], [1.5, 0.780], 0.012).max(end(q.z) - q.x) };
    b.stage = 5;
    b.sheet("tail panel", fold(tail.keep(|p| 0.5400 - p.y).drop(lamp), 0.002, 0.012).both(), Finish::Paint, 0.9, 6.0, &steel);
    b.sheet("rear valance", fold(tail.keep(|p| p.y - 0.5370), 0.002, 0.012).both(), Finish::Paint, 0.9, 6.0, &steel);
    // deep ribbed lamps that stay clean in the rain: amber, red, clear, from the corner inward
    b.stage = 8;
    let glow = all.keep(lamp);
    b.sheet("tail lamp housing ~", glow.clone().offset(-0.030).hem(0.002, 0.024, |_| true), Finish::Silver, 2.0, 1.6, &plastic());
    let ribs = |m: Mesh| m.map(|p| { let u = ((p.y - 0.625) / 0.0310).fract(); p + FORM.out(p) * (0.016 * (1.0 - (2.0 * u - 1.0).powi(2)).max(0.0).powf(0.6) - 0.006) });
    let fine = glow.refine(0.0048);
    for (n, a, z, f) in [("reversing lamp ~", 0.3025f32, 0.370f32, Finish::LampGlass), ("tail lamp ~", 0.3715, 0.693, Finish::RedLens), ("rear turn lamp ~", 0.6945, 2.0, Finish::AmberLens)] {
        let piece = fine.keep(|p| { let q = r(p); (a - q.y).max(q.y - z).max(0.6275 - q.z).max(q.z - 0.7775).max(end(q.z) + 0.004 - q.x) });
        b.rides(n, ribs(piece).hem(0.002, 0.016, |_| true), f, 0.5, "tail lamp housing ~");
    }
    b.rides("tail lamp gasket ~", bead(&rim_of(&all.keep(|p| lamp(p) - 0.001), 420), 0.0030, 0.0030, true), Finish::Rubber, 0.1, "tail panel");
    let on = |y: f32, z: f32, o: f32| { let p = FORM.back(y.abs(), z, o); Vec3::new(y, p.y, p.z) };
    b.rides("rear plate", boxed(on(0.0, 0.692, 0.010), [0.260, 0.055, 0.0015], 0.002), Finish::White, 0.3, "boot lid");
    b.rides("plate frame", Mesh::grid(8, 60, |s, t| on(0.282 * (2.0 * t - 1.0), 0.624 + 0.140 * s, 0.002)).hem(0.002, 0.004, |_| true), Finish::Steel, 0.4, "boot lid");
    b.rides("boot pull", beam(&(0..=20).map(|i| on(0.283 * (i as f32 / 10.0 - 1.0), 0.780, 0.012)).collect::<Vec<_>>(), 0.010, 0.012).with(&turned(on(0.0, 0.780, 0.018), Vec3::NEG_Z, &[[0.0, 0.012], [0.008, 0.011], [0.010, 0.0]], 28)), Finish::Chrome, 0.8, "boot lid");
    b.sheet("rear bumper", wrap(&FORM, 0.500, 4.430, 0.0, &round_face(0.460, 0.540, 0.084, 0.032), 0.46), Finish::Chrome, 2.4, 13.5, &hot());
    b.rides("rear bumper rubber", wrap(&FORM, 0.500, 4.436, 0.0, &round_face(0.489, 0.513, 0.114, 0.008), 0.46), Finish::Rubber, 2.0, "rear bumper");
    b.sheet("rear bumper blade", wrap(&FORM, 0.597, 4.180, 0.0, &round_face(0.578, 0.616, 0.034, 0.014), 0.50), Finish::Chrome, 1.8, 6.0, &hot());
    b.rides("rear blade rubber", wrap(&FORM, 0.597, 4.186, 0.0, &round_face(0.590, 0.604, 0.047, 0.006), 0.50), Finish::Rubber, 0.8, "rear bumper blade");
    b.weld("rear bumper", "rear bumper bracket ~", 0.13, 0.05, 16.0);
    for (x, y, reach, kn) in [("tail panel", "quarter panel ~", 0.03, 7.0), ("rear valance", "quarter panel ~", 0.03, 6.0), ("tail panel", "lower back", 0.22, 6.0), ("rear valance", "lower back", 0.20, 6.0), ("tail panel", "rear valance", 0.03, 5.0), ("tail lamp housing ~", "tail panel", 0.05, 3.0), ("rear bumper", "rear valance", 0.11, 4.0), ("rear bumper blade", "tail panel", 0.06, 4.0), ("rear bumper blade", "quarter panel ~", 0.05, 4.0)] {
        b.weld(x, y, reach, 0.05, kn);
    }
}

fn trim(b: &mut Bench, k: &Cut, all: &Mesh) {
    // a strip along the middle of the side, panel by panel, and one on the sill
    for (n, a, z, on, stage) in [("wing", 1.135f32, 1.500f32, "front wing ~", 7), ("front door", 1.512, 2.509, "front door ~", 6), ("rear door", 2.522, 3.372, "rear door ~", 6)] {
        b.stage = stage;
        b.rides(&format!("{n} strip ~"), k.plate(all, |q| ((q.z - 0.600).abs() - 0.0145).max(a - q.x).max(q.x - z), 0.007), Finish::Chrome, 0.5, on);
        b.rides(&format!("{n} strip rubber ~"), k.plate(all, |q| ((q.z - 0.600).abs() - 0.0075).max(a + 0.006 - q.x).max(q.x - z + 0.006), 0.0095), Finish::Rubber, 0.2, on);
    }
    b.stage = 5;
    b.rides("sill strip ~", k.plate(all, |q| ((q.z - 0.3595).abs() - 0.0120).max(1.262 - q.x).max(q.x - 3.345), 0.004), Finish::Chrome, 0.8, "sill panel ~");
    // the gutter over the doors, foot to foot; a bright line at the belt
    let edge = rim_of(&all.keep(|p| { let q = r(p); (door(q).min(door2(q)) - 0.013).max(0.965 - q.z) }), 700);
    let from = (0..700).find(|&i| edge[i].y > 0.972 && edge[(i + 699) % 700].y <= 0.972).unwrap_or(0);
    let gutter: Vec<Vec3> = (0..700).map(|i| edge[(from + i) % 700]).take_while(|p| p.y > 0.972).map(|p| p + FORM.out(p) * 0.003).step_by(3).collect();
    b.rides("roof gutter ~", bead(&gutter, 0.0080, 0.0060, false), Finish::Chrome, 1.0, "roof");
    b.stage = 6;
    for (n, a, z, on) in [("front belt strip ~", 1.700f32, 2.536f32, "front door ~"), ("rear belt strip ~", 2.550, 3.598, "rear door ~")] {
        b.rides(n, k.plate(all, |q| ((q.z - 0.957).abs() - 0.009).max(a - q.x).max(q.x - z).max(0.6 - q.y), 0.004), Finish::Chrome, 0.4, on);
    }
    // the upright in the rear door's glass
    b.rides("rear window upright ~", bead(&k.along(&[[3.270, 0.972], [3.240, 1.303]], -0.004), 0.009, 0.008, false), Finish::Chrome, 0.5, "rear door ~");
    for (n, x, on) in [("door handle ~", 2.392f32, "front door ~"), ("rear door handle ~", 3.402, "rear door ~")] {
        let at = |d: f32, o: f32| FORM.side(x + d, 0.826, o);
        b.rides(n, beam(&[at(-0.100, 0.012), at(-0.06, 0.024), at(0.035, 0.026), at(0.092, 0.018)], 0.007, 0.012).with(&boxed(at(-0.095, 0.004), [0.009, 0.013, 0.016], 0.006)).with(&boxed(at(0.082, 0.006), [0.012, 0.017, 0.022], 0.007)).with(&turned(at(0.085, 0.016), Vec3::X, &[[0.0, 0.010], [0.004, 0.009], [0.005, 0.0]], 24)), Finish::Chrome, 0.5, on);
        let cup = k.plate(all, |q| Vec2::new((q.x - x + 0.01) / 0.078, (q.z - 0.823) / 0.022).length() - 1.0, 0.0005);
        b.rides(&n.replace("handle", "handle cup"), cup, Finish::Black, 0.05, on);
    }
    // broad square mirrors with a rubber foot
    let foot = FORM.side(1.800, 0.985, 0.0);
    let m = foot + Vec3::new(0.120, 0.040, -0.050);
    let shell = Mesh::grid(30, 72, |a, t| {
        let (s, k) = (t * TAU).sin_cos();
        let e = (s.abs().powi(5) + k.abs().powi(5)).powf(-0.2);
        let q = (1.0 - a.powf(2.2)).max(0.0).powf(0.45);
        m + Vec3::new(0.098 * k * e * (0.72 + 0.28 * q) * q.min(1.0), 0.062 * s * e * q, 0.110 * a.powf(0.75))
    });
    b.rides("door mirror ~", shell, Finish::Chrome, 0.9, "front door ~");
    b.rides("mirror foot ~", boxed(foot.lerp(m, 0.30) - Vec3::Y * 0.016 + Vec3::Z * 0.03, [0.045, 0.018, 0.040], 0.012), Finish::Rubber, 0.2, "front door ~");
    b.rides("mirror rubber ~", bead(&(0..72).map(|i| { let (s, k) = (i as f32 / 72.0 * TAU).sin_cos(); let e = (s.abs().powi(5) + k.abs().powi(5)).powf(-0.2); m + Vec3::new(0.098 * k * e, 0.062 * s * e, 0.0) }).collect::<Vec<_>>(), 0.004, 0.004, true), Finish::Rubber, 0.05, "front door ~");
    b.rides("mirror glass ~", boxed(m, [0.092, 0.056, 0.0015], 0.0015), Finish::Mirror, 0.1, "front door ~");
    // intake ahead of the screen
    b.stage = 7;
    let mut vents = Mesh::default();
    for i in 0..56 {
        let y = 0.56 * (i as f32 / 27.5 - 1.0);
        let x = 1.292 + 0.105 * (y / 0.74).powi(2);
        let (p, q) = (FORM.top(x, y.abs(), 0.0008), FORM.top(x + 0.036, y.abs(), 0.0008));
        vents.add(&beam(&[Vec3::new(y, p.y, p.z), Vec3::new(y, q.y, q.z)], 0.0060, 0.0010));
    }
    b.rides("scuttle grille", vents, Finish::Chrome, 0.4, "scuttle panel");
    wipers(b, &[[[0.10, 0.014], [0.60, 0.110]], [[-0.46, 0.014], [0.02, 0.070]]], |y, h| {
        let p = FORM.top(1.385 + screen_bow(y) + 0.79 * h, y.abs(), 0.010);
        Vec3::new(y, p.y, p.z)
    }, "scuttle panel");
    let a = FORM.top(4.36, 0.770, 0.0);
    b.rides("aerial", turned(Vec3::new(a.x, a.y - 0.004, a.z), Vec3::Y, &[[0.0, 0.014], [0.008, 0.010], [0.016, 0.004], [0.022, 0.0]], 20), Finish::Chrome, 0.1, "quarter panel left");
    let hatch: Vec<Vec3> = (0..72).map(|i| { let (s, k) = (i as f32 / 72.0 * TAU).sin_cos(); let e = |v: f32| v.signum() * v.abs().powf(0.40); let p = FORM.side(4.240 + 0.078 * e(k), 0.850 + 0.050 * e(s), 0.0004); Vec3::new(-p.x, p.y, p.z) }).collect();
    b.rides("fuel flap gap", bead(&hatch, 0.0014, 0.0010, true), Finish::Black, 0.05, "quarter panel right");
}

/// A cast wheel like a cake tin: fifteen windows round a dished middle.
fn tin(half: f32) -> (Mesh, Mesh) {
    let n = 15.0;
    let line = [[-0.030, 0.0], [-0.030, 0.050], [-0.012, 0.066], [0.008, 0.078], [0.020, 0.096], [0.024, 0.118], [0.018, 0.140], [0.006, 0.154]].map(|p| [p[0] + half - 0.045, p[1]]);
    // broader toward the rim
    let slot = |r: f32, a: f32| {
        let u = ((a / TAU * n).rem_euclid(1.0) - 0.5) / n * TAU * r;
        let w = 0.0105 + 0.16 * (r - 0.127);
        Vec2::new(u.abs().max(w) - w, (r - 0.1275).abs().max(0.0135) - 0.0135).length() - 0.0055
    };
    let face = dish(&line, 0.012, slot).map(|p| {
        let q = Vec2::new(p.y, p.z);
        let (rr, a) = (q.length(), p.z.atan2(p.y));
        p + Vec3::X * 0.0035 * (a * n).cos() * ease(0.060, 0.085, rr) * ease(0.158, 0.140, rr)
    });
    let bolts = lugs(5, half - 0.072, 0.0560, 0.0);
    let cap = turned(Vec3::X * (half - 0.080), Vec3::X, &[[0.0, 0.040], [0.016, 0.039], [0.024, 0.034], [0.027, 0.020], [0.028, 0.0]], 48);
    (barrel(TYRE.bead, half).with(&face), bolts.with(&cap))
}

fn wheels(b: &mut Bench) {
    let (rim, bolts) = tin(0.090);
    b.stage = 10;
    for (axle, x, track) in [("front", FORM.axle, 1.521f32), ("rear", FORM.rear, 1.505)] {
        shoe(b, axle, &format!("{axle} ~ corner"), c(x, track * 0.5, TYRE.hub), TYRE, (rim.clone(), Finish::Silver), vec![("nuts", bolts.clone(), Finish::Steel)], [12.0, 9.5]);
    }
}

/// The pleated velour let into the middle of a seat, `half` its width either side of `mid`.
fn velour(on: &Mesh, mid: f32, half: f32, over: impl Fn(Vec3) -> f32) -> Mesh {
    let m = on.clone().refine(0.006);
    let n = m.normals();
    let points = m.points.iter().zip(&n).map(|(p, n)| *p + *n * (0.0030 + 0.0070 * ((p.x - mid) * TAU * 0.5 / 0.046).cos().abs().powf(0.55))).collect();
    Mesh { points, tris: m.tris }.keep(|p| ((p.x - mid).abs() - half).max(over(p))).hem(0.002, 0.006, |_| true)
}

/// A head rest whose top dips in the middle, so that it seems to have two ears.
fn ears(mid: Vec3) -> Mesh {
    Mesh::grid(60, 60, |s, t| {
        let (a, q) = (TAU * t, 2.0 * s - 1.0);
        let e = (1.0 - q.abs().powi(8)).max(0.0).powf(0.42);
        let k = |v: f32| v.signum() * v.abs().powf(0.62);
        let top = 0.066 + 0.060 * ease(0.05, 0.72, q.abs());
        mid + Vec3::new(0.152 * q * (1.0 - 0.06 * a.sin()), k(a.sin()) * e * if a.sin() > 0.0 { top } else { 0.070 }, 0.046 * k(a.cos()) * e)
    })
}

fn cabin_parts(b: &mut Bench, k: &Cut) {
    let axis = Vec3::new(0.0, 0.40, -0.92).normalize();
    let hub = c(1.900, 0.375, 0.845);
    k.furnish(b, &Cabin {
        seat: [1.960, 0.375, 0.505],
        bucket: Bucket { front: Vec3::ZERO, wide: 0.275, tall: 0.545, lean: 0.200, sewn: Sewn::Along, rest: Rest::None, hug: 0.030, kg: 24.0 },
        back: [2.880, 0.505],
        dash: &[[1.480, 0.935], [1.580, 0.966], [1.700, 0.978], [1.790, 0.968], [1.815, 0.946], [1.806, 0.910], [1.770, 0.880], [1.752, 0.835], [1.758, 0.800], [1.790, 0.780], [1.796, 0.745], [1.760, 0.700], [1.680, 0.660]],
        dash_wide: 0.715, dash_finish: Finish::Black,
        helm: Helm { at: hub, axis, r: 0.203, grip: 0.0135, spokes: &[1.10, -1.10, 1.80, -1.80], broad: 0.022, slot: false, flat: 0.0, rim: Finish::Black, arms: Finish::Black, pad: 0.082 },
        pedals: 2,
    });
    // the wheel's pad: broad and flat, reaching almost to the rim, with ribs at either end
    let up = (Vec3::Y - axis * axis.y).normalize();
    let right = up.cross(axis);
    let on = |x: f32, y: f32, z: f32| hub + right * x + up * y + axis * z;
    let pad = Mesh::grid(60, 90, |s, t| {
        let (p, q) = (2.0 * s - 1.0, 2.0 * t - 1.0);
        let e = ((1.0 - p.abs().powi(12)) * (1.0 - q.abs().powi(12))).max(0.0).powf(0.35);
        let x = (0.146 + 0.010 * p) * q;
        // hollow along the top, full below
        let y = -0.016 + p * (0.056 + 0.012 * q * q);
        on(x, y, -0.034 + (0.046 - 0.010 * q * q) * e)
    });
    if let Some(p) = b.parts.iter_mut().find(|p| p.name == "horn pad") { p.mesh = pad; }
    let mut ribs = Mesh::default();
    for s in [-1.0f32, 1.0] {
        for i in 0..8 {
            let y = -0.056 + 0.0110 * i as f32;
            ribs.add(&beam(&[on(s * 0.100, y, 0.0115), on(s * 0.136, y, 0.0060)], 0.0022, 0.0032));
        }
    }
    b.rides("horn pad ribs", ribs, Finish::Black, 0.05, "steering wheel");
    b.rides("horn pad boss", turned(on(0.0, -0.012, 0.011), axis, &[[0.0, 0.028], [0.003, 0.027], [0.0035, 0.023], [0.002, 0.021], [0.002, 0.0]], 48), Finish::Chrome, 0.05, "steering wheel");

    let bend = |y: f32| 0.035 * (y / 0.715f32).powi(4);
    let on = |y: f32, z: f32, d: f32| c(1.752 + 0.45 * (z - 0.835).max(0.0) + bend(y) + d, y, z);
    // a band of wood right across under the pad, a dark roll along its foot
    b.rides("dash wood", Mesh::grid(8, 120, |s, t| { let y = 0.690 * (2.0 * t - 1.0); on(y, 0.795 + 0.056 * s, 0.006) }).hem(0.002, 0.008, |_| true), Finish::Wood, 0.8, "dash");
    for z in [0.7925f32, 0.8535] {
        b.rides(if z > 0.8 { "dash wood upper strip" } else { "dash wood lower strip" }, bead(&(0..=60).map(|i| on(0.690 * (i as f32 / 30.0 - 1.0), z, 0.007)).collect::<Vec<_>>(), 0.0018, 0.0022, false), Finish::Chrome, 0.1, "dash");
    }
    // three dials under one hood
    let brow = |t: f32| { let u = 2.0 * t - 1.0; [0.375 + 0.220 * u, 1.000 - 0.075 * u.abs().powf(3.0)] };
    let cowl = Mesh::grid(24, 90, |s, t| { let [y, z] = brow(t); c(1.640 + 0.225 * s, y, 0.900 + (z - 0.900) * ease(0.0, 0.55, s)) });
    b.rides("dial hood", cowl.hem(0.006, 0.030, |_| true), Finish::Black, 1.0, "dash");
    b.rides("dial panel", Mesh::grid(14, 60, |s, t| { let [y, z] = brow(t); c(1.822 - 0.014 * s, y, 0.846 + (z - 0.850) * s) }).hem(0.002, 0.008, |_| true), Finish::Black, 0.9, "dash");
    let mut board = Board::default();
    let speed = ["0", "20", "40", "60", "80", "100", "120", "140", "160", "180", "200", "220", "240", "260"];
    let turns = ["0", "10", "20", "30", "40", "50", "60", "70"];
    board.dial(&Dial { x: 0.0, y: 0.002, r: 0.062, sweep: [-2.35, 2.35], marks: 14, steps: 4, says: &speed, needle: 0.0, red: 2.0 });
    board.dial(&Dial { x: 0.132, y: -0.004, r: 0.050, sweep: [-2.20, 1.60], marks: 8, steps: 5, says: &turns, needle: 0.10, red: 0.76 });
    // the clock lives in the rev counter; fuel, oil and water share the left one
    board.dial(&Dial { x: 0.132, y: -0.030, r: 0.0150, sweep: [0.0, TAU * 11.0 / 12.0], marks: 12, steps: 1, says: &[], needle: 0.34, red: 2.0 });
    board.dial(&Dial { x: -0.132, y: -0.004, r: 0.050, sweep: [-2.70, -0.50], marks: 3, steps: 2, says: &["40", "80", "120"], needle: 0.45, red: 2.0 });
    board.dial(&Dial { x: -0.112, y: 0.008, r: 0.0180, sweep: [0.40, 2.50], marks: 4, steps: 1, says: &["3", "2", "1", "0"], needle: 0.05, red: 2.0 });
    board.dial(&Dial { x: -0.128, y: -0.032, r: 0.0150, sweep: [2.10, 4.10], marks: 3, steps: 2, says: &[], needle: 0.60, red: 2.0 });
    board.words(Finish::White, "KM/H", [0.0, -0.022], 0.006, 0.0018);
    for (i, f) in [Finish::Red, Finish::Amber, Finish::Amber, Finish::Red, Finish::White].into_iter().enumerate() {
        board.slab(f, [0.040 * (i as f32 - 2.0), -0.072], [0.012, 0.0022], 0.002);
    }
    board.fit(b, "dial", c(1.832, 0.375, 0.912), Vec3::new(0.0, 0.09, -1.0), "dash");
    // louvred vents in the pad over the wood: a pair in the middle, one at each end
    for (n, y, w) in [("centre vents", 0.0f32, 0.115f32), ("vent left", 0.655, 0.046), ("vent right", -0.655, 0.046)] {
        let mut v = Board::default();
        v.slab(Finish::Dial, [0.0, 0.0], [w, 0.022], 0.0010).frame(Finish::Black, [0.0, 0.0], [w, 0.022], 0.004, 0.003, 0.006);
        for i in 0..4 { v.slab(Finish::Black, [0.0, 0.0105 * (i as f32 - 1.5)], [w - 0.003, 0.0016], 0.006); }
        let n_ = (w / 0.018) as i32;
        for i in -n_..=n_ { v.slab(Finish::Black, [0.0165 * i as f32, 0.0], [0.0009, 0.020], 0.004); }
        v.fit(b, n, on(y, 0.880, 0.014), Vec3::new(0.0, 0.42, -1.0), "dash");
    }
    // the lid of the glove box is the wood itself, with its catch; below it a padded roll
    b.rides("glove box catch", boxed(on(-0.420, 0.823, 0.012), [0.038, 0.012, 0.005], 0.003), Finish::Chrome, 0.1, "dash");
    b.rides("dash tray catch", boxed(on(-0.020, 0.823, 0.012), [0.026, 0.004, 0.004], 0.002), Finish::Chrome, 0.1, "dash");
    b.rides("glove box gap", bead(&[[-0.160f32, 0.797f32], [-0.160, 0.850]].map(|p| on(p[0], p[1], 0.0075)), 0.0010, 0.0010, false), Finish::Black, 0.05, "dash");
    // light switch and hand brake release at the left
    let mut left = Board::default();
    for (x, r) in [(-0.02f32, 0.015f32), (0.028, 0.011)] {
        left.add(Finish::Black, &turned(Vec3::new(x, 0.0, 0.0), Vec3::Z, &[[0.0, r * 1.3], [0.004, r * 1.3], [0.005, r], [0.018, r * 0.9], [0.020, 0.0]], 36));
        left.slab(Finish::White, [x, 0.6 * r], [0.0008, 0.3 * r], 0.0202);
    }
    left.fit(b, "light switch", on(0.600, 0.763, 0.045), Vec3::new(0.0, 0.10, -1.0), "dash");
    // the middle runs down into the tunnel: heater levers round a dial, wireless, tray
    let mid = |y: f32, t: f32, d: f32| c(1.800 + 0.085 * t + d * 0.94, y, 0.790 - 0.255 * t + d * 0.34);
    b.rides("dash centre stack", Mesh::grid(20, 30, |s, t| mid(0.128 * (2.0 * t - 1.0), s, 0.010)).hem(0.004, 0.060, |_| true), Finish::Black, 1.8, "dash");
    let out = Vec3::new(0.0, 0.34, -0.94).normalize();
    let mut stack = Board::default();
    stack.frame(Finish::Chrome, [0.0, 0.052], [0.062, 0.050], 0.004, 0.0012, 0.0030);
    for x in [-0.045f32, -0.028, 0.028, 0.045] {
        stack.slab(Finish::Dial, [x, 0.050], [0.0022, 0.038], 0.0012).slab(Finish::Silver, [x, 0.050 + 0.6 * x.abs()], [0.0060, 0.0040], 0.0120);
    }
    stack.add(Finish::Silver, &turned(Vec3::new(0.0, 0.048, 0.0), Vec3::Z, &[[0.0, 0.0205], [0.003, 0.0205], [0.0035, 0.0185]], 44));
    stack.add(Finish::Black, &turned(Vec3::new(0.0, 0.048, 0.0), Vec3::Z, &[[0.0, 0.0185], [0.012, 0.0170], [0.014, 0.0]], 44));
    stack.slab(Finish::White, [0.0, 0.056], [0.0010, 0.0070], 0.0144).slab(Finish::White, [0.0, 0.086], [0.018, 0.0020], 0.0012);
    stack.wireless([0.0, -0.034], [0.090, 0.025]);
    stack.slab(Finish::Dial, [0.0, -0.092], [0.086, 0.020], 0.0015).frame(Finish::Black, [0.0, -0.092], [0.088, 0.022], 0.005, 0.0025, 0.008);
    stack.fit(b, "stack", mid(0.0, 0.50, 0.012), out, "dash");
    k.console(b, &[[1.880, 0.520], [1.960, 0.505], [2.150, 0.500], [2.450, 0.505], [2.700, 0.510], [2.720, 0.470]], 0.120, 2.060, Finish::Black);
    for p in b.parts.iter_mut().filter(|p| p.name == "console plate") { p.finish = Finish::Black; }
    // gate, window switches and the red warning switch lie on the console
    let mut gate = Board::default();
    gate.frame(Finish::Chrome, [0.0, 0.0], [0.042, 0.075], 0.006, 0.0012, 0.0030).slab(Finish::Dial, [0.004, 0.0], [0.006, 0.062], 0.0012);
    for (i, s) in ["P", "R", "N", "D", "S", "L"].iter().enumerate() { gate.words(Finish::White, s, [-0.022, 0.050 - 0.020 * i as f32], 0.0075, 0.0015); }
    for x in [-0.038f32, 0.038] { for i in 0..3 { gate.rocker([x, -0.112 - 0.022 * i as f32], [0.013, 0.0085], Finish::White); } }
    gate.slab(Finish::Red, [0.0, -0.140], [0.0145, 0.0130], 0.0070).frame(Finish::White, [0.0, -0.140], [0.006, 0.005], 0.001, 0.0008, 0.0076);
    gate.add(Finish::Black, &turned(Vec3::new(0.0, -0.108, 0.0), Vec3::Z, &[[0.0, 0.013], [0.005, 0.012], [0.006, 0.0]], 28));
    gate.fit(b, "gear gate", c(2.068, 0.0, 0.5075), Vec3::new(0.0, 1.0, -0.02), "front floor");

    // velour in the middle of every place, smooth trim round it
    let find = |b: &Bench, n: &str| b.parts.iter().find(|p| p.name == n).map(|p| p.mesh.clone()).unwrap_or_default();
    let front = find(b, "seat left");
    b.rides("seat velour ~", velour(&front, 0.375, 0.184, |p| 0.42 - p.y), Finish::Leather, 2.0, "seat ~");
    let rest = c(1.960 + 0.655, 0.375, 0.0);
    let top = front.points.iter().map(|p| p.y).fold(0.0, f32::max);
    let m = Vec3::new(rest.x, top + 0.070, rest.z - 0.050);
    b.inner("head rest velour ~", ears(m), Finish::Leather, 1.2, "seat ~");
    b.inner("head rest posts ~", [-0.055f32, 0.055].iter().fold(Mesh::default(), |a, x| a.with(&rod(m + Vec3::new(*x, -0.165, 0.030), m + Vec3::new(*x, -0.03, 0.0), 0.0065))), Finish::Chrome, 0.4, "seat ~");
    let (low, high) = (find(b, "rear seat"), find(b, "rear seat back"));
    for (n, m, on) in [("rear seat velour ~", &low, "rear seat"), ("rear back velour ~", &high, "rear seat back")] {
        b.rides(n, velour(m, 0.365, 0.207, |p| 0.42 - p.y), Finish::Leather, 2.0, on);
    }
    b.rides("rear arm rest velour", boxed(c(3.170, 0.0, 0.690), [0.105, 0.055, 0.200], 0.030), Finish::Leather, 2.0, "rear seat");
    b.rides("rear head rest velour ~", ears(c(3.500, 0.385, 1.020)), Finish::Leather, 1.0, "rear seat back");
    b.rides("grab handle ~", Mesh::tube(&path(&[2.95f32, 2.98, 3.08, 3.11].map(|x| FORM.side(x, 1.300, 0.0) - Vec3::X * if (2.96..3.10).contains(&x) { 0.135 } else { 0.095 }), 0.01), 0.009, 14), Finish::Leather, 0.2, "roof");
}

fn make() -> (Vec<Piece>, Vec<Fix>) {
    let mut b = Bench::default();
    let k = cut();
    k.coupe.build(&mut b);
    k.coupe.stiffen(&mut b, 1.2);
    k.coupe.power(&mut b, 0.060, 1.06, |n, f| match n { "rocker cover left" | "rocker cover right" | "cylinder head left" | "cylinder head right" | "inlet manifold" => Finish::Alloy, "engine block" => Finish::Iron, "air cleaner" => Finish::Black, _ => f });
    k.coupe.bay(&mut b, 0.060);
    k.coupe.front_legs(&mut b, true);
    k.coupe.trailing(&mut b, 0.139, 1.15);
    k.coupe.mounts(&mut b);
    let fl = k.coupe.floor;
    k.coupe.single_exhaust(&mut b, c(FORM.axle + 0.390, 0.22, fl + 0.13), 1.0, 0.030);
    b.lump("exhaust cross pipe", Mesh::tube(&path(&[c(FORM.axle + 0.390, -0.22, fl + 0.13), c(1.36, -0.21, fl - 0.005), c(1.60, -0.05, fl - 0.030), c(1.86, 0.140, fl - 0.034)], 0.012), 0.026, 18), Finish::Steel, 3.0, "exhaust");
    k.coupe.tank(&mut b);
    wheels(&mut b);
    let s = k.dress(&mut b);
    face(&mut b, &s.nose, &s.all);
    stern_parts(&mut b, &s.tail, &s.all);
    trim(&mut b, &k, &s.all);
    cabin_parts(&mut b, &k);
    k.hang(&mut b);
    // the lid locks low down, under the plate
    b.fixes.retain(|x| !matches!(x, Fix::Pin { a, b, .. } if a == "boot lid frame" && b == "lower back"));
    b.bolt_once("boot lid", "lower back", c(4.900, 0.0, 0.640), 9.0);
    k.coupe.firm_doors(&mut b, "front door ~", ("hinge post ~", k.coupe.wall + 0.150), ("lock post ~", k.coupe.post - 0.005));
    k.coupe.firm_doors(&mut b, "rear door ~", ("lock post ~", k.coupe.post + 0.060), ("rear lock post ~", 3.570));
    // framed doors carry load along the car, so their locks hold harder
    for z in [0.58, 0.66, 0.82] {
        b.bolt("front door ~", "lock post ~", FORM.side(k.coupe.post - 0.005, z, -0.02), 26.0);
        b.bolt("front door ~", "hinge post ~", FORM.side(k.coupe.wall + 0.150, z, -0.02), 26.0);
    }
    b.done()
}
