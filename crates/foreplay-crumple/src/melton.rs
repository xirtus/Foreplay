// SPDX-License-Identifier: MPL-2.0
//! Melton: a long saloon for people with drivers, late seventies: four framed doors, an upright
//! bright grille that lifts with the hood, wide lamps wrapped round the corners, double bumpers,
//! a large vee-eight, wishbones in front and trailing arms behind.

use crate::chassis::Coupe;
use crate::hardtop::{Behind, Cabin, Cut, GAP};
use crate::kit::{Bench, Car, Drives, Finish, Piece, Trim, Tyre, blob, boxed, turned};
use crate::rig::Fix;
use crate::running::{round_face, wrap};
use crate::shape::{Mesh, ease, path};
use crate::tailor::*;
use crate::works::{bead, beam, glide, rim_of, smooth_max};
use bevy_math::{Vec2, Vec3};
use std::f32::consts::TAU;

pub const CAR: Car = Car {
    name: "melton",
    trim: Trim { paint: [0.235, 0.300, 0.350], second: [0.03, 0.03, 0.03], metal: 0.75, seats: [0.020, 0.034, 0.095], carpet: [0.018, 0.024, 0.055] },
    weighs: 1935.0,
    drives: Drives { low: false, top_speed: 62.5, to_sixty: 7.2, grip: 0.84, front_drive: 0.0, redline_rpm: 5300.0, drag_area: 0.90, spring: 30_000.0 },
    make,
};

const FORM: Form = Form { skin: body, axle: 0.800, rear: 3.760, tail: 5.060 };
const TYRE: Tyre = Tyre { r: 0.3285, wide: 0.215, bead: 0.1778, hub: 0.319, blocks: false };

fn c(x: f32, y: f32, z: f32) -> Vec3 { FORM.c(x, y, z) }
fn r(p: Vec3) -> Vec3 { FORM.r(p) }

fn bow(y: f32) -> f32 { 0.030 * (y / 0.6).powi(2) + 0.125 * ease(0.58, 0.92, y).powi(2) }
fn nose(y: f32, z: f32) -> f32 {
    glide(&[[0.24, 0.330], [0.29, 0.240], [0.34, 0.185], [0.42, 0.158], [0.55, 0.140], [0.60, 0.128], [0.78, 0.118], [0.808, 0.121], [0.835, 0.150], [0.860, 0.215], [0.89, 0.34]], z) + bow(y)
}
fn stern_bow(y: f32) -> f32 { 0.018 * (y / 0.6).powi(2) + 0.105 * ease(0.60, 0.92, y).powi(2) }
fn tail(y: f32, z: f32) -> f32 {
    glide(&[[0.28, 4.760], [0.34, 4.870], [0.42, 4.930], [0.52, 4.965], [0.60, 4.990], [0.76, 4.992], [0.80, 4.984], [0.845, 4.965], [0.875, 4.930], [0.905, 4.86], [0.94, 4.72]], z) - stern_bow(y)
}
/// Top of the wings, nose to tail.
fn shoulder(x: f32) -> f32 {
    glide(&[[0.10, 0.800], [0.20, 0.822], [0.45, 0.852], [0.80, 0.884], [1.20, 0.914], [1.60, 0.934], [2.20, 0.941], [3.00, 0.944], [3.60, 0.946], [4.00, 0.944], [4.40, 0.928], [4.80, 0.893], [5.00, 0.866]], x)
}
fn deck(x: f32, y: f32) -> f32 {
    // the hood swells in the middle and carries the width of the grille back to the screen
    let hood = ease(1.75, 1.35, x) * (0.034 * ease(0.78, 0.25, y) + 0.012 * ease(0.40 + 0.10 * x, 0.30 + 0.10 * x, y));
    let lid = ease(3.9, 4.15, x) * (0.024 * ease(0.80, 0.30, y));
    shoulder(x) + hood + lid
}
fn flank(x: f32, z: f32) -> f32 {
    let plan = glide(&[[0.0, 0.868], [0.25, 0.892], [0.60, 0.912], [1.10, 0.922], [1.80, 0.927], [2.60, 0.929], [3.40, 0.928], [3.90, 0.922], [4.40, 0.905], [4.80, 0.880], [5.06, 0.850]], x);
    let fall = glide(&[[0.18, -0.105], [0.26, -0.056], [0.32, -0.030], [0.36, -0.018], [0.46, -0.005], [0.60, 0.0], [0.72, -0.005], [0.81, -0.018], [0.87, -0.036], [0.93, -0.062], [1.00, -0.110]], z);
    // a soft groove under the edge of the wings
    let line = -0.0035 * ease(0.016, 0.0, (z - 0.806 - 0.035 * ease(0.3, 1.8, x) * ease(4.9, 3.8, x)).abs());
    let lip = |a: f32| { let d = Vec2::new(x - a, (z - 0.29) * 1.06).length(); 0.010 * ease(0.50, 0.40, d) };
    plan + fall + line + lip(FORM.axle).max(lip(FORM.rear))
}
fn roof_line(x: f32) -> f32 {
    glide(&[[1.65, 1.265], [1.80, 1.335], [2.00, 1.380], [2.30, 1.404], [2.70, 1.411], [3.05, 1.405], [3.35, 1.385], [3.60, 1.345], [3.80, 1.29]], x)
}
fn cabin(x: f32, y: f32, z: f32) -> f32 {
    let k = (y / 0.74).abs();
    let screen = (z - 0.955 - (x - 1.405 - 0.150 * k.powf(2.2)) * 0.985) * 0.712;
    let over = (z - roof_line(x) + 0.028 * k.powi(3)) * 0.98;
    let back = (z - 1.345 + (x - 3.560 + 0.045 * k.powi(2)) * 0.690) * 0.823;
    let side = (y - 0.828 + (z - 0.945) * 0.445 + 0.022 * ((z - 1.13) / 0.2).powi(2)) * 0.913;
    smooth_max(smooth_max(smooth_max(over, back, 0.030), screen, 0.024), side, 0.036)
}
fn body(q: Vec3) -> f32 {
    let ends = (nose(q.y, q.z) - q.x).max(q.x - tail(q.y, q.z)) * 0.86;
    let shell = smooth_max(q.y - flank(q.x, q.z), (q.z - deck(q.x, q.y)) * 0.98, 0.036);
    let shell = smooth_max(shell, ends, 0.028);
    if q.z < 0.80 || q.x < 1.2 || q.x > 4.4 { shell } else { smin(shell, cabin(q.x, q.y, q.z), 0.018) }
}

fn arch(q: Vec3) -> f32 {
    if q.y < 0.60 { return 0.3; }
    let hole = |a: f32| square(q.x, q.z, [a - 0.372, -0.40], [a + 0.384, 0.660], 0.345);
    hole(FORM.axle).min(hole(FORM.rear))
}
fn low(x: f32) -> f32 {
    glide(&[[0.0, 0.290], [0.45, 0.268], [1.20, 0.266], [3.35, 0.272], [4.15, 0.305], [4.60, 0.350], [5.06, 0.385]], x)
}
fn front(q: Vec3) -> f32 {
    if q.x > 0.8 { return 1.0; }
    // face with its lamps, and the apron under it back to the wheels
    (q.x - 0.170 - bow(q.y) * 1.02).max(q.z - 0.8055).min((q.x - 0.408).max(q.z - 0.5700))
}
fn stern(q: Vec3) -> f32 {
    if q.x < 4.0 { return 1.0; }
    (4.905 - stern_bow(q.y) - q.x).max(q.z - 0.8000).max(-boot(q) + GAP)
}
fn hood(q: Vec3) -> f32 {
    if q.z < 0.70 || q.x > 1.8 { return 1.0; }
    (q.x - 1.330 - 0.140 * (q.y / 0.74).powi(2)).max(q.y - 0.700 - 0.060 * ease(0.2, 1.4, q.x)).max(0.8080 - q.z)
}
fn scuttle(q: Vec3) -> f32 {
    if q.z < 0.70 || q.x > 2.0 { return 1.0; }
    (1.330 + 0.140 * (q.y / 0.74).powi(2) - q.x).max(q.y - 0.765).max(q.x - 1.70)
}
/// The line under the gutter, over both doors.
const FRAME: [[f32; 2]; 5] = [[1.592, 0.965], [1.985, 1.326], [2.060, 1.341], [3.250, 1.338], [3.310, 1.316]];
fn door(q: Vec3) -> f32 {
    if q.y < 0.45 { return 1.0; }
    poly(q.x, q.z, &[[1.530, 0.352], [1.521, 0.60], [1.521, 0.925], FRAME[0], FRAME[1], FRAME[2], [2.536, 1.344], [2.536, 0.352]], 0.006)
}
fn door2(q: Vec3) -> f32 {
    if q.y < 0.45 { return 1.0; }
    poly(q.x, q.z, &[[2.536, 0.352], [2.536, 1.344], FRAME[3], FRAME[4], [3.622, 0.968], [3.624, 0.900], [3.590, 0.800], [3.420, 0.640], [3.340, 0.500], [3.300, 0.352]], 0.006).max(0.030 - arch(q))
}
fn sill(q: Vec3) -> f32 {
    if q.y < 0.60 { return 1.0; }
    (1.190 - q.x).max(q.x - 3.390).max(q.z - 0.348)
}
fn roof(q: Vec3) -> f32 {
    if q.x < 1.50 || q.x > 4.30 { return 0.3; }
    let line = glide(&[[1.50, 0.948], [3.60, 0.958], [3.80, 0.972], [4.00, 0.994], [4.3, 1.02]], q.x);
    (line - q.z).min((q.x - 4.075).max(q.y - 0.66).max(0.92 - q.z))
}
fn shelf(q: Vec3) -> f32 {
    if q.x < 3.7 || q.x > 4.4 || q.z < 0.8 { return 1.0; }
    square(q.x, q.y, [3.90, -0.7], [4.185, 0.745], 0.004).max(-roof(q) + 0.001)
}
fn boot(q: Vec3) -> f32 {
    if q.x < 4.0 || q.z < 0.55 { return 1.0; }
    // over the edge and down between the lamps, where the plate sits
    let top = poly(q.x, q.y, &[[4.185, -0.1], [4.185, 0.742], [4.600, 0.752], [5.20, 0.740], [5.20, -0.1]], 0.010).max(0.8020 - q.z);
    top.min((q.y - 0.330).max(0.610 - q.z).max(4.80 - q.x))
}
fn screen(q: Vec3) -> f32 {
    if q.z < 0.92 || q.x > 2.3 || q.x < 1.3 { return 1.0; }
    poly(q.x - 0.150 * (q.y / 0.74).abs().powf(2.2), q.y, &[[1.438, -0.1], [1.438, 0.752], [1.790, 0.606], [1.790, -0.1]], 0.036)
}
fn rear(q: Vec3) -> f32 {
    if q.z < 0.94 || q.x < 3.3 { return 1.0; }
    poly(q.x + 0.045 * (q.y / 0.74).powi(2), q.y, &[[3.632, -0.1], [3.632, 0.560], [4.062, 0.672], [4.062, -0.1]], 0.040)
}
fn glass(q: Vec3) -> f32 {
    if q.y < 0.40 || q.z < 0.8 { return 1.0; }
    poly(q.x, q.z, &[[1.706, 0.976], [2.022, 1.281], [2.082, 1.302], [2.488, 1.305], [2.496, 0.976]], 0.012)
}
fn glass2(q: Vec3) -> f32 {
    if q.y < 0.40 || q.z < 0.8 { return 1.0; }
    poly(q.x, q.z, &[[2.578, 0.976], [2.582, 1.305], [3.236, 1.301], [3.282, 1.281], [3.552, 0.976]], 0.012)
}

fn cut() -> Cut {
    Cut {
        coupe: Coupe {
            form: FORM, front: 0.330, wall: 1.420, post: 2.536, seat: 3.470, back: 4.830, floor: 0.265, cowl: 0.925, belt: 0.945, boot: 0.470,
            pillar: [[1.700, 0.770, 0.985], [1.870, 0.690, 1.150], [2.020, 0.615, 1.300]], quarter: [[3.420, 0.610, 1.330], [3.680, 0.690, 1.170], [3.920, 0.740, 1.010]],
            rails: 0.430, track: [1.521, 1.505], tyre: TYRE, kg: 1.02, brow: 0.755, bumpers: [[0.085, 0.430, 0.480], [4.975, 0.440, 0.475]],
        },
        cell: 0.0095, wide: 0.99, arch, low, nose: front, hood, scuttle, door, sill, roof, deck: shelf, boot, tail: stern, screen, rear, glass, quarter: |_| 1.0,
        vent: None, over: Finish::Paint, cloth: (mild, 0.95), bright: true, behind: Some(Behind { door: door2, glass: glass2, lock: 3.600 }), bed: None,
    }
}

/// Edge of the bright grille as (y, z), left half, foot to top.
fn grille_half(grow: f32) -> Vec<[f32; 2]> {
    let (w, lo, hi) = (0.318 + grow, 0.505 - grow, 0.846 + grow);
    let mut l = vec![[0.0, lo], [w - 0.02, lo], [w, lo + 0.02], [w, hi - 0.045]];
    l.extend((1..6).map(|i| { let (s, k) = (i as f32 / 6.0 * TAU / 4.0).sin_cos(); [w - 0.045 * (1.0 - k), hi - 0.045 + 0.045 * s] }));
    l.extend([[w * 0.6, hi + 0.006], [0.0, hi + 0.010]]);
    l
}
fn grille_x(y: f32, z: f32) -> f32 { 0.048 + 0.095 * (y.abs() / 0.32).powf(1.5) * 0.35 + (z - 0.50) * 0.055 }

fn face(b: &mut Bench, nose: &Mesh, all: &Mesh) {
    let steel = mild();
    let lamp = |p: Vec3| { let q = r(p); square(q.y, q.z, [0.342, 0.618], [1.5, 0.790], 0.010).max(q.x - 0.395) };
    let mouth = |p: Vec3| { let q = r(p); square(q.y, q.z, [-0.300, 0.40], [0.300, 0.90], 0.004).max(q.x - 0.5).max(0.560 - q.z) };
    let scoop = |p: Vec3| { let q = r(p); square(q.y, q.z, [-0.560, 0.318], [0.560, 0.398], 0.014).max(q.x - 0.5) };
    b.stage = 7;
    b.sheet("nose panel", fold(nose.keep(|p| 0.5715 - p.y).drop(lamp).drop(mouth), 0.002, 0.012).both(), Finish::Paint, 0.9, 5.0, &steel);
    b.sheet("front valance", fold(nose.keep(|p| p.y - 0.5685).drop(scoop), 0.002, 0.012).both(), Finish::Paint, 0.9, 6.0, &steel);
    let mut bars = Mesh::default();
    for i in 0..5 {
        let z = 0.334 + 0.0125 * i as f32;
        bars.add(&bead(&(0..=40).map(|i| { let y = 0.548 * (i as f32 / 20.0 - 1.0); let p = FORM.front(y.abs(), z, -0.010); Vec3::new(y, p.y, p.z) }).collect::<Vec<_>>(), 0.007, 0.0022, false));
    }
    b.rides("valance bars", bars, Finish::Black, 0.4, "front valance");
    b.rides("valance shade", nose.keep(scoop).offset(-0.028).both(), Finish::Black, 0.3, "front valance");
    // lamps wrapped round the corner: clear in front, amber at the side
    b.stage = 8;
    let glow = all.keep(lamp);
    b.sheet("lamp housing ~", glow.clone().offset(-0.045).hem(0.002, 0.040, |_| true), Finish::Silver, 2.0, 1.8, &plastic());
    let ribs = |m: Mesh, step: f32| m.map(|p| p - FORM.out(p) * (0.0022 * ((p.x * step).sin() * 0.5 + 0.5)));
    let part = |a: f32, z: f32| glow.keep(|p| { let q = r(p); (a - q.y).max(q.y - z).max(0.6225 - q.z).max(q.z - 0.7855).max(q.x - 0.390) });
    b.rides("headlamp glass ~", ribs(part(0.3465, 0.680).refine(0.004), 480.0).offset(0.001).hem(0.002, 0.020, |_| true), Finish::LampGlass, 1.0, "lamp housing ~");
    let amber = part(0.686, 2.0).map(|p| p - FORM.out(p) * (0.0014 * ((p.y * 520.0).sin() * 0.5 + 0.5)));
    b.rides("turn lamp ~", amber.offset(0.001).hem(0.002, 0.014, |_| true), Finish::AmberLens, 0.4, "lamp housing ~");
    // a deep bowl for the main lamp and a smaller one inboard, each with its bulb
    for (n, y, w) in [("headlamp bowl ~", 0.562f32, 0.098f32), ("fog lamp bowl ~", 0.406, 0.050)] {
        let p = FORM.front(y, 0.704, -0.022);
        let bowl = Mesh::grid(24, 90, |s, t| { let (sn, cs) = (t * TAU).sin_cos(); let e = |v: f32| v.signum() * v.abs().powf(0.45); p + Vec3::new(w * s * e(cs), 0.072 * s * e(sn), -0.058 * (1.0 - s * s)) });
        b.rides(n, bowl, Finish::Mirror, 0.3, "lamp housing ~");
        b.rides(&n.replace("bowl", "bulb"), blob(Vec3::new(0.010, 0.010, 0.016)).moved(p - Vec3::Z * 0.034), Finish::White, 0.05, "lamp housing ~");
    }
    b.rides("lamp frame ~", bead(&rim_of(&all.keep(|p| lamp(p) - 0.001), 360), 0.0035, 0.0030, true), Finish::Chrome, 0.2, "nose panel");
    // the grille goes up with the hood: a bright arch, and a net of fine bars bowed forward
    b.stage = 9;
    let ring = |grow: f32, d: f32| {
        let h = grille_half(grow);
        let k: Vec<Vec3> = h.iter().map(|p| c(grille_x(p[0], p[1]) + d, p[0], p[1])).chain(h.iter().rev().skip(1).take(h.len() - 2).map(|p| c(grille_x(p[0], p[1]) + d, -p[0], p[1]))).collect();
        crate::kit::resample(&k, 300)
    };
    let rows = [ring(-0.036, 0.034), ring(-0.032, 0.006), ring(-0.020, -0.004), ring(-0.008, 0.0), ring(0.004, 0.012), ring(0.006, 0.030), ring(0.006, 0.085)];
    let shell = Mesh::grid(6, 300, |s, t| rows[(s * 6.0).round() as usize][(t * 300.0).round() as usize % 300]).weld(1e-5);
    b.sheet("grille shell", shell, Finish::Chrome, 1.0, 4.5, &hot());
    // from the crown of the arch back to the hood
    let lid = Mesh::grid(10, 60, |s, t| {
        let y = 0.300 * (2.0 * t - 1.0);
        let from = c(grille_x(y, 0.85) + 0.012, y, 0.856 - 0.016 * (y / 0.3).powi(6));
        let to = { let p = FORM.top(0.262 + bow(y.abs()), y.abs(), 0.001); Vec3::new(y, p.y, p.z) };
        from.lerp(to, s) + Vec3::Y * 0.005 * (s * 3.14).sin()
    });
    b.sheet("grille crown", lid.hem(0.002, 0.012, |_| true), Finish::Chrome, 1.0, 1.2, &hot());
    let deep = |y: f32, z: f32| grille_x(y, z) + 0.016;
    let inside = |y: f32| 0.288 - y.abs();
    let mut net = Mesh::default();
    for i in 0..15 {
        let z = 0.545 + 0.0193 * i as f32;
        net.add(&bead(&(0..=50).map(|j| { let y = 0.286 * (j as f32 / 25.0 - 1.0); c(deep(y, z), y, z) }).collect::<Vec<_>>(), 0.009, 0.0042, false));
    }
    for i in 0..=26 {
        let y = 0.280 * (i as f32 / 13.0 - 1.0);
        let wide = if i == 13 { 0.0050 } else { 0.0014 };
        if inside(y) > 0.0 { net.add(&beam(&[c(deep(y, 0.54) + 0.004, y, 0.538), c(deep(y, 0.69) + 0.004, y, 0.69), c(deep(y, 0.83) + 0.004, y, 0.822)], wide, 0.007)); }
    }
    b.rides("grille net", net, Finish::Silver, 1.6, "grille shell");
    b.sheet("grille back", Mesh::grid(20, 50, |s, t| { let y = 0.286 * (2.0 * t - 1.0); let z = 0.540 + 0.285 * s; c(deep(y, z) + 0.026, y, z) }), Finish::Black, 1.5, 0.8, &plastic());
    // the double bumper, black rubber round the lower one
    b.stage = 8;
    b.sheet("front bumper", wrap(&FORM, 0.475, 0.392, 0.0, &round_face(0.418, 0.532, 0.084, 0.032), 0.40), Finish::Chrome, 2.4, 13.0, &hot());
    b.rides("front bumper rubber", wrap(&FORM, 0.475, 0.387, 0.0, &round_face(0.456, 0.496, 0.116, 0.010), 0.44), Finish::Rubber, 2.0, "front bumper");
    b.sheet("front bumper blade ~", wrap(&FORM, 0.571, 0.400, 0.352, &round_face(0.547, 0.595, 0.050, 0.014), 0.40), Finish::Chrome, 1.8, 2.6, &hot());
    b.sheet("bumper beam", beam(&[c(0.215, -0.64, 0.470), c(0.118, 0.0, 0.470), c(0.215, 0.64, 0.470)], 0.016, 0.034), Finish::Under, 2.4, 8.0, &hot());
    b.rides("front plate", boxed(c(0.004, 0.0, 0.452), [0.260, 0.055, 0.0015], 0.002), Finish::White, 0.3, "front bumper");
    for (x, y, reach, kn) in [("bumper beam", "front bumper bracket ~", 0.12, 16.0), ("front bumper", "bumper beam", 0.13, 9.0), ("front bumper", "front valance", 0.10, 4.0), ("front bumper blade ~", "front bumper", 0.06, 5.0), ("front bumper blade ~", "nose panel", 0.06, 3.0),
        ("nose panel", "front wing ~", 0.03, 6.0), ("nose panel", "radiator support", 0.24, 6.0), ("nose panel", "front valance", 0.03, 5.0), ("front valance", "front wing ~", 0.03, 5.0), ("lamp housing ~", "nose panel", 0.05, 3.0),
        ("grille shell", "grille crown", 0.05, 5.0), ("grille crown", "hood", 0.06, 6.0), ("grille shell", "hood frame", 0.16, 6.0), ("grille back", "grille shell", 0.06, 2.0)] {
        b.weld(x, y, reach, 0.05, kn);
    }
}

fn stern_parts(b: &mut Bench, tail: &Mesh, all: &Mesh) {
    let steel = mild();
    let lamp = |p: Vec3| { let q = r(p); square(q.y, q.z, [0.342, 0.612], [1.5, 0.782], 0.012).max(4.800 - q.x) };
    b.stage = 5;
    b.sheet("tail panel", fold(tail.keep(|p| 0.5400 - p.y).drop(lamp), 0.002, 0.012).both(), Finish::Paint, 0.9, 6.0, &steel);
    b.sheet("rear valance", fold(tail.keep(|p| p.y - 0.5370), 0.002, 0.012).both(), Finish::Paint, 0.9, 6.0, &steel);
    // deep ribbed lamps that stay clean in the rain: amber, red, clear, from the corner inward
    b.stage = 8;
    let glow = all.keep(lamp);
    b.sheet("tail lamp housing ~", glow.clone().offset(-0.030).hem(0.002, 0.024, |_| true), Finish::Silver, 2.0, 1.6, &plastic());
    let edge = |p: &Vec3| { let q = r(*p); q.y + (4.905 - q.x).max(0.0) };
    let ribs = |m: Mesh| m.map(|p| { let u = ((p.y - 0.612) / 0.0340).fract(); p + FORM.out(p) * (0.016 * (1.0 - (2.0 * u - 1.0).powi(2)).max(0.0).powf(0.6) - 0.006) });
    let fine = glow.refine(0.0048);
    for (n, a, z, f) in [("reversing lamp ~", 0.3455f32, 0.430f32, Finish::LampGlass), ("tail lamp ~", 0.4315, 0.705, Finish::RedLens), ("rear turn lamp ~", 0.7065, 2.0, Finish::AmberLens)] {
        let piece = fine.keep(|p| { let u = edge(&p); let q = r(p); (a - u).max(u - z).max(0.6145 - q.z).max(q.z - 0.7795).max(4.804 - q.x) });
        b.rides(n, ribs(piece).hem(0.002, 0.016, |_| true), f, 0.5, "tail lamp housing ~");
    }
    b.rides("tail lamp gasket ~", bead(&rim_of(&all.keep(|p| lamp(p) - 0.001), 360), 0.0030, 0.0030, true), Finish::Rubber, 0.1, "tail panel");
    let on = |y: f32, z: f32, o: f32| { let p = FORM.back(y.abs(), z, o); Vec3::new(y, p.y, p.z) };
    b.rides("rear plate", boxed(on(0.0, 0.690, 0.010), [0.260, 0.055, 0.0015], 0.002), Finish::White, 0.3, "boot lid");
    b.rides("plate frame", Mesh::grid(8, 60, |s, t| on(0.322 * (2.0 * t - 1.0), 0.622 + 0.140 * s, 0.002)).hem(0.002, 0.004, |_| true), Finish::Steel, 0.4, "boot lid");
    b.rides("boot pull", beam(&(0..=20).map(|i| on(0.325 * (i as f32 / 10.0 - 1.0), 0.782, 0.012)).collect::<Vec<_>>(), 0.010, 0.012).with(&turned(on(0.0, 0.782, 0.018), Vec3::NEG_Z, &[[0.0, 0.012], [0.008, 0.011], [0.010, 0.0]], 28)), Finish::Chrome, 0.8, "boot lid");
    b.sheet("rear bumper", wrap(&FORM, 0.463, 4.520, 0.0, &round_face(0.406, 0.520, 0.076, 0.032), 0.40), Finish::Chrome, 2.4, 13.5, &hot());
    b.rides("rear bumper rubber", wrap(&FORM, 0.463, 4.526, 0.0, &round_face(0.444, 0.484, 0.108, 0.010), 0.44), Finish::Rubber, 2.0, "rear bumper");
    b.sheet("rear bumper blade", wrap(&FORM, 0.571, 4.690, 0.0, &round_face(0.545, 0.598, 0.032, 0.012), 0.60), Finish::Chrome, 1.8, 5.0, &hot());
    b.weld("rear bumper", "rear bumper bracket ~", 0.13, 0.05, 16.0);
    for (x, y, reach, kn) in [("tail panel", "quarter panel ~", 0.03, 7.0), ("rear valance", "quarter panel ~", 0.03, 6.0), ("tail panel", "lower back", 0.22, 6.0), ("rear valance", "lower back", 0.20, 6.0), ("tail panel", "rear valance", 0.03, 5.0), ("tail lamp housing ~", "tail panel", 0.05, 3.0), ("rear bumper", "rear valance", 0.10, 4.0), ("rear bumper blade", "tail panel", 0.05, 4.0)] {
        b.weld(x, y, reach, 0.05, kn);
    }
}

fn trim(b: &mut Bench, k: &Cut, all: &Mesh) {
    // broad polished lips on the arches
    b.stage = 7;
    for (n, a, on) in [("front arch lip ~", FORM.axle, "front wing ~"), ("rear arch lip ~", FORM.rear, "quarter panel ~")] {
        let m = k.plate(all, |q| (arch(q) - 0.034).max((q.x - a).abs() - 0.6).max(0.30 - q.z).max(if on.starts_with("quarter") { -door2(q) + 0.004 } else { q.x - 1.515 }), 0.005);
        b.rides(n, m, Finish::Chrome, 0.7, on);
    }
    // a strip along the middle of the side, panel by panel, and one on the sill
    for (n, a, z, on, stage) in [("wing", 1.215f32, 1.514f32, "front wing ~", 7), ("front door", 1.530, 2.530, "front door ~", 6), ("rear door", 2.543, 3.352, "rear door ~", 6), ("quarter", 4.185, 4.690, "quarter panel ~", 5)] {
        b.stage = stage;
        let h = if n == "quarter" { 0.575 } else { 0.594 };
        b.rides(&format!("{n} strip ~"), k.plate(all, |q| ((q.z - h).abs() - 0.0135).max(a - q.x).max(q.x - z), 0.006), Finish::Chrome, 0.5, on);
        b.rides(&format!("{n} strip rubber ~"), k.plate(all, |q| ((q.z - h).abs() - 0.0060).max(a + 0.008 - q.x).max(q.x - z + 0.008), 0.0085), Finish::Rubber, 0.2, on);
    }
    b.stage = 5;
    b.rides("sill strip ~", k.plate(all, |q| ((q.z - 0.332).abs() - 0.011).max(1.205 - q.x).max(q.x - 3.360), 0.004), Finish::Chrome, 0.8, "sill panel ~");
    // the gutter over the doors, foot to foot; a bright line at the belt
    let edge = rim_of(&all.keep(|p| { let q = r(p); (door(q).min(door2(q)) - 0.013).max(0.955 - q.z) }), 700);
    let from = (0..700).find(|&i| edge[i].y > 0.962 && edge[(i + 699) % 700].y <= 0.962).unwrap_or(0);
    let gutter: Vec<Vec3> = (0..700).map(|i| edge[(from + i) % 700]).take_while(|p| p.y > 0.962).map(|p| p + FORM.out(p) * 0.003).step_by(3).collect();
    b.rides("roof gutter ~", bead(&gutter, 0.0070, 0.0060, false), Finish::Chrome, 1.0, "roof");
    b.stage = 6;
    for (n, a, z, on) in [("front belt strip ~", 1.600f32, 2.530f32, "front door ~"), ("rear belt strip ~", 2.543, 3.610, "rear door ~")] {
        b.rides(n, k.plate(all, |q| ((q.z - 0.957).abs() - 0.009).max(a - q.x).max(q.x - z).max(0.6 - q.y), 0.004), Finish::Chrome, 0.4, on);
    }
    // the upright in the rear door's glass
    b.rides("rear window upright ~", bead(&k.along(&[[3.243, 0.972], [3.238, 1.303]], -0.004), 0.009, 0.008, false), Finish::Chrome, 0.5, "rear door ~");
    for (n, x, on) in [("door handle ~", 2.400f32, "front door ~"), ("rear door handle ~", 3.440, "rear door ~")] {
        let at = |d: f32, o: f32| FORM.side(x + d, 0.838, o);
        b.rides(n, beam(&[at(-0.090, 0.012), at(-0.05, 0.024), at(0.03, 0.026), at(0.082, 0.018)], 0.007, 0.011).with(&boxed(at(-0.085, 0.004), [0.009, 0.012, 0.016], 0.006)).with(&boxed(at(0.075, 0.006), [0.012, 0.015, 0.022], 0.007)).with(&turned(at(0.078, 0.016), Vec3::X, &[[0.0, 0.010], [0.004, 0.009], [0.005, 0.0]], 24)), Finish::Chrome, 0.5, on);
        let cup = k.plate(all, |q| Vec2::new((q.x - x + 0.01) / 0.075, (q.z - 0.835) / 0.022).length() - 1.0, 0.0005);
        b.rides(&n.replace("handle", "handle cup"), cup, Finish::Black, 0.05, on);
    }
    k.mirror(b, 1.720, 0.972, Finish::Chrome, false);
    // intake ahead of the screen
    b.stage = 7;
    let mut vents = Mesh::default();
    for i in 0..46 {
        let y = 0.50 * (i as f32 / 22.5 - 1.0);
        let x = 1.350 + 0.140 * (y / 0.74).powi(2);
        let (p, q) = (FORM.top(x, y.abs(), 0.0008), FORM.top(x + 0.038, y.abs(), 0.0008));
        vents.add(&beam(&[Vec3::new(y, p.y, p.z), Vec3::new(y, q.y, q.z)], 0.0060, 0.0010));
    }
    b.rides("scuttle grille", vents, Finish::Chrome, 0.4, "scuttle panel");
    wipers(b, &[[[0.10, 0.012], [0.60, 0.120]], [[-0.46, 0.012], [0.02, 0.070]]], |y, h| {
        let p = FORM.top(1.415 + 0.150 * (y / 0.74f32).abs().powf(2.2) + 0.71 * h, y.abs(), 0.010);
        Vec3::new(y, p.y, p.z)
    }, "scuttle panel");
    let a = FORM.top(4.30, 0.795, 0.0);
    b.rides("aerial", turned(Vec3::new(a.x, a.y - 0.004, a.z), Vec3::Y, &[[0.0, 0.014], [0.008, 0.010], [0.016, 0.004], [0.022, 0.0]], 20), Finish::Chrome, 0.1, "quarter panel left");
    let hatch: Vec<Vec3> = (0..72).map(|i| { let (s, k) = (i as f32 / 72.0 * TAU).sin_cos(); let e = |v: f32| v.signum() * v.abs().powf(0.40); let p = FORM.side(4.170 + 0.078 * e(k), 0.795 + 0.066 * e(s), 0.0004); Vec3::new(-p.x, p.y, p.z) }).collect();
    b.rides("fuel flap gap", bead(&hatch, 0.0014, 0.0010, true), Finish::Black, 0.05, "quarter panel right");
}

/// A cast wheel like a cake tin: fifteen flutes round a dished middle, a slot under each.
fn fluted(half: f32) -> (Mesh, Mesh) {
    let n = 15.0;
    let line = [[-0.030, 0.0], [-0.030, 0.050], [-0.012, 0.068], [0.010, 0.082], [0.022, 0.104], [0.024, 0.122], [0.014, 0.138], [-0.004, 0.150]].map(|p| [p[0] + half - 0.045, p[1]]);
    let slot = |r: f32, a: f32| {
        let u = ((a / TAU * n).rem_euclid(1.0) - 0.5) / n * TAU * r;
        Vec2::new(u.abs().max(0.0085) - 0.0085, (r - 0.127).abs().max(0.008) - 0.008).length() - 0.0045
    };
    let face = dish(&line, 0.010, slot).map(|p| {
        let q = Vec2::new(p.y, p.z);
        let (rr, a) = (q.length(), p.z.atan2(p.y));
        let wave = (a * n).cos();
        p + Vec3::X * 0.0055 * wave * ease(0.060, 0.082, rr) * ease(0.150, 0.128, rr)
    });
    let bolts = lugs(5, half - 0.072, 0.0560, 0.0);
    let cap = turned(Vec3::X * (half - 0.080), Vec3::X, &[[0.0, 0.040], [0.016, 0.039], [0.024, 0.034], [0.027, 0.020], [0.028, 0.0]], 48);
    (barrel(TYRE.bead, half).with(&face), bolts.with(&cap))
}

fn wheels(b: &mut Bench) {
    let (tin, bolts) = fluted(0.090);
    b.stage = 10;
    for (axle, x, track) in [("front", FORM.axle, 1.521f32), ("rear", FORM.rear, 1.505)] {
        shoe(b, axle, &format!("{axle} ~ corner"), c(x, track * 0.5, TYRE.hub), TYRE, (tin.clone(), Finish::Silver), vec![("nuts", bolts.clone(), Finish::Steel)], [12.0, 9.5]);
    }
}

fn cabin_parts(b: &mut Bench, k: &Cut) {
    let axis = Vec3::new(0.0, 0.40, -0.92).normalize();
    k.furnish(b, &Cabin {
        seat: [1.960, 0.375, 0.505],
        bucket: Bucket { front: Vec3::ZERO, wide: 0.275, tall: 0.580, lean: 0.200, sewn: Sewn::Along, rest: Rest::OnPosts, hug: 0.034, kg: 24.0 },
        back: [2.880, 0.505],
        dash: &[[1.560, 0.945], [1.630, 0.968], [1.720, 0.976], [1.790, 0.966], [1.815, 0.944], [1.806, 0.910], [1.770, 0.880], [1.752, 0.835], [1.758, 0.800], [1.790, 0.780], [1.796, 0.745], [1.760, 0.700], [1.680, 0.660]],
        dash_wide: 0.735, dash_finish: Finish::Leather,
        helm: Helm { at: c(1.900, 0.375, 0.845), axis, r: 0.203, grip: 0.0140, spokes: &[1.15, -1.15, 1.95, -1.95], broad: 0.030, slot: false, flat: 0.0, rim: Finish::Black, arms: Finish::Black, pad: 0.082 },
        pedals: 2,
    });
    let bend = |y: f32| 0.035 * (y / 0.735f32).powi(4);
    let on = |y: f32, z: f32, d: f32| c(1.752 + 0.45 * (z - 0.835).max(0.0) + bend(y) + d, y, z);
    // a strip of wood right across under the pad
    b.rides("dash wood", Mesh::grid(8, 120, |s, t| { let y = 0.700 * (2.0 * t - 1.0); on(y, 0.798 + 0.050 * s, 0.006) }).hem(0.002, 0.008, |_| true), Finish::Wood, 0.8, "dash");
    // three dials under one hood
    let brow = |t: f32| { let u = 2.0 * t - 1.0; [0.375 + 0.235 * u, 0.998 - 0.120 * u.abs().powf(3.0)] };
    let cowl = Mesh::grid(20, 80, |s, t| { let [y, z] = brow(t); c(1.700 + 0.170 * s, y, 0.905 + (z - 0.905) * ease(0.0, 0.5, s)) });
    b.rides("dial hood", cowl.hem(0.004, 0.020, |_| true), Finish::Leather, 1.0, "dash");
    b.rides("dial panel", Mesh::grid(14, 60, |s, t| { let [y, z] = brow(t); c(1.830 - 0.014 * s, y, 0.838 + (z - 0.844) * s) }).hem(0.002, 0.008, |_| true), Finish::Black, 0.9, "dash");
    let face = |y: f32, z: f32, r: f32, reads: f32| Dial { at: c(1.832 - (z - 0.838) * 0.10, y, z), r, reads };
    dials(b, "dials", &[face(0.375, 0.910, 0.062, 0.08), face(0.512, 0.898, 0.048, 0.45), face(0.238, 0.898, 0.048, 0.12)], Vec3::new(0.0, 0.16, -0.985).normalize(), Finish::Steel, 0.008, "dash");
    // vents in the pad over the wood
    let mut slats_ = Mesh::default();
    for y in [0.080f32, -0.060, 0.668, -0.668] {
        for i in 0..5 { slats_.add(&boxed(on(y, 0.866 + 0.0088 * i as f32, 0.010), [0.054, 0.0014, 0.007], 0.001)); }
    }
    b.rides("vents", slats_, Finish::Black, 0.3, "dash");
    b.rides("glove box lid", Mesh::grid(10, 60, |s, t| c(1.796 + 0.008 - 0.14 * (0.745 - 0.700 - 0.040 * s) + bend(0.5), -0.660 + 0.440 * t, 0.708 + 0.048 * s)).hem(0.003, 0.010, |_| true), Finish::Leather, 1.0, "dash");
    b.rides("glove box catch", boxed(on(-0.440, 0.822, 0.012), [0.026, 0.010, 0.005], 0.003), Finish::Chrome, 0.1, "dash");
    // the middle runs down into the tunnel: heater wheels, radio
    let mid = |y: f32, t: f32, d: f32| c(1.800 + 0.085 * t - d * -0.94, y, 0.790 - 0.255 * t + d * 0.34);
    b.rides("centre stack", Mesh::grid(20, 30, |s, t| mid(0.125 * (2.0 * t - 1.0), s, 0.010)).hem(0.004, 0.060, |_| true), Finish::Wood, 1.8, "dash");
    let out = Vec3::new(0.0, 0.34, -0.94).normalize();
    let mut knobs = Mesh::default();
    for (y, t) in [(0.050f32, 0.17f32), (-0.050, 0.17), (0.088, 0.72), (-0.088, 0.72)] {
        knobs.add(&turned(mid(y, t, 0.010), out, &[[0.0, if t < 0.5 { 0.026 } else { 0.011 }], [0.010, if t < 0.5 { 0.024 } else { 0.010 }], [0.014, 0.0]], 36));
    }
    b.rides("heater knobs", knobs, Finish::Black, 0.3, "dash");
    b.rides("radio", Mesh::grid(6, 20, |s, t| mid(0.070 * (2.0 * t - 1.0), 0.62 + 0.20 * s, 0.015)).hem(0.002, 0.008, |_| true), Finish::Dial, 1.4, "dash");
    b.rides("radio frame", bead(&[[0.104f32, 0.57f32], [0.104, 0.87], [-0.104, 0.87], [-0.104, 0.57]].map(|p| mid(p[0], p[1], 0.012)), 0.003, 0.003, true), Finish::Chrome, 0.1, "dash");
    k.console(b, &[[1.880, 0.520], [1.960, 0.505], [2.150, 0.500], [2.450, 0.505], [2.700, 0.510], [2.720, 0.470]], 0.120, 2.060, Finish::Black);
    for p in b.parts.iter_mut().filter(|p| p.name == "console plate") { p.finish = Finish::Wood; }
    // arm rest and head rests behind
    b.rides("rear arm rest", boxed(c(3.170, 0.0, 0.690), [0.105, 0.055, 0.200], 0.030), Finish::Leather, 2.0, "rear seat");
    let head = Mesh::grid(30, 50, |s, t| { let (sn, cs) = (t * TAU).sin_cos(); let u = 2.0 * s - 1.0; let e = (1.0 - u.abs().powi(6)).max(0.0).sqrt(); c(3.495 - 0.045 * e * cs, 0.390 + 0.140 * u, 1.035 + 0.070 * e * sn) });
    b.rides("rear head rest ~", head, Finish::Leather, 1.0, "rear seat back");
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
    k.coupe.firm_doors(&mut b, "front door ~", ("hinge post ~", k.coupe.wall + 0.170), ("lock post ~", k.coupe.post - 0.005));
    k.coupe.firm_doors(&mut b, "rear door ~", ("lock post ~", k.coupe.post + 0.060), ("rear lock post ~", 3.580));
    // framed doors carry load along the car, so their locks hold harder
    for z in [0.58, 0.66, 0.82] {
        b.bolt("front door ~", "lock post ~", FORM.side(k.coupe.post - 0.005, z, -0.02), 26.0);
        b.bolt("front door ~", "hinge post ~", FORM.side(k.coupe.wall + 0.170, z, -0.02), 26.0);
    }
    b.done()
}
