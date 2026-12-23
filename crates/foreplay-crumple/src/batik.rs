// SPDX-License-Identifier: MPL-2.0
//! Batik: a long blue pickup coupé of 1970. The nose comes to a point, with four round lamps deep
//! in one wide black mouth; a black scooped hood; a cab whose short sides sweep down onto the rails
//! of a ribbed bed; a bright band down each side, and upright lamps on the corners of the tail.

use crate::chassis::Coupe;
use crate::hardtop::{Bed, Cabin, Cut};
use crate::kit::{Bench, Car, Drives, Finish, Piece, Trim, Tyre, boxed, turned};
use crate::rig::Fix;
use crate::running::{round_face, wrap};
use crate::shape::{Curve, Mesh, ease};
use crate::tailor::*;
use crate::works::{bead, beam, cast_wheel, glide, rim_of, smooth_max};
use bevy_math::{Vec2, Vec3};

pub const CAR: Car = Car {
    name: "batik",
    trim: Trim { paint: [0.020, 0.230, 0.560], second: [0.012, 0.012, 0.013], metal: 0.35, seats: [0.022, 0.022, 0.024], carpet: [0.020, 0.020, 0.022] },
    weighs: 1700.0,
    drives: Drives { low: false, top_speed: 54.0, to_sixty: 6.6, grip: 0.78, front_drive: 0.0, redline_rpm: 5600.0, drag_area: 1.05, spring: 29_000.0 },
    make,
};

const FORM: Form = Form { skin: body, axle: 0.945, rear: 3.841, tail: 5.237 };
const TYRE: Tyre = Tyre { r: 0.338, wide: 0.200, bead: 0.1830, hub: 0.328, blocks: false };
const BED: Bed = Bed { from: 3.330, to: 5.060, half: [0.588, 0.690], floor: 0.630, gate, wheel: [3.841, 0.415] };

fn c(x: f32, y: f32, z: f32) -> Vec3 { FORM.c(x, y, z) }
fn r(p: Vec3) -> Vec3 { FORM.r(p) }

/// How far the front lies back at `y`: a blunt arrow.
fn bow(y: f32) -> f32 { 0.112 * ((y * y + 0.0025).sqrt() - 0.05) + 0.018 * (y / 0.93).powi(2) + 0.095 * ease(0.76, 0.97, y).powi(2) }
fn nose(y: f32, z: f32) -> f32 {
    glide(&[[0.24, 0.420], [0.30, 0.300], [0.36, 0.205], [0.42, 0.150], [0.50, 0.105], [0.56, 0.074], [0.62, 0.052], [0.70, 0.050], [0.745, 0.066], [0.775, 0.096], [0.800, 0.145], [0.83, 0.23]], z) + bow(y)
}
fn tail(y: f32, z: f32) -> f32 {
    glide(&[[0.34, 5.01], [0.42, 5.110], [0.50, 5.160], [0.58, 5.182], [0.64, 5.186], [0.74, 5.176], [0.84, 5.156], [0.92, 5.130], [0.955, 5.105], [0.985, 5.05]], z) - 0.020 * (y / 0.92).powi(4) - 0.060 * ease(0.74, 0.96, y).powi(2)
}
/// The edge along the top of the side, nose to tail: it lifts over the rear wheels.
fn shoulder(x: f32) -> f32 {
    glide(&[[0.05, 0.760], [0.15, 0.786], [0.40, 0.822], [0.80, 0.858], [1.20, 0.884], [1.70, 0.908], [2.20, 0.918], [2.60, 0.924], [2.90, 0.934], [3.15, 0.958], [3.40, 0.978], [3.80, 0.986], [4.30, 0.978], [4.80, 0.958], [5.20, 0.938]], x)
}
fn deck(x: f32, y: f32) -> f32 {
    // a scoop that climbs toward the screen between two ridges
    let ridge = 0.010 * ease(0.032, 0.0, (y - 0.345).abs()) * ease(0.25, 0.60, x) * ease(1.56, 1.44, x);
    let dome = 0.034 * ease(0.365, 0.320, y) * ease(0.40, 1.10, x) * ease(1.50, 1.36, x) + ridge;
    let crown = 0.022 * ease(0.86, 0.20, y) * ease(1.85, 1.55, x);
    shoulder(x) + dome + crown
}
fn flank(x: f32, z: f32) -> f32 {
    let plan = glide(&[[0.0, 0.900], [0.30, 0.922], [0.60, 0.936], [0.95, 0.942], [1.40, 0.934], [1.90, 0.918], [2.40, 0.913], [2.90, 0.923], [3.40, 0.941], [3.85, 0.948], [4.40, 0.940], [4.90, 0.918], [5.25, 0.890]], x);
    let fall = glide(&[[0.16, -0.130], [0.24, -0.084], [0.32, -0.050], [0.42, -0.024], [0.54, -0.004], [0.64, 0.002], [0.74, -0.008], [0.82, -0.030], [0.89, -0.060], [0.96, -0.100], [1.04, -0.135]], z);
    // wings swell over the wheels, a soft waist between
    let lip = |a: f32| { let d = Vec2::new(x - a, z - 0.30).length(); 0.018 * ease(0.62, 0.40, d) };
    plan + fall + lip(FORM.axle).max(lip(FORM.rear))
}
fn roof_line(x: f32) -> f32 {
    glide(&[[1.90, 1.215], [2.05, 1.283], [2.25, 1.328], [2.50, 1.352], [2.70, 1.356], [2.86, 1.344], [2.96, 1.318], [3.06, 1.262], [3.16, 1.176], [3.26, 1.086], [3.36, 1.012], [3.46, 0.962], [3.60, 0.930], [3.8, 0.88]], x)
}
fn cabin(x: f32, y: f32, z: f32) -> f32 {
    let k = (y / 0.73).abs();
    let screen = (z - 0.920 - (x - 1.665 - 0.165 * k.powf(2.2)) * 0.850) * 0.762;
    let over = (z - roof_line(x) + 0.026 * k.powi(3)) * 0.88;
    // the window stands in a valley between the sides of the roof
    let valley = (z - 1.320 + (x - 2.835 - 0.020 * k.powi(2)) * 0.880) * 0.751;
    let sail = smooth_max(over, 0.600 - y, 0.018);
    let side = (y - 0.836 + (z - 0.930) * 0.455 + 0.026 * ((z - 1.12) / 0.2).powi(2) - 0.060 * ease(2.90, 3.40, x)) * 0.90;
    let top = smin(smooth_max(over, valley, 0.030), sail, 0.012);
    smooth_max(smooth_max(top, screen, 0.022), side, 0.034)
}
fn body(q: Vec3) -> f32 {
    let ends = (nose(q.y, q.z) - q.x).max(q.x - tail(q.y, q.z)) * 0.86;
    let shell = smooth_max(q.y - flank(q.x, q.z), (q.z - deck(q.x, q.y)) * 0.97, 0.052);
    let shell = smooth_max(shell, ends, 0.032);
    let whole = if q.z < 0.75 || q.x < 1.4 || q.x > 3.9 { shell } else { smin(shell, cabin(q.x, q.y, q.z), 0.016) };
    if q.x < 3.2 { whole } else { smooth_max(whole, -BED.hollow(q), 0.012) }
}

fn arch(q: Vec3) -> f32 {
    if q.y < 0.735 { return 0.3; }
    let hole = |a: f32| square(q.x, q.z, [a - 0.385, -0.40], [a + 0.390, 0.675], 0.360);
    hole(FORM.axle).min(hole(FORM.rear))
}
fn low(x: f32) -> f32 {
    glide(&[[0.0, 0.320], [0.45, 0.275], [0.60, 0.262], [1.30, 0.240], [3.40, 0.255], [4.35, 0.320], [4.80, 0.365], [5.25, 0.405]], x)
}
fn front(q: Vec3) -> f32 {
    if q.x > 0.8 { return 1.0; }
    (q.x - 0.150 - bow(q.y)).max(q.z - 0.7885).min((q.x - 0.380 - bow(q.y) * 0.5).max(q.z - 0.470))
}
fn gate(q: Vec3) -> f32 {
    if q.x < 4.9 { return 1.0; }
    (5.055 - q.x).max(q.y - 0.7500).max(0.6440 - q.z)
}
/// What is left of the tail round the gate: corners with the lamps, and the strip under it.
fn stern(q: Vec3) -> f32 {
    if q.x < 4.9 { return 1.0; }
    let inner = q.x < 5.085 && q.y < 0.730 && q.z > 0.600;
    if inner { return 0.2; }
    (5.090 - 0.020 * (q.y / 0.92).powi(4) - 0.060 * ease(0.74, 0.96, q.y).powi(2) - q.x).max(-gate(q)).max(q.z - 0.9080)
}
fn hood(q: Vec3) -> f32 {
    if q.z < 0.60 || q.x > 1.9 { return 1.0; }
    (q.x - 1.560 - 0.120 * (q.y / 0.74).powi(2)).max(q.y - 0.780 + 0.020 * q.x).max(0.7910 - q.z)
}
fn scuttle(q: Vec3) -> f32 {
    if q.z < 0.60 || q.x > 2.2 { return 1.0; }
    (1.560 + 0.120 * (q.y / 0.74).powi(2) - q.x).max(q.y - 0.775).max(q.x - 1.93)
}
fn door(q: Vec3) -> f32 {
    if q.y < 0.62 { return 1.0; }
    poly(q.x, q.z, &[[1.690, 0.312], [1.652, 0.55], [1.640, 0.80], [1.655, 0.915], [1.800, 0.926], [2.995, 0.942], [2.995, 0.312]], 0.010)
}
fn sill(q: Vec3) -> f32 {
    if q.y < 0.60 { return 1.0; }
    (1.660 - q.x).max(q.x - 2.995).max(q.z - 0.308)
}
fn belt(x: f32) -> f32 {
    glide(&[[1.60, 0.920], [2.40, 0.926], [2.965, 0.944], [3.20, 0.970], [3.50, 0.988]], x)
}
fn roof(q: Vec3) -> f32 {
    if q.x < 1.72 || q.x > 3.50 { return 0.3; }
    (belt(q.x) - q.z).max(q.x - 3.440)
}
fn screen(q: Vec3) -> f32 {
    if q.z < 0.90 || q.x > 2.6 || q.x < 1.5 { return 1.0; }
    poly(q.x - 0.165 * (q.y / 0.73).abs().powf(2.2), q.y, &[[1.702, -0.1], [1.702, 0.756], [2.090, 0.622], [2.090, -0.1]], 0.030)
}
fn rear(q: Vec3) -> f32 {
    if q.z < 0.955 || q.x < 2.7 || q.x > 3.4 { return 1.0; }
    poly(q.x, q.y, &[[2.910, -0.1], [2.910, 0.545], [3.215, 0.562], [3.215, -0.1]], 0.040)
}
fn glass(q: Vec3) -> f32 {
    if q.y < 0.45 || q.z < 0.8 { return 1.0; }
    poly(q.x, q.z, &[[1.950, 0.950], [2.225, 1.242], [2.280, 1.266], [2.740, 1.276], [2.815, 1.254], [2.915, 1.060], [2.945, 0.966]], 0.018)
}

fn cut() -> Cut {
    Cut {
        coupe: Coupe {
            form: FORM, front: 0.440, wall: 1.680, post: 2.995, seat: 3.160, back: 5.000, floor: 0.235, cowl: 0.892, belt: 0.945, boot: 0.500,
            pillar: [[1.950, 0.780, 0.975], [2.110, 0.700, 1.140], [2.245, 0.625, 1.260]], quarter: [[2.890, 0.625, 1.285], [3.050, 0.690, 1.165], [3.210, 0.745, 1.020]],
            rails: 0.420, track: [1.537, 1.524], tyre: TYRE, kg: 0.86, brow: 0.745, bumpers: [[0.120, 0.420, 0.480], [5.150, 0.440, 0.500]],
        },
        cell: 0.0095, wide: 1.0, arch, low, nose: front, hood, scuttle, door, sill, roof, deck: |_| 1.0, boot: |_| 1.0, tail: stern, screen, rear, glass, quarter: |_| 1.0,
        vent: None, over: Finish::Paint, cloth: (mild, 0.9), bright: true, behind: None, bed: Some(BED),
    }
}

const LAMPS: [f32; 2] = [0.500, 0.690];
/// Where the mesh of the grille stands, behind the rim of the mouth.
fn deep(y: f32) -> f32 { 0.118 + bow(y.abs()) }
fn mouth(q: Vec3) -> f32 {
    if q.x > 0.6 { return 1.0; }
    poly(q.y, q.z, &[[-0.1, 0.566], [-0.1, 0.741], [0.600, 0.741], [0.770, 0.728], [0.846, 0.656], [0.780, 0.580], [0.600, 0.566]], 0.020)
}

fn face(b: &mut Bench, nose: &Mesh) {
    let steel = mild();
    let mouth = |p: Vec3| mouth(r(p));
    b.stage = 7;
    b.sheet("nose panel", fold(nose.keep(|p| 0.4725 - p.y).drop(mouth), 0.002, 0.014).both(), Finish::Paint, 0.9, 6.0, &steel);
    b.sheet("front valance", fold(nose.keep(|p| p.y - 0.4695), 0.002, 0.012).both(), Finish::Paint, 0.9, 5.0, &steel);
    b.stage = 8;
    let rim = |z: &dyn Fn(Vec3) -> f32| rim_of(&nose.keep(z).both(), 420);
    b.sheet("grille surround", funnel(&rim(&mouth), c(0.0, 0.0, 0.682), [0.010, 0.03], Vec3::NEG_Z, 0.002, 0.060), Finish::Black, 1.2, 1.6, &plastic());
    let half = |z: f32| 0.835 - 0.75 * ((z - 0.656).abs() - 0.030).max(0.0);
    b.sheet("grille", Mesh::grid(14, 120, |s, t| { let z = 0.564 + 0.178 * s; let y = half(z) * (2.0 * t - 1.0); c(deep(y) + 0.016, y, z) }), Finish::Black, 2.0, 2.2, &plastic());
    let mut fins = Mesh::default();
    for i in 0..9 {
        let z = 0.576 + 0.0195 * i as f32;
        let row: Vec<Vec3> = (0..=80).map(|i| { let y = half(z) * (i as f32 / 40.0 - 1.0); c(deep(y), y, z) }).collect();
        fins.add(&bead(&row, 0.010, 0.0022, false));
    }
    for i in -20..=20i32 {
        let y = 0.0385 * i as f32;
        let h = (0.080f32).min(0.030 + (0.835 - y.abs()) / 0.75);
        fins.add(&bead(&[c(deep(y), y, 0.656 - h), c(deep(y), y, 0.656), c(deep(y), y, 0.656 + h)], 0.009, 0.0018, false));
    }
    let fins = fins.drop(|p| LAMPS.iter().map(|y| Vec2::new(p.x.abs() - y, p.y - 0.655).length() - 0.084).fold(f32::MAX, f32::min));
    b.rides("grille fins", fins, Finish::Black, 1.6, "grille");
    b.rides("grille trim", bead(&rim(&|p| mouth(p) - 0.003), 0.0045, 0.0060, true), Finish::Chrome, 0.8, "nose panel");
    let badge = c(deep(0.0) - 0.012, 0.0, 0.656);
    b.rides("nose medallion", turned(badge, Vec3::Z, &[[0.0, 0.040], [0.006, 0.040], [0.007, 0.0]], 60), Finish::Black, 0.2, "grille");
    b.rides("nose medallion ring", turned(badge, Vec3::Z, &[[0.004, 0.042], [0.010, 0.041], [0.011, 0.037], [0.007, 0.034]], 60), Finish::Chrome, 0.1, "grille");
    for (n, y) in ["inner headlamp", "outer headlamp"].iter().zip(LAMPS) {
        let p = c(deep(y) - 0.022, y, 0.655);
        round_lamp(b, n, p, Vec3::new(0.06, 0.0, 1.0).normalize(), 0.0710, Finish::Steel, "grille");
    }
    // one deep bar from arch to arch, a step pressed along its middle
    let mut section = round_face(0.410, 0.560, 0.078, 0.030);
    for p in &mut section { p[0] -= 0.016 * ease(0.495, 0.415, p[1]) * ease(0.0, 0.05, p[0]); }
    b.sheet("front bumper", wrap(&FORM, 0.490, 0.360, 0.0, &section, 0.30), Finish::Chrome, 2.4, 16.0, &hot());
    for (n, f, w, d) in [("turn lamp bezel ~", Finish::Chrome, [0.082f32, 0.024f32], 0.0f32), ("turn lamp ~", Finish::AmberLens, [0.074, 0.017], 0.004)] {
        let p = FORM.front(0.560, 0.372, 0.0) + Vec3::Z * (0.010 + d);
        b.rides(n, boxed(p, [w[0], w[1], 0.010], 0.006), f, 0.1, "front valance");
    }
    b.rides("front plate", boxed(c(-0.030, 0.0, 0.440), [0.152, 0.076, 0.0015], 0.001), Finish::White, 0.3, "front bumper");
    b.sheet("bumper brace", beam(&[c(0.170, -0.66, 0.480), c(0.080, 0.0, 0.480), c(0.170, 0.66, 0.480)], 0.014, 0.022), Finish::Under, 1.8, 6.0, &hot());
    b.sheet("radiator cover", Mesh::grid(20, 80, |s, t| {
        let y = 0.76 * (2.0 * t - 1.0);
        let x = 0.150 + bow(y.abs());
        let x = x + (0.452 - x) * s;
        c(x, y, 0.757 + 0.004 * s - 0.006 * ((s * 5.0).fract() - 0.5).abs())
    }), Finish::Black, 1.2, 4.0, &steel);
    for (x, y, reach, kn) in [("bumper brace", "front bumper bracket ~", 0.13, 16.0), ("front bumper", "bumper brace", 0.12, 12.0), ("front bumper", "front bumper bracket ~", 0.15, 12.0), ("grille surround", "nose panel", 0.03, 3.0), ("grille", "grille surround", 0.06, 3.0), ("nose panel", "front valance", 0.03, 5.0), ("nose panel", "front wing ~", 0.03, 6.0), ("front valance", "front wing ~", 0.03, 5.0), ("radiator cover", "radiator support", 0.05, 6.0), ("radiator cover", "nose panel", 0.07, 5.0), ("front bumper", "front valance", 0.09, 3.0)] {
        b.weld(x, y, reach, 0.05, kn);
    }
}

fn stern_parts(b: &mut Bench, k: &Cut, tail: &Mesh, all: &Mesh) {
    let steel = mild();
    // lamps in the corners, a little of each round the side
    let lamp = |p: Vec3| { let q = r(p); square(q.y, q.z, [0.768, 0.600], [1.5, 0.886], 0.008).max(5.092 - q.x) };
    b.stage = 5;
    b.sheet("tail corner ~", fold(tail.keep(|p| (0.7530 - p.x).max(0.5700 - p.y)).drop(lamp), 0.002, 0.012), Finish::Paint, 0.9, 1.6, &steel);
    b.sheet("rear valance", fold(tail.keep(|p| (p.y - 0.6420).max((p.y - 0.5670).min(p.x - 0.7505))), 0.002, 0.012).both(), Finish::Paint, 0.9, 7.0, &steel);
    b.stage = 8;
    let glow = all.keep(lamp);
    b.sheet("tail lamp housing ~", glow.clone().offset(-0.024).hem(0.002, 0.018, |_| true), Finish::Silver, 1.6, 0.9, &plastic());
    let lens = all.keep(|p| lamp(p) + 0.007).refine(0.005).map(|p| p - FORM.out(p) * (0.0016 * ((p.y * 480.0).sin() * 0.5 + 0.5)));
    b.rides("tail lamp ~", lens.offset(0.002).hem(0.002, 0.014, |_| true), Finish::RedLens, 0.4, "tail lamp housing ~");
    b.rides("tail lamp frame ~", bead(&rim_of(&all.keep(|p| lamp(p) - 0.001), 260), 0.0055, 0.0050, true), Finish::Chrome, 0.3, "tail corner ~");
    // the band across the gate
    let band = |q: Vec3| square(q.y, q.z, [-0.735, 0.690], [0.735, 0.800], 0.004).max(5.10 - q.x);
    b.stage = 9;
    b.rides("tailgate band", k.plate(all, band, 0.0008).both(), Finish::Silver, 0.5, "tailgate");
    b.rides("tailgate band frame", bead(&rim_of(&all.keep(|p| band(r(p))).both(), 520), 0.0045, 0.0055, true), Finish::Chrome, 0.8, "tailgate");
    let on = |y: f32, z: f32, o: f32| { let p = FORM.back(y.abs(), z, o); Vec3::new(y, p.y, p.z) };
    b.rides("tailgate pull", boxed(on(0.0, 0.866, 0.004), [0.070, 0.019, 0.009], 0.008).with(&boxed(on(0.0, 0.859, 0.016), [0.050, 0.008, 0.006], 0.005)), Finish::Chrome, 0.4, "tailgate");
    // bright cap along the rails and over the gate
    let rail: Vec<Vec3> = (0..=160).map(|i| { let x = 3.420 + (5.075 - 3.420) * i as f32 / 160.0; let y = 0.695 + 0.085 * ease(3.44, 3.62, x) + 0.030 * ease(3.4, 4.0, x) - 0.012 * ease(4.6, 5.1, x); FORM.top(x, y, 0.002) }).collect();
    b.stage = 5;
    b.rides("rail cap ~", bead(&rail, 0.017, 0.0040, false), Finish::Chrome, 1.0, "quarter panel ~");
    b.rides("tailgate cap", bead(&(0..=60).map(|i| { let y = 0.735 * (i as f32 / 30.0 - 1.0); let p = FORM.top(5.080, y.abs(), 0.002); Vec3::new(y, p.y, p.z) }).collect::<Vec<_>>(), 0.004, 0.013, false), Finish::Chrome, 0.7, "tailgate");
    b.stage = 8;
    let mut section = round_face(0.420, 0.582, 0.056, 0.022);
    for p in &mut section { p[0] -= 0.010 * ease(0.528, 0.540, p[1]) * ease(0.0, 0.05, p[0]); }
    b.sheet("rear bumper", wrap(&FORM, 0.500, 4.930, 0.0, &section, 0.35), Finish::Chrome, 2.4, 15.0, &hot());
    b.rides("rear plate", boxed(c(5.240, 0.0, 0.492), [0.152, 0.070, 0.0015], 0.001), Finish::White, 0.3, "rear bumper");
    b.weld("rear bumper", "rear bumper bracket ~", 0.15, 0.05, 16.0);
    for (x, y, reach, kn) in [("tail corner ~", "quarter panel ~", 0.04, 7.0), ("rear valance", "quarter panel ~", 0.04, 7.0), ("tail corner ~", "rear valance", 0.03, 6.0), ("rear valance", "bed floor", 0.16, 7.0), ("rear valance", "lower back", 0.20, 6.0), ("tail lamp housing ~", "tail corner ~", 0.05, 3.0), ("rear bumper", "rear valance", 0.09, 4.0)] {
        b.weld(x, y, reach, 0.05, kn);
    }
}

fn trim(b: &mut Bench, k: &Cut, all: &Mesh) {
    k.lips(b, Finish::Chrome);
    b.stage = 9;
    // the black of the hood stops at the ridges' outer feet
    b.rides("hood black", k.plate(all, |q| (q.y - 0.470 + 0.05 * q.x).max(hood(q) + 0.004), 0.0006).both(), Finish::Second, 0.1, "hood");
    let slot = |q: Vec3| square(q.x, q.y, [1.160, -0.290], [1.250, 0.290], 0.012).max(0.8 - q.z);
    b.rides("scoop mouth", k.plate(all, slot, 0.0040).both(), Finish::Black, 0.3, "hood");
    let mut slats = Mesh::default();
    for i in 0..4 {
        let x = 1.176 + 0.020 * i as f32;
        slats.add(&bead(&(0..=40).map(|j| { let y = 0.285 * (j as f32 / 20.0 - 1.0); let p = FORM.top(x, y.abs(), 0.009); Vec3::new(y, p.y, p.z) }).collect::<Vec<_>>(), 0.0045, 0.0035, false));
    }
    b.rides("scoop slats", slats, Finish::Silver, 0.2, "hood");
    let pin = FORM.top(0.300, 0.560, 0.0);
    b.rides("hood pin ~", turned(pin, Vec3::Y, &[[0.0, 0.030], [0.003, 0.029], [0.004, 0.010], [0.022, 0.007], [0.024, 0.0]], 32), Finish::Chrome, 0.1, "hood");
    // the bright band: from the nose, broken by the wheel, narrowing down the door
    for (n, a, z, on, stage) in [("nose", 0.300f32, 0.560f32, "front wing ~", 7), ("wing", 1.345, 1.650, "front wing ~", 7), ("door", 1.672, 2.780, "front door ~", 6)] {
        b.stage = stage;
        let band = move |q: Vec3, grow: f32| {
            if q.y < 0.7 { return 1.0; }
            let mid = 0.655 + 0.020 * (q.x - 0.3);
            let half = 0.066 - 0.012 * (q.x - 0.3).max(0.0);
            ((q.z - mid).abs() - half - grow).max(a - q.x).max(q.x - z).max(if n == "nose" { arch(q) * -1.0 + 0.030 } else { -1.0 })
        };
        b.rides(&format!("{n} band edge ~"), k.plate(all, |q| band(q, 0.005), 0.0006), Finish::Second, 0.05, on);
        b.rides(&format!("{n} band ~"), k.plate(all, |q| band(q, -0.004), 0.0012), Finish::Silver, 0.05, on);
    }
    b.stage = 6;
    k.handle(b, 2.850, 0.842);
    k.mirror(b, 2.020, 0.940, Finish::Chrome, true);
    let chip = |x: f32, z: f32, w: f32, h: f32, off: f32| k.plate(all, move |q| square(q.x, q.z, [x - w, z - h], [x + w, z + h], 0.004).max(0.7 - q.y), off);
    b.stage = 7;
    b.rides("side marker frame ~", chip(0.470, 0.655, 0.046, 0.028, 0.003), Finish::Chrome, 0.1, "front wing ~");
    b.rides("side marker ~", chip(0.470, 0.655, 0.039, 0.021, 0.006), Finish::Amber, 0.1, "front wing ~");
    b.stage = 5;
    b.rides("rear side marker frame ~", chip(4.870, 0.640, 0.052, 0.026, 0.003), Finish::Chrome, 0.1, "quarter panel ~");
    b.rides("rear side marker ~", chip(4.870, 0.640, 0.045, 0.019, 0.006), Finish::Red, 0.1, "quarter panel ~");
    b.rides("fuel cap", turned(FORM.side(4.520, 0.800, 0.0), Vec3::new(1.0, 0.16, 0.0).normalize(), &[[0.0, 0.054], [0.006, 0.054], [0.010, 0.050], [0.007, 0.042], [0.010, 0.030], [0.018, 0.008], [0.018, 0.0]], 56), Finish::Chrome, 0.3, "quarter panel left");
    let mut vents = Mesh::default();
    for i in 0..30 {
        let y = 0.05 + 0.019 * i as f32;
        let x = 1.602 + 0.120 * (y / 0.74).powi(2);
        vents.add(&beam(&[FORM.top(x, y, 0.0005), FORM.top(x + 0.045, y, 0.0005)], 0.0040, 0.0008));
    }
    b.rides("scuttle vents ~", vents, Finish::Black, 0.1, "scuttle panel");
    wipers(b, &[[[0.42, 0.025], [-0.10, 0.075]], [[-0.16, 0.025], [-0.62, 0.105]]], |y, h| {
        let p = FORM.top(1.660 + 0.165 * (y / 0.73f32).abs().powf(2.2) + 0.76 * h, y.abs(), 0.010);
        Vec3::new(y, p.y, p.z)
    }, "scuttle panel");
}

fn wheels(b: &mut Bench) {
    let face = Curve::new(&[[0.018, 0.0], [0.018, 0.0360], [0.026, 0.0440], [0.046, 0.0560], [0.060, 0.0780], [0.062, 0.1050], [0.054, 0.1300], [0.042, 0.1480], [0.034, 0.1610]]);
    let grow = TYRE.bead / 0.1812;
    b.stage = 10;
    for (axle, x, track) in [("front", FORM.axle, 1.537f32), ("rear", FORM.rear, 1.524)] {
        let (star, nuts) = cast_wheel(5, [0.0265, 0.0230], &face, grow);
        let ring = Mesh::lathe(&[[0.0930, 0.1950 * grow], [0.0970, 0.1915 * grow], [0.0900, 0.1850 * grow], [0.0780, 0.1790 * grow], [0.0600, 0.1700 * grow], [0.0480, 0.1610 * grow]].map(Vec2::from), 140);
        let hub = c(x, track * 0.5, TYRE.hub);
        let lump = if axle == "front" { "front ~ corner" } else { "rear axle" };
        shoe(b, axle, lump, hub, TYRE, (star, Finish::Silver), vec![("trim ring", ring, Finish::Chrome), ("nuts", nuts, Finish::Chrome)], [10.5, 9.0]);
        b.inner(&format!("{axle} tyre line ~"), TYRE.band(0.2550, 0.2600).moved(hub), Finish::White, 0.02, lump);
    }
}

fn cabin_parts(b: &mut Bench, k: &Cut) {
    let axis = Vec3::new(0.0, 0.42, -0.90).normalize();
    k.furnish(b, &Cabin {
        seat: [2.190, 0.370, 0.500],
        bucket: Bucket { front: Vec3::ZERO, wide: 0.262, tall: 0.520, lean: 0.180, sewn: Sewn::Across, rest: Rest::OnPosts, hug: 0.026, kg: 17.0 },
        back: [2.960, 0.500],
        dash: &[[1.805, 0.915], [1.870, 0.936], [1.950, 0.943], [1.995, 0.934], [2.010, 0.912], [1.990, 0.892], [1.975, 0.868], [1.955, 0.772], [1.955, 0.742], [1.978, 0.722], [1.978, 0.692], [1.930, 0.640], [1.850, 0.600]],
        dash_wide: 0.690, dash_finish: Finish::Leather,
        helm: Helm { at: c(2.110, 0.370, 0.835), axis, r: 0.195, grip: 0.0130, spokes: &[1.25, -1.25], broad: 0.040, slot: false, flat: 0.0, rim: Finish::Leather, arms: Finish::Steel, pad: 0.036 },
        pedals: 2,
    });
    // round dials sunk in a black panel, two large and two small, and the radio beside them
    let on = |y: f32, z: f32, d: f32| c(1.975 - (0.868 - z) * 0.21 + 0.035 * (y / 0.69f32).powi(4) + d, y, z);
    let panel = |y0: f32, y1: f32| Mesh::grid(10, 60, |s, t| on(y0 + (y1 - y0) * t, 0.778 + 0.094 * s, 0.010)).hem(0.002, 0.012, |_| true);
    b.rides("instrument panel", panel(-0.060, 0.625), Finish::Black, 0.9, "dash");
    let mut edge = (0..=50).map(|i| on(-0.060 + 0.685 * i as f32 / 50.0, 0.778, 0.013)).collect::<Vec<_>>();
    edge.extend((0..=50).map(|i| on(0.625 - 0.685 * i as f32 / 50.0, 0.872, 0.013)));
    b.rides("instrument panel frame", bead(&edge, 0.0025, 0.0025, true), Finish::Chrome, 0.2, "dash");
    b.rides("glove box lid", panel(-0.600, -0.110), Finish::Leather, 1.2, "dash");
    b.rides("glove box catch", turned(on(-0.355, 0.852, 0.012), Vec3::NEG_Z, &[[0.0, 0.014], [0.008, 0.012], [0.010, 0.0]], 28), Finish::Chrome, 0.1, "dash");
    // one long strip of speed over three small windows
    b.rides("speed strip", boxed(on(0.370, 0.845, 0.016), [0.215, 0.018, 0.004], 0.004), Finish::Dial, 0.4, "dash");
    let mut marks = Mesh::default();
    for i in 0..25 {
        let h = if i % 2 == 0 { 0.0060 } else { 0.0032 };
        marks.add(&boxed(on(0.555 - 0.0155 * i as f32, 0.849, 0.0210), [0.0008, h, 0.0004], 0.0002));
    }
    b.rides("speed marks", marks, Finish::White, 0.02, "dash");
    b.rides("speed needle", boxed(on(0.548, 0.843, 0.0215), [0.0014, 0.013, 0.0005], 0.0003), Finish::Red, 0.02, "dash");
    let mut rims = Mesh::default();
    for y in [0.515f32, 0.370, 0.225] {
        b.rides(&format!("small window {}", (y * 100.0) as i32), boxed(on(y, 0.801, 0.015), [0.062, 0.015, 0.004], 0.003), Finish::Dial, 0.2, "dash");
        rims.add(&bead(&[on(y - 0.064, 0.784, 0.020), on(y + 0.064, 0.784, 0.020), on(y + 0.064, 0.818, 0.020), on(y - 0.064, 0.818, 0.020)], 0.0018, 0.0018, true));
    }
    b.rides("window frames", rims, Finish::Chrome, 0.1, "dash");
    b.rides("radio", boxed(on(0.090, 0.845, 0.012), [0.085, 0.020, 0.006], 0.003), Finish::Dial, 1.2, "dash");
    b.rides("heater panel", boxed(on(0.090, 0.798, 0.012), [0.085, 0.015, 0.005], 0.003), Finish::Steel, 0.4, "dash");
    let mut knobs = Mesh::default();
    for (y, z) in [(-0.010f32, 0.845f32), (0.190, 0.845), (0.060, 0.798), (0.120, 0.798), (0.602, 0.845), (0.602, 0.800)] {
        knobs.add(&turned(on(y, z, 0.012), Vec3::NEG_Z, &[[0.0, 0.010], [0.014, 0.0085], [0.016, 0.0]], 24));
    }
    b.rides("knobs", knobs, Finish::Chrome, 0.2, "dash");
    k.console(b, &[[1.970, 0.500], [2.030, 0.525], [2.130, 0.520], [2.370, 0.500], [2.600, 0.500], [2.780, 0.510], [2.800, 0.470]], 0.092, 2.250, Finish::Black);
    // carpeted shelf and spare wheel cover behind the seats
    let fl = k.coupe.floor;
    b.rides("cab back trim", Mesh::grid(30, 60, |s, t| c(3.135 + 0.075 * s, 0.600 * (2.0 * t - 1.0), fl + 0.300 + (0.885 - fl - 0.300) * s)), Finish::Carpet, 3.0, "rear seat wall");
}

fn make() -> (Vec<Piece>, Vec<Fix>) {
    let mut b = Bench::default();
    let k = cut();
    k.coupe.build(&mut b);
    k.coupe.open_back(&mut b, &BED);
    k.coupe.stiffen(&mut b, 1.8);
    k.coupe.works(&mut b, 0.090, 1.0, |n, f| match n { "rocker cover left" | "rocker cover right" | "engine block" => Finish::Paint, "air cleaner" => Finish::Chrome, _ => f }, true);
    wheels(&mut b);
    let s = k.dress(&mut b);
    face(&mut b, &s.nose);
    stern_parts(&mut b, &k, &s.tail, &s.all);
    trim(&mut b, &k, &s.all);
    cabin_parts(&mut b, &k);
    k.hang(&mut b);
    k.coupe.firm_doors(&mut b, "front door ~", ("hinge post ~", k.coupe.wall + 0.215), ("lock post ~", k.coupe.post - 0.005));
    b.done()
}
