// SPDX-License-Identifier: MPL-2.0
//! Madras: half coupé, half pickup, of 1970. Twin round lamps, a split black grille, a dome in
//! the hood with two broad bands, a black grained roof whose sides run back past the window onto
//! the rails of a long ribbed bed, and a tailgate with a bright-edged band between the lamps.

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
    name: "madras",
    trim: Trim { paint: [0.150, 0.330, 0.200], second: [0.014, 0.014, 0.015], metal: 0.55, seats: [0.022, 0.022, 0.024], carpet: [0.020, 0.020, 0.022] },
    weighs: 1650.0,
    drives: Drives { low: false, top_speed: 54.0, to_sixty: 8.2, grip: 0.78, front_drive: 0.0, redline_rpm: 5200.0, drag_area: 1.05, spring: 29_000.0 },
    make,
};

const FORM: Form = Form { skin: body, axle: 0.955, rear: 3.901, tail: 5.253 };
const TYRE: Tyre = Tyre { r: 0.338, wide: 0.200, bead: 0.1830, hub: 0.328, blocks: false };
const BED: Bed = Bed { from: 3.330, to: 5.095, half: [0.588, 0.690], floor: 0.630, gate, wheel: [3.901, 0.415] };

fn c(x: f32, y: f32, z: f32) -> Vec3 { FORM.c(x, y, z) }
fn r(p: Vec3) -> Vec3 { FORM.r(p) }

fn bow(y: f32) -> f32 { 0.030 * (y / 0.93).powi(2) + 0.110 * ease(0.70, 0.97, y).powi(2) }
fn nose(y: f32, z: f32) -> f32 {
    glide(&[[0.24, 0.400], [0.30, 0.280], [0.36, 0.180], [0.42, 0.125], [0.50, 0.095], [0.585, 0.072], [0.62, 0.058], [0.72, 0.048], [0.765, 0.055], [0.790, 0.078], [0.812, 0.125], [0.84, 0.21]], z) + bow(y)
}
fn tail(y: f32, z: f32) -> f32 {
    glide(&[[0.34, 5.02], [0.42, 5.120], [0.50, 5.165], [0.58, 5.190], [0.64, 5.200], [0.78, 5.192], [0.90, 5.165], [0.945, 5.150], [0.975, 5.125], [1.00, 5.07]], z) - 0.020 * (y / 0.92).powi(4) - 0.060 * ease(0.74, 0.96, y).powi(2)
}
/// The edge along the top of the side, nose to tail: it lifts over the rear wheels.
fn shoulder(x: f32) -> f32 {
    glide(&[[0.05, 0.772], [0.15, 0.794], [0.40, 0.826], [0.80, 0.862], [1.20, 0.888], [1.70, 0.912], [2.20, 0.924], [2.70, 0.934], [3.00, 0.948], [3.30, 0.975], [3.60, 1.000], [4.00, 1.010], [4.40, 1.004], [4.90, 0.984], [5.25, 0.966]], x)
}
fn deck(x: f32, y: f32) -> f32 {
    // a dome that grows toward the screen, with a shallow valley at each side of it
    let dome = 0.030 * ease(0.50, 0.40, y) * ease(0.35, 1.15, x) * ease(1.66, 1.56, x);
    let crown = 0.022 * ease(0.86, 0.20, y) * ease(1.85, 1.55, x);
    shoulder(x) + dome + crown
}
fn flank(x: f32, z: f32) -> f32 {
    let plan = glide(&[[0.0, 0.900], [0.30, 0.922], [0.60, 0.936], [0.95, 0.942], [1.40, 0.934], [1.90, 0.918], [2.40, 0.913], [2.90, 0.923], [3.40, 0.941], [3.85, 0.948], [4.40, 0.940], [4.90, 0.918], [5.25, 0.890]], x);
    let fall = glide(&[[0.16, -0.120], [0.24, -0.078], [0.32, -0.044], [0.42, -0.018], [0.56, 0.0], [0.68, 0.000], [0.77, -0.014], [0.85, -0.038], [0.92, -0.070], [1.00, -0.118], [1.08, -0.140]], z);
    // wings swell over the wheels, a soft waist between
    let lip = |a: f32| { let d = Vec2::new(x - a, z - 0.30).length(); 0.018 * ease(0.62, 0.40, d) };
    plan + fall + lip(FORM.axle).max(lip(FORM.rear))
}
fn roof_line(x: f32) -> f32 {
    glide(&[[1.90, 1.235], [2.05, 1.305], [2.25, 1.352], [2.50, 1.377], [2.72, 1.382], [2.90, 1.370], [3.02, 1.338], [3.14, 1.268], [3.28, 1.165], [3.42, 1.055], [3.55, 0.950], [3.7, 0.83]], x)
}
fn cabin(x: f32, y: f32, z: f32) -> f32 {
    let k = (y / 0.73).abs();
    let screen = (z - 0.920 - (x - 1.665 - 0.165 * k.powf(2.2)) * 0.850) * 0.762;
    let over = (z - roof_line(x) + 0.026 * k.powi(3)) * 0.88;
    // the window stands in a valley between the sides of the roof
    let valley = (z - 1.345 + (x - 2.835 - 0.020 * k.powi(2)) * 0.880) * 0.751;
    let sail = smooth_max(over, 0.600 - y, 0.018);
    let side = (y - 0.836 + (z - 0.930) * 0.455 + 0.026 * ((z - 1.12) / 0.2).powi(2) - 0.050 * ease(2.95, 3.45, x)) * 0.90;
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
    (q.x - 0.135 - bow(q.y)).max(q.z - 0.7885).min((q.x - 0.380 - bow(q.y) * 0.5).max(q.z - 0.470))
}
fn gate(q: Vec3) -> f32 {
    if q.x < 4.9 { return 1.0; }
    (5.084 - q.x).max(q.y - 0.7360).max(0.6440 - q.z)
}
/// What is left of the tail round the gate: corners with the lamps, and the strip under it.
fn stern(q: Vec3) -> f32 {
    if q.x < 4.9 { return 1.0; }
    let inner = q.x < 5.110 && q.y < 0.715 && q.z > 0.600;
    if inner { return 0.2; }
    (5.128 - 0.020 * (q.y / 0.92).powi(4) - 0.060 * ease(0.74, 0.96, q.y).powi(2) - q.x).max(-gate(q)).max(q.z - 0.8620)
}
fn hood(q: Vec3) -> f32 {
    if q.z < 0.60 || q.x > 1.9 { return 1.0; }
    (q.x - 1.560 - 0.120 * (q.y / 0.74).powi(2)).max(q.y - 0.800 + 0.030 * q.x).max(0.7910 - q.z)
}
fn scuttle(q: Vec3) -> f32 {
    if q.z < 0.60 || q.x > 2.2 { return 1.0; }
    (1.560 + 0.120 * (q.y / 0.74).powi(2) - q.x).max(q.y - 0.775).max(q.x - 1.93)
}
fn door(q: Vec3) -> f32 {
    if q.y < 0.62 { return 1.0; }
    poly(q.x, q.z, &[[1.690, 0.312], [1.652, 0.55], [1.640, 0.80], [1.655, 0.915], [1.800, 0.926], [2.965, 0.956], [2.965, 0.312]], 0.010)
}
fn sill(q: Vec3) -> f32 {
    if q.y < 0.60 { return 1.0; }
    (1.660 - q.x).max(q.x - 2.965).max(q.z - 0.308)
}
fn belt(x: f32) -> f32 {
    glide(&[[1.60, 0.925], [2.965, 0.958], [3.25, 0.974], [3.60, 0.996]], x)
}
fn roof(q: Vec3) -> f32 {
    if q.x < 1.72 || q.x > 3.56 { return 0.3; }
    (belt(q.x) - q.z).max(q.x - 3.500)
}
fn screen(q: Vec3) -> f32 {
    if q.z < 0.90 || q.x > 2.6 || q.x < 1.5 { return 1.0; }
    poly(q.x - 0.165 * (q.y / 0.73).abs().powf(2.2), q.y, &[[1.702, -0.1], [1.702, 0.756], [2.090, 0.622], [2.090, -0.1]], 0.030)
}
fn rear(q: Vec3) -> f32 {
    if q.z < 0.96 || q.x < 2.7 || q.x > 3.4 { return 1.0; }
    poly(q.x, q.y, &[[2.910, -0.1], [2.910, 0.545], [3.215, 0.562], [3.215, -0.1]], 0.040)
}
fn glass(q: Vec3) -> f32 {
    if q.y < 0.45 || q.z < 0.8 { return 1.0; }
    poly(q.x, q.z, &[[1.965, 0.958], [2.250, 1.270], [2.300, 1.292], [2.770, 1.300], [2.835, 1.280], [2.905, 0.976]], 0.014)
}

fn cut() -> Cut {
    Cut {
        coupe: Coupe {
            form: FORM, front: 0.440, wall: 1.680, post: 2.965, seat: 3.160, back: 5.030, floor: 0.235, cowl: 0.892, belt: 0.945, boot: 0.500,
            pillar: [[1.950, 0.780, 0.975], [2.110, 0.700, 1.140], [2.245, 0.625, 1.285]], quarter: [[2.910, 0.625, 1.310], [3.090, 0.700, 1.170], [3.270, 0.750, 1.020]],
            rails: 0.420, track: [1.516, 1.504], tyre: TYRE, kg: 0.86, brow: 0.745, bumpers: [[0.120, 0.420, 0.480], [5.180, 0.440, 0.500]],
        },
        cell: 0.0095, wide: 1.0, arch, low, nose: front, hood, scuttle, door, sill, roof, deck: |_| 1.0, boot: |_| 1.0, tail: stern, screen, rear, glass, quarter: |_| 1.0,
        vent: Some([[2.170, 0.966], [2.262, 1.286]]), over: Finish::Second, cloth: (mild, 0.9), bright: true, behind: None, bed: Some(BED),
    }
}

const LAMPS: [[f32; 2]; 2] = [[0.598, 0.678], [0.802, 0.678]];

fn face(b: &mut Bench, nose: &Mesh) {
    let steel = mild();
    let mouth = |p: Vec3| { let q = r(p); square(q.y, q.z, [-0.478, 0.590], [0.478, 0.774], 0.010) };
    let hole = |p: Vec3| { let q = r(p); LAMPS.iter().map(|l| square(q.y, q.z, [l[0] - 0.093, l[1] - 0.086], [l[0] + 0.093, l[1] + 0.086], 0.080)).fold(f32::MAX, f32::min) };
    b.stage = 7;
    b.sheet("nose panel", fold(nose.keep(|p| 0.4725 - p.y).drop(mouth).drop(hole), 0.002, 0.014).both(), Finish::Paint, 0.9, 6.0, &steel);
    b.sheet("front valance", fold(nose.keep(|p| p.y - 0.4695), 0.002, 0.012).both(), Finish::Paint, 0.9, 5.0, &steel);
    b.stage = 8;
    let rim = |z: &dyn Fn(Vec3) -> f32| rim_of(&nose.keep(z).both(), 420);
    b.sheet("grille surround", funnel(&rim(&mouth), c(0.0, 0.0, 0.682), [0.010, 0.03], Vec3::NEG_Z, 0.002, 0.060), Finish::Black, 1.2, 1.6, &plastic());
    let deep = |y: f32| 0.092 + bow(y.abs());
    b.sheet("grille", Mesh::grid(14, 80, |s, t| { let y = 0.470 * (2.0 * t - 1.0); c(deep(y) + 0.014, y, 0.595 + 0.175 * s) }), Finish::Black, 2.0, 1.8, &plastic());
    let row = |z: f32, d: f32, w: f32| (0..=40).map(|i| { let y = w * (i as f32 / 20.0 - 1.0); c(deep(y) + d, y, z) }).collect::<Vec<_>>();
    let mut fins = Mesh::default();
    for i in 0..5 {
        for z in [0.6035f32, 0.699] {
            fins.add(&bead(&row(z + 0.0155 * i as f32, 0.0, 0.468), 0.012, 0.0024, false));
        }
    }
    b.rides("grille fins", fins, Finish::Black, 1.2, "grille");
    b.rides("grille bar", bead(&row(0.6825, -0.012, 0.468), 0.012, 0.0095, false), Finish::Paint, 0.5, "grille");
    let mut trims = bead(&row(0.6945, -0.012, 0.466), 0.004, 0.0024, false);
    trims.add(&bead(&row(0.6705, -0.012, 0.466), 0.004, 0.0024, false));
    trims.add(&bead(&rim(&|p| mouth(p) - 0.002), 0.0040, 0.0035, true));
    b.rides("grille trims", trims, Finish::Chrome, 0.8, "nose panel");
    for (n, l) in ["inner headlamp", "outer headlamp"].iter().zip(LAMPS) {
        let p = FORM.front(l[0], l[1], -0.016);
        round_lamp(b, n, p, if l[0] > 0.7 { Vec3::new(0.30, 0.0, 1.0).normalize() } else { Vec3::Z }, 0.0725, Finish::Chrome, "nose panel");
        let edge = rim_of(&nose.keep(|p| { let q = r(p); square(q.y, q.z, [l[0] - 0.094, l[1] - 0.087], [l[0] + 0.094, l[1] + 0.087], 0.080) }), 160);
        b.rides(&format!("{n} bezel ~"), funnel(&edge, p, [0.0, 0.18], Vec3::NEG_Z, 0.0, 0.022), Finish::Silver, 0.2, "nose panel");
        b.rides(&format!("{n} trim ~"), bead(&edge, 0.0040, 0.0040, true), Finish::Chrome, 0.1, "nose panel");
    }
    // one deep bar from arch to arch, a step pressed along its middle
    let mut section = round_face(0.392, 0.578, 0.072, 0.022);
    for p in &mut section { p[0] -= 0.008 * ease(0.030, 0.0, (p[1] - 0.505).abs()) * ease(0.0, 0.05, p[0]); }
    b.sheet("front bumper", wrap(&FORM, 0.500, 0.455, 0.0, &section, 0.30), Finish::Chrome, 2.4, 16.0, &hot());
    for (n, f, r0, d) in [("turn lamp bezel ~", Finish::Chrome, 0.044f32, 0.0f32), ("turn lamp ~", Finish::AmberLens, 0.036, 0.004)] {
        let p = FORM.front(0.665, 0.455, 0.0) + Vec3::Z * (0.096 + d);
        b.rides(n, turned(p, Vec3::new(0.05, -0.05, 1.0).normalize(), &[[0.0, r0], [0.004, r0], [0.007, r0 * 0.90], [0.009, r0 * 0.5], [0.0095, 0.0]], 40), f, 0.1, "front bumper");
    }
    b.rides("front plate", boxed(c(-0.026, 0.0, 0.470), [0.152, 0.076, 0.0015], 0.001), Finish::White, 0.3, "front bumper");
    b.sheet("bumper brace", beam(&[c(0.170, -0.66, 0.480), c(0.080, 0.0, 0.480), c(0.170, 0.66, 0.480)], 0.014, 0.022), Finish::Under, 1.8, 6.0, &hot());
    b.sheet("radiator cover", Mesh::grid(20, 80, |s, t| {
        let y = 0.76 * (2.0 * t - 1.0);
        let x = 0.128 + bow(y.abs());
        let x = x + (0.452 - x) * s;
        c(x, y, 0.752 + 0.004 * s - 0.006 * ((s * 5.0).fract() - 0.5).abs())
    }), Finish::Black, 1.2, 4.0, &steel);
    for (x, y, reach, kn) in [("bumper brace", "front bumper bracket ~", 0.13, 16.0), ("front bumper", "bumper brace", 0.12, 12.0), ("front bumper", "front bumper bracket ~", 0.15, 12.0), ("grille surround", "nose panel", 0.03, 3.0), ("grille", "grille surround", 0.06, 3.0), ("nose panel", "front valance", 0.03, 5.0), ("nose panel", "front wing ~", 0.03, 6.0), ("front valance", "front wing ~", 0.03, 5.0), ("radiator cover", "radiator support", 0.05, 6.0), ("radiator cover", "nose panel", 0.07, 5.0), ("front bumper", "front valance", 0.09, 3.0)] {
        b.weld(x, y, reach, 0.05, kn);
    }
}

fn stern_parts(b: &mut Bench, k: &Cut, tail: &Mesh, all: &Mesh) {
    let steel = mild();
    // lamps in the corners, a little of each round the side
    let lamp = |p: Vec3| { let q = r(p); square(q.y, q.z, [0.752, 0.612], [1.5, 0.806], 0.006).max(5.092 - q.x) };
    b.stage = 5;
    b.sheet("tail corner ~", fold(tail.keep(|p| (0.7390 - p.x).max(0.5700 - p.y)).drop(lamp), 0.002, 0.012), Finish::Paint, 0.9, 1.6, &steel);
    b.sheet("rear valance", fold(tail.keep(|p| (p.y - 0.6420).max((p.y - 0.5670).min(p.x - 0.7365))), 0.002, 0.012).both(), Finish::Paint, 0.9, 7.0, &steel);
    b.stage = 8;
    let glow = all.keep(lamp);
    b.sheet("tail lamp housing ~", glow.clone().offset(-0.024).hem(0.002, 0.018, |_| true), Finish::Silver, 1.6, 0.9, &plastic());
    let lens = all.keep(|p| lamp(p) + 0.007).refine(0.005).map(|p| p - FORM.out(p) * (0.0016 * ((p.y * 480.0).sin() * 0.5 + 0.5)));
    b.rides("tail lamp ~", lens.offset(0.002).hem(0.002, 0.014, |_| true), Finish::RedLens, 0.4, "tail lamp housing ~");
    b.rides("tail lamp frame ~", bead(&rim_of(&all.keep(|p| lamp(p) - 0.001), 260), 0.0055, 0.0050, true), Finish::Chrome, 0.3, "tail corner ~");
    // the band across the gate
    let band = |q: Vec3| square(q.y, q.z, [-0.722, 0.660], [0.722, 0.800], 0.006).max(5.12 - q.x);
    b.stage = 9;
    b.rides("tailgate band", k.plate(all, band, 0.0008).both(), Finish::Second, 0.5, "tailgate");
    b.rides("tailgate band frame", bead(&rim_of(&all.keep(|p| band(r(p))).both(), 520), 0.0045, 0.0055, true), Finish::Chrome, 0.8, "tailgate");
    let on = |y: f32, z: f32, o: f32| { let p = FORM.back(y.abs(), z, o); Vec3::new(y, p.y, p.z) };
    b.rides("reversing lamp frame ~", boxed(on(0.545, 0.728, 0.003), [0.082, 0.036, 0.006], 0.004), Finish::Chrome, 0.1, "tailgate");
    b.rides("reversing lamp ~", boxed(on(0.545, 0.728, 0.007), [0.073, 0.027, 0.006], 0.004), Finish::White, 0.2, "tailgate");
    b.rides("tailgate pull", boxed(on(0.0, 0.880, 0.004), [0.070, 0.019, 0.009], 0.008).with(&boxed(on(0.0, 0.873, 0.016), [0.050, 0.008, 0.006], 0.005)), Finish::Chrome, 0.4, "tailgate");
    // bright cap along the rails and over the gate
    let rail: Vec<Vec3> = (0..=160).map(|i| { let x = 3.460 + (5.105 - 3.460) * i as f32 / 160.0; let y = 0.695 + 0.085 * ease(3.44, 3.62, x) + 0.030 * ease(3.4, 4.0, x) - 0.012 * ease(4.6, 5.1, x); FORM.top(x, y, 0.002) }).collect();
    b.stage = 5;
    b.rides("rail cap ~", bead(&rail, 0.017, 0.0040, false), Finish::Chrome, 1.0, "quarter panel ~");
    b.rides("tailgate cap", bead(&(0..=60).map(|i| { let y = 0.715 * (i as f32 / 30.0 - 1.0); let p = FORM.top(5.112, y.abs(), 0.002); Vec3::new(y, p.y, p.z) }).collect::<Vec<_>>(), 0.004, 0.013, false), Finish::Chrome, 0.7, "tailgate");
    b.stage = 8;
    let mut section = round_face(0.420, 0.582, 0.056, 0.022);
    for p in &mut section { p[0] -= 0.010 * ease(0.528, 0.540, p[1]) * ease(0.0, 0.05, p[0]); }
    b.sheet("rear bumper", wrap(&FORM, 0.500, 4.930, 0.0, &section, 0.35), Finish::Chrome, 2.4, 15.0, &hot());
    b.rides("rear plate", boxed(c(5.252, 0.0, 0.492), [0.152, 0.070, 0.0015], 0.001), Finish::White, 0.3, "rear bumper");
    b.weld("rear bumper", "rear bumper bracket ~", 0.15, 0.05, 16.0);
    for (x, y, reach, kn) in [("tail corner ~", "quarter panel ~", 0.04, 7.0), ("rear valance", "quarter panel ~", 0.04, 7.0), ("tail corner ~", "rear valance", 0.03, 6.0), ("rear valance", "bed floor", 0.12, 7.0), ("rear valance", "lower back", 0.20, 6.0), ("tail lamp housing ~", "tail corner ~", 0.05, 3.0), ("rear bumper", "rear valance", 0.09, 4.0)] {
        b.weld(x, y, reach, 0.05, kn);
    }
}

fn trim(b: &mut Bench, k: &Cut, all: &Mesh) {
    k.lips(b, Finish::Chrome);
    // two broad bands over the dome
    b.stage = 9;
    let stripe = |q: Vec3| (0.105 - q.y).max(q.y - 0.355);
    b.rides("hood band ~", k.plate(all, |q| stripe(q).max(hood(q) + 0.006).max(0.255 - q.x), 0.0006), Finish::Second, 0.1, "hood");
    let pin = FORM.top(0.300, 0.610, 0.0);
    b.rides("hood pin ~", turned(pin, Vec3::Y, &[[0.0, 0.030], [0.003, 0.029], [0.004, 0.010], [0.022, 0.007], [0.024, 0.0]], 32), Finish::Chrome, 0.1, "hood");
    // where grained cloth meets paint
    b.stage = 5;
    let seam: Vec<Vec3> = k.along(&[[2.990, 0.966], [3.250, 0.980], [3.440, 0.992]], 0.002);
    b.rides("roof seam strip ~", bead(&seam, 0.005, 0.0055, false), Finish::Chrome, 0.3, "quarter panel ~");
    for (n, a, z, on, stage, h) in [("wing", 1.375f32, 1.650f32, "front wing ~", 7, 0.0f32), ("front door", 1.680, 2.955, "front door ~", 6, 0.0), ("quarter", 2.976, 3.480, "quarter panel ~", 5, 0.0), ("tail", 4.320, 5.080, "quarter panel ~", 5, 0.055)] {
        b.stage = stage;
        b.rides(&format!("{n} strip ~"), k.plate(all, |q| ((q.z - 0.400 - h).abs() - 0.0095).max(a - q.x).max(q.x - z).max(0.7 - q.y), 0.005), Finish::Chrome, 0.4, on);
    }
    b.stage = 6;
    k.handle(b, 2.820, 0.838);
    k.mirror(b, 2.020, 0.946, Finish::Chrome, true);
    let chip = |x: f32, z: f32, w: f32, h: f32, off: f32| k.plate(all, move |q| square(q.x, q.z, [x - w, z - h], [x + w, z + h], 0.004).max(0.7 - q.y), off);
    b.stage = 7;
    for z in [0.428f32, 0.456] {
        let n = if z < 0.44 { "lower" } else { "upper" };
        b.rides(&format!("{n} side marker ~"), chip(0.510, z, 0.046, 0.0095, 0.004), Finish::Amber, 0.1, "front wing ~");
    }
    b.rides("rear side marker ~", chip(4.980, 0.545, 0.046, 0.013, 0.004), Finish::Red, 0.1, "quarter panel ~");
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
    for (axle, x, track) in [("front", FORM.axle, 1.516f32), ("rear", FORM.rear, 1.504)] {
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
        helm: Helm { at: c(2.110, 0.370, 0.835), axis, r: 0.195, grip: 0.0130, spokes: &[0.0, 2.094, -2.094], broad: 0.024, slot: true, flat: 0.0, rim: Finish::Wood, arms: Finish::Steel, pad: 0.036 },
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
    let dial = |y: f32, z: f32, r: f32, reads: f32| Dial { at: on(y, z, 0.018), r, reads };
    dials(b, "dials", &[dial(0.452, 0.825, 0.046, 0.05), dial(0.345, 0.825, 0.046, 0.10), dial(0.555, 0.838, 0.028, 0.55), dial(0.242, 0.838, 0.032, 0.40)], Vec3::new(0.0, 0.21, -0.98).normalize(), Finish::Steel, 0.012, "dash");
    b.rides("radio", boxed(on(0.090, 0.845, 0.012), [0.085, 0.020, 0.006], 0.003), Finish::Dial, 1.2, "dash");
    b.rides("heater panel", boxed(on(0.090, 0.798, 0.012), [0.085, 0.015, 0.005], 0.003), Finish::Steel, 0.4, "dash");
    let mut knobs = Mesh::default();
    for (y, z) in [(-0.010f32, 0.845f32), (0.190, 0.845), (0.060, 0.798), (0.120, 0.798), (0.600, 0.798), (0.555, 0.795), (0.242, 0.792)] {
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
    k.coupe.works(&mut b, 0.090, 1.0, |n, f| match n { "rocker cover left" | "rocker cover right" | "air cleaner" => Finish::Chrome, _ => f }, true);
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
