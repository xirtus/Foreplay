// SPDX-License-Identifier: MPL-2.0
//! Denim, second drawing: the same big coupe with its skin, face, tail and cabin measured off
//! photographs. The hips stand higher, the bright loop is slimmer round a deeper mouth, three
//! grilles lie well back in a pale funnel, the hood carries a spine and two long scallops, and a
//! wedge is pressed into each door. Wheels and engine are those of the first (`denim`).

use crate::chassis::Coupe;
use crate::damask_v2::{cut_of, walls};
use crate::denim;
use crate::hardtop::{Cut, GAP};
use crate::kit::{Bench, Car, Finish, Piece, boxed, turned};
use crate::rig::Fix;
use crate::shape::{Mesh, ease, path};
use crate::tailor::*;
use crate::works::{bead, beam, glide, rim_of, smooth_max};
use bevy_math::{Vec2, Vec3};

pub const CAR: Car = Car { name: "denim-v2", make, ..denim::CAR };

const FORM: Form = Form { skin: body, axle: 0.955, rear: 3.927, tail: 5.300 };

fn c(x: f32, y: f32, z: f32) -> Vec3 { FORM.c(x, y, z) }
fn r(p: Vec3) -> Vec3 { FORM.r(p) }

fn nose(y: f32, z: f32) -> f32 {
    glide(&[[0.24, 0.420], [0.29, 0.300], [0.34, 0.200], [0.40, 0.120], [0.445, 0.080], [0.50, 0.052], [0.62, 0.034], [0.71, 0.036], [0.738, 0.050], [0.756, 0.080], [0.80, 0.170]], z) + 0.085 * (y / 0.93).powi(4)
}
fn tail(y: f32, z: f32) -> f32 {
    glide(&[[0.34, 5.05], [0.44, 5.165], [0.50, 5.225], [0.56, 5.262], [0.68, 5.282], [0.72, 5.272], [0.86, 5.222], [0.93, 5.192], [0.965, 5.150], [1.0, 5.05]], z) - 0.075 * (y / 0.93).abs().powf(3.2)
}

/// The edge along the top of the side, nose to tail.
fn shoulder(x: f32) -> f32 {
    glide(&[[0.03, 0.742], [0.10, 0.756], [0.30, 0.790], [0.60, 0.838], [1.00, 0.880], [1.50, 0.906], [1.80, 0.924], [2.30, 0.942], [2.80, 0.962], [3.20, 0.997], [3.60, 1.028], [4.00, 1.035], [4.40, 1.026], [5.00, 0.994], [5.20, 0.973], [5.30, 0.960]], x)
}
fn deck(x: f32, y: f32) -> f32 {
    // a spine down the middle of the hood, and beside it two hollows that widen and deepen toward
    // the screen, where they end in a step
    let on = ease(0.16, 0.34, x) * ease(1.58, 1.46, x);
    let spine = 0.011 * (-(y / 0.030).powi(2)).exp() * on;
    let out = 0.300 + 0.190 * ease(0.40, 1.45, x);
    let hollow = 0.017 * ease(0.46, 1.32, x) * ease(1.482, 1.452, x) * ease(0.075, 0.112, y) * ease(out, out - 0.045, y);
    let round = 0.014 * ease(1.62, 1.35, x) * ease(0.80, 0.62, y);
    shoulder(x) - round * 0.4 + spine - hollow + 0.012 * ease(1.4, 1.7, x) * ease(2.4, 1.9, x) * ease(0.7, 0.2, y) - 0.026 * ease(3.6, 4.2, x) * ease(0.86, 0.60, y)
}
fn flank(x: f32, z: f32) -> f32 {
    let plan = glide(&[[0.0, 0.900], [0.30, 0.930], [0.60, 0.948], [0.95, 0.957], [1.35, 0.952], [1.80, 0.938], [2.30, 0.931], [2.80, 0.940], [3.30, 0.962], [3.75, 0.973], [4.30, 0.968], [4.80, 0.944], [5.30, 0.905]], x);
    let fall = glide(&[[0.16, -0.110], [0.24, -0.068], [0.32, -0.040], [0.42, -0.018], [0.56, 0.0], [0.66, 0.002], [0.76, -0.008], [0.84, -0.026], [0.92, -0.056], [1.00, -0.100], [1.08, -0.160]], z - 0.022 * ease(2.9, 3.6, x) * ease(0.72, 0.95, z));
    let lip = |a: f32, h: f32| { let d = Vec2::new(x - a, z - 0.28).length(); 0.012 * ease(h + 0.13, h + 0.01, d) };
    // the wedge in the door: flush in front, deepest at its rear edge
    let wedge = 0.024 * ease(1.590, 1.790, x) * if x < 1.806 - 0.030 * ((z - 0.62) / 0.20).powi(2) { 1.0 } else { 0.0 } * ease(0.425, 0.445, z) * ease(0.850, 0.826, z);
    plan + fall - wedge + lip(FORM.axle, 0.375).max(lip(FORM.rear, 0.44))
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
    (q.x - 0.104 - bow).max(0.436 - q.z).min((q.x - 0.330 - bow * 0.4).max(q.z - 0.436))
}
fn stern(q: Vec3) -> f32 {
    if q.x < 4.8 { return 1.0; }
    5.170 - 0.075 * (q.y / 0.93).abs().powf(3.2) - q.x
}
fn hood(q: Vec3) -> f32 {
    if q.z < 0.60 || q.x > 1.9 { return 1.0; }
    let bow = 0.080 * (q.y / 0.93).powi(4);
    (0.107 + bow - q.x).max(q.x - 1.500 - 0.110 * (q.y / 0.74).powi(2)).max(q.y - 0.795 + 0.030 * q.x)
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
    glide(&[[1.60, 0.945], [2.88, 0.988], [3.20, 1.012], [3.45, 1.042], [3.70, 1.056], [4.10, 1.058], [4.40, 1.050], [4.70, 1.038]], x)
}
fn roof(q: Vec3) -> f32 {
    if q.x < 1.66 || q.x > 4.62 { return 0.3; }
    // down the inside of the sails, and to the foot of the window between them
    (belt(q.x) - q.z).min((1.030 - q.z).max(0.55 - q.y)).min((q.x - 3.752).max(q.y - 0.62).max(0.95 - q.z))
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
    poly(q.x, q.z, &[[2.838, 1.284], [2.980, 1.277], [3.450, 1.088], [3.462, 1.062], [3.410, 1.043], [2.874, 0.990]], 0.014)
}

fn cut() -> Cut {
    Cut {
        coupe: Coupe {
            form: FORM, front: 0.440, wall: 1.610, post: 2.880, seat: 3.490, back: 5.120, floor: 0.232, cowl: 0.900, belt: 0.955, boot: 0.480,
            pillar: [[1.800, 0.780, 0.970], [1.990, 0.680, 1.150], [2.125, 0.600, 1.272]], quarter: [[3.080, 0.600, 1.290], [3.520, 0.690, 1.140], [3.980, 0.740, 1.020]],
            rails: 0.420, track: [1.516, 1.504], tyre: denim::TYRE, kg: 1.08, brow: 0.735, bumpers: [[0.105, 0.420, 0.480], [5.230, 0.440, 0.610]],
        },
        cell: 0.0095, wide: 1.0, arch, low, nose: front, hood, scuttle, door, sill, roof, deck: shelf, boot, tail: stern, screen, rear, glass, quarter,
        vent: Some([[2.095, 0.970], [2.165, 1.274]]), over: Finish::Second, cloth: (mild, 0.9), bright: true, behind: None, bed: None,
    }
}

fn face(b: &mut Bench, nose: &Mesh) {
    let steel = mild();
    let bend = |y: f32| 0.055 * (y / 0.93).powi(4);
    b.stage = 8;
    // the loop: one bright ring round the whole front, slim above and at the sides
    let open = cut_of(&[[-0.850, 0.474], [0.850, 0.474], [0.850, 0.704], [-0.850, 0.704]], 0.068);
    let mouth = |p: Vec3| open(p.x, p.y);
    let ring = nose.keep(|p| 0.438 - p.y).drop(mouth).offset(0.009);
    b.sheet("front bumper", ring.hem(0.008, 0.030, |p| p.x > 1e-4).both(), Finish::Chrome, 2.4, 16.0, &hot());
    // a pale funnel back to the grilles
    let rim: Vec<Vec3> = rim_of(&nose.keep(mouth).both(), 480);
    let deep = |y: f32| 0.176 + bend(y);
    let (w, lo, hi) = (0.780f32, 0.500f32, 0.682f32);
    let to = |p: Vec3| { let (u, v) = ((p.x / 0.850).clamp(-1.0, 1.0), ((p.y - 0.589) / 0.115).clamp(-1.0, 1.0)); let y = u * (w + 0.008); c(deep(y) - 0.012, y, 0.591 + v * 0.098) };
    b.sheet("grille surround", walls(&rim, |p| p + Vec3::NEG_Z * 0.012).with(&walls(&rim.iter().map(|p| *p + Vec3::NEG_Z * 0.012).collect::<Vec<_>>(), to)).weld(1e-5), Finish::Silver, 1.2, 2.4, &plastic());
    b.sheet("grille", Mesh::grid(16, 120, |s, t| { let y = 0.785 * (2.0 * t - 1.0); c(deep(y) + 0.030, y, 0.490 + 0.202 * s) }), Finish::Black, 2.0, 2.2, &plastic());
    // the middle is a net of thin bars; upright fins stand before the lamp doors
    let gate = 0.400f32;
    let (mut net, mut fins) = (Mesh::default(), Mesh::default());
    let line = |z: f32, from: f32, to: f32, d: f32| (0..=40).map(|i| { let y = from + (to - from) * i as f32 / 40.0; c(deep(y) + d, y, z) }).collect::<Vec<_>>();
    for i in 0..21 {
        let z = lo + (hi - lo) * (i as f32 + 0.5) / 21.0;
        net.add(&beam(&line(z, -gate, gate, 0.004), 0.0030, 0.0010));
    }
    for i in 0..46 {
        let y = gate * (2.0 * (i as f32 + 0.5) / 46.0 - 1.0);
        net.add(&boxed(c(deep(y) + 0.004, y, 0.5 * (lo + hi)), [0.0010, 0.5 * (hi - lo), 0.0046], 0.0005));
    }
    for i in 0..29 {
        for s in [-1.0f32, 1.0] {
            let y = s * (gate + (w - gate) * (i as f32 + 0.5) / 29.0);
            fins.add(&boxed(c(deep(y) + 0.004, y, 0.5 * (lo + hi)), [0.0026, 0.5 * (hi - lo), 0.0070], 0.0010));
        }
    }
    b.rides("grille net", net, Finish::Cladding, 1.0, "grille");
    b.rides("lamp door fins", fins, Finish::Cladding, 1.0, "grille");
    // two bright frames, one above the other
    let mut frames = Mesh::default();
    for (z0, z1) in [(lo, 0.5 * (lo + hi) - 0.005), (0.5 * (lo + hi) + 0.005, hi)] {
        let l: Vec<Vec3> = crate::damask_v2::ring(&[[-w, z0], [w, z0], [w, z1], [-w, z1]], 0.016, 0.012).iter().map(|p| c(deep(p.x) - 0.006, p.x, p.y)).collect();
        frames.add(&bead(&l, 0.0034, 0.0042, true));
    }
    for y in [-gate, gate] {
        frames.add(&boxed(c(deep(y) - 0.005, y, 0.5 * (lo + hi)), [0.0022, 0.5 * (hi - lo), 0.004], 0.001));
    }
    b.rides("grille frames", frames, Finish::Steel, 0.8, "grille");
    // under the loop a valance that tucks back, open in the middle, a lamp at each end
    b.stage = 7;
    let lamp = |p: Vec3| Vec2::new(p.x - 0.640, p.y - 0.372).length() - 0.047;
    let slot = cut_of(&[[-0.505, 0.364], [0.505, 0.364], [0.565, 0.470], [-0.565, 0.470]], 0.014);
    let skirt = nose.keep(|p| p.y - 0.437).keep(|p| 0.328 - 0.055 * ease(0.62, 0.90, p.x) - p.y).drop(|p| slot(p.x, p.y));
    b.sheet("front valance", fold(skirt.drop(lamp), 0.002, 0.012).both(), Finish::Paint, 0.9, 5.0, &steel);
    b.rides("valance dark", Mesh::grid(6, 40, |s, t| { let y = 0.540 * (2.0 * t - 1.0); c(0.270 + bend(y), y, 0.360 + 0.085 * s) }), Finish::Under, 0.6, "nose brace");
    let p = FORM.front(0.640, 0.372, 0.0);
    let d = Vec3::new(0.10, 0.0, 1.0).normalize();
    b.rides("turn lamp cup ~", turned(p - d * 0.040, d, &[[0.0, 0.0], [0.002, 0.034], [0.030, 0.042], [0.046, 0.046], [0.050, 0.050], [0.046, 0.053], [0.036, 0.052]], 56), Finish::Paint, 0.3, "front valance");
    b.rides("turn lamp ring ~", turned(p - d * 0.030, d, &[[0.0, 0.0365], [0.006, 0.0355], [0.007, 0.0315]], 56), Finish::Chrome, 0.1, "front valance");
    b.rides("turn lamp ~", turned(p - d * 0.030, d, &[[0.0, 0.0320], [0.006, 0.0305], [0.012, 0.0220], [0.015, 0.0105], [0.0155, 0.0]], 56), Finish::Amber, 0.1, "front valance");
    // two upright guards, rubber down their faces
    let guard = |y: f32| {
        let l = path(&[c(0.110, y, 0.456), c(0.052, y, 0.460), c(0.026, y, 0.440), c(0.026, y, 0.385), c(0.044, y, 0.336), c(0.074, y, 0.320)], 0.006);
        (Mesh::sweep(&l, &[[-0.010, -0.019], [0.006, -0.019], [0.012, -0.010], [0.012, 0.010], [0.006, 0.019], [-0.010, 0.019]].map(Vec2::from), true, false, |_| Vec3::X, |_| 1.0),
         bead(&l[l.len() / 4..l.len() * 3 / 5].iter().map(|p| *p + Vec3::Z * 0.012).collect::<Vec<_>>(), 0.004, 0.008, false))
    };
    let (metal, rubber) = guard(0.232);
    b.rides("front bumper guard ~", metal, Finish::Chrome, 0.9, "front bumper");
    b.rides("front bumper guard strip ~", rubber, Finish::Rubber, 0.1, "front bumper");
    b.sheet("nose brace", beam(&[c(0.235, -0.66, 0.462), c(0.200, 0.0, 0.462), c(0.235, 0.66, 0.462)], 0.020, 0.018), Finish::Under, 1.6, 5.0, &hot());
    b.sheet("radiator cover", Mesh::grid(20, 80, |s, t| {
        let y = 0.80 * (2.0 * t - 1.0);
        let x = 0.150 + 0.085 * (y / 0.93f32).powi(4);
        let x = x + (0.452 - x) * s;
        c(x, y, 0.712 + 0.018 * s - 0.006 * ((s * 5.0).fract() - 0.5).abs())
    }), Finish::Black, 1.2, 4.0, &steel);
    b.rides("front plate", boxed(c(0.060, 0.0, 0.372), [0.152, 0.076, 0.0015], 0.001), Finish::White, 0.3, "front valance");
    for (x, y, reach, kn) in [("front bumper", "front bumper bracket ~", 0.13, 16.0), ("front bumper", "nose brace", 0.16, 8.0), ("nose brace", "front bumper bracket ~", 0.13, 12.0), ("grille surround", "front bumper", 0.06, 3.0), ("grille", "grille surround", 0.07, 3.0), ("front valance", "front bumper", 0.06, 4.0), ("front valance", "front wing ~", 0.03, 5.0), ("front valance", "nose brace", 0.14, 5.0), ("radiator cover", "radiator support", 0.05, 6.0), ("radiator cover", "front bumper", 0.10, 4.0), ("front bumper", "front wing ~", 0.04, 3.0)] {
        b.weld(x, y, reach, 0.05, kn);
    }
}

fn stern_parts(b: &mut Bench, k: &Cut, tail: &Mesh, all: &Mesh) {
    let steel = mild();
    let y = |p: Vec3| r(p).y;
    let lamp = |p: Vec3| { let q = r(p); square(q.y, q.z, [-0.800, 0.712], [0.800, 0.862], 0.030).max(5.05 - q.x) };
    b.stage = 5;
    b.sheet("tail panel", fold(tail.keep(|p| 0.694 - p.y).drop(lamp), 0.002, 0.012).both(), Finish::Paint, 0.9, 6.0, &steel);
    b.sheet("rear valance", fold(tail.keep(|p| p.y - 0.700), 0.002, 0.012).both(), Finish::Paint, 0.9, 6.0, &steel);
    b.stage = 8;
    // bumper: a bright band right across, wrapped round the corners
    b.sheet("rear bumper", k.bumper(all, [0.566, 0.684], |q| 5.020 - q.x, 0.012, 0.014), Finish::Chrome, 2.4, 13.0, &hot());
    let glow = all.keep(lamp);
    let ribs = |m: Mesh| m.map(|p| p - Vec3::Z * (0.0012 * ((p.y * 520.0).sin() * 0.5 + 0.5)));
    let rim = rim_of(&glow.both(), 520);
    b.sheet("tail lamp panel", glow.clone().offset(-0.034).both().with(&walls(&rim, |p| p + Vec3::Z * 0.034)).weld(1e-4), Finish::Black, 2.0, 3.0, &plastic());
    // one dark red window right across, ribbed, over a black band in the middle
    let lens = |z0: f32, z1: f32| glow.keep(|p| square(y(p), p.y, [-0.772, z0], [0.772, z1], 0.016));
    let red = lens(0.734, 0.842);
    b.rides("tail lamp ~", ribs(red.keep(|p| 0.150 - y(p))).offset(-0.012).hem(0.002, 0.010, |_| true), Finish::RedLens, 1.0, "tail lamp panel");
    b.rides("tail lamp middle", ribs(red.keep(|p| y(p) - 0.147)).offset(-0.013).hem(0.002, 0.008, |p| p.x > 1e-4).both(), Finish::RedLens, 0.4, "tail lamp panel");
    // reflectors show through as thin red bands
    b.rides("tail lamp back ~", red.keep(|p| 0.180 - y(p)).keep(|p| (((p.y - 0.734) / 0.0180).rem_euclid(1.0) - 0.5).abs() * 0.0180 - 0.0030).offset(-0.030).hem(0.001, 0.003, |_| true), Finish::Red, 0.3, "tail lamp panel");
    b.rides("tail lamp frame", bead(&rim, 0.0052, 0.0064, true), Finish::Chrome, 0.8, "tail panel");
    let inner: Vec<Vec3> = crate::damask_v2::ring(&[[-0.778, 0.728], [0.778, 0.728], [0.778, 0.848], [-0.778, 0.848]], 0.022, 0.012).iter().map(|p| { let q = FORM.back(p.x.abs(), p.y, -0.010); Vec3::new(p.x, q.y, q.z) }).collect();
    b.rides("tail lamp bars", bead(&inner, 0.0022, 0.0030, true), Finish::Steel, 0.2, "tail lamp panel");
    // guards beside the plate
    let guard = |y: f32| { let l = path(&[c(5.215, y, 0.470), FORM.back(y, 0.500, 0.030), FORM.back(y, 0.560, 0.050), FORM.back(y, 0.660, 0.050), FORM.back(y, 0.694, 0.020)], 0.008); Mesh::sweep(&l, &[[-0.010, -0.018], [0.006, -0.018], [0.012, -0.009], [0.012, 0.009], [0.006, 0.018], [-0.010, 0.018]].map(Vec2::from), true, false, |_| Vec3::X, |_| 1.0) };
    b.rides("rear bumper guard ~", guard(0.222), Finish::Chrome, 0.9, "rear bumper");
    b.rides("reversing lamp ~", boxed(FORM.back(0.330, 0.500, -0.002), [0.055, 0.020, 0.008], 0.008), Finish::White, 0.2, "rear valance");
    b.rides("rear plate", boxed(FORM.back(0.0, 0.490, 0.018), [0.152, 0.076, 0.0015], 0.001), Finish::White, 0.3, "rear valance");
    b.weld("rear bumper", "rear bumper bracket ~", 0.13, 0.05, 16.0);
    for (x, y, reach, kn) in [("tail panel", "quarter panel ~", 0.03, 7.0), ("rear valance", "quarter panel ~", 0.03, 6.0), ("tail panel", "lower back", 0.24, 6.0), ("rear valance", "lower back", 0.17, 6.0), ("tail lamp panel", "tail panel", 0.05, 3.0), ("rear bumper", "rear valance", 0.05, 4.0)] {
        b.weld(x, y, reach, 0.05, kn);
    }
    // the white band over quarters and boot lid, a thin line at each side of it
    for (n, on, z) in [("tail band ~", "quarter panel ~", [4.932f32, 5.140f32]), ("tail band edge ~", "quarter panel ~", [4.900, 4.913])] {
        b.rides(n, k.plate(all, |q| (z[0] - q.x).max(q.x - z[1]).max(0.700 - q.y).max(-boot(q) + GAP), 0.0006), Finish::Second, 0.2, on);
    }
    b.rides("tail band lid", k.plate(all, |q| (4.932 - q.x).max(q.x - 5.140).max(boot(q) + 0.004), 0.0006).both(), Finish::Second, 0.2, "boot lid");
}

fn trim(b: &mut Bench, k: &Cut, all: &Mesh) {
    k.lips(b, Finish::Chrome);
    b.stage = 6;
    // a painted lip along the rear edge of the wedge in the door
    let l: Vec<[f32; 2]> = (0..=30).map(|i| { let z = 0.452 + 0.372 * i as f32 / 30.0; [1.808 - 0.030 * ((z - 0.62) / 0.20f32).powi(2), z] }).collect();
    b.rides("door wedge lip ~", bead(&k.along(&l, 0.001), 0.0040, 0.0040, false), Finish::Paint, 0.2, "front door ~");
    k.handle(b, 2.745, 0.838);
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

fn make() -> (Vec<Piece>, Vec<Fix>) {
    let mut b = Bench::default();
    let k = cut();
    k.coupe.build(&mut b);
    k.coupe.works(&mut b, 0.090, 1.03, |n, f| match (n, f) { ("engine block" | "cylinder head left" | "cylinder head right" | "inlet manifold", _) => Finish::Second, _ => f }, true);
    denim::wheels(&mut b);
    let s = k.dress(&mut b);
    face(&mut b, &s.nose);
    stern_parts(&mut b, &k, &s.tail, &s.all);
    trim(&mut b, &k, &s.all);
    crate::muscle::denim(&mut b, &k);
    k.hang(&mut b);
    // the beam inside the door is carried by the hinges and the latch, not by the skin
    b.weld("door beam ~", "hinge post ~", 0.16, 0.05, 14.0);
    b.weld("door beam ~", "lock post ~", 0.16, 0.05, 11.0);
    b.done()
}
