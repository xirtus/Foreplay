// SPDX-License-Identifier: MPL-2.0
//! Velour: a long-nosed open car of 1963 with a small vee-twelve. Lamps under clear covers that run
//! back along the wings, a low wide mouth of fine squares, wings swelling round every wheel, slim
//! lamps on the tips of its fins, black dash with two pods before the driver. Its lines are read off
//! photographs, scaled by the known wheelbase and tyres.

use crate::damask_cabin::Board as Face;
use crate::damask_v2::ring;
use crate::fascia::{Board, Dial};
use crate::kit::{Bench, Car, Drives, Finish, Piece, Trim, Tyre, blob, boxed, bullet, ellipse, rod, turned};
use crate::rig::Fix;
use crate::shape::{Curve, Mesh, ease, path};
use crate::spider::{Coat, Screen, Spider, blade, folded_roof, headlamp, horn, lining, tub, wired};
use crate::tailor::*;
use crate::works::{bead, glide, rim_of, smooth_max};
use bevy_math::{Quat, Vec2, Vec3};
use std::f32::consts::{PI, TAU};

pub const CAR: Car = Car {
    name: "velour",
    trim: Trim { paint: [0.170, 0.006, 0.014], second: [0.80, 0.80, 0.78], metal: 0.25, seats: [0.400, 0.200, 0.075], carpet: [0.150, 0.080, 0.035] },
    weighs: 1120.0,
    drives: Drives { low: true, top_speed: 64.0, to_sixty: 6.8, grip: 0.84, front_drive: 0.0, redline_rpm: 7000.0, drag_area: 0.68, spring: 24_000.0 },
    make,
};

const FORM: Form = Form { skin: body, axle: 0.790, rear: 3.190, tail: 4.120 };
const TYRE: Tyre = Tyre { r: 0.335, wide: 0.182, bead: 0.1905, hub: 0.325, blocks: false };

fn c(x: f32, y: f32, z: f32) -> Vec3 { FORM.c(x, y, z) }
fn r(p: Vec3) -> Vec3 { FORM.r(p) }

fn plan(x: f32) -> f32 {
    glide(&[[0.0, 0.640], [0.10, 0.724], [0.30, 0.796], [0.55, 0.832], [0.79, 0.840], [1.10, 0.828], [1.60, 0.808], [2.20, 0.806], [2.70, 0.822], [3.19, 0.848], [3.50, 0.838], [3.80, 0.800], [4.12, 0.730]], x)
}
fn nose(y: f32, z: f32) -> f32 {
    glide(&[[0.18, 0.260], [0.24, 0.150], [0.30, 0.075], [0.36, 0.028], [0.44, 0.0], [0.52, 0.012], [0.58, 0.052], [0.65, 0.128], [0.72, 0.235], [0.80, 0.420]], z) + 0.155 * (y / 0.70).abs().powf(2.4)
}
fn tail(y: f32, z: f32) -> f32 {
    glide(&[[0.18, 3.760], [0.24, 3.880], [0.32, 3.995], [0.40, 4.065], [0.50, 4.108], [0.60, 4.120], [0.72, 4.108], [0.84, 4.080]], z) - 0.080 * (y / 0.70).powi(2)
}
/// The middle of the car seen from the side, and the tops of the wings.
fn middle(x: f32) -> f32 {
    glide(&[[0.0, 0.520], [0.05, 0.586], [0.15, 0.652], [0.30, 0.712], [0.50, 0.768], [0.75, 0.816], [1.00, 0.848], [1.30, 0.876], [1.60, 0.895], [2.70, 0.896], [3.00, 0.892], [3.30, 0.870], [3.60, 0.826], [3.85, 0.766], [4.00, 0.706], [4.08, 0.640], [4.12, 0.560]], x)
}
fn crest(x: f32) -> f32 {
    glide(&[[0.0, 0.540], [0.12, 0.622], [0.25, 0.702], [0.40, 0.768], [0.60, 0.815], [0.85, 0.843], [1.20, 0.858], [1.60, 0.864], [1.95, 0.858], [2.30, 0.848], [2.56, 0.842], [2.70, 0.848], [2.84, 0.874], [3.00, 0.892], [3.20, 0.898], [3.50, 0.884], [3.80, 0.858], [4.12, 0.826]], x)
}
fn deck(x: f32, y: f32) -> f32 {
    let fall = glide(&[[0.0, 0.040], [0.4, 0.070], [1.0, 0.074], [1.6, 0.050], [2.6, 0.045], [3.1, 0.052], [3.7, 0.055], [4.1, 0.055]], x);
    let dome = middle(x) - fall * (y / 0.45).powi(2);
    let out = glide(&[[0.0, 0.640], [0.4, 0.660], [1.0, 0.655], [1.8, 0.680], [2.6, 0.692], [3.2, 0.700], [4.1, 0.665]], x);
    let sharp = glide(&[[0.0, 2.6], [0.6, 2.8], [1.2, 2.0], [1.8, 1.3], [2.6, 1.3], [3.1, 2.2], [3.6, 3.4], [4.1, 4.2]], x);
    // the scoop starts at its mouth and dies away toward the screen
    let scoop = 0.042 * ease(0.872, 0.896, x) * ease(1.58, 1.00, x) * ease(0.215, 0.140, y);
    smooth_max(dome, crest(x) - sharp * (y - out).powi(2), 0.050) + scoop
}
fn side(x: f32, z: f32) -> f32 {
    let d = z - 0.500;
    let mid = ease(1.30, 1.90, x) * ease(2.95, 2.55, x);
    let up = 1.0 - 0.55 * ease(3.3, 4.0, x) - 0.40 * ease(0.8, 0.2, x);
    let lean = if d > 0.0 { ((0.12 - 0.04 * mid) * d + (0.55 - 0.25 * mid) * d * d) * up } else { 0.62 * d * d };
    // the lips of the wheel openings turn outward
    let gap = arch(Vec3::new(x, 0.8, z)).max(0.0);
    plan(x) - lean + 0.023 * ease(0.062, 0.0, gap) * ease(0.26, 0.40, z)
}
fn body(q: Vec3) -> f32 {
    let soft = glide(&[[0.0, 0.06], [0.4, 0.08], [0.8, 0.12], [1.3, 0.12], [1.9, 0.080], [2.6, 0.075], [3.1, 0.085], [3.6, 0.055], [4.1, 0.035]], q.x);
    let shell = smooth_max((q.y - side(q.x, q.z)) * 0.90, (q.z - deck(q.x, q.y)) * 0.88, soft);
    let ends = (nose(q.y, q.z) - q.x).max(q.x - tail(q.y, q.z)) * 0.76;
    smooth_max(shell, ends, 0.050 - 0.022 * ease(1.0, 3.0, q.x))
}

fn arch(q: Vec3) -> f32 {
    if q.y < 0.50 { return 0.3; }
    let one = |x: f32, up: f32, a: f32| {
        let d = Vec2::new(q.x - x, q.z - up);
        if d.y > 0.0 { d.length() - a } else { d.x.abs() - a + 0.05 * d.y.abs() }
    };
    one(FORM.axle, 0.325, 0.380).min(one(FORM.rear, 0.330, 0.378))
}
fn low(x: f32) -> f32 {
    glide(&[[0.0, 0.262], [0.41, 0.238], [1.17, 0.214], [2.80, 0.214], [3.57, 0.240], [3.88, 0.290], [4.12, 0.350]], x)
}
fn hood(q: Vec3) -> f32 {
    if q.z < 0.62 || q.x > 1.8 { return 1.0; }
    poly(q.x, q.y, &[[0.598, -0.2], [0.602, 0.260], [0.625, 0.325], [0.690, 0.360], [1.100, 0.392], [1.560, 0.420], [1.572, -0.2]], 0.020)
}
fn scuttle(q: Vec3) -> f32 {
    if q.z < 0.62 || !(1.2..2.1).contains(&q.x) { return 1.0; }
    square(q.x, q.y, [1.470, -0.6], [2.02, 0.640], 0.010)
}
fn cockpit(q: Vec3) -> f32 {
    if q.z < 0.70 || !(1.5..3.1).contains(&q.x) { return 1.0; }
    poly(q.x, q.y, &[[1.800, -0.2], [1.806, 0.20], [1.835, 0.42], [1.890, 0.580], [1.970, 0.672], [2.20, 0.690], [2.58, 0.692], [2.700, 0.662], [2.775, 0.560], [2.800, 0.200], [2.800, -0.2]], 0.030)
}
fn door(q: Vec3) -> f32 {
    if q.y < 0.50 { return 1.0; }
    poly(q.x, q.z, &[[1.752, 0.268], [1.742, 0.500], [1.744, 0.690], [1.770, 0.790], [1.880, 1.0], [2.720, 1.0], [2.712, 0.700], [2.676, 0.460], [2.610, 0.268]], 0.012)
}
fn boot(q: Vec3) -> f32 {
    if q.x < 2.8 { return 1.0; }
    poly(q.x, q.y, &[[3.185, -0.2], [3.185, 0.440], [3.240, 0.505], [3.60, 0.520], [3.95, 0.500], [4.40, 0.480], [4.40, -0.2]], 0.030).max(0.640 - q.z)
}
fn deck_panel(q: Vec3) -> f32 {
    if q.z < 0.70 { return 1.0; }
    square(q.x, q.y, [2.66, -0.6], [3.300, 0.590], 0.010)
}
fn front(q: Vec3) -> f32 {
    if q.x > 1.0 { return 1.0; }
    q.x - 0.565
}
fn stern(q: Vec3) -> f32 {
    if q.x < 3.0 { return 1.0; }
    3.740 - q.x
}
/// A plain panel over a long map pocket.
fn casing(q: Vec3) -> f32 {
    let along = ease(1.86, 1.90, q.x) * ease(2.56, 2.52, q.x);
    0.020 * along * ease(0.475, 0.465, q.z) * ease(0.310, 0.340, q.z) + 0.005 * along * ease(0.008, 0.003, (q.z - 0.680).abs())
}

fn coat() -> Coat {
    Coat {
        on: Spider {
            form: FORM, front: 0.300, wall: 1.420, hinge: 1.722, post: 2.605, seat: 2.750, back: 3.900, floor: 0.250, cowl: 0.880, belt: 0.835, boot: 0.450, brow: 0.655,
            rails: [[0.310, 0.360], [0.360, 0.226], [0.400, 0.430]], rail: [0.032, 0.042], round: false, rail_mm: 2.6, tunnel: 0.140, track: [1.378, 1.374], tyre: TYRE,
            inner: (mild, 0.9), kg: 0.92, bumpers: [[-0.010, 0.420, 0.350], [4.130, 0.390, 0.405]],
        },
        cell: 0.0080, wide: 0.96, high: 1.02, arch, low, nose: front, hood, scuttle, cockpit, door, boot, deck: deck_panel, tail: stern, cloth: (mild, 0.9), kg: 0.92, casing, flush: true, winds: true,
    }
}

fn screen() -> Screen<'static> {
    static LINES: std::sync::LazyLock<[Vec<Vec3>; 2]> = std::sync::LazyLock::new(|| [
        [[1.615, 0.0], [1.628, 0.20], [1.672, 0.40], [1.755, 0.560], [1.872, 0.668]].map(|[x, y]| { let p = FORM.top(x, y, 0.0); Vec3::new(p.x, p.y + 0.010, p.z) }).to_vec(),
        [[1.955, 0.0, 1.222], [1.964, 0.20, 1.216], [1.994, 0.38, 1.192], [2.034, 0.520, 1.144], [2.068, 0.592, 1.080]].map(|[x, y, z]| c(x, y, z)).to_vec(),
    ]);
    Screen { foot: &LINES[0], head: &LINES[1], swell: 0.014, bars: [0.0085, 0.0095, 0.0105], frame: Finish::Chrome, leg: Some(c(1.795, 0.640, 0.745)) }
}

/// Middle of a lamp's cover seen from ahead.
const LAMP: [f32; 2] = [0.648, 0.662];
fn cover(q: Vec3) -> f32 {
    if q.x > 0.60 || q.y < 0.4 { return 1.0; }
    let v = (q.z - LAMP[1]) / 0.116;
    let u = (q.y - LAMP[0] - 0.006 * v) / (0.098 * (1.0 - 0.16 * v.clamp(-1.0, 1.0)));
    ((u.abs().powf(2.2) + v.abs().powf(2.2)).powf(1.0 / 2.2) - 1.0) * 0.098
}

fn nose_at(y: f32, z: f32) -> f32 { r(FORM.front(y.abs(), z, 0.0)).x }

/// The mouth: half its width, its foot and its lip.
const WIDE: f32 = 0.545;
fn lip(y: f32) -> f32 { 0.545 - 0.026 * (y / WIDE).powi(2) }
fn foot(y: f32) -> f32 { 0.392 + 0.004 * (y / WIDE).powi(2) }

fn face(b: &mut Bench, nose: &Mesh) {
    let mouth = |p: Vec3| {
        let q = r(p);
        if q.x > 0.40 { return 1.0; }
        let (a, z) = (foot(q.y), lip(q.y));
        let k = 0.064;
        let d = Vec2::new(q.y.abs() - (WIDE - k), (q.z - 0.5 * (a + z)).abs() - (0.5 * (z - a) - k));
        d.max(Vec2::ZERO).length() + d.max_element().min(0.0) - k
    };
    let clear = |p: Vec3| cover(r(p));
    b.stage = 7;
    b.sheet("nose panel", nose.drop(mouth).drop(clear).both(), Finish::Paint, 0.9, 11.0, &mild());
    // each lamp stands in a well under a clear cover that carries the wing's own line
    let patch = nose.keep(clear);
    let round = rim_of(&patch, 260);
    let mid = round.iter().sum::<Vec3>() / round.len() as f32;
    b.rides("headlamp well ~", funnel(&round, mid, [0.0, 0.0], Vec3::NEG_Z, 0.0, 0.150).both(), Finish::Paint, 0.6, "nose panel");
    b.rides("headlamp well back ~", patch.clone().moved(Vec3::NEG_Z * 0.149).both(), Finish::Paint, 0.3, "nose panel");
    let first = b.parts.len();
    let p = c(0.312, LAMP[0], LAMP[1] - 0.010);
    headlamp(b, p, Vec3::new(0.05, 0.02, 1.0).normalize(), 0.100, "nose panel");
    for q in b.parts.iter_mut().skip(first) {
        let p = if q.name.ends_with("right") { p * Vec3::new(-1.0, 1.0, 1.0) } else { p };
        q.mesh = q.mesh.clone().map(|v| p + (v - p) * 0.86);
       
    }
    b.rides("headlamp cover ~", patch.offset(0.0006), Finish::Pane, 0.6, "nose panel");
    b.rides("headlamp cover ring ~", bead(&round.iter().map(|p| *p + FORM.out(*p) * 0.001).collect::<Vec<_>>(), 0.0060, 0.0040, true), Finish::Chrome, 0.2, "nose panel");
    // small round lamps beside the mouth, and a marker on the flank
    let p = FORM.front(0.636, 0.462, 0.0);
    let d = Vec3::new(0.40, 0.0, 1.0).normalize();
    b.rides("side lamp ring ~", turned(p - d * 0.004, d, &[[0.0, 0.0310], [0.010, 0.0305], [0.014, 0.0275], [0.010, 0.0245]], 44), Finish::Chrome, 0.05, "nose panel");
    b.rides("side lamp bowl ~", turned(p + d * 0.001, d, &[[0.0, 0.0], [0.002, 0.0250]], 40), Finish::Mirror, 0.05, "nose panel");
    b.rides("side lamp lens ~", turned(p + d * 0.006, d, &[[0.0, 0.0250], [0.009, 0.0215], [0.014, 0.0130], [0.016, 0.0]], 44), Finish::LampGlass, 0.05, "nose panel");
    let p = FORM.side(0.345, 0.480, 0.0);
    let d = FORM.out(p);
    b.rides("flank lamp ~", turned(p, d, &[[0.0, 0.0165], [0.007, 0.0150], [0.011, 0.0080], [0.012, 0.0]], 36), Finish::AmberLens, 0.05, "nose panel");

    // the grille: fine squares set well back, a thin bright edge, two driving lamps before it
    b.stage = 8;
    let rim = rim_of(&nose.keep(mouth).both(), 480);
    b.sheet("grille box", funnel(&rim, c(0.0, 0.0, 0.468), [0.02, 0.05], Vec3::NEG_Z, 0.003, 0.110), Finish::Black, 0.9, 1.2, &mild());
    let deep = |y: f32| nose_at(y, 0.46) + 0.070;
    let inside = |y: f32| { let e = ((y.abs() - (WIDE - 0.064)) / 0.064).clamp(0.0, 0.97); 0.064 * (1.0 - (1.0 - e * e).sqrt()) };
    b.sheet("grille back", Mesh::grid(10, 90, |s, t| { let y = 0.530 * (2.0 * t - 1.0); let k = inside(y); let (a, z) = (foot(y) + k + 0.004, lip(y) - k - 0.004); c(deep(y) + 0.030, y, a + (z - a) * s) }), Finish::Black, 0.9, 0.8, &mild());
    let mut bars = Mesh::default();
    for i in 0..25 {
        let y = 0.0432 * (i as f32 - 12.0);
        let k = inside(y);
        bars.add(&boxed(c(deep(y), y, 0.5 * (foot(y) + lip(y))), [0.0028, 0.5 * (lip(y) - foot(y)) - k - 0.003, 0.008], 0.0012));
    }
    for i in 0..5 {
        let z = 0.416 + 0.0255 * i as f32;
        let w = (0..270).map(|k| 0.002 * k as f32).take_while(|y| lip(*y) - inside(*y) > z && foot(*y) + inside(*y) < z).last().unwrap_or(0.0);
        bars.add(&Mesh::sweep(&(0..=60).map(|k| { let y = w * (k as f32 / 30.0 - 1.0); c(deep(y) - 0.0005, y, z) }).collect::<Vec<_>>(), &ellipse(0.0080, 0.0032, 12), true, false, |_| Vec3::Y, bullet));
    }
    b.rides("grille bars", bars, Finish::Brushed, 1.6, "grille back");
    b.rides("grille edge", bead(&rim.iter().map(|p| *p + Vec3::Z * 0.002).collect::<Vec<_>>(), 0.0055, 0.0050, true), Finish::Chrome, 0.5, "nose panel");
    let p = c(nose_at(0.345, 0.46) + 0.008, 0.345, 0.466);
    let d = Vec3::Z;
    b.rides("driving lamp shell ~", turned(p - d * 0.050, d, &[[0.0, 0.0], [0.002, 0.030], [0.022, 0.058], [0.050, 0.0665]], 60), Finish::Chrome, 0.6, "grille back");
    b.rides("driving lamp bowl ~", turned(p - d * 0.030, d, &[[0.0, 0.0], [0.004, 0.024], [0.030, 0.060]], 60).flipped(), Finish::Mirror, 0.2, "grille back");
    b.rides("driving lamp lens ~", turned(p + d * 0.002, d, &[[0.0, 0.0610], [0.006, 0.0500], [0.011, 0.0280], [0.013, 0.0]], 60), Finish::Fluted, 0.3, "grille back");
    b.rides("driving lamp ring ~", turned(p - d * 0.004, d, &[[0.0, 0.0680], [0.008, 0.0675], [0.013, 0.0640], [0.009, 0.0595]], 60), Finish::Chrome, 0.1, "grille back");
    for (x, y, reach, kn) in [("nose panel", "front wing ~", 0.03, 9.0), ("nose panel", "radiator support", 0.34, 9.0), ("nose panel", "inner wing ~", 0.10, 6.0), ("grille box", "nose panel", 0.04, 3.0), ("grille back", "grille box", 0.07, 3.0)] {
        b.weld(x, y, reach, 0.05, kn);
    }
    let l = [[0.420f32, 0.838f32], [0.290, 0.812], [0.170, 0.758], [0.075, 0.668], [0.010, 0.520], [-0.026, 0.340], [-0.040, 0.170], [-0.044, 0.0]];
    blade(b, &FORM, "front bumper", &l, 0.342, "nose panel");
}

fn stern_parts(b: &mut Bench, tail: &Mesh) {
    b.stage = 7;
    b.sheet("tail panel", tail.both(), Finish::Paint, 0.9, 9.0, &mild());
    // a slim upright lamp on the end of each fin: amber above, red below, in a bright edge
    let (lo, hi) = (0.560f32, 0.796f32);
    let half = |v: f32| 0.031 * (1.0 - (2.0 * (v - lo) / (hi - lo) - 1.0).abs().powf(5.0)).max(0.0).sqrt() * (1.0 - 0.22 * (v - lo) / (hi - lo));
    let at = |u: f32, v: f32, d: f32| FORM.back(0.655 + u, v, 0.0) + Vec3::NEG_Z * d;
    let swell = |t: f32| 0.022 * (1.0 - (2.0 * t - 1.0).powi(4)).max(0.0).sqrt();
    let glass = |a: f32, z: f32| Mesh::grid(40, 22, |s, t| { let v = a + (z - a) * s; let h = half(v); let flute = 0.0006 * (v * 900.0).sin(); at(h * (2.0 * t - 1.0), v, 0.004 + swell(t) + flute) }).both();
    b.rides("tail lamp bowl ~", Mesh::grid(40, 8, |s, t| { let v = lo + (hi - lo) * s; at(half(v) * (2.0 * t - 1.0), v, 0.002) }).both(), Finish::Mirror, 0.1, "tail panel");
    b.rides("tail lamp turn lens ~", glass(0.712, hi - 0.002), Finish::AmberLens, 0.1, "tail panel");
    b.rides("tail lamp lens ~", glass(lo + 0.002, 0.710), Finish::RedLens, 0.1, "tail panel");
    let edge: Vec<Vec3> = (0..=40).map(|i| { let v = lo + (hi - lo) * i as f32 / 40.0; at(-half(v) - 0.003, v, 0.003) }).chain((0..=40).rev().map(|i| { let v = lo + (hi - lo) * i as f32 / 40.0; at(half(v) + 0.003, v, 0.003) })).collect();
    b.rides("tail lamp edge ~", bead(&edge, 0.0050, 0.0065, true), Finish::Chrome, 0.2, "tail panel");
    let p = FORM.back(0.560, 0.505, 0.0);
    b.rides("tail reflector ~", boxed(p - Vec3::Z * 0.003, [0.030, 0.012, 0.005], 0.003), Finish::RedLens, 0.05, "tail panel");
    // winged handle over the plate, with a lamp each side of it
    let p = FORM.back(0.0, 0.690, 0.0);
    let wing: Vec<Vec3> = (0..=24).map(|i| { let u = i as f32 / 12.0 - 1.0; p + Vec3::new(0.062 * u, 0.010 * u.abs(), -0.014 * (1.0 - u * u).max(0.0).sqrt() - 0.002) }).collect();
    b.rides("boot handle", Mesh::sweep(&wing, &ellipse(0.0060, 0.0090, 18), true, false, |_| Vec3::Y, |t| 0.45 + 0.55 * (1.0 - (2.0 * t - 1.0).powi(2))).with(&turned(p, Vec3::NEG_Z, &[[0.0, 0.017], [0.014, 0.016], [0.020, 0.010], [0.021, 0.0]], 36)), Finish::Chrome, 0.3, "boot lid");
    let p = FORM.back(0.0, 0.545, 0.0) - Vec3::Z * 0.008;
    b.rides("rear plate", boxed(p, [0.190, 0.056, 0.0015], 0.001), Finish::Black, 0.4, "tail panel");
    b.rides("rear plate frame", bead(&ring(&[[-0.193, -0.059], [0.193, -0.059], [0.193, 0.059], [-0.193, 0.059]], 0.008, 0.012).iter().map(|q| p + Vec3::new(q.x, q.y, -0.001)).collect::<Vec<_>>(), 0.0032, 0.0032, true), Finish::Steel, 0.1, "tail panel");
    b.rides("plate lamp ~", boxed(FORM.back(0.225, 0.560, 0.0) - Vec3::Z * 0.012, [0.013, 0.022, 0.014], 0.006), Finish::Chrome, 0.1, "tail panel");
    let l = [[3.760f32, 0.838f32], [3.900, 0.818], [4.030, 0.756], [4.105, 0.640], [4.142, 0.460], [4.156, 0.230], [4.160, 0.0]];
    blade(b, &FORM, "rear bumper", &l, 0.402, "tail panel");
    let line = [[4.128f32, 0.316f32], [4.162, 0.334], [4.182, 0.372], [4.188, 0.420], [4.182, 0.470], [4.160, 0.512], [4.128, 0.524]].map(|[x, z]| c(x, 0.390, z));
    b.sheet("rear overrider ~", horn(&line, [0.0230, 0.0260]), Finish::Chrome, 2.0, 1.4, &hot());
    b.weld("rear overrider ~", "rear bumper", 0.05, 0.03, 10.0);
    let p = FORM.top(3.110, 0.400, 0.0);
    b.rides("fuel cap", turned(p - Vec3::Y * 0.003, FORM.out(p), &[[0.0, 0.050], [0.004, 0.049], [0.008, 0.044], [0.009, 0.0]], 56).with(&boxed(p + FORM.out(p) * 0.009, [0.012, 0.003, 0.018], 0.002)), Finish::Paint, 0.4, "deck panel");
    b.weld("tail panel", "rear wing ~", 0.03, 0.05, 9.0);
    b.weld("tail panel", "boot floor", 0.24, 0.05, 6.0);
}

fn trim(b: &mut Bench, all: &Mesh) {
    let s = screen();
    s.fit(b, "scuttle panel", 9.0);
    b.stage = 6;
    let at = |x: f32, z: f32, off: f32| FORM.side(x, z, off);
    let grip: Vec<Vec3> = [[2.470f32, 0.007f32], [2.500, 0.013], [2.600, 0.013], [2.655, 0.006]].iter().map(|q| at(q[0], 0.735, q[1])).collect();
    b.rides("door handle ~", Mesh::sweep(&path(&grip, 0.004), &ellipse(0.0050, 0.0100, 18), true, false, |_| Vec3::Y, |t| 0.55 + 0.45 * (t * PI).sin().max(0.0).sqrt()).with(&turned(at(2.678, 0.735, 0.0), FORM.out(at(2.678, 0.735, 0.0)), &[[0.0, 0.0115], [0.006, 0.0105], [0.008, 0.0]], 28)), Finish::Chrome, 0.4, "door ~");
    let foot = at(2.030, 0.800, 0.0);
    let head = foot + Vec3::new(0.050, 0.092, 0.0);
    let d = Vec3::new(-0.22, 0.02, -1.0).normalize();
    b.rides("door mirror", turned(head, d, &[[-0.060, 0.0], [-0.052, 0.018], [-0.032, 0.036], [-0.008, 0.046], [0.004, 0.047], [0.008, 0.046], [0.006, 0.042]], 56).with(&Mesh::tube(&path(&[foot - Vec3::X * 0.004, foot + Vec3::new(0.024, 0.030, 0.0), head + Vec3::new(0.0, -0.032, 0.020)], 0.006), 0.0060, 14)), Finish::Chrome, 0.6, "door left");
    b.rides("door mirror face", turned(head, d, &[[0.0055, 0.0425], [0.0058, 0.0]], 56), Finish::Mirror, 0.05, "door left");
    let strip = (0..=50).map(|i| { let x = 2.030 + 0.610 * i as f32 / 50.0; let p = FORM.top(x, 0.698, 0.0); Vec3::new(p.x + 0.004, p.y + 0.002, p.z) }).collect::<Vec<_>>();
    b.rides("door top strip ~", bead(&strip, 0.0060, 0.0030, false), Finish::Chrome, 0.2, "door ~");
    wipers(b, &[[[0.32, -0.03], [-0.08, 0.10]], [[-0.18, -0.03], [-0.56, 0.17]]], |y, h| if h < 0.0 { let p = FORM.top(1.565 + 0.15 * y * y, y.abs(), 0.004); Vec3::new(y, p.y, p.z) } else { s.at(y / 0.63, h) + Vec3::new(0.0, 0.004, 0.010) }, "scuttle panel");
    // the vent behind the front wheel: a leaning frame, a net, two bars
    b.stage = 7;
    let hole = [[1.262f32, 0.436f32], [1.452, 0.444], [1.488, 0.566], [1.298, 0.560]];
    let vent = |p: Vec3| { let q = r(p); if q.y < 0.5 { 1.0 } else { poly(q.x, q.z, &hole, 0.010) } };
    b.rides("side vent ~", all.keep(vent).offset(0.0015), Finish::Black, 0.2, "front wing ~");
    let edge = rim_of(&all.keep(vent), 240).iter().map(|p| { let q = r(*p); FORM.side(q.x, q.z, 0.003) }).collect::<Vec<_>>();
    b.rides("side vent frame ~", bead(&edge, 0.0052, 0.0045, true), Finish::Chrome, 0.2, "front wing ~");
    let bar = |k: f32| bead(&(0..=12).map(|i| { let t = i as f32 / 12.0; let (a, z) = (Vec2::from(hole[0]).lerp(hole[1].into(), k), Vec2::from(hole[3]).lerp(hole[2].into(), k)); let p = a.lerp(z, t); FORM.side(p.x, p.y, 0.004) }).collect::<Vec<_>>(), 0.0050, 0.0040, false);
    b.rides("side vent bars ~", bar(0.335).with(&bar(0.665)), Finish::Chrome, 0.2, "front wing ~");
    // the scoop's open mouth
    b.stage = 9;
    let (lo, hi) = (|y: f32| FORM.top(0.860, y.abs(), 0.001), |y: f32| FORM.top(0.905, y.abs(), 0.001));
    let mouth = |y: f32, s: f32| { let (p, q) = (lo(y), hi(y)); let wide = (1.0 - (y.abs() / 0.172).powf(6.0)).max(0.0).sqrt(); Vec3::new(y, p.y + (q.y - p.y) * s * wide.max(0.05), p.z - 0.002 - 0.012 * s) };
    b.rides("scoop mouth", Mesh::grid(8, 80, |s, t| mouth(0.168 * (2.0 * t - 1.0), s)).both(), Finish::Black, 0.2, "hood");
    let brow: Vec<Vec3> = (0..=80).map(|i| mouth(0.172 * (i as f32 / 40.0 - 1.0), 1.0) + Vec3::new(0.0, 0.001, 0.004)).collect();
    b.rides("scoop lip", bead(&brow, 0.0055, 0.0040, false), Finish::Paint, 0.2, "hood");
}

const HOOD_AT: f32 = 0.360;

fn cabin(b: &mut Bench, s: &Spider, toe: Vec3) {
    b.stage = 5;
    let fl = s.floor;
    let seat = Bucket { front: c(1.905, HOOD_AT, 0.405), wide: 0.240, tall: 0.490, lean: 0.200, sewn: Sewn::Along, rest: Rest::None, hug: 0.075, kg: 12.0 };
    tub(b, &seat, fl + 0.012, Finish::Leather);
    for x in [2.01, 2.27] {
        for y in [0.23, 0.48] {
            b.bolt("seat shell ~", "floor", c(x, y, fl + 0.02), 8.0);
        }
    }
    lining(b, s);
    let roll: Vec<Vec3> = [[2.570f32, 0.686f32], [2.700, 0.660], [2.774, 0.560], [2.800, 0.20], [2.800, 0.0], [2.800, -0.20], [2.774, -0.560], [2.700, -0.660], [2.570, -0.686]].iter().map(|q| { let p = FORM.top(q[0] + 0.012, q[1].abs() + 0.006, 0.0); c(q[0] - 0.004, q[1], p.y - 0.006) }).collect();
    b.rides("cockpit roll", bead(&path(&roll, 0.02), 0.012, 0.012, false), Finish::Rubber, 0.6, "deck beam");

    // dash: black, a deep padded shelf, flat face
    let low = |y: f32| 0.640 + 0.020 * ease(0.45, 0.65, y.abs());
    let face_x = |y: f32| 1.900 - 0.035 * (y.abs() / 0.65f32).powf(3.0);
    let top = |y: f32| FORM.top(1.812, y.abs().min(0.60), 0.0).y - 0.008;
    let dash = Mesh::grid(80, 130, |a, t| {
        let y = 0.662 * (2.0 * t - 1.0);
        let (h, x, l) = (top(y), face_x(y), low(y));
        let bend = Curve::new(&[[1.700, h - 0.030], [x - 0.095, h - 0.004], [x - 0.030, h + 0.002], [x + 0.010, h - 0.006], [x + 0.022, h - 0.024], [x + 0.008, h - 0.040], [x, h - 0.052], [x, 0.5 * (h + l)], [x, l + 0.026], [x + 0.004, l + 0.010], [x - 0.008, l - 0.002], [x - 0.095, l + 0.004]]);
        let [q, z] = bend.at(bend.len() * a);
        c(q, y, z.min(FORM.top(q, y.abs(), 0.0).y - 0.009))
    });
    b.sheet("dash", dash, Finish::Rubber, 1.6, 6.0, &mild());
    b.weld("dash", "scuttle panel", 0.06, 0.06, 6.0);
    b.weld("dash", "hinge post ~", 0.24, 0.05, 7.0);
    let on = Face { o: c(1.9025, HOOD_AT, 0.752), lean: 0.0 };
    // two pods stand out of the dash before the driver
    let mut k = Board::default();
    let speeds: Vec<String> = (0..=9).map(|i| (i * 20).to_string()).collect();
    let says: Vec<&str> = speeds.iter().map(String::as_str).collect();
    let big = [[-0.078f32, 0.006f32], [0.078, 0.006]];
    k.dial(&Dial { x: big[0][0], y: big[0][1], r: 0.060, sweep: [-2.2, 2.2], marks: 10, steps: 4, says: &says, needle: 0.0, red: 2.0 });
    k.dial(&Dial { x: big[1][0], y: big[1][1], r: 0.060, sweep: [-2.2, 2.2], marks: 9, steps: 5, says: &["0", "10", "20", "30", "40", "50", "60", "70", "80"], needle: 0.0, red: 0.86 });
    k.fit(b, "instruments", on.at(0.0, 0.0, 0.0360), on.out(), "dash");
    let (mut pods, mut rims) = (Mesh::default(), Mesh::default());
    for [x, y] in big {
        pods.add(&turned(on.at(x, y, -0.020), on.out(), &[[0.0, 0.080], [0.040, 0.078], [0.062, 0.074], [0.066, 0.070], [0.054, 0.066]], 72));
        rims.add(&turned(on.at(x, y, 0.034), on.out(), &[[0.0, 0.0675], [0.007, 0.0670], [0.010, 0.0640], [0.006, 0.0600], [0.002, 0.0595]], 72));
    }
    b.rides("instrument pods", pods, Finish::Rubber, 0.8, "dash");
    b.rides("instrument rims", rims, Finish::Chrome, 0.4, "dash");
    // five small dials in one long bright frame in the middle
    let mut k = Board::default();
    let five: [f32; 5] = std::array::from_fn(|i| 0.262 + 0.0545 * i as f32);
    for (x, (text, at)) in five.into_iter().zip([(["0", "50", "100"], 0.05f32), (["C", "", "H"], 0.35), (["12", "", "6"], 0.62), (["E", "", "F"], 0.6), (["C", "", "H"], 0.30)]) {
        k.dial(&Dial { x, y: -0.018, r: 0.0215, sweep: [-1.5, 1.5], marks: 3, steps: 4, says: &text, needle: at, red: 2.0 });
    }
    let long: Vec<Vec2> = (0..120).map(|i| { let (sn, cs) = (i as f32 / 120.0 * TAU).sin_cos(); Vec2::new(0.371 + 0.109 * cs.signum() + 0.034 * cs, -0.018 + 0.034 * sn) }).collect();
    let mid = Vec2::new(0.371, -0.018);
    b.rides("small dial plate", Mesh::grid(8, 120, |a, t| { let q = mid.lerp(long[((t * 120.0).round() as usize) % 120], a); on.at(q.x, q.y, 0.004) }).weld(1e-5).both(), Finish::Black, 0.2, "dash");
    b.rides("small dial frame", bead(&long.iter().map(|q| on.at(q.x, q.y, 0.005)).collect::<Vec<_>>(), 0.0048, 0.0048, true), Finish::Chrome, 0.3, "dash");
    k.fit(b, "small dials", on.at(0.0, 0.0, 0.0050), on.out(), "dash");
    b.rides("small dial rims", five.iter().fold(Mesh::default(), |m, x| m.with(&turned(on.at(*x, -0.018, 0.004), on.out(), &[[0.0, 0.0262], [0.007, 0.0258], [0.010, 0.0240], [0.006, 0.0218], [0.002, 0.0214]], 48))), Finish::Chrome, 0.3, "dash");
    b.rides("dash switches", (0..6).fold(Mesh::default(), |m, i| { let x = 0.276 + 0.038 * i as f32; m.with(&turned(on.at(x, -0.078, 0.0), on.out(), &[[0.0, 0.0065], [0.004, 0.0055], [0.005, 0.0]], 18)).with(&rod(on.at(x, -0.078, 0.004), on.at(x, -0.088, 0.024), 0.0030)) }), Finish::Chrome, 0.2, "dash");
    // the glove box lid, with a round lock
    let onto = |u: f32, v: f32, d: f32| { let y = -0.335 - u; c(face_x(y) + 0.0025 + d, y, 0.735 + v) };
    let lid = ring(&[[-0.150, -0.052], [0.150, -0.052], [0.150, 0.042], [-0.150, 0.042]], 0.012, 0.008);
    let n = lid.len();
    b.rides("glove box lid", Mesh::grid(20, n, |a, t| { let q = lid[((t * n as f32).round() as usize) % n] * a; onto(q.x, q.y, 0.004 - 0.002 * a.powi(8)) }).weld(1e-5).both(), Finish::Rubber, 0.6, "dash");
    b.rides("glove box edge", bead(&lid.iter().map(|q| onto(q.x, q.y, 0.0008)).collect::<Vec<_>>(), 0.0022, 0.0022, true), Finish::Black, 0.1, "dash");
    b.rides("glove box lock", turned(onto(0.0, 0.020, 0.003), on.out(), &[[0.0, 0.0125], [0.006, 0.0115], [0.009, 0.0060], [0.010, 0.0]], 28), Finish::Chrome, 0.1, "dash");

    // a high square tunnel in leather, a thin bright lever
    b.rides("tunnel cover", Mesh::grid(60, 60, |a, t| {
        let x = 1.470 + 1.240 * a;
        let u = (2.0 * t - 1.0) * 2.0;
        let h = 0.500 - 0.050 * ease(2.1, 2.7, x);
        if u.abs() < 1.0 { c(x, 0.098 * u, h - 0.010 * u.powi(4)) } else { let v = u.abs() - 1.0; let y = 0.098 + 0.055 * v; c(x, y * u.signum(), h - 0.010 + (s.floor_at(x, y) + 0.016 - h + 0.010) * v.powf(0.8)) }
    }), Finish::Leather, 2.5, "floor");
    stick(b, c(2.020, 0.0, 0.498), 0.200, (0.020, Finish::Chrome), true, "floor");
    b.rides("ash tray", boxed(c(2.180, 0.0, 0.500), [0.040, 0.009, 0.034], 0.006), Finish::Chrome, 0.2, "floor");
    let p = c(2.200, -0.128, 0.440);
    b.rides("hand brake", rod(p, p + Vec3::new(0.0, 0.110, 0.150), 0.0080).with(&rod(p + Vec3::new(0.0, 0.060, 0.081), p + Vec3::new(0.0, 0.111, 0.151), 0.0115)), Finish::Chrome, 0.6, "floor");

    // wheel: wood on three plain bright arms
    let axis = Vec3::new(0.0, 0.30, -1.0).normalize();
    let hub = c(2.085, HOOD_AT, 0.800);
    let foot = c(1.435, HOOD_AT - 0.01, 0.600);
    helm(b, &Helm { at: hub, axis, r: 0.200, grip: 0.0118, spokes: &[0.0, 1.95, -1.95], broad: 0.024, slot: false, flat: 0.0, rim: Finish::Wood, arms: Finish::Brushed, pad: 0.030 }, foot, toe);
    b.inner("wheel boss", turned(hub - axis * 0.026, axis, &[[0.0, 0.0480], [0.012, 0.0475], [0.018, 0.0430], [0.018, 0.0260]], 56), Finish::Chrome, 0.2, "steering wheel");
    b.bolt_once("steering column", "bulkhead", foot, 9.0);
    b.bolt_once("steering column", "dash", hub - axis * 0.19, 9.0);
    pedals(b, c(1.590, HOOD_AT - 0.105, fl + 0.120), 3, 0.105, "bulkhead");
    let inner = |x: f32, z: f32, d: f32| FORM.side(x, z, -0.050) - Vec3::X * (casing(Vec3::new(x, 0.8, z)) + d);
    let lever = |w: Vec3, e: Vec3| turned(w, Vec3::NEG_X, &[[0.0, 0.021], [0.006, 0.019], [0.009, 0.010], [0.018, 0.009], [0.021, 0.0]], 28).with(&rod(w - Vec3::X * 0.016, w + e, 0.0055)).with(&blob(Vec3::splat(0.0095)).moved(w + e));
    b.rides("window winder ~", lever(inner(2.060, 0.570, 0.002), Vec3::new(-0.026, -0.030, -0.075)), Finish::Chrome, 0.2, "door casing ~");
    b.rides("door pull ~", Mesh::tube(&path(&[inner(2.230, 0.610, 0.0), inner(2.235, 0.606, 0.035), inner(2.310, 0.596, 0.040), inner(2.385, 0.606, 0.035), inner(2.390, 0.610, 0.0)], 0.008), 0.0065, 16), Finish::Chrome, 0.3, "door casing ~");
    let foot = FORM.top(1.740, 0.0, 0.0) + Vec3::Y * 0.002;
    let m = foot + Vec3::new(0.0, 0.110, -0.030);
    b.rides("mirror", boxed(m, [0.090, 0.026, 0.009], 0.010).with(&rod(foot - Vec3::Y * 0.02, m + Vec3::Z * 0.008, 0.005)).with(&boxed(foot, [0.022, 0.004, 0.012], 0.003)), Finish::Black, 0.3, "dash");
    b.rides("mirror face", boxed(m - Vec3::Z * 0.0092, [0.085, 0.021, 0.001], 0.001), Finish::Mirror, 0.05, "dash");
}

/// Twelve small cylinders in two rows leaning 30 degrees out, one camshaft over each, three twin
/// carburettors between them. `front` is the crank pulley's place; returns where the block ends.
fn twelve(b: &mut Bench, front: Vec3) -> f32 {
    b.stage = 4;
    let e = "engine";
    let long = 0.640f32;
    let o = |du: f32, y: f32, h: f32| front + Vec3::new(y, h, -du);
    let mid = 0.070 + 0.5 * long;
    let lean = |s: f32, out: f32, up: f32, du: f32| { let (sn, cs) = 30f32.to_radians().sin_cos(); o(du, s * (up * sn + out * cs), up * cs - out * sn) };
    let slab = |s: f32, up: f32, half: [f32; 3], r: f32| boxed(Vec3::ZERO, half, r).turned(Quat::from_rotation_z(-s * 30f32.to_radians())).moved(lean(s, 0.0, up, mid));
    let both = |f: &dyn Fn(f32) -> Mesh| f(1.0).with(&f(-1.0));
    // the crankcase is ribbed across, the banks are plain
    let ribs = (0..7).fold(Mesh::default(), |m, i| m.with(&boxed(o(0.095 + 0.098 * i as f32, 0.0, 0.0), [0.150, 0.066, 0.005], 0.003)));
    b.lump("engine block", boxed(o(mid, 0.0, 0.005), [0.140, 0.078, 0.5 * long], 0.02).with(&ribs).with(&both(&|s| slab(s, 0.150, [0.064, 0.100, 0.5 * long], 0.010))), Finish::Alloy, 98.0, e);
    let fins = (0..11).fold(Mesh::default(), |m, i| m.with(&boxed(o(0.110 + 0.056 * i as f32, 0.0, -0.105), [0.126, 0.040, 0.0025], 0.0015)));
    b.lump("oil pan", boxed(o(mid, 0.0, -0.100), [0.118, 0.042, 0.46 * long], 0.02).with(&fins), Finish::Alloy, 9.0, e);
    b.lump("cylinder head left", slab(1.0, 0.286, [0.080, 0.038, 0.5 * long], 0.008), Finish::Alloy, 17.0, e);
    b.lump("cylinder head right", slab(-1.0, 0.286, [0.080, 0.038, 0.5 * long], 0.008), Finish::Alloy, 17.0, e);
    for (n, s) in [("left", 1.0f32), ("right", -1.0)] {
        // a long narrow cover, stepped over the rockers
        b.lump(&format!("cam cover {n}"), slab(s, 0.345, [0.066, 0.024, 0.49 * long], 0.012).with(&slab(s, 0.372, [0.036, 0.022, 0.47 * long], 0.016)), Finish::Black, 2.2, e);
        let nuts = (0..8).fold(Mesh::default(), |m, i| { let u = 0.090 + 0.0856 * i as f32; let d = (lean(s, 0.0, 1.0, 0.0) - lean(s, 0.0, 0.0, 0.0)).normalize(); [-0.054f32, 0.054].iter().fold(m, |m, v| m.with(&turned(lean(s, *v, 0.366, u), d, &[[0.0, 0.0080], [0.007, 0.0075], [0.010, 0.0045], [0.014, 0.0]], 14))) });
        b.inner(&format!("cam cover nuts {n}"), nuts, Finish::Chrome, 0.2, e);
        let mut pipes = Mesh::default();
        for i in 0..6 {
            let u = 0.115 + 0.106 * i as f32;
            let end = o(mid + 0.10 + 0.045 * i as f32, 0.262 * s, 0.040 - 0.010 * i as f32);
            pipes.add(&Mesh::tube(&path(&[lean(s, 0.078, 0.280, u), lean(s, 0.125, 0.262, u + 0.010), end], 0.012), 0.0165, 14));
        }
        pipes.add(&Mesh::tube(&path(&[o(mid + 0.05, 0.262 * s, 0.032), o(mid + 0.26, 0.262 * s, 0.000), o(mid + 0.38, 0.240 * s, -0.030)], 0.012), 0.030, 18));
        b.lump(&format!("exhaust manifold {n}"), pipes, Finish::Steel, 5.0, e);
        // plugs outside, their leads in one tube back to a distributor on the end of the camshaft
        let mut leads = Mesh::default();
        for i in 0..6 {
            let u = 0.115 + 0.106 * i as f32;
            leads.add(&Mesh::tube(&path(&[lean(s, 0.080, 0.305, u + 0.03), lean(s, 0.104, 0.326, u + 0.03), lean(s, 0.088, 0.352, u + 0.05)], 0.008), 0.0036, 8));
        }
        leads.add(&Mesh::tube(&path(&[lean(s, 0.088, 0.352, 0.13), lean(s, 0.088, 0.352, 0.066 + long), lean(s, 0.0, 0.360, 0.120 + long)], 0.012), 0.0095, 12));
        b.inner(&format!("plug leads {n}"), leads, Finish::Rubber, 0.4, e);
        b.lump(&format!("distributor {n}"), turned(lean(s, 0.0, 0.335, 0.070 + long), Vec3::NEG_Z, &[[0.0, 0.0], [0.0, 0.030], [0.030, 0.032], [0.040, 0.044], [0.072, 0.044], [0.084, 0.030], [0.086, 0.0]], 32), Finish::Black, 1.4, e);
    }
    b.lump("timing cover", boxed(o(0.045, 0.0, 0.060), [0.135, 0.130, 0.026], 0.02).with(&both(&|s| boxed(Vec3::ZERO, [0.062, 0.150, 0.026], 0.02).turned(Quat::from_rotation_z(-s * 30f32.to_radians())).moved(lean(s, 0.0, 0.190, 0.045)))), Finish::Alloy, 9.0, e);
    // the vee: one plenum, three carburettors of two throats, a long black box of air
    let mut inlet = boxed(o(mid, 0.0, 0.232), [0.052, 0.022, 0.44 * long], 0.012);
    let mut pots = Mesh::default();
    for i in 0..3 {
        let u = mid + 0.195 * (i as f32 - 1.0);
        for s in [-1.0f32, 1.0] {
            for k in [-0.048f32, 0.048] {
                inlet.add(&Mesh::tube(&path(&[o(u + 0.4 * k, 0.020 * s, 0.236), lean(s, -0.078, 0.286, u + k)], 0.01), 0.0175, 12));
            }
            pots.add(&turned(o(u, 0.026 * s, 0.306), Vec3::Y, &[[0.0, 0.0225], [0.032, 0.0225], [0.036, 0.0290], [0.039, 0.0240]], 28));
        }
        pots.add(&boxed(o(u, 0.0, 0.280), [0.062, 0.028, 0.040], 0.008).with(&boxed(o(u - 0.046, 0.0, 0.276), [0.034, 0.022, 0.016], 0.008)));
    }
    b.lump("inlet manifold", inlet, Finish::Alloy, 6.0, e);
    b.lump("carburettors", pots, Finish::Alloy, 7.5, e);
    b.lump("air cleaner", boxed(o(mid, 0.0, 0.372), [0.088, 0.027, 0.46 * long], 0.026).with(&turned(o(mid, 0.0, 0.398), Vec3::Y, &[[0.0, 0.020], [0.004, 0.018], [0.007, 0.0]], 24)), Finish::Black, 3.0, e);
    let pulley = |c: Vec3, r: f32| turned(c, -Vec3::Z, &[[0.0, 0.0], [0.0, r], [0.006, r], [0.010, r - 0.008], [0.014, r], [0.022, r], [0.022, 0.0]], 40);
    b.lump("crank pulley", pulley(front, 0.070).with(&pulley(o(0.0, 0.0, 0.180), 0.055)).with(&turned(o(0.020, 0.0, 0.180), -Vec3::Z, &[[0.0, 0.050], [0.020, 0.048], [0.024, 0.0]], 28)), Finish::Black, 4.0, e);
    b.lump("alternator", turned(o(0.004, -0.205, 0.060), -Vec3::Z, &[[0.0, 0.0], [0.0, 0.034], [0.020, 0.034], [0.026, 0.050], [0.170, 0.050], [0.182, 0.036], [0.182, 0.0]], 32), Finish::Black, 7.0, e);
    let belt: Vec<Vec3> = path(&[o(0.010, -0.066, -0.024), o(0.010, 0.0, -0.070), o(0.010, 0.068, 0.010), o(0.010, 0.054, 0.186), o(0.010, 0.0, 0.234), o(0.010, -0.050, 0.205), o(0.010, -0.236, 0.074), o(0.010, -0.222, 0.030), o(0.010, -0.066, -0.024)], 0.008);
    b.inner("fan belt", bead(&belt, 0.0048, 0.0048, true), Finish::Rubber, 0.2, e);
    let mut fan = turned(o(-0.004, 0.0, 0.180), Vec3::Z, &[[0.0, 0.036], [0.024, 0.036], [0.028, 0.0]], 24);
    for i in 0..4 {
        fan.add(&Mesh::grid(8, 6, |a, t| Vec3::new((t - 0.5) * (0.060 + 0.02 * a), 0.032 + 0.118 * a, (t - 0.5) * 0.034)).thick(0.0018).turned(Quat::from_rotation_z(i as f32 * TAU / 4.0)).moved(o(-0.020, 0.0, 0.180)));
    }
    b.inner("fan", fan, Finish::Black, 1.6, e);
    for (n, s) in [("oil filter left", 1.0f32), ("oil filter right", -1.0)] {
        b.lump(n, turned(o(0.066, 0.105 * s, 0.150), Vec3::new(0.0, 0.25, 1.0).normalize(), &[[0.0, 0.0], [0.0, 0.036], [0.010, 0.042], [0.090, 0.042], [0.102, 0.032], [0.104, 0.0]], 32), Finish::Red, 0.8, e);
    }
    b.lump("starter", rod(o(mid + 0.10, 0.175, -0.030), o(mid + 0.32, 0.175, -0.030), 0.040), Finish::Black, 7.0, e);
    r(o(0.070 + long, 0.0, 0.0)).x
}

fn make() -> (Vec<Piece>, Vec<Fix>) {
    let mut b = Bench::default();
    let k = coat();
    let s = &k.on;
    s.build(&mut b);
    let up = 0.360;
    let end = twelve(&mut b, c(0.590, 0.0, up));
    s.gears(&mut b, end, up, 0.95);
    s.bay(&mut b, 0.230);
    let toe = s.front_legs(&mut b, 0.150);
    s.live_axle(&mut b, up, 0.150, 0.95);
    s.exhausts(&mut b, [0.180, up], 0.240, [4.130, 0.400, 0.262]);
    // two hangers a side carry the heavier twin tips
    for f in &mut b.fixes {
        if let Fix::Pin { a, strength, .. } = f && (a.starts_with("silencer") || a.starts_with("exhaust pipe")) {
            *strength *= 2.5;
        }
    }
    // each silencer ends in two pipes side by side
    for p in b.parts.iter_mut().filter(|p| p.name.starts_with("exhaust tip")) {
        p.mesh = p.mesh.clone().moved(Vec3::X * 0.030).with(&p.mesh.clone().moved(Vec3::X * -0.030));
    }
    s.tank(&mut b, c(3.270, 0.0, 0.670), [0.360, 0.080, 0.110], FORM.top(3.110, 0.400, -0.05), 60.0, "boot floor");
    wired(&mut b, s, c(3.590, 0.0, 0.550));
    let m = k.dress(&mut b);
    face(&mut b, &m.nose);
    stern_parts(&mut b, &m.tail);
    trim(&mut b, &m.all);
    folded_roof(&mut b, s, 2.900, 0.500, 12.0);
    cabin(&mut b, s, toe);
    b.bolt("hood frame", "nose panel", FORM.top(0.615, 0.20, -0.020), 10.0);
    b.bolt("hood frame", "scuttle panel", FORM.top(1.550, 0.32, -0.020), 12.0);
    b.bolt("boot lid frame", "deck panel", FORM.top(3.200, 0.36, -0.020), 12.0);
    b.bolt("boot lid frame", "tail panel", FORM.back(0.20, 0.648, -0.020), 9.0);
    b.done()
}
