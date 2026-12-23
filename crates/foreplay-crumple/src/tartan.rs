// SPDX-License-Identifier: MPL-2.0
//! Tartan: an open two-seater of 1963 with a moulded body on a steel frame. A wide low mouth under a
//! fluted bright lip, lamps out on the wing tips, a brow sweeping back from each wheel, fins with
//! upright lamp towers, and a small vee-eight. Its proportions are read off photographs, the slant
//! of the side view taken out by the known wheelbase.

use crate::damask_cabin::Board as Face;
use crate::damask_v2::ring;
use crate::fascia::{Board, Dial};
use crate::kit::{Bench, Car, Drives, Finish, Piece, Trim, Tyre, blob, boxed, bullet, ellipse, rod, turned};
use crate::rig::Fix;
use crate::shape::{Curve, Mesh, ease, path};
use crate::spider::{Coat, Screen, Spider, headlamp, horn, lining, teeth, tub, wired};
use crate::tailor::*;
use crate::works::{bead, glide, rim_of, smooth_max};
use bevy_math::{Vec2, Vec3};
use std::f32::consts::TAU;

pub const CAR: Car = Car {
    name: "tartan",
    trim: Trim { paint: [0.360, 0.008, 0.008], second: [0.80, 0.80, 0.78], metal: 0.0, seats: [0.330, 0.150, 0.050], carpet: [0.110, 0.014, 0.012] },
    weighs: 1010.0,
    drives: Drives { low: true, top_speed: 54.0, to_sixty: 8.8, grip: 0.80, front_drive: 0.0, redline_rpm: 6000.0, drag_area: 0.76, spring: 21_000.0 },
    make,
};

const FORM: Form = Form { skin: body, axle: 0.700, rear: 3.037, tail: 3.985 };
const TYRE: Tyre = Tyre { r: 0.330, wide: 0.158, bead: 0.1905, hub: 0.321, blocks: false };

fn c(x: f32, y: f32, z: f32) -> Vec3 { FORM.c(x, y, z) }
fn r(p: Vec3) -> Vec3 { FORM.r(p) }

fn plan(x: f32) -> f32 {
    glide(&[[0.0, 0.610], [0.10, 0.662], [0.25, 0.706], [0.45, 0.734], [0.70, 0.742], [1.10, 0.734], [1.50, 0.723], [2.00, 0.722], [2.50, 0.732], [3.00, 0.742], [3.40, 0.734], [3.70, 0.720], [3.985, 0.704]], x)
}
fn nose(y: f32, z: f32) -> f32 {
    glide(&[[0.18, 0.380], [0.24, 0.220], [0.31, 0.090], [0.38, 0.022], [0.46, 0.0], [0.54, 0.014], [0.60, 0.058], [0.67, 0.135], [0.75, 0.235], [0.85, 0.420]], z) + 0.135 * (y / 0.60).abs().powf(2.4) + 0.12 * ease(0.62, 0.76, y)
}
/// The wing reaches forward to a flat end round the lamp.
fn snout(y: f32, z: f32) -> f32 {
    let x = nose(y, z);
    let d = Vec2::new(y - LAMP[0], z - LAMP[1]).length();
    x + (0.262 + 0.03 * (z - LAMP[1]) / 0.1 * 0.4 - x) * ease(0.165, 0.112, d)
}
fn tail(y: f32, z: f32) -> f32 {
    glide(&[[0.18, 3.560], [0.24, 3.760], [0.30, 3.870], [0.38, 3.905], [0.55, 3.930], [0.70, 3.962], [0.82, 3.985]], z) - 0.045 * (y / 0.70).powi(2)
}
/// The middle of the car seen from the side, and the tops of the wings.
fn middle(x: f32) -> f32 {
    glide(&[[0.0, 0.500], [0.05, 0.560], [0.14, 0.618], [0.30, 0.680], [0.50, 0.732], [0.75, 0.784], [1.05, 0.838], [1.30, 0.874], [1.52, 0.900], [1.68, 0.910], [2.60, 0.892], [2.80, 0.888], [3.10, 0.880], [3.35, 0.858], [3.58, 0.808], [3.75, 0.738], [3.87, 0.660], [3.96, 0.580]], x)
}
fn crest(x: f32) -> f32 {
    glide(&[[0.0, 0.560], [0.12, 0.700], [0.22, 0.786], [0.36, 0.804], [0.70, 0.809], [1.10, 0.804], [1.50, 0.798], [1.86, 0.784], [2.20, 0.772], [2.46, 0.770], [2.53, 0.784], [2.61, 0.816], [2.72, 0.826], [3.20, 0.826], [3.70, 0.816], [3.985, 0.804]], x)
}
fn deck(x: f32, y: f32) -> f32 {
    let fall = glide(&[[0.0, 0.050], [0.4, 0.074], [1.0, 0.078], [1.6, 0.062], [2.6, 0.050], [3.1, 0.054], [3.7, 0.046]], x);
    let dome = middle(x) - fall * (y / 0.42).powi(2);
    let out = glide(&[[0.0, 0.560], [0.3, 0.592], [1.0, 0.590], [1.8, 0.600], [2.6, 0.640], [3.2, 0.655], [3.985, 0.655]], x);
    let sharp = glide(&[[0.0, 2.6], [1.8, 1.4], [2.5, 1.2], [2.9, 3.5], [3.5, 6.0], [3.985, 6.5]], x);
    smooth_max(dome, crest(x) - sharp * (y - out).powi(2), 0.045)
}
/// The brows: the skin below stands out from the skin above along two sweeping lines.
fn brow(x: f32, z: f32) -> f32 {
    let one = |line: &[[f32; 2]], grow: [f32; 2], fade: [f32; 2]| {
        let d = z - glide(line, x);
        0.034 * ease(grow[0], grow[1], x) * ease(fade[1], fade[0], x) * ease(0.012, -0.020, d) * ease(-0.46, -0.05, d)
    };
    one(&[[0.28, 0.520], [0.36, 0.612], [0.48, 0.690], [0.62, 0.730], [0.78, 0.737], [0.98, 0.715], [1.20, 0.660], [1.40, 0.594], [1.56, 0.530]], [0.24, 0.40], [1.05, 1.56])
        .max(one(&[[2.60, 0.500], [2.68, 0.600], [2.80, 0.684], [2.94, 0.728], [3.10, 0.735], [3.30, 0.716], [3.55, 0.664], [3.78, 0.596], [3.96, 0.530]], [2.58, 2.74], [3.40, 3.94]))
}
fn side(x: f32, z: f32) -> f32 {
    let d = z - 0.520;
    let mid = ease(1.20, 1.70, x);
    let up = 1.0 - 0.75 * ease(2.7, 3.7, x) - 0.5 * ease(0.7, 0.2, x);
    let lean = if d > 0.0 { ((0.20 - 0.10 * mid) * d + (0.95 - 0.55 * mid) * d * d) * up } else { 0.42 * d * d };
    plan(x) - lean + brow(x, z)
}
fn body(q: Vec3) -> f32 {
    let soft = glide(&[[0.0, 0.06], [0.36, 0.065], [0.6, 0.11], [1.0, 0.12], [1.6, 0.090], [2.1, 0.065], [2.5, 0.065], [2.8, 0.060], [3.4, 0.045], [3.98, 0.035]], q.x);
    let shell = smooth_max((q.y - side(q.x, q.z)) * 0.90, (q.z - deck(q.x, q.y)) * 0.88, soft);
    let ends = (snout(q.y, q.z) - q.x).max(q.x - tail(q.y, q.z)) * 0.76;
    smooth_max(shell, ends, 0.050 - 0.028 * ease(1.0, 3.0, q.x))
}

fn arch(q: Vec3) -> f32 {
    if q.y < 0.46 { return 0.3; }
    let one = |x: f32, a: f32| {
        let d = Vec2::new(q.x - x, q.z - 0.305);
        if d.y > 0.0 { d.length() - a } else { d.x.abs() - a + 0.04 * d.y.abs() }
    };
    one(FORM.axle, 0.380).min(one(FORM.rear, 0.366))
}
fn low(x: f32) -> f32 {
    glide(&[[0.0, 0.270], [0.31, 0.240], [1.08, 0.208], [2.67, 0.208], [3.42, 0.240], [3.70, 0.275], [3.98, 0.330]], x)
}
fn hood(q: Vec3) -> f32 {
    if q.z < 0.62 || q.x > 1.8 { return 1.0; }
    poly(q.x, q.y, &[[0.355, -0.2], [0.360, 0.080], [0.400, 0.210], [0.490, 0.325], [0.640, 0.410], [0.900, 0.458], [1.320, 0.496], [1.450, 0.470], [1.490, 0.330], [1.500, -0.2]], 0.030)
}
fn scuttle(q: Vec3) -> f32 {
    if q.z < 0.62 || !(1.2..2.0).contains(&q.x) { return 1.0; }
    square(q.x, q.y, [1.405, -0.6], [1.92, 0.585], 0.010)
}
fn cockpit(q: Vec3) -> f32 {
    if q.z < 0.66 || !(1.5..3.0).contains(&q.x) { return 1.0; }
    poly(q.x, q.y, &[[1.740, -0.2], [1.745, 0.20], [1.770, 0.40], [1.815, 0.545], [1.890, 0.622], [2.10, 0.636], [2.44, 0.634], [2.560, 0.600], [2.625, 0.500], [2.640, 0.200], [2.640, -0.2]], 0.030)
}
fn door(q: Vec3) -> f32 {
    if q.y < 0.45 { return 1.0; }
    poly(q.x, q.z, &[[1.592, 0.310], [1.590, 0.560], [1.606, 0.650], [1.655, 0.722], [1.745, 0.782], [1.835, 0.960], [2.474, 0.960], [2.474, 0.310], [2.430, 0.258], [1.636, 0.258]], 0.014)
}
fn boot(q: Vec3) -> f32 {
    if q.x < 2.8 { return 1.0; }
    poly(q.x, q.y, &[[2.985, -0.2], [2.985, 0.480], [3.040, 0.535], [4.20, 0.528], [4.20, -0.2]], 0.020).max(0.572 - q.z)
}
fn deck_panel(q: Vec3) -> f32 {
    if q.z < 0.70 { return 1.0; }
    square(q.x, q.y, [2.50, -0.6], [3.09, 0.570], 0.010)
}
fn front(q: Vec3) -> f32 {
    if q.x > 1.0 { return 1.0; }
    (q.x - 0.330).min((q.y - 0.440).max(q.x - 0.700))
}
fn stern(q: Vec3) -> f32 {
    if q.x < 3.0 { return 1.0; }
    3.560 - q.x
}
/// A plain panel over a pocket with a slanting mouth.
fn casing(q: Vec3) -> f32 {
    let along = ease(1.72, 1.76, q.x) * ease(2.42, 2.38, q.x);
    let line = 0.470 + 0.110 * ease(1.75, 2.30, q.x);
    0.022 * along * ease(line + 0.006, line - 0.006, q.z) * ease(0.300, 0.330, q.z) + 0.005 * along * ease(0.008, 0.003, (q.z - 0.640).abs())
}

fn coat() -> Coat {
    Coat {
        on: Spider {
            form: FORM, front: 0.290, wall: 1.320, hinge: 1.555, post: 2.415, seat: 2.560, back: 3.780, floor: 0.250, cowl: 0.880, belt: 0.790, boot: 0.470, brow: 0.580,
            rails: [[0.320, 0.370], [0.360, 0.226], [0.400, 0.430]], rail: [0.030, 0.042], round: false, rail_mm: 2.6, tunnel: 0.130, track: [1.270, 1.219], tyre: TYRE,
            inner: (grp, 3.0), kg: 0.78, bumpers: [[-0.020, 0.335, 0.375], [3.975, 0.490, 0.385]],
        },
        cell: 0.0078, wide: 0.86, high: 1.00, arch, low, nose: front, hood, scuttle, cockpit, door, boot, deck: deck_panel, tail: stern, cloth: (grp, 2.8), kg: 0.86, casing, flush: true, winds: true,
    }
}

fn screen() -> Screen<'static> {
    static LINES: std::sync::LazyLock<[Vec<Vec3>; 2]> = std::sync::LazyLock::new(|| [
        [[1.585, 0.0], [1.600, 0.20], [1.645, 0.38], [1.720, 0.530], [1.835, 0.630]].map(|[x, y]| { let p = FORM.top(x, y, 0.0); Vec3::new(p.x, p.y + 0.010, p.z) }).to_vec(),
        [[1.850, 0.0, 1.266], [1.858, 0.20, 1.262], [1.884, 0.36, 1.246], [1.920, 0.480, 1.214], [1.946, 0.545, 1.170], [1.952, 0.572, 1.120]].map(|[x, y, z]| c(x, y, z)).to_vec(),
    ]);
    Screen { foot: &LINES[0], head: &LINES[1], swell: 0.012, bars: [0.0085, 0.0095, 0.0105], frame: Finish::Chrome, leg: Some(c(1.640, 0.575, 0.715)) }
}

const LIP: [[f32; 2]; 6] = [[0.0, 0.546], [0.15, 0.543], [0.30, 0.530], [0.43, 0.506], [0.53, 0.476], [0.590, 0.440]];
const LAMP: [f32; 2] = [0.592, 0.682];

fn nose_at(y: f32, z: f32) -> f32 { r(FORM.front(y.abs(), z, 0.0)).x }

fn face(b: &mut Bench, nose: &Mesh) {
    let skin = grp();
    let lip = |y: f32| glide(&LIP, y.abs());
    let foot = |y: f32| 0.376 + 0.055 * (y.abs() / 0.585).powi(4);
    let mouth = |p: Vec3| { let q = r(p); (q.z - lip(q.y)).max(foot(q.y) - q.z).max(q.y - 0.584).max(q.x - 0.30) };
    let lamp = |p: Vec3| { let q = r(p); (Vec2::new(q.y - LAMP[0], q.z - LAMP[1]).length() - 0.092).max(q.x - 0.55) };
    b.stage = 7;
    b.sheet("nose panel", nose.drop(mouth).drop(lamp).both(), Finish::Paint, 2.8, 8.0, &skin);
    let d = Vec3::new(0.03, 0.0, 1.0).normalize();
    headlamp(b, c(0.268, LAMP[0], LAMP[1]), d, 0.170, "nose panel");
    // a little bright torpedo with a lamp in its nose on the top of each wing
    let p = FORM.top(0.365, LAMP[0], 0.0);
    b.rides("side lamp ~", Mesh::block(Vec3::new(0.026, 0.017, 0.058), 0.016).moved(p + Vec3::Y * 0.012), Finish::Chrome, 0.1, "front wing ~");
    b.rides("side lamp glass ~", blob(Vec3::new(0.021, 0.013, 0.012)).moved(p + Vec3::new(0.0, 0.013, 0.056)), Finish::LampGlass, 0.02, "front wing ~");

    // the mouth: a box, egg crate, a broad fluted lip above and a thin moulding below
    b.stage = 8;
    let rim = rim_of(&nose.keep(mouth).both(), 480);
    b.sheet("grille box", funnel(&rim, c(0.0, 0.0, 0.45), [0.03, 0.05], Vec3::NEG_Z, 0.003, 0.080), Finish::Black, 1.2, 1.2, &plastic());
    let deep = |y: f32, z: f32| nose_at(y, z) + 0.022;
    b.sheet("grille back", Mesh::grid(14, 80, |s, t| { let y = 0.555 * (2.0 * t - 1.0); let (a, z) = (foot(y) + 0.006, lip(y) - 0.006); let h = a + (z - a) * s; c(deep(y, h) + 0.045, y, h) }), Finish::Black, 1.2, 0.8, &mild());
    let mut bars = Mesh::default();
    for i in 0..23 {
        let y = 0.0445 * (i as f32 - 11.0);
        bars.add(&bead(&(0..=14).map(|k| { let z = foot(y) + (lip(y) - foot(y)) * k as f32 / 14.0; c(deep(y, z), y, z) }).collect::<Vec<_>>(), 0.0034, 0.0065, false));
    }
    for i in 0..5 {
        let z = 0.397 + 0.0290 * i as f32;
        let w = (0..120).map(|k| 0.0048 * k as f32).take_while(|y| lip(*y) > z && foot(*y) < z).last().unwrap_or(0.0);
        bars.add(&Mesh::sweep(&(0..=60).map(|k| { let y = w * (k as f32 / 30.0 - 1.0); c(deep(y, z) - 0.001, y, z) }).collect::<Vec<_>>(), &ellipse(0.0070, 0.0030, 12), true, false, |_| Vec3::Y, bullet));
    }
    b.rides("grille bars", bars, Finish::Brushed, 1.5, "grille back");
    let hood = Mesh::grid(26, 900, |s, t| {
        let y = 0.592 * (2.0 * t - 1.0);
        let tall = 0.052 * (1.0 - 0.72 * (y.abs() / 0.592).powi(3));
        let z = lip(y) - 0.006 + tall * s;
        let flute = 0.0024 * teeth((y / 0.592 + 1.0) * 0.5 * TAU, 58.0) * (s * std::f32::consts::PI).sin().max(0.0).sqrt() * ease(0.585, 0.50, y.abs());
        FORM.front(y.abs(), z, 0.004 + 0.020 * (s * std::f32::consts::PI).sin().max(0.0).powf(0.7) * (1.0 - 0.5 * (y.abs() / 0.592).powi(2)) + flute) * Vec3::new(if y < 0.0 { -1.0 } else { 1.0 }, 1.0, 1.0)
    });
    b.rides("grille lip", hood.both(), Finish::Chrome, 1.2, "nose panel");
    b.rides("grille moulding", bead(&rim.iter().map(|p| *p + Vec3::Z * 0.002).collect::<Vec<_>>(), 0.0050, 0.0050, true), Finish::Chrome, 0.4, "nose panel");
    // two strokes that meet low in the middle
    let stroke = |s: f32| { let l: Vec<Vec3> = (0..=12).map(|i| { let t = i as f32 / 12.0; let (y, z) = (-0.004 + 0.158 * t, 0.416 + 0.116 * t); c(deep(y, z) - 0.024, y * s, z) }).collect(); Mesh::sweep(&l, &[[-0.018, 0.0], [0.0, 0.013], [0.018, 0.0], [0.0, -0.005]].map(Vec2::from), true, false, |_| Vec3::Y, |t| 0.75 + 0.35 * t) };
    b.rides("grille strokes", stroke(1.0).with(&stroke(-1.0)), Finish::Chrome, 0.4, "grille back");
    // round lamps in the corners of the mouth
    let p = c(nose_at(0.515, 0.440) + 0.004, 0.515, 0.440);
    let d = Vec3::new(0.25, 0.0, 1.0).normalize();
    b.rides("turn lamp bowl ~", turned(p - d * 0.028, d, &[[0.0, 0.0], [0.004, 0.018], [0.026, 0.029]], 40).flipped(), Finish::Mirror, 0.05, "grille back");
    b.rides("turn lamp lens ~", turned(p, d, &[[0.0, 0.0290], [0.010, 0.0270], [0.018, 0.0190], [0.021, 0.0]], 48), Finish::AmberLens, 0.05, "grille back");
    b.rides("turn lamp ring ~", turned(p - d * 0.012, d, &[[0.0, 0.0360], [0.012, 0.0355], [0.017, 0.0320], [0.012, 0.0285]], 48), Finish::Chrome, 0.05, "grille back");
    for (x, y, reach, kn) in [("nose panel", "front wing ~", 0.03, 7.0), ("nose panel", "radiator support", 0.26, 9.0), ("nose panel", "inner wing ~", 0.10, 5.0), ("grille box", "nose panel", 0.04, 3.0), ("grille back", "grille box", 0.07, 3.0)] {
        b.weld(x, y, reach, 0.05, kn);
    }
    let l = [[0.236f32, 0.768f32], [0.140, 0.735], [0.070, 0.660], [0.018, 0.540], [-0.022, 0.360], [-0.040, 0.180], [-0.046, 0.0]];
    blade(b, "front bumper", &l, 0.372, "nose panel");
    let line = [[-0.022f32, 0.272f32], [-0.052, 0.290], [-0.070, 0.330], [-0.076, 0.390], [-0.070, 0.450], [-0.050, 0.492], [-0.024, 0.505]].map(|[x, z]| c(x, 0.335, z));
    b.sheet("front overrider ~", horn(&line, [0.0250, 0.0290]), Finish::Chrome, 2.0, 1.5, &hot());
    b.weld("front overrider ~", "front bumper", 0.05, 0.03, 10.0);
}

/// A slim curved blade from corner to corner; `l` are its places on the left half, (x, y), from the
/// corner inward.
fn blade(b: &mut Bench, name: &str, l: &[[f32; 2]], z: f32, skin: &str) {
    let mut line: Vec<Vec3> = l.iter().map(|p| c(p[0], p[1], z)).collect();
    line.extend(l.iter().rev().skip(1).map(|p| c(p[0], -p[1], z)));
    let line = path(&line, 0.012);
    let section: Vec<Vec2> = (0..28).map(|i| { let (s, k) = (i as f32 / 28.0 * TAU).sin_cos(); Vec2::new(0.019 * s.signum() * s.abs().powf(0.9), 0.041 * k.signum() * k.abs().powf(0.9)) }).collect();
    let end = |t: f32| { let e = (t.min(1.0 - t) / 0.035).min(1.0); 0.55 + 0.45 * (1.0 - (1.0 - e).powi(2)).max(0.0).sqrt() };
    let m = Mesh::sweep(&line, &section, true, false, |_| Vec3::Y, end);
    b.sheet(name, m, Finish::Chrome, 2.2, 7.0, &hot());
    b.weld(name, &format!("{name} bracket ~"), 0.07, 0.03, 14.0);
    b.weld(name, skin, 0.07, 0.08, 3.0);
}

fn stern_parts(b: &mut Bench, tail: &Mesh) {
    b.stage = 7;
    b.sheet("tail panel", tail.both(), Finish::Paint, 2.8, 7.0, &grp());
    // the lamp towers: a bright plate from the tip of the fin down, a round lamp above and below, a
    // square glass between them
    let at = |u: f32, v: f32, d: f32| { let p = FORM.back(0.648 + u, v, 0.0); p - Vec3::Z * d };
    let half = |v: f32| 0.046 - 0.026 * ease(0.735, 0.800, v);
    let (lo, hi) = (0.470f32, 0.788f32);
    let tower: Vec<Vec3> = (0..=30).map(|i| { let v = lo + (hi - lo) * i as f32 / 30.0; at(-half(v), v, 0.006) }).chain((0..=30).rev().map(|i| { let v = lo + (hi - lo) * i as f32 / 30.0; at(half(v).min(0.036), v, 0.006) })).collect();
    b.rides("tail lamp tower ~", Mesh::grid(60, 14, |s, t| { let v = lo + (hi - lo) * s; let h = half(v); at(-h + (h + h.min(0.036)) * t, v, 0.008) }).both(), Finish::Silver, 0.5, "tail panel");
    b.rides("tail lamp edge ~", bead(&tower, 0.0045, 0.0060, true), Finish::Chrome, 0.2, "tail panel");
    for (n, v, f) in [("upper", 0.692f32, Finish::RedLens), ("lower", 0.538, Finish::RedLens)] {
        let p = at(-0.004, v, 0.006);
        let d = Vec3::new(0.04, 0.10, -1.0).normalize();
        b.rides(&format!("{n} tail lamp bowl ~"), turned(p + d * 0.003, d, &[[0.0, 0.0], [0.002, 0.0350]], 40), Finish::Mirror, 0.05, "tail panel");
        let lens = Mesh::grid(30, 72, |s, t| { let (sn, cs) = (t * TAU).sin_cos(); let q = 0.0350 * s; Vec3::new(0.026 - 10.0 * q * q + 0.0007 * (q * 1500.0).sin() * ease(0.008, 0.012, q), q * cs, q * sn) }).turned(bevy_math::Quat::from_rotation_arc(Vec3::X, d)).moved(p);
        b.rides(&format!("{n} tail lamp lens ~"), lens, f, 0.1, "tail panel");
        b.rides(&format!("{n} tail lamp ring ~"), turned(p, d, &[[0.0, 0.0415], [0.012, 0.0410], [0.017, 0.0380], [0.013, 0.0345]], 56), Finish::Chrome, 0.1, "tail panel");
    }
    b.rides("tail reflector ~", Mesh::grid(10, 12, |s, t| at(-0.034 + 0.062 * t, 0.597 + 0.036 * s, 0.012)).both(), Finish::Red, 0.05, "tail panel");
    // lock and badge place on the middle panel
    let p = FORM.back(0.0, 0.522, 0.0);
    b.rides("boot lock", turned(p, Vec3::NEG_Z, &[[0.0, 0.021], [0.007, 0.020], [0.010, 0.014], [0.006, 0.010], [0.008, 0.0]], 40), Finish::Chrome, 0.1, "tail panel");
    let l = [[3.700f32, 0.772f32], [3.840, 0.764], [3.925, 0.730], [3.972, 0.650], [3.994, 0.480], [4.004, 0.250], [4.008, 0.0]];
    blade(b, "rear bumper", &l, 0.385, "tail panel");
    let line = [[3.978f32, 0.272f32], [4.010, 0.290], [4.030, 0.330], [4.036, 0.400], [4.030, 0.470], [4.006, 0.522], [3.976, 0.536]].map(|[x, z]| c(x, 0.490, z));
    b.sheet("rear overrider ~", horn(&line, [0.0250, 0.0290]), Finish::Chrome, 2.0, 1.5, &hot());
    b.weld("rear overrider ~", "rear bumper", 0.05, 0.03, 10.0);
    // the plate hangs under the blade
    let p = c(3.990, 0.0, 0.292);
    b.rides("rear plate", boxed(p, [0.255, 0.054, 0.0015], 0.001), Finish::Black, 0.4, "rear bumper");
    b.rides("rear plate frame", bead(&ring(&[[-0.258, -0.057], [0.258, -0.057], [0.258, 0.057], [-0.258, 0.057]], 0.008, 0.012).iter().map(|q| p + Vec3::new(q.x, q.y, -0.001)).collect::<Vec<_>>(), 0.0032, 0.0032, true), Finish::Steel, 0.1, "rear bumper");
    // the filler, on the deck ahead of the lid
    let p = FORM.top(2.950, 0.0, 0.0);
    b.rides("fuel cap", turned(p - Vec3::Y * 0.003, FORM.out(p), &[[0.0, 0.040], [0.008, 0.039], [0.016, 0.036], [0.021, 0.026], [0.022, 0.0]], 52).with(&boxed(p + Vec3::Y * 0.021, [0.030, 0.004, 0.006], 0.003)), Finish::Chrome, 0.4, "deck panel");
    // two small hinges reaching back on to the lid
    b.rides("lid hinge ~", bead(&(0..=10).map(|i| FORM.top(2.965 + 0.012 * i as f32, 0.330, 0.004)).collect::<Vec<_>>(), 0.0060, 0.0050, false), Finish::Chrome, 0.1, "deck panel");
    b.weld("tail panel", "rear wing ~", 0.03, 0.05, 7.0);
    b.weld("tail panel", "boot floor", 0.24, 0.05, 6.0);
}

fn trim(b: &mut Bench) {
    let s = screen();
    s.fit(b, "scuttle panel", 9.0);
    b.stage = 6;
    let at = |x: f32, z: f32, off: f32| FORM.side(x, z, off);
    // lever handles
    let grip: Vec<Vec3> = [[2.318f32, 0.018f32], [2.340, 0.024], [2.385, 0.024], [2.425, 0.018]].iter().map(|q| at(q[0], 0.634, q[1])).collect();
    let boss = at(2.330, 0.634, 0.0);
    b.rides("door handle ~", Mesh::sweep(&path(&grip, 0.004), &ellipse(0.0050, 0.0080, 16), true, false, |_| Vec3::Y, |t| 0.75 + 0.55 * t * ease(1.0, 0.9, t)).with(&turned(boss, FORM.out(boss), &[[0.0, 0.0190], [0.006, 0.0175], [0.009, 0.0100], [0.022, 0.0090], [0.026, 0.0]], 32)), Finish::Chrome, 0.4, "door ~");
    // mirror on the driver's door
    let foot = at(1.840, 0.742, 0.0);
    let head = foot + Vec3::new(0.070, 0.070, 0.004);
    let d = Vec3::new(-0.22, 0.02, -1.0).normalize();
    b.rides("door mirror", turned(head, d, &[[-0.070, 0.0], [-0.062, 0.018], [-0.040, 0.036], [-0.012, 0.048], [0.004, 0.050], [0.008, 0.049], [0.006, 0.045]], 56).with(&Mesh::tube(&path(&[foot - Vec3::X * 0.004, foot + Vec3::new(0.034, 0.022, 0.0), head + Vec3::new(0.0, -0.035, 0.022)], 0.006), 0.0055, 14)), Finish::Chrome, 0.6, "door left");
    b.rides("door mirror face", turned(head, d, &[[0.0055, 0.0455], [0.0058, 0.0]], 56), Finish::Mirror, 0.05, "door left");
    // bright strips along the door tops
    let strip = (0..=50).map(|i| { let x = 1.900 + 0.560 * i as f32 / 50.0; let p = FORM.top(x, 0.638, 0.0); Vec3::new(p.x + 0.004, p.y + 0.002, p.z) }).collect::<Vec<_>>();
    b.rides("door top strip ~", bead(&strip, 0.0070, 0.0030, false), Finish::Chrome, 0.2, "door ~");
    wipers(b, &[[[0.34, -0.03], [-0.06, 0.10]], [[-0.16, -0.03], [-0.54, 0.15]]], |y, h| if h < 0.0 { let p = FORM.top(1.548 + 0.15 * y * y, y.abs(), 0.004); Vec3::new(y, p.y, p.z) } else { s.at(y / 0.60, h) + Vec3::new(0.0, 0.004, 0.010) }, "scuttle panel");
    // air for the cabin: a grid in the scuttle
    let mut vents = Mesh::default();
    for i in 0..9 {
        vents.add(&bead(&(0..=20).map(|k| { let y = 0.120 * (k as f32 / 10.0 - 1.0); FORM.top(1.518 + 0.0052 * i as f32, y.abs(), 0.001) * Vec3::new(if y < 0.0 { -1.0 } else { 1.0 }, 1.0, 1.0) }).collect::<Vec<_>>(), 0.0012, 0.0012, false));
    }
    b.rides("scuttle grid", vents, Finish::Chrome, 0.1, "scuttle panel");
    // the roof, folded away under a buttoned cover
    b.stage = 7;
    let lie = |x: f32, y: f32| {
        let (u, v) = (((x - 2.655) / 0.275).clamp(0.0, 1.0), (y.abs() / 0.560).min(1.0));
        let swell = (1.0 - (1.0 - u).powi(4)) * (1.0 - u.powi(5)) * (1.0 - v.powi(8)).max(0.0).sqrt();
        FORM.top(x.max(2.660), y.abs(), 0.0).y + 0.004 + (0.052 + 0.005 * (y * 23.0 + 4.0 * u).sin() + 0.003 * (y * 61.0 - 9.0 * u).sin()) * swell
    };
    let cover = Mesh::grid(64, 160, |s, t| {
        let (y, w) = (0.560 * (2.0 * t - 1.0), 2.0 * t - 1.0);
        let lap = 0.10;
        let x = 2.656 + 0.270 * ((s - lap) / (1.0 - lap)).max(0.0) - 0.020 * w.powi(6);
        Vec3::new(y, lie(x, y) - 0.070 * ((lap - s) / lap).max(0.0), FORM.axle - x)
    });
    b.rides("roof cover", cover.both(), Finish::Cloth, 14.0, "deck panel");
    let studs = (0..9).fold(Mesh::default(), |m, i| { let y = 0.133 * (i as f32 - 4.0); let x = 2.914 - 0.020 * (y / 0.560).powi(6); m.with(&turned(Vec3::new(y, lie(x, y), FORM.axle - x), Vec3::Y, &[[0.0, 0.0085], [0.003, 0.0075], [0.0045, 0.0]], 20)) });
    b.rides("roof cover studs", studs, Finish::Chrome, 0.1, "deck panel");
}

const HOOD_AT: f32 = 0.335;

fn cabin(b: &mut Bench, s: &Spider, toe: Vec3) {
    b.stage = 5;
    let fl = s.floor;
    let seat = Bucket { front: c(1.790, HOOD_AT, 0.395), wide: 0.232, tall: 0.470, lean: 0.190, sewn: Sewn::Along, rest: Rest::None, hug: 0.085, kg: 12.0 };
    tub(b, &seat, fl + 0.012, Finish::Paint);
    for x in [1.90, 2.16] {
        for y in [0.21, 0.45] {
            b.bolt("seat shell ~", "floor", c(x, y, fl + 0.02), 8.0);
        }
    }
    lining(b, s);
    let roll: Vec<Vec3> = [[2.440f32, 0.630f32], [2.560, 0.598], [2.624, 0.500], [2.640, 0.20], [2.640, 0.0], [2.640, -0.20], [2.624, -0.500], [2.560, -0.598], [2.440, -0.630]].iter().map(|q| { let p = FORM.top(q[0] + 0.012, q[1].abs() + 0.006, 0.0); c(q[0] - 0.004, q[1], p.y - 0.006) }).collect();
    b.rides("cockpit roll", bead(&path(&roll, 0.02), 0.012, 0.012, false), Finish::Leather, 0.6, "deck beam");

    // dash: a padded brow from door to door over a board that narrows like a leaf at its ends
    let low = |y: f32| 0.608 + 0.085 * ease(0.22, 0.60, y.abs());
    let face_x = |y: f32| 1.812 - 0.045 * (y.abs() / 0.60f32).powf(3.0);
    let top = |y: f32| FORM.top(1.752, y.abs().min(0.57), 0.0).y - 0.010;
    let dash = Mesh::grid(80, 130, |a, t| {
        let y = 0.605 * (2.0 * t - 1.0);
        let (h, x, l) = (top(y), face_x(y), low(y));
        let bend = Curve::new(&[[1.660, h - 0.030], [x - 0.090, h - 0.004], [x - 0.030, h + 0.002], [x + 0.004, h - 0.006], [x + 0.016, h - 0.024], [x + 0.006, h - 0.042], [x, h - 0.056], [x, 0.5 * (h + l)], [x, l + 0.026], [x + 0.006, l + 0.012], [x - 0.004, l - 0.002], [x - 0.090, l + 0.004]]);
        let [q, z] = bend.at(bend.len() * a);
        c(q, y, z.min(FORM.top(q, y.abs(), 0.0).y - 0.009))
    });
    b.sheet("dash", dash, Finish::Leather, 1.6, 6.0, &grp());
    b.weld("dash", "scuttle panel", 0.06, 0.06, 6.0);
    b.weld("dash", "hinge post ~", 0.24, 0.05, 7.0);
    let on = Face { o: c(1.8145, HOOD_AT, 0.735), lean: 0.0 };
    // the silver plate in the middle: four small dials, switches under them
    let plate = ring(&[[0.198, -0.072], [0.472, -0.072], [0.472, 0.066], [0.198, 0.066]], 0.018, 0.006);
    let m = plate.len();
    let mid = plate.iter().sum::<Vec2>() / m as f32;
    b.rides("instrument plate", Mesh::grid(6, m, |a, t| { let q = mid.lerp(plate[((t * m as f32).round() as usize) % m], a); on.at(q.x, q.y, 0.004 - 0.003 * a.powi(8)) }).weld(1e-5).both(), Finish::Brushed, 0.5, "dash");
    let mut k = Board::default();
    let turn = 2.30;
    let speeds: Vec<String> = (0..=7).map(|i| (i * 20).to_string()).collect();
    let says: Vec<&str> = speeds.iter().map(String::as_str).collect();
    let big = [[-0.128f32, -0.004f32], [0.116, -0.004]];
    let small = [0.234f32, 0.301, 0.368, 0.436].map(|x| [x, 0.030f32]);
    k.dial(&Dial { x: big[0][0], y: big[0][1], r: 0.055, sweep: [-turn, turn], marks: 8, steps: 5, says: &["0", "10", "20", "30", "40", "50", "60", "70"], needle: 0.0, red: 0.86 });
    k.dial(&Dial { x: big[1][0], y: big[1][1], r: 0.055, sweep: [-turn, turn], marks: 8, steps: 4, says: &says, needle: 0.0, red: 2.0 });
    for ([x, y], (text, at)) in small.into_iter().zip([(["C", "", "H"], 0.35f32), (["0", "50", "100"], 0.05), (["E", "", "F"], 0.6), (["-", "0", "+"], 0.5)]) {
        k.dial(&Dial { x, y, r: 0.0255, sweep: [-1.5, 1.5], marks: 3, steps: 4, says: &text, needle: at, red: 2.0 });
    }
    k.fit(b, "instruments", on.at(0.0, 0.0, 0.0050), on.out(), "dash");
    let mut rims = Mesh::default();
    for ([x, y], q) in big.iter().map(|p| (*p, 0.0600f32)).chain(small.iter().map(|p| (*p, 0.0290))) {
        rims.add(&turned(on.at(x, y, 0.003), on.out(), &[[0.0, q * 1.07], [0.009, q * 1.06], [0.013, q * 1.0], [0.008, q * 0.955], [0.002, q * 0.945]], 56));
    }
    b.rides("instrument rims", rims, Finish::Chrome, 0.4, "dash");
    let flips = [0.232f32, 0.274, 0.378, 0.414, 0.448].iter().fold(Mesh::default(), |m, u| m.with(&turned(on.at(*u, -0.032, 0.004), on.out(), &[[0.0, 0.0085], [0.004, 0.0075], [0.005, 0.0]], 20)).with(&rod(on.at(*u, -0.032, 0.008), on.at(*u, -0.046, 0.024), 0.0030)));
    b.rides("dash switches", flips, Finish::Black, 0.2, "dash");
    b.rides("ignition lock", turned(on.at(0.326, -0.034, 0.004), on.out(), &[[0.0, 0.013], [0.007, 0.012], [0.008, 0.0]], 28), Finish::Chrome, 0.1, "dash");
    // the glove box: a leather lid shaped like its end of the dash, a turned catch, a long hinge
    let o = Face { o: c(1.8135, -0.350, 0.735), lean: 0.0 };
    let lid = ring(&[[-0.165, -0.076], [0.080, -0.052], [0.180, -0.010], [0.176, 0.026], [0.100, 0.052], [-0.165, 0.066]], 0.022, 0.008);
    let bend = |q: &Vec2, d: f32| { let p = o.at(q.x, q.y, d); Vec3::new(p.x, p.y, p.z + (1.812 - face_x(p.x))) };
    let mid = lid.iter().sum::<Vec2>() / lid.len() as f32;
    let m = lid.len();
    b.rides("glove box lid", Mesh::grid(20, m, |a, t| { let q = mid.lerp(lid[((t * m as f32).round() as usize) % m], a); bend(&q, 0.0095 - 0.006 * a.powi(8)) }).weld(1e-5).both(), Finish::Leather, 0.6, "dash");
    b.rides("glove box edge", bead(&lid.iter().map(|q| bend(q, 0.002)).collect::<Vec<_>>(), 0.0026, 0.0026, true), Finish::Black, 0.1, "dash");
    let q = bend(&Vec2::new(-0.040, 0.034), 0.009);
    b.rides("glove box catch", turned(q, on.out(), &[[0.0, 0.014], [0.006, 0.013], [0.010, 0.008], [0.011, 0.0]], 28).with(&boxed(q + Vec3::new(0.014, 0.002, -0.009), [0.016, 0.006, 0.003], 0.002)), Finish::Chrome, 0.1, "dash");

    // tunnel, lever, brake
    b.rides("tunnel cover", Mesh::grid(60, 60, |a, t| {
        let x = 1.370 + 1.170 * a;
        let u = (2.0 * t - 1.0) * 2.0;
        let h = 0.468 - 0.040 * ease(1.9, 2.5, x);
        if u.abs() < 1.0 { c(x, 0.090 * u, h - 0.010 * u * u) } else { let v = u.abs() - 1.0; let y = 0.090 + 0.085 * v; c(x, y * u.signum(), h - 0.010 + (s.floor_at(x, y) + 0.016 - h + 0.010) * v.powf(0.7)) }
    }), Finish::Carpet, 2.5, "floor");
    let foot = c(1.880, 0.0, 0.470);
    stick(b, foot, 0.185, (0.021, Finish::Chrome), true, "floor");
    b.rides("ash tray", boxed(c(2.045, 0.0, 0.472), [0.030, 0.008, 0.046], 0.006).with(&(0..6).fold(Mesh::default(), |m, i| m.with(&boxed(c(2.018 + 0.011 * i as f32, 0.0, 0.481), [0.026, 0.0018, 0.0024], 0.001)))), Finish::Chrome, 0.2, "floor");
    let p = c(2.010, 0.130, 0.405);
    b.rides("hand brake", rod(p, p + Vec3::new(0.0, 0.130, 0.150), 0.0080).with(&rod(p + Vec3::new(0.0, 0.070, 0.081), p + Vec3::new(0.0, 0.131, 0.151), 0.0115)), Finish::Chrome, 0.6, "floor");

    // wheel: wood on three slotted arms
    let axis = Vec3::new(0.0, 0.28, -1.0).normalize();
    let hub = c(1.985, HOOD_AT, 0.790);
    let foot = c(1.335, HOOD_AT - 0.01, 0.610);
    helm(b, &Helm { at: hub, axis, r: 0.200, grip: 0.0118, spokes: &[0.0, 2.094, -2.094], broad: 0.027, slot: true, flat: 0.0, rim: Finish::Wood, arms: Finish::Brushed, pad: 0.028 }, foot, toe);
    b.inner("wheel boss", turned(hub - axis * 0.026, axis, &[[0.0, 0.0560], [0.034, 0.0540], [0.041, 0.0460], [0.042, 0.0240]], 56), Finish::Brushed, 0.2, "steering wheel");
    let (dn, sd) = ((Vec3::NEG_Y - axis * axis.dot(Vec3::NEG_Y)).normalize(), Vec3::X);
    b.inner("wheel rivets", (0..18).fold(Mesh::default(), |m, i| { let (sn, cs) = ((i as f32 + 0.5) / 18.0 * TAU).sin_cos(); m.with(&turned(hub + (dn * cs + sd * sn) * 0.200 + axis * 0.0114, axis, &[[0.0, 0.0044], [0.0012, 0.0036], [0.0016, 0.0]], 14)) }), Finish::Brushed, 0.05, "steering wheel");
    b.bolt_once("steering column", "bulkhead", foot, 9.0);
    b.bolt_once("steering column", "dash", hub - axis * 0.19, 9.0);
    pedals(b, c(1.480, HOOD_AT - 0.105, fl + 0.120), 3, 0.105, "bulkhead");
    let inner = |x: f32, z: f32, d: f32| FORM.side(x, z, -0.050) - Vec3::X * (casing(Vec3::new(x, 0.8, z)) + d);
    let lever = |w: Vec3, e: Vec3| turned(w, Vec3::NEG_X, &[[0.0, 0.021], [0.006, 0.019], [0.009, 0.010], [0.018, 0.009], [0.021, 0.0]], 28).with(&rod(w - Vec3::X * 0.016, w + e, 0.0055)).with(&blob(Vec3::splat(0.0095)).moved(w + e));
    b.rides("window winder ~", lever(inner(1.960, 0.560, 0.002), Vec3::new(-0.026, -0.075, 0.020)), Finish::Chrome, 0.2, "door casing ~");
    b.rides("inner door handle ~", lever(inner(2.260, 0.600, 0.002), Vec3::new(-0.024, -0.010, 0.070)), Finish::Chrome, 0.2, "door casing ~");
    // the mirror stands on the scuttle
    let foot = FORM.top(1.700, 0.0, 0.0) + Vec3::Y * 0.002;
    let m = foot + Vec3::new(0.0, 0.105, -0.030);
    b.rides("mirror", boxed(m, [0.085, 0.024, 0.009], 0.010).with(&rod(foot - Vec3::Y * 0.02, m + Vec3::Z * 0.008, 0.005)).with(&boxed(foot, [0.022, 0.004, 0.012], 0.003)), Finish::Black, 0.3, "dash");
    b.rides("mirror face", boxed(m - Vec3::Z * 0.0092, [0.080, 0.019, 0.001], 0.001), Finish::Mirror, 0.05, "dash");
}

fn make() -> (Vec<Piece>, Vec<Fix>) {
    let mut b = Bench::default();
    let k = coat();
    let s = &k.on;
    s.build(&mut b);
    let crank = [0.300, 0.400];
    s.power(&mut b, crank, 0.80, 0.86, &["cooling compressor", "steering pump"], |n, f| if n.contains("rocker cover") { Finish::Alloy } else if f == Finish::Paint { Finish::Iron } else { f });
    s.bay(&mut b, 0.230);
    let toe = s.front_legs(&mut b, 0.140);
    s.live_axle(&mut b, crank[1], 0.140, 0.90);
    s.exhausts(&mut b, crank, 0.235, [3.985, 0.400, 0.245]);
    s.tank(&mut b, c(3.080, 0.0, 0.680), [0.330, 0.080, 0.120], FORM.top(2.950, 0.0, -0.02), 48.0, "boot floor");
    wired(&mut b, s, c(3.470, 0.0, 0.560));
    let m = k.dress(&mut b);
    face(&mut b, &m.nose);
    stern_parts(&mut b, &m.tail);
    trim(&mut b);
    cabin(&mut b, s, toe);
    // both lids hang at their edges toward the screen
    b.bolt("hood frame", "nose panel", FORM.top(0.380, 0.10, -0.020), 10.0);
    b.bolt("hood frame", "scuttle panel", FORM.top(1.485, 0.30, -0.020), 12.0);
    b.bolt("boot lid frame", "deck panel", FORM.top(3.000, 0.33, -0.020), 12.0);
    b.bolt("boot lid frame", "tail panel", FORM.back(0.20, 0.580, -0.020), 9.0);
    b.done()
}
