// SPDX-License-Identifier: MPL-2.0
//! Chintz: a broad-shouldered open car of 1963 with a big straight-six. Two colours parted by a line
//! that falls from the front wheel to the tail, a pointed oval of upright bars, an air scoop on the
//! hood, windows that wind, and its roof folded behind two very small seats. Its side is read off a
//! square photograph, scaled by the known wheelbase.

use crate::damask_cabin::Board as Face;
use crate::damask_v2::ring;
use crate::fascia::{Board, Dial};
use crate::kit::{Bench, Car, Drives, Finish, Piece, Trim, Tyre, blob, boxed, ellipse, rod, turned};
use crate::ranch::straight;
use crate::rig::Fix;
use crate::shape::{Curve, Mesh, ease, path};
use crate::spider::{Coat, GAP, Screen, Spider, blade, headlamp, horn, lining, roof_bag, tub, wired};
use crate::tailor::*;
use crate::works::{bead, glide, rim_of, smooth_max};
use bevy_math::{Vec2, Vec3};
use std::f32::consts::{PI, TAU};

pub const CAR: Car = Car {
    name: "chintz",
    trim: Trim { paint: [0.185, 0.305, 0.395], second: [0.800, 0.750, 0.610], metal: 0.45, seats: [0.016, 0.036, 0.080], carpet: [0.012, 0.020, 0.042] },
    weighs: 1190.0,
    drives: Drives { low: true, top_speed: 53.0, to_sixty: 10.0, grip: 0.80, front_drive: 0.0, redline_rpm: 5200.0, drag_area: 0.80, spring: 23_000.0 },
    make,
};

const FORM: Form = Form { skin: body, axle: 0.610, rear: 2.947, tail: 3.800 };
const TYRE: Tyre = Tyre { r: 0.332, wide: 0.156, bead: 0.1905, hub: 0.322, blocks: false };

fn c(x: f32, y: f32, z: f32) -> Vec3 { FORM.c(x, y, z) }
fn r(p: Vec3) -> Vec3 { FORM.r(p) }

fn plan(x: f32) -> f32 {
    glide(&[[0.0, 0.600], [0.10, 0.690], [0.25, 0.736], [0.50, 0.758], [0.80, 0.757], [1.20, 0.742], [1.70, 0.729], [2.20, 0.731], [2.60, 0.750], [2.95, 0.767], [3.20, 0.756], [3.50, 0.718], [3.80, 0.650]], x)
}
fn nose(y: f32, z: f32) -> f32 {
    glide(&[[0.18, 0.330], [0.24, 0.190], [0.30, 0.110], [0.36, 0.058], [0.42, 0.022], [0.50, 0.0], [0.58, 0.006], [0.66, 0.042], [0.73, 0.120], [0.80, 0.260]], z) + 0.105 * (y / 0.62).abs().powf(2.2) + 0.10 * ease(0.64, 0.78, y)
}
/// The wing reaches forward to a flat end round the lamp.
fn snout(y: f32, z: f32) -> f32 {
    let x = nose(y, z);
    let d = Vec2::new(y - LAMP[0], z - LAMP[1]).length();
    x + (0.105 + 0.10 * (z - LAMP[1]) - x) * ease(0.170, 0.112, d)
}
fn tail(y: f32, z: f32) -> f32 {
    glide(&[[0.18, 3.480], [0.24, 3.580], [0.29, 3.660], [0.36, 3.742], [0.43, 3.785], [0.53, 3.800], [0.62, 3.805]], z) - 0.060 * (y / 0.65).powi(2)
}
/// The middle of the car seen from the side, and the tops of the wings.
fn middle(x: f32) -> f32 {
    glide(&[[0.0, 0.600], [0.05, 0.664], [0.14, 0.715], [0.30, 0.768], [0.50, 0.812], [0.72, 0.844], [0.93, 0.866], [1.14, 0.880], [1.35, 0.890], [1.60, 0.898], [2.60, 0.866], [2.80, 0.868], [3.00, 0.862], [3.24, 0.832], [3.43, 0.788], [3.55, 0.748], [3.65, 0.700], [3.74, 0.625], [3.805, 0.520]], x)
}
fn crest(x: f32) -> f32 {
    glide(&[[0.0, 0.620], [0.07, 0.722], [0.148, 0.760], [0.30, 0.794], [0.50, 0.824], [0.72, 0.842], [1.10, 0.854], [1.55, 0.855], [1.80, 0.846], [2.07, 0.826], [2.36, 0.808], [2.52, 0.806], [2.64, 0.816], [2.78, 0.850], [2.92, 0.868], [3.04, 0.867], [3.14, 0.853], [3.24, 0.828], [3.43, 0.772], [3.53, 0.724], [3.634, 0.668], [3.738, 0.592], [3.805, 0.520]], x)
}
fn deck(x: f32, y: f32) -> f32 {
    let fall = glide(&[[0.0, 0.050], [0.4, 0.085], [1.0, 0.080], [1.6, 0.050], [2.6, 0.050], [3.1, 0.062], [3.8, 0.060]], x);
    let dome = middle(x) - fall * (y / 0.42).powi(2);
    let out = glide(&[[0.0, 0.590], [0.3, 0.600], [1.0, 0.590], [1.8, 0.620], [2.6, 0.632], [3.0, 0.620], [3.8, 0.540]], x);
    let sharp = glide(&[[0.0, 2.4], [1.0, 2.0], [1.8, 1.4], [2.5, 1.5], [2.9, 2.8], [3.4, 2.4], [3.8, 1.6]], x);
    // the scoop: a flat bulge that starts at its mouth and dies away toward the screen
    let scoop = 0.036 * ease(0.512, 0.534, x) * ease(1.48, 0.66, x) * ease(0.250, 0.185, y);
    smooth_max(dome, crest(x) - sharp * (y - out).powi(2), 0.050) + scoop
}
/// Where the two colours part.
fn waist(x: f32) -> f32 {
    glide(&[[0.88, 0.684], [1.10, 0.688], [1.45, 0.684], [1.657, 0.670], [1.865, 0.653], [2.07, 0.632], [2.49, 0.583], [2.64, 0.565], [3.28, 0.492], [3.80, 0.418]], x)
}
/// The second colour's field, negative inside.
fn field(q: Vec3) -> f32 {
    if q.y < 0.42 { return 1.0; }
    let lead = glide(&[[0.18, 1.020], [0.40, 0.992], [0.47, 0.970], [0.583, 0.912], [0.635, 0.886], [0.662, 0.892], [0.690, 0.935]], q.z);
    smooth_max(q.z - waist(q.x), lead - q.x, 0.010)
}
fn side(x: f32, z: f32) -> f32 {
    let d = z - 0.500;
    let mid = ease(1.20, 1.80, x) * ease(2.75, 2.35, x);
    let up = 1.0 - 0.45 * ease(0.6, 0.15, x);
    let lean = if d > 0.0 { ((0.10 + 0.02 * mid) * d + (0.62 - 0.30 * mid) * d * d) * up } else { 0.60 * d * d };
    // a soft fold stands over the line between the colours
    let e = z - waist(x);
    let fold = ease(0.88, 1.10, x) * (0.007 * ease(-0.012, 0.006, e) * ease(0.120, 0.010, e));
    plan(x) - lean + fold
}
fn body(q: Vec3) -> f32 {
    let soft = glide(&[[0.0, 0.07], [0.36, 0.09], [0.7, 0.13], [1.2, 0.12], [1.7, 0.080], [2.1, 0.060], [2.5, 0.065], [2.9, 0.110], [3.4, 0.120], [3.8, 0.10]], q.x);
    let shell = smooth_max((q.y - side(q.x, q.z)) * 0.90, (q.z - deck(q.x, q.y)) * 0.88, soft);
    let ends = (snout(q.y, q.z) - q.x).max(q.x - tail(q.y, q.z)) * 0.76;
    smooth_max(shell, ends, 0.050 + 0.020 * ease(1.0, 3.0, q.x))
}

fn arch(q: Vec3) -> f32 {
    if q.y < 0.46 { return 0.3; }
    let one = |x: f32, up: f32, a: f32| {
        let d = Vec2::new(q.x - x, q.z - up);
        if d.y > 0.0 { d.length() - a } else { d.x.abs() - a + 0.05 * d.y.abs() }
    };
    one(FORM.axle, 0.334, 0.385).min(one(FORM.rear, 0.340, 0.358))
}
fn low(x: f32) -> f32 {
    glide(&[[0.0, 0.285], [0.22, 0.262], [0.99, 0.238], [1.24, 0.216], [2.10, 0.214], [2.59, 0.226], [3.30, 0.246], [3.63, 0.286], [3.80, 0.350]], x)
}
fn hood(q: Vec3) -> f32 {
    if q.z < 0.62 || q.x > 1.8 { return 1.0; }
    poly(q.x, q.y, &[[0.395, -0.2], [0.400, 0.160], [0.425, 0.235], [0.480, 0.272], [1.000, 0.318], [1.490, 0.350], [1.500, -0.2]], 0.020)
}
fn scuttle(q: Vec3) -> f32 {
    if q.z < 0.62 || !(1.2..2.0).contains(&q.x) { return 1.0; }
    square(q.x, q.y, [1.410, -0.6], [1.95, 0.585], 0.010)
}
fn cockpit(q: Vec3) -> f32 {
    if q.z < 0.66 || !(1.5..3.0).contains(&q.x) { return 1.0; }
    poly(q.x, q.y, &[[1.755, -0.2], [1.760, 0.20], [1.785, 0.40], [1.835, 0.545], [1.910, 0.622], [2.10, 0.640], [2.48, 0.642], [2.590, 0.612], [2.655, 0.520], [2.670, 0.200], [2.670, -0.2]], 0.030)
}
fn door(q: Vec3) -> f32 {
    if q.y < 0.45 { return 1.0; }
    poly(q.x, q.z, &[[1.586, 0.254], [1.780, 0.880], [1.800, 1.0], [2.600, 1.0], [2.536, 0.800], [2.368, 0.254]], 0.006)
}
fn boot(q: Vec3) -> f32 {
    if q.x < 2.8 { return 1.0; }
    poly(q.x, q.y, &[[3.055, -0.2], [3.055, 0.390], [3.110, 0.455], [3.35, 0.465], [3.60, 0.440], [4.20, 0.390], [4.20, -0.2]], 0.030).max(0.505 - q.z)
}
fn deck_panel(q: Vec3) -> f32 {
    if q.z < 0.70 { return 1.0; }
    square(q.x, q.y, [2.52, -0.6], [3.150, 0.560], 0.010)
}
fn front(q: Vec3) -> f32 {
    if q.x > 1.0 { return 1.0; }
    (q.x - 0.300).min((q.y - 0.340).max(q.x - 0.560))
}
fn stern(q: Vec3) -> f32 {
    if q.x < 3.0 { return 1.0; }
    3.480 - q.x
}
/// A panel with a sunk field below its rail.
fn casing(q: Vec3) -> f32 {
    let along = ease(1.76, 1.80, q.x) * ease(2.40, 2.36, q.x);
    0.006 * along * ease(0.625, 0.615, q.z) * ease(0.345, 0.355, q.z) + 0.004 * along * ease(0.008, 0.003, (q.z - 0.640).abs())
}

fn coat() -> Coat {
    Coat {
        on: Spider {
            form: FORM, front: 0.230, wall: 1.360, hinge: 1.678, post: 2.395, seat: 2.640, back: 3.600, floor: 0.250, cowl: 0.875, belt: 0.795, boot: 0.440, brow: 0.640,
            rails: [[0.270, 0.360], [0.360, 0.226], [0.400, 0.420]], rail: [0.032, 0.044], round: false, rail_mm: 2.6, tunnel: 0.140, track: [1.238, 1.270], tyre: TYRE,
            inner: (mild, 0.95), kg: 1.0, bumpers: [[-0.040, 0.400, 0.340], [3.830, 0.420, 0.470]],
        },
        cell: 0.0078, wide: 0.88, high: 1.00, arch, low, nose: front, hood, scuttle, cockpit, door, boot, deck: deck_panel, tail: stern, cloth: (mild, 0.95), kg: 1.05, casing, flush: true, winds: true,
    }
}

fn screen() -> Screen<'static> {
    static LINES: std::sync::LazyLock<[Vec<Vec3>; 2]> = std::sync::LazyLock::new(|| [
        [[1.595, 0.0], [1.608, 0.20], [1.648, 0.38], [1.708, 0.520], [1.800, 0.612]].map(|[x, y]| { let p = FORM.top(x, y, 0.0); Vec3::new(p.x, p.y + 0.010, p.z) }).to_vec(),
        [[1.866, 0.0, 1.180], [1.873, 0.20, 1.176], [1.900, 0.38, 1.162], [1.936, 0.500, 1.142], [1.966, 0.566, 1.112]].map(|[x, y, z]| c(x, y, z)).to_vec(),
    ]);
    Screen { foot: &LINES[0], head: &LINES[1], swell: 0.012, bars: [0.0085, 0.0105, 0.0125], frame: Finish::Chrome, leg: Some(c(1.735, 0.580, 0.725)) }
}

const LAMP: [f32; 2] = [0.605, 0.645];
/// Half the grille's width, the height of its points, and how far it rises and falls in the middle.
const MOUTH: [f32; 4] = [0.420, 0.532, 0.128, 0.130];

fn nose_at(y: f32, z: f32) -> f32 { r(FORM.front(y.abs(), z, 0.0)).x }

fn face(b: &mut Bench, nose: &Mesh) {
    let bow = |y: f32| (1.0 - (y.abs() / MOUTH[0]).min(1.0).powf(2.2)).powf(0.62);
    let (lip, foot) = (|y: f32| MOUTH[1] + MOUTH[2] * bow(y), |y: f32| MOUTH[1] - MOUTH[3] * bow(y));
    let mouth = |p: Vec3| { let q = r(p); (q.z - lip(q.y)).max(foot(q.y) - q.z).max(q.y - MOUTH[0]).max(q.x - 0.30) };
    let lamp = |p: Vec3| { let q = r(p); (Vec2::new(q.y - LAMP[0], q.z - LAMP[1]).length() - 0.092).max(q.x - 0.40) };
    b.stage = 7;
    b.sheet("nose panel", nose.drop(mouth).drop(lamp).both(), Finish::Paint, 0.95, 9.0, &mild());
    let d = Vec3::new(0.03, 0.0, 1.0).normalize();
    headlamp(b, c(0.108, LAMP[0], LAMP[1]), d, 0.150, "nose panel");
    // a round side lamp under each, and the bright seam that runs down from the headlamp
    let p = FORM.front(0.585, 0.440, 0.0);
    let d = Vec3::new(0.30, 0.0, 1.0).normalize();
    b.rides("side lamp ring ~", turned(p - d * 0.004, d, &[[0.0, 0.0400], [0.012, 0.0395], [0.017, 0.0360], [0.013, 0.0320]], 48), Finish::Chrome, 0.05, "nose panel");
    b.rides("side lamp bowl ~", turned(p + d * 0.002, d, &[[0.0, 0.0], [0.002, 0.0330]], 40), Finish::Mirror, 0.05, "nose panel");
    b.rides("side lamp lens ~", turned(p + d * 0.008, d, &[[0.0, 0.0325], [0.010, 0.0290], [0.017, 0.0190], [0.020, 0.0]], 48), Finish::LampGlass, 0.05, "nose panel");
    let seam = (0..=24).map(|i| FORM.front(0.622, 0.545 - 0.255 * i as f32 / 24.0, 0.0008)).collect::<Vec<_>>();
    b.rides("nose seam ~", bead(&seam, 0.0022, 0.0022, false), Finish::Chrome, 0.05, "nose panel");

    // the grille: a dark box, upright bars bent like the nose, a heavy bright ring
    b.stage = 8;
    let rim = rim_of(&nose.keep(mouth).both(), 480);
    b.sheet("grille box", funnel(&rim, c(0.0, 0.0, 0.532), [0.02, 0.04], Vec3::NEG_Z, 0.003, 0.075), Finish::Black, 0.9, 1.2, &mild());
    let deep = |y: f32, z: f32| nose_at(y, z) + 0.004 + 0.55 * (z - 0.532).powi(2);
    b.sheet("grille back", Mesh::grid(14, 80, |s, t| { let y = 0.404 * (2.0 * t - 1.0); let (a, z) = (foot(y) + 0.006, lip(y) - 0.006); let h = a + (z - a) * s; c(deep(y, h) + 0.052, y, h) }), Finish::Black, 0.9, 0.8, &mild());
    let mut bars = Mesh::default();
    for i in 0..41 {
        let y = 0.0194 * (i as f32 - 20.0);
        let (a, z) = (foot(y) + 0.003, lip(y) - 0.003);
        if z - a < 0.02 { continue; }
        bars.add(&bead(&(0..=16).map(|k| { let h = a + (z - a) * k as f32 / 16.0; c(deep(y, h), y, h) }).collect::<Vec<_>>(), 0.0042, 0.0060, false));
    }
    for z in [0.470f32, 0.595] {
        let w = (0..200).map(|k| 0.002 * k as f32).take_while(|y| lip(*y) > z && foot(*y) < z).last().unwrap_or(0.0);
        bars.add(&bead(&(0..=50).map(|k| { let y = w * (k as f32 / 25.0 - 1.0); c(deep(y, z) + 0.010, y, z) }).collect::<Vec<_>>(), 0.0025, 0.0025, false));
    }
    b.rides("grille bars", bars, Finish::Chrome, 2.2, "grille back");
    let round = rim.iter().map(|p| *p + Vec3::Z * 0.003).collect::<Vec<_>>();
    b.rides("grille ring", bead(&round, 0.0150, 0.0110, true), Finish::Chrome, 1.0, "nose panel");
    for (x, y, reach, kn) in [("nose panel", "front wing ~", 0.03, 9.0), ("nose panel", "radiator support", 0.26, 9.0), ("nose panel", "inner wing ~", 0.10, 6.0), ("grille box", "nose panel", 0.04, 3.0), ("grille back", "grille box", 0.07, 3.0)] {
        b.weld(x, y, reach, 0.05, kn);
    }
    let l = [[0.215f32, 0.782f32], [0.110, 0.756], [0.040, 0.700], [-0.018, 0.580], [-0.052, 0.400], [-0.068, 0.200], [-0.072, 0.0]];
    blade(b, &FORM, "front bumper", &l, 0.338, "nose panel");
    let line = [[-0.050f32, 0.236f32], [-0.082, 0.256], [-0.100, 0.300], [-0.106, 0.360], [-0.100, 0.420], [-0.078, 0.462], [-0.048, 0.474]].map(|[x, z]| c(x, 0.415, z));
    b.sheet("front overrider ~", horn(&line, [0.0260, 0.0300]), Finish::Chrome, 2.0, 1.6, &hot());
    b.weld("front overrider ~", "front bumper", 0.05, 0.03, 10.0);
}

/// A round red lamp in a bright ring.
fn round_red(b: &mut Bench, n: &str, p: Vec3, d: Vec3, a: f32) {
    b.rides(&format!("{n} bowl ~"), turned(p + d * 0.004, d, &[[0.0, 0.0], [0.002, a]], 40), Finish::Mirror, 0.05, "tail panel");
    let lens = Mesh::grid(30, 72, |s, t| { let (sn, cs) = (t * TAU).sin_cos(); let q = a * s; Vec3::new(0.030 - 0.018 * s * s + 0.0007 * (q * 1500.0).sin() * ease(0.008, 0.012, q), q * cs, q * sn) }).turned(bevy_math::Quat::from_rotation_arc(Vec3::X, d)).moved(p);
    b.rides(&format!("{n} lens ~"), lens, Finish::RedLens, 0.1, "tail panel");
    b.rides(&format!("{n} ring ~"), turned(p - d * 0.012, d, &[[0.0, a * 1.16], [0.020, a * 1.16], [0.027, a * 1.08], [0.022, a * 0.98]], 56), Finish::Chrome, 0.1, "tail panel");
}

fn stern_parts(b: &mut Bench, tail: &Mesh) {
    b.stage = 7;
    b.sheet("tail panel", tail.both(), Finish::Paint, 0.95, 8.0, &mild());
    let slope = |x: f32, y: f32| { let p = FORM.top(x, y, 0.0); (p, (FORM.out(p) + Vec3::new(0.10, -0.25, -0.75)).normalize()) };
    let (p, d) = slope(3.640, 0.545);
    round_red(b, "upper tail lamp", p, d, 0.0310);
    round_red(b, "lower tail lamp", FORM.back(0.565, 0.548, 0.0), Vec3::new(0.12, 0.10, -1.0).normalize(), 0.0350);
    // the handle on the lid: a bright drop with a lever
    let at = |x: f32, off: f32| FORM.top(x, 0.0, off);
    let stem: Vec<Vec3> = [[3.500f32, 0.006f32], [3.560, 0.014], [3.620, 0.020], [3.665, 0.020]].iter().map(|q| at(q[0], q[1])).collect();
    b.rides("boot handle", Mesh::sweep(&path(&stem, 0.006), &ellipse(0.011, 0.007, 20), true, false, |_| Vec3::Y, |t| 0.35 + 0.65 * t), Finish::Chrome, 0.3, "boot lid");
    let p = at(3.660, 0.0);
    b.rides("boot lock", turned(p, FORM.out(p), &[[0.0, 0.024], [0.010, 0.023], [0.018, 0.017], [0.020, 0.0]], 40), Finish::Chrome, 0.1, "boot lid");
    for (n, x0, x1) in [("lid hinge ~", 3.010f32, 3.160f32)] {
        let l = (0..=16).map(|i| FORM.top(x0 + (x1 - x0) * i as f32 / 16.0, 0.300, 0.004)).collect::<Vec<_>>();
        b.rides(n, Mesh::sweep(&l, &ellipse(0.0095, 0.0060, 18), true, false, |_| Vec3::Y, |t| 1.0 - 0.75 * t), Finish::Chrome, 0.1, "deck panel");
    }
    let p = FORM.top(3.085, 0.508, 0.0) * Vec3::new(-1.0, 1.0, 1.0);
    let d = FORM.out(FORM.top(3.085, 0.508, 0.0)) * Vec3::new(-1.0, 1.0, 1.0);
    b.rides("fuel cap", turned(p - d * 0.002, d, &[[0.0, 0.037], [0.006, 0.036], [0.018, 0.034], [0.026, 0.030], [0.030, 0.020], [0.031, 0.0]], 52), Finish::Chrome, 0.4, "deck panel");
    let l = [[3.640f32, 0.752f32], [3.735, 0.738], [3.800, 0.690], [3.842, 0.570], [3.862, 0.380], [3.870, 0.190], [3.872, 0.0]];
    blade(b, &FORM, "rear bumper", &l, 0.462, "tail panel");
    let line = [[3.846f32, 0.356f32], [3.878, 0.376], [3.896, 0.420], [3.902, 0.480], [3.896, 0.540], [3.874, 0.584], [3.844, 0.598]].map(|[x, z]| c(x, 0.430, z));
    b.sheet("rear overrider ~", horn(&line, [0.0260, 0.0300]), Finish::Chrome, 2.0, 1.6, &hot());
    b.weld("rear overrider ~", "rear bumper", 0.05, 0.03, 10.0);
    let p = c(3.858, 0.0, 0.355);
    b.rides("rear plate", boxed(p, [0.255, 0.054, 0.0015], 0.001), Finish::Black, 0.4, "rear bumper");
    b.rides("rear plate frame", bead(&ring(&[[-0.258, -0.057], [0.258, -0.057], [0.258, 0.057], [-0.258, 0.057]], 0.008, 0.012).iter().map(|q| p + Vec3::new(q.x, q.y, -0.001)).collect::<Vec<_>>(), 0.0032, 0.0032, true), Finish::Steel, 0.1, "rear bumper");
    b.weld("tail panel", "rear wing ~", 0.03, 0.05, 9.0);
    b.weld("tail panel", "boot floor", 0.24, 0.05, 6.0);
}

/// The second colour, the vents, and the bright seams along the wings.
fn colours(b: &mut Bench, k: &Coat, all: &Mesh, tail: &Mesh) {
    b.stage = 7;
    let lids = |q: Vec3| [k.nose, k.tail, k.door].iter().map(|z| z(q)).fold(f32::MAX, f32::min);
    let mid = 0.5 * (k.on.hinge + k.on.post);
    let coat = |m: Mesh| m.keep(|p| field(r(p))).offset(0.0009);
    let rest = all.drop(|p| lids(r(p)) - GAP);
    b.rides("front wing colour ~", coat(rest.keep(|p| r(p).x - mid)), Finish::Second, 0.2, "front wing ~");
    b.rides("rear wing colour ~", coat(rest.keep(|p| mid - r(p).x)), Finish::Second, 0.2, "rear wing ~");
    b.rides("door colour ~", coat(all.keep(|p| door(r(p)) + GAP)), Finish::Second, 0.2, "door ~");
    b.rides("tail colour", coat(tail.clone()).both(), Finish::Second, 0.1, "tail panel");
    // a three-cornered opening with slats
    let hole = [[0.968f32, 0.652f32], [0.990, 0.668], [1.325, 0.668], [1.342, 0.655], [1.330, 0.636], [1.095, 0.492], [1.062, 0.488], [1.042, 0.505]];
    let vent = |p: Vec3| { let q = r(p); if q.y < 0.5 { 1.0 } else { poly(q.x, q.z, &hole, 0.006) } };
    b.rides("side vent ~", all.keep(vent).offset(0.0020), Finish::Black, 0.2, "front wing ~");
    let mut slats = Mesh::default();
    for i in 0..6 {
        let l: Vec<Vec3> = (0..=40).map(|j| { let t = j as f32 / 40.0; [1.010 + 0.054 * i as f32 + 0.075 * t, 0.674 - 0.200 * t] }).filter(|q| poly(q[0], q[1], &hole, 0.0) < 0.004).map(|q| FORM.side(q[0], q[1], 0.0045)).collect();
        if l.len() > 3 { slats.add(&bead(&l, 0.0085, 0.0040, false)); }
    }
    b.rides("side vent slats ~", slats, Finish::Second, 0.2, "front wing ~");
    let edge = rim_of(&all.keep(vent), 220).iter().map(|p| { let q = r(*p); FORM.side(q.x, q.z, 0.0015) }).collect::<Vec<_>>();
    b.rides("side vent edge ~", bead(&edge, 0.0030, 0.0030, true), Finish::Second, 0.1, "front wing ~");
    let seam = |l: &[[f32; 2]], n: usize| { let (a, z) = (l[0][0], l[l.len() - 1][0]); bead(&(0..=n).map(|i| { let x = a + (z - a) * i as f32 / n as f32; FORM.top(x, glide(l, x), 0.0006) }).collect::<Vec<_>>(), 0.0024, 0.0024, false) };
    b.rides("front wing seam ~", seam(&[[0.315, 0.556], [0.60, 0.545], [1.00, 0.555], [1.50, 0.590], [1.70, 0.604]], 110), Finish::Chrome, 0.1, "front wing ~");
    b.rides("rear wing seam ~", seam(&[[2.700, 0.582], [2.95, 0.578], [3.20, 0.566], [3.470, 0.540]], 70), Finish::Chrome, 0.1, "rear wing ~");
}

fn trim(b: &mut Bench) {
    let s = screen();
    s.fit(b, "scuttle panel", 9.0);
    b.stage = 6;
    let at = |x: f32, z: f32, off: f32| FORM.side(x, z, off);
    // handles: a boat-shaped plate with a grip across it
    let grip: Vec<Vec3> = [[2.292f32, 0.010f32], [2.325, 0.026], [2.400, 0.028], [2.442, 0.012]].iter().map(|q| at(q[0], 0.724, q[1])).collect();
    b.rides("door handle ~", Mesh::sweep(&path(&grip, 0.004), &ellipse(0.0060, 0.0095, 18), true, false, |_| Vec3::Y, |t| 0.60 + 0.40 * (t * PI).sin()).with(&Mesh::grid(10, 40, |s, t| { let (sn, cs) = (t * TAU).sin_cos(); at(2.362 + 0.088 * cs * s, 0.722 + 0.020 * sn * s, 0.005 * (1.0 - s * s) + 0.0008) }).both()), Finish::Chrome, 0.5, "door ~");
    // mirror on the driver's door
    let foot = at(1.920, 0.800, 0.0);
    let head = foot + Vec3::new(0.052, 0.072, -0.010);
    let d = Vec3::new(-0.22, 0.02, -1.0).normalize();
    b.rides("door mirror", turned(head, d, &[[-0.066, 0.0], [-0.058, 0.020], [-0.036, 0.040], [-0.010, 0.050], [0.004, 0.051], [0.008, 0.050], [0.006, 0.046]], 56).with(&Mesh::tube(&path(&[foot - Vec3::X * 0.004, foot + Vec3::new(0.026, 0.022, 0.0), head + Vec3::new(0.0, -0.035, 0.022)], 0.006), 0.0065, 14)), Finish::Chrome, 0.6, "door left");
    b.rides("door mirror face", turned(head, d, &[[0.0055, 0.0465], [0.0058, 0.0]], 56), Finish::Mirror, 0.05, "door left");
    // the little three-cornered window that stands up from the door behind the screen post
    let pane = [c(1.850, 0.640, 0.850), c(1.976, 0.592, 1.106), c(2.062, 0.594, 1.110), c(2.012, 0.646, 0.838)];
    b.rides("vent window frame ~", bead(&(0..4).flat_map(|i| { let (p, q) = (pane[i], pane[(i + 1) % 4]); (0..24).map(move |k| p.lerp(q, k as f32 / 24.0)) }).collect::<Vec<_>>(), 0.0065, 0.0055, true), Finish::Chrome, 0.8, "door ~");
    b.rides("vent window ~", Mesh::grid(10, 10, |s, t| pane[0].lerp(pane[1], s).lerp(pane[3].lerp(pane[2], s), t)).both(), Finish::Pane, 0.8, "door ~");
    let strip = (0..=50).map(|i| { let x = 2.030 + 0.480 * i as f32 / 50.0; let p = FORM.top(x, 0.646, 0.0); Vec3::new(p.x + 0.004, p.y + 0.002, p.z) }).collect::<Vec<_>>();
    b.rides("door top strip ~", bead(&strip, 0.0070, 0.0030, false), Finish::Chrome, 0.2, "door ~");
    wipers(b, &[[[0.30, -0.03], [-0.10, 0.10]], [[-0.18, -0.03], [-0.54, 0.16]]], |y, h| if h < 0.0 { let p = FORM.top(1.545 + 0.15 * y * y, y.abs(), 0.004); Vec3::new(y, p.y, p.z) } else { s.at(y / 0.60, h) + Vec3::new(0.0, 0.004, 0.010) }, "scuttle panel");
    // the scoop's mouth: dark behind, a bright ring, short upright bars
    b.stage = 9;
    let (lo, hi) = (|y: f32| FORM.top(0.498, y.abs(), 0.001), |y: f32| FORM.top(0.545, y.abs(), 0.001));
    let at = |y: f32, s: f32| { let (p, q) = (lo(y), hi(y)); let wide = (1.0 - (y.abs() / 0.205).powf(5.0)).max(0.0).sqrt(); Vec3::new(y, p.y + (q.y - p.y) * s * wide.max(0.05), p.z - 0.002 - 0.012 * s) };
    b.rides("scoop mouth", Mesh::grid(8, 80, |s, t| at(0.200 * (2.0 * t - 1.0), s)).both(), Finish::Black, 0.2, "hood");
    let mut bars = Mesh::default();
    for i in 0..23 {
        let y = 0.0170 * (i as f32 - 11.0);
        bars.add(&rod(at(y, 0.04) + Vec3::Z * 0.003, at(y, 0.96) + Vec3::Z * 0.003, 0.0026));
    }
    let round: Vec<Vec3> = (0..=80).map(|i| at(0.204 * (i as f32 / 40.0 - 1.0), 0.0) + Vec3::new(0.0, 0.002, 0.004)).chain((0..=80).rev().map(|i| at(0.204 * (i as f32 / 40.0 - 1.0), 1.0) + Vec3::new(0.0, 0.002, 0.005))).collect();
    b.rides("scoop grille", bars.with(&bead(&round, 0.0055, 0.0050, true)), Finish::Chrome, 0.5, "hood");
    b.stage = 7;
    roof_bag(b, &FORM, [2.688, 3.010], 0.555, 0.115);
}

const HOOD_AT: f32 = 0.335;

fn cabin(b: &mut Bench, s: &Spider, toe: Vec3) {
    b.stage = 5;
    let fl = s.floor;
    let seat = Bucket { front: c(1.800, HOOD_AT, 0.400), wide: 0.232, tall: 0.475, lean: 0.170, sewn: Sewn::Along, rest: Rest::None, hug: 0.080, kg: 12.0 };
    tub(b, &seat, fl + 0.012, Finish::Second);
    for x in [1.91, 2.17] {
        for y in [0.21, 0.45] {
            b.bolt("seat shell ~", "floor", c(x, y, fl + 0.02), 8.0);
        }
    }
    lining(b, s);
    // two very small seats behind: a scooped cushion and a pad on the wall each
    let pad = |mid: Vec3, half: Vec3, dish: f32| Mesh::block(half, half.min_element() * 0.8).map(|p| p - Vec3::Y * dish * (1.0 - (p.x / half.x).powi(2)).max(0.0) * ease(0.0, half.y, p.y)).moved(mid);
    b.rides("rear cushion ~", pad(c(2.535, 0.300, 0.470), Vec3::new(0.205, 0.050, 0.090), 0.018), Finish::Leather, 1.8, "seat wall");
    b.rides("rear squab ~", pad(c(2.622, 0.300, 0.630), Vec3::new(0.205, 0.100, 0.018), 0.0), Finish::Leather, 1.2, "seat wall");
    let roll: Vec<Vec3> = [[2.470f32, 0.636f32], [2.590, 0.610], [2.654, 0.520], [2.670, 0.20], [2.670, 0.0], [2.670, -0.20], [2.654, -0.520], [2.590, -0.610], [2.470, -0.636]].iter().map(|q| { let p = FORM.top(q[0] + 0.012, q[1].abs() + 0.006, 0.0); c(q[0] - 0.004, q[1], p.y - 0.006) }).collect();
    b.rides("cockpit roll", bead(&path(&roll, 0.02), 0.012, 0.012, false), Finish::Leather, 0.6, "deck beam");

    // dash: one padded roll from door to door, the instruments on an oval plate before the driver
    let low = |y: f32| 0.622 + 0.045 * ease(0.30, 0.62, y.abs());
    let face_x = |y: f32| 1.842 - 0.035 * (y.abs() / 0.60f32).powf(3.0);
    let top = |y: f32| FORM.top(1.772, y.abs().min(0.57), 0.0).y - 0.010;
    let dash = Mesh::grid(80, 130, |a, t| {
        let y = 0.612 * (2.0 * t - 1.0);
        let (h, x, l) = (top(y), face_x(y), low(y));
        let bend = Curve::new(&[[1.680, h - 0.030], [x - 0.085, h - 0.004], [x - 0.030, h + 0.001], [x + 0.002, h - 0.008], [x + 0.012, h - 0.026], [x + 0.004, h - 0.044], [x, h - 0.056], [x, 0.5 * (h + l)], [x, l + 0.026], [x + 0.006, l + 0.012], [x - 0.004, l - 0.002], [x - 0.090, l + 0.004]]);
        let [q, z] = bend.at(bend.len() * a);
        c(q, y, z.min(FORM.top(q, y.abs(), 0.0).y - 0.009))
    });
    b.sheet("dash", dash, Finish::Leather, 1.6, 6.0, &mild());
    b.weld("dash", "scuttle panel", 0.06, 0.06, 6.0);
    b.weld("dash", "hinge post ~", 0.24, 0.05, 7.0);
    let o = Face { o: c(1.8440, HOOD_AT, 0.736), lean: 0.0 };
    let onto = |p: Vec3| Vec3::new(p.x, p.y, p.z + (1.842 - face_x(p.x)));
    let oval: Vec<Vec2> = (0..120).map(|i| { let (sn, cs) = (i as f32 / 120.0 * TAU).sin_cos(); Vec2::new(0.232 * cs.signum() * cs.abs().powf(0.85), 0.074 * sn.signum() * sn.abs().powf(0.92)) }).collect();
    b.rides("instrument plate", Mesh::grid(8, 120, |a, t| { let q = oval[((t * 120.0).round() as usize) % 120] * a; onto(o.at(q.x, q.y, 0.006 - 0.003 * a.powi(8))) }).weld(1e-5).both(), Finish::Leather, 0.5, "dash");
    b.rides("instrument plate edge", bead(&oval.iter().map(|q| onto(o.at(q.x, q.y, 0.004))).collect::<Vec<_>>(), 0.0038, 0.0038, true), Finish::Chrome, 0.2, "dash");
    let mut k = Board::default();
    let speeds: Vec<String> = (0..=7).map(|i| (i * 20).to_string()).collect();
    let says: Vec<&str> = speeds.iter().map(String::as_str).collect();
    let big = [[-0.082f32, 0.002f32], [0.082, 0.002]];
    let small = [[-0.178f32, -0.002f32], [0.178, -0.002]];
    k.dial(&Dial { x: big[0][0], y: big[0][1], r: 0.054, sweep: [-2.3, 2.3], marks: 8, steps: 4, says: &says, needle: 0.0, red: 2.0 });
    k.dial(&Dial { x: big[1][0], y: big[1][1], r: 0.054, sweep: [-2.3, 2.3], marks: 7, steps: 5, says: &["0", "10", "20", "30", "40", "50", "60"], needle: 0.0, red: 0.87 });
    for ([x, y], (text, at)) in small.into_iter().zip([(["E", "", "F"], 0.6f32), (["C", "", "H"], 0.35)]) {
        k.dial(&Dial { x, y, r: 0.0270, sweep: [-1.5, 1.5], marks: 3, steps: 4, says: &text, needle: at, red: 2.0 });
    }
    k.fit(b, "instruments", o.at(0.0, 0.0, 0.0070), o.out(), "dash");
    let mut rims = Mesh::default();
    for ([x, y], q) in big.iter().map(|p| (*p, 0.0590f32)).chain(small.iter().map(|p| (*p, 0.0305))) {
        rims.add(&turned(o.at(x, y, 0.005), o.out(), &[[0.0, q * 1.06], [0.009, q * 1.05], [0.013, q * 1.0], [0.008, q * 0.955], [0.002, q * 0.945]], 56));
    }
    b.rides("instrument rims", rims, Finish::Chrome, 0.4, "dash");
    // in the middle: knobs, a wireless, the heater's slide
    let on = |x: f32, y: f32, d: f32| onto(Vec3::new(HOOD_AT - x, 0.736 + y, o.at(0.0, 0.0, d).z));
    let knob = |x: f32, y: f32| turned(on(x, y, 0.0), o.out(), &[[0.0, 0.005], [0.016, 0.005], [0.017, 0.0115], [0.026, 0.0125], [0.030, 0.0100], [0.031, 0.0]], 28);
    b.rides("dash knobs", [[0.268f32, 0.030f32], [0.268, -0.020], [0.304, 0.030], [0.366, 0.030], [0.402, 0.030]].iter().fold(Mesh::default(), |m, q| m.with(&knob(q[0], q[1]))), Finish::Black, 0.3, "dash");
    b.rides("ignition lock", turned(on(0.335, 0.030, 0.0), o.out(), &[[0.0, 0.014], [0.007, 0.013], [0.008, 0.0]], 28), Finish::Chrome, 0.1, "dash");
    b.rides("wireless", boxed(on(0.365, -0.046, 0.004), [0.085, 0.024, 0.006], 0.005), Finish::Chrome, 0.8, "dash");
    b.rides("wireless scale", boxed(on(0.365, -0.046, 0.0095), [0.050, 0.014, 0.002], 0.002), Finish::Black, 0.1, "dash");
    b.rides("wireless knobs", [0.296f32, 0.434].iter().fold(Mesh::default(), |m, x| m.with(&turned(on(*x, -0.046, 0.008), o.out(), &[[0.0, 0.011], [0.014, 0.010], [0.016, 0.0]], 28))), Finish::Black, 0.1, "dash");
    // a long slanting pull before the passenger, in a bright eye
    let eye = |t: f32, k: f32, d: f32| { let (sn, cs) = (t * TAU).sin_cos(); let (u, v) = (0.105 * k * cs, 0.030 * k * sn); on(0.685 + u, 0.006 + v - 0.20 * u, d) };
    b.rides("grab handle ring", bead(&(0..90).map(|i| eye(i as f32 / 90.0, 1.0, 0.004)).collect::<Vec<_>>(), 0.0045, 0.0045, true), Finish::Chrome, 0.2, "dash");
    b.rides("grab handle well", Mesh::grid(8, 90, |a, t| eye(t, a, 0.0022)).weld(1e-5).both(), Finish::Black, 0.1, "dash");
    b.rides("grab handle", bead(&(0..=20).map(|i| { let u = 0.092 * (i as f32 / 10.0 - 1.0); on(0.685 + u, 0.006 - 0.20 * u, 0.006 + 0.022 * (1.0 - (u / 0.092).powi(4)).max(0.0).sqrt()) }).collect::<Vec<_>>(), 0.0085, 0.0065, false), Finish::Chrome, 0.3, "dash");

    // the broad hump over the gearbox, the lever out of its left side, the brake beside it
    b.rides("tunnel cover", Mesh::grid(60, 60, |a, t| {
        let x = 1.410 + 1.200 * a;
        let u = (2.0 * t - 1.0) * 2.0;
        let h = 0.500 - 0.075 * ease(1.70, 2.20, x);
        if u.abs() < 1.0 { c(x, 0.085 * u, h - 0.012 * u * u) } else { let v = u.abs() - 1.0; let y = 0.085 + 0.090 * v; c(x, y * u.signum(), h - 0.012 + (s.floor_at(x, y) + 0.016 - h + 0.012) * v.powf(0.7)) }
    }), Finish::Carpet, 2.5, "floor");
    stick(b, c(1.930, 0.030, 0.462), 0.195, (0.021, Finish::Black), true, "floor");
    b.rides("ash tray", boxed(c(2.120, 0.0, 0.437), [0.034, 0.008, 0.046], 0.006).with(&(0..6).fold(Mesh::default(), |m, i| m.with(&boxed(c(2.093 + 0.011 * i as f32, 0.0, 0.446), [0.030, 0.0018, 0.0024], 0.001)))), Finish::Chrome, 0.2, "floor");
    let p = c(2.080, 0.132, 0.400);
    b.rides("hand brake", rod(p, p + Vec3::new(0.0, 0.130, 0.150), 0.0080).with(&rod(p + Vec3::new(0.0, 0.070, 0.081), p + Vec3::new(0.0, 0.131, 0.151), 0.0115)), Finish::Chrome, 0.6, "floor");

    // wheel: black, on three pairs of sprung wires
    let axis = Vec3::new(0.0, 0.26, -1.0).normalize();
    let hub = c(2.010, HOOD_AT, 0.795);
    let foot = c(1.375, HOOD_AT - 0.01, 0.625);
    helm(b, &Helm { at: hub, axis, r: 0.205, grip: 0.0118, spokes: &[], broad: 0.0, slot: false, flat: 0.0, rim: Finish::Black, arms: Finish::Chrome, pad: 0.036 }, foot, toe);
    let down = (Vec3::NEG_Y - axis * axis.dot(Vec3::NEG_Y)).normalize();
    let wires = [0.0f32, 2.094, -2.094].iter().fold(Mesh::default(), |mut m, a| {
        let d = down * a.cos() + axis.cross(down).normalize() * a.sin();
        let w = axis.cross(d);
        for i in 0..4 {
            let v = 0.0072 * (i as f32 - 1.5);
            m.add(&Mesh::tube(&path(&[hub - axis * 0.026 + d * 0.026 + w * v, hub - axis * 0.012 + d * 0.110 + w * v, hub + d * 0.200 + w * v], 0.01), 0.0021, 10));
        }
        m.with(&boxed(Vec3::ZERO, [0.017, 0.012, 0.007], 0.004).turned(bevy_math::Quat::from_mat3(&bevy_math::Mat3::from_cols(w, d, w.cross(d)))).moved(hub + d * 0.192))
    });
    b.inner("steering wheel wires", wires, Finish::Chrome, 0.5, "steering wheel");
    b.inner("wheel boss", turned(hub - axis * 0.026, axis, &[[0.0, 0.0420], [0.014, 0.0415], [0.018, 0.0380], [0.018, 0.0300]], 56), Finish::Chrome, 0.2, "steering wheel");
    b.bolt_once("steering column", "bulkhead", foot, 9.0);
    b.bolt_once("steering column", "dash", hub - axis * 0.19, 9.0);
    pedals(b, c(1.520, HOOD_AT - 0.105, fl + 0.120), 3, 0.105, "bulkhead");
    let inner = |x: f32, z: f32, d: f32| FORM.side(x, z, -0.050) - Vec3::X * (casing(Vec3::new(x, 0.8, z)) + d);
    let lever = |w: Vec3, e: Vec3| turned(w, Vec3::NEG_X, &[[0.0, 0.021], [0.006, 0.019], [0.009, 0.010], [0.018, 0.009], [0.021, 0.0]], 28).with(&rod(w - Vec3::X * 0.016, w + e, 0.0055)).with(&blob(Vec3::splat(0.0095)).moved(w + e));
    b.rides("window winder ~", lever(inner(2.040, 0.540, 0.002), Vec3::new(-0.026, -0.075, 0.020)), Finish::Chrome, 0.2, "door casing ~");
    b.rides("inner door handle ~", lever(inner(2.300, 0.585, 0.002), Vec3::new(-0.024, -0.010, 0.070)), Finish::Chrome, 0.2, "door casing ~");
    let foot = FORM.top(1.715, 0.0, 0.0) + Vec3::Y * 0.002;
    let m = foot + Vec3::new(0.0, 0.100, -0.030);
    b.rides("mirror", boxed(m, [0.085, 0.026, 0.009], 0.010).with(&rod(foot - Vec3::Y * 0.02, m + Vec3::Z * 0.008, 0.005)).with(&boxed(foot, [0.022, 0.004, 0.012], 0.003)), Finish::Chrome, 0.3, "dash");
    b.rides("mirror face", boxed(m - Vec3::Z * 0.0092, [0.080, 0.021, 0.001], 0.001), Finish::Mirror, 0.05, "dash");
}

/// The six, its two side-draught carburettors, and the pipes, which all leave on the left.
fn engine(b: &mut Bench, s: &Spider) {
    b.stage = 4;
    let (front, up, tall) = (0.450f32, 0.375f32, 0.400f32);
    let first = b.parts.len();
    let end = straight(b, c(front, 0.0, up), 6, 0.110, tall, 262.0, Finish::Iron) + FORM.axle;
    let mut i = 0;
    b.parts.retain(|p| { i += 1; i <= first || !["carburettor", "air cleaner"].contains(&p.name.as_str()) });
    // a small fan, to clear the hood
    let hub = c(front, 0.0, up + 0.235);
    for p in b.parts.iter_mut().skip(first).filter(|p| p.name == "fan") {
        p.mesh = p.mesh.clone().map(|v| Vec3::new(hub.x + (v.x - hub.x) * 0.72, hub.y + (v.y - hub.y) * 0.72, v.z));
    }
    let head = up + 0.10 + 0.31 * tall;
    let (mut pots, mut filters) = (Mesh::default(), Mesh::default());
    for x in [front + 0.27, front + 0.55] {
        let p = c(x, 0.240, head + 0.055);
        pots.add(&boxed(p, [0.036, 0.030, 0.030], 0.010).with(&turned(p, Vec3::Y, &[[0.0, 0.0], [0.0, 0.036], [0.034, 0.036], [0.040, 0.026], [0.092, 0.024], [0.100, 0.014], [0.108, 0.012], [0.110, 0.0]], 36)).with(&turned(p - Vec3::Z * 0.062 + Vec3::X * 0.010 - Vec3::Y * 0.030, Vec3::Y, &[[0.0, 0.0], [0.0, 0.028], [0.060, 0.028], [0.064, 0.0]], 28)));
        filters.add(&turned(p + Vec3::X * 0.034, Vec3::X, &[[0.0, 0.0], [0.0, 0.066], [0.004, 0.070], [0.046, 0.070], [0.050, 0.064], [0.050, 0.0]], 48));
    }
    b.lump("carburettors", pots, Finish::Alloy, 4.0, "engine");
    b.lump("air cleaners", filters, Finish::Chrome, 1.4, "engine");
    s.gears(b, end, up, 0.95);
    b.stage = 3;
    let out = |y: f32, w: f32| Mesh::tube(&path(&[c(front + 0.785, 0.150, head - 0.150), c(1.370, 0.200 + w, 0.255), c(1.560, 0.310 + w, 0.190), c(1.640, 0.310 + w, 0.188)], 0.012), 0.022, 18).with(&Mesh::tube(&path(&[c(2.180, 0.310 + w, 0.188), c(2.500, 0.290 + w, 0.195), c(2.740, 0.290 + w, 0.400), c(2.950, 0.290 + w, 0.455), c(3.150, 0.310 + w, 0.415), c(3.420, y, 0.330), c(3.560, y, 0.318)], 0.012), 0.022, 18));
    b.lump("exhaust pipes", out(0.300, -0.026).with(&out(0.360, 0.034)), Finish::Steel, 11.0, "exhaust");
    b.lump("silencer", silencer(c(1.620, 0.312, 0.186), c(2.200, 0.312, 0.186), 0.082, 0.048), Finish::Steel, 9.0, "exhaust");
    b.lump("exhaust tips", [0.300f32, 0.360].iter().fold(Mesh::default(), |m, y| m.with(&tip(&[c(3.540, *y, 0.319), c(3.700, *y, 0.312), c(3.850, *y, 0.300)], 0.025))), Finish::Chrome, 0.8, "exhaust");
    b.bolt_once("silencer", "floor", c(1.900, 0.312, s.floor - 0.02), 4.0);
    b.bolt_once("exhaust pipes", "boot floor", c(3.350, 0.320, s.boot - 0.03), 3.0);
}

fn make() -> (Vec<Piece>, Vec<Fix>) {
    let mut b = Bench::default();
    let k = coat();
    let s = &k.on;
    s.build(&mut b);
    engine(&mut b, s);
    s.bay(&mut b, 0.240);
    let toe = s.front_legs(&mut b, 0.142);
    s.live_axle(&mut b, 0.375, 0.140, 0.95);
    s.tank(&mut b, c(3.150, 0.0, 0.640), [0.360, 0.070, 0.110], FORM.top(3.085, 0.45, -0.05) * Vec3::new(-1.0, 1.0, 1.0), 52.0, "boot floor");
    wired(&mut b, s, c(3.400, 0.0, 0.530));
    let m = k.dress(&mut b);
    face(&mut b, &m.nose);
    stern_parts(&mut b, &m.tail);
    colours(&mut b, &k, &m.all, &m.tail);
    trim(&mut b);
    cabin(&mut b, s, toe);
    b.bolt("hood frame", "scuttle panel", FORM.top(1.485, 0.25, -0.020), 12.0);
    b.bolt("hood frame", "nose panel", FORM.top(0.420, 0.10, -0.020), 10.0);
    b.bolt("boot lid frame", "deck panel", FORM.top(3.070, 0.30, -0.020), 12.0);
    b.bolt("boot lid frame", "tail panel", FORM.back(0.18, 0.512, -0.020), 9.0);
    b.done()
}
