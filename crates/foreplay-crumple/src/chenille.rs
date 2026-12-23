// SPDX-License-Identifier: MPL-2.0
//! Chenille: the longest open car of the late fifties. Fins that climb the whole length of the
//! rear wing, two pointed lamps under each, a jewelled grille in two tiers, a screen that wraps
//! round to the doors, and room for six under a folded roof.

use crate::kit::{Bench, Car, Drives, Finish, Piece, Trim, Tyre, at, blob, boxed, ellipse, laminated, metal, resample, rod, toughened, turned};
use crate::outfit::{Live, Sprung, arms, battery, casing, corners, cross_rib, exhaust, floor, pedals, post, radiator, round_lamp, servo, settle, skin_of, smooth_min, steering_gear, wall, wheel_box, wheels};
use crate::rig::Fix;
use crate::shape::{Mesh, ease, path};
use crate::works::{bead, beam, bench_seat, glide, smooth_max, steel_wheel, steering, vee_eight};
use bevy_math::{Quat, Vec2, Vec3};
use std::f32::consts::{PI, TAU};

pub const CAR: Car = Car {
    name: "chenille",
    trim: Trim { paint: [0.76, 0.36, 0.41], second: [0.86, 0.84, 0.79], metal: 0.12, seats: [0.80, 0.77, 0.70], carpet: [0.34, 0.15, 0.17] },
    weighs: 2230.0,
    drives: Drives { low: false, top_speed: 51.0, to_sixty: 11.0, grip: 0.84, front_drive: 0.0, redline_rpm: 4800.0, drag_area: 1.15, spring: 31_000.0 },
    make,
};

pub const WHEELBASE: f32 = 3.302;
const TRACK: f32 = 1.549;
const TYRE: Tyre = Tyre { r: 0.367, wide: 0.216, bead: 0.196, hub: 0.352, blocks: false };

/// Half a shut line.
const GAP: f32 = 0.0028;
/// Where the doors begin and end.
const DOOR: [f32; 2] = [0.909, 2.147];

/// The line along the top of the wings, from the brow over the lamps to the tip of the fin.
fn crest(u: f32) -> f32 {
    glide(&[[-0.80, 0.842], [-0.76, 0.852], [-0.68, 0.880], [-0.60, 0.899], [-0.45, 0.915], [0.0, 0.926], [0.43, 0.935], [0.78, 0.940], [1.28, 0.945], [2.14, 0.955], [2.62, 0.968], [2.97, 0.981], [3.28, 1.013], [3.72, 1.073], [4.157, 1.118], [4.60, 1.133], [5.00, 1.141]], u)
}

/// The line down the middle: hood, then the lid of the boot.
fn middle(u: f32) -> f32 {
    glide(&[[-0.80, 0.800], [-0.74, 0.815], [-0.66, 0.848], [-0.50, 0.886], [-0.20, 0.922], [0.20, 0.946], [0.75, 0.962], [1.30, 0.966], [2.60, 0.978], [3.10, 0.985], [3.60, 0.974], [4.00, 0.950], [4.40, 0.900], [4.62, 0.848], [4.76, 0.790], [4.95, 0.700]], u)
}

/// How high the skin stands at a place seen from above.
fn top(u: f32, y: f32) -> f32 {
    let y = y.abs();
    let (m, c) = (middle(u), crest(u));
    let back = ease(2.3, 3.5, u);
    let (from, to) = (0.50 + 0.22 * back, 0.88 + 0.035 * back);
    let t = ((y - from) / (to - from)).clamp(0.0, 1.0);
    // the valley beside the wing runs out before the screen; behind, the fin climbs steeply
    let climb = t * t * (3.0 - 2.0 * t);
    let bow = 0.030 * (1.0 - back) + 0.014 * back;
    let dip = 0.012 * ease(1.0, 0.0, u) * ease(0.40, 0.66, y) * ease(0.88, 0.70, y);
    m + (c - m) * climb - bow * (y / 0.72).min(1.15).powi(2) * (1.0 - climb) - dip
}

/// How far out the side stands.
fn side(u: f32, h: f32) -> f32 {
    let wide = glide(&[[-0.80, 0.990], [-0.50, 1.004], [0.0, 1.012], [0.9, 1.018], [2.2, 1.018], [3.2, 1.014], [4.0, 1.003], [4.5, 0.990], [5.0, 0.970]], u);
    let tuck = glide(&[[0.14, 0.120], [0.22, 0.088], [0.32, 0.052], [0.45, 0.016], [0.60, 0.0], [0.72, 0.008], [0.84, 0.034], [0.94, 0.060], [1.02, 0.068], [1.15, 0.060]], h);
    // a long roll along the top of the front wing with a soft hollow under it, gone by the doors
    let roll = ease(1.9, -0.2, u);
    let hollow = 0.015 * roll * (-((h - 0.700) / 0.050).powi(2)).exp() - 0.014 * roll * ease(0.70, 0.79, h);
    wide - tuck - hollow
}

/// Where the nose stands, seen from above: a shallow vee between two brows.
fn nose(y: f32) -> f32 {
    glide(&[[0.0, -0.762], [0.25, -0.744], [0.52, -0.722], [0.66, -0.742], [0.80, -0.764], [0.92, -0.756], [1.02, -0.700]], y.abs())
}

/// Where the tail stands: the fins' ends lean back, the lamps' stalks forward.
fn tail(y: f32, h: f32) -> f32 {
    let out = glide(&[[0.30, 4.800], [0.60, 4.800], [0.69, 4.806], [0.90, 4.728], [0.95, 4.752], [1.14, 4.905], [1.30, 5.02]], h);
    let mid = glide(&[[0.30, 4.80], [0.60, 4.79], [0.76, 4.77], [0.90, 4.76]], h);
    mid + (out - mid) * ease(0.70, 0.80, y.abs())
}

/// The whole body as one signed distance; what is left out of it is cut away later.
fn body(p: Vec3) -> f32 {
    let (u, y, h) = (-p.z, p.x.abs(), p.y);
    let e = 0.004;
    let slope = Vec2::new(top(u, y + e) - top(u, y - e), top(u + e, y) - top(u - e, y)).length() / (2.0 * e);
    let over = (h - top(u, y)) / (1.0 + slope * slope).sqrt();
    let flank = (y - side(u, h)) * 0.97;
    let r = 0.105 - 0.083 * ease(2.2, 3.7, u);
    let shell = smooth_max(over, flank, r);
    let front = smooth_max(shell, nose(y) - u, 0.075);
    smooth_max(front, (u - tail(y, h)) * 0.80, 0.022)
}

fn band(a: f32, b: f32, x: f32) -> f32 {
    (a - x).max(x - b)
}

/// The lower edge of the sides.
fn hem_line(u: f32) -> f32 {
    glide(&[[-0.80, 0.500], [-0.40, 0.42], [0.55, 0.205], [0.90, 0.205], [2.84, 0.212], [3.84, 0.268], [4.77, 0.345], [5.0, 0.36]], u)
}

fn front_arch(p: Vec3) -> f32 {
    let q = Vec2::new((-p.z - 0.020) / 0.400, (p.y - 0.300) / 0.312);
    ((q.x.abs().powf(2.5) + q.y.max(0.0).powf(2.5)).powf(1.0 / 2.5) - 1.0) * 0.33
}

/// The panel over the rear wheel.
fn skirt(p: Vec3) -> f32 {
    corners(Vec2::new(-p.z, p.y), &[[2.838, 0.10], [2.838, 0.443], [3.838, 0.443], [3.838, 0.10]], 0.03)
}

/// The hole the people sit in, seen from above.
fn hole(p: Vec3) -> f32 {
    corners(Vec2::new(-p.z, p.x.abs()), &[[0.860, -0.5], [0.880, 0.40], [0.990, 0.72], [1.120, 0.800], [3.30, 0.770], [3.400, 0.64], [3.425, -0.5]], 0.02).max(0.86 - p.y)
}

fn lid(p: Vec3) -> f32 {
    let (u, y) = (-p.z, p.x.abs());
    // between the bright spears on the wings, back to the foot of the screen
    (y - 0.765).max(u - 0.560 - 0.17 * (y / 0.78).powi(2)).max(0.60 - p.y)
}

fn lid_half(u: f32) -> f32 {
    glide(&[[3.1, 0.700], [4.0, 0.690], [4.8, 0.640]], u)
}

fn deck(p: Vec3) -> f32 {
    let (u, y) = (-p.z, p.x.abs());
    (y - lid_half(u)).max(3.520 - u).max(0.752 - p.y).max(u - 4.90)
}

/// A place on the skin nearest to this one, `off` it.
fn lay(u: f32, y: f32, h: f32, off: f32) -> Vec3 {
    settle(&body, at(u, y, h), off)
}

fn panels(b: &mut Bench) {
    let mild = metal(1.95e8, 3.3e8, 0.75);
    let fold = |m: Mesh, r: f32, d: f32| m.hem(r, d, |p| p.x.abs() > 1e-4);
    let skin = skin_of(body, at(5.05, 0.0, 0.17), at(-0.86, 1.06, 1.18), 0.017, 0.0006);
    // the lower face is all grille and lamps, the lower tail all bumper
    let mouth = |p: Vec3| band(-9.0, -0.640, -p.z).max(p.y - 0.772);
    let stern = |p: Vec3| (4.760 + p.z).max(p.y - if p.x.abs() < 0.70 { 0.752 } else { 0.700 });
    let under = |p: Vec3| p.y - hem_line(-p.z);
    let cheek = |p: Vec3| band(-9.0, -0.375, -p.z).max(p.y - 0.592);
    let s = skin.drop(mouth).drop(cheek).drop(stern).drop(under).drop(front_arch).drop(hole);
    let (hood, s) = (s.keep(|p| lid(p) + GAP), s.drop(|p| lid(p) - GAP));
    let (boot, s) = (s.keep(|p| deck(p) + GAP), s.drop(|p| deck(p) - GAP));
    let (spat, s) = (s.keep(|p| (skirt(p) + GAP).max(0.307 - p.y)), s.drop(|p| skirt(p) - GAP));
    let across = |p: Vec3, a: f32, z: f32| band(a + GAP, z - GAP, -p.z);
    // inside this line the scuttle runs back under the ends of the screen
    let wrap = |p: Vec3| p.x.abs() - if -p.z < DOOR[0] { 0.765 } else { 0.878 };
    b.stage = 7;
    b.sheet("front wing ~", fold(s.keep(|p| across(p, -3.0, DOOR[0]).max(GAP - wrap(p))), 0.0022, 0.016), Finish::Paint, 1.0, 19.0, &mild);
    b.stage = 2;
    b.sheet("scuttle panel", fold(s.keep(|p| across(p, 0.3, 1.285).max(wrap(p) + GAP)), 0.002, 0.012).both(), Finish::Paint, 1.0, 6.0, &mild);
    let half = |p: Vec3| lid_half(-p.z) - p.x.abs();
    let rear = |p: Vec3| across(p, DOOR[1], 9.0);
    b.sheet("quarter panel ~", fold(s.keep(|p| rear(p).max((half(p) + 0.001).min(3.0 + p.z))), 0.0022, 0.016), Finish::Paint, 1.0, 30.0, &mild);
    b.sheet("tail panel", fold(s.keep(|p| (3.0 + p.z).max(-half(p) - 0.001)), 0.002, 0.012).both(), Finish::Paint, 1.0, 5.0, &mild);
    b.stage = 6;
    let door = s.keep(|p| across(p, DOOR[0], DOOR[1]).max(if -p.z < 1.285 + GAP { GAP - wrap(p) } else { -1.0 }));
    b.sheet("door ~", fold(door, 0.0022, 0.022), Finish::Paint, 1.0, 34.0, &mild);
    b.sheet("wheel skirt ~", fold(spat, 0.0022, 0.016), Finish::Paint, 1.0, 5.0, &mild);
    b.stage = 9;
    b.sheet("hood", fold(hood.clone(), 0.0022, 0.016).both(), Finish::Paint, 1.0, 27.0, &mild);
    let brace = |p: Vec3| {
        let (u, y) = (-p.z, p.x.abs());
        (-(lid(p) + 0.080)).min((y - (0.10 + 0.48 * ((u + 0.05) / 0.60).abs())).abs() - 0.045).min(y - 0.04).max(lid(p) + 0.014).max(-0.70 - u)
    };
    b.sheet("hood frame", hood.offset(-0.017).keep(brace).hem(0.004, 0.006, |p| p.x.abs() > 1e-4).both(), Finish::Under, 0.8, 10.0, &mild);
    b.stage = 6;
    b.sheet("boot lid", fold(boot.clone(), 0.0022, 0.016).both(), Finish::Paint, 1.0, 21.0, &mild);
    b.sheet("boot lid frame", boot.offset(-0.017).keep(|p| (-(deck(p) + 0.085)).min(p.x.abs() - 0.035).max(deck(p) + 0.014)).hem(0.004, 0.006, |p| p.x.abs() > 1e-4).both(), Finish::Under, 0.8, 8.0, &mild);
}

/// A lens of a lamp with rings pressed in it, `a` and `t` across and up.
fn oval_lens(mid: Vec3, a: f32, t: f32, bulge: f32) -> Mesh {
    Mesh::grid(40, 72, |s, k| {
        let (n, c) = (k * TAU).sin_cos();
        mid + Vec3::new(a * s * c, t * s * n, bulge * (1.0 - s * s) + 0.0010 * (s * 9.0 * TAU).sin())
    })
}

/// The front of the bumper seen from above.
fn prow(y: f32) -> f32 {
    glide(&[[0.0, -0.806], [0.35, -0.796], [0.60, -0.790], [0.80, -0.790], [0.92, -0.770], [0.98, -0.725], [1.012, -0.640]], y)
}

/// The front bumper: a deep blade that swells into a pod for two lamps at each end, then runs
/// back along the wing.
fn bumper(p: Vec3) -> f32 {
    let (u, y, h) = (-p.z, p.x.abs(), p.y);
    let out = smooth_max((prow(y.min(1.0)) - u) * 0.9, y - 1.018, 0.07);
    // its ends stand taller, up to the bar under the lamps
    let end = ease(-0.76, -0.58, u) * ease(0.86, 0.98, y);
    let blade = smooth_max(out + 0.012 * (1.0 - end), (h - 0.338 - 0.048 * end).abs() - 0.080 - 0.055 * end, 0.055);
    let pod = |c: f32| {
        let r = Vec2::new((y - c) / 0.112, (h - 0.366) / 0.098).length();
        smooth_max((r - 1.0) * 0.10, (-0.822 - u).max(u + 0.52), 0.045)
    };
    smooth_min(blade, smooth_min(pod(0.690), pod(0.898), 0.018), 0.050)
}

/// The round end of the rear wing, open behind like a jet's.
fn pod(p: Vec3) -> f32 {
    let (u, y, h) = (-p.z, p.x.abs(), p.y);
    let lean = 0.25 * (h - 0.535);
    let wide = 0.146 - 0.020 * ease(4.92, 4.70, u);
    let r = Vec2::new((y - 0.858) / wide, (h - 0.535 - 0.012) / (0.160 - 0.012 * ease(4.92, 4.70, u))).length();
    smooth_max((r - 1.0) * 0.145, (u - 4.965 + lean).max(4.700 - u), 0.050)
}

/// Studs on crossed bars, `rows` of them, as jewellery for either end: `line` gives where the
/// face stands at `y`, `s` which way it looks.
fn studs(half: f32, rows: &[f32], pitch: f32, s: f32, line: impl Fn(f32, f32) -> f32) -> Mesh {
    let mut m = Mesh::default();
    let n = (half / pitch) as i32;
    let on = |y: f32, h: f32, d: f32| at(line(y, h) - s * d, y, h);
    for h in rows {
        let l: Vec<Vec3> = (0..=60).map(|i| { let y = half * (i as f32 / 30.0 - 1.0); on(y, *h, 0.0) }).collect();
        m.add(&Mesh::sweep(&l, &ellipse(0.0022, 0.0040, 8), true, false, |_| Vec3::Y, |_| 1.0));
        for i in -n..=n {
            m.add(&turned(on(i as f32 * pitch, *h, -0.004), Vec3::Z * s, &[[0.0, 0.0075], [0.018, 0.0060], [0.026, 0.0068], [0.029, 0.0060], [0.030, 0.0]], 14));
        }
    }
    let (lo, hi) = (rows[0] - 0.017, rows[rows.len() - 1] + 0.017);
    for i in -n..=n {
        let y = i as f32 * pitch;
        m.add(&Mesh::sweep(&[on(y, lo, -0.004), on(y, 0.5 * (lo + hi), -0.004), on(y, hi, -0.004)], &ellipse(0.0026, 0.0075, 8), true, false, |_| Vec3::X, |_| 1.0));
    }
    m
}

/// Everything bright at the front.
fn face(b: &mut Bench) {
    let bar = metal(3.1e8, 4.7e8, 0.6);
    let cast = metal(2.4e8, 2.8e8, 0.06);
    let mild = metal(1.95e8, 3.3e8, 0.75);
    b.stage = 8;
    // where grille and bars stand, in from the lip above
    let line = |y: f32, h: f32| nose(y) + 0.040 + 0.05 * (0.70 - h);
    let across = |h: f32, d: f32, half: f32, sag: f32, n: usize| -> Vec<Vec3> {
        (0..=n).map(|i| {
            let y = half * (2.0 * i as f32 / n as f32 - 1.0);
            let h = h - sag * (1.0 - (y / 0.55).abs()).max(0.0);
            at(line(y, h) - d, y, h)
        }).collect()
    };
    b.sheet("nose panel", Mesh::grid(8, 90, |s, t| { let y = 0.560 * (2.0 * t - 1.0); at(nose(y) + 0.014 + 0.012 * s, y, 0.768 - 0.050 * s) }).hem(0.002, 0.012, |_| true), Finish::Paint, 1.0, 1.6, &mild);
    let upper = studs(0.548, &[0.612, 0.645, 0.678], 0.0565, 1.0, line);
    let lower = studs(0.560, &[0.452, 0.482, 0.512], 0.0565, 1.0, |y, h| line(y, h) + 0.012);
    let plate = |lo: f32, hi: f32, d: f32, half: f32| Mesh::grid(12, 70, move |s, t| { let (y, h) = (half * (2.0 * t - 1.0), lo + (hi - lo) * s); at(line(y, h) + d, y, h) });
    let head = Mesh::sweep(&across(0.710, 0.012, 0.562, 0.0, 60), &ellipse(0.013, 0.012, 16), true, false, |_| Vec3::Y, |_| 1.0);
    b.caged("grille", upper.with(&lower).with(&head), plate(0.425, 0.715, 0.0, 0.58), Finish::Chrome, 1.3, 9.0, &cast);
    b.sheet("grille backing", plate(0.400, 0.770, 0.062, 0.60), Finish::Black, 0.9, 4.0, &metal(1.9e8, 3.3e8, 0.5));
    // the bar between the tiers dips to a vee in the middle and runs on under the lamps
    let mid = Mesh::sweep(&across(0.560, 0.030, 0.556, 0.022, 80), &[[-0.034, 0.010], [-0.010, 0.019], [0.008, 0.017], [0.016, 0.004], [0.015, -0.010], [0.004, -0.020], [-0.034, -0.022]].map(|p| Vec2::new(-p[0], p[1])), true, false, |_| Vec3::Y, |_| 1.0);
    b.sheet("grille bar", mid, Finish::Chrome, 1.6, 4.0, &bar);
    let shelf = path(&[at(-0.722, 0.562, 0.562), at(-0.762, 0.70, 0.565), at(-0.780, 0.84, 0.567), at(-0.765, 0.945, 0.570), at(-0.700, 1.002, 0.574), at(-0.560, 1.013, 0.580), at(-0.400, 1.013, 0.588)], 0.010);
    let shelf = Mesh::sweep(&shelf, &[[-0.060, 0.012], [-0.012, 0.018], [0.003, 0.013], [0.007, 0.0], [0.003, -0.013], [-0.012, -0.020], [-0.060, -0.022]].map(|p| Vec2::new(-p[0], p[1])), true, false, |_| Vec3::Y, |_| 1.0);
    b.sheet("brow bar ~", shelf, Finish::Chrome, 1.4, 3.0, &bar);
    // two lamps a side in one pod under the brow
    let nacelle = |p: Vec3| {
        let (u, y, h) = (-p.z, p.x.abs(), p.y);
        let r = |c: f32| Vec2::new(y - c, h - 0.672).length() - 0.101;
        smooth_max(smooth_min(r(0.690), r(0.898), 0.060), (-0.735 - u).max(u + 0.500), 0.022)
    };
    let shell = skin_of(nacelle, at(-0.48, 0.54, 0.55), at(-0.76, 1.03, 0.80), 0.0085, 0.0005);
    let wells = |p: Vec3| [0.690f32, 0.898].iter().map(|c| Vec2::new(p.x.abs() - c, p.y - 0.672).length() - 0.083).fold(9.0, f32::min).max(-p.z + 0.66);
    b.sheet("lamp pod ~", shell.drop(wells).drop(|p| p.z - 0.505).drop(|p| p.x - 0.545), Finish::Paint, 1.0, 3.0, &mild);
    let round = |p: Vec3| [0.690f32, 0.898].iter().map(|c| Vec2::new(p.x - c, p.y - 0.672).length() - 0.096).fold(9.0, f32::min);
    b.sheet("lamp surround ~", Mesh::grid(34, 60, |s, t| { let (y, h) = (0.552 + 0.440 * t, 0.578 + 0.200 * s); at(nose(y) + 0.052 + 0.10 * ease(0.955, 0.995, y), y, h) }).drop(round), Finish::Paint, 1.0, 1.2, &mild);
    b.weld("lamp surround ~", "lamp pod ~", 0.05, 0.04, 3.0);
    b.weld("lamp surround ~", "front wing ~", 0.06, 0.05, 4.0);
    for (n, y) in [("outer", 0.898f32), ("inner", 0.690)] {
        let c = at(-0.738, y, 0.672);
        round_lamp(b, &format!("{n} headlamp"), c + Vec3::Z * 0.004, Vec3::Z, 0.0725, "lamp pod ~");
        b.rides(&format!("{n} lamp bezel ~"), turned(c - Vec3::Z * 0.022, Vec3::Z, &[[0.0, 0.0985], [0.030, 0.0975], [0.042, 0.0935], [0.046, 0.0885], [0.043, 0.0835], [0.028, 0.0790], [0.010, 0.0785]], 80), Finish::Chrome, 0.4, "lamp pod ~");
    }
    // pinched bright plate between the pair
    b.rides("lamp mask ~", Mesh::grid(26, 26, |s, t| {
        let (v, w) = (2.0 * s - 1.0, 2.0 * t - 1.0);
        let h = 0.052 * v + 0.020 * v.signum() * v.abs().powi(3);
        let half = (0.104 - (0.0985f32.powi(2) - h * h).max(0.0).sqrt()).max(0.001) + 0.012;
        at(-0.752 - 0.010 * (1.0 - w * w) - 0.012 * v * v, 0.794 + half * w, 0.672 + h)
    }), Finish::Chrome, 0.3, "lamp pod ~");
    // bumper
    let m = skin_of(bumper, at(-0.34, 0.0, 0.21), at(-0.86, 1.06, 0.57), 0.0115, 0.0006).drop(|p| p.z - if p.x < 0.95 { 0.68 } else { 0.375 });
    let lenses = |p: Vec3| [0.690f32, 0.898].iter().map(|c| (Vec2::new((p.x.abs() - c) / 0.078, (p.y - 0.366) / 0.060).length() - 1.0) * 0.06).fold(9.0, f32::min).max(0.74 - p.z);
    b.sheet("front bumper", m.drop(lenses).both().hem(0.003, 0.010, |p| p.x.abs() > 1e-4), Finish::Chrome, 2.6, 34.0, &bar);
    for (n, y, f) in [("inner", 0.690f32, Finish::LampGlass), ("outer", 0.898, Finish::AmberLens)] {
        let c = at(-0.806, y, 0.366);
        b.rides(&format!("{n} bumper lamp ~"), oval_lens(c, 0.074, 0.056, 0.010), f, 0.3, "front bumper");
        b.rides(&format!("{n} bumper lamp reflector ~"), oval_lens(c - Vec3::Z * 0.004, 0.077, 0.059, -0.045), Finish::Mirror, 0.2, "front bumper");
        let ring: Vec<Vec3> = (0..90).map(|i| { let (s, k) = (i as f32 / 90.0 * TAU).sin_cos(); c + Vec3::new(0.078 * k, 0.060 * s, 0.006) }).collect();
        b.rides(&format!("{n} bumper lamp seal ~"), bead(&ring, 0.0035, 0.0035, true), Finish::Rubber, 0.05, "front bumper");
    }
    let frame = [[-0.175f32, 0.262f32], [0.175, 0.262], [0.175, 0.436], [-0.175, 0.436]].map(|q| at(-0.812, q[0], q[1]));
    b.rides("front plate", boxed(at(-0.815, 0.0, 0.349), [0.152, 0.076, 0.001], 0.001), Finish::Black, 0.4, "front bumper");
    b.rides("front plate frame", Mesh::sweep(&resample(&frame, 160), &ellipse(0.012, 0.012, 12), true, true, |_| Vec3::Z, |_| 1.0), Finish::Chrome, 0.9, "front bumper");
    // on the hood: a wide shallow vee, and a spear along each wing with a fin at its nose
    b.stage = 9;
    let vee: Vec<Vec3> = (0..=40).map(|i| { let y = 0.155 * (i as f32 / 20.0 - 1.0); settle(&body, at(-0.742 + 0.05 * (y.abs() / 0.155), y, 0.845 + 0.050 * (y.abs() / 0.155)), 0.004) }).collect();
    b.rides("hood vee", Mesh::sweep(&vee, &ellipse(0.0060, 0.0075, 12), true, false, |_| Vec3::Y, |t| (1.0 - (2.0 * t - 1.0).abs().powi(3)).max(0.05)), Finish::Chrome, 0.3, "hood");
    b.stage = 7;
    let spear: Vec<Vec3> = (0..=90).map(|i| lay(-0.735 + 1.53 * i as f32 / 90.0, 0.774, 0.95, 0.004)).collect();
    let mut wing = Mesh::sweep(&spear, &ellipse(0.0105, 0.0055, 12), true, false, |_| Vec3::Y, |t| 0.55 + 0.45 * ease(0.35, 0.0, t));
    wing.add(&Mesh::grid(30, 10, |s, t| {
        let (n, k) = (t * TAU).sin_cos();
        let e = (1.0 - (2.0 * s - 1.0).abs().powf(2.4)).max(0.0);
        lay(-0.735 + 0.26 * s, 0.776, 0.9, 0.0) + Vec3::new(0.0085 * k * e, 0.030 * ease(0.0, 0.30, s) * ease(1.0, 0.35, s) + 0.010 * n * e, 0.0)
    }));
    for d in [-1.0f32, 1.0] {
        let l: Vec<Vec3> = (0..=20).map(|i| lay(-0.742, 0.776 + d * (0.010 + 0.085 * i as f32 / 20.0), 0.870, 0.006)).collect();
        wing.add(&Mesh::sweep(&l, &ellipse(0.0045, 0.0060, 10), true, false, |_| Vec3::Y, |t| 1.0 - 0.75 * t));
    }
    b.rides("wing spear ~", wing, Finish::Chrome, 0.9, "front wing ~");
}

/// Everything bright at the back.
fn stern(b: &mut Bench) {
    let bar = metal(3.1e8, 4.7e8, 0.6);
    b.stage = 6;
    let m = skin_of(pod, at(5.00, 0.60, 0.34), at(4.66, 1.03, 0.73), 0.0095, 0.0005);
    let c = |u: f32| at(u, 0.858, 0.540);
    let ring = |p: Vec3| Vec2::new((p.x - 0.858) / 0.112, (p.y - 0.545) / 0.126).length() - 1.0;
    let open = |p: Vec3| (ring(p) * 0.11).max(4.90 + p.z);
    b.sheet("rear bumper pod ~", m.drop(open).drop(|p| -p.z - 4.715).drop(|p| p.x - 0.62).hem(0.003, 0.030, |p| p.z < -4.85), Finish::Chrome, 2.4, 9.0, &bar);
    b.rides("rear bumper cup ~", Mesh::grid(20, 64, |s, t| {
        let (n, k) = (t * TAU).sin_cos();
        c(4.930 - 0.095 * (1.0 - s * s) - 0.030 * n * s) + Vec3::new(0.114 * s * k, 0.128 * s * n + 0.004, 0.0)
    }), Finish::Black, 0.8, "rear bumper pod ~");
    let oval: Vec<Vec3> = (0..80).map(|i| { let (n, k) = (i as f32 / 80.0 * TAU).sin_cos(); c(4.922 - 0.012 * n) + Vec3::new(0.066 * k, 0.062 * n, 0.0) }).collect();
    let mut jewel = bead(&oval, 0.0045, 0.0045, true);
    for d in [-1.0f32, 1.0] {
        jewel.add(&Mesh::sweep(&path(&[c(4.950) - Vec3::Y * 0.012, c(4.940) + Vec3::new(d * 0.060, 0.012, 0.0), c(4.922) + Vec3::new(d * 0.110, 0.040, 0.0)], 0.01), &ellipse(0.006, 0.010, 10), true, false, |_| Vec3::Y, |t| 1.0 - 0.7 * t));
    }
    b.rides("rear bumper jewel ~", jewel, Finish::Chrome, 0.5, "rear bumper pod ~");
    // reversing lamp behind the jewel
    b.rides("reversing lamp ~", Mesh::grid(16, 50, |s, t| { let (n, k) = (t * TAU).sin_cos(); c(4.915 - 0.012 * n * s) + Vec3::new(0.063 * s * k, 0.059 * s * n, 0.014 * (1.0 - s * s) + 0.0009 * (s * 40.0).sin()) }), Finish::LampGlass, 0.2, "rear bumper pod ~");
    let line = |y: f32| 4.842 - 0.030 * (y / 0.72).powi(2);
    let blade: Vec<Vec3> = (0..=70).map(|i| { let y = 0.735 * (i as f32 / 35.0 - 1.0); at(line(y), y, 0.418) }).collect();
    b.sheet("rear bumper", Mesh::sweep(&blade, &[[-0.050, -0.046], [-0.012, -0.044], [0.004, -0.030], [0.010, 0.0], [0.004, 0.032], [-0.012, 0.046], [-0.050, 0.048]].map(|p| Vec2::new(p[0], p[1])), false, false, |_| Vec3::Y, |_| 1.0), Finish::Chrome, 2.6, 16.0, &bar);
    // the jewelled panel over it
    let face = |y: f32, h: f32| 4.805 - 0.028 * (y / 0.72).powi(2) - 0.10 * (h - 0.60);
    b.rides("rear grille", studs(0.690, &[0.520, 0.572, 0.624], 0.066, -1.0, face), Finish::Chrome, 5.0, "rear grille backing");
    b.sheet("rear grille backing", Mesh::grid(40, 74, |s, t| {
        let (y, h) = (0.715 * (2.0 * t - 1.0), 0.462 + 0.250 * s);
        at(face(y, h) - 0.030 + 0.0025 * (h * 700.0).sin(), y, h)
    }), Finish::Steel, 1.0, 5.0, &metal(1.95e8, 3.3e8, 0.75));
    let top: Vec<Vec3> = (0..=70).map(|i| { let y = 0.700 * (i as f32 / 35.0 - 1.0); at(4.790 - 0.024 * (y / 0.7).powi(2), y, 0.730) }).collect();
    b.sheet("rear grille cap", Mesh::sweep(&top, &[[-0.045, -0.020], [-0.004, -0.018], [0.006, -0.008], [0.006, 0.010], [-0.004, 0.020], [-0.045, 0.024]].map(|p| Vec2::new(p[0], p[1])), true, false, |_| Vec3::Y, |_| 1.0), Finish::Chrome, 1.6, 4.0, &bar);
    b.rides("rear plate", boxed(at(4.868, 0.0, 0.392), [0.152, 0.076, 0.001], 0.001).with(&boxed(at(4.865, 0.0, 0.392), [0.160, 0.084, 0.002], 0.001)), Finish::Black, 0.4, "rear bumper");
    // painted corner between the panel, the pod and the end of the wing
    b.sheet("tail corner ~", Mesh::grid(16, 24, |s, t| {
        let (y, h) = (0.690 + 0.255 * t, 0.420 + 0.330 * s);
        at(4.768 - 0.10 * (h - 0.60) - 0.02 * t, y, h)
    }), Finish::Paint, 1.0, 1.5, &metal(1.95e8, 3.3e8, 0.75));
    b.weld("tail corner ~", "quarter panel ~", 0.08, 0.04, 6.0);
    // stalk from the pod up to the lamps
    let stalk = path(&[at(4.800, 0.880, 0.640), at(4.775, 0.905, 0.740), at(4.748, 0.930, 0.850), at(4.735, 0.940, 0.930)], 0.01);
    b.rides("lamp stalk ~", Mesh::sweep(&stalk, &ellipse(0.046, 0.030, 24), true, false, |_| Vec3::X, |t| 1.0 - 0.42 * t), Finish::Chrome, 2.0, "quarter panel ~");
    // a pair of rockets, one either side of the fin
    for (n, y, from) in [("outer", 0.984f32, 3.98f32), ("inner", 0.884, 4.28)] {
        let (tip, h) = (4.720f32, 0.968f32);
        let l: Vec<Vec3> = (0..=60).map(|i| { let s = i as f32 / 60.0; at(from + (tip - 0.150 - from) * s, y - 0.030 * (1.0 - s) * (y - 0.93).signum(), h - 0.010 * (1.0 - s)) }).collect();
        b.rides(&format!("{n} rocket ~"), Mesh::sweep(&l, &ellipse(0.0445, 0.0445, 40), true, false, |_| Vec3::Y, |t| 0.04 + 0.96 * t.powf(0.85)), Finish::Paint, 0.9, "quarter panel ~");
        let mut cup = turned(at(tip - 0.152, y, h), Vec3::NEG_Z, &[[0.0, 0.0448], [0.060, 0.0462], [0.150, 0.0470], [0.156, 0.0450], [0.156, 0.0400], [0.120, 0.0390]], 64);
        for i in 0..32 {
            let (n, k) = (i as f32 / 32.0 * TAU).sin_cos();
            cup.add(&rod(at(tip - 0.045, y + 0.0466 * k, h + 0.0466 * n), at(tip + 0.004, y + 0.0466 * k, h + 0.0466 * n), 0.0021));
        }
        b.rides(&format!("{n} tail lamp cup ~"), cup, Finish::Chrome, 0.5, "quarter panel ~");
        let bullet = |r: f32, long: f32| turned(at(tip - 0.010, y, h), Vec3::NEG_Z, &(0..=22).map(|i| { let s = i as f32 / 22.0; [long * s, r * (1.0 - s.powf(2.1)).max(0.0).powf(0.62)] }).collect::<Vec<_>>(), 48);
        b.rides(&format!("{n} tail lamp ~"), bullet(0.0415, 0.155), Finish::RedLens, 0.25, "quarter panel ~");
        b.rides(&format!("{n} tail lamp reflector ~"), bullet(0.032, 0.060), Finish::Mirror, 0.1, "quarter panel ~");
    }
    b.rides("boot vee", { let l: Vec<Vec3> = (0..=30).map(|i| { let y = 0.130 * (i as f32 / 15.0 - 1.0); settle(&body, at(4.66 - 0.05 * (y.abs() / 0.13), y, 0.82 + 0.02 * (y.abs() / 0.13)), 0.004) }).collect(); Mesh::sweep(&l, &ellipse(0.005, 0.006, 10), true, false, |_| Vec3::Y, |t| (1.0 - (2.0 * t - 1.0).abs().powi(3)).max(0.05)) }, Finish::Chrome, 0.2, "boot lid");
}

/// Bright lines, handles, mirror and wipers.
fn trim(b: &mut Bench) {
    let along = |a: f32, z: f32, h: &dyn Fn(f32) -> f32, off: f32| -> Vec<Vec3> {
        let n = ((z - a) / 0.02) as usize;
        (0..=n).map(|i| { let u = a + (z - a) * i as f32 / n as f32; at(u, side(u, h(u)) + off, h(u)) }).collect()
    };
    let low = |u: f32| 0.530 + 0.042 * ((u - 0.325) / 4.45);
    let edge = |u: f32| {
        // on the ridge of the wing, right to the tip of the fin
        let y = glide(&[[0.9, 0.905], [2.0, 0.898], [3.0, 0.905], [3.6, 0.918], [4.9, 0.922]], u);
        settle(&body, at(u, y, crest(u) + 0.01), 0.002)
    };
    for (n, a, z, on, stage) in [("wing", 0.330, DOOR[0] - GAP, "front wing ~", 7), ("door", DOOR[0] + GAP, DOOR[1] - GAP, "door ~", 6), ("quarter", DOOR[1] + GAP, 4.700, "quarter panel ~", 6)] {
        b.stage = stage;
        b.rides(&format!("{n} bright line ~"), Mesh::sweep(&along(a, z, &low, 0.002), &ellipse(0.0050, 0.0105, 12), true, false, |_| Vec3::Y, |_| 1.0), Finish::Chrome, 0.6, on);
        if n != "wing" {
            let a = a.max(1.30);
            let k = ((z.max(4.86 * f32::from(u8::from(n == "quarter"))) - a) / 0.025) as usize;
            let z = if n == "quarter" { 4.86 } else { z };
            let l: Vec<Vec3> = (0..=k).map(|i| edge(a + (z - a) * i as f32 / k as f32)).collect();
            b.rides(&format!("{n} crest line ~"), Mesh::sweep(&l, &ellipse(0.0110, 0.0055, 12), true, false, |_| Vec3::Y, |_| 1.0), Finish::Chrome, 0.6, on);
        }
    }
    b.stage = 6;
    b.rides("sill strip ~", Mesh::sweep(&along(0.62, 2.82, &|_| 0.222, 0.004), &ellipse(0.0050, 0.0170, 12), true, false, |_| Vec3::Y, |_| 1.0), Finish::Chrome, 1.0, "sill ~");
    let p = |u: f32, h: f32, o: f32| at(u, side(u, h) + o, h);
    let h = 0.822;
    let l = path(&[p(1.900, h, 0.0), p(1.912, h, 0.020), p(1.950, h, 0.028), p(2.04, h, 0.029), p(2.090, h, 0.020), p(2.102, h, 0.0)], 0.004);
    b.rides("door handle ~", Mesh::sweep(&l, &ellipse(0.0065, 0.0110, 16), true, false, |_| Vec3::Y, |_| 1.0).with(&turned(p(2.060, h - 0.045, -0.002), Vec3::X, &[[0.0, 0.013], [0.010, 0.012], [0.012, 0.0]], 24)), Finish::Chrome, 0.5, "door ~");
    let c = at(1.075, 0.985, 1.045);
    let glass = turned(c, Vec3::new(0.10, 0.05, -1.0), &[[-0.020, 0.0], [-0.016, 0.028], [-0.004, 0.050], [0.004, 0.055], [0.008, 0.053], [0.006, 0.048], [0.004, 0.0]], 48);
    b.rides("door mirror ~", glass.with(&Mesh::tube(&path(&[at(1.10, 0.950, 0.905), at(1.095, 0.965, 0.960), c - Vec3::Y * 0.040], 0.006), 0.0065, 12)).with(&blob(Vec3::new(0.016, 0.008, 0.034)).moved(at(1.10, 0.948, 0.912))), Finish::Chrome, 0.7, "door ~");
    b.stage = 7;
    let mut w = Mesh::default();
    for s in [1.0f32, -1.0] {
        let foot = at(0.775, 0.42 * s, 0.970);
        w.add(&turned(foot, Vec3::Y, &[[0.0, 0.014], [0.018, 0.012], [0.024, 0.0]], 20));
        let l: Vec<Vec3> = (0..=20).map(|i| { let k = i as f32 / 20.0; let (a, t) = (0.44 - 0.36 * k, 0.040 + 0.050 * k); screen(a, t) * Vec3::new(s, 1.0, 1.0) + Vec3::Z * 0.008 }).collect();
        w.add(&Mesh::tube(&l, 0.0040, 6)).add(&Mesh::tube(&path(&[foot + Vec3::Y * 0.018, l[10] + Vec3::new(0.0, 0.010, 0.012)], 0.02), 0.0032, 8));
    }
    b.rides("wipers", w, Finish::Steel, 0.9, "scuttle panel");
}

/// The windscreen: `a` from the middle, 0, round to the pillar, 1; `t` from its foot to its top.
fn screen(a: f32, t: f32) -> Vec3 {
    let foot = |k: usize| glide([&[[0.0, 0.790], [0.38, 0.808], [0.66, 0.872], [0.84, 1.010], [1.0, 1.262]], &[[0.0, 0.0], [0.38, 0.420], [0.66, 0.690], [0.84, 0.805], [1.0, 0.862]]][k], a);
    let head = |k: usize| glide([&[[0.0, 1.345], [0.38, 1.350], [0.66, 1.356], [0.84, 1.345], [1.0, 1.300]], &[[0.0, 0.0], [0.38, 0.300], [0.66, 0.500], [0.84, 0.605], [1.0, 0.668]]][k], a);
    let (h0, h1) = (0.962 - 0.012 * a * a, glide(&[[0.0, 1.374], [0.5, 1.366], [0.84, 1.336], [1.0, 1.296]], a));
    let (u, y) = (foot(0) + (head(0) - foot(0)) * t, foot(1) + (head(1) - foot(1)) * t);
    at(u - 0.030 * (t * PI).sin(), y + 0.010 * (t * PI).sin(), h0 + (h1 - h0) * t)
}

fn glass(b: &mut Bench) {
    b.stage = 7;
    let pane = Mesh::grid(70, 30, screen);
    b.sheet("windscreen", pane.both(), Finish::Glass, 6.0, 17.0, &laminated());
    let tube = metal(2.6e8, 4.2e8, 0.5);
    let top: Vec<Vec3> = (0..=60).map(|i| screen(i as f32 / 60.0, 1.0) + Vec3::Y * 0.006).collect();
    let foot: Vec<Vec3> = (0..=60).map(|i| screen(i as f32 / 60.0, 0.0) + Vec3::Y * 0.004).collect();
    let post: Vec<Vec3> = (0..=24).map(|i| screen(1.0, i as f32 / 24.0) + Vec3::new(0.002, 0.0, -0.004)).collect();
    b.sheet("screen header", Mesh::sweep(&top, &ellipse(0.017, 0.012, 18), true, false, |_| Vec3::Y, |_| 1.0).both(), Finish::Chrome, 1.6, 4.0, &tube);
    b.sheet("screen pillar ~", Mesh::sweep(&post, &ellipse(0.018, 0.013, 18), true, false, |_| Vec3::Z, |_| 1.0), Finish::Chrome, 2.4, 3.0, &tube);
    b.rides("screen foot moulding", Mesh::sweep(&foot, &ellipse(0.009, 0.010, 12), true, false, |_| Vec3::Y, |_| 1.0).both(), Finish::Chrome, 0.6, "scuttle panel");
    // padded edge over the header, where the roof latches
    b.rides("header pad", Mesh::sweep(&top[..47].iter().map(|p| *p + Vec3::new(0.0, -0.012, -0.022)).collect::<Vec<_>>(), &ellipse(0.020, 0.015, 14), true, false, |_| Vec3::Y, |_| 1.0).both(), Finish::Leather, 0.6, "screen header");
    let mut visors = Mesh::default();
    for s in [1.0f32, -1.0] {
        visors.add(&boxed(Vec3::ZERO, [0.165, 0.058, 0.008], 0.007).turned(Quat::from_rotation_x(-1.15)).moved(at(1.420, 0.330 * s, 1.350)));
    }
    b.rides("sun visors", visors, Finish::Leather, 0.8, "screen header");
    b.rides("mirror", boxed(at(1.375, 0.0, 1.285), [0.115, 0.030, 0.009], 0.008).with(&rod(at(1.365, 0.0, 1.295), at(1.350, 0.0, 1.362), 0.005)), Finish::Chrome, 0.4, "screen header");
    // the little window that turns, in its own bright frame
    b.stage = 6;
    let k = [[1.312f32, 0.952f32], [1.322, 1.288], [1.400, 1.292], [1.560, 0.952]].map(|q| at(q[0], 0.872 - 0.52 * (q[1] - 0.952), q[1]));
    b.sheet("vent glass ~", Mesh::grid(16, 16, |s, t| k[0].lerp(k[1], s).lerp(k[3].lerp(k[2], s), t)), Finish::Pane, 5.0, 1.2, &toughened());
    b.caged("vent frame ~", bead(&resample(&k, 160), 0.0065, 0.0065, true), Mesh::sweep(&resample(&k, 40), &ellipse(0.012, 0.012, 4), true, true, |_| Vec3::X, |_| 1.0), Finish::Chrome, 1.4, 1.4, &tube);
    // side windows are wound down into the doors and the wings behind them
    b.sheet("door glass ~", Mesh::grid(26, 40, |s, t| at(1.36 + 0.74 * t, 0.905 + 0.030 * (s * PI).sin(), 0.480 + 0.430 * s)), Finish::Pane, 5.0, 6.0, &toughened());
    b.sheet("quarter glass ~", Mesh::grid(22, 26, |s, t| at(2.24 + 0.42 * t, 0.890 + 0.020 * (s * PI).sin(), 0.560 + 0.340 * s)), Finish::Pane, 5.0, 3.0, &toughened());
}

/// Frame and body under the skin.
fn shell(b: &mut Bench) {
    let mild = metal(1.95e8, 3.3e8, 0.75);
    let hot = metal(2.45e8, 3.9e8, 0.60);
    b.stage = 0;
    // two rails that meet in the middle of the car like an X
    b.sheet("frame rail ~", beam(&[at(-0.66, 0.44, 0.405), at(-0.30, 0.44, 0.400), at(0.08, 0.44, 0.385), at(0.40, 0.42, 0.330), at(0.80, 0.30, 0.225), at(1.30, 0.135, 0.200), at(1.95, 0.135, 0.200), at(2.45, 0.32, 0.225), at(2.78, 0.46, 0.330), at(3.05, 0.485, 0.455), at(3.32, 0.485, 0.475), at(3.65, 0.485, 0.430), at(4.05, 0.485, 0.380), at(4.62, 0.485, 0.390)], 0.040, 0.062), Finish::Under, 3.4, 78.0, &hot);
    b.sheet("frame centre", boxed(at(1.62, 0.0, 0.200), [0.112, 0.058, 0.34], 0.012), Finish::Under, 3.4, 13.0, &hot);
    let cross = |u: f32, h: f32, y: f32| beam(&[at(u, -y, h), at(u, 0.0, h - 0.02), at(u, y, h)], 0.050, 0.040);
    b.sheet("front crossmember", beam(&[at(0.02, -0.44, 0.330), at(0.02, -0.25, 0.250), at(0.02, 0.0, 0.240), at(0.02, 0.25, 0.250), at(0.02, 0.44, 0.330)], 0.10, 0.045), Finish::Under, 3.2, 22.0, &hot);
    b.sheet("nose crossmember", cross(-0.60, 0.395, 0.44), Finish::Under, 2.2, 7.0, &hot);
    b.sheet("axle crossmember", cross(3.02, 0.470, 0.48), Finish::Under, 2.4, 9.0, &hot);
    b.sheet("tail crossmember", cross(4.52, 0.395, 0.48), Finish::Under, 2.2, 8.0, &hot);
    b.sheet("sill ~", beam(&[at(0.70, 0.878, 0.275), at(1.7, 0.880, 0.272), at(2.90, 0.876, 0.278)], 0.050, 0.062), Finish::Under, 1.8, 26.0, &hot);
    let hump = |u: f32| 0.19 - 0.05 * ease(0.8, 2.2, u);
    b.sheet("front floor", floor(0.68, 1.86, 0.835, 0.278, hump), Finish::Under, 1.0, 23.0, &mild);
    b.sheet("rear floor", floor(1.85, 2.72, 0.835, 0.278, hump).with(&Mesh::grid(10, 74, |s, t| at(2.72 + 0.05 * s, 0.76 * (2.0 * t - 1.0), 0.278 + 0.240 * s))).weld(6e-3), Finish::Under, 1.0, 20.0, &mild);
    b.sheet("boot floor", Mesh::grid(80, 62, |s, t| {
        let (u, y) = (2.76 + 1.96 * s, 0.70 * (2.0 * t - 1.0));
        let axle = 0.115 * ease(2.78, 2.98, u) * ease(3.75, 3.50, u);
        at(u, y, 0.500 + axle + 0.006 * ((y * 26.0).sin() * 3.0).clamp(-1.0, 1.0) * ease(0.0, 0.05, s) * ease(1.0, 0.95, s))
    }), Finish::Under, 0.9, 19.0, &mild);
    for (i, u) in [1.05f32, 1.62, 2.20].into_iter().enumerate() {
        b.sheet(&format!("floor crossmember {}", i + 1), cross_rib(u, 0.83, 0.05, 0.050, |y| 0.276 + hump(u) * ease(0.22, 0.12, y.abs())), Finish::Under, 1.4, 5.0, &hot);
    }
    b.stage = 1;
    b.sheet("bulkhead", wall(0.690, 0.830, 0.278, 0.905), Finish::Paint, 1.1, 16.0, &mild);
    b.sheet("scuttle box", beam(&[at(0.84, -0.80, 0.845), at(0.78, -0.4, 0.872), at(0.765, 0.0, 0.880), at(0.78, 0.4, 0.872), at(0.84, 0.80, 0.845)], 0.070, 0.040), Finish::Under, 1.2, 12.0, &mild);
    b.sheet("hinge post ~", post(&[at(0.840, 0.860, 0.29), at(0.840, 0.865, 0.60), at(0.850, 0.845, 0.86)], 0.046, 0.055), Finish::Under, 2.0, 11.0, &hot);
    b.sheet("screen post ~", post(&[at(0.86, 0.835, 0.840), at(1.06, 0.842, 0.870), at(1.255, 0.848, 0.905), at(1.275, 0.846, 0.952)], 0.017, 0.022), Finish::Paint, 3.0, 4.0, &hot);
    b.sheet("lock post ~", post(&[at(2.205, 0.868, 0.29), at(2.205, 0.866, 0.60), at(2.205, 0.848, 0.885)], 0.036, 0.040), Finish::Under, 2.0, 9.0, &hot);
    b.sheet("rear side frame ~", Mesh::grid(24, 34, |s, t| at(2.24 + 0.76 * t, 0.800 - 0.03 * t, 0.300 + 0.560 * s)), Finish::Under, 1.0, 7.0, &mild);
    b.sheet("rear seat wall", wall(3.035, 0.690, 0.52, 0.900), Finish::Under, 0.9, 8.0, &mild);
    // the well the roof folds into
    b.sheet("roof well", Mesh::grid(30, 60, |s, t| at(3.05 + 0.42 * s, 0.700 * (2.0 * t - 1.0), 0.700 + 0.200 * ease(0.55, 1.0, s) - 0.02 * (t * PI).sin())), Finish::Under, 0.8, 8.0, &mild);
    b.sheet("rear wheelhouse ~", wheel_box(WHEELBASE, [0.675, 0.955], 0.430, [0.300, 0.745], 0.72), Finish::Under, 0.9, 9.0, &mild);
    b.sheet("apron ~", Mesh::grid(54, 26, |s, t| {
        let u = -0.58 + 1.26 * s;
        let (y, h) = if t < 0.7 { (0.570 + 0.03 * (t / 0.7), 0.40 + 0.43 * t / 0.7) } else { (0.600 + 0.180 * (t - 0.7) / 0.3, 0.830 + 0.040 * (t - 0.7) / 0.3) };
        at(u, y, h)
    }), Finish::Paint, 1.1, 10.0, &mild);
    let support = Mesh::grid(28, 80, |s, t| at(-0.605, -0.80 + 1.60 * t, 0.345 + 0.500 * s)).drop(|p| (p.x.abs() - 0.36).max(band(0.395, 0.80, p.y)));
    b.sheet("radiator support", support.hem(0.004, 0.030, |p| p.x.abs() < 0.79), Finish::Paint, 1.4, 11.0, &mild);
    b.sheet("lower back", Mesh::grid(14, 70, |s, t| at(4.690 - 0.02 * (2.0 * t - 1.0).powi(2), 0.70 * (2.0 * t - 1.0), 0.735 - 0.240 * s)), Finish::Paint, 1.0, 5.0, &mild);
    b.stage = 8;
    b.sheet("front bumper bracket ~", beam(&[at(-0.752, 0.44, 0.350), at(-0.70, 0.44, 0.372), at(-0.58, 0.44, 0.400)], 0.010, 0.040), Finish::Under, 5.0, 3.5, &hot);
    b.stage = 6;
    b.sheet("rear bumper bracket ~", beam(&[at(4.52, 0.485, 0.395), at(4.66, 0.485, 0.405), at(4.785, 0.485, 0.418)], 0.010, 0.030), Finish::Under, 5.0, 3.5, &hot);
}

/// Everything that turns, burns or steers.
fn works(b: &mut Bench) {
    b.stage = 4;
    vee_eight(b, at(0.10, 0.0, -0.030));
    b.lump("gearbox", turned(at(0.43, 0.0, 0.40), -Vec3::Z, &[[0.0, 0.0], [0.0, 0.195], [0.10, 0.185], [0.20, 0.135], [0.50, 0.110], [0.55, 0.075], [0.80, 0.055], [0.80, 0.0]], 36).with(&boxed(at(0.76, 0.0, 0.285), [0.130, 0.035, 0.17], 0.015)), Finish::Alloy, 105.0, "engine");
    radiator(b, at(-0.545, 0.0, 0.590), [0.400, 0.215], 24.0);
    b.rides("radiator hoses", Mesh::tube(&path(&[at(-0.52, 0.24, 0.79), at(-0.40, 0.20, 0.76), at(-0.20, 0.08, 0.67)], 0.01), 0.022, 16).with(&Mesh::tube(&path(&[at(-0.52, -0.30, 0.42), at(-0.38, -0.24, 0.40), at(-0.24, -0.10, 0.44)], 0.01), 0.024, 16)), Finish::Rubber, 3.0, "radiator");
    battery(b, at(-0.36, -0.46, 0.660), 27.0);
    servo(b, at(0.685, 0.42, 0.680), 0.125);
    b.lump("heater box", boxed(at(0.635, -0.36, 0.66), [0.24, 0.125, 0.050], 0.02).with(&turned(at(0.60, -0.44, 0.62), Vec3::Z, &[[0.0, 0.0], [0.0, 0.095], [0.10, 0.09], [0.11, 0.0]], 32)), Finish::Black, 18.0, "heater box");
    b.stage = 3;
    arms(b, TYRE.hub, TRACK, [0.50, 0.34], [0.520, 0.270], false);
    b.rides("anti-roll bar", Mesh::tube(&path(&[at(-0.04, -0.60, 0.235), at(-0.26, -0.50, 0.290), at(-0.30, -0.35, 0.300), at(-0.30, 0.35, 0.300), at(-0.26, 0.50, 0.290), at(-0.04, 0.60, 0.235)], 0.015), 0.011, 12), Finish::Black, 6.0, "nose crossmember");
    steering_gear(b, 0.16, 0.345, 0.420, TYRE.hub, TRACK);
    Live { name: "rear", u: WHEELBASE, hub: TYRE.hub, track: TRACK, gear: 0.0, drives: true, steers: false, discs: false, sprung: Sprung::Coils { y: 0.485, top: 0.610 }, kg: 92.0, portal: 0.0 }.fit(b);
    // two arms below, a wishbone above
    let hub = at(WHEELBASE, 0.0, TYRE.hub);
    b.lump("trailing arm ~", rod(at(2.62, 0.44, 0.250), hub + Vec3::new(0.52, -0.075, 0.02), 0.020), Finish::Black, 5.0, "rear axle");
    b.inner("upper wishbone", rod(at(2.90, 0.30, 0.440), hub + Vec3::new(0.0, 0.125, 0.0), 0.016).with(&rod(at(2.90, -0.30, 0.440), hub + Vec3::new(0.0, 0.125, 0.0), 0.016)), Finish::Black, 6.0, "rear axle");
    b.inner("propeller shaft", rod(at(1.24, 0.0, 0.390), at(3.05, 0.0, 0.352), 0.040), Finish::Under, 16.0, "rear axle");
    for (n, s) in [("left", 1.0f32), ("right", -1.0)] {
        exhaust(b, n, &[at(0.50, 0.17 * s, 0.38), at(0.68, 0.21 * s, 0.24), at(1.00, 0.40 * s, 0.175), at(1.50, 0.44 * s, 0.170), at(2.24, 0.44 * s, 0.170), at(2.60, 0.56 * s, 0.220), at(2.90, 0.40 * s, 0.500), at(3.30, 0.38 * s, 0.530), at(3.62, 0.40 * s, 0.440), at(4.00, 0.62 * s, 0.300), at(4.70, 0.64 * s, 0.290)], [1.45, 2.22], [0.092, 0.046]);
    }
    b.stage = 4;
    b.lump("fuel tank", boxed(at(4.08, 0.0, 0.415), [0.40, 0.060, 0.30], 0.03).with(&Mesh::tube(&path(&[at(4.35, 0.10, 0.44), at(4.55, 0.05, 0.50), at(4.70, 0.0, 0.56)], 0.015), 0.024, 16)), Finish::Black, 78.0, "fuel tank");
    // wheels: steel, whitewalls, and a finned cover
    let (rim, _) = steel_wheel(0.196, 0.088, 10, [0.012, 0.010], 5);
    let line = crate::shape::Curve::new(&[[0.092, 0.2080], [0.096, 0.2040], [0.091, 0.1975], [0.084, 0.1890], [0.083, 0.1800], [0.086, 0.1500], [0.083, 0.1150], [0.081, 0.1080], [0.090, 0.1020], [0.104, 0.0880], [0.108, 0.0600], [0.106, 0.0560], [0.112, 0.0480], [0.116, 0.0200], [0.1165, 0.0002]]);
    let cover = Mesh::grid(96, 480, |a, t| {
        let [x, r] = line.at(line.len() * a);
        // blades raised round the middle ring, each leaning like a turbine's
        let k = (t * 40.0).fract();
        let x = x + 0.0095 * k * ease(1.0, 0.93, k) * ease(0.113, 0.123, r) * ease(0.186, 0.176, r);
        let (s, c) = (t * TAU).sin_cos();
        Vec3::new(x, r * c, r * s)
    });
    b.stage = 9;
    wheels(b, TYRE, WHEELBASE, [TRACK, TRACK], ["front ~ corner", "rear axle"], (&rim, Finish::Paint, 12.0), (&cover, Finish::Chrome, 1.4), Some([0.228, 0.283]), 15.5);
    b.stage = 5;
    b.lump("spare wheel", TYRE.mesh().with(&rim).turned(Quat::from_rotation_z(PI * 0.5)).moved(at(3.92, -0.28, 0.640)), Finish::Tyre, 27.0, "spare wheel");
}

/// Seats, dash, lining and the folded roof.
fn inside(b: &mut Bench) {
    let mild = metal(1.9e8, 3.2e8, 0.6);
    b.stage = 5;
    for (n, u, h, tall, wide, kg) in [("front seat", 1.70f32, 0.540f32, 0.46f32, 0.735f32, 26.0f32), ("rear seat", 2.66, 0.560, 0.40, 0.660, 17.0)] {
        let (c, k) = bench_seat(u, h, 0.53, tall, wide);
        b.lump(&format!("{n} cushion"), c, Finish::Leather, kg, n);
        b.lump(&format!("{n} back"), k, Finish::Leather, kg, n);
        // bright shield at each end of the bench
        b.rides(&format!("{n} side shield ~"), boxed(at(u + 0.02, wide + 0.004, h - 0.085), [0.004, 0.050, 0.240], 0.003), Finish::Chrome, 0.4, &format!("{n} cushion"));
    }
    let hump = |u: f32| 0.19 - 0.05 * ease(0.8, 2.2, u);
    let lie = |a: f32, z: f32| Mesh::grid(60, 66, move |s, t| {
        let (u, y) = (a + (z - a) * s, 0.82 * (2.0 * t - 1.0));
        at(u, y, 0.294 + hump(u) * ease(0.235, 0.125, y.abs()))
    });
    b.rides("front carpet", lie(0.72, 1.85), Finish::Carpet, 18.0, "front floor");
    b.rides("rear carpet", lie(1.86, 2.70), Finish::Carpet, 14.0, "rear floor");
    b.rides("boot mat", Mesh::grid(40, 40, |s, t| at(3.78 + 0.88 * s, 0.66 * (2.0 * t - 1.0), 0.512)), Finish::Carpet, 6.0, "boot floor");
    b.stage = 6;
    casing(b, "door casing", "door ~", 0.845, [0.95, 2.11], [0.315, 0.915], 8.0);
    b.stage = 5;
    b.sheet("rear side casing ~", Mesh::grid(44, 60, |s, t| {
        let rest = 0.055 * ease(0.50, 0.55, s) * ease(0.70, 0.64, s) * ease(0.15, 0.25, t);
        at(2.17 + 0.80 * t, 0.785 - 0.05 * t - rest, 0.310 + 0.590 * s)
    }), Finish::Leather, 1.2, 6.0, &mild);
    // dash: a padded brow over a bright band, falling away to the knees
    let dash = crate::shape::Curve::new(&[[0.820, 0.935], [0.900, 0.957], [1.020, 0.962], [1.075, 0.945], [1.085, 0.920], [1.060, 0.900], [1.030, 0.888], [1.022, 0.800], [1.030, 0.776], [1.050, 0.760], [1.045, 0.730], [0.980, 0.690], [0.90, 0.675]]);
    let sweep = |y: f32| 0.075 * (y / 0.8f32).abs().powf(2.4);
    b.sheet("dash", Mesh::grid(60, 110, |s, t| {
        let [u, h] = dash.at(dash.len() * s);
        let y = 0.800 * (2.0 * t - 1.0);
        at(u + sweep(y), y, h - 0.020 * (y / 0.8).powi(2))
    }), Finish::Leather, 1.0, 22.0, &mild);
    let on = |y: f32, h: f32, d: f32| at(1.024 + sweep(y) + d, y, h - 0.020 * (y / 0.8).powi(2));
    let brush = Mesh::grid(8, 70, |s, t| on(0.10 - 0.80 * t, 0.810 + 0.066 * s, 0.004));
    b.rides("dash band", brush, Finish::Alloy, 0.9, "dash");
    let mut bright = Mesh::default();
    let mut black = Mesh::default();
    let mut marks = Mesh::default();
    // a wide speed strip in a hooded frame, a round clock at either side, a row of knobs
    let frame = [[0.205f32, 0.812f32], [0.615, 0.812], [0.640, 0.845], [0.590, 0.884], [0.230, 0.884], [0.180, 0.845]].map(|q| on(q[0], q[1], 0.010));
    bright.add(&Mesh::sweep(&resample(&frame, 220), &ellipse(0.0050, 0.0050, 10), true, true, |_| Vec3::Z, |_| 1.0));
    black.add(&Mesh::grid(6, 40, |s, t| on(0.205 + 0.41 * t, 0.814 + 0.068 * s, 0.005)));
    for i in 0..=48 {
        let y = 0.570 - 0.320 * i as f32 / 48.0;
        let long = if i % 4 == 0 { 0.013 } else { 0.006 };
        marks.add(&rod(on(y, 0.862, 0.0065), on(y, 0.862 - long, 0.0065), 0.0008));
        if i % 8 == 4 {
            marks.add(&boxed(on(y, 0.838, 0.0065), [0.0045, 0.0065, 0.0004], 0.0003));
        }
    }
    marks.add(&rod(on(0.450, 0.868, 0.0072), on(0.450, 0.826, 0.0072), 0.0013));
    for y in [0.700f32, 0.140] {
        let c = on(y, 0.845, 0.004);
        bright.add(&turned(c, Vec3::NEG_Z, &[[0.0, 0.041], [0.012, 0.041], [0.015, 0.038], [0.012, 0.033]], 44));
        black.add(&turned(c, Vec3::NEG_Z, &[[0.005, 0.034], [0.005, 0.0]], 40));
        for i in 0..12 {
            let (s, k) = (i as f32 / 12.0 * TAU).sin_cos();
            marks.add(&rod(c + Vec3::new(0.030 * s, 0.030 * k, -0.0062), c + Vec3::new(0.025 * s, 0.025 * k, -0.0062), 0.0008));
        }
        marks.add(&rod(c - Vec3::Z * 0.007, c + Vec3::new(0.012, 0.016, -0.007), 0.0010)).add(&rod(c - Vec3::Z * 0.007, c + Vec3::new(-0.024, 0.008, -0.007), 0.0008));
    }
    for y in [0.690f32, 0.640, 0.120, 0.070, -0.02, -0.07] {
        let c = on(y, 0.782, 0.010);
        bright.add(&turned(c, Vec3::NEG_Z, &[[0.0, 0.007], [0.012, 0.007], [0.014, 0.013], [0.024, 0.014], [0.028, 0.010], [0.029, 0.0]], 24));
    }
    for i in 0..9 {
        bright.add(&boxed(on(-0.16, 0.817 + 0.0065 * i as f32, 0.008), [0.105, 0.0011, 0.003], 0.001));
    }
    for h in [0.808f32, 0.880] {
        let l: Vec<Vec3> = (0..=60).map(|i| on(0.10 - 0.80 * i as f32 / 60.0, h, 0.005)).collect();
        bright.add(&bead(&l, 0.003, 0.003, false));
    }
    b.rides("dash bright work", bright, Finish::Chrome, 2.2, "dash");
    b.rides("dials", black, Finish::Dial, 0.9, "dash");
    b.rides("dial marks", marks, Finish::White, 0.1, "dash");
    let axis = Vec3::new(0.0, 0.42, -0.90).normalize();
    steering(b, at(1.330, 0.400, 0.880), axis, at(0.70, 0.400, 0.580), at(0.22, 0.350, 0.440));
    b.rides("gear lever", rod(at(1.255, 0.430, 0.850), at(1.300, 0.250, 0.935), 0.0055).with(&blob(Vec3::splat(0.012)).moved(at(1.300, 0.250, 0.935))), Finish::Chrome, 0.4, "steering column");
    pedals(b, 0.850, 0.420, &[[0.36, 0.085], [0.17, 0.030]], "bulkhead");
    // the roof, folded and buttoned under its cover
    let cover = Mesh::grid(60, 150, |s, t| {
        let q = 2.0 * t - 1.0;
        let y = 0.775 * q.signum() * q.abs().powf(0.9);
        let e = (1.0 - (2.0 * s - 1.0).abs().powi(4)).max(0.0).powf(0.45) * (1.0 - q.abs().powi(14)).max(0.0).powf(0.4);
        // drawn down between the snaps
        let puff = 0.006 * (s * 4.0 * PI).sin() * (q * 9.0).cos();
        at(3.000 + 0.440 * s - 0.05 * q * q * s, y, 0.915 + (0.115 + puff) * e)
    });
    b.stage = 7;
    b.lump("roof cover", cover, Finish::Leather, 12.0, "folded roof");
    let mut bows = Mesh::default();
    for i in 0..4 {
        let u = 3.10 + 0.08 * i as f32;
        bows.add(&Mesh::tube(&path(&[at(u, -0.68, 0.84), at(u, -0.60, 0.90), at(u, 0.0, 0.915), at(u, 0.60, 0.90), at(u, 0.68, 0.84)], 0.03), 0.010, 10));
    }
    b.inner("roof bows", bows, Finish::Steel, 16.0, "folded roof");
}

/// How it all holds together.
fn joints(b: &mut Bench) {
    for (x, y, reach, kn) in [
        ("front crossmember", "frame rail ~", 0.09, 16.0), ("nose crossmember", "frame rail ~", 0.08, 12.0), ("axle crossmember", "frame rail ~", 0.08, 14.0), ("tail crossmember", "frame rail ~", 0.08, 12.0), ("frame centre", "frame rail ~", 0.06, 18.0),
        ("sill ~", "front floor", 0.07, 9.0), ("sill ~", "rear floor", 0.07, 9.0), ("front floor", "rear floor", 0.03, 7.0), ("front floor", "bulkhead", 0.04, 8.0), ("boot floor", "rear floor", 0.06, 7.0),
        ("floor crossmember 1", "front floor", 0.02, 7.0), ("floor crossmember 2", "front floor", 0.02, 7.0), ("floor crossmember 3", "rear floor", 0.02, 7.0),
        ("rear seat wall", "boot floor", 0.10, 7.0), ("rear seat wall", "roof well", 0.05, 6.0), ("roof well", "tail panel", 0.09, 6.0), ("roof well", "quarter panel ~", 0.13, 6.0), ("scuttle box", "bulkhead", 0.07, 8.0), ("scuttle box", "scuttle panel", 0.08, 7.0),
        ("hinge post ~", "sill ~", 0.07, 11.0), ("hinge post ~", "bulkhead", 0.12, 9.0), ("hinge post ~", "scuttle box", 0.08, 10.0), ("screen post ~", "hinge post ~", 0.06, 11.0), ("screen post ~", "scuttle panel", 0.06, 8.0), ("screen pillar ~", "screen post ~", 0.05, 10.0), ("screen pillar ~", "screen header", 0.04, 10.0),
        ("lock post ~", "sill ~", 0.07, 11.0), ("lock post ~", "quarter panel ~", 0.11, 8.0), ("lock post ~", "rear side frame ~", 0.06, 8.0), ("rear side frame ~", "sill ~", 0.10, 8.0), ("rear side frame ~", "rear wheelhouse ~", 0.09, 7.0), ("rear side frame ~", "rear floor", 0.08, 7.0), ("rear side frame ~", "rear seat wall", 0.12, 7.0),
        ("quarter panel ~", "tail panel", 0.035, 7.0), ("quarter panel ~", "rear wheelhouse ~", 0.06, 7.0), ("lower back", "boot floor", 0.07, 7.0), ("lower back", "quarter panel ~", 0.14, 7.0), ("rear wheelhouse ~", "boot floor", 0.08, 7.0),
        ("apron ~", "bulkhead", 0.05, 7.0), ("radiator support", "apron ~", 0.07, 7.0), ("hood frame", "hood", 0.03, 4.0), ("boot lid frame", "boot lid", 0.03, 4.0),
        ("nose panel", "grille backing", 0.08, 4.0), ("grille", "grille backing", 0.085, 2.5), ("grille bar", "grille", 0.05, 3.0), ("brow bar ~", "lamp pod ~", 0.07, 3.0), ("lamp pod ~", "front wing ~", 0.06, 3.0), ("rear grille cap", "rear grille backing", 0.05, 4.0), ("rear grille backing", "lower back", 0.12, 5.0), ("rear grille backing", "rear bumper", 0.09, 4.0), ("rear bumper pod ~", "rear bumper", 0.09, 9.0), ("rear bumper pod ~", "quarter panel ~", 0.09, 6.0),
        ("windscreen", "screen header", 0.03, 2.0), ("windscreen", "screen pillar ~", 0.03, 2.0), ("windscreen", "scuttle panel", 0.05, 2.0), ("vent glass ~", "vent frame ~", 0.03, 1.5), ("vent frame ~", "door ~", 0.06, 4.0), ("door glass ~", "door ~", 0.08, 1.5), ("quarter glass ~", "quarter panel ~", 0.11, 1.5), ("rear side casing ~", "rear side frame ~", 0.06, 3.0),
    ] {
        b.weld(x, y, reach, 0.045, kn);
    }
    for (x, y, reach, pitch, kn) in [("front wing ~", "apron ~", 0.13, 0.15, 8.0), ("front wing ~", "scuttle panel", 0.05, 0.12, 7.0)] {
        b.weld(x, y, reach, pitch, kn);
    }
    b.bolt("front wing ~", "hinge post ~", at(0.85, 0.94, 0.75), 9.0);
    b.bolt("front wing ~", "hinge post ~", at(0.85, 0.94, 0.40), 9.0);
    b.bolt("front wing ~", "radiator support", at(-0.61, 0.85, 0.83), 9.0);
    b.bolt("radiator support", "grille backing", at(-0.64, 0.50, 0.68), 6.0);
    b.bolt("radiator support", "nose crossmember", at(-0.60, 0.38, 0.40), 12.0);
    b.bolt("apron ~", "frame rail ~", at(0.30, 0.52, 0.41), 9.0);
    b.bolt("apron ~", "frame rail ~", at(-0.45, 0.52, 0.41), 9.0);
    for d in [-0.03, 0.03] {
        b.bolt("front bumper bracket ~", "frame rail ~", at(-0.61, 0.44, 0.400 + d), 26.0);
        b.bolt("front bumper bracket ~", "front bumper", at(-0.768, 0.44, 0.350 + d), 20.0);
        b.bolt("rear bumper bracket ~", "frame rail ~", at(4.57, 0.485, 0.395 + d), 26.0);
        b.bolt("rear bumper bracket ~", "rear bumper", at(4.80, 0.485, 0.418 + d * 0.8), 20.0);
    }
    b.bolt("front bumper", "front wing ~", at(-0.42, 1.00, 0.55), 6.0);
    b.bolt("wheel skirt ~", "quarter panel ~", at(2.86, 0.99, 0.40), 3.0);
    b.bolt("wheel skirt ~", "quarter panel ~", at(3.82, 0.98, 0.40), 3.0);
    // body on its mounts
    for (u, y, kn, on) in [(0.90, 0.34, 24.0, "front floor"), (1.55, 0.16, 24.0, "front floor"), (2.45, 0.34, 24.0, "rear floor"), (3.05, 0.485, 24.0, "boot floor"), (4.40, 0.485, 22.0, "boot floor")] {
        b.bolt(on, "frame rail ~", at(u, y, if u > 3.0 { 0.47 } else { 0.27 }), kn);
    }
    // hood hinged at the screen, boot at the front of its lid
    for d in [0.0, 0.06] {
        b.bolt("hood frame", "scuttle box", at(0.66 + d, 0.62, 0.89), 10.0);
        b.bolt("boot lid frame", "tail panel", at(3.55 + d, 0.60, 0.94), 9.0);
    }
    b.bolt_once("hood frame", "radiator support", at(-0.62, 0.0, 0.84), 7.0);
    b.bolt_once("boot lid", "lower back", at(4.69, 0.0, 0.76), 7.0);
    for h in [0.44, 0.76] {
        b.bolt("door ~", "hinge post ~", at(0.915, 0.93, h), 22.0);
    }
    b.bolt("door ~", "lock post ~", at(2.150, 0.92, 0.74), 13.0);
    b.bolt("engine block", "front crossmember", at(0.08, 0.16, 0.31), 30.0);
    b.bolt_once("gearbox", "frame centre", at(1.28, 0.0, 0.30), 22.0);
    b.bolt("upper arm ~", "frame rail ~", at(-0.10, 0.47, 0.46), 26.0);
    b.bolt("upper arm ~", "frame rail ~", at(0.12, 0.47, 0.45), 26.0);
    b.bolt("lower arm ~", "front crossmember", at(-0.05, 0.35, 0.28), 30.0);
    b.bolt("lower arm ~", "front crossmember", at(0.09, 0.35, 0.28), 30.0);
    for u in [0.12, 0.20] {
        b.bolt_once("steering box", "frame rail left", at(u, 0.39, 0.40), 14.0);
    }
    b.bolt("radiator", "radiator support", at(-0.58, 0.38, 0.72), 6.0);
    b.bolt("radiator", "radiator support", at(-0.58, 0.38, 0.45), 6.0);
    for u in [-0.44, -0.28] {
        b.bolt_once("battery", "apron right", at(u, -0.56, 0.60), 4.0);
    }
    for y in [0.35, 0.49] {
        b.bolt_once("brake booster", "bulkhead", at(0.69, y, 0.68), 9.0);
    }
    b.bolt_once("heater box", "bulkhead", at(0.69, -0.22, 0.70), 6.0);
    b.bolt_once("heater box", "bulkhead", at(0.69, -0.50, 0.62), 6.0);
    b.bolt("trailing arm ~", "frame rail ~", at(2.62, 0.42, 0.265), 30.0);
    b.bolt("trailing arm ~", "frame rail ~", at(2.70, 0.44, 0.275), 30.0);
    for u in [3.90, 4.28] {
        b.bolt("fuel tank", "boot floor", at(u, 0.25, 0.49), 8.0);
    }
    b.bolt_once("spare wheel", "boot floor", at(3.92, -0.42, 0.53), 6.0);
    b.bolt_once("spare wheel", "boot floor", at(3.92, -0.14, 0.53), 6.0);
    b.bolt("silencer ~", "front floor", at(1.60, 0.44, 0.24), 3.0);
    b.bolt("silencer ~", "rear floor", at(2.10, 0.44, 0.24), 3.0);
    b.bolt("tail pipe ~", "frame rail ~", at(3.95, 0.56, 0.34), 2.0);
    b.bolt("exhaust pipe ~", "gearbox", at(0.52, 0.15, 0.36), 3.0);
    for y in [0.30, 0.66] {
        b.bolt("front seat cushion", "front floor", at(1.50, y, 0.32), 9.0);
        b.bolt("front seat cushion", "rear floor", at(1.90, y, 0.32), 9.0);
        b.bolt("rear seat cushion", "rear floor", at(2.45, y, 0.34), 7.0);
        b.bolt("rear seat back", "rear seat wall", at(3.03, y, 0.75), 6.0);
    }
    b.bolt("roof cover", "roof well", at(3.38, 0.50, 0.90), 6.0);
    b.bolt("roof cover", "roof well", at(3.38, 0.10, 0.90), 6.0);
    b.weld("dash", "scuttle box", 0.12, 0.16, 7.0);
    b.bolt("dash", "hinge post ~", at(0.92, 0.80, 0.80), 9.0);
    b.bolt_once("steering column", "dash", at(1.05, 0.40, 0.745), 8.0);
    b.bolt_once("steering column", "bulkhead", at(0.69, 0.40, 0.575), 6.0);
}

fn make() -> (Vec<Piece>, Vec<Fix>) {
    let mut b = Bench::default();
    shell(&mut b);
    works(&mut b);
    inside(&mut b);
    panels(&mut b);
    glass(&mut b);
    face(&mut b);
    stern(&mut b);
    trim(&mut b);
    joints(&mut b);
    b.done()
}
