// SPDX-License-Identifier: MPL-2.0
//! Organdy drawn a second time, every edge measured off seven photographs of the one car: a nose
//! bowed like a visor with six square lamps under it, bumpers cut into ribs, a lid of thirty
//! black tiles, glass from the roof to the sill. Inside, the comb of six-sided cells in a blue
//! dash, four silver chairs with a smooth six-sided middle, and a console the length of the cabin.

use crate::kit::{Bench, Car, Finish, Piece, Trim, Tyre, at, blob, boxed, laminated, rod, toughened, turned};
use crate::organdy::{self, comb, mill, wheel};
use crate::rig::Fix;
use crate::shape::{Curve, Mesh, ease, path};
use crate::wedge::{Cage, Drape, Legs, alloy, dials, glaze, grp, helm, hot, mild, plastic, poly, settle, shell_seat, silencer, square};
use crate::works::{bead, beam, rim_of};
use bevy_math::{Vec2, Vec3};
use std::f32::consts::{PI, TAU};

pub const CAR: Car = Car {
    name: "organdy-v2",
    trim: Trim { paint: [0.780, 0.775, 0.745], second: [0.150, 0.138, 0.118], metal: 0.0, seats: [0.360, 0.368, 0.372], carpet: [0.022, 0.034, 0.060] },
    make,
    ..organdy::CAR
};

const AXLE: f32 = 0.920;
const REAR: f32 = 3.540;
const TRACK: f32 = 1.440;
const TYRE: Tyre = Tyre { r: 0.3260, wide: 0.205, bead: 0.1900, hub: 0.317, blocks: false };

fn c(x: f32, y: f32, z: f32) -> Vec3 {
    at(x - AXLE, y, z)
}
fn r(p: Vec3) -> Vec3 {
    Vec3::new(AXLE - p.z, p.x.abs(), p.y)
}

const FROM: f32 = -0.045;
const TO: f32 = 4.425;

/// Middle, crease of the hood and edge of the roof, crest of the wing and top of the side glass,
/// shoulder, rubbing strip, top of the bright sill, lower edge.
const SKIN: Drape = Drape {
    lines: &[
        &[[FROM, 0.0, 0.596, 0.0], [0.12, 0.0, 0.652, 0.0], [0.33, 0.0, 0.706, 0.0], [0.60, 0.0, 0.748, 0.0], [0.90, 0.0, 0.774, 0.0], [1.15, 0.0, 0.784, 0.0], [1.330, 0.0, 0.788, 1.0], [1.64, 0.0, 0.906, 0.0], [1.91, 0.0, 0.997, 0.0], [2.17, 0.0, 1.081, 0.0], [2.31, 0.0, 1.115, 0.0], [2.45, 0.0, 1.133, 0.0], [2.65, 0.0, 1.140, 0.0], [2.90, 0.0, 1.140, 0.0], [3.12, 0.0, 1.132, 0.0], [3.35, 0.0, 1.104, 0.0], [3.60, 0.0, 1.050, 0.0], [3.95, 0.0, 0.944, 0.0], [4.30, 0.0, 0.832, 0.0], [TO, 0.0, 0.796, 0.0]],
        &[[FROM, 0.365, 0.601, 0.0], [0.12, 0.365, 0.654, 0.0], [0.33, 0.365, 0.710, 0.0], [0.60, 0.365, 0.754, 0.0], [0.90, 0.367, 0.779, 0.0], [1.15, 0.380, 0.788, 0.0], [1.26, 0.410, 0.788, 0.0], [1.42, 0.640, 0.783, 0.0], [1.530, 0.760, 0.777, 0.0], [1.610, 0.795, 0.772, 1.0], [1.80, 0.705, 0.876, 0.0], [2.00, 0.615, 0.984, 0.0], [2.20, 0.530, 1.072, 0.0], [2.31, 0.492, 1.102, 0.0], [2.45, 0.490, 1.119, 0.0], [2.70, 0.500, 1.124, 0.0], [3.00, 0.515, 1.114, 0.0], [3.27, 0.545, 1.082, 0.0], [3.60, 0.600, 1.027, 0.0], [3.95, 0.655, 0.911, 0.0], [4.30, 0.713, 0.798, 0.0], [TO, 0.734, 0.764, 0.0]],
        &[[FROM, 0.738, 0.598, 0.0], [0.12, 0.765, 0.644, 0.0], [0.33, 0.782, 0.694, 0.0], [0.60, 0.784, 0.727, 0.0], [0.90, 0.780, 0.738, 0.0], [1.20, 0.805, 0.735, 0.0], [1.42, 0.846, 0.706, 0.0], [1.665, 0.848, 0.668, 1.0], [1.90, 0.748, 0.858, 0.0], [2.10, 0.672, 0.960, 0.0], [2.30, 0.580, 1.056, 0.0], [2.39, 0.545, 1.083, 0.0], [2.70, 0.550, 1.084, 0.0], [3.00, 0.568, 1.070, 0.0], [3.20, 0.592, 1.045, 0.0], [3.30, 0.618, 1.020, 0.0], [3.60, 0.712, 0.946, 0.0], [3.95, 0.742, 0.874, 0.0], [4.30, 0.762, 0.800, 0.0], [TO, 0.770, 0.772, 0.0]],
        &[[FROM, 0.772, 0.570, 0.0], [0.12, 0.808, 0.602, 0.0], [0.33, 0.822, 0.640, 0.0], [0.60, 0.828, 0.668, 0.0], [0.90, 0.828, 0.676, 0.0], [1.20, 0.838, 0.672, 0.0], [1.45, 0.850, 0.655, 0.0], [1.70, 0.851, 0.645, 0.0], [1.90, 0.822, 0.722, 0.0], [2.10, 0.796, 0.778, 0.0], [2.35, 0.776, 0.826, 0.0], [2.65, 0.768, 0.846, 0.0], [3.00, 0.770, 0.850, 0.0], [3.25, 0.784, 0.856, 0.0], [3.60, 0.815, 0.862, 0.0], [3.95, 0.820, 0.846, 0.0], [4.20, 0.808, 0.822, 0.0], [TO, 0.796, 0.778, 0.0]],
        &[[FROM, 0.800, 0.522, 0.0], [0.15, 0.834, 0.553, 0.0], [0.35, 0.848, 0.582, 0.0], [0.65, 0.853, 0.604, 0.0], [0.95, 0.853, 0.611, 0.0], [1.30, 0.854, 0.613, 0.0], [1.70, 0.856, 0.615, 0.0], [2.30, 0.856, 0.618, 0.0], [2.90, 0.855, 0.622, 0.0], [3.40, 0.854, 0.630, 0.0], [3.90, 0.840, 0.638, 0.0], [TO, 0.812, 0.648, 0.0]],
        &[[FROM, 0.752, 0.404, 0.0], [0.20, 0.794, 0.391, 0.0], [0.54, 0.822, 0.374, 0.0], [1.30, 0.842, 0.360, 0.0], [1.80, 0.846, 0.357, 0.0], [2.40, 0.846, 0.362, 0.0], [3.00, 0.844, 0.372, 0.0], [3.70, 0.842, 0.394, 0.0], [3.92, 0.834, 0.414, 0.0], [4.10, 0.820, 0.436, 0.0], [4.26, 0.804, 0.448, 0.0], [TO, 0.788, 0.458, 0.0]],
        &[[FROM, 0.700, 0.372, 0.0], [0.38, 0.775, 0.338, 0.0], [0.56, 0.795, 0.292, 0.0], [1.30, 0.822, 0.256, 0.0], [2.20, 0.826, 0.260, 0.0], [3.14, 0.822, 0.273, 0.0], [3.90, 0.800, 0.321, 0.0], [4.20, 0.780, 0.352, 0.0], [TO, 0.752, 0.374, 0.0]],
    ],
    round: &[0.0, 0.026, 0.040, 0.060, 0.030, 0.008, 0.0],
    crown: &[-1.0, 0.004, 0.002, 0.004, 0.003, 0.004],
    cells: &[44, 30, 12, 20, 22, 12],
    from: FROM,
    to: TO,
    soft: 0.045,
    nose,
    tail,
    fade: [0.35, 0.30],
    brim: [0.006, 0.010],
};

/// The lip bows forward in the middle; below it the ends of the wings slope back.
fn nose(y: f32, z: f32) -> f32 {
    0.084 * (y / 0.74).abs().powf(2.2) + 0.40 * (0.600 - z).clamp(0.0, 0.25)
}
fn tail(y: f32, z: f32) -> f32 {
    0.040 * (y / 0.8).powi(2) + 0.092 * ease(0.670, 0.430, z)
}
fn edge(x: f32) -> Vec2 {
    SKIN.line(1, x.clamp(FROM, TO))
}
fn strip_z(x: f32) -> f32 {
    SKIN.line(4, x.clamp(FROM, TO)).y
}
/// Where the paint ends and the bright sill begins.
fn sill_z(x: f32) -> f32 {
    SKIN.line(5, x.clamp(FROM, TO)).y
}
fn top(x: f32, y: f32, up: f32) -> Vec3 {
    c(x, y, SKIN.top(x, y.abs()) + up)
}
fn side(x: f32, z: f32, out: f32) -> Vec3 {
    c(x, SKIN.side(x, z) + out, z)
}
fn face(y: f32, z: f32, out: f32) -> Vec3 {
    c(SKIN.end(y.abs(), z, false) - out, y, z)
}
fn stern(y: f32, z: f32, out: f32) -> Vec3 {
    c(SKIN.end(y.abs(), z, true) + out, y, z)
}

const GAP: f32 = 0.0022;

/// Foot of the windscreen, bent back at its corners.
fn foot(y: f32) -> f32 {
    1.318 + 0.290 * (y.abs() / 0.795).powf(2.6)
}
/// The hood lies between its two creases and carries the middle of the lip.
fn hood(p: Vec3) -> f32 {
    let q = r(p);
    if q.x > 1.4 || q.z < 0.575 { return 1.0; }
    (q.y - edge(q.x).x.min(0.385) - 0.004).max(q.x - 1.262)
}
fn screen(p: Vec3) -> f32 {
    let q = r(p);
    if q.z < 0.70 || q.x > 2.4 { return 1.0; }
    ((foot(q.y) + 0.020 - q.x) * 0.8).max(q.x - 2.292).max(q.y - edge(q.x).x + 0.024)
}
fn roof_glass(p: Vec3) -> f32 {
    let q = r(p);
    if q.z < 1.0 { return 1.0; }
    square(Vec2::new(q.x, q.y), [2.402, -0.408], [3.262, 0.408], 0.030)
}
/// The door hinges in the roof and takes everything with it down to the sill.
fn door(p: Vec3) -> f32 {
    let q = r(p);
    if q.y < 0.40 { return 1.0; }
    let flank = poly(Vec2::new(q.x, q.z), &[[1.412, 0.606], [1.445, 0.546], [1.510, 0.470], [1.620, sill_z(1.62) + 0.004], [2.910, sill_z(2.91) + 0.004], [3.005, 0.454], [3.107, 0.547], [3.176, 0.620], [3.258, 0.775], [3.291, 0.857], [3.306, 0.947], [3.308, 1.30], [2.352, 1.30], [2.345, 1.098], [2.200, 1.052], [2.000, 0.962], [1.800, 0.855], [1.640, 0.752], [1.560, 0.720]], 0.010);
    flank.max(0.452 - q.y).max(if q.y < edge(q.x).x { 2.352 - q.x } else { -1.0 })
}
fn window(p: Vec3) -> f32 {
    let q = r(p);
    if q.y < 0.45 { return 1.0; }
    poly(Vec2::new(q.x, q.z), &[[1.684, 0.658], [1.900, 0.840], [2.100, 0.942], [2.300, 1.038], [2.395, 1.066], [2.700, 1.068], [3.000, 1.053], [3.200, 1.028], [3.258, 1.012], [3.244, 0.930], [3.214, 0.855], [3.170, 0.775], [3.098, 0.658]], 0.012)
}
fn low_window(p: Vec3) -> f32 {
    let q = r(p);
    if q.y < 0.45 { return 1.0; }
    poly(Vec2::new(q.x, q.z), &[[1.550, 0.590], [1.606, 0.522], [1.656, 0.464], [1.705, 0.432], [1.755, 0.424], [2.804, 0.432], [2.860, 0.441], [2.930, 0.483], [3.006, 0.542], [3.066, 0.594]], 0.008)
}
fn deck(p: Vec3) -> f32 {
    let q = r(p);
    if q.z < 0.70 || q.x < 3.0 { return 1.0; }
    square(Vec2::new(q.x, q.y / edge(q.x).x * 0.66), [3.600, -0.660], [4.302, 0.660], 0.010)
}
fn arch(p: Vec3) -> f32 {
    let q = r(p);
    if q.y < 0.70 { return 1.0; }
    let u = Vec2::new(q.x, q.z);
    poly(u, &[[0.556, 0.10], [0.558, 0.291], [0.572, 0.401], [0.588, 0.487], [0.624, 0.559], [0.658, 0.603], [0.697, 0.641], [0.770, 0.680], [0.850, 0.701], [0.926, 0.707], [1.010, 0.700], [1.088, 0.666], [1.162, 0.612], [1.236, 0.536], [1.286, 0.442], [1.309, 0.340], [1.311, 0.10]], 0.020)
        .min(poly(u, &[[3.126, 0.10], [3.130, 0.366], [3.158, 0.449], [3.196, 0.523], [3.240, 0.558], [3.311, 0.573], [3.514, 0.584], [3.744, 0.577], [3.815, 0.550], [3.868, 0.489], [3.908, 0.405], [3.912, 0.10]], 0.020))
}
fn mouth(p: Vec3) -> f32 {
    let q = r(p);
    if q.x > 0.35 { return 1.0; }
    poly(Vec2::new(q.y, q.z), &[[-0.75, 0.30], [0.735, 0.30], [0.738, 0.404], [0.764, 0.520], [0.742, 0.588], [0.40, 0.588], [-0.75, 0.588]], 0.003)
}
fn rump(p: Vec3) -> f32 {
    let q = r(p);
    if q.x < 4.25 { return 1.0; }
    poly(Vec2::new(q.y, q.z), &[[-0.75, 0.30], [0.728, 0.30], [0.748, 0.458], [0.776, 0.640], [0.768, 0.728], [0.740, 0.746], [-0.75, 0.746]], 0.006)
}
fn intake(p: Vec3) -> f32 {
    let q = r(p);
    if q.y < 0.70 { return 1.0; }
    poly(Vec2::new(q.x, q.z), &[[0.273, 0.488], [0.511, 0.507], [0.497, 0.430], [0.298, 0.435]], 0.010)
}

/// Between the two creases the hood lies lower, more so toward the glass.
fn sunk(p: Vec3) -> Vec3 {
    let q = r(p);
    if q.x > 1.35 || q.z < 0.590 || q.y > 0.44 { return p; }
    let line = edge(q.x).x.min(0.385);
    p - Vec3::Y * 0.0150 * ease(0.12, 1.05, q.x) * ease(1.335, 1.270, q.x) * ease(line + 0.001, line - 0.010, q.y)
}

/// A black collar behind the edge of each wheel opening.
fn collar(b: &mut Bench, n: &str, k: &[[f32; 2]], on: &str) {
    let line = path(&k.iter().map(|p| Vec3::new(p[0], p[1], 0.0)).collect::<Vec<_>>(), 0.012);
    let m = line.len() - 1;
    b.rides(n, Mesh::grid(m, 8, |s, t| { let p = line[(s * m as f32).round() as usize]; let q = side(p.x, p.y, -0.006); q - Vec3::X * 0.130 * t }), Finish::Black, 0.5, on);
}

fn panels(b: &mut Bench) {
    let mild = mild();
    let fold = |m: Mesh, q: f32, d: f32| m.hem(q, d, |p| p.x.abs() > 1e-4);
    let skin = SKIN.half(0.0100, c).map(sunk);
    let seam = [1.345f32, 3.487];
    let cutq = |p: Vec3| seam.iter().all(|s| (r(p).x - s).abs() > 1e-4) && p.x.abs() > 1e-4;
    let whole = skin.drop(|p| hood(p).min(screen(p)).min(roof_glass(p)).min(door(p)).min(deck(p)).min(mouth(p)).min(rump(p)).min(intake(p)) - GAP).drop(arch);
    let upper = whole.keep(|p| sill_z(r(p).x) - r(p).z);
    let lower = whole.keep(|p| r(p).z - sill_z(r(p).x) + 0.003);
    b.stage = 3;
    b.sheet("front body", upper.keep(|p| r(p).x - seam[0]).hem(0.002, 0.014, cutq).both(), Finish::Paint, 0.9, 13.0, &mild);
    b.sheet("middle body", upper.keep(|p| (seam[0] - r(p).x).max(r(p).x - seam[1])).hem(0.002, 0.014, cutq).both(), Finish::Paint, 0.9, 15.0, &mild);
    b.sheet("rear body", upper.keep(|p| seam[1] - r(p).x).hem(0.002, 0.014, cutq).both(), Finish::Paint, 0.9, 25.0, &mild);
    b.sheet("sill panel ~", fold(lower.keep(|p| (0.92 - r(p).x).max(r(p).x - 3.54)).keep(|p| 0.5 - r(p).y), 0.002, 0.012), Finish::Second, 0.9, 5.0, &mild);
    b.sheet("front pan", fold(lower.keep(|p| r(p).x - 0.92), 0.002, 0.012).both(), Finish::Second, 0.9, 4.0, &mild);
    b.sheet("rear pan", fold(lower.keep(|p| 3.54 - r(p).x), 0.002, 0.012).both(), Finish::Second, 0.9, 4.0, &mild);
    collar(b, "front arch liner ~", &[[0.560, 0.330], [0.572, 0.401], [0.588, 0.487], [0.624, 0.559], [0.697, 0.641], [0.770, 0.680], [0.850, 0.701], [0.926, 0.707], [1.010, 0.700], [1.088, 0.666], [1.162, 0.612], [1.236, 0.536], [1.286, 0.442], [1.309, 0.345], [1.311, 0.262]], "front body");
    collar(b, "rear arch liner ~", &[[3.126, 0.276], [3.130, 0.366], [3.158, 0.449], [3.196, 0.523], [3.240, 0.558], [3.311, 0.573], [3.514, 0.584], [3.744, 0.577], [3.815, 0.550], [3.868, 0.489], [3.908, 0.405], [3.910, 0.330]], "rear body");
    // the seam behind the doors, over the roof and down to the strip
    let over: Vec<Vec3> = (-40..=40).map(|i| { let y = 0.560 * i as f32 / 40.0; top(3.487, y, -0.0002) }).collect();
    b.rides("roof seam", bead(&over, 0.0014, 0.0010, false), Finish::Black, 0.05, "middle body");
    b.rides("quarter seam ~", bead(&path(&[side(3.487, 1.000, -0.0004), side(3.484, 0.930, -0.0004), side(3.484, 0.860, -0.0004), side(3.494, 0.780, -0.0004), side(3.520, 0.640, -0.0004)], 0.02), 0.0014, 0.0010, false), Finish::Black, 0.05, "rear body");
    b.rides("roof vent ~", Mesh::grid(8, 8, |s, t| top(3.402 + 0.037 * s, 0.226 + 0.094 * t, 0.0010)), Finish::Black, 0.1, "middle body");
    // a black rubbing strip along each side, broken by the front wheel
    let run = |from: f32, to: f32| {
        let n = ((to - from) / 0.025) as usize;
        let k = |i: usize| from + (to - from) * i as f32 / n as f32;
        Mesh::sweep(&(0..=n).map(|i| side(k(i), strip_z(k(i)), 0.0010)).collect::<Vec<_>>(), &crate::kit::ellipse(0.0085, 0.0065, 14), true, false, |_| Vec3::X, |t| { let e = (t.min(1.0 - t) * n as f32 * 0.5).min(1.0); 0.35 + 0.65 * (1.0 - (1.0 - e) * (1.0 - e)).sqrt() })
    };
    b.rides("rubbing strip front ~", run(0.105, 0.648).with(&run(1.172, 1.400)), Finish::Rubber, 0.2, "front body");
    b.rides("rubbing strip rear ~", run(3.185, 4.345), Finish::Rubber, 0.2, "rear body");
    b.rides("wing vent ~", (0..3).fold(Mesh::default(), |m, i| m.with(&bead(&[1.290f32, 1.330, 1.372].map(|x| side(x, 0.5765 - 0.0075 * i as f32, 0.0004)), 0.0026, 0.0014, false))), Finish::Black, 0.05, "front body");
    b.stage = 5;
    glaze(b, "windscreen", skin.keep(screen).both(), "middle body", 6.0, 15.0, 0.011, &laminated());
    glaze(b, "roof glass", skin.keep(roof_glass).both(), "middle body", 5.0, 12.0, 0.013, &toughened());
    let pane = |s: f32, t: f32| c(3.262 + 0.055 * s, (2.0 * t - 1.0) * (0.560 - 0.03 * s), 0.775 + 0.275 * s);
    b.sheet("rear window", Mesh::grid(14, 40, pane), Finish::Pane, 4.0, 4.0, &toughened());
    b.stage = 6;
    let leaf = skin.keep(|p| door(p) + GAP).drop(|p| window(p).min(low_window(p)));
    b.sheet("door ~", fold(leaf, 0.002, 0.020), Finish::Paint, 1.0, 13.0, &alloy());
    glaze(b, "door glass ~", skin.keep(window), "door ~", 4.0, 9.0, 0.008, &toughened());
    glaze(b, "lower door glass ~", skin.keep(low_window), "door ~", 4.0, 4.0, 0.007, &toughened());
    for (n, f) in [("door glass trim ~", window as fn(Vec3) -> f32), ("lower door glass trim ~", low_window)] {
        b.rides(n, bead(&rim_of(&skin.keep(|p| f(p) - 0.010), 260), 0.0042, 0.0035, true), Finish::Chrome, 0.3, "door ~");
    }
    b.rides("quarter window bar ~", bead(&(0..=20).map(|i| { let t = i as f32 / 20.0; side(1.890 + 0.275 * t, 0.660 + 0.300 * t, 0.001) }).collect::<Vec<_>>(), 0.0052, 0.0040, false), Finish::Chrome, 0.3, "door glass ~");
    b.rides("rubbing strip door ~", run(1.428, 3.158), Finish::Rubber, 0.2, "door ~");
    b.rides("door handle ~", Mesh::grid(30, 6, |s, t| side(2.290 + 0.190 * s, strip_z(2.38) + 0.007 + 0.013 * t, 0.0035 * (1.0 - (2.0 * s - 1.0).powi(10)))), Finish::Chrome, 0.3, "door ~");
    let flank = |x: f32, z: f32, deep: f32| c(x, SKIN.side(x, z) - deep, z);
    b.rides("door inner rail ~", Mesh::grid(70, 24, |s, t| { let (x, a) = (1.640 + 1.440 * s, TAU * t); let k = 0.030 * (a.sin().abs().powf(0.6)) * a.sin().signum(); flank(x, 0.622 + k, 0.030 - 0.018 * a.cos()) }), Finish::Leather, 1.2, "door ~");
    b.rides("door frame lining ~", fold(skin.keep(|p| door(p) + 0.012).drop(|p| window(p).min(low_window(p)) - 0.004), 0.002, 0.006).offset(-0.0170), Finish::Leather, 1.4, "door ~");
    b.rides("door catch ~", { let o = flank(1.900, 0.632, 0.052); boxed(o, [0.006, 0.026, 0.050], 0.005).with(&turned(o, -Vec3::X, &[[0.0, 0.018], [0.008, 0.018], [0.010, 0.014], [0.010, 0.0]], 32)).with(&rod(o - Vec3::X * 0.010, o + Vec3::new(-0.012, 0.004, -0.045), 0.0045)) }, Finish::Steel, 0.4, "door ~");
    b.stage = 8;
    b.sheet("hood", fold(skin.keep(|p| hood(p) + GAP).drop(|p| mouth(p) - 0.001), 0.002, 0.016).both(), Finish::Paint, 1.1, 12.0, &alloy());
    b.sheet("hood frame", skin.keep(|p| hood(p) + 0.030).offset(-0.018).keep(|p| {
        let q = r(p);
        (-(hood(p) + 0.085)).min((q.y - 0.30 * ((q.x - 0.68) / 0.55).abs()).abs() - 0.030).max(0.050 - q.x)
    }).hem(0.004, 0.006, |p| p.x.abs() > 1e-4).both(), Finish::Under, 0.9, 4.0, &alloy());
    b.rides("cowl vent", Mesh::grid(60, 6, |s, t| { let y = (2.0 * s - 1.0) * 0.560; top(foot(y) - 0.040 + 0.030 * t, y, 0.0007) }), Finish::Black, 0.2, "middle body");
    tiles(b, &skin);
    // two wipers that meet in the middle of the screen's foot
    let wiper = |base: f32, from: f32, to: f32, up: f32| {
        let on = |t: f32, h: f32| { let y = from + (to - from) * t; top(foot(y) + 0.045, y, h) };
        let o = top(foot(base) - 0.022, base, 0.0);
        rod(o, o + Vec3::Y * 0.022, 0.008).with(&Mesh::tube(&path(&[o + Vec3::Y * 0.020, on(0.25, up + 0.020), on(0.5, up + 0.013)], 0.02), 0.0045, 10)).with(&bead(&(0..=30).map(|i| on(i as f32 / 30.0, up)).collect::<Vec<_>>(), 0.0032, 0.0065, false))
    };
    b.rides("wiper left", wiper(0.470, 0.420, 0.010, 0.010), Finish::Black, 0.5, "middle body");
    b.rides("wiper right", wiper(-0.060, -0.120, -0.540, 0.010), Finish::Black, 0.5, "middle body");
    ends(b, &skin);
}

/// Thirty tiles in seven columns. Each rises toward the back and ends in a step; every other
/// column lies half a tile further back.
fn tiles(b: &mut Bench, skin: &Mesh) {
    let plate = skin.keep(|p| deck(p) + GAP);
    let frame = plate.clone().keep(|p| -(deck(p) + 0.012)).hem(0.003, 0.012, |p| p.x.abs() > 1e-4).both();
    let mut m = frame;
    let (pitch, col, high) = (0.1590f32, 0.2025f32, 0.034f32);
    let (from, to) = (3.606f32, 4.297f32);
    let base = |x: f32, y: f32| SKIN.top(x, y) - 0.014;
    for j in -3i32..=3 {
        let mid = j as f32 * col;
        let first = if j % 2 == 0 { 3.655 } else { 3.735 };
        for i in 0..5 {
            let z = first + pitch * i as f32;
            let (x0, x1) = ((z - pitch).max(from), z.min(to));
            if x1 - x0 < 0.02 { continue; }
            // outer columns are cut off by the frame
            let bound = |x: f32, y: f32| { let e = edge(x).x - 0.012; y.clamp(-e, e) };
            let rise = |x: f32| 0.003 + (high - 0.003) * (x - z + pitch) / pitch;
            let at_ = |x: f32, u: f32, h: f32| { let h = h * rise(x); let y = bound(x, mid + u * (0.5 * col - 0.0015 - 0.45 * h)); c(x, y, base(x, y) + h) };
            // across the top and down both slanted sides in one sheet
            let ring = |t: f32| -> (f32, f32) { if t < 0.2 { (-1.0, t * 5.0) } else if t > 0.8 { (1.0, (1.0 - t) * 5.0) } else { ((t - 0.2) / 0.3 - 1.0, 1.0) } };
            m.add(&Mesh::grid(8, 20, |s, t| { let (u, h) = ring(t); at_(x0 + (x1 - x0) * s, u, h) }).flipped());
            if z < to {
                // the step leans back a little
                m.add(&Mesh::grid(5, 20, |s, t| { let (u, h) = ring(t); let k = h * (1.0 - s); let p = at_(x1, u, k); p - Vec3::Z * 0.008 * (1.0 - k) * s }).flipped());
            }
        }
    }
    for y in [-0.348f32, -0.116, 0.116, 0.348] {
        m.add(&beam(&[top(3.62, y, -0.034), top(3.95, y, -0.034), top(4.290, y, -0.034)], 0.004, 0.010));
    }
    b.caged("engine lid", m, plate.both(), Finish::Black, 1.4, 12.0, &alloy());
}

/// A bumper cut into ribs: `line` is its section as (out, height), `n` how many ribs.
fn ribbed(put: impl Fn(f32, f32, f32) -> Vec3, wide: f32, line: &[[f32; 2]], n: f32, pads: f32) -> Mesh {
    let line = Curve::new(line);
    Mesh::grid(1320, 26, |s, t| {
        let u = 2.0 * s - 1.0;
        let [o, z] = line.at(line.len() * t);
        let k = (s * n).fract();
        let cut = 0.017 * ease(0.0, 0.08, k) * ease(0.52, 0.44, k);
        let deep = ease(0.0, 0.10, t) * ease(1.0, 0.90, t);
        let end = 0.060 * (1.0 - (1.0 - u.abs().powi(30)).max(0.0).sqrt());
        // in the middle stand a few higher blocks
        let block = if u.abs() < pads { 0.010 * deep } else { 0.0 };
        put(u * wide, z - 0.004 * cut / 0.017 * deep + 0.6 * block * ease(0.35, 0.10, t), o - cut * deep - end + block)
    })
}

fn ends(b: &mut Bench, skin: &Mesh) {
    b.stage = 8;
    // a black mouth under the lip
    let lips = |lo: f32, hi: f32, back: f32| Mesh::grid(160, 14, |s, t| face((2.0 * s - 1.0) * 0.745, lo + (hi - lo) * t, -back));
    let mut hole = lips(0.402, 0.584, 0.100);
    for (z, flip) in [(0.402f32, false), (0.584, true)] {
        let w = Mesh::grid(160, 6, |s, t| face((2.0 * s - 1.0) * 0.745, z, -0.010 - 0.090 * t));
        hole.add(&if flip { w } else { w.flipped() });
    }
    b.sheet("headlamp panel", hole, Finish::Black, 2.0, 3.4, &plastic());
    let (mut bowls, mut glass, mut rims) = (Mesh::default(), Mesh::default(), Mesh::default());
    for (y, w) in [(0.262f32, 0.074f32), (0.474, 0.074), (0.634, 0.072)] {
        let put = |u: f32, v: f32, back: f32| face(y + w * u, 0.5440 + 0.035 * v, -0.020 - back);
        let ring = |a: f32, t: f32| { let (s, k) = (t * TAU).sin_cos(); let e = (s.abs().powi(5) + k.abs().powi(5)).powf(-0.2); (a * k * e, a * s * e) };
        bowls.add(&Mesh::grid(18, 60, |a, t| { let (u, v) = ring(a, t); put(u, v, 0.006 + 0.044 * (1.0 - a * a)) })).add(&blob(Vec3::new(0.010, 0.010, 0.018)).moved(put(0.0, 0.0, 0.034)));
        glass.add(&Mesh::grid(8, 60, |a, t| { let (u, v) = ring(a, t); put(u, v, 0.0007 * (u * 42.0).sin() - 0.004 * (1.0 - a * a)) }));
        rims.add(&bead(&(0..60).map(|i| { let (u, v) = ring(1.03, i as f32 / 60.0); put(u, v, 0.0) }).collect::<Vec<_>>(), 0.0026, 0.0040, true));
    }
    b.rides("headlamp bowls ~", bowls, Finish::Mirror, 0.9, "headlamp panel");
    b.rides("headlamp ~", glass, Finish::LampGlass, 0.8, "headlamp panel");
    b.rides("headlamp rim ~", rims, Finish::Chrome, 0.3, "headlamp panel");
    // red lamps fill the corners, narrower below
    let corner = Mesh::grid(20, 40, |s, t| { let z = 0.412 + 0.170 * t; let out = Curve::new(&[[0.412, 0.732], [0.520, 0.757], [0.582, 0.738]]).at(t * 0.180)[1].min(0.757); let y = out - (0.012 + 0.022 * t) * (1.0 - s) * 1.5; face(y, z, 0.001 + 0.0008 * (z * 700.0).sin()) });
    b.rides("front turn lamp ~", corner, Finish::Red, 0.3, "headlamp panel");
    let front: &[[f32; 2]] = &[[-0.075, 0.506], [-0.010, 0.512], [0.026, 0.505], [0.044, 0.482], [0.040, 0.452], [0.006, 0.412], [-0.055, 0.394]];
    b.sheet("front bumper", ribbed(|y, z, o| face(y, z.max(0.42), o - 0.4 * (z - 0.42).min(0.0)).with_y(z), 0.738, front, 40.0, 0.215), Finish::Rubber, 5.0, 6.0, &plastic());
    b.sheet("front bumper bar", beam(&[c(0.170, -0.60, 0.448), c(0.112, -0.32, 0.448), c(0.092, 0.0, 0.448), c(0.112, 0.32, 0.448), c(0.170, 0.60, 0.448)], 0.016, 0.022), Finish::Under, 2.0, 5.0, &hot());
    b.rides("front intake ~", skin.keep(|p| intake(p) - 0.003).offset(-0.030), Finish::Black, 0.3, "front body");
    b.rides("front intake bars ~", (0..5).fold(Mesh::default(), |m, i| { let t = (i as f32 + 0.7) / 5.4; m.with(&bead(&[0.0f32, 0.5, 1.0].map(|s| side(0.290 + 0.210 * s, (0.437 - 0.006 * s) + (0.052 + 0.024 * s) * t, -0.012)), 0.0020, 0.006, false)) }), Finish::Black, 0.1, "front body");
    // the open tail: a dark wall far inside, lamps at its ends, ribs below
    let mut wall = Mesh::grid(140, 16, |s, t| stern((2.0 * s - 1.0) * 0.745, 0.470 + 0.270 * t, -0.085)).flipped();
    for (z, flip) in [(0.470f32, true), (0.740, false)] {
        let w = Mesh::grid(140, 5, |s, t| stern((2.0 * s - 1.0) * 0.745, z, -0.012 - 0.073 * t));
        wall.add(&if flip { w.flipped() } else { w });
    }
    b.sheet("tail panel", wall, Finish::Black, 2.0, 3.0, &plastic());
    let lens = |lo: f32, hi: f32, z0: f32, z1: f32| Mesh::grid(((hi - lo) * 900.0) as usize, 16, |s, t| { let y = lo + (hi - lo) * s; stern(y, z0 + (z1 - z0) * t, -0.022 - 0.0008 * (y * 560.0).sin() * ease(0.0, 0.06, t.min(1.0 - t)) - 0.006 * (2.0 * t - 1.0).powi(8)) }).flipped();
    b.rides("tail lamp ~", lens(0.500, 0.752, 0.672, 0.738), Finish::Red, 0.5, "tail panel");
    b.rides("rear turn lamp ~", lens(0.500, 0.752, 0.634, 0.669), Finish::Amber, 0.2, "tail panel");
    let cell = |lo: f32, hi: f32| Mesh::grid(20, 8, |s, t| stern(lo + (hi - lo) * s, 0.628 + 0.116 * t, -0.040)).flipped();
    b.rides("tail lamp housing ~", cell(0.490, 0.756).with(&boxed(stern(0.490, 0.686, -0.050), [0.004, 0.058, 0.030], 0.003)), Finish::Black, 0.3, "tail panel");
    b.rides("reversing lamp ~", boxed(stern(0.430, 0.690, -0.055), [0.034, 0.026, 0.020], 0.008), Finish::Silver, 0.2, "tail panel");
    b.rides("tail plate", boxed(stern(0.0, 0.680, -0.050), [0.250, 0.054, 0.004], 0.004), Finish::Steel, 0.6, "tail panel");
    b.rides("plate lamp ~", boxed(stern(0.140, 0.742, -0.040), [0.022, 0.010, 0.016], 0.004), Finish::Silver, 0.1, "tail panel");
    b.rides("lid spring ~", rod(stern(0.330, 0.735, -0.060), stern(0.330, 0.625, -0.050), 0.007).with(&rod(stern(0.330, 0.700, -0.057), stern(0.330, 0.625, -0.050), 0.011)), Finish::Steel, 0.3, "tail panel");
    let rear: &[[f32; 2]] = &[[-0.090, 0.600], [-0.012, 0.612], [0.026, 0.604], [0.038, 0.580], [0.030, 0.540], [0.006, 0.470], [-0.020, 0.428]];
    b.sheet("rear bumper", ribbed(|y, z, o| stern(y, z, o), 0.764, rear, 46.0, -1.0).flipped(), Finish::Rubber, 5.0, 7.0, &plastic());
    b.sheet("rear bumper bar", beam(&[c(4.315, -0.60, 0.530), c(4.345, -0.32, 0.530), c(4.350, 0.0, 0.530), c(4.345, 0.32, 0.530), c(4.315, 0.60, 0.530)], 0.016, 0.022), Finish::Under, 2.0, 5.0, &hot());
    // one flat black box for the exhaust, left of the middle
    let tube = |u: f32, v: f32, x: f32| c(x, 0.120 + 0.112 * u, 0.284 + 0.038 * v);
    let ring: Vec<[f32; 2]> = (0..48).map(|i| { let (s, k) = (TAU * i as f32 / 48.0).sin_cos(); let e = (s.abs().powi(8) + k.abs().powi(8)).powf(-0.125); [k * e, s * e] }).collect();
    b.sheet("tail pipe trim", Mesh::grid(48, 12, |s, t| { let [u, v] = ring[(s * 48.0).round() as usize % 48]; tube(u, v, 4.130 + 0.255 * t) }).thick(0.003), Finish::Black, 1.5, 1.4, &mild());
}

const CAGE: Cage = Cage {
    axle: AXLE, rear: REAR, nose: 0.205, tail: 4.260,
    high: [0.555, 0.640, 0.690, 0.650], low: [0.395, 0.310, 0.300, 0.420], rail: [0.415, 0.480],
    scuttle: 1.420, wall: 3.190, scuttle_top: [1.370, 0.690, 0.705], wall_top: [3.255, 0.640, 0.740],
    sill: [0.770, 0.306, 0.042], floor: 0.256, tub: [0.352, 0.352], hub: [0.324, 0.324], mass: 150.0,
};

fn legs(w: &(Mesh, Mesh)) -> [Legs<'_>; 2] {
    let one = |axle, x: f32, inner, arms, top| Legs { axle, place: c(x, 0.0, 0.0), track: TRACK, tyre: TYRE, inner, arms, top, gas: false, wheel: &w.0, nuts: &w.1, rim: Finish::Silver, cap: Finish::Chrome };
    [one("front", AXLE, 0.440, [0.460, 0.265], 0.650), one("rear", REAR, 0.500, [0.475, 0.290], 0.700)]
}

fn works(b: &mut Bench) {
    CAGE.build(b, |x, z| SKIN.side(x, z), |x, y| SKIN.top(x, y));
    let steel = hot();
    b.stage = 1;
    let tube = |b: &mut Bench, n: &str, k: &[[f32; 3]], w: f32, h: f32, kg: f32| b.sheet(n, beam(&k.iter().map(|p| c(p[0], p[1], p[2])).collect::<Vec<_>>(), w, h), Finish::Under, 1.8, kg, &steel);
    let along = |x: f32, down: f32| { let y = edge(x).x - 0.004; [x, y, SKIN.top(x, y) - down] };
    let bow = |x: f32, y: f32| [x, y, SKIN.top(x, y.abs()) - 0.030];
    tube(b, "screen post ~", &[[1.425, 0.690, 0.710], along(1.70, 0.034), along(2.00, 0.034), along(2.320, 0.036)], 0.011, 0.013, 3.6);
    tube(b, "roof bow", &[-0.490f32, -0.30, 0.0, 0.30, 0.490].map(|y| bow(2.345, y)), 0.022, 0.011, 2.6);
    tube(b, "roof rail ~", &[2.355f32, 2.80, 3.270].map(|x| bow(x, 0.432)), 0.010, 0.012, 1.8);
    tube(b, "roof bow rear", &[-0.535f32, -0.30, 0.0, 0.30, 0.535].map(|y| bow(3.310, y)), 0.022, 0.011, 2.6);
    tube(b, "rear pillar ~", &[[3.325, 0.540, 1.035], [3.330, 0.680, 0.880], [3.290, 0.775, 0.680], [3.225, 0.785, 0.500], [3.190, 0.775, 0.340]], 0.020, 0.014, 5.0);
    tube(b, "deck rail ~", &[[3.350, 0.545, 1.020], [3.60, 0.610, 0.975], [3.90, 0.660, 0.880], [4.255, 0.715, 0.760]], 0.012, 0.013, 2.4);
    b.sheet("front bumper arm ~", beam(&[c(0.110, 0.330, 0.448), c(0.230, 0.385, 0.420)], 0.014, 0.022), Finish::Under, 1.8, 0.8, &steel);
    b.sheet("rear bumper arm ~", beam(&[c(4.235, 0.450, 0.530), c(4.340, 0.440, 0.530)], 0.014, 0.022), Finish::Under, 1.8, 0.8, &steel);
    let w = wheel();
    for l in legs(&w) {
        l.build(b);
    }
    b.lump("steering rack", rod(c(1.100, -0.34, 0.340), c(1.100, 0.34, 0.340), 0.019).with(&rod(c(1.100, 0.34, 0.340), c(1.035, 0.630, 0.320), 0.007)).with(&rod(c(1.100, -0.34, 0.340), c(1.035, -0.630, 0.320), 0.007)), Finish::Alloy, 7.0, "steering rack");
    mill(b);
    silencer(b, c(4.250, 0.0, 0.362), 0.420, [0.050, 0.050], &[(0.120, 0.024)], c(4.330, 0.120, 0.290));
    for p in &mut b.parts {
        if p.name.starts_with("silencer") || p.name.starts_with("tail pipe") { p.finish = Finish::Black; }
    }
}

/// Hide on a chair: a smooth six-sided middle in cushion and back, five ribs beyond each, wings.
fn quilt(s: f32, q: f32) -> f32 {
    let q = q.abs();
    let edge = [[0.0f32, 0.86], [0.035, 0.84], [0.205, 0.50], [0.330, 0.70], [0.475, 0.52], [0.560, 0.52], [0.690, 0.70], [0.810, 0.50], [0.965, 0.80], [1.0, 0.82]];
    let i = edge.partition_point(|e| e[0] <= s).clamp(1, edge.len() - 1);
    let (a, z) = (edge[i - 1], edge[i]);
    let h = a[1] + (z[1] - a[1]) * (s - a[0]) / (z[0] - a[0]);
    let inside = ease(0.012, -0.012, q - h);
    let wing = 0.030 * ease(h, (h + 0.24).min(0.95), q) * ease(0.0, 0.10, s) * ease(1.0, 0.90, s);
    let mut seam = ease(0.030, 0.0, (q - h).abs());
    let rib = |lo: f32, hi: f32| {
        let t = (s - lo) / (hi - lo);
        if !(0.0..=1.0).contains(&t) { return 0.0; }
        let k = (t * 5.0).fract();
        0.0095 * (4.0 * k * (1.0 - k)).powf(0.45) - 0.0035
    };
    for x in [0.205f32, 0.475, 0.560, 0.810] {
        seam = seam.max(ease(0.010, 0.0, (s - x).abs()) * inside);
    }
    let pad = |lo: f32, hi: f32| { let t = ((s - lo) / (hi - lo)).clamp(0.0, 1.0); 0.012 * (4.0 * t * (1.0 - t)).powf(0.6) * (1.0 - (q / h).min(1.0).powi(4)) };
    wing + inside * (rib(0.035, 0.205) + rib(0.810, 0.965) + pad(0.205, 0.475) + pad(0.560, 0.810)) - 0.0080 * seam
}

fn inside(b: &mut Bench) {
    b.stage = 5;
    let spine = [[1.830, 0.290], [1.850, 0.405], [1.970, 0.432], [2.150, 0.392], [2.270, 0.382], [2.345, 0.440], [2.425, 0.620], [2.500, 0.775], [2.556, 0.890], [2.575, 0.902]];
    let taper = |s: f32| 0.232 + 0.026 * ease(0.0, 0.25, s) * ease(0.62, 0.42, s) - 0.082 * ease(0.70, 1.0, s);
    for (n, x0, k, lift, y) in [("front seat ~", 1.830f32, 1.0f32, 0.022f32, 0.365f32), ("rear seat ~", 2.600, 0.80, 0.022, 0.365)] {
        let line = spine.map(|[x, z]| [x0 + (x - 1.830) * k, 0.290 + (z - 0.290) * (0.5 + 0.5 * k) + lift]);
        let (pad, shell) = shell_seat(&line, taper, quilt, |a, w, z| c(a, y + w, z));
        b.lump(n, pad.with(&shell), Finish::Leather, 13.0 * k, n);
        // a piped edge where hide and shell meet
        let curve = Curve::new(&line);
        let pipe = |q: f32| bead(&(4..=60).map(|i| { let s = i as f32 / 62.0; let t = curve.len() * s; let [x, z] = curve.at(t); let ([a0, b0], [a1, b1]) = (curve.at(t - 0.004), curve.at(t + 0.004)); let d = Vec2::new(a1 - a0, b1 - b0).normalize_or_zero(); let up = quilt(s, 1.0) - 0.046; c(x - d.y * up, y + q * (taper(s) + 0.001), z + d.x * up) }).collect::<Vec<_>>(), 0.0048, 0.0048, false);
        b.inner(if x0 < 2.0 { "front seat piping ~" } else { "rear seat piping ~" }, pipe(-1.0).with(&pipe(1.0)), Finish::Leather, 0.3, n);
    }
    let hump = |y: f32| 0.112 * ease(0.150, 0.085, y.abs());
    b.rides("carpet", Mesh::grid(80, 60, |s, t| { let (x, y) = (1.440 + 1.730 * s, -0.735 + 1.47 * t); c(x, y, 0.288 + hump(y)) }), Finish::Carpet, 8.0, "floor");
    b.rides("footwell", Mesh::grid(20, 40, |s, t| c(1.450 - 0.040 * s, -0.725 + 1.45 * t, 0.290 + 0.380 * s)), Finish::Carpet, 1.6, "front bulkhead");
    // broad silver sills, each with two long slots for air
    let sill = Curve::new(&[[0.632, 0.285], [0.640, 0.372], [0.660, 0.390], [0.800, 0.384], [0.826, 0.366]]);
    b.sheet("sill trim ~", Mesh::grid(60, 30, |s, t| { let [y, z] = sill.at(sill.len() * t); c(1.450 + 1.760 * s, y, z) }), Finish::Leather, 2.0, 2.4, &grp());
    b.rides("sill vent ~", [1.960f32, 2.760].iter().fold(Mesh::default(), |m, &x| { let o = c(x, 0.726, 0.3905); let mut v = boxed(o, [0.022, 0.0035, 0.092], 0.003); for i in 0..3 { v.add(&boxed(o + Vec3::new(-0.010 + 0.010 * i as f32, 0.004, 0.0), [0.0018, 0.002, 0.080], 0.001)); } m.with(&v) }), Finish::Black, 0.3, "sill trim ~");
    b.sheet("bulkhead lining", Mesh::grid(20, 60, |s, t| c(3.170 + 0.062 * s, (2.0 * t - 1.0) * (0.74 - 0.12 * s), 0.360 + 0.410 * s)), Finish::Leather, 2.0, 2.6, &grp());
    b.sheet("parcel shelf", Mesh::grid(12, 40, |s, t| c(3.200 + 0.100 * s, (2.0 * t - 1.0) * 0.600, 0.768)), Finish::Leather, 2.0, 1.6, &grp());
    dash(b);
    console(b);
    b.rides("mirror", boxed(c(1.655, -0.020, 0.905), [0.092, 0.030, 0.014], 0.012).with(&rod(c(1.640, -0.020, 0.880), c(1.600, -0.010, 0.775), 0.0055)), Finish::Black, 0.4, "dash");
    b.rides("mirror glass", boxed(c(1.6705, -0.020, 0.905), [0.084, 0.024, 0.0012], 0.001), Finish::Mirror, 0.1, "dash");
}

fn dash(b: &mut Bench) {
    // dark blue shelf up to the glass, a face that leans to the driver, cut away before the other seat
    let shelf = Curve::new(&[[1.350, 0.748], [1.440, 0.772], [1.560, 0.782], [1.655, 0.772], [1.694, 0.744], [1.690, 0.640], [1.655, 0.590], [1.600, 0.575]]);
    let wide = |x: f32| 0.625 + 0.135 * ease(1.35, 1.62, x);
    b.sheet("dash", Mesh::grid(70, 140, |s, t| {
        let [x, z] = shelf.at(shelf.len() * s);
        let y = (2.0 * t - 1.0) * wide(x);
        // open box before the other seat
        let deep = 0.150 * ease(-0.235, -0.250, y) * ease(-0.735, -0.720, y) * ease(0.752, 0.742, z) * ease(0.618, 0.628, z);
        c(x - deep, y, z - 0.030 * (y / 0.76).powi(2))
    }), Finish::Carpet, 3.0, 7.0, &grp());
    // two large dials side by side in one hood with a visor
    let o = c(1.620, 0.365, 0.812);
    let look = Vec3::new(0.0, 0.30, -0.954).normalize();
    let hood = Mesh::grid(40, 40, |s, t| {
        let a = PI * (t * 1.10 - 0.05);
        let k = (a.cos().abs().powi(3) + a.sin().abs().powi(3)).max(1e-3).powf(-0.3333);
        let grow = 1.0 - 0.30 * (1.0 - s).powi(2);
        o + Vec3::new(0.196 * a.cos() * k * grow, 0.072 * a.sin() * k * grow - 0.030, 0.190 - 0.270 * s + 0.030 * a.sin() * s)
    });
    b.lump("instrument panel", hood.clone().with(&hood.offset(-0.006).flipped()).with(&Mesh::grid(6, 30, |s, t| o + Vec3::new((2.0 * t - 1.0) * 0.186, -0.030 + 0.100 * s * (1.0 - (2.0 * t - 1.0).abs().powi(6)), -0.012 + 0.034 * s))), Finish::Carpet, 1.8, "instrument panel");
    let spots: Vec<(Vec3, f32)> = [(0.088f32, 0.050f32), (-0.088, 0.050)].iter().map(|&(y, q)| (o + Vec3::new(y, 0.014, -0.012), q)).chain([(o + Vec3::new(0.0, 0.026, -0.008), 0.019), (o + Vec3::new(0.0, -0.014, -0.022), 0.019)]).collect();
    let (bright, faces) = dials(&spots, look);
    b.inner("dial rims", bright, Finish::Steel, 0.2, "instrument panel");
    b.inner("dials", faces, Finish::Dial, 0.3, "instrument panel");
    // the comb: silver bars round thirteen cells in the middle, seven at the driver's end
    let look = Vec3::new(0.0, 0.26, -0.966).normalize();
    let across = Vec3::X;
    let up = look.cross(across).normalize();
    let up = if up.y < 0.0 { -up } else { up };
    let q = 0.0300f32;
    let cells = |o: Vec3, rows: &[(i32, f32)]| {
        let mut m = Mesh::default();
        for &(n, r) in rows {
            for i in 0..n {
                let p = o + across * ((i as f32 - 0.5 * (n - 1) as f32) * q * 3f32.sqrt()) + up * (r * q * 1.5);
                m.add(&bead(&comb(p, across, up, q), 0.0032, 0.0065, true));
            }
        }
        m
    };
    let lid = |o: Vec3, half: [f32; 2], cut: f32| {
        let [w, h] = half;
        [[-w + cut, -h], [w - cut, -h], [w, -h + cut], [w, h - cut], [w - cut, h], [-w + cut, h], [-w, h - cut], [-w, -h + cut]].map(|p| o + across * p[0] + up * p[1]).to_vec()
    };
    for (n, o, rows, half) in [
        ("dash comb", c(1.712, 0.0, 0.690), &[(4i32, 1.0f32), (5, 0.0), (4, -1.0)][..], [0.158f32, 0.086f32]),
        ("driver comb", c(1.706, 0.655, 0.672), &[(2, 1.0), (3, 0.0), (2, -1.0)][..], [0.098, 0.086]),
    ] {
        let ring = lid(o, half, 0.045);
        let body = Mesh::grid(64, 5, |s, t| { let i = (s * 64.0).round() as usize % 64; let (a, z) = (ring[i / 8], ring[(i / 8 + 1) % 8]); a.lerp(z, (i % 8) as f32 / 8.0) - look * 0.090 * t + look * 0.012 });
        b.rides(&format!("{n} casing"), body.thick(0.006), Finish::Carpet, 0.6, "dash");
        b.rides(&format!("{n} back"), Mesh::plate(&ring.iter().map(|p| *p - look * 0.024).collect::<Vec<_>>()), Finish::Black, 0.2, "dash");
        b.rides(n, cells(o + look * 0.006, rows), Finish::Silver, 0.7, "dash");
    }
    // switches with six sides on a board that slopes down to the console
    let (hi, lo) = (c(1.700, 0.0, 0.588), c(1.772, 0.0, 0.478));
    let down = (lo - hi).normalize();
    let out = Vec3::X.cross(down).normalize();
    let out = if out.z > 0.0 { -out } else { out };
    let at_ = |x: f32, t: f32, o: f32| hi.lerp(lo, t) + Vec3::X * x + out * o;
    b.rides("switch board", Mesh::grid(14, 20, |s, t| at_((2.0 * t - 1.0) * (0.098 - 0.008 * s), s, 0.0)).thick(0.012), Finish::Black, 0.8, "dash");
    b.rides("switch board frame", bead(&[at_(-0.099, 0.0, 0.002), at_(0.099, 0.0, 0.002), at_(0.091, 1.0, 0.002), at_(-0.091, 1.0, 0.002)], 0.003, 0.005, true), Finish::Silver, 0.2, "dash");
    let (mut red, mut dark, mut knobs) = (Mesh::default(), Mesh::default(), Mesh::default());
    for i in 0..4 {
        for j in -1i32..=1 {
            if i % 2 == 1 && j == 1 { continue; }
            let y = (j as f32 + if i % 2 == 1 { 0.5 } else { 0.0 }) * 0.059;
            let o = at_(y, (i as f32 + 0.5) / 4.0, 0.013);
            let key = Mesh::plate(&comb(o, Vec3::X * 1.45, down, 0.0165)).with(&bead(&comb(o - out * 0.004, Vec3::X * 1.45, down, 0.0165), 0.0015, 0.0045, true));
            if (i + j).rem_euclid(3) == 0 { red.add(&key); } else { dark.add(&key); }
            if i % 2 == 1 { knobs.add(&turned(o, out, &[[0.0, 0.0085], [0.014, 0.0075], [0.016, 0.0]], 24)); }
        }
    }
    b.rides("switches", dark, Finish::Dial, 0.3, "dash");
    b.rides("warning lamps", red, Finish::Red, 0.2, "dash");
    b.rides("switch knobs", knobs, Finish::Steel, 0.1, "dash");
    // three broad silver spokes with holes, a black rim
    let hub = c(1.905, 0.365, 0.722);
    let axis = Vec3::new(0.0, 0.40, -0.917).normalize();
    helm(b, hub, axis, 0.186, 0.0135, &[(PI / 2.0 - 0.10, 0.050), (-PI / 2.0 + 0.10, 0.050), (0.0, 0.050)], 0.050, Finish::Rubber, Finish::Alloy, c(1.600, 0.365, 0.590), c(1.115, 0.250, 0.350));
    let down = (Vec3::NEG_Y - axis * axis.dot(Vec3::NEG_Y)).normalize();
    let across = axis.cross(down).normalize();
    let holes = |from: f32, to: f32, q: f32, n: usize| (0..n).fold(Mesh::default(), |m, i| { let g = from + (to - from) * i as f32 / (n - 1).max(1) as f32; [PI / 2.0 - 0.10, -PI / 2.0 + 0.10, 0.0].iter().fold(m, |m, a| { let d = down * a.cos() + across * a.sin(); let k = (g - 0.025) / 0.161; m.with(&turned(hub + d * g - axis * (0.026 * (1.0 - k).powf(1.4) - 0.0085), axis, &[[0.0, q - 0.004 * i as f32], [0.0006, 0.0]], 28)) }) });
    b.inner("steering wheel holes", holes(0.080, 0.128, 0.0165, 2), Finish::Black, 0.05, "steering wheel");
    b.inner("steering wheel plate", turned(hub - axis * 0.004, axis, &[[0.0, 0.049], [0.004, 0.049], [0.005, 0.046], [0.005, 0.0]], 6).with(&(0..6).fold(Mesh::default(), |m, i| { let a = TAU * i as f32 / 6.0; let d = down * a.cos() + across * a.sin(); m.with(&turned(hub + d * 0.036, axis, &[[0.0, 0.0045], [0.004, 0.004], [0.005, 0.0]], 6)) })), Finish::Silver, 0.2, "steering wheel");
    b.inner("steering wheel button", turned(hub, axis, &[[0.0, 0.017], [0.006, 0.016], [0.008, 0.0]], 32), Finish::Black, 0.05, "steering wheel");
    b.rides("pedals", [0.455f32, 0.365, 0.275].iter().fold(Mesh::default(), |g, &y| g.with(&boxed(c(1.590, y, 0.410), [0.026, 0.036, 0.006], 0.004)).with(&rod(c(1.585, y, 0.410), c(1.430, y, 0.580), 0.006))), Finish::Alloy, 1.6, "front bulkhead");
}

/// From the switches to the rear wall: a silver bench between the chairs, with rails to hold.
fn console(b: &mut Bench) {
    let line = Curve::new(&[[1.745, 0.462], [1.800, 0.478], [2.050, 0.486], [2.300, 0.500], [2.760, 0.512], [2.815, 0.524], [2.850, 0.572], [2.900, 0.588], [3.165, 0.596]]);
    let half = |x: f32| 0.092 + 0.012 * ease(2.79, 2.86, x);
    let body = Mesh::grid(90, 40, |s, t| {
        let [x, z] = line.at(line.len() * s);
        let u = 2.0 * t - 1.0;
        let w = half(x);
        // flat on top, rounded shoulders, sides down to the carpet
        let (y, down) = if u.abs() < 0.55 { (u / 0.55 * (w - 0.016), 0.0) } else { let k = (u.abs() - 0.55) / 0.45; if k < 0.3 { let a = k / 0.3 * PI / 2.0; (u.signum() * (w - 0.016 + 0.016 * a.sin()), 0.016 * (1.0 - a.cos())) } else { (u.signum() * (w + 0.010 * (k - 0.3)), 0.016 + (z - 0.016 - 0.300) * (k - 0.3) / 0.7) } };
        c(x, y, z - down)
    });
    b.lump("console", body, Finish::Leather, 6.0, "console");
    let up = |x: f32, y: f32, o: f32| { let i = (0..=200).map(|i| line.at(line.len() * i as f32 / 200.0)).min_by(|a, b| (a[0] - x).abs().total_cmp(&(b[0] - x).abs())).unwrap_or([x, 0.5]); c(x, y, i[1] + o) };
    // padded rails beside the tunnel from the lever to the rear chairs
    b.inner("console rail ~", Mesh::tube(&path(&[up(2.200, 0.078, 0.004), up(2.260, 0.082, 0.036), up(2.500, 0.082, 0.042), up(2.700, 0.082, 0.032), up(2.765, 0.078, 0.002)], 0.015), 0.0125, 16), Finish::Leather, 0.4, "console");
    let tray = |x: f32, long: f32| {
        let o = up(x, 0.0, 0.0);
        let f = bead(&[[-1.0f32, -1.0f32], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]].map(|k| up(x + k[0] * long, k[1] * 0.058, 0.0035)), 0.004, 0.0035, true);
        (f.with(&boxed(o + Vec3::new(0.0, 0.006, long * 0.45), [0.040, 0.004, 0.012], 0.003)), Mesh::grid(4, 4, |s, t| up(x + (2.0 * s - 1.0) * long, (2.0 * t - 1.0) * 0.056, 0.0018)))
    };
    let (mut frames, mut wells) = (Mesh::default(), Mesh::default());
    for (x, long) in [(1.850f32, 0.034f32), (2.085, 0.040), (2.700, 0.050)] {
        let (f, w) = tray(x, long);
        frames.add(&f);
        wells.add(&w);
    }
    // a black plate for the lever
    wells.add(&Mesh::grid(6, 6, |s, t| up(1.900 + 0.130 * s, (2.0 * t - 1.0) * 0.060, 0.0030)));
    let l = up(1.962, 0.0, 0.0);
    wells.add(&turned(l, Vec3::Y, &[[0.0, 0.040], [0.010, 0.038], [0.034, 0.018], [0.040, 0.010], [0.040, 0.0]], 28));
    b.inner("console trays", wells, Finish::Black, 0.4, "console");
    b.inner("ashtray frames", frames, Finish::Chrome, 0.3, "console");
    b.inner("cigar lighter", turned(up(2.560, 0.0, 0.0), Vec3::Y, &[[0.0, 0.016], [0.004, 0.016], [0.005, 0.011], [0.003, 0.0]], 32), Finish::Steel, 0.1, "console");
    b.inner("gear lever", rod(l + Vec3::Y * 0.02, l + Vec3::new(0.004, 0.120, 0.010), 0.0055).with(&turned(l + Vec3::new(0.004, 0.105, 0.009), Vec3::new(0.03, 0.99, 0.08), &[[0.0, 0.0], [0.0, 0.009], [0.030, 0.017], [0.052, 0.018], [0.060, 0.013], [0.062, 0.0]], 28)), Finish::Silver, 0.6, "console");
}

fn joints(b: &mut Bench) {
    for l in legs(&(Mesh::default(), Mesh::default())) {
        l.hold(b);
    }
    for (x, y, reach, kn) in [
        ("front body", "middle body", 0.03, 7.0), ("rear body", "middle body", 0.03, 7.0), ("sill panel ~", "middle body", 0.03, 6.0), ("sill panel ~", "sill tube ~", 0.10, 7.0),
        ("front pan", "front body", 0.03, 5.0), ("rear pan", "rear body", 0.03, 5.0), ("front body", "front wheel tub ~", 0.10, 6.0), ("rear body", "rear wheel tub ~", 0.10, 6.0),
        ("front body", "hinge post ~", 0.18, 6.0), ("middle body", "screen post ~", 0.06, 6.0), ("middle body", "roof bow", 0.06, 7.0), ("middle body", "roof rail ~", 0.05, 6.0), ("middle body", "roof bow rear", 0.06, 7.0), ("middle body", "rear pillar ~", 0.09, 7.0), ("rear body", "deck rail ~", 0.06, 6.0), ("rear body", "rear pillar ~", 0.18, 6.0),
        ("screen post ~", "hinge post ~", 0.08, 26.0), ("screen post ~", "scuttle upper tube", 0.08, 24.0), ("screen post ~", "roof bow", 0.06, 26.0), ("roof rail ~", "roof bow", 0.06, 22.0), ("roof rail ~", "roof bow rear", 0.06, 22.0),
        ("rear pillar ~", "roof bow rear", 0.06, 28.0), ("rear pillar ~", "sill tube ~", 0.07, 32.0), ("rear pillar ~", "lock post ~", 0.18, 28.0), ("deck rail ~", "rear pillar ~", 0.07, 22.0), ("deck rail ~", "tail post ~", 0.33, 18.0),
        ("front bumper arm ~", "front post ~", 0.12, 18.0), ("rear bumper arm ~", "tail post ~", 0.08, 18.0), ("hood frame", "hood", 0.03, 2.5), ("bulkhead lining", "engine bulkhead", 0.14, 2.0), ("parcel shelf", "rear wall upper tube", 0.07, 2.0),
        ("rear window", "roof bow rear", 0.15, 2.5), ("rear window", "parcel shelf", 0.06, 2.0), ("sill trim ~", "sill tube ~", 0.12, 2.0), ("sill trim ~", "floor", 0.12, 2.0),
    ] {
        b.weld(x, y, reach, 0.045, kn);
    }
    b.weld("windscreen", "middle body", 0.045, 0.05, 2.5);
    b.weld("windscreen", "screen post ~", 0.07, 0.05, 2.5);
    b.weld("roof glass", "middle body", 0.04, 0.05, 2.5);
    b.weld("door glass ~", "door ~", 0.035, 0.05, 2.5);
    b.weld("lower door glass ~", "door ~", 0.035, 0.05, 2.0);
    b.weld("headlamp panel", "front body", 0.06, 0.08, 2.0);
    b.weld("headlamp panel", "front bumper bar", 0.09, 0.10, 2.0);
    b.weld("front bumper", "headlamp panel", 0.08, 0.08, 2.0);
    b.weld("tail panel", "rear body", 0.06, 0.08, 2.0);
    b.weld("rear bumper", "tail panel", 0.08, 0.08, 2.0);
    b.weld("rear bumper", "rear bumper bar", 0.12, 0.08, 2.0);
    b.weld("dash", "scuttle upper tube", 0.14, 0.14, 4.0);
    b.bolt("front bumper bar", "front bumper arm ~", c(0.115, 0.330, 0.448), 18.0);
    b.bolt("rear bumper bar", "rear bumper arm ~", c(4.340, 0.430, 0.530), 18.0);
    b.bolt("hood frame", "front upper crossmember", c(0.300, 0.300, 0.600), 10.0);
    b.bolt("hood frame", "scuttle upper tube", c(1.260, 0.330, 0.745), 12.0);
    b.bolt("hood", "front body", c(0.250, 0.366, 0.690), 6.0);
    b.bolt("hood", "front body", c(1.050, 0.366, 0.780), 6.0);
    b.bolt("door ~", "roof rail ~", c(2.480, 0.452, 1.100), 20.0);
    b.bolt("door ~", "roof rail ~", c(3.150, 0.452, 1.080), 20.0);
    b.bolt("door ~", "sill tube ~", c(2.330, 0.810, 0.360), 14.0);
    b.bolt("engine lid", "deck rail ~", c(3.680, 0.600, 0.980), 8.0);
    b.bolt("engine lid", "deck rail ~", c(4.220, 0.690, 0.790), 8.0);
    b.bolt("steering rack", "front lower tube ~", c(1.100, 0.34, 0.320), 12.0);
    b.bolt("engine block", "rear lower tube ~", c(3.950, 0.38, 0.390), 70.0);
    b.bolt("gearbox", "rear lower tube ~", c(3.640, 0.38, 0.330), 70.0);
    b.bolt("radiator", "rear upper tube ~", c(3.440, 0.420, 0.700), 8.0);
    b.bolt_once("oil tank", "rear upper tube left", c(4.050, 0.500, 0.660), 8.0);
    b.bolt_once("battery", "rear upper tube right", c(4.060, -0.520, 0.620), 8.0);
    b.bolt("fuel tank", "front lower tube ~", c(0.560, 0.360, 0.400), 16.0);
    b.bolt("spare wheel", "front upper tube ~", c(1.060, 0.340, 0.620), 9.0);
    b.bolt_once("brake cylinder", "front bulkhead", c(1.385, 0.360, 0.590), 4.0);
    b.bolt("silencer", "tail lower crossmember", c(4.250, 0.300, 0.420), 8.0);
    b.bolt("tail pipe trim", "tail lower crossmember", c(4.220, 0.120, 0.330), 3.0);
    b.bolt("front seat ~", "floor", c(1.900, 0.365, 0.290), 10.0);
    b.bolt("front seat ~", "floor", c(2.280, 0.365, 0.290), 10.0);
    b.bolt("rear seat ~", "floor", c(2.680, 0.365, 0.290), 10.0);
    b.bolt("rear seat ~", "floor", c(2.950, 0.365, 0.290), 10.0);
    b.bolt("console", "floor", c(1.950, 0.070, 0.360), 5.0);
    b.bolt("console", "floor", c(2.900, 0.070, 0.360), 5.0);
    b.bolt_once("instrument panel", "dash", c(1.560, 0.365, 0.785), 4.0);
    b.bolt_once("steering column", "dash", c(1.640, 0.365, 0.600), 8.0);
    b.bolt_once("steering column", "scuttle upper tube", c(1.420, 0.335, 0.640), 18.0);
    b.bolt_once("steering column", "front bulkhead", c(1.400, 0.330, 0.480), 16.0);
}

fn make() -> (Vec<Piece>, Vec<Fix>) {
    let mut b = Bench::default();
    works(&mut b);
    inside(&mut b);
    panels(&mut b);
    joints(&mut b);
    settle(&mut b.parts, CAR.weighs);
    b.done()
}
