// SPDX-License-Identifier: MPL-2.0
//! Pongee: the hybrid that grew handsome. One low wedge from nose to tail, lamps like brackets, a
//! hatch that is mostly glass and rear door handles hidden in the posts. A two-litre four lies
//! across the nose beside two electric motors in one case, with their electronics on top; the
//! small battery sits under the rear seat next to the tank.

use crate::family::{self as fam, Bay, Body, Chair, Four, Frame, Leaf, fold, hot, mild, plastic, poly};
use crate::kit::{Bench, Car, Drives, Finish, Piece, Trim, Tyre, blob, boxed, bullet, ellipse, rod, toughened, turned};
use crate::rig::Fix;
use crate::shape::{Curve, Mesh, ease, path, rounded};
use crate::works::{Hull, bead, beam, glide, rim_of, smooth_max};
use bevy_math::{Quat, Vec2, Vec3};
use std::f32::consts::{PI, TAU};

pub const CAR: Car = Car {
    name: "pongee",
    trim: Trim { paint: [0.062, 0.070, 0.080], second: [0.020, 0.021, 0.023], metal: 0.55, seats: [0.040, 0.043, 0.050], carpet: [0.018, 0.018, 0.019] },
    weighs: 1545.0,
    drives: Drives { low: false, top_speed: 50.0, to_sixty: 7.2, grip: 0.86, front_drive: 1.0, redline_rpm: 6_200.0, drag_area: 0.60, spring: 30_000.0 },
    make,
};

const AXLE: f32 = 0.974;
const REAR: f32 = 3.728;
const SHAPE: Body = Body {
    hull: Hull { skin: body, nose: 0.0 - AXLE, tail: 4.602 - AXLE, wide: 0.893, low: 0.165, high: 1.150 },
    axle: AXLE,
    rear: REAR,
    track: [1.560, 1.570],
    tyre: Tyre { r: 0.3320, wide: 0.195, bead: 0.2159, hub: 0.3240, blocks: false },
};

/// `x` behind the nose, `y` left of the middle, `z` above the road.
fn c(x: f32, y: f32, z: f32) -> Vec3 {
    SHAPE.c(x, y, z)
}

fn r(p: Vec3) -> Vec3 {
    Vec3::new(AXLE - p.z, p.x.abs(), p.y)
}

// ---- the skin ----

fn ahead(y: f32) -> f32 {
    glide(&[[0.0, 0.0], [0.15, 0.008], [0.43, 0.071], [0.67, 0.217], [0.76, 0.330], [0.81, 0.430], [0.85, 0.550], [0.875, 0.680], [0.89, 0.950]], y)
}

fn behind(y: f32) -> f32 {
    glide(&[[0.0, 0.0], [0.30, 0.020], [0.535, 0.075], [0.65, 0.140], [0.72, 0.210], [0.80, 0.360], [0.85, 0.520], [0.88, 0.750]], y)
}

/// Chin, nose, hood and windscreen in one line.
fn face(z: f32) -> f32 {
    glide(&[[0.15, 0.090], [0.19, 0.035], [0.25, 0.010], [0.35, 0.0], [0.50, 0.0], [0.56, 0.015], [0.60, 0.033], [0.675, 0.062], [0.722, 0.108], [0.785, 0.270], [0.860, 0.460], [0.925, 0.700], [0.955, 0.850], [0.972, 0.985], [0.985, 1.045], [1.318, 1.930], [1.345, 2.020], [1.380, 2.250]], z)
}

fn nose(y: f32, z: f32) -> f32 {
    face(z) + ahead(y) * (1.0 - 0.35 * ease(0.80, 1.0, z))
}

fn tail(y: f32, z: f32) -> f32 {
    glide(&[[0.15, 4.400], [0.18, 4.450], [0.25, 4.530], [0.35, 4.585], [0.50, 4.599], [0.60, 4.595], [0.66, 4.565], [0.712, 4.547], [0.86, 4.545], [0.98, 4.548], [1.08, 4.558], [1.10, 4.560], [1.20, 4.560]], z) - behind(y)
}

fn half(x: f32, z: f32) -> f32 {
    let side = glide(&[[0.15, 0.858], [0.25, 0.874], [0.40, 0.884], [0.55, 0.889], [0.70, 0.891], [0.85, 0.886], [0.93, 0.870], [0.97, 0.850], [1.06, 0.805], [1.176, 0.752], [1.271, 0.680], [1.33, 0.620], [1.40, 0.520]], z);
    let front = glide(&[[0.60, 0.110], [1.31, 0.085], [1.80, 0.045], [2.40, 0.0]], x) * ease(0.80, 0.96, z);
    let rear = glide(&[[2.90, 0.0], [3.40, 0.030], [3.80, 0.067], [4.10, 0.110], [4.40, 0.170]], x) * ease(0.80, 1.0, z);
    side - front - rear
}

fn roof(x: f32, y: f32) -> f32 {
    glide(&[[1.90, 1.350], [2.02, 1.368], [2.24, 1.390], [2.594, 1.412], [2.771, 1.415], [3.131, 1.405], [3.460, 1.356], [3.80, 1.291], [4.10, 1.222], [4.40, 1.147], [4.56, 1.108], [4.70, 1.074]], x) - 0.050 * (y / 0.55).abs().powf(2.4)
}

fn body(p: Vec3) -> f32 {
    let q = r(p);
    let (x, y, z) = (q.x, q.y, q.z);
    let (d, e) = (0.01, 0.02);
    let end = if x < 2.4 {
        let (s, t) = ((nose(y + d, z) - nose((y - d).max(0.0), z)) / e, (nose(y, z + d) - nose(y, z - d)) / e);
        (nose(y, z) - x) / (1.0 + s * s + t * t).sqrt()
    } else {
        let (s, t) = ((tail(y + d, z) - tail((y - d).max(0.0), z)) / e, (tail(y, z + d) - tail(y, z - d)) / e);
        (x - tail(y, z)) / (1.0 + s * s + t * t).sqrt()
    };
    let t = (half(x, z + d) - half(x, z - d)) / e;
    let side = (y - half(x, z)) / (1.0 + t * t).sqrt();
    let round = smooth_max(end, side, 0.040);
    let t = (roof(x + d, y) - roof(x - d, y)) / e;
    // the lip over the tail is crisp, the roof is not
    smooth_max(round, (z - roof(x, y)) / (1.0 + t * t).sqrt(), 0.045 - 0.033 * ease(4.25, 4.45, x)).max(0.165 - z)
}

// ---- where it is cut ----

const GAP: f32 = 0.0024;

/// The wheel openings: `out` is how far beyond the metal's edge the dark lip still reaches.
fn opening(p: Vec3, out: f32) -> f32 {
    let q = r(p);
    if q.y < 0.58 { return 0.1; }
    [[0.985f32, 0.392, 0.458], [3.690, 0.425, 0.435]].iter().map(|[x, a, b]| {
        let d = Vec2::new(q.x - x, (q.z - 0.328).max(0.0));
        let (a, b) = (a - 0.040 + out, b - 0.040 + out);
        (Vec2::new(d.x / a, d.y / b).length() - 1.0) * a.min(b)
    }).fold(1.0, f32::min)
}

fn arch(p: Vec3) -> f32 {
    opening(p, 0.0)
}

fn foot(y: f32) -> f32 {
    1.030 + 0.085 * (y / 0.66).powi(2)
}

fn hood(p: Vec3) -> f32 {
    let q = r(p);
    if q.x > 1.25 || q.z < 0.66 { return 1.0; }
    let front = glide(&[[0.0, 0.106], [0.15, 0.118], [0.24, 0.128], [0.39, 0.178], [0.475, 0.246], [0.579, 0.365], [0.650, 0.470], [0.696, 0.555], [0.716, 0.640], [0.75, 0.900]], q.y);
    let side = glide(&[[0.55, 0.700], [0.69, 0.719], [0.88, 0.712], [1.07, 0.672], [1.20, 0.640]], q.x);
    ((front - q.x) * 0.60).max(q.y - side).max(q.x - 0.950 - 0.118 * (q.y / 0.69).powi(2))
}

fn screen(p: Vec3) -> f32 {
    let q = r(p);
    if q.x < 0.95 || q.x > 2.2 || q.z < 0.90 { return 1.0; }
    let side = glide(&[[1.00, 0.668], [1.115, 0.662], [1.530, 0.622], [2.00, 0.572], [2.20, 0.550]], q.x);
    (q.y - side).max(foot(q.y) - q.x).max((q.x - 1.920 - 0.080 * (q.y / 0.57).powi(2)) * 0.9)
}

/// The dark tray with the wipers, between hood and glass.
fn cowl(p: Vec3) -> f32 {
    let q = r(p);
    if q.x < 0.90 || q.x > 1.3 || q.z < 0.90 { return 1.0; }
    (0.950 + 0.118 * (q.y / 0.69).powi(2) - q.x).max(q.x - foot(q.y)).max(q.y - 0.680)
}

/// Lamps drawn like a bracket: a broad lower arm, a thin upper one along the hood.
fn headlamp(p: Vec3) -> f32 {
    let q = r(p);
    if q.x > 0.80 || q.y < 0.28 || q.z < 0.55 { return 1.0; }
    let k = poly(Vec2::new(q.y, q.z), &[[0.312, 0.628], [0.352, 0.608], [0.435, 0.613], [0.573, 0.626], [0.678, 0.637], [0.763, 0.655], [0.950, 0.655], [0.950, 0.840], [0.773, 0.822], [0.699, 0.800], [0.600, 0.774], [0.519, 0.749], [0.620, 0.764], [0.700, 0.782], [0.730, 0.775], [0.722, 0.742], [0.653, 0.713], [0.534, 0.683], [0.396, 0.645]], 0.003);
    k.max((glide(&[[0.20, 0.600], [0.30, 0.640], [0.390, 0.656], [0.487, 0.693], [0.592, 0.751], [0.727, 0.818], [0.80, 0.850]], q.x) - q.z) * 0.85)
}

fn grille(p: Vec3) -> f32 {
    let q = r(p);
    if q.x > 0.40 || q.z > 0.75 { return 1.0; }
    poly(Vec2::new(q.y, q.z), &[[-0.3, 0.618], [0.150, 0.619], [0.295, 0.615], [0.350, 0.606], [0.435, 0.611], [0.334, 0.584], [0.235, 0.570], [0.120, 0.567], [-0.3, 0.567]], 0.003)
}

/// The dark lower face, with its wedges running out to the corners.
fn mask(p: Vec3) -> f32 {
    let q = r(p);
    if q.x > 0.70 || q.z > 0.55 { return 1.0; }
    poly(Vec2::new(q.y, q.z), &[[-0.3, 0.433], [0.247, 0.430], [0.440, 0.424], [0.507, 0.405], [0.578, 0.360], [0.615, 0.334], [0.672, 0.332], [0.800, 0.318], [0.818, 0.286], [0.808, 0.254], [0.695, 0.261], [0.622, 0.252], [0.655, 0.05], [-0.3, 0.05]], 0.005)
}

fn mouth(p: Vec3) -> f32 {
    let q = r(p);
    if q.x > 0.40 || q.z > 0.55 { return 1.0; }
    poly(Vec2::new(q.y, q.z), &[[-0.3, 0.415], [0.200, 0.411], [0.429, 0.388], [0.475, 0.352], [0.517, 0.312], [0.495, 0.276], [0.355, 0.281], [0.180, 0.293], [-0.3, 0.297]], 0.006)
}

fn wedge(p: Vec3) -> f32 {
    let q = r(p);
    if q.x > 0.70 || q.z > 0.55 { return 1.0; }
    poly(Vec2::new(q.y, q.z), &[[0.630, 0.318], [0.672, 0.322], [0.795, 0.309], [0.808, 0.290], [0.680, 0.286]], 0.004)
}

fn marker(p: Vec3) -> f32 {
    let q = r(p);
    if q.y < 0.7 { return 1.0; }
    poly(Vec2::new(q.x, q.z), &[[0.608, 0.584], [0.638, 0.588], [0.584, 0.449], [0.566, 0.454]], 0.004)
}

/// Between nose and wing.
fn cover(p: Vec3) -> f32 {
    let q = r(p);
    if q.x > 0.86 { return 1.0; }
    (q.z - glide(&[[0.50, 1.000], [0.540, 0.850], [0.565, 0.790], [0.600, 0.765], [0.624, 0.757], [0.717, 0.729], [0.790, 0.711], [0.86, 0.700]], q.x)) * 0.6
}

fn front_door(p: Vec3) -> f32 {
    let q = r(p);
    if q.y < 0.35 || !(1.3..2.75).contains(&q.x) { return 1.0; }
    poly(Vec2::new(q.x, q.z), &[[1.451, 0.254], [1.438, 0.364], [1.421, 0.530], [1.411, 0.692], [1.421, 0.803], [1.436, 0.887], [1.460, 0.940], [1.482, 1.050], [1.644, 1.134], [1.866, 1.208], [2.061, 1.262], [2.273, 1.295], [2.487, 1.312], [2.592, 1.316], [2.523, 1.064], [2.501, 0.976], [2.488, 0.845], [2.482, 0.643], [2.495, 0.391], [2.514, 0.254]], 0.008)
}

fn rear_door(p: Vec3) -> f32 {
    let q = r(p);
    if q.y < 0.35 || !(2.4..3.75).contains(&q.x) { return 1.0; }
    poly(Vec2::new(q.x, q.z), &[[2.519, 0.254], [2.500, 0.391], [2.487, 0.643], [2.493, 0.845], [2.506, 0.976], [2.528, 1.064], [2.597, 1.316], [2.750, 1.318], [2.924, 1.318], [3.090, 1.304], [3.213, 1.283], [3.350, 1.255], [3.472, 1.225], [3.555, 1.090], [3.599, 1.010], [3.597, 0.921], [3.565, 0.820], [3.545, 0.730], [3.420, 0.655], [3.325, 0.550], [3.275, 0.430], [3.264, 0.254]], 0.008)
}

fn front_window(p: Vec3) -> f32 {
    let q = r(p);
    if q.y < 0.35 || q.z < 0.85 { return 1.0; }
    poly(Vec2::new(q.x, q.z), &[[1.496, 0.969], [1.518, 1.048], [1.745, 1.124], [1.991, 1.204], [2.200, 1.249], [2.467, 1.281], [2.448, 1.130], [2.428, 0.984], [2.100, 0.966], [1.720, 0.946]], 0.010)
}

fn rear_window(p: Vec3) -> f32 {
    let q = r(p);
    if q.y < 0.35 || q.z < 0.85 { return 1.0; }
    poly(Vec2::new(q.x, q.z), &[[2.690, 1.288], [2.918, 1.300], [3.100, 1.286], [3.255, 1.262], [3.374, 1.236], [3.358, 1.150], [3.341, 1.070], [3.215, 1.052], [2.900, 1.026], [2.603, 1.002]], 0.010)
}

fn quarter(p: Vec3) -> f32 {
    let q = r(p);
    if q.y < 0.35 || q.z < 0.85 || q.x < 3.4 { return 1.0; }
    poly(Vec2::new(q.x, q.z), &[[3.490, 1.218], [3.580, 1.194], [3.650, 1.168], [3.690, 1.140], [3.680, 1.124], [3.566, 1.099]], 0.006)
}

/// Everything dark round the side windows.
fn band(p: Vec3) -> f32 {
    let q = r(p);
    if q.y < 0.35 || q.z < 0.85 { return 1.0; }
    poly(Vec2::new(q.x, q.z), &[[1.303, 0.958], [1.370, 1.005], [1.466, 1.046], [1.644, 1.136], [1.866, 1.211], [2.061, 1.265], [2.273, 1.299], [2.487, 1.316], [2.632, 1.321], [2.924, 1.321], [3.213, 1.286], [3.472, 1.227], [3.648, 1.174], [3.712, 1.138], [3.702, 1.122], [3.563, 1.088], [3.205, 1.038], [2.882, 1.008], [2.506, 0.982], [2.150, 0.950], [1.784, 0.923], [1.595, 0.915], [1.375, 0.934]], 0.006)
}

fn fuel_door(p: Vec3) -> f32 {
    let q = r(p);
    if q.y < 0.5 || q.x < 3.5 { return 1.0; }
    poly(Vec2::new(q.x, q.z), &[[3.700, 1.020], [3.878, 1.024], [3.908, 0.950], [3.866, 0.903], [3.755, 0.890], [3.685, 0.932]], 0.030)
}

fn gate_side(x: f32) -> f32 {
    glide(&[[3.40, 0.455], [3.476, 0.462], [3.90, 0.515], [4.15, 0.543], [4.40, 0.541], [4.47, 0.533], [4.60, 0.533]], x)
}

fn gate(p: Vec3) -> f32 {
    let q = r(p);
    if q.x < 3.40 || q.z < 0.60 { return 1.0; }
    let stern = poly(Vec2::new(q.y, q.z), &[[-0.3, 0.703], [0.138, 0.697], [0.300, 0.692], [0.417, 0.690], [0.482, 0.704], [0.516, 0.753], [0.534, 0.863], [0.556, 0.888], [0.543, 0.990], [0.530, 1.066], [0.620, 1.120], [0.620, 1.600], [-0.3, 1.600]], 0.008);
    let top = (q.y - gate_side(q.x)).max(3.476 - q.x);
    if q.z > 1.090 || q.x < 4.38 { stern.max(top) } else { stern }
}

fn lip_at(y: f32) -> f32 {
    4.505 - 0.300 * y * y
}

fn gate_glass(p: Vec3) -> f32 {
    let q = r(p);
    if q.z < 0.95 { return 1.0; }
    (gate(p) + 0.012).max(q.x - lip_at(q.y))
}

/// The dark lamp panel across the tail, and its wings on the corners.
fn stern_band(p: Vec3) -> f32 {
    let q = r(p);
    if q.x < 4.0 { return 1.0; }
    (0.892 + 0.018 * ease(0.55, 0.0, q.y) - q.z).max(4.40 - q.x)
}

fn wing_lamp(p: Vec3) -> f32 {
    let q = r(p);
    if q.x < 4.05 || q.y < 0.48 { return 1.0; }
    poly(Vec2::new(q.y, q.z), &[[0.500, 1.072], [0.560, 1.052], [0.616, 1.021], [0.672, 0.972], [0.718, 0.864], [0.762, 0.695], [0.752, 0.700], [0.694, 0.853], [0.650, 0.868], [0.557, 0.874], [0.500, 0.874]], 0.002)
}

fn red(p: Vec3) -> f32 {
    let q = r(p);
    if q.x < 4.05 { return 1.0; }
    let low = glide(&[[0.0, 0.966], [0.200, 0.965], [0.329, 0.960], [0.445, 0.938], [0.541, 0.939], [0.692, 0.930], [0.76, 0.925]], q.y);
    let high = glide(&[[0.0, 0.978], [0.329, 0.979], [0.445, 0.977], [0.541, 0.974], [0.672, 0.963], [0.76, 0.955]], q.y);
    (low - q.z).max(q.z - high).max(q.y - 0.686 + 0.5 * (q.z - 0.945))
}

fn skirt(p: Vec3) -> f32 {
    let q = r(p);
    if q.x < 3.78 { return 1.0; }
    (q.z - glide(&[[3.78, 0.696], [3.859, 0.716], [4.124, 0.785], [4.317, 0.835], [4.380, 0.868], [4.440, 0.874], [4.70, 0.874]], q.x)) * 0.9
}

fn valance(p: Vec3) -> f32 {
    let q = r(p);
    if q.x < 4.10 { return 1.0; }
    poly(Vec2::new(q.y, q.z), &[[-0.3, 0.566], [0.200, 0.562], [0.355, 0.548], [0.400, 0.520], [0.551, 0.404], [0.744, 0.351], [0.786, 0.268], [0.670, 0.286], [0.392, 0.297], [0.252, 0.307], [-0.3, 0.312]], 0.005)
}

fn recess(p: Vec3) -> f32 {
    let q = r(p);
    if q.x < 4.10 { return 1.0; }
    poly(Vec2::new(q.y, q.z), &[[-0.3, 0.505], [0.224, 0.505], [0.290, 0.492], [0.357, 0.414], [0.386, 0.338], [0.200, 0.352], [-0.3, 0.360]], 0.012)
}

fn reflector(p: Vec3) -> f32 {
    let q = r(p);
    if q.x < 4.10 { return 1.0; }
    poly(Vec2::new(q.y, q.z), &[[0.746, 0.354], [0.702, 0.385], [0.546, 0.406], [0.578, 0.370]], 0.003)
}

fn side_red(p: Vec3) -> f32 {
    let q = r(p);
    if q.x < 3.9 || q.y < 0.6 { return 1.0; }
    poly(Vec2::new(q.x, q.z), &[[4.022, 0.580], [4.044, 0.586], [4.104, 0.436], [4.085, 0.437]], 0.003)
}

fn press(p: Vec3) -> f32 {
    let q = r(p);
    let a = opening(p, 0.040);
    let mut all = if q.y > 0.6 { 0.004 * ease(0.050, 0.010, a) } else { 0.0 };
    if q.x < 1.10 && q.z > 0.70 {
        // two soft crests run up the hood, with a hollow between them
        let crest = glide(&[[0.17, 0.382], [0.51, 0.451], [0.91, 0.460], [1.10, 0.470]], q.x);
        let d = q.y - crest;
        all += 0.010 * (1.0 / (1.0 + (d / if d < 0.0 { 0.12 } else { 0.07 }).powi(2))) * ease(0.10, 0.24, q.x) * ease(1.02, 0.85, q.x);
    }
    if q.x < 0.80 {
        all += -0.004 * ease(0.001, -0.006, headlamp(p)) - 0.010 * ease(0.001, -0.008, grille(p)) + 0.006 * ease(0.001, -0.012, mask(p)) - 0.022 * ease(0.001, -0.014, mouth(p)) - 0.012 * ease(0.001, -0.010, wedge(p)) - 0.002 * ease(0.001, -0.004, marker(p));
    }
    // the doors are hollowed along their feet, the hollow rising to the rear
    if q.y > 0.7 && (1.30..3.40).contains(&q.x) {
        let line = 0.300 + 0.085 * ease(1.55, 3.10, q.x);
        all += -0.015 * ease(line + 0.055, line - 0.035, q.z) * ease(line - 0.150, line - 0.080, q.z) * ease(1.45, 1.90, q.x) * ease(3.38, 3.10, q.x);
    }
    if q.x > 4.0 {
        all += -0.004 * ease(0.001, -0.005, wing_lamp(p)) + 0.004 * ease(0.001, -0.010, valance(p)) - 0.034 * ease(0.001, -0.030, recess(p)) - 0.002 * ease(0.001, -0.004, reflector(p));
        // the tail falls in under the lamp band
        if q.y < 0.62 { all += -0.012 * ease(0.955, 0.905, q.z) * ease(0.700, 0.800, q.z) * ease(0.62, 0.52, q.y); }
    }
    all
}

const BONES: Frame = Frame {
    rail: [0.150, 0.455, 0.475],
    box_: [0.042, 0.060, 2.6],
    fire: 1.150,
    cowl: [1.200, 0.905],
    floor: 0.235,
    sill: [1.480, 3.200, 0.772, 0.250],
    kick: 3.060,
    bed: 0.500,
    end: 4.470,
    well: [4.200, 0.100, 0.0],
    tunnel: [0.130, 0.135, 0.0],
    seats: [1.880, 2.280],
    tower: [0.990, 0.560, 0.800],
    brace: [0.265, 0.290, 0.660, 0.570],
    hinge: &[[1.500, 0.290], [1.482, 0.620], [1.500, 0.890]],
    centre: &[[2.545, 0.285], [2.528, 0.640], [2.545, 0.970], [2.612, 1.278]],
    back: &[[3.320, 0.430], [3.440, 0.680], [3.640, 0.930], [3.600, 1.080], [3.505, 1.180]],
    pillar: &[[1.400, 0.945], [1.560, 1.045], [1.800, 1.140], [2.020, 1.222]],
    gutter: &[[2.015, 1.228], [2.350, 1.276], [2.700, 1.292], [3.000, 1.282], [3.430, 1.205]],
    bows: &[2.080, 2.640, 3.400],
    bow_wide: 0.460,
    arch: [0.362, 0.370],
    heavy: 1.06,
};

const ENGINE: Four = Four { at: Vec3::new(-0.170, 0.380, 0.100), across: true, lean: 0.14, size: 0.96, cover: Finish::Black, iron: false };

// ---- the outside ----

fn panels(b: &mut Bench) {
    let (mild, soft) = (mild(), plastic());
    let o = &SHAPE;
    let skin = o.skin(0.0098, press).drop(arch);
    let lip = |p: Vec3| opening(p, 0.040);
    b.stage = 9;
    fam::lid(b, "hood", skin.keep(|p| hood(p) + GAP), hood, |p| { let q = r(p); ((q.y - 0.10 - 0.42 * (q.x - 0.20)).abs() - 0.036).min((q.x - 0.90).abs() - 0.040) }, [8.0, 5.0]);

    b.stage = 10;
    let front = skin.keep(|p| cover(p) + GAP).drop(|p| hood(p) - GAP).drop(headlamp).drop(marker).drop(lip);
    b.sheet("front bumper cover", fold(front.drop(mask).drop(grille).weld(0.0016), 0.003, 0.014).both(), Finish::Paint, 3.0, 5.6, &soft);
    nose_fittings(b, &skin, &front);

    let rest = skin.drop(|p| cover(p) - GAP).drop(|p| hood(p) - GAP).drop(headlamp).drop(cowl).drop(screen).drop(lip)
        .drop(|p| front_door(p) - GAP).drop(|p| rear_door(p) - GAP).drop(|p| gate(p) - GAP);
    b.stage = 7;
    let wing = |p: Vec3| { let q = r(p); (q.x - glide(&[[0.17, 1.462], [0.254, 1.447], [0.364, 1.434], [0.530, 1.417], [0.692, 1.407], [0.803, 1.417], [0.887, 1.432], [0.935, 1.452], [1.05, 1.470]], q.z)).max(q.z - 0.965).max(0.55 - q.y).max(-band(p)) };
    b.sheet("front wing ~", fold(rest.keep(|p| wing(p) + GAP), 0.002, 0.012), Finish::Paint, 0.8, 3.6, &mild);

    b.stage = 4;
    let shell = rest.drop(|p| wing(p) - GAP).drop(quarter).drop(|p| wing_lamp(p) - 0.001).drop(|p| skirt(p) - GAP);
    let mid = |p: Vec3| { let q = r(p); (q.y - 0.500).max(1.15 - q.z) };
    b.sheet("roof", fold(shell.keep(mid), 0.002, 0.012).both(), Finish::Paint, 0.8, 13.5, &mild);
    b.rides("headlining", skin.keep(|p| { let q = r(p); (q.y - 0.500).max(1.15 - q.z).max(2.060 - q.x).max(q.x - 3.42) }).offset(-0.038).both(), Finish::Lining, 2.8, "roof");
    let side = shell.drop(mid);
    b.sheet("body side ~", fold(side.clone(), 0.002, 0.014), Finish::Paint, 0.9, 25.0, &mild);
    b.rides("body side dark band ~", side.keep(band).offset(0.0012), Finish::Moulded, 0.3, "body side ~");
    b.rides("fuel door line left", bead(&rim_of(&skin.keep(fuel_door), 120), 0.0016, 0.0010, true), Finish::Black, 0.05, "body side left");

    // dark lips round the wheels
    b.stage = 10;
    let lips = skin.keep(|p| lip(p) + 0.0006).drop(marker).drop(side_red);
    for (n, f, on) in [("front", true, "front wing ~"), ("rear", false, "body side ~")] {
        let m = lips.keep(move |p| if f { r(p).x - 2.0 } else { 2.0 - r(p).x });
        b.sheet(&format!("{n} wheel arch moulding ~"), m.offset(0.0030).hem(0.002, 0.012, |_| true), Finish::Moulded, 2.5, 0.9, &soft);
        b.weld(&format!("{n} wheel arch moulding ~"), on, 0.030, 0.07, 0.8);
    }

    b.stage = 5;
    fam::glaze(b, "windscreen", skin.keep(screen).both(), "roof", 6.0, 13.5, 0.0060, true);
    let edge = |m: Mesh, f: fn(Vec3) -> f32, w: f32| m.keep(move |p| -(f(p) + w)).offset(-0.0064);
    b.rides("windscreen dark edge", edge(skin.keep(screen), screen, 0.030).both(), Finish::Black, 0.1, "windscreen");
    b.sheet("cowl louvre", skin.keep(cowl).offset(-0.010).both(), Finish::Black, 2.5, 1.3, &soft);
    fam::pane(b, "quarter glass ~", skin.keep(quarter), "body side ~", 4.0, 1.3, 0.0045, Finish::Smoked, &toughened());
    b.weld("quarter glass ~", "body side ~", 0.035, 0.04, 2.0);
    doors(b, &skin);
    rear(b, &skin);
}

fn nose_fittings(b: &mut Bench, skin: &Mesh, front: &Mesh) {
    let soft = plastic();
    let o = &SHAPE;
    let on = "front bumper cover";
    b.stage = 10;
    let low = front.keep(|p| mask(p) - 0.0006).drop(mouth).drop(wedge);
    b.sheet("front lower grille", low.weld(0.0016).offset(0.0010).hem(0.002, 0.012, |p| p.x > 1e-4).both(), Finish::Moulded, 2.8, 2.6, &soft);
    b.weld("front lower grille", on, 0.030, 0.06, 0.8);
    let back = |m: Mesh, d: f32| m.map(move |p| p - Vec3::Z * d);
    b.rides("front lower grille backing", back(front.keep(|p| mouth(p) - 0.022), 0.026).both(), Finish::Black, 0.4, "front lower grille");
    // four slats, bowed like the nose
    let slats = (0..4).fold(Mesh::default(), |g, i| {
        let z = 0.312 + 0.0265 * i as f32;
        let w = glide(&[[0.312, 0.485], [0.352, 0.455], [0.392, 0.380]], z);
        g.with(&bead(&(0..=50).map(|k| { let y = w * (k as f32 / 25.0 - 1.0); let p = o.nose(y.abs(), z, -0.012); Vec3::new(y, p.y, p.z) }).collect::<Vec<_>>(), 0.0120, 0.0034, false))
    });
    b.rides("front lower grille slats", slats, Finish::Black, 0.6, "front lower grille");
    b.rides("front lower grille wedge ~", back(front.keep(|p| wedge(p) - 0.003), 0.012), Finish::Black, 0.1, "front lower grille");
    b.rides("upper grille backing", back(front.keep(|p| grille(p) - 0.003), 0.030).both(), Finish::Black, 0.3, on);
    b.rides("upper grille slats", (0..2).fold(Mesh::default(), |g, i| { let z = 0.583 + 0.016 * i as f32; let w = 0.325 + 0.03 * i as f32; g.with(&bead(&(0..=40).map(|k| { let y = w * (k as f32 / 20.0 - 1.0); let p = o.nose(y.abs(), z, -0.008); Vec3::new(y, p.y, p.z) }).collect::<Vec<_>>(), 0.0100, 0.0022, false)) }), Finish::Black, 0.2, on);
    b.rides("camera block", boxed(o.nose(0.0, 0.593, -0.010), [0.060, 0.020, 0.012], 0.006), Finish::Black, 0.2, on);
    b.rides("tow eye cap line left", bead(&(0..48).map(|i| { let (s, k) = (i as f32 / 48.0 * TAU).sin_cos(); let f = |v: f32| v.signum() * v.abs().powf(0.5); o.nose(0.532 + 0.032 * f(k), 0.464 + 0.026 * f(s), 0.0003) }).collect::<Vec<_>>(), 0.0012, 0.0008, true), Finish::Black, 0.02, on);
    b.rides("parking eyes ~", [[0.398f32, 0.471f32], [0.695, 0.510]].iter().fold(Mesh::default(), |g, k| g.with(&turned(o.nose(k[0], k[1], 0.0), Vec3::new(0.35, 0.0, 1.0), &[[0.0, 0.010], [0.0012, 0.009], [0.0016, 0.0]], 24))), Finish::Black, 0.05, on);
    // a plain oval stands where others wear a badge
    let m = o.nose(0.0, 0.676, 0.0);
    let n = Vec3::new(0.0, 0.62, 0.78).normalize();
    b.rides("nose oval", turned(Vec3::ZERO, Vec3::Z, &[[0.0, 0.050], [0.004, 0.0495], [0.0065, 0.044], [0.0070, 0.0]], 64).map(|p| Vec3::new(p.x, p.y * 0.68, p.z)).turned(Quat::from_rotation_arc(Vec3::Z, n)).moved(m - n * 0.001), Finish::Silver, 0.1, on);

    b.stage = 9;
    let lens = skin.keep(|p| headlamp(p) + 0.0010);
    b.sheet("headlamp ~", lens.clone().offset(-0.0004).hem(0.0014, 0.012, |_| true), Finish::LampGlass, 3.0, 2.9, &soft);
    let deep = |p: Vec3| { let k = (headlamp(p) / -0.014).clamp(0.0, 1.0).sqrt(); p + Vec3::new(-0.35, -0.30, -0.90) * (0.006 + 0.026 * k) };
    b.rides("headlamp shell ~", lens.clone().map(deep), Finish::Dial, 0.8, "headlamp ~");
    // light runs along the inner edge of the bracket, over the upper arm and back below
    let run = lens.keep(|p| { let q = r(p); let d = headlamp(p); let near = (-(d + 0.0135)).max(d + 0.0050); near.max(0.715 - q.z).max(0.50 - q.y).max(q.x - 0.62).max(q.y - 0.765) });
    b.rides("running light ~", run.offset(-0.0035), Finish::White, 0.1, "headlamp ~");
    let blink = lens.keep(|p| { let q = r(p); rounded(Vec2::new(q.y - 0.470, q.z - 0.630 - 0.10 * (q.y - 0.47)), Vec2::new(0.085, 0.0055), 0.004) });
    b.rides("turn lamp ~", blink.offset(-0.0040), Finish::Silver, 0.05, "headlamp ~");
    let aim = Vec3::new(0.20, 0.0, 1.0).normalize();
    let eye = o.nose(0.715, 0.690, -0.026);
    b.rides("headlamp beam ~", boxed(Vec3::ZERO, [0.036, 0.018, 0.010], 0.006).turned(Quat::from_rotation_arc(Vec3::Z, aim)).moved(eye), Finish::Dial, 0.2, "headlamp ~");
    b.rides("headlamp beam lens ~", turned(eye + aim * 0.008, aim, &[[0.0, 0.0165], [0.006, 0.0155], [0.010, 0.010], [0.012, 0.0]], 32), Finish::LampGlass, 0.1, "headlamp ~");
    let m = skin.keep(|p| marker(p) + 0.0006);
    b.rides("side marker reflector ~", m.clone().offset(0.0006), Finish::White, 0.05, "headlamp ~");
    b.rides("side marker lamp ~", m.offset(0.0016).hem(0.0010, 0.004, |_| true), Finish::AmberLens, 0.1, "headlamp ~");
    b.weld("headlamp ~", "front wing ~", 0.035, 0.06, 1.0);
    b.weld("headlamp ~", on, 0.030, 0.06, 1.0);

    b.stage = 8;
    fam::bumper(b, o, "front", [[0.085, 0.0], [0.130, 0.34], [0.265, 0.60]], 0.480, [0.028, 0.056], 2.4, -0.060, "front rail ~", [0.150, 0.455]);
    b.weld(on, "front wing ~", 0.05, 0.08, 0.8);
    b.weld(on, "wheel arch liner ~", 0.09, 0.10, 0.5);
}

fn doors(b: &mut Bench, skin: &Mesh) {
    let o = &SHAPE;
    for (n, f, w, x, z, latch, kg) in [
        ("front door", front_door as fn(Vec3) -> f32, front_window as fn(Vec3) -> f32, [1.500f32, 2.445f32], [0.310f32, 0.905f32], "centre post ~", [15.0f32, 3.4f32]),
        ("rear door", rear_door, rear_window, [2.550, 3.330], [0.330, 0.950], "rear post ~", [12.5, 3.0]),
    ] {
        let s = skin.keep(move |p| f(p) + GAP).drop(w);
        fam::door(b, o, Leaf { name: n, skin: s.clone(), glass: skin.keep(w), x, z, kg, hinge: if n == "front door" { "hinge post ~" } else { "centre post ~" }, latch, backward: false, casing: Finish::Black, pane: if n == "front door" { Finish::Pane } else { Finish::Smoked }, winder: false });
        b.rides(&format!("{n} dark band ~"), s.keep(band).offset(0.0012), Finish::Moulded, 0.3, &format!("{n} ~"));
    }
    let bar = |a: [f32; 2], z: [f32; 2]| { let l: Vec<Vec3> = (0..=14).map(|i| { let t = i as f32 / 14.0; o.side(a[0] + (z[0] - a[0]) * t, a[1] + (z[1] - a[1]) * t, 0.0005) }).collect(); bead(&l, 0.0100, 0.0045, false) };
    b.rides("front door glass bar ~", bar([1.704, 0.950], [1.756, 1.126]), Finish::Black, 0.3, "front door ~");
    b.rides("rear door glass bar ~", bar([3.228, 1.055], [3.263, 1.258]), Finish::Black, 0.3, "rear door ~");
    // the front handle is pulled; the rear one is a pocket in the dark of the post
    let s = |x: f32, z: f32, out: f32| o.side(x, z, out);
    let grip = path(&[s(2.216, 0.858, 0.004), s(2.250, 0.860, 0.022), s(2.340, 0.863, 0.028), s(2.430, 0.861, 0.024), s(2.462, 0.859, 0.004)], 0.010);
    b.rides("front door handle ~", Mesh::sweep(&grip, &ellipse(0.0065, 0.0140, 18), true, false, |_| Vec3::Y, bullet), Finish::Paint, 0.3, "front door ~");
    b.rides("front door handle dish ~", Mesh::grid(20, 48, |a, t| { let (k, u) = (t * TAU).sin_cos(); let f = |v: f32, e: f32| v.signum() * v.abs().powf(e); s(2.330 + 0.085 * a * f(u, 0.8), 0.872 + 0.030 * a * f(k, 0.85), 0.0012) }), Finish::Under, 0.05, "front door ~");
    let pocket = |p: Vec3| { let q = r(p); if q.y < 0.35 || q.z < 0.9 { 1.0 } else { poly(Vec2::new(q.x, q.z), &[[3.405, 1.206], [3.470, 1.194], [3.502, 1.112], [3.446, 1.098]], 0.010) } };
    let hole = skin.keep(pocket);
    b.rides("rear door handle pocket ~", hole.clone().offset(0.0018), Finish::Black, 0.1, "rear door ~");
    b.rides("rear door handle ~", hole.keep(|p| 3.468 - r(p).x + 0.35 * (1.15 - r(p).z)).offset(0.0060).hem(0.001, 0.004, |_| true), Finish::Dial, 0.1, "rear door ~");
    let m = c(1.700, 0.925, 0.998);
    fam::mirror(b, "front door ~", m, c(1.700, 0.800, 0.928), Vec3::new(0.098, 0.066, 0.092), 0.62, Finish::Dial);
    b.rides("mirror turn lamp ~", bead(&(0..=14).map(|i| { let a = -0.05 + 1.55 * i as f32 / 14.0; m + Vec3::new(0.099 * a.sin(), 0.002, 0.093 * a.cos()) }).collect::<Vec<_>>(), 0.0030, 0.0040, false), Finish::White, 0.05, "front door ~");
}

fn rear(b: &mut Bench, skin: &Mesh) {
    let (mild, soft) = (mild(), plastic());
    let o = &SHAPE;
    b.stage = 8;
    let g = skin.keep(|p| gate(p) + GAP);
    let metal = g.drop(gate_glass);
    b.sheet("tailgate", fold(metal.clone(), 0.002, 0.014).both(), Finish::Paint, 0.9, 12.0, &mild);
    b.rides("tailgate dark band", metal.keep(stern_band).offset(0.0011).both(), Finish::Dial, 0.2, "tailgate");
    let ribs = |p: Vec3| (-(gate(p) + 0.065)).max(gate(p) + 0.012);
    b.sheet("tailgate frame", g.clone().offset(-0.022).keep(|p| ribs(p).min(4.42 - r(p).x).max(gate(p) + 0.012)).hem(0.004, 0.006, |p| p.x.abs() > 1e-4).both(), Finish::Under, 0.9, 9.0, &mild);
    b.weld("tailgate frame", "tailgate", 0.040, 0.045, 4.0);
    fam::pane(b, "rear window", g.clone().keep(gate_glass).both(), "tailgate frame", 4.0, 11.0, 0.0010, Finish::Smoked, &toughened());
    b.weld("rear window", "tailgate", 0.040, 0.05, 2.0);
    b.weld("rear window", "tailgate frame", 0.040, 0.05, 2.0);
    b.rides("rear window dark edge", g.keep(gate_glass).keep(|p| { let q = r(p); -(gate_glass(p) + 0.050).max(3.580 - q.x) }).offset(-0.0056).both(), Finish::Black, 0.1, "rear window");
    // the lip that throws the air off the glass, black, with the high lamp under it
    let lipped = |s: f32, t: f32| {
        let v = t * 2.0 - 1.0;
        let y = 0.528 * v;
        let (a, e) = (o.top(lip_at(y) - 0.004, y, 0.0025), tail(y.abs(), 1.08));
        let tip = c(e + 0.016, y, a.y - 0.016);
        let under = o.tail(y, 1.050, 0.0025);
        if s < 0.5 { a.lerp(tip, s * 2.0) + Vec3::Y * 0.004 * (s * 2.0 * PI).sin() } else { tip.lerp(under, s * 2.0 - 1.0) }
    };
    b.rides("tailgate lip", Mesh::grid(16, 90, lipped), Finish::Dial, 1.2, "tailgate");
    b.rides("third brake lamp", Mesh::grid(4, 30, |s, t| lipped(0.60 + 0.16 * s, 0.5 + 0.13 * (t * 2.0 - 1.0)) - Vec3::Z * 0.0018), Finish::RedLens, 0.1, "tailgate");

    b.stage = 4;
    b.sheet("tail post ~", { let k: Vec<Vec3> = [[4.300f32, 0.500f32, 0.560f32], [4.330, 0.540, 0.780], [4.330, 0.560, 0.960], [4.200, 0.570, 1.080], [3.900, 0.550, 1.170], [3.560, 0.520, 1.240]].iter().map(|p| c(p[0], p[1], p[2])).collect(); beam(&k, 0.022, 0.026) }, Finish::Under, 1.4, 6.2, &hot());
    for (on, reach, kn) in [("tail wall", 0.20, 8.0), ("body side ~", 0.10, 7.0), ("rear header", 0.20, 8.0), ("rear post ~", 0.14, 7.0)] {
        b.weld("tail post ~", on, reach, 0.045, kn);
    }
    b.bolt("tailgate frame", "rear header", c(3.500, 0.360, 1.315), 11.0);
    b.bolt_once("tailgate", "tail wall", c(4.520, 0.0, 0.715), 14.0);

    // red from corner to corner in a thread, broad at its ends
    b.stage = 9;
    let wing = skin.keep(|p| wing_lamp(p) + 0.001);
    b.sheet("tail lamp ~", wing.clone().offset(0.0026).hem(0.0014, 0.012, |_| true), Finish::Dial, 3.0, 1.1, &soft);
    b.weld("tail lamp ~", "body side ~", 0.035, 0.05, 1.5);
    for (n, m, on) in [("tail lamp", wing.keep(red), "tail lamp ~"), ("tailgate lamp", metal.keep(red), "tailgate")] {
        let both = n == "tailgate lamp";
        let set = |m: Mesh| if both { m.both() } else { m };
        let s = if both { "" } else { " ~" };
        b.rides(&format!("{n} reflector{s}"), set(m.clone().offset(0.0034)), Finish::White, 0.1, on);
        b.rides(&format!("{n} glow{s}"), set(m.offset(0.0046)), Finish::RedLens, 0.1, on);
    }
    b.rides("reversing lamp ~", wing.keep(|p| { let q = r(p); (0.885 - q.z).max(q.z - 0.909).max(0.562 - q.y).max(q.y - 0.703 + 0.3 * (q.z - 0.89)) }).offset(0.0040), Finish::LampGlass, 0.1, "tail lamp ~");
    b.rides("reversing lamp shell ~", wing.keep(|p| { let q = r(p); (0.885 - q.z).max(q.z - 0.909).max(0.562 - q.y).max(q.y - 0.703 + 0.3 * (q.z - 0.89)) }).offset(0.0032), Finish::Alloy, 0.1, "tail lamp ~");

    b.stage = 10;
    let walls = skin.drop(|p| gate(p) - GAP).drop(|p| opening(p, 0.040)).drop(|p| wing_lamp(p) - 0.001);
    let cover = walls.keep(|p| skirt(p) + GAP);
    b.sheet("rear bumper cover", fold(cover.drop(valance), 0.003, 0.014).both(), Finish::Paint, 3.0, 5.8, &soft);
    let dark = cover.keep(|p| valance(p) - 0.0006);
    b.sheet("rear bumper valance", dark.clone().offset(0.0008).hem(0.002, 0.010, |p| p.x > 1e-4).both(), Finish::Moulded, 2.8, 2.2, &soft);
    b.weld("rear bumper valance", "rear bumper cover", 0.030, 0.06, 0.8);
    b.rides("rear reflector backing ~", cover.clone().keep(reflector).offset(0.0020), Finish::White, 0.05, "rear bumper cover");
    b.rides("rear reflector ~", cover.keep(reflector).offset(0.0030).hem(0.001, 0.003, |_| true), Finish::RedLens, 0.1, "rear bumper cover");
    b.rides("rear side marker backing ~", skin.keep(side_red).offset(0.0040), Finish::White, 0.02, "rear bumper cover");
    b.rides("rear side marker ~", skin.keep(side_red).offset(0.0050).hem(0.001, 0.003, |_| true), Finish::RedLens, 0.05, "rear bumper cover");
    b.rides("rear plate", boxed(Vec3::ZERO, [0.152, 0.052, 0.0012], 0.001).turned(Quat::from_rotation_x(0.10)).moved(c(tail(0.0, 0.430) - 0.006, 0.0, 0.432)), Finish::White, 0.2, "rear bumper valance");
    b.rides("rear parking eyes ~", [0.25f32, 0.60].iter().fold(Mesh::default(), |g, y| g.with(&turned(o.tail(*y, 0.590, 0.0005), Vec3::new(0.2, 0.0, -1.0), &[[0.0, 0.010], [0.0012, 0.009], [0.0016, 0.0]], 24))), Finish::Black, 0.05, "rear bumper cover");
    b.stage = 8;
    fam::bumper(b, o, "rear", [[4.520, 0.0], [4.490, 0.34], [4.400, 0.58]], 0.490, [0.024, 0.048], 1.9, 0.0, "tail wall", [4.470, 0.430]);
    b.weld("rear bumper cover", "rear bumper beam", 0.16, 0.16, 1.0);
    b.weld("rear bumper cover", "body side ~", 0.05, 0.08, 0.8);
    b.weld("rear bumper cover", "tail wall", 0.22, 0.10, 1.0);

    let f = o.top(3.390, 0.0, 0.0);
    b.rides("roof fin", Mesh::grid(24, 30, |s, t| { let v = t * 2.0 - 1.0; let h = 0.070 * s.powf(1.2) * ease(1.0, 0.86, s); f + Vec3::new(0.046 * v * (1.0 - 0.45 * s), h * (1.0 - v.abs().powf(2.2)) - 0.004 - 0.014 * s, 0.120 - 0.150 * s - 0.018 * (1.0 - v.abs()) * s) }), Finish::Paint, 0.2, "roof");
    let sill = skin.keep(|p| { let q = r(p); (q.z - 0.252).max(1.462 - q.x).max(q.x - 3.255).max(0.70 - q.y) });
    b.rides("sill skirt ~", sill.offset(0.0004).hem(0.001, 0.020, |_| true), Finish::Paint, 2.0, "sill ~");
}

// ---- what carries it ----

fn works(b: &mut Bench) {
    let o = &SHAPE;
    let e = ENGINE;
    b.stage = 4;
    fam::four(b, e);
    fam::transaxle(b, o, e, 88.0);
    fam::bay(b, &Bay {
        radiator: c(0.255, 0.0, 0.455),
        half: [0.330, 0.170],
        fans: 2,
        hoses: [Vec3::new(0.060, 0.640, 0.230), Vec3::new(0.030, 0.420, 0.180)],
        battery: c(0.930, 0.440, 0.660),
        air: c(0.560, -0.420, 0.660),
        inlet: e.p(0.240, 0.230, 0.0),
        booster: c(1.140, 0.360, 0.800),
        washer: c(0.440, 0.560, 0.540),
        coolant: c(0.560, -0.180, 0.700),
        fuses: c(0.660, 0.470, 0.690),
    });
    // the electronics that feed the two motors ride on their case; orange cables run aft
    let q = e.p(0.0, 0.0, -0.330);
    let box_ = Vec3::new(q.x + 0.030, 0.655, q.z + 0.020);
    b.inner("inverter", boxed(box_, [0.115, 0.062, 0.135], 0.014).with(&(0..6).fold(Mesh::default(), |g, i| g.with(&boxed(box_ + Vec3::new(-0.090 + 0.036 * i as f32, 0.064, 0.0), [0.004, 0.006, 0.115], 0.002)))).with(&boxed(box_ - Vec3::Y * 0.090, [0.070, 0.040, 0.080], 0.012)), Finish::Silver, 14.0, "engine");
    let run = |d: f32| path(&[box_ + Vec3::new(0.02 + d, -0.020, -0.130), c(1.150, 0.170 + d, 0.440), c(1.360, 0.150 + d, 0.200), c(1.700, 0.150 + d, 0.190), c(2.700, 0.160 + d, 0.190), c(2.860, 0.180 + d, 0.300)], 0.03);
    b.rides("high voltage cables", [1.700f32, 2.650].iter().fold(Mesh::tube(&run(0.0), 0.0085, 14).with(&Mesh::tube(&run(0.026), 0.0085, 14)), |m, x| m.with(&boxed(c(*x, 0.170, 0.200), [0.028, 0.014, 0.012], 0.004))), Finish::Amber, 5.0, "front floor");
    b.stage = 3;
    fam::struts(b, o, &BONES, [c(0.960, 0.360, 0.215), c(1.180, 0.370, 0.215)], c(1.170, 0.0, 0.310), 0.150);
    fam::cradle(b, o, [0.700, 1.230], 0.205, 0.370);
    fam::mounts(b, o, &BONES, e, 1.230, 0.205);
    b.stage = 3;
    fam::rear_links(b, o, &BONES, c(3.800, 0.540, 0.790), 0.140);
    b.stage = 4;
    fam::exhaust(b, &[e.p(-0.150, -0.060, -0.030), c(1.200, 0.0, 0.225), c(1.420, 0.0, 0.265), c(2.700, 0.0, 0.265), c(3.100, 0.020, 0.300), c(3.500, 0.050, 0.440), c(3.950, 0.060, 0.430), c(4.180, 0.060, 0.350)], 0.0230, Some([c(1.480, 0.0, 0.268), c(1.740, 0.0, 0.268)]), [c(4.230, 0.330, 0.330), c(4.230, -0.330, 0.330)], [0.095, 0.075], &[c(4.250, -0.320, 0.330), c(4.330, -0.400, 0.290), c(4.400, -0.420, 0.225)]);
    b.bolt_once("silencer", "rear rail left", c(4.230, 0.330, 0.400), 3.0);
    b.bolt("exhaust pipe", "front floor", c(1.900, 0.0, 0.300), 3.0);
    fam::tank(b, c(3.180, -0.030, 0.330), [0.420, 0.085, 0.150], c(3.800, 0.752, 0.950), 39.0);
    b.bolt("fuel tank", "rear floor", c(3.080, 0.200, 0.400), 12.0);
    b.stage = 5;
    b.lump("hybrid battery", boxed(c(2.880, 0.0, 0.345), [0.470, 0.085, 0.130], 0.012).with(&(0..14).fold(Mesh::default(), |g, i| g.with(&boxed(c(2.880, -0.420 + 0.0646 * i as f32, 0.434), [0.006, 0.005, 0.118], 0.002)))), Finish::Silver, 32.0, "hybrid battery");
    b.inner("hybrid battery fan", boxed(c(2.820, 0.560, 0.330), [0.070, 0.055, 0.070], 0.025), Finish::Black, 2.0, "hybrid battery");
    for y in [0.320, 0.120] { b.bolt("hybrid battery", "rear floor", c(2.880, y, 0.260), 12.0); }

    // dark covers with five broad blades over steel wheels
    let (rim, _) = crate::works::steel_wheel(SHAPE.tyre.bead, 0.088, 10, [0.0170, 0.0220], 5);
    let step = TAU / 5.0;
    let cover = Mesh::grid(46, 280, |s, t| {
        let rad = 0.030 + 0.180 * s;
        let w = t * TAU;
        let k = ((w / step).rem_euclid(1.0) - 0.5) * 2.0;
        // broad in the middle of its length, one edge straighter than the other
        let blade = glide(&[[0.0, 0.98], [0.060, 0.94], [0.090, 0.72], [0.120, 0.60], [0.190, 0.44]], rad) * (1.0 + 0.10 * k.signum() * ease(0.08, 0.16, rad));
        let hole = ease(blade, blade + 0.06, k.abs()) * ease(0.062, 0.072, rad) * ease(0.193, 0.187, rad);
        let ridge = 0.012 * (1.0 - (k / blade - 0.25).clamp(-1.0, 1.0).abs());
        let (n, m) = (t * TAU).sin_cos();
        Vec3::new(0.070 + 0.010 * ease(0.04, 0.12, rad) - 0.012 * ease(0.19, 0.21, rad) + ridge * ease(0.05, 0.09, rad) - 0.030 * hole, rad * m, rad * n)
    }).with(&turned(Vec3::X * 0.066, Vec3::X, &[[0.0, 0.034], [0.006, 0.033], [0.010, 0.028], [0.011, 0.0]], 40));
    let pits = Mesh::grid(20, 200, |s, t| {
        let rad = 0.100 + 0.080 * s;
        let (n, m) = (t * TAU).sin_cos();
        Vec3::new(0.0535, rad * m, rad * n)
    });
    fam::wheels(b, o, "rear ~ corner", &rim, Finish::Black, &[("cover", &cover, Finish::Moulded), ("cover shade", &pits, Finish::Black)], [9.5, 9.5]);
}

// ---- the inside ----

fn inside(b: &mut Bench) {
    let soft = plastic();
    let o = &SHAPE;
    let f = &BONES;
    b.stage = 5;
    let (sx, sy, sh) = (2.060, 0.365, 0.500);
    fam::chair(b, o, &Chair { x: sx, y: sy, h: sh, floor: 0.275, wide: 0.258, tall: 0.585, bolster: 0.040, ribs: 0.0, cloth: Finish::Weave });
    for (i, x) in f.seats.into_iter().enumerate() {
        b.bolt("front seat runners ~", &format!("floor crossmember {}", i + 1), c(x, sy, 0.285), 14.0);
    }
    fam::whole_bench(b, o, 2.930, 0.520, [0.480, 0.540, 0.630], &[-0.36, 0.0, 0.36], Finish::Weave);
    b.lump("rear seat pan", boxed(c(2.900, 0.0, 0.452), [0.600, 0.012, 0.210], 0.008), Finish::Black, 6.0, "rear seat");
    for y in [0.350, 0.550] { b.bolt("rear seat pan", "rear crossmember", c(3.060, y, 0.455), 12.0); }

    let pan = |x0: f32, x1: f32, w: f32| Mesh::grid(((x1 - x0) / 0.03) as usize, 60, move |s, t| { let (x, y) = (x0 + (x1 - x0) * s, w * (t * 2.0 - 1.0)); c(x, y, fam::pan(f, x, y) + 0.016) });
    b.rides("front carpet", pan(1.215, 2.440, 0.725), Finish::Carpet, 14.0, "front floor");
    b.rides("rear carpet", pan(2.460, 2.740, 0.725), Finish::Carpet, 5.0, "rear floor");
    b.rides("load carpet", Mesh::grid(30, 50, |s, t| c(3.300 + 1.140 * s, 0.520 * (t * 2.0 - 1.0), f.bed + 0.050 + 0.030 * s)), Finish::Carpet, 7.0, "boot floor");
    b.rides("floor mat ~", Mesh::grid(20, 16, |s, t| { let (x, y) = (1.420 + 0.420 * s, 0.190 + 0.420 * t); c(x, y, fam::pan(f, x, y) + 0.024) }).hem(0.002, 0.004, |_| true), Finish::Carpet, 1.0, "front floor");
    b.rides("side casing ~", Mesh::grid(50, 24, |s, t| { let (x, z) = (3.660 + 0.640 * s, 0.560 + 0.440 * t); c(x, (o.wall(x, z, 0.100) - 0.16 * ease(0.65, 0.45, t)).max(0.545), z) }), Finish::Carpet, 4.0, "body side ~");
    b.rides("kick trim ~", Mesh::grid(24, 24, |s, t| { let (x, z) = (1.215 + 0.275 * s, 0.270 + 0.480 * t); c(x, 0.690 + 0.030 * s - 0.090 * (1.0 - s).powi(3), z) }), Finish::Black, 0.6, "hinge post ~");
    b.rides("sill trim ~", Mesh::grid(50, 10, |s, t| c(1.500 + 1.640 * s, 0.700 + 0.072 * t, 0.336 - 0.012 * (1.0 - t) - 0.03 * (1.0 - t).powi(6))), Finish::Cladding, 1.4, "sill ~");
    let post = |k: &'static [[f32; 2]], w: f32, d: f32| { let l = Curve::new(k); Mesh::grid(30, 8, move |s, t| { let [x, z] = l.at(l.len() * s); let x = x + w * (t - 0.5); c(x, o.wall(x, z, d + 0.010 * (1.0 - (2.0 * t - 1.0).powi(4))), z) }) };
    b.rides("post trim ~", post(&[[2.545, 0.380], [2.530, 0.700], [2.550, 0.970], [2.606, 1.240]], 0.110, 0.080), Finish::Black, 1.0, "centre post ~");
    b.rides("rear post trim ~", post(&[[3.660, 0.960], [3.610, 1.080], [3.530, 1.160]], 0.120, 0.085), Finish::Lining, 0.6, "rear post ~");
    b.rides("screen pillar trim ~", { let l = Curve::new(&[[1.420, 0.985], [1.600, 1.055], [1.800, 1.135], [2.030, 1.215]]); Mesh::grid(30, 6, move |s, t| { let [x, z] = l.at(l.len() * s); let (x, z) = (x + 0.030 * (t - 0.5), z - 0.060 * (t - 0.5)); c(x, o.wall(x, z, 0.066), z) }) }, Finish::Lining, 0.5, "screen pillar ~");
    b.rides("parcel cover", boxed(c(3.720, 0.0, 0.985), [0.500, 0.008, 0.300], 0.006), Finish::Carpet, 2.0, "rear wheelhouse ~");

    dash(b, &soft);
    helm(b);
    fam::pedals(b, "bulkhead", c(1.390, sy - 0.010, 0.440), false);
    b.lump("heater box", boxed(c(1.360, -0.060, 0.740), [0.300, 0.095, 0.080], 0.03), Finish::Black, 12.0, "heater box");
    b.bolt("heater box", "bulkhead", c(1.240, 0.140, 0.740), 5.0);
    b.rides("cabin mirror", boxed(c(1.900, 0.0, 1.205), [0.110, 0.030, 0.010], 0.009).with(&rod(c(1.890, 0.0, 1.220), c(1.850, 0.0, 1.280), 0.007)), Finish::Black, 0.4, "roof");
    b.rides("camera box", boxed(c(1.870, 0.0, 1.268), [0.060, 0.014, 0.050], 0.012), Finish::Black, 0.3, "roof");
    b.rides("sun visors", [-0.28f32, 0.28].iter().fold(Mesh::default(), |g, y| g.with(&boxed(Vec3::ZERO, [0.170, 0.070, 0.008], 0.007).turned(Quat::from_rotation_x(-1.22)).moved(c(2.060, *y, 1.300)))), Finish::Lining, 0.7, "roof");
    b.rides("roof lamp", boxed(c(2.180, 0.0, 1.342), [0.070, 0.010, 0.050], 0.008), Finish::LampGlass, 0.2, "roof");
    let loom = path(&[c(1.260, -0.480, 0.620), c(1.400, -0.640, 0.400), c(1.560, -0.690, 0.300), c(3.000, -0.690, 0.300)], 0.03);
    b.rides("wiring loom", Mesh::tube(&loom, 0.016, 14), Finish::Rubber, 14.0, "rear floor");
    let sh = |x: f32, z: f32, d: f32| c(x, o.wall(x, z, d), z);
    fam::belt(b, "front belt ~", "centre post ~", &[sh(2.570, 1.080, 0.102), sh(2.540, 0.760, 0.120), sh(2.540, 0.370, 0.120)]);
    fam::belt(b, "rear belt ~", "body side ~", &[sh(3.560, 1.060, 0.110), sh(3.420, 0.900, 0.170), sh(3.240, 0.640, 0.180)]);
    let at = |y: f32, d: f32, out: f32| { let x = foot(y.abs()) + d; let z = (0..260).map(|i| 0.94 + 0.002 * i as f32).find(|z| nose(y.abs(), *z) >= x).unwrap_or(1.0); c(x, y, z) + Vec3::new(0.0, 0.93, 0.36) * out };
    b.stage = 9;
    fam::wipers(b, "cowl louvre", &[
        [at(0.560, -0.040, 0.002), at(0.200, 0.030, 0.018), at(0.500, 0.036, 0.009), at(-0.140, 0.060, 0.009)],
        [at(-0.060, -0.040, 0.002), at(-0.340, 0.030, 0.018), at(-0.100, 0.034, 0.009), at(-0.600, 0.050, 0.009)],
    ]);
}

fn dash(b: &mut Bench, soft: &crate::vehicle::Matter) {
    let sheet = |k: &[[f32; 2]], n: usize, wide: f32, out: f32| {
        let prof = Curve::new(k);
        Mesh::grid(n, 120, |s, t| {
            let [x, z] = prof.at(prof.len() * s);
            let y = wide * (t * 2.0 - 1.0);
            let e = (y / 0.72).abs().powi(4);
            c(x + (0.10 * ease(1.40, 1.12, x) - 0.030) * e, y, z - 0.012 * e)
        })
        .offset(out)
    };
    // a low shelf, a step where the vents sit, and a rounded bolster under it
    let keys: &[[f32; 2]] = &[[1.120, 0.975], [1.260, 0.984], [1.420, 0.972], [1.520, 0.948], [1.552, 0.925], [1.548, 0.905], [1.520, 0.892], [1.516, 0.850], [1.540, 0.838], [1.598, 0.822], [1.616, 0.790], [1.604, 0.730], [1.560, 0.665], [1.470, 0.620]];
    let all = sheet(keys, 80, 0.725, 0.0);
    b.sheet("dash top", all.keep(|p| 0.882 - p.y), Finish::Black, 3.0, 6.5, soft);
    b.sheet("dash", all.drop(|p| 0.883 - p.y), Finish::Black, 3.0, 9.5, soft);
    b.weld("dash", "dash top", 0.03, 0.05, 3.0);
    b.weld("dash top", "scuttle box", 0.17, 0.14, 4.0);
    b.bolt("dash", "hinge post ~", c(1.520, 0.730, 0.780), 8.0);
    b.rides("dash light strip", sheet(&[[1.5215, 0.8890], [1.5200, 0.8840]], 2, 0.700, 0.0015), Finish::White, 0.05, "dash top");
    b.rides("dash strip", sheet(&[[1.543, 0.8370], [1.570, 0.8315], [1.597, 0.8225]], 5, 0.700, 0.0016), Finish::Silver, 0.4, "dash");
    let on = |y: f32, z: f32, d: f32| c(1.522 + d - 0.030 * (y / 0.72).powi(4), y, z);
    b.rides("vents", [-0.610f32, -0.235, 0.235, 0.610].iter().fold(Mesh::default(), |m, y| m.with(&fam::vent(on(*y, 0.868, 0.006), [0.070, 0.016], 3))), Finish::Black, 0.8, "dash");
    b.rides("glove lid", Mesh::grid(14, 24, |s, t| { let z = 0.655 + 0.140 * s; c(glide(&[[0.62, 1.500], [0.665, 1.560], [0.730, 1.604], [0.790, 1.616]], z) + 0.003, -0.600 + 0.360 * t, z) }).flipped().hem(0.003, 0.008, |_| true), Finish::Moulded, 0.7, "dash");
    // the big screen stands on the shelf in the middle; keys and dials under it
    let lean = Quat::from_rotation_x(0.18);
    let mid = c(1.560, 0.0, 0.960);
    b.rides("screen", boxed(Vec3::ZERO, [0.158, 0.072, 0.009], 0.008).turned(lean).moved(mid), Finish::Black, 1.2, "dash");
    b.rides("screen face", boxed(-Vec3::Z * 0.0096, [0.152, 0.066, 0.0006], 0.0004).turned(lean).moved(mid), Finish::Dial, 0.1, "dash");
    b.rides("key shelf", boxed(c(1.596, 0.0, 0.852), [0.150, 0.018, 0.022], 0.008), Finish::Moulded, 0.4, "dash");
    b.rides("keys", (0..7).fold(Mesh::default(), |g, i| g.with(&boxed(c(1.620, -0.114 + 0.038 * i as f32, 0.852), [0.015, 0.010, 0.003], 0.002))), Finish::Silver, 0.2, "dash");
    // console: a slope to the shifter, cups, a box with a soft lid
    let top = |x: f32| glide(&[[1.56, 0.700], [1.70, 0.612], [1.90, 0.580], [2.10, 0.575], [2.16, 0.610], [2.44, 0.622]], x);
    let hump = Mesh::grid(60, 40, |s, t| {
        let x = 1.560 + 0.890 * s;
        let a = t * 2.0 - 1.0;
        let (w, h) = (0.112, top(x));
        let y = w * (a * 1.6).clamp(-1.0, 1.0);
        let z = h - (h - 0.350) * ((a.abs() - 0.62) / 0.38).clamp(0.0, 1.0) - 0.010 * (y / w).powi(8);
        c(x, y + 0.012 * a.signum() * ((a.abs() - 0.62) / 0.38).clamp(0.0, 1.0), z)
    });
    b.sheet("centre console", hump.with(&Mesh::grid(20, 14, |s, t| c(2.450, 0.112 * (t * 2.0 - 1.0), 0.352 + 0.268 * s))), Finish::Black, 3.0, 6.0, soft);
    b.bolt("centre console", "front floor", c(1.900, 0.110, 0.365), 6.0);
    b.bolt("centre console", "front floor", c(2.380, 0.110, 0.365), 6.0);
    b.rides("console panel", Mesh::grid(20, 12, |s, t| { let x = 1.640 + 0.440 * s; c(x, 0.092 * (t * 2.0 - 1.0), top(x) + 0.0022) }), Finish::Dial, 0.3, "centre console");
    b.rides("console cups", [1.965f32, 2.060].iter().fold(Mesh::default(), |g, x| g.with(&turned(c(*x, -0.030, top(*x) + 0.001), Vec3::Y, &[[-0.055, 0.0], [-0.055, 0.034], [0.002, 0.039], [0.005, 0.041], [0.003, 0.043]], 40))), Finish::Black, 0.2, "centre console");
    let k = c(1.780, 0.020, top(1.780));
    b.rides("shifter", turned(k, Vec3::Y, &[[0.0, 0.040], [0.006, 0.038], [0.010, 0.016], [0.034, 0.013]], 32).with(&boxed(k + Vec3::Y * 0.052, [0.024, 0.022, 0.030], 0.014)), Finish::Black, 0.4, "centre console");
    b.rides("console lid", boxed(c(2.300, 0.0, 0.640), [0.104, 0.022, 0.145], 0.018), Finish::Leather, 1.0, "centre console");
}

/// A small wheel, held low; the dials stand far off behind it, over its rim.
fn helm(b: &mut Bench) {
    let g = "steering wheel";
    let m = c(1.735, 0.365, 0.850);
    let axis = Vec3::new(0.0, 0.40, -0.917).normalize();
    let up = (Vec3::Y - axis * axis.y).normalize();
    let out = axis.cross(up).normalize();
    let at = |x: f32, y: f32, d: f32| m + out * x + up * y + axis * d;
    let ring: Vec<Vec3> = (0..120).map(|i| { let (s, k) = (i as f32 / 120.0 * TAU).sin_cos(); at(0.180 * k, 0.172 * s, 0.0) }).collect();
    b.lump("steering wheel", Mesh::sweep(&ring, &ellipse(0.0150, 0.0165, 18), true, true, |_| axis, |_| 1.0), Finish::Leather, 1.8, g);
    let arm = |k: &[Vec3], w: f32| Mesh::sweep(&path(k, 0.01), &ellipse(w, 0.0090, 16), true, false, |_| axis, |_| 1.0);
    b.inner("steering wheel spokes", [1.0f32, -1.0].iter().fold(Mesh::default(), |g, s| g.with(&arm(&[at(0.050 * s, 0.006, -0.016), at(0.120 * s, 0.010, -0.010), at(0.172 * s, 0.012, 0.0)], 0.028)).with(&arm(&[at(0.020 * s, -0.050, -0.018), at(0.034 * s, -0.110, -0.010), at(0.044 * s, -0.162, 0.0)], 0.012))), Finish::Black, 0.9, g);
    b.inner("steering wheel spoke trim", [1.0f32, -1.0].iter().fold(Mesh::default(), |g, s| g.with(&bead(&[at(0.026 * s, -0.056, -0.007), at(0.038 * s, -0.110, 0.001), at(0.048 * s, -0.150, 0.006)], 0.0035, 0.0030, false))), Finish::Silver, 0.1, g);
    let pad = Mesh::grid(30, 60, |a, t| {
        let (s, k) = (t * TAU).sin_cos();
        let f = |v: f32| v.signum() * v.abs().powf(0.62);
        let e = (1.0 - (1.0 - a).powi(3)).min(1.0);
        let y = f(s) * 0.054 * e;
        at(f(k) * (0.076 + 0.25 * y) * e, y, 0.012 - 0.046 * a.powi(4))
    });
    b.inner("steering wheel pad", pad, Finish::Black, 1.0, g);
    let q = Quat::from_rotation_arc(Vec3::NEG_Z, axis);
    b.inner("steering wheel keys", [1.0f32, -1.0].iter().fold(Mesh::default(), |g, s| g.with(&boxed(Vec3::ZERO, [0.022, 0.020, 0.003], 0.0028).turned(q).moved(at(0.122 * s, 0.012, 0.003)))), Finish::Dial, 0.1, g);
    let foot = m - axis * 0.270;
    b.lump("steering column", Mesh::sweep(&[m - axis * 0.040, m - axis * 0.110, foot], &ellipse(0.044, 0.044, 24), true, false, |_| up, |_| 1.0).with(&rod(foot, c(1.250, 0.330, 0.440), 0.011)).with(&blob(Vec3::splat(0.020)).moved(foot)), Finish::Black, 6.0, g);
    b.inner("stalks", [1.0f32, -1.0].iter().fold(Mesh::default(), |g, s| g.with(&Mesh::tube(&path(&[at(0.030 * s, 0.0, -0.075), at(0.100 * s, 0.006, -0.066), at(0.158 * s, 0.014, -0.052)], 0.01), 0.0068, 12))), Finish::Black, 0.3, g);
    // dials: a slim screen in a hood, near the foot of the windscreen
    let s = c(1.400, 0.365, 1.018);
    let face = Quat::from_rotation_x(0.14);
    b.rides("dial screen", boxed(Vec3::ZERO, [0.112, 0.040, 0.012], 0.010).turned(face).moved(s).with(&boxed(s + Vec3::new(0.0, 0.040, -0.030), [0.114, 0.006, 0.040], 0.006)).with(&boxed(s - Vec3::Y * 0.044 - Vec3::Z * 0.004, [0.090, 0.016, 0.030], 0.010)), Finish::Black, 0.8, "dash top");
    b.rides("dial screen face", boxed(-Vec3::Z * 0.0126, [0.104, 0.034, 0.0006], 0.0004).turned(face).moved(s), Finish::Dial, 0.05, "dash top");
    b.bolt_once("steering column", "dash", m - axis * 0.200, 9.0);
    b.bolt_once("steering column", "bulkhead", c(1.260, 0.330, 0.460), 7.0);
}

fn joints(b: &mut Bench) {
    fam::seams(b);
    for (x, y, reach, kn) in [
        ("roof", "tail post ~", 0.16, 6.0), ("windscreen", "roof", 0.06, 2.5), ("windscreen", "body side ~", 0.06, 2.5), ("windscreen", "scuttle box", 0.18, 2.5), ("cowl louvre", "scuttle box", 0.18, 1.0),
        ("body side ~", "tail wall", 0.20, 7.0), ("body side ~", "rear header", 0.12, 7.0),
    ] {
        b.weld(x, y, reach, 0.05, kn);
    }
    b.bolt("front wing ~", "hinge post ~", c(1.420, 0.840, 0.780), 6.0);
    b.bolt("front wing ~", "upper rail ~", c(0.760, 0.740, 0.760), 6.0);
    for d in [-0.02f32, 0.02] {
        b.bolt("hood frame", "upper rail ~", c(1.040, 0.640 + d, 0.925), 9.0);
    }
    b.bolt_once("hood frame", "radiator support", c(0.260, 0.01, 0.680), 7.0);
    b.bolt("radiator", "radiator support", c(0.270, 0.320, 0.600), 4.0);
    b.bolt("radiator", "radiator support", c(0.270, 0.320, 0.320), 4.0);
    b.bolt_once("battery tray", "apron left", c(0.930, 0.500, 0.560), 5.0);
    b.bolt_once("battery tray", "front rail left", c(0.930, 0.450, 0.540), 5.0);
    b.bolt_once("air box", "apron right", c(0.560, -0.500, 0.640), 3.0);
    b.bolt_once("washer tank", "radiator support", c(0.400, 0.560, 0.500), 2.0);
    b.bolt_once("coolant bottle", "radiator support", c(0.420, -0.180, 0.660), 2.0);
    b.bolt_once("fuse box", "apron left", c(0.660, 0.540, 0.680), 2.0);
    for y in [0.310, 0.410] {
        b.bolt_once("brake booster", "bulkhead", c(1.200, y, 0.780), 9.0);
    }
}

fn make() -> (Vec<Piece>, Vec<Fix>) {
    let mut b = Bench::default();
    fam::shell(&mut b, &SHAPE, &BONES);
    works(&mut b);
    inside(&mut b);
    panels(&mut b);
    joints(&mut b);
    fam::stiffen(&mut b, 1.4, 1.4);
    b.done()
}
