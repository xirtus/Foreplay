// SPDX-License-Identifier: MPL-2.0
//! Pashmina: the electric people carrier with a van's long memory. White above, green below, the
//! white coming to a point in the middle of its face; the battery is the floor, a motor turns each
//! axle, and a door slides on either side. The white of the nose is a panel of its own: it comes
//! off, and behind it are the bottles one has to fill.

use crate::cashmere::{motor, subframe};
use crate::family::{self as fam, Body, Chair, Frame, Leaf, fold, hot, mild, plastic, poly};
use crate::kit::{Bench, Car, Drives, Finish, Piece, Trim, Tyre, blob, boxed, bullet, ellipse, rod, toughened, turned};
use crate::rig::{Fix, Role};
use crate::shape::{Curve, Mesh, ease, path, rounded};
use crate::works::{Hull, bead, beam, glide, rim_of, smooth_max};
use bevy_math::{Quat, Vec2, Vec3};
use std::f32::consts::{PI, TAU};

pub const CAR: Car = Car {
    name: "pashmina",
    trim: Trim { paint: [0.036, 0.158, 0.112], second: [0.800, 0.795, 0.760], metal: 0.50, seats: [0.270, 0.282, 0.285], carpet: [0.030, 0.030, 0.032] },
    weighs: 2797.0,
    drives: Drives { low: false, top_speed: 44.0, to_sixty: 5.9, grip: 0.88, front_drive: 0.32, redline_rpm: 16_000.0, drag_area: 0.92, spring: 52_000.0 },
    make,
};

const AXLE: f32 = 0.806;
const REAR: f32 = 4.052;
const SHAPE: Body = Body {
    hull: Hull { skin: body, nose: 0.0 - AXLE, tail: 4.955 - AXLE, wide: 0.966, low: 0.200, high: 1.500 },
    axle: AXLE,
    rear: REAR,
    track: [1.671, 1.654],
    tyre: Tyre { r: 0.3715, wide: 0.240, bead: 0.2540, hub: 0.3620, blocks: false },
};

/// `x` behind the nose, `y` left of the middle, `z` above the road.
fn c(x: f32, y: f32, z: f32) -> Vec3 {
    SHAPE.c(x, y, z)
}

fn r(p: Vec3) -> Vec3 {
    Vec3::new(AXLE - p.z, p.x.abs(), p.y)
}

// ---- the skin ----

/// How far the nose falls back toward its corners, and how far the tail comes forward.
fn ahead(y: f32) -> f32 {
    glide(&[[0.0, 0.0], [0.20, 0.006], [0.41, 0.035], [0.60, 0.100], [0.70, 0.150], [0.766, 0.205], [0.841, 0.330], [0.90, 0.440], [0.945, 0.560], [0.98, 0.750]], y)
}

fn behind(y: f32) -> f32 {
    glide(&[[0.0, 0.0], [0.30, 0.008], [0.50, 0.030], [0.70, 0.082], [0.776, 0.115], [0.85, 0.200], [0.90, 0.320], [0.95, 0.550]], y)
}

/// The face in one line from chin to the foot of the glass, and the glass on from there.
fn face(z: f32) -> f32 {
    glide(&[[0.18, 0.090], [0.22, 0.030], [0.26, 0.006], [0.35, 0.0], [0.42, 0.0], [0.51, 0.008], [0.586, 0.028], [0.67, 0.075], [0.78, 0.108], [0.86, 0.135], [0.95, 0.170], [1.05, 0.215], [1.108, 0.270], [1.150, 0.320], [1.176, 0.360], [1.292, 0.534], [1.488, 0.817], [1.636, 1.037], [1.757, 1.248], [1.800, 1.340]], z)
}

fn nose(y: f32, z: f32) -> f32 {
    face(z) + ahead(y) * (1.0 - 0.45 * ease(1.18, 1.75, z))
}

fn tail(y: f32, z: f32) -> f32 {
    glide(&[[0.20, 4.740], [0.25, 4.850], [0.30, 4.920], [0.42, 4.950], [0.52, 4.950], [0.556, 4.944], [0.590, 4.882], [0.640, 4.862], [0.700, 4.864], [0.78, 4.880], [1.05, 4.888], [1.18, 4.880], [1.27, 4.842], [1.33, 4.815], [1.75, 4.670], [1.80, 4.650]], z) - behind(y)
}

fn half(x: f32, z: f32) -> f32 {
    let side = glide(&[[0.18, 0.925], [0.28, 0.950], [0.40, 0.957], [0.60, 0.9645], [0.90, 0.9645], [1.06, 0.964], [1.12, 0.958], [1.184, 0.941], [1.28, 0.912], [1.45, 0.870], [1.60, 0.829], [1.79, 0.769], [1.86, 0.730]], z);
    let front = glide(&[[0.60, 0.130], [0.84, 0.120], [1.40, 0.095], [1.90, 0.045], [2.40, 0.0]], x) * ease(1.10, 1.23, z);
    let rear = glide(&[[3.60, 0.0], [4.00, 0.015], [4.40, 0.055], [4.70, 0.090]], x) * (0.55 + 0.45 * ease(0.90, 1.20, z));
    side - front - rear
}

fn roof(x: f32, y: f32) -> f32 {
    glide(&[[1.20, 1.768], [1.353, 1.782], [1.451, 1.808], [1.615, 1.832], [1.779, 1.847], [2.108, 1.866], [2.437, 1.876], [3.097, 1.881], [3.762, 1.861], [4.096, 1.841], [4.433, 1.813], [4.659, 1.790], [4.80, 1.775]], x) - 0.052 * (y / 0.60).abs().powf(2.4)
}

fn body(p: Vec3) -> f32 {
    let q = r(p);
    let (x, y, z) = (q.x, q.y, q.z);
    let (d, e) = (0.01, 0.02);
    let end = if x < 2.4 {
        let (s, t) = ((nose(y + d, z) - nose(y - d, z)) / e, (nose(y, z + d) - nose(y, z - d)) / e);
        (nose(y, z) - x) / (1.0 + s * s + t * t).sqrt()
    } else {
        let (s, t) = ((tail(y + d, z) - tail(y - d, z)) / e, (tail(y, z + d) - tail(y, z - d)) / e);
        (x - tail(y, z)) / (1.0 + s * s + t * t).sqrt()
    };
    let t = (half(x, z + d) - half(x, z - d)) / e;
    let side = (y - half(x, z)) / (1.0 + t * t).sqrt();
    let round = smooth_max(end, side, if x < 2.4 { 0.045 } else { 0.050 });
    smooth_max(round, z - roof(x, y), if x < 2.4 { 0.050 } else { 0.070 }).max(0.200 - z)
}

// ---- where it is cut ----

const GAP: f32 = 0.0026;

fn arch(p: Vec3) -> f32 {
    let q = r(p);
    if q.y < 0.60 { return 0.1; }
    [[AXLE, 0.410], [REAR, 0.424]].iter().map(|[x, a]| {
        let d = Vec2::new(q.x - x, q.z - 0.362);
        if d.y > 0.0 { d.length() - a } else { d.x.abs() - a + 0.03 * d.y.abs() }
    }).fold(1.0, f32::min)
}

/// Where the glass begins, seen from above.
fn foot(y: f32) -> f32 {
    0.345 + 0.333 * (y / 0.816).powi(2)
}

/// The edge over lamps and light bar.
fn brow(y: f32) -> f32 {
    glide(&[[0.0, 1.016], [0.30, 1.016], [0.403, 1.020], [0.584, 1.055], [0.783, 1.079], [0.840, 1.086], [0.95, 1.095]], y)
}

fn hood(p: Vec3) -> f32 {
    let q = r(p);
    if q.x > 0.85 || q.z < 0.90 { return 1.0; }
    (q.y - 0.836).max(brow(q.y) - q.z).max(q.x - foot(q.y) - 0.026)
}

fn cowl(p: Vec3) -> f32 {
    let q = r(p);
    if q.x > 0.95 || q.z < 1.10 { return 1.0; }
    let k = foot(q.y);
    (k + 0.004 - q.x).max(q.x - k - 0.052).max(q.y - 0.800)
}

fn screen(p: Vec3) -> f32 {
    let q = r(p);
    if q.x > 1.75 || q.z < 1.12 { return 1.0; }
    poly(Vec2::new(q.y, q.z), &[[-0.3, 1.05], [0.815, 1.05], [0.812, 1.205], [0.800, 1.300], [0.783, 1.390], [0.748, 1.540], [0.705, 1.685], [0.672, 1.738], [0.440, 1.748], [-0.3, 1.754]], 0.012).max(foot(q.y) + 0.034 - q.x)
}

/// The white shield under the lamps.
fn shield(p: Vec3) -> f32 {
    let q = r(p);
    if q.x > 0.50 { return 1.0; }
    poly(Vec2::new(q.y, q.z), &[[-0.3, 0.682], [0.0, 0.682], [0.182, 0.684], [0.356, 0.700], [0.460, 0.717], [0.545, 0.742], [0.620, 0.779], [0.690, 0.828], [0.730, 0.868], [0.766, 0.917], [0.627, 0.919], [0.534, 0.936], [0.459, 0.957], [0.400, 0.988], [-0.3, 0.988]], 0.004)
}

fn light_bar(p: Vec3) -> f32 {
    let q = r(p);
    if q.x > 0.50 { return 1.0; }
    (q.y - 0.406).max(0.988 - q.z).max(q.z - 1.016)
}

fn headlamp(p: Vec3) -> f32 {
    let q = r(p);
    if q.x > 0.85 || q.y < 0.35 { return 1.0; }
    poly(Vec2::new(q.y, q.z), &[[0.400, 0.988], [0.459, 0.957], [0.534, 0.936], [0.627, 0.919], [0.766, 0.917], [0.812, 0.948], [0.850, 0.998], [0.858, 1.080], [0.840, 1.086], [0.783, 1.079], [0.584, 1.055], [0.403, 1.018]], 0.004)
}

/// The slim amber lamp that runs back from it along the flank.
fn marker(p: Vec3) -> f32 {
    let q = r(p);
    if q.x > 1.0 || q.y < 0.70 { return 1.0; }
    poly(Vec2::new(q.x, q.z), &[[0.50, 1.030], [0.607, 1.036], [0.823, 1.066], [0.883, 1.094], [0.702, 1.095], [0.50, 1.086]], 0.004).max(-headlamp(p))
}

/// Between bumper cover and wing: from the lamp down to the wheel.
fn cover(p: Vec3) -> f32 {
    let q = r(p);
    if q.x > 0.80 { return 1.0; }
    let line = glide(&[[0.20, 0.990], [0.361, 0.922], [0.420, 0.918], [0.506, 0.872], [0.575, 0.820], [0.645, 0.758], [0.75, 0.660]], q.x);
    (q.z - line) * 0.8
}

/// The net low in the nose: the field it lies in, and the edge above which the field is closed.
fn field(p: Vec3) -> f32 {
    let q = r(p);
    if q.x > 0.62 || q.z > 0.70 { return 1.0; }
    poly(Vec2::new(q.y, q.z), &[[-0.3, 0.602], [0.350, 0.607], [0.660, 0.611], [0.800, 0.606], [0.842, 0.570], [0.852, 0.480], [0.838, 0.360], [0.800, 0.278], [0.667, 0.248], [0.356, 0.238], [-0.3, 0.236]], 0.014)
}

fn net(p: Vec3) -> f32 {
    let q = r(p);
    let top = 0.416 + 0.004 * ease(0.0, 0.3, q.y) + 0.145 * ease(0.22, 0.86, q.y);
    (field(p) + 0.014).max(q.z - top)
}

/// Rows of slanting windows, each half a step on from the one below.
fn diamond(p: Vec3) -> f32 {
    let q = r(p);
    let (w, h) = (0.0800f32, 0.0500f32);
    let (u, v) = (q.y / w, (q.z - 0.262) / h);
    let one = |a: f32, b: f32| { let (s, t) = (a - a.round(), b - b.round()); s.abs() + t.abs() - 0.5 };
    let k = one(u, v).max(-one(u + 0.5, v));
    // both families of windows: about whole steps and about half steps
    let a = one(u, v);
    let b = one(u + 0.5, v + 0.5);
    let near = if a < b { a } else { b };
    let _ = k;
    (near + 0.150) * 0.036
}

fn sill_line(x: f32) -> f32 {
    0.258 + 0.018 * (x - 1.236)
}

fn front_door(p: Vec3) -> f32 {
    let q = r(p);
    if q.y < 0.45 || !(1.1..2.4).contains(&q.x) { return 1.0; }
    poly(Vec2::new(q.x, q.z), &[[1.222, 0.272], [1.218, 0.541], [1.224, 0.791], [1.233, 1.153], [1.246, 1.230], [1.330, 1.372], [1.576, 1.756], [1.605, 1.790], [2.309, 1.800], [2.292, 1.285], [2.286, 0.804], [2.287, 0.272]], 0.012)
}

fn slide(p: Vec3) -> f32 {
    let q = r(p);
    if q.y < 0.45 || !(2.2..3.75).contains(&q.x) { return 1.0; }
    poly(Vec2::new(q.x, q.z), &[[2.292, 0.272], [2.291, 0.804], [2.297, 1.285], [2.314, 1.800], [3.552, 1.795], [3.592, 1.292], [3.600, 1.191], [3.607, 0.819], [3.589, 0.537], [3.567, 0.407], [3.553, 0.302], [3.545, 0.272]], 0.012)
}

fn front_window(p: Vec3) -> f32 {
    let q = r(p);
    if q.y < 0.45 || q.z < 1.1 { return 1.0; }
    poly(Vec2::new(q.x, q.z), &[[1.372, 1.258], [2.236, 1.280], [2.252, 1.500], [2.258, 1.738], [1.645, 1.732], [1.560, 1.610]], 0.022)
}

fn slide_window(p: Vec3) -> f32 {
    let q = r(p);
    if q.y < 0.45 || q.z < 1.1 { return 1.0; }
    poly(Vec2::new(q.x, q.z), &[[2.318, 1.286], [3.576, 1.304], [3.538, 1.755], [2.332, 1.760]], 0.010)
}

fn quarter(p: Vec3) -> f32 {
    let q = r(p);
    if q.y < 0.45 || q.z < 1.1 || q.x < 3.4 { return 1.0; }
    poly(Vec2::new(q.x, q.z), &[[3.610, 1.304], [4.190, 1.316], [4.228, 1.335], [4.240, 1.397], [4.185, 1.605], [4.150, 1.680], [4.080, 1.735], [3.978, 1.754], [3.574, 1.762]], 0.010)
}

/// The fixed three-cornered pane before the front door.
fn small_window(p: Vec3) -> f32 {
    let q = r(p);
    if q.y < 0.45 || q.z < 1.1 || q.x > 1.8 { return 1.0; }
    poly(Vec2::new(q.x, q.z), &[[0.905, 1.236], [1.214, 1.244], [1.500, 1.700], [1.470, 1.704], [1.402, 1.672], [1.254, 1.570], [1.075, 1.404]], 0.010)
}

/// The lower edge of the dark band along the side, and its upper one.
fn belt(x: f32) -> f32 {
    glide(&[[0.60, 1.205], [0.726, 1.213], [1.308, 1.236], [2.283, 1.276], [3.590, 1.298], [4.205, 1.314], [4.40, 1.318]], x)
}

fn eaves(x: f32) -> f32 {
    glide(&[[1.20, 1.735], [1.412, 1.746], [1.569, 1.762], [2.308, 1.774], [3.560, 1.768], [3.978, 1.753], [4.20, 1.740]], x)
}

/// Everything dark on the side: glass and posts alike.
fn band(p: Vec3) -> f32 {
    let q = r(p);
    if q.y < 0.45 || q.z < 1.15 { return 1.0; }
    let rear = poly(Vec2::new(q.x, q.z), &[[0.0, 1.00], [4.180, 1.00], [4.206, 1.312], [4.240, 1.335], [4.252, 1.397], [4.196, 1.610], [4.160, 1.690], [4.085, 1.745], [3.90, 1.90], [0.0, 1.90]], 0.012);
    (belt(q.x) - q.z).max(q.z - eaves(q.x)).max(rear)
}

/// Below this the car is green.
fn split(x: f32) -> f32 {
    glide(&[[0.55, 1.086], [0.883, 1.095], [1.237, 1.151], [2.284, 1.176], [3.591, 1.191], [4.40, 1.201], [5.00, 1.206]], x)
}

fn gate(p: Vec3) -> f32 {
    let q = r(p);
    if q.x < 4.40 { return 1.0; }
    poly(Vec2::new(q.y, q.z), &[[-0.4, 0.574], [0.540, 0.574], [0.605, 0.584], [0.655, 0.612], [0.690, 0.680], [0.704, 0.760], [0.717, 1.070], [0.719, 1.204], [0.692, 1.303], [0.950, 1.306], [0.950, 1.660], [0.735, 1.690], [0.700, 1.722], [0.620, 1.742], [-0.4, 1.756]], 0.010)
        .max(glide(&[[1.300, 4.300], [1.310, 4.686], [1.327, 4.683], [1.498, 4.625], [1.598, 4.591], [1.687, 4.562], [1.72, 4.570]], q.z) - q.x)
}

fn gate_glass(p: Vec3) -> f32 {
    let q = r(p);
    if q.x < 4.40 { return 1.0; }
    poly(Vec2::new(q.y, q.z), &[[-0.4, 1.322], [0.700, 1.317], [0.950, 1.320], [0.950, 1.690], [0.640, 1.724], [0.500, 1.732], [-0.4, 1.740]], 0.018)
        .max(glide(&[[1.300, 4.702], [1.327, 4.696], [1.449, 4.663], [1.599, 4.633], [1.721, 4.622]], q.z) - q.x)
}

/// The dark lamp band round the tail; it swells at the corners.
fn tail_lamp(p: Vec3) -> f32 {
    let q = r(p);
    if q.x < 4.30 { return 1.0; }
    let low = glide(&[[0.0, 1.152], [0.500, 1.144], [0.545, 1.132], [0.614, 1.080], [0.660, 1.074], [0.75, 1.074], [1.0, 1.088]], q.y);
    let back = q.z - glide(&[[4.366, 1.168], [4.405, 1.190], [4.63, 1.203], [5.00, 1.204]], q.x);
    let point = 4.366 + (1.168 - q.z).max(0.0) * 1.20 - q.x;
    back.max(low - q.z).max(point * 0.65)
}

fn skirt(p: Vec3) -> f32 {
    let q = r(p);
    if q.x < 4.20 { return 1.0; }
    (q.z - glide(&[[4.40, 0.560], [4.459, 0.592], [4.620, 0.695], [4.800, 0.752], [4.95, 0.760]], q.x)) * 0.85
}

/// The three little gills high on the last post.
fn gill(q: Vec3, i: usize) -> f32 {
    if q.y < 0.45 { return 1.0; }
    let [x, z] = [[4.280, 1.681], [4.353, 1.529], [4.411, 1.377]][i];
    rounded(Vec2::new(q.x - x, q.z - z), Vec2::new(0.097, 0.019), 0.013)
}

fn press(p: Vec3) -> f32 {
    let q = r(p);
    let a = arch(p);
    let mut all = if q.y > 0.6 { 0.006 * ease(0.050, 0.012, a) } else { 0.0 };
    // a soft line runs the length of the doors above the sill
    if q.y > 0.8 {
        all += -0.006 * ease(0.500, 0.420, q.z) * ease(0.300, 0.360, q.z) * ease(1.25, 1.45, q.x) * ease(3.55, 3.40, q.x);
    }
    if q.x < 0.95 {
        all += -0.0140 * ease(0.001, -0.014, field(p)) * ease(0.615, 0.470, q.z - 0.02 * q.y) - 0.004 * ease(0.001, -0.006, headlamp(p)) - 0.010 * ease(0.002, -0.006, light_bar(p)) - 0.002 * ease(0.001, -0.004, marker(p));
    }
    if q.x > 4.1 {
        all += -0.004 * ease(0.001, -0.006, tail_lamp(p));
        for i in 0..3 { all += -0.004 * ease(0.001, -0.004, gill(q, i)); }
        // the number plate lies in a hollow
        all += -0.018 * ease(0.010, -0.020, rounded(Vec2::new(q.y, q.z - 0.672), Vec2::new(0.215, 0.092), 0.03));
    }
    all - 0.010 * ease(0.004, -0.004, track(q))
}

/// The slot the sliding door's middle roller runs in, right under the white.
fn track(q: Vec3) -> f32 {
    if q.y < 0.6 { return 1.0; }
    (q.z - split(q.x) - 0.002).max(split(q.x) - 0.018 - q.z).max(3.602 - q.x).max(q.x - 4.372)
}

const BONES: Frame = Frame {
    rail: [0.240, 0.4165, 0.495],
    box_: [0.045, 0.062, 4.4],
    fire: 1.160,
    cowl: [0.860, 1.080],
    floor: 0.345,
    sill: [1.290, 3.540, 0.850, 0.290],
    kick: 3.480,
    bed: 0.620,
    end: 4.800,
    well: [4.600, 0.100, 0.0],
    tunnel: [0.0, 0.10, 0.0],
    seats: [1.560, 2.060],
    tower: [0.830, 0.600, 0.840],
    brace: [0.285, 0.300, 0.760, 0.560],
    hinge: &[[1.290, 0.340], [1.285, 0.750], [1.290, 1.180]],
    centre: &[[2.300, 0.330], [2.302, 0.800], [2.310, 1.250], [2.328, 1.700]],
    back: &[[3.650, 0.420], [3.655, 0.800], [3.640, 1.250], [3.610, 1.700]],
    pillar: &[[0.850, 1.225], [1.100, 1.430], [1.420, 1.675]],
    gutter: &[[1.430, 1.680], [1.700, 1.722], [2.320, 1.735], [3.500, 1.730], [4.330, 1.690]],
    bows: &[1.440, 2.330, 3.590, 4.420],
    bow_wide: 0.560,
    arch: [0.402, 0.414],
    heavy: 1.45,
};

// ---- the outside ----

/// The white upper half, laid over a green panel.
fn white(b: &mut Bench, n: &str, m: &Mesh, on: &str) {
    b.rides(n, m.keep(|p| split(r(p).x) - r(p).z).offset(0.0010), Finish::Second, 0.3, on);
}

fn panels(b: &mut Bench) {
    let (mild, soft) = (mild(), plastic());
    let o = &SHAPE;
    let skin = o.skin(0.0100, press).drop(arch).drop(|p| r(p).z - 0.215);
    b.stage = 9;
    fam::lid(b, "hood", skin.keep(|p| hood(p) + GAP), hood, |p| { let q = r(p); (q.y - 0.36).abs() - 0.036 }, [7.5, 4.5]);
    for p in &mut b.parts { if p.name == "hood" { p.finish = Finish::Second; } }

    // the white shield: a panel of its own, clipped in from the front
    b.stage = 10;
    b.sheet("front panel", fold(skin.keep(|p| shield(p) + 0.5 * GAP), 0.003, 0.014).both(), Finish::Second, 3.0, 3.4, &soft);
    let nose = skin.keep(|p| cover(p) + GAP).drop(shield).drop(headlamp).drop(light_bar).drop(marker).drop(|p| hood(p) - GAP);
    b.sheet("front bumper cover", fold(nose.clone().drop(net), 0.003, 0.014).both(), Finish::Paint, 3.0, 7.2, &soft);
    nose_fittings(b, &skin, &nose);

    let rest = skin.drop(|p| cover(p) - GAP).drop(|p| hood(p) - GAP).drop(shield).drop(headlamp).drop(light_bar).drop(marker).drop(|p| { let q = r(p); cowl(p).max(q.x - foot(q.y) - 0.034) }).drop(screen)
        .drop(|p| front_door(p) - GAP).drop(|p| slide(p) - GAP).drop(|p| gate(p) - GAP);
    b.stage = 7;
    let wing = |p: Vec3| { let q = r(p); (q.x - 1.230).max(q.z - belt(q.x) + 0.004).max(0.60 - q.y).max(0.330 - q.z) };
    let w = rest.keep(|p| wing(p) + 0.5 * GAP);
    b.sheet("front wing ~", fold(w.clone(), 0.002, 0.012), Finish::Paint, 0.9, 4.8, &mild);
    white(b, "front wing two-tone ~", &w, "front wing ~");

    b.stage = 4;
    let shell = rest.drop(|p| wing(p) - 0.5 * GAP).drop(quarter).drop(small_window).drop(|p| tail_lamp(p) - 0.001).drop(|p| skirt(p) - GAP);
    let top = |p: Vec3| { let q = r(p); (0.625 - 0.0 * q.x - q.y).min(q.z - 1.56) };
    b.sheet("roof", fold(shell.keep(|p| -top(p)), 0.002, 0.012).both(), Finish::Second, 0.9, 30.0, &mild);
    b.rides("headlining", skin.keep(|p| { let q = r(p); (q.y - 0.600).max(1.62 - q.z).max(1.460 - q.x).max(q.x - 4.40) }).offset(-0.045).both(), Finish::Lining, 6.0, "roof");
    let side = shell.keep(top);
    b.sheet("body side ~", fold(side.clone(), 0.002, 0.014), Finish::Paint, 1.0, 30.0, &mild);
    white(b, "body side two-tone ~", &side.drop(|p| band(p) + 0.003), "body side ~");
    b.rides("body side dark band ~", side.keep(band).offset(0.0012), Finish::Dial, 0.4, "body side ~");

    b.stage = 5;
    fam::glaze(b, "windscreen", skin.keep(screen).both(), "roof", 6.0, 21.0, 0.0070, true);
    let edge = |m: Mesh, f: fn(Vec3) -> f32, w: f32| m.keep(move |p| -(f(p) + w)).offset(-0.0066);
    b.rides("windscreen dark edge", edge(skin.keep(screen), screen, 0.030).both(), Finish::Black, 0.1, "windscreen");
    b.rides("windscreen dark foot", skin.keep(screen).keep(|p| { let q = r(p); q.x - foot(q.y) - 0.090 - 0.110 * ease(0.230, 0.130, q.y) }).offset(-0.0068).both(), Finish::Black, 0.1, "windscreen");
    b.sheet("cowl louvre", skin.keep(cowl).offset(-0.016).both(), Finish::Black, 2.5, 1.4, &soft);
    fam::pane(b, "quarter glass ~", skin.keep(quarter), "body side ~", 4.0, 7.5, 0.0045, Finish::Smoked, &toughened());
    b.weld("quarter glass ~", "body side ~", 0.035, 0.05, 2.0);
    b.rides("quarter glass dark edge ~", edge(skin.keep(quarter), quarter, 0.040), Finish::Black, 0.1, "quarter glass ~");
    fam::pane(b, "front quarter glass ~", skin.keep(small_window), "body side ~", 4.0, 2.4, 0.0045, Finish::Pane, &toughened());
    b.weld("front quarter glass ~", "body side ~", 0.035, 0.04, 2.0);
    for i in 0..3 {
        let gills = skin.keep(move |p| gill(r(p), i));
        let n = format!("rear gill {} ~", i + 1);
        b.rides(&n, gills.offset(0.0030).hem(0.001, 0.003, |_| true), Finish::Dial, 0.1, "body side ~");
        let [x, z] = [[4.280, 1.681], [4.353, 1.529], [4.411, 1.377]][i];
        let chips = (0..14).fold(Mesh::default(), |g, k| g.with(&boxed(o.side(x - 0.075 + 0.0115 * (k / 2) as f32, z - 0.006 + 0.012 * (k % 2) as f32, 0.0036), [0.0008, 0.0038, 0.0042], 0.0004)));
        b.rides(&format!("rear gill {} pattern ~", i + 1), chips, Finish::Second, 0.02, "body side ~");
    }
    doors(b, &skin);
    rear(b, &skin);
}

fn nose_fittings(b: &mut Bench, skin: &Mesh, nose: &Mesh) {
    let soft = plastic();
    let o = &SHAPE;
    let on = "front bumper cover";
    // the net, and the dark behind it
    b.stage = 10;
    let mesh = nose.keep(|p| net(p) - 0.0015).drop(|p| diamond(p).max(net(p) + 0.010));
    b.rides("front grille net", mesh.offset(-0.0010).hem(0.0015, 0.016, |p| p.x > 1e-4).both(), Finish::Paint, 1.6, on);
    b.rides("front grille backing", nose.keep(|p| net(p) - 0.006).map(|p| p - Vec3::Z * 0.045).both(), Finish::Black, 0.8, on);
    b.rides("radar eye", boxed(c(0.030, 0.0, 0.330), [0.062, 0.050, 0.012], 0.010), Finish::Black, 0.4, on);
    // the line in which the field is let in
    b.rides("tow eye cap", turned(o.nose(0.36, 0.500, -0.0045), Vec3::new(0.08, 0.0, 1.0), &[[0.0, 0.030], [0.0012, 0.029], [0.0014, 0.0]], 40), Finish::Paint, 0.05, on);
    b.rides("tow eye ring", bead(&(0..48).map(|i| { let (y, x) = (i as f32 / 48.0 * TAU).sin_cos(); o.nose(0.36 + 0.030 * x, 0.500 + 0.030 * y, -0.0045) }).collect::<Vec<_>>(), 0.0012, 0.0012, true), Finish::Black, 0.02, on);
    b.rides("parking eyes ~", [[0.560f32, 0.560f32], [0.905, 0.555]].iter().fold(Mesh::default(), |g, k| { let p = if k[0] < 0.8 { o.nose(k[0], k[1], -0.004) } else { o.side(0.480, 0.545, 0.001) }; let n = if k[0] < 0.8 { Vec3::new(0.25, 0.0, 1.0) } else { Vec3::new(1.0, 0.0, 0.45) }; g.with(&turned(p, n, &[[0.0, 0.012], [0.0014, 0.011], [0.002, 0.0]], 28)) }), Finish::Paint, 0.05, on);
    b.rides("chin lip", nose.keep(|p| r(p).z - 0.238).offset(0.0020).hem(0.001, 0.004, |p| p.x > 1e-4).both(), Finish::Cladding, 0.9, on);

    // a slim lit bar joins the lamps
    b.stage = 9;
    let bar = skin.keep(light_bar);
    b.sheet("light bar", bar.clone().hem(0.0015, 0.014, |p| p.x > 1e-4).both(), Finish::Dial, 3.0, 0.7, &soft);
    b.rides("light bar strip", bar.keep(|p| { let q = r(p); ((q.z - 1.002).abs() - 0.0052).max(0.080 - q.y) }).offset(0.0040).hem(0.001, 0.003, |_| true), Finish::White, 0.1, "light bar");
    // where others wear a badge it has a plain dark disc in a bright ring
    let mid = c(face(0.955) - 0.006, 0.0, 0.955);
    let tilt = Vec3::new(0.0, 0.36, 0.93).normalize();
    b.rides("nose disc", turned(mid - tilt * 0.010, tilt, &[[0.0, 0.092], [0.014, 0.0915], [0.019, 0.086], [0.021, 0.060], [0.0215, 0.0]], 72), Finish::Dial, 0.3, "light bar");
    b.rides("nose disc ring", turned(mid - tilt * 0.010, tilt, &[[0.012, 0.0935], [0.018, 0.0930], [0.0215, 0.0890], [0.0215, 0.0850], [0.018, 0.0835]], 72), Finish::Second, 0.05, "light bar");

    let lens = skin.keep(|p| headlamp(p) + 0.0012);
    b.sheet("headlamp ~", lens.clone().offset(-0.0004).hem(0.0015, 0.014, |_| true), Finish::LampGlass, 3.0, 2.8, &soft);
    let deep = |d: f32| move |p: Vec3| { let k = (headlamp(p) / -0.016).clamp(0.0, 1.0).sqrt(); p + Vec3::new(-0.30, -0.04, -0.95) * (0.008 + d * k) };
    b.rides("headlamp shell ~", lens.clone().map(deep(0.050)), Finish::Dial, 0.8, "headlamp ~");
    // the running light follows the lower edge and turns up at both ends
    let run = lens.keep(|p| { let (d, q) = (headlamp(p), r(p)); let low = q.z - brow(q.y) + 0.030; (d + 0.0100).max(-(d + 0.0100 + 0.0085 + 0.0055 * ease(0.0, 0.010, low))) });
    b.rides("running light ~", run.offset(-0.0060), Finish::White, 0.1, "headlamp ~");
    for (n, y, z, s) in [("low beam", 0.690f32, 1.000f32, 1.0f32), ("high beam", 0.600, 0.992, 0.70)] {
        let m = o.nose(y, z, -0.030);
        let aim = Vec3::new(0.10, 0.0, 1.0).normalize();
        b.rides(&format!("headlamp {n} ~"), boxed(Vec3::ZERO, [0.034 * s, 0.026 * s, 0.012], 0.006).turned(Quat::from_rotation_arc(Vec3::Z, aim)).moved(m), Finish::Silver, 0.2, "headlamp ~");
        b.rides(&format!("headlamp {n} lens ~"), turned(m + aim * 0.012, aim, &[[0.0, 0.0225 * s], [0.006, 0.021 * s], [0.011, 0.014 * s], [0.013, 0.0]], 32), Finish::LampGlass, 0.1, "headlamp ~");
    }
    b.rides("headlamp fins ~", (0..5).fold(Mesh::default(), |g, i| { let z = 0.965 + 0.017 * i as f32; g.with(&bead(&(0..=8).map(|k| o.nose(0.735 + 0.075 * k as f32 / 8.0, z, -0.022)).collect::<Vec<_>>(), 0.0024, 0.0024, false)) }), Finish::Steel, 0.1, "headlamp ~");
    let m = skin.keep(|p| marker(p) + 0.001);
    b.sheet("side marker lamp ~", m.clone().hem(0.0012, 0.010, |_| true), Finish::AmberLens, 3.0, 0.4, &soft);
    b.rides("side marker lamp shell ~", m.map(|p| p - Vec3::X * 0.012), Finish::Steel, 0.1, "side marker lamp ~");

    b.stage = 8;
    fam::bumper(b, o, "front", [[0.130, 0.0], [0.150, 0.34], [0.262, 0.60]], 0.480, [0.030, 0.062], 2.6, -0.066, "front rail ~", [0.240, 0.4165]);
    b.weld(on, "front wing ~", 0.05, 0.08, 0.8);
    b.weld(on, "wheel arch liner ~", 0.09, 0.10, 0.5);
    b.weld("front panel", on, 0.05, 0.10, 0.6);
    b.weld("front panel", "light bar", 0.04, 0.10, 0.6);
    b.weld("light bar", "headlamp ~", 0.05, 0.06, 1.0);
    b.weld("headlamp ~", "front wing ~", 0.04, 0.06, 1.0);
    b.weld("side marker lamp ~", "front wing ~", 0.03, 0.05, 1.0);
    b.weld("headlamp ~", on, 0.03, 0.08, 1.0);
}

fn doors(b: &mut Bench, skin: &Mesh) {
    let o = &SHAPE;
    let leaf = |f: fn(Vec3) -> f32, w: fn(Vec3) -> f32| (skin.keep(move |p| f(p) + GAP).drop(w), skin.keep(w));
    for (n, f, w, x, latch, kg) in [
        ("front door", front_door as fn(Vec3) -> f32, front_window as fn(Vec3) -> f32, [1.330f32, 2.245f32], "centre post ~", [24.0f32, 5.6f32]),
        ("sliding door", slide, slide_window, [2.340, 3.540], "rear post ~", [32.0, 9.5]),
    ] {
        let front = n == "front door";
        let (s, g) = leaf(f, w);
        fam::door(b, o, Leaf { name: n, skin: s.clone(), glass: g, x, z: [0.340, 1.190], kg, hinge: if front { "hinge post ~" } else { "centre post ~" }, latch, backward: false, casing: Finish::Moulded, pane: if front { Finish::Pane } else { Finish::Smoked }, winder: false });
        let on = format!("{n} ~");
        white(b, &format!("{n} two-tone ~"), &s.drop(|p| band(p) + 0.003), &on);
        b.rides(&format!("{n} dark band ~"), s.keep(band).offset(0.0012), Finish::Dial, 0.4, &on);
        // a strip of warm trim along the casing, over the armrest
        let [x0, x1] = x;
        let strip = Mesh::grid(50, 8, |s, t| { let (x, z) = (x0 + 0.05 + (x1 - x0 - 0.10) * s, 1.045 + 0.090 * t); c(x, o.wall(x, z, 0.074 + 0.004 * (t * PI).sin()), z) });
        b.rides(&format!("{n} trim strip ~"), strip.hem(0.002, 0.008, |_| true), Finish::Wood, 0.6, &format!("{n} casing ~"));
        handle(b, n, if front { 2.108 } else { 2.480 });
        b.rides(&format!("{n} sill edge ~"), skin.keep(move |p| f(p) + GAP).keep(|p| r(p).z - sill_line(r(p).x) - 0.030).offset(0.0016), Finish::Cladding, 0.5, &on);
    }
    for p in &mut b.parts {
        p.name = p.name.replace("sliding door hinges", "sliding door rollers");
    }
    // a pane within the pane slides open
    let small = |p: Vec3| { let q = r(p); if q.y < 0.45 || q.z < 1.1 { 1.0 } else { rounded(Vec2::new(q.x - 2.700, q.z - 1.500), Vec2::new(0.218, 0.158), 0.040) } };
    let hole = skin.keep(small);
    b.rides("sliding door vent pane line ~", bead(&rim_of(&hole, 160), 0.0030, 0.0022, true), Finish::Black, 0.2, "sliding door glass ~");
    b.rides("sliding door glass dark edge ~", skin.keep(slide_window).keep(|p| -(slide_window(p) + 0.036)).offset(-0.0066), Finish::Black, 0.1, "sliding door glass ~");
    let m = c(1.345, 1.040, 1.345);
    fam::mirror(b, "front door ~", m, c(1.360, 0.850, 1.250), Vec3::new(0.108, 0.098, 0.082), 0.55, Finish::Dial);
    b.rides("mirror turn lamp ~", bead(&(0..=14).map(|i| { let a = -0.20 + 1.75 * i as f32 / 14.0; m + Vec3::new(0.110 * a.sin(), -0.046, 0.083 * a.cos()) }).collect::<Vec<_>>(), 0.0030, 0.0050, false), Finish::White, 0.05, "front door ~");
    let line: Vec<Vec3> = (0..=50).map(|i| { let x = 3.612 + 0.752 * i as f32 / 50.0; o.side(x, split(x) - 0.008, -0.005) }).collect();
    b.rides("sliding door track ~", bead(&line, 0.0035, 0.0080, false), Finish::Black, 1.4, "body side ~");
}

/// A long handle one reaches behind, over a scooped dish.
fn handle(b: &mut Bench, n: &str, x: f32) {
    let o = &SHAPE;
    let on = format!("{n} ~");
    let s = |x: f32, z: f32, out: f32| o.side(x, z, out);
    let egg = |a: f32, t: f32, w: f32, h: f32| { let (y, x) = (t * TAU).sin_cos(); [w * a * x.signum() * x.abs().powf(0.80), h * a * y.signum() * y.abs().powf(0.85)] };
    b.rides(&format!("{n} handle dish ~"), Mesh::grid(20, 52, |a, t| { let [u, w] = egg(a, t, 0.122, 0.044); s(x + u, 1.045 + w, 0.0008 + 0.0014 * ease(0.86, 0.95, a) * ease(1.0, 0.97, a)) }), Finish::Under, 0.1, &on);
    let bar = path(&[s(x - 0.112, 1.052, 0.004), s(x - 0.085, 1.053, 0.020), s(x, 1.054, 0.027), s(x + 0.085, 1.053, 0.021), s(x + 0.112, 1.052, 0.004)], 0.010);
    b.rides(&format!("{n} handle ~"), Mesh::sweep(&bar, &ellipse(0.0070, 0.0165, 18), true, false, |_| Vec3::Y, bullet), Finish::Paint, 0.4, &on);
}

fn rear(b: &mut Bench, skin: &Mesh) {
    let (mild, soft) = (mild(), plastic());
    let o = &SHAPE;
    b.stage = 8;
    let g = skin.keep(|p| gate(p) + GAP);
    let metal = g.drop(gate_glass);
    b.sheet("tailgate", fold(metal.clone(), 0.002, 0.016).both(), Finish::Paint, 0.9, 19.0, &mild);
    let upper = |p: Vec3| { let q = r(p); split(q.x) - q.z };
    let dark = |p: Vec3| { let q = r(p); (1.306 - q.z).max(q.y - 0.95) };
    b.rides("tailgate two-tone", metal.keep(upper).drop(|p| dark(p) + 0.001).offset(0.0010).both(), Finish::Second, 0.4, "tailgate");
    b.rides("tailgate dark band", metal.keep(dark).offset(0.0011).both(), Finish::Dial, 0.2, "tailgate");
    let ribs = |p: Vec3| (-(gate(p) + 0.075)).min(-(gate_glass(p) - 0.004) + 0.044).min((r(p).y - 0.34).abs() - 0.035).max(gate(p) + 0.012);
    b.sheet("tailgate frame", metal.offset(-0.018).keep(ribs).hem(0.004, 0.006, |p| p.x.abs() > 1e-4).both(), Finish::Under, 0.9, 12.0, &mild);
    b.weld("tailgate frame", "tailgate", 0.040, 0.045, 4.0);
    fam::pane(b, "rear window", g.keep(gate_glass).both(), "tailgate", 4.0, 11.0, 0.0050, Finish::Smoked, &toughened());
    b.weld("rear window", "tailgate", 0.035, 0.05, 2.0);
    b.rides("rear window dark edge", g.keep(gate_glass).keep(|p| -(gate_glass(p) + 0.045)).offset(-0.0066).both(), Finish::Black, 0.1, "rear window");
    // a thin lip over the glass with the high lamp in its edge
    let lipped = |s: f32, t: f32| {
        let v = t * 2.0 - 1.0;
        let y = 0.640 * v;
        let root = o.top(4.560, y, 0.0015);
        let tip = c(4.696 - 0.085 * v * v, y, 1.757 - 0.012 * v * v);
        let under = o.tail(y, 1.732, 0.002);
        if s < 0.62 { root.lerp(tip, s / 0.62) + Vec3::Y * 0.007 * (s / 0.62 * PI).sin() } else { tip.lerp(under, (s - 0.62) / 0.38) }
    };
    b.rides("roof spoiler", Mesh::grid(20, 90, |s, t| lipped(0.62 * s, t)), Finish::Second, 2.0, "tailgate");
    b.rides("roof spoiler underside", Mesh::grid(10, 90, |s, t| lipped(0.62 + 0.38 * s, t)), Finish::Black, 0.6, "tailgate");
    b.rides("third brake lamp", Mesh::grid(4, 30, |s, t| lipped(0.66 + 0.18 * s, 0.5 + 0.13 * (t * 2.0 - 1.0)) - Vec3::Z * 0.0015), Finish::RedLens, 0.2, "tailgate");

    b.stage = 4;
    b.sheet("tail post ~", { let k: Vec<Vec3> = [[4.620, 0.620], [4.640, 0.850], [4.620, 1.080], [4.560, 1.350], [4.450, 1.580], [4.400, 1.700]].iter().map(|p| c(p[0], o.wall(p[0], p[1], 0.060), p[1])).collect(); beam(&k, 0.024, 0.030) }, Finish::Under, 1.4, 8.0, &hot());
    for (on, reach, kn) in [("tail wall", 0.18, 8.0), ("body side ~", 0.09, 7.0), ("roof rail ~", 0.12, 8.0), ("rear header", 0.18, 7.0)] {
        b.weld("tail post ~", on, reach, 0.045, kn);
    }
    b.bolt("tailgate", "rear header", c(4.500, 0.420, 1.770), 11.0);
    b.bolt_once("tailgate", "tail wall", c(4.830, 0.0, 0.640), 14.0);

    // one dark band from corner to corner, red within
    b.stage = 9;
    let lamps = skin.keep(|p| tail_lamp(p) + 0.001);
    let red = |p: Vec3| { let q = r(p); let line = ((q.z - 1.180).abs() - 0.0075).max(-q.y); let block = (tail_lamp(p) + 0.014).max(0.590 - q.y); line.max(tail_lamp(p) + 0.004).min(block) };
    let side = lamps.drop(|p| gate(p) - GAP);
    let mid = lamps.keep(|p| gate(p) + GAP);
    b.sheet("tail lamp ~", side.clone().offset(0.0030).hem(0.0015, 0.016, |_| true), Finish::Dial, 3.0, 1.2, &soft);
    b.weld("tail lamp ~", "body side ~", 0.035, 0.05, 1.5);
    b.rides("tail lamp reflector ~", side.keep(red).offset(0.0035), Finish::White, 0.1, "tail lamp ~");
    b.rides("tail lamp glow ~", side.keep(red).offset(0.0046), Finish::RedLens, 0.2, "tail lamp ~");
    b.sheet("tailgate lamp", mid.clone().offset(0.0030).hem(0.0015, 0.012, |p| p.x > 1e-4).both(), Finish::Dial, 3.0, 1.8, &soft);
    b.weld("tailgate lamp", "tailgate", 0.035, 0.07, 1.5);
    let glow = mid.keep(red).drop(|p| { let q = r(p); (q.z - 1.108).max(q.y - 0.690) });
    b.rides("tailgate lamp reflector", glow.clone().offset(0.0035).both(), Finish::White, 0.1, "tailgate lamp");
    b.rides("tailgate lamp glow", glow.offset(0.0046).both(), Finish::RedLens, 0.3, "tailgate lamp");
    b.rides("tailgate reversing lamp", mid.keep(|p| { let q = r(p); (tail_lamp(p) + 0.010).max(q.z - 1.106).max(q.y - 0.690) }).offset(0.0042).both(), Finish::LampGlass, 0.1, "tailgate lamp");
    b.rides("tail disc", turned(c(tail(0.0, 0.985) - 0.002, 0.0, 0.985), -Vec3::Z, &[[0.0, 0.066], [0.004, 0.0655], [0.007, 0.060], [0.0075, 0.0]], 64), Finish::Dial, 0.2, "tailgate");
    b.rides("tail disc ring", turned(c(tail(0.0, 0.985) - 0.002, 0.0, 0.985), -Vec3::Z, &[[0.002, 0.0760], [0.008, 0.0755], [0.0100, 0.0700], [0.0080, 0.0620]], 64), Finish::Second, 0.05, "tailgate");
    b.rides("rear plate", boxed(o.tail(0.0, 0.672, -0.008), [0.152, 0.076, 0.0012], 0.001), Finish::White, 0.2, "tailgate");
    b.rides("rear plate holder", boxed(o.tail(0.0, 0.672, -0.012), [0.160, 0.084, 0.0030], 0.002), Finish::Black, 0.2, "tailgate");
    let on = |y: f32, z: f32, out: f32| o.tail(y, z, out);
    b.rides("rear wiper", turned(on(0.060, 1.300, 0.0), Vec3::new(0.0, 0.33, -0.94), &[[0.0, 0.021], [0.020, 0.018], [0.026, 0.0]], 28).with(&Mesh::tube(&path(&[on(0.060, 1.300, 0.022), on(-0.120, 1.338, 0.024), on(-0.300, 1.350, 0.016)], 0.02), 0.0060, 10)).with(&bead(&(0..=14).map(|i| on(-0.080 - 0.360 * i as f32 / 14.0, 1.345 + 0.008 * i as f32 / 14.0, 0.008)).collect::<Vec<_>>(), 0.0042, 0.0060, false)), Finish::Black, 0.6, "tailgate");

    b.stage = 10;
    let walls = skin.drop(|p| gate(p) - GAP);
    let cover = walls.keep(|p| skirt(p) + GAP);
    b.sheet("rear bumper cover", fold(cover.clone(), 0.003, 0.014).both(), Finish::Paint, 3.0, 7.6, &soft);
    b.rides("rear bumper dark foot", cover.keep(|p| { let q = r(p); q.z - 0.300 - 0.020 * ease(0.4, 0.9, q.y) }).offset(0.0020).hem(0.001, 0.004, |p| p.x > 1e-4).both(), Finish::Cladding, 1.4, "rear bumper cover");
    let lamp = |p: Vec3| { let q = r(p); rounded(Vec2::new(q.y - 0.768, q.z - 0.456), Vec2::new(0.034, 0.057), 0.012) };
    let low = cover.keep(lamp);
    b.rides("rear reflector ~", low.offset(0.0020).hem(0.001, 0.003, |_| true), Finish::RedLens, 0.2, "rear bumper cover");
    b.rides("rear parking eyes ~", [0.32f32, 0.62].iter().fold(Mesh::default(), |g, y| g.with(&turned(on(*y, 0.470, 0.0005), Vec3::new(0.12, 0.0, -1.0), &[[0.0, 0.012], [0.0014, 0.011], [0.002, 0.0]], 28))), Finish::Paint, 0.05, "rear bumper cover");
    b.stage = 8;
    fam::bumper(b, o, "rear", [[4.860, 0.0], [4.835, 0.36], [4.760, 0.60]], 0.500, [0.026, 0.052], 2.0, 0.0, "tail wall", [4.800, 0.460]);
    b.weld("rear bumper cover", "rear bumper beam", 0.14, 0.16, 1.0);
    b.weld("rear bumper cover", "body side ~", 0.05, 0.08, 0.8);
    b.weld("rear bumper cover", "tail wall", 0.18, 0.10, 1.0);

    // the flap over the charging socket, a fin on the roof, black sills
    let flap = |p: Vec3| { let q = r(p); if q.y < 0.7 || q.x < 4.2 { 1.0 } else { rounded(Vec2::new(q.x - 4.455, q.z - 0.945), Vec2::new(0.080, 0.080), 0.030) } };
    let patch = skin.keep(flap);
    b.rides("charging flap line right", bead(&rim_of(&patch, 120), 0.0016, 0.0010, true).map(|p| Vec3::new(-p.x, p.y, p.z)).flipped(), Finish::Black, 0.05, "body side right");
    let f = o.top(4.330, 0.0, 0.0);
    b.rides("roof fin", Mesh::grid(24, 30, |s, t| { let u = s; let v = t * 2.0 - 1.0; let h = 0.062 * (u.powf(1.3)) * ease(1.0, 0.86, u); f + Vec3::new(0.026 * v * (1.0 - 0.3 * u) * (1.0 - v.abs().powi(6) * 0.0), h * (1.0 - v.abs().powf(2.2)), -0.150 * u - 0.030 * (1.0 - v.abs()) * u) }), Finish::Dial, 0.3, "roof");
    let sill = skin.keep(|p| { let q = r(p); (q.z - sill_line(q.x)).max(1.232 - q.x).max(q.x - 3.620).max(0.80 - q.y) });
    b.rides("sill cladding ~", sill.offset(0.0010).hem(0.001, 0.020, |_| true), Finish::Cladding, 2.4, "sill ~");
}

// ---- what carries it ----

/// A rear wheel on five links, spring and damper apart.
fn rear_corner(b: &mut Bench, top: Vec3) {
    let o = &SHAPE;
    let g = "rear ~ corner";
    let v = Vec3::new;
    let hub = o.hub(true) - Vec3::X * 0.090;
    let lo = hub + v(-0.030, -0.125, 0.030);
    let hi = hub + v(-0.050, 0.150, 0.010);
    b.lump("rear upright ~", Mesh::tube(&path(&[lo, hub - Vec3::X * 0.020, hi], 0.012), 0.027, 18).with(&rod(hub - Vec3::X * 0.045, hub + Vec3::X * 0.065, 0.044)).with(&blob(Vec3::splat(0.026)).moved(lo)), Finish::Silver, 8.0, g);
    let arm = |a: Vec3, e: Vec3, w: f32, h: f32| Mesh::sweep(&path(&[a, a.lerp(e, 0.5) - Vec3::Y * 0.012, e], 0.015), &ellipse(w, h, 18), true, false, |_| Vec3::Y, |_| 1.0);
    let feet = [c(REAR + 0.180, 0.400, 0.255), c(REAR - 0.190, 0.420, 0.270)];
    b.lump("rear lower arm ~", arm(feet[0], lo, 0.062, 0.016), Finish::Under, 6.0, g);
    b.inner("rear front link ~", arm(feet[1], lo + v(0.0, 0.010, 0.050), 0.016, 0.014), Finish::Under, 2.2, g);
    b.inner("rear upper link ~", rod(c(REAR + 0.030, 0.420, 0.490), hi, 0.013).with(&rod(c(REAR - 0.160, 0.440, 0.480), hi, 0.013)), Finish::Silver, 2.4, g);
    b.inner("rear toe link ~", rod(c(REAR + 0.150, 0.400, 0.330), hub + v(-0.040, -0.040, -0.120), 0.010), Finish::Black, 1.0, g);
    fam::leg(b, "rear", hub + v(-0.105, -0.080, -0.110), top, 0.064, g);
    fam::brake(b, "rear", hub, 0.170, 7.0, g);
    b.bolt("rear lower arm ~", "rear subframe", feet[0], 28.0);
    b.bolt("rear damper ~", "rear wheelhouse ~", top, 26.0);
    b.bolt("rear damper ~", "rear lower arm ~", hub + v(-0.105, -0.100, -0.110), 26.0);
}

fn works(b: &mut Bench) {
    let v = Vec3::new;
    let o = &SHAPE;
    // the battery: one flat case between the sills, bolted along both sides
    b.stage = 4;
    b.lump("battery pack", boxed(c(2.400, 0.0, 0.238), [0.730, 0.068, 0.985], 0.014), Finish::Silver, 560.0, "battery pack");
    b.inner("battery pack ribs", (0..12).fold(Mesh::default(), |g, i| g.with(&boxed(c(1.490 + 0.165 * i as f32, 0.0, 0.309), [0.700, 0.004, 0.010], 0.003))).with(&(0..11).fold(Mesh::default(), |g, i| { let x = 1.500 + 0.180 * i as f32; g.with(&boxed(c(x, 0.752, 0.225), [0.030, 0.018, 0.026], 0.005)).with(&boxed(c(x, -0.752, 0.225), [0.030, 0.018, 0.026], 0.005)) })), Finish::Silver, 14.0, "battery pack");
    b.inner("battery pack cables", [0.0f32, 0.035].iter().fold(Mesh::default(), |g, d| g.with(&Mesh::tube(&path(&[c(1.457, 0.040 + d, 0.262), c(1.380, 0.040 + d, 0.264)], 0.03), 0.0095, 14)).with(&Mesh::tube(&path(&[c(3.350, 0.040 + d, 0.262), c(3.420, 0.040 + d, 0.264)], 0.03), 0.0095, 14))), Finish::Amber, 2.0, "battery pack");
    for i in 0..9 {
        b.bolt("battery pack", "sill ~", c(1.480 + 0.230 * i as f32, 0.790, 0.250), 30.0);
    }
    for x in [1.62, 2.00, 2.60, 3.10] {
        b.bolt("battery pack", if x < 2.20 { "front floor" } else { "rear floor" }, c(x, 0.300, 0.325), 14.0);
    }
    subframe(b, o, "front", [0.400, 0.500, 1.040, 1.180], 0.250);
    subframe(b, o, "rear", [3.640, 3.790, 4.290, 4.440], 0.270);
    b.bolt("front subframe", "front rail ~", c(0.400, 0.450, 0.390), 30.0);
    b.bolt("front subframe", "rail foot ~", c(1.180, 0.460, 0.350), 30.0);
    b.bolt("rear subframe", "rear rail ~", c(3.640, 0.500, 0.450), 30.0);
    b.bolt("rear subframe", "rear rail ~", c(4.440, 0.500, 0.440), 30.0);
    b.stage = 4;
    motor(b, o, "front", c(0.880, -0.020, 0.420), 0.80, false);
    motor(b, o, "rear", c(4.080, -0.020, 0.430), 1.10, true);
    b.stage = 3;
    let feet = [c(0.790, 0.400, 0.275), c(0.985, 0.400, 0.275)];
    fam::struts(b, o, &BONES, feet, c(0.640, 0.0, 0.330), 0.178);
    for p in feet { b.bolt("lower arm ~", "front subframe", p, 26.0); }
    b.bolt("steering rack", "front subframe", c(0.620, 0.330, 0.300), 16.0);
    rear_corner(b, c(REAR + 0.140, 0.590, 0.800));
    let bar = |ax: f32, s: f32| Mesh::tube(&path(&[c(ax + 0.10 * s, 0.620, 0.330), c(ax + 0.230 * s, 0.560, 0.345), c(ax + 0.290 * s, 0.420, 0.330), c(ax + 0.290 * s, 0.0, 0.330)], 0.015), 0.012, 14).both();
    b.lump("rear anti-roll bar", bar(REAR, 1.0), Finish::Black, 4.4, "rear anti-roll bar");
    b.bolt("rear anti-roll bar", "rear subframe", c(REAR + 0.290, 0.400, 0.320), 12.0);

    // the short nose: radiator and fan, bottles behind the white panel, the small battery
    b.stage = 4;
    b.lump("radiator", boxed(c(0.235, 0.0, 0.480), [0.330, 0.170, 0.020], 0.006).with(&(0..22).fold(Mesh::default(), |g, i| g.with(&boxed(c(0.213, 0.0, 0.325 + 0.0148 * i as f32), [0.318, 0.0018, 0.003], 0.001)))).with(&boxed(c(0.235, 0.343, 0.480), [0.020, 0.174, 0.026], 0.010)).with(&boxed(c(0.235, -0.343, 0.480), [0.020, 0.174, 0.026], 0.010)), Finish::Silver, 13.0, "radiator");
    b.inner("radiator fan", turned(c(0.268, 0.0, 0.480), -Vec3::Z, &[[0.0, 0.162], [0.028, 0.162], [0.030, 0.154], [0.006, 0.150]], 64).with(&(0..9).fold(Mesh::default(), |g, i| g.with(&boxed(v(0.0, 0.090, 0.0), [0.024, 0.058, 0.003], 0.002).turned(Quat::from_rotation_y(0.45)).turned(Quat::from_rotation_z(i as f32 * TAU / 9.0)).moved(c(0.284, 0.0, 0.480))))).with(&turned(c(0.260, 0.0, 0.480), -Vec3::Z, &[[0.0, 0.0], [0.0, 0.046], [0.040, 0.042], [0.046, 0.0]], 32)), Finish::Black, 4.5, "radiator");
    b.lump("washer tank", boxed(c(0.430, -0.470, 0.720), [0.060, 0.090, 0.060], 0.02).with(&turned(c(0.400, -0.450, 0.805), Vec3::Y, &[[0.0, 0.022], [0.050, 0.022], [0.052, 0.030], [0.066, 0.030], [0.068, 0.0]], 24)), Finish::White, 4.0, "washer tank");
    b.lump("coolant bottle", boxed(c(0.420, 0.250, 0.760), [0.075, 0.060, 0.055], 0.025).with(&turned(c(0.400, 0.250, 0.816), Vec3::Y, &[[0.0, 0.020], [0.020, 0.020], [0.021, 0.028], [0.036, 0.027], [0.038, 0.0]], 24)), Finish::White, 2.6, "coolant bottle");
    b.lump("starter battery", boxed(c(0.470, 0.440, 0.700), [0.085, 0.090, 0.110], 0.010).with(&boxed(c(0.470, 0.440, 0.795), [0.080, 0.006, 0.105], 0.004)), Finish::Black, 14.0, "starter battery");
    b.lump("brake actuator", boxed(c(0.960, 0.400, 0.850), [0.060, 0.055, 0.075], 0.014).with(&turned(c(0.900, 0.400, 0.860), Vec3::Z, &[[0.0, 0.040], [0.070, 0.040], [0.074, 0.0]], 32)), Finish::Silver, 5.5, "brake actuator");
    b.lump("fan housing", boxed(c(0.640, -0.120, 0.880), [0.300, 0.090, 0.090], 0.03), Finish::Black, 9.0, "fan housing");
    b.lump("charger", boxed(c(4.560, 0.0, 0.530), [0.260, 0.062, 0.150], 0.014), Finish::Silver, 26.0, "charger");
    b.bolt("charger", "boot floor", c(4.560, 0.200, 0.600), 10.0);

    let (star, nuts) = fam::star_wheel(5, [0.062, 0.0560, 0.0900], &[[0.0, 0.040], [0.045, 0.041], [0.080, 0.052], [0.115, 0.066], [0.160, 0.074], [0.196, 0.078]], 1.265);
    let disc = turned(Vec3::X * 0.086, Vec3::X, &[[0.0, 0.040], [0.006, 0.0395], [0.010, 0.036], [0.012, 0.0]], 48);
    // a flat silver disc covers the middle of the white wheel; its edge follows the arms
    let step = TAU / 5.0;
    let cover = Mesh::grid(26, 200, |a, t| {
        let w = t * TAU;
        let k = ((w / step).rem_euclid(1.0) - 0.5).abs() * 2.0;
        let r = (0.158 + 0.030 * ease(0.35, 0.75, k)) * a.max(0.02);
        let (s, c) = w.sin_cos();
        Vec3::new(glide(&[[0.0, 0.090], [0.05, 0.090], [0.08, 0.096], [0.15, 0.099], [0.19, 0.098]], r) + 0.004 * ease(1.0, 0.94, a), r * c, r * s)
    });
    fam::wheels(b, o, "rear ~ corner", &star, Finish::White, &[("nuts", &nuts, Finish::Steel), ("cap", &disc, Finish::Dial), ("cover", &cover, Finish::Silver)], [15.5, 15.0]);
}

// ---- the inside ----

fn inside(b: &mut Bench) {
    let soft = plastic();
    let o = &SHAPE;
    let f = &BONES;
    b.stage = 5;
    let seat = Chair { x: 1.800, y: 0.420, h: 0.820, floor: 0.390, wide: 0.262, tall: 0.630, bolster: 0.026, ribs: 0.0, cloth: Finish::Leather };
    fam::chair(b, o, &seat);
    for (i, x) in f.seats.into_iter().enumerate() {
        b.bolt("front seat runners ~", &format!("floor crossmember {}", i + 1), c(x, 0.420, 0.395), 14.0);
    }
    // warm piping where the bolsters meet the middle
    let pipe = |line: &[[f32; 2]], wide: [f32; 2], a: f32| {
        let k = Curve::new(line);
        [-0.60f32, 0.60].iter().fold(Mesh::default(), |g, q| {
            let l: Vec<Vec3> = (0..=60)
                .map(|i| {
                    let t = a + (0.98 - a) * i as f32 / 60.0;
                    let ([u0, z0], [u, z], [u1, z1]) = (k.at(k.len() * (t - 0.01)), k.at(k.len() * t), k.at(k.len() * (t + 0.01)));
                    let d = Vec2::new(u1 - u0, z1 - z0).normalize_or_zero();
                    c(seat.x + u + 0.004 * d.y, seat.y + (wide[0] + (wide[1] - wide[0]) * t) * q, seat.h + z - 0.004 * d.x)
                })
                .collect();
            g.with(&bead(&l, 0.0042, 0.0042, false))
        })
    };
    let w = seat.wide;
    let up = seat.tall / 0.560;
    b.rides("front seat cushion piping ~", pipe(&[[-0.238, -0.010], [-0.140, 0.010], [0.060, -0.010], [0.190, -0.020]], [w, w * 0.97], 0.02), Finish::Wood, 0.05, "front seat cushion ~");
    b.rides("front seat back piping ~", pipe(&[[0.205, 0.020], [0.242, 0.140 * up], [0.292, 0.330 * up], [0.332, 0.480 * up], [0.360, 0.552 * up]], [w * 0.96, w * 0.83], 0.02), Finish::Wood, 0.05, "front seat back ~");
    b.inner("front seat motors ~", [-0.10f32, 0.10].iter().fold(Mesh::default(), |g, x| g.with(&boxed(c(1.800 + x, 0.420, 0.560), [0.140, 0.040, 0.070], 0.012))), Finish::Black, 18.0, "front seat ~");
    // a folding rest on each side of both chairs
    b.inner("front armrests ~", [-0.300f32, 0.300].iter().fold(Mesh::default(), |g, s| g.with(&boxed(Vec3::ZERO, [0.030, 0.026, 0.155], 0.022).turned(Quat::from_rotation_x(-0.10)).moved(c(1.905, 0.420 + s, 1.085)))), Finish::Leather, 2.0, "front seat ~");
    // a bench for three, and one for two behind it
    let mut extra = Bench { stage: b.stage, ..Bench::default() };
    fam::whole_bench(&mut extra, o, 2.760, 0.800, [0.480, 0.600, 0.700], &[-0.44, 0.0, 0.44], Finish::Leather);
    extra.lump("rear seat legs", [-0.58f32, 0.0, 0.58].iter().fold(Mesh::default(), |m, y| m.with(&boxed(c(2.780, *y, 0.545), [0.030, 0.165, 0.210], 0.012))), Finish::Black, 20.0, "rear seat");
    let other = |s: &str| s.replace("rear ", "middle ");
    for mut p in extra.parts {
        p.name = other(&p.name);
        p.role = match p.role { Role::Lump(g, hard) => Role::Lump(other(&g), hard), Role::Rides(on) => Role::Rides(other(&on)), sheet => sheet };
        b.parts.push(p);
    }
    for (x, y) in [(2.620, 0.580), (2.940, 0.580)] { b.bolt("middle seat legs", "rear floor", c(x, y, 0.385), 16.0); }
    fam::whole_bench(b, o, 3.860, 0.930, [0.440, 0.560, 0.560], &[-0.30, 0.30], Finish::Leather);
    b.lump("rear seat legs", [-0.46f32, 0.46].iter().fold(Mesh::default(), |m, y| m.with(&boxed(c(3.880, *y, 0.725), [0.026, 0.110, 0.180], 0.012))), Finish::Black, 12.0, "rear seat");
    for x in [3.740, 4.020] { b.bolt("rear seat legs", "boot floor", c(x, 0.460, 0.625), 14.0); }

    let pan = |x0: f32, x1: f32, w: f32| Mesh::grid(((x1 - x0) / 0.03) as usize, 60, move |s, t| { let (x, y) = (x0 + (x1 - x0) * s, w * (t * 2.0 - 1.0)); c(x, y, fam::pan(f, x, y) + 0.018) });
    b.rides("front carpet", pan(1.215, 2.230, 0.800), Finish::Carpet, 26.0, "front floor");
    b.rides("rear carpet", pan(2.250, 3.440, 0.800), Finish::Carpet, 28.0, "rear floor");
    b.rides("load carpet", Mesh::grid(30, 50, |s, t| c(3.500 + 1.270 * s, 0.590 * (t * 2.0 - 1.0), f.bed + 0.020)), Finish::Carpet, 14.0, "boot floor");
    b.rides("floor mat ~", Mesh::grid(20, 16, |s, t| { let (x, y) = (1.330 + 0.420 * s, 0.190 + 0.470 * t); c(x, y, fam::pan(f, x, y) + 0.026) }).hem(0.002, 0.004, |_| true), Finish::Weave, 1.0, "front floor");
    let casing = |x0: f32, x1: f32, z0: f32, z1: f32| Mesh::grid(50, 24, move |s, t| { let (x, z) = (x0 + (x1 - x0) * s, z0 + (z1 - z0) * t); c(x, o.wall(x, z, 0.095 + 0.030 * ease(0.62, 0.52, t)), z) });
    b.rides("side casing ~", casing(3.660, 4.600, 0.640, 1.270), Finish::Moulded, 9.0, "body side ~");
    b.rides("side casing strip ~", Mesh::grid(40, 6, |s, t| { let (x, z) = (3.700 + 0.860 * s, 1.120 + 0.080 * t); c(x, o.wall(x, z, 0.099), z) }), Finish::Wood, 0.6, "body side ~");
    b.rides("sill trim ~", Mesh::grid(50, 10, |s, t| c(1.330 + 2.140 * s, 0.775 + 0.075 * t, 0.378 - 0.012 * (1.0 - t) - 0.03 * (1.0 - t).powi(6))), Finish::Cladding, 1.6, "sill ~");
    let post = |k: &'static [[f32; 2]], w: f32, d: f32| { let l = Curve::new(k); Mesh::grid(30, 8, move |s, t| { let [x, z] = l.at(l.len() * s); let x = x + w * (t - 0.5); c(x, o.wall(x, z, d + 0.012 * (1.0 - (2.0 * t - 1.0).powi(4))), z) }) };
    b.rides("post trim ~", post(&[[2.300, 0.420], [2.302, 0.800], [2.312, 1.250], [2.328, 1.680]], 0.130, 0.090), Finish::Moulded, 1.2, "centre post ~");
    b.rides("rear post trim ~", post(&[[3.650, 1.180], [3.640, 1.300], [3.610, 1.680]], 0.110, 0.090), Finish::Moulded, 0.8, "rear post ~");
    b.rides("tail post trim ~", post(&[[4.420, 1.280], [4.380, 1.500], [4.340, 1.660]], 0.260, 0.085), Finish::Moulded, 0.8, "body side ~");
    b.rides("screen pillar trim ~", { let l = Curve::new(&[[0.900, 1.270], [1.120, 1.440], [1.430, 1.665]]); Mesh::grid(30, 6, move |s, t| { let [x, z] = l.at(l.len() * s); let (x, z) = (x + 0.050 * (t - 0.5), z - 0.040 * (t - 0.5)); c(x, o.wall(x, z, 0.078), z) }) }, Finish::Black, 0.6, "screen pillar ~");

    // the dash: a deep dark shelf under the glass, pale below, a warm strip from door to door
    b.stage = 5;
    let keys: &[[f32; 2]] = &[[0.880, 1.130], [0.980, 1.150], [1.180, 1.160], [1.330, 1.150], [1.374, 1.130], [1.376, 1.112], [1.354, 1.106], [1.350, 1.074], [1.364, 1.064], [1.425, 1.054], [1.440, 1.040], [1.436, 1.004], [1.418, 0.988], [1.420, 0.930], [1.396, 0.850], [1.340, 0.785], [1.260, 0.750]];
    let sheet = |k: &[[f32; 2]], n: usize, wide: f32, out: f32| {
        let prof = Curve::new(k);
        Mesh::grid(n, 120, |s, t| {
            let [x, z] = prof.at(prof.len() * s);
            let y = wide * (t * 2.0 - 1.0);
            let e = (y / 0.80).abs().powi(4);
            c(x - 0.020 * e * ease(1.0, 1.3, x), y, z - 0.010 * e)
        })
        .offset(out)
    };
    let dash = sheet(keys, 80, 0.800, 0.0);
    b.sheet("dash top", dash.keep(|p| 1.069 - p.y), Finish::Black, 3.0, 10.0, &soft);
    b.sheet("dash", dash.drop(|p| 1.070 - p.y), Finish::Fascia, 3.0, 14.0, &soft);
    b.weld("dash", "dash top", 0.03, 0.05, 3.0);
    b.weld("dash top", "scuttle box", 0.15, 0.14, 4.0);
    b.bolt("dash", "hinge post ~", c(1.330, 0.800, 1.000), 8.0);
    let far = Mesh::grid(24, 90, |s, t| { let y = 0.745 * (t * 2.0 - 1.0); let x = foot(y.abs()) + 0.100; c(x + (1.000 - x) * s, y, 1.182 - 0.027 * s - 0.014 * (y / 0.745).powi(4)) });
    b.rides("dash top shelf", far, Finish::Black, 2.4, "dash top");
    // a slot from door to door hides the vents; below it lies a shelf with a bright edge
    let bend = |y: f32| 0.020 * (y / 0.80).abs().powi(4);
    let slats = (0..3).fold(Mesh::default(), |g, i| g.with(&bead(&(0..=40).map(|k| { let y = 0.785 * (k as f32 / 20.0 - 1.0); c(1.366 - bend(y), y, 1.081 + 0.0105 * i as f32 - 0.5 * bend(y)) }).collect::<Vec<_>>(), 0.0060, 0.0022, false)));
    b.rides("vents", slats, Finish::Dial, 0.8, "dash top");
    b.rides("vent sliders", [-0.690f32, -0.250, 0.250, 0.690].iter().fold(Mesh::default(), |m, y| m.with(&boxed(c(1.374 - bend(*y), *y, 1.0915), [0.004, 0.006, 0.004], 0.001))), Finish::Silver, 0.1, "dash top");
    b.rides("dash shelf", sheet(&[[1.366, 1.0640], [1.395, 1.0600], [1.424, 1.0542]], 6, 0.785, 0.0020), Finish::Weave, 0.9, "dash");
    b.rides("dash strip", sheet(&[[1.427, 1.0530], [1.440, 1.0400], [1.436, 1.0040], [1.424, 0.9930]], 12, 0.785, 0.0020), Finish::Silver, 0.6, "dash");
    let low = |y0: f32, y1: f32, z0: f32, z1: f32, out: f32| Mesh::grid(12, 24, move |s, t| { let (y, z) = (y0 + (y1 - y0) * t, z0 + (z1 - z0) * s); c(glide(&[[0.785, 1.340], [0.850, 1.396], [0.930, 1.420], [0.988, 1.418]], z) - bend(y) + out, y, z) }).flipped().hem(0.003, 0.006, |_| true);
    b.rides("driver switch panel", low(0.590, 0.775, 0.872, 0.978, 0.003), Finish::Wood, 0.4, "dash");
    b.rides("light keys", low(0.690, 0.760, 0.888, 0.964, 0.006), Finish::Black, 0.2, "dash");
    b.rides("glove lid", low(-0.700, -0.260, 0.806, 0.970, 0.003), Finish::Fascia, 0.9, "dash");
    b.rides("glove lid handle", low(-0.530, -0.430, 0.945, 0.962, 0.006), Finish::Black, 0.1, "dash");
    // the big screen stands free in the middle, with a sill of keys under it
    let lean = Quat::from_rotation_x(0.14);
    let mid = c(1.462, 0.0, 1.118);
    b.rides("screen", boxed(Vec3::ZERO, [0.152, 0.094, 0.010], 0.009).turned(lean).moved(mid), Finish::Black, 1.4, "dash");
    b.rides("screen face", boxed(-Vec3::Z * 0.0106, [0.146, 0.088, 0.0006], 0.0004).turned(lean).moved(mid), Finish::Dial, 0.1, "dash");
    b.rides("screen foot", rod(mid + Vec3::Z * 0.008, c(1.372, 0.0, 1.085), 0.026), Finish::Black, 0.4, "dash");
    b.rides("key shelf", boxed(c(1.462, 0.0, 1.012), [0.150, 0.010, 0.040], 0.009), Finish::Silver, 0.6, "dash");
    b.rides("keys", (0..4).fold(Mesh::default(), |g, i| g.with(&boxed(c(1.474, -0.069 + 0.046 * i as f32, 1.0235), [0.019, 0.003, 0.012], 0.002))), Finish::Black, 0.2, "dash");
    // a loose box between the chairs, with cups in its lid
    b.rides("centre box", boxed(c(1.760, 0.0, 0.520), [0.120, 0.140, 0.230], 0.030), Finish::Fascia, 6.0, "front floor");
    b.rides("centre box tray", boxed(c(1.760, 0.0, 0.662), [0.105, 0.005, 0.210], 0.004), Finish::Black, 0.8, "front floor");
    b.rides("centre box strip", boxed(c(1.995, 0.0, 0.540), [0.100, 0.100, 0.004], 0.003), Finish::Wood, 0.3, "front floor");
    helm(b);
    fam::pedals(b, "bulkhead", c(1.270, 0.400, 0.560), false);
    b.lump("heater box", boxed(c(1.200, -0.080, 0.930), [0.340, 0.110, 0.080], 0.03), Finish::Black, 20.0, "heater box");
    b.bolt("heater box", "bulkhead", c(1.060, 0.160, 0.900), 5.0);
    b.rides("cabin mirror", boxed(c(1.480, 0.0, 1.600), [0.118, 0.034, 0.012], 0.010).with(&rod(c(1.470, 0.0, 1.618), c(1.390, 0.0, 1.735), 0.007)), Finish::Black, 0.4, "roof");
    b.rides("camera box", boxed(c(1.360, 0.0, 1.728), [0.070, 0.022, 0.060], 0.014), Finish::Black, 0.4, "roof");
    b.rides("sun visors", [-0.33f32, 0.33].iter().fold(Mesh::default(), |g, y| g.with(&boxed(Vec3::ZERO, [0.190, 0.085, 0.009], 0.008).turned(Quat::from_rotation_x(-1.25)).moved(c(1.560, *y, 1.765)))), Finish::Lining, 0.9, "roof");
    b.rides("roof lamp", boxed(c(1.740, 0.0, 1.800), [0.080, 0.010, 0.060], 0.008), Finish::LampGlass, 0.2, "roof");
    let loom = path(&[c(1.180, -0.560, 0.700), c(1.260, -0.700, 0.500), c(1.400, -0.740, 0.410), c(3.420, -0.740, 0.410)], 0.03);
    b.rides("wiring loom", Mesh::tube(&loom, 0.019, 14), Finish::Rubber, 30.0, "rear floor");
    let sh = |x: f32, z: f32, d: f32| c(x, o.wall(x, z, d), z);
    fam::belt(b, "front belt ~", "centre post ~", &[sh(2.320, 1.500, 0.112), sh(2.310, 1.080, 0.140), sh(2.300, 0.460, 0.140)]);
    fam::belt(b, "middle belt ~", "body side ~", &[sh(3.640, 1.560, 0.115), sh(3.560, 1.080, 0.190), sh(3.480, 0.640, 0.200)]);
    fam::belt(b, "rear belt ~", "body side ~", &[sh(4.400, 1.560, 0.115), sh(4.300, 1.200, 0.170), sh(4.180, 0.980, 0.200)]);
    let at = |y: f32, d: f32, out: f32| { let k = foot(y) + d; let z = (0..200).map(|i| 1.10 + 0.002 * i as f32).find(|z| nose(y.abs(), *z) >= k).unwrap_or(1.30); c(k, y, z) + Vec3::new(0.0, 0.80, 0.60) * out };
    b.stage = 9;
    fam::wipers(b, "cowl louvre", &[
        [at(0.620, 0.016, 0.004), at(0.250, 0.055, 0.022), at(0.560, 0.062, 0.010), at(-0.080, 0.070, 0.010)],
        [at(-0.080, 0.016, 0.004), at(-0.420, 0.055, 0.022), at(-0.150, 0.066, 0.010), at(-0.680, 0.070, 0.010)],
    ]);
    // the piping of the seats is the same warm colour as the strips
    for p in &mut b.parts {
        if p.name.contains("stitches") { p.finish = Finish::Wood; }
    }
}

/// A pale wheel with a flat middle, a slim screen riding on the column, a stout stalk for the gears.
fn helm(b: &mut Bench) {
    let g = "steering wheel";
    let m = c(1.560, 0.420, 1.130);
    let axis = Vec3::new(0.0, 0.52, -0.854).normalize();
    let up = (Vec3::Y - axis * axis.y).normalize();
    let out = axis.cross(up).normalize();
    let at = |x: f32, y: f32, d: f32| m + out * x + up * y + axis * d;
    let ring: Vec<Vec3> = (0..120).map(|i| { let (s, c) = (i as f32 / 120.0 * TAU).sin_cos(); at(0.186 * c, 0.182 * s * if s < 0.0 { 0.94 } else { 1.0 }, 0.0) }).collect();
    b.lump("steering wheel", Mesh::sweep(&ring, &ellipse(0.0145, 0.0160, 18), true, true, |_| axis, |_| 1.0), Finish::Fascia, 1.8, g);
    b.inner("steering wheel spokes", [1.0f32, -1.0].iter().fold(Mesh::default(), |g, s| g.with(&Mesh::sweep(&path(&[at(0.050 * s, 0.0, -0.014), at(0.120 * s, 0.004, -0.008), at(0.176 * s, 0.006, 0.0)], 0.01), &ellipse(0.028, 0.0090, 16), true, false, |_| axis, |_| 1.0))).with(&Mesh::sweep(&path(&[at(0.0, -0.040, -0.016), at(0.0, -0.110, -0.010), at(0.0, -0.166, 0.0)], 0.01), &ellipse(0.024, 0.0080, 16), true, false, |_| axis, |_| 1.0)), Finish::Fascia, 0.9, g);
    let pad = Mesh::grid(30, 60, |a, t| {
        let (s, c) = (t * TAU).sin_cos();
        let f = |v: f32| v.signum() * v.abs().powf(0.60);
        let e = (1.0 - (1.0 - a).powi(3)).min(1.0);
        at(f(c) * 0.088 * e, f(s) * 0.056 * e, 0.012 - 0.046 * a.powi(4))
    });
    b.inner("steering wheel pad", pad, Finish::Fascia, 1.0, g);
    let q = Quat::from_rotation_arc(Vec3::NEG_Z, axis);
    b.inner("steering wheel keys", [1.0f32, -1.0].iter().fold(Mesh::default(), |g, s| g.with(&boxed(Vec3::ZERO, [0.024, 0.017, 0.003], 0.0028).turned(q).moved(at(0.128 * s, 0.004, 0.004)))), Finish::Black, 0.1, g);
    let foot = m - axis * 0.300;
    b.lump("steering column", Mesh::sweep(&[m - axis * 0.040, m - axis * 0.120, foot], &ellipse(0.050, 0.050, 24), true, false, |_| up, |_| 1.0).with(&rod(foot, c(1.080, 0.360, 0.560), 0.011)), Finish::Fascia, 7.0, g);
    b.inner("stalks", Mesh::tube(&path(&[at(-0.040, 0.0, -0.090), at(-0.110, 0.004, -0.080), at(-0.165, 0.010, -0.066)], 0.01), 0.0075, 12).with(&boxed(Vec3::ZERO, [0.012, 0.016, 0.050], 0.008).turned(Quat::from_rotation_z(1.2)).turned(q).moved(at(0.125, 0.004, -0.085))).with(&rod(at(0.040, 0.0, -0.090), at(0.125, 0.004, -0.085), 0.011)), Finish::Black, 0.4, g);
    let s = m - axis * 0.150 + Vec3::Y * 0.150;
    b.inner("dial screen", boxed(Vec3::ZERO, [0.074, 0.044, 0.009], 0.008).turned(q).moved(s).with(&boxed(m - axis * 0.150 + Vec3::Y * 0.080, [0.040, 0.045, 0.014], 0.008)), Finish::Fascia, 0.5, g);
    b.inner("dial screen face", boxed(-Vec3::Z * 0.0096, [0.069, 0.039, 0.0006], 0.0004).turned(q).moved(s), Finish::Dial, 0.05, g);
    b.bolt_once("steering column", "dash", m - axis * 0.240, 9.0);
    b.bolt_once("steering column", "bulkhead", c(1.090, 0.360, 0.580), 7.0);
}

/// What only this shell has: the sill under the big glass, far ahead of the bulkhead, the tray
/// between the two, and the second post before the front door.
fn extra(b: &mut Bench) {
    let o = &SHAPE;
    b.stage = 1;
    let at = |y: f32| c(foot(y.abs()) + 0.075, y, 1.150);
    b.sheet("screen sill", beam(&[at(-0.740), at(-0.45), at(0.0), at(0.45), at(0.740)], 0.026, 0.024), Finish::Under, 1.3, 5.0, &hot());
    b.sheet("cowl tray", Mesh::grid(16, 60, |s, t| { let y = 0.740 * (t * 2.0 - 1.0); let a = at(y) - Vec3::Y * 0.030; let e = c(0.860 + 0.05 * (y / 0.74).powi(2), y, 1.040); a.lerp(e, s) - Vec3::Y * 0.060 * (s * PI).sin() }), Finish::Under, 0.9, 7.0, &mild());
    let k: Vec<Vec3> = [[0.560f32, 0.690f32, 1.105f32], [0.700, 0.745, 1.150], [0.860, 0.762, 1.175], [1.080, 0.800, 1.160], [1.290, 0.838, 1.120]].iter().map(|p| c(p[0], p[1], p[2])).collect();
    b.sheet("shoulder rail ~", beam(&k, 0.022, 0.026), Finish::Under, 1.6, 4.2, &hot());
    b.sheet("quarter post ~", { let k: Vec<Vec3> = [[1.270f32, 1.150f32], [1.360, 1.340], [1.480, 1.530], [1.590, 1.700]].iter().map(|p| c(p[0], o.wall(p[0], p[1], 0.050), p[1])).collect(); beam(&k, 0.018, 0.018) }, Finish::Under, 1.6, 2.6, &hot());
    let struts = |s: f32| beam(&[c(0.300, 0.500 * s, 0.740), c(0.420, 0.560 * s, 0.920), c(0.560, 0.660 * s, 1.080)], 0.018, 0.020);
    b.sheet("nose brace ~", struts(1.0), Finish::Under, 1.4, 1.6, &hot());
    let bow = |y: f32| c(face(0.985) + ahead(y.abs()) + 0.070, y, 0.985);
    b.sheet("lamp crossmember", beam(&[bow(-0.560), bow(-0.30), bow(0.0), bow(0.30), bow(0.560)], 0.016, 0.022), Finish::Under, 1.2, 2.6, &mild());
    for (x, y, reach, kn) in [
        ("screen sill", "cowl tray", 0.06, 8.0), ("cowl tray", "scuttle box", 0.08, 8.0), ("cowl tray", "bulkhead", 0.10, 7.0), ("shoulder rail ~", "screen sill", 0.10, 10.0), ("shoulder rail ~", "hinge post ~", 0.10, 11.0),
        ("shoulder rail ~", "screen pillar ~", 0.10, 10.0), ("shoulder rail ~", "scuttle box", 0.12, 9.0), ("shoulder rail ~", "cowl tray", 0.09, 7.0), ("quarter post ~", "hinge post ~", 0.10, 10.0), ("quarter post ~", "roof rail ~", 0.09, 9.0), ("quarter post ~", "body side ~", 0.08, 6.0),
        ("nose brace ~", "radiator support", 0.10, 8.0), ("nose brace ~", "shoulder rail ~", 0.09, 9.0),
        ("windscreen", "screen sill", 0.10, 2.5), ("windscreen", "roof", 0.06, 2.5), ("windscreen", "body side ~", 0.06, 2.5), ("cowl louvre", "screen sill", 0.10, 1.0), ("roof", "tail post ~", 0.16, 6.0), ("body side ~", "tail wall", 0.18, 7.0),
        ("front wing ~", "shoulder rail ~", 0.12, 3.0), ("light bar", "lamp crossmember", 0.10, 1.0), ("headlamp ~", "lamp crossmember", 0.12, 1.0), ("lamp crossmember", "nose brace ~", 0.14, 7.0), ("lamp crossmember", "front panel", 0.12, 0.8),
    ] {
        b.weld(x, y, reach, 0.05, kn);
    }
}

fn joints(b: &mut Bench) {
    fam::seams(b);
    extra(b);
    b.bolt("front wing ~", "hinge post ~", c(1.225, 0.900, 0.900), 6.0);
    for d in [-0.02f32, 0.02] {
        b.bolt("hood frame", "screen sill", c(0.420 + d, 0.340, 1.150), 9.0);
    }
    b.bolt("hood frame", "nose brace ~", c(0.440, 0.600, 1.040), 5.0);
    b.bolt("radiator", "radiator support", c(0.260, 0.330, 0.640), 5.0);
    b.bolt("radiator", "radiator support", c(0.260, 0.330, 0.330), 5.0);
    b.bolt_once("washer tank", "apron right", c(0.470, -0.510, 0.700), 3.0);
    b.bolt_once("coolant bottle", "radiator support", c(0.340, 0.250, 0.740), 3.0);
    b.bolt_once("starter battery", "apron left", c(0.480, 0.510, 0.640), 7.0);
    b.bolt_once("brake actuator", "bulkhead", c(1.000, 0.400, 0.850), 9.0);
    b.bolt_once("fan housing", "cowl tray", c(0.680, -0.120, 0.980), 6.0);
}

fn make() -> (Vec<Piece>, Vec<Fix>) {
    let mut b = Bench::default();
    fam::shell(&mut b, &SHAPE, &BONES);
    works(&mut b);
    inside(&mut b);
    panels(&mut b);
    joints(&mut b);
    fam::stiffen(&mut b, 5.0, 4.0);
    b.done()
}
