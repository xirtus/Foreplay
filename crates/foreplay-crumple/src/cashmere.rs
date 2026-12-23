// SPDX-License-Identifier: MPL-2.0
//! Cashmere: a long, low, quiet electric saloon that rides level whatever the road does. Air springs
//! carry it, a motor-driven pump on each leg does the rest, the steering wheel is joined to the
//! rack by nothing but two cables, and the battery is the floor.

use crate::family::{self as fam, Body, Chair, Frame, Leaf, fold, hot, mild, plastic, poly, square};
use crate::kit::{Bench, Car, Drives, Finish, Piece, Trim, Tyre, blob, boxed, ellipse, laminated, rod, toughened, turned};
use crate::rig::Fix;
use crate::shape::{Curve, Mesh, ease, path};
use crate::works::{Hull, bead, beam, glide, rim_of, smooth_max};
use bevy_math::{Quat, Vec2, Vec3};
use std::f32::consts::{PI, TAU};

pub const CAR: Car = Car {
    name: "cashmere",
    trim: Trim { paint: [0.007, 0.013, 0.046], second: [0.008, 0.008, 0.009], metal: 0.45, seats: [0.400, 0.365, 0.310], carpet: [0.022, 0.030, 0.056] },
    weighs: 2700.0,
    drives: Drives { low: true, top_speed: 61.0, to_sixty: 4.3, grip: 1.02, front_drive: 0.35, redline_rpm: 15_000.0, drag_area: 0.60, spring: 46_000.0 },
    make,
};

const AXLE: f32 = 0.989;
const REAR: f32 = 4.239;
const SHAPE: Body = Body {
    hull: Hull { skin: body, nose: 0.0 - AXLE, tail: 5.330 - AXLE, wide: 1.000, low: 0.165, high: 1.150 },
    axle: AXLE,
    rear: REAR,
    track: [1.731, 1.758],
    tyre: Tyre { r: 0.397, wide: 0.255, bead: 0.2795, hub: 0.394, blocks: false },
};

/// `x` behind the nose, `y` left of the middle, `z` above the road.
fn c(x: f32, y: f32, z: f32) -> Vec3 {
    SHAPE.c(x, y, z)
}

fn r(p: Vec3) -> Vec3 {
    Vec3::new(AXLE - p.z, p.x.abs(), p.y)
}

// ---- the skin ----

/// The one long line from the nose over the roof to the lip of the tail.
fn arc(x: f32) -> f32 {
    glide(&[[0.0, 0.752], [0.058, 0.803], [0.125, 0.850], [0.200, 0.895], [0.276, 0.932], [0.351, 0.964], [0.502, 1.007], [0.652, 1.037], [0.803, 1.057], [0.954, 1.070], [1.104, 1.079], [1.224, 1.084], [1.290, 1.098], [1.405, 1.162], [1.556, 1.241], [1.706, 1.318], [1.856, 1.392], [2.007, 1.460], [2.157, 1.517], [2.307, 1.556], [2.457, 1.579], [2.607, 1.590], [2.907, 1.597], [3.207, 1.588], [3.507, 1.569], [3.806, 1.540], [3.956, 1.520], [4.106, 1.496], [4.316, 1.445], [4.556, 1.381], [4.706, 1.330], [4.871, 1.273], [5.036, 1.206], [5.156, 1.146], [5.330, 1.066], [5.50, 0.98]], x)
}

/// How far the roof falls from its middle to 0.7 m out.
fn fall(x: f32) -> f32 {
    glide(&[[0.0, 0.050], [1.10, 0.054], [1.60, 0.066], [2.20, 0.056], [3.00, 0.064], [4.00, 0.036], [4.50, 0.024], [4.90, 0.036], [5.25, 0.070]], x)
}

/// Where the glass sits down on the shoulders.
fn belt(x: f32) -> f32 {
    glide(&[[0.30, 0.860], [0.53, 0.905], [0.75, 0.958], [1.04, 0.990], [1.34, 1.040], [1.64, 1.068], [2.19, 1.091], [2.83, 1.122], [3.86, 1.150], [4.20, 1.150], [4.60, 1.128], [5.00, 1.095], [5.30, 1.050]], x)
}

fn half(x: f32, z: f32) -> f32 {
    let plan = glide(&[[0.25, 0.945], [0.53, 0.978], [0.989, 1.000], [1.30, 0.993], [1.58, 0.984], [2.20, 0.984], [2.75, 0.986], [3.60, 0.987], [4.239, 1.002], [4.60, 0.990], [4.80, 0.968], [5.05, 0.935], [5.33, 0.890]], x);
    let up = z - belt(x);
    let foot = glide(&[[0.16, -0.075], [0.22, -0.032], [0.33, -0.013], [0.47, -0.003], [0.60, 0.0]], z);
    let lean = glide(&[[-0.50, 0.0], [-0.30, -0.004], [-0.19, -0.014], [-0.10, -0.040], [-0.05, -0.075], [0.0, -0.122], [0.04, -0.150], [0.16, -0.215], [0.28, -0.265], [0.39, -0.320], [0.47, -0.385]], up);
    let tuck = glide(&[[3.00, 0.0], [3.86, 0.042], [4.47, 0.062], [4.81, 0.085], [5.00, 0.090]], x) * ease(-0.05, 0.12, up);
    plan + foot + lean - tuck
}

/// How far back the nose lies `y` out from the middle, and how far forward the tail.
fn ahead(y: f32) -> f32 {
    glide(&[[0.0, 0.0], [0.107, 0.003], [0.216, 0.018], [0.367, 0.055], [0.467, 0.088], [0.639, 0.152], [0.807, 0.235], [0.900, 0.300], [0.958, 0.375], [1.00, 0.480]], y)
}

fn behind(y: f32) -> f32 {
    glide(&[[0.0, 0.0], [0.224, 0.006], [0.373, 0.014], [0.525, 0.052], [0.657, 0.120], [0.702, 0.146], [0.808, 0.253], [0.894, 0.425], [0.940, 0.550], [0.980, 0.750]], y)
}

/// The nose and the tail seen from the side.
fn chin(z: f32) -> f32 {
    glide(&[[0.165, 0.190], [0.200, 0.085], [0.235, 0.045], [0.271, 0.045], [0.398, 0.023], [0.473, 0.029], [0.534, 0.038], [0.594, 0.039], [0.669, 0.018], [0.744, 0.0], [0.800, 0.004], [0.90, 0.02]], z)
}

fn stern(z: f32, y: f32) -> f32 {
    let line = glide(&[[0.164, 4.700], [0.221, 5.020], [0.280, 5.190], [0.333, 5.310], [0.357, 5.336], [0.462, 5.338], [0.531, 5.324], [0.597, 5.322], [0.648, 5.330], [0.681, 5.308], [0.723, 5.263], [0.777, 5.253], [0.837, 5.277], [0.897, 5.301], [0.958, 5.322], [1.018, 5.324], [1.069, 5.332], [1.12, 5.33]], z);
    let hollow = ease(0.655, 0.72, z) * ease(0.955, 0.90, z);
    line + hollow * 0.045 * ease(0.30, 0.62, y)
}

fn body(p: Vec3) -> f32 {
    let q = r(p);
    let (x, y, z) = (q.x, q.y, q.z);
    let slope = (arc(x + 0.02) - arc(x - 0.02)) / 0.04;
    // two shallow valleys run up the hood beside its middle
    let valley = 0.011 * (-((y - 0.54) / 0.13).powi(2)).exp() * ease(0.30, 0.65, x) * ease(1.32, 1.05, x);
    let up = (z - arc(x) + fall(x) * (y / 0.70).powi(2) + valley) / (1.0 + slope * slope).sqrt();
    let side = (y - half(x, z)) * 0.93;
    let shell = smooth_max(up, side, glide(&[[0.4, 0.120], [1.2, 0.110], [1.6, 0.085], [4.5, 0.085], [5.2, 0.060]], x));
    let end = if x < 2.0 {
        let s = (ahead(y + 0.01) - ahead(y - 0.01)) / 0.02;
        (chin(z) + ahead(y) - x) / (1.0 + s * s).sqrt()
    } else {
        let s = (behind(y + 0.01) - behind(y - 0.01)) / 0.02;
        (x - stern(z, y) + behind(y)) / (1.0 + s * s).sqrt()
    };
    let floor = glide(&[[0.0, 0.205], [0.40, 0.165], [1.40, 0.165], [3.80, 0.165], [4.70, 0.165], [5.02, 0.222], [5.33, 0.330]], x);
    smooth_max(shell, end, if x < 2.0 { 0.030 } else { 0.012 }).max(floor - z)
}

// ---- where it is cut ----

const GAP: f32 = 0.0025;

fn arch(p: Vec3) -> f32 {
    let q = r(p);
    if q.y < 0.62 { return 0.1; }
    [[AXLE, 0.446], [REAR, 0.454]].iter().map(|[x, k]| {
        let d = Vec2::new((q.x - x) * 0.965, q.z - 0.394);
        if d.y > 0.0 { d.length() - k } else { d.x.abs() - k + 0.03 * d.y.abs() }
    }).fold(1.0, f32::min)
}

/// Height of the hood's front edge.
fn hood_line(y: f32) -> f32 {
    glide(&[[0.0, 0.852], [0.20, 0.857], [0.37, 0.866], [0.50, 0.875], [0.70, 0.890], [0.86, 0.907], [1.0, 0.92]], y)
}

fn hood(p: Vec3) -> f32 {
    let q = r(p);
    if q.x > 1.40 || q.z < 0.78 { return 1.0; }
    let edge = poly(Vec2::new(q.x, q.y), &[[-0.20, -0.5], [-0.20, 0.700], [0.330, 0.800], [0.527, 0.832], [0.608, 0.846], [0.754, 0.860], [0.899, 0.868], [1.043, 0.870], [1.172, 0.866], [1.243, 0.850], [1.299, 0.826], [1.330, 0.795], [1.312, 0.700], [1.283, 0.500], [1.268, 0.250], [1.262, -0.5]], 0.010);
    edge.max((hood_line(q.y) - q.z) * 0.8)
}

fn screen(p: Vec3) -> f32 {
    let q = r(p);
    if !(1.20..2.40).contains(&q.x) || q.z < 1.0 { return 1.0; }
    poly(Vec2::new(q.y, q.x), &[[-0.3, 1.322], [0.25, 1.327], [0.50, 1.345], [0.68, 1.375], [0.760, 1.420], [0.772, 1.480], [0.728, 1.760], [0.676, 2.020], [0.642, 2.190], [0.45, 2.176], [0.25, 2.164], [-0.3, 2.158]], 0.020)
}

/// The glass that is the roof, the strip behind it, the rear window and the glass set in the lid.
fn sky(p: Vec3, from: f32, to: f32) -> f32 {
    let q = r(p);
    if q.z < 1.10 { return 1.0; }
    let w = glide(&[[2.15, 0.645], [2.60, 0.618], [4.13, 0.588], [4.30, 0.593], [4.81, 0.611], [5.00, 0.600]], q.x);
    (q.y - w).max(from - q.x).max(q.x - to)
}

fn lid(p: Vec3) -> f32 {
    let q = r(p);
    if q.x < 4.60 { return 1.0; }
    let from = 4.815 + 0.150 * ease(0.600, 0.700, q.y);
    smooth_max(square(Vec2::new(q.y, q.z), [-0.702, 0.688], [0.702, 1.70], 0.120), from - q.x, 0.012)
}

/// The side glass with its black borders: everything inside the bright line.
fn glass_line(q: Vec3) -> f32 {
    if q.y < 0.40 || !(1.45..4.60).contains(&q.x) || q.z < 1.0 { return 1.0; }
    poly(Vec2::new(q.x, q.z), &[[1.557, 1.079], [1.756, 1.207], [1.899, 1.282], [2.042, 1.345], [2.185, 1.399], [2.330, 1.443], [2.473, 1.477], [2.618, 1.500], [2.762, 1.509], [3.052, 1.512], [3.341, 1.503], [3.631, 1.477], [3.919, 1.434], [4.207, 1.362], [4.349, 1.313], [4.405, 1.285], [4.346, 1.242], [4.201, 1.188], [4.057, 1.168], [3.860, 1.163], [3.338, 1.151], [2.764, 1.128], [2.191, 1.106]], 0.010)
}

const FRONT_DOOR: [[f32; 2]; 18] = [[1.593, 0.180], [1.588, 0.332], [1.587, 0.618], [1.584, 0.888], [1.594, 0.959], [1.618, 1.030], [1.638, 1.070], [1.500, 1.062], [1.620, 1.180], [2.10, 1.75], [2.915, 1.75], [2.907, 1.512], [2.827, 1.123], [2.787, 1.016], [2.770, 0.903], [2.754, 0.619], [2.751, 0.376], [2.733, 0.180]];
const REAR_DOOR: [[f32; 2]; 17] = [[2.733, 0.180], [2.751, 0.376], [2.754, 0.619], [2.770, 0.903], [2.787, 1.016], [2.827, 1.123], [2.907, 1.512], [2.915, 1.75], [3.778, 1.75], [3.766, 1.160], [3.864, 1.157], [3.912, 1.059], [3.900, 0.960], [3.882, 0.903], [3.790, 0.648], [3.677, 0.362], [3.625, 0.180]];

/// The doors end at the bright line, which stays on the body.
fn door(p: Vec3, k: &[[f32; 2]]) -> f32 {
    let q = r(p);
    if q.y < 0.50 || !(1.40..4.0).contains(&q.x) { return 1.0; }
    let v = poly(Vec2::new(q.x, q.z), k, 0.008);
    if q.z > 1.18 || (q.z > 1.064 && q.x < 1.66) { v.max(glass_line(q)) } else { v }
}

/// The line between bumper and wing, front and rear.
fn front_cover(p: Vec3) -> f32 {
    let q = r(p);
    if q.x > 1.0 { return 1.0; }
    // from the tail of the lamp slanting down to the wheel
    let d = Vec2::new(q.x - 0.473, q.z - 0.893);
    let line = (d.x * 0.160 + d.y * 0.177) / 0.2386;
    line.max(q.x - 0.66).max(q.z - 0.905)
}

fn rear_cover(p: Vec3) -> f32 {
    let q = r(p);
    if q.x < REAR { return 1.0; }
    let d = Vec2::new(q.x - 4.480, q.z - 0.786);
    let line = (-d.x * 0.192 + d.y * 0.249) / 0.3144;
    line.max(q.z - 0.974)
}

fn headlamp(p: Vec3) -> f32 {
    let q = r(p);
    if q.x > 0.50 { return 1.0; }
    let back = q.x - glide(&[[0.40, 0.388], [0.61, 0.374], [0.78, 0.350]], q.z);
    smooth_max(poly(Vec2::new(q.y, q.z), &[[1.10, 0.788], [0.900, 0.784], [0.815, 0.772], [0.757, 0.653], [0.785, 0.550], [0.868, 0.412], [0.945, 0.396], [1.10, 0.396]], 0.022), back, 0.018)
}

/// The slim lamp under the edge of the hood.
fn brow(p: Vec3) -> f32 {
    let q = r(p);
    if q.x > 0.62 || q.y < 0.44 { return 1.0; }
    let low = hood_line(q.y) - glide(&[[0.468, 0.006], [0.500, 0.034], [0.70, 0.032], [0.84, 0.012], [0.88, 0.0]], q.y);
    (low - q.z).max(q.z - hood_line(q.y)).max(0.468 - q.y)
}

fn mouth(p: Vec3) -> f32 {
    let q = r(p);
    if q.x > 0.4 { return 1.0; }
    poly(Vec2::new(q.y, q.z), &[[-0.3, 0.470], [0.258, 0.470], [0.420, 0.462], [0.470, 0.445], [0.560, 0.380], [0.680, 0.300], [0.715, 0.268], [-0.3, 0.260]], 0.020)
}

fn tail_lamp(p: Vec3) -> f32 {
    let q = r(p);
    if q.x < 4.60 { return 1.0; }
    let top = glide(&[[4.729, 0.982], [4.817, 1.024], [4.907, 1.042], [5.07, 1.050], [5.30, 1.050]], q.x);
    (q.z - top).max(0.978 - q.z).max(4.729 - q.x)
}

/// The top of the black along the sills and the tail.
fn skirt(x: f32) -> f32 {
    glide(&[[1.45, 0.312], [1.595, 0.332], [1.909, 0.361], [2.337, 0.381], [2.751, 0.389], [3.107, 0.396], [3.335, 0.388], [3.677, 0.362], [3.748, 0.354]], x)
}

fn dark_tail(x: f32) -> f32 {
    glide(&[[4.70, 0.398], [4.878, 0.437], [5.064, 0.524], [5.26, 0.600], [5.34, 0.622]], x)
}

fn press(p: Vec3) -> f32 {
    let q = r(p);
    let lip = 0.0050 * ease(0.034, 0.008, arch(p));
    let vent = 0.016 * ease(0.0, -0.012, vent_line(q));
    // the closed face between the lamps is let in a little, with a crisp edge
    let face = if q.x < 0.45 { 0.0065 * ease(0.004, -0.010, poly(Vec2::new(q.y, q.z), &[[-0.3, 0.805], [0.36, 0.812], [0.60, 0.822], [0.690, 0.812], [0.712, 0.780], [0.690, 0.700], [0.640, 0.640], [0.550, 0.612], [0.36, 0.600], [-0.3, 0.598]], 0.030)) } else { 0.0 };
    lip - face - vent - 0.010 * ease(0.002, -0.010, headlamp(p)) - 0.006 * ease(0.001, -0.005, tail_lamp(p))
}

/// The upright vent behind the front wheels.
fn vent_line(q: Vec3) -> f32 {
    if q.y < 0.70 || !(1.40..1.60).contains(&q.x) { return 1.0; }
    poly(Vec2::new(q.x, q.z), &[[1.452, 0.846], [1.472, 0.864], [1.581, 0.869], [1.581, 0.470], [1.545, 0.474], [1.528, 0.486], [1.498, 0.589], [1.466, 0.731]], 0.008)
}

const BONES: Frame = Frame {
    rail: [0.255, 0.500, 0.455],
    box_: [0.050, 0.078, 4.2],
    fire: 1.420,
    cowl: [1.420, 1.020],
    floor: 0.285,
    sill: [1.600, 3.720, 0.860, 0.300],
    kick: 3.660,
    bed: 0.500,
    end: 5.150,
    well: [4.850, 0.160, 0.060],
    tunnel: [0.0, 0.10, 0.0],
    seats: [2.080, 2.560],
    tower: [0.989, 0.580, 0.930],
    brace: [0.330, 0.300, 0.720, 0.600],
    hinge: &[[1.700, 0.320], [1.680, 0.700], [1.660, 1.030]],
    centre: &[[2.800, 0.320], [2.815, 0.700], [2.840, 1.080], [2.905, 1.450]],
    back: &[[3.700, 0.440], [3.960, 0.800], [4.260, 1.080], [4.560, 1.180]],
    pillar: &[[1.540, 1.080], [1.760, 1.225], [2.040, 1.370], [2.270, 1.460]],
    gutter: &[[2.250, 1.455], [2.600, 1.535], [3.000, 1.550], [3.500, 1.525], [4.000, 1.450], [4.350, 1.355], [4.560, 1.230]],
    bows: &[2.290, 2.900, 3.520, 4.215],
    bow_wide: 0.560,
    arch: [0.440, 0.445],
    heavy: 1.40,
};

// ---- the outside ----

fn panels(b: &mut Bench) {
    let (mild, soft) = (mild(), plastic());
    let o = &SHAPE;
    let skin = o.skin(0.0100, press).drop(arch);
    b.stage = 9;
    fam::lid(b, "hood", skin.keep(|p| hood(p) + GAP), hood, |p| { let q = r(p); ((q.y - 0.40 * ((q.x - 0.80) / 0.50).abs()).abs() - 0.036).min((q.x - 0.80).abs() - 0.040) }, [9.5, 6.0]);
    let front = |p: Vec3| front_cover(p);
    let nose = skin.keep(|p| front(p) + GAP).drop(|p| hood(p) - GAP).drop(brow);
    b.stage = 10;
    b.sheet("front bumper cover", fold(nose.clone().drop(mouth).drop(headlamp), 0.003, 0.014).both(), Finish::Paint, 3.0, 5.6, &soft);

    let rest = skin.drop(|p| front(p) - GAP).drop(|p| hood(p) - GAP).drop(brow).drop(|p| door(p, &FRONT_DOOR) - GAP).drop(|p| door(p, &REAR_DOOR) - GAP).drop(|p| lid(p) - GAP).drop(screen).drop(cowl);
    b.stage = 7;
    let wing = |p: Vec3| { let q = r(p); (q.x - 1.645).max(q.z - 1.072).max((q.x - 1.345).min(0.80 - q.y).min(1.0 - q.z)) };
    b.sheet("front wing ~", fold(rest.keep(|p| wing(p) + 0.5 * GAP), 0.002, 0.012), Finish::Paint, 1.1, 4.6, &mild);

    b.stage = 2;
    let shell = rest.drop(|p| wing(p) - 0.5 * GAP);
    let cover = shell.keep(|p| rear_cover(p) + GAP);
    let shell = shell.drop(|p| rear_cover(p) - GAP);
    let top = |p: Vec3| sky(p, 2.140, 4.813);
    b.sheet("body side ~", fold(shell.drop(top).drop(|p| glass_line(r(p))), 0.002, 0.014), Finish::Paint, 1.2, 36.0, &mild);
    b.sheet("roof", skin.keep(|p| sky(p, 2.400, 4.131) + GAP).both(), Finish::Second, 5.0, 26.0, &laminated());
    b.sheet("roof front cover", skin.keep(|p| sky(p, 2.196, 2.400) + 0.0004).drop(|p| screen(p) - GAP).both(), Finish::Second, 2.5, 1.6, &soft);
    b.sheet("roof rear cover", skin.keep(|p| sky(p, 4.131, 4.303) + 0.0004).offset(0.004).both(), Finish::Second, 2.5, 1.2, &soft);
    b.rides("headlining", skin.keep(|p| sky(p, 2.260, 4.260) + 0.030).offset(-0.052).both(), Finish::Lining, 3.0, "roof");

    b.stage = 5;
    fam::glaze(b, "windscreen", skin.keep(screen).both(), "roof front cover", 6.0, 17.0, 0.0070, true);
    b.rides("windscreen border", skin.keep(screen).drop(|p| screen(p) + 0.030).offset(-0.007).both(), Finish::Black, 0.1, "windscreen");
    fam::pane(b, "rear window", skin.keep(|p| sky(p, 4.303, 4.812) + GAP).both(), "roof rear cover", 3.5, 8.0, 0.0050, Finish::Smoked, &toughened());
    let quarter = |p: Vec3| glass_line(r(p)).max(3.780 - r(p).x);
    fam::pane(b, "quarter glass ~", skin.keep(quarter), "body side ~", 4.0, 1.9, 0.0055, Finish::Smoked, &toughened());
    b.sheet("cowl louvre", skin.keep(|p| cowl(p).max(-hood(p) + GAP).max(-screen(p))).offset(-0.004).both(), Finish::Black, 2.5, 1.2, &soft);

    // the bright line round the side glass: the upper half on the body, the lower on the doors
    let line = |p: Vec3| (glass_line(r(p)) - 0.017).max(-glass_line(r(p)));
    let bright = skin.keep(line);
    b.rides("bright line ~", bright.clone().drop(|p| door(p, &FRONT_DOOR)).drop(|p| door(p, &REAR_DOOR)).drop(|p| { let q = r(p); (q.z - 1.170).max(q.x - 3.86) }).offset(0.0030).hem(0.0015, 0.003, |_| true), Finish::Chrome, 0.4, "body side ~");

    for (n, k, post, latch, x, cut) in [
        ("front door", &FRONT_DOOR[..], "hinge post ~", "centre post ~", [1.720, 2.690], [2.745f32, 2.847]),
        ("rear door", &REAR_DOOR[..], "centre post ~", "rear post ~", [2.870, 3.640], [2.917, 2.981]),
    ] {
        let leaf = skin.keep(|p| door(p, k) + GAP);
        let front = n == "front door";
        fam::door(b, o, Leaf { name: n, skin: leaf.drop(|p| glass_line(r(p))), glass: skin.keep(|p| glass_line(r(p)).max(door(p, k)) + GAP), x, z: [0.360, 1.045], kg: [if front { 19.0 } else { 17.0 }, 5.4], hinge: post, latch: if front { latch } else { "" }, backward: false, casing: Finish::Carpet, pane: if front { Finish::Pane } else { Finish::Smoked }, winder: false });
        let on = format!("{n} ~");
        // black posts between the panes, straight and leaning
        let lean = move |q: Vec3| q.x - (cut[0] + (cut[1] - cut[0]) * (q.z - 1.126) / 0.385);
        let border = leaf.keep(|p| { let q = r(p); glass_line(q).max(if front { (-lean(q)).min(glass_line(q) * -1.0 - 0.014).min(q.x - 1.735) } else { lean(q).min(-glass_line(q) - 0.014).min(3.757 - q.x) }) });
        b.rides(&format!("{n} glass border ~"), border.offset(0.0010), Finish::Second, 0.3, &on);
        b.rides(&format!("{n} bright line ~"), leaf.keep(line).keep(|p| r(p).z - 1.180).offset(0.0030).hem(0.0015, 0.003, |_| true), Finish::Chrome, 0.2, &on);
        b.rides(&format!("{n} skirt ~"), leaf.keep(|p| r(p).z - skirt(r(p).x)).offset(0.0022).hem(0.0010, 0.002, |_| true), Finish::Second, 0.8, &on);
        let (from, to) = if front { (1.735, 2.726) } else { (2.744, 3.486) };
        let strip: Vec<Vec3> = (0..=50).map(|i| { let x = from + (to - from) * i as f32 / 50.0; o.side(x, glide(&[[1.735, 0.310], [1.910, 0.322], [2.765, 0.340], [3.420, 0.355], [3.486, 0.353]], x), 0.0060) }).collect();
        b.rides(&format!("{n} skirt line ~"), bead(&strip, 0.0040, 0.0060, false), Finish::Chrome, 0.2, &on);
        // handles that lie flush until they are wanted
        let (hx, hz) = if front { (2.565, 0.944) } else { (3.690, 0.974) };
        let pad = |g: f32, out: f32| Mesh::grid(10, 44, |s, t| {
            let (a, e) = (t * TAU, 0.40f32);
            let f = |v: f32| v.signum() * v.abs().powf(e);
            let (x, z) = (hx + (0.118 + g) * s * f(a.cos()), hz + (0.019 + g) * s * f(a.sin()));
            o.side(x, z + 0.06 * (x - hx), out)
        });
        b.rides(&format!("{n} handle gap ~"), pad(0.003, 0.0010), Finish::Black, 0.02, &on);
        b.rides(&format!("{n} handle ~"), pad(0.0, 0.0018), Finish::Paint, 0.4, &on);
    }
    let m = c(1.835, 1.050, 1.142);
    fam::mirror(b, "front door ~", m, o.side(1.800, 1.055, -0.004), Vec3::new(0.094, 0.071, 0.130), 0.80, Finish::Second);
    b.rides("mirror foot line ~", bead(&path(&[o.side(1.72, 1.066, 0.010), c(1.76, 0.955, 1.066), m + Vec3::new(0.030, -0.076, 0.020), m + Vec3::new(0.090, -0.060, -0.030)], 0.01), 0.0060, 0.0090, false), Finish::Chrome, 0.1, "front door ~");

    b.stage = 8;
    let boot = skin.keep(|p| lid(p) + GAP);
    fam::lid(b, "boot lid", boot.clone(), lid, |_| 1.0, [8.5, 5.0]);
    let dark = |p: Vec3| { let q = r(p); smooth_max(sky(p, 4.813, 9.0), q.x - 5.005 + 0.075 * (q.y / 0.60).powi(6), 0.050) };
    b.rides("boot lid glass", boot.keep(dark).offset(0.0015).both(), Finish::Second, 1.5, "boot lid");
    ends_of_it(b, &skin, &nose, &cover, &boot);
}

fn cowl(p: Vec3) -> f32 {
    let q = r(p);
    (q.x - 1.46).max(1.22 - q.x).max(q.y - 0.800).max(1.0 - q.z)
}

fn ends_of_it(b: &mut Bench, skin: &Mesh, nose: &Mesh, cover: &Mesh, boot: &Mesh) {
    let soft = plastic();
    let o = &SHAPE;
    // the nose at any height, all the way round its corners
    let lip = |y: f32, z: f32, out: f32| c(chin(z) + ahead(y.abs()) - out, y + out * 0.20 * y.signum() * ease(0.55, 0.95, y.abs()), z);
    b.stage = 9;
    // two slim bars of light in a black groove
    let brows = skin.keep(brow);
    b.sheet("brow lamp ~", brows.clone().offset(0.0004).hem(0.0015, 0.014, |_| true), Finish::Second, 3.0, 0.8, &soft);
    b.weld("brow lamp ~", "front bumper cover", 0.03, 0.05, 1.2);
    b.weld("brow lamp ~", "front wing ~", 0.03, 0.05, 1.2);
    b.rides("brow lamp bars ~", brows.keep(|p| { let q = r(p); let d = hood_line(q.y) - q.z; (0.008 - d).max(d - 0.021).max(0.496 - q.y).max(q.y - 0.812).max(0.004 - (q.y - 0.655).abs()) }).offset(0.0016), Finish::White, 0.1, "brow lamp ~");
    // the box with the main lamp above and an air slot below
    let pit = nose.keep(headlamp);
    b.sheet("headlamp ~", pit.clone().offset(-0.004).hem(0.0015, 0.012, |_| true), Finish::Second, 3.0, 1.9, &soft);
    b.weld("headlamp ~", "front bumper cover", 0.03, 0.06, 1.5);
    let eye = |p: Vec3| { let q = r(p); poly(Vec2::new(q.y, q.z), &[[0.818, 0.735], [0.900, 0.742], [0.912, 0.700], [0.908, 0.612], [0.824, 0.608], [0.800, 0.655]], 0.016) };
    b.rides("headlamp bowl ~", pit.keep(|p| eye(p) - 0.001).map(|p| p + Vec3::new(-0.012, 0.0, -0.034) * (eye(p) / -0.035).clamp(0.0, 1.0).powf(0.5)), Finish::Silver, 0.3, "headlamp ~");
    for (n, y, z) in [("upper", 0.862, 0.700), ("lower", 0.862, 0.645)] {
        let at = o.nose(y, z, -0.030);
        b.rides(&format!("headlamp {n} lens ~"), turned(at, Vec3::new(0.30, 0.0, 0.95), &[[0.0, 0.026], [0.010, 0.025], [0.018, 0.016], [0.021, 0.0]], 36), Finish::White, 0.1, "headlamp ~");
    }
    b.rides("headlamp glass ~", pit.keep(eye).offset(0.0004), Finish::LampGlass, 0.3, "headlamp ~");
    b.rides("headlamp line ~", bead(&rim_of(&pit.keep(eye), 120), 0.0045, 0.0035, true), Finish::Chrome, 0.05, "headlamp ~");
    let slats = (0..6).fold(Mesh::default(), |g, i| {
        let z = 0.445 + 0.018 * i as f32;
        g.with(&bead(&(0..=8).map(|k| { let y = 0.862 + 0.004 * i as f32 * -1.0 + 0.062 * k as f32 / 8.0; o.nose(y, z, 0.002) }).collect::<Vec<_>>(), 0.0030, 0.0030, false))
    });
    b.rides("headlamp slats ~", slats, Finish::Silver, 0.1, "headlamp ~");

    // the mouth: a black throat, two bars, uprights, a bright lip all along its foot
    b.stage = 10;
    let on = "front bumper cover";
    b.rides("mouth throat", nose.keep(|p| mouth(p) - 0.010).map(|p| p - Vec3::Z * 0.070).both(), Finish::Black, 0.6, on);
    b.rides("mouth frame", bead(&rim_of(&nose.keep(mouth).both(), 260), 0.0060, 0.0040, true), Finish::Second, 0.4, on);
    let run = |z: f32, w: f32, out: f32| (0..=60).map(|i| lip(w * (i as f32 / 30.0 - 1.0), z, out)).collect::<Vec<_>>();
    b.rides("mouth bars", Mesh::sweep(&run(0.398, 0.520, -0.020), &ellipse(0.013, 0.0060, 14), true, false, |_| Vec3::Y, |_| 1.0).with(&Mesh::sweep(&run(0.330, 0.610, -0.020), &ellipse(0.015, 0.0065, 14), true, false, |_| Vec3::Y, |_| 1.0)), Finish::Second, 0.6, on);
    b.rides("mouth uprights", [-0.28f32, 0.0, 0.28].iter().fold(Mesh::default(), |g, y| g.with(&boxed(lip(*y, 0.365, -0.040), [0.0030, 0.095, 0.012], 0.002))), Finish::Second, 0.2, on);
    let blade = Mesh::grid(8, 150, |s, t| {
        let y = 0.930 * (t * 2.0 - 1.0);
        let p = lip(y, 0.262, 0.0);
        let q = lip(y, 0.262, 0.040);
        let (k, d) = [(0.0, 0.0), (0.55, -0.004), (0.90, -0.010), (1.0, -0.018), (0.92, -0.030), (0.60, -0.052), (0.0, -0.080), (-1.4, -0.098)][(s * 7.0).round() as usize];
        p + (q - p) * k + Vec3::Y * (d + 0.012 * ease(0.70, 0.95, y.abs()))
    });
    b.sheet("chin blade", blade.flipped(), Finish::Second, 3.0, 2.2, &soft);
    b.weld("chin blade", on, 0.06, 0.06, 1.0);
    b.rides("chin line", bead(&(0..=120).map(|i| { let y = 0.926 * (i as f32 / 60.0 - 1.0); lip(y, 0.262, 0.0405) + Vec3::Y * (-0.016 + 0.012 * ease(0.70, 0.95, y.abs())) }).collect::<Vec<_>>(), 0.0055, 0.0060, false), Finish::Chrome, 0.4, "chin blade");
    b.rides("nose eye", blob(Vec3::new(0.016, 0.014, 0.010)).moved(lip(0.0, 0.452, 0.006)), Finish::Black, 0.05, on);
    b.rides("front plate", boxed(o.nose(0.0, 0.535, 0.030), [0.255, 0.070, 0.0012], 0.001), Finish::Silver, 0.2, on);
    b.rides("front plate holder", boxed(o.nose(0.0, 0.535, 0.018), [0.262, 0.077, 0.010], 0.004), Finish::Black, 0.3, on);
    b.rides("parking eyes", [0.46f32, 0.72].iter().fold(Mesh::default(), |g, y| { let m = turned(o.nose(*y, 0.480, 0.0), Vec3::new(0.25 * y, 0.0, 1.0), &[[0.0, 0.011], [0.002, 0.010], [0.003, 0.0]], 24); g.with(&m) }).both(), Finish::Second, 0.05, on);
    b.stage = 8;
    fam::bumper(b, o, "front", [[0.122, 0.0], [0.160, 0.34], [0.258, 0.62]], 0.455, [0.030, 0.062], 2.4, -0.074, "front rail ~", [0.255, 0.500]);
    b.weld(on, "front wing ~", 0.05, 0.08, 0.8);
    b.weld(on, "wheel arch liner ~", 0.09, 0.10, 0.5);
    b.bolt(on, "radiator support", c(0.170, 0.300, 0.700), 2.0);

    // the vent behind the front wheel
    let vent = skin.keep(|p| vent_line(r(p)));
    b.rides("wing vent ~", vent.offset(0.0012), Finish::Black, 0.3, "front wing ~");
    b.rides("wing vent rim ~", bead(&rim_of(&skin.keep(|p| vent_line(r(p)) - 0.003), 160).iter().map(|p| *p + Vec3::X * 0.003).collect::<Vec<_>>(), 0.0040, 0.0045, true), Finish::Second, 0.1, "front wing ~");
    b.rides("wing vent slats ~", (0..9).fold(Mesh::default(), |g, i| { let z = 0.500 + 0.022 * i as f32; let x0 = glide(&[[0.486, 1.532], [0.589, 1.505], [0.731, 1.474]], z); g.with(&rod(o.side(x0, z, 0.006), o.side(1.576, z + 0.004, 0.006), 0.0030)) }), Finish::Silver, 0.1, "front wing ~");

    // tail: one red line across, broken where the lid is cut
    b.stage = 9;
    let band = skin.keep(tail_lamp);
    let bar = |p: Vec3| { let q = r(p); let m = glide(&[[4.88, 1.010], [5.07, 1.018], [5.33, 1.022]], q.x); ((q.z - m).abs() - 0.0085).max(4.890 - q.x) };
    let side = band.drop(|p| lid(p) - GAP);
    b.rides("tail lamp shell ~", side.clone().offset(0.0025), Finish::Second, 0.5, "body side ~");
    b.sheet("tail lamp ~", side.keep(bar).offset(0.0075).hem(0.0015, 0.004, |_| true), Finish::Red, 3.0, 0.4, &soft);
    b.weld("tail lamp ~", "body side ~", 0.03, 0.05, 1.5);
    b.rides("tail lamp shell middle", boot.keep(tail_lamp).offset(0.0025).both(), Finish::Second, 0.6, "boot lid");
    b.rides("tail lamp middle", boot.keep(|p| tail_lamp(p).max(bar(p))).offset(0.0075).hem(0.0015, 0.004, |p| p.x > 1e-4).both(), Finish::Red, 0.5, "boot lid");
    b.rides("rear plate", boxed(c(5.284, 0.0, 0.825), [0.255, 0.070, 0.0012], 0.001), Finish::Silver, 0.2, "boot lid");
    b.rides("rear plate holder", boxed(c(5.275, 0.0, 0.825), [0.262, 0.077, 0.008], 0.004), Finish::Black, 0.3, "boot lid");

    b.stage = 10;
    let on = "rear bumper cover";
    b.sheet(on, fold(cover.clone(), 0.003, 0.014).both(), Finish::Paint, 3.0, 6.4, &soft);
    b.rides("rear skirt", cover.keep(|p| r(p).z - dark_tail(r(p).x)).offset(0.0025).hem(0.001, 0.002, |p| p.x > 1e-4).both(), Finish::Second, 2.0, on);
    let edge = |y: f32, z: f32, out: f32| c(stern(z, y.abs()) - behind(y.abs()) + out, y + 0.6 * out * y.signum() * ease(0.5, 0.9, y.abs()), z);
    let bow: Vec<Vec3> = (0..=100).map(|i| { let y = 0.892 * (i as f32 / 50.0 - 1.0); edge(y, 0.488 - 0.050 * (y / 0.892).abs().powf(2.6), 0.010) }).collect();
    b.rides("rear skirt line", bead(&bow, 0.0060, 0.0070, false), Finish::Chrome, 0.4, on);
    b.rides("rear reflectors", Mesh::grid(6, 30, |s, t| { let y = 0.385 + 0.330 * t; let z = 0.395 - 0.040 * t + (s - 0.5) * 0.030 * (1.0 - (2.0 * t - 1.0).powi(8)); edge(y, z, 0.007) }).both(), Finish::RedLens, 0.2, on);
    b.rides("rear reflector backs", Mesh::grid(6, 30, |s, t| { let y = 0.383 + 0.334 * t; let z = 0.395 - 0.040 * t + (s - 0.5) * 0.034; edge(y, z, 0.0045) }).both(), Finish::Red, 0.1, on);
    b.stage = 8;
    fam::bumper(b, o, "rear", [[5.200, 0.0], [5.165, 0.32], [5.070, 0.58]], 0.500, [0.026, 0.055], 1.8, 0.0, "tail wall", [5.110, 0.460]);
    b.weld(on, "rear bumper beam", 0.16, 0.16, 1.0);
    b.weld(on, "body side ~", 0.05, 0.08, 0.8);

    // charging flap, eyes on the roof, wing skirts
    b.stage = 9;
    let flap = |p: Vec3| { let q = r(p); if q.y < 0.7 { 1.0 } else { poly(Vec2::new(q.x, q.z), &[[4.412, 1.050], [4.436, 1.058], [4.650, 1.058], [4.676, 1.040], [4.650, 0.995], [4.545, 0.910], [4.500, 0.903], [4.410, 0.935], [4.390, 0.975]], 0.020) } };
    let patch = skin.keep(flap);
    b.rides("charging flap line left", bead(&rim_of(&patch, 160), 0.0016, 0.0010, true), Finish::Black, 0.05, "body side left");
    let eye = o.top(2.300, 0.0, 0.004);
    b.rides("roof eye", Mesh::grid(30, 50, |s, t| {
        let (u, v) = (s * 2.0 - 1.0, t * 2.0 - 1.0);
        let k = (1.0 - u.abs().powf(2.6)).max(0.0) * (1.0 - v.abs().powf(2.4)).max(0.0);
        o.top(2.310 + 0.150 * u, 0.150 * v * (1.0 - 0.20 * (u + 1.0) * 0.5), -0.003 + 0.052 * k.powf(0.55))
    }), Finish::Second, 0.8, "roof front cover");
    b.rides("roof eye glass", Mesh::grid(8, 20, |s, t| eye + Vec3::new(0.075 * (t * 2.0 - 1.0), -0.018 + 0.028 * s, 0.137 - 0.020 * s - 0.03 * (t * 2.0 - 1.0).powi(2))).flipped(), Finish::Smoked, 0.1, "roof front cover");
    b.rides("roof side eyes", Mesh::grid(20, 30, |s, t| {
        let (u, v) = (s * 2.0 - 1.0, t * 2.0 - 1.0);
        let k = (1.0 - u.abs().powf(3.0)).max(0.0) * (1.0 - v.abs().powf(3.0)).max(0.0);
        o.top(2.300 + 0.085 * u, 0.560 + 0.045 * v, -0.003 + 0.034 * k.powf(0.45))
    }).both(), Finish::Second, 0.3, "roof front cover");
    b.rides("roof rear eye", Mesh::grid(20, 30, |s, t| {
        let (u, v) = (s * 2.0 - 1.0, t * 2.0 - 1.0);
        let k = (1.0 - u.abs().powf(3.0)).max(0.0) * (1.0 - v.abs().powf(2.2)).max(0.0);
        o.top(4.215 + 0.080 * u, 0.050 * v, 0.002 + 0.040 * k.powf(0.5))
    }), Finish::Second, 0.2, "roof rear cover");
    let foot = |x0: f32, x1: f32, h: f32| skin.keep(move |p| { let q = r(p); (q.z - skirt(q.x)).max(x0 - q.x).max(q.x - x1).max(q.z - h) }).offset(0.0020);
    b.rides("wing skirt ~", foot(1.42, 1.585, 0.34), Finish::Second, 0.2, "front wing ~");
    b.rides("sill skirt ~", foot(3.630, 3.80, 0.37), Finish::Second, 0.2, "body side ~");
}

// ---- what carries it ----

/// One leg: a tall cast upright, a split arm above the tyre, an air spring with its bellows and
/// reservoir, and the pump that pushes and pulls on it.
fn leg(b: &mut Bench, o: &Body, rear: bool, tower: [f32; 3]) {
    let v = Vec3::new;
    let (axle, g) = if rear { ("rear", "rear ~ corner") } else { ("front", "front ~ corner") };
    let hub = o.hub(rear) - Vec3::X * 0.095;
    let ax = if rear { REAR } else { AXLE };
    let lo = hub + v(-0.030, -0.135, 0.0);
    let hi = v(hub.x - 0.080, if rear { 0.790 } else { 0.835 }, hub.z - 0.010);
    // upright: from the lower ball up past the tyre
    let neck = Mesh::sweep(&path(&[lo, hub + v(-0.030, -0.04, 0.0), hub + v(-0.050, 0.130, 0.0), v(hi.x + 0.018, hi.y - 0.140, hi.z), hi], 0.012), &ellipse(0.026, 0.017, 18), true, false, |_| Vec3::Z, |_| 1.0);
    b.lump(&format!("{axle} upright ~"), neck.with(&rod(hub - Vec3::X * 0.05, hub + Vec3::X * 0.075, 0.048)).with(&blob(Vec3::splat(0.026)).moved(lo)).with(&turned(hi - Vec3::Y * 0.030, Vec3::Y, &[[0.0, 0.0], [0.0, 0.024], [0.034, 0.024], [0.044, 0.016], [0.060, 0.010], [0.062, 0.0]], 24)), Finish::Silver, 9.0, g);
    // two upper links that meet at the top of it
    let bush = |s: f32| c(ax + 0.185 * s, tower[1] - 0.130, hi.y + 0.030);
    let link = |s: f32| Mesh::sweep(&path(&[hi + Vec3::Y * 0.020, hi.lerp(bush(s), 0.45) + v(0.010, 0.030, -0.040 * s), bush(s)], 0.012), &ellipse(0.016, 0.011, 16), true, false, |_| Vec3::Y, |t| 1.0 + 0.25 * (t * PI).cos().powi(2));
    let eye = |p: Vec3| turned(p - Vec3::Z * 0.021, Vec3::Z, &[[0.0, 0.0], [0.0, 0.027], [0.042, 0.027], [0.042, 0.0]], 26);
    b.lump(&format!("{axle} upper arm ~"), link(1.0).with(&link(-1.0)).with(&eye(bush(1.0))).with(&eye(bush(-1.0))), Finish::Silver, 3.6, g);
    b.inner(&format!("{axle} upper bushes ~"), [bush(1.0), bush(-1.0)].iter().fold(Mesh::default(), |m, p| m.with(&turned(*p - Vec3::Z * 0.024, Vec3::Z, &[[0.0, 0.0], [0.0, 0.017], [0.048, 0.017], [0.048, 0.0]], 20))), Finish::Rubber, 0.3, g);
    // the wide lower arm
    let feet = [c(ax + 0.200, 0.400, 0.235), c(ax - 0.180, 0.400, 0.235)];
    let arm = |p: Vec3, w: f32| Mesh::sweep(&path(&[p, p.lerp(lo, 0.5) - Vec3::Y * 0.010, lo - Vec3::Y * 0.012], 0.015), &ellipse(w, 0.015, 18), true, false, |_| Vec3::Y, |t| 1.15 - 0.35 * t);
    b.lump(&format!("{axle} lower arm ~"), arm(feet[0], 0.034).with(&arm(feet[1], 0.030)).with(&eye(feet[0])).with(&eye(feet[1])), Finish::Silver, 6.5, g);
    // spring and damper in one
    let foot = lo.lerp(feet[0].lerp(feet[1], 0.5), 0.34) + v(0.0, 0.020, if rear { 0.040 } else { -0.030 });
    let top = c(tower[0], tower[1], tower[2] - 0.020);
    let l = foot.distance(top);
    let up = (top - foot) / l;
    b.lump(&format!("{axle} damper ~"), turned(foot, up, &[[-0.010, 0.0], [-0.010, 0.030], [0.050, 0.034], [l * 0.42, 0.034], [l * 0.42, 0.014], [l, 0.014], [l, 0.0]], 32), Finish::Silver, 7.5, g);
    let mut bag = vec![[l * 0.30, 0.036], [l * 0.31, 0.044]];
    bag.extend((0..=18).map(|i| [l * (0.32 + 0.26 * i as f32 / 18.0), if i % 2 == 0 { 0.045 } else { 0.056 }]));
    b.inner(&format!("{axle} air spring boot ~"), turned(foot, up, &bag, 40), Finish::Rubber, 0.6, g);
    b.inner(&format!("{axle} air spring ~"), turned(foot, up, &[[l * 0.58, 0.050], [l * 0.59, 0.066], [l * 0.62, 0.068], [l * 0.84, 0.068], [l * 0.88, 0.060], [l * 0.90, 0.050]], 48), Finish::Black, 2.8, g);
    let cap = top - up * 0.035;
    b.inner(&format!("{axle} air reservoir ~"), boxed(cap - up * 0.012, [0.072, 0.034, 0.058], 0.016).with(&boxed(cap + up * 0.004, [0.076, 0.005, 0.062], 0.003)).with(&turned(cap + up * 0.022, up, &[[0.0, 0.026], [0.010, 0.026], [0.014, 0.012], [0.040, 0.007], [0.042, 0.0]], 24)), Finish::Black, 1.6, g);
    // motor and pump, low on the leg
    let s = if rear { 1.0 } else { -1.0 };
    let pump = foot + v(-0.060, 0.070, 0.085 * s);
    b.inner(&format!("{axle} level pump ~"), turned(pump, Vec3::Y, &[[-0.080, 0.0], [-0.080, 0.036], [-0.072, 0.044], [0.030, 0.045], [0.034, 0.052], [0.050, 0.052], [0.054, 0.040], [0.090, 0.038], [0.096, 0.030], [0.098, 0.0]], 40).with(&(0..8).fold(Mesh::default(), |g, i| { let (a, k) = (i as f32 / 8.0 * TAU).sin_cos(); g.with(&rod(pump + v(0.047 * k, 0.034, 0.047 * a), pump + v(0.047 * k, 0.058, 0.047 * a), 0.0045)) })), Finish::Silver, 5.5, g);
    b.inner(&format!("{axle} level pump lines ~"), [0.0f32, 0.022].iter().fold(Mesh::default(), |g, d| g.with(&Mesh::tube(&path(&[pump + v(0.030, 0.060 + d, 0.0), pump.lerp(foot, 0.6) + v(0.040, 0.080 + d, 0.0), foot + up * (0.10 + d) + v(0.030, 0.0, 0.010 * s)], 0.01), 0.0065, 12))), Finish::Steel, 0.5, g);
    fam::brake(b, axle, hub + Vec3::X * 0.010, if rear { 0.185 } else { 0.200 }, 9.0, g);
    let grip = hub + v(0.004, 0.030, if rear { 0.150 } else { -0.168 });
    b.inner(&format!("{axle} caliper cover ~"), Mesh::sweep(&(0..=14).map(|i| { let a = (i as f32 / 14.0 - 0.5) * 1.15; let k = if rear { 1.0 } else { -1.0 }; hub + v(0.030, 0.176 * (a + 0.16).sin(), k * 0.176 * (a + 0.16).cos()) }).collect::<Vec<_>>(), &ellipse(0.046, 0.036, 18), true, false, |_| Vec3::X, |t| 1.0 - 0.5 * (2.0 * t - 1.0).abs().powi(6)).with(&blob(Vec3::splat(0.012)).moved(grip)), Finish::Tape, 2.2, g);
    b.bolt(&format!("{axle} damper ~"), if rear { "rear wheelhouse ~" } else { "apron ~" }, top, 28.0);
    b.bolt(&format!("{axle} damper ~"), &format!("{axle} lower arm ~"), foot, 30.0);
    for (i, p) in feet.iter().enumerate() {
        b.bolt(&format!("{axle} lower arm ~"), &format!("{axle} subframe"), *p, 28.0);
        b.bolt(&format!("{axle} upper arm ~"), if rear { "rear wheelhouse ~" } else { "apron ~" }, bush([1.0, -1.0][i]), 18.0);
    }
}

/// A cast frame under each motor: two long members with feet, joined by two across.
pub(crate) fn subframe(b: &mut Bench, o: &Body, axle: &str, x: [f32; 4], z: f32) {
    let c = |x: f32, y: f32, z: f32| o.c(x, y, z);
    b.stage = 3;
    let side = |s: f32| beam(&[c(x[0], 0.470 * s, z + 0.090), c(x[1], 0.400 * s, z), c(x[2], 0.400 * s, z), c(x[3], 0.490 * s, z + 0.050)], 0.044, 0.034);
    let across = |x: f32, dz: f32| beam(&[c(x, -0.400, z), c(x, 0.0, z + dz), c(x, 0.400, z)], 0.056, 0.028);
    b.sheet(&format!("{axle} subframe"), side(1.0).with(&side(-1.0)).with(&across(x[1] + 0.02, -0.012)).with(&across(x[2] - 0.02, -0.012)).weld(1e-5), Finish::Silver, 3.0, 21.0, &hot());
    let mut feet = Mesh::default();
    for (x, y, h) in [(x[0], 0.470, z + 0.090), (x[3], 0.490, z + 0.050), (x[1] + 0.02, 0.400, z), (x[2] - 0.02, 0.400, z)] {
        feet.add(&turned(c(x, y, h - 0.034), Vec3::Y, &[[0.0, 0.0], [0.0, 0.040], [0.012, 0.046], [0.056, 0.046], [0.068, 0.040], [0.068, 0.016], [0.080, 0.014], [0.080, 0.0]], 32));
    }
    b.rides(&format!("{axle} subframe feet"), feet.both_sides(), Finish::Silver, 3.0, &format!("{axle} subframe"));
}

trait BothSides { fn both_sides(self) -> Mesh; }
impl BothSides for Mesh {
    /// This and its mirror image, not joined.
    fn both_sides(self) -> Mesh {
        let other = self.clone().map(|p| Vec3::new(-p.x, p.y, p.z)).flipped();
        self.with(&other)
    }
}

/// Motor, gears and the box of electronics on top; `big` for the one at the back.
pub(crate) fn motor(b: &mut Bench, o: &Body, axle: &str, mid: Vec3, size: f32, rear: bool) {
    let v = Vec3::new;
    let g = format!("{axle} motor");
    let n = |s: &str| format!("{axle} {s}");
    let fins = |r: f32| { let mut k = vec![[0.0, 0.0], [0.0, r * 0.72], [0.014, r * 0.92]]; for i in 0..9 { let x = 0.030 + 0.024 * i as f32; k.extend([[x, r], [x + 0.010, r], [x + 0.011, r - 0.007], [x + 0.022, r - 0.007]]); } k.extend([[0.262, r], [0.276, r * 0.90], [0.280, 0.0]]); k };
    let put = |m: Mesh| m.map(|p| mid + p * size);
    b.lump(&n("motor"), put(turned(v(0.10, 0.0, 0.0), -Vec3::X, &fins(0.128), 64)), Finish::Silver, if rear { 98.0 } else { 64.0 }, &g);
    b.lump(&n("reduction gears"), put(boxed(v(0.165, -0.010, 0.050), [0.066, 0.120, 0.165], 0.050).with(&turned(v(0.232, -0.020, 0.115), Vec3::X, &[[0.0, 0.070], [0.012, 0.060], [0.030, 0.048], [0.032, 0.0]], 40)).with(&(0..8).fold(Mesh::default(), |g, i| { let (a, k) = (i as f32 / 8.0 * TAU).sin_cos(); g.with(&rod(v(0.150, 0.115 * k - 0.005, 0.158 * a + 0.050), v(0.240, 0.115 * k - 0.005, 0.158 * a + 0.050), 0.007)) }))), Finish::Silver, 30.0, &g);
    b.lump(&n("inverter"), put(boxed(v(-0.030, 0.175, 0.010), [0.170, 0.050, 0.135], 0.014).with(&boxed(v(-0.030, 0.226, 0.010), [0.160, 0.006, 0.125], 0.004)).with(&(0..5).fold(Mesh::default(), |g, i| g.with(&boxed(v(-0.150 + 0.060 * i as f32, 0.234, 0.010), [0.006, 0.006, 0.110], 0.003))))), Finish::Silver, 18.0, &g);
    let to = if rear { o.c(o.rear - 0.679, 0.040, 0.262) } else { o.c(o.axle + 0.651, 0.040, 0.262) };
    let from = mid + v(-0.12, 0.17, if rear { 0.13 } else { -0.13 }) * size;
    b.inner(&n("power cables"), [0.0f32, 0.030].iter().fold(Mesh::default(), |g, d| g.with(&Mesh::tube(&path(&[from + v(*d, 0.0, 0.0), from + v(d + 0.020, 0.010, if rear { 0.10 } else { -0.10 }), to.lerp(from, 0.45) + v(*d, 0.02, 0.0), to + v(*d, 0.0, 0.0)], 0.02), 0.0105, 14))), Finish::Amber, 3.0, &g);
    let hub = o.hub(rear) - Vec3::X * 0.095;
    let out = |s: f32| mid + v(0.232 * s, -0.020, 0.115) * size;
    b.inner(&n("drive shafts"), [1.0f32, -1.0].iter().fold(Mesh::default(), |g, s| { let h = v(hub.x * s, hub.y, hub.z); let a = out(*s); let d = (h - a).normalize(); let boot = |p: Vec3, d: Vec3| turned(p, d, &[[0.0, 0.0], [0.0, 0.045], [0.020, 0.046], [0.030, 0.036], [0.040, 0.040], [0.052, 0.030], [0.062, 0.033], [0.076, 0.022], [0.090, 0.016]], 28); g.with(&rod(a, h, 0.0145)).with(&boot(a + d * 0.01, d)).with(&boot(h - d * 0.02, -d)) }), Finish::Black, 9.0, &g);
    for s in [1.0f32, -1.0] {
        b.bolt_once(&n("motor"), &n("subframe"), mid + v(0.18 * s, -0.12, 0.10), 26.0);
        b.bolt_once(&n("reduction gears"), &n("subframe"), mid + v(0.18, -0.12, 0.12 * s), 26.0);
    }
    b.bolt_once(&n("inverter"), &n("motor"), mid + v(0.0, 0.13, 0.0), 40.0);
}

fn works(b: &mut Bench) {
    let v = Vec3::new;
    let o = &SHAPE;
    // the battery: one flat case between the sills, bolted along both sides
    b.stage = 4;
    b.lump("battery pack", boxed(c(2.660, 0.0, 0.208), [0.740, 0.050, 0.940], 0.012).with(&boxed(c(1.655, 0.0, 0.210), [0.420, 0.044, 0.070], 0.010)), Finish::Silver, 640.0, "battery pack");
    b.inner("battery pack ribs", (0..11).fold(Mesh::default(), |g, i| g.with(&boxed(c(1.800 + 0.172 * i as f32, 0.0, 0.258), [0.720, 0.004, 0.010], 0.003))).with(&(0..10).fold(Mesh::default(), |g, i| g.with(&boxed(c(1.830 + 0.185 * i as f32, 0.760, 0.200), [0.026, 0.016, 0.026], 0.005)).with(&boxed(c(1.830 + 0.185 * i as f32, -0.760, 0.200), [0.026, 0.016, 0.026], 0.005)))), Finish::Silver, 12.0, "battery pack");
    b.inner("battery pack cables", [0.0f32, 0.035].iter().fold(Mesh::default(), |g, d| g.with(&Mesh::tube(&path(&[c(1.640, 0.040 + d, 0.262), c(1.900, 0.020 + d, 0.272), c(3.200, 0.020 + d, 0.272), c(3.560, 0.040 + d, 0.262)], 0.03), 0.0095, 14))), Finish::Amber, 5.0, "battery pack");
    for i in 0..8 {
        b.bolt("battery pack", "sill ~", c(1.780 + 0.245 * i as f32, 0.790, 0.235), 30.0);
    }
    for x in [1.90, 2.32, 2.80, 3.30] {
        b.bolt("battery pack", if x < 2.70 { "front floor" } else { "rear floor" }, c(x, 0.300, 0.270), 14.0);
    }
    subframe(b, o, "front", [0.560, 0.720, 1.260, 1.420], 0.235);
    subframe(b, o, "rear", [3.840, 3.990, 4.500, 4.660], 0.235);
    b.bolt("front subframe", "front rail ~", c(0.560, 0.480, 0.360), 30.0);
    b.bolt("front subframe", "rail foot ~", c(1.420, 0.480, 0.310), 30.0);
    b.bolt("rear subframe", "rear rail ~", c(3.840, 0.500, 0.370), 30.0);
    b.bolt("rear subframe", "rear rail ~", c(4.660, 0.500, 0.340), 30.0);
    b.stage = 4;
    motor(b, o, "front", c(1.040, -0.020, 0.420), 0.92, false);
    motor(b, o, "rear", c(4.290, -0.020, 0.420), 1.10, true);
    b.stage = 3;
    leg(b, o, false, BONES.tower);
    leg(b, o, true, [4.200, 0.560, 0.880]);

    // the rack: its own motor and box, and no shaft to the wheel in the driver's hands
    let rack = c(1.215, 0.0, 0.330);
    let hub = o.hub(false) - Vec3::X * 0.095;
    let flip = |p: Vec3| v(-p.x, p.y, p.z);
    let (end, tie) = (rack + Vec3::X * 0.360, hub + v(-0.030, -0.050, -0.130));
    let gaiter = |s: f32| turned(rack + Vec3::X * s * 0.270, Vec3::X * s, &[[0.0, 0.028], [0.012, 0.036], [0.024, 0.028], [0.036, 0.035], [0.048, 0.026], [0.060, 0.032], [0.072, 0.021], [0.090, 0.012]], 28);
    b.lump("steering rack", rod(flip(end), end, 0.024).with(&rod(end, tie, 0.0085)).with(&rod(flip(end), flip(tie), 0.0085)).with(&turned(rack + v(0.060, 0.0, 0.0), Vec3::X, &[[0.0, 0.026], [0.004, 0.040], [0.050, 0.040], [0.054, 0.026]], 32)), Finish::Silver, 9.0, "steering rack");
    b.inner("steering rack boots", gaiter(1.0).with(&gaiter(-1.0)), Finish::Rubber, 0.4, "steering rack");
    b.inner("steering rack motor", turned(rack + v(-0.190, 0.058, 0.012), Vec3::X, &[[0.0, 0.0], [0.0, 0.034], [0.130, 0.036], [0.134, 0.030], [0.150, 0.0]], 36).with(&boxed(rack + v(-0.235, 0.064, 0.012), [0.050, 0.040, 0.044], 0.010)), Finish::Black, 4.0, "steering rack");
    b.bolt("steering rack", "front subframe", c(1.215, 0.280, 0.290), 18.0);
    let bar = |ax: f32, s: f32| Mesh::tube(&path(&[c(ax + 0.03 * s, 0.655, 0.330), c(ax + 0.200 * s, 0.580, 0.340), c(ax + 0.250 * s, 0.420, 0.300), c(ax + 0.250 * s, 0.0, 0.295)], 0.015), 0.012, 14).both();
    b.lump("front anti-roll bar", bar(AXLE, -1.0), Finish::Black, 4.0, "front anti-roll bar");
    b.bolt("front anti-roll bar", "front subframe", c(AXLE - 0.250, 0.360, 0.270), 12.0);
    b.lump("rear anti-roll bar", bar(REAR, 1.0), Finish::Black, 3.6, "rear anti-roll bar");
    b.bolt("rear anti-roll bar", "rear subframe", c(REAR + 0.250, 0.360, 0.270), 12.0);

    // the nose: radiator, fans, a tub for luggage under the hood
    b.stage = 4;
    b.lump("radiator", boxed(c(0.400, 0.0, 0.500), [0.400, 0.170, 0.022], 0.006).with(&(0..22).fold(Mesh::default(), |g, i| g.with(&boxed(c(0.374, 0.0, 0.345 + 0.0148 * i as f32), [0.385, 0.0018, 0.003], 0.001)))).with(&boxed(c(0.400, 0.415, 0.500), [0.024, 0.176, 0.030], 0.010)).with(&boxed(c(0.400, -0.415, 0.500), [0.024, 0.176, 0.030], 0.010)), Finish::Silver, 14.0, "radiator");
    b.inner("radiator fan", turned(c(0.452, 0.0, 0.500), -Vec3::Z, &[[0.0, 0.168], [0.030, 0.168], [0.032, 0.160], [0.006, 0.156]], 64).with(&(0..9).fold(Mesh::default(), |g, i| g.with(&boxed(v(0.0, 0.095, 0.0), [0.024, 0.062, 0.003], 0.002).turned(Quat::from_rotation_y(0.45)).turned(Quat::from_rotation_z(i as f32 * TAU / 9.0)).moved(c(0.468, 0.0, 0.500))))).with(&turned(c(0.440, 0.0, 0.500), -Vec3::Z, &[[0.0, 0.0], [0.0, 0.048], [0.044, 0.044], [0.050, 0.0]], 32)), Finish::Black, 4.0, "radiator");
    let tub = Mesh::grid(40, 70, |s, t| {
        let (sn, cs) = (t * TAU).sin_cos();
        let f = |v: f32| v.signum() * v.abs().powf(0.45);
        let k = if s < 0.35 { s / 0.35 } else { 1.0 - 0.06 * (s - 0.35) };
        c(0.850 + 0.245 * f(cs) * k, 0.400 * f(sn) * k, 0.700 + if s < 0.35 { 0.0 } else { 0.215 * (s - 0.35) / 0.65 })
    });
    b.lump("front trunk", tub, Finish::Black, 4.5, "front trunk");
    b.inner("front trunk rim", bead(&(0..80).map(|i| { let (sn, cs) = (i as f32 / 80.0 * TAU).sin_cos(); let f = |v: f32| v.signum() * v.abs().powf(0.45); c(0.850 + 0.240 * f(cs), 0.392 * f(sn), 0.917) }).collect::<Vec<_>>(), 0.012, 0.007, true), Finish::Black, 0.5, "front trunk");
    b.bolt("front trunk", "apron ~", c(0.850, 0.420, 0.780), 4.0);
    b.lump("starter battery", boxed(c(1.270, -0.300, 0.780), [0.110, 0.090, 0.070], 0.010), Finish::Black, 9.0, "starter battery");
    b.bolt_once("starter battery", "bulkhead", c(1.380, -0.300, 0.760), 7.0);
    b.lump("brake actuator", boxed(c(1.290, 0.400, 0.740), [0.060, 0.055, 0.080], 0.014).with(&turned(c(1.230, 0.400, 0.760), Vec3::Z, &[[0.0, 0.040], [0.070, 0.040], [0.074, 0.0]], 32)).with(&boxed(c(1.250, 0.400, 0.835), [0.050, 0.035, 0.055], 0.012)), Finish::Silver, 5.5, "brake actuator");
    b.bolt_once("brake actuator", "bulkhead", c(1.400, 0.400, 0.740), 9.0);
    b.lump("charger", boxed(c(4.900, 0.0, 0.590), [0.260, 0.070, 0.170], 0.014), Finish::Silver, 32.0, "charger");
    b.bolt("charger", "boot floor", c(4.900, 0.200, 0.520), 10.0);

    let (rim, loops, cap) = wheel();
    fam::wheels(b, o, "rear ~ corner", &rim, Finish::Black, &[("loops", &loops, Finish::Silver), ("cap", &cap, Finish::Silver)], [18.0, 17.0]);
}

/// Seven bright loops over a fan of thin black spokes, inside a bright ring.
fn wheel() -> (Mesh, Mesh, Mesh) {
    let l = |k: &[[f32; 2]]| k.iter().map(|p| Vec2::from(*p)).collect::<Vec<_>>();
    let mut rim = Mesh::lathe(&l(&[
        [0.108, 0.300], [0.110, 0.2960], [0.106, 0.2910], [0.098, 0.2840], [0.070, 0.2790], [0.050, 0.2690], [0.020, 0.2580],
        [-0.050, 0.2580], [-0.080, 0.2790], [-0.112, 0.2820], [-0.118, 0.2930], [-0.124, 0.2990], [-0.127, 0.2930],
        [-0.108, 0.2740], [-0.075, 0.2710], [-0.045, 0.2510], [0.025, 0.2510], [0.055, 0.2620], [0.075, 0.2720], [0.092, 0.2780], [0.108, 0.300],
    ]), 180);
    let out = |r: f32| glide(&[[0.030, 0.076], [0.085, 0.079], [0.180, 0.087], [0.290, 0.100]], r);
    let bar = |half: f32, deep: f32, back: f32, from: f32| Mesh::grid(24, 12, move |s, t| {
        let r = from + (0.288 - from) * s;
        let k = [[-1.0f32, 1.0f32], [-0.8, 0.0], [0.8, 0.0], [1.0, 1.0], [0.8, 1.05], [-0.8, 1.05]];
        let i = (t * 12.0).round() as usize % 12;
        let (a, b) = (k[i / 2], k[(i / 2 + 1) % 6]);
        let f = (i % 2) as f32 * 0.5;
        let [w, d] = [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f];
        Vec3::new(out(r) - back - deep * d, r, half * w)
    });
    let turn = |a: f32| Quat::from_rotation_x(a);
    for i in 0..49 {
        if i % 7 != 0 {
            rim.add(&bar(0.0028, 0.022, 0.010, 0.060).turned(turn(i as f32 * TAU / 49.0)));
        }
    }
    for i in 0..7 {
        rim.add(&bar(0.0300, 0.030, 0.010, 0.050).turned(turn(i as f32 * TAU / 7.0)));
    }
    rim.add(&turned(Vec3::ZERO, Vec3::X, &[[0.020, 0.095], [0.060, 0.092], [0.072, 0.084], [0.074, 0.040], [0.074, 0.0]], 64));
    // a loop: up one side, round the end, down the other
    let mut line = vec![];
    let (w, r0, r1) = (0.0245f32, 0.108f32, 0.2860f32);
    line.extend((0..=16).map(|i| [w * 0.86 + 0.14 * w * i as f32 / 16.0, r0 + (r1 - 0.004 - r0) * i as f32 / 16.0]));
    line.extend((0..=16).map(|i| [-w + 0.14 * w * i as f32 / 16.0, r1 - 0.004 - (r1 - 0.004 - r0) * i as f32 / 16.0]));
    line.extend((1..10).map(|i| { let a = PI + PI * i as f32 / 10.0; [w * 0.86 * a.cos(), r0 + w * 0.86 * a.sin()] }));
    let ring: Vec<Vec3> = line.iter().map(|[y, r]| Vec3::new(out(*r) - 0.0045, *r, *y)).collect();
    let one = Mesh::sweep(&ring, &[[-0.0075, -0.0045], [0.0075, -0.0045], [0.0075, 0.0036], [0.0062, 0.0045], [-0.0062, 0.0045], [-0.0075, 0.0036]].map(Vec2::from), true, true, |_| Vec3::X, |_| 1.0);
    let mut loops = (0..7).fold(Mesh::default(), |g, i| g.with(&one.clone().turned(turn(i as f32 * TAU / 7.0))));
    loops.add(&turned(Vec3::ZERO, Vec3::X, &[[0.100, 0.2880], [0.1055, 0.2885], [0.1105, 0.2930], [0.1115, 0.2965], [0.1095, 0.3000]], 180));
    let cap = turned(Vec3::X * 0.074, Vec3::X, &[[0.0, 0.037], [0.006, 0.036], [0.009, 0.030], [0.010, 0.0]], 48);
    (rim, loops, cap)
}

// ---- the inside ----

fn inside(b: &mut Bench) {
    let soft = plastic();
    let o = &SHAPE;
    let f = &BONES;
    b.stage = 5;
    fam::chair(b, o, &Chair { x: 2.320, y: 0.420, h: 0.585, floor: 0.330, wide: 0.275, tall: 0.600, bolster: 0.030, ribs: 0.004, cloth: Finish::Leather });
    for (i, x) in f.seats.into_iter().enumerate() {
        b.bolt("front seat runners ~", &format!("floor crossmember {}", i + 1), c(x, 0.380, 0.330), 14.0);
    }
    // what heats, cools, folds and slides the chairs
    b.inner("front seat motors ~", [-0.10f32, 0.10].iter().fold(Mesh::default(), |g, x| g.with(&boxed(c(2.320 + x, 0.420, 0.420), [0.140, 0.026, 0.060], 0.012))), Finish::Black, 22.0, "front seat ~");
    // two armchairs behind, with a chest between them
    let (wall, shelf) = (3.960f32, 1.010f32);
    let inner = o.track[1] * 0.5 - o.tyre.wide * 0.5 - 0.055;
    b.stage = 0;
    b.sheet("rear seat wall", Mesh::grid(26, 60, |s, t| c(wall + 0.170 * s, (inner + 0.06 * s) * (t * 2.0 - 1.0), f.bed + 0.004 + (shelf - f.bed - 0.010) * s)), Finish::Under, 1.2, 10.0, &mild());
    b.sheet("parcel shelf", Mesh::grid(24, 60, |s, t| { let x = wall + 0.165 + (4.800 - wall - 0.165) * s; c(x, o.wall(x, shelf, 0.085) * (t * 2.0 - 1.0), shelf + 0.020 * s) }), Finish::Carpet, 1.0, 8.0, &mild());
    b.weld("parcel shelf", "body side ~", 0.14, 0.05, 6.0);
    b.weld("parcel shelf", "rear post ~", 0.16, 0.05, 6.0);
    b.stage = 5;
    let (rx, ry, rh) = (3.470, 0.430, 0.620);
    fam::folding_chair(b, o, &Chair { x: rx, y: ry, h: rh, floor: 0.330, wide: 0.282, tall: 0.590, bolster: 0.030, ribs: 0.004, cloth: Finish::Leather }, true);
    b.inner("rear seat motors ~", boxed(c(rx + 0.040, ry, 0.420), [0.210, 0.066, 0.150], 0.012), Finish::Black, 24.0, "rear seat base ~");
    // the leg rest hangs folded under the front edge
    b.inner("rear seat leg rest ~", boxed(c(rx - 0.262, ry, rh - 0.190), [0.215, 0.105, 0.026], 0.022), Finish::Leather, 3.0, "rear seat base ~");
    // it stands on rails of its own, like the front ones
    b.bolt("rear seat cushion ~", "rear floor", c(rx - 0.120, ry, 0.480), 16.0);
    b.bolt("rear seat cushion ~", "rear floor", c(rx + 0.080, ry, 0.480), 16.0);
    let chest = |x0: f32, x1: f32, w: f32, z: f32, h: f32| Mesh::grid(30, 40, move |s, t| {
        let k = t * 2.0 - 1.0;
        let edge = (1.0 - k.abs().powi(10)).max(0.0).powf(0.5);
        let end = ease(0.0, 0.05, s) * ease(1.0, 0.95, s);
        c(x0 + (x1 - x0) * s, w * k.clamp(-1.0, 1.0), z - h * (1.0 - edge * end))
    });
    b.lump("rear chest", chest(3.080, 3.900, 0.132, 0.780, 0.400), Finish::Leather, 9.0, "rear chest");
    b.bolt_once("rear chest", "rear floor", c(3.300, 0.090, 0.420), 9.0);
    b.bolt_once("rear chest", "rear floor", c(3.300, -0.090, 0.420), 9.0);
    // a padded lid to lean on, a small screen, and a tray under a flap
    b.rides("rear chest armrest", Mesh::grid(36, 72, |s, t| {
        let (q, p) = (t * TAU).sin_cos();
        let f = |v: f32| v.signum() * v.abs().powf(0.42);
        let r = (s * PI).sin().max(0.0).powf(0.5);
        c(3.735 + 0.150 * f(p) * r, 0.122 * f(q) * r, 0.792 - 0.034 * (s * PI).cos())
    }), Finish::Leather, 1.8, "rear chest");
    b.rides("rear chest top", boxed(c(3.330, 0.0, 0.782), [0.108, 0.004, 0.220], 0.004), Finish::Silver, 0.6, "rear chest");
    b.rides("rear chest screen", boxed(c(3.470, 0.0, 0.787), [0.088, 0.003, 0.058], 0.003), Finish::Dial, 0.3, "rear chest");
    b.rides("rear chest flap", boxed(c(3.290, 0.0, 0.787), [0.092, 0.002, 0.100], 0.002), Finish::Leather, 0.3, "rear chest");
    let pan = |x0: f32, x1: f32| Mesh::grid(((x1 - x0) / 0.03) as usize, 60, move |s, t| { let (x, y) = (x0 + (x1 - x0) * s, 0.810 * (t * 2.0 - 1.0)); c(x, y, fam::pan(f, x, y) + 0.016) });
    b.rides("front carpet", pan(1.480, 2.735), Finish::Carpet, 34.0, "front floor");
    b.rides("rear carpet", pan(2.745, 3.560), Finish::Carpet, 24.0, "rear floor");
    b.rides("boot carpet", Mesh::grid(30, 40, |s, t| c(4.100 + 0.980 * s, (inner - 0.02) * (t * 2.0 - 1.0), f.bed + 0.018)), Finish::Cloth, 12.0, "boot floor");
    b.rides("sill trim ~", Mesh::grid(50, 10, |s, t| c(1.720 + 1.900 * s, 0.835 + 0.060 * t, 0.372 - 0.05 * (1.0 - t).powi(4))), Finish::Silver, 0.8, "sill ~");
    let line = |k: &'static [[f32; 2]], deep: f32, w: f32| { let l = Curve::new(k); Mesh::grid(50, 6, move |s, t| { let [x, z] = l.at(l.len() * s); let (x, z) = (x + 0.6 * w * (t - 0.5), z - 0.5 * w * (t - 0.5)); c(x, o.wall(x, z, deep), z) }) };
    b.rides("pillar trim ~", line(&[[1.600, 1.110], [1.800, 1.240], [2.050, 1.365], [2.280, 1.445]], 0.075, 0.070), Finish::Carpet, 0.8, "body side ~");
    b.rides("roof edge trim ~", line(&[[2.280, 1.445], [2.620, 1.515], [3.000, 1.530], [3.500, 1.505], [4.000, 1.425], [4.350, 1.325]], 0.080, 0.060), Finish::Carpet, 1.0, "body side ~");
    b.rides("post trim ~", line(&[[2.830, 1.080], [2.870, 1.280], [2.905, 1.450]], 0.096, 0.130), Finish::Carpet, 0.8, "centre post ~");
    b.rides("rear post trim ~", line(&[[3.980, 0.900], [4.200, 1.060], [4.480, 1.170]], 0.095, 0.240), Finish::Carpet, 1.4, "body side ~");

    // dash: a long shelf, a slot of glass from door to door under it, pale leather below
    let prof = Curve::new(&[[1.440, 1.060], [1.600, 1.080], [1.780, 1.074], [1.880, 1.052], [1.905, 1.030], [1.880, 1.018], [1.872, 0.965], [1.888, 0.950], [1.910, 0.900], [1.895, 0.840], [1.870, 0.790], [1.850, 0.700], [1.780, 0.640], [1.660, 0.610]]);
    let dash = Mesh::grid(70, 120, |s, t| {
        let [x, z] = prof.at(prof.len() * s);
        let y = 0.835 * (t * 2.0 - 1.0);
        let end = (y / 0.835).abs().powi(4);
        c(x - 0.040 * end * ease(1.50, 1.80, x), y, z - 0.012 * end)
    });
    b.sheet("dash", dash.keep(|p| 0.835 - p.y), Finish::Carpet, 3.0, 12.0, &soft);
    b.sheet("dash lower", dash.drop(|p| 0.836 - p.y), Finish::Leather, 3.0, 8.0, &soft);
    b.weld("dash lower", "dash", 0.03, 0.05, 3.0);
    b.weld("dash", "scuttle box", 0.13, 0.14, 4.0);
    b.bolt("dash", "hinge post ~", c(1.720, 0.830, 0.930), 8.0);
    let slot = |y0: f32, y1: f32, z0: f32, z1: f32, d: f32| Mesh::grid(4, 60, move |s, t| { let y = y0 + (y1 - y0) * t; c(1.876 + d - 0.040 * (y / 0.835).abs().powi(4), y, z0 + (z1 - z0) * s) });
    b.rides("dash slot", slot(-0.800, 0.800, 0.963, 1.017, 0.003), Finish::Dial, 0.9, "dash");
    b.rides("dash slot marks", slot(0.660, 0.740, 0.985, 0.989, 0.005).with(&slot(0.380, 0.440, 0.984, 1.000, 0.005)), Finish::White, 0.02, "dash");
    let lean = Quat::from_rotation_x(0.16);
    let mid = c(1.965, 0.0, 0.905);
    b.rides("screen", boxed(Vec3::ZERO, [0.192, 0.128, 0.008], 0.007).turned(lean).moved(mid), Finish::Black, 1.6, "dash");
    b.rides("screen face", boxed(-Vec3::Z * 0.0088, [0.186, 0.122, 0.0006], 0.0004).turned(lean).moved(mid), Finish::Dial, 0.1, "dash");
    b.rides("screen foot", rod(mid + Vec3::Z * 0.006, c(1.880, 0.0, 0.900), 0.030), Finish::Black, 0.4, "dash");
    b.rides("dash ball", turned(c(1.800, 0.0, 1.074), Vec3::Y, &[[0.0, 0.060], [0.004, 0.058], [0.006, 0.034]], 40).with(&blob(Vec3::splat(0.036)).moved(c(1.800, 0.0, 1.108))), Finish::Second, 0.4, "dash");
    b.rides("console", Mesh::grid(60, 40, |s, t| {
        let k = t * 2.0 - 1.0;
        let x = 1.840 + 0.860 * s;
        let z = glide(&[[1.84, 0.760], [1.92, 0.720], [2.10, 0.665], [2.40, 0.660], [2.62, 0.700], [2.70, 0.660]], x);
        c(x, 0.130 * k, z - 0.340 * (1.0 - (1.0 - k.abs().powi(9)).max(0.0).powf(0.5)))
    }), Finish::Leather, 5.0, "front floor");
    b.rides("console top", boxed(c(2.250, 0.0, 0.667), [0.100, 0.005, 0.170], 0.004), Finish::Leather, 0.6, "front floor");
    b.rides("console tray", boxed(c(2.030, 0.0, 0.693), [0.082, 0.004, 0.075], 0.004), Finish::Silver, 0.3, "front floor");
    fam::kick_trim(b, o, f);
    helm(b);
    fam::pedals(b, "bulkhead", c(1.700, 0.400, 0.440), false);
    b.lump("heater box", boxed(c(1.620, -0.100, 0.850), [0.360, 0.120, 0.090], 0.03), Finish::Black, 22.0, "heater box");
    b.bolt("heater box", "bulkhead", c(1.480, 0.180, 0.850), 5.0);
    b.rides("cabin mirror", boxed(c(2.200, 0.0, 1.395), [0.115, 0.028, 0.010], 0.009).with(&rod(c(2.192, 0.0, 1.410), c(2.170, 0.0, 1.480), 0.007)), Finish::Black, 0.4, "roof");
    let sh = |x: f32, z: f32, d: f32| c(x, o.wall(x, z, d), z);
    fam::belt(b, "front belt ~", "centre post ~", &[sh(2.840, 1.180, 0.120), sh(2.830, 0.860, 0.160), sh(2.800, 0.400, 0.150)]);
    fam::belt(b, "rear belt ~", "rear seat wall", &[c(wall + 0.02, 0.700, shelf - 0.03), c(3.880, 0.728, 0.800), c(3.660, 0.734, 0.450)]);
    let on = |x: f32, y: f32, out: f32| o.top(x, y, out);
    b.stage = 9;
    fam::wipers(b, "cowl louvre", &[
        [on(1.320, 0.560, 0.004), on(1.350, 0.200, 0.012), on(1.352, 0.470, 0.008), on(1.345, -0.080, 0.008)],
        [on(1.320, -0.060, 0.004), on(1.365, -0.400, 0.012), on(1.348, -0.160, 0.008), on(1.400, -0.640, 0.008)],
    ]);
}

/// A squared-off steering wheel on a column that ends in a box: two cables go on from there.
fn helm(b: &mut Bench) {
    let g = "steering wheel";
    let m = c(2.075, 0.420, 0.905);
    let axis = Vec3::new(0.0, 0.40, -0.917).normalize();
    let up = (Vec3::Y - axis * axis.y).normalize();
    let out = axis.cross(up).normalize();
    let at = |x: f32, y: f32, d: f32| m + out * x + up * y + axis * d;
    let ring = |k: f32| (0..120).map(|i| { let (s, c) = (i as f32 / 120.0 * TAU).sin_cos(); let f = |v: f32| v.signum() * v.abs().powf(0.68); at(0.182 * k * f(c), 0.150 * k * f(s), 0.0) }).collect::<Vec<_>>();
    b.lump("steering wheel", Mesh::sweep(&ring(1.0), &ellipse(0.0150, 0.0145, 18), true, true, |_| axis, |_| 1.0), Finish::Carpet, 1.8, g);
    b.inner("steering wheel leather", Mesh::sweep(&ring(0.945), &ellipse(0.0120, 0.0135, 18), true, true, |_| axis, |_| 1.0), Finish::Leather, 0.4, g);
    b.inner("steering wheel spokes", [1.0f32, -1.0].iter().fold(Mesh::default(), |g, s| g.with(&Mesh::sweep(&path(&[at(0.050 * s, 0.004, -0.012), at(0.120 * s, 0.008, -0.006), at(0.170 * s, 0.010, 0.0)], 0.01), &ellipse(0.026, 0.0090, 16), true, false, |_| axis, |_| 1.0))), Finish::Leather, 0.7, g);
    let pad = Mesh::grid(30, 60, |a, t| {
        let (s, c) = (t * TAU).sin_cos();
        let f = |v: f32| v.signum() * v.abs().powf(0.66);
        let e = (1.0 - (1.0 - a).powi(3)).min(1.0);
        at(f(c) * 0.098 * e, f(s) * 0.066 * e, 0.012 - 0.046 * a.powi(4))
    });
    b.inner("steering wheel pad", pad, Finish::Leather, 1.0, g);
    b.inner("steering wheel keys", [1.0f32, -1.0].iter().fold(Mesh::default(), |g, s| g.with(&boxed(Vec3::ZERO, [0.021, 0.022, 0.003], 0.0028).turned(Quat::from_rotation_arc(Vec3::NEG_Z, axis)).moved(at(0.130 * s, 0.009, 0.006)))), Finish::Silver, 0.1, g);
    let foot = m - axis * 0.330;
    b.lump("steering column", rod(m - axis * 0.030, m - axis * 0.110, 0.030).with(&Mesh::sweep(&[m - axis * 0.090, m - axis * 0.200, foot + axis * 0.03], &ellipse(0.052, 0.046, 24), true, false, |_| up, |_| 1.0)), Finish::Black, 5.5, g);
    let q = Quat::from_rotation_arc(Vec3::NEG_Z, axis);
    b.inner("steering column box", boxed(Vec3::ZERO, [0.062, 0.058, 0.030], 0.010).turned(q).moved(foot).with(&boxed(Vec3::ZERO, [0.052, 0.048, 0.034], 0.006).turned(q).moved(foot)), Finish::Black, 2.0, g);
    b.inner("steering column clamp", (0..4).fold(Mesh::default(), |g, i| g.with(&boxed(Vec3::ZERO, [0.056, 0.012, 0.010], 0.004).turned(q).moved(m - axis * (0.215 + 0.022 * i as f32) + up * 0.048))), Finish::Alloy, 1.0, g);
    b.inner("stalks", [-1.0f32, 1.0].iter().fold(Mesh::default(), |g, s| g.with(&Mesh::tube(&path(&[at(0.030 * s, 0.020, -0.060), at(0.100 * s, 0.026, -0.052), at(0.150 * s, 0.034, -0.040)], 0.01), 0.0065, 12))), Finish::Black, 0.3, g);
    // through the bulkhead to the rack, each its own way
    for (n, d) in [(1, 0.0f32), (2, 0.050)] {
        let l = path(&[foot + up * (0.02 - d) - axis * 0.030, foot + Vec3::new(-0.030 - d, -0.120, 0.060), c(1.480, 0.340 - d, 0.560), c(1.360, 0.200 - d, 0.470), c(1.250, -0.170 + d, 0.440)], 0.02);
        b.rides(&format!("steering cable {n}"), Mesh::tube(&l, 0.0042, 10), Finish::Rubber, 0.3, "bulkhead");
    }
    b.bolt_once("steering column", "dash", m - axis * 0.240 + up * 0.050, 9.0);
    b.bolt_once("steering column", "dash lower", c(1.800, 0.420, 0.700), 9.0);
}

fn joints(b: &mut Bench) {
    fam::seams(b);
    for (x, y, reach, kn) in [
        ("windscreen", "roof front cover", 0.06, 2.5), ("windscreen", "body side ~", 0.06, 3.0), ("cowl louvre", "scuttle box", 0.16, 1.0),
        ("roof front cover", "screen header", 0.05, 3.0), ("roof front cover", "roof", 0.05, 2.0), ("roof rear cover", "rear header", 0.05, 3.0), ("roof rear cover", "roof", 0.05, 2.0),
        ("roof", "body side ~", 0.05, 4.0), ("rear window", "roof rear cover", 0.05, 2.0), ("rear window", "body side ~", 0.06, 2.5), ("quarter glass ~", "body side ~", 0.04, 2.0),
        ("rear bumper cover", "tail wall", 0.16, 1.0), ("front wing ~", "body side ~", 0.04, 3.0),
    ] {
        b.weld(x, y, reach, 0.05, kn);
    }
    b.bolt("front wing ~", "hinge post ~", c(1.620, 0.900, 0.420), 6.0);
    b.bolt("front wing ~", "upper rail ~", c(0.700, 0.800, 0.860), 6.0);
    for d in [-0.02f32, 0.02] {
        b.bolt("hood frame", "upper rail ~", c(1.220, 0.700 + d, 0.960), 9.0);
        b.bolt("boot lid frame", "parcel shelf", c(4.860, 0.480 + d, 1.120), 9.0);
    }
    b.bolt_once("hood frame", "radiator support", c(0.300, 0.01, 0.800), 7.0);
    b.bolt_once("boot lid frame", "tail wall", c(5.200, 0.0, 0.730), 7.0);
    b.bolt("radiator", "radiator support", c(0.370, 0.360, 0.640), 5.0);
    b.bolt("radiator", "radiator support", c(0.370, 0.360, 0.350), 5.0);
    b.bolt("rear door ~", "body side ~", c(3.870, 0.900, 0.880), 22.0);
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
