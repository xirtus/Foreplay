// SPDX-License-Identifier: MPL-2.0
//! Dimity: a round little coupe drawn with three circles, one for the roof and one over each pair
//! of wheels. Four cylinders lie across its nose, there is a flower in a vase on the dash, and one
//! big dial behind the steering wheel.

use crate::cockpit::{Face, Gauge, Wheel};
use crate::family::{self as fam, Bay, Body, Chair, Four, Frame, Leaf, fold, mild, plastic, poly, smooth_min, square};
use crate::kit::{Bench, Car, Drives, Finish, Piece, Trim, Tyre, blob, boxed, ellipse, rod, turned};
use crate::rig::Fix;
use crate::shape::{Curve, Mesh, ease, path};
use crate::switchgear::{self as gear, ROUND};
use crate::works::{Hull, bead, glide, smooth_max, steel_wheel};
use bevy_math::{Quat, Vec2, Vec3};
use std::f32::consts::{PI, TAU};

pub const CAR: Car = Car {
    name: "dimity-v2",
    trim: Trim { paint: [0.300, 0.430, 0.235], second: [0.028, 0.028, 0.030], metal: 0.35, seats: [0.125, 0.123, 0.120], carpet: [0.070, 0.070, 0.074] },
    weighs: 1270.0,
    drives: Drives { low: true, top_speed: 51.0, to_sixty: 10.6, grip: 0.91, front_drive: 1.0, redline_rpm: 6300.0, drag_area: 0.83, spring: 29_000.0 },
    make,
};

const AXLE: f32 = 0.795;
const REAR: f32 = 3.307;
const SHAPE: Body = Body {
    hull: Hull { skin: body, nose: 0.0 - AXLE, tail: 4.082 - AXLE, wide: 0.862, low: 0.182, high: 1.050 },
    axle: AXLE,
    rear: REAR,
    track: [1.508, 1.494],
    tyre: Tyre { r: 0.316, wide: 0.205, bead: 0.2045, hub: 0.304, blocks: false },
};

/// `x` behind the nose, `y` left of the middle, `z` above the road.
fn c(x: f32, y: f32, z: f32) -> Vec3 {
    SHAPE.c(x, y, z)
}

fn r(p: Vec3) -> Vec3 {
    Vec3::new(AXLE - p.z, p.x.abs(), p.y)
}

/// The long arc from the lamps over the roof to the tail.
fn arc(x: f32) -> f32 {
    glide(&[[0.05, 0.509], [0.10, 0.587], [0.15, 0.654], [0.22, 0.711], [0.29, 0.776], [0.45, 0.858], [0.70, 0.924], [0.90, 0.963], [1.06, 1.012], [1.30, 1.168], [1.60, 1.367], [1.85, 1.434], [2.15, 1.480], [2.45, 1.452], [2.80, 1.378], [3.10, 1.225], [3.44, 0.969], [3.60, 0.825], [3.77, 0.679], [3.90, 0.540], [4.00, 0.400]], x)
}

fn cabin(p: Vec3) -> f32 {
    let q = r(p);
    let slope = (arc(q.x + 0.02) - arc(q.x - 0.02)) / 0.04;
    let up = (q.z - arc(q.x) + 0.030 * (q.y / 0.70).powi(2)) / (1.0 + slope * slope).sqrt();
    let wide = glide(&[[0.05, 0.432], [0.20, 0.474], [0.45, 0.595], [0.70, 0.696], [1.05, 0.708], [1.30, 0.702], [1.70, 0.751], [2.40, 0.768], [2.90, 0.752], [3.20, 0.702], [3.50, 0.611], [3.75, 0.509], [4.00, 0.428]], q.x);
    let lean = glide(&[[0.20, -0.012], [0.45, -0.009], [0.70, 0.007], [0.95, -0.026], [1.10, -0.042], [1.20, -0.093], [1.35, -0.179], [1.50, -0.297]], q.z);
    smooth_max(up, (q.y - wide - lean) * 0.94, 0.117).max(0.130 - q.x).max(q.x - 3.840)
}

/// The circle over a pair of wheels.
fn wing(p: Vec3, rear: bool) -> f32 {
    let q = r(p);
    let (d, fore, aft, top, z, out, n, blend) = if rear { (q.x - REAR, 0.609, 0.545, 0.581, 0.313, 0.859, 2.238f32, 0.154) } else { (q.x - AXLE, 0.732, 0.620, 0.581, 0.284, 0.862, 2.326f32, 0.149) };
    let e = ((d.abs() / if d < 0.0 { fore } else { aft }).powf(n) + ((q.z - z).abs() / top).powf(n)).powf(1.0 / n);
    let plan = if rear { 0.234 * ease(3.45, 4.10, q.x).powf(1.152) } else { 0.350 * ease(0.62, 0.0, q.x).powf(1.024) };
    let side = q.y - out + plan + 0.020 * (d.abs() / 0.55).min(1.4).powi(2);
    // it fades toward the middle, where hood and tailgate run between the wings
    smooth_max((e - 1.0) * 0.50 + 0.30 * (if rear { 0.53 } else { 0.46 } - q.y).max(0.0), side, blend)
}

/// The bumpers, rounded in plan and in one piece with the wings.
fn chin(p: Vec3) -> f32 {
    let q = r(p);
    let y = q.y / 0.80;
    let front = glide(&[[0.20, 0.099], [0.30, 0.039], [0.43, -0.000], [0.52, 0.013], [0.60, 0.060], [0.70, 0.131]], q.z) + 0.245 * y.powf(3.642) - q.x;
    let back = q.x - glide(&[[0.20, 3.987], [0.30, 4.047], [0.43, 4.081], [0.52, 4.070], [0.60, 4.040], [0.70, 3.985]], q.z) + 0.377 * y.powf(1.919);
    let (ends, wide) = if q.x < 2.0 { (front.max(q.x - 0.70), 0.784) } else { (back.max(3.40 - q.x), 0.799) };
    smooth_max(smooth_max(ends, q.y - wide, 0.10), q.z - 0.640, 0.110)
}

fn body(p: Vec3) -> f32 {
    let rear = -p.z > 1.3;
    let round = smooth_min(wing(p, rear), chin(p), 0.090);
    let floor = glide(&[[0.0, 0.172], [0.80, 0.180], [1.50, 0.205], [3.0, 0.210], [4.0, 0.222]], AXLE - p.z);
    smooth_min(cabin(p), round, 0.016).max(floor - p.y)
}

/// Positive on the body proper, negative on the wings: its zero is the crease between them.
fn crease(p: Vec3) -> f32 {
    smooth_min(wing(p, -p.z > 1.3), chin(p), 0.090) - cabin(p)
}

/// The wings, with the strip between hood and lamps.
fn outer(p: Vec3) -> f32 {
    crease(p).min(AXLE - p.z - 0.62)
}

const GAP: f32 = 0.0022;

fn arch(p: Vec3) -> f32 {
    let q = r(p);
    if q.y < 0.58 { return 0.1; }
    [[AXLE, 0.345], [REAR, 0.338]].iter().map(|[x, k]| {
        let d = Vec2::new(q.x - x, q.z - 0.312);
        if d.y > 0.0 { d.length() - k } else { d.x.abs() - k + 0.05 * d.y.abs() }
    }).fold(1.0, f32::min)
}

/// The deep round front edge of the hood.
fn nose_line(y: f32) -> f32 {
    glide(&[[0.0, 0.616], [0.15, 0.619], [0.25, 0.631], [0.35, 0.670], [0.461, 0.748], [0.60, 0.800], [0.90, 0.850]], y)
}

fn hood(p: Vec3) -> f32 {
    let q = r(p);
    if q.x > 1.25 { return 1.0; }
    let back = q.x - glide(&[[0.0, 0.842], [0.25, 0.864], [0.42, 0.900], [0.56, 0.946], [0.72, 1.040]], q.y);
    smooth_max(smooth_max(-crease(p), back, 0.012), nose_line(q.y) - q.z, 0.012)
}

fn screen(p: Vec3) -> f32 {
    let q = r(p);
    if !(0.80..1.80).contains(&q.x) || q.z < 0.85 { return 1.0; }
    poly(Vec2::new(q.y, q.x), &[[-0.3, 0.885], [0.10, 0.886], [0.25, 0.905], [0.42, 0.938], [0.55, 0.972], [0.635, 1.018], [0.672, 1.085], [0.555, 1.600], [0.50, 1.622], [0.27, 1.636], [-0.3, 1.642]], 0.018).max(0.930 - q.z)
}

/// How far below the roof's arc the side glass ends.
fn below(x: f32) -> f32 {
    glide(&[[1.20, 0.205], [1.45, 0.138], [1.70, 0.106], [2.10, 0.092], [2.41, 0.094], [2.80, 0.137], [3.14, 0.250]], x)
}

fn door(p: Vec3) -> f32 {
    let q = r(p);
    if q.y < 0.42 { return 1.0; }
    // its upper edge is the roof's own arc, a hand lower; its front foot follows the wing back
    let over = q.z - arc(q.x) + below(q.x) - 0.040;
    let foot = smooth_max(square(Vec2::new(q.x, q.z), [1.236, 0.268], [2.435, 1.60], 0.030), over * 0.86, 0.020);
    if q.x < 1.5 { smooth_max(foot, -crease(p), 0.030) } else { foot }
}

fn arch_of_glass(q: Vec3) -> f32 {
    if q.y < 0.40 || q.z < 0.86 { return 1.0; }
    smooth_max(0.919 + 0.0215 * (q.x - 1.215) - q.z, (q.z - arc(q.x) + below(q.x)) * 0.84, 0.012)
}

fn window(p: Vec3) -> f32 {
    let q = r(p);
    arch_of_glass(q).max(q.x - 2.380).max(1.225 - q.x)
}

fn quarter(p: Vec3) -> f32 {
    let q = r(p);
    arch_of_glass(q).max(2.478 - q.x)
}

fn hatch(p: Vec3) -> f32 {
    let q = r(p);
    if q.x < 2.70 { return 1.0; }
    // straight sides, and below them the deep round end between the wings
    let end = poly(Vec2::new(q.y, q.z), &[[-0.3, 0.676], [0.10, 0.677], [0.24, 0.689], [0.36, 0.722], [0.45, 0.772], [0.52, 0.838], [0.556, 0.900], [0.560, 1.60], [-0.3, 1.60]], 0.010);
    let half = glide(&[[2.76, 0.520], [3.00, 0.548], [3.25, 0.560], [3.50, 0.562]], q.x);
    smooth_max(end.max(q.y - half), 2.730 + 0.075 * (q.y / 0.5).powi(2) - q.x, 0.030)
}

fn back_glass(p: Vec3) -> f32 {
    let q = r(p);
    if q.x < 2.70 { return 1.0; }
    let half = glide(&[[2.80, 0.490], [3.10, 0.520], [3.30, 0.526], [3.52, 0.526]], q.x);
    smooth_max((q.y - half).max(2.758 + 0.075 * (q.y / 0.5).powi(2) - q.x), q.x - 3.438 + 0.025 * (q.y / 0.6).powi(2), 0.030)
}

fn lamp_at(rear: bool) -> Vec3 {
    if rear { SHAPE.tail(0.610, 0.718, 0.0) } else { SHAPE.nose(0.636, 0.695, 0.0) }
}

fn headlamp(p: Vec3) -> f32 {
    if p.z < 0.0 { 1.0 } else { let d = (Vec3::new(p.x.abs(), p.y, p.z) - LAMPS[0]) * Vec3::new(0.86, 1.0, 0.86); d.length() - 0.113 }
}

fn tail_lamp(p: Vec3) -> f32 {
    if p.z > -2.6 { 1.0 } else { ((Vec3::new(p.x.abs(), p.y, p.z) - LAMPS[1]) * Vec3::new(0.80, 1.0, 0.80)).length() - 0.092 }
}

static LAMPS: std::sync::LazyLock<[Vec3; 2]> = std::sync::LazyLock::new(|| [lamp_at(false), lamp_at(true)]);

/// The bumper covers' upper edges.
fn cover(p: Vec3) -> f32 {
    let q = r(p);
    if q.x < 2.0 { (q.z - 0.622 - 0.012 * q.x).min((q.z - nose_line(q.y)).max(q.y - 0.20)).max(q.x - AXLE) } else { (q.z - glide(&[[3.40, 0.638], [3.65, 0.660], [3.80, 0.668]], q.x)).max(REAR - q.x) }
}

fn mouth(p: Vec3) -> f32 {
    let q = r(p);
    if q.x > 0.4 { 1.0 } else { square(Vec2::new(q.y, q.z), [-0.545, 0.220], [0.545, 0.340], 0.026) }
}

fn plate_bay(p: Vec3) -> f32 {
    let q = r(p);
    if q.x < 3.6 { 1.0 } else { square(Vec2::new(q.y, q.z), [-0.330, 0.512], [0.330, 0.632], 0.018) }
}

fn plate_plane(z: f32) -> f32 {
    3.922 + 0.25 * (0.632 - z)
}

fn press(p: Vec3) -> f32 {
    let lip = 0.0055 * ease(0.026, 0.010, arch(p));
    let q = r(p);
    // the plate stands upright in a hollow of the bumper
    lip - (q.x - plate_plane(q.z) + 0.10 * q.y * q.y).max(0.0) * ease(0.004, -0.016, plate_bay(p))
}

const BONES: Frame = Frame {
    rail: [0.105, 0.470, 0.440],
    box_: [0.044, 0.068, 3.7],
    fire: 1.000,
    cowl: [1.040, 0.915],
    floor: 0.235,
    sill: [1.330, 2.840, 0.655, 0.272],
    kick: 2.860,
    bed: 0.430,
    end: 3.800,
    well: [3.560, 0.290, 0.150],
    tunnel: [0.120, 0.120, 0.0],
    seats: [1.840, 2.240],
    tower: [0.810, 0.545, 0.800],
    brace: [0.285, 0.300, 0.665, 0.560],
    hinge: &[[1.445, 0.290], [1.372, 0.620], [1.275, 0.880]],
    centre: &[[2.510, 0.290], [2.505, 0.620], [2.485, 0.950], [2.455, 1.260]],
    back: &[[2.860, 0.420], [2.960, 0.640], [3.060, 0.920], [2.960, 1.080], [2.800, 1.210]],
    pillar: &[[1.170, 0.890], [1.300, 1.030], [1.480, 1.160], [1.680, 1.258]],
    gutter: &[[1.660, 1.250], [2.050, 1.325], [2.400, 1.325], [2.650, 1.275], [2.820, 1.205]],
    bows: &[1.775, 2.260, 2.780],
    bow_wide: 0.500,
    arch: [0.338, 0.338],
    heavy: 0.92,
};

const ENGINE: Four = Four { at: Vec3::new(-0.110, 0.410, 0.150), across: true, lean: 0.20, size: 0.96, cover: Finish::Black, iron: true };

fn panels(b: &mut Bench) {
    let (mild, soft) = (mild(), plastic());
    let o = &SHAPE;
    let skin = o.skin(0.0092, press).drop(arch);
    b.stage = 9;
    fam::lid(b, "hood", skin.keep(|p| hood(p) + GAP), hood, |p| { let q = r(p); ((q.y - 0.36 * ((q.x - 0.62) / 0.42).abs()).abs() - 0.032).min((q.x - 0.62).abs() - 0.036) }, [8.5, 5.0]);

    // bumpers in the body's colour
    b.stage = 10;
    let ends = skin.clone().drop(headlamp).keep(|p| cover(p) + GAP).drop(|p| hood(p) - GAP);
    let front = ends.keep(|p| r(p).x - 2.0);
    b.sheet("front bumper cover", fold(front.drop(mouth), 0.003, 0.014).both(), Finish::Paint, 3.0, 4.8, &soft);
    let back = ends.keep(|p| 2.0 - r(p).x);
    b.sheet("rear bumper cover", fold(back, 0.003, 0.014).both(), Finish::Paint, 3.0, 5.2, &soft);

    // wings, bolted on
    let rest = skin.drop(|p| cover(p) - GAP).drop(|p| hood(p) - GAP).drop(|p| door(p) - GAP).drop(|p| hatch(p) - GAP).drop(screen).drop(quarter);
    b.stage = 7;
    let wings = rest.keep(outer).keep(|p| r(p).x - 1.50).drop(headlamp);
    b.sheet("front wing ~", fold(wings, 0.002, 0.012), Finish::Paint, 0.9, 3.6, &mild);
    b.stage = 2;
    let cowl = |p: Vec3| { let q = r(p); (q.x - 1.12).max(q.y - 0.655).max(0.82 - q.x) };
    let shell = rest.drop(|p| outer(p).max(r(p).x - 1.50) - GAP).drop(cowl).drop(tail_lamp);
    let top = |p: Vec3| { let q = r(p); (q.y - 0.500).max(1.200 - q.z).max(1.58 - q.x) };
    b.sheet("roof", fold(shell.keep(top), 0.002, 0.012).both(), Finish::Paint, 0.8, 11.5, &mild);
    b.rides("headlining", skin.keep(|p| { let q = r(p); (1.80 - q.x).max(q.x - 2.76).max(q.y - 0.520).max(1.10 - q.z) }).offset(-0.036).both(), Finish::Lining, 2.4, "roof");
    let side = shell.drop(|p| top(p) - 0.001);
    let tail = |p: Vec3| { let q = r(p); (3.72 - q.x).max(q.y - 0.560) };
    b.sheet("body side ~", fold(side.drop(tail), 0.002, 0.014), Finish::Paint, 0.8, 17.0, &mild);
    b.sheet("tail panel", fold(side.keep(tail), 0.002, 0.012).both(), Finish::Paint, 0.8, 1.6, &mild);

    b.stage = 5;
    fam::glaze(b, "windscreen", skin.keep(screen).both(), "roof", 6.0, 13.0, 0.0085, true);
    let pane = skin.keep(quarter);
    fam::glaze(b, "quarter glass ~", pane, "body side ~", 4.0, 2.6, 0.0075, false);
    b.weld("quarter glass ~", "body side ~", 0.035, 0.05, 2.0);
    b.sheet("cowl louvre", skin.keep(|p| cowl(p).max(-hood(p) + GAP).max(-screen(p))).offset(-0.003).both(), Finish::Black, 2.5, 1.0, &soft);

    // a door with a frameless look: black where the post is
    let leaf = skin.keep(|p| door(p) + GAP);
    fam::door(b, o, Leaf { name: "door", skin: leaf.drop(window), glass: skin.keep(window), x: [1.415, 2.405], z: [0.330, 0.915], kg: [15.5, 4.6], hinge: "hinge post ~", latch: "centre post ~", backward: false, casing: Finish::Carpet, pane: Finish::Pane, winder: false });
    b.rides("door post cover ~", leaf.keep(|p| (r(p).x - 2.434).max(2.372 - r(p).x).max(arch_of_glass(r(p)) - 0.004)).offset(0.0015), Finish::Black, 0.2, "door ~");
    b.rides("quarter post cover ~", side_strip(&skin), Finish::Black, 0.2, "body side ~");
    fam::pull(b, o, "door", 2.317, 0.810, Finish::Paint);
    b.rides("door top ~", Mesh::grid(50, 8, |s, t| { let (x, z) = (1.350 + 1.030 * s, 0.852 + 0.060 * t); c(x, o.wall(x, z, 0.0665 + 0.004 * (t * PI).sin()), z) }), Finish::Paint, 0.5, "door casing ~");
    let m = c(1.355, 0.812, 1.031);
    fam::mirror(b, "door ~", m, o.side(1.300, 0.932, -0.004), Vec3::new(0.100, 0.064, 0.080), 0.72, Finish::Paint);

    // hatch
    b.stage = 8;
    let lid = skin.keep(|p| hatch(p) + GAP);
    // the glass is glued onto the frame, which runs 55 mm in under its edge
    fam::lid(b, "tailgate", lid.drop(back_glass), |p| hatch(p).max(-back_glass(p) - 0.055), |_| 1.0, [7.5, 5.0]);
    fam::glaze(b, "rear window", lid.keep(back_glass).both(), "tailgate", 3.5, 7.5, 0.0060, false);
    b.weld("rear window", "tailgate", 0.035, 0.05, 2.0);
    ends_of_it(b, &skin, &front);
}

fn side_strip(skin: &Mesh) -> Mesh {
    skin.keep(|p| { let q = r(p); (q.x - 2.484).max(2.438 - q.x).max(arch_of_glass(q) - 0.004) }).offset(0.0015)
}

fn ends_of_it(b: &mut Bench, skin: &Mesh, front: &Mesh) {
    let soft = plastic();
    let o = &SHAPE;
    b.stage = 9;
    // round lamps under one clear dome each
    let dome = skin.keep(|p| headlamp(p) + 0.0015);
    b.sheet("headlamp ~", dome.clone().offset(0.001).hem(0.0015, 0.014, |_| true), Finish::LampGlass, 3.0, 1.5, &soft);
    let m = LAMPS[0];
    let k = |p: Vec3| (headlamp(p) / -0.112).clamp(0.0, 1.0);
    b.rides("headlamp shell ~", dome.map(|p| p + Vec3::new(-0.12, -0.16, -0.96) * (0.006 + 0.060 * k(p).powf(0.6))), Finish::Steel, 0.6, "headlamp ~");
    let aim = Vec3::new(0.10, 0.05, 1.0).normalize();
    for (n, dy, dz, q) in [("main", 0.020f32, 0.018f32, 0.052f32), ("low", -0.040, -0.046, 0.034)] {
        let at = m + Vec3::new(dy, dz, -0.040 - 0.30 * (0.05 - dz));
        b.rides(&format!("headlamp {n} bowl ~"), turned(at, aim, &[[-0.030, 0.008], [-0.026, q * 0.45], [-0.010, q * 0.80], [0.012, q], [0.014, q + 0.003]], 44).flipped(), Finish::Mirror, 0.2, "headlamp ~");
        b.rides(&format!("headlamp {n} bulb ~"), turned(at - aim * 0.028, aim, &[[0.0, 0.007], [0.020, 0.007], [0.028, 0.012], [0.034, 0.0]], 20), Finish::Chrome, 0.03, "headlamp ~");
    }
    b.weld("headlamp ~", "front wing ~", 0.03, 0.07, 1.5);
    let lens = skin.keep(|p| tail_lamp(p) + 0.0015);
    b.sheet("tail lamp ~", lens.clone().offset(0.004).hem(0.002, 0.016, |_| true), Finish::RedLens, 3.0, 0.8, &soft);
    b.rides("tail turn lamp ~", lens.keep(|p| { let d = p.y - LAMPS[1].y; (0.008 - d).max(d - 0.046) }).offset(0.0050), Finish::AmberLens, 0.05, "tail lamp ~");
    b.rides("tail lamp shell ~", lens.map(|p| p + Vec3::new(-0.25, 0.0, 0.95) * 0.026), Finish::White, 0.3, "tail lamp ~");
    b.weld("tail lamp ~", "body side ~", 0.035, 0.06, 1.5);

    // the mouth: mesh, one bar through it, and a ring at each end
    b.stage = 10;
    let on = "front bumper cover";
    b.rides("mouth backing", front.keep(|p| mouth(p) - 0.004).map(|p| p - Vec3::Z * 0.045).both(), Finish::Black, 0.4, on);
    let run = |z: f32, w: f32, out: f32| (0..=40).map(|i| o.nose(w * (i as f32 / 20.0 - 1.0), z, out)).collect::<Vec<_>>();
    b.rides("mouth bar", Mesh::sweep(&run(0.2830, 0.535, -0.016), &ellipse(0.012, 0.0085, 14), true, false, |_| Vec3::Y, |_| 1.0), Finish::Paint, 0.5, on);
    let mesh = (0..4).fold(Mesh::default(), |g, i| g.with(&Mesh::tube(&run([0.238, 0.260, 0.306, 0.326][i], 0.530, -0.032), 0.0022, 6))).with(&(-20..=20).fold(Mesh::default(), |g, i| { let y = 0.026 * i as f32; g.with(&Mesh::tube(&[o.nose(y, 0.226, -0.033), o.nose(y, 0.336, -0.033)], 0.0020, 6)) }));
    b.rides("mouth mesh", mesh, Finish::Black, 0.4, on);
    let ring = o.nose(0.437, 0.2830, -0.022);
    b.rides("mouth ring ~", turned(ring, Vec3::Z, &[[-0.020, 0.046], [0.018, 0.051], [0.029, 0.048], [0.032, 0.042], [0.025, 0.038], [-0.020, 0.036]], 44), Finish::Paint, 0.2, on);
    b.rides("fog lamp ~", turned(ring, Vec3::Z, &[[-0.022, 0.0], [-0.016, 0.018], [-0.002, 0.036], [0.004, 0.038]], 36).flipped(), Finish::Mirror, 0.2, on);
    b.rides("fog lamp glass ~", turned(ring, Vec3::Z, &[[0.004, 0.038], [0.010, 0.030], [0.013, 0.0]], 36), Finish::LampGlass, 0.1, on);
    let oval = |mid: [f32; 2], half: [f32; 2], out: f32, from: f32, to: f32| Mesh::grid(24, 20, move |s, t| {
        let u = from + (to - from) * s;
        let h = (1.0 - u.abs().powi(6)).max(0.0).powf(1.0 / 4.0);
        let v = (t * 2.0 - 1.0) * h;
        o.nose(mid[0] + half[0] * u, mid[1] + half[1] * v, out * (1.0 - (u * u + v * v).min(1.0).powi(3)))
    }).flipped();
    b.rides("turn lamp ~", oval([0.685, 0.435], [0.086, 0.030], 0.0065, 0.10, 1.0), Finish::AmberLens, 0.1, on);
    b.rides("parking lamp ~", oval([0.685, 0.435], [0.086, 0.030], 0.0065, -1.0, 0.10), Finish::LampGlass, 0.1, on);
    b.rides("turn lamp back ~", oval([0.685, 0.435], [0.088, 0.032], 0.0020, -1.0, 1.0), Finish::Steel, 0.05, on);
    b.rides("front plate", boxed(o.nose(0.0, 0.440, 0.010), [0.152, 0.076, 0.0012], 0.001), Finish::White, 0.2, on);
    b.rides("front plate holder", boxed(o.nose(0.0, 0.440, 0.004), [0.160, 0.084, 0.005], 0.003), Finish::Black, 0.2, on);
    b.stage = 8;
    fam::bumper(b, o, "front", [[0.058, 0.0], [0.092, 0.34], [0.176, 0.55]], 0.440, [0.024, 0.050], 2.2, -0.032, "front rail ~", [0.150, 0.470]);
    b.weld(on, "front wing ~", 0.05, 0.08, 0.8);
    b.weld(on, "wheel arch liner ~", 0.07, 0.10, 0.5);
    b.bolt(on, "radiator support", c(0.110, 0.300, 0.585), 2.0);

    let on = "rear bumper cover";
    fam::bumper(b, o, "rear", [[3.990, 0.0], [3.940, 0.32], [3.830, 0.55]], 0.450, [0.022, 0.046], 1.5, 0.0, "tail wall", [3.860, 0.440]);
    b.weld(on, "rear bumper beam", 0.13, 0.16, 1.0);
    b.weld(on, "body side ~", 0.05, 0.08, 0.8);
    b.weld(on, "tail panel", 0.05, 0.08, 0.8);
    b.stage = 10;
    b.rides("rear plate", boxed(Vec3::ZERO, [0.186, 0.052, 0.0012], 0.001).turned(Quat::from_rotation_x(0.245)).moved(c(plate_plane(0.564) + 0.046, 0.0, 0.564)), Finish::White, 0.2, on);
    b.rides("plate lamps", boxed(o.tail(0.215, 0.590, -0.014), [0.012, 0.022, 0.005], 0.004).with(&boxed(o.tail(-0.215, 0.590, -0.014), [0.012, 0.022, 0.005], 0.004)), Finish::LampGlass, 0.1, on);
    let spot = |y: f32| turned(o.tail(y, 0.326, -0.006), Vec3::new(y.signum() * 0.35, 0.0, -0.94), &[[0.0, 0.037], [0.010, 0.036], [0.015, 0.026], [0.017, 0.0]], 36);
    b.rides("rear fog lamp", spot(0.515), Finish::RedLens, 0.1, on);
    b.rides("reversing lamp", spot(-0.515), Finish::LampGlass, 0.1, on);
    b.stage = 9;
    let brake = (0..=16).map(|i| { let y = 0.130 * (i as f32 / 8.0 - 1.0); o.top(3.468, y, 0.002) }).collect::<Vec<_>>();
    b.rides("third brake lamp", bead(&brake, 0.009, 0.007, false), Finish::RedLens, 0.1, "tailgate");
    // the filler sits on top of the right wing
    b.rides("fuel door", Mesh::grid(16, 40, |s, t| { let w = Vec2::from_angle(t * TAU) * s; o.top(3.515 + 0.078 * w.x, -0.690 + 0.072 * w.y, 0.0015 + 0.0015 * (1.0 - s.powi(8))) }).flipped(), Finish::Paint, 0.2, "body side right");
    let foot = o.top(2.640, 0.0, 0.004);
    b.rides("aerial", rod(foot, foot + Vec3::new(0.0, 0.230, -0.330), 0.0024).with(&blob(Vec3::new(0.013, 0.012, 0.028)).moved(foot)), Finish::Black, 0.1, "roof");
    b.rides("sill strip ~", Mesh::grid(60, 8, |s, t| { let x = 1.340 + 1.440 * s; let z = 0.212 + 0.044 * t; o.side(x, z, 0.002 + 0.007 * (t * PI).sin()) }).hem(0.002, 0.003, |_| true), Finish::Second, 0.5, "body side ~");
    let mark = o.side(1.192, 0.836, 0.003);
    b.rides("side marker ~", boxed(mark, [0.004, 0.012, 0.028], 0.0035), Finish::LampGlass, 0.05, "body side ~");
}

fn works(b: &mut Bench) {
    let o = &SHAPE;
    b.stage = 4;
    fam::four(b, ENGINE);
    fam::transaxle(b, o, ENGINE, 48.0);
    fam::bay(b, &Bay {
        radiator: c(0.330, 0.0, 0.480),
        half: [0.330, 0.165],
        fans: 2,
        hoses: [ENGINE.p(0.09, 0.300, -0.200), ENGINE.p(0.10, 0.050, 0.080)],
        battery: c(0.530, 0.430, 0.620),
        air: c(0.560, -0.420, 0.660),
        inlet: ENGINE.p(0.232, 0.200, -0.250),
        booster: c(1.045, 0.360, 0.760),
        washer: c(0.360, -0.600, 0.440),
        coolant: c(0.860, 0.560, 0.800),
        fuses: c(0.480, 0.540, 0.700),
    });
    b.stage = 3;
    fam::struts(b, o, &BONES, [c(0.780, 0.360, 0.215), c(1.000, 0.370, 0.215)], c(1.020, 0.0, 0.300), 0.128);
    fam::cradle(b, o, [0.560, 1.060], 0.205, 0.370);
    fam::mounts(b, o, &BONES, ENGINE, 1.060, 0.205);
    b.stage = 3;
    fam::twist_beam(b, o, c(3.350, 0.560, 0.660), 0.116);
    b.stage = 4;
    fam::exhaust(b, &[ENGINE.p(-0.150, -0.060, -0.030), c(1.040, 0.0, 0.215), c(1.260, 0.0, 0.240), c(2.500, 0.0, 0.236), c(2.850, 0.020, 0.250), c(3.150, 0.120, 0.330), c(3.550, 0.300, 0.300)], 0.024, Some([c(1.350, 0.0, 0.245), c(1.640, 0.0, 0.245)]), [c(3.600, 0.420, 0.300), c(3.800, 0.420, 0.300)], [0.105, 0.075], &[c(3.790, 0.420, 0.285), c(3.850, 0.420, 0.262), c(3.905, 0.420, 0.226)]);
    fam::tank(b, c(2.920, -0.100, 0.295), [0.400, 0.070, 0.150], c(3.430, -0.700, 0.800), 50.0);
    b.bolt("fuel tank", "rear floor", c(2.850, 0.200, 0.340), 12.0);
    b.bolt("exhaust pipe", "front floor", c(1.500, 0.060, 0.290), 3.0);
    b.bolt_once("silencer", "rear rail left", c(3.700, 0.450, 0.350), 3.0);
    let (rim, _) = steel_wheel(0.2045, 0.084, 8, [0.0240, 0.0115], 5);
    let face = [[0.0, 0.066], [0.030, 0.066], [0.036, 0.062], [0.042, 0.054], [0.060, 0.058], [0.090, 0.068], [0.125, 0.072], [0.160, 0.071], [0.185, 0.074], [0.200, 0.080], [0.2075, 0.080], [0.2090, 0.074]];
    let plate = fam::wheel_cover(&face, 9, [0.122, 0.198, 0.36, 0.56]);
    let cap = turned(Vec3::X * 0.062, Vec3::X, &[[0.0, 0.029], [0.007, 0.028], [0.009, 0.0]], 40);
    fam::wheels(b, o, "rear axle", &rim, Finish::Black, &[("cover", &plate, Finish::Silver), ("cap", &cap, Finish::Silver)], [9.0, 8.0]);
    b.stage = 5;
    b.lump("spare wheel", Tyre { r: 0.300, wide: 0.150, bead: 0.2045, hub: 0.300, blocks: false }.mesh().with(&rim).turned(Quat::from_rotation_z(PI * 0.5)).map(|p| Vec3::new(p.x * 0.86, p.y * 0.8, p.z * 0.86)).moved(c(3.560, 0.0, 0.345)), Finish::Tyre, 13.0, "spare wheel");
    b.bolt("spare wheel", "boot floor", c(3.560, 0.180, 0.290), 6.0);
}

fn inside(b: &mut Bench) {
    let soft = plastic();
    let o = &SHAPE;
    b.stage = 5;
    fam::chair(b, o, &Chair { x: 2.030, y: 0.345, h: 0.560, floor: 0.262, wide: 0.250, tall: 0.560, bolster: 0.036, ribs: 0.0, cloth: Finish::Leather });
    for (i, x) in BONES.seats.into_iter().enumerate() {
        b.bolt("front seat runners ~", &format!("floor crossmember {}", i + 1), c(x, 0.300, 0.275), 12.0);
    }
    fam::rear_bench(b, o, 2.860, 0.620, [0.440, 0.420, 0.500], &[-0.27, 0.27], Finish::Leather);
    b.bolt("rear seat cushion", "rear floor", c(2.760, 0.360, 0.480), 8.0);
    b.bolt("rear seat back", "boot floor", c(3.150, 0.400, 0.600), 8.0);
    let pan = |x0: f32, x1: f32| Mesh::grid(((x1 - x0) / 0.03) as usize, 60, move |s, t| { let (x, y) = (x0 + (x1 - x0) * s, 0.690 * (t * 2.0 - 1.0)); c(x, y, fam::pan(&BONES, x, y) + 0.014) });
    b.rides("front carpet", pan(1.060, 2.410), Finish::Cloth, 14.0, "front floor");
    b.rides("rear carpet", pan(2.425, 2.850), Finish::Cloth, 7.0, "rear floor");
    b.rides("boot carpet", Mesh::grid(30, 40, |s, t| c(2.950 + 0.920 * s, 0.590 * (t * 2.0 - 1.0), 0.447)), Finish::Cloth, 5.0, "boot floor");
    b.rides("parcel shelf", Mesh::grid(16, 40, |s, t| { let (x, y) = (3.180 + 0.330 * s, t * 2.0 - 1.0); c(x, y * (0.580 - 0.06 * s), 0.905 - 0.055 * s) }).thick(0.008), Finish::Cloth, 2.0, "body side ~".replace('~', "left").as_str());
    b.rides("side casing ~", Mesh::grid(34, 24, |s, t| { let (x, z) = (2.545 + 0.560 * s, 0.480 + 0.490 * t); c(x, o.wall(x, z, 0.110), z) }), Finish::Carpet, 2.4, "body side ~");
    b.rides("sill trim ~", Mesh::grid(40, 10, |s, t| c(1.400 + 1.050 * s, 0.660 + 0.085 * t, 0.344 - 0.05 * (1.0 - t).powi(4))), Finish::Black, 0.6, "sill ~");
    let line = |k: &'static [[f32; 2]], deep: f32, w: f32| { let l = Curve::new(k); Mesh::grid(40, 6, move |s, t| { let [x, z] = l.at(l.len() * s); let (x, z) = (x + w * (t - 0.5), z - 0.3 * w * (t - 0.5)); c(x, o.wall(x, z, deep), z) }) };
    b.rides("arch trim ~", line(&[[1.420, 1.010], [1.620, 1.140], [1.860, 1.245], [2.150, 1.300], [2.480, 1.300], [2.740, 1.230]], 0.082, 0.060), Finish::Lining, 0.8, "body side ~");
    b.rides("post trim ~", line(&[[2.500, 0.980], [2.480, 1.150], [2.455, 1.270]], 0.098, 0.080), Finish::Lining, 0.4, "centre post ~");

    // dash: a shelf as deep as an arm, a round hood over one round dial, and a middle like a lozenge
    let prof = Curve::new(&[[1.180, 0.985], [1.300, 1.004], [1.450, 1.004], [1.570, 0.990], [1.625, 0.962], [1.632, 0.900], [1.600, 0.840], [1.592, 0.790], [1.606, 0.750], [1.580, 0.690], [1.510, 0.640], [1.420, 0.620]]);
    b.sheet("dash", Mesh::grid(60, 120, |s, t| {
        let [x, z] = prof.at(prof.len() * s);
        let y = 0.690 * (t * 2.0 - 1.0);
        let h = (1.0 - ((y - 0.345) / 0.135).powi(2)).max(0.0).sqrt();
        let k = ease(1.42, 1.60, x) * ease(0.90, 0.97, z);
        c(x - 0.045 * (y / 0.69).powi(4) + 0.030 * h * k, y, z + 0.052 * h * k - 0.012 * (y / 0.69).powi(4))
    }), Finish::Carpet, 3.0, 13.0, &soft);
    b.weld("dash", "scuttle box", 0.13, 0.14, 4.0);
    b.bolt("dash", "hinge post ~", c(1.400, 0.690, 0.860), 8.0);
    let on = |y: f32, z: f32, d: f32| c(1.622 + d, y, z);
    let m = on(0.345, 0.945, 0.020);
    b.rides("dial cup", turned(m + Vec3::Z * 0.012, -Vec3::Z, &[[0.0, 0.0], [0.0, 0.088], [0.016, 0.092], [0.020, 0.090]], 60), Finish::Black, 0.6, "dash");
    // one round dial for all of it: speed round the edge, engine speed and fuel inside
    let face = |u: f32, v: f32| m - Vec3::X * (u + 0.345) + Vec3::Y * (v - 0.945) - Vec3::Z * 0.0045;
    let face = Face(&face);
    b.rides("dials", turned(m - Vec3::Z * 0.0035, -Vec3::Z, &[[0.0, 0.086], [0.0006, 0.0855], [0.0008, 0.0]], 64), Finish::Dial, 0.4, "dash");
    gear::dials(b, "dash", &face, &[
        Gauge { mid: [-0.345, 0.947], r: 0.0790, sweep: ROUND, marks: 9, fine: 3, words: &["0", "20", "40", "60", "80", "100", "120", "140", "160"], red: 2.0, hand: 0.0 },
        Gauge { mid: [-0.367, 0.915], r: 0.0190, sweep: ROUND, marks: 5, fine: 0, words: &["0", "2", "4", "6", "8"], red: 0.8, hand: 0.0 },
        Gauge { mid: [-0.323, 0.915], r: 0.0190, sweep: ROUND, marks: 5, fine: 0, words: &["0", "", "", "", "1"], red: 2.0, hand: 0.65 },
    ]);
    // the middle: a tablet with a domed top, two round vents, an oval radio, three knobs
    let half = |z: f32| glide(&[[0.785, 0.104], [0.800, 0.110], [0.840, 0.117], [0.880, 0.121], [0.920, 0.120], [0.950, 0.114], [0.970, 0.101], [0.983, 0.082], [0.991, 0.052], [0.993, 0.030]], z);
    let tilt = |z: f32| 1.682 - 0.10 * (z - 0.785);
    b.rides("dash middle", Mesh::grid(60, 50, |s, t| {
        let z = 0.785 + 0.208 * s;
        let w = 2.0 * t - 1.0;
        let a = ((w.abs() - 0.86) / 0.14).max(0.0);
        c(tilt(z) - 0.042 * a * a - 0.040 * ease(0.90, 1.0, s).powi(2) - 0.020 * ease(0.04, 0.0, s), if w == 0.0 { 0.0 } else { half(z) * w }, z)
    }), Finish::Carpet, 1.6, "dash");
    let stack = |u: f32, v: f32| c(tilt(v), -u, v);
    let mid = Face(&stack);
    gear::vents(b, "dash", &mid, Finish::Black, &[[-0.064, 0.948, 0.0355, 0.0], [0.064, 0.948, 0.0355, 0.0]]);
    b.rides("radio", mid.lid([0.0, 0.888], [0.110, 0.0265], 0.0240, 0.004), Finish::Black, 1.6, "dash");
    b.rides("radio slot", mid.lid([-0.002, 0.9025], [0.050, 0.0070], 0.002, 0.0050).with(&mid.lid([-0.002, 0.8800], [0.042, 0.0048], 0.001, 0.0050)), Finish::Dial, 0.05, "dash");
    b.rides("radio display", mid.lid([-0.002, 0.8800], [0.040, 0.0038], 0.001, 0.0056), Finish::Lining, 0.05, "dash");
    let (mut keys, mut rings) = (gear::row(&mid, [-0.045, 0.8915], [0.041, 0.8915], 5, [0.0100, 0.0024], 0.0062).with(&gear::row(&mid, [-0.034, 0.8685], [0.030, 0.8685], 6, [0.0038, 0.0038], 0.0064)), Mesh::default());
    for u in [-0.0860f32, 0.0860] {
        let (p, n) = mid.spot(u, 0.8885);
        rings.add(&turned(p, n, &[[0.003, 0.0190], [0.0075, 0.0186], [0.0085, 0.0170], [0.0065, 0.0115]], 48));
        keys.add(&turned(p, n, &[[0.003, 0.0108], [0.016, 0.0100], [0.0175, 0.0085], [0.0175, 0.0]], 40));
        keys.add(&mid.lid([u * 0.59, 0.8685], [0.0110, 0.0038], 0.0035, 0.0062));
    }
    b.rides("radio rings", rings, Finish::Carpet, 0.1, "dash");
    b.rides("radio keys", keys, Finish::Dial, 0.2, "dash");
    gear::knobs(b, "dash", &mid, &[[-0.0600, 0.8260, 0.0190, PI * 1.25], [0.0, 0.8330, 0.0150, PI * 0.83], [0.0600, 0.8260, 0.0190, PI]]);
    b.rides("heater keys", mid.lid([0.0, 0.8000], [0.0225, 0.0052], 0.0030, 0.0050), Finish::Black, 0.05, "dash");
    // a plate of switches under it, the red one in the middle
    b.rides("switch plate", boxed(c(1.636, 0.0, 0.768), [0.090, 0.0165, 0.032], 0.008), Finish::Black, 0.4, "dash");
    let plate = |u: f32, v: f32| c(1.6685, -u, v);
    let plate = Face(&plate);
    b.rides("dash switches", gear::row(&plate, [-0.022, 0.768], [0.022, 0.768], 2, [0.0100, 0.0135], 0.004).with(&gear::row(&plate, [-0.053, 0.768], [0.053, 0.768], 2, [0.0060, 0.0090], 0.005)), Finish::Dial, 0.1, "dash");
    b.rides("hazard switch", plate.lid([0.0, 0.768], [0.0100, 0.0135], 0.002, 0.004), Finish::Red, 0.03, "dash");
    let ends = |u: f32, v: f32| on(-u, v, -0.018);
    for (side, u) in [("left", -0.610f32), ("right", 0.610)] {
        let [r, l, d] = gear::puff(&Face(&ends), [u, 0.900], 0.042, 6);
        b.rides(&format!("end vent ring {side}"), r, Finish::Black, 0.1, "dash");
        b.rides(&format!("end vent {side}"), l, Finish::Black, 0.2, "dash");
        b.rides(&format!("end vent throat {side}"), d, Finish::Dial, 0.05, "dash");
    }
    b.rides("glove lid", Mesh::grid(14, 24, |s, t| on(-0.560 + 0.400 * t, 0.700 + 0.110 * s, -0.004 + 0.010 * (s * PI).sin())).flipped().hem(0.003, 0.008, |_| true), Finish::Carpet, 0.9, "dash");
    b.rides("dash grab rail", Mesh::tube(&path(&[on(-0.105, 0.893, 0.020), on(-0.170, 0.894, 0.036), on(-0.350, 0.894, 0.040), on(-0.500, 0.892, 0.030), on(-0.560, 0.888, -0.012)], 0.01), 0.0165, 20), Finish::Black, 0.4, "dash");
    let v = on(0.158, 0.862, 0.030);
    b.rides("flower vase", turned(v, Vec3::new(0.0, 1.0, -0.16), &[[0.0, 0.0], [0.0, 0.007], [0.060, 0.011], [0.086, 0.013], [0.086, 0.011], [0.060, 0.009]], 28), Finish::LampGlass, 0.05, "dash");
    let head = v + Vec3::new(0.004, 0.150, -0.026);
    b.rides("flower stem", Mesh::tube(&path(&[v + Vec3::Y * 0.010, v + Vec3::new(0.002, 0.080, -0.010), head], 0.01), 0.0016, 8), Finish::Paint, 0.01, "dash");
    b.rides("flower", (0..11).fold(Mesh::default(), |g, i| { let q = Quat::from_rotation_x(-0.5) * Quat::from_rotation_z(i as f32 * TAU / 11.0); g.with(&blob(Vec3::new(0.0055, 0.0145, 0.0016)).moved(Vec3::Y * 0.0185).turned(q).moved(head)) }), Finish::White, 0.01, "dash");
    b.rides("flower eye", blob(Vec3::new(0.0072, 0.0072, 0.0040)).turned(Quat::from_rotation_x(-0.5)).moved(head - Vec3::Z * 0.001), Finish::Amber, 0.01, "dash");
    b.rides("console", gear::console(c, &[[1.590, 0.755], [1.632, 0.740], [1.650, 0.680], [1.665, 0.580], [1.690, 0.470], [1.750, 0.410], [1.900, 0.398], [2.040, 0.402], [2.140, 0.452], [2.220, 0.470], [2.330, 0.468], [2.350, 0.440]], [0.092, 0.092], 0.130), Finish::Carpet, 3.0, "front floor");
    let k = c(1.760, 0.0, 0.400);
    b.rides("gear lever", rod(k, k + Vec3::new(0.0, 0.165, -0.030), 0.0065).with(&blob(Vec3::splat(0.024)).moved(k + Vec3::new(0.0, 0.182, -0.033))), Finish::Black, 0.6, "front floor");
    b.rides("gear gaiter", turned(k - Vec3::Y * 0.004, Vec3::new(0.0, 1.0, -0.15), &[[0.0, 0.052], [0.018, 0.045], [0.034, 0.036], [0.044, 0.038], [0.062, 0.024], [0.080, 0.010]], 24), Finish::Rubber, 0.2, "front floor");
    b.rides("hand brake", Mesh::tube(&path(&[c(2.240, 0.040, 0.470), c(2.120, 0.040, 0.520), c(1.970, 0.040, 0.530)], 0.02), 0.013, 14), Finish::Black, 0.9, "front floor");
    fam::kick_trim(b, &SHAPE, &BONES);
    gear::steer(b, &gear::Helm {
        mid: c(1.755, 0.345, 0.865),
        axis: Vec3::new(0.0, 0.42, -0.91),
        wheel: Wheel { r: 0.187, grip: [0.0150, 0.0158], pad: &[[0.0, 0.070], [0.035, 0.064], [0.060, 0.043], [0.071, 0.010], [0.067, -0.026], [0.048, -0.053], [0.024, -0.067], [0.0, -0.070]], swell: 0.020, spokes: &[([0.055, 0.012], [0.187, 0.026], [0.023, 0.033]), ([0.038, -0.050], [0.108, -0.154], [0.019, 0.030])] },
        flat: 0.187,
        skins: [Finish::Black, Finish::Black],
        foot: c(1.420, 0.345, 0.690),
        toe: c(1.110, 0.320, 0.330),
    }, |_, _| ());
    b.bolt_once("steering column", "dash", c(1.560, 0.345, 0.740), 7.0);
    b.bolt_once("steering column", "bulkhead", c(1.110, 0.320, 0.380), 5.0);
    fam::pedals(b, "bulkhead", c(1.330, 0.330, 0.400), true);
    b.lump("heater box", boxed(c(1.310, -0.100, 0.760), [0.310, 0.120, 0.085], 0.03).with(&turned(c(1.310, -0.460, 0.760), Vec3::X, &[[0.0, 0.0], [0.0, 0.080], [0.14, 0.080], [0.14, 0.0]], 36)), Finish::Black, 10.0, "heater box");
    b.bolt("heater box", "bulkhead", c(1.200, 0.180, 0.760), 5.0);
    b.rides("cabin mirror", boxed(c(1.720, 0.0, 1.270), [0.110, 0.030, 0.012], 0.010).with(&rod(c(1.712, 0.0, 1.285), c(1.680, 0.0, 1.330), 0.006)), Finish::Black, 0.4, "roof");
    b.rides("sun visors", [-0.29f32, 0.29].iter().fold(Mesh::default(), |g, y| g.with(&boxed(Vec3::ZERO, [0.165, 0.070, 0.009], 0.008).turned(Quat::from_rotation_x(-1.10)).moved(c(1.830, *y, 1.345)))), Finish::Lining, 0.8, "roof");
    b.rides("roof lamp", boxed(c(2.000, 0.0, 1.412), [0.055, 0.010, 0.036], 0.008), Finish::LampGlass, 0.2, "roof");
    let sh = |x: f32, z: f32, d: f32| c(x, o.wall(x, z, d), z);
    fam::belt(b, "front belt ~", "centre post ~", &[sh(2.480, 1.120, 0.115), sh(2.490, 0.800, 0.150), sh(2.500, 0.360, 0.140)]);
    fam::belt(b, "rear belt ~", "body side ~", &[sh(3.040, 1.040, 0.120), sh(3.020, 0.900, 0.200), sh(2.960, 0.640, 0.240)]);
    // the wipers lie on the foot of the screen
    let on = |x: f32, y: f32, out: f32| o.top(x, y, out);
    b.stage = 9;
    fam::wipers(b, "cowl louvre", &[
        [on(0.925, 0.440, 0.008), on(0.985, 0.130, 0.020), on(0.965, 0.390, 0.010), on(0.985, -0.130, 0.010)],
        [on(0.875, -0.080, 0.008), on(0.985, -0.360, 0.020), on(0.955, -0.150, 0.010), on(1.045, -0.600, 0.010)],
    ]);
}

fn joints(b: &mut Bench) {
    fam::seams(b);
    for (x, y, reach, kn) in [
        ("windscreen", "roof", 0.06, 2.5), ("windscreen", "body side ~", 0.06, 2.5), ("cowl louvre", "scuttle box", 0.14, 1.0), ("tail panel", "tail wall", 0.14, 7.0),
    ] {
        b.weld(x, y, reach, 0.05, kn);
    }
    b.bolt("front wing ~", "hinge post ~", c(1.330, 0.780, 0.450), 6.0);
    b.bolt("front wing ~", "upper rail ~", c(0.600, 0.680, 0.780), 6.0);
    b.bolt("tailgate frame", "rear header", c(2.830, 0.350, 1.370), 9.0);
    b.bolt_once("tailgate frame", "tail wall", c(3.800, 0.0, 0.690), 7.0);
    for d in [-0.02f32, 0.02] {
        b.bolt("hood frame", "upper rail ~", c(1.060, 0.590 + d, 0.870), 9.0);
    }
    b.bolt_once("hood frame", "radiator support", c(0.200, 0.01, 0.690), 7.0);
    b.bolt("radiator", "radiator support", c(0.310, 0.320, 0.620), 4.0);
    b.bolt("radiator", "radiator support", c(0.310, 0.320, 0.330), 4.0);
    b.bolt_once("battery tray", "apron left", c(0.530, 0.500, 0.530), 5.0);
    b.bolt_once("battery tray", "front rail left", c(0.530, 0.470, 0.510), 5.0);
    b.bolt_once("air box", "apron right", c(0.560, -0.520, 0.640), 3.0);
    b.bolt_once("washer tank", "radiator support", c(0.330, -0.550, 0.450), 2.0);
    b.bolt_once("coolant bottle", "apron left", c(0.860, 0.560, 0.750), 2.0);
    b.bolt_once("fuse box", "apron left", c(0.480, 0.560, 0.660), 2.0);
    for y in [0.280, 0.440] {
        b.bolt_once("brake booster", "bulkhead", c(1.050, y, 0.760), 9.0);
    }
}

fn make() -> (Vec<Piece>, Vec<Fix>) {
    let mut b = Bench::default();
    fam::shell(&mut b, &SHAPE, &BONES);
    works(&mut b);
    inside(&mut b);
    panels(&mut b);
    joints(&mut b);
    b.done()
}
