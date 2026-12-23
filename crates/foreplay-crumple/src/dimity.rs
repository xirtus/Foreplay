// SPDX-License-Identifier: MPL-2.0
//! Dimity: a round little coupe drawn with three circles, one for the roof and one over each pair
//! of wheels. Four cylinders lie across its nose, there is a flower in a vase on the dash, and one
//! big dial behind the steering wheel.

use crate::family::{self as fam, Bay, Body, Chair, Four, Frame, Helm, Leaf, fold, mild, plastic, poly, smooth_min, square};
use crate::kit::{Bench, Car, Drives, Finish, Piece, Trim, Tyre, blob, boxed, ellipse, rod, turned};
use crate::rig::Fix;
use crate::shape::{Curve, Mesh, ease, path};
use crate::works::{Hull, bead, glide, smooth_max, steel_wheel};
use bevy_math::{Quat, Vec2, Vec3};
use std::f32::consts::{PI, TAU};

pub const CAR: Car = Car {
    name: "dimity",
    trim: Trim { paint: [0.300, 0.430, 0.235], second: [0.028, 0.028, 0.030], metal: 0.35, seats: [0.125, 0.123, 0.120], carpet: [0.070, 0.070, 0.074] },
    weighs: 1270.0,
    drives: Drives { low: true, top_speed: 51.0, to_sixty: 10.6, grip: 0.91, front_drive: 1.0, redline_rpm: 6300.0, drag_area: 0.83, spring: 29_000.0 },
    make,
};

const AXLE: f32 = 0.795;
const REAR: f32 = 3.307;
const SHAPE: Body = Body {
    hull: Hull { skin: body, nose: 0.0 - AXLE, tail: 4.090 - AXLE, wide: 0.862, low: 0.215, high: 1.050 },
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
    glide(&[[0.05, 0.560], [0.12, 0.655], [0.20, 0.735], [0.35, 0.820], [0.55, 0.892], [0.80, 0.955], [1.02, 1.002], [1.14, 1.045], [1.30, 1.142], [1.50, 1.258], [1.70, 1.357], [1.90, 1.432], [2.10, 1.478], [2.30, 1.496], [2.50, 1.486], [2.75, 1.436], [3.00, 1.346], [3.25, 1.222], [3.50, 1.062], [3.70, 0.905], [3.84, 0.770], [3.94, 0.640], [4.00, 0.520]], x)
}

fn cabin(p: Vec3) -> f32 {
    let q = r(p);
    let slope = (arc(q.x + 0.02) - arc(q.x - 0.02)) / 0.04;
    let up = (q.z - arc(q.x) + 0.050 * (q.y / 0.70).powi(2)) / (1.0 + slope * slope).sqrt();
    let wide = glide(&[[0.05, 0.470], [0.25, 0.540], [0.60, 0.640], [1.00, 0.735], [1.30, 0.782], [1.70, 0.800], [2.40, 0.802], [2.90, 0.780], [3.30, 0.715], [3.70, 0.610], [4.00, 0.520]], q.x);
    let lean = glide(&[[0.20, -0.012], [0.45, 0.006], [0.70, 0.006], [0.95, -0.016], [1.05, -0.040], [1.20, -0.103], [1.35, -0.185], [1.50, -0.290]], q.z);
    smooth_max(up, (q.y - wide - lean) * 0.94, 0.150).max(0.060 - q.x).max(q.x - 4.010)
}

/// The circle over a pair of wheels.
fn wing(p: Vec3, rear: bool) -> f32 {
    let q = r(p);
    let (x, fore, aft, top, out) = if rear { (REAR, 0.545, 0.770, 0.545, 0.862) } else { (AXLE, 0.745, 0.535, 0.525, 0.862) };
    let d = q.x - x;
    let e = Vec2::new(d / if d < 0.0 { fore } else { aft }, (q.z - 0.345) / top);
    let disc = (e.length() - 1.0) * 0.50;
    let plan = if rear { 0.150 * ease(3.45, 4.10, q.x).powf(1.4) } else { 0.175 * ease(0.62, 0.0, q.x).powf(1.4) };
    let side = q.y - out + plan + 0.020 * (d.abs() / 0.55).min(1.4).powi(2);
    smooth_max(disc, side, 0.205)
}

/// The bumpers, rounded in plan and in one piece with the wings.
fn chin(p: Vec3) -> f32 {
    let q = r(p);
    let y = (q.y / 0.80).powf(2.5);
    let front = glide(&[[0.20, 0.090], [0.28, 0.035], [0.40, 0.004], [0.50, 0.010], [0.60, 0.050], [0.70, 0.125]], q.z) + 0.310 * y - q.x;
    let back = q.x - glide(&[[0.20, 3.985], [0.28, 4.050], [0.40, 4.088], [0.50, 4.082], [0.60, 4.045], [0.70, 3.985]], q.z) + 0.290 * y;
    let ends = if q.x < 2.0 { front.max(q.x - 0.70) } else { back.max(3.40 - q.x) };
    smooth_max(smooth_max(ends, q.y - 0.836, 0.10), q.z - 0.640, 0.110)
}

fn body(p: Vec3) -> f32 {
    let rear = -p.z > 1.3;
    let round = smooth_min(wing(p, rear), chin(p), 0.090);
    smooth_min(cabin(p), round, 0.016).max(0.205 - p.y)
}

/// Positive on the body proper, negative on the wings: its zero is the crease between them.
fn crease(p: Vec3) -> f32 {
    smooth_min(wing(p, -p.z > 1.3), chin(p), 0.090) - cabin(p)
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

fn hood(p: Vec3) -> f32 {
    let q = r(p);
    if q.x > 1.35 { return 1.0; }
    let back = q.x - 1.090 - 0.075 * (q.y / 0.68).powi(3);
    smooth_max(smooth_max(-crease(p), back, 0.012), 0.668 - q.z, 0.060)
}

fn screen(p: Vec3) -> f32 {
    let q = r(p);
    if !(1.0..1.95).contains(&q.x) || q.z < 0.98 { return 1.0; }
    poly(Vec2::new(q.y, q.x), &[[-0.3, 1.128], [0.32, 1.146], [0.560, 1.196], [0.668, 1.262], [0.570, 1.700], [0.520, 1.748], [0.30, 1.726], [-0.3, 1.712]], 0.018)
}

fn door(p: Vec3) -> f32 {
    let q = r(p);
    if q.y < 0.42 { return 1.0; }
    // its upper edge is the roof's own circle, a hand lower
    let over = q.z - (arc(q.x) - 0.092 - 0.010 * ((q.x - 2.1) / 0.6).powi(2));
    smooth_max(square(Vec2::new(q.x, q.z), [1.305, 0.3185], [2.462, 1.60], 0.030), over * 0.86, 0.020)
}

fn arch_of_glass(q: Vec3) -> f32 {
    if q.y < 0.40 || q.z < 0.90 { return 1.0; }
    smooth_max(0.990 - q.z, (q.z - (arc(q.x) - 0.150 - 0.020 * ((q.x - 2.1) / 0.6).powi(2))) * 0.84, 0.012)
}

fn window(p: Vec3) -> f32 {
    let q = r(p);
    arch_of_glass(q).max(q.x - 2.405).max(1.405 - q.x)
}

fn quarter(p: Vec3) -> f32 {
    let q = r(p);
    arch_of_glass(q).max(2.505 - q.x)
}

fn hatch(p: Vec3) -> f32 {
    let q = r(p);
    if q.x < 2.70 { return 1.0; }
    let half = glide(&[[2.76, 0.468], [3.00, 0.560], [3.25, 0.622], [3.50, 0.655], [3.70, 0.640], [4.10, 0.60]], q.x);
    smooth_max(smooth_max(smooth_max(-crease(p), q.y - half, 0.010), 2.802 + 0.020 * (q.y / 0.5).powi(2) - q.x, 0.030), 0.655 - q.z, 0.070)
}

fn back_glass(p: Vec3) -> f32 {
    let q = r(p);
    if q.x < 2.70 { return 1.0; }
    let half = glide(&[[2.86, 0.440], [3.10, 0.535], [3.30, 0.585], [3.52, 0.612]], q.x);
    smooth_max((q.y - half).max(2.862 - q.x), q.x - 3.470 - 0.020 * (q.y / 0.6).powi(2), 0.040)
}

fn lamp_at(rear: bool) -> Vec3 {
    if rear { SHAPE.tail(0.618, 0.712, 0.0) } else { SHAPE.nose(0.592, 0.672, 0.0) }
}

fn headlamp(p: Vec3) -> f32 {
    if p.z < 0.0 { 1.0 } else { let d = (Vec3::new(p.x.abs(), p.y, p.z) - LAMPS[0]) * Vec3::new(1.0, 1.0, 0.90); d.length() - 0.112 }
}

fn tail_lamp(p: Vec3) -> f32 {
    if p.z > -2.6 { 1.0 } else { (Vec3::new(p.x.abs(), p.y, p.z) - LAMPS[1]).length() - 0.098 }
}

static LAMPS: std::sync::LazyLock<[Vec3; 2]> = std::sync::LazyLock::new(|| [lamp_at(false), lamp_at(true)]);

/// The bumper covers' upper edges.
fn cover(p: Vec3) -> f32 {
    let q = r(p);
    if q.x < 2.0 { (q.z - 0.588).min((q.z - 0.74).max(q.y - 0.475)).max(q.x - AXLE) } else { (q.z - 0.606).max(REAR - q.x) }
}

fn mouth(p: Vec3) -> f32 {
    let q = r(p);
    if q.x > 0.4 { 1.0 } else { square(Vec2::new(q.y, q.z), [-0.520, 0.262], [0.520, 0.375], 0.030) }
}

fn plate_bay(p: Vec3) -> f32 {
    let q = r(p);
    if q.x < 3.6 { 1.0 } else { square(Vec2::new(q.y, q.z), [-0.300, 0.420], [0.300, 0.545], 0.018) }
}

fn press(p: Vec3) -> f32 {
    let lip = 0.0055 * ease(0.026, 0.010, arch(p));
    lip - 0.016 * ease(0.006, -0.014, plate_bay(p))
}

const BONES: Frame = Frame {
    rail: [0.130, 0.470, 0.440],
    box_: [0.044, 0.068, 3.7],
    fire: 1.000,
    cowl: [1.130, 0.965],
    floor: 0.235,
    sill: [1.330, 2.840, 0.735, 0.272],
    kick: 2.860,
    bed: 0.430,
    end: 3.890,
    well: [3.560, 0.290, 0.150],
    tunnel: [0.120, 0.120, 0.0],
    seats: [1.840, 2.240],
    tower: [0.810, 0.545, 0.800],
    brace: [0.285, 0.300, 0.665, 0.560],
    hinge: &[[1.370, 0.290], [1.360, 0.620], [1.330, 0.900]],
    centre: &[[2.510, 0.290], [2.505, 0.620], [2.485, 0.950], [2.455, 1.260]],
    back: &[[2.860, 0.420], [2.960, 0.640], [3.060, 0.920], [2.960, 1.080], [2.800, 1.210]],
    pillar: &[[1.280, 0.900], [1.420, 1.030], [1.620, 1.160], [1.780, 1.235]],
    gutter: &[[1.760, 1.225], [2.050, 1.300], [2.400, 1.315], [2.650, 1.275], [2.820, 1.205]],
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
    let ends = skin.keep(|p| cover(p) + GAP).drop(|p| hood(p) - GAP);
    let front = ends.keep(|p| r(p).x - 2.0);
    b.sheet("front bumper cover", fold(front.drop(mouth), 0.003, 0.014).both(), Finish::Paint, 3.0, 4.8, &soft);
    let back = ends.keep(|p| 2.0 - r(p).x);
    b.sheet("rear bumper cover", fold(back, 0.003, 0.014).both(), Finish::Paint, 3.0, 5.2, &soft);

    // wings, bolted on
    let rest = skin.drop(|p| cover(p) - GAP).drop(|p| hood(p) - GAP).drop(|p| door(p) - GAP).drop(|p| hatch(p) - GAP).drop(screen).drop(quarter);
    b.stage = 7;
    let wings = rest.keep(crease).keep(|p| r(p).x - 1.50).drop(headlamp);
    b.sheet("front wing ~", fold(wings, 0.002, 0.012), Finish::Paint, 0.9, 3.6, &mild);
    b.stage = 2;
    let cowl = |p: Vec3| { let q = r(p); (q.x - 1.30).max(q.y - 0.640).max(1.02 - q.x) };
    let shell = rest.drop(|p| crease(p).max(r(p).x - 1.50) - GAP).drop(cowl).drop(tail_lamp);
    let top = |p: Vec3| { let q = r(p); (q.y - 0.500).max(1.200 - q.z).max(1.66 - q.x) };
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
    fam::door(b, o, Leaf { name: "door", skin: leaf.drop(window), glass: skin.keep(window), x: [1.345, 2.430], z: [0.345, 0.972], kg: [15.5, 4.6], hinge: "hinge post ~", latch: "centre post ~", backward: false, casing: Finish::Carpet, pane: Finish::Pane, winder: false });
    b.rides("door post cover ~", leaf.keep(|p| (r(p).x - 2.461).max(2.398 - r(p).x).max(arch_of_glass(r(p)) - 0.004)).offset(0.0015), Finish::Black, 0.2, "door ~");
    b.rides("quarter post cover ~", side_strip(&skin), Finish::Black, 0.2, "body side ~");
    fam::pull(b, o, "door", 2.300, 0.845, Finish::Paint);
    b.rides("door top ~", Mesh::grid(50, 8, |s, t| { let (x, z) = (1.370 + 1.040 * s, 0.905 + 0.066 * t); c(x, o.wall(x, z, 0.0665 + 0.004 * (t * PI).sin()), z) }), Finish::Paint, 0.5, "door casing ~");
    let m = o.side(1.560, 1.075, 0.130);
    fam::mirror(b, "door ~", m, o.side(1.490, 1.010, -0.004), Vec3::new(0.100, 0.064, 0.080), 0.72, Finish::Paint);

    // hatch
    b.stage = 8;
    let lid = skin.keep(|p| hatch(p) + GAP);
    fam::lid(b, "tailgate", lid.drop(back_glass), |p| hatch(p).max(-back_glass(p)), |_| 1.0, [7.5, 5.0]);
    fam::glaze(b, "rear window", lid.keep(back_glass).both(), "tailgate", 3.5, 7.5, 0.0060, false);
    b.weld("rear window", "tailgate", 0.035, 0.05, 2.0);
    ends_of_it(b, &skin, &front);
}

fn side_strip(skin: &Mesh) -> Mesh {
    skin.keep(|p| { let q = r(p); (q.x - 2.512).max(2.465 - q.x).max(arch_of_glass(q) - 0.004) }).offset(0.0015)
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
    b.rides("tail lamp shell ~", lens.map(|p| p + Vec3::new(-0.25, 0.0, 0.95) * 0.026), Finish::Steel, 0.3, "tail lamp ~");
    b.weld("tail lamp ~", "body side ~", 0.035, 0.06, 1.5);

    // the mouth: mesh, one bar through it, and a ring at each end
    b.stage = 10;
    let on = "front bumper cover";
    b.rides("mouth backing", front.keep(|p| mouth(p) - 0.004).map(|p| p - Vec3::Z * 0.045).both(), Finish::Black, 0.4, on);
    let run = |z: f32, w: f32, out: f32| (0..=40).map(|i| o.nose(w * (i as f32 / 20.0 - 1.0), z, out)).collect::<Vec<_>>();
    b.rides("mouth bar", Mesh::sweep(&run(0.3185, 0.505, -0.018), &ellipse(0.012, 0.0085, 14), true, false, |_| Vec3::Y, |_| 1.0), Finish::Paint, 0.5, on);
    let mesh = (0..4).fold(Mesh::default(), |g, i| g.with(&Mesh::tube(&run([0.278, 0.296, 0.340, 0.358][i], 0.500, -0.032), 0.0022, 6))).with(&(-19..=19).fold(Mesh::default(), |g, i| { let y = 0.026 * i as f32; g.with(&Mesh::tube(&[o.nose(y, 0.266, -0.033), o.nose(y, 0.371, -0.033)], 0.0020, 6)) }));
    b.rides("mouth mesh", mesh, Finish::Black, 0.4, on);
    let ring = o.nose(0.430, 0.3185, -0.022);
    b.rides("mouth ring ~", turned(ring, Vec3::Z, &[[-0.020, 0.040], [0.016, 0.044], [0.026, 0.041], [0.028, 0.036], [0.022, 0.033], [-0.020, 0.032]], 44), Finish::Paint, 0.2, on);
    b.rides("fog lamp ~", turned(ring, Vec3::Z, &[[-0.022, 0.0], [-0.016, 0.018], [-0.002, 0.031], [0.004, 0.032]], 36).flipped(), Finish::Mirror, 0.2, on);
    b.rides("fog lamp glass ~", turned(ring, Vec3::Z, &[[0.004, 0.033], [0.010, 0.026], [0.013, 0.0]], 36), Finish::LampGlass, 0.1, on);
    let oval = |mid: [f32; 2], half: [f32; 2], out: f32, from: f32, to: f32| Mesh::grid(24, 20, move |s, t| {
        let u = from + (to - from) * s;
        let h = (1.0 - u.abs().powf(3.4)).max(0.0).powf(1.0 / 3.4);
        let v = (t * 2.0 - 1.0) * h;
        o.nose(mid[0] + half[0] * u, mid[1] + half[1] * v, out * (1.0 - (u * u + v * v).min(1.0).powi(3)))
    }).flipped();
    b.rides("turn lamp ~", oval([0.640, 0.468], [0.084, 0.027], 0.0065, 0.10, 1.0), Finish::AmberLens, 0.1, on);
    b.rides("parking lamp ~", oval([0.640, 0.468], [0.084, 0.027], 0.0065, -1.0, 0.10), Finish::LampGlass, 0.1, on);
    b.rides("turn lamp back ~", oval([0.640, 0.468], [0.086, 0.029], 0.0020, -1.0, 1.0), Finish::Steel, 0.05, on);
    b.rides("front plate", boxed(o.nose(0.0, 0.455, 0.010), [0.152, 0.076, 0.0012], 0.001), Finish::White, 0.2, on);
    b.rides("front plate holder", boxed(o.nose(0.0, 0.455, 0.004), [0.160, 0.084, 0.005], 0.003), Finish::Black, 0.2, on);
    b.stage = 8;
    fam::bumper(b, o, "front", [[0.078, 0.0], [0.118, 0.34], [0.200, 0.55]], 0.440, [0.024, 0.050], 1.7, -0.044, "front rail ~", [0.150, 0.470]);
    b.weld(on, "front wing ~", 0.05, 0.08, 0.8);
    b.weld(on, "wheel arch liner ~", 0.07, 0.10, 0.5);
    b.bolt(on, "radiator support", c(0.110, 0.300, 0.585), 2.0);

    let on = "rear bumper cover";
    fam::bumper(b, o, "rear", [[4.010, 0.0], [3.990, 0.32], [3.935, 0.55]], 0.450, [0.022, 0.046], 1.5, 0.0, "tail wall", [3.930, 0.440]);
    b.weld(on, "rear bumper beam", 0.13, 0.16, 1.0);
    b.weld(on, "body side ~", 0.05, 0.08, 0.8);
    b.weld(on, "tail panel", 0.05, 0.08, 0.8);
    b.stage = 10;
    b.rides("rear plate", boxed(o.tail(0.0, 0.482, -0.010), [0.152, 0.055, 0.0012], 0.001), Finish::White, 0.2, on);
    b.rides("plate lamps", boxed(o.tail(0.215, 0.500, -0.014), [0.012, 0.022, 0.005], 0.004).with(&boxed(o.tail(-0.215, 0.500, -0.014), [0.012, 0.022, 0.005], 0.004)), Finish::LampGlass, 0.1, on);
    let spot = |y: f32| turned(o.tail(y, 0.3185, -0.006), Vec3::new(y.signum() * 0.35, 0.0, -0.94), &[[0.0, 0.037], [0.010, 0.036], [0.015, 0.026], [0.017, 0.0]], 36);
    b.rides("rear fog lamp", spot(0.590), Finish::RedLens, 0.1, on);
    b.rides("reversing lamp", spot(-0.590), Finish::LampGlass, 0.1, on);
    b.stage = 9;
    let brake = (0..=16).map(|i| { let y = 0.115 * (i as f32 / 8.0 - 1.0); o.top(3.525, y, 0.002) }).collect::<Vec<_>>();
    b.rides("third brake lamp", bead(&brake, 0.009, 0.007, false), Finish::RedLens, 0.1, "tailgate");
    // the filler sits on top of the right wing
    b.rides("fuel door", Mesh::grid(16, 40, |s, t| { let w = Vec2::from_angle(t * TAU) * s; o.top(3.430 + 0.076 * w.x, -0.725 + 0.066 * w.y, 0.0015 + 0.0015 * (1.0 - s.powi(8))) }).flipped(), Finish::Paint, 0.2, "body side right");
    let foot = o.top(2.640, 0.0, 0.004);
    b.rides("aerial", rod(foot, foot + Vec3::new(0.0, 0.230, -0.330), 0.0024).with(&blob(Vec3::new(0.013, 0.012, 0.028)).moved(foot)), Finish::Black, 0.1, "roof");
    b.rides("sill strip ~", Mesh::grid(60, 8, |s, t| { let x = 1.340 + 1.440 * s; let z = 0.255 + 0.044 * t; o.side(x, z, 0.002 + 0.007 * (t * PI).sin()) }).hem(0.002, 0.003, |_| true), Finish::Second, 0.5, "body side ~");
    let mark = o.side(1.245, 0.905, 0.003);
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
    fam::exhaust(b, &[ENGINE.p(-0.150, -0.060, -0.030), c(1.040, 0.0, 0.215), c(1.260, 0.0, 0.240), c(2.500, 0.0, 0.236), c(2.850, 0.020, 0.250), c(3.150, 0.120, 0.330), c(3.550, 0.300, 0.300)], 0.024, Some([c(1.350, 0.0, 0.245), c(1.640, 0.0, 0.245)]), [c(3.600, 0.420, 0.300), c(3.900, 0.420, 0.300)], [0.105, 0.075], &[c(3.880, 0.420, 0.290), c(3.970, 0.420, 0.270), c(4.040, 0.420, 0.258)]);
    fam::tank(b, c(2.920, -0.100, 0.295), [0.400, 0.070, 0.150], c(3.430, -0.700, 0.800), 50.0);
    b.bolt("fuel tank", "rear floor", c(2.850, 0.200, 0.340), 12.0);
    b.bolt("exhaust pipe", "front floor", c(1.500, 0.060, 0.290), 3.0);
    b.bolt_once("silencer", "rear rail left", c(3.700, 0.450, 0.350), 3.0);
    let (rim, _) = steel_wheel(0.2045, 0.084, 8, [0.0240, 0.0115], 5);
    let face = [[0.0, 0.066], [0.030, 0.066], [0.036, 0.062], [0.042, 0.054], [0.060, 0.058], [0.090, 0.068], [0.125, 0.072], [0.160, 0.071], [0.185, 0.074], [0.200, 0.080], [0.2075, 0.080], [0.2090, 0.074]];
    let plate = fam::wheel_cover(&face, 9, [0.108, 0.190, 0.40, 0.46]);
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
    b.rides("parcel shelf", Mesh::grid(16, 40, |s, t| { let (x, y) = (3.200 + 0.440 * s, t * 2.0 - 1.0); c(x, y * (0.600 - 0.05 * s), 0.915 - 0.10 * s) }).thick(0.008), Finish::Cloth, 2.0, "body side ~".replace('~', "left").as_str());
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
    fam::dials(b, "dash", m - Vec3::Z * 0.0025, Quat::IDENTITY, &[[0.0, 0.0, 0.080], [0.036, -0.030, 0.019], [-0.036, -0.030, 0.019]]);
    b.rides("dial glow", turned(m - Vec3::Z * 0.0045, -Vec3::Z, &[[0.0, 0.0560], [0.0004, 0.0575], [0.0004, 0.0590], [0.0, 0.0600]], 60), Finish::Dial, 0.05, "dash");
    b.rides("dash middle", Mesh::grid(30, 26, |s, t| { let (u, v) = (s * 2.0 - 1.0, t * 2.0 - 1.0); let w = 0.112 - 0.020 * u; on(w * v, 0.815 - 0.135 * u, 0.026 - 0.018 * v.abs().powi(6) - 0.018 * u.abs().powi(10)) }), Finish::Silver, 1.4, "dash");
    b.rides("radio", boxed(on(0.0, 0.860, 0.028), [0.090, 0.050, 0.008], 0.005), Finish::Black, 1.6, "dash");
    b.rides("radio display", boxed(on(0.0, 0.886, 0.0365), [0.050, 0.010, 0.001], 0.0008), Finish::Dial, 0.05, "dash");
    b.rides("radio keys", (0..8).fold(Mesh::default(), |g, i| g.with(&boxed(on(-0.049 + 0.014 * i as f32, 0.852, 0.037), [0.0055, 0.006, 0.0025], 0.002))).with(&[-0.075f32, 0.075].iter().fold(Mesh::default(), |g, y| g.with(&turned(on(*y, 0.875, 0.034), -Vec3::Z, &[[0.0, 0.011], [0.011, 0.010], [0.013, 0.0]], 24)))), Finish::Steel, 0.2, "dash");
    b.rides("heater knobs", [-0.064f32, 0.0, 0.064].iter().fold(Mesh::default(), |g, y| g.with(&turned(on(*y, 0.750, 0.018), -Vec3::Z, &[[0.0, 0.025], [0.008, 0.024], [0.010, 0.017], [0.024, 0.015], [0.026, 0.0]], 32))), Finish::Black, 0.4, "dash");
    // round vents, two in the middle and one at each end
    let puff = |y: f32, z: f32, d: f32| { let m = on(y, z, d); turned(m, -Vec3::Z, &[[-0.012, 0.0], [-0.012, 0.038], [0.004, 0.042], [0.009, 0.040], [0.010, 0.036], [0.000, 0.034]], 44).with(&(0..4).fold(Mesh::default(), |g, i| { let h = -0.024 + 0.016 * i as f32; let w = (0.034f32.powi(2) - h * h).sqrt(); g.with(&boxed(m + Vec3::new(0.0, h, -0.001), [w, 0.0014, 0.006], 0.001)) })) };
    b.rides("vents", puff(0.610, 0.900, -0.018).with(&puff(-0.610, 0.900, -0.018)).with(&puff(0.062, 0.952, 0.010)).with(&puff(-0.062, 0.952, 0.010)), Finish::Black, 0.9, "dash");
    b.rides("glove lid", Mesh::grid(14, 24, |s, t| on(-0.560 + 0.400 * t, 0.700 + 0.110 * s, -0.004 + 0.010 * (s * PI).sin())).flipped().hem(0.003, 0.008, |_| true), Finish::Carpet, 0.9, "dash");
    b.rides("dash grab rail", Mesh::tube(&path(&[on(-0.500, 0.862, -0.010), on(-0.480, 0.868, 0.038), on(-0.220, 0.868, 0.038), on(-0.200, 0.862, -0.010)], 0.01), 0.010, 14), Finish::Black, 0.4, "dash");
    let v = on(0.140, 0.880, 0.035);
    b.rides("flower vase", turned(v, Vec3::new(0.0, 1.0, -0.16), &[[0.0, 0.0], [0.0, 0.007], [0.060, 0.011], [0.086, 0.013], [0.086, 0.011], [0.060, 0.009]], 28), Finish::LampGlass, 0.05, "dash");
    let head = v + Vec3::new(0.004, 0.150, -0.026);
    b.rides("flower stem", Mesh::tube(&path(&[v + Vec3::Y * 0.010, v + Vec3::new(0.002, 0.080, -0.010), head], 0.01), 0.0016, 8), Finish::Paint, 0.01, "dash");
    b.rides("flower", (0..11).fold(Mesh::default(), |g, i| { let q = Quat::from_rotation_x(-0.5) * Quat::from_rotation_z(i as f32 * TAU / 11.0); g.with(&blob(Vec3::new(0.0055, 0.0145, 0.0016)).moved(Vec3::Y * 0.0185).turned(q).moved(head)) }), Finish::White, 0.01, "dash");
    b.rides("flower eye", blob(Vec3::new(0.0072, 0.0072, 0.0040)).turned(Quat::from_rotation_x(-0.5)).moved(head - Vec3::Z * 0.001), Finish::Amber, 0.01, "dash");
    b.rides("console", Mesh::grid(50, 26, |s, t| { let w = t * 2.0 - 1.0; c(1.560 + 0.780 * s, 0.092 * w, 0.400 + 0.060 * ease(0.62, 0.80, s) + 0.05 * ease(0.12, 0.0, s) - 0.090 * ease(0.86, 1.0, w.abs())) }), Finish::Carpet, 2.5, "front floor");
    let k = c(1.760, 0.0, 0.400);
    b.rides("gear lever", rod(k, k + Vec3::new(0.0, 0.165, -0.030), 0.0065).with(&blob(Vec3::splat(0.024)).moved(k + Vec3::new(0.0, 0.182, -0.033))), Finish::Black, 0.6, "front floor");
    b.rides("gear gaiter", turned(k - Vec3::Y * 0.004, Vec3::new(0.0, 1.0, -0.15), &[[0.0, 0.052], [0.018, 0.045], [0.034, 0.036], [0.044, 0.038], [0.062, 0.024], [0.080, 0.010]], 24), Finish::Rubber, 0.2, "front floor");
    b.rides("hand brake", Mesh::tube(&path(&[c(2.240, 0.040, 0.470), c(2.120, 0.040, 0.520), c(1.970, 0.040, 0.530)], 0.02), 0.013, 14), Finish::Black, 0.9, "front floor");
    fam::helm(b, &Helm { mid: c(1.755, 0.345, 0.865), axis: Vec3::new(0.0, 0.42, -0.91), r: 0.187, spokes: &[0.18, PI - 0.18, -1.0, PI + 1.0], pad: [0.080, 0.066], foot: c(1.420, 0.345, 0.690), toe: c(1.110, 0.320, 0.330) });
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
        [on(1.120, 0.440, 0.008), on(1.215, 0.130, 0.020), on(1.182, 0.390, 0.010), on(1.215, -0.130, 0.010)],
        [on(1.115, -0.080, 0.008), on(1.210, -0.360, 0.020), on(1.185, -0.150, 0.010), on(1.262, -0.600, 0.010)],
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
    b.bolt_once("tailgate frame", "tail wall", c(3.930, 0.0, 0.680), 7.0);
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
