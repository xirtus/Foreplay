// SPDX-License-Identifier: MPL-2.0
//! Seersucker: the round coupe's grandchild with its roof taken off. Longer, wider and flatter, the
//! screen stands steeper, a folded cloth top rides on its shoulders behind the back seat, and
//! under the skin the sills are doubled to make up for the missing roof.

use crate::family::{self as fam, Bay, Body, Chair, Four, Frame, Helm, Leaf, fold, hot, mild, plastic, poly, smooth_min, square};
use crate::kit::{Bench, Car, Drives, Finish, Piece, Trim, Tyre, blob, boxed, bullet, ellipse, rod, turned};
use crate::rig::Fix;
use crate::shape::{Curve, Mesh, ease, path};
use crate::works::{Hull, bead, beam, cast_wheel, glide, smooth_max};
use bevy_math::{Quat, Vec2, Vec3};
use std::f32::consts::{PI, TAU};

pub const CAR: Car = Car {
    name: "seersucker",
    trim: Trim { paint: [0.020, 0.085, 0.190], second: [0.026, 0.026, 0.028], metal: 0.55, seats: [0.360, 0.255, 0.150], carpet: [0.060, 0.058, 0.058] },
    weighs: 1500.0,
    drives: Drives { low: true, top_speed: 55.0, to_sixty: 9.0, grip: 0.95, front_drive: 1.0, redline_rpm: 6200.0, drag_area: 0.86, spring: 33_000.0 },
    make,
};

const AXLE: f32 = 0.865;
const REAR: f32 = 3.402;
const SHAPE: Body = Body {
    hull: Hull { skin: body, nose: 0.0 - AXLE, tail: 4.278 - AXLE, wide: 0.904, low: 0.205, high: 1.050 },
    axle: AXLE,
    rear: REAR,
    track: [1.578, 1.544],
    tyre: Tyre { r: 0.334, wide: 0.215, bead: 0.2170, hub: 0.322, blocks: false },
};

/// `x` behind the nose, `y` left of the middle, `z` above the road.
fn c(x: f32, y: f32, z: f32) -> Vec3 {
    SHAPE.c(x, y, z)
}

fn r(p: Vec3) -> Vec3 {
    Vec3::new(AXLE - p.z, p.x.abs(), p.y)
}

/// Hood, screen, and the lid behind; between them the line the cloth top has when it is up.
fn arc(x: f32) -> f32 {
    glide(&[[0.05, 0.590], [0.12, 0.680], [0.20, 0.752], [0.35, 0.835], [0.60, 0.915], [0.90, 0.972], [1.14, 1.005], [1.25, 1.042], [1.40, 1.138], [1.60, 1.262], [1.80, 1.364], [1.95, 1.420], [2.20, 1.465], [2.60, 1.460], [2.95, 1.370], [3.25, 1.180], [3.42, 1.050], [3.56, 1.000], [3.75, 0.932], [3.95, 0.832], [4.08, 0.735], [4.16, 0.630], [4.20, 0.520]], x)
}

fn cabin(p: Vec3) -> f32 {
    let q = r(p);
    let slope = (arc(q.x + 0.02) - arc(q.x - 0.02)) / 0.04;
    let up = (q.z - arc(q.x) + 0.045 * (q.y / 0.72).powi(2)) / (1.0 + slope * slope).sqrt();
    let wide = glide(&[[0.05, 0.480], [0.25, 0.560], [0.60, 0.668], [1.00, 0.775], [1.30, 0.822], [1.70, 0.842], [2.50, 0.844], [3.00, 0.822], [3.40, 0.752], [3.80, 0.640], [4.20, 0.540]], q.x);
    let lean = glide(&[[0.20, -0.014], [0.45, 0.004], [0.70, 0.004], [0.92, -0.016], [1.03, -0.040], [1.20, -0.112], [1.35, -0.190], [1.50, -0.285]], q.z);
    smooth_max(up, (q.y - wide - lean) * 0.94, 0.120).max(0.060 - q.x).max(q.x - 4.200)
}

/// The circle over a pair of wheels.
fn wing(p: Vec3, rear: bool) -> f32 {
    let q = r(p);
    let (x, fore, aft, top, out) = if rear { (REAR, 0.560, 0.850, 0.555, 0.904) } else { (AXLE, 0.805, 0.560, 0.535, 0.904) };
    let d = q.x - x;
    let e = Vec2::new(d / if d < 0.0 { fore } else { aft }, (q.z - 0.355) / top);
    let disc = (e.length() - 1.0) * 0.52;
    let plan = if rear { 0.150 * ease(3.60, 4.30, q.x).powf(1.4) } else { 0.165 * ease(0.65, 0.0, q.x).powf(1.4) };
    let side = q.y - out + plan + 0.018 * (d.abs() / 0.55).min(1.4).powi(2);
    smooth_max(disc, side, 0.185)
}

/// The bumpers, rounded in plan and in one piece with the wings.
fn chin(p: Vec3) -> f32 {
    let q = r(p);
    let y = (q.y / 0.84).powf(2.7);
    let front = glide(&[[0.19, 0.120], [0.27, 0.045], [0.36, 0.010], [0.48, 0.002], [0.58, 0.026], [0.66, 0.066], [0.74, 0.130]], q.z) + 0.270 * y - q.x;
    let back = q.x - glide(&[[0.19, 4.150], [0.28, 4.225], [0.40, 4.262], [0.55, 4.274], [0.64, 4.250], [0.72, 4.180]], q.z) + 0.250 * y;
    let ends = if q.x < 2.0 { front.max(q.x - 0.70) } else { back.max(3.50 - q.x) };
    smooth_max(smooth_max(ends, q.y - 0.880, 0.10), q.z - 0.680, 0.100)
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
    if q.y < 0.60 { return 0.1; }
    [[AXLE, 0.364], [REAR, 0.360]].iter().map(|[x, k]| {
        let d = Vec2::new(q.x - x, q.z - 0.328);
        if d.y > 0.0 { d.length() - k } else { d.x.abs() - k + 0.05 * d.y.abs() }
    }).fold(1.0, f32::min)
}

fn hood(p: Vec3) -> f32 {
    let q = r(p);
    if q.x > 1.45 { return 1.0; }
    let back = q.x - 1.180 - 0.085 * (q.y / 0.72).powi(3);
    smooth_max(smooth_max(-crease(p), back, 0.012), 0.690 - q.z, 0.060)
}

fn screen(p: Vec3) -> f32 {
    let q = r(p);
    if !(1.1..2.05).contains(&q.x) || q.z < 1.0 { return 1.0; }
    poly(Vec2::new(q.y, q.x), &[[-0.3, 1.224], [0.35, 1.246], [0.600, 1.300], [0.700, 1.362], [0.632, 1.770], [0.585, 1.822], [0.35, 1.806], [-0.3, 1.796]], 0.018)
}

/// The top edge of the body behind the screen.
fn belt(x: f32) -> f32 {
    glide(&[[1.30, 0.980], [1.80, 0.990], [2.60, 1.002], [3.10, 1.016], [3.45, 1.024]], x)
}

/// What stays when the top is down: negative on body and screen frame, positive on cloth and air.
fn open(p: Vec3) -> f32 {
    let q = r(p);
    let frame = (q.x - 1.905 - 0.020 * (q.y / 0.6).powi(2)).max(0.0) + (window_line(q)).max(0.0);
    if q.x < 2.05 && frame <= 0.0 { return -0.05; }
    (q.z - belt(q.x)).max(1.36 - q.x).min(3.470 - q.x)
}

/// Positive below and behind the slope of the screen pillar.
fn window_line(q: Vec3) -> f32 {
    let z = glide(&[[1.38, 0.985], [1.46, 1.080], [1.70, 1.238], [1.905, 1.348]], q.x);
    if q.y < 0.56 { 0.0 } else { (z - q.z).min(q.x - 1.38) }
}

fn door(p: Vec3) -> f32 {
    let q = r(p);
    if q.y < 0.55 { return 1.0; }
    poly(Vec2::new(q.x, q.z), &[[1.402, 0.325], [1.402, 1.060], [2.668, 1.060], [2.655, 0.780], [2.600, 0.520], [2.560, 0.325]], 0.028)
}

fn boot(p: Vec3) -> f32 {
    let q = r(p);
    if q.x < 3.3 { return 1.0; }
    let half = glide(&[[3.44, 0.700], [3.70, 0.690], [4.00, 0.650], [4.30, 0.60]], q.x);
    smooth_max(smooth_max(smooth_max(-crease(p), q.y - half, 0.010), 3.480 - q.x, 0.020), 0.690 - q.z, 0.070)
}

fn lamp_at(rear: bool) -> Vec3 {
    if rear { SHAPE.tail(0.690, 0.772, 0.0) } else { SHAPE.nose(0.640, 0.690, 0.0) }
}

fn headlamp(p: Vec3) -> f32 {
    if p.z < 0.0 { 1.0 } else { let d = (Vec3::new(p.x.abs(), p.y, p.z) - LAMPS[0]) * Vec3::new(1.06, 0.98, 0.86); d.length() - 0.122 }
}

/// A drop lying on its side: round toward the wing, drawn out toward the lid.
fn tail_lamp(p: Vec3) -> f32 {
    if p.z > -2.6 { return 1.0; }
    let d = Vec3::new(p.x.abs(), p.y, p.z) - LAMPS[1];
    let tall = 0.086 - 0.030 * ease(0.02, -0.20, d.x);
    ((Vec3::new(d.x / 0.180, (d.y + 0.10 * d.x.min(0.0)) / tall, d.z / 0.230)).length() - 1.0) * 0.085
}

static LAMPS: std::sync::LazyLock<[Vec3; 2]> = std::sync::LazyLock::new(|| [lamp_at(false), lamp_at(true)]);

/// The bumper covers' upper edges.
fn cover(p: Vec3) -> f32 {
    let q = r(p);
    if q.x < 2.0 { (q.z - 0.600).min((q.z - 0.76).max(q.y - 0.500)).max(q.x - AXLE) } else { (q.z - 0.655).max(REAR - q.x) }
}

fn mouth(p: Vec3) -> f32 {
    let q = r(p);
    if q.x > 0.5 { return 1.0; }
    poly(Vec2::new(q.y + 0.35 * (q.x - 0.06).max(0.0), q.z), &[[-0.3, 0.262], [0.560, 0.262], [0.735, 0.312], [0.745, 0.392], [0.700, 0.408], [-0.3, 0.400]], 0.016)
}

fn plate_bay(p: Vec3) -> f32 {
    let q = r(p);
    if q.x < 3.8 { 1.0 } else { poly(Vec2::new(q.y, q.z), &[[-0.3, 0.408], [0.285, 0.408], [0.335, 0.552], [-0.3, 0.556]], 0.016) }
}

fn press(p: Vec3) -> f32 {
    let lip = 0.0055 * ease(0.026, 0.010, arch(p));
    let q = r(p);
    // the lid ends in a lip that stands up, with the edge of the cloth top in front of it
    let spoiler = 0.026 * ease(3.440, 3.475, q.x) * ease(3.600, 3.500, q.x) * ease(0.74, 0.70, q.y) * ease(0.90, 0.95, q.z);
    lip + spoiler - 0.018 * ease(0.006, -0.018, plate_bay(p))
}

const BONES: Frame = Frame {
    rail: [0.130, 0.490, 0.455],
    box_: [0.046, 0.072, 4.2],
    fire: 1.075,
    cowl: [1.200, 0.970],
    floor: 0.245,
    sill: [1.420, 2.960, 0.785, 0.282],
    kick: 2.960,
    bed: 0.440,
    end: 4.070,
    well: [3.660, 0.290, 0.150],
    tunnel: [0.130, 0.130, 0.0],
    seats: [1.930, 2.330],
    tower: [0.880, 0.570, 0.830],
    brace: [0.290, 0.310, 0.690, 0.590],
    hinge: &[[1.465, 0.300], [1.455, 0.640], [1.420, 0.915]],
    centre: &[[2.650, 0.300], [2.690, 0.640], [2.715, 0.935]],
    back: &[[2.990, 0.440], [3.080, 0.680], [3.180, 0.940]],
    pillar: &[[1.350, 0.920], [1.480, 1.060], [1.680, 1.190], [1.840, 1.280]],
    gutter: &[],
    bows: &[1.865],
    bow_wide: 0.575,
    arch: [0.356, 0.360],
    heavy: 1.08,
};

const ENGINE: Four = Four { at: Vec3::new(-0.110, 0.425, 0.150), across: true, lean: 0.12, size: 1.0, cover: Finish::Black, iron: false };

fn panels(b: &mut Bench) {
    let (mild, soft) = (mild(), plastic());
    let o = &SHAPE;
    let skin = o.skin(0.0092, press).drop(arch);
    b.stage = 9;
    fam::lid(b, "hood", skin.keep(|p| hood(p) + GAP), hood, |p| { let q = r(p); ((q.y - 0.38 * ((q.x - 0.66) / 0.44).abs()).abs() - 0.032).min((q.x - 0.66).abs() - 0.036) }, [9.5, 5.5]);

    b.stage = 10;
    let ends = skin.keep(|p| cover(p) + GAP).drop(|p| hood(p) - GAP);
    let front = ends.keep(|p| r(p).x - 2.0);
    b.sheet("front bumper cover", fold(front.drop(mouth), 0.003, 0.014).both(), Finish::Paint, 3.0, 5.2, &soft);
    let back = ends.keep(|p| 2.0 - r(p).x);
    let valance = |p: Vec3| { let q = r(p); q.z - 0.300 + 0.090 * ease(0.52, 0.80, q.y) };
    b.sheet("rear bumper cover", fold(back.drop(valance), 0.003, 0.014).both(), Finish::Paint, 3.0, 4.8, &soft);
    b.sheet("rear valance", fold(back.keep(valance), 0.003, 0.010).both(), Finish::Second, 3.0, 1.2, &soft);
    b.weld("rear valance", "rear bumper cover", 0.03, 0.08, 1.0);

    let rest = skin.drop(|p| cover(p) - GAP).drop(|p| hood(p) - GAP).drop(|p| door(p) - GAP).drop(|p| boot(p) - GAP).drop(screen).keep(open);
    b.stage = 7;
    let wings = rest.keep(crease).keep(|p| r(p).x - 1.60).drop(headlamp);
    b.sheet("front wing ~", fold(wings, 0.002, 0.012), Finish::Paint, 0.9, 3.8, &mild);
    b.stage = 2;
    let cowl = |p: Vec3| { let q = r(p); (q.x - 1.40).max(q.y - 0.680).max(1.10 - q.x) };
    let shell = rest.drop(|p| crease(p).max(r(p).x - 1.60) - GAP).drop(cowl).drop(tail_lamp);
    // the frame of the screen, one piece round from door to door
    let hoop = |p: Vec3| { let q = r(p); (q.x - 2.0).max(1.030 + 0.6 * (1.42 - q.x).max(0.0) - q.z).max(1.20 - q.x) };
    b.sheet("screen frame", fold(shell.keep(hoop), 0.002, 0.016).both(), Finish::Paint, 1.0, 6.0, &mild);
    let side = shell.drop(hoop);
    let tail = |p: Vec3| { let q = r(p); (3.90 - q.x).max(q.y - 0.600) };
    b.sheet("body side ~", fold(side.drop(tail), 0.002, 0.014), Finish::Paint, 0.8, 16.0, &mild);
    b.sheet("tail panel", fold(side.keep(tail), 0.002, 0.012).both(), Finish::Paint, 0.8, 1.6, &mild);

    b.stage = 5;
    fam::glaze(b, "windscreen", skin.keep(screen).both(), "screen frame", 6.0, 13.0, 0.0085, true);
    b.sheet("cowl louvre", skin.keep(|p| cowl(p).max(-hood(p) + GAP).max(-screen(p)).max(-hoop(p))).offset(-0.003).both(), Finish::Black, 2.5, 1.0, &soft);

    // doors, their glass wound down but for a hand's width at the seal
    let leaf = skin.keep(|p| door(p) + GAP).keep(|p| p.y - belt(r(p).x));
    let glass = Mesh::grid(50, 24, |s, t| { let (x, z) = (1.500 + 1.120 * s, 0.560 + 0.462 * t); c(x, o.wall(x, z.min(0.985), 0.040), z) });
    fam::door(b, o, Leaf { name: "door", skin: leaf, glass, x: [1.440, 2.600], z: [0.350, 0.984], kg: [17.0, 4.6], hinge: "hinge post ~", latch: "centre post ~", backward: false, casing: Finish::Carpet, pane: Finish::Pane, winder: false });
    fam::pull(b, o, "door", 2.480, 0.850, Finish::Paint);
    b.rides("door top ~", Mesh::grid(50, 12, |s, t| { let (x, z) = (1.450 + 1.130 * s, 0.870 + 0.104 * t); c(x, o.wall(x, z, 0.0670 + 0.005 * (t * PI).sin()), z) }), Finish::Paint, 0.5, "door casing ~");
    let m = o.side(1.640, 1.080, 0.140);
    fam::mirror(b, "door ~", m, o.side(1.545, 0.985, -0.010), Vec3::new(0.108, 0.062, 0.085), 0.66, Finish::Paint);
    let edge = |x0: f32, x1: f32| bead(&(0..=50).map(|i| { let x = x0 + (x1 - x0) * i as f32 / 50.0; let z = belt(x) - 0.002; o.side(x, z, 0.001) }).collect::<Vec<_>>(), 0.0060, 0.0075, false);
    b.rides("door bright strip ~", edge(1.420, 2.655), Finish::Chrome, 0.3, "door ~");
    b.rides("side bright strip ~", edge(2.680, 3.440), Finish::Chrome, 0.2, "body side ~");

    // the lid behind
    b.stage = 8;
    let lid = skin.keep(|p| boot(p) + GAP);
    fam::lid(b, "boot lid", lid, boot, |p| (r(p).y - 0.26).abs() - 0.034, [8.0, 4.5]);
    b.rides("spoiler bright strip", bead(&(0..=50).map(|i| { let y = 0.675 * (i as f32 / 25.0 - 1.0); o.top(3.500 + 0.012 * (y / 0.7).powi(2), y, 0.024) }).collect::<Vec<_>>(), 0.0070, 0.0040, false), Finish::Chrome, 0.3, "boot lid");
    b.rides("third brake lamp", bead(&(0..=20).map(|i| { let y = 0.135 * (i as f32 / 10.0 - 1.0); o.top(3.640, y, 0.0015) }).collect::<Vec<_>>(), 0.010, 0.005, false), Finish::RedLens, 0.1, "boot lid");
    ends_of_it(b, &skin, &front);
    cloth_top(b);
}

/// The top, folded in three and lying on the car's shoulders, with its bows and its glass inside.
fn cloth_top(b: &mut Bench) {
    let o = &SHAPE;
    let c = |x: f32, y: f32, z: f32| o.c(x, y, z);
    b.stage = 6;
    let (x0, x1, half) = (3.020f32, 3.440f32, 0.715f32);
    // metal deck and tub under it
    b.sheet("top well", Mesh::grid(26, 60, |s, t| { let (x, y) = (x0 - 0.020 + (x1 - x0 + 0.030) * s, (half + 0.020) * (t * 2.0 - 1.0)); c(x, y * (1.0 - 0.06 * s), 0.965 - 0.165 * (1.0 - (2.0 * s - 1.0).powi(4)) * (1.0 - (2.0 * t - 1.0).powi(8))) }), Finish::Black, 1.0, 5.5, &mild());
    b.weld("top well", "body side ~", 0.10, 0.06, 5.0);
    b.weld("top well", "rear post ~", 0.12, 0.05, 6.0);
    // three thick folds, each with its own sag, rounded where the cloth turns
    let fold_ = |lift: f32, front: f32, back: f32, fat: f32, w: f32| Mesh::grid(56, 110, move |s, t| {
        let a = s * TAU;
        let v = t * 2.0 - 1.0;
        let end = (1.0 - v.abs().powf(9.0)).max(0.0).powf(0.40);
        let k = |v: f32, n: f32| v.signum() * v.abs().powf(n);
        let mid = (front + back) * 0.5;
        let wave = 0.0045 * (v * 9.0 + s * 4.0).sin() + 0.0025 * (v * 23.0).sin();
        c(mid - (back - front) * 0.5 * k(a.cos(), 0.55) * (0.90 + 0.10 * end) + 0.055 * v * v, v * w, lift - 0.030 * v.powi(4) + wave + fat * k(a.sin(), 0.80) * end)
    });
    b.lump("cloth top lower fold", fold_(0.960, 3.050, 3.425, 0.042, 0.700), Finish::Cloth, 9.0, "cloth top");
    b.lump("cloth top upper fold", fold_(1.030, 3.035, 3.405, 0.034, 0.690), Finish::Cloth, 9.0, "cloth top");
    b.lump("cloth top cover", fold_(1.084, 3.045, 3.380, 0.024, 0.672), Finish::Cloth, 7.0, "cloth top");
    let bow = |x: f32, z: f32, w: f32| Mesh::tube(&path(&[c(x + 0.10, -w, z - 0.05), c(x, -w * 0.85, z), c(x, 0.0, z + 0.006), c(x, w * 0.85, z), c(x + 0.10, w, z - 0.05)], 0.02), 0.010, 10);
    b.inner("top bows", bow(3.120, 0.995, 0.680).with(&bow(3.220, 1.000, 0.680)).with(&bow(3.320, 0.995, 0.670)).with(&bow(3.180, 1.060, 0.665)), Finish::Steel, 5.0, "cloth top");
    b.inner("top glass", Mesh::grid(12, 40, |s, t| c(3.120 + 0.220 * s, 0.420 * (t * 2.0 - 1.0), 0.992)).thick(0.004), Finish::Pane, 4.0, "cloth top");
    b.inner("top links ~", beam(&[c(2.930, 0.735, 0.900), c(3.060, 0.725, 0.965), c(3.260, 0.715, 0.985)], 0.008, 0.016).with(&beam(&[c(2.960, 0.722, 0.870), c(3.1405, 0.712, 0.940)], 0.007, 0.012)).with(&turned(c(2.940, 0.745, 0.895), -Vec3::X, &[[0.0, 0.020], [0.030, 0.020], [0.032, 0.0]], 24)), Finish::Black, 2.6, "cloth top");
    b.inner("top rams ~", rod(c(2.960, 0.690, 0.700), c(3.080, 0.700, 0.900), 0.014).with(&rod(c(3.080, 0.700, 0.900), c(3.120, 0.705, 0.960), 0.007)), Finish::Steel, 1.8, "cloth top");
    b.bolt("cloth top lower fold", "top well", c(3.200, 0.520, 0.920), 9.0);
    b.bolt("cloth top lower fold", "top well", c(3.350, 0.200, 0.900), 6.0);
    // two bars wait behind the headrests to spring up if she rolls
    b.sheet("rollover beam", beam(&[c(2.990, -0.690, 0.760), c(2.990, 0.0, 0.760), c(2.990, 0.690, 0.760)], 0.030, 0.050), Finish::Under, 2.2, 9.0, &hot());
    b.weld("rollover beam", "rear post ~", 0.16, 0.04, 14.0);
    b.weld("rollover beam", "body side ~", 0.16, 0.05, 9.0);
    b.lump("rollover bar ~", boxed(c(2.990, 0.300, 0.870), [0.120, 0.085, 0.022], 0.012), Finish::Black, 4.5, "rollover bar ~");
    b.inner("rollover hoop ~", Mesh::tube(&path(&[c(2.990, 0.200, 0.930), c(2.990, 0.205, 0.985), c(2.990, 0.300, 0.992), c(2.990, 0.395, 0.985), c(2.990, 0.400, 0.930)], 0.01), 0.012, 14), Finish::Black, 1.5, "rollover bar ~");
    b.bolt("rollover bar ~", "rollover beam", c(2.990, 0.240, 0.800), 16.0);
    b.bolt("rollover bar ~", "rollover beam", c(2.990, 0.360, 0.800), 16.0);
    // what the roof used to do
    b.stage = 1;
    b.sheet("sill stiffener ~", beam(&[c(1.480, 0.745, 0.300), c(2.200, 0.745, 0.300), c(2.900, 0.745, 0.300)], 0.020, 0.044), Finish::Under, 2.4, 10.0, &hot());
    b.weld("sill stiffener ~", "sill ~", 0.05, 0.05, 11.0);
    b.weld("sill stiffener ~", "hinge post ~", 0.10, 0.04, 12.0);
    b.weld("sill stiffener ~", "centre post ~", 0.10, 0.04, 12.0);
    b.sheet("floor brace front", beam(&[c(1.560, -0.640, 0.222), c(1.700, 0.0, 0.214), c(1.560, 0.640, 0.222)], 0.028, 0.008), Finish::Under, 2.5, 4.0, &hot());
    b.weld("floor brace front", "front floor", 0.06, 0.12, 10.0);
    b.sheet("floor brace rear", beam(&[c(2.840, -0.600, 0.226), c(2.700, 0.0, 0.214), c(2.840, 0.600, 0.226)], 0.028, 0.008), Finish::Under, 2.5, 4.0, &hot());
    b.weld("floor brace rear", "rear floor", 0.09, 0.12, 10.0);
    // the back wall of the cabin
    b.stage = 2;
    b.sheet("rear seat wall", Mesh::grid(26, 60, |s, t| c(3.020 + 0.010 * s, 0.600 * (t * 2.0 - 1.0), 0.445 + 0.500 * s)).drop(|p| square(Vec2::new(p.x, p.y), [-0.340, 0.560], [0.340, 0.700], 0.03)), Finish::Under, 0.9, 5.5, &mild());
    b.weld("rear seat wall", "top well", 0.06, 0.06, 6.0);
    b.weld("rear seat wall", "rollover beam", 0.08, 0.06, 7.0);
}

fn ends_of_it(b: &mut Bench, skin: &Mesh, front: &Mesh) {
    let soft = plastic();
    let o = &SHAPE;
    b.stage = 9;
    let dome = skin.keep(|p| headlamp(p) + 0.0015);
    b.sheet("headlamp ~", dome.clone().offset(0.001).hem(0.0015, 0.014, |_| true), Finish::LampGlass, 3.0, 1.9, &soft);
    let m = LAMPS[0];
    let k = |p: Vec3| (headlamp(p) / -0.122).clamp(0.0, 1.0);
    b.rides("headlamp shell ~", dome.map(|p| p + Vec3::new(-0.12, -0.16, -0.96) * (0.006 + 0.075 * k(p).powf(0.6))), Finish::Black, 0.6, "headlamp ~");
    let aim = Vec3::new(0.10, 0.04, 1.0).normalize();
    for (n, dy, dz, q) in [("low", 0.040f32, -0.010f32, 0.056f32), ("main", -0.052, 0.014, 0.040)] {
        let at = m + Vec3::new(dy, dz, -0.052 - 0.36 * (dy.max(0.0)) - 0.30 * dz.max(0.0));
        b.rides(&format!("headlamp {n} bowl ~"), turned(at, aim, &[[-0.034, 0.008], [-0.030, q * 0.45], [-0.010, q * 0.80], [0.014, q], [0.016, q + 0.004]], 44).flipped(), Finish::Mirror, 0.2, "headlamp ~");
        b.rides(&format!("headlamp {n} bulb ~"), turned(at - aim * 0.030, aim, &[[0.0, 0.008], [0.022, 0.008], [0.032, 0.016], [0.042, 0.012], [0.046, 0.0]], 24), Finish::Chrome, 0.03, "headlamp ~");
    }
    let ring: Vec<Vec3> = crate::works::rim_of(&skin.keep(|p| headlamp(p) + 0.012), 120);
    b.rides("headlamp ring ~", bead(&ring.iter().map(|p| *p - Vec3::Z * 0.010).collect::<Vec<_>>(), 0.0045, 0.0045, true), Finish::Chrome, 0.1, "headlamp ~");
    b.weld("headlamp ~", "front wing ~", 0.03, 0.07, 1.5);
    let lens = skin.keep(|p| tail_lamp(p) + 0.0015);
    b.sheet("tail lamp ~", lens.clone().offset(0.003).hem(0.002, 0.016, |_| true), Finish::RedLens, 3.0, 1.1, &soft);
    let bar = |p: Vec3| { let d = p.x.abs() - LAMPS[1].x; square(Vec2::new(d, p.y - LAMPS[1].y), [-0.105, -0.062], [0.060, -0.042], 0.006) };
    b.rides("reversing lamp ~", lens.keep(bar).offset(0.0042), Finish::LampGlass, 0.05, "tail lamp ~");
    b.rides("tail lamp shell ~", lens.map(|p| p + Vec3::new(-0.25, 0.0, 0.95) * 0.028), Finish::Steel, 0.4, "tail lamp ~");
    b.weld("tail lamp ~", "body side ~", 0.035, 0.06, 1.5);

    b.stage = 10;
    let on = "front bumper cover";
    b.rides("mouth backing", front.keep(|p| mouth(p) - 0.004).map(|p| p - Vec3::new(p.x * 0.05, 0.0, 0.040)).both(), Finish::Black, 0.5, on);
    let run = |z: f32, w: f32, out: f32| (0..=50).map(|i| o.nose(w * (i as f32 / 25.0 - 1.0), z, out)).collect::<Vec<_>>();
    b.rides("mouth bars", [0.284f32, 0.304, 0.360, 0.380].iter().fold(Mesh::default(), |g, z| g.with(&bead(&run(*z, 0.545, -0.022), 0.0100, 0.0040, false))), Finish::Black, 0.6, on);
    b.rides("mouth bright line", Mesh::sweep(&run(0.333, 0.690, -0.006), &ellipse(0.0080, 0.0050, 12), true, false, |_| Vec3::Y, bullet), Finish::Chrome, 0.4, on);
    let patch = |y0: f32, y1: f32, z0: f32, z1: f32, out: f32| Mesh::grid(10, 18, move |s, t| o.nose(y0 + (y1 - y0) * t, z0 + (z1 - z0) * s, out)).flipped();
    b.rides("turn lamp ~", patch(0.575, 0.700, 0.352, 0.388, -0.010), Finish::AmberLens, 0.1, on);
    b.rides("turn lamp back ~", patch(0.572, 0.703, 0.349, 0.391, -0.022), Finish::Steel, 0.05, on);
    b.rides("fog lamp ~", patch(0.578, 0.690, 0.280, 0.322, -0.020), Finish::Mirror, 0.2, on);
    b.rides("fog lamp glass ~", patch(0.575, 0.693, 0.277, 0.325, -0.009), Finish::LampGlass, 0.1, on);
    b.rides("front plate", boxed(o.nose(0.0, 0.470, 0.010), [0.152, 0.076, 0.0012], 0.001), Finish::White, 0.2, on);
    b.rides("front plate holder", boxed(o.nose(0.0, 0.470, 0.004), [0.160, 0.084, 0.005], 0.003), Finish::Black, 0.2, on);
    b.stage = 8;
    fam::bumper(b, o, "front", [[0.074, 0.0], [0.108, 0.36], [0.190, 0.59]], 0.455, [0.026, 0.054], 1.9, -0.044, "front rail ~", [0.150, 0.490]);
    b.weld(on, "front wing ~", 0.05, 0.08, 0.8);
    b.weld(on, "wheel arch liner ~", 0.07, 0.10, 0.5);
    b.bolt(on, "radiator support", c(0.120, 0.300, 0.610), 2.0);

    let on = "rear bumper cover";
    fam::bumper(b, o, "rear", [[4.195, 0.0], [4.175, 0.34], [4.115, 0.58]], 0.470, [0.024, 0.048], 1.7, 0.0, "tail wall", [4.110, 0.450]);
    b.weld(on, "rear bumper beam", 0.13, 0.16, 1.0);
    b.weld(on, "body side ~", 0.05, 0.08, 0.8);
    b.weld(on, "tail panel", 0.05, 0.08, 0.8);
    b.stage = 10;
    b.rides("rear plate", boxed(o.tail(0.0, 0.482, -0.008), [0.152, 0.064, 0.0012], 0.001), Finish::White, 0.2, on);
    b.rides("plate lamps", boxed(o.tail(0.080, 0.556, -0.016), [0.026, 0.005, 0.010], 0.004).with(&boxed(o.tail(-0.080, 0.556, -0.016), [0.026, 0.005, 0.010], 0.004)), Finish::LampGlass, 0.1, on);
    b.rides("rear reflectors ~", Mesh::grid(6, 24, |s, t| o.tail(0.505 + 0.220 * t, 0.325 + 0.024 * s + 0.012 * t, 0.0022)).thick(0.002), Finish::Red, 0.1, on);
    b.rides("fuel door", Mesh::grid(16, 40, |s, t| { let w = Vec2::from_angle(t * TAU) * s; o.side(3.500 + 0.080 * w.x, 0.790 + 0.078 * w.y, 0.0020 + 0.0010 * (1.0 - s.powi(8))) }).mirrored(), Finish::Paint, 0.2, "body side right");
    let foot = o.top(3.700, 0.0, 0.002);
    b.rides("aerial", blob(Vec3::new(0.016, 0.014, 0.030)).moved(foot).with(&rod(foot, foot + Vec3::new(0.0, 0.045, -0.055), 0.003)), Finish::Black, 0.1, "boot lid");
    b.rides("sill strip ~", Mesh::grid(60, 8, |s, t| o.side(1.440 + 1.360 * s, 0.262 + 0.052 * t, 0.003 + 0.011 * (t * PI).sin())).hem(0.002, 0.003, |_| true), Finish::Paint, 0.6, "body side ~");
    b.rides("sill bright strip ~", bead(&(0..=40).map(|i| o.side(1.450 + 1.340 * i as f32 / 40.0, 0.296, 0.0135)).collect::<Vec<_>>(), 0.0040, 0.0075, false), Finish::Chrome, 0.2, "body side ~");
    let mark = o.nose(0.800, 0.520, 0.001);
    b.rides("side marker ~", boxed(mark, [0.006, 0.022, 0.014], 0.005), Finish::AmberLens, 0.05, "front bumper cover");
}

fn works(b: &mut Bench) {
    let o = &SHAPE;
    b.stage = 4;
    fam::four(b, ENGINE);
    fam::transaxle(b, o, ENGINE, 74.0);
    fam::bay(b, &Bay {
        radiator: c(0.335, 0.0, 0.500),
        half: [0.350, 0.180],
        fans: 2,
        hoses: [ENGINE.p(0.09, 0.300, -0.200), ENGINE.p(0.10, 0.050, 0.080)],
        battery: c(0.580, 0.440, 0.660),
        air: c(0.600, -0.420, 0.700),
        inlet: ENGINE.p(0.232, 0.200, -0.250),
        booster: c(1.115, 0.380, 0.780),
        washer: c(0.370, -0.640, 0.450),
        coolant: c(0.920, -0.560, 0.830),
        fuses: c(0.540, 0.580, 0.740),
    });
    b.stage = 3;
    fam::struts(b, o, &BONES, [c(0.850, 0.380, 0.225), c(1.070, 0.390, 0.225)], c(1.090, 0.0, 0.320), 0.144);
    fam::cradle(b, o, [0.620, 1.130], 0.215, 0.385);
    fam::mounts(b, o, &BONES, ENGINE, 1.130, 0.215);
    b.stage = 3;
    fam::twist_beam(b, o, c(3.440, 0.575, 0.690), 0.136);
    b.stage = 4;
    let tip = |y: f32| [c(4.060, y, 0.300), c(4.150, y, 0.276), c(4.245, y, 0.270)];
    fam::exhaust(b, &[ENGINE.p(-0.150, -0.060, -0.030), c(1.120, 0.0, 0.225), c(1.340, 0.0, 0.250), c(2.600, 0.0, 0.246), c(2.950, 0.020, 0.260), c(3.250, 0.120, 0.345), c(3.700, 0.200, 0.310)], 0.025, Some([c(1.430, 0.0, 0.255), c(1.720, 0.0, 0.255)]), [c(3.860, 0.420, 0.315), c(3.880, -0.060, 0.315)], [0.120, 0.078], &tip(0.330));
    b.inner("second tail pipe", Mesh::tube(&path(&tip(0.255), 0.01), 0.023, 24), Finish::Steel, 0.8, "exhaust");
    fam::tank(b, c(3.010, -0.100, 0.305), [0.420, 0.070, 0.155], c(3.500, -0.800, 0.785), 52.0);
    b.bolt("fuel tank", "rear floor", c(2.940, 0.200, 0.350), 12.0);
    b.bolt("exhaust pipe", "front floor", c(1.600, 0.060, 0.300), 3.0);
    b.bolt_once("silencer", "rear rail left", c(3.860, 0.420, 0.380), 3.0);
    let face = Curve::new(&[[0.040, 0.0], [0.040, 0.0310], [0.044, 0.0420], [0.052, 0.0600], [0.058, 0.0820], [0.061, 0.1050], [0.062, 0.1300], [0.060, 0.1500], [0.054, 0.1610]]);
    let (star, nuts) = cast_wheel(10, [0.0165, 0.0155], &face, 1.150);
    let cap = turned(Vec3::X * 0.038, Vec3::X, &[[0.0, 0.034], [0.010, 0.033], [0.014, 0.027], [0.0155, 0.0]], 48);
    fam::wheels(b, o, "rear axle", &star, Finish::Silver, &[("nuts", &nuts, Finish::Steel), ("cap", &cap, Finish::Silver)], [10.0, 9.5]);
    b.stage = 5;
    let (rim, _) = crate::works::steel_wheel(0.2045, 0.060, 8, [0.0230, 0.0110], 5);
    b.lump("spare wheel", Tyre { r: 0.310, wide: 0.150, bead: 0.2045, hub: 0.310, blocks: false }.mesh().with(&rim).turned(Quat::from_rotation_z(PI * 0.5)).map(|p| Vec3::new(p.x * 0.84, p.y * 0.8, p.z * 0.84)).moved(c(3.660, 0.0, 0.355)), Finish::Tyre, 13.0, "spare wheel");
    b.bolt("spare wheel", "boot floor", c(3.660, 0.180, 0.300), 6.0);
}

fn inside(b: &mut Bench) {
    let soft = plastic();
    let o = &SHAPE;
    b.stage = 5;
    fam::chair(b, o, &Chair { x: 2.120, y: 0.365, h: 0.560, floor: 0.272, wide: 0.258, tall: 0.580, bolster: 0.042, ribs: 0.003, cloth: Finish::Leather });
    for (i, x) in BONES.seats.into_iter().enumerate() {
        b.bolt("front seat runners ~", &format!("floor crossmember {}", i + 1), c(x, 0.300, 0.285), 12.0);
    }
    fam::rear_bench(b, o, 2.790, 0.600, [0.420, 0.400, 0.520], &[-0.29, 0.29], Finish::Leather);
    b.bolt("rear seat cushion", "rear floor", c(2.750, 0.360, 0.460), 8.0);
    b.bolt("rear seat back", "rear seat wall", c(3.030, 0.400, 0.700), 8.0);
    let pan = |x0: f32, x1: f32| Mesh::grid(((x1 - x0) / 0.03) as usize, 60, move |s, t| { let (x, y) = (x0 + (x1 - x0) * s, 0.720 * (t * 2.0 - 1.0)); c(x, y, fam::pan(&BONES, x, y) + 0.014) });
    b.rides("front carpet", pan(1.135, 2.500), Finish::Carpet, 14.0, "front floor");
    b.rides("rear carpet", pan(2.515, 2.950), Finish::Carpet, 7.0, "rear floor");
    b.rides("boot carpet", Mesh::grid(30, 40, |s, t| c(3.060 + 0.990 * s, 0.600 * (t * 2.0 - 1.0), 0.457)), Finish::Cloth, 5.0, "boot floor");
    b.rides("side casing ~", Mesh::grid(34, 30, |s, t| { let (x, z) = (2.690 + 0.370 * s, 0.480 + 0.515 * t); c(x, o.wall(x, z, 0.012 + 0.105 * ease(1.0, 0.93, t)), z + 0.004 * (t * PI).sin()) }), Finish::Carpet, 2.4, "body side ~");
    b.rides("sill trim ~", Mesh::grid(40, 10, |s, t| c(1.500 + 1.120 * s, 0.695 + 0.100 * t, 0.354 - 0.05 * (1.0 - t).powi(4))), Finish::Black, 0.6, "sill ~");
    b.rides("pillar trim ~", Mesh::grid(30, 6, |s, t| { let l = Curve::new(&[[1.440, 1.030], [1.620, 1.165], [1.860, 1.290]]); let [x, z] = l.at(l.len() * s); let (x, z) = (x + 0.055 * (t - 0.5), z - 0.02 * (t - 0.5)); c(x, o.wall(x, z, 0.075), z) }), Finish::Lining, 0.4, "screen pillar ~");
    b.rides("header trim", Mesh::grid(10, 50, |s, t| { let y = 0.570 * (t * 2.0 - 1.0); o.top(1.800 + 0.100 * s, y, -0.040) }), Finish::Lining, 0.6, "screen header");
    b.rides("header latches ~", boxed(o.top(1.900, 0.400, -0.030), [0.040, 0.010, 0.014], 0.006), Finish::Black, 0.3, "screen header");

    // dash: a flat face in the body's colour from door to door, three round dials under one hood
    let prof = Curve::new(&[[1.270, 0.985], [1.400, 1.000], [1.530, 0.998], [1.640, 0.984], [1.680, 0.960], [1.684, 0.930], [1.672, 0.780], [1.676, 0.740], [1.640, 0.680], [1.560, 0.640], [1.470, 0.625]]);
    b.sheet("dash", Mesh::grid(60, 120, |s, t| {
        let [x, z] = prof.at(prof.len() * s);
        let y = 0.725 * (t * 2.0 - 1.0);
        let h = ease(0.225, 0.165, (y - 0.365).abs()) * ease(1.50, 1.65, x) * ease(0.88, 0.95, z);
        c(x - 0.040 * (y / 0.72).powi(4) + 0.032 * h, y, z + 0.055 * h - 0.010 * (y / 0.72).powi(4))
    }), Finish::Carpet, 3.0, 13.0, &soft);
    b.weld("dash", "scuttle box", 0.13, 0.14, 4.0);
    b.bolt("dash", "hinge post ~", c(1.490, 0.730, 0.860), 8.0);
    let on = |y: f32, z: f32, d: f32| c(1.680 - 0.040 * (y / 0.72f32).powi(4) + d, y, z);
    let slab = |a: f32, e: f32| Mesh::grid(12, 40, move |s, t| { let y = a + (e - a) * t; on(y, 0.782 + 0.128 * s, 0.006 + 0.004 * (s * PI).sin()) }).flipped().hem(0.003, 0.006, |_| true);
    b.rides("dash face", slab(-0.690, -0.150).with(&slab(0.590, 0.690)), Finish::Paint, 1.6, "dash");
    b.rides("dial panel", boxed(on(0.365, 0.938, 0.012), [0.175, 0.062, 0.008], 0.006), Finish::Black, 0.8, "dash");
    fam::dials(b, "dash", on(0.365, 0.938, 0.0225), Quat::IDENTITY, &[[0.0, 0.002, 0.056], [0.112, -0.004, 0.040], [-0.112, -0.004, 0.040]]);
    b.rides("dash middle", boxed(on(0.0, 0.790, 0.008), [0.128, 0.125, 0.014], 0.012), Finish::Black, 1.4, "dash");
    b.rides("radio", boxed(on(0.0, 0.838, 0.022), [0.096, 0.048, 0.006], 0.005), Finish::Black, 1.6, "dash");
    b.rides("radio display", boxed(on(0.0, 0.842, 0.0285), [0.062, 0.034, 0.001], 0.0008), Finish::Dial, 0.05, "dash");
    b.rides("radio keys", [-0.080f32, 0.080].iter().fold(Mesh::default(), |g, y| g.with(&turned(on(*y, 0.812, 0.028), -Vec3::Z, &[[0.0, 0.011], [0.011, 0.010], [0.013, 0.0]], 24)).with(&(0..3).fold(Mesh::default(), |g, i| g.with(&boxed(on(*y, 0.874 - 0.018 * i as f32, 0.029), [0.009, 0.006, 0.0025], 0.002))))), Finish::Steel, 0.2, "dash");
    b.rides("heater knobs", [-0.076f32, 0.0, 0.076].iter().fold(Mesh::default(), |g, y| g.with(&turned(on(*y, 0.722, 0.022), -Vec3::Z, &[[0.0, 0.026], [0.008, 0.025], [0.010, 0.018], [0.022, 0.016], [0.024, 0.0]], 32))), Finish::Steel, 0.4, "dash");
    b.rides("vents", fam::vent(on(0.064, 0.925, 0.016), [0.054, 0.024], 4).with(&fam::vent(on(-0.064, 0.925, 0.016), [0.054, 0.024], 4)).with(&fam::vent(on(0.640, 0.850, 0.014), [0.036, 0.036], 5)).with(&fam::vent(on(-0.640, 0.850, 0.014), [0.036, 0.036], 5)), Finish::Black, 0.9, "dash");
    b.rides("vent rims", [0.064f32, -0.064].iter().fold(Mesh::default(), |g, y| { let m = on(*y, 0.925, 0.027); g.with(&Mesh::sweep(&[[-0.058f32, -0.028f32], [0.058, -0.028], [0.058, 0.028], [-0.058, 0.028]].map(|q| m + Vec3::new(q[0], q[1], 0.0)), &ellipse(0.0022, 0.0022, 8), true, true, |_| Vec3::Z, |_| 1.0)) }), Finish::Chrome, 0.1, "dash");
    b.rides("glove lid", Mesh::grid(14, 24, |s, t| on(-0.580 + 0.400 * t, 0.670 + 0.095 * s, 0.002 - 0.030 * (1.0 - s))).flipped().hem(0.003, 0.008, |_| true), Finish::Carpet, 0.9, "dash");
    b.rides("console", Mesh::grid(50, 26, |s, t| { let w = t * 2.0 - 1.0; c(1.630 + 0.820 * s, 0.098 * w, 0.430 + 0.120 * ease(0.62, 0.74, s) + 0.07 * ease(0.14, 0.0, s) - 0.100 * ease(0.86, 1.0, w.abs())) }), Finish::Carpet, 2.5, "front floor");
    b.rides("cup holders", [0.0f32, 0.090].iter().fold(Mesh::default(), |g, d| g.with(&turned(c(2.010 + d, 0.0, 0.420), Vec3::Y, &[[0.0, 0.0], [0.0, 0.034], [0.016, 0.037], [0.020, 0.041], [0.016, 0.043]], 32))), Finish::Black, 0.2, "front floor");
    let k = c(1.850, 0.0, 0.430);
    b.rides("gear lever", rod(k, k + Vec3::new(0.0, 0.110, -0.012), 0.0075).with(&boxed(k + Vec3::new(0.0, 0.128, -0.010), [0.018, 0.026, 0.024], 0.016)), Finish::Black, 0.6, "front floor");
    b.rides("gear gate", boxed(k + Vec3::Y * 0.004, [0.044, 0.006, 0.075], 0.005), Finish::Steel, 0.2, "front floor");
    b.rides("hand brake", Mesh::tube(&path(&[c(2.300, 0.050, 0.545), c(2.200, 0.050, 0.585), c(2.070, 0.050, 0.590)], 0.02), 0.013, 14), Finish::Black, 0.9, "front floor");
    fam::helm(b, &Helm { mid: c(1.840, 0.365, 0.880), axis: Vec3::new(0.0, 0.42, -0.91), r: 0.186, spokes: &[0.12, PI - 0.12, -PI * 0.5], pad: [0.078, 0.062], foot: c(1.490, 0.365, 0.700), toe: c(1.190, 0.340, 0.340) });
    b.bolt_once("steering column", "dash", c(1.640, 0.365, 0.750), 7.0);
    b.bolt_once("steering column", "bulkhead", c(1.190, 0.340, 0.390), 5.0);
    fam::pedals(b, "bulkhead", c(1.410, 0.345, 0.410), false);
    b.lump("heater box", boxed(c(1.390, -0.100, 0.780), [0.320, 0.120, 0.085], 0.03).with(&turned(c(1.390, -0.480, 0.780), Vec3::X, &[[0.0, 0.0], [0.0, 0.080], [0.14, 0.080], [0.14, 0.0]], 36)), Finish::Black, 10.0, "heater box");
    b.bolt("heater box", "bulkhead", c(1.270, 0.180, 0.780), 5.0);
    let up = o.top(1.830, 0.0, -0.045);
    b.rides("cabin mirror", boxed(up + Vec3::new(0.0, -0.075, 0.010), [0.112, 0.030, 0.012], 0.010).with(&rod(up + Vec3::new(0.0, -0.065, 0.015), up + Vec3::new(0.0, 0.010, 0.035), 0.006)), Finish::Black, 0.4, "screen header");
    b.rides("sun visors", [-0.29f32, 0.29].iter().fold(Mesh::default(), |g, y| g.with(&boxed(Vec3::ZERO, [0.170, 0.070, 0.008], 0.007).turned(Quat::from_rotation_x(-0.95)).moved(o.top(1.800, *y, -0.055)))), Finish::Lining, 0.8, "screen header");
    let sh = |x: f32, z: f32, d: f32| c(x, o.wall(x, z, d), z);
    fam::belt(b, "front belt ~", "body side ~", &[sh(2.720, 0.985, 0.120), sh(2.690, 0.800, 0.150), sh(2.660, 0.400, 0.140)]);
    fam::belt(b, "rear belt ~", "rear seat wall", &[c(2.985, 0.480, 0.960), c(2.900, 0.440, 0.850), c(2.830, 0.380, 0.640)]);
    let on = |x: f32, y: f32, out: f32| o.top(x, y, out);
    b.stage = 9;
    fam::wipers(b, "cowl louvre", &[
        [on(1.210, 0.470, 0.008), on(1.320, 0.140, 0.020), on(1.285, 0.410, 0.010), on(1.315, -0.150, 0.010)],
        [on(1.205, -0.080, 0.008), on(1.315, -0.390, 0.020), on(1.285, -0.170, 0.010), on(1.360, -0.640, 0.010)],
    ]);
}

fn joints(b: &mut Bench) {
    fam::seams(b);
    for (x, y, reach, kn) in [
        ("windscreen", "screen frame", 0.06, 2.5), ("cowl louvre", "scuttle box", 0.14, 1.0), ("tail panel", "tail wall", 0.14, 7.0), ("screen frame", "body side ~", 0.05, 8.0), ("screen frame", "screen pillar ~", 0.09, 9.0), ("screen frame", "screen header", 0.05, 8.0),
        ("screen frame", "scuttle box", 0.16, 8.0),
    ] {
        b.weld(x, y, reach, 0.045, kn);
    }
    b.bolt("front wing ~", "hinge post ~", c(1.420, 0.820, 0.460), 6.0);
    b.bolt("front wing ~", "upper rail ~", c(0.660, 0.710, 0.820), 6.0);
    b.bolt("boot lid frame", "top well", c(3.500, 0.500, 0.980), 9.0);
    b.bolt_once("boot lid frame", "tail wall", c(4.110, 0.0, 0.700), 7.0);
    for d in [-0.02f32, 0.02] {
        b.bolt("hood frame", "upper rail ~", c(1.140, 0.620 + d, 0.890), 9.0);
    }
    b.bolt_once("hood frame", "radiator support", c(0.210, 0.01, 0.710), 7.0);
    b.bolt("radiator", "radiator support", c(0.315, 0.340, 0.650), 4.0);
    b.bolt("radiator", "radiator support", c(0.315, 0.340, 0.350), 4.0);
    b.bolt_once("battery tray", "apron left", c(0.580, 0.520, 0.570), 8.0);
    b.bolt_once("battery tray", "front rail left", c(0.580, 0.490, 0.550), 8.0);
    b.bolt_once("air box", "apron right", c(0.600, -0.540, 0.680), 3.0);
    b.bolt_once("washer tank", "radiator support", c(0.340, -0.580, 0.460), 2.0);
    b.bolt_once("coolant bottle", "apron right", c(0.920, -0.570, 0.780), 2.0);
    b.bolt_once("fuse box", "apron left", c(0.540, 0.600, 0.700), 2.0);
    for y in [0.300, 0.460] {
        b.bolt_once("brake booster", "bulkhead", c(1.120, y, 0.780), 9.0);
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
