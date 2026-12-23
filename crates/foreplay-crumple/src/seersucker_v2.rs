// SPDX-License-Identifier: MPL-2.0
//! Seersucker, drawn a second time and closer: outline, lamps, lid and bumpers were measured on
//! photographs of the open round coupe of 2012. Its folded top lies under a stitched leather cover
//! that stands up behind the back seat, a thin wing rides on the lid, and the wheels are the
//! many-windowed ones with a bright dome.

use crate::cockpit::{Face, Gauge, Wheel};
use crate::family::{self as fam, Bay, Body, Chair, Four, Frame, Leaf, fold, hot, mild, plastic, poly, smooth_min, square};
use crate::kit::{Bench, Car, Drives, Finish, Piece, Trim, Tyre, blob, boxed, rod, turned};
use crate::rig::Fix;
use crate::shape::{Curve, Mesh, ease, path};
use crate::switchgear::{self as gear, ROUND};
use crate::works::{Hull, bead, beam, glide, smooth_max};
use bevy_math::{Quat, Vec2, Vec3};
use std::f32::consts::{PI, TAU};

pub const CAR: Car = Car {
    name: "seersucker-v2",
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
    glide(&[[0.05, 0.600], [0.075, 0.665], [0.118, 0.739], [0.20, 0.808], [0.35, 0.875], [0.60, 0.945], [0.90, 1.008], [1.14, 1.043], [1.25, 1.068], [1.40, 1.150], [1.60, 1.268], [1.80, 1.366], [1.95, 1.420], [2.20, 1.465], [2.60, 1.460], [2.95, 1.370], [3.25, 1.180], [3.42, 1.060], [3.56, 1.046], [3.72, 1.030], [3.83, 1.008], [3.90, 0.975], [3.97, 0.924], [4.035, 0.857], [4.10, 0.775], [4.14, 0.690], [4.17, 0.600], [4.19, 0.520]], x)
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
    let (x, fore, aft, top, out) = if rear { (REAR, 0.505, 0.950, 0.600, 0.904) } else { (AXLE, 0.870, 0.545, 0.570, 0.904) };
    let d = q.x - x;
    let e = Vec2::new(d / if d < 0.0 { fore } else { aft }, (q.z - 0.355) / top);
    let disc = (e.length() - 1.0) * 0.52;
    let plan = if rear { glide(&[[3.50, 0.0], [3.65, 0.012], [3.80, 0.050], [3.95, 0.115], [4.10, 0.190], [4.20, 0.280], [4.30, 0.400]], q.x) } else { glide(&[[0.10, 0.360], [0.20, 0.260], [0.30, 0.170], [0.40, 0.100], [0.50, 0.050], [0.60, 0.020], [0.75, 0.0]], q.x) };
    let side = q.y - out + plan + 0.018 * (d.abs() / 0.55).min(1.4).powi(2);
    smooth_max(disc, side, 0.185)
}

/// The bumpers, rounded in plan and in one piece with the wings.
fn chin(p: Vec3) -> f32 {
    let q = r(p);
    let front = glide(&[[0.19, 0.120], [0.27, 0.045], [0.36, 0.010], [0.48, 0.002], [0.58, 0.026], [0.66, 0.066], [0.74, 0.130]], q.z) + glide(&[[0.0, 0.0], [0.30, 0.012], [0.50, 0.055], [0.65, 0.145], [0.75, 0.255], [0.84, 0.420], [0.90, 0.600]], q.y) - q.x;
    let back = q.x - glide(&[[0.19, 4.150], [0.28, 4.225], [0.40, 4.262], [0.55, 4.274], [0.64, 4.250], [0.72, 4.180]], q.z) + glide(&[[0.0, 0.0], [0.30, 0.014], [0.45, 0.045], [0.60, 0.120], [0.70, 0.215], [0.78, 0.330], [0.84, 0.470], [0.90, 0.650]], q.y);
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
    [[AXLE, 0.357], [REAR, 0.355]].iter().map(|[x, k]| {
        let d = Vec2::new(q.x - x, q.z - 0.328);
        if d.y > 0.0 { d.length() - k } else { d.x.abs() - k + 0.05 * d.y.abs() }
    }).fold(1.0, f32::min)
}

fn hood(p: Vec3) -> f32 {
    let q = r(p);
    if q.x > 1.45 { return 1.0; }
    let half = glide(&[[0.60, 0.350], [0.636, 0.385], [0.676, 0.445], [0.748, 0.493], [0.795, 0.523], [0.880, 0.572], [0.922, 0.645], [0.932, 0.725], [0.95, 0.80], [1.10, 0.86]], q.z);
    let back = q.x - 1.110 - 0.100 * (q.y / 0.70).powi(3) + 1.70 * (q.y - 0.705).max(0.0);
    smooth_max(smooth_max((q.y - half) * 0.8, back, 0.010), 0.636 - q.z, 0.050)
}

fn screen(p: Vec3) -> f32 {
    let q = r(p);
    if !(1.1..2.05).contains(&q.x) || q.z < 1.0 { return 1.0; }
    poly(Vec2::new(q.y, q.x), &[[-0.3, 1.224], [0.35, 1.246], [0.600, 1.300], [0.700, 1.362], [0.632, 1.770], [0.585, 1.822], [0.35, 1.806], [-0.3, 1.796]], 0.018)
}

/// The top edge of the body behind the screen.
fn belt(x: f32) -> f32 {
    glide(&[[1.30, 0.988], [1.80, 0.998], [2.60, 1.014], [3.10, 1.025], [3.45, 1.035]], x)
}

/// Where the cloth top's well ends behind, an arc across the car.
fn rim(y: f32) -> f32 {
    3.660 - 0.650 * y * y
}

/// Where the well's arc behind meets the straight top edge of the flank.
static MEET: std::sync::LazyLock<Vec2> = std::sync::LazyLock::new(|| {
    let mut q = Vec2::new(3.36, 0.68);
    for _ in 0..12 {
        q = Vec2::new(rim(q.y), SHAPE.wall(q.x, belt(q.x) - 0.004, 0.0) * 0.5 + q.y * 0.5);
    }
    q
});

/// The edge of the well from the tail (0) round to the door (1), on the left side: `x` and `y`.
fn brim(a: f32, deep: f32) -> Vec2 {
    let m = *MEET;
    if a < 0.46 {
        let y = (m.y - deep * 0.6) * a / 0.46;
        Vec2::new(rim(y * m.y / (m.y - deep * 0.6)) - deep, y)
    } else {
        let x = m.x - deep + (2.690 - m.x + deep) * (a - 0.46) / 0.54;
        let near = SHAPE.wall(m.x, belt(m.x) - 0.004, 0.0) - m.y;
        Vec2::new(x, SHAPE.wall(x, belt(x) - 0.004, 0.0) - near * ease(m.x - 0.10, m.x, x) - deep * (0.6 + 0.4 * ease(m.x, m.x - 0.1, x)))
    }
}

/// What stays when the top is down: negative on body and screen frame, positive on cloth and air.
fn open(p: Vec3) -> f32 {
    let q = r(p);
    let frame = (q.x - 1.905 - 0.020 * (q.y / 0.6).powi(2)).max(0.0) + (window_line(q)).max(0.0);
    if q.x < 2.05 && frame <= 0.0 { return -0.05; }
    (q.z - belt(q.x)).max(1.36 - q.x).min(rim(q.y) - q.x)
}

/// Positive below and behind the slope of the screen pillar.
fn window_line(q: Vec3) -> f32 {
    let z = glide(&[[1.38, 0.985], [1.46, 1.080], [1.70, 1.238], [1.905, 1.348]], q.x);
    if q.y < 0.56 { 0.0 } else { (z - q.z).min(q.x - 1.38) }
}

fn door(p: Vec3) -> f32 {
    let q = r(p);
    if q.y < 0.55 { return 1.0; }
    poly(Vec2::new(q.x, q.z), &[[1.402, 0.325], [1.402, 1.060], [2.660, 1.060], [2.672, 0.800], [2.625, 0.520], [2.585, 0.325]], 0.028)
}

fn boot(p: Vec3) -> f32 {
    let q = r(p);
    if q.x < 3.3 { return 1.0; }
    let half = glide(&[[3.44, 0.440], [3.56, 0.466], [3.66, 0.530], [3.76, 0.585], [3.85, 0.604], [3.98, 0.575], [4.09, 0.523], [4.128, 0.475], [4.20, 0.420]], q.x);
    smooth_max(smooth_max(q.y - half, rim(q.y) + 0.014 - q.x, 0.006), 0.697 - q.z, 0.022)
}

/// Where the headlamp's middle is, and the three ways it faces: along, across and out.
const EYE: [Vec3; 4] = [Vec3::new(0.659, 0.735, AXLE - 0.342), Vec3::new(0.500, 0.290, -0.820), Vec3::new(-0.730, 0.650, -0.220), Vec3::new(0.470, 0.710, 0.530)];

fn eye(p: Vec3) -> Vec2 {
    let d = Vec3::new(p.x.abs(), p.y, p.z) - EYE[0];
    Vec2::new(d.dot(EYE[1]) / 0.172, d.dot(EYE[2]) / 0.137)
}

/// An oval leaning back along the wing.
fn headlamp(p: Vec3) -> f32 {
    if p.z < 0.0 { 1.0 } else { (eye(p).length() - 1.0) * 0.142 }
}

/// A drop lying on its side: round on the wing, drawn out to a point under the lid.
fn tail_lamp(p: Vec3) -> f32 {
    let q = r(p);
    if q.x < 3.5 || q.y < 0.40 { return 1.0; }
    poly(Vec2::new(q.y - 0.8 * (q.x - 3.9), q.z), &[[0.957, 0.805], [0.950, 0.843], [0.920, 0.872], [0.853, 0.884], [0.740, 0.896], [0.640, 0.899], [0.585, 0.862], [0.520, 0.814], [0.440, 0.762], [0.372, 0.724], [0.450, 0.716], [0.540, 0.717], [0.712, 0.720], [0.831, 0.736], [0.916, 0.768]], 0.010)
}

/// The bumper covers' upper edges.
fn cover(p: Vec3) -> f32 {
    let q = r(p);
    if q.x < 2.0 { (q.z - glide(&[[0.0, 0.760], [0.30, 0.745], [0.43, 0.703], [0.60, 0.648]], q.x)).min((q.z - 0.795).max(q.y - 0.620)).max(q.x - AXLE) } else { (q.z - glide(&[[3.40, 0.640], [3.60, 0.668], [3.72, 0.715], [3.793, 0.748], [4.3, 0.748]], q.x)).max(REAR - q.x) }
}

fn mouth(p: Vec3) -> f32 {
    let q = r(p);
    if q.x > 0.5 { return 1.0; }
    poly(Vec2::new(q.y, q.z), &[[-0.3, 0.294], [0.415, 0.295], [0.600, 0.300], [0.690, 0.307], [0.742, 0.340], [0.756, 0.375], [0.757, 0.410], [0.738, 0.443], [0.436, 0.446], [-0.3, 0.460]], 0.022)
}

fn plate_bay(p: Vec3) -> f32 {
    let q = r(p);
    if q.x < 3.8 { 1.0 } else { poly(Vec2::new(q.y, q.z), &[[-0.3, 0.405], [0.400, 0.405], [0.395, 0.440], [0.268, 0.588], [-0.3, 0.592]], 0.018) }
}

fn press(p: Vec3) -> f32 {
    let lip = 0.0055 * ease(0.026, 0.010, arch(p));
    lip - 0.020 * ease(0.006, -0.022, plate_bay(p))
}

const BONES: Frame = Frame {
    rail: [0.105, 0.490, 0.455],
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
    brace: [0.300, 0.310, 0.660, 0.500],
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
    let front = ends.keep(|p| r(p).x - 2.0).drop(|p| headlamp(p) - GAP);
    b.sheet("front bumper cover", fold(front.drop(mouth), 0.003, 0.014).both(), Finish::Paint, 3.0, 5.2, &soft);
    let back = ends.keep(|p| 2.0 - r(p).x).drop(|p| boot(p) - GAP).drop(|p| tail_lamp(p) - GAP);
    let valance = |p: Vec3| { let q = r(p); q.z - 0.400 + 0.185 * ease(0.40, 0.72, q.y) };
    b.sheet("rear bumper cover", fold(back.drop(valance), 0.003, 0.014).both(), Finish::Paint, 3.0, 4.8, &soft);
    b.sheet("rear valance", fold(back.keep(valance), 0.003, 0.010).both(), Finish::Second, 3.0, 1.2, &soft);
    b.weld("rear valance", "rear bumper cover", 0.03, 0.08, 1.0);

    let rest = skin.drop(|p| cover(p) - GAP).drop(|p| hood(p) - GAP).drop(|p| door(p) - GAP).drop(|p| boot(p) - GAP).drop(screen).keep(open);
    b.stage = 7;
    let wings = rest.keep(crease).keep(|p| r(p).x - 1.60).drop(|p| headlamp(p) - GAP);
    b.sheet("front wing ~", fold(wings, 0.002, 0.012), Finish::Paint, 0.9, 3.8, &mild);
    b.stage = 2;
    let cowl = |p: Vec3| { let q = r(p); (q.x - 1.40).max(q.y - 0.680).max(1.10 - q.x) };
    let shell = rest.drop(|p| crease(p).max(r(p).x - 1.60) - GAP).drop(cowl).drop(|p| tail_lamp(p) - GAP);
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


    // the lid behind
    b.stage = 8;
    let lid = skin.keep(|p| boot(p) + GAP);
    fam::lid(b, "boot lid", lid, boot, |p| (r(p).y - 0.26).abs() - 0.034, [8.0, 4.5]);
    // the edge of the well shines all the way round
    b.rides("rear bright strip", bead(&(0..=200).map(|i| { let v = i as f32 / 100.0 - 1.0; let q = brim(v.abs(), 0.0); let m = MEET.x; let z = if q.x > m { (o.top(q.x + 0.004, q.y, 0.0).y - belt(m)) * ease(m, m + 0.10, q.x) + belt(m) } else { belt(q.x) }; c(q.x, q.y * v.signum(), z + 0.001) }).collect::<Vec<_>>(), 0.0060, 0.0075, false), Finish::Chrome, 0.5, "body side ~");
    // a thin wing on the lid, wider at its trailing edge than at its root
    let wing = |s: f32, t: f32| {
        let v = t * 2.0 - 1.0;
        let root = o.top(rim(0.470 * v) + 0.024, 0.470 * v, 0.004);
        let tip = c(3.865 - 0.200 * (0.645 * v).powi(2) - 0.060 * v.abs().powi(14), 0.645 * v, 1.060 - 0.010 * v * v);
        let foot = o.top(rim(0.470 * v) + 0.120, 0.470 * v, -0.004);
        let k = 1.0 - (v.abs() * 1.0).powi(14);
        if s < 0.5 { let u = s * 2.0; root.lerp(tip, u) + Vec3::Y * 0.010 * (u * PI).sin() } else { let u = (s - 0.5) * 2.0; (tip - Vec3::Y * 0.016 * k * ease(0.0, 0.10, u)).lerp(foot, ease(0.10, 1.0, u).max(0.0)) - Vec3::Y * 0.010 * k * (u * PI).sin() }
    };
    let half = |a: f32, e: f32, k: usize| Mesh::grid(k, 90, move |s, t| wing(a + (e - a) * s, t)).flipped();
    b.rides("lid wing", half(0.0, 0.53, 30), Finish::Paint, 1.6, "boot lid");
    b.rides("lid wing underside", half(0.53, 1.0, 26), Finish::Black, 0.8, "boot lid");
    let brake = |out: f32, k: f32| Mesh::grid(6, 40, move |s, t| { let v = t * 2.0 - 1.0; let y = 0.190 * v * k; let z = 0.996 + (0.009 * (1.0 - v.powi(8)) + 0.001) * k * (s * 2.0 - 1.0); o.tail(y, z, out) });
    b.rides("third brake lamp shell", brake(0.0020, 1.04), Finish::White, 0.05, "boot lid");
    b.rides("third brake lamp", brake(0.0045, 1.0), Finish::RedLens, 0.1, "boot lid");
    b.rides("lid roundel", turned(Vec3::ZERO, -Vec3::Z, &[[0.0, 0.047], [0.004, 0.0465], [0.006, 0.043], [0.004, 0.040], [0.0045, 0.0]], 60).turned(Quat::from_rotation_x(0.88)).moved(o.tail(0.0, 0.857, 0.001)), Finish::Chrome, 0.1, "boot lid");
    ends_of_it(b, &skin, &front);
    cloth_top(b);
}

/// The top, folded in three and lying on the car's shoulders, with its bows and its glass inside.
fn cloth_top(b: &mut Bench) {
    let o = &SHAPE;
    top_cover(b);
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
    b.lump("cloth top lower fold", fold_(0.955, 3.050, 3.390, 0.042, 0.635), Finish::Cloth, 9.0, "cloth top");
    b.lump("cloth top upper fold", fold_(1.022, 3.045, 3.380, 0.034, 0.595), Finish::Cloth, 9.0, "cloth top");
    b.lump("cloth top cover", fold_(1.078, 3.060, 3.360, 0.024, 0.560), Finish::Cloth, 7.0, "cloth top");
    let bow = |x: f32, z: f32, w: f32| Mesh::tube(&path(&[c(x + 0.10, -w, z - 0.05), c(x, -w * 0.85, z), c(x, 0.0, z + 0.006), c(x, w * 0.85, z), c(x + 0.10, w, z - 0.05)], 0.02), 0.010, 10);
    b.inner("top bows", bow(3.120, 0.995, 0.625).with(&bow(3.220, 1.000, 0.625)).with(&bow(3.320, 0.995, 0.610)).with(&bow(3.180, 1.060, 0.600)), Finish::Steel, 5.0, "cloth top");
    b.inner("top glass", Mesh::grid(12, 40, |s, t| c(3.120 + 0.220 * s, 0.420 * (t * 2.0 - 1.0), 0.992)).thick(0.004), Finish::Pane, 4.0, "cloth top");
    b.inner("top links ~", beam(&[c(2.930, 0.735, 0.900), c(3.060, 0.715, 0.950), c(3.200, 0.660, 0.955)], 0.008, 0.016).with(&beam(&[c(2.960, 0.722, 0.870), c(3.1405, 0.712, 0.940)], 0.007, 0.012)).with(&turned(c(2.940, 0.745, 0.895), -Vec3::X, &[[0.0, 0.020], [0.030, 0.020], [0.032, 0.0]], 24)), Finish::Black, 2.6, "cloth top");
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

/// The stitched cover buttoned over the folded top: low at the doors, rising behind the back seat,
/// and falling steeply to the bright strip behind.
fn top_cover(b: &mut Bench) {
    let o = &SHAPE;
    b.stage = 9;
    // `a` runs round the well from the left door over the tail to the right one, `s` from its edge
    // up over the shoulder and forward to the seats, then down behind them
    let cover = |s: f32, a: f32| {
        let v = a * 2.0 - 1.0;
        let q = brim(v.abs() * 0.93, 0.018);
        let edge = Vec2::new(q.x, q.y * v.signum());
        let front = Vec2::new(3.045 - 0.300 * ease(0.62, 1.0, v.abs()), edge.y * 0.965);
        let up = 0.160 * ease(1.0, 0.66, v.abs());
        let (wall, k) = (ease(-0.04, 0.38, s), ((s - 0.16) / 0.74).clamp(0.0, 1.0));
        let p = edge.lerp(front, 0.16 * wall + 0.92 * k * k * (1.6 - 0.6 * k));
        let low = belt(q.x) - 0.004;
        let crown = 0.014 * (1.0 - v * v) * wall + 0.0012 * (v * 11.0).sin() * wall * (1.0 - wall) * 4.0;
        let fall = 0.150 * ease(0.88, 1.0, s) * ease(1.0, 0.66, v.abs());
        o.c(p.x, p.y, low + up * (1.0 - (1.0 - wall).powf(1.35)) + crown - fall)
    };
    b.sheet("top cover", Mesh::grid(70, 170, cover).hem(0.003, 0.010, |_| true), Finish::Leather, 1.6, 5.0, &plastic());
    let seam: Vec<Vec3> = (6..=144).map(|i| cover(0.300, i as f32 / 150.0) + Vec3::Y * 0.0015).collect();
    b.rides("top cover seam", bead(&seam, 0.0030, 0.0022, false), Finish::Leather, 0.1, "top cover");
    b.weld("top cover", "body side ~", 0.07, 0.10, 0.6);
    b.weld("top cover", "top well", 0.16, 0.12, 0.6);
}

fn ends_of_it(b: &mut Bench, skin: &Mesh, front: &Mesh) {
    let soft = plastic();
    let o = &SHAPE;
    b.stage = 9;
    let dome = skin.keep(|p| headlamp(p) + 0.0008);
    let [at, along, across, out] = EYE;
    // the left lamp's own frame: along the oval, across it, and down into it
    let set = |u: f32, v: f32, deep: f32| at + along * 0.172 * u + across * 0.137 * v - out * deep;
    let clear = dome.keep(|p| headlamp(p) + 0.0125);
    b.sheet("headlamp ~", clear.clone().offset(0.0006).hem(0.0015, 0.014, |_| true), Finish::LampGlass, 3.0, 1.9, &soft);
    b.rides("headlamp ring ~", dome.drop(|p| headlamp(p) + 0.0125).offset(0.0016).hem(0.0012, 0.006, |_| true), Finish::Chrome, 0.1, "headlamp ~");
    let k = |p: Vec3| (headlamp(p) / -0.142).clamp(0.0, 1.0);
    b.rides("headlamp shell ~", dome.map(|p| p - out * (0.004 + 0.075 * k(p).powf(0.42))), Finish::Dial, 0.6, "headlamp ~");
    // the big reflector toward the wing, cut off on its inner side, and a small bar lamp beside it
    let bowl = Mesh::grid(24, 56, |s, t| {
        let (a, e) = (t * TAU).sin_cos();
        set(0.36 + 0.48 * e * s, 0.64 * a * s, 0.030 + 0.034 * (1.0 - s * s))
    }).flipped();
    b.rides("headlamp low bowl ~", bowl, Finish::Mirror, 0.2, "headlamp ~");
    b.rides("headlamp low bulb ~", turned(set(0.36, 0.0, 0.060), out, &[[0.0, 0.010], [0.016, 0.010], [0.026, 0.013], [0.034, 0.009], [0.036, 0.0]], 24), Finish::Chrome, 0.03, "headlamp ~");
    let rail: Vec<Vec3> = (0..=16).map(|i| { let e = -0.78 + 0.74 * i as f32 / 16.0; set(e, -0.10, 0.030) }).collect();
    b.rides("headlamp main bar ~", bead(&rail, 0.0150, 0.0080, false), Finish::Mirror, 0.1, "headlamp ~");
    b.rides("headlamp main bulb ~", blob(Vec3::splat(0.013)).moved(set(-0.60, -0.08, 0.020)), Finish::LampGlass, 0.02, "headlamp ~");
    let sweep: Vec<Vec3> = (0..=30).map(|i| { let a = -2.75 + 1.75 * i as f32 / 30.0; set(0.80 * a.cos(), 0.80 * a.sin(), 0.026) }).collect();
    b.rides("headlamp brow ~", bead(&sweep, 0.0090, 0.0030, false), Finish::Silver, 0.05, "headlamp ~");
    b.weld("headlamp ~", "front wing ~", 0.03, 0.07, 1.5);
    let lens = skin.keep(|p| tail_lamp(p) + 0.0008);
    b.sheet("tail lamp ~", lens.clone().offset(0.0026).hem(0.0020, 0.014, |_| true), Finish::RedLens, 3.0, 1.1, &soft);
    // inside: a white ground, a dark drop with the round lamp in it, and two clear windows
    let u = |p: Vec3| { let q = r(p); Vec2::new(q.y - 0.8 * (q.x - 3.9), q.z) };
    b.rides("tail lamp shell ~", lens.clone().offset(0.0006), Finish::White, 0.4, "tail lamp ~");
    let dark = |p: Vec3| poly(u(p), &[[0.868, 0.800], [0.850, 0.830], [0.800, 0.844], [0.700, 0.840], [0.610, 0.822], [0.640, 0.796], [0.690, 0.772], [0.790, 0.766], [0.850, 0.776]], 0.008);
    b.rides("tail lamp dark drop ~", lens.keep(dark).offset(0.0014), Finish::Red, 0.05, "tail lamp ~");
    b.rides("tail lamp round ~", lens.keep(|p| (u(p) - Vec2::new(0.792, 0.808)).length() - 0.021).offset(0.0020), Finish::White, 0.05, "tail lamp ~");
    let windows = |p: Vec3| poly(u(p), &[[0.455, 0.728], [0.600, 0.727], [0.612, 0.744], [0.480, 0.746]], 0.003).min(poly(u(p), &[[0.632, 0.876], [0.735, 0.872], [0.745, 0.886], [0.640, 0.889]], 0.003));
    b.rides("reversing lamp shell ~", lens.keep(|p| windows(p) - 0.002).offset(0.0030), Finish::Silver, 0.05, "tail lamp ~");
    b.rides("reversing lamp ~", lens.keep(windows).offset(0.0038), Finish::LampGlass, 0.05, "tail lamp ~");
    b.weld("tail lamp ~", "body side ~", 0.035, 0.06, 1.5);

    b.stage = 10;
    let on = "front bumper cover";
    b.rides("mouth backing", front.keep(|p| mouth(p) - 0.004).map(|p| p - Vec3::new(p.x * 0.05, 0.0, 0.040)).both(), Finish::Black, 0.5, on);
    let bars = |z: f32| bead(&(0..=60).map(|i| { let y = 0.715 * (i as f32 / 30.0 - 1.0); o.nose(y, z - 0.004 * (y / 0.6).powi(2), -0.014) }).collect::<Vec<_>>(), 0.0120, 0.0045, false);
    b.rides("mouth bars", [0.332f32, 0.376, 0.420].iter().fold(Mesh::default(), |g, z| g.with(&bars(*z))), Finish::Black, 0.8, on);
    b.rides("mouth posts", (-4..=4).fold(Mesh::default(), |g, i| { let y = 0.085 * i as f32; g.with(&bead(&(0..=8).map(|k| o.nose(y, 0.300 + 0.150 * k as f32 / 8.0, -0.024)).collect::<Vec<_>>(), 0.0040, 0.0040, false)) }), Finish::Black, 0.3, on);
    // lamps in the corners of the mouth: clear inside, amber outside
    let patch = |y0: f32, y1: f32, out: f32| Mesh::grid(8, 20, move |s, t| o.nose(y0 + (y1 - y0) * t, 0.409 + 0.028 * s, out)).flipped();
    b.rides("turn lamp back ~", patch(0.640, 0.742, -0.012), Finish::White, 0.05, on);
    b.rides("turn lamp ~", patch(0.703, 0.740, -0.005), Finish::AmberLens, 0.1, on);
    b.rides("day lamp ~", patch(0.642, 0.700, -0.005), Finish::LampGlass, 0.1, on);
    b.rides("front plate", boxed(o.nose(0.0, 0.520, 0.012), [0.152, 0.076, 0.0012], 0.001), Finish::White, 0.2, on);
    b.rides("front plate holder", boxed(o.nose(0.0, 0.520, 0.006), [0.160, 0.084, 0.005], 0.003), Finish::Black, 0.2, on);
    b.stage = 8;
    fam::bumper(b, o, "front", [[0.060, 0.0], [0.092, 0.36], [0.172, 0.59]], 0.455, [0.026, 0.054], 2.4, -0.032, "front rail ~", [0.150, 0.490]);
    b.weld(on, "front wing ~", 0.05, 0.08, 0.8);
    b.weld(on, "wheel arch liner ~", 0.07, 0.10, 0.5);
    b.bolt(on, "radiator support", c(0.120, 0.300, 0.610), 2.0);

    let on = "rear bumper cover";
    fam::bumper(b, o, "rear", [[4.195, 0.0], [4.175, 0.34], [4.115, 0.58]], 0.470, [0.024, 0.048], 1.7, 0.0, "tail wall", [4.110, 0.450]);
    b.weld(on, "rear bumper beam", 0.13, 0.16, 1.0);
    b.weld(on, "body side ~", 0.05, 0.08, 0.8);
    b.weld(on, "tail panel", 0.05, 0.08, 0.8);
    b.stage = 10;
    b.rides("rear plate", boxed(o.tail(0.0, 0.504, 0.004), [0.152, 0.076, 0.0012], 0.001), Finish::White, 0.2, on);
    b.rides("plate lamps", boxed(o.tail(0.080, 0.588, -0.004), [0.026, 0.005, 0.010], 0.004).with(&boxed(o.tail(-0.080, 0.588, -0.004), [0.026, 0.005, 0.010], 0.004)), Finish::LampGlass, 0.1, on);
    let red = |p: Vec3| { let q = r(p); if q.x < 3.6 { 1.0 } else { poly(Vec2::new(q.y, q.z), &[[0.545, 0.422], [0.560, 0.452], [0.786, 0.420], [0.792, 0.396], [0.770, 0.390]], 0.004) } };
    b.rides("rear reflector backing ~", skin.keep(red).offset(0.0016), Finish::White, 0.05, on);
    b.rides("rear reflector ~", skin.keep(red).offset(0.0028).hem(0.001, 0.003, |_| true), Finish::RedLens, 0.1, on);
    b.rides("fuel door", Mesh::grid(16, 40, |s, t| { let w = Vec2::from_angle(t * TAU) * s; o.side(3.500 + 0.080 * w.x, 0.790 + 0.078 * w.y, 0.0020 + 0.0010 * (1.0 - s.powi(8))) }).mirrored(), Finish::Paint, 0.2, "body side right");
    // a raised blade along the sill with a bright band on it, cut where the door ends
    let blade = |x0: f32, x1: f32, a: f32| Mesh::grid(50, 12, move |s, t| { let x = x0 + (x1 - x0) * s; let z = 0.276 + 0.016 * (x - 1.45) / 1.45; o.side(x, z + 0.052 * t, 0.002 + 0.016 * ease(0.0, 0.25, t) * ease(1.06, 0.55, t) * ease(-0.02 + a, 0.05 + a, s * (x1 - x0)) ) }).hem(0.002, 0.003, |_| true);
    let band = |x0: f32, x1: f32| bead(&(0..=40).map(|i| { let x = x0 + (x1 - x0) * i as f32 / 40.0; o.side(x, 0.304 + 0.016 * (x - 1.45) / 1.45, 0.0150) }).collect::<Vec<_>>(), 0.0035, 0.0095, false);
    b.rides("door blade ~", blade(1.420, 2.588, 0.02), Finish::Paint, 0.6, "door ~");
    b.rides("door blade band ~", band(1.490, 2.584), Finish::Chrome, 0.2, "door ~");
    b.rides("sill blade ~", blade(2.594, 2.880, -0.1), Finish::Paint, 0.2, "body side ~");
    b.rides("sill blade band ~", band(2.598, 2.850), Finish::Chrome, 0.1, "body side ~");
    b.rides("nose roundel", turned(Vec3::ZERO, Vec3::Z, &[[0.0, 0.054], [0.004, 0.0535], [0.006, 0.050], [0.004, 0.047], [0.0045, 0.0]], 60).turned(Quat::from_rotation_x(-0.72)).moved(o.nose(0.0, 0.742, 0.001)), Finish::Chrome, 0.1, "hood");
    let amber = |p: Vec3| { let q = r(p); if q.x > 0.8 || q.y < 0.6 { 1.0 } else { poly(Vec2::new(q.x, q.z), &[[0.432, 0.457], [0.460, 0.457], [0.512, 0.576], [0.472, 0.576]], 0.004) } };
    b.rides("side marker backing ~", skin.keep(amber).offset(0.0014), Finish::White, 0.02, "front bumper cover");
    b.rides("side marker ~", skin.keep(amber).offset(0.0028).hem(0.001, 0.003, |_| true), Finish::AmberLens, 0.05, "front bumper cover");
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
    let (rim, _) = crate::works::steel_wheel(0.2160, 0.084, 8, [0.0240, 0.0115], 5);
    let face = [[0.0, 0.060], [0.096, 0.060], [0.104, 0.064], [0.118, 0.069], [0.150, 0.070], [0.188, 0.070], [0.198, 0.074], [0.207, 0.080], [0.2140, 0.080], [0.2160, 0.074]];
    let plate = fam::wheel_cover(&face, 24, [0.126, 0.192, 0.42, 0.50]);
    let dome = turned(Vec3::ZERO, Vec3::X, &[[0.058, 0.1010], [0.066, 0.1000], [0.078, 0.0930], [0.088, 0.0790], [0.094, 0.0600], [0.0950, 0.0370], [0.0920, 0.0345], [0.0920, 0.0]], 72);
    let mark = turned(Vec3::ZERO, Vec3::X, &[[0.0921, 0.0335], [0.0950, 0.0330], [0.0955, 0.0300], [0.0935, 0.0280], [0.0935, 0.0]], 48);
    fam::wheels(b, o, "rear axle", &rim, Finish::Black, &[("cover", &plate, Finish::Alloy), ("dome", &dome, Finish::Chrome), ("mark", &mark, Finish::Steel)], [10.0, 9.0]);
    b.stage = 5;
    let (rim, _) = crate::works::steel_wheel(0.2045, 0.060, 8, [0.0230, 0.0110], 5);
    b.lump("spare wheel", Tyre { r: 0.310, wide: 0.150, bead: 0.2045, hub: 0.310, blocks: false }.mesh().with(&rim).turned(Quat::from_rotation_z(PI * 0.5)).map(|p| Vec3::new(p.x * 0.84, p.y * 0.8, p.z * 0.84)).moved(c(3.660, 0.0, 0.355)), Finish::Tyre, 13.0, "spare wheel");
    b.bolt("spare wheel", "boot floor", c(3.660, 0.180, 0.300), 6.0);
}

fn inside(b: &mut Bench) {
    let soft = plastic();
    let o = &SHAPE;
    b.stage = 5;
    fam::folding_chair(b, o, &Chair { x: 2.120, y: 0.365, h: 0.560, floor: 0.272, wide: 0.258, tall: 0.580, bolster: 0.042, ribs: 0.003, cloth: Finish::Leather }, false);
    for (i, x) in BONES.seats.into_iter().enumerate() {
        b.bolt("front seat runners ~", &format!("floor crossmember {}", i + 1), c(x, 0.300, 0.285), 12.0);
    }
    fam::whole_bench(b, o, 2.790, 0.600, [0.420, 0.400, 0.520], &[-0.29, 0.29], Finish::Leather);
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

    for p in b.parts.iter_mut().filter(|p| p.name.starts_with("front seat shell")) {
        p.finish = Finish::Leather;
    }

    // dash: a flat face in the body's colour from door to door, a round hood for the dials on it
    let prof = Curve::new(&[[1.270, 0.985], [1.400, 1.000], [1.530, 0.998], [1.640, 0.984], [1.680, 0.960], [1.684, 0.930], [1.672, 0.780], [1.676, 0.740], [1.640, 0.680], [1.560, 0.640], [1.470, 0.625]]);
    let bend = |y: f32| 0.040 * (y / 0.72f32).powi(4);
    b.sheet("dash", Mesh::grid(60, 120, |s, t| {
        let [x, z] = prof.at(prof.len() * s);
        let y = 0.725 * (t * 2.0 - 1.0);
        c(x - bend(y), y, z - 0.010 * (y / 0.72).powi(4))
    }), Finish::Carpet, 3.0, 13.0, &soft);
    b.weld("dash", "scuttle box", 0.13, 0.14, 4.0);
    b.bolt("dash", "hinge post ~", c(1.490, 0.730, 0.860), 8.0);
    let front = |u: f32, v: f32| c(glide(&[[0.625, 1.470], [0.640, 1.560], [0.680, 1.640], [0.740, 1.676], [0.780, 1.674], [0.850, 1.680], [0.960, 1.684]], v) - bend(u), -u, v);
    let on = Face(&front);
    b.rides("dash face", on.lid([0.0, 0.868], [0.700, 0.078], 0.045, 0.008), Finish::Paint, 2.6, "dash");
    // the hood: a short oval barrel, longer above than below
    let (hw, hh) = (0.158, 0.080);
    let oval = |k: f32, a: f32, x: f32| c(x, 0.365 + hw * k * a.cos(), 0.930 + hh * k * a.sin());
    b.rides("dial hood", Mesh::grid(10, 90, |s, t| { let a = t * TAU; oval(1.0 + 0.03 * s, a, 1.660 + (0.052 + 0.030 * a.sin()) * s + 0.012) }).thick(0.006), Finish::Carpet, 0.9, "dash");
    b.rides("dial panel", Mesh::grid(8, 90, |s, t| oval(1.01 * s.max(0.001), t * TAU, 1.692)), Finish::Dial, 0.8, "dash");
    let face = |u: f32, v: f32| c(1.6935, -u, v);
    let face = Face(&face);
    b.rides("dial rings", [[-0.365f32, 0.932, 0.0640], [-0.473, 0.926, 0.0400], [-0.257, 0.926, 0.0400]].iter().fold(Mesh::default(), |g, k| { let (p, n) = face.spot(k[0], k[1]); g.with(&turned(p, n, &[[0.0, k[2]], [0.006, k[2] * 0.995], [0.007, k[2] * 0.975], [0.001, k[2] * 0.955]], 64)) }), Finish::Silver, 0.1, "dash");
    gear::dials(b, "dash", &face, &[
        Gauge { mid: [-0.365, 0.932], r: 0.0575, sweep: ROUND, marks: 9, fine: 3, words: &["0", "20", "40", "60", "80", "100", "120", "140", "160"], red: 2.0, hand: 0.0 },
        Gauge { mid: [-0.473, 0.926], r: 0.0350, sweep: ROUND, marks: 9, fine: 1, words: &["0", "1", "2", "3", "4", "5", "6", "7", "8"], red: 0.80, hand: 0.0 },
        Gauge { mid: [-0.257, 0.926], r: 0.0350, sweep: [PI, 0.0], marks: 5, fine: 1, words: &["0", "", "1/2", "", "1"], red: 2.0, hand: 0.70 },
    ]);
    b.rides("dash middle", on.lid([0.0, 0.868], [0.166, 0.066], 0.014, 0.014), Finish::Black, 1.4, "dash");
    b.rides("dash middle frame", on.frame([0.0, 0.868], [0.170, 0.070], 0.018, 0.0055, 0.019), Finish::Silver, 0.2, "dash");
    let mid = |u: f32, v: f32| front(u, v) - Vec3::Z * 0.0145;
    let mid = Face(&mid);
    gear::vents(b, "dash", &mid, Finish::Chrome, &[[-0.133, 0.868, 0.026, 0.056], [0.133, 0.868, 0.026, 0.056]]);
    b.rides("radio", mid.lid([0.0, 0.868], [0.098, 0.059], 0.006, 0.005), Finish::Black, 1.6, "dash");
    b.rides("radio display", mid.lid([0.0, 0.878], [0.062, 0.037], 0.003, 0.0062), Finish::Dial, 0.05, "dash");
    b.rides("radio slot", mid.lid([0.0, 0.921], [0.060, 0.0016], 0.001, 0.0060), Finish::Dial, 0.01, "dash");
    b.rides("radio key frames", mid.frame([-0.081, 0.880], [0.0135, 0.031], 0.004, 0.0016, 0.0085).with(&mid.frame([0.081, 0.880], [0.0135, 0.031], 0.004, 0.0016, 0.0085)), Finish::Silver, 0.05, "dash");
    let dots = [-0.075f32, 0.0, 0.075].iter().fold(Mesh::default(), |g, u| { let (p, n) = mid.spot(*u, 0.8235); g.with(&turned(p, n, &[[0.004, 0.0105], [0.013, 0.0100], [0.015, 0.0080], [0.015, 0.0]], 36)) });
    b.rides("radio keys", gear::row(&mid, [-0.081, 0.900], [-0.081, 0.860], 3, [0.0115, 0.0090], 0.0085).with(&gear::row(&mid, [0.081, 0.900], [0.081, 0.860], 3, [0.0115, 0.0090], 0.0085)).with(&gear::row(&mid, [-0.037, 0.8235], [0.037, 0.8235], 2, [0.018, 0.0060], 0.0075)).with(&dots), Finish::Dial, 0.2, "dash");
    // before the passenger: a lid in the same paint with a bright handle, and one in black below
    b.rides("glove lid", on.lid([0.410, 0.868], [0.150, 0.058], 0.018, 0.012), Finish::Paint, 1.1, "dash");
    b.rides("glove lid handle", on.lid([0.320, 0.866], [0.026, 0.0085], 0.0075, 0.018), Finish::Chrome, 0.1, "dash");
    b.rides("lower glove lid", on.lid([0.420, 0.735], [0.215, 0.036], 0.014, 0.008), Finish::Carpet, 1.1, "dash");
    b.rides("knee panel", on.lid([-0.420, 0.735], [0.205, 0.036], 0.014, 0.007).with(&on.lid([-0.545, 0.742], [0.052, 0.022], 0.008, 0.011)), Finish::Carpet, 0.9, "dash");
    let end = |u: f32, v: f32| front(u, v) - Vec3::Z * 0.008;
    let end = Face(&end);
    for (side, u) in [("left", -0.638f32), ("right", 0.632)] {
        let [r, l, d] = gear::puff(&end, [u, 0.868], 0.045, 6);
        b.rides(&format!("end vent ring {side}"), r, Finish::Chrome, 0.1, "dash");
        b.rides(&format!("end vent {side}"), l, Finish::Black, 0.2, "dash");
        b.rides(&format!("end vent throat {side}"), d, Finish::Dial, 0.05, "dash");
    }
    let (p, n) = end.spot(-0.556, 0.888);
    b.rides("lamp switch ring", turned(p, n, &[[0.0, 0.0235], [0.004, 0.0230], [0.005, 0.0205], [0.003, 0.0195]], 48), Finish::Chrome, 0.05, "dash");
    b.rides("lamp switch", end.knob([-0.556, 0.888], 0.0175, 0.016, PI * 0.5).0.with(&gear::row(&end, [-0.566, 0.832], [-0.546, 0.832], 2, [0.0085, 0.0080], 0.006)), Finish::Black, 0.1, "dash");
    // warm air has its own panel below, with a row of keys under the knobs
    b.rides("heater panel", boxed(c(1.668, 0.0, 0.728), [0.112, 0.060, 0.030], 0.012), Finish::Black, 1.0, "dash");
    let low = |u: f32, v: f32| c(1.698, -u, v);
    let low = Face(&low);
    gear::knobs(b, "dash", &low, &[[-0.070, 0.746, 0.0205, PI * 0.80], [0.0, 0.746, 0.0205, PI * 0.5], [0.070, 0.746, 0.0205, PI * 0.35]]);
    b.rides("heater keys", gear::row(&low, [-0.084, 0.696], [-0.028, 0.696], 3, [0.0125, 0.0085], 0.005).with(&gear::row(&low, [0.028, 0.696], [0.084, 0.696], 3, [0.0125, 0.0085], 0.005)), Finish::Dial, 0.1, "dash");
    b.rides("hazard switch", low.lid([0.0, 0.696], [0.0125, 0.0085], 0.002, 0.006), Finish::Red, 0.03, "dash");
    b.rides("console", gear::console(c, &[[1.655, 0.690], [1.690, 0.655], [1.715, 0.580], [1.760, 0.490], [1.850, 0.440], [2.000, 0.425], [2.180, 0.430], [2.270, 0.490], [2.340, 0.545], [2.500, 0.550], [2.530, 0.520]], [0.108, 0.098], 0.130), Finish::Carpet, 3.0, "front floor");
    b.rides("cup holders", [0.0f32, 0.090].iter().fold(Mesh::default(), |g, d| g.with(&turned(c(2.040 + d, 0.0, 0.420), Vec3::Y, &[[0.0, 0.0], [0.0, 0.034], [0.010, 0.037], [0.014, 0.041], [0.010, 0.043]], 32))), Finish::Black, 0.2, "front floor");
    let k = c(1.880, 0.0, 0.436);
    b.rides("gear lever", rod(k, k + Vec3::new(0.0, 0.110, -0.012), 0.0075).with(&boxed(k + Vec3::new(0.0, 0.132, -0.012), [0.019, 0.026, 0.025], 0.016)), Finish::Black, 0.6, "front floor");
    b.rides("gear gaiter", turned(k - Vec3::Y * 0.002, Vec3::new(0.0, 1.0, -0.10), &[[0.0, 0.046], [0.014, 0.040], [0.030, 0.034], [0.038, 0.034], [0.056, 0.024], [0.074, 0.018], [0.100, 0.012]], 32), Finish::Rubber, 0.2, "front floor");
    let deck = |u: f32, v: f32| c(1.880 - v, -u, 0.4385);
    b.rides("gear gate", Face(&deck).frame([0.0, 0.0], [0.056, 0.066], 0.022, 0.008, 0.010), Finish::Silver, 0.2, "front floor");
    b.rides("hand brake", Mesh::tube(&path(&[c(2.330, 0.040, 0.545), c(2.240, 0.040, 0.590), c(2.090, 0.040, 0.600)], 0.02), 0.014, 16), Finish::Black, 0.9, "front floor");
    // three spokes, the lower one split, and a rim cut flat at the bottom
    fam::kick_trim(b, &SHAPE, &BONES);
    gear::steer(b, &gear::Helm {
        mid: c(1.840, 0.365, 0.880),
        axis: Vec3::new(0.0, 0.42, -0.91),
        wheel: Wheel { r: 0.186, grip: [0.0150, 0.0160], pad: &[[0.0, 0.066], [0.030, 0.061], [0.054, 0.042], [0.066, 0.012], [0.063, -0.022], [0.045, -0.050], [0.022, -0.063], [0.0, -0.066]], swell: 0.016, spokes: &[([0.050, 0.010], [0.187, 0.004], [0.031, 0.036]), ([0.028, -0.048], [0.052, -0.166], [0.012, 0.020])] },
        flat: 0.160,
        skins: [Finish::Black, Finish::Black],
        foot: c(1.490, 0.365, 0.700),
        toe: c(1.190, 0.340, 0.340),
    }, |b, on| {
        let both = |f: &dyn Fn(f32) -> Mesh| f(1.0).with(&f(-1.0));
        b.inner("steering wheel key frames", both(&|s| on.frame([0.112 * s, 0.008], [0.027, 0.025], 0.008, 0.003, 0.0150)), Finish::Silver, 0.05, "steering wheel");
        let high = |u: f32, v: f32| { let (p, n) = on.spot(u, v); p + n * 0.0110 };
        let high = Face(&high);
        b.inner("steering wheel keys", both(&|s| high.lid([0.112 * s, 0.008], [0.0240, 0.0220], 0.006, 0.0020).with(&high.lid([0.112 * s, 0.008], [0.0085, 0.0075], 0.003, 0.0035)).with(&high.lid([0.112 * s, 0.0235], [0.0160, 0.0040], 0.002, 0.0032)).with(&high.lid([0.112 * s, -0.0075], [0.0160, 0.0040], 0.002, 0.0032))), Finish::Dial, 0.1, "steering wheel");
        b.inner("steering wheel trim", on.lid([0.0, -0.133], [0.026, 0.0045], 0.003, 0.0100), Finish::Silver, 0.05, "steering wheel");
    });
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
    // the bones behind the headlamps are pressed back to clear them
    for p in b.parts.iter_mut().filter(|p| ["apron", "upper rail", "wheel arch liner", "radiator support"].iter().any(|n| p.name.starts_with(n))) {
        p.mesh = std::mem::take(&mut p.mesh).map(|p| {
            let out = EYE[3] * Vec3::new(p.x.signum(), 1.0, 1.0);
            let deep = (p - EYE[0] * Vec3::new(p.x.signum(), 1.0, 1.0)).dot(out);
            p - out * (deep + 0.115).max(0.0) * ease(0.060, 0.010, headlamp(p))
        });
    }
    works(&mut b);
    inside(&mut b);
    panels(&mut b);
    joints(&mut b);
    // folds about 0.34 m at the wall; cars like this one were measured at 0.26 to 0.39
    fam::stiffen(&mut b, 2.0, 2.0);
    b.done()
}
