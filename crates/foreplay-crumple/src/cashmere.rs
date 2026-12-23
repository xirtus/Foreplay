// SPDX-License-Identifier: MPL-2.0
//! Cashmere: a big hand-built British convertible of the late sixties. A temple of bright slats
//! at the front, two pairs of lamps in bright cowls, a waist that rises over the rear wheels,
//! burr walnut, cream hide and a roof folded under its cover.

use crate::farm::seat;
use crate::kit::{Bench, Car, Drives, Finish, Piece, Trim, Tyre, at, blob, boxed, coil, ellipse, laminated, metal, resample, rod, toughened, turned};
use crate::outfit::{Dials, arms, battery, casing, corners, cross_rib, exhaust, floor, helm, hoop, pedals, post, radiator, round_lamp, servo, settle, skin_of, steering_gear, wall, wheel_box, wheels};
use crate::rig::Fix;
use crate::shape::{Mesh, ease, path};
use crate::works::{bead, beam, bench_seat, glide, rim_of, smooth_max, steel_wheel, vee_eight};
use bevy_math::{Quat, Vec2, Vec3};
use std::f32::consts::{PI, TAU};

pub const CAR: Car = Car {
    name: "cashmere",
    trim: Trim { paint: [0.045, 0.085, 0.185], second: [0.80, 0.77, 0.68], metal: 0.25, seats: [0.80, 0.73, 0.58], carpet: [0.05, 0.07, 0.13] },
    weighs: 2180.0,
    drives: Drives { low: false, top_speed: 52.0, to_sixty: 10.2, grip: 0.82, front_drive: 0.0, redline_rpm: 4600.0, drag_area: 1.10, spring: 30_000.0 },
    make,
};

const REAR: f32 = 3.050;
const TRACK: f32 = 1.460;
const TYRE: Tyre = Tyre { r: 0.355, wide: 0.208, bead: 0.190, hub: 0.342, blocks: false };
/// Half a shut line.
const GAP: f32 = 0.0026;
/// Where the doors begin and end.
const DOOR: [f32; 2] = [0.795, 2.115];

/// The top of the wings from the lamps to the tail.
fn crest(u: f32) -> f32 {
    glide(&[[-0.85, 0.838], [-0.70, 0.862], [-0.40, 0.894], [0.0, 0.921], [0.5, 0.945], [0.8, 0.957], [1.5, 0.966], [2.1, 0.974], [2.4, 0.987], [2.8, 0.994], [3.3, 0.982], [3.8, 0.946], [4.12, 0.908], [4.35, 0.872]], u)
}

/// The ridge down the middle: hood, then the lid of the boot.
fn middle(u: f32) -> f32 {
    glide(&[[-0.85, 0.958], [-0.60, 0.975], [0.0, 1.002], [0.5, 1.018], [0.9, 1.014], [1.5, 0.990], [2.8, 0.988], [3.3, 0.982], [3.7, 0.956], [4.0, 0.915], [4.25, 0.862]], u)
}

/// How high the skin stands at a place seen from above: a hood shaped like the grille it starts
/// from, a valley, and the crown of the wing.
fn top(u: f32, y: f32) -> f32 {
    let y = y.abs();
    let fall = glide(&[[-0.80, 0.092], [-0.40, 0.062], [0.0, 0.032], [0.6, 0.012], [2.0, 0.008], [3.0, 0.006], [4.3, 0.006]], u);
    let how = 1.35 + 0.65 * ease(-0.75, 0.4, u);
    let hood = middle(u) - fall * (y / 0.305).powf(how);
    let wing = crest(u) - glide(&[[-0.8, 0.90], [0.0, 0.70], [0.8, 0.30], [3.0, 0.45], [4.2, 0.60]], u) * (y - 0.705).powi(2);
    smooth_max(hood, wing, 0.045)
}

fn front_arch(p: Vec3) -> f32 {
    let q = Vec2::new((-p.z + 0.012) / 0.392, (p.y - 0.300) / 0.352);
    ((q.x.abs().powf(2.2) + q.y.max(0.0).powf(2.2)).powf(1.0 / 2.2) - 1.0) * 0.36
}

fn rear_arch(p: Vec3) -> f32 {
    let q = Vec2::new((-p.z - REAR - 0.005) / 0.400, (p.y - 0.300) / 0.322);
    ((q.x.abs().powf(2.4) + q.y.max(0.0).powf(2.4)).powf(1.0 / 2.4) - 1.0) * 0.34
}

/// How far out the side stands.
fn side(u: f32, h: f32) -> f32 {
    let wide = glide(&[[-0.85, 0.868], [-0.60, 0.888], [-0.20, 0.905], [0.4, 0.912], [1.5, 0.913], [2.2, 0.912], [2.8, 0.916], [3.4, 0.903], [3.9, 0.872], [4.3, 0.828]], u);
    let tuck = glide(&[[0.18, 0.105], [0.30, 0.058], [0.45, 0.020], [0.58, 0.002], [0.66, 0.0], [0.74, 0.006], [0.82, 0.020], [0.92, 0.046], [1.02, 0.080]], h);
    // a pressed lip round each wheel
    let p = at(u, 0.0, h);
    let lip = |d: f32| 0.0095 * (-((d - 0.020) / 0.017).powi(2)).exp();
    wide - tuck + if h > 0.31 { lip(front_arch(p)) + lip(rear_arch(p)) } else { 0.0 }
}

/// Where the nose stands, seen from above.
fn nose(y: f32) -> f32 {
    glide(&[[0.0, -0.762], [0.42, -0.766], [0.62, -0.760], [0.76, -0.735], [0.86, -0.675], [0.95, -0.56]], y.abs())
}

fn tail(y: f32, h: f32) -> f32 {
    glide(&[[0.0, 4.188], [0.45, 4.181], [0.70, 4.150], [0.80, 4.112], [0.90, 4.01]], y.abs()) + glide(&[[0.38, -0.035], [0.52, -0.004], [0.62, 0.0], [0.72, -0.002], [0.82, -0.016], [0.92, -0.050]], h)
}

/// The whole body as one signed distance; what is left out of it is cut away later.
fn body(p: Vec3) -> f32 {
    let (u, y, h) = (-p.z, p.x.abs(), p.y);
    let e = 0.004;
    let slope = Vec2::new(top(u, y + e) - top(u, y - e), top(u + e, y) - top(u - e, y)).length() / (2.0 * e);
    let over = (h - top(u, y)) / (1.0 + slope * slope).sqrt();
    let flank = (y - side(u, h)) * 0.98;
    let r = glide(&[[-0.8, 0.125], [0.0, 0.110], [0.9, 0.070], [2.0, 0.060], [2.8, 0.085], [4.2, 0.095]], u);
    let shell = smooth_max(over, flank, r);
    let front = smooth_max(shell, nose(y) + 0.07 * (h - 0.62) - u, 0.085);
    smooth_max(front, (u - tail(y, h)) * 0.95, 0.060)
}

fn band(a: f32, b: f32, x: f32) -> f32 {
    (a - x).max(x - b)
}

/// The lower edge of the sides.
fn hem_line(u: f32) -> f32 {
    glide(&[[-0.85, 0.415], [-0.44, 0.360], [0.40, 0.288], [0.80, 0.282], [2.60, 0.282], [3.45, 0.325], [3.90, 0.380], [4.30, 0.430]], u)
}

/// The hole the people sit in, seen from above.
fn hole(p: Vec3) -> f32 {
    corners(Vec2::new(-p.z, p.x.abs()), &[[0.800, -0.5], [0.805, 0.42], [0.855, 0.655], [0.955, 0.745], [2.86, 0.745], [2.965, 0.66], [2.99, -0.5]], 0.025).max(0.86 - p.y)
}

/// Where the hood opens: narrow at the grille, wide at the screen.
fn lid_half(u: f32) -> f32 {
    glide(&[[-0.80, 0.345], [-0.50, 0.385], [0.0, 0.520], [0.45, 0.630], [0.70, 0.665]], u)
}

fn lid(p: Vec3) -> f32 {
    let (u, y) = (-p.z, p.x.abs());
    (y - lid_half(u)).max(u - 0.545 - 0.16 * (y / 0.66).powi(2)).max(0.79 - p.y)
}

/// The lid of the boot, over the edge and a hand's breadth down.
fn deck(p: Vec3) -> f32 {
    let (u, y) = (-p.z, p.x.abs());
    let half = 0.640 - 0.045 * ease(3.6, 4.15, u);
    let plan = corners(Vec2::new(u, y), &[[3.350, -0.5], [3.350, half - 0.05], [4.60, half - 0.05], [4.60, -0.5]], 0.05);
    plan.max(if u > 3.9 { corners(Vec2::new(y, p.y), &[[-0.5, 1.2], [-0.5, 0.785], [half - 0.045, 0.785], [half - 0.045, 1.2]], 0.045) } else { -1.0 })
}

/// The tail lamp on its corner, round which it is measured.
fn tail_lamp(p: Vec3) -> f32 {
    let w = p.x.abs() + p.z + 4.12;
    // broad at the top, drawn in toward the bumper
    corners(Vec2::new(w, p.y), &[[0.792, 0.622], [0.842, 0.618], [0.888, 0.700], [0.900, 0.822], [0.752, 0.834], [0.760, 0.720]], 0.026).max(3.8 + p.z)
}

/// The turn lamp on the corner of the front wing.
fn turn_lamp(p: Vec3) -> f32 {
    let w = p.x.abs() - p.z + 0.72;
    corners(Vec2::new(w, p.y), &[[0.838, 0.690], [0.852, 0.680], [0.866, 0.690], [0.868, 0.772], [0.836, 0.772]], 0.034).max(-p.z + 0.45)
}

fn lay(u: f32, y: f32, h: f32, off: f32) -> Vec3 {
    settle(&body, at(u, y, h), off)
}

fn panels(b: &mut Bench) {
    let mild = metal(1.95e8, 3.3e8, 0.75);
    let fold = |m: Mesh, r: f32, d: f32| m.hem(r, d, |p| p.x.abs() > 1e-4);
    let skin = skin_of(body, at(4.26, 0.0, 0.26), at(-0.84, 0.96, 1.06), 0.017, 0.0005);
    let under = |p: Vec3| p.y - hem_line(-p.z);
    let mouth = |p: Vec3| (p.x.abs() - 0.316).max(-p.z + 0.708);
    let s = skin.drop(front_arch).drop(rear_arch).drop(under).drop(hole).drop(mouth);
    let (hood, s) = (s.keep(|p| lid(p) + GAP), s.drop(|p| lid(p) - GAP));
    let (boot, s) = (s.keep(|p| deck(p) + GAP), s.drop(|p| deck(p) - GAP));
    let (rear_lens, s) = (s.keep(tail_lamp), s.drop(tail_lamp));
    let (turn, s) = (s.keep(turn_lamp), s.drop(turn_lamp));
    // behind the cowls of the headlamps
    let s = s.drop(|p| cowl(p, 0.72).max(-p.z + 0.60) + 0.016);
    let across = |p: Vec3, a: f32, z: f32| band(a + GAP, z - GAP, -p.z);
    let wrap = |p: Vec3| p.x.abs() - 0.760;
    b.stage = 7;
    b.sheet("front wing ~", fold(s.keep(|p| across(p, -3.0, DOOR[0]).max(GAP - wrap(p).max(0.50 + p.z))), 0.0022, 0.016), Finish::Paint, 1.1, 26.0, &mild);
    b.stage = 2;
    b.sheet("scuttle panel", fold(s.keep(|p| across(p, 0.50, 1.10).max(wrap(p) + GAP)), 0.002, 0.012).both(), Finish::Paint, 1.0, 7.0, &mild);
    let half = |p: Vec3| 0.700 - p.x.abs();
    let rear = |p: Vec3| across(p, DOOR[1], 9.0);
    b.sheet("quarter panel ~", fold(s.keep(|p| rear(p).max(half(p).min(2.90 + p.z))), 0.0022, 0.016), Finish::Paint, 1.1, 34.0, &mild);
    b.sheet("tail panel", fold(s.keep(|p| (2.90 + p.z).max(-half(p))), 0.002, 0.012).both(), Finish::Paint, 1.0, 9.0, &mild);
    b.stage = 6;
    let door = s.keep(|p| across(p, DOOR[0], DOOR[1]).max(if -p.z < 1.10 { GAP - wrap(p) } else { -1.0 }));
    b.sheet("door ~", fold(door, 0.0022, 0.022), Finish::Paint, 1.1, 38.0, &mild);
    b.stage = 9;
    b.sheet("hood", fold(hood.clone(), 0.0022, 0.016).both(), Finish::Paint, 1.1, 27.0, &mild);
    let brace = |p: Vec3| {
        let (u, y) = (-p.z, p.x.abs());
        (-(lid(p) + 0.075)).min((y - (0.06 + 0.44 * ((u + 0.68) / 1.20).abs())).abs() - 0.040).max(lid(p) + 0.014).max(-0.66 - u)
    };
    b.sheet("hood frame", hood.offset(-0.017).keep(brace).hem(0.004, 0.006, |p| p.x.abs() > 1e-4).both(), Finish::Under, 0.8, 10.0, &mild);
    // a bright line along the ridge
    let ridge: Vec<Vec3> = (0..=80).map(|i| lay(-0.690 + 1.225 * i as f32 / 80.0, 0.0, 1.0, 0.0015)).collect();
    b.rides("hood line", bead(&ridge, 0.0050, 0.0035, false), Finish::Chrome, 0.4, "hood");
    b.stage = 6;
    b.sheet("boot lid", fold(boot.clone(), 0.0022, 0.016).both(), Finish::Paint, 1.1, 24.0, &mild);
    b.sheet("boot lid frame", boot.offset(-0.017).keep(|p| (-(deck(p) + 0.080)).min(p.x.abs() - 0.035).max(deck(p) + 0.014)).hem(0.004, 0.006, |p| p.x.abs() > 1e-4).both(), Finish::Under, 0.8, 9.0, &mild);
    // lamps let into the corners, amber over red behind
    let ringed = |m: &Mesh, out: Vec3| Mesh::sweep(&rim_of(m, 220), &ellipse(0.0065, 0.0065, 12), true, true, move |_| out, |_| 1.0);
    let back = Vec3::new(1.0, 0.0, -1.0).normalize();
    let glass = rear_lens.clone().offset(0.009);
    let cut = |p: Vec3| p.y - 0.738;
    b.rides("tail lamp ~", glass.keep(|p| cut(p) + 0.0008), Finish::RedLens, 0.5, "quarter panel ~");
    b.rides("tail turn lamp ~", glass.drop(|p| cut(p) - 0.0008), Finish::AmberLens, 0.5, "quarter panel ~");
    b.rides("tail lamp reflector ~", rear_lens.clone().offset(-0.022), Finish::Mirror, 0.4, "quarter panel ~");
    b.rides("tail lamp frame ~", ringed(&rear_lens.clone().offset(0.004), back), Finish::Chrome, 0.5, "quarter panel ~");
    b.stage = 7;
    b.rides("turn lamp ~", turn.clone().offset(0.007), Finish::AmberLens, 0.3, "front wing ~");
    b.rides("turn lamp reflector ~", turn.clone().offset(-0.018), Finish::Mirror, 0.2, "front wing ~");
    b.rides("turn lamp frame ~", ringed(&turn.clone().offset(0.003), Vec3::new(1.0, 0.0, 1.0).normalize()), Finish::Chrome, 0.3, "front wing ~");
}

/// The outline of the bright cowl round a pair of headlamps, at height `h` of its middle.
fn cowl(p: Vec3, h: f32) -> f32 {
    corners(Vec2::new(p.x.abs(), p.y - h), &[[0.398, -0.030], [0.430, -0.056], [0.612, -0.056], [0.650, -0.020], [0.654, 0.018], [0.615, 0.048], [0.400, 0.048]], 0.042)
}

/// The grille's outline: upright sides under a low gable.
fn temple(p: Vec3, by: f32) -> f32 {
    corners(Vec2::new(p.x, p.y), &[[-0.300 + by, 0.505 + by], [0.300 - by, 0.505 + by], [0.300 - by, 0.888 - by], [0.0, 0.984 - 1.05 * by], [-0.300 + by, 0.888 - by]], 0.002)
}

/// The front of the bumper seen from above, from the middle round to the wheel.
fn front_line(h: f32, off: f32) -> Vec<Vec3> {
    path(&[at(-0.858 - off, 0.0, h), at(-0.856 - off, 0.35, h), at(-0.842 - off, 0.62, h), at(-0.805 - off, 0.79, h), at(-0.735, 0.893 + off, h + 0.004), at(-0.62, 0.926 + off, h + 0.010), at(-0.46, 0.934 + off, h + 0.018)], 0.012)
}

fn rear_line(h: f32) -> Vec<Vec3> {
    path(&[at(4.289, 0.0, h), at(4.285, 0.35, h), at(4.267, 0.60, h), at(4.227, 0.76, h), at(4.152, 0.862, h + 0.002), at(4.02, 0.904, h + 0.004), at(3.60, 0.934, h + 0.012)], 0.012)
}

/// Everything bright at the front.
fn face(b: &mut Bench) {
    let bar = metal(3.1e8, 4.7e8, 0.6);
    let steel = metal(2.4e8, 5.0e8, 0.45);
    b.stage = 8;
    let shell = |p: Vec3| smooth_max(smooth_max(temple(p, 0.0), -(temple(p, 0.024).max(p.y - 0.868)).max(-(p.z - 0.735)), 0.005), (p.z - 0.846).max(0.690 - p.z), 0.006);
    let frame = skin_of(shell, at(-0.680, 0.0, 0.49), at(-0.858, 0.315, 1.0), 0.0080, 0.0004);
    let plate = |z: f32, by: f32| Mesh::grid(20, 26, move |s, t| { let y = (0.300 - by) * (2.0 * t - 1.0); at(z, y, 0.510 + (0.375 + 0.090 * (1.0 - (y / 0.300).abs())) * s) });
    b.caged("grille", frame.both(), plate(-0.780, 0.004), Finish::Brushed, 1.4, 11.0, &steel);
    let mut slats = Mesh::default();
    for i in -11..=11 {
        let y = i as f32 * 0.0238;
        slats.add(&boxed(at(-0.812, y, 0.698), [0.0050, 0.172, 0.022], 0.004));
    }
    b.rides("grille slats", slats, Finish::Brushed, 4.0, "grille");
    b.sheet("grille backing", plate(-0.722, 0.014), Finish::Black, 0.9, 4.0, &metal(1.9e8, 3.3e8, 0.5));
    // a small bright leaf on a foot, our own
    let foot = at(-0.780, 0.0, 0.980);
    let leaf = Mesh::grid(30, 16, |s, t| {
        let (n, c) = (t * TAU).sin_cos();
        let e = (s * PI).sin().max(0.0).powf(0.75);
        foot + Vec3::new(0.0050 * n * e, 0.018 + 0.074 * s + 0.004 * n * e, -0.030 * s * s + 0.010 * (s * PI).sin()) + Vec3::Z * 0.015 * c * e
    });
    b.rides("grille leaf", leaf.with(&turned(foot, Vec3::Y, &[[0.0, 0.019], [0.006, 0.018], [0.012, 0.010], [0.022, 0.006], [0.024, 0.0]], 32)), Finish::Chrome, 0.3, "grille");
    // lamps, two a side, sunk in one cowl
    let (h, lamps) = (0.722f32, [0.446f32, 0.606]);
    let pair = move |p: Vec3, r: f32| lamps.iter().map(|c| Vec2::new(p.x - c, p.y - h).length() - r).fold(9.0, f32::min);
    let pod = |p: Vec3| {
        let front = 0.800 - 0.16 * (p.x - 0.50).max(0.0).powi(2) - 0.10 * (h - p.y).max(0.0);
        smooth_max(smooth_max(cowl(p, h), (p.z - front).max(0.690 - p.z), 0.022), -pair(p, 0.0765 + 0.10 * (p.z - 0.772).max(0.0)), 0.006)
    };
    let shell = skin_of(pod, at(-0.70, 0.34, 0.60), at(-0.815, 0.72, 0.83), 0.0078, 0.0004);
    b.sheet("lamp cowl ~", shell.drop(|p| p.z - 0.712).drop(|p| p.x - 0.35), Finish::Chrome, 1.4, 2.6, &metal(2.4e8, 2.8e8, 0.10));
    b.weld("lamp cowl ~", "front wing ~", 0.06, 0.03, 4.0);
    for (n, y) in [("outer", lamps[1]), ("inner", lamps[0])] {
        round_lamp(b, &format!("{n} headlamp"), at(-0.768, y, h), Vec3::Z, 0.0695, "lamp cowl ~");
    }
    // a slot for air under each pair
    let slot: Vec<Vec3> = resample(&[[0.415f32, 0.578f32], [0.630, 0.578], [0.645, 0.594], [0.630, 0.610], [0.415, 0.610], [0.400, 0.594]].map(|q| at(-0.766, q[0], q[1])), 160).into_iter().map(|p| settle(&body, p, 0.002)).collect();
    b.rides("air slot ~", Mesh::grid(6, 40, |s, t| lay(-0.766, 0.408 + 0.230 * t, 0.580 + 0.028 * s, 0.0008)), Finish::Black, 0.1, "front wing ~");
    let mid: Vec<Vec3> = (0..=20).map(|i| lay(-0.766, 0.406 + 0.234 * i as f32 / 20.0, 0.594, 0.003)).collect();
    b.rides("air slot frame ~", Mesh::sweep(&slot, &ellipse(0.0042, 0.0042, 10), true, true, |_| Vec3::Z, |_| 1.0).with(&bead(&mid, 0.0030, 0.0030, false)), Finish::Chrome, 0.2, "front wing ~");
    // bumpers: a slim blade with a shoulder, and an upright either side of the grille
    let blade = crate::ranch::bend(&[[-0.030, 0.050], [0.004, 0.049], [0.017, 0.030], [0.021, 0.0], [0.013, -0.034], [-0.004, -0.050], [-0.030, -0.054]].map(Vec2::from), 0.012);
    let front: Vec<Vec2> = blade.iter().map(|p| Vec2::new(-p.x, p.y)).collect();
    b.sheet("front bumper", Mesh::sweep(&front_line(0.480, 0.0), &front, false, false, |_| Vec3::Y, |_| 1.0).both(), Finish::Chrome, 2.4, 17.0, &bar);
    let rider = |c: Vec3, s: f32| {
        let f = move |p: Vec3| {
            let q = p - c;
            let lean = q.z * s + 0.45 * (q.y - 0.015).max(0.0).powi(2) * 6.0;
            smooth_max((Vec2::new(q.x / 0.034, (lean + 0.018) / 0.062).length() - 1.0) * 0.034, q.y.abs() - 0.118, 0.040)
        };
        f
    };
    let c = at(-0.868, 0.392, 0.498);
    b.rides("front overrider ~", skin_of(rider(c, 1.0), c - Vec3::new(0.05, 0.13, 0.10), c + Vec3::new(0.05, 0.13, 0.08), 0.0085, 0.0004), Finish::Chrome, 2.2, "front bumper");
    b.stage = 6;
    b.sheet("rear bumper", Mesh::sweep(&rear_line(0.488), &blade.iter().map(|p| Vec2::new(-p.x, p.y)).collect::<Vec<_>>(), false, false, |_| Vec3::Y, |_| 1.0).both(), Finish::Chrome, 2.4, 19.0, &bar);
    let c = at(4.284, 0.540, 0.500);
    b.rides("rear overrider ~", skin_of(rider(c, -1.0), c - Vec3::new(0.05, 0.13, 0.08), c + Vec3::new(0.05, 0.13, 0.10), 0.0085, 0.0004), Finish::Chrome, 2.2, "rear bumper");
    b.stage = 8;
    let plate = |u: f32, h: f32| boxed(at(u, 0.0, h), [0.258, 0.055, 0.002], 0.002);
    b.rides("front plate", plate(-0.890, 0.438), Finish::Black, 0.5, "front bumper");
    b.rides("front plate edge", Mesh::sweep(&resample(&[[-0.260f32, 0.382f32], [0.260, 0.382], [0.260, 0.494], [-0.260, 0.494]].map(|q| at(-0.891, q[0], q[1])), 160), &ellipse(0.0035, 0.0035, 8), true, true, |_| Vec3::Z, |_| 1.0), Finish::Chrome, 0.2, "front bumper");
    // on the lid: plate, handle and two reversing lamps
    b.stage = 6;
    b.rides("rear plate", plate(tail(0.0, 0.655) + 0.012, 0.655), Finish::Black, 0.5, "tail panel");
    let l = path(&[lay(4.17, -0.115, 0.812, 0.003), lay(4.17, -0.085, 0.812, 0.020), lay(4.17, 0.0, 0.814, 0.026), lay(4.17, 0.085, 0.812, 0.020), lay(4.17, 0.115, 0.812, 0.003)], 0.006);
    b.rides("boot handle", Mesh::sweep(&l, &ellipse(0.0105, 0.0060, 14), true, false, |_| Vec3::Y, |_| 1.0).with(&turned(lay(4.17, 0.0, 0.785, 0.0), Vec3::NEG_Z, &[[0.0, 0.013], [0.008, 0.012], [0.010, 0.0]], 24)), Finish::Chrome, 0.5, "boot lid");
    // square with round corners, ribbed glass in a bright case
    let lens = |k: f32| -> Vec<Vec2> { crate::ranch::bend(&[[-0.052, -0.027], [0.052, -0.027], [0.052, 0.027], [-0.052, 0.027]].map(|q| Vec2::from(q) * k), 0.016 * k) };
    let c = Vec3::new(0.435, 0.668, -tail(0.435, 0.668));
    let ring: Vec<Vec3> = resample(&lens(1.0).iter().map(|q| c + Vec3::new(q.x, q.y, -0.016)).collect::<Vec<_>>(), 120);
    b.rides("reversing lamp ~", Mesh::grid(16, 119, |s, t| { let q = ring[((t * 120.0) as usize) % 120] - c; c + Vec3::new(q.x * s, q.y * s, -0.018 - 0.005 * (1.0 - s * s) + 0.0007 * (q.x * s * 700.0).sin()) }).flipped(), Finish::LampGlass, 0.2, "tail panel");
    b.rides("reversing lamp case ~", Mesh::sweep(&ring, &ellipse(0.0060, 0.0190, 14), true, true, |_| Vec3::Z, |_| 1.0), Finish::Chrome, 0.3, "tail panel");
}

/// Where the bright line runs along the side: it climbs behind the door and rides over the wheel.
fn waist(u: f32) -> f32 {
    glide(&[[-0.66, 0.708], [-0.55, 0.732], [0.0, 0.750], [0.8, 0.766], [1.9, 0.776], [2.18, 0.784], [2.42, 0.812], [2.62, 0.832], [2.95, 0.838], [3.50, 0.825], [3.98, 0.796]], u)
}

/// Bright lines, handles, mirrors and wipers.
fn trim(b: &mut Bench) {
    let along = |a: f32, z: f32, h: &dyn Fn(f32) -> f32, off: f32| -> Vec<Vec3> {
        let n = ((z - a) / 0.02) as usize;
        (0..=n).map(|i| { let u = a + (z - a) * i as f32 / n as f32; lay(u, 0.90, h(u), off) }).collect()
    };
    for (n, a, z, on, stage) in [("wing", -0.560, DOOR[0] - GAP, "front wing ~", 7), ("door", DOOR[0] + GAP, DOOR[1] - GAP, "door ~", 6), ("quarter", DOOR[1] + GAP, 3.980, "quarter panel ~", 6)] {
        b.stage = stage;
        b.rides(&format!("{n} bright line ~"), Mesh::sweep(&along(a, z, &waist, 0.0015), &ellipse(0.0035, 0.0058, 12), true, false, |_| Vec3::Y, |_| 1.0), Finish::Chrome, 0.4, on);
    }
    // round the corner of the wing and down behind the turn lamp
    let turn = path(&[[-0.545, waist(-0.545)], [-0.612, waist(-0.560) - 0.006], [-0.640, 0.700], [-0.650, 0.620], [-0.652, 0.560]].map(|q| at(q[0], 0.90, q[1])), 0.012).into_iter().map(|p| settle(&body, p, 0.0015)).collect::<Vec<_>>();
    b.stage = 7;
    b.rides("wing bright corner ~", Mesh::sweep(&turn, &ellipse(0.0035, 0.0050, 12), true, false, |_| Vec3::X, |_| 1.0), Finish::Chrome, 0.1, "front wing ~");
    b.stage = 6;
    b.rides("sill strip ~", Mesh::sweep(&(0..=60).map(|i| { let u = 0.42 + 2.18 * i as f32 / 60.0; at(u, side(u, 0.290) + 0.002, 0.288) }).collect::<Vec<_>>(), &ellipse(0.0055, 0.0135, 12), true, false, |_| Vec3::Y, |_| 1.0), Finish::Chrome, 1.0, "sill ~");
    // capping along the top of the door, wood within and bright without
    let cap = |a: f32, z: f32, y: f32| -> Vec<Vec3> { (0..=40).map(|i| { let u = a + (z - a) * i as f32 / 40.0; at(u, y, top(u, y) + 0.002) }).collect() };
    b.rides("door bright cap ~", Mesh::sweep(&cap(1.02, DOOR[1] - 0.006, 0.792), &ellipse(0.0060, 0.0042, 12), true, false, |_| Vec3::Y, |_| 1.0), Finish::Chrome, 0.5, "door ~");
    b.rides("door wood cap ~", Mesh::sweep(&cap(1.02, DOOR[1] - 0.006, 0.757), &ellipse(0.026, 0.0110, 18), true, false, |_| Vec3::Y, |_| 1.0), Finish::Wood, 1.0, "door ~");
    b.rides("quarter wood cap ~", Mesh::sweep(&cap(DOOR[1] + 0.006, 2.80, 0.757), &ellipse(0.026, 0.0110, 18), true, false, |_| Vec3::Y, |_| 1.0), Finish::Wood, 0.6, "quarter panel ~");
    let p = |u: f32, h: f32, o: f32| lay(u, 0.90, h, o);
    let h = 0.836;
    let l = path(&[p(1.845, h, 0.001), p(1.860, h, 0.020), p(1.900, h, 0.030), p(1.990, h, 0.031), p(2.030, h, 0.022), p(2.040, h, 0.001)], 0.004);
    b.rides("door handle ~", Mesh::sweep(&l, &ellipse(0.0060, 0.0105, 16), true, false, |_| Vec3::Y, |_| 1.0).with(&turned(p(2.055, h - 0.004, -0.002), Vec3::X, &[[0.0, 0.013], [0.012, 0.012], [0.014, 0.0]], 24)), Finish::Chrome, 0.5, "door ~");
    let c = at(1.035, 0.955, 1.078);
    let glass = turned(c, Vec3::new(0.12, 0.05, -1.0), &[[-0.030, 0.0], [-0.024, 0.030], [-0.006, 0.056], [0.006, 0.062], [0.010, 0.060], [0.008, 0.055], [0.006, 0.0]], 56);
    b.rides("door mirror ~", glass.with(&Mesh::tube(&path(&[at(1.055, 0.865, 0.955), at(1.050, 0.895, 1.000), at(1.030, 0.935, 1.045)], 0.006), 0.0070, 12)).with(&blob(Vec3::new(0.018, 0.009, 0.030)).moved(at(1.055, 0.862, 0.958))), Finish::Chrome, 0.7, "door ~");
    b.stage = 7;
    let mut w = Mesh::default();
    for s in [0.42f32, -0.16] {
        let foot = at(0.715, s, top(0.715, s) + 0.002);
        w.add(&turned(foot, Vec3::Y, &[[0.0, 0.015], [0.016, 0.013], [0.024, 0.0]], 20));
        let l: Vec<Vec3> = (0..=20).map(|i| {
            let y = s - 0.10 - 0.40 * i as f32 / 20.0;
            screen_at(y, 0.045 + 0.10 * i as f32 / 20.0) + Vec3::new(0.0, 0.002, 0.009)
        }).collect();
        w.add(&Mesh::tube(&l, 0.0042, 6)).add(&Mesh::tube(&path(&[foot + Vec3::Y * 0.018, l[10] + Vec3::new(0.02, 0.006, 0.012), l[11] + Vec3::new(0.0, 0.004, 0.006)], 0.02), 0.0034, 8));
    }
    b.rides("wipers", w, Finish::Black, 0.9, "scuttle panel");
}

/// The windscreen: `a` from the middle, 0, round to the pillar, 1; `t` from its foot to its top.
fn screen(a: f32, t: f32) -> Vec3 {
    let foot = [glide(&[[0.0, 0.732], [0.4, 0.748], [0.75, 0.812], [1.0, 0.905]], a), glide(&[[0.0, 0.0], [0.4, 0.320], [0.75, 0.580], [1.0, 0.725]], a)];
    let head = [glide(&[[0.0, 1.195], [0.4, 1.204], [0.75, 1.236], [1.0, 1.285]], a), glide(&[[0.0, 0.0], [0.4, 0.255], [0.75, 0.470], [1.0, 0.594]], a)];
    let (h0, h1) = (glide(&[[0.0, 1.020], [0.4, 1.014], [0.75, 0.992], [1.0, 0.972]], a), glide(&[[0.0, 1.398], [0.5, 1.390], [0.8, 1.372], [1.0, 1.352]], a));
    let (u, y) = (foot[0] + (head[0] - foot[0]) * t, foot[1] + (head[1] - foot[1]) * t);
    at(u - 0.020 * (t * PI).sin(), y + 0.006 * (t * PI).sin() * a, h0 + (h1 - h0) * t)
}

/// The same by its distance from the middle.
fn screen_at(y: f32, t: f32) -> Vec3 {
    let (mut lo, mut hi) = (0.0f32, 1.0f32);
    for _ in 0..18 {
        let m = 0.5 * (lo + hi);
        if screen(m, t).x < y.abs() { lo = m } else { hi = m }
    }
    screen(lo, t) * Vec3::new(y.signum(), 1.0, 1.0)
}

fn glass(b: &mut Bench) {
    b.stage = 7;
    b.sheet("windscreen", Mesh::grid(60, 30, screen).both(), Finish::Glass, 6.0, 15.0, &laminated());
    let tube = metal(2.8e8, 4.4e8, 0.5);
    let edge = |t: f32, d: Vec3| -> Vec<Vec3> { (0..=60).map(|i| screen(i as f32 / 60.0, t) + d).collect() };
    let top_ = edge(1.0, Vec3::Y * 0.006);
    let post_: Vec<Vec3> = (0..=24).map(|i| screen(1.0, i as f32 / 24.0) + Vec3::new(0.006, 0.0, -0.006)).collect();
    b.sheet("screen header", Mesh::sweep(&top_, &ellipse(0.022, 0.014, 18), true, false, |_| Vec3::Y, |_| 1.0).both(), Finish::Paint, 1.8, 4.5, &tube);
    b.sheet("screen pillar ~", Mesh::sweep(&post_, &ellipse(0.021, 0.015, 18), true, false, |_| Vec3::Z, |_| 1.0), Finish::Paint, 2.8, 3.4, &tube);
    let ring: Vec<Vec3> = (0..=24).map(|i| screen(1.0, i as f32 / 24.0) + Vec3::new(-0.010, 0.0, 0.010)).collect();
    b.rides("screen bright side ~", Mesh::sweep(&ring, &ellipse(0.0065, 0.0065, 10), true, false, |_| Vec3::Z, |_| 1.0), Finish::Chrome, 0.2, "screen pillar ~");
    b.rides("screen bright top", bead(&edge(0.985, Vec3::new(0.0, 0.0, 0.010)), 0.0065, 0.0065, false).both(), Finish::Chrome, 0.4, "screen header");
    b.rides("screen bright foot", bead(&edge(0.012, Vec3::new(0.0, 0.0, 0.006)), 0.0065, 0.0065, false).both(), Finish::Chrome, 0.4, "scuttle panel");
    b.rides("header pad", Mesh::sweep(&top_[..50].iter().map(|p| *p + Vec3::new(0.0, -0.012, -0.026)).collect::<Vec<_>>(), &ellipse(0.022, 0.016, 14), true, false, |_| Vec3::Y, |_| 1.0).both(), Finish::Black, 0.6, "screen header");
    let visors = [1.0f32, -1.0].iter().fold(Mesh::default(), |m, s| m.with(&boxed(Vec3::ZERO, [0.200, 0.062, 0.010], 0.009).turned(Quat::from_rotation_x(-1.25)).moved(at(1.290, 0.265 * s, 1.372))));
    b.rides("sun visors", visors, Finish::Leather, 0.9, "screen header");
    b.rides("mirror", boxed(at(1.235, 0.0, 1.292), [0.112, 0.030, 0.009], 0.008).with(&rod(at(1.225, 0.0, 1.300), at(1.200, 0.0, 1.384), 0.005)), Finish::Chrome, 0.4, "screen header");
    // the little window that turns, in its own bright frame
    b.stage = 6;
    let k = [[0.965f32, 0.976f32], [1.268, 1.312], [1.296, 1.312], [1.310, 0.976]].map(|q| at(q[0], 0.778 - 0.44 * (q[1] - 0.976), q[1]));
    b.sheet("vent glass ~", Mesh::grid(16, 16, |s, t| k[0].lerp(k[1], s).lerp(k[3].lerp(k[2], s), t)), Finish::Pane, 5.0, 1.2, &toughened());
    b.caged("vent frame ~", Mesh::sweep(&resample(&k, 160), &ellipse(0.0068, 0.0068, 10), true, true, |_| Vec3::X, |_| 1.0), Mesh::sweep(&resample(&k, 40), &ellipse(0.012, 0.012, 4), true, true, |_| Vec3::X, |_| 1.0), Finish::Chrome, 1.4, 1.4, &tube);
    // side windows are wound down into the doors and the wings behind them
    b.sheet("door glass ~", Mesh::grid(26, 40, |s, t| at(1.32 + 0.74 * t, 0.812 + 0.025 * (s * PI).sin(), 0.500 + 0.410 * s)), Finish::Pane, 5.0, 6.0, &toughened());
    b.sheet("quarter glass ~", Mesh::grid(22, 26, |s, t| at(2.20 + 0.42 * t, 0.812 + 0.020 * (s * PI).sin(), 0.600 + 0.310 * s)), Finish::Pane, 5.0, 3.0, &toughened());
}

fn hump(u: f32) -> f32 {
    0.185 - 0.055 * ease(0.8, 2.2, u)
}

/// Frame and body under the skin: one welded shell, with box rails under the floor.
fn shell(b: &mut Bench) {
    let mild = metal(1.95e8, 3.3e8, 0.75);
    let hot = metal(2.45e8, 3.9e8, 0.60);
    b.stage = 0;
    b.sheet("frame rail ~", beam(&[at(-0.70, 0.430, 0.455), at(-0.30, 0.430, 0.450), at(0.10, 0.430, 0.430), at(0.42, 0.430, 0.360), at(0.78, 0.430, 0.255), at(1.50, 0.430, 0.248), at(2.45, 0.430, 0.255), at(2.72, 0.430, 0.330), at(2.95, 0.430, 0.440), at(3.40, 0.430, 0.440), at(3.80, 0.430, 0.395), at(4.10, 0.430, 0.395)], 0.036, 0.055), Finish::Under, 2.4, 62.0, &hot);
    let cross = |u: f32, h: f32, y: f32| beam(&[at(u, -y, h), at(u, 0.0, h - 0.02), at(u, y, h)], 0.050, 0.040);
    b.sheet("front crossmember", beam(&[at(0.02, -0.43, 0.365), at(0.02, -0.25, 0.255), at(0.02, 0.0, 0.245), at(0.02, 0.25, 0.255), at(0.02, 0.43, 0.365)], 0.10, 0.045), Finish::Under, 3.2, 22.0, &hot);
    b.sheet("nose crossmember", cross(-0.62, 0.440, 0.43), Finish::Under, 2.0, 6.0, &hot);
    b.sheet("axle crossmember", cross(2.62, 0.275, 0.43), Finish::Under, 2.4, 9.0, &hot);
    b.sheet("tail crossmember", cross(4.00, 0.385, 0.43), Finish::Under, 2.0, 7.0, &hot);
    b.sheet("sill ~", beam(&[at(0.58, 0.815, 0.345), at(1.6, 0.818, 0.342), at(2.62, 0.815, 0.348)], 0.048, 0.055), Finish::Under, 2.2, 28.0, &hot);
    b.sheet("front floor", floor(0.66, 1.80, 0.785, 0.312, hump), Finish::Under, 1.1, 24.0, &mild);
    b.sheet("rear floor", floor(1.79, 2.56, 0.785, 0.312, hump).with(&Mesh::grid(10, 74, |s, t| at(2.56 + 0.05 * s, 0.73 * (2.0 * t - 1.0), 0.312 + 0.210 * s))).weld(6e-3), Finish::Under, 1.1, 20.0, &mild);
    b.sheet("boot floor", Mesh::grid(80, 62, |s, t| {
        let (u, y) = (2.60 + 1.50 * s, 0.645 * (2.0 * t - 1.0));
        let axle = 0.105 * ease(2.66, 2.86, u) * ease(3.52, 3.28, u) - 0.045 * ease(3.4, 3.6, u);
        at(u, y, 0.505 + axle + 0.006 * ((y * 26.0).sin() * 3.0).clamp(-1.0, 1.0) * ease(0.0, 0.05, s) * ease(1.0, 0.95, s))
    }), Finish::Under, 1.0, 19.0, &mild);
    for (i, u) in [1.02f32, 1.55, 2.10].into_iter().enumerate() {
        b.sheet(&format!("floor crossmember {}", i + 1), cross_rib(u, 0.780, 0.05, 0.050, |y| 0.310 + hump(u) * ease(0.22, 0.12, y.abs())), Finish::Under, 1.4, 5.0, &hot);
    }
    b.stage = 1;
    b.sheet("bulkhead", wall(0.670, 0.780, 0.312, 0.915), Finish::Paint, 1.1, 16.0, &mild);
    b.sheet("scuttle box", beam(&[at(0.86, -0.735, 0.875), at(0.775, -0.4, 0.915), at(0.750, 0.0, 0.930), at(0.775, 0.4, 0.915), at(0.86, 0.735, 0.875)], 0.060, 0.038), Finish::Under, 1.4, 12.0, &mild);
    b.sheet("hinge post ~", post(&[at(0.850, 0.795, 0.35), at(0.850, 0.795, 0.62), at(0.870, 0.770, 0.88)], 0.042, 0.048), Finish::Under, 2.2, 11.0, &hot);
    b.sheet("screen post ~", post(&[at(0.850, 0.755, 0.840), at(0.880, 0.745, 0.905), at(0.915, 0.730, 0.965)], 0.017, 0.024), Finish::Paint, 3.4, 3.4, &hot);
    b.sheet("lock post ~", post(&[at(2.175, 0.800, 0.35), at(2.175, 0.800, 0.62), at(2.175, 0.785, 0.90)], 0.036, 0.040), Finish::Under, 2.2, 9.0, &hot);
    b.sheet("rear side frame ~", Mesh::grid(24, 34, |s, t| at(2.21 + 0.50 * t, 0.745 - 0.02 * t, 0.330 + 0.560 * s)), Finish::Under, 1.0, 6.0, &mild);
    b.sheet("rear seat wall", wall(2.790, 0.640, 0.52, 0.900), Finish::Under, 0.9, 8.0, &mild);
    // the well the roof folds into
    b.sheet("roof well", Mesh::grid(30, 60, |s, t| at(2.80 + 0.42 * s, 0.655 * (2.0 * t - 1.0), 0.700 + 0.205 * ease(0.55, 1.0, s) - 0.02 * (t * PI).sin())), Finish::Under, 0.8, 8.0, &mild);
    b.sheet("rear wheelhouse ~", wheel_box(REAR, [0.610, 0.865], 0.415, [0.320, 0.720], 0.74), Finish::Under, 0.9, 9.0, &mild);
    b.sheet("apron ~", Mesh::grid(54, 26, |s, t| {
        let u = -0.66 + 1.32 * s;
        let (y, h) = if t < 0.7 { (0.500 + 0.05 * (t / 0.7), 0.44 + 0.34 * t / 0.7) } else { (0.550 + 0.130 * (t - 0.7) / 0.3, 0.780 + 0.035 * (t - 0.7) / 0.3) };
        at(u, y, h)
    }), Finish::Paint, 1.1, 10.0, &mild);
    b.sheet("radiator support", crate::ranch::support(-0.655, 0.630, [0.400, 0.800], [0.300, 0.455, 0.775]), Finish::Paint, 1.4, 9.0, &mild);
    b.sheet("lower back", Mesh::grid(14, 70, |s, t| at(4.110 - 0.02 * (2.0 * t - 1.0).powi(2), 0.640 * (2.0 * t - 1.0), 0.735 - 0.290 * s)), Finish::Paint, 1.0, 5.0, &mild);
    b.stage = 8;
    b.sheet("front bumper bracket ~", beam(&[at(-0.838, 0.430, 0.478), at(-0.76, 0.430, 0.470), at(-0.62, 0.430, 0.452)], 0.010, 0.034), Finish::Under, 5.0, 3.5, &hot);
    b.stage = 6;
    b.sheet("rear bumper bracket ~", beam(&[at(4.02, 0.430, 0.400), at(4.15, 0.430, 0.430), at(4.262, 0.430, 0.480)], 0.010, 0.030), Finish::Under, 5.0, 3.5, &hot);
}

/// Everything that turns, burns or steers.
fn works(b: &mut Bench) {
    b.stage = 4;
    vee_eight(b, at(0.06, 0.0, 0.0));
    b.lump("gearbox", turned(at(0.39, 0.0, 0.43), -Vec3::Z, &[[0.0, 0.0], [0.0, 0.195], [0.10, 0.185], [0.20, 0.135], [0.50, 0.110], [0.55, 0.075], [0.80, 0.055], [0.80, 0.0]], 36).with(&boxed(at(0.72, 0.0, 0.315), [0.130, 0.035, 0.17], 0.015)), Finish::Alloy, 78.0, "engine");
    radiator(b, at(-0.610, 0.0, 0.620), [0.290, 0.170], 21.0);
    b.rides("radiator hoses", Mesh::tube(&path(&[at(-0.58, 0.20, 0.77), at(-0.44, 0.18, 0.77), at(-0.24, 0.08, 0.70)], 0.01), 0.020, 16).with(&Mesh::tube(&path(&[at(-0.58, -0.22, 0.49), at(-0.42, -0.20, 0.45), at(-0.28, -0.10, 0.47)], 0.01), 0.022, 16)), Finish::Rubber, 3.0, "radiator");
    battery(b, at(3.56, 0.46, 0.590), 25.0);
    servo(b, at(0.665, 0.40, 0.700), 0.120);
    b.lump("heater box", boxed(at(0.600, -0.34, 0.68), [0.22, 0.110, 0.055], 0.02).with(&turned(at(0.56, -0.40, 0.66), Vec3::Z, &[[0.0, 0.0], [0.0, 0.090], [0.10, 0.085], [0.11, 0.0]], 32)), Finish::Black, 15.0, "heater box");
    // reservoirs for the high pressure brakes and the levelling
    b.rides("reservoirs", boxed(at(0.08, 0.455, 0.735), [0.045, 0.060, 0.110], 0.012).with(&turned(at(0.03, 0.455, 0.795), Vec3::Y, &[[0.0, 0.026], [0.012, 0.026], [0.014, 0.0]], 24)).with(&turned(at(0.13, 0.455, 0.795), Vec3::Y, &[[0.0, 0.026], [0.012, 0.026], [0.014, 0.0]], 24)), Finish::Black, 4.0, "apron left");
    b.stage = 3;
    arms(b, TYRE.hub, TRACK, [0.470, 0.330], [0.520, 0.275], true);
    b.rides("anti-roll bar", Mesh::tube(&path(&[at(-0.04, -0.58, 0.245), at(-0.26, -0.48, 0.300), at(-0.30, -0.33, 0.330), at(-0.30, 0.33, 0.330), at(-0.26, 0.48, 0.300), at(-0.04, 0.58, 0.245)], 0.015), 0.012, 12), Finish::Black, 7.0, "nose crossmember");
    steering_gear(b, 0.19, 0.360, 0.440, TYRE.hub, TRACK);
    // each rear wheel on an arm of its own that swings from ahead, a coil on top of it
    let hub = at(REAR, 0.0, TYRE.hub);
    let gear = hub + Vec3::Y * 0.020;
    b.lump("rear axle", blob(Vec3::new(0.125, 0.128, 0.135)).moved(gear).with(&turned(gear + Vec3::Z * 0.10, Vec3::Z, &[[0.0, 0.085], [0.07, 0.055], [0.13, 0.045], [0.14, 0.0]], 28)).with(&rod(gear - Vec3::X * 0.20, gear + Vec3::X * 0.20, 0.048)), Finish::Alloy, 52.0, "rear axle");
    let end = hub + Vec3::X * (0.5 * TRACK - 0.09);
    for (n, s) in [("left", 1.0f32), ("right", -1.0)] {
        let (p, q) = (gear + Vec3::X * 0.215 * s, end * Vec3::new(s, 1.0, 1.0));
        let boot = |c: Vec3| turned(c, Vec3::X * s, &[[-0.05, 0.0], [-0.05, 0.040], [-0.025, 0.054], [-0.012, 0.042], [0.0, 0.056], [0.014, 0.040], [0.045, 0.024], [0.045, 0.0]], 28);
        b.inner(&format!("half shaft {n}"), rod(p, q, 0.017).with(&boot(p)).with(&boot(q)), Finish::Black, 6.0, "rear axle");
    }
    let arm = Mesh::sweep(&path(&[at(2.625, 0.600, 0.285), at(2.80, 0.590, 0.275), at(2.93, 0.585, 0.285), at(3.06, 0.590, 0.320)], 0.02), &ellipse(0.026, 0.044, 18), true, false, |_| Vec3::Y, |_| 1.0)
        .with(&Mesh::sweep(&path(&[at(2.625, 0.300, 0.285), at(2.76, 0.400, 0.275), at(2.93, 0.560, 0.285)], 0.02), &ellipse(0.024, 0.036, 18), true, false, |_| Vec3::Y, |_| 1.0))
        .with(&rod(at(2.625, 0.26, 0.285), at(2.625, 0.64, 0.285), 0.026));
    b.lump("rear arm ~", arm, Finish::Black, 13.0, "rear axle");
    b.inner("rear brake ~", turned(end + Vec3::X * 0.006, Vec3::X, &[[0.0, 0.05], [0.0, 0.140], [0.014, 0.140], [0.014, 0.075], [0.055, 0.07], [0.055, 0.0]], 72).with(&boxed(end + Vec3::new(0.012, 0.03, 0.118), [0.042, 0.072, 0.034], 0.012)), Finish::Iron, 15.0, "rear axle");
    b.inner("rear spring ~", coil(at(2.900, 0.520, 0.325), at(2.900, 0.500, 0.590), 0.062, 0.0085, 6.0), Finish::Black, 7.0, "rear axle");
    b.inner("rear damper ~", rod(at(3.13, 0.540, 0.330), at(3.16, 0.500, 0.480), 0.027).with(&rod(at(3.13, 0.540, 0.330), at(3.17, 0.480, 0.580), 0.009)), Finish::Black, 2.4, "rear axle");
    b.inner("propeller shaft", rod(at(1.20, 0.0, 0.415), at(2.86, 0.0, 0.365), 0.038), Finish::Under, 14.0, "rear axle");
    for (n, s) in [("left", 1.0f32), ("right", -1.0)] {
        exhaust(b, n, &[at(0.46, 0.17 * s, 0.40), at(0.64, 0.21 * s, 0.26), at(0.95, 0.28 * s, 0.215), at(1.40, 0.28 * s, 0.210), at(2.10, 0.28 * s, 0.210), at(2.50, 0.22 * s, 0.200), at(2.85, 0.24 * s, 0.200), at(3.30, 0.30 * s, 0.260), at(3.70, 0.52 * s, 0.290), at(4.14, 0.56 * s, 0.300)], [1.40, 2.05], [0.088, 0.050]);
    }
    b.stage = 4;
    b.lump("fuel tank", boxed(at(3.72, 0.0, 0.365), [0.36, 0.070, 0.23], 0.03).with(&Mesh::tube(&path(&[at(3.80, 0.34, 0.40), at(3.84, 0.60, 0.50), at(3.80, 0.74, 0.72)], 0.015), 0.024, 16)), Finish::Black, 72.0, "fuel tank");
    // wheels: steel under a bright rim ring, a painted ring and a plain bright dome
    let (rim, _) = steel_wheel(TYRE.bead, 0.082, 10, [0.012, 0.010], 5);
    let lathe = |k: &[[f32; 2]]| Mesh::lathe(&k.iter().map(|p| Vec2::from(*p)).collect::<Vec<_>>(), 160);
    let cover = lathe(&[[0.0900, 0.2015], [0.0935, 0.1985], [0.0915, 0.1920], [0.0850, 0.1850], [0.0700, 0.1780], [0.0620, 0.1700], [0.0605, 0.1610], [0.0640, 0.1560], [0.0625, 0.1520]])
        .with(&lathe(&[[0.0560, 0.1200], [0.0640, 0.1180], [0.0680, 0.1130], [0.0665, 0.1080], [0.0700, 0.1020], [0.0850, 0.0920], [0.0960, 0.0750], [0.1020, 0.0530], [0.1040, 0.0400], [0.1075, 0.0370], [0.1090, 0.0330], [0.1095, 0.0200], [0.1100, 0.0002]]));
    let ring = lathe(&[[0.0625, 0.1520], [0.0590, 0.1490], [0.0560, 0.1360], [0.0560, 0.1200]]);
    b.stage = 9;
    wheels(b, TYRE, REAR, [TRACK, TRACK], ["front ~ corner", "rear axle"], (&rim, Finish::Paint, 11.0), (&cover, Finish::Chrome, 1.4), Some([0.262, 0.276]), 15.0);
    for (n, u, g) in [("front", 0.0, "front ~ corner"), ("rear", REAR, "rear axle")] {
        b.inner(&format!("{n} hub cap band ~"), ring.clone().moved(at(u, 0.5 * TRACK, TYRE.hub)), Finish::Paint, 0.2, g);
    }
    b.stage = 5;
    b.lump("spare wheel", TYRE.mesh().with(&rim).turned(Quat::from_rotation_z(PI * 0.5)).moved(at(3.72, -0.24, 0.590)), Finish::Tyre, 25.0, "spare wheel");
}

/// Seats, dash, lining and the folded roof.
fn inside(b: &mut Bench) {
    let mild = metal(1.9e8, 3.2e8, 0.6);
    b.stage = 5;
    for (n, s) in [("left", 1.0f32), ("right", -1.0)] {
        let (c, k) = seat(1.560, 0.365 * s, 0.600, 0.285, 0.54, 0.56, 0.24, 5.0);
        let g = format!("front seat {n}");
        b.lump(&format!("front seat cushion {n}"), c.with(&boxed(at(1.56, 0.365 * s, 0.415), [0.22, 0.045, 0.20], 0.015)), Finish::Leather, 17.0, &g);
        b.lump(&format!("front seat back {n}"), k, Finish::Leather, 14.0, &g);
        // an armrest that folds down on the inner side
        b.inner(&format!("front armrest {n}"), boxed(at(1.660, 0.045 * s, 0.735), [0.036, 0.034, 0.155], 0.030), Finish::Leather, 1.0, &g);
    }
    let (c, k) = bench_seat(2.420, 0.600, 0.50, 0.40, 0.590);
    b.lump("rear seat cushion", c, Finish::Leather, 16.0, "rear seat");
    b.lump("rear seat back", k, Finish::Leather, 14.0, "rear seat");
    b.inner("rear armrest", boxed(at(2.560, 0.0, 0.745), [0.085, 0.045, 0.130], 0.035), Finish::Leather, 1.2, "rear seat");
    let lie = |a: f32, z: f32| Mesh::grid(60, 66, move |s, t| {
        let (u, y) = (a + (z - a) * s, 0.755 * (2.0 * t - 1.0));
        at(u, y, 0.330 + hump(u) * ease(0.235, 0.125, y.abs()))
    });
    b.rides("front carpet", lie(0.70, 1.79), Finish::Carpet, 18.0, "front floor");
    b.rides("rear carpet", lie(1.80, 2.54), Finish::Carpet, 14.0, "rear floor");
    b.rides("boot mat", Mesh::grid(40, 40, |s, t| at(3.46 + 0.62 * s, 0.60 * (2.0 * t - 1.0), 0.478)), Finish::Carpet, 5.0, "boot floor");
    // deep rugs over the carpet
    let rug = |u: f32, y: f32| Mesh::grid(20, 20, move |s, t| at(u - 0.20 + 0.40 * s, y + 0.23 * (2.0 * t - 1.0), 0.340 + 0.010 * ((1.0 - (2.0 * s - 1.0).powi(8)) * (1.0 - (2.0 * t - 1.0).powi(8))).max(0.0)));
    b.rides("rugs", rug(1.10, 0.46).with(&rug(1.10, -0.46)).with(&rug(2.02, 0.46)).with(&rug(2.02, -0.46)), Finish::Carpet, 5.0, "front floor");
    b.stage = 6;
    casing(b, "door casing", "door ~", 0.790, [0.96, 2.08], [0.360, 0.945], 8.0);
    b.stage = 5;
    b.sheet("rear side casing ~", Mesh::grid(44, 60, |s, t| {
        let rest = 0.055 * ease(0.50, 0.55, s) * ease(0.70, 0.64, s) * ease(0.15, 0.25, t);
        at(2.14 + 0.62 * t, 0.735 - 0.04 * t - rest, 0.345 + 0.590 * s)
    }), Finish::Leather, 1.2, 6.0, &mild);
    // dash: a black pad over a straight board of burr walnut, hide below
    let sweep = |y: f32| 0.055 * (y / 0.74f32).abs().powf(2.4);
    let roll = |k: &[[f32; 2]], half: f32| {
        let c = crate::shape::Curve::new(k);
        Mesh::grid(46, 110, |s, t| { let [u, h] = c.at(c.len() * s); let y = half * (2.0 * t - 1.0); at(u + sweep(y), y, h - 0.014 * (y / 0.74).powi(2)) })
    };
    b.sheet("dash", roll(&[[0.800, 0.975], [0.880, 0.990], [0.965, 0.988], [0.998, 0.975], [1.004, 0.958], [0.994, 0.945], [0.978, 0.942], [0.984, 0.800], [1.004, 0.792], [1.010, 0.776], [1.000, 0.762], [0.960, 0.752], [0.900, 0.745]], 0.740), Finish::Black, 1.0, 20.0, &mild);
    b.rides("knee roll", roll(&[[0.985, 0.760], [0.995, 0.735], [0.980, 0.690], [0.930, 0.655], [0.860, 0.640]], 0.720), Finish::Leather, 2.0, "dash");
    let on = |y: f32, h: f32, d: f32| at(0.979 + 0.04 * (0.942 - h) + sweep(y) + d, y, h - 0.014 * (y / 0.74).powi(2));
    let plank = |a: f32, z: f32, lo: f32, hi: f32, d: f32| Mesh::grid(16, 60, move |s, t| on(a + (z - a) * t, lo + (hi - lo) * s, d));
    // three boards: before the driver, the middle one, and the locker
    b.rides("dash board", plank(0.722, 0.232, 0.806, 0.938, 0.004).with(&plank(0.228, -0.258, 0.806, 0.938, 0.006)).with(&plank(-0.262, -0.722, 0.806, 0.938, 0.004)).with(&plank(-0.310, -0.690, 0.820, 0.926, 0.0085)), Finish::Wood, 3.0, "dash");
    b.rides("dash lower board", plank(0.722, -0.722, 0.768, 0.798, 0.026), Finish::Wood, 1.0, "dash");
    let face = Vec3::new(0.0, 0.06, -1.0).normalize();
    let mut d = Dials::new();
    for (y, h, r, turn) in [(0.655f32, 0.888f32, 0.022f32, -0.6f32), (0.595, 0.888, 0.022, 0.4), (0.400, 0.874, 0.050, -1.6), (0.312, 0.905, 0.021, 0.3), (0.262, 0.905, 0.021, -0.3), (0.085, 0.900, 0.026, 0.9), (0.000, 0.880, 0.041, -0.8)] {
        d.add(on(y, h, if y < 0.23 { 0.0068 } else { 0.0048 }), face, r, turn);
    }
    d.fit(b, "dash");
    let (mut black, mut bright) = (Mesh::default(), Mesh::default());
    // round air outlets with three bars
    for y in [0.170f32, -0.190] {
        let c = on(y, 0.892, 0.006);
        black.add(&turned(c, face, &[[0.003, 0.034], [0.002, 0.0]], 40));
        bright.add(&hoop(c + face * 0.005, face, 0.036, 0.0045, 0.0045));
        for k in [-1.0f32, 0.0, 1.0] {
            let half = (0.034f32.powi(2) - (0.013 * k).powi(2)).sqrt();
            bright.add(&rod(c + Vec3::new(-half, 0.013 * k, -0.007), c + Vec3::new(half, 0.013 * k, -0.007), 0.0022));
        }
    }
    // lighter, switch box, and knobs in two rows
    for (y, h, r) in [(-0.105f32, 0.900f32, 0.026f32), (0.285, 0.848, 0.026)] {
        black.add(&turned(on(y, h, 0.005), face, &[[0.0, r], [0.007, r], [0.009, r - 0.003], [0.009, 0.0]], 40));
    }
    for (y, h, r) in [(0.205f32, 0.832f32, 0.007f32), (-0.160, 0.830, 0.007), (0.640, 0.835, 0.008), (-0.295, 0.900, 0.010), (0.276, 0.856, 0.004), (0.294, 0.856, 0.004), (0.276, 0.840, 0.004), (0.294, 0.840, 0.004), (-0.105, 0.900, 0.010)] {
        bright.add(&turned(on(y, h, 0.008), face, &[[0.0, r * 0.7], [0.008, r * 0.7], [0.010, r], [0.017, r], [0.019, 0.0]], 24));
    }
    for (y, h) in [(0.130f32, 0.838f32), (0.080, 0.832), (-0.050, 0.830), (-0.100, 0.830)] {
        black.add(&turned(on(y, h, 0.006), face, &[[0.0, 0.019], [0.004, 0.019], [0.005, 0.014], [0.014, 0.012], [0.015, 0.0]], 32));
        bright.add(&hoop(on(y, h, 0.010), face, 0.019, 0.0018, 0.0018));
    }
    bright.add(&rod(on(-0.46, 0.912, 0.014), on(-0.54, 0.912, 0.014), 0.0030));
    // the wireless in a console of its own under the middle
    let c = at(1.000, 0.0, 0.690);
    b.rides("console", boxed(c + Vec3::Z * 0.05, [0.150, 0.052, 0.062], 0.020).with(&boxed(at(0.93, 0.0, 0.560), [0.095, 0.100, 0.055], 0.02)), Finish::Leather, 3.0, "dash");
    b.rides("console board", boxed(c - Vec3::Z * 0.013, [0.128, 0.038, 0.002], 0.002), Finish::Wood, 0.3, "dash");
    black.add(&boxed(c - Vec3::Z * 0.017, [0.090, 0.026, 0.004], 0.003));
    bright.add(&boxed(c + Vec3::new(0.0, 0.004, -0.022), [0.044, 0.012, 0.002], 0.002));
    for s in [-1.0f32, 1.0] {
        bright.add(&turned(c + Vec3::new(0.066 * s, 0.0, -0.020), Vec3::NEG_Z, &[[0.0, 0.011], [0.010, 0.010], [0.012, 0.0]], 24));
    }
    for i in 0..5 {
        bright.add(&boxed(c + Vec3::new(-0.032 + 0.016 * i as f32, -0.017, -0.023), [0.006, 0.004, 0.004], 0.001));
    }
    b.rides("dash black work", black, Finish::Black, 1.2, "dash");
    b.rides("dash bright work", bright, Finish::Chrome, 1.0, "dash");
    helm(b, at(1.265, 0.385, 0.905), Vec3::new(0.0, 0.40, -0.92), 0.203, 0.0095, &[1.75, -2.05], at(0.72, 0.385, 0.640), at(0.26, 0.360, 0.460), Finish::Black);
    b.rides("horn boss", turned(at(1.268, 0.385, 0.901), Vec3::new(0.0, 0.40, -0.92), &[[-0.008, 0.030], [0.004, 0.030], [0.012, 0.022], [0.015, 0.0]], 36), Finish::Chrome, 0.1, "steering column");
    b.rides("gear lever", rod(at(1.185, 0.42, 0.880), at(1.190, 0.235, 0.985), 0.0050).with(&blob(Vec3::new(0.010, 0.022, 0.010)).moved(at(1.190, 0.232, 0.990))), Finish::Black, 0.3, "steering column");
    pedals(b, 0.830, 0.455, &[[0.37, 0.070], [0.19, 0.030]], "bulkhead");
    // the roof, folded and buttoned under its cover
    let cover = Mesh::grid(60, 150, |s, t| {
        let q = 2.0 * t - 1.0;
        let y = 0.755 * q.signum() * q.abs().powf(0.9);
        let e = (1.0 - (2.0 * s - 1.0).abs().powi(4)).max(0.0).powf(0.45) * (1.0 - q.abs().powi(14)).max(0.0).powf(0.4);
        let puff = 0.004 * (s * 3.0 * PI).sin() * (q * 9.0).cos();
        // its ends run forward along the side of the car
        at(2.800 + 0.500 * s - (0.10 + 0.10 * (1.0 - s)) * q.powi(4), y, 0.935 + (0.120 + puff) * e)
    });
    b.stage = 7;
    b.lump("roof cover", cover, Finish::Second, 12.0, "folded roof");
    let mut bows = Mesh::default();
    for i in 0..4 {
        let u = 2.90 + 0.08 * i as f32;
        bows.add(&Mesh::tube(&path(&[at(u, -0.64, 0.86), at(u, -0.56, 0.93), at(u, 0.0, 0.945), at(u, 0.56, 0.93), at(u, 0.64, 0.86)], 0.03), 0.010, 10));
    }
    b.inner("roof bows", bows, Finish::Steel, 18.0, "folded roof");
}

/// How it all holds together.
fn joints(b: &mut Bench) {
    for (x, y, reach, kn) in [
        ("front crossmember", "frame rail ~", 0.09, 18.0), ("nose crossmember", "frame rail ~", 0.08, 12.0), ("axle crossmember", "frame rail ~", 0.08, 14.0), ("tail crossmember", "frame rail ~", 0.08, 12.0),
        // one shell: the rails are welded to the floors all along
        ("frame rail ~", "front floor", 0.06, 10.0), ("frame rail ~", "rear floor", 0.06, 10.0), ("frame rail ~", "boot floor", 0.09, 9.0), ("frame rail ~", "apron ~", 0.11, 8.0), ("frame rail ~", "bulkhead", 0.08, 10.0),
        ("sill ~", "front floor", 0.07, 10.0), ("sill ~", "rear floor", 0.07, 10.0), ("front floor", "rear floor", 0.03, 7.0), ("front floor", "bulkhead", 0.04, 8.0), ("boot floor", "rear floor", 0.06, 7.0),
        ("floor crossmember 1", "front floor", 0.02, 7.0), ("floor crossmember 2", "front floor", 0.02, 7.0), ("floor crossmember 3", "rear floor", 0.02, 7.0),
        ("rear seat wall", "boot floor", 0.10, 7.0), ("rear seat wall", "roof well", 0.05, 6.0), ("roof well", "tail panel", 0.10, 6.0), ("roof well", "quarter panel ~", 0.14, 6.0), ("scuttle box", "bulkhead", 0.07, 8.0), ("scuttle box", "scuttle panel", 0.10, 7.0),
        ("hinge post ~", "sill ~", 0.07, 12.0), ("hinge post ~", "bulkhead", 0.15, 10.0), ("hinge post ~", "scuttle box", 0.08, 11.0), ("screen post ~", "hinge post ~", 0.06, 12.0), ("screen post ~", "scuttle panel", 0.07, 8.0), ("screen post ~", "scuttle box", 0.07, 10.0), ("screen pillar ~", "screen post ~", 0.05, 12.0), ("screen pillar ~", "screen header", 0.04, 10.0),
        ("lock post ~", "sill ~", 0.07, 12.0), ("lock post ~", "quarter panel ~", 0.11, 8.0), ("lock post ~", "rear side frame ~", 0.06, 8.0), ("rear side frame ~", "sill ~", 0.10, 8.0), ("rear side frame ~", "rear wheelhouse ~", 0.12, 7.0), ("rear side frame ~", "rear floor", 0.08, 7.0), ("rear side frame ~", "rear seat wall", 0.14, 7.0),
        ("quarter panel ~", "tail panel", 0.035, 7.0), ("quarter panel ~", "rear wheelhouse ~", 0.07, 7.0), ("lower back", "boot floor", 0.09, 7.0), ("lower back", "tail panel", 0.09, 7.0), ("lower back", "quarter panel ~", 0.16, 7.0), ("rear wheelhouse ~", "boot floor", 0.08, 7.0),
        ("apron ~", "bulkhead", 0.05, 7.0), ("radiator support", "apron ~", 0.10, 7.0), ("hood frame", "hood", 0.03, 4.0), ("boot lid frame", "boot lid", 0.03, 4.0),
        ("grille", "grille backing", 0.085, 3.0),
        ("windscreen", "screen header", 0.03, 2.0), ("windscreen", "screen pillar ~", 0.035, 2.0), ("windscreen", "scuttle panel", 0.06, 2.0), ("vent glass ~", "vent frame ~", 0.03, 1.5), ("vent frame ~", "door ~", 0.07, 4.0), ("door glass ~", "door ~", 0.10, 1.5), ("quarter glass ~", "quarter panel ~", 0.12, 1.5), ("rear side casing ~", "rear side frame ~", 0.06, 3.0),
    ] {
        b.weld(x, y, reach, 0.045, kn);
    }
    for (x, y, reach, pitch, kn) in [("front wing ~", "apron ~", 0.16, 0.12, 8.0), ("front wing ~", "scuttle panel", 0.05, 0.10, 7.0)] {
        b.weld(x, y, reach, pitch, kn);
    }
    b.bolt("front wing ~", "hinge post ~", at(0.79, 0.86, 0.75), 9.0);
    b.bolt("front wing ~", "hinge post ~", at(0.79, 0.86, 0.42), 9.0);
    b.bolt("front wing ~", "radiator support", at(-0.69, 0.60, 0.70), 9.0);
    b.bolt("radiator support", "grille backing", at(-0.69, 0.285, 0.80), 8.0);
    b.bolt("radiator support", "grille backing", at(-0.69, 0.285, 0.52), 8.0);
    b.bolt("radiator support", "nose crossmember", at(-0.64, 0.34, 0.42), 14.0);
    b.bolt("radiator support", "frame rail ~", at(-0.66, 0.43, 0.46), 16.0);
    for d in [-0.03, 0.03] {
        b.bolt("front bumper bracket ~", "frame rail ~", at(-0.67, 0.430, 0.455 + d), 26.0);
        b.bolt("front bumper bracket ~", "front bumper", at(-0.850, 0.430, 0.480 + d), 20.0);
        b.bolt("rear bumper bracket ~", "frame rail ~", at(4.06, 0.430, 0.395 + d), 26.0);
        b.bolt("rear bumper bracket ~", "rear bumper", at(4.270, 0.430, 0.482 + d * 0.8), 20.0);
    }
    b.bolt("front bumper", "front wing ~", at(-0.46, 0.91, 0.49), 6.0);
    b.bolt("rear bumper", "quarter panel ~", at(3.62, 0.91, 0.50), 6.0);
    // hood hinged at the screen, boot at the front of its lid
    for d in [0.0, 0.05] {
        b.bolt("hood frame", "scuttle box", at(0.60 + d, 0.54, 0.94), 10.0);
        b.bolt("boot lid frame", "tail panel", at(3.34 + d, 0.50, 0.96), 9.0);
    }
    b.bolt_once("hood frame", "grille backing", at(-0.68, 0.0, 0.94), 7.0);
    b.bolt_once("boot lid", "tail panel", at(4.165, 0.0, 0.785), 7.0);
    for h in [0.46, 0.80] {
        b.bolt("door ~", "hinge post ~", at(0.810, 0.86, h), 24.0);
    }
    b.bolt("door ~", "lock post ~", at(2.110, 0.86, 0.76), 14.0);
    b.bolt("engine block", "front crossmember", at(0.06, 0.16, 0.32), 32.0);
    b.bolt_once("gearbox", "front floor", at(1.05, 0.0, 0.46), 22.0);
    b.bolt("upper arm ~", "frame rail ~", at(-0.10, 0.45, 0.49), 26.0);
    b.bolt("upper arm ~", "frame rail ~", at(0.12, 0.45, 0.48), 26.0);
    b.bolt("lower arm ~", "front crossmember", at(-0.05, 0.34, 0.29), 30.0);
    b.bolt("lower arm ~", "front crossmember", at(0.09, 0.34, 0.29), 30.0);
    for u in [0.14, 0.23] {
        b.bolt_once("steering box", "frame rail left", at(u, 0.40, 0.43), 14.0);
    }
    b.bolt("radiator", "radiator support", at(-0.63, 0.285, 0.74), 6.0);
    b.bolt("radiator", "radiator support", at(-0.63, 0.285, 0.50), 6.0);
    for u in [3.48, 3.64] {
        b.bolt_once("battery", "boot floor", at(u, 0.46, 0.48), 4.0);
    }
    for y in [0.33, 0.47] {
        b.bolt_once("brake booster", "bulkhead", at(0.67, y, 0.70), 9.0);
    }
    b.bolt_once("heater box", "bulkhead", at(0.66, -0.20, 0.72), 6.0);
    b.bolt_once("heater box", "bulkhead", at(0.66, -0.48, 0.64), 6.0);
    b.bolt("rear arm ~", "axle crossmember", at(2.625, 0.30, 0.280), 30.0);
    b.bolt("rear arm ~", "frame rail ~", at(2.625, 0.44, 0.290), 34.0);
    b.bolt("rear axle", "boot floor", at(3.05, 0.10, 0.52), 22.0);
    for u in [3.56, 3.86] {
        b.bolt("fuel tank", "boot floor", at(u, 0.25, 0.45), 8.0);
    }
    b.bolt_once("spare wheel", "boot floor", at(3.72, -0.40, 0.48), 6.0);
    b.bolt_once("spare wheel", "boot floor", at(3.72, -0.08, 0.48), 6.0);
    b.bolt("silencer ~", "front floor", at(1.55, 0.28, 0.27), 3.0);
    b.bolt("silencer ~", "rear floor", at(1.95, 0.28, 0.27), 3.0);
    b.bolt("tail pipe ~", "frame rail ~", at(3.60, 0.45, 0.33), 2.0);
    b.bolt("exhaust pipe ~", "gearbox", at(0.48, 0.15, 0.38), 3.0);
    for u in [1.42, 1.72] {
        b.bolt("front seat cushion ~", "front floor", at(u, 0.365, 0.35), 10.0);
    }
    for y in [0.25, 0.50] {
        b.bolt("rear seat cushion", "rear floor", at(2.35, y, 0.40), 7.0);
        b.bolt("rear seat back", "rear seat wall", at(2.78, y, 0.75), 6.0);
    }
    b.bolt("roof cover", "roof well", at(3.14, 0.50, 0.91), 6.0);
    b.bolt("roof cover", "roof well", at(3.14, 0.10, 0.91), 6.0);
    b.weld("dash", "scuttle box", 0.12, 0.14, 7.0);
    b.bolt("dash", "hinge post ~", at(0.92, 0.75, 0.84), 9.0);
    b.bolt_once("steering column", "dash", at(1.00, 0.385, 0.780), 8.0);
    b.bolt_once("steering column", "bulkhead", at(0.67, 0.385, 0.620), 6.0);
}

fn make() -> (Vec<Piece>, Vec<Fix>) {
    let mut b = Bench::default();
    shell(&mut b);
    works(&mut b);
    inside(&mut b);
    panels(&mut b);
    glass(&mut b);
    face(&mut b);
    trim(&mut b);
    joints(&mut b);
    b.done()
}
