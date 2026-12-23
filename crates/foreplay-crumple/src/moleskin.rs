// SPDX-License-Identifier: MPL-2.0
//! Moleskin: a big four-wheel-drive wagon of the middle eighties, its roof raised a hand's breadth.
//! Four doors, a tail that opens up and down, a winch on a long steel bumper, and stripes.

use crate::fascia::{Board, ClothSeat, Dial, board, cloth_seat, head_rest, pad_and_blades, stalks};
use crate::kit::{Bench, Car, Drives, Finish, Piece, Trim, Tyre, at, blob, boxed, metal, resample, rod, turned};
use crate::outfit::{Sprung, battery, corners, exhaust, pedals, radiator, round_lamp, servo, settle, skin_of, smooth_min, wheel_box, wheels};
use crate::ranch::{Hut, Ladder, apron, belt, lever, pane, steering_box, straight, support};
use crate::rig::Fix;
use crate::shape::{Curve, Mesh, ease, path, rounded};
use crate::works::{bead, beam, glide, smooth_max, steel_wheel};
use bevy_math::{Quat, Vec2, Vec3};
use std::f32::consts::{FRAC_PI_2, TAU};

pub const CAR: Car = Car {
    name: "moleskin",
    trim: Trim { paint: [0.215, 0.116, 0.076], second: [0.900, 0.560, 0.025], metal: 0.62, seats: [0.500, 0.365, 0.220], carpet: [0.082, 0.058, 0.049] },
    weighs: 2200.0,
    drives: Drives { low: false, top_speed: 40.0, to_sixty: 18.0, grip: 0.76, front_drive: 0.5, redline_rpm: 4200.0, drag_area: 1.72, spring: 50_000.0 },
    make,
};

const REAR: f32 = 2.730;
const TRACK: [f32; 2] = [1.475, 1.460];
const TYRE: Tyre = Tyre { r: 0.376, wide: 0.208, bead: 0.1905, hub: 0.362, blocks: true };
const GAP: f32 = 0.0032;
/// Where the roof is welded on, under the gutter.
const GUTTER: f32 = 1.732;
/// The lower edge of the doors.
const HEM: f32 = 0.500;
/// The gap between the doors.
const MID: f32 = 1.806;
/// The gap between the two halves of the tail.
const SPLIT: f32 = 1.046;
/// The driver sits on the right.
const DRIVER: f32 = -0.385;

const LADDER: Ladder = Ladder {
    rail: &[[-0.610, 0.362, 0.520], [-0.46, 0.362, 0.525], [-0.24, 0.362, 0.590], [0.02, 0.362, 0.622], [0.26, 0.362, 0.600], [0.56, 0.368, 0.520], [0.78, 0.400, 0.500], [1.16, 0.486, 0.495], [1.98, 0.488, 0.495], [2.38, 0.488, 0.560], [2.76, 0.488, 0.590], [3.18, 0.488, 0.560], [3.700, 0.488, 0.555]],
    half: [0.034, 0.056],
    mm: 4.0,
    kg: 88.0,
    horn: [0.150, 2.3],
    cross: &[("nose crossmember", -0.545, 0.0), ("engine crossmember", 0.150, 0.100), ("gearbox crossmember", 1.300, 0.040), ("axle crossmember", 2.460, 0.0), ("tail crossmember", 3.660, 0.0)],
    tyre: TYRE,
    base: REAR,
    track: TRACK,
    gear: [0.200, 0.120],
    discs: [true, false],
    sprung: [Sprung::Leaves { y: 0.440, half: 0.560, n: 6, up: 0.050 }, Sprung::Leaves { y: 0.520, half: 0.640, n: 7, up: 0.050 }],
    axle_kg: [106.0, 98.0],
    transfer: [1.180, 0.500],
    portal: 0.0,
};

const HUT: Hut = Hut {
    skin: whole,
    floor: [0.700, 3.780, 0.800, 0.622],
    hump: 0.140,
    bulkhead: [0.690, 0.790, 0.620, 1.185],
    sill: [0.818, 0.540],
    sill_run: [0.740, 2.180],
    posts: &[
        ("hinge post", 0.044, &[[0.850, 0.540], [0.850, 1.170]]),
        ("screen post", 0.022, &[[0.880, 1.120], [0.940, 1.215], [1.120, 1.480], [1.270, 1.725]]),
        ("centre post", 0.040, &[[1.806, 0.540], [1.806, 1.730]]),
        ("rear post", 0.036, &[[2.180, 0.560], [2.560, 0.900], [2.715, 1.090], [2.690, 1.250], [2.590, 1.730]]),
        ("tail post", 0.034, &[[3.760, 0.660], [3.775, 1.040], [3.735, 1.230], [3.610, 1.670], [3.570, 1.738]]),
    ],
    rail: &[[1.270, 1.738], [2.400, 1.746], [3.600, 1.734]],
    bows: &[("screen header", 1.290, 0.600), ("roof bow 1", 1.440, 0.600), ("roof bow 2", 2.060, 0.610), ("roof bow 3", 2.700, 0.610), ("rear header", 3.540, 0.580)],
    roof: 1.905,
    deep: [0.050, 0.020],
    steel: [2.6e8, 4.0e8],
};

/// Behind the front axle, out from the middle, above the road.
fn q(p: Vec3) -> Vec3 {
    Vec3::new(-p.z, p.x.abs(), p.y)
}

/// Half as wide as the body is, over the crease.
fn girth(u: f32) -> f32 {
    glide(&[[-0.70, 0.802], [-0.50, 0.822], [-0.30, 0.846], [0.0, 0.864], [0.40, 0.868], [1.80, 0.876], [2.70, 0.884], [3.45, 0.880], [3.90, 0.860]], u)
}

/// How far the side stands in from there, at each height: upright, then a shoulder that leans in.
fn side(h: f32) -> f32 {
    glide(&[[0.40, 0.030], [0.50, 0.018], [0.60, 0.005], [0.72, 0.0], [0.96, 0.0], [1.022, 0.003], [1.040, 0.009], [1.120, 0.033], [1.205, 0.062], [1.30, 0.090]], h)
}

/// The lower body stands a little prouder: over the front wheel up to the crease, along the
/// doors up to their fold, and round the rear wheel.
const PROUD: [[f32; 2]; 17] = [
    [-0.90, 0.20], [-0.90, 1.022], [0.10, 1.030], [0.390, 1.026], [0.460, 0.985], [0.735, 0.712], [2.310, 0.712], [2.400, 0.805], [2.480, 0.858], [2.580, 0.888], [2.730, 0.898], [2.880, 0.888], [2.990, 0.850], [3.070, 0.795],
    [3.130, 0.732], [4.10, 0.732], [4.10, 0.20],
];
/// The edge of the front wheel's opening, and of the rear one: behind the front axle, height.
const FRONT_ARCH: [[f32; 2]; 11] = [[-0.540, -0.60], [-0.500, 0.200], [-0.478, 0.480], [-0.415, 0.672], [-0.300, 0.802], [-0.150, 0.870], [0.0, 0.888], [0.150, 0.874], [0.290, 0.812], [0.410, 0.680], [0.500, 0.480]];
const REAR_ARCH: [[f32; 2]; 11] = [[2.235, 0.440], [2.330, 0.650], [2.420, 0.748], [2.520, 0.800], [2.640, 0.824], [2.760, 0.827], [2.880, 0.806], [2.990, 0.750], [3.080, 0.650], [3.140, 0.500], [3.185, 0.20]];

/// How far a place on the side lies above such an edge.
fn over(k: &[[f32; 2]], u: f32, h: f32) -> f32 {
    let e = 0.004;
    // past its ends the line runs on, steeply down
    let line = |u: f32| {
        let (a, z) = (k[0], k[k.len() - 1]);
        if u < a[0] { a[1] + 4.0 * (u - a[0]) } else if u > z[0] { z[1] - 4.0 * (u - z[0]) } else { glide(k, u) }
    };
    let slope = (line(u + e) - line(u - e)) / (2.0 * e);
    (h - line(u)) / (1.0 + slope * slope).sqrt()
}

fn proud(u: f32, h: f32) -> f32 {
    let w = Vec2::new(u, h);
    let step = 0.013 * ease(0.003, -0.014, corners(w, &PROUD, 0.030));
    // a rounded brow over the front wheel
    let brow = if u < 0.9 { let d = over(&FRONT_ARCH, u, h); 0.018 * ease(0.092, 0.046, d) } else { 0.0 };
    step + brow
}

fn top(u: f32, y: f32) -> f32 {
    let mid = glide(&[[-0.70, 0.985], [-0.665, 1.012], [-0.620, 1.062], [-0.575, 1.112], [-0.50, 1.142], [-0.20, 1.182], [0.0, 1.206], [0.31, 1.240], [0.60, 1.262], [0.80, 1.305], [4.0, 1.305]], u);
    let wing = glide(&[[-0.70, 0.985], [-0.665, 1.010], [-0.620, 1.046], [-0.560, 1.084], [-0.45, 1.104], [0.0, 1.138], [0.50, 1.168], [0.80, 1.192], [0.95, 1.205], [4.0, 1.205]], u);
    // a flat raised middle that widens toward the glass
    let e = 0.365 + 0.140 * ((u + 0.50) / 1.10).clamp(0.0, 1.1);
    let flat = mid - 0.008 * (y / 0.4).powi(2);
    let rib = 0.014 * ease(0.048, 0.018, (y - e - 0.062).abs()) * ease(0.14, 0.34, u) * ease(0.70, 0.60, u);
    let low = wing + (mid - wing) * 0.40 * ease(0.86, 0.40, y);
    low + (flat - low) * ease(e + 0.026, e - 0.010, y) + rib
}

/// The front, seen from above and from the side.
fn nose(y: f32, h: f32) -> f32 {
    glide(&[[0.50, -0.610], [0.60, -0.632], [0.72, -0.652], [0.742, -0.668], [1.00, -0.668], [1.02, -0.680]], h) + 0.020 * (y / 0.75).powi(4)
}

fn tail(y: f32, h: f32) -> f32 {
    glide(&[[0.50, 3.790], [0.60, 3.802], [0.66, 3.838], [0.74, 3.860], [1.03, 3.862], [1.06, 3.856], [1.20, 3.826], [1.30, 3.800]], h) - 0.018 * (y / 0.8).powi(4)
        // the plate sits in a dent
        - 0.026 * ease(0.004, -0.022, rounded(Vec2::new(y, h - 0.862), Vec2::new(0.285 - 0.10 * (h - 0.75), 0.128), 0.030))
}

fn lower(p: Vec3) -> f32 {
    let v = q(p);
    let e = 0.004;
    let slope = (top(v.x, v.y + e) - top(v.x, v.y - e)) / (2.0 * e);
    let along = (top(v.x + e, v.y) - top(v.x - e, v.y)) / (2.0 * e);
    let wall = v.y - (girth(v.x) - side(v.z) + proud(v.x, v.z));
    let lid = smooth_max((v.z - top(v.x, v.y)) / (1.0 + slope * slope + along * along).sqrt(), wall * 0.98, 0.034);
    smooth_max(smooth_max(lid, nose(v.y, v.z) - v.x, 0.085), v.x - tail(v.y, v.z), 0.060)
}

fn screen(y: f32, h: f32) -> f32 {
    0.800 + 0.900 * (h.max(1.12) - 1.330) + 0.085 * (y / 0.70).powf(2.6)
}

fn back(h: f32) -> f32 {
    glide(&[[1.10, 3.860], [1.23, 3.812], [1.44, 3.742], [1.72, 3.630], [1.95, 3.530]], h)
}

fn flank(h: f32) -> f32 {
    glide(&[[1.10, 0.838], [1.20, 0.819], [1.40, 0.783], [1.60, 0.740], [1.72, 0.708], [2.0, 0.628]], h)
}

fn cabin(p: Vec3) -> f32 {
    let v = q(p);
    let (u, y) = (v.x, v.y.min(0.95));
    let roof = glide(&[[1.10, 1.742], [1.18, 1.775], [1.27, 1.806], [1.42, 1.832], [1.62, 1.855], [1.82, 1.875], [2.10, 1.895], [2.50, 1.909], [3.10, 1.910], [3.45, 1.896], [3.80, 1.870]], u) - 0.026 * (y / 0.60).powi(2);
    // the front of the roof is lower and its edge tighter
    let round = 0.110 + 0.110 * ease(1.25, 2.10, u);
    let lid = smooth_max((v.z - roof) * 0.985, (y - flank(v.z)) * 0.972, round);
    let front = smooth_max(lid, (screen(y, v.z) - u) * 0.743, 0.050);
    smooth_max(front, (u - back(v.z) + 0.022 * (y / 0.7).powi(4)) * 0.935, 0.110)
}

fn whole(p: Vec3) -> f32 {
    if p.y < 1.0 { lower(p) } else { smooth_min(lower(p), cabin(p), 0.008) }
}

fn arch(p: Vec3) -> f32 {
    let v = q(p);
    if v.y < 0.45 { return 0.2; }
    over(if v.x < 1.3 { &FRONT_ARCH } else { &REAR_ARCH }, v.x, v.z)
}

fn hem_line(u: f32) -> f32 {
    glide(&[[-0.70, 0.560], [-0.480, 0.560], [-0.40, 0.470], [3.10, 0.470], [3.18, 0.545], [3.60, 0.580], [3.90, 0.600]], u)
}

fn wind(p: Vec3) -> f32 {
    let v = q(p);
    corners(Vec2::new(v.y, v.z), &[[-0.5, 1.300], [0.400, 1.294], [0.700, 1.262], [0.640, 1.560], [0.585, 1.722], [-0.5, 1.742]], 0.034).max(v.x - screen(v.y, v.z) - 0.050)
}

/// Front door, rear door in two panes, and the long one behind.
fn side_glass(p: Vec3) -> [f32; 4] {
    let v = q(p);
    let w = Vec2::new(v.x, v.z);
    let out = 0.45 - v.y;
    [
        corners(w, &[[1.002, 1.222], [1.318, 1.682], [1.764, 1.682], [1.756, 1.222]], 0.018).max(out),
        corners(w, &[[1.876, 1.222], [1.884, 1.682], [2.346, 1.682], [2.346, 1.222]], 0.014).max(out),
        corners(w, &[[2.366, 1.222], [2.366, 1.682], [2.524, 1.682], [2.598, 1.222]], 0.014).max(out),
        corners(w, &[[2.722, 1.222], [2.668, 1.672], [3.448, 1.668], [3.588, 1.222]], 0.056).max(out),
    ]
}

fn rear_light(p: Vec3) -> f32 {
    let v = q(p);
    corners(Vec2::new(v.y, v.z), &[[-0.5, 1.236], [0.648, 1.240], [0.578, 1.644], [-0.5, 1.656]], 0.044).max(3.2 - v.x)
}

fn front_door(p: Vec3) -> f32 {
    let v = q(p);
    corners(Vec2::new(v.x, v.z), &[[0.800, HEM], [0.800, 1.176], [0.918, 1.208], [1.292, 1.712], [MID, 1.712], [MID, HEM]], 0.016).max(0.45 - v.y)
}

fn rear_door(p: Vec3) -> f32 {
    let v = q(p);
    corners(Vec2::new(v.x, v.z), &[[MID, HEM], [MID, 1.712], [2.566, 1.712], [2.652, 1.225], [2.688, 1.080], [2.688, 0.40], [2.10, 0.40], [2.10, HEM]], 0.012).max(0.45 - v.y)
}

fn hood(p: Vec3) -> f32 {
    let v = q(p);
    corners(Vec2::new(v.x, v.y), &[[-0.90, -0.4], [-0.90, 0.722], [0.604, 0.742], [0.604, -0.4]], 0.020).max(1.014 - v.z)
}

/// Both halves of the tail together.
fn gate(p: Vec3) -> f32 {
    let v = q(p);
    corners(Vec2::new(v.y, v.z), &[[-0.4, 0.700], [0.742, 0.700], [0.742, 1.046], [0.728, 1.215], [0.632, 1.704], [-0.4, 1.716]], 0.024).max(3.2 - v.x)
}

/// Round the front at height `h`: `s` runs outward from the middle and back along the wing.
fn round(s: f32, h: f32, off: f32) -> Vec3 {
    const R: f32 = 0.085;
    let turn = s.abs() - 0.735;
    let (u, y) = if turn < 0.0 { (-0.668, s.abs()) } else if turn < R * FRAC_PI_2 { let (sn, c) = (turn / R).sin_cos(); (-0.583 - R * c, 0.735 + R * sn) } else { (-0.583 + turn - R * FRAC_PI_2, 0.820) };
    settle(&lower, at(u, y * s.signum(), h), off)
}

fn mild() -> crate::vehicle::Matter {
    metal(1.95e8, 3.3e8, 0.75)
}

fn panels(b: &mut Bench) {
    let mild = mild();
    let fold = |m: Mesh, r: f32, d: f32| m.hem(r, d, |p| p.x.abs() > 1e-4);
    let skin = skin_of(whole, at(3.95, 0.0, 0.44), at(-0.74, 0.95, 1.98), 0.017, 0.0005);
    let glass = skin.clone();
    let all = |p: Vec3| side_glass(p).into_iter().fold(rear_light(p), f32::min);
    let s = skin.drop(|p| p.y - hem_line(-p.z)).drop(arch).drop(wind).drop(all);

    b.stage = 5;
    pane(b, "windscreen", &glass.keep(|p| wind(p) + 0.004), true, true, 15.0, [0.012, 0.008], "screen frame");
    b.stage = 6;
    pane(b, "rear window", &glass.keep(|p| rear_light(p) + 0.004), true, false, 8.0, [0.012, 0.008], "hatch");
    for (i, (n, on, kg)) in [("front door glass ~", "front door ~", 4.6f32), ("rear door glass ~", "rear door ~", 4.0), ("rear door quarter glass ~", "rear door ~", 1.6), ("side window ~", "quarter panel ~", 6.5)].into_iter().enumerate() {
        if i == 3 { b.stage = 5; }
        pane(b, n, &glass.keep(|p| side_glass(p)[i] + 0.004), false, false, kg, [0.010, 0.007], on);
    }

    let (lid, s) = (s.keep(|p| hood(p) + GAP), s.drop(|p| hood(p) - GAP));
    let (tails, s) = (s.keep(|p| gate(p) + GAP), s.drop(|p| gate(p) - GAP));
    let (front, s) = (s.keep(|p| front_door(p) + GAP), s.drop(|p| front_door(p) - GAP));
    let (rear, s) = (s.keep(|p| rear_door(p) + GAP), s.drop(|p| rear_door(p) - GAP));
    b.stage = 2;
    let (roof, s) = (s.keep(|p| GUTTER - p.y), s.drop(|p| GUTTER - p.y));
    let moon = |p: Vec3| if p.y < 1.6 { 0.3 } else { rounded(Vec2::new(-p.z - 1.735, p.x), Vec2::new(0.250, 0.435), 0.050) };
    b.sheet("roof", fold(roof.drop(moon), 0.002, 0.014).both(), Finish::Paint, 1.0, 25.0, &mild);
    // tinted glass that slides back, and the seal round it
    let lid_ = |g: f32| Mesh::grid(22, 40, move |s, t| { let (u, y) = (1.485 + g + (0.500 - 2.0 * g) * s, (0.435 - g) * (2.0 * t - 1.0)); HUT.under(u, y, 0.004) }).keep(move |p| moon(p) + g);
    b.sheet("sunroof glass", lid_(0.010), Finish::Pane, 5.0, 11.0, &crate::kit::toughened());
    b.weld("sunroof glass", "roof", 0.05, 0.05, 5.0);
    b.rides("sunroof shade", lid_(0.012).moved(Vec3::Y * -0.018), Finish::Black, 1.0, "roof");
    let ring: Vec<Vec3> = (0..160).map(|i| { let a = i as f32 / 160.0 * TAU; let (sn, c) = a.sin_cos(); let f = |k: f32| k.signum() * k.abs().powf(0.30); HUT.under(1.735 + 0.244 * f(c), 0.429 * f(sn), -0.001) }).collect();
    b.rides("sunroof seal", bead(&ring, 0.007, 0.005, true), Finish::Rubber, 0.8, "roof");

    b.stage = 6;
    // the stripes are cut from the panels they lie on
    for (n, m) in [("front door", &front), ("rear door", &rear)] {
        stripes(b, n, m, &format!("{n} ~"));
    }
    b.sheet("front door ~", fold(front, 0.0020, 0.026), Finish::Paint, 1.0, 24.0, &mild);
    b.sheet("rear door ~", fold(rear, 0.0020, 0.026), Finish::Paint, 1.0, 21.0, &mild);

    // ahead of the front door
    let ahead = |p: Vec3| -p.z - glide(&[[0.40, 0.800], [1.176, 0.800], [1.215, 0.910], [1.735, 1.300]], p.y);
    let (fore, behind) = (s.keep(ahead), s.drop(ahead));
    let brow = |p: Vec3| (1.212 - p.y).max(0.612 + p.z);
    let edge = |p: Vec3| (p.x.abs() - 0.742).max(0.606 + p.z);
    let frame = |p: Vec3| brow(p).min(edge(p));
    b.stage = 7;
    b.sheet("screen frame", fold(fore.keep(frame), 0.002, 0.012).both(), Finish::Paint, 1.1, 13.0, &mild);
    let fore = fore.drop(|p| frame(p) - GAP * 0.5);
    let grille = |p: Vec3| corners(Vec2::new(p.x.abs(), p.y), &[[-0.3, 0.742], [0.412, 0.742], [0.412, 1.006], [-0.3, 1.006]], 0.012).max(-p.z + 0.60);
    let prow = |p: Vec3| (-p.z + 0.600).max(p.x.abs() - 0.700);
    b.sheet("nose panel", fold(fore.keep(prow), 0.002, 0.012).drop(grille).drop(|p| Vec2::new(p.x - 0.548, p.y - 0.874).length() - 0.092).both(), Finish::Paint, 1.1, 8.0, &mild);
    let wing = fore.drop(|p| prow(p) - 0.0010);
    stripes(b, "wing", &wing, "front wing ~");
    b.sheet("front wing ~", fold(wing, 0.0025, 0.020), Finish::Paint, 1.0, 13.0, &mild);
    b.stage = 2;
    let flank_ = behind.keep(|p| 0.300 - p.x.abs());
    stripes(b, "quarter", &flank_, "quarter panel ~");
    b.sheet("quarter panel ~", fold(flank_, 0.0020, 0.018), Finish::Paint, 1.0, 27.0, &mild);
    b.sheet("tail panel", fold(behind.keep(|p| p.x.abs() - 0.304), 0.002, 0.012).both(), Finish::Paint, 1.1, 4.0, &mild);
    b.weld("tail panel", "quarter panel ~", 0.03, 0.03, 8.0);

    b.stage = 9;
    b.sheet("hood", fold(lid.clone(), 0.0025, 0.016).both(), Finish::Paint, 1.0, 18.0, &mild);
    let brace = |p: Vec3| {
        let v = q(p);
        (-(hood(p) + 0.085)).min((v.y - 0.46 * ((v.x + 0.02) / 0.52).abs()).abs() - 0.040).min((v.x + 0.525).abs() - 0.034).max(hood(p) + 0.022).max(-0.560 - v.x)
    };
    b.sheet("hood frame", lid.offset(-0.018).keep(brace).hem(0.004, 0.006, |p| p.x.abs() > 1e-4).both(), Finish::Under, 0.8, 9.0, &mild);

    // the upper half swings up with its window, the lower one drops
    b.stage = 6;
    let (up, low) = (tails.keep(|p| SPLIT + 0.5 * GAP - p.y), tails.keep(|p| p.y - SPLIT + 0.5 * GAP));
    b.sheet("hatch", fold(up.clone(), 0.0020, 0.020).both(), Finish::Paint, 1.0, 16.0, &mild);
    b.sheet("hatch frame", up.offset(-0.020).keep(|p| (0.018 - rear_light(p)).max(gate(p) + 0.018).max(SPLIT + 0.016 - p.y)).hem(0.004, 0.010, |p| p.x.abs() > 1e-4).both(), Finish::Under, 1.0, 8.0, &mild);
    b.sheet("tailgate", fold(low.clone(), 0.0020, 0.020).both(), Finish::Paint, 1.0, 13.0, &mild);
    b.sheet("tailgate frame", low.offset(-0.022).keep(|p| (-(gate(p) + 0.080)).min((p.y - SPLIT + 0.070).abs() - 0.055).max(gate(p) + 0.018).max(p.y - SPLIT + 0.014)).hem(0.004, 0.010, |p| p.x.abs() > 1e-4).both(), Finish::Under, 1.2, 8.0, &mild);

    // a bright gutter from the foot of the screen, over the doors, to the back
    b.stage = 2;
    let drip: Vec<Vec3> = path(&[at(0.905, 0.80, 1.232), at(1.080, 0.76, 1.462), at(1.250, 0.71, 1.690), at(1.310, 0.70, 1.730), at(1.420, 0.70, 1.737), at(2.40, 0.70, 1.740), at(3.40, 0.70, 1.735), at(3.590, 0.67, 1.728)], 0.02).into_iter().map(|p| settle(&whole, p, 0.006)).collect();
    b.rides("gutter ~", Mesh::sweep(&drip, &[[-0.004, -0.012], [0.010, -0.010], [0.012, 0.003], [0.007, 0.003], [0.005, -0.004], [-0.004, -0.004]].map(Vec2::from), true, false, |_| Vec3::X, |_| 1.0).with(&bead(&drip, 0.0065, 0.0060, false)), Finish::Chrome, 1.0, "roof");
    let hoop_: Vec<Vec3> = (0..=40).map(|i| settle(&whole, at(3.60, 0.660 * (i as f32 / 20.0 - 1.0), 1.728), 0.005)).collect();
    b.rides("tail gutter", bead(&hoop_, 0.007, 0.007, false), Finish::Paint, 0.6, "roof");
}

/// Tape in four colours: a band over the front wheel, a slanted block behind it, and a long frame
/// from the front door to the tail. `m` is the panel it is stuck to.
fn stripes(b: &mut Bench, name: &str, m: &Mesh, on: &str) {
    let tape = m.clone().offset(0.0011);
    // each field runs from 0 to 1 across its band; outside it is out of range
    let band = |p: Vec3| {
        let (u, h) = (-p.z, p.y);
        let lo = glide(&[[-0.46, 1.0415], [-0.10, 1.046], [0.30, 1.056], [0.38, 1.052], [0.43, 1.036], [0.52, 0.94]], u);
        let hi = glide(&[[-0.46, 1.050], [-0.10, 1.082], [0.30, 1.120], [0.42, 1.122], [0.52, 1.098], [0.62, 1.046], [0.72, 0.99]], u);
        ((h - lo) / (hi - lo).max(0.004), (1.0395 - h).max(-0.45 - u).max(u - 0.795))
    };
    let block = |p: Vec3| {
        let (u, h) = (-p.z, p.y);
        let k = (1.006 - h) / 0.27;
        let (l, r) = (0.500 + 0.285 * k, 0.800 + 0.175 * k);
        ((u - l) / (r - l), (h - 1.006).max(0.742 - h))
    };
    let outer = [[0.836f32, 1.006f32], [3.770, 1.006], [3.770, 0.752], [1.010, 0.752]];
    let inner = [[1.010f32, 0.964f32], [3.722, 0.964], [3.722, 0.794], [1.118, 0.794]];
    let frame = |p: Vec3| {
        let w = Vec2::new(-p.z, p.y);
        let (a, i) = (corners(w, &outer, 0.002), corners(w, &inner, 0.002));
        // over the rear wheel the frame gives way to the swell of the body
        (-a / (i - a).max(1e-4), a.max(-i).max(0.002 - corners(w, &PROUD, 0.030)))
    };
    let mut cut = |n: &str, f: &dyn Fn(Vec3) -> (f32, f32), bands: [(Finish, f32, f32); 4]| {
        for (i, (finish, a, z)) in bands.into_iter().enumerate() {
            let piece = tape.keep(|p| f(p).1).keep(|p| (a - f(p).0) * 0.05).keep(|p| (f(p).0 - z) * 0.05);
            if piece.area() > 2e-5 {
                b.rides(&format!("{name} {n} {} ~", i + 1), piece, finish, 0.01, on);
            }
        }
    };
    if name == "wing" {
        cut("band", &band, [(Finish::White, 0.0, 0.20), (Finish::Second, 0.20, 0.40), (Finish::Amber, 0.40, 0.62), (Finish::Red, 0.62, 1.0)]);
    }
    if name == "wing" || name == "front door" {
        cut("block", &block, [(Finish::White, 0.0, 0.17), (Finish::Second, 0.17, 0.33), (Finish::Amber, 0.33, 0.55), (Finish::Red, 0.55, 1.0)]);
    }
    if name != "wing" {
        cut("frame", &frame, [(Finish::Red, 0.0, 0.42), (Finish::Amber, 0.42, 0.62), (Finish::Second, 0.62, 0.78), (Finish::White, 0.78, 1.0)]);
    }
}

fn face(b: &mut Bench) {
    b.stage = 8;
    // a black egg crate behind five bright bars
    let f = |y: f32, h: f32, d: f32| settle(&lower, at(-0.668, y, h), -d);
    let mut crate_ = Mesh::default();
    for i in 0..19 {
        let y = 0.044 * (i as f32 - 9.0);
        crate_.add(&boxed(f(y, 0.874, 0.034), [0.0022, 0.126, 0.014], 0.001));
    }
    for i in 0..6 {
        let h = 0.750 + 0.0495 * i as f32;
        crate_.add(&bead(&(0..=20).map(|k| f(0.408 * (k as f32 / 10.0 - 1.0), h, 0.034)).collect::<Vec<_>>(), 0.012, 0.0022, false));
    }
    b.caged("grille", crate_, Mesh::grid(12, 30, |s, t| f(0.420 * (2.0 * t - 1.0), 0.738 + 0.270 * s, 0.022)), Finish::Black, 1.2, 3.0, &mild());
    let mut bars = Mesh::default();
    for i in 0..5 {
        let h = 0.775 + 0.0495 * i as f32;
        let l: Vec<Vec3> = (0..=24).map(|k| f(0.404 * (k as f32 / 12.0 - 1.0), h, 0.004)).collect();
        bars.add(&Mesh::sweep(&l, &[[-0.012, -0.0070], [0.004, -0.0070], [0.0065, -0.0040], [0.0065, 0.0040], [0.004, 0.0070], [-0.012, 0.0070]].map(Vec2::from), true, false, |_| Vec3::Y, |_| 1.0));
    }
    b.rides("grille bars", bars, Finish::Alloy, 1.2, "grille");
    let k: Vec<Vec3> = [[-0.410f32, 0.745f32], [0.410, 0.745], [0.410, 1.003], [-0.410, 1.003]].iter().map(|w| f(w[0], w[1], 0.0)).collect();
    let mut ring = vec![];
    for i in 0..4 {
        ring.extend((0..40).map(|j| { let p = k[i].lerp(k[(i + 1) % 4], j as f32 / 40.0); settle(&lower, p, 0.0) }));
    }
    b.rides("grille surround", bead(&ring, 0.0055, 0.0065, true), Finish::Chrome, 0.8, "nose panel");

    // a grey plate wraps round each corner, with a lamp and an amber turn lamp let into it
    let (s0, s1, h0, h1) = (0.424f32, 0.972f32, 0.748f32, 1.000f32);
    let plate = Mesh::grid(60, 130, |a, t| {
        let (s, h) = (s0 + (s1 - s0) * t, h0 + (h1 - h0) * a);
        let r = Vec2::new(s - 0.548, h - 0.874).length();
        round(s, h, 0.003 - 0.012 * ease(0.112, 0.094, r))
    });
    b.sheet("lamp plate ~", plate.drop(|p| if p.z > 0.60 { Vec2::new(p.x - 0.548, p.y - 0.874).length() - 0.090 } else { 1.0 }).hem(0.002, 0.006, |_| true), Finish::Silver, 1.0, 1.4, &mild());
    round_lamp(b, "headlamp", at(-0.664, 0.548, 0.874), Vec3::Z, 0.086, "lamp plate ~");
    let line = |s: f32, h: f32, o: f32| round(s, h, o);
    let mut ring = vec![];
    for i in 0..50 { ring.push(line(s0 + (s1 - s0) * i as f32 / 50.0, h0, 0.004)); }
    for i in 0..20 { ring.push(line(s1, h0 + (h1 - h0) * i as f32 / 20.0, 0.004)); }
    for i in 0..50 { ring.push(line(s1 - (s1 - s0) * i as f32 / 50.0, h1, 0.004)); }
    for i in 0..20 { ring.push(line(s0, h1 - (h1 - h0) * i as f32 / 20.0, 0.004)); }
    b.rides("lamp surround ~", bead(&resample(&ring, 240), 0.0062, 0.0070, true), Finish::Chrome, 0.6, "lamp plate ~");
    let lens = |a: f32, z: f32, out: f32, rib: f32| Mesh::grid(40, 70, move |s, t| {
        let (p, r) = (2.0 * t - 1.0, 2.0 * s - 1.0);
        let h = a + (z - a) * s;
        round(0.690 + 0.198 * t, h, 0.003 + out * ((1.0 - p.powi(12)) * (1.0 - r.powi(12))).max(0.0).powf(0.4) + rib * (t * 90.0).sin())
    });
    b.rides("turn lamp ~", lens(0.838, 0.976, 0.013, 0.0007), Finish::AmberLens, 0.25, "lamp plate ~");
    b.rides("side light ~", lens(0.772, 0.834, 0.013, 0.0007), Finish::LampGlass, 0.12, "lamp plate ~");
    b.rides("turn lamp reflector ~", lens(0.768, 0.980, 0.0015, 0.0), Finish::Mirror, 0.1, "lamp plate ~");
    let mut rim = vec![];
    for (s, h) in [(0.686f32, 0.766f32), (0.892, 0.766), (0.892, 0.982), (0.686, 0.982)].windows(2).flat_map(|w| (0..30).map(|i| { let t = i as f32 / 30.0; (w[0].0 + (w[1].0 - w[0].0) * t, w[0].1 + (w[1].1 - w[0].1) * t) }).collect::<Vec<_>>()).chain((0..30).map(|i| (0.892 - 0.206 * i as f32 / 30.0, 0.982))).chain((0..30).map(|i| (0.686, 0.982 - 0.216 * i as f32 / 30.0))) {
        rim.push(round(s, h, 0.005));
    }
    b.rides("turn lamp rim ~", bead(&resample(&rim, 160), 0.0045, 0.0065, true), Finish::Black, 0.1, "lamp plate ~");
    // a jet under each lamp washes its glass
    b.rides("headlamp washer ~", boxed(at(-0.672, 0.600, 0.722), [0.030, 0.010, 0.022], 0.007).with(&boxed(at(-0.690, 0.600, 0.728), [0.016, 0.009, 0.010], 0.004)), Finish::Black, 0.1, "nose panel");
    winch(b);
}

/// The long front bumper, its deck of slats, and the electric winch that stands on it.
fn winch(b: &mut Bench) {
    let bar = metal(2.8e8, 4.4e8, 0.6);
    b.stage = 8;
    let prof = [[-0.030f32, 0.046f32], [0.014, 0.046], [0.044, 0.028], [0.052, 0.000], [0.014, -0.092], [-0.030, -0.092]].map(Vec2::from);
    let run = |a: f32, z: f32, n: usize| (0..=n).map(|i| at(-0.950, a + (z - a) * i as f32 / n as f32, 0.506)).collect::<Vec<_>>();
    // the sweep's first axis points ahead
    b.sheet("front bumper", Mesh::sweep(&run(0.790, -0.790, 60), &prof, true, false, |_| Vec3::Y, |_| 1.0), Finish::Chrome, 2.6, 20.0, &bar);
    let cap: Vec<Vec3> = path(&[at(-0.951, 0.772, 0.506), at(-0.948, 0.806, 0.506), at(-0.915, 0.836, 0.506), at(-0.860, 0.848, 0.506), at(-0.730, 0.850, 0.506)], 0.012);
    let fat = prof.map(|p| p * 1.07);
    b.rides("front bumper end ~", Mesh::sweep(&cap.into_iter().rev().collect::<Vec<_>>(), &fat, true, false, |_| Vec3::Y, |_| 1.0), Finish::Black, 1.6, "front bumper");
    // a tray of round slats between bumper and grille
    let mut slats = Mesh::default();
    for i in 0..27 {
        let y = 0.058 * (i as f32 - 13.0);
        slats.add(&boxed(at(-0.795, y, 0.545), [0.020, 0.005, 0.135], 0.004));
    }
    for u in [-0.915f32, -0.680] {
        slats.add(&boxed(at(u, 0.0, 0.534), [0.780, 0.006, 0.020], 0.003));
    }
    b.rides("bumper tray", slats, Finish::Black, 9.0, "front bumper");
    let studs = [-0.70f32, -0.56, 0.30, 0.44, 0.58, 0.72].iter().fold(Mesh::default(), |m, y| m.with(&turned(at(-0.905, *y, 0.550), Vec3::Y, &[[0.0, 0.011], [0.004, 0.011], [0.005, 0.008], [0.013, 0.008], [0.014, 0.0]], 6)));
    b.rides("bumper tray bolts", studs, Finish::Steel, 0.2, "front bumper");
    b.sheet("front bumper bracket ~", beam(&[at(-0.930, 0.362, 0.490), at(-0.76, 0.362, 0.500), at(-0.560, 0.362, 0.516)], 0.012, 0.046), Finish::Under, 5.0, 5.0, &bar);

    let g = "winch";
    let (u, h) = (-0.800f32, 0.640f32);
    let ends = [-0.262f32, -0.236, 0.108, 0.134].iter().fold(Mesh::default(), |m, y| m.with(&boxed(at(u, *y, h - 0.002), [0.005, 0.090, 0.094], 0.006)));
    let ties = [[-0.080f32, 0.080f32], [0.080, 0.080], [-0.080, -0.076], [0.080, -0.076]].iter().fold(ends, |m, k| m.with(&rod(at(u + k[0], -0.262, h + k[1]), at(u + k[0], 0.134, h + k[1]), 0.0085)));
    b.lump("winch frame", ties.with(&boxed(at(u, -0.064, h - 0.088), [0.215, 0.006, 0.092], 0.003)), Finish::Black, 16.0, g);
    // wire rope, wound tight
    let mut rope = Mesh::default();
    for i in 0..30 {
        rope.add(&crate::outfit::hoop(at(u, -0.222 + 0.0108 * i as f32, h), Vec3::X, 0.052 + 0.0015 * (i % 2) as f32, 0.0052, 0.0052));
    }
    b.inner("winch rope", rope, Finish::Steel, 6.0, g);
    b.inner("winch drum", turned(at(u, -0.236, h), Vec3::X, &[[0.0, 0.0], [0.0, 0.082], [0.006, 0.082], [0.007, 0.046], [0.337, 0.046], [0.338, 0.082], [0.344, 0.082], [0.344, 0.0]], 44), Finish::Iron, 7.0, g);
    // the motor lies over it, its gears in a bright case at one end
    let m = at(u + 0.030, 0.0, h + 0.150);
    b.inner("winch motor", turned(m + Vec3::X * -0.080, Vec3::X, &[[0.0, 0.0], [0.0, 0.044], [0.012, 0.050], [0.180, 0.050], [0.186, 0.046], [0.236, 0.046], [0.246, 0.036], [0.250, 0.0]], 40), Finish::Black, 9.0, g);
    b.inner("winch gear case", Mesh::sweep(&path(&[m + Vec3::new(-0.070, 0.0, 0.0), m + Vec3::new(-0.130, 0.004, 0.0), m + Vec3::new(-0.172, -0.030, 0.0), m + Vec3::new(-0.180, -0.090, 0.0)], 0.008), &crate::kit::ellipse(0.054, 0.058, 28), true, false, |_| Vec3::Z, |t| 1.0 - 0.10 * (1.0 - t)).with(&boxed(m + Vec3::new(-0.180, -0.088, 0.0), [0.066, 0.008, 0.070], 0.004)), Finish::Alloy, 7.0, g);
    b.inner("winch relay box", boxed(m + Vec3::new(0.060, 0.092, 0.0), [0.098, 0.036, 0.050], 0.010), Finish::Black, 2.0, g);
    b.inner("winch label", boxed(m + Vec3::new(0.030, 0.094, 0.0508), [0.034, 0.016, 0.0006], 0.0004), Finish::White, 0.01, g);
    // a finned brake at the other end
    let wheel = (0..16).fold(turned(at(u, 0.145, h), Vec3::X, &[[0.0, 0.0], [0.0, 0.076], [0.010, 0.080], [0.012, 0.040], [0.040, 0.034], [0.046, 0.0]], 40), |w, i| { let (s, c) = (i as f32 / 16.0 * TAU).sin_cos(); w.with(&boxed(Vec3::ZERO, [0.013, 0.021, 0.0022], 0.001).turned(Quat::from_rotation_x(i as f32 / 16.0 * TAU)).moved(at(u, 0.166, h) + Vec3::new(0.0, 0.056 * c, 0.056 * s))) });
    b.inner("winch brake", wheel, Finish::Iron, 4.0, g);
    let lead = |y: f32| Mesh::tube(&path(&[m + Vec3::new(0.120, 0.080, -0.02), m + Vec3::new(0.200, 0.040 + y, -0.03), m + Vec3::new(0.230, -0.060, -0.07), at(-0.655, 0.235, 0.660 + y)], 0.012), 0.006, 10);
    b.inner("winch cables", lead(0.0).with(&lead(0.020)), Finish::Rubber, 1.0, g);
    for (y, d) in [(-0.24f32, -0.07f32), (-0.24, 0.07), (0.12, -0.07), (0.12, 0.07)] {
        b.bolt_once("winch frame", "front bumper", at(-0.930 + d.max(0.0) * 0.3, y, 0.548), 26.0);
    }

    // two yellow fog lamps behind wire
    for (n, y) in [("left", 0.318f32), ("right", -0.372)] {
        let c = at(-0.742, y, 0.768);
        let (r, on) = (0.083f32, "front bumper");
        let dome = |r: f32, o: f32| Mesh::grid(20, 60, move |a, t| { let (s, k) = (t * TAU).sin_cos(); c + Vec3::new(r * a * k, r * a * s, o + 0.020 * (1.0 - a * a)) });
        b.rides(&format!("fog lamp lens {n}"), dome(r, 0.0), Finish::Second, 0.4, on);
        let mut wire = Mesh::default();
        for i in 0..9 {
            let x = (i as f32 - 4.0) * 0.0180;
            let long = (r * r - x * x).max(0.0).sqrt();
            for across in [false, true] {
                let l: Vec<Vec3> = (0..=14).map(|k| { let z = long * (k as f32 / 7.0 - 1.0); let (a, q) = if across { (z, x) } else { (x, z) }; c + Vec3::new(a, q, 0.004 + 0.020 * (1.0 - (a * a + q * q) / (r * r))) }).collect();
                wire.add(&Mesh::tube(&l, 0.0010, 5));
            }
        }
        b.rides(&format!("fog lamp mesh {n}"), wire, Finish::Black, 0.1, on);
        let shell = turned(c, Vec3::NEG_Z, &[[-0.008, r + 0.002], [-0.008, r + 0.007], [0.012, r + 0.008], [0.030, r], [0.060, 0.050], [0.070, 0.0]], 48).with(&rod(at(-0.710, y, 0.700), at(-0.715, y, 0.548), 0.010)).with(&boxed(at(-0.715, y, 0.548), [0.030, 0.005, 0.026], 0.003));
        b.rides(&format!("fog lamp shell {n}"), shell, Finish::Black, 1.0, on);
    }
    // the plate stands up on the left
    let c = at(-0.930, 0.360, 0.660);
    b.rides("front plate frame", boxed(c, [0.170, 0.088, 0.004], 0.004).with(&rod(c - Vec3::Y * 0.11, c - Vec3::Y * 0.08, 0.006)), Finish::White, 0.6, "front bumper");
    b.rides("front plate", boxed(c + Vec3::Z * 0.0045, [0.160, 0.078, 0.001], 0.0008), Finish::Black, 0.2, "front bumper");
}

fn stern(b: &mut Bench) {
    let bar = metal(2.8e8, 4.4e8, 0.6);
    b.stage = 2;
    // tall lamps wrap round the corners: amber, clear and red
    let wrap = |s: f32, h: f32, off: f32| {
        const R: f32 = 0.070;
        let turn = s - 0.040;
        let (u, y) = if turn < 0.0 { (3.852, 0.790 + s) } else if turn < R * FRAC_PI_2 { let (sn, c) = (turn / R).sin_cos(); (3.782 + R * c, 0.830 + R * sn) } else { (3.782 - turn + R * FRAC_PI_2, 0.900) };
        settle(&lower, at(u, y, h), off)
    };
    let lens = move |a: f32, z: f32, out: f32, rib: f32| Mesh::grid(30, 60, move |s, t| {
        let (p, r) = (2.0 * t - 1.0, 2.0 * s - 1.0);
        wrap(-0.034 + 0.206 * t, a + (z - a) * s, 0.003 + out * ((1.0 - p.powi(12)) * (1.0 - r.powi(10))).max(0.0).powf(0.4) + rib * (s * 40.0).sin())
    });
    for (n, a, z, f) in [("rear turn lamp ~", 0.932f32, 1.016f32, Finish::AmberLens), ("reversing lamp ~", 0.886, 0.929, Finish::LampGlass), ("tail lamp ~", 0.770, 0.883, Finish::RedLens)] {
        b.rides(n, lens(a, z, 0.014, 0.0006), f, 0.25, "quarter panel ~");
    }
    b.rides("tail lamp backing ~", lens(0.768, 1.018, 0.001, 0.0), Finish::White, 0.1, "quarter panel ~");
    let mut rim = vec![];
    let k = [(-0.037f32, 0.766f32), (0.175, 0.766), (0.175, 1.020), (-0.037, 1.020)];
    for i in 0..4 {
        let (a, z) = (k[i], k[(i + 1) % 4]);
        rim.extend((0..40).map(|j| { let t = j as f32 / 40.0; wrap(a.0 + (z.0 - a.0) * t, a.1 + (z.1 - a.1) * t, 0.005) }));
    }
    b.rides("tail lamp rim ~", bead(&resample(&rim, 200), 0.0045, 0.0070, true), Finish::Black, 0.2, "quarter panel ~");
    // louvres let stale air out behind the last window
    let side = |u: f32, h: f32, o: f32| settle(&cabin, at(u, 0.76, h), o);
    let lean = |h: f32| -0.40 * (h - 1.31);
    b.rides("air outlet ~", Mesh::grid(14, 12, |s, t| { let h = 1.232 + 0.156 * s; side(3.652 + 0.082 * t + lean(h), h, 0.002) }), Finish::Black, 0.2, "quarter panel ~");
    let fins = (0..6).fold(Mesh::default(), |m, i| { let h = 1.246 + 0.0256 * i as f32; m.with(&bead(&(0..=8).map(|k| side(3.654 + 0.0097 * k as f32 + lean(h), h, 0.006)).collect::<Vec<_>>(), 0.007, 0.0045, false)) });
    b.rides("air outlet fins ~", fins, Finish::Black, 0.1, "quarter panel ~");

    b.stage = 6;
    let on = |y: f32, h: f32, o: f32| settle(&whole, at(3.86, y, h), o);
    b.rides("rear plate", boxed(on(0.0, 0.850, 0.008), [0.168, 0.080, 0.002], 0.001), Finish::White, 0.4, "tailgate");
    b.rides("rear plate face", boxed(on(0.0, 0.850, 0.0105), [0.158, 0.070, 0.0006], 0.0004), Finish::Black, 0.1, "tailgate");
    b.rides("tailgate handle", boxed(on(0.0, 0.980, 0.016), [0.235, 0.026, 0.018], 0.012).with(&boxed(on(0.0, 0.952, 0.012), [0.215, 0.006, 0.012], 0.004)), Finish::Black, 0.8, "tailgate");
    b.rides("plate lamps", [-0.12f32, 0.12].iter().fold(Mesh::default(), |m, y| m.with(&boxed(on(*y, 0.945, 0.016), [0.026, 0.005, 0.010], 0.003))), Finish::LampGlass, 0.1, "tailgate");
    b.rides("hatch lock", turned(on(0.0, 1.150, 0.0), Vec3::new(0.0, 0.2, -1.0), &[[0.0, 0.017], [0.008, 0.016], [0.010, 0.009], [0.012, 0.0]], 28), Finish::Chrome, 0.1, "hatch");
    // wiper on the left of the glass
    let g = |y: f32, h: f32, o: f32| settle(&cabin, at(3.80, y, h), o);
    let pivot = g(0.060, 1.205, 0.012);
    b.rides("rear wiper", turned(pivot - Vec3::NEG_Z * 0.012, Vec3::NEG_Z, &[[0.0, 0.018], [0.022, 0.015], [0.028, 0.0]], 24).with(&Mesh::tube(&path(&[pivot, g(0.150, 1.270, 0.024), g(0.300, 1.292, 0.020)], 0.02), 0.0055, 10)).with(&Mesh::tube(&(0..=20).map(|i| g(0.100 + 0.400 * i as f32 / 20.0, 1.282 + 0.022 * i as f32 / 20.0, 0.010)).collect::<Vec<_>>(), 0.0050, 8)), Finish::Black, 0.6, "hatch");
    let mut heat = Mesh::default();
    for i in 0..9 {
        let h = 1.290 + 0.040 * i as f32;
        heat.add(&Mesh::tube(&(0..=20).map(|k| g((0.60 - 0.16 * (h - 1.25)) * (k as f32 / 10.0 - 1.0), h, -0.006)).collect::<Vec<_>>(), 0.0006, 4));
    }
    b.rides("rear window heater", heat, Finish::Copper, 0.05, "rear window");

    // black bumper with a step cut into its middle
    b.stage = 8;
    let l: Vec<Vec3> = path(&[at(3.700, 0.868, 0.535), at(3.830, 0.868, 0.535), at(3.892, 0.846, 0.535), at(3.905, 0.780, 0.535), at(3.905, 0.300, 0.535)], 0.02);
    let prof = [[-0.028f32, -0.072f32], [0.014, -0.072], [0.030, -0.052], [0.030, 0.052], [0.014, 0.072], [-0.028, 0.072]].map(Vec2::from);
    let end = Mesh::sweep(&l, &prof, true, false, |_| Vec3::Y, |_| 1.0);
    b.rides("rear bumper end ~", end, Finish::Black, 3.0, "rear bumper");
    b.sheet("rear bumper", beam(&(0..=40).map(|i| at(3.885, 0.800 * (i as f32 / 20.0 - 1.0), 0.505)).collect::<Vec<_>>(), 0.040, 0.034), Finish::Black, 2.6, 20.0, &bar);
    let tread = (0..9).fold(boxed(at(3.900, 0.0, 0.541), [0.285, 0.004, 0.050], 0.003), |m, i| m.with(&boxed(at(3.862 + 0.0095 * i as f32, 0.0, 0.547), [0.280, 0.003, 0.002], 0.001)));
    b.rides("rear step", tread, Finish::Alloy, 2.0, "rear bumper");
    b.sheet("rear bumper bracket ~", beam(&[at(3.640, 0.488, 0.552), at(3.75, 0.488, 0.540), at(3.870, 0.488, 0.512)], 0.012, 0.044), Finish::Under, 5.0, 4.0, &bar);
    b.rides("tow hook", crate::outfit::hoop(at(3.965, -0.40, 0.455), Vec3::X, 0.026, 0.008, 0.008).with(&boxed(at(3.915, -0.40, 0.470), [0.012, 0.020, 0.040], 0.004)), Finish::Black, 2.0, "rear bumper");
    // the spare lies flat under the floor
    let (rim, _) = chrome_wheel();
    let turn = Quat::from_rotation_z(FRAC_PI_2);
    let m = at(3.270, 0.0, 0.478);
    b.stage = 3;
    b.lump("spare wheel", Tyre { hub: TYRE.r, ..TYRE }.mesh().turned(turn).moved(m), Finish::Tyre, 19.0, "spare wheel");
    b.inner("spare wheel rim", rim.turned(turn).moved(m), Finish::Silver, 11.0, "spare wheel");
    b.inner("spare wheel carrier", rod(m - Vec3::Y * 0.050, m + Vec3::Y * 0.120, 0.012).with(&boxed(m - Vec3::Y * 0.048, [0.090, 0.005, 0.030], 0.003)), Finish::Black, 2.0, "spare wheel");
    b.sheet("spare wheel beam", beam(&[at(3.270, -0.470, 0.598), at(3.270, 0.0, 0.598), at(3.270, 0.470, 0.598)], 0.030, 0.014), Finish::Under, 2.4, 4.0, &bar);
    b.weld("spare wheel beam", "frame rail ~", 0.07, 0.045, 12.0);
    b.bolt_once("spare wheel", "spare wheel beam", m + Vec3::Y * 0.110, 22.0);
    b.stage = 2;
    for (n, u, y) in [("front mud flap ~", 0.520f32, 0.700f32), ("rear mud flap ~", 3.205, 0.735)] {
        let on = if u < 1.0 { "front wing ~" } else { "quarter panel ~" };
        b.rides(n, Mesh::grid(16, 12, move |s, t| at(u + 0.035 * s * s, y - 0.100 + 0.240 * t, 0.560 - 0.300 * s)).thick(0.006), Finish::Rubber, 1.4, on);
    }
}

fn trim(b: &mut Bench) {
    b.stage = 6;
    // flush handles in dished cups
    for (n, u) in [("front door", 1.665f32), ("rear door", 2.545)] {
        let p = |a: f32, h: f32, o: f32| settle(&lower, at(u + a, 0.90, h), o);
        let on = format!("{n} ~");
        b.rides(&format!("{n} handle cup ~"), Mesh::grid(16, 30, |s, t| p(-0.072 + 0.144 * t, 0.932 + 0.062 * s, 0.0016)), Finish::Paint, 0.1, &on);
        let flap = Mesh::grid(18, 30, |s, t| { let (a, h) = (2.0 * t - 1.0, 2.0 * s - 1.0); p(0.068 * a, 0.990 + 0.020 * h, 0.003 + 0.010 * ((1.0 - a.powi(10)) * (1.0 - h.powi(8))).max(0.0).powf(0.4)) });
        b.rides(&format!("{n} handle ~"), flap, Finish::Chrome, 0.4, &on);
        let k: Vec<Vec3> = [[-0.074f32, 0.966f32], [0.074, 0.966], [0.074, 1.014], [-0.074, 1.014]].iter().map(|w| p(w[0], w[1], 0.004)).collect();
        b.rides(&format!("{n} handle rim ~"), bead(&resample(&k, 100), 0.0035, 0.0045, true), Finish::Black, 0.1, &on);
    }
    b.rides("front door lock ~", turned(settle(&lower, at(1.690, 0.90, 0.905), 0.0), Vec3::X, &[[0.0, 0.013], [0.006, 0.012], [0.007, 0.0]], 24), Finish::Chrome, 0.1, "front door ~");
    // the rail between the two panes, and bright rims round every window
    b.rides("rear door glass divider ~", beam(&[1.216f32, 1.45, 1.690].map(|h| settle(&whole, at(2.356, 0.78, h), -0.002)), 0.006, 0.010), Finish::Black, 0.5, "rear door ~");
    b.stage = 5;
    let rim = |k: &[[f32; 2]], r: f32| -> Vec<Vec3> {
        let l = crate::ranch::bend(&k.iter().chain(&k[..2]).map(|w| Vec2::from(*w)).collect::<Vec<_>>(), r);
        let ring: Vec<Vec3> = l[1..l.len() - 1].iter().map(|w| at(w.x, 0.78, w.y)).collect();
        resample(&ring, 260).into_iter().map(|p| settle(&whole, p, 0.0070)).collect()
    };
    b.rides("side window moulding ~", bead(&rim(&[[2.706, 1.210], [2.654, 1.684], [3.456, 1.680], [3.602, 1.210]], 0.075), 0.0060, 0.0050, true), Finish::Chrome, 0.5, "quarter panel ~");
    // round the windscreen
    let k = [[0.0f32, 1.292f32], [0.400, 1.286], [0.712, 1.252], [0.650, 1.560], [0.594, 1.732], [0.0, 1.752]];
    let half = crate::ranch::bend(&k.map(Vec2::from), 0.040);
    let ring: Vec<Vec3> = half.iter().copied().chain(half.iter().rev().skip(1).map(|w| Vec2::new(-w.x, w.y))).map(|w| settle(&whole, at(screen(w.x.abs(), w.y), w.x, w.y), 0.0072)).collect();
    b.rides("windscreen moulding", bead(&resample(&ring[..ring.len() - 1], 320), 0.0060, 0.0050, true), Finish::Chrome, 1.0, "screen frame");
    b.stage = 6;
    let k = [[0.0f32, 1.226f32], [0.660, 1.230], [0.588, 1.654], [0.0, 1.666]];
    let half = crate::ranch::bend(&k.map(Vec2::from), 0.055);
    let ring: Vec<Vec3> = half.iter().copied().chain(half.iter().rev().skip(1).map(|w| Vec2::new(-w.x, w.y))).map(|w| settle(&whole, at(back(w.y), w.x, w.y), 0.0072)).collect();
    b.rides("rear window moulding", bead(&resample(&ring[..ring.len() - 1], 300), 0.0060, 0.0050, true), Finish::Chrome, 0.8, "hatch");
    // rubber along the foot of the door windows
    for (n, a, z) in [("front door", 0.985f32, 1.780f32), ("rear door", 1.842, 2.632)] {
        let l: Vec<Vec3> = (0..=30).map(|i| settle(&whole, at(a + (z - a) * i as f32 / 30.0, 0.84, 1.210), 0.004)).collect();
        b.rides(&format!("{n} belt strip ~"), bead(&l, 0.0055, 0.0075, false), Finish::Black, 0.2, &format!("{n} ~"));
    }
    // tall black mirrors on stout arms
    let c = at(1.128, 0.982, 1.310);
    let shell = boxed(Vec3::ZERO, [0.078, 0.118, 0.034], 0.024).turned(Quat::from_rotation_y(-0.10)).moved(c);
    let arm = Mesh::tube(&path(&[at(1.080, 0.872, 1.108), at(1.085, 0.905, 1.112), at(1.105, 0.935, 1.150), at(1.120, 0.945, 1.210)], 0.012), 0.019, 14).with(&boxed(settle(&whole, at(1.085, 0.86, 1.108), 0.008), [0.012, 0.050, 0.034], 0.008));
    b.rides("door mirror ~", shell.with(&arm), Finish::Black, 1.8, "front door ~");
    b.rides("door mirror glass ~", boxed(Vec3::ZERO, [0.068, 0.107, 0.001], 0.0008).turned(Quat::from_rotation_y(-0.10)).moved(c + Vec3::new(0.0, 0.0, -0.0352)), Finish::Mirror, 0.2, "front door ~");
    b.stage = 2;
    b.rides("sill moulding ~", bead(&(0..=50).map(|i| settle(&lower, at(0.560 + 1.640 * i as f32 / 50.0, 0.87, 0.482), 0.003)).collect::<Vec<_>>(), 0.006, 0.009, false), Finish::Chrome, 0.8, "sill ~");
    // ribbed alloy running boards on brackets
    let mut board = boxed(at(1.390, 0.885, 0.392), [0.076, 0.008, 0.815], 0.004).with(&boxed(at(1.390, 0.962, 0.386), [0.007, 0.020, 0.818], 0.005));
    for i in 0..9 {
        board.add(&boxed(at(1.390, 0.822 + 0.016 * i as f32, 0.402), [0.0030, 0.0035, 0.805], 0.002));
    }
    b.stage = 3;
    b.sheet("side step ~", board, Finish::Alloy, 3.0, 6.0, &crate::farm::light_alloy());
    let brackets = [0.760f32, 1.390, 2.020].iter().fold(Mesh::default(), |m, u| m.with(&beam(&[at(*u, 0.812, 0.500), at(*u, 0.818, 0.420), at(*u, 0.850, 0.376), at(*u, 0.940, 0.376)], 0.010, 0.010)));
    b.sheet("side step bracket ~", brackets, Finish::Black, 3.0, 3.0, &metal(2.6e8, 4.2e8, 0.6));
    b.weld("side step bracket ~", "side step ~", 0.03, 0.03, 9.0);
    b.weld("side step bracket ~", "sill ~", 0.06, 0.03, 12.0);

    b.stage = 7;
    // two wipers lie across the foot of the glass, their arms on the scuttle
    let gl = |y: f32, h: f32, o: f32| settle(&cabin, at(screen(y.abs(), h), y, h), o);
    let mut w = Mesh::default();
    for foot in [0.520f32, -0.060] {
        let p = settle(&whole, at(0.745, foot, 1.28), 0.002);
        w.add(&turned(p, Vec3::new(0.0, 0.9, 0.35), &[[0.0, 0.015], [0.018, 0.013], [0.024, 0.0]], 20));
        w.add(&Mesh::tube(&path(&[p + Vec3::Y * 0.016, gl(foot - 0.18, 1.355, 0.026), gl(foot - 0.300, 1.362, 0.016)], 0.02), 0.0048, 8));
        w.add(&Mesh::tube(&(0..=24).map(|i| { let k = i as f32 / 24.0; gl(foot - 0.060 - 0.480 * k, 1.334 + 0.030 * k, 0.009) }).collect::<Vec<_>>(), 0.0048, 6));
    }
    b.rides("wipers", w, Finish::Black, 1.2, "screen frame");
    b.rides("scuttle vent", (0..46).fold(Mesh::default(), |m, i| m.with(&boxed(settle(&whole, at(0.668, 0.020 * (i as f32 - 22.5), 1.29), 0.001), [0.0050, 0.002, 0.022], 0.001))), Finish::Black, 0.4, "screen frame");
    b.rides("washer jets", [0.30f32, -0.30].iter().fold(Mesh::default(), |m, y| m.with(&boxed(settle(&whole, at(0.560, *y, 1.27), 0.004), [0.009, 0.006, 0.012], 0.004))), Finish::Black, 0.1, "hood");
    // the aerial's foot on the right wing
    b.rides("aerial", turned(settle(&whole, at(0.470, -0.800, 1.16), 0.0), Vec3::new(-0.2, 1.0, 0.0), &[[0.0, 0.014], [0.008, 0.012], [0.020, 0.006], [0.030, 0.003], [0.032, 0.0]], 20), Finish::Black, 0.2, "front wing right");
    b.stage = 2;
    // fuel goes in behind a flap on the left
    let k: Vec<Vec3> = [[3.270f32, 1.056f32], [3.420, 1.056], [3.420, 1.186], [3.270, 1.186]].iter().map(|w| settle(&lower, at(w[0], 0.86, w[1]), 0.0)).collect();
    b.rides("fuel flap left", bead(&resample(&k, 120).into_iter().map(|p| settle(&lower, p, -0.0003)).collect::<Vec<_>>(), 0.0016, 0.0016, true), Finish::Rubber, 0.1, "quarter panel left");
}

fn shell(b: &mut Bench) {
    let mild = mild();
    LADDER.fit(b);
    HUT.fit(b);
    b.stage = 1;
    b.sheet("apron ~", apron([-0.560, 0.690], [0.420, 0.560], [0.640, 0.930, 1.060], 0.735), Finish::Paint, 1.1, 11.0, &mild);
    b.sheet("radiator support", support(-0.545, 0.760, [0.590, 1.030], [0.395, 0.660, 0.990]).drop(|p| Vec2::new(p.x.abs() - 0.548, p.y - 0.874).length() - 0.084), Finish::Paint, 1.4, 9.0, &mild);
    b.sheet("front wheelhouse ~", wheel_box(0.0, [0.560, 0.850], 0.470, [0.600, 0.920], 0.62), Finish::Under, 0.9, 6.0, &mild);
    b.sheet("rear wheelhouse ~", wheel_box(REAR, [0.600, 0.862], 0.440, [0.625, 0.905], 0.62), Finish::Under, 1.0, 8.0, &mild);
    b.sheet("tail sill", beam(&[at(3.790, -0.780, 0.650), at(3.790, 0.0, 0.650), at(3.790, 0.780, 0.650)], 0.034, 0.030), Finish::Under, 1.8, 8.0, &metal(2.6e8, 4.0e8, 0.5));
    // the inner side of the load bay, pressed board
    b.rides("cargo side trim ~", Mesh::grid(20, 60, |s, t| { let (u, h) = (2.720 + 0.980 * t, 0.900 + 0.300 * s); HUT.within(u, h, 0.055) }), Finish::Leather, 3.0, "quarter panel ~");
}

fn works(b: &mut Bench) {
    b.stage = 4;
    let end = straight(b, at(-0.330, 0.0, 0.660), 6, 0.114, 0.460, 285.0, Finish::Iron);
    LADDER.boxes(b, end, 0.660, 112.0);
    radiator(b, at(-0.500, 0.0, 0.830), [0.350, 0.190], 19.0);
    b.rides("radiator hoses", Mesh::tube(&path(&[at(-0.475, 0.22, 0.975), at(-0.40, 0.20, 0.99), at(-0.25, 0.06, 0.98)], 0.01), 0.022, 16).with(&Mesh::tube(&path(&[at(-0.475, -0.24, 0.690), at(-0.38, -0.20, 0.68), at(-0.27, -0.08, 0.74)], 0.01), 0.022, 16)), Finish::Rubber, 2.2, "radiator");
    battery(b, at(-0.310, 0.510, 0.880), 23.0);
    b.sheet("battery tray", boxed(at(-0.310, 0.525, 0.774), [0.110, 0.004, 0.150], 0.002).with(&boxed(at(-0.310, 0.450, 0.720), [0.004, 0.055, 0.100], 0.002)), Finish::Under, 2.0, 1.8, &mild());
    servo(b, at(0.690, DRIVER, 0.965), 0.110);
    b.lump("washer tank", boxed(at(0.360, -0.560, 0.930), [0.055, 0.090, 0.090], 0.022).with(&turned(at(0.360, -0.560, 1.018), Vec3::Y, &[[0.0, 0.024], [0.016, 0.024], [0.020, 0.018], [0.021, 0.0]], 24)), Finish::White, 3.5, "washer tank");
    b.lump("heater box", boxed(at(0.850, 0.060, 0.930), [0.200, 0.115, 0.090], 0.02), Finish::Black, 11.0, "heater box");
    b.stage = 3;
    steering_box(b, &LADDER, -0.340);
    exhaust(b, "left", &[at(0.420, 0.150, 0.640), at(0.560, 0.240, 0.520), at(0.90, 0.250, 0.440), at(1.30, 0.330, 0.420), at(2.00, 0.340, 0.430), at(2.42, 0.330, 0.530), at(2.76, 0.330, 0.555), at(2.96, 0.430, 0.500), at(3.20, 0.560, 0.440), at(3.60, 0.640, 0.430), at(3.80, 0.720, 0.430)], [1.36, 1.92], [0.105, 0.062]);
    b.stage = 4;
    b.lump("fuel tank", boxed(at(2.060, -0.240, 0.480), [0.185, 0.090, 0.330], 0.03).with(&boxed(at(2.060, -0.240, 0.480), [0.190, 0.004, 0.336], 0.003)), Finish::Black, 62.0, "fuel tank");
    b.stage = 9;
    let (rim, hub) = chrome_wheel();
    wheels(b, TYRE, REAR, TRACK, ["front axle", "rear axle"], (&rim, Finish::Chrome, 11.0), (&hub, Finish::Black, 1.6), None, 19.0);
    for (k, axle) in ["front", "rear"].into_iter().enumerate() {
        let c = at(REAR * k as f32, TRACK[k] * 0.5, TYRE.hub);
        b.inner(&format!("{axle} hub button ~"), turned(c + Vec3::X * 0.0985, Vec3::X, &[[0.0, 0.022], [0.0025, 0.021], [0.0035, 0.0]], 28), Finish::Amber, 0.05, &format!("{axle} axle"));
        let nuts = (0..6).fold(Mesh::default(), |m, i| { let (s, q) = ((i as f32 + 0.5) / 6.0 * TAU).sin_cos(); m.with(&turned(c + Vec3::new(0.014, 0.0695 * q, 0.0695 * s), Vec3::X, &[[0.0, 0.0120], [0.014, 0.0116], [0.022, 0.0080], [0.024, 0.0]], 6)) });
        b.inner(&format!("{axle} wheel nuts ~"), nuts, Finish::Chrome, 0.5, &format!("{axle} axle"));
    }
}

/// A steel wheel with six wide slots, chromed, and a black locking hub in its middle.
fn chrome_wheel() -> (Mesh, Mesh) {
    let (rim, _) = steel_wheel(TYRE.bead, 0.082, 6, [0.028, 0.0135], 0);
    let hub = turned(Vec3::X * 0.004, Vec3::X, &[[0.0, 0.0], [0.0, 0.054], [0.012, 0.054], [0.018, 0.048], [0.030, 0.046], [0.064, 0.044], [0.070, 0.040], [0.088, 0.038], [0.093, 0.032], [0.094, 0.0]], 44);
    let bolts = (0..6).fold(hub, |m, i| { let (s, q) = (i as f32 / 6.0 * TAU).sin_cos(); m.with(&turned(Vec3::new(0.070, 0.0405 * q, 0.0405 * s), Vec3::X, &[[0.0, 0.0055], [0.006, 0.0055], [0.007, 0.0]], 6)) });
    (rim, bolts)
}

fn inside(b: &mut Bench) {
    HUT.line(b, Finish::Carpet, [1.36, 3.50, 0.560]);
    b.stage = 5;
    let one = ClothSeat { u: 1.640, y: 0.385, top: 0.892, half: 0.268, deep: 0.500, tall: 0.600, lean: 0.30, places: 1 };
    let [cushion, base, cloth, back, cord] = cloth_seat(&one);
    let g = "front seat ~";
    b.lump("front seat woven cushion ~", cushion, Finish::Leather, 9.0, g);
    b.lump("front seat base ~", base.with(&boxed(at(1.640, 0.385, 0.700), [0.215, 0.045, 0.200], 0.012)), Finish::Black, 5.0, g);
    b.lump("front seat back shell ~", back, Finish::Black, 4.0, g);
    b.inner("front seat woven back ~", cloth, Finish::Leather, 4.0, g);
    b.inner("front seat piping ~", cord, Finish::Lining, 0.1, g);
    let [pad, posts] = head_rest(at(2.066, 0.385, 1.428), 0.140, 0.22);
    b.inner("front seat woven head rest ~", pad, Finish::Leather, 0.9, g);
    b.inner("front seat head rest posts ~", posts, Finish::Steel, 0.3, g);
    b.inner("front seat runners ~", boxed(at(1.610, 0.180, 0.652), [0.012, 0.014, 0.230], 0.003).with(&boxed(at(1.610, 0.590, 0.652), [0.012, 0.014, 0.230], 0.003)), Finish::Steel, 2.0, g);
    b.inner("front seat hinge cover ~", boxed(at(1.840, 0.645, 0.820), [0.014, 0.050, 0.090], 0.012), Finish::Black, 0.5, g);
    for u in [1.46, 1.80] {
        b.bolt("front seat base ~", "front floor", at(u, 0.385, 0.650), 14.0);
    }
    let [cushion, base, cloth, back, cord] = cloth_seat(&ClothSeat { u: 2.330, y: 0.0, top: 0.975, half: 0.655, deep: 0.470, tall: 0.560, lean: 0.24, places: 2 });
    b.lump("rear seat woven cushion", cushion, Finish::Leather, 13.0, "rear seat");
    b.lump("rear seat base", base.with(&boxed(at(2.330, 0.0, 0.745), [0.560, 0.080, 0.180], 0.01)), Finish::Black, 6.0, "rear seat");
    b.lump("rear seat back shell", back, Finish::Black, 9.0, "rear seat");
    b.inner("rear seat woven back", cloth, Finish::Leather, 7.0, "rear seat");
    b.inner("rear seat piping", cord, Finish::Lining, 0.2, "rear seat");
    let [[lp, lr], [rp, rr]] = [0.360f32, -0.360].map(|y| head_rest(at(2.690, y, 1.470), 0.140, 0.20));
    b.inner("rear seat woven head rests", lp.with(&rp), Finish::Leather, 1.6, "rear seat");
    b.inner("rear seat head rest posts", lr.with(&rr), Finish::Steel, 0.4, "rear seat");
    b.stage = 6;
    cards(b, "front door casing", "front door ~", 0.800, [0.860, 1.780], [0.560, 1.190], 5.0);
    cards(b, "rear door casing", "rear door ~", 0.806, [1.846, 2.500], [0.840, 1.190], 3.5);
    b.stage = 5;
    fascia(b);
    b.stage = 6;
    belt(b, "front belt ~", HUT.within(MID, 1.560, 0.090), at(1.790, 0.640, 1.050), HUT.within(MID, 0.720, 0.090), "centre post ~");
    b.rides("mirror", boxed(at(1.330, 0.0, 1.640), [0.115, 0.032, 0.011], 0.010).with(&rod(at(1.325, 0.0, 1.655), at(1.330, 0.0, 1.775), 0.006)), Finish::White, 0.5, "roof");
    let mut visors = Mesh::default();
    for s in [1.0f32, -1.0] {
        visors.add(&boxed(Vec3::ZERO, [0.200, 0.080, 0.010], 0.009).turned(Quat::from_rotation_x(-1.20)).moved(at(1.400, 0.340 * s, 1.755)));
    }
    b.rides("sun visors", visors, Finish::Lining, 1.0, "roof");
    b.rides("cargo lamp", blob(Vec3::new(0.060, 0.014, 0.034)).moved(at(2.95, 0.0, 1.846)), Finish::LampGlass, 0.1, "roof");
    let grips = |u: f32| Mesh::tube(&path(&[HUT.within(u - 0.10, 1.700, 0.060), HUT.within(u - 0.08, 1.672, 0.100), HUT.within(u + 0.08, 1.672, 0.100), HUT.within(u + 0.10, 1.700, 0.060)], 0.01), 0.010, 12);
    b.rides("grab handles ~", grips(1.560).with(&grips(2.300)), Finish::Black, 0.6, "roof rail ~");
}

/// The inside of a door: dark vinyl below, a band of seat cloth with the pull on it, a brown cap.
fn cards(b: &mut Bench, name: &str, door: &str, y: f32, u: [f32; 2], h: [f32; 2], kg: f32) {
    let on = |v: f32, k: f32, o: f32| at(v, y - o - 0.030 * ease(1.085, 1.130, k), k);
    let sheet = |lo: f32, hi: f32, o: f32| Mesh::grid(((hi - lo) / 0.012) as usize, ((u[1] - u[0]) / 0.012) as usize, |t, s| {
        let edge = ease(0.0, 0.10, t).min(ease(1.0, 0.90, t));
        on(u[0] + (u[1] - u[0]) * s, lo + (hi - lo) * t, o * edge)
    });
    let part = |what: &str| format!("{name} {what} ~");
    b.sheet(&format!("{name} ~"), sheet(h[0], h[1], 0.0), Finish::Black, 1.2, kg, &metal(1.9e8, 3.2e8, 0.6));
    b.weld(&format!("{name} ~"), door, 0.17, 0.10, 3.0);
    let host = format!("{name} ~");
    b.rides(&part("woven band"), sheet(0.900, 1.075, 0.007), Finish::Leather, 0.4, &host);
    b.rides(&part("cap"), sheet(1.085, h[1], 0.012), Finish::Carpet, 0.8, &host);
    let mid = 0.5 * (u[0] + u[1]) + 0.06;
    let pull = path(&[on(mid - 0.15, 0.955, 0.004), on(mid - 0.12, 0.965, 0.045), on(mid, 0.970, 0.052), on(mid + 0.12, 0.965, 0.045), on(mid + 0.15, 0.955, 0.004)], 0.008);
    b.rides(&part("pull"), Mesh::sweep(&pull, &crate::kit::ellipse(0.016, 0.011, 18), true, false, |_| Vec3::Y, |_| 1.0), Finish::Black, 0.4, &host);
    let c = on(u[0] + 0.40 * (u[1] - u[0]), 0.830, 0.0);
    let knob = c + Vec3::new(-0.020, -0.060, 0.050);
    let crank = turned(c, Vec3::NEG_X, &[[0.0, 0.026], [0.006, 0.025], [0.014, 0.014], [0.018, 0.0]], 32).with(&rod(c - Vec3::X * 0.014, knob, 0.0065)).with(&turned(knob, Vec3::NEG_X, &[[-0.004, 0.0], [0.0, 0.011], [0.024, 0.012], [0.030, 0.0]], 24));
    b.rides(&part("winder"), crank, Finish::Black, 0.35, &host);
    let l = on(u[0] + 0.20 * (u[1] - u[0]), 1.030, 0.006);
    b.rides(&part("opener"), boxed(l, [0.005, 0.020, 0.042], 0.004).with(&boxed(l - Vec3::X * 0.008, [0.004, 0.009, 0.030], 0.003)), Finish::Chrome, 0.2, &host);
}

/// The dash: a grey-brown upper half with the dials in a box, wireless and vents, a tan half
/// below with clock, heater, tray and switches, and the wheel.
fn fascia(b: &mut Bench) {
    let steel = metal(1.9e8, 3.2e8, 0.6);
    let d = DRIVER;
    let cut = 1.022;
    let dash = board(&[[0.790, 1.262], [0.900, 1.226], [1.030, 1.196], [1.095, 1.182], [1.122, 1.164], [1.130, 1.146], [1.133, 1.120], [1.136, 1.080], [1.139, 1.045], [1.139, 1.030], [1.128, 1.022], [1.126, 1.014], [1.144, 1.010], [1.147, 0.990], [1.150, 0.950], [1.152, 0.905], [1.142, 0.872], [1.080, 0.850]], 0.765);
    b.sheet("dash", dash.keep(|p| cut - p.y).hem(0.002, 0.004, |_| true), Finish::Carpet, 1.6, 12.0, &steel);
    b.sheet("lower dash", dash.keep(|p| p.y - cut + 0.004), Finish::Leather, 1.4, 6.0, &steel);
    b.weld("lower dash", "dash", 0.03, 0.05, 5.0);

    // the box round the dials, its rim, and the panel sunk in it
    let lean = Vec3::new(0.0, 0.12, -1.0).normalize();
    let mid = at(1.176, d, 1.122);
    let round = |a: f32, w: f32, h: f32| { let (s, c) = a.sin_cos(); let f = |v: f32| v.signum() * v.abs().powf(0.30); (w * f(c), h * f(s)) };
    let ring = Curve::new(&[[-0.250, 0.0], [-0.020, 0.0], [-0.004, -0.004], [0.0, -0.010], [-0.004, -0.015], [-0.022, -0.017]]);
    let hood = Mesh::grid(60, 180, |s, t| {
        let [out, inset] = ring.at(ring.len() * s);
        let (x, y) = round(TAU * t, 0.208 + inset, 0.097 + inset);
        mid + Vec3::new(x, y - 0.10 * out.min(0.0) * 0.3, -out)
    });
    b.rides("dash dial box", hood, Finish::Carpet, 1.6, "dash");
    b.rides("dash dial panel", Mesh::grid(20, 120, |s, t| { let (x, y) = round(TAU * t, 0.193 * s, 0.082 * s); mid + Vec3::new(x, y, 0.021 + 0.12 * y) }), Finish::Carpet, 0.6, "dash");
    let mut k = Board::default();
    k.dial(&Dial { x: -0.116, y: 0.006, r: 0.058, sweep: [-2.45, 2.45], marks: 9, steps: 4, says: &["0", "20", "40", "60", "80", "100", "120", "140", "160"], needle: 0.0, red: 2.0 });
    k.dial(&Dial { x: 0.0, y: 0.028, r: 0.034, sweep: [-1.95, 1.95], marks: 6, steps: 5, says: &["0", "1", "2", "3", "4", "5"], needle: 0.0, red: 0.80 });
    // four small gauges share the right one
    k.dial(&Dial { x: 0.116, y: 0.006, r: 0.058, sweep: [-1.30, -0.35], marks: 3, steps: 2, says: &["C", "", "H"], needle: 0.0, red: 0.90 });
    let c = Vec3::new(0.116, 0.006, 0.0);
    let on = |a: f32, l: f32| c + Vec3::new(a.sin() * l, a.cos() * l, 0.0018);
    for (from, to, says) in [(0.35f32, 1.30f32, ["F", "E"]), (-2.45, -1.65, ["L", "H"]), (1.65, 2.45, ["32", "16"])] {
        let m = Mesh::grid(24, 2, |s, t| on(from + (to - from) * s, (0.90 - 0.055 * t) * 0.058));
        k.add(Finish::White, &m);
        for (a, w) in [(from, says[0]), (to, says[1])] {
            let p = on(a, 0.042);
            k.words(Finish::White, w, [p.x, p.y], 0.0068, 0.0018);
        }
        let n = from + 0.12 * (to - from);
        k.add(Finish::Amber, &rod(on(n, 0.030), on(n, 0.047), 0.0007));
    }
    // arrows, warning lamps
    for s in [-1.0f32, 1.0] {
        let t = |x: f32, y: f32| Vec3::new(s * (0.050 + x), 0.062 + y, 0.0015);
        k.add(Finish::Black, &Mesh::plate(&[t(0.008, 0.0), t(0.0, 0.007), t(0.0, 0.003), t(-0.007, 0.003), t(-0.007, -0.003), t(0.0, -0.003), t(0.0, -0.007)]));
    }
    k.frame(Finish::Black, [0.0, -0.022], [0.036, 0.008], 0.002, 0.0012, 0.002).slab(Finish::Red, [-0.017, -0.022], [0.013, 0.005], 0.0015).slab(Finish::Amber, [0.017, -0.022], [0.013, 0.005], 0.0015);
    k.slab(Finish::Black, [0.0, -0.066], [0.186, 0.013], 0.002).slab(Finish::Red, [0.130, -0.066], [0.018, 0.006], 0.0032).slab(Finish::Dial, [-0.120, -0.066], [0.020, 0.006], 0.0036);
    k.fit(b, "dial panel", mid + Vec3::Z * 0.0195, lean, "dash");

    // the upper board, its middle at the wireless
    let mut k = Board::default();
    let x = |y: f32| 0.135 - y;
    k.frame(Finish::Carpet, [0.0, 0.0], [0.109, 0.037], 0.010, 0.0030, 0.004).wireless([0.0, 0.0], [0.100, 0.029]);
    for y in [0.705f32, -0.027, -0.120, -0.662] {
        k.vent([x(y), 0.0], 0.041);
    }
    let front = Vec3::new(0.0, 0.09, -1.0);
    k.fit(b, "dash", at(1.1385, 0.135, 1.080), front, "dash");

    // the lower board: clock, tilt gauge and heater behind one glass, tray, lighter, switches
    let mut k = Board::default();
    let x = |y: f32| 0.020 - y;
    k.frame(Finish::Leather, [0.0, 0.0], [0.232, 0.062], 0.012, 0.0045, 0.006);
    k.slab(Finish::Dial, [0.0, 0.028], [0.207, 0.030], 0.003);
    k.words(Finish::Amber, "10:00", [-0.172, 0.036], 0.010, 0.0034);
    for q in [-0.112f32, -0.056] {
        k.add(Finish::Black, &turned(Vec3::new(q, 0.029, 0.0030), Vec3::Z, &[[0.0, 0.0165], [0.0015, 0.0160], [0.0018, 0.0]], 40));
        k.slab(Finish::Silver, [q, 0.028], [0.0085, 0.0028], 0.0052).slab(Finish::Silver, [q, 0.033], [0.0055, 0.0028], 0.0052);
        k.slab(Finish::White, [q - 0.005, 0.0235], [0.0014, 0.0020], 0.0052).slab(Finish::White, [q + 0.005, 0.0235], [0.0014, 0.0020], 0.0052);
        for i in 0..7 {
            let a = (i as f32 - 3.0) * 0.27 + if q < -0.08 { FRAC_PI_2 } else { -FRAC_PI_2 };
            let p = |l: f32| Vec3::new(q + a.sin() * l, 0.029 + a.cos() * l, 0.0046);
            k.add(if i == 3 { Finish::White } else { Finish::Amber }, &rod(p(0.0175), p(0.0215), 0.0007));
        }
    }
    for (y, knobs) in [(0.050f32, [0.005f32, 0.120]), (0.008, [0.004, 0.140])] {
        k.slab(Finish::Black, [0.095, y], [0.098, 0.0022], 0.0036);
        for q in knobs {
            k.slab(Finish::White, [q, y], [0.0028, 0.0068], 0.014);
        }
    }
    k.slab(Finish::Red, [0.066, 0.0265], [0.022, 0.0017], 0.0036).slab(Finish::Silver, [0.026, 0.0265], [0.018, 0.0017], 0.0036);
    for i in 0..5 {
        k.slab(Finish::White, [0.012 + 0.038 * i as f32, 0.0365], [0.0100, 0.0012], 0.0036);
        k.slab(Finish::White, [0.130 + 0.010 * i as f32, 0.0265], [0.0010 + 0.0002 * i as f32, 0.0010 + 0.0002 * i as f32], 0.0036);
    }
    k.slab(Finish::Leather, [0.100, -0.008], [0.108, 0.0030], 0.010);
    k.slab(Finish::Dial, [x(0.106), -0.034], [0.070, 0.0215], 0.002).frame(Finish::Black, [x(0.106), -0.034], [0.070, 0.0215], 0.004, 0.0020, 0.005).slab(Finish::Black, [x(0.106), -0.017], [0.064, 0.0030], 0.009);
    k.rocker([x(0.200), -0.034], [0.0125, 0.0185], Finish::Amber);
    for (i, y) in [-0.045f32, -0.083, -0.123, -0.162].iter().enumerate() {
        k.rocker([x(*y), -0.034], [0.0125, 0.0185], if i == 2 { Finish::Red } else { Finish::White });
    }
    let l = Vec3::new(x(-0.001), -0.034, 0.0);
    k.add(Finish::Chrome, &turned(l, Vec3::Z, &[[0.0, 0.0215], [0.005, 0.0210], [0.006, 0.0185], [0.003, 0.0165]], 48)).add(Finish::Black, &turned(l, Vec3::Z, &[[0.003, 0.0165], [0.010, 0.0155], [0.012, 0.0125], [0.010, 0.0]], 40));
    // ash drawer and throttle knob on the driver's right, the glove box on the far side
    k.frame(Finish::Leather, [x(-0.600), -0.040], [0.088, 0.028], 0.004, 0.0022, 0.005).slab(Finish::Leather, [x(-0.600), -0.022], [0.030, 0.0035], 0.012);
    let t = Vec3::new(x(-0.655), 0.022, 0.0);
    k.add(Finish::Black, &turned(t, Vec3::Z, &[[0.0, 0.017], [0.004, 0.016], [0.005, 0.010], [0.016, 0.0095], [0.019, 0.0150], [0.026, 0.0145], [0.029, 0.0]], 40));
    k.frame(Finish::Leather, [x(0.510), 0.002], [0.215, 0.055], 0.012, 0.0024, 0.005);
    k.add(Finish::Chrome, &turned(Vec3::new(x(0.510), 0.034, 0.0), Vec3::Z, &[[0.0, 0.0125], [0.005, 0.0115], [0.006, 0.0]], 32));
    k.fit(b, "lower dash", at(1.1525, 0.020, 0.956), Vec3::new(0.0, 0.055, -1.0), "lower dash");

    // the wheel: a thick brown rim, two broad dark blades, a deep soft pad
    let (hub, axis) = (at(1.345, d, 1.120), Vec3::new(0.0, 0.52, -0.855).normalize());
    crate::wedge::helm(b, hub, axis, 0.198, 0.0135, &[], 0.050, Finish::Carpet, Finish::Black, at(0.740, d, 0.880), at(-0.250, -0.300, 0.640));
    let [pad, blades] = pad_and_blades(hub, axis, 0.198, [0.090, 0.060, 0.126], 0.052);
    b.inner("horn pad", pad, Finish::Carpet, 0.6, "steering wheel");
    b.inner("steering wheel blades", blades, Finish::Black, 0.7, "steering wheel");
    b.rides("stalks", stalks(hub, axis, 0.185), Finish::Black, 0.3, "steering column");
    b.rides("column cover", boxed(Vec3::ZERO, [0.052, 0.046, 0.085], 0.022).turned(Quat::from_rotation_x(axis.y.asin())).moved(hub - axis * 0.150), Finish::Black, 0.8, "steering column");
    pedals(b, 0.900, 0.790, &[[-0.310, 0.040], [-0.450, 0.034], [-0.540, 0.026]], "bulkhead");

    // the selector stands in its gate on the tunnel, the transfer lever beside it
    let mut k = Board::default();
    k.slab(Finish::Black, [0.0, 0.0], [0.058, 0.115], 0.012).frame(Finish::Chrome, [0.012, 0.010], [0.036, 0.085], 0.006, 0.0020, 0.016).slab(Finish::Dial, [0.022, 0.010], [0.018, 0.080], 0.014).slab(Finish::Rubber, [-0.010, 0.010], [0.006, 0.076], 0.0145);
    for i in 0..6 {
        k.slab(if i == 0 { Finish::Red } else { Finish::White }, [0.022, 0.072 - 0.025 * i as f32], [0.0050, 0.0010], 0.0150);
    }
    k.fit(b, "selector", at(1.400, 0.0, 0.832), Vec3::new(0.0, 1.0, -0.42), "front floor");
    b.rides("selector box", boxed(at(1.400, 0.0, 0.788), [0.060, 0.042, 0.120], 0.014), Finish::Black, 1.2, "front floor");
    let top = at(1.335, 0.010, 1.015);
    b.rides("selector lever", rod(at(1.385, 0.010, 0.835), top, 0.0075).with(&turned(top - Vec3::Y * 0.030, Vec3::Y, &[[0.0, 0.0], [0.0, 0.012], [0.030, 0.014], [0.034, 0.0]], 24)), Finish::Chrome, 0.7, "front floor");
    b.rides("selector handle", boxed(top + Vec3::Y * 0.010, [0.056, 0.0125, 0.0145], 0.010), Finish::Carpet, 0.2, "front floor");
    b.rides("transfer lever", lever(at(1.360, 0.135, 0.765), at(1.330, 0.160, 0.930)), Finish::Black, 0.9, "front floor");
    b.rides("console", boxed(at(1.720, 0.0, 0.830), [0.080, 0.072, 0.170], 0.020), Finish::Black, 2.4, "front floor");
}

fn joints(b: &mut Bench) {
    for (x, y, reach, kn) in [
        ("screen frame", "scuttle box", 0.16, 7.0), ("screen frame", "screen post ~", 0.09, 7.0), ("screen frame", "roof", 0.05, 6.0), ("screen frame", "screen header", 0.10, 5.0), ("screen post ~", "hinge post ~", 0.12, 12.0),
        ("quarter panel ~", "roof", 0.04, 7.0), ("quarter panel ~", "rear post ~", 0.09, 7.0), ("quarter panel ~", "tail post ~", 0.09, 7.0), ("quarter panel ~", "rear wheelhouse ~", 0.06, 7.0), ("quarter panel ~", "sill ~", 0.06, 8.0),
        ("tail post ~", "tail sill", 0.09, 9.0), ("tail sill", "front floor", 0.06, 8.0), ("tail sill", "quarter panel ~", 0.09, 7.0), ("tail sill", "tail panel", 0.09, 6.0), ("rear wheelhouse ~", "front floor", 0.06, 7.0), ("rear post ~", "rear wheelhouse ~", 0.09, 8.0),
        ("front wing ~", "nose panel", 0.03, 6.0), ("nose panel", "radiator support", 0.13, 6.0), ("nose panel", "grille", 0.06, 2.5), ("lamp plate ~", "nose panel", 0.04, 2.5), ("lamp plate ~", "front wing ~", 0.04, 2.5), ("front wheelhouse ~", "apron ~", 0.07, 7.0), ("front wheelhouse ~", "front wing ~", 0.07, 6.0),
        ("apron ~", "bulkhead", 0.06, 7.0), ("radiator support", "apron ~", 0.09, 7.0), ("hood frame", "hood", 0.03, 4.0), ("hatch frame", "hatch", 0.035, 5.0), ("tailgate frame", "tailgate", 0.035, 5.0), ("battery tray", "apron left", 0.08, 6.0),
    ] {
        b.weld(x, y, reach, 0.045, kn);
    }
    b.weld("front wing ~", "apron ~", 0.12, 0.08, 9.0);
    b.weld("front wing ~", "sill ~", 0.08, 0.05, 10.0);
    b.weld("front wing ~", "screen frame", 0.04, 0.10, 6.0);
    b.bolt("front wing ~", "hinge post ~", at(0.810, 0.830, 0.620), 24.0);
    b.bolt("front wing ~", "hinge post ~", at(0.810, 0.830, 1.000), 24.0);
    b.bolt("radiator support", "nose crossmember", at(-0.545, 0.330, 0.580), 12.0);
    b.bolt("apron ~", "frame horn ~", at(-0.320, 0.400, 0.630), 10.0);
    b.bolt("apron ~", "frame rail ~", at(0.350, 0.400, 0.620), 10.0);
    for d in [-0.028, 0.028] {
        b.bolt("front bumper bracket ~", "frame horn ~", at(-0.575, 0.362, 0.518 + d), 30.0);
        b.bolt("front bumper bracket ~", "front bumper", at(-0.935, 0.362, 0.490 + d), 24.0);
        b.bolt("rear bumper bracket ~", "frame rail ~", at(3.670, 0.488, 0.552 + d), 30.0);
        b.bolt("rear bumper bracket ~", "rear bumper", at(3.860, 0.488, 0.512 + d), 24.0);
    }
    for (u, h) in [(0.76, 0.59), (1.30, 0.59), (1.95, 0.59), (2.55, 0.63), (3.10, 0.63), (3.66, 0.62)] {
        let [y, _] = LADDER.line(u);
        b.bolt("front floor", LADDER.on(u), at(u, y, h), 76.0);
    }
    for d in [0.0, 0.05] {
        b.bolt("hood frame", "scuttle box", at(0.570 + d, 0.50, 1.215), 16.0);
    }
    b.bolt_once("hood frame", "radiator support", at(-0.550, 0.0, 1.070), 7.0);
    for h in [0.640, 1.060] {
        b.bolt("front door ~", "hinge post ~", at(0.830, 0.840, h), 46.0);
        b.bolt("rear door ~", "centre post ~", at(1.830, 0.840, h), 42.0);
    }
    b.bolt("front door ~", "centre post ~", at(1.785, 0.840, 0.960), 30.0);
    b.bolt("rear door ~", "rear post ~", at(2.670, 0.840, 1.000), 30.0);
    b.bolt("hatch frame", "rear header", at(3.590, 0.400, 1.715), 30.0);
    b.bolt("hatch frame", "tail post ~", at(3.800, 0.720, 1.090), 18.0);
    b.bolt("tailgate frame", "tail sill", at(3.830, 0.560, 0.690), 34.0);
    b.bolt("tailgate frame", "tail post ~", at(3.830, 0.735, 1.000), 26.0);
    b.bolt("engine block", "engine crossmember", at(0.140, 0.120, 0.570), 86.0);
    b.bolt_once("transfer case", "gearbox crossmember", at(1.260, 0.0, 0.480), 76.0);
    for h in [0.930, 0.720] {
        b.bolt("radiator", "radiator support", at(-0.520, 0.360, h), 6.0);
    }
    for u in [-0.40, -0.22] {
        b.bolt_once("battery", "battery tray", at(u, 0.520, 0.778), 4.0);
    }
    for h in [0.88, 0.98] {
        b.bolt_once("washer tank", "apron right", at(0.360, -0.600, h), 3.0);
    }
    for y in [-0.060, 0.060] {
        b.bolt_once("brake booster", "bulkhead", at(0.690, DRIVER + y, 0.965), 9.0);
    }
    for y in [-0.08, 0.20] {
        b.bolt_once("heater box", "bulkhead", at(0.750, y, 0.930), 7.0);
    }
    for u in [1.82, 2.30] {
        b.bolt_once("fuel tank", "frame rail right", at(u, -0.440, 0.500), 26.0);
    }
    b.bolt_once("silencer left", "frame rail left", at(1.420, 0.430, 0.450), 3.0);
    b.bolt_once("silencer left", "frame rail left", at(1.860, 0.430, 0.450), 3.0);
    b.bolt_once("tail pipe left", "frame rail left", at(3.200, 0.520, 0.500), 2.0);
    for (u, h) in [(2.16, 0.680), (2.50, 0.680)] {
        b.bolt("rear seat base", "front floor", at(u, 0.500, h), 15.0);
    }
    b.weld("dash", "scuttle box", 0.22, 0.16, 7.0);
    b.bolt("dash", "hinge post ~", at(0.980, 0.755, 1.120), 9.0);
    b.bolt_once("steering column", "dash", at(1.140, DRIVER, 1.030), 9.0);
    b.bolt_once("steering column", "bulkhead", at(0.700, DRIVER, 0.890), 6.0);
}

fn make() -> (Vec<Piece>, Vec<Fix>) {
    let mut b = Bench::default();
    shell(&mut b);
    works(&mut b);
    inside(&mut b);
    panels(&mut b);
    face(&mut b);
    stern(&mut b);
    trim(&mut b);
    joints(&mut b);
    b.done()
}
