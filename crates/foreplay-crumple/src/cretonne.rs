// SPDX-License-Identifier: MPL-2.0
//! Cretonne: a long, plain four-wheel-drive wagon of 1963. A narrow hood between flat wings, four
//! doors with ribs pressed into their feet, a tail that opens up and down, and a tube bar in front.

use crate::fascia::Board;
use crate::kit::{Bench, Car, Drives, Finish, Piece, Trim, Tyre, at, blob, boxed, metal, resample, rod, turned};
use crate::outfit::{Sprung, battery, corners, exhaust, helm, pedals, radiator, round_lamp, settle, skin_of, smooth_min, wheel_box, wheels};
use crate::ranch::{Hut, Ladder, apron, bend, pane, steering_box, straight, support};
use crate::rig::Fix;
use crate::shape::{Mesh, ease, path, rounded};
use crate::works::{bead, beam, glide, smooth_max, steel_wheel};
use bevy_math::{Quat, Vec2, Vec3};
use std::f32::consts::{FRAC_PI_2, PI, TAU};

pub const CAR: Car = Car {
    name: "cretonne",
    trim: Trim { paint: [0.640, 0.020, 0.022], second: [0.790, 0.750, 0.640], metal: 0.0, seats: [0.370, 0.385, 0.385], carpet: [0.128, 0.134, 0.136] },
    weighs: 1950.0,
    drives: Drives { low: false, top_speed: 37.0, to_sixty: 20.0, grip: 0.74, front_drive: 0.5, redline_rpm: 3800.0, drag_area: 1.66, spring: 47_000.0 },
    make,
};

const REAR: f32 = 2.650;
const TRACK: [f32; 2] = [1.404, 1.400];
const TYRE: Tyre = Tyre { r: 0.371, wide: 0.196, bead: 0.2032, hub: 0.366, blocks: true };
const GAP: f32 = 0.0032;
/// The lower edge of the doors.
const HEM: f32 = 0.490;
/// The gap between the doors.
const MID: f32 = 1.812;
/// The gap between the two halves of the tail.
const SPLIT: f32 = 1.085;
/// Below this the car is red, above it cream.
const SEA: f32 = 1.036;
/// The driver sits on the right.
const DRIVER: f32 = -0.370;

const LADDER: Ladder = Ladder {
    rail: &[[-0.620, 0.345, 0.545], [-0.42, 0.345, 0.550], [-0.20, 0.350, 0.566], [0.02, 0.356, 0.576], [0.45, 0.364, 0.562], [0.80, 0.372, 0.552], [1.70, 0.400, 0.552], [2.20, 0.430, 0.585], [2.65, 0.450, 0.600], [3.10, 0.460, 0.580], [3.800, 0.460, 0.566]],
    half: [0.032, 0.054],
    mm: 4.0,
    kg: 76.0,
    horn: [0.150, 3.3],
    cross: &[("nose crossmember", -0.560, 0.0), ("engine crossmember", 0.120, 0.090), ("gearbox crossmember", 1.200, 0.050), ("axle crossmember", 2.200, 0.0), ("tail crossmember", 3.740, 0.0)],
    tyre: TYRE,
    base: REAR,
    track: TRACK,
    gear: [-0.200, -0.090],
    discs: [false, false],
    sprung: [Sprung::Leaves { y: 0.430, half: 0.500, n: 7, up: 0.050 }, Sprung::Leaves { y: 0.515, half: 0.580, n: 8, up: 0.050 }],
    axle_kg: [92.0, 90.0],
    transfer: [1.060, 0.480],
    portal: 0.0,
};

const HUT: Hut = Hut {
    skin: whole,
    floor: [0.750, 3.810, 0.700, 0.632],
    hump: 0.140,
    bulkhead: [0.715, 0.635, 0.632, 1.185],
    sill: [0.745, 0.530],
    sill_run: [0.995, 2.190],
    posts: &[
        ("cowl post", 0.030, &[[0.760, 0.664], [0.760, 1.130]]),
        ("hinge post", 0.034, &[[0.880, 0.530], [0.880, 1.165]]),
        ("screen post", 0.018, &[[0.930, 1.150], [0.990, 1.290], [1.150, 1.626]]),
        ("centre post", 0.032, &[[MID, 0.530], [MID, 1.632]]),
        ("rear post", 0.028, &[[2.545, 0.900], [2.545, 1.240], [2.530, 1.632]]),
        ("tail post", 0.024, &[[3.800, 0.670], [3.800, 1.220], [3.735, 1.632]]),
    ],
    rail: &[[1.110, 1.640], [2.400, 1.646], [3.730, 1.640]],
    bows: &[("screen header", 1.130, 0.660), ("roof bow 1", 1.812, 0.710), ("roof bow 2", 2.530, 0.710), ("roof bow 3", 3.130, 0.710), ("rear header", 3.722, 0.660)],
    roof: 1.765,
    deep: [0.046, 0.018],
    steel: [2.4e8, 3.8e8],
};

/// Behind the front axle, out from the middle, above the road.
fn q(p: Vec3) -> Vec3 {
    Vec3::new(-p.z, p.x.abs(), p.y)
}

/// Half as wide as the body is: a narrow hood, a scuttle that spreads, and sides that bow out
/// past the front doors.
fn girth(u: f32) -> f32 {
    glide(&[[-0.40, 0.512], [-0.30, 0.522], [0.10, 0.572], [0.45, 0.622], [0.69, 0.662], [0.80, 0.722], [0.90, 0.776], [1.00, 0.798], [1.30, 0.832], [1.60, 0.853], [1.90, 0.860], [3.30, 0.860], [3.95, 0.838]], u)
}

fn top(u: f32, y: f32) -> f32 {
    let mid = glide(&[[-0.40, 1.070], [-0.345, 1.076], [-0.27, 1.106], [-0.18, 1.150], [0.0, 1.190], [0.45, 1.212], [0.69, 1.226], [0.85, 1.244], [4.0, 1.250]], u);
    // the middle stands up, with a slope down to each side
    let drop = glide(&[[-0.40, 0.006], [-0.30, 0.026], [-0.18, 0.052], [0.0, 0.050], [0.35, 0.034], [0.69, 0.018], [0.85, 0.0], [4.0, 0.0]], u);
    let e = glide(&[[-0.40, 0.300], [-0.30, 0.320], [0.35, 0.440], [0.69, 0.500], [4.0, 0.60]], u);
    mid - drop * ease(e - 0.075, e + 0.075, y) - 0.012 * (y / 0.6).powi(2)
}

/// How far the side stands in at each height.
fn side(h: f32) -> f32 {
    glide(&[[0.40, 0.022], [0.50, 0.010], [0.62, 0.003], [0.82, 0.0], [1.00, 0.003], [1.10, 0.009], [1.22, 0.018], [1.30, 0.028]], h)
}

fn tail(y: f32, h: f32) -> f32 {
    glide(&[[0.45, 3.862], [0.56, 3.880], [0.70, 3.892], [1.05, 3.892], [1.20, 3.876], [1.30, 3.86]], h) - 0.016 * (y / 0.8).powi(4)
}

const REAR_ARCH: [[f32; 2]; 8] = [[2.205, 0.20], [2.228, 0.490], [2.300, 0.660], [2.400, 0.768], [2.880, 0.768], [2.985, 0.680], [3.060, 0.500], [3.080, 0.20]];

fn arch(p: Vec3) -> f32 {
    let v = q(p);
    if v.y < 0.45 || v.x < 1.6 { 0.2 } else { corners(Vec2::new(v.x, v.z), &REAR_ARCH, 0.060) }
}

fn lower(p: Vec3) -> f32 {
    let v = q(p);
    let e = 0.004;
    let slope = (top(v.x, v.y + e) - top(v.x, v.y - e)) / (2.0 * e);
    let along = (top(v.x + e, v.y) - top(v.x - e, v.y)) / (2.0 * e);
    let lean = (girth(v.x + e) - girth(v.x - e)) / (2.0 * e);
    // a lip turned out round the rear wheel
    let lip = if v.x > 1.6 && v.z < 1.0 { 0.015 * ease(0.040, 0.022, arch(p)) } else { 0.0 };
    let wall = (v.y - girth(v.x) + side(v.z) - lip) / (1.0 + lean * lean).sqrt();
    let round = 0.030 + 0.012 * ease(0.60, 0.95, v.x);
    let lid = smooth_max((v.z - top(v.x, v.y)) / (1.0 + slope * slope + along * along).sqrt(), wall, round);
    smooth_max(smooth_max(lid, -0.345 - v.x, 0.026), v.x - tail(v.y, v.z), 0.085)
}

fn screen(y: f32, h: f32) -> f32 {
    0.906 + 0.446 * (h.max(1.10) - 1.280) + 0.020 * (y / 0.7).powf(2.6)
}

fn back(h: f32) -> f32 {
    glide(&[[1.05, 3.892], [1.20, 3.876], [1.35, 3.846], [1.66, 3.800], [1.85, 3.772]], h)
}

fn cabin(p: Vec3) -> f32 {
    let v = q(p);
    let (u, y) = (v.x, v.y.min(0.95));
    let flank = girth(u.max(0.95)) - glide(&[[1.05, 0.006], [1.22, 0.018], [1.40, 0.041], [1.62, 0.073], [1.80, 0.105]], v.z);
    let roof = glide(&[[0.95, 1.700], [1.04, 1.722], [1.14, 1.746], [1.35, 1.762], [1.80, 1.768], [3.20, 1.768], [3.55, 1.758], [3.80, 1.728], [3.95, 1.70]], u) - 0.050 * (y / 0.78).powf(2.8);
    let lid = smooth_max((v.z - roof) * 0.985, (y - flank) * 0.99, 0.060);
    let front = smooth_max(lid, (screen(y, v.z) - u) * 0.913, 0.046);
    smooth_max(front, (u - back(v.z) + 0.016 * (y / 0.8).powi(4)) * 0.99, 0.095)
}

fn whole(p: Vec3) -> f32 {
    if p.y < 0.98 { lower(p) } else { smooth_min(lower(p), cabin(p), 0.022) }
}

/// Where the red lid is folded over the gutter: level along the sides, a little higher in front.
fn gutter(p: Vec3) -> f32 {
    let v = q(p);
    1.648 + 0.040 * ease(1.24, 1.08, v.x) * (1.0 - (v.y / 0.74).powi(4)).max(0.0)
}

fn hem_line(u: f32) -> f32 {
    glide(&[[-0.45, 0.560], [-0.328, 0.560], [-0.300, 0.872], [0.290, 0.872], [0.740, 0.428], [0.910, 0.428], [0.922, 0.470], [3.05, 0.470], [3.80, 0.478], [3.95, 0.50]], u)
}

const WIND: [[f32; 2]; 4] = [[-0.5, 1.300], [0.672, 1.296], [0.604, 1.642], [-0.5, 1.648]];

fn wind(p: Vec3) -> f32 {
    let v = q(p);
    corners(Vec2::new(v.y, v.z), &WIND, 0.050).max(v.x - screen(v.y, v.z) - 0.050)
}

const PANES: [&[[f32; 2]]; 4] = [
    &[[1.022, 1.250], [1.158, 1.598], [1.206, 1.598], [1.206, 1.250]],
    &[[1.232, 1.250], [1.232, 1.598], [1.728, 1.598], [1.728, 1.250]],
    &[[1.888, 1.250], [1.888, 1.598], [2.440, 1.598], [2.440, 1.250]],
    &[[2.606, 1.250], [2.606, 1.598], [3.640, 1.598], [3.690, 1.250]],
];
const ROUND: [f32; 4] = [0.016, 0.030, 0.034, 0.055];

/// Vent pane, front door, rear door, and the long one behind.
fn side_glass(p: Vec3) -> [f32; 4] {
    let v = q(p);
    std::array::from_fn(|i| corners(Vec2::new(v.x, v.z), PANES[i], ROUND[i]).max(0.45 - v.y))
}

fn rear_light(p: Vec3) -> f32 {
    let v = q(p);
    corners(Vec2::new(v.y, v.z), &[[-0.5, 1.262], [0.655, 1.262], [0.615, 1.570], [-0.5, 1.574]], 0.050).max(3.3 - v.x)
}

fn front_door(p: Vec3) -> f32 {
    let v = q(p);
    corners(Vec2::new(v.x, v.z), &[[0.922, HEM], [0.922, 1.215], [1.100, 1.626], [MID, 1.626], [MID, HEM]], 0.020).max(0.45 - v.y)
}

fn rear_door(p: Vec3) -> f32 {
    let v = q(p);
    corners(Vec2::new(v.x, v.z), &[[MID, HEM], [MID, 1.626], [2.518, 1.626], [2.518, 0.40], [2.10, 0.40], [2.10, HEM]], 0.016).max(0.45 - v.y)
}

fn hood(p: Vec3) -> f32 {
    let v = q(p);
    (v.x - 0.690).max(SEA + 0.004 - v.z)
}

/// Both halves of the tail together.
fn gate(p: Vec3) -> f32 {
    let v = q(p);
    corners(Vec2::new(v.y, v.z), &[[-0.4, 0.640], [0.716, 0.640], [0.716, 1.230], [0.676, 1.622], [-0.4, 1.630]], 0.026).max(3.3 - v.x)
}

fn lay(u: f32, y: f32, h: f32, off: f32) -> Vec3 {
    settle(&whole, at(u, y, h), off)
}

fn mild() -> crate::vehicle::Matter {
    metal(1.95e8, 3.3e8, 0.75)
}

fn panels(b: &mut Bench) {
    let mild = mild();
    let fold = |m: Mesh, r: f32, d: f32| m.hem(r, d, |p| p.x.abs() > 1e-4);
    // the cream half lies over the red one and turns in with it at every edge
    let cream = |b: &mut Bench, on: &str, m: &Mesh, both: bool| {
        let m = m.keep(|p| SEA - p.y).offset(0.0010).hem(0.0032, 0.014, |p| p.x.abs() > 1e-4 && p.y > SEA + 0.002);
        let name = if let Some(k) = on.strip_suffix(" ~") { format!("{k} two-tone ~") } else { format!("{on} two-tone") };
        b.rides(&name, if both { m.both() } else { m }, Finish::Second, 0.2, on);
    };
    let skin = skin_of(whole, at(4.00, 0.0, 0.40), at(-0.42, 0.92, 1.84), 0.016, 0.0005);
    let glass = skin.clone();
    let all = |p: Vec3| side_glass(p).into_iter().fold(rear_light(p), f32::min);
    let s = skin.drop(|p| p.y - hem_line(-p.z)).drop(arch).drop(wind).drop(all);

    b.stage = 5;
    pane(b, "windscreen", &glass.keep(|p| wind(p) + 0.004), true, true, 12.0, [0.015, 0.009], "cowl panel");
    b.stage = 6;
    pane(b, "rear window", &glass.keep(|p| rear_light(p) + 0.004), true, false, 6.5, [0.013, 0.008], "hatch");
    for (i, (n, on, kg)) in [("vent glass ~", "front door ~", 0.9f32), ("front door glass ~", "front door ~", 3.8), ("rear door glass ~", "rear door ~", 4.2), ("side window ~", "quarter panel ~", 7.5)].into_iter().enumerate() {
        if i == 3 { b.stage = 5; }
        pane(b, n, &glass.keep(|p| side_glass(p)[i] + 0.004), false, false, kg, if i == 3 { [0.013, 0.008] } else { [0.009, 0.006] }, on);
    }

    let (lid, s) = (s.keep(|p| hood(p) + GAP), s.drop(|p| hood(p) - GAP));
    let (tails, s) = (s.keep(|p| gate(p) + GAP), s.drop(|p| gate(p) - GAP));
    let (front, s) = (s.keep(|p| front_door(p) + GAP), s.drop(|p| front_door(p) - GAP));
    let (rear, s) = (s.keep(|p| rear_door(p) + GAP), s.drop(|p| rear_door(p) - GAP));
    b.stage = 2;
    let (roof, s) = (s.keep(|p| gutter(p) - p.y), s.drop(|p| gutter(p) - p.y));
    b.sheet("roof", fold(roof, 0.002, 0.012).both(), Finish::Paint, 1.0, 26.0, &mild);
    b.stage = 6;
    cream(b, "front door ~", &front, false);
    cream(b, "rear door ~", &rear, false);
    b.sheet("front door ~", fold(front, 0.0020, 0.024), Finish::Paint, 1.0, 21.0, &mild);
    b.sheet("rear door ~", fold(rear, 0.0020, 0.024), Finish::Paint, 1.0, 18.0, &mild);

    // all that is left ahead of the front door
    let ahead = |p: Vec3| -p.z - glide(&[[0.40, 0.920], [1.215, 0.920], [1.626, 1.098], [1.70, 1.130]], p.y);
    let (fore, behind) = (s.keep(ahead), s.drop(ahead));
    b.stage = 7;
    let (cowl, fore) = (fore.keep(|p| 0.690 + p.z), fore.drop(|p| 0.690 - GAP + p.z));
    cream(b, "cowl panel", &cowl, true);
    b.sheet("cowl panel", fold(cowl, 0.002, 0.014).both(), Finish::Paint, 1.1, 24.0, &mild);
    let (nose, flank) = (fore.keep(|p| -p.z + 0.318), fore.drop(|p| -p.z + 0.318 - 0.001));
    let slot = |p: Vec3| rounded(Vec2::new(p.x.abs() - 0.165, p.y - 0.712), Vec2::new(0.098, 0.017), 0.010);
    let nose = nose.drop(|p| (p.x.abs() - 0.255).max((p.y - 0.880).abs() - 0.078)).drop(|p| Vec2::new(p.x - 0.386, p.y - 0.882).length() - 0.092).drop(slot);
    b.sheet("nose panel", fold(nose, 0.002, 0.012).both(), Finish::Paint, 1.1, 8.0, &mild);
    b.sheet("hood side ~", fold(flank, 0.002, 0.012), Finish::Paint, 1.0, 4.2, &mild);
    b.stage = 2;
    let flank = behind.keep(|p| 0.300 - p.x.abs());
    cream(b, "quarter panel ~", &flank, false);
    b.sheet("quarter panel ~", fold(flank, 0.0020, 0.018), Finish::Paint, 1.0, 27.0, &mild);
    let end = behind.keep(|p| p.x.abs() - 0.304);
    b.sheet("tail panel", fold(end, 0.002, 0.012).both(), Finish::Paint, 1.1, 3.0, &mild);
    b.weld("tail panel", "quarter panel ~", 0.03, 0.03, 8.0);

    b.stage = 9;
    // the lip of the hood has a wide mouth for air in it
    let mouth = |p: Vec3| corners(Vec2::new(p.x.abs(), p.y), &[[-0.2, 1.060], [0.262, 1.060], [0.226, 1.086], [-0.2, 1.096]], 0.012).max(-p.z + 0.200);
    b.sheet("hood", fold(lid.clone().drop(mouth), 0.0022, 0.014).both(), Finish::Second, 1.0, 17.0, &mild);
    let brace = |p: Vec3| {
        let v = q(p);
        (-(hood(p) + 0.085)).min((v.y - 0.44 * ((v.x - 0.20) / 0.46).abs()).abs() - 0.036).max(hood(p) + 0.030).max(-0.220 - v.x).max(v.y - 0.90 * girth(v.x))
    };
    b.sheet("hood frame", lid.offset(-0.018).keep(brace).hem(0.004, 0.006, |p| p.x.abs() > 1e-4).both(), Finish::Under, 0.8, 8.0, &mild);
    b.rides("hood mouth screen", Mesh::grid(10, 60, |s, t| { let y = 0.270 * (2.0 * t - 1.0); at(-0.262 - 0.030 * (1.0 - s), y, 1.052 + 0.044 * s) }), Finish::Black, 0.3, "hood");
    // a pressed rim round the mouth
    let rim: Vec<Vec3> = path(&[[-0.266f32, 1.054f32], [-0.250, 1.070], [-0.200, 1.090], [0.0, 1.100], [0.200, 1.090], [0.250, 1.070], [0.266, 1.054]].map(|k| at(-0.36, k[0], k[1])), 0.008).into_iter().map(|p| settle(&whole, p, 0.0)).collect();
    b.rides("hood mouth rim", bead(&rim, 0.008, 0.006, false), Finish::Second, 0.2, "hood");

    // the upper half swings up with its window, the lower one drops
    b.stage = 6;
    let (up, low) = (tails.keep(|p| SPLIT + 0.5 * GAP - p.y), tails.keep(|p| p.y - SPLIT + 0.5 * GAP));
    b.sheet("hatch", fold(up.clone(), 0.0020, 0.018).both(), Finish::Second, 1.0, 14.0, &mild);
    b.sheet("hatch frame", up.offset(-0.020).keep(|p| (0.010 - rear_light(p)).max(gate(p) + 0.008).max(SPLIT + 0.016 - p.y)).hem(0.004, 0.010, |p| p.x.abs() > 1e-4).both(), Finish::Second, 1.0, 7.0, &mild);
    cream(b, "tailgate", &low, true);
    b.sheet("tailgate", fold(low.clone(), 0.0020, 0.018).both(), Finish::Paint, 1.0, 15.0, &mild);
    b.sheet("tailgate frame", low.offset(-0.022).keep(|p| (-(gate(p) + 0.080)).min((p.y - SPLIT + 0.070).abs() - 0.055).max(gate(p) + 0.018).max(p.y - SPLIT + 0.014)).hem(0.004, 0.010, |p| p.x.abs() > 1e-4).both(), Finish::Paint, 1.2, 9.0, &mild);

    wings(b);
    ribs(b);
    // rain drips off a cream lip all round
    b.stage = 2;
    let rows = |k: &[[f32; 2]]| -> Vec<Vec3> { path(&k.iter().map(|w| at(w[0], w[1], 1.65)).collect::<Vec<_>>(), 0.02).into_iter().map(|p| { let h = gutter(p); settle(&whole, Vec3::new(p.x, h, p.z), 0.003) }).collect() };
    let drip = rows(&[[1.055, 0.0], [1.062, 0.40], [1.090, 0.640], [1.150, 0.735], [1.30, 0.765], [2.30, 0.790], [3.50, 0.788], [3.720, 0.765], [3.790, 0.690], [3.812, 0.40], [3.815, 0.0]]);
    b.rides("gutter ~", Mesh::sweep(&drip, &[[-0.006, -0.010], [0.014, -0.010], [0.018, 0.001], [0.015, 0.005], [0.011, 0.002], [0.009, -0.003], [-0.006, -0.003]].map(Vec2::from), true, false, |_| Vec3::Y, |_| 1.0).with(&bead(&drip, 0.010, 0.007, false)), Finish::Second, 1.4, "roof");
}

/// Flat wings: a blunt tip, level over the wheel, and a long slope down to the sill.
fn wings(b: &mut Bench) {
    b.stage = 7;
    let line = path(&[at(-0.372, 0.0, 0.772), at(-0.356, 0.0, 0.826), at(-0.290, 0.0, 0.888), at(-0.180, 0.0, 0.924), at(-0.04, 0.0, 0.938), at(0.240, 0.0, 0.936), at(0.355, 0.0, 0.906), at(0.460, 0.0, 0.808), at(0.760, 0.0, 0.440)], 0.012);
    let n = line.len() - 1;
    let wing = Mesh::grid(n, 44, |s, t| {
        let i = ((s * n as f32).round() as usize).min(n);
        let along = (line[(i + 1).min(n)] - line[i.saturating_sub(1)]).normalize();
        let up = Vec3::X.cross(along).normalize();
        let up = if up.y < 0.0 { -up } else { up };
        let u = -line[i].z;
        // the outer tip is cut round in plan
        let out = 0.832 - 0.075 * ease(-0.240, -0.372, u).powi(2);
        let inner = girth(u.max(-0.34)) - 0.004;
        const R: f32 = 0.040;
        let k = (t / 0.66).min(1.0);
        let a = ((t - 0.66) / 0.34).max(0.0);
        let (sn, cs) = (a.min(0.62) / 0.62 * FRAC_PI_2).sin_cos();
        let y = inner + (out - R - inner) * k + R * sn;
        let fall = R * (1.0 - cs) + 0.026 * ((a - 0.62) / 0.38).max(0.0);
        line[i] + Vec3::X * y + up * (0.006 * ease(0.0, 0.8, k) - fall)
    });
    b.sheet("front wing ~", wing.hem(0.0025, 0.008, |p| p.x > 0.70), Finish::Paint, 1.1, 9.5, &mild());
}

/// Five ribs pressed into the foot of each door and of the side behind the wheel.
fn ribs(b: &mut Bench) {
    for (n, a, z) in [("front door", 1.060f32, 1.722f32), ("rear door", 1.905, 2.440), ("quarter panel", 3.080, 3.790)] {
        b.stage = if a > 3.0 { 2 } else { 6 };
        let mut m = Mesh::default();
        for i in 0..5 {
            let h = 0.778 - 0.0515 * i as f32;
            // they stop short of the wheel and its lip, and of the fuel flap
            let clear = |u: f32| corners(Vec2::new(u, h), &REAR_ARCH, 0.060) > 0.072 && !(a > 3.0 && u < 3.255 && h > 0.63);
            let on: Vec<f32> = (0..=140).map(|k| a + (z - a) * k as f32 / 140.0).filter(|u| clear(*u)).collect();
            if on.len() < 12 { continue; }
            let (a, z) = (on[0], on[on.len() - 1]);
            let l: Vec<Vec3> = (0..=60).map(|k| lay(a + (z - a) * k as f32 / 60.0, 0.86, h, -0.0010)).collect();
            m.add(&Mesh::sweep(&l, &crate::kit::ellipse(0.0120, 0.0085, 16), true, false, |_| Vec3::Y, |t| (60.0 * t.min(1.0 - t)).min(1.0).sqrt().max(0.05)));
        }
        b.rides(&format!("{n} ribs ~"), m, Finish::Paint, 0.2, &format!("{n} ~"));
    }
}

/// Woven wire across an opening, `half` wide between `lo` and `hi`.
fn weave(half: f32, lo: f32, hi: f32, step: f32, u: f32) -> Mesh {
    let mut m = Mesh::default();
    let tall = hi - lo;
    let n = ((2.0 * half + tall) / step) as i32;
    for i in 0..n {
        let y = -half - tall + step * (i as f32 + 0.5);
        let (a, z) = ((-half - y).max(0.0), (half - y).min(tall));
        for s in [1.0f32, -1.0] {
            if z - a > 0.004 {
                m.add(&rod(at(u + 0.0008 * s, s * (y + a), lo + a), at(u + 0.0008 * s, s * (y + z), lo + z), 0.0014));
            }
        }
    }
    m
}

fn face(b: &mut Bench) {
    b.stage = 8;
    // a cream mask with round ends about both lamps and the mesh between them
    let outline = |p: Vec2| rounded(Vec2::new(p.x, p.y - 0.882), Vec2::new(0.502, 0.126), 0.122);
    let hole = |p: Vec3| rounded(Vec2::new(p.x, p.y - 0.882), Vec2::new(0.236, 0.078), 0.012);
    let mask = Mesh::grid(84, 300, |s, t| {
        let (y, h) = (0.506 * (2.0 * t - 1.0), 0.754 + 0.256 * s);
        let d = outline(Vec2::new(y, h));
        let r = Vec2::new(y.abs() - 0.386, h - 0.882).length();
        // it dips in toward each lamp, and round the opening
        let dish = 0.016 * ease(0.122, 0.092, r) + 0.008 * ease(0.012, 0.0, hole(Vec3::new(y, h, 0.0)));
        at(-0.352 - 0.014 * ease(0.0, -0.018, d) + dish, y, h)
    });
    let mask = mask.keep(|p| outline(Vec2::new(p.x, p.y))).drop(hole).drop(|p| Vec2::new(p.x.abs() - 0.386, p.y - 0.882).length() - 0.090);
    b.sheet("lamp mask", mask.hem(0.003, 0.012, |_| true), Finish::Second, 1.0, 2.8, &mild());
    b.caged("grille", weave(0.246, 0.796, 0.968, 0.0125, -0.338).with(&boxed(at(-0.322, 0.0, 0.882), [0.246, 0.086, 0.002], 0.002)), Mesh::grid(8, 24, |s, t| at(-0.338, 0.250 * (2.0 * t - 1.0), 0.796 + 0.172 * s)), Finish::Black, 1.2, 2.0, &mild());
    round_lamp(b, "headlamp", at(-0.350, 0.386, 0.882), Vec3::Z, 0.086, "nose panel");
    let screws = [[0.440f32, 0.976f32], [0.475, 0.805], [0.150, 0.988], [0.150, 0.776]].iter().fold(Mesh::default(), |m, k| m.with(&turned(at(-0.366, k[0], k[1]), Vec3::Z, &[[0.0, 0.007], [0.002, 0.006], [0.003, 0.0]], 16)));
    b.rides("lamp mask screws ~", screws, Finish::Chrome, 0.05, "lamp mask");
    // small round side lamps, and two breathing slots between them
    let c = at(-0.350, 0.322, 0.712);
    b.rides("side lamp ~", Mesh::grid(16, 48, |a, t| { let (s, k) = (t * TAU).sin_cos(); c + Vec3::new(0.030 * a * k, 0.030 * a * s, 0.014 + 0.012 * (1.0 - a * a) + 0.0006 * (a * k * 60.0).sin()) }), Finish::LampGlass, 0.1, "nose panel");
    b.rides("side lamp rim ~", turned(c, Vec3::Z, &[[-0.006, 0.041], [0.004, 0.041], [0.014, 0.037], [0.018, 0.031], [0.013, 0.029]], 48), Finish::Chrome, 0.1, "nose panel");
    b.rides("nose slots", Mesh::grid(4, 40, |s, t| at(-0.325, 0.280 * (2.0 * t - 1.0), 0.690 + 0.044 * s)), Finish::Black, 0.1, "nose panel");
    // a lamp on a foot stands on each wing
    b.stage = 7;
    let (f, k) = (at(-0.272, 0.665, 0.902), at(-0.278, 0.665, 0.986));
    b.rides("wing lamp foot ~", turned(f, Vec3::Y, &[[-0.004, 0.034], [0.006, 0.034], [0.014, 0.026], [0.024, 0.013], [0.052, 0.012]], 40), Finish::Chrome, 0.2, "front wing ~");
    b.rides("wing lamp shell ~", turned(k, Vec3::Z, &[[-0.036, 0.0], [-0.034, 0.020], [-0.020, 0.036], [0.004, 0.043], [0.016, 0.044], [0.020, 0.040], [0.016, 0.037]], 52), Finish::Chrome, 0.2, "front wing ~");
    b.rides("wing lamp ~", Mesh::grid(18, 52, |a, t| { let (s, c) = (t * TAU).sin_cos(); k + Vec3::new(0.038 * a * c, 0.038 * a * s, 0.016 + 0.009 * (1.0 - a * a) + 0.0006 * (a * 40.0).sin()) }), Finish::LampGlass, 0.1, "front wing ~");
    b.rides("wing lamp reflector ~", turned(k + Vec3::Z * 0.012, Vec3::Z, &[[0.0, 0.037], [-0.014, 0.022], [-0.018, 0.0]], 40), Finish::Mirror, 0.05, "front wing ~");
    // spring catches hold the hood down at its front corners
    let y = girth(-0.17);
    let catch = boxed(at(-0.170, y + 0.008, 1.000), [0.004, 0.026, 0.013], 0.003).with(&rod(at(-0.180, y + 0.013, 0.985), at(-0.180, y + 0.013, 1.062), 0.0032)).with(&rod(at(-0.160, y + 0.013, 0.985), at(-0.160, y + 0.013, 1.062), 0.0032)).with(&boxed(at(-0.170, y + 0.012, 1.064), [0.010, 0.010, 0.017], 0.004)).with(&boxed(at(-0.170, y + 0.018, 0.985), [0.005, 0.034, 0.009], 0.004));
    b.rides("hood catch ~", catch, Finish::Chrome, 0.2, "hood side ~");
    bars(b);
}

/// The channel bumper, and the bar of bent tube that stands on it.
fn bars(b: &mut Bench) {
    let bar = metal(2.6e8, 4.2e8, 0.6);
    b.stage = 8;
    let l: Vec<Vec3> = (0..=40).map(|i| 0.765 * (i as f32 / 20.0 - 1.0)).map(|y| at(-0.640, y, 0.556)).collect();
    let web = [[0.010f32, 0.064f32], [0.003, 0.071], [-0.075, 0.071]].map(Vec2::from);
    let foot = [[0.010f32, 0.064f32], [0.010, -0.064], [0.003, -0.071], [-0.062, -0.071]].map(Vec2::from);
    b.sheet("front bumper", Mesh::sweep(&l, &web, false, false, |_| Vec3::Y, |_| 1.0).with(&Mesh::sweep(&l, &foot, false, false, |_| Vec3::Y, |_| 1.0)).weld(1e-4), Finish::Silver, 3.4, 18.0, &bar);
    b.sheet("front bumper bracket ~", beam(&[at(-0.628, 0.345, 0.550), at(-0.58, 0.345, 0.550), at(-0.480, 0.345, 0.548)], 0.012, 0.044), Finish::Under, 5.0, 3.0, &bar);

    // the loop: up at each end of the bumper, across at the height of the hood
    let tube = |k: &[Vec3], r: f32| {
        // a round tube to look at, and one of four sides for the crash
        let l = path(k, 0.030);
        [Mesh::tube(&l, r, 16), beam(&l, r, r)]
    };
    let u = |h: f32| -0.610 - 0.10 * (h - 0.63);
    let p = |y: f32, h: f32| at(u(h), y, h);
    let side = |s: f32| [p(0.470 * s, 0.642), p(0.600 * s, 0.664), p(0.690 * s, 0.745), p(0.722 * s, 0.860), p(0.706 * s, 0.985), p(0.630 * s, 1.068), p(0.500 * s, 1.092)];
    let mut ring: Vec<Vec3> = side(1.0).to_vec();
    ring.extend([p(0.2, 1.094), p(-0.2, 1.094)]);
    ring.extend(side(-1.0).into_iter().rev());
    let [mut m, mut cage] = tube(&ring, 0.0215);
    let mut join = |k: &[Vec3], r: f32| {
        let [a, c] = tube(k, r);
        m.add(&a);
        cage.add(&c);
    };
    // a second rail runs round in front of it, lower down
    join(&[at(-0.625, 0.700, 0.770), at(-0.700, 0.700, 0.772), at(-0.752, 0.655, 0.774), at(-0.764, 0.560, 0.775), at(-0.764, 0.0, 0.776), at(-0.764, -0.560, 0.775), at(-0.752, -0.655, 0.774), at(-0.700, -0.700, 0.772), at(-0.625, -0.700, 0.770)], 0.0205);
    for s in [1.0f32, -1.0] {
        // a slanting pair on each side, and the legs behind
        join(&[p(0.330 * s, 1.092), at(-0.712, 0.440 * s, 0.930), at(-0.762, 0.545 * s, 0.776)], 0.0185);
        join(&[p(0.290 * s, 1.092), at(-0.712, 0.215 * s, 0.930), at(-0.762, 0.130 * s, 0.776)], 0.0185);
        join(&[p(0.360 * s, 1.092), at(-0.600, 0.330 * s, 0.860), at(-0.590, 0.290 * s, 0.634)], 0.0185);
        join(&[p(0.470 * s, 0.642), at(-0.600, 0.380 * s, 0.634)], 0.0200);
    }
    for s in [1.0f32, -1.0] {
        let foot = beam(&[0.240f32, 0.305, 0.370, 0.435, 0.500].map(|y| at(-0.592, y * s, 0.631)), 0.030, 0.004);
        m.add(&foot);
        cage.add(&foot);
    }
    b.caged("bull bar", m, cage, Finish::Black, 3.0, 21.0, &bar);
    let studs = [0.265f32, 0.325, 0.420, 0.480].iter().flat_map(|y| [*y, -*y]).fold(Mesh::default(), |m, y| m.with(&turned(at(-0.572, y, 0.635), Vec3::Y, &[[0.0, 0.0125], [0.003, 0.0125], [0.0035, 0.0095], [0.011, 0.0095], [0.012, 0.005], [0.020, 0.005], [0.021, 0.0]], 6)));
    b.rides("bull bar bolts", studs, Finish::Steel, 0.4, "front bumper");
    for y in [0.260, 0.480, -0.260, -0.480] {
        b.bolt("bull bar", "front bumper", at(-0.592, y, 0.629), 24.0);
    }
    b.rides("front plate", boxed(at(-0.655, 0.170, 0.690), [0.170, 0.056, 0.0012], 0.001).with(&boxed(at(-0.652, 0.170, 0.690), [0.176, 0.062, 0.002], 0.001)), Finish::White, 0.4, "front bumper");
    let hook = |y: f32| Mesh::tube(&path(&[at(-0.600, y - 0.024, 0.632), at(-0.600, y - 0.026, 0.668), at(-0.600, y + 0.026, 0.668), at(-0.600, y + 0.024, 0.632)], 0.012), 0.0095, 12);
    b.rides("tow hooks", hook(0.075).with(&hook(-0.120)), Finish::Iron, 1.6, "front bumper");
}

fn stern(b: &mut Bench) {
    let bar = metal(2.6e8, 4.2e8, 0.6);
    b.stage = 2;
    // tall lamps on the corners: amber over red, in a bright shell
    let c = at(3.872, 0.778, 0.968);
    let turn = Quat::from_rotation_y(0.30);
    let on = |x: f32, y: f32, z: f32| c + turn * Vec3::new(x, y, -z);
    b.rides("tail lamp shell ~", boxed(Vec3::ZERO, [0.043, 0.128, 0.030], 0.016).turned(turn).moved(on(0.0, 0.0, 0.004)), Finish::Chrome, 0.5, "quarter panel ~");
    for (n, a, z, f) in [("rear turn lamp ~", 0.048f32, 0.118f32, Finish::AmberLens), ("tail lamp ~", -0.118, 0.044, Finish::RedLens)] {
        let lens = |out: f32, rib: f32| Mesh::grid(30, 24, |s, t| {
            let (p, r) = (2.0 * t - 1.0, 2.0 * s - 1.0);
            on(0.036 * p, a + (z - a) * s, 0.034 + out * ((1.0 - p.powi(6)) * (1.0 - r.powi(10))).max(0.0).powf(0.5) + rib * (s * 44.0).sin())
        });
        b.rides(n, lens(0.016, 0.0005), f, 0.2, "quarter panel ~");
        b.rides(&n.replace("lamp", "lamp reflector"), lens(0.0008, 0.0), Finish::Mirror, 0.05, "quarter panel ~");
    }
    b.rides("rear reflector ~", turned(lay(3.88, 0.765, 0.735, 0.0), Vec3::NEG_Z, &[[0.0, 0.027], [0.007, 0.026], [0.009, 0.022], [0.007, 0.021], [0.009, 0.0]], 36), Finish::Red, 0.1, "quarter panel ~");
    b.stage = 6;
    let face = |y: f32, h: f32, o: f32| settle(&whole, at(3.90, y, h), o);
    b.rides("tailgate handle", turned(face(0.0, 1.045, 0.0), Vec3::NEG_Z, &[[0.0, 0.024], [0.010, 0.021], [0.022, 0.012], [0.030, 0.0]], 32).with(&boxed(face(0.045, 1.045, 0.026), [0.066, 0.0095, 0.006], 0.005)), Finish::Chrome, 0.5, "tailgate");
    b.rides("rear plate", boxed(face(0.0, 0.900, 0.010), [0.165, 0.052, 0.002], 0.001), Finish::White, 0.4, "tailgate");
    b.rides("plate lamp", boxed(face(0.0, 0.972, 0.022), [0.040, 0.012, 0.020], 0.008), Finish::Chrome, 0.2, "tailgate");
    let mut hinges = Mesh::default();
    for y in [0.480f32, -0.480] {
        hinges.add(&rod(face(y - 0.036, 0.640, 0.012), face(y + 0.036, 0.640, 0.012), 0.010)).add(&boxed(face(y, 0.672, 0.004), [0.032, 0.028, 0.004], 0.003));
    }
    b.rides("tailgate hinges", hinges, Finish::Paint, 0.8, "tailgate");
    let mut hinges = Mesh::default();
    for y in [0.420f32, -0.420] {
        hinges.add(&rod(face(y - 0.034, 1.628, 0.010), face(y + 0.034, 1.628, 0.010), 0.008)).add(&boxed(face(y, 1.606, 0.004), [0.030, 0.018, 0.004], 0.003));
    }
    b.rides("hatch hinges", hinges, Finish::Second, 0.6, "hatch");
    // two shallow panels are pressed into the lower door
    let mut press = Mesh::default();
    for s in [1.0f32, -1.0] {
        let k: Vec<Vec3> = [[0.230f32, 0.700f32], [0.660, 0.700], [0.660, 1.010], [0.230, 1.010]].iter().map(|w| at(3.90, w[0] * s, w[1])).collect();
        press.add(&bead(&resample(&k, 200).into_iter().map(|p| settle(&whole, p, -0.001)).collect::<Vec<_>>(), 0.006, 0.0036, true));
    }
    b.rides("tailgate pressing", press, Finish::Paint, 0.2, "tailgate");
    // a channel across the back
    b.stage = 8;
    let l: Vec<Vec3> = (0..=40).map(|i| at(3.945, 0.780 * (i as f32 / 20.0 - 1.0), 0.548)).collect();
    b.sheet("rear bumper", beam(&l, 0.020, 0.052), Finish::Silver, 3.0, 17.0, &bar);
    b.sheet("rear bumper bracket ~", beam(&[at(3.760, 0.460, 0.566), at(3.85, 0.460, 0.562), at(3.930, 0.460, 0.552)], 0.012, 0.044), Finish::Under, 5.0, 3.0, &bar);
    b.rides("tow hook", rod(at(3.955, 0.0, 0.520), at(4.030, 0.0, 0.490), 0.020).with(&turned(at(4.040, 0.0, 0.490), Vec3::Y, &[[-0.02, 0.0], [-0.02, 0.024], [0.03, 0.020], [0.05, 0.016], [0.052, 0.0]], 24)), Finish::Iron, 3.0, "rear bumper");
    // the spare stands inside on the left, behind the wheel
    b.stage = 5;
    let (rim, dome) = dish();
    let m = at(3.330, 0.665, 1.022);
    b.lump("spare wheel", Tyre { hub: TYRE.r, ..TYRE }.mesh().mirrored().moved(m), Finish::Tyre, 18.0, "spare wheel");
    b.inner("spare wheel rim", rim.mirrored().moved(m), Finish::Silver, 11.0, "spare wheel");
    let _ = dome;
    b.sheet("spare wheel bracket", beam(&(0..=10).map(|i| at(3.330, 0.742, 0.760 + 0.043 * i as f32)).collect::<Vec<_>>(), 0.030, 0.008).with(&beam(&(0..=8).map(|i| at(3.16 + 0.0425 * i as f32, 0.744, 1.02)).collect::<Vec<_>>(), 0.008, 0.030)), Finish::Under, 2.4, 3.0, &bar);
    b.lump("spare wheel nut", rod(at(3.330, 0.560, 1.022), at(3.330, 0.735, 1.022), 0.012).with(&boxed(at(3.330, 0.590, 1.022), [0.008, 0.012, 0.060], 0.004)), Finish::Steel, 0.6, "spare wheel");
    b.weld("spare wheel bracket", "quarter panel left", 0.13, 0.06, 10.0);
    b.bolt_once("spare wheel nut", "spare wheel bracket", at(3.330, 0.735, 1.022), 26.0);
    b.stage = 2;
    for (n, u, y, lo) in [("front mud flap ~", 0.640f32, 0.725f32, 0.560f32), ("rear mud flap ~", 3.095, 0.725, 0.540)] {
        let on = if u < 1.0 { "front wing ~" } else { "quarter panel ~" };
        b.rides(n, Mesh::grid(16, 12, move |s, t| at(u + 0.030 * s * s, y - 0.110 + 0.215 * t, lo - 0.310 * s)).thick(0.006), Finish::Rubber, 1.4, on);
    }
}

/// A plain steel wheel with a dished middle, and its bright cap.
fn dish() -> (Mesh, Mesh) {
    let (rim, _) = steel_wheel(TYRE.bead, 0.076, 0, [0.013, 0.010], 6);
    let cap = turned(Vec3::X * 0.010, Vec3::X, &[[0.0, 0.126], [0.007, 0.128], [0.014, 0.124], [0.022, 0.108], [0.026, 0.100], [0.040, 0.094], [0.052, 0.080], [0.058, 0.058], [0.0595, 0.034], [0.058, 0.030], [0.0590, 0.026], [0.060, 0.0]], 72);
    (rim, cap)
}

fn trim(b: &mut Bench) {
    b.stage = 6;
    // hinges stand outside, cream above and red below
    for (n, u) in [("front door", 0.922f32), ("rear door", MID)] {
        for (what, h, f) in [("upper", 1.108f32, Finish::Second), ("lower", 0.612, Finish::Paint)] {
            let p = |a: f32, k: f32, o: f32| lay(u + a, 0.86, h + k, o);
            let m = rod(p(-0.004, -0.044, 0.012), p(-0.004, 0.044, 0.012), 0.0100)
                .with(&boxed(p(0.030, 0.0, 0.0035), [0.0045, 0.040, 0.030], 0.003)).with(&boxed(p(-0.026, 0.0, 0.0035), [0.0045, 0.030, 0.018], 0.003));
            b.rides(&format!("{n} {what} hinge ~"), m, f, 0.6, &format!("{n} ~"));
        }
    }
    // lever handles on a round foot, and a lock under the driver's
    for (n, u) in [("front door", 1.722f32), ("rear door", 2.440)] {
        let p = |a: f32, k: f32, o: f32| lay(u + a, 0.86, 1.140 + k, o);
        let arm = Mesh::sweep(&path(&[p(0.0, 0.0, 0.030), p(-0.030, 0.0, 0.036), p(-0.100, -0.001, 0.036), p(-0.128, -0.004, 0.028)], 0.008), &crate::kit::ellipse(0.0095, 0.0060, 16), true, false, |_| Vec3::Y, |t| 1.0 - 0.25 * t);
        b.rides(&format!("{n} handle ~"), turned(p(0.0, 0.0, -0.002), Vec3::X, &[[0.0, 0.024], [0.008, 0.022], [0.012, 0.013], [0.028, 0.011], [0.038, 0.010], [0.041, 0.0]], 32).with(&arm), Finish::Chrome, 0.5, &format!("{n} ~"));
    }
    b.rides("front door lock ~", turned(lay(1.762, 0.86, 1.092, 0.0), Vec3::X, &[[0.0, 0.012], [0.006, 0.011], [0.007, 0.0]], 24), Finish::Chrome, 0.1, "front door ~");
    // the bright post between vent pane and window
    b.rides("vent glass post ~", beam(&[1.246f32, 1.42, 1.602].map(|h| lay(1.219, 0.80, h, -0.002)), 0.010, 0.006), Finish::Chrome, 0.4, "front door ~");
    b.rides("vent glass catch ~", boxed(lay(1.190, 0.80, 1.285, -0.018), [0.007, 0.018, 0.008], 0.004), Finish::Chrome, 0.1, "front door ~");
    // black mirrors on bent arms that spring from the hood's sides
    b.stage = 7;
    let c = at(-0.030, 0.800, 1.195);
    let turn = Quat::from_rotation_y(-0.12);
    let shell = boxed(Vec3::ZERO, [0.062, 0.105, 0.014], 0.013).turned(turn).moved(c);
    b.rides("wing mirror ~", shell, Finish::Black, 0.7, "front wing ~");
    b.rides("wing mirror glass ~", boxed(Vec3::ZERO, [0.055, 0.098, 0.0008], 0.0006).turned(turn).moved(c + turn * Vec3::NEG_Z * 0.0145), Finish::Mirror, 0.2, "front wing ~");
    let (f, k) = (at(0.020, 0.600, 0.938), c + turn * Vec3::Z * 0.018);
    let arm = Mesh::tube(&path(&[f + Vec3::Y * 0.030, at(0.015, 0.606, 1.040), at(-0.002, 0.650, 1.090), at(-0.030, 0.735, 1.140), k], 0.012), 0.0085, 14)
        .with(&boxed(f + Vec3::Y * 0.050, [0.013, 0.060, 0.022], 0.005)).with(&boxed(f + Vec3::Y * 0.004, [0.028, 0.004, 0.030], 0.003)).with(&turned(k - turn * Vec3::Z * 0.006, turn * Vec3::Z, &[[0.0, 0.020], [0.010, 0.017], [0.018, 0.0]], 24));
    b.rides("wing mirror arm ~", arm, Finish::Silver, 0.8, "front wing ~");

    // two wipers stand on the scuttle
    let gl = |y: f32, h: f32, o: f32| settle(&cabin, at(screen(y.abs(), h), y, h), o);
    let mut w = Mesh::default();
    for foot in [0.260f32, -0.330] {
        let p = gl(foot, 1.268, 0.006);
        w.add(&turned(p, Vec3::new(0.0, 0.45, 0.9), &[[-0.008, 0.017], [0.016, 0.015], [0.024, 0.009], [0.026, 0.0]], 24));
        w.add(&Mesh::tube(&path(&[p + Vec3::Z * 0.018, gl(foot + 0.110, 1.385, 0.026), gl(foot + 0.180, 1.455, 0.015)], 0.02), 0.0045, 8));
        w.add(&Mesh::tube(&(0..=24).map(|i| { let k = i as f32 / 24.0 - 0.5; gl(foot + 0.180 + 0.200 * k, 1.455 + 0.200 * k, 0.009) }).collect::<Vec<_>>(), 0.0045, 6));
    }
    b.rides("wipers", w, Finish::Steel, 1.0, "cowl panel");
    // slits for hot air at the back of the hood, upright
    b.stage = 9;
    let slit = (0..8).fold(Mesh::default(), |m, i| {
        let u = 0.385 + 0.030 * i as f32;
        let l: Vec<Vec3> = (0..=10).map(|k| lay(u, 0.70, 1.080 + 0.082 * k as f32 / 10.0, 0.001)).collect();
        m.with(&Mesh::sweep(&l, &[[-0.0085, -0.002], [-0.0050, 0.006], [0.0020, 0.008], [0.0085, -0.002]].map(Vec2::from), true, false, |_| Vec3::X, |t| (8.0 * t.min(1.0 - t)).min(1.0).sqrt().max(0.05)))
    });
    b.rides("hood louvres ~", slit, Finish::Second, 0.3, "hood");
    // a bright spear along the middle
    let spear: Vec<Vec3> = (0..=30).map(|i| lay(-0.180 + 0.430 * i as f32 / 30.0, 0.0, 1.22, 0.004)).collect();
    b.rides("hood spear", Mesh::sweep(&spear, &crate::kit::ellipse(0.0100, 0.0080, 16), true, false, |_| Vec3::X, |t| (0.35 + 0.65 * ease(0.0, 0.25, t)) * (12.0 * (1.0 - t)).min(1.0).sqrt().max(0.05)), Finish::Chrome, 0.4, "hood");
    let hinge = |y: f32| {
        let leaf = |u: f32, l: f32| boxed(lay(u, y, 1.24, 0.003), [0.024, 0.0035, l], 0.003);
        leaf(0.655, 0.026).with(&leaf(0.740, 0.040)).with(&rod(lay(0.692, y - 0.030, 1.24, 0.009), lay(0.692, y + 0.030, 1.24, 0.009), 0.0085))
    };
    b.rides("hood hinges", hinge(0.410).with(&hinge(-0.410)), Finish::Second, 0.8, "cowl panel");
    b.stage = 7;
    // the flap over the fresh air intake, a hair open
    let k: Vec<Vec3> = [[0.720f32, 0.250f32], [0.845, 0.250], [0.845, -0.250], [0.720, -0.250]].iter().map(|w| at(w[0], w[1], 1.25)).collect();
    b.rides("cowl vent seal", bead(&resample(&k, 200).into_iter().map(|p| settle(&whole, p, -0.0004)).collect::<Vec<_>>(), 0.0030, 0.0020, true), Finish::Rubber, 0.1, "cowl panel");
    b.stage = 2;
    // fuel goes in behind a flap in the ribs
    let k: Vec<Vec3> = [[3.095f32, 0.652f32], [3.215, 0.652], [3.215, 0.800], [3.095, 0.800]].iter().map(|w| at(w[0], 0.86, w[1])).collect();
    let l: Vec<Vec3> = resample(&k, 160).into_iter().map(|p| settle(&whole, p, -0.0004)).collect();
    b.rides("fuel flap left", bead(&l, 0.0028, 0.0020, true), Finish::Rubber, 0.1, "quarter panel left");
    b.rides("fuel flap knob left", turned(lay(3.195, 0.86, 0.726, 0.0), Vec3::X, &[[0.0, 0.010], [0.010, 0.009], [0.012, 0.0]], 24), Finish::Chrome, 0.1, "quarter panel left");
}

fn shell(b: &mut Bench) {
    let mild = mild();
    LADDER.fit(b);
    HUT.fit(b);
    b.stage = 1;
    b.sheet("apron ~", apron([-0.310, 0.715], [0.400, 0.482], [0.625, 0.890, 0.928], 0.520), Finish::Paint, 1.1, 8.0, &mild);
    b.sheet("radiator support", support(-0.300, 0.500, [0.590, 1.030], [0.300, 0.660, 1.000]).drop(|p| Vec2::new(p.x.abs() - 0.386, p.y - 0.882).length() - 0.080), Finish::Paint, 1.4, 6.5, &mild);
    b.sheet("rear wheelhouse ~", wheel_box(REAR, [0.560, 0.838], 0.432, [0.640, 0.850], 0.62), Finish::Under, 1.0, 7.0, &mild);
    b.sheet("tail sill", beam(&[at(3.822, -0.760, 0.606), at(3.822, 0.0, 0.606), at(3.822, 0.760, 0.606)], 0.032, 0.026), Finish::Paint, 1.8, 7.5, &metal(2.6e8, 4.0e8, 0.5));
}

fn works(b: &mut Bench) {
    b.stage = 4;
    let end = straight(b, at(-0.150, 0.0, 0.612), 6, 0.113, 0.430, 285.0, Finish::Iron);
    LADDER.boxes(b, end, 0.612, 108.0);
    radiator(b, at(-0.252, 0.0, 0.830), [0.300, 0.185], 17.0);
    b.rides("radiator hoses", Mesh::tube(&path(&[at(-0.23, 0.20, 0.985), at(-0.17, 0.19, 0.995), at(-0.07, 0.06, 0.93)], 0.01), 0.021, 16).with(&Mesh::tube(&path(&[at(-0.23, -0.20, 0.69), at(-0.14, -0.18, 0.675), at(-0.08, -0.08, 0.71)], 0.01), 0.022, 16)), Finish::Rubber, 2.0, "radiator");
    battery(b, at(0.140, -0.370, 0.820), 21.0);
    b.sheet("battery tray", boxed(at(0.140, -0.385, 0.710), [0.105, 0.004, 0.145], 0.002).with(&boxed(at(0.140, -0.470, 0.760), [0.004, 0.050, 0.100], 0.002)), Finish::Under, 2.0, 1.5, &mild());
    let pot = |u: f32, r: f32| turned(at(u, 0.0, 0.0), Vec3::Y, &[[0.0, 0.0], [0.0, r], [0.055, r], [0.061, 1.13 * r], [0.073, 1.07 * r], [0.075, 0.0]], 28);
    b.lump("master cylinders", rod(at(0.710, DRIVER, 0.985), at(0.550, DRIVER, 0.985), 0.022).with(&pot(0.610, 0.030).moved(Vec3::new(DRIVER, 1.005, 0.0))).with(&rod(at(0.710, -0.270, 0.985), at(0.580, -0.270, 0.985), 0.018)).with(&pot(0.630, 0.022).moved(Vec3::new(-0.270, 1.000, 0.0))), Finish::Iron, 4.0, "master cylinders");
    b.lump("heater box", boxed(at(0.830, 0.060, 0.900), [0.150, 0.115, 0.085], 0.02), Finish::Black, 8.0, "heater box");
    b.stage = 3;
    steering_box(b, &LADDER, -0.150);
    exhaust(b, "left", &[at(0.540, 0.155, 0.690), at(0.660, 0.215, 0.530), at(0.92, 0.240, 0.455), at(1.40, 0.270, 0.450), at(2.10, 0.290, 0.460), at(2.36, 0.290, 0.530), at(2.65, 0.290, 0.555), at(2.90, 0.320, 0.490), at(3.16, 0.520, 0.440), at(3.80, 0.640, 0.420)], [1.30, 1.88], [0.095, 0.056]);
    b.stage = 4;
    b.lump("fuel tank", boxed(at(3.300, -0.060, 0.490), [0.290, 0.082, 0.190], 0.03).with(&Mesh::tube(&path(&[at(3.20, 0.22, 0.53), at(3.18, 0.52, 0.60), at(3.155, 0.800, 0.715)], 0.02), 0.024, 16)), Finish::Black, 68.0, "fuel tank");
    let (rim, dome) = dish();
    b.stage = 9;
    wheels(b, TYRE, REAR, TRACK, ["front axle", "rear axle"], (&rim, Finish::Silver, 11.0), (&dome, Finish::Chrome, 0.6), None, 18.0);
    let lugs = lugs();
    for (k, axle) in ["front", "rear"].into_iter().enumerate() {
        let group = format!("{axle} axle");
        b.inner(&format!("{axle} tyre lugs ~"), lugs.clone().moved(at(REAR * k as f32, 0.5 * TRACK[k], TYRE.hub)), Finish::Tyre, 1.5, &group);
    }
}

/// The coarse tread of a mud tyre: bars at each shoulder that wrap down the wall, long and short
/// by turns, and staggered blocks between them.
fn lugs() -> Mesh {
    const N: usize = 27;
    let r = TYRE.r;
    let mut m = Mesh::default();
    for i in 0..N {
        for (s, a) in [(1.0f32, i as f32), (-1.0, i as f32 + 0.5)] {
            let turn = Quat::from_rotation_x(a / N as f32 * TAU);
            let long = i % 2 == 0;
            let deep = if long { 0.026 } else { 0.018 };
            let bar = boxed(Vec3::new(0.069 * s, r + 0.001, 0.0), [0.030, 0.0085, 0.0225], 0.0035)
                .with(&boxed(Vec3::new(0.0965 * s, r - 0.010 - deep, 0.0), [0.0045, deep, 0.0205], 0.0030))
                .with(&boxed(Vec3::new(0.019 * s, r + 0.001, 0.021), [0.0165, 0.0085, 0.0190], 0.0035).turned(Quat::from_rotation_y(0.35 * s)));
            m.add(&bar.turned(turn));
        }
    }
    m
}

/// A bench as wide as the car: ribbed vinyl in the middle, plain ends in a darker one, a piped
/// edge. Returns cushion, its ends, back, its ends, piping, and the steel shell behind.
fn bench(u: f32, top: f32, half: f32, deep: f32, tall: f32, lean: f32) -> [Mesh; 6] {
    let near = |s: f32| { let x = 2.0 * s - 1.0; x.signum() * (1.0 - (1.0 - x.abs()).powf(2.2)) };
    let end = |p: f32, n: f32| (1.0 - p.abs().powf(n)).max(0.0).powf(0.42);
    let plain = half - 0.105;
    let groove = |y: f32| if y.abs() > plain + 0.004 { 0.0 } else { let k = (y / 0.060 - (y / 0.060).round()).abs() * 0.060; 0.0050 * ease(0.010, 0.0, k) };
    let wide = (2.0 * half / 0.005) as usize;
    let cushion = Mesh::grid(80, wide, |s, t| {
        let (p, y) = (near(s), half * near(t));
        let e = end(p, 5.0) * end(y / half, 26.0);
        let crown = 0.018 * (1.0 - p * p) - 0.022 * p - 0.020 * ease(-0.7, -1.0, p);
        at(u + 0.5 * deep * p, y, top - 0.130 + (0.130 + crown - groove(y) * ease(1.0, 0.85, p.abs())) * e)
    });
    let foot = u + 0.5 * deep - 0.020;
    let spine = |s: f32| (foot + lean * tall * s + 0.026 * (s * PI).sin(), top - 0.050 + tall * s);
    let back = Mesh::grid(90, wide, |s, t| {
        let (p, y) = (near(s), half * near(t));
        let s = 0.5 * (p + 1.0);
        let e = end(p, 8.0) * end(y / half, 26.0);
        let (a, h) = spine(s);
        at(a - (0.085 + 0.016 * (1.0 - p * p) - groove(y) * ease(1.0, 0.9, p.abs())) * e, y * (1.0 - 0.05 * s.powi(4)), h)
    });
    let shell = Mesh::grid(60, 160, |s, t| {
        let (p, y) = (near(s), half * near(t));
        let s = 0.5 * (p + 1.0);
        let (a, h) = spine(s);
        // stiffening ribs stand upright in the steel
        let k = (y / 0.145 - (y / 0.145).round()).abs() * 0.145;
        let rib = 0.009 * ease(0.016, 0.006, k) * ease(0.12, 0.18, s) * ease(0.90, 0.84, s);
        at(a + (0.026 + rib) * end(p, 10.0) * end(y / half, 30.0), y * (1.0 - 0.05 * s.powi(4)), h)
    }).flipped();
    let mut cord = crate::stitch::piping(&cushion, |p| p.y - (top - 0.055), |_, n| n.y.abs() < 0.9, 0.0045);
    cord.add(&crate::stitch::piping(&cushion, |p| p.x.abs() - plain, |_, n| n.y > 0.3, 0.0022));
    cord.add(&crate::stitch::piping(&back, |p| p.x.abs() - plain, |_, n| n.z > 0.3, 0.0022));
    let mid = |p: Vec3| p.x.abs() - plain;
    [cushion.keep(mid), cushion.drop(mid), back.keep(mid), back.drop(mid), cord, shell]
}

fn inside(b: &mut Bench) {
    HUT.line(b, Finish::Rubber, [1.200, 3.660, 0.640]);
    b.stage = 5;
    for (n, u, top, half, deep, tall, lean) in [("front bench", 1.555f32, 0.985f32, 0.655f32, 0.480f32, 0.500f32, 0.30f32), ("rear bench", 2.360, 0.965, 0.555, 0.450, 0.500, 0.24)] {
        let [mid, ends, rest, rest_ends, cord, shell] = bench(u, top, half, deep, tall, lean);
        let part = |w: &str| format!("{n} {w}");
        b.lump(&part("cushion"), mid.with(&boxed(at(u, 0.0, top - 0.140), [half - 0.02, 0.016, 0.5 * deep - 0.02], 0.01)), Finish::Leather, 11.0, n);
        b.inner(&part("cushion vinyl ends"), ends, Finish::Carpet, 2.0, n);
        b.inner(&part("back"), rest, Finish::Leather, 7.0, n);
        b.inner(&part("back vinyl ends"), rest_ends, Finish::Carpet, 1.5, n);
        b.inner(&part("vinyl piping"), cord, Finish::Carpet, 0.2, n);
        b.lump(&part("back shell"), shell, Finish::Second, 8.0, n);
        // a frame of bent tube under it
        let mut legs = Mesh::default();
        for y in [-0.72f32, 0.72] {
            let y = y * half;
            legs.add(&Mesh::tube(&path(&[at(u - 0.19, y, 0.650), at(u - 0.18, y, top - 0.160), at(u + 0.18, y, top - 0.160), at(u + 0.19, y, 0.650)], 0.012), 0.012, 14));
            legs.add(&boxed(at(u, y, 0.654), [0.020, 0.010, 0.215], 0.004));
        }
        b.lump(&part("frame"), legs, Finish::Black, 5.0, n);
        for d in [-0.17, 0.17] {
            for y in [-0.72, 0.72] {
                b.bolt(&part("frame"), "front floor", at(u + d, y * half, 0.648), 12.0);
            }
        }
    }
    b.stage = 6;
    card(b, "front door casing", "front door ~", [0.985, 1.755], [0.560, 1.165], 1.150, 4.0);
    card(b, "rear door casing", "rear door ~", [1.880, 2.465], [0.830, 1.165], 2.020, 3.0);
    b.stage = 5;
    fascia(b);
    b.stage = 6;
    b.rides("mirror", boxed(at(1.150, 0.0, 1.560), [0.098, 0.026, 0.010], 0.009).with(&rod(at(1.146, 0.0, 1.575), at(1.135, 0.0, 1.655), 0.006)), Finish::Second, 0.4, "roof");
    let mut visors = Mesh::default();
    for s in [1.0f32, -1.0] {
        visors.add(&boxed(Vec3::ZERO, [0.200, 0.066, 0.009], 0.008).turned(Quat::from_rotation_x(-1.25)).moved(at(1.235, 0.340 * s, 1.652)));
    }
    b.rides("sun visors", visors, Finish::Lining, 0.8, "roof");
    b.rides("room lamp", blob(Vec3::new(0.050, 0.014, 0.034)).moved(at(2.05, 0.0, 1.700)), Finish::LampGlass, 0.1, "roof");
    // thin rails keep the load off the side windows
    let mut rails = Mesh::default();
    for h in [1.340f32, 1.430, 1.520] {
        rails.add(&Mesh::tube(&(0..=20).map(|i| HUT.within(2.590 + 1.080 * i as f32 / 20.0, h, 0.030)).collect::<Vec<_>>(), 0.0045, 8));
    }
    b.rides("window rails ~", rails, Finish::Second, 0.8, "quarter panel ~");
}

/// The inside of a door: painted steel, a flat board let into it, and two bright cranks.
fn card(b: &mut Bench, name: &str, door: &str, u: [f32; 2], h: [f32; 2], crank: f32, kg: f32) {
    let y = |v: f32| girth(v) - 0.062;
    let on = |v: f32, k: f32, o: f32| at(v, y(v) - o, k);
    let host = format!("{name} ~");
    b.sheet(&host, Mesh::grid(((h[1] - h[0]) / 0.014) as usize, ((u[1] - u[0]) / 0.014) as usize, |s, t| on(u[0] + (u[1] - u[0]) * t, h[0] + (h[1] - h[0]) * s, 0.0)).hem(0.004, 0.012, |_| true), Finish::Second, 0.9, kg, &metal(1.9e8, 3.2e8, 0.6));
    b.weld(&host, door, 0.10, 0.09, 4.0);
    let mid = Vec2::new(0.5 * (u[0] + u[1]), 0.5 * (h[0] + h[1]) - 0.010);
    let half = Vec2::new(0.5 * (u[1] - u[0]) - 0.045, 0.5 * (h[1] - h[0]) - 0.050);
    let slab = Mesh::grid(50, 60, |s, t| { let w = mid + half * Vec2::new(2.0 * t - 1.0, 2.0 * s - 1.0); on(w.x, w.y, 0.006 * ease(0.0, -0.010, rounded(w - mid, half, 0.040))) }).keep(|p| rounded(Vec2::new(-p.z, p.y) - mid, half, 0.040));
    b.rides(&format!("{name} vinyl board ~"), slab, Finish::Carpet, 1.0, &host);
    let one = |v: f32, k: f32, to: Vec3, knob: bool| {
        let c = on(v, k, 0.004);
        let e = c + to - Vec3::X * 0.026;
        let m = turned(c, Vec3::NEG_X, &[[0.0, 0.026], [0.005, 0.025], [0.009, 0.014], [0.024, 0.012], [0.028, 0.0]], 32).with(&Mesh::sweep(&path(&[c - Vec3::X * 0.020, c + to * 0.5 - Vec3::X * 0.026, e], 0.01), &crate::kit::ellipse(0.0070, 0.0040, 14), true, false, |_| Vec3::Y, |t| 1.15 - 0.3 * t));
        if knob { m.with(&turned(e + Vec3::X * 0.006, Vec3::NEG_X, &[[0.0, 0.0], [0.0, 0.009], [0.024, 0.011], [0.030, 0.0]], 24)) } else { m }
    };
    let top = h[1] - 0.105;
    b.rides(&format!("{name} opener ~"), one(crank, top, Vec3::new(0.0, -0.078, 0.010), false), Finish::Chrome, 0.3, &host);
    b.rides(&format!("{name} winder ~"), one(crank + 0.190, top - 0.055, Vec3::new(0.0, -0.085, 0.045), true), Finish::Chrome, 0.4, &host);
}

/// The dash: one bent sheet in the body's cream. A plate with a round top holds the dials; the
/// glove box has the same shape and a bright grab bar over it.
fn fascia(b: &mut Bench) {
    let steel = metal(1.9e8, 3.2e8, 0.6);
    let line = crate::shape::Curve::new(&[[0.880, 1.250], [0.960, 1.256], [1.010, 1.246], [1.032, 1.222], [1.040, 1.180], [1.056, 1.030], [1.058, 1.000], [1.040, 0.982], [0.980, 0.976]]);
    b.sheet("dash", Mesh::grid(70, 180, |s, t| {
        let [u, h] = line.at(line.len() * s);
        at(u, 0.735 * (2.0 * t - 1.0), h)
    }), Finish::Second, 1.4, 12.0, &steel);
    let front = Vec3::new(0.0, 0.106, -1.0);
    // a shape flat below and round on top, `w` wide and `t` tall
    let dome = |w: f32, t: f32, n: usize| -> Vec<Vec2> {
        let k = bend(&[[-w, -t], [w, -t], [w, 0.10 * t], [0.72 * w, t], [-0.72 * w, t], [-w, 0.10 * t], [-w, -t], [w, -t]].map(Vec2::from), 0.36 * t);
        resample(&k[1..k.len() - 1].iter().map(|p| p.extend(0.0)).collect::<Vec<_>>(), n).iter().map(|p| p.truncate()).collect()
    };
    let sheet = |k: &[Vec2], [x, y]: [f32; 2], z: f32| Mesh::plate(&k.iter().map(|p| Vec3::new(x + p.x, y + p.y, z)).collect::<Vec<_>>());
    let edge = |k: &[Vec2], [x, y]: [f32; 2], r: f32, z: f32| Mesh::sweep(&k.iter().map(|p| Vec3::new(x + p.x, y + p.y, z)).collect::<Vec<_>>(), &crate::kit::ellipse(r, r, 10), true, true, |_| Vec3::Z, |_| 1.0);

    let mut k = Board::default();
    let o = [0.0f32, 0.0f32];
    let plate = dome(0.152, 0.080, 220);
    k.add(Finish::Black, &edge(&plate, o, 0.0022, 0.0015));
    k.add(Finish::Second, &sheet(&plate, o, 0.0030)).add(Finish::Second, &edge(&plate, o, 0.0030, 0.0010));
    // the speedometer's window
    let c = [0.0f32, 0.020f32];
    let glass = dome(0.082, 0.047, 160);
    k.add(Finish::Dial, &sheet(&glass, c, 0.0040)).add(Finish::Second, &edge(&glass, c, 0.0030, 0.0040));
    let inner = dome(0.044, 0.026, 120);
    k.add(Finish::White, &edge(&inner, [0.0, 0.010], 0.0010, 0.0042));
    let pivot = Vec2::new(0.0, -0.004);
    for (i, t) in ["0", "20", "40", "60", "80", "100", "120", "140", "160"].iter().enumerate() {
        let a = -1.68 + 3.36 * i as f32 / 8.0;
        let (s, c) = a.sin_cos();
        k.words(Finish::White, t, [pivot.x + 0.064 * s, pivot.y + 0.012 + 0.043 * c], 0.0098, 0.0046);
        let on = |l: f32| Vec3::new(pivot.x + 0.044 * l * s, pivot.y + 0.010 + 0.028 * l * c, 0.0046);
        k.add(Finish::White, &rod(on(1.06), on(1.18), 0.0006));
    }
    k.words(Finish::White, "SPEED KM/H", [0.0, 0.022], 0.0056, 0.0046);
    k.slab(Finish::Black, [0.0, -0.002], [0.017, 0.0040], 0.0046);
    k.words(Finish::White, "04518", [0.0, -0.002], 0.0050, 0.0052);
    k.add(Finish::Red, &rod(Vec3::new(0.006, 0.010, 0.0056), Vec3::new(-0.040, 0.003, 0.0056), 0.0010));
    // two pairs of small gauges
    for (x, says, ends) in [(-0.079f32, ["OIL", "TEMP"], [["L", "H"], ["C", "H"]]), (0.079, ["FUEL", "AMP"], [["E", "F"], ["30", "30"]])] {
        k.slab(Finish::Dial, [x, -0.052], [0.047, 0.0155], 0.0042).frame(Finish::Second, [x, -0.052], [0.047, 0.0155], 0.006, 0.0022, 0.007);
        for (i, w) in says.iter().enumerate() {
            let q = x - 0.0225 + 0.045 * i as f32;
            k.words(Finish::White, w, [q, -0.0615], 0.0046, 0.0050);
            let on = |a: f32, l: f32| Vec3::new(q + l * a.sin(), -0.0670 + l * a.cos(), 0.0050);
            k.add(Finish::White, &Mesh::tube(&(0..=12).map(|j| on(-0.62 + 1.24 * j as f32 / 12.0, 0.0195)).collect::<Vec<_>>(), 0.0005, 6));
            k.words(Finish::White, ends[i][0], [q - 0.0150, -0.0470], 0.0040, 0.0050).words(Finish::White, ends[i][1], [q + 0.0150, -0.0470], 0.0040, 0.0050);
            let a = [-0.60f32, -0.60, -0.60, 0.0][i + if x > 0.0 { 2 } else { 0 }];
            k.add(Finish::Red, &rod(on(a, 0.011), on(a, 0.0205), 0.0006));
        }
    }
    k.slab(Finish::Red, [0.0, -0.046], [0.011, 0.0055], 0.0045).frame(Finish::Chrome, [0.0, -0.046], [0.011, 0.0055], 0.002, 0.0010, 0.006);
    for x in [-0.108f32, 0.108] {
        k.add(Finish::Chrome, &turned(Vec3::new(x, 0.020, 0.002), Vec3::Z, &[[0.0, 0.0085], [0.003, 0.0080], [0.004, 0.0050], [0.003, 0.0]], 28));
    }
    k.fit(b, "dial panel", at(1.0490, DRIVER, 1.108), front, "dash");

    // the middle: knobs in two rows, ash tray, a blank for the wireless
    let mut k = Board::default();
    let knob = |k: &mut Board, x: f32, y: f32, r: f32| {
        k.add(Finish::Chrome, &turned(Vec3::new(x, y, 0.0), Vec3::Z, &[[0.0, r + 0.003], [0.003, r + 0.002], [0.004, 0.005], [0.014, 0.005]], 28));
        k.add(Finish::Black, &turned(Vec3::new(x, y, 0.014), Vec3::Z, &[[0.0, 0.6 * r], [0.004, r], [0.012, r], [0.016, 0.7 * r], [0.017, 0.0]], 28));
    };
    for (x, y) in [(0.150f32, 0.045f32), (0.150, 0.000), (0.150, -0.045), (0.105, -0.045), (0.060, -0.045), (-0.200, 0.040), (-0.200, -0.030)] {
        knob(&mut k, x, y, 0.0105);
    }
    k.frame(Finish::Chrome, [0.030, 0.030], [0.062, 0.022], 0.008, 0.0024, 0.006).slab(Finish::Second, [0.030, 0.030], [0.060, 0.020], 0.008).slab(Finish::Chrome, [0.030, 0.045], [0.022, 0.003], 0.014);
    k.frame(Finish::Second, [-0.110, 0.020], [0.058, 0.026], 0.008, 0.0024, 0.004);
    k.fit(b, "dash", at(1.0480, 0.030, 1.108), front, "dash");
    // the glove box and its bar
    let mut k = Board::default();
    let lid = dome(0.150, 0.074, 200);
    k.add(Finish::Black, &edge(&lid, [0.0, -0.012], 0.0022, 0.0010)).add(Finish::Second, &sheet(&lid, [0.0, -0.012], 0.0028)).add(Finish::Second, &edge(&lid, [0.0, -0.012], 0.0026, 0.0008));
    k.add(Finish::Chrome, &turned(Vec3::new(0.0, 0.030, 0.0), Vec3::Z, &[[0.0, 0.013], [0.008, 0.012], [0.012, 0.0]], 28));
    let bar = path(&[Vec3::new(-0.150, 0.088, 0.004), Vec3::new(-0.140, 0.088, 0.030), Vec3::new(-0.110, 0.092, 0.042), Vec3::new(0.110, 0.092, 0.042), Vec3::new(0.140, 0.088, 0.030), Vec3::new(0.150, 0.088, 0.004)], 0.006);
    k.add(Finish::Chrome, &Mesh::tube(&bar, 0.0085, 16));
    for x in [-0.155f32, 0.155] {
        k.slab(Finish::Chrome, [x, 0.088], [0.016, 0.012], 0.004);
    }
    k.fit(b, "glove box", at(1.0490, 0.440, 1.108), front, "dash");

    // a thin black wheel on a long column, with the gear lever on its left
    let (hub, axis) = (at(1.285, DRIVER, 1.170), Vec3::new(0.0, 0.60, -0.80).normalize());
    helm(b, hub, axis, 0.215, 0.0105, &[FRAC_PI_2, -FRAC_PI_2, PI], at(0.760, DRIVER, 0.776), at(-0.110, -0.300, 0.640), Finish::Black);
    b.inner("horn button", turned(hub - axis * 0.012, axis, &[[0.0, 0.043], [0.012, 0.042], [0.022, 0.034], [0.028, 0.018], [0.029, 0.0]], 40), Finish::Chrome, 0.2, "steering wheel");
    let o = hub - axis * 0.130;
    let tip = o + Vec3::new(0.215, 0.045, 0.010);
    b.rides("gear lever", Mesh::tube(&path(&[o, o + Vec3::new(0.10, 0.012, 0.0), tip], 0.01), 0.0070, 12).with(&blob(Vec3::splat(0.0175)).moved(tip)), Finish::Black, 0.5, "steering column");
    b.rides("column bracket", boxed(at(1.050, DRIVER, 0.985), [0.050, 0.020, 0.022], 0.006), Finish::Black, 0.6, "dash");
    pedals(b, 0.900, 0.800, &[[-0.490, 0.024], [-0.385, 0.036], [-0.255, 0.036]], "bulkhead");
    b.rides("hand brake", Mesh::tube(&path(&[at(1.035, -0.170, 1.000), at(1.085, -0.170, 0.985), at(1.140, -0.170, 0.975)], 0.01), 0.0075, 12).with(&boxed(at(1.150, -0.170, 0.974), [0.040, 0.008, 0.008], 0.006)), Finish::Black, 0.7, "dash");
    b.rides("transfer lever", crate::ranch::lever(at(1.120, 0.030, 0.768), at(1.090, 0.080, 0.960)), Finish::Black, 0.9, "front floor");
    b.rides("heater grille", (0..7).fold(Mesh::default(), |m, i| m.with(&boxed(at(0.918, 0.060, 0.835 + 0.021 * i as f32), [0.105, 0.0040, 0.005], 0.002))), Finish::Iron, 0.4, "heater box");
}

fn joints(b: &mut Bench) {
    for (x, y, reach, kn) in [
        ("cowl panel", "scuttle box", 0.12, 7.0), ("cowl panel", "screen post ~", 0.09, 7.0), ("cowl panel", "roof", 0.05, 6.0), ("cowl panel", "screen header", 0.09, 5.0), ("cowl panel", "bulkhead", 0.06, 7.0),
        ("cowl post ~", "cowl panel", 0.09, 8.0), ("cowl post ~", "front floor", 0.09, 8.0), ("hinge post ~", "front floor", 0.12, 9.0), ("hinge post ~", "cowl panel", 0.08, 11.0), ("screen post ~", "hinge post ~", 0.12, 12.0),
        ("hood side ~", "cowl panel", 0.03, 6.0), ("quarter panel ~", "roof", 0.04, 7.0), ("quarter panel ~", "sill ~", 0.09, 8.0), ("quarter panel ~", "rear post ~", 0.09, 7.0), ("quarter panel ~", "tail post ~", 0.09, 7.0), ("quarter panel ~", "rear wheelhouse ~", 0.06, 7.0),
        ("rear post ~", "rear wheelhouse ~", 0.12, 9.0), ("tail post ~", "tail sill", 0.10, 9.0), ("tail sill", "front floor", 0.06, 8.0), ("tail sill", "quarter panel ~", 0.09, 7.0), ("tail sill", "tail panel", 0.09, 6.0), ("rear wheelhouse ~", "front floor", 0.06, 7.0),
        ("hood side ~", "nose panel", 0.03, 6.0), ("nose panel", "radiator support", 0.07, 6.0), ("nose panel", "grille", 0.05, 2.5), ("lamp mask", "nose panel", 0.05, 2.5), ("hood side ~", "apron ~", 0.09, 7.0),
        ("front wing ~", "hood side ~", 0.06, 7.0), ("front wing ~", "cowl panel", 0.06, 7.0), ("battery tray", "apron right", 0.06, 6.0),
        ("apron ~", "bulkhead", 0.06, 7.0), ("radiator support", "apron ~", 0.10, 7.0), ("hood frame", "hood", 0.03, 4.0), ("hatch frame", "hatch", 0.035, 5.0), ("tailgate frame", "tailgate", 0.035, 5.0),
    ] {
        b.weld(x, y, reach, 0.045, kn);
    }
    b.bolt("radiator support", "nose crossmember", at(-0.430, 0.330, 0.600), 12.0);
    b.bolt("apron ~", "frame horn ~", at(-0.200, 0.375, 0.620), 10.0);
    b.bolt("apron ~", "frame rail ~", at(0.500, 0.380, 0.615), 10.0);
    for d in [-0.028, 0.028] {
        b.bolt("front bumper bracket ~", "frame horn ~", at(-0.520, 0.345, 0.548 + d), 28.0);
        b.bolt("front bumper bracket ~", "front bumper", at(-0.632, 0.345, 0.550 + d), 22.0);
        b.bolt("rear bumper bracket ~", "frame rail ~", at(3.780, 0.460, 0.566 + d), 28.0);
        b.bolt("rear bumper bracket ~", "rear bumper", at(3.930, 0.460, 0.552 + d), 22.0);
    }
    for (u, h) in [(0.84, 0.62), (1.35, 0.62), (1.90, 0.62), (2.50, 0.645), (3.10, 0.635), (3.70, 0.63)] {
        let [y, _] = LADDER.line(u);
        b.bolt("front floor", LADDER.on(u), at(u, y, h), 76.0);
    }
    // both ends of the front springs hang on stout hangers, riveted to the frame
    for u in [-0.500, 0.500] {
        let [y, h] = LADDER.line(u);
        for d in [-0.03, 0.03] {
            b.bolt("front leaf spring ~", LADDER.on(u), at(u + d, y + 0.035, h - 0.03), 60.0);
        }
    }
    for d in [0.0, 0.05] {
        b.bolt("hood frame", "scuttle box", at(0.640 + d, 0.41, 1.190), 11.0);
    }
    b.bolt("hood frame", "radiator support", at(-0.240, 0.260, 1.040), 7.0);
    for h in [0.612, 1.108] {
        b.bolt("front door ~", "hinge post ~", at(0.915, 0.765, h), 46.0);
        b.bolt("rear door ~", "centre post ~", at(1.830, 0.835, h), 42.0);
    }
    b.bolt("front door ~", "centre post ~", at(1.790, 0.835, 1.000), 32.0);
    b.bolt("rear door ~", "rear post ~", at(2.500, 0.835, 1.100), 30.0);
    b.bolt("hatch frame", "rear header", at(3.765, 0.420, 1.632), 28.0);
    b.bolt("hatch frame", "tail post ~", at(3.830, 0.720, 1.130), 16.0);
    b.bolt("tailgate frame", "tail sill", at(3.860, 0.480, 0.640), 32.0);
    b.bolt("tailgate frame", "tail post ~", at(3.850, 0.720, 1.030), 24.0);
    b.bolt("engine block", "engine crossmember", at(0.120, 0.110, 0.520), 110.0);
    b.bolt_once("transfer case", "gearbox crossmember", at(1.150, 0.0, 0.500), 78.0);
    for h in [0.950, 0.720] {
        b.bolt("radiator", "radiator support", at(-0.280, 0.305, h), 6.0);
    }
    for u in [0.07, 0.21] {
        b.bolt_once("battery", "battery tray", at(u, -0.375, 0.714), 4.0);
    }
    for y in [-0.270, DRIVER] {
        b.bolt_once("master cylinders", "bulkhead", at(0.712, y, 0.985), 8.0);
    }
    for y in [-0.05, 0.17] {
        b.bolt_once("heater box", "bulkhead", at(0.730, y, 0.900), 6.0);
    }
    for u in [3.12, 3.48] {
        b.bolt_once("fuel tank", "frame rail right", at(u, -0.380, 0.530), 26.0);
    }
    b.bolt_once("silencer left", "frame rail left", at(1.400, 0.360, 0.470), 3.0);
    b.bolt_once("silencer left", "frame rail left", at(1.800, 0.370, 0.470), 3.0);
    b.bolt_once("tail pipe left", "frame rail left", at(3.200, 0.480, 0.490), 2.0);
    for (n, u, half, h) in [("front bench", 1.800, 0.50, 0.950), ("rear bench", 2.590, 0.42, 0.930)] {
        for y in [half, -half] {
            b.bolt(&format!("{n} back shell"), &format!("{n} frame"), at(u - 0.02, y, h - 0.03), 14.0);
        }
    }
    b.weld("dash", "scuttle box", 0.22, 0.16, 7.0);
    b.bolt("dash", "hinge post ~", at(0.930, 0.725, 1.130), 9.0);
    b.bolt_once("steering column", "dash", at(1.050, DRIVER, 1.000), 8.0);
    b.bolt_once("steering column", "bulkhead", at(0.720, DRIVER, 0.780), 6.0);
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
