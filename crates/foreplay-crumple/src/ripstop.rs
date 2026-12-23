// SPDX-License-Identifier: MPL-2.0
//! Ripstop: a short, plain four-wheel drive of the late sixties. A narrow hood between flat
//! wings, a white mask round the lamps, a square tub with a white lid, two doors at the back and
//! the spare wheel on an arm of its own outside them.

use crate::kit::{Bench, Car, Drives, Finish, Piece, Trim, Tyre, at, blob, boxed, metal, resample, rod, turned};
use crate::outfit::{Dials, Sprung, battery, casing, corners, exhaust, helm, hoop, pedals, radiator, round_lamp, settle, skin_of, smooth_min, wheel_box, wheels};
use crate::ranch::{Hut, Ladder, apron, belt, lever, pair_of_seats, pane, steering_box, straight, support};
use crate::rig::Fix;
use crate::shape::{Mesh, ease, path};
use crate::works::{bead, beam, glide, smooth_max, steel_wheel};
use bevy_math::{Quat, Vec2, Vec3};
use std::f32::consts::{FRAC_PI_2, PI};

pub const CAR: Car = Car {
    name: "ripstop",
    trim: Trim { paint: [0.450, 0.036, 0.013], second: [0.780, 0.765, 0.715], metal: 0.0, seats: [0.026, 0.026, 0.028], carpet: [0.045, 0.045, 0.047] },
    weighs: 1860.0,
    drives: Drives { low: false, top_speed: 36.0, to_sixty: 19.0, grip: 0.76, front_drive: 0.5, redline_rpm: 4000.0, drag_area: 1.60, spring: 46_000.0 },
    make,
};

const REAR: f32 = 2.285;
const TRACK: f32 = 1.410;
const TYRE: Tyre = Tyre { r: 0.375, wide: 0.196, bead: 0.1905, hub: 0.362, blocks: true };
const GAP: f32 = 0.0032;
/// The edge of the white lid.
const GUTTER: f32 = 1.795;
/// The lower edge of the doors.
const HEM: f32 = 0.622;

const LADDER: Ladder = Ladder {
    rail: &[[-0.660, 0.365, 0.560], [-0.42, 0.365, 0.565], [-0.20, 0.365, 0.572], [0.02, 0.365, 0.580], [0.45, 0.368, 0.565], [0.80, 0.372, 0.555], [1.70, 0.376, 0.555], [2.00, 0.385, 0.585], [2.285, 0.385, 0.600], [2.65, 0.385, 0.580], [2.920, 0.385, 0.570]],
    half: [0.032, 0.054],
    mm: 4.0,
    kg: 74.0,
    horn: [0.150, 2.9],
    cross: &[("nose crossmember", -0.600, 0.0), ("engine crossmember", 0.120, 0.090), ("gearbox crossmember", 1.140, 0.050), ("axle crossmember", 1.900, 0.0), ("tail crossmember", 2.860, 0.0)],
    tyre: TYRE,
    base: REAR,
    track: [TRACK, TRACK],
    gear: [-0.200, -0.090],
    discs: [false, false],
    sprung: [Sprung::Leaves { y: 0.440, half: 0.500, n: 6, up: 0.050 }, Sprung::Leaves { y: 0.440, half: 0.530, n: 7, up: 0.050 }],
    axle_kg: [90.0, 86.0],
    transfer: [1.030, 0.480],
};

const HUT: Hut = Hut {
    skin: whole,
    floor: [0.710, 2.895, 0.700, 0.632],
    hump: 0.150,
    bulkhead: [0.690, 0.635, 0.640, 1.245],
    sill: [0.722, 0.530],
    posts: &[
        ("cowl post", 0.030, &[[0.735, 0.640], [0.735, 1.230]]),
        ("hinge post", 0.036, &[[0.890, 0.530], [0.890, 1.250]]),
        ("screen post", 0.018, &[[0.905, 1.200], [0.940, 1.370], [1.062, 1.785]]),
        ("centre post", 0.020, &[[1.828, 0.530], [1.828, 1.785]]),
        ("tail post", 0.020, &[[2.730, 0.690], [2.746, 1.250], [2.746, 1.785]]),
    ],
    rail: &[[1.045, 1.802], [1.800, 1.812], [2.800, 1.802]],
    bows: &[("screen header", 1.065, 0.600), ("roof bow 1", 1.828, 0.600), ("rear header", 2.790, 0.600)],
    roof: 1.930,
    deep: [0.046, 0.018],
    steel: [2.4e8, 3.8e8],
};

/// Behind the front axle, out from the middle, above the road.
fn q(p: Vec3) -> Vec3 {
    Vec3::new(-p.z, p.x.abs(), p.y)
}

/// Half as wide as the body is: a narrow hood, then a scuttle that spreads out to the tub.
fn girth(u: f32) -> f32 {
    glide(&[[-0.40, 0.538], [0.0, 0.572], [0.490, 0.622], [0.620, 0.655], [0.800, 0.738], [0.920, 0.774], [4.0, 0.774]], u)
}

fn top(u: f32, y: f32) -> f32 {
    let mid = glide(&[[-0.40, 1.160], [-0.30, 1.180], [0.0, 1.212], [0.490, 1.248], [0.600, 1.280], [0.847, 1.345], [4.0, 1.345]], u);
    // the middle of the hood stands up, with a slope down to each side
    let drop = glide(&[[-0.40, 0.040], [0.0, 0.036], [0.55, 0.020], [0.80, 0.0], [4.0, 0.0]], u);
    let g = girth(u);
    mid - drop * ease(0.50 * g, 0.80 * g, y) - 0.010 * (y / 0.6).powi(2)
}

fn side(h: f32) -> f32 {
    glide(&[[0.45, 0.764], [0.50, 0.774], [1.24, 0.774], [1.30, 0.766]], h)
}

fn tail(_h: f32) -> f32 {
    2.940
}

fn lower(p: Vec3) -> f32 {
    let v = q(p);
    let e = 0.004;
    let slope = (top(v.x, v.y + e) - top(v.x, v.y - e)) / (2.0 * e);
    let lean = (girth(v.x + e) - girth(v.x - e)) / (2.0 * e);
    let wall = smooth_max((v.y - girth(v.x)) / (1.0 + lean * lean).sqrt(), v.y - side(v.z), 0.004);
    let lid = smooth_max((v.z - top(v.x, v.y)) / (1.0 + slope * slope).sqrt(), wall, 0.050);
    smooth_max(smooth_max(lid, -0.370 - v.x, 0.024), v.x - tail(v.z), 0.090)
}

fn screen(h: f32) -> f32 {
    0.847 + 0.344 * (h.max(1.10) - 1.355)
}

fn back(h: f32) -> f32 {
    2.936 - 0.030 * (h.max(1.10) - 1.250)
}

fn flank(h: f32) -> f32 {
    0.768 - 0.115 * (h.max(1.10) - 1.250)
}

fn cabin(p: Vec3) -> f32 {
    let v = q(p);
    let (u, y) = (v.x, v.y.min(0.90));
    let roof = glide(&[[0.80, 1.855], [1.00, 1.880], [1.30, 1.916], [2.40, 1.926], [2.95, 1.892]], u) - 0.034 * (y / 0.64).powf(2.6);
    let lid = smooth_max((v.z - roof) * 0.98, (y - flank(v.z)) * 0.99, 0.052);
    let front = smooth_max(lid, (screen(v.z) - u) * 0.945, 0.040);
    smooth_max(front, (u - back(v.z)) * 0.995, 0.110)
}

fn whole(p: Vec3) -> f32 {
    if p.y < 1.05 { lower(p) } else { smooth_min(lower(p), cabin(p), 0.008) }
}

const REAR_ARCH: [[f32; 2]; 8] = [[1.880, 0.20], [1.900, 0.500], [1.975, 0.700], [2.080, 0.796], [2.480, 0.796], [2.570, 0.700], [2.630, 0.600], [2.640, 0.20]];

fn arch(p: Vec3) -> f32 {
    let v = q(p);
    if v.y < 0.45 { 0.2 } else { corners(Vec2::new(v.x, v.z), &REAR_ARCH, 0.034) }
}

fn hem_line(u: f32) -> f32 {
    glide(&[[-0.45, 0.760], [-0.330, 0.760], [-0.300, 0.895], [0.180, 0.895], [0.800, 0.476], [2.60, 0.476], [2.66, 0.610], [3.00, 0.616]], u)
}

fn wind(p: Vec3) -> f32 {
    let v = q(p);
    corners(Vec2::new(v.y, v.z), &[[-0.5, 1.412], [0.605, 1.412], [0.578, 1.732], [-0.5, 1.732]], 0.030).max(v.x - screen(v.z) - 0.050)
}

/// Door, side, and the one that bends round the corner to the back.
fn side_glass(p: Vec3) -> [f32; 3] {
    let v = q(p);
    let w = Vec2::new(v.x, v.z);
    [
        corners(w, &[[1.012, 1.345], [1.122, 1.737], [1.682, 1.737], [1.682, 1.345]], 0.020).max(0.45 - v.y),
        corners(w, &[[1.888, 1.354], [1.888, 1.728], [2.676, 1.728], [2.676, 1.354]], 0.030).max(0.45 - v.y),
        smooth_max((v.z - 1.541).abs() - 0.205, smooth_max(2.792 - v.x, 0.535 - v.y, 0.010), 0.030),
    ]
}

fn cargo_glass(p: Vec3) -> f32 {
    let v = q(p);
    corners(Vec2::new(v.y, v.z), &[[0.085, 1.362], [0.405, 1.362], [0.405, 1.720], [0.085, 1.720]], 0.024).max(2.6 - v.x)
}

/// The door: upright to the belt, then along the screen, its lower corners well rounded.
fn door(p: Vec3) -> f32 {
    let v = q(p);
    corners(Vec2::new(v.x, v.z), &[[1.005, HEM + 0.070], [1.005, 1.265], [1.182, 1.890], [1.728, 1.890], [1.728, HEM + 0.070]], 0.070).max(0.45 - v.y)
}

const SPLIT: f32 = 1.798;

fn hood(p: Vec3) -> f32 {
    let v = q(p);
    (v.x - 0.487).max(1.074 - v.z)
}

/// Both back doors together.
fn gate(p: Vec3) -> f32 {
    let v = q(p);
    corners(Vec2::new(v.y, v.z), &[[-0.4, 0.690], [0.450, 0.690], [0.450, 1.762], [-0.4, 1.762]], 0.024).max(2.60 - v.x)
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
    let skin = skin_of(whole, at(3.00, 0.0, 0.44), at(-0.43, 0.82, 1.98), 0.017, 0.0005);
    let glass = skin.clone();
    let all = |p: Vec3| side_glass(p).into_iter().fold(cargo_glass(p), f32::min);
    let s = skin.drop(|p| p.y - hem_line(-p.z)).drop(arch).drop(wind).drop(all);

    b.stage = 5;
    pane(b, "windscreen", &glass.keep(|p| wind(p) + 0.004), true, true, 11.0, [0.013, 0.008], "screen frame");
    b.stage = 6;
    for (i, (n, on, kg)) in [("front door glass ~", "front door ~", 4.2f32), ("side window ~", "quarter panel ~", 6.0), ("corner window ~", "quarter panel ~", 2.2)].into_iter().enumerate() {
        pane(b, n, &glass.keep(|p| side_glass(p)[i] + 0.004), false, false, kg, [0.011, 0.008], on);
    }
    pane(b, "cargo door glass ~", &glass.keep(|p| cargo_glass(p) + 0.004), false, false, 2.0, [0.011, 0.008], "cargo door ~");
    b.rides("glass divider ~", beam(&[1.335f32, 1.54, 1.752].map(|h| lay(1.215, flank(h), h, -0.003)), 0.009, 0.006), Finish::Chrome, 0.4, "front door ~");

    let (lid, s) = (s.keep(|p| hood(p) + GAP), s.drop(|p| hood(p) - GAP));
    let (backs, s) = (s.keep(|p| gate(p) + GAP).keep(|p| 0.0022 - p.x), s.drop(|p| gate(p) - GAP));
    b.stage = 2;
    let (roof, s) = (s.keep(|p| GUTTER - p.y), s.drop(|p| GUTTER - p.y));
    b.sheet("roof", fold(roof, 0.002, 0.014).both(), Finish::Second, 1.0, 24.0, &mild);
    b.stage = 6;
    let split = |p: Vec3| (-p.z - SPLIT).max(door(p));
    let (doors, s) = (s.keep(|p| split(p) + GAP), s.drop(|p| split(p) - GAP));
    b.sheet("front door ~", fold(doors, 0.0020, 0.024), Finish::Paint, 1.0, 22.0, &mild);
    // all that is left before the doors; under them the tub runs on
    let ahead = |p: Vec3| (-p.z - 0.934).min((-p.z - 1.300).max(HEM - p.y));
    let (fore, behind) = (s.keep(ahead), s.drop(ahead));
    b.stage = 7;
    let (frame, fore) = (fore.keep(|p| 1.338 - p.y), fore.drop(|p| 1.338 - p.y - GAP * 0.4));
    b.sheet("screen frame", fold(frame, 0.002, 0.012).both(), Finish::Paint, 1.1, 9.0, &mild);
    let (scuttle, fore) = (fore.keep(|p| 0.490 + p.z), fore.drop(|p| 0.490 - GAP + p.z));
    b.sheet("scuttle panel", fold(scuttle, 0.002, 0.014).both(), Finish::Paint, 1.0, 13.0, &mild);
    let (nose, flank_) = (fore.keep(|p| -p.z + 0.325), fore.drop(|p| -p.z + 0.325 - 0.001));
    b.sheet("nose panel", fold(nose, 0.002, 0.012).drop(|p| (p.x.abs() - 0.305).max((p.y - 1.012).abs() - 0.066)).drop(|p| Vec2::new(p.x - 0.418, p.y - 1.012).length() - 0.092).both(), Finish::Paint, 1.1, 5.0, &mild);
    b.sheet("hood side ~", fold(flank_, 0.002, 0.012), Finish::Paint, 1.0, 3.2, &mild);
    b.stage = 2;
    b.sheet("quarter panel ~", fold(behind.keep(|p| 0.300 - p.x.abs()), 0.0020, 0.016), Finish::Paint, 1.0, 23.0, &mild);
    b.sheet("tail panel", behind.keep(|p| p.x.abs() - 0.304).both(), Finish::Paint, 1.1, 2.0, &mild);
    b.weld("tail panel", "quarter panel ~", 0.03, 0.03, 8.0);

    b.stage = 9;
    // the lip of the hood has a wide mouth for air in it
    let mouth = |p: Vec3| corners(Vec2::new(p.x.abs(), p.y), &[[-0.2, 1.112], [0.270, 1.112], [0.230, 1.128], [-0.2, 1.132]], 0.008).max(-p.z + 0.340);
    b.sheet("hood", fold(lid.clone().drop(mouth), 0.0020, 0.012).both(), Finish::Paint, 1.0, 15.0, &mild);
    let brace = |p: Vec3| {
        let v = q(p);
        (-(hood(p) + 0.080)).min((v.y - 0.40 * ((v.x - 0.05) / 0.40).abs()).abs() - 0.036).max(hood(p) + 0.030).max(-0.300 - v.x).max(v.y - 0.90 * girth(v.x))
    };
    b.sheet("hood frame", lid.offset(-0.018).keep(brace).hem(0.004, 0.006, |p| p.x.abs() > 1e-4).both(), Finish::Under, 0.8, 7.0, &mild);
    b.rides("hood mouth mesh", weave(0.262, 1.100, 1.138, 0.014, -0.356), Finish::Black, 0.3, "hood");
    b.stage = 6;
    b.sheet("cargo door ~", fold(backs.clone(), 0.0020, 0.018), Finish::Paint, 1.0, 11.0, &mild);
    b.sheet("cargo door frame ~", backs.offset(-0.020).keep(|p| {
        let v = q(p);
        ((gate(p) + 0.070).min(v.y - 0.070).max(-9.0) * -1.0).min((v.z - 1.02).abs() - 0.045).max(gate(p) + 0.014).max(0.014 - v.y).max(0.016 - cargo_glass(p))
    }).hem(0.003, 0.008, |_| true), Finish::Under, 1.0, 4.5, &mild);

    // flat wings: a blunt tip, level over the wheel, and a long slope down to the sill
    b.stage = 7;
    let line = path(&[at(-0.392, 0.0, 0.838), at(-0.368, 0.0, 0.888), at(-0.262, 0.0, 0.950), at(-0.150, 0.0, 0.964), at(0.110, 0.0, 0.964), at(0.215, 0.0, 0.930), at(0.775, 0.0, 0.468)], 0.012);
    let n = line.len() - 1;
    let wing = Mesh::grid(n, 40, |s, t| {
        let i = ((s * n as f32).round() as usize).min(n);
        let along = (line[(i + 1).min(n)] - line[i.saturating_sub(1)]).normalize();
        let up = Vec3::X.cross(along).normalize();
        let up = if up.y < 0.0 { -up } else { up };
        let u = -line[i].z;
        // the outer tip is cut round in plan
        let out = 0.832 - 0.050 * ease(-0.300, -0.392, u).powi(2);
        let inner = girth(u.max(-0.36)) - 0.004;
        let k = (t / 0.74).min(1.0);
        let a = ((t - 0.74) / 0.26).max(0.0);
        let (sn, cs) = (a.min(0.55) / 0.55 * FRAC_PI_2).sin_cos();
        let y = inner + (out - 0.026 - inner) * k + 0.026 * sn;
        let fall = 0.026 * (1.0 - cs) + 0.034 * ((a - 0.55) / 0.45).max(0.0);
        line[i] + Vec3::X * y + up * (0.004 * ease(0.0, 0.7, k) - fall)
    });
    b.sheet("front wing ~", fold(wing, 0.0025, 0.008), Finish::Paint, 1.1, 8.5, &mild);
    // the joint between tub and cab, a seam round the back half
    b.stage = 2;
    let seam: Vec<Vec3> = (0..=70).map(|i| 1.822 + (2.86 - 1.822) * i as f32 / 70.0).map(|u| lay(u, 0.774, 1.045, 0.0004)).collect();
    b.rides("tub seam ~", bead(&seam, 0.0026, 0.0022, false), Finish::Rubber, 0.1, "quarter panel ~");
    b.stage = 6;
    let seam: Vec<Vec3> = (0..=40).map(|i| lay(1.000 + 0.735 * i as f32 / 40.0, 0.774, 1.062, 0.0)).collect();
    b.rides("door crease ~", bead(&seam, 0.0055, 0.0032, false), Finish::Paint, 0.1, "front door ~");
    b.stage = 2;
    // rain drips off a white lip all round
    let drip: Vec<Vec3> = path(&[at(0.990, 0.0, 1.800), at(0.995, 0.50, 1.800), at(1.060, 0.70, 1.800), at(1.30, 0.705, 1.800), at(2.70, 0.705, 1.800), at(2.86, 0.66, 1.800), at(2.92, 0.50, 1.800), at(2.92, 0.0, 1.800)], 0.03).into_iter().map(|p| settle(&cabin, p, 0.004)).collect();
    b.rides("gutter ~", Mesh::sweep(&drip, &[[-0.004, -0.010], [0.012, -0.008], [0.014, 0.004], [0.008, 0.004], [0.006, -0.002], [-0.004, -0.002]].map(Vec2::from), true, false, |_| Vec3::Y, |_| 1.0).with(&bead(&drip, 0.006, 0.005, false)), Finish::Second, 1.0, "roof");
}

/// Woven wire across an opening, `half` wide between `lo` and `hi`.
fn weave(half: f32, lo: f32, hi: f32, step: f32, u: f32) -> Mesh {
    let mut m = Mesh::default();
    let tall = hi - lo;
    let n = ((2.0 * half + tall) / step) as i32;
    for i in 0..n {
        let y = -half - tall + step * i as f32 + 0.5 * step;
        for s in [1.0f32, -1.0] {
            // a wire at forty-five degrees, cut at both ends of the opening
            let a = (-half - y).max(0.0);
            let z = (half - y).min(tall);
            if z - a > 0.004 {
                m.add(&rod(at(u + 0.0008 * s, s * (y + a), lo + a), at(u + 0.0008 * s, s * (y + z), lo + z), 0.0014));
            }
        }
    }
    m
}

fn face(b: &mut Bench) {
    let bar = metal(2.6e8, 4.2e8, 0.6);
    b.stage = 8;
    // a white mask round lamps and mesh, its ends round
    let outline = |p: Vec2| corners(Vec2::new(p.x.abs(), p.y), &[[-0.2, 0.980], [0.440, 0.980], [0.440, 1.044], [-0.2, 1.044]], 0.074);
    let mask = Mesh::grid(80, 260, |s, t| {
        let (y, h) = (0.530 * (2.0 * t - 1.0), 0.892 + 0.240 * s);
        let d = outline(Vec2::new(y, h));
        let dish = 0.014 * ease(0.128, 0.094, Vec2::new(y.abs() - 0.418, h - 1.012).length());
        at(-0.378 - 0.010 * ease(0.0, -0.014, d) + dish, y, h)
    });
    let hole = |p: Vec3| corners(Vec2::new(p.x.abs(), p.y), &[[-0.2, 0.968], [0.276, 0.968], [0.276, 1.056], [-0.2, 1.056]], 0.018);
    let mask = mask.keep(|p| outline(Vec2::new(p.x, p.y))).drop(hole).drop(|p| Vec2::new(p.x.abs() - 0.418, p.y - 1.012).length() - 0.092);
    b.sheet("lamp mask", mask.hem(0.003, 0.010, |_| true), Finish::Second, 1.0, 2.6, &mild());
    b.caged("grille", weave(0.292, 0.952, 1.072, 0.0125, -0.366), Mesh::grid(8, 24, |s, t| at(-0.366, 0.292 * (2.0 * t - 1.0), 0.952 + 0.120 * s)), Finish::Black, 1.2, 1.6, &mild());
    round_lamp(b, "headlamp", at(-0.366, 0.418, 1.012), Vec3::Z, 0.088, "nose panel");
    // a plain steel channel for a bumper
    let l: Vec<Vec3> = (0..=40).map(|i| 0.800 * (i as f32 / 20.0 - 1.0)).map(|y| at(-0.705, y, 0.580)).collect();
    b.sheet("front bumper", Mesh::sweep(&l, &[[0.010, 0.060], [0.003, 0.066], [-0.062, 0.066]].map(Vec2::from), false, false, |_| Vec3::Y, |_| 1.0).with(&Mesh::sweep(&l, &[[0.010, 0.060], [0.010, -0.060], [0.003, -0.066], [-0.062, -0.066]].map(Vec2::from), false, false, |_| Vec3::Y, |_| 1.0)).weld(1e-4), Finish::Silver, 3.4, 17.0, &bar);
    b.sheet("front bumper bracket ~", beam(&[at(-0.690, 0.365, 0.572), at(-0.62, 0.365, 0.566), at(-0.540, 0.365, 0.562)], 0.012, 0.042), Finish::Under, 5.0, 3.0, &bar);
    b.rides("front plate", boxed(at(-0.722, 0.0, 0.580), [0.150, 0.054, 0.001], 0.001).with(&boxed(at(-0.719, 0.0, 0.580), [0.156, 0.060, 0.002], 0.001)), Finish::White, 0.4, "front bumper");
    let hook = |y: f32| Mesh::tube(&path(&[at(-0.700, y - 0.028, 0.650), at(-0.700, y - 0.028, 0.690), at(-0.700, y + 0.028, 0.690), at(-0.700, y + 0.028, 0.650)], 0.012), 0.0085, 12);
    b.rides("tow hooks", hook(0.40).with(&hook(-0.40)), Finish::Black, 1.6, "front bumper");
    // turning lamps stand on the tips of the wings
    b.stage = 7;
    let c = at(-0.352, 0.706, 0.946);
    b.rides("wing lamp foot ~", boxed(c, [0.064, 0.041, 0.028], 0.012), Finish::Chrome, 0.2, "front wing ~");
    b.rides("wing lamp ~", Mesh::grid(20, 30, |s, t| { let (r, p) = (2.0 * s - 1.0, 2.0 * t - 1.0); c + Vec3::new(0.056 * p, 0.033 * r, 0.026 + 0.022 * ((1.0 - p.powi(8)) * (1.0 - r.powi(8))).max(0.0).powf(0.4) + 0.0007 * (r * 30.0).sin()) }), Finish::Amber, 0.15, "front wing ~");
    // rubber straps hold the hood down at its front corners
    let y = girth(-0.24);
    let strap = boxed(at(-0.240, y + 0.010, 1.042), [0.007, 0.050, 0.011], 0.005).with(&boxed(at(-0.240, y + 0.006, 0.985), [0.012, 0.012, 0.018], 0.004)).with(&rod(at(-0.265, y + 0.014, 1.098), at(-0.215, y + 0.014, 1.098), 0.006));
    b.rides("hood strap ~", strap, Finish::Black, 0.2, "hood side ~");
}

fn stern(b: &mut Bench) {
    let bar = metal(2.6e8, 4.2e8, 0.6);
    b.stage = 6;
    for (n, h, tall, f) in [("tail lamp", 0.826f32, 0.052f32, Finish::RedLens), ("rear turning lamp", 0.735, 0.036, Finish::AmberLens)] {
        let c = at(2.944, 0.640, h);
        b.rides(&format!("{n} ~"), Mesh::grid(24, 24, |s, t| { let (p, r) = (2.0 * t - 1.0, 2.0 * s - 1.0); c + Vec3::new(0.040 * p, tall * r, -0.028 * ((1.0 - p.powi(8)) * (1.0 - r.powi(8))).max(0.0).powf(0.4) - 0.0008 * (r * 34.0).sin()) }), f, 0.2, "quarter panel ~");
        b.rides(&format!("{n} reflector ~"), Mesh::grid(6, 6, |s, t| c + Vec3::new(0.040 * (2.0 * t - 1.0), tall * (2.0 * s - 1.0), -0.002)), Finish::Mirror, 0.05, "quarter panel ~");
        let k = [[-1.0f32, -1.0f32], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]].map(|w| c + Vec3::new(0.043 * w[0], (tall + 0.003) * w[1], -0.004));
        b.rides(&format!("{n} rim ~"), bead(&resample(&k, 100), 0.005, 0.009, true), Finish::Chrome, 0.1, "quarter panel ~");
    }
    b.rides("side marker ~", boxed(at(2.740, 0.774, 0.965), [0.009, 0.020, 0.044], 0.006).with(&boxed(at(2.740, 0.772, 0.965), [0.005, 0.026, 0.050], 0.004)), Finish::Red, 0.1, "quarter panel ~");
    // the last crossmember is the bumper, with a step at each end
    let l: Vec<Vec3> = (0..=30).map(|i| at(2.978, 0.690 * (i as f32 / 15.0 - 1.0), 0.560)).collect();
    b.sheet("rear bumper", beam(&l, 0.024, 0.050), Finish::Silver, 3.0, 15.0, &bar);
    b.sheet("rear bumper bracket ~", beam(&[at(2.850, 0.385, 0.572), at(2.90, 0.385, 0.568), at(2.958, 0.385, 0.562)], 0.012, 0.044), Finish::Under, 5.0, 3.0, &bar);
    b.rides("rear plate", boxed(at(3.006, 0.430, 0.560), [0.150, 0.046, 0.001], 0.001).with(&boxed(at(3.004, 0.430, 0.560), [0.156, 0.050, 0.002], 0.001)), Finish::White, 0.4, "rear bumper");
    b.rides("tow hook", rod(at(2.99, 0.0, 0.54), at(3.08, 0.0, 0.500), 0.022).with(&turned(at(3.090, 0.0, 0.500), Vec3::Y, &[[-0.02, 0.0], [-0.02, 0.024], [0.03, 0.020], [0.05, 0.016], [0.052, 0.0]], 24)), Finish::Iron, 3.5, "rear bumper");
    // the spare wheel swings aside on an arm of its own
    let tube = |l: &[Vec3], r: f32| beam(&path(l, 0.05), r, r);
    let arm = tube(&[at(2.985, -0.700, 0.735), at(2.985, 0.0, 0.735), at(2.985, 0.560, 0.735)], 0.020)
        .with(&tube(&[at(2.985, -0.700, 0.735), at(2.985, -0.700, 1.060)], 0.020))
        .with(&tube(&[at(2.985, -0.700, 1.055), at(2.990, -0.180, 1.020), at(2.985, 0.300, 0.750)], 0.018));
    b.sheet("spare carrier", arm, Finish::Paint, 3.0, 13.0, &bar);
    let (rim, dome) = steel_wheel(TYRE.bead, 0.076, 0, [0.013, 0.010], 6);
    let m = at(3.118, -0.180, 1.020);
    let turn = Quat::from_rotation_y(FRAC_PI_2);
    b.lump("spare wheel", Tyre { hub: TYRE.r, ..TYRE }.mesh().turned(turn).moved(m), Finish::Tyre, 17.0, "spare wheel");
    b.inner("spare wheel rim", rim.turned(turn).moved(m), Finish::Second, 11.0, "spare wheel");
    b.inner("spare wheel cap", dome.turned(turn).moved(m), Finish::Chrome, 0.6, "spare wheel");
    b.inner("spare wheel post", rod(at(2.990, -0.180, 1.020), m, 0.045).with(&turned(at(3.000, -0.180, 1.020), Vec3::NEG_Z, &[[0.0, 0.0], [0.0, 0.110], [0.012, 0.110], [0.014, 0.0]], 40)), Finish::Black, 3.0, "spare wheel");
    for d in [-0.10f32, 0.10] {
        b.bolt_once("spare wheel", "spare carrier", at(2.995, -0.180 + d, 1.018 - 0.05 * d), 26.0);
    }
    let hinge = |h: f32| rod(at(2.972, -0.728, h - 0.045), at(2.972, -0.728, h + 0.045), 0.015).with(&boxed(at(2.955, -0.700, h), [0.045, 0.034, 0.012], 0.004));
    b.rides("carrier hinges", hinge(0.735).with(&hinge(1.055)).with(&boxed(at(2.975, 0.575, 0.735), [0.030, 0.030, 0.022], 0.006)), Finish::Black, 2.0, "spare carrier");
    let mut hinges = Mesh::default();
    for h in [0.800f32, 1.180, 1.660] {
        hinges.add(&rod(at(2.948, 0.476, h - 0.030), at(2.948, 0.476, h + 0.030), 0.010)).add(&boxed(at(2.942, 0.444, h), [0.034, 0.018, 0.005], 0.003)).add(&boxed(at(2.942, 0.506, h), [0.026, 0.018, 0.005], 0.003));
    }
    b.rides("cargo door hinges ~", hinges, Finish::Paint, 0.6, "cargo door ~");
    b.rides("cargo door handle", turned(at(2.940, 0.060, 1.180), Vec3::NEG_Z, &[[0.0, 0.020], [0.016, 0.018], [0.020, 0.0]], 28).with(&rod(at(2.965, 0.060, 1.180), at(2.968, 0.060, 1.090), 0.0075)), Finish::Chrome, 0.5, "cargo door left");
    for (n, u, on) in [("rear mud flap ~", 2.665f32, "quarter panel ~")] {
        b.stage = 2;
        b.rides(n, Mesh::grid(14, 14, move |s, t| at(u + 0.030 * s * s, 0.600 + 0.200 * t, 0.625 - 0.290 * s)).thick(0.006), Finish::Rubber, 1.2, on);
    }
}

fn trim(b: &mut Bench) {
    b.stage = 6;
    let mut hinge = Mesh::default();
    for h in [1.150f32, 0.750] {
        hinge.add(&rod(at(0.936, 0.784, h - 0.034), at(0.936, 0.784, h + 0.034), 0.0095)).add(&boxed(at(0.985, 0.777, h), [0.005, 0.026, 0.048], 0.004)).add(&boxed(at(0.912, 0.772, h), [0.005, 0.030, 0.018], 0.003));
    }
    b.rides("front door hinges ~", hinge, Finish::Paint, 1.1, "front door ~");
    let grip = boxed(at(1.655, 0.777, 0.988), [0.004, 0.019, 0.080], 0.006).with(&Mesh::tube(&path(&[at(1.590, 0.778, 0.994), at(1.600, 0.802, 0.994), at(1.700, 0.806, 0.994), at(1.715, 0.780, 0.994)], 0.01), 0.0095, 14));
    b.rides("front door handle ~", grip, Finish::Chrome, 0.6, "front door ~");
    b.rides("front door lock ~", turned(at(1.728, 0.774, 1.150), Vec3::X, &[[0.0, 0.012], [0.007, 0.011], [0.008, 0.0]], 24), Finish::Chrome, 0.1, "front door ~");
    // a round mirror on a long bent arm
    let c = at(1.170, 0.985, 1.395);
    let face_ = Vec3::new(-0.16, 0.0, -1.0).normalize();
    b.rides("door mirror ~", turned(c, -face_, &[[-0.004, 0.066], [0.002, 0.069], [0.014, 0.062], [0.024, 0.040], [0.030, 0.0]], 48).with(&Mesh::tube(&path(&[at(0.985, 0.778, 1.150), at(0.990, 0.815, 1.170), at(0.995, 0.850, 1.270), at(1.060, 0.930, 1.350), c - face_ * 0.026], 0.02), 0.0068, 12)), Finish::Chrome, 1.2, "front door ~");
    b.rides("door mirror glass ~", turned(c + face_ * 0.003, face_, &[[0.0, 0.064], [0.001, 0.0]], 48), Finish::Mirror, 0.2, "front door ~");
    b.stage = 7;
    // wipers hang from above the glass
    let mut w = Mesh::default();
    for (foot, way) in [(0.330f32, 0.34f32), (-0.270, 0.34)] {
        let f = lay(screen(1.768), foot, 1.768, 0.0);
        w.add(&turned(f, Vec3::new(0.0, 0.25, 1.0), &[[0.0, 0.016], [0.020, 0.013], [0.026, 0.0]], 20));
        let p = |k: f32| { let (y, h) = (foot + way * k * 0.86, 1.755 - 0.325 * k); at(screen(h) - 0.016, y, h) };
        w.add(&Mesh::tube(&(4..=20).map(|i| p(i as f32 / 20.0)).collect::<Vec<_>>(), 0.0045, 6)).add(&Mesh::tube(&path(&[f + Vec3::Z * 0.020, p(0.60) + Vec3::Z * 0.012], 0.02), 0.0042, 8));
    }
    b.rides("wipers", w, Finish::Black, 1.0, "screen frame");
    // slits for hot air at the back of the hood, and more in its sides below
    let slit = (0..8).fold(Mesh::default(), |m, i| {
        let u = 0.250 + 0.026 * i as f32;
        let l: Vec<Vec3> = (0..=8).map(|k| lay(u, girth(u), 1.120 + 0.058 * k as f32 / 8.0, 0.002)).collect();
        m.with(&Mesh::sweep(&l, &[[-0.0075, -0.002], [-0.0050, 0.006], [0.0020, 0.008], [0.0080, -0.002]].map(Vec2::from), true, false, |_| Vec3::X, |t| (8.0 * t.min(1.0 - t)).min(1.0).sqrt().max(0.05)))
    });
    b.rides("hood louvres ~", slit, Finish::Paint, 0.3, "hood");
    let slit = (0..7).fold(Mesh::default(), |m, i| {
        let h = 0.858 + 0.021 * i as f32;
        let l: Vec<Vec3> = (0..=10).map(|k| lay(0.545 + 0.120 * k as f32 / 10.0, 0.66, h, 0.002)).collect();
        m.with(&Mesh::sweep(&l, &[[-0.0075, -0.002], [-0.0050, 0.007], [0.0020, 0.009], [0.0080, -0.002]].map(Vec2::from), true, false, |_| Vec3::X, |t| (8.0 * t.min(1.0 - t)).min(1.0).sqrt().max(0.05)))
    });
    b.rides("scuttle louvres ~", slit, Finish::Paint, 0.4, "scuttle panel");
    b.rides("scuttle vent", (0..23).fold(Mesh::default(), |m, i| m.with(&boxed(lay(0.665, 0.020 * (i as f32 - 11.0), 1.30, 0.001), [0.005, 0.002, 0.016], 0.001))), Finish::Black, 0.3, "scuttle panel");
    let hinge = |y: f32| boxed(lay(0.455, y, 1.24, 0.006), [0.022, 0.006, 0.030], 0.004).with(&boxed(lay(0.540, y, 1.26, 0.006), [0.022, 0.006, 0.034], 0.004)).with(&rod(lay(0.490, y - 0.024, 1.25, 0.014), lay(0.490, y + 0.024, 1.25, 0.014), 0.008));
    b.rides("hood hinges", hinge(0.330).with(&hinge(-0.330)), Finish::Paint, 0.8, "scuttle panel");
    // clamps that let the screen fold flat once the roof is off
    b.rides("screen clamps ~", boxed(lay(0.845, 0.700, 1.350, 0.008), [0.016, 0.034, 0.018], 0.005).with(&rod(lay(0.845, 0.690, 1.380, 0.018), lay(0.845, 0.710, 1.380, 0.030), 0.006)), Finish::Paint, 0.4, "screen frame");
}

fn shell(b: &mut Bench) {
    let mild = mild();
    LADDER.fit(b);
    HUT.fit(b);
    b.stage = 1;
    b.sheet("apron ~", apron([-0.330, 0.690], [0.410, 0.490], [0.625, 0.900, 0.955], 0.532), Finish::Paint, 1.1, 8.0, &mild);
    b.sheet("radiator support", support(-0.318, 0.515, [0.600, 1.085], [0.320, 0.680, 1.055]).drop(|p| Vec2::new(p.x.abs() - 0.418, p.y - 1.012).length() - 0.080), Finish::Paint, 1.4, 6.5, &mild);
    b.sheet("rear wheelhouse ~", wheel_box(REAR, [0.480, 0.755], 0.400, [0.640, 0.880], 0.62), Finish::Paint, 1.0, 6.5, &mild);
    b.sheet("tail sill", beam(&[at(2.892, -0.700, 0.648), at(2.892, 0.0, 0.648), at(2.892, 0.700, 0.648)], 0.030, 0.026), Finish::Under, 1.6, 6.0, &metal(2.6e8, 4.0e8, 0.5));
}

fn works(b: &mut Bench) {
    b.stage = 4;
    let end = straight(b, at(-0.170, 0.0, 0.620), 6, 0.113, 0.440, 285.0, Finish::Iron);
    LADDER.boxes(b, end, 0.620, 108.0);
    radiator(b, at(-0.274, 0.0, 0.865), [0.320, 0.200], 17.0);
    b.rides("radiator hoses", Mesh::tube(&path(&[at(-0.25, 0.20, 1.02), at(-0.18, 0.19, 1.03), at(-0.08, 0.06, 0.95)], 0.01), 0.021, 16).with(&Mesh::tube(&path(&[at(-0.25, -0.20, 0.71), at(-0.16, -0.18, 0.69), at(-0.10, -0.08, 0.72)], 0.01), 0.022, 16)), Finish::Rubber, 2.0, "radiator");
    battery(b, at(0.120, -0.375, 0.850), 21.0);
    b.sheet("battery tray", boxed(at(0.120, -0.390, 0.740), [0.105, 0.004, 0.145], 0.002).with(&boxed(at(0.120, -0.480, 0.790), [0.004, 0.050, 0.100], 0.002)), Finish::Under, 2.0, 1.5, &mild());
    b.lump("master cylinders", rod(at(0.690, 0.370, 0.985), at(0.530, 0.370, 0.985), 0.022).with(&turned(at(0.590, 0.370, 1.005), Vec3::Y, &[[0.0, 0.0], [0.0, 0.030], [0.060, 0.030], [0.066, 0.034], [0.078, 0.032], [0.080, 0.0]], 28)).with(&rod(at(0.690, 0.290, 0.985), at(0.560, 0.290, 0.985), 0.018)).with(&turned(at(0.610, 0.290, 1.000), Vec3::Y, &[[0.0, 0.0], [0.0, 0.022], [0.050, 0.022], [0.060, 0.026], [0.066, 0.0]], 28)), Finish::Iron, 4.0, "master cylinders");
    b.lump("heater box", boxed(at(0.800, -0.020, 0.905), [0.150, 0.120, 0.090], 0.02), Finish::Black, 8.0, "heater box");
    b.stage = 3;
    steering_box(b, &LADDER, -0.150);
    exhaust(b, "left", &[at(0.520, 0.155, 0.700), at(0.640, 0.215, 0.540), at(0.90, 0.240, 0.460), at(1.30, 0.250, 0.460), at(1.85, 0.250, 0.460), at(2.05, 0.240, 0.520), at(2.285, 0.230, 0.545), at(2.48, 0.260, 0.480), at(2.66, 0.440, 0.440), at(2.94, 0.520, 0.440)], [1.20, 1.72], [0.095, 0.056]);
    b.stage = 4;
    b.lump("fuel tank", boxed(at(2.680, -0.060, 0.500), [0.240, 0.074, 0.150], 0.03).with(&Mesh::tube(&path(&[at(2.70, -0.28, 0.53), at(2.71, -0.46, 0.62), at(2.72, -0.735, 0.86)], 0.02), 0.024, 16)), Finish::Black, 62.0, "fuel tank");
    let (rim, dome) = steel_wheel(TYRE.bead, 0.076, 0, [0.013, 0.010], 6);
    b.stage = 9;
    wheels(b, TYRE, REAR, [TRACK, TRACK], ["front axle", "rear axle"], (&rim, Finish::Second, 11.0), (&dome, Finish::Chrome, 0.6), None, 17.0);
}

fn inside(b: &mut Bench) {
    let steel = metal(1.9e8, 3.2e8, 0.6);
    HUT.line(b, Finish::Rubber, [1.08, 2.76, 0.560]);
    b.stage = 5;
    pair_of_seats(b, "front seat", 1.400, 0.370, 0.975, 0.632, 0.240, Finish::Leather, 20.0);
    // two benches along the sides face each other in the back
    for (n, tall) in [("side bench cushion ~", false), ("side bench back ~", true)] {
        let m = if tall { boxed(at(2.300, 0.700, 1.190), [0.026, 0.150, 0.420], 0.022) } else { boxed(at(2.300, 0.575, 0.965), [0.155, 0.034, 0.430], 0.026).with(&boxed(at(2.300, 0.590, 0.905), [0.120, 0.030, 0.390], 0.004)) };
        b.rides(n, m, Finish::Leather, 3.5, "rear wheelhouse ~");
    }
    b.stage = 6;
    casing(b, "front door casing", "front door ~", 0.724, [1.010, 1.735], [0.690, 1.285], 4.0);
    b.stage = 5;
    // the dash is a bent sheet in the body's colour, padded along its top
    let line = crate::shape::Curve::new(&[[0.870, 1.306], [0.960, 1.314], [1.000, 1.306], [1.012, 1.286], [1.010, 1.110], [1.004, 1.085], [0.980, 1.070], [0.930, 1.062]]);
    b.sheet("dash", Mesh::grid(50, 110, |s, t| {
        let [u, h] = line.at(line.len() * s);
        at(u, 0.700 * (2.0 * t - 1.0), h)
    }), Finish::Paint, 1.4, 11.0, &steel);
    let pad: Vec<Vec3> = (0..=40).map(|i| at(0.985, 0.700 * (i as f32 / 20.0 - 1.0), 1.314)).collect();
    b.rides("dash pad", Mesh::sweep(&pad, &[[-0.070, -0.004], [-0.066, 0.012], [-0.030, 0.022], [0.020, 0.022], [0.044, 0.010], [0.046, -0.012], [0.030, -0.018]].map(Vec2::from), true, false, |_| Vec3::Y, |_| 1.0), Finish::Leather, 2.0, "dash");
    // a plate with a round top for the driver, and its twin for the passenger
    let plate = |y: f32, d: f32, g: f32| Mesh::grid(40, 60, move |s, t| {
        let p = 2.0 * t - 1.0;
        let hi = 0.055 + 0.105 * (1.0 - p.abs().powf(2.6)).max(0.0).powf(0.62);
        at(1.014 + d, y + (0.150 - g) * p, 1.098 + g + (hi - 2.0 * g) * s)
    });
    b.rides("dial plate", plate(0.370, 0.004, 0.0).with(&plate(-0.460, 0.004, 0.0)), Finish::Silver, 0.8, "dash");
    let mut d = Dials::new();
    for (y, h, r, turn) in [(0.370f32, 1.202f32, 0.046f32, -1.3f32), (0.455, 1.140, 0.022, 0.3), (0.400, 1.130, 0.020, -0.5), (0.340, 1.130, 0.020, 0.6), (0.285, 1.140, 0.022, -0.2)] {
        d.add(at(1.020, y, h), Vec3::NEG_Z, r, turn);
    }
    d.fit(b, "dash");
    let mut knobs = Mesh::default();
    for (y, h) in [(0.170f32, 1.225f32), (0.115, 1.225), (0.060, 1.225), (0.005, 1.225), (-0.050, 1.225), (0.170, 1.165), (0.115, 1.165), (0.560, 1.200), (0.560, 1.140)] {
        knobs.add(&turned(at(1.012, y, h), Vec3::NEG_Z, &[[0.0, 0.006], [0.014, 0.006], [0.015, 0.013], [0.026, 0.014], [0.030, 0.010], [0.031, 0.0]], 24));
    }
    b.rides("switches", knobs, Finish::Black, 0.5, "dash");
    b.rides("wireless", boxed(at(1.016, -0.020, 1.160), [0.092, 0.026, 0.012], 0.004).with(&turned(at(1.026, 0.052, 1.160), Vec3::NEG_Z, &[[0.0, 0.010], [0.014, 0.009], [0.015, 0.0]], 20)).with(&turned(at(1.026, -0.092, 1.160), Vec3::NEG_Z, &[[0.0, 0.010], [0.014, 0.009], [0.015, 0.0]], 20)), Finish::Black, 1.0, "dash");
    b.rides("ash tray", boxed(at(1.014, -0.215, 1.180), [0.062, 0.022, 0.006], 0.008).with(&boxed(at(1.022, -0.215, 1.196), [0.030, 0.004, 0.005], 0.002)), Finish::Steel, 0.3, "dash");
    b.rides("grab bar", Mesh::tube(&path(&[at(1.020, -0.360, 1.225), at(1.062, -0.370, 1.225), at(1.062, -0.550, 1.225), at(1.020, -0.560, 1.225)], 0.01), 0.010, 14), Finish::Black, 0.6, "dash");
    b.rides("heater grille", (0..7).fold(Mesh::default(), |m, i| m.with(&boxed(at(0.893, -0.020, 0.835 + 0.022 * i as f32), [0.105, 0.0040, 0.006], 0.002))), Finish::Iron, 0.4, "heater box");
    helm(b, at(1.195, 0.370, 1.225), Vec3::new(0.0, 0.60, -0.80), 0.205, 0.0105, &[0.0, 2.0 * PI / 3.0 + 0.10, -2.0 * PI / 3.0 - 0.10].map(|a| a + PI), at(0.745, 0.370, 0.905), at(-0.090, 0.310, 0.640), Finish::Black);
    pedals(b, 0.880, 0.800, &[[0.250, 0.026], [0.370, 0.034], [0.480, 0.034]], "bulkhead");
    b.rides("levers", lever(at(1.090, 0.030, 0.780), at(1.170, 0.060, 1.090)).with(&lever(at(1.180, -0.060, 0.780), at(1.220, -0.080, 0.990))), Finish::Black, 1.6, "front floor");
    b.rides("lever boots", turned(at(1.090, 0.030, 0.775), Vec3::Y, &[[0.0, 0.085], [0.012, 0.080], [0.018, 0.060], [0.040, 0.050], [0.046, 0.040], [0.075, 0.026], [0.090, 0.012]], 40).with(&turned(at(1.180, -0.060, 0.775), Vec3::Y, &[[0.0, 0.050], [0.020, 0.038], [0.050, 0.014]], 32)), Finish::Rubber, 0.4, "front floor");
    b.stage = 6;
    belt(b, "front belt ~", HUT.within(1.828, 1.640, 0.085), at(1.560, 0.560, 1.050), HUT.within(1.828, 0.760, 0.085), "centre post ~");
    b.rides("mirror", boxed(at(1.060, 0.0, 1.735), [0.100, 0.028, 0.010], 0.009).with(&rod(at(1.045, 0.0, 1.75), at(1.030, 0.0, 1.815), 0.006)), Finish::Black, 0.4, "roof");
    let mut visors = Mesh::default();
    for s in [1.0f32, -1.0] {
        visors.add(&boxed(Vec3::ZERO, [0.190, 0.070, 0.009], 0.008).turned(Quat::from_rotation_x(-1.10)).moved(at(1.170, 0.310 * s, 1.795)));
    }
    b.rides("sun visors", visors, Finish::Lining, 0.8, "roof");
    b.rides("cargo lamp", blob(Vec3::new(0.050, 0.014, 0.030)).moved(at(2.30, 0.0, 1.865)), Finish::LampGlass, 0.1, "roof");
    b.rides("mirror clip", hoop(at(1.032, 0.0, 1.815), Vec3::Y, 0.012, 0.004, 0.004), Finish::Black, 0.05, "roof");
}

fn joints(b: &mut Bench) {
    for (x, y, reach, kn) in [
        ("screen frame", "scuttle box", 0.12, 7.0), ("screen frame", "scuttle panel", 0.03, 11.0), ("screen frame", "screen post ~", 0.09, 7.0), ("screen frame", "roof", 0.05, 6.0), ("screen frame", "screen header", 0.09, 5.0),
        ("cowl post ~", "scuttle panel", 0.09, 8.0), ("cowl post ~", "front floor", 0.09, 8.0),
        ("scuttle panel", "scuttle box", 0.12, 7.0), ("scuttle panel", "hinge post ~", 0.08, 11.0), ("scuttle panel", "bulkhead", 0.06, 7.0), ("hood side ~", "scuttle panel", 0.03, 6.0),
        ("quarter panel ~", "roof", 0.04, 7.0), ("quarter panel ~", "sill ~", 0.05, 8.0), ("quarter panel ~", "centre post ~", 0.09, 7.0), ("quarter panel ~", "tail post ~", 0.09, 7.0), ("quarter panel ~", "rear wheelhouse ~", 0.06, 7.0),
        ("tail post ~", "rear wheelhouse ~", 0.12, 8.0), ("tail sill", "front floor", 0.05, 8.0), ("tail sill", "quarter panel ~", 0.09, 7.0), ("tail sill", "tail panel", 0.09, 6.0), ("rear wheelhouse ~", "front floor", 0.06, 7.0),
        ("hood side ~", "nose panel", 0.03, 6.0), ("nose panel", "radiator support", 0.07, 6.0), ("nose panel", "grille", 0.05, 2.5), ("lamp mask", "nose panel", 0.05, 2.5), ("hood side ~", "apron ~", 0.07, 7.0),
        ("front wing ~", "hood side ~", 0.05, 7.0), ("front wing ~", "scuttle panel", 0.05, 7.0), ("battery tray", "apron right", 0.06, 6.0),
        ("apron ~", "bulkhead", 0.06, 7.0), ("radiator support", "apron ~", 0.09, 7.0), ("hood frame", "hood", 0.03, 4.0), ("cargo door frame ~", "cargo door ~", 0.035, 5.0),
    ] {
        b.weld(x, y, reach, 0.045, kn);
    }
    b.bolt("radiator support", "nose crossmember", at(-0.450, 0.330, 0.610), 12.0);
    b.bolt("apron ~", "frame horn ~", at(-0.200, 0.390, 0.630), 10.0);
    b.bolt("apron ~", "frame rail ~", at(0.500, 0.390, 0.620), 10.0);
    for d in [-0.028, 0.028] {
        b.bolt("front bumper bracket ~", "frame horn ~", at(-0.580, 0.365, 0.564 + d), 28.0);
        b.bolt("front bumper bracket ~", "front bumper", at(-0.695, 0.365, 0.574 + d), 22.0);
        b.bolt("rear bumper bracket ~", "frame rail ~", at(2.880, 0.385, 0.570 + d), 28.0);
        b.bolt("rear bumper bracket ~", "rear bumper", at(2.960, 0.385, 0.560 + d), 22.0);
    }
    for (u, h) in [(0.80, 0.62), (1.30, 0.62), (1.70, 0.62), (2.05, 0.635), (2.80, 0.63)] {
        b.bolt("front floor", "frame rail ~", at(u, 0.380, h), 80.0);
    }
    for d in [0.0, 0.05] {
        b.bolt("hood frame", "scuttle box", at(0.560 + d, 0.36, 1.245), 10.0);
    }
    b.bolt("hood frame", "radiator support", at(-0.300, 0.300, 1.110), 7.0);
    for h in [0.750, 1.150] {
        b.bolt("front door ~", "hinge post ~", at(0.930, 0.755, h), 50.0);
        b.bolt("cargo door ~", "quarter panel ~", at(2.935, 0.476, h + 0.20), 16.0);
    }
    b.bolt("front door ~", "centre post ~", at(1.800, 0.755, 1.000), 36.0);
    b.bolt("cargo door ~", "tail sill", at(2.925, 0.080, 0.680), 14.0);
    b.bolt_once("cargo door left", "cargo door right", at(2.935, 0.0, 1.150), 12.0);
    // the arm is hung on the right and latched on the left
    for y in [-0.66, -0.58] {
        b.bolt_once("spare carrier", "tail sill", at(2.940, y, 0.690), 50.0);
    }
    b.bolt_once("spare carrier", "tail sill", at(2.940, 0.540, 0.690), 40.0);
    b.bolt_once("spare carrier", "quarter panel right", at(2.960, -0.680, 1.050), 24.0);
    b.bolt("engine block", "engine crossmember", at(0.120, 0.110, 0.520), 90.0);
    b.bolt_once("transfer case", "gearbox crossmember", at(1.120, 0.0, 0.500), 80.0);
    b.bolt("radiator", "radiator support", at(-0.300, 0.320, 0.990), 6.0);
    b.bolt("radiator", "radiator support", at(-0.300, 0.320, 0.740), 6.0);
    for u in [0.05, 0.19] {
        b.bolt_once("battery", "battery tray", at(u, -0.380, 0.744), 4.0);
    }
    for y in [0.29, 0.37] {
        b.bolt_once("master cylinders", "bulkhead", at(0.690, y, 0.985), 8.0);
    }
    for y in [-0.14, 0.10] {
        b.bolt_once("heater box", "bulkhead", at(0.700, y, 0.900), 6.0);
    }
    b.bolt("fuel tank", "frame rail ~", at(2.680, 0.320, 0.550), 14.0);
    b.bolt_once("silencer left", "frame rail left", at(1.300, 0.350, 0.480), 3.0);
    b.bolt_once("silencer left", "frame rail left", at(1.650, 0.350, 0.480), 3.0);
    b.bolt_once("tail pipe left", "frame rail left", at(2.620, 0.390, 0.500), 2.0);
    b.weld("dash", "scuttle box", 0.16, 0.16, 7.0);
    b.bolt("dash", "hinge post ~", at(0.920, 0.705, 1.180), 9.0);
    b.bolt_once("steering column", "dash", at(1.010, 0.370, 1.085), 8.0);
    b.bolt_once("steering column", "bulkhead", at(0.700, 0.370, 0.890), 6.0);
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
