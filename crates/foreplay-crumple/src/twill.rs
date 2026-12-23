// SPDX-License-Identifier: MPL-2.0
//! Twill: a wedge of a people carrier from the late eighties. Nose and screen lie in one steep
//! line, the engine is under the front seats between the axles, a door slides back on the right,
//! and red and grey tape runs down its sides. Inside are velour armchairs.

use crate::kit::{Bench, Car, Drives, Finish, Piece, Trim, Tyre, at, blob, boxed, bullet, coil, ellipse, laminated, metal, rod, toughened, turned};
use crate::rig::Fix;
use crate::shape::{Curve, Mesh, ease, path, polygon, rounded};
use crate::vehicle::Matter;
use crate::works::{Hull, bead, beam, bench_seat, blade, glide, rim_of, smooth_max, steel_wheel};
use bevy_math::{Quat, Vec2, Vec3};
use std::f32::consts::{PI, TAU};

pub const CAR: Car = Car {
    name: "twill",
    trim: Trim { paint: [0.70, 0.71, 0.70], second: [0.100, 0.093, 0.083], metal: 0.25, seats: [0.215, 0.105, 0.052], carpet: [0.115, 0.066, 0.040] },
    weighs: 1400.0,
    drives: Drives { low: false, top_speed: 42.0, to_sixty: 14.5, grip: 0.84, front_drive: 0.0, redline_rpm: 5000.0, drag_area: 1.10, spring: 32_000.0 },
    make,
};

pub(crate) const AXLE: f32 = 1.120;
pub(crate) const REAR: f32 = 3.355;
pub(crate) const TRACK: f32 = 1.430;
pub(crate) const REAR_TRACK: f32 = 1.385;
pub(crate) const TYRE: Tyre = Tyre { r: 0.322, wide: 0.195, bead: 0.1780, hub: 0.309, blocks: false };

/// `x` behind the face of the bumper, `y` left of the middle, `z` above the road.
pub(crate) fn c(x: f32, y: f32, z: f32) -> Vec3 {
    at(x - AXLE, y, z)
}

pub(crate) fn r(p: Vec3) -> Vec3 {
    Vec3::new(AXLE - p.z, p.x.abs(), p.y)
}

/// One steep line from the lamps to the roof.
fn nose(y: f32, z: f32) -> f32 {
    glide(&[[0.30, 0.235], [0.50, 0.200], [0.70, 0.188], [0.84, 0.200], [0.93, 0.258], [1.03, 0.336], [1.17, 0.450], [1.40, 0.690], [1.60, 0.935], [1.72, 1.110], [1.85, 1.33]], z) + 0.105 * (y / 0.84).abs().powf(2.5)
}

fn tail(y: f32, z: f32) -> f32 {
    glide(&[[0.30, 4.165], [0.56, 4.195], [0.72, 4.222], [0.93, 4.236], [1.08, 4.212], [1.20, 4.152], [1.45, 3.985], [1.70, 3.800], [1.85, 3.680]], z) - 0.030 * (y / 0.84).powi(2)
}

fn flank(x: f32, z: f32) -> f32 {
    glide(&[[0.30, 0.806], [0.50, 0.826], [0.655, 0.834], [0.675, 0.842], [0.90, 0.843], [1.12, 0.830], [1.22, 0.812], [1.45, 0.748], [1.68, 0.682], [1.85, 0.632]], z) - 0.014 * ease(1.4, 0.3, x) - 0.012 * ease(3.0, 4.2, x)
}

fn crown(x: f32, y: f32) -> f32 {
    glide(&[[0.90, 1.690], [1.20, 1.738], [1.60, 1.768], [2.30, 1.796], [3.10, 1.802], [3.60, 1.790], [3.90, 1.752]], x) - 0.048 * (y.abs() / 0.70).powf(2.4)
}

fn body(p: Vec3) -> f32 {
    let q = r(p);
    let (f, t) = (nose(q.y, q.z) - q.x, q.x - tail(q.y, q.z));
    // where they lean, these are further from the skin than they are from true
    let k = if f > t { 1.0 - 0.32 * ease(0.86, 1.15, q.z) } else { 1.0 - 0.18 * ease(1.05, 1.30, q.z) };
    let round = smooth_max(f.max(t) * k, q.y - flank(q.x, q.z), if f > t { 0.17 } else { 0.13 });
    smooth_max(round, q.z - crown(q.x, q.y), 0.085).max(0.28 - q.z)
}

const HULL: Hull = Hull { skin: body, nose: 0.188 - AXLE, tail: 4.236 - AXLE, wide: 0.843, low: 0.352, high: 1.80 };

fn on_side(x: f32, z: f32, out: f32) -> Vec3 {
    let p = HULL.side(x - AXLE, z);
    p + HULL.out(p) * out
}

fn on_nose(y: f32, z: f32, out: f32) -> Vec3 {
    let p = HULL.end(y, z, false);
    p + HULL.out(p) * out
}

fn on_tail(y: f32, z: f32, out: f32) -> Vec3 {
    let p = HULL.end(y, z, true);
    p + HULL.out(p) * out
}

/// How far out the inside of the wall is.
fn wall(x: f32, z: f32, deep: f32) -> f32 {
    HULL.side(x - AXLE, z).x - deep
}

const GAP: f32 = 0.0026;

fn gutter(x: f32) -> f32 {
    glide(&[[0.90, 1.640], [1.10, 1.656], [1.60, 1.676], [2.40, 1.694], [3.80, 1.696]], x)
}

pub(crate) fn square(a: f32, b: f32, lo: f32, lo2: f32, hi: f32, hi2: f32, round: f32) -> f32 {
    rounded(Vec2::new(a - 0.5 * (lo + hi), b - 0.5 * (lo2 + hi2)), Vec2::new(0.5 * (hi - lo), 0.5 * (hi2 - lo2)), round)
}

pub(crate) fn poly(q: Vec2, v: &[[f32; 2]], round: f32) -> f32 {
    let mut k = [Vec2::ZERO; 24];
    for (a, b) in k.iter_mut().zip(v) {
        *a = Vec2::from(*b);
    }
    polygon(q, &k[..v.len()], round)
}

fn screen(p: Vec3) -> f32 {
    let q = r(p);
    if q.x > 1.35 || q.z < 1.0 { return 1.0; }
    poly(Vec2::new(q.y, q.z), &[[-0.668, 1.232], [0.0, 1.216], [0.668, 1.232], [0.518, 1.588], [-0.518, 1.588]], 0.040)
}

fn door(p: Vec3) -> f32 {
    let q = r(p);
    if q.y < 0.45 { return 1.0; }
    poly(Vec2::new(q.x, q.z), &[[0.478, 0.440], [0.735, 0.440], [0.758, 0.570], [0.802, 0.662], [0.880, 0.735], [1.300, 0.742], [1.390, 0.706], [1.535, 0.820], [1.556, 1.055], [1.530, 1.180], [1.590, 1.632], [1.085, 1.622], [0.550, 1.190], [0.482, 1.100]], 0.026)
}

fn door_window(p: Vec3) -> f32 {
    let q = r(p);
    if q.y < 0.45 || q.z < 1.0 { return 1.0; }
    poly(Vec2::new(q.x, q.z), &[[0.735, 1.212], [1.500, 1.222], [1.548, 1.598], [1.090, 1.582], [0.735, 1.302]], 0.018)
}

/// Two wide windows in rubber, the back one cut to follow the tail.
fn window(i: usize, p: Vec3) -> f32 {
    let q = r(p);
    if q.y < 0.45 { return 1.0; }
    let k = Vec2::new(q.x, q.z);
    if i == 0 { poly(k, &[[1.872, 1.062], [2.700, 1.062], [2.700, 1.516], [1.872, 1.516]], 0.090) } else { poly(k, &[[3.030, 1.062], [3.810, 1.062], [3.858, 1.110], [3.602, 1.516], [3.030, 1.516]], 0.088) }
}

fn sliding(p: Vec3) -> f32 {
    let q = r(p);
    square(q.x, q.z, 1.672, 0.385, 2.868, 1.668, 0.045).max(0.45 - q.y)
}

fn front_arch(p: Vec3) -> f32 {
    let q = r(p);
    if q.y < 0.40 { return 1.0; }
    (((q.x - AXLE - 0.010).abs() / 0.348).powf(3.0) + ((q.z - 0.28).max(0.0) / 0.408).powf(3.0) - 1.0) * 0.13
}

fn rear_arch(p: Vec3) -> f32 {
    let q = r(p);
    if q.y < 0.40 { return 1.0; }
    (((q.x - REAR).abs() / 0.366).powf(3.4) + ((q.z - 0.28).max(0.0) / 0.345).powf(3.4) - 1.0) * 0.11
}

fn hood(p: Vec3) -> f32 {
    let q = r(p);
    if q.x > 0.8 { return 1.0; }
    poly(Vec2::new(q.y, q.z), &[[-0.690, 0.905], [0.690, 0.905], [0.668, 1.125], [0.0, 1.118], [-0.668, 1.125]], 0.018)
}

/// Where lamps and grille stand.
fn face(p: Vec3) -> f32 {
    let q = r(p);
    if q.x > 0.42 { 1.0 } else { (0.700 - q.z).max(q.z - 0.846) }
}

fn hatch(p: Vec3) -> f32 {
    let q = r(p);
    if q.x < 3.55 { return 1.0; }
    poly(Vec2::new(q.y, q.z), &[[-0.684, 0.620], [0.684, 0.620], [0.684, 1.030], [0.712, 1.095], [0.560, 1.668], [-0.560, 1.668], [-0.712, 1.095], [-0.684, 1.030]], 0.020)
}

fn hatch_window(p: Vec3) -> f32 {
    let q = r(p);
    if q.x < 3.55 { return 1.0; }
    poly(Vec2::new(q.y, q.z), &[[-0.652, 1.180], [0.652, 1.180], [0.514, 1.622], [-0.514, 1.622]], 0.030)
}

fn tail_lamp(p: Vec3) -> f32 {
    let q = r(p);
    if q.x < 3.9 { 1.0 } else { square(q.x + 1.6 * (0.84 - q.y).max(0.0), q.z, 4.135, 0.700, 5.0, 1.022, 0.010).max(0.710 - q.y) }
}

/// Body line: level, and lifted over the front wheel.
fn line(x: f32) -> f32 {
    0.664 + 0.054 * ease(0.80, 0.90, x) * ease(1.44, 1.33, x)
}

fn press(p: Vec3) -> f32 {
    let q = r(p);
    let side = ease(0.55, 0.65, q.y) * ease(0.42, 0.46, q.x) * ease(4.20, 4.16, q.x);
    // below its line the side stands in, and each wheel has a flat lip
    let step = -0.007 * ease(line(q.x) + 0.002, line(q.x) - 0.016, q.z) * side;
    let lip = 0.008 * ease(0.034, 0.010, front_arch(p).min(rear_arch(p)).abs());
    // hatch: a shelf for the plate
    let shelf = -0.012 * ease(0.010, -0.012, if q.x < 3.9 { 1.0 } else { square(q.y, q.z, -0.300, 0.745, 0.300, 0.920, 0.02) });
    step + lip + shelf
}

/// The tape: red first, then grey.
fn tape(p: Vec3, red: bool) -> f32 {
    let q = r(p);
    let rise = 0.0065 * (q.x - 1.1);
    let z = q.z - rise;
    let slant = q.x - 0.80 * (q.z - 0.690);
    let run = |a: f32, b: f32, lo: f32, hi: f32| (slant - b).max(a - slant).max(lo - z).max(z - hi);
    let end = q.x - 4.150;
    let slats: &[[f32; 3]] = if red { &[[0.560, 0.582, 0.806], [0.592, 0.604, 0.806], [0.614, 0.640, 0.806], [0.760, 0.822, 0.812], [0.910, 0.962, 0.830], [1.030, 1.090, 0.830], [1.250, 1.330, 0.842], [1.420, 1.505, 0.846], [1.600, 1.680, 0.846]] } else { &[[0.700, 0.748, 0.812], [0.835, 0.892, 0.830], [0.975, 1.020, 0.830], [1.170, 1.235, 0.842], [1.345, 1.405, 0.846], [1.520, 1.585, 0.846]] };
    let mut d = 1.0f32;
    for s in slats {
        d = d.min(run(s[0], s[1], 0.500, s[2]).max(line(q.x) + 0.034 - q.z));
    }
    if red {
        d = d.min(run(0.900, 9.0, 0.872, 0.912).max(end));
    } else {
        d = d.min(run(0.960, 9.0, 0.923, 0.934).max(end)).min(run(0.830, 9.0, 0.852, 0.861).max(end));
        d = d.min(run(1.740, 9.0, 0.500, 0.838).max(line(q.x) + 0.034 - q.z).max(end));
        d = d.min((q.z - line(q.x) + 0.012).max(end));
    }
    d.max(0.5 - q.y)
}

pub(crate) fn mild() -> Matter { metal(1.8e8, 3.1e8, 0.78) }
pub(crate) fn hot() -> Matter { metal(2.8e8, 4.3e8, 0.52) }
pub(crate) fn plastic() -> Matter {
    Matter { density: 950.0, young: 1.5e9, poisson: 0.4, yield_curve: vec![[0.0, 2.2e7], [0.5, 3.4e7]], fail_strain: 0.8, ..metal(1.0, 1.0, 1.0) }
}

/// Painted skin, tape and glass.
fn panels(b: &mut Bench) {
    let mild = mild();
    let fold = |m: Mesh, q: f32, d: f32| m.hem(q, d, |p| p.x.abs() > 1e-4);
    let skin = HULL.half(0.012, press);
    let (top, walls) = skin.cut(|p| gutter(r(p).x) - p.y);
    let taped = |b: &mut Bench, n: &str, m: &Mesh, on: &str| {
        for (what, red, f) in [("red tape", true, Finish::Tape), ("grey tape", false, Finish::Second)] {
            b.rides(&format!("{n} {what}"), m.keep(|p| tape(p, red)).offset(0.0012), f, 0.1, on);
        }
    };
    b.stage = 4;
    b.sheet("roof", fold(top.clone(), 0.002, 0.012).both(), Finish::Paint, 0.8, 24.0, &mild);
    b.rides("headlining", top.offset(-0.034).keep(|p| 1.02 - r(p).x).both(), Finish::Lining, 4.0, "roof");
    let mut drip: Vec<Vec3> = (0..40).map(|i| { let t = i as f32 / 40.0; on_side(0.520 + 0.545 * t, 1.196 + 0.452 * t, 0.003) }).collect();
    drip.extend((0..=130).map(|i| { let x = 1.070 + 2.690 * i as f32 / 130.0; on_side(x, gutter(x), 0.003) }));
    b.rides("gutter ~", bead(&drip, 0.0070, 0.0065, false), Finish::Black, 0.8, "roof");

    b.stage = 7;
    let split = |p: Vec3| { let q = r(p); if q.z < 1.12 { q.x - 0.4545 } else { q.x - 0.4545 - 1.206 * (q.z - 1.140).max(0.0) } };
    let front = walls.keep(|p| split(p) + GAP).drop(screen).drop(face).drop(|p| hood(p) - GAP);
    b.sheet("front panel", fold(front.keep(|p| 0.77 - p.y), 0.002, 0.012).both(), Finish::Paint, 0.9, 9.5, &mild);
    b.sheet("lower front panel", fold(front.keep(|p| p.y - 0.77), 0.002, 0.012).both(), Finish::Paint, 0.9, 6.5, &mild);
    b.stage = 9;
    let lid = walls.keep(|p| hood(p) + GAP);
    b.sheet("hood", fold(lid.clone(), 0.002, 0.012).both(), Finish::Paint, 0.8, 5.0, &mild);
    b.sheet("hood frame", lid.offset(-0.016).keep(|p| (-(hood(p) + 0.055)).max(hood(p) + 0.012)).hem(0.004, 0.006, |p| p.x.abs() > 1e-4).both(), Finish::Under, 0.7, 2.6, &mild);
    b.rides("cowl louvre", front.keep(|p| (1.150 - p.y).max(p.y - 1.182).max(r(p).y - 0.655)).offset(0.0015).both(), Finish::Black, 0.8, "front panel");

    let glaze = |b: &mut Bench, n: &str, m: Mesh, on: &str, mm: f32, kg: f32, of: &Matter, a: f32| {
        let rim = rim_of(&m, 260);
        b.sheet(n, m.offset(-0.004), if mm > 5.5 { Finish::Glass } else { Finish::Pane }, mm, kg, of);
        b.rides(&format!("{n} seal"), bead(&rim, a, 0.0075, true), Finish::Rubber, 0.4, on);
    };
    glaze(b, "windscreen", walls.keep(screen).both(), "front panel", 6.0, 13.0, &laminated(), 0.011);

    b.stage = 6;
    let behind = walls.keep(|p| GAP - split(p));
    let leaf = behind.keep(|p| door(p) + GAP).drop(door_window);
    b.sheet("front door ~", fold(leaf.clone(), 0.002, 0.020), Finish::Paint, 0.8, 17.0, &mild);
    taped(b, "front door ~", &leaf, "front door ~");
    glaze(b, "front door glass ~", walls.keep(door_window), "front door ~", 4.0, 3.6, &toughened(), 0.0075);
    // the rest of the side; on the right a door is cut from it
    b.stage = 4;
    let long = behind.drop(|p| door(p) - GAP).drop(front_arch).drop(rear_arch).drop(|p| hatch(p) - GAP).drop(tail_lamp).drop(|p| window(0, p).min(window(1, p)));
    let long = long.keep(|p| r(p).x - 4.05).keep(|p| 0.45 - r(p).y);
    b.sheet("side panel left", fold(long.clone(), 0.002, 0.014), Finish::Paint, 0.8, 32.0, &mild);
    taped(b, "side panel left", &long, "side panel left");
    let rest = long.drop(|p| sliding(p) - GAP).mirrored();
    b.sheet("side panel right", fold(rest.clone(), 0.002, 0.014), Finish::Paint, 0.8, 17.0, &mild);
    taped(b, "side panel right", &rest, "side panel right");
    b.stage = 6;
    let slide = long.keep(|p| sliding(p) + GAP).mirrored();
    b.sheet("sliding door", fold(slide.clone(), 0.002, 0.018), Finish::Paint, 0.8, 20.0, &mild);
    taped(b, "sliding door", &slide, "sliding door");
    for (i, stay) in [(0, 2.300f32), (1, 3.455)] {
        let pane = walls.keep(|p| window(i, p));
        // tinted above; below, two halves that slide
        let frame = pane.keep(|p| -(window(i, p) + 0.020)).with(&pane.keep(|p| (p.y - 1.222).abs() - 0.0085)).offset(0.004);
        let post = pane.keep(|p| ((r(p).x - stay).abs() - 0.0085).max(p.y - 1.222).max(window(i, p) + 0.014)).offset(0.003);
        for (side, on) in [("left", "side panel left"), ("right", if i == 0 { "sliding door" } else { "side panel right" })] {
            let flip = |m: &Mesh| if side == "left" { m.clone() } else { m.mirrored() };
            let n = format!("side glass {} {side}", i + 1);
            glaze(b, &n, flip(&pane), on, 4.0, 5.2, &toughened(), 0.013);
            b.rides(&format!("{n} frame"), flip(&frame), Finish::Black, 0.7, on);
            b.rides(&format!("{n} divider"), flip(&post), Finish::Steel, 0.1, on);
        }
    }

    // tail: posts with the lamps let in, a sill, and the hatch
    b.stage = 5;
    let end = walls.keep(|p| 4.05 - r(p).x).drop(|p| hatch(p) - GAP).with(&walls.keep(|p| (r(p).x - 4.05).max(3.55 - r(p).x).max(r(p).y - 0.45)).drop(|p| hatch(p) - GAP));
    let end = end.drop(tail_lamp).drop(rear_arch);
    b.sheet("tail panel", fold(end.clone(), 0.002, 0.012).both(), Finish::Paint, 0.9, 9.0, &mild);
    taped(b, "tail panel ~", &end, "tail panel");
    b.stage = 9;
    let gate = walls.keep(|p| hatch(p) + GAP).drop(hatch_window);
    b.sheet("tailgate", fold(gate, 0.002, 0.020).both(), Finish::Paint, 0.8, 15.0, &mild);
    glaze(b, "rear window", walls.keep(hatch_window).both(), "tailgate", 4.0, 8.5, &toughened(), 0.012);
    let lens = walls.keep(|p| tail_lamp(p) + 0.0015);
    let band = |lo: f32, hi: f32| lens.keep(|p| (lo - p.y).max(p.y - hi));
    b.stage = 8;
    b.sheet("tail lamp ~", lens.clone().offset(0.002).hem(0.002, 0.018, |_| true), Finish::Red, 2.5, 1.0, &plastic());
    b.rides("tail turn signal ~", band(0.852, 0.928).offset(0.0035), Finish::Amber, 0.1, "tail lamp ~");
    b.rides("reversing lamp ~", band(0.778, 0.848).offset(0.0035), Finish::White, 0.1, "tail lamp ~");
    ends(b, &walls);
}

/// Lamps and grille, the big black bumpers, mirrors, wipers and handles.
fn ends(b: &mut Bench, walls: &Mesh) {
    let plastic = plastic();
    b.stage = 8;
    let strip = walls.keep(|p| face(p) + 0.001).keep(|p| r(p).x - 0.44);
    // grille: a plain bar between ribbed wings
    let mid = strip.keep(|p| r(p).y - 0.352);
    b.sheet("grille", mid.clone().offset(-0.006).hem(0.003, 0.020, |p| p.x.abs() > 1e-4).both(), Finish::Black, 2.5, 1.6, &plastic);
    let mut ribs = Mesh::default();
    for i in 0..9 {
        let z = 0.715 + 0.0145 * i as f32;
        ribs.add(&bead(&(0..=8).map(|k| on_nose(0.362 + 0.0105 * k as f32, z, 0.000)).collect::<Vec<_>>(), 0.006, 0.0032, false));
    }
    b.rides("grille ribs ~", ribs, Finish::Black, 0.3, "grille");
    b.rides("grille back ~", strip.keep(|p| (0.352 - r(p).y).max(r(p).y - 0.458)).offset(-0.018), Finish::Black, 0.3, "grille");
    // two square lamps a side in a bright frame, the outer one turning the corner
    let pair = strip.keep(|p| 0.458 - r(p).y);
    let cell = |p: Vec3, k: usize| { let q = r(p); let s = q.y + 0.8 * (q.x - 0.250).max(0.0); [square(s, q.z, 0.472, 0.714, 0.636, 0.832, 0.010), square(s, q.z, 0.652, 0.714, 0.985, 0.832, 0.010)][k] };
    b.sheet("lamp frame ~", pair.drop(|p| cell(p, 0).min(cell(p, 1))).hem(0.002, 0.014, |_| true), Finish::Steel, 2.0, 0.8, &plastic);
    for (k, n) in ["inner", "outer"].into_iter().enumerate() {
        let m = pair.keep(|p| cell(p, k));
        let flute = |p: Vec3| Vec3::Z * (0.0010 * ((p.x * 300.0).sin() * 0.5 + 0.5));
        b.rides(&format!("{n} headlamp ~"), m.clone().map(|p| p + flute(p)), Finish::LampGlass, 0.6, "lamp frame ~");
        let mid = if k == 0 { on_nose(0.554, 0.773, -0.03) } else { on_nose(0.725, 0.773, -0.03) };
        b.rides(&format!("{n} lamp reflector ~"), m.map(|p| { let d = (1.0 - ((p - mid) * Vec3::new(1.0 / 0.085, 1.0 / 0.062, 0.0)).length()).clamp(0.0, 1.0); p - Vec3::Z * (0.012 + 0.045 * d.sqrt()) }), Finish::Mirror, 0.3, "lamp frame ~");
        b.rides(&format!("{n} lamp bulb ~"), blob(Vec3::new(0.009, 0.009, 0.012)).moved(mid + Vec3::Z * 0.008), Finish::Chrome, 0.05, "lamp frame ~");
    }
    let plan = |v: &[[f32; 2]]| v.iter().map(|p| [p[0] - AXLE, p[1]]).collect::<Vec<_>>();
    let nose = plan(&[[0.000, 0.0], [0.004, 0.25], [0.018, 0.48], [0.050, 0.66], [0.112, 0.785], [0.210, 0.842], [0.330, 0.852], [0.446, 0.852]]);
    let prof = [[-0.110, 0.690], [-0.050, 0.692], [-0.026, 0.686], [-0.020, 0.668], [-0.020, 0.640], [-0.006, 0.628], [0.000, 0.612], [0.000, 0.560], [0.000, 0.470], [-0.004, 0.445], [-0.018, 0.432], [-0.022, 0.400], [-0.036, 0.372], [-0.075, 0.364]];
    let skin = blade(&nose, &prof, 1.0);
    b.sheet("front bumper cover", skin.both().hem(0.002, 0.006, |_| true), Finish::Black, 3.0, 8.5, &plastic);
    b.rides("bumper slot", blade(&nose, &[[0.0012, 0.520], [0.0012, 0.578]], 1.0).keep(|p| p.x - 0.500).both(), Finish::Rubber, 0.2, "front bumper cover");
    b.rides("bumper slot bars", (0..3).fold(Mesh::default(), |m, i| m.with(&blade(&nose, &[[0.001, 0.531 + 0.016 * i as f32], [0.006, 0.534 + 0.016 * i as f32], [0.001, 0.538 + 0.016 * i as f32]], 1.0).keep(|p| p.x - 0.498))).both(), Finish::Black, 0.3, "front bumper cover");
    b.rides("turn signal ~", blade(&nose, &[[0.0005, 0.558], [0.008, 0.562], [0.009, 0.585], [0.008, 0.608], [0.0005, 0.612]], 1.0).keep(|p| 0.545 - p.x).keep(|p| AXLE - p.z - 0.175), Finish::Amber, 0.3, "front bumper cover");
    b.rides("front plate", boxed(c(-0.004, 0.0, 0.458), [0.152, 0.070, 0.0015], 0.001), Finish::White, 0.2, "front bumper cover");
    b.rides("chin skirt ~", Mesh::grid(20, 6, |s, t| c(0.450 + 0.290 * s, 0.826 - 0.02 * t, 0.392 - 0.040 * t)), Finish::Black, 0.4, "lower front panel");
    let bar = metal(2.6e8, 4.2e8, 0.5);
    b.sheet("front bumper bar", beam(&[c(0.165, -0.700, 0.545), c(0.105, -0.35, 0.545), c(0.090, 0.0, 0.545), c(0.105, 0.35, 0.545), c(0.165, 0.700, 0.545)], 0.028, 0.050), Finish::Under, 2.0, 8.5, &bar);
    let tail = plan(&[[4.330, 0.0], [4.328, 0.40], [4.318, 0.66], [4.290, 0.780], [4.215, 0.836], [4.100, 0.848], [3.985, 0.848]]);
    let prof = [[-0.090, 0.518], [-0.018, 0.520], [-0.004, 0.510], [0.0, 0.495], [0.0, 0.450], [-0.002, 0.425], [-0.012, 0.404], [-0.036, 0.394], [-0.080, 0.390]];
    b.sheet("rear bumper cover", blade(&tail, &prof, -1.0).flipped().both().hem(0.002, 0.006, |_| true), Finish::Black, 3.0, 6.5, &plastic);
    b.sheet("rear bumper bar", beam(&[c(4.255, -0.66, 0.455), c(4.275, 0.0, 0.455), c(4.255, 0.66, 0.455)], 0.026, 0.044), Finish::Under, 2.0, 7.5, &bar);
    b.stage = 9;
    b.rides("tailgate bar", bead(&(0..=30).map(|i| on_tail(0.385 * (i as f32 / 15.0 - 1.0).abs(), 0.957, 0.010) * Vec3::new((i as f32 / 15.0 - 1.0).signum(), 1.0, 1.0)).collect::<Vec<_>>(), 0.016, 0.024, false), Finish::Black, 0.7, "tailgate");
    b.rides("rear plate", boxed(on_tail(0.0, 0.838, 0.0) + Vec3::Z * 0.004, [0.152, 0.076, 0.001], 0.001), Finish::White, 0.2, "tailgate");
    let a = on_tail(0.0, 1.150, 0.014);
    b.rides("rear wiper", turned(a, -Vec3::Z, &[[-0.012, 0.018], [0.012, 0.016], [0.018, 0.0]], 24).with(&bead(&(0..=12).map(|i| { let t = i as f32 / 12.0; on_tail(0.02 + 0.40 * t, 1.155 + 0.085 * t, 0.014) }).collect::<Vec<_>>(), 0.005, 0.006, false)), Finish::Black, 0.5, "tailgate");

    let pull = |x: f32, z: f32| {
        let m = on_side(x, z, 0.0);
        let q = Quat::from_rotation_arc(Vec3::X, HULL.out(m));
        (boxed(Vec3::ZERO, [0.0060, 0.0215, 0.080], 0.005).turned(q).moved(m), boxed(Vec3::new(0.007, 0.002, 0.0), [0.0040, 0.0125, 0.070], 0.0035).turned(q).moved(m))
    };
    let (base, flap) = pull(1.420, 1.066);
    b.rides("door handle ~", flap, Finish::Chrome, 0.3, "front door ~");
    b.rides("door handle cup ~", base, Finish::Black, 0.2, "front door ~");
    let (base, flap) = pull(1.810, 0.990);
    b.rides("sliding door handle", flap.with(&base).mirrored(), Finish::Chrome, 0.5, "sliding door");
    b.rides("sliding door track", bead(&(0..=40).map(|i| on_side(2.885 + 1.17 * i as f32 / 40.0, 0.982, 0.001)).collect::<Vec<_>>(), 0.0045, 0.010, false).mirrored(), Finish::Black, 0.6, "side panel right");
    b.rides("fuel flap", Mesh::grid(20, 20, |s, t| on_side(3.92 + 0.13 * s, 0.70 + 0.13 * t, 0.0024)).hem(0.0015, 0.003, |_| true).flipped(), Finish::Second, 0.3, "side panel left");
    let m = c(0.690, 0.965, 1.262);
    let head = Mesh::grid(26, 40, |s, t| {
        let (y, x) = (t * TAU).sin_cos();
        let e = (x.abs().powi(5) + y.abs().powi(5)).powf(-0.2);
        let k = (1.0 - (1.0 - s).powi(3)).sqrt();
        m + Vec3::new(0.098 * x * e * k, 0.066 * y * e * k, 0.075 * (1.0 - s).sqrt())
    });
    b.rides("door mirror ~", head.with(&Mesh::sweep(&path(&[c(0.700, 0.800, 1.235), c(0.690, 0.850, 1.235), c(0.665, 0.900, 1.240)], 0.01), &ellipse(0.030, 0.024, 16), true, false, |_| Vec3::Y, |_| 1.0)), Finish::Black, 1.2, "front door ~");
    b.rides("mirror glass ~", boxed(m - Vec3::Z * 0.0005, [0.088, 0.057, 0.001], 0.0008), Finish::Mirror, 0.2, "front door ~");
    let mut w = Mesh::default();
    for s in [0.42f32, -0.22] {
        let on = |y: f32, z: f32, o: f32| { let p = on_nose(y.abs(), z, o); Vec3::new(y, p.y, p.z) };
        let (a, k) = (on(s, 1.166, 0.010), on(s - 0.26, 1.236, 0.022));
        w.add(&turned(a - Vec3::Y * 0.012, Vec3::new(0.0, 0.8, 0.6), &[[0.0, 0.014], [0.022, 0.012], [0.030, 0.0]], 20)).add(&Mesh::tube(&path(&[a + Vec3::Y * 0.010, a.lerp(k, 0.5) + Vec3::Y * 0.012, k], 0.01), 0.0050, 8));
        w.add(&Mesh::tube(&(0..=16).map(|i| { let t = i as f32 / 16.0; on(s - 0.03 - 0.47 * t, 1.212 + 0.036 * t, 0.013) }).collect::<Vec<_>>(), 0.0055, 6));
    }
    b.rides("wipers", w, Finish::Black, 1.0, "front panel");
    let foot = on_side(0.930, 1.560, 0.004);
    b.rides("aerial", rod(foot, foot + Vec3::new(0.0, 0.190, -0.760), 0.0018).with(&blob(Vec3::splat(0.008)).moved(foot)), Finish::Steel, 0.1, "front panel");
    for (n, x, z, y) in [("front mud flap ~", 1.500f32, 0.300f32, 0.715f32), ("rear mud flap ~", 3.752, 0.300, 0.690)] {
        b.rides(n, Mesh::grid(10, 10, |s, t| c(x + 0.03 * s, y + 0.090 * (t * 2.0 - 1.0), z + 0.110 - 0.200 * s)).thick(0.004), Finish::Rubber, 0.4, "side panel ~");
    }
}

pub(crate) fn post(k: &[[f32; 3]], w: f32, d: f32) -> Mesh {
    let l: Vec<Vec3> = k.iter().map(|p| c(p[0], p[1], p[2])).collect();
    Mesh::sweep(&path(&l, 0.025), &[[-w, -d], [w, -d], [w, d], [-w, d]].map(Vec2::from), true, false, |_| Vec3::Z, |_| 1.0)
}

/// Rails, floors, and the hoops that hold up the roof.
fn shell(b: &mut Bench) {
    let (mild, hot) = (mild(), hot());
    b.stage = 0;
    b.sheet("frame rail ~", beam(&[c(0.200, 0.410, 0.500), c(0.60, 0.410, 0.500), c(1.12, 0.410, 0.490), c(1.60, 0.430, 0.445), c(2.70, 0.450, 0.440), c(3.05, 0.450, 0.500), c(3.36, 0.450, 0.565), c(3.70, 0.450, 0.530), c(4.160, 0.450, 0.490)], 0.034, 0.046), Finish::Under, 1.9, 28.0, &hot);
    for (n, x, z, kg) in [("nose crossmember", 0.260f32, 0.500f32, 5.0f32), ("front suspension crossmember", 1.120, 0.400, 13.0), ("gearbox crossmember", 2.000, 0.420, 5.5), ("middle crossmember", 2.560, 0.450, 5.0), ("axle crossmember", 3.020, 0.520, 5.0), ("tail crossmember", 4.130, 0.490, 5.5)] {
        let wide = if (1.9..2.7).contains(&x) { 0.770 } else { 0.430 };
        let dip = if x > 1.0 && x < 1.3 { 0.115 } else { 0.0 };
        b.sheet(n, beam(&[c(x, -wide, z), c(x, -0.24, z - dip), c(x, 0.0, z - dip), c(x, 0.24, z - dip), c(x, wide, z)], 0.034, 0.034), Finish::Under, if dip > 0.0 { 3.0 } else { 1.7 }, kg, &hot);
    }
    b.sheet("rocker ~", beam(&[c(1.545, 0.775, 0.420), c(2.2, 0.780, 0.420), c(2.985, 0.775, 0.420)], 0.030, 0.055), Finish::Under, 1.4, 9.5, &hot);
    b.sheet("front bumper arm ~", beam(&[c(0.110, 0.410, 0.530), c(0.290, 0.410, 0.505)], 0.026, 0.036), Finish::Under, 1.8, 1.4, &hot);
    b.sheet("rear bumper arm ~", beam(&[c(4.120, 0.450, 0.485), c(4.265, 0.450, 0.460)], 0.024, 0.032), Finish::Under, 1.8, 1.2, &hot);
    b.stage = 3;
    b.sheet("cab floor", Mesh::grid(40, 70, |s, t| {
        let y = -0.770 + 1.540 * t;
        let from = 0.245 + 0.100 * (y / 0.84).abs().powf(2.5) + 0.03 * ease(0.6, 0.77, y.abs());
        let x = from + (0.815 - from) * s;
        c(x, y, 0.552 + 0.120 * ease(from + 0.13, from, x) + 0.004 * ((x * 60.0).sin() * 3.0).clamp(-1.0, 1.0) * ease(0.3, 0.4, s))
    }), Finish::Under, 0.9, 9.0, &mild);
    b.sheet("front bulkhead", Mesh::grid(26, 66, |s, t| {
        let (y, z) = (-0.740 + 1.480 * t, 0.670 + 0.480 * s);
        c(nose(y, z) + 0.055 + 0.02 * ease(0.6, 0.74, y.abs()) + 0.005 * ((y * 30.0).sin() * 3.0).clamp(-1.0, 1.0) * ease(0.0, 0.1, s) * ease(1.0, 0.9, s), y, z)
    }), Finish::Under, 0.9, 7.0, &mild);
    // seats stand on a box over the wheels, with the engine under its middle
    let hump = |x: f32, y: f32| 0.115 * ease(0.185, 0.150, y.abs()) * ease(0.80, 0.90, x) * ease(1.80, 1.70, x);
    b.sheet("seat box", Mesh::grid(66, 86, |s, t| {
        let k = Curve::new(&[[0.812, 0.550], [0.815, 0.640], [0.824, 0.700], [0.860, 0.720], [1.20, 0.722], [1.600, 0.722], [1.690, 0.715], [1.715, 0.690], [1.720, 0.630], [1.725, 0.560]]);
        let [x, z] = k.at(k.len() * s);
        let y = -0.775 + 1.550 * t;
        c(x, y, z + hump(x, y) * ease(0.56, 0.70, z))
    }), Finish::Under, 1.0, 17.0, &mild);
    for (n, x, y, half, top, kg) in [("front wheel tub ~", AXLE + 0.010, 0.530f32, 0.362f32, 0.700f32, 4.5f32), ("rear wheel tub ~", REAR, 0.505, 0.380, 0.690, 5.0)] {
        b.sheet(n, Mesh::grid(56, 28, |s, t| {
            let w = s * PI;
            let (k, n) = (w.cos(), w.sin().max(0.0));
            let x = x - half * k.signum() * k.abs().powf(0.55);
            let z = 0.385 + (top - 0.385) * n.powf(0.45);
            let out = wall(x, z.max(0.45), 0.012);
            if t < 0.6 { c(x, out + (y - out) * t / 0.6, z) } else { c(x, y, z - (z - 0.385) * (t - 0.6) / 0.4 * 0.9) }
        }), Finish::Under, 0.9, kg, &mild);
    }
    b.sheet("load floor", Mesh::grid(116, 100, |s, t| {
        let (x, y) = (1.705 + 2.430 * s, -0.775 + 1.550 * t);
        c(x, y * (1.0 - 0.03 * s), 0.560 + 0.060 * ease(2.95, 3.12, x) + 0.0045 * (((y / 0.110).fract().abs() - 0.5).abs() * 8.0 - 2.0).clamp(-1.0, 1.0) * ease(0.76, 0.73, y.abs()))
    }), Finish::Under, 0.9, 34.0, &mild);
    let lean = |k: &[[f32; 2]], deep: f32| k.iter().map(|p| [p[0], wall(p[0], p[1], deep), p[1]]).collect::<Vec<_>>();
    b.sheet("hinge post ~", post(&lean(&[[0.500, 0.440], [0.505, 0.80], [0.510, 1.05], [0.560, 1.170]], 0.060), 0.024, 0.026), Finish::Under, 1.4, 5.0, &hot);
    b.sheet("screen pillar ~", post(&lean(&[[0.545, 1.130], [0.690, 1.290], [0.880, 1.450], [1.080, 1.625]], 0.040), 0.018, 0.018), Finish::Under, 1.4, 3.4, &hot);
    b.sheet("lock post ~", post(&lean(&[[1.625, 0.430], [1.625, 0.85], [1.615, 1.20], [1.650, 1.655]], 0.042), 0.024, 0.026), Finish::Under, 1.3, 5.6, &hot);
    b.sheet("middle post ~", post(&lean(&[[2.895, 0.430], [2.895, 0.85], [2.890, 1.25], [2.890, 1.670]], 0.032), 0.022, 0.028), Finish::Under, 1.2, 5.2, &hot);
    b.sheet("tail post ~", post(&lean(&[[4.060, 0.520], [4.075, 0.90], [4.030, 1.180], [3.870, 1.420], [3.720, 1.655]], 0.055), 0.026, 0.026), Finish::Under, 1.1, 4.8, &hot);
    b.sheet("waist rail ~", post(&lean(&[[1.64, 0.925], [2.3, 0.925], [3.1, 0.925], [4.04, 0.925]], 0.020), 0.011, 0.020), Finish::Under, 0.9, 4.0, &hot);
    b.sheet("roof rail ~", beam(&lean(&[[1.050, 1.625], [1.6, 1.655], [2.3, 1.672], [3.1, 1.676], [3.720, 1.670]], 0.034).into_iter().map(|p| c(p[0], p[1], p[2])).collect::<Vec<_>>(), 0.018, 0.021), Finish::Under, 1.1, 6.0, &hot);
    let bow = |x: f32, w: f32| Mesh::grid(6, 56, move |s, t| {
        let y = 0.610 * (t * 2.0 - 1.0);
        let x = x + w * (s * 2.0 - 1.0) + 0.06 * (y / 0.6).powi(2) * if x < 1.4 { 1.0 } else { 0.0 };
        let (mut a, mut e) = (1.3, 2.0);
        for _ in 0..22 {
            let m = (a + e) * 0.5;
            if body(c(x, y, m)) < 0.0 { a = m } else { e = m }
        }
        c(x, y, a - 0.010 - 0.014 * (s * PI).sin())
    });
    for (n, x, w) in [("screen header", 1.105f32, 0.035f32), ("roof bow 1", 1.660, 0.026), ("roof bow 2", 2.280, 0.026), ("roof bow 3", 2.900, 0.026), ("tail header", 3.690, 0.034)] {
        b.sheet(n, bow(x, w), Finish::Under, 0.9, 2.0, &mild);
    }
    b.sheet("screen shelf", Mesh::grid(8, 70, |s, t| {
        let y = 0.700 * (t * 2.0 - 1.0);
        c(nose(y, 1.150) + 0.006 + 0.160 * s + 0.02 * ease(0.60, 0.70, y.abs()), y, 1.150 - 0.012 * s)
    }), Finish::Under, 1.0, 4.0, &mild);
}

/// Four cylinders in a row lying over to one side, and everything that carries and drives it.
pub(crate) fn works(b: &mut Bench) {
    b.stage = 2;
    // the crank runs down the middle, the cylinders lean toward the left
    let o = |x: f32| c(1.230 + x, 0.030, 0.345);
    let lean = Quat::from_rotation_z(-0.62);
    let e = |x: f32, y: f32, z: f32| o(x) + lean * Vec3::new(y, z, 0.0);
    let block = |x: f32, y: f32, z: f32, half: [f32; 3], q: f32| boxed(Vec3::ZERO, half, q).turned(lean).moved(e(x, y, z));
    b.lump("engine block", block(0.230, 0.0, 0.080, [0.085, 0.150, 0.225], 0.02).with(&boxed(o(0.230) - Vec3::Y * 0.095, [0.115, 0.055, 0.210], 0.03)), Finish::Iron, 112.0, "engine");
    b.lump("cylinder head", block(0.230, 0.0, 0.265, [0.080, 0.042, 0.225], 0.010), Finish::Alloy, 14.0, "engine");
    b.lump("rocker cover", block(0.230, 0.0, 0.322, [0.062, 0.030, 0.215], 0.020).with(&turned(e(0.120, 0.0, 0.345), lean * Vec3::Y, &[[0.0, 0.020], [0.014, 0.022], [0.018, 0.0]], 24)), Finish::Black, 2.0, "engine");
    let mut inlet = Mesh::default();
    let mut ex = Mesh::default();
    for i in 0..4 {
        let x = 0.080 + 0.100 * i as f32;
        inlet.add(&Mesh::tube(&path(&[e(x, -0.080, 0.265), e(x, -0.160, 0.285), e(x + (0.230 - x) * 0.25, -0.225, 0.245)], 0.01), 0.019, 14));
        ex.add(&Mesh::tube(&path(&[e(x, 0.080, 0.250), e(x, 0.125, 0.225), e(x, 0.135, 0.170)], 0.01), 0.019, 14));
    }
    inlet.add(&Mesh::sweep(&[e(0.060, -0.250, 0.235), e(0.400, -0.250, 0.235)], &ellipse(0.044, 0.044, 24), true, false, |_| Vec3::Y, |_| 1.0));
    ex.add(&Mesh::sweep(&path(&[e(0.060, 0.137, 0.160), e(0.320, 0.137, 0.150), e(0.450, 0.120, 0.050)], 0.01), &ellipse(0.028, 0.028, 18), true, false, |_| Vec3::X, bullet));
    b.lump("inlet manifold", inlet, Finish::Alloy, 6.0, "engine");
    b.lump("exhaust manifold", ex, Finish::Iron, 7.0, "engine");
    let mut fan = turned(o(-0.045), Vec3::Z, &[[0.0, 0.070], [0.020, 0.072], [0.022, 0.030], [0.040, 0.030], [0.042, 0.0]], 36);
    for i in 0..7 {
        fan.add(&Mesh::grid(8, 6, |a, t| Vec3::new((t - 0.5) * 0.075, 0.040 + 0.115 * a, (t - 0.5) * 0.034)).thick(0.0025).turned(Quat::from_rotation_z(i as f32 * TAU / 7.0)).moved(o(-0.075) + Vec3::Y * 0.02));
    }
    b.inner("fan", fan, Finish::Black, 2.0, "engine");
    b.lump("alternator", turned(c(1.225, -0.200, 0.385), -Vec3::Z, &[[0.0, 0.0], [0.0, 0.034], [0.022, 0.034], [0.026, 0.064], [0.125, 0.064], [0.140, 0.040], [0.140, 0.0]], 32), Finish::Alloy, 6.0, "engine");
    b.lump("air box", boxed(c(1.590, -0.255, 0.520), [0.085, 0.070, 0.110], 0.02).with(&Mesh::tube(&path(&[c(1.50, -0.20, 0.55), e(0.300, -0.250, 0.330), e(0.240, -0.250, 0.270)], 0.01), 0.030, 16)), Finish::Black, 3.0, "engine");
    b.lump("gearbox", turned(c(1.690, 0.030, 0.345), -Vec3::Z, &[[0.0, 0.0], [0.0, 0.165], [0.100, 0.150], [0.170, 0.095], [0.440, 0.075], [0.560, 0.055], [0.600, 0.048], [0.600, 0.0]], 36), Finish::Alloy, 58.0, "engine");
    let hub = c(REAR, 0.0, TYRE.hub);
    b.inner("prop shaft", rod(c(2.280, 0.030, 0.345), hub + Vec3::new(0.0, 0.010, 0.150), 0.032), Finish::Under, 7.0, "rear axle");

    b.stage = 1;
    // front: a wishbone above and below, sprung by long bars; rear: a live axle on four links and coils
    let f = c(AXLE, 0.0, TYRE.hub);
    let end = f + Vec3::X * (TRACK * 0.5 - 0.090);
    let wish = |z: f32, out: f32, half: f32| {
        let tip = c(AXLE, out, z - 0.010);
        [-half, half].iter().fold(Mesh::default(), |m, d| m.with(&Mesh::sweep(&path(&[c(AXLE + d, 0.445, z), c(AXLE + d * 0.6, 0.515, z), tip], 0.01), &ellipse(0.020, 0.012, 14), true, false, |_| Vec3::Y, |_| 1.0)))
    };
    b.lump("lower wishbone ~", wish(0.260, 0.618, 0.115), Finish::Black, 6.0, "front ~ corner");
    b.inner("upper wishbone ~", wish(0.465, 0.590, 0.090), Finish::Black, 3.5, "front ~ corner");
    b.inner("steering knuckle ~", rod(end + Vec3::new(-0.020, -0.060, 0.0), end + Vec3::new(-0.045, 0.150, 0.0), 0.018).with(&rod(end - Vec3::X * 0.040, end + Vec3::X * 0.080, 0.030)), Finish::Iron, 7.0, "front ~ corner");
    b.inner("front brake ~", turned(end + Vec3::X * 0.012, Vec3::X, &[[0.0, 0.05], [0.0, 0.128], [0.010, 0.128], [0.010, 0.120], [0.014, 0.120], [0.014, 0.128], [0.022, 0.128], [0.022, 0.070], [0.055, 0.066], [0.055, 0.0]], 64).with(&boxed(end + Vec3::new(0.022, 0.035, -0.108), [0.040, 0.062, 0.030], 0.010)), Finish::Iron, 10.0, "front ~ corner");
    b.inner("front damper ~", rod(c(1.135, 0.560, 0.270), c(1.150, 0.500, 0.440), 0.026).with(&rod(c(1.150, 0.500, 0.440), c(1.155, 0.480, 0.600), 0.011)), Finish::Black, 2.0, "front ~ corner");
    b.lump("torsion bar ~", rod(c(1.240, 0.470, 0.275), c(2.000, 0.480, 0.330), 0.013), Finish::Iron, 5.0, "torsion bar ~");
    b.lump("steering rack", rod(c(0.960, -0.330, 0.320), c(0.960, 0.330, 0.320), 0.026).with(&rod(c(0.960, -0.600, 0.300), c(0.960, 0.600, 0.300), 0.010)), Finish::Black, 9.0, "steering rack");
    let case = blob(Vec3::new(0.125, 0.115, 0.105)).moved(hub).with(&turned(hub + Vec3::Z * 0.070, Vec3::Z, &[[0.0, 0.080], [0.06, 0.055], [0.085, 0.045], [0.090, 0.0]], 28));
    b.lump("rear axle", rod(hub - Vec3::X * 0.600, hub + Vec3::X * 0.600, 0.034).with(&case), Finish::Black, 58.0, "rear axle");
    b.inner("rear brake ~", turned(hub + Vec3::X * (REAR_TRACK * 0.5 - 0.090), Vec3::X, &[[0.0, 0.0], [0.0, 0.126], [0.010, 0.130], [0.070, 0.126], [0.075, 0.110], [0.078, 0.0]], 60), Finish::Iron, 10.0, "rear axle");
    b.inner("rear spring ~", coil(hub + Vec3::new(0.440, 0.040, 0.0), c(REAR, 0.445, 0.530), 0.055, 0.0065, 5.5), Finish::Black, 3.5, "rear axle");
    b.lump("trailing link ~", rod(c(2.780, 0.500, 0.350), c(3.330, 0.520, 0.265), 0.019).with(&rod(c(2.860, 0.330, 0.470), c(3.330, 0.300, 0.390), 0.015)), Finish::Black, 5.0, "rear axle");
    b.inner("rear damper ~", rod(c(3.440, 0.480, 0.270), c(3.470, 0.420, 0.430), 0.024).with(&rod(c(3.470, 0.420, 0.430), c(3.490, 0.390, 0.580), 0.010)), Finish::Black, 1.8, "rear axle");

    b.stage = 2;
    // the radiator lies back under the feet, well ahead of the engine
    let mut core = boxed(Vec3::ZERO, [0.270, 0.185, 0.018], 0.006);
    for i in 0..46 {
        core.add(&boxed(Vec3::new(0.0, -0.180 + 0.008 * i as f32, 0.0), [0.268, 0.0008, 0.024], 0.0004));
    }
    for s in [-1.0f32, 1.0] {
        core.add(&boxed(Vec3::new(0.0, 0.200 * s, 0.0), [0.275, 0.020, 0.030], 0.012));
    }
    let q = Quat::from_rotation_x(-0.55);
    b.caged("radiator", core.turned(q).moved(c(0.660, 0.0, 0.335)), boxed(Vec3::ZERO, [0.300, 0.200, 0.022], 0.016).turned(q).moved(c(0.660, 0.0, 0.335)), Finish::Black, 1.2, 12.0, &metal(1.0e8, 2.0e8, 0.4));
    b.rides("radiator hoses", Mesh::tube(&path(&[c(0.780, 0.180, 0.470), c(0.950, 0.150, 0.500), c(1.150, 0.110, 0.500)], 0.02), 0.019, 14).with(&Mesh::tube(&path(&[c(0.600, -0.200, 0.200), c(0.850, -0.180, 0.215), c(1.180, -0.090, 0.310)], 0.02), 0.019, 14)), Finish::Rubber, 1.5, "radiator");
    b.lump("battery", boxed(c(1.930, 0.625, 0.475), [0.085, 0.080, 0.115], 0.006), Finish::Black, 15.0, "battery");
    b.lump("fuel tank", boxed(c(2.560, -0.140, 0.395), [0.250, 0.090, 0.330], 0.04), Finish::Black, 56.0, "fuel tank");
    b.lump("silencer", Mesh::sweep(&path(&[c(2.250, 0.300, 0.360), c(2.700, 0.300, 0.360)], 0.02), &ellipse(0.085, 0.060, 28), true, false, |_| Vec3::Y, |t| if (0.03..0.97).contains(&t) { 1.0 } else { 0.5 }).with(&Mesh::tube(&path(&[e(0.450, 0.110, 0.040), c(1.90, 0.230, 0.330), c(2.26, 0.300, 0.360)], 0.02), 0.023, 16)).with(&Mesh::tube(&path(&[c(2.69, 0.300, 0.360), c(3.05, 0.310, 0.400), c(3.36, 0.320, 0.455), c(3.70, 0.330, 0.390), c(4.20, 0.420, 0.350)], 0.02), 0.021, 16)), Finish::Steel, 16.0, "exhaust");
}

/// The wheels it stands on, and the spare under its tail.
fn wheels(b: &mut Bench) {
    let tyre = TYRE.mesh();
    let (rim, _) = steel_wheel(0.1780, 0.078, 8, [0.0270, 0.0120], 5);
    b.lump("spare wheel", tyre.clone().with(&rim).turned(Quat::from_rotation_z(-PI * 0.5)).moved(c(3.830, 0.0, 0.420)), Finish::Tyre, 17.0, "spare wheel");
    let trim = Mesh::lathe(&[[0.0840, 0.1925], [0.0870, 0.1935], [0.0885, 0.1900], [0.0850, 0.1830], [0.0760, 0.1740], [0.0600, 0.1665], [0.0480, 0.1625], [0.0460, 0.1600], [0.0440, 0.1615]].map(Vec2::from), 110);
    let cap = Mesh::lathe(&[[0.014, 0.0370], [0.050, 0.0355], [0.060, 0.0310], [0.064, 0.0200], [0.065, 0.0]].map(Vec2::from), 44);
    b.stage = 9;
    for (axle, x, t) in [("front", AXLE, TRACK), ("rear", REAR, REAR_TRACK)] {
        let (to, group) = (c(x, t * 0.5, TYRE.hub), if axle == "front" { "front ~ corner" } else { "rear axle" });
        b.lump(&format!("{axle} tyre ~"), tyre.clone().moved(to), Finish::Tyre, 9.0, group);
        b.inner(&format!("{axle} wheel ~"), rim.clone().moved(to), Finish::Silver, 7.5, group);
        b.inner(&format!("{axle} wheel trim ring ~"), trim.clone().moved(to), Finish::Chrome, 0.6, group);
        b.inner(&format!("{axle} hub cap ~"), cap.clone().moved(to), Finish::Black, 0.2, group);
    }
}

/// A velour armchair: the padding, and the frame, runners and arms that carry it.
/// `x` is the middle of its seat, `h` the seat's top.
pub(crate) fn armchair(x: f32, y: f32, h: f32, floor: f32, arms: [bool; 2]) -> (Mesh, Mesh) {
    let spine = Curve::new(&[[-0.235, -0.120], [-0.262, -0.060], [-0.245, -0.008], [-0.140, 0.008], [0.060, -0.012], [0.185, -0.022], [0.232, 0.030], [0.268, 0.160], [0.319, 0.340], [0.362, 0.500], [0.388, 0.560], [0.415, 0.552], [0.420, 0.500]]);
    let pad = Mesh::grid(130, 56, |s, t| {
        let q = t * 2.0 - 1.0;
        let k = spine.len() * s;
        let [u, z] = spine.at(k);
        let ([u0, z0], [u1, z1]) = (spine.at((k - 0.004).max(0.0)), spine.at((k + 0.004).min(spine.len())));
        let d = Vec2::new(u1 - u0, z1 - z0).normalize_or_zero();
        let wide = 0.252 - 0.028 * ease(0.62, 0.90, s) - 0.030 * ease(0.84, 0.91, s);
        let bolster = 0.042 * ease(0.56, 0.84, q.abs()) * ease(0.96, 0.84, s) * ease(0.05, 0.14, s);
        // stitched across at the knee, the hips and the shoulders, with two buttons
        let seam = [0.24f32, 0.62, 0.74].iter().map(|k| ease(0.012, 0.0, (s - k).abs())).sum::<f32>() * 0.007 * ease(0.60, 0.54, q.abs());
        let rib = 0.006 * ease(0.020, 0.0, (q.abs() - 0.57).abs());
        let button = 0.010 * (-((s - 0.68) / 0.010).powi(2) - ((q.abs() - 0.26) / 0.05).powi(2)).exp();
        let edge = (0.090 - 0.066 * ease(0.70, 0.82, s)) * (1.0 - (1.0 - q.abs().powf(6.0)).max(0.0).powf(0.5));
        let p = Vec2::new(u, z) + Vec2::new(-d.y, d.x) * (bolster - seam - rib - button - edge);
        c(x + p.x, y + wide * q, h + p.y)
    });
    let under = Mesh::grid(20, 20, |s, t| c(x - 0.225 + 0.46 * s, y + 0.220 * (t * 2.0 - 1.0), h - 0.115 - 0.02 * (s * PI).sin()));
    let back = Mesh::grid(20, 16, |s, t| { let q = t * 2.0 - 1.0; c(x + 0.255 + 0.170 * s - 0.060 * q.powi(4), y + (0.222 - 0.045 * ease(0.62, 1.0, s)) * q, h - 0.070 + (0.590 - 0.050 * q.powi(6)) * s) });
    let head = boxed(Vec3::ZERO, [0.128, 0.088, 0.048], 0.046).turned(Quat::from_rotation_x(-0.14)).moved(c(x + 0.418, y, h + 0.690));
    let mut soft = pad.with(&under).with(&back).with(&head);
    let mut hard = Mesh::default();
    for s in [-1.0f32, 1.0] {
        hard.add(&rod(c(x + 0.392, y + 0.050 * s, h + 0.540), c(x + 0.412, y + 0.050 * s, h + 0.640), 0.006));
        hard.add(&boxed(c(x, y + 0.170 * s, 0.5 * (floor + h - 0.125)), [0.012, 0.5 * (h - 0.125 - floor), 0.170], 0.006));
        hard.add(&boxed(c(x, y + 0.170 * s, floor + 0.010), [0.022, 0.010, 0.235], 0.006));
        if arms[usize::from(s > 0.0)] {
            soft.add(&boxed(Vec3::ZERO, [0.031, 0.034, 0.165], 0.028).turned(Quat::from_rotation_x(0.05)).moved(c(x + 0.115, y + 0.288 * s, h + 0.205)));
        }
    }
    (soft, hard)
}

/// Armchairs for four, a bench behind them, and a dash of the eighties.
fn inside(b: &mut Bench) {
    let soft = plastic();
    b.stage = 4;
    for (n, x, h, floor, arms) in [("front", 1.210f32, 0.905f32, 0.722f32, [true, false]), ("middle", 2.330, 0.915, 0.562, [true, true])] {
        let (pad, frame) = armchair(x, 0.430, h, floor, arms);
        b.lump(&format!("{n} seat ~"), pad, Finish::Leather, 16.0, &format!("{n} seat ~"));
        b.lump(&format!("{n} seat frame ~"), frame, Finish::Black, 6.0, &format!("{n} seat ~"));
    }
    let (cushion, back) = bench_seat(3.270 - AXLE, 0.955, 0.480, 0.520, 0.640);
    let mut rests = Mesh::default();
    for y in [-0.330f32, 0.330] {
        rests.add(&boxed(Vec3::ZERO, [0.128, 0.080, 0.045], 0.043).turned(Quat::from_rotation_x(-0.14)).moved(c(3.660, y, 1.545)));
        rests.add(&boxed(Vec3::ZERO, [0.031, 0.034, 0.160], 0.028).moved(c(3.360, y * 1.98, 1.160)));
    }
    b.lump("rear bench cushion", cushion, Finish::Leather, 13.0, "rear bench");
    b.lump("rear bench back", back.with(&rests), Finish::Leather, 14.0, "rear bench");
    let mut legs = Mesh::default();
    for y in [-0.44f32, 0.44] {
        legs.add(&boxed(c(3.270, y, 0.715), [0.014, 0.095, 0.190], 0.006)).add(&boxed(c(3.270, y, 0.632), [0.024, 0.010, 0.250], 0.006));
    }
    b.lump("rear bench frame", legs, Finish::Black, 8.0, "rear bench");
    b.rides("cab carpet", Mesh::grid(24, 40, |s, t| {
        let y = -0.740 + 1.480 * t;
        let from = 0.300 + 0.100 * (y / 0.84).abs().powf(2.5) + 0.03 * ease(0.6, 0.77, y.abs());
        c(from + (0.800 - from) * s, y, 0.563 + 0.090 * ease(0.16, 0.0, s))
    }), Finish::Carpet, 3.0, "cab floor");
    b.rides("carpet", Mesh::grid(70, 40, |s, t| { let x = 1.735 + 2.370 * s; c(x, (-0.755 + 1.510 * t) * (1.0 - 0.03 * s), 0.571 + 0.060 * ease(2.95, 3.12, x)) }).drop(|p| { let q = r(p); (0.505 - q.y).max((q.x - REAR).abs() - 0.385) }), Finish::Carpet, 9.0, "load floor");
    b.rides("seat box carpet", Mesh::grid(50, 60, |s, t| {
        let k = Curve::new(&[[0.803, 0.565], [0.806, 0.640], [0.815, 0.706], [0.855, 0.729], [1.20, 0.731], [1.600, 0.731], [1.694, 0.724], [1.724, 0.694], [1.730, 0.630], [1.734, 0.575]]);
        let [x, z] = k.at(k.len() * s);
        let y = -0.760 + 1.520 * t;
        c(x, y, z + 0.118 * ease(0.195, 0.158, y.abs()) * ease(0.80, 0.90, x) * ease(1.81, 1.71, x) * ease(0.57, 0.70, z))
    }), Finish::Carpet, 6.0, "seat box");

    // dash: a deep shelf, a hooded box of dials, a stack of switches running down to the engine box
    let prof = Curve::new(&[[0.000, 1.155], [0.100, 1.176], [0.230, 1.180], [0.300, 1.168], [0.322, 1.140], [0.319, 1.080], [0.300, 1.030], [0.290, 0.985], [0.300, 0.950], [0.280, 0.915], [0.200, 0.890]]);
    let bow = |y: f32| 0.462 + 0.100 * (y / 0.84).abs().powf(2.5);
    let hood = |y: f32| ease(0.235, 0.185, (y - 0.405).abs());
    b.sheet("dash", Mesh::grid(60, 120, |s, t| {
        let [x, z] = prof.at(prof.len() * s);
        let y = -0.725 + 1.450 * t;
        let up = hood(y) * ease(1.02, 1.13, z) * ease(0.06, 0.16, x);
        c(bow(y) + x + 0.050 * hood(y) * ease(1.06, 1.14, z) * ease(0.18, 0.30, x), y, z + 0.058 * up)
    }), Finish::Carpet, 3.0, 13.0, &soft);
    let on = |y: f32, z: f32, d: f32| c(bow(y) + 0.322 - 0.13 * (1.100 - z).max(0.0) + d, y, z);
    b.rides("dial panel", Mesh::grid(12, 40, |s, t| on(0.232 + 0.346 * t, 1.055 + 0.128 * s, 0.022)).hem(0.003, 0.020, |_| true), Finish::Black, 0.8, "dash");
    let (mut rims, mut dials, mut lights) = (Mesh::default(), Mesh::default(), Mesh::default());
    for (y, z, q) in [(0.500f32, 1.118f32, 0.050f32), (0.312, 1.118, 0.050), (0.406, 1.105, 0.026)] {
        let k = on(y, z, 0.024);
        dials.add(&turned(k, -Vec3::Z, &[[0.001, q], [0.001, 0.0]], 48));
        rims.add(&Mesh::sweep(&(0..48).map(|i| { let a = i as f32 / 48.0 * TAU; k + Vec3::new(q * a.cos(), q * a.sin(), -0.001) }).collect::<Vec<_>>(), &ellipse(0.0012, 0.0012, 6), true, true, |_| Vec3::Z, |_| 1.0));
        lights.add(&rod(k - Vec3::Z * 0.004, k - Vec3::Z * 0.004 + Vec3::new(0.72, -0.45, 0.0) * q * 0.85, 0.0011));
    }
    b.rides("dials", dials, Finish::Dial, 0.6, "dash");
    b.rides("dial rims", rims, Finish::Steel, 0.1, "dash");
    b.rides("dial needles", lights, Finish::Amber, 0.1, "dash");
    let mut vents = Mesh::default();
    for y in [0.655f32, 0.060, -0.075, -0.640] {
        let k = on(y, 1.120, 0.004);
        vents.add(&boxed(k, [0.058, 0.032, 0.006], 0.004));
        for i in 0..5 {
            vents.add(&boxed(k + Vec3::new(0.0, -0.022 + 0.011 * i as f32, -0.007), [0.052, 0.0016, 0.006], 0.001));
        }
    }
    b.rides("vents", vents, Finish::Black, 0.8, "dash");
    b.rides("clock", boxed(on(-0.205, 1.120, 0.004), [0.050, 0.024, 0.005], 0.004), Finish::Black, 0.3, "dash");
    b.rides("clock face", boxed(on(-0.205, 1.126, 0.010), [0.030, 0.008, 0.001], 0.0008), Finish::Dial, 0.1, "dash");
    b.rides("glove lid", Mesh::grid(14, 24, |s, t| on(-0.660 + 0.370 * t, 0.955 + 0.105 * s, 0.006)).hem(0.003, 0.006, |_| true), Finish::Carpet, 0.9, "dash");
    // the stack leans back; three sets of controls let into it
    let stack = |s: f32, y: f32, d: f32| c(0.800 + 0.030 * s + d - 0.012 * (y / 0.14).powi(4), y - 0.010, 1.020 - 0.300 * s);
    b.sheet("console", Mesh::grid(40, 36, |s, t| {
        let q = t * 2.0 - 1.0;
        let w = q.clamp(-0.62, 0.62) / 0.62;
        let in_ = (q.abs() - 0.62).max(0.0) / 0.38;
        stack(s, 0.142 * w, -0.230 * in_)
    }), Finish::Carpet, 2.5, 3.5, &soft);
    let slab = |lo: f32, hi: f32| Mesh::grid(8, 20, move |s, t| stack(lo + (hi - lo) * s, 0.120 * (t * 2.0 - 1.0), 0.006)).hem(0.002, 0.005, |_| true);
    b.rides("console panels", slab(0.06, 0.32).with(&slab(0.38, 0.62)).with(&slab(0.68, 0.94)), Finish::Black, 2.5, "console");
    let mut knobs = Mesh::default();
    for (s, y) in [(0.13f32, 0.060f32), (0.13, -0.020), (0.25, 0.030), (0.25, -0.070)] {
        knobs.add(&boxed(stack(s, y, 0.016), [0.0035, 0.009, 0.008], 0.002));
    }
    for i in 0..5 {
        knobs.add(&boxed(stack(0.44, 0.085 - 0.036 * i as f32, 0.011), [0.014, 0.005, 0.005], 0.002));
    }
    for (s, y) in [(0.54f32, -0.095f32), (0.54, 0.095), (0.80, -0.090)] {
        knobs.add(&turned(stack(s, y, 0.007), -Vec3::Z, &[[0.0, 0.013], [0.016, 0.012], [0.018, 0.0]], 24));
    }
    b.rides("console knobs", knobs, Finish::Steel, 0.4, "console");
    b.rides("radio display", boxed(stack(0.54, 0.0, 0.009), [0.052, 0.010, 0.001], 0.0008), Finish::Dial, 0.1, "console");
    wheel_and_levers(b);

    // doors, sides, tail
    b.stage = 6;
    let casing = |x0: f32, x1: f32, z0: f32, z1: f32, deep: f32| Mesh::grid(((x1 - x0) / 0.035) as usize, 26, move |s, t| {
        let (x, z) = (x0 + (x1 - x0) * s, z0 + (z1 - z0) * t);
        c(x, wall(x, z, deep) - 0.020 * ease(0.44, 0.50, t) * ease(0.70, 0.62, t), z)
    }).flipped();
    b.sheet("door casing ~", casing(0.560, 1.520, 0.760, 1.175, 0.055), Finish::Leather, 2.5, 3.2, &soft);
    b.weld("door casing ~", "front door ~", 0.10, 0.08, 1.5);
    b.rides("door armrest ~", boxed(c(1.150, wall(1.15, 0.955, 0.105), 0.965), [0.034, 0.026, 0.190], 0.022), Finish::Leather, 0.8, "door casing ~");
    b.rides("window winder ~", turned(c(0.850, wall(0.85, 0.930, 0.074), 0.930), -Vec3::X, &[[0.0, 0.020], [0.014, 0.018], [0.018, 0.0]], 24).with(&rod(c(0.850, wall(0.85, 0.930, 0.094), 0.930), c(0.910, wall(0.85, 0.930, 0.096), 0.965), 0.007)).with(&blob(Vec3::new(0.014, 0.011, 0.011)).moved(c(0.912, wall(0.85, 0.930, 0.108), 0.966))), Finish::Black, 0.3, "door casing ~");
    b.stage = 4;
    let tub = |m: Mesh| m.drop(|p| { let q = r(p); ((q.x - REAR).abs() - 0.384).max(q.z - 0.700) });
    b.rides("side casing left", tub(casing(1.720, 4.000, 0.585, 1.000, 0.062)), Finish::Lining, 7.0, "side panel left");
    b.rides("side casing right", tub(casing(2.900, 4.000, 0.640, 1.000, 0.062)).mirrored(), Finish::Lining, 3.5, "side panel right");
    b.rides("sliding door casing", casing(1.700, 2.840, 0.585, 1.000, 0.055).mirrored(), Finish::Leather, 4.0, "sliding door");
    b.stage = 9;
    b.rides("hatch casing", Mesh::grid(16, 50, |s, t| { let y = 0.600 * (t * 2.0 - 1.0); let p = on_tail(y.abs(), 0.690 + 0.420 * s, -0.045); Vec3::new(y, p.y, p.z) }), Finish::Lining, 2.5, "tailgate");
}

/// What the driver holds and treads on.
fn wheel_and_levers(b: &mut Bench) {
    let (m, axis) = (c(0.900, 0.420, 1.105), Vec3::new(0.0, 0.720, -0.694).normalize());
    let q = Quat::from_rotation_arc(Vec3::X, axis);
    let ring: Vec<Vec3> = (0..110).map(|i| { let a = i as f32 / 110.0 * TAU; m + q * Vec3::new(0.0, 0.192 * a.cos(), 0.192 * a.sin()) }).collect();
    b.lump("steering wheel", Mesh::sweep(&ring, &ellipse(0.0135, 0.0150, 16), true, true, |_| axis, |_| 1.0), Finish::Carpet, 1.6, "steering wheel");
    let down = (Vec3::NEG_Y - axis * axis.dot(Vec3::NEG_Y)).normalize();
    let out = axis.cross(down).normalize();
    // a broad pad, and a pair of thick arms each side
    let mut pad = Mesh::grid(20, 30, |s, t| {
        let (p, w) = (s * 2.0 - 1.0, t * 2.0 - 1.0);
        let e = ((1.0 - p.powi(8)) * (1.0 - w.powi(8))).max(0.0).powf(0.35);
        m + down * (0.052 * p + 0.004) + out * (w * (0.088 + 0.016 * p)) + axis * (-0.034 + 0.030 * e)
    });
    for s in [-1.0f32, 1.0] {
        pad.add(&Mesh::sweep(&path(&[m - axis * 0.022 + out * s * 0.070, m - axis * 0.018 + out * s * 0.125 + down * 0.022, m - axis * 0.002 + out * s * 0.182 + down * 0.055], 0.01), &ellipse(0.019, 0.008, 14), true, false, |_| axis, |_| 1.0));
    }
    b.inner("steering wheel pad", pad, Finish::Carpet, 1.2, "steering wheel");
    let foot = c(0.590, 0.420, 0.800);
    b.lump("steering column", rod(m - axis * 0.040, foot, 0.030).with(&rod(foot, c(0.640, 0.330, 0.560), 0.010)), Finish::Black, 6.0, "steering wheel");
    b.rides("stalks", [-1.0f32, 1.0].iter().fold(Mesh::default(), |g, s| g.with(&Mesh::tube(&path(&[m - axis * 0.075, m - axis * 0.070 + out * s * 0.090, m - axis * 0.055 + out * s * 0.160], 0.01), 0.0065, 10))), Finish::Black, 0.2, "steering column");
    b.rides("pedals", [(0.350f32, 0.055f32), (0.520, 0.030)].iter().fold(Mesh::default(), |g, (y, w)| g.with(&boxed(Vec3::ZERO, [*w, 0.034, 0.006], 0.004).turned(Quat::from_rotation_x(-0.45)).moved(c(0.505, *y, 0.680))).with(&rod(c(0.500, *y, 0.690), c(0.480, *y, 0.880), 0.007))), Finish::Rubber, 1.5, "front bulkhead");
    let k = c(0.985, 0.0, 0.850);
    b.rides("gear gate", boxed(k, [0.055, 0.010, 0.110], 0.008), Finish::Black, 0.8, "seat box");
    b.rides("gear selector", rod(k, k + Vec3::new(0.0, 0.140, 0.010), 0.007).with(&boxed(k + Vec3::new(0.0, 0.155, 0.006), [0.018, 0.034, 0.022], 0.016)).with(&boxed(k + Vec3::new(0.010, 0.178, 0.004), [0.038, 0.014, 0.018], 0.012)), Finish::Lining, 0.5, "seat box");
    b.rides("hand brake", Mesh::tube(&path(&[c(1.300, 0.100, 0.845), c(1.200, 0.100, 0.900), c(1.060, 0.100, 0.935)], 0.02), 0.012, 12), Finish::Black, 0.8, "seat box");
    b.rides("tray", boxed(c(1.300, -0.040, 0.848), [0.075, 0.014, 0.120], 0.010), Finish::Lining, 0.6, "seat box");
    b.rides("cabin mirror", boxed(c(1.110, 0.0, 1.590), [0.110, 0.030, 0.012], 0.010).with(&rod(c(1.100, 0.0, 1.600), c(1.070, 0.0, 1.650), 0.006)), Finish::Black, 0.4, "roof");
    b.rides("sun visors", [-0.32f32, 0.32].iter().fold(Mesh::default(), |g, y| g.with(&boxed(Vec3::ZERO, [0.180, 0.070, 0.010], 0.009).turned(Quat::from_rotation_x(-1.25)).moved(c(1.190, *y, 1.672)))), Finish::Lining, 0.9, "roof");
}

fn joints(b: &mut Bench) {
    for (x, y, reach, kn) in [
        ("nose crossmember", "frame rail ~", 0.07, 13.0), ("front suspension crossmember", "frame rail ~", 0.09, 18.0), ("gearbox crossmember", "frame rail ~", 0.07, 12.0), ("middle crossmember", "frame rail ~", 0.07, 12.0), ("axle crossmember", "frame rail ~", 0.07, 13.0), ("tail crossmember", "frame rail ~", 0.07, 12.0),
        ("gearbox crossmember", "rocker ~", 0.08, 9.0), ("middle crossmember", "rocker ~", 0.09, 9.0), ("front bumper arm ~", "frame rail ~", 0.06, 13.0), ("front bumper arm ~", "front bumper bar", 0.07, 12.0), ("rear bumper arm ~", "frame rail ~", 0.07, 11.0), ("rear bumper arm ~", "rear bumper bar", 0.06, 10.0),
        ("cab floor", "frame rail ~", 0.06, 8.0), ("cab floor", "nose crossmember", 0.09, 8.0), ("cab floor", "seat box", 0.03, 7.0), ("cab floor", "front bulkhead", 0.09, 7.0), ("cab floor", "hinge post ~", 0.10, 8.0), ("cab floor", "lower front panel", 0.12, 7.0),
        ("front bulkhead", "front panel", 0.09, 6.0), ("front bulkhead", "lower front panel", 0.10, 6.0), ("front bulkhead", "screen shelf", 0.06, 6.0), ("front bulkhead", "hinge post ~", 0.11, 7.0), ("screen shelf", "front panel", 0.05, 6.0),
        ("seat box", "front wheel tub ~", 0.09, 7.0), ("seat box", "load floor", 0.04, 7.0), ("seat box", "lock post ~", 0.09, 7.0), ("load floor", "rocker ~", 0.10, 8.0), ("load floor", "rear wheel tub ~", 0.08, 7.0), ("load floor", "middle crossmember", 0.08, 7.0), ("load floor", "axle crossmember", 0.08, 7.0), ("load floor", "tail panel", 0.10, 6.0), ("load floor", "tail crossmember", 0.11, 7.0), ("load floor", "frame rail ~", 0.10, 7.0),
        ("front wheel tub ~", "side panel ~", 0.05, 6.0), ("rear wheel tub ~", "side panel ~", 0.05, 6.0), ("front wheel tub ~", "frame rail ~", 0.10, 7.0),
        ("hinge post ~", "front panel", 0.08, 8.0), ("hinge post ~", "lower front panel", 0.08, 7.0), ("hinge post ~", "screen pillar ~", 0.07, 10.0), ("screen pillar ~", "front panel", 0.05, 7.0), ("screen pillar ~", "roof rail ~", 0.07, 10.0), ("screen pillar ~", "screen header", 0.10, 9.0), ("front panel", "lower front panel", 0.12, 7.0),
        ("lock post ~", "side panel ~", 0.07, 7.0), ("lock post ~", "rocker ~", 0.09, 11.0), ("lock post ~", "roof rail ~", 0.07, 10.0), ("middle post ~", "side panel ~", 0.07, 7.0), ("middle post ~", "rocker ~", 0.09, 10.0), ("middle post ~", "roof rail ~", 0.07, 9.0), ("middle post ~", "waist rail ~", 0.06, 7.0), ("lock post ~", "waist rail ~", 0.06, 7.0),
        ("tail post ~", "side panel ~", 0.09, 7.0), ("tail post ~", "tail panel", 0.09, 7.0), ("tail post ~", "roof rail ~", 0.08, 9.0), ("tail post ~", "waist rail ~", 0.09, 7.0), ("waist rail ~", "side panel ~", 0.05, 5.0),
        ("roof rail ~", "roof", 0.06, 7.0), ("roof", "side panel ~", 0.035, 6.0), ("roof", "front panel", 0.05, 6.0), ("roof", "tail panel", 0.05, 6.0), ("screen header", "roof", 0.03, 6.0), ("roof bow 1", "roof", 0.03, 4.0), ("roof bow 2", "roof", 0.03, 4.0), ("roof bow 3", "roof", 0.03, 4.0), ("tail header", "roof", 0.03, 6.0), ("tail header", "roof rail ~", 0.09, 7.0),
        ("side panel ~", "tail panel", 0.03, 7.0), ("side panel ~", "rocker ~", 0.07, 7.0), ("tail panel", "tail crossmember", 0.10, 7.0), ("hood frame", "hood", 0.035, 4.0),
    ] {
        b.weld(x, y, reach, 0.045, kn);
    }
    for (x, y) in [("windscreen", "front panel"), ("rear window", "tailgate"), ("front door glass ~", "front door ~"), ("side glass 1 left", "side panel left"), ("side glass 2 left", "side panel left"), ("side glass 1 right", "sliding door"), ("side glass 2 right", "side panel right")] {
        b.weld(x, y, 0.03, 0.05, 2.0);
    }
    b.weld("windscreen", "roof", 0.05, 0.05, 2.0);
    for (x, y, reach, pitch, kn) in [("grille", "front panel", 0.06, 0.12, 1.5), ("grille", "lower front panel", 0.06, 0.12, 1.5), ("lamp frame ~", "front panel", 0.06, 0.10, 1.5), ("lamp frame ~", "lower front panel", 0.06, 0.10, 1.5), ("tail lamp ~", "tail panel", 0.05, 0.08, 1.5), ("front bumper cover", "front bumper bar", 0.12, 0.16, 2.5), ("rear bumper cover", "rear bumper bar", 0.08, 0.16, 2.5), ("dash", "screen shelf", 0.12, 0.10, 3.0), ("dash", "console", 0.12, 0.06, 2.5), ("console", "seat box", 0.12, 0.08, 2.5)] {
        b.weld(x, y, reach, pitch, kn);
    }
    b.bolt("front bumper cover", "lower front panel", c(0.440, 0.838, 0.560), 2.5);
    b.bolt("rear bumper cover", "side panel ~", c(3.995, 0.835, 0.480), 2.5);
    b.bolt("hood", "front panel", c(0.470, 0.450, 1.140), 5.0);
    b.bolt_once("hood", "grille", c(0.215, 0.0, 0.868), 4.0);
    for z in [0.640, 1.050] {
        b.bolt("front door ~", "hinge post ~", c(0.470, 0.800, z), 18.0);
    }
    b.bolt("front door ~", "lock post ~", c(1.590, 0.830, 1.030), 11.0);
    // the sliding door hangs on three rollers and one catch
    b.bolt_once("sliding door", "side panel right", c(2.870, -0.838, 0.980), 9.0);
    b.bolt_once("sliding door", "lock post right", c(1.680, -0.820, 1.000), 10.0);
    b.bolt_once("sliding door", "roof", c(1.760, -0.690, 1.680), 7.0);
    b.bolt_once("sliding door", "rocker right", c(1.760, -0.810, 0.420), 7.0);
    b.bolt("tailgate", "roof", c(3.790, 0.420, 1.700), 9.0);
    b.bolt_once("tailgate", "tail panel", c(4.200, 0.0, 0.600), 8.0);
    // engine, axles and what hangs below
    b.bolt("engine block", "front suspension crossmember", c(1.200, 0.130, 0.290), 22.0);
    b.bolt_once("gearbox", "gearbox crossmember", c(2.000, 0.030, 0.400), 18.0);
    for x in [1.020, 1.220] {
        b.bolt("lower wishbone ~", "front suspension crossmember", c(x, 0.440, 0.300), 46.0);
    }
    b.bolt("torsion bar ~", "gearbox crossmember", c(2.000, 0.470, 0.370), 14.0);
    b.bolt("steering rack", "frame rail ~", c(0.960, 0.350, 0.420), 14.0);
    b.bolt("trailing link ~", "frame rail ~", c(2.780, 0.470, 0.400), 28.0);
    b.bolt("rear axle", "frame rail ~", c(REAR, 0.450, 0.440), 26.0);
    for x in [2.45, 2.70] {
        b.bolt_once("fuel tank", "frame rail right", c(x, -0.430, 0.430), 12.0);
    }
    b.bolt_once("fuel tank", "middle crossmember", c(2.560, 0.0, 0.460), 12.0);
    b.bolt("radiator", "frame rail ~", c(0.720, 0.340, 0.430), 6.0);
    b.bolt_once("battery", "gearbox crossmember", c(1.970, 0.620, 0.420), 5.0);
    b.bolt_once("battery", "load floor", c(1.930, 0.620, 0.555), 5.0);
    b.bolt_once("silencer", "frame rail left", c(2.40, 0.390, 0.400), 3.0);
    b.bolt_once("silencer", "frame rail left", c(3.70, 0.400, 0.440), 2.0);
    b.bolt_once("spare wheel", "load floor", c(3.830, 0.0, 0.580), 8.0);
    b.bolt("spare wheel", "tail crossmember", c(4.080, 0.150, 0.440), 6.0);
    // seats
    for x in [1.030, 1.390] {
        for y in [0.260, 0.600] {
            b.bolt("front seat frame ~", "seat box", c(x, y, 0.726), 9.0);
            b.bolt("middle seat frame ~", "load floor", c(x + 1.120, y, 0.566), 9.0);
        }
    }
    for x in [3.080, 3.460] {
        b.bolt("rear bench frame", "load floor", c(x, 0.440, 0.626), 9.0);
    }
    b.bolt("dash", "hinge post ~", c(0.600, 0.730, 1.120), 7.0);
    b.bolt_once("steering column", "dash", c(0.760, 0.420, 1.000), 7.0);
    b.bolt_once("steering column", "cab floor", c(0.630, 0.350, 0.560), 6.0);
}

fn make() -> (Vec<Piece>, Vec<Fix>) {
    let mut b = Bench::default();
    shell(&mut b);
    works(&mut b);
    wheels(&mut b);
    inside(&mut b);
    panels(&mut b);
    joints(&mut b);
    b.done()
}
