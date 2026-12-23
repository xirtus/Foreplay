// SPDX-License-Identifier: MPL-2.0
//! Whipcord: a square family four-wheel drive of the early nineties. No separate frame: the rails
//! are part of the floor. Ten upright slots between square lamps, silver arches and bumpers
//! round a grey body, a big back window that leans, and a rack on the roof.

use crate::kit::{Bench, Car, Drives, Finish, Piece, Trim, Tyre, at, blob, boxed, metal, resample, rod, turned};
use crate::outfit::{Dials, Sprung, battery, casing, corners, exhaust, helm, pedals, radiator, servo, settle, skin_of, smooth_min, wheel_box, wheels};
use crate::ranch::{Hut, Ladder, apron, belt, bend, lever, pair_of_seats, pane, square_lamp, steering_box, straight, support};
use crate::rig::Fix;
use crate::shape::{Mesh, ease, path};
use crate::works::{bead, beam, bench_seat, blade, glide, smooth_max, steel_wheel};
use bevy_math::{Quat, Vec2, Vec3};
use std::f32::consts::PI;

pub const CAR: Car = Car {
    name: "whipcord",
    trim: Trim { paint: [0.105, 0.118, 0.128], second: [0.030, 0.031, 0.033], metal: 0.55, seats: [0.200, 0.205, 0.215], carpet: [0.070, 0.072, 0.078] },
    weighs: 1580.0,
    drives: Drives { low: false, top_speed: 50.0, to_sixty: 9.0, grip: 0.82, front_drive: 0.4, redline_rpm: 5000.0, drag_area: 1.15, spring: 40_000.0 },
    make,
};

const REAR: f32 = 2.576;
const TRACK: f32 = 1.473;
const TYRE: Tyre = Tyre { r: 0.350, wide: 0.226, bead: 0.1905, hub: 0.336, blocks: true };
const GAP: f32 = 0.0030;
/// Under the windows, and where the roof is let into the sides.
const BELT: f32 = 1.060;
const GUTTER: f32 = 1.552;
const HEM: f32 = 0.470;
/// A floor with a step up over the rear axle.
const DECK: f32 = 0.640;

const LADDER: Ladder = Ladder {
    rail: &[[-0.610, 0.400, 0.500], [-0.42, 0.400, 0.502], [-0.20, 0.408, 0.530], [0.02, 0.400, 0.545], [0.42, 0.420, 0.460], [0.75, 0.440, 0.390], [2.00, 0.440, 0.390], [2.30, 0.420, 0.520], [2.576, 0.410, 0.575], [2.90, 0.410, 0.560], [3.300, 0.410, 0.550]],
    half: [0.030, 0.045],
    mm: 2.0,
    kg: 38.0,
    horn: [0.200, 1.7],
    cross: &[("nose crossmember", -0.560, 0.0), ("engine crossmember", 0.060, 0.120), ("gearbox crossmember", 1.120, 0.010), ("axle crossmember", 2.260, 0.0), ("tail crossmember", 3.250, 0.0)],
    tyre: TYRE,
    base: REAR,
    track: [TRACK, TRACK],
    gear: [0.200, 0.0],
    discs: [true, false],
    sprung: [Sprung::Coils { y: 0.470, top: 0.690 }, Sprung::Leaves { y: 0.490, half: 0.620, n: 5, up: 0.040 }],
    axle_kg: [68.0, 72.0],
    transfer: [1.010, 0.360],
    portal: 0.0,
};

const HUT: Hut = Hut {
    skin: whole,
    floor: [0.610, 2.200, 0.740, 0.440],
    hump: 0.150,
    bulkhead: [0.600, 0.745, 0.450, 1.010],
    sill: [0.772, 0.490],
    sill_run: [0.650, 2.190],
    posts: &[
        ("hinge post", 0.044, &[[0.765, 0.490], [0.765, 1.030]]),
        ("screen post", 0.020, &[[0.775, 0.990], [0.815, 1.110], [1.020, 1.350], [1.185, 1.535]]),
        ("centre post", 0.036, &[[1.680, 0.490], [1.680, 1.540]]),
        ("rear post", 0.036, &[[2.100, 0.490], [2.370, 0.830], [2.432, 1.050], [2.432, 1.540]]),
        ("tail post", 0.030, &[[3.270, 0.720], [3.275, 1.050], [3.105, 1.530]]),
    ],
    rail: &[[1.150, 1.545], [2.200, 1.556], [3.110, 1.543]],
    bows: &[("screen header", 1.170, 0.590), ("roof bow 1", 1.680, 0.600), ("roof bow 2", 2.432, 0.600), ("rear header", 3.080, 0.590)],
    roof: 1.602,
    deep: [0.044, 0.018],
    steel: [2.8e8, 4.2e8],
};

/// Behind the front axle, out from the middle, above the road.
fn q(p: Vec3) -> Vec3 {
    Vec3::new(-p.z, p.x.abs(), p.y)
}

fn top(u: f32, y: f32) -> f32 {
    let wing = glide(&[[-0.65, 0.942], [-0.50, 0.966], [0.0, 1.006], [0.58, 1.046], [0.72, BELT], [4.0, BELT]], u);
    let hood = glide(&[[-0.65, 0.952], [-0.55, 0.982], [0.0, 1.032], [0.58, 1.080], [0.72, 1.082], [4.0, 1.082]], u) - 0.012 * (y / 0.6).powi(2);
    // the middle of the hood is a flat plateau with a slope at each side
    let e = 0.500 + 0.080 * ((u + 0.60) / 1.20).clamp(0.0, 1.1);
    wing + (hood - wing).max(0.0) * ease(e + 0.075, e - 0.030, y)
}

fn side(h: f32) -> f32 {
    glide(&[[0.40, 0.812], [0.55, 0.826], [0.80, 0.838], [0.93, 0.836], [1.02, 0.824], [1.08, 0.806]], h)
}

/// How far the body draws in toward its ends.
fn draw(u: f32) -> f32 {
    glide(&[[-0.70, 0.040], [-0.40, 0.018], [0.0, 0.002], [0.5, 0.0], [2.6, 0.0], [3.0, 0.005], [3.45, 0.026]], u)
}

fn nose(h: f32) -> f32 {
    glide(&[[0.45, -0.640], [0.68, -0.640], [0.95, -0.604], [1.10, -0.560]], h)
}

fn tail(h: f32) -> f32 {
    glide(&[[0.45, 3.392], [0.70, 3.402], [1.00, 3.394], [1.10, 3.365]], h)
}

fn lower(p: Vec3) -> f32 {
    let v = q(p);
    let e = 0.004;
    let slope = (top(v.x, v.y + e) - top(v.x, v.y - e)) / (2.0 * e);
    let lid = smooth_max((v.z - top(v.x, v.y)) / (1.0 + slope * slope).sqrt(), v.y - side(v.z) + draw(v.x), 0.032);
    smooth_max(smooth_max(lid, nose(v.z) - v.x, 0.026), v.x - tail(v.z), 0.050)
}

fn screen(y: f32, h: f32) -> f32 {
    0.612 + 0.905 * (h.max(0.96) - 1.075) + 0.050 * (y / 0.70).powi(4)
}

fn back(h: f32) -> f32 {
    3.392 - 0.400 * (h.max(0.96) - 1.040)
}

fn flank(h: f32) -> f32 {
    0.814 - 0.235 * (h.max(0.96) - 1.060)
}

fn cabin(p: Vec3) -> f32 {
    let v = q(p);
    let (u, y) = (v.x, v.y.min(0.95));
    let roof = glide(&[[0.90, 1.520], [1.06, 1.560], [1.30, 1.590], [1.70, 1.600], [2.60, 1.602], [3.05, 1.590], [3.25, 1.572]], u) - 0.024 * (y / 0.62).powf(2.6)
        + 0.004 * ease(0.40, 0.38, y) * ease(1.35, 1.40, u) * ease(3.0, 2.95, u) * ((y / 0.095).fract() - 0.5).signum();
    let lid = smooth_max((v.z - roof) * 0.98, (y - flank(v.z)) * 0.972, 0.040);
    let front = smooth_max(lid, (screen(y, v.z) - u) * 0.741, 0.028);
    smooth_max(front, (u - back(v.z)) * 0.928, 0.030)
}

fn whole(p: Vec3) -> f32 {
    if p.y < 0.93 { lower(p) } else { smooth_min(lower(p), cabin(p), 0.012) }
}

/// Arches with a flat top and straight sides.
const FRONT_ARCH: [[f32; 2]; 6] = [[-0.485, 0.20], [-0.420, 0.545], [-0.250, 0.752], [0.240, 0.752], [0.400, 0.545], [0.490, 0.20]];
const REAR_ARCH: [[f32; 2]; 6] = [[2.080, 0.20], [2.165, 0.545], [2.330, 0.742], [2.815, 0.742], [2.985, 0.545], [3.060, 0.20]];

fn arch(p: Vec3) -> f32 {
    let v = q(p);
    if v.y < 0.50 { return 0.2; }
    let w = Vec2::new(v.x, v.z);
    corners(w, &FRONT_ARCH, 0.030).min(corners(w, &REAR_ARCH, 0.030))
}

fn hem_line(u: f32) -> f32 {
    glide(&[[-0.66, 0.560], [-0.44, 0.540], [0.46, 0.450], [2.12, 0.450], [3.02, 0.540], [3.42, 0.590]], u)
}

fn wind(p: Vec3) -> f32 {
    let v = q(p);
    corners(Vec2::new(v.y, v.z), &[[-0.5, 1.125], [0.672, 1.125], [0.586, 1.505], [-0.5, 1.505]], 0.024).max(v.x - screen(v.y, v.z) - 0.050)
}

fn side_glass(p: Vec3) -> [f32; 3] {
    let v = q(p);
    let w = Vec2::new(v.x, v.z);
    [
        corners(w, &[[0.872, 1.106], [1.236, 1.488], [1.588, 1.488], [1.588, 1.106]], 0.018),
        corners(w, &[[1.775, 1.106], [1.775, 1.488], [2.335, 1.488], [2.350, 1.106]], 0.018),
        corners(w, &[[2.528, 1.106], [2.528, 1.486], [2.985, 1.486], [3.138, 1.106]], 0.018),
    ].map(|d| d.max(0.45 - v.y))
}

fn rear_light(p: Vec3) -> f32 {
    let v = q(p);
    corners(Vec2::new(v.y, v.z), &[[-0.4, 1.098], [0.640, 1.098], [0.566, 1.482], [-0.4, 1.482]], 0.026).max(3.02 - v.x)
}

/// Where the front door starts: upright below the glass, then along the screen.
fn fore(h: f32) -> f32 {
    glide(&[[0.40, 0.706], [1.030, 0.706], [1.075, 0.744], [1.56, 1.168]], h)
}

const MID: f32 = 1.680;

fn aft(h: f32) -> f32 {
    glide(&[[0.40, 2.050], [0.48, 2.080], [0.60, 2.150], [0.80, 2.330], [0.88, 2.396], [0.98, 2.430], [1.60, 2.432]], h)
}

fn hood(p: Vec3) -> f32 {
    let v = q(p);
    (v.y - 0.716).max(v.x - 0.556).max(-0.585 - v.x).max(0.900 - v.z)
}

fn gate(p: Vec3) -> f32 {
    let v = q(p);
    let k = corners(Vec2::new(v.y, v.z), &[[-0.5, 0.690], [0.592, 0.690], [0.592, 0.950], [0.690, 1.020], [0.690, 1.080], [0.598, 1.528], [-0.5, 1.528]], 0.014);
    k.max(2.95 - v.x)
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
    let skin = skin_of(whole, at(3.47, 0.0, 0.42), at(-0.70, 0.88, 1.66), 0.017, 0.0005);
    let all = |p: Vec3| side_glass(p).into_iter().fold(9.0, f32::min);
    let glass = skin.clone();
    let s = skin.drop(|p| p.y - hem_line(-p.z)).drop(arch).drop(wind).drop(all).drop(rear_light);

    b.stage = 5;
    pane(b, "windscreen", &glass.keep(|p| wind(p) + 0.004), true, true, 14.0, [0.012, 0.006], "screen frame");
    pane(b, "rear window", &glass.keep(|p| rear_light(p) + 0.004), true, false, 8.0, [0.012, 0.007], "tailgate");
    for (i, (n, on, kg)) in [("front door glass ~", "front door ~", 4.4f32), ("rear door glass ~", "rear door ~", 4.6), ("side window ~", "quarter panel ~", 4.5)].into_iter().enumerate() {
        b.stage = 6;
        pane(b, n, &glass.keep(|p| side_glass(p)[i] + 0.004), false, false, kg, [0.011, 0.006], on);
    }
    for (n, u, hi, on) in [("front", 1.105f32, 1.350f32, "front door ~"), ("rear", 2.180, 1.500, "rear door ~")] {
        b.rides(&format!("{n} glass divider ~"), beam(&(0..=6).map(|i| 1.098 + (hi - 1.098) * i as f32 / 6.0).map(|h| lay(u, flank(h), h, 0.001)).collect::<Vec<_>>(), 0.007, 0.010), Finish::Black, 0.4, on);
    }

    let (lid, s) = (s.keep(|p| hood(p) + GAP), s.drop(|p| hood(p) - GAP));
    let (door, s) = (s.keep(|p| gate(p) + GAP), s.drop(|p| gate(p) - GAP));
    b.stage = 2;
    let (roof, s) = (s.keep(|p| GUTTER - p.y), s.drop(|p| GUTTER - p.y));
    b.sheet("roof", fold(roof, 0.002, 0.012).both(), Finish::Paint, 0.9, 19.0, &mild);
    let ahead = |p: Vec3, d: f32| -p.z - fore(p.y) + d;
    let brow = |p: Vec3| (BELT + 0.012 - p.y).max(ahead(p, GAP));
    b.sheet("screen frame", fold(s.keep(|p| brow(p).max(0.560 + p.z)), 0.002, 0.012).both(), Finish::Paint, 1.0, 7.0, &mild);
    let s = s.drop(|p| brow(p).max(0.560 + p.z) - GAP * 0.2);
    b.stage = 7;
    // the face: a hole for the grille and one for each square lamp
    let prow = |p: Vec3| (-p.z + 0.560).max(p.x.abs() - 0.738);
    let square = |p: Vec3, c: [f32; 2], half: [f32; 2]| ((p.x - c[0]).abs() - half[0]).max((p.y - c[1]).abs() - half[1]);
    b.sheet("nose panel", fold(s.keep(|p| prow(p) + GAP), 0.002, 0.014).drop(|p| square(p, [0.0, 0.810], [0.432, 0.108])).drop(|p| square(p, LAMP, [0.106, 0.073])).both(), Finish::Paint, 1.1, 5.0, &mild);
    let wing = s.keep(|p| ahead(p, GAP).max(GAP - prow(p)).max(0.5 - p.x.abs()));
    b.sheet("front wing ~", fold(wing, 0.0020, 0.016), Finish::Paint, 0.9, 9.0, &mild);
    b.stage = 6;
    let doors = s.keep(|p| (HEM - p.y).max(GAP - ahead(p, 0.0)).max(-p.z - aft(p.y) + GAP).max(0.45 - p.x.abs()));
    b.sheet("front door ~", fold(doors.keep(|p| -p.z - MID + GAP), 0.0020, 0.024), Finish::Paint, 0.9, 20.0, &mild);
    b.sheet("rear door ~", fold(doors.keep(|p| MID + GAP + p.z), 0.0020, 0.024), Finish::Paint, 0.9, 16.0, &mild);
    b.stage = 2;
    let behind = s.keep(|p| aft(p.y) + GAP + p.z);
    b.sheet("quarter panel ~", fold(behind.keep(|p| 0.300 - p.x.abs()), 0.0020, 0.016), Finish::Paint, 0.9, 13.0, &mild);
    b.sheet("tail panel", behind.keep(|p| p.x.abs() - 0.304).both(), Finish::Paint, 1.0, 2.0, &mild);
    b.weld("tail panel", "quarter panel ~", 0.03, 0.03, 8.0);

    b.stage = 9;
    b.sheet("hood", fold(lid.clone(), 0.0020, 0.014).both(), Finish::Paint, 0.9, 15.0, &mild);
    let brace = |p: Vec3| {
        let v = q(p);
        (-(hood(p) + 0.080)).min((v.y - 0.46 * ((v.x + 0.02) / 0.50).abs()).abs() - 0.040).max(hood(p) + 0.016)
    };
    b.sheet("hood frame", lid.offset(-0.018).keep(brace).hem(0.004, 0.006, |p| p.x.abs() > 1e-4).both(), Finish::Under, 0.8, 6.0, &mild);
    b.stage = 6;
    // this tailgate was moulded, not pressed
    b.sheet("tailgate", fold(door.clone(), 0.0020, 0.020).both(), Finish::Paint, 1.2, 14.0, &mild);
    b.sheet("tailgate frame", door.offset(-0.020).keep(|p| (-(gate(p) + 0.070)).max(gate(p) + 0.014).min(((p.y - 0.93).abs() - 0.045).max(gate(p) + 0.014))).hem(0.004, 0.008, |p| p.x.abs() > 1e-4).both(), Finish::Under, 1.2, 9.0, &mild);

    // silver arches, flat across the top
    b.stage = 7;
    let lip = [[-0.040, -0.012], [-0.040, 0.020], [-0.030, 0.034], [0.010, 0.038], [0.034, 0.030], [0.040, 0.014], [0.040, -0.012]].map(Vec2::from);
    let flare = |k: &[[f32; 2]]| {
        let l = bend(&k.iter().map(|w| Vec2::from(*w)).collect::<Vec<_>>(), 0.070);
        Mesh::sweep(&l.into_iter().map(|w| at(w.x, side(w.y) - draw(w.x), w.y)).collect::<Vec<_>>(), &lip, true, false, |_| Vec3::X, |_| 1.0)
    };
    b.rides("front arch flare ~", flare(&[[-0.500, 0.560], [-0.462, 0.590], [-0.275, 0.822], [0.265, 0.822], [0.462, 0.560], [0.520, 0.440]]), Finish::Silver, 1.4, "front wing ~");
    b.stage = 2;
    b.rides("rear arch flare ~", flare(&[[2.075, 0.440], [2.115, 0.560], [2.305, 0.812], [2.840, 0.812], [3.040, 0.575], [3.070, 0.560]]), Finish::Silver, 1.4, "quarter panel ~");
    // ribbed boards along the foot of the doors
    let mut ribs = vec![[-0.074f32, -0.002f32], [-0.074, 0.009]];
    for i in 0..5 {
        let y = -0.062 + 0.026 * i as f32;
        ribs.extend([[y, 0.011], [y + 0.018, 0.011], [y + 0.020, 0.005], [y + 0.024, 0.005]]);
    }
    ribs.extend([[0.074, 0.010], [0.074, -0.002]]);
    let ribs: Vec<Vec2> = ribs.into_iter().map(Vec2::from).collect();
    for (n, a, z, on, stage) in [("wing", 0.512f32, 0.700f32, "front wing ~", 7), ("front door", 0.712, 1.674, "front door ~", 6), ("rear door", 1.686, 2.092, "rear door ~", 6)] {
        b.stage = stage;
        let l: Vec<Vec3> = (0..=30).map(|i| at(a + (z - a) * i as f32 / 30.0, side(0.550), 0.550)).collect();
        b.rides(&format!("{n} board ~"), Mesh::sweep(&l, &ribs, true, false, |_| Vec3::X, |_| 1.0), Finish::Silver, 0.6, on);
    }
    // a fine stripe along the widest line
    for (n, a, z, on, stage) in [("wing", -0.480f32, 0.700f32, "front wing ~", 7), ("front door", 0.712, 1.674, "front door ~", 6), ("rear door", 1.686, 2.424, "rear door ~", 6), ("quarter", 2.440, 3.330, "quarter panel ~", 2)] {
        b.stage = stage;
        let l: Vec<Vec3> = (0..=30).map(|i| lay(a + (z - a) * i as f32 / 30.0, 0.83, 0.962, 0.0002)).collect();
        b.rides(&format!("{n} stripe ~"), bead(&l, 0.0030, 0.0010, false), Finish::Silver, 0.05, on);
    }
    b.stage = 2;
    let drip: Vec<Vec3> = path(&[at(0.700, 0.76, 1.080), at(0.90, 0.72, 1.290), at(1.130, 0.68, 1.530), at(1.25, 0.70, 1.552), at(3.05, 0.70, 1.552), at(3.17, 0.66, 1.530)], 0.03).into_iter().map(|p| settle(&cabin, p, 0.002)).collect();
    b.rides("gutter ~", Mesh::sweep(&drip, &[[-0.006, -0.004], [0.006, -0.004], [0.007, 0.006], [0.003, 0.008], [-0.006, 0.006]].map(Vec2::from), true, false, |_| Vec3::X, |_| 1.0), Finish::Black, 0.6, "roof rail ~");
}

/// Middle of a headlamp: out from the middle, above the road.
const LAMP: [f32; 2] = [0.578, 0.858];

fn face(b: &mut Bench) {
    let bar = metal(2.8e8, 4.4e8, 0.6);
    b.stage = 8;
    let on = |y: f32, h: f32, d: f32| at(nose(h) + 0.020 * (y / 0.75).powi(4) - d, y, h);
    // ten upright slots, each with a bright edge, in a dark box
    let mut m = Mesh::default();
    let mut edges = Mesh::default();
    for i in 0..=10 {
        let y = 0.0800 * (i as f32 - 5.0);
        let l: Vec<Vec3> = (0..=10).map(|k| on(y, 0.712 + 0.196 * k as f32 / 10.0, 0.006)).collect();
        m.add(&Mesh::sweep(&l, &[[-0.017, -0.030], [0.017, -0.030], [0.016, 0.004], [0.008, 0.012], [-0.008, 0.012], [-0.016, 0.004]].map(Vec2::from), true, false, |_| Vec3::Z, |_| 1.0));
        for s in [-1.0f32, 1.0] {
            let l: Vec<Vec3> = l.iter().map(|p| *p + Vec3::new(0.0165 * s, 0.0, 0.006)).collect();
            edges.add(&Mesh::tube(&l, 0.0022, 8));
        }
    }
    m.add(&bead(&resample(&[on(-0.428, 0.704, 0.006), on(0.428, 0.704, 0.006), on(0.428, 0.916, 0.006), on(-0.428, 0.916, 0.006)], 200), 0.010, 0.014, true));
    b.caged("grille", m, Mesh::grid(12, 34, |s, t| on(0.430 * (2.0 * t - 1.0), 0.704 + 0.212 * s, 0.004)), Finish::Black, 1.4, 2.6, &crate::farm::plastic());
    b.rides("grille edges", edges, Finish::Chrome, 0.3, "grille");
    b.rides("grille screen", Mesh::grid(8, 30, |s, t| on(0.426 * (2.0 * t - 1.0), 0.706 + 0.206 * s, -0.045)), Finish::Black, 0.4, "grille");
    square_lamp(b, "headlamp", on(LAMP[0], LAMP[1], 0.002), [0.097, 0.064], 1.0, Finish::LampGlass, "nose panel");
    square_lamp(b, "front turning lamp", on(0.578, 0.738, 0.004), [0.097, 0.034], 1.0, Finish::AmberLens, "nose panel");
    // the side lamp wraps the corner
    b.stage = 7;
    let wrap = |off: f32| Mesh::grid(30, 26, move |s, t| {
        let (u, h) = (-0.612 + 0.112 * t, 0.702 + 0.216 * s);
        let e = ((1.0 - (2.0 * s - 1.0).powi(10)) * (1.0 - (2.0 * t - 1.0).powi(8))).max(0.0).powf(0.4);
        lay(u + 0.030 * (s - 0.5) * t, 0.80, h, off + 0.007 * e)
    });
    b.rides("side lamp ~", wrap(0.001), Finish::Amber, 0.2, "front wing ~");
    b.rides("side repeater ~", boxed(lay(0.330, 0.83, 0.900, 0.004), [0.007, 0.011, 0.028], 0.005), Finish::Amber, 0.05, "front wing ~");
    // bumpers in two folds that wrap round to the arches
    b.stage = 8;
    let plan = [[-0.728, 0.0], [-0.726, 0.42], [-0.716, 0.660], [-0.690, 0.775], [-0.630, 0.838], [-0.545, 0.858], [-0.490, 0.862]];
    let prof = [[-0.070, 0.660], [-0.016, 0.662], [-0.003, 0.652], [0.0, 0.632], [0.0, 0.606], [-0.009, 0.600], [-0.009, 0.584], [0.0, 0.578], [0.0, 0.548], [-0.009, 0.542], [-0.009, 0.526], [-0.002, 0.520], [-0.008, 0.484], [-0.030, 0.468], [-0.070, 0.466]];
    b.sheet("front bumper", blade(&plan, &prof, 1.0).both().hem(0.003, 0.008, |_| true), Finish::Silver, 2.2, 13.0, &bar);
    b.sheet("front bumper bracket ~", beam(&[at(-0.712, 0.400, 0.555), at(-0.65, 0.400, 0.525), at(-0.530, 0.400, 0.500)], 0.012, 0.040), Finish::Under, 4.0, 2.6, &bar);
    b.rides("bumper guards", boxed(at(-0.742, 0.365, 0.572), [0.034, 0.085, 0.024], 0.012).with(&boxed(at(-0.742, -0.365, 0.572), [0.034, 0.085, 0.024], 0.012)), Finish::Rubber, 1.4, "front bumper");
    b.rides("front plate", boxed(at(-0.738, 0.0, 0.578), [0.150, 0.054, 0.001], 0.001).with(&boxed(at(-0.735, 0.0, 0.578), [0.156, 0.060, 0.002], 0.001)), Finish::White, 0.4, "front bumper");
    for s in [1.0f32, -1.0] {
        let c = at(-0.705, 0.300 * s, 0.706);
        let n = if s > 0.0 { "left" } else { "right" };
        b.rides(&format!("fog lamp {n}"), boxed(c, [0.060, 0.034, 0.024], 0.012).with(&rod(c, c - Vec3::Y * 0.050, 0.008)), Finish::Black, 0.6, "front bumper");
        b.rides(&format!("fog lamp glass {n}"), Mesh::grid(12, 18, |a, t| { let (p, r) = (2.0 * t - 1.0, 2.0 * a - 1.0); c + Vec3::new(0.050 * p, 0.025 * r, 0.0255 + 0.0008 * (p * 24.0).sin()) }), Finish::LampGlass, 0.1, "front bumper");
    }
    b.sheet("skid plate", Mesh::grid(20, 40, |s, t| at(-0.560 + 0.40 * s, 0.30 * (2.0 * t - 1.0), 0.460 - 0.085 * ease(0.0, 0.8, s) + 0.005 * (s * 25.0).sin())), Finish::Under, 2.0, 4.5, &bar);
    b.weld("skid plate", "nose crossmember", 0.09, 0.05, 9.0);
}

fn stern(b: &mut Bench) {
    let bar = metal(2.8e8, 4.4e8, 0.6);
    b.stage = 6;
    let on = |y: f32, h: f32, d: f32| at(tail(h) + d, y, h);
    // tall lamps that turn the corner: red, a clear band, amber below
    for (n, h, tall, f) in [("tail lamp", 0.852f32, 0.062f32, Finish::RedLens), ("reversing lamp", 0.766, 0.020, Finish::LampGlass), ("rear turning lamp", 0.708, 0.034, Finish::AmberLens)] {
        let lens = |off: f32, wave: f32| Mesh::grid(16, 60, move |s, t| {
            // across the back, round the corner, and a little way up the side
            let r = 2.0 * s - 1.0;
            let k = h + tall * r;
            let a = ((t - 0.62) / 0.20).clamp(0.0, 1.0) * PI * 0.5;
            let run = 0.142 * (t / 0.62).min(1.0);
            let up = 0.055 * ((t - 0.82) / 0.18).max(0.0);
            let (sn, cs) = a.sin_cos();
            let edge = side(k) - draw(3.36);
            at(tail(k) - 0.044 * (1.0 - cs) - up + (off + wave * (r * 26.0).sin()) * cs + 0.004 * cs, edge - 0.044 - 0.142 + run + 0.044 * sn + (off + 0.004) * sn, k)
        });
        b.rides(&format!("{n} ~"), lens(0.010, 0.0006), f, 0.2, "quarter panel ~");
        b.rides(&format!("{n} reflector ~"), lens(-0.002, 0.0), Finish::Mirror, 0.05, "quarter panel ~");
    }
    let plan = [[3.472, 0.0], [3.470, 0.42], [3.460, 0.660], [3.436, 0.780], [3.376, 0.838], [3.250, 0.858], [3.100, 0.862]];
    let prof = [[-0.070, 0.660], [-0.016, 0.662], [-0.003, 0.652], [0.0, 0.632], [0.0, 0.606], [-0.009, 0.600], [-0.009, 0.584], [0.0, 0.578], [0.0, 0.548], [-0.009, 0.542], [-0.009, 0.526], [-0.002, 0.520], [-0.008, 0.494], [-0.030, 0.480], [-0.070, 0.478]];
    b.sheet("rear bumper", blade(&plan, &prof, -1.0).flipped().both().hem(0.003, 0.008, |_| true), Finish::Silver, 2.2, 13.0, &bar);
    b.sheet("rear bumper bracket ~", beam(&[at(3.230, 0.410, 0.552), at(3.34, 0.410, 0.558), at(3.456, 0.410, 0.562)], 0.012, 0.040), Finish::Under, 4.0, 2.6, &bar);
    // the plate sits in a dark well under a ledge
    let well: Vec<Vec3> = resample(&[on(-0.235, 0.755, 0.003), on(0.235, 0.755, 0.003), on(0.235, 0.915, 0.003), on(-0.235, 0.915, 0.003)], 160);
    b.rides("plate well", Mesh::grid(6, 20, |s, t| on(0.232 * (2.0 * t - 1.0), 0.758 + 0.154 * s, 0.0025)).with(&bead(&well, 0.006, 0.006, true)), Finish::Black, 0.4, "tailgate");
    b.rides("rear plate", boxed(on(0.0, 0.830, 0.008), [0.150, 0.054, 0.001], 0.001).with(&boxed(on(0.0, 0.830, 0.006), [0.156, 0.060, 0.002], 0.001)), Finish::White, 0.4, "tailgate");
    b.rides("tailgate handle", boxed(on(0.0, 0.938, 0.014), [0.250, 0.018, 0.016], 0.008).with(&turned(on(0.0, 0.722, 0.002), Vec3::NEG_Z, &[[0.0, 0.016], [0.010, 0.015], [0.012, 0.0]], 28)), Finish::Black, 0.5, "tailgate");
    let foot = lay(3.36, 0.0, 1.064, 0.0);
    let l: Vec<Vec3> = (0..=16).map(|i| { let (y, h) = (-0.030 - 0.380 * i as f32 / 16.0, 1.115 + 0.040 * i as f32 / 16.0); lay(back(h), y, h, 0.014) }).collect();
    b.rides("rear wiper", turned(foot, Vec3::new(0.0, 0.3, -1.0), &[[0.0, 0.019], [0.020, 0.016], [0.026, 0.0]], 24).with(&Mesh::tube(&l, 0.0045, 6)).with(&Mesh::tube(&path(&[foot - Vec3::Z * 0.020, l[9] - Vec3::Z * 0.010], 0.02), 0.0045, 8)), Finish::Black, 0.5, "tailgate");
    b.rides("tailgate hinges", [0.36f32, -0.36].iter().fold(Mesh::default(), |m, y| m.with(&boxed(lay(3.17, *y, 1.560, 0.004), [0.045, 0.006, 0.030], 0.004))), Finish::Black, 0.6, "roof");
    b.lump("tow bar", beam(&[at(3.330, -0.420, 0.440), at(3.330, 0.420, 0.440)], 0.030, 0.030).with(&boxed(at(3.400, 0.0, 0.440), [0.036, 0.036, 0.070], 0.004)).with(&rod(at(3.47, 0.0, 0.420), at(3.56, 0.0, 0.412), 0.016)).with(&blob(Vec3::splat(0.025)).moved(at(3.555, 0.0, 0.450))), Finish::Black, 13.0, "tow bar");
    b.rides("fuel flap", boxed(lay(2.890, 0.83, 0.880, 0.0), [0.003, 0.060, 0.058], 0.002), Finish::Paint, 0.2, "quarter panel left");
}

fn trim(b: &mut Bench) {
    for (n, u) in [("front door", 1.590f32), ("rear door", 2.335)] {
        b.stage = 6;
        let c = lay(u, 0.83, 0.990, 0.0);
        b.rides(&format!("{n} handle ~"), boxed(c, [0.004, 0.021, 0.066], 0.006).with(&boxed(c + Vec3::new(0.012, 0.004, -0.004), [0.007, 0.011, 0.052], 0.005)).with(&turned(c + Vec3::new(0.002, 0.0, -0.052), Vec3::X, &[[0.0, 0.010], [0.012, 0.009], [0.013, 0.0]], 20)), Finish::Black, 0.5, &format!("{n} ~"));
    }
    let c = at(0.905, 0.945, 1.145);
    b.rides("door mirror ~", boxed(Vec3::ZERO, [0.098, 0.060, 0.044], 0.020).turned(Quat::from_rotation_y(0.16)).moved(c).with(&boxed(at(0.850, 0.822, 1.112), [0.050, 0.030, 0.040], 0.014)), Finish::Black, 1.4, "front door ~");
    b.rides("door mirror glass ~", boxed(Vec3::ZERO, [0.086, 0.050, 0.002], 0.002).turned(Quat::from_rotation_y(0.16)).moved(c + Vec3::new(-0.007, 0.0, -0.044)), Finish::Mirror, 0.3, "front door ~");
    b.stage = 7;
    let mut w = Mesh::default();
    for (foot, reach) in [(0.520f32, -0.46f32), (-0.060, -0.46)] {
        let f = lay(0.600, foot, 1.085, 0.0);
        w.add(&turned(f, Vec3::Y, &[[0.0, 0.016], [0.020, 0.013], [0.026, 0.0]], 20));
        let l: Vec<Vec3> = (0..=20).map(|i| { let (y, h) = (foot + 0.05 + reach * i as f32 / 20.0, 1.142 + 0.0024 * i as f32); at(screen(y, h) - 0.024, y, h) }).collect();
        w.add(&Mesh::tube(&l, 0.0045, 6)).add(&Mesh::tube(&path(&[f + Vec3::Y * 0.020, l[10] + Vec3::new(0.0, 0.006, 0.010)], 0.02), 0.0045, 8));
    }
    b.rides("wipers", w, Finish::Black, 1.0, "screen frame");
    b.rides("cowl louvre", (0..29).fold(Mesh::default(), |m, i| m.with(&boxed(lay(0.578, 0.040 * (i as f32 - 14.0), 1.08, 0.0012), [0.013, 0.002, 0.009], 0.001))), Finish::Black, 0.3, "screen frame");
    b.rides("aerial", rod(lay(0.480, -0.755, 1.04, 0.0), at(0.530, -0.755, 1.640), 0.0018).with(&turned(lay(0.480, -0.755, 1.04, 0.0), Vec3::Y, &[[0.0, 0.016], [0.014, 0.010], [0.040, 0.005], [0.044, 0.0]], 24)), Finish::Black, 0.2, "front wing right");
    // the rack: a rail each side on feet, two bars across
    b.stage = 2;
    let y = 0.520;
    let line = path(&[lay(1.420, y, 1.60, 0.012), lay(1.500, y, 1.60, 0.050), lay(2.900, y, 1.60, 0.050), lay(3.000, y, 1.60, 0.012)], 0.05);
    let mut rail = Mesh::tube(&line, 0.0110, 14);
    for u in [1.440f32, 1.960, 2.460, 2.980] {
        rail.add(&boxed(lay(u, y, 1.60, 0.012), [0.022, 0.014, 0.060], 0.010));
        rail.add(&boxed(lay(u, y, 1.60, 0.032), [0.012, 0.018, 0.026], 0.008));
    }
    b.rides("roof rack rail ~", rail, Finish::Black, 1.8, "roof");
    let mut bars = Mesh::default();
    for u in [1.780f32, 2.640] {
        let l: Vec<Vec3> = (0..=16).map(|i| { let v = i as f32 / 8.0 - 1.0; at(u, y * v, 1.665 - 0.006 * v * v) }).collect();
        bars.add(&Mesh::sweep(&l, &[[-0.020, -0.006], [0.020, -0.006], [0.014, 0.008], [-0.014, 0.008]].map(Vec2::from), true, false, |_| Vec3::Y, |_| 1.0));
    }
    b.rides("roof rack bars", bars, Finish::Black, 2.0, "roof");
    let slats = (0..5).fold(Mesh::default(), |m, i| m.with(&boxed(lay(2.22, 0.095 * (i as f32 - 2.0), 1.60, 0.002), [0.010, 0.003, 0.700], 0.002)));
    b.rides("roof strips", slats, Finish::Black, 0.8, "roof");
}

/// The floor over the rear axle, with the step up to it.
fn deck(s: f32, t: f32) -> Vec3 {
    let u = 2.150 + 1.215 * s;
    let y = 0.735 * (2.0 * t - 1.0);
    at(u, y, 0.440 + (DECK - 0.440) * ease(2.165, 2.260, u) + 0.004 * ((y * 26.0).sin() * 3.0).clamp(-1.0, 1.0) * ease(2.28, 2.32, u))
}

fn shell(b: &mut Bench) {
    let mild = mild();
    LADDER.fit(b);
    HUT.fit(b);
    b.stage = 1;
    b.sheet("cargo floor", Mesh::grid(52, 62, deck), Finish::Under, 1.0, 14.0, &mild);
    b.sheet("apron ~", apron([-0.560, 0.590], [0.440, 0.500], [0.560, 0.940, 0.975], 0.735), Finish::Paint, 1.2, 9.0, &mild);
    b.sheet("front wheelhouse ~", wheel_box(-0.005, [0.480, 0.800], 0.440, [0.560, 0.800], 0.60), Finish::Under, 1.0, 4.5, &mild);
    b.sheet("radiator support", support(-0.545, 0.735, [0.480, 0.955], [0.400, 0.560, 0.905]).drop(|p| ((p.x.abs() - LAMP[0]).abs() - 0.080).max((p.y - LAMP[1]).abs() - 0.045)), Finish::Paint, 1.2, 7.0, &mild);
    b.sheet("rear wheelhouse ~", wheel_box(REAR, [0.520, 0.800], 0.440, [0.560, 0.800], 0.62), Finish::Paint, 1.0, 6.5, &mild);
    b.sheet("tail sill", beam(&[at(3.345, -0.740, 0.615), at(3.350, 0.0, 0.615), at(3.345, 0.740, 0.615)], 0.032, 0.032), Finish::Under, 1.4, 6.0, &metal(2.6e8, 4.0e8, 0.5));
}

fn works(b: &mut Bench) {
    b.stage = 4;
    let end = straight(b, at(-0.360, 0.0, 0.450), 6, 0.098, 0.440, 225.0, Finish::Black);
    LADDER.boxes(b, end, 0.450, 108.0);
    radiator(b, at(-0.475, 0.0, 0.735), [0.360, 0.180], 15.0);
    b.rides("radiator hoses", Mesh::tube(&path(&[at(-0.45, 0.22, 0.88), at(-0.38, 0.20, 0.88), at(-0.27, 0.07, 0.78)], 0.01), 0.021, 16).with(&Mesh::tube(&path(&[at(-0.45, -0.24, 0.60), at(-0.36, -0.20, 0.56), at(-0.29, -0.08, 0.55)], 0.01), 0.022, 16)), Finish::Rubber, 2.0, "radiator");
    battery(b, at(-0.320, -0.600, 0.850), 17.0);
    servo(b, at(0.595, 0.400, 0.860), 0.120);
    b.lump("heater box", boxed(at(0.690, -0.200, 0.810), [0.190, 0.130, 0.080], 0.03), Finish::Black, 8.0, "heater box");
    b.rides("washer bottle", boxed(at(0.360, -0.620, 0.860), [0.080, 0.080, 0.100], 0.022).with(&turned(at(0.330, -0.620, 0.938), Vec3::Y, &[[0.0, 0.026], [0.018, 0.026], [0.020, 0.0]], 24)), Finish::White, 2.5, "apron right");
    b.rides("air box", boxed(at(-0.260, 0.590, 0.850), [0.090, 0.075, 0.130], 0.022).with(&Mesh::tube(&path(&[at(-0.20, 0.52, 0.89), at(-0.10, 0.36, 0.92), at(0.0, 0.24, 0.90)], 0.01), 0.030, 18)), Finish::Black, 2.5, "apron left");
    b.stage = 3;
    steering_box(b, &LADDER, -0.340);
    exhaust(b, "left", &[at(0.190, 0.155, 0.520), at(0.310, 0.200, 0.400), at(0.62, 0.270, 0.320), at(1.40, 0.280, 0.320), at(2.05, 0.280, 0.340), at(2.35, 0.280, 0.500), at(2.576, 0.270, 0.520), at(2.80, 0.300, 0.470), at(3.02, 0.560, 0.420), at(3.44, 0.640, 0.420)], [1.45, 2.00], [0.105, 0.055]);
    b.stage = 4;
    b.lump("fuel tank", boxed(at(2.990, -0.060, 0.475), [0.290, 0.095, 0.180], 0.03).with(&Mesh::tube(&path(&[at(2.95, 0.20, 0.50), at(2.93, 0.50, 0.62), at(2.89, 0.765, 0.86)], 0.02), 0.024, 16)), Finish::Black, 62.0, "fuel tank");
    let (rim, dome) = steel_wheel(TYRE.bead, 0.089, 10, [0.015, 0.0175], 5);
    b.stage = 9;
    wheels(b, TYRE, REAR, [TRACK, TRACK], ["front axle", "rear axle"], (&rim, Finish::Silver, 8.5), (&dome, Finish::Black, 0.4), None, 13.0);
}

fn inside(b: &mut Bench) {
    let steel = metal(1.9e8, 3.2e8, 0.6);
    HUT.line(b, Finish::Carpet, [1.18, 3.02, 0.540]);
    b.stage = 5;
    b.rides("cargo carpet", Mesh::grid(50, 50, |s, t| deck(0.03 + 0.93 * s, 0.10 + 0.80 * t) + Vec3::Y * 0.012), Finish::Carpet, 4.0, "cargo floor");
    pair_of_seats(b, "front seat", 1.330, 0.365, 0.760, 0.440, 0.255, Finish::Cloth, 22.0);
    let (c, k) = bench_seat(2.020, 0.760, 0.48, 0.58, 0.655);
    let legs = [-0.50f32, 0.50].iter().flat_map(|y| [1.88f32, 2.12].map(|u| (*y, u))).fold(c, |m, (y, u)| m.with(&boxed(at(u, y, 0.535), [0.016, 0.092, 0.016], 0.003)));
    b.lump("rear seat cushion", legs, Finish::Cloth, 16.0, "rear seat");
    b.lump("rear seat back", k, Finish::Cloth, 14.0, "rear seat");
    b.stage = 6;
    casing(b, "front door casing", "front door ~", 0.762, [0.810, 1.635], [0.520, 1.060], 4.0);
    casing(b, "rear door casing", "rear door ~", 0.762, [1.725, 2.245], [0.640, 1.060], 3.0);
    b.rides("tailgate casing", Mesh::grid(30, 60, |s, t| { let (y, h) = (0.540 * (2.0 * t - 1.0), 0.715 + 0.320 * s); at(tail(h) - 0.046 + 0.003 * (h * 120.0).sin().max(0.0), y, h) }), Finish::Black, 2.0, "tailgate frame");
    b.rides("cargo casing ~", Mesh::grid(20, 40, |s, t| at(2.560 + 0.700 * t, 0.742 - 0.010 * s, 0.830 + 0.215 * s)), Finish::Black, 1.5, "rear wheelhouse ~");
    b.stage = 5;
    // a flat-topped dash: wood round the dials, a tall stack in the middle, a locker on the right
    let line = crate::shape::Curve::new(&[[0.680, 1.066], [0.780, 1.080], [0.900, 1.078], [0.965, 1.062], [0.985, 1.035], [0.982, 0.960], [0.990, 0.880], [0.985, 0.800], [0.955, 0.740], [0.900, 0.700], [0.820, 0.690]]);
    b.sheet("dash", Mesh::grid(64, 110, |s, t| {
        let [u, h] = line.at(line.len() * s);
        at(u, 0.750 * (2.0 * t - 1.0), h)
    }), Finish::Black, 1.4, 14.0, &steel);
    let plate = |y: [f32; 2], h: [f32; 2], d: f32| Mesh::grid(30, 50, move |s, t| {
        let e = ((1.0 - (2.0 * s - 1.0).powi(12)) * (1.0 - (2.0 * t - 1.0).powi(12))).max(0.0).powf(0.4);
        at(0.986 + d * e, y[0] + (y[1] - y[0]) * t, h[0] + (h[1] - h[0]) * s)
    });
    b.rides("dash wood", plate([0.170, 0.640], [0.880, 1.040], 0.012).with(&plate([-0.130, 0.140], [0.760, 1.040], 0.016)), Finish::Wood, 1.0, "dash");
    b.rides("dash insets", plate([0.225, 0.560], [0.905, 1.025], 0.017).with(&plate([-0.110, 0.120], [0.955, 1.020], 0.020)).with(&plate([-0.110, 0.120], [0.880, 0.940], 0.021)).with(&plate([-0.110, 0.120], [0.780, 0.862], 0.020)), Finish::Black, 0.8, "dash");
    let mut d = Dials::new();
    for (y, h, r, turn) in [(0.480f32, 0.965f32, 0.048f32, -1.7f32), (0.370, 0.965, 0.048, -1.9), (0.280, 0.990, 0.021, 0.3), (0.280, 0.940, 0.021, -0.4), (0.537, 0.990, 0.018, 0.4)] {
        d.add(at(1.005, y, h), Vec3::NEG_Z, r, turn);
    }
    d.fit(b, "dash");
    let mut vents = Mesh::default();
    for (y, h) in [(0.005f32, 0.988f32), (0.680, 0.985), (-0.670, 0.985)] {
        for i in 0..5 {
            vents.add(&boxed(at(1.004, y, h - 0.022 + 0.011 * i as f32), [if y.abs() > 0.5 { 0.042 } else { 0.100 }, 0.0025, 0.007], 0.001));
        }
    }
    b.rides("air vents", vents, Finish::Under, 0.4, "dash");
    b.rides("wireless", boxed(at(1.006, 0.005, 0.910), [0.090, 0.024, 0.008], 0.004).with(&turned(at(1.012, 0.076, 0.910), Vec3::NEG_Z, &[[0.0, 0.010], [0.014, 0.009], [0.015, 0.0]], 20)).with(&turned(at(1.012, -0.066, 0.910), Vec3::NEG_Z, &[[0.0, 0.010], [0.014, 0.009], [0.015, 0.0]], 20)), Finish::Under, 1.0, "dash");
    let mut keys = Mesh::default();
    for y in [0.070f32, 0.005, -0.060] {
        keys.add(&turned(at(1.005, y, 0.822), Vec3::NEG_Z, &[[0.0, 0.017], [0.012, 0.016], [0.016, 0.0]], 24));
    }
    for h in [1.010f32, 0.975, 0.940] {
        keys.add(&boxed(at(1.000, 0.605, h), [0.016, 0.010, 0.006], 0.003));
    }
    b.rides("switches", keys, Finish::Under, 0.4, "dash");
    let lid: Vec<Vec3> = resample(&[at(0.990, -0.180, 0.865), at(0.990, -0.600, 0.865), at(0.986, -0.600, 1.010), at(0.986, -0.180, 1.010)], 160);
    b.rides("locker", bead(&lid, 0.0030, 0.0030, true).with(&boxed(at(0.988, -0.390, 0.975), [0.028, 0.012, 0.006], 0.003)), Finish::Under, 0.6, "dash");
    helm(b, at(1.130, 0.365, 1.010), Vec3::new(0.0, 0.46, -0.89), 0.190, 0.0140, &[-1.75, 1.75, PI - 0.45, PI + 0.45], at(0.660, 0.365, 0.720), at(-0.280, 0.320, 0.560), Finish::Black);
    pedals(b, 0.800, 0.600, &[[0.250, 0.026], [0.385, 0.052]], "bulkhead");
    // a console with a shifter, cups and an armrest between the seats
    let box_ = boxed(at(1.480, 0.0, 0.680), [0.090, 0.090, 0.190], 0.020).with(&boxed(at(1.130, 0.0, 0.625), [0.085, 0.045, 0.200], 0.018));
    b.rides("console", box_, Finish::Black, 4.0, "front floor");
    let cups = [0.036f32, -0.040].iter().fold(Mesh::default(), |m, y| m.with(&turned(at(1.235, *y, 0.668), Vec3::Y, &[[0.0, 0.0], [0.001, 0.030], [0.010, 0.032], [0.012, 0.036], [0.010, 0.038], [0.0, 0.038]], 32)));
    b.rides("cup rings", cups, Finish::Under, 0.2, "console");
    b.rides("levers", lever(at(1.080, 0.022, 0.660), at(1.110, 0.022, 0.800)).with(&lever(at(1.060, -0.045, 0.660), at(1.075, -0.045, 0.760))), Finish::Black, 1.2, "front floor");
    b.stage = 6;
    for (n, u, seat_u) in [("front belt ~", 1.680f32, 1.490f32), ("rear belt ~", 2.430, 2.23)] {
        belt(b, n, HUT.within(u, 1.390, 0.080), at(seat_u, 0.560, 0.840), HUT.within(if u < 2.0 { u } else { 2.36 }, if u < 2.0 { 0.600 } else { 0.840 }, 0.085), if u < 2.0 { "centre post ~" } else { "rear post ~" });
    }
    b.rides("mirror", boxed(at(1.120, 0.0, 1.440), [0.115, 0.032, 0.012], 0.010).with(&rod(at(1.105, 0.0, 1.46), at(1.080, 0.0, 1.530), 0.006)), Finish::Black, 0.4, "roof");
    let mut visors = Mesh::default();
    for s in [1.0f32, -1.0] {
        visors.add(&boxed(Vec3::ZERO, [0.200, 0.080, 0.010], 0.009).turned(Quat::from_rotation_x(-1.15)).moved(at(1.235, 0.330 * s, 1.518)));
    }
    b.rides("sun visors", visors, Finish::Lining, 0.8, "roof");
    let handle = |u: f32| Mesh::tube(&path(&[at(u - 0.10, 0.630, 1.500), at(u - 0.08, 0.595, 1.475), at(u + 0.08, 0.595, 1.475), at(u + 0.10, 0.630, 1.500)], 0.01), 0.009, 12);
    b.rides("grab handles ~", handle(1.42).with(&handle(2.10)), Finish::Black, 0.4, "roof rail ~");
    b.rides("cargo lamp", blob(Vec3::new(0.050, 0.014, 0.030)).moved(at(2.75, 0.0, 1.535)), Finish::LampGlass, 0.1, "roof");
}

fn joints(b: &mut Bench) {
    for (x, y, reach, kn) in [
        ("screen frame", "scuttle box", 0.12, 8.0), ("screen frame", "screen post ~", 0.12, 8.0), ("screen frame", "roof", 0.05, 7.0), ("screen frame", "screen header", 0.12, 6.0),
        ("quarter panel ~", "roof", 0.04, 7.0), ("quarter panel ~", "rear post ~", 0.09, 7.0), ("quarter panel ~", "tail post ~", 0.09, 7.0), ("quarter panel ~", "rear wheelhouse ~", 0.06, 7.0),
        ("tail post ~", "tail sill", 0.12, 9.0), ("tail sill", "cargo floor", 0.06, 8.0), ("tail sill", "quarter panel ~", 0.09, 7.0), ("tail sill", "tail panel", 0.09, 6.0),
        ("rear wheelhouse ~", "cargo floor", 0.06, 7.0), ("cargo floor", "front floor", 0.05, 9.0), ("cargo floor", "sill ~", 0.09, 8.0), ("rear wheelhouse ~", "rear post ~", 0.09, 7.0),
        ("front wing ~", "nose panel", 0.03, 6.0), ("nose panel", "radiator support", 0.09, 6.0), ("nose panel", "grille", 0.05, 2.5), ("front wheelhouse ~", "apron ~", 0.06, 7.0), ("front wheelhouse ~", "front wing ~", 0.07, 6.0),
        ("apron ~", "bulkhead", 0.06, 8.0), ("radiator support", "apron ~", 0.07, 7.0), ("hood frame", "hood", 0.03, 4.0), ("tailgate frame", "tailgate", 0.035, 5.0),
        // the rails are welded to the body all along
        ("front floor", "frame rail ~", 0.05, 14.0), ("cargo floor", "frame rail ~", 0.07, 12.0), ("apron ~", "frame horn ~", 0.07, 11.0), ("bulkhead", "frame rail ~", 0.07, 11.0), ("radiator support", "frame horn ~", 0.06, 10.0),
    ] {
        b.weld(x, y, reach, 0.045, kn);
    }
    b.weld("front wing ~", "apron ~", 0.09, 0.15, 7.0);
    b.weld("front wing ~", "screen frame", 0.04, 0.10, 6.0);
    b.bolt("front wing ~", "hinge post ~", at(0.712, 0.800, 0.580), 14.0);
    b.bolt("front wing ~", "hinge post ~", at(0.712, 0.800, 0.960), 14.0);
    for d in [-0.026, 0.026] {
        b.bolt("front bumper bracket ~", "frame horn ~", at(-0.580, 0.400, 0.503 + d), 28.0);
        b.bolt("front bumper bracket ~", "front bumper", at(-0.716, 0.400, 0.556 + d), 20.0);
        b.bolt("rear bumper bracket ~", "frame rail ~", at(3.270, 0.410, 0.552 + d), 28.0);
        b.bolt("rear bumper bracket ~", "rear bumper", at(3.460, 0.410, 0.562 + d), 20.0);
    }
    for d in [0.0, 0.05] {
        b.bolt("hood frame", "scuttle box", at(0.560 + d, 0.50, 1.040), 10.0);
    }
    b.bolt_once("hood frame", "radiator support", at(-0.545, 0.0, 0.955), 7.0);
    for h in [0.620, 0.930] {
        b.bolt("front door ~", "hinge post ~", at(0.745, 0.805, h), 36.0);
        b.bolt("rear door ~", "centre post ~", at(1.700, 0.805, h), 34.0);
    }
    b.bolt("front door ~", "centre post ~", at(1.660, 0.805, 0.960), 26.0);
    b.bolt("rear door ~", "rear post ~", at(2.420, 0.805, 0.960), 26.0);
    b.bolt("tailgate", "rear header", at(3.140, 0.360, 1.535), 20.0);
    b.bolt("tailgate", "tail sill", at(3.375, 0.300, 0.690), 22.0);
    b.bolt("tailgate", "tail post ~", at(3.260, 0.610, 1.080), 8.0);
    b.bolt("engine block", "engine crossmember", at(0.060, 0.110, 0.440), 70.0);
    b.bolt_once("transfer case", "gearbox crossmember", at(1.090, 0.0, 0.380), 60.0);
    b.bolt("radiator", "radiator support", at(-0.510, 0.370, 0.850), 6.0);
    b.bolt("radiator", "radiator support", at(-0.510, 0.370, 0.620), 6.0);
    for u in [-0.40, -0.24] {
        b.bolt_once("battery", "apron right", at(u, -0.530, 0.800), 8.0);
    }
    for y in [0.33, 0.47] {
        b.bolt_once("brake booster", "bulkhead", at(0.600, y, 0.860), 9.0);
    }
    for y in [-0.32, -0.08] {
        b.bolt_once("heater box", "bulkhead", at(0.610, y, 0.810), 6.0);
    }
    b.bolt("fuel tank", "frame rail ~", at(2.990, 0.350, 0.540), 14.0);
    b.bolt("tow bar", "frame rail ~", at(3.290, 0.410, 0.490), 26.0);
    b.bolt_once("silencer left", "frame rail left", at(1.600, 0.380, 0.350), 3.0);
    b.bolt_once("silencer left", "frame rail left", at(1.920, 0.380, 0.350), 3.0);
    b.bolt_once("tail pipe left", "frame rail left", at(2.930, 0.440, 0.500), 2.0);
    for u in [1.880, 2.120] {
        b.bolt("rear seat cushion", "front floor", at(u, 0.500, 0.445), 14.0);
    }
    b.weld("dash", "scuttle box", 0.14, 0.16, 7.0);
    b.bolt("dash", "hinge post ~", at(0.800, 0.755, 0.980), 9.0);
    b.bolt_once("steering column", "dash", at(0.985, 0.365, 0.920), 8.0);
    b.bolt_once("steering column", "bulkhead", at(0.610, 0.365, 0.700), 6.0);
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
