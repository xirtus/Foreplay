// SPDX-License-Identifier: MPL-2.0
//! Loden: a tall four-wheel drive from the Alps, folded from flat sheets. Black arches with
//! corners in them, hinges on the outside, an upright glass box over a strong ladder frame, and
//! its spare wheel on the back door.

use crate::kit::{Bench, Car, Drives, Finish, Piece, Trim, Tyre, at, blob, boxed, metal, resample, rod, turned};
use crate::outfit::{Dials, Sprung, battery, casing, corners, exhaust, helm, pedals, radiator, round_lamp, servo, settle, skin_of, smooth_min, wheel_box, wheels};
use crate::ranch::{Hut, Ladder, apron, belt, button_lamp, lever, pair_of_seats, pane, slats, steering_box, straight, support};
use crate::rig::Fix;
use crate::shape::{Mesh, ease, path};
use crate::works::{bead, beam, bench_seat, blade, glide, smooth_max, steel_wheel};
use bevy_math::{Quat, Vec2, Vec3};

pub const CAR: Car = Car {
    name: "loden",
    trim: Trim { paint: [0.115, 0.330, 0.500], second: [0.030, 0.032, 0.035], metal: 0.0, seats: [0.150, 0.175, 0.215], carpet: [0.060, 0.062, 0.068] },
    weighs: 1995.0,
    drives: Drives { low: false, top_speed: 41.0, to_sixty: 14.5, grip: 0.80, front_drive: 0.5, redline_rpm: 6000.0, drag_area: 1.55, spring: 46_000.0 },
    make,
};

const REAR: f32 = 2.850;
const TRACK: f32 = 1.425;
const TYRE: Tyre = Tyre { r: 0.374, wide: 0.222, bead: 0.2035, hub: 0.362, blocks: true };
const GAP: f32 = 0.0030;
/// The line under the windows, and the gutter over them.
const BELT: f32 = 1.165;
const GUTTER: f32 = 1.788;
const HEM: f32 = 0.510;

const LADDER: Ladder = Ladder {
    rail: &[[-0.640, 0.400, 0.600], [-0.42, 0.396, 0.604], [-0.22, 0.408, 0.628], [0.02, 0.396, 0.636], [0.42, 0.415, 0.585], [0.80, 0.440, 0.560], [2.10, 0.440, 0.560], [2.45, 0.420, 0.600], [2.85, 0.400, 0.625], [3.20, 0.400, 0.600], [3.520, 0.400, 0.595]],
    half: [0.032, 0.056],
    mm: 3.2,
    kg: 58.0,
    horn: [0.300, 2.0],
    cross: &[("nose crossmember", -0.590, 0.0), ("engine crossmember", 0.215, 0.110), ("gearbox crossmember", 1.330, 0.060), ("axle crossmember", 2.480, 0.0), ("tail crossmember", 3.470, 0.0)],
    tyre: TYRE,
    base: REAR,
    track: [TRACK, TRACK],
    gear: [-0.240, -0.120],
    discs: [true, false],
    sprung: [Sprung::Coils { y: 0.500, top: 0.760 }, Sprung::Coils { y: 0.500, top: 0.770 }],
    axle_kg: [96.0, 88.0],
    transfer: [1.130, 0.500],
    portal: 0.0,
};

const HUT: Hut = Hut {
    skin: whole,
    floor: [0.615, 3.480, 0.735, 0.668],
    hump: 0.150,
    bulkhead: [0.600, 0.735, 0.660, 1.170],
    sill: [0.752, 0.545],
    sill_run: [0.655, 2.360],
    posts: &[
        ("hinge post", 0.044, &[[0.700, 0.545], [0.700, 1.150]]),
        ("screen post", 0.020, &[[0.715, 1.110], [0.745, 1.250], [0.890, 1.520], [1.030, 1.775]]),
        ("centre post", 0.036, &[[1.670, 0.545], [1.670, 1.780]]),
        ("rear post", 0.036, &[[2.290, 0.545], [2.540, 0.830], [2.545, 1.150], [2.510, 1.780]]),
        ("tail post", 0.030, &[[3.450, 0.690], [3.455, 1.150], [3.340, 1.770]]),
    ],
    rail: &[[1.020, 1.790], [2.200, 1.800], [3.350, 1.790]],
    bows: &[("screen header", 1.040, 0.600), ("roof bow 1", 1.670, 0.615), ("roof bow 2", 2.520, 0.615), ("rear header", 3.320, 0.600)],
    roof: 1.885,
    deep: [0.046, 0.018],
    steel: [2.6e8, 4.0e8],
};

/// Behind the front axle, out from the middle, above the road.
fn q(p: Vec3) -> Vec3 {
    Vec3::new(-p.z, p.x.abs(), p.y)
}

/// Where the raised middle of the hood ends.
fn edge(u: f32) -> f32 {
    0.555 + 0.100 * ((u + 0.60) / 1.20).clamp(0.0, 1.1)
}

fn top(u: f32, y: f32) -> f32 {
    let wing = glide(&[[-0.62, 1.098], [-0.50, 1.108], [0.64, 1.150], [0.80, BELT], [4.0, BELT]], u);
    let hood = glide(&[[-0.62, 1.140], [-0.54, 1.158], [-0.30, 1.180], [0.60, 1.258], [0.80, 1.262], [4.0, 1.262]], u) - 0.010 * (y / 0.6).powi(2);
    let e = edge(u);
    // two shallow ribs pressed along it
    let rib = 0.006 * ease(0.040, 0.022, (y - 0.36 * e / 0.6).abs()) * ease(-0.50, -0.36, u);
    wing + (hood + rib - wing) * ease(e + 0.028, e - 0.020, y)
}

fn side(h: f32) -> f32 {
    // folds at the belt and low on the doors keep the flat sheets stiff
    glide(&[[0.40, 0.774], [0.56, 0.786], [0.690, 0.792], [0.704, 0.798], [0.90, 0.801], [1.118, 0.801], [1.132, 0.7955], [1.20, 0.793]], h)
}

fn nose(h: f32) -> f32 {
    glide(&[[0.50, -0.590], [0.80, -0.600], [1.05, -0.594], [1.16, -0.580]], h)
}

fn tail(h: f32) -> f32 {
    glide(&[[0.50, 3.500], [0.62, 3.512], [1.06, 3.556], [1.12, 3.556], [1.24, 3.526]], h)
}

fn lower(p: Vec3) -> f32 {
    let v = q(p);
    let e = 0.004;
    let slope = (top(v.x, v.y + e) - top(v.x, v.y - e)) / (2.0 * e);
    let lid = smooth_max((v.z - top(v.x, v.y)) / (1.0 + slope * slope).sqrt(), v.y - side(v.z), 0.030);
    smooth_max(smooth_max(lid, nose(v.z) - v.x, 0.038), v.x - tail(v.z), 0.040)
}

fn screen(y: f32, h: f32) -> f32 {
    0.640 + 0.552 * (h.max(1.05) - 1.230) + 0.035 * (y / 0.70).powi(4)
}

fn back(h: f32) -> f32 {
    3.526 - 0.178 * (h.max(1.05) - 1.230)
}

fn flank(h: f32) -> f32 {
    0.793 - 0.146 * (h.max(1.05) - 1.170)
}

fn cabin(p: Vec3) -> f32 {
    let v = q(p);
    let (u, y) = (v.x, v.y.min(0.90));
    let roof = glide(&[[0.80, 1.780], [0.97, 1.822], [1.20, 1.866], [1.60, 1.886], [2.60, 1.886], [3.20, 1.868], [3.45, 1.838]], u) - 0.030 * (y / 0.64).powf(2.6);
    let lid = smooth_max((v.z - roof) * 0.98, (y - flank(v.z)) * 0.99, 0.058);
    let front = smooth_max(lid, (screen(y, v.z) - u) * 0.875, 0.040);
    smooth_max(front, (u - back(v.z)) * 0.985, 0.040)
}

fn whole(p: Vec3) -> f32 {
    if p.y < 1.0 { lower(p) } else { smooth_min(lower(p), cabin(p), 0.010) }
}

const FRONT_ARCH: [[f32; 2]; 6] = [[-0.485, 0.20], [-0.425, 0.560], [-0.290, 0.795], [0.250, 0.795], [0.395, 0.590], [0.500, 0.20]];
const REAR_ARCH: [[f32; 2]; 6] = [[2.345, 0.20], [2.425, 0.530], [2.620, 0.800], [3.120, 0.800], [3.250, 0.600], [3.330, 0.20]];

fn arch(p: Vec3) -> f32 {
    let v = q(p);
    if v.y < 0.50 { return 0.2; }
    let w = Vec2::new(v.x, v.z);
    corners(w, &FRONT_ARCH, 0.028).min(corners(w, &REAR_ARCH, 0.028))
}

fn hem_line(u: f32) -> f32 {
    glide(&[[-0.62, 0.640], [-0.44, 0.600], [0.45, HEM], [2.30, HEM], [3.28, 0.610], [3.60, 0.615]], u)
}

fn wind(p: Vec3) -> f32 {
    let v = q(p);
    corners(Vec2::new(v.y, v.z), &[[-0.5, 1.300], [0.695, 1.300], [0.632, 1.735], [-0.5, 1.735]], 0.024).max(v.x - screen(v.y, v.z) - 0.050)
}

fn side_glass(p: Vec3, grow: f32) -> [f32; 3] {
    let v = q(p);
    let w = Vec2::new(v.x, v.z);
    let r = 0.018 + grow;
    [
        corners(w, &[[0.872, 1.275], [1.092, 1.718], [1.560, 1.718], [1.560, 1.275]], r),
        corners(w, &[[1.790, 1.275], [1.790, 1.718], [2.400, 1.718], [2.420, 1.275]], r),
        corners(w, &[[2.655, 1.268], [2.600, 1.712], [3.320, 1.712], [3.405, 1.268]], r),
    ].map(|d| d.max(0.45 - v.y))
}

fn rear_light(p: Vec3) -> f32 {
    let v = q(p);
    corners(Vec2::new(v.y, v.z), &[[-0.4, 1.262], [0.490, 1.262], [0.470, 1.690], [-0.4, 1.690]], 0.030).max(3.2 - v.x)
}

/// Where the front door starts: upright below the glass, then along the screen.
fn fore(h: f32) -> f32 {
    glide(&[[0.40, 0.655], [1.165, 0.655], [1.215, 0.722], [1.80, 1.046]], h)
}

const MID: f32 = 1.668;

fn aft(h: f32) -> f32 {
    glide(&[[0.45, 2.225], [0.51, 2.262], [0.80, 2.500], [0.850, 2.532], [0.92, 2.542], [1.20, 2.542], [1.80, 2.500]], h)
}

fn hood(p: Vec3) -> f32 {
    let v = q(p);
    (v.y - edge(v.x) - 0.034).max(v.x - 0.545).max(1.092 - v.z)
}

fn gate(p: Vec3) -> f32 {
    let v = q(p);
    corners(Vec2::new(v.y, v.z), &[[-0.6, 0.690], [0.640, 0.690], [0.640, 1.160], [0.575, 1.745], [-0.6, 1.745]], 0.014).max(3.25 - v.x)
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
    let skin = skin_of(whole, at(3.62, 0.0, 0.46), at(-0.65, 0.84, 1.93), 0.017, 0.0005);
    let all = |p: Vec3| side_glass(p, 0.0).into_iter().fold(9.0, f32::min);
    let glass = skin.clone();
    let s = skin.drop(|p| p.y - hem_line(-p.z)).drop(arch).drop(wind).drop(all).drop(rear_light);

    b.stage = 5;
    pane(b, "windscreen", &glass.keep(|p| wind(p) + 0.004), true, true, 14.0, [0.013, 0.008], "screen frame");
    pane(b, "rear window", &glass.keep(|p| rear_light(p) + 0.004), true, false, 7.0, [0.013, 0.008], "tailgate");
    for (i, (n, on, kg)) in [("front door glass ~", "front door ~", 4.6f32), ("rear door glass ~", "rear door ~", 4.8), ("side window ~", "quarter panel ~", 6.0)].into_iter().enumerate() {
        b.stage = 6;
        pane(b, n, &glass.keep(|p| side_glass(p, 0.0)[i] + 0.004), false, false, kg, [0.011, 0.007], on);
    }
    b.rides("glass divider ~", beam(&[1.285f32, 1.50, 1.712].map(|h| lay(1.190, flank(h), h, -0.004)), 0.007, 0.007), Finish::Black, 0.4, "front door ~");

    let (lid, s) = (s.keep(|p| hood(p) + GAP), s.drop(|p| hood(p) - GAP));
    let (door, s) = (s.keep(|p| gate(p) + GAP), s.drop(|p| gate(p) - GAP));
    b.stage = 2;
    let (roof, s) = (s.keep(|p| GUTTER - p.y), s.drop(|p| GUTTER - p.y));
    b.sheet("roof", fold(roof, 0.002, 0.012).both(), Finish::Paint, 1.0, 26.0, &mild);
    // between the hood and the glass, and up both sides of the glass
    let ahead = |p: Vec3, d: f32| -p.z - fore(p.y) + d;
    let brow = |p: Vec3| (BELT + 0.010 - p.y).max(ahead(p, GAP));
    b.sheet("screen frame", fold(s.keep(|p| brow(p).max(0.560 + p.z)), 0.002, 0.012).both(), Finish::Paint, 1.1, 9.0, &mild);
    let s = s.drop(|p| brow(p).max(0.560 + p.z) - GAP * 0.2);
    b.stage = 7;
    let prow = |p: Vec3| (-p.z + 0.548).max(p.x.abs() - 0.755);
    b.sheet("nose panel", fold(s.keep(|p| prow(p) + GAP), 0.002, 0.014).drop(|p| (p.x.abs() - 0.440).max(0.700 - p.y).max(p.y - 1.055)).drop(|p| Vec2::new(p.x - 0.612, p.y - 0.892).length() - 0.094).both(), Finish::Paint, 1.1, 5.0, &mild);
    let wing = s.keep(|p| ahead(p, GAP).max(GAP - prow(p)).max(0.5 - p.x.abs()));
    b.sheet("front wing ~", fold(wing, 0.0020, 0.016), Finish::Paint, 1.0, 11.0, &mild);
    b.stage = 6;
    let doors = s.keep(|p| (HEM + 0.004 - p.y).max(GAP - ahead(p, 0.0)).max(-p.z - aft(p.y) + GAP).max(0.45 - p.x.abs()));
    b.sheet("front door ~", fold(doors.keep(|p| -p.z - MID + GAP), 0.0020, 0.024), Finish::Paint, 1.0, 21.0, &mild);
    b.sheet("rear door ~", fold(doors.keep(|p| MID + GAP + p.z), 0.0020, 0.024), Finish::Paint, 1.0, 17.0, &mild);
    b.stage = 2;
    let behind = s.keep(|p| aft(p.y) + GAP + p.z);
    b.sheet("quarter panel ~", fold(behind.keep(|p| 0.300 - p.x.abs()), 0.0020, 0.016), Finish::Paint, 1.0, 18.0, &mild);
    b.sheet("tail panel", behind.keep(|p| p.x.abs() - 0.304).both(), Finish::Paint, 1.1, 2.0, &mild);
    b.weld("tail panel", "quarter panel ~", 0.03, 0.03, 8.0);

    b.stage = 9;
    b.sheet("hood", fold(lid.clone(), 0.0020, 0.014).both(), Finish::Paint, 1.0, 15.0, &mild);
    let brace = |p: Vec3| {
        let v = q(p);
        (-(hood(p) + 0.080)).min((v.y - 0.44 * ((v.x + 0.02) / 0.50).abs()).abs() - 0.040).max(hood(p) + 0.016)
    };
    b.sheet("hood frame", lid.offset(-0.018).keep(brace).hem(0.004, 0.006, |p| p.x.abs() > 1e-4).both(), Finish::Under, 0.8, 7.0, &mild);
    b.stage = 6;
    b.sheet("tailgate", fold(door.clone(), 0.0020, 0.020).both(), Finish::Paint, 1.0, 15.0, &mild);
    b.sheet("tailgate frame", door.offset(-0.020).keep(|p| (-(gate(p) + 0.075)).min(-(rear_light(p).abs() - 9.0)).max(gate(p) + 0.014).min(((p.y - 0.93).abs() - 0.050).max(gate(p) + 0.014))).hem(0.004, 0.008, |p| p.x.abs() > 1e-4).both(), Finish::Under, 1.2, 9.0, &mild);

    // black arches with corners in them
    b.stage = 7;
    let lip = [[-0.036, -0.012], [-0.036, 0.030], [-0.022, 0.044], [0.022, 0.044], [0.036, 0.030], [0.036, -0.012]].map(Vec2::from);
    let flare = |k: &[[f32; 2]]| {
        let l = resample_open(&k.iter().map(|w| Vec2::from(*w)).collect::<Vec<_>>(), 0.055);
        Mesh::sweep(&l.into_iter().map(|w| at(w.x, side(w.y), w.y)).collect::<Vec<_>>(), &lip, true, false, |_| Vec3::X, |_| 1.0)
    };
    b.rides("front arch flare ~", flare(&[[-0.535, 0.470], [-0.480, 0.585], [-0.325, 0.862], [0.278, 0.862], [0.440, 0.630], [0.520, 0.440]]), Finish::Black, 1.6, "front wing ~");
    b.stage = 2;
    b.rides("rear arch flare ~", flare(&[[2.300, 0.440], [2.375, 0.560], [2.585, 0.866], [3.148, 0.866], [3.295, 0.640], [3.345, 0.560]]), Finish::Black, 1.6, "quarter panel ~");
    // a rubbing strip along the widest line, broken at every gap
    for (n, a, z, on, stage) in [("wing", -0.555f32, 0.645f32, "front wing ~", 7), ("front door", 0.668, 1.655, "front door ~", 6), ("rear door", 1.682, 2.528, "rear door ~", 6), ("quarter", 2.555, 3.500, "quarter panel ~", 2)] {
        b.stage = stage;
        let l: Vec<Vec3> = (0..=30).map(|i| at(a + (z - a) * i as f32 / 30.0, 0.802, 0.965)).collect();
        b.rides(&format!("{n} strip ~"), Mesh::sweep(&l, &[[-0.021, -0.002], [-0.021, 0.006], [-0.012, 0.013], [-0.004, 0.009], [0.004, 0.009], [0.012, 0.013], [0.021, 0.006], [0.021, -0.002]].map(Vec2::from), true, false, |_| Vec3::X, |_| 1.0), Finish::Black, 0.4, on);
    }
    b.stage = 2;
    b.rides("sill cover ~", beam(&[at(0.500, 0.792, 0.462), at(1.40, 0.792, 0.462), at(2.330, 0.792, 0.462)], 0.026, 0.036), Finish::Black, 3.0, "sill ~");
    // the gutter runs round the roof
    let drip: Vec<Vec3> = path(&[at(0.985, 0.62, 1.790), at(1.040, 0.70, 1.793), at(1.30, 0.70, 1.796), at(3.30, 0.70, 1.796), at(3.40, 0.68, 1.790)], 0.03).into_iter().map(|p| settle(&cabin, p, 0.006)).collect();
    b.rides("gutter ~", Mesh::sweep(&drip, &[[-0.004, -0.012], [0.010, -0.010], [0.012, 0.002], [0.007, 0.002], [0.005, -0.004], [-0.004, -0.004]].map(Vec2::from), true, false, |_| Vec3::Y, |_| 1.0).with(&bead(&drip, 0.007, 0.005, false)), Finish::Black, 0.8, "roof");
}

/// A bent line walked in even steps, its corners rounded by `r`.
fn resample_open(k: &[Vec2], r: f32) -> Vec<Vec2> {
    let mut l = vec![k[0]];
    for w in k.windows(3) {
        let (a, c) = ((w[0] - w[1]).normalize() * r, (w[2] - w[1]).normalize() * r);
        for i in 0..=6 {
            let t = i as f32 / 6.0;
            l.push(w[1] + a * (1.0 - t) * (1.0 - t) + c * t * t);
        }
    }
    l.push(k[k.len() - 1]);
    l
}

fn face(b: &mut Bench) {
    let bar = metal(3.1e8, 4.7e8, 0.6);
    b.stage = 8;
    let on = |y: f32, h: f32, d: f32| at(nose(h) - d, y, h);
    // one black mask from wing to wing: slats in the middle, a square plate round each lamp
    let mut m = slats(|y, h| on(y, h, 0.012), 0.445, 0.700, 1.058, 9, 0.0135, 0.012);
    m.add(&bead(&resample(&[on(-0.462, 0.690, 0.016), on(0.462, 0.690, 0.016), on(0.462, 1.068, 0.016), on(-0.462, 1.068, 0.016)], 200), 0.012, 0.012, true));
    for y in [-0.225f32, 0.225] {
        m.add(&beam(&[on(y, 0.695, 0.004), on(y, 1.062, 0.004)], 0.005, 0.006));
    }
    b.caged("grille", m, Mesh::grid(16, 34, |s, t| on(0.46 * (2.0 * t - 1.0), 0.690 + 0.378 * s, 0.010)), Finish::Black, 1.4, 4.0, &crate::farm::plastic());
    let ring = |p: Vec3| Vec2::new(p.x - 0.612, p.y - 0.892).length() - 0.098;
    let plate = Mesh::grid(48, 46, |s, t| {
        let (y, h) = (0.474 + 0.330 * t, 0.660 + 0.410 * s);
        // round the corner of the wing, and dished toward the lamp
        let wrap = 0.110 * ease(0.715, 0.830, y).powi(2);
        let dish = 0.016 * ease(0.150, 0.100, Vec2::new(y - 0.612, h - 0.892).length());
        at(nose(h) - 0.012 + wrap + dish, y.min(0.8015), h)
    });
    b.sheet("lamp plate ~", plate.drop(ring).hem(0.003, 0.010, |_| true), Finish::Black, 2.0, 0.9, &crate::farm::plastic());
    round_lamp(b, "headlamp", on(0.612, 0.892, -0.004), Vec3::Z, 0.092, "nose panel");
    // slots under the grille
    b.rides("lower grille", slats(|y, h| on(y, h, 0.004), 0.40, 0.645, 0.690, 2, 0.008, 0.006), Finish::Black, 0.5, "nose panel");
    let plan = [[-0.735, 0.0], [-0.737, 0.40], [-0.733, 0.640], [-0.705, 0.770], [-0.640, 0.822], [-0.520, 0.836]];
    let prof = [[-0.075, 0.655], [-0.020, 0.657], [-0.004, 0.645], [0.0, 0.625], [0.0, 0.600], [-0.010, 0.590], [-0.010, 0.570], [0.0, 0.560], [0.0, 0.525], [-0.006, 0.508], [-0.022, 0.500], [-0.075, 0.500]];
    b.sheet("front bumper", blade(&plan, &prof, 1.0).both().hem(0.003, 0.008, |_| true), Finish::Black, 2.6, 17.0, &bar);
    b.sheet("front bumper bracket ~", beam(&[at(-0.722, 0.400, 0.585), at(-0.66, 0.400, 0.592), at(-0.540, 0.400, 0.600)], 0.012, 0.044), Finish::Under, 5.0, 3.4, &bar);
    b.rides("front plate", boxed(at(-0.742, 0.0, 0.585), [0.260, 0.055, 0.001], 0.001).with(&boxed(at(-0.739, 0.0, 0.585), [0.266, 0.061, 0.002], 0.001)), Finish::White, 0.4, "front bumper");
    b.sheet("skid plate", Mesh::grid(20, 40, |s, t| at(-0.640 + 0.42 * s, 0.30 * (2.0 * t - 1.0), 0.560 - 0.120 * ease(0.0, 0.8, s) + 0.006 * (s * 25.0).sin())), Finish::Under, 2.5, 6.0, &bar);
    b.weld("skid plate", "nose crossmember", 0.09, 0.05, 9.0);
    // turning lamps stand on the wings
    let c = lay(-0.505, 0.690, 1.12, 0.0);
    let box_ = |g: f32, lo: f32, hi: f32| Mesh::grid(24, 60, move |s, t| {
        let (sn, cs) = (t * std::f32::consts::TAU).sin_cos();
        let sq = |v: f32| v.signum() * v.abs().powf(0.45);
        let k = 1.0 - 0.22 * s;
        let cap = if s > 0.85 { 1.0 - ((s - 0.85) / 0.15).powi(2) } else { 1.0 };
        c + Vec3::new((0.034 + g) * sq(cs) * k * cap, lo + (hi - lo) * s.min(0.92) + 0.02 * (s - 0.92).max(0.0), (0.066 + g) * sq(sn) * k * cap - 0.008 * s)
    });
    b.stage = 7;
    b.rides("wing lamp foot ~", box_(0.004, -0.010, 0.016), Finish::Black, 0.1, "front wing ~");
    b.rides("wing lamp ~", box_(0.0, 0.004, 0.062), Finish::Amber, 0.15, "front wing ~");
    b.rides("side lamp ~", boxed(at(0.575, 0.802, 1.025), [0.010, 0.018, 0.034], 0.006), Finish::Amber, 0.05, "front wing ~");
}

fn stern(b: &mut Bench) {
    let bar = metal(3.1e8, 4.7e8, 0.6);
    b.stage = 6;
    let on = |y: f32, h: f32, d: f32| at(tail(h) + d, y, h);
    for (n, h, half, f) in [("tail lamp", 0.760f32, [0.056f32, 0.040f32], Finish::RedLens), ("turning lamp", 0.760, [0.026, 0.040], Finish::AmberLens), ("fog lamp", 0.885, [0.040, 0.028], Finish::RedLens)] {
        let y = if n == "turning lamp" { 0.768 } else { 0.690 };
        let c = on(y, h, 0.004);
        b.rides(&format!("{n} ~"), Mesh::grid(20, 26, |s, t| { let (p, r) = (2.0 * t - 1.0, 2.0 * s - 1.0); c + Vec3::new(half[0] * p, half[1] * r, -0.026 * ((1.0 - p.powi(8)) * (1.0 - r.powi(8))).max(0.0).powf(0.4) - 0.0008 * (r * 40.0).sin()) }), f, 0.2, "quarter panel ~");
        b.rides(&format!("{n} reflector ~"), Mesh::grid(6, 6, |s, t| c + Vec3::new(half[0] * (2.0 * t - 1.0), half[1] * (2.0 * s - 1.0), -0.002)), Finish::Mirror, 0.05, "quarter panel ~");
        let k = [[-1.0f32, -1.0f32], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]].map(|w| c + Vec3::new((half[0] + 0.003) * w[0], (half[1] + 0.003) * w[1], -0.004));
        b.rides(&format!("{n} rim ~"), bead(&resample(&k, 100), 0.005, 0.009, true), Finish::Black, 0.1, "quarter panel ~");
    }
    let plan = [[3.648, 0.0], [3.648, 0.60], [3.640, 0.730], [3.600, 0.812], [3.500, 0.832], [3.400, 0.834]];
    let prof = [[-0.070, 0.655], [-0.014, 0.657], [0.0, 0.645], [0.0, 0.600], [-0.010, 0.590], [-0.010, 0.572], [0.0, 0.560], [0.0, 0.525], [-0.014, 0.508], [-0.070, 0.506]];
    b.sheet("rear bumper", blade(&plan, &prof, -1.0).flipped().both().hem(0.003, 0.008, |_| true), Finish::Black, 2.6, 16.0, &bar);
    b.sheet("rear bumper bracket ~", beam(&[at(3.430, 0.400, 0.596), at(3.54, 0.400, 0.590), at(3.634, 0.400, 0.585)], 0.012, 0.044), Finish::Under, 5.0, 3.2, &bar);
    b.rides("rear plate", boxed(at(3.654, -0.50, 0.585), [0.170, 0.052, 0.001], 0.001).with(&boxed(at(3.651, -0.50, 0.585), [0.176, 0.058, 0.002], 0.001)), Finish::White, 0.4, "rear bumper");
    b.rides("tow hook", rod(at(3.60, 0.0, 0.50), at(3.72, 0.0, 0.485), 0.022).with(&turned(at(3.735, 0.0, 0.485), Vec3::Y, &[[-0.02, 0.0], [-0.02, 0.024], [0.03, 0.020], [0.05, 0.016], [0.052, 0.0]], 24)), Finish::Iron, 3.5, "tail crossmember");
    // the spare rides on the back door under a hard cover
    let (rim, _) = steel_wheel(TYRE.bead, 0.082, 12, [0.013, 0.010], 5);
    let m = at(tail(1.0) + 0.150, -0.080, 1.005);
    b.lump("spare wheel", Tyre { hub: TYRE.r, ..TYRE }.mesh().with(&rim).turned(Quat::from_rotation_y(std::f32::consts::FRAC_PI_2)).moved(m), Finish::Tyre, 25.0, "spare wheel");
    b.inner("spare wheel cover", turned(m + Vec3::Z * -0.126, Vec3::NEG_Z, &[[-0.215, 0.380], [-0.060, 0.386], [-0.016, 0.383], [-0.004, 0.370], [0.0, 0.350], [0.004, 0.300], [0.004, 0.0]], 110), Finish::Second, 2.4, "spare wheel");
    b.inner("spare wheel carrier", boxed(at(tail(1.0) + 0.020, -0.080, 1.005), [0.160, 0.030, 0.012], 0.004).with(&boxed(at(tail(1.0) + 0.020, -0.080, 1.005), [0.030, 0.160, 0.012], 0.004)).with(&rod(at(tail(1.0) + 0.01, -0.08, 1.005), m, 0.045)), Finish::Black, 4.0, "spare wheel");
    for (y, h) in [(-0.21, 1.005), (0.05, 1.005), (-0.08, 0.90), (-0.08, 1.12)] {
        b.bolt_once("spare wheel", "tailgate frame", at(tail(h) - 0.01, y, h), 12.0);
    }
    b.rides("tailgate hinges", [0.86f32, 1.14].iter().fold(Mesh::default(), |m, h| m.with(&rod(at(tail(*h) + 0.010, -0.648, h - 0.035), at(tail(*h) + 0.010, -0.648, h + 0.035), 0.011)).with(&boxed(at(tail(*h) + 0.004, -0.600, *h), [0.050, 0.026, 0.004], 0.003))), Finish::Paint, 1.0, "tailgate");
    b.rides("tailgate handle", boxed(at(tail(1.09) + 0.010, 0.520, 1.090), [0.062, 0.016, 0.012], 0.006).with(&turned(at(tail(1.09) + 0.004, 0.462, 1.09), Vec3::NEG_Z, &[[0.0, 0.020], [0.020, 0.018], [0.022, 0.0]], 24)), Finish::Black, 0.5, "tailgate");
}

fn trim(b: &mut Bench) {
    for (n, u, edge) in [("front door", 1.560f32, 0.650f32), ("rear door", 2.440, MID)] {
        b.stage = 6;
        let mut hinge = Mesh::default();
        for h in [1.072f32, 0.705] {
            hinge.add(&rod(at(edge + 0.002, 0.807, h - 0.040), at(edge + 0.002, 0.807, h + 0.040), 0.0095)).add(&boxed(at(edge + 0.026, 0.802, h), [0.005, 0.032, 0.022], 0.003)).add(&boxed(at(edge - 0.022, 0.802, h), [0.005, 0.032, 0.018], 0.003));
        }
        b.rides(&format!("{n} hinges ~"), hinge, Finish::Paint, 0.9, &format!("{n} ~"));
        let grip = Mesh::tube(&path(&[at(u - 0.095, 0.802, 0.992), at(u - 0.080, 0.838, 0.992), at(u + 0.030, 0.840, 0.992), at(u + 0.045, 0.802, 0.992)], 0.008), 0.0095, 14);
        b.rides(&format!("{n} handle ~"), grip.with(&turned(at(u + 0.078, 0.800, 0.992), Vec3::X, &[[0.0, 0.023], [0.024, 0.022], [0.028, 0.017], [0.026, 0.0]], 28)).with(&boxed(at(u - 0.01, 0.801, 0.992), [0.004, 0.026, 0.110], 0.003)), Finish::Black, 0.6, &format!("{n} ~"));
    }
    let c = at(0.960, 0.945, 1.375);
    b.rides("door mirror ~", boxed(Vec3::ZERO, [0.072, 0.115, 0.028], 0.022).turned(Quat::from_rotation_y(0.16)).moved(c).with(&Mesh::tube(&path(&[at(0.850, 0.786, 1.250), at(0.905, 0.850, 1.262), c - Vec3::Y * 0.095], 0.01), 0.009, 12)).with(&Mesh::tube(&path(&[at(0.965, 0.750, 1.470), at(0.955, 0.830, 1.490), c + Vec3::Y * 0.095], 0.01), 0.007, 12)), Finish::Black, 1.6, "front door ~");
    b.rides("door mirror glass ~", boxed(Vec3::ZERO, [0.062, 0.104, 0.002], 0.002).turned(Quat::from_rotation_y(0.16)).moved(c + Vec3::new(-0.005, 0.0, -0.029)), Finish::Mirror, 0.3, "front door ~");
    b.stage = 7;
    let mut w = Mesh::default();
    for (foot, reach) in [(0.500f32, -0.46f32), (-0.060, -0.46)] {
        let f = lay(0.625, foot, 1.255, 0.0);
        w.add(&turned(f, Vec3::Y, &[[0.0, 0.016], [0.020, 0.013], [0.026, 0.0]], 20));
        let l: Vec<Vec3> = (0..=20).map(|i| { let (y, h) = (foot + 0.06 + reach * i as f32 / 20.0, 1.322 + 0.004 * i as f32 * 0.5); at(screen(y, h) - 0.014, y, h) }).collect();
        w.add(&Mesh::tube(&l, 0.0045, 6)).add(&Mesh::tube(&path(&[f + Vec3::Y * 0.020, l[10] + Vec3::new(0.0, 0.004, 0.012)], 0.02), 0.0042, 8));
    }
    b.rides("wipers", w, Finish::Black, 1.0, "screen frame");
    b.rides("cowl louvre", (0..15).fold(Mesh::default(), |m, i| m.with(&boxed(lay(0.595, 0.055 * (i as f32 - 7.0), 1.27, 0.001), [0.020, 0.002, 0.012], 0.001))), Finish::Black, 0.3, "screen frame");
    b.rides("snorkel lid", boxed(lay(0.20, 0.0, 1.24, 0.001), [0.150, 0.003, 0.030], 0.002), Finish::Black, 0.2, "hood");
    button_lamp(b, "roof marker", lay(1.10, 0.560, 1.86, 0.0), Vec3::Y, 0.018, 0.020, Finish::Amber, "roof");
}

fn shell(b: &mut Bench) {
    let mild = mild();
    LADDER.fit(b);
    HUT.fit(b);
    b.stage = 1;
    b.sheet("apron ~", apron([-0.535, 0.600], [0.470, 0.500], [0.665, 1.045, 1.075], 0.745), Finish::Paint, 1.1, 10.0, &mild);
    b.sheet("front wheelhouse ~", wheel_box(0.0, [0.480, 0.775], 0.455, [0.640, 0.850], 0.60), Finish::Under, 1.0, 5.0, &mild);
    b.sheet("radiator support", support(-0.545, 0.740, [0.640, 1.085], [0.385, 0.690, 1.050]), Finish::Paint, 1.4, 7.5, &mild);
    b.sheet("rear wheelhouse ~", wheel_box(REAR, [0.490, 0.780], 0.480, [0.660, 0.880], 0.62), Finish::Paint, 1.0, 7.5, &mild);
    b.sheet("tail sill", beam(&[at(3.465, -0.720, 0.660), at(3.468, 0.0, 0.660), at(3.465, 0.720, 0.660)], 0.034, 0.030), Finish::Under, 1.6, 6.5, &metal(2.6e8, 4.0e8, 0.5));
}

fn works(b: &mut Bench) {
    b.stage = 4;
    let end = straight(b, at(-0.400, 0.0, 0.625), 6, 0.098, 0.50, 230.0, Finish::Iron);
    LADDER.boxes(b, end, 0.625, 124.0);
    radiator(b, at(-0.500, 0.0, 0.865), [0.350, 0.190], 18.0);
    b.rides("radiator hoses", Mesh::tube(&path(&[at(-0.47, 0.22, 1.02), at(-0.40, 0.20, 1.03), at(-0.30, 0.08, 0.95)], 0.01), 0.021, 16).with(&Mesh::tube(&path(&[at(-0.47, -0.24, 0.71), at(-0.38, -0.20, 0.69), at(-0.32, -0.08, 0.72)], 0.01), 0.022, 16)), Finish::Rubber, 2.0, "radiator");
    battery(b, at(0.300, -0.605, 0.985), 21.0);
    servo(b, at(0.595, 0.40, 1.010), 0.115);
    b.lump("heater box", boxed(at(0.690, -0.02, 0.980), [0.190, 0.130, 0.080], 0.03), Finish::Black, 9.0, "heater box");
    b.stage = 3;
    steering_box(b, &LADDER, -0.340);
    exhaust(b, "left", &[at(0.130, 0.155, 0.720), at(0.270, 0.200, 0.560), at(0.60, 0.260, 0.480), at(1.40, 0.280, 0.480), at(2.10, 0.280, 0.480), at(2.45, 0.270, 0.560), at(2.85, 0.260, 0.600), at(3.10, 0.300, 0.500), at(3.30, 0.560, 0.450), at(3.46, 0.700, 0.440)], [1.45, 2.05], [0.105, 0.058]);
    b.stage = 4;
    b.lump("fuel tank", boxed(at(3.150, -0.040, 0.530), [0.250, 0.078, 0.210], 0.03).with(&Mesh::tube(&path(&[at(3.12, -0.28, 0.56), at(3.138, -0.46, 0.66), at(3.20, -0.70, 0.93)], 0.02), 0.024, 16)), Finish::Black, 74.0, "fuel tank");
    let (rim, dome) = steel_wheel(TYRE.bead, 0.086, 12, [0.013, 0.010], 5);
    b.stage = 9;
    wheels(b, TYRE, REAR, [TRACK, TRACK], ["front axle", "rear axle"], (&rim, Finish::Silver, 12.0), (&dome, Finish::Black, 0.6), None, 18.5);
}

fn inside(b: &mut Bench) {
    let steel = metal(1.9e8, 3.2e8, 0.6);
    HUT.line(b, Finish::Rubber, [1.07, 3.30, 0.585]);
    b.stage = 5;
    pair_of_seats(b, "front seat", 1.330, 0.385, 1.000, 0.668, 0.250, Finish::Cloth, 21.0);
    let (c, k) = bench_seat(2.200, 1.000, 0.48, 0.52, 0.640);
    let legs = [-0.50f32, 0.50].iter().flat_map(|y| [2.03f32, 2.36].map(|u| (*y, u))).fold(c, |m, (y, u)| m.with(&boxed(at(u, y, 0.77), [0.016, 0.100, 0.016], 0.003)));
    b.lump("rear seat cushion", legs, Finish::Cloth, 19.0, "rear seat");
    b.lump("rear seat back", k, Finish::Cloth, 14.0, "rear seat");
    // two folding seats face each other in the back
    for (n, tall) in [("jump seat cushion ~", false), ("jump seat back ~", true)] {
        let m = if tall { boxed(at(2.990, 0.690, 1.080), [0.026, 0.150, 0.230], 0.022) } else { boxed(at(2.990, 0.560, 0.935), [0.130, 0.028, 0.240], 0.024) };
        b.rides(n, m, Finish::Cloth, 2.5, "rear wheelhouse ~");
    }
    b.stage = 6;
    casing(b, "front door casing", "front door ~", 0.742, [0.76, 1.625], [0.570, 1.225], 4.5);
    casing(b, "rear door casing", "rear door ~", 0.742, [1.710, 2.340], [0.660, 1.225], 3.5);
    b.rides("tailgate casing", Mesh::grid(30, 60, |s, t| { let (y, h) = (0.560 * (2.0 * t - 1.0), 0.730 + 0.460 * s); at(tail(h) - 0.048 + 0.003 * (h * 120.0).sin().max(0.0), y, h) }), Finish::Black, 2.0, "tailgate frame");
    b.stage = 5;
    // a dash as plain as a shelf: one flat face, a boxed hood over the dials, a grab bar
    let line = crate::shape::Curve::new(&[[0.690, 1.200], [0.780, 1.222], [0.900, 1.222], [0.945, 1.212], [0.955, 1.195], [0.950, 1.170], [0.945, 1.080], [0.940, 0.995], [0.925, 0.975], [0.860, 0.965], [0.760, 0.955]]);
    b.sheet("dash", Mesh::grid(54, 110, |s, t| {
        let [u, h] = line.at(line.len() * s);
        let y = 0.725 * (2.0 * t - 1.0);
        let shelf = 0.060 * ease(1.14, 1.12, h) * ease(1.05, 1.07, h) * ease(-0.12, -0.15, y) * ease(-0.68, -0.65, y);
        at(u - shelf, y, h)
    }), Finish::Black, 1.4, 14.0, &steel);
    let hood = Mesh::grid(30, 40, |s, t| {
        let (y, k) = (0.385 + 0.200 * (2.0 * t - 1.0), s);
        let up = 0.075 * (1.0 - (2.0 * t - 1.0).powi(8)).max(0.0).powf(0.5);
        at(0.800 + 0.185 * k, y, 1.215 + up * ease(0.0, 0.35, k))
    });
    b.rides("dial hood", hood.clone().with(&hood.moved(Vec3::Y * -0.006).flipped()), Finish::Black, 0.8, "dash");
    b.rides("dial panel", Mesh::grid(10, 30, |s, t| at(0.915, 0.385 + 0.190 * (2.0 * t - 1.0), 1.100 + 0.178 * s)).drop(|p| p.y - 1.10), Finish::Black, 0.4, "dash");
    let mut d = Dials::new();
    for (y, h, r, turn) in [(0.475f32, 1.190f32, 0.058f32, -0.9f32), (0.345, 1.190, 0.058, -1.6), (0.255, 1.225, 0.026, 0.3), (0.255, 1.160, 0.026, -0.4), (0.060, 1.165, 0.026, 0.5), (-0.010, 1.165, 0.026, -0.2)] {
        d.add(at(if y > 0.1 { 0.919 } else { 0.956 }, y, h), Vec3::NEG_Z, r, turn);
    }
    d.fit(b, "dash");
    let mut keys = Mesh::default();
    for i in 0..5 {
        keys.add(&boxed(at(0.950, 0.110 - 0.045 * i as f32, 1.100), [0.016, 0.011, 0.009], 0.003));
    }
    for i in 0..3 {
        keys.add(&boxed(at(0.948, 0.020, 1.052 - 0.020 * i as f32), [0.085, 0.0025, 0.004], 0.002)).add(&boxed(at(0.956, 0.05 - 0.03 * i as f32, 1.052 - 0.020 * i as f32), [0.007, 0.007, 0.010], 0.003));
    }
    keys.add(&turned(at(0.948, 0.600, 1.110), Vec3::NEG_Z, &[[0.0, 0.021], [0.016, 0.018], [0.022, 0.016], [0.024, 0.0]], 28));
    b.rides("switches", keys, Finish::Steel, 0.5, "dash");
    b.rides("wireless", boxed(at(0.945, 0.020, 1.010), [0.090, 0.026, 0.012], 0.004).with(&turned(at(0.955, 0.092, 1.010), Vec3::NEG_Z, &[[0.0, 0.010], [0.014, 0.009], [0.015, 0.0]], 20)).with(&turned(at(0.955, -0.052, 1.010), Vec3::NEG_Z, &[[0.0, 0.010], [0.014, 0.009], [0.015, 0.0]], 20)), Finish::Black, 1.2, "dash");
    b.rides("grab bar", Mesh::tube(&path(&[at(0.940, -0.180, 1.180), at(0.995, -0.200, 1.180), at(0.995, -0.620, 1.180), at(0.940, -0.640, 1.180)], 0.01), 0.011, 14), Finish::Black, 0.8, "dash");
    let mut vents = Mesh::default();
    for y in [0.665f32, 0.165, -0.095, -0.665] {
        for i in 0..5 {
            vents.add(&boxed(at(0.950, y, 1.150 + 0.011 * i as f32), [0.036, 0.0022, 0.010], 0.001));
        }
    }
    b.rides("air vents", vents, Finish::Under, 0.4, "dash");
    helm(b, at(1.120, 0.385, 1.190), Vec3::new(0.0, 0.50, -0.866), 0.205, 0.0125, &[-1.9, 1.9, 0.75, -0.75], at(0.660, 0.385, 0.890), at(-0.270, 0.320, 0.670), Finish::Black);
    pedals(b, 0.830, 0.830, &[[0.300, 0.030], [0.390, 0.036], [0.480, 0.030]], "bulkhead");
    b.rides("levers", lever(at(1.080, 0.030, 0.815), at(1.140, 0.050, 1.120)).with(&lever(at(1.215, -0.040, 0.815), at(1.250, -0.050, 1.020))).with(&lever(at(1.330, 0.050, 0.815), at(1.340, 0.060, 0.930))).with(&boxed(at(1.480, 0.100, 0.900), [0.012, 0.014, 0.110], 0.008)), Finish::Black, 2.0, "front floor");
    b.rides("tunnel box", boxed(at(1.500, 0.0, 0.905), [0.085, 0.080, 0.170], 0.02), Finish::Black, 2.0, "front floor");
    b.stage = 6;
    for (n, u, seat_u) in [("front belt ~", 1.670f32, 1.480f32), ("rear belt ~", 2.520, 2.40)] {
        belt(b, n, HUT.within(u, 1.560, 0.085), at(seat_u, 0.560, 1.080), HUT.within(u, 0.760, 0.085), if u < 2.0 { "centre post ~" } else { "rear post ~" });
    }
    b.rides("mirror", boxed(at(1.000, 0.0, 1.640), [0.110, 0.032, 0.010], 0.009).with(&rod(at(0.985, 0.0, 1.66), at(0.945, 0.0, 1.745), 0.006)), Finish::Black, 0.4, "roof");
    let mut visors = Mesh::default();
    for s in [1.0f32, -1.0] {
        visors.add(&boxed(Vec3::ZERO, [0.200, 0.075, 0.009], 0.008).turned(Quat::from_rotation_x(-1.10)).moved(at(1.120, 0.330 * s, 1.765)));
    }
    b.rides("sun visors", visors, Finish::Lining, 0.8, "roof");
    let handle = |u: f32| Mesh::tube(&path(&[at(u - 0.10, 0.660, 1.748), at(u - 0.08, 0.625, 1.715), at(u + 0.08, 0.625, 1.715), at(u + 0.10, 0.660, 1.748)], 0.01), 0.009, 12);
    b.rides("grab handles ~", handle(1.35).with(&handle(2.10)), Finish::Black, 0.4, "roof rail ~");
    b.rides("cargo lamp", blob(Vec3::new(0.050, 0.014, 0.030)).moved(at(2.95, 0.0, 1.805)), Finish::LampGlass, 0.1, "roof");
}

fn joints(b: &mut Bench) {
    for (x, y, reach, kn) in [
        ("screen frame", "scuttle box", 0.12, 7.0), ("screen frame", "screen post ~", 0.09, 7.0), ("screen frame", "roof", 0.05, 6.0), ("screen frame", "screen header", 0.09, 5.0),
        ("quarter panel ~", "roof", 0.04, 7.0), ("quarter panel ~", "rear post ~", 0.09, 7.0), ("quarter panel ~", "tail post ~", 0.09, 7.0), ("quarter panel ~", "rear wheelhouse ~", 0.06, 7.0),
        ("tail post ~", "tail sill", 0.09, 9.0), ("tail sill", "front floor", 0.05, 8.0), ("tail sill", "quarter panel ~", 0.09, 7.0), ("tail sill", "tail panel", 0.09, 6.0), ("rear wheelhouse ~", "front floor", 0.06, 7.0),
        ("front wing ~", "nose panel", 0.03, 6.0), ("nose panel", "radiator support", 0.07, 6.0), ("nose panel", "grille", 0.05, 2.5), ("lamp plate ~", "nose panel", 0.05, 2.5), ("front wheelhouse ~", "apron ~", 0.05, 7.0), ("front wheelhouse ~", "front wing ~", 0.07, 6.0),
        ("apron ~", "bulkhead", 0.05, 7.0), ("radiator support", "apron ~", 0.07, 7.0), ("hood frame", "hood", 0.03, 4.0), ("tailgate frame", "tailgate", 0.035, 5.0),
    ] {
        b.weld(x, y, reach, 0.045, kn);
    }
    b.weld("front wing ~", "apron ~", 0.09, 0.15, 7.0);
    b.weld("front wing ~", "screen frame", 0.04, 0.10, 6.0);
    b.bolt("front wing ~", "hinge post ~", at(0.660, 0.780, 0.620), 9.0);
    b.bolt("front wing ~", "hinge post ~", at(0.660, 0.780, 1.000), 9.0);
    b.bolt("radiator support", "nose crossmember", at(-0.570, 0.340, 0.640), 12.0);
    b.bolt("apron ~", "frame horn ~", at(-0.350, 0.440, 0.665), 10.0);
    b.bolt("apron ~", "frame rail ~", at(0.350, 0.440, 0.660), 10.0);
    for d in [-0.030, 0.030] {
        b.bolt("front bumper bracket ~", "frame horn ~", at(-0.590, 0.400, 0.600 + d), 28.0);
        b.bolt("front bumper bracket ~", "front bumper", at(-0.728, 0.400, 0.585 + d), 22.0);
        b.bolt("rear bumper bracket ~", "frame rail ~", at(3.480, 0.400, 0.595 + d), 28.0);
        b.bolt("rear bumper bracket ~", "rear bumper", at(3.640, 0.400, 0.585 + d), 22.0);
    }
    for (u, h) in [(0.72, 0.63), (1.45, 0.63), (2.20, 0.63), (2.55, 0.66), (3.30, 0.66)] {
        b.bolt("front floor", "frame rail ~", at(u, 0.425, h), 52.0);
    }
    for d in [0.0, 0.05] {
        b.bolt("hood frame", "scuttle box", at(0.560 + d, 0.45, 1.200), 10.0);
    }
    b.bolt_once("hood frame", "radiator support", at(-0.545, 0.0, 1.095), 7.0);
    for h in [0.705, 1.072] {
        b.bolt("front door ~", "hinge post ~", at(0.690, 0.785, h), 34.0);
        b.bolt("rear door ~", "centre post ~", at(1.690, 0.785, h), 32.0);
        b.bolt_once("tailgate", "tail post right", at(3.500, -0.690, h + 0.10), 60.0);
    }
    b.bolt("front door ~", "centre post ~", at(1.650, 0.785, 0.990), 24.0);
    b.bolt("rear door ~", "rear post ~", at(2.530, 0.785, 0.990), 24.0);
    b.bolt_once("tailgate", "tail post left", at(3.500, 0.690, 1.060), 60.0);
    b.bolt("tailgate", "tail sill", at(3.490, 0.400, 0.695), 24.0);
    b.bolt("engine block", "engine crossmember", at(0.180, 0.120, 0.560), 48.0);
    b.bolt_once("transfer case", "gearbox crossmember", at(1.270, 0.0, 0.500), 42.0);
    b.bolt("radiator", "radiator support", at(-0.530, 0.360, 0.980), 6.0);
    b.bolt("radiator", "radiator support", at(-0.530, 0.360, 0.740), 6.0);
    for u in [0.22, 0.38] {
        b.bolt_once("battery", "apron right", at(u, -0.550, 0.940), 4.0);
    }
    for y in [0.33, 0.47] {
        b.bolt_once("brake booster", "bulkhead", at(0.600, y, 1.010), 9.0);
    }
    for y in [-0.14, 0.10] {
        b.bolt_once("heater box", "bulkhead", at(0.610, y, 0.980), 6.0);
    }
    b.bolt("fuel tank", "frame rail ~", at(3.150, 0.330, 0.570), 14.0);
    b.bolt_once("silencer left", "frame rail left", at(1.600, 0.390, 0.500), 3.0);
    b.bolt_once("silencer left", "frame rail left", at(1.950, 0.390, 0.500), 3.0);
    b.bolt_once("tail pipe left", "frame rail left", at(3.100, 0.360, 0.540), 2.0);
    for u in [2.030, 2.360] {
        b.bolt("rear seat cushion", "front floor", at(u, 0.500, 0.670), 14.0);
    }
    b.weld("dash", "scuttle box", 0.14, 0.16, 7.0);
    b.bolt("dash", "hinge post ~", at(0.740, 0.735, 1.100), 9.0);
    b.bolt_once("steering column", "dash", at(0.945, 0.385, 1.060), 8.0);
    b.bolt_once("steering column", "bulkhead", at(0.605, 0.385, 0.870), 6.0);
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
