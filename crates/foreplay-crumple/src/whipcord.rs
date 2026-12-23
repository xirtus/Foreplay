// SPDX-License-Identifier: MPL-2.0
//! Whipcord: a square family four-wheel drive of the early nineties. No separate frame: the rails
//! are part of the floor. A bright grille of eight openings between square lamps, grey mouldings
//! round the foot of a red body, a big back window that leans, and a rack on the roof.
//! Measured from three photographs of one car, their cameras solved together, and from the
//! published dimensions of its floor.

use crate::family::star_wheel;
use crate::fascia::{Board, ClothSeat, Dial, cloth_seat, head_rest, stalks};
use crate::kit::{Bench, Car, Drives, Finish, Piece, Trim, Tyre, at, blob, boxed, metal, resample, rod, turned};
use crate::outfit::{Sprung, battery, corners, exhaust, pedals, radiator, servo, settle, skin_of, smooth_min, wheel_box, wheels};
use crate::ranch::{Hut, Ladder, apron, belt, bend, lever, pane, steering_box, straight, support};
use crate::rig::Fix;
use crate::shape::{Mesh, ease, path};
use crate::works::{bead, beam, blade, glide, smooth_max};
use bevy_math::{Quat, Vec2, Vec3};
use std::f32::consts::{PI, TAU};

pub const CAR: Car = Car {
    name: "whipcord",
    trim: Trim { paint: [0.200, 0.002, 0.007], second: [0.115, 0.119, 0.124], metal: 0.0, seats: [0.250, 0.255, 0.270], carpet: [0.125, 0.130, 0.142] },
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
const GUTTER: f32 = 1.545;
const HEM: f32 = 0.470;
/// A floor with a step up over the rear axle.
const DECK: f32 = 0.640;

const LADDER: Ladder = Ladder {
    rail: &[[-0.600, 0.385, 0.545], [-0.42, 0.385, 0.548], [-0.20, 0.392, 0.565], [0.02, 0.392, 0.570], [0.42, 0.415, 0.460], [0.75, 0.435, 0.385], [2.00, 0.444, 0.385], [2.30, 0.450, 0.510], [2.576, 0.455, 0.572], [2.90, 0.460, 0.572], [3.300, 0.464, 0.560]],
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
    floor: [0.570, 2.200, 0.725, 0.440],
    hump: 0.150,
    bulkhead: [0.560, 0.715, 0.450, 1.030],
    sill: [0.755, 0.490],
    sill_run: [0.610, 2.140],
    posts: &[
        ("hinge post", 0.044, &[[0.672, 0.490], [0.672, 1.030]]),
        ("screen post", 0.020, &[[0.700, 1.000], [0.760, 1.110], [0.970, 1.320], [1.130, 1.480]]),
        ("centre post", 0.036, &[[1.620, 0.490], [1.620, 1.500]]),
        ("rear post", 0.036, &[[2.080, 0.490], [2.330, 0.830], [2.395, 1.050], [2.380, 1.500]]),
        ("tail post", 0.030, &[[3.235, 0.720], [3.205, 1.050], [3.080, 1.500]]),
    ],
    rail: &[[1.110, 1.515], [2.200, 1.532], [3.075, 1.522]],
    bows: &[("screen header", 1.130, 0.575), ("roof bow 1", 1.620, 0.590), ("roof bow 2", 2.380, 0.590), ("rear header", 3.040, 0.580)],
    roof: 1.602,
    deep: [0.044, 0.018],
    steel: [2.8e8, 4.2e8],
};

/// Behind the front axle, out from the middle, above the road.
fn q(p: Vec3) -> Vec3 {
    Vec3::new(-p.z, p.x.abs(), p.y)
}

fn top(u: f32, y: f32) -> f32 {
    let wing = glide(&[[-0.66, 0.915], [-0.50, 0.962], [0.0, 1.044], [0.35, 1.084], [0.56, 1.100], [0.72, BELT], [4.0, BELT]], u);
    let hood = glide(&[[-0.66, 0.918], [-0.56, 0.958], [-0.44, 0.988], [0.0, 1.060], [0.35, 1.100], [0.60, 1.120], [4.0, 1.120]], u) - 0.010 * (y / 0.6).powi(2);
    // two creases spread from the screen to the lamps; the hood between them stands a finger higher
    let e = 0.420 + 0.170 * ((0.55 - u) / 1.05).clamp(0.0, 1.0);
    wing + (hood - wing).max(0.0) * ease(e + 0.045, e - 0.012, y)
}

fn side(h: f32) -> f32 {
    glide(&[[0.40, 0.800], [0.55, 0.814], [0.80, 0.826], [0.93, 0.826], [0.98, 0.816], [1.04, 0.794], [1.10, 0.766]], h)
}

/// How far the body draws in toward its ends.
fn draw(u: f32) -> f32 {
    glide(&[[-0.70, 0.048], [-0.40, 0.020], [0.0, 0.002], [0.5, 0.0], [2.6, 0.0], [3.0, 0.002], [3.45, 0.012]], u)
}

fn nose(h: f32) -> f32 {
    glide(&[[0.45, -0.596], [0.68, -0.612], [0.80, -0.626], [0.92, -0.612], [1.00, -0.590]], h)
}

fn tail(h: f32) -> f32 {
    glide(&[[0.45, 3.375], [0.70, 3.392], [0.95, 3.392], [1.02, 3.388], [1.10, 3.372]], h)
}

fn lower(p: Vec3) -> f32 {
    let v = q(p);
    let e = 0.004;
    let slope = (top(v.x, v.y + e) - top(v.x, v.y - e)) / (2.0 * e);
    let lid = smooth_max((v.z - top(v.x, v.y)) / (1.0 + slope * slope).sqrt(), v.y - side(v.z) + draw(v.x), 0.032);
    smooth_max(smooth_max(lid, nose(v.z) - v.x, 0.026), v.x - tail(v.z), 0.050)
}

fn screen(y: f32, h: f32) -> f32 {
    0.588 + 0.985 * (h.max(0.96) - 1.117) + 0.050 * (y / 0.70).powi(4)
}

fn back(h: f32) -> f32 {
    // it hangs out a little over the lamps
    3.376 - 0.420 * (h.max(0.96) - 1.121) - 0.085 * ease(0.968, 0.926, h)
}

fn flank(h: f32) -> f32 {
    0.766 - 0.268 * (h.max(0.96) - 1.060)
}

fn cabin(p: Vec3) -> f32 {
    let v = q(p);
    let (u, y) = (v.x, v.y.min(0.95));
    let roof = glide(&[[0.86, 1.480], [1.00, 1.540], [1.20, 1.574], [1.60, 1.596], [2.00, 1.602], [2.60, 1.603], [3.00, 1.592], [3.16, 1.576], [3.30, 1.552]], u) - 0.024 * (y / 0.62).powf(2.6)
        + 0.004 * ease(0.40, 0.38, y) * ease(1.35, 1.40, u) * ease(3.0, 2.95, u) * ((y / 0.095).fract() - 0.5).signum();
    let lid = smooth_max((v.z - roof) * 0.98, (y - flank(v.z)) * 0.972, 0.040);
    let front = smooth_max(lid, (screen(y, v.z) - u) * 0.712, 0.028);
    smooth_max(front, (u - back(v.z)) * 0.928, 0.030)
}

fn whole(p: Vec3) -> f32 {
    if p.y < 0.93 { lower(p) } else { smooth_min(lower(p), cabin(p), 0.012) }
}

/// Arches with a flat top and straight sides.
const FRONT_ARCH: [[f32; 2]; 6] = [[-0.440, 0.20], [-0.392, 0.500], [-0.225, 0.778], [0.190, 0.778], [0.395, 0.500], [0.445, 0.20]];
const REAR_ARCH: [[f32; 2]; 6] = [[2.140, 0.20], [2.190, 0.500], [2.375, 0.778], [2.770, 0.782], [2.955, 0.530], [3.010, 0.20]];

fn arch(p: Vec3) -> f32 {
    let v = q(p);
    if v.y < 0.50 { return 0.2; }
    let w = Vec2::new(v.x, v.z);
    corners(w, &FRONT_ARCH, 0.030).min(corners(w, &REAR_ARCH, 0.030))
}

fn hem_line(u: f32) -> f32 {
    glide(&[[-0.66, 0.620], [-0.44, 0.540], [0.46, 0.450], [2.12, 0.450], [3.02, 0.540], [3.42, 0.610]], u)
}

fn wind(p: Vec3) -> f32 {
    let v = q(p);
    corners(Vec2::new(v.y, v.z), &[[-0.5, 1.122], [0.706, 1.122], [0.596, 1.508], [-0.5, 1.508]], 0.024).max(v.x - screen(v.y, v.z) - 0.050)
}

fn side_glass(p: Vec3) -> [f32; 3] {
    let v = q(p);
    let w = Vec2::new(v.x, v.z);
    [
        corners(w, &[[0.838, 1.098], [1.160, 1.478], [1.556, 1.482], [1.556, 1.098]], 0.018),
        corners(w, &[[1.694, 1.100], [1.700, 1.488], [2.288, 1.494], [2.314, 1.102]], 0.018),
        corners(w, &[[2.482, 1.102], [2.412, 1.494], [3.036, 1.498], [3.152, 1.106]], 0.022),
    ].map(|d| d.max(0.45 - v.y))
}

fn rear_light(p: Vec3) -> f32 {
    let v = q(p);
    corners(Vec2::new(v.y, v.z), &[[-0.4, 1.121], [0.690, 1.121], [0.592, 1.516], [-0.4, 1.516]], 0.028).max(3.10 - v.x)
}

/// Where the front door starts: upright below the glass, then along the screen.
fn fore(h: f32) -> f32 {
    glide(&[[0.40, 0.610], [1.020, 0.612], [1.075, 0.655], [1.56, 1.140]], h)
}

const MID: f32 = 1.620;

fn aft(h: f32) -> f32 {
    glide(&[[0.40, 2.050], [0.48, 2.085], [0.60, 2.165], [0.80, 2.300], [0.88, 2.362], [0.97, 2.392], [1.10, 2.396], [1.60, 2.350]], h)
}

fn hood(p: Vec3) -> f32 {
    let v = q(p);
    (v.y - glide(&[[-0.62, 0.800], [-0.45, 0.754], [0.50, 0.722]], v.x)).max(v.x - 0.500).max(0.910 - v.z)
}

/// The back door: all of the back above the lamps, corners and all, and the part between them.
fn gate(p: Vec3) -> f32 {
    let v = q(p);
    let above = (glide(&[[0.90, 3.312], [1.06, 3.290], [1.30, 3.205], [1.56, 3.110], [1.70, 3.108]], v.z) - v.x).max(0.948 - v.z);
    let between = (v.y - 0.612).max(0.660 - v.z).max(v.z - 0.970).max(3.10 - v.x);
    above.min(between)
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
    for (n, u, hi, on) in [("front", 1.082f32, 1.385f32, "front door ~"), ("rear", 2.100, 1.490, "rear door ~")] {
        b.rides(&format!("{n} glass divider ~"), beam(&(0..=6).map(|i| 1.100 + (hi - 1.100) * i as f32 / 6.0).map(|h| lay(u, flank(h), h, 0.001)).collect::<Vec<_>>(), 0.007, 0.010), Finish::Black, 0.4, on);
    }

    let (lid, s) = (s.keep(|p| hood(p) + GAP), s.drop(|p| hood(p) - GAP));
    let (door, s) = (s.keep(|p| gate(p) + GAP), s.drop(|p| gate(p) - GAP));
    b.stage = 2;
    let (roof, s) = (s.keep(|p| GUTTER - p.y), s.drop(|p| GUTTER - p.y));
    b.sheet("roof", fold(roof, 0.002, 0.012).both(), Finish::Paint, 0.9, 19.0, &mild);
    let ahead = |p: Vec3, d: f32| -p.z - fore(p.y) + d;
    let brow = |p: Vec3| (BELT + 0.012 - p.y).max(ahead(p, GAP));
    b.sheet("screen frame", fold(s.keep(|p| brow(p).max(0.503 + p.z)), 0.002, 0.012).both(), Finish::Paint, 1.0, 7.0, &mild);
    let s = s.drop(|p| brow(p).max(0.503 + p.z) - GAP * 0.2);
    b.stage = 7;
    // the face: a hole for the grille and one for each square lamp
    let prow = |p: Vec3| (-p.z + 0.560).max(p.x.abs() - 0.752);
    let square = |p: Vec3, c: [f32; 2], half: [f32; 2]| ((p.x - c[0]).abs() - half[0]).max((p.y - c[1]).abs() - half[1]);
    b.sheet("nose panel", fold(s.keep(|p| prow(p) + GAP), 0.002, 0.014).drop(|p| square(p, [0.0, 0.790], [0.446, 0.104])).drop(|p| square(p, [0.602, 0.788], [0.140, 0.102])).both(), Finish::Paint, 1.1, 5.0, &mild);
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
        (-(hood(p) + 0.080)).min((v.y - 0.46 * ((v.x + 0.04) / 0.48).abs()).abs() - 0.040).max(hood(p) + 0.016).max(-0.560 - v.x)
    };
    b.sheet("hood frame", lid.offset(-0.028).keep(brace).hem(0.004, 0.006, |p| p.x.abs() > 1e-4).both(), Finish::Under, 0.8, 6.0, &mild);
    b.stage = 6;
    // this tailgate was moulded, not pressed
    b.sheet("tailgate", fold(door.clone(), 0.0020, 0.020).both(), Finish::Paint, 1.2, 14.0, &mild);
    b.sheet("tailgate frame", door.offset(-0.020).keep(|p| (-(gate(p) + 0.062)).max(gate(p) + 0.014).min(((p.y - 1.030).abs() - 0.050).max(gate(p) + 0.014)).max(4.0 * (-rear_light(p) - 0.004)).max(p.x.abs() - 0.655)).hem(0.004, 0.008, |p| p.x.abs() > 1e-4).both(), Finish::Under, 1.2, 9.0, &mild);

    // grey mouldings stand round the wheels
    b.stage = 7;
    let lip = [[-0.036, -0.014], [-0.038, 0.030], [-0.030, 0.046], [-0.010, 0.052], [0.024, 0.044], [0.040, 0.022], [0.042, -0.012]].map(Vec2::from);
    let flare = |k: &[[f32; 2]]| {
        let l = bend(&k.iter().map(|w| Vec2::from(*w)).collect::<Vec<_>>(), 0.085);
        Mesh::sweep(&l.into_iter().map(|w| at(w.x, side(w.y) - draw(w.x), w.y)).collect::<Vec<_>>(), &lip, true, false, |_| Vec3::X, |_| 1.0)
    };
    b.rides("front arch moulding ~", flare(&[[-0.462, 0.440], [-0.428, 0.520], [-0.248, 0.812], [0.212, 0.812], [0.430, 0.500], [0.462, 0.420]]), Finish::Moulded, 1.4, "front wing ~");
    b.stage = 2;
    b.rides("rear arch moulding ~", flare(&[[2.122, 0.420], [2.155, 0.500], [2.354, 0.812], [2.792, 0.818], [2.990, 0.540], [3.022, 0.470]]), Finish::Moulded, 1.4, "quarter panel ~");
    // ribbed boards along the foot of the doors
    let mut ribs = vec![[-0.070f32, -0.002f32], [-0.070, 0.010]];
    for i in 0..4 {
        let y = -0.060 + 0.024 * i as f32;
        ribs.extend([[y, 0.013], [y + 0.017, 0.013], [y + 0.019, 0.006], [y + 0.022, 0.006]]);
    }
    ribs.extend([[0.038, 0.014], [0.062, 0.012], [0.070, 0.006], [0.070, -0.002]]);
    let ribs: Vec<Vec2> = ribs.into_iter().map(Vec2::from).collect();
    for (n, a, z, on, stage) in [("wing", 0.488f32, 0.604f32, "front wing ~", 7), ("front door", 0.616, 1.614, "front door ~", 6), ("rear door", 1.626, 2.092, "rear door ~", 6), ("quarter", 3.050, 3.186, "quarter panel ~", 2)] {
        b.stage = stage;
        let l: Vec<Vec3> = (0..=30).map(|i| at(a + (z - a) * i as f32 / 30.0, side(0.570), 0.570)).collect();
        b.rides(&format!("{n} moulding ~"), Mesh::sweep(&l, &ribs, true, false, |_| Vec3::X, |_| 1.0), Finish::Moulded, 0.6, on);
    }
    // a groove runs the length of the body where the side turns in toward the glass
    for (n, a, z, on, stage) in [("wing", -0.500f32, 0.606f32, "front wing ~", 7), ("front door", 0.616, 1.614, "front door ~", 6), ("rear door", 1.626, 2.386, "rear door ~", 6), ("quarter", 2.398, 3.290, "quarter panel ~", 2)] {
        b.stage = stage;
        let l: Vec<Vec3> = (0..=30).map(|i| { let u = a + (z - a) * i as f32 / 30.0; lay(u, 0.83, 0.934 + 0.0125 * u, 0.0002) }).collect();
        b.rides(&format!("{n} stripe ~"), bead(&l, 0.0026, 0.0008, false), Finish::Cladding, 0.05, on);
    }
    b.stage = 2;
    let drip: Vec<Vec3> = path(&[at(0.655, 0.76, 1.085), at(0.86, 0.72, 1.290), at(1.090, 0.66, 1.518), at(1.20, 0.68, 1.545), at(3.00, 0.68, 1.548), at(3.085, 0.66, 1.546)], 0.03).into_iter().map(|p| settle(&cabin, p, 0.002)).collect();
    b.rides("gutter ~", Mesh::sweep(&drip, &[[-0.005, -0.004], [0.005, -0.004], [0.006, 0.007], [0.002, 0.009], [-0.005, 0.007]].map(Vec2::from), true, false, |_| Vec3::X, |_| 1.0), Finish::Silver, 0.6, "roof rail ~");
    // a bright moulding round the windscreen
    b.stage = 5;
    let k: Vec<Vec3> = [[-0.722f32, 1.110f32], [-0.604, 1.522], [0.604, 1.522], [0.722, 1.110]].iter().map(|w| at(screen(w[0], w[1]), w[0], w[1])).collect();
    let l: Vec<Vec3> = resample(&k, 360).into_iter().filter(|p| p.y > 1.112).map(|p| settle(&cabin, p, 0.001)).collect();
    b.rides("screen moulding", bead(&l, 0.0085, 0.0040, false), Finish::Chrome, 0.4, "screen frame");
}

/// Middle of a headlamp: out from the middle, above the road.
const LAMP: [f32; 2] = [0.612, 0.840];

/// Across the front: `d` ahead of the nose, which draws back a little toward the lamps.
fn front(y: f32, h: f32, d: f32) -> Vec3 {
    at(nose(h) + 0.016 * (y / 0.75).powi(4) - d, y, h)
}

fn face(b: &mut Bench) {
    let bar = metal(2.8e8, 4.4e8, 0.6);
    b.stage = 8;
    // eight openings in a bright frame, two fins in each; the face folds at half its height
    let (half, lo, hi) = (0.4400f32, 0.694f32, 0.886f32);
    let pitch = 2.0 * half / 8.0;
    let mut frame = Mesh::default();
    for i in 0..=8 {
        let y = pitch * i as f32 - half;
        let l: Vec<Vec3> = (0..=16).map(|k| front(y, lo + (hi - lo) * k as f32 / 16.0, 0.010)).collect();
        frame.add(&Mesh::sweep(&l, &[[-0.0125, -0.034], [0.0125, -0.034], [0.0125, 0.002], [0.0095, 0.006], [-0.0095, 0.006], [-0.0125, 0.002]].map(Vec2::from), true, false, |_| Vec3::Z, |_| 1.0));
    }
    for (h, w) in [(lo - 0.006, 0.009f32), (hi + 0.006, 0.009)] {
        let l: Vec<Vec3> = (0..=60).map(|k| front((half + 0.012) * (k as f32 / 30.0 - 1.0), h, 0.010)).collect();
        frame.add(&Mesh::sweep(&l, &[[-w, -0.034], [w, -0.034], [w, 0.003], [0.7 * w, 0.007], [-0.7 * w, 0.007], [-w, 0.003]].map(Vec2::from), true, false, |_| Vec3::Z, |_| 1.0));
    }
    b.caged("grille", frame, Mesh::grid(12, 34, |s, t| front(half * (2.0 * t - 1.0), lo + (hi - lo) * s, 0.004)), Finish::Chrome, 1.4, 2.6, &crate::farm::plastic());
    let (mut fins, mut edges) = (Mesh::default(), Mesh::default());
    for i in 0..8 {
        for s in [-0.0155f32, 0.0155] {
            let y = pitch * (i as f32 + 0.5) - half + s;
            let l = |d: f32| (0..=16).map(|k| front(y, lo + (hi - lo) * k as f32 / 16.0, d)).collect::<Vec<Vec3>>();
            fins.add(&Mesh::sweep(&l(-0.010), &[[-0.0045, -0.028], [0.0045, -0.028], [0.0030, 0.014], [-0.0030, 0.014]].map(Vec2::from), true, false, |_| Vec3::Z, |_| 1.0));
            edges.add(&Mesh::tube(&l(0.0045), 0.0024, 8));
        }
    }
    b.rides("grille fins", fins, Finish::Black, 0.4, "grille");
    b.rides("grille fin edges", edges, Finish::Chrome, 0.1, "grille");
    b.rides("grille screen", Mesh::grid(8, 30, |s, t| front(half * (2.0 * t - 1.0), lo + (hi - lo) * s, -0.044)), Finish::Black, 0.4, "grille");
    // a bright strip under the edge of the hood
    let l: Vec<Vec3> = (0..=80).map(|k| front(0.748 * (k as f32 / 40.0 - 1.0), 0.913, 0.004)).collect();
    b.rides("grille header", Mesh::sweep(&l, &[[-0.013, -0.012], [0.012, -0.012], [0.010, 0.004], [0.002, 0.009], [-0.011, 0.008]].map(Vec2::from), true, false, |_| Vec3::Z, |_| 1.0), Finish::Chrome, 0.6, "nose panel");
    // each lamp in its bright plate, the parking lamp below it
    let hole = |p: Vec3, c: [f32; 2], half: [f32; 2], r: f32| { let d = Vec2::new((p.x - c[0]).abs() - half[0] + r, (p.y - c[1]).abs() - half[1] + r); d.max(Vec2::ZERO).length() + d.x.max(d.y).min(0.0) - r };
    let park = [0.603f32, 0.722f32];
    let plate = Mesh::grid(76, 94, |s, t| {
        let (y, h) = (0.450 + 0.300 * t, 0.678 + 0.226 * s);
        let p = Vec3::new(y, h, 0.0);
        // it dips in to the lamp
        front(y, h, 0.012 - 0.016 * ease(0.022, 0.0, hole(p, LAMP, [0.106, 0.075], 0.030)))
    }).drop(|p| hole(p, LAMP, [0.106, 0.075], 0.030)).drop(|p| hole(p, park, [0.128, 0.033], 0.006));
    b.rides("headlamp bezel ~", plate.hem(0.0025, 0.014, |_| true), Finish::Chrome, 0.6, "nose panel");
    let lens = |c: [f32; 2], half: [f32; 2], n: i32, d: f32, dome: f32, rib: [f32; 2]| Mesh::grid(40, 60, move |s, t| {
        let (p, r) = (2.0 * t - 1.0, 2.0 * s - 1.0);
        let e = ((1.0 - p.powi(n)) * (1.0 - r.powi(n))).max(0.0).powf(0.4);
        front(c[0] + half[0] * p, c[1] + half[1] * r, 0.0) + Vec3::Z * (d + dome * e + rib[0] * (p * rib[1]).sin())
    });
    b.rides("headlamp ~", lens(LAMP, [0.103, 0.072], 10, -0.008, 0.012, [0.0006, 34.0]), Finish::LampGlass, 0.5, "nose panel");
    b.rides("headlamp reflector ~", Mesh::grid(24, 30, |s, t| {
        let (p, r) = (2.0 * t - 1.0, 2.0 * s - 1.0);
        front(LAMP[0] + 0.103 * p, LAMP[1] + 0.072 * r, -0.010 - 0.040 * (1.0 - p * p) * (1.0 - r * r))
    }), Finish::Mirror, 0.10, "nose panel");
    b.rides("parking lamp ~", lens(park, [0.126, 0.031], 16, 0.004, 0.006, [0.0011, 90.0]), Finish::LampGlass, 0.2, "nose panel");
    b.rides("parking lamp reflector ~", Mesh::grid(4, 12, |s, t| front(park[0] + 0.124 * (2.0 * t - 1.0), park[1] + 0.030 * (2.0 * s - 1.0), -0.006)), Finish::Mirror, 0.05, "nose panel");
    // the side lamp fills the corner
    b.stage = 7;
    let wrap = |off: f32| Mesh::grid(34, 26, move |s, t| {
        let h = 0.688 + 0.212 * s;
        let u = nose(h) + 0.012 + 0.092 * t;
        let e = ((1.0 - (2.0 * s - 1.0).powi(14)) * (1.0 - (2.0 * t - 1.0).powi(10))).max(0.0).powf(0.4);
        lay(u, 0.80, h, off + 0.007 * e + 0.0004 * (s * 120.0).sin() * e)
    });
    b.rides("side lamp ~", wrap(0.001), Finish::Amber, 0.2, "front wing ~");
    let k: Vec<Vec3> = [[0.008f32, 0.682f32], [0.008, 0.906], [0.110, 0.906], [0.110, 0.682]].iter().map(|w| at(nose(w[1]) + w[0], 0.80, w[1])).collect();
    b.rides("side lamp rim ~", bead(&resample(&k, 160).into_iter().map(|p| settle(&whole, p, 0.0)).collect::<Vec<_>>(), 0.0040, 0.0050, true), Finish::Chrome, 0.1, "front wing ~");
    // a bright bumper in three facets, its grey ends wrapping round to the arches
    b.stage = 8;
    let plan = [[-0.728, 0.0], [-0.727, 0.42], [-0.720, 0.640], [-0.704, 0.752], [-0.660, 0.826], [-0.590, 0.858], [-0.430, 0.866]];
    let prof = [[-0.090, 0.682], [-0.030, 0.684], [-0.025, 0.683], [-0.022, 0.680], [-0.002, 0.642], [-0.0004, 0.638], [0.0, 0.633], [0.0, 0.583], [-0.0004, 0.578], [-0.002, 0.574], [-0.024, 0.520], [-0.027, 0.516], [-0.032, 0.514], [-0.070, 0.512]];
    let whole_bar = blade(&plan, &prof, 1.0);
    b.sheet("front bumper", whole_bar.clone().keep(|p| p.x.abs() - 0.735).both().hem(0.003, 0.008, |_| true), Finish::Chrome, 2.2, 11.0, &bar);
    b.sheet("front bumper end ~", whole_bar.keep(|p| 0.300 - p.x).keep(|p| 0.735 - p.x.abs()).offset(0.003).hem(0.004, 0.012, |_| true), Finish::Moulded, 2.6, 1.6, &crate::farm::plastic());
    b.weld("front bumper end ~", "front bumper", 0.03, 0.03, 4.0);
    b.sheet("front bumper bracket ~", beam(&[at(-0.718, 0.385, 0.590), at(-0.65, 0.385, 0.570), at(-0.530, 0.385, 0.548)], 0.012, 0.044), Finish::Under, 4.0, 2.6, &bar);
    let guard = |u: f32, s: f32| [0.415f32, -0.415].iter().fold(Mesh::default(), |m, y| m.with(&boxed(at(u, *y, 0.590), [0.037, 0.082, 0.030], 0.010)).with(&boxed(at(u - 0.034 * s, *y, 0.668), [0.037, 0.022, 0.050], 0.008)));
    b.rides("bumper guards", guard(-0.742, -1.0), Finish::Rubber, 1.4, "front bumper");
    b.rides("front plate", boxed(at(-0.742, 0.0, 0.592), [0.152, 0.076, 0.0012], 0.001), Finish::White, 0.4, "front bumper");
    // the grey apron that hangs under it
    let l = [[-0.430f32, -0.858f32], [-0.560, -0.836], [-0.632, -0.780], [-0.668, -0.680], [-0.688, -0.40], [-0.692, 0.0], [-0.688, 0.40], [-0.668, 0.680], [-0.632, 0.780], [-0.560, 0.836], [-0.430, 0.858]];
    let l: Vec<Vec3> = path(&l.map(|w| at(w[0], w[1], 0.505)), 0.02);
    b.rides("front valance", Mesh::sweep(&l, &[[-0.003, -0.054], [0.003, -0.054], [0.003, 0.014], [-0.003, 0.014]].map(Vec2::from), true, false, |_| Vec3::Y, |_| 1.0), Finish::Moulded, 1.6, "front bumper");
    b.sheet("skid plate", Mesh::grid(20, 40, |s, t| at(-0.560 + 0.40 * s, 0.30 * (2.0 * t - 1.0), 0.490 - 0.085 * ease(0.0, 0.8, s) + 0.005 * (s * 25.0).sin())), Finish::Under, 2.0, 4.5, &bar);
    b.weld("skid plate", "nose crossmember", 0.09, 0.05, 9.0);
}

fn stern(b: &mut Bench) {
    let bar = metal(2.8e8, 4.4e8, 0.6);
    b.stage = 2;
    let on = |y: f32, h: f32, d: f32| at(tail(h) + d, y, h);
    // tall lamps on the corners: red, amber under it, and a small clear window at the inner foot
    let edge = side(0.80) - draw(3.36);
    // `t` runs from the inner edge, across the back, round the corner and a little up the side
    let spot = |t: f32, k: f32, off: f32| {
        let a = ((t - 0.70) / 0.18).clamp(0.0, 1.0) * PI * 0.5;
        let run = (edge - 0.030 - 0.628) * (t / 0.70).min(1.0);
        let up = 0.030 * ((t - 0.88) / 0.12).max(0.0);
        let (sn, cs) = a.sin_cos();
        at(tail(k) - 0.030 * (1.0 - cs) - up + off * cs, 0.628 + run + (0.030 + off) * sn, k)
    };
    let patch = |t: [f32; 2], h: [f32; 2], off: f32, rib: [f32; 2]| Mesh::grid(30, 60, move |s, w| {
        let e = ((1.0 - (2.0 * s - 1.0).powi(16)) * (1.0 - (2.0 * w - 1.0).powi(24))).max(0.0).powf(0.4);
        let t = t[0] + (t[1] - t[0]) * w;
        spot(t, h[0] + (h[1] - h[0]) * s, off * e + rib[0] * (s * rib[1]).sin() * e)
    });
    for (n, t, h, f) in [
        ("tail lamp", [0.02f32, 1.0f32], [0.808f32, 0.930f32], Finish::RedLens),
        ("rear turning lamp", [0.02, 1.0], [0.672, 0.804], Finish::AmberLens),
    ] {
        b.rides(&format!("{n} ~"), patch(t, h, 0.012, [0.0005, 70.0]), f, 0.2, "quarter panel ~");
        b.rides(&format!("{n} reflector ~"), patch(t, h, 0.002, [0.0, 0.0]), Finish::Mirror, 0.05, "quarter panel ~");
    }
    b.rides("reversing lamp ~", Mesh::grid(14, 60, move |s, w| spot(0.05 + 0.38 * w, 0.680 + 0.042 * s, 0.0136 + 0.0010 * (w * 110.0).sin())), Finish::LampGlass, 0.05, "quarter panel ~");
    let rim: Vec<Vec3> = [[0.0f32, 0.666f32], [1.0, 0.666], [1.0, 0.936], [0.0, 0.936]].iter().zip([[1.0f32, 0.666f32], [1.0, 0.936], [0.0, 0.936], [0.0, 0.666]]).flat_map(|(a, z)| { let a = *a; (0..40).map(move |i| { let k = i as f32 / 40.0; [a[0] + (z[0] - a[0]) * k, a[1] + (z[1] - a[1]) * k] }) }).map(|w| spot(w[0], w[1], 0.004)).collect();
    b.rides("tail lamp rim ~", Mesh::tube(&[rim.clone(), vec![rim[0]]].concat(), 0.0055, 10), Finish::Black, 0.1, "quarter panel ~");
    // the bumper: bright face, dark step on top, grey ends
    b.stage = 6;
    let plan = [[3.468, 0.0], [3.467, 0.42], [3.460, 0.650], [3.446, 0.756], [3.404, 0.826], [3.330, 0.858], [3.196, 0.864]];
    let prof = [[-0.080, 0.660], [-0.026, 0.662], [-0.021, 0.661], [-0.018, 0.658], [-0.002, 0.630], [-0.0004, 0.626], [0.0, 0.621], [0.0, 0.571], [-0.0004, 0.566], [-0.002, 0.562], [-0.024, 0.506], [-0.027, 0.502], [-0.032, 0.500], [-0.070, 0.498]];
    let bar_ = blade(&plan, &prof, -1.0).flipped();
    b.sheet("rear bumper", bar_.clone().keep(|p| p.x.abs() - 0.742).both().hem(0.003, 0.008, |_| true), Finish::Chrome, 2.2, 11.0, &bar);
    b.sheet("rear bumper end ~", bar_.keep(|p| 0.300 - p.x).keep(|p| 0.742 - p.x.abs()).offset(0.003).hem(0.004, 0.012, |_| true), Finish::Moulded, 2.6, 1.6, &crate::farm::plastic());
    b.weld("rear bumper end ~", "rear bumper", 0.03, 0.03, 4.0);
    b.rides("rear bumper step", Mesh::grid(20, 80, |s, t| at(3.394 + 0.050 * s, 0.738 * (2.0 * t - 1.0), 0.664 + 0.0016 * (s * 40.0).sin().signum())), Finish::Black, 1.0, "rear bumper");
    b.sheet("rear bumper bracket ~", beam(&[at(3.230, 0.464, 0.562), at(3.34, 0.464, 0.566), at(3.456, 0.464, 0.572)], 0.012, 0.044), Finish::Under, 4.0, 2.6, &bar);
    let guards = [0.415f32, -0.415].iter().fold(Mesh::default(), |m, y| m.with(&boxed(at(3.482, *y, 0.572), [0.037, 0.082, 0.030], 0.010)).with(&boxed(at(3.450, *y, 0.650), [0.037, 0.022, 0.048], 0.008)));
    b.rides("rear bumper guards", guards, Finish::Rubber, 1.4, "rear bumper");
    // the plate sits in a well under a ledge
    let k = [[-0.260f32, 0.700f32], [0.260, 0.700], [0.260, 0.878], [-0.260, 0.878]].map(|w| on(w[0], w[1], 0.002));
    b.rides("plate well", bead(&resample(&k, 200), 0.007, 0.006, true), Finish::Paint, 0.2, "tailgate");
    b.rides("plate ledge", Mesh::sweep(&(0..=30).map(|i| on(0.300 * (i as f32 / 15.0 - 1.0), 0.893, 0.0)).collect::<Vec<_>>(), &[[-0.013, -0.004], [0.016, -0.004], [0.010, 0.012], [-0.006, 0.020], [-0.013, 0.018]].map(Vec2::from), true, false, |_| Vec3::NEG_Z, |t| (30.0 * t.min(1.0 - t)).clamp(0.2, 1.0)), Finish::Paint, 0.4, "tailgate");
    b.rides("rear plate", boxed(on(0.0, 0.790, 0.008), [0.152, 0.076, 0.0012], 0.001), Finish::White, 0.4, "tailgate");
    b.rides("tailgate latch", turned(on(0.0, 0.688, 0.0), Vec3::NEG_Z, &[[0.0, 0.021], [0.010, 0.019], [0.014, 0.015], [0.012, 0.0]], 32).with(&boxed(on(0.0, 0.668, 0.016), [0.009, 0.026, 0.006], 0.005)), Finish::Chrome, 0.4, "tailgate");
    // a wiper on its spindle under the glass, a little to the right
    let foot = settle(&whole, at(3.39, -0.030, 1.082), 0.0);
    let l: Vec<Vec3> = (0..=16).map(|i| { let k = i as f32 / 16.0; let (y, h) = (-0.110 - 0.360 * k, 1.150 + 0.022 * k); settle(&whole, at(back(h), y, h), 0.012) }).collect();
    b.rides("rear wiper", turned(foot, Vec3::new(0.0, 0.3, -1.0), &[[0.0, 0.021], [0.020, 0.017], [0.026, 0.0]], 24).with(&Mesh::tube(&l, 0.0045, 6)).with(&Mesh::tube(&path(&[foot - Vec3::Z * 0.020, l[8] - Vec3::Z * 0.012], 0.02), 0.0050, 8)), Finish::Black, 0.5, "tailgate");
    let hinge = |y: f32| boxed(lay(3.060, y, 1.60, 0.006), [0.050, 0.008, 0.056], 0.006).with(&boxed(lay(3.142, y, 1.58, 0.004), [0.046, 0.006, 0.030], 0.005));
    b.rides("tailgate hinges", hinge(0.440).with(&hinge(-0.440)), Finish::Black, 0.6, "roof");
    b.lump("tow bar", beam(&[at(3.330, -0.450, 0.440), at(3.330, 0.450, 0.440)], 0.030, 0.030).with(&boxed(at(3.400, 0.0, 0.440), [0.036, 0.036, 0.070], 0.004)), Finish::Black, 11.0, "tow bar");
    b.stage = 2;
    let k: Vec<Vec3> = [[3.036f32, 0.800f32], [3.176, 0.800], [3.176, 0.916], [3.036, 0.916]].iter().map(|w| at(w[0], 0.83, w[1])).collect();
    b.rides("fuel flap left", bead(&resample(&k, 160).into_iter().map(|p| settle(&whole, p, -0.0004)).collect::<Vec<_>>(), 0.0022, 0.0014, true), Finish::Rubber, 0.1, "quarter panel left");
}

fn trim(b: &mut Bench) {
    for (n, u) in [("front door", 1.472f32), ("rear door", 2.246)] {
        b.stage = 6;
        // a black bar in a shallow black tray, the button at its front end
        let c = lay(u, 0.83, 1.004, 0.0);
        let turn = Quat::from_rotation_z(0.28);
        let m = boxed(Vec3::ZERO, [0.0035, 0.024, 0.092], 0.004).with(&boxed(Vec3::new(0.017, 0.004, -0.010), [0.006, 0.010, 0.066], 0.005)).with(&boxed(Vec3::new(0.009, 0.004, -0.070), [0.010, 0.010, 0.010], 0.004)).with(&boxed(Vec3::new(0.009, 0.002, 0.066), [0.010, 0.014, 0.018], 0.005));
        b.rides(&format!("{n} handle ~"), m.turned(turn).moved(c), Finish::Black, 0.5, &format!("{n} ~"));
    }
    b.rides("front door lock ~", turned(lay(1.560, 0.83, 0.905, 0.0), Vec3::X, &[[0.0, 0.012], [0.005, 0.011], [0.006, 0.0]], 24), Finish::Chrome, 0.1, "front door ~");
    // bright mirrors that taper to the front, on the corner of each front door
    let c = at(0.800, 0.930, 1.148);
    let shape = |m: Mesh| m.map(|p| { let k = ease(-0.02, 0.075, p.z); Vec3::new(p.x * (1.0 - 0.34 * k), p.y * (1.0 - 0.42 * k), p.z) }).turned(Quat::from_rotation_y(0.12)).moved(c);
    b.rides("door mirror ~", shape(boxed(Vec3::Z * 0.018, [0.106, 0.066, 0.058], 0.018)), Finish::Chrome, 1.2, "front door ~");
    b.rides("door mirror glass ~", shape(boxed(Vec3::NEG_Z * 0.0405, [0.094, 0.054, 0.001], 0.001)), Finish::Mirror, 0.3, "front door ~");
    b.rides("door mirror foot ~", boxed(at(0.790, 0.800, 1.128), [0.040, 0.040, 0.050], 0.014), Finish::Black, 0.4, "front door ~");
    b.stage = 7;
    let mut w = Mesh::default();
    for (foot, reach) in [(0.560f32, -0.48f32), (-0.020, -0.48)] {
        let f = settle(&whole, at(0.545, foot, 1.12), 0.0);
        w.add(&turned(f, Vec3::Y, &[[0.0, 0.016], [0.020, 0.013], [0.026, 0.0]], 20));
        let l: Vec<Vec3> = (0..=20).map(|i| { let (y, h) = (foot + 0.05 + reach * i as f32 / 20.0, 1.148 + 0.0024 * i as f32); settle(&whole, at(screen(y, h), y, h), 0.010) }).collect();
        w.add(&Mesh::tube(&l, 0.0045, 6)).add(&Mesh::tube(&path(&[f + Vec3::Y * 0.020, l[10] + Vec3::new(0.0, 0.006, 0.010)], 0.02), 0.0045, 8));
    }
    b.rides("wipers", w, Finish::Black, 1.0, "screen frame");
    b.rides("cowl louvre", (0..29).fold(Mesh::default(), |m, i| m.with(&boxed(lay(0.530, 0.040 * (i as f32 - 14.0), 1.12, 0.0012), [0.013, 0.002, 0.009], 0.001))), Finish::Black, 0.3, "screen frame");
    b.rides("aerial", rod(lay(0.420, -0.752, 1.10, 0.0), at(0.470, -0.752, 1.780), 0.0018).with(&turned(lay(0.420, -0.752, 1.10, 0.0), Vec3::Y, &[[0.0, 0.016], [0.014, 0.010], [0.040, 0.005], [0.044, 0.0]], 24)), Finish::Black, 0.2, "front wing right");
    // the rack: a low bright rail each side, and two bars across on black feet
    b.stage = 2;
    let y = 0.520;
    let line: Vec<Vec3> = (0..=60).map(|i| lay(1.460 + 1.500 * i as f32 / 60.0, y, 1.60, 0.007)).collect();
    b.rides("roof rack rail ~", Mesh::sweep(&line, &[[-0.020, -0.006], [0.020, -0.006], [0.018, 0.006], [0.010, 0.010], [-0.010, 0.010], [-0.018, 0.006]].map(Vec2::from), true, false, |_| Vec3::X, |t| (22.0 * t.min(1.0 - t)).clamp(0.25, 1.0).sqrt()), Finish::Silver, 1.4, "roof");
    let (mut bars, mut feet) = (Mesh::default(), Mesh::default());
    for u in [1.620f32, 2.850] {
        let l: Vec<Vec3> = (0..=16).map(|i| { let v = i as f32 / 8.0 - 1.0; at(u, (y - 0.045) * v, 1.655 - 0.008 * v * v) }).collect();
        bars.add(&Mesh::sweep(&l, &[[-0.019, -0.005], [0.019, -0.005], [0.014, 0.007], [-0.014, 0.007]].map(Vec2::from), true, false, |_| Vec3::Y, |_| 1.0));
        for s in [1.0f32, -1.0] {
            let foot = lay(u, y * s, 1.60, 0.016);
            feet.add(&boxed(foot, [0.024, 0.010, 0.070], 0.007));
            feet.add(&Mesh::sweep(&path(&[foot + Vec3::new(0.004 * s, 0.004, 0.0), foot + Vec3::new(-0.012 * s, 0.024, 0.0), at(u, (y - 0.050) * s, 1.648)], 0.008), &crate::kit::ellipse(0.022, 0.008, 14), true, false, |_| Vec3::Z, |_| 1.0));
        }
    }
    b.rides("roof rack bars", bars, Finish::Silver, 2.0, "roof");
    b.rides("roof rack feet", feet, Finish::Black, 0.8, "roof");
    let slats = (0..4).fold(Mesh::default(), |m, i| {
        let l: Vec<Vec3> = (0..=40).map(|k| lay(1.500 + 1.420 * k as f32 / 40.0, 0.200 * (i as f32 - 1.5), 1.60, 0.002)).collect();
        m.with(&bead(&l, 0.0100, 0.0050, false))
    });
    b.rides("roof strips", slats, Finish::Black, 0.8, "roof");
}

/// The floor over the rear axle, with the step up to it.
fn deck(s: f32, t: f32) -> Vec3 {
    let u = 2.150 + 1.215 * s;
    let y = 0.725 * (2.0 * t - 1.0);
    at(u, y, 0.440 + (DECK - 0.440) * ease(2.165, 2.260, u) + 0.004 * ((y * 26.0).sin() * 3.0).clamp(-1.0, 1.0) * ease(2.28, 2.32, u))
}

fn shell(b: &mut Bench) {
    let mild = mild();
    LADDER.fit(b);
    HUT.fit(b);
    b.stage = 1;
    b.sheet("cargo floor", Mesh::grid(52, 62, deck), Finish::Under, 1.0, 14.0, &mild);
    b.sheet("apron ~", apron([-0.520, 0.550], [0.440, 0.500], [0.560, 0.900, 0.932], 0.725), Finish::Paint, 1.2, 9.0, &mild);
    b.sheet("front wheelhouse ~", wheel_box(-0.005, [0.480, 0.800], 0.440, [0.560, 0.800], 0.60), Finish::Under, 1.0, 4.5, &mild);
    b.sheet("radiator support", support(-0.535, 0.725, [0.500, 0.935], [0.400, 0.580, 0.890]).drop(|p| ((p.x.abs() - LAMP[0]).abs() - 0.080).max((p.y - LAMP[1]).abs() - 0.045)), Finish::Paint, 1.2, 7.0, &mild);
    b.sheet("rear wheelhouse ~", wheel_box(REAR, [0.520, 0.800], 0.440, [0.560, 0.800], 0.62), Finish::Paint, 1.0, 6.5, &mild);
    b.sheet("tail sill", beam(&[at(3.345, -0.740, 0.615), at(3.350, 0.0, 0.615), at(3.345, 0.740, 0.615)], 0.032, 0.032), Finish::Under, 1.4, 6.0, &metal(2.6e8, 4.0e8, 0.5));
}

fn works(b: &mut Bench) {
    b.stage = 4;
    let end = straight(b, at(-0.360, 0.0, 0.450), 6, 0.098, 0.440, 225.0, Finish::Black);
    LADDER.boxes(b, end, 0.450, 108.0);
    radiator(b, at(-0.465, 0.0, 0.735), [0.350, 0.180], 15.0);
    b.rides("radiator hoses", Mesh::tube(&path(&[at(-0.45, 0.22, 0.88), at(-0.38, 0.20, 0.88), at(-0.27, 0.07, 0.78)], 0.01), 0.021, 16).with(&Mesh::tube(&path(&[at(-0.45, -0.24, 0.60), at(-0.36, -0.20, 0.56), at(-0.29, -0.08, 0.55)], 0.01), 0.022, 16)), Finish::Rubber, 2.0, "radiator");
    battery(b, at(-0.320, -0.600, 0.850), 17.0);
    servo(b, at(0.555, 0.400, 0.860), 0.120);
    b.lump("heater box", boxed(at(0.655, -0.200, 0.810), [0.190, 0.130, 0.080], 0.03), Finish::Black, 8.0, "heater box");
    b.rides("washer bottle", boxed(at(0.360, -0.620, 0.860), [0.080, 0.080, 0.100], 0.022).with(&turned(at(0.330, -0.620, 0.938), Vec3::Y, &[[0.0, 0.026], [0.018, 0.026], [0.020, 0.0]], 24)), Finish::White, 2.5, "apron right");
    b.rides("air box", boxed(at(-0.260, 0.590, 0.850), [0.090, 0.075, 0.130], 0.022).with(&Mesh::tube(&path(&[at(-0.20, 0.52, 0.89), at(-0.10, 0.36, 0.92), at(0.0, 0.24, 0.90)], 0.01), 0.030, 18)), Finish::Black, 2.5, "apron left");
    b.stage = 3;
    steering_box(b, &LADDER, -0.340);
    exhaust(b, "left", &[at(0.190, 0.155, 0.520), at(0.310, 0.200, 0.400), at(0.62, 0.270, 0.320), at(1.40, 0.280, 0.320), at(2.05, 0.280, 0.340), at(2.35, 0.280, 0.500), at(2.576, 0.270, 0.520), at(2.80, 0.300, 0.470), at(3.02, 0.560, 0.420), at(3.44, 0.640, 0.420)], [1.45, 2.00], [0.105, 0.055]);
    b.stage = 4;
    b.lump("fuel tank", boxed(at(2.990, -0.060, 0.475), [0.290, 0.095, 0.180], 0.03).with(&Mesh::tube(&path(&[at(2.95, 0.20, 0.50), at(2.93, 0.50, 0.62), at(2.89, 0.765, 0.86)], 0.02), 0.024, 16)), Finish::Black, 62.0, "fuel tank");
    let (rim, nuts) = cast();
    b.stage = 9;
    wheels(b, TYRE, REAR, [TRACK, TRACK], ["front axle", "rear axle"], (&rim, Finish::Silver, 8.5), (&nuts, Finish::Steel, 0.4), None, 13.0);
}

/// Five broad arms, the nuts at their feet.
fn cast() -> (Mesh, Mesh) {
    let (rim, nuts) = star_wheel(5, [0.034, 0.033, 0.050], &[[0.0, 0.038], [0.050, 0.038], [0.085, 0.044], [0.130, 0.058], [0.180, 0.068], [0.200, 0.070]], TYRE.bead / 0.2045);
    let cap = turned(Vec3::X * 0.036, Vec3::X, &[[0.0, 0.031], [0.006, 0.030], [0.010, 0.026], [0.011, 0.0]], 40);
    (rim.with(&cap), nuts.turned(Quat::from_rotation_x(TAU / 10.0)))
}

/// Middle of the driver's place, out from the middle of the car.
const DRIVER: f32 = 0.365;

fn inside(b: &mut Bench) {
    HUT.line(b, Finish::Carpet, [1.18, 3.02, 0.540]);
    b.stage = 5;
    b.rides("cargo carpet", Mesh::grid(50, 50, |s, t| deck(0.03 + 0.93 * s, 0.10 + 0.80 * t) + Vec3::Y * 0.012), Finish::Carpet, 4.0, "cargo floor");
    let [cushion, base, cloth, back, cord] = cloth_seat(&ClothSeat { u: 1.350, y: DRIVER, top: 0.738, half: 0.255, deep: 0.500, tall: 0.570, lean: 0.34, places: 1 });
    let g = "front seat ~";
    b.lump("front seat woven cushion ~", cushion, Finish::Leather, 8.0, g);
    b.lump("front seat vinyl base ~", base.with(&boxed(at(1.350, DRIVER, 0.535), [0.200, 0.062, 0.200], 0.012)), Finish::Carpet, 5.0, g);
    b.lump("front seat vinyl shell ~", back, Finish::Carpet, 4.0, g);
    b.inner("front seat woven back ~", cloth, Finish::Leather, 4.0, g);
    b.inner("front seat piping ~", cord, Finish::Lining, 0.1, g);
    let [pad, posts] = head_rest(at(1.782, DRIVER, 1.238), 0.125, 0.26);
    b.inner("front seat woven head rest ~", pad, Finish::Leather, 0.9, g);
    b.inner("front seat head rest posts ~", posts, Finish::Steel, 0.3, g);
    b.inner("front seat runners ~", boxed(at(1.330, DRIVER - 0.190, 0.462), [0.012, 0.014, 0.230], 0.003).with(&boxed(at(1.330, DRIVER + 0.190, 0.462), [0.012, 0.014, 0.230], 0.003)), Finish::Steel, 2.0, g);
    b.inner("front seat recliner ~", boxed(at(1.555, DRIVER + 0.258, 0.660), [0.012, 0.056, 0.080], 0.012).with(&boxed(at(1.480, DRIVER + 0.270, 0.636), [0.008, 0.012, 0.060], 0.006)), Finish::Black, 0.5, g);
    for u in [1.22, 1.48] {
        b.bolt("front seat vinyl base ~", "front floor", at(u, DRIVER, 0.470), 14.0);
    }
    let [cushion, base, cloth, back, cord] = cloth_seat(&ClothSeat { u: 2.010, y: 0.0, top: 0.800, half: 0.600, deep: 0.470, tall: 0.500, lean: 0.26, places: 2 });
    b.lump("rear seat woven cushion", cushion, Finish::Leather, 12.0, "rear seat");
    b.lump("rear seat vinyl base", base.with(&boxed(at(2.010, 0.0, 0.560), [0.520, 0.098, 0.180], 0.010)), Finish::Carpet, 6.0, "rear seat");
    b.lump("rear seat vinyl shell", back, Finish::Carpet, 8.0, "rear seat");
    b.inner("rear seat woven back", cloth, Finish::Leather, 6.0, "rear seat");
    b.inner("rear seat piping", cord, Finish::Lining, 0.2, "rear seat");
    b.stage = 6;
    card(b, "front door", [0.720, 1.585], [0.530, 1.070], 0.742, 4.0);
    card(b, "rear door", [1.670, 2.230], [0.700, 1.070], 0.742, 3.0);
    b.rides("tailgate vinyl lining", Mesh::grid(30, 60, |s, t| { let (y, h) = (0.560 * (2.0 * t - 1.0), 0.715 + 0.330 * s); at(tail(h) - 0.046 + 0.003 * (h * 120.0).sin().max(0.0), y, h) }), Finish::Carpet, 2.0, "tailgate frame");
    b.rides("cargo vinyl lining ~", Mesh::grid(20, 40, |s, t| at(2.440 + 0.740 * t, 0.735 - 0.010 * s, 0.830 + 0.245 * s)), Finish::Carpet, 1.5, "rear wheelhouse ~");
    b.stage = 5;
    fascia(b);
    console(b);
    b.stage = 6;
    for (n, u, seat_u) in [("front belt ~", 1.620f32, 1.490f32), ("rear belt ~", 2.385, 2.20)] {
        belt(b, n, HUT.within(u, 1.370, 0.080), at(seat_u, 0.560, 0.840), HUT.within(if u < 2.0 { u } else { 2.34 }, if u < 2.0 { 0.600 } else { 0.840 }, 0.085), if u < 2.0 { "centre post ~" } else { "rear post ~" });
    }
    b.rides("mirror", boxed(at(1.060, 0.0, 1.420), [0.115, 0.032, 0.012], 0.010).with(&rod(at(1.045, 0.0, 1.44), at(1.030, 0.0, 1.520), 0.006)), Finish::Black, 0.4, "roof");
    let mut visors = Mesh::default();
    for s in [1.0f32, -1.0] {
        visors.add(&boxed(Vec3::ZERO, [0.200, 0.080, 0.010], 0.009).turned(Quat::from_rotation_x(-1.15)).moved(at(1.190, 0.320 * s, 1.508)));
    }
    b.rides("sun visors", visors, Finish::Lining, 0.8, "roof");
    let handle = |u: f32| Mesh::tube(&path(&[HUT.within(u - 0.10, 1.480, 0.060), HUT.within(u - 0.08, 1.455, 0.095), HUT.within(u + 0.08, 1.455, 0.095), HUT.within(u + 0.10, 1.480, 0.060)], 0.01), 0.009, 12);
    b.rides("grab handles ~", handle(1.40).with(&handle(2.06)), Finish::Black, 0.4, "roof rail ~");
    b.rides("cargo lamp", blob(Vec3::new(0.050, 0.014, 0.030)).moved(at(2.75, 0.0, 1.535)), Finish::LampGlass, 0.1, "roof");
}

/// The inside of a door: pressed vinyl with four grooves, a pull in a bright tray, an arm rest,
/// carpet at its foot, and a crank.
fn card(b: &mut Bench, name: &str, u: [f32; 2], h: [f32; 2], y: f32, kg: f32) {
    let on = |v: f32, k: f32, o: f32| at(v, y - o - 0.020 * ease(1.00, 1.07, k), k);
    let sheet = |lo: f32, hi: f32, o: f32, press: bool| Mesh::grid(((hi - lo) / 0.005) as usize, ((u[1] - u[0]) / 0.012) as usize, |t, s| {
        let edge = ease(0.0, 0.06, t).min(ease(1.0, 0.94, t));
        let k = lo + (hi - lo) * t;
        let dent = if press { [0.800f32, 0.905, 0.945, 1.035].iter().map(|c| ease(0.007, 0.0, (k - c).abs())).fold(0.0, f32::max) * 0.004 } else { 0.0 };
        on(u[0] + (u[1] - u[0]) * s, k, o * edge - dent)
    });
    let (door, host) = (format!("{name} ~"), format!("{name} vinyl card ~"));
    b.sheet(&host, sheet(h[0], h[1], 0.0, true), Finish::Carpet, 1.2, kg, &metal(1.9e8, 3.2e8, 0.6));
    b.weld(&host, &door, 0.17, 0.10, 3.0);
    b.rides(&format!("{name} card carpet ~"), sheet(h[0] + 0.012, 0.735f32.max(h[0] + 0.060), 0.006, false), Finish::Cloth, 0.3, &host);
    let at_ = |s: f32| u[0] + (u[1] - u[0]) * s;
    // the arm rest is a soft bar with a hollow to pull at
    let (a, z) = (at_(0.36), at_(0.88));
    let bar = path(&[on(a, 0.845, 0.004), on(a + 0.02, 0.850, 0.036), on(a + 0.08, 0.853, 0.050), on(z - 0.05, 0.856, 0.050), on(z, 0.852, 0.006)], 0.010);
    b.rides(&format!("{name} vinyl arm rest ~"), Mesh::sweep(&bar, &crate::kit::ellipse(0.030, 0.020, 22), true, false, |_| Vec3::Y, |_| 1.0), Finish::Carpet, 0.6, &host);
    let c = on(at_(0.24), 0.990, 0.004);
    b.rides(&format!("{name} opener tray ~"), boxed(c, [0.004, 0.030, 0.072], 0.004), Finish::Chrome, 0.2, &host);
    b.rides(&format!("{name} opener ~"), boxed(c - Vec3::X * 0.003, [0.004, 0.023, 0.062], 0.003).with(&boxed(c + Vec3::new(-0.010, 0.002, 0.014), [0.003, 0.012, 0.038], 0.003)), Finish::Black, 0.2, &host);
    let c = on(at_(0.30), 0.765, 0.0);
    let knob = c + Vec3::new(-0.024, 0.050, -0.066);
    let crank = turned(c, Vec3::NEG_X, &[[0.0, 0.026], [0.008, 0.025], [0.018, 0.014], [0.022, 0.0]], 32).with(&rod(c - Vec3::X * 0.018, knob, 0.0065)).with(&turned(knob, Vec3::NEG_X, &[[-0.004, 0.0], [0.0, 0.011], [0.024, 0.012], [0.030, 0.0]], 24));
    b.rides(&format!("{name} winder ~"), crank, Finish::Black, 0.35, &host);
}

/// The dash: a block with dials, wireless and heater behind one flat wooden face, and set back
/// beside it the glove box over an open shelf.
fn fascia(b: &mut Bench) {
    let steel = metal(1.9e8, 3.2e8, 0.6);
    let line = crate::shape::Curve::new(&[[0.640, 1.096], [0.760, 1.106], [0.880, 1.104], [0.968, 1.096], [0.990, 1.088], [0.998, 1.074], [0.994, 1.062], [0.980, 1.056], [0.986, 0.960], [0.992, 0.836], [1.002, 0.826], [1.006, 0.812], [0.996, 0.770], [0.960, 0.735], [0.880, 0.715]]);
    // right of the block everything stands back
    let step = |y: f32| ease(-0.196, -0.222, y);
    b.sheet("dash", Mesh::grid(110, 180, |s, t| {
        let [u, h] = line.at(line.len() * s);
        let y = 0.722 * (2.0 * t - 1.0);
        let k = step(y) * ease(0.80, 0.96, u) * ease(0.795, 0.815, h);
        at(u - 0.060 * k, y, h - 0.012 * k * ease(1.05, 1.08, h))
    }), Finish::Carpet, 1.6, 15.0, &steel);
    let y0 = 0.250;
    let x = |y: f32| y0 - y;
    let mut k = Board::default();
    k.slab(Finish::Wood, [0.0, 0.0], [0.412, 0.107], 0.003);
    let well = |k: &mut Board, c: [f32; 2], half: [f32; 2]| { k.frame(Finish::Black, c, half, 0.004, 0.0030, 0.0055).slab(Finish::Dial, c, half, 0.0036); };
    // far left: a tall air vent over the lamp switch
    well(&mut k, [x(0.624), 0.036], [0.026, 0.062]);
    for i in 0..9 { k.slab(Finish::Black, [x(0.624), -0.018 + 0.0135 * i as f32], [0.024, 0.0022], 0.0090); }
    well(&mut k, [x(0.624), -0.066], [0.026, 0.030]);
    let knob = |k: &mut Board, c: [f32; 2], r: f32| { k.add(Finish::Black, &turned(Vec3::new(c[0], c[1], 0.0036), Vec3::Z, &[[0.0, r], [0.004, r], [0.005, 0.72 * r], [0.018, 0.66 * r], [0.021, 0.5 * r], [0.021, 0.0]], 36)).slab(Finish::White, [c[0], c[1] + 0.5 * r], [0.0010, 0.22 * r], 0.0255); };
    knob(&mut k, [x(0.624), -0.066], 0.019);
    // the dials: two large, four small
    let c = x(0.400);
    well(&mut k, [c, 0.034], [0.182, 0.064]);
    k.dial(&Dial { x: c - 0.056, y: 0.034, r: 0.052, sweep: [-2.10, 2.10], marks: 8, steps: 5, says: &["0", "1", "2", "3", "4", "5", "6", "7"], needle: 0.0, red: 0.75 });
    k.dial(&Dial { x: c + 0.056, y: 0.034, r: 0.052, sweep: [-2.10, 2.10], marks: 7, steps: 4, says: &["0", "20", "40", "60", "80", "100", "120"], needle: 0.0, red: 2.0 });
    for (dx, dy, says, n) in [(-0.144f32, 0.030f32, ["E", "", "F"], 0.65f32), (-0.144, -0.030, ["C", "", "H"], 0.35), (0.144, 0.030, ["L", "", "H"], 0.5), (0.144, -0.030, ["8", "", "18"], 0.55)] {
        k.dial(&Dial { x: c + dx, y: 0.034 + dy, r: 0.027, sweep: [-1.0, 1.0], marks: 3, steps: 2, says: &says, needle: n, red: 2.0 });
    }
    k.slab(Finish::Amber, [c, -0.020], [0.010, 0.003], 0.0045).slab(Finish::Red, [c + 0.026, -0.020], [0.010, 0.003], 0.0045).slab(Finish::Red, [c - 0.026, -0.020], [0.010, 0.003], 0.0045);
    // under them, either side of the column
    well(&mut k, [x(0.256), -0.070], [0.034, 0.026]);
    for i in 0..3 { k.rocker([x(0.256) - 0.021 + 0.021 * i as f32, -0.070], [0.0085, 0.0180], if i == 0 { Finish::Amber } else { Finish::White }); }
    well(&mut k, [x(0.520), -0.070], [0.050, 0.026]);
    k.rocker([x(0.545), -0.070], [0.011, 0.0180], Finish::White).rocker([x(0.500), -0.070], [0.011, 0.0180], Finish::White);
    // a tall pocket and the wiper knob
    well(&mut k, [x(0.176), 0.034], [0.028, 0.064]);
    well(&mut k, [x(0.176), -0.070], [0.028, 0.026]);
    knob(&mut k, [x(0.176), -0.070], 0.018);
    // the stack: wireless, heater, tray, ash drawer
    let c = x(0.034);
    well(&mut k, [c, 0.073], [0.094, 0.026]);
    k.wireless([c, 0.073], [0.090, 0.023]);
    well(&mut k, [c, 0.012], [0.094, 0.024]);
    for (dy, q) in [(0.008f32, -0.030f32), (-0.009, 0.036)] {
        k.slab(Finish::Black, [c, 0.012 + dy], [0.072, 0.0018], 0.0060).slab(Finish::White, [c + q, 0.012 + dy], [0.0030, 0.0062], 0.0170);
    }
    for i in 0..5 { k.slab(Finish::White, [c - 0.060 + 0.030 * i as f32, 0.0305], [0.0070, 0.0010], 0.0042); }
    k.slab(Finish::Red, [c + 0.050, -0.0060], [0.022, 0.0012], 0.0042).slab(Finish::Dial, [c - 0.050, -0.0060], [0.022, 0.0012], 0.0042);
    well(&mut k, [c, -0.043], [0.094, 0.021]);
    k.slab(Finish::Black, [c, -0.030], [0.088, 0.0020], 0.0100);
    k.frame(Finish::Black, [c, -0.086], [0.094, 0.013], 0.003, 0.0020, 0.006).slab(Finish::Black, [c, -0.086], [0.030, 0.0030], 0.0110);
    // tall vents close the block on its right
    k.slab(Finish::Black, [x(-0.106), 0.0], [0.036, 0.102], 0.0045);
    for i in 0..15 { k.slab(Finish::Dial, [x(-0.106), -0.090 + 0.0128 * i as f32], [0.030, 0.0040], 0.0062); }
    k.slab(Finish::Black, [x(-0.106), 0.0], [0.034, 0.0050], 0.0090);
    k.fit(b, "dash", at(0.9845, y0, 0.946), Vec3::new(0.0, -0.052, -1.0), "dash");

    // the glove box lid and the shelf below it
    let mut k = Board::default();
    k.frame(Finish::Carpet, [0.0, 0.028], [0.226, 0.066], 0.010, 0.0030, 0.007);
    k.frame(Finish::Black, [-0.120, 0.034], [0.022, 0.015], 0.004, 0.0025, 0.007).slab(Finish::Silver, [-0.120, 0.034], [0.012, 0.010], 0.0080);
    k.frame(Finish::Carpet, [0.0, -0.076], [0.222, 0.027], 0.006, 0.0040, 0.008).slab(Finish::Dial, [0.0, -0.076], [0.220, 0.025], 0.002);
    k.fit(b, "dash vinyl", at(0.9285, -0.468, 0.944), Vec3::new(0.0, -0.052, -1.0), "dash");

    // the wheel: three flat arms with leather at their ends, a round horn button
    let (hub, axis) = (at(1.200, DRIVER, 1.010), Vec3::new(0.0, 0.46, -0.89).normalize());
    crate::wedge::helm(b, hub, axis, 0.188, 0.0145, &[(0.0, 0.017), (1.75, 0.017), (-1.75, 0.017)], 0.046, Finish::Black, Finish::Black, at(0.700, DRIVER, 0.745), at(-0.280, 0.320, 0.590));
    b.rides("stalks", stalks(hub, axis, 0.175), Finish::Black, 0.3, "steering column");
    b.rides("column cover", boxed(Vec3::ZERO, [0.048, 0.044, 0.085], 0.022).turned(Quat::from_rotation_x(axis.y.asin())).moved(hub - axis * 0.150), Finish::Black, 0.8, "steering column");
    pedals(b, 0.760, 0.560, &[[0.250, 0.026], [0.385, 0.052]], "bulkhead");
}

/// Between the seats: the selector in its gate with the transfer lever beside it, two cups, and a
/// box with a padded lid.
fn console(b: &mut Bench) {
    let body = boxed(at(1.120, 0.0, 0.610), [0.092, 0.058, 0.170], 0.018).with(&boxed(at(1.440, 0.0, 0.640), [0.084, 0.088, 0.210], 0.018));
    b.rides("console vinyl body", body, Finish::Carpet, 3.6, "front floor");
    b.rides("console vinyl lid", boxed(at(1.500, 0.0, 0.752), [0.088, 0.030, 0.170], 0.018), Finish::Carpet, 1.0, "front floor");
    b.rides("console cups", boxed(at(1.275, 0.0, 0.738), [0.086, 0.016, 0.050], 0.010), Finish::Black, 0.5, "front floor");
    let cups = [0.042f32, -0.042].iter().fold(Mesh::default(), |m, y| m.with(&turned(at(1.275, *y, 0.752), Vec3::Y, &[[0.0, 0.0], [0.001, 0.030], [0.010, 0.032], [0.012, 0.036], [0.010, 0.039], [0.0, 0.039]], 32)));
    b.rides("cup rings", cups, Finish::Rubber, 0.2, "front floor");
    let mut k = Board::default();
    k.slab(Finish::Black, [0.0, 0.0], [0.080, 0.105], 0.006).frame(Finish::Black, [0.022, 0.0], [0.034, 0.088], 0.005, 0.0024, 0.011).slab(Finish::Dial, [0.034, 0.0], [0.014, 0.080], 0.008).slab(Finish::Rubber, [0.008, 0.0], [0.007, 0.078], 0.009).slab(Finish::Rubber, [-0.052, 0.0], [0.008, 0.070], 0.009);
    for i in 0..6 {
        k.slab(if i == 0 { Finish::Red } else { Finish::White }, [0.034, 0.066 - 0.026 * i as f32], [0.0045, 0.0010], 0.0090);
    }
    k.fit(b, "selector", at(1.095, 0.0, 0.670), Vec3::new(0.0, 1.0, -0.10), "front floor");
    let top = at(1.050, -0.008, 0.838);
    b.rides("selector lever", rod(at(1.085, -0.008, 0.675), top, 0.0075), Finish::Chrome, 0.7, "front floor");
    b.rides("selector handle", boxed(top + Vec3::Y * 0.008, [0.052, 0.0135, 0.0165], 0.011), Finish::Black, 0.2, "front floor");
    b.rides("transfer lever", lever(at(1.120, 0.052, 0.675), at(1.105, 0.056, 0.765)), Finish::Black, 0.9, "front floor");
}

fn joints(b: &mut Bench) {
    for (x, y, reach, kn) in [
        ("screen frame", "scuttle box", 0.12, 8.0), ("screen frame", "screen post ~", 0.12, 8.0), ("screen frame", "roof", 0.05, 7.0), ("screen frame", "screen header", 0.12, 6.0),
        ("quarter panel ~", "roof", 0.04, 7.0), ("quarter panel ~", "rear post ~", 0.09, 7.0), ("quarter panel ~", "tail post ~", 0.09, 7.0), ("quarter panel ~", "rear wheelhouse ~", 0.06, 7.0),
        ("tail post ~", "tail sill", 0.12, 9.0), ("tail sill", "cargo floor", 0.06, 8.0), ("tail sill", "quarter panel ~", 0.09, 7.0), ("tail sill", "tail panel", 0.09, 6.0),
        ("rear wheelhouse ~", "cargo floor", 0.06, 7.0), ("cargo floor", "front floor", 0.05, 9.0), ("cargo floor", "sill ~", 0.09, 8.0), ("rear wheelhouse ~", "rear post ~", 0.09, 7.0),
        ("front wing ~", "nose panel", 0.03, 6.0), ("nose panel", "radiator support", 0.09, 6.0), ("nose panel", "grille", 0.05, 2.5), ("front wheelhouse ~", "apron ~", 0.06, 7.0), ("front wheelhouse ~", "front wing ~", 0.07, 6.0),
        ("apron ~", "bulkhead", 0.06, 8.0), ("radiator support", "apron ~", 0.07, 7.0), ("hood frame", "hood", 0.060, 5.0), ("tailgate frame", "tailgate", 0.035, 5.0),
        // the rails are welded to the body all along
        ("front floor", "frame rail ~", 0.05, 14.0), ("cargo floor", "frame rail ~", 0.07, 12.0), ("apron ~", "frame horn ~", 0.07, 11.0), ("bulkhead", "frame rail ~", 0.07, 11.0), ("radiator support", "frame horn ~", 0.06, 10.0),
    ] {
        b.weld(x, y, reach, 0.045, kn);
    }
    b.weld("front wing ~", "apron ~", 0.09, 0.15, 7.0);
    b.weld("front wing ~", "screen frame", 0.04, 0.10, 6.0);
    b.bolt("front wing ~", "hinge post ~", at(0.640, 0.790, 0.580), 14.0);
    b.bolt("front wing ~", "hinge post ~", at(0.640, 0.790, 0.960), 14.0);
    for d in [-0.026, 0.026] {
        b.bolt("front bumper bracket ~", "frame horn ~", at(-0.570, 0.385, 0.548 + d), 28.0);
        b.bolt("front bumper bracket ~", "front bumper", at(-0.722, 0.385, 0.590 + d), 20.0);
        b.bolt("rear bumper bracket ~", "frame rail ~", at(3.270, 0.464, 0.562 + d), 28.0);
        b.bolt("rear bumper bracket ~", "rear bumper", at(3.460, 0.464, 0.572 + d), 20.0);
    }
    for d in [0.0, 0.05] {
        // the hinges hold the skin as well as the frame under it
        b.bolt("hood", "scuttle box", at(0.470 + d, 0.56, 1.085), 10.0);
        b.bolt("hood frame", "scuttle box", at(0.480 + d, 0.50, 1.060), 10.0);
    }
    b.bolt_once("hood frame", "radiator support", at(-0.540, 0.0, 0.935), 7.0);
    for h in [0.620, 0.930] {
        b.bolt("front door ~", "hinge post ~", at(0.660, 0.780, h), 36.0);
        b.bolt("rear door ~", "centre post ~", at(1.640, 0.785, h), 34.0);
    }
    b.bolt("front door ~", "centre post ~", at(1.605, 0.785, 0.960), 26.0);
    b.bolt("rear door ~", "rear post ~", at(2.385, 0.785, 0.960), 26.0);
    b.bolt("tailgate", "rear header", at(3.090, 0.360, 1.555), 20.0);
    b.bolt("tailgate", "tail sill", at(3.375, 0.300, 0.690), 22.0);
    b.bolt("tailgate", "tail post ~", at(3.240, 0.680, 1.060), 8.0);
    b.bolt("engine block", "engine crossmember", at(0.060, 0.110, 0.440), 70.0);
    b.bolt_once("transfer case", "gearbox crossmember", at(1.090, 0.0, 0.380), 60.0);
    b.bolt("radiator", "radiator support", at(-0.510, 0.370, 0.850), 6.0);
    b.bolt("radiator", "radiator support", at(-0.510, 0.370, 0.620), 6.0);
    for u in [-0.40, -0.24] {
        b.bolt_once("battery", "apron right", at(u, -0.530, 0.800), 8.0);
    }
    for y in [0.33, 0.47] {
        b.bolt_once("brake booster", "bulkhead", at(0.560, y, 0.860), 9.0);
    }
    for y in [-0.32, -0.08] {
        b.bolt_once("heater box", "bulkhead", at(0.565, y, 0.810), 6.0);
    }
    b.bolt("fuel tank", "frame rail ~", at(2.990, 0.360, 0.540), 14.0);
    b.bolt("tow bar", "frame rail ~", at(3.290, 0.460, 0.500), 26.0);
    b.bolt_once("silencer left", "frame rail left", at(1.600, 0.380, 0.350), 3.0);
    b.bolt_once("silencer left", "frame rail left", at(1.920, 0.380, 0.350), 3.0);
    b.bolt_once("tail pipe left", "frame rail left", at(2.930, 0.440, 0.500), 2.0);
    for u in [1.900, 2.120] {
        b.bolt("rear seat vinyl base", "front floor", at(u, 0.480, 0.450), 14.0);
    }
    b.weld("dash", "scuttle box", 0.14, 0.16, 7.0);
    b.bolt("dash", "hinge post ~", at(0.720, 0.735, 0.980), 9.0);
    b.bolt_once("steering column", "dash", at(0.985, DRIVER, 0.900), 8.0);
    b.bolt_once("steering column", "bulkhead", at(0.570, DRIVER, 0.720), 6.0);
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
