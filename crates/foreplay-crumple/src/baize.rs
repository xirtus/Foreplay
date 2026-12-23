// SPDX-License-Identifier: MPL-2.0
//! Baize: an army cross-country van of the seventies. The driver sits over the front wheels
//! beside the engine, flat green sheet all round, and the axles run high above the hubs with
//! a pair of gears at each wheel, so that hardly anything hangs low.

use crate::kit::{Bench, Car, Drives, Finish, Piece, Trim, Tyre, at, blob, boxed, metal, resample, rod, turned};
use crate::outfit::{Dials, Sprung, battery, corners, exhaust, helm, pedals, radiator, round_lamp, settle, skin_of, wheel_box, wheels};
use crate::ranch::{Hut, Ladder, belt, button_lamp, lever, pair_of_seats, pane, slats, steering_box, straight};
use crate::rig::Fix;
use crate::shape::{Curve, Mesh, ease, path};
use crate::works::{bead, beam, glide, smooth_max, steel_wheel};
use bevy_math::{Quat, Vec2, Vec3};
use std::f32::consts::{FRAC_PI_2, PI};

pub const CAR: Car = Car {
    name: "baize",
    trim: Trim { paint: [0.088, 0.112, 0.056], second: [0.088, 0.112, 0.056], metal: 0.0, seats: [0.030, 0.034, 0.028], carpet: [0.030, 0.032, 0.030] },
    weighs: 2300.0,
    drives: Drives { low: false, top_speed: 33.0, to_sixty: 24.0, grip: 0.76, front_drive: 0.5, redline_rpm: 5000.0, drag_area: 2.30, spring: 60_000.0 },
    make,
};

const REAR: f32 = 2.300;
const TRACK: f32 = 1.540;
const TYRE: Tyre = Tyre { r: 0.420, wide: 0.230, bead: 0.2032, hub: 0.405, blocks: true };
const GAP: f32 = 0.0035;
/// Under the windows, and the edge of the roof.
const BELT: f32 = 1.455;
const GUTTER: f32 = 2.055;
const FLOOR: f32 = 0.900;

const LADDER: Ladder = Ladder {
    rail: &[[-0.740, 0.380, 0.740], [-0.40, 0.380, 0.740], [0.60, 0.380, 0.740], [2.00, 0.380, 0.740], [3.160, 0.380, 0.740]],
    half: [0.030, 0.060],
    mm: 3.4,
    kg: 78.0,
    horn: [-0.420, 2.6],
    cross: &[("nose crossmember", -0.710, 0.0), ("engine crossmember", -0.260, 0.070), ("gearbox crossmember", 0.700, 0.030), ("axle crossmember", 1.720, 0.0), ("tail crossmember", 3.120, 0.0)],
    tyre: TYRE,
    base: REAR,
    track: [TRACK, TRACK],
    gear: [0.140, 0.0],
    discs: [false, false],
    sprung: [Sprung::Leaves { y: 0.500, half: 0.560, n: 4, up: 0.050 }, Sprung::Leaves { y: 0.500, half: 0.600, n: 5, up: 0.050 }],
    axle_kg: [105.0, 100.0],
    transfer: [0.850, 0.600],
    portal: 0.125,
};

const HUT: Hut = Hut {
    skin: whole,
    floor: [-0.670, 3.100, 0.860, FLOOR],
    hump: 0.0,
    bulkhead: [-0.690, 0.890, 0.780, 1.470],
    sill: [0.865, 0.790],
    sill_run: [0.660, 1.780],
    posts: &[
        ("hinge post", 0.034, &[[-0.640, 0.925], [-0.640, 1.450]]),
        ("screen post", 0.020, &[[-0.590, 1.430], [-0.540, 1.560], [-0.350, 2.035]]),
        ("centre post", 0.030, &[[0.268, 1.080], [0.268, 2.040]]),
        ("rear post", 0.034, &[[0.790, 0.790], [0.790, 2.040]]),
        ("back post", 0.034, &[[1.785, 1.080], [1.785, 2.040]]),
        ("tail post", 0.034, &[[3.060, 0.925], [3.060, 2.035]]),
    ],
    rail: &[[-0.340, 2.046], [1.200, 2.052], [3.070, 2.044]],
    bows: &[("screen header", -0.315, 0.800), ("roof bow 1", 0.268, 0.800), ("roof bow 2", 0.790, 0.800), ("roof bow 3", 1.785, 0.800), ("rear header", 3.055, 0.800)],
    roof: 2.170,
    deep: [0.046, 0.020],
    steel: [2.6e8, 4.0e8],
};

/// Behind the front axle, out from the middle, above the road.
fn q(p: Vec3) -> Vec3 {
    Vec3::new(-p.z, p.x.abs(), p.y)
}

/// The front: an upright face, a short ledge, and the glass leaning back from it.
fn nose(h: f32) -> f32 {
    glide(&[[0.60, -0.772], [0.90, -0.775], [1.25, -0.772], [1.340, -0.764], [1.385, -0.735], [1.480, -0.655], [1.520, -0.632], [1.60, -0.592], [1.80, -0.494], [2.00, -0.396], [2.20, -0.300]], h)
}

fn tail(h: f32) -> f32 {
    glide(&[[0.60, 3.130], [1.60, 3.130], [2.20, 3.095]], h)
}

fn side(h: f32) -> f32 {
    glide(&[[0.60, 0.940], [0.75, 0.948], [1.20, 0.950], [1.45, 0.947], [1.56, 0.942], [1.80, 0.926], [2.05, 0.908], [2.20, 0.896]], h)
}

fn whole(p: Vec3) -> f32 {
    let v = q(p);
    // three long ribs stiffen the sheet behind the doors
    let ribs = [1.640f32, 1.760, 1.880].iter().map(|h| ease(0.022, 0.008, (v.z - h).abs())).sum::<f32>() * ease(1.830, 1.850, v.x) * ease(3.010, 2.990, v.x);
    let wall = v.y - side(v.z) - 0.0050 * ribs;
    let roof = glide(&[[-0.60, 2.070], [-0.33, 2.105], [-0.15, 2.142], [0.15, 2.162], [1.20, 2.170], [2.80, 2.168], [3.13, 2.155]], v.x) - 0.022 * (v.y / 0.85).powf(2.4)
        - 0.005 * ease(0.022, 0.006, (v.x - 0.560).abs()) * ease(0.9, 0.8, v.y);
    let lid = smooth_max(v.z - roof, wall * 0.995, 0.095);
    let e = 0.004;
    let lean = (nose(v.z + e) - nose(v.z - e)) / (2.0 * e);
    let front = smooth_max(lid, (nose(v.z) - v.x + 0.012 * (v.y / 0.9).powi(4)) / (1.0 + lean * lean).sqrt(), 0.036);
    smooth_max(front, (v.x - tail(v.z)) * 0.99, 0.050)
}

const FRONT_ARCH: [[f32; 2]; 6] = [[-0.480, 0.20], [-0.455, 0.720], [-0.290, 0.995], [0.330, 0.995], [0.590, 0.660], [0.610, 0.20]];
const REAR_ARCH: [[f32; 2]; 6] = [[1.790, 0.20], [1.810, 0.660], [1.990, 0.995], [2.610, 0.995], [2.760, 0.740], [2.780, 0.20]];

fn arch(p: Vec3) -> f32 {
    let v = q(p);
    if v.y < 0.50 { return 0.2; }
    let w = Vec2::new(v.x, v.z);
    corners(w, &FRONT_ARCH, 0.030).min(corners(w, &REAR_ARCH, 0.030))
}

fn hem_line(u: f32) -> f32 {
    glide(&[[-0.80, 0.735], [-0.45, 0.735], [0.58, 0.645], [1.82, 0.645], [2.75, 0.720], [3.15, 0.720]], u)
}

/// One of the two panes in front.
fn wind(p: Vec3) -> f32 {
    let v = q(p);
    corners(Vec2::new(v.y, v.z), &[[0.056, 1.545], [0.822, 1.545], [0.806, 2.005], [0.056, 2.005]], 0.022).max(v.x - nose(v.z) - 0.050)
}

fn side_glass(p: Vec3) -> [f32; 3] {
    let v = q(p);
    let w = Vec2::new(v.x, v.z);
    [
        corners(w, &[[-0.500, 1.575], [-0.318, 1.975], [0.165, 1.975], [0.165, 1.575]], 0.016),
        corners(w, &[[0.390, 1.560], [0.390, 1.940], [0.460, 1.940], [0.460, 1.560]], 0.050),
        corners(w, &[[0.945, 1.560], [0.945, 1.975], [1.630, 1.975], [1.630, 1.560]], 0.016),
    ].map(|d| d.max(0.60 - v.y))
}

/// Where the front door starts: upright, then along the glass.
fn fore(h: f32) -> f32 {
    glide(&[[0.60, -0.688], [1.440, -0.688], [1.500, -0.622], [1.60, -0.545], [1.80, -0.447], [2.06, -0.320]], h)
}

const AFT: f32 = 0.240;
const SLIT: [f32; 2] = [0.840, 1.738];

fn side_door(p: Vec3) -> f32 {
    let v = q(p);
    corners(Vec2::new(v.x, v.z), &[[SLIT[0] + 0.02, 0.710], [SLIT[1] - 0.10, 0.710], [SLIT[1] - 0.02, 0.800], [SLIT[1] - 0.02, 2.020], [SLIT[0] + 0.02, 2.020]], 0.020).max(0.60 - v.y)
}

fn gate(p: Vec3) -> f32 {
    let v = q(p);
    corners(Vec2::new(v.y, v.z), &[[-0.5, 0.790], [0.565, 0.790], [0.565, 1.950], [-0.5, 1.950]], 0.025).max(2.95 - v.x)
}

fn lay(u: f32, y: f32, h: f32, off: f32) -> Vec3 {
    settle(&whole, at(u, y, h), off)
}

fn mild() -> crate::vehicle::Matter {
    metal(1.95e8, 3.3e8, 0.85)
}

/// Middle of a headlamp: out from the middle, above the road.
const LAMP: [f32; 2] = [0.765, 1.005];

fn panels(b: &mut Bench) {
    let mild = mild();
    let fold = |m: Mesh, r: f32, d: f32| m.hem(r, d, |p| p.x.abs() > 1e-4);
    let skin = skin_of(whole, at(3.17, 0.0, 0.62), at(-0.82, 0.98, 2.20), 0.017, 0.0005);
    let all = |p: Vec3| side_glass(p).into_iter().fold(9.0, f32::min);
    let glass = skin.clone();
    let s = skin.drop(|p| p.y - hem_line(-p.z)).drop(arch).drop(wind).drop(all);

    b.stage = 5;
    pane(b, "windscreen ~", &glass.keep(|p| wind(p) + 0.004), false, true, 6.5, [0.012, 0.007], "screen frame");
    for (i, (n, on, kg)) in [("front door glass ~", "front door ~", 4.2f32), ("corner window ~", "side panel ~", 1.4), ("rear door glass ~", "rear door ~", 5.4)].into_iter().enumerate() {
        b.stage = 6;
        pane(b, n, &glass.keep(|p| side_glass(p)[i] + 0.004), false, false, kg, [0.012, 0.007], on);
    }
    b.rides("front glass divider ~", beam(&[1.565f32, 1.77, 1.985].map(|h| lay(-0.190, 0.93, h, -0.002)), 0.008, 0.007), Finish::Alloy, 0.4, "front door ~");

    let (back, s) = (s.keep(|p| gate(p) + GAP), s.drop(|p| gate(p) - GAP));
    b.stage = 2;
    let (roof, s) = (s.keep(|p| GUTTER - p.y), s.drop(|p| GUTTER - p.y));
    b.sheet("roof", fold(roof, 0.002, 0.012).both(), Finish::Paint, 1.1, 38.0, &mild);
    let ahead = |p: Vec3| -p.z - fore(p.y);
    let front = |p: Vec3| ahead(p) + GAP;
    b.sheet("screen frame", fold(s.keep(|p| front(p).max(BELT - p.y)), 0.002, 0.014).both(), Finish::Paint, 1.2, 9.0, &mild);
    b.stage = 7;
    let hole = |p: Vec3| (p.x.abs() - 0.300).max((p.y - 1.170).abs() - 0.168);
    b.sheet("nose panel", fold(s.keep(|p| front(p).max(p.y - BELT)), 0.002, 0.014).drop(hole).drop(|p| (Vec2::new(p.x - LAMP[0], p.y - LAMP[1]).length() - 0.092).max(-p.z + 0.70)).both(), Finish::Paint, 1.2, 17.0, &mild);
    let s = s.keep(|p| -front(p) + 2.0 * GAP);
    b.stage = 6;
    let door = s.keep(|p| -p.z - AFT + GAP);
    b.sheet("front door ~", fold(door, 0.0020, 0.024), Finish::Paint, 1.1, 19.0, &mild);
    let s = s.keep(|p| AFT + GAP + p.z);
    b.sheet("rear door ~", fold(s.keep(|p| side_door(p) + GAP), 0.0020, 0.024), Finish::Paint, 1.1, 20.0, &mild);
    let s = s.drop(|p| side_door(p) - GAP);
    b.stage = 2;
    b.sheet("side panel ~", fold(s.keep(|p| -p.z - 1.20), 0.0020, 0.016), Finish::Paint, 1.1, 11.0, &mild);
    b.sheet("quarter panel ~", fold(s.keep(|p| (1.20 + p.z).max(0.300 - p.x.abs())), 0.0020, 0.016), Finish::Paint, 1.1, 23.0, &mild);
    b.sheet("tail panel", s.keep(|p| (1.20 + p.z).max(p.x.abs() - 0.304)).both(), Finish::Paint, 1.1, 2.0, &mild);
    b.weld("tail panel", "quarter panel ~", 0.03, 0.03, 8.0);
    b.stage = 6;
    b.sheet("tailgate", fold(back.clone(), 0.0020, 0.020).both(), Finish::Paint, 1.1, 17.0, &mild);
    b.sheet("tailgate frame", back.offset(-0.020).keep(|p| (-(gate(p) + 0.075)).min((p.y - 1.250).abs() - 0.060).max(gate(p) + 0.014)).hem(0.004, 0.008, |p| p.x.abs() > 1e-4).both(), Finish::Under, 1.4, 11.0, &mild);

    // rubbing strips along the widest line
    for (n, a, z, on, stage) in [("front door", -0.560f32, 0.170f32, "front door ~", 6), ("corner", 0.300, 0.610, "side panel ~", 2), ("rear door", 0.930, 1.500, "rear door ~", 6), ("quarter", 1.830, 3.000, "quarter panel ~", 2)] {
        b.stage = stage;
        let l: Vec<Vec3> = (0..=24).map(|i| lay(a + (z - a) * i as f32 / 24.0, 0.95, 1.175, 0.0)).collect();
        b.rides(&format!("{n} strip ~"), Mesh::sweep(&l, &[[-0.018, -0.002], [0.018, -0.002], [0.018, 0.014], [0.012, 0.020], [-0.012, 0.020], [-0.018, 0.014]].map(Vec2::from), true, false, |_| Vec3::X, |_| 1.0), Finish::Rubber, 0.4, on);
    }
    b.stage = 2;
    let drip: Vec<Vec3> = path(&[at(-0.315, 0.90, 2.060), at(-0.20, 0.92, 2.062), at(3.03, 0.92, 2.062), at(3.09, 0.87, 2.060)], 0.03).into_iter().map(|p| settle(&whole, p, 0.002)).collect();
    b.rides("gutter ~", Mesh::sweep(&drip, &[[-0.007, -0.004], [0.007, -0.004], [0.008, 0.009], [0.003, 0.011], [-0.007, 0.008]].map(Vec2::from), true, false, |_| Vec3::X, |_| 1.0), Finish::Paint, 1.4, "roof rail ~");
}

/// Dots along a line: rivets, or the heads of small bolts.
fn rivets(l: &[Vec3], n: usize, r: f32) -> Mesh {
    resample(l, n).into_iter().fold(Mesh::default(), |m, p| m.with(&blob(Vec3::splat(r)).moved(p)))
}

fn face(b: &mut Bench) {
    let bar = metal(3.1e8, 4.7e8, 0.6);
    b.stage = 8;
    let on = |y: f32, h: f32, d: f32| at(nose(h) - d, y, h);
    let mut m = slats(|y, h| on(y, h, 0.004), 0.300, 1.010, 1.330, 4, 0.016, 0.014);
    m.add(&bead(&resample(&[on(-0.306, 0.998, 0.010), on(0.306, 0.998, 0.010), on(0.306, 1.342, 0.010), on(-0.306, 1.342, 0.010)], 200), 0.011, 0.018, true));
    b.caged("grille", m, Mesh::grid(16, 28, |s, t| on(0.306 * (2.0 * t - 1.0), 0.998 + 0.344 * s, 0.006)), Finish::Black, 1.6, 4.0, &bar);
    b.rides("grille screen", Mesh::grid(8, 20, |s, t| on(0.298 * (2.0 * t - 1.0), 1.003 + 0.334 * s, -0.030)), Finish::Black, 0.5, "grille");
    round_lamp(b, "headlamp", on(LAMP[0], LAMP[1], -0.002), Vec3::Z, 0.089, "nose panel");
    let c = on(LAMP[0], LAMP[1], 0.0);
    b.rides("headlamp ring ~", turned(c, Vec3::Z, &[[-0.004, 0.090], [0.014, 0.091], [0.018, 0.098], [0.014, 0.108], [-0.004, 0.111]], 72), Finish::Black, 0.4, "nose panel");
    b.rides("turning lamp foot ~", boxed(on(0.735, 1.190, 0.012), [0.052, 0.028, 0.016], 0.007), Finish::Black, 0.2, "nose panel");
    b.rides("turning lamp ~", boxed(on(0.735, 1.190, 0.030), [0.044, 0.021, 0.010], 0.008), Finish::Amber, 0.1, "nose panel");
    // pads for the snow plough, two each side, each with its bolts
    let mut pads = Mesh::default();
    for (y, h, up) in [(0.430f32, 1.255f32, 1.0f32), (0.470, 0.985, -1.0)] {
        let k = [[-0.085f32, 0.075f32], [0.085, 0.075], [0.085, -0.030], [0.035, -0.080], [-0.035, -0.080], [-0.085, -0.030]];
        let ring: Vec<Vec2> = k.iter().map(|w| Vec2::new(w[0], w[1] * up)).collect();
        pads.add(&Mesh::grid(2, 60, |s, t| {
            let f = t * 6.0;
            let (i, r) = ((f as usize).min(5), f.fract());
            let p = ring[i].lerp(ring[(i + 1) % 6], if t >= 1.0 { 1.0 } else { r }) * s.max(0.002);
            on(y + p.x, h + p.y, 0.010)
        }));
        pads.add(&bead(&resample(&ring.iter().map(|w| on(y + w.x, h + w.y, 0.005)).collect::<Vec<_>>(), 120), 0.004, 0.006, true));
        for w in &ring {
            pads.add(&blob(Vec3::splat(0.008)).moved(on(y + w.x * 0.78, h + w.y * 0.78, 0.012)));
        }
    }
    b.rides("plough pad ~", pads, Finish::Paint, 1.4, "nose panel");
    let seam = |h: f32| rivets(&(0..=20).map(|i| lay(nose(h), 0.040 + 0.860 * i as f32 / 20.0, h, 0.0)).collect::<Vec<_>>(), 22, 0.0052);
    b.rides("nose rivets ~", seam(1.425).with(&seam(0.760)), Finish::Paint, 0.2, "nose panel");
    b.rides("horn", turned(lay(-0.60, 0.560, 1.500, 0.004) - Vec3::X * 1.12, Vec3::new(0.0, 0.25, 1.0), &[[0.0, 0.0], [0.0, 0.040], [0.020, 0.050], [0.034, 0.048], [0.040, 0.036], [0.036, 0.0]], 40), Finish::Black, 1.0, "screen frame");
    b.rides("marker ~", boxed(lay(-0.720, 0.830, 1.400, 0.010), [0.036, 0.013, 0.024], 0.009), Finish::Black, 0.2, "nose panel");
    // the bumper: a deep channel on two gussets
    let l: Vec<Vec3> = (0..=40).map(|i| at(-0.850, 0.930 * (i as f32 / 20.0 - 1.0), 0.845)).collect();
    b.sheet("front bumper", beam(&l, 0.030, 0.056), Finish::Black, 3.2, 23.0, &bar);
    b.sheet("front bumper bracket ~", beam(&[at(-0.820, 0.380, 0.800), at(-0.76, 0.380, 0.770), at(-0.650, 0.380, 0.740)], 0.012, 0.056), Finish::Under, 5.0, 4.0, &bar);
    b.rides("bumper bolts", [-0.70f32, -0.50, -0.38, 0.38, 0.50, 0.70].iter().fold(Mesh::default(), |m, y| m.with(&turned(at(-0.880, *y, 0.845), Vec3::Z, &[[0.0, 0.014], [0.010, 0.014], [0.012, 0.0]], 6))), Finish::Steel, 0.4, "front bumper");
    b.rides("bumper markers", [-0.860f32, 0.860].iter().fold(Mesh::default(), |m, y| m.with(&boxed(at(-0.8815, *y, 0.845), [0.046, 0.034, 0.0015], 0.001))), Finish::White, 0.1, "front bumper");
    b.rides("tow jaw", boxed(at(-0.890, 0.0, 0.872), [0.045, 0.012, 0.045], 0.008).with(&boxed(at(-0.890, 0.0, 0.815), [0.045, 0.012, 0.045], 0.008)).with(&rod(at(-0.905, 0.0, 0.795), at(-0.905, 0.0, 0.905), 0.012)).with(&crate::outfit::hoop(at(-0.905, 0.0, 0.925), Vec3::X, 0.024, 0.005, 0.005)), Finish::Black, 4.5, "front bumper");
    b.rides("front plate", boxed(at(-0.8815, 0.300, 0.845), [0.170, 0.046, 0.0012], 0.001), Finish::White, 0.3, "front bumper");
    b.sheet("skid plate", Mesh::grid(22, 40, |s, t| at(-0.730 + 0.50 * s, 0.34 * (2.0 * t - 1.0), 0.690 - 0.090 * ease(0.0, 0.8, s) + 0.005 * (s * 25.0).sin())), Finish::Under, 2.5, 8.0, &bar);
    b.weld("skid plate", "nose crossmember", 0.10, 0.05, 9.0);
}

fn stern(b: &mut Bench) {
    let bar = metal(3.1e8, 4.7e8, 0.6);
    b.stage = 2;
    let on = |y: f32, h: f32, d: f32| at(tail(h) + d, y, h);
    button_lamp(b, "tail lamp", on(0.750, 0.905, 0.012), Vec3::NEG_Z, 0.042, 0.034, Finish::Red, "quarter panel ~");
    button_lamp(b, "rear turning lamp", on(0.750, 1.010, 0.012), Vec3::NEG_Z, 0.042, 0.034, Finish::Amber, "quarter panel ~");
    b.rides("tail lamp box ~", boxed(on(0.750, 0.957, 0.004), [0.062, 0.115, 0.010], 0.008), Finish::Black, 0.8, "quarter panel ~");
    b.rides("work lamp", boxed(on(0.770, 1.790, 0.075), [0.075, 0.055, 0.030], 0.014).with(&rod(on(0.770, 1.720, 0.0), on(0.770, 1.740, 0.075), 0.010)), Finish::Black, 1.0, "quarter panel left");
    b.rides("work lamp glass", Mesh::grid(12, 18, |s, t| { let (p, r) = (1.0 - 2.0 * t, 2.0 * s - 1.0); on(0.770 + 0.064 * p, 1.790 + 0.044 * r, 0.1065 + 0.0008 * (p * 26.0).sin()) }), Finish::LampGlass, 0.1, "quarter panel left");
    b.rides("rear plate", boxed(on(0.755, 1.130, 0.010), [0.130, 0.055, 0.001], 0.001).with(&boxed(on(0.755, 1.130, 0.005), [0.136, 0.061, 0.004], 0.002)), Finish::White, 0.4, "quarter panel left");
    b.rides("louvres ~", (0..6).fold(Mesh::default(), |m, i| m.with(&boxed(lay(2.930, 0.93, 1.720 + 0.026 * i as f32, 0.003), [0.007, 0.0045, 0.052], 0.003))), Finish::Paint, 0.3, "quarter panel ~");
    b.rides("roof steps", [0.40f32, -0.40].iter().fold(Mesh::default(), |m, y| m.with(&Mesh::tube(&path(&[on(y - 0.085, 2.085, -0.02), on(y - 0.080, 2.085, 0.055), on(y + 0.080, 2.085, 0.055), on(y + 0.085, 2.085, -0.02)], 0.01), 0.011, 12))), Finish::Black, 1.2, "roof");
    let l: Vec<Vec3> = (0..=30).map(|i| at(3.215, 0.930 * (i as f32 / 15.0 - 1.0), 0.745)).collect();
    b.sheet("rear bumper", beam(&l, 0.036, 0.062), Finish::Black, 3.2, 25.0, &bar);
    b.sheet("rear bumper bracket ~", beam(&[at(3.060, 0.380, 0.740), at(3.12, 0.380, 0.742), at(3.186, 0.380, 0.745)], 0.012, 0.054), Finish::Under, 5.0, 3.4, &bar);
    b.rides("tow hook", rod(at(3.24, 0.0, 0.70), at(3.34, 0.0, 0.690), 0.024).with(&crate::outfit::hoop(at(3.375, 0.0, 0.690), Vec3::X, 0.036, 0.012, 0.012)).with(&boxed(at(3.252, 0.0, 0.700), [0.070, 0.090, 0.008], 0.003)), Finish::Iron, 6.0, "rear bumper");
    b.rides("rear reflector ~", turned(at(3.250, 0.830, 0.745), Vec3::NEG_Z, &[[0.0, 0.040], [0.006, 0.038], [0.009, 0.0]], 40), Finish::Red, 0.1, "rear bumper");
    b.rides("rear mud flap ~", Mesh::grid(14, 14, |s, t| at(2.900 + 0.030 * s * s, 0.640 + 0.270 * t, 0.720 - 0.340 * s)).thick(0.006), Finish::Rubber, 1.6, "quarter panel ~");
    b.rides("front mud flap ~", Mesh::grid(12, 14, |s, t| at(0.620 + 0.020 * s * s, 0.650 + 0.250 * t, 0.700 - 0.260 * s)).thick(0.006), Finish::Rubber, 1.2, "side panel ~");
    // the spare hangs on the door, a little right of the middle
    let (rim, _) = steel_wheel(TYRE.bead, 0.089, 8, [0.014, 0.014], 5);
    let m = at(tail(1.29) + 0.150, -0.080, 1.290);
    let turn = Quat::from_rotation_y(FRAC_PI_2);
    b.lump("spare wheel", Tyre { hub: TYRE.r, ..TYRE }.mesh().turned(turn).moved(m), Finish::Tyre, 26.0, "spare wheel");
    b.inner("spare wheel rim", rim.turned(turn).moved(m), Finish::Paint, 14.0, "spare wheel");
    let back = |y: f32, h: f32| at(tail(h) + 0.020, y, h);
    b.inner("spare wheel carrier", boxed(back(-0.080, 1.290), [0.190, 0.034, 0.012], 0.004).with(&boxed(back(-0.080, 1.290), [0.034, 0.190, 0.012], 0.004)).with(&rod(back(-0.080, 1.290), m, 0.050)), Finish::Black, 5.0, "spare wheel");
    for (y, h) in [(-0.240, 1.290), (0.080, 1.290), (-0.080, 1.130), (-0.080, 1.450)] {
        b.bolt_once("spare wheel", "tailgate", at(tail(h) - 0.002, y, h), 14.0);
        b.bolt_once("spare wheel", "tailgate frame", at(tail(h) - 0.012, y, h), 14.0);
    }
    b.stage = 6;
    let hinge = |h: f32| rod(back(-0.592, h - 0.045), back(-0.592, h + 0.045), 0.012).with(&boxed(back(-0.500, h), [0.085, 0.022, 0.006], 0.004)).with(&boxed(back(-0.640, h), [0.045, 0.022, 0.006], 0.004));
    b.rides("tailgate hinges", hinge(0.930).with(&hinge(1.420)).with(&hinge(1.830)), Finish::Black, 1.8, "tailgate");
    b.rides("tailgate handle", boxed(back(0.480, 1.350), [0.110, 0.014, 0.010], 0.006).with(&turned(back(0.530, 1.350), Vec3::NEG_Z, &[[-0.02, 0.022], [0.006, 0.022], [0.012, 0.0]], 24)), Finish::Black, 0.8, "tailgate");
}

fn trim(b: &mut Bench) {
    b.stage = 6;
    // strap hinges on the outside, and pull handles
    let strap = |u: f32, h: f32, long: f32| {
        let on = |d: f32| lay(u + d, 0.95, h, 0.004);
        let mut m = rod(on(0.0) + Vec3::Y * 0.044, on(0.0) - Vec3::Y * 0.044, 0.011);
        for i in 0..8 {
            let k = i as f32 / 7.0;
            m.add(&boxed(on(0.012 + long * k), [0.004, 0.030 - 0.018 * k, 0.012], 0.003));
        }
        m.with(&boxed(on(-0.026), [0.004, 0.028, 0.020], 0.003)).with(&blob(Vec3::splat(0.007)).moved(on(0.040) + Vec3::X * 0.004)).with(&blob(Vec3::splat(0.007)).moved(on(long - 0.01) + Vec3::X * 0.004))
    };
    b.rides("front door hinges ~", strap(-0.686, 0.860, 0.100).with(&strap(-0.686, 1.380, 0.100)), Finish::Black, 1.6, "front door ~");
    b.rides("rear door hinges ~", strap(SLIT[0], 0.980, 0.100).with(&strap(SLIT[0], 1.390, 0.100)), Finish::Black, 1.6, "rear door ~");
    for (n, u) in [("front door", 0.170f32), ("rear door", 1.660)] {
        let c = lay(u, 0.95, 1.330, 0.003);
        b.rides(&format!("{n} handle ~"), boxed(c, [0.004, 0.024, 0.050], 0.005).with(&Mesh::tube(&path(&[c + Vec3::Z * 0.040, c + Vec3::new(0.030, 0.0, 0.034), c + Vec3::new(0.032, 0.0, -0.060)], 0.01), 0.0085, 12)), Finish::Black, 0.6, &format!("{n} ~"));
    }
    let c = at(-0.640, 1.150, 1.660);
    b.rides("door mirror ~", boxed(Vec3::ZERO, [0.085, 0.125, 0.026], 0.030).turned(Quat::from_rotation_y(0.18)).moved(c).with(&Mesh::tube(&path(&[at(-0.655, 0.960, 1.230), at(-0.665, 0.985, 1.400), at(-0.680, 1.060, 1.560), c + Vec3::new(-0.02, -0.02, 0.026)], 0.02), 0.0105, 12)).with(&boxed(at(-0.655, 0.958, 1.250), [0.012, 0.050, 0.014], 0.004)), Finish::Black, 2.2, "front door ~");
    b.rides("door mirror glass ~", boxed(Vec3::ZERO, [0.075, 0.114, 0.002], 0.002).turned(Quat::from_rotation_y(0.18)).moved(c + Vec3::new(-0.005, 0.0, -0.027)), Finish::Mirror, 0.4, "front door ~");
    b.stage = 7;
    let mut w = Mesh::default();
    for (foot, reach) in [(0.620f32, -0.40f32), (-0.260, -0.40)] {
        let f = lay(-0.640, foot, 1.500, 0.0);
        w.add(&turned(f, Vec3::new(0.0, 0.7, 0.7), &[[0.0, 0.018], [0.024, 0.014], [0.030, 0.0]], 20));
        let l: Vec<Vec3> = (0..=20).map(|i| { let (y, h) = (foot + 0.08 + reach * i as f32 / 20.0, 1.570 + 0.0050 * i as f32); at(nose(h) - 0.016, y, h) }).collect();
        w.add(&Mesh::tube(&l, 0.0050, 6)).add(&Mesh::tube(&path(&[f + Vec3::new(0.0, 0.02, 0.02), l[10] + Vec3::new(0.0, 0.0, 0.012)], 0.02), 0.0050, 8));
    }
    b.rides("wipers", w, Finish::Black, 1.2, "screen frame");
    // both panes swing up on hinges along the top
    let hinge = |y: f32| boxed(at(nose(2.030) - 0.006, y, 2.030), [0.034, 0.012, 0.012], 0.004);
    b.rides("screen hinges ~", hinge(0.180).with(&hinge(0.680)), Finish::Black, 0.5, "screen frame");
    b.stage = 2;
    // a round hatch over the other seat
    let c = at(-0.020, -0.450, 2.150);
    b.rides("roof hatch", turned(c, Vec3::Y, &[[0.0, 0.310], [0.030, 0.310], [0.036, 0.300], [0.036, 0.286], [0.044, 0.284], [0.054, 0.270], [0.062, 0.150], [0.064, 0.0]], 90).with(&rod(c + Vec3::new(-0.06, 0.05, -0.30), c + Vec3::new(0.06, 0.05, -0.30), 0.013)), Finish::Paint, 9.0, "roof");
    b.rides("aerial foot", turned(lay(2.600, -0.70, 2.15, 0.0), Vec3::Y, &[[0.0, 0.040], [0.020, 0.036], [0.050, 0.020], [0.090, 0.012], [0.092, 0.0]], 28).with(&rod(at(2.600, -0.70, 2.20), at(2.72, -0.70, 3.05), 0.0025)), Finish::Black, 0.8, "roof");
}

/// Where the engine stands up through the floor.
fn pit(p: Vec3) -> f32 {
    (p.x.abs() - 0.262).max(-0.655 + p.z).max(-p.z - 0.330)
}

fn shell(b: &mut Bench) {
    let mild = mild();
    LADDER.fit(b);
    HUT.fit(b);
    for p in &mut b.parts {
        if p.name == "front floor" {
            p.mesh = std::mem::take(&mut p.mesh).drop(pit);
        } else if p.name == "bulkhead" {
            // cold air comes straight through to the radiator
            p.mesh = std::mem::take(&mut p.mesh).drop(|p| (p.x.abs() - 0.262).max(FLOOR - p.y).max(p.y - 1.380));
        }
    }
    b.stage = 1;
    b.sheet("front wheelhouse ~", wheel_box(0.055, [0.660, 0.925], 0.500, [0.700, 1.040], 0.55), Finish::Under, 1.1, 6.0, &mild);
    b.sheet("rear wheelhouse ~", wheel_box(REAR - 0.015, [0.620, 0.925], 0.470, [0.700, 1.040], 0.55), Finish::Paint, 1.1, 7.0, &mild);
    b.sheet("tail sill", beam(&[at(3.085, -0.840, 0.860), at(3.088, 0.0, 0.860), at(3.085, 0.840, 0.860)], 0.030, 0.036), Finish::Under, 1.8, 9.0, &metal(2.6e8, 4.0e8, 0.5));
    // the body stands on the frame on seven bearers
    for (i, u) in [-0.560f32, 0.480, 1.000, 1.500, 1.900, 2.700].iter().enumerate() {
        let n = format!("bearer {}", i + 1);
        b.sheet(&n, beam(&[at(*u, -0.600, 0.838), at(*u, 0.0, 0.838), at(*u, 0.600, 0.838)], 0.030, 0.030), Finish::Under, 1.8, 5.0, &metal(2.4e8, 3.8e8, 0.5));
        b.weld(&n, "front floor", 0.06, 0.06, 8.0);
        b.bolt(&n, LADDER.on(*u), at(*u, 0.380, 0.805), 46.0);
    }
}

fn works(b: &mut Bench) {
    b.stage = 4;
    let end = straight(b, at(-0.420, 0.0, 0.860), 6, 0.096, 0.400, 205.0, Finish::Tape);
    for p in &mut b.parts {
        if p.name == "air cleaner" {
            p.mesh = std::mem::take(&mut p.mesh).moved(Vec3::X * -0.175);
        }
    }
    LADDER.boxes(b, end, 0.860, 120.0);
    radiator(b, at(-0.560, 0.0, 1.150), [0.250, 0.210], 17.0);
    b.rides("radiator hoses", Mesh::tube(&path(&[at(-0.54, 0.16, 1.32), at(-0.49, 0.14, 1.30), at(-0.42, 0.05, 1.12)], 0.01), 0.020, 16).with(&Mesh::tube(&path(&[at(-0.54, -0.18, 0.98), at(-0.49, -0.15, 0.95), at(-0.40, -0.08, 0.90)], 0.01), 0.021, 16)), Finish::Rubber, 2.0, "radiator");
    battery(b, at(1.200, 0.640, 0.760), 24.0);
    b.sheet("battery tray", Mesh::grid(8, 8, |s, t| at(1.050 + 0.30 * s, 0.530 + 0.24 * t, 0.650)).with(&Mesh::grid(10, 8, |s, t| at(1.050 + 0.30 * t, 0.530, 0.650 + 0.225 * s))), Finish::Under, 2.0, 3.0, &metal(2.4e8, 3.8e8, 0.5));
    b.weld("battery tray", "front floor", 0.05, 0.05, 6.0);
    for u in [1.10, 1.30] {
        b.bolt_once("battery", "battery tray", at(u, 0.640, 0.655), 9.0);
    }
    b.rides("brake cylinder", rod(at(-0.755, 0.560, 1.170), at(-0.680, 0.560, 1.170), 0.030).with(&boxed(at(-0.720, 0.560, 1.215), [0.034, 0.024, 0.036], 0.010)), Finish::Black, 3.0, "bulkhead");
    b.stage = 3;
    steering_box(b, &LADDER, -0.460);
    exhaust(b, "left", &[at(0.170, 0.155, 0.900), at(0.250, 0.250, 0.780), at(0.42, 0.290, 0.690), at(0.90, 0.300, 0.660), at(1.50, 0.300, 0.660), at(2.00, 0.270, 0.720), at(2.30, 0.240, 0.740), at(2.62, 0.260, 0.660), at(2.80, 0.560, 0.640), at(2.98, 0.700, 0.640)], [0.95, 1.50], [0.080, 0.055]);
    b.stage = 4;
    b.lump("fuel tank", boxed(at(1.230, -0.640, 0.750), [0.190, 0.105, 0.400], 0.03).with(&Mesh::tube(&path(&[at(1.50, -0.74, 0.80), at(1.56, -0.86, 0.90), at(1.60, -0.945, 0.98)], 0.02), 0.028, 16)), Finish::Black, 78.0, "fuel tank");
    let (rim, dome) = steel_wheel(TYRE.bead, 0.089, 8, [0.014, 0.014], 5);
    // the last gear of the axle ends in a flanged cap
    let hub = dome.with(&turned(Vec3::X * 0.018, Vec3::X, &[[0.0, 0.074], [0.022, 0.072], [0.026, 0.060], [0.052, 0.054], [0.060, 0.044], [0.062, 0.0]], 40)).with(&(0..8).fold(Mesh::default(), |m, i| { let (s, c) = (i as f32 * PI / 4.0).sin_cos(); m.with(&turned(Vec3::new(0.040, 0.064 * s, 0.064 * c), Vec3::X, &[[0.0, 0.008], [0.008, 0.008], [0.009, 0.0]], 6)) }));
    b.stage = 9;
    wheels(b, TYRE, REAR, [TRACK, TRACK], ["front axle", "rear axle"], (&rim, Finish::Paint, 14.0), (&hub, Finish::Paint, 1.2), None, 26.0);
}

fn inside(b: &mut Bench) {
    let steel = metal(1.9e8, 3.2e8, 0.6);
    HUT.line(b, Finish::Rubber, [-0.24, 3.00, 0.700]);
    for p in &mut b.parts {
        if p.name == "floor mat" {
            p.mesh = std::mem::take(&mut p.mesh).drop(pit);
        }
    }
    b.stage = 5;
    // the engine's cover stands between the two seats, quilted on top
    let lid = boxed(at(-0.170, 0.0, 1.165), [0.272, 0.265, 0.500], 0.050).keep(|p| FLOOR + 0.006 - p.y);
    b.sheet("engine cover", lid, Finish::Black, 1.4, 14.0, &steel);
    b.weld("engine cover", "front floor", 0.05, 0.10, 4.0);
    b.rides("engine cover pad", boxed(at(-0.080, 0.0, 1.436), [0.225, 0.014, 0.300], 0.012).with(&(0..5).fold(Mesh::default(), |m, i| m.with(&boxed(at(-0.080, 0.080 * (i as f32 - 2.0), 1.446), [0.034, 0.012, 0.290], 0.012)))), Finish::Leather, 1.6, "engine cover");
    let latch = |y: f32, u: f32| boxed(at(u, y, 1.060), [0.006, 0.036, 0.014], 0.004).with(&rod(at(u, y, 1.040), at(u, y, 1.100), 0.005));
    b.rides("engine cover latches", [-0.45f32, 0.15].iter().fold(Mesh::default(), |m, u| m.with(&latch(0.278, *u)).with(&latch(-0.278, *u))), Finish::Steel, 0.6, "engine cover");
    pair_of_seats(b, "front seat", 0.000, 0.500, 1.300, FLOOR, 0.205, Finish::Leather, 22.0);
    // benches along the sides, over the wheels, face each other
    for (n, m, kg) in [("side bench cushion ~", boxed(at(2.420, 0.660, 1.260), [0.200, 0.034, 0.560], 0.028), 8.0f32), ("side bench back ~", boxed(at(2.420, 0.862, 1.520), [0.022, 0.180, 0.560], 0.020), 6.0)] {
        b.rides(n, m, Finish::Leather, kg, "rear wheelhouse ~");
    }
    b.rides("side bench frame ~", [1.94f32, 2.42, 2.90].iter().fold(Mesh::default(), |m, u| m.with(&rod(at(*u, 0.500, 0.915), at(*u, 0.500, 1.230), 0.012)).with(&rod(at(*u, 0.480, 1.222), at(*u, 0.860, 1.222), 0.012)).with(&rod(at(*u, 0.860, 1.222), at(*u, 0.880, 1.690), 0.010))), Finish::Under, 4.0, "rear wheelhouse ~");
    // painted doors with a flat board, a strap and a winder
    b.stage = 6;
    for (n, a, z) in [("front door", -0.600f32, 0.190f32), ("rear door", 0.900, 1.680)] {
        let on = |u: f32, h: f32| at(u, side(h) - 0.052, h);
        let lo = if a < 0.0 { 1.080 } else { 0.860 };
        b.sheet(&format!("{n} casing ~"), Mesh::grid(34, 50, |s, t| on(a + (z - a) * t, lo + (1.500 - lo) * s)).hem(0.004, 0.010, |_| true), Finish::Black, 1.4, 4.0, &steel);
        b.weld(&format!("{n} casing ~"), &format!("{n} ~"), 0.10, 0.10, 3.0);
        let (c, w) = (0.5 * (a + z), on(a + 0.30 * (z - a), 1.330));
        let strap = Mesh::sweep(&path(&[on(c - 0.13, 1.400), on(c - 0.10, 1.392) - Vec3::X * 0.035, on(c + 0.10, 1.392) - Vec3::X * 0.035, on(c + 0.13, 1.400)], 0.01), &[[-0.014, -0.002], [0.014, -0.002], [0.014, 0.002], [-0.014, 0.002]].map(Vec2::from), true, false, |_| Vec3::Y, |_| 1.0);
        b.rides(&format!("{n} pull ~"), strap.with(&turned(w, Vec3::NEG_X, &[[0.0, 0.024], [0.010, 0.022], [0.018, 0.0]], 24)).with(&rod(w - Vec3::X * 0.018, w + Vec3::new(-0.024, -0.075, 0.020), 0.006)).with(&rod(w + Vec3::new(-0.020, -0.075, 0.020), w + Vec3::new(-0.055, -0.075, 0.020), 0.010)), Finish::Rubber, 0.6, &format!("{n} casing ~"));
    }
    b.stage = 5;
    // a shelf under the glass, with two boxes of instruments on it
    let line = Curve::new(&[[-0.630, 1.478], [-0.560, 1.486], [-0.500, 1.484], [-0.480, 1.470], [-0.478, 1.440], [-0.500, 1.330], [-0.520, 1.300], [-0.580, 1.290], [-0.640, 1.290]]);
    b.sheet("dash", Mesh::grid(40, 130, |s, t| {
        let [u, h] = line.at(line.len() * s);
        at(u, 0.860 * (2.0 * t - 1.0), h)
    }), Finish::Under, 1.6, 13.0, &steel);
    let tilt = Quat::from_rotation_x(-0.55);
    let desk = |y: f32, w: f32| (at(-0.440, y, 1.425), w);
    let put = |c: Vec3, x: f32, h: f32, d: f32| c + tilt * Vec3::new(x, h, -d);
    let (left, right) = (desk(0.500, 0.210), desk(0.120, 0.150));
    for (n, (c, w)) in [("instrument box", left), ("switch box", right)] {
        b.rides(n, boxed(Vec3::ZERO, [w, 0.088, 0.040], 0.010).turned(tilt).moved(c), Finish::Steel, 2.4, "dash");
        let k = [[-1.0f32, -1.0f32], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]].map(|e| put(c, (w - 0.008) * e[0], 0.080 * e[1], 0.041));
        b.rides(&format!("{n} edge"), bead(&resample(&k, 120), 0.004, 0.004, true), Finish::Black, 0.1, "dash");
    }
    let mut d = Dials::new();
    let axis = tilt * Vec3::NEG_Z;
    for (x, h, r, turn) in [(0.120f32, 0.018f32, 0.050f32, -1.5f32), (0.005, 0.018, 0.050, -1.8), (-0.090, 0.040, 0.027, 0.3), (-0.090, -0.030, 0.027, -0.4), (-0.160, 0.040, 0.027, 0.6)] {
        d.add(put(left.0, x, h, 0.043), axis, r, turn);
    }
    d.fit(b, "dash");
    let mut keys = Mesh::default();
    let mut lights = Mesh::default();
    for i in 0..4 {
        keys.add(&turned(put(right.0, 0.105 - 0.070 * i as f32, -0.040, 0.041), axis, &[[0.0, 0.017], [0.012, 0.015], [0.022, 0.010], [0.026, 0.0]], 22));
        keys.add(&rod(put(right.0, 0.105 - 0.070 * i as f32, 0.020, 0.040), put(right.0, 0.105 - 0.070 * i as f32, 0.028, 0.066), 0.005));
        lights.add(&turned(put(right.0, 0.105 - 0.070 * i as f32, 0.062, 0.041), axis, &[[0.0, 0.009], [0.006, 0.008], [0.009, 0.0]], 20));
    }
    b.rides("switches", keys, Finish::Black, 0.6, "dash");
    b.rides("warning lights", lights, Finish::Red, 0.1, "dash");
    b.rides("grab bar", Mesh::tube(&path(&[at(-0.500, -0.300, 1.420), at(-0.440, -0.310, 1.425), at(-0.440, -0.690, 1.425), at(-0.500, -0.700, 1.420)], 0.01), 0.012, 14), Finish::Black, 0.8, "dash");
    b.lump("heater box", boxed(at(-0.570, -0.520, 1.130), [0.200, 0.110, 0.080], 0.03), Finish::Black, 9.0, "heater box");
    for y in [-0.66, -0.38] {
        b.bolt_once("heater box", "bulkhead", at(-0.670, y, 1.130), 7.0);
    }
    // a big flat wheel, as in a lorry
    helm(b, at(-0.330, 0.500, 1.520), Vec3::new(0.0, 0.80, -0.60), 0.225, 0.0135, &[-2.1, 0.0, 2.1], at(-0.560, 0.480, 1.200), at(-0.470, 0.450, 0.800), Finish::Black);
    pedals(b, -0.520, 1.010, &[[0.360, 0.030], [0.480, 0.034], [0.620, 0.026]], "bulkhead");
    b.rides("levers", lever(at(0.330, 0.120, 0.910), at(0.200, 0.300, 1.480)).with(&lever(at(0.380, 0.000, 0.910), at(0.400, 0.020, 1.220))).with(&lever(at(0.380, -0.110, 0.910), at(0.400, -0.110, 1.190))), Finish::Black, 2.4, "front floor");
    // things that live in the back
    b.rides("jerrycan", boxed(at(0.560, -0.700, 1.160), [0.080, 0.230, 0.165], 0.028).with(&[-0.030f32, 0.0, 0.030].iter().fold(Mesh::default(), |m, d| m.with(&rod(at(0.500, -0.700 + d, 1.410), at(0.620, -0.700 + d, 1.410), 0.007)))).with(&boxed(at(0.560, -0.700 + 0.081, 1.160), [0.003, 0.150, 0.100], 0.002)), Finish::Paint, 5.0, "front floor");
    b.rides("fire bottle", turned(at(0.560, 0.720, 0.915), Vec3::Y, &[[0.0, 0.0], [0.0, 0.060], [0.015, 0.068], [0.330, 0.068], [0.380, 0.040], [0.400, 0.020], [0.440, 0.022], [0.442, 0.0]], 40), Finish::Tape, 5.0, "front floor");
    b.stage = 6;
    belt(b, "front belt ~", HUT.within(0.268, 1.780, 0.085), at(0.100, 0.700, 1.350), HUT.within(0.268, 1.120, 0.085), "centre post ~");
    let mut visors = Mesh::default();
    for s in [1.0f32, -1.0] {
        visors.add(&boxed(Vec3::ZERO, [0.220, 0.075, 0.009], 0.008).turned(Quat::from_rotation_x(-1.10)).moved(at(-0.235, 0.450 * s, 2.030)));
    }
    b.rides("sun visors", visors, Finish::Lining, 0.8, "roof");
    b.rides("cabin lamps", [0.60f32, 2.30].iter().fold(Mesh::default(), |m, u| m.with(&blob(Vec3::new(0.060, 0.018, 0.060)).moved(at(*u, 0.0, 2.095)))), Finish::LampGlass, 0.2, "roof");
    b.rides("roof handles ~", Mesh::tube(&path(&[at(1.90, 0.560, 2.100), at(1.92, 0.560, 2.050), at(2.90, 0.560, 2.050), at(2.92, 0.560, 2.100)], 0.02), 0.011, 12), Finish::Black, 1.0, "roof");
}

fn joints(b: &mut Bench) {
    for (x, y, reach, kn) in [
        ("screen frame", "scuttle box", 0.14, 8.0), ("screen frame", "screen post ~", 0.12, 8.0), ("screen frame", "roof", 0.05, 7.0), ("screen frame", "screen header", 0.12, 6.0), ("screen frame", "nose panel", 0.03, 7.0),
        ("nose panel", "bulkhead", 0.10, 8.0), ("nose panel", "grille", 0.05, 3.0), ("nose panel", "scuttle box", 0.12, 7.0), ("nose panel", "hinge post ~", 0.09, 8.0), ("nose panel", "front floor", 0.10, 7.0),
        ("hinge post ~", "front floor", 0.09, 10.0), ("side panel ~", "roof", 0.04, 7.0), ("side panel ~", "centre post ~", 0.09, 7.0), ("side panel ~", "rear post ~", 0.09, 7.0), ("side panel ~", "sill ~", 0.10, 8.0),
        ("quarter panel ~", "roof", 0.04, 7.0), ("quarter panel ~", "back post ~", 0.09, 7.0), ("quarter panel ~", "tail post ~", 0.09, 7.0), ("quarter panel ~", "rear wheelhouse ~", 0.06, 7.0),
        ("side panel ~", "front wheelhouse ~", 0.06, 7.0), ("centre post ~", "front wheelhouse ~", 0.10, 10.0), ("back post ~", "rear wheelhouse ~", 0.12, 10.0), ("back post ~", "front floor", 0.12, 9.0),
        ("front wheelhouse ~", "front floor", 0.05, 8.0), ("rear wheelhouse ~", "front floor", 0.05, 8.0), ("front wheelhouse ~", "bulkhead", 0.25, 6.0),
        ("tail post ~", "front floor", 0.09, 9.0), ("tail post ~", "tail sill", 0.12, 9.0), ("tail sill", "front floor", 0.07, 8.0), ("tail sill", "quarter panel ~", 0.09, 7.0), ("tail sill", "tail panel", 0.09, 6.0),
        ("tail panel", "rear header", 0.12, 5.0), ("tail panel", "roof", 0.05, 6.0), ("tailgate frame", "tailgate", 0.035, 5.0),
    ] {
        b.weld(x, y, reach, 0.045, kn);
    }
    for d in [-0.030, 0.030] {
        b.bolt("front bumper bracket ~", "frame horn ~", at(-0.680, 0.380, 0.745 + d), 30.0);
        b.bolt("front bumper bracket ~", "front bumper", at(-0.822, 0.380, 0.815 + d), 24.0);
        b.bolt("rear bumper bracket ~", "frame rail ~", at(3.100, 0.380, 0.742 + d), 30.0);
        b.bolt("rear bumper bracket ~", "rear bumper", at(3.182, 0.380, 0.745 + d), 24.0);
    }
    for h in [0.930, 1.380] {
        b.bolt("front door ~", "hinge post ~", at(-0.660, 0.920, h), 38.0);
    }
    for h in [0.980, 1.390] {
        b.bolt("rear door ~", "rear post ~", at(0.850, 0.920, h), 36.0);
    }
    b.bolt("front door ~", "centre post ~", at(0.240, 0.920, 1.330), 28.0);
    b.bolt("rear door ~", "back post ~", at(1.750, 0.920, 1.330), 28.0);
    for h in [0.930, 1.830] {
        b.bolt_once("tailgate frame", "quarter panel right", at(3.115, -0.590, h), 50.0);
    }
    b.bolt_once("tailgate frame", "quarter panel left", at(3.115, 0.590, 1.350), 34.0);
    b.bolt("engine block", "engine crossmember", at(-0.260, 0.120, 0.720), 80.0);
    b.bolt_once("transfer case", "gearbox crossmember", at(0.760, 0.0, 0.700), 70.0);
    b.bolt("radiator", "engine cover", at(-0.600, 0.250, 1.280), 6.0);
    b.bolt("radiator", "engine cover", at(-0.600, 0.250, 1.020), 6.0);
    for u in [0.95, 1.50] {
        b.bolt_once("fuel tank", "front floor", at(u, -0.640, 0.878), 20.0);
        b.bolt_once("fuel tank", "frame rail right", at(u, -0.430, 0.740), 20.0);
    }
    b.bolt_once("silencer left", "frame rail left", at(1.080, 0.360, 0.690), 3.0);
    b.bolt_once("silencer left", "frame rail left", at(1.400, 0.360, 0.690), 3.0);
    b.bolt_once("tail pipe left", "frame rail left", at(2.640, 0.330, 0.690), 2.0);
    b.weld("dash", "scuttle box", 0.14, 0.12, 7.0);
    b.weld("dash", "hinge post ~", 0.20, 0.05, 7.0);
    b.bolt_once("steering column", "dash", at(-0.500, 0.490, 1.330), 9.0);
    b.bolt_once("steering column", "front floor", at(-0.500, 0.460, 0.905), 7.0);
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
