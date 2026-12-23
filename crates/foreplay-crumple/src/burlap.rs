// SPDX-License-Identifier: MPL-2.0
//! Burlap: a long four-wheel drive wagon of the middle eighties, skinned in aluminium over a
//! tall ladder frame. Round brows over its wheels, a flat black face, a white roof with little
//! windows in its shoulders, stripes along the doors, and a bare spare wheel on the back.

use crate::farm::light_alloy;
use crate::kit::{Bench, Car, Drives, Finish, Piece, Trim, Tyre, at, blob, boxed, metal, resample, rod, turned};
use crate::outfit::{Dials, Sprung, battery, casing, corners, exhaust, helm, pedals, radiator, round_lamp, servo, settle, skin_of, smooth_min, wheel_box, wheels};
use crate::ranch::{Hut, Ladder, apron, belt, button_lamp, lever, pair_of_seats, pane, slats, steering_box, support};
use crate::rig::Fix;
use crate::shape::{Mesh, ease, path};
use crate::works::{bead, beam, bench_seat, glide, smooth_max, steel_wheel, vee_eight};
use bevy_math::{Quat, Vec2, Vec3};

pub const CAR: Car = Car {
    name: "burlap",
    trim: Trim { paint: [0.052, 0.185, 0.158], second: [0.780, 0.770, 0.710], metal: 0.0, seats: [0.230, 0.215, 0.185], carpet: [0.050, 0.052, 0.052] },
    weighs: 1880.0,
    drives: Drives { low: false, top_speed: 37.0, to_sixty: 14.0, grip: 0.78, front_drive: 0.5, redline_rpm: 5200.0, drag_area: 1.70, spring: 44_000.0 },
    make,
};

const REAR: f32 = 2.794;
const TRACK: f32 = 1.486;
const TYRE: Tyre = Tyre { r: 0.402, wide: 0.212, bead: 0.2035, hub: 0.388, blocks: true };
const GAP: f32 = 0.0035;
/// The bright cap under the windows, and the edge of the white roof over them.
const BELT: f32 = 1.262;
const GUTTER: f32 = 1.838;
const HEM: f32 = 0.592;

const LADDER: Ladder = Ladder {
    rail: &[[-0.610, 0.400, 0.660], [-0.42, 0.396, 0.665], [-0.22, 0.408, 0.690], [0.02, 0.396, 0.700], [0.42, 0.410, 0.640], [0.90, 0.430, 0.590], [2.05, 0.430, 0.590], [2.40, 0.415, 0.660], [2.79, 0.400, 0.700], [3.15, 0.400, 0.650], [3.440, 0.400, 0.620]],
    half: [0.034, 0.064],
    mm: 3.2,
    kg: 64.0,
    horn: [0.200, 1.8],
    cross: &[("nose crossmember", -0.570, 0.0), ("engine crossmember", 0.120, 0.120), ("gearbox crossmember", 1.300, 0.060), ("axle crossmember", 2.440, 0.0), ("tail crossmember", 3.400, 0.0)],
    tyre: TYRE,
    base: REAR,
    track: [TRACK, TRACK],
    gear: [0.230, 0.200],
    discs: [true, false],
    sprung: [Sprung::Coils { y: 0.510, top: 0.840 }, Sprung::Coils { y: 0.510, top: 0.850 }],
    axle_kg: [92.0, 88.0],
    transfer: [1.080, 0.560],
    portal: 0.0,
};

const HUT: Hut = Hut {
    skin: whole,
    floor: [0.790, 3.400, 0.765, 0.735],
    hump: 0.140,
    bulkhead: [0.770, 0.765, 0.720, 1.400],
    sill: [0.785, 0.620],
    sill_run: [0.830, 2.330],
    posts: &[
        ("hinge post", 0.042, &[[0.880, 0.620], [0.880, 1.250]]),
        ("screen post", 0.020, &[[0.890, 1.210], [0.905, 1.380], [0.985, 1.620], [1.060, 1.830]]),
        ("centre post", 0.036, &[[1.762, 0.620], [1.762, 1.835]]),
        ("rear post", 0.036, &[[2.260, 0.620], [2.480, 0.890], [2.490, 1.250], [2.490, 1.835]]),
        ("tail post", 0.030, &[[3.380, 0.760], [3.385, 1.250], [3.360, 1.830]]),
    ],
    rail: &[[1.050, 1.846], [2.200, 1.852], [3.350, 1.846]],
    bows: &[("screen header", 1.080, 0.600), ("roof bow 1", 1.762, 0.600), ("roof bow 2", 2.490, 0.650), ("rear header", 3.340, 0.650)],
    roof: 2.035,
    deep: [0.046, 0.018],
    steel: [2.6e8, 4.0e8],
};

/// Behind the front axle, out from the middle, above the road.
fn q(p: Vec3) -> Vec3 {
    Vec3::new(-p.z, p.x.abs(), p.y)
}

/// Where the raised middle of the hood ends.
fn edge(u: f32) -> f32 {
    0.500 + 0.110 * ((u + 0.60) / 1.30).clamp(0.0, 1.1)
}

fn top(u: f32, y: f32) -> f32 {
    let wing = glide(&[[-0.67, 1.128], [-0.50, 1.148], [-0.10, 1.160], [0.70, 1.172], [0.80, BELT], [4.0, BELT]], u);
    let hood = glide(&[[-0.67, 1.150], [-0.60, 1.178], [-0.45, 1.206], [-0.10, 1.228], [0.70, 1.246], [0.80, BELT], [4.0, BELT]], u) - 0.012 * (y / 0.6).powi(2);
    let e = edge(u);
    wing + (hood - wing).max(0.0) * ease(e + 0.050, e - 0.050, y)
}

fn side(h: f32) -> f32 {
    // one long barrel from sill to belt
    glide(&[[0.45, 0.806], [0.60, 0.817], [0.80, 0.832], [0.98, 0.838], [1.10, 0.832], [1.19, 0.812], [1.24, 0.788], [1.30, 0.772]], h)
}

fn nose(h: f32) -> f32 {
    glide(&[[0.50, -0.655], [0.80, -0.660], [1.05, -0.655], [1.16, -0.636]], h)
}

fn tail(h: f32) -> f32 {
    glide(&[[0.50, 3.450], [0.62, 3.455], [1.24, 3.455], [1.30, 3.450]], h)
}

fn lower(p: Vec3) -> f32 {
    let v = q(p);
    let e = 0.004;
    let slope = (top(v.x, v.y + e) - top(v.x, v.y - e)) / (2.0 * e);
    let lid = smooth_max((v.z - top(v.x, v.y)) / (1.0 + slope * slope).sqrt(), (v.y - side(v.z)) * 0.99, 0.040);
    smooth_max(smooth_max(lid, nose(v.z) - v.x, 0.050), v.x - tail(v.z), 0.024)
}

fn screen(_y: f32, h: f32) -> f32 {
    // the bulkhead leans up to the glass, then the frame stands almost upright
    glide(&[[1.10, 0.700], [1.20, 0.722], [1.420, 0.788], [1.440, 0.802], [1.845, 0.985], [2.1, 1.10]], h)
}

fn back(h: f32) -> f32 {
    3.452 - 0.030 * (h.max(1.10) - 1.262)
}

fn flank(h: f32) -> f32 {
    0.773 - 0.095 * (h.max(1.10) - 1.262)
}

fn cabin(p: Vec3) -> f32 {
    let v = q(p);
    let (u, y) = (v.x, v.y.min(0.90));
    let roof = glide(&[[0.80, 1.820], [0.985, 1.862], [1.20, 1.925], [1.60, 1.965], [2.10, 2.010], [2.70, 2.018], [3.20, 2.004], [3.45, 1.990]], u) - 0.026 * (y / 0.60).powf(2.6)
        + 0.010 * ease(0.52, 0.49, y) * ease(1.35, 1.40, u) * ease(3.35, 3.30, u);
    let lid = smooth_max((v.z - roof) * 0.98, (y - flank(v.z)) * 0.99, 0.115);
    let front = smooth_max(lid, (screen(y, v.z) - u) * 0.90, 0.030);
    smooth_max(front, (u - back(v.z)) * 0.995, 0.035)
}

fn whole(p: Vec3) -> f32 {
    if p.y < 1.08 { lower(p) } else { smooth_min(lower(p), cabin(p), 0.010) }
}

const FRONT_ARCH: [[f32; 2]; 8] = [[-0.510, 0.20], [-0.500, 0.560], [-0.445, 0.760], [-0.300, 0.872], [0.230, 0.872], [0.385, 0.760], [0.455, 0.560], [0.470, 0.20]];
const REAR_ARCH: [[f32; 2]; 8] = [[2.330, 0.20], [2.345, 0.560], [2.410, 0.760], [2.560, 0.880], [3.000, 0.880], [3.110, 0.780], [3.150, 0.560], [3.160, 0.20]];

fn arch(p: Vec3) -> f32 {
    let v = q(p);
    if v.y < 0.50 { return 0.2; }
    let w = Vec2::new(v.x, v.z);
    corners(w, &FRONT_ARCH, 0.028).min(corners(w, &REAR_ARCH, 0.028))
}

fn hem_line(u: f32) -> f32 {
    glide(&[[-0.67, 0.640], [-0.46, 0.600], [0.42, 0.520], [2.33, 0.520], [3.16, 0.600], [3.46, 0.600]], u)
}

fn wind(p: Vec3) -> f32 {
    let v = q(p);
    corners(Vec2::new(v.y, v.z), &[[-0.5, 1.480], [0.672, 1.480], [0.648, 1.795], [-0.5, 1.795]], 0.030).max(v.x - screen(v.y, v.z) - 0.050)
}

fn side_glass(p: Vec3, grow: f32) -> [f32; 3] {
    let v = q(p);
    let w = Vec2::new(v.x, v.z);
    let r = 0.018 + grow;
    [
        corners(w, &[[1.020, 1.360], [1.180, 1.772], [1.640, 1.772], [1.640, 1.360]], r),
        corners(w, &[[1.880, 1.360], [1.880, 1.772], [2.370, 1.772], [2.370, 1.360]], r),
        corners(w, &[[2.590, 1.352], [2.590, 1.772], [3.300, 1.772], [3.300, 1.352]], r),
    ].map(|d| d.max(0.45 - v.y))
}

fn rear_light(p: Vec3) -> f32 {
    let v = q(p);
    corners(Vec2::new(v.y, v.z), &[[-0.4, 1.352], [0.370, 1.352], [0.370, 1.762], [-0.4, 1.762]], 0.034).max(3.2 - v.x)
}

/// The little windows: one in each shoulder of the roof, one each side of the back door.
fn small_light(p: Vec3) -> [f32; 2] {
    let v = q(p);
    [
        corners(Vec2::new(v.x, v.z), &[[1.940, 1.908], [2.640, 1.908], [2.640, 1.930], [1.940, 1.930]], 0.034).max(0.45 - v.y),
        corners(Vec2::new(v.y, v.z), &[[0.590, 1.385], [0.640, 1.385], [0.630, 1.755], [0.590, 1.755]], 0.034).max(3.3 - v.x),
    ]
}

/// Where the front door starts: upright below the glass, then along the screen.
fn fore(h: f32) -> f32 {
    glide(&[[0.40, 0.830], [1.262, 0.830], [1.320, 0.860], [1.420, 0.905], [1.85, 1.092]], h)
}

const MID: f32 = 1.762;

fn aft(h: f32) -> f32 {
    glide(&[[0.55, 2.200], [0.60, 2.225], [0.92, 2.455], [0.98, 2.488], [1.06, 2.495], [1.90, 2.495]], h)
}

fn hood(p: Vec3) -> f32 {
    let v = q(p);
    (v.y - edge(v.x) - 0.062).max(v.x - 0.690).max(1.112 - v.z)
}

fn gate(p: Vec3) -> f32 {
    let v = q(p);
    corners(Vec2::new(v.y, v.z), &[[-0.4, 0.665], [0.455, 0.665], [0.455, 1.760], [0.380, 1.835], [-0.4, 1.835]], 0.030).max(3.20 - v.x)
}

fn lay(u: f32, y: f32, h: f32, off: f32) -> Vec3 {
    settle(&whole, at(u, y, h), off)
}

fn mild() -> crate::vehicle::Matter {
    metal(1.95e8, 3.3e8, 0.75)
}

fn panels(b: &mut Bench) {
    let (mild, alloy) = (mild(), light_alloy());
    let fold = |m: Mesh, r: f32, d: f32| m.hem(r, d, |p| p.x.abs() > 1e-4);
    let skin = skin_of(whole, at(3.50, 0.0, 0.46), at(-0.71, 0.88, 2.08), 0.017, 0.0005);
    let all = |p: Vec3| side_glass(p, 0.0).into_iter().fold(9.0, f32::min);
    let glass = skin.clone();
    let s = skin.drop(|p| p.y - hem_line(-p.z)).drop(arch).drop(wind).drop(all).drop(rear_light).drop(|p| small_light(p)[0].min(small_light(p)[1]));

    b.stage = 5;
    pane(b, "windscreen", &glass.keep(|p| wind(p) + 0.004), true, true, 14.0, [0.013, 0.008], "screen frame");
    pane(b, "rear window", &glass.keep(|p| rear_light(p) + 0.004), true, false, 7.0, [0.013, 0.008], "tailgate");
    for (i, (n, on, kg)) in [("front door glass ~", "front door ~", 4.6f32), ("rear door glass ~", "rear door ~", 4.8), ("side window ~", "quarter panel ~", 6.0)].into_iter().enumerate() {
        b.stage = 6;
        pane(b, n, &glass.keep(|p| side_glass(p, 0.0)[i] + 0.004), false, false, kg, [0.011, 0.007], on);
    }
    // sliding panes, each with a bar where the halves meet
    for (n, u, on) in [("front", 1.420f32, "front door ~"), ("rear", 2.210, "rear door ~"), ("side", 2.900, "quarter panel ~")] {
        b.rides(&format!("{n} glass divider ~"), beam(&[1.350f32, 1.56, 1.782].map(|h| lay(u, flank(h), h, -0.003)), 0.010, 0.006), Finish::Alloy, 0.4, on);
    }
    b.stage = 2;
    for (i, (n, on)) in [("roof window ~", "roof"), ("rear corner window ~", "quarter panel ~")].into_iter().enumerate() {
        pane(b, n, &glass.keep(|p| small_light(p)[i] + 0.004), false, false, 1.6, [0.012, 0.008], on);
    }

    let (lid, s) = (s.keep(|p| hood(p) + GAP), s.drop(|p| hood(p) - GAP));
    let (door, s) = (s.keep(|p| gate(p) + GAP), s.drop(|p| gate(p) - GAP));
    b.stage = 2;
    let (roof, s) = (s.keep(|p| GUTTER - p.y), s.drop(|p| GUTTER - p.y));
    b.sheet("roof", fold(roof, 0.002, 0.012).both(), Finish::Second, 1.6, 17.0, &alloy);
    // between the hood and the glass, and up both sides of the glass
    let ahead = |p: Vec3, d: f32| -p.z - fore(p.y) + d;
    let brow = |p: Vec3| (BELT + 0.010 - p.y).max(ahead(p, GAP));
    b.sheet("screen frame", fold(s.keep(|p| brow(p).max(0.706 + p.z)), 0.002, 0.012).both(), Finish::Paint, 1.1, 9.0, &mild);
    let s = s.drop(|p| brow(p).max(0.706 + p.z) - GAP * 0.2);
    b.stage = 7;
    let prow = |p: Vec3| (-p.z + 0.606).max(p.x.abs() - 0.775);
    b.sheet("nose panel", fold(s.keep(|p| prow(p) + GAP), 0.002, 0.014).drop(|p| (p.x.abs() - 0.420).max(0.745 - p.y).max(p.y - 1.080)).drop(|p| Vec2::new(p.x - 0.640, p.y - 0.975).length() - 0.092).both(), Finish::Paint, 1.1, 5.0, &mild);
    let wing = s.keep(|p| ahead(p, GAP).max(GAP - prow(p)).max(0.5 - p.x.abs()));
    b.sheet("front wing ~", fold(wing, 0.0020, 0.016), Finish::Paint, 1.6, 6.5, &alloy);
    b.stage = 6;
    let doors = s.keep(|p| (HEM + 0.004 - p.y).max(GAP - ahead(p, 0.0)).max(-p.z - aft(p.y) + GAP).max(0.45 - p.x.abs()));
    b.sheet("front door ~", fold(doors.keep(|p| -p.z - MID + GAP), 0.0020, 0.024), Finish::Paint, 1.6, 17.0, &alloy);
    b.sheet("rear door ~", fold(doors.keep(|p| MID + GAP + p.z), 0.0020, 0.024), Finish::Paint, 1.6, 15.0, &alloy);
    b.stage = 2;
    let behind = s.keep(|p| aft(p.y) + GAP + p.z);
    b.sheet("quarter panel ~", fold(behind.keep(|p| 0.300 - p.x.abs()), 0.0020, 0.016), Finish::Paint, 1.6, 13.0, &alloy);
    b.sheet("tail panel", behind.keep(|p| p.x.abs() - 0.304).both(), Finish::Paint, 1.6, 1.5, &alloy);
    b.weld("tail panel", "quarter panel ~", 0.03, 0.03, 8.0);

    b.stage = 9;
    b.sheet("hood", fold(lid.clone(), 0.0020, 0.014).both(), Finish::Paint, 1.6, 8.5, &alloy);
    let brace = |p: Vec3| {
        let v = q(p);
        (-(hood(p) + 0.080)).min((v.y - 0.44 * ((v.x + 0.02) / 0.62).abs()).abs() - 0.040).max(hood(p) + 0.016)
    };
    b.sheet("hood frame", lid.offset(-0.018).keep(brace).hem(0.004, 0.006, |p| p.x.abs() > 1e-4).both(), Finish::Under, 0.8, 7.0, &mild);
    b.stage = 6;
    b.sheet("tailgate", fold(door.clone(), 0.0020, 0.020).both(), Finish::Paint, 1.6, 13.0, &alloy);
    b.sheet("tailgate frame", door.offset(-0.020).keep(|p| (-(gate(p) + 0.075)).min(-(rear_light(p).abs() - 9.0)).max(gate(p) + 0.014).min(((p.y - 0.93).abs() - 0.050).max(gate(p) + 0.014))).hem(0.004, 0.008, |p| p.x.abs() > 1e-4).both(), Finish::Under, 1.2, 9.0, &mild);

    // round brows over the wheels, painted like the rest
    b.stage = 7;
    let lip = [[-0.050, -0.016], [-0.050, 0.026], [-0.040, 0.046], [-0.022, 0.056], [0.006, 0.056], [0.030, 0.046], [0.050, 0.020], [0.062, -0.016]].map(Vec2::from);
    let brow = |k: &[[f32; 2]]| {
        let l = walk(&k.iter().map(|w| Vec2::from(*w)).collect::<Vec<_>>(), 0.100);
        Mesh::sweep(&l.into_iter().map(|w| at(w.x, side(w.y), w.y)).collect::<Vec<_>>(), &lip, true, false, |_| Vec3::X, |_| 1.0)
    };
    b.rides("front wheel brow ~", brow(&[[-0.555, 0.600], [-0.535, 0.720], [-0.430, 0.905], [-0.250, 0.925], [0.190, 0.925], [0.390, 0.850], [0.490, 0.660], [0.505, 0.540]]), Finish::Paint, 1.8, "front wing ~");
    b.stage = 2;
    b.rides("rear wheel brow ~", brow(&[[2.290, 0.540], [2.310, 0.660], [2.400, 0.850], [2.590, 0.932], [2.990, 0.932], [3.135, 0.840], [3.195, 0.680], [3.200, 0.610]]), Finish::Paint, 1.8, "quarter panel ~");
    // stripes: along the doors, up a slope, and away to the tail in dashes
    let tape = |p: Vec3, thin: bool| {
        let (u, h) = (-p.z, p.y - 0.815);
        // height over the middle of the tape: along, up the slope, along again
        let d = h.min((h * 0.220 - (u - 1.990) * 0.260) / 0.3406).max(h - 0.260);
        let half = 0.080 - 0.042 * ((u - 1.990) / 0.220).clamp(0.0, 1.0);
        let band = if thin { (d + 0.50 * half).max(-half - d) } else { (d - half).max(-0.28 * half - d) };
        let dash = if u > 2.42 { 0.020 - (((u - 0.7 * d) / 0.115).fract() - 0.5).abs() * 0.115 } else { -1.0 };
        band.max(dash).max(u - 3.260)
    };
    let sides = glass.drop(|p| p.y - hem_line(-p.z)).drop(arch).keep(|p| 0.5 - p.x);
    let sides = sides.clone().keep(|p| tape(p, false)).with(&sides.keep(|p| tape(p, true)));
    for (n, a, z, on, stage) in [("wing", 0.440f32, 0.830 - GAP, "front wing ~", 7), ("front door", 0.830 + GAP, MID - GAP, "front door ~", 6), ("rear door", MID + GAP, 2.485, "rear door ~", 6), ("quarter", 2.500, 9.0, "quarter panel ~", 2)] {
        b.stage = stage;
        let m = sides.clone().keep(|p| (a + p.z).max(-p.z - z));
        // on the back door the slope of its edge cuts the tape short
        let m = if n == "rear door" { m.keep(|p| -p.z - aft(p.y) + 0.006) } else { m };
        b.rides(&format!("{n} stripe ~"), m.offset(0.0012), Finish::Second, 0.1, on);
    }
    b.stage = 2;
    b.rides("sill cover ~", boxed(at(1.380, 0.818, 0.555), [0.006, 0.034, 0.870], 0.004), Finish::Alloy, 2.0, "sill ~");
    // a bright cap where the side meets the windows
    for (n, a, z, on, stage) in [("front door", 0.880f32, MID - 0.006, "front door ~", 6), ("rear door", MID + 0.006, 2.488, "rear door ~", 6), ("quarter", 2.502, 3.440, "quarter panel ~", 2)] {
        b.stage = stage;
        let l: Vec<Vec3> = (0..=24).map(|i| lay(a + (z - a) * i as f32 / 24.0, 0.79, BELT + 0.006, 0.0035)).collect();
        let mut m = Mesh::sweep(&l, &[[-0.003, -0.019], [0.003, -0.019], [0.003, 0.019], [-0.003, 0.019]].map(Vec2::from), true, false, |_| Vec3::Y, |_| 1.0);
        for p in l.iter().skip(1).step_by(3) {
            m.add(&blob(Vec3::new(0.004, 0.005, 0.005)).moved(*p + Vec3::X * 0.003));
        }
        b.rides(&format!("{n} cap ~"), m, Finish::Alloy, 0.4, on);
    }
    b.stage = 2;
    let drip: Vec<Vec3> = path(&[at(1.000, 0.62, 1.838), at(1.080, 0.71, 1.842), at(1.30, 0.71, 1.842), at(3.34, 0.71, 1.842), at(3.44, 0.66, 1.838)], 0.03).into_iter().map(|p| settle(&cabin, p, 0.004)).collect();
    b.rides("gutter ~", Mesh::sweep(&drip, &[[-0.004, -0.010], [0.012, -0.008], [0.014, 0.004], [0.008, 0.004], [0.006, -0.002], [-0.004, -0.002]].map(Vec2::from), true, false, |_| Vec3::Y, |_| 1.0).with(&bead(&drip, 0.006, 0.005, false)), Finish::Second, 0.8, "roof");
}

/// A bent line walked in short steps, its corners rounded by `r`.
fn walk(k: &[Vec2], r: f32) -> Vec<Vec2> {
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
    let mut m = slats(|y, h| on(y, h, 0.012), 0.425, 0.748, 1.078, 9, 0.0095, 0.010);
    m.add(&bead(&resample(&[on(-0.436, 0.735, 0.014), on(0.436, 0.735, 0.014), on(0.436, 1.092, 0.014), on(-0.436, 1.092, 0.014)], 200), 0.012, 0.012, true));
    for y in [-0.225f32, 0.225] {
        m.add(&beam(&[on(y, 0.740, 0.004), on(y, 1.086, 0.004)], 0.005, 0.006));
    }
    b.caged("grille", m, Mesh::grid(16, 34, |s, t| on(0.435 * (2.0 * t - 1.0), 0.735 + 0.357 * s, 0.010)), Finish::Black, 1.4, 4.0, &crate::farm::plastic());
    let ring = |p: Vec3| Vec2::new(p.x - 0.640, p.y - 0.975).length() - 0.096;
    let plate = Mesh::grid(48, 46, |s, t| {
        let (y, h) = (0.452 + 0.350 * t, 0.700 + 0.400 * s);
        // round the corner of the wing, and dished toward the lamp
        let wrap = 0.012 * ease(0.770, 0.800, y).powi(2);
        let dish = 0.016 * ease(0.150, 0.100, Vec2::new(y - 0.640, h - 0.975).length());
        at(nose(h) - 0.012 + wrap + dish, y, h)
    });
    b.sheet("lamp plate ~", plate.drop(ring).hem(0.003, 0.010, |_| true), Finish::Black, 2.0, 0.9, &crate::farm::plastic());
    round_lamp(b, "headlamp", on(0.640, 0.975, -0.004), Vec3::Z, 0.089, "nose panel");
    // slots under the grille
    b.rides("lower grille", slats(|y, h| on(y, h, 0.004), 0.38, 0.690, 0.732, 2, 0.008, 0.006), Finish::Black, 0.5, "nose panel");
    // a plain steel channel for a bumper
    let bow = |y: f32| at(-0.728 + 0.010 * (y / 0.84).powi(4), y, 0.600);
    let l: Vec<Vec3> = (0..=40).map(|i| bow(0.850 * (i as f32 / 20.0 - 1.0))).collect();
    b.sheet("front bumper", Mesh::sweep(&l, &[[0.012, 0.074], [0.004, 0.078], [-0.074, 0.078]].map(Vec2::from), false, false, |_| Vec3::Y, |_| 1.0).with(&Mesh::sweep(&l, &[[0.012, 0.074], [0.012, -0.074], [0.004, -0.078], [-0.074, -0.078]].map(Vec2::from), false, false, |_| Vec3::Y, |_| 1.0)).weld(1e-4), Finish::Black, 3.0, 17.0, &bar);
    b.sheet("front bumper bracket ~", beam(&[at(-0.712, 0.400, 0.606), at(-0.64, 0.400, 0.630), at(-0.510, 0.400, 0.660)], 0.012, 0.044), Finish::Under, 5.0, 3.4, &bar);
    b.rides("front plate", boxed(at(-0.744, 0.0, 0.600), [0.260, 0.055, 0.001], 0.001).with(&boxed(at(-0.742, 0.0, 0.600), [0.266, 0.061, 0.002], 0.001)), Finish::White, 0.4, "front bumper");
    b.sheet("skid plate", Mesh::grid(20, 40, |s, t| at(-0.600 + 0.42 * s, 0.30 * (2.0 * t - 1.0), 0.615 - 0.110 * ease(0.0, 0.8, s) + 0.006 * (s * 25.0).sin())), Finish::Under, 2.5, 6.0, &bar);
    b.weld("skid plate", "nose crossmember", 0.09, 0.05, 9.0);
    // two small lamps beside each large one: white above, amber below
    button_lamp(b, "side lamp", on(0.762, 1.060, 0.012), Vec3::Z, 0.034, 0.026, Finish::LampGlass, "lamp plate ~");
    button_lamp(b, "turning lamp", on(0.762, 0.860, 0.012), Vec3::Z, 0.034, 0.030, Finish::Amber, "lamp plate ~");
    b.stage = 7;
    b.rides("side repeater ~", boxed(at(0.060, 0.830, 1.085), [0.014, 0.013, 0.034], 0.007), Finish::Amber, 0.05, "front wing ~");
}

fn stern(b: &mut Bench) {
    let bar = metal(3.1e8, 4.7e8, 0.6);
    b.stage = 2;
    let on = |y: f32, h: f32, d: f32| at(tail(h) + d, y, h);
    for (n, y, h, f) in [("tail lamp", 0.768f32, 1.085f32, Finish::Red), ("rear turning lamp", 0.762, 0.735, Finish::Amber)] {
        button_lamp(b, n, on(y, h, 0.002), Vec3::NEG_Z, 0.036, 0.034, f, "quarter panel ~");
    }
    for (n, y, h, w, f) in [("stop lamp ~", 0.655f32, 0.735f32, 0.052f32, Finish::Red), ("rear reflector ~", 0.755, 0.668, 0.040, Finish::Red)] {
        b.rides(n, boxed(on(y, h, 0.010), [w, 0.024, 0.014], 0.007), f, 0.2, "quarter panel ~");
    }
    // cages of thin rod keep branches off the lamps
    let mut cage = Mesh::default();
    for h in [0.640f32, 0.700, 0.770, 1.040, 1.130] {
        cage.add(&Mesh::tube(&path(&[on(0.585, h, 0.002), on(0.590, h, 0.050), on(0.812, h, 0.050), on(0.835, h, -0.020)], 0.02), 0.0042, 8));
    }
    for y in [0.600f32, 0.805] {
        cage.add(&rod(on(y, 0.640, 0.051), on(y, 1.130, 0.051), 0.0042));
    }
    b.rides("lamp guard ~", cage, Finish::Black, 1.0, "quarter panel ~");
    b.rides("rear plate", boxed(on(0.690, 0.900, 0.024), [0.092, 0.095, 0.001], 0.001).with(&boxed(on(0.690, 0.900, 0.018), [0.098, 0.101, 0.006], 0.003)), Finish::White, 0.4, "quarter panel left");
    b.stage = 6;
    // the last crossmember is the bumper
    let l: Vec<Vec3> = (0..=30).map(|i| at(3.492, 0.800 * (i as f32 / 15.0 - 1.0), 0.565)).collect();
    b.sheet("rear bumper", beam(&l, 0.026, 0.056), Finish::Black, 3.0, 18.0, &bar);
    b.sheet("rear bumper bracket ~", beam(&[at(3.360, 0.400, 0.612), at(3.42, 0.400, 0.600), at(3.462, 0.400, 0.575)], 0.012, 0.050), Finish::Under, 5.0, 3.2, &bar);
    b.rides("tow hook", rod(at(3.51, 0.0, 0.50), at(3.60, 0.0, 0.470), 0.022).with(&turned(at(3.610, 0.0, 0.470), Vec3::Y, &[[-0.02, 0.0], [-0.02, 0.024], [0.03, 0.020], [0.05, 0.016], [0.052, 0.0]], 24)).with(&boxed(at(3.515, 0.0, 0.520), [0.060, 0.080, 0.008], 0.003)), Finish::Iron, 3.5, "rear bumper");
    let (rim, _) = steel_wheel(TYRE.bead, 0.080, 0, [0.013, 0.010], 5);
    let m = at(tail(1.0) + 0.145, -0.175, 1.045);
    let turn = Quat::from_rotation_y(std::f32::consts::FRAC_PI_2);
    b.lump("spare wheel", Tyre { hub: TYRE.r, ..TYRE }.mesh().turned(turn).moved(m), Finish::Tyre, 17.0, "spare wheel");
    b.inner("spare wheel rim", rim.turned(turn).moved(m), Finish::White, 11.0, "spare wheel");
    b.inner("spare wheel carrier", boxed(at(tail(1.0) + 0.020, -0.175, 1.045), [0.160, 0.030, 0.012], 0.004).with(&boxed(at(tail(1.0) + 0.020, -0.175, 1.045), [0.030, 0.160, 0.012], 0.004)).with(&rod(at(tail(1.0) + 0.01, -0.175, 1.045), m, 0.045)), Finish::Black, 4.0, "spare wheel");
    for (y, h) in [(-0.305, 1.045), (-0.045, 1.045), (-0.175, 0.94), (-0.175, 1.16)] {
        b.bolt_once("spare wheel", "tailgate frame", at(tail(h) - 0.01, y, h), 12.0);
    }
    b.rides("tailgate hinges", [0.80f32, 1.262, 1.720].iter().fold(Mesh::default(), |m, h| m.with(&rod(at(tail(*h) + 0.012, -0.468, h - 0.030), at(tail(*h) + 0.012, -0.468, h + 0.030), 0.011)).with(&boxed(at(tail(*h) + 0.005, -0.420, *h), [0.055, 0.020, 0.005], 0.003)).with(&boxed(at(tail(*h) + 0.005, -0.505, *h), [0.035, 0.020, 0.005], 0.003))), Finish::Black, 1.2, "tailgate");
    b.rides("tailgate handle", boxed(at(tail(1.15) + 0.004, 0.385, 1.165), [0.044, 0.046, 0.004], 0.004).with(&boxed(at(tail(1.15) + 0.014, 0.375, 1.160), [0.028, 0.012, 0.010], 0.005)), Finish::Black, 0.5, "tailgate");
    for (n, u, on) in [("front mud flap ~", 0.560f32, "sill ~"), ("rear mud flap ~", 3.270, "rear bumper bracket ~")] {
        b.stage = 2;
        b.rides(n, Mesh::grid(14, 14, move |s, t| at(u + 0.030 * s * s, 0.625 + 0.215 * t, 0.560 - 0.300 * s)).thick(0.006), Finish::Rubber, 1.2, on);
    }
}

fn trim(b: &mut Bench) {
    for (n, u, edge) in [("front door", 1.640f32, 0.826f32), ("rear door", 2.400, MID)] {
        b.stage = 6;
        let mut hinge = Mesh::default();
        for h in [1.215f32, 0.690] {
            hinge.add(&rod(at(edge + 0.002, side(h) + 0.005, h - 0.040), at(edge + 0.002, side(h) + 0.005, h + 0.040), 0.0095)).add(&boxed(at(edge + 0.026, side(h) + 0.005, h), [0.005, 0.032, 0.022], 0.003)).add(&boxed(at(edge - 0.022, side(h) + 0.005, h), [0.005, 0.032, 0.018], 0.003));
        }
        b.rides(&format!("{n} hinges ~"), hinge, Finish::Black, 1.1, &format!("{n} ~"));
        // a small black well with the pull across it
        let c = at(u, side(1.050), 1.050);
        b.rides(&format!("{n} handle ~"), boxed(c, [0.005, 0.044, 0.036], 0.006).with(&boxed(c + Vec3::new(0.012, 0.012, 0.0), [0.009, 0.013, 0.030], 0.005)).with(&turned(c + Vec3::new(0.004, -0.026, 0.014), Vec3::X, &[[0.0, 0.011], [0.007, 0.010], [0.008, 0.0]], 20)), Finish::Black, 0.6, &format!("{n} ~"));
    }
    let c = at(0.985, 0.985, 1.470);
    b.rides("door mirror ~", boxed(Vec3::ZERO, [0.072, 0.115, 0.028], 0.022).turned(Quat::from_rotation_y(0.16)).moved(c).with(&Mesh::tube(&path(&[at(0.880, 0.792, 1.262), at(0.925, 0.890, 1.275), c - Vec3::Y * 0.095], 0.01), 0.009, 12)), Finish::Black, 1.6, "front door ~");
    b.rides("door mirror glass ~", boxed(Vec3::ZERO, [0.062, 0.104, 0.002], 0.002).turned(Quat::from_rotation_y(0.16)).moved(c + Vec3::new(-0.005, 0.0, -0.029)), Finish::Mirror, 0.3, "front door ~");
    b.stage = 7;
    let mut w = Mesh::default();
    for (foot, reach) in [(0.560f32, -0.42f32), (-0.080, -0.42)] {
        let f = lay(0.775, foot, 1.400, 0.0);
        w.add(&turned(f, Vec3::Y, &[[0.0, 0.016], [0.020, 0.013], [0.026, 0.0]], 20));
        let l: Vec<Vec3> = (0..=20).map(|i| { let (y, h) = (foot + 0.06 + reach * i as f32 / 20.0, 1.505 + 0.004 * i as f32 * 0.5); at(screen(y, h) - 0.030, y, h) }).collect();
        w.add(&Mesh::tube(&l, 0.0045, 6)).add(&Mesh::tube(&path(&[f + Vec3::Y * 0.020, l[10] + Vec3::new(0.0, 0.004, 0.012)], 0.02), 0.0042, 8));
    }
    b.rides("wipers", w, Finish::Black, 1.0, "screen frame");
    // two long flaps let air in under the glass
    let mut flaps = Mesh::default();
    for s in [1.0f32, -1.0] {
        let k = [[0.090f32, 1.275f32], [0.640, 1.275], [0.640, 1.372], [0.090, 1.372]];
        let c = k.map(|w| lay(screen(0.0, w[1]), w[0] * s, w[1], 0.004));
        flaps.add(&bead(&resample(&c, 160), 0.007, 0.006, true));
        flaps.add(&Mesh::grid(6, 24, |a, t| { let h = 1.280 + 0.087 * a; let y = (0.095 + 0.540 * t) * s; lay(screen(0.0, h), y, h, 0.007) }));
    }
    b.rides("air flaps", flaps, Finish::Black, 1.6, "screen frame");
    b.rides("hood catch", boxed(lay(-0.610, 0.0, 1.16, 0.006), [0.060, 0.008, 0.016], 0.004), Finish::Black, 0.2, "hood");
}

fn shell(b: &mut Bench) {
    let mild = mild();
    LADDER.fit(b);
    HUT.fit(b);
    b.stage = 1;
    b.sheet("apron ~", apron([-0.595, 0.770], [0.470, 0.500], [0.730, 1.080, 1.105], 0.770), Finish::Paint, 1.1, 10.0, &mild);
    b.sheet("front wheelhouse ~", wheel_box(-0.010, [0.480, 0.800], 0.480, [0.660, 0.915], 0.70), Finish::Under, 1.0, 5.0, &mild);
    b.sheet("radiator support", support(-0.600, 0.755, [0.700, 1.115], [0.385, 0.740, 1.080]), Finish::Paint, 1.4, 7.5, &mild);
    b.sheet("rear wheelhouse ~", wheel_box(2.750, [0.500, 0.815], 0.460, [0.720, 0.925], 0.70), Finish::Paint, 1.0, 7.5, &mild);
    b.sheet("tail sill", beam(&[at(3.395, -0.750, 0.725), at(3.398, 0.0, 0.725), at(3.395, 0.750, 0.725)], 0.034, 0.030), Finish::Under, 1.6, 6.5, &metal(2.6e8, 4.0e8, 0.5));
}

fn works(b: &mut Bench) {
    b.stage = 4;
    let from = b.parts.len();
    vee_eight(b, Vec3::new(0.0, 0.200, 0.0));
    // this one is cast in aluminium, block and heads
    for p in &mut b.parts[from..] {
        (p.finish, p.mass) = match (p.name.as_str(), p.finish) {
            ("air cleaner", _) => (Finish::Black, p.mass),
            (n, _) if n.starts_with("engine block") || n.starts_with("cylinder") || n.starts_with("inlet") => (Finish::Alloy, p.mass * 0.46),
            (_, Finish::Paint) => (Finish::Black, p.mass),
            (_, f) => (f, p.mass),
        };
    }
    LADDER.boxes(b, 0.355, 0.640, 116.0);
    radiator(b, at(-0.555, 0.0, 0.920), [0.350, 0.180], 18.0);
    b.rides("radiator hoses", Mesh::tube(&path(&[at(-0.53, 0.22, 1.07), at(-0.45, 0.20, 1.07), at(-0.28, 0.06, 0.93)], 0.01), 0.021, 16).with(&Mesh::tube(&path(&[at(-0.53, -0.24, 0.77), at(-0.46, -0.20, 0.72), at(-0.34, -0.08, 0.68)], 0.01), 0.022, 16)), Finish::Rubber, 2.0, "radiator");
    battery(b, at(0.480, -0.605, 1.020), 21.0);
    servo(b, at(0.765, 0.42, 1.060), 0.115);
    b.lump("heater box", boxed(at(0.680, -0.300, 1.080), [0.170, 0.090, 0.075], 0.03), Finish::Black, 9.0, "heater box");
    b.stage = 3;
    steering_box(b, &LADDER, -0.340);
    exhaust(b, "left", &[at(0.330, 0.240, 0.720), at(0.450, 0.250, 0.600), at(0.75, 0.270, 0.500), at(1.40, 0.290, 0.500), at(2.05, 0.290, 0.500), at(2.40, 0.280, 0.600), at(2.79, 0.270, 0.640), at(3.05, 0.300, 0.540), at(3.28, 0.500, 0.480), at(3.48, 0.580, 0.470)], [1.45, 2.00], [0.105, 0.058]);
    b.stage = 4;
    b.lump("fuel tank", boxed(at(3.150, -0.050, 0.580), [0.250, 0.078, 0.190], 0.03).with(&Mesh::tube(&path(&[at(3.12, -0.28, 0.60), at(3.14, -0.46, 0.70), at(3.20, -0.74, 0.98)], 0.02), 0.024, 16)), Finish::Black, 74.0, "fuel tank");
    let (rim, _) = steel_wheel(TYRE.bead, 0.080, 0, [0.013, 0.010], 5);
    // a black hub and five nuts show in the middle
    let hub = turned(Vec3::X * 0.010, Vec3::X, &[[0.0, 0.056], [0.030, 0.052], [0.040, 0.040], [0.064, 0.036], [0.070, 0.028], [0.072, 0.0]], 40);
    b.stage = 9;
    wheels(b, TYRE, REAR, [TRACK, TRACK], ["front axle", "rear axle"], (&rim, Finish::White, 11.0), (&hub, Finish::Black, 0.6), None, 18.5);
}

fn inside(b: &mut Bench) {
    let steel = metal(1.9e8, 3.2e8, 0.6);
    HUT.line(b, Finish::Rubber, [1.12, 3.28, 0.560]);
    b.stage = 5;
    pair_of_seats(b, "front seat", 1.440, 0.400, 1.090, 0.735, 0.250, Finish::Cloth, 21.0);
    let (c, k) = bench_seat(2.170, 1.080, 0.48, 0.54, 0.660);
    let legs = [-0.50f32, 0.50].iter().flat_map(|y| [2.00f32, 2.33].map(|u| (*y, u))).fold(c, |m, (y, u)| m.with(&boxed(at(u, y, 0.845), [0.016, 0.105, 0.016], 0.003)));
    b.lump("rear seat cushion", legs, Finish::Cloth, 19.0, "rear seat");
    b.lump("rear seat back", k, Finish::Cloth, 14.0, "rear seat");
    // two folding seats face each other in the back
    for (n, tall) in [("jump seat cushion ~", false), ("jump seat back ~", true)] {
        let m = if tall { boxed(at(2.960, 0.690, 1.200), [0.026, 0.150, 0.230], 0.022) } else { boxed(at(2.960, 0.560, 1.020), [0.130, 0.028, 0.240], 0.024) };
        b.rides(n, m, Finish::Cloth, 2.5, "rear wheelhouse ~");
    }
    b.stage = 6;
    casing(b, "front door casing", "front door ~", 0.752, [0.93, 1.715], [0.660, 1.310], 4.5);
    casing(b, "rear door casing", "rear door ~", 0.752, [1.805, 2.300], [0.760, 1.310], 3.5);
    b.rides("tailgate casing", Mesh::grid(30, 60, |s, t| { let (y, h) = (0.410 * (2.0 * t - 1.0), 0.720 + 0.560 * s); at(tail(h) - 0.048 + 0.003 * (h * 120.0).sin().max(0.0), y, h) }), Finish::Black, 2.0, "tailgate frame");
    b.stage = 5;
    // no more than a long open shelf, with a box of dials stood on it before the driver
    let line = crate::shape::Curve::new(&[[0.850, 1.330], [0.930, 1.345], [1.050, 1.345], [1.090, 1.335], [1.100, 1.318], [1.095, 1.295], [1.090, 1.240], [1.085, 1.150], [1.070, 1.130], [1.000, 1.120], [0.900, 1.110]]);
    b.sheet("dash", Mesh::grid(60, 110, |s, t| {
        let [u, h] = line.at(line.len() * s);
        let y = 0.745 * (2.0 * t - 1.0);
        let shelf = 0.110 * ease(1.300, 1.285, h) * ease(1.150, 1.165, h) * ease(0.180, 0.165, y) * ease(-0.720, -0.705, y);
        at(u - shelf, y, h)
    }), Finish::Black, 1.4, 14.0, &steel);
    let hood = Mesh::grid(34, 50, |s, t| {
        let (q, k) = (2.0 * t - 1.0, s);
        at(0.930 + 0.215 * k, 0.400 + 0.215 * q, 1.338 + 0.115 * (1.0 - q.powi(10)).max(0.0).powf(0.5) * ease(0.0, 0.30, k))
    });
    b.rides("dial hood", hood.clone().with(&hood.moved(Vec3::Y * -0.007).flipped()), Finish::Black, 0.8, "dash");
    b.rides("dial panel", Mesh::grid(12, 40, |s, t| { let q = 2.0 * t - 1.0; at(1.105, 0.400 + 0.208 * q, 1.300 + 0.142 * s * (1.0 - q.powi(10)).max(0.0).powf(0.5)) }), Finish::Black, 0.4, "dash");
    let mut d = Dials::new();
    for (y, h, r, turn) in [(0.510f32, 1.375f32, 0.050f32, -0.9f32), (0.395, 1.375, 0.050, -1.6), (0.305, 1.400, 0.026, 0.3), (0.305, 1.340, 0.026, -0.4), (0.240, 1.375, 0.026, 0.5)] {
        d.add(at(1.109, y, h), Vec3::NEG_Z, r, turn);
    }
    d.fit(b, "dash");
    let mut keys = Mesh::default();
    for i in 0..5 {
        keys.add(&boxed(at(1.096, 0.300 - 0.045 * i as f32 - if i > 2 { 0.36 } else { 0.0 }, 1.205), [0.016, 0.022, 0.009], 0.003));
    }
    for y in [0.560f32, 0.605] {
        keys.add(&turned(at(1.094, y, 1.200), Vec3::NEG_Z, &[[0.0, 0.015], [0.016, 0.013], [0.018, 0.0]], 24));
    }
    b.rides("switches", keys, Finish::Steel, 0.5, "dash");
    b.rides("wireless", boxed(at(1.060, -0.010, 1.215), [0.092, 0.027, 0.060], 0.004).with(&turned(at(1.120, 0.066, 1.215), Vec3::NEG_Z, &[[0.0, 0.010], [0.014, 0.009], [0.015, 0.0]], 20)).with(&turned(at(1.120, -0.086, 1.215), Vec3::NEG_Z, &[[0.0, 0.010], [0.014, 0.009], [0.015, 0.0]], 20)), Finish::Black, 1.4, "dash");
    b.rides("grab bar", Mesh::tube(&path(&[at(1.090, -0.560, 1.312), at(1.130, -0.570, 1.312), at(1.130, -0.710, 1.312), at(1.090, -0.720, 1.312)], 0.01), 0.011, 14), Finish::Black, 0.6, "dash");
    let mut vents = Mesh::default();
    for y in [0.680f32, 0.10, -0.10, -0.680] {
        for i in 0..5 {
            vents.add(&boxed(at(0.945, y, 1.346).lerp(at(0.985, y, 1.349), i as f32 / 4.0), [0.050, 0.004, 0.0025], 0.001));
        }
    }
    b.rides("air vents", vents, Finish::Under, 0.4, "dash");
    helm(b, at(1.255, 0.400, 1.300), Vec3::new(0.0, 0.55, -0.835), 0.212, 0.0125, &[-1.75, 1.75, std::f32::consts::PI], at(0.830, 0.400, 0.990), at(-0.270, 0.330, 0.740), Finish::Black);
    pedals(b, 0.980, 0.900, &[[0.300, 0.030], [0.390, 0.036], [0.480, 0.030]], "bulkhead");
    b.rides("levers", lever(at(1.180, 0.030, 0.880), at(1.240, 0.050, 1.180)).with(&lever(at(1.300, -0.040, 0.880), at(1.330, -0.050, 1.090))).with(&lever(at(1.410, 0.060, 0.880), at(1.420, 0.070, 1.000))).with(&boxed(at(1.560, 0.100, 0.970), [0.012, 0.014, 0.110], 0.008)), Finish::Black, 2.0, "front floor");
    b.rides("tunnel box", boxed(at(1.580, 0.0, 0.975), [0.100, 0.095, 0.170], 0.02), Finish::Black, 2.0, "front floor");
    b.stage = 6;
    for (n, u, seat_u) in [("front belt ~", 1.762f32, 1.590f32), ("rear belt ~", 2.480, 2.37)] {
        belt(b, n, HUT.within(u, 1.660, 0.085), at(seat_u, 0.580, 1.170), HUT.within(u, 0.840, 0.085), if u < 2.0 { "centre post ~" } else { "rear post ~" });
    }
    b.rides("mirror", boxed(at(1.050, 0.0, 1.740), [0.110, 0.032, 0.010], 0.009).with(&rod(at(1.035, 0.0, 1.76), at(1.010, 0.0, 1.845), 0.006)), Finish::Black, 0.4, "roof");
    let mut visors = Mesh::default();
    for s in [1.0f32, -1.0] {
        visors.add(&boxed(Vec3::ZERO, [0.200, 0.075, 0.009], 0.008).turned(Quat::from_rotation_x(-1.10)).moved(at(1.165, 0.330 * s, 1.835)));
    }
    b.rides("sun visors", visors, Finish::Lining, 0.8, "roof");
    let handle = |u: f32| Mesh::tube(&path(&[at(u - 0.10, 0.650, 1.815), at(u - 0.08, 0.610, 1.785), at(u + 0.08, 0.610, 1.785), at(u + 0.10, 0.650, 1.815)], 0.01), 0.009, 12);
    b.rides("grab handles ~", handle(1.35).with(&handle(2.10)), Finish::Black, 0.4, "roof rail ~");
    b.rides("cargo lamp", blob(Vec3::new(0.050, 0.014, 0.030)).moved(at(2.95, 0.0, 1.945)), Finish::LampGlass, 0.1, "roof");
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
    b.weld("rear bumper", "tail sill", 0.12, 0.05, 9.0);
    b.bolt("front wing ~", "hinge post ~", at(0.835, 0.810, 0.700), 22.0);
    b.bolt("front wing ~", "hinge post ~", at(0.835, 0.810, 1.120), 22.0);
    b.bolt("radiator support", "nose crossmember", at(-0.590, 0.340, 0.700), 12.0);
    b.bolt("apron ~", "frame horn ~", at(-0.350, 0.440, 0.735), 10.0);
    b.bolt("apron ~", "frame rail ~", at(0.500, 0.440, 0.720), 10.0);
    for d in [-0.030, 0.030] {
        b.bolt("front bumper bracket ~", "frame horn ~", at(-0.560, 0.400, 0.655 + d), 28.0);
        b.bolt("front bumper bracket ~", "front bumper", at(-0.725, 0.400, 0.604 + d), 22.0);
        b.bolt("rear bumper bracket ~", "frame rail ~", at(3.400, 0.400, 0.610 + d), 28.0);
        b.bolt("rear bumper bracket ~", "rear bumper", at(3.465, 0.400, 0.570 + d), 22.0);
    }
    for (u, h) in [(0.90, 0.69), (1.50, 0.69), (2.10, 0.69), (2.45, 0.73), (3.30, 0.71)] {
        b.bolt("front floor", "frame rail ~", at(u, 0.425, h), 80.0);
    }
    for d in [0.0, 0.05] {
        b.bolt("hood frame", "scuttle box", at(0.700 + d, 0.40, 1.300), 10.0);
    }
    b.bolt_once("hood frame", "radiator support", at(-0.600, 0.0, 1.130), 7.0);
    for h in [0.690, 1.200] {
        b.bolt("front door ~", "hinge post ~", at(0.868, 0.810, h), 34.0);
        b.bolt("rear door ~", "centre post ~", at(1.790, 0.810, h), 32.0);
        b.bolt_once("tailgate", "tail post right", at(3.420, -0.550, h + 0.10), 60.0);
    }
    b.bolt("front door ~", "centre post ~", at(1.735, 0.810, 1.050), 24.0);
    b.bolt("rear door ~", "rear post ~", at(2.480, 0.810, 1.050), 24.0);
    b.bolt_once("tailgate", "tail post left", at(3.420, 0.550, 1.150), 60.0);
    b.bolt("tailgate", "tail sill", at(3.420, 0.300, 0.720), 24.0);
    b.bolt("engine block", "engine crossmember", at(0.110, 0.130, 0.560), 90.0);
    b.bolt_once("transfer case", "gearbox crossmember", at(1.230, 0.0, 0.540), 80.0);
    b.bolt("radiator", "radiator support", at(-0.580, 0.360, 1.030), 6.0);
    b.bolt("radiator", "radiator support", at(-0.580, 0.360, 0.800), 6.0);
    for u in [0.40, 0.56] {
        b.bolt_once("battery", "apron right", at(u, -0.550, 0.980), 9.0);
    }
    for y in [0.35, 0.49] {
        b.bolt_once("brake booster", "bulkhead", at(0.770, y, 1.060), 9.0);
    }
    for y in [-0.38, -0.20] {
        b.bolt_once("heater box", "bulkhead", at(0.765, y, 1.080), 6.0);
    }
    b.bolt("fuel tank", "frame rail ~", at(3.150, 0.330, 0.620), 14.0);
    b.bolt_once("silencer left", "frame rail left", at(1.600, 0.390, 0.520), 3.0);
    b.bolt_once("silencer left", "frame rail left", at(1.920, 0.390, 0.520), 3.0);
    b.bolt_once("tail pipe left", "frame rail left", at(3.050, 0.360, 0.590), 2.0);
    for u in [2.000, 2.330] {
        b.bolt("rear seat cushion", "front floor", at(u, 0.500, 0.737), 14.0);
    }
    b.weld("dash", "scuttle box", 0.14, 0.16, 7.0);
    b.bolt("dash", "hinge post ~", at(0.900, 0.755, 1.210), 9.0);
    b.bolt_once("steering column", "dash", at(1.095, 0.400, 1.170), 8.0);
    b.bolt_once("steering column", "bulkhead", at(0.780, 0.400, 0.960), 6.0);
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
