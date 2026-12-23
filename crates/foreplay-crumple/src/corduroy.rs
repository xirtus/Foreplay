// SPDX-License-Identifier: MPL-2.0
//! Corduroy: a short-bed four-wheel-drive pickup of the early eighties. Square in outline, round
//! in its metal: one shoulder rolls from lamp to tail, the sides swell and tuck under, and cab and
//! bed ride apart on a ladder frame with an axle of iron at each end.

use crate::kit::{Bench, Car, Drives, Finish, Piece, Trim, Tyre, at, blob, boxed, ellipse, laminated, metal, resample, rod, toughened, turned};
use crate::rig::Fix;
use crate::shape::{Curve, Mesh, ease, path, polygon};
use crate::works::{Cab, beam, bench_seat, blade, canopy, inside_by, smooth_max, steering, vee_eight};
use bevy_math::{Quat, Vec2, Vec3};
use std::f32::consts::{PI, TAU};

pub const CAR: Car = Car {
    name: "corduroy",
    trim: Trim { paint: [0.30, 0.055, 0.014], second: [0.62, 0.52, 0.36], metal: 0.35, seats: [0.20, 0.085, 0.035], carpet: [0.05, 0.03, 0.02] },
    weighs: 2170.0,
    drives: Drives { low: false, top_speed: 44.0, to_sixty: 12.5, grip: 0.86, front_drive: 0.45, redline_rpm: 4400.0, drag_area: 1.45, spring: 44_000.0 },
    make,
};

/// Front axle behind the bumper's face, and how far springs and tyres have raised the body.
const AXLE: f32 = 0.845;
const LIFT: f32 = 0.090;
const REAR: f32 = 3.830;
const TRACK: f32 = 1.671;
const REAR_TRACK: f32 = 1.640;
const TYRE: Tyre = Tyre { r: 0.394, wide: 0.262, bead: 0.196, hub: 0.380, blocks: true };

/// `x` behind the face of the bumper, `y` left of the middle, `z` above the road before the lift.
fn c(x: f32, y: f32, z: f32) -> Vec3 {
    at(x - AXLE, y, z + LIFT)
}

/// The same place read back: x, distance from the middle, z.
fn r(p: Vec3) -> Vec3 {
    Vec3::new(AXLE - p.z, p.x.abs(), p.y - LIFT)
}

/// Rows of the skin: x, half width at the widest, height of the shoulder, height in the middle.
const NOSE_AND_CAB: [[f32; 4]; 21] = [
    [0.1470, 0.888, 1.072, 1.070], [0.1482, 0.906, 1.080, 1.079], [0.1515, 0.922, 1.087, 1.090], [0.1590, 0.934, 1.093, 1.103], [0.1740, 0.944, 1.098, 1.114],
    [0.200, 0.951, 1.105, 1.123], [0.300, 0.965, 1.114, 1.138], [0.450, 0.973, 1.128, 1.153], [0.700, 0.981, 1.150, 1.173], [0.950, 0.985, 1.171, 1.190],
    [1.200, 0.988, 1.191, 1.204], [1.340, 0.989, 1.202, 1.210], [1.480, 0.990, 1.213, 1.219], [1.640, 0.990, 1.224, 1.228], [1.850, 0.990, 1.232, 1.234],
    [2.200, 0.990, 1.235, 1.237], [2.690, 0.990, 1.235, 1.237], [2.732, 0.984, 1.235, 1.237], [2.755, 0.967, 1.235, 1.237], [2.767, 0.940, 1.235, 1.237], [2.770, 0.905, 1.235, 1.237],
];
const BED: [[f32; 4]; 17] = [
    [2.7990, 0.800, 1.245, 1.245], [2.8000, 0.900, 1.245, 1.245], [2.8030, 0.945, 1.245, 1.245], [2.8150, 0.973, 1.245, 1.245], [2.840, 0.987, 1.245, 1.245], [2.900, 0.990, 1.245, 1.245],
    [3.300, 0.990, 1.245, 1.245], [3.830, 0.988, 1.245, 1.245], [4.300, 0.983, 1.244, 1.244], [4.600, 0.975, 1.243, 1.243], [4.780, 0.964, 1.242, 1.242], [4.832, 0.954, 1.242, 1.242],
    [4.852, 0.938, 1.242, 1.242], [4.8595, 0.916, 1.241, 1.241], [4.8610, 0.890, 1.240, 1.240], [4.8615, 0.840, 1.240, 1.240], [4.8618, 0.785, 1.240, 1.240],
];

/// The side of the truck, the same from lamp to tail: in from the widest line, down from the shoulder.
const SIDE: [[f32; 2]; 16] = [
    [0.150, 0.0035], [0.115, 0.0004], [0.090, 0.0010], [0.070, 0.0085], [0.052, 0.0215], [0.038, 0.0375], [0.026, 0.0580], [0.012, 0.0950], [0.003, 0.1450], [0.000, 0.1950], [0.001, 0.2550],
    [0.006, 0.3500], [0.013, 0.4500], [0.027, 0.5800], [0.045, 0.6600], [0.075, 0.7350],
];

/// How far the side stands in from the widest line, `d` below the shoulder.
fn tuck(d: f32) -> f32 {
    let i = SIDE[1..15].iter().position(|k| k[1] > d).unwrap_or(14).max(1);
    let (a, b) = (SIDE[i], SIDE[i + 1]);
    a[0] + (b[0] - a[0]) * ((d - a[1]) / (b[1] - a[1])).clamp(0.0, 1.0)
}

/// Half width and shoulder height at `x`.
fn line(rows: &[[f32; 4]], x: f32) -> (f32, f32) {
    let i = rows.partition_point(|r| r[0] <= x).clamp(1, rows.len() - 1);
    let (a, b) = (rows[i - 1], rows[i]);
    let k = ((x - a[0]) / (b[0] - a[0])).clamp(0.0, 1.0);
    (a[1] + (b[1] - a[1]) * k, a[2] + (b[2] - a[2]) * k)
}

/// On the side skin, `out` proud of it.
fn on_side(rows: &[[f32; 4]], x: f32, z: f32, out: f32) -> Vec3 {
    let (w, s) = line(rows, x);
    c(x, w - tuck(s - z) + out, z)
}

const FRONT_ARCH: [[f32; 2]; 17] = [[0.430, 0.30], [0.415, 0.600], [0.408, 0.680], [0.412, 0.745], [0.432, 0.800], [0.475, 0.840], [0.540, 0.860], [0.690, 0.867], [0.845, 0.869], [1.000, 0.867], [1.130, 0.860], [1.205, 0.838], [1.255, 0.795], [1.285, 0.735], [1.302, 0.660], [1.312, 0.560], [1.330, 0.30]];
const REAR_ARCH: [[f32; 2]; 17] = [[3.405, 0.30], [3.403, 0.565], [3.396, 0.680], [3.400, 0.755], [3.420, 0.810], [3.463, 0.850], [3.528, 0.870], [3.678, 0.877], [3.833, 0.879], [3.988, 0.877], [4.118, 0.870], [4.193, 0.848], [4.243, 0.805], [4.273, 0.745], [4.290, 0.660], [4.300, 0.585], [4.310, 0.30]];

/// Distance from a wheel opening, negative inside it.
fn arch(k: &[[f32; 2]]) -> impl Fn(Vec3) -> f32 {
    let line = Curve::new(k);
    let v: Vec<Vec2> = (0..=90).map(|i| Vec2::from(line.at(line.len() * i as f32 / 90.0))).collect();
    let (lo, hi) = (k[0][0] - 0.12, k[k.len() - 1][0] + 0.12);
    move |p| {
        let q = r(p);
        if q.x < lo || q.x > hi || q.z > 1.02 { 0.1 } else { polygon(Vec2::new(q.x, q.z), &v, 0.0) }
    }
}

/// The left half of the skin along `rows`, shoulder, top and side in one piece.
fn skin(rows: &[[f32; 4]], hollow: impl Fn(Vec3) -> f32) -> Mesh {
    const TOP: usize = 74;
    const DOWN: usize = 104;
    let lines = Curve::at_knots(
        rows.iter().scan((0.0f32, rows[0]), |(run, was), k| {
            *run += Vec2::new(k[0] - was[0], k[1] - was[1]).length().max(1e-6);
            *was = *k;
            Some(*run)
        }).collect(),
        rows.to_vec(),
    );
    let side = Curve::new(&SIDE);
    // short steps where the skin turns a corner
    let mut steps = vec![];
    let mut t = 0.0;
    while t < lines.len() {
        steps.push(t);
        t += if t < 0.12 || t > lines.len() - 0.22 { 0.004 } else { 0.009 };
    }
    steps.push(lines.len());
    let mut m = Mesh::default();
    for t in &steps {
        let [x, w, s, mid] = lines.at(*t);
        let inner = w - SIDE[0][0];
        let edge = 0.770 + 0.021 * (x - 0.165);
        let rim = s - SIDE[0][1] - 0.004 * ease(0.9, 1.34, x);
        for i in 0..TOP {
            // flat-topped in the middle, most of its fall in the last hand's width
            let y = inner * (i as f32 / TOP as f32);
            let k = (y / edge.min(inner)).min(1.0).powf(2.4);
            let ledge = 0.420 + 0.10 * (x - 0.2) / 1.1;
            let raised = 0.0070 * ease(ledge + 0.024, ledge - 0.024, y) * ease(0.185, 0.30, x) * ease(1.42, 1.30, x);
            m.points.push(c(x, y, mid + (rim - mid) * k + raised));
        }
        for i in 0..=DOWN {
            let k = i as f32 / DOWN as f32;
            let [inset, d] = side.at(side.len() * k);
            m.points.push(c(x, w - inset, s - d));
        }
    }
    let n = TOP + DOWN + 1;
    for i in 0..steps.len() - 1 {
        for j in 0..n - 1 {
            let q = [i * n + j, i * n + j + 1, (i + 1) * n + j + 1, (i + 1) * n + j].map(|k| k as u32);
            m.tris.extend([[q[0], q[1], q[2]], [q[0], q[2], q[3]]]);
        }
    }
    // a pressed lip stands proud round each wheel
    m.weld(1e-5).map(|p| {
        if p.x < 0.90 {
            return p;
        }
        p + Vec3::X * 0.0095 * ease(0.034, 0.022, hollow(p))
    })
}

fn screen(y: f32, h: f32) -> f32 {
    let z = h - LIFT;
    let k = (z - 1.225) / 0.515;
    1.460 + 0.460 * k + 0.030 * (k * PI).sin().max(0.0) * 0.5 + (0.120 - 0.022 * k) * (y.abs() / 0.75).powf(2.3) - AXLE
}

fn back(y: f32, h: f32) -> f32 {
    2.768 - 0.098 * (h - LIFT - 1.23) - 0.045 * (y.abs() / 0.80).powf(2.6) - AXLE
}

fn flank(h: f32) -> f32 {
    let d = h - LIFT - 1.235;
    0.905 - 0.20 * d - 0.23 * d * d.abs()
}

/// Negative inside the cab above the belt.
fn cabin(p: Vec3) -> f32 {
    let (u, y, h) = (-p.z, p.x, p.y);
    let x = u + AXLE;
    let top = 1.829 + LIFT - if x < 2.35 { 0.026 } else { 0.021 } * ((x - 2.35) / 0.3).powi(2) - 0.034 * (y / 0.60).powi(2);
    let sides = (y - flank(h)) * 0.95;
    let lid = smooth_max(h - top, sides, 0.150);
    let front = smooth_max(lid, (screen(y, h) - u) * 0.74, 0.085);
    smooth_max(front, (u - back(y, h)) * 0.97, 0.120)
}

const CAB: Cab = Cab { screen, back, flank, skin: cabin, low: 1.212 + LIFT, high: 1.765 + LIFT, from: 1.94 - AXLE, to: 2.70 - AXLE };

/// Half a shut line.
const GAP: f32 = 0.0026;
const DOOR: [f32; 2] = [1.548, 2.600];
const WINDOW: [[f32; 2]; 13] = [[1.640, 1.10], [1.640, 1.235], [1.700, 1.325], [1.800, 1.460], [1.900, 1.595], [1.965, 1.675], [1.990, 1.692], [2.030, 1.698], [2.400, 1.698], [2.520, 1.692], [2.560, 1.672], [2.578, 1.632], [2.598, 1.10]];

fn sweep_on(l: &[Vec3], a: f32, b: f32) -> Mesh {
    Mesh::sweep(l, &ellipse(a, b, 12), true, false, |_| Vec3::Y, |_| 1.0)
}

/// Longest open edge of a sheet, in `n` even steps.
fn rim_of(m: &Mesh, n: usize) -> Vec<Vec3> {
    let l = m.loops().into_iter().max_by_key(|l| l.0.len()).map(|l| l.0.iter().map(|&i| m.points[i as usize]).collect::<Vec<_>>()).unwrap_or_default();
    resample(&l, n)
}

/// Everything painted that you can see.
fn panels(b: &mut Bench) {
    let mild = metal(1.95e8, 3.3e8, 0.75);
    let fold = |m: Mesh, r: f32, d: f32| m.hem(r, d, |p| p.x.abs() > 1e-4);
    let (fa, ra) = (arch(&FRONT_ARCH), arch(&REAR_ARCH));
    let front = skin(&NOSE_AND_CAB, &fa);
    let foot = Curve::at_knots(vec![0.0, 0.17, 0.40, 1.30, 1.54, 2.9], vec![[0.640], [0.640], [0.585], [0.560], [0.506], [0.500]]);
    let sill = move |p: Vec3| foot.at(r(p).x)[0] - r(p).z;
    let edge = |x: f32| 0.770 + 0.021 * (x - 0.165);
    // how far past the hood's rear edge
    let rear = |p: Vec3| r(p).x - 1.343 - 0.075 * (r(p).y / 0.79).powi(2);
    let hood = |p: Vec3| (r(p).y - edge(r(p).x)).max(rear(p));
    let ahead = |p: Vec3| r(p).x - DOOR[0] - 0.004 * ease(1.15, 0.9, r(p).z);
    b.stage = 7;
    let wing = front.drop(fa).drop(|p| -sill(p)).keep(|p| ahead(p) + GAP).keep(|p| edge(r(p).x) + GAP - r(p).y).drop(|p| (rear(p) - GAP).max(r(p).y - 0.80).max(-1.0));
    let wing_skin = wing.clone();
    b.sheet("front wing ~", fold(wing, 0.0024, 0.016), Finish::Paint, 0.9, 14.4, &mild);
    b.stage = 9;
    let lid = front.keep(|p| hood(p) + GAP);
    b.sheet("hood", fold(lid.clone(), 0.0024, 0.014).both(), Finish::Paint, 0.9, 14.7, &mild);
    let ribs = |p: Vec3| {
        let q = r(p);
        let inside = hood(p).max(0.165 - q.x);
        let brace = ((q.y - (0.08 + 0.50 * ((q.x - 0.78) / 0.52).abs())).abs() - 0.045).min(q.y - 0.04);
        (-(inside + 0.080)).min(brace).max(inside + 0.012)
    };
    b.sheet("hood frame", lid.offset(-0.018).keep(ribs).hem(0.004, 0.006, |p| p.x.abs() > 1e-4).both(), Finish::Under, 0.8, 11.0, &mild);
    b.stage = 3;
    // between hood and screen, with its row of slots
    let slots = |p: Vec3| {
        let q = r(p);
        let k = ((q.y / 0.030).fract() - 0.5).abs() * 0.030 - 0.0045;
        k.max((q.x - 1.415 - 0.075 * (q.y / 0.79).powi(2)).abs() - 0.022).max(q.y - 0.56).max(0.08 - q.y)
    };
    let cowl = front.keep(|p| (-rear(p) + GAP).max(r(p).y - 0.850).max(r(p).x - screen(p.x, 1.225 + LIFT) - AXLE - 0.035)).keep(|p| (r(p).y - edge(r(p).x)).max(-9.0).min(DOOR[0] - r(p).x + GAP)).drop(slots);
    b.sheet("scuttle panel", fold(cowl, 0.002, 0.010).both(), Finish::Paint, 0.9, 5.0, &mild);
    // doors, and the body side that is left round them
    let body = front.keep(|p| -ahead(p) + GAP).keep(|p| 0.862 - r(p).y).drop(|p| -sill(p));
    let shut = [Vec2::new(1.40, 1.50), Vec2::new(1.40, 0.596), Vec2::new(2.485, 0.596), Vec2::new(2.528, 0.655), Vec2::new(2.532, 0.80), Vec2::new(2.532, 1.50)];
    let door = |p: Vec3| polygon(Vec2::new(r(p).x, r(p).z), &shut, 0.068);
    let leaf = body.keep(|p| door(p) + GAP);
    let leaf_skin = leaf.clone();
    b.stage = 6;
    b.sheet("door ~", fold(leaf, 0.0024, 0.024), Finish::Paint, 0.9, 20.0, &mild);
    b.stage = 3;
    let corner = body.drop(|p| door(p) - GAP);
    let corner_skin = corner.clone();
    b.sheet("cab side ~", fold(corner, 0.0024, 0.018), Finish::Paint, 0.9, 7.0, &mild);
    cab(b, &mild);
    // the bed, a box of its own behind a hand's gap
    b.stage = 5;
    let bed = skin(&BED, &ra);
    let low = |p: Vec3| r(p).z - (0.560 + 0.020 * ease(3.4, 4.3, r(p).x) + 0.050 * ease(4.3, 4.86, r(p).x));
    let side = bed.keep(|p| -low(p)).drop(ra).keep(|p| 0.850 - r(p).y - 0.072 * ease(4.835, 4.855, r(p).x) - 0.05 * ease(2.806, 2.800, r(p).x)).drop(|p| (r(p).y - 0.845).max(1.20 - r(p).z).max(r(p).x - 4.80).max(2.82 - r(p).x));
    let side_skin = side.clone();
    b.sheet("bedside ~", fold(side, 0.0026, 0.020), Finish::Paint, 0.9, 20.0, &mild);
    load_bed(b, &mild);
    // the pale band between the two bright lines, and the lines
    let pale = |p: Vec3, rows: &[[f32; 4]]| {
        let q = r(p);
        (q.z - (line(rows, q.x).1 - 0.156)).max(0.745 - q.z).max(0.9 - q.y)
    };
    let tail = |p: Vec3| r(p).x - 4.795;
    for (n, m, rows, hole, on, stage) in [
        ("front wing", &wing_skin, &NOSE_AND_CAB[..], Some(&FRONT_ARCH), "front wing ~", 7u8),
        ("door", &leaf_skin, &NOSE_AND_CAB[..], None, "door ~", 6),
        ("cab side", &corner_skin, &NOSE_AND_CAB[..], None, "cab side ~", 3),
        ("bedside", &side_skin, &BED[..], Some(&REAR_ARCH), "bedside ~", 5),
    ] {
        b.stage = stage;
        let clear = |p: Vec3| hole.map_or(-1.0, |k| 0.040 - arch(k)(p));
        b.rides(&format!("{n} band ~"), m.keep(|p| pale(p, rows).max(tail(p)).max(0.205 - r(p).x).max(clear(p))).offset(0.0011), Finish::Second, 0.2, on);
    }
    let strip = |rows: &[[f32; 4]], a: f32, z: f32, upper: bool| {
        let n = ((z - a) / 0.02).max(2.0) as usize;
        let l: Vec<Vec3> = (0..=n).map(|i| {
            let x = a + (z - a) * i as f32 / n as f32;
            on_side(rows, x, if upper { line(rows, x).1 - 0.152 } else { 0.741 }, 0.0025)
        }).collect();
        sweep_on(&l, 0.0045, if upper { 0.0085 } else { 0.0100 })
    };
    let cuts = [
        ("front wing", &NOSE_AND_CAB[..], vec![(0.200, 1.540, true), (0.200, 0.372, false), (1.325, 1.540, false)], "front wing ~", 7u8),
        ("door", &NOSE_AND_CAB[..], vec![(1.556, 2.594, true), (1.558, 2.592, false)], "door ~", 6),
        ("cab side", &NOSE_AND_CAB[..], vec![(2.606, 2.730, true), (2.606, 2.730, false)], "cab side ~", 3),
        ("bedside", &BED[..], vec![(2.835, 4.790, true), (2.835, 3.360, false), (4.318, 4.790, false)], "bedside ~", 5),
    ];
    for (n, rows, runs, on, stage) in cuts {
        b.stage = stage;
        b.rides(&format!("{n} bright strip ~"), runs.iter().fold(Mesh::default(), |m, k| m.with(&strip(rows, k.0, k.1, k.2))), Finish::Chrome, 0.4, on);
    }
    b.stage = 5;
    let flap = |p: Vec3| polygon(Vec2::new(r(p).x, r(p).z), &[Vec2::new(3.005, 0.955), Vec2::new(3.105, 0.955), Vec2::new(3.105, 1.055), Vec2::new(3.005, 1.055)], 0.022).max(0.9 - r(p).y);
    b.rides("fuel door", bed.keep(flap).offset(0.0026).hem(0.0015, 0.004, |_| true).mirrored(), Finish::Second, 0.3, "bedside right");
}

/// The cab above the belt, its back, and its glass.
fn cab(b: &mut Bench, mild: &crate::vehicle::Matter) {
    let shell = canopy(&CAB);
    let open: Vec<Vec2> = WINDOW.iter().map(|p| Vec2::from(*p)).collect();
    let side = |p: Vec3, grow: f32| polygon(Vec2::new(r(p).x, r(p).z), &open, grow).max(0.60 - r(p).y);
    let front = |p: Vec3| {
        let q = r(p);
        let across = q.y - (0.750 - 0.174 * (q.z - 1.215));
        let high = q.z - 1.738 + 0.040 * (q.y / 0.66).powi(2);
        smooth_max(smooth_max(across, high, 0.10), 1.236 - q.z, 0.05).max(q.x - 2.12)
    };
    let behind = |p: Vec3| {
        let q = r(p);
        let across = q.y - (0.795 - 0.242 * (q.z - 1.295));
        smooth_max(smooth_max(across, q.z - 1.688, 0.13), 1.300 - q.z, 0.13).max(2.5 - q.x)
    };
    b.stage = 3;
    b.sheet("roof", shell.drop(front).drop(behind).drop(|p| side(p, 0.040)).keep(|p| 1.215 - r(p).z).hem(0.003, 0.012, |p| p.x.abs() > 1e-4).both(), Finish::Paint, 0.9, 17.5, mild);
    // the back of the cab goes on down behind the bed, stiffened by pressed beads
    let wall = Mesh::grid(46, 90, |s, t| {
        let z = 1.222 - 0.662 * s;
        let half = 0.905 - tuck(1.235 - z);
        let y = half * (t * 2.0 - 1.0);
        let bead = [1.10f32, 0.90, 0.70].iter().map(|k| ease(0.020, 0.008, (z - k).abs())).sum::<f32>() * ease(half - 0.05, half - 0.10, y.abs());
        c(2.7695 - 0.006 * bead - 0.012 * (y / 0.9).abs().powi(4) * ease(1.15, 1.222, z), y, z)
    });
    b.sheet("cab back", wall, Finish::Paint, 0.9, 12.0, mild);
    let rail: Vec<Vec3> = path(&[c(1.60, flank(1.24 + LIFT), 1.240), c(1.72, flank(1.41 + LIFT), 1.410), c(1.90, flank(1.655 + LIFT), 1.655), c(1.975, flank(1.735 + LIFT), 1.735), c(2.06, flank(1.750 + LIFT), 1.750), c(2.40, flank(1.750 + LIFT), 1.750), c(2.60, flank(1.742 + LIFT), 1.742), c(2.65, flank(1.68 + LIFT), 1.680), c(2.668, flank(1.55 + LIFT), 1.55)], 0.01).into_iter().map(|p| inside_by(cabin, p + Vec3::X * 0.03, -0.006)).collect();
    b.rides("drip rail ~", Mesh::sweep(&rail, &[[-0.004, -0.010], [0.006, -0.009], [0.009, 0.001], [0.007, 0.004], [0.005, -0.003], [-0.004, -0.004]].map(Vec2::from), true, false, |_| Vec3::X, |_| 1.0).with(&sweep_on(&rail, 0.006, 0.006)), Finish::Paint, 0.6, "roof");
    b.stage = 5;
    let glass = shell.keep(|p| 1.226 - r(p).z).keep(front);
    let rear = shell.keep(behind);
    b.sheet("windscreen", glass.clone().offset(-0.004).both(), Finish::Glass, 6.0, 15.5, &laminated());
    b.sheet("rear window", rear.clone().offset(-0.004).both(), Finish::Pane, 4.0, 7.0, &toughened());
    for (n, g, r) in [("windscreen seal", &glass, 0.0085), ("rear window seal", &rear, 0.0095)] {
        let rim = rim_of(&g.both(), 420);
        b.rides(n, Mesh::sweep(&rim, &ellipse(r, 0.006, 14), true, true, |_| Vec3::Y, |_| 1.0), Finish::Rubber, 1.2, "roof");
    }
    let rim = rim_of(&glass.offset(0.004).both(), 420);
    b.rides("windscreen bright trim", Mesh::sweep(&rim, &ellipse(0.0035, 0.0035, 10), true, true, |_| Vec3::Y, |_| 1.0), Finish::Chrome, 0.8, "roof");
    // the door's upper half is a frame round its window
    b.stage = 6;
    let frame = shell.keep(|p| side(p, 0.034)).drop(|p| side(p, 0.0)).keep(|p| 1.218 - r(p).z);
    b.sheet("door frame ~", frame.offset(-0.0005).hem(0.003, 0.016, |p| r(p).z > 1.225), Finish::Paint, 1.0, 4.0, &metal(2.1e8, 3.5e8, 0.65));
    let pane = shell.keep(|p| (side(p, 0.0) - 0.008).max(1.205 - r(p).z)).offset(-0.012);
    b.sheet("door glass ~", pane.keep(|p| 1.868 + 0.10 * (1.45 - r(p).z) - r(p).x), Finish::Pane, 5.0, 3.6, &toughened());
    b.sheet("vent glass ~", pane.keep(|p| r(p).x - 1.852 - 0.10 * (1.45 - r(p).z)), Finish::Pane, 5.0, 0.9, &toughened());
    let post = |z: f32| c(1.860 + 0.10 * (1.45 - z), flank(z + LIFT) - 0.008, z);
    b.rides("vent post ~", Mesh::tube(&path(&[post(1.215), post(1.40), post(1.555)], 0.02), 0.0095, 14), Finish::Black, 0.5, "door frame ~");
    let belt: Vec<Vec3> = (0..=50).map(|i| { let x = 1.565 + 1.022 * i as f32 / 50.0; let (w, s) = line(&NOSE_AND_CAB, x); c(x, w - 0.083, s + 0.004) }).collect();
    b.rides("belt strip ~", sweep_on(&belt, 0.0070, 0.0055), Finish::Black, 0.4, "door ~");
}

/// Floor, walls, tubs and tailgate.
fn load_bed(b: &mut Bench, mild: &crate::vehicle::Matter) {
    let rib = |y: f32| 0.0055 * (((y / 0.115).fract().abs() - 0.5).abs() * 9.0 - 2.2).clamp(-1.0, 1.0);
    b.sheet("bed floor", Mesh::grid(66, 180, |s, t| {
        let y = -0.812 + 1.624 * t;
        c(2.812 + 1.978 * s, y, 0.770 + rib(y) * ease(0.812, 0.79, y.abs()))
    }), Finish::Paint, 1.2, 36.0, mild);
    b.sheet("bed inner side ~", Mesh::grid(80, 34, |s, t| {
        let k = Curve::new(&[[0.812, 0.768], [0.822, 0.90], [0.822, 1.14], [0.822, 1.205], [0.828, 1.228], [0.846, 1.2395], [0.866, 1.2415]]);
        let [y, z] = k.at(k.len() * t);
        // hollows for stakes along the top
        c(2.812 + 1.985 * s, y, z)
    }), Finish::Paint, 0.9, 10.0, mild);
    b.sheet("bed front", Mesh::grid(44, 80, |s, t| {
        let (y, z) = (-0.822 + 1.644 * t, 0.768 + 0.465 * s);
        let bead = (0..5).map(|i| ease(0.017, 0.007, (z - 0.84 - 0.08 * i as f32).abs())).sum::<f32>() * ease(0.80, 0.76, y.abs());
        let roll = ease(0.94, 1.0, s);
        c(2.812 + 0.006 * bead + 0.022 * roll, y, z + 0.006 * roll)
    }), Finish::Paint, 1.2, 9.5, mild);
    b.sheet("bed tub ~", Mesh::grid(54, 26, |s, t| {
        // over the wheel, then down its inner face
        let w = s * PI;
        let (k, n) = (w.cos(), w.sin().max(0.0));
        let x = 3.848 - 0.475 * k.signum() * k.abs().powf(0.45);
        let top = 0.560 + 0.460 * n.powf(0.35);
        if t < 0.65 { c(x, 0.940 - 0.360 * t / 0.65, top) } else { c(x, 0.580, top - (top - 0.560) * (t - 0.65) / 0.35 * 0.55) }
    }), Finish::Paint, 1.0, 6.5, mild);
    for (i, x) in [2.90f32, 3.30, 3.83, 4.34, 4.74].into_iter().enumerate() {
        b.sheet(&format!("bed sill {}", i + 1), beam(&[c(x, -0.80, 0.735), c(x, 0.0, 0.735), c(x, 0.80, 0.735)], 0.034, 0.026), Finish::Under, 2.0, 5.0, mild);
    }
    let gate = Curve::new(&[[4.800, 0.772], [4.7985, 0.90], [4.7985, 1.10], [4.800, 1.224], [4.8065, 1.2395], [4.822, 1.2460], [4.838, 1.2415], [4.848, 1.228], [4.8565, 1.150], [4.8595, 1.000], [4.857, 0.850], [4.848, 0.772]]);
    b.sheet("tailgate", Mesh::grid(120, 110, |s, t| {
        let [x, z] = gate.at(gate.len() * t);
        let y = -0.7715 + 1.543 * s;
        let field = polygon(Vec2::new(y, z), &[Vec2::new(-0.58, 0.88), Vec2::new(0.58, 0.88), Vec2::new(0.58, 1.09), Vec2::new(-0.58, 1.09)], 0.012);
        let out = ease(4.83, 4.845, x);
        c(x + out * (0.0055 * ease(0.010, -0.004, field) - 0.007 * (y / 0.77).powi(2)), y, z)
    }), Finish::Paint, 1.0, 23.0, mild);
    let grip = c(4.8635, 0.0, 1.160);
    b.rides("tailgate handle", boxed(grip, [0.100, 0.028, 0.005], 0.004).with(&boxed(grip + Vec3::new(0.0, 0.004, -0.007), [0.072, 0.014, 0.004], 0.0035)), Finish::Black, 0.9, "tailgate");
    b.sheet("roll pan", Mesh::grid(14, 90, |s, t| {
        let y = -0.905 + 1.81 * t;
        c(4.838 - 0.018 * (s * 1.1).powi(3) - 0.030 * (y / 0.9).powi(6), y, 0.752 - 0.118 * s)
    }), Finish::Paint, 1.2, 4.0, mild);
}

/// Lamps, grille, bumpers and everything else that is bright.
fn face(b: &mut Bench) {
    let bar = metal(2.6e8, 4.2e8, 0.6);
    let cast = metal(3.0e7, 4.0e7, 0.05);
    b.stage = 8;
    // a deep egg-crate, a bright bar across it
    let mut g = Mesh::default();
    let (lo, hi, wide) = (0.768, 1.066, 0.604);
    for i in 0..=22 {
        let y = -wide + 2.0 * wide * i as f32 / 22.0;
        g.add(&boxed(c(0.178, y, 0.5 * (lo + hi)), [0.0016, 0.5 * (hi - lo), 0.022], 0.0010));
    }
    for i in 0..=12 {
        g.add(&boxed(c(0.176, 0.0, lo + (hi - lo) * i as f32 / 12.0), [wide, 0.0016, 0.022], 0.0010));
    }
    let plate = |x: f32, y: f32| Mesh::grid(60, 14, move |s, t| c(x, -y + 2.0 * y * s, 0.768 + 0.298 * t));
    b.caged("grille", g, plate(0.176, 0.604), Finish::Black, 2.5, 3.6, &cast);
    b.rides("grille bar", boxed(c(0.151, 0.0, 0.917), [0.604, 0.0215, 0.007], 0.006).with(&boxed(c(0.1465, 0.0, 0.917), [0.600, 0.0045, 0.004], 0.003)), Finish::Chrome, 0.7, "grille");
    let ring = |y0: f32, y1: f32, z0: f32, z1: f32, x: f32, r: f32, a: f32, d: f32| {
        let k = [[y0, z0], [y1, z0], [y1, z1], [y0, z1]];
        let mut l = vec![];
        for i in 0..4 {
            let (p, q, n) = (Vec2::from(k[i]), Vec2::from(k[(i + 1) % 4]), Vec2::from(k[(i + 2) % 4]));
            let (e, f) = ((q - p).normalize(), (n - q).normalize());
            for j in 0..30 {
                l.push(p.lerp(q, 0.02 + 0.96 * j as f32 / 30.0).clamp(Vec2::new(y0.min(y1), z0), Vec2::new(y0.max(y1), z1)));
            }
            l.truncate(l.len() - 1);
            for j in 0..=8 {
                let t = j as f32 / 8.0;
                l.push((q - e * r) * (1.0 - t) * (1.0 - t) + q * 2.0 * t * (1.0 - t) + (q + f * r) * t * t);
            }
        }
        // only the straights between the roundings
        let l: Vec<Vec3> = l.into_iter().map(|p| c(x, p.x, p.y)).collect();
        Mesh::sweep(&resample(&l, 240), &ellipse(a, d, 12), true, true, |_| Vec3::Z, |_| 1.0)
    };
    b.rides("grille surround", ring(-0.612, 0.612, 0.762, 1.072, 0.150, 0.006, 0.0085, 0.0085), Finish::Chrome, 1.0, "grille");
    b.rides("turn signal ~", boxed(c(0.215, 0.520, 0.840), [0.075, 0.030, 0.010], 0.008), Finish::Amber, 0.3, "grille");
    // two lamps, one over the other, each in its own well
    let lamps = [0.990f32, 0.850];
    let well = |p: Vec3| lamps.iter().map(|z| polygon(Vec2::new(p.x, p.y - LIFT), &[Vec2::new(0.672, z - 0.040), Vec2::new(0.822, z - 0.040), Vec2::new(0.822, z + 0.040), Vec2::new(0.672, z + 0.040)], 0.014)).fold(1.0, f32::min);
    let bezel = Mesh::grid(70, 70, |s, t| {
        let (y, z) = (0.622 + 0.262 * s, 0.763 + 0.309 * t);
        c(0.150 + 0.010 * ease(0.845, 0.90, y), y, z)
    });
    b.sheet("lamp bezel ~", bezel.drop(well).hem(0.004, 0.020, |_| true), Finish::Steel, 2.0, 0.9, &cast);
    for (n, z) in [("upper", lamps[0]), ("lower", lamps[1])] {
        let m = c(0.170, 0.747, z);
        let pane = |grow: f32, bulge: f32, flute: f32| Mesh::grid(50, 80, move |s, t| {
            let (a, k) = (s, (t * TAU).sin_cos());
            // a rounded oblong, filled from the middle
            let e = (k.1.abs().powi(8) + k.0.abs().powi(8)).powf(-0.125);
            let (y, h) = (a * e * k.1 * (0.080 + grow), a * e * k.0 * (0.047 + grow));
            let f = flute * ((y * 330.0).sin() * 0.5 + 0.5) * ease(1.0, 0.92, a);
            m + Vec3::new(y, h, bulge * (1.0 - a * a) + f)
        });
        b.rides(&format!("{n} headlamp ~"), pane(0.0, 0.008, 0.0012), Finish::LampGlass, 0.9, "lamp bezel ~");
        b.rides(&format!("{n} lamp reflector ~"), pane(-0.002, -0.048, 0.0).moved(Vec3::Z * -0.006), Finish::Mirror, 0.3, "lamp bezel ~");
        b.rides(&format!("{n} lamp bulb ~"), blob(Vec3::new(0.014, 0.010, 0.012)).moved(m - Vec3::Z * 0.026), Finish::Chrome, 0.05, "lamp bezel ~");
        b.rides(&format!("{n} lamp ring ~"), ring(0.747 - 0.090, 0.747 + 0.090, z - 0.056, z + 0.056, 0.150, 0.020, 0.0055, 0.0045), Finish::Chrome, 0.2, "lamp bezel ~");
    }
    b.sheet("front valance", Mesh::grid(100, 12, |s, t| {
        let y = -0.885 + 1.77 * s;
        c(0.146 - 0.012 * t + 0.010 * ease(0.80, 0.885, y.abs()), y, 0.760 - 0.095 * t)
    }), Finish::Paint, 0.9, 3.0, &metal(1.95e8, 3.3e8, 0.75));
    // bumpers
    let plan = |v: &[[f32; 2]]| v.iter().map(|p| [p[0] - AXLE, p[1]]).collect::<Vec<_>>();
    let tall = |v: &[[f32; 2]]| v.iter().map(|p| [p[0], p[1] + LIFT]).collect::<Vec<_>>();
    let nose = plan(&[[0.004, 0.0], [0.006, 0.40], [0.014, 0.74], [0.028, 0.875], [0.058, 0.948], [0.120, 0.978], [0.215, 0.990]]);
    let front = blade(&nose, &tall(&[[-0.075, 0.662], [-0.045, 0.674], [-0.016, 0.672], [-0.002, 0.655], [0.004, 0.615], [0.005, 0.560], [0.002, 0.500], [-0.008, 0.460], [-0.028, 0.442], [-0.060, 0.440]]), 1.0);
    b.sheet("front bumper", front.both().hem(0.003, 0.006, |_| true), Finish::Chrome, 2.6, 19.0, &bar);
    b.rides("bumper rubber", blade(&nose, &tall(&[[0.004, 0.581], [0.011, 0.578], [0.013, 0.560], [0.011, 0.542], [0.004, 0.539]]), 1.0).keep(|p| p.x - 0.86).both(), Finish::Black, 2.0, "front bumper");
    let bolts = |x: f32, z: f32, s: f32| [0.36f32, 0.60].iter().fold(Mesh::default(), |m, y| m.with(&blob(Vec3::new(0.013, 0.013, 0.006)).moved(c(x, *y, z) + Vec3::Z * s)));
    b.rides("bumper bolts ~", bolts(0.004, 0.630, 0.0), Finish::Chrome, 0.2, "front bumper");
    let tail = plan(&[[4.990, 0.0], [4.989, 0.42], [4.982, 0.70], [4.968, 0.82], [4.935, 0.872], [4.890, 0.886]]);
    let rear = blade(&tail, &tall(&[[-0.105, 0.678], [-0.050, 0.681], [-0.012, 0.678], [0.0, 0.662], [0.001, 0.615], [-0.010, 0.600], [-0.010, 0.560], [0.001, 0.545], [-0.002, 0.515], [-0.016, 0.501], [-0.060, 0.500]]), -1.0).flipped();
    b.stage = 6;
    b.sheet("rear bumper", rear.both().hem(0.003, 0.006, |_| true), Finish::Chrome, 2.6, 21.0, &bar);
    b.rides("rear plate", boxed(c(4.984, 0.0, 0.590), [0.152, 0.076, 0.001], 0.001), Finish::Second, 0.2, "rear bumper");
    // tail lamps wrap the corner
    let wrap = Curve::new(&[[4.870, 0.792], [4.870, 0.870], [4.8685, 0.905], [4.862, 0.932], [4.848, 0.950], [4.810, 0.964]]);
    let lens = |z0: f32, z1: f32, out: f32| Mesh::grid(50, 60, |s, t| {
        let [x, y] = wrap.at(wrap.len() * s);
        let z = z0 + (z1 - z0) * t;
        let edge = (t * (1.0 - t) * 4.0 * s * (1.0 - s) * 4.0).clamp(0.0, 1.0).powf(0.2);
        let rib = 0.0010 * ((z * 520.0).sin() * 0.5 + 0.5);
        let y = y - tuck(1.241 - z) * ease(0.79, 0.95, y);
        c(x - 0.007 + (out + rib) * edge * ease(1.0, 0.7, s), y - 0.004 + (out + rib) * edge * ease(0.4, 0.8, s), z)
    });
    b.rides("tail lamp ~", lens(0.880, 1.118, 0.008).with(&lens(0.735, 0.796, 0.008)), Finish::Red, 0.6, "bedside ~");
    b.rides("reversing lamp ~", lens(0.804, 0.872, 0.008), Finish::LampGlass, 0.2, "bedside ~");
    b.rides("reversing lamp back ~", lens(0.804, 0.872, 0.002), Finish::Mirror, 0.1, "bedside ~");
    let rung = |z: f32| {
        let l: Vec<Vec3> = (0..=40).map(|i| { let [x, y] = wrap.at(wrap.len() * i as f32 / 40.0); c(x, y - tuck(1.241 - z) * ease(0.79, 0.95, y), z) }).collect();
        sweep_on(&l, 0.0045, 0.0040)
    };
    let upright = |k: f32| {
        let [x, y] = wrap.at(wrap.len() * k);
        let l: Vec<Vec3> = (0..=40).map(|i| { let z = 0.731 + 0.391 * i as f32 / 40.0; c(x, y - tuck(1.241 - z) * ease(0.79, 0.95, y), z) }).collect();
        Mesh::sweep(&l, &ellipse(0.0045, 0.0040, 12), true, false, |_| Vec3::Z, |_| 1.0)
    };
    b.rides("tail lamp frame ~", [0.731, 0.800, 0.876, 1.122].iter().fold(upright(0.0).with(&upright(1.0)), |m, z| m.with(&rung(*z))), Finish::Chrome, 0.3, "bedside ~");
    let marker = |rows: &[[f32; 4]], x: f32, z: f32| Mesh::grid(20, 14, |s, t| {
        let (p, q) = (s * 2.0 - 1.0, t * 2.0 - 1.0);
        on_side(rows, x + 0.052 * p, z + 0.021 * q, 0.0065 * ((1.0 - p.powi(8)) * (1.0 - q.powi(8))).max(0.0).powf(0.4) + 0.0008)
    });
    b.stage = 7;
    b.rides("front marker ~", marker(&NOSE_AND_CAB, 0.290, 0.900), Finish::Amber, 0.15, "front wing ~");
    b.stage = 6;
    b.rides("rear marker ~", marker(&BED, 4.690, 0.905), Finish::Red, 0.15, "bedside ~");
    // paddles to open the doors
    let h = |x: f32, z: f32, o: f32| on_side(&NOSE_AND_CAB, x, z, o);
    let grip = Mesh::sweep(&path(&[h(2.430, 1.092, 0.002), h(2.440, 1.092, 0.016), h(2.480, 1.092, 0.023), h(2.545, 1.092, 0.022), h(2.562, 1.092, 0.012), h(2.566, 1.092, 0.002)], 0.004), &ellipse(0.006, 0.014, 18), true, false, |_| Vec3::Y, |_| 1.0);
    b.rides("door handle ~", grip.with(&blob(Vec3::new(0.004, 0.019, 0.068)).moved(h(2.498, 1.092, 0.0))).with(&turned(h(2.545, 1.040, -0.002), Vec3::X, &[[0.0, 0.010], [0.006, 0.0095], [0.008, 0.0]], 24)), Finish::Chrome, 0.6, "door ~");
    // big square mirrors on their brackets
    let m = c(1.735, 1.085, 1.400);
    let head = boxed(m, [0.088, 0.066, 0.022], 0.018);
    let arm = |z: f32, dz: f32| Mesh::tube(&path(&[c(1.70, 0.912 - 0.05 * (z - 1.23), z), c(1.70, 0.975, z + dz * 0.4), m + Vec3::new(-0.03, dz - 0.04, 0.012)], 0.01), 0.0065, 12);
    b.rides("door mirror ~", head.with(&arm(1.245, 0.02)).with(&arm(1.215, -0.02)).with(&boxed(c(1.70, 0.910, 1.230), [0.006, 0.030, 0.030], 0.004)), Finish::Chrome, 2.0, "door ~");
    b.rides("mirror glass ~", boxed(m - Vec3::Z * 0.0225, [0.080, 0.058, 0.001], 0.0008), Finish::Mirror, 0.3, "door ~");
    b.stage = 7;
    let mut w = Mesh::default();
    for (y, s) in [(0.36f32, 1.0f32), (-0.30, 1.0)] {
        let on = |y: f32, z: f32| at(screen(y, z + LIFT) - 0.014, y, z + LIFT + 0.006);
        let p = c(1.440, y, 1.228);
        let (k, q) = (on(y - 0.10 * s, 1.262), on(y - 0.26 * s, 1.272));
        w.add(&Mesh::tube(&path(&[p, p.lerp(k, 0.6) + Vec3::Y * 0.018, k], 0.01), 0.004, 8)).add(&turned(p - Vec3::Y * 0.022, Vec3::Y, &[[0.0, 0.013], [0.026, 0.012], [0.032, 0.0]], 18));
        let l: Vec<Vec3> = (0..=16).map(|i| on(y + 0.06 - 0.44 * i as f32 / 16.0, 1.257 + 0.018 * i as f32 / 16.0)).collect();
        w.add(&Mesh::tube(&l, 0.0045, 6));
        let _ = q;
    }
    b.rides("wipers", w, Finish::Black, 1.0, "scuttle panel");
}

/// Frame, and the bones of the cab.
fn shell(b: &mut Bench) {
    let mild = metal(1.95e8, 3.3e8, 0.75);
    let hot = metal(2.6e8, 4.1e8, 0.55);
    b.stage = 0;
    // an open channel, dropped in the middle and humped over the rear axle
    let rail = path(&[c(0.085, 0.405, 0.575), c(0.45, 0.405, 0.592), c(0.85, 0.405, 0.598), c(1.25, 0.410, 0.578), c(1.65, 0.420, 0.545), c(2.60, 0.430, 0.530), c(3.05, 0.440, 0.575), c(3.45, 0.450, 0.690), c(3.83, 0.450, 0.655 + 0.045), c(4.25, 0.450, 0.655), c(4.785, 0.450, 0.655)], 0.025);
    b.sheet("frame rail ~", Mesh::sweep(&rail, &[[-0.064, -0.072], [-0.030, -0.073], [-0.006, -0.073], [0.0, -0.067], [0.0, -0.034], [0.0, 0.0], [0.0, 0.034], [0.0, 0.067], [-0.006, 0.073], [-0.030, 0.073], [-0.064, 0.072]].map(|p| Vec2::new(-p[0], p[1])), false, false, |_| Vec3::Y, |_| 1.0), Finish::Under, 4.2, 58.0, &hot);
    for (n, x, z, w, h, mm, kg) in [("front crossmember", 0.170, 0.580, 0.050, 0.030, 4.0, 9.0), ("engine crossmember", 1.020, 0.585, 0.085, 0.032, 4.5, 15.0), ("gearbox crossmember", 1.840, 0.500, 0.055, 0.022, 4.0, 9.0), ("axle crossmember", 3.560, 0.700, 0.055, 0.030, 4.0, 8.0), ("tail crossmember", 4.700, 0.655, 0.050, 0.030, 3.5, 7.0)] {
        // the one under the engine dips below its sump
        let dip = if n == "engine crossmember" { 0.095 } else { 0.0 };
        b.sheet(n, beam(&[c(x, -0.400, z), c(x, -0.27, z - dip), c(x, 0.0, z - dip), c(x, 0.27, z - dip), c(x, 0.400, z)], w, h), Finish::Under, mm, kg, &hot);
    }
    b.sheet("front bumper bracket ~", Mesh::sweep(&path(&[c(0.022, 0.405, 0.560), c(0.12, 0.405, 0.566), c(0.27, 0.405, 0.584)], 0.02), &[[-0.004, -0.045], [0.004, -0.045], [0.004, 0.045], [-0.004, 0.045]].map(Vec2::from), true, false, |_| Vec3::Y, |_| 1.0), Finish::Under, 5.0, 3.5, &hot);
    b.sheet("rear bumper bracket ~", Mesh::sweep(&path(&[c(4.68, 0.450, 0.650), c(4.82, 0.450, 0.615), c(4.965, 0.450, 0.595)], 0.02), &[[-0.004, -0.045], [0.004, -0.045], [0.004, 0.045], [-0.004, 0.045]].map(Vec2::from), true, false, |_| Vec3::Y, |_| 1.0), Finish::Under, 5.0, 3.5, &hot);
    b.stage = 3;
    let hump = |x: f32, y: f32| (0.150 - 0.06 * ease(1.5, 2.5, x)) * ease(0.24, 0.13, y.abs());
    // floor, sloping up to the pedals
    b.sheet("cab floor", Mesh::grid(66, 78, |s, t| {
        let (x, y) = (1.352 + 1.408 * s, -0.835 + 1.67 * t);
        let swage = 0.005 * ((y * 28.0).sin() * 3.0).clamp(-1.0, 1.0) * ease(0.24, 0.28, y.abs()) * ease(0.80, 0.74, y.abs()) * ease(0.18, 0.24, s) * ease(1.0, 0.95, s);
        c(x, y, 0.632 + hump(x, y) + 0.135 * ease(1.53, 1.345, x) + swage)
    }), Finish::Under, 1.0, 27.0, &mild);
    for (i, x) in [1.62f32, 2.14, 2.68].into_iter().enumerate() {
        b.sheet(&format!("cab cross sill {}", i + 1), Mesh::grid(60, 8, |s, t| {
            let y = -0.82 + 1.64 * s;
            c(x + 0.05 * (t * 2.0 - 1.0), y, 0.629 + hump(x, y) - 0.030 * ease(0.0, 0.2, t) * ease(1.0, 0.8, t))
        }), Finish::Under, 1.6, 4.5, &hot);
    }
    b.sheet("rocker ~", beam(&[c(1.45, 0.862, 0.575), c(2.1, 0.862, 0.575), c(2.74, 0.862, 0.575)], 0.045, 0.058), Finish::Under, 1.3, 10.0, &hot);
    b.sheet("bulkhead", Mesh::grid(34, 72, |s, t| {
        let (y, z) = (-0.835 + 1.67 * t, 0.765 + 0.420 * s);
        c(1.350 + 0.007 * ((z * 60.0).sin() * 3.0).clamp(-1.0, 1.0) * ease(0.0, 0.1, s) * ease(1.0, 0.9, s), y, z)
    }), Finish::Paint, 1.0, 13.0, &mild);
    b.sheet("cowl box", beam(&[c(1.49, -0.82, 1.145), c(1.455, -0.4, 1.155), c(1.445, 0.0, 1.157), c(1.455, 0.4, 1.155), c(1.49, 0.82, 1.145)], 0.075, 0.038), Finish::Under, 0.9, 9.0, &mild);
    let post = |k: &[[f32; 3]], w: f32, d: f32| {
        let l: Vec<Vec3> = k.iter().map(|p| c(p[0], p[1], p[2])).map(|p| if p.y > 1.225 + LIFT { inside_by(cabin, p, 0.010 + w.hypot(d)) } else { p }).collect();
        Mesh::sweep(&path(&l, 0.025), &[[-w, -d], [w, -d], [w, d], [-w, d]].map(Vec2::from), true, false, |_| Vec3::Z, |_| 1.0)
    };
    b.sheet("hinge post ~", post(&[[1.500, 0.862, 0.600], [1.500, 0.880, 0.90], [1.505, 0.840, 1.190]], 0.045, 0.045), Finish::Under, 1.6, 8.5, &hot);
    b.sheet("lock post ~", post(&[[2.675, 0.868, 0.60], [2.675, 0.880, 0.90], [2.670, 0.855, 1.200], [2.66, 0.830, 1.35], [2.645, 0.760, 1.60], [2.62, 0.690, 1.725]], 0.032, 0.036), Finish::Under, 1.3, 9.0, &hot);
    b.sheet("screen pillar ~", post(&[[1.515, 0.835, 1.170], [1.600, 0.840, 1.250], [1.760, 0.790, 1.460], [1.930, 0.720, 1.680], [1.990, 0.680, 1.735]], 0.021, 0.023), Finish::Under, 1.3, 4.5, &hot);
    b.sheet("roof rail ~", post(&[[1.975, 0.690, 1.745], [2.30, 0.690, 1.770], [2.63, 0.690, 1.745]], 0.024, 0.018), Finish::Under, 1.1, 3.5, &hot);
    let bow = |x: f32, z: f32, w: f32, drop: f32| Mesh::grid(8, 50, move |s, t| {
        let y = -0.69 + 1.38 * t;
        c(x + w * (s * 2.0 - 1.0) + 0.045 * (y / 0.66).powi(2) * if x < 2.2 { 1.0 } else { -0.4 }, y, z - drop * (y / 0.62).powi(2) - 0.018 * (s * PI).sin())
    });
    b.sheet("screen header", bow(1.990, 1.758, 0.040, 0.036), Finish::Under, 1.0, 3.5, &mild);
    b.sheet("rear header", bow(2.625, 1.768, 0.036, 0.036), Finish::Under, 1.0, 3.0, &mild);
    b.stage = 7;
    // front sheet metal hangs on this frame
    let support = Mesh::grid(28, 84, |s, t| c(0.398, -0.780 + 1.56 * t, 0.600 + 0.500 * s)).drop(|p| (p.x.abs() - 0.355).max((0.655 - r(p).z).max(r(p).z - 1.030)));
    b.sheet("radiator support", support.hem(0.004, 0.030, |p| p.x.abs() < 0.77), Finish::Under, 1.6, 13.0, &mild);
    b.sheet("inner wing ~", Mesh::grid(60, 30, |s, t| {
        // a tunnel over the wheel, closed on the engine's side
        let w = s * PI;
        let (k, n) = (w.cos(), w.sin().max(0.0));
        let x = 0.862 - 0.468 * k.signum() * k.abs().powf(0.45);
        let top = 0.640 + 0.265 * n.powf(0.35);
        if t < 0.62 { c(x, 0.925 - 0.355 * t / 0.62, top) } else { c(x, 0.570 - 0.012 * (t - 0.62), top - (top - 0.640) * (t - 0.62) / 0.38 * 0.9) }
    }), Finish::Under, 1.0, 7.5, &mild);
}

/// A wide steel wheel with round holes, chromed, and the cap over its hub.
fn wheel() -> (Mesh, Mesh) {
    let v = |p: &[[f32; 2]]| p.iter().map(|p| Vec2::from(*p)).collect::<Vec<_>>();
    let barrel = Mesh::lathe(&v(&[
        [0.106, 0.2085], [0.110, 0.2110], [0.109, 0.2140], [0.105, 0.2150], [0.100, 0.2120], [0.097, 0.2040], [0.092, 0.1965], [0.064, 0.1940], [0.054, 0.1880], [0.046, 0.1720], [0.030, 0.1690],
        [-0.036, 0.1690], [-0.050, 0.1860], [-0.064, 0.1940], [-0.092, 0.1965], [-0.097, 0.2040], [-0.100, 0.2120], [-0.105, 0.2150], [-0.110, 0.2130], [-0.109, 0.2090],
        [-0.094, 0.1935], [-0.066, 0.1905], [-0.052, 0.1830], [-0.038, 0.1660], [0.030, 0.1660], [0.048, 0.1690], [0.056, 0.1850], [0.066, 0.1905], [0.094, 0.1935], [0.106, 0.2085],
    ]), 120);
    let face = Curve::new(&[[0.020, 0.1680], [0.030, 0.1620], [0.046, 0.1450], [0.052, 0.1250], [0.048, 0.1060], [0.034, 0.0930], [0.026, 0.0840], [0.026, 0.0600], [0.026, 0.0400]]);
    let disc = Mesh::grid(60, 260, |a, t| {
        let [x, r] = face.at(face.len() * a);
        let (s, k) = (t * TAU).sin_cos();
        Vec3::new(x, r * k, r * s)
    }).weld(1e-6).drop(|p| {
        let a = (p.z.atan2(p.y) / (TAU / 8.0)).rem_euclid(1.0) - 0.5;
        let q = Vec2::new(a * TAU / 8.0 * 0.127, p.y.hypot(p.z) - 0.127);
        q.length() - 0.0195
    }).hem(0.003, 0.004, |p| p.y.hypot(p.z) > 0.09 && p.y.hypot(p.z) < 0.16);
    let mut nuts = Mesh::default();
    for i in 0..6 {
        let (s, k) = (i as f32 / 6.0 * TAU).sin_cos();
        nuts.add(&turned(Vec3::new(0.024, 0.0699 * k, 0.0699 * s), Vec3::X, &[[0.0, 0.0125], [0.010, 0.0120], [0.020, 0.0095], [0.024, 0.004], [0.0245, 0.0]], 6));
    }
    let cap = Mesh::lathe(&v(&[[0.020, 0.0500], [0.058, 0.0490], [0.066, 0.0460], [0.070, 0.0400], [0.071, 0.0300], [0.082, 0.0270], [0.088, 0.0200], [0.090, 0.0]]), 60);
    (barrel.with(&disc).with(&nuts), cap)
}

/// Springs, axles, engine and drive.
fn works(b: &mut Bench) {
    let leaves = |x: f32, y: f32, h: f32, half: f32, n: usize| {
        let mut m = Mesh::default();
        for i in 0..n {
            let half = half * (1.0 - 0.13 * i as f32);
            let l: Vec<Vec3> = (0..=30).map(|k| {
                let d = half * (k as f32 / 15.0 - 1.0);
                at(x - AXLE + d, y, h - 0.0085 * i as f32 + 0.115 * (d / 0.62).powi(2))
            }).collect();
            m.add(&Mesh::sweep(&l, &[[-0.032, -0.0038], [0.032, -0.0038], [0.032, 0.0038], [-0.032, 0.0038]].map(Vec2::from), true, false, |_| Vec3::Y, |_| 1.0));
        }
        m
    };
    b.stage = 1;
    let (f, k) = (at(0.0, 0.0, TYRE.hub), at(REAR - AXLE, 0.0, TYRE.hub));
    // the front one drives as well: its pumpkin sits to the right, clear of the engine
    for (n, m, shift, kg, group, tube) in [("front axle", f, -0.270f32, 112.0, "front axle", 0.735f32), ("rear axle", k, 0.0, 95.0, "rear axle", 0.70)] {
        let o = m + Vec3::X * shift;
        let toward = if n == "front axle" { -1.0 } else { 1.0 };
        let case = blob(Vec3::new(0.140, 0.135, 0.120)).moved(o).with(&turned(o - Vec3::Z * toward * 0.06, -Vec3::Z * toward, &[[0.0, 0.118], [0.050, 0.112], [0.066, 0.085], [0.070, 0.0]], 36)).with(&turned(o + Vec3::Z * toward * 0.08, Vec3::Z * toward, &[[0.0, 0.095], [0.07, 0.062], [0.17, 0.045], [0.18, 0.0]], 28));
        b.lump(n, rod(m - Vec3::X * tube, m + Vec3::X * tube, 0.038).with(&case), Finish::Black, kg, group);
        let front = n == "front axle";
        let s = leaves(if front { AXLE } else { REAR }, if front { 0.405 } else { 0.520 }, TYRE.hub + 0.085, if front { 0.58 } else { 0.66 }, 6);
        b.lump(&format!("{} leaf spring ~", if front { "front" } else { "rear" }), s, Finish::Iron, if front { 18.0 } else { 24.0 }, group);
        let y = if front { 0.405 } else { 0.520 };
        let block = boxed(m + Vec3::new(y, 0.058, 0.0), [0.032, 0.022, 0.065], 0.006).with(&[-1.0f32, 1.0].iter().fold(Mesh::default(), |g, d| [-0.036f32, 0.036].iter().fold(g, |g, e| g.with(&rod(m + Vec3::new(y + e, -0.055, d * 0.050), m + Vec3::new(y + e, 0.125, d * 0.050), 0.0075)))));
        b.inner(&format!("{} spring block ~", if front { "front" } else { "rear" }), block, Finish::Iron, 4.0, group);
        let (p, q) = if front { (m + Vec3::new(0.50, 0.02, -0.09), c(1.02, 0.47, 0.80)) } else { (m + Vec3::new(0.60, 0.0, -0.08), c(4.14, 0.50, 0.70)) };
        b.inner(&format!("{} damper ~", if front { "front" } else { "rear" }), rod(p, p.lerp(q, 0.58), 0.027).with(&rod(p, q, 0.009)), Finish::Second, 2.0, group);
    }
    let end = f + Vec3::X * (TRACK * 0.5 - 0.105);
    b.inner("steering knuckle ~", blob(Vec3::new(0.050, 0.115, 0.065)).moved(end - Vec3::X * 0.05).with(&rod(end - Vec3::X * 0.04, end + Vec3::X * 0.11, 0.052)), Finish::Iron, 21.0, "front axle");
    b.inner("front brake ~", turned(end + Vec3::X * 0.020, Vec3::X, &[[0.0, 0.05], [0.0, 0.150], [0.0125, 0.150], [0.0125, 0.140], [0.0195, 0.140], [0.0195, 0.150], [0.032, 0.150], [0.032, 0.075], [0.06, 0.07], [0.06, 0.0]], 72).with(&boxed(end + Vec3::new(0.034, 0.03, -0.125), [0.045, 0.075, 0.035], 0.012)), Finish::Iron, 16.5, "front axle");
    b.inner("rear brake ~", turned(k + Vec3::X * (REAR_TRACK * 0.5 - 0.095), Vec3::X, &[[0.0, 0.0], [0.0, 0.148], [0.012, 0.152], [0.085, 0.147], [0.090, 0.130], [0.092, 0.0]], 64), Finish::Iron, 15.0, "rear axle");
    b.inner("tie rod", rod(f + Vec3::new(0.66, -0.045, -0.15), f + Vec3::new(-0.66, -0.045, -0.15), 0.014), Finish::Iron, 6.0, "front axle");
    b.stage = 2;
    // the same iron vee-eight as the saloon's, higher and further back
    vee_eight(b, Vec3::new(0.0, 0.350, -0.105));
    b.lump("gearbox", turned(at(0.435, 0.0, 0.770), -Vec3::Z, &[[0.0, 0.0], [0.0, 0.195], [0.10, 0.185], [0.20, 0.145], [0.50, 0.122], [0.62, 0.110], [0.64, 0.0]], 36).with(&boxed(at(0.76, 0.0, 0.655), [0.140, 0.040, 0.16], 0.015)), Finish::Alloy, 75.0, "engine");
    b.lump("transfer case", boxed(at(1.165, -0.10, 0.715), [0.190, 0.115, 0.085], 0.05).with(&turned(at(1.05, -0.27, 0.675), Vec3::Z, &[[0.0, 0.0], [0.0, 0.075], [0.08, 0.05], [0.10, 0.0]], 28)).with(&turned(at(1.24, 0.0, 0.770), -Vec3::Z, &[[0.0, 0.0], [0.0, 0.070], [0.12, 0.050], [0.14, 0.0]], 28)), Finish::Alloy, 36.0, "engine");
    b.inner("rear prop shaft", rod(at(1.37, 0.0, 0.765), k + Vec3::new(0.0, 0.0, 0.25), 0.038), Finish::Under, 10.0, "rear axle");
    b.inner("front prop shaft", rod(at(0.95, -0.27, 0.675), f + Vec3::new(-0.27, 0.01, -0.25), 0.026), Finish::Under, 8.0, "front axle");
    b.lump("steering box", boxed(c(0.62, 0.335, 0.625), [0.050, 0.075, 0.10], 0.02).with(&rod(c(0.66, 0.34, 0.60), c(0.60, 0.33, 0.44), 0.016)), Finish::Iron, 16.0, "steering box");
    let mut fins = boxed(c(0.425, 0.0, 0.845), [0.330, 0.195, 0.022], 0.006);
    for i in 0..56 {
        fins.add(&boxed(c(0.425, 0.0, 0.665 + 0.0066 * i as f32), [0.325, 0.0006, 0.029], 0.0003));
    }
    for s in [1.0, -1.0] {
        fins.add(&boxed(c(0.425, 0.355 * s, 0.845), [0.030, 0.205, 0.032], 0.012));
    }
    b.stage = 7;
    b.caged("radiator", fins, boxed(c(0.425, 0.0, 0.845), [0.380, 0.200, 0.024], 0.018), Finish::Black, 1.2, 20.0, &metal(1.0e8, 2.0e8, 0.4));
    b.rides("radiator hoses", Mesh::tube(&path(&[c(0.45, 0.30, 0.985), c(0.56, 0.24, 1.00), c(0.72, 0.09, 0.965)], 0.01), 0.022, 16).with(&Mesh::tube(&path(&[c(0.45, -0.32, 0.70), c(0.55, -0.26, 0.69), c(0.70, -0.12, 0.74)], 0.01), 0.024, 16)), Finish::Rubber, 2.0, "radiator");
    b.lump("battery", boxed(c(0.56, -0.645, 0.995), [0.085, 0.095, 0.125], 0.008).with(&boxed(c(0.56, -0.645, 0.895), [0.095, 0.010, 0.14], 0.004)), Finish::Black, 19.0, "battery");
    b.stage = 4;
    b.lump("brake booster", turned(c(1.345, 0.46, 1.000), Vec3::Z, &[[0.0, 0.0], [0.0, 0.125], [0.05, 0.132], [0.06, 0.132], [0.12, 0.100], [0.135, 0.05], [0.15, 0.036], [0.29, 0.034], [0.29, 0.0]], 44), Finish::Black, 9.0, "brake booster");
    b.lump("heater box", boxed(c(1.265, -0.50, 0.985), [0.220, 0.120, 0.070], 0.02), Finish::Black, 18.0, "heater box");
    // exhaust, tank, spare
    let pipe = path(&[c(1.12, 0.21, 0.66), c(1.32, 0.29, 0.56), c(1.70, 0.30, 0.500), c(2.35, 0.28, 0.505)], 0.015);
    b.lump("silencer", Mesh::sweep(&path(&[c(2.35, 0.27, 0.505), c(2.95, 0.27, 0.520)], 0.02), &ellipse(0.110, 0.055, 32), true, false, |_| Vec3::Y, |t| if (0.02..0.98).contains(&t) { 1.0 } else { 0.55 }), Finish::Steel, 11.0, "exhaust");
    b.lump("exhaust pipe", Mesh::tube(&pipe, 0.028, 18).with(&Mesh::tube(&path(&[c(2.94, 0.27, 0.52), c(3.30, 0.28, 0.62), c(3.83, 0.30, 0.70), c(4.18, 0.36, 0.60), c(4.42, 0.62, 0.52), c(4.60, 0.86, 0.50)], 0.015), 0.026, 18)), Finish::Steel, 11.0, "exhaust");
    b.lump("fuel tank", boxed(c(3.080, -0.655, 0.600), [0.140, 0.115, 0.270], 0.03).with(&Mesh::tube(&path(&[c(3.05, -0.72, 0.70), c(3.05, -0.86, 0.82), c(3.055, -0.955, 1.000)], 0.015), 0.024, 16)), Finish::Black, 60.0, "fuel tank");
    let tyre = TYRE.mesh();
    let (rim, cap) = wheel();
    b.stage = 5;
    b.lump("spare wheel", tyre.clone().with(&rim).turned(Quat::from_rotation_z(-PI * 0.5)).moved(c(4.395, 0.0, 0.515)), Finish::Tyre, 26.0, "spare wheel");
    b.stage = 9;
    for (axle, u, t) in [("front", 0.0, TRACK), ("rear", REAR - AXLE, REAR_TRACK)] {
        let (to, group) = (at(u, t * 0.5, TYRE.hub), format!("{axle} axle"));
        b.lump(&format!("{axle} tyre ~"), tyre.clone().moved(to), Finish::Tyre, 18.5, &group);
        b.inner(&format!("{axle} tyre letters ~"), TYRE.band(0.243, 0.247).moved(to), Finish::White, 0.0, &group);
        b.inner(&format!("{axle} wheel ~"), rim.clone().moved(to), Finish::Chrome, 11.5, &group);
        b.inner(&format!("{axle} hub cap ~"), cap.clone().moved(to), Finish::Black, 0.8, &group);
    }
}

fn inside(b: &mut Bench) {
    let mild = metal(1.9e8, 3.2e8, 0.6);
    b.stage = 4;
    let (cushion, back) = bench_seat(2.205 - AXLE, 0.985 + LIFT, 0.52, 0.47, 0.710);
    b.lump("seat cushion", cushion.with(&boxed(c(2.21, 0.0, 0.765), [0.66, 0.045, 0.20], 0.02)), Finish::Leather, 20.0, "seat");
    b.lump("seat back", back, Finish::Leather, 18.0, "seat");
    b.rides("floor mat", Mesh::grid(60, 66, |s, t| {
        let (x, y) = (1.375 + 1.34 * s, -0.82 + 1.64 * t);
        c(x, y, 0.646 + (0.150 - 0.06 * ease(1.5, 2.5, x)) * ease(0.245, 0.135, y.abs()) + 0.135 * ease(1.55, 1.365, x))
    }), Finish::Carpet, 14.0, "cab floor");
    let dash = Curve::new(&[[1.560, 1.200], [1.600, 1.212], [1.700, 1.215], [1.765, 1.200], [1.782, 1.180], [1.776, 1.160], [1.762, 1.150], [1.758, 1.010], [1.768, 0.995], [1.760, 0.965], [1.700, 0.945], [1.62, 0.940]]);
    b.sheet("dash", Mesh::grid(44, 100, |s, t| {
        let [x, z] = dash.at(dash.len() * s);
        c(x, -0.815 + 1.63 * t, z)
    }), Finish::Black, 1.0, 21.0, &mild);
    let on = |y: f32, z: f32, d: f32| c(1.759 + d, y, z);
    b.rides("dash panel", Mesh::grid(10, 90, |s, t| on(-0.15 + 0.80 * t, 1.018 + 0.122 * s, 0.003)), Finish::Steel, 1.2, "dash");
    let (mut bright, mut dials) = (Mesh::default(), Mesh::default());
    for (y, z, r) in [(0.47f32, 1.080f32, 0.050f32), (0.29, 1.080, 0.050), (0.38, 1.108, 0.024), (0.38, 1.052, 0.024), (0.575, 1.108, 0.022), (0.575, 1.052, 0.022)] {
        let k = on(y, z, 0.004);
        bright.add(&turned(k, -Vec3::Z, &[[0.0, r], [0.009, r], [0.011, r * 0.95], [0.009, r * 0.88]], 40)).add(&rod(k - Vec3::Z * 0.006, k - Vec3::Z * 0.006 + Vec3::new(-0.6, 0.62, 0.0) * r * 0.8, 0.0008));
        dials.add(&turned(k, -Vec3::Z, &[[0.004, r * 0.9], [0.004, 0.0]], 40));
    }
    for i in 0..5 {
        bright.add(&turned(on(0.14 - 0.055 * i as f32, 1.050, 0.0), -Vec3::Z, &[[0.0, 0.009], [0.018, 0.008], [0.020, 0.0]], 18));
    }
    bright.add(&boxed(on(0.03, 1.105, 0.005), [0.090, 0.022, 0.004], 0.003));
    b.rides("dash bright work", bright, Finish::Chrome, 1.5, "dash");
    b.rides("dials", dials, Finish::Dial, 1.5, "dash");
    steering(b, c(1.950, 0.38, 1.215), Vec3::new(0.0, 0.45, -0.89).normalize(), c(1.355, 0.38, 0.915), c(0.73, 0.345, 0.670));
    b.rides("mirror", boxed(c(1.99, 0.0, 1.655), [0.120, 0.028, 0.008], 0.007).with(&rod(c(1.98, 0.0, 1.665), c(1.97, 0.0, 1.735), 0.005)), Finish::Chrome, 0.4, "roof");
    b.rides("headlining", Mesh::grid(40, 50, |s, t| {
        let (x, y) = (2.02 + 0.60 * s, -0.66 + 1.32 * t);
        c(x, y, 1.775 - 0.036 * (y / 0.62).powi(2) - 0.02 * ((x - 2.32) / 0.3).powi(2))
    }), Finish::Lining, 2.5, "roof");
    b.stage = 6;
    b.sheet("door casing ~", Mesh::grid(50, 44, |s, t| {
        let (x, z) = (1.62 + 0.93 * s, 0.655 + 0.560 * t);
        let rest = 0.050 * ease(0.60, 0.64, t) * ease(0.76, 0.71, t) * ease(0.10, 0.2, s) * ease(0.95, 0.85, s);
        c(x, 0.868 - 0.012 * ease(0.8, 1.0, t) - rest, z)
    }), Finish::Leather, 1.0, 9.0, &mild);
    b.weld("door casing ~", "door ~", 0.17, 0.10, 3.0);
}

fn joints(b: &mut Bench) {
    for (x, y, reach, kn) in [
        ("front crossmember", "frame rail ~", 0.08, 16.0), ("engine crossmember", "frame rail ~", 0.08, 18.0), ("gearbox crossmember", "frame rail ~", 0.09, 14.0), ("axle crossmember", "frame rail ~", 0.09, 16.0), ("tail crossmember", "frame rail ~", 0.08, 14.0),
        ("cab floor", "rocker ~", 0.07, 9.0), ("cab floor", "bulkhead", 0.05, 8.0), ("cab floor", "cab back", 0.10, 7.0), ("cab cross sill 1", "cab floor", 0.02, 7.0), ("cab cross sill 2", "cab floor", 0.02, 7.0), ("cab cross sill 3", "cab floor", 0.02, 7.0),
        ("cab cross sill 1", "rocker ~", 0.09, 9.0), ("cab cross sill 2", "rocker ~", 0.09, 9.0), ("cab cross sill 3", "rocker ~", 0.09, 9.0),
        ("cowl box", "bulkhead", 0.07, 8.0), ("cowl box", "scuttle panel", 0.07, 7.0), ("hinge post ~", "rocker ~", 0.07, 11.0), ("hinge post ~", "bulkhead", 0.13, 9.0), ("hinge post ~", "cowl box", 0.08, 10.0),
        ("lock post ~", "rocker ~", 0.07, 11.0), ("lock post ~", "cab side ~", 0.09, 8.0), ("lock post ~", "roof", 0.05, 7.0), ("lock post ~", "roof rail ~", 0.07, 9.0), ("lock post ~", "cab back", 0.09, 7.0),
        ("screen pillar ~", "hinge post ~", 0.08, 10.0), ("screen pillar ~", "cowl box", 0.09, 9.0), ("screen pillar ~", "roof", 0.05, 7.0), ("screen pillar ~", "roof rail ~", 0.06, 9.0), ("screen pillar ~", "screen header", 0.07, 8.0),
        ("roof rail ~", "roof", 0.05, 7.0), ("roof rail ~", "screen header", 0.07, 7.0), ("roof rail ~", "rear header", 0.07, 7.0), ("screen header", "roof", 0.05, 6.0), ("rear header", "roof", 0.05, 6.0),
        ("cab side ~", "rocker ~", 0.07, 8.0), ("cab side ~", "cab back", 0.035, 7.0), ("roof", "cab back", 0.045, 7.0), ("roof", "cab side ~", 0.06, 7.0), ("roof", "scuttle panel", 0.05, 6.0),
        ("inner wing ~", "radiator support", 0.09, 8.0), ("hood frame", "hood", 0.035, 4.0), ("door frame ~", "door ~", 0.05, 6.0),
        ("bed floor", "bed inner side ~", 0.03, 7.0), ("bed floor", "bed front", 0.03, 8.0), ("bed inner side ~", "bed front", 0.03, 7.0), ("bed inner side ~", "bedside ~", 0.035, 7.0), ("bed tub ~", "bed floor", 0.08, 7.0), ("bed tub ~", "bedside ~", 0.05, 7.0), ("bedside ~", "bed front", 0.09, 7.0),
        ("bed sill 1", "bed floor", 0.03, 8.0), ("bed sill 2", "bed floor", 0.03, 8.0), ("bed sill 3", "bed floor", 0.03, 8.0), ("bed sill 4", "bed floor", 0.03, 8.0), ("bed sill 5", "bed floor", 0.03, 8.0), ("roll pan", "bedside ~", 0.05, 6.0), ("roll pan", "bed sill 5", 0.09, 6.0),
    ] {
        b.weld(x, y, reach, 0.045, kn);
    }
    for (x, y, reach) in [("windscreen", "roof", 0.05), ("windscreen", "scuttle panel", 0.05), ("rear window", "roof", 0.05), ("door glass ~", "door frame ~", 0.03), ("vent glass ~", "door frame ~", 0.03)] {
        b.weld(x, y, reach, 0.05, 2.0);
    }
    for (x, y, reach, pitch, kn) in [("front wing ~", "inner wing ~", 0.06, 0.15, 8.0), ("front wing ~", "scuttle panel", 0.05, 0.12, 7.0), ("grille", "lamp bezel ~", 0.05, 0.10, 2.5), ("lamp bezel ~", "front wing ~", 0.05, 0.10, 3.0), ("front valance", "front wing ~", 0.06, 0.08, 5.0), ("grille", "front valance", 0.06, 0.15, 2.5)] {
        b.weld(x, y, reach, pitch, kn);
    }
    b.bolt("front wing ~", "hinge post ~", c(1.50, 0.945, 0.70), 9.0);
    b.bolt("front wing ~", "hinge post ~", c(1.50, 0.945, 1.05), 9.0);
    for (y, z) in [(0.76, 1.08), (0.76, 0.75)] {
        b.bolt("radiator support", "front wing ~", c(0.40, y, z), 9.0);
    }
    b.bolt("radiator support", "frame rail ~", c(0.40, 0.42, 0.635), 14.0);
    b.bolt("radiator support", "grille", c(0.30, 0.45, 1.05), 4.0);
    b.bolt("radiator support", "grille", c(0.30, 0.45, 0.78), 4.0);
    for z in [0.565, 0.600] {
        b.bolt("front bumper bracket ~", "frame rail ~", c(0.21, 0.405, z), 26.0);
        b.bolt("rear bumper bracket ~", "frame rail ~", c(4.73, 0.450, z + 0.070), 26.0);
    }
    for z in [0.53, 0.59] {
        b.bolt("front bumper bracket ~", "front bumper", c(0.020, 0.405, z), 20.0);
        b.bolt("rear bumper bracket ~", "rear bumper", c(4.970, 0.450, z + 0.025), 20.0);
    }
    // the hood swings on two sprung hinges by the bulkhead and latches at the lip
    for x in [1.24, 1.31] {
        b.bolt("hood frame", "cowl box", c(x, 0.70, 1.160), 10.0);
    }
    b.bolt_once("hood frame", "radiator support", c(0.30, 0.0, 1.10), 6.5);
    for z in [0.74, 1.08] {
        b.bolt("door ~", "hinge post ~", c(1.553, 0.935, z), 20.0);
    }
    b.bolt("door ~", "lock post ~", c(2.590, 0.935, 1.00), 11.0);
    // cab and bed each on their own mounts
    for x in [1.62, 2.14, 2.68] {
        b.bolt("cab floor", "frame rail ~", c(x, 0.45, 0.62), 30.0);
    }
    for (i, x) in [2.90, 3.30, 3.83, 4.34, 4.74].into_iter().enumerate() {
        b.bolt(&format!("bed sill {}", i + 1), "frame rail ~", c(x, 0.45, 0.72), 16.0);
    }
    b.bolt("tailgate", "bedside ~", c(4.82, 0.785, 0.80), 12.0);
    b.bolt("tailgate", "bedside ~", c(4.82, 0.785, 1.17), 6.0);
    // engine, axles, and what hangs below
    b.bolt("engine block", "engine crossmember", c(1.00, 0.20, 0.60), 20.0);
    b.bolt_once("transfer case", "gearbox crossmember", c(1.86, 0.0, 0.53), 16.0);
    for (n, x, z) in [("front leaf spring ~", 0.27, 0.530), ("front leaf spring ~", 1.42, 0.520), ("rear leaf spring ~", 3.18, 0.560), ("rear leaf spring ~", 4.48, 0.560)] {
        b.bolt(n, "frame rail ~", c(x, 0.42, z), 34.0);
    }
    for x in [0.56, 0.68] {
        b.bolt_once("steering box", "frame rail left", c(x, 0.385, 0.620), 14.0);
    }
    b.bolt("radiator", "radiator support", c(0.41, 0.37, 0.98), 6.0);
    b.bolt("radiator", "radiator support", c(0.41, 0.37, 0.70), 6.0);
    b.bolt_once("battery", "inner wing right", c(0.52, -0.66, 0.89), 4.0);
    b.bolt_once("battery", "inner wing right", c(0.64, -0.66, 0.89), 4.0);
    b.bolt_once("brake booster", "bulkhead", c(1.345, 0.40, 1.00), 9.0);
    b.bolt_once("brake booster", "bulkhead", c(1.345, 0.52, 1.00), 9.0);
    b.bolt_once("heater box", "bulkhead", c(1.345, -0.38, 1.00), 6.0);
    b.bolt_once("heater box", "bulkhead", c(1.345, -0.62, 0.95), 6.0);
    for x in [2.90, 3.27] {
        b.bolt_once("fuel tank", "frame rail right", c(x, -0.50, 0.60), 12.0);
    }
    b.bolt_once("silencer", "frame rail left", c(2.45, 0.40, 0.52), 3.0);
    b.bolt_once("exhaust pipe", "frame rail left", c(4.2, 0.42, 0.61), 2.0);
    b.bolt("spare wheel", "tail crossmember", c(4.66, 0.14, 0.60), 6.0);
    for (x, y) in [(2.05, 0.30), (2.05, 0.62), (2.38, 0.30), (2.38, 0.62)] {
        b.bolt("seat cushion", "cab floor", c(x, y, 0.68), 9.0);
    }
    b.weld("dash", "cowl box", 0.12, 0.16, 7.0);
    b.bolt("dash", "hinge post ~", c(1.56, 0.815, 1.10), 9.0);
    b.bolt_once("steering column", "dash", c(1.74, 0.38, 1.08), 8.0);
    b.bolt_once("steering column", "bulkhead", c(1.352, 0.38, 0.915), 6.0);
}

fn make() -> (Vec<Piece>, Vec<Fix>) {
    let mut b = Bench::default();
    shell(&mut b);
    works(&mut b);
    inside(&mut b);
    panels(&mut b);
    face(&mut b);
    joints(&mut b);
    b.done()
}
