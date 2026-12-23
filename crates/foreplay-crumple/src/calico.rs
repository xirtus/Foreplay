// SPDX-License-Identifier: MPL-2.0
//! Calico: a small bus of the early sixties, all of it under one round roof. Its two-piece screen
//! stands over a nose with a crease like a neckline, the driver sits on top of the front wheels,
//! skylights run along the edge of the roof, and an air-cooled flat four hums behind the last bench.

use crate::kit::{Bench, Car, Finish, Piece, Trim, Tyre, at, blob, boxed, bullet, ellipse, laminated, metal, rod, toughened, turned};
use crate::rig::Fix;
use crate::shape::{Curve, Mesh, ease, path, polygon};
use crate::vehicle::Matter;
use crate::works::{Hull, bead, beam, bench_seat, blade, glide, rim_of, smooth_max, steel_wheel, steering};
use bevy_math::{Quat, Vec2, Vec3};
use std::f32::consts::{PI, TAU};

pub const CAR: Car = Car {
    name: "calico",
    trim: Trim { paint: [0.045, 0.235, 0.215], second: [0.80, 0.755, 0.62], metal: 0.0, seats: [0.52, 0.44, 0.31], carpet: [0.045, 0.045, 0.042] },
    make,
};

/// Axles, behind the face of the front bumper.
const AXLE: f32 = 1.030;
const REAR: f32 = 3.430;
const TRACK: f32 = 1.375;
const REAR_TRACK: f32 = 1.360;
const TYRE: Tyre = Tyre { r: 0.337, wide: 0.170, bead: 0.1905, hub: 0.326, blocks: false };

/// `x` behind the face of the bumper, `y` left of the middle, `z` above the road.
fn c(x: f32, y: f32, z: f32) -> Vec3 {
    at(x - AXLE, y, z)
}

/// The same place read back: x, distance from the middle, z.
fn r(p: Vec3) -> Vec3 {
    Vec3::new(AXLE - p.z, p.x.abs(), p.y)
}

/// The nose from the side, and how it bows back toward its corners.
fn nose(y: f32, z: f32) -> f32 {
    glide(&[[0.30, 0.150], [0.45, 0.112], [0.62, 0.096], [0.82, 0.095], [1.05, 0.115], [1.25, 0.152], [1.40, 0.197], [1.58, 0.278], [1.76, 0.372], [1.86, 0.440], [2.00, 0.55]], z) + 0.150 * (y / 0.86).abs().powf(2.3)
}

fn tail(y: f32, z: f32) -> f32 {
    glide(&[[0.30, 4.165], [0.55, 4.185], [0.95, 4.186], [1.25, 4.172], [1.50, 4.140], [1.75, 4.092], [2.00, 4.020]], z) - 0.045 * (y / 0.86).powi(2)
}

fn flank(x: f32, z: f32) -> f32 {
    glide(&[[0.30, 0.805], [0.42, 0.836], [0.60, 0.857], [0.85, 0.866], [1.10, 0.865], [1.27, 0.858], [1.45, 0.838], [1.70, 0.800], [1.90, 0.765]], z) - 0.012 * ease(1.3, 0.3, x) - 0.010 * ease(3.2, 4.1, x)
}

fn crown(x: f32, y: f32) -> f32 {
    glide(&[[0.20, 1.835], [0.45, 1.868], [0.80, 1.910], [1.30, 1.936], [2.20, 1.940], [3.20, 1.934], [3.80, 1.908], [4.20, 1.860]], x) - 0.095 * (y.abs() / 0.80).powf(2.3)
}

fn body(p: Vec3) -> f32 {
    let q = r(p);
    let (f, t) = (nose(q.y, q.z) - q.x, q.x - tail(q.y, q.z));
    let round = smooth_max(f.max(t), q.y - flank(q.x, q.z), if f > t { 0.34 } else { 0.24 });
    smooth_max(round, q.z - crown(q.x, q.y), 0.20).max(0.30 - q.z)
}

const HULL: Hull = Hull { skin: body, nose: 0.095 - AXLE, tail: 4.186 - AXLE, wide: 0.866, low: 0.36, high: 1.94 };

/// On the skin beside `x`, `out` proud of it.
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

/// The crease: down the nose to a point, and level along the sides.
fn vee(y: f32) -> f32 {
    glide(&[[0.0, 0.468], [0.030, 0.512], [0.090, 0.632], [0.170, 0.765], [0.280, 0.905], [0.420, 1.035], [0.580, 1.140], [0.720, 1.205], [0.820, 1.240], [0.870, 1.256]], y)
}

fn belt(x: f32) -> f32 {
    1.256 + 0.014 * ease(0.45, 1.30, x)
}

/// Above the crease, negative; the pale half of the paint.
fn pale(p: Vec3) -> f32 {
    let q = r(p);
    let front = vee(q.y);
    let k = ease(0.42, 0.56, q.x);
    front + (belt(q.x) - front) * k - q.z
}

/// Half a shut line.
const GAP: f32 = 0.0024;
const BLOCK: f32 = 1.530;
/// Where the roof is seamed on under its gutter.
const GUTTER: f32 = 1.752;
/// Windows along the side, and the sill and head of them all.
const SIDE: [[f32; 2]; 4] = [[1.570, 2.040], [2.150, 2.620], [2.750, 3.220], [3.330, 3.790]];
const SILL: f32 = 1.348;
const HEAD: f32 = 1.700;
const SKY: [[f32; 2]; 4] = [[1.520, 1.960], [2.080, 2.520], [2.640, 3.080], [3.200, 3.640]];

/// A window or lid, square with round corners, on two axes.
fn square(a: f32, b: f32, lo: f32, lo2: f32, hi: f32, hi2: f32, round: f32) -> f32 {
    crate::shape::rounded(Vec2::new(a - 0.5 * (lo + hi), b - 0.5 * (lo2 + hi2)), Vec2::new(0.5 * (hi - lo), 0.5 * (hi2 - lo2)), round)
}

fn poly(q: Vec2, v: &[[f32; 2]], round: f32) -> f32 {
    let mut k = [Vec2::ZERO; 24];
    for (a, b) in k.iter_mut().zip(v) {
        *a = Vec2::from(*b);
    }
    polygon(q, &k[..v.len()], round)
}

fn screen(p: Vec3) -> f32 {
    let q = r(p);
    if q.x > 0.72 || q.z < 1.2 { return 1.0; }
    poly(Vec2::new(q.y, q.z), &[[0.078, 1.448], [0.640, 1.440], [0.596, 1.704], [0.078, 1.716]], 0.046)
}

fn side_window(i: usize, p: Vec3) -> f32 {
    let q = r(p);
    square(q.x, q.z, SIDE[i][0], SILL, SIDE[i][1], HEAD, 0.055).max(0.6 - q.y)
}

fn skylight(i: usize, p: Vec3) -> f32 {
    let q = r(p);
    square(q.x, q.z, SKY[i][0], 1.798, SKY[i][1], 1.884, 0.036).max(0.35 - q.y).max(1.76 - q.z)
}

fn door_window(p: Vec3) -> f32 {
    let q = r(p);
    if q.y < 0.55 || q.z < 1.2 { return 1.0; }
    poly(Vec2::new(q.x, q.z), &[[0.640, 1.388], [1.270, 1.388], [1.270, 1.660], [0.752, 1.660]], 0.040)
}

/// The line the nose panel and the doors share.
fn edge(z: f32) -> f32 {
    0.497 + 0.158 * ((z - 1.290) / 0.445).max(0.0)
}

fn door(p: Vec3) -> f32 {
    let q = r(p);
    if q.y < 0.50 { return 1.0; }
    poly(Vec2::new(q.x, q.z), &[[0.527, 0.462], [0.592, 0.462], [0.616, 0.610], [0.680, 0.730], [0.780, 0.816], [0.860, 0.838], [1.345, 0.838], [1.345, 1.714], [0.680, 1.714], [0.527, 1.290]], 0.030)
}

fn front_arch(p: Vec3) -> f32 {
    let q = r(p);
    if q.y < 0.40 { return 1.0; }
    (((q.x - AXLE).abs() / 0.425).powf(2.4) + ((q.z - 0.30).max(0.0) / 0.440).powf(2.4) - 1.0) * 0.18
}

fn rear_arch(p: Vec3) -> f32 {
    let q = r(p);
    if q.y < 0.40 { return 1.0; }
    (((q.x - REAR).abs() / 0.415).powf(2.7) + ((q.z - 0.30).max(0.0) / 0.365).powf(2.7) - 1.0) * 0.15
}

fn hatch(p: Vec3) -> f32 {
    let q = r(p);
    if q.x < 3.9 { return 1.0; }
    square(q.y, q.z, -0.605, 1.010, 0.605, 1.728, 0.085)
}

fn hatch_window(p: Vec3) -> f32 {
    let q = r(p);
    if q.x < 3.9 { return 1.0; }
    square(q.y, q.z, -0.470, 1.365, 0.470, 1.668, 0.075)
}

fn engine_lid(p: Vec3) -> f32 {
    let q = r(p);
    if q.x < 3.9 { return 1.0; }
    square(q.y, q.z, -0.500, 0.500, 0.500, 0.930, 0.080)
}

fn lamp_hole(p: Vec3) -> f32 {
    let q = r(p);
    if q.x > 0.5 { 1.0 } else { Vec2::new(q.y - LAMP[0], q.z - LAMP[1]).length() - 0.094 }
}

/// Middle of the headlamp: y, z.
const LAMP: [f32; 2] = [0.598, 0.842];

/// Where the press stands the metal off its plain curve.
fn press(p: Vec3) -> f32 {
    let q = r(p);
    let crease = 0.0065 * (-(pale(p) / 0.013).powi(2)).exp();
    // the roof has a peak over the screen
    let peak = 0.034 * ease(1.778, 1.800, q.z) * ease(1.915, 1.835, q.z) * ease(0.98, 0.52, q.x);
    // a lip round the wheels, and the sill's step
    let lip = 0.007 * ease(0.040, 0.008, front_arch(p).min(rear_arch(p)).abs() * 1.0);
    crease + peak + lip - 0.005 * ease(0.455, 0.440, q.z) * ease(0.50, 0.60, q.x)
}

fn mild() -> Matter { metal(1.9e8, 3.2e8, 0.75) }
fn hot() -> Matter { metal(2.5e8, 4.0e8, 0.55) }

/// The painted skin, its pale half laid over it, and all the glass.
fn panels(b: &mut Bench) {
    let mild = mild();
    let fold = |m: Mesh, q: f32, d: f32| m.hem(q, d, |p| p.x.abs() > 1e-4);
    let skin = HULL.half(0.012, press);
    let (top, walls) = skin.cut(|p| GUTTER - p.y);
    let cream = |b: &mut Bench, n: &str, m: &Mesh, on: &str, both: bool| {
        let m = m.keep(|p| pale(p) + 0.004).offset(0.0012);
        b.rides(&format!("{n} two-tone"), if both { m.both() } else { m }, Finish::Second, 0.3, on);
    };
    // a pane, the rubber round it, and the bright line let into the rubber
    let glaze = |b: &mut Bench, n: &str, m: Mesh, on: &str, mm: f32, kg: f32, of: &Matter, bright: bool| {
        let rim = rim_of(&m, 260);
        b.sheet(n, m.offset(-0.004), if mm > 5.5 { Finish::Glass } else { Finish::Pane }, mm, kg, of);
        b.rides(&format!("{n} seal"), bead(&rim, 0.0085, 0.0085, true), Finish::Rubber, 0.3, on);
        if bright {
            let up: Vec<Vec3> = rim.iter().map(|p| *p + HULL.out(*p) * 0.0065).collect();
            b.rides(&format!("{n} bright line"), bead(&up, 0.0036, 0.0036, true), Finish::Chrome, 0.1, on);
        }
    };

    b.stage = 4;
    // the roof, let through by eight skylights
    let lights = |p: Vec3| (0..4).map(|i| skylight(i, p)).fold(1.0, f32::min);
    let cap = top.drop(lights);
    b.sheet("roof", fold(cap.clone(), 0.002, 0.010).both(), Finish::Second, 0.9, 27.0, &mild);
    b.rides("headlining", cap.offset(-0.036).both(), Finish::Lining, 4.0, "roof");
    let drip: Vec<Vec3> = (0..=190).map(|i| on_side(0.62 + 3.42 * i as f32 / 190.0, GUTTER, 0.002)).collect();
    b.rides("gutter ~", Mesh::sweep(&drip, &[[-0.004, -0.007], [0.010, -0.006], [0.014, 0.003], [0.012, 0.006], [0.008, 0.000], [-0.004, -0.001]].map(Vec2::from), true, false, |_| Vec3::Y, bullet).flipped(), Finish::Second, 1.0, "roof");
    for i in 0..4 {
        glaze(b, &format!("skylight {} ~", i + 1), top.keep(|p| skylight(i, p)), "roof", 4.0, 0.9, &toughened(), false);
    }

    b.stage = 7;
    let ahead = |p: Vec3| r(p).x - edge(p.y);
    let front = walls.keep(|p| ahead(p) + GAP).drop(|p| screen(p)).drop(lamp_hole);
    b.sheet("front panel", fold(front.clone(), 0.002, 0.012).both(), Finish::Paint, 1.0, 17.5, &mild);
    cream(b, "front panel", &front, "front panel", true);
    glaze(b, "windscreen ~", walls.keep(screen), "front panel", 6.0, 4.4, &laminated(), true);

    // doors, and the piece of the side under them round the wheel
    b.stage = 6;
    let behind = walls.keep(|p| GAP - ahead(p));
    let leaf = behind.keep(|p| door(p) + GAP).drop(door_window);
    b.sheet("front door ~", fold(leaf.clone(), 0.002, 0.020), Finish::Paint, 0.9, 13.5, &mild);
    cream(b, "front door ~", &leaf, "front door ~", false);
    let light = walls.keep(door_window);
    let post = |x: f32, w: f32| move |p: Vec3| (r(p).x - x - 0.30 * (p.y - 1.40) * f32::from(u8::from(x < 0.9))).abs() - w;
    glaze(b, "vent glass ~", light.keep(|p| r(p).x - 0.800 - 0.30 * (p.y - 1.40)), "front door ~", 4.0, 0.9, &toughened(), false);
    glaze(b, "front door glass ~", light.keep(|p| 0.812 + 0.30 * (p.y - 1.40) - r(p).x), "front door ~", 4.0, 2.8, &toughened(), true);
    let bars = light.keep(post(0.806, 0.0085)).with(&light.keep(post(1.045, 0.0070)));
    b.rides("window bars ~", bars.offset(0.003).hem(0.0015, 0.006, |_| true), Finish::Chrome, 0.5, "front door ~");
    b.stage = 4;
    let foot = behind.drop(|p| door(p) - GAP).keep(|p| r(p).x - 1.3740).keep(|p| p.y - 1.0).drop(front_arch);
    b.sheet("arch panel ~", fold(foot, 0.002, 0.014), Finish::Paint, 0.9, 3.2, &mild);

    // the long side: whole on the left, with two doors on the right
    let long = walls.keep(|p| (1.3785 - r(p).x).max(r(p).x - 4.030)).drop(front_arch).drop(rear_arch).drop(|p| (0..4).map(|i| side_window(i, p)).fold(1.0, f32::min));
    b.sheet("side panel left", fold(long.clone(), 0.002, 0.014), Finish::Paint, 0.9, 27.0, &mild);
    cream(b, "side panel left", &long, "side panel left", false);
    let opening = |p: Vec3| square(r(p).x, p.y, 1.505, 0.440, 2.675, 1.732, 0.040).max(0.5 - r(p).y);
    let rest = long.drop(|p| opening(p) - GAP).mirrored();
    b.sheet("side panel right", fold(rest.clone(), 0.002, 0.014), Finish::Paint, 0.9, 13.0, &mild);
    cream(b, "side panel right", &rest, "side panel right", false);
    let leaves = long.keep(|p| opening(p) + GAP);
    b.stage = 6;
    for (n, s) in [("side door front", 1.0f32), ("side door rear", -1.0)] {
        let m = leaves.keep(|p| (r(p).x - 2.095) * s + GAP).mirrored();
        b.sheet(n, fold(m.clone(), 0.002, 0.018), Finish::Paint, 0.9, 10.5, &mild);
        cream(b, n, &m, n, false);
    }
    for i in 0..4 {
        let m = walls.keep(|p| side_window(i, p));
        let right = ["side door front", "side door rear", "side panel right", "side panel right"][i];
        glaze(b, &format!("side glass {} left", i + 1), m.clone(), "side panel left", 4.0, 2.0, &toughened(), true);
        glaze(b, &format!("side glass {} right", i + 1), m.mirrored(), right, 4.0, 2.0, &toughened(), true);
    }

    // the tail, its hatch and the lid over the engine
    b.stage = 5;
    let back = walls.keep(|p| 4.030 - r(p).x).keep(|p| 0.43 - p.y);
    let end = back.drop(|p| hatch(p) - GAP).drop(|p| engine_lid(p) - GAP);
    b.sheet("tail panel", fold(end.clone(), 0.002, 0.012).both(), Finish::Paint, 0.9, 11.0, &mild);
    cream(b, "tail panel", &end, "tail panel", true);
    b.stage = 9;
    let gate = back.keep(|p| hatch(p) + GAP).drop(hatch_window);
    b.sheet("tailgate", fold(gate.clone(), 0.002, 0.018).both(), Finish::Paint, 0.9, 9.5, &mild);
    cream(b, "tailgate", &gate, "tailgate", true);
    glaze(b, "rear window", back.keep(hatch_window).both(), "tailgate", 4.0, 3.2, &toughened(), true);
    let lid = back.keep(|p| engine_lid(p) + GAP);
    b.sheet("engine lid", fold(lid, 0.002, 0.016).both(), Finish::Paint, 0.9, 5.5, &mild);

    trim(b);
}

/// Mouldings, lamps, handles, bumpers.
fn trim(b: &mut Bench) {
    // a bright moulding sits in the crease all the way round
    let bright = |l: &[Vec3]| bead(l, 0.0050, 0.0070, false);
    let mut l = vec![];
    for i in 0..=70 {
        let y = 0.70 * i as f32 / 70.0;
        l.push(on_nose(y, vee(y) + 0.004, 0.0075));
    }
    let from = r(l[70]).x + 0.012;
    let mut y = 0.71;
    for i in 0..=24 {
        let x = from + (edge(1.2) - 0.006 - from) * i as f32 / 24.0;
        let mut p = l[70];
        for _ in 0..6 {
            let q = ease(0.42, 0.56, x);
            p = on_side(x, vee(y) + (belt(x) - vee(y)) * q + 0.004, 0.0075);
            y = p.x;
        }
        l.push(p);
    }
    b.stage = 8;
    b.rides("nose moulding", bright(&l).both(), Finish::Chrome, 0.6, "front panel");
    let run = |a: f32, z: f32| { let n = ((z - a) / 0.03) as usize; (0..=n).map(|i| { let x = a + (z - a) * i as f32 / n as f32; on_side(x, belt(x) + 0.004, 0.0075) }).collect::<Vec<_>>() };
    b.rides("door moulding ~", bright(&run(0.504, 1.360)), Finish::Chrome, 0.3, "front door ~");
    b.rides("side moulding left", bright(&run(1.386, 4.020)), Finish::Chrome, 0.7, "side panel left");
    b.rides("side moulding right", bright(&run(1.386, 1.498)).with(&bright(&run(2.684, 4.020))).mirrored(), Finish::Chrome, 0.4, "side panel right");
    b.rides("side door front moulding", bright(&run(1.512, 2.090)).mirrored(), Finish::Chrome, 0.2, "side door front");
    b.rides("side door rear moulding", bright(&run(2.100, 2.670)).mirrored(), Finish::Chrome, 0.2, "side door rear");

    // round badge of plain weave
    let m = on_nose(0.0, 1.075, 0.0);
    let q = Quat::from_rotation_arc(Vec3::Z, HULL.out(m));
    let mut badge = Mesh::sweep(&(0..72).map(|i| { let a = i as f32 / 72.0 * TAU; Vec3::new(0.150 * a.cos(), 0.150 * a.sin(), 0.010) }).collect::<Vec<_>>(), &ellipse(0.0075, 0.010, 12), true, true, |_| Vec3::Z, |_| 1.0);
    for i in 0..4 {
        for turn in [false, true] {
            let y = -0.084 + 0.056 * i as f32;
            let half = (0.146f32.powi(2) - y * y).sqrt();
            let l: Vec<Vec3> = (0..=44).map(|k| {
                let x = half * (k as f32 / 22.0 - 1.0);
                // over one, under the next
                let s = (x / 0.112 * TAU * 0.5 + 0.5 * PI * 0.0 + i as f32 * PI + if turn { PI } else { 0.0 }).cos() * 0.0045;
                if turn { Vec3::new(y, x, 0.012 + s) } else { Vec3::new(x, y, 0.012 + s) }
            }).collect();
            badge.add(&Mesh::sweep(&l, &ellipse(0.0115, 0.0040, 12), true, false, |_| Vec3::Z, |_| 1.0));
        }
    }
    b.rides("badge", badge.turned(q).moved(m + HULL.out(m) * 0.002), Finish::Chrome, 0.9, "front panel");

    // lamps
    let m = on_nose(LAMP[0], LAMP[1], 0.0);
    let face = (HULL.out(m) * 0.55 + Vec3::Z * 0.60 + Vec3::Y * 0.02).normalize();
    let m = m + face * 0.006;
    b.rides("headlamp ring ~", turned(m, face, &[[-0.045, 0.094], [-0.004, 0.106], [0.010, 0.109], [0.020, 0.105], [0.026, 0.096], [0.024, 0.090], [0.016, 0.088]], 72), Finish::Chrome, 0.6, "front panel");
    let lens = |bulge: f32, flute: f32| Mesh::grid(26, 90, move |s, t| {
        let (y, x) = (t * TAU).sin_cos();
        Vec3::new(0.090 * s * x, 0.090 * s * y, bulge * (1.0 - s * s) + flute * ((0.090 * s * x * 420.0).sin() * 0.5 + 0.5) * ease(1.0, 0.9, s))
    }).turned(Quat::from_rotation_arc(Vec3::Z, face)).moved(m + face * 0.018);
    b.rides("headlamp ~", lens(0.026, 0.0012), Finish::LampGlass, 0.7, "front panel");
    b.rides("lamp reflector ~", lens(-0.062, 0.0), Finish::Mirror, 0.3, "front panel");
    b.rides("lamp bulb ~", blob(Vec3::new(0.012, 0.012, 0.016)).moved(m - face * 0.012), Finish::Chrome, 0.05, "front panel");
    let k = on_nose(0.690, 1.045, 0.0);
    let face = HULL.out(k);
    b.rides("turn signal rim ~", turned(k, face, &[[0.0, 0.046], [0.012, 0.045], [0.017, 0.041], [0.015, 0.037]], 48), Finish::Chrome, 0.1, "front panel");
    b.rides("turn signal ~", turned(k, face, &[[0.012, 0.0375], [0.020, 0.035], [0.028, 0.026], [0.032, 0.012], [0.0325, 0.0]], 40), Finish::Amber, 0.1, "front panel");
    let k = on_tail(0.745, 0.800, 0.0);
    let face = HULL.out(k);
    let turn = Quat::from_rotation_arc(Vec3::Z, face);
    let oval = |grow: f32, rise: f32, lo: f32, hi: f32| Mesh::grid(26, 60, move |s, t| {
        let (y, x) = (t * TAU).sin_cos();
        Vec3::new((0.046 + grow) * s * x, ((0.073 + grow) * s * y).clamp(lo, hi), rise * (1.0 - s.powi(4)))
    }).turned(turn).moved(k + face * 0.004);
    b.rides("tail lamp frame ~", oval(0.009, 0.010, -1.0, 1.0), Finish::Chrome, 0.2, "tail panel");
    b.rides("tail lamp ~", oval(0.0, 0.026, -1.0, 0.018), Finish::Red, 0.2, "tail panel");
    b.rides("tail turn signal ~", oval(0.0, 0.025, 0.020, 1.0), Finish::Amber, 0.1, "tail panel");
    let k = on_tail(0.0, 0.968, 0.0);
    b.rides("plate lamp", boxed(k + Vec3::new(0.0, 0.0, -0.022), [0.075, 0.020, 0.026], 0.018), Finish::Second, 0.4, "tail panel");
    let k = on_tail(0.0, 0.800, 0.0);
    b.rides("rear plate", boxed(k + Vec3::Z * -0.006, [0.152, 0.078, 0.001], 0.001), Finish::White, 0.2, "engine lid");
    // the turning handles of the two lids
    for (n, z, on) in [("tailgate handle", 1.120f32, "tailgate"), ("engine lid catch", 0.905, "engine lid")] {
        let k = on_tail(0.0, z - 0.02, 0.0);
        b.rides(n, turned(k, -Vec3::Z, &[[0.0, 0.021], [0.012, 0.018], [0.024, 0.012], [0.030, 0.0]], 32).with(&boxed(k - Vec3::Z * 0.028, [0.052, 0.009, 0.006], 0.0055)), Finish::Chrome, 0.3, on);
    }

    // handles: a bar on two feet, over a shallow cup
    let handle = |x: f32, z: f32, s: f32| {
        let h = |x: f32, o: f32| on_side(x, z, o);
        Mesh::sweep(&path(&[h(x, 0.002), h(x + 0.008 * s, 0.026), h(x + 0.040 * s, 0.034), h(x + 0.110 * s, 0.034), h(x + 0.138 * s, 0.022)], 0.004), &ellipse(0.0065, 0.0095, 14), true, false, |_| Vec3::Y, |_| 1.0)
            .with(&turned(h(x, 0.0), Vec3::X, &[[0.0, 0.021], [0.006, 0.020], [0.010, 0.013], [0.011, 0.0]], 28))
    };
    b.rides("door handle ~", handle(1.312, 1.130, -1.0), Finish::Chrome, 0.4, "front door ~");
    b.rides("side door handle", handle(2.060, 1.130, -1.0).mirrored(), Finish::Chrome, 0.4, "side door front");
    let hinge = |x: f32, z: f32| Mesh::sweep(&[on_side(x, z - 0.032, 0.007), on_side(x, z + 0.032, 0.007)], &ellipse(0.0080, 0.0080, 12), true, false, |_| Vec3::Z, |_| 1.0).with(&boxed(on_side(x - 0.018, z, 0.002), [0.003, 0.020, 0.018], 0.002));
    b.rides("door hinges ~", hinge(0.497, 0.560).with(&hinge(0.497, 1.130)), Finish::Paint, 0.6, "front panel");
    b.rides("side door hinges", hinge(1.503, 0.60).with(&hinge(1.503, 1.15)).with(&hinge(2.679, 0.60)).with(&hinge(2.679, 1.15)).mirrored(), Finish::Paint, 1.0, "side panel right");
    // cooling air for the engine goes in high on the tail quarters
    let mut fins = Mesh::default();
    for i in 0..9 {
        let z = 0.985 + 0.028 * i as f32;
        fins.add(&Mesh::grid(8, 34, |s, t| {
            let e = (1.0 - (t * 2.0 - 1.0).abs().powi(10)).max(0.0);
            on_side(3.840 + 0.170 * t, z + 0.019 * (1.0 - s), 0.0008 + 0.0085 * e * (s * PI * 0.62).sin())
        }));
    }
    b.rides("cooling louvres ~", fins, Finish::Paint, 0.4, "side panel ~");
    b.rides("cooling slots ~", (0..9).fold(Mesh::default(), |m, i| m.with(&Mesh::grid(2, 20, |s, t| on_side(3.848 + 0.154 * t, 0.9795 + 0.028 * i as f32 + 0.0055 * s, 0.0014)))), Finish::Black, 0.1, "side panel ~");
    b.rides("fuel flap", Mesh::grid(20, 20, |s, t| on_side(3.03 + 0.13 * s, 1.03 + 0.13 * t, 0.0022)).hem(0.0015, 0.003, |_| true).flipped().mirrored(), Finish::Paint, 0.3, "side panel right");

    // round mirrors on long bent arms
    b.stage = 9;
    let (foot, m) = (on_side(0.560, 1.300, 0.004), c(0.500, 1.030, 1.365));
    b.rides("door mirror ~", Mesh::tube(&path(&[foot, foot + Vec3::new(0.055, 0.004, 0.012), m + Vec3::new(-0.020, -0.075, 0.010), m + Vec3::new(0.0, 0.0, 0.014)], 0.008), 0.0055, 12).with(&turned(m + Vec3::Z * 0.028, -Vec3::Z, &[[0.0, 0.0], [0.002, 0.024], [0.010, 0.046], [0.022, 0.058], [0.028, 0.060], [0.029, 0.056]], 48)).with(&turned(foot - Vec3::X * 0.006, Vec3::X, &[[0.0, 0.016], [0.010, 0.014], [0.014, 0.0]], 24)), Finish::Chrome, 0.8, "front door ~");
    b.rides("mirror glass ~", turned(m + Vec3::Z * 0.0005, -Vec3::Z, &[[0.0, 0.057], [0.0004, 0.0]], 48), Finish::Mirror, 0.1, "front door ~");
    let mut w = Mesh::default();
    for s in [1.0f32, -1.0] {
        let on = |y: f32, z: f32, o: f32| { let p = on_nose(y, z, o); Vec3::new(p.x * s, p.y, p.z) };
        let a = on(0.345, 1.385, 0.008);
        let k = on(0.200, 1.560, 0.020);
        w.add(&turned(a - Vec3::Z * 0.01, Vec3::Z, &[[0.0, 0.014], [0.018, 0.013], [0.026, 0.0]], 20)).add(&Mesh::tube(&path(&[a + Vec3::Z * 0.012, a.lerp(k, 0.5) + Vec3::Z * 0.016, k], 0.01), 0.0038, 8));
        w.add(&Mesh::tube(&(0..=12).map(|i| { let t = i as f32 / 12.0; on(0.275 - 0.150 * t, 1.470 + 0.180 * t, 0.012) }).collect::<Vec<_>>(), 0.0045, 6));
    }
    b.rides("wipers", w, Finish::Steel, 0.8, "front panel");

    // bumpers: pale, with a bright band let into their middle
    let bar = metal(2.3e8, 3.8e8, 0.6);
    let plan = |v: &[[f32; 2]]| v.iter().map(|p| [p[0] - AXLE, p[1]]).collect::<Vec<_>>();
    let nose = plan(&[[0.002, 0.0], [0.006, 0.20], [0.022, 0.40], [0.058, 0.58], [0.128, 0.735], [0.235, 0.835], [0.370, 0.884], [0.520, 0.898]]);
    let prof = [[-0.030, 0.332], [-0.012, 0.330], [0.000, 0.346], [0.006, 0.372], [0.006, 0.400], [0.002, 0.428], [-0.010, 0.452], [-0.030, 0.470], [-0.055, 0.478]];
    b.sheet("front bumper", blade(&nose, &prof, 1.0).both().hem(0.002, 0.006, |_| true), Finish::Second, 1.8, 11.5, &bar);
    b.rides("front bumper band ~", blade(&nose, &[[0.005, 0.374], [0.013, 0.377], [0.015, 0.386], [0.013, 0.396], [0.005, 0.399]], 1.0).keep(|p| 0.21 - p.x).keep(|p| 0.55 - p.z), Finish::Chrome, 0.6, "front bumper");
    b.rides("front plate", boxed(c(-0.009, 0.0, 0.392), [0.170, 0.052, 0.001], 0.001), Finish::White, 0.2, "front bumper");
    let tail = plan(&[[4.279, 0.0], [4.274, 0.25], [4.258, 0.50], [4.222, 0.68], [4.150, 0.800], [4.060, 0.862], [3.960, 0.884]]);
    let prof = [[-0.030, 0.400], [-0.010, 0.398], [0.001, 0.414], [0.006, 0.438], [0.006, 0.462], [0.001, 0.488], [-0.012, 0.508], [-0.036, 0.520]];
    b.stage = 8;
    b.sheet("rear bumper", blade(&tail, &prof, -1.0).flipped().both().hem(0.002, 0.006, |_| true), Finish::Second, 1.8, 10.0, &bar);
    b.rides("rear bumper band ~", blade(&tail, &[[0.005, 0.440], [0.013, 0.443], [0.015, 0.451], [0.013, 0.460], [0.005, 0.463]], -1.0).flipped().keep(|p| 0.21 - p.x), Finish::Chrome, 0.6, "rear bumper");
}

/// A box post through points set just inside the skin.
fn post(k: &[[f32; 3]], w: f32, d: f32) -> Mesh {
    let l: Vec<Vec3> = k.iter().map(|p| c(p[0], p[1], p[2])).collect();
    Mesh::sweep(&path(&l, 0.025), &[[-w, -d], [w, -d], [w, d], [-w, d]].map(Vec2::from), true, false, |_| Vec3::Z, |_| 1.0)
}

/// How far out the inside of the wall is at a place.
fn wall(x: f32, z: f32, deep: f32) -> f32 {
    HULL.side(x - AXLE, z).x - deep
}

/// A ladder of rails under the floors, and the ribs that carry skin and roof.
fn shell(b: &mut Bench) {
    let (mild, hot) = (mild(), hot());
    b.stage = 0;
    // over the front axle, straight under the load floor, up again over the gearbox
    b.sheet("frame rail ~", beam(&[c(0.250, 0.400, 0.520), c(0.60, 0.400, 0.520), c(1.00, 0.400, 0.520), c(1.40, 0.400, 0.470), c(1.75, 0.400, 0.425), c(2.80, 0.400, 0.425), c(3.10, 0.400, 0.480), c(3.45, 0.400, 0.560), c(3.80, 0.420, 0.565), c(4.120, 0.420, 0.565)], 0.034, 0.048), Finish::Under, 2.0, 25.0, &hot);
    for (n, x, z, kg) in [("nose crossmember", 0.260, 0.520, 5.0), ("axle crossmember", 0.830, 0.540, 6.0), ("middle crossmember 1", 1.560, 0.445, 4.5), ("middle crossmember 2", 2.100, 0.425, 4.5), ("middle crossmember 3", 2.680, 0.425, 4.5), ("gearbox crossmember", 3.040, 0.470, 7.5), ("tail crossmember", 4.110, 0.565, 5.0)] {
        let wide = if (1.5..2.9).contains(&x) { 0.780 } else { 0.420 };
        b.sheet(n, beam(&[c(x, -wide, z), c(x, 0.0, z), c(x, wide, z)], 0.032, 0.034), Finish::Under, 1.6, kg, &hot);
    }
    b.sheet("rocker ~", beam(&[c(1.42, 0.778, 0.440), c(2.2, 0.782, 0.440), c(3.010, 0.778, 0.440)], 0.028, 0.052), Finish::Under, 1.3, 9.0, &hot);
    b.sheet("front bumper bracket ~", beam(&[c(0.030, 0.400, 0.400), c(0.130, 0.400, 0.430), c(0.270, 0.400, 0.490)], 0.006, 0.026), Finish::Under, 4.0, 1.8, &hot);
    b.sheet("rear bumper bracket ~", beam(&[c(4.040, 0.450, 0.530), c(4.150, 0.460, 0.485), c(4.250, 0.470, 0.460)], 0.006, 0.026), Finish::Under, 4.0, 1.6, &hot);
    b.stage = 3;
    // where the feet are, ahead of the wheels
    b.sheet("cab floor", Mesh::grid(34, 74, |s, t| {
        let y = -0.800 + 1.600 * t;
        let from = 0.165 + 0.150 * (y / 0.86).abs().powf(2.3) + 0.06 * ease(0.6, 0.8, y.abs());
        let x = from + (0.800 - from) * s;
        c(x, y, 0.578 + 0.110 * ease(from + 0.10, from, x) + 0.004 * ((x * 60.0).sin() * 3.0).clamp(-1.0, 1.0) * ease(0.3, 0.4, s))
    }), Finish::Under, 1.0, 9.5, &mild);
    // and the box the seats stand on, over them
    b.sheet("seat box", Mesh::grid(60, 74, |s, t| {
        let y = -0.800 + 1.600 * t;
        let k = Curve::new(&[[0.800, 0.575], [0.803, 0.70], [0.812, 0.800], [0.850, 0.822], [1.10, 0.824], [1.515, 0.824]]);
        let [x, z] = k.at(k.len() * s);
        c(x, y, z)
    }), Finish::Paint, 1.0, 12.5, &mild);
    for (n, x, y, half, top, kg) in [("front wheel tub ~", AXLE, 0.520f32, 0.440f32, 0.770f32, 5.0f32), ("rear wheel tub ~", REAR, 0.500, 0.435, 0.760, 5.5)] {
        b.sheet(n, Mesh::grid(56, 28, |s, t| {
            let w = s * PI;
            let (k, n) = (w.cos(), w.sin().max(0.0));
            let x = x - half * k.signum() * k.abs().powf(0.6);
            let z = 0.400 + (top - 0.400) * n.powf(0.5);
            let out = wall(x, z.max(0.45), 0.010);
            if t < 0.6 { c(x, out + (y - out) * t / 0.6, z) } else { c(x, y, z - (z - 0.400) * (t - 0.6) / 0.4 * 0.9) }
        }), Finish::Under, 1.0, kg, &mild);
    }
    // half a wall behind the seats, with a round hollow for the spare wheel
    let hollow = |y: f32, z: f32| ease(0.375, 0.330, Vec2::new(y + 0.400, z - 0.985).length());
    b.sheet("bulkhead", Mesh::grid(40, 86, |s, t| {
        let z = 0.500 + 0.790 * s;
        let half = wall(1.5, z.max(0.5), 0.020);
        let y = half * (t * 2.0 - 1.0);
        let ribs = 0.006 * ((z * 40.0).sin() * 3.0).clamp(-1.0, 1.0) * ease(0.06, 0.14, y);
        c(BLOCK + 0.050 * hollow(y, z) + ribs, y, z)
    }), Finish::Paint, 0.9, 11.0, &mild);
    b.sheet("load floor", Mesh::grid(80, 110, |s, t| {
        let (x, y) = (1.500 + 1.620 * s, -0.800 + 1.600 * t);
        c(x, y, 0.505 + 0.0050 * (((y / 0.090).fract().abs() - 0.5).abs() * 8.0 - 2.0).clamp(-1.0, 1.0) * ease(0.80, 0.77, y.abs()))
    }), Finish::Paint, 1.0, 21.0, &mild);
    b.sheet("engine bay wall", Mesh::grid(26, 70, |s, t| {
        let (y, z) = (-0.780 + 1.560 * t, 0.500 + 0.470 * s);
        c(3.125 + 0.006 * ((y * 34.0).sin() * 3.0).clamp(-1.0, 1.0) * ease(0.0, 0.1, s) * ease(1.0, 0.9, s), y, z)
    }), Finish::Paint, 1.0, 6.0, &mild);
    b.sheet("engine deck", Mesh::grid(50, 74, |s, t| {
        let (x, y) = (3.115 + 1.015 * s, -0.800 + 1.600 * t);
        let y = y * (1.0 - 0.07 * ease(3.95, 4.13, x));
        c(x, y, 0.968 + 0.005 * ((y * 40.0).sin() * 3.0).clamp(-1.0, 1.0) * ease(0.0, 0.06, s) * ease(1.0, 0.94, s))
    }), Finish::Paint, 1.0, 10.0, &mild);

    // ribs: beside the screen, before and behind the doors, and between the windows
    let lean = |k: &[[f32; 2]], deep: f32| k.iter().map(|p| [p[0], wall(p[0], p[1], deep), p[1]]).collect::<Vec<_>>();
    b.sheet("hinge post ~", post(&lean(&[[0.470, 0.470], [0.465, 0.80], [0.465, 1.10], [0.478, 1.300]], 0.045), 0.024, 0.022), Finish::Under, 1.4, 5.0, &hot);
    b.sheet("screen pillar ~", post(&lean(&[[0.476, 1.260], [0.530, 1.420], [0.590, 1.590], [0.645, 1.745]], 0.030), 0.018, 0.017), Finish::Under, 1.3, 2.6, &hot);
    b.sheet("lock post ~", post(&lean(&[[1.430, 0.440], [1.430, 0.85], [1.430, 1.30], [1.430, 1.745]], 0.030), 0.022, 0.034), Finish::Under, 1.2, 5.0, &hot);
    for (n, x) in [("side post 1 ~", 2.095f32), ("side post 2 ~", 2.700), ("side post 3 ~", 3.275)] {
        b.sheet(n, post(&lean(&[[x, if x > 3.0 { 0.90 } else { 0.450 }], [x, 1.00], [x, 1.30], [x, 1.745]], 0.034), 0.014, 0.026), Finish::Under, 1.0, if x > 3.0 { 2.4 } else { 3.6 }, &hot);
    }
    b.sheet("tail post ~", post(&lean(&[[3.960, 0.560], [3.965, 0.90], [3.950, 1.30], [3.900, 1.745]], 0.050), 0.026, 0.026), Finish::Under, 1.1, 4.2, &hot);
    b.sheet("waist rail ~", post(&lean(&[[1.44, 1.300], [2.3, 1.300], [3.1, 1.300], [3.94, 1.300]], 0.022), 0.012, 0.012), Finish::Under, 1.0, 3.4, &hot);
    b.sheet("roof rail ~", beam(&lean(&[[0.655, 1.750], [1.4, 1.752], [2.3, 1.752], [3.2, 1.752], [3.900, 1.750]], 0.034).into_iter().map(|p| c(p[0], p[1], p[2])).collect::<Vec<_>>(), 0.018, 0.022), Finish::Under, 1.0, 6.0, &hot);
    b.sheet("screen post", post(&[[0.200, 0.0, 1.340], [0.268, 0.0, 1.500], [0.350, 0.0, 1.660], [0.402, 0.0, 1.768]], 0.012, 0.014), Finish::Second, 1.2, 1.2, &hot);
    b.sheet("screen shelf", Mesh::grid(8, 70, |s, t| {
        let y = 0.700 * (t * 2.0 - 1.0);
        let p = on_nose(y.abs(), 1.352, -0.004);
        c(r(p).x + 0.085 * s, y, 1.352 - 0.012 * s)
    }), Finish::Second, 1.0, 3.0, &mild);
    for (i, x) in [0.720f32, 1.480, 2.020, 2.580, 3.140, 3.760].into_iter().enumerate() {
        b.sheet(&format!("roof bow {}", i + 1), Mesh::grid(6, 60, |s, t| {
            let y = 0.735 * (t * 2.0 - 1.0);
            let (mut a, mut e) = (1.5, 2.1);
            for _ in 0..22 {
                let m = (a + e) * 0.5;
                if body(c(x, y, m)) < 0.0 { a = m } else { e = m }
            }
            c(x + 0.026 * (s * 2.0 - 1.0), y, a - 0.012 - 0.014 * (s * PI).sin())
        }), Finish::Under, 1.0, 1.8, &mild);
    }
    b.stage = 7;
    // a hoop inside the nose that takes the first knock
    b.sheet("nose rail", Mesh::sweep(&(0..=60).map(|i| { let y = 0.67 * (i as f32 / 30.0 - 1.0); let p = on_nose(y.abs(), 0.700, -0.040); Vec3::new(y, p.y, p.z) }).collect::<Vec<_>>(), &[[-0.018, -0.030], [0.018, -0.030], [0.018, 0.030], [-0.018, 0.030]].map(Vec2::from), true, false, |_| Vec3::Y, |_| 1.0), Finish::Under, 1.2, 4.2, &hot);
}

/// Axles on torsion bars, the flat four with its fan, and all that feeds it.
fn works(b: &mut Bench) {
    b.stage = 1;
    let f = c(AXLE, 0.0, TYRE.hub);
    // two tubes full of spring leaves, arms trailing from their ends
    let (hi, lo) = (c(0.880, 0.0, 0.455), c(0.880, 0.0, 0.305));
    let mut tubes = rod(hi - Vec3::X * 0.455, hi + Vec3::X * 0.455, 0.033).with(&rod(lo - Vec3::X * 0.455, lo + Vec3::X * 0.455, 0.033));
    for y in [-0.455f32, -0.340, 0.340, 0.455] {
        tubes.add(&boxed(c(0.880, y, 0.380), [0.007, 0.112, 0.046], 0.006));
    }
    b.lump("front axle", tubes, Finish::Black, 34.0, "front axle");
    let end = f + Vec3::X * (TRACK * 0.5 - 0.105);
    let arm = |z: f32| Mesh::sweep(&path(&[c(0.880, 0.480, z), c(0.930, 0.492, z - 0.004), c(1.000, 0.510, z - 0.010)], 0.01), &ellipse(0.013, 0.024, 16), true, false, |_| Vec3::Y, |_| 1.0);
    b.inner("trailing arms ~", arm(0.455).with(&arm(0.305)), Finish::Iron, 5.0, "front axle");
    b.inner("steering knuckle ~", rod(end + Vec3::new(-0.055, -0.095, 0.0), end + Vec3::new(-0.045, 0.125, 0.0), 0.020).with(&rod(end - Vec3::X * 0.05, end + Vec3::X * 0.10, 0.024)), Finish::Iron, 7.0, "front axle");
    let drum = [[0.0, 0.0], [0.0, 0.128], [0.010, 0.133], [0.060, 0.130], [0.066, 0.118], [0.070, 0.060], [0.105, 0.036], [0.112, 0.0]];
    b.inner("front brake ~", turned(end + Vec3::X * 0.020, Vec3::X, &drum, 60), Finish::Iron, 11.0, "front axle");
    b.inner("front damper ~", rod(c(0.930, 0.560, 0.330), c(0.900, 0.545, 0.480), 0.024).with(&rod(c(0.900, 0.545, 0.480), c(0.880, 0.530, 0.610), 0.013)), Finish::Black, 1.8, "front axle");
    b.inner("tie rods", rod(c(0.950, 0.560, 0.400), c(0.720, 0.060, 0.400), 0.010).with(&rod(c(0.950, -0.560, 0.400), c(0.720, 0.030, 0.400), 0.010)), Finish::Iron, 3.0, "front axle");
    b.lump("steering box", boxed(c(0.545, 0.330, 0.460), [0.040, 0.050, 0.060], 0.02).with(&rod(c(0.545, 0.330, 0.44), c(0.700, 0.080, 0.400), 0.012)), Finish::Iron, 7.0, "steering box");

    // gearbox in the fork of the frame, half shafts, and the gears that lift the hubs
    b.stage = 2;
    let k = c(REAR, 0.0, TYRE.hub);
    let g = c(REAR, 0.0, 0.395);
    let case = turned(c(3.575, 0.0, 0.420), Vec3::Z, &[[0.0, 0.0], [0.0, 0.175], [0.030, 0.172], [0.085, 0.120], [0.105, 0.098], [0.420, 0.075], [0.540, 0.062], [0.560, 0.0]], 40).map(|p| Vec3::new(p.x * 0.92, p.y, p.z)).with(&rod(g - Vec3::X * 0.135, g + Vec3::X * 0.135, 0.108));
    b.lump("gearbox", case, Finish::Alloy, 42.0, "engine");
    b.lump("rear torsion tube", rod(c(3.040, -0.450, 0.390), c(3.040, 0.450, 0.390), 0.042), Finish::Black, 14.0, "rear torsion tube");
    let hub = k + Vec3::X * (REAR_TRACK * 0.5 - 0.100);
    b.lump("half shaft ~", rod(g + Vec3::X * 0.140, hub + Vec3::new(-0.06, 0.070, 0.0), 0.036).with(&blob(Vec3::splat(0.066)).moved(g + Vec3::X * 0.150)), Finish::Black, 9.0, "rear axle ~");
    b.lump("hub gears ~", rod(hub + Vec3::new(-0.095, 0.070, 0.0), hub + Vec3::new(-0.012, 0.070, 0.0), 0.080).with(&rod(hub + Vec3::new(-0.095, 0.0, 0.0), hub + Vec3::new(-0.012, 0.0, 0.0), 0.088)), Finish::Iron, 13.0, "rear axle ~");
    b.lump("spring plate ~", Mesh::sweep(&[c(3.040, 0.475, 0.390), c(3.250, 0.490, 0.385), c(3.390, 0.510, 0.380)], &[[-0.004, -0.045], [0.004, -0.045], [0.004, 0.045], [-0.004, 0.045]].map(Vec2::from), true, false, |_| Vec3::Y, |_| 1.0), Finish::Iron, 4.0, "rear axle ~");
    b.inner("rear brake ~", turned(hub, Vec3::X, &drum, 60), Finish::Iron, 12.0, "rear axle ~");
    b.inner("rear damper ~", rod(c(3.500, 0.530, 0.330), c(3.520, 0.500, 0.500), 0.026).with(&rod(c(3.520, 0.500, 0.500), c(3.530, 0.480, 0.640), 0.012)), Finish::Black, 1.8, "rear axle ~");
    engine(b);

    b.stage = 2;
    b.lump("fuel tank", boxed(c(3.250, 0.0, 0.825), [0.420, 0.110, 0.095], 0.035).with(&Mesh::tube(&path(&[c(3.20, -0.40, 0.88), c(3.13, -0.60, 0.95), c(3.095, -0.835, 1.080)], 0.015), 0.024, 16)), Finish::Black, 36.0, "fuel tank");
    b.lump("battery", boxed(c(3.920, -0.640, 0.690), [0.085, 0.090, 0.110], 0.006).with(&boxed(c(3.920, -0.640, 0.597), [0.100, 0.006, 0.125], 0.004)), Finish::Black, 14.0, "battery");
    b.rides("shift rod", rod(c(0.95, 0.0, 0.480), c(3.00, 0.0, 0.430), 0.011), Finish::Steel, 2.0, "middle crossmember 2");
    b.rides("heater pipe", rod(c(1.20, 0.18, 0.455), c(3.02, 0.18, 0.415), 0.045), Finish::Alloy, 2.5, "middle crossmember 2");
    let tyre = TYRE.mesh();
    let (rim, cap) = steel_wheel(0.1905, 0.068, 16, [0.0105, 0.0085], 5);
    b.stage = 4;
    b.lump("spare wheel", tyre.clone().with(&rim).turned(Quat::from_rotation_y(-PI * 0.5)).moved(c(1.448, -0.400, 0.985)), Finish::Tyre, 15.0, "spare wheel");
    b.stage = 9;
    for (axle, x, t) in [("front", AXLE, TRACK), ("rear", REAR, REAR_TRACK)] {
        let (to, group) = (c(x, t * 0.5, TYRE.hub), if axle == "front" { "front axle" } else { "rear axle ~" });
        b.lump(&format!("{axle} tyre ~"), tyre.clone().moved(to), Finish::Tyre, 9.0, group);
        b.inner(&format!("{axle} tyre whitewall ~"), TYRE.band(0.212, 0.249).moved(to), Finish::White, 0.0, group);
        b.inner(&format!("{axle} wheel ~"), rim.clone().moved(to), Finish::Second, 7.0, group);
        b.inner(&format!("{axle} hub cap ~"), cap.clone().moved(to), Finish::Chrome, 0.6, group);
    }
}

/// Four cylinders lying on their sides under a fan in a tin house.
fn engine(b: &mut Bench) {
    let o = |x: f32, y: f32, z: f32| c(3.600 + x, y, z);
    b.lump("engine block", boxed(o(0.170, 0.0, 0.420), [0.105, 0.105, 0.165], 0.03).with(&boxed(o(0.170, 0.0, 0.312), [0.120, 0.020, 0.140], 0.012)), Finish::Alloy, 40.0, "engine");
    let mut jugs = Mesh::default();
    for x in [0.090f32, 0.240] {
        jugs.add(&turned(o(x, 0.105, 0.425), Vec3::X, &(0..29).map(|i| [0.0042 * i as f32, if i % 2 == 0 { 0.066 } else { 0.050 }]).collect::<Vec<_>>(), 40));
    }
    b.inner("cylinders ~", jugs, Finish::Iron, 9.0, "engine");
    let mut head = boxed(o(0.165, 0.268, 0.425), [0.042, 0.068, 0.160], 0.010);
    for i in 0..9 {
        head.add(&boxed(o(0.165, 0.262, 0.372 + 0.013 * i as f32), [0.052, 0.0022, 0.166], 0.001));
    }
    b.lump("cylinder head ~", head, Finish::Alloy, 7.0, "engine");
    b.lump("rocker cover ~", Mesh::sweep(&[o(0.010, 0.318, 0.395), o(0.320, 0.318, 0.395)], &ellipse(0.024, 0.046, 24), true, false, |_| Vec3::Y, |_| 1.0), Finish::Black, 1.0, "engine");
    b.inner("push rod tubes ~", [0.055f32, 0.125, 0.205, 0.275].iter().fold(Mesh::default(), |m, x| m.with(&rod(o(*x, 0.100, 0.352), o(*x, 0.245, 0.362), 0.010))), Finish::Steel, 0.8, "engine");
    // the fan's house stands across the engine and blows down on both banks
    let house = Curve::new(&[[-0.330, 0.505], [-0.325, 0.580], [-0.285, 0.690], [-0.205, 0.790], [-0.100, 0.848], [0.010, 0.862], [0.120, 0.830], [0.200, 0.752], [0.260, 0.650], [0.318, 0.580], [0.330, 0.505]]);
    let l: Vec<Vec2> = (0..=70).map(|i| Vec2::from(house.at(house.len() * i as f32 / 70.0))).collect();
    let mut tin = Mesh::grid(70, 10, |s, t| { let p = l[(s * 70.0).round() as usize]; o(0.070 + 0.150 * t, p.x, p.y) });
    for x in [0.070f32, 0.220] {
        tin.add(&Mesh::grid(70, 12, |s, t| { let p = l[(s * 70.0).round() as usize]; o(x, p.x, 0.505 + (p.y - 0.505) * t) }).drop(|p| if x > 0.1 { 1.0 } else { Vec2::new(p.x, p.y - 0.690).length() - 0.090 }));
    }
    b.lump("fan housing", tin, Finish::Black, 5.0, "engine");
    let mut fan = turned(o(0.075, 0.0, 0.690), -Vec3::Z, &[[0.0, 0.030], [0.004, 0.120], [0.060, 0.124], [0.062, 0.118]], 40);
    for i in 0..24 {
        fan.add(&boxed(Vec3::new(0.0, 0.100, 0.0), [0.0012, 0.020, 0.028], 0.0008).turned(Quat::from_rotation_z(i as f32 * TAU / 24.0)).moved(o(0.105, 0.0, 0.690)));
    }
    b.inner("cooling fan", fan, Finish::Alloy, 1.6, "engine");
    b.lump("generator", turned(o(0.225, 0.0, 0.690), -Vec3::Z, &[[0.0, 0.0], [0.0, 0.050], [0.010, 0.053], [0.150, 0.053], [0.160, 0.040], [0.162, 0.066], [0.170, 0.066], [0.174, 0.050], [0.180, 0.066], [0.188, 0.066], [0.190, 0.0]], 36), Finish::Black, 8.0, "engine");
    b.lump("crank pulley", turned(o(0.345, 0.0, 0.420), -Vec3::Z, &[[0.0, 0.0], [0.0, 0.040], [0.026, 0.040], [0.028, 0.086], [0.036, 0.086], [0.041, 0.074], [0.046, 0.086], [0.054, 0.086], [0.056, 0.030], [0.060, 0.0]], 44), Finish::Steel, 2.0, "engine");
    let belt: Vec<Vec3> = (0..80).map(|i| {
        let a = i as f32 / 80.0 * TAU;
        let (s, k) = a.sin_cos();
        o(0.388, k * if s > 0.0 { 0.057 } else { 0.078 }, if s > 0.0 { 0.690 + 0.057 * s } else { 0.420 + 0.078 * s })
    }).collect();
    b.inner("fan belt", Mesh::sweep(&belt, &ellipse(0.004, 0.006, 8), true, true, |_| Vec3::Z, |_| 1.0), Finish::Rubber, 0.2, "engine");
    b.lump("carburettor", boxed(o(0.170, 0.110, 0.700), [0.030, 0.050, 0.035], 0.012).with(&rod(o(0.170, 0.110, 0.660), o(0.170, 0.110, 0.560), 0.018)).with(&Mesh::tube(&path(&[o(0.17, -0.27, 0.500), o(0.17, -0.20, 0.555), o(0.17, 0.0, 0.565), o(0.17, 0.20, 0.555), o(0.17, 0.27, 0.500)], 0.01), 0.019, 14)), Finish::Alloy, 4.0, "engine");
    b.lump("air cleaner", turned(o(0.200, -0.230, 0.700), Vec3::Y, &[[0.0, 0.0], [0.0, 0.070], [0.010, 0.080], [0.070, 0.082], [0.076, 0.090], [0.110, 0.090], [0.122, 0.070], [0.128, 0.020], [0.128, 0.0]], 44).with(&Mesh::tube(&path(&[o(0.20, -0.21, 0.80), o(0.19, -0.05, 0.845), o(0.17, 0.09, 0.80), o(0.17, 0.11, 0.745)], 0.012), 0.024, 16)), Finish::Black, 3.0, "engine");
    b.lump("distributor", turned(o(0.265, 0.075, 0.520), Vec3::Y, &[[0.0, 0.016], [0.050, 0.018], [0.055, 0.034], [0.100, 0.034], [0.112, 0.024], [0.114, 0.0]], 28), Finish::Rubber, 1.0, "engine");
    b.inner("spark leads", [-1.0f32, 1.0].iter().fold(Mesh::default(), |m, s| [0.080f32, 0.235].iter().fold(m, |m, x| m.with(&Mesh::tube(&path(&[o(0.265, 0.075 + 0.02 * s, 0.632), o(0.26, 0.15 * s, 0.655), o(*x, 0.255 * s, 0.510)], 0.01), 0.0040, 6)))), Finish::Rubber, 0.4, "engine");
    b.lump("oil filler", rod(o(0.300, -0.075, 0.500), o(0.310, -0.090, 0.640), 0.022).with(&rod(o(0.310, -0.090, 0.640), o(0.311, -0.092, 0.655), 0.028)), Finish::Black, 1.0, "engine");
    // heat for the cabin is taken off the exhaust
    b.lump("heat exchanger ~", Mesh::sweep(&path(&[o(0.330, 0.235, 0.335), o(0.200, 0.225, 0.330), o(-0.050, 0.200, 0.335), o(-0.180, 0.180, 0.365)], 0.01), &ellipse(0.050, 0.040, 24), true, false, |_| Vec3::Y, |t| 1.0 - 0.45 * ease(0.86, 1.0, t)), Finish::Steel, 5.0, "engine");
    b.lump("silencer", Mesh::sweep(&(0..=20).map(|i| o(0.440, 0.270 * (i as f32 / 10.0 - 1.0), 0.355)).collect::<Vec<_>>(), &ellipse(0.058, 0.066, 28), true, false, |_| Vec3::Y, bullet).with(&Mesh::tube(&path(&[o(0.440, 0.200, 0.330), o(0.500, 0.215, 0.300), o(0.640, 0.215, 0.292)], 0.01), 0.017, 16)).with(&Mesh::tube(&path(&[o(0.330, 0.235, 0.340), o(0.400, 0.240, 0.350), o(0.440, 0.235, 0.355)], 0.01), 0.020, 14)).with(&Mesh::tube(&path(&[o(0.330, -0.235, 0.340), o(0.400, -0.240, 0.350), o(0.440, -0.235, 0.355)], 0.01), 0.020, 14)), Finish::Steel, 7.0, "engine");
}

/// Two seats in front, two benches behind, and everything the hand falls on.
fn inside(b: &mut Bench) {
    let mild = metal(1.9e8, 3.2e8, 0.6);
    b.stage = 4;
    let (cushion, back) = bench_seat(1.060 - AXLE, 0.985, 0.480, 0.490, 0.335);
    let plinth = boxed(c(1.060, 0.0, 0.838), [0.300, 0.014, 0.200], 0.008);
    b.lump("front seat cushion ~", cushion.with(&plinth).moved(Vec3::X * 0.395), Finish::Leather, 10.0, "front seat ~");
    b.lump("front seat back ~", back.moved(Vec3::X * 0.395), Finish::Leather, 8.0, "front seat ~");
    for (n, x, wide) in [("middle", 2.110f32, 0.610f32), ("last", 2.830, 0.690)] {
        let (cushion, back) = bench_seat(x - AXLE, 0.930, 0.470, 0.460, wide);
        let shift = Vec3::X * if n == "middle" { 0.080 } else { 0.0 };
        b.lump(&format!("{n} bench cushion"), cushion.moved(shift), Finish::Leather, 11.0, &format!("{n} bench"));
        b.lump(&format!("{n} bench back"), back.moved(shift), Finish::Leather, 9.0, &format!("{n} bench"));
        let mut legs = Mesh::default();
        for s in [-1.0f32, 1.0] {
            let y = s * (wide - 0.10);
            legs.add(&Mesh::tube(&path(&[c(x - 0.20, y, 0.515), c(x - 0.20, y, 0.74), c(x - 0.17, y, 0.775), c(x + 0.17, y, 0.775), c(x + 0.20, y, 0.74), c(x + 0.20, y, 0.515)], 0.015), 0.0115, 12));
        }
        for u in [-0.17f32, 0.17] {
            legs.add(&rod(c(x + u, 0.10 - wide, 0.777), c(x + u, wide - 0.10, 0.777), 0.0115));
        }
        // a rail to hold on to
        let h = |y: f32, z: f32| c(x + 0.445, y, z);
        legs.add(&Mesh::tube(&path(&[h(0.06 - wide, 1.370), h(0.07 - wide, 1.425), h(0.12 - wide, 1.440), h(wide - 0.12, 1.440), h(wide - 0.07, 1.425), h(wide - 0.06, 1.370)], 0.015), 0.0095, 12));
        b.lump(&format!("{n} bench frame"), legs.moved(shift), Finish::Chrome, 6.0, &format!("{n} bench"));
    }
    b.rides("cab mat", Mesh::grid(20, 40, |s, t| {
        let y = -0.760 + 1.520 * t;
        let from = 0.215 + 0.150 * (y / 0.86).abs().powf(2.3) + 0.07 * ease(0.6, 0.8, y.abs());
        c(from + (0.788 - from) * s, y, 0.588 + 0.075 * ease(0.05, 0.0, s))
    }), Finish::Carpet, 3.0, "cab floor");
    b.rides("load mat", Mesh::grid(40, 120, |s, t| { let y = -0.780 + 1.560 * t; c(1.560 + 1.545 * s, y, 0.5135 + 0.0018 * ((y / 0.013 * PI).sin())) }), Finish::Carpet, 7.0, "load floor");
    b.rides("deck mat", Mesh::grid(20, 20, |s, t| c(3.135 + 0.960 * s, (-0.740 + 1.480 * t) * (1.0 - 0.07 * s), 0.977)), Finish::Carpet, 3.0, "engine deck");

    // a painted steel dash, all across, one big dial over the wheel
    let line = Curve::new(&[[0.000, 1.352], [0.060, 1.358], [0.130, 1.350], [0.160, 1.330], [0.166, 1.300], [0.160, 1.240], [0.152, 1.180], [0.140, 1.150], [0.110, 1.140]]);
    let bow = |y: f32| 0.225 + 0.125 * (y / 0.86).abs().powf(2.3);
    let pod = |y: f32| ease(0.135, 0.075, (y - 0.395).abs());
    b.sheet("dash", Mesh::grid(44, 110, |s, t| {
        let [x, z] = line.at(line.len() * s);
        let y = -0.700 + 1.400 * t;
        c(bow(y) + x + 0.030 * pod(y) * ease(0.10, 0.15, x), y, z + 0.030 * pod(y) * ease(1.20, 1.32, z) * ease(0.02, 0.08, x))
    }), Finish::Paint, 1.0, 9.0, &mild);
    let on = |y: f32, z: f32, d: f32| { let k = 0.160 + 0.030 * pod(y) - 0.10 * (1.28 - z).max(0.0); c(bow(y) + k + d, y, z) };
    let (mut rims, mut dials, mut knobs) = (Mesh::default(), Mesh::default(), Mesh::default());
    for (y, z, q) in [(0.395f32, 1.268f32, 0.056f32), (0.225, 1.262, 0.034)] {
        let k = on(y, z, 0.006);
        rims.add(&turned(k, -Vec3::Z, &[[-0.010, q + 0.004], [0.008, q + 0.003], [0.012, q], [0.009, q * 0.92]], 48)).add(&rod(k - Vec3::Z * 0.007, k - Vec3::Z * 0.007 + Vec3::new(-0.6, 0.62, 0.0) * q * 0.8, 0.0009));
        dials.add(&turned(k, -Vec3::Z, &[[0.005, q * 0.94], [0.005, 0.0]], 48));
    }
    for (y, z) in [(0.150f32, 1.215f32), (0.300, 1.200), (0.490, 1.200), (0.545, 1.245), (-0.300, 1.300)] {
        knobs.add(&turned(on(y, z, 0.0), -Vec3::Z, &[[0.0, 0.006], [0.014, 0.006], [0.016, 0.012], [0.024, 0.011], [0.026, 0.0]], 22));
    }
    b.rides("dash rims", rims, Finish::Chrome, 0.3, "dash");
    b.rides("dials", dials, Finish::Dial, 0.8, "dash");
    b.rides("dash knobs", knobs, Finish::Second, 0.2, "dash");
    let k = on(0.040, 1.258, 0.004);
    b.rides("radio", boxed(k, [0.090, 0.028, 0.010], 0.006).with(&(0..2).fold(Mesh::default(), |m, i| m.with(&turned(k + Vec3::new(0.112 - 0.224 * i as f32, 0.0, 0.0), -Vec3::Z, &[[0.0, 0.015], [0.018, 0.014], [0.021, 0.0]], 24)))), Finish::Chrome, 2.0, "dash");
    b.rides("speaker grille", (0..9).fold(Mesh::default(), |m, i| m.with(&boxed(on(-0.155, 1.224 + 0.0095 * i as f32, 0.002), [0.062, 0.0026, 0.004], 0.002))), Finish::Chrome, 0.6, "dash");
    b.rides("glove lid", Mesh::grid(12, 20, |s, t| on(-0.590 + 0.290 * t, 1.200 + 0.090 * s, 0.003)).hem(0.002, 0.004, |_| true), Finish::Second, 0.8, "dash");
    let grab = |y: f32, z: f32| on(y, z, 0.045);
    b.rides("grab bar", Mesh::tube(&path(&[on(-0.250, 1.322, 0.0), grab(-0.262, 1.324), grab(-0.36, 1.324), grab(-0.54, 1.324), grab(-0.628, 1.322), on(-0.640, 1.320, 0.0)], 0.01), 0.0085, 14), Finish::Chrome, 0.5, "dash");

    // a wide wheel, nearly flat on its upright post
    steering(b, c(0.690, 0.395, 1.180), Vec3::new(0.0, 0.905, -0.425).normalize(), c(0.440, 0.395, 0.640), c(0.525, 0.340, 0.470));
    b.rides("pedals", (0..3).fold(Mesh::default(), |g, i| {
        let y = [0.490f32, 0.340, 0.225][i];
        g.with(&boxed(c(0.400, y, 0.700), [0.028, 0.030, 0.006], 0.004)).with(&rod(c(0.398, y, 0.695), c(0.440, y, 0.585), 0.007))
    }), Finish::Rubber, 1.5, "cab floor");
    b.rides("gear lever", Mesh::tube(&path(&[c(0.700, 0.0, 0.590), c(0.690, 0.0, 0.760), c(0.735, 0.0, 1.000)], 0.02), 0.0065, 10).with(&turned(c(0.700, 0.0, 0.588), Vec3::Y, &[[0.0, 0.055], [0.030, 0.046], [0.070, 0.018], [0.075, 0.0]], 28)), Finish::Black, 1.2, "cab floor");
    b.rides("gear knob", blob(Vec3::splat(0.022)).moved(c(0.737, 0.0, 1.012)), Finish::Second, 0.1, "cab floor");
    b.rides("hand brake", Mesh::tube(&path(&[c(0.530, 0.060, 0.590), c(0.520, 0.060, 0.780), c(0.565, 0.060, 0.930)], 0.02), 0.0085, 10), Finish::Black, 1.0, "cab floor");
    b.rides("cabin mirror", boxed(c(0.455, 0.0, 1.700), [0.095, 0.026, 0.007], 0.006).with(&rod(c(0.448, 0.0, 1.705), c(0.412, 0.0, 1.745), 0.0045)), Finish::Chrome, 0.3, "screen post");
    b.rides("sun visors", [-0.36f32, 0.36].iter().fold(Mesh::default(), |m, y| m.with(&boxed(Vec3::ZERO, [0.230, 0.070, 0.007], 0.006).turned(Quat::from_rotation_x(-0.95)).moved(c(0.585 + 0.03, *y, 1.785)))), Finish::Second, 0.8, "roof");

    // casings over the ribs
    b.stage = 6;
    let casing = |x0: f32, x1: f32, z0: f32, z1: f32, deep: f32| Mesh::grid(((x1 - x0) / 0.035) as usize, 26, move |s, t| {
        let (x, z) = (x0 + (x1 - x0) * s, z0 + (z1 - z0) * t);
        c(x, wall(x, z, deep) - 0.006 * ease(0.52, 0.55, t) * ease(0.62, 0.59, t), z)
    }).flipped();
    let card = casing(0.560, 1.330, 0.880, 1.330, 0.052);
    b.sheet("door casing ~", card, Finish::Leather, 2.0, 2.4, &metal(2.0e7, 4.0e7, 0.3));
    b.weld("door casing ~", "front door ~", 0.09, 0.08, 1.5);
    b.rides("door pull ~", Mesh::tube(&path(&[c(0.92, wall(0.92, 1.12, 0.058), 1.120), c(0.94, wall(0.94, 1.12, 0.095), 1.125), c(1.12, wall(1.12, 1.12, 0.095), 1.125), c(1.14, wall(1.14, 1.12, 0.058), 1.120)], 0.01), 0.0080, 12).with(&turned(c(0.76, wall(0.76, 1.10, 0.055), 1.100), -Vec3::X, &[[0.0, 0.022], [0.012, 0.020], [0.020, 0.0]], 24)).with(&rod(c(0.76, wall(0.76, 1.10, 0.080), 1.100), c(0.76, wall(0.76, 1.17, 0.085), 1.175), 0.006)), Finish::Chrome, 0.5, "door casing ~");
    b.stage = 4;
    b.rides("side casing left", casing(1.560, 3.105, 0.520, 1.330, 0.056), Finish::Leather, 5.0, "side panel left");
    b.rides("side casing right", casing(2.690, 3.105, 0.520, 1.330, 0.056).mirrored(), Finish::Leather, 1.6, "side panel right");
    b.rides("side door front casing", casing(1.530, 2.080, 0.520, 1.330, 0.050).mirrored(), Finish::Leather, 1.8, "side door front");
    b.rides("side door rear casing", casing(2.110, 2.660, 0.520, 1.330, 0.050).mirrored(), Finish::Leather, 1.8, "side door rear");
    b.rides("tail casing ~", casing(3.140, 3.960, 0.985, 1.330, 0.060), Finish::Leather, 1.6, "side panel ~");
}

fn joints(b: &mut Bench) {
    for (x, y, reach, kn) in [
        ("nose crossmember", "frame rail ~", 0.07, 12.0), ("axle crossmember", "frame rail ~", 0.07, 13.0), ("middle crossmember 1", "frame rail ~", 0.07, 11.0), ("middle crossmember 2", "frame rail ~", 0.07, 11.0), ("middle crossmember 3", "frame rail ~", 0.07, 11.0), ("gearbox crossmember", "frame rail ~", 0.07, 14.0), ("tail crossmember", "frame rail ~", 0.07, 11.0),
        ("middle crossmember 1", "rocker ~", 0.08, 9.0), ("middle crossmember 2", "rocker ~", 0.08, 9.0), ("middle crossmember 3", "rocker ~", 0.08, 9.0),
        ("middle crossmember 1", "load floor", 0.06, 6.0), ("middle crossmember 2", "load floor", 0.07, 6.0), ("middle crossmember 3", "load floor", 0.07, 6.0),
        ("cab floor", "frame rail ~", 0.06, 7.0), ("cab floor", "seat box", 0.03, 7.0), ("cab floor", "nose crossmember", 0.08, 7.0), ("cab floor", "front panel", 0.10, 6.0), ("cab floor", "hinge post ~", 0.08, 7.0),
        ("seat box", "bulkhead", 0.05, 6.0), ("seat box", "front wheel tub ~", 0.08, 7.0), ("seat box", "lock post ~", 0.09, 7.0),
        ("front wheel tub ~", "arch panel ~", 0.05, 6.0), ("rear wheel tub ~", "side panel ~", 0.05, 6.0), ("rear wheel tub ~", "frame rail ~", 0.11, 7.0), ("front wheel tub ~", "frame rail ~", 0.12, 7.0),
        ("load floor", "rocker ~", 0.06, 7.0), ("load floor", "bulkhead", 0.05, 6.0), ("load floor", "engine bay wall", 0.04, 6.0), ("engine bay wall", "engine deck", 0.03, 6.0), ("engine bay wall", "gearbox crossmember", 0.09, 7.0),
        ("engine deck", "side panel ~", 0.09, 6.0), ("engine deck", "tail panel", 0.09, 6.0), ("bulkhead", "side panel ~", 0.07, 6.0), ("bulkhead", "lock post ~", 0.09, 6.0),
        ("hinge post ~", "front panel", 0.06, 7.0), ("hinge post ~", "screen pillar ~", 0.06, 9.0), ("screen pillar ~", "front panel", 0.045, 6.0), ("screen pillar ~", "roof", 0.06, 6.0), ("screen pillar ~", "roof rail ~", 0.06, 9.0),
        ("lock post ~", "side panel ~", 0.07, 7.0), ("lock post ~", "rocker ~", 0.07, 10.0), ("lock post ~", "roof rail ~", 0.06, 9.0), ("lock post ~", "waist rail ~", 0.06, 7.0),
        ("side post 1 ~", "rocker ~", 0.07, 8.0), ("side post 2 ~", "rocker ~", 0.07, 8.0), ("side post 1 ~", "roof rail ~", 0.06, 7.0), ("side post 2 ~", "roof rail ~", 0.06, 7.0), ("side post 3 ~", "roof rail ~", 0.06, 7.0), ("side post 1 ~", "waist rail ~", 0.05, 6.0), ("side post 3 ~", "waist rail ~", 0.05, 6.0),
        ("side post 2 ~", "waist rail ~", 0.05, 6.0), ("side post 2 ~", "side panel ~", 0.06, 5.0), ("side post 3 ~", "side panel ~", 0.06, 5.0), ("tail post ~", "side panel ~", 0.09, 6.0), ("tail post ~", "tail panel", 0.10, 6.0), ("tail post ~", "roof rail ~", 0.08, 7.0), ("tail post ~", "waist rail ~", 0.09, 6.0),
        ("waist rail ~", "side panel ~", 0.045, 5.0),
        ("roof rail ~", "roof", 0.05, 6.0), ("roof", "side panel ~", 0.035, 6.0), ("roof", "front panel", 0.035, 6.0), ("roof", "tail panel", 0.035, 6.0),
        ("arch panel ~", "side panel ~", 0.03, 6.0), ("side panel ~", "tail panel", 0.03, 7.0), ("side panel ~", "rocker ~", 0.06, 7.0), ("tail panel", "tail crossmember", 0.13, 6.0),
        ("nose rail", "front panel", 0.05, 6.0), ("screen post", "screen shelf", 0.06, 6.0), ("screen shelf", "front panel", 0.03, 5.0), ("screen post", "roof", 0.07, 6.0), ("screen post", "front panel", 0.05, 5.0),
        ("roof bow 1", "roof", 0.03, 4.0), ("roof bow 2", "roof", 0.03, 4.0), ("roof bow 3", "roof", 0.03, 4.0), ("roof bow 4", "roof", 0.03, 4.0), ("roof bow 5", "roof", 0.03, 4.0), ("roof bow 6", "roof", 0.03, 4.0),
    ] {
        b.weld(x, y, reach, 0.045, kn);
    }
    b.weld("windscreen ~", "front panel", 0.03, 0.05, 1.6);
    b.weld("rear window", "tailgate", 0.03, 0.05, 1.6);
    for n in ["front door glass ~", "vent glass ~"] {
        b.weld(n, "front door ~", 0.03, 0.05, 1.6);
    }
    for i in 0..4 {
        b.weld(&format!("skylight {} ~", i + 1), "roof", 0.03, 0.05, 1.5);
        b.weld(&format!("side glass {} left", i + 1), "side panel left", 0.03, 0.05, 1.6);
        b.weld(&format!("side glass {} right", i + 1), ["side door front", "side door rear", "side panel right", "side panel right"][i], 0.03, 0.05, 1.6);
    }
    b.fixes.push(Fix::Seam { a: "side post 1 left".into(), b: "side panel left".into(), reach: 0.06, pitch: 0.045, strength: 5.0e3 });
    b.weld("dash", "screen shelf", 0.09, 0.10, 5.0);
    // doors, hatch and lid on their hinges and catches
    for z in [0.560, 1.130] {
        b.bolt("front door ~", "hinge post ~", c(0.500, 0.820, z), 14.0);
        b.bolt_once("side door front", "side panel right", c(1.505, -0.845, z + 0.02), 12.0);
        b.bolt_once("side door rear", "side panel right", c(2.677, -0.845, z + 0.02), 12.0);
    }
    b.bolt("front door ~", "lock post ~", c(1.372, 0.845, 1.130), 9.0);
    b.bolt_once("side door front", "side door rear", c(2.095, -0.855, 1.130), 8.0);
    b.bolt_once("side door front", "roof", c(2.060, -0.790, 1.742), 6.0);
    b.bolt_once("side door front", "rocker right", c(2.060, -0.830, 0.470), 6.0);
    b.bolt("tailgate", "tail panel", c(4.100, 0.420, 1.725), 9.0);
    b.bolt_once("tailgate", "tail panel", c(4.180, 0.0, 1.010), 6.0);
    b.bolt("engine lid", "tail panel", c(4.180, 0.300, 0.930), 6.0);
    b.bolt_once("engine lid", "tail panel", c(4.180, 0.0, 0.500), 4.0);
    for z in [0.465, 0.505] {
        b.bolt("front bumper bracket ~", "frame rail ~", c(0.262, 0.400, z), 18.0);
    }
    b.bolt("front bumper bracket ~", "front bumper", c(0.026, 0.400, 0.390), 14.0);
    b.bolt("front bumper bracket ~", "front bumper", c(0.026, 0.400, 0.415), 14.0);
    b.bolt("rear bumper bracket ~", "rear bumper", c(4.255, 0.470, 0.450), 14.0);
    b.bolt("rear bumper bracket ~", "rear bumper", c(4.255, 0.470, 0.475), 14.0);
    b.bolt("rear bumper bracket ~", "tail crossmember", c(4.080, 0.440, 0.530), 16.0);
    b.bolt("rear bumper bracket ~", "frame rail ~", c(4.080, 0.440, 0.545), 16.0);
    // running gear
    for (x, z) in [(0.850, 0.475), (0.910, 0.475)] {
        b.bolt("front axle", "frame rail ~", c(x, 0.400, z), 34.0);
    }
    b.bolt_once("steering box", "frame rail left", c(0.545, 0.375, 0.490), 12.0);
    b.bolt("rear torsion tube", "frame rail ~", c(3.040, 0.400, 0.430), 40.0);
    b.bolt("rear torsion tube", "gearbox crossmember", c(3.040, 0.250, 0.435), 30.0);
    b.bolt("spring plate ~", "rear torsion tube", c(3.040, 0.460, 0.390), 34.0);
    b.bolt("spring plate ~", "frame rail ~", c(3.250, 0.460, 0.430), 24.0);
    b.bolt("half shaft ~", "gearbox", c(REAR, 0.140, 0.395), 26.0);
    b.bolt("half shaft ~", "frame rail ~", c(3.440, 0.440, 0.520), 14.0);
    b.bolt("gearbox", "gearbox crossmember", c(3.060, 0.060, 0.450), 22.0);
    b.bolt("gearbox", "frame rail ~", c(3.500, 0.260, 0.520), 20.0);
    b.bolt("fuel tank", "engine bay wall", c(3.140, 0.250, 0.860), 7.0);
    b.bolt("fuel tank", "engine deck", c(3.250, 0.250, 0.945), 7.0);
    b.bolt_once("battery", "frame rail right", c(3.920, -0.500, 0.590), 4.0);
    b.bolt_once("battery", "side panel right", c(3.920, -0.780, 0.620), 4.0);
    b.bolt_once("spare wheel", "bulkhead", c(1.530, -0.400, 1.100), 7.0);
    b.bolt_once("spare wheel", "bulkhead", c(1.530, -0.400, 0.870), 7.0);
    for x in [0.900, 1.230] {
        b.bolt("front seat cushion ~", "seat box", c(x, 0.250, 0.826), 8.0);
        b.bolt("front seat cushion ~", "seat box", c(x, 0.560, 0.826), 8.0);
    }
    for (n, x, y) in [("middle bench frame", 2.110, 0.50), ("last bench frame", 2.830, 0.590)] {
        for u in [-0.20, 0.20] {
            b.bolt(n, "load floor", c(x + u, y, 0.510), 7.0);
        }
    }
    b.bolt("dash", "hinge post ~", c(0.440, 0.720, 1.270), 7.0);
    b.bolt_once("steering column", "dash", c(0.560, 0.395, 1.150), 6.0);
    b.bolt_once("steering column", "cab floor", c(0.440, 0.395, 0.600), 7.0);
}

fn make() -> (Vec<Piece>, Vec<Fix>) {
    let mut b = Bench::default();
    shell(&mut b);
    works(&mut b);
    inside(&mut b);
    panels(&mut b);
    joints(&mut b);
    b.done()
}
