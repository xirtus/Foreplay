// SPDX-License-Identifier: MPL-2.0
//! Brocade: a long four-door saloon of the middle sixties. Slab sides under one bright line from
//! lamp to lamp, four round lamps in a wide low grille, front and rear doors that open away from
//! each other, and a lid over the engine that is hinged at the nose and latched at the screen.

use crate::kit::{Bench, Car, Finish, Piece, Trim, Tyre, at, bullet, coil, ellipse, laminated, metal, resample, rod, toughened, turned, blob, boxed};
use crate::rig::Fix;
use crate::shape::{Curve, Mesh, ease, path, polygon};
use bevy_math::{Quat, Vec2, Vec3};
use std::f32::consts::{PI, TAU};

pub const CAR: Car = Car {
    name: "brocade",
    trim: Trim { paint: [0.13, 0.37, 0.36], metal: 0.0, seats: [0.46, 0.44, 0.38], carpet: [0.03, 0.09, 0.09] },
    make,
};

pub const WHEELBASE: f32 = 3.200;
const TRACK: f32 = 1.577;
const REAR_TRACK: f32 = 1.549;
const TYRE: Tyre = Tyre { r: 0.357, wide: 0.226, bead: 0.196, hub: 0.342 };

/// Rows of the skin from the lip over the grille to the foot of the tail: where, height in the
/// middle, the hollow inside the wing (y, h), the wing's edge (y, h), the widest line (y, h) and
/// the lower edge (y, h).
const ROWS: [[f32; 10]; 23] = [
    [-0.846, 0.768, 0.800, 0.768, 0.928, 0.768, 0.950, 0.655, 0.905, 0.390],
    [-0.858, 0.784, 0.800, 0.783, 0.932, 0.782, 0.953, 0.655, 0.908, 0.380],
    [-0.862, 0.812, 0.802, 0.809, 0.934, 0.806, 0.955, 0.656, 0.910, 0.372],
    [-0.858, 0.842, 0.804, 0.836, 0.936, 0.834, 0.957, 0.657, 0.912, 0.366],
    [-0.843, 0.872, 0.806, 0.862, 0.938, 0.862, 0.960, 0.658, 0.914, 0.358],
    [-0.812, 0.893, 0.810, 0.879, 0.940, 0.884, 0.964, 0.660, 0.918, 0.346],
    [-0.740, 0.910, 0.816, 0.890, 0.943, 0.898, 0.971, 0.663, 0.925, 0.330],
    [-0.420, 0.932, 0.828, 0.902, 0.950, 0.911, 0.985, 0.669, 0.938, 0.295],
    [0.000, 0.950, 0.836, 0.911, 0.955, 0.920, 0.993, 0.673, 0.946, 0.268],
    [0.480, 0.966, 0.840, 0.918, 0.959, 0.927, 0.997, 0.670, 0.950, 0.254],
    [0.850, 0.970, 0.842, 0.922, 0.961, 0.931, 0.998, 0.666, 0.950, 0.250],
    [1.400, 0.972, 0.842, 0.928, 0.963, 0.937, 0.998, 0.665, 0.950, 0.250],
    [2.000, 0.978, 0.842, 0.934, 0.963, 0.943, 0.998, 0.666, 0.950, 0.251],
    [2.600, 0.986, 0.841, 0.941, 0.961, 0.950, 0.998, 0.670, 0.948, 0.256],
    [3.200, 0.987, 0.836, 0.946, 0.954, 0.955, 0.993, 0.678, 0.944, 0.272],
    [3.700, 0.975, 0.828, 0.943, 0.946, 0.952, 0.984, 0.680, 0.939, 0.292],
    [4.100, 0.955, 0.818, 0.932, 0.936, 0.941, 0.972, 0.676, 0.930, 0.315],
    [4.320, 0.936, 0.810, 0.919, 0.927, 0.929, 0.962, 0.670, 0.922, 0.330],
    [4.420, 0.921, 0.806, 0.909, 0.922, 0.918, 0.956, 0.666, 0.917, 0.337],
    [4.462, 0.902, 0.804, 0.893, 0.919, 0.900, 0.953, 0.660, 0.914, 0.340],
    [4.472, 0.876, 0.802, 0.870, 0.917, 0.874, 0.951, 0.645, 0.912, 0.341],
    [4.470, 0.780, 0.800, 0.778, 0.914, 0.778, 0.948, 0.620, 0.910, 0.342],
    [4.466, 0.660, 0.798, 0.660, 0.910, 0.660, 0.940, 0.560, 0.908, 0.343],
];

/// Face and tail are bowed seen from above, and the tail leans forward towards the road.
fn bend(u: f32, y: f32, h: f32) -> Vec3 {
    let bow = 1.0 - (y / 0.95).powi(2);
    let front = 0.030 * bow * ease(0.1, -0.7, u);
    let back = 0.022 * bow * ease(3.6, 4.4, u);
    let lean = 0.30 * (0.90 - h).max(0.0) * ease(3.75, 4.40, u);
    at(u - front + back - lean, y, h)
}

/// A flat-topped swelling along the middle of the engine lid, crisp at its edges.
fn swell(u: f32, y: f32) -> f32 {
    let wide = 0.34 + 0.07 * ease(-0.5, 0.7, u);
    let d = y.abs() - wide;
    0.016 * ease(0.022, -0.004, d) * ease(-0.70, -0.38, u) * ease(1.1, 0.9, u)
}

fn section(r: [f32; 10], out: &mut Vec<Vec3>) {
    const TOP: usize = 78;
    const SIDE: usize = 58;
    let [u, hc, yv, hv, yc, hc2, ym, hm, ys, hs] = r;
    let mid = |k: f32| hc + (hv - hc) * k;
    let top = Curve::new(&[[-0.5 * yv, mid(0.26)], [0.0, hc], [0.5 * yv, mid(0.26)], [yv, hv], [0.5 * (yv + yc), hv + 0.42 * (hc2 - hv)], [yc, hc2]]);
    let from = 0.5 * yv + 0.0;
    let side = Curve::new(&[[yc, hc2], [yc + 0.62 * (ym - yc), hm + 0.50 * (hc2 - hm)], [ym, hm], [ys + 0.72 * (ym - ys), hs + 0.52 * (hm - hs)], [ys, hs]]);
    let _ = from;
    // where the curve crosses the middle
    let start = Vec2::new(0.5 * yv, mid(0.26) - hc).length();
    // the wing's edge is a tight round, not a crease
    let r = 0.013f32.min(0.3 * (hc2 - hm).abs().max(0.01));
    let (a, b) = (Vec2::from(top.at(top.len() - r)), Vec2::from(side.at(r)));
    let corner = Vec2::new(yc, hc2);
    let mut p: Vec<Vec2> = (0..=TOP).map(|i| Vec2::from(top.at(start + (top.len() - r - start) * i as f32 / TOP as f32))).collect();
    p.extend((1..8).map(|i| {
        let t = i as f32 / 8.0;
        a * (1.0 - t) * (1.0 - t) + corner * 2.0 * t * (1.0 - t) + b * t * t
    }));
    p.extend((0..=SIDE).map(|i| Vec2::from(side.at(r + (side.len() - r) * i as f32 / SIDE as f32))));
    out.extend(p.iter().enumerate().map(|(i, p)| {
        let y = if i == 0 { 0.0 } else { p.x };
        bend(u, y, p.y + if i <= TOP { swell(u, y) } else { 0.0 })
    }));
}

/// The left half of everything below the glass, in one piece.
fn skin() -> Mesh {
    let mut knots = vec![0.0f32];
    for w in ROWS.windows(2) {
        knots.push(knots[knots.len() - 1] + Vec2::new(w[1][0] - w[0][0], w[1][1] - w[0][1]).length());
    }
    let lines = Curve::at_knots(knots, ROWS.to_vec());
    // short steps where nose and tail turn, longer ones between
    let mut s = vec![];
    let mut t = 0.0;
    while t < lines.len() {
        s.push(t);
        t += if t < 0.16 || t > lines.len() - 0.34 { 0.005 } else { 0.0125 };
    }
    s.push(lines.len());
    let mut m = Mesh::default();
    for t in &s {
        section(lines.at(*t), &mut m.points);
    }
    let w = m.points.len() / s.len();
    for i in 0..s.len() - 1 {
        for j in 0..w - 1 {
            let q = [i * w + j, i * w + j + 1, (i + 1) * w + j + 1, (i + 1) * w + j].map(|k| k as u32);
            m.tris.extend([[q[0], q[1], q[2]], [q[0], q[2], q[3]]]);
        }
    }
    m.weld(1e-5)
}

fn smooth_max(a: f32, b: f32, r: f32) -> f32 {
    let h = (r - (a - b).abs()).max(0.0) / r;
    a.max(b) + h * h * r * 0.25
}

fn screen(y: f32, h: f32) -> f32 {
    let k = (h - 0.95) / 0.38;
    0.755 + 0.555 * k + 0.02 * (k * PI).sin().min(0.0) + (0.21 - 0.15 * k) * (y / 0.78).powi(2)
}

fn back(y: f32, h: f32) -> f32 {
    let k = (h - 0.985) / 0.36;
    3.085 - 0.400 * k + 0.012 * (k * PI).sin() - (0.075 - 0.03 * k) * (y / 0.70).powi(2)
}

fn flank(h: f32) -> f32 {
    // flat glass, leaning in
    0.838 - 0.332 * (h - 0.93)
}

/// Inside the cabin this is negative; its zero is roof, pillars and glass in one.
fn cabin(p: Vec3) -> f32 {
    let (u, y, h) = (-p.z, p.x, p.y);
    let top = 1.377 - 0.050 * ((u - 1.90) / 0.75).abs().powf(2.2) * if u < 1.9 { 0.95 } else { 0.62 } - 0.036 * (y / 0.62).powi(2);
    let sides = (y - flank(h)) * 0.949;
    let front = (screen(y, h) - u) * 0.56;
    let rear = (u - back(y, h)) * 0.66;
    let lid = smooth_max(h - top, sides, 0.045);
    let a = smooth_max(lid, front, 0.050);
    smooth_max(a, rear, 0.090 + 0.05 * ease(0.4, 0.7, y))
}

/// The nearest place at least `deep` inside the cabin's skin.
fn inside_by(mut p: Vec3, deep: f32) -> Vec3 {
    for _ in 0..60 {
        let d = cabin(p) + deep;
        if d <= 1e-4 {
            break;
        }
        let e = 1e-3;
        let g = Vec3::from([Vec3::X, Vec3::Y, Vec3::Z].map(|a| cabin(p + a * e) - cabin(p - a * e))) / (2.0 * e);
        p -= g * d / g.length_squared().max(1e-3);
    }
    p
}

/// The left half of roof, pillars and glass.
fn canopy() -> Mesh {
    // walk over the car from screen foot to rear window foot
    let line: Vec<Vec2> = {
        let mut v = vec![];
        for i in 0..=46 {
            let h = 0.930 + 0.400 * i as f32 / 46.0;
            v.push(Vec2::new(f32::NAN, h));
        }
        for i in 1..110 {
            v.push(Vec2::new(1.31 + 1.38 * i as f32 / 110.0, 1.36));
        }
        for i in 0..=46 {
            let h = 1.330 - 0.400 * i as f32 / 46.0;
            v.push(Vec2::new(f32::INFINITY, h));
        }
        v
    };
    let heart = |u: f32| Vec3::new(0.0, 0.70, -u.clamp(1.5, 2.45));
    let hit = |aim: Vec3| {
        let o = heart(-aim.z);
        let d = aim - o;
        let (mut a, mut b) = (0.2, 1.8);
        for _ in 0..34 {
            let m = (a + b) * 0.5;
            if cabin(o + d * m) < 0.0 { a = m } else { b = m }
        }
        o + d * a
    };
    // aim at a sharp-edged cabin, then find the rounded one behind it
    let edge = |q: Vec2| if q.x.is_nan() { screen(flank(q.y), q.y) } else if q.x.is_finite() { q.x } else { back(flank(q.y), q.y) };
    let deep = |q: Vec2, y: f32| if q.x.is_nan() { screen(y, q.y) } else if q.x.is_finite() { q.x } else { back(y, q.y) };
    let n = line.len() - 1;
    let over = Mesh::grid(n, 60, |a, b| {
        let q = line[(a * n as f32).round() as usize];
        let y = flank(q.y) * (1.0 - (1.0 - b).powf(1.25));
        let mut p = hit(at(deep(q, y), y, q.y));
        if b == 0.0 {
            p.x = 0.0;
        }
        p
    });
    let side = Mesh::grid(n, 46, |a, b| {
        let q = line[(a * n as f32).round() as usize];
        let e = at(edge(q), flank(q.y), q.y);
        let foot = at(edge(q), flank(0.925), 0.925);
        hit(e.lerp(foot, b.powf(1.25)))
    });
    over.with(&side).weld(4e-5)
}

fn front_arch(p: Vec3) -> f32 {
    let (u, h) = (-p.z, p.y);
    let q = Vec2::new((u - 0.005) / if u < 0.0 { 0.405 } else { 0.415 + 0.10 * ease(0.42, 0.22, h) }, (h - 0.300) / 0.405);
    ((q.x.abs().powf(2.35) + q.y.max(0.0).powf(2.35)).powf(1.0 / 2.35) - 1.0) * 0.36
}

fn rear_arch(p: Vec3) -> f32 {
    let q = Vec2::new((-p.z - 3.232) / 0.415, (p.y - 0.290) / 0.262);
    ((q.x.abs().powf(2.9) + q.y.max(0.0).powf(2.9)).powf(1.0 / 2.9) - 1.0) * 0.32
}

fn top(p: Vec3) -> Vec2 {
    Vec2::new(-p.z, p.x.abs())
}

fn plan(v: &'static [[f32; 2]], r: f32, above: f32) -> impl Fn(Vec3) -> f32 {
    let v: Vec<Vec2> = v.iter().map(|p| Vec2::from(*p)).collect();
    move |p| if p.y < above { 1.0 } else { polygon(top(p), &v, r) }
}

fn band(a: f32, b: f32, x: f32) -> f32 {
    (a - x).max(x - b)
}

/// Half a shut line.
const GAP: f32 = 0.0030;
/// Where the doors begin, meet and end.
const DOORS: [f32; 3] = [0.870, 1.836, 2.770];

/// Where a line along the wing's edge runs.
fn crest(u: f32) -> Vec3 {
    let c = Curve::new(&ROWS[5..19].iter().map(|r| [r[0], r[4], r[5]]).collect::<Vec<_>>());
    let (mut a, mut b) = (0.0, c.len());
    for _ in 0..36 {
        let m = (a + b) * 0.5;
        if c.at(m)[0] < u { a = m } else { b = m }
    }
    let [u, y, h] = c.at(a);
    bend(u, y, h)
}

/// The outside.
fn panels(b: &mut Bench) {
    let mild = metal(1.95e8, 3.3e8, 0.75);
    let skin = skin();
    let fold = |m: Mesh, r: f32, d: f32| m.hem(r, d, |p| p.x.abs() > 1e-4);
    // openings: lamps at the corners, wheels, the people
    let corner = |p: Vec3| band(-9.0, -0.705, -p.z).max(band(0.575, 0.7665, p.y)).max(0.5 - p.x.abs());
    let below = |p: Vec3| (-p.z + 0.62).max(p.y - 0.58).min((4.30 + p.z).max(p.y - 0.45));
    let tail_lamp = |p: Vec3| {
        let u = -p.z + 0.30 * (0.90 - p.y).max(0.0);
        (4.385 - u).max(band(0.640, 0.868, p.y)).max(0.822 - p.x.abs())
    };
    let hole = plan(&[[0.762, -0.2], [0.775, 0.2], [0.835, 0.52], [0.930, 0.76], [0.985, 0.8375], [2.78, 0.8375], [2.90, 0.79], [2.98, 0.70], [3.03, 0.5], [3.075, 0.2], [3.080, -0.2]], 0.0, 0.88);
    let lid = |p: Vec3| {
        let (u, y) = (-p.z, p.x.abs());
        // the lid's rear edge follows the screen
        let back = 0.610 + 0.11 * (y / 0.8).powi(2);
        (y - 0.802).max(-0.748 - u).max(u - back).max(0.7 - p.y)
    };
    let deck = plan(&[[3.165, -0.5], [3.165, 0.35], [3.125, 0.775], [4.452, 0.775], [4.452, -0.5]], 0.012, 0.888);
    let s = skin.drop(corner).drop(below).drop(tail_lamp).drop(front_arch).drop(rear_arch).drop(hole);
    let (hood, s) = (skin.keep(|p| lid(p) + GAP), s.drop(|p| lid(p) - GAP));
    let (boot, s) = (skin.keep(|p| deck(p) + GAP), s.drop(|p| deck(p) - GAP));
    let across = |p: Vec3, a: f32, z: f32| band(a + GAP, z - GAP, -p.z);
    // wing, doors, quarter; what is left in the middle is nose, scuttle and tail
    let outer = |p: Vec3| 0.802 - p.x.abs();
    b.stage = 7;
    let wing = s.keep(|p| across(p, -3.0, DOORS[0]).max(outer(p) + GAP));
    b.sheet("front wing ~", fold(wing, 0.0022, 0.016), Finish::Paint, 0.9, 15.0, &mild);
    b.stage = 2;
    b.sheet("scuttle panel", fold(s.keep(|p| across(p, 0.3, 1.2).max(-outer(p) + GAP)), 0.002, 0.012).both(), Finish::Paint, 1.0, 5.0, &mild);
    let quarter = s.keep(|p| across(p, DOORS[2], 9.0).max(0.792 - p.x.abs()));
    b.sheet("quarter panel ~", fold(quarter, 0.0022, 0.016), Finish::Paint, 0.9, 16.0, &mild);
    b.sheet("tail panel", fold(s.keep(|p| (2.9 + p.z).max(p.x.abs() - 0.792)), 0.002, 0.012).both(), Finish::Paint, 0.9, 7.5, &mild);
    b.stage = 7;
    b.sheet("nose panel", fold(s.keep(|p| across(p, -3.0, -0.3).max(-outer(p) + GAP)), 0.002, 0.014).both(), Finish::Paint, 1.0, 4.0, &mild);
    b.stage = 6;
    let doors = [("front door ~", DOORS[0], DOORS[1], 25.0), ("rear door ~", DOORS[1], DOORS[2], 22.0)];
    for (name, u, z, kg) in doors {
        b.sheet(name, fold(s.keep(|p| across(p, u, z).max(outer(p))), 0.0022, 0.022), Finish::Paint, 0.9, kg, &mild);
    }
    // the engine lid and its inner frame: a rim and a crossed brace, stamped from one sheet
    b.stage = 9;
    b.sheet("hood", fold(hood.clone(), 0.0022, 0.014).both(), Finish::Paint, 0.9, 19.0, &mild);
    let ribs = |p: Vec3| {
        let (u, y) = (-p.z, p.x.abs());
        let rim = -(lid(p) + 0.075);
        let brace = ((y - (0.10 + 0.52 * ((u + 0.02) / 0.62).abs())).abs() - 0.045).min(y - 0.04);
        rim.max(-9.0).min(brace).max(lid(p) + 0.012)
    };
    b.sheet("hood frame", hood.offset(-0.016).keep(ribs).hem(0.004, 0.006, |p| p.x.abs() > 1e-4).both(), Finish::Under, 0.8, 9.0, &mild);
    b.stage = 6;
    b.sheet("boot lid", fold(boot.clone(), 0.0022, 0.014).both(), Finish::Paint, 0.9, 16.0, &mild);
    b.sheet("boot lid frame", boot.offset(-0.016).keep(|p| (-(deck(p) + 0.085)).max(deck(p) + 0.012)).hem(0.004, 0.006, |p| p.x.abs() > 1e-4).both(), Finish::Under, 0.8, 7.0, &mild);
    // fuel door, let into the left rear wing
    let flap = |p: Vec3| polygon(Vec2::new(-p.z, p.y), &[Vec2::new(3.56, 0.725), Vec2::new(3.70, 0.725), Vec2::new(3.70, 0.862), Vec2::new(3.56, 0.862)], 0.012).max(0.9 - p.x);
    b.rides("fuel door", skin.keep(flap).offset(0.0012).hem(0.0015, 0.004, |_| true), Finish::Paint, 0.3, "quarter panel left");
    roof(b, &mild);
    // one bright line from lamp to lamp, broken at every shut line
    let strip = |a: f32, z: f32| {
        let n = ((z - a) / 0.02) as usize;
        let l: Vec<Vec3> = (0..=n).map(|i| crest(a + (z - a) * i as f32 / n as f32) + Vec3::new(-0.0005, 0.0015, 0.0)).collect();
        Mesh::sweep(&l, &[Vec2::new(-0.004, -0.017), Vec2::new(0.0015, -0.0165), Vec2::new(0.0045, -0.009), Vec2::new(0.004, 0.0015), Vec2::new(0.0005, 0.0055), Vec2::new(-0.009, 0.0065), Vec2::new(-0.018, 0.0035), Vec2::new(-0.018, -0.001)].map(|p| Vec2::new(-p.x, p.y)), true, false, |_| Vec3::Y, |_| 1.0)
    };
    // and down round both ends of the wing
    let ends = |rows: &[[f32; 10]]| {
        let l: Vec<Vec3> = rows.iter().map(|r| bend(r[0], r[4], r[5]) + Vec3::new(0.001, 0.001, if r[0] < 0.0 { 0.001 } else { -0.001 })).collect();
        Mesh::sweep(&path(&l, 0.006), &ellipse(0.0055, 0.014, 14), true, false, |_| Vec3::X, |_| 1.0)
    };
    for (n, a, z, on, stage) in [("wing", -0.812, DOORS[0] - GAP, "front wing ~", 7), ("front door", DOORS[0] + GAP, DOORS[1] - GAP, "front door ~", 6), ("rear door", DOORS[1] + GAP, DOORS[2] - GAP, "rear door ~", 6), ("quarter", DOORS[2] + GAP, 4.40, "quarter panel ~", 6)] {
        b.stage = stage;
        let mut m = strip(a, z);
        if n == "wing" {
            m.add(&ends(&ROWS[0..6]));
        } else if n == "quarter" {
            m.add(&ends(&ROWS[18..21]));
        }
        b.rides(&format!("{n} bright strip ~"), m, Finish::Chrome, 0.8, on);
    }
    // bright lower edge
    let low = |a: f32, z: f32| {
        let n = ((z - a) / 0.03) as usize;
        Mesh::grid(n, 8, |s, t| {
            let u = a + (z - a) * s;
            let c = Curve::new(&ROWS[4..20].iter().map(|r| [r[0], r[8], r[9]]).collect::<Vec<_>>());
            let (mut i, mut j) = (0.0, c.len());
            for _ in 0..30 {
                let m = (i + j) * 0.5;
                if c.at(m)[0] < u { i = m } else { j = m }
            }
            let [_, y, h] = c.at(i);
            bend(u, y + 0.004 + 0.004 * (t * PI).sin() + 0.008 * t, h + 0.045 * t - 0.004)
        }).thick(0.0012)
    };
    b.stage = 7;
    let sill = path(&[at(0.62, 0.9385, 0.226), at(1.7, 0.9395, 0.222), at(2.80, 0.9385, 0.226)], 0.03);
    b.rides("sill strip ~", Mesh::sweep(&sill, &ellipse(0.006, 0.019, 14), true, false, |_| Vec3::Y, |_| 1.0), Finish::Chrome, 0.9, "sill ~");
    b.rides("lower strip front ~", low(-0.62, -0.405), Finish::Chrome, 0.2, "front wing ~");
    b.stage = 6;
    b.rides("lower strip rear ~", low(3.66, 4.42), Finish::Chrome, 0.5, "quarter panel ~");
}

fn roof(b: &mut Bench, mild: &crate::vehicle::Matter) {
    let shell = canopy();
    let facing = |p: Vec3| (screen(p.x, p.y) + p.z).abs();
    let front = |p: Vec3| {
        let (y, h) = (p.x.abs(), p.y);
        (y - (flank(h) - 0.052)).max(h - 1.302 + 0.02 * (y / 0.6).powi(2)).max(-p.z - 1.6)
    };
    let rear = |p: Vec3| {
        let q = polygon(Vec2::new(p.x.abs(), p.y), &[Vec2::new(-0.5, 1.03), Vec2::new(0.655, 1.03), Vec2::new(0.550, 1.262), Vec2::new(-0.5, 1.272)], 0.04);
        q.max(2.4 + p.z)
    };
    // door windows, both in one frame of thin bright metal
    let open = [Vec2::new(0.985, 0.90), Vec2::new(1.345, 1.284), Vec2::new(2.395, 1.284), Vec2::new(2.595, 0.955), Vec2::new(2.595, 0.90)];
    let window = |p: Vec3| polygon(Vec2::new(-p.z, p.y), &open, 0.010).max(0.45 - p.x.abs());
    let _ = facing;
    let base = shell.keep(|p| 0.933 - p.y).drop(front).drop(rear).drop(window);
    b.stage = 2;
    // the skin reaches down past the rear window to the quarters
    let foot = |p: Vec3| {
        let u = -p.z;
        if u < 1.4 { 0.95 + 0.0 * u - p.y } else { 0.936 - p.y }
    };
    b.sheet("roof", base.keep(foot).hem(0.003, 0.014, |p| p.x.abs() > 1e-4).both(), Finish::Paint, 0.9, 26.0, mild);
    b.stage = 5;
    let screen_glass = shell.keep(|p| 0.945 - p.y).keep(front);
    let rear_glass = shell.keep(rear);
    b.sheet("windscreen", screen_glass.clone().offset(-0.003).both(), Finish::Glass, 6.0, 15.0, &laminated());
    b.sheet("rear window", rear_glass.clone().offset(-0.003).both(), Finish::Pane, 6.0, 11.0, &toughened());
    let edge = |m: &Mesh, n: usize| {
        let l = m.loops().into_iter().max_by_key(|l| l.0.len()).map(|l| l.0.iter().map(|&i| m.points[i as usize]).collect::<Vec<_>>()).unwrap_or_default();
        resample(&l, n)
    };
    for (name, g) in [("windscreen moulding", &screen_glass), ("rear window moulding", &rear_glass)] {
        let g = g.both();
        b.rides(name, Mesh::sweep(&edge(&g, 420), &ellipse(0.009, 0.006, 14), true, true, |_| Vec3::Y, |_| 1.0), Finish::Chrome, 1.1, "roof");
    }
    b.stage = 6;
    let frames = [
        ("front door", 0.0, DOORS[1] - 0.012, 4.5),
        ("rear door", DOORS[1] + 0.012, 9.0, 4.2),
    ];
    for (n, a, z, kg) in frames {
        let pane = shell.keep(|p| (window(p) + 0.007).max(band(a, z, -p.z)).max(0.915 - p.y));
        let on = format!("{n} ~");
        b.sheet(&format!("{n} glass ~"), pane.clone().offset(-0.008), Finish::Pane, 6.0, kg, &toughened());
        let mut f = Mesh::sweep(&edge(&pane, 260), &ellipse(0.0095, 0.0075, 12), true, true, |_| Vec3::X, |_| 1.0);
        if a == 0.0 {
            // the little window that turns
            f.add(&Mesh::tube(&[at(1.345, flank(0.925) - 0.004, 0.925), at(1.345, flank(1.282) - 0.004, 1.282)], 0.0075, 12));
        }
        b.caged(&format!("{n} window frame ~"), f, Mesh::sweep(&edge(&pane, 60), &[Vec2::new(-0.012, -0.012), Vec2::new(0.012, -0.012), Vec2::new(0.012, 0.012), Vec2::new(-0.012, 0.012)], true, true, |_| Vec3::X, |_| 1.0), Finish::Chrome, 1.0, 1.8, &metal(2.2e8, 3.6e8, 0.6));
        b.weld(&format!("{n} glass ~"), &format!("{n} window frame ~"), 0.03, 0.06, 1.6);
        b.weld(&format!("{n} window frame ~"), &on, 0.045, 0.05, 5.0);
    }
    b.stage = 2;
    // drip rail over the doors
    let rail: Vec<Vec3> = path(&[at(0.985, flank(0.955) + 0.004, 0.955), at(1.16, flank(1.14) + 0.004, 1.14), at(1.315, flank(1.292) + 0.004, 1.292), at(1.42, flank(1.306) + 0.004, 1.306), at(1.9, flank(1.312) + 0.004, 1.312), at(2.36, flank(1.304) + 0.004, 1.304), at(2.47, flank(1.21) + 0.002, 1.21), at(2.62, flank(0.96) + 0.002, 0.96)], 0.01).into_iter().map(|p| inside_by(p + Vec3::X * 0.02, -0.002)).collect();
    b.rides("drip rail ~", Mesh::sweep(&rail, &ellipse(0.0065, 0.005, 12), true, false, |_| Vec3::X, |_| 1.0), Finish::Chrome, 0.4, "roof");
}

/// Grille, lamps, bumpers and the rest of the bright work.
fn face(b: &mut Bench) {
    let bar = metal(3.1e8, 4.7e8, 0.6);
    let cast = metal(2.4e8, 2.8e8, 0.06);
    b.stage = 8;
    // grille: fine bars in a frame, set back under the lip
    let (lo, hi, wide) = (0.572, 0.752, 0.828);
    let mut g = Mesh::default();
    let flat = |h: f32, d: f32, z: f32, r: f32| {
        let l: Vec<Vec3> = (0..=40).map(|i| bend(-0.838 + d, z * (i as f32 / 20.0 - 1.0), h)).collect();
        Mesh::sweep(&l, &ellipse(0.011, r, 10), true, false, |_| Vec3::Y, |_| 1.0)
    };
    for i in 0..9 {
        g.add(&flat(lo + (hi - lo) * (i as f32 + 0.5) / 9.0, 0.0, wide, 0.0036));
    }
    for i in 0..10 {
        g.add(&flat(lo + (hi - lo) * i as f32 / 9.0, 0.016, wide, 0.0014));
    }
    for y in [-0.30f32, 0.0, 0.30, -0.60, 0.60] {
        g.add(&boxed(bend(-0.832, y, 0.5 * (lo + hi)), [0.004, 0.5 * (hi - lo), 0.013], 0.002));
    }
    let round: Vec<Vec3> = {
        let mut v = vec![];
        for i in 0..=40 {
            v.push(bend(-0.846, -wide + 2.0 * wide * i as f32 / 40.0, lo - 0.004));
        }
        for i in 0..=40 {
            v.push(bend(-0.846, wide - 2.0 * wide * i as f32 / 40.0, hi + 0.004));
        }
        v
    };
    let frame = Mesh::sweep(&resample(&round, 500), &ellipse(0.009, 0.007, 12), true, true, |_| Vec3::Z, |_| 1.0);
    let plate = |u: f32, a: f32, z: f32, y: f32, n: usize| Mesh::grid(n, 8, move |s, t| bend(u, -y + 2.0 * y * s, a + (z - a) * t));
    b.caged("grille", g.with(&frame), plate(-0.838, lo, hi, wide, 44), Finish::Chrome, 1.3, 5.5, &cast);
    b.sheet("grille backing", plate(-0.795, lo - 0.01, hi + 0.015, 0.86, 44), Finish::Black, 0.9, 4.0, &metal(1.9e8, 3.3e8, 0.5));
    // four lamps, in pairs, each pair in one casting
    for (n, y) in [("outer", 0.735f32), ("inner", 0.558)] {
        let c = bend(-0.838, y, 0.662);
        let f = Vec3::Z;
        b.rides(&format!("{n} lamp ring ~"), turned(c - f * 0.02, f, &[[0.0, 0.0935], [0.040, 0.0915], [0.052, 0.0890], [0.056, 0.0850], [0.054, 0.0810], [0.034, 0.0745], [0.014, 0.0735], [0.0, 0.0735]], 72), Finish::Chrome, 0.45, "grille");
        b.rides(&format!("{n} lamp reflector ~"), Mesh::grid(22, 64, |a, t| {
            let r = 0.0735 * a;
            let (s, k) = (t * TAU).sin_cos();
            c + Vec3::new(r * k, r * s, -0.050 * (1.0 - a * a) + 0.004)
        }), Finish::Mirror, 0.2, "grille");
        b.rides(&format!("{n} lamp bulb ~"), blob(Vec3::new(0.013, 0.009, 0.013)).moved(c - f * 0.016), Finish::Chrome, 0.02, "grille");
        b.rides(&format!("{n} headlamp ~"), Mesh::grid(44, 96, |a, t| {
            let r = 0.0735 * a;
            let (s, k) = (t * TAU).sin_cos();
            let flute = 0.0011 * ((r * k * 460.0).sin() * 0.5 + 0.5) * ease(0.0, 0.008, 0.070 - r);
            c + Vec3::new(r * k, r * s, 0.006 + 0.017 * (1.0 - a * a) + flute)
        }), Finish::LampGlass, 0.45, "grille");
    }
    // lamp that wraps the corner of the wing, ribbed
    let turn = |v: &[[f32; 2]], lo: f32, hi: f32, n: f32, deep: f32, back: bool| {
        let c = Curve::new(v);
        Mesh::grid(46, (n * 10.0) as usize, |s, t| {
            let [u, y] = c.at(c.len() * s);
            let h = lo + (hi - lo) * t;
            let k = deep * (t * n * PI).sin().abs().powf(0.6);
            let y = y + k * ease(0.0, 0.4, s) * if back { 1.0 } else { 1.0 };
            bend(u + k * (1.0 - ease(0.3, 0.7, s)) * if back { 1.0 } else { -1.0 }, y, h)
        })
    };
    let ahead = [[-0.850, 0.838], [-0.856, 0.880], [-0.852, 0.918], [-0.834, 0.940], [-0.790, 0.9475], [-0.708, 0.9560]];
    b.rides("corner lamp ~", turn(&ahead, 0.584, 0.762, 7.0, 0.0045, false), Finish::LampGlass, 0.6, "front wing ~");
    let inside = ahead.map(|p| [p[0] + 0.02, p[1] - 0.02]);
    b.rides("corner lamp reflector ~", turn(&inside, 0.584, 0.762, 7.0, 0.002, false), Finish::Mirror, 0.4, "front wing ~");
    // bumper: a deep blade with a ledge on top, its ends turned round the wings and cut back
    let blade = |plan: &[[f32; 2]], prof: &[[f32; 2]], s: f32| {
        let c = Curve::new(plan);
        let p = Curve::new(prof);
        // plan runs from the middle outward; the profile gives (out, height)
        Mesh::grid(130, 44, |a, t| {
            let k = c.len() * a;
            let [u, y] = c.at(k);
            let ([u0, y0], [u1, y1]) = (c.at(k - 0.004), c.at(k + 0.004));
            let d = Vec2::new(u1 - u0, y1 - y0).normalize();
            let n = Vec2::new(-d.y, d.x) * s;
            let [o, h] = p.at(p.len() * t);
            let shrink = 1.0 - 0.0 * a;
            let v = Vec2::new(u, y) + n * o * shrink;
            at(v.x, if a == 0.0 { 0.0 } else { v.y }, h)
        })
    };
    let nose = [[-0.892, 0.0], [-0.887, 0.35], [-0.872, 0.70], [-0.856, 0.88], [-0.832, 0.945], [-0.790, 0.968], [-0.710, 0.976], [-0.628, 0.980]];
    let prof = [[-0.055, 0.572], [-0.030, 0.576], [-0.004, 0.572], [0.010, 0.556], [0.009, 0.538], [-0.004, 0.518], [-0.013, 0.470], [-0.014, 0.400], [-0.018, 0.345], [-0.034, 0.312], [-0.056, 0.302]];
    let slant = |m: Mesh, u: f32, s: f32| m.keep(move |p| s * (-p.z - u + s * 0.25 * (0.60 - p.y)));
    let front = slant(blade(&nose, &prof, 1.0), -0.632, 1.0);
    // the ends stand taller and prouder than the middle, like a clenched fist
    let front = front.map(|p| {
        let k = ease(0.845, 0.885, p.x);
        let q = Vec3::new(p.x, 0.57 + (p.y - 0.57) * (1.0 + 0.09 * k), p.z);
        q + Vec3::new(0.35, 0.0, 1.0) * (0.013 * k * ease(-0.70, -0.80, -p.z))
    });
    b.sheet("front bumper", front.both().hem(0.003, 0.006, |_| true), Finish::Chrome, 2.8, 25.0, &bar);
    b.sheet("front valance", Mesh::grid(60, 10, |s, t| bend(-0.79 + 0.12 * t, -0.90 + 1.80 * s, 0.46 - 0.16 * t - 0.02 * (t * PI).sin())), Finish::Paint, 0.9, 3.5, &metal(1.95e8, 3.3e8, 0.75));
    b.rides("front plate", boxed(at(-0.906, 0.0, 0.435), [0.152, 0.076, 0.001], 0.001).with(&boxed(at(-0.9035, 0.0, 0.435), [0.158, 0.082, 0.002], 0.001)), Finish::Black, 0.4, "front bumper");
    // a slim upright ornament
    b.stage = 9;
    let o = at(-0.60, 0.0, 0.9385);
    b.rides("hood ornament", boxed(o + Vec3::Y * 0.044, [0.0022, 0.038, 0.0035], 0.001).with(&boxed(o + Vec3::Y * 0.050, [0.019, 0.0022, 0.0035], 0.001)).with(&Mesh::tube(&resample(&[[-0.012, 0.018], [0.012, 0.018], [0.012, 0.078], [-0.012, 0.078]].map(|q| o + Vec3::new(q[0], q[1], 0.0)), 64).into_iter().chain([o + Vec3::new(-0.012, 0.018, 0.0)]).collect::<Vec<_>>(), 0.0018, 8)), Finish::Chrome, 0.25, "hood");
    b.stage = 6;
    // tail: ribbed red lamps in the ends of the wings
    let behind = [[4.486, 0.838], [4.490, 0.880], [4.484, 0.912], [4.466, 0.930], [4.430, 0.9385], [4.388, 0.944]];
    let shut = |v: &[[f32; 2]], d: f32| v.iter().map(|p| [p[0] - d, p[1] - d]).collect::<Vec<_>>();
    b.rides("tail lamp ~", turn(&shut(&behind, 0.004), 0.648, 0.862, 9.0, 0.004, true), Finish::Red, 0.4, "quarter panel ~");
    let mut ribs = Mesh::default();
    for i in 0..=9 {
        let h = 0.648 + 0.214 * i as f32 / 9.0;
        let c = Curve::new(&behind);
        let l: Vec<Vec3> = (0..=40).map(|k| { let [u, y] = c.at(c.len() * k as f32 / 40.0); bend(u, y, h) }).collect();
        ribs.add(&Mesh::sweep(&l, &ellipse(0.0042, 0.0032, 8), true, false, |_| Vec3::Y, |_| 1.0));
    }
    b.rides("tail lamp housing ~", ribs, Finish::Chrome, 1.6, "quarter panel ~");
    let rear = [[4.500, 0.0], [4.497, 0.40], [4.485, 0.72], [4.470, 0.875], [4.446, 0.938], [4.400, 0.960], [4.330, 0.966], [4.262, 0.968]];
    // two bars with a dark ribbed slot between them
    let prof = [[-0.060, 0.648], [-0.025, 0.650], [0.004, 0.640], [0.010, 0.620], [0.006, 0.596], [-0.004, 0.586], [-0.022, 0.580], [-0.024, 0.520], [-0.004, 0.512], [0.004, 0.496], [0.004, 0.440], [-0.006, 0.400], [-0.030, 0.378], [-0.060, 0.370]];
    let m = blade(&rear, &prof, -1.0).flipped().keep(|p| 4.268 + p.z + 0.25 * (0.62 - p.y)).map(|p| {
        let k = ease(0.845, 0.885, p.x);
        let lean = 0.22 * (0.62 - p.y);
        p + Vec3::new(0.35, 0.0, -1.0) * (0.013 * k * ease(4.33, 4.43, -p.z)) + Vec3::Z * lean
    });
    b.sheet("rear bumper", m.both().hem(0.003, 0.006, |_| true), Finish::Chrome, 2.8, 24.0, &bar);
    let mut slot = Mesh::default();
    for i in 0..6 {
        let h = 0.525 + 0.010 * i as f32;
        let l: Vec<Vec3> = (0..=30).map(|k| at(4.476 - 0.012 * (k as f32 / 15.0 - 1.0).powi(2) - 0.22 * (0.62 - h), 0.80 * (k as f32 / 15.0 - 1.0), h)).collect();
        slot.add(&Mesh::sweep(&l, &ellipse(0.004, 0.0028, 6), true, false, |_| Vec3::Y, |_| 1.0));
    }
    b.rides("rear bumper ribs", slot, Finish::Black, 0.8, "rear bumper");
    b.rides("rear plate", boxed(at(4.497, 0.0, 0.530), [0.152, 0.076, 0.001], 0.001).with(&boxed(at(4.494, 0.0, 0.530), [0.160, 0.084, 0.002], 0.001)), Finish::Black, 0.4, "rear bumper");
    let line: Vec<Vec3> = (0..=60).map(|i| bend(4.476, 0.79 * (i as f32 / 30.0 - 1.0), 0.735)).collect();
    b.rides("tail strip", Mesh::sweep(&line, &ellipse(0.005, 0.011, 12), true, false, |_| Vec3::Y, |_| 1.0).with(&Mesh::sweep(&line.iter().map(|p| *p - Vec3::Y * 0.045 + Vec3::Z * 0.0125).collect::<Vec<_>>(), &ellipse(0.005, 0.008, 12), true, false, |_| Vec3::Y, |_| 1.0)), Finish::Chrome, 0.9, "tail panel");
    // handles that nearly touch over the gap between the doors
    for (n, a, s) in [("front door", 1.690f32, 1.0f32), ("rear door", 1.985, -1.0)] {
        let p = |d: f32, o: f32| Vec3::new(0.9915 + o, 0.818, -(a + s * d));
        let h = path(&[p(-0.100, 0.0), p(-0.090, 0.022), p(-0.05, 0.030), p(0.03, 0.031), p(0.075, 0.028), p(0.092, 0.018), p(0.098, 0.0)], 0.004);
        let grip = Mesh::sweep(&h, &ellipse(0.0065, 0.0115, 18), true, false, |_| Vec3::Y, |t| 0.8 + 0.25 * (t * PI).sin());
        let feet = [-0.095, 0.090].iter().fold(turned(p(0.092, 0.02), Vec3::X, &[[0.0, 0.0145], [0.012, 0.014], [0.015, 0.0]], 24), |m, d| m.with(&blob(Vec3::new(0.008, 0.017, 0.020)).moved(p(*d, 0.0))));
        b.rides(&format!("{n} handle ~"), grip.with(&feet), Finish::Chrome, 0.45, &format!("{n} ~"));
    }
    // mirror on the driver's side, on a stalk
    let m = at(0.905, 0.955, 1.045);
    b.rides("door mirror", boxed(m, [0.060, 0.040, 0.016], 0.013).with(&Mesh::tube(&path(&[at(0.93, 0.925, 0.925), at(0.925, 0.935, 0.975), m - Vec3::Y * 0.02], 0.006), 0.008, 14)).with(&blob(Vec3::new(0.022, 0.010, 0.030)).moved(at(0.93, 0.925, 0.930))), Finish::Chrome, 0.7, "front door left");
    b.stage = 7;
    // wipers, meeting in the middle
    let mut w = Mesh::default();
    for s in [1.0f32, -1.0] {
        let on = |y: f32, h: f32| at(screen(y.abs(), h) - 0.012, y, h + 0.006);
        let (p, q, r) = (on(0.42 * s, 0.945), on(0.16 * s, 0.985), on(0.05 * s, 0.975));
        w.add(&Mesh::tube(&path(&[p, p.lerp(q, 0.5) + Vec3::new(0.0, 0.010, 0.008), q], 0.01), 0.0035, 8));
        w.add(&turned(p - Vec3::Y * 0.02, Vec3::Y, &[[0.0, 0.012], [0.022, 0.011], [0.027, 0.0]], 18));
        let _ = r;
        let l: Vec<Vec3> = (0..=16).map(|i| on((0.36 - 0.42 * i as f32 / 16.0) * s, 0.966 + 0.034 * i as f32 / 16.0)).collect();
        w.add(&Mesh::tube(&l, 0.0042, 6));
    }
    b.rides("wipers", w, Finish::Steel, 0.9, "scuttle panel");
}

/// The welded shell under the skin.
fn shell(b: &mut Bench) {
    let mild = metal(1.95e8, 3.3e8, 0.75);
    let hot = metal(2.45e8, 3.9e8, 0.60);
    let beam = |k: &[Vec3], w: f32, h: f32| {
        let r = 0.012f32.min(w * 0.3);
        let s = [[-w + r, -h], [w - r, -h], [w, -h + r], [w, h - r], [w - r, h], [-w + r, h], [-w, h - r], [-w, -h + r]].map(Vec2::from);
        Mesh::sweep(&path(k, 0.025), &s, true, false, |_| Vec3::Y, |_| 1.0)
    };
    b.stage = 0;
    b.sheet("front rail ~", beam(&[at(-0.70, 0.46, 0.415), at(-0.35, 0.46, 0.405), at(0.10, 0.455, 0.385), at(0.45, 0.45, 0.340), at(0.80, 0.45, 0.265)], 0.046, 0.066), Finish::Under, 2.7, 20.0, &hot);
    b.sheet("front torque box ~", boxed(at(0.80, 0.66, 0.262), [0.17, 0.052, 0.19], 0.012), Finish::Under, 1.8, 8.0, &hot);
    b.sheet("sill ~", beam(&[at(0.62, 0.882, 0.285), at(1.7, 0.882, 0.280), at(2.80, 0.882, 0.285)], 0.055, 0.075), Finish::Under, 1.6, 27.0, &hot);
    b.sheet("rear torque box ~", boxed(at(2.52, 0.66, 0.270), [0.17, 0.052, 0.17], 0.012), Finish::Under, 1.8, 7.5, &hot);
    b.sheet("rear rail ~", beam(&[at(2.44, 0.50, 0.270), at(2.70, 0.50, 0.330), at(2.98, 0.49, 0.500), at(3.20, 0.49, 0.530), at(3.50, 0.49, 0.480), at(3.80, 0.49, 0.420), at(4.30, 0.49, 0.420)], 0.038, 0.052), Finish::Under, 2.0, 16.0, &hot);
    let swage = |x: f32, e: f32| 0.006 * ((x * 26.0).sin() * 3.0).clamp(-1.0, 1.0) * e;
    let floor = |a: f32, z: f32, h: f32| Mesh::grid(((z - a) / 0.022) as usize, 74, move |s, t| {
        let (u, y) = (a + (z - a) * s, -0.835 + 1.67 * t);
        let hump = (0.24 - 0.10 * ease(a, 2.2, u)) * ease(0.21, 0.10, y.abs());
        at(u, y, h + hump + swage(y, ease(0.22, 0.26, y.abs()) * ease(0.82, 0.76, y.abs()) * ease(0.0, 0.05, s) * ease(1.0, 0.95, s)))
    });
    b.sheet("front floor", floor(0.66, 1.80, 0.245), Finish::Under, 1.0, 23.0, &mild);
    b.sheet("rear floor", floor(1.79, 2.60, 0.245).with(&Mesh::grid(8, 74, |s, t| at(2.60 + 0.03 * s, -0.835 + 1.67 * t, 0.245 + 0.215 * s))).weld(6e-3), Finish::Under, 1.0, 19.0, &mild);
    b.sheet("boot floor", Mesh::grid(76, 66, |s, t| {
        let (u, y) = (2.62 + 1.74 * s, -0.72 + 1.44 * t);
        let axle = 0.12 * ease(2.72, 2.95, u) * ease(3.62, 3.38, u);
        at(u, y, 0.468 + axle + swage(y, ease(0.0, 0.05, s) * ease(1.0, 0.95, s)))
    }), Finish::Under, 0.9, 19.0, &mild);
    for (i, u) in [1.08f32, 1.52, 2.10].iter().enumerate() {
        b.sheet(&format!("floor crossmember {}", i + 1), Mesh::grid(60, 6, |s, t| {
            let y = -0.82 + 1.64 * s;
            let hump = (0.24 - 0.10 * ease(0.66, 2.2, *u)) * ease(0.21, 0.10, y.abs());
            at(u + 0.05 * (t * 2.0 - 1.0), y, 0.243 + hump - 0.055 * ease(0.0, 0.2, t) * ease(1.0, 0.8, t))
        }), Finish::Under, 1.4, 5.0, &hot);
    }
    b.sheet("rear crossmember", beam(&[at(3.86, -0.49, 0.415), at(3.86, 0.0, 0.415), at(3.86, 0.49, 0.415)], 0.04, 0.045), Finish::Under, 1.6, 5.5, &hot);
    b.sheet("lower back", Mesh::grid(14, 70, |s, t| {
        let (y, h) = (-0.86 + 1.72 * t, 0.670 - 0.215 * s);
        bend(4.455, y, h)
    }), Finish::Paint, 0.9, 4.0, &mild);
    b.stage = 1;
    let wall = |u: f32, lo: f32, hi: f32, y: f32| Mesh::grid(((hi - lo) / 0.018) as usize, 70, move |s, t| {
        let e = ease(0.0, 0.08, s) * ease(1.0, 0.92, s);
        at(u + 0.007 * ((s * (hi - lo) * 60.0).sin() * 3.0).clamp(-1.0, 1.0) * e, -y + 2.0 * y * t, lo + (hi - lo) * s)
    });
    b.sheet("bulkhead", wall(0.660, 0.245, 0.905, 0.830), Finish::Paint, 1.1, 17.0, &mild);
    b.sheet("scuttle box", beam(&[at(0.79, -0.80, 0.850), at(0.74, -0.4, 0.875), at(0.72, 0.0, 0.880), at(0.74, 0.4, 0.875), at(0.79, 0.80, 0.850)], 0.075, 0.042), Finish::Under, 1.0, 11.0, &mild);
    b.sheet("rear seat wall", wall(2.80, 0.47, 0.935, 0.700), Finish::Under, 0.8, 8.0, &mild);
    b.sheet("parcel shelf", Mesh::grid(16, 60, |s, t| at(2.79 + 0.33 * s, (-0.70 + 1.40 * t) * (1.0 - 0.06 * s), 0.925 + 0.014 * s)), Finish::Carpet, 0.8, 6.0, &mild);
    let post = |k: &[[f32; 3]], w: f32, d: f32| {
        // above the belt they stay clear of the skin outside them
        let l: Vec<Vec3> = k.iter().map(|p| at(p[0], p[1], p[2])).map(|p| if p.y > 0.95 { inside_by(p, 0.012 + w.hypot(d)) } else { p }).collect();
        Mesh::sweep(&path(&l, 0.025), &[[-w, -d], [w, -d], [w, d], [-w, d]].map(Vec2::from), true, false, |_| Vec3::Z, |_| 1.0)
    };
    b.sheet("hinge post ~", post(&[[0.800, 0.870, 0.30], [0.800, 0.875, 0.60], [0.810, 0.855, 0.89]], 0.050, 0.055), Finish::Under, 1.4, 7.5, &hot);
    b.sheet("centre post ~", post(&[[1.838, 0.880, 0.30], [1.838, 0.878, 0.60], [1.838, 0.800, 0.90], [1.838, flank(1.10) - 0.040, 1.10], [1.838, flank(1.30) - 0.045, 1.31]], 0.024, 0.036), Finish::Under, 1.6, 8.5, &hot);
    b.sheet("rear post ~", post(&[[2.735, 0.870, 0.34], [2.745, 0.875, 0.60], [2.745, 0.790, 0.90], [2.64, 0.745, 1.08], [2.46, 0.672, 1.29]], 0.034, 0.055), Finish::Under, 1.4, 10.0, &hot);
    b.sheet("screen pillar ~", post(&[[0.86, 0.825, 0.885], [0.995, 0.800, 0.965], [1.17, 0.738, 1.14], [1.345, 0.680, 1.300]], 0.020, 0.024), Finish::Under, 1.4, 3.0, &hot);
    b.sheet("roof rail ~", post(&[[1.33, 0.672, 1.298], [1.84, 0.670, 1.312], [2.47, 0.665, 1.294]], 0.026, 0.020).map(|p| p), Finish::Under, 1.2, 4.5, &hot);
    let bow = |u: f32, h: f32, w: f32| Mesh::grid(8, 50, move |s, t| {
        let y = -0.66 + 1.32 * t;
        at(u + w * (s * 2.0 - 1.0), y, h - 0.042 * (y / 0.62).powi(2) - 0.022 * (s * PI).sin())
    });
    b.sheet("screen header", bow(1.375, 1.320, 0.045), Finish::Under, 1.2, 3.0, &mild);
    b.sheet("rear header", bow(2.600, 1.318, 0.040), Finish::Under, 1.0, 2.3, &mild);
    b.sheet("roof bow", bow(1.95, 1.355, 0.028), Finish::Under, 0.8, 1.2, &mild);
    // inner arches
    let arch = |u0: f32, y0: f32, y1: f32, rw: f32, h0: f32, rh: f32, top: f32| Mesh::grid(46, 14, move |s, t| {
        let w = s * PI;
        let (c, n) = (w.cos(), w.sin().max(0.0));
        at(u0 - rw * c.signum() * c.abs().powf(0.75), y0 + (y1 - y0) * t, (h0 + rh * n.powf(0.75)).min(top))
    });
    b.sheet("rear wheelhouse ~", arch(3.232, 0.705, 0.972, 0.440, 0.300, 0.420, 0.80).with(&{
        // its inner wall
        Mesh::grid(46, 12, |s, t| {
            let w = s * PI;
            let (c, n) = (w.cos(), w.sin().max(0.0));
            at(3.232 - 0.440 * c.signum() * c.abs().powf(0.75), 0.705, 0.300 + 0.420 * n.powf(0.75) * t)
        })
    }).weld(1e-4), Finish::Under, 0.9, 8.0, &mild);
    b.sheet("apron ~", Mesh::grid(54, 26, |s, t| {
        let u = -0.60 + 1.25 * s;
        // up the side of the engine bay, then out to the wing
        let (y, h) = if t < 0.7 { (0.560 + 0.02 * (t / 0.7), 0.42 + 0.43 * t / 0.7) } else { (0.580 + 0.225 * (t - 0.7) / 0.3, 0.850 + 0.030 * (t - 0.7) / 0.3) };
        at(u, y, h)
    }), Finish::Paint, 1.2, 11.0, &mild);
    // the frame the cooling stands in, and the lid hangs from
    let support = Mesh::grid(28, 80, |s, t| at(-0.640, -0.80 + 1.60 * t, 0.345 + 0.505 * s)).drop(|p| (p.x.abs() - 0.36).max(band(0.395, 0.80, p.y)));
    b.sheet("radiator support", support.hem(0.004, 0.030, |p| p.x.abs() < 0.79), Finish::Paint, 1.4, 10.5, &mild);
    b.sheet("front crossmember", beam(&[at(0.02, -0.46, 0.300), at(0.02, -0.25, 0.235), at(0.02, 0.0, 0.230), at(0.02, 0.25, 0.235), at(0.02, 0.46, 0.300)], 0.10, 0.045), Finish::Under, 3.0, 22.0, &hot);
    b.sheet("gearbox crossmember", beam(&[at(0.98, -0.52, 0.240), at(0.98, 0.0, 0.225), at(0.98, 0.52, 0.240)], 0.05, 0.022), Finish::Under, 2.5, 6.5, &hot);
    b.stage = 8;
    b.sheet("front bumper bracket ~", beam(&[at(-0.858, 0.46, 0.440), at(-0.76, 0.46, 0.430), at(-0.60, 0.46, 0.415)], 0.010, 0.042), Finish::Under, 5.0, 3.5, &hot);
    b.stage = 6;
    b.sheet("rear bumper bracket ~", beam(&[at(4.20, 0.49, 0.425), at(4.32, 0.49, 0.450), at(4.42, 0.49, 0.480)], 0.010, 0.036), Finish::Under, 5.0, 3.5, &hot);
}

/// Everything that turns, burns or steers.
fn works(b: &mut Bench) {
    b.stage = 4;
    let m = |p: Vec3| Vec3::new(-p.x, p.y, p.z);
    // an iron vee-eight, leaning on its two heads
    let mid = 0.03;
    let o = |du: f32, y: f32, h: f32| at(mid + du, y, h);
    b.lump("engine block", boxed(o(0.0, 0.0, 0.46), [0.150, 0.155, 0.300], 0.03).with(&boxed(o(0.02, 0.0, 0.275), [0.135, 0.050, 0.27], 0.03)).with(&turned(o(-0.31, 0.0, 0.44), Vec3::Z, &[[0.0, 0.10], [0.05, 0.10], [0.055, 0.085], [0.09, 0.085], [0.09, 0.0]], 40)), Finish::Iron, 245.0, "engine");
    for (n, s) in [("left", 1.0f32), ("right", -1.0)] {
        let q = Quat::from_rotation_z(-s * 0.70);
        let c = |along: f32, up: f32, du: f32| o(du, 0.0, 0.46) + q * Vec3::new(along, up, 0.0);
        b.lump(&format!("cylinder head {n}"), boxed(Vec3::ZERO, [0.095, 0.060, 0.285], 0.012).turned(q).moved(c(0.0, 0.255, 0.0)), Finish::Iron, 36.0, "engine");
        let cover = Mesh::grid(40, 26, |a, t| {
            let (p, w) = (a * 2.0 - 1.0, t * 2.0 - 1.0);
            let e = (1.0 - p.abs().powi(12)).max(0.0).powf(0.4) * (1.0 - w.abs().powi(6)).max(0.0).powf(0.4);
            Vec3::new(0.080 * w, 0.058 * e + 0.0025 * ((p * 40.0).sin() * 3.0).clamp(-1.0, 1.0) * ease(0.7, 0.5, w.abs()) * ease(0.9, 0.8, p.abs()), 0.275 * p)
        });
        b.lump(&format!("rocker cover {n}"), cover.turned(q).moved(c(0.0, 0.314, 0.0)), Finish::Paint, 2.0, "engine");
        let mut ex = Mesh::default();
        for i in 0..4 {
            let u = -0.21 + 0.14 * i as f32;
            ex.add(&Mesh::tube(&path(&[c(s * 0.09, 0.235, u), c(s * 0.14, 0.215, u), c(s * 0.155, 0.17, u + 0.03)], 0.01), 0.022, 14));
        }
        ex.add(&Mesh::sweep(&path(&[c(s * 0.155, 0.165, -0.24), c(s * 0.155, 0.165, 0.24), c(s * 0.10, 0.05, 0.36)], 0.012), &ellipse(0.029, 0.029, 18), true, false, |_| Vec3::X, bullet));
        b.lump(&format!("exhaust manifold {n}"), ex, Finish::Iron, 9.0, "engine");
    }
    let mut inlet = boxed(o(0.0, 0.0, 0.665), [0.085, 0.030, 0.20], 0.015).with(&boxed(o(0.0, 0.0, 0.715), [0.085, 0.030, 0.095], 0.01));
    for i in 0..4 {
        for s in [1.0f32, -1.0] {
            let u = -0.20 + 0.133 * i as f32;
            inlet.add(&Mesh::tube(&path(&[o(u * 0.4, s * 0.05, 0.675), o(u, s * 0.11, 0.675), o(u, s * 0.155, 0.645)], 0.01), 0.026, 14));
        }
    }
    b.lump("inlet manifold", inlet, Finish::Iron, 26.0, "engine");
    b.lump("air cleaner", turned(o(-0.02, 0.0, 0.752), Vec3::Y, &[[0.0, 0.0], [0.0, 0.10], [0.006, 0.195], [0.014, 0.205], [0.070, 0.205], [0.078, 0.198], [0.084, 0.150], [0.090, 0.030], [0.104, 0.012], [0.106, 0.0]], 72), Finish::Paint, 2.8, "engine");
    b.lump("alternator", turned(o(-0.30, 0.235, 0.56), -Vec3::Z, &[[0.0, 0.0], [0.0, 0.045], [0.02, 0.045], [0.025, 0.075], [0.13, 0.075], [0.15, 0.05], [0.15, 0.0]], 32), Finish::Alloy, 8.0, "engine");
    b.lump("steering pump", turned(o(-0.30, 0.26, 0.36), -Vec3::Z, &[[0.0, 0.0], [0.0, 0.065], [0.03, 0.065], [0.03, 0.05], [0.14, 0.05], [0.14, 0.0]], 32), Finish::Iron, 6.0, "engine");
    b.lump("cooling compressor", boxed(o(-0.20, -0.255, 0.60), [0.065, 0.075, 0.105], 0.02).with(&turned(o(-0.305, -0.255, 0.60), Vec3::Z, &[[0.0, 0.0], [0.0, 0.080], [0.035, 0.080], [0.035, 0.0]], 32)), Finish::Black, 19.0, "engine");
    let belt = |k: &[(f32, f32, f32)], u: f32| {
        // a loop round the outsides of the pulleys
        let mut pts = vec![];
        for &(y, h, r) in k {
            for i in 0..24 {
                let a = i as f32 / 24.0 * TAU;
                pts.push(Vec2::new(y + r * a.cos(), h + r * a.sin()));
            }
        }
        // hull, walked with the hand on the wall
        let mut at_ = pts.iter().copied().min_by(|a, b| a.x.total_cmp(&b.x)).unwrap_or_default();
        let first = at_;
        let mut hull = vec![];
        for _ in 0..200 {
            hull.push(at_);
            let mut next = pts[0];
            for p in &pts {
                if next == at_ || (next - at_).perp_dot(*p - at_) < 0.0 {
                    next = *p;
                }
            }
            at_ = next;
            if at_ == first {
                break;
            }
        }
        let l: Vec<Vec3> = hull.iter().map(|p| o(u, p.x, p.y)).collect();
        Mesh::sweep(&resample(&l, 160), &ellipse(0.0065, 0.004, 8), true, true, |_| Vec3::Z, |_| 1.0)
    };
    b.inner("belts", belt(&[(0.0, 0.44, 0.085), (0.235, 0.56, 0.045), (0.26, 0.36, 0.065)], -0.385).with(&belt(&[(0.0, 0.44, 0.085), (-0.255, 0.60, 0.080)], -0.400)), Finish::Rubber, 0.6, "engine");
    b.lump("gearbox", turned(at(0.33, 0.0, 0.42), -Vec3::Z, &[[0.0, 0.0], [0.0, 0.195], [0.10, 0.190], [0.20, 0.150], [0.50, 0.125], [0.55, 0.085], [0.80, 0.065], [0.80, 0.0]], 36).with(&boxed(at(0.68, 0.0, 0.30), [0.145, 0.040, 0.17], 0.015)), Finish::Alloy, 123.0, "engine");
    let mut fan = turned(at(-0.44, 0.0, 0.565), -Vec3::Z, &[[0.0, 0.0], [0.0, 0.055], [0.06, 0.060], [0.09, 0.03], [0.09, 0.0]], 28);
    for i in 0..5 {
        fan.add(&Mesh::grid(8, 6, |a, t| Vec3::new((t - 0.5) * 0.10, 0.05 + 0.175 * a, (t - 0.5) * 0.05)).thick(0.0018).turned(Quat::from_rotation_z(i as f32 * TAU / 5.0)).moved(at(-0.455, 0.0, 0.565)));
    }
    b.inner("fan", fan, Finish::Steel, 3.4, "engine");
    // cooling
    let mut fins = boxed(at(-0.575, 0.0, 0.590), [0.350, 0.205, 0.022], 0.006);
    for i in 0..58 {
        fins.add(&boxed(at(-0.575, 0.0, 0.400 + 0.0066 * i as f32), [0.345, 0.0006, 0.029], 0.0003));
    }
    for s in [1.0, -1.0] {
        fins.add(&boxed(at(-0.575, 0.375 * s, 0.590), [0.030, 0.215, 0.032], 0.012));
    }
    b.caged("radiator", fins, boxed(at(-0.575, 0.0, 0.590), [0.400, 0.210, 0.024], 0.018), Finish::Black, 1.2, 24.0, &metal(1.0e8, 2.0e8, 0.4));
    b.rides("radiator hoses", Mesh::tube(&path(&[at(-0.55, 0.34, 0.74), at(-0.44, 0.30, 0.76), at(-0.30, 0.12, 0.70)], 0.01), 0.022, 16).with(&Mesh::tube(&path(&[at(-0.55, -0.34, 0.44), at(-0.42, -0.26, 0.42), at(-0.30, -0.12, 0.48)], 0.01), 0.024, 16)), Finish::Rubber, 3.0, "radiator");
    b.lump("battery", boxed(at(-0.42, -0.45, 0.70), [0.085, 0.105, 0.150], 0.008).with(&boxed(at(-0.42, -0.45, 0.585), [0.095, 0.010, 0.165], 0.004)), Finish::Black, 28.0, "battery");
    b.lump("brake booster", turned(at(0.655, 0.40, 0.70), Vec3::Z, &[[0.0, 0.0], [0.0, 0.135], [0.05, 0.142], [0.06, 0.142], [0.12, 0.110], [0.135, 0.05], [0.15, 0.036], [0.31, 0.034], [0.31, 0.0]], 44), Finish::Black, 9.0, "brake booster");
    b.lump("heater box", boxed(at(0.61, -0.33, 0.66), [0.24, 0.125, 0.055], 0.02).with(&turned(at(0.60, -0.40, 0.62), Vec3::Z, &[[0.0, 0.0], [0.0, 0.095], [0.10, 0.09], [0.11, 0.0]], 32)), Finish::Black, 19.0, "heater box");
    // front legs
    let hub = at(0.0, TRACK * 0.5 - 0.085, TYRE.hub);
    let (up, lo) = (hub + Vec3::new(-0.055, 0.150, 0.0), hub + Vec3::new(-0.050, -0.120, 0.0));
    b.stage = 3;
    b.lump("upper arm ~", rod(at(-0.09, 0.50, 0.525), up, 0.016).with(&rod(at(0.11, 0.50, 0.515), up, 0.016)).with(&rod(at(-0.12, 0.50, 0.525), at(0.14, 0.50, 0.515), 0.018)), Finish::Black, 3.6, "front ~ corner");
    b.lump("lower arm ~", rod(at(0.02, 0.36, 0.270), lo, 0.022).with(&rod(at(0.36, 0.42, 0.290), lo, 0.013)), Finish::Black, 8.0, "front ~ corner");
    b.inner("steering knuckle ~", Mesh::tube(&path(&[lo, hub - Vec3::X * 0.055, up], 0.01), 0.023, 14).with(&rod(hub - Vec3::X * 0.06, hub + Vec3::X * 0.07, 0.032)), Finish::Iron, 10.0, "front ~ corner");
    let (p, q) = (lo + Vec3::new(-0.10, 0.03, 0.0), at(0.0, 0.545, 0.80));
    b.inner("front spring ~", coil(up + Vec3::new(-0.05, 0.02, 0.0), q, 0.062, 0.0085, 6.0), Finish::Black, 8.5, "front ~ corner");
    b.inner("front damper ~", rod(p, p.lerp(q, 0.55), 0.026).with(&rod(p, q, 0.009)), Finish::Black, 2.0, "front ~ corner");
    let to = at(0.0, TRACK * 0.5, TYRE.hub);
    b.inner("front brake ~", turned(to + Vec3::X * -0.085, Vec3::X, &[[0.0, 0.05], [0.0, 0.1505], [0.0125, 0.1505], [0.0125, 0.140], [0.0195, 0.140], [0.0195, 0.1505], [0.032, 0.1505], [0.032, 0.075], [0.06, 0.07], [0.06, 0.0]], 72).with(&boxed(to + Vec3::new(-0.07, 0.03, -0.125), [0.045, 0.075, 0.035], 0.012)), Finish::Iron, 21.0, "front ~ corner");
    b.lump("steering box", boxed(at(0.20, 0.36, 0.42), [0.050, 0.060, 0.11], 0.02).with(&rod(at(0.24, 0.34, 0.27), at(0.24, -0.34, 0.27), 0.013)).with(&rod(at(0.24, 0.34, 0.27), hub + Vec3::new(-0.05, -0.07, -0.13), 0.011)).with(&rod(at(0.24, -0.34, 0.27), m(hub) + Vec3::new(0.05, -0.07, -0.13), 0.011)), Finish::Iron, 25.0, "steering box");
    b.inner("anti-roll bar ~", Mesh::tube(&path(&[at(-0.28, 0.0, 0.265), at(-0.28, 0.42, 0.265), at(-0.24, 0.52, 0.265), at(-0.04, 0.60, 0.240)], 0.015), 0.010, 12), Finish::Black, 3.0, "front ~ corner");
    // live axle on leaves
    let r = at(WHEELBASE, 0.0, TYRE.hub);
    b.lump("rear axle", rod(r - Vec3::X * 0.70, r + Vec3::X * 0.70, 0.040).with(&blob(Vec3::new(0.155, 0.145, 0.150)).moved(r)).with(&turned(r + Vec3::Z * 0.10, Vec3::Z, &[[0.0, 0.10], [0.08, 0.065], [0.17, 0.050], [0.18, 0.0]], 28)), Finish::Black, 100.0, "rear axle");
    // its slip joint runs up inside the gearbox, so it never props the engine off the axle
    b.inner("propeller shaft", rod(at(1.13, 0.0, 0.42), at(2.92, 0.0, 0.345), 0.040), Finish::Under, 15.0, "rear axle");
    let mut leaves = Mesh::default();
    for i in 0..7 {
        let half = 0.72 - 0.095 * i as f32;
        let l: Vec<Vec3> = (0..=30).map(|k| {
            let x = half * (k as f32 / 15.0 - 1.0);
            at(WHEELBASE + x, 0.555, 0.270 - 0.0075 * i as f32 + 0.10 * (x / 0.72).powi(2))
        }).collect();
        leaves.add(&Mesh::sweep(&l, &[[-0.032, -0.0033], [0.032, -0.0033], [0.032, 0.0033], [-0.032, 0.0033]].map(Vec2::from), true, false, |_| Vec3::Y, |_| 1.0));
    }
    b.lump("leaf spring ~", leaves, Finish::Iron, 24.0, "rear axle");
    b.inner("rear damper ~", rod(r + Vec3::new(0.46, -0.05, -0.06), r + Vec3::new(0.38, 0.14, 0.03), 0.026).with(&rod(r + Vec3::new(0.38, 0.14, 0.03), r + Vec3::new(0.32, 0.26, 0.09), 0.009)), Finish::Black, 2.0, "rear axle");
    let end = r + Vec3::X * (REAR_TRACK * 0.5 - 0.09);
    b.inner("rear brake ~", turned(end, Vec3::X, &[[0.0, 0.0], [0.0, 0.150], [0.012, 0.155], [0.085, 0.150], [0.090, 0.135], [0.092, 0.0]], 64), Finish::Iron, 18.0, "rear axle");
    // exhaust, two lines back to the tail
    for (n, s) in [("left", 1.0f32), ("right", -1.0)] {
        let lump = format!("exhaust {n}");
        b.lump(&format!("silencer {n}"), Mesh::sweep(&path(&[at(1.45, 0.31 * s, 0.205), at(2.20, 0.31 * s, 0.205)], 0.02), &ellipse(0.085, 0.045, 32), true, false, |_| Vec3::Y, |t| if !(0.02..0.98).contains(&t) { 0.55 } else { 1.0 }), Finish::Steel, 9.0, &lump);
        b.lump(&format!("exhaust pipe {n}"), Mesh::tube(&path(&[at(0.42, 0.20 * s, 0.42), at(0.62, 0.24 * s, 0.24), at(1.0, 0.30 * s, 0.200), at(1.46, 0.31 * s, 0.205)], 0.012), 0.027, 18), Finish::Steel, 4.5, &lump);
        b.lump(&format!("tail pipe {n}"), Mesh::tube(&path(&[at(2.19, 0.31 * s, 0.205), at(2.60, 0.36 * s, 0.24), at(2.95, 0.38 * s, 0.440), at(3.20, 0.38 * s, 0.470), at(3.48, 0.42 * s, 0.36), at(3.90, 0.60 * s, 0.305), at(4.30, 0.62 * s, 0.290)], 0.012), 0.025, 18), Finish::Steel, 4.5, &lump);
    }
    b.lump("fuel tank", boxed(at(3.98, 0.0, 0.375), [0.40, 0.055, 0.26], 0.03).with(&Mesh::tube(&path(&[at(3.9, 0.40, 0.42), at(3.70, 0.62, 0.55), at(3.63, 0.90, 0.78)], 0.015), 0.024, 16)), Finish::Black, 62.0, "fuel tank");
    // wheels
    let tyre = TYRE.mesh();
    let white = TYRE.band(0.236, 0.272);
    let (rim, cover) = wheel();
    let away = |to: Vec3, m: &Mesh| m.clone().moved(to);
    b.stage = 9;
    for (axle, u, t, group) in [("front", 0.0, TRACK, "front ~ corner"), ("rear", WHEELBASE, REAR_TRACK, "rear axle")] {
        let to = at(u, t * 0.5, TYRE.hub);
        b.lump(&format!("{axle} tyre ~"), away(to, &tyre), Finish::Tyre, 16.0, group);
        b.inner(&format!("{axle} tyre band ~"), away(to, &white), Finish::White, 0.0, group);
        b.inner(&format!("{axle} wheel ~"), away(to, &rim), Finish::Paint, 12.5, group);
        b.inner(&format!("{axle} wheel cover ~"), away(to, &cover), Finish::Chrome, 1.3, group);
    }
    b.stage = 5;
    b.lump("spare wheel", tyre.with(&rim).turned(Quat::from_rotation_z(PI * 0.5)).moved(at(3.25, 0.0, 0.71)), Finish::Tyre, 27.0, "spare wheel");
}

/// Pressed wheel and the bright cover over it, hub at the origin, outside +x.
fn wheel() -> (Mesh, Mesh) {
    let v = |p: &[[f32; 2]]| p.iter().map(|p| Vec2::from(*p)).collect::<Vec<_>>();
    let rim = Mesh::lathe(&v(&[
        [0.088, 0.2090], [0.091, 0.2115], [0.090, 0.2145], [0.086, 0.2150], [0.082, 0.2120], [0.080, 0.2040], [0.076, 0.1965], [0.050, 0.1940], [0.042, 0.1880], [0.036, 0.1780], [0.028, 0.1750],
        [-0.030, 0.1750], [-0.045, 0.1880], [-0.055, 0.1940], [-0.076, 0.1965], [-0.080, 0.2040], [-0.082, 0.2120], [-0.086, 0.2150], [-0.090, 0.2145], [-0.091, 0.2115], [-0.088, 0.2090],
        [-0.078, 0.1935], [-0.056, 0.1910], [-0.046, 0.1850], [-0.031, 0.1720], [0.010, 0.1720], [0.016, 0.1500], [0.030, 0.1250], [0.026, 0.0900], [0.008, 0.0700], [0.008, 0.0],
    ]), 120).with(&Mesh::lathe(&v(&[[0.028, 0.1725], [0.036, 0.1755], [0.044, 0.1850], [0.052, 0.1910], [0.078, 0.1935], [0.088, 0.2090]]), 120));
    let line = Curve::new(&[[0.092, 0.2060], [0.095, 0.2020], [0.090, 0.1960], [0.084, 0.1880], [0.082, 0.1800], [0.0835, 0.1500], [0.080, 0.1180], [0.079, 0.1130], [0.090, 0.1060], [0.103, 0.0900], [0.110, 0.0600], [0.112, 0.0300], [0.1125, 0.0002]]);
    let cover = Mesh::grid(90, 432, |a, t| {
        let [x, r] = line.at(line.len() * a);
        // fine flutes round the middle ring
        let k = ((t * 72.0).fract() - 0.5).abs() * 2.0;
        let x = x + 0.0045 * ease(0.15, 0.6, k) * ease(0.1165, 0.1230, r) * ease(0.1815, 0.1740, r);
        let (s, c) = (t * TAU).sin_cos();
        Vec3::new(x, r * c, r * s)
    });
    (rim, cover)
}

/// Seats, dash and lining.
fn inside(b: &mut Bench) {
    let mild = metal(1.9e8, 3.2e8, 0.6);
    // a bench: pleated cushion and back, rolled at the edges, split in the middle
    let bench = |u: f32, h: f32, deep: f32, tall: f32, wide: f32| {
        let pleat = |y: f32| {
            let k = (y.abs() - 0.5 * wide).abs() / (0.5 * wide);
            0.0045 * (y * PI / 0.045).cos().abs() * ease(0.86, 0.78, k) + 0.020 * ease(0.74, 0.92, k)
        };
        let round = |p: f32, n: f32| (1.0 - p.abs().powf(n)).max(0.0).powf(0.35);
        let cushion = Mesh::grid(46, 170, |a, t| {
            let (p, y) = (a * 2.0 - 1.0, (t * 2.0 - 1.0) * wide);
            let e = round(p, 6.0) * round(y / wide, 26.0);
            at(u + 0.5 * deep * p, y, h - 0.15 + (0.150 + pleat(y) * ease(0.9, 0.7, p.abs()) - 0.022 * p) * e)
        });
        let back = Mesh::grid(50, 170, |a, t| {
            let (p, y) = (a * 2.0 - 1.0, (t * 2.0 - 1.0) * wide * (1.0 - 0.02 * a));
            let e = round(p, 7.0) * round(y / wide, 26.0);
            at(u + 0.5 * deep + 0.02 + 0.17 * a - (0.115 + pleat(y) * ease(0.9, 0.7, p.abs())) * e, y, h - 0.02 + tall * a)
        });
        let shell = Mesh::grid(20, 60, |a, t| at(u + 0.5 * deep + 0.022 + 0.17 * a, (t * 2.0 - 1.0) * wide * (1.0 - 0.02 * a), h - 0.02 + tall * a));
        (cushion, back.with(&shell))
    };
    b.stage = 5;
    for (n, u, h, tall, wide, kg) in [("front seat", 1.52f32, 0.545f32, 0.50f32, 0.735f32, 24.0f32), ("rear seat", 2.44, 0.555, 0.46, 0.700, 16.0)] {
        let (c, k) = bench(u, h, 0.52, tall, wide);
        b.lump(&format!("{n} cushion"), c, Finish::Leather, kg, n);
        b.lump(&format!("{n} back"), k, Finish::Leather, kg, n);
    }
    let lie = |a: f32, z: f32| Mesh::grid(60, 66, move |s, t| {
        let (u, y) = (a + (z - a) * s, -0.82 + 1.64 * t);
        at(u, y, 0.262 + (0.24 - 0.10 * ease(0.66, 2.2, u)) * ease(0.23, 0.11, y.abs()))
    });
    b.rides("front carpet", lie(0.70, 1.79), Finish::Carpet, 24.0, "front floor");
    b.rides("rear carpet", lie(1.80, 2.58), Finish::Carpet, 20.0, "rear floor");
    b.stage = 6;
    for (n, a, z) in [("front door", 0.92f32, 1.80f32), ("rear door", 1.88, 2.62)] {
        let casing = Mesh::grid(50, 40, |s, t| {
            let (u, h) = (a + (z - a) * s, 0.31 + 0.595 * t);
            let rest = 0.045 * ease(0.60, 0.64, t) * ease(0.76, 0.71, t) * ease(0.10, 0.2, s) * ease(0.95, 0.85, s);
            let pleat = 0.003 * (u * PI / 0.045).cos().abs() * ease(0.80, 0.84, t) * ease(0.99, 0.95, t);
            at(u, 0.858 - 0.020 * ease(0.8, 1.0, t) - rest - pleat, h)
        });
        b.sheet(&format!("{n} casing ~"), casing, Finish::Leather, 1.2, 7.0, &mild);
        b.weld(&format!("{n} casing ~"), &format!("{n} ~"), 0.17, 0.10, 3.0);
    }
    b.stage = 5;
    // dash: a long level band
    let dash = Curve::new(&[[0.80, 0.915], [0.86, 0.928], [0.945, 0.920], [0.980, 0.900], [0.985, 0.875], [0.965, 0.862], [0.950, 0.850], [0.948, 0.760], [0.965, 0.748], [0.968, 0.715], [0.930, 0.690], [0.85, 0.680]]);
    b.sheet("dash", Mesh::grid(44, 100, |s, t| {
        let [u, h] = dash.at(dash.len() * s);
        let y = -0.80 + 1.60 * t;
        at(u + 0.055 * (y / 0.8).powi(2), y, h - 0.012 * (y / 0.8).powi(2))
    }), Finish::Black, 1.0, 21.0, &mild);
    let on = |y: f32, h: f32, d: f32| at(0.949 + 0.055 * (y / 0.8f32).powi(2) + d, y, h);
    b.rides("dash veneer", Mesh::grid(6, 90, |s, t| on(-0.76 + 1.52 * t, 0.762 + 0.072 * s, 0.003)), Finish::Wood, 1.2, "dash");
    let mut bright = Mesh::default();
    let mut dials = Mesh::default();
    for h in [0.757, 0.839] {
        let l: Vec<Vec3> = (0..=80).map(|i| on(-0.77 + 1.54 * i as f32 / 80.0, h, 0.004)).collect();
        bright.add(&Mesh::sweep(&l, &ellipse(0.004, 0.0035, 8), true, false, |_| Vec3::Y, |_| 1.0));
    }
    for (y, r) in [(0.40f32, 0.036f32), (0.30, 0.030), (0.50, 0.030), (0.21, 0.026), (0.0, 0.028)] {
        let c = on(y, 0.798, 0.004);
        bright.add(&turned(c, -Vec3::Z, &[[0.0, r], [0.009, r], [0.011, r * 0.95], [0.009, r * 0.88]], 40));
        dials.add(&turned(c, -Vec3::Z, &[[0.004, r * 0.9], [0.004, 0.0]], 40));
        bright.add(&rod(c - Vec3::Z * 0.006, c - Vec3::Z * 0.006 + Vec3::new(-0.6, 0.62, 0.0) * r * 0.8, 0.0008));
    }
    for i in 0..6 {
        let c = on(0.10 - 0.05 * i as f32 - 0.05, 0.778, 0.0);
        bright.add(&turned(c, -Vec3::Z, &[[0.0, 0.009], [0.018, 0.008], [0.020, 0.0]], 18));
    }
    for y in [-0.66f32, 0.66, -0.20] {
        for i in 0..5 {
            bright.add(&boxed(on(y, 0.776 + 0.011 * i as f32, 0.006), [0.050, 0.0012, 0.006], 0.001));
        }
    }
    b.rides("dash bright work", bright, Finish::Chrome, 2.5, "dash");
    b.rides("dials", dials, Finish::Dial, 2.5, "dash");
    // wheel: thin rim, horn ring, two spokes
    let axis = Vec3::new(0.0, 0.42, -0.90).normalize();
    let c = at(1.225, 0.40, 0.865);
    let q = Quat::from_rotation_arc(Vec3::X, axis);
    let ring = |r: f32, d: f32, n: usize| (0..n).map(|i| { let a = i as f32 / n as f32 * TAU; c + axis * d + q * Vec3::new(0.0, r * a.cos(), r * a.sin()) }).collect::<Vec<_>>();
    b.lump("steering wheel", Mesh::sweep(&ring(0.200, 0.0, 120), &ellipse(0.0105, 0.0125, 16), true, true, |_| axis, |_| 1.0).with(&turned(c - axis * 0.075, axis, &[[0.0, 0.0], [0.0, 0.032], [0.05, 0.046], [0.065, 0.042], [0.072, 0.02], [0.073, 0.0]], 40)), Finish::Black, 2.6, "steering wheel");
    let mut horn = Mesh::sweep(&ring(0.128, -0.012, 90), &ellipse(0.0035, 0.0035, 10), true, true, |_| axis, |_| 1.0);
    let out = axis.cross(Vec3::Y).normalize();
    for s in [1.0, -1.0] {
        horn.add(&Mesh::tube(&path(&[c - axis * 0.03 + out * s * 0.03, c - axis * 0.025 + out * s * 0.11, c + out * s * 0.196], 0.01), 0.010, 12));
    }
    b.inner("horn ring", horn, Finish::Chrome, 0.8, "steering wheel");
    b.lump("steering column", rod(c - axis * 0.07, at(0.68, 0.40, 0.610), 0.024).with(&rod(at(0.68, 0.40, 0.610), at(0.24, 0.36, 0.440), 0.011)), Finish::Black, 8.0, "steering wheel");
    b.rides("mirror", boxed(at(1.24, 0.0, 1.235), [0.120, 0.028, 0.008], 0.007).with(&rod(at(1.25, 0.0, 1.245), at(1.31, 0.0, 1.318), 0.005)), Finish::Chrome, 0.4, "roof");
    b.rides("headlining", Mesh::grid(50, 50, |s, t| {
        let (u, y) = (1.40 + 1.16 * s, -0.63 + 1.26 * t);
        at(u, y, 1.330 - 0.040 * (y / 0.62).powi(2) - 0.02 * ((u - 1.9) / 0.6).powi(2))
    }), Finish::Lining, 2.5, "roof");
}

/// How it all holds together.
fn joints(b: &mut Bench) {
    // underbody: long rows of spot welds
    for (x, y, reach, kn) in [
        ("front rail ~", "front torque box ~", 0.16, 12.0), ("front rail ~", "front floor", 0.09, 9.0), ("front rail ~", "bulkhead", 0.07, 10.0), ("front torque box ~", "sill ~", 0.06, 12.0), ("front torque box ~", "front floor", 0.09, 9.0),
        ("rear torque box ~", "sill ~", 0.06, 12.0), ("rear torque box ~", "rear floor", 0.09, 9.0), ("rear torque box ~", "rear rail ~", 0.06, 12.0), ("rear rail ~", "boot floor", 0.09, 9.0), ("rear rail ~", "rear floor", 0.08, 9.0),
        ("sill ~", "front floor", 0.07, 9.0), ("sill ~", "rear floor", 0.07, 9.0), ("front floor", "rear floor", 0.03, 7.0), ("front floor", "bulkhead", 0.04, 8.0), ("boot floor", "rear floor", 0.05, 7.0),
        ("floor crossmember 1", "front floor", 0.02, 7.0), ("floor crossmember 2", "front floor", 0.02, 7.0), ("floor crossmember 3", "rear floor", 0.02, 7.0), ("rear crossmember", "rear rail ~", 0.05, 10.0),
        ("rear seat wall", "boot floor", 0.07, 7.0), ("rear seat wall", "parcel shelf", 0.03, 6.0), ("scuttle box", "bulkhead", 0.06, 8.0), ("scuttle box", "scuttle panel", 0.07, 7.0),
        ("hinge post ~", "sill ~", 0.07, 11.0), ("hinge post ~", "bulkhead", 0.10, 9.0), ("hinge post ~", "scuttle box", 0.08, 10.0), ("centre post ~", "sill ~", 0.06, 11.0), ("centre post ~", "roof rail ~", 0.05, 9.0),
        ("rear post ~", "sill ~", 0.09, 11.0), ("rear post ~", "roof rail ~", 0.06, 9.0), ("rear post ~", "quarter panel ~", 0.09, 8.0), ("rear post ~", "roof", 0.08, 7.0), ("rear post ~", "parcel shelf", 0.13, 7.0), ("rear post ~", "rear wheelhouse ~", 0.11, 8.0),
        ("screen pillar ~", "hinge post ~", 0.07, 10.0), ("screen pillar ~", "scuttle box", 0.09, 9.0), ("screen pillar ~", "roof", 0.06, 7.0), ("screen pillar ~", "roof rail ~", 0.05, 9.0), ("screen pillar ~", "screen header", 0.06, 8.0),
        ("roof rail ~", "roof", 0.06, 7.0), ("roof rail ~", "screen header", 0.06, 7.0), ("roof rail ~", "rear header", 0.13, 7.0), ("screen header", "roof", 0.05, 6.0), ("rear header", "roof", 0.05, 6.0), ("roof bow", "roof", 0.05, 2.0), ("roof bow", "roof rail ~", 0.06, 5.0),
        ("quarter panel ~", "roof", 0.05, 7.0), ("quarter panel ~", "tail panel", 0.04, 7.0), ("quarter panel ~", "rear wheelhouse ~", 0.05, 7.0), ("tail panel", "lower back", 0.04, 7.0), ("lower back", "boot floor", 0.07, 7.0), ("lower back", "quarter panel ~", 0.09, 7.0), ("tail panel", "parcel shelf", 0.05, 7.0), ("tail panel", "roof", 0.05, 7.0), ("rear wheelhouse ~", "boot floor", 0.08, 7.0),
        ("apron ~", "front rail ~", 0.10, 8.0), ("apron ~", "bulkhead", 0.05, 7.0), ("radiator support", "apron ~", 0.07, 7.0), ("radiator support", "front rail ~", 0.06, 10.0), ("front crossmember", "front rail ~", 0.08, 14.0),
        ("hood frame", "hood", 0.03, 4.0), ("boot lid frame", "boot lid", 0.03, 4.0),
    ] {
        b.weld(x, y, reach, 0.045, kn);
    }
    for (x, y, reach) in [("windscreen", "roof", 0.06), ("windscreen", "scuttle panel", 0.05), ("rear window", "roof", 0.05)] {
        b.weld(x, y, reach, 0.05, 2.5);
    }
    // the wings, nose and grille are bolted on
    for (x, y, reach, pitch, kn) in [("front wing ~", "apron ~", 0.10, 0.17, 9.0), ("front wing ~", "nose panel", 0.04, 0.10, 7.0), ("nose panel", "grille", 0.05, 0.18, 4.0), ("grille", "grille backing", 0.06, 0.22, 3.0), ("grille backing", "nose panel", 0.09, 0.22, 5.0), ("front valance", "front bumper", 0.12, 0.30, 4.0), ("nose panel", "radiator support", 0.17, 0.25, 7.0), ("grille backing", "radiator support", 0.18, 0.30, 5.0)] {
        b.weld(x, y, reach, pitch, kn);
    }
    b.bolt("front wing ~", "hinge post ~", at(0.80, 0.94, 0.75), 9.0);
    b.bolt("front wing ~", "hinge post ~", at(0.80, 0.95, 0.40), 9.0);
    b.bolt("front wing ~", "scuttle box", at(0.79, 0.82, 0.90), 8.0);
    b.bolt("front wing ~", "radiator support", at(-0.65, 0.86, 0.80), 8.0);
    b.bolt("radiator support", "grille backing", at(-0.72, 0.70, 0.60), 6.0);
    for d in [-0.03, 0.03] {
        b.bolt("front bumper bracket ~", "front rail ~", at(-0.62, 0.46, 0.415 + d), 24.0);
        b.bolt("front bumper bracket ~", "front bumper", at(-0.868, 0.46, 0.44 + d), 18.0);
        b.bolt("rear bumper bracket ~", "rear rail ~", at(4.24, 0.49, 0.425 + d), 24.0);
        b.bolt("rear bumper bracket ~", "rear bumper", at(4.45, 0.49, 0.48 + d), 18.0);
    }
    b.bolt("front bumper", "front wing ~", at(-0.66, 0.96, 0.55), 6.0);
    b.bolt("rear bumper", "quarter panel ~", at(4.30, 0.95, 0.56), 6.0);
    // the lid: two hinges at the nose, one latch at the screen
    for d in [-0.02, 0.02] {
        b.bolt("hood frame", "radiator support", at(-0.70, 0.62 + d, 0.86), 10.0);
    }
    b.bolt_once("hood frame", "scuttle panel", at(0.62, 0.02, 0.94), 7.5);
    b.bolt("boot lid frame", "parcel shelf", at(3.18, 0.52, 0.945), 9.0);
    b.bolt_once("boot lid", "tail panel", at(4.45, 0.0, 0.90), 6.5);
    // doors: front ones hang at the front, rear ones at the back; both latch on the centre post
    for h in [0.46, 0.80] {
        b.bolt("front door ~", "hinge post ~", at(0.875, 0.94, h), 20.0);
        b.bolt("rear door ~", "rear post ~", at(2.755, 0.94, h), 20.0);
    }
    b.bolt("front door ~", "centre post ~", at(1.825, 0.93, 0.74), 11.0);
    b.bolt("rear door ~", "centre post ~", at(1.850, 0.93, 0.74), 11.0);
    // engine and drive
    b.bolt("engine block", "front crossmember", at(0.02, 0.16, 0.33), 18.0);
    b.bolt_once("gearbox", "gearbox crossmember", at(0.98, 0.0, 0.30), 14.0);
    b.bolt("gearbox crossmember", "front rail ~", at(0.80, 0.45, 0.25), 16.0);
    b.bolt("gearbox crossmember", "front torque box ~", at(0.94, 0.52, 0.25), 14.0);
    for (n, u, y, h, kn) in [("upper arm ~", -0.09, 0.50, 0.525, 26.0), ("upper arm ~", 0.11, 0.50, 0.515, 26.0), ("lower arm ~", 0.36, 0.42, 0.29, 26.0)] {
        b.bolt(n, "front rail ~", at(u, y, h), kn);
    }
    b.bolt("lower arm ~", "front crossmember", at(0.02, 0.36, 0.27), 30.0);
    b.bolt("upper arm ~", "apron ~", at(0.0, 0.55, 0.56), 16.0);
    for (u, h) in [(0.14, 0.40), (0.26, 0.40)] {
        b.bolt_once("steering box", "front rail left", at(u, 0.41, h), 14.0);
    }
    b.bolt("radiator", "radiator support", at(-0.61, 0.38, 0.72), 6.0);
    b.bolt("radiator", "radiator support", at(-0.61, 0.38, 0.45), 6.0);
    for u in [-0.52, -0.32] {
        b.bolt_once("battery", "apron right", at(u, -0.56, 0.60), 4.0);
    }
    b.bolt_once("brake booster", "bulkhead", at(0.655, 0.34, 0.70), 9.0);
    b.bolt_once("brake booster", "bulkhead", at(0.655, 0.46, 0.70), 9.0);
    b.bolt_once("heater box", "bulkhead", at(0.655, -0.20, 0.70), 6.0);
    b.bolt_once("heater box", "bulkhead", at(0.655, -0.48, 0.62), 6.0);
    b.bolt("leaf spring ~", "rear rail ~", at(2.50, 0.53, 0.31), 30.0);
    b.bolt("leaf spring ~", "rear rail ~", at(3.91, 0.53, 0.38), 24.0);
    for u in [3.80, 4.15] {
        b.bolt("fuel tank", "boot floor", at(u, 0.25, 0.43), 7.0);
    }
    b.bolt("spare wheel", "boot floor", at(3.25, 0.16, 0.60), 6.0);
    for u in [1.35, 2.15] {
        b.bolt("silencer ~", if u < 1.8 { "front floor" } else { "rear floor" }, at(u, 0.31, 0.23), 3.0);
    }
    b.bolt("tail pipe ~", "rear rail ~", at(3.95, 0.55, 0.33), 2.0);
    // inside
    for y in [0.30, 0.66] {
        b.bolt("front seat cushion", "front floor", at(1.35, y, 0.30), 9.0);
        b.bolt("front seat cushion", "front floor", at(1.72, y, 0.30), 9.0);
        b.bolt("rear seat cushion", "rear floor", at(2.19, y, 0.33), 7.0);
        b.bolt("rear seat back", "rear seat wall", at(2.80, y, 0.75), 6.0);
    }
    b.weld("dash", "scuttle box", 0.10, 0.16, 7.0);
    b.bolt("dash", "hinge post ~", at(0.88, 0.80, 0.80), 9.0);
    b.bolt_once("steering column", "dash", at(0.95, 0.40, 0.73), 8.0);
    b.bolt_once("steering column", "bulkhead", at(0.66, 0.40, 0.60), 6.0);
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
