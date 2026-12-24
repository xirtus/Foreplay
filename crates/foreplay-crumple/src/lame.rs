// SPDX-License-Identifier: MPL-2.0
//! Lame: a copper wedge from the year 1970, eighty-four centimetres high. The windscreen is the
//! only door: it tips up and people climb in over a rubber mat on the nose. Ten lamps in one slot
//! as wide as the car, a small four behind the seats under stacked silver blades, a tail that is
//! one dark mesh in a ring of red light.

use crate::kit::{Bench, Car, Drives, Finish, Piece, Trim, Tyre, at, blob, boxed, laminated, rod, toughened, turned};
use crate::rig::Fix;
use crate::shape::{Curve, Mesh, ease, path};
use crate::wedge::{Cage, Drape, Legs, Mill, alloy, dials, glaze, grp, half_shaft, helm, hot, mild, plastic, poly, radiator, settle, shell_seat, silencer};
use crate::works::{bead, beam};
use bevy_math::{Quat, Vec2, Vec3};
use std::f32::consts::{PI, TAU};

pub const CAR: Car = Car {
    name: "lame",
    trim: Trim { paint: [0.560, 0.130, 0.022], second: [0.010, 0.170, 0.075], metal: 0.60, seats: [0.018, 0.017, 0.016], carpet: [0.022, 0.021, 0.020] },
    weighs: 850.0,
    drives: Drives { low: true, top_speed: 55.0, to_sixty: 7.5, grip: 1.0, front_drive: 0.0, redline_rpm: 7000.0, drag_area: 0.44, spring: 26_000.0 },
    make,
};

const AXLE: f32 = 0.790;
const REAR: f32 = 3.010;
const TRACK: f32 = 1.440;
const REAR_TRACK: f32 = 1.400;
const FRONT_TYRE: Tyre = Tyre { r: 0.2640, wide: 0.205, bead: 0.1810, hub: 0.256, blocks: false };
const REAR_TYRE: Tyre = Tyre { r: 0.3060, wide: 0.290, bead: 0.1960, hub: 0.297, blocks: false };

fn c(x: f32, y: f32, z: f32) -> Vec3 {
    at(x - AXLE, y, z)
}
fn r(p: Vec3) -> Vec3 {
    Vec3::new(AXLE - p.z, p.x.abs(), p.y)
}

/// Middle, edge of the canopy, shoulder, widest line, lower edge.
const SKIN: Drape = Drape {
    lines: &[
        &[[0.0, 0.0, 0.272, 0.0], [0.35, 0.0, 0.385, 0.0], [0.67, 0.0, 0.502, 0.0], [1.10, 0.0, 0.668, 0.0], [1.50, 0.0, 0.815, 1.0], [1.75, 0.0, 0.838, 0.0], [2.30, 0.0, 0.806, 0.0], [3.56, 0.0, 0.680, 0.0]],
        &[[0.0, 0.500, 0.269, 0.0], [0.35, 0.540, 0.382, 0.0], [0.67, 0.580, 0.499, 0.0], [1.10, 0.622, 0.662, 0.0], [1.50, 0.655, 0.806, 1.0], [1.75, 0.640, 0.828, 0.0], [2.30, 0.625, 0.798, 0.0], [3.56, 0.625, 0.674, 0.0]],
        &[[0.0, 0.898, 0.258, 0.0], [0.30, 0.880, 0.400, 0.0], [0.55, 0.866, 0.510, 0.0], [0.80, 0.852, 0.580, 0.0], [1.10, 0.832, 0.622, 0.0], [1.50, 0.808, 0.682, 0.0], [2.00, 0.806, 0.708, 0.0], [2.60, 0.838, 0.684, 0.0], [3.10, 0.830, 0.650, 0.0], [3.56, 0.782, 0.612, 0.0]],
        &[[0.0, 0.915, 0.238, 0.0], [0.45, 0.925, 0.300, 0.0], [0.90, 0.930, 0.355, 0.0], [1.50, 0.935, 0.375, 0.0], [2.60, 0.938, 0.440, 0.0], [3.10, 0.935, 0.510, 0.0], [3.56, 0.915, 0.545, 0.0]],
        &[[0.0, 0.885, 0.186, 0.0], [0.45, 0.880, 0.156, 0.0], [1.10, 0.880, 0.128, 0.0], [2.20, 0.880, 0.128, 0.0], [2.55, 0.880, 0.185, 0.0], [2.90, 0.860, 0.330, 0.0], [3.30, 0.800, 0.425, 0.0], [3.56, 0.755, 0.420, 0.0]],
    ],
    round: &[0.0, 0.012, 0.030, 0.012, 0.0],
    crown: &[0.004, 0.004, 0.006, 0.004],
    cells: &[56, 34, 40, 34],
    from: 0.0,
    to: 3.56,
    soft: 0.020,
    nose,
    tail,
    fade: [0.30, 0.25],
    brim: [0.007, 0.010],
};

fn nose(y: f32, z: f32) -> f32 {
    0.045 * (y / 0.92).powi(2) + 0.030 * ease(0.20, 0.16, z)
}
fn tail(y: f32, z: f32) -> f32 {
    0.020 * (y / 0.9).powi(2) - 0.012 * ((z - 0.55) / 0.12).abs().min(1.0)
}
fn edge(x: f32) -> Vec2 {
    SKIN.line(1, x.clamp(0.0, 3.56))
}
fn top(x: f32, y: f32, up: f32) -> Vec3 {
    c(x, y, SKIN.top(x, y.abs()) + up)
}
fn side(x: f32, z: f32, out: f32) -> Vec3 {
    c(x, SKIN.side(x, z) + out, z)
}
fn face(y: f32, z: f32, out: f32) -> Vec3 {
    c(SKIN.end(y.abs(), z, false) - out, y, z)
}
fn stern(y: f32, z: f32, out: f32) -> Vec3 {
    c(SKIN.end(y.abs(), z, true) + out, y, z)
}

const GAP: f32 = 0.0020;

/// The canopy: the whole frame, and the pane in it.
fn canopy(p: Vec3) -> f32 {
    let q = r(p);
    if q.z < 0.40 { return 1.0; }
    (0.650 - q.x).max(q.x - 1.530).max(q.y - edge(q.x).x + 0.006)
}
fn pane(p: Vec3) -> f32 {
    let q = r(p);
    if q.z < 0.40 { return 1.0; }
    (0.682 - q.x).max(q.x - 1.494).max(q.y - edge(q.x).x + 0.034)
}
fn mat(p: Vec3) -> f32 {
    let q = r(p);
    if q.z < 0.24 { return 1.0; }
    (0.095 - q.x).max(q.x - 0.632).max(q.y - 0.415 - 0.10 * (q.x - 0.095))
}
/// The long triangle sunk into each flank: its upper and lower edges.
fn lip(x: f32) -> f32 {
    Curve::at_knots(vec![1.10, 1.28, 1.75, 2.05, 2.74], vec![[0.578], [0.632], [0.660], [0.648], [0.520]]).at(x.clamp(1.10, 2.74))[0]
}
fn ledge(x: f32) -> f32 {
    0.392 + (0.512 - 0.392) * ((x - 1.20) / 1.54).clamp(0.0, 1.0)
}
fn scoop(p: Vec3) -> f32 {
    let q = r(p);
    if q.y < 0.6 { return 1.0; }
    poly(Vec2::new(q.x, q.z), &[[1.105, 0.575], [1.285, 0.630], [1.50, 0.650], [1.75, 0.659], [2.05, 0.646], [2.74, 0.518], [2.60, 0.501], [1.215, 0.393]], 0.004)
}
/// How deep the flank is sunk inside it.
fn sunk(p: Vec3) -> Vec3 {
    let q = r(p);
    let u = ((q.z - ledge(q.x)) / (lip(q.x) - ledge(q.x)).max(0.01)).clamp(0.0, 1.0);
    p - Vec3::X * 0.090 * u * ease(1.05, 1.50, q.x) * ease(2.78, 2.00, q.x) - Vec3::X * 0.004
}
fn window(p: Vec3) -> f32 {
    let q = r(p);
    scoop(p).max(q.x - 1.600) + 0.006
}
fn low_window(p: Vec3) -> f32 {
    let q = r(p);
    if q.y < 0.6 { return 1.0; }
    poly(Vec2::new(q.x, q.z), &[[1.160, 0.365], [1.600, 0.365], [1.600, 0.195], [1.185, 0.195]], 0.006)
}
fn slot(p: Vec3) -> f32 {
    let q = r(p);
    if q.x > 0.25 { return 1.0; }
    (q.z - 0.2440).max(0.1985 - q.z).max(q.y - 0.872)
}
const HEX: [[f32; 2]; 6] = [[-1.0, 0.6700], [0.640, 0.6640], [0.782, 0.6040], [0.900, 0.5450], [0.747, 0.4300], [-1.0, 0.4300]];
fn end(p: Vec3) -> f32 {
    let q = r(p);
    if q.x < 3.40 { return 1.0; }
    poly(Vec2::new(q.y, q.z), &HEX, 0.002)
}
const BLADE: [f32; 4] = [1.900, 3.430, 2.55, 0.270];
/// Steps through the stack of blades: 0 at the first edge, one for every blade.
fn deck(p: Vec3) -> f32 {
    let q = r(p);
    if q.z < 0.60 || q.x < 1.7 { return 1.0; }
    (BLADE[0] + BLADE[2] * q.y - q.x).max(q.x - BLADE[1])
}
fn front_arch(p: Vec3) -> f32 {
    let q = r(p);
    if q.y < 0.79 { return 1.0; }
    let d = Vec2::new(q.x - AXLE, q.z - 0.250);
    (if d.y > 0.0 { d.length() - 0.292 } else { d.x.abs() - 0.292 }).max(q.z - 0.512)
}
fn rear_arch(p: Vec3) -> f32 {
    let q = r(p);
    if q.y < 0.74 { return 1.0; }
    let d = Vec2::new(q.x - REAR, q.z - 0.297);
    (if d.y > 0.0 { d.length() - 0.332 } else { d.x.abs() - 0.332 }).max(q.z - 0.592)
}

fn panels(b: &mut Bench) {
    let mild = mild();
    let fold = |m: Mesh, q: f32, d: f32| m.hem(q, d, |p| p.x.abs() > 1e-4);
    let skin = SKIN.half(0.0095, c);
    let holes = |p: Vec3| canopy(p).min(mat(p)).min(scoop(p)).min(low_window(p)).min(slot(p)).min(end(p)).min(deck(p)) - GAP;
    let shell = skin.drop(holes).drop(front_arch).drop(rear_arch);
    b.stage = 3;
    let seam = [1.075f32, 2.640];
    let inner = |p: Vec3| p.x.abs() > 1e-4 && seam.iter().all(|s| (r(p).x - s).abs() > 1e-4);
    b.sheet("front body", shell.keep(|p| r(p).x - seam[0]).hem(0.002, 0.014, inner).both(), Finish::Paint, 0.9, 19.0, &mild);
    b.sheet("middle body", shell.keep(|p| (seam[0] - r(p).x).max(r(p).x - seam[1])).hem(0.002, 0.014, inner).both(), Finish::Paint, 0.9, 30.0, &mild);
    b.sheet("rear body", shell.keep(|p| seam[1] - r(p).x).hem(0.002, 0.014, inner).both(), Finish::Paint, 0.9, 19.0, &mild);
    // the flank behind the side window lies deep under its upper edge
    let sink = skin.keep(|p| scoop(p) - 0.003);
    b.sheet("flank ~", sink.keep(|p| 1.606 - r(p).x).map(sunk).hem(0.002, 0.012, |_| true), Finish::Paint, 0.9, 4.0, &mild);
    b.rides("flank lip ~", {
        let l: Vec<Vec3> = (0..=80).map(|i| { let x = 1.12 + 1.60 * i as f32 / 80.0; side(x, lip(x) + 0.002, -0.004) }).collect();
        Mesh::grid(80, 6, |s, t| { let p = l[(s * 80.0).round() as usize]; p.lerp(sunk(p), t) }).thick(0.0012)
    }, Finish::Paint, 0.6, "middle body");
    b.stage = 6;
    glaze(b, "side window ~", sink.keep(window).map(sunk), "middle body", 4.0, 2.4, 0.007, &toughened());
    b.sheet("lower window ~", skin.keep(low_window).offset(-0.004), Finish::Glass, 4.0, 1.6, &plastic());
    b.rides("lower window rim ~", bead(&crate::works::rim_of(&skin.keep(low_window), 160), 0.004, 0.003, true), Finish::Black, 0.1, "middle body");
    // the lower windows are smoked: a dark card behind them
    b.rides("lower window shade ~", skin.keep(low_window).offset(-0.016), Finish::Black, 0.3, "middle body");
    b.rides("lower window bars ~", (0..9).fold(Mesh::default(), |m, i| m.with(&bead(&[1.20f32, 1.39, 1.585].map(|x| side(x, 0.214 + 0.0165 * i as f32, -0.010)), 0.0022, 0.0022, false))), Finish::Alloy, 0.2, "middle body");
    let intake: Vec<Vec3> = (0..=30).map(|i| { let x = 2.02 + 0.50 * i as f32 / 30.0; side(x, 0.178 + 0.090 * ease(2.10, 2.60, x), 0.001) }).collect();
    b.rides("flank intake ~", bead(&intake, 0.012, 0.004, false), Finish::Black, 0.2, "middle body");
    // the canopy
    b.sheet("canopy frame", fold(skin.keep(|p| canopy(p) + GAP).drop(pane), 0.002, 0.020).both(), Finish::Paint, 1.0, 6.0, &mild);
    b.sheet("canopy frame lining", fold(skin.keep(|p| canopy(p) + 0.010).drop(|p| pane(p) - 0.004), 0.002, 0.010).both().offset(-0.018), Finish::Black, 1.0, 5.0, &mild);
    glaze(b, "windscreen", skin.keep(pane).both(), "canopy frame", 6.0, 17.0, 0.010, &laminated());
    b.rides("canopy handle", boxed(top(0.666, 0.0, 0.004), [0.060, 0.004, 0.008], 0.003), Finish::Black, 0.2, "canopy frame");
    b.rides("canopy strut ~", rod(c(1.060, 0.560, 0.560), c(1.440, 0.590, 0.735), 0.009).with(&rod(c(1.060, 0.560, 0.560), c(1.250, 0.575, 0.647), 0.013)), Finish::Black, 0.6, "canopy frame");
    // the mat on the nose, a hundred fine ribs of rubber
    b.stage = 8;
    let tread = |s: f32, t: f32| {
        let x = 0.0975 + 0.532 * s;
        let y = (2.0 * t - 1.0) * (0.4125 + 0.10 * (x - 0.095));
        let frame = (s * 0.532).min((1.0 - s) * 0.532).min((1.0 - (2.0 * t - 1.0).abs()) * 0.44);
        top(x, y, if frame < 0.013 { 0.0010 } else { -0.0024 + 0.0020 * ((x / 0.0054 * TAU).sin() * 2.0).clamp(-1.0, 1.0) })
    };
    b.sheet("step mat", Mesh::grid(600, 40, tread), Finish::Rubber, 3.0, 5.0, &plastic());
    b.rides("step badge", Mesh::grid(10, 48, |a, t| { let (s, k) = (t * TAU).sin_cos(); top(0.375 + 0.035 * a * s, 0.070 * a * k, 0.0035 - 0.0015 * a.powi(8)) }), Finish::Steel, 0.2, "step mat");
    ends(b);
}

fn ends(b: &mut Bench) {
    // ten lamps in one slot
    b.stage = 8;
    let strip = |back: f32, lo: f32, hi: f32| Mesh::grid(180, 14, |s, t| { let y = (2.0 * s - 1.0) * 0.868; face(y, lo + (hi - lo) * t, -back) });
    let mut box_ = strip(0.055, 0.200, 0.242);
    box_.add(&Mesh::grid(180, 5, |s, t| face((2.0 * s - 1.0) * 0.868, 0.242, -0.055 * t))).add(&Mesh::grid(180, 5, |s, t| face((2.0 * s - 1.0) * 0.868, 0.200, -0.055 * (1.0 - t))));
    b.sheet("headlamp panel", box_, Finish::Black, 2.0, 2.4, &plastic());
    let (mut bowls, mut turn) = (Mesh::default(), Mesh::default());
    for i in 0..10 {
        let y = (i as f32 - 4.5) * 0.158;
        bowls.add(&Mesh::grid(16, 60, |a, t| {
            let (s, k) = (t * TAU).sin_cos();
            let e = (s.abs().powi(6) + k.abs().powi(6)).powf(-1.0 / 6.0);
            face(y + 0.072 * a * k * e, 0.2212 + 0.0175 * a * s * e, -0.012 - 0.034 * (1.0 - a * a))
        })).add(&blob(Vec3::new(0.007, 0.007, 0.014)).moved(face(y, 0.2212, -0.030)));
        for k in 1..8 {
            bowls.add(&bead(&[face(y - 0.072 + 0.018 * k as f32, 0.2045, -0.009), face(y - 0.072 + 0.018 * k as f32, 0.2380, -0.009)], 0.0008, 0.0008, false));
        }
    }
    for s in [-1.0f32, 1.0] {
        turn.add(&Mesh::grid(12, 6, |a, t| { let y = 0.795 + 0.064 * a; let p = face(y, 0.206 + 0.030 * t, -0.012); Vec3::new(p.x * s, p.y, p.z) }));
    }
    b.rides("headlamp bowls", bowls, Finish::Mirror, 1.8, "headlamp panel");
    b.rides("front turn lamps", turn, Finish::Amber, 0.2, "headlamp panel");
    b.sheet("headlamp", strip(0.0035, 0.2005, 0.2420), Finish::LampGlass, 3.0, 1.2, &plastic());
    // the lid over the engine: five silver blades, each one's trailing edge standing up
    let [from, to, slope, step] = BLADE;
    let rows: Vec<f32> = {
        let all = (to - from - 0.004) / step;
        let mut v: Vec<f32> = vec![0.012];
        for i in 0..4 {
            v.extend((1..=9).map(|k| i as f32 + k as f32 / 10.0));
            v.extend([i as f32 + 0.988, i as f32 + 1.0]);
        }
        let last = all - 4.0;
        v.extend((1..=24).map(|k| 4.0 + (last - 0.10) * k as f32 / 24.0));
        v
    };
    let lift = |t: f32| if t < 3.9999 { 0.002 + 0.030 * t.fract() } else { 0.002 };
    let half = |rows: &[f32], cols: usize, put: &dyn Fn(f32, f32, f32) -> Vec3| {
        let n = rows.len() - 1;
        Mesh::grid(n, cols, |s, v| {
            let t = rows[(s * n as f32).round() as usize];
            let y = v * ((to - from - 0.004) - step * t) / slope;
            put(from + slope * y + step * t, y, t)
        })
    };
    let lid = half(&rows, 60, &|x, y, t| top(x, y, lift(t)));
    b.sheet("engine lid", lid.hem(0.002, 0.010, |p| p.x.abs() > 1e-4).both(), Finish::Silver, 1.2, 9.0, &alloy());
    let mut dark = Mesh::default();
    for i in 1..5 {
        dark.add(&half(&[i as f32 + 0.004, i as f32 + 0.012], 60, &|x, y, t| top(x, y, if t.fract() < 0.006 { 0.0275 } else { 0.0035 })));
    }
    b.rides("engine lid slots", dark.both(), Finish::Black, 0.2, "engine lid");
    // tail: a dark mesh in a ring of red light
    let ring = |t: f32| {
        // once round the six sides
        let k = [[0.0, 0.6675], [0.638, 0.6615], [0.780, 0.6018], [0.8965, 0.5450], [0.746, 0.4325], [0.0, 0.4325], [-0.746, 0.4325], [-0.8965, 0.5450], [-0.780, 0.6018], [-0.638, 0.6615], [0.0, 0.6675]].map(Vec2::from);
        let long: f32 = k.windows(2).map(|w| w[0].distance(w[1])).sum();
        let mut left = t * long;
        for w in k.windows(2) {
            let d = w[0].distance(w[1]);
            if left <= d { return w[0].lerp(w[1], left / d); }
            left -= d;
        }
        k[10]
    };
    let inward = |t: f32, by: f32| { let p = ring(t); let m = Vec2::new(p.x.clamp(-0.60, 0.60), 0.548); let d = m - p; Vec2::new(p.x + d.x.signum() * by * (d.x.abs() / d.length()).min(1.0), p.y + d.y * (by / d.y.abs().max(0.045)).min(0.8)) };
    let band = |back: f32, lo: f32, hi: f32| Mesh::grid(600, 6, |s, t| { let p = inward(s, lo + (hi - lo) * t); stern(p.x, p.y, -back) }).flipped();
    b.sheet("tail panel", band(0.020, -0.001, 0.034), Finish::Mirror, 2.0, 2.4, &plastic());
    b.sheet("tail lamp", band(0.001, 0.000, 0.034), Finish::RedLens, 3.0, 1.6, &plastic());
    let (mut bulbs, mut rivets) = (Mesh::default(), Mesh::default());
    for i in 0..84 {
        let p = inward(i as f32 / 84.0, 0.017);
        bulbs.add(&blob(Vec3::splat(0.0055)).moved(stern(p.x, p.y, -0.012)));
        if i % 7 == 3 {
            rivets.add(&turned(stern(p.x, p.y, -0.001), -Vec3::Z, &[[0.0, 0.0065], [0.0022, 0.0055], [0.0028, 0.0]], 18));
        }
    }
    b.rides("tail bulbs", bulbs, Finish::Red, 0.8, "tail panel");
    b.rides("tail rivets", rivets, Finish::Steel, 0.1, "tail lamp");
    let mut plate = Mesh::grid(420, 60, |s, t| stern((2.0 * s - 1.0) * 0.86, 0.462 + 0.172 * t, -0.016)).keep(|p| end(p) + 0.032);
    let hole = |p: Vec3| {
        let row = ((p.y - 0.462) / 0.0125).floor();
        let y = p.x / 0.030 + 0.5 * row.rem_euclid(2.0);
        let q = Vec2::new((y.rem_euclid(1.0) - 0.5) * 0.030, (p.y - 0.462) - (row + 0.5) * 0.0125);
        q.x.abs().max(0.0075) - 0.0075 + q.y.abs() - 0.0036
    };
    let mesh = plate.clone().drop(hole);
    plate = plate.offset(-0.001);
    b.caged("tail mesh", mesh, plate, Finish::Black, 1.2, 1.6, &mild());
}

/// A deep polished dish, eight round windows, a thin red ring inside its lip.
fn wheel(t: &Tyre, half: f32) -> (Mesh, Mesh) {
    let k = t.bead;
    let v = |p: &[[f32; 2]]| p.iter().map(|p| Vec2::from(*p)).collect::<Vec<_>>();
    let h = half;
    let deep = h - 0.052;
    let mut rim = Mesh::lathe(&v(&[[h - 0.012, k - 0.016], [h - 0.003, k - 0.010], [h, k], [h + 0.002, k + 0.012], [h - 0.005, k + 0.014], [h - 0.014, k + 0.002], [h - 0.05, k - 0.004], [0.0, k - 0.022], [-h + 0.03, k - 0.006], [-h, k + 0.010], [-h + 0.002, k - 0.004], [-h + 0.04, k - 0.028], [deep - 0.02, k - 0.030], [deep, k - 0.024], [h - 0.012, k - 0.016]]), 140);
    let face = Curve::new(&[[deep + 0.004, k - 0.022], [deep - 0.010, k - 0.040], [deep - 0.006, k - 0.070], [deep + 0.004, 0.066], [deep + 0.024, 0.054], [deep + 0.028, 0.030], [deep + 0.030, 0.0005]]);
    let disc = Mesh::grid(80, 360, |a, t| {
        let [x, q] = face.at(face.len() * a);
        let (s, c) = (t * TAU).sin_cos();
        Vec3::new(x, q * c, q * s)
    }).weld(1e-6).drop(|p| {
        let a = ((p.z.atan2(p.y) / (TAU / 8.0)).rem_euclid(1.0) - 0.5) * TAU / 8.0;
        let q = p.y.hypot(p.z);
        Vec2::new((a * q) / 1.25, q - (k - 0.056)).length() - 0.0165
    }).hem(0.003, 0.014, |p| (0.07..k - 0.024).contains(&p.y.hypot(p.z)));
    rim.add(&disc);
    for i in 0..4 {
        let (s, c) = (TAU * (i as f32 + 0.5) / 4.0).sin_cos();
        rim.add(&turned(Vec3::new(deep + 0.012, 0.043 * c, 0.043 * s), Vec3::X, &[[0.0, 0.010], [0.018, 0.0095], [0.021, 0.0]], 6));
    }
    let q = k - 0.0185;
    let red = Mesh::lathe(&v(&[[deep + 0.012, q - 0.007], [deep + 0.014, q - 0.007], [deep + 0.018, q], [deep + 0.012, q]]), 140);
    (rim, red)
}

const CAGE: Cage = Cage {
    axle: AXLE, rear: REAR, nose: 0.150, tail: 3.400,
    high: [0.300, 0.440, 0.600, 0.610], low: [0.232, 0.200, 0.290, 0.480], rail: [0.400, 0.430],
    scuttle: 1.120, wall: 2.300, scuttle_top: [1.060, 0.620, 0.520], wall_top: [2.360, 0.640, 0.660],
    sill: [0.770, 0.190, 0.044], floor: 0.146, tub: [0.290, 0.328], hub: [0.262, 0.302], mass: 90.0,
};

fn legs(w: &[(Mesh, Mesh); 2]) -> [Legs<'_>; 2] {
    let one = |i: usize, axle, x: f32, track, tyre, inner, arms, top| Legs { axle, place: c(x, 0.0, 0.0), track, tyre, inner, arms, top, gas: false, wheel: &w[i].0, nuts: &w[i].1, rim: Finish::Silver, cap: Finish::Red };
    [one(0, "front", AXLE, TRACK, FRONT_TYRE, 0.430, [0.375, 0.190], 0.490), one(1, "rear", REAR, REAR_TRACK, REAR_TYRE, 0.455, [0.420, 0.265], 0.590)]
}

fn works(b: &mut Bench) {
    CAGE.build(b, |x, z| SKIN.side(x, z), |x, y| SKIN.top(x, y));
    let steel = hot();
    b.stage = 1;
    let tube = |b: &mut Bench, n: &str, k: &[[f32; 3]], w: f32, h: f32, kg: f32| b.sheet(n, beam(&k.iter().map(|p| c(p[0], p[1], p[2])).collect::<Vec<_>>(), w, h), Finish::Under, 1.8, kg, &steel);
    let along = |x: f32, down: f32, out: f32| [x, edge(x).x + out, SKIN.top(x, edge(x).x + out) - down];
    tube(b, "cowl tube", &[[0.632, -0.560, 0.440], [0.628, -0.30, 0.448], [0.628, 0.0, 0.450], [0.628, 0.30, 0.448], [0.632, 0.560, 0.440]], 0.012, 0.016, 2.0);
    tube(b, "screen post ~", &[along(0.640, 0.040, 0.025), along(0.85, 0.034, 0.030), along(1.10, 0.034, 0.030), along(1.35, 0.034, 0.030), along(1.545, 0.038, 0.020)], 0.013, 0.014, 2.6);
    tube(b, "roof bow", &[[1.556, -0.655, 0.772], [1.552, -0.30, 0.783], [1.552, 0.0, 0.785], [1.552, 0.30, 0.783], [1.556, 0.655, 0.772]], 0.020, 0.014, 2.4);
    tube(b, "roof rail ~", &[[1.570, 0.655, 0.772], [1.90, 0.645, 0.775], [2.36, 0.645, 0.700]], 0.016, 0.016, 2.2);
    tube(b, "side post ~", &[[1.640, 0.660, 0.758], [1.680, 0.700, 0.600], [1.690, 0.770, 0.420], [1.690, 0.775, 0.240]], 0.024, 0.014, 2.6);
    tube(b, "deck rail ~", &[[2.40, 0.640, 0.690], [2.80, 0.660, 0.690], [3.10, 0.640, 0.668], [3.420, 0.600, 0.630]], 0.012, 0.012, 1.8);
    b.sheet("nose bar", beam(&[c(0.145, -0.780, 0.224), c(0.108, -0.40, 0.224), c(0.100, 0.0, 0.224), c(0.108, 0.40, 0.224), c(0.145, 0.780, 0.224)], 0.014, 0.016), Finish::Under, 1.8, 3.0, &steel);
    let w = [wheel(&FRONT_TYRE, 0.098), wheel(&REAR_TYRE, 0.140)];
    for l in legs(&w) {
        l.build(b);
    }
    b.lump("steering rack", rod(c(0.930, -0.33, 0.260), c(0.930, 0.33, 0.260), 0.018).with(&rod(c(0.930, 0.33, 0.260), c(0.880, 0.625, 0.250), 0.007)).with(&rod(c(0.930, -0.33, 0.260), c(0.880, -0.625, 0.250), 0.007)), Finish::Alloy, 6.0, "steering rack");
    mill(b, 1.0, 0.350);
}

/// The engine room. `hand` is the side the tank stands on, 1 for the right; `pipes` how high the tail pipes lie.
pub(crate) fn mill(b: &mut Bench, hand: f32, pipes: f32) {
    let c = |x: f32, y: f32, z: f32| c(x, hand * y, z);
    let low = |z: f32| z + pipes - 0.350;
    b.stage = 4;
    Mill { place: c(2.610, 0.0, 0.330), turn: Quat::from_rotation_y(-PI / 2.0), row: 4, pitch: 0.074, lean: &[0.50], tall: 0.150, trumpets: true, covers: Finish::Black, mass: 105.0 }.build(b);
    let mut case = boxed(c(3.010, 0.0, 0.320), [0.085, 0.115, 0.150], 0.03).with(&boxed(c(3.290, 0.0, 0.330), [0.070, 0.090, 0.150], 0.02));
    for i in 0..7 {
        case.add(&boxed(c(3.170 + 0.043 * i as f32, 0.0, 0.330), [0.079, 0.099, 0.004], 0.003));
    }
    for i in 0..5 {
        case.add(&boxed(c(3.442, -0.052 + 0.026 * i as f32, 0.330), [0.003, 0.085, 0.004], 0.002));
    }
    for i in 0..10 {
        let (s, k) = (i as f32 * TAU / 10.0).sin_cos();
        case.add(&turned(c(3.440, 0.062 * k, 0.330 + 0.080 * s), -Vec3::Z, &[[0.0, 0.007], [0.008, 0.007], [0.009, 0.0]], 6));
    }
    b.lump("gearbox", case, Finish::Alloy, 38.0, "engine");
    b.inner("drive shaft ~", half_shaft(c(REAR, 0.090, 0.310), c(REAR, 0.560, 0.297)), Finish::Black, 5.0, "engine");
    let (fins, slab) = radiator(c(3.462, 0.340, 0.550), 0.230, 0.070, 0.0);
    b.caged("radiator", fins, slab, Finish::Black, 1.2, 7.0, &alloy());
    b.rides("radiator fan", turned(c(3.430, 0.340, 0.550), Vec3::Z, &[[0.0, 0.066], [0.03, 0.066], [0.03, 0.060], [0.004, 0.060], [0.004, 0.024], [0.04, 0.024], [0.04, 0.0]], 40), Finish::Black, 1.4, "radiator");
    b.inner("coolant hoses", Mesh::tube(&path(&[c(3.43, 0.17, 0.590), c(3.10, 0.24, 0.560), c(2.55, 0.30, 0.480), c(2.42, 0.15, 0.420)], 0.012), 0.015, 14), Finish::Rubber, 1.4, "engine");
    b.lump("fuel tank", boxed(c(2.560, -0.590, 0.410), [0.120, 0.180, 0.170], 0.04), Finish::Black, 40.0, "fuel tank");
    b.lump("battery", boxed(c(2.480, 0.590, 0.330), [0.085, 0.085, 0.120], 0.008), Finish::Black, 14.0, "battery");
    b.lump("exhaust pipe", Mesh::tube(&path(&[c(2.66, -0.20, 0.250), c(2.86, -0.22, 0.225), c(3.06, -0.21, 0.225), c(3.20, -0.20, low(0.300))], 0.015), 0.024, 16), Finish::Steel, 4.0, "exhaust");
    silencer(b, c(3.250, -0.200, low(0.330)), 0.085, [0.055, 0.055], &[], c(3.40, -0.2, low(0.33)));
    // two short megaphones beside the gearbox
    let mut horns = Mesh::default();
    for y in [-0.250f32, -0.140] {
        horns.add(&turned(c(3.270, y, pipes), -Vec3::Z, &[[0.0, 0.026], [0.06, 0.028], [0.10, 0.046], [0.270, 0.053], [0.272, 0.050], [0.10, 0.043], [0.05, 0.022], [0.05, 0.0]], 48));
    }
    b.lump("megaphones", horns, Finish::Steel, 3.0, "exhaust");
}

/// Green glass beside the wheel with everything engraved on it.
pub(crate) fn panel(b: &mut Bench, on: Vec3) {
    let q = Quat::from_rotation_x(0.35) * Quat::from_rotation_y(0.25);
    b.lump("instrument panel", Mesh::block(Vec3::new(0.098, 0.062, 0.005), 0.004).turned(q).moved(on), Finish::Second, 0.8, "instrument panel");
    let spots = [(-0.052f32, 0.022f32, 0.030f32), (0.020, 0.022, 0.030), (0.074, 0.030, 0.017), (-0.066, -0.036, 0.015), (-0.026, -0.036, 0.015), (0.014, -0.036, 0.015), (0.060, -0.026, 0.022)].map(|(x, y, s)| (on + q * Vec3::new(x, y, -0.006), s));
    let (bright, _) = dials(&spots, q * -Vec3::Z);
    b.inner("instrument marks", bright, Finish::White, 0.1, "instrument panel");
}

/// Two people lying side by side with their feet between the front wheels.
fn inside(b: &mut Bench) {
    b.stage = 5;
    // leather in square blocks like a bar of chocolate
    let blocks = |s: f32, q: f32| {
        let (u, v) = (s * 13.0, (q + 1.0) * 3.0);
        let e = |a: f32| (1.0 - (2.0 * a.fract() - 1.0).abs().powi(8)).max(0.0);
        0.016 * (e(u) * e(v)).sqrt() + 0.028 * ease(0.68, 0.95, q.abs()) * ease(0.05, 0.25, s) * ease(0.86, 0.70, s)
    };
    let spine = [[1.360, 0.205], [1.400, 0.285], [1.520, 0.300], [1.700, 0.262], [1.830, 0.240], [1.900, 0.285], [1.985, 0.400], [2.110, 0.535], [2.200, 0.640], [2.235, 0.650]];
    let (pad, shell) = shell_seat(&spine, |s| 0.245 - 0.045 * ease(0.80, 1.0, s), blocks, |a, w, z| c(a, 0.325 + w, z));
    b.lump("seat ~", pad.with(&shell), Finish::Leather, 12.0, "seat ~");
    let hump = |y: f32| 0.112 * ease(0.150, 0.085, y.abs());
    b.rides("carpet", Mesh::grid(60, 60, |s, t| { let (x, y) = (1.140 + 1.140 * s, -0.735 + 1.47 * t); c(x, y, 0.178 + hump(y)) }), Finish::Carpet, 6.0, "floor");
    b.rides("sill trim ~", Mesh::grid(50, 20, |s, t| { let z = 0.178 + 0.200 * t; c(1.140 + 1.140 * s, 0.722 + 0.110 * ease(0.235, 0.275, z), z) }), Finish::Leather, 1.2, "floor");
    b.rides("footwell", Mesh::grid(20, 40, |s, t| c(1.150 - 0.055 * s, -0.690 + 1.38 * t, 0.178 + 0.310 * s)), Finish::Carpet, 1.2, "front bulkhead");
    b.sheet("bulkhead lining", Mesh::grid(20, 60, |s, t| c(2.262 + 0.050 * s, (2.0 * t - 1.0) * (0.70 - 0.08 * s), 0.30 + 0.37 * s)), Finish::Leather, 2.0, 2.0, &grp());
    b.sheet("roof lining", Mesh::grid(24, 60, |s, t| { let x = 1.585 + 0.70 * s; let y = (2.0 * t - 1.0) * 0.600; c(x, y, SKIN.top(x, y.abs()) - 0.055 - 0.02 * s) }), Finish::Lining, 2.0, 1.5, &grp());
    let shelf = Curve::new(&[[0.700, 0.455], [0.850, 0.510], [1.020, 0.560], [1.130, 0.570], [1.170, 0.545], [1.160, 0.480], [1.120, 0.420]]);
    b.sheet("dash", Mesh::grid(50, 100, |s, t| { let [x, z] = shelf.at(shelf.len() * s); let y = 2.0 * t - 1.0; c(x, y * (0.540 + 0.10 * ease(0.70, 1.10, x)), z - 0.030 * y * y) }), Finish::Black, 3.0, 6.0, &grp());
    panel(b, c(1.255, 0.600, 0.545));
    let axis = Vec3::new(0.0, 0.42, -0.907);
    let four: Vec<(f32, f32)> = (0..4).map(|i| (PI * (0.25 + 0.5 * i as f32), 0.030)).collect();
    helm(b, c(1.440, 0.325, 0.575), axis, 0.160, 0.0175, &four, 0.034, Finish::Leather, Finish::Alloy, c(1.120, 0.325, 0.430), c(0.940, 0.240, 0.268));
    b.rides("pedals", [0.415f32, 0.325, 0.235].iter().fold(Mesh::default(), |g, &y| g.with(&boxed(c(1.225, y, 0.300), [0.026, 0.034, 0.006], 0.004)).with(&rod(c(1.220, y, 0.300), c(1.120, y, 0.440), 0.006))), Finish::Alloy, 1.6, "front bulkhead");
    b.lump("gear lever", rod(c(1.560, 0.0, 0.285), c(1.530, 0.0, 0.400), 0.006).with(&blob(Vec3::splat(0.022)).moved(c(1.528, 0.0, 0.412))).with(&turned(c(1.560, 0.0, 0.276), Vec3::Y, &[[0.0, 0.050], [0.02, 0.040], [0.05, 0.014], [0.05, 0.0]], 32)), Finish::Black, 1.2, "gear lever");
    b.inner("belt buckle ~", boxed(c(1.860, 0.090, 0.330), [0.010, 0.040, 0.014], 0.005), Finish::Red, 0.2, "seat ~");
}

fn joints(b: &mut Bench) {
    for l in legs(&[(Mesh::default(), Mesh::default()), (Mesh::default(), Mesh::default())]) {
        l.hold(b);
    }
    for (x, y, reach, kn) in [
        ("front body", "middle body", 0.03, 7.0), ("rear body", "middle body", 0.03, 7.0), ("flank ~", "middle body", 0.03, 6.0),
        ("front body", "front wheel tub ~", 0.08, 6.0), ("rear body", "rear wheel tub ~", 0.08, 6.0), ("front body", "cowl tube", 0.07, 6.0), ("front body", "screen post ~", 0.07, 6.0),
        ("middle body", "sill tube ~", 0.14, 7.0), ("middle body", "roof bow", 0.05, 7.0), ("middle body", "roof rail ~", 0.06, 7.0), ("middle body", "screen post ~", 0.06, 6.0), ("middle body", "side post ~", 0.12, 6.0), ("rear body", "deck rail ~", 0.07, 6.0),
        ("cowl tube", "front upper tube ~", 0.08, 24.0), ("cowl tube", "screen post ~", 0.09, 22.0), ("screen post ~", "hinge post ~", 0.16, 24.0), ("screen post ~", "roof bow", 0.07, 26.0), ("roof rail ~", "roof bow", 0.06, 26.0), ("roof rail ~", "rear wall upper tube", 0.08, 26.0),
        ("side post ~", "roof rail ~", 0.06, 26.0), ("side post ~", "sill tube ~", 0.06, 28.0), ("deck rail ~", "roof rail ~", 0.09, 22.0), ("deck rail ~", "tail crossmember", 0.24, 18.0),
        ("nose bar", "front lower tube ~", 0.12, 18.0), ("nose bar", "front body", 0.12, 4.0), ("canopy frame lining", "canopy frame", 0.04, 4.0),
        ("bulkhead lining", "engine bulkhead", 0.13, 2.0), ("roof lining", "roof bow", 0.09, 1.5), ("roof lining", "roof rail ~", 0.12, 1.5),
    ] {
        b.weld(x, y, reach, 0.045, kn);
    }
    b.weld("windscreen", "canopy frame", 0.04, 0.05, 3.0);
    b.weld("side window ~", "middle body", 0.06, 0.06, 2.0);
    b.weld("lower window ~", "middle body", 0.04, 0.08, 1.5);
    b.weld("headlamp panel", "nose bar", 0.09, 0.10, 2.0);
    b.weld("headlamp", "headlamp panel", 0.07, 0.10, 1.0);
    b.weld("tail panel", "rear body", 0.05, 0.10, 2.0);
    b.weld("tail lamp", "tail panel", 0.03, 0.10, 1.0);
    b.weld("tail mesh", "tail panel", 0.03, 0.10, 1.5);
    b.weld("step mat", "front body", 0.03, 0.10, 1.5);
    b.weld("dash", "scuttle upper tube", 0.10, 0.14, 4.0);
    b.bolt("canopy frame", "roof bow", c(1.525, 0.560, 0.795), 16.0);
    b.bolt("canopy frame", "cowl tube", c(0.660, 0.450, 0.475), 8.0);
    b.bolt("engine lid", "deck rail ~", c(3.360, 0.520, 0.670), 7.0);
    b.bolt_once("engine lid", "rear wall upper tube", c(2.100, 0.0, 0.780), 8.0);
    b.bolt("steering rack", "front lower tube ~", c(0.930, 0.33, 0.235), 12.0);
    b.bolt("engine block", "rear lower tube ~", c(2.560, 0.24, 0.260), 30.0);
    b.bolt("gearbox", "rear lower tube ~", c(3.120, 0.25, 0.310), 30.0);
    b.bolt_once("radiator", "tail crossmember", c(3.430, 0.22, 0.600), 5.0);
    b.bolt_once("radiator", "tail post left", c(3.430, 0.43, 0.560), 5.0);
    b.bolt_once("fuel tank", "rear upper tube right", c(2.560, -0.50, 0.560), 14.0);
    b.bolt_once("fuel tank", "rear lower tube right", c(2.560, -0.50, 0.270), 14.0);
    b.bolt_once("battery", "rear lower tube left", c(2.480, 0.50, 0.260), 8.0);
    b.bolt_once("silencer", "rear lower tube right", c(3.250, -0.34, 0.360), 4.0);
    b.bolt("seat ~", "floor", c(1.480, 0.325, 0.200), 9.0);
    b.bolt("seat ~", "floor", c(1.850, 0.325, 0.190), 9.0);
    b.bolt_once("instrument panel", "dash", c(1.200, 0.600, 0.540), 2.0);
    b.bolt_once("gear lever", "floor", c(1.560, 0.0, 0.275), 3.0);
    b.bolt_once("steering column", "dash", c(1.140, 0.325, 0.480), 7.0);
    b.bolt_once("steering column", "front bulkhead", c(1.090, 0.320, 0.400), 6.0);
}

fn make() -> (Vec<Piece>, Vec<Fix>) {
    let mut b = Bench::default();
    works(&mut b);
    inside(&mut b);
    panels(&mut b);
    joints(&mut b);
    settle(&mut b.parts, CAR.weighs);
    b.done()
}
