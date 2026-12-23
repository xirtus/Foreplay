// SPDX-License-Identifier: MPL-2.0
//! Taffeta: a low red two-seater of the late seventies with its engine behind the seats. A steel
//! skin of two soft bowls meeting at a black waist line, over a cage of thin tubes, with plastic
//! tubs for a floor and a roof panel that lifts off.

use crate::kit::{Bench, Car, Drives, Finish, Piece, Trim, Tyre, at, blob, boxed, bullet, coil, ellipse, laminated, metal, resample, rod, toughened, turned};
use crate::rig::Fix;
use crate::shape::{Curve, Mesh, ease, path, polygon};
use crate::vehicle::{Matter, MatterKind};
use crate::works::{Loft, beam, blade, cast_wheel, vee_eight};
use bevy_math::{Quat, Vec2, Vec3};
use std::f32::consts::{PI, TAU};
use std::sync::LazyLock;

pub const CAR: Car = Car {
    name: "taffeta",
    trim: Trim { paint: [0.46, 0.006, 0.006], second: [0.02; 3], metal: 0.0, seats: [0.42, 0.22, 0.10], carpet: [0.16, 0.08, 0.04] },
    weighs: 1230.0,
    drives: Drives { low: true, top_speed: 69.0, to_sixty: 6.6, grip: 1.1, front_drive: 0.0, redline_rpm: 7700.0, drag_area: 0.64, spring: 40_000.0 },
    make,
};

pub(crate) const AXLE: f32 = 0.980;
pub(crate) const REAR: f32 = 3.320;
pub(crate) const TRACK: f32 = 1.460;
pub(crate) const TYRE: Tyre = Tyre { r: 0.3215, wide: 0.205, bead: 0.1810, hub: 0.312, blocks: false };

/// `x` behind the nose, `y` left of the middle, `z` above the road.
pub(crate) fn c(x: f32, y: f32, z: f32) -> Vec3 {
    at(x - AXLE, y, z)
}

/// The same place read back: x, distance from the middle, z.
pub(crate) fn r(p: Vec3) -> Vec3 {
    Vec3::new(AXLE - p.z, p.x.abs(), p.y)
}

/// Stations of the skin, nose to tail: x, then height in the middle, wing crest (y, z), widest
/// point (y, z), and lower edge (y, z).
const LINES: [[f32; 8]; 25] = [
    [0.002, 0.506, 0.060, 0.504, 0.120, 0.495, 0.080, 0.470],
    [0.012, 0.540, 0.150, 0.532, 0.255, 0.494, 0.180, 0.440],
    [0.035, 0.571, 0.260, 0.562, 0.420, 0.490, 0.330, 0.410],
    [0.075, 0.594, 0.380, 0.584, 0.550, 0.486, 0.470, 0.370],
    [0.140, 0.617, 0.500, 0.605, 0.650, 0.482, 0.580, 0.330],
    [0.240, 0.643, 0.590, 0.630, 0.727, 0.480, 0.670, 0.285],
    [0.400, 0.675, 0.655, 0.667, 0.785, 0.478, 0.735, 0.240],
    [0.600, 0.708, 0.698, 0.710, 0.822, 0.478, 0.775, 0.228],
    [0.800, 0.736, 0.722, 0.744, 0.840, 0.486, 0.782, 0.215],
    [0.980, 0.757, 0.733, 0.762, 0.845, 0.492, 0.782, 0.206],
    [1.200, 0.778, 0.735, 0.765, 0.842, 0.487, 0.779, 0.200],
    [1.380, 0.790, 0.736, 0.760, 0.837, 0.480, 0.778, 0.195],
    [1.600, 0.786, 0.738, 0.755, 0.833, 0.478, 0.789, 0.181],
    [1.900, 0.776, 0.742, 0.757, 0.832, 0.478, 0.792, 0.178],
    [2.200, 0.780, 0.748, 0.766, 0.838, 0.480, 0.793, 0.178],
    [2.500, 0.815, 0.754, 0.785, 0.846, 0.483, 0.798, 0.181],
    [2.750, 0.857, 0.757, 0.808, 0.851, 0.487, 0.805, 0.188],
    [3.000, 0.861, 0.755, 0.831, 0.857, 0.490, 0.811, 0.205],
    [3.320, 0.857, 0.746, 0.848, 0.860, 0.494, 0.806, 0.235],
    [3.600, 0.850, 0.730, 0.850, 0.853, 0.492, 0.796, 0.250],
    [3.850, 0.846, 0.710, 0.847, 0.837, 0.488, 0.775, 0.262],
    [4.020, 0.846, 0.682, 0.846, 0.808, 0.485, 0.745, 0.266],
    [4.100, 0.849, 0.662, 0.847, 0.783, 0.485, 0.720, 0.270],
    [4.140, 0.851, 0.650, 0.848, 0.764, 0.485, 0.700, 0.275],
    [4.156, 0.849, 0.644, 0.846, 0.754, 0.485, 0.690, 0.280],
];

static SKIN: LazyLock<Loft> = LazyLock::new(|| Loft::new(&LINES, |a| ease(0.10, 1.05, a), 1.7, 0.35));

/// The hollow that starts in the door and deepens to the black mouth behind it.
const MOUTH: f32 = 2.660;
fn hollow(x: f32, z: f32) -> f32 {
    if !(2.05..MOUTH).contains(&x) {
        return 0.0;
    }
    let k = (x - 2.05) / (MOUTH - 2.05);
    let (mid, half) = (0.600 + 0.034 * k, 0.022 + 0.080 * k);
    0.056 * ease(0.0, 1.0, k).powf(1.15) * ease(half + 0.018, half - 0.022, (z - mid).abs())
}

/// The skin from above.
fn top(x: f32, y: f32) -> Vec3 {
    c(x, y, SKIN.top(x, y))
}

/// The skin from the side, `out` proud of it.
fn side(x: f32, z: f32, out: f32) -> Vec3 {
    c(x, SKIN.side(x, z) - hollow(x, z) + out, z)
}

fn half_skin() -> Mesh {
    SKIN.half(0.0082, 168, |x, y, z| {
        // a slight brow round each wheel
        let brow = if y > 0.70 { [AXLE, REAR].iter().map(|u| ease(0.030, 0.012, (Vec2::new(x - u, z - 0.325).length() - ARCH).abs())).sum::<f32>() * 0.0045 } else { 0.0 };
        c(x, y + brow - if y > 0.7 { hollow(x, z) } else { 0.0 }, z)
    })
}

const ARCH: f32 = 0.363;
/// Wheel openings; negative inside.
fn arch(p: Vec3) -> f32 {
    let q = r(p);
    if q.y < 0.62 {
        return 0.1;
    }
    [AXLE, REAR].iter().map(|u| {
        let d = Vec2::new(q.x - u, q.z - 0.325);
        if d.y > 0.0 { Vec2::new(d.x, d.y * 1.028).length() - ARCH } else { d.x.abs() - ARCH + 0.03 * d.y.abs() }
    }).fold(1.0, f32::min)
}

/// Half a shut line.
pub(crate) const GAP: f32 = 0.0024;
const WAIST: f32 = 0.482;

/// From above: negative inside the outline.
fn lid(k: &'static [[f32; 2]], round: f32) -> impl Fn(Vec3) -> f32 {
    let mut v: Vec<Vec2> = k.iter().map(|p| Vec2::from(*p)).collect();
    v.extend(k.iter().rev().map(|p| Vec2::new(p[0], -p[1])));
    move |p| if p.y < 0.55 { 1.0 } else { polygon(Vec2::new(AXLE - p.z, p.x.abs()), &v, round) }
}

const FRONT_LID: [[f32; 2]; 3] = [[0.225, 0.330], [1.02, 0.395], [1.275, 0.415]];
const ENGINE_LID: [[f32; 2]; 3] = [[2.885, 0.442], [3.70, 0.486], [4.070, 0.515]];
const POD: [[f32; 2]; 4] = [[0.435, 0.418], [0.705, 0.418], [0.705, 0.622], [0.435, 0.598]];
const VENT: [[f32; 2]; 4] = [[0.775, 0.455], [1.005, 0.455], [1.005, 0.620], [0.775, 0.620]];
const BANK: [f32; 4] = [2.960, 3.440, 0.060, 0.420];

fn four(k: [[f32; 2]; 4], round: f32) -> impl Fn(Vec3) -> f32 {
    let v = k.map(Vec2::from);
    move |p| if p.y < 0.55 { 1.0 } else { polygon(Vec2::new(AXLE - p.z, p.x.abs()), &v, round) }
}

/// The hole the people sit in, screen foot to rear window.
fn cockpit(p: Vec3) -> f32 {
    let q = r(p);
    if q.z < 0.60 {
        return 1.0;
    }
    polygon(Vec2::new(q.x, q.y), &[[1.392, -0.1], [1.397, 0.2], [1.417, 0.38], [1.457, 0.52], [1.517, 0.612], [1.580, 0.660], [1.640, 0.694], [2.100, 0.700], [2.560, 0.704], [2.790, 0.704], [2.806, 0.60], [2.806, -0.1]].map(Vec2::from), 0.0)
}

fn door(p: Vec3) -> f32 {
    let q = r(p);
    if q.y < 0.60 { 1.0 } else { polygon(Vec2::new(q.x, q.z), &[[1.478, 0.236], [2.500, 0.236], [2.522, 0.45], [2.560, 0.95], [1.640, 0.95], [1.580, 0.76], [1.500, 0.45]].map(Vec2::from), 0.022) }
}

/// A sheet with rows of blades pressed up out of it, each open to the rear. `f` takes place along,
/// place across and how far the blade stands up there.
pub(crate) fn blades(n: usize, across: usize, tall: f32, f: impl Fn(f32, f32, f32) -> Vec3) -> Mesh {
    let m = Mesh::grid(n * 10, across, |a, b| {
        let k = (a * n as f32 + 1e-4).fract();
        let w = ease(0.0, 0.04, b) * ease(1.0, 0.96, b);
        f(a, b, tall * w * ease(0.0, 0.85, k) * if k > 0.95 { 0.0 } else { 1.0 })
    });
    let row = across + 1;
    // the step behind each blade is left open
    let tris = m.tris.iter().filter(|t| {
        let i = (t.iter().min().copied().unwrap_or(0) as usize / row) % 10;
        let b = t[0] as usize % row;
        i != 9 || b < 3 || b > across - 3
    }).copied().collect();
    Mesh { tris, points: m.points }.tidy()
}

pub(crate) fn grp() -> Matter {
    // glass mat in resin: springs back until it cracks
    Matter { kind: MatterKind::Metal, density: 1700.0, young: 9.0e9, poisson: 0.32, yield_curve: vec![[0.0, 9.0e7], [0.02, 9.5e7]], fail_strain: 0.025, ..Matter::default() }
}

pub(crate) fn alloy() -> Matter {
    Matter { density: 2700.0, young: 7.0e10, poisson: 0.33, rate_c: 0.0, ..metal(1.3e8, 2.4e8, 0.35) }
}

/// Everything painted that is cut from the skin.
fn panels(b: &mut Bench) {
    let mild = metal(1.95e8, 3.2e8, 0.75);
    let fold = |m: Mesh, r: f32, d: f32| m.hem(r, d, |p| p.x.abs() > 1e-4);
    let skin = half_skin();
    let (front, engine, pod, vent) = (lid(&FRONT_LID, 0.022), lid(&ENGINE_LID, 0.030), four(POD, 0.012), four(VENT, 0.006));
    let bank = |p: Vec3| {
        let q = r(p);
        if q.z < 0.6 { 1.0 } else { (BANK[0] - q.x).max(q.x - BANK[1]).max(BANK[2] - q.y).max(q.y - BANK[3]) }
    };
    let step = |p: Vec3| {
        let q = r(p);
        if q.y < 0.7 { 1.0 } else { ((q.x - MOUTH).abs() - 0.006).max((q.z - 0.634).abs() - 0.094) }
    };
    let low = |p: Vec3| r(p).z - WAIST;
    b.stage = 3;
    let whole = skin.drop(arch).drop(cockpit).drop(|p| door(p) - GAP);
    let fore = |p: Vec3| r(p).x - 2.0;
    // upper half of the front, nose to screen, in one piece as if there were no seams
    let nose = whole.keep(fore).drop(low).drop(|p| front(p) - GAP).drop(|p| pod(p) - GAP).drop(|p| vent(p) - 0.0005);
    b.sheet("front body", fold(nose, 0.0022, 0.013).both(), Finish::Paint, 0.9, 21.0, &mild);
    let tail = whole.drop(fore).drop(low).drop(|p| engine(p) - GAP).drop(step);
    b.sheet("rear body", fold(tail, 0.0022, 0.013).both(), Finish::Paint, 0.9, 27.0, &mild);
    // below the black line
    let under = whole.keep(low);
    b.sheet("sill panel ~", fold(under.keep(|p| (1.2 - r(p).x).max(r(p).x - 3.1)), 0.0018, 0.010), Finish::Paint, 0.9, 6.5, &mild);
    b.sheet("front corner ~", fold(under.keep(|p| r(p).x - 0.8).drop(|p| r(p).x - 0.420), 0.0018, 0.010), Finish::Paint, 0.9, 1.0, &mild);
    b.sheet("rear corner ~", fold(under.keep(|p| 3.5 - r(p).x).drop(|p| 3.862 - r(p).x), 0.0018, 0.010), Finish::Paint, 0.9, 1.0, &mild);
    b.stage = 6;
    b.sheet("door ~", fold(skin.drop(cockpit).keep(|p| door(p) + GAP), 0.0022, 0.020), Finish::Paint, 0.9, 9.5, &mild);
    b.stage = 8;
    let cover = skin.keep(|p| front(p) + GAP);
    b.sheet("front lid", fold(cover.clone(), 0.0022, 0.012).both(), Finish::Paint, 1.2, 7.5, &alloy());
    let ribs = |p: Vec3| {
        let inside = front(p);
        let brace = ((r(p).y - 0.36 * ((r(p).x - 0.72) / 0.42).abs()).abs() - 0.035).min((r(p).x - 0.72).abs() - 0.04);
        (-(inside + 0.070)).min(brace).max(inside + 0.012)
    };
    b.sheet("front lid frame", cover.offset(-0.016).keep(ribs).hem(0.004, 0.006, |p| p.x.abs() > 1e-4).both(), Finish::Under, 1.0, 3.0, &alloy());
    b.sheet("lamp pod ~", fold(skin.keep(|p| pod(p) + GAP), 0.0022, 0.012), Finish::Paint, 1.0, 1.2, &mild);
    b.sheet("lamp vent ~", blades(6, 30, 0.010, |a, t, up| top(0.7725 + 0.235 * a, 0.4525 + 0.170 * t) + Vec3::Y * (up - 0.004)), Finish::Black, 1.2, 0.4, &alloy());
    let deck = skin.keep(|p| engine(p) + GAP);
    b.sheet("engine lid", fold(deck.drop(bank), 0.0022, 0.013).both(), Finish::Paint, 1.2, 10.0, &alloy());
    b.sheet("engine lid louvres ~", blades(13, 50, 0.011, |a, t, up| top(BANK[0] - 0.004 + (BANK[1] - BANK[0] + 0.008) * a, BANK[2] - 0.004 + (BANK[3] - BANK[2] + 0.008) * t) + Vec3::Y * (up - 0.0015)), Finish::Black, 1.2, 1.3, &alloy());
    b.sheet("engine lid frame", deck.offset(-0.018).keep(|p| {
        let i = engine(p);
        let brace = ((r(p).x - 3.52).abs() - 0.045).min(r(p).y - 0.035);
        (-(i + 0.040)).min(brace).max(i + 0.012)
    }).hem(0.004, 0.006, |p| p.x.abs() > 1e-4).both(), Finish::Under, 1.0, 3.6, &alloy());
    // the black line that ties both halves, broken only by the wheels
    let line = |a: f32, z: f32| {
        let n = ((z - a) / 0.02).max(3.0) as usize;
        let l: Vec<Vec3> = (0..=n).map(|i| side(a + (z - a) * i as f32 / n as f32, WAIST, 0.0008)).collect();
        Mesh::sweep(&l, &ellipse(0.0030, 0.0068, 12), true, false, |_| Vec3::Y, |_| 1.0)
    };
    let mid = |a: f32| (AXLE + a * 0.329, REAR + a * 0.329);
    for (stage, n, on, runs) in [
        (3, "front waist line ~", "front body", vec![(0.415, mid(-1.0).0), (mid(1.0).0, 1.476)]),
        (6, "door waist line ~", "door ~", vec![(1.484, 2.526)]),
        (3, "rear waist line ~", "rear body", vec![(2.534, mid(-1.0).1), (mid(1.0).1, 3.865)]),
    ] {
        b.stage = stage;
        b.rides(n, runs.iter().fold(Mesh::default(), |m, k| m.with(&line(k.0, k.1))), Finish::Black, 0.3, on);
    }
    b.stage = 7;
    b.sheet("side intake ~", Mesh::grid(10, 26, |s, t| {
        // four dark walls running in behind the mouth
        let a = t * TAU;
        let (k, n) = (a.cos(), a.sin());
        let e = (k.abs().powi(8) + n.abs().powi(8)).powf(-0.125);
        let (d, z) = (0.034 * e * k, 0.634 + 0.092 * e * n);
        c(MOUTH - 0.004 + 0.16 * s, side(MOUTH + 0.004, z, 0.0).x - 0.036 + d - 0.05 * s, z)
    }), Finish::Black, 2.5, 0.6, &grp());
}

/// Where the sails stand: height and place of their ridge, and of their outer foot.
fn ridge(x: f32) -> (f32, f32) {
    let k = Curve::at_knots(vec![2.55, 2.62, 2.75, 2.90, 3.05, 3.20, 3.35, 3.50, 3.65, 3.80, 3.87], [1.056, 1.055, 1.040, 1.007, 0.968, 0.931, 0.899, 0.875, 0.860, 0.8505, 0.847].map(|z| [z]).to_vec());
    (0.546 + 0.066 * (x - 2.60) / 1.18, k.at(x)[0])
}
fn foot(x: f32) -> Vec3 {
    let k = Curve::at_knots(vec![2.55, 2.75, 2.90, 3.15, 3.32, 3.50, 3.80, 3.87], [0.710, 0.709, 0.703, 0.684, 0.668, 0.656, 0.642, 0.638].map(|z| [z]).to_vec());
    let y = k.at(x)[0];
    c(x, y, top(x, y).y - 0.001)
}
fn roof(x: f32) -> f32 {
    let k = [[1.960, 1.085], [2.060, 1.106], [2.200, 1.117], [2.380, 1.117], [2.550, 1.106], [2.660, 1.092], [2.710, 1.080], [2.738, 1.064]];
    Curve::at_knots(k.map(|k| k[0]).to_vec(), k.map(|k| [k[1]]).to_vec()).at(x)[0]
}

/// Outer face of a sail, ridge to foot.
fn sail(x: f32, t: f32) -> Vec3 {
    let ((yr, zr), f) = (ridge(x), foot(x));
    let (y, z) = (f.x, f.y);
    let zr = zr.max(z + 0.0015);
    let k = Curve::new(&[[yr, zr], [yr + 0.014, zr - 0.10 * (zr - z)], [yr + (y - yr) * 0.45, zr - 0.44 * (zr - z)], [y - 0.030 * ((zr - z) / 0.2).min(1.0), z + 0.12 * (zr - z)], [y, z]]);
    let [y, z] = k.at(k.len() * t);
    c(x, y, z)
}

const SLATS: [[f32; 2]; 7] = [[2.612, 0.850], [2.600, 1.006], [2.665, 1.010], [2.80, 0.975], [2.93, 0.932], [3.030, 0.894], [2.93, 0.862]];

const SCREEN_LOW: [[f32; 3]; 6] = [[0.0, 1.380, 0.797], [0.20, 1.385, 0.797], [0.38, 1.405, 0.795], [0.52, 1.445, 0.788], [0.615, 1.505, 0.781], [0.664, 1.566, 0.779]];
const SCREEN_HIGH: [[f32; 3]; 6] = [[0.0, 1.960, 1.085], [0.20, 1.963, 1.083], [0.34, 1.970, 1.077], [0.44, 1.984, 1.067], [0.49, 1.998, 1.057], [0.515, 2.016, 1.046]];

fn screen(t: f32, h: f32) -> Vec3 {
    let line = |k: &[[f32; 3]]| Curve::new(&k.iter().map(|p| c(p[1], p[0], p[2]).to_array()).collect::<Vec<_>>());
    let (a, b) = (line(&SCREEN_LOW), line(&SCREEN_HIGH));
    Vec3::from(a.at(a.len() * t)).lerp(Vec3::from(b.at(b.len() * t)), h) + Vec3::new(0.0, 0.014, 0.008) * (h * PI).sin() * (1.0 - 0.6 * t)
}

/// How far out the side glass stands at a height.
fn flank(z: f32) -> f32 {
    0.703 - 0.545 * (z - 0.770) - 0.10 * (z - 0.770).powi(2)
}

/// Screen, roof panel, hoop with its sails, and glass.
fn upper(b: &mut Bench) {
    let mild = metal(1.95e8, 3.2e8, 0.75);
    let hot = metal(2.8e8, 4.1e8, 0.55);
    b.stage = 3;
    let louvre = SLATS.map(Vec2::from);
    let open = |p: Vec3| if p.y < 0.6 { 1.0 } else { polygon(Vec2::new(r(p).x, r(p).z), &louvre, 0.010) };
    let (na, nb) = (24usize, 144usize);
    let xa = |a: f32| 2.557 + (2.738 - 2.557) * a;
    let xb = |a: f32| 2.738 + (3.862 - 2.738) * a;
    let hoop = Mesh::grid(na, 60, |a, t| {
        let x = xa(a);
        let (yr, zr) = ridge(x);
        let zc = roof(x);
        let k = Curve::new(&[[0.0, zc], [0.30, zc - 0.005 - 0.3 * (zc - 1.064).max(0.0) * 0.05], [0.44, 0.35 * zr + 0.65 * zc - 0.004], [yr - 0.035, zr + 0.13 * (zc - zr)], [yr, zr]]);
        let [y, z] = k.at(k.len() * t);
        c(x, if t == 0.0 { 0.0 } else { y }, z)
    });
    let outer = Mesh::grid(na, 40, |a, t| sail(xa(a), t)).with(&Mesh::grid(nb, 40, |a, t| sail(xb(a), t)));
    let inner = Mesh::grid(nb, 26, |a, t| {
        let x = xb(a);
        let (yr, zr) = ridge(x);
        let y = yr - 0.060;
        let z = top(x, y).y - 0.001;
        let zr = zr.max(foot(x).y + 0.0015);
        let k = Curve::new(&[[y - 0.004, z], [y, z + 0.10 * (zr - z)], [y + 0.012, zr - 0.18 * (zr - z)], [y + 0.030, zr - 0.02 * (zr - z)], [yr, zr]]);
        let [y, z] = k.at(k.len() * t);
        c(x, y, z)
    });
    let shell = hoop.with(&outer).with(&inner).weld(1e-4).drop(open);
    b.sheet("roof hoop", shell.hem(0.0022, 0.012, |p| open(p).abs() < 0.004 || r(p).x < 2.56 || (r(p).x < 2.75 && r(p).y < 0.50)).both(), Finish::Paint, 0.9, 11.0, &mild);
    // behind each opening, black slats standing on edge
    let slats = blades(15, 44, 0.013, |a, t, up| {
        let x = 2.588 + 0.470 * a;
        let p = sail(x, 0.03 + 0.94 * t);
        p + Vec3::new(0.8, 0.6, 0.0) * (up - 0.014)
    });
    b.sheet("quarter louvre ~", slats.keep(|p| open(p + Vec3::new(0.8, 0.6, 0.0) * 0.010) - 0.010), Finish::Black, 1.0, 1.4, &mild);
    // screen and its frame
    let edge = |n: usize, h: f32| (0..=n).map(|i| screen(i as f32 / n as f32, h)).collect::<Vec<_>>();
    let pillar: Vec<Vec3> = path(&[c(1.545, 0.688, 0.755), c(1.600, 0.672, 0.800), c(1.700, 0.640, 0.866), c(1.800, 0.607, 0.931), c(1.900, 0.573, 0.991), c(1.985, 0.543, 1.036), c(2.024, 0.528, 1.050)], 0.012);
    b.sheet("screen pillar ~", Mesh::sweep(&pillar, &ellipse(0.013, 0.023, 20), true, false, |_| Vec3::new(-0.75, 0.0, 0.66), |_| 1.0), Finish::Paint, 1.6, 3.0, &hot);
    let lead = |y: f32| 2.004 + 0.050 * (y / 0.53).abs().powf(2.6);
    b.sheet("screen header", Mesh::grid(12, 70, |s, t| {
        let a = screen(t, 1.0);
        let y = a.x * (1.0 + 0.02 * s);
        let x = r(a).x + (lead(y) - 0.003 - r(a).x) * s;
        let z = panel(x, y);
        c(x, if t == 0.0 { 0.0 } else { y }, a.y + (z - a.y) * ease(0.0, 0.45, s))
    }).both().hem(0.002, 0.014, |_| true), Finish::Paint, 1.2, 3.0, &hot);
    b.stage = 9;
    b.sheet("roof panel", Mesh::grid(60, 60, |s, t| {
        let y = 0.545 * t;
        let x = lead(y) + (2.5535 - lead(y)) * s;
        c(x, y, panel(x, y) + 0.0015)
    }).both().hem(0.004, 0.018, |_| true), Finish::Black, 4.0, 8.0, &grp());
    b.stage = 5;
    b.sheet("windscreen", Mesh::grid(60, 34, screen).flipped().both(), Finish::Glass, 6.0, 12.5, &laminated());
    let foot: Vec<Vec3> = edge(60, 0.0);
    b.rides("windscreen seal", Mesh::sweep(&foot, &ellipse(0.008, 0.009, 12), true, false, |_| Vec3::Y, |_| 1.0).both().with(&Mesh::sweep(&edge(60, 1.0), &ellipse(0.005, 0.006, 12), true, false, |_| Vec3::Y, |_| 1.0).both()), Finish::Rubber, 1.0, "front body");
    let rear = |y: f32, h: f32| c(2.802 - 0.060 * h - 0.012 * (y / 0.5).powi(2), y, 0.862 + 0.196 * h - 0.018 * (y / 0.5).powi(2) * h);
    b.sheet("rear window", Mesh::grid(24, 90, |h, t| rear((t * 2.0 - 1.0) * (0.500 - 0.012 * h), h)), Finish::Pane, 4.0, 2.6, &toughened());
    b.rides("rear window seal", Mesh::sweep(&resample(&(0..80).map(|i| {
        let q = i as f32 / 20.0;
        let (y, h) = match i / 20 { 0 => (q, 0.0), 1 => (1.0, q - 1.0), 2 => (3.0 - q, 1.0), _ => (0.0, 4.0 - q) };
        rear((y * 2.0 - 1.0) * 0.496, h)
    }).collect::<Vec<_>>(), 240), &ellipse(0.007, 0.007, 10), true, true, |_| Vec3::Z, |_| 1.0), Finish::Rubber, 0.6, "roof hoop");
    b.stage = 6;
    let pane = Mesh::grid(120, 40, |s, t| { let z = 0.745 + 0.315 * t; c(1.56 + 1.02 * s, flank(z) - 0.008, z) });
    let shape = [[1.600, 0.70], [1.600, 0.782], [1.700, 0.852], [1.820, 0.930], [1.930, 0.994], [2.030, 1.040], [2.070, 1.049], [2.480, 1.049], [2.520, 1.030], [2.560, 0.92], [2.580, 0.70]].map(Vec2::from);
    b.sheet("door glass ~", pane.keep(|p| polygon(Vec2::new(r(p).x, r(p).z), &shape, 0.0)), Finish::Pane, 4.0, 3.4, &toughened());
    let l: Vec<Vec3> = (0..=50).map(|i| { let x = 1.650 + 0.890 * i as f32 / 50.0; c(x, 0.7045, top(x, 0.706).y + 0.002) }).collect();
    b.rides("belt strip ~", Mesh::sweep(&l, &ellipse(0.0060, 0.0050, 12), true, false, |_| Vec3::Y, |_| 1.0), Finish::Black, 0.3, "door ~");
    let m = c(1.735, 0.845, 0.852);
    b.rides("mirror ~", boxed(m, [0.080, 0.050, 0.030], 0.026).with(&rod(m - Vec3::new(0.03, 0.03, 0.0), c(1.735, 0.755, 0.758), 0.012)), Finish::Black, 0.7, "door ~");
    b.rides("mirror glass ~", boxed(m - Vec3::Z * 0.030, [0.062, 0.034, 0.0015], 0.001), Finish::Mirror, 0.1, "door ~");
    b.rides("door handle ~", boxed(side(2.44, 0.742, 0.002), [0.007, 0.008, 0.040], 0.005), Finish::Black, 0.2, "door ~");
}

/// Height of roof and header at a place.
fn panel(x: f32, y: f32) -> f32 {
    let k = (y / 0.545).abs();
    roof(x) - 0.016 * k.powi(2) - 0.036 * k.powi(6)
}

/// Bumpers, lamps and the black work at both ends.
fn ends(b: &mut Bench) {
    let bar = metal(2.6e8, 4.0e8, 0.6);
    let skin = Matter { density: 1200.0, young: 1.6e9, poisson: 0.4, yield_curve: vec![[0.0, 2.4e7], [0.5, 4.0e7]], fail_strain: 0.9, ..metal(1.0, 1.0, 1.0) };
    let plan = |v: &[[f32; 2]]| v.iter().map(|p| [p[0] - AXLE, p[1]]).collect::<Vec<_>>();
    b.stage = 9;
    let nose = plan(&[[-0.026, 0.0], [-0.014, 0.25], [0.009, 0.42], [0.049, 0.557], [0.116, 0.664], [0.222, 0.745], [0.415, 0.806]]);
    let lip = [[-0.055, 0.530], [-0.018, 0.537], [0.001, 0.532], [0.010, 0.518], [0.013, 0.495], [0.013, 0.452], [0.009, 0.428], [-0.004, 0.413], [-0.024, 0.409], [-0.060, 0.412]];
    b.sheet("front bumper", blade(&nose, &lip, 1.0).both().hem(0.003, 0.006, |_| true), Finish::Black, 3.5, 8.0, &skin);
    b.sheet("front bumper bar", beam(&[c(0.110, -0.52, 0.470), c(0.045, -0.36, 0.470), c(0.022, 0.0, 0.470), c(0.045, 0.36, 0.470), c(0.110, 0.52, 0.470)], 0.020, 0.040), Finish::Under, 2.0, 7.0, &bar);
    let within = |m: Mesh, lo: f32, hi: f32| m.keep(|p| (lo - r(p).y).max(r(p).y - hi));
    b.rides("front turn lamp ~", within(blade(&nose, &[[0.012, 0.500], [0.0165, 0.497], [0.0175, 0.472], [0.0165, 0.447], [0.012, 0.444]], 1.0), 0.440, 0.625), Finish::Amber, 0.3, "front bumper");
    let chin = plan(&[[0.022, 0.0], [0.034, 0.25], [0.057, 0.42], [0.097, 0.55], [0.162, 0.650], [0.262, 0.728], [0.425, 0.786]]);
    let mouth = |p: Vec3| polygon(Vec2::new(r(p).y, r(p).z), &[[-0.6, 0.244], [0.500, 0.244], [0.514, 0.384], [-0.6, 0.384]].map(Vec2::from), 0.012);
    b.sheet("front valance", blade(&chin, &[[-0.010, 0.412], [-0.012, 0.380], [-0.016, 0.330], [-0.027, 0.275], [-0.044, 0.232], [-0.070, 0.210], [-0.115, 0.203]], 1.0).drop(mouth).both().hem(0.0025, 0.016, |_| true), Finish::Paint, 3.0, 3.5, &grp());
    // bright egg-crate, a hand's breadth behind the mouth
    let set = |y: f32| 0.088 + 0.36 * (y.abs() / 0.6).powf(2.8) * 0.30;
    let mut g = Mesh::default();
    for i in 0..=37 {
        let y = -0.518 + 0.028 * i as f32;
        g.add(&boxed(c(set(y), y, 0.312), [0.0008, 0.076, 0.012], 0.0006));
    }
    for i in 0..=5 {
        let z = 0.240 + 0.0288 * i as f32;
        let l: Vec<Vec3> = (0..=40).map(|i| { let y = -0.522 + 1.044 * i as f32 / 40.0; c(set(y), y, z) }).collect();
        g.add(&Mesh::sweep(&l, &[[-0.012, -0.0008], [0.012, -0.0008], [0.012, 0.0008], [-0.012, 0.0008]].map(Vec2::from), true, false, |_| Vec3::Y, |_| 1.0));
    }
    b.caged("grille", g, Mesh::grid(50, 8, |s, t| { let y = -0.522 + 1.044 * s; c(set(y), y, 0.238 + 0.148 * t) }), Finish::Alloy, 1.2, 1.6, &alloy());
    let v = Vec3::Y;
    // lamps lie under their pods until they are wanted
    b.stage = 8;
    let l = c(0.560, 0.512, 0.630);
    b.lump("lamp motor ~", boxed(l - v * 0.055, [0.085, 0.012, 0.115], 0.006).with(&turned(l - v * 0.05 + Vec3::X * 0.095, Vec3::X, &[[0.0, 0.0], [0.0, 0.030], [0.050, 0.030], [0.056, 0.0]], 24)), Finish::Black, 3.2, "lamp ~");
    b.lump("headlamp ~", turned(l - v * 0.04, v, &[[0.0, 0.0], [0.004, 0.055], [0.030, 0.086], [0.046, 0.088], [0.052, 0.082], [0.058, 0.0]], 44), Finish::LampGlass, 0.9, "lamp ~");
    b.stage = 3;
    b.rides("side marker ~", boxed(side(0.470, 0.440, 0.001), [0.003, 0.016, 0.042], 0.0025), Finish::Amber, 0.08, "front corner ~");
    // tail
    let ring = SKIN.section(SKIN.slice(4.150));
    let out: Vec<Vec2> = (0..=60).map(|i| Vec2::from(ring.at(ring.len() * i as f32 / 60.0))).collect();
    let mut loop_ = out.clone();
    loop_.extend(out.iter().rev().map(|p| Vec2::new(-p.x, p.y)));
    let lamps = [0.632f32, 0.476];
    let holes = |p: Vec3| lamps.iter().map(|y| Vec2::new(p.x.abs() - y, p.y - 0.700).length() - 0.064).fold(1.0, f32::min);
    let sheet = Mesh::grid(70, 190, |s, t| {
        let (z, y) = (0.495 + 0.370 * s, -0.78 + 1.56 * t);
        c(4.128 - 0.008 * (1.0 - (y / 0.75).powi(2)) , y, z)
    });
    b.sheet("tail panel", sheet.keep(|p| polygon(Vec2::new(p.x, p.y), &loop_, -0.0035)).drop(holes).hem(0.002, 0.022, |p| holes(p).abs() < 0.004), Finish::Paint, 0.9, 5.5, &metal(1.95e8, 3.2e8, 0.75));
    b.stage = 7;
    for (n, y, f) in [("outer tail lamp ~", lamps[0], Finish::Amber), ("inner tail lamp ~", lamps[1], Finish::Red)] {
        let o = c(4.122, y, 0.700);
        let lens = Mesh::grid(40, 96, |a, t| {
            let (s, k) = (t * TAU).sin_cos();
            let q = 0.0585 * a;
            let rib = 0.0014 * ((q * 700.0).sin() * 0.5 + 0.5) * ease(0.0, 0.006, 0.056 - q);
            o + Vec3::new(q * k, q * s, -(0.012 * (1.0 - a.powi(4)) + rib))
        }).flipped();
        b.rides(n, lens, f, 0.45, "tail panel");
        let l: Vec<Vec3> = (0..96).map(|i| { let (s, k) = (i as f32 / 96.0 * TAU).sin_cos(); o + Vec3::new(0.0615 * k, 0.0615 * s, -0.004) }).collect();
        b.rides(&n.replace("lamp", "lamp ring"), Mesh::sweep(&l, &ellipse(0.0040, 0.0075, 12), true, true, |_| Vec3::Z, |_| 1.0), Finish::Chrome, 0.1, "tail panel");
        b.rides(&n.replace("lamp", "lamp bowl"), Mesh::grid(14, 48, |a, t| { let (s, k) = (t * TAU).sin_cos(); o + Vec3::new(0.060 * a * k, 0.060 * a * s, 0.030 * (1.0 - a * a)) }).flipped(), Finish::Mirror, 0.1, "tail panel");
    }
    b.rides("plate", boxed(c(4.131, 0.0, 0.690), [0.153, 0.076, 0.0012], 0.001), Finish::White, 0.3, "tail panel");
    b.rides("plate lamp ~", boxed(c(4.134, 0.115, 0.790), [0.030, 0.012, 0.014], 0.005), Finish::Chrome, 0.05, "tail panel");
    b.stage = 9;
    let tail = plan(&[[4.226, 0.0], [4.221, 0.44], [4.206, 0.63], [4.172, 0.742], [4.100, 0.806], [3.980, 0.846], [3.868, 0.864]]);
    let back: Vec<[f32; 2]> = lip.iter().map(|p| [p[0], p[1] + 0.012]).collect();
    b.sheet("rear bumper", blade(&tail, &back, -1.0).flipped().both().hem(0.003, 0.006, |_| true), Finish::Black, 3.5, 7.5, &skin);
    b.sheet("rear bumper bar", beam(&[c(4.115, -0.52, 0.482), c(4.165, -0.36, 0.482), c(4.180, 0.0, 0.482), c(4.165, 0.36, 0.482), c(4.115, 0.52, 0.482)], 0.020, 0.040), Finish::Under, 2.0, 7.0, &bar);
    let skirt = plan(&[[4.172, 0.0], [4.167, 0.44], [4.150, 0.61], [4.112, 0.714], [4.040, 0.780], [3.948, 0.812], [3.858, 0.828]]);
    let gap = |p: Vec3| polygon(Vec2::new(r(p).y, r(p).z), &[[-0.6, 0.20], [0.330, 0.20], [0.345, 0.372], [-0.6, 0.372]].map(Vec2::from), 0.010);
    b.sheet("rear valance", blade(&skirt, &[[-0.004, 0.424], [-0.006, 0.380], [-0.016, 0.330], [-0.036, 0.288], [-0.062, 0.268]], -1.0).flipped().drop(gap).both().hem(0.0025, 0.014, |_| true), Finish::Paint, 3.0, 3.5, &grp());
    b.sheet("exhaust shroud", blades(5, 80, 0.012, |a, t, up| {
        let (z, y) = (0.392 - 0.122 * a, -0.375 + 0.75 * t);
        c(4.120 - 0.10 * a * a + up, y, z)
    }).drop(|p| [0.052f32, 0.128].iter().map(|y| Vec2::new(p.x.abs() - y, p.y - 0.292).length() - 0.031).fold(1.0, f32::min)), Finish::Black, 1.2, 3.0, &metal(1.95e8, 3.2e8, 0.6));
}

/// Tubes, tubs and bulkheads.
pub(crate) fn frame(b: &mut Bench) {
    let tube = metal(2.9e8, 4.3e8, 0.45);
    b.stage = 0;
    let mut put = |n: &str, k: &[[f32; 3]], w: f32, h: f32, mm: f32, kg: f32| b.sheet(n, beam(&k.iter().map(|p| c(p[0], p[1], p[2])).collect::<Vec<_>>(), w, h), Finish::Under, mm, kg, &tube);
    put("front lower tube ~", &[[0.130, 0.348, 0.265], [0.70, 0.348, 0.245], [1.350, 0.360, 0.235]], 0.032, 0.038, 2.6, 10.0);
    put("front upper tube ~", &[[0.330, 0.348, 0.480], [0.80, 0.355, 0.520], [1.350, 0.380, 0.545]], 0.026, 0.030, 2.0, 5.6);
    put("front post ~", &[[0.336, 0.346, 0.292], [0.346, 0.350, 0.458]], 0.024, 0.024, 1.6, 0.9);
    put("front brace ~", &[[0.800, 0.350, 0.275], [0.800, 0.354, 0.495]], 0.020, 0.024, 2.0, 1.2);
    put("front lower crossmember", &[[0.150, -0.320, 0.262], [0.150, 0.320, 0.262]], 0.020, 0.020, 1.6, 1.6);
    put("front upper crossmember", &[[0.350, -0.325, 0.480], [0.350, 0.325, 0.480]], 0.020, 0.020, 1.6, 1.6);
    put("front axle crossmember", &[[0.980, -0.325, 0.238], [0.980, 0.325, 0.238]], 0.030, 0.026, 2.0, 2.8);
    put("bumper arm ~", &[[0.055, 0.348, 0.455], [0.200, 0.348, 0.448], [0.345, 0.348, 0.440]], 0.020, 0.026, 2.0, 1.4);
    put("main tube ~", &[[1.330, 0.708, 0.250], [2.0, 0.712, 0.250], [2.760, 0.708, 0.250]], 0.034, 0.055, 2.5, 10.5);
    put("sill tube ~", &[[1.460, 0.712, 0.352], [2.0, 0.714, 0.360], [2.640, 0.712, 0.352]], 0.024, 0.024, 2.0, 3.4);
    put("scuttle lower tube", &[[1.355, -0.690, 0.245], [1.355, 0.0, 0.245], [1.355, 0.690, 0.245]], 0.028, 0.034, 2.0, 5.2);
    put("scuttle upper tube", &[[1.480, -0.660, 0.690], [1.420, -0.35, 0.720], [1.405, 0.0, 0.728], [1.420, 0.35, 0.720], [1.480, 0.660, 0.690]], 0.030, 0.026, 1.8, 5.0);
    put("scuttle leg ~", &[[1.358, 0.385, 0.262], [1.366, 0.385, 0.500], [1.412, 0.385, 0.700]], 0.024, 0.024, 2.0, 1.6);
    put("hinge post ~", &[[1.440, 0.712, 0.285], [1.440, 0.725, 0.480], [1.500, 0.690, 0.735]], 0.030, 0.036, 2.0, 2.8);
    put("floor cross tube 1", &[[1.700, -0.680, 0.172], [1.700, 0.0, 0.172], [1.700, 0.680, 0.172]], 0.020, 0.018, 2.0, 3.0);
    put("floor cross tube 2", &[[2.100, -0.680, 0.172], [2.100, 0.0, 0.172], [2.100, 0.680, 0.172]], 0.020, 0.018, 2.0, 3.0);
    put("tunnel tube ~", &[[1.360, 0.095, 0.196], [2.0, 0.095, 0.196], [2.640, 0.095, 0.206]], 0.018, 0.018, 2.0, 2.4);
    put("rear bulkhead lower tube", &[[2.660, -0.690, 0.245], [2.660, 0.0, 0.245], [2.660, 0.690, 0.245]], 0.028, 0.034, 2.0, 5.2);
    put("rear bulkhead upper tube", &[[2.700, -0.660, 0.700], [2.700, 0.0, 0.700], [2.700, 0.660, 0.700]], 0.024, 0.024, 2.0, 4.0);
    put("lock post ~", &[[2.625, 0.712, 0.285], [2.625, 0.722, 0.480], [2.640, 0.690, 0.755]], 0.030, 0.034, 2.0, 2.8);
    put("hoop frame", &[[2.645, -0.682, 0.740], [2.645, -0.600, 0.880], [2.645, -0.520, 1.000], [2.645, -0.430, 1.038], [2.645, 0.0, 1.058], [2.645, 0.430, 1.038], [2.645, 0.520, 1.000], [2.645, 0.600, 0.880], [2.645, 0.682, 0.740]], 0.022, 0.018, 1.8, 7.0);
    put("rear lower tube ~", &[[2.660, 0.465, 0.245], [3.30, 0.465, 0.240], [3.65, 0.465, 0.300], [4.050, 0.455, 0.345]], 0.026, 0.030, 2.0, 7.0);
    put("rear upper tube ~", &[[2.700, 0.475, 0.690], [3.30, 0.475, 0.640], [4.050, 0.460, 0.520]], 0.022, 0.024, 2.0, 5.2);
    put("rear brace ~", &[[3.320, 0.468, 0.270], [3.320, 0.474, 0.615]], 0.022, 0.026, 2.0, 1.6);
    put("tail crossmember", &[[4.050, -0.430, 0.480], [4.050, 0.0, 0.480], [4.050, 0.430, 0.480]], 0.024, 0.024, 2.0, 3.4);
    put("tail upright ~", &[[4.050, 0.456, 0.370], [4.050, 0.458, 0.500]], 0.022, 0.018, 2.0, 0.6);
    put("engine cradle front", &[[2.920, -0.440, 0.220], [2.920, 0.0, 0.200], [2.920, 0.440, 0.220]], 0.026, 0.022, 2.0, 3.0);
    put("engine cradle rear", &[[3.560, -0.440, 0.276], [3.560, 0.0, 0.225], [3.560, 0.440, 0.276]], 0.026, 0.022, 2.0, 3.0);
    put("rear bumper arm ~", &[[4.050, 0.420, 0.480], [4.160, 0.350, 0.482]], 0.016, 0.022, 2.0, 0.9);
    let mat = grp();
    b.stage = 1;
    b.sheet("floor tub", Mesh::grid(66, 70, |s, t| {
        let (x, y) = (1.372 + 1.280 * s, -0.672 + 1.344 * t);
        let hump = 0.200 * ease(0.165, 0.095, y.abs()) * (1.0 - 0.25 * s);
        c(x, y, 0.196 + hump + 0.10 * ease(1.55, 1.375, x) * ease(0.10, 0.17, y.abs()) + 0.004 * ((x * 70.0).sin() * 3.0).clamp(-1.0, 1.0) * ease(0.19, 0.22, y.abs()) * ease(0.65, 0.6, y.abs()))
    }), Finish::Under, 4.0, 14.0, &mat);
    let wall = |x0: f32, x1: f32, z0: f32, z1: f32, wide: f32| Mesh::grid(34, 66, move |s, t| {
        let y = -wide + 2.0 * wide * t;
        let bead = 0.006 * ((s * 24.0).sin() * 3.0).clamp(-1.0, 1.0) * ease(0.04, 0.10, s) * ease(0.96, 0.9, s);
        c(x0 + (x1 - x0) * s + bead, y, z0 + (z1 - z0) * s)
    });
    b.sheet("front bulkhead", wall(1.356, 1.398, 0.290, 0.712, 0.675), Finish::Under, 4.0, 6.5, &mat);
    b.sheet("engine bulkhead", wall(2.672, 2.716, 0.262, 0.850, 0.655), Finish::Alloy, 2.0, 5.5, &alloy());
    for (n, x, inside, kg) in [("front wheel tub ~", AXLE, 0.440f32, 2.8), ("rear wheel tub ~", REAR, 0.505, 3.0)] {
        b.sheet(n, Mesh::grid(52, 24, |s, t| {
            let w = PI * (s * 1.06 - 0.03);
            let (k, h) = (w.cos(), w.sin());
            let (u, z) = (x - 0.374 * k, 0.312 + 0.362 * h.max(-0.12));
            let y = side(u, z.max(0.24), 0.0).x + hollow(u, z) - 0.016;
            if t < 0.6 { c(u, y + (inside - y) * t / 0.6, z) } else { c(x + (u - x) * (1.0 - 0.8 * (t - 0.6)), inside - 0.004 * (t - 0.6), z - (z - 0.33) * 0.5 * (t - 0.6)) }
        }), Finish::Black, 3.0, kg, &mat);
    }
    b.sheet("spare wheel well", Mesh::lathe(&[[0.0, 0.0], [0.0, 0.16], [0.004, 0.300], [0.020, 0.312], [0.085, 0.319], [0.092, 0.330]].map(Vec2::from), 60).turned(Quat::from_rotation_z(PI * 0.5)).moved(c(0.720, 0.0, 0.330)).map(|p| Vec3::new(p.x * 0.96, p.y, p.z)), Finish::Black, 4.0, 4.0, &mat);
    b.stage = 7;
    b.sheet("undertray", Mesh::grid(34, 50, |s, t| c(0.170 + 0.70 * s, -0.40 + 0.80 * t, 0.224 - 0.020 * s)), Finish::Black, 1.2, 2.2, &alloy());
    b.sheet("boot tub", Mesh::grid(50, 60, |s, t| {
        // a deep tray behind the engine
        let (p, q) = (s * 2.0 - 1.0, t * 2.0 - 1.0);
        let wall = |v: f32| ((v.abs() - 0.62) / 0.38).clamp(0.0, 1.0);
        let up = wall(p).max(wall(q));
        let (x, y) = ((p.abs() / 0.62).min(1.0 + 0.04 * up) * p.signum(), (q.abs() / 0.62).min(1.0 + 0.04 * up) * q.signum());
        c(3.860 + 0.155 * x, 0.400 * y, 0.560 + 0.230 * up)
    }), Finish::Black, 3.0, 6.0, &mat);
}

/// Five fat spokes in a star, cast in one with the rim; and its nuts and cap.
fn wheel() -> (Mesh, Mesh) {
    let face = Curve::new(&[[0.030, 0.0], [0.030, 0.0310], [0.034, 0.0400], [0.040, 0.0560], [0.050, 0.0800], [0.058, 0.1050], [0.060, 0.1300], [0.055, 0.1500], [0.048, 0.1610]]);
    cast_wheel(5, [0.0375, 0.0260], &face, 1.0)
}

/// Legs, brakes, engine and everything that feeds it.
pub(crate) fn works(b: &mut Bench, (star, nuts): (Mesh, Mesh)) {
    b.stage = 2;
    let flip = |p: Vec3| Vec3::new(-p.x, p.y, p.z);
    for (axle, x, inner, kg) in [("front", AXLE, 0.375f32, 1.0f32), ("rear", REAR, 0.495, 1.2)] {
        let hub = c(x, TRACK * 0.5 - 0.075, TYRE.hub);
        let (up, lo) = (hub + Vec3::new(-0.030, 0.118, 0.0), hub + Vec3::new(-0.020, -0.112, 0.0));
        let g = format!("{axle} ~ corner");
        for (n, z, tip, w, m) in [("upper", 0.455f32, up, 0.011f32, 1.7), ("lower", 0.236, lo, 0.014, 2.6)] {
            let s = if n == "upper" { 0.10 } else { 0.15 };
            b.lump(&format!("{axle} {n} wishbone ~"), rod(c(x - s, inner, z), tip, w).with(&rod(c(x + s, inner, z), tip, w)).with(&blob(Vec3::splat(0.022)).moved(tip)), Finish::Black, m, &g);
        }
        b.inner(&format!("{axle} upright ~"), Mesh::tube(&path(&[lo, hub - Vec3::X * 0.018, up], 0.01), 0.024, 16).with(&rod(hub - Vec3::X * 0.05, hub + Vec3::X * 0.075, 0.034)), Finish::Iron, 7.0 * kg, &g);
        b.inner(&format!("{axle} brake disc ~"), turned(hub + Vec3::X * 0.004, Vec3::X, &[[0.0, 0.060], [0.0, 0.136], [0.007, 0.136], [0.007, 0.126], [0.014, 0.126], [0.014, 0.136], [0.021, 0.136], [0.021, 0.070], [0.050, 0.066], [0.050, 0.0]], 80), Finish::Steel, 6.5, &g);
        b.inner(&format!("{axle} caliper ~"), boxed(hub + Vec3::new(0.014, 0.040, if axle == "front" { -0.108 } else { 0.108 }), [0.040, 0.062, 0.030], 0.012), Finish::Iron, 3.5, &g);
        let (p, q) = (lo + Vec3::new(-0.055, 0.020, 0.0), c(x, inner + 0.020, 0.600));
        b.inner(&format!("{axle} damper ~"), rod(p, p.lerp(q, 0.60), 0.022).with(&rod(p, q, 0.008)), Finish::Amber, 2.0, &g);
        b.inner(&format!("{axle} spring ~"), coil(p.lerp(q, 0.25), q, 0.042, 0.0055, 7.0), Finish::Black, 1.8, &g);
        b.inner(&format!("{axle} roll bar ~"), Mesh::tube(&path(&[lo + Vec3::new(-0.06, 0.02, 0.05), c(x - 0.16, inner + 0.03, 0.300), c(x - 0.18, 0.0, 0.300)], 0.012), 0.009, 10), Finish::Black, 1.8, &g);
    }
    let hub = c(AXLE, TRACK * 0.5 - 0.075, TYRE.hub);
    b.lump("steering rack", rod(c(0.855, -0.33, 0.330), c(0.855, 0.33, 0.330), 0.019).with(&rod(c(0.855, 0.33, 0.330), hub + Vec3::new(-0.02, 0.0, 0.105), 0.007)).with(&rod(c(0.855, -0.33, 0.330), flip(hub + Vec3::new(-0.02, 0.0, 0.105)), 0.007)), Finish::Alloy, 7.0, "steering rack");
    // the engine sits across the car, right behind the seats
    b.stage = 4;
    let mut e = Bench::default();
    vee_eight(&mut e, Vec3::ZERO);
    for mut p in e.parts {
        if p.name == "fan" || p.name == "steering pump" {
            continue;
        }
        p.stage = b.stage;
        p.mass *= 0.60;
        p.mesh = p.mesh.map(|q| {
            let d = (q - at(0.03, 0.0, 0.44)) * 0.80;
            c(3.040, 0.0, 0.420) + Quat::from_rotation_y(PI * 0.5) * d - Vec3::X * 0.03
        });
        p.finish = match (p.name.as_str(), p.finish) {
            ("air cleaner", _) => Finish::Black,
            (_, Finish::Iron) if !p.name.contains("exhaust") => Finish::Alloy,
            (_, f) => f,
        };
        b.parts.push(p);
    }
    b.lump("gearbox", boxed(c(3.300, 0.0, 0.345), [0.240, 0.095, 0.150], 0.035).with(&blob(Vec3::new(0.150, 0.130, 0.135)).moved(c(3.320, 0.0, 0.319))).with(&turned(c(3.20, 0.24, 0.40), Vec3::X, &[[0.0, 0.0], [0.0, 0.150], [0.07, 0.150], [0.10, 0.09], [0.10, 0.0]], 40)), Finish::Alloy, 80.0, "engine");
    b.inner("drive shaft ~", rod(c(3.320, 0.150, 0.316), c(REAR, 0.610, 0.312), 0.015).with(&turned(c(3.320, 0.150, 0.316), Vec3::X, &[[0.0, 0.046], [0.05, 0.046], [0.07, 0.03], [0.11, 0.018], [0.11, 0.0]], 28)).with(&turned(c(3.320, 0.600, 0.312), -Vec3::X, &[[0.0, 0.046], [0.05, 0.046], [0.07, 0.03], [0.11, 0.018], [0.11, 0.0]], 28)), Finish::Black, 6.0, "engine");
    b.lump("silencer", Mesh::sweep(&path(&[c(3.830, -0.44, 0.415), c(3.830, 0.44, 0.415)], 0.02), &ellipse(0.105, 0.080, 40), true, false, |_| Vec3::Y, bullet), Finish::Steel, 15.0, "exhaust");
    let mut tips = Mesh::default();
    for y in [-0.128f32, -0.052, 0.052, 0.128] {
        let l = path(&[c(3.880, y * 1.1, 0.360), c(3.98, y, 0.305), c(4.165, y, 0.292)], 0.012);
        tips.add(&Mesh::tube(&l, 0.0250, 28)).add(&Mesh::tube(&l[l.len() / 2..], 0.0225, 28).flipped());
    }
    b.lump("tail pipes", tips, Finish::Chrome, 3.0, "exhaust");
    b.lump("exhaust pipes", Mesh::tube(&path(&[c(2.86, 0.12, 0.31), c(3.02, 0.30, 0.235), c(3.40, 0.335, 0.235), c(3.66, 0.30, 0.34), c(3.79, 0.26, 0.40)], 0.012), 0.024, 18).with(&Mesh::tube(&path(&[c(3.30, -0.20, 0.46), c(3.50, -0.31, 0.36), c(3.70, -0.28, 0.37), c(3.79, -0.24, 0.40)], 0.012), 0.024, 18)), Finish::Steel, 7.0, "exhaust");
    b.lump("fuel tank ~", boxed(c(2.880, 0.590, 0.450), [0.085, 0.155, 0.135], 0.03), Finish::Alloy, 27.0, "fuel tank ~");
    // nose: spare wheel lying flat, radiator leaning ahead of it, battery
    let tyre = TYRE.mesh();
    b.stage = 4;
    b.lump("spare wheel", Tyre { wide: 0.120, r: 0.295, hub: 0.294, ..TYRE }.mesh().with(&star.clone().map(|p| Vec3::new(p.x * 0.6, p.y, p.z))).turned(Quat::from_rotation_z(PI * 0.5)).moved(c(0.720, 0.0, 0.408)), Finish::Tyre, 13.0, "spare wheel");
    let mut fins = boxed(c(0.245, 0.0, 0.365), [0.265, 0.135, 0.018], 0.004);
    for i in 0..44 {
        fins.add(&boxed(c(0.245, 0.0, 0.234 + 0.0061 * i as f32), [0.262, 0.0006, 0.024], 0.0003));
    }
    fins = fins.with(&boxed(c(0.245, 0.285, 0.365), [0.022, 0.138, 0.028], 0.010)).with(&boxed(c(0.245, -0.285, 0.365), [0.022, 0.138, 0.028], 0.010));
    let lean = |p: Vec3| p + Vec3::Z * (p.y - 0.23) * -0.35;
    b.caged("radiator", fins.map(lean), boxed(c(0.245, 0.0, 0.365), [0.305, 0.138, 0.020], 0.015).map(lean), Finish::Black, 1.2, 13.0, &metal(1.0e8, 2.0e8, 0.4));
    b.rides("radiator fan ~", turned(c(0.325, 0.140, 0.365), -Vec3::Z, &[[0.0, 0.125], [0.03, 0.125], [0.03, 0.118], [0.004, 0.118], [0.004, 0.030], [0.05, 0.030], [0.05, 0.0]], 40), Finish::Black, 1.8, "radiator");
    b.lump("battery", boxed(c(1.200, -0.190, 0.420), [0.085, 0.095, 0.130], 0.008), Finish::Black, 17.0, "battery");
    b.lump("brake servo", turned(c(1.350, 0.250, 0.560), Vec3::Z, &[[0.0, 0.0], [0.0, 0.100], [0.05, 0.108], [0.10, 0.080], [0.12, 0.034], [0.24, 0.032], [0.24, 0.0]], 40), Finish::Black, 8.0, "brake servo");
    b.inner("coolant pipe ~", Mesh::tube(&path(&[c(0.40, 0.20, 0.27), c(0.90, 0.10, 0.225), c(1.36, 0.045, 0.220), c(2.60, 0.045, 0.225), c(2.80, 0.05, 0.30)], 0.02), 0.018, 12), Finish::Alloy, 1.6, "engine");
    b.stage = 10;
    for (axle, x) in [("front", AXLE), ("rear", REAR)] {
        let (to, g) = (c(x, TRACK * 0.5, TYRE.hub), format!("{axle} ~ corner"));
        b.lump(&format!("{axle} tyre ~"), tyre.clone().moved(to), Finish::Tyre, 9.5, &g);
        b.inner(&format!("{axle} wheel ~"), star.clone().moved(to), Finish::Silver, 8.0, &g);
        b.inner(&format!("{axle} wheel nuts ~"), nuts.clone().moved(to), Finish::Steel, 0.6, &g);
    }
}

/// Seats, dash and the rest of the cabin.
pub(crate) fn inside(b: &mut Bench) {
    b.stage = 5;
    // a bucket in one piece: cushion, back and head rest from one bent sheet of padding
    let spine = Curve::new(&[[1.870, 0.262], [1.878, 0.330], [1.920, 0.352], [2.080, 0.322], [2.240, 0.292], [2.320, 0.319], [2.370, 0.420], [2.430, 0.600], [2.492, 0.780], [2.515, 0.850], [2.545, 0.930], [2.572, 0.945], [2.585, 0.920]]);
    let shape = |s: f32, q: f32| {
        let t = spine.len() * s;
        let [x, z] = spine.at(t);
        let ([x0, z0], [x1, z1]) = (spine.at((t - 0.004).max(0.0)), spine.at((t + 0.004).min(spine.len())));
        let d = Vec2::new(x1 - x0, z1 - z0).normalize_or_zero();
        let wide = 0.245 - 0.020 * ease(0.45, 0.75, s) - 0.105 * ease(0.78, 0.88, s);
        let roll = 0.052 * ease(0.60, 0.88, q.abs()) * ease(0.88, 0.76, s) * ease(0.03, 0.12, s);
        let pleat = 0.0050 * (s * 92.0).sin().abs() * ease(0.62, 0.54, q.abs()) * ease(0.74, 0.70, s) * ease(0.08, 0.12, s);
        let up = (roll + pleat) * 1.0;
        let edge = 0.070 * (1.0 - (1.0 - q.abs().powf(7.0)).max(0.0).powf(0.5));
        // `up` stands off the padding, toward the person
        (Vec2::new(x, z) + Vec2::new(-d.y, d.x) * (up - edge), wide * q)
    };
    let pad = Mesh::grid(150, 56, |s, t| { let (p, y) = shape(s, t * 2.0 - 1.0); c(p.x, y + 0.365, p.y) });
    let shell = Mesh::grid(60, 24, |s, t| {
        let (p, y) = shape(0.04 + 0.95 * s, (t * 2.0 - 1.0) * 0.98);
        let [x, z] = [p.x, p.y];
        c(x + 0.085 * ease(0.30, 0.55, s), y + 0.365, (z - 0.095 * ease(0.60, 0.30, s)).max(0.215))
    });
    b.lump("seat ~", pad.with(&shell), Finish::Leather, 13.0, "seat ~");
    b.inner("seat runner ~", boxed(c(2.08, 0.200, 0.214), [0.012, 0.012, 0.20], 0.004).with(&boxed(c(2.08, 0.530, 0.214), [0.012, 0.012, 0.20], 0.004)), Finish::Steel, 1.5, "seat ~");
    let carpet = |x: f32, y: f32| 0.206 + 0.206 * ease(0.175, 0.100, y.abs()) * (1.0 - 0.25 * (x - 1.372) / 1.28) + 0.10 * ease(1.56, 1.385, x) * ease(0.10, 0.17, y.abs());
    b.rides("carpet", Mesh::grid(60, 60, |s, t| { let (x, y) = (1.388 + 1.245 * s, -0.655 + 1.31 * t); c(x, y, carpet(x, y)) }), Finish::Carpet, 9.0, "floor tub");
    b.rides("rear trim", Mesh::grid(30, 50, |s, t| c(2.650 + 0.040 * s, -0.64 + 1.28 * t, 0.262 + 0.585 * s)), Finish::Carpet, 3.0, "engine bulkhead");
    let dash = Curve::new(&[[1.440, 0.772], [1.520, 0.790], [1.620, 0.795], [1.700, 0.788], [1.722, 0.772], [1.716, 0.752], [1.690, 0.735], [1.670, 0.640], [1.660, 0.560], [1.600, 0.520], [1.540, 0.510]]);
    b.sheet("dash", Mesh::grid(50, 100, |s, t| {
        let [x, z] = dash.at(dash.len() * s);
        let y = -0.640 + 1.28 * t;
        // hooded over the dials
        let hood = ease(0.225, 0.185, (y - 0.365).abs());
        c(x + 0.045 * (y / 0.64).powi(4) + 0.045 * hood * ease(1.62, 1.71, x), y, z + 0.040 * hood * ease(0.72, 0.78, z) * ease(1.46, 1.60, x))
    }), Finish::Black, 3.0, 10.0, &grp());
    let (mut bright, mut dials) = (Mesh::default(), Mesh::default());
    for (y, z, q) in [(0.460f32, 0.690f32, 0.048f32), (0.270, 0.690, 0.048), (0.365, 0.722, 0.024), (0.365, 0.662, 0.024), (0.180, 0.700, 0.022)] {
        let k = c(1.694, y, z);
        bright.add(&turned(k, -Vec3::Z, &[[0.0, q], [0.009, q], [0.011, q * 0.95], [0.009, q * 0.88]], 40)).add(&rod(k - Vec3::Z * 0.006, k - Vec3::Z * 0.006 + Vec3::new(-0.6, 0.62, 0.0) * q * 0.8, 0.0008));
        dials.add(&turned(k, -Vec3::Z, &[[0.004, q * 0.9], [0.004, 0.0]], 40));
    }
    b.rides("dial rims", bright, Finish::Chrome, 0.6, "dash");
    b.rides("dials", dials, Finish::Dial, 1.4, "dash");
    // three slotted spokes in a thin leather rim
    let axis = Vec3::new(0.0, 0.40, -0.917).normalize();
    let m = c(1.905, 0.365, 0.715);
    let q = Quat::from_rotation_arc(Vec3::X, axis);
    let ring: Vec<Vec3> = (0..110).map(|i| { let a = i as f32 / 110.0 * TAU; m + q * Vec3::new(0.0, 0.180 * a.cos(), 0.180 * a.sin()) }).collect();
    b.lump("steering wheel", Mesh::sweep(&ring, &ellipse(0.0130, 0.0145, 16), true, true, |_| axis, |_| 1.0), Finish::Black, 1.0, "steering wheel");
    let down = (Vec3::NEG_Y - axis * axis.dot(Vec3::NEG_Y)).normalize();
    let out = axis.cross(down).normalize();
    let mut sp = turned(m - axis * 0.045, axis, &[[0.0, 0.0], [0.0, 0.034], [0.022, 0.034], [0.030, 0.028], [0.034, 0.0]], 40);
    for d in [down, out, -out] {
        let w = axis.cross(d).normalize();
        sp.add(&Mesh::grid(40, 12, |a, t| { let k = 0.028 + 0.148 * a; m - axis * (0.026 * (1.0 - a).powf(1.4)) + d * k + w * ((t - 0.5) * (0.052 - 0.014 * (a * PI).sin())) }).drop(|p| {
            let (k, v) = ((p - m).dot(d), (p - m).dot(w));
            ((k - 0.105).abs() - 0.042).max(v.abs() - 0.0075)
        }).thick(0.0035));
    }
    b.inner("steering wheel spokes", sp, Finish::Black, 1.0, "steering wheel");
    b.lump("steering column", rod(m - axis * 0.04, c(1.420, 0.350, 0.485), 0.022).with(&rod(c(1.420, 0.350, 0.485), c(0.880, 0.250, 0.350), 0.010)), Finish::Black, 4.5, "steering wheel");
    b.rides("console", Mesh::grid(50, 26, |s, t| {
        let (x, y) = (1.66 + 0.86 * s, (t * 2.0 - 1.0) * 0.128);
        c(x, y, 0.430 + 0.150 * ease(0.16, 0.0, s) - 0.020 * s + 0.016 * (1.0 - (y / 0.128).powi(8)) - 0.09 * ease(0.90, 1.0, (t * 2.0 - 1.0).abs()))
    }), Finish::Leather, 5.0, "floor tub");
    b.rides("gear gate", boxed(c(1.905, 0.060, 0.440), [0.045, 0.003, 0.060], 0.002), Finish::Steel, 0.5, "floor tub");
    b.rides("gear lever", rod(c(1.905, 0.060, 0.440), c(1.915, 0.062, 0.570), 0.0050).with(&blob(Vec3::splat(0.021)).moved(c(1.916, 0.062, 0.582))), Finish::Chrome, 0.4, "floor tub");
    b.rides("pedals", (0..3).fold(Mesh::default(), |g, i| g.with(&boxed(c(1.505, 0.250 + 0.095 * i as f32, 0.390), [0.026, 0.034, 0.005], 0.003)).with(&rod(c(1.500, 0.250 + 0.095 * i as f32, 0.390), c(1.430, 0.250 + 0.095 * i as f32, 0.600), 0.007))), Finish::Steel, 2.0, "front bulkhead");
    b.lump("heater box", boxed(c(1.265, 0.0, 0.600), [0.240, 0.075, 0.075], 0.02), Finish::Black, 15.0, "heater box");
    b.stage = 6;
    let hot = metal(2.8e8, 4.1e8, 0.5);
    b.sheet("door casing ~", Mesh::grid(50, 40, |s, t| {
        let (x, z) = (1.560 + 0.930 * s + 0.045 * t, 0.300 + 0.445 * t);
        let rest = 0.045 * ease(0.52, 0.56, t) * ease(0.72, 0.66, t) * ease(0.15, 0.25, s) * ease(0.95, 0.85, s);
        c(x, 0.692 - rest, z)
    }), Finish::Leather, 1.2, 8.0, &metal(1.95e8, 3.2e8, 0.7));
    b.sheet("door beam ~", beam(&[c(1.535, 0.752, 0.440), c(2.02, 0.760, 0.450), c(2.480, 0.736, 0.455)], 0.014, 0.036), Finish::Under, 2.0, 4.5, &hot);
    b.stage = 9;
    let mut w = Mesh::default();
    for y in [-0.30f32, 0.12] {
        let on = |y: f32, h: f32| { let t = (y.abs() / 0.72).min(0.95); let p = screen(t, h); Vec3::new(p.x * y.signum(), p.y + 0.008, p.z + 0.006) };
        let (a, e) = (on(y, 0.0) + Vec3::Y * 0.004, on(y - 0.24, 0.10));
        w.add(&rod(a, e, 0.0042)).add(&blob(Vec3::new(0.014, 0.012, 0.014)).moved(a));
        w.add(&Mesh::tube(&path(&[on(y + 0.02, 0.055), on(y - 0.20, 0.085), on(y - 0.42, 0.10)], 0.02), 0.0045, 8));
    }
    b.rides("wipers", w, Finish::Black, 1.0, "front body");
}

/// `lamp` and `lid` are where the headlamps and the front edge of the engine lid stand, behind the nose.
pub(crate) fn joints(b: &mut Bench, lamp: f32, lid: f32) {
    // the cage: every tube brazed to its neighbours
    for (x, y, reach, kn) in [
        ("front lower crossmember", "front lower tube ~", 0.06, 25.2), ("front upper crossmember", "front upper tube ~", 0.06, 25.2), ("front axle crossmember", "front lower tube ~", 0.06, 32.4),
        ("front post ~", "front lower tube ~", 0.05, 18.0), ("front post ~", "front upper tube ~", 0.05, 18.0), ("front brace ~", "front lower tube ~", 0.05, 25.2), ("front brace ~", "front upper tube ~", 0.05, 25.2),
        ("bumper arm ~", "front post ~", 0.05, 21.6), ("bumper arm ~", "front upper tube ~", 0.05, 21.6),
        ("front lower tube ~", "scuttle lower tube", 0.06, 43.2), ("front upper tube ~", "scuttle leg ~", 0.06, 36.0), ("scuttle leg ~", "scuttle lower tube", 0.05, 28.8), ("scuttle leg ~", "scuttle upper tube", 0.06, 28.8),
        ("scuttle lower tube", "main tube ~", 0.06, 46.8), ("hinge post ~", "main tube ~", 0.06, 36.0), ("hinge post ~", "sill tube ~", 0.06, 25.2), ("hinge post ~", "scuttle upper tube", 0.07, 36.0),
        ("floor cross tube 1", "main tube ~", 0.08, 25.2), ("floor cross tube 2", "main tube ~", 0.08, 25.2), ("tunnel tube ~", "scuttle lower tube", 0.05, 21.6), ("tunnel tube ~", "rear bulkhead lower tube", 0.05, 21.6), ("tunnel tube ~", "floor cross tube 1", 0.03, 18.0), ("tunnel tube ~", "floor cross tube 2", 0.03, 18.0),
        ("rear bulkhead lower tube", "main tube ~", 0.06, 46.8), ("lock post ~", "main tube ~", 0.06, 36.0), ("lock post ~", "sill tube ~", 0.06, 25.2), ("lock post ~", "rear bulkhead upper tube", 0.09, 32.4), ("hoop frame", "lock post ~", 0.06, 32.4), ("hoop frame", "rear bulkhead upper tube", 0.09, 28.8),
        ("rear lower tube ~", "rear bulkhead lower tube", 0.06, 43.2), ("rear upper tube ~", "rear bulkhead upper tube", 0.06, 36.0), ("rear brace ~", "rear lower tube ~", 0.05, 25.2), ("rear brace ~", "rear upper tube ~", 0.05, 25.2),
        ("tail crossmember", "rear upper tube ~", 0.08, 25.2), ("tail upright ~", "rear lower tube ~", 0.05, 21.6), ("tail upright ~", "rear upper tube ~", 0.05, 21.6), ("engine cradle front", "rear lower tube ~", 0.05, 32.4), ("engine cradle rear", "rear lower tube ~", 0.06, 32.4),
        ("rear bumper arm ~", "tail crossmember", 0.06, 21.6), ("screen pillar ~", "hinge post ~", 0.07, 28.8), ("screen pillar ~", "scuttle upper tube", 0.08, 25.2), ("screen pillar ~", "screen header", 0.05, 25.2),
    ] {
        b.weld(x, y, reach, 0.020, kn);
    }
    // plastic tubs, glued and riveted
    for (x, y, reach) in [
        ("floor tub", "main tube ~", 0.06), ("floor tub", "floor cross tube 1", 0.03), ("floor tub", "floor cross tube 2", 0.03), ("floor tub", "scuttle lower tube", 0.06), ("floor tub", "rear bulkhead lower tube", 0.05), ("front bulkhead", "scuttle lower tube", 0.05), ("front bulkhead", "scuttle upper tube", 0.05), ("front bulkhead", "scuttle leg ~", 0.05), ("front bulkhead", "hinge post ~", 0.08),
        ("engine bulkhead", "rear bulkhead lower tube", 0.05), ("engine bulkhead", "rear bulkhead upper tube", 0.05), ("engine bulkhead", "lock post ~", 0.08), ("front wheel tub ~", "front body", 0.045), ("front wheel tub ~", "front upper tube ~", 0.07), ("rear wheel tub ~", "rear body", 0.045), ("rear wheel tub ~", "rear upper tube ~", 0.07), ("spare wheel well", "front upper tube ~", 0.09), ("spare wheel well", "front lower tube ~", 0.12),
        ("undertray", "front lower tube ~", 0.05), ("boot tub", "rear upper tube ~", 0.10), ("boot tub", "tail crossmember", 0.12),
    ] {
        b.weld(x, y, reach, 0.07, 3.5);
    }
    // the skin, seam-welded and filled
    for (x, y, reach, kn) in [
        ("sill panel ~", "front body", 0.03, 7.0), ("sill panel ~", "rear body", 0.03, 7.0), ("front corner ~", "front body", 0.03, 6.0), ("rear corner ~", "rear body", 0.03, 6.0), ("sill panel ~", "main tube ~", 0.09, 7.0),
        ("front body", "hinge post ~", 0.10, 7.0), ("front body", "scuttle upper tube", 0.07, 7.0), ("rear body", "lock post ~", 0.12, 7.0), ("roof hoop", "rear body", 0.03, 7.0), ("roof hoop", "hoop frame", 0.07, 6.0), ("tail panel", "rear body", 0.05, 6.0), ("screen pillar ~", "front body", 0.04, 8.0), ("front body", "front upper crossmember", 0.20, 6.0), ("front body", "front upper tube ~", 0.19, 6.0), ("rear body", "rear upper tube ~", 0.18, 6.0), ("tail panel", "tail crossmember", 0.10, 6.0),
        ("front lid frame", "front lid", 0.03, 2.5), ("engine lid frame", "engine lid", 0.035, 2.5), ("engine lid louvres ~", "engine lid", 0.02, 2.0), ("lamp vent ~", "front body", 0.02, 2.0), ("quarter louvre ~", "roof hoop", 0.035, 2.0), ("side intake ~", "rear body", 0.05, 2.0),
        ("door casing ~", "door ~", 0.16, 4.0), ("door beam ~", "door ~", 0.09, 9.0),
    ] {
        b.weld(x, y, reach, 0.045, kn);
    }
    for (x, y, reach) in [("windscreen", "screen pillar ~", 0.045), ("windscreen", "screen header", 0.03), ("windscreen", "front body", 0.035), ("rear window", "roof hoop", 0.06), ("rear window", "rear body", 0.04)] {
        b.weld(x, y, reach, 0.05, 2.5);
    }
    b.weld("door glass ~", "door casing ~", 0.05, 0.10, 2.5);
    b.weld("front valance", "front body", 0.12, 0.10, 2.0);
    b.weld("front valance", "front corner ~", 0.05, 0.05, 2.0);
    b.weld("front valance", "grille", 0.08, 0.10, 1.5);
    b.weld("rear valance", "rear corner ~", 0.05, 0.05, 2.0);
    b.weld("rear valance", "exhaust shroud", 0.08, 0.10, 2.5);
    b.weld("front bumper", "front bumper bar", 0.05, 0.08, 6.0);
    b.weld("rear bumper", "rear bumper bar", 0.05, 0.08, 6.0);
    b.bolt("front bumper bar", "bumper arm ~", c(0.050, 0.348, 0.470), 20.0);
    b.bolt("front bumper bar", "bumper arm ~", c(0.050, 0.348, 0.445), 20.0);
    b.bolt("rear bumper bar", "rear bumper arm ~", c(4.160, 0.350, 0.495), 20.0);
    b.bolt("rear bumper bar", "rear bumper arm ~", c(4.160, 0.350, 0.470), 20.0);
    b.bolt("rear bumper", "rear body", c(3.880, 0.845, 0.510), 4.0);
    b.bolt("rear valance", "tail upright ~", c(4.070, 0.45, 0.400), 4.0);
    b.bolt("exhaust shroud", "tail crossmember", c(4.080, 0.30, 0.410), 5.0);
    // lids: hinged at the front edge of each, latched at the other end
    b.bolt("front lid frame", "front body", c(0.235, 0.27, 0.630), 7.0);
    b.bolt_once("front lid frame", "scuttle upper tube", c(1.265, 0.0, 0.755), 5.0);
    b.bolt("engine lid frame", "rear body", c(lid, 0.36, 0.845), 9.0);
    b.bolt("engine lid frame", "rear body", c(4.070, 0.50, 0.832), 5.0);
    b.bolt("lamp pod ~", "lamp motor ~", c(lamp + 0.140, 0.512, 0.650), 5.0);
    b.bolt("lamp motor ~", "front body", c(lamp, 0.640, 0.610), 6.0);
    b.bolt("lamp motor ~", "front upper tube ~", c(lamp, 0.400, 0.530), 8.0);
    b.bolt("roof panel", "screen header", c(2.010, 0.30, 1.085), 3.0);
    b.bolt("roof panel", "roof hoop", c(2.555, 0.42, 1.080), 3.0);
    for z in [0.40, 0.62] {
        b.bolt("door ~", "hinge post ~", c(1.510, 0.780, z), 20.0);
    }
    b.bolt("door ~", "lock post ~", c(2.540, 0.780, 0.560), 11.0);
    // legs, engine, and what hangs from the tubes
    for (axle, x, y) in [("front", AXLE, 0.370f32), ("rear", REAR, 0.480)] {
        for s in [-1.0f32, 1.0] {
            b.bolt(&format!("{axle} lower wishbone ~"), &format!("{axle} lower tube ~"), c(x + 0.15 * s, y, 0.238), 26.0);
            b.bolt(&format!("{axle} upper wishbone ~"), &format!("{axle} upper tube ~"), c(x + 0.10 * s, y, 0.480), 24.0);
        }
    }
    b.bolt("steering rack", "front lower tube ~", c(0.855, 0.32, 0.290), 12.0);
    b.bolt("engine block", "engine cradle front", c(2.930, 0.18, 0.250), 40.0);
    b.bolt("gearbox", "engine cradle rear", c(3.480, 0.12, 0.280), 40.0);
    b.bolt("silencer", "rear lower tube ~", c(3.830, 0.42, 0.360), 5.0);
    b.bolt("fuel tank ~", "engine bulkhead", c(2.740, 0.560, 0.40), 10.0);
    b.bolt("fuel tank ~", "rear lower tube ~", c(2.880, 0.510, 0.290), 10.0);
    b.bolt("spare wheel", "spare wheel well", c(0.720, 0.16, 0.340), 8.0);
    b.bolt("radiator", "front lower crossmember", c(0.200, 0.25, 0.260), 5.0);
    b.bolt("radiator", "front upper crossmember", c(0.320, 0.25, 0.490), 5.0);
    b.bolt_once("battery", "front bulkhead", c(1.340, -0.19, 0.42), 6.0);
    b.bolt_once("battery", "front bulkhead", c(1.340, -0.13, 0.36), 6.0);
    b.bolt_once("brake servo", "front bulkhead", c(1.372, 0.20, 0.56), 9.0);
    b.bolt_once("brake servo", "front bulkhead", c(1.372, 0.30, 0.56), 9.0);
    b.bolt("heater box", "front bulkhead", c(1.355, 0.18, 0.60), 6.0);
    for x in [1.96, 2.24] {
        b.bolt("seat ~", "floor tub", c(x, 0.20, 0.205), 8.0);
        b.bolt("seat ~", "floor tub", c(x, 0.53, 0.205), 8.0);
    }
    b.weld("dash", "scuttle upper tube", 0.10, 0.16, 5.0);
    b.bolt_once("steering column", "dash", c(1.640, 0.36, 0.600), 7.0);
    b.bolt_once("steering column", "front bulkhead", c(1.390, 0.345, 0.480), 6.0);
}

fn make() -> (Vec<Piece>, Vec<Fix>) {
    let mut b = Bench::default();
    frame(&mut b);
    works(&mut b, wheel());
    inside(&mut b);
    panels(&mut b);
    upper(&mut b);
    ends(&mut b);
    joints(&mut b, 0.560, 2.880);
    b.bolt("front bumper", "front body", c(0.400, 0.790, 0.500), 4.0);
    b.done()
}
