// SPDX-License-Identifier: MPL-2.0
//! Madras v2: the pickup coupé of 1970 again, traced from three pictures solved together and the
//! published sizes: 5.253 m long, 1.915 m wide, 1.382 m high, 2.946 m between the axles. High round
//! wings, a grille that comes forward to a point between twin lamps in square bright frames, a
//! dome with crisp sides, a thin bright bumper, five slim spokes, round dials in a black panel.

use crate::chassis::Coupe;
use crate::fascia::{Board, Dial, stalks};
use crate::hardtop::{Bed, Cabin, Cut};
use crate::kit::{Bench, Car, Finish, Piece, Trim, Tyre, boxed, turned};
use crate::rig::Fix;
use crate::running::wrap;
use crate::shape::{Curve, Mesh, ease};
use crate::tailor::{Bucket, Form, Helm, Rest, Sewn, barrel, fold, funnel, hot, lugs, mild, plastic, poly, round_lamp, shoe, smin, square, wipers};
use crate::works::{bead, beam, glide, rim_of, smooth_max};
use bevy_math::{Vec2, Vec3};
use std::f32::consts::TAU;
use std::sync::LazyLock;

pub const CAR: Car = Car {
    name: "madras-v2",
    trim: Trim { paint: [0.330, 0.012, 0.016], second: [0.014, 0.014, 0.015], metal: 0.35, seats: [0.300, 0.150, 0.050], carpet: [0.150, 0.070, 0.026] },
    make,
    ..crate::madras::CAR
};

const FORM: Form = Form { skin: body, axle: 0.955, rear: 3.901, tail: 5.253 };
const TYRE: Tyre = Tyre { r: 0.338, wide: 0.200, bead: 0.1830, hub: 0.328, blocks: false };
const BED: Bed = Bed { from: 3.330, to: 5.030, half: [0.588, 0.690], floor: 0.630, gate, wheel: [3.901, 0.415] };

fn c(x: f32, y: f32, z: f32) -> Vec3 { FORM.c(x, y, z) }
fn r(p: Vec3) -> Vec3 { FORM.r(p) }

/// How far the face stands back at `y`: it comes to a point in the middle, and turns the corner
/// late, outside the lamps.
fn bow(y: f32) -> f32 { 0.012 * (y / 0.93).powi(2) + 0.115 * ease(0.835, 0.975, y).powi(2) - 0.128 * (((0.474 - y).max(0.0) / 0.474).powi(2) + 0.0010).sqrt() * ease(0.485, 0.460, y) }
fn nose(y: f32, z: f32) -> f32 {
    let back = glide(&[[0.24, 0.500], [0.32, 0.360], [0.40, 0.260], [0.46, 0.205], [0.54, 0.170], [0.60, 0.153], [0.805, 0.150], [0.830, 0.166], [0.855, 0.205], [0.885, 0.262], [1.20, 0.290]], z);
    // the hood keeps its lip over the grille
    let lip = glide(&[[0.24, 0.500], [0.32, 0.360], [0.40, 0.260], [0.46, 0.205], [0.54, 0.170], [0.60, 0.153], [0.805, 0.146], [0.835, 0.146], [0.860, 0.172], [0.890, 0.225], [1.20, 0.250]], z);
    back + (lip - back) * ease(0.50, 0.44, y) + bow(y)
}
fn tail(y: f32, z: f32) -> f32 {
    glide(&[[0.32, 4.98], [0.40, 5.085], [0.48, 5.130], [0.58, 5.185], [0.63, 5.212], [0.775, 5.214], [0.80, 5.205], [0.850, 5.172], [0.900, 5.125], [0.945, 5.082], [0.99, 5.02]], z) - 0.020 * (y / 0.92).powi(4) - 0.060 * ease(0.76, 0.96, y).powi(2)
}
/// The edge along the top of the side, nose to tail: it drops at the doors and jumps up behind them.
fn shoulder(x: f32) -> f32 {
    glide(&[[0.05, 0.805], [0.25, 0.842], [0.35, 0.888], [0.50, 0.918], [0.94, 0.946], [1.38, 0.966], [1.80, 0.966], [2.40, 0.955], [2.85, 0.944], [3.02, 0.952], [3.18, 0.988], [3.32, 1.036], [3.45, 1.030], [3.94, 1.012], [4.56, 0.985], [5.09, 0.946], [5.25, 0.932]], x)
}
fn deck(x: f32, y: f32) -> f32 {
    // the dome starts at the lip with crisp sides and grows toward the screen; a valley beside it
    let dome = glide(&[[0.05, 0.010], [0.40, 0.022], [1.10, 0.036], [1.50, 0.040], [1.60, 0.030], [1.68, 0.018]], x) * ease(0.445, 0.395, y) * ease(1.72, 1.60, x);
    let valley = -0.012 * ease(0.74, 0.62, y) * ease(0.38, 0.46, y) * ease(0.45, 0.80, x) * ease(1.70, 1.50, x);
    let crown = 0.014 * ease(0.86, 0.20, y) * ease(1.85, 1.55, x);
    shoulder(x) + dome + valley + crown
}
/// The wheel openings as they are cut, x and z.
const FRONT_ARCH: [[f32; 2]; 10] = [[0.582, 0.420], [0.596, 0.560], [0.624, 0.622], [0.676, 0.670], [0.797, 0.702], [0.973, 0.706], [1.120, 0.684], [1.215, 0.622], [1.329, 0.430], [1.392, 0.300]];
const REAR_ARCH: [[f32; 2]; 10] = [[3.468, 0.300], [3.480, 0.460], [3.508, 0.552], [3.570, 0.616], [3.699, 0.640], [3.960, 0.636], [4.110, 0.616], [4.210, 0.562], [4.262, 0.480], [4.292, 0.360]];
static ROUND: LazyLock<[Vec<[f32; 2]>; 2]> = LazyLock::new(|| [&FRONT_ARCH, &REAR_ARCH].map(|k| {
    let l = Curve::new(k);
    let mut v = vec![[k[0][0], -0.3]];
    v.extend((0..=20).map(|i| l.at(l.len() * i as f32 / 20.0)));
    v.push([k[9][0], -0.3]);
    v
}));
fn opening(x: f32, z: f32) -> f32 {
    if z > 0.95 { return 0.3; }
    let near = |i: usize, a: f32| if (x - a).abs() < 0.64 { poly(x, z, &ROUND[i], 0.0) } else { 0.3 };
    near(0, 0.98).min(near(1, 3.88))
}
fn flank(x: f32, z: f32) -> f32 {
    let plan = glide(&[[0.0, 0.912], [0.30, 0.930], [0.60, 0.942], [0.95, 0.946], [1.40, 0.938], [1.90, 0.922], [2.40, 0.917], [2.90, 0.926], [3.40, 0.943], [3.85, 0.950], [4.40, 0.942], [4.90, 0.922], [5.25, 0.892]], x);
    // the side is full almost to the top and turns over in a soft crease
    let fall = glide(&[[0.16, -0.120], [0.24, -0.080], [0.32, -0.048], [0.42, -0.022], [0.56, -0.004], [0.70, 0.0], [0.80, -0.004], [0.87, -0.018], [0.93, -0.046], [0.98, -0.078], [1.04, -0.110], [1.10, -0.140]], z);
    let brow = 0.0090 * ease(0.070, 0.012, opening(x, z)) * ease(0.36, 0.55, z);
    plan + fall + brow
}
fn roof_line(x: f32) -> f32 {
    glide(&[[1.95, 1.215], [2.10, 1.295], [2.22, 1.334], [2.33, 1.354], [2.51, 1.366], [2.76, 1.358], [2.91, 1.336], [3.01, 1.301], [3.13, 1.237], [3.25, 1.158], [3.39, 1.062], [3.52, 0.960], [3.70, 0.820]], x)
}
fn screen_bow(y: f32) -> f32 { 0.165 * (y / 0.73).abs().powf(2.2) }
fn cabin(x: f32, y: f32, z: f32) -> f32 {
    let k = (y / 0.73).abs();
    let screen = (z - 0.985 - (x - 1.648 - screen_bow(y)) * 0.765) * 0.794;
    let over = (z - roof_line(x) + 0.026 * k.powi(3)) * 0.88;
    // the window stands in a valley between the sides of the roof
    let valley = (z - 1.325 + (x - 2.835 - 0.020 * k.powi(2)) * 0.880) * 0.751;
    let sail = smooth_max(over, 0.600 - y, 0.018);
    let side = (y - 0.836 + (z - 0.948) * 0.470 + 0.020 * ((z - 1.12) / 0.2).powi(2) - 0.050 * ease(2.95, 3.45, x)) * 0.90;
    let top = smin(smooth_max(over, valley, 0.030), sail, 0.012);
    smooth_max(smooth_max(top, screen, 0.022), side, 0.034)
}
fn body(q: Vec3) -> f32 {
    let ends = (nose(q.y, q.z) - q.x).max(q.x - tail(q.y, q.z)) * 0.84;
    let shell = smooth_max(q.y - flank(q.x, q.z), (q.z - deck(q.x, q.y)) * 0.97, 0.046);
    let shell = smooth_max(shell, ends, 0.026);
    let whole = if q.z < 0.75 || q.x < 1.4 || q.x > 3.9 { shell } else { smin(shell, cabin(q.x, q.y, q.z), 0.016) };
    if q.x < 3.2 { whole } else { smooth_max(whole, -BED.hollow(q), 0.012) }
}

fn arch(q: Vec3) -> f32 { if q.y < 0.735 { 0.3 } else { opening(q.x, q.z) } }
fn low(x: f32) -> f32 {
    glide(&[[0.0, 0.410], [0.38, 0.401], [0.58, 0.396], [1.39, 0.290], [3.46, 0.284], [4.29, 0.362], [5.04, 0.376], [5.25, 0.390]], x)
}
/// Top of the face: the lamps sit in panels a little taller than the grille.
fn brow(y: f32) -> f32 { 0.816 + 0.024 * ease(0.470, 0.500, y) }
fn front(q: Vec3) -> f32 {
    if q.x > 0.8 { return 1.0; }
    (q.x - 0.205 - bow(q.y)).max(q.z - brow(q.y)).min((q.x - 0.440 - bow(q.y) * 0.3).max(q.z - 0.540))
}
fn gate(q: Vec3) -> f32 {
    if q.x < 4.9 { return 1.0; }
    (5.018 - q.x).max(q.y - 0.7360).max(0.6440 - q.z)
}
/// What is left of the tail round the gate: corners with the lamps, and the strip under it.
fn stern(q: Vec3) -> f32 {
    if q.x < 4.9 { return 1.0; }
    let inner = q.x < 5.048 && q.y < 0.715 && q.z > 0.600;
    if inner { return 0.2; }
    (5.128 - 0.020 * (q.y / 0.92).powi(4) - 0.060 * ease(0.76, 0.96, q.y).powi(2) - q.x).max(-gate(q)).max(q.z - 0.8300)
}
fn hood(q: Vec3) -> f32 {
    if q.z < 0.60 || q.x > 1.9 { return 1.0; }
    (q.x - 1.560 - 0.120 * (q.y / 0.74).powi(2)).max(q.y - 0.785 + 0.050 * q.x).max((brow(q.y) + 0.0024 - q.z).min(0.2074 + bow(q.y) - q.x))
}
fn scuttle(q: Vec3) -> f32 {
    if q.z < 0.60 || q.x > 2.2 { return 1.0; }
    (1.560 + 0.120 * (q.y / 0.74).powi(2) - q.x).max(q.y - 0.765).max(q.x - 1.93)
}
fn door(q: Vec3) -> f32 {
    if q.y < 0.62 { return 1.0; }
    poly(q.x, q.z, &[[1.704, 0.359], [1.674, 0.468], [1.666, 0.640], [1.686, 0.825], [1.730, 0.911], [1.804, 0.962], [2.870, 0.948], [2.929, 0.890], [2.960, 0.800], [2.968, 0.627], [2.955, 0.359]], 0.004)
}
fn sill(q: Vec3) -> f32 {
    if q.y < 0.60 { return 1.0; }
    (1.692 - q.x).max(q.x - 2.960).max(q.z - 0.3555)
}
fn belt(x: f32) -> f32 {
    glide(&[[1.60, 0.968], [2.10, 0.964], [2.87, 0.946], [3.03, 0.950], [3.12, 0.956], [3.20, 0.980], [3.26, 1.022], [3.30, 1.060], [3.36, 1.075]], x)
}
fn roof(q: Vec3) -> f32 {
    if q.x < 1.72 || q.x > 3.56 { return 0.3; }
    let edge = if q.y < 0.66 { belt(q.x).min(0.995) } else { belt(q.x) };
    (edge - q.z).max(q.x - 3.500)
}
fn screen(q: Vec3) -> f32 {
    if q.z < 0.90 || q.x > 2.6 || q.x < 1.5 { return 1.0; }
    poly(q.x - screen_bow(q.y), q.y, &[[1.682, -0.1], [1.682, 0.742], [2.038, 0.610], [2.046, -0.1]], 0.028)
}
fn rear(q: Vec3) -> f32 {
    if q.z < 0.96 || q.x < 2.7 || q.x > 3.4 { return 1.0; }
    poly(q.x, q.y, &[[2.910, -0.1], [2.910, 0.545], [3.190, 0.562], [3.190, -0.1]], 0.040)
}
fn glass(q: Vec3) -> f32 {
    if q.y < 0.45 || q.z < 0.8 { return 1.0; }
    poly(q.x, q.z, &[[1.965, 0.976], [2.224, 1.262], [2.290, 1.274], [2.620, 1.262], [2.690, 1.228], [2.745, 1.150], [2.862, 0.966]], 0.008)
}

fn cut() -> Cut {
    Cut {
        coupe: Coupe {
            form: FORM, front: 0.440, wall: 1.680, post: 2.955, seat: 3.160, back: 4.970, floor: 0.235, cowl: 0.925, belt: 0.945, boot: 0.500,
            pillar: [[1.930, 0.770, 0.990], [2.080, 0.690, 1.130], [2.215, 0.610, 1.262]], quarter: [[2.880, 0.610, 1.285], [3.070, 0.690, 1.150], [3.240, 0.740, 1.010]],
            rails: 0.420, track: [1.516, 1.504], tyre: TYRE, kg: 0.86, brow: 0.775, bumpers: [[0.158, 0.420, 0.490], [5.130, 0.440, 0.480]],
        },
        cell: 0.0085, wide: 1.0, arch, low, nose: front, hood, scuttle, door, sill, roof, deck: |_| 1.0, boot: |_| 1.0, tail: stern, screen, rear, glass, quarter: |_| 1.0,
        vent: Some([[2.176, 0.982], [2.244, 1.264]]), over: Finish::Second, cloth: (mild, 0.9), bright: true, behind: None, bed: Some(BED),
    }
}

const LAMPS: [[f32; 2]; 2] = [[0.594, 0.732], [0.796, 0.732]];

/// The outer face of a bumper as `wrap` wants it, foot to top, from a few points given top to foot.
fn smooth(k: &[[f32; 2]], n: usize) -> Vec<[f32; 2]> {
    let l = Curve::new(k);
    (0..=n).rev().map(|i| l.at(l.len() * i as f32 / n as f32)).collect()
}

fn face(b: &mut Bench, nose: &Mesh) {
    let steel = mild();
    let mouth = |p: Vec3| { let q = r(p); square(q.y, q.z, [-0.466, 0.612], [0.466, 0.806], 0.010) };
    let hole = |p: Vec3, grow: f32| { let q = r(p); LAMPS.iter().map(|l| square(q.y, q.z, [l[0] - 0.090 - grow, l[1] - 0.090 - grow], [l[0] + 0.090 + grow, l[1] + 0.090 + grow], 0.052)).fold(f32::MAX, f32::min) };
    b.stage = 7;
    b.sheet("nose panel", fold(nose.keep(|p| 0.5425 - p.y).drop(mouth).drop(|p| hole(p, 0.0)), 0.002, 0.014).both(), Finish::Paint, 0.9, 6.0, &steel);
    b.sheet("front valance", fold(nose.keep(|p| p.y - 0.5395).drop(|p| (p.x.abs() - 0.52).max(0.440 - p.y).max(p.y - 0.60)), 0.002, 0.012).both(), Finish::Black, 0.9, 5.0, &steel);
    b.stage = 8;
    let rim = |z: &dyn Fn(Vec3) -> f32| rim_of(&nose.keep(z).both(), 520);
    b.sheet("grille surround", funnel(&rim(&mouth), c(0.0, 0.0, 0.709), [0.010, 0.03], Vec3::NEG_Z, 0.002, 0.060), Finish::Black, 1.2, 1.6, &plastic());
    // the grille keeps the point of the face
    let deep = |y: f32| 0.172 + bow(y.abs());
    b.sheet("grille", Mesh::grid(14, 100, |s, t| { let y = 0.460 * (2.0 * t - 1.0); c(deep(y) + 0.016, y, 0.616 + 0.186 * s) }), Finish::Black, 2.0, 1.8, &plastic());
    let row = |z: f32, d: f32, w: f32| (0..=60).map(|i| { let y = w * (i as f32 / 30.0 - 1.0); c(deep(y) + d, y, z) }).collect::<Vec<_>>();
    let mut fins = Mesh::default();
    for i in 0..5 {
        for z in [0.6245f32, 0.7345] {
            fins.add(&bead(&row(z + 0.0150 * i as f32, 0.0, 0.458), 0.010, 0.0020, false));
        }
    }
    for i in 0..=22 {
        let y = 0.440 * (i as f32 / 11.0 - 1.0);
        for z in [0.618f32, 0.728] { fins.add(&beam(&[c(deep(y) + 0.006, y, z), c(deep(y) + 0.006, y, z + 0.072)], 0.0012, 0.006)); }
    }
    b.rides("grille fins", fins, Finish::Black, 1.2, "grille");
    // a painted bar across the middle, bright along both edges, and a bright frame to each half
    b.rides("grille bar", bead(&row(0.7090, -0.016, 0.460), 0.012, 0.0085, false), Finish::Paint, 0.5, "grille");
    let mut trims = Mesh::default();
    for z in [0.6985f32, 0.7195] { trims.add(&bead(&row(z, -0.018, 0.460), 0.005, 0.0024, false)); }
    for (z0, z1) in [(0.6175f32, 0.6930f32), (0.7250, 0.8005)] {
        let mut l = row(z0, -0.004, 0.456);
        l.extend(row(z1, -0.004, 0.456).into_iter().rev());
        trims.add(&bead(&l, 0.0040, 0.0026, true));
    }
    trims.add(&bead(&rim(&|p| mouth(p) - 0.002), 0.0050, 0.0045, true));
    b.rides("grille trims", trims, Finish::Chrome, 0.8, "nose panel");
    for (n, l) in ["inner headlamp", "outer headlamp"].iter().zip(LAMPS) {
        let p = FORM.front(l[0], l[1], -0.014);
        round_lamp(b, n, p, if l[0] > 0.7 { Vec3::new(0.10, 0.0, 1.0).normalize() } else { Vec3::Z }, 0.0725, Finish::Chrome, "nose panel");
        // a bright frame, square with round corners, that dishes in to the round glass
        let round = |g: f32| rim_of(&nose.keep(|p| { let q = r(p); square(q.y, q.z, [l[0] - 0.090 - g, l[1] - 0.090 - g], [l[0] + 0.090 + g, l[1] + 0.090 + g], 0.052) }), 160);
        let edge = round(0.001);
        let bezel = Mesh::grid(14, 160, |s, t| {
            let e = edge[((t * 160.0).round() as usize) % 160];
            let d = Vec2::new(e.x - p.x, e.y - p.y).normalize_or_zero() * 0.0755;
            let q = Vec3::new(p.x + d.x, p.y + d.y, p.z);
            e.lerp(q, s) + Vec3::Z * (0.004 * (1.0 - s) - 0.012 * (s * std::f32::consts::PI).sin())
        }).weld(1e-5);
        b.rides(&format!("{n} bezel ~"), bezel, Finish::Chrome, 0.2, "nose panel");
        b.rides(&format!("{n} trim ~"), bead(&edge, 0.0045, 0.0045, true), Finish::Chrome, 0.1, "nose panel");
    }
    // a thin bright bumper: a rolled lip on top, hollow below it, running back under the face
    let section = smooth(&[[0.020, 0.598], [0.060, 0.597], [0.082, 0.590], [0.088, 0.578], [0.082, 0.566], [0.070, 0.552], [0.058, 0.530], [0.054, 0.500], [0.052, 0.470], [0.042, 0.440], [0.030, 0.420], [0.017, 0.412]], 34);
    b.sheet("front bumper", wrap(&FORM, 0.500, 0.345, 0.0, &section, 0.42), Finish::Chrome, 3.0, 15.0, &steel);
    for (n, f, r0, d) in [("turn lamp bezel ~", Finish::Chrome, 0.046f32, 0.0f32), ("turn lamp ~", Finish::AmberLens, 0.037, 0.004)] {
        let p = FORM.front(0.672, 0.500, 0.0) + Vec3::Z * (0.056 + d);
        b.rides(n, turned(p, Vec3::new(0.05, -0.05, 1.0).normalize(), &[[0.0, r0], [0.006, r0], [0.009, r0 * 0.90], [0.011, r0 * 0.5], [0.0115, 0.0]], 40), f, 0.1, "front bumper");
    }
    b.rides("front plate", boxed(c(-0.040, 0.0, 0.482), [0.152, 0.074, 0.0015], 0.001), Finish::White, 0.3, "front bumper");
    b.sheet("bumper brace", beam(&[c(0.196, -0.66, 0.490), c(0.150, -0.40, 0.490), c(0.050, 0.0, 0.490), c(0.150, 0.40, 0.490), c(0.196, 0.66, 0.490)], 0.014, 0.022), Finish::Under, 1.8, 6.0, &hot());
    b.sheet("radiator cover", Mesh::grid(20, 80, |s, t| {
        let y = 0.74 * (2.0 * t - 1.0);
        let x = 0.200 + bow(y.abs());
        let x = x + (0.452 - x) * s;
        c(x, y, 0.790 + 0.004 * s - 0.006 * ((s * 5.0).fract() - 0.5).abs())
    }), Finish::Black, 1.2, 4.0, &steel);
    for (x, y, reach, kn) in [("bumper brace", "front bumper bracket ~", 0.13, 16.0), ("front bumper", "bumper brace", 0.12, 12.0), ("front bumper", "front bumper bracket ~", 0.15, 12.0), ("grille surround", "nose panel", 0.03, 3.0), ("grille", "grille surround", 0.06, 3.0), ("nose panel", "front valance", 0.03, 5.0), ("nose panel", "front wing ~", 0.03, 6.0), ("front valance", "front wing ~", 0.03, 5.0), ("radiator cover", "radiator support", 0.05, 6.0), ("radiator cover", "nose panel", 0.07, 5.0), ("front bumper", "front valance", 0.09, 3.0)] {
        b.weld(x, y, reach, 0.05, kn);
    }
}

fn stern_parts(b: &mut Bench, k: &Cut, tail: &Mesh, all: &Mesh) {
    let steel = mild();
    // lamps in the corners, a little of each round the side
    let lamp = |p: Vec3| { let q = r(p); square(q.y, q.z, [0.752, 0.630], [1.5, 0.778], 0.006).max(5.120 - q.x) };
    b.stage = 5;
    b.sheet("tail corner ~", fold(tail.keep(|p| (0.7390 - p.x).max(0.5700 - p.y)).drop(lamp), 0.002, 0.012), Finish::Paint, 0.9, 1.6, &steel);
    b.sheet("rear valance", fold(tail.keep(|p| (p.y - 0.6420).max((p.y - 0.5670).min(p.x - 0.7365))), 0.002, 0.012).both(), Finish::Paint, 0.9, 7.0, &steel);
    b.stage = 8;
    let glow = all.keep(lamp);
    b.sheet("tail lamp housing ~", glow.clone().offset(-0.024).hem(0.002, 0.018, |_| true), Finish::Silver, 1.6, 0.9, &plastic());
    let lens = all.keep(|p| lamp(p) + 0.007).refine(0.005).map(|p| p - FORM.out(p) * (0.0016 * ((p.y * 480.0).sin() * 0.5 + 0.5)));
    b.rides("tail lamp ~", lens.offset(0.002).hem(0.002, 0.014, |_| true), Finish::RedLens, 0.4, "tail lamp housing ~");
    b.rides("tail lamp frame ~", bead(&rim_of(&all.keep(|p| lamp(p) - 0.001), 260), 0.0055, 0.0050, true), Finish::Chrome, 0.3, "tail corner ~");
    // the band across the gate
    let band = |q: Vec3| square(q.y, q.z, [-0.722, 0.664], [0.722, 0.772], 0.006).max(5.12 - q.x);
    b.stage = 9;
    b.rides("tailgate band", k.plate(all, band, 0.0008).both(), Finish::Second, 0.5, "tailgate");
    b.rides("tailgate band frame", bead(&rim_of(&all.keep(|p| band(r(p))).both(), 520), 0.0045, 0.0055, true), Finish::Chrome, 0.8, "tailgate");
    let on = |y: f32, z: f32, o: f32| { let p = FORM.back(y.abs(), z, o); Vec3::new(y, p.y, p.z) };
    b.rides("reversing lamp frame ~", boxed(on(0.545, 0.718, 0.003), [0.082, 0.036, 0.006], 0.004), Finish::Chrome, 0.1, "tailgate");
    b.rides("reversing lamp ~", boxed(on(0.545, 0.718, 0.007), [0.073, 0.027, 0.006], 0.004), Finish::White, 0.2, "tailgate");
    b.rides("tailgate pull", boxed(on(0.0, 0.850, 0.004), [0.070, 0.019, 0.009], 0.008).with(&boxed(on(0.0, 0.843, 0.016), [0.050, 0.008, 0.006], 0.005)), Finish::Chrome, 0.4, "tailgate");
    // bright cap along the rails and over the gate
    let rail: Vec<Vec3> = (0..=160).map(|i| { let x = 3.420 + (5.030 - 3.420) * i as f32 / 160.0; let y = 0.695 + 0.085 * ease(3.44, 3.62, x) + 0.030 * ease(3.4, 4.0, x) - 0.012 * ease(4.6, 5.1, x); FORM.top(x, y, 0.002) }).collect();
    b.stage = 5;
    b.rides("rail cap ~", bead(&rail, 0.017, 0.0040, false), Finish::Chrome, 1.0, "quarter panel ~");
    b.rides("tailgate cap", bead(&(0..=60).map(|i| { let y = 0.715 * (i as f32 / 30.0 - 1.0); let p = FORM.top(5.044, y.abs(), 0.002); Vec3::new(y, p.y, p.z) }).collect::<Vec<_>>(), 0.004, 0.013, false), Finish::Chrome, 0.7, "tailgate");
    b.stage = 8;
    let section = smooth(&[[0.006, 0.590], [0.070, 0.589], [0.098, 0.581], [0.110, 0.566], [0.112, 0.550], [0.106, 0.520], [0.096, 0.470], [0.076, 0.430], [0.034, 0.395], [0.017, 0.384]], 30);
    b.sheet("rear bumper", wrap(&FORM, 0.500, 4.985, 0.0, &section, 0.35), Finish::Chrome, 2.4, 15.0, &hot());
    b.rides("rear plate", boxed(c(5.274, 0.0, 0.482), [0.152, 0.070, 0.0015], 0.001), Finish::White, 0.3, "rear bumper");
    b.weld("rear bumper", "rear bumper bracket ~", 0.15, 0.05, 16.0);
    for (x, y, reach, kn) in [("tail corner ~", "quarter panel ~", 0.04, 7.0), ("rear valance", "quarter panel ~", 0.04, 7.0), ("tail corner ~", "rear valance", 0.03, 6.0), ("rear valance", "bed floor", 0.19, 7.0), ("rear valance", "lower back", 0.20, 6.0), ("tail lamp housing ~", "tail corner ~", 0.05, 3.0), ("rear bumper", "rear valance", 0.09, 4.0)] {
        b.weld(x, y, reach, 0.05, kn);
    }
}

fn trim(b: &mut Bench, k: &Cut, all: &Mesh) {
    k.lips(b, Finish::Chrome);
    // two broad bands over the dome
    b.stage = 9;
    let stripe = |q: Vec3| (0.120 - q.y).max(q.y - 0.375);
    b.rides("hood band ~", k.plate(all, |q| stripe(q).max(hood(q) + 0.006).max(0.300 + bow(q.y) - q.x), 0.0022), Finish::Second, 0.1, "hood");
    let pin = FORM.top(0.420, 0.610, 0.0);
    b.rides("hood pin ~", turned(pin, Vec3::Y, &[[0.0, 0.030], [0.003, 0.029], [0.004, 0.010], [0.022, 0.007], [0.024, 0.0]], 32), Finish::Chrome, 0.1, "hood");
    // where grained cloth meets paint
    b.stage = 5;
    let seam: Vec<Vec3> = k.along(&[[2.880, 0.946], [3.030, 0.950], [3.120, 0.956], [3.200, 0.980], [3.260, 1.022], [3.300, 1.060]], 0.002);
    b.rides("roof seam strip ~", bead(&seam, 0.005, 0.0055, false), Finish::Chrome, 0.3, "quarter panel ~");
    for (n, a, z, on, stage, h) in [("wing front", 0.400f32, 0.585f32, "front wing ~", 7, 0.530f32), ("wing", 1.340, 1.668, "front wing ~", 7, 0.468), ("front door", 1.682, 2.957, "front door ~", 6, 0.468), ("quarter", 2.972, 3.470, "quarter panel ~", 5, 0.464), ("tail", 4.285, 5.030, "quarter panel ~", 5, 0.466)] {
        b.stage = stage;
        b.rides(&format!("{n} strip ~"), k.plate(all, |q| ((q.z - h).abs() - 0.0075).max(a - q.x).max(q.x - z).max(0.7 - q.y), 0.005), Finish::Chrome, 0.4, on);
        b.rides(&format!("{n} strip inlay ~"), k.plate(all, |q| ((q.z - h).abs() - 0.0030).max(a - q.x).max(q.x - z).max(0.7 - q.y), 0.0060), Finish::Black, 0.1, on);
    }
    b.stage = 6;
    k.handle(b, 2.800, 0.858);
    k.mirror(b, 2.060, 0.955, Finish::Chrome, true);
    let chip = |x: f32, z: f32, w: f32, h: f32, off: f32| k.plate(all, move |q| square(q.x, q.z, [x - w, z - h], [x + w, z + h], 0.004).max(0.7 - q.y), off);
    b.stage = 7;
    for z in [0.437f32, 0.464] {
        let n = if z < 0.45 { "lower" } else { "upper" };
        b.rides(&format!("{n} side marker ~"), chip(0.455, z, 0.062, 0.0095, 0.004), Finish::Amber, 0.1, "front wing ~");
    }
    b.rides("rear side marker ~", chip(4.960, 0.560, 0.046, 0.013, 0.004), Finish::Red, 0.1, "quarter panel ~");
    let mut vents = Mesh::default();
    for i in 0..30 {
        let y = 0.05 + 0.019 * i as f32;
        let x = 1.602 + 0.120 * (y / 0.74).powi(2);
        vents.add(&beam(&[FORM.top(x, y, 0.0005), FORM.top(x + 0.045, y, 0.0005)], 0.0040, 0.0008));
    }
    b.rides("scuttle vents ~", vents, Finish::Black, 0.1, "scuttle panel");
    wipers(b, &[[[0.42, 0.025], [-0.10, 0.075]], [[-0.16, 0.025], [-0.62, 0.105]]], |y, h| {
        let p = FORM.top(1.655 + screen_bow(y) + 0.79 * h, y.abs(), 0.010);
        Vec3::new(y, p.y, p.z)
    }, "scuttle panel");
}

/// A pressed wheel with five slim bright spokes standing on a dark dish: dish, spokes, nuts.
fn slim_five() -> (Mesh, Mesh, Mesh) {
    let dish = Mesh::lathe(&[[0.030, 0.0], [0.030, 0.060], [0.026, 0.072], [0.004, 0.092], [-0.006, 0.120], [0.006, 0.146], [0.030, 0.160], [0.036, 0.170]].map(Vec2::from), 140);
    let mut spokes = Mesh::default();
    for i in 0..5 {
        let (s, k) = (i as f32 / 5.0 * TAU).sin_cos();
        let (d, e) = (Vec3::new(0.0, k, s), Vec3::new(0.0, -s, k));
        spokes.add(&Mesh::grid(50, 22, |a, t| {
            let q = 2.0 * t - 1.0;
            let l = 0.030 + 0.134 * a;
            // broad at the hub, slim in the middle, spread where it meets the rim, a groove along it
            let w = glide(&[[0.030, 0.022], [0.060, 0.0205], [0.095, 0.0155], [0.130, 0.0165], [0.152, 0.024], [0.164, 0.036]], l);
            let high = glide(&[[0.030, 0.043], [0.060, 0.047], [0.095, 0.050], [0.130, 0.046], [0.164, 0.038]], l);
            let edge = (1.0 - q.abs().powi(6)).max(0.0).sqrt();
            let groove = 0.0060 * ease(0.55, 0.35, q.abs()) * ease(0.050, 0.066, l) * ease(0.150, 0.136, l);
            Vec3::X * (high - 0.030 * (1.0 - edge) - groove) + d * l + e * w * q
        }));
    }
    let cap = turned(Vec3::X * 0.040, Vec3::X, &[[0.0, 0.034], [0.016, 0.033], [0.022, 0.028], [0.0235, 0.018], [0.024, 0.0]], 44);
    (barrel(TYRE.bead, 0.090).with(&dish), spokes.with(&cap), lugs(5, 0.030, 0.0560, 0.0))
}

fn wheels(b: &mut Bench) {
    let (dish, spokes, nuts) = slim_five();
    let grow = TYRE.bead / 0.1812;
    b.stage = 10;
    for (axle, x, track) in [("front", FORM.axle, 1.516f32), ("rear", FORM.rear, 1.504)] {
        let ring = Mesh::lathe(&[[0.0930, 0.1950 * grow], [0.0970, 0.1915 * grow], [0.0900, 0.1850 * grow], [0.0780, 0.1790 * grow], [0.0600, 0.1700 * grow], [0.0400, 0.1610 * grow]].map(Vec2::from), 140);
        let hub = c(x, track * 0.5, TYRE.hub);
        let lump = if axle == "front" { "front ~ corner" } else { "rear axle" };
        shoe(b, axle, lump, hub, TYRE, (dish.clone(), Finish::Black), vec![("spokes", spokes.clone(), Finish::Chrome), ("trim ring", ring, Finish::Chrome), ("nuts", nuts.clone(), Finish::Chrome)], [10.5, 8.4]);
        b.inner(&format!("{axle} tyre line ~"), TYRE.band(0.2550, 0.2600).moved(hub), Finish::White, 0.02, lump);
    }
}

fn cabin_parts(b: &mut Bench, k: &Cut) {
    let axis = Vec3::new(0.0, 0.42, -0.90).normalize();
    let hub = c(2.105, 0.370, 0.852);
    k.furnish(b, &Cabin {
        seat: [2.170, 0.370, 0.500],
        bucket: Bucket { front: Vec3::ZERO, wide: 0.258, tall: 0.560, lean: 0.190, sewn: Sewn::Along, rest: Rest::None, hug: 0.020, kg: 17.0 },
        back: [2.960, 0.500],
        dash: &[[1.780, 0.930], [1.870, 0.955], [1.950, 0.963], [2.000, 0.955], [2.016, 0.934], [2.000, 0.914], [1.975, 0.892], [1.955, 0.780], [1.955, 0.745], [1.982, 0.724], [1.982, 0.692], [1.930, 0.640], [1.850, 0.600]],
        dash_wide: 0.690, dash_finish: Finish::Carpet,
        helm: Helm { at: hub, axis, r: 0.198, grip: 0.0125, spokes: &[1.45, -1.45], broad: 0.022, slot: false, flat: 0.0, rim: Finish::Black, arms: Finish::Black, pad: 0.060 },
        pedals: 2,
    });
    // the bar across the wheel: tallest in the middle, a bright line round it
    let up = (Vec3::Y - axis * axis.y).normalize();
    let right = up.cross(axis);
    let put = |x: f32, y: f32, z: f32| hub + right * x + up * y + axis * z;
    let tall = |q: f32| 0.040 - 0.014 * q.abs();
    let bar = Mesh::grid(40, 90, |s, t| {
        let (p, q) = (2.0 * s - 1.0, 2.0 * t - 1.0);
        let e = ((1.0 - p.abs().powi(10)) * (1.0 - q.abs().powi(24))).max(0.0).powf(0.35);
        put(0.176 * q, -0.012 + tall(q) * p, -0.032 + 0.040 * e - 0.006 * q * q)
    });
    if let Some(p) = b.parts.iter_mut().find(|p| p.name == "horn pad") { p.mesh = bar; }
    let mut line: Vec<Vec3> = (0..=30).map(|i| { let q = 0.86 * (i as f32 / 15.0 - 1.0); put(0.176 * q, -0.012 + 0.74 * tall(q), 0.0085 - 0.006 * q * q) }).collect();
    line.extend((0..=30).map(|i| { let q = 0.86 * (1.0 - i as f32 / 15.0); put(0.176 * q, -0.012 - 0.74 * tall(q), 0.0085 - 0.006 * q * q) }));
    b.rides("horn pad line", bead(&line, 0.0016, 0.0016, true), Finish::Chrome, 0.05, "steering wheel");
    b.rides("stalks", stalks(hub, axis, 0.17), Finish::Chrome, 0.2, "steering column");
    // round dials sunk in a black panel under the brow: three large, two small, the rest beside them
    let on = |y: f32, z: f32, d: f32| c(1.975 - (0.888 - z) * 0.18 + 0.035 * (y / 0.69f32).powi(4) + d, y, z);
    let panel = |y0: f32, y1: f32, d: f32| Mesh::grid(10, 60, |s, t| on(y0 + (y1 - y0) * t, 0.776 + 0.118 * s, d)).hem(0.002, 0.012, |_| true);
    b.rides("instrument panel", panel(-0.060, 0.640, 0.010), Finish::Black, 0.9, "dash");
    let mut edge = (0..=50).map(|i| on(-0.060 + 0.700 * i as f32 / 50.0, 0.776, 0.013)).collect::<Vec<_>>();
    edge.extend((0..=50).map(|i| on(0.640 - 0.700 * i as f32 / 50.0, 0.894, 0.013)));
    b.rides("instrument panel frame", bead(&edge, 0.0025, 0.0025, true), Finish::Chrome, 0.2, "dash");
    let mut board = Board::default();
    let speed = ["0", "20", "40", "60", "80", "100", "120", "140"];
    let turns = ["0", "10", "20", "30", "40", "50", "60", "70"];
    board.dial(&Dial { x: 0.0, y: 0.0, r: 0.0470, sweep: [-2.20, 2.20], marks: 8, steps: 4, says: &speed, needle: 0.0, red: 2.0 });
    board.dial(&Dial { x: -0.112, y: 0.0, r: 0.0470, sweep: [-2.20, 2.20], marks: 8, steps: 5, says: &turns, needle: 0.11, red: 0.76 });
    board.dial(&Dial { x: 0.112, y: 0.0, r: 0.0470, sweep: [0.0, TAU * 11.0 / 12.0], marks: 12, steps: 5, says: &["12", "1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11"], needle: 0.42, red: 2.0 });
    for (x, needle, says) in [(-0.202f32, 0.45f32, ["0", "30", "60"]), (0.202, 0.70, ["E", "/", "F"])] {
        board.dial(&Dial { x, y: 0.018, r: 0.0280, sweep: [-1.0, 1.0], marks: 3, steps: 2, says: &says, needle, red: 2.0 });
    }
    for x in [-0.214f32, -0.186, 0.186, 0.214] { board.rocker([x, -0.036], [0.0110, 0.0100], Finish::White); }
    board.fit(b, "dial", on(0.370, 0.838, 0.013), Vec3::new(0.0, 0.18, -0.984), "dash");
    let mut side = Board::default();
    side.wireless([0.0, 0.026], [0.066, 0.024]);
    side.slab(Finish::Dial, [0.0, -0.031], [0.066, 0.020], 0.002).frame(Finish::Chrome, [0.0, -0.031], [0.066, 0.020], 0.003, 0.0012, 0.0035);
    for (i, x) in [-0.030f32, 0.010, 0.035].into_iter().enumerate() {
        side.slab(Finish::Silver, [0.0, -0.041 + 0.010 * i as f32], [0.050, 0.0009], 0.0032).slab(Finish::Silver, [x, -0.041 + 0.010 * i as f32], [0.0030, 0.0040], 0.0110);
    }
    side.fit(b, "radio", on(0.050, 0.838, 0.013), Vec3::new(0.0, 0.18, -0.984), "dash");
    // the lid of the glove box bulges out to the edge of the dash
    b.rides("dash glove box lid", Mesh::grid(20, 60, |s, t| on(-0.605 + 0.500 * t, 0.780 + 0.108 * s, 0.012 + 0.012 * (s * std::f32::consts::PI).sin())).hem(0.003, 0.014, |_| true), Finish::Carpet, 1.2, "dash");
    b.rides("glove box catch", turned(on(-0.355, 0.838, 0.024), Vec3::NEG_Z, &[[0.0, 0.015], [0.006, 0.014], [0.009, 0.010], [0.010, 0.0]], 28).with(&boxed(on(-0.355, 0.838, 0.036), [0.011, 0.003, 0.003], 0.002)), Finish::Chrome, 0.1, "dash");
    k.console(b, &[[1.970, 0.500], [2.030, 0.525], [2.130, 0.520], [2.370, 0.500], [2.600, 0.500], [2.780, 0.510], [2.800, 0.470]], 0.092, 2.250, Finish::Black);
    // seats: cord down both edges of the back and cushion, square head rests right on top
    let seat = b.parts.iter().find(|p| p.name == "seat left").map(|p| p.mesh.clone()).unwrap_or_default();
    let cord = crate::stitch::piping(&seat, |p| (p.x - 0.370).abs() - 0.222, |p, n| n.y > 0.05 || (n.z > 0.2 && p.y > 0.55), 0.0034);
    b.rides("seat piping ~", cord, Finish::Black, 0.1, "seat ~");
    let top = seat.points.iter().map(|p| p.y).fold(0.0, f32::max);
    let back = seat.points.iter().filter(|p| p.y > top - 0.03).map(|p| p.z).fold((0.0, 0.0), |(s, n), z| (s + z, n + 1.0));
    let m = Vec3::new(0.370, top + 0.082, back.0 / f32::max(back.1, 1.0) - 0.010);
    let rest = Mesh::grid(60, 60, |s, t| {
        let (a, q) = (TAU * t, 2.0 * s - 1.0);
        let e = (1.0 - q.abs().powi(12)).max(0.0).powf(0.40);
        let k = |v: f32| v.signum() * v.abs().powf(0.45);
        m + Vec3::new(0.128 * q, 0.088 * k(a.sin()) * e, (0.052 + 0.012 * a.sin()) * k(a.cos()) * e)
    });
    b.inner("head rest ~", rest, Finish::Leather, 1.4, "seat ~");
    // carpeted shelf and spare wheel cover behind the seats
    let fl = k.coupe.floor;
    b.rides("cab back trim", Mesh::grid(30, 60, |s, t| c(3.135 + 0.075 * s, 0.600 * (2.0 * t - 1.0), fl + 0.300 + (0.885 - fl - 0.300) * s)), Finish::Carpet, 3.0, "rear seat wall");
}

fn make() -> (Vec<Piece>, Vec<Fix>) {
    let mut b = Bench::default();
    let k = cut();
    k.coupe.build(&mut b);
    // the panel round the radiator is black, as it left the works
    if let Some(p) = b.parts.iter_mut().find(|p| p.name == "radiator support") { p.finish = Finish::Black; }
    k.coupe.open_back(&mut b, &BED);
    k.coupe.stiffen(&mut b, 1.8);
    k.coupe.works(&mut b, 0.090, 1.0, |n, f| match n { "rocker cover left" | "rocker cover right" | "air cleaner" => Finish::Chrome, _ => f }, true);
    wheels(&mut b);
    let s = k.dress(&mut b);
    face(&mut b, &s.nose);
    stern_parts(&mut b, &k, &s.tail, &s.all);
    trim(&mut b, &k, &s.all);
    cabin_parts(&mut b, &k);
    k.hang(&mut b);
    // the hood is held by its own skin at the hinges too, so that it folds instead of flying off
    for x in [1.40, 1.50] {
        b.bolt("hood", "apron ~", FORM.top(x, 0.60, -0.030), 24.0);
    }
    k.coupe.firm_doors(&mut b, "front door ~", ("hinge post ~", k.coupe.wall + 0.215), ("lock post ~", k.coupe.post - 0.005));
    b.done()
}
