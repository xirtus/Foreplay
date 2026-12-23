// SPDX-License-Identifier: MPL-2.0
//! Poplin: a big quiet front-wheel-drive saloon from the turn of the century. A welded shell of
//! thin steel with box rails in the nose, plastic bumper covers over steel beams, a vee-six lying
//! across the car, and one long arch of side glass.

use crate::kit::{Bench, Car, Drives, Finish, Piece, Trim, Tyre, at, blob, boxed, bullet, coil, ellipse, laminated, metal, resample, rod, toughened, turned};
use crate::rig::Fix;
use crate::shape::{Curve, Mesh, ease, path, polygon};
use crate::vehicle::Matter;
use crate::works::{Cab, Loft, beam, bench_seat, blade, canopy, flat_spokes, inside_by, smooth_max, vee_eight};
use bevy_math::{Quat, Vec2, Vec3};
use std::f32::consts::{PI, TAU};
use std::sync::LazyLock;

pub const CAR: Car = Car {
    name: "poplin",
    trim: Trim { paint: [0.50, 0.455, 0.375], second: [0.02; 3], metal: 0.55, seats: [0.36, 0.29, 0.21], carpet: [0.20, 0.16, 0.12] },
    weighs: 1560.0,
    drives: Drives { low: true, top_speed: 57.0, to_sixty: 8.2, grip: 0.96, front_drive: 1.0, redline_rpm: 6200.0, drag_area: 0.62, spring: 34_000.0 },
    make,
};

const AXLE: f32 = 0.950;
const REAR: f32 = 3.670;
const TRACK: [f32; 2] = [1.550, 1.525];
const TYRE: Tyre = Tyre { r: 0.324, wide: 0.205, bead: 0.1935, hub: 0.314, blocks: false };

/// `x` behind the nose, `y` left of the middle, `z` above the road.
fn c(x: f32, y: f32, z: f32) -> Vec3 {
    at(x - AXLE, y, z)
}

/// The same place read back: x, distance from the middle, z.
fn r(p: Vec3) -> Vec3 {
    Vec3::new(AXLE - p.z, p.x.abs(), p.y)
}

/// The skin above the bumpers as if nose and tail were cut off square; `swept` rounds them. Each
/// row: x, height in the middle, crest (y, z), widest point (y, z), lower edge (y, z).
const LINES: [[f32; 8]; 31] = [
    [0.030, 0.604, 0.632, 0.602, 0.702, 0.520, 0.667, 0.300],
    [0.043, 0.640, 0.644, 0.634, 0.718, 0.525, 0.682, 0.292],
    [0.057, 0.672, 0.655, 0.662, 0.732, 0.530, 0.696, 0.285],
    [0.076, 0.704, 0.666, 0.690, 0.745, 0.534, 0.710, 0.280],
    [0.101, 0.737, 0.680, 0.716, 0.765, 0.538, 0.730, 0.272],
    [0.136, 0.768, 0.699, 0.744, 0.790, 0.542, 0.757, 0.262],
    [0.206, 0.806, 0.730, 0.779, 0.829, 0.550, 0.799, 0.248],
    [0.350, 0.858, 0.771, 0.826, 0.868, 0.565, 0.841, 0.236],
    [0.550, 0.898, 0.802, 0.862, 0.892, 0.580, 0.870, 0.230],
    [0.760, 0.929, 0.813, 0.888, 0.899, 0.590, 0.872, 0.222],
    [1.000, 0.960, 0.820, 0.910, 0.904, 0.598, 0.868, 0.212],
    [1.200, 0.985, 0.824, 0.923, 0.907, 0.600, 0.862, 0.200],
    [1.450, 1.012, 0.826, 0.936, 0.909, 0.600, 0.853, 0.183],
    [2.000, 1.036, 0.830, 0.944, 0.9105, 0.600, 0.850, 0.176],
    [2.570, 1.041, 0.832, 0.955, 0.9105, 0.602, 0.850, 0.176],
    [3.100, 1.046, 0.831, 0.965, 0.909, 0.612, 0.853, 0.181],
    [3.450, 1.050, 0.827, 0.971, 0.907, 0.625, 0.865, 0.200],
    [3.670, 1.052, 0.822, 0.975, 0.905, 0.635, 0.872, 0.215],
    [4.000, 1.053, 0.808, 0.980, 0.899, 0.640, 0.868, 0.235],
    [4.250, 1.036, 0.794, 0.980, 0.889, 0.632, 0.858, 0.255],
    [4.450, 1.022, 0.774, 0.973, 0.870, 0.618, 0.838, 0.268],
    [4.600, 1.007, 0.752, 0.961, 0.844, 0.600, 0.810, 0.276],
    [4.680, 0.996, 0.733, 0.950, 0.820, 0.590, 0.786, 0.282],
    [4.715, 0.985, 0.719, 0.939, 0.803, 0.585, 0.769, 0.285],
    [4.737, 0.966, 0.707, 0.921, 0.788, 0.582, 0.754, 0.286],
    [4.748, 0.940, 0.698, 0.900, 0.777, 0.580, 0.743, 0.287],
    [4.757, 0.895, 0.689, 0.868, 0.766, 0.577, 0.732, 0.288],
    [4.764, 0.850, 0.681, 0.833, 0.756, 0.574, 0.722, 0.289],
    [4.772, 0.790, 0.670, 0.782, 0.743, 0.570, 0.709, 0.290],
    [4.780, 0.720, 0.659, 0.718, 0.729, 0.565, 0.696, 0.290],
    [4.786, 0.650, 0.648, 0.650, 0.716, 0.560, 0.683, 0.290],
];

static SKIN: LazyLock<Loft> = LazyLock::new(|| Loft::new(&LINES, |a| a.powf(2.2), 1.9, 1.0));

/// How far the nose runs back off the middle line.
fn nose_back(y: f32) -> f32 {
    0.235 * (y.abs() / 0.735).powf(2.6)
}

/// How far the nose and tail run back (or forward) off the middle line.
fn sweep_by(u: f32, y: f32) -> f32 {
    let y = y.abs();
    nose_back(y) * ease(1.15, 0.10, u) - 0.150 * (y / 0.72).powf(2.6) * ease(3.75, 4.60, u)
}

/// Where along the square-cut body a finished point came from.
fn straight(x: f32, y: f32) -> f32 {
    let mut u = x;
    for _ in 0..12 {
        u += 0.8 * (x - u - sweep_by(u, y));
    }
    u
}

/// The skin from the side, `out` proud of it.
fn side(x: f32, z: f32, out: f32) -> Vec3 {
    let (mut u, mut y) = (x, 0.85);
    for _ in 0..12 {
        y = SKIN.side(u, z);
        u += 0.8 * (x - u - sweep_by(u, y));
    }
    c(x, y + out, z)
}

const ARCH: [f32; 2] = [0.365, 0.352];
const HUBS: [[f32; 2]; 2] = [[0.955, 0.325], [3.675, 0.314]];

fn half_skin() -> Mesh {
    SKIN.half(0.0092, 190, |u, y, z| {
        // a soft raised rim round each wheel
        let x = u + sweep_by(u, y);
        let rim = if y > 0.70 && z < 0.8 { (0..2).map(|i| ease(0.034, 0.008, (Vec2::new(x - HUBS[i][0], z - HUBS[i][1]).length() - ARCH[i]).abs())).sum::<f32>() * 0.0045 } else { 0.0 };
        // a crease each side of the hood, from the grille's corners to the screen's
        let line = 0.385 + 0.215 * ((x - 0.12) / 1.10);
        let lift = if z > 0.70 && x < 1.6 { 0.0075 * ease(line + 0.022, line - 0.016, y) * ease(0.10, 0.30, x) * ease(1.50, 1.20, x) } else { 0.0 };
        c(x, y + rim, z + lift)
    })
}

/// Wheel openings; negative inside.
fn arch(p: Vec3) -> f32 {
    let q = r(p);
    if q.y < 0.62 { 0.1 } else { opening(q) }
}

/// The same all the way in, for the covers whose lower lips turn under the car.
fn opening(q: Vec3) -> f32 {
    (0..2).map(|i| {
        let d = Vec2::new(q.x - HUBS[i][0], q.z - HUBS[i][1]);
        if d.y > 0.0 { d.length() - ARCH[i] } else { d.x.abs() - ARCH[i] + 0.04 * d.y.abs() }
    }).fold(1.0, f32::min)
}

// ---- cabin, in lengths behind the front axle ----

fn screen(y: f32, h: f32) -> f32 {
    let k = (h - 1.020) / 0.380;
    1.300 - AXLE + 0.840 * k - 0.050 * (k * PI).sin().max(0.0) + (0.170 - 0.090 * k) * (y / 0.735).abs().powf(2.4)
}

fn back(y: f32, h: f32) -> f32 {
    let k = (h - 1.052) / 0.356;
    4.120 - AXLE - 0.700 * k + 0.050 * (k * PI).sin().max(0.0) - (0.100 - 0.045 * k) * (y / 0.69).powi(2)
}

fn flank(h: f32) -> f32 {
    0.797 - 0.350 * (h - 0.955) - 0.15 * (h - 0.955).powi(2)
}

/// Inside the cabin this is negative; its zero is roof, pillars and glass in one.
fn cabin(p: Vec3) -> f32 {
    let (u, y, h) = (-p.z, p.x, p.y);
    let d = u + AXLE - 2.780;
    let lid = 1.466 - if d < 0.0 { 0.056 * (-d / 0.67).powf(2.2) } else { 0.055 * (d / 0.68).powf(2.2) } - 0.030 * (y.abs() / 0.58).powf(3.0);
    let sides = (y.abs() - flank(h)) * 0.925;
    let over = smooth_max(h - lid, sides, 0.050);
    let front = smooth_max(over, (screen(y, h) - u) * 0.41, 0.050);
    smooth_max(front, (u - back(y, h)) * 0.45, 0.060)
}

const CAB: Cab = Cab { screen, back, flank, skin: cabin, low: 0.930, high: 1.340, from: 1.00, to: 2.64 };

/// The long arch of the side windows, x and z.
const GLASS: [[f32; 2]; 15] = [[1.600, 0.90], [1.648, 0.955], [1.800, 1.082], [1.950, 1.196], [2.100, 1.291], [2.280, 1.360], [2.550, 1.386], [2.850, 1.390], [3.100, 1.381], [3.300, 1.342], [3.460, 1.254], [3.610, 1.146], [3.750, 1.036], [3.830, 0.966], [3.860, 0.90]];

fn window(p: Vec3) -> f32 {
    static LINE: LazyLock<Vec<Vec2>> = LazyLock::new(|| {
        let k = Curve::new(&GLASS[1..14]);
        let mut v = vec![Vec2::from(GLASS[0])];
        v.extend((0..=60).map(|i| Vec2::from(k.at(k.len() * i as f32 / 60.0))));
        v.push(Vec2::from(GLASS[14]));
        v
    });
    let q = r(p);
    if q.y < 0.42 { 1.0 } else { polygon(Vec2::new(q.x, q.z), &LINE, 0.004) }
}

/// Half a shut line.
const GAP: f32 = 0.0022;

fn flat(q: Vec2, v: &[[f32; 2]], round: f32) -> f32 {
    let v: Vec<Vec2> = v.iter().map(|p| Vec2::from(*p)).collect();
    polygon(q, &v, round)
}

/// A closed outline with every corner drawn out into a curve.
fn soft(v: &[[f32; 2]]) -> Vec<Vec2> {
    let mut v: Vec<Vec2> = v.iter().map(|p| Vec2::from(*p)).collect();
    for _ in 0..3 {
        v = (0..v.len()).flat_map(|i| { let (a, b) = (v[i], v[(i + 1) % v.len()]); [a.lerp(b, 0.25), a.lerp(b, 0.75)] }).collect();
    }
    v
}

/// The hood from above, before nose and tail are swept.
fn hood(p: Vec3) -> f32 {
    let q = r(p);
    if q.z < 0.60 { return 1.0; }
    let edge = flat(Vec2::new(q.x, q.y), &[[-0.2, -0.3], [-0.2, 0.585], [0.170, 0.592], [0.280, 0.650], [0.400, 0.692], [0.620, 0.724], [0.950, 0.745], [1.264, 0.762], [1.243, 0.60], [1.212, 0.40], [1.190, 0.20], [1.184, 0.0], [1.184, -0.3]], 0.004);
    edge.max(0.1370 - straight(q.x, q.y))
}

/// How far round the nose: from the middle, along the front and down the side.
fn round(q: Vec3) -> f32 {
    0.80 * q.y + q.x
}

fn headlamp(p: Vec3) -> f32 {
    let q = r(p);
    if q.x > 0.7 { return 1.0; }
    static LINE: LazyLock<Vec<Vec2>> = LazyLock::new(|| soft(&[[0.405, 0.602], [0.440, 0.604], [0.700, 0.602], [0.950, 0.612], [1.100, 0.640], [1.170, 0.695], [1.205, 0.775], [1.130, 0.806], [0.930, 0.814], [0.700, 0.794], [0.480, 0.764], [0.445, 0.758]]));
    polygon(Vec2::new(round(q), q.z), &LINE, 0.004)
}

fn grille(p: Vec3) -> f32 {
    let q = r(p);
    if q.x > 0.3 { return 1.0; }
    static LINE: LazyLock<Vec<Vec2>> = LazyLock::new(|| soft(&[[-0.5, 0.613], [0.270, 0.613], [0.340, 0.626], [0.382, 0.668], [0.408, 0.715], [0.424, 0.758], [0.360, 0.762], [0.200, 0.765], [-0.5, 0.766]]));
    polygon(Vec2::new(q.y, q.z), &LINE, 0.004)
}

fn tail_lamp(p: Vec3) -> f32 {
    let q = r(p);
    if q.x < 4.2 { return 1.0; }
    // from the middle outward and forward along the side
    let s = q.y + 0.9 * (4.79 - q.x);
    static LINE: LazyLock<Vec<Vec2>> = LazyLock::new(|| soft(&[[0.430, 0.690], [0.500, 0.688], [0.740, 0.686], [1.060, 0.680], [1.135, 0.692], [1.138, 0.760], [1.105, 0.835], [1.050, 0.905], [0.990, 0.950], [0.925, 0.968], [0.865, 0.948], [0.800, 0.888], [0.730, 0.840], [0.630, 0.806], [0.520, 0.768], [0.440, 0.730]]));
    polygon(Vec2::new(s, q.z), &LINE, 0.004)
}

fn boot(p: Vec3) -> f32 {
    let q = r(p);
    if q.x < 4.0 || q.z < 0.62 { return 1.0; }
    let above = flat(Vec2::new(q.x, q.y), &[[4.136, -0.3], [4.136, 0.20], [4.112, 0.50], [4.090, 0.700], [4.900, 0.690], [4.900, -0.3]], 0.0);
    // the opening narrows between the lamps
    let low = (q.y - (0.575 + 0.49 * (q.z - 0.68).max(0.0))).max(0.682 - q.z);
    if q.z > 0.905 { above.max(0.905 - q.z).min(above.max(low)) } else { above.max(low) }
}

/// Front, middle and rear shut lines of the doors at a height.
fn fore(z: f32) -> f32 { 1.447 + 0.050 * ((0.930 - z) / 0.60).clamp(-0.2, 1.4) }
fn mid(z: f32) -> f32 { 2.580 + 0.025 * ((0.950 - z) / 0.62).clamp(-0.6, 1.4) }

/// The upright between the rear door's glass and the fixed pane behind it.
fn post_line(z: f32) -> f32 { 3.535 - 0.42 * (z - 0.950) }

fn front_door(p: Vec3) -> f32 {
    let q = r(p);
    if q.y < 0.60 { 1.0 } else { smooth_max((fore(q.z) - q.x).max(q.x - mid(q.z)), 0.319 - q.z, 0.030) }
}

fn rear_door(p: Vec3) -> f32 {
    let q = r(p);
    if q.y < 0.60 { return 1.0; }
    flat(Vec2::new(q.x, q.z), &[[mid(0.319), 0.332], [mid(0.332) + 0.013, 0.319], [3.270, 0.319], [3.302, 0.340], [3.330, 0.430], [3.385, 0.560], [3.462, 0.680], [3.520, 0.790], [3.545, 0.880], [3.542, 0.945], [3.480, 1.10], [mid(1.0), 1.10], [mid(0.64), 0.64]], 0.0)
}

fn galvanised() -> Matter { metal(1.75e8, 3.1e8, 0.80) }
fn strong() -> Matter { metal(3.1e8, 4.6e8, 0.50) }
fn plastic() -> Matter {
    Matter { density: 950.0, young: 1.5e9, poisson: 0.4, yield_curve: vec![[0.0, 2.2e7], [0.5, 3.4e7]], fail_strain: 0.8, ..metal(1.0, 1.0, 1.0) }
}

/// Everything cut from the painted skin.
fn panels(b: &mut Bench) {
    let mild = galvanised();
    let skin = half_skin();
    let fold = |m: Mesh, r: f32, d: f32| m.hem(r, d, |p| p.x.abs() > 1e-4);
    let glazed = |p: Vec3| if p.y < 0.90 { 1.0 } else { cabin(p) + 0.004 };
    let cowl = |p: Vec3| { let q = r(p); if q.z < 0.8 || q.x > 1.75 { 1.0 } else { (q.y - 0.752).max(1.05 - q.x) } };
    let covers = |p: Vec3| { let q = r(p); if q.x < 0.8 { (q.z - 0.602).max(q.x - 0.598) } else if q.x > 3.8 { (q.z - 0.664).max(4.007 - q.x) } else { 1.0 } };
    let body = skin.drop(arch).drop(glazed).drop(covers);
    let open = body.drop(headlamp).drop(grille).drop(tail_lamp);
    let rest = open.drop(|p| hood(p) - GAP).drop(|p| boot(p) - GAP).drop(|p| front_door(p) - GAP).drop(|p| rear_door(p) - GAP).drop(cowl);
    b.stage = 7;
    let split = |p: Vec3| r(p).x - fore(r(p).z);
    let high = |p: Vec3| 0.300 - r(p).z;
    b.sheet("front wing ~", fold(rest.keep(|p| (split(p) + GAP * 2.0).max(high(p)).max(0.40 - r(p).y)), 0.0018, 0.014), Finish::Paint, 0.7, 3.8, &mild);
    b.sheet("nose panel", fold(rest.keep(|p| (r(p).x - 0.9).max(r(p).y - 0.470)), 0.0015, 0.010).both(), Finish::Paint, 2.5, 0.8, &plastic());
    b.stage = 2;
    // the side in one pressing: sill, rear wing, and up to the roof
    let bodyside = rest.keep(|p| (-split(p) + GAP * 2.0).min(GAP * 2.0 - high(p)).max(0.700 - r(p).y).max(1.0 - r(p).x));
    b.sheet("body side ~", fold(bodyside, 0.0018, 0.012), Finish::Paint, 0.8, 16.5, &mild);
    b.sheet("tail panel", fold(rest.keep(|p| (3.6 - r(p).x).max(r(p).y - 0.698)), 0.0015, 0.010).both(), Finish::Paint, 0.8, 5.5, &mild);
    b.stage = 6;
    let doors = body.drop(|p| 1.0 - p.y);
    b.sheet("front door ~", fold(doors.keep(|p| front_door(p) + GAP), 0.0018, 0.020), Finish::Paint, 0.8, 12.5, &mild);
    b.sheet("rear door ~", fold(doors.keep(|p| rear_door(p) + GAP), 0.0018, 0.020), Finish::Paint, 0.8, 11.0, &mild);
    b.stage = 9;
    let lid = open.keep(|p| hood(p) + GAP);
    b.sheet("hood", fold(lid.clone(), 0.0018, 0.013).both(), Finish::Paint, 0.7, 9.5, &mild);
    let ribs = |p: Vec3| {
        let (q, i) = (r(p), hood(p));
        let brace = ((q.y - 0.50 * ((q.x - 0.70) / 0.45).abs()).abs() - 0.040).min((q.x - 0.70).abs() - 0.045);
        (-(i + 0.075)).min(brace).max(i + 0.012)
    };
    b.sheet("hood frame", lid.offset(-0.016).keep(ribs).hem(0.004, 0.006, |p| p.x.abs() > 1e-4).both(), Finish::Under, 0.7, 6.5, &mild);
    b.stage = 8;
    // sunk where the plate goes, under the bright bar
    let sunk = |p: Vec3| { let q = r(p); p + Vec3::Z * if q.x > 4.6 { 0.024 * ease(0.006, -0.024, flat(Vec2::new(q.y, q.z), &[[-0.6, 0.706], [0.262, 0.706], [0.385, 0.868], [-0.6, 0.868]], 0.006)) } else { 0.0 } };
    let lid = open.keep(|p| boot(p) + GAP).map(sunk);
    b.sheet("boot lid", fold(lid.clone(), 0.0018, 0.013).both(), Finish::Paint, 0.7, 6.5, &mild);
    b.sheet("boot lid frame", lid.offset(-0.016).keep(|p| (-(boot(p) + 0.070)).max(boot(p) + 0.012)).hem(0.004, 0.006, |p| p.x.abs() > 1e-4).both(), Finish::Under, 0.7, 5.0, &mild);
    b.stage = 5;
    let vents = body.keep(cowl).drop(|p| hood(p) - GAP * 1.4);
    let slots = |p: Vec3| { let q = r(p); (((q.y * 62.0).fract() - 0.5).abs() - 0.22).max((q.y - 0.55).max(0.10 - q.y)).max((q.x - (1.235 + 0.10 * (q.y / 0.7).powi(3))).abs() - 0.014) * 0.02 };
    b.sheet("cowl louvre", vents.offset(-0.004).drop(slots).both(), Finish::Black, 2.5, 1.0, &plastic());

    // lamps: a clear cover, a bright bowl a hand deep, and the turn lamp at the corner
    b.stage = 9;
    let cover = body.keep(|p| headlamp(p) + 0.0015);
    let turn = soft(&[[0.880, 0.648], [1.020, 0.645], [1.120, 0.690], [1.165, 0.770], [1.080, 0.788], [0.960, 0.745], [0.870, 0.690]]);
    let amber = |p: Vec3| polygon(Vec2::new(round(r(p)), r(p).z), &turn, 0.003);
    b.sheet("headlamp ~", cover.drop(amber).hem(0.0015, 0.012, |_| true), Finish::LampGlass, 3.0, 1.3, &plastic());
    b.rides("turn lamp ~", cover.keep(|p| amber(p) + 0.001).hem(0.0015, 0.010, |_| true), Finish::AmberLens, 0.3, "headlamp ~");
    let deep = |d: f32| move |p: Vec3| { let k = (headlamp(p) / -0.022).clamp(0.0, 1.0).sqrt(); let t = ease(0.80, 1.10, round(r(p))); p + Vec3::new(-0.35, -0.08, -0.93).lerp(Vec3::new(-0.86, -0.08, -0.50), t) * (0.006 + d * (1.0 - 0.6 * t) * k) };
    let bowl = cover.clone().map(deep(0.062));
    b.rides("headlamp shell ~", bowl.clone(), Finish::Silver, 0.7, "headlamp ~");
    let mut cups = Mesh::default();
    for (y, z, q) in [(0.520f32, 0.688f32, 0.050f32), (0.655, 0.702, 0.062)] {
        let m = c(nose_back(y) + 0.150, y, z);
        cups.add(&turned(m, Vec3::Z, &[[-0.022, 0.006], [-0.018, 0.020], [-0.004, q * 0.75], [0.022, q], [0.024, q + 0.002], [0.020, q + 0.003]], 40));
        cups.add(&blob(Vec3::new(0.007, 0.007, 0.014)).moved(m + Vec3::Z * 0.004));
    }
    b.rides("headlamp cups ~", cups, Finish::Chrome, 0.5, "headlamp ~");
    // grille: bright frame, thin level bars, dark behind
    let hole: Vec<Vec3> = {
        let g = body.keep(grille).both();
        let l = g.loops().into_iter().max_by_key(|l| l.0.len()).map(|l| l.0.iter().map(|&i| g.points[i as usize]).collect::<Vec<_>>()).unwrap_or_default();
        resample(&l, 300)
    };
    let shape = [[-0.007, -0.010], [0.006, -0.010], [0.010, -0.004], [0.010, 0.005], [0.004, 0.010], [-0.007, 0.010]].map(Vec2::from);
    // the nose's own line, a little way in
    let nose = |y: f32, z: f32, deep: f32| {
        let l = Curve::new(&LINES[..8].iter().map(|l| [l[0], l[1]]).collect::<Vec<_>>());
        let (mut a, mut e) = (0.0, l.len());
        for _ in 0..30 { let m = (a + e) * 0.5; if l.at(m)[1] < z { a = m } else { e = m } }
        c(l.at(a)[0] + nose_back(y) + deep, y, z)
    };
    let mut bars = Mesh::default();
    for i in 0..31 {
        let y = 0.0262 * (i as f32 - 15.0);
        let low = 0.624 + 0.075 * ((y.abs() - 0.285) / 0.10).max(0.0).powf(1.4);
        let l: Vec<Vec3> = (0..=12).map(|k| nose(y, low + (0.752 - 0.02 * y * y / 0.16 - low) * k as f32 / 12.0, 0.010)).collect();
        bars.add(&Mesh::sweep(&l, &[[-0.0030, -0.014], [0.0030, -0.014], [0.0048, 0.004], [0.0030, 0.009], [-0.0030, 0.009], [-0.0048, 0.004]].map(Vec2::from), true, false, |_| Vec3::Z, |_| 1.0));
    }
    b.caged("grille", Mesh::sweep(&hole, &shape.map(|p| p * 1.15), true, true, |_| Vec3::Z, |_| 1.0), Mesh::grid(6, 40, |s, t| nose(-0.395 + 0.79 * t, 0.622 + 0.130 * s, 0.006)), Finish::Chrome, 2.5, 1.0, &plastic());
    b.rides("grille bars", bars, Finish::Steel, 0.5, "grille");
    b.rides("grille backing", Mesh::grid(10, 40, |s, t| nose(-0.415 + 0.83 * t, 0.612 + 0.148 * s, 0.045)), Finish::Black, 0.3, "grille");
    // tail lamps
    b.stage = 9;
    let cover = body.keep(|p| tail_lamp(p) + 0.0015);
    let on_lid = |p: Vec3| boot(p) + GAP;
    let patch = soft(&[[0.945, 0.700], [1.085, 0.700], [1.095, 0.750], [1.050, 0.830], [0.985, 0.890], [0.945, 0.880]]);
    let corner = |p: Vec3| { let q = r(p); polygon(Vec2::new(q.y + 0.9 * (4.79 - q.x), q.z), &patch, 0.003) };
    b.sheet("tail lamp ~", cover.drop(|p| boot(p) - GAP).drop(corner).hem(0.0015, 0.012, |_| true), Finish::RedLens, 3.0, 1.2, &plastic());
    b.rides("reversing lamp ~", cover.keep(on_lid).hem(0.0015, 0.010, |_| true), Finish::LampGlass, 0.2, "boot lid");
    b.rides("rear turn lamp ~", cover.keep(|p| corner(p) + 0.001).hem(0.0015, 0.008, |_| true), Finish::AmberLens, 0.2, "tail lamp ~");
    b.rides("reversing lamp shell ~", cover.keep(on_lid).map(|p| p + Vec3::Z * 0.022), Finish::Silver, 0.2, "boot lid");
    b.rides("tail lamp shell ~", cover.drop(|p| boot(p) - GAP).map(|p| p + Vec3::new(-0.35, 0.0, 0.93) * 0.030), Finish::Silver, 0.4, "tail lamp ~");
    // plate, its recess lip and bright bar
    b.stage = 8;
    let tail = |y: f32, z: f32, out: f32| { let l = Curve::new(&LINES[24..].iter().map(|l| [l[0], l[1]]).collect::<Vec<_>>()); let (mut a, mut e) = (0.0, l.len()); for _ in 0..30 { let m = (a + e) * 0.5; if l.at(m)[1] > z { a = m } else { e = m } } let u = l.at(a)[0]; c(u + sweep_by(u, y) + out, y, z) };
    b.rides("tail plate", Mesh::grid(10, 20, |s, t| tail(-0.152 + 0.304 * t, 0.738 + 0.100 * s, -0.016)).flipped().thick(0.0015), Finish::White, 0.3, "boot lid");
    let bar: Vec<Vec3> = (0..=60).map(|i| tail(-0.392 + 0.784 * i as f32 / 60.0, 0.886, 0.005)).collect();
    b.rides("boot lid bright bar", Mesh::sweep(&bar, &ellipse(0.009, 0.017, 16), true, false, |_| Vec3::Y, bullet), Finish::Chrome, 0.4, "boot lid");
    // fuel door, let into the left rear wing
    b.stage = 2;
    b.rides("fuel door", skin.keep(|p| flat(Vec2::new(r(p).x, r(p).z), &[[3.825, 0.735], [3.955, 0.735], [3.955, 0.855], [3.825, 0.855]], 0.022).max(0.8 - p.x)).offset(0.0010).hem(0.0015, 0.004, |_| true), Finish::Paint, 0.2, "body side left");
    // the level moulding on the doors, with a bright line in it
    for (stage, n, on, a, z) in [(6, "front door", "front door ~", 1.492f32, 2.590f32), (6, "rear door", "rear door ~", 2.604, 3.370), (7, "wing", "front wing ~", 1.338, 1.472)] {
        b.stage = stage;
        let steps = ((z - a) / 0.02).max(3.0) as usize;
        let run = |h: f32, out: f32| (0..=steps).map(|i| side(a + (z - a) * i as f32 / steps as f32, h, out)).collect::<Vec<_>>();
        b.rides(&format!("{n} moulding ~"), Mesh::sweep(&run(0.560, 0.0), &ellipse(0.0075, 0.021, 16), true, false, |_| Vec3::Y, |_| 1.0), Finish::Paint, 0.35, on);
        b.rides(&format!("{n} bright line ~"), Mesh::sweep(&run(0.560, 0.0070), &ellipse(0.0022, 0.0040, 10), true, false, |_| Vec3::Y, |_| 1.0), Finish::Chrome, 0.05, on);
    }
    b.stage = 6;
    for (n, x, z) in [("front door", 2.440f32, 0.800f32), ("rear door", 3.400, 0.812)] {
        let l: Vec<Vec3> = path(&[side(x - 0.100, z, 0.004), side(x - 0.080, z, 0.026), side(x + 0.045, z + 0.002, 0.030), side(x + 0.078, z + 0.002, 0.004)], 0.008);
        b.rides(&format!("{n} handle ~"), Mesh::sweep(&l, &ellipse(0.0065, 0.0145, 16), true, false, |_| Vec3::Y, |_| 1.0), Finish::Paint, 0.3, &format!("{n} ~"));
        b.rides(&format!("{n} handle dish ~"), Mesh::grid(20, 14, |s, t| { let (p, q) = (s * 2.0 - 1.0, t * 2.0 - 1.0); let k = (p * p + q * q).min(1.0); side(x - 0.012 + 0.070 * p, z - 0.002 + 0.028 * q, 0.0012 - 0.0004 * k) }), Finish::Under, 0.05, &format!("{n} ~"));
    }
}

/// Roof, glass and the frames round it.
fn upper(b: &mut Bench) {
    let mild = galvanised();
    let shell = canopy(&CAB);
    let front = |p: Vec3| {
        let q = r(p);
        if q.x > 2.45 { return 1.0; }
        smooth_max(q.y - (flank(q.z) - 0.066), q.z - (1.404 - 0.024 * (q.y / 0.57).powi(2)), 0.030)
    };
    let rear = |p: Vec3| {
        let q = r(p);
        if q.x < 3.20 { return 1.0; }
        smooth_max(q.y - (flank(q.z) - 0.105), q.z - (1.404 - 0.026 * (q.y / 0.545).powi(2)), 0.040)
    };
    let foot = |p: Vec3| 0.943 - p.y;
    b.stage = 2;
    let base = shell.keep(foot).drop(front).drop(rear).drop(window);
    b.sheet("roof", base.hem(0.0025, 0.013, |p| p.x.abs() > 1e-4).both(), Finish::Paint, 0.8, 21.0, &mild);
    let ditch: Vec<Vec3> = (0..=70).map(|i| {
        let (mut x, z) = (2.24 + 1.12 * i as f32 / 70.0, 1.6);
        x = x.max(2.0);
        let (mut a, mut e) = (1.0f32, z);
        let y = 0.585 - 0.012 * ((x - 2.8) / 0.6).powi(2);
        for _ in 0..30 { let m = (a + e) * 0.5; if cabin(c(x, y, m)) < 0.0 { a = m } else { e = m } }
        c(x, y, a + 0.0005)
    }).collect();
    b.rides("roof ditch strip ~", Mesh::sweep(&ditch, &ellipse(0.0065, 0.0028, 12), true, false, |_| Vec3::Y, |_| 1.0), Finish::Black, 0.4, "roof");
    b.stage = 5;
    let (pane, light) = (shell.keep(|p| 0.975 - p.y).keep(front), shell.keep(|p| 1.000 - p.y).keep(rear));
    b.sheet("windscreen", pane.clone().offset(-0.003).both(), Finish::Glass, 5.0, 15.0, &laminated());
    b.sheet("rear window", light.clone().offset(-0.003).both(), Finish::Pane, 3.5, 10.0, &toughened());
    let edge = |m: &Mesh, n: usize| {
        let l = m.loops().into_iter().max_by_key(|l| l.0.len()).map(|l| l.0.iter().map(|&i| m.points[i as usize]).collect::<Vec<_>>()).unwrap_or_default();
        resample(&l, n)
    };
    for (n, g) in [("windscreen seal", &pane), ("rear window seal", &light)] {
        b.rides(n, Mesh::sweep(&edge(&g.both(), 420), &ellipse(0.0075, 0.0035, 12), true, true, |_| Vec3::Y, |_| 1.0), Finish::Rubber, 0.8, "roof");
    }
    // side glass, each door's in its own frame, and black over the post between them
    b.stage = 6;
    let line = metal(2.2e8, 3.6e8, 0.6);
    for (n, a, z, kg) in [("front door", 0.0f32, 2.545f32, 3.8f32), ("rear door", 2.640, 9.0, 2.9), ("quarter", 3.0, 9.0, 0.7)] {
        // the little pane behind the rear door stays with the body
        let bar = |p: Vec3| match n { "rear door" => r(p).x - (post_line(p.y) - 0.014), "quarter" => post_line(p.y) + 0.030 - r(p).x, _ => -1.0 };
        let glass = shell.keep(|p| (window(p) + 0.010).max(a - r(p).x).max(r(p).x - z).max(0.925 - p.y).max(bar(p)));
        b.stage = if n == "quarter" { 5 } else { 6 };
        b.sheet(&format!("{n} glass ~"), glass.clone().offset(-0.007), Finish::Pane, 3.5, kg, &toughened());
        let rim = edge(&glass, 320);
        let frame = Mesh::sweep(&rim, &ellipse(0.0105, 0.0070, 12), true, true, |_| Vec3::X, |_| 1.0);
        if n == "quarter" {
            b.rides("quarter glass frame ~", frame, Finish::Black, 0.3, "quarter glass ~");
            b.weld("quarter glass ~", "body side ~", 0.06, 0.05, 1.6);
            b.weld("quarter glass ~", "roof", 0.05, 0.05, 1.6);
            continue;
        }
        b.caged(&format!("{n} window frame ~"), frame, Mesh::sweep(&edge(&glass, 60), &[Vec2::new(-0.012, -0.012), Vec2::new(0.012, -0.012), Vec2::new(0.012, 0.012), Vec2::new(-0.012, 0.012)], true, true, |_| Vec3::X, |_| 1.0), Finish::Black, 1.0, 3.2, &line);
        b.weld(&format!("{n} glass ~"), &format!("{n} window frame ~"), 0.03, 0.06, 1.6);
        b.weld(&format!("{n} window frame ~"), &format!("{n} ~"), 0.045, 0.05, 5.0);
        if a > 0.0 {
            let upright = shell.keep(|p| (window(p) + 0.002).max(0.950 - p.y).max((r(p).x - post_line(p.y) - 0.008).abs() - 0.021));
            b.rides("rear door upright ~", upright.offset(-0.001).hem(0.0015, 0.010, |_| true), Finish::Black, 0.3, "rear door window frame ~");
        }
        // bright along the belt
        let on = |x: f32| c(x, flank(0.957) + 0.012, 0.957);
        let (p, q) = if a > 0.0 { (mid(0.95) + 0.006, 3.525) } else { (1.610, mid(0.95) - 0.006) };
        let l: Vec<Vec3> = (0..=50).map(|i| on(p + (q - p) * i as f32 / 50.0)).collect();
        b.rides(&format!("{n} belt strip ~"), Mesh::sweep(&l, &ellipse(0.0090, 0.0055, 12), true, false, |_| Vec3::Y, |_| 1.0), Finish::Chrome, 0.25, &format!("{n} ~"));
        let post = shell.keep(|p| (window(p) + 0.004).max(0.950 - p.y).max(if a > 0.0 { (mid(p.y) + 0.0025 - r(p).x).max(r(p).x - 2.648) } else { (r(p).x - mid(p.y) + 0.0025).max(2.538 - r(p).x) }));
        b.rides(&format!("{n} post cover ~"), post.offset(-0.001).hem(0.0015, 0.012, |_| true), Finish::Black, 0.3, &format!("{n} window frame ~"));
    }
    let l: Vec<Vec3> = edge(&shell.keep(|p| (window(p) - 0.006).max(0.950 - p.y)), 400).into_iter().filter(|p| p.y > 0.965).collect();
    let first = l.windows(2).position(|w| (w[1] - w[0]).length() > 0.1).map_or(0, |i| i + 1);
    let l: Vec<Vec3> = l[first..].iter().chain(&l[..first]).copied().collect();
    b.stage = 2;
    b.rides("window bright strip ~", Mesh::sweep(&l, &ellipse(0.0055, 0.0040, 12), true, false, |_| Vec3::X, |_| 1.0), Finish::Chrome, 0.3, "roof");
    b.stage = 6;
    let m = c(1.640, 0.950, 1.040);
    let egg = Mesh::grid(40, 60, |s, t| {
        let (a, e) = (s * PI, t * TAU);
        let k = |v: f32| v.signum() * v.abs().powf(0.62);
        let (w, h) = (k(e.cos()) * a.sin().max(0.0).powf(0.62), k(e.sin()) * a.sin().max(0.0).powf(0.62));
        // rounded ahead, cut flat behind
        m + Vec3::new(0.108 * w, 0.066 * h, 0.075 * a.cos().max(-0.35) - 0.014 * w)
    }).weld(1e-5);
    b.rides("mirror ~", egg.with(&Mesh::sweep(&path(&[c(1.645, 0.875, 1.010), c(1.625, 0.795, 0.985)], 0.01), &ellipse(0.034, 0.020, 18), true, false, |_| Vec3::Y, |_| 1.0)), Finish::Paint, 1.0, "front door ~");
    b.rides("mirror glass ~", Mesh::grid(2, 40, |s, t| { let (y, x) = (t * TAU).sin_cos(); let k = |v: f32| v.signum() * v.abs().powf(0.62); m + Vec3::new(0.094 * k(x) * s, 0.054 * k(y) * s, -0.0285) }), Finish::Mirror, 0.2, "front door ~");
}

/// Bumper covers and the beams behind them.
fn ends(b: &mut Bench) {
    let bar = strong();
    let skin = plastic();
    // each cover follows the skin's own plan just where the two meet
    let nose = |x_to: f32| {
        let mut v: Vec<[f32; 2]> = (0..=13).map(|i| { let y = 0.69 * i as f32 / 13.0; [0.030 + sweep_by(0.030, y) - AXLE, y] }).collect();
        for i in 1..=12 {
            let x = 0.255 + (x_to - 0.255) * i as f32 / 12.0;
            v.push([x - AXLE, side(x, 0.590, 0.0).x]);
        }
        v
    };
    b.stage = 10;
    let gap = soft(&[[-0.6, 0.306], [0.370, 0.310], [0.440, 0.330], [0.448, 0.372], [0.400, 0.392], [-0.6, 0.402]]);
    let mouth = |p: Vec3| polygon(Vec2::new(r(p).y, r(p).z), &gap, 0.003).max(r(p).x - 0.35);
    let glass = soft(&[[0.488, 0.318], [0.560, 0.316], [0.660, 0.334], [0.690, 0.372], [0.660, 0.396], [0.500, 0.390], [0.478, 0.370]]);
    let fog = |p: Vec3| { let q = r(p); if q.x > 0.4 { 1.0 } else { polygon(Vec2::new(q.y, q.z), &glass, 0.003) } };
    // proud across the nose, level with the wing by the time it meets the wheel
    let near = |p: Vec3| { let q = r(p); let k = ease(0.250, 0.520, q.x); if k > 0.0 { Vec3::new(p.x + (side(q.x, q.z.clamp(0.30, 0.590), 0.002).x - 1.6 * ease(0.59, 0.42, q.x) * (0.420 - q.z).max(0.0).powf(1.5) - p.x) * k, p.y, p.z) } else { p } };
    let lip = [[0.000, 0.5985], [0.014, 0.5960], [0.031, 0.5850], [0.044, 0.5680], [0.050, 0.5470], [0.0465, 0.5340], [0.0430, 0.5000], [0.0370, 0.4400], [0.0280, 0.3900], [0.0150, 0.3400], [-0.0040, 0.2950], [-0.0250, 0.2600], [-0.0500, 0.2360], [-0.0750, 0.2210], [-0.1000, 0.2160]];
    let cover = blade(&nose(0.60), &lip, 1.0).map(near).drop(|p| opening(r(p)));
    b.sheet("front bumper cover", cover.drop(mouth).drop(fog).both().hem(0.003, 0.014, |_| true), Finish::Paint, 3.0, 4.6, &skin);
    b.rides("lower grille", (0..4).fold(Mesh::grid(6, 40, |s, t| { let y = -0.46 + 0.92 * t; c(0.085 + nose_back(y), y, 0.300 + 0.120 * s) }), |g, i| {
        let l: Vec<Vec3> = (0..=40).map(|k| { let y = 0.43 * (k as f32 / 20.0 - 1.0); c(0.028 + nose_back(y), y, 0.330 + 0.0185 * i as f32) }).collect();
        g.with(&Mesh::sweep(&l, &ellipse(0.014, 0.0034, 10), true, false, |_| Vec3::Y, |_| 1.0))
    }), Finish::Black, 0.6, "front bumper cover");
    let lens = cover.keep(|p| fog(p) + 0.002).keep(|p| 0.2 - p.x);
    b.rides("fog lamp ~", lens.clone().map(|p| p - Vec3::Z * 0.035), Finish::Silver, 0.3, "front bumper cover");
    b.rides("fog lamp glass ~", lens.offset(-0.004), Finish::LampGlass, 0.2, "front bumper cover");
    // the bright line along the shoulder
    let line: Vec<Vec3> = { let k = blade(&nose(0.60), &[[0.0505, 0.548], [0.0505, 0.546]], 1.0).map(near); let mut l: Vec<Vec3> = (0..130).map(|i| k.points[i * k.points.len() / 131]).filter(|p| r(*p).x < 0.52).collect(); l.dedup_by(|a, b| (*a - *b).length() < 1e-4); l };
    b.rides("front bumper bright line ~", Mesh::sweep(&line, &ellipse(0.0030, 0.0045, 10), true, false, |_| Vec3::Y, |_| 1.0), Finish::Chrome, 0.1, "front bumper cover");
    b.rides("front plate", boxed(c(-0.017, 0.0, 0.475), [0.152, 0.076, 0.0012], 0.001).with(&Mesh::default()), Finish::White, 0.3, "front bumper cover");
    b.rides("front plate holder", boxed(c(-0.011, 0.0, 0.475), [0.160, 0.084, 0.006], 0.003), Finish::Black, 0.2, "front bumper cover");
    b.stage = 8;
    b.sheet("front bumper beam", beam(&[c(0.192, -0.60, 0.430), c(0.122, -0.40, 0.430), c(0.086, 0.0, 0.430), c(0.122, 0.40, 0.430), c(0.192, 0.60, 0.430)], 0.026, 0.056), Finish::Under, 1.6, 7.0, &bar);
    let foam = Matter { density: 60.0, young: 2.0e7, yield_curve: vec![[0.0, 4.0e5], [0.8, 9.0e5]], ..plastic() };
    b.sheet("front bumper foam", beam(&[c(0.124, -0.52, 0.462), c(0.060, -0.35, 0.462), c(0.026, 0.0, 0.462), c(0.060, 0.35, 0.462), c(0.124, 0.52, 0.462)], 0.027, 0.048), Finish::White, 12.0, 0.8, &foam);
    // tail
    let plan = {
        let mut v: Vec<[f32; 2]> = (0..=13).map(|i| { let y = 0.71 * i as f32 / 13.0; [4.786 + sweep_by(4.786, y) - AXLE, y] }).collect();
        for i in 1..=12 {
            let x = 4.612 - (4.612 - 3.992) * i as f32 / 12.0;
            v.push([x - AXLE, side(x, 0.640, 0.0).x]);
        }
        v
    };
    b.stage = 10;
    // it stands proud behind the lid, and dies away along the side
    let step = [[0.000, 0.6610], [0.022, 0.6635], [0.050, 0.6590], [0.071, 0.6460], [0.086, 0.6220], [0.094, 0.5880], [0.096, 0.5560], [0.0910, 0.5420], [0.0850, 0.4900], [0.0740, 0.4350], [0.0560, 0.3850], [0.0300, 0.3430], [0.0000, 0.3130], [-0.0300, 0.2960], [-0.0800, 0.2880]];
    let shy = |p: Vec3| { let q = r(p); let k = ease(4.72, 4.42, q.x); let y = side(q.x.min(4.60), q.z.clamp(0.30, 0.655), 0.003).x - 1.9 * ease(4.03, 4.30, q.x) * (0.420 - q.z).max(0.0).powf(1.5); Vec3::new(if k > 0.0 { p.x + (y - p.x) * k } else { p.x }, p.y, p.z) };
    let cover = blade(&plan, &step, -1.0).map(shy);
    b.sheet("rear bumper cover", cover.clone().drop(|p| opening(r(p))).both().hem(0.003, 0.012, |_| true), Finish::Paint, 3.0, 4.4, &skin);
    let line: Vec<Vec3> = { let k = blade(&plan, &[[0.0965, 0.557], [0.0965, 0.555]], -1.0).map(shy); let mut l: Vec<Vec3> = (0..130).map(|i| k.points[i * k.points.len() / 131]).filter(|p| r(*p).x > 4.45).collect(); l.dedup_by(|a, b| (*a - *b).length() < 1e-4); l };
    b.rides("rear bumper bright line ~", Mesh::sweep(&line, &ellipse(0.0030, 0.0045, 10), true, false, |_| Vec3::Y, |_| 1.0), Finish::Chrome, 0.1, "rear bumper cover");
    b.stage = 8;
    b.sheet("rear bumper beam", beam(&[c(4.700, -0.60, 0.480), c(4.790, 0.0, 0.480), c(4.700, 0.60, 0.480)], 0.024, 0.054), Finish::Under, 1.4, 5.5, &bar);
}

/// The welded shell under the skin.
fn shell(b: &mut Bench) {
    let (mild, hot) = (metal(1.9e8, 3.2e8, 0.70), strong());
    b.stage = 0;
    let mut put = |n: &str, k: &[[f32; 3]], w: f32, h: f32, mm: f32, kg: f32| {
        let l: Vec<Vec3> = k.iter().map(|p| c(p[0], p[1], p[2])).collect();
        b.sheet(n, beam(&l, w, h), Finish::Under, mm, kg, &hot);
    };
    put("front rail ~", &[[0.160, 0.515, 0.408], [0.700, 0.515, 0.408], [1.120, 0.512, 0.404]], 0.045, 0.078, 2.4, 12.0);
    // where the rail dives under the floor it is doubled, or it would fold there first
    put("rail foot ~", &[[1.020, 0.513, 0.406], [1.120, 0.512, 0.396], [1.290, 0.500, 0.330], [1.480, 0.480, 0.236], [1.900, 0.450, 0.208]], 0.050, 0.083, 3.2, 13.5);
    put("sill ~", &[[1.410, 0.838, 0.252], [2.300, 0.838, 0.248], [3.270, 0.838, 0.256]], 0.036, 0.064, 1.5, 16.0);
    put("rear rail ~", &[[2.850, 0.560, 0.250], [3.080, 0.560, 0.330], [3.300, 0.550, 0.440], [3.800, 0.530, 0.450], [4.720, 0.520, 0.440]], 0.038, 0.050, 1.6, 12.0);
    put("rear crossmember", &[[3.290, -0.56, 0.392], [3.290, 0.0, 0.385], [3.290, 0.56, 0.392]], 0.034, 0.030, 1.4, 5.0);
    let hump = |x: f32, y: f32| (0.165 - 0.075 * ease(1.6, 2.8, x)) * ease(0.180, 0.105, y.abs());
    let bead = |v: f32| 0.004 * ((v * 30.0).sin() * 3.0).clamp(-1.0, 1.0);
    b.sheet("front floor", Mesh::grid(60, 80, |s, t| {
        let (x, y) = (1.300 + 1.230 * s, -0.800 + 1.60 * t);
        c(x, y, 0.212 + hump(x, y) + 0.150 * ease(1.530, 1.300, x) + bead(y) * ease(0.21, 0.25, y.abs()) * ease(0.78, 0.74, y.abs()) * ease(0.15, 0.25, s) * ease(1.0, 0.95, s))
    }), Finish::Under, 0.8, 22.0, &mild);
    b.sheet("rear floor", Mesh::grid(44, 80, |s, t| {
        let (x, y) = (2.520 + 0.800 * s, -0.800 + 1.60 * t);
        c(x, y, 0.212 + (hump(x, y)) * ease(3.1, 2.95, x) + 0.155 * ease(2.880, 3.040, x) + bead(y) * ease(0.21, 0.25, y.abs()) * ease(0.78, 0.74, y.abs()) * ease(0.05, 0.15, s) * ease(0.45, 0.35, s))
    }), Finish::Under, 0.8, 15.0, &mild);
    b.sheet("boot floor", Mesh::grid(66, 66, |s, t| {
        let (x, y) = (3.300 + 1.430 * s, -0.640 + 1.28 * t);
        let well = 0.170 * ease(0.335, 0.300, Vec2::new(x - 4.270, y).length());
        c(x, y, 0.400 + 0.085 * ease(3.36, 3.50, x) * ease(3.95, 3.80, x) - well + bead(y) * ease(0.36, 0.42, y.abs()) * ease(0.62, 0.56, y.abs()) * ease(0.02, 0.1, s) * ease(1.0, 0.94, s))
    }), Finish::Under, 0.8, 15.0, &mild);
    for (i, x) in [1.900f32, 2.350].into_iter().enumerate() {
        b.sheet(&format!("floor crossmember {}", i + 1), Mesh::grid(60, 6, |s, t| {
            let y = -0.79 + 1.58 * s;
            c(x + 0.05 * (t * 2.0 - 1.0), y, 0.214 + hump(x, y) + 0.055 * ease(0.0, 0.2, t) * ease(1.0, 0.8, t))
        }), Finish::Under, 1.2, 4.5, &hot);
    }
    b.stage = 1;
    let wall = |x0: f32, x1: f32, lo: f32, hi: f32, y0: f32, y1: f32| Mesh::grid(((hi - lo) / 0.018) as usize, 70, move |s, t| {
        let e = ease(0.0, 0.08, s) * ease(1.0, 0.92, s);
        c(x0 + (x1 - x0) * s + 0.006 * ((s * (hi - lo) * 55.0).sin() * 3.0).clamp(-1.0, 1.0) * e, (y0 + (y1 - y0) * s) * (t * 2.0 - 1.0), lo + (hi - lo) * s)
    });
    b.sheet("bulkhead", wall(1.292, 1.265, 0.358, 0.945, 0.790, 0.755), Finish::Under, 1.3, 16.0, &mild);
    b.sheet("bulkhead crossmember", beam(&[c(1.330, -0.76, 0.352), c(1.330, 0.0, 0.372), c(1.330, 0.76, 0.352)], 0.030, 0.040), Finish::Under, 1.4, 5.5, &hot);
    b.sheet("scuttle box", beam(&[c(1.420, -0.745, 0.905), c(1.350, -0.45, 0.950), c(1.325, 0.0, 0.962), c(1.350, 0.45, 0.950), c(1.420, 0.745, 0.905)], 0.055, 0.034), Finish::Under, 1.0, 8.5, &mild);
    b.sheet("rear seat wall", wall(3.420, 3.800, 0.415, 0.965, 0.660, 0.640), Finish::Under, 0.8, 7.0, &mild);
    b.sheet("parcel shelf", Mesh::grid(18, 60, |s, t| c(3.795 + 0.315 * s, (-0.690 + 1.38 * t) * (1.0 - 0.04 * s), 0.968 + 0.026 * s)), Finish::Lining, 0.8, 5.5, &mild);
    b.sheet("tail wall", Mesh::grid(18, 70, |s, t| { let y = -0.64 + 1.28 * t; c(4.735 + sweep_by(4.735, y), y, 0.385 + 0.305 * s) }), Finish::Under, 0.9, 6.0, &mild);
    // towers the front legs push up into, with the aprons either side
    b.sheet("apron ~", Mesh::grid(66, 34, |s, t| {
        let x = 0.420 + 0.850 * s;
        let near = ease(0.215, 0.120, (x - 0.960).abs());
        let (y, z) = if t < 0.62 { let k = t / 0.62; (0.560 + 0.045 * k - 0.065 * near * ease(0.2, 0.7, k), 0.440 + 0.342 * k) } else { let k = (t - 0.62) / 0.38; (0.605 - 0.065 * near + (0.135 + 0.065 * near) * k, 0.782 + 0.030 * near * (1.0 - k) + 0.016 * k) };
        c(x, y, z + 0.030 * ease(0.42, 1.2, x) * t)
    }), Finish::Under, 1.4, 9.5, &hot);
    b.sheet("upper rail ~", beam(&[c(0.485, 0.680, 0.730), c(0.720, 0.735, 0.795), c(1.050, 0.757, 0.832), c(1.440, 0.775, 0.850)], 0.028, 0.030), Finish::Under, 1.5, 4.5, &hot);
    let frame = Mesh::grid(26, 80, |s, t| c(0.425, -0.72 + 1.44 * t, 0.300 + 0.445 * s)).drop(|p| { let q = r(p); (q.y - 0.405).max((q.z - 0.525).abs() - 0.170) });
    b.sheet("radiator support", frame.hem(0.004, 0.028, |p| p.x.abs() < 0.71), Finish::Under, 1.1, 8.0, &mild);
    // posts and rails of the cabin
    let post = |k: &[[f32; 3]], w: f32, d: f32| {
        let l: Vec<Vec3> = k.iter().map(|p| c(p[0], p[1], p[2])).map(|p| if p.y > 0.95 { inside_by(cabin, p, 0.010 + w.hypot(d)) } else { p }).collect();
        Mesh::sweep(&path(&l, 0.025), &[[-w, -d], [w, -d], [w, d], [-w, d]].map(Vec2::from), true, false, |_| Vec3::Z, |_| 1.0)
    };
    b.sheet("hinge post ~", post(&[[1.440, 0.840, 0.260], [1.440, 0.848, 0.560], [1.430, 0.800, 0.890]], 0.034, 0.045), Finish::Under, 1.6, 7.5, &hot);
    b.sheet("centre post ~", post(&[[2.590, 0.842, 0.260], [2.590, 0.848, 0.560], [2.590, 0.795, 0.880], [2.590, 0.735, 1.080], [2.590, 0.630, 1.370]], 0.024, 0.042), Finish::Under, 1.7, 8.0, &hot);
    b.sheet("rear post ~", post(&[[3.330, 0.820, 0.300], [3.480, 0.800, 0.700], [3.850, 0.755, 0.920], [3.790, 0.700, 1.090], [3.590, 0.640, 1.260], [3.400, 0.600, 1.350]], 0.024, 0.042), Finish::Under, 1.0, 7.0, &hot);
    b.sheet("screen pillar ~", post(&[[1.435, 0.785, 0.880], [1.600, 0.755, 0.975], [1.860, 0.700, 1.120], [2.120, 0.625, 1.290], [2.250, 0.595, 1.360]], 0.018, 0.024), Finish::Under, 1.5, 4.0, &hot);
    b.sheet("roof rail ~", post(&[[2.230, 0.600, 1.360], [2.700, 0.600, 1.395], [3.400, 0.590, 1.350]], 0.022, 0.018), Finish::Under, 1.3, 4.0, &hot);
    let bow = |x: f32, w: f32| Mesh::grid(8, 50, move |s, t| {
        let y = -0.585 + 1.17 * t;
        let p = inside_by(cabin, c(x + w * (s * 2.0 - 1.0), y, 1.44), 0.010 + 0.018 * (s * PI).sin());
        Vec3::new(y, p.y, p.z)
    });
    b.sheet("screen header", bow(2.210, 0.045), Finish::Under, 1.0, 2.2, &mild);
    b.sheet("roof bow", bow(2.800, 0.030), Finish::Under, 0.8, 1.5, &hot);
    b.sheet("rear header", bow(3.350, 0.045), Finish::Under, 1.0, 2.0, &mild);
    b.sheet("rear wheelhouse ~", Mesh::grid(48, 26, |s, t| {
        let w = PI * s;
        let (k, n) = (w.cos(), w.sin().max(0.0));
        let (x, z) = (3.675 - 0.395 * k, 0.300 + 0.415 * n.powf(0.85));
        let y = side(x, z.clamp(0.30, 0.8), 0.0).x - 0.016;
        if t < 0.65 { c(x, y + (0.620 - y) * t / 0.65, z) } else { c(3.675 + (x - 3.675) * (1.0 - 0.6 * (t - 0.65)), 0.618, z - (z - 0.300) * 0.8 * (t - 0.65)) }
    }), Finish::Under, 0.9, 6.0, &mild);
    b.stage = 7;
    b.sheet("wheel arch liner ~", Mesh::grid(48, 18, |s, t| {
        let w = PI * (s * 1.10 - 0.05);
        let (x, z) = (0.955 - 0.385 * w.cos(), 0.319 + 0.392 * w.sin().max(-0.12));
        let y = side(x, z.clamp(0.29, 0.8), 0.0).x - 0.014;
        c(x, y + (0.640 - y) * t, z)
    }), Finish::Black, 1.5, 1.2, &plastic());
    b.stage = 3;
    b.sheet("engine cradle", beam(&[c(1.180, -0.390, 0.225), c(0.720, -0.400, 0.238), c(0.600, -0.330, 0.244), c(0.600, 0.330, 0.244), c(0.720, 0.400, 0.238), c(1.180, 0.390, 0.225)], 0.032, 0.026).with(&beam(&[c(1.170, -0.400, 0.225), c(1.170, 0.0, 0.218), c(1.170, 0.400, 0.225)], 0.048, 0.028)).weld(1e-5), Finish::Black, 2.3, 24.0, &hot);
    b.sheet("rear cradle", beam(&[c(3.780, -0.500, 0.330), c(3.780, 0.0, 0.310), c(3.780, 0.500, 0.330)], 0.045, 0.026), Finish::Black, 2.0, 11.0, &hot);
}

/// Everything that turns, burns or steers.
fn works(b: &mut Bench) {
    b.stage = 4;
    // the engine lies across the car, its gearbox to the left
    let mut e = Bench::default();
    vee_eight(&mut e, Vec3::ZERO);
    for mut p in e.parts {
        if p.name == "fan" {
            continue;
        }
        p.stage = b.stage;
        p.mass *= 0.56;
        p.mesh = p.mesh.map(|q| {
            let d = (q - at(0.03, 0.0, 0.44)) * Vec3::new(0.80, 0.84, 0.74);
            c(0.800, 0.0, 0.460) + Quat::from_rotation_y(-PI * 0.5) * d - Vec3::X * 0.150
        });
        p.finish = match (p.name.as_str(), p.finish) {
            ("air cleaner", _) => Finish::Black,
            (n, Finish::Paint) if n.starts_with("rocker") => Finish::Black,
            (n, Finish::Iron) if !n.contains("exhaust") => Finish::Alloy,
            (_, f) => f,
        };
        b.parts.push(p);
    }
    b.lump("gearbox", boxed(c(0.830, 0.270, 0.395), [0.170, 0.125, 0.165], 0.045).with(&turned(c(0.815, 0.090, 0.430), Vec3::X, &[[0.0, 0.0], [0.0, 0.180], [0.06, 0.180], [0.11, 0.155], [0.12, 0.0]], 44)).with(&blob(Vec3::new(0.130, 0.120, 0.125)).moved(c(0.960, 0.130, 0.335))), Finish::Alloy, 98.0, "engine");
    b.inner("drive shaft ~", rod(c(0.955, 0.200, 0.330), c(0.950, 0.660, 0.314), 0.013).with(&turned(c(0.955, 0.190, 0.330), Vec3::X, &[[0.0, 0.048], [0.06, 0.048], [0.08, 0.030], [0.13, 0.018], [0.13, 0.0]], 28)).with(&turned(c(0.950, 0.660, 0.314), -Vec3::X, &[[0.0, 0.045], [0.05, 0.045], [0.07, 0.032], [0.13, 0.018], [0.13, 0.0]], 28)), Finish::Black, 7.0, "engine");
    let mut fins = boxed(c(0.455, 0.0, 0.530), [0.345, 0.195, 0.012], 0.004);
    for i in 0..62 {
        fins.add(&boxed(c(0.455, 0.0, 0.340 + 0.0062 * i as f32), [0.342, 0.0005, 0.017], 0.0002));
    }
    for s in [1.0f32, -1.0] {
        fins.add(&boxed(c(0.455, 0.365 * s, 0.530), [0.024, 0.205, 0.022], 0.010));
    }
    b.caged("radiator", fins, boxed(c(0.455, 0.0, 0.530), [0.385, 0.200, 0.015], 0.012), Finish::Black, 1.0, 13.0, &metal(1.0e8, 2.0e8, 0.4));
    let mut fans = Mesh::default();
    for s in [1.0f32, -1.0] {
        let m = c(0.492, 0.180 * s, 0.530);
        fans.add(&turned(m, -Vec3::Z, &[[0.0, 0.165], [0.035, 0.165], [0.035, 0.156], [0.004, 0.156]], 48)).add(&turned(m - Vec3::Z * 0.004, -Vec3::Z, &[[0.0, 0.0], [0.0, 0.050], [0.035, 0.045], [0.050, 0.0]], 28));
        for i in 0..7 {
            fans.add(&Mesh::grid(8, 5, |a, t| Vec3::new((t - 0.5) * 0.055, 0.045 + 0.108 * a, (t - 0.5) * 0.022)).thick(0.002).turned(Quat::from_rotation_z(i as f32 * TAU / 7.0)).moved(m - Vec3::Z * 0.020));
        }
    }
    b.rides("cooling fans", fans, Finish::Black, 5.0, "radiator");
    b.rides("radiator hoses", Mesh::tube(&path(&[c(0.470, 0.35, 0.68), c(0.560, 0.30, 0.70), c(0.660, 0.18, 0.64)], 0.01), 0.018, 14).with(&Mesh::tube(&path(&[c(0.470, -0.35, 0.37), c(0.560, -0.28, 0.36), c(0.670, -0.18, 0.40)], 0.01), 0.018, 14)), Finish::Rubber, 1.5, "radiator");
    b.lump("battery", boxed(c(0.600, 0.480, 0.695), [0.085, 0.095, 0.120], 0.007).with(&boxed(c(0.600, 0.480, 0.592), [0.095, 0.008, 0.130], 0.004)), Finish::Black, 17.0, "battery");
    b.lump("air box", boxed(c(0.640, -0.430, 0.700), [0.110, 0.085, 0.120], 0.02).with(&Mesh::tube(&path(&[c(0.70, -0.36, 0.76), c(0.78, -0.22, 0.80), c(0.80, -0.08, 0.79)], 0.01), 0.036, 20)), Finish::Black, 3.0, "air box");
    b.lump("fuse box", boxed(c(0.850, 0.480, 0.800), [0.050, 0.040, 0.110], 0.008), Finish::Black, 1.5, "battery");
    b.lump("washer tank", boxed(c(0.330, -0.640, 0.440), [0.060, 0.110, 0.070], 0.02), Finish::White, 4.0, "washer tank");
    b.lump("brake booster", turned(c(1.262, 0.370, 0.745), Vec3::Z, &[[0.0, 0.0], [0.0, 0.115], [0.04, 0.124], [0.05, 0.124], [0.10, 0.095], [0.115, 0.036], [0.25, 0.032], [0.25, 0.0]], 44).with(&boxed(c(1.080, 0.370, 0.805), [0.035, 0.030, 0.075], 0.010)), Finish::Black, 8.0, "brake booster");
    b.lump("heater box", boxed(c(1.420, -0.08, 0.640), [0.330, 0.135, 0.085], 0.03), Finish::Black, 20.0, "heater box");
    // legs
    b.stage = 3;
    for (axle, x, track, q) in [("front", AXLE, TRACK[0], c(0.965, 0.580, 0.796)), ("rear", REAR, TRACK[1], c(3.690, 0.600, 0.830))] {
        let hub = c(x, track * 0.5 - 0.080, TYRE.hub);
        let lo = hub + Vec3::new(-0.025, -0.115, 0.0);
        let g = format!("{axle} ~ corner");
        let front = axle == "front";
        if front {
            b.lump("lower arm ~", rod(c(x - 0.02, 0.360, 0.225), lo, 0.021).with(&rod(c(x + 0.21, 0.380, 0.225), lo, 0.019)).with(&blob(Vec3::splat(0.026)).moved(lo)), Finish::Black, 5.0, &g);
        } else {
            b.lump("lateral links ~", rod(c(x + 0.10, 0.260, 0.300), lo + Vec3::Z * -0.05, 0.013).with(&rod(c(x + 0.17, 0.260, 0.300), lo + Vec3::Z * -0.11, 0.013)).with(&rod(c(3.120, 0.600, 0.310), lo + Vec3::Y * 0.02, 0.014)), Finish::Black, 5.0, &g);
        }
        b.inner(&format!("{axle} upright ~"), Mesh::tube(&path(&[lo, hub - Vec3::X * 0.020, hub + Vec3::new(-0.055, 0.130, 0.0)], 0.01), 0.027, 16).with(&rod(hub - Vec3::X * 0.05, hub + Vec3::X * 0.070, 0.038)), Finish::Iron, if front { 8.0 } else { 6.0 }, &g);
        let p = hub + Vec3::new(-0.060, 0.060, 0.0);
        b.lump(&format!("{axle} damper ~"), rod(p, p.lerp(q, 0.62), 0.026).with(&rod(p, q, 0.010)), Finish::Black, 4.0, &g);
        b.inner(&format!("{axle} spring ~"), coil(p.lerp(q, 0.42), q, 0.068, 0.0070, 5.0).with(&turned(q - Vec3::Y * 0.012, Vec3::Y, &[[0.0, 0.0], [0.0, 0.078], [0.010, 0.072], [0.020, 0.030], [0.024, 0.0]], 40)), Finish::Black, 4.0, &g);
        let disc = if front { 0.136 } else { 0.145 };
        b.inner(&format!("{axle} brake disc ~"), turned(hub + Vec3::X * 0.004, Vec3::X, &[[0.0, 0.065], [0.0, disc], [0.008, disc], [0.008, disc - 0.01], [0.015, disc - 0.01], [0.015, disc], [0.023, disc], [0.023, 0.080], [0.052, 0.076], [0.052, 0.0]], 80), Finish::Steel, if front { 7.5 } else { 5.5 }, &g);
        b.inner(&format!("{axle} caliper ~"), boxed(hub + Vec3::new(0.014, 0.030, -0.112), [0.042, 0.066, 0.032], 0.012), Finish::Iron, 3.5, &g);
    }
    let hub = c(AXLE, TRACK[0] * 0.5 - 0.080, TYRE.hub);
    let flip = |p: Vec3| Vec3::new(-p.x, p.y, p.z);
    b.lump("steering rack", rod(c(1.185, -0.36, 0.300), c(1.185, 0.36, 0.300), 0.022).with(&rod(c(1.185, 0.36, 0.300), hub + Vec3::new(-0.02, -0.02, -0.130), 0.008)).with(&rod(c(1.185, -0.36, 0.300), flip(hub + Vec3::new(-0.02, -0.02, -0.130)), 0.008)), Finish::Alloy, 9.0, "steering rack");
    b.inner("anti-roll bar", { let l = path(&[c(0.960, 0.600, 0.260), c(1.230, 0.520, 0.262), c(1.250, 0.380, 0.262), c(1.250, 0.0, 0.262)], 0.012); Mesh::tube(&l, 0.012, 12).both() }, Finish::Black, 5.0, "steering rack");
    // exhaust down the middle, silencer across the tail
    b.lump("catalyst", Mesh::sweep(&path(&[c(1.400, 0.0, 0.262), c(1.700, 0.0, 0.252)], 0.02), &ellipse(0.075, 0.050, 32), true, false, |_| Vec3::Y, bullet), Finish::Steel, 9.0, "exhaust");
    b.lump("exhaust pipe", Mesh::tube(&path(&[c(1.080, 0.0, 0.265), c(1.240, 0.0, 0.180), c(1.400, 0.0, 0.250), c(1.700, 0.0, 0.250), c(2.700, 0.0, 0.232), c(3.100, 0.05, 0.255), c(3.550, 0.03, 0.300), c(3.900, -0.30, 0.300), c(4.180, -0.470, 0.310)], 0.015), 0.026, 18), Finish::Steel, 8.0, "exhaust");
    b.lump("silencer", Mesh::sweep(&path(&[c(4.120, -0.500, 0.325), c(4.560, -0.500, 0.338)], 0.02), &ellipse(0.105, 0.068, 36), true, false, |_| Vec3::Y, bullet).with(&Mesh::tube(&path(&[c(4.54, -0.500, 0.325), c(4.64, -0.500, 0.262), c(4.745, -0.500, 0.250)], 0.01), 0.023, 24)), Finish::Steel, 9.0, "exhaust");
    b.lump("fuel tank", boxed(c(3.110, 0.0, 0.295), [0.520, 0.052, 0.165], 0.03).with(&Mesh::tube(&path(&[c(3.25, 0.45, 0.32), c(3.55, 0.60, 0.50), c(3.86, 0.80, 0.78)], 0.015), 0.022, 16)), Finish::Black, 60.0, "fuel tank");
    // wheels
    let tyre = TYRE.mesh();
    let (star, nuts) = flat_spokes(7, [0.0235, 0.0235], [0.058, 0.080], 1.069);
    b.stage = 10;
    for (axle, x, track) in [("front", AXLE, TRACK[0]), ("rear", REAR, TRACK[1])] {
        let (to, g) = (c(x, track * 0.5, TYRE.hub), format!("{axle} ~ corner"));
        b.lump(&format!("{axle} tyre ~"), tyre.clone().moved(to), Finish::Tyre, 10.5, &g);
        b.inner(&format!("{axle} wheel ~"), star.clone().moved(to), Finish::Silver, 8.4, &g);
        b.inner(&format!("{axle} wheel nuts ~"), nuts.clone().moved(to), Finish::Silver, 0.6, &g);
    }
    b.stage = 5;
    b.lump("spare wheel", tyre.with(&star).turned(Quat::from_rotation_z(PI * 0.5)).moved(c(4.270, 0.0, 0.350)).map(|p| Vec3::new(p.x * 0.88, p.y, (p.z - AXLE + 4.270) * 0.88 + AXLE - 4.270)), Finish::Tyre, 17.0, "spare wheel");
}

/// Seats, dash and lining.
fn inside(b: &mut Bench) {
    let mild = metal(1.9e8, 3.2e8, 0.6);
    b.stage = 5;
    // two armchairs: the bench's padding, half as wide, one each side
    let (seat, back) = bench_seat(2.170 - AXLE, 0.500, 0.52, 0.56, 0.262);
    b.lump("front seat cushion ~", seat.moved(Vec3::X * 0.365), Finish::Leather, 12.0, "front seat ~");
    let rest = Mesh::grid(24, 40, |a, t| {
        let (e, w) = (t * TAU, a * PI);
        let k = |v: f32| v.signum() * v.abs().powf(0.6);
        c(2.640 + 0.045 * k(e.cos()) * w.sin().max(0.0).powf(0.5), 0.365 - 0.130 * w.cos(), 1.135 + 0.085 * k(e.sin()) * w.sin().max(0.0).powf(0.5))
    }).with(&rod(c(2.630, 0.310, 1.00), c(2.640, 0.310, 1.10), 0.006)).with(&rod(c(2.630, 0.420, 1.00), c(2.640, 0.420, 1.10), 0.006));
    b.lump("front seat back ~", back.moved(Vec3::X * 0.365).with(&rest), Finish::Leather, 12.0, "front seat ~");
    b.inner("front seat runners ~", boxed(c(2.170, 0.180, 0.300), [0.014, 0.030, 0.22], 0.006).with(&boxed(c(2.170, 0.550, 0.300), [0.014, 0.030, 0.22], 0.006)), Finish::Steel, 3.0, "front seat ~");
    let (seat, back) = bench_seat(3.180 - AXLE, 0.510, 0.52, 0.50, 0.640);
    b.lump("rear seat cushion", seat, Finish::Leather, 12.0, "rear seat");
    let mut rests = Mesh::default();
    for y in [-0.36f32, 0.36] {
        rests.add(&boxed(c(3.690, y, 1.000), [0.130, 0.060, 0.045], 0.040));
    }
    b.lump("rear seat back", back.with(&rests), Finish::Leather, 13.0, "rear seat");
    let hump = |x: f32, y: f32| (0.165 - 0.075 * ease(1.6, 2.8, x)) * ease(0.195, 0.115, y.abs());
    b.rides("front carpet", Mesh::grid(50, 60, |s, t| { let (x, y) = (1.345 + 1.175 * s, -0.78 + 1.56 * t); c(x, y, 0.228 + hump(x, y) + 0.150 * ease(1.545, 1.315, x)) }), Finish::Carpet, 26.0, "front floor");
    b.rides("rear carpet", Mesh::grid(20, 60, |s, t| { let (x, y) = (2.530 + 0.350 * s, -0.78 + 1.56 * t); c(x, y, 0.228 + hump(x, y)) }), Finish::Carpet, 14.0, "rear floor");
    b.stage = 6;
    for (n, a, z) in [("front door", 1.530f32, 2.540f32), ("rear door", 2.650, 3.420)] {
        let casing = Mesh::grid(50, 44, |s, t| {
            let (x, h) = (a + (z - a) * s, 0.350 + 0.585 * t);
            let rest = 0.050 * ease(0.52, 0.58, t) * ease(0.74, 0.68, t) * ease(0.10, 0.2, s) * ease(0.95, 0.85, s);
            c(x, 0.800 - 0.035 * ease(0.7, 1.0, t) - rest, h)
        });
        b.sheet(&format!("{n} casing ~"), casing, Finish::Leather, 2.0, 5.0, &mild);
        b.weld(&format!("{n} casing ~"), &format!("{n} ~"), 0.17, 0.10, 3.0);
        b.sheet(&format!("{n} beam ~"), beam(&[c(a - 0.010, 0.848, 0.520), c((a + z) * 0.5, 0.862, 0.500), c(z + if a > 2.6 { -0.10 } else { 0.012 }, 0.850, 0.480)], 0.012, 0.024), Finish::Under, 2.0, 3.6, &metal(9.0e8, 1.2e9, 0.15));
        b.weld(&format!("{n} beam ~"), &format!("{n} ~"), 0.075, 0.09, 9.0);
        b.weld(&format!("{n} beam ~"), &format!("{n} casing ~"), 0.12, 0.30, 4.0);
    }
    b.stage = 5;
    let dash = Curve::new(&[[1.430, 0.965], [1.540, 0.985], [1.680, 0.982], [1.770, 0.965], [1.795, 0.935], [1.790, 0.900], [1.765, 0.870], [1.755, 0.780], [1.770, 0.740], [1.765, 0.690], [1.700, 0.600], [1.600, 0.560], [1.500, 0.555]]);
    b.sheet("dash", Mesh::grid(54, 110, |s, t| {
        let [x, z] = dash.at(dash.len() * s);
        let y = -0.760 + 1.52 * t;
        let hood = ease(0.215, 0.165, (y - 0.353).abs());
        c(x + 0.050 * (y / 0.76).powi(4) + 0.020 * hood * ease(1.70, 1.78, x), y, z + 0.030 * hood * ease(0.90, 0.95, z) - 0.030 * (y / 0.76).powi(4))
    }), Finish::Carpet, 3.0, 24.0, &plastic());
    let on = |y: f32, z: f32, d: f32| c(1.757 + 0.050 * (y / 0.76f32).powi(4) + d, y, z);
    b.rides("dash veneer", Mesh::grid(8, 90, |s, t| on(-0.70 + 1.40 * t, 0.788 + 0.060 * s, 0.004 + 0.004 * (s * PI).sin())), Finish::Wood, 0.8, "dash");
    b.rides("dash middle", boxed(on(-0.010, 0.690, 0.012), [0.130, 0.085, 0.014], 0.010).with(&boxed(on(0.353, 0.905, 0.016), [0.170, 0.045, 0.006], 0.004)), Finish::Black, 3.0, "dash");
    b.rides("console", Mesh::grid(50, 26, |s, t| {
        let (x, w) = (1.760 + 0.920 * s, t * 2.0 - 1.0);
        c(x, 0.118 * w, 0.455 + 0.120 * ease(0.52, 0.62, s) + 0.010 * (1.0 - w.powi(8)) - 0.17 * ease(0.88, 1.0, w.abs()))
    }), Finish::Carpet, 5.0, "front floor");
    b.rides("gear lever", rod(c(2.050, 0.030, 0.460), c(2.040, 0.030, 0.560), 0.007).with(&blob(Vec3::new(0.022, 0.028, 0.026)).moved(c(2.038, 0.030, 0.575))), Finish::Black, 0.6, "front floor");
    // four spokes and a soft middle
    let axis = Vec3::new(0.0, 0.42, -0.90).normalize();
    let m = c(1.946, 0.353, 0.880);
    let q = Quat::from_rotation_arc(Vec3::X, axis);
    let ring: Vec<Vec3> = (0..110).map(|i| { let a = i as f32 / 110.0 * TAU; m + q * Vec3::new(0.0, 0.188 * a.cos(), 0.188 * a.sin()) }).collect();
    let mut w = Mesh::sweep(&ring, &ellipse(0.0145, 0.0155, 16), true, true, |_| axis, |_| 1.0);
    let up = (Vec3::Y - axis * axis.y).normalize();
    let out = axis.cross(up).normalize();
    for a in [-0.18f32, PI + 0.18, -0.95, PI + 0.95] {
        let d = out * a.cos() + up * a.sin();
        w.add(&Mesh::sweep(&path(&[m - axis * 0.030 + d * 0.05, m - axis * 0.018 + d * 0.120, m + d * 0.182], 0.01), &ellipse(0.017, 0.009, 14), true, false, |_| axis, |_| 1.0));
    }
    let pad = Mesh::grid(30, 50, |a, t| { let (s, k) = (t * TAU).sin_cos(); let f = |v: f32| v.signum() * v.abs().powf(0.6); let e = (1.0 - (1.0 - a).powi(3)).min(1.0); m + axis * (0.012 - 0.050 * a.powi(4)) + out * f(k) * 0.088 * e + up * (f(s) * 0.066 * e - 0.012) });
    b.lump("steering wheel", w.with(&pad), Finish::Black, 3.0, "steering wheel");
    b.lump("steering column", rod(m - axis * 0.05, c(1.500, 0.353, 0.660), 0.030).with(&rod(c(1.500, 0.353, 0.660), c(1.200, 0.330, 0.330), 0.010)), Finish::Black, 7.0, "steering wheel");
    b.rides("pedals", boxed(c(1.500, 0.330, 0.440), [0.055, 0.028, 0.006], 0.004).with(&boxed(c(1.500, 0.205, 0.410), [0.026, 0.060, 0.006], 0.004)).with(&rod(c(1.495, 0.330, 0.440), c(1.350, 0.330, 0.660), 0.008)), Finish::Black, 3.0, "bulkhead");
    b.rides("mirror inside", boxed(c(2.170, 0.0, 1.300), [0.115, 0.030, 0.012], 0.010).with(&rod(c(2.160, 0.0, 1.315), c(2.130, 0.0, 1.375), 0.006)), Finish::Black, 0.4, "roof");
    b.rides("headlining", Mesh::grid(50, 50, |s, t| { let (x, y) = (2.190 + 1.180 * s, -0.55 + 1.10 * t); let p = inside_by(cabin, c(x, y, 1.42), 0.040); Vec3::new(y, p.y, p.z) }), Finish::Lining, 3.0, "roof");
    let mut w = Mesh::default();
    for (y, l) in [(-0.060f32, 0.55f32), (0.500, 0.60)] {
        let on = |y: f32, h: f32| { let p = at(screen(y, h), y, h); p + Vec3::new(0.0, 0.012, 0.007) };
        let a = on(y, 1.000);
        w.add(&rod(a, on(y - 0.30, 1.045), 0.0045)).add(&blob(Vec3::new(0.014, 0.012, 0.014)).moved(a));
        w.add(&Mesh::tube(&(0..=20).map(|i| { let k = i as f32 / 20.0; on(y - 0.02 - l * k, 1.030 + 0.022 * k) }).collect::<Vec<_>>(), 0.0050, 8));
    }
    b.stage = 9;
    b.rides("wipers", w, Finish::Black, 1.4, "cowl louvre");
}

/// How it all holds together.
fn joints(b: &mut Bench) {
    for (x, y, reach, kn) in [
        ("front rail ~", "rail foot ~", 0.03, 16.0), ("rail foot ~", "front floor", 0.10, 11.0), ("rail foot ~", "bulkhead", 0.09, 11.0), ("rail foot ~", "bulkhead crossmember", 0.08, 14.0), ("bulkhead crossmember", "bulkhead", 0.05, 8.0), ("bulkhead crossmember", "front floor", 0.07, 8.0), ("bulkhead crossmember", "hinge post ~", 0.09, 10.0), ("front floor", "bulkhead", 0.05, 8.0),
        ("sill ~", "front floor", 0.07, 9.0), ("sill ~", "rear floor", 0.07, 9.0), ("front floor", "rear floor", 0.03, 7.0), ("floor crossmember 1", "front floor", 0.02, 7.0), ("floor crossmember 2", "front floor", 0.02, 7.0), ("floor crossmember 1", "sill ~", 0.06, 8.0), ("floor crossmember 2", "sill ~", 0.06, 8.0), ("floor crossmember 1", "rail foot ~", 0.08, 10.0),
        ("rear rail ~", "rear floor", 0.09, 9.0), ("rear rail ~", "boot floor", 0.09, 9.0), ("rear crossmember", "rear rail ~", 0.07, 10.0), ("rear crossmember", "rear floor", 0.05, 8.0), ("rear crossmember", "boot floor", 0.05, 8.0), ("boot floor", "rear floor", 0.05, 7.0),
        ("rear seat wall", "boot floor", 0.10, 7.0), ("rear seat wall", "parcel shelf", 0.03, 6.0), ("rear seat wall", "rear wheelhouse ~", 0.10, 6.0), ("tail wall", "boot floor", 0.06, 7.0), ("tail wall", "rear rail ~", 0.06, 10.0), ("tail wall", "tail panel", 0.09, 7.0), ("tail wall", "body side ~", 0.13, 7.0),
        ("scuttle box", "bulkhead", 0.07, 8.0), ("scuttle box", "hinge post ~", 0.07, 10.0), ("hinge post ~", "sill ~", 0.06, 11.0), ("hinge post ~", "bulkhead", 0.17, 9.0), ("hinge post ~", "body side ~", 0.07, 7.0), ("sill ~", "body side ~", 0.05, 7.0),
        ("centre post ~", "sill ~", 0.05, 11.0), ("centre post ~", "roof rail ~", 0.06, 9.0), ("rear post ~", "sill ~", 0.08, 10.0), ("rear post ~", "roof rail ~", 0.07, 9.0), ("rear post ~", "body side ~", 0.09, 7.0), ("rear post ~", "roof", 0.06, 7.0), ("rear post ~", "parcel shelf", 0.10, 7.0), ("rear post ~", "rear wheelhouse ~", 0.12, 7.0),
        ("screen pillar ~", "hinge post ~", 0.07, 10.0), ("screen pillar ~", "scuttle box", 0.10, 8.0), ("screen pillar ~", "roof", 0.05, 7.0), ("screen pillar ~", "roof rail ~", 0.05, 9.0), ("screen pillar ~", "screen header", 0.07, 8.0), ("roof rail ~", "roof", 0.05, 7.0), ("roof rail ~", "screen header", 0.06, 7.0), ("roof rail ~", "roof bow", 0.06, 7.0), ("roof rail ~", "rear header", 0.06, 7.0),
        ("screen header", "roof", 0.04, 6.0), ("rear header", "roof", 0.04, 6.0), ("roof bow", "roof", 0.04, 2.0), ("body side ~", "roof", 0.07, 7.0), ("body side ~", "tail panel", 0.04, 7.0), ("body side ~", "rear wheelhouse ~", 0.05, 7.0), ("tail panel", "parcel shelf", 0.08, 7.0), ("rear wheelhouse ~", "boot floor", 0.10, 7.0), ("rear wheelhouse ~", "rear rail ~", 0.09, 7.0),
        ("apron ~", "front rail ~", 0.09, 9.0), ("apron ~", "upper rail ~", 0.05, 8.0), ("apron ~", "bulkhead", 0.05, 7.0), ("upper rail ~", "hinge post ~", 0.08, 10.0), ("radiator support", "apron ~", 0.05, 7.0), ("radiator support", "upper rail ~", 0.06, 8.0), ("radiator support", "front rail ~", 0.06, 8.0),
        ("hood frame", "hood", 0.03, 3.5), ("boot lid frame", "boot lid", 0.03, 3.5),
    ] {
        b.weld(x, y, reach, 0.045, kn);
    }
    for (x, y, reach) in [("windscreen", "roof", 0.06), ("windscreen", "cowl louvre", 0.06), ("windscreen", "scuttle box", 0.09), ("rear window", "roof", 0.05), ("rear window", "tail panel", 0.06)] {
        b.weld(x, y, reach, 0.05, 2.5);
    }
    for (x, y, reach, pitch, kn) in [
        ("front wing ~", "upper rail ~", 0.09, 0.17, 6.0), ("nose panel", "grille", 0.05, 0.15, 1.0), ("nose panel", "radiator support", 0.40, 0.30, 1.5), ("cowl louvre", "scuttle box", 0.10, 0.18, 1.5),
        ("front bumper cover", "front wing ~", 0.05, 0.08, 0.8), ("front bumper cover", "front bumper foam", 0.07, 0.15, 0.8), ("front bumper cover", "nose panel", 0.04, 0.10, 0.8), ("front bumper cover", "wheel arch liner ~", 0.05, 0.10, 0.5), ("front bumper foam", "front bumper beam", 0.06, 0.12, 0.6),
        ("rear bumper cover", "body side ~", 0.05, 0.08, 0.8), ("rear bumper cover", "tail panel", 0.05, 0.10, 0.8), ("rear bumper cover", "rear bumper beam", 0.13, 0.20, 0.8),
        ("headlamp ~", "front wing ~", 0.03, 0.08, 1.2), ("headlamp ~", "nose panel", 0.04, 0.05, 1.2), ("tail lamp ~", "body side ~", 0.03, 0.08, 1.5), ("wheel arch liner ~", "front wing ~", 0.04, 0.12, 0.6),
    ] {
        b.weld(x, y, reach, pitch, kn);
    }
    b.weld("tail lamp ~", "tail panel", 0.05, 0.10, 1.5);
    b.bolt("headlamp ~", "radiator support", c(0.330, 0.560, 0.720), 1.5);
    b.weld("grille", "radiator support", 0.45, 0.30, 1.0);
    b.bolt("front wing ~", "hinge post ~", c(1.420, 0.870, 0.75), 7.0);
    b.bolt("front wing ~", "hinge post ~", c(1.440, 0.880, 0.36), 7.0);
    b.bolt("front wing ~", "scuttle box", c(1.400, 0.790, 0.920), 6.0);
    for d in [-0.035f32, 0.035] {
        b.bolt("front bumper beam", "front rail ~", c(0.160, 0.515, 0.415 + d), 22.0);
        b.bolt("rear bumper beam", "tail wall", c(4.710, 0.500, 0.475 + d), 18.0);
    }
    // the hood hangs from the scuttle and latches at the nose, so it tents instead of flying back
    for d in [-0.02f32, 0.02] {
        b.bolt("hood frame", "upper rail ~", c(1.190, 0.700 + d, 0.900), 9.0);
    }
    b.bolt_once("hood frame", "radiator support", c(0.260, 0.01, 0.760), 7.0);
    b.bolt("boot lid frame", "parcel shelf", c(4.130, 0.520, 1.000), 7.0);
    b.bolt_once("boot lid frame", "tail wall", c(4.755, 0.0, 0.730), 6.0);
    for z in [0.45, 0.78] {
        b.bolt("front door ~", "hinge post ~", c(1.485, 0.880, z), 18.0);
        b.bolt("rear door ~", "centre post ~", c(2.612, 0.880, z), 18.0);
    }
    b.bolt("front door ~", "centre post ~", c(2.575, 0.880, 0.66), 12.0);
    b.bolt("rear door ~", "rear post ~", c(3.480, 0.860, 0.72), 12.0);
    // engine on its cradle and on both rails
    b.bolt_once("engine block", "engine cradle", c(0.590, -0.12, 0.250), 16.0);
    b.bolt_once("gearbox", "engine cradle", c(1.110, 0.12, 0.250), 18.0);
    b.bolt_once("gearbox", "front rail left", c(0.830, 0.46, 0.460), 20.0);
    b.bolt_once("engine block", "front rail right", c(0.800, -0.46, 0.460), 20.0);
    b.bolt("engine cradle", "front rail ~", c(0.600, 0.450, 0.290), 24.0);
    b.bolt("engine cradle", "rail foot ~", c(1.180, 0.450, 0.290), 26.0);
    b.bolt("lower arm ~", "engine cradle", c(0.930, 0.390, 0.225), 26.0);
    b.bolt("lower arm ~", "engine cradle", c(1.160, 0.390, 0.225), 26.0);
    b.bolt("front damper ~", "apron ~", c(0.965, 0.580, 0.820), 26.0);
    b.bolt("steering rack", "engine cradle", c(1.175, 0.300, 0.265), 14.0);
    b.bolt("rear cradle", "rear rail ~", c(3.780, 0.500, 0.380), 24.0);
    b.bolt("lateral links ~", "rear cradle", c(3.790, 0.280, 0.310), 20.0);
    b.bolt("lateral links ~", "rear rail ~", c(3.150, 0.590, 0.320), 18.0);
    b.bolt("rear damper ~", "rear wheelhouse ~", c(3.690, 0.620, 0.740), 24.0);
    b.bolt("radiator", "radiator support", c(0.440, 0.370, 0.700), 4.0);
    b.bolt("radiator", "radiator support", c(0.440, 0.370, 0.350), 4.0);
    b.bolt_once("battery", "apron left", c(0.600, 0.570, 0.640), 5.0);
    b.bolt_once("battery", "front rail left", c(0.600, 0.510, 0.540), 5.0);
    b.bolt_once("air box", "apron right", c(0.640, -0.560, 0.700), 3.0);
    b.bolt_once("washer tank", "radiator support", c(0.400, -0.640, 0.480), 2.0);
    b.bolt_once("brake booster", "bulkhead", c(1.268, 0.300, 0.745), 9.0);
    b.bolt_once("brake booster", "bulkhead", c(1.268, 0.440, 0.745), 9.0);
    b.bolt("heater box", "bulkhead", c(1.310, 0.200, 0.640), 5.0);
    b.bolt("fuel tank", "rear floor", c(3.110, 0.380, 0.350), 10.0);
    b.bolt("fuel tank", "rear crossmember", c(3.270, 0.300, 0.340), 10.0);
    b.bolt("catalyst", "front floor", c(1.550, 0.070, 0.300), 3.0);
    b.bolt_once("silencer", "rear rail right", c(4.300, -0.520, 0.380), 3.0);
    b.bolt_once("silencer", "rear rail right", c(4.560, -0.520, 0.380), 3.0);
    b.bolt("spare wheel", "boot floor", c(4.270, 0.180, 0.250), 6.0);
    for y in [0.180, 0.550] {
        b.bolt("front seat cushion ~", "floor crossmember 1", c(1.940, y, 0.280), 10.0);
        b.bolt("front seat cushion ~", "floor crossmember 2", c(2.370, y, 0.280), 10.0);
    }
    b.bolt("rear seat cushion", "rear floor", c(3.080, 0.40, 0.370), 6.0);
    b.bolt("rear seat back", "rear seat wall", c(3.640, 0.40, 0.780), 6.0);
    b.weld("dash", "scuttle box", 0.10, 0.16, 5.0);
    b.bolt("dash", "hinge post ~", c(1.560, 0.770, 0.800), 8.0);
    b.bolt_once("steering column", "dash", c(1.700, 0.353, 0.740), 7.0);
    b.bolt_once("steering column", "bulkhead", c(1.290, 0.340, 0.450), 5.0);
}

fn make() -> (Vec<Piece>, Vec<Fix>) {
    let mut b = Bench::default();
    shell(&mut b);
    works(&mut b);
    inside(&mut b);
    panels(&mut b);
    upper(&mut b);
    ends(&mut b);
    joints(&mut b);
    b.done()
}
