// SPDX-License-Identifier: MPL-2.0
//! Poplin: a big quiet front-wheel-drive saloon from the turn of the century. A welded shell of
//! thin steel with box rails in the nose, plastic bumper covers over steel beams, a vee-six lying
//! across the car, and one long arch of side glass.

use crate::kit::{Bench, Car, Drives, Finish, Piece, Trim, Tyre, at, blob, boxed, bullet, coil, ellipse, laminated, metal, resample, rod, toughened, turned};
use crate::rig::Fix;
use crate::shape::{Curve, Mesh, ease, path, polygon};
use crate::vehicle::Matter;
use crate::works::{Cab, Loft, Pad, beam, canopy, flat_spokes, inside_by, pillow, seven_star, smooth_max, vee_eight};
use bevy_math::{Mat3, Quat, Vec2, Vec3, Vec3Swizzles, Vec4};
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
const LINES: [[f32; 8]; 34] = [
    [0.074, 0.560, 0.735, 0.558, 0.832, 0.505, 0.795, 0.310],
    [0.081, 0.604, 0.748, 0.602, 0.840, 0.520, 0.804, 0.300],
    [0.094, 0.640, 0.757, 0.634, 0.846, 0.525, 0.810, 0.292],
    [0.112, 0.672, 0.764, 0.662, 0.850, 0.530, 0.814, 0.285],
    [0.136, 0.704, 0.770, 0.690, 0.854, 0.534, 0.818, 0.280],
    [0.165, 0.737, 0.775, 0.716, 0.858, 0.538, 0.822, 0.272],
    [0.196, 0.768, 0.780, 0.744, 0.863, 0.542, 0.829, 0.262],
    [0.250, 0.806, 0.787, 0.779, 0.872, 0.550, 0.841, 0.248],
    [0.355, 0.858, 0.795, 0.826, 0.884, 0.565, 0.857, 0.236],
    [0.550, 0.898, 0.802, 0.862, 0.892, 0.580, 0.870, 0.230],
    [0.760, 0.929, 0.813, 0.888, 0.899, 0.590, 0.872, 0.222],
    [1.000, 0.960, 0.820, 0.910, 0.904, 0.598, 0.868, 0.212],
    [1.200, 0.985, 0.824, 0.923, 0.907, 0.600, 0.862, 0.200],
    [1.450, 1.012, 0.826, 0.936, 0.909, 0.600, 0.853, 0.183],
    [2.000, 1.036, 0.830, 0.944, 0.9105, 0.600, 0.850, 0.176],
    [2.570, 1.041, 0.832, 0.955, 0.9105, 0.602, 0.850, 0.176],
    [3.100, 1.046, 0.831, 0.965, 0.909, 0.612, 0.853, 0.181],
    [3.450, 1.050, 0.827, 0.971, 0.907, 0.625, 0.865, 0.200],
    [3.670, 1.052, 0.822, 0.978, 0.905, 0.635, 0.872, 0.215],
    [4.000, 1.053, 0.808, 0.988, 0.899, 0.640, 0.868, 0.235],
    [4.250, 1.036, 0.794, 0.993, 0.889, 0.632, 0.858, 0.255],
    [4.450, 1.022, 0.784, 0.985, 0.882, 0.618, 0.848, 0.268],
    [4.600, 1.007, 0.774, 0.970, 0.872, 0.600, 0.838, 0.276],
    [4.680, 1.0, 0.765, 0.962, 0.865, 0.590, 0.831, 0.282],
    [4.715, 0.9945, 0.758, 0.954, 0.861, 0.585, 0.827, 0.285],
    [4.737, 0.986, 0.752, 0.944, 0.858, 0.582, 0.824, 0.286],
    [4.748, 0.97, 0.747, 0.928, 0.856, 0.580, 0.822, 0.287],
    [4.757, 0.925, 0.742, 0.892, 0.854, 0.577, 0.820, 0.288],
    [4.764, 0.850, 0.737, 0.833, 0.852, 0.574, 0.818, 0.289],
    [4.772, 0.790, 0.730, 0.782, 0.851, 0.570, 0.817, 0.290],
    [4.780, 0.720, 0.722, 0.718, 0.850, 0.565, 0.816, 0.290],
    [4.786, 0.650, 0.715, 0.650, 0.849, 0.560, 0.815, 0.290],
    [4.789, 0.615, 0.708, 0.615, 0.848, 0.545, 0.814, 0.290],
    [4.791, 0.575, 0.698, 0.572, 0.846, 0.520, 0.812, 0.290],
];

static SKIN: LazyLock<Loft> = LazyLock::new(|| Loft::new(&LINES, |a| a.powf(2.2), 1.9, 1.0));

/// How far the bumper runs back off the middle line.
fn nose_back(y: f32) -> f32 {
    0.235 * (y.abs() / 0.735).powf(2.6)
}

/// The same for the face above it, measured off four photographs: nearly flat across the grille, then
/// quickly back round the lamps.
fn face_back(y: f32) -> f32 {
    static PLAN: LazyLock<Curve<2>> = LazyLock::new(|| Curve::at_knots(
        vec![0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.75, 0.8, 0.86, 0.91, 0.95],
        [0.0, 0.004, 0.014, 0.027, 0.0405, 0.0575, 0.085, 0.137, 0.178, 0.236, 0.335, 0.435, 0.52].map(|x| [x, 0.0]).to_vec(),
    ));
    PLAN.at(y.abs().min(0.95))[0]
}

/// How far the tail runs forward off the middle line, measured the same way.
fn tail_back(y: f32) -> f32 {
    static PLAN: LazyLock<Curve<2>> = LazyLock::new(|| Curve::at_knots(
        vec![0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.575, 0.65, 0.70, 0.75, 0.80, 0.843, 0.88, 0.95],
        [0.0, 0.002, 0.008, 0.018, 0.032, 0.048, 0.062, 0.079, 0.098, 0.133, 0.193, 0.268, 0.345, 0.50].map(|x| [x, 0.0]).to_vec(),
    ));
    PLAN.at(y.abs().min(0.95))[0]
}

/// How much lower the lid reaches between the lamps than the lamps do.
fn notch(y: f32) -> f32 {
    0.048 * ease(0.476, 0.400, y.abs())
}

/// How far the nose and tail run back (or forward) off the middle line.
fn sweep_by(u: f32, y: f32) -> f32 {
    let y = y.abs();
    face_back(y) * ease(1.15, 0.10, u) - tail_back(y) * ease(3.75, 4.60, u)
}

/// Where along the square-cut body a finished point came from.
fn straight(x: f32, y: f32) -> f32 {
    let mut u = x;
    for _ in 0..40 {
        u += 0.8 * (x - u - sweep_by(u, y));
    }
    u
}

/// The skin from the side, `out` proud of it.
fn side(x: f32, z: f32, out: f32) -> Vec3 {
    // halving, because the corners turn too sharply for stepping towards it
    let (mut a, mut b) = (0.0, 4.791);
    for _ in 0..24 {
        let u = 0.5 * (a + b);
        if u + sweep_by(u, SKIN.side(u, z)) < x { a = u } else { b = u }
    }
    c(x, SKIN.side(0.5 * (a + b), z) + out, z)
}

const ARCH: [f32; 2] = [0.365, 0.352];
const HUBS: [[f32; 2]; 2] = [[0.955, 0.325], [3.675, 0.314]];

fn half_skin() -> Mesh {
    SKIN.half(0.0092, 190, |u, y, z| {
        // a soft raised rim round each wheel
        let x = u + sweep_by(u, y);
        let rim = if y > 0.70 && z < 0.8 { (0..2).map(|i| ease(0.034, 0.008, (Vec2::new(x - HUBS[i][0], z - HUBS[i][1]).length() - ARCH[i]).abs())).sum::<f32>() * 0.0045 } else { 0.0 };
        // a crease each side of the hood, from the grille's corners to the screen's
        let line = 0.505 + 0.190 * ((x - 0.20) / 0.95);
        let lift = if z > 0.70 && x < 1.6 { 0.0075 * ease(line + 0.022, line - 0.016, y) * ease(0.17, 0.36, x) * ease(1.50, 1.20, x) } else { 0.0 };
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
    4.160 - AXLE - 0.700 * k + 0.055 * (k * PI).sin().max(0.0) - 0.055 * (y / 0.69).powi(2)
}

fn flank(h: f32) -> f32 {
    0.797 - 0.350 * (h - 0.955) - 0.15 * (h - 0.955).powi(2)
}

/// Inside the cabin this is negative; its zero is roof, pillars and glass in one.
fn cabin(p: Vec3) -> f32 {
    let (u, y, h) = (-p.z, p.x, p.y);
    let d = u + AXLE - 2.780;
    let lid = 1.466 - if d < 0.0 { 0.056 * (-d / 0.67).powf(2.2) } else { 0.045 * (d / 0.68).powf(2.2) } - 0.030 * (y.abs() / 0.58).powf(3.0);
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
    let edge = flat(Vec2::new(q.x, q.y), &[[-0.2, -0.3], [-0.2, 0.700], [0.300, 0.704], [0.400, 0.712], [0.550, 0.724], [0.700, 0.733], [0.800, 0.739], [0.950, 0.748], [1.264, 0.762], [1.243, 0.60], [1.212, 0.40], [1.190, 0.20], [1.184, 0.0], [1.184, -0.3]], 0.004);
    edge.max(0.1480 - straight(q.x, q.y))
}

/// How far round the nose: from the middle, along the front and down the side.
fn round(q: Vec3) -> f32 {
    0.80 * q.y + q.x
}

/// Outlines measured off photographs from both sides that agree to a few millimetres.
fn headlamp(p: Vec3) -> f32 {
    let q = r(p);
    if q.x > 0.8 { return 1.0; }
    static LINE: LazyLock<Vec<Vec2>> = LazyLock::new(|| soft(&[
        [0.462, 0.577], [0.466, 0.580], [0.516, 0.632], [0.569, 0.683], [0.616, 0.719], [0.624, 0.722], [0.697, 0.7225], [0.772, 0.727], [0.833, 0.739], [0.898, 0.751], [1.005, 0.7500], [1.122, 0.7415], [1.218, 0.7300], [1.232, 0.727], [1.230, 0.716],
        [1.206, 0.682], [1.170, 0.645], [1.138, 0.596], [1.126, 0.584], [1.108, 0.581], [1.060, 0.5800], [0.950, 0.579], [0.810, 0.579], [0.690, 0.578], [0.540, 0.577],
    ]));
    polygon(Vec2::new(round(q), q.z), &LINE, 0.001)
}

/// The lower edge of the headlamp, which the bumper's shelf follows.
fn shelf(q: Vec3) -> f32 {
    let s = round(q);
    0.571 + 0.009 * ease(0.40, 0.48, s)
}

/// How much higher the bumper's seam runs along the side, from the lamp to the wheel.
fn seam_rise(q: Vec3) -> f32 {
    0.030 * ease(1.121, 1.150, round(q))
}

/// Under the lamps the rear bumper reaches up to them, along the side only to the moulding's height.
fn tail_seam(q: Vec3) -> f32 {
    (q.z - 0.650 + notch(q.y)).max(4.470 - q.x).min(q.z - 0.567)
}

/// Grille: outside of its bright frame, and the hole the bars stand in.
fn grille(p: Vec3) -> f32 {
    let q = r(p);
    if q.x > 0.4 { return 1.0; }
    static LINE: LazyLock<Vec<Vec2>> = LazyLock::new(|| soft(&[[-0.5, 0.569], [0.100, 0.569], [0.300, 0.569], [0.406, 0.572], [0.420, 0.578], [0.455, 0.632], [0.500, 0.705], [0.513, 0.725], [0.500, 0.729], [0.360, 0.736], [0.200, 0.741], [0.060, 0.744], [-0.5, 0.745]]));
    polygon(Vec2::new(q.y, q.z), &LINE, 0.001)
}

fn grille_hole(p: Vec3) -> f32 {
    let q = r(p);
    static LINE: LazyLock<Vec<Vec2>> = LazyLock::new(|| soft(&[[-0.5, 0.588], [0.080, 0.588], [0.220, 0.588], [0.348, 0.587], [0.372, 0.597], [0.408, 0.640], [0.448, 0.697], [0.468, 0.722], [0.455, 0.725], [0.340, 0.730], [0.180, 0.735], [0.060, 0.737], [-0.5, 0.738]]));
    polygon(Vec2::new(q.y, q.z), &LINE, 0.001)
}

/// Across the tail: from the middle outward, then forward along the side.
fn abaft(q: Vec3) -> f32 {
    q.y + 0.9 * (4.79 - q.x)
}

fn tail_lamp(p: Vec3) -> f32 {
    let q = r(p);
    if q.x < 4.2 { return 1.0; }
    static LINE: LazyLock<Vec<Vec2>> = LazyLock::new(|| soft(&[
        [0.352, 0.660], [0.346, 0.672], [0.385, 0.708], [0.436, 0.748], [0.487, 0.772], [0.560, 0.7865], [0.638, 0.792], [0.650, 0.795], [0.660, 0.805], [0.772, 0.897], [0.781, 0.902], [0.810, 0.898], [0.887, 0.882], [0.957, 0.848], [1.023, 0.795], [1.068, 0.734],
        [1.088, 0.672], [1.087, 0.655], [1.070, 0.649], [0.965, 0.647], [0.835, 0.650], [0.680, 0.656], [0.510, 0.660], [0.420, 0.658], [0.370, 0.657],
    ]));
    polygon(Vec2::new(abaft(q), q.z), &LINE, 0.001)
}

/// Where the lid's edge runs up between the lamps, and on to the deck.
fn lid_side(z: f32) -> f32 {
    let k = [[0.560, 0.408], [0.655, 0.474], [0.792, 0.572], [0.899, 0.670], [0.940, 0.704], [1.100, 0.708]];
    let i = k[1..5].iter().take_while(|p| p[0] < z).count();
    k[i][1] + (k[i + 1][1] - k[i][1]) * ((z - k[i][0]) / (k[i + 1][0] - k[i][0]))
}

fn boot(p: Vec3) -> f32 {
    let q = r(p);
    if q.x < 4.0 || q.z < 0.54 { return 1.0; }
    let above = flat(Vec2::new(q.x, q.y), &[[4.176, -0.3], [4.176, 0.20], [4.160, 0.50], [4.135, 0.700], [4.560, 0.707], [4.900, 0.707], [4.900, -0.3]], 0.0);
    // narrows between the lamps, then dips behind the bumper
    let low = (q.y - lid_side(q.z)).max(0.655 - notch(q.y) - q.z);
    if q.z > 0.940 { above.max(0.940 - q.z).min(above.max(low)) } else { above.max(low) }
}

/// Front, middle and rear shut lines of the doors at a height.
fn fore(z: f32) -> f32 { 1.405 + 0.056 * ((0.800 - z) / 0.500).clamp(0.0, 1.2).powf(1.6) + 0.040 * ((z - 0.840) / 0.110).clamp(0.0, 1.0).powi(2) }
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
    let covers = |p: Vec3| { let q = r(p); if q.x < 0.8 { (q.z - 0.576 - seam_rise(q)).max(q.x - 0.780) } else if q.x > 3.8 { tail_seam(q).max(3.880 - q.x) } else { 1.0 } };
    let whole = skin.drop(arch).drop(glazed);
    let body = whole.drop(covers);
    let open = body.drop(headlamp).drop(grille).drop(tail_lamp);
    let rest = open.drop(|p| hood(p) - GAP).drop(|p| boot(p) - GAP).drop(|p| front_door(p) - GAP).drop(|p| rear_door(p) - GAP).drop(cowl);
    b.stage = 7;
    let split = |p: Vec3| r(p).x - fore(r(p).z);
    // the rear wings run up to the lid; only the strip under the window is a panel of its own
    let seam = |p: Vec3| if r(p).z < 0.655 { 0.45 } else { 0.700 - 0.25 * ease(4.14, 4.21, r(p).x) };
    let high = |p: Vec3| 0.300 - r(p).z;
    b.sheet("front wing ~", fold(rest.keep(|p| (split(p) + GAP * 2.0).max(high(p)).max(0.40 - r(p).y).max(0.30 - r(p).x)), 0.0018, 0.014), Finish::Paint, 0.7, 3.8, &mild);
    b.sheet("nose panel", whole.keep(|p| { let q = r(p); (straight(q.x, q.y) - 0.200).max(0.077 - straight(q.x, q.y)).max(q.y - 0.530).max(-grille_hole(p) - 0.004).max(-headlamp(p) + 0.004) }).offset(-0.016).hem(0.0015, 0.010, |p| p.x.abs() > 1e-4).both(), Finish::Black, 2.5, 0.8, &plastic());
    b.stage = 2;
    // the side in one pressing: sill, rear wing, and up to the roof
    let bodyside = rest.keep(|p| (-split(p) + GAP * 2.0).min(GAP * 2.0 - high(p)).max(seam(p) - r(p).y).max(1.0 - r(p).x));
    b.sheet("body side ~", fold(bodyside, 0.0018, 0.012), Finish::Paint, 0.8, 16.5, &mild);
    b.sheet("tail panel", fold(rest.keep(|p| (3.6 - r(p).x).max(r(p).y - seam(p) + 0.002)), 0.0015, 0.010).both(), Finish::Paint, 0.8, 5.5, &mild);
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
    let sunk = |p: Vec3| { let q = r(p); p + Vec3::Z * if q.x > 4.6 { 0.024 * ease(0.006, -0.024, flat(Vec2::new(q.y, q.z), &[[-0.6, 0.657], [0.168, 0.657], [0.300, 0.842], [-0.6, 0.842]], 0.006)) } else { 0.0 } };
    let lid = open.keep(|p| boot(p) + GAP).map(sunk);
    b.sheet("boot lid", fold(lid.clone(), 0.0018, 0.013).both(), Finish::Paint, 0.7, 6.5, &mild);
    b.sheet("boot lid frame", lid.offset(-0.016).keep(|p| (-(boot(p) + 0.070)).max(boot(p) + 0.012)).hem(0.004, 0.006, |p| p.x.abs() > 1e-4).both(), Finish::Under, 0.7, 5.0, &mild);
    b.stage = 5;
    let vents = body.keep(cowl).drop(|p| hood(p) - GAP * 1.4);
    let slots = |p: Vec3| { let q = r(p); (((q.y * 62.0).fract() - 0.5).abs() - 0.22).max((q.y - 0.55).max(0.10 - q.y)).max((q.x - (1.235 + 0.10 * (q.y / 0.7).powi(3))).abs() - 0.014) * 0.02 };
    b.sheet("cowl louvre", vents.offset(-0.004).drop(slots).both(), Finish::Black, 2.5, 1.0, &plastic());

    // lamps: a clear cover, a bright bowl a hand deep, and the turn lamp at the corner
    b.stage = 9;
    let cover = whole.keep(|p| headlamp(p) - 0.02).refine(0.0045).keep(|p| headlamp(p) + 0.0015);
    b.sheet("headlamp ~", cover.clone().hem(0.0015, 0.012, |_| true), Finish::LampGlass, 3.0, 1.3, &plastic());
    // the reflector behind it: two bowls let into a shelf that follows the glass
    let inward = |p: Vec3, d: f32| { let t = ease(0.82, 1.14, round(r(p))); p + Vec3::new(-0.30, -0.03, -0.95).lerp(Vec3::new(-0.92, -0.03, -0.38), t).normalize() * d };
    let bowls = [Vec4::new(0.694, 0.6690, 0.0640, 0.062), Vec4::new(0.538, 0.6660, 0.0450, 0.045)];
    let sink = |p: Vec3| {
        let q = r(p);
        let edge = (headlamp(p) / -0.020).clamp(0.0, 1.0).sqrt();
        let mut d = 0.006 + 0.018 * edge;
        for w in bowls {
            let k = Vec2::new(q.y - w.x, q.z - w.y).length() / w.z;
            if k < 1.0 { d = 0.030 + w.w * (1.0 - k * k); }
        }
        inward(p, d)
    };
    // amber: a long reflector along the outer edge, and the turn lamp's dome beside the big bowl
    let strip = soft(&[[1.208, 0.716], [1.202, 0.717], [1.150, 0.703], [1.106, 0.654], [1.078, 0.604], [1.086, 0.598], [1.128, 0.597], [1.138, 0.602], [1.170, 0.645]]);
    let dome = soft(&[[1.110, 0.700], [1.077, 0.715], [1.030, 0.719], [0.965, 0.690], [0.914, 0.647], [0.902, 0.616], [0.912, 0.611], [0.984, 0.609], [0.998, 0.613], [1.040, 0.654]]);
    let on = |v: &[Vec2], p: Vec3| polygon(Vec2::new(round(r(p)), r(p).z), v, 0.001);
    let amber = |p: Vec3| r(p).z - 0.664;
    let bowl = |p: Vec3| bowls.iter().map(|w| Vec2::new(r(p).y - w.x, r(p).z - w.y).length() - w.z).fold(1.0, f32::min);
    // cut on the glass, before the bowls are pressed in, so the two halves meet
    let press = |m: Mesh| m.map(sink);
    let coloured = |p: Vec3| on(&strip, p).min(on(&dome, p).max(amber(p)));
    b.rides("headlamp shell ~", press(cover.clone().drop(bowl).drop(coloured)), Finish::Alloy, 0.4, "headlamp ~");
    b.rides("turn lamp backing ~", press(cover.clone().drop(bowl).keep(coloured)), Finish::White, 0.1, "headlamp ~");
    b.rides("headlamp bowls ~", press(cover.clone().keep(bowl)), Finish::Chrome, 0.3, "headlamp ~");
    b.rides("side marker ~", cover.keep(|p| on(&strip, p)).map(|p| inward(p, 0.009 + 0.0012 * (r(p).z * 220.0 * PI).sin())).hem(0.001, 0.006, |_| true), Finish::AmberLens, 0.1, "headlamp ~");
    let dished = |m: Mesh| m.map(|p| inward(p, 0.016 - 0.012 * (on(&dome, p) / -0.030).clamp(0.0, 1.0).sqrt() + 0.0010 * (round(r(p)) * 150.0 * PI).sin())).hem(0.001, 0.008, |_| true);
    b.rides("turn lamp ~", dished(cover.keep(|p| on(&dome, p).max(amber(p)))), Finish::AmberLens, 0.2, "headlamp ~");
    b.rides("turn lamp window ~", dished(cover.keep(|p| on(&dome, p).max(-amber(p)))), Finish::LampGlass, 0.1, "headlamp ~");
    let mut cups = Mesh::default();
    for (w, long) in bowls.iter().zip([0.040f32, 0.030]) {
        // bulb and its bright cap, from the back of the bowl
        let m = c(0.0, w.x, w.y);
        let front = cover.points.iter().filter(|p| Vec2::new(p.x - m.x, p.y - m.y).length() < 0.012).fold((Vec3::ZERO, 0.0f32), |a, p| (a.0 + *p, a.1 + 1.0));
        let m = inward(front.0 / front.1.max(1.0), 0.030 + w.w - 0.004);
        cups.add(&turned(m, Vec3::Z, &[[-0.004, 0.012], [0.004, 0.012], [0.006, 0.0065], [long - 0.010, 0.0065], [long - 0.009, 0.0085], [long, 0.0085], [long + 0.003, 0.004], [long + 0.0035, 0.0002]], 28));
    }
    b.rides("headlamp cups ~", cups, Finish::Chrome, 0.5, "headlamp ~");
    // grille: bright frame, thin level bars, dark behind
    // the nose's own line, a little way in
    let nose = |y: f32, z: f32, deep: f32| {
        let l = Curve::new(&LINES[..9].iter().map(|l| [l[0], l[1]]).collect::<Vec<_>>());
        let (mut a, mut e) = (0.0, l.len());
        for _ in 0..30 { let m = (a + e) * 0.5; if l.at(m)[1] < z { a = m } else { e = m } }
        c(l.at(a)[0] + face_back(y) + deep, y, z)
    };
    let mut bars = Mesh::default();
    for i in 0..41 {
        let y = 0.0232 * (i as f32 - 20.0);
        // as tall as the hole is there
        let inside = |z: f32| grille_hole(c(0.1, y, z)) < 0.0;
        let Some(low) = (0..80).map(|k| 0.57 + 0.002 * k as f32).find(|z| inside(*z)) else { continue };
        let Some(high) = (0..100).map(|k| 0.76 - 0.002 * k as f32).find(|z| inside(*z)) else { continue };
        for (a, e) in [(low - 0.004, 0.6595f32), (0.6645f32, high + 0.004)] {
            if e - a < 0.020 { continue; }
            let l: Vec<Vec3> = (0..=12).map(|k| nose(y, a + (e - a) * k as f32 / 12.0, 0.012)).collect();
            bars.add(&Mesh::sweep(&l, &[[-0.0030, -0.014], [0.0030, -0.014], [0.0048, 0.004], [0.0030, 0.009], [-0.0030, 0.009], [-0.0048, 0.004]].map(Vec2::from), true, false, |_| Vec3::Z, |_| 1.0));
        }
    }
    let frame = body.keep(|p| grille(p) - 0.02).refine(0.006).keep(|p| grille(p).max(-grille_hole(p))).offset(0.003).hem(0.003, 0.014, |p| p.x.abs() > 1e-4).both();
    b.caged("grille", frame, Mesh::grid(6, 40, |s, t| nose(-0.470 + 0.94 * t, 0.580 + 0.125 * s, 0.006)), Finish::Chrome, 2.5, 1.0, &plastic());
    b.rides("grille bars", bars, Finish::Steel, 0.5, "grille");
    b.rides("grille backing", Mesh::grid(10, 40, |s, t| nose(-0.465 + 0.93 * t, 0.576 + 0.162 * s, 0.045)), Finish::Black, 0.3, "grille");
    // the badge stands on the bars, square to them
    let lean = (nose(0.0, 0.690, 0.0) - nose(0.0, 0.630, 0.0)).normalize();
    b.rides("grille star", seven_star(0.038).turned(Quat::from_rotation_arc(Vec3::Y, lean)).moved(nose(0.0, 0.662, -0.001)), Finish::Chrome, 0.1, "grille");
    // tail lamps
    b.stage = 9;
    let cover = body.keep(|p| tail_lamp(p) - 0.02).refine(0.0045).keep(|p| tail_lamp(p) + 0.0015);
    let on_lid = |p: Vec3| boot(p) + GAP;
    let patch = soft(&[[0.879, 0.834], [0.888, 0.839], [0.928, 0.823], [0.972, 0.798], [1.012, 0.766], [1.021, 0.721], [1.018, 0.693], [1.010, 0.688], [0.904, 0.686], [0.808, 0.691], [0.800, 0.697], [0.829, 0.746], [0.855, 0.796]]);
    let corner = |p: Vec3| polygon(Vec2::new(abaft(r(p)), r(p).z), &patch, 0.001);
    let mine = cover.drop(|p| boot(p) - GAP);
    b.sheet("tail lamp ~", mine.drop(corner).hem(0.0015, 0.012, |_| true), Finish::RedLens, 3.0, 1.2, &plastic());
    b.rides("reversing lamp ~", cover.keep(on_lid).hem(0.0015, 0.010, |_| true), Finish::LampGlass, 0.2, "boot lid");
    b.rides("rear turn lamp ~", cover.keep(|p| corner(p) + 0.001).hem(0.0015, 0.008, |_| true), Finish::AmberLens, 0.2, "tail lamp ~");
    // behind them, stepped like stairs to throw the light back, with a bowl for each bulb
    let stairs = |p: Vec3, to: Vec3, deep: f32, bowls: &[Vec4]| {
        let q = r(p);
        let mut d = deep + 0.0030 * (q.z / 0.0075).fract() + 0.0012 * (abaft(q) / 0.0060 * TAU).sin();
        for w in bowls {
            let k = Vec2::new(abaft(q) - w.x, q.z - w.y).length() / w.z;
            if k < 1.0 { d += w.w * (1.0 - k * k); }
        }
        p + to * d
    };
    b.rides("reversing lamp shell ~", cover.keep(on_lid).refine(0.003).map(|p| stairs(p, Vec3::Z, 0.014, &[Vec4::new(0.475, 0.705, 0.040, 0.012)])), Finish::White, 0.2, "boot lid");
    b.rides("tail lamp shell ~", mine.refine(0.003).map(|p| stairs(p, Vec3::new(-0.35, 0.0, 0.93), 0.018, &[Vec4::new(0.700, 0.712, 0.060, 0.010)])), Finish::Alloy, 0.4, "tail lamp ~");
    // plate, its recess lip and bright bar
    b.stage = 8;
    let tail = |y: f32, z: f32, out: f32| { let l = Curve::new(&LINES[25..].iter().map(|l| [l[0], l[1]]).collect::<Vec<_>>()); let (mut a, mut e) = (0.0, l.len()); for _ in 0..30 { let m = (a + e) * 0.5; if l.at(m)[1] > z { a = m } else { e = m } } let u = l.at(a)[0]; c(u + sweep_by(u, y) + out, y, z) };
    b.rides("tail plate", Mesh::grid(10, 20, |s, t| tail(-0.152 + 0.304 * t, 0.708 + 0.100 * s, -0.016)).flipped().thick(0.0015), Finish::White, 0.3, "boot lid");
    // one bright plate, swelling round the badge, with the lock beside it
    let plate = Mesh::grid(14, 160, |s, t| {
        let y = -0.314 + 0.628 * t;
        let end = (1.0 - ((y.abs() - 0.300) / 0.014).max(0.0).powi(2)).max(0.0).sqrt();
        let high = 0.031 - 0.007 * (y / 0.314).powi(2) + 0.030 * ease(0.066, 0.022, y.abs());
        let round = (1.0 - (2.0 * s - 1.0).powi(8)).max(0.0).sqrt();
        tail(y, 0.843 + high * (0.5 + (s - 0.5) * end), -0.004 + 0.012 * round * end)
    });
    b.rides("boot lid bright bar", plate, Finish::Chrome, 0.4, "boot lid");
    b.rides("boot lid lock", turned(tail(-0.135, 0.857, 0.006), Vec3::NEG_Z, &[[0.0, 0.0095], [0.003, 0.0095], [0.0036, 0.008], [0.0026, 0.007], [0.0026, 0.0]], 32), Finish::Steel, 0.1, "boot lid");
    b.rides("boot lid star", seven_star(0.026).turned(Quat::from_rotation_arc(Vec3::Y, lean) * Quat::from_rotation_y(PI)).moved(tail(0.0, 0.874, 0.010)), Finish::Chrome, 0.1, "boot lid");
    // fuel door, let into the left rear wing
    b.stage = 2;
    b.rides("fuel door", skin.keep(|p| flat(Vec2::new(r(p).x, r(p).z), &[[3.849, 0.735], [3.979, 0.735], [3.979, 0.855], [3.849, 0.855]], 0.022).max(0.8 - p.x)).offset(0.0010).hem(0.0015, 0.004, |_| true), Finish::Paint, 0.2, "body side left");
    // the level moulding on the doors, with a bright line in it
    for (stage, n, on, a, z) in [(6, "front door", "front door ~", 1.492f32, 2.590f32), (6, "rear door", "rear door ~", 2.604, 3.370)] {
        b.stage = stage;
        let steps = ((z - a) / 0.02).max(3.0) as usize;
        let run = |h: f32, out: f32| (0..=steps).map(|i| side(a + (z - a) * i as f32 / steps as f32, h, out)).collect::<Vec<_>>();
        b.rides(&format!("{n} moulding ~"), Mesh::sweep(&run(0.560, 0.0), &ellipse(0.0075, 0.021, 16), true, false, |_| Vec3::Y, |_| 1.0), Finish::Paint, 0.35, on);
        b.rides(&format!("{n} bright line ~"), Mesh::sweep(&run(0.560, 0.0070), &ellipse(0.0022, 0.0040, 10), true, false, |_| Vec3::Y, |_| 1.0), Finish::Chrome, 0.05, on);
    }
    b.stage = 6;
    // handles: a painted frame round a dark well, with the flap that is pulled up in it
    for (n, x, z) in [("front door", 2.424f32, 0.808f32), ("rear door", 3.392, 0.820)] {
        let on = format!("{n} ~");
        // a rounded oblong on the skin: rows of how far out from its middle and how proud
        let pad = |a: f32, b: f32, w: f32, h: f32, rows: &[[f32; 2]]| {
            let k = Curve::new(rows);
            Mesh::grid(rows.len() * 3, 96, |s, t| {
                let ([m, out], (q, p)) = (k.at(k.len() * s), (t * TAU).sin_cos());
                let bow = |v: f32| v.signum() * v.abs().powf(0.36);
                side(x + a + w * m * bow(p), z + b + h * m * bow(q), out)
            })
        };
        b.rides(&format!("{n} handle dish ~"), pad(-0.012, -0.002, 0.072, 0.029, &[[0.0, 0.0010], [0.6, 0.0010], [1.0, 0.0012]]), Finish::Under, 0.05, &on);
        b.rides(&format!("{n} handle frame ~"), pad(0.0, 0.0, 0.092, 0.036, &[[0.80, 0.0012], [0.81, 0.0050], [0.86, 0.0068], [0.94, 0.0062], [0.985, 0.0036], [1.0, 0.0002]]), Finish::Paint, 0.1, &on);
        b.rides(&format!("{n} handle ~"), pad(-0.012, 0.006, 0.063, 0.0175, &[[0.0, 0.0125], [0.5, 0.0122], [0.80, 0.0108], [0.95, 0.0078], [1.0, 0.0030]]), Finish::Paint, 0.3, &on);
        if n == "front door" {
            b.rides(&format!("{n} lock ~"), pad(0.063, 0.0, 0.0085, 0.0085, &[[0.0, 0.0085], [0.75, 0.0085], [0.9, 0.0078], [1.0, 0.0040]]), Finish::Chrome, 0.05, &on);
        }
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

/// Where the skin is cut level at `z`, from the middle line round to `x_to`: x and distance out.
fn face_line(end: f32, x_to: f32, z: f32) -> Vec<[f32; 2]> {
    let edge = SKIN.side(end, z);
    let mut v: Vec<[f32; 2]> = (0..40).map(|i| { let y = edge * i as f32 / 40.0; [end + sweep_by(end, y), y] }).collect();
    for i in 0..=80 {
        let u = end + (x_to - end) * (i as f32 / 80.0).powi(2);
        let y = SKIN.side(u, z);
        v.push([u + sweep_by(u, y), y]);
    }
    v
}

/// A bumper cover wrapped round one end of the car. Seen from above it lies between two lines: the
/// face of the body and the cover's own outermost line, both measured from a point on the middle.
struct Wrap {
    middle: f32,
    /// 1 at the front, -1 at the back.
    ahead: f32,
    face: Vec<[f32; 2]>,
    out: Vec<[f32; 2]>,
}

impl Wrap {
    /// How far a line lies from the middle point, `a` round from straight ahead.
    fn reach(&self, line: &[Vec2], a: f32) -> f32 {
        let d = Vec2::new(-self.ahead * a.cos(), a.sin());
        let q = |p: Vec2| { let p = p - Vec2::X * self.middle; (d.perp_dot(p), d.dot(p)) };
        line.windows(2).filter_map(|w| {
            let ((s, l), (t, m)) = (q(w[0]), q(w[1]));
            (s * t <= 0.0 && s != t && l > 0.0).then(|| l + (m - l) * s / (s - t))
        }).fold(0.0, f32::max)
    }

    fn lines(&self) -> [Vec<Vec2>; 2] {
        let k = Curve::new(&self.out);
        [self.face.iter().map(|p| Vec2::from(*p)).collect(), (0..=240).map(|i| Vec2::from(k.at(k.len() * i as f32 / 240.0))).collect()]
    }

    /// One place on it: `m` runs from the face (0) to the outermost line (1), `d` back in from there.
    fn spot(&self, lines: &[Vec<Vec2>; 2], a: f32, m: f32, d: f32, z: f32) -> Vec3 {
        let t = a.abs().min(PI * 0.4999);
        let (face, out) = (self.reach(&lines[0], t) - 0.004, self.reach(&lines[1], t));
        // tucks under less along the side
        let k = face + (out - face) * m - d * (1.0 - 0.30 * ease(0.8, 1.4, t));
        c(self.middle - self.ahead * k * t.cos(), k * t.sin() * a.signum(), z)
    }

    /// The left half of the cover from rows of `m`, `d` and height; `lift` moves a place up or down.
    fn sheet(&self, rows: &[[f32; 3]], lift: impl Fn(Vec3) -> f32) -> Mesh {
        let (lines, k) = (self.lines(), Curve::new(rows));
        let m = Mesh::grid(48, 110, |s, t| {
            let [m, d, z] = k.at(k.len() * s);
            let p = self.spot(&lines, t * PI * 0.5, m, d, z);
            p + Vec3::Y * lift(r(p))
        });
        if self.ahead > 0.0 { m } else { m.flipped() }
    }

    /// A level line round it as far back as `x_to`, `proud` of the outermost.
    fn line(&self, z: f32, proud: f32, x_to: f32) -> Vec<Vec3> {
        let lines = self.lines();
        (0..=160).map(|i| self.spot(&lines, (i as f32 / 80.0 - 1.0) * PI * 0.5, 1.0, -proud, z)).filter(|p| (r(*p).x - x_to) * self.ahead < 0.0).collect()
    }
}

/// Bumper covers and the beams behind them.
fn ends(b: &mut Bench) {
    let bar = strong();
    let skin = plastic();
    b.stage = 10;
    let gap = soft(&[[-0.6, 0.310], [0.400, 0.313], [0.470, 0.317], [0.482, 0.321], [0.515, 0.345], [0.553, 0.386], [0.551, 0.394], [0.480, 0.396], [-0.6, 0.400]]);
    let mouth = |p: Vec3| polygon(Vec2::new(r(p).y, r(p).z), &gap, 0.003).max(r(p).x - 0.35);
    let glass = soft(&[[0.556, 0.326], [0.560, 0.341], [0.600, 0.391], [0.640, 0.411], [0.755, 0.422], [0.930, 0.414], [0.936, 0.410], [0.887, 0.359], [0.852, 0.339], [0.830, 0.335], [0.700, 0.332], [0.570, 0.324]]);
    let fog = |p: Vec3| { let q = r(p); if q.x > 0.4 { 1.0 } else { polygon(Vec2::new(round(q), q.z), &glass, 0.001) } };
    // squarer than the face above it: a shelf under grille and lamps that is gone at the wheel
    let front = Wrap {
        middle: 0.780,
        ahead: 1.0,
        face: face_line(0.079, 0.780, 0.576),
        out: {
            // measured off photographs from both sides
            let mut v = vec![[-0.0100, 0.0], [-0.0070, 0.120], [0.0005, 0.250], [0.0090, 0.360], [0.0245, 0.500], [0.0510, 0.600], [0.1040, 0.700], [0.1520, 0.757], [0.2100, 0.800], [0.2950, 0.836], [0.3900, 0.8585]];
            v.extend([(0.480, 0.876), (0.580, 0.885), (0.680, 0.0), (0.780, 0.0)].map(|(x, y): (f32, f32)| [x, side(x, 0.590, 0.002).x.max(y)]));
            v
        },
    };
    let lip = [[0.00, 0.0060, 0.5780], [0.16, 0.0005, 0.5764], [0.42, 0.0, 0.5715], [0.62, 0.0, 0.5640], [0.80, 0.0, 0.5520], [0.93, 0.0, 0.5350], [1.0, 0.0, 0.5080], [1.0, 0.0015, 0.4950], [1.0, 0.0030, 0.4700], [1.0, 0.0075, 0.4250], [1.0, 0.0165, 0.3800], [1.0, 0.0300, 0.3350], [1.0, 0.0485, 0.2950], [1.0, 0.0700, 0.2600], [1.0, 0.0945, 0.2360], [1.0, 0.1200, 0.2210], [1.0, 0.1450, 0.2160]];
    // its top edge follows the lower edges of grille and lamps
    let cover = front.sheet(&lip, |q| (shelf(q) - 0.578 + 1.05 * seam_rise(q)) * ease(0.535, 0.577, q.z)).refine(0.022).drop(|p| opening(r(p)));
    b.sheet("front bumper cover", cover.drop(mouth).drop(fog).hem(0.003, 0.014, |p| p.x.abs() > 1e-4).both(), Finish::Paint, 3.0, 4.6, &skin);
    b.rides("lower grille", (0..4).fold(Mesh::grid(6, 40, |s, t| { let y = -0.56 + 1.12 * t; c(0.085 + nose_back(y), y, 0.300 + 0.120 * s) }), |g, i| {
        let l: Vec<Vec3> = (0..=40).map(|k| { let y = 0.53 * (k as f32 / 20.0 - 1.0); c(0.028 + nose_back(y), y, 0.330 + 0.0185 * i as f32) }).collect();
        g.with(&Mesh::sweep(&l, &ellipse(0.014, 0.0034, 10), true, false, |_| Vec3::Y, |_| 1.0))
    }), Finish::Black, 0.6, "front bumper cover");
    let lens = cover.keep(|p| fog(p) + 0.002).keep(|p| 0.2 - p.x);
    b.rides("fog lamp ~", lens.clone().refine(0.004).map(|p| p - Vec3::new(0.55, 0.0, 0.83) * (0.026 + 0.0022 * (round(r(p)) / 0.011 * TAU).sin())), Finish::Alloy, 0.3, "front bumper cover");
    b.rides("fog lamp glass ~", lens.offset(-0.004), Finish::LampGlass, 0.2, "front bumper cover");
    // the bright line along the shoulder
    let line = front.line(0.508, 0.0005, 0.216);
    b.rides("front bumper bright line ~", Mesh::sweep(&line, &ellipse(0.0030, 0.0045, 10), true, false, |_| Vec3::Y, |_| 1.0), Finish::Chrome, 0.1, "front bumper cover");
    b.rides("front plate", boxed(c(-0.013, 0.0, 0.475), [0.152, 0.076, 0.0012], 0.001).with(&Mesh::default()), Finish::White, 0.3, "front bumper cover");
    b.rides("front plate holder", boxed(c(-0.007, 0.0, 0.475), [0.160, 0.084, 0.006], 0.003), Finish::Black, 0.2, "front bumper cover");
    b.stage = 8;
    b.sheet("front bumper beam", beam(&[c(0.192, -0.60, 0.450), c(0.124, -0.40, 0.450), c(0.088, 0.0, 0.450), c(0.124, 0.40, 0.450), c(0.192, 0.60, 0.450)], 0.026, 0.056), Finish::Under, 1.6, 7.0, &bar);
    let foam = Matter { density: 60.0, young: 2.0e7, yield_curve: vec![[0.0, 4.0e5], [0.8, 9.0e5]], ..plastic() };
    b.sheet("front bumper foam", beam(&[c(0.140, -0.52, 0.475), c(0.068, -0.35, 0.475), c(0.027, 0.0, 0.475), c(0.068, 0.35, 0.475), c(0.140, 0.52, 0.475)], 0.030, 0.055), Finish::White, 12.0, 0.8, &foam);
    // tail
    b.stage = 10;
    // it stands proud behind the lid, and dies away along the side
    let rear = Wrap {
        middle: 3.880,
        ahead: -1.0,
        face: face_line(4.788, 3.880, 0.652),
        out: {
            let mut v = vec![[4.8830, 0.0], [4.8825, 0.100], [4.8810, 0.200], [4.8750, 0.300], [4.8640, 0.400], [4.8450, 0.500], [4.8160, 0.600], [4.7710, 0.700], [4.7080, 0.770], [4.6400, 0.8090], [4.5400, 0.8460]];
            v.extend([4.450, 4.350, 4.200, 4.040, 3.880].map(|x| [x, side(x, 0.580, 0.001).x.max(if x > 4.4 { 0.862 } else { 0.0 })]));
            v
        },
    };
    // a step runs round it a hand below the bright line
    let step = [[0.00, 0.0, 0.6610], [0.23, 0.0, 0.6625], [0.52, 0.0, 0.6560], [0.74, 0.0, 0.6410], [0.90, 0.0, 0.6150], [0.98, 0.0, 0.5790], [1.0, 0.0, 0.5450], [1.0, 0.0020, 0.5300], [1.0, 0.0035, 0.4800], [1.0, 0.0045, 0.4720], [1.0, 0.0100, 0.4660], [1.0, 0.0120, 0.4580], [1.0, 0.0240, 0.4180], [1.0, 0.0420, 0.3770], [1.0, 0.0670, 0.3400], [1.0, 0.0960, 0.3120], [1.0, 0.1260, 0.2960], [1.0, 0.1760, 0.2880]];
    // and its top edge dips under the lid between the lamps
    let cover = rear.sheet(&step, |q| -(0.010 + notch(q.y)) * ease(0.575, 0.660, q.z)).refine(0.022).drop(|p| { let q = r(p); (q.x - 4.470 - GAP).max(0.567 - GAP - q.z) });
    b.sheet("rear bumper cover", cover.drop(|p| opening(r(p))).hem(0.003, 0.012, |p| p.x.abs() > 1e-4).both(), Finish::Paint, 3.0, 4.4, &skin);
    let line = rear.line(0.541, 0.0005, 4.728);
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
    put("rear rail ~", &[[2.850, 0.560, 0.250], [3.080, 0.560, 0.330], [3.320, 0.550, 0.390], [3.500, 0.545, 0.438], [3.800, 0.530, 0.450], [4.720, 0.520, 0.440]], 0.038, 0.050, 1.6, 12.0);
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
    b.sheet("parcel shelf", Mesh::grid(18, 60, |s, t| c(3.795 + 0.350 * s, (-0.690 + 1.38 * t) * (1.0 - 0.04 * s), 0.968 + 0.026 * s)), Finish::Under, 0.8, 5.5, &mild);
    b.sheet("tail wall", Mesh::grid(18, 70, |s, t| { let y = -0.64 + 1.28 * t; c(4.735 + sweep_by(4.735, y), y, 0.385 + 0.305 * s) }), Finish::Under, 0.9, 6.0, &mild);
    // towers the front legs push up into, with the aprons either side
    b.sheet("apron ~", Mesh::grid(66, 34, |s, t| {
        let x = 0.480 + 0.790 * s;
        let near = ease(0.215, 0.120, (x - 0.960).abs());
        let (y, z) = if t < 0.62 { let k = t / 0.62; (0.560 + 0.045 * k - 0.065 * near * ease(0.2, 0.7, k), 0.440 + 0.342 * k) } else { let k = (t - 0.62) / 0.38; (0.605 - 0.065 * near + (0.135 + 0.065 * near) * k, 0.782 + 0.030 * near * (1.0 - k) + 0.016 * k) };
        c(x, y, z + 0.030 * ease(0.42, 1.2, x) * t - 0.150 * ease(0.80, 0.42, x) * ease(0.2, 0.62, t))
    }), Finish::Under, 1.4, 9.5, &hot);
    b.sheet("upper rail ~", beam(&[c(0.590, 0.690, 0.715), c(0.740, 0.735, 0.790), c(1.050, 0.757, 0.832), c(1.440, 0.775, 0.850)], 0.028, 0.030), Finish::Under, 1.5, 4.5, &hot);
    let frame = Mesh::grid(26, 80, |s, t| { let y = -0.72 + 1.44 * t; c(0.425 + 0.150 * ((y.abs() - 0.44).max(0.0) / 0.28).powf(1.4) * ease(0.50, 0.58, 0.300 + 0.445 * s), y, 0.300 + 0.415 * s) }).drop(|p| { let q = r(p); (q.y - 0.405).max((q.z - 0.525).abs() - 0.170) });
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
    b.sheet("engine cradle", beam(&[c(1.180, -0.390, 0.225), c(0.620, -0.400, 0.215), c(0.545, -0.330, 0.215), c(0.545, 0.330, 0.215), c(0.620, 0.400, 0.215), c(1.180, 0.390, 0.225)], 0.030, 0.032).with(&beam(&[c(1.170, -0.400, 0.225), c(1.170, 0.0, 0.218), c(1.170, 0.400, 0.225)], 0.048, 0.028)).weld(1e-5), Finish::Black, 2.3, 24.0, &hot);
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
    b.lump("battery", boxed(c(0.640, 0.470, 0.640), [0.085, 0.095, 0.120], 0.007).with(&boxed(c(0.640, 0.470, 0.537), [0.095, 0.008, 0.130], 0.004)), Finish::Black, 17.0, "battery");
    b.lump("air box", boxed(c(0.660, -0.430, 0.650), [0.110, 0.085, 0.120], 0.02).with(&Mesh::tube(&path(&[c(0.70, -0.36, 0.76), c(0.78, -0.22, 0.80), c(0.80, -0.08, 0.79)], 0.01), 0.036, 20)), Finish::Black, 3.0, "air box");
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
    let cap = star.points.iter().filter(|p| p.yz().length() < 0.022).map(|p| p.x).fold(f32::MIN, f32::max);
    let badge = seven_star(0.021).turned(Quat::from_rotation_y(PI * 0.5)).moved(Vec3::X * cap);
    b.stage = 10;
    for (axle, x, track) in [("front", AXLE, TRACK[0]), ("rear", REAR, TRACK[1])] {
        let (to, g) = (c(x, track * 0.5, TYRE.hub), format!("{axle} ~ corner"));
        b.lump(&format!("{axle} tyre ~"), tyre.clone().moved(to), Finish::Tyre, 10.5, &g);
        b.inner(&format!("{axle} wheel ~"), star.clone().moved(to), Finish::Silver, 8.4, &g);
        b.inner(&format!("{axle} wheel nuts ~"), nuts.clone().moved(to), Finish::Silver, 0.6, &g);
        b.inner(&format!("{axle} wheel star ~"), badge.clone().moved(to), Finish::Chrome, 0.05, &g);
    }
    b.stage = 5;
    b.lump("spare wheel", tyre.with(&star).turned(Quat::from_rotation_z(PI * 0.5)).moved(c(4.270, 0.0, 0.350)).map(|p| Vec3::new(p.x * 0.88, p.y, (p.z - AXLE + 4.270) * 0.88 + AXLE - 4.270)), Finish::Tyre, 17.0, "spare wheel");
}

/// Seats, dash and lining.
fn inside(b: &mut Bench) {
    let mild = metal(1.9e8, 3.2e8, 0.6);
    b.stage = 5;
    // front seats: a pad sewn into the back, bolsters either side of it, piping round the cushion
    let v = |p: &[[f32; 2]]| p.iter().map(|p| Vec2::from(*p)).collect::<Vec<_>>();
    // seams of a backrest from the middle of its pad: the pad's outline, one across it, two down from it
    let back_seams = [
        v(&[[0.165, 0.545], [0.186, 0.480], [0.196, 0.400], [0.196, 0.310], [0.176, 0.230], [0.140, 0.175], [0.085, 0.146], [0.0, 0.138]]),
        v(&[[0.0, 0.300], [0.196, 0.300]]),
        v(&[[0.062, 0.140], [0.066, 0.0]]),
        v(&[[0.196, 0.310], [0.222, 0.220], [0.226, 0.0]]),
    ];
    let hollow = |o: f32, h: f32| -0.022 * ease(0.21, 0.06, o) * ease(0.02, 0.12, h) * ease(0.56, 0.46, h) + 0.012 * (-((h - 0.20) / 0.09).powi(2)).exp() * ease(0.2, 0.1, o);
    let (low, tall) = (
        [[1.940, 0.345], [1.918, 0.400], [1.924, 0.455], [1.962, 0.494], [2.040, 0.508], [2.200, 0.497], [2.360, 0.478], [2.455, 0.470]],
        [[2.392, 0.440], [2.412, 0.520], [2.452, 0.660], [2.502, 0.800], [2.552, 0.930], [2.584, 1.010], [2.612, 1.048], [2.650, 1.062], [2.690, 1.050]],
    );
    let cushion_seams = [v(&[[0.070, 0.0], [0.070, 0.700]]), v(&[[0.178, 0.170], [0.190, 0.300], [0.190, 0.700]]), v(&[[0.0, 0.150], [0.300, 0.150]])];
    let seat = Pad { line: &low, half: &|_| 0.262, roll: 0.045, skirt: 0.095, seams: &cushion_seams, shape: &|o, h| -0.014 * ease(0.21, 0.10, o) * ease(0.18, 0.3, h) }.mesh(90, 120, |x, y, z| c(x, 0.365 + y, z));
    b.lump("front seat cushion ~", seat, Finish::Leather, 12.0, "front seat ~");
    let wide = |h: f32| 0.258 - 0.060 * ease(0.34, 0.62, h);
    let back = Pad { line: &tall, half: &wide, roll: 0.045, skirt: 0.070, seams: &back_seams, shape: &hollow }.mesh(110, 120, |x, y, z| c(x, 0.365 + y, z));
    // its flat rear, with a pocket for maps
    let rear = Mesh::grid(30, 40, |s, t| {
        let (h, y) = (0.02 + 0.60 * s, 2.0 * t - 1.0);
        let pocket = 0.014 * ease(0.90, 0.80, y.abs()) * ease(0.0, 0.04, s) * ease(0.56, 0.53, s);
        c(2.500 + 0.262 * h + 0.020 * (1.0 - y * y) + pocket, 0.365 + wide(h) * y, 0.440 + h)
    });
    b.lump("front seat back ~", back.with(&rear), Finish::Leather, 12.0, "front seat ~");
    b.inner("front headrest ~", pillow(c(2.655, 0.365, 1.142), [0.138, 0.076, 0.048], 0.20), Finish::Leather, 1.0, "front seat ~");
    b.inner("front headrest posts ~", rod(c(2.632, 0.300, 1.030), c(2.650, 0.300, 1.120), 0.006).with(&rod(c(2.632, 0.430, 1.030), c(2.650, 0.430, 1.120), 0.006)), Finish::Chrome, 0.4, "front seat ~");
    b.inner("front seat base ~", boxed(c(2.185, 0.365, 0.345), [0.256, 0.055, 0.245], 0.030), Finish::Lining, 2.0, "front seat ~");
    b.inner("front seat runners ~", boxed(c(2.170, 0.180, 0.300), [0.014, 0.030, 0.22], 0.006).with(&boxed(c(2.170, 0.550, 0.300), [0.014, 0.030, 0.22], 0.006)), Finish::Steel, 3.0, "front seat ~");
    // the back seat: one bench from door to door, two places and an armrest that folds out between them
    let mid = 0.392;
    let off = |s: &[Vec2]| s.iter().map(|p| Vec2::new(mid + p.x, p.y)).chain([]).collect::<Vec<_>>();
    let near = |s: &[Vec2]| s.iter().map(|p| Vec2::new(mid - p.x, p.y)).collect::<Vec<_>>();
    let mut sewn: Vec<Vec<Vec2>> = back_seams.iter().map(|s| off(s)).collect();
    sewn.extend(back_seams.iter().map(|s| near(s)));
    let lean = [[3.388, 0.450], [3.402, 0.520], [3.440, 0.640], [3.496, 0.770], [3.560, 0.880], [3.606, 0.938], [3.660, 0.970], [3.730, 0.981], [3.805, 0.973]];
    let arm = 0.112;
    // the ends come forward over the wheelhouses, down to the seat
    let wing = |o: f32, h: f32| 0.105 * ease(0.575, 0.665, o) * ease(0.47, 0.16, h);
    let behind = |o: f32, h: f32| wing(o, h) + if o > 0.17 { hollow((o - mid).abs(), h) } else { -0.016 * ease(arm + 0.007, arm - 0.004, o) * ease(0.095, 0.105, h) * ease(0.475, 0.465, h) };
    let back = Pad { line: &lean, half: &|_| 0.745, roll: 0.050, skirt: 0.060, seams: &sewn, shape: &behind }.mesh(130, 300, c);
    b.lump("rear seat back", back, Finish::Leather, 13.0, "rear seat");
    let flap: Vec<[f32; 2]> = { let k = Curve::new(&lean); (0..=12).map(|i| k.at(0.106 + 0.358 * i as f32 / 12.0)).collect() };
    b.inner("rear armrest", Pad { line: &flap, half: &|_| arm, roll: 0.012, skirt: 0.012, seams: &[], shape: &|o, h| 0.004 - 0.012 * (ease(0.012, 0.0, h) + ease(0.346, 0.358, h)) - 0.003 * (o / arm).powi(2) }.mesh(60, 50, c), Finish::Leather, 2.0, "rear seat");
    let bench = [[2.935, 0.300], [2.908, 0.370], [2.904, 0.440], [2.932, 0.492], [2.995, 0.515], [3.110, 0.512], [3.260, 0.494], [3.400, 0.474], [3.480, 0.466]];
    let mut sewn = vec![v(&[[0.140, 0.0], [0.140, 0.800]]), v(&[[0.0, 0.215], [0.800, 0.215]]), v(&[[0.232, 0.215], [0.262, 0.330], [0.262, 0.800]]), v(&[[0.390, 0.215], [0.390, 0.800]]), v(&[[0.545, 0.215], [0.560, 0.330], [0.560, 0.800]])];
    sewn.push(v(&[[0.262, 0.440], [0.560, 0.440]]));
    let seat = Pad { line: &bench, half: &|_| 0.735, roll: 0.045, skirt: 0.080, seams: &sewn, shape: &|o, h| if o > 0.14 { -0.016 * ease(0.21, 0.08, (o - mid).abs()) * ease(0.22, 0.34, h) } else { 0.006 } }.mesh(100, 300, c);
    b.lump("rear seat cushion", seat, Finish::Leather, 12.0, "rear seat cushion");
    b.inner("rear headrest ~", pillow(c(3.708, mid, 1.046), [0.140, 0.064, 0.050], 0.25), Finish::Leather, 0.9, "rear seat");
    b.inner("rear headrest middle", pillow(c(3.722, 0.0, 1.022), [0.105, 0.042, 0.046], 0.25), Finish::Leather, 0.6, "rear seat");
    b.inner("rear headrest posts ~", rod(c(3.690, mid - 0.070, 0.960), c(3.702, mid - 0.070, 1.020), 0.0055).with(&rod(c(3.690, mid + 0.070, 0.960), c(3.702, mid + 0.070, 1.020), 0.0055)), Finish::Chrome, 0.3, "rear seat");
    // belts: out of the shelf, over the shoulder and down to the outer corner of the seat
    let k = Curve::new(&lean);
    let strap: Vec<Vec3> = path(&[c(3.900, 0.575, 0.985), c(3.840, 0.577, 1.000), c(3.730, 0.582, 1.000)], 0.02).into_iter().chain((0..=24).map(|i| {
        let h = 0.555 - 0.535 * i as f32 / 24.0;
        let ([x, z], [a, e]) = (k.at(h), k.at(h + 0.01));
        let y = 0.585 + 0.045 * (i as f32 / 24.0);
        let n = Vec2::new(z - e, a - x).normalize_or_zero() * (0.006 + wing(y, h));
        c(x + n.x, y, z + n.y)
    })).collect();
    b.inner("rear seat belt ~", Mesh::sweep(&strap, &ellipse(0.0235, 0.0010, 12), true, false, |i| if i < 12 { Vec3::Y } else { Vec3::new(0.0, 0.42, 0.90) }, |_| 1.0), Finish::Carpet, 0.4, "rear seat");
    b.inner("rear seat belt tongue ~", boxed(c(3.392, 0.612, 0.640), [0.030, 0.024, 0.004], 0.003), Finish::Chrome, 0.1, "rear seat");
    let stalk = |y: f32| boxed(Vec3::ZERO, [0.0145, 0.013, 0.038], 0.006).turned(Quat::from_rotation_x(-0.55)).moved(c(3.372, y, 0.500));
    b.inner("rear seat buckle ~", stalk(0.205), Finish::Lining, 0.2, "rear seat cushion");
    b.inner("rear seat buckle button ~", boxed(Vec3::ZERO, [0.0105, 0.0055, 0.002], 0.0015).turned(Quat::from_rotation_x(-0.55)).moved(c(3.372, 0.205, 0.500) + Quat::from_rotation_x(-0.55) * Vec3::new(0.0, 0.004, 0.0385)), Finish::Red, 0.02, "rear seat cushion");
    b.inner("rear seat middle buckle", stalk(0.160), Finish::Lining, 0.2, "rear seat cushion");
    // the shelf behind it: carpet, a loudspeaker under each side and the third brake lamp
    b.stage = 5;
    let shelf = |s: f32, t: f32, up: f32| c(3.795 + 0.350 * s, (-0.770 + 1.54 * t) * (1.0 - 0.10 * s), 0.968 + 0.026 * s + up);
    b.rides("parcel shelf trim", Mesh::grid(18, 60, |s, t| shelf(s, t, 0.004)), Finish::Carpet, 1.2, "parcel shelf");
    b.rides("rear speaker grille ~", Mesh::grid(20, 72, |m, t| { let (q, p) = (t * TAU).sin_cos(); shelf(0.47 + 0.235 * m * p, 0.790 + 0.076 * m * q, 0.004 + 0.007 * (1.0 - m.powi(6)) + 0.0011 * (m * 11.0 * TAU).cos() * (1.0 - m)) }), Finish::Black, 0.4, "parcel shelf");
    b.rides("third brake lamp", boxed(shelf(0.80, 0.5, 0.030), [0.112, 0.017, 0.030], 0.015), Finish::Black, 0.2, "parcel shelf");
    b.rides("third brake lamp glass", boxed(shelf(0.878, 0.5, 0.030), [0.092, 0.0105, 0.004], 0.0035), Finish::RedLens, 0.1, "parcel shelf");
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
    let square = Quat::from_mat3(&Mat3::from_cols(up.cross(axis), up, axis));
    b.rides("steering wheel star", seven_star(0.020).turned(square).moved(m + axis * 0.0125 - up * 0.012), Finish::Chrome, 0.05, "steering wheel");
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
    b.weld("tail lamp ~", "tail panel", 0.07, 0.10, 1.5);
    b.bolt("headlamp ~", "radiator support", c(0.440, 0.560, 0.715), 1.5);
    b.weld("grille", "radiator support", 0.45, 0.30, 1.0);
    b.bolt("front wing ~", "hinge post ~", c(1.420, 0.870, 0.75), 7.0);
    b.bolt("front wing ~", "hinge post ~", c(1.440, 0.880, 0.36), 7.0);
    b.bolt("front wing ~", "scuttle box", c(1.400, 0.790, 0.920), 6.0);
    for d in [-0.035f32, 0.035] {
        b.bolt("front bumper beam", "front rail ~", c(0.160, 0.515, 0.425 + d), 22.0);
        b.bolt("rear bumper beam", "tail wall", c(4.710, 0.500, 0.475 + d), 18.0);
    }
    // the hood hangs from the scuttle and latches at the nose, so it tents instead of flying back
    for d in [-0.02f32, 0.02] {
        b.bolt("hood frame", "upper rail ~", c(1.190, 0.700 + d, 0.900), 9.0);
    }
    b.bolt_once("hood frame", "radiator support", c(0.260, 0.01, 0.760), 7.0);
    b.bolt("boot lid frame", "parcel shelf", c(4.165, 0.520, 1.000), 7.0);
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
