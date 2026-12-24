// SPDX-License-Identifier: MPL-2.0
//! Lame drawn a second time: every fold line measured off seven photographs of the one car that
//! was built. The nose is a third narrower than in the first drawing and comes to a point in the
//! middle, the flank lies in a hollow under a rolled edge, the feet reach forward between the
//! front wheels, and the wheel stands on a pillar with a ball at its head.

use crate::kit::{Bench, Car, Finish, Piece, Trim, Tyre, at, blob, boxed, laminated, rod, toughened, turned};
use crate::lame::{CAR as FIRST, mill, panel};
use crate::rig::Fix;
use crate::shape::{Curve, Mesh, ease};
use crate::wedge::{Cage, Drape, Legs, alloy, glaze, grp, helm, hot, mild, plastic, poly, settle, shell_seat};
use crate::works::{bead, beam, rim_of};
use bevy_math::{Quat, Vec2, Vec3};
use std::f32::consts::{PI, TAU};

pub const CAR: Car = Car {
    name: "lame-v2",
    trim: Trim { paint: [0.600, 0.120, 0.028], second: [0.010, 0.170, 0.075], metal: 0.55, seats: [0.030, 0.033, 0.042], carpet: [0.026, 0.028, 0.034] },
    make,
    ..FIRST
};

const AXLE: f32 = 0.920;
const REAR: f32 = 3.140;
const FRONT_TYRE: Tyre = Tyre { r: 0.2640, wide: 0.205, bead: 0.1810, hub: 0.256, blocks: false };
const REAR_TYRE: Tyre = Tyre { r: 0.3060, wide: 0.290, bead: 0.1960, hub: 0.297, blocks: false };

fn c(x: f32, y: f32, z: f32) -> Vec3 {
    at(x - AXLE, y, z)
}
fn r(p: Vec3) -> Vec3 {
    Vec3::new(AXLE - p.z, p.x.abs(), p.y)
}

/// Middle, ridge beside the glass, shoulder, widest line, lower edge.
const SKIN: Drape = Drape {
    lines: &[
        &[[-0.02, 0.0, 0.318, 0.0], [0.035, 0.0, 0.348, 0.0], [0.25, 0.0, 0.438, 0.0], [0.47, 0.0, 0.530, 0.0], [0.80, 0.0, 0.660, 0.0], [1.15, 0.0, 0.770, 0.0], [1.517, 0.0, 0.862, 0.0], [1.75, 0.0, 0.900, 0.0], [2.00, 0.0, 0.905, 0.0], [2.40, 0.0, 0.876, 0.0], [3.00, 0.0, 0.798, 0.0], [3.70, 0.0, 0.712, 0.0]],
        &[[-0.02, 0.290, 0.317, 0.0], [0.035, 0.306, 0.348, 0.0], [0.25, 0.358, 0.436, 0.0], [0.47, 0.410, 0.524, 0.0], [0.80, 0.500, 0.648, 0.0], [1.15, 0.572, 0.748, 0.0], [1.517, 0.630, 0.830, 0.0], [1.75, 0.640, 0.862, 0.0], [2.00, 0.640, 0.868, 0.0], [2.40, 0.640, 0.846, 0.0], [3.00, 0.620, 0.776, 0.0], [3.70, 0.560, 0.704, 0.0]],
        &[[-0.02, 0.666, 0.313, 0.0], [0.28, 0.732, 0.428, 0.0], [0.53, 0.764, 0.505, 0.0], [0.73, 0.787, 0.568, 0.0], [0.93, 0.794, 0.617, 0.0], [1.08, 0.780, 0.634, 0.0], [1.227, 0.735, 0.648, 0.0], [1.53, 0.738, 0.718, 0.0], [1.83, 0.765, 0.784, 0.0], [2.03, 0.785, 0.812, 0.0], [2.23, 0.805, 0.822, 0.0], [2.43, 0.816, 0.812, 0.0], [2.73, 0.818, 0.782, 0.0], [3.13, 0.803, 0.745, 0.0], [3.70, 0.766, 0.690, 0.0]],
        &[[-0.02, 0.674, 0.308, 0.0], [0.28, 0.755, 0.411, 0.0], [0.53, 0.800, 0.490, 0.0], [0.73, 0.826, 0.553, 0.0], [0.93, 0.843, 0.602, 0.0], [1.08, 0.843, 0.608, 0.0], [1.17, 0.838, 0.575, 0.0], [1.29, 0.838, 0.478, 0.0], [1.42, 0.846, 0.478, 0.0], [1.72, 0.862, 0.488, 0.0], [2.20, 0.890, 0.506, 0.0], [2.828, 0.912, 0.535, 0.0], [3.25, 0.878, 0.564, 0.0], [3.70, 0.826, 0.592, 0.0]],
        &[[-0.02, 0.660, 0.264, 0.0], [0.08, 0.655, 0.246, 0.0], [0.30, 0.672, 0.203, 0.0], [0.58, 0.700, 0.178, 0.0], [0.92, 0.728, 0.150, 0.0], [1.25, 0.745, 0.128, 0.0], [1.80, 0.745, 0.118, 0.0], [2.360, 0.745, 0.118, 1.0], [2.63, 0.790, 0.243, 0.0], [2.98, 0.842, 0.403, 0.0], [3.18, 0.866, 0.488, 0.0], [3.35, 0.872, 0.522, 0.0], [3.47, 0.852, 0.490, 0.0], [3.583, 0.795, 0.396, 1.0], [3.70, 0.785, 0.388, 0.0]],
    ],
    round: &[0.0, 0.010, 0.012, 0.010, 0.0],
    crown: &[0.003, 0.002, 0.002, 0.003],
    cells: &[44, 34, 40, 36],
    from: -0.02,
    to: 3.70,
    soft: 0.020,
    nose,
    tail,
    fade: [0.22, 0.12],
    brim: [0.005, 0.006],
};

fn nose(y: f32, z: f32) -> f32 {
    0.026 * (y / 0.67).powi(2) + 0.030 * ease(0.270, 0.245, z)
}
/// The tail is folded inward along the widest line, and leans forward below its lower lip.
fn tail(y: f32, z: f32) -> f32 {
    let fold = if z > 0.592 { 0.055 * ((0.692 - z) / 0.100).clamp(0.0, 1.0) } else if z > 0.488 { 0.055 * (z - 0.488) / 0.104 } else { 0.100 * ((0.488 - z) / 0.093).clamp(0.0, 1.1) };
    0.018 * (y / 0.8).powi(2) + fold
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
/// A value that runs through the given places along the car.
fn along(k: &[[f32; 2]], x: f32) -> f32 {
    let i = k.partition_point(|p| p[0] <= x).clamp(1, k.len() - 1);
    let (a, b) = (k[i - 1], k[i]);
    a[1] + (b[1] - a[1]) * ((x - a[0]) / (b[0] - a[0])).clamp(0.0, 1.0)
}

const GAP: f32 = 0.0020;

/// Half the width of the canopy: the dark line beside the glass.
fn edge(x: f32) -> f32 {
    along(&[[0.470, 0.424], [0.490, 0.462], [0.73, 0.550], [1.03, 0.614], [1.33, 0.660], [1.60, 0.694]], x)
}
fn canopy(p: Vec3) -> f32 {
    let q = r(p);
    if q.z < 0.45 { return 1.0; }
    (0.478 - q.x).max(q.x - 1.598).max(q.y - edge(q.x))
}
fn pane(p: Vec3) -> f32 {
    let q = r(p);
    if q.z < 0.45 { return 1.0; }
    (0.545 - q.x).max(q.x - 1.517).max(q.y - SKIN.line(1, q.x.clamp(0.0, 2.0)).x + 0.008)
}
const MAT: [f32; 2] = [0.037, 0.470];
fn mat_half(x: f32) -> f32 {
    0.300 + 0.100 * (x - MAT[0]) / (MAT[1] - MAT[0])
}
fn mat(p: Vec3) -> f32 {
    let q = r(p);
    if q.z < 0.32 { return 1.0; }
    (MAT[0] - q.x).max(q.x - MAT[1]).max(q.y - mat_half(q.x))
}
/// The hollow in each flank: its rolled upper edge, and the crease it stands on.
const LIP: [[f32; 2]; 13] = [[1.229, 0.640], [1.38, 0.676], [1.53, 0.711], [1.68, 0.746], [1.83, 0.777], [1.95, 0.794], [2.05, 0.803], [2.15, 0.805], [2.25, 0.798], [2.35, 0.780], [2.48, 0.742], [2.63, 0.678], [2.825, 0.572]];
fn lip(x: f32) -> f32 {
    along(&LIP, x)
}
fn ledge(x: f32) -> f32 {
    along(&[[1.29, 0.500], [1.42, 0.500], [1.72, 0.509], [2.20, 0.526], [2.825, 0.556]], x)
}
fn scoop(p: Vec3) -> f32 {
    let q = r(p);
    if q.y < 0.6 { return 1.0; }
    let mut k = LIP.to_vec();
    k.extend([[2.828, 0.558], [2.20, 0.526], [1.72, 0.509], [1.42, 0.500], [1.302, 0.499]]);
    poly(Vec2::new(q.x, q.z), &k, 0.003)
}
fn deep(x: f32) -> f32 {
    along(&[[1.23, 0.016], [1.45, 0.034], [1.70, 0.056], [1.90, 0.080], [2.10, 0.098], [2.30, 0.094], [2.50, 0.066], [2.70, 0.026], [2.825, 0.002]], x)
}
/// The flank stands this far in from the crease, on a narrow shelf that catches the light.
fn shelf(x: f32) -> f32 {
    0.004 + 0.016 * ease(2.830, 2.500, x)
}
fn sunk(p: Vec3) -> Vec3 {
    let q = r(p);
    let u = ((q.z - ledge(q.x)) / (lip(q.x) - ledge(q.x)).max(0.01)).clamp(0.0, 1.0);
    p - Vec3::X * (deep(q.x) * u + shelf(q.x))
}
fn window(p: Vec3) -> f32 {
    let q = r(p);
    scoop(p).max(q.x - 1.708) + 0.006
}
fn low_window(p: Vec3) -> f32 {
    let q = r(p);
    if q.y < 0.6 { return 1.0; }
    poly(Vec2::new(q.x, q.z), &[[1.292, 0.436], [1.722, 0.446], [1.700, 0.233], [1.276, 0.231]], 0.005)
}
/// Under the mat the metal is pressed down. The lower panel lies a little way in, inside a bright edge that climbs to the tip of the hollow.
fn pressed(p: Vec3) -> Vec3 {
    let q = r(p);
    if q.x < 0.6 && q.z > 0.32 { return p - Vec3::Y * 0.0075 * ease(0.001, -0.006, mat(p)); }
    if q.y < 0.6 || q.x < 1.1 { return p; }
    let d = poly(Vec2::new(q.x, q.z), &[[1.262, 0.221], [2.285, 0.214], [2.345, 0.232], [2.838, 0.530], [2.838, 0.600], [1.262, 0.600]], 0.010);
    p - Vec3::X * p.x.signum() * 0.010 * ease(0.004, -0.034, d) * ease(0.590, 0.540, q.z)
}
const SLOT: [f32; 2] = [0.2770, 0.3105];
fn slot(p: Vec3) -> f32 {
    let q = r(p);
    if q.x > 0.10 { return 1.0; }
    (q.z - SLOT[1]).max(SLOT[0] - q.z).max(q.y - 0.654)
}
const HEX: [[f32; 2]; 6] = [[-1.0, 0.7010], [0.560, 0.6950], [0.752, 0.6800], [0.818, 0.5920], [0.780, 0.4920], [-1.0, 0.4920]];
fn end(p: Vec3) -> f32 {
    let q = r(p);
    if q.x < 3.56 { return 1.0; }
    poly(Vec2::new(q.y, q.z), &HEX, 0.002)
}
const BLADE: [f32; 4] = [2.040, 3.540, 2.45, 0.265];
fn deck(p: Vec3) -> f32 {
    let q = r(p);
    if q.z < 0.60 || q.x < 1.7 { return 1.0; }
    (BLADE[0] + BLADE[2] * q.y - q.x).max(q.x - BLADE[1])
}
fn front_arch(p: Vec3) -> f32 {
    let q = r(p);
    if q.y < 0.66 { return 1.0; }
    let d = Vec2::new(q.x - AXLE, q.z - 0.250);
    if d.y > 0.0 { d.length() - 0.333 } else { d.x.abs() - 0.333 }
}

fn panels(b: &mut Bench) {
    let mild = mild();
    let fold = |m: Mesh, q: f32, d: f32| m.hem(q, d, |p| p.x.abs() > 1e-4);
    let skin = SKIN.half(0.0095, c).map(pressed);
    let holes = |p: Vec3| canopy(p).min(scoop(p)).min(low_window(p)).min(slot(p)).min(end(p)).min(deck(p)) - GAP;
    let shell = skin.drop(holes).drop(front_arch);
    b.stage = 3;
    let seam = [1.215f32, 2.780];
    let inner = |p: Vec3| p.x.abs() > 1e-4 && seam.iter().all(|s| (r(p).x - s).abs() > 1e-4);
    b.sheet("front body", shell.keep(|p| r(p).x - seam[0]).hem(0.002, 0.014, inner).both(), Finish::Paint, 0.9, 19.0, &mild);
    b.sheet("middle body", shell.keep(|p| (seam[0] - r(p).x).max(r(p).x - seam[1])).hem(0.002, 0.014, inner).both(), Finish::Paint, 0.9, 30.0, &mild);
    b.sheet("rear body", shell.keep(|p| seam[1] - r(p).x).hem(0.002, 0.014, inner).both(), Finish::Paint, 0.9, 19.0, &mild);
    // the flank behind the side window lies deep under its upper edge
    let sink = skin.keep(|p| scoop(p) - 0.003);
    b.sheet("flank ~", sink.keep(|p| 1.712 - r(p).x).map(sunk).hem(0.002, 0.012, |_| true), Finish::Paint, 0.9, 4.0, &mild);
    b.rides("flank lip ~", {
        let l: Vec<Vec3> = (0..=110).map(|i| { let x = 1.232 + 1.590 * i as f32 / 110.0; side(x, lip(x) + 0.001, -0.002) }).collect();
        Mesh::grid(110, 10, |s, t| {
            let p = l[(s * 110.0).round() as usize];
            let q = sunk(p) + Vec3::Y * 0.004;
            // the metal rolls over before it turns down
            let m = p + Vec3::new(-0.35 * (p.x - q.x), 0.006, 0.0);
            p * (1.0 - t) * (1.0 - t) + m * 2.0 * t * (1.0 - t) + q * t * t
        }).thick(0.0012)
    }, Finish::Paint, 0.6, "middle body");
    b.rides("flank shelf ~", {
        let l: Vec<Vec3> = (0..=110).map(|i| { let x = 1.296 + 1.528 * i as f32 / 110.0; side(x, ledge(x) - 0.002, -0.001) }).collect();
        Mesh::grid(110, 4, |s, t| { let p = l[(s * 110.0).round() as usize]; p.lerp(sunk(p) - Vec3::X * 0.002 + Vec3::Y * 0.004, t) }).flipped().thick(0.0012)
    }, Finish::Paint, 0.4, "middle body");
    b.rides("window post ~", bead(&(0..=20).map(|i| { let z = 0.512 + 0.232 * i as f32 / 20.0; sunk(side(1.710, z, 0.001)) }).collect::<Vec<_>>(), 0.004, 0.003, false), Finish::Black, 0.2, "flank ~");
    b.stage = 6;
    glaze(b, "side window ~", sink.keep(window).map(sunk), "middle body", 4.0, 2.4, 0.006, &toughened());
    b.sheet("lower window ~", skin.keep(low_window).offset(-0.004), Finish::Glass, 4.0, 1.6, &plastic());
    b.rides("lower window rim ~", bead(&rim_of(&skin.keep(low_window), 160), 0.0035, 0.003, true), Finish::Black, 0.1, "middle body");
    b.rides("lower window shade ~", skin.keep(low_window).offset(-0.030), Finish::Black, 0.3, "middle body");
    // blinds of bright slats behind the rear half of both windows
    let slat = |x0: f32, z: f32, k: f32, deep: f32, hollow: bool| {
        let l: Vec<Vec3> = [x0, 0.5 * (x0 + 1.69), 1.69].map(|x| { let p = side(x, z + k * (x - 1.69), -0.001); (if hollow { sunk(p) } else { p }) - Vec3::X * deep }).to_vec();
        bead(&l, 0.0030, 0.0016, false)
    };
    b.rides("lower window blind ~", (0..11).fold(Mesh::default(), |m, i| m.with(&slat(1.40, 0.246 + 0.0180 * i as f32, 0.0, 0.016, false))), Finish::Alloy, 0.2, "middle body");
    b.rides("side window blind ~", (0..10).fold(Mesh::default(), |m, i| m.with(&slat(1.44 + 0.008 * i as f32, 0.530 + 0.0205 * i as f32, 0.10, 0.020, true))), Finish::Alloy, 0.2, "middle body");
    // a raised edge runs along the foot of the panel and climbs to the tip of the hollow, slotted for air
    let foot = Curve::at_knots(vec![0.0, 1.0, 1.06, 1.14, 2.0], vec![[1.285, 0.2215], [2.255, 0.2145], [2.315, 0.2190], [2.385, 0.2560], [2.815, 0.5150]]);
    let run = |from: f32, to: f32, n: usize, up: f32| (0..=n).map(|i| { let [x, z] = foot.at(from + (to - from) * i as f32 / n as f32); side(x, z, up) }).collect::<Vec<_>>();
    b.rides("flank moulding ~", bead(&run(0.0, 2.0, 160, -0.0025), 0.0085, 0.0060, false), Finish::Paint, 0.5, "middle body");
    b.rides("flank intake ~", (0..9).fold(Mesh::default(), |m, i| m.with(&bead(&run(1.20 + 0.075 * i as f32, 1.25 + 0.075 * i as f32, 6, 0.0032), 0.0040, 0.0012, false))), Finish::Black, 0.2, "middle body");
    // the canopy
    b.sheet("canopy frame", fold(skin.keep(|p| canopy(p) + GAP).drop(pane), 0.002, 0.016).both(), Finish::Paint, 1.0, 6.0, &mild);
    b.sheet("canopy frame lining", fold(skin.keep(|p| canopy(p) + 0.010).drop(|p| pane(p) - 0.003), 0.002, 0.008).both().offset(-0.016), Finish::Black, 1.0, 5.0, &mild);
    glaze(b, "windscreen", skin.keep(pane).both(), "canopy frame", 6.0, 17.0, 0.006, &laminated());
    b.rides("canopy handle", boxed(top(0.512, 0.0, 0.003), [0.060, 0.004, 0.006], 0.003), Finish::Black, 0.2, "canopy frame");
    b.rides("canopy strut ~", rod(c(1.190, 0.560, 0.560), c(1.560, 0.590, 0.770), 0.009).with(&rod(c(1.190, 0.560, 0.560), c(1.375, 0.575, 0.665), 0.013)), Finish::Black, 0.6, "canopy frame");
    // one mirror on a stalk above the glass
    let head = c(1.350, 0.0, 0.965);
    let foot = top(1.560, 0.0, 0.004);
    b.rides("door mirror stalk", rod(foot + Vec3::new(0.0, 0.006, -0.02), foot + Vec3::new(0.0, 0.010, 0.050), 0.010).with(&rod(foot + Vec3::new(0.0, 0.010, 0.050), head - Vec3::Y * 0.02, 0.007)), Finish::Black, 0.4, "canopy frame");
    let tilt = Quat::from_rotation_x(0.10);
    b.rides("door mirror shell", Mesh::block(Vec3::new(0.080, 0.038, 0.022), 0.012).turned(tilt).moved(head), Finish::Black, 0.4, "canopy frame");
    b.rides("door mirror", Mesh::block(Vec3::new(0.073, 0.031, 0.002), 0.0015).turned(tilt).moved(head - tilt * Vec3::Z * 0.0225), Finish::Mirror, 0.2, "canopy frame");
    // the mat on the nose, a hundred fine ribs of rubber in an alloy frame
    b.stage = 8;
    let long = MAT[1] - MAT[0] - 0.005;
    let tread = |s: f32, t: f32| {
        let x = MAT[0] + 0.0025 + long * s;
        let y = (2.0 * t - 1.0) * (mat_half(x) - 0.0025);
        let frame = (s * long).min((1.0 - s) * long - 0.018).min((1.0 - (2.0 * t - 1.0).abs()) * 0.35);
        top(x, y, if frame < 0.012 { 0.0008 } else { -0.0030 + 0.0020 * ((x / 0.0054 * TAU).sin() * 2.0).clamp(-1.0, 1.0) })
    };
    b.rides("step mat", Mesh::grid(520, 40, tread), Finish::Rubber, 5.0, "front body");
    let ring: Vec<Vec3> = (0..=1).flat_map(|k| (0..=16).map(move |i| (k, i))).map(|(k, i)| {
        let s = if k == 0 { i as f32 / 16.0 } else { 1.0 - i as f32 / 16.0 };
        let x = MAT[0] + 0.007 + (long - 0.009) * s;
        top(x, (if k == 0 { 1.0 } else { -1.0 }) * (mat_half(x) - 0.007), 0.0014)
    }).collect();
    b.rides("step mat frame", bead(&ring, 0.0045, 0.0012, true), Finish::Steel, 0.3, "front body");
    let badge = |lo: f32, up: f32| Mesh::grid(10, 60, move |a, t| { let (s, k) = (t * TAU).sin_cos(); let a = lo + (1.0 - lo) * a; top(0.285 + 0.034 * a * s, 0.066 * a * k, up - 0.0015 * ((a - lo) / (1.0 - lo) * 2.0 - 1.0).powi(6)) });
    b.rides("step badge", badge(0.0, 0.0030), Finish::Black, 0.1, "front body");
    b.rides("step badge rim", badge(0.80, 0.0046), Finish::Steel, 0.1, "front body");
    ends(b);
}

fn ends(b: &mut Bench) {
    // ten lamps in one slot
    b.stage = 8;
    let (lo, hi) = (SLOT[0] + 0.002, SLOT[1] - 0.002);
    let strip = |back: f32, lo: f32, hi: f32| Mesh::grid(180, 14, |s, t| face((2.0 * s - 1.0) * 0.651, lo + (hi - lo) * t, -back));
    let mut box_ = strip(0.050, lo, hi);
    box_.add(&Mesh::grid(180, 5, |s, t| face((2.0 * s - 1.0) * 0.651, hi, -0.050 * t))).add(&Mesh::grid(180, 5, |s, t| face((2.0 * s - 1.0) * 0.651, lo, -0.050 * (1.0 - t))));
    b.sheet("headlamp panel", box_, Finish::Black, 2.0, 2.4, &plastic());
    let mid = 0.5 * (lo + hi);
    let mut bowls = Mesh::default();
    for i in 0..10 {
        let y = (i as f32 - 4.5) * 0.1295;
        bowls.add(&Mesh::grid(16, 60, |a, t| {
            let (s, k) = (t * TAU).sin_cos();
            let e = (s.abs().powi(6) + k.abs().powi(6)).powf(-1.0 / 6.0);
            face(y + 0.0610 * a * k * e, mid + 0.0138 * a * s * e, -0.012 - 0.030 * (1.0 - a * a))
        })).add(&blob(Vec3::new(0.006, 0.006, 0.012)).moved(face(y, mid, -0.028)));
    }
    b.rides("headlamp bowls", bowls, Finish::Mirror, 1.6, "headlamp panel");
    b.rides("front turn lamp ~", Mesh::grid(12, 6, |a, t| face(0.592 + 0.056 * a, lo + 0.003 + (hi - lo - 0.006) * t, -0.010)), Finish::Amber, 0.1, "headlamp panel");
    // the lens is cut in upright ribs from end to end
    b.sheet("headlamp", Mesh::grid(1200, 8, |s, t| { let y = (2.0 * s - 1.0) * 0.6505; face(y, lo + (hi - lo) * t, -0.0040 + 0.0011 * (s * 100.0 * TAU).sin()) }), Finish::LampGlass, 3.0, 1.1, &plastic());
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
    let lift = |t: f32| if t < 3.9999 { 0.002 + 0.032 * t.fract() } else { 0.002 };
    let half = |rows: &[f32], cols: usize, put: &dyn Fn(f32, f32, f32) -> Vec3| {
        let n = rows.len() - 1;
        Mesh::grid(n, cols, |s, v| {
            let t = rows[(s * n as f32).round() as usize];
            let y = v * ((to - from - 0.004) - step * t) / slope;
            put(from + slope * y + step * t, y, t)
        })
    };
    b.sheet("engine lid", half(&rows, 60, &|x, y, t| top(x, y, lift(t))).hem(0.002, 0.010, |p| p.x.abs() > 1e-4).both(), Finish::Silver, 1.2, 9.0, &alloy());
    let mut dark = Mesh::default();
    for i in 1..5 {
        dark.add(&half(&[i as f32 + 0.004, i as f32 + 0.012], 60, &|x, y, t| top(x, y, if t.fract() < 0.006 { 0.0295 } else { 0.0035 })));
    }
    b.rides("engine lid slots", dark.both(), Finish::Black, 0.2, "engine lid");
    // tail: a dark mesh in a ring of red light
    let ring = |t: f32| {
        let k = [[0.0, 0.6985], [0.558, 0.6925], [0.750, 0.6780], [0.8155, 0.5920], [0.7780, 0.4945], [0.0, 0.4945], [-0.7780, 0.4945], [-0.8155, 0.5920], [-0.750, 0.6780], [-0.558, 0.6925], [0.0, 0.6985]].map(Vec2::from);
        let long: f32 = k.windows(2).map(|w| w[0].distance(w[1])).sum();
        let mut left = t * long;
        for w in k.windows(2) {
            let d = w[0].distance(w[1]);
            if left <= d { return w[0].lerp(w[1], left / d); }
            left -= d;
        }
        k[10]
    };
    let inward = |t: f32, by: f32| { let p = ring(t); let m = Vec2::new(p.x.clamp(-0.58, 0.58), 0.594); let d = m - p; Vec2::new(p.x + d.x.signum() * by * (d.x.abs() / d.length()).min(1.0), p.y + d.y * (by / d.y.abs().max(0.045)).min(0.8)) };
    let band = |back: f32, lo: f32, hi: f32| Mesh::grid(600, 6, |s, t| { let p = inward(s, lo + (hi - lo) * t); stern(p.x, p.y, -back) }).flipped();
    b.sheet("tail panel", band(0.020, -0.001, 0.024), Finish::Mirror, 2.0, 2.4, &plastic());
    b.sheet("tail lamp", band(0.001, 0.000, 0.024), Finish::Red, 3.0, 1.6, &plastic());
    // the lens is ribbed too, a dark line every fourteen millimetres
    let (mut ribs, mut rivets) = (Mesh::default(), Mesh::default());
    for i in 0..280 {
        let t = (i as f32 + 0.5) / 280.0;
        let [p, q] = [0.003, 0.021].map(|k| { let p = inward(t, k); stern(p.x, p.y, 0.0004) });
        ribs.add(&bead(&[p, q], 0.0011, 0.0006, false));
        if i % 23 == 11 {
            let p = inward(t, 0.012);
            rivets.add(&turned(stern(p.x, p.y, 0.0005), -Vec3::Z, &[[0.0, 0.0060], [0.0022, 0.0050], [0.0028, 0.0]], 18));
        }
    }
    b.rides("tail lamp ribs", ribs, Finish::Black, 0.1, "tail lamp");
    b.rides("tail rivets", rivets, Finish::Steel, 0.1, "tail lamp");
    let rim = |p: Vec3| end(p) + 0.022;
    let plate = Mesh::grid(420, 60, |s, t| stern((2.0 * s - 1.0) * 0.80, 0.505 + 0.185 * t, -0.012)).keep(rim);
    let hole = |p: Vec3| {
        let row = ((p.y - 0.505) / 0.0125).floor();
        let y = p.x / 0.030 + 0.5 * row.rem_euclid(2.0);
        let q = Vec2::new((y.rem_euclid(1.0) - 0.5) * 0.030, (p.y - 0.505) - (row + 0.5) * 0.0125);
        q.x.abs().max(0.0075) - 0.0075 + q.y.abs() - 0.0036
    };
    b.rides("radiator shroud", Mesh::grid(80, 14, |s, t| stern((2.0 * s - 1.0) * 0.735, 0.512 + 0.160 * t, -0.060)), Finish::Black, 0.6, "tail panel");
    b.caged("tail mesh", plate.clone().drop(hole), plate.offset(-0.001), Finish::Black, 1.2, 1.6, &mild());
}

/// A deep polished dish: twelve slots under its lip, a red line, a plate with `n` nuts.
fn wheel(t: &Tyre, half: f32, n: usize) -> (Mesh, Mesh) {
    let k = t.bead;
    let v = |p: &[[f32; 2]]| p.iter().map(|p| Vec2::from(*p)).collect::<Vec<_>>();
    let h = half;
    let deep = h - 0.050;
    let mut rim = Mesh::lathe(&v(&[[h - 0.012, k - 0.016], [h - 0.003, k - 0.010], [h, k], [h + 0.002, k + 0.012], [h - 0.005, k + 0.014], [h - 0.014, k + 0.002], [h - 0.05, k - 0.004], [0.0, k - 0.022], [-h + 0.03, k - 0.006], [-h, k + 0.010], [-h + 0.002, k - 0.004], [-h + 0.04, k - 0.028], [deep - 0.02, k - 0.030], [deep, k - 0.024], [h - 0.012, k - 0.016]]), 140);
    let face = Curve::new(&[[deep + 0.012, k - 0.022], [deep - 0.004, k - 0.040], [deep - 0.006, k - 0.056], [deep + 0.012, k - 0.064], [deep + 0.014, k - 0.072], [deep + 0.002, k - 0.082], [deep + 0.004, 0.036], [deep + 0.004, 0.030], [deep - 0.010, 0.027], [deep - 0.012, 0.0005]]);
    let disc = Mesh::grid(110, 480, |a, t| {
        let [x, q] = face.at(face.len() * a);
        let (s, c) = (t * TAU).sin_cos();
        Vec3::new(x, q * c, q * s)
    }).weld(1e-6).drop(|p| {
        let a = ((p.z.atan2(p.y) / (TAU / 12.0)).rem_euclid(1.0) - 0.5) * TAU / 12.0;
        let q = p.y.hypot(p.z);
        let d = Vec2::new((a * q).abs() - 0.024, (q - (k - 0.044)).abs() - 0.006);
        d.max(Vec2::ZERO).length() + d.max_element().min(0.0) - 0.003
    }).hem(0.002, 0.010, |p| (0.07..k - 0.026).contains(&p.y.hypot(p.z)));
    rim.add(&disc);
    for i in 0..n {
        let (s, c) = (TAU * (i as f32 + 0.35) / n as f32).sin_cos();
        rim.add(&turned(Vec3::new(deep, 0.055 * c, 0.055 * s), Vec3::X, &[[0.0, 0.012], [0.006, 0.011], [0.018, 0.0095], [0.021, 0.0]], 6));
    }
    let q = k - 0.0675;
    let red = Mesh::lathe(&v(&[[deep + 0.013, q - 0.0025], [deep + 0.0155, q - 0.0015], [deep + 0.0155, q + 0.0015], [deep + 0.013, q + 0.0025]]), 140);
    (rim, red)
}

const CAGE: Cage = Cage {
    axle: AXLE, rear: REAR, nose: 0.150, tail: 3.530,
    high: [0.335, 0.440, 0.600, 0.615], low: [0.285, 0.200, 0.290, 0.480], rail: [0.400, 0.430],
    scuttle: 1.250, wall: 2.430, scuttle_top: [1.190, 0.620, 0.520], wall_top: [2.490, 0.640, 0.690],
    sill: [0.722, 0.190, 0.044], floor: 0.146, tub: [0.300, 0.340], hub: [0.262, 0.302], mass: 90.0,
};

fn legs(w: &[(Mesh, Mesh); 2]) -> [Legs<'_>; 2] {
    let one = |i: usize, axle, x: f32, track, tyre, inner, arms, top| Legs { axle, place: c(x, 0.0, 0.0), track, tyre, inner, arms, top, gas: false, wheel: &w[i].0, nuts: &w[i].1, rim: Finish::Alloy, cap: Finish::Red };
    [one(0, "front", AXLE, 1.390, FRONT_TYRE, 0.430, [0.375, 0.190], 0.490), one(1, "rear", REAR, 1.380, REAR_TYRE, 0.455, [0.420, 0.265], 0.590)]
}

fn works(b: &mut Bench) {
    CAGE.build(b, |x, z| SKIN.side(x, z), |x, y| SKIN.top(x, y));
    let steel = hot();
    b.stage = 1;
    let line = |k: &[[f32; 3]], w: f32, h: f32| beam(&k.iter().map(|p| c(p[0], p[1], p[2])).collect::<Vec<_>>(), w, h);
    // the feet reach past the scuttle: its tube runs forward round them, and the wall is open
    let hoop = line(&[[1.240, -0.620, 0.500], [1.190, -0.462, 0.500], [1.080, -0.452, 0.490], [0.760, -0.452, 0.480], [0.575, -0.400, 0.455], [0.535, -0.250, 0.450], [0.530, 0.0, 0.452], [0.535, 0.250, 0.450], [0.575, 0.400, 0.455], [0.760, 0.452, 0.480], [1.080, 0.452, 0.490], [1.190, 0.462, 0.500], [1.240, 0.620, 0.500]], 0.018, 0.016);
    for p in &mut b.parts {
        match p.name.as_str() {
            "scuttle upper tube" => p.mesh = hoop.clone(),
            "front bulkhead" => p.mesh = std::mem::take(&mut p.mesh).keep(|p| 0.372 - p.x.abs()),
            _ => {}
        }
    }
    b.weld("scuttle leg ~", "front upper tube ~", 0.07, 0.022, 28.0);
    let well = Curve::at_knots(vec![0.0, 0.10, 0.30, 0.50, 0.70, 0.78, 1.0], vec![[1.262, 0.176], [1.215, 0.226], [1.110, 0.291], [0.900, 0.297], [0.690, 0.302], [0.620, 0.330], [0.575, 0.440]]);
    let across = |t: f32| { let u = 2.0 * t - 1.0; let k = ((u.abs() - 0.72) / 0.28).max(0.0); (u.signum() * (0.372 - 0.012 * (1.0 - k)) * (u.abs() / 0.72).min(1.0), k) };
    b.sheet("footwell panel", Mesh::grid(60, 60, |s, t| { let [x, z] = well.at(s); let (y, k) = across(t); let x = x + 0.01 * k; c(x, y, z + k * (0.462 - z).max(0.0)) }), Finish::Under, 1.0, 5.0, &mild());
    b.stage = 1;
    let tube = |b: &mut Bench, n: &str, k: &[[f32; 3]], w: f32, h: f32, kg: f32| b.sheet(n, line(k, w, h), Finish::Under, 1.8, kg, &steel);
    let along = |x: f32, down: f32, out: f32| { let y = SKIN.line(1, x).x + out; [x, y, SKIN.top(x, y) - down] };
    tube(b, "cowl tube", &[[0.505, -0.470, 0.460], [0.494, -0.25, 0.484], [0.492, 0.0, 0.488], [0.494, 0.25, 0.484], [0.505, 0.470, 0.460]], 0.012, 0.014, 2.0);
    tube(b, "screen post ~", &[along(0.520, 0.044, 0.045), along(0.85, 0.036, 0.055), along(1.20, 0.036, 0.055), along(1.45, 0.036, 0.050), along(1.640, 0.044, 0.010)], 0.013, 0.014, 2.6);
    tube(b, "roof bow", &[[1.652, -0.645, 0.803], [1.648, -0.30, 0.838], [1.648, 0.0, 0.846], [1.648, 0.30, 0.838], [1.652, 0.645, 0.803]], 0.020, 0.014, 2.4);
    tube(b, "roof rail ~", &[[1.668, 0.645, 0.803], [2.02, 0.640, 0.816], [2.49, 0.645, 0.735]], 0.016, 0.016, 2.2);
    tube(b, "side post ~", &[[1.765, 0.640, 0.792], [1.790, 0.660, 0.640], [1.800, 0.715, 0.420], [1.800, 0.725, 0.240]], 0.024, 0.014, 2.6);
    tube(b, "deck rail ~", &[[2.53, 0.645, 0.740], [2.93, 0.670, 0.728], [3.23, 0.660, 0.702], [3.545, 0.630, 0.655]], 0.012, 0.012, 1.8);
    b.sheet("nose bar", line(&[[0.110, -0.600, 0.292], [0.092, -0.30, 0.293], [0.086, 0.0, 0.294], [0.092, 0.30, 0.293], [0.110, 0.600, 0.292]], 0.012, 0.014), Finish::Under, 1.8, 3.0, &steel);
    let w = [wheel(&FRONT_TYRE, 0.095, 4), wheel(&REAR_TYRE, 0.139, 5)];
    for l in legs(&w) {
        l.build(b);
    }
    b.lump("steering rack", rod(c(1.060, -0.33, 0.258), c(1.060, 0.33, 0.258), 0.018).with(&rod(c(1.060, 0.33, 0.258), c(1.010, 0.600, 0.250), 0.007)).with(&rod(c(1.060, -0.33, 0.258), c(1.010, -0.600, 0.250), 0.007)), Finish::Alloy, 6.0, "steering rack");
    mill(b, -1.0, 0.298);
}

/// Two people lying side by side with their feet between the front wheels.
fn inside(b: &mut Bench) {
    b.stage = 5;
    // square pads sewn two by two between smooth bolsters
    const PADS: f32 = 0.60;
    let blocks = |s: f32, q: f32| {
        let e = |a: f32| (1.0 - (2.0 * a.fract() - 1.0).abs().powi(9)).max(0.0).sqrt();
        let pads = if q.abs() < PADS { e(s * 8.0) * e((q / PADS + 1.0) * 0.99999) } else { 0.0 };
        let bolster = 0.075 * ease(PADS + 0.02, 0.86, q.abs()) * ease(0.44, 0.60, s) * ease(0.90, 0.80, s);
        0.024 * pads + 0.018 * ease(PADS + 0.01, PADS + 0.08, q.abs()) * ease(0.02, 0.06, s) + bolster
    };
    let spine = [[1.500, 0.190], [1.520, 0.290], [1.600, 0.325], [1.750, 0.300], [1.900, 0.262], [2.000, 0.262], [2.080, 0.350], [2.180, 0.490], [2.275, 0.625], [2.330, 0.700]];
    let (pad, shell) = shell_seat(&spine, |s| 0.262 - 0.040 * ease(0.86, 1.0, s), blocks, |a, w, z| c(a, 0.315 + w, z));
    b.lump("seat ~", pad.with(&shell), Finish::Leather, 12.0, "seat ~");
    let hump = |y: f32| 0.112 * ease(0.150, 0.085, y.abs());
    b.rides("carpet", Mesh::grid(60, 60, |s, t| { let (x, y) = (1.270 + 1.140 * s, -0.690 + 1.38 * t); c(x, y, 0.178 + hump(y)) }), Finish::Carpet, 6.0, "floor");
    b.rides("footwell carpet", {
        let well = Curve::at_knots(vec![0.0, 0.10, 0.30, 0.50, 0.70, 0.78, 1.0], vec![[1.280, 0.186], [1.222, 0.236], [1.112, 0.301], [0.900, 0.307], [0.700, 0.312], [0.632, 0.340], [0.588, 0.436]]);
        Mesh::grid(50, 40, move |s, t| { let [x, z] = well.at(s); c(x, (2.0 * t - 1.0) * 0.360, z) })
    }, Finish::Carpet, 1.2, "footwell panel");
    b.sheet("bulkhead lining", Mesh::grid(20, 60, |s, t| c(2.392 + 0.050 * s, (2.0 * t - 1.0) * (0.70 - 0.08 * s), 0.30 + 0.41 * s)), Finish::Leather, 2.0, 2.0, &grp());
    b.sheet("roof lining", Mesh::grid(24, 60, |s, t| { let x = 1.690 + 0.72 * s; let y = (2.0 * t - 1.0) * 0.600; c(x, y, SKIN.top(x, y.abs()) - 0.060 - 0.02 * s) }), Finish::Lining, 2.0, 1.5, &grp());
    // the sides: down from the opening in front, a shelf under the windows behind
    let wall = |x: f32| {
        let k = ease(1.200, 1.330, x);
        let e = edge(x.max(0.49)) - 0.016;
        let outer = Vec2::new(e, SKIN.top(x, e) - 0.034).lerp(Vec2::new(0.785, 0.478), k);
        let inner = along(&[[0.52, 0.385], [0.80, 0.400], [1.12, 0.440], [1.30, 0.560], [1.45, 0.610], [2.40, 0.625]], x);
        let low = along(&[[0.52, 0.440], [0.62, 0.335], [0.70, 0.306], [1.11, 0.296], [1.22, 0.232], [1.29, 0.184], [2.40, 0.180]], x);
        (outer, inner, low, k)
    };
    b.sheet("side lining ~", Mesh::grid(110, 40, |s, t| {
        let x = 0.545 + 1.840 * s;
        let (o, y, low, k) = wall(x);
        let shoulder = Vec2::new(y, o.y - 0.030 + 0.020 * k);
        let foot = Vec2::new(along(&[[0.52, 0.366], [1.12, 0.366], [1.30, 0.600], [2.40, 0.655]], x), low);
        let p = if t < 0.45 { let u = t / 0.45; o.lerp(shoulder, u) + Vec2::Y * 0.022 * (PI * u).sin() * k } else { let u = (t - 0.45) / 0.55; shoulder.lerp(foot, u) };
        c(x, p.x, p.y)
    }).weld(1e-5), Finish::Leather, 2.5, 3.4, &grp());
    b.rides("elbow pad ~", Mesh::block(Vec3::new(0.085, 0.017, 0.150), 0.016).map(|p| Vec3::new(p.x * (1.0 - 0.35 * (p.z / 0.15).powi(2)), p.y + 0.012 * (1.0 - (p.z / 0.15).powi(2)), p.z)).moved(c(1.580, 0.655, 0.490)), Finish::Leather, 0.6, "side lining ~");
    b.rides("rear side lining ~", Mesh::grid(40, 24, |s, t| { let x = 1.740 + 0.660 * s; let z = 0.480 + (lip(x) - 0.030 - 0.480) * t; sunk(side(x, z, -0.030)) }), Finish::Leather, 1.0, "flank ~");
    b.rides("cowl trim", Mesh::grid(8, 60, |s, t| { let y = (2.0 * t - 1.0) * 0.420; c(0.506 + 0.060 * s, y, SKIN.top(0.506, y.abs()) - 0.026 - 0.040 * s * s) }), Finish::Black, 0.6, "cowl tube");
    panel(b, c(1.340, 0.560, 0.560));
    // the wheel on its pillar, a ball where the two meet
    let axis = Vec3::new(0.0, 0.50, -0.866);
    let hub = c(1.560, 0.315, 0.590);
    let two: Vec<(f32, f32)> = [0.44f32, 0.56, 1.44, 1.56].iter().map(|k| (PI * k, 0.016)).collect();
    helm(b, hub, axis, 0.172, 0.0165, &two, 0.040, Finish::Leather, Finish::Black, c(1.180, 0.315, 0.390), c(1.060, 0.240, 0.268));
    b.inner("steering wheel ball", blob(Vec3::new(0.088, 0.080, 0.088)).turned(Quat::from_rotation_arc(Vec3::Y, axis)).moved(hub - axis * 0.058), Finish::Leather, 0.8, "steering wheel");
    let (h, f) = (hub - axis * 0.095, c(1.000, 0.315, 0.318));
    let run = (h - f).normalize();
    let up = Vec3::X.cross(run).normalize();
    let up = if up.y < 0.0 { -up } else { up };
    b.inner("steering column shroud", Mesh::grid(40, 64, |s, t| {
        let (a, k) = (t * TAU).sin_cos();
        let e = (a.abs().powi(5) + k.abs().powi(5)).powf(-0.2);
        let (w, g) = (0.046 + 0.018 * (1.0 - s), 0.034 + 0.014 * (1.0 - s));
        // a long shallow tray pressed into its upper face
        let tray = 0.007 * ease(0.10, 0.14, s) * ease(0.90, 0.86, s) * ease(0.62, 0.50, (k * e).abs()) * ease(0.0, 0.2, a);
        f.lerp(h, s) + Vec3::X * (w * k * e) + up * (g * a * e - tray)
    }), Finish::Leather, 1.6, "steering wheel");
    b.rides("pedals", [0.205f32, 0.270, 0.335].iter().fold(Mesh::default(), |g, &y| g.with(&boxed(c(0.740, y, 0.372), [0.022, 0.028, 0.005], 0.004)).with(&rod(c(0.735, y, 0.372), c(0.640, y, 0.352), 0.006))), Finish::Alloy, 1.6, "footwell panel");
    b.lump("gear lever", rod(c(1.650, 0.0, 0.285), c(1.620, 0.0, 0.400), 0.006).with(&blob(Vec3::splat(0.022)).moved(c(1.618, 0.0, 0.412))).with(&turned(c(1.650, 0.0, 0.276), Vec3::Y, &[[0.0, 0.050], [0.02, 0.040], [0.05, 0.014], [0.05, 0.0]], 32)), Finish::Black, 1.2, "gear lever");
    b.inner("belt buckle ~", boxed(c(1.960, 0.050, 0.330), [0.010, 0.024, 0.014], 0.005), Finish::Red, 0.2, "seat ~");
}

fn joints(b: &mut Bench) {
    for l in legs(&[(Mesh::default(), Mesh::default()), (Mesh::default(), Mesh::default())]) {
        l.hold(b);
    }
    for (x, y, reach, kn) in [
        ("front body", "middle body", 0.03, 7.0), ("rear body", "middle body", 0.03, 7.0), ("flank ~", "middle body", 0.03, 6.0), ("flank ~", "rear body", 0.03, 6.0),
        ("front body", "front wheel tub ~", 0.09, 6.0), ("rear body", "rear wheel tub ~", 0.09, 6.0), ("front body", "cowl tube", 0.07, 6.0), ("front body", "screen post ~", 0.07, 6.0),
        ("middle body", "sill tube ~", 0.14, 7.0), ("middle body", "roof bow", 0.06, 7.0), ("middle body", "roof rail ~", 0.07, 7.0), ("middle body", "screen post ~", 0.07, 6.0), ("middle body", "side post ~", 0.14, 6.0), ("rear body", "deck rail ~", 0.08, 6.0),
        ("cowl tube", "front upper tube ~", 0.09, 24.0), ("cowl tube", "screen post ~", 0.09, 22.0), ("cowl tube", "scuttle upper tube", 0.08, 24.0), ("scuttle upper tube", "front upper tube ~", 0.09, 24.0), ("screen post ~", "hinge post ~", 0.30, 24.0), ("screen post ~", "roof bow", 0.07, 26.0), ("roof rail ~", "roof bow", 0.06, 26.0), ("roof rail ~", "rear wall upper tube", 0.08, 26.0),
        ("side post ~", "roof rail ~", 0.06, 26.0), ("side post ~", "sill tube ~", 0.06, 28.0), ("deck rail ~", "roof rail ~", 0.09, 22.0), ("deck rail ~", "tail crossmember", 0.24, 18.0),
        ("nose bar", "front lower tube ~", 0.12, 18.0), ("nose bar", "front body", 0.12, 7.0), ("front body", "front upper tube ~", 0.12, 5.0), ("canopy frame lining", "canopy frame", 0.04, 4.0),
        ("bulkhead lining", "engine bulkhead", 0.13, 2.0), ("roof lining", "roof bow", 0.09, 1.5), ("roof lining", "roof rail ~", 0.12, 1.5),
        ("footwell panel", "front bulkhead", 0.08, 6.0), ("footwell panel", "scuttle lower tube", 0.09, 6.0), ("footwell panel", "scuttle upper tube", 0.09, 6.0), ("footwell panel", "front upper tube ~", 0.09, 6.0),
        ("side lining ~", "floor", 0.09, 2.0), ("side lining ~", "scuttle upper tube", 0.12, 2.0), ("side lining ~", "side post ~", 0.14, 2.0),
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
    b.bolt("canopy frame", "roof bow", c(1.625, 0.560, 0.830), 16.0);
    b.bolt("canopy frame", "cowl tube", c(0.500, 0.350, 0.490), 8.0);
    b.bolt("engine lid", "deck rail ~", c(3.490, 0.540, 0.690), 7.0);
    b.bolt_once("engine lid", "rear wall upper tube", c(2.250, 0.0, 0.840), 8.0);
    b.bolt("steering rack", "front lower tube ~", c(1.060, 0.33, 0.235), 12.0);
    b.bolt("engine block", "rear lower tube ~", c(2.690, 0.24, 0.260), 30.0);
    b.bolt("gearbox", "rear lower tube ~", c(3.250, 0.25, 0.310), 30.0);
    b.bolt_once("radiator", "tail crossmember", c(3.560, -0.22, 0.600), 5.0);
    b.bolt_once("radiator", "tail post right", c(3.560, -0.43, 0.560), 5.0);
    b.bolt_once("fuel tank", "rear upper tube left", c(2.690, 0.50, 0.560), 14.0);
    b.bolt_once("fuel tank", "rear lower tube left", c(2.690, 0.50, 0.270), 14.0);
    b.bolt_once("battery", "rear lower tube right", c(2.610, -0.50, 0.260), 8.0);
    b.bolt_once("silencer", "rear lower tube left", c(3.380, 0.34, 0.320), 4.0);
    b.bolt("seat ~", "floor", c(1.610, 0.315, 0.200), 9.0);
    b.bolt("seat ~", "floor", c(1.980, 0.315, 0.190), 9.0);
    b.bolt_once("instrument panel", "side lining left", c(1.340, 0.620, 0.510), 2.0);
    b.bolt_once("gear lever", "floor", c(1.650, 0.0, 0.275), 3.0);
    b.bolt_once("steering column", "footwell panel", c(1.000, 0.315, 0.300), 16.0);
    b.bolt_once("steering column", "scuttle lower tube", c(1.250, 0.260, 0.240), 24.0);
    b.bolt_once("steering column", "scuttle lower tube", c(1.250, 0.370, 0.240), 24.0);
    b.bolt_once("steering column", "scuttle leg left", c(1.210, 0.400, 0.360), 24.0);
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
