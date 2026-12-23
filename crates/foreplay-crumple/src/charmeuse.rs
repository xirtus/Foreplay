// SPDX-License-Identifier: MPL-2.0
//! Charmeuse: a racer of the sixties dreamt again today. A drop of dark glass between four full
//! wings, a waist under each door, copper wheels, doors that swing up and forward, and a carbon
//! tub with a blown vee-eight breathing out through the tail.

use crate::chassis::{Coupe, Mid, half_shafts, transaxle};
use crate::hardtop::Cut;
use crate::kit::{Bench, Car, Drives, Finish, Piece, Trim, Tyre, blob, boxed, rod, turned};
use crate::rig::Fix;
use crate::shape::{Curve, Mesh, ease, path};
use crate::tailor::*;
use crate::works::{bead, beam, glide, rim_of, smooth_max};
use bevy_math::{Vec2, Vec3};
use std::f32::consts::TAU;

pub const CAR: Car = Car {
    name: "charmeuse",
    trim: Trim { paint: [0.330, 0.004, 0.010], second: [0.010, 0.010, 0.011], metal: 0.45, seats: [0.330, 0.125, 0.034], carpet: [0.030, 0.026, 0.024] },
    weighs: 1350.0,
    drives: Drives { low: true, top_speed: 90.0, to_sixty: 3.4, grip: 1.15, front_drive: 0.0, redline_rpm: 7500.0, drag_area: 0.68, spring: 46_000.0 },
    make,
};

const FORM: Form = Form { skin: body, axle: 1.100, rear: 3.810, tail: 4.590 };
pub(crate) const FRONT_TYRE: Tyre = Tyre { r: 0.342, wide: 0.248, bead: 0.2580, hub: 0.336, blocks: false };
pub(crate) const REAR_TYRE: Tyre = Tyre { r: 0.360, wide: 0.320, bead: 0.2710, hub: 0.353, blocks: false };

fn c(x: f32, y: f32, z: f32) -> Vec3 { FORM.c(x, y, z) }
fn r(p: Vec3) -> Vec3 { FORM.r(p) }

fn sweep(y: f32) -> f32 { 0.200 * (y / 0.92).abs().powf(2.6) }
fn nose(y: f32, z: f32) -> f32 {
    glide(&[[0.12, 0.110], [0.20, 0.085], [0.28, 0.030], [0.325, 0.000], [0.345, 0.002], [0.40, 0.016], [0.50, 0.050], [0.62, 0.110], [0.80, 0.26]], z) + sweep(y)
}
fn tail(y: f32, z: f32) -> f32 {
    let cup = 0.055 * ease(0.52, 0.58, z) * ease(0.850, 0.800, z) * ease(0.72, 0.55, y);
    glide(&[[0.24, 4.080], [0.32, 4.260], [0.40, 4.420], [0.46, 4.510], [0.52, 4.535], [0.60, 4.520], [0.76, 4.520], [0.820, 4.545], [0.870, 4.590], [0.905, 4.585], [0.94, 4.50]], z) - cup - 0.170 * (y / 0.95).abs().powf(2.6)
}
/// One full wing: a long blob whose crest runs at `y0`, `wide` to either side.
fn wing(y: f32, z: f32, y0: f32, wide: f32, top: f32, tall: f32) -> f32 {
    let (a, b) = ((y - y0).abs() / wide, (z - top + tall).max(0.0) / tall);
    ((a.powf(2.3) + b.powf(2.3)).powf(1.0 / 2.3) - 1.0) * wide * 0.92
}
fn dome(x: f32) -> [f32; 2] {
    [glide(&[[1.30, 0.700], [1.42, 0.790], [1.60, 0.900], [1.80, 1.006], [2.00, 1.082], [2.20, 1.124], [2.35, 1.135], [2.60, 1.122], [2.90, 1.072], [3.20, 1.018], [3.60, 0.962], [4.00, 0.918], [4.30, 0.880], [4.60, 0.84]], x),
     glide(&[[1.30, 0.200], [1.40, 0.390], [1.50, 0.500], [1.70, 0.615], [2.00, 0.680], [2.35, 0.695], [2.70, 0.650], [3.00, 0.570], [3.40, 0.450], [3.90, 0.330], [4.30, 0.230], [4.60, 0.16]], x)]
}
fn body(q: Vec3) -> f32 {
    let (x, y, z) = (q.x, q.y, q.z);
    let ends = (nose(y, z) - x).max(x - tail(y, z)) * 0.70;
    // between the wheels the flank is drawn in, with a lip that dies out along the door
    let plan = glide(&[[0.02, 0.790], [0.30, 0.880], [0.70, 0.940], [1.10, 0.958], [1.50, 0.930], [1.90, 0.872], [2.30, 0.845], [2.70, 0.872], [3.10, 0.935], [3.50, 0.982], [3.85, 0.992], [4.20, 0.955], [4.45, 0.900], [4.60, 0.850]], x);
    let hollow = 0.060 * ease(1.45, 1.90, x) * ease(3.05, 2.55, x) * (-((z - 0.415) / 0.085).powi(2)).exp();
    let under = 0.55 * (0.34 - z).max(0.0).powi(2) * 4.0;
    let arch = |a: f32, h: f32| { let d = Vec2::new(x - a, z - 0.33).length(); 0.012 * ease(h + 0.15, h + 0.01, d) };
    let side = y - (plan - hollow - under + arch(FORM.axle, 0.375).max(arch(FORM.rear, 0.390)));
    let lid = glide(&[[0.00, 0.335], [0.15, 0.395], [0.30, 0.455], [0.60, 0.566], [0.90, 0.660], [1.20, 0.735], [1.45, 0.782], [1.70, 0.735], [2.00, 0.660], [2.40, 0.612], [2.80, 0.640], [3.10, 0.730], [3.50, 0.830], [3.90, 0.872], [4.25, 0.868], [4.45, 0.878], [4.60, 0.905]], x);
    let hull = smooth_max(side * 0.95, (z - lid) * 0.93, 0.075);
    // the front wings follow the bow of the nose
    let xs = x - sweep(y) * ease(1.10, 0.10, x);
    let mut d = hull;
    if x < 3.0 {
        let top = glide(&[[0.00, 0.330], [0.08, 0.415], [0.20, 0.510], [0.35, 0.610], [0.55, 0.720], [0.80, 0.832], [1.00, 0.888], [1.15, 0.902], [1.35, 0.886], [1.60, 0.822], [1.85, 0.740], [2.20, 0.640], [2.70, 0.54], [3.0, 0.48]], xs.max(0.0));
        d = smin(d, wing(y, z, 0.700, 0.268 - 0.05 * ease(1.5, 2.3, x) - 0.075 * ease(0.55, 0.0, xs), top, 0.360), 0.090);
    }
    if x > 2.35 {
        let top = glide(&[[2.35, 0.600], [2.55, 0.795], [2.80, 0.890], [3.10, 0.950], [3.45, 0.980], [3.80, 0.980], [4.10, 0.950], [4.35, 0.905], [4.60, 0.865]], x);
        d = smin(d, wing(y, z, glide(&[[2.35, 0.640], [2.80, 0.690], [3.50, 0.715], [4.60, 0.660]], x), 0.268, top, 0.380), 0.050);
    }
    if x > 1.28 && z > 0.45 {
        let [top, wide] = dome(x);
        let (a, b) = (y / wide, (z - 0.68).max(0.0) / (top - 0.68).max(0.05));
        let e = ((a.powf(2.25) + b.powf(2.25)).powf(1.0 / 2.25) - 1.0) * wide.min(0.46) * 0.86;
        d = smin(d, e, 0.022);
    }
    smooth_max(d, ends, 0.022)
}

fn arch(q: Vec3) -> f32 {
    if q.y < 0.58 { return 0.3; }
    let one = |x: f32, z: f32, rad: f32| Vec2::new(q.x - x, (q.z - z).max(0.0)).length() - rad;
    one(FORM.axle, 0.336, 0.378).min(one(FORM.rear, 0.353, 0.394))
}
fn low(x: f32) -> f32 {
    glide(&[[0.0, 0.165], [0.70, 0.150], [1.48, 0.128], [3.40, 0.132], [4.05, 0.240], [4.25, 0.320], [4.42, 0.410], [4.6, 0.44]], x)
}
fn front(q: Vec3) -> f32 {
    if q.x > 0.9 { return 1.0; }
    (q.z - 0.3175).max(q.x - 0.200 - 0.7 * sweep(q.y))
}
fn stern(q: Vec3) -> f32 {
    if q.x < 3.6 { return 1.0; }
    (4.425 - 0.170 * (q.y / 0.95).abs().powf(2.6) - q.x).max(q.z - 0.842)
}
fn hood(q: Vec3) -> f32 {
    if q.z < 0.3175 || q.x > 1.7 { return 1.0; }
    poly(q.x, q.y, &[[-0.05, -0.1], [-0.05, 0.440], [0.50, 0.415], [1.180, 0.470], [1.285, 0.330], [1.310, -0.1]], 0.030)
}
fn scuttle(q: Vec3) -> f32 {
    if q.z < 0.55 || q.x > 1.9 { return 1.0; }
    // follows the foot of the screen round to the doors
    (1.310 - 0.025 * (q.y / 0.33).powi(2) - q.x).max(q.y - 0.585).max(q.x - 1.68).max((1.155 - q.x).max(q.y - 0.9))
}
fn door(q: Vec3) -> f32 {
    if q.y < 0.42 { return 1.0; }
    poly(q.x, q.z, &[[1.530, 0.262], [1.505, 0.420], [1.560, 0.640], [1.730, 0.818], [2.300, 0.832], [2.500, 0.832], [2.525, 0.640], [2.500, 0.420], [2.470, 0.262]], 0.022)
}
fn sill(q: Vec3) -> f32 {
    if q.y < 0.50 { return 1.0; }
    (1.46 - q.x).max(q.x - 3.44).max(q.z - 0.256)
}
fn roof(q: Vec3) -> f32 {
    if q.x < 1.55 || q.x > 3.0 { return 0.3; }
    let line = glide(&[[1.55, 0.822], [2.300, 0.836], [2.500, 0.860], [2.62, 0.945], [2.72, 1.060], [3.0, 1.30]], q.x);
    line - q.z
}
fn oval(q: Vec3) -> f32 {
    if q.z < 0.7 { return 1.0; }
    (Vec2::new((q.x - 4.150) / 0.085, q.y / 0.180).length() - 1.0) * 0.085
}
fn boot(q: Vec3) -> f32 {
    if q.x < 2.7 || q.z < 0.80 { return 1.0; }
    poly(q.x, q.y, &[[2.900, -0.1], [2.870, 0.360], [3.30, 0.420], [3.90, 0.420], [4.320, 0.360], [4.330, -0.1]], 0.030).max(0.006 - oval(q))
}
fn screen(q: Vec3) -> f32 {
    if q.z < 0.74 || q.x > 2.2 || q.x < 1.3 { return 1.0; }
    poly(q.x, q.y, &[[1.432, -0.1], [1.460, 0.300], [1.560, 0.480], [1.700, 0.585], [1.790, 0.585], [2.045, 0.395], [2.075, 0.200], [2.080, -0.1]], 0.030)
}
fn rear(q: Vec3) -> f32 {
    if q.z < 0.84 || q.x < 2.8 { return 1.0; }
    poly(q.x, q.y, &[[2.960, -0.1], [2.960, 0.250], [3.080, 0.290], [3.70, 0.240], [3.980, 0.175], [4.010, -0.1]], 0.040)
}
fn glass(q: Vec3) -> f32 {
    if q.y < 0.25 || q.z < 0.7 { return 1.0; }
    poly(q.x, q.z, &[[1.810, 0.850], [1.990, 0.965], [2.130, 1.040], [2.330, 1.064], [2.560, 1.040], [2.590, 1.000], [2.450, 0.880], [2.370, 0.850]], 0.030)
}
fn none(_: Vec3) -> f32 { 1.0 }
fn holes(q: Vec3) -> f32 { gulp(q).min(oval(q)) }
/// The mouth in the haunch behind the door.
fn gulp(q: Vec3) -> f32 {
    if q.y < 0.45 || q.x > 3.4 { return 1.0; }
    poly(q.x, q.z, &[[2.560, 0.745], [2.700, 0.820], [2.900, 0.868], [3.080, 0.880], [3.130, 0.840], [3.090, 0.750], [2.960, 0.660], [2.840, 0.620], [2.740, 0.655]], 0.035)
}

const PILLAR: [[f32; 3]; 3] = [[1.740, 0.590, 0.830], [1.890, 0.500, 0.945], [2.060, 0.390, 1.050]];

fn cut() -> Cut {
    Cut {
        coupe: Coupe::outline(FORM, [1.420, 2.640], [0.135, 0.820], PILLAR, 2.72, 0.76),
        cell: 0.0095, wide: 1.04, arch, low, nose: front, hood, scuttle, door, sill, roof, deck: none, boot, tail: stern, screen, rear, glass, quarter: holes,
        vent: None, over: Finish::Second, cloth: (carbon, 1.4), bright: false, behind: None, bed: None,
    }
}

fn chassis() -> Mid {
    Mid {
        form: FORM, fore: 1.430, aft: 2.560, floor: 0.135, cowl: [1.500, 0.735], belt: 0.780, hoop: [2.640, 1.065],
        pillar: PILLAR,
        rails: [0.350, 0.400], ends: [0.260, 4.300], deep: 0.060, bone: alloy(), shell: carbon(), mm: 3.0, kg: 1.45, look: Finish::Black, fat: 1.30, tunnel: 0.120, arch: [0.700, 0.735],
    }
}

fn frame(b: &mut Bench) {
    chassis().build(b);
    b.stage = 1;
    let end = FORM.tuck(c(2.060, 0.390, 1.050), 0.030);
    b.sheet("screen header", beam(&[Vec3::new(-end.x, end.y, end.z), c(2.080, -0.20, 1.066), c(2.085, 0.0, 1.074), c(2.080, 0.20, 1.066), end], 0.020, 0.014), Finish::Black, 2.2, 2.0, &carbon());
    b.weld("screen header", "screen pillar ~", 0.05, 0.015, 26.0);
    let rail = |x: f32, z: f32| FORM.tuck(c(x, 0.95, z), 0.036);
    b.sheet("roof rail ~", beam(&[end, rail(2.25, 1.075), rail(2.45, 1.075), rail(2.63, 1.055)], 0.016, 0.016), Finish::Black, 2.2, 1.6, &carbon());
    b.weld("roof rail ~", "screen header", 0.05, 0.02, 22.0);
    b.weld("roof rail ~", "hoop frame", 0.14, 0.03, 24.0);
}

/// A net of little hexagons over a patch given by `on(across, up)`.
pub(crate) fn net(lo: [f32; 2], hi: [f32; 2], cell: f32, inside: impl Fn(f32, f32) -> bool, on: impl Fn(f32, f32) -> Vec3) -> Mesh {
    let mut m = Mesh::default();
    let (nx, ny) = (((hi[0] - lo[0]) / (cell * 1.732)) as usize + 1, ((hi[1] - lo[1]) / (cell * 1.5)) as usize + 1);
    for i in 0..=nx {
        for j in 0..=ny {
            let o = [lo[0] + (i as f32 + if j % 2 == 0 { 0.0 } else { 0.5 }) * cell * 1.732, lo[1] + j as f32 * cell * 1.5];
            if !inside(o[0], o[1]) { continue; }
            // three sides each: the neighbours draw the rest
            let l: Vec<Vec3> = (0..4).map(|k| { let a = (k as f32 + 0.5) / 6.0 * TAU; on(o[0] + cell * a.cos(), o[1] + cell * a.sin()) }).collect();
            m.add(&bead(&l, 0.0022, 0.0018, false));
        }
    }
    m
}

fn face(b: &mut Bench, nose: &Mesh, all: &Mesh) {
    b.stage = 8;
    let mouth = |p: Vec3| { let q = r(p); poly(q.y, q.z, &[[-0.1, 0.176], [0.400, 0.180], [0.445, 0.300], [-0.1, 0.306]], 0.020) };
    let duct = |p: Vec3| { let q = r(p); poly(q.y, q.z, &[[0.480, 0.186], [0.660, 0.200], [0.700, 0.270], [0.640, 0.312], [0.510, 0.306]], 0.026) };
    b.sheet("front bumper cover", fold(nose.drop(mouth).drop(duct), 0.003, 0.018).both(), Finish::Paint, 2.0, 6.5, &carbon());
    let hole = rim_of(&nose.keep(mouth).both(), 300);
    b.sheet("grille surround", funnel(&hole, hole.iter().sum::<Vec3>() / 300.0, [0.03, 0.10], Vec3::NEG_Z, 0.004, 0.075), Finish::Black, 1.5, 0.8, &plastic());
    b.sheet("grille", Mesh::grid(8, 60, |s, t| FORM.front(0.430 * (2.0 * t - 1.0), 0.180 + 0.122 * s, -0.080)), Finish::Black, 2.0, 0.9, &plastic());
    b.rides("grille net", net([-0.41, 0.184], [0.41, 0.302], 0.0100, |_, _| true, |y, z| FORM.front(y.clamp(-0.42, 0.42), z.clamp(0.182, 0.302), -0.060)), Finish::Black, 0.7, "grille");
    let hole = rim_of(&nose.keep(duct), 160);
    b.rides("brake duct ~", funnel(&hole, hole.iter().sum::<Vec3>() / 160.0, [0.25, 0.30], Vec3::NEG_Z, 0.004, 0.160), Finish::Black, 0.7, "front bumper cover");
    b.rides("brake duct vane ~", boxed(FORM.front(0.575, 0.248, -0.050), [0.003, 0.050, 0.040], 0.002), Finish::Black, 0.1, "front bumper cover");
    // a blade along the road, and the painted fangs that stand on it
    let edge = |t: f32, z: f32, off: f32| { let y = 0.930 * t; if y < 0.80 { FORM.front(y, z, off) } else { let u = (y - 0.80) / 0.13; let p = FORM.front(0.80, z, off); let q = FORM.side(0.560, z, off); p.lerp(q, u) } };
    b.sheet("front splitter", Mesh::grid(10, 90, |s, t| { let p = edge(t, 0.170, 0.074 - 0.20 * s); Vec3::new(p.x, 0.142 + 0.004 * s, p.z) }).thick(0.010).both(), Finish::Black, 4.0, 4.5, &carbon());
    b.sheet("front fang ~", Mesh::grid(30, 80, |s, t| {
        // a point beside the mouth, low under the duct, then a wing that stands off the body at the wheel
        let u = 0.462 + 0.538 * t;
        let tall = glide(&[[0.0, 0.030], [0.030, 0.105], [0.065, 0.148], [0.110, 0.120], [0.200, 0.064], [0.320, 0.050], [0.500, 0.066], [0.800, 0.108], [1.0, 0.132]], t);
        let foot = edge(u, 0.170, 0.078);
        let head = edge(u, 0.170 + 0.85 * tall, 0.026 + 0.026 * ease(0.35, 0.75, t));
        let p = foot.lerp(head, s);
        Vec3::new(p.x - 0.010 * (s * (1.0 - s)) * 4.0, 0.150 + tall * s, p.z)
    }).thick(0.006), Finish::Paint, 2.0, 1.4, &carbon());
    b.sheet("front bumper bar", beam(&[c(0.360, -0.62, 0.350), c(0.240, -0.36, 0.330), c(0.205, 0.0, 0.330), c(0.240, 0.36, 0.330), c(0.360, 0.62, 0.350)], 0.022, 0.026), Finish::Under, 2.4, 5.0, &alloy());
    b.sheet("bumper arm ~", beam(&[c(0.250, 0.352, 0.326), c(0.300, 0.350, 0.280), c(0.340, 0.350, 0.230)], 0.014, 0.026), Finish::Under, 2.0, 1.0, &alloy());
    b.rides("nose badge", boxed(FORM.top(0.110, 0.0, 0.002), [0.011, 0.002, 0.018], 0.002), Finish::Steel, 0.05, "hood");
    // a long drop of glass on each wing, two projectors one over the other
    b.stage = 7;
    let drop = |q: Vec3| if q.x > 0.95 || q.z < 0.33 { 1.0 } else { poly(q.y, q.z, &[[0.715, 0.385], [0.800, 0.430], [0.880, 0.535], [0.915, 0.660], [0.880, 0.690], [0.770, 0.640], [0.690, 0.540], [0.680, 0.440]], 0.030) };
    let pan = all.keep(|p| drop(r(p)));
    b.rides("headlamp housing ~", pan.clone().offset(0.0012), Finish::Black, 0.8, "front wing ~");
    for (n, y, z, rad) in [("upper", 0.838f32, 0.607f32, 0.036f32), ("lower", 0.752, 0.480, 0.036)] {
        let p = FORM.front(y, z, 0.004);
        round_lamp(b, &format!("{n} headlamp"), p, Vec3::new(0.18, 0.30, 0.93).normalize(), rad, Finish::Copper, "front wing ~");
    }
    let glow = [[0.700f32, 0.400f32], [0.742, 0.548], [0.800, 0.542], [0.872, 0.560]];
    b.rides("day lamp ~", bead(&path(&glow[1..].iter().map(|p| FORM.front(p[0], p[1], 0.004)).collect::<Vec<_>>(), 0.004), 0.0060, 0.0060, false), Finish::White, 0.1, "front wing ~");
    b.rides("headlamp glass ~", pan.clone().offset(0.013).hem(0.002, 0.012, |_| true), Finish::Pane, 0.9, "front wing ~");
    b.rides("headlamp seal ~", bead(&rim_of(&pan.offset(0.001), 300), 0.0050, 0.0040, true), Finish::Black, 0.1, "front wing ~");
    for (x, y, reach, kn) in [("front bumper cover", "front wing ~", 0.05, 5.0), ("grille surround", "front bumper cover", 0.05, 3.0), ("grille", "grille surround", 0.06, 2.5), ("front splitter", "front bumper cover", 0.08, 4.0), ("front fang ~", "front bumper cover", 0.07, 3.0), ("front fang ~", "front splitter", 0.05, 3.0), ("front bumper cover", "front bumper bar", 0.16, 5.0), ("front bumper bar", "bumper arm ~", 0.06, 14.0), ("bumper arm ~", "front post ~", 0.13, 14.0)] {
        b.weld(x, y, reach, 0.05, kn);
    }
}

fn back(b: &mut Bench, tail: &Mesh) {
    b.stage = 5;
    let mesh = |p: Vec3| { let q = r(p); ((((q.y / 0.560).abs().powi(3) + ((q.z - 0.678) / 0.106).abs().powi(3)).cbrt() - 1.0) * 0.105).max(4.1 - q.x) };
    let eye = |p: Vec3| { let q = r(p); (Vec2::new(q.y - 0.735, q.z - 0.668).length() - 0.108).max(4.0 - q.x) };
    b.sheet("tail panel", fold(tail.drop(mesh).drop(eye), 0.003, 0.016).both(), Finish::Paint, 1.8, 7.0, &carbon());
    b.stage = 8;
    let hole = rim_of(&tail.keep(mesh).both(), 360);
    b.sheet("tail mesh frame", funnel(&hole, hole.iter().sum::<Vec3>() / 360.0, [0.02, 0.05], Vec3::Z, 0.004, 0.030), Finish::Black, 1.5, 0.7, &plastic());
    let inside = |y: f32, z: f32| (y / 0.560).abs().powi(3) + ((z - 0.678) / 0.106).abs().powi(3) < 0.98;
    b.rides("tail mesh", net([-0.56, 0.572], [0.56, 0.784], 0.0110, inside, |y, z| FORM.back(y, z, -0.018)), Finish::Black, 0.9, "tail panel");
    // round lamps deep in a toothed ring
    let hole = rim_of(&tail.keep(eye), 200);
    let mid = hole.iter().sum::<Vec3>() / 200.0;
    let d = Vec3::new(0.30, 0.02, -0.95).normalize();
    b.rides("tail lamp cup ~", funnel(&hole, mid, [0.10, 0.10], -d, 0.004, 0.055), Finish::Black, 0.5, "tail panel");
    let at = mid - d * 0.012;
    let mut ring = turned(at, d, &[[-0.020, 0.084], [0.012, 0.086], [0.018, 0.092], [0.012, 0.099], [-0.030, 0.100]], 90);
    let (u, v) = (d.cross(Vec3::Y).normalize(), d.cross(d.cross(Vec3::Y)).normalize());
    for i in 0..48 {
        let (s, k) = (i as f32 / 48.0 * TAU).sin_cos();
        ring.add(&blob(Vec3::splat(0.0032)).moved(at + d * 0.0175 + (u * k + v * s) * 0.092));
    }
    b.rides("tail lamp ring ~", ring, Finish::Steel, 0.4, "tail panel");
    b.rides("tail lamp ~", turned(at, d, &[[-0.012, 0.083], [0.006, 0.080], [0.018, 0.066], [0.026, 0.040], [0.029, 0.0]], 72), Finish::Red, 0.4, "tail panel");
    b.rides("tail lamp core ~", turned(at + d * 0.028, d, &[[-0.004, 0.030], [0.004, 0.028], [0.008, 0.0]], 40), Finish::Chrome, 0.05, "tail panel");
    b.rides("reversing lamp", boxed(FORM.back(0.0, 0.478, 0.002), [0.060, 0.010, 0.006], 0.004), Finish::White, 0.1, "tail panel");
    b.sheet("rear bumper bar", beam(&[c(4.330, -0.62, 0.500), c(4.420, -0.34, 0.500), c(4.440, 0.0, 0.500), c(4.420, 0.34, 0.500), c(4.330, 0.62, 0.500)], 0.022, 0.028), Finish::Under, 2.4, 6.0, &alloy());
    b.sheet("rear bumper arm ~", beam(&[c(4.310, 0.390, 0.440), c(4.400, 0.380, 0.495)], 0.016, 0.024), Finish::Under, 2.0, 0.8, &alloy());
    // air led up and out under the tail, between four fins
    b.sheet("diffuser", Mesh::grid(40, 60, |s, t| c(3.960 + 0.470 * s, 0.620 * (2.0 * t - 1.0), 0.140 + 0.210 * s.powf(1.5))).thick(0.006), Finish::Black, 3.0, 4.0, &carbon());
    for (n, y) in [("inner", 0.330f32), ("outer", 0.520)] {
        b.rides(&format!("{n} diffuser fin ~"), Mesh::grid(20, 12, |s, t| { let x = 4.020 + 0.480 * s; let top = 0.142 + 0.210 * ((x - 3.960) / 0.470).clamp(0.0, 1.05).powf(1.5); c(x + 0.03 * t, y + 0.012 * s, top - t * (0.030 + 0.150 * s)) }).thick(0.006), Finish::Black, 0.5, "diffuser");
    }
    for (x, y, reach, kn) in [("tail panel", "quarter panel ~", 0.05, 7.0), ("tail mesh frame", "tail panel", 0.05, 3.0), ("tail panel", "rear bumper bar", 0.11, 6.0), ("rear bumper arm ~", "tail crossmember", 0.11, 14.0), ("rear bumper arm ~", "rear bumper bar", 0.07, 14.0), ("diffuser", "rear lower rail ~", 0.20, 5.0), ("diffuser", "tail panel", 0.16, 4.0)] {
        b.weld(x, y, reach, 0.06, kn);
    }
}

fn trim(b: &mut Bench, all: &Mesh) {
    // the deep mouths behind the doors are holes, not windows
    b.parts.retain(|p| !["quarter glass", "belt strip", "roof gutter"].iter().any(|n| p.name.starts_with(n)));
    for p in &mut b.parts {
        // the casings end under a roll of hide below the glass
        if p.name.starts_with("door casing") { p.mesh = std::mem::take(&mut p.mesh).keep(|p| p.y - 0.748); }
        if p.name.starts_with("sill panel") { p.finish = Finish::Black; }
    }
    b.stage = 5;
    let hole = rim_of(&all.keep(|p| gulp(r(p))), 240);
    let mid = hole.iter().sum::<Vec3>() / 240.0;
    b.sheet("side intake ~", funnel(&hole, mid, [0.12, 0.20], Vec3::new(-0.75, -0.10, -0.65).normalize(), 0.004, 0.130), Finish::Black, 1.5, 0.9, &plastic());
    b.weld("side intake ~", "quarter panel ~", 0.05, 0.06, 3.0);
    let on = |x: f32, z: f32| FORM.side(x, z, 0.0) + Vec3::new(-0.045, 0.0, -0.030);
    b.rides("side intake net ~", net([2.56, 0.625], [3.13, 0.880], 0.0115, |x, z| gulp(Vec3::new(x, 0.8, z)) < -0.006, on), Finish::Black, 0.6, "quarter panel ~");
    // three cuts behind the rear wheel
    let mut gill = Mesh::default();
    for i in 0..3 {
        let x = 4.255 + 0.045 * i as f32;
        let (z0, z1) = (0.520 + 0.012 * i as f32, 0.690 - 0.020 * i as f32);
        gill.add(&bead(&(0..=20).map(|j| { let t = j as f32 / 20.0; FORM.side(x + 0.050 * t - 0.05 * (t * (1.0 - t)), z0 + (z1 - z0) * t, 0.0006) }).collect::<Vec<_>>(), 0.0130, 0.0012, false));
    }
    b.rides("rear gills ~", gill, Finish::Black, 0.2, "quarter panel ~");
    b.stage = 9;
    // both pipes end in one copper ring on the spine
    let hole = rim_of(&all.keep(|p| oval(r(p))).both(), 240);
    let mid = hole.iter().sum::<Vec3>() / 240.0;
    b.sheet("exhaust well", funnel(&hole, mid, [0.12, 0.12], Vec3::new(0.0, -0.96, 0.28), 0.002, 0.090), Finish::Black, 1.5, 0.6, &alloy());
    b.weld("exhaust well", "boot lid", 0.05, 0.05, 4.0);
    b.rides("exhaust ring", bead(&hole, 0.0070, 0.0060, true), Finish::Copper, 0.5, "boot lid");
    b.rides("engine lid rib ~", line(&(0..=40).map(|i| { let x = 3.02 + 0.92 * i as f32 / 40.0; FORM.top(x, 0.150 - 0.030 * i as f32 / 40.0, 0.003) }).collect::<Vec<_>>(), 0.0040, 0.0050), Finish::Black, 0.2, "rear window");
    let cap = FORM.top(1.060, 0.0, 0.0);
    b.rides("filler cap", turned(cap, Vec3::new(0.0, 0.96, 0.27), &[[-0.004, 0.044], [0.006, 0.043], [0.009, 0.036], [0.006, 0.033], [0.007, 0.0]], 60), Finish::Copper, 0.3, "hood");
    b.stage = 7;
    let foot = FORM.top(1.480, 0.10, 0.010);
    wipers(b, &[[[0.06, 0.0], [-0.44, 0.120]]], |y, h| {
        let x = 1.462 + 0.60 * h + 0.20 * (y / 0.5).powi(2);
        let p = FORM.top(x, y.abs(), 0.010);
        Vec3::new(y, p.y, p.z)
    }, "scuttle panel");
    b.rides("wiper cowl", boxed(foot - Vec3::new(0.10, 0.016, 0.0), [0.10, 0.006, 0.020], 0.005), Finish::Black, 0.2, "scuttle panel");
    b.stage = 6;
    b.rides("door roll ~", bead(&(0..=50).map(|i| { let x = 1.690 + 0.770 * i as f32 / 50.0; FORM.side(x, 0.752, 0.0) - Vec3::X * 0.062 }).collect::<Vec<_>>(), 0.016, 0.018, false), Finish::Leather, 0.5, "front door ~");
    // copper bullets on bent stalks
    let foot = FORM.side(1.745, 0.800, -0.004);
    let m = Vec3::new(0.905, 0.945, FORM.axle - 1.930);
    b.rides("mirror stalk ~", Mesh::tube(&path(&[foot, foot + Vec3::new(0.080, 0.110, -0.020), m + Vec3::new(-0.070, 0.004, 0.030), m], 0.008), 0.0085, 14), Finish::Black, 0.4, "front door ~");
    b.rides("door mirror ~", turned(m - Vec3::Z * 0.055, Vec3::Z, &[[-0.004, 0.054], [0.002, 0.060], [0.030, 0.062], [0.070, 0.054], [0.110, 0.034], [0.140, 0.010], [0.143, 0.0]], 60), Finish::Copper, 0.6, "front door ~");
    b.rides("mirror glass ~", turned(m - Vec3::Z * 0.0535, Vec3::NEG_Z, &[[0.0, 0.055], [0.002, 0.052], [0.002, 0.0]], 48), Finish::Mirror, 0.1, "front door ~");
    b.rides("door latch ~", boxed(FORM.side(2.440, 0.690, 0.0005), [0.002, 0.010, 0.040], 0.002), Finish::Black, 0.1, "front door ~");
    // the wing under the sill
    b.stage = 5;
    b.sheet("side blade ~", Mesh::grid(60, 8, |s, t| { let x = 1.560 + 1.800 * s; let p = FORM.side(x, 0.190, 0.0); Vec3::new(p.x - 0.060 + 0.095 * t * ease(0.0, 0.08, s) * ease(1.0, 0.92, s), 0.150 + 0.006 * t, p.z) }).thick(0.008), Finish::Black, 3.0, 2.4, &carbon());
    b.weld("side blade ~", "sill panel ~", 0.08, 0.05, 4.0);
}

fn wheels(b: &mut Bench) {
    b.stage = 10;
    for (axle, x, t, track, kg) in [("front", FORM.axle, FRONT_TYRE, 1.655f32, [10.0f32, 9.0f32]), ("rear", FORM.rear, REAR_TYRE, 1.640, [13.0, 11.0])] {
        let (half, rr) = (t.wide * 0.47, t.bead);
        let x0 = half - 0.030;
        let sector = |a: f32, off: f32| { let s = TAU / 6.0; ((a / s + off).rem_euclid(1.0) - 0.5) * s };
        // six windows with a forked spoke between each two
        let face = dish(&[[x0 - 0.020, 0.040], [x0 - 0.014, 0.062], [x0 + 0.002, 0.090], [x0 + 0.004, 0.130], [x0 + 0.010, 0.170], [x0 + 0.014, rr * 0.80], [x0 + 0.004, rr * 0.88], [x0 - 0.004, rr * 0.95]], 0.022, |r, a| {
            let s = sector(a, 0.0);
            let wide = 0.80 * r - 0.018;
            let window = square(r, r * s, [rr * 0.480, -1.0], [rr * 0.820, 1.0], 0.0).max((r * s).abs() - wide * 0.60);
            let f = sector(a, 0.5);
            let slit = square(r, r * f, [rr * 0.400, -0.0085], [rr * 0.545, 0.0085], 0.004).min(square(r, r * f, [rr * 0.600, -0.0085], [rr * 0.740, 0.0085], 0.004));
            smooth_max(window, window - 0.001, 0.010).min(slit)
        });
        let hub = turned(Vec3::X * (x0 - 0.024), Vec3::X, &[[0.0, 0.060], [0.016, 0.056], [0.026, 0.046], [0.044, 0.042], [0.048, 0.036], [0.040, 0.030], [0.030, 0.026]], 6 * 12);
        let nut = turned(Vec3::X * (x0 - 0.024), Vec3::X, &[[0.0, 0.031], [0.044, 0.030], [0.046, 0.022], [0.030, 0.018], [0.030, 0.0]], 6);
        shoe(b, axle, &format!("{axle} ~ corner"), c(x, track * 0.5, t.hub), t, (barrel(rr, half).with(&face), Finish::Copper), vec![("hub", hub, Finish::Copper), ("lock nut", nut, Finish::Black)], kg);
    }
}

pub(crate) fn works(b: &mut Bench, wheels: fn(&mut Bench)) {
    let m = chassis();
    m.legs(b, [1.655, 1.640], [FRONT_TYRE.hub, REAR_TYRE.hub], [0.190, 0.180]);
    wheels(b);
    b.stage = 4;
    let size = 0.90;
    let crank = c(3.290, 0.0, 0.330);
    let o = |x: f32, y: f32, z: f32| c(3.290 + x * size, y * size, 0.330 + z * size);
    motor(b, |d| crank + d * size, 0.68, &["fan", "cooling compressor", "air cleaner"], |n, f| match n { "engine block" | "cylinder head left" | "cylinder head right" => Finish::Alloy, "rocker cover left" | "rocker cover right" => Finish::Copper, "inlet manifold" => Finish::Black, _ => f });
    // the blower lies in the vee with a ribbed cooler on top and a snout for the belt
    let mut blower = boxed(o(0.0, 0.0, 0.335), [0.110, 0.055, 0.210], 0.022);
    for i in 0..15 { blower.add(&boxed(o(-0.21 + 0.030 * i as f32, 0.0, 0.392), [0.098, 0.010, 0.0032], 0.002)); }
    blower.add(&turned(o(-0.22, 0.0, 0.325), Vec3::Z, &[[0.0, 0.045], [0.10, 0.038], [0.105, 0.055], [0.140, 0.055], [0.143, 0.0]], 40));
    b.lump("blower", blower, Finish::Alloy, 16.0, "engine");
    b.lump("throttle body", turned(o(0.225, 0.0, 0.325), Vec3::NEG_Z, &[[0.0, 0.0], [0.0, 0.055], [0.070, 0.052], [0.075, 0.060], [0.110, 0.060], [0.112, 0.050], [0.060, 0.046]], 40), Finish::Black, 2.5, "engine");
    for s in [1.0f32, -1.0] {
        b.inner(if s > 0.0 { "air pipe left" } else { "air pipe right" }, Mesh::tube(&path(&[o(0.35, 0.02 * s, 0.325), o(0.42, 0.20 * s, 0.36), o(0.20, 0.45 * s, 0.42), o(-0.05, 0.56 * s, 0.44)], 0.015), 0.034, 20), Finish::Black, 0.9, "engine");
    }
    transaxle(b, c(3.575, 0.0, 0.330), 1.0, 0.62, 58.0);
    half_shafts(b, c(FORM.rear, 0.150, 0.330), c(FORM.rear, 0.660, REAR_TYRE.hub));
    b.bolt("engine block", "engine cradle front", c(3.100, 0.100, 0.200), 42.0);
    b.bolt_once("gearbox", "engine cradle rear", c(4.050, 0.0, 0.235), 42.0);
    b.lump("silencer", silencer(c(4.130, -0.260, 0.520), c(4.130, 0.260, 0.520), 0.085, 0.070), Finish::Steel, 12.0, "exhaust");
    b.bolt("silencer", "rear upper rail ~", c(4.130, 0.330, 0.530), 7.0);
    b.lump("exhaust pipe ~", Mesh::tube(&path(&[c(3.560, 0.235, 0.400), c(3.70, 0.290, 0.420), c(3.90, 0.300, 0.470), c(4.08, 0.200, 0.520)], 0.012), 0.028, 18), Finish::Steel, 2.6, "exhaust");
    let up = FORM.top(4.150, 0.075, -0.012);
    b.lump("exhaust tip ~", tip(&[c(4.130, 0.080, 0.560), c(4.120, 0.078, 0.700), c(4.150, 0.075, up.y)], 0.046), Finish::Copper, 1.4, "exhaust");
    // fuel in the tub behind the seats
    b.lump("fuel tank", boxed(c(2.780, 0.0, 0.330), [0.320, 0.150, 0.095], 0.03), Finish::Black, 58.0, "fuel tank");
    for y in [-0.24, 0.24] {
        b.bolt_once("fuel tank", "engine bulkhead", c(2.640, y, 0.330), 11.0);
        b.bolt_once("fuel tank", "engine cradle front", c(2.860, y, 0.190), 9.0);
    }
    radiator(b, c(0.480, 0.0, 0.330), [0.310, 0.110], 0.45, 10.0);
    b.bolt("radiator", "front lower rail ~", c(0.440, 0.310, 0.230), 5.0);
    b.bolt("radiator", "front upper rail ~", c(0.520, 0.310, 0.410), 5.0);
    b.rides("radiator fan ~", turned(c(0.525, 0.150, 0.330), Vec3::NEG_Z, &[[0.0, 0.100], [0.03, 0.100], [0.03, 0.093], [0.004, 0.093], [0.004, 0.030], [0.05, 0.030], [0.05, 0.0]], 40), Finish::Black, 1.8, "radiator");
    b.inner("coolant pipe ~", Mesh::tube(&path(&[c(0.54, 0.25, 0.25), c(1.00, 0.19, 0.170), c(1.42, 0.070, 0.120), c(2.54, 0.070, 0.120), c(2.90, 0.11, 0.17), c(3.00, 0.12, 0.40)], 0.02), 0.018, 12), Finish::Alloy, 1.8, "engine");
    // inboard dampers in plain sight under the hood
    servo(b, c(1.440, 0.300, 0.500));
    for y in [0.25, 0.35] { b.bolt_once("brake servo", "front bulkhead", c(1.452, y, 0.500), 9.0); }
    battery(b, c(1.290, -0.300, 0.420), 9.0);
    for y in [-0.35, -0.26] { b.bolt_once("battery", "front bulkhead", c(1.440, y, 0.420), 8.0); }
    b.sheet("front boot tub", Mesh::grid(40, 50, |s, t| {
        let (p, q) = (s * 2.0 - 1.0, t * 2.0 - 1.0);
        let wall = |v: f32| ((v.abs() - 0.78) / 0.22).clamp(0.0, 1.0);
        let up = wall(p).max(wall(q));
        let k = |v: f32| (v.abs() / 0.78).min(1.0 + 0.10 * up) * v.signum();
        c(0.900 + 0.210 * k(p), 0.300 * k(q), 0.330 + 0.130 * up)
    }), Finish::Carpet, 1.5, 2.5, &carbon());
    b.weld("front boot tub", "front upper rail ~", 0.12, 0.06, 4.0);
}

fn inside(b: &mut Bench) {
    b.stage = 5;
    let m = chassis();
    let tan = Finish::Leather;
    bucket(b, &Bucket { front: c(1.830, 0.345, 0.250), wide: 0.240, tall: 0.500, lean: 0.235, sewn: Sewn::Quilt, rest: Rest::Whole, hug: 0.060, kg: 9.0 }, 0.140);
    for x in [1.92, 2.18] {
        for y in [0.22, 0.48] { b.bolt("seat shell ~", "floor tub", c(x, y, 0.155), 8.0); }
    }
    // four belts to one buckle over each quilted seat
    let lap = c(2.110, 0.345, 0.295);
    let mut strap = Mesh::default();
    let mut belt = |l: &[Vec3]| strap.add(&Mesh::sweep(&path(l, 0.012), &crate::kit::ellipse(0.024, 0.0016, 16), true, false, |_| Vec3::X, |_| 1.0)).points.len();
    for s in [-1.0f32, 1.0] {
        belt(&[lap + Vec3::new(0.012 * s, 0.022, 0.0), c(2.235, 0.345 + 0.070 * s, 0.450), c(2.345, 0.345 + 0.085 * s, 0.670), c(2.440, 0.345 + 0.080 * s, 0.740)]);
    }
    b.rides("harness ~", strap, Finish::Black, 0.8, "seat ~");
    b.rides("harness buckle ~", turned(lap + Vec3::Y * 0.020, Vec3::new(0.0, 0.9, 0.44), &[[0.0, 0.030], [0.012, 0.028], [0.014, 0.0]], 40), Finish::Copper, 0.2, "seat ~");
    b.rides("carpet", Mesh::grid(60, 60, |s, t| { let (x, y) = (1.455 + 1.085 * s, -0.660 + 1.32 * t); c(x, y, m.carpet(x, y) + 0.010) }), Finish::Carpet, 4.0, "floor tub");
    b.rides("rear trim", Mesh::grid(30, 50, |s, t| c(2.545 + 0.045 * s, -0.62 + 1.24 * t, 0.200 + 0.640 * s)), tan, 2.5, "engine bulkhead");
    b.rides("sill trim ~", Mesh::grid(50, 20, |s, t| { let x = 1.53 + 0.98 * s; let y = FORM.side(x, 0.30, 0.0).x; c(x, y - 0.170 + 0.115 * ease(0.4, 1.0, t), 0.160 + 0.125 * ease(0.0, 0.6, t)) }).flipped(), Finish::Black, 1.0, "floor tub");
    // dash: a slim wing of black cloth over a tan one
    let shelf = Curve::new(&[[1.560, 0.770], [1.620, 0.790], [1.700, 0.790], [1.748, 0.772], [1.760, 0.745], [1.745, 0.715], [1.715, 0.690], [1.690, 0.640], [1.660, 0.600], [1.600, 0.585]]);
    let sheet = |from: f32, to: f32, out: f32| Mesh::grid(40, 110, |s, t| {
        let [x, z] = shelf.at(shelf.len() * (from + (to - from) * s));
        let q = 2.0 * t - 1.0;
        // drawn thin toward the doors
        let thin = 1.0 - 0.45 * q.abs().powi(3);
        c(x + out + 0.075 * q.powi(4), 0.600 * q, 0.752 + (z - 0.752) * thin)
    });
    b.sheet("dash", sheet(0.0, 1.0, 0.0), Finish::Black, 2.0, 5.0, &carbon());
    b.rides("dash hide", sheet(0.33, 0.72, 0.003).hem(0.002, 0.004, |_| true), tan, 1.2, "dash");
    b.rides("dash stitching", bead(&(0..=110).map(|j| { let q = j as f32 / 55.0 - 1.0; let [x, z] = shelf.at(shelf.len() * 0.345); c(x + 0.0045 + 0.075 * q.powi(4), 0.598 * q, 0.7535 + (z - 0.752) * (1.0 - 0.45 * q.abs().powi(3))) }).collect::<Vec<_>>(), 0.0018, 0.0018, false), Finish::Copper, 0.05, "dash");
    // five clocks, each in a barrel of cut copper
    let toward = Vec3::new(0.0, 0.10, -0.995).normalize();
    let clocks = [(0.345f32, 0.768f32, 0.050f32, 0.10f32), (0.455, 0.748, 0.037, 0.55), (0.235, 0.748, 0.037, 0.45), (0.542, 0.732, 0.030, 0.62), (0.150, 0.732, 0.030, 0.72)];
    let mut pods = Mesh::default();
    for (y, z, q, _) in clocks {
        let p = c(1.690, y, z);
        let long = 0.092;
        pods.add(&Mesh::grid(60, 144, |s, t| {
            let (sn, cs) = (t * TAU).sin_cos();
            // a waffle cut into the barrel, a milled bezel in front
            let n = (q * 260.0).round();
            let cut = 0.0011 * (((s * 22.0 + t * n) * std::f32::consts::PI).sin().abs() * ((s * 22.0 - t * n) * std::f32::consts::PI).sin().abs()).sqrt() * ease(0.05, 0.10, s) * ease(0.86, 0.80, s);
            let rad = q * (0.62 + 0.50 * ease(0.0, 0.45, s)) + cut + 0.0030 * ease(0.86, 0.88, s) - 0.0040 * ease(0.96, 1.0, s);
            let u = toward.cross(Vec3::X).normalize();
            p + toward * (long * s) + (Vec3::X * cs + u * sn) * rad
        }));
    }
    b.rides("clock barrels", pods, Finish::Copper, 2.0, "dash");
    dials(b, "clocks", &clocks.map(|(y, z, q, reads)| Dial { at: c(1.690, y, z) + toward * 0.086, r: q * 1.02, reads }), toward, Finish::Copper, 0.004, "dash");
    helm(b, &Helm { at: c(1.905, 0.345, 0.690), axis: Vec3::new(0.0, 0.30, -0.95), r: 0.172, grip: 0.0165, spokes: &[1.60, -1.60], broad: 0.020, slot: false, flat: 0.16, rim: tan, arms: Finish::Copper, pad: 0.044 }, c(1.530, 0.335, 0.500), c(0.980, 0.280, 0.340));
    b.bolt_once("steering column", "dash", c(1.700, 0.34, 0.610), 7.0);
    b.bolt_once("steering column", "front bulkhead", c(1.460, 0.33, 0.480), 6.0);
    b.weld("dash", "scuttle upper beam", 0.20, 0.12, 5.0);
    // a bridge of hide over a bare copper linkage
    let bridge = Curve::new(&[[1.900, 0.520], [1.960, 0.530], [2.080, 0.518], [2.300, 0.490], [2.480, 0.480]]);
    b.rides("console", Mesh::grid(50, 40, |s, t| {
        let [x, z] = bridge.at(bridge.len() * s);
        let a = t * TAU;
        let e = |v: f32| v.signum() * v.abs().powf(0.55);
        let end = 1.0 - 0.6 * ease(0.06, 0.0, s);
        c(x, 0.062 * e(a.cos()) * end * (1.0 + 0.25 * s), z + 0.016 * e(a.sin()) * end)
    }), tan, 2.0, "floor tub");
    let mut link = Mesh::default();
    for (y, z) in [(-0.030f32, 0.412f32), (0.030, 0.412), (0.0, 0.440)] {
        link.add(&rod(c(1.960, y, z), c(2.500, y, z - 0.020), 0.0055));
        for x in [1.990f32, 2.120, 2.300] { link.add(&blob(Vec3::splat(0.0115)).moved(c(x, y, z - (x - 1.96) * 0.037))); }
    }
    link.add(&rod(c(1.990, -0.030, 0.411), c(1.990, 0.030, 0.411), 0.006));
    link.add(&turned(c(1.990, 0.0, 0.340), Vec3::Y, &[[0.0, 0.040], [0.010, 0.040], [0.016, 0.022], [0.060, 0.016], [0.100, 0.020], [0.104, 0.0]], 40));
    b.rides("gear linkage", link, Finish::Copper, 1.6, "floor tub");
    b.rides("linkage spring", Mesh::tube(&(0..=160).map(|i| { let t = i as f32 / 160.0; let (s, k) = (t * TAU * 9.0).sin_cos(); c(2.150 + 0.110 * t, 0.013 * k, 0.392 + 0.013 * s) }).collect::<Vec<_>>(), 0.0020, 8), Finish::Copper, 0.1, "floor tub");
    b.rides("lever ring", turned(c(1.990, 0.0, 0.545), Vec3::Y, &[[0.0, 0.040], [0.004, 0.036], [0.004, 0.024], [0.0, 0.020]], 48), Finish::Copper, 0.1, "floor tub");
    stick(b, c(1.990, 0.0, 0.440), 0.200, (0.026, Finish::Copper), false, "floor tub");
    b.rides("console foot", boxed(c(2.470, 0.0, 0.405), [0.070, 0.085, 0.040], 0.020), tan, 1.0, "floor tub");
    b.rides("switches", (0..6).fold(Mesh::default(), |m, i| m.with(&turned(c(1.744, -0.180 - 0.045 * i as f32, 0.722), toward, &[[0.0, 0.012], [0.004, 0.012], [0.005, 0.006], [0.024, 0.005], [0.026, 0.0]], 24))), Finish::Copper, 0.3, "dash");
    let vent = |y: f32| turned(c(1.752, y, 0.745), toward, &[[0.0, 0.026], [0.008, 0.028], [0.012, 0.024], [0.004, 0.020], [0.004, 0.0]], 40);
    b.rides("air vents", vent(-0.520).with(&vent(-0.090)).with(&vent(0.050)), Finish::Copper, 0.4, "dash");
    pedals(b, c(1.610, 0.260, 0.260), 3, 0.085, "front bulkhead");
    b.lump("heater box", boxed(c(1.340, 0.02, 0.560), [0.150, 0.065, 0.062], 0.02), Finish::Black, 6.0, "heater box");
    for y in [0.12, -0.08] { b.bolt_once("heater box", "front bulkhead", c(1.455, y, 0.560), 6.0); }
    b.rides("mirror", boxed(c(2.030, 0.0, 1.000), [0.090, 0.022, 0.009], 0.008).with(&rod(c(2.040, 0.0, 1.010), c(2.070, 0.0, 1.060), 0.006)), Finish::Copper, 0.3, "screen header");
    b.rides("mirror face", boxed(c(2.0395, 0.0, 1.000), [0.084, 0.017, 0.001], 0.001), Finish::Mirror, 0.05, "screen header");
}

fn joints(b: &mut Bench) {
    for (x, y, reach, kn) in [
        ("front wing ~", "scuttle panel", 0.05, 5.0), ("front wing ~", "hinge post ~", 0.16, 8.0), ("front wing ~", "front wheel tub ~", 0.05, 6.0), ("scuttle panel", "scuttle upper beam", 0.16, 6.0),
        ("quarter panel ~", "roof", 0.05, 8.0), ("quarter panel ~", "lock post ~", 0.17, 8.0), ("quarter panel ~", "rear wheel tub ~", 0.05, 6.0), ("quarter panel ~", "rear upper rail ~", 0.35, 6.0),
        ("roof", "roof rail ~", 0.07, 8.0), ("roof", "hoop frame", 0.10, 7.0), ("roof", "screen header", 0.07, 7.0),
        ("sill panel ~", "main rail ~", 0.13, 6.0), ("sill panel ~", "quarter panel ~", 0.04, 5.0), ("sill panel ~", "front wing ~", 0.04, 5.0),
        ("door casing ~", "front door ~", 0.08, 2.5), ("door beam ~", "front door ~", 0.09, 9.0), ("window lift ~", "front door ~", 0.08, 7.0), ("hood frame", "hood", 0.03, 3.0), ("boot lid frame", "boot lid", 0.03, 3.0),
    ] {
        b.weld(x, y, reach, 0.05, kn);
    }
    for (x, y, reach) in [("windscreen", "screen header", 0.09), ("windscreen", "scuttle panel", 0.07), ("windscreen", "screen pillar ~", 0.09), ("rear window", "boot lid", 0.05)] {
        b.weld(x, y, reach, 0.05, 2.5);
    }
    b.weld("front door glass ~", "window lift ~", 0.19, 0.10, 2.5);
    b.bolt("hood frame", "scuttle panel", FORM.top(1.250, 0.30, -0.025), 12.0);
    b.bolt("hood frame", "front bumper cover", FORM.top(0.140, 0.300, -0.030), 7.0);
    b.bolt("boot lid frame", "roof", FORM.top(2.880, 0.26, -0.020), 12.0);
    b.bolt("boot lid frame", "tail panel", FORM.top(4.300, 0.30, -0.030), 7.0);
    for z in [0.340, 0.600] {
        b.bolt("front door ~", "hinge post ~", FORM.side(1.570, z, -0.030), 22.0);
    }
    b.bolt("front door ~", "lock post ~", FORM.side(2.470, 0.560, -0.030), 18.0);
}

fn make() -> (Vec<Piece>, Vec<Fix>) {
    let mut b = Bench::default();
    let k = cut();
    frame(&mut b);
    works(&mut b, wheels);
    inside(&mut b);
    let s = k.dress(&mut b);
    face(&mut b, &s.nose, &s.all);
    back(&mut b, &s.tail);
    trim(&mut b, &s.all);
    joints(&mut b);
    b.done()
}
