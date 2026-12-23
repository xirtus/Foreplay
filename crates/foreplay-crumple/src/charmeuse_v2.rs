// SPDX-License-Identifier: MPL-2.0
//! Charmeuse, second drawing: the same dream of a sixties racer, closer to photographs. The body
//! ends higher ahead of the waist and dips behind it, big round lamps swell out of the tail, the
//! wheels have five laddered spokes, and inside a squared wheel stands before five barrels of cut
//! copper in a crescent of hide. Tub and engine are those of the first (`charmeuse`).

use crate::charmeuse::{self, FRONT_TYRE, REAR_TYRE, net};
use crate::chassis::{Coupe, Mid};
use crate::damask_cabin::Board;
use crate::damask_v2::ring;
use crate::hardtop::Cut;
use crate::kit::{Bench, Car, Finish, Piece, Trim, blob, boxed, rod, turned};
use crate::muscle::Chair;
use crate::rig::Fix;
use crate::shape::{Curve, Mesh, ease, path};
use crate::tailor::*;
use crate::works::{bead, beam, glide, rim_of, smooth_max};
use bevy_math::{Vec2, Vec3};
use std::f32::consts::TAU;

pub const CAR: Car = Car { name: "charmeuse-v2", make, trim: Trim { paint: [0.200, 0.002, 0.006], ..charmeuse::CAR.trim }, ..charmeuse::CAR };

const FORM: Form = Form { skin: body, axle: 1.100, rear: 3.810, tail: 4.590 };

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
    let hollow = 0.068 * ease(1.45, 1.90, x) * ease(3.05, 2.55, x) * (-((z - 0.415) / 0.085).powi(2)).exp();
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
/// Where the painted side ends: high behind the front wheel, low before the rear one.
fn hem(x: f32) -> f32 {
    glide(&[[1.46, 0.262], [1.56, 0.318], [1.70, 0.352], [1.85, 0.338], [2.02, 0.276], [2.20, 0.216], [2.45, 0.184], [2.80, 0.174], [3.44, 0.176]], x)
}
fn door(q: Vec3) -> f32 {
    if q.y < 0.42 { return 1.0; }
    poly(q.x, q.z, &[[1.540, 0.170], [1.505, 0.420], [1.560, 0.640], [1.730, 0.818], [2.300, 0.832], [2.500, 0.832], [2.525, 0.640], [2.500, 0.420], [2.455, 0.170]], 0.022).max(hem(q.x) + 0.006 - q.z)
}
fn sill(q: Vec3) -> f32 {
    if q.y < 0.50 { return 1.0; }
    (1.46 - q.x).max(q.x - 3.44).max(q.z - hem(q.x))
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
    poly(q.x, q.z, &[[2.640, 0.735], [2.740, 0.820], [2.900, 0.872], [3.070, 0.884], [3.135, 0.850], [3.120, 0.780], [3.010, 0.690], [2.870, 0.630], [2.740, 0.640]], 0.045)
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
    let mesh = |p: Vec3| { let q = r(p); ((((q.y / 0.555).abs().powi(4) + ((q.z - 0.668) / 0.118).abs().powi(4)).powf(0.25) - 1.0) * 0.105).max(4.1 - q.x) };
    let eye = |p: Vec3| { let q = r(p); (Vec2::new(q.y - 0.722, q.z - 0.655).length() - 0.128).max(4.0 - q.x) };
    b.sheet("tail panel", fold(tail.drop(mesh).drop(eye), 0.003, 0.016).both(), Finish::Paint, 1.8, 7.0, &carbon());
    b.stage = 8;
    let hole = rim_of(&tail.keep(mesh).both(), 360);
    b.sheet("tail mesh frame", funnel(&hole, hole.iter().sum::<Vec3>() / 360.0, [0.02, 0.05], Vec3::Z, 0.004, 0.030), Finish::Black, 1.5, 0.7, &plastic());
    let inside = |y: f32, z: f32| (y / 0.555).abs().powi(4) + ((z - 0.668) / 0.118).abs().powi(4) < 0.98;
    b.rides("tail mesh", net([-0.55, 0.552], [0.55, 0.784], 0.0110, inside, |y, z| FORM.back(y, z, -0.018)), Finish::Black, 0.9, "tail panel");
    // round lamps deep in a toothed ring
    let hole = rim_of(&tail.keep(eye), 200);
    let mid = hole.iter().sum::<Vec3>() / 200.0;
    let d = Vec3::new(0.30, 0.02, -0.95).normalize();
    b.rides("tail lamp cup ~", funnel(&hole, mid, [0.10, 0.10], -d, 0.004, 0.055), Finish::Black, 0.5, "tail panel");
    let at = mid - d * 0.012;
    let mut crown = turned(at, d, &[[-0.020, 0.100], [0.014, 0.102], [0.022, 0.109], [0.014, 0.118], [-0.030, 0.119]], 100);
    let (u, v) = (d.cross(Vec3::Y).normalize(), d.cross(d.cross(Vec3::Y)).normalize());
    for i in 0..60 {
        let (s, k) = (i as f32 / 60.0 * TAU).sin_cos();
        crown.add(&boxed(at + d * 0.0205 + (u * k + v * s) * 0.109, [0.0030, 0.0030, 0.0030], 0.001));
    }
    b.rides("tail lamp ring ~", crown, Finish::Steel, 0.4, "tail panel");
    // a deep dome of red glass; behind it a bright bowl and two red rings
    b.rides("tail lamp ~", turned(at, d, &[[-0.012, 0.099], [0.012, 0.096], [0.030, 0.082], [0.044, 0.056], [0.051, 0.028], [0.053, 0.0]], 84), Finish::RedLens, 0.4, "tail panel");
    b.rides("tail lamp bowl ~", turned(at, d, &[[0.006, 0.096], [-0.010, 0.080], [-0.022, 0.050], [-0.026, 0.0]], 60), Finish::Silver, 0.2, "tail panel");
    let loop_of = |q: f32, h: f32| bead(&(0..72).map(|i| { let (s, k) = (i as f32 / 72.0 * TAU).sin_cos(); at + d * h + (u * k + v * s) * q }).collect::<Vec<_>>(), 0.0060, 0.0060, true);
    b.rides("tail lamp rings ~", loop_of(0.078, 0.004).with(&loop_of(0.040, -0.006)), Finish::Red, 0.1, "tail panel");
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
        // a dark glossy shield before the screen
        if p.name == "scuttle panel" { p.finish = Finish::Second; }
    }
    b.stage = 5;
    let hole = rim_of(&all.keep(|p| gulp(r(p))), 240);
    let mid = hole.iter().sum::<Vec3>() / 240.0;
    b.sheet("side intake ~", funnel(&hole, mid, [0.12, 0.20], Vec3::new(-0.75, -0.10, -0.65).normalize(), 0.004, 0.130), Finish::Black, 1.5, 0.9, &plastic());
    b.weld("side intake ~", "quarter panel ~", 0.05, 0.06, 3.0);
    let on = |x: f32, z: f32| FORM.side(x, z, 0.0) + Vec3::new(-0.045, 0.0, -0.030);
    b.rides("side intake net ~", net([2.63, 0.620], [3.14, 0.886], 0.0115, |x, z| gulp(Vec3::new(x, 0.8, z)) < -0.006, on), Finish::Black, 0.6, "quarter panel ~");
    // three cuts behind the rear wheel
    let mut gill = Mesh::default();
    for i in 0..3 {
        let x = 4.232 + 0.046 * i as f32;
        let (z0, z1) = (0.462 + 0.016 * i as f32, 0.712 - 0.012 * i as f32);
        gill.add(&bead(&(0..=20).map(|j| { let t = j as f32 / 20.0; FORM.side(x + 0.062 * t - 0.10 * (t * (1.0 - t)), z0 + (z1 - z0) * t, 0.0006) }).collect::<Vec<_>>(), 0.0140, 0.0012, false));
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
    b.sheet("side blade ~", Mesh::grid(60, 8, |s, t| { let x = 1.560 + 1.800 * s; let p = FORM.side(x, 0.190, 0.0); Vec3::new(p.x - 0.060 + 0.095 * t * ease(0.0, 0.08, s) * ease(1.0, 0.92, s), 0.150 + 0.006 * t + 0.052 * (-((x - 1.82) / 0.17).powi(2)).exp(), p.z) }).thick(0.008), Finish::Black, 3.0, 2.4, &carbon());
    b.weld("side blade ~", "sill panel ~", 0.08, 0.05, 4.0);
}

fn wheels(b: &mut Bench) {
    b.stage = 10;
    for (axle, x, t, track, kg) in [("front", FORM.axle, FRONT_TYRE, 1.655f32, [10.0f32, 9.0f32]), ("rear", FORM.rear, REAR_TYRE, 1.640, [13.0, 11.0])] {
        let (half, rr) = (t.wide * 0.47, t.bead);
        let x0 = half - 0.030;
        // five windows wide at the rim, and between them spokes of two bars joined by rungs
        let window = [[0.395f32, -0.120f32], [0.395, 0.120], [0.560, 0.255], [0.790, 0.335], [0.800, -0.335], [0.560, -0.255]].map(|p| [p[0] * rr, p[1] * rr]);
        let turn = |r: f32, a: f32, off: f32| { let s = TAU / 5.0; let v = ((a / s + off).rem_euclid(1.0) - 0.5) * s; (r * v.cos(), r * v.sin()) };
        let shape = [[x0 - 0.036, 0.040], [x0 - 0.030, 0.066], [x0 - 0.012, 0.090], [x0 - 0.004, 0.130], [x0 + 0.006, 0.170], [x0 + 0.012, rr * 0.80], [x0 + 0.004, rr * 0.88], [x0 - 0.004, rr * 0.95]];
        let mut face = dish(&shape, 0.022, |r, a| {
            let (u, v) = turn(r, a, 0.0);
            let (p, q) = turn(r, a, 0.5);
            let rungs = [[0.420f32, 0.500f32], [0.545, 0.625], [0.670, 0.750]].iter().map(|k| square(p, q, [rr * k[0], -rr * 0.052], [rr * k[1], rr * 0.052], 0.004)).fold(f32::MAX, f32::min);
            poly(u, v, &window, 0.016).min(rungs)
        });
        // every window has a raised, rounded frame
        let deep = |r: f32| glide(&shape.map(|p| [p[1], p[0]]), r);
        for i in 0..5 {
            let l: Vec<Vec3> = ring(&window, 0.018, 0.006).iter().map(|p| { let (s, k) = ((i as f32 + 0.5) / 5.0 * TAU).sin_cos(); Vec3::new(deep(p.length()) + 0.002, p.x * s + p.y * k, p.x * k - p.y * s) }).collect();
            face.add(&bead(&l, 0.0058, 0.0058, true));
        }
        let mut hub = turned(Vec3::X * (x0 - 0.036), Vec3::X, &[[0.0, 0.066], [0.018, 0.062], [0.030, 0.052], [0.052, 0.048], [0.058, 0.042], [0.050, 0.034], [0.034, 0.030]], 72);
        for i in 0..36 { let (s, k) = (i as f32 / 36.0 * TAU).sin_cos(); hub.add(&boxed(Vec3::ZERO, [0.010, 0.0016, 0.0016], 0.0005).moved(Vec3::new(x0 + 0.004, 0.0495 * s, 0.0495 * k))); }
        let nut = turned(Vec3::X * (x0 - 0.036), Vec3::X, &[[0.0, 0.034], [0.044, 0.033], [0.050, 0.028], [0.053, 0.014], [0.054, 0.0]], 40);
        shoe(b, axle, &format!("{axle} ~ corner"), c(x, track * 0.5, t.hub), t, (barrel(rr, half).with(&face), Finish::Copper), vec![("hub", hub, Finish::Copper), ("lock nut", nut, Finish::Black)], kg);
    }
}

fn inside(b: &mut Bench) {
    b.stage = 5;
    let m = chassis();
    let tan = Finish::Leather;
    let chair = Chair { wide: 0.240, long: 0.500, tall: 0.600, lean: 0.380, hug: 0.046, pitch: 0.058, across: false, quilt: true, neck: [0.26, 0.20] };
    let front = c(1.830, 0.345, 0.262);
    let [skin, welts] = chair.sew(front);
    let shell = Bucket { front, wide: 0.212, tall: 0.520, lean: 0.210, sewn: Sewn::Along, rest: Rest::None, hug: 0.0, kg: 9.0 };
    bucket_in(b, &shell, 0.140, Some(skin));
    b.inner("seat welts ~", welts, tan, 0.1, "seat ~");
    // the pad for the head is sewn to the wall
    b.rides("head pad ~", Mesh::grid(40, 72, |s, t| {
        let (a, q) = (std::f32::consts::PI * s, t * TAU);
        let (u, v) = (0.125 * a.sin() * q.cos(), 0.060 * a.cos());
        let puff = |k: f32| (k * std::f32::consts::PI).sin().abs();
        let quilt = 0.0045 * (puff((u + v) / 0.040) * puff((u - v) / 0.040)).powf(0.4);
        c(2.545 - (0.036 + quilt) * a.sin() * q.sin(), 0.345 + u, 0.868 + v)
    }), tan, 0.5, "engine bulkhead");
    for x in [1.92, 2.18] {
        for y in [0.22, 0.48] { b.bolt("seat shell ~", "floor tub", c(x, y, 0.155), 8.0); }
    }
    // four belts to one buckle over each quilted seat
    let lap = c(2.205, 0.345, 0.288);
    let mut strap = Mesh::default();
    let mut belt = |l: &[Vec3]| strap.add(&Mesh::sweep(&path(l, 0.012), &crate::kit::ellipse(0.024, 0.0016, 16), true, false, |_| Vec3::X, |_| 1.0)).points.len();
    for s in [-1.0f32, 1.0] {
        belt(&[lap + Vec3::new(0.012 * s, 0.022, 0.0), c(2.338, 0.345 + 0.062 * s, 0.420), c(2.416, 0.345 + 0.070 * s, 0.620), c(2.478, 0.345 + 0.070 * s, 0.772), c(2.560, 0.345 + 0.070 * s, 0.790)]);
    }
    b.rides("harness ~", strap, Finish::Black, 0.8, "seat ~");
    b.rides("harness buckle ~", turned(lap + Vec3::Y * 0.020, Vec3::new(0.0, 0.9, 0.44), &[[0.0, 0.030], [0.012, 0.028], [0.014, 0.0]], 40), Finish::Copper, 0.2, "seat ~");
    b.rides("carpet", Mesh::grid(60, 60, |s, t| { let (x, y) = (1.455 + 1.085 * s, -0.660 + 1.32 * t); c(x, y, m.carpet(x, y) + 0.010) }), Finish::Carpet, 4.0, "floor tub");
    b.rides("rear trim", Mesh::grid(30, 50, |s, t| c(2.545 + 0.045 * s, -0.62 + 1.24 * t, 0.200 + 0.640 * s)), tan, 2.5, "engine bulkhead");
    b.rides("sill trim ~", Mesh::grid(50, 20, |s, t| { let x = 1.53 + 0.98 * s; let y = FORM.side(x, 0.30, 0.0).x; c(x, y - 0.170 + 0.115 * ease(0.4, 1.0, t), 0.160 + 0.125 * ease(0.0, 0.6, t)) }).flipped(), Finish::Black, 1.0, "floor tub");
    // dash: a dark hollow, and over it a crescent of hide that comes round and down at both ends
    let shelf = Curve::new(&[[1.560, 0.768], [1.640, 0.786], [1.690, 0.776], [1.694, 0.740], [1.690, 0.690], [1.676, 0.630], [1.650, 0.596], [1.590, 0.585]]);
    b.sheet("dash", Mesh::grid(50, 110, |s, t| {
        let ([x, z], q) = (shelf.at(shelf.len() * s), 2.0 * t - 1.0);
        c(x + 0.060 * q.powi(4), 0.600 * q, z - 0.004)
    }), Finish::Black, 2.0, 5.0, &carbon());
    let brow = Curve::new(&[[1.556, 0.776], [1.640, 0.799], [1.720, 0.801], [1.752, 0.790], [1.756, 0.774], [1.748, 0.740], [1.742, 0.700], [1.728, 0.650], [1.700, 0.612]]);
    let short = 0.232 / brow.len();
    let hide = |s: f32, q: f32| {
        let down = ease(0.60, 0.97, q.abs()).powf(1.6);
        let [x, z] = brow.at(brow.len() * s * (short + (1.0 - short) * down));
        c(x + 0.070 * q.powi(4), 0.606 * q, z - 0.022 * q.powi(4) * ease(0.70, 0.79, z))
    };
    b.rides("dash hide", Mesh::grid(50, 150, |s, t| hide(s, 2.0 * t - 1.0)).hem(0.003, 0.012, |_| true), tan, 1.6, "dash");
    let lip = |s: f32| (0..=150).map(|i| hide(s, i as f32 / 75.0 - 1.0)).collect::<Vec<_>>();
    b.rides("dash welt", bead(&lip(1.0), 0.0034, 0.0034, false), Finish::Copper, 0.2, "dash");
    let seam = lip(0.90);
    let mut thread = Mesh::default();
    for w in seam.windows(2).step_by(2) { thread.add(&bead(&[w[0] + Vec3::new(0.0, 0.0012, -0.0012), w[1] + Vec3::new(0.0, 0.0012, -0.0012)], 0.0008, 0.0008, false)); }
    b.rides("dash stitching", thread, Finish::White, 0.02, "dash");
    // five clocks stand free in the hollow, each in a barrel of cut copper with a pale face
    let (mut barrels, mut faces, mut marks, mut hands) = (Mesh::default(), Mesh::default(), Mesh::default(), Mesh::default());
    let lean = 0.10f32;
    let toward = Vec3::new(0.0, lean.sin(), -lean.cos());
    let rounds = std::f32::consts::PI;
    for (y, z, q, reads, says) in [
        (0.535f32, 0.700f32, 0.034f32, 0.62f32, &["0", "50", "100"][..]), (0.452, 0.712, 0.036, 0.45, &["0", "4", "8"][..]), (0.362, 0.722, 0.038, 0.70, &["C", "H"][..]),
        (0.245, 0.748, 0.056, 0.0, &["0", "40", "80", "120", "160", "200", "240"][..]), (0.118, 0.722, 0.046, 0.08, &["0", "2", "4", "6", "8"][..]),
    ] {
        let p = c(1.668, y, z);
        let long = 0.140;
        let u = toward.cross(Vec3::X).normalize();
        let n = (q * 420.0).round();
        barrels.add(&Mesh::grid(76, 168, |s, t| {
            let (sn, cs) = (t * TAU).sin_cos();
            // drawn to a point behind, waffled round the waist, milled at the mouth
            let cut = 0.0016 * (((s * 26.0 + t * n) * rounds).sin().abs() * ((s * 26.0 - t * n) * rounds).sin().abs()).sqrt() * ease(0.36, 0.40, s) * ease(0.80, 0.76, s);
            let mill = 0.0012 * (t * TAU * 48.0).cos() * ease(0.84, 0.86, s) * ease(0.97, 0.95, s);
            let waist = q * (0.25 + 0.80 * ease(0.0, 0.38, s).sqrt()) - 0.0016 * (-((s - 0.38) / 0.012).powi(2)).exp() - 0.0016 * (-((s - 0.80) / 0.012).powi(2)).exp();
            p + toward * (long * s) + (Vec3::X * cs + u * sn) * (waist + cut + mill + 0.0030 * ease(0.82, 0.85, s) - 0.0035 * ease(0.96, 1.0, s))
        }));
        let on = Board { o: p + toward * (long - 0.012), lean };
        barrels.add(&on.knob(0.0, 0.0, &[[0.012, q * 1.07], [0.013, q * 1.00], [0.003, q * 0.94], [0.0, q * 0.93]]));
        faces.add(&on.knob(0.0, 0.0, &[[0.0, q * 0.95], [0.0, 0.0]]));
        let ink = Board { o: on.at(0.0, 0.0, 0.0008), lean };
        let ray = |t: f32| { let (s, k) = (-2.3 + 4.6 * t).sin_cos(); Vec2::new(s, k) };
        for i in 0..=36 { let d = ray(i as f32 / 36.0); marks.add(&ink.dash(d * q * if i % 6 == 0 { 0.74 } else { 0.82 }, d * q * 0.89, q * if i % 6 == 0 { 0.026 } else { 0.012 })); }
        for (i, t) in says.iter().enumerate() { marks.add(&ink.says(t, (ray(i as f32 / (says.len() - 1) as f32) * q * 0.57).to_array(), q * 0.17)); }
        let d = ray(reads);
        let top = Board { o: on.at(0.0, 0.0, 0.003), lean };
        hands.add(&top.dash(d * q * -0.2, d * q * 0.80, q * 0.045));
        hands.add(&on.knob(0.0, 0.0, &[[0.0, q * 0.14], [0.004, q * 0.13], [0.0055, 0.0]]));
        barrels.add(&rod(p + toward * 0.07 - Vec3::Y * q * 0.9, p + toward * 0.05 - Vec3::Y * (q + 0.030), 0.0075));
    }
    b.rides("clock barrels", barrels, Finish::Copper, 2.4, "dash");
    b.rides("clock cards", faces, Finish::White, 0.3, "dash");
    b.rides("dial clock marks", marks, Finish::Black, 0.02, "dash");
    b.rides("dial clock hands", hands, Finish::Black, 0.02, "dash");

    // the wheel: squared, flat below, black at the top and hide where the hands lie
    let helm = Board { o: c(1.915, 0.345, 0.690), lean: 0.30 };
    let line = ring(&[[-0.112, -0.142], [0.112, -0.142], [0.170, 0.030], [0.118, 0.142], [-0.118, 0.142], [-0.170, 0.030]], 0.050, 0.005);
    let n = line.len();
    let high = |i: usize| line[i % n].y > 0.066;
    let start = (0..n).find(|i| high(*i) && !high(i + n - 1)).unwrap_or(0);
    let long = (0..n).take_while(|i| high(start + i)).count();
    let part = |from: usize, count: usize| (0..count).map(|i| { let p = line[(from + i) % n]; helm.at(p.x, p.y, 0.0) }).collect::<Vec<_>>();
    let grip = |l: &[Vec3]| Mesh::sweep(l, &crate::kit::ellipse(0.0150, 0.0175, 20), true, false, |_| helm.out(), |_| 1.0);
    b.lump("steering wheel", grip(&part(start + long, n - long + 1)), tan, 1.2, "steering wheel");
    b.inner("wheel crown", grip(&part(start, long + 1)), Finish::Black, 0.5, "steering wheel");
    let mut metal = Mesh::default();
    let collar = |i: usize, m: &mut Mesh| { let (a, z) = (line[i % n], line[(i + 1) % n]); let d = (helm.at(z.x, z.y, 0.0) - helm.at(a.x, a.y, 0.0)).normalize(); m.add(&turned(helm.at(a.x, a.y, 0.0) - d * 0.005, d, &[[0.0, 0.0150], [0.002, 0.0190], [0.008, 0.0190], [0.010, 0.0150]], 32)); };
    collar(start, &mut metal);
    collar(start + long, &mut metal);
    for s in [-1.0f32, 1.0] {
        let foot = (0..n).filter(|i| line[*i].x * s > 0.0).min_by(|a, z| (line[*a].y + 0.116).abs().total_cmp(&(line[*z].y + 0.116).abs())).unwrap_or(0);
        collar(foot, &mut metal);
        // two bars from the hub, spreading into the rim
        for (v, w) in [(0.010f32, 0.034f32), (-0.014, -0.006)] {
            metal.add(&beam(&[helm.at(0.030 * s, v * 0.6, -0.040), helm.at(0.095 * s, v, -0.022), helm.at(0.164 * s, w, 0.0)], 0.0085, 0.0055));
        }
        metal.add(&beam(&[helm.at(0.030 * s, -0.022, -0.042), helm.at(0.070 * s, -0.070, -0.026), helm.at(0.106 * s, -0.128, 0.0)], 0.0070, 0.0050));
        metal.add(&helm.knob(0.074 * s, -0.046, &[[-0.045, 0.012], [-0.020, 0.0150], [-0.010, 0.0150], [-0.008, 0.0125], [-0.008, 0.0]]));
    }
    b.inner("steering wheel spokes", metal, Finish::Copper, 1.0, "steering wheel");
    let barrel_of = Mesh::grid(60, 160, |s, t| {
        let (sn, cs) = (t * TAU).sin_cos();
        let cut = 0.0016 * (((s * 18.0 + t * 20.0) * rounds).sin().abs() * ((s * 18.0 - t * 20.0) * rounds).sin().abs()).sqrt() * ease(0.08, 0.12, s) * ease(0.74, 0.70, s);
        let q = 0.047 + cut + 0.004 * ease(0.78, 0.82, s) - 0.0035 * ease(0.95, 1.0, s);
        helm.at(q * cs, q * sn, -0.110 + 0.112 * s)
    });
    b.inner("wheel hub", barrel_of.with(&helm.knob(0.0, 0.0, &[[-0.110, 0.0], [-0.110, 0.047]])), Finish::Copper, 0.7, "steering wheel");
    b.inner("horn pad", helm.knob(0.0, 0.0, &[[-0.010, 0.0440], [-0.003, 0.0420], [0.000, 0.0360], [0.002, 0.0]]), tan, 0.2, "steering wheel");
    b.inner("wheel badge", helm.slab([0.0, 0.0, 0.0022], [0.0085, 0.0130, 0.0016], 0.0015), Finish::Steel, 0.05, "steering wheel");
    let (root, foot, toe) = (helm.at(0.0, 0.0, -0.105), c(1.530, 0.335, 0.500), c(0.980, 0.280, 0.340));
    let paddles = [-1.0f32, 1.0].iter().fold(Mesh::default(), |m, s| m.with(&beam(&[helm.at(0.050 * s, 0.020, -0.062), helm.at(0.115 * s, 0.030, -0.052), helm.at(0.126 * s, 0.072, -0.050)], 0.0100, 0.0025)));
    b.lump("steering column", rod(root, foot, 0.024).with(&rod(foot, toe, 0.011)), Finish::Black, 5.0, "steering wheel");
    b.inner("paddles", paddles, Finish::Copper, 0.2, "steering wheel");
    b.bolt_once("steering column", "dash", c(1.690, 0.34, 0.610), 7.0);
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
    b.rides("switches", (0..6).fold(Mesh::default(), |m, i| m.with(&turned(c(1.694, -0.180 - 0.045 * i as f32, 0.700), toward, &[[0.0, 0.012], [0.004, 0.012], [0.005, 0.006], [0.024, 0.005], [0.026, 0.0]], 24))), Finish::Copper, 0.3, "dash");
    let vent = |y: f32| turned(c(1.696, y, 0.735), toward, &[[0.0, 0.026], [0.008, 0.028], [0.012, 0.024], [0.004, 0.020], [0.004, 0.0]], 40);
    b.rides("air vents", vent(-0.470).with(&vent(-0.250)).with(&vent(-0.020)), Finish::Copper, 0.4, "dash");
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
    for z in [0.410, 0.600] {
        b.bolt("front door ~", "hinge post ~", FORM.side(1.570, z, -0.030), 22.0);
    }
    b.bolt("front door ~", "lock post ~", FORM.side(2.470, 0.560, -0.030), 18.0);
}

fn make() -> (Vec<Piece>, Vec<Fix>) {
    let mut b = Bench::default();
    let k = cut();
    frame(&mut b);
    charmeuse::works(&mut b, wheels);
    inside(&mut b);
    let s = k.dress(&mut b);
    face(&mut b, &s.nose, &s.all);
    back(&mut b, &s.tail);
    trim(&mut b, &s.all);
    joints(&mut b);
    b.done()
}
