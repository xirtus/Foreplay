// SPDX-License-Identifier: MPL-2.0
//! Damask: a wedge of the early eighties in bare brushed steel, with doors that go up like wings.
//! Stainless panels hang on a plastic tub, the tub sits on a steel backbone that forks round the
//! wheels at both ends, and a light alloy vee-six hangs out behind the rear axle.

use crate::chassis::{Mid, half_shafts, transaxle, vee_six};
use crate::kit::{Bench, Car, Drives, Finish, Piece, Trim, Tyre, boxed, laminated, rod, toughened, turned};
use crate::rig::Fix;
use crate::shape::{Curve, Mesh, ease, path};
use crate::tailor::*;
use crate::works::{beam, bead, glide, smooth_max};
use bevy_math::{Vec2, Vec3};
use std::f32::consts::TAU;

pub const CAR: Car = Car {
    name: "damask",
    trim: Trim { paint: [0.55, 0.55, 0.54], second: [0.02; 3], metal: 1.0, seats: [0.20, 0.20, 0.205], carpet: [0.12, 0.12, 0.125] },
    weighs: 1235.0,
    drives: Drives { low: true, top_speed: 58.0, to_sixty: 8.8, grip: 0.95, front_drive: 0.0, redline_rpm: 6500.0, drag_area: 0.66, spring: 30_000.0 },
    make,
};

const FORM: Form = Form { skin: body, axle: 0.925, rear: 3.333, tail: 4.267 };
const AXLE: f32 = FORM.axle;
const REAR: f32 = FORM.rear;
const FRONT_TYRE: Tyre = Tyre { r: 0.300, wide: 0.195, bead: 0.1810, hub: 0.291, blocks: false };
const REAR_TYRE: Tyre = Tyre { r: 0.331, wide: 0.235, bead: 0.1935, hub: 0.322, blocks: false };

fn c(x: f32, y: f32, z: f32) -> Vec3 { FORM.c(x, y, z) }
fn r(p: Vec3) -> Vec3 { FORM.r(p) }

/// Face, bumper and chin.
fn nose(y: f32, z: f32) -> f32 {
    glide(&[[0.19, 0.150], [0.245, 0.120], [0.300, 0.105], [0.330, 0.100], [0.385, 0.040], [0.420, 0.012], [0.470, 0.000], [0.550, 0.004], [0.572, 0.020], [0.580, 0.052], [0.640, 0.120], [0.700, 0.205], [0.78, 0.33]], z) + 0.130 * (y / 0.90).powf(2.8)
}

fn tail(y: f32, z: f32) -> f32 {
    glide(&[[0.24, 4.04], [0.33, 4.13], [0.40, 4.225], [0.44, 4.258], [0.57, 4.267], [0.600, 4.245], [0.612, 4.205], [0.74, 4.150], [0.87, 4.095], [0.95, 4.05]], z) - 0.055 * (y / 0.90).powf(2.4)
}

/// Height of hood, screen, roof and the slope behind it.
fn crown(x: f32, y: f32) -> f32 {
    let k = (y / 0.80).abs();
    let hood = glide(&[[0.10, 0.668], [0.25, 0.708], [0.60, 0.752], [1.00, 0.795], [1.30, 0.826], [1.45, 0.840], [1.70, 0.848]], x) - 0.022 * k.powf(2.6);
    let screen = 0.836 + (x - 1.385 - 0.150 * k.powf(2.2)) / 2.18;
    let roof = glide(&[[1.90, 1.080], [2.05, 1.116], [2.20, 1.133], [2.45, 1.140], [2.70, 1.134], [2.90, 1.112], [3.10, 1.078], [3.60, 0.976], [4.00, 0.893], [4.12, 0.866], [4.30, 0.82]], x) - 0.020 * (y / 0.5).abs().powf(2.4);
    smin(hood.max(screen), roof, 0.030)
}

const WAIST: f32 = 0.592;

fn flank(x: f32, z: f32) -> f32 {
    let side = glide(&[[0.15, 0.815], [0.24, 0.850], [0.330, 0.866], [0.45, 0.900], [0.560, 0.923], [0.588, 0.9275], [0.600, 0.9275], [0.640, 0.921], [0.74, 0.906], [0.800, 0.893], [0.822, 0.884], [0.838, 0.868], [0.862, 0.840], [0.95, 0.735], [1.05, 0.610], [1.10, 0.545], [1.16, 0.460]], z);
    let lip = |u: f32, h: f32, k: f32| { let d = Vec2::new(x - u, z - h).length(); k * ease(k * 0.0 + 0.500, 0.385, d) };
    side - 0.030 * ease(1.1, 0.05, x) - 0.014 * ease(3.5, 4.2, x) + lip(AXLE, 0.290, 0.016) + lip(REAR, 0.310, 0.020)
}

fn body(q: Vec3) -> f32 {
    let ends = (nose(q.y, q.z) - q.x).max(q.x - tail(q.y, q.z)) * 0.80;
    let side = q.y - flank(q.x, q.z);
    let top = (q.z - crown(q.x, q.y)) * 0.90;
    let over = smooth_max(side, top, if q.x < 1.9 { 0.050 } else { 0.034 });
    smooth_max(over, ends, 0.030)
}


const GAP: f32 = 0.0026;

fn arch(p: Vec3) -> f32 {
    let q = r(p);
    if q.y < 0.60 { return 0.3; }
    let one = |x: f32, z: f32, rad: f32| { let d = Vec2::new(q.x - x, (q.z - z).max(0.0) * 0.985); d.length() - rad };
    one(AXLE, 0.288, 0.368).min(one(REAR, 0.312, 0.374))
}

/// What is black below the steel: bumpers wrapped round both ends, and a skirt between them.
fn front_black(p: Vec3) -> f32 {
    let q = r(p);
    if q.x > 0.8 { return 1.0; }
    (q.z - 0.5745).max(q.x - 0.262 - 0.10 * (q.z - 0.42).max(0.0))
}
fn rear_black(p: Vec3) -> f32 {
    let q = r(p);
    if q.x < 3.5 { return 1.0; }
    (q.z - 0.6060).max(4.020 + 0.06 * (q.z - 0.40) - q.x)
}
fn skirt(p: Vec3) -> f32 {
    let q = r(p);
    q.z - glide(&[[0.20, 0.432], [0.30, 0.408], [0.60, 0.332], [1.20, 0.322], [2.90, 0.322], [3.60, 0.330], [3.80, 0.352], [4.00, 0.384], [4.25, 0.42]], q.x)
}

fn hood(p: Vec3) -> f32 {
    let q = r(p);
    if q.z < 0.62 || q.x > 1.8 { 1.0 } else { poly(q.x, q.y, &[[0.262, -0.1], [0.262, 0.40], [0.292, 0.742], [1.462, 0.752], [1.392, 0.45], [1.372, -0.1]], 0.008) }
}

fn door(p: Vec3) -> f32 {
    let q = r(p);
    if q.y < 0.20 { return 1.0; }
    poly(q.x, q.z, &[[1.675, 0.20], [1.675, 0.322], [1.498, 0.838], [1.604, 0.872], [2.105, 1.107], [2.135, 1.30], [2.800, 1.30], [2.822, 1.08], [2.875, 0.82], [2.520, 0.322], [2.520, 0.20]], 0.006).max(0.232 - q.y)
}
fn door_window(p: Vec3) -> f32 {
    let q = r(p);
    if q.y < 0.40 || q.z < 0.8 { 1.0 } else { poly(q.x, q.z, &[[1.655, 0.850], [2.110, 1.062], [2.170, 1.076], [2.690, 1.074], [2.735, 0.900], [2.722, 0.850]], 0.012) }
}
fn quarter_window(p: Vec3) -> f32 {
    let q = r(p);
    if q.y < 0.40 || q.z < 0.8 { 1.0 } else { poly(q.x, q.z, &[[3.045, 1.046], [3.110, 1.040], [3.680, 0.918], [3.795, 0.862], [3.800, 0.850], [3.100, 0.850]], 0.012) }
}
fn quarter_vent(p: Vec3) -> f32 {
    let q = r(p);
    if q.y < 0.40 || q.z < 0.8 { 1.0 } else { poly(q.x, q.z, &[[2.905, 1.062], [2.970, 1.054], [3.020, 0.850], [2.950, 0.850]], 0.008) }
}
/// Seen from above, with the bow of the screen taken out.
fn screen(p: Vec3) -> f32 {
    let q = r(p);
    if q.z < 0.80 || q.x > 2.3 { return 1.0; }
    poly(q.x - 0.150 * (q.y / 0.80).powf(2.2), q.y, &[[1.402, -0.1], [1.402, 0.735], [2.008, 0.462], [2.008, -0.1]], 0.012)
}
/// The well between the sails, over rear window and engine.
fn well(p: Vec3) -> f32 {
    let q = r(p);
    if q.z < 0.8 { 1.0 } else { poly(q.x, q.y, &[[2.950, -0.1], [2.950, 0.445], [3.600, 0.612], [4.030, 0.728], [4.030, -0.1]], 0.010) }
}
fn face(p: Vec3) -> f32 {
    let q = r(p);
    if q.x > 0.45 { 1.0 } else { square(q.y, q.z, [-0.785, 0.597], [0.785, 0.692], 0.010) }
}
fn tail_face(p: Vec3) -> f32 {
    let q = r(p);
    if q.x < 3.9 { 1.0 } else { square(q.y, q.z, [-0.785, 0.650], [0.785, 0.812], 0.012) }
}

fn panels(b: &mut Bench) {
    let steel = stainless();
    let skin = FORM.half(0.0088, 0.185, 1.16, 0.96).drop(arch);
    let (black, bright) = skin.cut(|p| front_black(p).min(rear_black(p)).min(skirt(p)));
    let x = |p: Vec3| r(p).x;
    let y = |p: Vec3| r(p).y;
    let body = bright.drop(|p| door(p) - GAP).drop(screen).drop(well);
    // nose, wings and quarters, each a sheet of its own
    b.stage = 7;
    let split = |p: Vec3| { let q = r(p); q.x - 0.276 - 0.040 * (q.y / 0.80).powi(4) };
    let ahead = body.keep(|p| x(p) - 2.0);
    b.sheet("nose panel", fold(ahead.keep(|p| split(p) + GAP).drop(face).drop(|p| hood(p) - GAP), 0.0018, 0.012).both(), Finish::Brushed, 1.0, 4.5, &steel);
    let wing = ahead.keep(|p| GAP - split(p)).drop(|p| hood(p) - GAP);
    let cowl = |p: Vec3| (y(p) - 0.752).max(1.30 - x(p)).max(p.y - 0.864);
    b.sheet("front wing ~", fold(wing.drop(cowl).keep(|p| 0.70 - y(p)).drop(|p| 0.862 - p.y), 0.0018, 0.013), Finish::Brushed, 1.0, 8.0, &steel);
    b.sheet("scuttle panel", fold(wing.keep(cowl), 0.0018, 0.012).both(), Finish::Black, 1.5, 2.5, &plastic());
    b.stage = 9;
    let lid = bright.keep(|p| hood(p) + GAP);
    b.sheet("hood", fold(lid.clone(), 0.0018, 0.012).both(), Finish::Brushed, 1.0, 11.0, &steel);
    b.sheet("hood frame", fold(lid.offset(-0.018).keep(|p| {
        let q = r(p);
        let brace = ((q.y - 0.62 * ((q.x - 0.84) / 0.55).abs()).abs() - 0.035).min((q.x - 0.84).abs() - 0.04);
        (-(hood(p) + 0.075)).min(brace).max(hood(p) + 0.014)
    }), 0.004, 0.006).both(), Finish::Under, 0.9, 4.0, &mild());
    // two creases pressed along it
    let press = |y: f32| line(&(0..=60).map(|i| FORM.top(0.30 + 1.05 * i as f32 / 60.0, y + 0.06 * (1.0 - i as f32 / 60.0), 0.0004)).collect::<Vec<_>>(), 0.0030, 0.0012);
    b.rides("hood crease ~", press(0.50), Finish::Brushed, 0.05, "hood");

    b.stage = 5;
    let top = body.keep(|p| 0.862 - p.y).keep(|p| x(p) - 2.95);
    let roof = top.keep(|p| (y(p) - 0.44).min(x(p) - 2.60));
    b.sheet("roof", fold(roof, 0.0018, 0.010).both(), Finish::Brushed, 1.0, 5.0, &steel);
    let behind = bright.drop(|p| door(p) - GAP).keep(|p| 2.45 - x(p)).drop(well);
    let tail_split = |p: Vec3| { let q = r(p); 4.045 - 0.050 * (q.y / 0.90).powi(4) - q.x };
    let quarter = behind.keep(|p| (0.44 - y(p)).max(-tail_split(p) + GAP)).drop(quarter_window).drop(quarter_vent);
    b.sheet("quarter panel ~", fold(quarter, 0.0018, 0.012), Finish::Brushed, 1.0, 13.0, &steel);
    b.sheet("tail panel", fold(behind.keep(|p| tail_split(p) + GAP).drop(tail_face), 0.0018, 0.012).both(), Finish::Brushed, 1.0, 5.0, &steel);
    glaze(b, "quarter glass ~", bright.keep(quarter_window), "quarter panel ~", 4.0, 3.2, &toughened(), (Finish::Black, 0.0065));
    let vent = |z0: f32, z1: f32, xa: f32, xb: f32, lean: f32, n: usize| {
        let mut m = Mesh::default();
        for i in 0..n {
            let t = (i as f32 + 0.5) / n as f32;
            let l: Vec<Vec3> = (0..=12).map(|k| { let z = z0 + (z1 - z0) * k as f32 / 12.0; FORM.side(xa + (xb - xa) * t + lean * (z1 - z), z, -0.003) }).collect();
            m.add(&bead(&l, 0.0040, 0.0060, false));
        }
        m
    };
    b.rides("quarter vent ~", bright.keep(quarter_vent).offset(-0.012).with(&vent(0.853, 1.052, 2.912, 2.968, 0.24, 4)), Finish::Black, 0.7, "quarter panel ~");
    b.rides("quarter slats ~", vent(0.852, 0.885, 3.690, 3.795, 0.0, 6), Finish::Black, 0.3, "quarter panel ~");

    // the doors, glass and all, up to the middle of the roof
    b.stage = 6;
    let leaf = bright.keep(|p| door(p) + GAP);
    let frame = |p: Vec3| door_window(p);
    b.sheet("door ~", fold(leaf.drop(frame), 0.0018, 0.020), Finish::Brushed, 1.0, 14.0, &steel);
    glaze(b, "door glass ~", leaf.keep(frame), "door ~", 4.0, 5.5, &toughened(), (Finish::Black, 0.0070));
    let lining = leaf.clone().offset(-0.040).keep(|p| door(p) + 0.030).drop(|p| door_window(p) - 0.016);
    b.sheet("door casing ~", lining.clone().map(|p| {
        // an arm rest, and a pocket under it
        let q = r(p);
        let rest = 0.050 * ease(0.560, 0.585, q.z) * ease(0.660, 0.640, q.z) * ease(1.72, 1.84, q.x) * ease(2.62, 2.50, q.x);
        Vec3::new(p.x - rest, p.y, p.z)
    }).hem(0.004, 0.012, |_| true), Finish::Leather, 2.0, 5.5, &plastic());
    b.sheet("door beam ~", beam(&[FORM.side(1.72, 0.47, -0.060), FORM.side(2.10, 0.47, -0.060), FORM.side(2.52, 0.47, -0.060)], 0.016, 0.040), Finish::Under, 2.0, 6.0, &hot());
    b.rides("door pull ~", Mesh::tube(&path(&[FORM.side(1.98, 0.700, -0.045), FORM.side(2.10, 0.715, -0.085), FORM.side(2.22, 0.700, -0.045)], 0.008), 0.009, 14), Finish::Black, 0.2, "door casing ~");
    // the little window one pays tolls through
    let toll = [[1.985, 0.852], [2.225, 0.955], [2.300, 0.968], [2.480, 0.968], [2.525, 0.940], [2.590, 0.852]];
    let ring: Vec<Vec3> = path(&toll.map(|p| Vec3::new(p[0], p[1], 0.0)), 0.012).iter().map(|p| FORM.side(p.x, p.y, 0.001)).collect();
    b.rides("toll window frame ~", bead(&ring, 0.0045, 0.0055, false), Finish::Black, 0.4, "door ~");
    let m = FORM.side(1.700, 0.868, 0.085);
    b.rides("mirror ~", boxed(m, [0.082, 0.050, 0.042], 0.030).with(&boxed(m - Vec3::new(0.070, 0.026, 0.0), [0.040, 0.016, 0.030], 0.012)), Finish::Black, 1.0, "door ~");
    b.rides("mirror glass ~", boxed(m - Vec3::Z * 0.0425, [0.068, 0.038, 0.0015], 0.001), Finish::Mirror, 0.1, "door ~");
    b.rides("door handle ~", boxed(FORM.side(2.440, 0.562, 0.001), [0.004, 0.015, 0.052], 0.003), Finish::Black, 0.2, "door ~");
    b.rides("door lock ~", turned(FORM.side(2.690, 0.735, -0.001), Vec3::X, &[[0.0, 0.012], [0.003, 0.011], [0.004, 0.0]], 28), Finish::Steel, 0.05, "door ~");

    // a black line round the waist hides where the panels meet the tub
    for (stage, n, on, a, z) in [(7, "front waist line ~", "front wing ~", 0.300f32, 1.578f32), (6, "door waist line ~", "door ~", 1.588, 2.700), (5, "rear waist line ~", "quarter panel ~", 2.712, 4.005)] {
        b.stage = stage;
        let mut m = Mesh::default();
        let mut run: Vec<Vec3> = vec![];
        for i in 0..=((z - a) / 0.008) as usize {
            let p = FORM.side(a + 0.008 * i as f32, WAIST, 0.0010);
            if arch(p) > 0.012 { run.push(p) } else if run.len() > 2 { m.add(&bead(&run, 0.0034, 0.0125, false)); run.clear() } else { run.clear() }
        }
        if run.len() > 2 { m.add(&bead(&run, 0.0034, 0.0125, false)); }
        b.rides(n, m, Finish::Black, 0.4, on);
    }

    // black work
    b.stage = 8;
    let soft = plastic();
    let bumper = |f: fn(Vec3) -> f32, z0: f32| black.keep(f).keep(|p| z0 - p.y);
    b.sheet("front bumper", fold(bumper(front_black, 0.395).offset(0.0015), 0.002, 0.016).both(), Finish::Black, 4.0, 9.0, &soft);
    b.sheet("front valance", fold(black.keep(|p| x(p) - 0.80).drop(|p| front_black(p).max(0.392 - p.y)), 0.002, 0.010).both(), Finish::Black, 3.0, 3.5, &soft);
    b.sheet("sill cover ~", fold(black.keep(|p| (1.0 - x(p)).max(x(p) - 3.32)), 0.002, 0.012), Finish::Black, 2.5, 3.0, &soft);
    b.sheet("rear bumper", fold(bumper(rear_black, 0.410).offset(0.0015), 0.002, 0.016).both(), Finish::Black, 4.0, 9.0, &soft);
    b.sheet("rear valance", fold(black.keep(|p| 3.45 - x(p)).drop(|p| rear_black(p).max(0.407 - p.y)), 0.002, 0.010).both(), Finish::Black, 3.0, 3.5, &soft);
    let groove = |rear: bool, z: f32| (0..=80).map(|i| { let y = -0.80 + 1.60 * i as f32 / 80.0; if rear { FORM.back(y, z, 0.0025) } else { FORM.front(y, z, 0.0025) } }).collect::<Vec<_>>();
    b.rides("front bumper line", bead(&groove(false, 0.452), 0.003, 0.0035, false), Finish::Steel, 0.1, "front bumper");
    b.rides("rear bumper line", bead(&groove(true, 0.462), 0.003, 0.0035, false), Finish::Steel, 0.1, "rear bumper");
    b.sheet("front bumper bar", beam(&[c(0.150, -0.62, 0.490), c(0.080, -0.36, 0.490), c(0.066, 0.0, 0.490), c(0.080, 0.36, 0.490), c(0.150, 0.62, 0.490)], 0.024, 0.042), Finish::Under, 2.0, 9.0, &hot());
    b.sheet("rear bumper bar", beam(&[c(4.150, -0.60, 0.505), c(4.190, -0.36, 0.505), c(4.198, 0.0, 0.505), c(4.190, 0.36, 0.505), c(4.150, 0.60, 0.505)], 0.024, 0.042), Finish::Under, 2.0, 9.0, &hot());
    let chip = |y0: f32, y1: f32, z0: f32, z1: f32| black.keep(|p| square(r(p).y, p.y, [y0, z0], [y1, z1], 0.004).max(x(p) - 0.5)).offset(0.0035).hem(0.002, 0.004, |_| true);
    b.rides("front turn lamp ~", chip(0.520, 0.690, 0.492, 0.532), Finish::Amber, 0.2, "front bumper");
    let mark = |x0: f32, x1: f32, z: f32| bright.keep(|p| square(x(p), p.y, [x0, z - 0.013], [x1, z + 0.013], 0.004).max(0.7 - y(p))).offset(0.0055).hem(0.002, 0.005, |_| true);
    b.rides("front side marker ~", mark(0.345, 0.520, 0.560), Finish::Amber, 0.1, "front wing ~");
    b.rides("rear side marker ~", mark(3.800, 3.970, 0.616), Finish::Red, 0.1, "quarter panel ~");

    ends(b, &bright);
    // over the engine: window, slats, and a lid with a grille in it
    b.stage = 9;
    let deck = bright.keep(|p| well(p) + 0.004);
    let glass = deck.keep(|p| x(p) - 3.520).offset(-0.075).keep(|p| y(p) - 0.440);
    glaze(b, "rear window", glass.both(), "roof hoop panel", 4.0, 7.0, &toughened(), (Finish::Rubber, 0.0070));
    b.sheet("engine lid", deck.keep(|p| 3.500 - x(p)).offset(-0.012).hem(0.003, 0.016, |p| p.x > 1e-4).both(), Finish::Black, 3.0, 8.0, &grp());
    let mut grid = Mesh::default();
    for i in 0..22 {
        let x = 3.690 + 0.0135 * i as f32;
        grid.add(&line(&(0..=40).map(|k| FORM.top(x, 0.32 - 0.64 * k as f32 / 40.0, -0.006)).collect::<Vec<_>>(), 0.0032, 0.0050));
    }
    b.rides("engine lid grille", grid, Finish::Black, 1.0, "engine lid");
    let wide = |x: f32| glide(&[[2.95, 0.440], [3.60, 0.607], [4.03, 0.723]], x);
    let slat = slats(5, 0.030, |a, t| { let x = 2.965 + 0.660 * a; FORM.top(x, wide(x) * (1.0 - 2.0 * t) * 0.996, -0.012) }, Vec3::Y);
    b.sheet("rear slats", slat, Finish::Black, 2.0, 6.0, &alloy());
    b.sheet("slat rail ~", beam(&(0..=6).map(|i| { let x = 2.960 + 0.68 * i as f32 / 6.0; FORM.top(x, wide(x) - 0.020, -0.040) }).collect::<Vec<_>>(), 0.008, 0.012), Finish::Black, 1.5, 1.0, &alloy());
    b.stage = 5;
    // the tub under roof and well, which carries the glass
    b.sheet("roof hoop panel", bright.keep(|p| (y(p) - 0.60).max(2.60 - x(p)).max(x(p) - 3.62)).offset(-0.060).keep(|p| 0.90 - p.y).drop(|p| (y(p) - 0.395).max(2.985 - x(p)).max(x(p) - 3.48)).hem(0.003, 0.012, |p| p.x > 1e-4).both(), Finish::Black, 3.0, 5.0, &grp());
    glaze(b, "windscreen", bright.keep(screen).both(), "scuttle panel", 6.0, 14.0, &laminated(), (Finish::Black, 0.0100));
    wipers(b, &[[[0.42, 0.012], [-0.02, 0.060]], [[-0.20, 0.012], [-0.60, 0.085]]], |y, h| {
        let x = 1.395 + 0.150 * (y / 0.80f32).abs().powf(2.2) + 0.63 * h;
        let p = FORM.top(x, y.abs(), 0.006);
        Vec3::new(y, p.y, p.z)
    }, "scuttle panel");
}

fn ends(b: &mut Bench, bright: &Mesh) {
    let y = |p: Vec3| r(p).y;
    let soft = plastic();
    b.stage = 8;
    let set = bright.keep(|p| face(p) + 0.001);
    let mid = |z: f32, off: f32, a: f32| (0..=60).map(|i| FORM.front(a * (2.0 * i as f32 / 60.0 - 1.0), z, off)).collect::<Vec<_>>();
    b.sheet("grille", set.keep(|p| y(p) - 0.440).offset(-0.030).hem(0.002, 0.004, |p| p.x > 1e-4).both(), Finish::Black, 2.5, 1.2, &soft);
    let mut bars = Mesh::default();
    for i in 0..8 {
        bars.add(&bead(&mid(0.6045 + 0.0113 * i as f32, -0.006, 0.436), 0.0085, 0.0028, false));
    }
    b.rides("grille bars", bars, Finish::Black, 0.8, "grille");
    let cell = |p: Vec3, k: usize| square(y(p), p.y, [[0.452, 0.604], [0.622, 0.604]][k], [[0.606, 0.686], [0.778, 0.686]][k], 0.008);
    let surround = set.keep(|p| 0.440 - y(p)).offset(-0.006);
    b.sheet("lamp frame ~", surround.drop(|p| cell(p, 0).min(cell(p, 1))).hem(0.002, 0.020, |_| true), Finish::Black, 2.0, 0.8, &soft);
    for (k, n) in ["inner", "outer"].into_iter().enumerate() {
        let m = surround.keep(|p| cell(p, k) + 0.001);
        b.rides(&format!("{n} headlamp ~"), m.clone().map(|p| p + Vec3::Z * (0.0010 * ((p.x * 260.0).sin() * 0.5 + 0.5))), Finish::LampGlass, 0.7, "lamp frame ~");
        let o = FORM.front([0.529, 0.700][k], 0.645, -0.008);
        // a square bowl with a bright bulb in it
        b.rides(&format!("{n} lamp bowl ~"), Mesh::grid(20, 48, |a, t| {
            let (s, e) = (t * TAU).sin_cos();
            let f = (s.abs().powi(7) + e.abs().powi(7)).powf(-1.0 / 7.0);
            let slope = 0.34 * f * e * a;
            o + Vec3::new(0.076 * a * f * e, 0.040 * a * f * s, -0.055 * (1.0 - a * a) - 0.04 * slope * a - 0.030 * a * f * s * 0.9)
        }), Finish::Mirror, 0.3, "lamp frame ~");
        b.rides(&format!("{n} lamp bulb ~"), turned(o - Vec3::Z * 0.052, Vec3::Z, &[[0.0, 0.010], [0.022, 0.010], [0.030, 0.0]], 20), Finish::White, 0.05, "lamp frame ~");
    }
    // tail: a black panel with a grid of small square lenses on either side of the plate
    let back = bright.keep(|p| tail_face(p) + 0.001);
    b.sheet("tail lamp panel", back.clone().offset(-0.014).hem(0.002, 0.010, |p| p.x > 1e-4).both(), Finish::Black, 2.5, 2.2, &soft);
    let mut cells: [Mesh; 3] = Default::default();
    for i in 0..5 {
        for j in 0..3 {
            let (y0, z0) = (0.402 + 0.0745 * i as f32, 0.661 + 0.0480 * j as f32);
            let m = back.keep(|p| square(y(p), p.y, [y0, z0], [y0 + 0.0690, z0 + 0.0430], 0.004)).offset(-0.005).hem(0.0015, 0.006, |_| true);
            let kind = if i == 0 { 2 } else if i >= 3 && j < 2 { 1 } else { 0 };
            cells[kind].add(&m);
        }
    }
    let [red, amber, white] = cells;
    b.rides("tail lamp ~", red, Finish::Red, 0.8, "tail lamp panel");
    b.rides("tail turn lamp ~", amber, Finish::Amber, 0.4, "tail lamp panel");
    b.rides("reversing lamp ~", white, Finish::White, 0.3, "tail lamp panel");
    let p = FORM.back(0.0, 0.732, -0.004);
    b.rides("plate", boxed(p, [0.155, 0.077, 0.0015], 0.001).turned(bevy_math::Quat::from_rotation_x(0.0)), Finish::White, 0.3, "tail lamp panel");
}

/// Where the ends of the exhaust are: the silencer across the car, and each pipe out of it.
pub(crate) struct Exhaust {
    pub silencer: [f32; 2],
    pub tip: [[f32; 3]; 3],
}

pub(crate) fn chassis() -> Mid {
    Mid {
        form: FORM, fore: 1.400, aft: 2.700, floor: 0.190, cowl: [1.470, 0.760], belt: 0.760, hoop: [2.860, 1.060],
        pillar: [[1.640, 0.75, 0.870], [1.840, 0.66, 0.970], [2.050, 0.53, 1.070]],
        rails: [0.330, 0.430], ends: [0.170, 4.020], deep: 0.050, bone: hot(), shell: grp(), mm: 4.5, kg: 1.08, look: Finish::Under, fat: 1.10, tunnel: 0.150, arch: [0.660, 0.690],
    }
}

pub(crate) fn frame(b: &mut Bench, m: &Mid) {
    m.build(b);
    let bone = hot();
    b.stage = 0;
    // the backbone: one deep box down the middle, forked at both ends
    b.sheet("backbone", beam(&[c(1.380, 0.0, 0.275), c(2.05, 0.0, 0.275), c(2.720, 0.0, 0.275)], 0.108, 0.085), Finish::Under, 2.0, 30.0, &bone);
    b.sheet("front fork ~", beam(&[c(1.400, 0.085, 0.270), c(1.250, 0.200, 0.262), c(1.060, 0.312, 0.255)], 0.030, 0.045), Finish::Under, 2.2, 5.0, &bone);
    b.sheet("rear fork ~", beam(&[c(2.700, 0.085, 0.280), c(2.850, 0.240, 0.275), c(3.020, 0.410, 0.262)], 0.030, 0.045), Finish::Under, 2.2, 6.0, &bone);
    b.weld("backbone", "scuttle lower beam", 0.07, 0.02, 40.0);
    b.weld("backbone", "rear bulkhead lower beam", 0.07, 0.02, 40.0);
    b.weld("front fork ~", "backbone", 0.06, 0.02, 40.0);
    b.weld("rear fork ~", "backbone", 0.06, 0.02, 40.0);
    b.weld("front fork ~", "front lower rail ~", 0.06, 0.02, 40.0);
    b.weld("rear fork ~", "rear lower rail ~", 0.06, 0.02, 40.0);
    b.weld("backbone", "floor tub", 0.10, 0.06, 8.0);
    // what the doors hang from
    b.stage = 1;
    b.sheet("roof backbone", beam(&[c(2.070, 0.0, 1.085), c(2.45, 0.0, 1.106), c(2.870, 0.0, 1.080)], 0.170, 0.014), Finish::Under, 2.0, 9.0, &bone);
    let end = m.form.tuck(c(2.050, 0.53, 1.070), 0.030);
    b.sheet("screen header", beam(&[Vec3::new(-end.x, end.y, end.z), c(2.045, -0.25, 1.088), c(2.040, 0.0, 1.092), c(2.045, 0.25, 1.088), end], 0.018, 0.012), Finish::Under, 1.8, 3.0, &bone);
    b.weld("screen header", "screen pillar ~", 0.05, 0.015, 26.0);
    b.weld("screen header", "roof backbone", 0.06, 0.03, 26.0);
    b.weld("roof backbone", "hoop frame", 0.07, 0.03, 30.0);
}

fn wheels(b: &mut Bench) {
    // a cast turbine: a ring of thin blades round a plain middle
    let make = |bead_: f32, half: f32| {
        let (ri, ro) = (bead_ * 0.440, bead_ * 0.905);
        let mut m = barrel(bead_, half);
        let x = half - 0.030;
        for i in 0..44 {
            let a = i as f32 / 44.0 * TAU;
            let (s, k) = a.sin_cos();
            let (e, w) = (Vec3::new(0.0, k, s), Vec3::new(0.0, -s, k));
            m.add(&Mesh::grid(8, 4, |t, q| Vec3::X * (x + 0.010 * (1.0 - t) - 0.022 * q) + e * (ri + (ro - ri) * t) + w * (0.0030 + 0.0045 * q)).thick(0.0050));
        }
        m.add(&Mesh::lathe(&[[x - 0.030, ri * 1.04], [x + 0.006, ri * 1.05], [x + 0.012, ri * 0.99], [x + 0.008, ri * 0.86], [x + 0.002, ri * 0.60], [x + 0.002, 0.0]].map(Vec2::from), 90));
        m.add(&Mesh::lathe(&[[x - 0.016, ro * 0.985], [x + 0.004, ro * 0.985], [x + 0.008, ro * 1.01], [x + 0.004, ro * 1.045], [x - 0.012, ro * 1.06]].map(Vec2::from), 140));
        (m, lugs(4, x + 0.004, ri * 0.62, 0.026))
    };
    b.stage = 10;
    for (axle, x, t, track, kg) in [("front", AXLE, FRONT_TYRE, 1.590f32, [7.5f32, 7.0f32]), ("rear", REAR, REAR_TYRE, 1.588, [9.5, 8.5])] {
        let (w, n) = make(t.bead, t.wide * 0.46);
        shoe(b, axle, &format!("{axle} ~ corner"), c(x, track * 0.5, t.hub), t, (w, Finish::Silver), vec![("nuts", n, Finish::Black)], kg);
    }
}

pub(crate) fn works(b: &mut Bench, m: &Mid, out: &Exhaust) {
    m.legs(b, [1.590, 1.588], [FRONT_TYRE.hub, REAR_TYRE.hub], [0.127, 0.1335]);
    wheels(b);
    b.stage = 4;
    // gearbox between the wheels, engine out behind it
    let o = c(3.760, 0.0, 0.390);
    vee_six(b, o, -1.0);
    transaxle(b, c(3.540, 0.0, 0.385), -1.0, 0.62, 52.0);
    half_shafts(b, c(REAR, 0.150, 0.345), c(REAR, 0.690, REAR_TYRE.hub));
    b.bolt("engine block", "engine cradle rear", c(3.700, 0.10, 0.285), 40.0);
    b.bolt_once("gearbox", "engine cradle front", c(2.940, 0.0, 0.290), 40.0);
    let [x, z] = out.silencer;
    b.lump("silencer", silencer(c(x, -0.42, z), c(x, 0.42, z), 0.060, 0.058), Finish::Iron, 13.0, "exhaust");
    b.bolt("silencer", "tail upright ~", c(4.040, 0.40, 0.380), 6.0);
    b.lump("exhaust pipe ~", Mesh::tube(&path(&[c(3.560, 0.190, 0.350), c(3.70, 0.260, 0.290), c(3.90, 0.300, 0.280), c(x - 0.025, 0.300, z - 0.020)], 0.012), 0.024, 18), Finish::Steel, 2.6, "exhaust");
    b.lump("exhaust tip ~", tip(&out.tip.map(|[x, y, z]| c(x, y, z)), 0.027), Finish::Chrome, 0.7, "exhaust");
    // tank in the crutch of the front fork, spare over it
    b.lump("fuel tank", boxed(c(1.180, 0.0, 0.330), [0.250, 0.110, 0.125], 0.03).with(&Mesh::tube(&path(&[c(1.10, 0.15, 0.42), c(1.0, 0.30, 0.62), c(0.92, 0.36, 0.72)], 0.012), 0.020, 14)), Finish::Black, 44.0, "fuel tank");
    b.bolt("fuel tank", "front bulkhead", c(1.330, 0.150, 0.400), 9.0);
    b.bolt("fuel tank", "front fork ~", c(1.200, 0.215, 0.290), 9.0);
    b.sheet("front boot tub", Mesh::grid(50, 60, |s, t| {
        let (p, q) = (s * 2.0 - 1.0, t * 2.0 - 1.0);
        let wall = |v: f32| ((v.abs() - 0.70) / 0.30).clamp(0.0, 1.0);
        let up = wall(p).max(wall(q));
        let k = |v: f32| (v.abs() / 0.70).min(1.0 + 0.10 * up) * v.signum();
        c(0.820 + 0.420 * k(p), 0.300 * k(q), 0.475 + 0.205 * up)
    }), Finish::Black, 3.0, 5.0, &grp());
    b.weld("front boot tub", "front upper rail ~", 0.09, 0.06, 4.0);
    b.lump("spare wheel", Tyre { wide: 0.105, r: 0.262, hub: 0.261, ..FRONT_TYRE }.mesh().turned(bevy_math::Quat::from_rotation_z(std::f32::consts::FRAC_PI_2)).moved(c(0.830, 0.0, 0.545)), Finish::Tyre, 9.0, "spare wheel");
    b.bolt_once("spare wheel", "front boot tub", c(0.830, 0.215, 0.490), 7.0);
    b.bolt_once("spare wheel", "front boot tub", c(0.830, -0.215, 0.490), 7.0);
    radiator(b, c(0.345, 0.0, 0.375), [0.300, 0.140], 0.30, 11.0);
    b.bolt("radiator", "front lower rail ~", c(0.300, 0.290, 0.265), 5.0);
    b.bolt("radiator", "front upper rail ~", c(0.380, 0.290, 0.480), 5.0);
    b.rides("radiator fan ~", turned(c(0.400, 0.140, 0.375), -Vec3::Z, &[[0.0, 0.120], [0.03, 0.120], [0.03, 0.113], [0.004, 0.113], [0.004, 0.030], [0.05, 0.030], [0.05, 0.0]], 40), Finish::Black, 1.8, "radiator");
    b.inner("coolant pipe ~", Mesh::tube(&path(&[c(0.44, 0.24, 0.27), c(0.90, 0.19, 0.225), c(1.36, 0.075, 0.180), c(2.60, 0.075, 0.180), c(2.85, 0.13, 0.25), c(3.42, 0.17, 0.36)], 0.02), 0.017, 12), Finish::Alloy, 1.8, "engine");
    servo(b, c(1.400, 0.300, 0.560));
    b.bolt_once("brake servo", "front bulkhead", c(1.420, 0.25, 0.560), 9.0);
    b.bolt_once("brake servo", "front bulkhead", c(1.420, 0.35, 0.560), 9.0);
    // the battery lives behind the passenger
    battery(b, c(2.660, -0.420, 0.330), 16.0);
    b.bolt_once("battery", "floor tub", c(2.610, -0.420, 0.225), 6.0);
    b.bolt_once("battery", "floor tub", c(2.690, -0.420, 0.225), 6.0);
}

pub(crate) fn inside(b: &mut Bench, m: &Mid) {
    b.stage = 5;
    bucket(b, &Bucket { front: c(1.945, 0.400, 0.288), wide: 0.250, tall: 0.545, lean: 0.235, sewn: Sewn::Across, rest: Rest::Whole, hug: 0.050, kg: 15.0 }, 0.192);
    for x in [2.03, 2.32] {
        b.bolt("seat shell ~", "floor tub", c(x, 0.24, 0.205), 8.0);
        b.bolt("seat shell ~", "floor tub", c(x, 0.56, 0.205), 8.0);
    }
    b.rides("carpet", Mesh::grid(60, 60, |s, t| { let (x, y) = (1.425 + 1.255 * s, -0.700 + 1.40 * t); c(x, y, m.carpet(x, y) + 0.010) }), Finish::Carpet, 7.0, "floor tub");
    b.rides("rear trim", Mesh::grid(30, 50, |s, t| c(2.690 + 0.040 * s, -0.66 + 1.32 * t, 0.262 + 0.530 * s)), Finish::Carpet, 3.0, "engine bulkhead");
    // dash: a padded shelf, a deep binnacle before the driver, a knee roll
    let line_ = Curve::new(&[[1.555, 0.822], [1.640, 0.836], [1.730, 0.834], [1.790, 0.818], [1.804, 0.795], [1.792, 0.770], [1.786, 0.700], [1.800, 0.640], [1.796, 0.590], [1.750, 0.560], [1.650, 0.550]]);
    b.sheet("dash", Mesh::grid(60, 110, |s, t| {
        let [x, z] = line_.at(line_.len() * s);
        let y = -0.690 + 1.38 * t;
        c(x + 0.050 * (y / 0.69).powi(4), y, z)
    }), Finish::Leather, 3.0, 8.0, &grp());
    let hood = |x: f32, z: f32, w: f32| c(x, 0.385 + w, z);
    let pod = Mesh::grid(30, 60, |s, t| {
        let a = -0.10 + 1.20 * t;
        let e = |v: f32| v.signum() * v.abs().powf(0.35);
        let (sn, cs) = (a * std::f32::consts::PI).sin_cos();
        hood(1.700 + 0.170 * s, 0.735 + 0.128 * e(sn) - 0.012 * (1.0 - s), 0.228 * e(cs))
    });
    b.rides("binnacle", pod.clone().thick(0.012), Finish::Leather, 1.5, "dash");
    b.rides("binnacle face", boxed(c(1.822, 0.385, 0.782), [0.215, 0.062, 0.004], 0.003), Finish::Black, 0.6, "dash");
    let on = |y: f32, z: f32| c(1.8275, y, z);
    dials(b, "dials", &[
        Dial { at: on(0.455, 0.782), r: 0.047, reads: 0.12 }, Dial { at: on(0.335, 0.782), r: 0.047, reads: 0.08 },
        Dial { at: on(0.548, 0.808), r: 0.024, reads: 0.55 }, Dial { at: on(0.548, 0.752), r: 0.024, reads: 0.42 },
        Dial { at: on(0.236, 0.808), r: 0.024, reads: 0.62 }, Dial { at: on(0.236, 0.752), r: 0.024, reads: 0.70 },
    ], Vec3::NEG_Z, Finish::Black, 0.001, "dash");
    helm(b, &Helm { at: c(2.000, 0.385, 0.745), axis: Vec3::new(0.0, 0.36, -0.93), r: 0.186, grip: 0.0135, spokes: &[-0.62, 0.62, 2.10, -2.10], broad: 0.026, slot: false, flat: 0.0, rim: Finish::Black, arms: Finish::Black, pad: 0.062 }, c(1.500, 0.370, 0.540), c(0.790, 0.270, 0.330));
    b.bolt_once("steering column", "dash", c(1.760, 0.38, 0.600), 7.0);
    b.bolt_once("steering column", "front bulkhead", c(1.440, 0.36, 0.520), 6.0);
    b.weld("dash", "scuttle upper beam", 0.17, 0.12, 5.0);
    // the high console between the seats, leaning up into the dash
    let ridge = Curve::new(&[[1.790, 0.735], [1.815, 0.700], [1.880, 0.560], [1.930, 0.500], [2.000, 0.478], [2.300, 0.474], [2.560, 0.480], [2.660, 0.480]]);
    b.rides("console", Mesh::grid(70, 44, |s, t| {
        let [x, z] = ridge.at(ridge.len() * s);
        let q = t * 2.0 - 1.0;
        let w = 0.134 + 0.010 * s;
        let e = ease(0.80, 1.0, q.abs());
        c(x, w * (q.abs() / 0.84).min(1.0) * q.signum(), z - 0.235 * e - 0.006 * ease(0.74, 0.84, q.abs()))
    }), Finish::Leather, 5.0, "floor tub");
    let slope = |a: f32, y: f32| { let p = c(1.815, y, 0.700).lerp(c(1.882, y, 0.556), a); p + Vec3::new(0.0, 0.004, -0.008) };
    let mut stack = Mesh::default();
    for k in 0..2 {
        for i in 0..6 {
            stack.add(&boxed(slope(0.10 + 0.045 * i as f32, 0.042 - 0.084 * k as f32), [0.036, 0.0016, 0.007], 0.001));
        }
    }
    stack.add(&boxed(slope(0.55, 0.0), [0.092, 0.022, 0.006], 0.003));
    for y in [-0.060, 0.0, 0.060] {
        stack.add(&turned(slope(0.86, y), Vec3::new(0.0, 0.42, -0.90), &[[0.0, 0.018], [0.014, 0.016], [0.016, 0.0]], 28));
    }
    b.rides("centre stack", stack, Finish::Black, 2.2, "dash");
    b.rides("ash tray", boxed(c(2.36, 0.0, 0.484), [0.062, 0.006, 0.075], 0.004), Finish::Black, 0.4, "floor tub");
    b.rides("gear gate", boxed(c(2.060, 0.0, 0.486), [0.074, 0.004, 0.082], 0.003), Finish::Black, 0.3, "floor tub");
    stick(b, c(2.055, 0.0, 0.490), 0.115, (0.022, Finish::Black), true, "floor tub");
    b.rides("window switches", (0..4).fold(Mesh::default(), |m, i| m.with(&boxed(c(2.175 + 0.030 * (i / 2) as f32, if i % 2 == 0 { 0.030 } else { -0.030 }, 0.484), [0.022, 0.006, 0.010], 0.003))), Finish::Black, 0.2, "floor tub");
    b.rides("hand brake", rod(c(2.250, 0.186, 0.340), c(2.020, 0.186, 0.420), 0.010), Finish::Black, 0.8, "floor tub");
    pedals(b, c(1.590, 0.300, 0.330), 3, 0.085, "front bulkhead");
    b.lump("heater box", boxed(c(1.335, -0.12, 0.580), [0.190, 0.080, 0.070], 0.02), Finish::Black, 9.0, "heater box");
    b.bolt_once("heater box", "front bulkhead", c(1.420, 0.02, 0.580), 6.0);
    b.bolt_once("heater box", "front bulkhead", c(1.420, -0.26, 0.580), 6.0);
    b.rides("headlining", Mesh::grid(30, 24, |s, t| c(2.080 + 0.76 * s, 0.205 * (2.0 * t - 1.0), 1.078 - 0.02 * (2.0 * s - 1.0).powi(2))), Finish::Lining, 1.0, "roof backbone");
    b.rides("mirror", boxed(c(2.030, 0.0, 1.030), [0.105, 0.028, 0.010], 0.009).with(&rod(c(2.035, 0.0, 1.040), c(2.045, 0.0, 1.082), 0.006)), Finish::Black, 0.4, "screen header");
}

/// Everything that is welded, bolted or hung; `soft` names the pairs of soft mouldings that meet edge to edge.
pub(crate) fn joints(b: &mut Bench, form: &Form, soft: &[(&str, &str)]) {
    for (x, y) in soft {
        b.weld(x, y, 0.03, 0.05, 2.5);
    }
    for (x, y, reach, kn) in [
        ("front wing ~", "nose panel", 0.03, 6.0), ("front wing ~", "scuttle panel", 0.05, 4.0), ("front wing ~", "hinge post ~", 0.14, 7.0), ("front wing ~", "front wheel tub ~", 0.05, 5.0), ("scuttle panel", "scuttle upper beam", 0.12, 5.0),
        ("quarter panel ~", "roof", 0.05, 6.0), ("quarter panel ~", "tail panel", 0.03, 6.0), ("quarter panel ~", "lock post ~", 0.14, 7.0), ("quarter panel ~", "rear wheel tub ~", 0.05, 5.0), ("quarter panel ~", "roof hoop panel", 0.09, 5.0),
        ("roof", "roof backbone", 0.07, 6.0), ("roof", "hoop frame", 0.09, 6.0), ("roof", "screen header", 0.07, 6.0), ("roof hoop panel", "hoop frame", 0.08, 6.0), ("roof hoop panel", "roof", 0.08, 5.0),
        ("hood frame", "hood", 0.03, 2.5), ("tail panel", "tail lamp panel", 0.04, 3.0), ("nose panel", "lamp frame ~", 0.03, 3.0), ("nose panel", "grille", 0.05, 3.0),
        ("door casing ~", "door ~", 0.07, 4.0), ("door beam ~", "door ~", 0.09, 9.0),
        ("slat rail ~", "quarter panel ~", 0.07, 4.0), ("rear slats", "slat rail ~", 0.06, 3.0),
        ("front bumper", "front bumper bar", 0.08, 5.0), ("rear bumper", "rear bumper bar", 0.08, 5.0), ("sill cover ~", "main rail ~", 0.10, 4.0), ("front valance", "front wing ~", 0.03, 2.5), ("rear valance", "quarter panel ~", 0.03, 2.5),
        ("front bumper", "nose panel", 0.03, 2.5), ("rear bumper", "tail panel", 0.03, 2.5), ("front bumper", "front wing ~", 0.07, 2.5), ("rear bumper", "quarter panel ~", 0.03, 2.5),
    ] {
        b.weld(x, y, reach, 0.05, kn);
    }
    for (x, y, reach) in [("windscreen", "screen header", 0.07), ("windscreen", "scuttle panel", 0.05), ("windscreen", "screen pillar ~", 0.07), ("rear window", "roof hoop panel", 0.06), ("quarter glass ~", "quarter panel ~", 0.03)] {
        b.weld(x, y, reach, 0.05, 2.5);
    }
    b.weld("door glass ~", "door casing ~", 0.07, 0.10, 2.5);
    b.sheet("bumper arm ~", beam(&[c(0.100, 0.340, 0.490), c(0.200, 0.330, 0.440), c(0.300, 0.330, 0.330)], 0.016, 0.030), Finish::Under, 2.0, 1.4, &hot());
    b.weld("bumper arm ~", "front post ~", 0.09, 0.02, 20.0);
    b.weld("bumper arm ~", "front bumper bar", 0.06, 0.03, 18.0);
    b.sheet("rear bumper arm ~", beam(&[c(4.020, 0.400, 0.470), c(4.150, 0.390, 0.500)], 0.016, 0.026), Finish::Under, 2.0, 1.0, &hot());
    b.weld("rear bumper arm ~", "tail crossmember", 0.07, 0.02, 20.0);
    b.weld("rear bumper arm ~", "rear bumper bar", 0.06, 0.03, 18.0);
    // lids: the front one hangs at the nose, the rear one under the slats
    b.bolt("hood frame", "nose panel", c(0.300, 0.45, 0.690), 7.0);
    b.bolt_once("hood frame", "scuttle panel", c(1.375, 0.0, 0.815), 5.0);
    b.bolt("engine lid", "quarter panel ~", c(3.540, 0.580, 0.960), 8.0);
    b.bolt("engine lid", "tail panel", c(4.040, 0.40, 0.870), 5.0);
    // the doors hang from the roof and shut into both posts
    for x in [2.30, 2.70] {
        b.bolt("door ~", "roof backbone", c(x, 0.240, 1.118), 22.0);
    }
    b.bolt("door ~", "hinge post ~", form.side(1.640, 0.500, -0.03), 9.0);
    b.bolt("door ~", "lock post ~", form.side(2.620, 0.500, -0.03), 11.0);
    b.bolt("tail lamp panel", "tail crossmember", c(4.090, 0.35, 0.640), 6.0);
    b.bolt("nose panel", "front upper crossmember", c(0.300, 0.30, 0.590), 6.0);
}

fn make() -> (Vec<Piece>, Vec<Fix>) {
    let mut b = Bench::default();
    let m = chassis();
    frame(&mut b, &m);
    works(&mut b, &m, &Exhaust { silencer: [4.085, 0.365], tip: [[4.090, 0.425, 0.350], [4.16, 0.440, 0.330], [4.250, 0.440, 0.322]] });
    inside(&mut b, &m);
    panels(&mut b);
    joints(&mut b, &FORM, &[("front valance", "front bumper"), ("rear valance", "rear bumper")]);
    b.done()
}
