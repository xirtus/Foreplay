// SPDX-License-Identifier: MPL-2.0
//! Velvet: a wedge of 1971 with a big iron vee-eight behind the seats. A steel tub, a nose like a
//! blade over a dark grille, lamps folded away under two lids, louvres behind the side glass.

use crate::chassis::{Coupe, Mid, half_shafts, transaxle};
use crate::hardtop::Cut;
use crate::kit::{Bench, Car, Drives, Finish, Piece, Trim, Tyre, boxed, rod, turned};
use crate::rig::Fix;
use crate::shape::{Curve, Mesh, ease, path};
use crate::tailor::*;
use crate::works::{bead, beam, glide, rim_of, smooth_max};
use bevy_math::{Quat, Vec2, Vec3};
use std::f32::consts::{FRAC_PI_2, TAU};

pub const CAR: Car = Car {
    name: "velvet",
    trim: Trim { paint: [0.830, 0.470, 0.008], second: [0.02, 0.08, 0.30], metal: 0.0, seats: [0.030, 0.030, 0.032], carpet: [0.030; 3] },
    weighs: 1420.0,
    drives: Drives { low: true, top_speed: 71.0, to_sixty: 5.5, grip: 0.96, front_drive: 0.0, redline_rpm: 6000.0, drag_area: 0.62, spring: 32_000.0 },
    make,
};

const FORM: Form = Form { skin: body, axle: 0.800, rear: 3.315, tail: 4.080 };
const FRONT_TYRE: Tyre = Tyre { r: 0.317, wide: 0.195, bead: 0.1955, hub: 0.308, blocks: false };
const REAR_TYRE: Tyre = Tyre { r: 0.331, wide: 0.230, bead: 0.1955, hub: 0.322, blocks: false };

fn c(x: f32, y: f32, z: f32) -> Vec3 { FORM.c(x, y, z) }
fn r(p: Vec3) -> Vec3 { FORM.r(p) }

fn sweep(y: f32) -> f32 { 0.150 * (y / 0.80).abs().powf(2.7) }
fn nose(y: f32, z: f32) -> f32 {
    glide(&[[0.17, 0.350], [0.22, 0.268], [0.30, 0.175], [0.38, 0.090], [0.44, 0.045], [0.495, 0.012], [0.520, 0.000], [0.540, 0.006], [0.570, 0.080], [0.62, 0.30]], z) + sweep(y)
}
fn tail(y: f32, z: f32) -> f32 {
    glide(&[[0.24, 3.52], [0.32, 3.72], [0.40, 3.90], [0.48, 4.010], [0.545, 4.045], [0.66, 4.050], [0.72, 4.060], [0.765, 4.080], [0.80, 4.060], [0.86, 3.95]], z) - 0.075 * (y / 0.85).abs().powf(2.8)
}
fn shoulder(x: f32) -> f32 {
    glide(&[[0.00, 0.528], [0.10, 0.553], [0.30, 0.606], [0.50, 0.658], [0.80, 0.716], [1.10, 0.748], [1.50, 0.766], [2.30, 0.772], [2.65, 0.790], [2.95, 0.828], [3.25, 0.848], [3.55, 0.840], [3.85, 0.806], [4.06, 0.764]], x)
}
fn flank(x: f32, z: f32) -> f32 {
    let plan = glide(&[[0.02, 0.715], [0.20, 0.765], [0.50, 0.825], [0.80, 0.852], [1.20, 0.850], [1.70, 0.846], [2.35, 0.850], [2.75, 0.868], [3.20, 0.900], [3.55, 0.895], [3.85, 0.860], [4.06, 0.815]], x);
    // a sharp fold runs along the side at the height of the hubs' tops
    let fold = 0.545 + 0.020 * ease(2.4, 3.6, x);
    let fall = if z > fold { let d = z - fold; -0.150 * d - 1.05 * d * d - 2.2 * d.powi(3) } else { let d = fold - z; -0.120 * d - 0.80 * d * d };
    let lip = |a: f32, h: f32, k: f32| { let d = Vec2::new(x - a, z - 0.30).length(); k * ease(h + 0.18, h + 0.01, d) };
    plan + fall + lip(FORM.axle, 0.352, 0.018).max(lip(FORM.rear, 0.385, 0.020))
}
/// The notch behind the roof, with the rear window standing at its front end.
fn notch(x: f32, y: f32) -> f32 {
    let deep = glide(&[[2.800, 0.0], [2.870, 0.150], [3.05, 0.118], [3.30, 0.082], [3.60, 0.040], [3.90, 0.006], [3.98, 0.0]], x);
    let wide = glide(&[[2.80, 0.455], [3.30, 0.535], [3.98, 0.690]], x);
    deep * ease(wide + 0.030, wide - 0.030, y)
}
fn cabin(x: f32, y: f32, z: f32) -> f32 {
    let k = (y / 0.70).abs();
    let screen = (z - 0.768 - (x - 1.380 - 0.150 * k.powf(2.2)) * 0.560) * 0.87;
    let line = glide(&[[1.70, 1.000], [1.85, 1.052], [2.00, 1.080], [2.20, 1.095], [2.45, 1.100], [2.65, 1.094], [2.85, 1.072], [3.05, 1.036], [3.30, 0.982], [3.60, 0.908], [3.90, 0.824], [4.06, 0.772], [4.2, 0.70]], x);
    let over = (z - line + 0.022 * k.powf(2.4) + notch(x, y)) * if x > 2.78 { 0.55 } else { 0.95 };
    let side = (y - 0.752 + (z - 0.77).max(0.0) * 0.74 + (0.77 - z).max(0.0) * 0.50 - 0.020 * ease(3.0, 3.9, x)) * 0.80;
    smooth_max(smooth_max(over, screen, 0.018), side, 0.030)
}
fn body(q: Vec3) -> f32 {
    let ends = (nose(q.y, q.z) - q.x).max(q.x - tail(q.y, q.z)) * 0.72;
    let dip = 0.016 * ease(0.60, 0.44, q.y) * ease(0.20, 0.55, q.x) * ease(1.40, 1.15, q.x);
    let shell = smooth_max(q.y - flank(q.x, q.z), (q.z - shoulder(q.x) + dip) * 0.96, 0.045);
    let shell = smooth_max(shell, ends, 0.014);
    if q.z < 0.58 || q.x < 1.2 { return shell; }
    // the tail panel ends the slope as well
    smin(shell, smooth_max(cabin(q.x, q.y, q.z), ends, 0.014), 0.030)
}

fn arch(q: Vec3) -> f32 {
    if q.y < 0.56 { return 0.3; }
    let one = |x: f32, z: f32, rad: f32| Vec2::new(q.x - x, (q.z - z).max(0.0) * 0.97).length() - rad;
    one(FORM.axle, 0.300, 0.350).min(one(FORM.rear, 0.3175, 0.366))
}
fn low(x: f32) -> f32 {
    glide(&[[0.0, 0.215], [0.45, 0.205], [1.15, 0.180], [2.95, 0.186], [3.55, 0.262], [3.75, 0.325], [3.95, 0.415], [4.1, 0.44]], x)
}
fn front(q: Vec3) -> f32 {
    if q.x > 0.8 { return 1.0; }
    (q.z - 0.516).max(q.x - 0.330 - 0.6 * sweep(q.y))
}
fn stern(q: Vec3) -> f32 {
    if q.x < 3.2 { return 1.0; }
    let edge = 4.035 - 0.075 * (q.y / 0.85).abs().powf(2.8);
    // the panel ends under the lip of the lid
    (edge - 0.5 * (0.50 - q.z).max(0.0) - q.x).max(q.z - 0.752)
}
fn hood(q: Vec3) -> f32 {
    if q.z < 0.516 || q.x > 1.7 { return 1.0; }
    poly(q.x, q.y, &[[-0.05, -0.1], [-0.05, 0.385], [0.30, 0.415], [1.240, 0.560], [1.215, 0.40], [1.200, -0.1]], 0.012)
}
fn scuttle(q: Vec3) -> f32 {
    if q.z < 0.60 || q.x > 1.9 { return 1.0; }
    (1.200 + 0.040 * (q.y / 0.56).powi(2) - q.x).max(q.y - 0.690).max(q.x - 1.70)
}
fn door(q: Vec3) -> f32 {
    if q.y < 0.50 { return 1.0; }
    poly(q.x, q.z, &[[1.335, 0.232], [1.325, 0.500], [1.350, 0.700], [1.410, 0.766], [2.480, 0.780], [2.450, 0.520], [2.370, 0.232]], 0.012)
}
fn sill(q: Vec3) -> f32 {
    if q.y < 0.50 { return 1.0; }
    (1.20 - q.x).max(q.x - 2.90).max(q.z - 0.268)
}
fn roof(q: Vec3) -> f32 {
    if q.x < 1.35 || q.x > 3.1 { return 0.3; }
    let line = glide(&[[1.35, 0.766], [2.480, 0.780], [2.55, 0.800], [2.68, 0.940], [2.80, 1.020], [3.1, 1.03]], q.x);
    (line - q.z).max(q.x - 2.888)
}
fn boot(q: Vec3) -> f32 {
    if q.x < 2.7 || q.z < 0.752 { return 1.0; }
    poly(q.x, q.y, &[[2.896, -0.1], [2.896, 0.440], [3.30, 0.520], [3.960, 0.672], [4.20, 0.700], [4.20, -0.1]], 0.010)
}
fn screen(q: Vec3) -> f32 {
    if q.z < 0.74 || q.x > 2.2 || q.x < 1.3 { return 1.0; }
    poly(q.x - 0.150 * (q.y / 0.70).abs().powf(2.2), q.y, &[[1.405, -0.1], [1.405, 0.700], [1.830, 0.495], [1.830, -0.1]], 0.030)
}
fn rear(q: Vec3) -> f32 {
    if q.z < 0.84 || q.x < 2.7 || q.x > 3.0 { return 1.0; }
    square(q.x, q.y, [2.812, -0.6], [2.864, 0.430], 0.008)
}
fn glass(q: Vec3) -> f32 {
    // seen from the side the windscreen lies in the same place
    if q.y < 0.40 || q.z < 0.7 { return 1.0; }
    poly(q.x, q.z, &[[1.480, 0.792], [1.880, 1.022], [1.940, 1.040], [2.470, 1.046], [2.425, 0.792]], 0.014).max(0.030 - screen(q))
}
fn quarter(q: Vec3) -> f32 {
    if q.y < 0.40 || q.z < 0.7 { return 1.0; }
    poly(q.x, q.z, &[[2.500, 0.796], [2.545, 1.046], [2.755, 1.034], [2.650, 0.880], [2.575, 0.805]], 0.012)
}
fn none(_: Vec3) -> f32 { 1.0 }

const PILLAR: [[f32; 3]; 3] = [[1.500, 0.700, 0.812], [1.690, 0.610, 0.930], [1.880, 0.520, 1.035]];

fn cut() -> Cut {
    Cut {
        coupe: Coupe::outline(FORM, [1.260, 2.440], [0.178, 0.770], PILLAR, 2.72, 0.90),
        cell: 0.0088, wide: 0.96, arch, low, nose: front, hood, scuttle, door, sill, roof, deck: none, boot, tail: stern, screen, rear, glass, quarter,
        vent: Some([[1.735, 0.796], [1.905, 1.034]]), over: Finish::Paint, cloth: (mild, 0.9), bright: true, behind: None, bed: None,
    }
}

fn chassis() -> Mid {
    Mid {
        form: FORM, fore: 1.260, aft: 2.420, floor: 0.178, cowl: [1.330, 0.722], belt: 0.745, hoop: [2.500, 1.048],
        pillar: PILLAR,
        rails: [0.330, 0.420], ends: [0.180, 3.840], deep: 0.050, bone: hot(), shell: mild(), mm: 1.2, kg: 1.40, look: Finish::Under, fat: 1.20, tunnel: 0.130, arch: [0.655, 0.690],
    }
}

fn frame(b: &mut Bench) {
    chassis().build(b);
    b.stage = 1;
    let end = FORM.tuck(c(1.880, 0.520, 1.035), 0.030);
    b.sheet("screen header", beam(&[Vec3::new(-end.x, end.y, end.z), c(1.880, -0.25, 1.028), c(1.876, 0.0, 1.032), c(1.880, 0.25, 1.028), end], 0.018, 0.012), Finish::Under, 1.6, 3.0, &hot());
    b.weld("screen header", "screen pillar ~", 0.05, 0.015, 26.0);
    let rail = |x: f32, z: f32| FORM.tuck(c(x, 0.95, z), 0.034);
    b.sheet("roof rail ~", beam(&[end, rail(2.10, 1.060), rail(2.34, 1.064), rail(2.49, 1.058)], 0.014, 0.014), Finish::Under, 1.6, 2.0, &hot());
    b.weld("roof rail ~", "screen header", 0.05, 0.02, 22.0);
    b.weld("roof rail ~", "hoop frame", 0.08, 0.03, 24.0);
}

fn face(b: &mut Bench, k: &Cut, nose: &Mesh, all: &Mesh) {
    let steel = mild();
    b.stage = 8;
    let mouth = |p: Vec3| { let q = r(p); poly(q.y, q.z, &[[-0.1, 0.402], [0.380, 0.408], [0.400, 0.496], [-0.1, 0.496]], 0.008) };
    let turn = |p: Vec3| { let q = r(p); square(q.y, q.z, [0.470, 0.424], [0.655, 0.482], 0.008) };
    b.sheet("front valance", fold(nose.drop(mouth).drop(turn), 0.002, 0.014).both(), Finish::Paint, 0.9, 6.0, &steel);
    let hole = rim_of(&nose.keep(mouth).both(), 300);
    let mid = hole.iter().sum::<Vec3>() / 300.0;
    b.sheet("grille surround", funnel(&hole, mid, [0.03, 0.10], Vec3::NEG_Z, 0.004, 0.060), Finish::Black, 1.5, 0.8, &plastic());
    b.rides("grille moulding", bead(&hole, 0.0045, 0.0045, true), Finish::Chrome, 0.3, "front valance");
    let wire = |f: &dyn Fn(f32) -> Vec3| bead(&(0..=40).map(|i| f(i as f32 / 40.0)).collect::<Vec<_>>(), 0.0011, 0.0011, false);
    let on = |y: f32, z: f32| FORM.front(y, z, -0.052);
    b.sheet("grille", Mesh::grid(10, 60, |s, t| FORM.front(0.376 * (2.0 * t - 1.0), 0.408 + 0.080 * s, -0.062)), Finish::Black, 2.0, 1.0, &plastic());
    let mut net = Mesh::default();
    for i in 0..64 {
        let y = -0.42 + 0.0125 * i as f32;
        for lean in [0.085f32, -0.085] {
            net.add(&wire(&|t| on((y + lean * (t - 0.5)).clamp(-0.374, 0.374), 0.410 + 0.076 * t)));
        }
    }
    b.rides("grille net", net, Finish::Steel, 0.8, "grille");
    b.rides("grille bar", line(&(0..=60).map(|i| on(0.370 * (i as f32 / 30.0 - 1.0), 0.450)).collect::<Vec<_>>(), 0.0040, 0.0060), Finish::Chrome, 0.3, "grille");
    // lamps for turning and fog under each blade
    let pan = nose.keep(turn);
    b.rides("turn lamp housing ~", pan.clone().offset(-0.030), Finish::Mirror, 0.3, "front valance");
    let lens = |y0: f32, y1: f32| pan.keep(|p| square(r(p).y, p.y, [y0, 0.428], [y1, 0.478], 0.004)).map(|p| p + Vec3::Z * 0.0015 * ((p.x * 420.0).sin() * 0.5 + 0.5)).hem(0.002, 0.014, |_| true);
    b.rides("fog lamp ~", lens(0.474, 0.572), Finish::White, 0.2, "front valance");
    b.rides("turn lamp ~", lens(0.577, 0.651), Finish::Amber, 0.2, "front valance");
    b.rides("turn lamp frame ~", bead(&rim_of(&pan.offset(0.001), 200), 0.0035, 0.0035, true), Finish::Chrome, 0.1, "front valance");
    b.sheet("front bumper ~", k.bumper(all, [0.499, 0.532], |q| (0.392 - q.y).max(q.x - 0.330), 0.010, 0.014).keep(|p| 0.1 - p.x), Finish::Chrome, 2.0, 3.0, &hot());
    b.sheet("front bumper bar", beam(&[c(0.245, -0.60, 0.470), c(0.145, -0.36, 0.470), c(0.120, 0.0, 0.470), c(0.145, 0.36, 0.470), c(0.245, 0.60, 0.470)], 0.016, 0.026), Finish::Under, 2.0, 7.0, &hot());
    b.sheet("bumper arm ~", beam(&[c(0.150, 0.340, 0.460), c(0.215, 0.332, 0.380), c(0.280, 0.330, 0.270)], 0.014, 0.026), Finish::Under, 2.0, 1.4, &hot());
    b.rides("front plate", boxed(FORM.front(0.0, 0.340, 0.030), [0.152, 0.054, 0.0015], 0.001), Finish::White, 0.3, "front valance");
    // the lids the lamps come up from, and the lamps asleep under them
    b.stage = 7;
    let lid = |q: Vec3| if q.z < 0.516 { 1.0 } else { poly(q.x, q.y, &[[0.175, 0.460], [0.215, 0.700], [0.500, 0.745], [0.470, 0.505]], 0.022) };
    let plate = k.plate(all, lid, 0.0022);
    b.rides("lamp lid gap ~", bead(&rim_of(&all.keep(|p| lid(r(p)) - 0.0025).offset(0.0002), 260), 0.0022, 0.0014, true), Finish::Black, 0.05, "front wing ~");
    b.rides("lamp lid ~", plate, Finish::Paint, 1.2, "front wing ~");
    let deep = FORM.top(0.350, 0.600, -0.095);
    round_lamp(b, "headlamp", deep, Vec3::new(0.0, 0.62, 0.78), 0.066, Finish::Chrome, "front wing ~");
    b.lump("lamp motor ~", turned(deep + Vec3::new(-0.13, 0.0, -0.02), Vec3::X, &[[0.0, 0.0], [0.0, 0.030], [0.085, 0.030], [0.09, 0.0]], 28), Finish::Black, 1.4, "lamp motor ~");
    for (x, y, reach, kn) in [("front valance", "front wing ~", 0.05, 5.0), ("grille surround", "front valance", 0.05, 3.0), ("grille", "grille surround", 0.06, 2.5), ("front bumper ~", "front valance", 0.06, 5.0), ("front valance", "front bumper bar", 0.12, 4.0), ("front bumper bar", "bumper arm ~", 0.06, 16.0), ("bumper arm ~", "front post ~", 0.11, 18.0)] {
        b.weld(x, y, reach, 0.05, kn);
    }
    b.bolt("lamp motor ~", "front wing ~", FORM.top(0.350, 0.520, -0.02), 3.0);
}

fn back(b: &mut Bench, k: &Cut, tail: &Mesh, all: &Mesh) {
    b.stage = 5;
    let lamp = |p: Vec3| { let q = r(p); square(q.y, q.z, [0.420, 0.580], [0.760, 0.698], 0.010).max(3.8 - q.x) };
    let mesh = |p: Vec3| { let q = r(p); square(q.y, q.z, [-0.280, 0.455], [0.280, 0.532], 0.012).max(3.7 - q.x) };
    b.sheet("tail panel", fold(tail.drop(lamp).drop(mesh), 0.002, 0.012).both(), Finish::Paint, 0.9, 7.0, &mild());
    b.stage = 8;
    let pan = tail.keep(lamp);
    b.sheet("tail lamp housing ~", pan.clone().offset(-0.024).hem(0.002, 0.003, |_| true), Finish::Black, 1.5, 0.8, &plastic());
    let lens = |y0: f32, y1: f32, z0: f32, z1: f32| pan.keep(|p| square(r(p).y, p.y, [y0, z0], [y1, z1], 0.006)).map(|p| p + Vec3::Z * 0.0014 * ((p.y * 480.0).sin() * 0.5 + 0.5)).offset(-0.004).hem(0.002, 0.014, |_| true);
    b.rides("tail lamp ~", lens(0.428, 0.752, 0.641, 0.690), Finish::Red, 0.4, "tail lamp housing ~");
    b.rides("tail turn lamp ~", lens(0.545, 0.752, 0.588, 0.637), Finish::Amber, 0.2, "tail lamp housing ~");
    b.rides("reversing lamp ~", lens(0.428, 0.540, 0.588, 0.637), Finish::White, 0.1, "tail lamp housing ~");
    b.rides("tail lamp frame ~", bead(&rim_of(&pan.offset(0.001), 240), 0.0040, 0.0040, true), Finish::Chrome, 0.2, "tail panel");
    b.rides("tail grille", tail.keep(mesh).offset(-0.020).both().with(&(0..8).fold(Mesh::default(), |m, i| m.with(&line(&(0..=40).map(|j| FORM.back(0.276 * (j as f32 / 20.0 - 1.0), 0.460 + 0.0096 * i as f32, -0.006)).collect::<Vec<_>>(), 0.0016, 0.0060)))), Finish::Black, 1.0, "tail panel");
    b.sheet("rear bumper ~", k.bumper(all, [0.538, 0.568], |q| (0.330 - q.y).max(3.840 - q.x), 0.012, 0.016).keep(|p| 0.1 - p.x), Finish::Chrome, 2.0, 3.2, &hot());
    b.rides("rear plate", boxed(FORM.back(0.0, 0.640, 0.012), [0.152, 0.052, 0.0015], 0.001), Finish::White, 0.3, "tail panel");
    b.sheet("rear bumper bar", beam(&[c(3.895, -0.62, 0.548), c(3.955, -0.34, 0.548), c(3.965, 0.0, 0.548), c(3.955, 0.34, 0.548), c(3.895, 0.62, 0.548)], 0.018, 0.030), Finish::Under, 2.0, 8.0, &hot());
    b.sheet("rear bumper arm ~", beam(&[c(3.840, 0.400, 0.470), c(3.930, 0.390, 0.545)], 0.016, 0.024), Finish::Under, 2.0, 1.0, &hot());
    for (x, y, reach, kn) in [("tail panel", "quarter panel ~", 0.05, 7.0), ("tail lamp housing ~", "tail panel", 0.04, 3.0), ("rear bumper ~", "tail panel", 0.05, 5.0), ("tail panel", "rear bumper bar", 0.11, 6.0), ("rear bumper arm ~", "tail crossmember", 0.08, 18.0), ("rear bumper arm ~", "rear bumper bar", 0.07, 16.0), ("rear bumper bar", "quarter panel ~", 0.14, 5.0)] {
        b.weld(x, y, reach, 0.05, kn);
    }
}

fn trim(b: &mut Bench, k: &Cut, all: &Mesh) {
    // black below the doors
    for p in &mut b.parts {
        if p.name.starts_with("sill panel") { p.finish = Finish::Black; }
    }
    b.stage = 5;
    let fan = |q: Vec3| if q.y < 0.40 || q.z < 0.7 { 1.0 } else { poly(q.x, q.z, &[[2.785, 1.022], [2.868, 0.985], [2.905, 0.930], [2.780, 0.860], [2.640, 0.806], [2.612, 0.806], [2.680, 0.876]], 0.010) };
    b.rides("quarter louvre bed ~", k.plate(all, fan, 0.0012), Finish::Black, 0.4, "quarter panel ~");
    let mut slat = Mesh::default();
    for i in 0..13 {
        let z = 0.818 + 0.0160 * i as f32;
        let run: Vec<f32> = (0..=60).map(|j| 2.60 + 0.31 * j as f32 / 60.0).filter(|x| fan(r(FORM.side(*x, z, 0.0))) < -0.006).collect();
        if run.len() > 3 { slat.add(&bead(&run.iter().map(|x| FORM.side(*x, z, 0.0045)).collect::<Vec<_>>(), 0.0058, 0.0026, false)); }
    }
    b.rides("quarter louvres ~", slat, Finish::Black, 0.4, "quarter panel ~");
    b.rides("quarter post trim ~", line(&k.along(&[[2.462, 0.796], [2.508, 1.040]], 0.0020), 0.0100, 0.0024), Finish::Chrome, 0.2, "roof");
    b.stage = 9;
    let mut vents = Mesh::default();
    for i in 0..23 {
        let y = 0.050 + 0.0118 * i as f32;
        vents.add(&beam(&[FORM.top(0.655, y, 0.0008), FORM.top(0.740, y, 0.0008)], 0.0036, 0.0010));
    }
    b.rides("hood vents ~", vents, Finish::Black, 0.2, "hood");
    b.stage = 7;
    let mut vents = Mesh::default();
    for i in 0..24 {
        let y = 0.04 + 0.019 * i as f32;
        vents.add(&beam(&[FORM.top(1.250 + 0.05 * y, y, 0.0005), FORM.top(1.300 + 0.05 * y, y, 0.0005)], 0.0040, 0.0008));
    }
    b.rides("scuttle vents ~", vents, Finish::Black, 0.1, "scuttle panel");
    wipers(b, &[[[0.38, 0.010], [-0.10, 0.050]], [[-0.16, 0.010], [-0.60, 0.075]]], |y, h| {
        let p = FORM.top(1.395 + 0.150 * (y / 0.70f32).abs().powf(2.2) + 0.87 * h, y.abs(), 0.010);
        Vec3::new(y, p.y, p.z)
    }, "scuttle panel");
    b.stage = 6;
    k.mirror(b, 1.560, 0.790, Finish::Chrome, false);
    let m = FORM.side(2.345, 0.655, 0.0);
    b.rides("door handle ~", boxed(m, [0.004, 0.018, 0.055], 0.003), Finish::Chrome, 0.2, "front door ~");
    b.rides("door handle pocket ~", boxed(m + Vec3::X * 0.0018, [0.004, 0.013, 0.030], 0.002), Finish::Black, 0.1, "front door ~");
    b.stage = 8;
    for (n, x, z, f, on) in [("front side marker ~", 0.330f32, 0.482f32, Finish::Amber, "front wing ~"), ("rear side marker ~", 3.800, 0.585, Finish::Red, "quarter panel ~")] {
        let zone = move |q: Vec3| square(q.x, q.z, [x - 0.058, z - 0.018], [x + 0.058, z + 0.018], 0.004).max(0.6 - q.y);
        b.rides(n, k.plate(all, zone, 0.005), f, 0.1, on);
        b.rides(&format!("{} frame ~", n.trim_end_matches(" ~")), bead(&rim_of(&all.keep(|p| zone(r(p)) - 0.002).offset(0.002), 140), 0.003, 0.003, true), Finish::Chrome, 0.05, on);
    }
}

fn wheels(b: &mut Bench) {
    b.stage = 10;
    for (axle, x, t, track, kg) in [("front", FORM.axle, FRONT_TYRE, 1.448f32, [9.0f32, 8.5f32]), ("rear", FORM.rear, REAR_TYRE, 1.473, [11.5, 10.0])] {
        let (half, rr) = (t.wide * 0.46, t.bead);
        let x0 = half - 0.022;
        // ten windows near the rim, ten slots inside them
        let part = |a: f32, n: f32, off: f32| { let s = TAU / n; ((a / s + off).rem_euclid(1.0) - 0.5) * s };
        let face = dish(&[[x0 - 0.014, 0.034], [x0 - 0.012, 0.060], [x0 + 0.004, 0.078], [x0 + 0.008, 0.110], [x0 + 0.002, 0.140], [x0 - 0.008, rr * 0.86], [x0 - 0.012, rr * 0.93]], 0.014, |r, a| {
            let big = square(r, r * part(a, 10.0, 0.0), [rr * 0.655, -rr * 0.150], [rr * 0.840, rr * 0.150], 0.008);
            let small = square(r, r * part(a, 10.0, 0.0), [rr * 0.430, -0.0075], [rr * 0.560, 0.0075], 0.005);
            big.min(small)
        });
        let cap = turned(Vec3::X * (x0 - 0.016), Vec3::X, &[[0.0, 0.037], [0.020, 0.036], [0.030, 0.030], [0.033, 0.0]], 48);
        let nuts = lugs(5, x0 - 0.010, 0.057, 0.0);
        shoe(b, axle, &format!("{axle} ~ corner"), c(x, track * 0.5, t.hub), t, (barrel(rr, half).with(&face), Finish::Silver), vec![("nuts", nuts, Finish::Chrome), ("cap", cap, Finish::Steel)], kg);
    }
}

pub(crate) fn works(b: &mut Bench) {
    let m = chassis();
    m.legs(b, [1.448, 1.473], [FRONT_TYRE.hub, REAR_TYRE.hub], [0.1395, 0.1485]);
    wheels(b);
    b.stage = 4;
    let size = 0.88;
    let crank = c(2.850, 0.0, 0.330);
    motor(b, |d| crank + d * size, 0.70, &["fan", "cooling compressor"], |n, f| match n { "engine block" | "cylinder head left" | "cylinder head right" => Finish::Second, "rocker cover left" | "rocker cover right" | "air cleaner" => Finish::Chrome, "inlet manifold" => Finish::Alloy, _ => f });
    transaxle(b, c(3.085, 0.0, 0.330), 1.0, 0.70, 66.0);
    half_shafts(b, c(FORM.rear, 0.150, 0.325), c(FORM.rear, 0.630, REAR_TYRE.hub));
    b.bolt("engine block", "engine cradle front", c(2.760, 0.100, 0.215), 42.0);
    b.bolt_once("gearbox", "engine cradle rear", c(3.550, 0.0, 0.235), 42.0);
    b.lump("silencer ~", silencer(c(3.760, 0.160, 0.345), c(3.760, 0.540, 0.345), 0.062, 0.058), Finish::Steel, 8.0, "exhaust");
    b.bolt("silencer ~", "tail upright ~", c(3.830, 0.400, 0.390), 6.0);
    b.lump("exhaust pipe ~", Mesh::tube(&path(&[c(3.120, 0.230, 0.400), c(3.24, 0.275, 0.300), c(3.45, 0.300, 0.235), c(3.66, 0.300, 0.270), c(3.76, 0.300, 0.330)], 0.012), 0.025, 18), Finish::Steel, 3.4, "exhaust");
    let pair = |y: f32| tip(&[c(3.770, y, 0.360), c(3.90, y, 0.385), c(4.105, y, 0.420)], 0.029);
    b.lump("exhaust tip ~", pair(0.385).with(&pair(0.460)), Finish::Chrome, 1.6, "exhaust");
    // fuel beside the engine on the left, battery up front
    b.lump("fuel tank", boxed(c(2.690, 0.605, 0.430), [0.095, 0.165, 0.165], 0.03).with(&Mesh::tube(&path(&[c(2.70, 0.62, 0.58), c(2.76, 0.66, 0.68), c(2.80, 0.70, 0.76)], 0.012), 0.022, 14)), Finish::Black, 62.0, "fuel tank");
    for z in [0.330, 0.520] { b.bolt_once("fuel tank", "engine bulkhead", c(2.500, 0.600, z), 9.0); }
    b.bolt_once("fuel tank", "rear lower rail left", c(2.700, 0.480, 0.250), 12.0);
    b.sheet("front boot tub", Mesh::grid(50, 60, |s, t| {
        let (p, q) = (s * 2.0 - 1.0, t * 2.0 - 1.0);
        let wall = |v: f32| ((v.abs() - 0.70) / 0.30).clamp(0.0, 1.0);
        let up = wall(p).max(wall(q));
        let k = |v: f32| (v.abs() / 0.70).min(1.0 + 0.10 * up) * v.signum();
        c(0.850 + 0.330 * k(p), 0.300 * k(q), 0.375 + 0.170 * up)
    }), Finish::Black, 1.0, 5.0, &mild());
    b.weld("front boot tub", "front upper rail ~", 0.10, 0.06, 4.0);
    b.lump("spare wheel", Tyre { wide: 0.120, r: 0.262, hub: 0.261, ..FRONT_TYRE }.mesh().turned(Quat::from_rotation_z(FRAC_PI_2)).moved(c(0.850, 0.0, 0.455)), Finish::Tyre, 9.0, "spare wheel");
    for y in [0.215, -0.215] { b.bolt_once("spare wheel", "front boot tub", c(0.850, y, 0.390), 7.0); }
    radiator(b, c(0.330, 0.0, 0.370), [0.290, 0.125], 0.30, 11.0);
    b.bolt("radiator", "front lower rail ~", c(0.300, 0.290, 0.265), 5.0);
    b.bolt("radiator", "front upper rail ~", c(0.370, 0.290, 0.440), 5.0);
    b.rides("radiator fan ~", turned(c(0.375, 0.140, 0.370), -Vec3::Z, &[[0.0, 0.112], [0.03, 0.112], [0.03, 0.105], [0.004, 0.105], [0.004, 0.030], [0.05, 0.030], [0.05, 0.0]], 40), Finish::Black, 1.8, "radiator");
    b.inner("coolant pipe ~", Mesh::tube(&path(&[c(0.40, 0.24, 0.27), c(0.80, 0.19, 0.205), c(1.24, 0.070, 0.165), c(2.38, 0.070, 0.165), c(2.50, 0.11, 0.24), c(2.56, 0.12, 0.40)], 0.02), 0.017, 12), Finish::Alloy, 1.8, "engine");
    servo(b, c(1.270, 0.300, 0.530));
    for y in [0.25, 0.35] { b.bolt_once("brake servo", "front bulkhead", c(1.285, y, 0.530), 9.0); }
    battery(b, c(1.135, -0.330, 0.470), 16.0);
    for y in [-0.38, -0.29] { b.bolt_once("battery", "front bulkhead", c(1.275, y, 0.450), 8.0); }
}

fn inside(b: &mut Bench) {
    b.stage = 5;
    let m = chassis();
    bucket(b, &Bucket { front: c(1.660, 0.375, 0.268), wide: 0.245, tall: 0.515, lean: 0.225, sewn: Sewn::Across, rest: Rest::Whole, hug: 0.045, kg: 14.0 }, 0.182);
    for x in [1.76, 2.04] {
        for y in [0.24, 0.52] { b.bolt("seat shell ~", "floor tub", c(x, y, 0.195), 8.0); }
    }
    b.rides("carpet", Mesh::grid(60, 60, |s, t| { let (x, y) = (1.285 + 1.115 * s, -0.690 + 1.38 * t); c(x, y, m.carpet(x, y) + 0.010) }), Finish::Carpet, 6.0, "floor tub");
    b.rides("rear trim", Mesh::grid(30, 50, |s, t| c(2.408 + 0.045 * s, -0.66 + 1.32 * t, 0.240 + 0.570 * s)), Finish::Carpet, 3.0, "engine bulkhead");
    b.rides("sill trim ~", Mesh::grid(50, 20, |s, t| { let x = 1.36 + 1.03 * s; let y = FORM.side(x, 0.30, 0.0).x; c(x, y - 0.150 + 0.115 * ease(0.4, 1.0, t), 0.200 + 0.125 * ease(0.0, 0.6, t)) }).flipped(), Finish::Carpet, 1.0, "floor tub");
    // dash: a shelf bent over two round pods, a slope in the middle for the small dials
    let shelf = Curve::new(&[[1.410, 0.752], [1.460, 0.766], [1.530, 0.768], [1.566, 0.756], [1.578, 0.736], [1.566, 0.712], [1.558, 0.650], [1.566, 0.600], [1.556, 0.550], [1.520, 0.522], [1.440, 0.512]]);
    b.sheet("dash", Mesh::grid(60, 110, |s, t| {
        let [x, z] = shelf.at(shelf.len() * s);
        let y = -0.665 + 1.33 * t;
        c(x + 0.050 * (y / 0.665).powi(4), y, z)
    }), Finish::Leather, 2.0, 8.0, &grp());
    let mut pods = Mesh::default();
    for y in [0.470f32, 0.275] {
        pods.add(&turned(c(1.480, y, 0.728), Vec3::new(0.0, 0.10, -0.995).normalize(), &[[0.0, 0.050], [0.02, 0.066], [0.110, 0.070], [0.128, 0.070], [0.130, 0.066], [0.120, 0.064], [0.108, 0.063]], 60));
    }
    b.rides("dial pods", pods, Finish::Leather, 1.5, "dash");
    let toward = Vec3::new(0.0, 0.10, -0.995).normalize();
    dials(b, "dials", &[Dial { at: c(1.590, 0.470, 0.739), r: 0.060, reads: 0.10 }, Dial { at: c(1.590, 0.275, 0.739), r: 0.060, reads: 0.08 }], toward, Finish::Black, 0.004, "dash");
    helm(b, &Helm { at: c(1.745, 0.372, 0.690), axis: Vec3::new(0.0, 0.34, -0.94), r: 0.180, grip: 0.0145, spokes: &[0.0, 2.05, -2.05], broad: 0.024, slot: true, flat: 0.0, rim: Finish::Leather, arms: Finish::Steel, pad: 0.036 }, c(1.360, 0.360, 0.500), c(0.690, 0.270, 0.320));
    b.bolt_once("steering column", "dash", c(1.540, 0.36, 0.560), 7.0);
    b.bolt_once("steering column", "front bulkhead", c(1.300, 0.35, 0.485), 6.0);
    b.weld("dash", "scuttle upper beam", 0.20, 0.12, 5.0);
    let ridge = Curve::new(&[[1.548, 0.735], [1.572, 0.712], [1.665, 0.520], [1.730, 0.462], [1.800, 0.446], [2.100, 0.440], [2.330, 0.446], [2.395, 0.446]]);
    b.rides("console", Mesh::grid(70, 44, |s, t| {
        let [x, z] = ridge.at(ridge.len() * s);
        let q = t * 2.0 - 1.0;
        let e = ease(0.80, 1.0, q.abs());
        c(x, 0.116 * (q.abs() / 0.84).min(1.0) * q.signum(), z - 0.215 * e - 0.006 * ease(0.74, 0.84, q.abs()))
    }), Finish::Leather, 5.0, "floor tub");
    let normal = Vec3::new(0.0, 0.42, -0.91).normalize();
    let slope = |a: f32, y: f32, d: f32| c(1.576, y, 0.708).lerp(c(1.662, y, 0.526), a) + normal * d;
    let turn = Quat::from_rotation_arc(Vec3::NEG_Z, normal);
    let flat = |p: Vec3, h: [f32; 3]| boxed(Vec3::ZERO, h, 0.001).turned(turn).moved(p);
    b.rides("centre stack", Mesh::grid(20, 30, |s, t| slope(0.02 + 0.96 * s, 0.094 * (2.0 * t - 1.0), 0.004)), Finish::Brushed, 1.0, "dash");
    let mut small = vec![];
    for (a, y) in [(0.62f32, 0.060f32), (0.62, 0.0), (0.62, -0.060), (0.88, 0.038), (0.88, -0.038)] {
        small.push(Dial { at: slope(a, y, 0.009), r: 0.0255, reads: 0.3 + 0.35 * (a + y * 4.0).fract() });
    }
    b.rides("small dial cups", small.iter().fold(Mesh::default(), |m, d| m.with(&turned(d.at - normal * 0.007, normal, &[[0.0, 0.029], [0.007, 0.028], [0.008, 0.026]], 40))), Finish::Black, 0.3, "dash");
    dials(b, "small dials", &small, normal, Finish::Chrome, 0.001, "dash");
    let mut air = Mesh::default();
    for y in [0.047f32, -0.047] {
        air.add(&flat(slope(0.16, y, 0.007), [0.040, 0.030, 0.003]));
        for i in 0..6 { air.add(&flat(slope(0.16 + 0.05 * (i as f32 - 2.5), y, 0.014), [0.036, 0.0015, 0.007])); }
    }
    for i in 0..7 { air.add(&flat(slope(0.42, -0.072 + 0.024 * i as f32, 0.010), [0.008, 0.012, 0.007])); }
    b.rides("air vents and switches", air, Finish::Black, 1.0, "dash");
    // an open gate of polished steel, a bare lever with a black ball
    b.rides("gear gate", boxed(c(1.880, 0.0, 0.449), [0.055, 0.004, 0.066], 0.003), Finish::Steel, 0.4, "floor tub");
    let mut slot = boxed(c(1.880, 0.0, 0.4522), [0.036, 0.0012, 0.004], 0.0008);
    for y in [-0.033f32, 0.0, 0.033] { slot.add(&boxed(c(1.880, y, 0.4522), [0.0042, 0.0012, 0.046], 0.0008)); }
    b.rides("gate slots", slot, Finish::Black, 0.05, "floor tub");
    stick(b, c(1.880, 0.0, 0.450), 0.130, (0.023, Finish::Black), false, "floor tub");
    b.rides("ash tray", boxed(c(2.050, 0.0, 0.446), [0.052, 0.006, 0.050], 0.004), Finish::Steel, 0.4, "floor tub");
    b.rides("console lid", boxed(c(2.250, 0.0, 0.450), [0.088, 0.010, 0.110], 0.008), Finish::Leather, 0.6, "floor tub");
    b.rides("hand brake", rod(c(1.960, 0.158, 0.310), c(1.750, 0.158, 0.390), 0.010), Finish::Black, 0.8, "floor tub");
    pedals(b, c(1.440, 0.280, 0.300), 3, 0.085, "front bulkhead");
    b.lump("heater box", boxed(c(1.190, -0.02, 0.560), [0.170, 0.070, 0.062], 0.02), Finish::Black, 9.0, "heater box");
    for y in [0.10, -0.14] { b.bolt_once("heater box", "front bulkhead", c(1.290, y, 0.560), 6.0); }
    b.rides("mirror", boxed(c(1.850, 0.0, 0.975), [0.100, 0.026, 0.010], 0.009).with(&rod(c(1.855, 0.0, 0.985), c(1.872, 0.0, 1.025), 0.006)), Finish::Chrome, 0.4, "screen header");
    b.rides("mirror face", boxed(c(1.861, 0.0, 0.975), [0.094, 0.021, 0.001], 0.001), Finish::Mirror, 0.05, "screen header");
    b.rides("sun visor ~", Mesh::grid(12, 36, |s, t| FORM.top(1.905 + 0.130 * s, 0.09 + 0.36 * t, -0.055 - 0.006 * s)).thick(0.010), Finish::Lining, 0.4, "screen header");
}

fn joints(b: &mut Bench) {
    for (x, y, reach, kn) in [
        ("front wing ~", "scuttle panel", 0.05, 5.0), ("front wing ~", "hinge post ~", 0.15, 8.0), ("front wing ~", "front wheel tub ~", 0.05, 6.0), ("scuttle panel", "scuttle upper beam", 0.14, 6.0),
        ("quarter panel ~", "roof", 0.05, 8.0), ("quarter panel ~", "lock post ~", 0.15, 8.0), ("quarter panel ~", "rear wheel tub ~", 0.05, 6.0), ("quarter panel ~", "rear upper rail ~", 0.30, 6.0),
        ("roof", "roof rail ~", 0.07, 8.0), ("roof", "hoop frame", 0.09, 7.0), ("roof", "screen header", 0.07, 7.0),
        ("sill panel ~", "main rail ~", 0.12, 6.0), ("sill panel ~", "quarter panel ~", 0.03, 5.0), ("sill panel ~", "front wing ~", 0.03, 5.0),
        ("door casing ~", "front door ~", 0.08, 2.5), ("door beam ~", "front door ~", 0.09, 9.0), ("window lift ~", "front door ~", 0.08, 7.0), ("hood frame", "hood", 0.03, 3.0), ("boot lid frame", "boot lid", 0.03, 3.0),
    ] {
        b.weld(x, y, reach, 0.05, kn);
    }
    for (x, y, reach) in [("windscreen", "screen header", 0.09), ("windscreen", "scuttle panel", 0.05), ("windscreen", "screen pillar ~", 0.09), ("rear window", "roof", 0.05), ("quarter glass ~", "quarter panel ~", 0.04), ("quarter glass ~", "roof", 0.04)] {
        b.weld(x, y, reach, 0.05, 2.5);
    }
    b.weld("front door glass ~", "window lift ~", 0.17, 0.10, 2.5);
    b.bolt("hood frame", "scuttle panel", FORM.top(1.190, 0.45, -0.025), 12.0);
    b.bolt("hood frame", "front valance", FORM.top(0.110, 0.300, -0.020), 7.0);
    b.bolt("boot lid frame", "roof", FORM.top(2.890, 0.36, -0.020), 12.0);
    b.bolt("boot lid frame", "tail panel", c(4.000, 0.40, 0.745), 7.0);
    for z in [0.330, 0.600] {
        b.bolt("front door ~", "hinge post ~", FORM.side(1.350, z, -0.030), 22.0);
    }
    b.bolt("front door ~", "lock post ~", FORM.side(2.420, 0.560, -0.030), 18.0);
}

fn make() -> (Vec<Piece>, Vec<Fix>) {
    let mut b = Bench::default();
    let k = cut();
    frame(&mut b);
    works(&mut b);
    inside(&mut b);
    let s = k.dress(&mut b);
    face(&mut b, &k, &s.nose, &s.all);
    back(&mut b, &k, &s.tail, &s.all);
    trim(&mut b, &k, &s.all);
    joints(&mut b);
    b.done()
}
