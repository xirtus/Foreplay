// SPDX-License-Identifier: MPL-2.0
//! Velvet, second drawing: the same wedge measured off side views and photographs of the parts.
//! The nose is fuller and tucks under early, lamps hang under two bright blades, the rear falls in
//! one straight line, and the cabin has its square hoods, sloping middle panel and pleated chairs.
//! Tub, engine and wheels are those of the first (`velvet`).

use crate::chassis::{Coupe, Mid};
use crate::damask_cabin::{Board, hoop};
use crate::damask_v2::{cut_of, ring};
use crate::hardtop::Cut;
use crate::kit::{Bench, Car, Finish, Piece, boxed, rod, turned};
use crate::muscle::{Chair, Clock, clocks, frame as hem, knobs, rim, spokes};
use crate::rig::Fix;
use crate::shape::{Curve, Mesh, ease};
use crate::velvet;
use crate::tailor::*;
use crate::works::{bead, beam, glide, rim_of, smooth_max};
use bevy_math::{Vec2, Vec3};

pub const CAR: Car = Car { name: "velvet-v2", make, ..velvet::CAR };

const FORM: Form = Form { skin: body, axle: 0.800, rear: 3.315, tail: 4.080 };

fn c(x: f32, y: f32, z: f32) -> Vec3 { FORM.c(x, y, z) }
fn r(p: Vec3) -> Vec3 { FORM.r(p) }

fn sweep(y: f32) -> f32 { 0.150 * (y / 0.80).abs().powf(2.7) }
fn nose(y: f32, z: f32) -> f32 {
    glide(&[[0.17, 0.600], [0.22, 0.480], [0.27, 0.330], [0.32, 0.205], [0.38, 0.110], [0.44, 0.058], [0.495, 0.022], [0.522, 0.000], [0.542, 0.004], [0.575, 0.040], [0.62, 0.20]], z) + sweep(y)
}
fn tail(y: f32, z: f32) -> f32 {
    glide(&[[0.24, 3.52], [0.32, 3.72], [0.40, 3.90], [0.48, 4.010], [0.545, 4.045], [0.66, 4.050], [0.72, 4.060], [0.765, 4.080], [0.80, 4.060], [0.86, 3.95]], z) - 0.075 * (y / 0.85).abs().powf(2.8)
}
fn shoulder(x: f32) -> f32 {
    glide(&[[0.00, 0.540], [0.10, 0.580], [0.30, 0.640], [0.50, 0.683], [0.80, 0.727], [1.10, 0.750], [1.50, 0.762], [2.30, 0.766], [2.65, 0.788], [2.95, 0.828], [3.25, 0.848], [3.55, 0.840], [3.85, 0.806], [4.06, 0.764]], x)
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
    let line = glide(&[[1.70, 1.000], [1.85, 1.052], [2.00, 1.080], [2.20, 1.095], [2.45, 1.100], [2.65, 1.096], [2.85, 1.082], [3.05, 1.056], [3.30, 1.014], [3.60, 0.946], [3.90, 0.858], [4.06, 0.792], [4.2, 0.71]], x);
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
    one(FORM.axle, 0.300, 0.342).min(one(FORM.rear, 0.3175, 0.354))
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
    poly(q.x, q.z, &[[1.372, 0.274], [1.356, 0.500], [1.376, 0.690], [1.425, 0.758], [2.480, 0.772], [2.448, 0.560], [2.358, 0.274]], 0.012)
}
fn sill(q: Vec3) -> f32 {
    if q.y < 0.50 { return 1.0; }
    (1.10 - q.x).max(q.x - 3.02).max(q.z - 0.270)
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
    poly(q.x, q.z, &[[1.470, 0.780], [1.880, 1.022], [1.940, 1.040], [2.470, 1.046], [2.425, 0.780]], 0.014).max(0.030 - screen(q))
}
fn quarter(q: Vec3) -> f32 {
    if q.y < 0.40 || q.z < 0.7 { return 1.0; }
    poly(q.x, q.z, &[[2.498, 0.784], [2.545, 1.046], [2.765, 1.036], [2.672, 0.880], [2.605, 0.798], [2.585, 0.784]], 0.012)
}
fn none(_: Vec3) -> f32 { 1.0 }

const PILLAR: [[f32; 3]; 3] = [[1.500, 0.700, 0.812], [1.690, 0.610, 0.930], [1.880, 0.520, 1.035]];

fn cut() -> Cut {
    Cut {
        coupe: Coupe::outline(FORM, [1.260, 2.440], [0.178, 0.770], PILLAR, 2.72, 0.90),
        cell: 0.0088, wide: 0.96, arch, low, nose: front, hood, scuttle, door, sill, roof, deck: none, boot, tail: stern, screen, rear, glass, quarter,
        vent: Some([[1.815, 0.784], [1.925, 1.036]]), over: Finish::Paint, cloth: (mild, 0.9), bright: true, behind: None, bed: None,
    }
}

fn chassis() -> Mid {
    Mid {
        form: FORM, fore: 1.260, aft: 2.420, floor: 0.178, cowl: [1.330, 0.722], belt: 0.745, hoop: [2.500, 1.048],
        pillar: PILLAR,
        rails: [0.330, 0.420], ends: [0.300, 3.840], deep: 0.050, bone: hot(), shell: mild(), mm: 1.2, kg: 1.40, look: Finish::Under, fat: 1.20, tunnel: 0.130, arch: [0.655, 0.690],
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
    // a long mouth right under the lip, its ends leaning in; the lamps hang before the skin
    let open = cut_of(&[[-0.405, 0.392], [0.405, 0.392], [0.438, 0.494], [-0.438, 0.494]], 0.008);
    let mouth = |p: Vec3| open(p.x, p.y);
    let low = cut_of(&[[-0.330, 0.268], [0.330, 0.268], [0.345, 0.312], [-0.345, 0.312]], 0.010);
    b.sheet("front valance", fold(nose.drop(mouth).drop(|p| low(p.x, p.y)), 0.002, 0.014).both(), Finish::Paint, 0.9, 6.0, &steel);
    let hole = rim_of(&nose.keep(mouth).both(), 400);
    let mid = hole.iter().sum::<Vec3>() / 400.0;
    b.sheet("grille surround", funnel(&hole, mid, [0.01, 0.05], Vec3::NEG_Z, 0.004, 0.070), Finish::Black, 1.5, 0.9, &plastic());
    b.rides("grille moulding", bead(&hole.iter().map(|p| mid + (*p - mid) * Vec3::new(0.990, 0.955, 1.0) + Vec3::NEG_Z * 0.006).collect::<Vec<_>>(), 0.0030, 0.0052, true), Finish::Chrome, 0.3, "front valance");
    let on = |y: f32, z: f32| FORM.front(y, z, -0.056);
    b.sheet("grille", Mesh::grid(10, 60, |s, t| FORM.front(0.432 * (2.0 * t - 1.0), 0.386 + 0.114 * s, -0.070)), Finish::Black, 2.0, 1.0, &plastic());
    let mut net = Mesh::default();
    for i in 0..15 {
        let z = 0.396 + 0.0068 * i as f32;
        net.add(&bead(&(0..=50).map(|j| on(0.424 * (j as f32 / 25.0 - 1.0), z)).collect::<Vec<_>>(), 0.0010, 0.0050, false));
    }
    for i in 0..61 {
        let y = 0.0140 * (i as f32 - 30.0);
        net.add(&bead(&(0..=5).map(|j| on(y, 0.392 + 0.0205 * j as f32)).collect::<Vec<_>>(), 0.0010, 0.0036, false));
    }
    b.rides("grille net", net, Finish::Cladding, 0.8, "grille");
    b.rides("valance dark", Mesh::grid(4, 40, |s, t| FORM.front(0.350 * (2.0 * t - 1.0), 0.262 + 0.056 * s, -0.040)), Finish::Under, 0.4, "front bumper bar");
    // a chin below, drawn in at its ends, that sends the air to the radiator
    b.rides("front chin", Mesh::grid(14, 90, |s, t| {
        let y = 0.520 * (2.0 * t - 1.0);
        let round = (y.abs() / 0.520).powi(5);
        c(0.296 - 0.040 * s.powf(1.4) + 0.110 * round, y, 0.318 - 0.112 * s + 0.030 * round * s)
    }).thick(0.004), Finish::Paint, 1.0, "front valance");
    // two bright blades that follow the lip round the corner, thick in front and thin behind
    let blade: Vec<Vec3> = (0..=70).map(|i| {
        let y = 0.440 + 0.352 * i as f32 / 70.0;
        FORM.front(y, 0.520, 0.0)
    }).collect();
    let turn = blade[blade.len() - 1];
    let mut run = blade;
    for i in 1..=14 { run.push(FORM.side(FORM.r(turn).x + 0.012 * i as f32, 0.521, 0.0)); }
    let n = run.len() as f32;
    let out = |i: usize| { let (a, z) = (run[i.saturating_sub(1)], run[(i + 1).min(run.len() - 1)]); let d = (z - a).normalize(); Vec3::new(-d.z, 0.0, d.x).normalize() * if d.x * 1.0 >= 0.0 { 1.0 } else { -1.0 } };
    let section = [[-0.010f32, 0.017f32], [0.010, 0.015], [0.030, 0.007], [0.038, -0.002], [0.034, -0.011], [0.020, -0.016], [-0.010, -0.017]];
    let guard = Mesh::grid(run.len() - 1, section.len() - 1, |s, t| {
        let i = (s * (n - 1.0)).round() as usize;
        let f = i as f32 / (n - 1.0);
        let slim = (1.0 - 0.62 * ease(0.70, 1.0, f)) * (0.55 + 0.45 * ease(0.0, 0.035, f));
        let [o, h] = section[(t * 6.0).round() as usize];
        run[i] + out(i) * (o * slim) + Vec3::Y * (h * slim)
    });
    b.sheet("front bumper ~", guard, Finish::Chrome, 2.0, 2.6, &hot());
    // under each blade a square lamp in a chrome box
    let (y0, y1) = (0.485f32, 0.672f32);
    let at = |u: f32, z: f32, d: f32| { let y = y0 + (y1 - y0) * u; let p = FORM.front(y, 0.500, 0.0); Vec3::new(y, z, p.z + d) };
    let edge = ring(&[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], 0.0, 0.05);
    let house = |grow: f32, d: f32| edge.iter().map(|p| { let q = at(p.x, 0.425 + 0.074 * p.y, d); q + Vec3::new((p.x - 0.5) * 2.0 * grow, (p.y - 0.5) * 2.0 * grow, 0.0) }).collect::<Vec<_>>();
    let (rear, fore) = (house(0.002, -0.085), house(0.004, 0.012));
    let m = edge.len();
    b.rides("turn lamp housing ~", Mesh::grid(3, m, |s, t| { let i = (t * m as f32).round() as usize % m; rear[i].lerp(fore[i], s) }), Finish::Chrome, 0.4, "front valance");
    b.rides("turn lamp frame ~", bead(&house(0.002, 0.013), 0.0045, 0.0035, true), Finish::Chrome, 0.1, "front valance");
    let lens = |a: f32, z: f32| Mesh::grid(24, 60, |s, t| { let u = a + (z - a) * t; at(u, 0.4275 + 0.069 * s, 0.013 + 0.0012 * ((t * 60.0 * (z - a)).fract() - 0.5).abs()) });
    b.rides("fog lamp ~", lens(0.03, 0.97), Finish::Fluted, 0.3, "front valance");
    b.rides("fog lamp back ~", Mesh::grid(16, 30, |s, t| at(0.02 + 0.96 * t, 0.427 + 0.070 * s, 0.005 - 0.042 * (1.0 - s) * ease(0.0, 0.40, s) * (1.0 - (2.0 * t - 1.0).powi(2)))), Finish::Mirror, 0.2, "front valance");
    b.sheet("front bumper bar", beam(&[c(0.300, -0.60, 0.440), c(0.205, -0.36, 0.440), c(0.185, 0.0, 0.440), c(0.205, 0.36, 0.440), c(0.300, 0.60, 0.440)], 0.016, 0.026), Finish::Under, 2.0, 7.0, &hot());
    b.sheet("bumper arm ~", beam(&[c(0.212, 0.340, 0.432), c(0.250, 0.332, 0.370), c(0.300, 0.330, 0.280)], 0.014, 0.026), Finish::Under, 2.0, 1.4, &hot());
    b.rides("front plate", boxed(FORM.front(0.0, 0.330, 0.040), [0.152, 0.052, 0.0015], 0.001), Finish::White, 0.3, "front valance");
    // the lids the lamps come up from, and the lamps asleep under them
    b.stage = 7;
    let lid = |q: Vec3| if q.z < 0.516 { 1.0 } else { poly(q.x, q.y, &[[0.150, 0.455], [0.205, 0.705], [0.470, 0.748], [0.500, 0.735], [0.470, 0.500]], 0.022) };
    let plate = k.plate(all, lid, 0.0022);
    b.rides("lamp lid gap ~", bead(&rim_of(&all.keep(|p| lid(r(p)) - 0.0025).offset(0.0002), 260), 0.0022, 0.0014, true), Finish::Black, 0.05, "front wing ~");
    b.rides("lamp lid ~", plate, Finish::Paint, 1.2, "front wing ~");
    let deep = FORM.top(0.350, 0.600, -0.095);
    round_lamp(b, "headlamp", deep, Vec3::new(0.0, 0.62, 0.78), 0.066, Finish::Chrome, "front wing ~");
    b.lump("lamp motor ~", turned(deep + Vec3::new(-0.13, 0.0, -0.02), Vec3::X, &[[0.0, 0.0], [0.0, 0.030], [0.085, 0.030], [0.09, 0.0]], 28), Finish::Black, 1.4, "lamp motor ~");
    for (x, y, reach, kn) in [("front valance", "front wing ~", 0.05, 5.0), ("grille surround", "front valance", 0.05, 3.0), ("grille", "grille surround", 0.06, 2.5), ("front bumper ~", "front valance", 0.06, 5.0), ("front bumper ~", "front bumper bar", 0.20, 6.0), ("front valance", "front bumper bar", 0.14, 4.0), ("front bumper bar", "bumper arm ~", 0.06, 16.0), ("bumper arm ~", "front post ~", 0.13, 18.0)] {
        b.weld(x, y, reach, 0.05, kn);
    }
    b.bolt("lamp motor ~", "front wing ~", FORM.top(0.350, 0.520, -0.02), 3.0);
}

fn back(b: &mut Bench, tail: &Mesh) {
    b.stage = 5;
    let lamp = |p: Vec3| { let q = r(p); square(q.y, q.z, [0.420, 0.580], [0.760, 0.698], 0.010).max(3.8 - q.x) };
    let mesh = |p: Vec3| { let q = r(p); square(q.y, q.z, [-0.280, 0.455], [0.280, 0.532], 0.012).max(3.7 - q.x) };
    b.sheet("tail panel", fold(tail.drop(lamp).drop(mesh), 0.002, 0.012).both(), Finish::Paint, 0.9, 7.0, &mild());
    b.stage = 8;
    let pan = tail.clone().refine(0.030).keep(lamp).refine(0.006);
    b.sheet("tail lamp housing ~", pan.clone().offset(-0.024).hem(0.002, 0.003, |_| true), Finish::Black, 1.5, 0.8, &plastic());
    let lens = |y0: f32, y1: f32, z0: f32, z1: f32| pan.keep(|p| square(r(p).y, p.y, [y0, z0], [y1, z1], 0.006)).offset(-0.004).hem(0.002, 0.014, |_| true);
    b.rides("tail lamp ~", lens(0.428, 0.752, 0.641, 0.690), Finish::Red, 0.4, "tail lamp housing ~");
    b.rides("tail turn lamp ~", lens(0.545, 0.752, 0.588, 0.637), Finish::Amber, 0.2, "tail lamp housing ~");
    b.rides("reversing lamp ~", lens(0.428, 0.540, 0.588, 0.637), Finish::White, 0.1, "tail lamp housing ~");
    b.rides("tail lamp frame ~", bead(&rim_of(&pan.offset(0.001), 240), 0.0040, 0.0040, true), Finish::Chrome, 0.2, "tail panel");
    b.rides("tail grille", tail.keep(mesh).offset(-0.020).both().with(&(0..8).fold(Mesh::default(), |m, i| m.with(&line(&(0..=40).map(|j| FORM.back(0.276 * (j as f32 / 20.0 - 1.0), 0.460 + 0.0096 * i as f32, -0.006)).collect::<Vec<_>>(), 0.0016, 0.0060)))), Finish::Black, 1.0, "tail panel");
    // a slim blade each side of the plate, drawn along the tail and round the corner
    let mut line: Vec<Vec3> = (0..=26).map(|i| FORM.back(0.330 + 0.0145 * i as f32, 0.553, 0.0)).collect();
    let end = r(line[line.len() - 1]).x;
    line.extend((1..=14).map(|i| FORM.side(end - 0.012 * i as f32, 0.553, 0.0)));
    for _ in 0..3 {
        let was = line.clone();
        for i in 1..line.len() - 1 { line[i] = (was[i - 1] + was[i] * 2.0 + was[i + 1]) * 0.25; }
    }
    let n = line.len() - 1;
    let out = |i: usize| { let d = (line[(i + 1).min(n)] - line[i.saturating_sub(1)]).normalize(); Vec3::new(d.z, 0.0, -d.x).normalize() };
    let section = [[0.004f32, 0.017f32], [0.018, 0.0155], [0.026, 0.009], [0.029, 0.0], [0.026, -0.009], [0.018, -0.0155], [0.004, -0.017]];
    let guard = Mesh::grid(n, section.len() - 1, |s, t| {
        let i = (s * n as f32).round() as usize;
        let slim = (1.0 - 0.55 * ease(0.75, 1.0, s)) * (0.60 + 0.40 * ease(0.0, 0.04, s));
        let [o, h] = section[(t * 6.0).round() as usize];
        line[i] + out(i) * (o * slim) + Vec3::Y * (h * slim)
    }).flipped();
    b.sheet("rear bumper ~", guard, Finish::Chrome, 2.0, 3.2, &hot());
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
    let fan = |q: Vec3| if q.y < 0.40 || q.z < 0.7 { 1.0 } else { poly(q.x, q.z, &[[2.798, 1.030], [2.850, 1.006], [2.918, 0.935], [2.800, 0.858], [2.650, 0.794], [2.640, 0.800], [2.700, 0.880]], 0.008) };
    b.rides("quarter louvre bed ~", k.plate(all, fan, 0.0012), Finish::Black, 0.4, "quarter panel ~");
    let mut slat = Mesh::default();
    for i in 0..13 {
        let z = 0.806 + 0.0160 * i as f32;
        let run: Vec<f32> = (0..=60).map(|j| 2.60 + 0.31 * j as f32 / 60.0).filter(|x| fan(r(FORM.side(*x, z, 0.0))) < -0.006).collect();
        if run.len() > 3 { slat.add(&bead(&run.iter().map(|x| FORM.side(*x, z, 0.0045)).collect::<Vec<_>>(), 0.0058, 0.0026, false)); }
    }
    b.rides("quarter louvres ~", slat, Finish::Black, 0.4, "quarter panel ~");
    b.rides("quarter post trim ~", line(&k.along(&[[2.462, 0.784], [2.508, 1.040]], 0.0020), 0.0100, 0.0024), Finish::Chrome, 0.2, "roof");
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
    // a square lock and a square button beside a dark hollow for the fingers
    let m = |x: f32| FORM.side(x, 0.640, 0.0);
    b.rides("door handle ~", [2.402f32, 2.352].iter().fold(Mesh::default(), |a, x| a.with(&boxed(m(*x), [0.004, 0.0195, 0.0195], 0.003))), Finish::Chrome, 0.2, "front door ~");
    b.rides("door handle pocket ~", boxed(m(2.310), [0.0024, 0.0195, 0.0190], 0.002), Finish::Black, 0.1, "front door ~");
    b.rides("door lock ~", turned(m(2.402) + Vec3::X * 0.004, Vec3::X, &[[0.0, 0.0085], [0.002, 0.0080], [0.002, 0.0]], 28), Finish::Steel, 0.05, "front door ~");
    b.stage = 8;
    for (n, x, z, f, on) in [("front side marker ~", 0.330f32, 0.482f32, Finish::Amber, "front wing ~"), ("rear side marker ~", 3.800, 0.560, Finish::Red, "quarter panel ~")] {
        let zone = move |q: Vec3| square(q.x, q.z, [x - 0.058, z - 0.018], [x + 0.058, z + 0.018], 0.004).max(0.6 - q.y);
        b.rides(n, k.plate(all, zone, 0.005), f, 0.1, on);
        b.rides(&format!("{} frame ~", n.trim_end_matches(" ~")), bead(&rim_of(&all.keep(|p| zone(r(p)) - 0.002).offset(0.002), 140), 0.003, 0.003, true), Finish::Chrome, 0.05, on);
    }
}

/// The cabin: a padded dash with two square hoods, a panel that slopes from it down to the box
/// between the chairs and spreads into wings at the top, and a quilted wall behind.
fn inside(b: &mut Bench) {
    b.stage = 5;
    let m = chassis();
    let chair = Chair { wide: 0.246, long: 0.480, tall: 0.560, lean: 0.300, hug: 0.034, pitch: 0.044, across: true, quilt: false, neck: [0.22, 0.16] };
    let front = c(1.660, 0.375, 0.300);
    let [skin, welts] = chair.sew(front);
    let shell = Bucket { front, wide: 0.216, tall: 0.500, lean: 0.170, sewn: Sewn::Along, rest: Rest::None, hug: 0.0, kg: 14.0 };
    bucket_in(b, &shell, 0.182, Some(skin));
    b.inner("seat welts ~", welts, Finish::Leather, 0.1, "seat ~");
    // a head rest of its own on two short posts
    let (sn, cs) = 0.300f32.sin_cos();
    let neck = front + Vec3::new(0.0, -0.045 + 0.640 * cs, -0.425 - 0.640 * sn);
    let rest = Mesh::grid(40, 64, |s, t| {
        let (a, q) = (std::f32::consts::PI * s, t * std::f32::consts::TAU);
        let e = |v: f32, k: f32| v.signum() * v.abs().powf(k);
        let ring = e(a.sin(), 0.45);
        let p = Vec3::new(0.118 * ring * e(q.cos(), 0.55), 0.078 * e(a.cos(), 0.55), 0.046 * ring * e(q.sin(), 0.70));
        neck + Vec3::new(p.x * (1.0 - 0.10 * p.y / 0.078), p.y * cs + p.z * sn, p.z * cs - p.y * sn)
    });
    b.inner("head rest ~", rest, Finish::Leather, 1.4, "seat ~");
    let post = |y: f32| rod(neck + Vec3::new(y, -0.115 * cs, 0.115 * sn), neck + Vec3::new(y, -0.03, 0.01), 0.006);
    b.inner("head rest posts ~", post(0.045).with(&post(-0.045)), Finish::Chrome, 0.3, "seat ~");
    for x in [1.76, 2.04] {
        for y in [0.24, 0.52] { b.bolt("seat shell ~", "floor tub", c(x, y, 0.195), 8.0); }
    }
    b.rides("carpet", Mesh::grid(60, 60, |s, t| { let (x, y) = (1.285 + 1.115 * s, -0.690 + 1.38 * t); c(x, y, m.carpet(x, y) + 0.010) }), Finish::Carpet, 6.0, "floor tub");
    b.rides("sill trim ~", Mesh::grid(50, 20, |s, t| { let x = 1.36 + 1.03 * s; let y = FORM.side(x, 0.30, 0.0).x; c(x, y - 0.150 + 0.115 * ease(0.4, 1.0, t), 0.200 + 0.125 * ease(0.0, 0.6, t)) }).flipped(), Finish::Carpet, 1.0, "floor tub");
    // the wall behind the chairs swells between two seams, under a thick roll
    b.rides("rear trim", Mesh::grid(50, 120, |s, t| {
        let (y, z) = (-0.66 + 1.32 * t, 0.240 + 0.560 * s);
        let u = y.abs() / 0.225;
        let swell = 0.040 * (1.0 - (u.min(1.0)).powf(2.6)) * ease(0.0, 0.25, s) - 0.006 * (-((u - 1.0) / 0.03).powi(2)).exp();
        c(2.408 + 0.045 * s - swell, y, z)
    }), Finish::Leather, 3.0, "engine bulkhead");
    let roll: Vec<Vec3> = (0..=50).map(|i| c(2.430, -0.64 + 1.28 * i as f32 / 50.0, 0.818)).collect();
    b.rides("rear roll", Mesh::sweep(&roll, &crate::kit::ellipse(0.036, 0.030, 24), true, true, |_| Vec3::Y, |t| (1.0 - (2.0 * t - 1.0).abs().powi(14)).max(0.02).sqrt()), Finish::Leather, 1.0, "engine bulkhead");

    // dash: a box with a rounded edge before driver and middle, a tray before the passenger
    let half = 0.665;
    let shelf = Curve::new(&[[1.405, 0.752], [1.440, 0.768], [1.500, 0.772], [1.545, 0.766], [1.568, 0.750], [1.576, 0.728], [1.566, 0.680], [1.552, 0.620], [1.545, 0.585], [1.520, 0.566], [1.440, 0.556]]);
    let face = |s: f32, y: f32| {
        let [x, z] = shelf.at(shelf.len() * s);
        let tray = ease(-0.415, -0.475, y);
        let lip = ease(1.46, 1.55, x);
        Vec3::new(x + 0.045 * (y / half).abs().powi(6) - 0.045 * tray * lip, y, z - 0.052 * tray * ease(0.700, 0.745, z) * (1.0 - 0.75 * ease(1.500, 1.530, x)))
    };
    b.sheet("dash", Mesh::grid(80, 190, |s, t| { let p = face(s, half * (2.0 * t - 1.0)); c(p.x, p.y, p.z) }), Finish::Leather, 2.0, 8.0, &grp());
    b.weld("dash", "scuttle upper beam", 0.20, 0.12, 5.0);
    let mut slot = Mesh::default();
    let mut lips = Mesh::default();
    for (y, w) in [(0.10f32, 0.10f32), (-0.34, 0.10)] {
        let l: Vec<Vec3> = ring(&[[1.447, y - w], [1.447, y + w], [1.469, y + w], [1.469, y - w]], 0.010, 0.006).iter().map(|p| c(p.x, p.y, 0.7735)).collect();
        lips.add(&bead(&l, 0.0040, 0.0030, true));
        slot.add(&boxed(c(1.458, y, 0.7728), [w - 0.004, 0.0012, 0.008], 0.001));
    }
    b.rides("screen vents", slot, Finish::Under, 0.1, "dash");
    b.rides("screen vent lips", lips, Finish::Black, 0.2, "dash");

    // the hoods stand out toward the driver, square with round corners, the clocks deep in them
    let pods = Board { o: c(1.560, 0.372, 0.712), lean: 0.10 };
    let r0 = 0.0600f32;
    let mut hoods = Mesh::default();
    for u in [-0.103f32, 0.103] {
        let on = Board { o: pods.at(u, 0.0, 0.0), lean: pods.lean };
        let line = ring(&[[-0.080, -0.079], [0.080, -0.079], [0.080, 0.079], [-0.080, 0.079]], 0.040, 0.005);
        hoods.add(&hoop(on, &line, Vec2::new(0.080, 0.079), &[[-0.080, -0.010], [0.010, -0.003], [0.052, 0.000], [0.064, 0.003], [0.068, 0.008], [0.064, 0.013], [0.040, 0.015], [0.002, 0.018]], |_| 0.0));
        hoods.add(&Mesh::grid(4, line.len(), |s, t| { let p = line[(t * line.len() as f32).round() as usize % line.len()] * (0.80 * s); on.at(p.x, p.y, 0.002) }));
    }
    b.rides("dial pods", hoods, Finish::Leather, 1.8, "dash");
    let deep = Board { o: pods.at(0.0, 0.0, 0.010), lean: pods.lean };
    clocks(b, "clock", deep, &[
        Clock { at: [-0.103, 0.0], r: r0, sweep: [-135.0, 135.0], marks: 37, says: &["0", "20", "40", "60", "80", "100", "120", "140", "160", "200"], reads: 0.0, name: "MPH" },
        Clock { at: [0.103, 0.0], r: r0, sweep: [-135.0, 135.0], marks: 33, says: &["0", "1", "2", "3", "4", "5", "6", "7", "8"], reads: 0.11, name: "RPM" },
    ], Finish::Chrome, 0.007, "dash");
    let gap = Board { o: pods.at(0.0, -0.005, 0.0), lean: pods.lean };
    b.rides("warning lamps", [-0.012f32, 0.012].iter().fold(Mesh::default(), |a, u| a.with(&gap.knob(*u, 0.010, &[[0.0, 0.0062], [0.012, 0.0060], [0.015, 0.0040], [0.016, 0.0]]))), Finish::Amber, 0.05, "dash");
    b.rides("warning lamp rims", [-0.012f32, 0.012].iter().fold(Mesh::default(), |a, u| a.with(&gap.knob(*u, 0.010, &[[0.0, 0.0085], [0.012, 0.0085], [0.013, 0.0062]]))), Finish::Chrome, 0.05, "dash");

    // two square air grilles, and between them a padded block with a red button
    let mid = Board { o: c(1.5725, 0.0, 0.690), lean: -0.17 };
    let (mut frames, mut dark, mut blades) = (Mesh::default(), Mesh::default(), Mesh::default());
    for u in [-0.030f32, 0.190] {
        let sq = ring(&[[u - 0.043, -0.041], [u + 0.043, -0.041], [u + 0.043, 0.041], [u - 0.043, 0.041]], 0.004, 0.008);
        frames.add(&hem(mid, &sq, 0.006, [0.0030, 0.0036]));
        dark.add(&mid.slab([u, 0.0, 0.000], [0.042, 0.040, 0.0030], 0.001));
        for i in 0..6 { blades.add(&mid.slab([u, 0.0136 * (i as f32 - 2.5), 0.0055], [0.040, 0.0018, 0.0030], 0.0008)); }
        for k in [-0.0145f32, 0.0145] { blades.add(&mid.slab([u + k, 0.0, 0.0075], [0.0013, 0.039, 0.0020], 0.0006)); }
        frames.add(&mid.slab([u, 0.0, 0.0095], [0.0085, 0.0065, 0.0025], 0.0015));
    }
    b.rides("air grille shafts", dark, Finish::Under, 0.2, "dash");
    b.rides("air grille blades", blades, Finish::Black, 0.3, "dash");
    b.rides("air grille frames", frames, Finish::Chrome, 0.2, "dash");
    b.rides("dash block", mid.slab([0.080, -0.004, 0.010], [0.046, 0.044, 0.022], 0.008), Finish::Leather, 0.4, "dash");
    b.rides("hazard button", mid.knob(0.080, 0.002, &[[0.030, 0.0095], [0.038, 0.0095], [0.040, 0.0060], [0.040, 0.0]]), Finish::Red, 0.05, "dash");
    b.rides("hazard button rim", mid.knob(0.080, 0.002, &[[0.030, 0.0125], [0.034, 0.0122], [0.035, 0.0098]]), Finish::Chrome, 0.03, "dash");

    // the middle panel: a slope that spreads into two stitched wings under the dash
    let o = Board { o: c(1.632, 0.0, 0.528), lean: 0.62 };
    let wing = |u: f32| { let k = ((u.abs() - 0.098) / 0.210).clamp(0.0, 1.0); 0.112 - 0.050 * k };
    let low = |u: f32| { let k = ((u.abs() - 0.086) / 0.222).clamp(0.0, 1.0); -0.130 + 0.186 * k.powf(0.42) };
    let edge = |t: f32| 0.308 * (2.0 * t - 1.0);
    b.rides("middle panel", Mesh::grid(30, 160, |s, t| { let u = edge(t); let (a, z) = (low(u), wing(u).max(low(u) + 0.002)); o.at(u, a + (z - a) * s, -0.040 * ((u.abs() - 0.10).max(0.0) / 0.21).powi(2)) }).thick(0.006), Finish::Cladding, 1.6, "dash");
    let welt = |d: f32| (0..=160).map(|i| { let u = edge(i as f32 / 160.0); o.at(u * (1.0 - d), low(u) + d, 0.003 - 0.040 * ((u.abs() - 0.10).max(0.0) / 0.21).powi(2)) }).collect::<Vec<_>>();
    b.rides("middle panel welt", bead(&welt(0.0), 0.0032, 0.0032, false), Finish::Leather, 0.2, "dash");
    let mut stitch = Mesh::default();
    for w in welt(0.009).windows(3).step_by(3) { stitch.add(&bead(&[w[0] + Vec3::Y * 0.001, w[2] + Vec3::Y * 0.001], 0.0007, 0.0007, false)); }
    b.rides("middle panel stitches", stitch, Finish::White, 0.01, "dash");
    let inlay = |x0: f32, x1: f32, z0: f32, z1: f32| ring(&[[x0, z0], [x1, z0], [x1, z1], [x0, z1]], 0.004, 0.008);
    b.rides("middle panel frame", hem(o, &inlay(-0.072, 0.026, -0.118, 0.096), 0.004, [0.0012, 0.0014]).with(&hem(o, &inlay(0.032, 0.074, -0.118, 0.034), 0.004, [0.0012, 0.0014])).with(&hem(o, &inlay(0.032, 0.112, 0.044, 0.096), 0.004, [0.0012, 0.0014])), Finish::Chrome, 0.2, "dash");
    let small = |v, says, name, reads| Clock { at: [0.000, v], r: 0.0215, sweep: [-60.0, 60.0], marks: 5, says, reads, name };
    clocks(b, "small clock", Board { o: o.at(0.0, 0.0, 0.009), lean: o.lean }, &[
        small(0.070, &["-", "+"], "AMPS", 0.52), small(0.017, &["E", "F"], "FUEL", 0.70), small(-0.036, &["C", "H"], "WATER", 0.45), small(-0.089, &["L", "H"], "OIL", 0.04),
    ], Finish::Chrome, 0.004, "dash");
    let (mut rims, mut keys, mut dots) = (Mesh::default(), Mesh::default(), Mesh::default());
    for i in 0..5 {
        let v = 0.076 - 0.0425 * i as f32;
        for (u, w) in if i == 2 { vec![(-0.0560f32, 0.0085f32), (-0.0355, 0.0085)] } else { vec![(-0.0455, 0.0155)] } {
            rims.add(&hem(o, &inlay(u - w - 0.002, u + w + 0.002, v - 0.0140, v + 0.0140), 0.005, [0.0014, 0.0022]));
            let tip = Board { o: o.at(u, v, 0.006), lean: o.lean + 0.16 };
            keys.add(&tip.slab([0.0, 0.0, 0.0], [w, 0.0115, 0.0045], 0.0015));
            dots.add(&tip.slab([0.0, 0.0050, 0.0044], [w * 0.62, 0.0010, 0.0005], 0.0002));
        }
    }
    b.rides("switch frames", rims, Finish::Chrome, 0.1, "dash");
    b.rides("switches", keys, Finish::Black, 0.2, "dash");
    b.rides("dial switch marks", dots, Finish::White, 0.01, "dash");
    // the wireless stands on end beside the clocks, sliders for the heater above it
    b.rides("radio", o.slab([0.053, -0.042, 0.004], [0.0185, 0.074, 0.0050], 0.002), Finish::Black, 1.4, "dash");
    b.rides("radio face", o.slab([0.060, -0.042, 0.0095], [0.0085, 0.044, 0.0008], 0.0005), Finish::Dial, 0.1, "dash");
    b.rides("radio keys", (0..5).fold(Mesh::default(), |a, i| a.with(&o.slab([0.0435, -0.042 + 0.0165 * (i as f32 - 2.0), 0.0110], [0.0046, 0.0070, 0.0034], 0.001))), Finish::Silver, 0.1, "dash");
    b.rides("dial radio pointer", o.slab([0.060, -0.030, 0.0108], [0.0078, 0.0007, 0.0004], 0.0002), Finish::Red, 0.01, "dash");
    b.rides("radio knobs", knobs(Board { o: o.at(0.0, 0.0, 0.008), lean: o.lean }, &[[0.053, 0.022], [0.053, -0.106]], 0.0100), Finish::Chrome, 0.2, "dash");
    b.rides("heater panel", o.slab([0.072, 0.070, 0.004], [0.038, 0.0235, 0.0030], 0.001), Finish::Black, 0.2, "dash");
    b.rides("heater keys", [(0.086f32, 0.080f32), (0.056, 0.060)].iter().fold(Mesh::default(), |a, (u, v)| a.with(&o.slab([*u, *v, 0.012], [0.0035, 0.0060, 0.0070], 0.001)).with(&o.slab([0.072, *v, 0.0072], [0.033, 0.0008, 0.0004], 0.0002))), Finish::Silver, 0.1, "dash");
    b.rides("lighter", o.knob(0.142, 0.066, &[[0.000, 0.0130], [0.004, 0.0125], [0.006, 0.0090], [0.018, 0.0088], [0.021, 0.0065], [0.021, 0.0]]), Finish::Chrome, 0.1, "dash");

    // the wheel: a thick leather ring, three broad black spokes and a round pad
    let helm = Board { o: c(1.745, 0.372, 0.692), lean: 0.36 };
    let wheel = 0.180;
    b.lump("steering wheel", rim(helm, wheel, [0.0140, 0.0150]), Finish::Leather, 2.0, "steering wheel");
    b.inner("wheel spokes", spokes(helm, wheel, 0.030, &[82.0, 180.0, 278.0], [0.0200, 0.0150], 2, 0.030), Finish::Black, 0.8, "steering wheel");
    b.inner("wheel pad", helm.knob(0.0, 0.0, &[[-0.060, 0.034], [-0.030, 0.044], [-0.014, 0.043], [-0.008, 0.036], [-0.006, 0.0]]), Finish::Leather, 0.4, "steering wheel");
    b.inner("wheel badge", helm.knob(0.0, 0.0, &[[-0.0070, 0.0190], [-0.0045, 0.0180], [-0.0040, 0.0150], [-0.0050, 0.0]]), Finish::Chrome, 0.1, "steering wheel");
    let back = -helm.out();
    let (root, foot, toe) = (helm.o, c(1.360, 0.360, 0.500), c(0.690, 0.270, 0.320));
    b.lump("steering column", rod(root + back * 0.045, foot, 0.019).with(&rod(foot, toe, 0.011)).with(&turned(root + back * 0.055, back, &[[0.0, 0.0], [0.0, 0.034], [0.020, 0.038], [0.150, 0.034], [0.165, 0.0]], 40)), Finish::Black, 4.5, "steering wheel");
    b.inner("turn signal lever", rod(root + back * 0.085, helm.at(-0.150, 0.030, -0.070), 0.0040).with(&rod(helm.at(-0.125, 0.025, -0.0725), helm.at(-0.150, 0.030, -0.070), 0.0070)), Finish::Black, 0.2, "steering wheel");
    b.bolt_once("steering column", "dash", c(1.540, 0.36, 0.590), 7.0);
    b.bolt_once("steering column", "front bulkhead", c(1.300, 0.35, 0.485), 6.0);

    // the box between the chairs
    let ridge = Curve::new(&[[1.560, 0.632], [1.590, 0.590], [1.700, 0.430], [1.735, 0.420], [1.800, 0.424], [2.100, 0.428], [2.190, 0.430], [2.395, 0.432]]);
    b.rides("console", Mesh::grid(90, 60, |s, t| {
        let [x, z] = ridge.at(ridge.len() * s);
        let q = t * 2.0 - 1.0;
        let e = ease(0.80, 1.0, q.abs());
        // an open tray at its rear end
        let bin = 0.055 * ease(2.200, 2.212, x) * ease(2.385, 2.373, x) * ease(0.70, 0.66, q.abs());
        c(x, 0.112 * (q.abs() / 0.84).min(1.0) * q.signum(), z - 0.215 * e - 0.006 * ease(0.74, 0.84, q.abs()) - bin)
    }), Finish::Leather, 5.0, "floor tub");
    let deck = Board { o: c(1.850, 0.0, 0.4265), lean: std::f32::consts::FRAC_PI_2 };
    b.rides("gear plinth", deck.slab([0.0, 0.0, 0.004], [0.084, 0.088, 0.008], 0.005), Finish::Black, 0.5, "floor tub");
    let gate = ring(&[[-0.052, -0.060], [0.052, -0.060], [0.052, 0.060], [-0.052, 0.060]], 0.010, 0.008);
    b.rides("gear gate", crate::muscle::plate(deck, &gate, 0.0128), Finish::Steel, 0.4, "floor tub");
    let mut cuts = deck.slab([0.0, 0.0, 0.0130], [0.036, 0.0042, 0.0008], 0.0004);
    for u in [-0.033f32, 0.0, 0.033] { cuts.add(&deck.slab([u, 0.0, 0.0130], [0.0044, 0.044, 0.0008], 0.0004)); }
    b.rides("gate slots", cuts, Finish::Under, 0.05, "floor tub");
    b.rides("gate screws", [[-0.044f32, -0.052f32], [0.044, -0.052], [0.044, 0.052], [-0.044, 0.052]].iter().fold(Mesh::default(), |a, p| a.with(&deck.knob(p[0], p[1], &[[0.012, 0.0042], [0.0145, 0.0036], [0.015, 0.0]]))), Finish::Chrome, 0.02, "floor tub");
    let (foot, head) = (c(1.850, 0.0, 0.432), c(1.862, 0.0, 0.560));
    b.rides("gear lever", rod(foot, head, 0.0062), Finish::Chrome, 0.4, "floor tub");
    b.rides("gear knob", turned(head - Vec3::Y * 0.028, Vec3::Y, &[[0.0, 0.0070], [0.004, 0.0120], [0.030, 0.0175], [0.044, 0.0170], [0.052, 0.0110], [0.054, 0.0]], 36), Finish::Black, 0.2, "floor tub");
    b.rides("ash tray", deck.slab([-0.030, -0.170, 0.003], [0.042, 0.034, 0.005], 0.003), Finish::Chrome, 0.3, "floor tub");
    b.rides("ash tray lid", deck.slab([-0.030, -0.170, 0.0082], [0.035, 0.027, 0.0010], 0.0008).with(&deck.slab([-0.030, -0.170, 0.012], [0.0030, 0.014, 0.0040], 0.001)), Finish::Steel, 0.1, "floor tub");
    b.rides("console lighter", deck.knob(0.040, -0.172, &[[0.0, 0.0150], [0.006, 0.0140], [0.008, 0.0095], [0.020, 0.0092], [0.024, 0.0]]), Finish::Chrome, 0.1, "floor tub");
    b.rides("hand brake", rod(c(2.200, 0.132, 0.395), c(1.965, 0.136, 0.452), 0.0125).with(&rod(c(1.965, 0.136, 0.452), c(1.945, 0.136, 0.457), 0.0070)), Finish::Black, 0.8, "floor tub");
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
    velvet::works(&mut b);
    inside(&mut b);
    let s = k.dress(&mut b);
    face(&mut b, &k, &s.nose, &s.all);
    back(&mut b, &s.tail);
    trim(&mut b, &k, &s.all);
    joints(&mut b);
    b.done()
}
